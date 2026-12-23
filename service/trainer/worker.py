"""B200 fine-tuning worker.

Runs in the NGC PyTorch container on a B200 GPU. It:
  1. writes the GPU list to /data/gpu.json every 30 s (shown to users),
  2. takes queued fine-tuning jobs from the gateway's SQLite database,
  3. fine-tunes an ImageNet ResNet-50 on the user's images (BF16 on Blackwell),
  4. exports an ONNX model (normalisation built in) to the Triton model repository,
  5. asks Triton to load it, so the user can run inference on it at once.

Run:  python worker.py            (or: python worker.py --export-base  once, to create the base model)
"""
import argparse
import json
import os
import random
import shutil
import sqlite3
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torchvision as tv
import torchvision.transforms as T

DATA = Path(os.environ.get("DATA_DIR", "/data"))
REPO = Path(os.environ.get("MODEL_REPO", "/models"))
TRITON_HTTP = os.environ.get("TRITON_HTTP", "http://triton:8000")
BASE_MODEL = os.environ.get("BASE_MODEL", "imagenet_resnet50")
DB_PATH = DATA / "lab.db"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DEV = "cuda"


class Normalised(nn.Module):
    """Wraps a network so it takes raw RGB in [0, 1]: clients never normalise."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


CONFIG = """name: "{name}"
platform: "onnxruntime_onnx"
max_batch_size: 32
input [ {{ name: "input", data_type: TYPE_FP32, dims: [ 3, 224, 224 ] }} ]
output [ {{ name: "logits", data_type: TYPE_FP32, dims: [ {k} ] }} ]
dynamic_batching {{ max_queue_delay_microseconds: 200 }}
instance_group [ {{ kind: KIND_GPU, count: 1, gpus: [ {gpu} ] }} ]
optimization {{ execution_accelerators {{ gpu_execution_accelerator: [ {{
  name: "tensorrt"
  parameters {{ key: "precision_mode" value: "FP16" }}
  parameters {{ key: "max_workspace_size_bytes" value: "2147483648" }}
  parameters {{ key: "trt_engine_cache_enable" value: "1" }}
  parameters {{ key: "trt_engine_cache_path" value: "/models/{name}/1" }} }} ] }} }}
"""


def write_model(name, model, labels):
    """Export to ONNX + config.pbtxt + labels.txt. Triton's ONNX Runtime backend builds the
    TensorRT FP16 engine itself on load, so the engine always matches Triton's TensorRT."""
    d = REPO / name
    tmp = REPO / f".{name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "1").mkdir(parents=True)
    model = model.eval().float().cpu()
    torch.onnx.export(model, torch.rand(1, 3, 224, 224), tmp / "1" / "model.onnx",
                      input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
    (tmp / "labels.txt").write_text("\n".join(labels))
    (tmp / "config.pbtxt").write_text(CONFIG.format(name=name, k=len(labels), gpu=os.environ.get("TRITON_GPU", "0")))
    shutil.rmtree(d, ignore_errors=True)
    tmp.rename(d)


def triton_load(name):
    req = urllib.request.Request(f"{TRITON_HTTP}/v2/repository/models/{name}/load", data=b"{}", method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.status == 200


def export_base():
    w = tv.models.ResNet50_Weights.IMAGENET1K_V2
    write_model(BASE_MODEL, Normalised(tv.models.resnet50(weights=w)), list(w.meta["categories"]))
    print("base model written to", REPO / BASE_MODEL)


def gpu_loop():
    while True:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
            g = [dict(zip(["index", "name", "util", "mem_used", "mem_total"], [s.strip() for s in line.split(",")]))
                 for line in out.strip().splitlines()]
            (DATA / ".gpu.json").write_text(json.dumps(g))
            (DATA / ".gpu.json").replace(DATA / "gpu.json")
        except Exception as e:
            print("nvidia-smi failed:", e)
        time.sleep(30)


def db():
    con = sqlite3.connect(DB_PATH, timeout=30, isolation_level=None)
    con.row_factory = sqlite3.Row
    return con


def update(jid, **kw):
    con = db()
    kw["updated"] = time.time()
    con.execute(f"UPDATE jobs SET {','.join(k + '=?' for k in kw)} WHERE id=?", (*kw.values(), jid))
    con.close()


def claim():
    con = db()
    con.execute("BEGIN IMMEDIATE")
    j = con.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY id LIMIT 1").fetchone()
    if j:
        con.execute("UPDATE jobs SET status='running', progress='Starting on B200', updated=? WHERE id=?", (time.time(), j["id"]))
    con.execute("COMMIT")
    con.close()
    return dict(j) if j else None


def split(ds, frac=0.2, seed=0):
    by = {}
    for i, (_, y) in enumerate(ds.samples):
        by.setdefault(y, []).append(i)
    tr, va = [], []
    rnd = random.Random(seed)
    for idx in by.values():
        rnd.shuffle(idx)
        k = max(1, int(len(idx) * frac))
        va += idx[:k]
        tr += idx[k:]
    return tr, va


def run_job(j):
    jid, uid, epochs = j["id"], j["user_id"], j["epochs"]
    root = DATA / "datasets" / f"u{uid}"
    train_tf = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1.0)), T.RandomHorizontalFlip(),
                          T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor()])
    val_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()])
    full = tv.datasets.ImageFolder(root)
    classes = full.classes
    tr_idx, va_idx = split(full)
    tr = torch.utils.data.Subset(tv.datasets.ImageFolder(root, transform=train_tf), tr_idx)
    va = torch.utils.data.Subset(tv.datasets.ImageFolder(root, transform=val_tf), va_idx)
    tl = torch.utils.data.DataLoader(tr, batch_size=32, shuffle=True, num_workers=8, drop_last=False)
    vl = torch.utils.data.DataLoader(va, batch_size=64, num_workers=4)

    w = tv.models.ResNet50_Weights.IMAGENET1K_V2
    net = tv.models.resnet50(weights=w)
    net.fc = nn.Linear(net.fc.in_features, len(classes))
    model = Normalised(net).to(DEV).to(memory_format=torch.channels_last)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    warm = min(2, epochs - 1)  # first epochs: train the new head only, then the whole network
    hist = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        head_only = ep <= warm
        for name, p in net.named_parameters():
            p.requires_grad = head_only is False or name.startswith("fc.")
        if ep == 1 or ep == warm + 1:
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=1e-3 if head_only else 1e-4, weight_decay=1e-4)
        model.train()
        tot, n = 0.0, 0
        for x, y in tl:
            x, y = x.to(DEV, non_blocking=True).to(memory_format=torch.channels_last), y.to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        model.eval()
        ok = cnt = 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for x, y in vl:
                ok += (model(x.to(DEV)).argmax(1).cpu() == y).sum().item()
                cnt += len(y)
        acc = ok / max(cnt, 1)
        hist.append({"epoch": ep, "loss": round(tot / max(n, 1), 4), "val_acc": round(acc, 4)})
        update(jid, progress=f"Epoch {ep}/{epochs} on B200 · loss {tot / max(n, 1):.3f} · validation accuracy {acc * 100:.0f}%",
               metrics=json.dumps({"history": hist, "train_images": len(tr_idx), "val_images": len(va_idx)}))

    name = f"u{uid}_job{jid}"
    update(jid, progress="Exporting to ONNX and loading into Triton (TensorRT FP16 engine is built on load)")
    write_model(name, model, classes)
    triton_load(name)
    g = json.loads((DATA / "gpu.json").read_text()) if (DATA / "gpu.json").exists() else []
    update(jid, status="ready", model_name=name, progress=f"Ready · trained in {time.time() - t0:.0f} s",
           metrics=json.dumps({"history": hist, "train_images": len(tr_idx), "val_images": len(va_idx),
                               "val_acc": hist[-1]["val_acc"], "seconds": round(time.time() - t0, 1),
                               "gpu": g[0]["name"] if g else "GPU"}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-base", action="store_true")
    a = ap.parse_args()
    REPO.mkdir(parents=True, exist_ok=True)
    if a.export_base:
        return export_base()
    threading.Thread(target=gpu_loop, daemon=True).start()
    while not DB_PATH.exists():
        print("waiting for the gateway to create", DB_PATH)
        time.sleep(5)
    print("worker ready on", torch.cuda.get_device_name(0))
    while True:
        j = claim()
        if not j:
            time.sleep(3)
            continue
        try:
            run_job(j)
        except Exception as e:
            update(j["id"], status="failed", error=str(e)[:500], progress="Failed")
        finally:
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
