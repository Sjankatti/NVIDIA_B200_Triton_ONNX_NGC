"""B200 Inference & Fine-tuning Lab - web gateway.

Receives images from browsers, prepares them, calls Triton on the DGX B200 and
returns predictions. Also stores visitor registrations, per-user training
images and fine-tuning jobs (SQLite), which the trainer worker picks up.

Run (inside the gateway container):  uvicorn app:app --host 0.0.0.0 --port 8080
"""
import csv
import io
import json
import os
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import tritonclient.http as httpclient
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

DATA = Path(os.environ.get("DATA_DIR", "/data"))
REPO = Path(os.environ.get("MODEL_REPO", "/models"))
TRITON_URL = os.environ.get("TRITON_URL", "triton:8000")
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")
BASE_MODEL = os.environ.get("BASE_MODEL", "imagenet_resnet50")
MAX_UPLOAD = int(os.environ.get("MAX_UPLOAD_MB", "8")) * 1024 * 1024
MAX_IMAGES_PER_CLASS = int(os.environ.get("MAX_IMAGES_PER_CLASS", "200"))
MAX_CLASSES = int(os.environ.get("MAX_CLASSES", "10"))
MIN_IMAGES_PER_CLASS = int(os.environ.get("MIN_IMAGES_PER_CLASS", "5"))
CLASS_RE = re.compile(r"^[A-Za-z0-9 _\-]{1,40}$")

DATA.mkdir(parents=True, exist_ok=True)
(DATA / "datasets").mkdir(exist_ok=True)
DB_PATH = DATA / "lab.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, token TEXT UNIQUE, name TEXT, email TEXT,
  dept TEXT, role TEXT, rid TEXT, why TEXT, created REAL);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, user_id INTEGER, kind TEXT, model TEXT,
  label TEXT, conf REAL, ms REAL, ts REAL);
CREATE TABLE IF NOT EXISTS jobs(id INTEGER PRIMARY KEY, user_id INTEGER, status TEXT, progress TEXT,
  classes TEXT, epochs INTEGER, model_name TEXT, metrics TEXT, error TEXT, created REAL, updated REAL);
"""


@contextmanager
def db():
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


with db() as c:
    c.executescript(SCHEMA)

app = FastAPI(title="B200 Inference & Fine-tuning Lab")
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")


# ---------------------------------------------------------------- helpers
def current_user(x_user_token: str = Header(default="")):
    if not x_user_token:
        raise HTTPException(401, "Register first.")
    with db() as c:
        u = c.execute("SELECT * FROM users WHERE token=?", (x_user_token,)).fetchone()
    if not u:
        raise HTTPException(401, "Unknown user token. Register again.")
    return dict(u)


def admin(x_admin_token: str = Header(default="")):
    if not ADMIN_TOKEN or not secrets.compare_digest(x_admin_token, ADMIN_TOKEN):
        raise HTTPException(403, "Admin token required.")


def read_image(raw: bytes) -> Image.Image:
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, f"Image larger than {MAX_UPLOAD // 1024 // 1024} MB.")
    try:
        im = Image.open(io.BytesIO(raw))
        im = ImageOps.exif_transpose(im).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "That file is not an image this server can read.")
    return im


def to_tensor(im: Image.Image) -> np.ndarray:
    """Resize shorter side to 256, centre-crop 224, RGB in [0,1], NCHW.
    Normalisation is inside every exported model, so this matches training."""
    w, h = im.size
    k = 256 / min(w, h)
    im = im.resize((max(224, round(w * k)), max(224, round(h * k))), Image.BILINEAR)
    w, h = im.size
    l, t = (w - 224) // 2, (h - 224) // 2
    im = im.crop((l, t, l + 224, t + 224))
    x = np.asarray(im, dtype=np.float32) / 255.0
    return x.transpose(2, 0, 1)[None]


def labels_for(model: str):
    f = REPO / model / "labels.txt"
    if not f.exists():
        raise HTTPException(404, "Model not found.")
    return f.read_text().splitlines()


def gpu_info():
    f = DATA / "gpu.json"
    try:
        return json.loads(f.read_text())
    except Exception:
        return []


def triton():
    return httpclient.InferenceServerClient(url=TRITON_URL, connection_timeout=10, network_timeout=60)


# ---------------------------------------------------------------- pages
@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/admin")
def admin_page():
    return FileResponse(Path(__file__).parent / "static" / "admin.html")


# ---------------------------------------------------------------- users
class Reg(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: str = Field(min_length=3, max_length=160)
    dept: str = Field(min_length=1, max_length=160)
    role: str = Field(default="Student", max_length=40)
    rid: str = Field(default="", max_length=60)
    why: str = Field(default="", max_length=200)
    consent: bool


@app.post("/api/register")
def register(r: Reg):
    if not r.consent:
        raise HTTPException(400, "Consent is required to register.")
    if not re.match(r"^\S+@\S+\.\S+$", r.email):
        raise HTTPException(400, "Please check the email address.")
    token = secrets.token_urlsafe(24)
    with db() as c:
        c.execute("INSERT INTO users(token,name,email,dept,role,rid,why,created) VALUES(?,?,?,?,?,?,?,?)",
                  (token, r.name.strip(), r.email.strip(), r.dept.strip(), r.role, r.rid.strip(), r.why.strip(), time.time()))
    return {"token": token, "name": r.name.strip()}


@app.get("/api/me")
def me(u=Depends(current_user)):
    with db() as c:
        n = c.execute("SELECT COUNT(*) FROM events WHERE user_id=? AND kind='infer'", (u["id"],)).fetchone()[0]
    return {"name": u["name"], "email": u["email"], "images": n}


@app.get("/api/gpu")
def gpu():
    return {"gpus": gpu_info()}


# ---------------------------------------------------------------- inference
@app.get("/api/models")
def models(u=Depends(current_user)):
    out = [{"name": BASE_MODEL, "title": "ResNet-50 · ImageNet, 1,000 classes (base)"}]
    with db() as c:
        for j in c.execute("SELECT * FROM jobs WHERE user_id=? AND status='ready' ORDER BY id DESC", (u["id"],)):
            out.append({"name": j["model_name"], "title": f"My fine-tuned model #{j['id']}: {', '.join(json.loads(j['classes']))}"})
    return out


@app.post("/api/infer")
async def infer(file: UploadFile = File(...), model: str = Form(BASE_MODEL), u=Depends(current_user)):
    if model != BASE_MODEL:
        with db() as c:
            ok = c.execute("SELECT 1 FROM jobs WHERE user_id=? AND model_name=? AND status='ready'", (u["id"], model)).fetchone()
        if not ok:
            raise HTTPException(403, "You can only use the base model or your own fine-tuned models.")
    x = to_tensor(read_image(await file.read()))
    labels = labels_for(model)
    inp = httpclient.InferInput("input", list(x.shape), "FP32")
    inp.set_data_from_numpy(x)
    t0 = time.perf_counter()
    try:
        res = triton().infer(model, [inp], outputs=[httpclient.InferRequestedOutput("logits")])
    except Exception as e:
        raise HTTPException(503, f"Triton is not answering: {e}")
    ms = (time.perf_counter() - t0) * 1000
    z = res.as_numpy("logits")[0].astype(np.float64)
    p = np.exp(z - z.max())
    p /= p.sum()
    top = np.argsort(-p)[:5]
    preds = [{"label": labels[i], "p": float(p[i])} for i in top]
    with db() as c:
        c.execute("INSERT INTO events(user_id,kind,model,label,conf,ms,ts) VALUES(?,?,?,?,?,?,?)",
                  (u["id"], "infer", model, preds[0]["label"], preds[0]["p"], ms, time.time()))
    g = gpu_info()
    return {"model": model, "top5": preds, "ms": round(ms, 2),
            "served_by": f"Triton on {g[0]['name']}" if g else "Triton Inference Server"}


# ---------------------------------------------------------------- datasets
def user_dir(u):
    d = DATA / "datasets" / f"u{u['id']}"
    d.mkdir(parents=True, exist_ok=True)
    return d


@app.get("/api/datasets")
def datasets(u=Depends(current_user)):
    d = user_dir(u)
    return [{"name": p.name, "count": len(list(p.glob("*.jpg")))} for p in sorted(d.iterdir()) if p.is_dir()]


@app.post("/api/datasets/{cls}")
async def upload(cls: str, files: list[UploadFile] = File(...), u=Depends(current_user)):
    cls = cls.strip()
    if not CLASS_RE.match(cls):
        raise HTTPException(400, "Class names use letters, digits, spaces, - and _ (up to 40).")
    d = user_dir(u)
    if not (d / cls).exists() and len([p for p in d.iterdir() if p.is_dir()]) >= MAX_CLASSES:
        raise HTTPException(400, f"At most {MAX_CLASSES} classes.")
    (d / cls).mkdir(exist_ok=True)
    have = len(list((d / cls).glob("*.jpg")))
    saved = 0
    for f in files:
        if have + saved >= MAX_IMAGES_PER_CLASS:
            break
        im = read_image(await f.read())
        im.thumbnail((512, 512))
        im.save(d / cls / f"{int(time.time() * 1000)}_{saved}.jpg", quality=90)
        saved += 1
    return {"class": cls, "added": saved, "count": have + saved}


@app.delete("/api/datasets/{cls}")
def delete_class(cls: str, u=Depends(current_user)):
    d = user_dir(u) / cls
    if not CLASS_RE.match(cls) or not d.is_dir():
        raise HTTPException(404, "No such class.")
    for f in d.glob("*.jpg"):
        f.unlink()
    d.rmdir()
    return {"deleted": cls}


# ---------------------------------------------------------------- fine-tuning jobs
class FT(BaseModel):
    epochs: int = Field(default=8, ge=2, le=40)


@app.post("/api/finetune")
def finetune(r: FT, u=Depends(current_user)):
    ds = datasets(u)
    good = [x for x in ds if x["count"] >= MIN_IMAGES_PER_CLASS]
    if len(good) < 2 or len(good) != len(ds):
        raise HTTPException(400, f"Every class needs at least {MIN_IMAGES_PER_CLASS} images, and you need two or more classes.")
    with db() as c:
        busy = c.execute("SELECT 1 FROM jobs WHERE user_id=? AND status IN ('queued','running')", (u["id"],)).fetchone()
        if busy:
            raise HTTPException(409, "You already have a job queued or running.")
        cur = c.execute("INSERT INTO jobs(user_id,status,progress,classes,epochs,created,updated) VALUES(?,?,?,?,?,?,?)",
                        (u["id"], "queued", "Waiting for a B200 GPU", json.dumps([x["name"] for x in ds]), r.epochs, time.time(), time.time()))
        jid = cur.lastrowid
        pos = c.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running') AND id<?", (jid,)).fetchone()[0]
    return {"job": jid, "queue_position": pos}


@app.get("/api/jobs")
def jobs(u=Depends(current_user)):
    with db() as c:
        rows = c.execute("SELECT id,status,progress,classes,epochs,model_name,metrics,error,created,updated FROM jobs "
                         "WHERE user_id=? ORDER BY id DESC LIMIT 20", (u["id"],)).fetchall()
    return [dict(r) | {"classes": json.loads(r["classes"]), "metrics": json.loads(r["metrics"] or "{}")} for r in rows]


# ---------------------------------------------------------------- admin
@app.get("/api/admin/users", dependencies=[Depends(admin)])
def admin_users():
    with db() as c:
        rows = c.execute("""SELECT u.id,u.name,u.email,u.dept,u.role,u.rid,u.why,u.created,
            (SELECT COUNT(*) FROM events e WHERE e.user_id=u.id AND e.kind='infer') AS images,
            (SELECT label||' ('||CAST(ROUND(conf*100) AS INT)||'%)' FROM events e WHERE e.user_id=u.id ORDER BY ts DESC LIMIT 1) AS last,
            (SELECT COUNT(*) FROM jobs j WHERE j.user_id=u.id AND j.status='ready') AS models
            FROM users u ORDER BY u.created DESC""").fetchall()
    return [dict(r) for r in rows]


@app.get("/api/admin/jobs", dependencies=[Depends(admin)])
def admin_jobs():
    with db() as c:
        rows = c.execute("SELECT j.*, u.name FROM jobs j JOIN users u ON u.id=j.user_id ORDER BY j.id DESC LIMIT 200").fetchall()
    return [dict(r) for r in rows]


@app.get("/api/admin/users.csv", dependencies=[Depends(admin)])
def admin_csv():
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Name", "Email", "Department", "Role", "ID", "Purpose", "Registered", "Images identified", "Last result", "Fine-tuned models"])
    for r in admin_users():
        w.writerow([r["name"], r["email"], r["dept"], r["role"], r["rid"], r["why"],
                    time.strftime("%Y-%m-%d %H:%M", time.localtime(r["created"])), r["images"], r["last"] or "", r["models"]])
    return PlainTextResponse(buf.getvalue(), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=b200_lab_users.csv"})


@app.get("/api/health")
def health():
    try:
        ok = triton().is_server_ready()
    except Exception:
        ok = False
    return {"gateway": True, "triton": ok, "gpus": gpu_info()}
