"""Step 5 - Query both Triton models with the real CIFAR-10 test set.

Run inside nvcr.io/nvidia/tritonserver:<TAG>-py3-sdk (has tritonclient + perf_analyzer).
Reports accuracy, agreement between ONNX and TensorRT, and latency for each model.
"""
import argparse
import time

import numpy as np
import tritonclient.grpc as grpcclient

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

p = argparse.ArgumentParser()
p.add_argument("--url", default="localhost:8001")
p.add_argument("--batch", type=int, default=64)
p.add_argument("--artifacts", default="./artifacts")
args = p.parse_args()

client = grpcclient.InferenceServerClient(args.url)
assert client.is_server_ready(), "Triton is not ready"

X = np.load(f"{args.artifacts}/test_images.npy")
Y = np.load(f"{args.artifacts}/test_labels.npy")
preds = {}

for name in ["cifar_onnx", "cifar_trt"]:
    if not client.is_model_ready(name):
        print(f"{name}: not loaded, skipping"); continue
    out, lat = [], []
    for i in range(0, len(X), args.batch):
        xb = X[i:i + args.batch]
        inp = grpcclient.InferInput("input", list(xb.shape), "FP32")
        inp.set_data_from_numpy(xb)
        t0 = time.perf_counter()
        res = client.infer(name, [inp], outputs=[grpcclient.InferRequestedOutput("logits")])
        lat.append((time.perf_counter() - t0) * 1000)
        out.append(res.as_numpy("logits"))
    logits = np.concatenate(out)
    preds[name] = logits.argmax(1)
    print(f"{name:11s} accuracy {(preds[name] == Y).mean():.4f}   "
          f"batch {args.batch}: p50 {np.percentile(lat, 50):.2f} ms  p95 {np.percentile(lat, 95):.2f} ms  "
          f"-> {len(X) / (sum(lat) / 1000):.0f} img/s (sequential client)")

if len(preds) == 2:
    print(f"ONNX vs TensorRT prediction agreement: {(preds['cifar_onnx'] == preds['cifar_trt']).mean():.4f}")

name = "cifar_trt" if "cifar_trt" in preds else next(iter(preds))
print(f"\nSample predictions from {name}:")
for i in range(5):
    print(f"  image {i}: predicted {CLASSES[preds[name][i]]:10s} true {CLASSES[Y[i]]}")
