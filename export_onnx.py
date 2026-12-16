"""Step 2 - Export to ONNX and verify against PyTorch (same PyTorch container).

Output: artifacts/model.onnx  (input "input" [N,3,32,32] fp32, output "logits" [N,10] fp32,
dynamic batch dimension so TensorRT and Triton can batch).
"""
import numpy as np
import onnx
import torch

from model import CifarResNet9

A = "./artifacts"
model = CifarResNet9()
model.load_state_dict(torch.load(f"{A}/model.pt", map_location="cpu"))
model.eval()

dummy = torch.rand(1, 3, 32, 32)
torch.onnx.export(
    model, dummy, f"{A}/model.onnx",
    input_names=["input"], output_names=["logits"],
    dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    opset_version=17, do_constant_folding=True, dynamo=False,
)
onnx.checker.check_model(onnx.load(f"{A}/model.onnx"))
print("ONNX model written and checked:", f"{A}/model.onnx")

# --- Parity check: PyTorch vs ONNX Runtime on 512 real test images ---
try:
    import onnxruntime as ort
except ImportError:
    print("onnxruntime not installed - run `pip install onnxruntime` to enable the parity check")
    raise SystemExit(0)

x = np.load(f"{A}/test_images.npy")[:512]
y = np.load(f"{A}/test_labels.npy")[:512]
with torch.no_grad():
    ref = model(torch.from_numpy(x)).numpy()
sess = ort.InferenceSession(f"{A}/model.onnx", providers=["CPUExecutionProvider"])
out = sess.run(["logits"], {"input": x})[0]
print(f"max |pytorch - onnxruntime| = {np.abs(ref - out).max():.2e}")
print(f"accuracy  pytorch {(ref.argmax(1) == y).mean():.4f}   onnxruntime {(out.argmax(1) == y).mean():.4f}")
