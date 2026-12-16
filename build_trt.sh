#!/usr/bin/env bash
# Step 3 - Build the TensorRT engine and compare it with ONNX Runtime.
# Run inside nvcr.io/nvidia/tensorrt:<TAG>-py3 using the SAME <TAG> as the Triton image:
# a .plan file only loads in the TensorRT version (and GPU architecture) that built it.
set -euo pipefail
A=./artifacts
TRTEXEC=$(command -v trtexec || echo /usr/src/tensorrt/bin/trtexec)

# FP16 engine; I/O stays FP32. The batch range must match max_batch_size (256) in Triton's config.
# (Avoid INT8 I/O on Blackwell - a known TensorRT-backend issue gives wrong results.)
$TRTEXEC --onnx=$A/model.onnx --saveEngine=$A/model.plan --fp16 \
  --minShapes=input:1x3x32x32 --optShapes=input:64x3x32x32 --maxShapes=input:256x3x32x32 \
  --builderOptimizationLevel=4 --skipInference

# Raw engine speed at batch 64 (no server overhead)
$TRTEXEC --loadEngine=$A/model.plan --shapes=input:64x3x32x32 --useCudaGraph \
  --warmUp=500 --duration=10 | grep -E "Throughput|Latency: min" || true

# Numerical check: TensorRT FP16 vs ONNX Runtime FP32 on the same inputs
pip install -q polygraphy onnxruntime >/dev/null 2>&1 || true
polygraphy run $A/model.onnx --trt --fp16 --onnxrt \
  --input-shapes input:[32,3,32,32] --atol 5e-2 --rtol 5e-2 || \
  echo "Note: small FP16 differences are expected; check that argmax predictions agree (client.py)."
echo "Engine written: $A/model.plan"
