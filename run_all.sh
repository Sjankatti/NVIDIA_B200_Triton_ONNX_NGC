#!/usr/bin/env bash
# One command, whole pipeline on a DGX B200:
#   train (PyTorch) -> ONNX -> TensorRT engine -> Triton serving both -> client + perf_analyzer
# Usage:  TAG=26.11 GPU=0 ./run_all.sh
# Needs: docker + NVIDIA Container Toolkit, and `docker login nvcr.io` with your NGC API key.
set -euo pipefail
TAG=${TAG:-26.11}          # use one NGC release tag for ALL containers
GPU=${GPU:-0}
W=$(pwd)
RUN="docker run --rm --gpus device=$GPU --ipc=host --ulimit memlock=-1 -v $W:/work -w /work"

echo "== 1/5 Train =="
$RUN nvcr.io/nvidia/pytorch:${TAG}-py3 python train.py --epochs ${EPOCHS:-20}

echo "== 2/5 Export ONNX + parity check =="
$RUN nvcr.io/nvidia/pytorch:${TAG}-py3 bash -c "pip install -q onnxruntime && python export_onnx.py"

echo "== 3/5 Build TensorRT engine =="
$RUN nvcr.io/nvidia/tensorrt:${TAG}-py3 bash build_trt.sh

echo "== 4/5 Fill the Triton model repository and start Triton =="
cp artifacts/model.onnx model_repository/cifar_onnx/1/model.onnx
cp artifacts/model.plan model_repository/cifar_trt/1/model.plan
docker rm -f triton-cifar >/dev/null 2>&1 || true
docker run -d --name triton-cifar --gpus device=$GPU --shm-size=1g \
  -p8000:8000 -p8001:8001 -p8002:8002 -v $W/model_repository:/models \
  nvcr.io/nvidia/tritonserver:${TAG}-py3 tritonserver --model-repository=/models
until curl -sf localhost:8000/v2/health/ready >/dev/null; do sleep 2; done
echo "Triton ready. Models:"; curl -s -X POST localhost:8000/v2/repository/index; echo

echo "== 5/5 Client + load test =="
SDK="docker run --rm --net=host -v $W:/work -w /work nvcr.io/nvidia/tritonserver:${TAG}-py3-sdk"
$SDK python client.py
for m in cifar_onnx cifar_trt; do
  echo "--- perf_analyzer: $m ---"
  $SDK perf_analyzer -m $m -u localhost:8001 -i grpc -b 16 --concurrency-range 1:32:8
done
echo "Done. Triton is still running (docker logs triton-cifar; metrics at :8002/metrics)."
echo "Stop it with: docker rm -f triton-cifar"
