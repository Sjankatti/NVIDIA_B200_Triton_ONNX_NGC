# NVIDIA_B200_Triton_ONNX_NGC

One model, end to end on DGX B200: PyTorch → ONNX → TensorRT → Triton, using NGC containers.

A CIFAR-10 image classifier (ResNet-9, ~6.5M params) is trained once and then served three ways:

| Stage | Tool | Container (same `<TAG>` for all) | Output |
|---|---|---|---|
| 1. Train | PyTorch, BF16 | `nvcr.io/nvidia/pytorch:<TAG>-py3` | `artifacts/model.pt` |
| 2. Export | ONNX (opset 17) + ONNX Runtime parity check | same | `artifacts/model.onnx` |
| 3. Optimise | TensorRT FP16 (`trtexec`, `polygraphy`) | `nvcr.io/nvidia/tensorrt:<TAG>-py3` | `artifacts/model.plan` |
| 4. Serve | Triton: `cifar_onnx` (ONNX Runtime) + `cifar_trt` (TensorRT) | `nvcr.io/nvidia/tritonserver:<TAG>-py3` | HTTP :8000, gRPC :8001, metrics :8002 |
| 5. Test | `client.py` + `perf_analyzer` | `nvcr.io/nvidia/tritonserver:<TAG>-py3-sdk` | accuracy, ONNX-vs-TRT agreement, latency, throughput |

## Run it

```bash
docker login nvcr.io                 # user: $oauthtoken, password: NGC API key
TAG=26.11 GPU=0 ./run_all.sh         # EPOCHS=20 by default (~1-2 min per epoch-set on one B200)
```

Expected result: about 92-94% test accuracy for both Triton models, with ONNX and TensorRT predictions agreeing on more than 99.9% of images. The TensorRT model should show clearly higher throughput in `perf_analyzer`.

## Files

```
model.py            network; normalisation is inside the model, so every runtime takes raw [0,1] float32
train.py            step 1: training, also saves the test set as .npy for the clients
export_onnx.py      step 2: ONNX export with a dynamic batch dimension and a PyTorch vs ONNX Runtime check
build_trt.sh        step 3: FP16 engine (batch 1-256), raw trtexec benchmark, polygraphy TRT-vs-ONNX check
model_repository/   step 4: Triton configs (dynamic batching, 2 instances per model, CUDA graphs for TRT)
client.py           step 5: sends all 10,000 test images to both models
run_all.sh          runs steps 1-5 in order
```

## Rules that keep it working

1. **Use one tag for every container.** A `.plan` engine only loads in the TensorRT version and GPU architecture it was built with, so build it in the TensorRT image that matches your Triton image, on a B200.
2. **The batch range must match.** `--maxShapes` batch 256 in `build_trt.sh` = `max_batch_size: 256` in `config.pbtxt`.
3. **Input and output names must match:** `input` / `logits`, FP32, `[3,32,32]` / `[10]` (Triton adds the batch dimension).
4. **Use FP16 or BF16 on Blackwell, not INT8 I/O** in the TensorRT backend, because of a known accuracy issue.

## Next steps

- Swap in your own model: change `model.py`, the shapes in `build_trt.sh`, and the dims in both `config.pbtxt` files.
- Run `model-analyzer` to find the best instance count and batch size per model.
- Use `--gpus all` with `instance_group { count: 1 gpus: [0,1,...] }` to spread one model over several B200 GPUs.

## Inference and fine-tuning lab (web service)

`service/` turns the B200 into a shared lab that anyone on the network can use from a browser or phone. Visitors register, upload photos for recognition by a model served by Triton on a B200 GPU, and fine-tune their own model on the B200 from a few photos per class. An admin page lists visitors and jobs. See [service/README.md](service/README.md); start it with `cd service && ./start.sh`.
