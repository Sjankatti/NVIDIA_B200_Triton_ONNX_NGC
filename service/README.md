# B200 Inference and Fine-tuning Lab (service)

A web service that lets visitors use DSU's NVIDIA DGX B200 from a browser or phone:

1. **Register** with their name, email, department and role (stored on your server, with consent).
2. **Identify images**: upload a photo, and a ResNet-50 served by **Triton on a B200 GPU** returns the top-5 labels. The page shows which GPU served the request.
3. **Fine-tune**: create classes, upload at least 5 photos per class, and start a job. A worker **retrains ResNet-50 on a B200 GPU** (BF16), exports it to ONNX and loads it into Triton. Triton's TensorRT accelerator builds an FP16 engine on load, and the visitor's own model appears in their model list.
4. **Admin page** (`/admin`, token-protected): every visitor, how many images they identified, their last result, their fine-tuning jobs, and a CSV download.

```
Browser / phone (QR code)
   │  HTTPS (your reverse proxy)
   ▼
gateway  :8080   FastAPI · registration · uploads · job queue (SQLite) · admin
   │ HTTP :8000                          ▲ jobs table, /data/datasets
   ▼                                     │
triton  (B200 GPU TRITON_GPU)  ◄── load ── trainer (B200 GPU TRAIN_GPU)
  base model + each user's fine-tuned        fine-tunes ResNet-50, exports ONNX,
  models (ONNX Runtime + TensorRT FP16)      writes /data/gpu.json (nvidia-smi)
```

## Requirements

- DGX B200 (or any NVIDIA GPU server) with Docker, Docker Compose v2 and the NVIDIA Container Toolkit
- `docker login nvcr.io` with your NGC API key
- Internet access once, to download the ResNet-50 ImageNet weights (cached in `torch_cache/`)

## Start

```bash
cd service
./start.sh
```

The first run creates `.env` with a random `ADMIN_TOKEN`, exports the base model, then starts the three containers. It prints the lab and admin addresses.

| Setting in `.env` | Default | Meaning |
| --- | --- | --- |
| `TAG` | 26.11 | NGC release used for Triton and the trainer |
| `TRITON_GPU` | 0 | B200 GPU that serves inference |
| `TRAIN_GPU` | 1 | B200 GPU that runs fine-tuning |
| `PORT` | 8080 | Gateway port |
| `ADMIN_TOKEN` | random | Password for `/admin` |

Health check: `curl localhost:8080/api/health` shows whether Triton is ready and which GPUs the worker sees.

## Making it reachable (ask DSU IT)

- Put the gateway behind HTTPS, for example nginx with a DSU certificate, at an address such as `https://b200lab.dsu.edu.in`. Set `client_max_body_size 50m;` so photo uploads pass.
- Open only the HTTPS port to the campus network or the internet. Keep Triton's ports (8000 to 8002) private: the compose file does not publish them.
- Make a QR code of the public address for posters and slides.

## Limits and safeguards

- Images: at most 8 MB each, 200 per class, 10 classes per user (environment variables `MAX_UPLOAD_MB`, `MAX_IMAGES_PER_CLASS`, `MAX_CLASSES`).
- One queued or running fine-tuning job per user; jobs run one at a time on `TRAIN_GPU`.
- Users can use only the base model and their own fine-tuned models.
- Registration requires ticking a consent box that says what is stored.

## Data and privacy

Everything lives in `service/data/`: `lab.db` (users, inference events, jobs) and `datasets/u<id>/<class>/` (fine-tuning photos, resized to 512 px). Inference uploads are not saved. Agree a retention period with DSU and delete old datasets with, for example, `find data/datasets -mtime +30 -delete`. Each user's fine-tuned model is a folder in `model_repository/` named `u<id>_job<id>`.

## Files

| Path | What it is |
| --- | --- |
| `docker-compose.yml` | Triton, trainer and gateway services |
| `start.sh` | One-time setup and start |
| `gateway/app.py` | FastAPI gateway: API, registration, uploads, job queue, admin |
| `gateway/static/index.html` | Visitor page: register, identify, fine-tune |
| `gateway/static/admin.html` | Admin page: visitors, jobs, CSV |
| `trainer/worker.py` | Fine-tuning worker and base-model export |
