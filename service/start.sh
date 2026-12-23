#!/usr/bin/env bash
# One-time setup + start of the B200 Inference and Fine-tuning Lab.
set -euo pipefail
cd "$(dirname "$0")"
[ -f .env ] || { cp .env.example .env; sed -i "s/change-me-to-a-long-random-string/$(openssl rand -hex 24)/" .env; echo "Created .env with a random ADMIN_TOKEN"; }
set -a; . ./.env; set +a
mkdir -p data model_repository torch_cache
if [ ! -f model_repository/imagenet_resnet50/config.pbtxt ]; then
  echo "== Exporting the base ResNet-50 (ImageNet) model to ONNX"
  docker compose build trainer
  docker compose run --rm trainer python worker.py --export-base
fi
echo "== Starting Triton, the trainer and the gateway"
docker compose up -d --build
echo "Waiting for Triton ..."
for i in $(seq 1 60); do curl -sf localhost:${PORT}/api/health | grep -q '"triton":true' && break; sleep 5; done
curl -s localhost:${PORT}/api/health; echo
echo "Lab:   http://$(hostname -I | awk '{print $1}'):${PORT}/"
echo "Admin: http://$(hostname -I | awk '{print $1}'):${PORT}/admin   (token: ADMIN_TOKEN in .env)"
