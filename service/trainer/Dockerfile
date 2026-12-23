ARG TAG=26.11
FROM nvcr.io/nvidia/pytorch:${TAG}-py3
WORKDIR /app
COPY worker.py ./
CMD ["python", "worker.py"]
