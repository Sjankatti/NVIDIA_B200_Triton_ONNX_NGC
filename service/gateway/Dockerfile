FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi==0.115.6 "uvicorn[standard]==0.32.1" python-multipart==0.0.20 \
    pillow==11.0.0 numpy==2.1.3 "tritonclient[http]==2.52.0"
COPY app.py ./
COPY static ./static
EXPOSE 8080
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080", "--proxy-headers"]
