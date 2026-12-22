# AEGIS runtime image. ONNX Runtime CPU keeps the image small and portable.
# For a GPU host, install onnxruntime-gpu instead and expose the NVIDIA runtime.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AEGIS_ENVIRONMENT=production \
    AEGIS_SHOW_DEMO_CREDENTIALS=false

WORKDIR /app

# libgomp is required by the ONNX Runtime CPU wheel.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY ai_models ./ai_models
COPY data_lake.zip ./data_lake.zip
COPY static ./static
COPY templates ./templates

RUN useradd -m -u 1000 user \
    && mkdir -p /app/runtime /app/data_lake \
    && chown -R user:user /app
USER user

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/v1/health', timeout=3)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
