FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    INFERENCE_BACKEND=llama_cpp \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    MODEL_CACHE_DIR=/tmp/models

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    libgomp1 \
    libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

COPY deployment/hf_space/requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && \
    pip install --no-cache-dir \
        llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu && \
    pip install --no-cache-dir -r /app/requirements.txt

COPY configs/ /app/configs/
COPY data/glossary/ /app/data/glossary/
COPY docs/benchmarks/ /app/docs/benchmarks/
COPY src/ /app/src/
COPY deployment/app.py /app/deployment/app.py

EXPOSE 7860

CMD ["python", "deployment/app.py", "--server-name", "0.0.0.0", "--server-port", "7860", "--backend", "llama_cpp"]
