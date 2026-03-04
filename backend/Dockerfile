# ==============================================================================
# Dockerfile — AI Virtual Try-On Backend
# Base: NVIDIA CUDA 11.8 + Python 3.10
# This single image serves BOTH the FastAPI API server AND the Celery GPU worker.
# The CMD is overridden in docker-compose.yml per service.
# ==============================================================================

# Stage 1: Base CUDA image with Python
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

# Set environment to non-interactive to prevent apt from prompting
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# ── System Dependencies ────────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3-dev \
    ffmpeg \               
    git \
    wget \
    libgl1-mesa-glx \     
    libglib2.0-0 \         
    && rm -rf /var/lib/apt/lists/*

# Point python/pip to python3
RUN ln -sf /usr/bin/python3.10 /usr/bin/python && \
    ln -sf /usr/bin/pip3 /usr/bin/pip

# ── Working Directory ──────────────────────────────────────────────────────────
WORKDIR /app

# ── Python Dependencies ────────────────────────────────────────────────────────
# Copy requirements first for Docker layer caching.
# This layer is only rebuilt when requirements.txt changes — not on code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu118 && \
    pip install --no-cache-dir -r requirements.txt

# ── Install Detectron2 (DensePose) ────────────────────────────────────────────
RUN pip install --no-cache-dir detectron2 -f \
    https://dl.fbaipublicfiles.com/detectron2/wheels/cu118/torch2.3/index.html

# ── Copy Application Code ──────────────────────────────────────────────────────
COPY . .

# ── Model Volume Mount Point ───────────────────────────────────────────────────
# Model weights are NOT baked into the image — they're mounted at runtime.
# This keeps the Docker image small. Mount via: -v ./models:/models
VOLUME ["/models"]

# ── Default Command: Run FastAPI ───────────────────────────────────────────────
# Overridden by docker-compose.yml for the Celery worker service
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
