# VRD-IU Track B: Qwen3-VL + Grounding DINO Fine-tuning
FROM nvidia/cuda:12.1-cudnn8-devel-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.11 \
    python3.11-venv \
    python3-pip \
    git \
    wget \
    curl \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.11 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

# Upgrade pip
RUN python -m pip install --upgrade pip

# Install PyTorch with CUDA support
RUN pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install core ML libraries
RUN pip install \
    transformers>=4.45.0 \
    accelerate>=0.34.0 \
    peft>=0.13.0 \
    bitsandbytes>=0.44.0 \
    datasets>=3.0.0 \
    safetensors>=0.4.0 \
    sentencepiece \
    protobuf

# Install Qwen3-VL dependencies
RUN pip install \
    qwen-vl-utils \
    torchvision \
    av \
    decord

# Install Grounding DINO dependencies
RUN pip install \
    groundingdino-py \
    supervision

# Install evaluation and utilities
RUN pip install \
    numpy \
    pandas \
    pillow \
    opencv-python \
    matplotlib \
    seaborn \
    scikit-learn \
    tqdm \
    kaggle \
    pycocotools \
    ensemble-boxes

# Install FastAPI for serving
RUN pip install \
    fastapi \
    uvicorn \
    python-multipart

# Create working directories
RUN mkdir -p /workspace /data /outputs /root/.kaggle

# Set working directory
WORKDIR /workspace

# Default command
CMD ["bash"]
