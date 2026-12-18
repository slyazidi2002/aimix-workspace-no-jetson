# Use NVIDIA's official PyTorch image designed specifically for Jetson architecture
FROM nvcr.io/nvidia/l4t-jetpack:r36.4.0

WORKDIR /app
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-dev \
    libgl1 libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/*
    

# Install Python requirements
COPY requirements.txt .
RUN pip3 uninstall -y torch torchvision torchaudio timm open_clip_torch || true
RUN PIP_INDEX_URL=https://pypi.org/simple/ PIP_EXTRA_INDEX_URL= pip3 install --no-cache-dir -r requirements.txt

# --- THE FIX: Purge ChromaDB's hidden CPU-only onnxruntime ---
RUN pip3 uninstall -y onnxruntime onnxruntime-gpu

# NEW — Jetson-built onnxruntime-gpu (TensorRT/CUDA EPs), matched to
# JetPack 6.2 / CUDA 12.6.
RUN pip3 install --no-cache-dir --default-timeout=2000\
    --extra-index-url https://pypi.jetson-ai-lab.io/jp6/cu126/+simple/ \
    onnxruntime-gpu==1.24.0


# Copy the rest of your backend code (main.py, the checkpoints folder, etc.)
COPY . .

# Expose the API port
EXPOSE 8000

# Start the server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
