# Fine-grained Animal Recognition — GPU Inference Container
# Runs run_tests.py with the exact pinned versions verified locally (cu124).
# Requires Python >=3.11 (satisfied by pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime).
#
# Build:
#   docker build -t animal-recognition .
#
# Run (models/ mounted read-only; test/ mounted for inputs & outputs):
#   docker run --rm --gpus all \
#     -v "${PWD}/models:/app/models:ro" \
#     -v "${PWD}/test:/app/test" \
#     animal-recognition --part both
#
# Fast mode:
#   docker run --rm --gpus all \
#     -v "${PWD}/models:/app/models:ro" \
#     -v "${PWD}/test:/app/test" \
#     animal-recognition --part 1 --fast
#
# Notes:
# - Never bake .env or Dataset/ into the image (blocked by .dockerignore).
# - For a CPU-only image, swap the base image to python:3.11-slim and install
#   torch==2.6.0 / torchvision==0.21.0 from https://download.pytorch.org/whl/cpu
#   before installing the rest of requirements.txt.

FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    TORCH_HOME=/tmp/torch \
    HF_HOME=/tmp/huggingface \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Runtime shared libraries required by opencv-python (pulled by ultralytics)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies before copying source code to maximize layer caching.
# Skip ipykernel since the container runs run_tests.py headless.
# torch==2.6.0 and torchvision==0.21.0 match the preinstalled +cu124 wheels.
COPY requirements.txt .
RUN grep -vE '^(ipykernel)([=<>!~]|$)' requirements.txt | pip install --no-cache-dir -r /dev/stdin

# Copy runtime scripts and prepare standard mount points
COPY run_tests.py download_models.py ./
COPY assets/ ./assets/
RUN mkdir -p /app/models /app/test/images /app/test/anchor /app/test/gallery /app/test/outputs

ENTRYPOINT ["python", "run_tests.py"]
CMD ["--part", "both"]
