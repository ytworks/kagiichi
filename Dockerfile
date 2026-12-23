# Linux/amd64. The PyPI torch 2.9.1 wheel installs the CUDA 12.8 runtime.
# Matcha code and checkpoints are CC BY-NC 4.0. Weights are mounted separately.
FROM python:3.12-slim-bookworm

ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates libxrender1 libxext6 libsm6 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY docker/gpu.txt /app/docker/
RUN pip install -r docker/gpu.txt \
    && python -c "import torch; assert torch.version.cuda == '12.8'"

COPY pyproject.toml LICENSE README.md ./
COPY data/enamine/desalted.csv data/enamine/
COPY scripts/fetch_models.py scripts/benchmark_gpcr.py scripts/
COPY src/ src/
RUN pip install --no-deps . && pip check \
    && python -c "from kagiichi.matcha_runtime import Runtime; from kagiichi.library import DEFAULT_LIBRARY; assert DEFAULT_LIBRARY.is_file()" \
    && kagiichi --version
ENTRYPOINT ["python", "-m", "kagiichi"]
