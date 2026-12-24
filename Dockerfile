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
COPY scripts/trace_gpcr.py scripts/compare_search.py scripts/
COPY src/ src/
RUN chmod 0755 scripts && chmod 0644 scripts/*.py \
    && pip install --no-deps . && pip check \
    && python -c "from kagiichi.matcha_runtime import Runtime; from kagiichi.library import DEFAULT_LIBRARY; assert DEFAULT_LIBRARY.is_file()" \
    && kagiichi --version
# --user can supply a host UID absent from /etc/passwd. TorchInductor needs a
# name for its per-container cache, even before the first CUDA kernel runs.
ENV USER=kagiichi
USER 10003:10003
RUN HOME=/tmp python scripts/fetch_models.py --help >/dev/null \
    && HOME=/tmp python scripts/benchmark_gpcr.py --help >/dev/null \
    && HOME=/tmp python scripts/compare_search.py --help >/dev/null \
    && HOME=/tmp kagiichi regions --help >/dev/null \
    && HOME=/tmp python -c "import torch; torch.compile(torch.nn.Identity())"
USER root
ENTRYPOINT ["python", "-m", "kagiichi"]
