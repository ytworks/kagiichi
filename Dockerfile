# Linux/amd64. The PyPI torch 2.9.1 wheel installs the CUDA 12.8 runtime.
# Matcha code and checkpoints are CC BY-NC 4.0. Weights are mounted separately.
FROM python:3.12-slim-bookworm

ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates libxrender1 libxext6 libsm6 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install torch==2.9.1 torchvision==0.24.1 \
    && python -c "import torch; assert torch.version.cuda == '12.8'"
RUN pip install rdkit==2026.9.3 prody==2.6.1 posebusters==0.6.5 pandas==2.3.3 \
        "matcha @ https://github.com/LigandPro/Matcha/archive/24f1578d5e5d56a5b81d0e9ca9a7563596fcfa7f.zip" \
    && python -c "from matcha.models import MatchaModel; from matcha.utils.posebusters_utils import calc_posebusters"

COPY pyproject.toml LICENSE README.md ./
COPY data/enamine/desalted.csv data/enamine/
COPY scripts/fetch_models.py scripts/benchmark_gpcr.py scripts/
COPY src/ src/
RUN pip install '.[compare]' && pip check
ENTRYPOINT ["python", "-m", "kagiichi"]
