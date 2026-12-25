"""Immutable inputs for Matcha and ESM2. Independent of the GPU stack."""

import hashlib
from pathlib import Path

MATCHA_COMMIT = "24f1578d5e5d56a5b81d0e9ca9a7563596fcfa7f"
MATCHA_WEIGHTS = "717620ec837f60b84caca957d0668e84a3d5effa"
ESM_WEIGHTS = "6fbf070e65b0b7291e7bbcd451118c216cff79d8"

CHECKSUMS = {
    "matcha_pipeline/stage1/model.safetensors": "f56435f988c20a3df29becb4637d7872248d292925519241788b2f09f3adfa3b",
    "matcha_pipeline/stage2/model.safetensors": "19f56e89060cef0798bf12a3907f3bb531727db1c6f6a5fbfb2a0e9bd698b328",
    "matcha_pipeline/stage3/model.safetensors": "81d7b7ff3a205820a1b6270fe6f0406b50244de1be405172a56f466dc45916a4",
    "esm2/model.safetensors": "e35647818e0e064351d4531ed480d225a002567b4b2b93ad3a9246d753150fc0",
    "esm2/config.json": "ae07364efa51e0fa1d81da3fe608f6d948abdbbb69785ba6e1df379a458e58ee",
    "esm2/special_tokens_map.json": "3aedcd4211c0d43aec4e607ff60a63255f3174ead795e997350f09a5f8cd9ee1",
    "esm2/tokenizer_config.json": "7e9161ecdb548ec45a41cbc6b24aa4476fdd418461f491c4207baa99419a29ad",
    "esm2/vocab.txt": "0b82cc0a7c7cf9e567b1e5892d793285b9fbae822c964ca48696f7db44598e03",
}


def model_url(name: str) -> str:
    if name.startswith("esm2/"):
        path = name.removeprefix("esm2/")
        return f"https://huggingface.co/biohub/esm2_t12_35M_UR50D/resolve/{ESM_WEIGHTS}/{path}"
    return f"https://huggingface.co/LigandPro/Matcha/resolve/{MATCHA_WEIGHTS}/{name}"


def valid(path: Path, checksum: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == checksum


def verify_models(models: Path) -> None:
    for name, checksum in CHECKSUMS.items():
        if not valid(models / name, checksum):
            raise RuntimeError(
                f"Missing or corrupt model file: {models / name}. "
                f"Run python scripts/fetch_models.py --models {models}"
            )
