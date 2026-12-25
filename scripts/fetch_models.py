"""Fetch the pinned Matcha (CC BY-NC 4.0) and ESM2 (MIT) files before offline inference."""

import argparse
import shutil
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kagiichi.matcha_models import CHECKSUMS, model_url, valid


def fetch(models: Path) -> None:
    for name, checksum in CHECKSUMS.items():
        target = models / name
        if valid(target, checksum):
            continue
        print(f"Downloading {name}", flush=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, delete_on_close=False) as stream:
            with urlopen(model_url(name), timeout=120) as response:
                shutil.copyfileobj(response, stream)
            stream.close()
            temporary = Path(stream.name)
            if not valid(temporary, checksum):
                raise ValueError(f"SHA-256 mismatch for {name}")
            temporary.chmod(0o644)
            temporary.replace(target)
    print(f"Verified {len(CHECKSUMS)} model files in {models}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("/models"))
    fetch(parser.parse_args().models)
