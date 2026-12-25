"""Render a self-contained 3Dmol.js report from the public docking outputs."""

import base64
import csv
import hashlib
import io
import json
from importlib.resources import files
from pathlib import Path
from string import Template

# https://registry.npmjs.org/3dmol/-/3dmol-2.5.5.tgz, package/build/3Dmol-min.js
_LIBRARY_SHA256 = "f7cc78921ae72e7623e89cdd111434f58c2efddd2ffda1cd212644b406fb8016"
_BOX_COLUMNS = ["X", "Y", "Z", "DX", "DY", "DZ"]


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _poses(path: Path) -> list[dict[str, str]]:
    poses = []
    with path.open(encoding="utf-8") as stream:
        # The title is a fragment ID and can itself be "$$$$".
        for title in stream:
            lines = []
            for line in stream:
                if line.rstrip() == "$$$$":
                    break
                lines.append(line)
            if not lines and not title.strip():
                continue
            # Only give the molecular graph to 3Dmol. SDF properties can override styles.
            mol, end, _ = "".join(lines).partition("\nM  END")
            if not end:
                raise ValueError(f"Missing M  END in {path}")
            poses.append({"id": title.rstrip("\n"), "mol": f"Pose\n{mol}{end}\n"})
    return poses


def _site(out: Path, summary: dict[str, str]) -> dict:
    rank = int(summary["rank"])
    folder = out / "sites" / f"{rank:02d}"
    # Use the exact file consumed by ankyra for both the visual box and the download.
    box = (folder / "box.csv").read_bytes().decode("utf-8")
    header, values = csv.reader(io.StringIO(box))
    if header != _BOX_COLUMNS or len(values) != 6:
        raise ValueError(f"Invalid box in {folder}")
    numbers = [float(value) for value in values]
    if min(numbers[3:]) <= 0:
        raise ValueError(f"Invalid box lengths in {folder}")
    features = [
        {
            "id": row["feature_id"],
            "type": row["feature_type"],
            "center": [float(row[axis]) for axis in "XYZ"],
            "radius": float(row["radius"]),
            "fragments": int(row["n_fragments"]),
            "scaffolds": int(row["n_scaffolds"]),
            "residues": row["residues"],
        }
        for row in _rows(folder / "pharmacophores.csv")
    ]
    return {
        "rank": rank,
        "score": float(summary["score"]),
        "fragments": int(summary["n_fragments"]),
        "scaffolds": int(summary["n_scaffolds"]),
        "stability": float(summary["stability"]),
        "box": box,
        "center": numbers[:3],
        "size": numbers[3:],
        "features": features,
        "residues": _rows(folder / "residues.csv"),
        "poses": _poses(folder / "representative_poses.sdf"),
    }


def _script_hash(text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return "'sha256-" + base64.b64encode(digest).decode("ascii") + "'"


def write_viewer(out: Path) -> None:
    """Write viewer.html next to sites.csv, including the protein when there are no sites."""
    assets = files("kagiichi").joinpath("assets")

    def asset(name: str) -> str:
        return assets.joinpath(name).read_text(encoding="utf-8")

    library = asset("3Dmol-min.js")
    if hashlib.sha256(library.encode("utf-8")).hexdigest() != _LIBRARY_SHA256:
        raise ValueError("Unexpected 3Dmol.js bundle")
    notices = asset("3Dmol-min.js.LICENSE.txt") + "/*\n" + asset("3Dmol-LICENSE.txt") + "\n*/\n"
    library = notices + library
    script = asset("viewer.js")
    data = {
        "pdb": (out / "receptor.pdb").read_text(encoding="utf-8"),
        "sites": [_site(out, row) for row in _rows(out / "sites.csv")],
    }
    # Raw-text script elements terminate even on a </script> inside a JSON string.
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    html = Template(asset("viewer.html")).substitute(
        library=library,
        script=script,
        hashes=f"{_script_hash(library)} {_script_hash(script)}",
        css=asset("viewer.css"),
        data=payload,
    )
    (out / "viewer.html").write_text(html, encoding="utf-8")
