"""Blind docking, resumable batch bookkeeping and CPU-only reanalysis."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from rdkit import rdBase

from . import __version__
from .batches import STATUS, dock_batch, load_batch, read_poses
from .library import DEFAULT_LIBRARY, read_library
from .matcha import POSES, MatchaBackend
from .matcha_models import ESM_WEIGHTS, MATCHA_COMMIT, MATCHA_WEIGHTS
from .receptor import prepare_receptor
from .report import report, write_rows

MANIFEST = "run_manifest.json"


def _digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _store(out, state):
    # Readers only see completed updates, even when a job is preempted.
    with tempfile.NamedTemporaryFile(mode="w", dir=out, delete=False, encoding="utf-8") as stream:
        json.dump(state, stream, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(stream.name, out / MANIFEST)


def _new_folder(path):
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"Output directory is not empty: {path}. Use a new directory or --resume.")


def _settings(args):
    return {
        "version": __version__,
        "matcha": MATCHA_COMMIT,
        "weights": MATCHA_WEIGHTS,
        "esm": ESM_WEIGHTS,
        "rdkit": rdBase.rdkitVersion,
        "poses_per_variant": POSES,
        "library_sha256": _digest(args.library),
        "input_sha256": _digest(args.receptor),
        "chains": args.chain,
        "batch_size": args.batch_size,
        "limit": args.limit,
        "seed": args.seed,
        "device": args.device,
        "top_k": args.top_k,
    }


def _state(args, rows):
    out = args.out
    settings = _settings(args)
    if args.resume and (out / MANIFEST).exists():
        state = json.loads((out / MANIFEST).read_text())
        if "batches" not in state:
            raise ValueError("Resume requires the original prediction directory, not a reanalysis")
        if state["settings"] != settings or state["receptor_sha256"] != _digest(
            out / "receptor.pdb"
        ):
            raise ValueError("Resume refused: input, models, settings or prepared receptor changed")
        return state
    _new_folder(out)
    prepare_receptor(args.receptor, out / "receptor.pdb", args.chain)
    (out / "checkpoints").mkdir()
    state = {
        "settings": settings,
        "receptor_sha256": _digest(out / "receptor.pdb"),
        "total": len(rows),
        "completed": 0,
        "batches": [],
        "state": "docking",
    }
    _store(out, state)
    return state


def _batch_path(root, index):
    return root / "checkpoints" / f"{index:06d}.json.gz"


def _load(root, state, rows=None):
    records = []
    for index, metadata in enumerate(state["batches"]):
        file = _batch_path(root, index)
        if _digest(file) != metadata["sha256"]:
            raise ValueError(f"Corrupt checkpoint: {file}")
        start = len(records)
        chunk = load_batch(
            file, None if rows is None else [r.uid for r in rows[start : start + metadata["count"]]]
        )
        if len(chunk) != metadata["count"]:
            raise ValueError(f"Incomplete checkpoint: {file}")
        records.extend(chunk)
    if len(records) != state["completed"] or len(records) > state["total"]:
        raise ValueError("Checkpoint count mismatch")
    return records


def _reports(out, sites):
    files = ["sites.csv", "viewer.html", "fragment_status.csv"]
    for rank in range(1, sites + 1):
        folder = f"sites/{rank:02d}"
        for name in ("box.csv", "pharmacophores.csv", "residues.csv", "representative_poses.sdf"):
            files.append(f"{folder}/{name}")
        if (out / folder / "kagiana.csv").is_file():
            files.append(f"{folder}/kagiana.csv")
    return {name: _digest(out / name) for name in files}


def _finish(out, state, records, top_k, method):
    state["counts"] = dict(Counter(rec["status"] for rec in records))
    state["accepted_poses"] = sum(rec["valid_poses"] for rec in records)
    write_rows(out / "fragment_status.csv", STATUS, ([rec[k] for k in STATUS] for rec in records))
    state["state"] = "analyzing"
    _store(out, state)
    if not state["accepted_poses"]:
        state["state"] = "no_valid_poses"
        _store(out, state)
        raise ValueError("No usable poses. See fragment_status.csv")
    poses = list(read_poses(records))
    if len(poses) != state["accepted_poses"]:
        raise ValueError("Pose count mismatch")
    start = time.monotonic()
    summary = report(out, poses, seed=state["settings"]["seed"], top_k=top_k, method=method)
    state["reports"] = _reports(out, summary["sites"])
    state.update(summary, state="complete", analysis_seconds=round(time.monotonic() - start, 3))
    _store(out, state)
    print(json.dumps({"out": str(out), **summary}, ensure_ascii=False))


def predict(args):
    rows = read_library(args.library)
    if args.limit:
        # A random subset avoids measuring only the first vendor series.
        import random

        indices = sorted(
            random.Random(args.seed).sample(range(len(rows)), min(args.limit, len(rows)))
        )
        rows = [rows[i] for i in indices]
    out = args.out
    state = _state(args, rows)
    records = _load(out, state, rows)
    if len(records) < len(rows):
        backend = MatchaBackend(args.models, args.device, args.seed)
        if "torch" in sys.modules:
            torch = sys.modules["torch"]
            if torch.cuda.is_available():
                state.update(
                    gpu=torch.cuda.get_device_name(args.device), torch=str(torch.__version__)
                )
        for start in range(len(records), len(rows), args.batch_size):
            chunk = rows[start : start + args.batch_size]
            target = _batch_path(out, len(state["batches"]))
            before = time.monotonic()
            dock_batch(
                list(enumerate(chunk, start)), args.seed, backend, out / "receptor.pdb", target
            )
            result = load_batch(target, [row.uid for row in chunk])
            records.extend(result)
            state["batches"].append(
                {
                    "count": len(result),
                    "sha256": _digest(target),
                    "seconds": round(time.monotonic() - before, 3),
                }
            )
            state["completed"] = len(records)
            _store(out, state)
            print(f"{len(records)}/{len(rows)} fragments processed", file=sys.stderr, flush=True)
    if state["state"] == "complete":
        try:
            reports = _reports(out, state["sites"])
        except FileNotFoundError as exc:
            raise ValueError(
                f"Missing report {exc.filename}. Run kagiichi analyze into a new directory."
            ) from exc
        if "reports" in state and reports != state["reports"]:
            raise ValueError("Reports changed. Run kagiichi analyze into a new directory.")
        print(json.dumps({"out": str(out), "sites": state["sites"], "resumed": True}))
        return
    _finish(out, state, records, args.top_k, "kde")


def analyze(args):
    original = json.loads((args.run / MANIFEST).read_text())
    if original.get("completed") != original.get("total") or "batches" not in original:
        raise ValueError("Use a prediction run with all docking batches complete")
    pdb = args.run / "receptor.pdb"
    if original["receptor_sha256"] != _digest(pdb):
        raise ValueError("Prepared receptor checksum mismatch")
    records = _load(args.run, original)
    _new_folder(args.out)
    shutil.copyfile(pdb, args.out / "receptor.pdb")
    state = {k: original[k] for k in ("settings", "total", "completed", "receptor_sha256")}
    state["source_manifest_sha256"] = _digest(args.run / MANIFEST)
    _finish(args.out, state, records, args.top_k, args.method)


def _positive(text):
    if int(text) < 1:
        raise argparse.ArgumentTypeError("Expected an integer >= 1")
    return int(text)


def parser():
    root = argparse.ArgumentParser(
        prog="kagiichi", description="Map consensus fragment binding sites"
    )
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="command", required=True)
    dock = commands.add_parser("predict", help="Run blind Matcha docking on a single NVIDIA GPU")
    dock.add_argument("--receptor", type=Path, required=True, help="PDB or mmCIF receptor")
    dock.add_argument("--chain", action="append", help="Author chain ID (repeatable)")
    dock.add_argument(
        "--library", type=Path, default=DEFAULT_LIBRARY, help="z_id,smiles or ID,SMILES CSV"
    )
    dock.add_argument("--models", type=Path, default=Path("/models"))
    dock.add_argument("--device", default="cuda:0")
    dock.add_argument("--seed", default=777, type=int)
    dock.add_argument("--batch-size", type=_positive, default=256)
    dock.add_argument("--limit", type=_positive, help="Seeded sample for development")
    dock.add_argument("--resume", action="store_true")
    replay = commands.add_parser("analyze", help="Analyze saved final poses without a GPU")
    replay.add_argument("--run", type=Path, required=True)
    replay.add_argument("--method", choices=("kde", "dbscan", "hdbscan"), default="kde")
    for cmd in (dock, replay):
        cmd.add_argument("--top-k", type=_positive, default=5)
        cmd.add_argument("--out", type=Path, required=True)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "predict":
            if args.seed < 0:
                raise ValueError("Seed must be nonnegative")
            predict(args)
        else:
            analyze(args)
    except (OSError, ValueError, RuntimeError, ImportError, csv.Error, EOFError) as exc:
        print(f"kagiichi: {exc}", file=sys.stderr)
        return 1
    return 0
