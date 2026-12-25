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
from .batches import STATUS, dock_batch, has_legacy_identity, load_batch, read_poses
from .library import DEFAULT_LIBRARY, read_library
from .matcha import DEFAULT_GPU_BATCH_TOKENS, INFERENCE_MODES, POSES, MatchaBackend
from .matcha_models import ESM_WEIGHTS, MATCHA_COMMIT, MATCHA_WEIGHTS
from .receptor import check_pdb_numbering, prepare_receptor
from .report import report, write_rows
from .runs import (
    MANIFEST,
    batch_path,
    digest,
    geometry_miss,
    report_hashes,
    verified_records,
    verify_reports,
)
from .search import GLOBAL_POSES, MODES, RADIUS, plan, validate_plan

REPORT_VERSION = 2  # Parent votes ignore atom maps and explicit absolute stereo groups.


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


def _inference_options(args):
    # Preserve the manifest and backend call of the original Matcha path.
    if args.inference != "batched" and (args.search != "global" or args.trace_stages):
        raise ValueError("Regional starts and stage tracing require --inference batched")
    if args.inference == "matcha" and args.gpu_batch_tokens == DEFAULT_GPU_BATCH_TOKENS:
        return {}
    options = {"inference": args.inference, "gpu_batch_tokens": args.gpu_batch_tokens}
    if args.search != "global":
        options["search"] = args.search
    if args.trace_stages:
        options["trace_stages"] = True
    return options


def _settings(args):
    return {
        "version": __version__,
        "matcha": MATCHA_COMMIT,
        "weights": MATCHA_WEIGHTS,
        "esm": ESM_WEIGHTS,
        "rdkit": rdBase.rdkitVersion,
        "poses_per_variant": POSES,
        "library_sha256": digest(args.library),
        "input_sha256": digest(args.receptor),
        "chains": args.chain,
        "batch_size": args.batch_size,
        **_inference_options(args),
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
        check_pdb_numbering(out / "receptor.pdb")
        if args.search != "global":
            settings["regions"] = plan(out / "receptor.pdb")
        if state["settings"] != settings or state["receptor_sha256"] != digest(
            out / "receptor.pdb"
        ):
            raise ValueError("Resume refused: input, models, settings or prepared receptor changed")
        return state
    _new_folder(out)
    prepare_receptor(args.receptor, out / "receptor.pdb", args.chain)
    if args.search != "global":
        settings["regions"] = plan(out / "receptor.pdb")
    (out / "checkpoints").mkdir()
    state = {
        "settings": settings,
        "receptor_sha256": digest(out / "receptor.pdb"),
        "total": len(rows),
        "completed": 0,
        "batches": [],
        "state": "docking",
    }
    _store(out, state)
    return state


def _finish(out, state, records, top_k, method, *, allow_geometry_miss=False):
    state["counts"] = dict(Counter(rec["status"] for rec in records))
    if all("variant_status" in rec for rec in records):
        state["variant_counts"] = dict(
            Counter(outcome for rec in records for outcome in rec["variant_status"].values())
        )
    state["accepted_poses"] = sum(rec["valid_poses"] for rec in records)
    write_rows(out / "fragment_status.csv", STATUS, ([rec[k] for k in STATUS] for rec in records))
    state["state"] = "analyzing"
    _store(out, state)
    if not state["accepted_poses"]:
        state["state"] = "no_valid_poses"
        _store(out, state)
        if allow_geometry_miss and geometry_miss(state, out):
            print(json.dumps({"out": str(out), "sites": 0, "counts": state["counts"]}))
            return
        raise ValueError("No usable poses. See fragment_status.csv")
    poses = list(read_poses(records))
    if len(poses) != state["accepted_poses"]:
        raise ValueError("Pose count mismatch")
    start = time.monotonic()
    summary = report(out, poses, seed=state["settings"]["seed"], top_k=top_k, method=method)
    state["reports"] = report_hashes(out, summary["sites"])
    state["report_version"] = REPORT_VERSION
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
    records = list(verified_records(out, state, rows))
    if len(records) < len(rows):
        backend = MatchaBackend(args.models, args.device, args.seed, **_inference_options(args))
        if "torch" in sys.modules:
            torch = sys.modules["torch"]
            if torch.cuda.is_available():
                state.update(
                    gpu=torch.cuda.get_device_name(args.device), torch=str(torch.__version__)
                )
        for start in range(len(records), len(rows), args.batch_size):
            chunk = rows[start : start + args.batch_size]
            target = batch_path(out, len(state["batches"]))
            before = time.monotonic()
            dock_batch(
                list(enumerate(chunk, start)), args.seed, backend, out / "receptor.pdb", target
            )
            result = load_batch(target, [row.uid for row in chunk])
            records.extend(result)
            state["batches"].append(
                {
                    "count": len(result),
                    "sha256": digest(target),
                    "seconds": round(time.monotonic() - before, 3),
                }
            )
            state["completed"] = len(records)
            _store(out, state)
            print(f"{len(records)}/{len(rows)} fragments processed", file=sys.stderr, flush=True)
    if state["state"] == "complete":
        verify_reports(out, state, require_hashes=False)
        if state.get("report_version", 1) < REPORT_VERSION and any(
            has_legacy_identity(rec) or rec["id"] == "$$$$" for rec in records
        ):
            raise ValueError(
                "Legacy fragment labels may affect these reports. "
                "Run kagiichi analyze into a new directory."
            )
        print(json.dumps({"out": str(out), "sites": state["sites"], "resumed": True}))
        return
    _finish(out, state, records, args.top_k, "kde", allow_geometry_miss=args.allow_geometry_miss)


def analyze(args):
    raw_manifest = (args.run / MANIFEST).read_bytes()
    original = json.loads(raw_manifest)
    if original.get("completed") != original.get("total") or "batches" not in original:
        raise ValueError("Use a prediction run with all docking batches complete")
    pdb = args.run / "receptor.pdb"
    if original["receptor_sha256"] != digest(pdb):
        raise ValueError("Prepared receptor checksum mismatch")
    check_pdb_numbering(pdb)
    validate_plan(original["settings"], pdb)
    records = list(verified_records(args.run, original))
    _new_folder(args.out)
    shutil.copyfile(pdb, args.out / "receptor.pdb")
    state = {k: original[k] for k in ("settings", "total", "completed", "receptor_sha256")}
    state["source_manifest_sha256"] = hashlib.sha256(raw_manifest).hexdigest()
    _finish(args.out, state, records, args.top_k, args.method)


def preview_regions(args):
    """Preview exactly the centers used at inference without a model or a GPU."""
    with tempfile.TemporaryDirectory() as folder:
        receptor = Path(folder) / "receptor.pdb"
        prepare_receptor(args.receptor, receptor, args.chain)
        regions = plan(receptor)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("region", "pose0", "X", "Y", "Z", "radius"))
        for slot, center in enumerate(regions):
            writer.writerow((slot + 1, slot + GLOBAL_POSES, *center, RADIUS))


def _positive(text):
    if int(text) < 1:
        raise argparse.ArgumentTypeError("Expected an integer >= 1")
    return int(text)


def add_inference_arguments(command):
    command.add_argument(
        "--inference", choices=INFERENCE_MODES, default="matcha", help="Inference implementation"
    )
    command.add_argument(
        "--gpu-batch-tokens",
        type=_positive,
        default=DEFAULT_GPU_BATCH_TOKENS,
        help="GPU batch budget in receptor residues plus ligand atoms (default: %(default)s)",
    )
    command.add_argument(
        "--search",
        choices=MODES,
        default="global",
        help=(
            "Use %(default)s (default) for the primary site with all eight poses unrestricted. "
            "Experimental seeded and regional searches require --inference batched."
        ),
    )
    command.add_argument(
        "--trace-stages",
        action="store_true",
        help="Save initial and per-stage centroids and geometry outcomes in batched checkpoints",
    )


def parser():
    root = argparse.ArgumentParser(
        prog="kagiichi", description="Map consensus fragment binding sites"
    )
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="command", required=True)
    dock = commands.add_parser("predict", help="Run blind Matcha docking on a single NVIDIA GPU")
    preview = commands.add_parser("regions", help="Preview receptor-only search centers on CPU")
    preview.add_argument("--out", type=Path, required=True, help="New CSV file")
    for command in (dock, preview):
        command.add_argument("--receptor", type=Path, required=True, help="PDB or mmCIF receptor")
        command.add_argument("--chain", action="append", help="Author chain ID (repeatable)")
    dock.add_argument(
        "--library", type=Path, default=DEFAULT_LIBRARY, help="z_id,smiles or ID,SMILES CSV"
    )
    dock.add_argument("--models", type=Path, default=Path("/models"))
    dock.add_argument("--device", default="cuda:0")
    dock.add_argument("--seed", default=777, type=int)
    dock.add_argument("--batch-size", type=_positive, default=256, help="Fragments per checkpoint")
    add_inference_arguments(dock)
    dock.add_argument("--limit", type=_positive, help="Seeded sample for development")
    dock.add_argument("--resume", action="store_true")
    dock.add_argument(
        "--allow-geometry-miss",
        action="store_true",
        help="Return success if every docked variant failed geometry and none failed inference",
    )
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
        elif args.command == "regions":
            preview_regions(args)
        else:
            analyze(args)
    except (OSError, ValueError, RuntimeError, ImportError, csv.Error, EOFError) as exc:
        print(f"kagiichi: {exc}", file=sys.stderr)
        return 1
    return 0
