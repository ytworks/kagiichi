"""Check the same persisted run artifacts for resume, replay and evaluation."""

import csv
import hashlib
import json
from collections import Counter
from itertools import repeat
from pathlib import Path

from .batches import STATUS, load_batch
from .matcha import POSES

MANIFEST = "run_manifest.json"


def geometry_miss(state, out: Path):
    """At least one variant was evaluated and no attempted inference failed."""
    if state.get("state") != "no_valid_poses" or state.get("accepted_poses") != 0:
        return False
    if state.get("sites", 0) != 0:
        raise ValueError(f"{out.name}: sites recorded without accepted poses")
    counts = state.get("counts", {})
    variants = state.get("variant_counts", counts)  # Earlier runs have only per-fragment totals.
    for group in (counts, variants):
        if (
            not isinstance(group, dict)
            or not group.keys() <= {"geometry_rejected", "preparation_failed"}
            or not all(type(n) is int and n >= 0 for n in group.values())
            or not group.get("geometry_rejected")
        ):
            return False
    check_empty_prediction(state, out)
    return True


def _status_numbers(row, out):
    if not row["variants"].isdecimal() or not row["valid_poses"].isdecimal():
        raise ValueError(f"{out.name}: invalid fragment counts for {row['id']}")
    n, poses = int(row["variants"]), int(row["valid_poses"])
    outcome = row["status"]
    # Parsing can fail before stereoisomer enumeration, leaving zero variants.
    if (
        outcome not in {"ok", "partial", "geometry_rejected", "preparation_failed"}
        or (not n and outcome != "preparation_failed")
        or (poses > 0) != (outcome in {"ok", "partial"})
        or poses > (n - int(outcome == "partial")) * POSES
    ):
        raise ValueError(f"{out.name}: inconsistent fragment counts for {row['id']}")
    return n, poses


def check_empty_prediction(state, out: Path):
    """Never report a failed inference as evidence that a receptor lacks a site."""
    variants = state.get("variant_counts", {})
    if not isinstance(variants, dict) or variants.get("inference_failed"):
        raise ValueError(f"{out.name}: inference failures in empty prediction")
    status = out / "fragment_status.csv"
    if not status.is_file():
        raise ValueError(f"Missing {status}. Cannot verify empty prediction.")
    observed = Counter()
    seen = set()
    total_variants = accepted = failed_preparation = 0
    minimum_ok = maximum_ok = 0
    # All-rejected runs have no report hashes. Compare their CSV to each
    # checkpoint in order, including the ID and reason, even when totals agree.
    check_batches = "batches" in state and (
        "reports" not in state or state["state"] == "no_valid_poses"
    )
    records = verified_records(out, state) if check_batches else repeat(None)
    saved_variants = Counter()
    with status.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        for row, record in zip(rows, records, strict=check_batches):
            if None in row or any(row.get(field) is None for field in STATUS):
                raise ValueError(f"{out.name}: incomplete fragment status record")
            if not row["id"].strip() or row["id"] in seen:
                raise ValueError(f"{out.name}: missing or duplicate fragment ID")
            seen.add(row["id"])
            outcome = row["status"]
            observed[outcome] += 1
            if outcome == "inference_failed":
                raise ValueError(f"{out.name}: inference failures in empty prediction")
            n, poses = _status_numbers(row, out)
            if record is not None:
                if any(row[k] != str(record.get(k, "")) for k in STATUS):
                    raise ValueError(
                        f"{out.name}: fragment status differs from checkpoint for {row['id']}"
                    )
                saved_variants.update(record.get("variant_status", {}).values())
            total_variants += n
            accepted += poses
            minimum_ok += (poses + POSES - 1) // POSES
            maximum_ok += min(poses, n - int(outcome == "partial"))
            if outcome == "preparation_failed":
                failed_preparation += n
            # Older runs could classify a numerical failure or a failed sibling
            # variant as a geometry rejection. Ambiguous records need a rerun.
            reason = row["reason"]
            if outcome == "geometry_rejected" and f"nonfinite={POSES}" in reason:
                raise ValueError(f"{out.name}: no finite coordinates. Rerun prediction.")
            if "variant_counts" not in state and (
                outcome == "partial" or (outcome == "geometry_rejected" and n != 1 and reason)
            ):
                raise ValueError(f"{out.name}: ambiguous legacy stereo failure. Rerun prediction.")
    if (
        not observed
        or observed != state.get("counts")
        or any(type(state.get(k)) is not int for k in ("total", "completed", "accepted_poses"))
        or observed.total() != state.get("completed")
        or observed.total() != state.get("total")
        or accepted != state.get("accepted_poses")
        or bool(accepted) != (state["state"] == "complete")
    ):
        raise ValueError(f"{out.name}: fragment status counts differ from manifest")
    if check_batches and "variant_counts" in state and saved_variants != variants:
        raise ValueError(f"{out.name}: variant counts differ from checkpoints")
    # Sibling variants can have different outcomes. The CSV constrains the
    # per-outcome counts but does not generally determine them exactly.
    if "variant_counts" in state and (
        not variants.keys() <= {"ok", "geometry_rejected", "preparation_failed", "inference_failed"}
        or not all(type(n) is int and n >= 0 for n in variants.values())
        or sum(variants.values()) != total_variants
        or variants.get("geometry_rejected", 0) < observed["geometry_rejected"]
        or variants.get("preparation_failed", 0) < failed_preparation + observed["partial"]
        or not minimum_ok <= variants.get("ok", 0) <= maximum_ok
    ):
        raise ValueError(f"{out.name}: variant counts differ from manifest")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def batch_path(root, index):
    return root / "checkpoints" / f"{index:06d}.json.gz"


def verified_records(root, state, rows=None):
    """Stream one batch at a time so evaluation need not retain the entire pose cloud."""
    offset = 0
    if not isinstance(state.get("batches"), list):
        raise ValueError("Missing checkpoint list")
    for index, metadata in enumerate(state["batches"]):
        file = batch_path(root, index)
        if not isinstance(metadata, dict) or digest(file) != metadata.get("sha256"):
            raise ValueError(f"Corrupt checkpoint: {file}")
        count = metadata.get("count")
        if type(count) is not int or count < 1:
            raise ValueError(f"Invalid checkpoint count: {file}")
        ids = None if rows is None else [r.uid for r in rows[offset : offset + count]]
        chunk = load_batch(file, ids)
        if len(chunk) != count:
            raise ValueError(f"Incomplete checkpoint: {file}")
        yield from chunk
        offset += count
    if offset != state["completed"] or offset > state["total"]:
        raise ValueError("Checkpoint count mismatch")


def report_hashes(out, sites):
    files = ["sites.csv", "viewer.html", "fragment_status.csv"]
    for rank in range(1, sites + 1):
        folder = f"sites/{rank:02d}"
        for name in ("box.csv", "pharmacophores.csv", "residues.csv", "representative_poses.sdf"):
            files.append(f"{folder}/{name}")
        if (out / folder / "kagiana.csv").is_file():
            files.append(f"{folder}/kagiana.csv")
    return {name: digest(out / name) for name in files}


def verify_reports(out, state, *, require_hashes=True):
    sites = state.get("sites")
    if type(sites) is not int or sites < 0 or sites > state.get("top_k", 0):
        raise ValueError("Invalid site count")
    with (out / "sites.csv").open(encoding="utf-8", newline="") as stream:
        if sum(1 for _ in csv.DictReader(stream, strict=True)) != sites:
            raise ValueError("Site count differs from manifest")
    actual = report_hashes(out, sites)
    if (require_hashes or "reports" in state) and actual != state.get("reports"):
        raise ValueError("Reports changed. Run kagiichi analyze into a new directory.")


def verify_prediction(out: Path, run: dict, rows, receptor_hash: str, source: Path | None):
    """Bind scored exports to their receptor, original run and ordered fragment IDs."""
    verify_reports(out, run)
    if run["sites"] == 0:
        check_empty_prediction(run, out)
    if run.get("receptor_sha256") != receptor_hash or digest(out / "receptor.pdb") != receptor_hash:
        raise ValueError("Receptor does not match benchmark input")
    if "source_manifest_sha256" in run:
        if source is None or "batches" in run:
            raise ValueError(
                "Reanalysis requires --source-predictions pointing to the original runs"
            )
        raw = (source / MANIFEST).read_bytes()
        if hashlib.sha256(raw).hexdigest() != run["source_manifest_sha256"]:
            raise ValueError("Source manifest checksum mismatch")
        original = json.loads(raw)
        if not isinstance(original, dict) or "source_manifest_sha256" in original:
            raise ValueError("Expected an original prediction")
        for key in ("settings", "total", "completed", "receptor_sha256"):
            if original.get(key) != run[key]:
                raise ValueError(f"Reanalysis differs from source: {key}")
        if digest(source / "receptor.pdb") != receptor_hash:
            raise ValueError("Source receptor mismatch")
    else:
        source, original = out, run

    counts = Counter()
    variants = Counter()
    has_variant_status = True
    accepted = 0
    for rec in verified_records(source, original, rows):
        counts[rec["status"]] += 1
        accepted += rec["valid_poses"]
        if "variant_status" in rec:
            variants.update(rec["variant_status"].values())
        else:
            has_variant_status = False
    if (variants if has_variant_status else None) != run.get("variant_counts"):
        raise ValueError("Checkpoint variant counts differ from manifest")
    if not accepted or accepted != run.get("accepted_poses") or counts != run.get("counts"):
        raise ValueError("Checkpoint results differ from manifest")
