"""Replayable docking batches. A batch is complete only after an atomic rename."""

import gzip
import json
import re
import tempfile
from pathlib import Path

import numpy as np
from rdkit import Chem

from .density import Pose
from .library import embed, identity, parse_fragment, scaffold_for_parent, variants
from .matcha import POSES

STATUS = ("id", "status", "variants", "valid_poses", "reason")


def _dock(backend, ligands, receptor, scratch, errors):
    """Bisect a bad batch, retaining successful ligands and reporting individual failures."""
    if not ligands:
        return {}
    try:
        result = backend.dock(ligands, receptor, scratch)
        if result.keys() != ligands.keys():
            raise ValueError("Incomplete set of Matcha molecule IDs")
        return result
    except (ValueError, RuntimeError) as exc:
        if len(ligands) == 1:
            # Keeping the original exception would pin the traceback and its GPU tensors.
            category = RuntimeError if isinstance(exc, RuntimeError) else ValueError
            errors[next(iter(ligands))] = category(str(exc))
            return {}
    # Leave the exception scope before retrying to release any GPU tensors held in frames.
    keys = list(ligands)
    mid = len(keys) // 2
    result = {}
    for group in (keys[:mid], keys[mid:]):
        result.update(_dock(backend, {k: ligands[k] for k in group}, receptor, scratch, errors))
    return result


def _prepare(rows, seed):
    ligands, records = {}, []
    for i, row in rows:
        record = {"id": row.uid, "variant_status": {}, "errors": [], "variants": 0, "poses": []}
        records.append(record)
        try:
            mol = parse_fragment(row.smiles)
            record["parent"], record["scaffold"] = identity(mol)
            expanded = variants(mol)
            record["variants"] = len(expanded)
        except (ValueError, RuntimeError) as exc:
            record["errors"].append(str(exc))
            continue
        for j, variant in enumerate(expanded):
            key = f"f{i}v{j}"
            try:
                ligands[key] = embed(variant, seed + i * 65537 + j)
                record["variant_status"][key] = "prepared"
            except (ValueError, RuntimeError) as exc:
                record["variant_status"][key] = "preparation_failed"
                record["errors"].append(f"{key}: {exc}")
    return records, ligands


def dock_batch(rows, seed, backend, receptor, target: Path):
    records, ligands = _prepare(rows, seed)
    errors = {}
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        scratch = Path(directory)
        predicted = _dock(backend, ligands, receptor, scratch, errors)
        if (
            errors
            and not predicted
            and all(isinstance(err, RuntimeError) for err in errors.values())
        ):
            raise RuntimeError(
                f"Whole batch failed. Retry with --resume. {next(iter(errors.values()))}"
            )
        for rec in records:
            outcomes = rec["variant_status"]
            traces = getattr(backend, "traces", None)
            if traces is not None:
                # Consume only successful results from the final retry for each variant.
                rec["trace"] = {}
                for key in outcomes:
                    trace = traces.pop(key, None)
                    if key in predicted:
                        if trace is None or len(trace) != POSES:
                            raise ValueError(f"Incomplete stage trace for {key}")
                        rec["trace"][key] = trace
            rejected = []
            for key, outcome in outcomes.items():
                if outcome == "preparation_failed":
                    continue
                reason = getattr(backend, "rejections", {}).pop(key, None)
                if key in errors:
                    outcomes[key] = "inference_failed"
                    rec["errors"].append(f"{key}: {errors[key]}")
                    continue
                poses = predicted[key]
                outcomes[key] = "ok" if poses else "geometry_rejected"
                if not poses and reason:
                    rejected.append(f"{key}: {reason}")
                if len(poses) > POSES:
                    raise ValueError(f"Unexpected pose count for {key}")
                if poses:
                    rec["poses"].append(
                        {
                            "mol": Chem.MolToMolBlock(poses[0]),
                            "xyz": [mol.GetConformer().GetPositions().tolist() for mol in poses],
                        }
                    )
            rec["valid_poses"] = sum(len(group["xyz"]) for group in rec["poses"])
            if rec["valid_poses"]:
                rec["status"] = "partial" if rec["errors"] else "ok"
            elif "inference_failed" in outcomes.values():
                rec["status"] = "inference_failed"
            elif "geometry_rejected" in outcomes.values():
                rec["status"] = "geometry_rejected"
            else:
                rec["status"] = "preparation_failed"
            rec["reason"] = " | ".join(rec.pop("errors") + rejected)
        temporary = scratch / "batch.json.gz"
        with gzip.open(temporary, "wt", encoding="utf-8") as stream:
            json.dump(records, stream, separators=(",", ":"), allow_nan=False)
        temporary.replace(target)


def load_batch(target, expected_ids):
    with gzip.open(target, "rt", encoding="utf-8") as stream:
        records = json.load(stream)
    if expected_ids is not None and [rec["id"] for rec in records] != expected_ids:
        raise ValueError(f"Unexpected molecule IDs in {target}")
    return records


def _normalized_record(record):
    # Use the saved parent, since a pose represents only one stereoisomer.
    parent = record.get("parent", "")
    if re.search(r":\d+\]|a:", parent):  # [OH:1] or |a:1|
        parent, scaffold = identity(parse_fragment(parent))
    elif "[" in record.get("scaffold", ""):
        # Older scaffolds can retain bracketed hydrogens (e.g. [CH]=C1CCCCC1).
        scaffold = scaffold_for_parent(parent)
        if scaffold == record["scaffold"]:
            return record
    else:
        return record
    return dict(record, parent=parent, scaffold=scaffold)


def has_legacy_identity(record) -> bool:
    return _normalized_record(record) is not record


def read_poses(records):
    from collections import Counter

    records = [_normalized_record(rec) for rec in records]
    copies = Counter(rec.get("parent") for rec in records)
    for rec in records:
        for group in rec["poses"]:
            template = Chem.MolFromMolBlock(group["mol"], removeHs=False)
            if template is None:
                raise ValueError(f"Invalid pose for {rec['id']}")
            parent = rec["parent"]
            share = 1 / (copies[parent] * rec["variants"] * POSES)
            for positions in group["xyz"]:
                xyz = np.array(positions, dtype=np.float64)
                if xyz.shape != (template.GetNumAtoms(), 3) or not np.isfinite(xyz).all():
                    raise ValueError(f"Invalid pose coordinates for {rec['id']}")
                mol = Chem.Mol(template)
                mol.GetConformer().SetPositions(xyz)
                yield Pose(rec["id"], parent, rec["scaffold"], mol, share)
