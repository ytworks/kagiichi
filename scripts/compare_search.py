"""Compare blind global, seeded and regional searches on development case 7TRP."""

import argparse
import csv
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

import gemmi
import numpy as np

from kagiichi.library import DEFAULT_LIBRARY, parse_fragment, read_library, variants
from kagiichi.matcha import _FAST_CHECKS, POSES
from kagiichi.runs import (
    MANIFEST,
    check_empty_prediction,
    digest,
    geometry_miss,
    verified_records,
    verify_reports,
)
from kagiichi.search import GLOBAL_POSES, MODES, RADIUS, validate_plan

if __package__:
    from .benchmark_gpcr import CASES, score
    from .trace_gpcr import STAGES, reference, write_csv
else:
    from benchmark_gpcr import CASES, score
    from trace_gpcr import STAGES, reference, write_csv

CASE = next(case for case in CASES if case.pdb == "7TRP" and case.split == "dev")
TOLERANCE = 0.001  # Å, allow for float32 coordinate transformations


def _sample(settings):
    rows = read_library(DEFAULT_LIBRARY)
    seed, limit = settings["seed"], settings["limit"]
    if type(seed) is not int or seed < 0:
        raise ValueError("Invalid seed")
    if limit is not None:
        if type(limit) is not int or limit < 1:
            raise ValueError("Invalid sample size")
        indices = random.Random(seed).sample(range(len(rows)), min(limit, len(rows)))
        rows = [rows[i] for i in sorted(indices)]
    return rows


def _load(folder, run, rows, variant_keys, receptor_hash):
    """Validate every checkpoint, including the poses excluded by geometry."""
    if (
        "source_manifest_sha256" in run
        or run["total"] != len(rows)
        or run["completed"] != len(rows)
        or run["receptor_sha256"] != receptor_hash
        or digest(folder / "receptor.pdb") != receptor_hash
    ):
        raise ValueError(f"Expected complete original predictions for {folder}")
    if run["state"] == "complete" and run["method"] == "kde" and run["top_k"] >= 5:
        verify_reports(folder, run)
        if not run["sites"]:
            check_empty_prediction(run, folder)
        if not run["accepted_poses"]:
            raise ValueError("Expected accepted poses in completed run")
    elif not geometry_miss(run, folder):
        raise ValueError(f"Invalid run for {folder}")

    keys, centers, flags = [], [], []
    counts, outcomes = Counter(), Counter()
    for rec, expected in zip(verified_records(folder, run, rows), variant_keys, strict=True):
        status = rec["variant_status"]
        counts[rec["status"]] += 1
        outcomes.update(status.values())
        if status.keys() != set(expected) or rec["variants"] != len(expected):
            raise ValueError("Unexpected stereoisomer IDs")
        inferred = [key for key in expected if status[key] != "preparation_failed"]
        if rec["trace"].keys() != set(inferred):
            raise ValueError("Missing or unexpected trace")
        saved = iter(rec["poses"])
        retained = 0
        for key in inferred:
            trace = rec["trace"][key]
            xyz = np.asarray([p["centers"] for p in trace])
            accepted = np.asarray([p["accepted"] for p in trace])
            checks = np.asarray([[p["checks"].get(k) for k in _FAST_CHECKS] for p in trace])
            if (
                xyz.shape != (POSES, len(STAGES), 3)
                or not np.isfinite(xyz).all()
                or accepted.dtype != np.bool_
                or accepted.shape != (POSES,)
                or checks.dtype != np.bool_
                or not np.array_equal(checks.all(axis=1), accepted)
                or status[key] != ("ok" if accepted.any() else "geometry_rejected")
            ):
                raise ValueError(f"Invalid trace or failed inference for {key}")
            if accepted.any():
                poses = np.asarray(next(saved, {}).get("xyz", []))
                if (
                    poses.ndim != 3
                    or poses.shape[0] != accepted.sum()
                    or poses.shape[2] != 3
                    or not np.allclose(
                        poses.mean(axis=1), xyz[accepted, -1], atol=TOLERANCE, rtol=0
                    )
                ):
                    raise ValueError(f"Accepted centers differ from saved poses for {key}")
                retained += len(poses)
            keys.append(key)
            centers.append(xyz)
            flags.append(checks)
        if next(saved, None) is not None or retained != rec["valid_poses"]:
            raise ValueError("Inconsistent accepted pose count")
    if (
        not keys
        or counts != run["counts"]
        or outcomes != run["variant_counts"]
        or np.all(flags, axis=-1).sum() != run["accepted_poses"]
    ):
        raise ValueError("Checkpoint results differ from manifest")
    return keys, np.stack(centers), np.stack(flags)


def _validate(root, predictions):
    """Pair the same stereoisomer and pose index across the three runs before scoring."""
    receptor = root / "receptors" / f"{CASE.pdb}.pdb"
    receptor_hash = digest(receptor)
    folders = {mode: predictions / mode / CASE.pdb for mode in MODES}
    runs = {mode: json.loads((path / MANIFEST).read_text()) for mode, path in folders.items()}
    base = runs["global"]["settings"]
    if (
        base["library_sha256"] != digest(DEFAULT_LIBRARY)
        or base["input_sha256"] != receptor_hash
        or base["inference"] != "batched"
        or base["trace_stages"] is not True
        or base["poses_per_variant"] != POSES
        or base["top_k"] < 5
        or any(type(base[k]) is not int or base[k] < 1 for k in ("batch_size", "gpu_batch_tokens"))
    ):
        raise ValueError("Expected traced batched predictions from the bundled library")
    rows = _sample(base)
    expected = [
        [f"f{i}v{j}" for j, _ in enumerate(variants(parse_fragment(row.smiles)))]
        for i, row in enumerate(rows)
    ]
    results = {}
    for mode, run in runs.items():
        settings = run["settings"]
        if settings.get("search", "global") != mode or base != {
            k: v for k, v in settings.items() if k not in ("search", "regions")
        }:
            raise ValueError(f"Different prediction settings for {mode}")
        validate_plan(settings, receptor)
        results[mode] = _load(folders[mode], run, rows, expected, receptor_hash)

    regions = np.asarray(runs["regional"]["settings"]["regions"])
    if not np.array_equal(runs["seeded"]["settings"]["regions"], regions):
        raise ValueError("Different region proposals")
    local = slice(GLOBAL_POSES, GLOBAL_POSES + len(regions))
    free = np.ones(POSES, dtype=bool)
    free[local] = False
    keys, seeded, _ = results["seeded"]
    for mode, (ids, xyz, _) in results.items():
        slots = free if mode == "global" else slice(None)
        if ids != keys or not np.allclose(
            xyz[:, slots, 0], seeded[:, slots, 0], atol=TOLERANCE, rtol=0
        ):
            raise ValueError(f"Different stereoisomers or initial centers for {mode}")
    # Shrinking and capping an isotropic draw commutes with unrotating it.
    # This checks both assignments against the independent, unmodified run.
    chain = gemmi.read_structure(str(receptor))[0][CASE.chain]
    origin = np.mean([list(res.get_ca().pos) for res in chain], axis=0, dtype=np.float32)
    jitter = (results["global"][1][:, local, 0] - origin) / 5
    jitter /= np.maximum(1, np.linalg.norm(jitter, axis=-1, keepdims=True) / 2)
    if not np.allclose(seeded[:, local, 0], regions + jitter, atol=TOLERANCE, rtol=0):
        raise ValueError("Wrong regional initial displacement")
    offsets = results["regional"][1][:, local] - regions[:, None, :]
    distances = np.linalg.norm(offsets, axis=-1)
    if (distances > RADIUS + TOLERANCE).any():
        raise ValueError("Regional pose outside its assigned sphere")
    return results, free, distances


def _stages(mode, xyz, checks, free, distances, trees, geometry):
    # A region assignment is an experimental constraint. It is never a site hit.
    boundary = np.full(xyz.shape[:-1], np.nan)
    # Pair the same unrestricted slots even when all eight were globally initialized.
    groups = {"all": slice(None), "global": free}
    if mode != "global":
        for i, slot in enumerate(np.flatnonzero(~free), 1):
            groups[f"region_{i}"] = [slot]
    if mode == "regional":
        boundary[:, ~free] = distances >= RADIUS - TOLERANCE
    near = np.stack([tree.query(xyz)[0] for tree in trees], axis=-1)
    for group, slots in groups.items():
        flags = checks[:, slots].reshape(-1, len(_FAST_CHECKS))
        passed = flags.all(axis=1)
        final = near[:, slots, -1].reshape(-1, 2)
        for subset, selected in (
            ("all", flags),
            ("orthosteric", flags[final[:, 0] <= 4]),
            ("allosteric", flags[final[:, 1] <= 4]),
        ):
            geometry.append(
                [
                    mode,
                    group,
                    subset,
                    len(selected),
                    selected.all(axis=1).sum(),
                    *(~selected).sum(axis=0),
                ]
            )
        for index, stage in enumerate((*STAGES, "accepted")):
            step = min(index, len(STAGES) - 1)
            mask = passed if stage == "accepted" else slice(None)
            d = near[:, slots, step].reshape(-1, 2)[mask]
            edges = boundary[:, slots, step].ravel()[mask]
            assigned = edges[np.isfinite(edges)]
            yield [
                mode,
                group,
                stage,
                len(d),
                *(d <= 4).sum(axis=0),
                *(d.min(axis=0).round(4) if len(d) else ["", ""]),
                passed.mean() if stage == "accepted" else "",
                len(assigned),
                assigned.mean() if len(assigned) else "",
            ]


def compare(root, predictions):
    results, free, distances = _validate(root, predictions)
    _, trees = reference(root, CASE)
    stages, geometry, metrics = [], [], []
    for mode, (_, xyz, checks) in results.items():
        stages.extend(_stages(mode, xyz, checks, free, distances, trees, geometry))
        metrics.extend({"mode": mode, **row} for row in score(root, predictions / mode, CASE))

    destination = predictions / f"comparison-{CASE.pdb}"
    with tempfile.TemporaryDirectory(dir=predictions) as tmp:
        write_csv(
            Path(tmp) / "stages.csv",
            [
                "mode",
                "group",
                "stage",
                "poses",
                "orthosteric_within_4",
                "allosteric_within_4",
                "orthosteric_min",
                "allosteric_min",
                "acceptance_fraction",
                "constrained_poses",
                "boundary_fraction",
            ],
            stages,
        )
        write_csv(
            Path(tmp) / "geometry.csv",
            ["mode", "group", "near", "poses", "accepted", *[f"failed_{k}" for k in _FAST_CHECKS]],
            geometry,
        )
        columns = dict.fromkeys(key for row in metrics for key in row)
        write_csv(
            Path(tmp) / "metrics.csv", columns, ([r.get(k) for k in columns] for r in metrics)
        )
        Path(tmp).rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("benchmarks/gpcr"))
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(compare(args.root, args.predictions))
    except (OSError, ValueError, KeyError, TypeError, EOFError, csv.Error) as exc:
        parser.error(f"Cannot compare searches: {exc}")


if __name__ == "__main__":
    main()
