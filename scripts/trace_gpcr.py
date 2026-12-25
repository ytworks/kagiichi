"""Post-hoc GPCR pose diagnostics. These samples must never enter the accuracy gate."""

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import gemmi
import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from kagiichi.batches import _prepare
from kagiichi.library import DEFAULT_LIBRARY, parse_fragment, read_library, variants
from kagiichi.matcha import _FAST_CHECKS, POSES, _valid_poses
from kagiichi.matcha_models import verify_models
from kagiichi.runs import digest

if __package__:
    from .benchmark_gpcr import CASES
else:
    from benchmark_gpcr import CASES

CASES_WITH_BOTH = [case for case in CASES if len(case.ligands) == 2]

SEED = 777
STAGES = ("initial", "stage1", "stage2", "stage3")
COLUMNS = ["pdb", "row0", "z_id", "variant0", "pose0", "blind", "control"]
COLUMNS += [f"{stage}_{axis}" for stage in STAGES for axis in "xyz"]
COLUMNS += [*_FAST_CHECKS, "accepted"]


def reference(root, case):
    folder = root / "references" / case.pdb
    receptor = root / "receptors" / f"{case.pdb}.pdb"
    meta = json.loads((folder / "source.json").read_text())
    if digest(receptor) != meta["receptor_sha256"] or meta["ligands"] != dict(case.ligands):
        raise ValueError(f"Unexpected receptor or ligand for {case.pdb}")
    chain = gemmi.read_structure(str(receptor))[0][case.chain]
    origin = np.mean([list(res.get_ca().pos) for res in chain], axis=0, dtype=np.float32)
    trees = []
    for name, _ in case.ligands:
        mol = Chem.MolFromMolFile(str(folder / f"{name}.mol"))
        trees.append(cKDTree(mol.GetConformer().GetPositions()))
    return origin, trees


def first_start(mol):
    # Reproduce just the first draw. Subsequent draws depend on rotatable bonds.
    name = Chem.MolToSmiles(Chem.RemoveAllHs(Chem.AddHs(mol)))
    key = hashlib.sha256(f"{SEED}:1:{name}".encode()).digest()[:4]
    rng = np.random.RandomState(int.from_bytes(key))
    rotation = Rotation.random(random_state=rng).as_matrix().astype(np.float32)
    return rng.normal(0, 5, 3).astype(np.float32) @ rotation


def write_csv(path, columns, rows):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, strict=True))


def select(root, out):
    """Select naturally occurring starts near a reference. Never move a ligand."""
    library = read_library(DEFAULT_LIBRARY)
    ids, offsets = [], []
    # These full runs have identical preparation failures. Fail on partial/mismatched inputs.
    failed = None
    for case in CASES_WITH_BOTH:
        status = read_csv(root / "batched" / case.pdb / "fragment_status.csv")
        if [r["id"] for r in status] != [f.uid for f in library] or any(
            r["status"] not in {"ok", "geometry_rejected", "preparation_failed"} for r in status
        ):
            raise ValueError(f"Expected complete GPCR run for {case.pdb}")
        skipped = {r["id"] for r in status if r["status"] == "preparation_failed"}
        if failed is not None and skipped != failed:
            raise ValueError("Inconsistent preparation failures")
        failed = skipped
    for i, row in enumerate(library):
        if row.uid in failed:
            continue
        for j, mol in enumerate(variants(parse_fragment(row.smiles))):
            ids.append((i, j, row.uid))
            offsets.append(first_start(mol))
    controls, stats = [], []
    for case in CASES_WITH_BOTH:
        origin, trees = reference(root, case)
        positions = origin + np.array(offsets)
        for (name, _), tree in zip(case.ligands, trees, strict=True):
            distances = tree.query(positions)[0]
            near = np.flatnonzero(distances <= 4)
            stats.append(
                [
                    case.pdb,
                    name,
                    len(ids),
                    len(near),
                    round(float(np.linalg.norm(tree.data.mean(0) - origin)), 3),
                ]
            )
            if name == case.ligands[1][0]:
                controls.extend([case.pdb, *ids[n]] for n in near)
    write_csv(
        out / "starts.csv",
        ["pdb", "component", "variants", "initial_within_4", "centroid_from_ca_mean"],
        stats,
    )
    write_csv(out / "controls.csv", ["pdb", "row0", "variant0", "z_id"], controls)


def samples(pdb, library, controls):
    indices = set(random.Random(SEED).sample(range(len(library)), 64))
    chosen = set()
    for row in controls:
        if row["pdb"] == pdb:
            i, j = int(row["row0"]), int(row["variant0"])
            if (
                not 0 <= i < len(library)
                or library[i].uid != row["z_id"]
                or not 0 <= j < len(variants(parse_fragment(library[i].smiles)))
                or (i, j) in chosen
            ):
                raise ValueError(f"Invalid control for {pdb}")
            chosen.add((i, j))
    if not chosen:
        raise ValueError(f"Missing controls for {pdb}")
    return indices, chosen, sorted(indices | {i for i, _ in chosen})


def trace(runner, receptor, controls, output):
    from kagiichi import batched
    from kagiichi import matcha_runtime as runtime

    library = read_library(DEFAULT_LIBRARY)
    pdb = receptor.stem
    indices, chosen, subset = samples(pdb, library, controls)
    records, mols = _prepare([(i, library[i]) for i in subset], SEED)
    if any(rec["errors"] for rec in records):
        raise ValueError("Unexpected embedding failure in diagnostic sample")
    protein = runner.protein(receptor)
    origin = protein.full_protein_center.reshape(3)
    ligands = {k: runner.prepare(mols[k], protein.full_protein_center) for k in sorted(mols)}
    initial = defaultdict(list)
    sample = runtime._sample
    solve = batched._solve

    def record(key, ligand, protein, stage, previous):
        item = sample(key, ligand, protein, stage, previous)
        center = item.ligand.pos.mean(0) @ item.original_augm_rot + origin
        initial[key].append(center)
        return item

    def checked_solve(batch, model):
        solve(batch, model)
        # Check before the normal solver converts non-finite translations to finite values.
        if not batch.ligand.pos.isfinite().all().item():
            raise ValueError("Non-finite intermediate coordinates")

    # Observe the real input after augmentation. Avoid drawing any extra random numbers.
    with patch.object(batched, "_solve", checked_solve):
        with patch.object(runtime, "_sample", record):
            first = runner.predict(1, ligands, protein, None, SEED)
        second = runner.predict(2, ligands, protein, first, SEED)
    third = runner.predict(3, ligands, protein, second, SEED)
    results = []
    for key, ligand in ligands.items():
        i, j = map(int, key[1:].split("v"))
        if any(len(stage[key]) != POSES for stage in (initial, first, second, third)):
            raise ValueError("Missing poses")
        xyz = np.stack(
            [p["transformed_orig"] + p["full_protein_center"].reshape(1, 3) for p in third[key]]
        )
        centers = np.stack(
            [
                initial[key],
                [p["tr_pred_init"].reshape(3) + origin for p in first[key]],
                [p["tr_pred_init"].reshape(3) + origin for p in second[key]],
                xyz.mean(axis=1),
            ],
            axis=1,
        )
        if not np.isfinite(xyz).all() or not np.isfinite(centers).all():
            raise ValueError("Non-finite diagnostic pose")
        checks = runner.geometry(key, protein, ligand, xyz)
        accepted, _ = _valid_poses(ligand.orig_mol, xyz, checks)
        flags = np.stack([checks[name] for name in _FAST_CHECKS], axis=1)
        if not np.isin(flags, [True, False]).all() or flags.all(axis=1).sum() != len(accepted):
            raise ValueError("Incomplete geometry checks")
        for n in range(POSES):
            results.append(
                [
                    pdb,
                    i,
                    library[i].uid,
                    j,
                    n,
                    int(i in indices),
                    int((i, j) in chosen and n == 0),
                    *centers[n].ravel().tolist(),
                    *flags[n].astype(int),
                    int(flags[n].all()),
                ]
            )
    write_csv(output, COLUMNS, results)
    print(pdb, len(results), "poses", len(chosen), "controls", flush=True)


def load_distances(rows, trees):
    """Measure each pose against both references independently, without assigning sites."""
    points = np.array(
        [[[float(r[f"{stage}_{axis}"]) for axis in "xyz"] for stage in STAGES] for r in rows]
    )
    if not np.isfinite(points).all():
        raise ValueError("Non-finite centroid")
    return np.stack([tree.query(points)[0] for tree in trees], axis=-1)


def summarize(pdb, group, rows, trees):
    distances = load_distances(rows, trees)
    if group == "control" and (distances[:, 0, 1] > 4).any():
        raise ValueError("Control did not start within 4 Å of the allosteric ligand")
    checks = np.array([[int(row[k]) for k in _FAST_CHECKS] for row in rows])
    accepted = checks.all(axis=1)
    if not np.isin(checks, [0, 1]).all() or not np.array_equal(
        accepted, [int(r["accepted"]) for r in rows]
    ):
        raise ValueError("Inconsistent geometry result")
    counts = []
    for i, stage in enumerate((*STAGES, "accepted")):
        d = distances[:, i] if i < len(STAGES) else distances[accepted, -1]
        counts.append(
            [
                pdb,
                group,
                stage,
                len(d),
                *(d <= 4).sum(axis=0),
                *([round(float(x), 4) for x in d.min(axis=0)] if len(d) else ["", ""]),
            ]
        )
    failures = [pdb, group, len(rows), int(accepted.sum()), *(checks == 0).sum(axis=0)]
    return counts, failures


def verify_sample(pdb, rows, library, controls, origin):
    random_ids, selected, subset = samples(pdb, library, controls)
    sample = {}
    for i in subset:
        for j, mol in enumerate(variants(parse_fragment(library[i].smiles))):
            sample[i, j] = first_start(mol) + origin
    expected = {(i, j, n) for i, j in sample for n in range(POSES)}
    for row in rows:
        i, j, n = (int(row[k]) for k in ("row0", "variant0", "pose0"))
        if (
            (i, j, n) not in expected
            or row["pdb"] != pdb
            or library[i].uid != row["z_id"]
            or int(row["blind"]) != (i in random_ids)
            or int(row["control"]) != ((i, j) in selected and n == 0)
        ):
            raise ValueError(f"Inconsistent pose ID or group in {pdb}")
        expected.remove((i, j, n))
        if n == 0:
            initial = [float(row[f"initial_{axis}"]) for axis in "xyz"]
            if not np.allclose(sample[i, j], initial, atol=0.001, rtol=0):
                raise ValueError(f"Different initial position for {pdb} row {i} variant {j}")
    if expected:
        raise ValueError(f"Missing poses for {pdb}")


def report(root, out, controls):
    library = read_library(DEFAULT_LIBRARY)
    counts, rejected = [], []
    for case in CASES_WITH_BOTH:
        rows = read_csv(out / f"{case.pdb}.csv")
        origin, trees = reference(root, case)
        verify_sample(case.pdb, rows, library, controls, origin)
        for group in ("blind", "control"):
            sample = [r for r in rows if int(r[group])]
            data, failures = summarize(case.pdb, group, sample, trees)
            counts.extend(data)
            rejected.append(failures)
    write_csv(
        out / "stages.csv",
        [
            "pdb",
            "sample",
            "stage",
            "poses",
            "orthosteric_within_4",
            "allosteric_within_4",
            "orthosteric_min",
            "allosteric_min",
        ],
        counts,
    )
    write_csv(
        out / "geometry.csv",
        ["pdb", "sample", "poses", "accepted", *[f"failed_{k}" for k in _FAST_CHECKS]],
        rejected,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "trace", "report"))
    parser.add_argument("--root", type=Path, default=Path("benchmarks/gpcr"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("/models"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.action == "select":
        select(args.root, args.out)
        return
    controls = read_csv(args.out / "controls.csv")
    if args.action == "report":
        report(args.root, args.out, controls)
        return

    from kagiichi.matcha_runtime import Runtime

    verify_models(args.models)
    runner = Runtime(args.models, "cuda:0", inference="batched", gpu_batch_tokens=60_000)
    for case in CASES_WITH_BOTH:
        name = case.pdb
        trace(runner, args.root / "receptors" / f"{name}.pdb", controls, args.out / f"{name}.csv")


if __name__ == "__main__":
    main()
