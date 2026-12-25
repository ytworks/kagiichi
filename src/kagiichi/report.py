"""Export site and feature maps in the coordinate frame used for docking."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem

from .density import Contacts, docking_box, find_sites, weights
from .features import pharmacophores

BOX = ("X", "Y", "Z", "DX", "DY", "DZ")
SITES = ("rank", "score", *BOX, "n_fragments", "n_scaffolds", "peak_density", "stability")
QUERY = ("feature_type", "X", "Y", "Z")
FEATURES = ("feature_id", *QUERY, "radius", "n_fragments", "n_scaffolds", "residues")


def write_rows(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _representatives(path, poses, peak):
    # Prefer one example per parent and chemical scaffold.
    ordered = sorted(poses, key=lambda p: np.linalg.norm(p.xyz.mean(axis=0) - peak))
    seen = set()
    with Chem.SDWriter(str(path)) as writer:
        for pose in ordered:
            if pose.scaffold in seen:
                continue
            seen.add(pose.scaffold)
            mol = Chem.Mol(pose.mol)
            mol.SetProp("_Name", pose.uid)
            writer.write(mol)
            if len(seen) == 10:
                break


def _details(folder, poses, votes, contacts, peak):
    counts = defaultdict(set)
    for pose in poses:
        for residue in contacts.near(pose.xyz):
            counts[residue].add(pose.parent)
    write_rows(
        folder / "residues.csv",
        ("chain", "residue", "number", "insertion", "n_fragments"),
        [(*key, len(counts[key])) for key in sorted(counts, key=lambda k: (-len(counts[k]), k))],
    )
    _representatives(folder / "representative_poses.sdf", poses, peak)
    features, query = pharmacophores(poses, votes, contacts)
    write_rows(
        folder / "pharmacophores.csv",
        FEATURES,
        [
            (
                idx,
                f.family,
                *np.round(f.center, 3),
                round(f.radius, 3),
                len(f.parents),
                f.scaffolds,
                f.residues,
            )
            for idx, f in enumerate(features, 1)
        ],
    )
    if query:
        write_rows(
            folder / "kagiana.csv", QUERY, [(f.family, *np.round(f.center, 3)) for f in query]
        )
    return len(query)


def report(out: Path, poses, *, top_k, seed, method):
    from .viewer import write_viewer

    contacts = Contacts(out / "receptor.pdb")
    votes = weights(poses)
    sites = find_sites(poses, votes, contacts, top_k=top_k, seed=seed, method=method)
    rows, warnings = [], []
    if not sites:
        warnings.append("No site supported by at least 20 structures and 5 scaffolds")
    for rank, site in enumerate(sites, 1):
        members = [poses[i] for i in site.members]
        mass = votes[site.members]
        box = docking_box(members, mass)
        folder = out / "sites" / f"{rank:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        if max(box[3:]) > 30:
            warnings.append(f"Site {rank} has an edge longer than 30 Å")
        rows.append(
            (
                rank,
                round(site.score, 6),
                *box,
                len({p.parent for p in members}),
                len({p.scaffold for p in members}),
                site.density,
                site.stability,
            )
        )
        write_rows(folder / "box.csv", BOX, [box])
        if not _details(folder, members, mass, contacts, site.peak):
            warnings.append(f"Site {rank} has no co-occurring query supported by five structures")
    write_rows(out / "sites.csv", SITES, rows)
    write_viewer(out)
    return {"sites": len(sites), "warnings": warnings, "method": method, "top_k": top_k}
