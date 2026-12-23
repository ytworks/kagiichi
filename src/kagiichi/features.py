"""Cluster ligand-side feature families in the original receptor frame."""

from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from itertools import combinations
from pathlib import Path

import numpy as np
from rdkit import Chem, RDConfig
from rdkit.Chem import ChemicalFeatures

from .density import _groups, basins


@cache
def _factory():
    return ChemicalFeatures.BuildFeatureFactory(str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef"))


def feature_points(mol: Chem.Mol) -> list[tuple[str, np.ndarray]]:
    return [(f.GetFamily(), np.array(f.GetPos())) for f in _factory().GetFeaturesForMol(mol)]


@dataclass
class Hotspot:
    family: str
    center: np.ndarray
    radius: float
    parents: set[str]
    scaffolds: int
    residues: str


def pharmacophores(poses, votes, contacts):
    observations = defaultdict(list)
    for i, pose in enumerate(poses):
        for family, xyz in feature_points(pose.mol):
            observations[family].append((i, xyz))
    features = []
    assignments = defaultdict(set)
    for family, records in sorted(observations.items()):
        if len(records) < 5:
            continue
        indices, positions = zip(*records, strict=True)
        indices = np.asarray(indices)
        points = np.array(positions)
        mass = votes[indices] / np.bincount(indices)[indices]
        labels, _, _ = basins(points, mass, step=0.5, sigma=0.75, separation=1.5, radius=2.5)
        for _, ids in _groups(labels):
            contributors = set(indices[ids])
            parents = {poses[i].parent for i in contributors}
            if len(parents) < 5:
                continue
            center = np.average(points[ids], axis=0, weights=mass[ids])
            radius = np.sqrt(
                np.average(((points[ids] - center) ** 2).sum(axis=1), weights=mass[ids])
            )
            residues = " ".join(
                f"{c}:{r}{n}{ins}" for c, r, n, ins in sorted(contacts.near(center))
            )
            for i in contributors:
                assignments[i].add(len(features))
            features.append(
                Hotspot(
                    family,
                    center,
                    max(0.5, float(radius)),
                    parents,
                    len({poses[i].scaffold for i in contributors}),
                    residues,
                )
            )
    # A query must be satisfiable in one pose, including all points at once.
    for size in (3, 2):
        support = defaultdict(set)
        for i, labels in assignments.items():
            for group in combinations(sorted(labels), size):
                support[group].add(poses[i].parent)
        for group in sorted(support, key=lambda g: (-len(support[g]), g)):
            if len(support[group]) < 5:
                break
            query = [features[i] for i in group]
            if all(np.linalg.norm(a.center - b.center) >= 1.5 for a, b in combinations(query, 2)):
                return features, query
    return features, []
