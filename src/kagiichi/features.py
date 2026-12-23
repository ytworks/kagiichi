"""Cluster ligand-side feature families in the original receptor frame."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache
from itertools import groupby
from math import dist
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


def _query(poses, features, assignments):
    """Count observed pairs and triangles using kagiana's bounds on the actual CSV centers."""
    centers = [np.round(f.center, 3).tolist() for f in features]

    @cache
    def bounds(a, b):
        distance = dist(centers[a], centers[b])
        return (distance - 0.5, distance + 1.5) if distance >= 1.5 else None

    # Each parent votes once per group, even across multiple poses and stereo variants.
    # Keep only this parent's groups in memory, not a set of parents per combination.
    support = Counter()

    def parent(i):
        return poses[i].parent

    for _, indices in groupby(sorted(assignments, key=parent), key=parent):
        groups = set()
        for index in indices:
            # Points arrive in hotspot order. Link individual observations, not labels:
            # two distinct points in one cluster cannot play one vertex of a triangle.
            points = assignments[index]
            links = [set() for _ in points]
            for j, (b, y) in enumerate(points):
                for i in range(j):
                    a, x = points[i]
                    window = bounds(a, b)
                    if window and window[0] <= dist(x, y) <= window[1]:
                        links[i].add(j)
                        groups.add((a, b))
            for i, neighbors in enumerate(links):
                for j in neighbors:
                    for k in neighbors & links[j]:
                        groups.add((points[i][0], points[j][0], points[k][0]))
        support.update(groups)

    best = min(
        (group for group, count in support.items() if count >= 5),
        key=lambda group: (-len(group), -support[group], group),
        default=(),
    )
    return [features[i] for i in best]


def pharmacophores(poses, votes, contacts):
    observations = defaultdict(list)
    for i, pose in enumerate(poses):
        for family, xyz in feature_points(pose.mol):
            observations[family].append((i, xyz))
    features = []
    assignments = defaultdict(list)
    for family in sorted(observations):
        records = observations.pop(family)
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
            for j in ids:
                assignments[records[j][0]].append((len(features), points[j].tolist()))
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
    return features, _query(poses, features, assignments)
