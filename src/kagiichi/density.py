"""Consensus maps in receptor coordinates (Å)."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


@dataclass
class Pose:
    uid: str
    parent: str
    scaffold: str
    mol: Chem.Mol
    share: float

    @property
    def xyz(self):
        return self.mol.GetConformer().GetPositions()


@dataclass
class Site:
    members: np.ndarray
    peak: np.ndarray
    density: float
    score: float
    stability: float = 0.0


class Contacts:
    def __init__(self, pdb: Path):
        points, self.residues = [], []
        for chain in gemmi.read_structure(str(pdb))[0]:
            for residue in chain:
                key = (chain.name, residue.name, residue.seqid.num, residue.seqid.icode.strip())
                for atom in residue:
                    points.append(list(atom.pos))
                    self.residues.append(key)
        self.tree = cKDTree(points)

    def near(self, points, radius=4.5):
        indices = self.tree.query_ball_point(np.atleast_2d(points), radius)
        return {self.residues[i] for group in indices for i in group}


def weights(poses: list[Pose]) -> np.ndarray:
    """Each parent gets at most one vote before correction for scaffold prevalence."""
    parents = {p.parent: p.scaffold for p in poses}
    counts = Counter(parents.values())
    return np.array([p.share / np.sqrt(counts[p.scaffold]) for p in poses])


def basins(points, votes, *, step=1.0, sigma=2.0, separation=5.0, radius=8.0):
    """Discretize relative to the input origin. Map basins back to the original observations."""
    origin = points.min(axis=0) - 4 * sigma
    index = np.rint((points - origin) / step).astype(np.int64)
    shape = index.max(axis=0) + int(np.ceil(4 * sigma / step)) + 1
    if np.prod(shape, dtype=float) > 64_000_000:
        raise ValueError("Pose cloud is too large for a single map. Check units or select chains.")
    grid = np.zeros(shape, dtype=np.float32)
    np.add.at(grid, tuple(index.T), votes)
    field = gaussian_filter(grid, sigma / step)
    peaks = peak_local_max(field, min_distance=1, exclude_border=False, threshold_abs=0, p_norm=2)
    # Use physical distances, including across diagonals. Break ties in grid order.
    keep = []
    excluded = set()
    tree = cKDTree(peaks)
    for i, peak in enumerate(peaks):
        if i not in excluded:
            keep.append(i)
            excluded.update(tree.query_ball_point(peak, separation / step - 1e-7))
    peaks = peaks[keep]
    markers = np.zeros(field.shape, dtype=np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    labels = watershed(-field, markers, mask=field > 0)[tuple(index.T)]
    coords = origin + peaks * step
    if len(coords):
        far = np.linalg.norm(points - coords[labels - 1], axis=1) > radius
        labels[far] = 0
    return labels, coords, field[tuple(peaks.T)]


def _alternative(points, method):
    """Unweighted centroid baselines for controlled comparisons on development subsets."""
    from sklearn.cluster import DBSCAN, HDBSCAN

    if method == "dbscan":
        # A dense DBSCAN neighbourhood has quadratic memory cost.
        if len(points) > 20000:
            raise ValueError("DBSCAN comparison is limited to 20,000 poses. Use --limit 1024.")
        model = DBSCAN(eps=2.0, min_samples=20)
    elif method == "hdbscan":
        model = HDBSCAN(min_cluster_size=20, min_samples=5, allow_single_cluster=True)
    else:
        raise ValueError(f"Unknown method: {method}")
    labels = model.fit_predict(points) + 1
    peaks = np.array([points[labels == label].mean(axis=0) for label in range(1, labels.max() + 1)])
    return labels, peaks, np.zeros(len(peaks))


def _groups(labels):
    order = np.argsort(labels, kind="stable")
    ids, starts = np.unique(labels[order], return_index=True)
    for label, members in zip(ids, np.split(order, starts[1:]), strict=True):
        if label:
            yield int(label) - 1, members


def _merge(poses, sites, contacts):
    """Absorb nearby basins only when they contact substantially the same residues."""
    if not sites:
        return []
    tree = cKDTree([site.peak for site in sites])
    residue_sets = {}

    def footprint(i):
        if i not in residue_sets:
            residues = set()
            for j in sites[i].members:
                residues.update(contacts.near(poses[j].xyz))
            residue_sets[i] = residues
        return residue_sets[i]

    absorbed = set()
    merged = []
    for i, site in enumerate(sites):
        if i in absorbed:
            continue
        parts = [site.members]
        for j in sorted(tree.query_ball_point(site.peak, 8.0)):
            if i >= j or j in absorbed:
                continue
            a, b = footprint(i), footprint(j)
            if a and b and len(a & b) >= 0.5 * len(a | b):
                parts.append(sites[j].members)
                absorbed.add(j)
        site.members = np.concatenate(parts)
        merged.append(site)
    return merged


def find_sites(poses, votes, contacts, *, top_k=5, seed=777, method="kde"):
    if len({pose.parent for pose in poses}) < 20:
        return []
    points = np.array([p.xyz.mean(axis=0) for p in poses])
    labels, peaks, density = (
        basins(points, votes) if method == "kde" else _alternative(points, method)
    )
    sites = [Site(ids, peaks[i], float(density[i]), 0.0) for i, ids in _groups(labels)]
    selected = []
    for site in _merge(poses, sites, contacts):
        if len({poses[i].parent for i in site.members}) < 20:
            continue
        if len({poses[i].scaffold for i in site.members}) < 5:
            continue
        site.score = float(votes[site.members].sum())
        selected.append(site)
    selected.sort(key=lambda site: (-site.score, -site.density, *site.peak))
    selected = selected[:top_k]
    if selected:
        _stability(poses, points, votes, selected, seed, method)
    return selected


def _stability(poses, points, votes, selected, seed, method):
    """Fraction of ten 80% parent subsamples retaining a peak within 3 Å."""
    _, codes = np.unique([p.parent for p in poses], return_inverse=True)
    rng = np.random.default_rng(seed)
    n = int(codes.max()) + 1
    for _ in range(10):
        subset = np.isin(codes, rng.choice(n, size=int(n * 0.8), replace=False))
        if method == "kde":
            _, peaks, _ = basins(points[subset], votes[subset])
        elif subset.sum() >= 20:
            _, peaks, _ = _alternative(points[subset], method)
        else:
            continue
        if len(peaks):
            for site in selected:
                if np.min(np.linalg.norm(peaks - site.peak, axis=1)) <= 3:
                    site.stability = round(site.stability + 0.1, 1)


def docking_box(poses, votes):
    """Distribute each pose's mass over its heavy atoms before computing quantiles."""
    atoms = np.concatenate([p.xyz for p in poses])
    mass = np.concatenate(
        [
            np.full(p.mol.GetNumAtoms(), w / p.mol.GetNumAtoms())
            for p, w in zip(poses, votes, strict=True)
        ]
    )
    lo, hi = np.quantile(atoms, [0.025, 0.975], axis=0, weights=mass, method="inverted_cdf")
    return np.round(np.r_[(lo + hi) / 2, np.maximum(20, hi - lo + 8)], 3)
