"""Deterministic geometric starting points, using receptor heavy atoms alone."""

from itertools import product

import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter
from scipy.spatial import cKDTree

_SHELL = 6
_RAY = 8
_PADDING = _SHELL + _RAY
_SEPARATION = 9


def _clearance(points):
    """Nearest heavy atom within the search shell, on a padded 1 Å lattice."""
    shape = np.ceil(points.max(axis=0)) + 2 * _PADDING + 1
    if np.prod(shape) > 8_000_000:
        raise ValueError("Receptor is too large for region search. Check units or select chains.")
    tree = cKDTree(points + _PADDING)
    distances = np.empty(tuple(shape.astype(int)), dtype=np.float32)
    # Limit temporary coordinate and neighbour arrays independently of grid size.
    for start in range(0, distances.size, 65_536):
        block = distances.ravel()[start : start + 65_536]
        lattice = np.column_stack(
            np.unravel_index(np.arange(start, start + len(block)), distances.shape)
        )
        block[:] = tree.query(lattice, distance_upper_bound=_SHELL + 0.01)[0]
    return distances


def _enclosure(blocked, shell):
    """A blocked ray contributes one vote, and a blocked opposite pair two extra."""
    occupied = blocked.ravel()
    ids = np.flatnonzero(shell)
    votes = np.zeros(len(ids), dtype=np.uint8)
    # Evaluate only shell voxels. Padding keeps every sampled ray on the lattice.
    for direction in product((-1, 0, 1), repeat=3):
        if direction <= (0, 0, 0):
            continue
        stride = np.dot(direction, blocked.strides) // blocked.itemsize
        length = int(_RAY / np.linalg.norm(direction))
        forward = np.zeros(len(ids), dtype=bool)
        reverse = np.zeros(len(ids), dtype=bool)
        for step in range(1, length + 1):
            forward |= occupied[ids + step * stride]
            reverse |= occupied[ids - step * stride]
        votes += forward
        votes += reverse
        votes += 2 * (forward & reverse).astype(np.uint8)
    field = np.zeros(blocked.shape, dtype=np.float32)
    field.ravel()[ids] = votes
    gaussian_filter(field, sigma=1.5, output=field)
    return field


def find_regions(atoms: np.ndarray, count: int = 6) -> np.ndarray:
    """Return up to count diverse centers (K, 3) in the supplied receptor frame (Å).

    A 3 Å exclusion around each atom approximates atom plus solvent radii.
    Keep exterior-connected solvent within 6 Å of an atom, tracing 13 pairs
    of opposing lattice rays up to 8 Å to favor concavities. Smoothing votes
    over 1.5 Å favors space for a fragment over narrow slits. Require 3.5 Å
    clearance at each center and suppress centers closer than 9 Å to a better
    one. The 1 Å grid follows translations but can be sensitive to rotation.
    These are starting points for sampling, not predictions of binding.
    """
    if isinstance(count, bool) or not isinstance(count, int | np.integer) or count < 1:
        raise ValueError("Region count must be a positive integer")
    atoms = np.asarray(atoms)
    if (
        atoms.ndim != 2
        or atoms.shape[1] != 3
        or not len(atoms)
        or atoms.dtype.kind not in "iuf"
        or not np.isfinite(atoms).all()
    ):
        raise ValueError("Expected a nonempty (N, 3) array of finite receptor coordinates")
    atoms = atoms.astype(np.float64, copy=False)
    origin = atoms.min(axis=0)
    # Discard subtraction noise at grid boundaries well below PDB precision.
    distances = _clearance(np.round(atoms - origin, 5))
    blocked = distances < 3.0
    # Six-neighbour exterior flood fill excludes sealed internal cavities.
    shell = ~binary_fill_holes(blocked) & (distances <= _SHELL)
    scores = _enclosure(blocked, shell)
    scores[~shell | (distances < 3.5)] = 0
    # First maximum breaks ties in lexicographic grid order.
    radius = _SEPARATION - 1
    offsets = np.indices((2 * radius + 1,) * 3).reshape(3, -1).T - radius
    offsets = offsets[np.sum(offsets**2, axis=1) < _SEPARATION**2]
    centers = []
    for _ in range(count):
        peak = np.unravel_index(scores.argmax(), scores.shape)
        if scores[peak] <= 0:
            break
        centers.append(origin + np.asarray(peak) - _PADDING)
        scores[tuple((offsets + peak).T)] = 0
    return np.stack(centers)
