"""Receptor-only search plans in the original PDB frame, independent of CUDA."""

from pathlib import Path

import gemmi
import numpy as np

from .regions import find_regions

MODES = ("global", "seeded", "regional")
GLOBAL_POSES = 2
MAX_REGIONS = 6
RADIUS = 4.0


def plan(receptor: Path) -> list[list[float]]:
    """Use the same cleaned PDB that the model sees. Never read ligand coordinates."""
    model = gemmi.read_structure(str(receptor))[0]
    atoms = [list(a.pos) for chain in model for res in chain for a in res]
    return find_regions(np.asarray(atoms), count=MAX_REGIONS).round(3).tolist()


def validate_plan(settings: dict, receptor: Path) -> None:
    """Check even replayed proposals against the receptor before scoring."""
    mode = settings.get("search", "global")
    trace = settings.get("trace_stages", False)
    if mode not in MODES or not isinstance(trace, bool):
        raise ValueError("Invalid search or tracing settings")
    if (mode != "global" or trace) and settings.get("inference") != "batched":
        raise ValueError("Regional starts and stage tracing require --inference batched")
    if mode == "global":
        if "regions" in settings:
            raise ValueError("Unexpected regions for global search")
    elif settings.get("regions") != plan(receptor):
        raise ValueError("Search regions differ from the prepared receptor")


def place_sample(item, stage, index, regions):
    """Return the assigned center in this sample's augmented frame, or None.

    Preserve Matcha's random draws and the first two global poses. Each remaining
    slot gets at most one center. Unused slots keep their full-protein search.
    """
    slot = index - GLOBAL_POSES
    if not 0 <= slot < len(regions):
        return None
    origin = item.protein.full_protein_center.reshape(3)
    center = (regions[slot] - origin) @ item.original_augm_rot.T
    if stage == 1:
        # Reuse the isotropic N(0,5²) translation as a 1 Å jitter capped at 2 Å.
        # Move every atom together, retaining both torsions and orientation.
        ligand = item.ligand
        jitter = ligand.init_tr / 5.0
        jitter = jitter / max(1.0, float(np.linalg.norm(jitter)) / 2.0)
        ligand.init_tr = (center + jitter).astype(np.float32)
        ligand.pos = ligand.pos - ligand.pos.mean(axis=0, keepdims=True) + ligand.init_tr
    return center.astype(np.float32)
