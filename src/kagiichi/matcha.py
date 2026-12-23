"""Blind docking with Matcha's three models, keeping only the final stage.

The upstream CLI merges all stages before ranking. Use the solver on prepared
3D molecules and share the models and receptor features between batches.
"""

import hashlib
import re
from pathlib import Path

import numpy as np
from rdkit import Chem

from .matcha_models import verify_models

POSES = 8
_FAST_CHECKS = ("not_too_far_away", "no_internal_clash", "no_clashes", "no_volume_clash")


def _valid_poses(mol: Chem.Mol, positions: np.ndarray, checks: dict) -> list[Chem.Mol]:
    if any(len(checks[key]) != len(positions) for key in _FAST_CHECKS):
        raise ValueError("Matcha geometry result count does not match the number of poses")
    poses = []
    for index, xyz in enumerate(positions):
        if not all(checks[key][index] for key in _FAST_CHECKS):
            continue
        pose = Chem.Mol(mol)
        pose.GetConformer().SetPositions(np.asarray(xyz, dtype=np.float64))
        poses.append(pose)
    return poses


def _runtime(models: Path, device: str):
    try:
        from .matcha_runtime import Runtime
    except ImportError as exc:
        raise RuntimeError(f"Use the kagiichi GPU image. Missing GPU dependency: {exc}") from exc
    return Runtime(models, device)


class MatchaBackend:
    def __init__(self, models: Path, device: str = "cuda:0", seed: int = 777):
        if not re.fullmatch(r"cuda(:[0-9]+)?", device):
            raise ValueError("Select one GPU with cuda or cuda:N")
        verify_models(models)
        self._runner = _runtime(models, device)
        self._seed = seed
        self._protein = None
        self._receptor_hash = None

    def dock(
        self, ligands: dict[str, Chem.Mol], receptor: Path, workdir: Path
    ) -> dict[str, list[Chem.Mol]]:
        """Return accepted heavy-atom poses in the input PDB frame, entirely in memory."""
        if not ligands:
            return {}
        digest = hashlib.sha256(receptor.read_bytes()).digest()
        if digest != self._receptor_hash:
            self._protein = self._runner.protein(receptor)
            self._receptor_hash = digest
        protein = self._protein
        prepared = {
            key: self._runner.prepare(mol, protein.full_protein_center)
            for key, mol in sorted(ligands.items())
        }
        predictions = None
        for stage in (1, 2, 3):
            predictions = self._runner.predict(stage, prepared, protein, predictions, self._seed)
            if predictions.keys() != prepared.keys():
                raise ValueError(f"Missing or unexpected ligand IDs at Matcha stage {stage}")
            for key, samples in predictions.items():
                if len(samples) != POSES:
                    raise ValueError(
                        f"Matcha stage {stage} returned {len(samples)} samples for {key}, expected {POSES}"
                    )
        accepted = {}
        for key, ligand in prepared.items():
            samples = predictions[key]
            # Matcha has undone its random rotation but still centers on C-alpha.
            positions = np.stack(
                [p["transformed_orig"] + p["full_protein_center"].reshape(1, 3) for p in samples]
            )
            positions = positions[np.isfinite(positions).all(axis=(1, 2))]
            if not len(positions):
                accepted[key] = []
                continue
            checks = self._runner.geometry(key, protein, ligand, positions)
            accepted[key] = _valid_poses(ligand.orig_mol, positions, checks)
        return accepted
