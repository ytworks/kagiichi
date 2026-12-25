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
from .search import MODES, plan

POSES = 8
INFERENCE_MODES = ("matcha", "batched")
DEFAULT_GPU_BATCH_TOKENS = 15_000
_FAST_CHECKS = ("not_too_far_away", "no_internal_clash", "no_clashes", "no_volume_clash")


def _geometry_flags(checks, count, *, strict=False):
    flags = {key: np.asarray(checks.get(key)) for key in _FAST_CHECKS}
    if any(values.shape != (count,) for values in flags.values()):
        raise ValueError("Matcha geometry result count does not match the number of poses")
    # NaN is truthy in Python. Only an explicit pass counts as evidence.
    passed = {key: np.equal(values, True) for key, values in flags.items()}
    evaluated = [passed[key] | np.equal(values, False) for key, values in flags.items()]
    complete = np.logical_and.reduce(evaluated)
    if not complete.any():
        raise ValueError("No pose has a complete set of geometry results")
    if strict and not complete.all():
        raise ValueError("Incomplete geometry results in stage trace")
    return passed


def _valid_poses(mol: Chem.Mol, positions: np.ndarray, checks: dict, *, trace=None):
    passed = _geometry_flags(checks, len(positions), strict=trace is not None)
    failures = [f"{key}={int((~mask).sum())}" for key, mask in passed.items() if not mask.all()]
    poses = []
    for index, xyz in enumerate(positions):
        accepted = all(mask[index] for mask in passed.values())
        if trace is not None:
            trace[index]["accepted"] = accepted
            trace[index]["checks"] = {k: bool(mask[index]) for k, mask in passed.items()}
        if not accepted:
            continue
        pose = Chem.Mol(mol)
        pose.GetConformer().SetPositions(np.asarray(xyz, dtype=np.float64))
        poses.append(pose)
    return poses, failures


def _trace(stages, key, origin, xyz):
    first, second = (stage[key] for stage in stages)
    centers = np.stack(
        [
            [p["initial"] for p in first],
            *[
                [p["tr_pred_init"].reshape(3) + origin for p in samples]
                for samples in (first, second)
            ],
            xyz.mean(axis=1),
        ],
        axis=1,
    )
    if centers.shape != (POSES, 4, 3) or not np.isfinite(centers).all():
        raise ValueError(f"Invalid stage trace for {key}")
    return [{"centers": row.tolist()} for row in centers]


def _runtime(models: Path, device: str, inference: str, gpu_batch_tokens: int):
    try:
        from .matcha_runtime import Runtime
    except ImportError as exc:
        raise RuntimeError(f"Use the kagiichi GPU image. Missing GPU dependency: {exc}") from exc
    return Runtime(models, device, inference, gpu_batch_tokens)


class MatchaBackend:
    def __init__(
        self,
        models: Path,
        device: str = "cuda:0",
        seed: int = 777,
        *,
        inference: str = "matcha",
        gpu_batch_tokens: int = DEFAULT_GPU_BATCH_TOKENS,
        search: str = "global",
        trace_stages: bool = False,
    ):
        if not re.fullmatch(r"cuda(:[0-9]+)?", device):
            raise ValueError("Select one GPU with cuda or cuda:N")
        if inference not in INFERENCE_MODES or gpu_batch_tokens < 1:
            raise ValueError("Invalid inference mode or GPU batch size")
        if search not in MODES or ((search != "global" or trace_stages) and inference != "batched"):
            raise ValueError("Regional starts and stage tracing require --inference batched")
        self._search = search
        self._options = {"trace": True} if trace_stages else {}
        self.traces = {} if trace_stages else None
        verify_models(models)
        self._runner = _runtime(models, device, inference, gpu_batch_tokens)
        self._seed = seed
        self._protein = None
        self._receptor_hash = None
        self.rejections: dict[str, str] = {}

    def dock(
        self, ligands: dict[str, Chem.Mol], receptor: Path, workdir: Path
    ) -> dict[str, list[Chem.Mol]]:
        """Return accepted heavy-atom poses in the input PDB frame, entirely in memory."""
        if not ligands:
            return {}
        digest = hashlib.sha256(receptor.read_bytes()).digest()
        if digest != self._receptor_hash:
            if self._search != "global":
                self._options.update(
                    regions=np.asarray(plan(receptor), dtype=np.float32),
                    restrain=self._search == "regional",
                )
            self._protein = self._runner.protein(receptor)
            self._receptor_hash = digest
        protein = self._protein
        prepared = {
            key: self._runner.prepare(mol, protein.full_protein_center)
            for key, mol in sorted(ligands.items())
        }
        predictions = None
        stages = []
        for stage in (1, 2, 3):
            predictions = self._runner.predict(
                stage, prepared, protein, predictions, self._seed, **self._options
            )
            if predictions.keys() != prepared.keys():
                raise ValueError(f"Missing or unexpected ligand IDs at Matcha stage {stage}")
            for key, samples in predictions.items():
                if len(samples) != POSES:
                    raise ValueError(
                        f"Matcha stage {stage} returned {len(samples)} samples for {key}, expected {POSES}"
                    )
            if self.traces is not None and stage < 3:
                stages.append(predictions)
        accepted = {}
        for key, ligand in prepared.items():
            self.rejections.pop(key, None)
            samples = predictions[key]
            # Matcha has undone its random rotation but still centers on C-alpha.
            positions = np.stack(
                [p["transformed_orig"] + p["full_protein_center"].reshape(1, 3) for p in samples]
            )
            trace = None
            if self.traces is not None:
                trace = _trace(stages, key, protein.full_protein_center.reshape(3), positions)
            positions = positions[np.isfinite(positions).all(axis=(1, 2))]
            if not len(positions):
                raise ValueError(f"No finite Matcha coordinates (nonfinite={POSES})")
            checks = self._runner.geometry(key, protein, ligand, positions)
            accepted[key], failures = _valid_poses(ligand.orig_mol, positions, checks, trace=trace)
            if trace is not None:
                self.traces[key] = trace
            if not accepted[key]:
                if len(positions) < POSES:
                    failures.append(f"nonfinite={POSES - len(positions)}")
                self.rejections[key] = " ".join(failures)
        return accepted
