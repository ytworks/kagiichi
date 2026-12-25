"""GPU-only bridge to the pinned LigandPro/Matcha evaluation API."""

import hashlib
from copy import copy, deepcopy
from pathlib import Path

import numpy as np
import safetensors.torch
import torch
from matcha.cli import DEFAULT_CONF
from matcha.dataset.complex_dataclasses import Complex, Protein
from matcha.dataset.pdbbind import (
    complex_collate_fn,
    get_ligand_without_randomization,
    randomize_complex,
)
from matcha.models import MatchaModel
from matcha.utils.esm_utils import get_embeddings_residue, get_structure_from_file, get_tokens
from matcha.utils.inference import euler, run_evaluation
from matcha.utils.posebusters_utils import calc_posebusters
from matcha.utils.preprocessing import extract_receptor_structure_prody, parse_pdb_from_path
from omegaconf import OmegaConf
from rdkit import Chem
from torch.utils.data import DataLoader
from transformers import AutoModelForMaskedLM, AutoTokenizer

from .batched import BatchedMatchaModel, run_batched
from .matcha import DEFAULT_GPU_BATCH_TOKENS, POSES
from .search import place_sample

# Matcha's PDBBind amino-acid vocabulary. Index zero is reserved for padding.
_AMINO_ACIDS = {aa: index for index, aa in enumerate("ACDEFGHIKLMNPQRSTVWY", 1)}


def _sample(key, ligand, protein, stage, previous):
    # Augmentation replaces coordinate arrays. Share immutable receptor features
    # and isolate mutable ligand and bond data between samples.
    item = Complex(name=key, ligand=deepcopy(ligand), protein=copy(protein))
    if previous is not None:
        item.ligand.pred_tr = previous["tr_pred_init"].reshape(1, 3)
        if stage == 3:
            item.ligand.predicted_pos = previous["transformed_orig"]
    return randomize_complex(
        complex=item,
        std_protein_pos=0.0,
        std_lig_pos=0.0,
        ligand_mask_ratio=0.0,
        protein_mask_ratio=0.0,
        esm_emb_noise_std=0.0,
        tr_mean=None,
        tr_std=5.0,
        use_predicted_tr_only=stage == 2,
        use_pred_ligand_transforms=stage > 1,
        randomize_bond_neighbors=False,
        stage_num=stage,
    )


class Runtime:
    def __init__(
        self,
        models: Path,
        device: str,
        inference="matcha",
        gpu_batch_tokens=DEFAULT_GPU_BATCH_TOKENS,
    ):
        self.device = torch.device(device if device != "cuda" else "cuda:0")
        if not torch.cuda.is_available() or self.device.index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA GPU {device} unavailable. Expose one GPU to the container.")
        self.esm_path = models / "esm2"
        self.gpu_batch_tokens = gpu_batch_tokens
        self.batched = inference == "batched"
        model_type = BatchedMatchaModel if self.batched else MatchaModel
        config = OmegaConf.create(DEFAULT_CONF)
        self.models = {}
        for stage in (1, 2, 3):
            model = model_type(conf=config, use_qk_bias=stage != 2)
            path = models / "matcha_pipeline" / f"stage{stage}" / "model.safetensors"
            model.load_state_dict(safetensors.torch.load_file(path, device="cpu"))
            self.models[stage] = model.eval().to(self.device)

    def protein(self, path: Path) -> Protein:
        sequences = sorted(set(get_structure_from_file(str(path))))
        tokenizer = AutoTokenizer.from_pretrained(self.esm_path, local_files_only=True)
        esm = (
            AutoModelForMaskedLM.from_pretrained(
                self.esm_path, local_files_only=True, use_safetensors=True
            )
            .eval()
            .to(self.device)
        )
        embeddings = get_embeddings_residue(get_tokens(sequences, tokenizer), esm, self.device)
        by_sequence = {}
        for seq, embedding in zip(sequences, embeddings, strict=True):
            if len(seq) != len(embedding):
                raise ValueError("ESM2 truncated a protein chain")
            tokens = np.array([_AMINO_ACIDS.get(aa, 0) for aa in seq])[:, None]
            by_sequence[seq] = (embedding.numpy(), tokens)
        # Preserve every chain without supplying a known ligand or box.
        receptor = parse_pdb_from_path(str(path))
        ca, x, seq, lengths, atoms, elements, residue_ids = extract_receptor_structure_prody(
            receptor, None, by_sequence
        )
        center = ca.mean(axis=0, keepdims=True, dtype=np.float32)
        return Protein(
            pos=ca - center,
            x=x,
            seq=seq,
            all_atom_pos=atoms.astype(np.float32) - center,
            all_atom_names=elements,
            all_atom_residue_ids=residue_ids,
            full_protein_center=center,
            chain_lengths=lengths,
        )

    @staticmethod
    def prepare(mol: Chem.Mol, center: np.ndarray):
        ligand = get_ligand_without_randomization(mol, center)
        if ligand.x is None:
            raise ValueError("Matcha could not featurize the ligand")
        ligand.true_pos = ligand.pos.copy()
        ligand.orig_pos_before_augm = ligand.pos.copy()
        return ligand

    def predict(
        self, stage, ligands, protein, previous, seed, *, regions=None, restrain=False, trace=False
    ):
        # Seed by structure so changing the chunk size or splitting on failure
        # does not recycle the same orientation and translation for every chunk.
        seeds = {
            key: int.from_bytes(
                hashlib.sha256(
                    f"{seed}:{stage}:{Chem.MolToSmiles(ligand.orig_mol)}".encode()
                ).digest()[:4]
            )
            for key, ligand in ligands.items()
        }

        def collate(rows):
            samples = []
            # Keep the slot assigned to this pose even when a batch cuts across
            # a molecule. A new augmentation rotates every sphere at each stage.
            bounds = np.zeros((len(rows), 4), dtype=np.float32) if restrain else None
            for i, (key, idx) in enumerate(rows):
                if idx == 0:
                    np.random.seed(seeds[key])
                    torch.random.default_generator.manual_seed(seeds[key])
                prior = None if previous is None else previous[key][idx]
                item = _sample(key, ligands[key], protein, stage, prior)
                if regions is not None:
                    center = place_sample(item, stage, idx, regions)
                    if bounds is not None and center is not None:
                        bounds[i] = (*center, 1)
                samples.append(item)
            data = complex_collate_fn(samples)
            if regions is not None or trace:
                data["strict"] = True
            if bounds is not None:
                data["bounds"] = torch.from_numpy(bounds)
            if trace and stage == 1:
                origin = protein.full_protein_center.reshape(3)
                data["starts"] = [
                    s.ligand.pos.mean(0) @ s.original_augm_rot + origin for s in samples
                ]
            return data

        # Preserve sample order. Bound padding independently of outer chunk size.
        keys = sorted(ligands, key=lambda k: len(ligands[k].pos))
        rows = [(key, idx) for key in keys for idx in range(POSES)]
        width = len(protein.pos) + len(ligands[keys[-1]].pos)
        batch_size = max(1, self.gpu_batch_tokens // width)
        loader = DataLoader(rows, batch_size=batch_size, collate_fn=collate, num_workers=0)
        # Upstream augmentation uses NumPy (including scipy Rotation) and torch.
        # Reset each stage so resuming a chunk is reproducible.
        state = np.random.get_state()
        try:
            with (
                torch.cuda.device(self.device),
                torch.random.fork_rng(devices=[self.device.index]),
                torch.no_grad(),
            ):
                torch.cuda.manual_seed((seed + stage - 1) % 2**32)
                if self.batched:
                    return run_batched(loader, self.models[stage], self.device, stage)
                return run_evaluation(
                    loader,
                    num_steps=10,
                    solver=euler,
                    model=self.models[stage],
                    device=str(self.device),
                    solver_kwargs={"record_history": False, "record_trajectory": False},
                )
        finally:
            np.random.set_state(state)

    def geometry(self, key, protein, ligand, positions):
        # Upstream fast filters resolve the device as "cuda". Keep them on the
        # selected GPU even if the host has multiple devices.
        with torch.cuda.device(self.device):
            checks = calc_posebusters(
                positions,
                protein.all_atom_pos + protein.full_protein_center,
                ligand.x[:, 0] - 1,
                protein.all_atom_names,
                key,
                ligand.orig_mol,
            )
        if checks is None:
            raise ValueError(f"Matcha could not evaluate geometry for {key}")
        return checks
