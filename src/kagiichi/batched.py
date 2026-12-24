"""GPU batching for the pinned Matcha model, without changing its weights or step count.

Adapted from Frolova et al., LigandPro/Matcha (24f1578), CC BY-NC 4.0.
https://github.com/LigandPro/Matcha/tree/24f1578d5e5d56a5b81d0e9ca9a7563596fcfa7f
https://creativecommons.org/licenses/by-nc/4.0/
"""

import torch
from matcha.models import MatchaModel
from matcha.utils.rotation import expm_SO3
from matcha.utils.transforms import compute_batch_ligand_centers, rotvec_to_rotmat
from tqdm import tqdm

from .search import RADIUS


class BatchedMatchaModel(MatchaModel):
    def get_edge_types(self, ligand_tokens, protein_tokens, num_types, device):
        # Same undirected pair IDs as Matcha's upper-triangle assignment. Avoid
        # materializing and repeatedly indexing the matrix with a CPU mask.
        cls = torch.arange(num_types - 2, num_types, device=device)
        tokens = [cls.expand(len(ligand_tokens), 2), ligand_tokens]
        if protein_tokens is not None:
            tokens.append(protein_tokens + len(self.ligand_atom_types))
        ids = torch.cat(tokens, dim=1)
        pairs = ids.unsqueeze(2) * num_types + ids.unsqueeze(1)
        return torch.minimum(pairs, pairs.mT)


def _torsions(model, ligand, embedding, rows):
    """Predict all rotations together, including batches with rigid molecules."""
    bonds = ligand.rotatable_bonds_ext
    vectors = ligand.pos[rows, bonds.start] - ligand.pos[rows, bonds.end]
    mask = bonds.mask_rotate.unsqueeze(-1)
    pooled = (embedding[:, None] * mask).sum(2) / mask.sum(2).clamp_min(1)
    inputs = pooled + model.torsion_vector_encoding(vectors)
    padding = bonds.is_padded_mask
    inputs.masked_fill_(padding[..., None], 0)
    attention = padding[:, None, None, :].to(inputs.dtype) * torch.finfo(inputs.dtype).min
    decoded = model.tor_decoder(inputs, attention_mask=attention)["last_hidden_state"]
    return model.tor_head(decoded)[..., 0]


def _rotate(batch, angles, rows):
    # Bond i+1 must use coordinates after bond i, but poses are independent.
    ligand = batch.ligand
    bonds = ligand.rotatable_bonds_ext
    center = compute_batch_ligand_centers(batch)
    pos = ligand.pos
    for i in range(angles.shape[1]):
        origin = pos[rows, bonds.end[:, i]]
        axis = pos[rows, bonds.start[:, i]] - origin
        length = torch.linalg.vector_norm(axis, dim=-1)
        length.masked_fill_(bonds.is_padded_mask[:, i], 1)
        rotation = torch.vmap(rotvec_to_rotmat)(axis * angles[:, i, None] / length[:, None])
        shifted = pos - origin[:, None]
        rotated = torch.bmm(shifted, rotation.mT) + origin[:, None]
        pos = torch.where(bonds.mask_rotate[:, i, :, None].bool(), rotated, pos)
    ligand.pos = pos
    # Rigid molecules skip recentering in the reference implementation.
    moved = pos - compute_batch_ligand_centers(batch)[:, None] + center[:, None]
    movable = (ligand.num_rotatable_bonds[:, None] > 0) & ~ligand.is_padded_mask
    ligand.pos = torch.where(movable[..., None], moved, pos)


def _project(translation, bounds):
    """Project only overflowing local centroids. Preserve other rows bit for bit."""
    centers, active = bounds[:, :3], bounds[:, 3:].bool()
    displacement = translation - centers
    length = torch.linalg.vector_norm(displacement, dim=-1, keepdim=True)
    clipped = centers + displacement * (RADIUS / length.clamp_min(RADIUS))
    return torch.where(active & (length > RADIUS), clipped, translation)


def _solve(batch, model, bounds=None):
    """Matcha's ten Euler updates, with pose-wise operations batched on the GPU."""
    ligand = batch.ligand
    rows = torch.arange(len(batch), device=ligand.pos.device)
    translation = ligand.init_tr
    ligand.t = torch.zeros_like(ligand.t)
    for _ in range(10):
        seq, _, _ = model.encode_complex(batch, predict_torsion=False)
        translation = translation + 0.1 * model.tr_head(seq[:, 0])
        if bounds is not None:
            translation = _project(translation, bounds)
        rotation = expm_SO3(model.rot_head(seq[:, 1]), 0.1)
        if model.predict_torsion_angles and ligand.rotatable_bonds_ext.start.shape[1]:
            angles = _torsions(model, ligand, seq[:, 2:], rows[:, None])
            _rotate(batch, 0.1 * angles, rows)
        centered = ligand.pos - compute_batch_ligand_centers(batch)[:, None]
        ligand.pos = torch.bmm(centered, rotation.mT) + translation[:, None]
        ligand.pos.masked_fill_(ligand.is_padded_mask[..., None], 0)
        ligand.t += 0.1


@torch.inference_mode()
def run_batched(loader, model, device, stage):
    """Transfer only the values consumed by the next stage or the final geometry checks."""
    results = {}
    for item in tqdm(loader, desc="Batched inference"):
        source = item["batch"]
        sizes = source.ligand.num_atoms.tolist()
        batch = source.clone_structure().to(device, non_blocking=True)
        if "bounds" in item:
            _solve(batch, model, item["bounds"].to(device, non_blocking=True))
        else:
            _solve(batch, model)
        if item.get("strict") and not torch.isfinite(batch.ligand.pos).all().item():
            raise ValueError("Non-finite Matcha coordinates in search experiment")
        rotation = batch.original_augm_rot
        if stage < 3:
            # find_rigid_alignment returns the optimized centroid as its translation.
            # Its SVD rotation is not used for any of kagiichi's three stages.
            centers = torch.nan_to_num(compute_batch_ligand_centers(batch))
            offsets = torch.bmm(centers[:, None], rotation)[:, 0].cpu().numpy()
        if stage > 1:
            coords = torch.bmm(batch.ligand.pos, rotation).cpu().numpy()
        if stage == 3:
            origins = batch.protein.full_protein_center.cpu().numpy()
        for i, (key, size) in enumerate(zip(batch.names, sizes, strict=True)):
            sample = {}
            if "starts" in item:
                sample["initial"] = item["starts"][i]
            if stage < 3:
                sample["tr_pred_init"] = offsets[i]
            if stage > 1:
                sample["transformed_orig"] = coords[i, :size]
            if stage == 3:
                sample["full_protein_center"] = origins[i]
            results.setdefault(key, []).append(sample)
    return results
