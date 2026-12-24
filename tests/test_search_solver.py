"""Run the three-stage tensor path on CPU with the optional Matcha stack, no weights."""

import unittest
from contextlib import nullcontext
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
from rdkit import Chem

from kagiichi.library import embed


@unittest.skipUnless(find_spec("torch") and find_spec("matcha"), "Requires Matcha dependencies")
class SearchSolverTests(unittest.TestCase):
    def test_every_step_in_rotated_batches_and_global_controls(self):
        import torch
        from matcha.cli import DEFAULT_CONF
        from matcha.dataset.complex_dataclasses import Protein
        from matcha.utils.transforms import compute_batch_ligand_centers

        from kagiichi.matcha_runtime import Runtime

        origin = np.array([[33, -43, 10]], dtype=np.float32)
        coords = np.array([[1, 2, 0], [-1, 0, 0], [0, -2, 0]], dtype=np.float32)
        protein = Protein(
            pos=coords,
            x=np.zeros((3, DEFAULT_CONF["llm_emb_dim"]), dtype=np.float32),
            seq=np.array([[1], [3], [5]]),
            all_atom_pos=coords,
            all_atom_names=np.array(["C", "N", "C"]),
            all_atom_residue_ids=np.arange(3),
            full_protein_center=origin,
            chain_lengths=[3],
        )

        # A deterministic translation of 10 Å per step in the input frame tries
        # to escape every local sphere, independent of the stage augmentation.
        class Drift:
            predict_torsion_angles = False
            tr_head = staticmethod(lambda x: x)
            rot_head = staticmethod(lambda x: x)

            def encode_complex(self, batch, predict_torsion):
                rotation = batch.original_augm_rot
                centers = compute_batch_ligand_centers(batch)
                observed.append(torch.bmm(centers[:, None], rotation)[:, 0].numpy() + origin)
                velocity = 100 * rotation[:, :, 0]
                return torch.stack([velocity, torch.zeros_like(velocity)], dim=1), None, None

        runner = Runtime.__new__(Runtime)
        runner.device = torch.device("cpu")
        runner.batched = True
        runner.models = dict.fromkeys((1, 2, 3), Drift())
        # Five rows per batch so one ligand is split and the middle batch mixes IDs.
        runner.gpu_batch_tokens = 35
        ligands = {
            name: runner.prepare(embed(Chem.MolFromSmiles(name), 777), origin)
            for name in ("CCO", "CCCC")
        }
        regions = np.array([[10, 15, 7], [15, 3, -5]], dtype=np.float32)
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(patch.object(torch.cuda, "device", return_value=nullcontext()))
        self.enterContext(patch.object(torch.cuda, "manual_seed"))
        self.enterContext(patch.object(torch.random, "fork_rng", return_value=nullcontext()))
        outcomes = {}
        for mode in ("global", "seeded", "regional"):
            inputs = []
            previous = None
            for stage in (1, 2, 3):
                observed = []
                previous = runner.predict(
                    stage,
                    ligands,
                    protein,
                    previous,
                    777,
                    trace=True,
                    regions=None if mode == "global" else regions,
                    restrain=mode == "regional",
                )
                self.assertEqual(len(observed), 40)
                # Reassemble sample order for every Euler step.
                for step in range(10):
                    inputs.append(np.concatenate(observed[step::10]).reshape(2, 8, 3))
            inputs.append(
                np.stack(
                    [
                        [
                            sample["transformed_orig"].mean(0) + origin[0]
                            for sample in previous[name]
                        ]
                        for name in ligands
                    ]
                )
            )
            outcomes[mode] = np.stack(inputs)

        global_poses, seeded, regional = outcomes.values()
        free = [0, 1, 4, 5, 6, 7]
        np.testing.assert_array_equal(global_poses[:, :, free], seeded[:, :, free])
        np.testing.assert_array_equal(global_poses[:, :, free], regional[:, :, free])
        np.testing.assert_array_equal(seeded[0], regional[0])
        np.testing.assert_allclose(
            seeded[-1] - seeded[0],
            np.broadcast_to([300, 0, 0], seeded[0].shape),
            rtol=0,
            atol=0.001,
        )
        local = np.linalg.norm(regional[:, :, 2:4] - regions, axis=-1)
        self.assertTrue((local[0] <= 2.001).all())
        np.testing.assert_allclose(local[1:], 4.0, rtol=0, atol=0.001)
