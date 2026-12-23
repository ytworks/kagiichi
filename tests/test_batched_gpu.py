"""Compare the CUDA batch path with pinned Matcha, without downloading any weights."""

import unittest
from importlib.util import find_spec

import numpy as np
from rdkit import Chem

from kagiichi.library import embed


@unittest.skipUnless(find_spec("torch") and find_spec("matcha"), "Requires the Matcha image")
class BatchedGpuTests(unittest.TestCase):
    def setUp(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA")
        self.device = "cuda:0"
        self.enterContext(torch.random.fork_rng(devices=[0]))
        self.enterContext(torch.no_grad())
        self.addCleanup(np.random.set_state, np.random.get_state())
        torch.random.default_generator.manual_seed(777)
        torch.cuda.manual_seed(777)
        np.random.seed(777)

    def models(self, stage):
        from matcha.cli import DEFAULT_CONF
        from matcha.models import MatchaModel
        from omegaconf import OmegaConf

        from kagiichi.batched import BatchedMatchaModel

        config = OmegaConf.create({**DEFAULT_CONF, "num_transformer_blocks": 2})
        reference = MatchaModel(conf=config, use_qk_bias=stage != 2).eval()
        batched = BatchedMatchaModel(conf=config, use_qk_bias=stage != 2).eval()
        batched.load_state_dict(reference.state_dict())
        return reference.to(self.device), batched.to(self.device)

    def test_symmetric_edge_types_with_padding_and_special_tokens(self):
        import torch

        reference, batched = self.models(stage=1)
        ligand = torch.tensor([[1, 3, 0], [2, 1, 2]], device=self.device)
        protein = torch.tensor([[3, 4], [1, 2]], device=self.device)
        for tokens, count in (
            (None, reference.ligand_num_types),
            (protein, reference.complex_num_types),
        ):
            expected = reference.get_edge_types(ligand, tokens, count, self.device)
            actual = batched.get_edge_types(ligand, tokens, count, self.device)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_poses_match_euler_in_each_stage_and_keep_order_across_batches(self):
        from matcha.cli import DEFAULT_CONF
        from matcha.dataset.complex_dataclasses import Protein
        from matcha.dataset.pdbbind import complex_collate_fn
        from matcha.utils.inference import euler, run_evaluation

        from kagiichi.batched import run_batched
        from kagiichi.matcha_runtime import Runtime, _sample

        center = np.array([[1, -2, 3]], dtype=np.float32)
        coords = np.array([[1, 0, 0], [0, 1, 1], [-1, -1, -1]], dtype=np.float32)
        protein = Protein(
            pos=coords,
            x=np.random.randn(3, DEFAULT_CONF["llm_emb_dim"]).astype(np.float32),
            seq=np.array([[1], [3], [5]]),
            all_atom_pos=coords,
            all_atom_names=np.array(["C", "N", "C"]),
            all_atom_residue_ids=np.arange(3),
            full_protein_center=center,
            chain_lengths=[3],
        )
        keys = ("CCO", "CCCC", "CCOCCO")
        ligands = {k: Runtime.prepare(embed(Chem.MolFromSmiles(k), 777), center) for k in keys}
        self.assertEqual([len(ligands[k].rotatable_bonds) for k in keys], [0, 1, 3])

        # Each stage takes identical inputs in both paths. The last batch is rigid only.
        previous = None
        for stage, fields in enumerate(
            [
                ("tr_pred_init",),
                ("tr_pred_init", "transformed_orig"),
                ("transformed_orig", "full_protein_center"),
            ],
            start=1,
        ):
            reference, batched = self.models(stage)
            batches = []
            for i, names in enumerate((keys, keys[::-1], keys[:1])):
                samples = []
                for key in names:
                    prior = previous[key][i] if previous else None
                    samples.append(_sample(key, ligands[key], protein, stage, prior))
                batches.append(complex_collate_fn(samples))
            previous = run_evaluation(
                batches,
                num_steps=10,
                solver=euler,
                model=reference,
                device=self.device,
                solver_kwargs={"record_history": False, "record_trajectory": False},
            )
            actual = run_batched(batches, batched, self.device, stage)
            self.assertEqual(actual.keys(), previous.keys())
            for key in keys:
                self.assertEqual(len(actual[key]), len(previous[key]))
                for i, expected in enumerate(previous[key]):
                    for field in fields:
                        with self.subTest(stage=stage, key=key, pose=i, field=field):
                            np.testing.assert_allclose(
                                actual[key][i][field],
                                expected[field],
                                rtol=1e-5,
                                atol=1e-4,
                                equal_nan=False,
                            )
