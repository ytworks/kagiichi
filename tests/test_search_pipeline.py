"""Exercise public search options, trace retention, replay and resume on CPU."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from rdkit import Chem

from kagiichi.cli import main
from kagiichi.matcha import _FAST_CHECKS
from kagiichi.runs import MANIFEST, verified_records
from kagiichi.search import plan


class TraceRuntime:
    def __init__(self):
        self.calls = []

    @staticmethod
    def protein(path):
        return SimpleNamespace(full_protein_center=np.array([[10, 20, 30]], np.float32))

    @staticmethod
    def prepare(mol, center):
        return SimpleNamespace(orig_mol=Chem.RemoveAllHs(mol))

    def predict(self, stage, ligands, protein, previous, seed, **options):
        self.calls.append((stage, options))
        result = {}
        for key, ligand in ligands.items():
            xyz = ligand.orig_mol.GetConformer().GetPositions()
            result[key] = []
            for idx in range(8):
                offset = np.array([stage, 0, idx])
                result[key].append(
                    {
                        "initial": np.array([10, 20, 30 + idx]),
                        "tr_pred_init": offset,
                        "transformed_orig": xyz - xyz.mean(0) + offset,
                        "full_protein_center": protein.full_protein_center,
                    }
                )
        return result

    @staticmethod
    def geometry(key, protein, ligand, positions):
        mask = np.arange(8) == 5 if key == "f0v0" else np.zeros(8, bool)
        return dict.fromkeys(_FAST_CHECKS, mask)


class SearchPipelineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.receptor = self.root / "input.pdb"
        self.receptor.write_text(
            "ATOM      1  CA  ALA A  10      10.000  20.000  30.000  1.00 25.00           C\nEND\n"
        )
        library = self.root / "library.csv"
        library.write_text("ID,SMILES\nA,CCO\nB,CCN\nC,CC.Cl\n")
        self.out = self.root / "out"
        self.args = [
            "predict",
            "--receptor",
            str(self.receptor),
            "--library",
            str(library),
            "--out",
            str(self.out),
            "--batch-size",
            "2",
        ]
        self.runtime = TraceRuntime()
        self.enterContext(patch("kagiichi.matcha.verify_models"))
        self.factory = self.enterContext(
            patch("kagiichi.matcha._runtime", return_value=self.runtime)
        )

    def test_requires_batched_before_writing_output(self):
        for options in (["--trace-stages"], ["--search", "regional"], ["--search", "seeded"]):
            with self.subTest(options=options):
                self.assertEqual(main([*self.args, *options]), 1)
                self.assertFalse(self.out.exists())
        self.factory.assert_not_called()

    def test_omitting_search_runs_global_and_resumes_as_global(self):
        for name, options in (("default", []), ("batched", ["--inference", "batched"])):
            with self.subTest(name=name):
                out = self.root / name
                args = [*self.args, "--out", str(out), *options]
                self.runtime.calls.clear()
                self.assertEqual(main(args), 0)
                run = json.loads((out / MANIFEST).read_text())
                self.assertEqual(run["settings"]["poses_per_variant"], 8)
                self.assertNotIn("regions", run["settings"])
                self.assertEqual(self.runtime.calls, [(1, {}), (2, {}), (3, {})])
                self.runtime.calls.clear()
                self.assertEqual(main([*args, "--resume", "--search", "global"]), 0)
                self.assertEqual(self.runtime.calls, [])

    def test_trace_keeps_rejections_and_matches_accepted_final_pose(self):
        for mode in ("global", "seeded", "regional"):
            out = self.root / mode
            args = [*self.args, "--out", str(out), "--inference", "batched", "--search", mode]
            self.runtime.calls.clear()
            self.assertEqual(main([*args, "--trace-stages"]), 0)
            run = json.loads((out / MANIFEST).read_text())
            self.assertEqual(run["settings"].get("search", "global"), mode)
            self.assertTrue(run["settings"]["trace_stages"])
            self.assertEqual([s for s, _ in self.runtime.calls], [1, 2, 3])
            for _, options in self.runtime.calls:
                self.assertTrue(options["trace"])
                if mode == "global":
                    self.assertNotIn("regions", options)
                else:
                    self.assertEqual(options["restrain"], mode == "regional")
                    planned = plan(out / "receptor.pdb")
                    self.assertEqual(run["settings"]["regions"], planned)
                    np.testing.assert_allclose(options["regions"], planned)
            first, second, failed = verified_records(out, run)
            self.assertEqual(first["valid_poses"], 1)
            self.assertEqual(second["valid_poses"], 0)
            self.assertEqual(failed["trace"], {})
            for key, record in (("f0v0", first), ("f1v0", second)):
                trace = record["trace"][key]
                self.assertEqual(len(trace), 8)
                for i, row in enumerate(trace):
                    np.testing.assert_allclose(
                        row["centers"], [[x, 20, 30 + i] for x in range(10, 14)]
                    )
                    self.assertEqual(row["accepted"], key == "f0v0" and i == 5)
                    self.assertEqual(row["checks"], dict.fromkeys(_FAST_CHECKS, row["accepted"]))
            self.assertEqual(main([*args, "--resume"]), 1)
            self.assertEqual(main([*args, "--resume", "--trace-stages"]), 0)
            self.assertEqual(main(["analyze", "--run", str(out), "--out", str(out / "replay")]), 0)
            replay = json.loads((out / "replay" / MANIFEST).read_text())
            self.assertEqual(replay["settings"], run["settings"])
            self.assertEqual(replay["accepted_poses"], 1)

    def test_resume_rejects_another_search_or_changed_centers(self):
        cmd = [*self.args, "--inference", "batched", "--search", "seeded"]
        self.assertEqual(main(cmd), 0)
        path = self.out / MANIFEST
        original = path.read_bytes()
        run = json.loads(original)
        self.assertTrue(all("trace" not in r for r in verified_records(self.out, run)))
        for mode in ("global", "regional"):
            self.assertEqual(main([*cmd, "--resume", "--search", mode]), 1)
            self.assertEqual(path.read_bytes(), original)
        run["settings"]["regions"][0][0] += 10
        path.write_text(json.dumps(run))
        self.assertEqual(main([*cmd, "--resume"]), 1)
        self.assertEqual(
            main(["analyze", "--run", str(self.out), "--out", str(self.root / "other")]), 1
        )
        self.factory.assert_called_once()

    def test_incomplete_geometry_does_not_become_a_traced_miss(self):
        flags = dict.fromkeys(_FAST_CHECKS, [True] * 7 + [np.nan])
        with patch.object(self.runtime, "geometry", return_value=flags):
            self.assertEqual(
                main(
                    [
                        *self.args,
                        "--inference",
                        "batched",
                        "--trace-stages",
                        "--allow-geometry-miss",
                    ]
                ),
                1,
            )
        run = json.loads((self.out / MANIFEST).read_text())
        self.assertEqual(run["counts"]["inference_failed"], 2)
        self.assertTrue(all(not r["trace"] for r in verified_records(self.out, run)))
