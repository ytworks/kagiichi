"""Exercise real preparation, batch files, resume, clustering and exports without CUDA."""

import csv
import gc
import io
import json
import unittest
import weakref
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from rdkit import Chem

from kagiichi.cli import main
from kagiichi.runs import digest

PDB = "ATOM      1  CA  ALA A  10       9.000 -20.000   3.000  1.00 25.00           C\nEND\n"


class FixedBackend:
    def __init__(self):
        self.calls = []
        self.reject = True

    def dock(self, ligands, receptor, scratch):
        self.calls.append(tuple(ligands))
        if self.reject and "f1v0" in ligands:
            raise ValueError("bad ligand")
        result = {}
        for key, mol in ligands.items():
            pose = Chem.RemoveAllHs(mol)
            conf = pose.GetConformer()
            xyz = conf.GetPositions()
            conf.SetPositions(xyz - xyz.mean(axis=0) + np.array([10.0, -20.0, 5.0]))
            result[key] = [] if key == "f0v0" else [pose]
        return result


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pdb = self.root / "example.pdb"
        self.pdb.write_text(PDB)
        self.csv = self.root / "fragments.csv"
        self.csv.write_text(
            "ID,SMILES\n"
            + "".join(f"{a}{b},N{'C' * a}O{'C' * b}\n" for a in range(1, 7) for b in range(1, 6))
            + "bad,Cl.CCO\n"
        )
        self.out = self.root / "run"
        self.cmd = [
            "predict",
            "--receptor",
            str(self.pdb),
            "--library",
            str(self.csv),
            "--out",
            str(self.out),
            "--batch-size",
            "12",
        ]

    def test_output_and_replay(self):
        with patch("kagiichi.cli.MatchaBackend", return_value=FixedBackend()) as backend:
            self.assertEqual(main(self.cmd), 0)
        backend.assert_called_once_with(Path("/models"), "cuda:0", 777)
        manifest = json.loads((self.out / "run_manifest.json").read_text())
        self.assertNotIn("inference", manifest["settings"])
        self.assertNotIn("gpu_batch_tokens", manifest["settings"])
        self.assertEqual(manifest["completed"], 31)
        self.assertEqual(
            manifest["counts"],
            {"ok": 28, "geometry_rejected": 1, "inference_failed": 1, "preparation_failed": 1},
        )
        with (self.out / "fragment_status.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 31)
        self.assertIn("bad ligand", rows[1]["reason"])
        with (self.out / "sites/01/box.csv").open() as file:
            header, values = csv.reader(file)
        self.assertEqual(header, [*list("XYZ"), "DX", "DY", "DZ"])
        np.testing.assert_allclose(
            np.array(values, dtype=float), [10, -20, 5, 20, 20, 20], atol=1.5
        )
        self.assertTrue((self.out / "viewer.html").is_file())
        replay = self.root / "replay"
        cmd = ["analyze", "--run", str(self.out), "--out", str(replay)]
        self.assertEqual(main(cmd), 0)
        for file in (
            "sites.csv",
            "fragment_status.csv",
            "viewer.html",
            "sites/01/box.csv",
            "sites/01/pharmacophores.csv",
        ):
            self.assertEqual((self.out / file).read_bytes(), (replay / file).read_bytes())
        self.assertEqual(main(self.cmd), 1)
        self.assertEqual(main([*self.cmd, "--resume", "--seed", "12"]), 1)
        (self.out / "checkpoints/000000.json.gz").write_bytes(b"truncated")
        self.assertEqual(main([*self.cmd, "--resume"]), 1)

    def test_map_labels_cannot_create_a_site_or_query(self):
        self.csv.write_text("ID,SMILES\n" + "".join(f"{i},OCC[OH:{i}]\n" for i in range(1, 23)))
        with patch("kagiichi.cli.MatchaBackend", return_value=FixedBackend()) as backend:
            self.assertEqual(main(self.cmd), 0)
            self.assertEqual(main([*self.cmd, "--resume"]), 0)
            backend.assert_called_once()
        manifest = json.loads((self.out / "run_manifest.json").read_text())
        self.assertEqual(manifest["accepted_poses"], 20)
        self.assertEqual(manifest["sites"], 0)
        self.assertFalse((self.out / "sites/01/kagiana.csv").exists())

    def test_explicit_hydrogen_on_a_mapped_atom_cannot_create_a_fifth_scaffold(self):
        # The first two fragments are dropped by the backend. The rest span four ring sizes.
        rows = ["CCO", "CCN"] + [
            "C" * chain + "C=C1" + "C" * (ring - 1) + "1"
            for ring in range(4, 8)
            for chain in range(1, 6)
        ]
        rows[12] = "C[CH:1]=C1CCCCC1"
        self.csv.write_text("ID,SMILES\n" + "".join(f"{i},{s}\n" for i, s in enumerate(rows)))
        with patch("kagiichi.cli.MatchaBackend", return_value=FixedBackend()):
            self.assertEqual(main(self.cmd), 0)
        manifest = json.loads((self.out / "run_manifest.json").read_text())
        self.assertEqual(manifest["accepted_poses"], 20)
        self.assertEqual(manifest["sites"], 0)

    def test_resume_of_legacy_reports_only_flags_affected_labels(self):
        original = self.csv.read_text()
        for label, expected in (("21", 0), ("$$$$", 1)):
            with (
                self.subTest(label=label),
                patch("kagiichi.cli.MatchaBackend", return_value=FixedBackend()),
            ):
                self.csv.write_text(original.replace("\n21,", f"\n{label},"))
                out = self.root / f"legacy-{expected}"
                cmd = [*self.cmd, "--out", str(out)]
                self.assertEqual(main(cmd), 0)
                self.assertEqual(main([*cmd, "--resume"]), 0)
                path = out / "run_manifest.json"
                manifest = json.loads(path.read_text())
                manifest.pop("report_version", None)
                path.write_text(json.dumps(manifest))
                self.assertEqual(main([*cmd, "--resume"]), expected)

    def test_old_mapped_reports_require_reanalysis_without_repeating_docking(self):
        self.csv.write_text("ID,SMILES\n" + "".join(f"{i},OCC[OH:{i}]\n" for i in range(1, 23)))
        # Older batches used the mapped SMILES as both keys for acyclic molecules.
        with (
            patch("kagiichi.cli.MatchaBackend", return_value=FixedBackend()),
            patch("kagiichi.batches.identity", side_effect=lambda m: (Chem.MolToSmiles(m),) * 2),
        ):
            self.assertEqual(main(self.cmd), 0)
        path = self.out / "run_manifest.json"
        manifest = json.loads(path.read_text())
        manifest.pop("report_version", None)
        path.write_text(json.dumps(manifest))
        resume = [*self.cmd, "--resume"]
        replay = self.root / "replay"
        with patch("kagiichi.cli.MatchaBackend") as backend:
            with redirect_stderr(io.StringIO()) as log:
                self.assertEqual(main(resume), 1)
            self.assertIn("analyze", log.getvalue())
            self.assertEqual(main(["analyze", "--run", str(self.out), "--out", str(replay)]), 0)
            self.assertEqual(json.loads((replay / path.name).read_text())["sites"], 0)
            # A run interrupted before analysis can finish in place with its old batches.
            manifest["state"] = "analyzing"
            path.write_text(json.dumps(manifest))
            self.assertEqual(main(resume), 0)
            self.assertEqual(json.loads(path.read_text())["sites"], 0)
            self.assertEqual(main(resume), 0)
            backend.assert_not_called()

    def test_inference_options_are_recorded_and_passed_to_the_backend(self):
        self.csv.write_text("ID,SMILES\nA,CCO\nB,CCN\nC,CCC\n")
        for mode, tokens in (("matcha", 30000), ("batched", 15000), ("batched", 30000)):
            out = self.root / f"{mode}-{tokens}"
            options = ["--inference", mode, "--gpu-batch-tokens", str(tokens)]
            with (
                self.subTest(mode=mode, tokens=tokens),
                patch("kagiichi.cli.MatchaBackend", return_value=FixedBackend()) as backend,
            ):
                self.assertEqual(main([*self.cmd, "--out", str(out), *options]), 0)
                backend.assert_called_once_with(
                    Path("/models"), "cuda:0", 777, inference=mode, gpu_batch_tokens=tokens
                )
                settings = json.loads((out / "run_manifest.json").read_text())["settings"]
                self.assertEqual(settings["inference"], mode)
                self.assertEqual(settings["gpu_batch_tokens"], tokens)
                self.assertEqual(settings["batch_size"], 12)

    def test_invalid_inference_options_are_rejected_before_starting_a_run(self):
        for option, value in (("--gpu-batch-tokens", "0"), ("--inference", "unknown")):
            with (
                self.subTest(option=option),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                main([*self.cmd, option, value])
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(self.out.exists())

    def test_resume_skips_completed_batch(self):
        backend = FixedBackend()
        backend.reject = False
        self.cmd = [*self.cmd, "--limit", "26"]
        with patch("kagiichi.cli.MatchaBackend", return_value=backend):
            # Disable the bad molecule path in the first batch for this test.
            original = backend.dock
            calls = []

            def interrupt(ligands, receptor, scratch):
                calls.append(tuple(ligands))
                if len(calls) == 2:
                    raise KeyboardInterrupt
                return original(ligands, receptor, scratch)

            with (
                patch.object(backend, "dock", side_effect=interrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                main(self.cmd)
            backend.calls.clear()
            before = (self.out / "run_manifest.json").read_bytes()
            for option, value in (("--inference", "batched"), ("--gpu-batch-tokens", "30000")):
                with self.subTest(option=option):
                    self.assertEqual(main([*self.cmd, "--resume", option, value]), 1)
                    self.assertEqual((self.out / "run_manifest.json").read_bytes(), before)
                    self.assertEqual(backend.calls, [])
            defaults = ["--inference", "matcha", "--gpu-batch-tokens", "15000"]
            self.assertEqual(main([*self.cmd, "--resume", *defaults]), 0)
            self.assertFalse(set(backend.calls[0]) & set(calls[0]))

    def test_resume_and_reanalysis_refuse_legacy_nondecimal_pdb_numbers(self):
        with patch("kagiichi.cli.MatchaBackend", return_value=FixedBackend()):
            self.assertEqual(main(self.cmd), 0)
        receptor = self.out / "receptor.pdb"
        original = receptor.read_text()
        path = self.out / "run_manifest.json"
        manifest = json.loads(path.read_text())
        for field in ("A000", "9RIG"):
            replay = ["analyze", "--run", str(self.out), "--out", str(self.root / field)]
            receptor.write_text(original[:22] + field + original[26:])
            manifest["receptor_sha256"] = digest(receptor)
            path.write_text(json.dumps(manifest))
            for cmd in ([*self.cmd, "--resume"], replay):
                with (
                    self.subTest(field=field, command=cmd[0]),
                    redirect_stderr(io.StringIO()) as log,
                ):
                    self.assertEqual(main(cmd), 1)
                    self.assertIn("residue number", log.getvalue())

    def test_resume_rejects_reanalysis_and_missing_reports(self):
        with patch("kagiichi.cli.MatchaBackend", return_value=FixedBackend()):
            self.assertEqual(main(self.cmd), 0)
        replay = self.root / "replay"
        self.assertEqual(main(["analyze", "--run", str(self.out), "--out", str(replay)]), 0)
        with patch("kagiichi.cli.MatchaBackend") as backend:
            cmd = [*self.cmd, "--resume"]
            self.assertEqual(main(cmd), 0)
            self.assertEqual(main([*cmd, "--out", str(replay)]), 1)
            (self.out / "sites/01/box.csv").write_text("X,Y,Z,DX,DY,DZ\n")
            self.assertEqual(main(cmd), 1)
            (self.out / "sites/01/box.csv").unlink()
            self.assertEqual(main(cmd), 1)
            backend.assert_not_called()

    def test_zero_accepted_poses(self):
        self.csv.write_text("ID,SMILES\n001,CCN\n")
        with patch("kagiichi.cli.MatchaBackend", return_value=FixedBackend()):
            self.assertEqual(main(self.cmd), 1)
        self.assertFalse((self.out / "sites.csv").exists())
        self.assertIn("geometry_rejected", (self.out / "fragment_status.csv").read_text())

    def test_failed_singleton_does_not_block_next_fragment(self):
        self.csv.write_text("ID,SMILES\nA,CCO\nB,CCN\nC,CCF\n")
        self.cmd[-1] = "1"
        with patch("kagiichi.cli.MatchaBackend", return_value=FixedBackend()):
            self.assertEqual(main(self.cmd), 0)
        with (self.out / "fragment_status.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(
            [row["status"] for row in rows], ["geometry_rejected", "inference_failed", "ok"]
        )

    def test_later_ligands_can_reuse_memory_after_a_failed_inference(self):
        self.csv.write_text("ID,SMILES\nA,CCO\nB,CCN\n")

        class LimitedBackend(FixedBackend):
            allocation = None

            def dock(self, ligands, receptor, scratch):
                if "f0v0" in ligands:
                    buffer = np.zeros(1)
                    self.allocation = weakref.ref(buffer)
                    raise RuntimeError("insufficient device memory")
                gc.collect()
                if self.allocation() is not None:
                    raise RuntimeError("previous allocation is still held")
                return super().dock(ligands, receptor, scratch)

        backend = LimitedBackend()
        backend.reject = False
        with patch("kagiichi.cli.MatchaBackend", return_value=backend):
            self.assertEqual(main(self.cmd), 0)
        with (self.out / "fragment_status.csv").open() as stream:
            a, b = csv.DictReader(stream)
        self.assertIn("insufficient device memory", a["reason"])
        self.assertEqual(b["status"], "ok")
