"""Distinguish a completed geometric miss from failed or incomplete inference."""

import csv
import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rdkit import Chem

from kagiichi import cli
from kagiichi.library import DEFAULT_LIBRARY, read_library
from scripts import benchmark_gpcr as benchmark


class RejectAll:
    def dock(self, ligands, receptor, scratch):
        return {key: [] for key in ligands}


class MixedFailure(RejectAll):
    def dock(self, ligands, receptor, scratch):
        if "f0v0" in ligands:
            raise ValueError("explicit inference error")
        return super().dock(ligands, receptor, scratch)


class EmptyRunTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "receptors").mkdir()
        for case in benchmark.CASES:
            (self.root / "receptors" / f"{case.pdb}.pdb").write_text(
                "ATOM      1  CA  ALA A  10       9.000 -20.000   3.000  1.00 25.00           C\nEND\n"
            )
        self.library = self.root / "fragments.csv"
        self.library.write_text("ID,SMILES\nA,CCCO\n")
        self.out = self.root / "predictions" / "2RH1"
        self.enterContext(redirect_stdout(io.StringIO()))
        self.errors = self.enterContext(redirect_stderr(io.StringIO()))

    def benchmark(self, backend, *options):
        # Exercise the actual child CLI, replacing only the model and process boundary.
        def invoke(command, *, check):
            result = cli.main(command[3:])
            if result and check:
                raise subprocess.CalledProcessError(result, command)
            return subprocess.CompletedProcess(command, result)

        argv = [
            "benchmark_gpcr.py",
            "predict",
            "--root",
            str(self.root),
            "--library",
            str(self.library),
            *options,
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(benchmark.subprocess, "run", side_effect=invoke),
            patch.object(cli, "MatchaBackend", return_value=backend),
        ):
            return benchmark.main()

    def test_all_excluded_continues_through_all_receptors_and_resume(self):
        self.assertEqual(self.benchmark(RejectAll()), 0)
        self.assertEqual(self.benchmark(None, "--resume"), 0)
        for case in benchmark.CASES:
            folder = self.out.parent / case.pdb
            self.assertEqual(benchmark.read_sites(folder), [])
        # An earlier empty run must not mask an unrelated failure on the same path.
        self.assertNotEqual(self.benchmark(None, "--resume", "--seed", "11"), 0)

    def test_benchmark_forwards_gpu_settings_and_requires_them_on_resume(self):
        options = ["--split", "dev", "--inference", "batched", "--gpu-batch-tokens", "30000"]
        self.assertEqual(self.benchmark(RejectAll(), *options), 0)
        for pdb in ("2RH1", "7TRP"):
            settings = json.loads((self.out.parent / pdb / cli.MANIFEST).read_text())["settings"]
            self.assertEqual(settings["inference"], "batched")
            self.assertEqual(settings["gpu_batch_tokens"], 30000)
        self.assertEqual(self.benchmark(None, *options, "--resume"), 0)
        self.assertNotEqual(self.benchmark(None, "--split", "dev", "--resume"), 0)

    def test_known_embedding_failure_does_not_mask_a_completed_geometry_miss(self):
        bad = next(r for r in read_library(DEFAULT_LIBRARY) if r.uid == "Z3327103110")
        with self.library.open("a") as f:
            csv.writer(f).writerow((bad.uid, bad.smiles))
        self.assertEqual(self.benchmark(RejectAll(), "--split", "dev"), 0)
        self.assertEqual(benchmark.read_sites(self.out), [])
        state = json.loads((self.out / cli.MANIFEST).read_text())
        self.assertEqual(state["counts"], {"preparation_failed": 1, "geometry_rejected": 1})
        self.assertEqual(state["variant_counts"], {"preparation_failed": 2, "geometry_rejected": 1})
        self.assertIn("preparation_failed", self.errors.getvalue())

    def test_all_rejected_requires_consistent_status_numbers(self):
        # A parse failure has zero variants. A rejected fragment can also have a
        # sibling that failed preparation, so fragment and variant counts differ.
        self.out.mkdir(parents=True)
        run = {
            "state": "no_valid_poses",
            "total": 2,
            "completed": 2,
            "accepted_poses": 0,
            "counts": {"geometry_rejected": 1, "preparation_failed": 1},
            "variant_counts": {"geometry_rejected": 1, "preparation_failed": 1},
        }
        (self.out / cli.MANIFEST).write_text(json.dumps(run))
        status = self.out / "fragment_status.csv"
        rows = (
            "id,status,variants,valid_poses,reason\n"
            "A,geometry_rejected,2,0,f0v0: embedding failed\n"
            "B,preparation_failed,0,0,invalid smiles\n"
        )
        status.write_text(rows)
        self.assertEqual(benchmark.read_sites(self.out), [])
        for numbers in ("2,1", ",0", "0,0", "-1,0", "x,0", "2,", "2,-1", "2,0.5", "1,0"):
            status.write_text(rows.replace("2,0", numbers))
            with self.subTest(numbers=numbers), self.assertRaises(ValueError):
                benchmark.read_sites(self.out)
        status.write_text(rows.replace("0,0,invalid", "0,1,invalid"))
        with self.assertRaises(ValueError):
            benchmark.read_sites(self.out)
        for uid in ("", "A"):
            status.write_text(rows.replace("B,preparation_failed", f"{uid},preparation_failed"))
            with self.subTest(uid=uid), self.assertRaises(ValueError):
                benchmark.read_sites(self.out)
        status.write_text(rows)
        (self.out / cli.MANIFEST).write_text(json.dumps({**run, "sites": 1}))
        with self.assertRaises(ValueError):
            benchmark.read_sites(self.out)

    def test_all_rejected_checks_each_saved_fragment_even_if_totals_match(self):
        self.library.write_text("ID,SMILES\nA,CCO\nB,C[C@H](O)F |&1:1|\n")
        self.assertEqual(self.benchmark(RejectAll(), "--split", "dev"), 0)
        self.assertEqual(benchmark.read_sites(self.out), [])
        status = self.out / "fragment_status.csv"
        original = status.read_text()
        self.assertIn("A,geometry_rejected,1,0,", original)
        self.assertIn("B,geometry_rejected,2,0,", original)
        swapped = original.replace("A,geometry_rejected,1", "A,geometry_rejected,2").replace(
            "B,geometry_rejected,2", "B,geometry_rejected,1"
        )
        for change, data in (
            ("id", original.replace("A,geometry", "other,geometry")),
            ("variants", swapped),
            ("reason", original.replace("1,0,", "1,0,changed")),
        ):
            status.write_text(data)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "checkpoint"):
                benchmark.read_sites(self.out)
        status.write_text(original)
        manifest = self.out / cli.MANIFEST
        run = json.loads(manifest.read_text())
        self.assertEqual(run["variant_counts"], {"geometry_rejected": 3})
        run["variant_counts"] = {"geometry_rejected": 2, "preparation_failed": 1}
        manifest.write_text(json.dumps(run))
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            benchmark.read_sites(self.out)

    def test_zero_sites_can_have_accepted_poses_but_the_total_must_match(self):
        class AcceptOne:
            def dock(self, ligands, receptor, scratch):
                return {k: [Chem.RemoveAllHs(v)] for k, v in ligands.items()}

        self.assertEqual(self.benchmark(AcceptOne(), "--split", "dev"), 0)
        manifest = self.out / cli.MANIFEST
        run = json.loads(manifest.read_text())
        self.assertEqual((run["sites"], run["accepted_poses"]), (0, 1))
        self.assertEqual(benchmark.read_sites(self.out), [])
        for changes in ({"accepted_poses": 2}, {"variant_counts": {"geometry_rejected": 1}}):
            manifest.write_text(json.dumps({**run, **changes}))
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                benchmark.read_sites(self.out)

    def test_mixed_stereo_inference_failure_is_not_a_geometry_miss(self):
        self.library.write_text("ID,SMILES\nmixed,C[C@H](O)F |&1:1|\n")
        with patch.object(cli, "MatchaBackend", return_value=MixedFailure()):
            self.assertEqual(
                cli.main(
                    [
                        "predict",
                        "--library",
                        str(self.library),
                        "--receptor",
                        str(self.root / "receptors/2RH1.pdb"),
                        "--out",
                        str(self.out),
                    ]
                ),
                1,
            )
        with (self.out / "fragment_status.csv").open() as f:
            (row,) = list(csv.DictReader(f))
        self.assertEqual(row["status"], "inference_failed")
        self.assertIn("explicit inference error", row["reason"])
        state = json.loads((self.out / cli.MANIFEST).read_text())
        self.assertEqual(state["variant_counts"], {"inference_failed": 1, "geometry_rejected": 1})
        with self.assertRaises(ValueError):
            benchmark.read_sites(self.out)
        self.assertNotEqual(self.benchmark(None, "--resume"), 0)

    def test_no_prepared_molecule_is_not_a_geometry_miss(self):
        self.library.write_text("ID,SMILES\nA,Cl.CCO\n")
        self.assertNotEqual(self.benchmark(RejectAll()), 0)
        with self.assertRaises(ValueError):
            benchmark.read_sites(self.out)

    def test_legacy_ambiguous_stereo_failure_requires_rerun(self):
        self.out.mkdir(parents=True)
        run = {
            "state": "no_valid_poses",
            "total": 1,
            "completed": 1,
            "counts": {"geometry_rejected": 1},
            "accepted_poses": 0,
        }
        (self.out / cli.MANIFEST).write_text(json.dumps(run))
        (self.out / "fragment_status.csv").write_text(
            "id,status,variants,valid_poses,reason\n"
            "A,geometry_rejected,2,0,f0v0: explicit inference error\n"
        )
        with self.assertRaises(ValueError):
            benchmark.read_sites(self.out)

        (self.out / "fragment_status.csv").write_text(
            "id,status,variants,valid_poses,reason\nA,geometry_rejected,2,0\n"
        )
        with self.assertRaises(ValueError):
            benchmark.read_sites(self.out)
        (self.out / "fragment_status.csv").unlink()
        with self.assertRaises(ValueError):
            benchmark.read_sites(self.out)

    def test_evaluation_rejects_old_nonfinite_only_coordinates(self):
        self.out.mkdir(parents=True)
        run = {
            "state": "no_valid_poses",
            "total": 1,
            "completed": 1,
            "counts": {"geometry_rejected": 1},
            "accepted_poses": 0,
            "variant_counts": {"geometry_rejected": 1},
        }
        (self.out / cli.MANIFEST).write_text(json.dumps(run))
        (self.out / "fragment_status.csv").write_text(
            "id,status,variants,valid_poses,reason\nA,geometry_rejected,1,0,f0v0: nonfinite=8\n"
        )
        with self.assertRaises(ValueError):
            benchmark.read_sites(self.out)

    def test_partial_inference_with_a_pose_but_no_site_is_not_an_ordinary_miss(self):
        class Partial:
            def dock(self, ligands, receptor, scratch):
                if "f0v0" in ligands:
                    raise ValueError("inference error")
                return {k: [Chem.RemoveAllHs(v)] for k, v in ligands.items()}

        self.library.write_text("ID,SMILES\nmixed,C[C@H](O)F |&1:1|\n")
        self.assertEqual(self.benchmark(Partial(), "--split", "dev"), 0)
        run = json.loads((self.out / cli.MANIFEST).read_text())
        self.assertEqual(run["accepted_poses"], 1)
        self.assertEqual(run["sites"], 0)
        with self.assertRaises(ValueError):
            benchmark.read_sites(self.out)
