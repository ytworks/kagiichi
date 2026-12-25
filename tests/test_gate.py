"""Exercise the public benchmark gate on real prediction and replay artifacts."""

import csv
import io
import json
import shutil
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rdkit import Chem

from kagiichi import cli
from scripts import benchmark_gpcr as benchmark


class TwoSites:
    def dock(self, ligands, receptor, scratch):
        result = {}
        for key, ligand in ligands.items():
            result[key] = []
            for center in ([0, 0, 0], [25, 0, 0]):
                mol = Chem.RemoveAllHs(ligand)
                xyz = mol.GetConformer().GetPositions()
                mol.GetConformer().SetPositions(xyz - xyz.mean(axis=0) + center)
                result[key].append(mol)
        return result


class GateTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.library = self.root / "fragments.csv"
        self.library.write_text(
            "ID,SMILES\n"
            + "".join(f"{a}{b},N{'C' * a}O{'C' * b}\n" for a in range(1, 6) for b in range(1, 6))
        )
        self.enterContext(patch.object(benchmark, "DEFAULT_LIBRARY", self.library))
        self.enterContext(patch.object(benchmark, "FULL_COUNT", 25))
        pdb = self.root / "input.pdb"
        pdb.write_text(
            "ATOM      1  CA  ALA A  10       9.000 -20.000   3.000  1.00 25.00           C\nEND\n"
        )
        self.cases = [c for c in benchmark.CASES if c.split == "test"]
        self.original = self.root / "runs"
        entry = self.original / self.cases[0].pdb
        with (
            patch.object(cli, "MatchaBackend", return_value=TwoSites()),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(
                cli.main(
                    [
                        "predict",
                        "--receptor",
                        str(pdb),
                        "--library",
                        str(self.library),
                        "--batch-size",
                        "16",
                        "--out",
                        str(entry),
                    ]
                ),
                0,
            )
        run = json.loads((entry / cli.MANIFEST).read_text())
        self.assertEqual(run["sites"], 2)
        for case in self.cases:
            if case != self.cases[0]:
                shutil.copytree(entry, self.original / case.pdb)
            ref = self.root / "references" / case.pdb
            ref.mkdir(parents=True)
            (ref / "source.json").write_text(
                json.dumps({"receptor_sha256": run["receptor_sha256"]})
            )
            for i, (name, _) in enumerate(case.ligands):
                ligand = Chem.MolFromSmiles("CO")
                conf = Chem.Conformer(2)
                conf.SetAtomPosition(0, (25.0 * i, 0, 0))
                conf.SetAtomPosition(1, (25.0 * i + 1.4, 0, 0))
                ligand.AddConformer(conf)
                Chem.MolToMolFile(ligand, str(ref / f"{name}.mol"))
        self.last = self.original / self.cases[-1].pdb

    def gate(self, predictions, *extra, valid=False, expected_error=None):
        argv = [
            "benchmark_gpcr.py",
            "evaluate",
            "--root",
            str(self.root),
            "--split",
            "test",
            "--predictions",
            str(predictions),
            "--gate",
            *extra,
        ]
        with (
            patch.object(sys, "argv", argv),
            redirect_stderr(io.StringIO()) as err,
            redirect_stdout(io.StringIO()),
        ):
            if valid:
                self.assertEqual(benchmark.main(), 0, err.getvalue())
            else:
                with patch.object(Chem, "MolFromMolFile", wraps=Chem.MolFromMolFile) as read:
                    self.assertEqual(benchmark.main(), 1)
                    read.assert_not_called()
                self.assertIn(expected_error or self.last.name, err.getvalue())

    def test_rejects_synchronized_box_edits_before_reading_any_ligands(self):
        self.gate(self.original, valid=True)
        for file in [self.last / "sites.csv", self.last / "sites/01/box.csv"]:
            with file.open() as stream:
                rows = list(csv.reader(stream))
            rows[1][rows[0].index("X")] = "100"
            with file.open("w") as stream:
                csv.writer(stream).writerows(rows)
        self.gate(self.original)

    def test_diagnostic_scoring_checks_report_hashes_and_legacy_site_counts(self):
        sites = self.last / "sites.csv"
        rows = sites.read_bytes().splitlines(keepends=True)
        manifest = self.last / cli.MANIFEST
        run = json.loads(manifest.read_text())
        self.assertEqual(len(benchmark.read_sites(self.last)), 2)
        sites.write_bytes(b"".join(rows) + b"\n")
        with self.subTest(change="hash"), self.assertRaisesRegex(ValueError, "Reports changed"):
            benchmark.score(self.root, self.original, self.cases[-1])
        for legacy in (False, True):
            if legacy:
                # The first reports predate hashes but still recorded the number of sites.
                del run["reports"]
                manifest.write_text(json.dumps(run))
                self.assertEqual(len(benchmark.read_sites(self.last)), 2)
            for remaining in (0, 1):
                sites.write_bytes(b"".join(rows[: remaining + 1]))
                with (
                    self.subTest(legacy=legacy, remaining=remaining),
                    self.assertRaisesRegex(ValueError, "Site count"),
                ):
                    benchmark.score(self.root, self.original, self.cases[-1])
            sites.write_bytes(b"".join(rows))
        del run["sites"]
        manifest.write_text(json.dumps(run))
        with self.assertRaisesRegex(ValueError, "Site count"):
            benchmark.read_sites(self.last)

    def test_rejects_mixed_inference_and_batch_sizes_before_reading_any_ligands(self):
        path = self.last / cli.MANIFEST
        run = json.loads(path.read_text())
        settings = {**run["settings"], "inference": "matcha", "gpu_batch_tokens": 15000}
        # Missing optional fields in older manifests denote the original inference settings.
        path.write_text(json.dumps({**run, "settings": settings}))
        self.gate(self.original, valid=True)
        for key in ("inference", "gpu_batch_tokens"):
            with self.subTest(missing=key):
                partial = {**run["settings"], key: settings[key]}
                path.write_text(json.dumps({**run, "settings": partial}))
                self.gate(self.original, expected_error="incomplete inference")
        for key, value in (
            ("inference", "batched"),
            ("gpu_batch_tokens", 30000),
            ("batch_size", 8),
        ):
            with self.subTest(key=key):
                path.write_text(json.dumps({**run, "settings": {**settings, key: value}}))
                self.gate(self.original)

    def test_batched_gate_checks_values_even_when_all_receptors_agree(self):
        paths = [self.original / case.pdb / cli.MANIFEST for case in self.cases]
        run = json.loads(paths[0].read_text())
        settings = {**run["settings"], "inference": "batched", "gpu_batch_tokens": 30000}
        for path in paths:
            path.write_text(json.dumps({**run, "settings": settings}))
        self.gate(self.original, valid=True)
        for key, value in (
            ("inference", "unknown"),
            ("gpu_batch_tokens", 0),
            ("gpu_batch_tokens", True),
            ("batch_size", -1),
        ):
            with self.subTest(key=key, value=value):
                for path in paths:
                    path.write_text(json.dumps({**run, "settings": {**settings, key: value}}))
                self.gate(self.original, expected_error=self.cases[0].pdb)

    def test_gate_requires_matching_search_and_recomputed_regions(self):
        from kagiichi.search import plan

        paths = [self.original / case.pdb / cli.MANIFEST for case in self.cases]
        run = json.loads(paths[0].read_text())
        options = dict(
            inference="batched",
            gpu_batch_tokens=15000,
            search="regional",
            regions=plan(self.last / "receptor.pdb"),
        )
        settings = {**run["settings"], **options}
        for path in paths:
            path.write_text(json.dumps({**run, "settings": settings}))
        self.gate(self.original, valid=True)
        for changes in (
            {"search": "seeded"},
            {"trace_stages": True},
            {"regions": [[5, 1, 0]]},
        ):
            paths[-1].write_text(json.dumps({**run, "settings": {**settings, **changes}}))
            with self.subTest(changes=changes):
                self.gate(self.original)

    def test_rejects_missing_or_changed_artifacts(self):
        for name in (
            "checkpoints/000001.json.gz",
            "sites/01/pharmacophores.csv",
            "sites.csv",
            "fragment_status.csv",
            "receptor.pdb",
        ):
            file = self.last / name
            raw = file.read_bytes()
            for change in ["edited", "missing"]:
                with self.subTest(file=name, change=change):
                    if change == "edited":
                        file.write_bytes(raw + b"\n")
                    else:
                        file.unlink()
                    try:
                        self.gate(self.original)
                    finally:
                        file.write_bytes(raw)
        manifest = self.last / cli.MANIFEST
        run = json.loads(manifest.read_text())
        for key, value in (
            ("reports", {}),
            ("sites", 1),
            ("batches", []),
            ("variant_counts", {"inference_failed": 25}),
        ):
            with self.subTest(key=key):
                manifest.write_text(json.dumps({**run, key: value}))
                self.gate(self.original)

    def test_replay_must_match_the_source_run_and_its_checkpoints(self):
        replay = self.root / "replay"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(
                cli.main(
                    ["analyze", "--run", str(self.last), "--out", str(replay / self.last.name)]
                ),
                0,
            )
        for case in self.cases[:-1]:
            shutil.copytree(replay / self.last.name, replay / case.pdb)
        self.gate(replay, expected_error="--source-predictions")
        self.gate(replay, "--source-predictions", str(self.original), valid=True)
        source_manifest = self.last / cli.MANIFEST
        raw = source_manifest.read_bytes()
        source_manifest.write_bytes(raw + b"\n")
        self.gate(replay, "--source-predictions", str(self.original))
        source_manifest.write_bytes(raw)
        (self.last / "checkpoints/000000.json.gz").unlink()
        self.gate(replay, "--source-predictions", str(self.original))
