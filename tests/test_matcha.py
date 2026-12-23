"""Test the public docking and model provisioning paths without a GPU or network."""

import csv
import hashlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from rdkit import Chem

from kagiichi.cli import main
from kagiichi.library import embed
from kagiichi.matcha import MatchaBackend
from kagiichi.matcha_models import verify_models
from scripts import fetch_models
from scripts.benchmark_gpcr import read_sites


class FakeRuntime:
    @staticmethod
    def protein(path):
        return SimpleNamespace(full_protein_center=np.loadtxt(path).reshape(1, 3))

    @staticmethod
    def prepare(mol, center):
        return SimpleNamespace(orig_mol=Chem.RemoveAllHs(mol))

    @staticmethod
    def predict(stage, ligands, protein, previous, seed):
        # Translation by stage number exposes mixing earlier poses into results.
        result = {}
        for key, ligand in ligands.items():
            samples = []
            for idx in range(8):
                xyz = (
                    ligand.orig_mol.GetConformer().GetPositions()
                    if previous is None
                    else previous[key][idx]["transformed_orig"]
                )
                xyz = xyz + np.array([stage, 0, idx])
                if key == "filtered" and idx == 5:
                    xyz[0, 0] = np.nan
                samples.append(
                    {"transformed_orig": xyz, "full_protein_center": protein.full_protein_center}
                )
            result[key] = samples
        return result

    @staticmethod
    def geometry(key, protein, ligand, positions):
        # Each of the first four poses fails exactly one different check.
        flags = {}
        names = ("not_too_far_away", "no_internal_clash", "no_clashes", "no_volume_clash")
        for index, name in enumerate(names):
            flags[name] = [
                key != "rejected" and (key != "filtered" or i != index)
                for i in range(len(positions))
            ]
        return flags


class MatchaTests(unittest.TestCase):
    def test_no_evaluable_pose_is_an_inference_failure_not_a_miss(self):
        class InvalidRuntime(FakeRuntime):
            @staticmethod
            def protein(path):
                return SimpleNamespace(full_protein_center=np.zeros((1, 3)))

            @staticmethod
            def predict(stage, ligands, protein, previous, seed):
                result = FakeRuntime.predict(stage, ligands, protein, previous, seed)
                if stage == 3:
                    for sample in result.get("f0v0", []):
                        sample["transformed_orig"][:] = np.nan
                return result

            @staticmethod
            def geometry(key, protein, ligand, positions):
                if key == "f0v0":
                    raise AssertionError("Invalid coordinates reached geometry")
                checks = FakeRuntime.geometry(key, protein, ligand, positions)
                checks["no_clashes"] = [np.nan] * len(positions)
                return checks

        with (
            TemporaryDirectory() as directory,
            patch("kagiichi.matcha.verify_models"),
            patch("kagiichi.matcha._runtime", return_value=InvalidRuntime()),
        ):
            root = Path(directory)
            receptor = root / "protein.pdb"
            receptor.write_text(
                "ATOM      1  CA  ALA A  10       9.000 -20.000   3.000  1.00 25.00           C\nEND\n"
            )
            library = root / "library.csv"
            library.write_text("ID,SMILES\nA,CCCO\nB,CCCN\n")
            out = root / "report"
            code = main(
                [
                    "predict",
                    "--allow-geometry-miss",
                    "--receptor",
                    str(receptor),
                    "--out",
                    str(out),
                    "--library",
                    str(library),
                ]
            )
            self.assertEqual(code, 1)
            with (out / "fragment_status.csv").open() as file:
                first, second = csv.DictReader(file)
            self.assertEqual(first["status"], "inference_failed")
            self.assertIn("nonfinite=8", first["reason"])
            self.assertEqual(second["status"], "inference_failed")
            self.assertIn("geometry", second["reason"])
            with self.assertRaises(ValueError):
                read_sites(out)

    def test_only_explicit_geometry_passes_are_kept_and_failures_are_explained(self):
        class NoPass(FakeRuntime):
            @staticmethod
            def protein(path):
                return SimpleNamespace(full_protein_center=np.zeros((1, 3)))

            @staticmethod
            def geometry(key, protein, ligand, positions):
                checks = FakeRuntime.geometry(key, protein, ligand, positions)
                checks["no_clashes"] = [False] * 4 + [True] * 4
                checks["no_internal_clash"] = [True] * 4 + [np.nan] * 4
                return checks

        with (
            TemporaryDirectory() as directory,
            patch("kagiichi.matcha.verify_models"),
            patch("kagiichi.matcha._runtime", return_value=NoPass()),
        ):
            root = Path(directory)
            receptor = root / "protein.pdb"
            receptor.write_text(
                "ATOM      1  CA  ALA A  10       9.000 -20.000   3.000  1.00 25.00           C\nEND\n"
            )
            library = root / "library.csv"
            library.write_text("ID,SMILES\nA,CCCO\n")
            out = root / "report"
            code = main(
                [
                    "predict",
                    "--receptor",
                    str(receptor),
                    "--out",
                    str(out),
                    "--library",
                    str(library),
                ]
            )
            self.assertEqual(code, 1)
            status = (out / "fragment_status.csv").read_text()
            self.assertIn("geometry_rejected", status)
            self.assertIn("no_clashes=4", status)
            self.assertIn("no_internal_clash=4", status)

    def test_final_poses_only_in_receptor_frame(self):
        with (
            TemporaryDirectory() as workdir,
            patch("kagiichi.matcha.verify_models"),
            patch("kagiichi.matcha._runtime", return_value=FakeRuntime()),
        ):
            root = Path(workdir)
            receptor = root / "protein.pdb"
            receptor.write_text("20 30 -10")
            backend = MatchaBackend(root, "cuda:0", 777)
            ligand = embed(Chem.MolFromSmiles("C[C@H](O)F"), 1234)
            original = ligand.GetConformer().GetPositions()
            ligands = dict.fromkeys(("filtered", "rejected", "all"), ligand)
            results = backend.dock(ligands, receptor, root)
            self.assertEqual(len(results["all"]), 8)
            self.assertEqual(results["rejected"], [])
            self.assertEqual(len(results["filtered"]), 3)
            for pose, idx in zip(results["filtered"], [4, 6, 7], strict=True):
                self.assertEqual(Chem.MolToSmiles(pose), "C[C@H](O)F")
                np.testing.assert_allclose(
                    pose.GetConformer().GetPositions(),
                    original[:4] + np.array([26, 30, -10 + 3 * idx]),
                )
            # Overwriting the same PDB path must not reuse stale receptor features.
            receptor.write_text("0 0 0")
            moved = backend.dock({"all": ligand}, receptor, root)["all"][0]
            np.testing.assert_allclose(
                moved.GetConformer().GetPositions(), original[:4] + np.array([6, 0, 0])
            )
            np.testing.assert_array_equal(ligand.GetConformer().GetPositions(), original)

    def test_rejects_cpu_and_missing_weights_before_inference(self):
        with TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, "one GPU"):
                MatchaBackend(Path(root), "cpu")
            with self.assertRaisesRegex(RuntimeError, "fetch_models.py"):
                MatchaBackend(Path(root), "cuda")

    def test_download_is_atomic_and_validated_offline(self):
        content = b"expected model"
        checksum = hashlib.sha256(content).hexdigest()
        name = "esm2/model.safetensors"
        with (
            TemporaryDirectory() as workdir,
            patch.dict(fetch_models.CHECKSUMS, {name: checksum}, clear=True),
            patch.object(
                fetch_models, "urlopen", side_effect=[io.BytesIO(b"bad"), io.BytesIO(content)]
            ),
        ):
            root = Path(workdir)
            dest = root / name
            dest.parent.mkdir()
            dest.write_bytes(b"old")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                fetch_models.fetch(root)
            self.assertEqual(dest.read_bytes(), b"old")
            with self.assertRaisesRegex(RuntimeError, "corrupt"):
                verify_models(root)
            fetch_models.fetch(root)
            self.assertEqual(dest.read_bytes(), content)
            fetch_models.fetch(root)  # no further HTTP requests available
            verify_models(root)

    def test_incomplete_stage(self):
        with (
            TemporaryDirectory() as tmp,
            patch("kagiichi.matcha.verify_models"),
            patch("kagiichi.matcha._runtime", return_value=FakeRuntime()),
            patch.object(FakeRuntime, "predict", return_value={}),
        ):
            root = Path(tmp)
            receptor = root / "receptor.pdb"
            receptor.write_text("0 0 0")
            backend = MatchaBackend(root)
            with self.assertRaisesRegex(ValueError, "stage 1"):
                backend.dock({"missing": embed(Chem.MolFromSmiles("CCO"), 777)}, receptor, root)
