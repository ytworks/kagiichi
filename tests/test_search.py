"""Check proposal generation and coordinate transforms without Torch or reference ligands."""

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from kagiichi.cli import main
from kagiichi.search import place_sample, plan, validate_plan

PDB = """ATOM      1  CA  ALA A  10       9.000 -20.000   3.000  1.00 25.00           C
ATOM      2  CA  ALA B  10      50.000   0.000   0.000  1.00 25.00           C
HETATM    3  C1  LIG A  11     999.000 999.000 999.000  1.00 25.00           C
END
"""


class SearchTests(unittest.TestCase):
    def test_preview_only_uses_selected_protein_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pdb = root / "test.pdb"
            pdb.write_text(PDB)
            out = root / "regions.csv"
            cmd = ["regions", "--chain", "A", "--receptor", str(pdb), "--out", str(out)]
            self.assertEqual(main(cmd), 0)
            with out.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(1 <= len(rows) <= 6)
            for i, row in enumerate(rows):
                self.assertEqual(int(row["region"]), i + 1)
                self.assertEqual(int(row["pose0"]), i + 2)
                self.assertEqual(float(row["radius"]), 4)
                self.assertLessEqual(
                    np.linalg.norm(np.array([float(row[k]) for k in "XYZ"]) - [9, -20, 3]), 6
                )
            out.write_text("keep")
            self.assertEqual(main(cmd), 1)
            self.assertEqual(out.read_text(), "keep")

    def test_validate_recomputes_centers_and_rejects_mixed_modes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clean.pdb"
            path.write_text(PDB.splitlines()[0] + "\nEND\n")
            settings = {"inference": "batched", "search": "seeded", "regions": plan(path)}
            validate_plan({}, path)
            validate_plan(settings, path)
            validate_plan({**settings, "search": "regional", "trace_stages": True}, path)
            for changes in (
                {"regions": [[0, 0, 0]]},
                {"search": "global"},
                {"inference": "matcha"},
                {"search": "unknown"},
                {"trace_stages": 1},
            ):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    validate_plan({**settings, **changes}, path)

    def sample(self):
        return SimpleNamespace(
            protein=SimpleNamespace(full_protein_center=np.array([[10, 20, 30]], np.float32)),
            original_augm_rot=np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], np.float32),
            ligand=SimpleNamespace(
                pos=np.array([[7, 2, 1], [5, 2, 1]], np.float32),
                init_tr=np.array([[0, 20, 0]], np.float32),
            ),
        )

    def test_transform_with_rotation_translation_and_no_reset_in_later_stages(self):
        item = self.sample()
        regions = np.array([[15, 27, 31]], np.float32)
        anchor = place_sample(item, 1, 2, regions)
        np.testing.assert_allclose(anchor, [7, -5, 1])
        ligand = item.ligand
        np.testing.assert_allclose(ligand.init_tr, [[7, -3, 1]])
        np.testing.assert_allclose(ligand.pos.mean(axis=0), ligand.init_tr[0])
        np.testing.assert_allclose(ligand.pos[0] - ligand.pos[1], [2, 0, 0])
        ligand.pos += 1
        ligand.init_tr += 1
        for stage in (2, 3):
            item.original_augm_rot = np.eye(3, dtype=np.float32)
            np.testing.assert_allclose(place_sample(item, stage, 2, regions), [5, 7, 1])
            np.testing.assert_allclose(ligand.init_tr, [[8, -2, 2]])
            np.testing.assert_allclose(ligand.pos.mean(axis=0), ligand.init_tr[0])

    def test_spare_slots_keep_unmodified_matcha_initialization(self):
        for index in (0, 1, 3, 4, 5, 6, 7):
            item = self.sample()
            self.assertIsNone(place_sample(item, 1, index, np.zeros((1, 3))))
            np.testing.assert_array_equal(item.ligand.init_tr, self.sample().ligand.init_tr)
            np.testing.assert_array_equal(item.ligand.pos, self.sample().ligand.pos)
