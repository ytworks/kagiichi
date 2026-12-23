"""合成した SDF を ZIP に格納して、変換コマンドと出力 CSV を検証する。"""

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from rdkit import Chem

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "desalt_enamine.py"


def record(z_id: str, smiles: str, desalted_mw: float) -> str:
    mol = Chem.MolFromSmiles(smiles)
    mol.SetProp("Catalog ID", z_id)
    mol.SetProp("MW (desalted)", str(desalted_mw))
    return Chem.SDWriter.GetText(mol)


class DesaltEnamineTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.output = self.directory / "result.csv"

    def library(self, name, *records):
        with ZipFile(self.directory / f"{name}.zip", "w") as archive:
            archive.writestr(f"{name}.sdf", "".join(records))

    def convert(self):
        return subprocess.run(
            [sys.executable, SCRIPT, self.directory, "--output", self.output],
            capture_output=True,
            text=True,
            check=False,
        )

    def read_rows(self):
        result = self.convert()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(b"\r", self.output.read_bytes())
        with self.output.open(encoding="utf-8", newline="") as source:
            reader = csv.reader(source)
            self.assertEqual(next(reader), ["z_id", "smiles"])
            return list(reader)

    def test_desalt_and_merge_by_catalog_id(self):
        self.library(
            "first",
            record("Z10", "CCN.Cl", 45.085),
            record("Z2", "CCC(=O)[O-].[Na+]", 74.079),
            record("Z3", "O=S(=O)([O-])C(F)(F)F.C[n+]1ccc(Cl)cc1", 128.582),
            record("Z4", "Nc1ncc[nH]1.Nc1ncc[nH]1.O=S(=O)(O)O", 83.094),
        )
        self.library(
            "second",
            record("Z10", "CCN", 45.085),
            record("Z11", "CCN.O=C(O)C(F)(F)F", 45.085),
        )
        self.assertEqual(
            self.read_rows(),
            [
                ["Z2", "CCC(=O)O"],
                ["Z3", "C[n+]1ccc(Cl)cc1"],
                ["Z4", "Nc1ncc[nH]1"],
                ["Z10", "CCN"],
                ["Z11", "CCN"],
            ],
        )

    def test_keep_absolute_and_group_stereochemistry(self):
        self.library(
            "stereo",
            record("Z1", "C[C@H](F)C(=O)O", 92.069),
            record("Z2", "C[C@@H](F)C(=O)O", 92.069),
            record("Z3", "C[C@H](N)[C@H](F)Cl.Cl |&1:1,3|", 111.547),
            record("Z4", "C[C@H](N)[C@H](F)Cl |o1:1,3|", 111.547),
        )
        self.library("inverted", record("Z3", "C[C@@H](N)[C@@H](F)Cl |&1:1,3|", 111.547))
        self.assertEqual(
            self.read_rows(),
            [
                ["Z1", "C[C@H](F)C(=O)O"],
                ["Z2", "C[C@@H](F)C(=O)O"],
                ["Z3", "C[C@H](N)[C@H](F)Cl |&1:1,3|"],
                ["Z4", "C[C@H](N)[C@H](F)Cl |o1:1,3|"],
            ],
        )

    def test_invalid_input_preserves_existing_output(self):
        self.library("a", record("Z1", "CCN", 45.085))
        self.output.write_bytes(b"original\n")
        for issue, bad_record in {
            "conflicting ID": record("Z1", "CCO", 46.069),
            "unknown mixture": record("Z2", "CCN.CO", 45.085),
            "invalid ID": record("Z2a", "CCN", 45.085),
            "incorrect MW": record("Z2", "CCN", 46.085),
            "nonfinite MW": record("Z2", "CCN", float("nan")),
            "broken SDF": "invalid\n\n\ninvalid\n$$$$\n",
        }.items():
            with self.subTest(issue=issue):
                self.library("b", bad_record)
                result = self.convert()
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue(result.stderr)
                self.assertEqual(self.output.read_bytes(), b"original\n")
