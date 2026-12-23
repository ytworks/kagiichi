"""公開する統合 CSV の読み取りと、再生成時の入力照合を確認する。"""

import csv
import hashlib
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]


class EnamineDataTest(unittest.TestCase):
    def test_all_compounds(self):
        count = enhanced = previous = 0
        with (ROOT / "data/enamine/desalted.csv").open(encoding="utf-8", newline="") as source:
            rows = csv.reader(source, strict=True)
            self.assertEqual(next(rows), ["z_id", "smiles"])
            for z_id, smiles in rows:
                self.assertRegex(z_id, r"^Z[0-9]+$")
                number = int(z_id[1:])
                self.assertGreater(number, previous, z_id)
                previous = number
                mol = Chem.MolFromSmiles(smiles)
                self.assertIsNotNone(mol, z_id)
                self.assertEqual(len(Chem.GetMolFrags(mol)), 1, z_id)
                self.assertFalse(mol.HasProp("_Name"), z_id)
                enhanced += bool(mol.GetStereoGroups())
                count += 1
        self.assertEqual(count, 31_577)
        self.assertEqual(enhanced, 669)

    def test_protect_default_output_from_incomplete_or_changed_sources(self):
        # 既定の出力パスを使うテストは、スクリプトごと一時ディレクトリに隔離する。
        with TemporaryDirectory() as tmp:
            script = Path(tmp) / "scripts/desalt_enamine.py"
            script.parent.mkdir()
            shutil.copyfile(ROOT / "scripts/desalt_enamine.py", script)
            target = Path(tmp) / "data/enamine/desalted.csv"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"original")
            mol = Chem.MolFromSmiles("CCN")
            mol.SetProp("Catalog ID", "Z1")
            mol.SetProp("MW (desalted)", "45.085")
            sdf = Chem.SDWriter.GetText(mol).encode()
            with ZipFile(Path(tmp) / "example.zip", "w") as archive:
                archive.writestr("example.sdf", sdf)

            digest = hashlib.sha256(sdf).hexdigest()
            for manifest in [
                f"{digest}  example.sdf\n{digest}  missing.sdf\n",
                f"{'0' * 64}  example.sdf\n",
            ]:
                target.with_name("sources.sha256").write_text(manifest, encoding="utf-8")
                result = subprocess.run(
                    [sys.executable, script, tmp], capture_output=True, text=True, check=False
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(target.read_bytes(), b"original")
