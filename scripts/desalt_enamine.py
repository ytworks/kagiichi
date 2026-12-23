# /// script
# requires-python = "==3.12.*"
# dependencies = ["rdkit==2026.9.3"]
# ///
"""Enamine の各 ZIP 内の SDF を脱塩し、Z 番号ごとに 1 行の CSV にまとめる。"""

import argparse
import csv
import hashlib
import io
import math
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

DATA = Path(__file__).resolve().parents[1] / "data" / "enamine"
DEFAULT_OUTPUT = DATA / "desalted.csv"

# 複数成分のときだけ、独立した成分全体の canonical SMILES と照合する。
# トリフラートと主成分の重原子数が同じ場合もあり、サイズでは判別できない。
COUNTERIONS_AND_SOLVENTS = {
    "Cl",
    "Br",
    "I",
    "[Br-]",
    "[I-]",
    "[Li+]",
    "[Na+]",
    "[K+]",
    "O=S(=O)([O-])C(F)(F)F",  # トリフラート
    "O=C(O)C(F)(F)F",  # トリフルオロ酢酸
    "CC(=O)O",  # 酢酸
    "O=C(O)C(=O)O",  # シュウ酸
    "O=S(=O)(O)O",  # 硫酸
    "O",
}
UNCHARGER = rdMolStandardize.Uncharger()


def canonical_smiles(mol: Chem.Mol) -> str:
    if mol.GetStereoGroups():
        # AND / OR の指定を残し、座標や SDF のプロパティは含めない。
        return Chem.MolToCXSmiles(
            mol, Chem.SmilesWriteParams(), Chem.CXSmilesFields.CX_ENHANCEDSTEREO
        )
    return Chem.MolToSmiles(mol)


def desalt(mol: Chem.Mol) -> Chem.Mol:
    if len(Chem.GetMolFrags(mol)) == 1:
        return mol

    # 硫酸塩など、同じ主成分が複数個ある場合は 1 分子だけ残す。
    parents = {}
    for fragment in Chem.GetMolFrags(mol, asMols=True):
        smiles = canonical_smiles(fragment)
        if smiles not in COUNTERIONS_AND_SOLVENTS:
            parents[smiles] = fragment
    if len(parents) != 1:
        raise ValueError(f"主成分を特定できません ({len(parents)} 種類)")
    return UNCHARGER.uncharge(next(iter(parents.values())))


def read_sdf(archive: Path) -> tuple[str, bytes]:
    with ZipFile(archive) as source:
        members = [info for info in source.infolist() if info.filename.lower().endswith(".sdf")]
        if len(members) != 1:
            raise ValueError(f"{archive.name}: SDF が 1 個必要です")
        return members[0].filename, source.read(members[0])


def add_records(name: str, sdf: bytes, compounds: dict[str, str]) -> int:
    count = 0
    for count, mol in enumerate(Chem.ForwardSDMolSupplier(io.BytesIO(sdf)), 1):
        location = f"{name} #{count}"
        if mol is None or not mol.GetNumAtoms():
            raise ValueError(f"{location}: 分子を読み込めません")
        z_id = mol.GetProp("Catalog ID").strip() if mol.HasProp("Catalog ID") else ""
        if not re.fullmatch(r"Z[0-9]+", z_id):
            raise ValueError(f"{location}: 不正な Catalog ID {z_id!r}")
        try:
            parent = desalt(mol)
            expected = float(mol.GetProp("MW (desalted)"))
            actual = Descriptors.MolWt(parent)
            if not math.isclose(actual, expected, abs_tol=0.05, rel_tol=0):
                raise ValueError(f"MW (desalted) の不一致 (SDF {expected}, 計算値 {actual:.4f})")
            smiles = canonical_smiles(parent)
            if compounds.setdefault(z_id, smiles) != smiles:
                raise ValueError("同一の Z 番号に異なる構造があります")
        except (KeyError, ValueError, RuntimeError) as error:
            raise ValueError(f"{location} {z_id}: {error}") from error

    if not count or count != sdf.count(b"$$$$") or not sdf.rstrip().endswith(b"$$$$"):
        raise ValueError(f"{name}: SDF が空か、レコードが不完全です")
    return count


def generate(folder: Path, output: Path) -> None:
    archives = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".zip")
    if not archives:
        raise ValueError(f"{folder}: ZIP がありません")

    # 公開用 CSV は、SDF の欠落・差し替え・二重読み込みから保護する。
    expected = None
    if output.resolve() == DEFAULT_OUTPUT:
        expected = set((DATA / "sources.sha256").read_text(encoding="utf-8").splitlines())

    compounds: dict[str, str] = {}
    total = 0
    for archive in archives:
        name, sdf = read_sdf(archive)
        if expected is not None:
            entry = f"{hashlib.sha256(sdf).hexdigest()}  {name}"
            if entry not in expected:
                raise ValueError(f"{archive.name}: {name} が sources.sha256 と不一致または重複")
            expected.remove(entry)
        total += add_records(name, sdf, compounds)
    if expected:
        raise ValueError(
            "不足している SDF: " + ", ".join(e.split("  ", 1)[1] for e in sorted(expected))
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        with staged.open("w", encoding="utf-8", newline="") as dest:
            writer = csv.writer(dest, lineterminator="\n")
            writer.writerow(["z_id", "smiles"])
            for z_id in sorted(compounds, key=lambda key: (int(key[1:]), key)):
                writer.writerow([z_id, compounds[z_id]])
        staged.replace(output)
    print(f"{len(archives)} ZIP, {total} 件 → {len(compounds)} Z 番号: {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_dir", type=Path, help="入力 ZIP を置いたディレクトリ")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="出力 CSV のパス")
    args = parser.parse_args()
    try:
        generate(args.zip_dir, args.output)
    except (ValueError, OSError, BadZipFile, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
