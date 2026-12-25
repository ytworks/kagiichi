"""Read whole CXSMILES fields and generate explicitly requested stereoisomers."""

import csv
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdEnumerateStereoisomers
from rdkit.Chem.Scaffolds import MurckoScaffold

_PACKAGED = Path(__file__).with_name("desalted.csv")
DEFAULT_LIBRARY = (
    _PACKAGED if _PACKAGED.exists() else Path(__file__).parents[2] / "data/enamine/desalted.csv"
)


@dataclass(frozen=True)
class Fragment:
    uid: str
    smiles: str


def read_library(path: Path) -> list[Fragment]:
    """IDs stay as data, never file names. Reject ambiguous identity before starting inference."""
    compounds = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle, strict=True)
        headers = rows.fieldnames or []
        for id_col, smiles_col in (("z_id", "smiles"), ("ID", "SMILES")):
            if headers.count(id_col) == headers.count(smiles_col) == 1:
                break
        else:
            raise ValueError("Expected z_id,smiles or ID,SMILES")
        for row in rows:
            uid = (row[id_col] or "").strip()
            if not uid or uid in seen or None in row or not uid.isprintable():
                raise ValueError(f"{path}:{rows.line_num}: invalid row or duplicate ID {uid!r}")
            seen.add(uid)
            compounds.append(Fragment(uid, (row[smiles_col] or "").strip()))
    if not compounds:
        raise ValueError("Empty library")
    return compounds


def parse_fragment(smiles: str) -> Chem.Mol:
    options = Chem.SmilesParserParams()
    options.parseName = False
    mol = Chem.MolFromSmiles(smiles, options)
    if mol is None or not mol.GetNumHeavyAtoms() or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Expected one valid, desalted fragment")
    return mol


def scaffold_for_parent(parent: str) -> str:
    # Reparse the canonical parent so spelling a hydrogen explicitly on a
    # side-chain atom cannot change its valence after Murcko pruning.
    return MurckoScaffold.MurckoScaffoldSmiles(smiles=parent) or parent


def identity(mol: Chem.Mol) -> tuple[str, str]:
    """Ignore map labels and redundant ABS groups while retaining stereochemistry."""
    mol = Chem.RWMol(mol)
    mapped = [atom for atom in mol.GetAtoms() if atom.HasProp("molAtomMapNumber")]
    if mapped:
        for atom in mapped:
            atom.SetAtomMapNum(0)
        # Two substituents distinguished only by map labels are now identical.
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    absolute = Chem.StereoGroupType.STEREO_ABSOLUTE
    mol.SetStereoGroups([g for g in mol.GetStereoGroups() if g.GetGroupType() != absolute])
    parent = Chem.MolToCXSmiles(
        mol, Chem.SmilesWriteParams(), Chem.CXSmilesFields.CX_ENHANCEDSTEREO
    )
    return parent, scaffold_for_parent(parent)


def variants(mol: Chem.Mol) -> list[Chem.Mol]:
    if not mol.GetStereoGroups():
        return [mol]
    # A zero result from RDKit's ring heuristic is not proof that embedding fails.
    options = rdEnumerateStereoisomers.StereoEnumerationOptions(
        onlyStereoGroups=True, useRingSystemFilter=False, maxIsomers=0
    )
    groups = rdEnumerateStereoisomers.StereoisomerEnumerator(mol, options, False)
    result = []
    while (variant := groups.next()) is not None:
        result.append(variant)
    if not result:
        raise ValueError("No stereo variants")
    return result


def embed(mol: Chem.Mol, seed: int) -> Chem.Mol:
    """Keep chirality constraints on retry and return an independent, hydrogenated molecule."""
    ligand = Chem.AddHs(mol)
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = seed % (2**31 - 1)
    params.enforceChirality = True
    for random_coords in (False, True):
        params.useRandomCoords = random_coords
        if rdDistGeom.EmbedMolecule(ligand, params) >= 0:
            return ligand
    raise ValueError("ETKDGv3 failed with both initializations")
