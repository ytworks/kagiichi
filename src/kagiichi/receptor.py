"""Keep receptor coordinates in the input frame, excluding non-protein records."""

import math
from pathlib import Path

import gemmi

AMINO_ACIDS = frozenset(
    [
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
    ]
)


def _conformer(residue: gemmi.Residue) -> gemmi.Residue:
    """Prefer one coherent alternate location, keeping atoms shared between conformers."""
    result = residue.clone()
    result.remove_hydrogens()
    occupancy: dict[str, list[float]] = {}
    for atom in result:
        if atom.has_altloc():
            occupancy.setdefault(atom.altloc, []).append(atom.occ)
    if occupancy:
        # Gemmi also matches a shared Cα for every alternate location.
        preferred = min(
            occupancy,
            key=lambda k: (
                result.find_atom("CA", k, gemmi.Element("C")) is None,
                -sum(occupancy[k]) / len(occupancy[k]),
                k,
            ),
        )
        for index in reversed(range(len(result))):
            atom = result[index]
            if atom.has_altloc() and atom.altloc != preferred:
                del result[index]
            else:
                atom.altloc = "\0"
    return result


def write_receptor(
    model: gemmi.Model,
    destination: Path,
    chains: list[str] | None = None,
) -> None:
    """Write only the selected protein, so header annotations cannot leak ligand identity."""
    selected = gemmi.Model(1)
    for chain in model:
        if chains is not None and chain.name not in chains:
            continue
        protein = gemmi.Chain(chain.name)
        # A site can have multiple residue types. Keep the first with a Cα,
        # treating insertion codes as distinct positions.
        retained = set()
        for residue in chain:
            if residue.het_flag != "A" or residue.name not in AMINO_ACIDS:
                continue
            position = (residue.seqid.num, residue.seqid.icode)
            if position in retained:
                continue
            clean = _conformer(residue)
            if not clean.get_ca():
                continue
            if len(chain.name) > 1:
                raise ValueError(f"Chain {chain.name!r} cannot be represented by a PDB chain ID")
            # All consumers must read the same four-column decimal residue number.
            number = residue.seqid.num
            if number is None or not -999 <= number <= 9999:
                raise ValueError(
                    f"Residue {chain.name}:{residue.seqid} requires a PDB number from -999 to 9999"
                )
            for atom in clean:
                if not all(math.isfinite(x) and -999.999 <= x <= 9999.999 for x in atom.pos):
                    raise ValueError(f"Invalid PDB coordinate in {chain.name}:{residue.seqid}")
            clean.entity_type = gemmi.EntityType.Polymer
            protein.add_residue(clean)
            retained.add(position)
        if protein:
            selected.add_chain(protein)

    if chains:
        missing = set(chains) - {chain.name for chain in selected}
        if missing:
            raise ValueError(f"No standard protein residues found in chain(s) {sorted(missing)}")
    if not selected:
        raise ValueError("No standard protein residues with alpha carbons found")
    structure = gemmi.Structure()
    structure.add_model(selected)
    destination.parent.mkdir(parents=True, exist_ok=True)
    options = gemmi.PdbWriteOptions()
    options.cryst1_record = False
    destination.write_text(structure.make_pdb_string(options), encoding="ascii")


def check_pdb_numbering(path: Path) -> None:
    """Older runs could write hybrid-36 numbers that readers interpret differently."""
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if line.startswith("ATOM  ") and not line[22:26].strip().removeprefix("-").isdigit():
                raise ValueError(
                    f"Invalid PDB residue number {line[22:26]!r}. Rerun with a renumbered receptor."
                )


def prepare_receptor(source: Path, destination: Path, chains: list[str] | None = None) -> None:
    """Convert the first PDB/mmCIF model to heavy-atom PDB, selecting author chain IDs."""
    if destination.exists() and source.samefile(destination):
        raise ValueError("Receptor input and output must be different files")
    structure = gemmi.read_structure(str(source))
    if not structure:
        raise ValueError(f"No model in {source}")
    write_receptor(structure[0], destination, chains)
