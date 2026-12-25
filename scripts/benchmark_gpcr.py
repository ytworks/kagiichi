"""Prepare, predict and score the ligand-blind GPCR benchmark. See docs/benchmark.md."""

import argparse
import csv
import hashlib
import itertools
import json
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem

from kagiichi.cli import add_inference_arguments
from kagiichi.library import DEFAULT_LIBRARY, read_library
from kagiichi.matcha import DEFAULT_GPU_BATCH_TOKENS, INFERENCE_MODES
from kagiichi.receptor import write_receptor
from kagiichi.runs import (
    MANIFEST,
    check_empty_prediction,
    geometry_miss,
    verify_prediction,
    verify_reports,
)
from kagiichi.search import validate_plan


@dataclass(frozen=True)
class Case:
    pdb: str
    split: str
    chain: str  # auth_asym_id
    label: str  # label_asym_id
    ligands: tuple[tuple[str, str], ...]  # (component, label_asym_id), orthosteric first


CASES = (
    Case("2RH1", "dev", "A", "A", (("CAU", "I"),)),
    Case("7TRP", "dev", "R", "A", (("IXO", "G"), ("IUE", "F"))),
    Case("9M1H", "test", "A", "A", (("P2E", "E"),)),
    Case("9EBI", "test", "R", "A", (("Q8L", "F"),)),
    Case("7X2F", "test", "F", "A", (("LDP", "I"), ("G4C", "G"))),
    Case("9EJZ", "test", "R", "F", (("ACH", "H"), ("A1BKS", "G"))),
)
TOP_K = (1, 3, 5)
FULL_COUNT = 31577


def _ligand(block: gemmi.cif.Block, chain: gemmi.Chain, component: str, label: str) -> Chem.Mol:
    """Use observed heavy atoms and the entry's CCD bonds, never idealized coordinates."""
    residues = [r for r in chain if r.subchain == label and r.name == component]
    if len(residues) != 1:
        raise ValueError(f"Expected a single {component}/{label} in {block.name}")
    atoms = [a for a in residues[0] if not a.is_hydrogen()]
    names = {a.name: i for i, a in enumerate(atoms)}
    elements = block.find("_chem_comp_atom.", ["comp_id", "atom_id", "type_symbol"])
    expected = {name for comp, name, element in elements if comp == component and element != "H"}
    if expected != names.keys() or len(atoms) != len(names):
        raise ValueError(
            f"Incomplete or ambiguous reference coordinates for {block.name}/{component}"
        )
    mol = Chem.RWMol()
    conformer = Chem.Conformer(len(atoms))
    for i, atom in enumerate(atoms):
        rd_atom = Chem.Atom(atom.element.atomic_number)
        # The nine CCD records contain just two nonzero formal charges.
        if (component, atom.name) in {("IXO", "N02"), ("ACH", "N1")}:
            rd_atom.SetFormalCharge(1)
        mol.AddAtom(rd_atom)
        conformer.SetAtomPosition(i, tuple(atom.pos))
    orders = {
        "sing": Chem.BondType.SINGLE,
        "doub": Chem.BondType.DOUBLE,
        "trip": Chem.BondType.TRIPLE,
    }
    bonds = block.find("_chem_comp_bond.", ["comp_id", "atom_id_1", "atom_id_2", "value_order"])
    for comp, begin, end, order in bonds:
        if comp == component and begin in names and end in names:
            mol.AddBond(names[begin], names[end], orders[order.lower()])
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError(f"Incomplete reference bonds for {block.name}/{component}")
    mol.AddConformer(conformer)
    Chem.SanitizeMol(mol)
    Chem.AssignStereochemistryFrom3D(mol)
    mol.SetProp("_Name", component)
    return mol.GetMol()


def prepare(root: Path, case: Case) -> None:
    raw = root / "raw" / f"{case.pdb}.cif"
    url = f"https://files.rcsb.org/download/{case.pdb}.cif"
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        gemmi.cif.read_string(data).sole_block()
        raw.write_bytes(data)
    block = gemmi.cif.read_file(str(raw)).sole_block()
    if block.find_value("_entry.id") != case.pdb:
        raise ValueError(f"Unexpected structure in {raw}")
    structure = gemmi.make_structure_from_block(block)
    structure.merge_chain_parts()
    model = structure[0]
    chain = model[case.chain]
    references = [_ligand(block, chain, *spec) for spec in case.ligands]
    for i in reversed(range(len(chain))):
        residue = chain[i]
        # In 2RH1 the T4 lysozyme insertion is on the same chain as ADRB2.
        fusion = case.pdb == "2RH1" and 238 <= (residue.label_seq or 0) <= 397
        if residue.subchain != case.label or fusion:
            del chain[i]
    receptor = root / "receptors" / f"{case.pdb}.pdb"
    write_receptor(model, receptor, [case.chain])
    reference = root / "references" / case.pdb
    reference.mkdir(parents=True, exist_ok=True)
    for mol in references:
        Chem.MolToMolFile(mol, str(reference / f"{mol.GetProp('_Name')}.mol"), forceV3000=True)
    metadata = {
        "source": url,
        "sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
        "receptor_sha256": hashlib.sha256(receptor.read_bytes()).hexdigest(),
        "auth_asym_id": case.chain,
        "label_asym_id": case.label,
        "ligands": dict(case.ligands),
    }
    (reference / "source.json").write_text(json.dumps(metadata, indent=2) + "\n")


def predict(args: argparse.Namespace, case: Case) -> None:
    receptor = args.root / "receptors" / f"{case.pdb}.pdb"
    command = [
        sys.executable,
        "-m",
        "kagiichi",
        "predict",
        "--receptor",
        str(receptor),
        "--out",
        str(args.predictions / case.pdb),
        "--top-k",
        "5",
        "--allow-geometry-miss",
    ]
    for option in (
        "device",
        "models",
        "seed",
        "library",
        "batch_size",
        "inference",
        "gpu_batch_tokens",
        "search",
        "limit",
    ):
        value = getattr(args, option)
        if value is not None:
            command.extend(["--" + option.replace("_", "-"), str(value)])
    if args.resume:
        command.append("--resume")
    if args.trace_stages:
        command.append("--trace-stages")
    subprocess.run(command, check=True)


@dataclass
class Site:
    center: np.ndarray
    size: np.ndarray
    features: list[tuple[str, np.ndarray]]


def _read_csv(path: Path, required: set[str]) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing benchmark columns in {path}")
        return list(reader)


def _xyz(row: dict, prefix: str = "") -> np.ndarray:
    values = np.array([float(row[prefix + axis]) for axis in "XYZ"])
    if not np.isfinite(values).all():
        raise ValueError("Non-finite coordinate or box dimension")
    return values


def read_sites(directory: Path) -> list[Site]:
    # An all-rejected pilot has no sites.csv. Retain its denominator in the
    # diagnostic metrics, while --gate still requires a complete prediction.
    manifest = directory / MANIFEST
    run = None
    if manifest.exists():
        run = json.loads(manifest.read_text(encoding="utf-8"))
        if geometry_miss(run, directory):
            print(
                f"{directory.name}: all docked poses rejected by geometry. "
                f"Counting misses. Fragment counts {run['counts']}",
                file=sys.stderr,
            )
            return []
        if run.get("state") != "complete":
            raise ValueError(f"{directory.name}: prediction incomplete or failed. Check {manifest}")
    fields = {"X", "Y", "Z", "DX", "DY", "DZ"}
    rows = _read_csv(directory / "sites.csv", fields | {"rank"})
    if run is not None:
        if "reports" in run:
            verify_reports(directory, run)
        elif type(run.get("sites")) is not int or run["sites"] != len(rows):
            raise ValueError(f"{directory.name}: Site count differs from manifest")
        if not rows:
            check_empty_prediction(run, directory)
    sites = []
    for rank, row in enumerate(rows[: max(TOP_K)], 1):
        if int(row["rank"]) != rank:
            raise ValueError(f"Invalid ranks in {directory}")
        folder = directory / "sites" / f"{rank:02d}"
        (box,) = _read_csv(folder / "box.csv", fields)
        if any(float(row[key]) != float(box[key]) for key in fields) or min(_xyz(box, "D")) <= 0:
            raise ValueError(f"Invalid or inconsistent box in {folder}")
        data = _read_csv(folder / "pharmacophores.csv", {"X", "Y", "Z", "feature_type"})
        features = [(p["feature_type"], _xyz(p)) for p in data]
        sites.append(Site(_xyz(box), _xyz(box, "D"), features))
    return sites


def assignment(distances: np.ndarray) -> tuple[int | None, ...]:
    """Maximize distinct DCA hits, then prefer higher ranks and shorter distances.

    At most two ligands and five candidate boxes, so enumerate all <=36 combinations.
    """
    choices = [[i for i, d in enumerate(row) if d <= 4] + [None] for row in distances]

    def cost(match):
        used = [(i, j) for i, j in enumerate(match) if j is not None]
        return -len(used), sum(j for _, j in used), sum(distances[i, j] for i, j in used)

    return min(
        (m for m in itertools.product(*choices) if len(set(m) - {None}) == len(m) - m.count(None)),
        key=cost,
    )


def _metrics(mol: Chem.Mol, site: Site) -> dict:
    from kagiichi.features import feature_points

    relative = mol.GetConformer().GetPositions() - site.center
    inside = (np.abs(relative) <= site.size / 2).all(axis=1)
    features = feature_points(mol)
    nearest = [
        min((np.linalg.norm(x - y) for kind, y in site.features if kind == family), default=None)
        for family, x in features
    ]
    matched = [d for d in nearest if d is not None]
    return {
        "dca": float(min(np.linalg.norm(relative, axis=1))),
        "centroid_error": float(np.linalg.norm(relative.mean(axis=0))),
        "volume": float(np.prod(site.size)),
        "coverage": float(inside.mean()),
        "all_inside": bool(inside.all()),
        "reference_features": len(features),
        "matched_features": len(matched),
        "median_feature_distance": float(np.median(matched)) if matched else None,
    }


def score(root: Path, predictions: Path, case: Case) -> list[dict]:
    folder = predictions / case.pdb
    reference = root / "references" / case.pdb
    metadata = json.loads((reference / "source.json").read_text())
    if (
        hashlib.sha256((folder / "receptor.pdb").read_bytes()).hexdigest()
        != metadata["receptor_sha256"]
    ):
        raise ValueError(f"Prediction used a different receptor for {case.pdb}")
    sites = read_sites(folder)
    metrics = []
    for name, _ in case.ligands:
        mol = Chem.MolFromMolFile(str(reference / f"{name}.mol"))
        if mol is None:
            raise ValueError(f"Cannot read reference {case.pdb}/{name}")
        metrics.append([_metrics(mol, site) for site in sites])
    distances = np.array([[m["dca"] for m in row] for row in metrics])
    results = []
    for k in TOP_K:
        for i, match in enumerate(assignment(distances[:, :k])):
            # Misses still report the closest tested box, explicitly marked as a miss.
            best = match
            if best is None and sites:
                best = int(np.argmin(distances[i, :k]))
            results.append(
                {
                    "split": case.split,
                    "pdb": case.pdb,
                    "component": case.ligands[i][0],
                    "role": "orthosteric" if i == 0 else "allosteric",
                    "top_k": k,
                    "hit": match is not None,
                    "rank": best + 1 if best is not None else None,
                    **(metrics[i][best] if best is not None else {}),
                }
            )
    return results


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for split in sorted({r["split"] for r in rows}):
        data = [r for r in rows if r["split"] == split]
        report = {}
        for role in ("orthosteric", "allosteric"):
            group = [r for r in data if r["role"] == role]
            report[role] = {"total": sum(r["top_k"] == 1 for r in group)}
            for k in TOP_K:
                hits = [r for r in group if r["top_k"] == k and r["hit"]]
                report[role][f"top_{k}"] = {
                    "hits": len(hits),
                    "fully_contained_hits": sum(r["all_inside"] for r in hits),
                }
        if split == "test":
            main = report["orthosteric"]["top_3"]
            report["meets_targets"] = (
                main["hits"] >= 3
                and main["fully_contained_hits"] == main["hits"]
                and report["allosteric"]["top_5"]["hits"] >= 1
            )
        summary[split] = report
    return summary


def evaluate(root: Path, predictions: Path, split: str, cases: list[Case]) -> dict:
    rows = [r for case in cases for r in score(root, predictions, case)]
    summary = summarize(rows)
    for case in cases:
        manifest = predictions / case.pdb / MANIFEST
        if manifest.exists():
            run = json.loads(manifest.read_text(encoding="utf-8"))
            if run["state"] == "no_valid_poses":
                summary[case.split].setdefault("no_valid_poses", {})[case.pdb] = run["counts"]
    destination = predictions / f"evaluation-{split}"
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        columns = [
            "split",
            "pdb",
            "component",
            "role",
            "top_k",
            "hit",
            "rank",
            "dca",
            "centroid_error",
            "volume",
            "coverage",
            "all_inside",
            "reference_features",
            "matched_features",
            "median_feature_distance",
        ]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    report = json.dumps(summary, indent=2) + "\n"
    (destination / "summary.json").write_text(report, encoding="utf-8")
    print(report, end="")
    return summary


def _validate_inference_settings(runs: dict) -> None:
    expected = None
    for pdb, run in runs.items():
        settings = run["settings"]
        # Original runs omit both options. A partially recorded pair is ambiguous.
        if ("inference" in settings) != ("gpu_batch_tokens" in settings):
            raise ValueError(f"{pdb}: incomplete inference settings")
        mode = settings.get("inference", "matcha")
        tokens = settings.get("gpu_batch_tokens", DEFAULT_GPU_BATCH_TOKENS)
        size = settings.get("batch_size")
        if mode not in INFERENCE_MODES:
            raise ValueError(f"{pdb}: invalid inference mode")
        if any(type(n) is not int or n < 1 for n in (tokens, size)):
            raise ValueError(f"{pdb}: expected positive integer gpu_batch_tokens and batch_size")
        current = (
            mode,
            tokens,
            size,
            settings.get("search", "global"),
            settings.get("trace_stages", False),
        )
        if expected is not None and current != expected:
            raise ValueError(
                f"{pdb}: use the same inference mode and batch sizes, search and tracing for every receptor"
            )
        expected = current


def validate_full_runs(
    root: Path, predictions: Path, cases: list[Case], source: Path | None
) -> None:
    """Do not open any reference ligand until every requested full run is eligible."""
    library_hash = hashlib.sha256(DEFAULT_LIBRARY.read_bytes()).hexdigest()
    method = None
    runs = {}
    for case in cases:
        path = predictions / case.pdb / MANIFEST
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read {path}: {exc}") from exc
        if not isinstance(run, dict) or run.get("state") != "complete":
            raise ValueError(f"{case.pdb}: run must be complete")
        if run.get("completed") != FULL_COUNT or run.get("total") != FULL_COUNT:
            raise ValueError(f"{case.pdb}: expected all {FULL_COUNT} fragments")
        settings = run.get("settings")
        if not isinstance(settings, dict) or settings.get("library_sha256") != library_hash:
            raise ValueError(f"{case.pdb}: expected the bundled Enamine library")
        if settings.get("seed") != 777:
            raise ValueError(f"{case.pdb}: expected seed 777")
        if not isinstance(run.get("top_k"), int) or run["top_k"] < max(TOP_K):
            raise ValueError(f"{case.pdb}: top_k must be at least {max(TOP_K)}")
        if run.get("method") not in ("kde", "dbscan", "hdbscan") or (
            method is not None and run["method"] != method
        ):
            raise ValueError(f"{case.pdb}: use the same clustering method for every receptor")
        method = run["method"]
        runs[case.pdb] = run

    # Check all inexpensive eligibility conditions before opening any large batch.
    _validate_inference_settings(runs)
    for pdb, run in runs.items():
        try:
            validate_plan(run["settings"], predictions / pdb / "receptor.pdb")
        except (OSError, ValueError, RuntimeError) as exc:
            raise ValueError(f"{pdb}: cannot verify search settings: {exc}") from exc
    library = read_library(DEFAULT_LIBRARY)
    for pdb, run in runs.items():
        try:
            metadata = json.loads((root / "references" / pdb / "source.json").read_text())
            original = None if source is None else source / pdb
            verify_prediction(
                predictions / pdb, run, library, metadata["receptor_sha256"], original
            )
        except (OSError, ValueError, KeyError, TypeError, EOFError, csv.Error) as exc:
            raise ValueError(f"{pdb}: cannot verify prediction: {exc}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Cache RCSB entries and separate references")
    run = commands.add_parser("predict", help="Run kagiichi on one receptor at a time")
    assess = commands.add_parser("evaluate", help="Score saved predictions against references")
    for p in (prep, run, assess):
        p.add_argument("--root", type=Path, default=Path("benchmarks/gpcr"))
        p.add_argument("--split", choices=("dev", "test", "all"), default="all")
    for p in (run, assess):
        p.add_argument("--predictions", type=Path, help="Defaults to ROOT/predictions")
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--models", type=Path)
    run.add_argument("--seed", type=int, default=777)
    run.add_argument("--library", type=Path)
    run.add_argument("--batch-size", type=int)
    add_inference_arguments(run)
    run.add_argument("--limit", type=int)
    run.add_argument("--resume", action="store_true")
    assess.add_argument("--gate", action="store_true", help="Require full runs and test targets")
    assess.add_argument(
        "--source-predictions", type=Path, help="Original runs for gated reanalysis"
    )
    args = parser.parse_args()
    cases = [case for case in CASES if args.split in {"all", case.split}]
    if args.command != "prepare" and args.predictions is None:
        args.predictions = args.root / "predictions"
    if args.command == "evaluate":
        if args.gate and args.split == "dev":
            parser.error("--gate requires --split test or --split all")
        if args.gate:
            try:
                validate_full_runs(args.root, args.predictions, cases, args.source_predictions)
            except (OSError, ValueError) as exc:
                print(f"Cannot evaluate --gate: {exc}", file=sys.stderr)
                return 1
        try:
            summary = evaluate(args.root, args.predictions, args.split, cases)
        except (OSError, ValueError, csv.Error) as exc:
            print(f"Cannot evaluate: {exc}", file=sys.stderr)
            return 1
        return int(args.gate and not summary["test"]["meets_targets"])
    for case in cases:
        print(args.command, case.pdb, flush=True)
        if args.command == "prepare":
            prepare(args.root, case)
        else:
            try:
                predict(args, case)
            except subprocess.CalledProcessError as exc:
                print(f"{case.pdb}: prediction failed (exit {exc.returncode})", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
