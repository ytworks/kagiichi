import csv
import hashlib
import io
import json
import shutil
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import gemmi
import numpy as np

from kagiichi.library import DEFAULT_LIBRARY
from scripts.benchmark_gpcr import CASES, assignment, evaluate, main, prepare, score, summarize

# Synthetic two-atom ligand. One fusion segment and a second author chain intervene
# between the receptor and the ligand in the atom table.
CIF = """data_2RH1
_entry.id 2RH1
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
CAU C1 C
CAU O1 O
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
CAU C1 O1 sing
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_formal_charge
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
ATOM 1 C CA . ALA A 1 36 ? 1 2 3 1 10 ? 29 ALA A CA 1
ATOM 2 C CA . THR A 1 238 ? 7 7 7 1 10 ? 1002 THR A CA 1
ATOM 3 C CA . SER B 2 1 ? 8 8 8 1 10 ? 1 SER Z CA 1
HETATM 4 C C1 . CAU I 4 . ? 0 0 0 1 10 ? 408 CAU A C1 1
HETATM 5 O O1 . CAU I 4 . ? 1.4 0 0 1 10 ? 408 CAU A O1 1
"""


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        source = self.root / "raw" / "2RH1.cif"
        source.parent.mkdir()
        source.write_text(CIF)
        self.case = CASES[0]
        prepare(self.root, self.case)
        self.predictions = self.root / "runs"
        self.out = self.predictions / self.case.pdb
        site = self.out / "sites" / "01"
        site.mkdir(parents=True)
        shutil.copyfile(self.root / "receptors" / "2RH1.pdb", self.out / "receptor.pdb")
        header = "X,Y,Z,DX,DY,DZ\n"
        row = "-4,0,0,8,4,2\n"
        (self.out / "sites.csv").write_text("rank," + header + "1," + row)
        (site / "box.csv").write_text(header + row)
        (site / "pharmacophores.csv").write_text(
            "feature_type,X,Y,Z\nHydrophobe,1.4,0,0\nAcceptor,1.4,0,3\n"
        )

    def test_separate_ground_truth_exclude_fusion_and_score_real_output_format(self):
        model = gemmi.read_structure(str(self.out / "receptor.pdb"))[0]
        self.assertEqual(model.count_atom_sites(), 1)
        self.assertEqual(model["A"][0].seqid.num, 29)
        with redirect_stdout(io.StringIO()):
            evaluate(self.root, self.predictions, "dev", [self.case])
        results = self.predictions / "evaluation-dev"
        summary = json.loads((results / "summary.json").read_text())
        self.assertEqual(
            summary["dev"]["orthosteric"]["top_3"], {"hits": 1, "fully_contained_hits": 0}
        )
        with (results / "metrics.csv").open() as source:
            rows = list(csv.DictReader(source))
        self.assertEqual([row["top_k"] for row in rows], ["1", "3", "5"])
        row = rows[0]
        self.assertEqual(row["hit"], "True")
        self.assertEqual(float(row["dca"]), 4)
        self.assertAlmostEqual(float(row["centroid_error"]), 4.7)
        self.assertEqual(float(row["coverage"]), 0.5)
        self.assertEqual(float(row["volume"]), 64)
        self.assertEqual(row["reference_features"], "2")
        self.assertEqual(row["matched_features"], "1")
        self.assertEqual(float(row["median_feature_distance"]), 3)

    def test_one_to_one_global_matching_and_cutoff(self):
        distances = np.array([[2.0, 4.0], [3.0, 4.001]])
        self.assertEqual(assignment(distances[:, :1]), (0, None))
        self.assertEqual(assignment(distances), (1, 0))
        self.assertEqual(assignment(np.array([[4.001]])), (None,))
        self.assertEqual(assignment(np.array([[4.0, 0.1]])), (0,))

    def test_empty_predictions_count_as_misses(self):
        (self.out / "sites.csv").write_text("rank,X,Y,Z,DX,DY,DZ\n")
        rows = score(self.root, self.predictions, self.case)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(not r["hit"] and r["rank"] is None for r in rows))

    def test_all_geometrically_rejected_is_a_miss_but_incomplete_run_is_an_error(self):
        (self.out / "sites.csv").unlink()
        (self.out / "fragment_status.csv").write_text(
            "id,status,variants,valid_poses,reason\n"
            + "".join(f"Z{i},geometry_rejected,1,0,\n" for i in range(64))
        )
        manifest = self.out / "run_manifest.json"
        run = {
            "state": "no_valid_poses",
            "completed": 64,
            "total": 64,
            "counts": {"geometry_rejected": 64},
            "accepted_poses": 0,
        }
        manifest.write_text(json.dumps(run))
        with redirect_stderr(io.StringIO()) as message:
            rows = score(self.root, self.predictions, self.case)
        self.assertIn("geometry", message.getvalue())
        self.assertEqual([row["hit"] for row in rows], [False] * 3)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            summary = evaluate(self.root, self.predictions, "dev", [self.case])
        self.assertEqual(summary["dev"]["no_valid_poses"]["2RH1"], run["counts"])
        for changes in (
            {"state": "docking"},
            {"completed": 32},
            {"counts": {"inference_failed": 64}},
            {"accepted_poses": 1},
        ):
            manifest.write_text(json.dumps({**run, **changes}))
            with self.subTest(changes=changes), self.assertRaises((ValueError, FileNotFoundError)):
                score(self.root, self.predictions, self.case)

    def test_different_receptor_or_inconsistent_box_rejected(self):
        (self.out / "sites" / "01" / "box.csv").write_text("X,Y,Z,DX,DY,DZ\n-4,0,0,8,4,6\n")
        with self.assertRaisesRegex(ValueError, "box"):
            score(self.root, self.predictions, self.case)
        (self.out / "receptor.pdb").write_text("wrong protein")
        with self.assertRaisesRegex(ValueError, "receptor"):
            score(self.root, self.predictions, self.case)

    def test_predict_passes_only_receptors_to_single_device(self):
        argv = [
            "benchmark_gpcr.py",
            "predict",
            "--root",
            str(self.root),
            "--split",
            "dev",
            "--inference",
            "batched",
            "--search",
            "regional",
            "--trace-stages",
            "--resume",
        ]
        with (
            patch("sys.argv", argv),
            patch("subprocess.run") as run,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(), 0)
        self.assertEqual(run.call_count, 2)
        for call, case in zip(run.call_args_list, CASES[:2], strict=True):
            args = call.args[0]
            self.assertEqual(
                Path(args[args.index("--receptor") + 1]),
                self.root / "receptors" / f"{case.pdb}.pdb",
            )
            self.assertEqual(args[args.index("--device") + 1], "cuda:0")
            self.assertEqual(args[args.index("--inference") + 1], "batched")
            self.assertEqual(args[args.index("--search") + 1], "regional")
            self.assertIn("--trace-stages", args)
            self.assertIn("--resume", args)
            self.assertNotIn("references", " ".join(args))
            self.assertNotIn("--limit", args)

    def test_targets_require_complete_box_coverage_for_primary_hits(self):
        rows = [
            {"split": "test", "role": role, "top_k": k, "hit": hit, "all_inside": True}
            for role, flags in (
                ("orthosteric", (True, True, True, False)),
                ("allosteric", (True, False)),
            )
            for k in (1, 3, 5)
            for hit in flags
        ]
        self.assertTrue(summarize(rows)["test"]["meets_targets"])
        rows[4]["all_inside"] = False
        self.assertFalse(summarize(rows)["test"]["meets_targets"])

    def test_gate_refuses_incomplete_runs_before_accessing_ground_truth(self):
        argv = [
            "benchmark_gpcr.py",
            "evaluate",
            "--predictions",
            str(self.predictions),
            "--split",
            "test",
            "--gate",
        ]
        settings = {
            "library_sha256": hashlib.sha256(DEFAULT_LIBRARY.read_bytes()).hexdigest(),
            "seed": 777,
        }
        full = {
            "state": "complete",
            "completed": 31577,
            "total": 31577,
            "settings": settings,
            "top_k": 5,
            "method": "kde",
        }
        for case in CASES:
            if case.split == "test":
                directory = self.predictions / case.pdb
                directory.mkdir()
                (directory / "run_manifest.json").write_text(json.dumps(full))
        last = self.predictions / "9EJZ" / "run_manifest.json"
        for changes, expected in [
            ({"completed": 1024, "total": 1024}, "31577"),
            ({"state": "analyzing"}, "complete"),
            ({"completed": 100}, "31577"),
            ({"settings": {**settings, "seed": 1}}, "777"),
            ({"settings": {**settings, "library_sha256": "other"}}, "library"),
            ({"top_k": 3}, "top_k"),
            ({"method": "hdbscan"}, "method"),
        ]:
            last.write_text(json.dumps({**full, **changes}))
            with (
                self.subTest(changes=changes),
                patch("sys.argv", argv),
                patch(
                    "scripts.benchmark_gpcr.evaluate",
                    return_value={"test": {"meets_targets": True}},
                ) as evaluate_run,
                redirect_stderr(io.StringIO()) as errors,
            ):
                self.assertNotEqual(main(), 0)
                self.assertIn("9EJZ", errors.getvalue())
                self.assertIn(expected, errors.getvalue())
                evaluate_run.assert_not_called()

        # A partial run is still usable for diagnostics without the gate.
        with (
            patch(
                "scripts.benchmark_gpcr.evaluate", return_value={"test": {"meets_targets": True}}
            ),
            patch("sys.argv", argv[:-1]),
        ):
            self.assertEqual(main(), 0)
        last.write_text(json.dumps(full))
        # Matching metadata alone cannot establish that docking took place.
        with (
            patch(
                "scripts.benchmark_gpcr.evaluate", return_value={"test": {"meets_targets": True}}
            ) as evaluate_run,
            patch("sys.argv", argv),
            redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(main(), 1)
            evaluate_run.assert_not_called()
