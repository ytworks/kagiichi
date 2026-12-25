"""The diagnostic counts pose centers before and after filtering, not site hits."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from kagiichi.library import parse_fragment
from scripts import trace_gpcr as trace


class TraceTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.out = Path(work.name)
        self.case = trace.CASES_WITH_BOTH[0]
        self.pdb = self.case.pdb
        library = self.out / "fragments.csv"
        library.write_text("z_id,smiles\n" + "".join(f"Z{i},CCO\n" for i in range(64)))
        self.enterContext(patch.object(trace, "DEFAULT_LIBRARY", library))
        self.enterContext(patch.object(trace, "CASES_WITH_BOTH", [self.case]))
        # The first pose starts exactly 4 Å from an allosteric heavy atom.
        origin = -trace.first_start(parse_fragment("CCO"))
        trees = [cKDTree([[25, 0, 0]]), cKDTree([[4, 0, 0]])]
        self.enterContext(patch.object(trace, "reference", return_value=(origin, trees)))
        status = self.out / "batched" / self.pdb
        status.mkdir(parents=True)
        trace.write_csv(
            status / "fragment_status.csv",
            ["id", "status"],
            [[f"Z{i}", "geometry_rejected"] for i in range(64)],
        )
        trace.select(self.out, self.out)
        self.controls = trace.read_csv(self.out / "controls.csv")
        self.rows = []
        for i in range(64):
            for n in range(8):
                # Pose zero moves to the main site, but fails two checks.
                # Other poses reach the second site at stage 3 and pass.
                point = 25 if n == 0 else 4
                self.rows.append(
                    [
                        self.pdb,
                        i,
                        f"Z{i}",
                        0,
                        n,
                        1,
                        int(n == 0),
                        0,
                        0,
                        0,
                        19,
                        0,
                        0,
                        25,
                        0,
                        0,
                        point,
                        0,
                        0,
                        1,
                        1,
                        int(n > 0),
                        int(n > 0),
                        int(n > 0),
                    ]
                )

    def evaluate(self):
        trace.write_csv(self.out / f"{self.pdb}.csv", trace.COLUMNS, self.rows)
        trace.report(self.out, self.out, self.controls)

    def test_track_controls_separately_and_keep_zero_accepted_rows(self):
        self.assertEqual(len(self.controls), 64)
        self.evaluate()
        rows = trace.read_csv(self.out / "stages.csv")
        by_group = {(r["sample"], r["stage"]): r for r in rows}
        self.assertEqual(by_group["control", "initial"]["allosteric_within_4"], "64")
        self.assertEqual(by_group["control", "stage1"]["allosteric_within_4"], "0")
        self.assertEqual(by_group["control", "stage2"]["orthosteric_within_4"], "64")
        self.assertEqual(by_group["control", "accepted"]["allosteric_min"], "")
        self.assertEqual(by_group["blind", "accepted"]["allosteric_within_4"], "448")
        control = trace.read_csv(self.out / "geometry.csv")[1]
        self.assertEqual(control["accepted"], "0")
        self.assertEqual(control["failed_no_clashes"], "64")
        self.assertEqual(control["failed_no_volume_clash"], "64")

    def test_reject_duplicate_ids_instead_of_double_counting(self):
        self.rows[-1] = self.rows[0]
        with self.assertRaisesRegex(ValueError, "pose ID"):
            self.evaluate()
        self.assertFalse((self.out / "stages.csv").exists())

    def test_reject_control_from_another_library(self):
        self.controls[0]["z_id"] = "wrong"
        with self.assertRaisesRegex(ValueError, "Invalid control"):
            self.evaluate()

    def test_fixed_first_draw_in_receptor_frame(self):
        np.testing.assert_allclose(
            trace.first_start(parse_fragment("CCO")),
            [-2.1253672, 3.523252, 0.7313417],
            rtol=0,
            atol=1e-5,
        )

    def test_reject_different_seed_or_coordinate_frame(self):
        self.rows[0][trace.COLUMNS.index("initial_x")] = 1.0
        with self.assertRaisesRegex(ValueError, "initial position"):
            self.evaluate()

    def test_reject_check_disagreement(self):
        self.rows[0][-1] = 1
        with self.assertRaisesRegex(ValueError, "geometry result"):
            self.evaluate()
