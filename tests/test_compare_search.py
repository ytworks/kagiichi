"""Pair three traced runs without allowing a constrained pose to count as a site."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rdkit import Chem

from kagiichi.runs import MANIFEST, batch_path, digest, report_hashes
from scripts import compare_search as report
from scripts.trace_gpcr import read_csv


class CompareSearchTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.parent = self.root / "predictions"
        self.receptor = self.root / "receptors/7TRP.pdb"
        self.receptor.parent.mkdir()
        self.receptor.write_text(
            "ATOM      1  CA  ALA R  10       0.000   0.000   0.000  1.00 25.00           C\nEND\n"
        )
        self.library = self.root / "library.csv"
        self.library.write_text("z_id,smiles\n" + "".join(f"Z{i},CO\n" for i in range(9)))
        self.enterContext(patch.object(report, "DEFAULT_LIBRARY", self.library))
        self.enterContext(patch("kagiichi.search.plan", return_value=[[20, 0, 0]]))
        ref = self.root / "references/7TRP"
        ref.mkdir(parents=True)
        (ref / "source.json").write_text(
            json.dumps(
                {"receptor_sha256": digest(self.receptor), "ligands": dict(report.CASE.ligands)}
            )
        )
        for x, name in ((0, "IXO"), (20, "IUE")):
            mol = Chem.MolFromSmiles("CO")
            conf = Chem.Conformer(2)
            conf.SetAtomPosition(0, (x, 0, 0))
            conf.SetAtomPosition(1, (x + 1.4, 0, 0))
            mol.AddConformer(conf)
            Chem.MolToMolFile(mol, str(ref / f"{name}.mol"))
        for mode in report.MODES:
            self.write_run(mode)

    def write_run(self, mode, change=None):
        folder = self.parent / mode / "7TRP"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "receptor.pdb").write_bytes(self.receptor.read_bytes())
        settings = dict(
            library_sha256=digest(self.library),
            input_sha256=digest(self.receptor),
            inference="batched",
            trace_stages=True,
            poses_per_variant=8,
            top_k=5,
            batch_size=256,
            gpu_batch_tokens=15000,
            limit=2,
            seed=777,
        )
        if mode != "global":
            settings.update(search=mode, regions=[[20, 0, 0]])
        records = []
        status = "ok" if mode == "regional" else "geometry_rejected"
        text = "id,status,variants,valid_poses,reason\n"
        # --limit 2 selects IDs 3 and 7. Checkpoint keys count from zero.
        for i, uid in enumerate(("Z3", "Z7")):
            key = f"f{i}v0"
            traces = []
            for slot in range(8):
                start = 20 if slot == 2 and mode != "global" else 0
                passed = mode == "regional" and slot == 2
                end = 16 + i if passed else 0
                checks = dict.fromkeys(report._FAST_CHECKS, True)
                checks["no_clashes"] = passed
                checks["no_volume_clash"] = passed or slot != 2
                traces.append(
                    dict(
                        centers=[[x, 0, 0] for x in (start, end, end, end)],
                        accepted=passed,
                        checks=checks,
                    )
                )
            poses = [{"xyz": [[[15 + i, 0, 0], [17 + i, 0, 0]]]}] if status == "ok" else []
            text += f"{uid},{status},1,{len(poses)},\n"
            records.append(
                dict(
                    id=uid,
                    variants=1,
                    status=status,
                    variant_status={key: status},
                    poses=poses,
                    valid_poses=len(poses),
                    trace={key: traces},
                )
            )
        (folder / "fragment_status.csv").write_text(text)
        run = dict(
            settings=settings,
            total=2,
            completed=2,
            state="no_valid_poses",
            receptor_sha256=digest(self.receptor),
            accepted_poses=0,
            counts={status: 2},
            variant_counts={status: 2},
        )
        if status == "ok":
            (folder / "sites.csv").write_text("rank,X,Y,Z,DX,DY,DZ\n")
            (folder / "viewer.html").write_text("")
            run.update(
                state="complete",
                method="kde",
                sites=0,
                top_k=5,
                accepted_poses=2,
                reports=report_hashes(folder, 0),
            )
        if change:
            change(run, records[0]["trace"]["f0v0"])
        batch = batch_path(folder, 0)
        batch.parent.mkdir(exist_ok=True)
        with gzip.open(batch, "wt") as handle:
            json.dump(records, handle)
        run["batches"] = [dict(count=2, sha256=digest(batch))]
        (folder / MANIFEST).write_text(json.dumps(run))

    def test_separates_pose_proximity_geometry_and_box_hits(self):
        out = report.compare(self.root, self.parent)
        data = {(r["mode"], r["group"], r["stage"]): r for r in read_csv(out / "stages.csv")}
        self.assertEqual(data["global", "all", "stage1"]["orthosteric_within_4"], "16")
        self.assertEqual(data["global", "all", "accepted"]["orthosteric_min"], "")
        self.assertEqual(data["seeded", "region_1", "initial"]["allosteric_within_4"], "2")
        self.assertEqual(data["seeded", "region_1", "stage1"]["allosteric_within_4"], "0")
        for mode in report.MODES:
            self.assertEqual(data[mode, "global", "stage3"]["poses"], "14")
        final = data["regional", "all", "accepted"]
        self.assertEqual(final["allosteric_within_4"], "2")
        self.assertEqual(final["acceptance_fraction"], "0.125")
        self.assertEqual(data["regional", "all", "stage3"]["boundary_fraction"], "0.5")
        checks = {(r["mode"], r["group"], r["near"]): r for r in read_csv(out / "geometry.csv")}
        subset = checks["seeded", "all", "orthosteric"]
        self.assertEqual(subset["failed_no_clashes"], "16")
        self.assertEqual(subset["failed_no_volume_clash"], "2")
        self.assertEqual(checks["regional", "all", "allosteric"]["accepted"], "2")
        metrics = read_csv(out / "metrics.csv")
        self.assertEqual(len(metrics), 18)
        self.assertTrue(all(row["hit"] == "False" for row in metrics))

    def test_reject_invalid_last_run_before_opening_references(self):
        for reason, change in (
            ("missing pose", lambda r, t: t.pop()),
            ("nonfinite", lambda r, t: t[2]["centers"][2].__setitem__(0, float("nan"))),
            ("outside region", lambda r, t: t[2]["centers"][1].__setitem__(0, 15)),
            ("different start", lambda r, t: t[2]["centers"][0].__setitem__(0, 21)),
            ("unpaired global", lambda r, t: t[0]["centers"][0].__setitem__(0, 5)),
            ("wrong saved pose", lambda r, t: t[2]["centers"][3].__setitem__(0, 17)),
            ("different seed", lambda r, t: r["settings"].update(seed=788)),
            ("stale regions", lambda r, t: r["settings"].update(regions=[[19, 0, 0]])),
            ("partial run", lambda r, t: r.update(completed=1)),
            ("failed check", lambda r, t: t[2]["checks"].update(no_clashes=False)),
            ("missing check", lambda r, t: t[1]["checks"].pop("no_volume_clash")),
        ):
            with self.subTest(reason=reason), patch.object(report, "reference") as ref:
                self.write_run("regional", change)
                with self.assertRaises(ValueError):
                    report.compare(self.root, self.parent)
                ref.assert_not_called()
                self.assertFalse((self.parent / "comparison-7TRP").exists())

    def test_matching_but_incorrect_starts_do_not_pass_as_paired_trials(self):
        for mode in ("seeded", "regional"):
            self.write_run(mode, lambda r, t: t[2]["centers"][0].__setitem__(0, 23))
        with self.assertRaisesRegex(ValueError, "initial displacement"):
            report.compare(self.root, self.parent)
