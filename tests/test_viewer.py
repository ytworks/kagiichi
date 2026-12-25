"""The report must continue to work after it is separated from the run directory."""

import base64
import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path

from kagiichi.viewer import write_viewer

HEADER = "rank,score,X,Y,Z,DX,DY,DZ,n_fragments,n_scaffolds,peak_density,stability\n"
ATTACK = '</ScRiPt><script>alert(1)</script><img src="x">'
PDB = (
    f"REMARK {ATTACK}\n"
    "ATOM      1  CA  TYR A  42B      0.100   1.000   2.000  1.00 20.00           C\n"
    "END\n"
)
MOL = (
    "     RDKit          3D\n\n"
    "  1  0  0  0  0  0  0  0  0  0999 V2000\n"
    "    2.0000    3.0000    4.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
    "M  END\n"
)


class ViewerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        (self.out / "receptor.pdb").write_text(PDB)
        (self.out / "sites.csv").write_text(HEADER)

    def add_site(self, rank, x):
        folder = self.out / "sites" / f"{rank:02d}"
        folder.mkdir(parents=True)
        box = f"{x},2,3,20,21,22"
        with (self.out / "sites.csv").open("a") as stream:
            stream.write(f"{rank},0.1,{box},35,19,0.8,0.75\n")
        (folder / "box.csv").write_bytes(f"X,Y,Z,DX,DY,DZ\r\n{box}\r\n".encode())
        (folder / "pharmacophores.csv").write_text(
            "feature_id,feature_type,X,Y,Z,radius,n_fragments,n_scaffolds,residues\n"
            f"{rank},Donor,{x},2,3,1.25,9,5,A:TYR42B\n"
        )
        (folder / "residues.csv").write_text(
            "chain,residue,number,insertion,n_fragments\nA,TYR,42,B,9\n"
        )
        (folder / "representative_poses.sdf").write_text(
            f"{ATTACK}\n{MOL}>  <3DMOL_STYLE>\n{{}}\n\n$$$$\nZ002\n{MOL}$$$$\n"
        )

    def report(self):
        write_viewer(self.out)
        html = (self.out / "viewer.html").read_text()
        self.assertNotIn(ATTACK, html)
        self.assertNotRegex(html, r"(?i)<(?:link|script|img)\b[^>]*(?:src|href)=")
        data, library, script = re.findall(r"(?is)<script\b[^>]*>(.*?)</script>", html)
        self.assertIn("3dmol v2.5.5", library)
        self.assertIn("University of Pittsburgh and contributors", library)
        for executable in (library, script):
            digest = hashlib.sha256(executable.encode()).digest()
            self.assertIn("'sha256-" + base64.b64encode(digest).decode() + "'", html)
        result = json.loads(data)
        self.assertEqual(result["pdb"], PDB)
        return result["sites"]

    def test_receptor_only(self):
        self.assertEqual(self.report(), [])

    def test_sdf_delimiter_as_fragment_id_keeps_the_complete_molecule(self):
        self.add_site(1, 0)
        titles = ["$$$$", "Z002", "$$$$"]
        sdf = self.out / "sites/01/representative_poses.sdf"
        sdf.write_text("".join(f"{title}\n{MOL}>  <label>\nvalue\n\n$$$$\n" for title in titles))
        self.assertEqual(
            self.report()[0]["poses"],
            [{"id": title, "mol": "Pose\n" + MOL} for title in titles],
        )

    def test_single_file_contains_every_site_and_original_ankyra_box(self):
        self.add_site(1, -4.5)
        self.add_site(2, 19.5)
        sites = self.report()
        self.assertEqual([site["rank"] for site in sites], [1, 2])
        for site, x in zip(sites, (-4.5, 19.5), strict=True):
            self.assertEqual(site["center"], [x, 2, 3])
            self.assertEqual(site["size"], [20, 21, 22])
            self.assertEqual(site["box"], f"X,Y,Z,DX,DY,DZ\r\n{x},2,3,20,21,22\r\n")
            self.assertEqual(site["stability"], 0.75)
            self.assertEqual(site["residues"][0]["insertion"], "B")
            self.assertEqual(site["features"][0]["center"], [x, 2, 3])
            self.assertEqual(site["features"][0]["radius"], 1.25)
            self.assertEqual([pose["id"] for pose in site["poses"]], [ATTACK, "Z002"])
            self.assertEqual(site["poses"][0]["mol"], "Pose\n" + MOL)

    def test_box_must_be_one_finite_positive_volume(self):
        self.add_site(1, 0)
        for values in ("0,0,0,1,1,0", "0,0,0,inf,1,1", "0,0,0,1,1,1\n0,0,0,2,2,2"):
            (self.out / "sites/01/box.csv").write_text(f"X,Y,Z,DX,DY,DZ\n{values}\n")
            with self.subTest(values=values), self.assertRaises(ValueError):
                write_viewer(self.out)
            self.assertFalse((self.out / "viewer.html").exists())
