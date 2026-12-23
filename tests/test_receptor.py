import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import gemmi

from kagiichi.receptor import prepare_receptor

PROTEIN = """REMARK   1 KNOWN LIGAND
MODEL        1
ATOM      1  N   THR R  12A     -1.000   0.000   0.000  1.00 10.00           N
ATOM      2  CA ATHR R  12A      0.000   1.000   2.000  0.40 10.00           C
ATOM      3  CA BTHR R  12A      1.234  -2.345  12.000  0.60 10.00           C
ATOM      4  H   THR R  12A      0.123   1.000   1.000  1.00 10.00           H
HETATM    5  O   HOH R  13       4.000   1.000   2.000  1.00 10.00           O
HETATM    6  C1  LIG R  14       4.000   2.000   2.000  1.00 10.00           C
ATOM      7  CA  ALA Z   1       5.000   1.000   1.000  1.00 10.00           C
ENDMDL
MODEL        2
ATOM      8  CA  THR R  12A     50.000   1.000   1.000  1.00 10.00           C
ENDMDL
END
"""


class ReceptorTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / "input.pdb"
        self.source.write_text(PROTEIN)
        self.out = Path(directory.name) / "result" / "receptor.pdb"

    def test_only_receptor_at_original_coordinates(self):
        prepare_receptor(self.source, self.out, ["R"])
        output = self.out.read_text()
        self.assertNotIn("LIG", output)
        self.assertNotIn("HOH", output)
        structure = gemmi.read_structure(str(self.out))
        self.assertEqual(len(structure), 1)
        self.assertEqual([c.name for c in structure[0]], ["R"])
        (target,) = structure[0]["R"]
        self.assertEqual(str(target.seqid), "12A")
        self.assertEqual([a.name for a in target], ["N", "CA"])
        self.assertFalse(target.get_ca().has_altloc())
        self.assertEqual(tuple(target.get_ca().pos), (1.234, -2.345, 12.0))
        self.assertEqual(self.source.read_text(), PROTEIN)

    def test_all_protein_chains_and_processing_twice(self):
        prepare_receptor(self.source, self.out)
        model = gemmi.read_structure(str(self.out))[0]
        self.assertEqual([c.name for c in model], ["R", "Z"])
        second = self.out.with_name("second.pdb")
        prepare_receptor(self.out, second)
        self.assertEqual(self.out.read_bytes(), second.read_bytes())

    def test_reject_unknown_chain_empty_input_and_input_overwrite(self):
        with self.assertRaisesRegex(ValueError, "Z2"):
            prepare_receptor(self.source, self.out, ["R", "Z2"])
        with self.assertRaisesRegex(ValueError, "different"):
            prepare_receptor(self.source, self.source)
        self.assertEqual(self.source.read_text(), PROTEIN)
        self.source.write_text("END\n")
        with self.assertRaises(ValueError):
            prepare_receptor(self.source, self.out)
        self.assertFalse(self.out.exists())
