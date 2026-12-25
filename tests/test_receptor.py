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

    def test_alternate_location_must_retain_alpha_carbon(self):
        self.source.write_text(
            "ATOM      1  N   THR R  12      -1.000   0.000   0.000  1.00 10.00           N\n"
            "ATOM      2  CA ATHR R  12       0.000   1.000   2.000  0.40 10.00           C\n"
            "ATOM      3  CB BTHR R  12       1.234  -2.345  12.000  0.60 10.00           C\n"
            "ATOM      4  CA  ALA R  13       5.000   1.000   1.000  1.00 10.00           C\n"
            "ATOM      5  CB AALA R  13       6.000   1.000   1.000  0.40 10.00           C\n"
            "ATOM      6  CB BALA R  13       7.000   1.000   1.000  0.60 10.00           C\n"
            "END\n"
        )
        cif = self.source.with_suffix(".cif")
        gemmi.read_structure(str(self.source)).make_mmcif_document().write_file(str(cif))
        for source in (self.source, cif):
            with self.subTest(format=source.suffix):
                prepare_receptor(source, self.out)
                chain = gemmi.read_structure(str(self.out))[0]["R"]
                self.assertEqual([r.seqid.num for r in chain], [12, 13])
                self.assertEqual([a.name for a in chain[0]], ["N", "CA"])
                self.assertEqual(tuple(chain[0].get_ca().pos), (0.0, 1.0, 2.0))
                self.assertEqual(tuple(chain[1].get_ca().pos), (5.0, 1.0, 1.0))
                self.assertEqual(tuple(chain[1].find_atom("CB", "*").pos), (7.0, 1.0, 1.0))
                self.assertFalse(any(a.has_altloc() for r in chain for a in r))

    def test_microheterogeneity_keeps_one_residue_with_ca_per_insertion_code(self):
        self.source.write_text(
            "ATOM      1  CB ASER R  12       0.000   1.000   2.000  0.60 10.00           C\n"
            "ATOM      2  CA BCYS R  12       1.234  -2.345  12.000  0.40 10.00           C\n"
            "ATOM      3  CA AGLY R  12A      5.000   1.000   1.000  0.60 10.00           C\n"
            "ATOM      4  CA BALA R  12A      6.000   1.000   1.000  0.40 10.00           C\n"
            "ATOM      5  CA  ALA R  13       7.000   1.000   1.000  1.00 10.00           C\n"
            "END\n"
        )
        cif = self.source.with_suffix(".cif")
        gemmi.read_structure(str(self.source)).make_mmcif_document().write_file(str(cif))
        for source in (self.source, cif):
            with self.subTest(format=source.suffix):
                prepare_receptor(source, self.out)
                chain = gemmi.read_structure(str(self.out))[0]["R"]
                self.assertEqual(
                    [(str(r.seqid), r.name) for r in chain],
                    [("12", "CYS"), ("12A", "GLY"), ("13", "ALA")],
                )
                self.assertEqual([a.name for a in chain[0]], ["CA"])
                self.assertEqual(tuple(chain[0].get_ca().pos), (1.234, -2.345, 12.0))
                self.assertEqual(tuple(chain[1].get_ca().pos), (5.0, 1.0, 1.0))
                self.assertFalse(any(a.has_altloc() for r in chain for a in r))

    def test_all_protein_chains_and_processing_twice(self):
        prepare_receptor(self.source, self.out)
        model = gemmi.read_structure(str(self.out))[0]
        self.assertEqual([c.name for c in model], ["R", "Z"])
        second = self.out.with_name("second.pdb")
        prepare_receptor(self.out, second)
        self.assertEqual(self.out.read_bytes(), second.read_bytes())

    def test_mmcif_author_numbers_must_fit_the_selected_pdb_residues(self):
        structure = gemmi.read_structure(str(self.source))
        cif = self.source.with_suffix(".cif")
        for number in (-1000, 10000):
            with self.subTest(number=number):
                structure[0]["R"][0].seqid = gemmi.SeqId(number, "A")
                structure.make_mmcif_document().write_file(str(cif))
                with self.assertRaisesRegex(ValueError, f"R:{number}A"):
                    prepare_receptor(cif, self.out)
                self.assertFalse(self.out.exists())

        # A number outside the selected chains does not affect the output.
        structure[0]["Z"][0].seqid = gemmi.SeqId(10000, " ")
        for number in (-999, 9999):
            with self.subTest(number=number):
                structure[0]["R"][0].seqid = gemmi.SeqId(number, "A")
                structure.make_mmcif_document().write_file(str(cif))
                prepare_receptor(cif, self.out, ["R"])
                self.assertEqual(self.out.read_text().splitlines()[0][21:27], f"R{number}A")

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
