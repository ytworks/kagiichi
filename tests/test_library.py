import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from kagiichi.library import (
    DEFAULT_LIBRARY,
    embed,
    identity,
    parse_fragment,
    read_library,
    variants,
)


class LibraryTests(unittest.TestCase):
    def test_enhanced_stereochemistry(self):
        entries = read_library(DEFAULT_LIBRARY)
        self.assertEqual(len(entries), 31577)
        enhanced = [item for item in entries if "|" in item.smiles]
        self.assertEqual(len(enhanced), 669)
        self.assertEqual(sum(len(variants(parse_fragment(f.smiles))) for f in enhanced), 1342)
        original = next(f for f in enhanced if f.uid == "Z3327103110")
        candidates = variants(parse_fragment(original.smiles))
        self.assertEqual(len(candidates), 2)
        self.assertNotEqual(identity(candidates[0])[0], identity(candidates[1])[0])
        for mol in candidates:
            with self.assertRaisesRegex(ValueError, "ETKDGv3"):
                embed(mol, 777)

    def test_external_and_duplicate(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "compounds.csv"
            file.write_text("ID,SMILES\n007,CC(O)CC\n")
            (row,) = read_library(file)
            self.assertEqual(row.uid, "007")
            (mol,) = variants(parse_fragment(row.smiles))
            self.assertTrue(embed(mol, 123).GetConformer().Is3D())
            file.write_text("ID,SMILES\n007,CCC\n007,CCO\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_library(file)
