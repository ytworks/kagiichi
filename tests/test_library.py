import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rdkit import Chem

from kagiichi.batches import read_poses
from kagiichi.density import weights
from kagiichi.library import (
    DEFAULT_LIBRARY,
    embed,
    identity,
    parse_fragment,
    read_library,
    variants,
)
from kagiichi.matcha import POSES


class LibraryTests(unittest.TestCase):
    def test_parent_and_scaffold_ignore_atom_maps_and_redundant_absolute_groups(self):
        for annotated, plain in (
            ("CC[OH:1]", "CCO"),
            ("O[c:23]1ccccc1", "Oc1ccccc1"),
            ("C[CH:1]=C1CCCCC1", "CC=C1CCCCC1"),
            ("C[CH]=C1CCCCC1", "CC=C1CCCCC1"),
            ("O[C@](F)([CH3:1])[CH3:2]", "OC(F)(C)C"),
            ("C[C@H](O)F |a:1|", "C[C@H](O)F"),
            ("C[C@H](O)[C@@H](N)F |a:1,&1:3|", "C[C@H](O)[C@@H](N)F |&1:3|"),
        ):
            with self.subTest(annotated=annotated):
                mol = parse_fragment(annotated)
                before = Chem.MolToCXSmiles(mol)
                self.assertEqual(identity(mol), identity(parse_fragment(plain)))
                self.assertEqual(Chem.MolToCXSmiles(mol), before)

        stereo = ("C[C@H](O)F", "C[C@@H](O)F", "C[C@H](O)F |&1:1|", "C[C@H](O)F |o1:1|")
        self.assertEqual(len({identity(parse_fragment(s))[0] for s in stereo}), len(stereo))

    def test_legacy_and_new_checkpoints_share_one_parent_vote(self):
        parent = "C[C@H](O)F"
        mol = Chem.RemoveAllHs(embed(parse_fragment(parent), 777))
        group = {"mol": Chem.MolToMolBlock(mol), "xyz": [mol.GetConformer().GetPositions()] * POSES}
        records = [
            {"id": str(i), "parent": s, "scaffold": s, "variants": 1, "poses": [group]}
            for i, s in enumerate((parent, parent + " |a:1|", "C[C@H]([OH:2])F"))
        ]
        poses = list(read_poses(records))
        self.assertEqual({(p.parent, p.scaffold) for p in poses}, {(parent, parent)})
        self.assertAlmostEqual(sum(p.share for p in poses), 1)

    def test_saved_scaffold_is_consistent_for_both_orders_of_the_same_parent(self):
        parent = "CC=C1CCCCC1"
        mol = Chem.RemoveAllHs(embed(parse_fragment(parent), 777))
        group = {"mol": Chem.MolToMolBlock(mol), "xyz": [mol.GetConformer().GetPositions()] * POSES}
        records = [
            {"id": str(i), "parent": parent, "scaffold": s, "variants": 1, "poses": [group]}
            for i, s in enumerate(("C=C1CCCCC1", "[CH]=C1CCCCC1"))
        ]
        for order in (records, records[::-1]):
            with self.subTest(first=order[0]["id"]):
                poses = list(read_poses(order))
                self.assertEqual({p.scaffold for p in poses}, {"C=C1CCCCC1"})
                self.assertAlmostEqual(sum(weights(poses)), 1)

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
