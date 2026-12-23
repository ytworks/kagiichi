import unittest

import numpy as np
from rdkit import Chem

from kagiichi.density import Pose, docking_box, find_sites, weights
from kagiichi.features import pharmacophores


class Nearby:
    def near(self, points):
        return {("A", "LYS", 71, "")}


def pose(index, x, smiles="O=CCN", scale=1):
    mol = Chem.MolFromSmiles(smiles)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, (x + i * scale, -4.0, 2.0))
    mol.AddConformer(conf)
    return Pose(str(index), str(index), str(index % 5), mol, 1.0)


class DensityTests(unittest.TestCase):
    def test_peaks_and_rank(self):
        poses = [pose(i, (0 if i < 30 else 11) + i % 3 * 0.1) for i in range(50)]
        votes = weights(poses)
        found = find_sites(poses, votes, Nearby())
        self.assertEqual([len(s.members) for s in found], [30, 20])
        self.assertAlmostEqual(found[0].score, 30 / np.sqrt(10))
        self.assertEqual(found[0].stability, 1.0)
        self.assertEqual(len(find_sites(poses, votes, Nearby(), top_k=1)), 1)
        self.assertEqual(find_sites(poses[31:], votes[31:], Nearby()), [])
        for shift in (6, 7):
            overlap = [pose(i, 0 if i < 30 else shift) for i in range(50)]
            self.assertEqual(len(find_sites(overlap, votes, Nearby())), 1)

    def test_frequent_scaffolds_and_repeated_sampling(self):
        poses = [pose(i, 0) for i in range(10)]
        for p in poses:
            p.share = 1 / 8
        self.assertAlmostEqual(weights(poses * 8).sum(), 10 / np.sqrt(2))
        self.assertEqual(find_sites(poses * 8, weights(poses * 8), Nearby()), [])

    def test_box(self):
        poses = [pose(i, 0, scale=5) for i in range(50)] + [pose(51, 80)]
        np.testing.assert_allclose(
            docking_box(poses, np.ones(len(poses))), [7.5, -4, 2, 23, 20, 20]
        )

    def test_pharmacophore_cooccurrence(self):
        poses = [pose(i, 0) for i in range(10)]
        features, query = pharmacophores(poses, weights(poses), Nearby())
        self.assertTrue(all(f.residues == "A:LYS71" for f in features))
        self.assertGreaterEqual(len(query), 2)
        # Distant features seen on different poses of the same parents cannot form a query.
        separated = [pose(i, x, smiles="CO") for i in range(10) for x in (0, 10)]
        features, query = pharmacophores(separated, weights(separated), Nearby())
        self.assertGreaterEqual(len(features), 2)
        self.assertFalse(query)

    def test_single_pocket_baselines(self):
        poses = [pose(i, 0.05 * i) for i in range(20)]
        for method in ("dbscan", "hdbscan"):
            with self.subTest(method=method):
                sites = find_sites(poses, weights(poses), Nearby(), method=method)
                self.assertEqual(len(sites), 1)
