import unittest

import numpy as np
from scipy.spatial.distance import cdist, pdist

from kagiichi.regions import find_regions


def cube(*, open_top):
    points = np.indices((13, 13, 13)).reshape(3, -1).T - 6
    walls = points[np.max(abs(points), axis=1) == 6]
    return walls[walls[:, 2] < 6] if open_top else walls


class RegionTests(unittest.TestCase):
    def test_open_pockets_lead_and_returned_regions_are_diverse(self):
        cup = cube(open_top=True)
        atoms = np.vstack([cup, cup + np.array([24, 0, 0])])
        centers = find_regions(atoms)
        self.assertEqual(centers.shape, (6, 3))
        # Both cups outrank the flat outer surfaces. Ties break in coordinate order.
        np.testing.assert_allclose(centers[:2], [[0, 0, 0], [24, 0, 0]], atol=1)
        np.testing.assert_array_equal(find_regions(atoms, 2), centers[:2])
        self.assertGreaterEqual(pdist(centers).min(), 9)
        nearest = cdist(centers, atoms).min(axis=1)
        self.assertTrue(np.all((nearest >= 3.5) & (nearest <= 6)))

    def test_sealed_void_is_excluded(self):
        centers = find_regions(cube(open_top=False))
        self.assertTrue(np.all(np.max(abs(centers), axis=1) > 6))

    def test_coordinates_follow_translation_and_ignore_atom_order(self):
        atoms = cube(open_top=True).astype(float)
        offset = np.array([102.081, -33.361, 11.181])
        shifted = np.random.default_rng(777).permutation(atoms) + offset
        np.testing.assert_allclose(find_regions(shifted), find_regions(atoms) + offset)

    def test_small_receptor_does_not_repeat_centers(self):
        centers = find_regions(np.zeros((1, 3)), count=20)
        self.assertGreaterEqual(len(centers), 1)
        self.assertLess(len(centers), 20)
        self.assertTrue(np.all(pdist(centers) >= 9))

    def test_invalid_input_or_excessive_grid(self):
        for atoms in (np.empty((0, 3)), np.ones((1, 2)), [[0, np.inf, 0]], [[0, 0, np.nan]]):
            with self.subTest(atoms=atoms), self.assertRaisesRegex(ValueError, "coordinates"):
                find_regions(atoms)
        for count in (0, -1, 1.5, True):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "count"):
                find_regions(np.zeros((1, 3)), count)
        with self.assertRaisesRegex(ValueError, "too large"):
            find_regions(np.array([[0, 0, 0], [1_000_000, 1_000_000, 1_000_000]]))
