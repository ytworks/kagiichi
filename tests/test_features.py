"""Check that the exported kagiana geometry has same-pose support."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from kagiichi.features import pharmacophores


def query_for(rows, votes=None):
    """Lay out the feature points of each synthetic pose on the x axis."""
    poses = [
        SimpleNamespace(mol=i, parent=parent, scaffold=parent) for i, (parent, _) in enumerate(rows)
    ]
    points = [[(family, np.array([x, 0.0, 0.0])) for family, x in row] for _, row in rows]
    weights = np.ones(len(rows)) if votes is None else np.asarray(votes)
    with patch("kagiichi.features.feature_points", side_effect=points.__getitem__):
        _, query = pharmacophores(poses, weights, SimpleNamespace(near=lambda _: set()))
    return [(feature.family, float(np.round(feature.center[0], 3))) for feature in query]


class QueryGeometryTests(unittest.TestCase):
    def test_five_short_and_four_long_pairs_have_only_four_matching_parents(self):
        rows = [
            (i, [("Acceptor", -distance / 2), ("Donor", distance / 2)])
            for i, distance in enumerate([3.2] * 5 + [5.2] * 4)
        ]
        self.assertEqual(query_for(rows), [])
        self.assertEqual(query_for(rows * 2), [])
        # With more weight on short distances, the long poses exceed the upper bound.
        mostly_long = [*rows[5:], (9, rows[-1][1]), *rows[:4]]
        self.assertEqual(query_for(mostly_long, [0.2] * 5 + [1] * 4), [])

    def test_distance_interval_uses_the_rounded_exported_centers(self):
        # Raw gap 4.5001 supports all nine. Rounding both centers makes it
        # 4.501, excluding the five observations at 4.0002.
        rows = [
            (i, [("Acceptor", 0.00045), ("Donor", 0.00045 + distance)])
            for i, distance in enumerate([4.0002] * 5 + [5.124975] * 4)
        ]
        self.assertEqual(query_for(rows), [])

    def test_rank_uses_matching_parents_instead_of_raw_cooccurrence(self):
        rows = [
            (i, [("Acceptor", -distance / 2), ("Donor", distance / 2)])
            for i, distance in enumerate([3.2] * 4 + [5.2] * 5)
        ]
        self.assertEqual(len(query_for(rows)), 2)
        alternative = [("Aromatic", 0.0), ("Hydrophobe", 4.0)]
        rows.extend((i, alternative) for i in range(9, 15))
        self.assertEqual(query_for(rows), alternative)

    def test_triple_needs_a_consistent_choice_of_the_middle_point(self):
        # Both donor positions fall into one cluster. The +0.6 point passes
        # only the left distance, the -0.6 point only the right distance.
        row = [("Acceptor", -3.0), ("Donor", -0.6), ("Donor", 0.6), ("Hydrophobe", 3.0)]
        self.assertEqual(
            query_for([(i, row) for i in range(5)]), [("Acceptor", -3.0), ("Donor", 0.0)]
        )
        consistent = [*row, ("Donor", 0.0)]
        self.assertEqual(
            query_for([(i, consistent) for i in range(5)]),
            [("Acceptor", -3.0), ("Donor", 0.0), ("Hydrophobe", 3.0)],
        )

    def test_separate_poses_cannot_supply_a_triple(self):
        row = [("Acceptor", -3.0), ("Donor", 0.0), ("Hydrophobe", 3.0)]
        poses = [(i, row[:j] + row[j + 1 :]) for i in range(5) for j in range(3)]
        self.assertEqual(query_for(poses), [("Acceptor", -3.0), ("Donor", 0.0)])
