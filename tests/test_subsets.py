import unittest

import numpy as np

from photometric.metrics import unit_vectors
from photometric.subset_design import (
    dispersed_ids,
    geometry,
    k12_groups,
    make_permutations,
    make_random_retain,
    nearest_ids,
)


class SubsetDesignTests(unittest.TestCase):
    def test_permutations_are_deterministic(self):
        first = make_permutations(trials=3, seed=172)
        second = make_permutations(trials=3, seed=172)
        for one, two in zip(first, second, strict=True):
            np.testing.assert_array_equal(one, two)
            self.assertEqual(sorted(one.tolist()), list(range(1, 97)))
        self.assertFalse(np.array_equal(first[0], first[1]))

    def test_random_retain_counts_and_membership(self):
        permutations = make_permutations(trials=2, seed=172)
        sizes = [72, 36, 24, 12, 8, 6, 3]
        samples = make_random_retain(permutations, sizes, (0.2, 0.4), seed=1720)
        self.assertEqual(len(samples), 2 * (len(sizes) + 1) * 2)
        for sample in samples:
            K = sample["K"]
            q = sample["q"]
            trim = int(np.floor(q * K))
            self.assertEqual(sample["count"], K - 2 * trim)
            current = set(permutations[sample["trial"] - 1][:K].tolist())
            selected = set(sample["lights"])
            self.assertEqual(len(selected), sample["count"])
            self.assertTrue(selected.issubset(current))
        # R(q=0.40) at K=3 leaves one light, exactly the B boundary case.
        one = next(sample for sample in samples
                   if sample["trial"] == 1 and sample["K"] == 3
                   and sample["q"] == 0.4)
        self.assertEqual(one["count"], 1)

    def test_k12_groups_include_start_and_are_ordered_by_goal(self):
        rng = np.random.default_rng(9)
        directions, _ = unit_vectors(rng.normal(size=(96, 3)))
        permutation = make_permutations(trials=1, seed=172)[0]
        groups = k12_groups(directions, permutation)
        start = int(permutation[0])
        for name, ids in groups.items():
            self.assertEqual(len(ids), 12)
            self.assertIn(start, ids)
            self.assertEqual(len(set(ids)), 12)
        self.assertEqual(groups["random"], [int(v) for v in permutation[:12]])
        nearest = geometry(directions, groups["concentrated"])
        random = geometry(directions, groups["random"])
        dispersed = geometry(directions, groups["dispersed"])
        self.assertLessEqual(nearest["mean_pair_angle_deg"], random["mean_pair_angle_deg"] + 1e-9)
        self.assertGreaterEqual(dispersed["min_pair_angle_deg"], random["min_pair_angle_deg"] - 1e-9)
        # The helper functions keep the requested start as well.
        self.assertEqual(nearest_ids(directions, start, count=5)[0], start)
        self.assertEqual(dispersed_ids(directions, start, count=5)[0], start)


if __name__ == "__main__":
    unittest.main()
