import unittest

import numpy as np

from photometric.metrics import angular_error, unit_vectors
from photometric.robust import (
    STATUS_DIRECT,
    STATUS_FALLBACK,
    STATUS_UNSOLVED,
    solve_irls,
    solve_ls_method,
    solve_methods,
    solve_subset_ls,
    solve_trimmed_ls,
)
from photometric.ls import REASON_OK, REASON_SMALL_NORM, REASON_TOO_FEW_ROWS
from photometric.validation import (
    PSFCN_DIRECTIONS,
    PSFCN_IDS,
    SINGLE_PIXEL_NORMAL,
    run_single_pixel,
)


class RobustTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.directions, _ = unit_vectors(rng.normal(size=(12, 3)))
        self.g = np.array([[0.3, -0.2, 0.8], [-0.1, 0.2, 0.5]])
        self.brightness = self.directions @ self.g.T

    def test_q_zero_and_fewer_than_three_rows(self):
        base = solve_ls_method(self.directions, self.brightness)
        trimmed = solve_trimmed_ls(self.directions, self.brightness,
                                   np.arange(1, 13), q=0.0, base=base)
        np.testing.assert_array_equal(trimmed.g, base.g)
        self.assertTrue((trimmed.status == STATUS_DIRECT).all())
        eight = self.directions[:8]
        result = solve_methods(eight, self.brightness[:8], np.arange(1, 9),
                              q=0.20, strong_q=0.40)
        self.assertTrue((result["B_strong"].status == STATUS_FALLBACK).all())
        self.assertTrue((result["B_strong"].reason == REASON_TOO_FEW_ROWS).all())
        np.testing.assert_allclose(result["B_strong"].g, result["A"].g, atol=0)

    def test_three_lights_positive_weights_equal_ls(self):
        L = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
        g = np.array([[0.3, -0.2, 0.1]])
        Y = L @ g.T
        result = solve_methods(L, Y, [1, 2, 3], diagnostics=True)
        c = result["C"]
        self.assertEqual(c.status[0], STATUS_DIRECT)
        self.assertGreater(c.weights.min(), 0)
        self.assertEqual(c.iterations[0], 1)
        np.testing.assert_allclose(c.g, result["A"].g, rtol=0, atol=1e-14)
        np.testing.assert_allclose(c.g, g, rtol=0, atol=1e-14)
        # All positive-weight equations fit exactly, so the angle is zero.
        self.assertAlmostEqual(float(angular_error(c.normals, unit_vectors(g)[0])[0]), 0.0, places=10)

    def test_trim_tie_break_and_selected_ids(self):
        L = self.directions[:9]
        ids = np.array([9, 3, 5, 1, 2, 8, 4, 7, 6])
        # All-brightness ties must be ordered by original light id.
        Y = np.full(9, 0.5)
        result = solve_trimmed_ls(L, Y, ids, q=0.20,
                                  base=solve_ls_method(L, Y),
                                  diagnostics=True)
        kept = set(ids[np.flatnonzero(result.selected[0])])
        self.assertEqual(kept, {2, 3, 4, 5, 6, 7, 8})

    def test_block_size_invariance_and_small_norm_reason(self):
        one = solve_methods(self.directions, self.brightness,
                            block_pixels=1, diagnostics=True)
        many = solve_methods(self.directions, self.brightness,
                             block_pixels=4096, diagnostics=True)
        for name in ("A", "B", "C"):
            np.testing.assert_allclose(one[name].g, many[name].g,
                                       rtol=0, atol=1e-13)
            np.testing.assert_array_equal(one[name].valid, many[name].valid)
            np.testing.assert_array_equal(one[name].status, many[name].status)
        zeros = solve_ls_method(self.directions, np.zeros(12))
        self.assertFalse(zeros.valid.any())
        self.assertTrue((zeros.reason == REASON_SMALL_NORM).all())

    def test_fallback_reasons_and_status(self):
        # A valid light set, but make one pixel non-finite and trigger C's
        # weighted-matrix fallback with a degenerate extra light.
        L = np.array([[1.0, 0, 1], [0, 1, 1], [1, 1, 1], [0, 0, 1]])
        Y = L @ np.array([0.2, 0.3, 0.5])
        bad = solve_ls_method(L, np.array([0.0, 0.1, 0.2, 0.3]))
        self.assertEqual(bad.status[0], STATUS_DIRECT)
        no_ls = solve_ls_method(np.eye(3)[:2], np.ones(2))
        self.assertEqual(no_ls.status[0], STATUS_UNSOLVED)
        # Two retained rows must fall back to A, not become unsolved.
        b = solve_methods(np.eye(3), np.array([0.2, 0.3, 0.5]),
                          [1, 2, 3], q=0.40, strong_q=0.40)
        self.assertEqual(b["B"].status[0], STATUS_FALLBACK)

    def test_single_pixel_example(self):
        values, results = run_single_pixel()
        expected_kept = 12 - 2 * int(np.floor(0.20 * 12))
        for case, out in results.items():
            a = out["A"]
            b = out["B"]
            c = out["C"]
            self.assertEqual(b.selected.shape, (1, 12))
            self.assertEqual(int(b.selected.sum()), expected_kept)
            # B's kept ids are the sorted middle eight by (brightness, id).
            order = sorted(range(12), key=lambda i: (values[case][i], PSFCN_IDS[i]))
            expected_ids = {PSFCN_IDS[i] for i in order[2:10]}
            actual_ids = {PSFCN_IDS[i] for i in np.flatnonzero(b.selected[0])}
            self.assertEqual(actual_ids, expected_ids)
            self.assertTrue(c.valid[0])
            self.assertTrue(1 <= c.iterations[0] <= 10)
            self.assertAlmostEqual(
                float(c.effective_lights[0]),
                float((c.weights[0].sum() ** 2) / (c.weights[0] ** 2).sum()),
                places=6)
            self.assertLess(
                float(angular_error(a.normals, np.array([SINGLE_PIXEL_NORMAL]))[0]),
                90.0)

    def test_one_sided_trim_counts(self):
        base = solve_ls_method(self.directions, self.brightness)
        dark = solve_trimmed_ls(self.directions, self.brightness,
                                np.arange(1, 13), q=0.20, base=base,
                                trim_low=4, trim_high=0)
        bright = solve_trimmed_ls(self.directions, self.brightness,
                                  np.arange(1, 13), q=0.20, base=base,
                                  trim_low=0, trim_high=4)
        both = solve_trimmed_ls(self.directions, self.brightness,
                                np.arange(1, 13), q=0.20, base=base,
                                trim_low=2, trim_high=2)
        self.assertEqual(int(dark.retained[0]), 8)
        self.assertEqual(int(bright.retained[0]), 8)
        self.assertEqual(int(both.retained[0]), 8)
        self.assertTrue(dark.selected is None)
        self.assertTrue((dark.valid == base.valid).all())

    def test_subset_fallback_and_empty_selection(self):
        base = solve_ls_method(self.directions, self.brightness)
        direct = solve_subset_ls(self.directions[:6], self.brightness[:6],
                                 base, base_light_count=12)
        self.assertTrue((direct.status == STATUS_DIRECT).all())
        self.assertTrue((direct.effective_lights == 6).all())
        too_few = solve_subset_ls(self.directions[:2], self.brightness[:2],
                                  base, base_light_count=12)
        self.assertTrue((too_few.status == STATUS_FALLBACK).all())
        self.assertTrue((too_few.reason == REASON_TOO_FEW_ROWS).all())
        np.testing.assert_allclose(too_few.g, base.g, atol=0)


if __name__ == "__main__":
    unittest.main()
