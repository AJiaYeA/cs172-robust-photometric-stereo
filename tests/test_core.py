import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from photometric.diligent import Frame
from photometric.ls import solve_ls
from photometric.metrics import angular_error, error_map, unit_vectors


class CoreTests(unittest.TestCase):
    def test_angles_and_lengths(self):
        a = [[2, 0, 0]] * 3
        b = [[4, 0, 0], [0, 3, 0], [-5, 0, 0]]
        np.testing.assert_array_equal(angular_error(a, b), [0, 90, 180])

    def test_fixed_mask_and_invalid_predictions(self):
        gt, valid = unit_vectors([[0, 0, 0], [np.nan, 1, 0], [1, np.inf, 0],
                                  [0, 0, 1], [1, 0, 0], [1, 0, 0]])
        mask = np.array([True, True, True, False, True, True]) & valid
        pred = np.zeros_like(gt)
        pred[-1] = [0, 0, 1]
        errors = error_map(pred, gt, mask)
        np.testing.assert_array_equal(mask, [False, False, False, False, True, True])
        np.testing.assert_array_equal(np.isfinite(errors), [False] * 5 + [True])
        self.assertEqual(errors[-1], 90)

    def test_lambertian_batch_and_single_pixel(self):
        L, _ = unit_vectors([[1, 0, 1], [0, 1, 1], [-1, 0, 1], [0, -1, 1], [0, 0, 1]])
        g = np.array([[0.3, -0.2, 0.1], [-0.1, 0.2, 0.5]])
        Y = L @ g.T
        estimate = solve_ls(L, Y)
        self.assertEqual(estimate.rank, 3)
        self.assertTrue(estimate.valid.all())
        np.testing.assert_allclose(estimate.g, g, atol=1e-14)
        np.testing.assert_allclose(estimate.normals, unit_vectors(g)[0], atol=1e-14)
        np.testing.assert_allclose(solve_ls(L, Y[:, 1]).g[0], g[1], atol=1e-14)

    def test_degenerate_lights_and_pixels(self):
        for L in (np.eye(3)[:2], np.ones((4, 3)), np.diag([1, 1, 1e-7])):
            failed = solve_ls(L, np.ones(len(L)))
            self.assertFalse(failed.valid.any())
            self.assertTrue(np.isnan(failed.normals).all())
        result = solve_ls(np.eye(3), [[0, np.nan, 1, 1e-13], [0] * 4, [0] * 4])
        np.testing.assert_array_equal(result.valid, [False, False, True, False])
        self.assertTrue(np.isnan(result.g[~result.valid]).all())
        np.testing.assert_array_equal(result.normals[2], [1, 0, 0])

    def test_rgb_order_bit_depth_and_unclipped_calibration(self):
        frame = Frame(1, Path("001.png"), np.array([0, 0, 1]), np.array([0.5, 1.0, 2.0]))
        bgr = np.array([[[1, 32768, 65535]]], dtype=np.uint16)
        with patch("photometric.diligent.SHAPE", (1, 1)), patch("photometric.diligent._png", return_value=bgr):
            np.testing.assert_allclose(frame.corrected_rgb((0, 0)), [2, 32768 / 65535, 1 / 131070])
        with patch("photometric.diligent._png", return_value=np.zeros((512, 612, 3), np.uint8)):
            with self.assertRaisesRegex(ValueError, "RGB16"):
                frame.rgb16()
