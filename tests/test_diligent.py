import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import loadmat

from photometric.diligent import OBJECTS, load_scene
from photometric.ls import solve_ls
from photometric.metrics import error_map, unit_vectors

DATA = Path(__file__).resolve().parents[1] / "data"
PMS = DATA / "pmsData"


@unittest.skipUnless(PMS.is_dir(), "Run scripts/prepare_data.py to enable DiLiGenT checks")
class DiLiGenTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ball = load_scene(PMS, "Ball")
        cls.Y = cls.ball.brightness()
        cls.fit = solve_ls(cls.ball.directions, cls.Y)
        cls.pred = cls.ball.normal_map(cls.fit.normals)

    def test_ball_axes(self):
        for normals in (self.ball.truth, self.pred):
            self.assertGreater(normals[256, 306, 2], 0.95)  # image centre
            self.assertGreater(normals[264, 308, 2], 0.99)  # sphere centre
            self.assertLess(normals[264, 258, 0], -0.5)
            self.assertGreater(normals[264, 358, 0], 0.5)
            self.assertGreater(normals[214, 308, 1], 0.5)
            self.assertLess(normals[314, 308, 1], -0.5)
        self.assertTrue(self.fit.valid.all())
        errors = error_map(self.pred, self.ball.truth, self.ball.eval_mask)
        self.assertAlmostEqual(np.nanmean(errors), 4.28949788, places=7)

    def test_one_pixel_and_nonsequential_lights(self):
        ids = [44, 46, 14, 83, 18]
        subset = load_scene(PMS, "Ball", ids)
        x, y = 308, 264
        column = np.count_nonzero(self.ball.mask.flat[:y * self.ball.mask.shape[1] + x])
        np.testing.assert_array_equal(subset.brightness((x, y))[:, 0], self.Y[np.array(ids) - 1, column])
        for frame, i in zip(subset.frames, ids, strict=True):
            original = self.ball.frames[i - 1]
            self.assertEqual(frame.number, i)
            self.assertEqual(frame.path, original.path)
            np.testing.assert_array_equal(frame.direction, original.direction)
            np.testing.assert_array_equal(frame.intensity, original.intensity)
        fit = solve_ls(self.ball.directions, self.ball.brightness((x, y)))
        np.testing.assert_allclose(fit.normals[0], self.pred[y, x], atol=1e-12)

    def test_invalid_selection(self):
        for ids in ([], [0], [97], [1, 2, 1]):
            with self.assertRaises(ValueError):
                load_scene(PMS, "Ball", ids)
        for pixel in ((0, 0), (-1, 42), (612, 512)):
            with self.assertRaises(ValueError):
                self.ball.brightness(pixel)
        with self.assertRaises(ValueError):
            self.ball.normal_map(self.fit.normals[:1])

    def test_manifest_row_order(self):
        # The real release is already sorted. Swap names in memory to catch a
        # loader that silently sorts the manifest instead of using its rows.
        names = [f.path.name for f in self.ball.frames]
        names[1], names[9] = names[9], names[1]
        with patch.object(Path, "read_text", return_value="\n".join(names)):
            scene = load_scene(PMS, "Ball", [10, 2])
        for frame, row, filename in zip(scene.frames, [10, 2], ["002.png", "010.png"], strict=True):
            self.assertEqual(frame.path.name, filename)
            np.testing.assert_array_equal(frame.direction, self.ball.frames[row - 1].direction)
            np.testing.assert_array_equal(frame.intensity, self.ball.frames[row - 1].intensity)
        names[1] = names[9]
        with patch.object(Path, "read_text", return_value="\n".join(names)):
            with self.assertRaisesRegex(ValueError, "unique"):
                load_scene(PMS, "Ball")

    @unittest.skipUnless((DATA / "estNormalNonLambert").is_dir(), "No official L2 maps")
    def test_released_normals_and_masks(self):
        # sampleCodeEvalNormal/mainNonLembert_boxPlot_perMethod.m, in the same order.
        counts = [15791, 45200, 57721, 41512, 35278, 44864, 26193, 27654, 26421, 57342]
        official, valid_only = [], []
        for name, count in zip(OBJECTS, counts, strict=True):
            scene = load_scene(PMS, name)
            self.assertEqual(scene.mask.sum(), count, name)
            path = DATA / "estNormalNonLambert" / f"{name.lower()}PNG_Normal_l2.mat"
            ref = loadmat(path)["Normal_L2"]
            # The original script dots the raw maps over the entire foreground,
            # so the 73 zero-length GT vectors in Pot2 contribute 90 degrees each.
            gt = loadmat(scene.frames[0].path.parent / "Normal_gt.mat")["Normal_gt"]
            dots = np.sum(gt[scene.mask] * ref[scene.mask], axis=1)
            official.append(np.degrees(np.arccos(np.clip(dots, -1, 1))).mean())
            errors = error_map(ref, scene.truth, scene.eval_mask)
            expected = count - (73 if name == "Pot2" else 0)
            self.assertEqual(scene.eval_mask.sum(), expected, name)
            self.assertEqual(np.isfinite(errors).sum(), expected, name)
            valid_only.append(np.nanmean(errors))
        self.assertAlmostEqual(official[0], 4.10, places=2)
        self.assertAlmostEqual(np.mean(official), 15.39, places=2)
        self.assertAlmostEqual(np.mean(valid_only), 15.37339010, places=7)

    @unittest.skipUnless((DATA / "estNormalNonLambert").is_dir(), "No official L2 maps")
    def test_reproduce_official_preprocessing(self):
        # Reconstruct sampleCodeBaseline/L2_PMS.m for verification only. MATLAB
        # rgb2gray weights and grayscale clipping are not the project's RGB mean.
        weights = np.array([0.298936021293775, 0.587043074451121, 0.114020904255103])
        for name in OBJECTS:
            scene = load_scene(PMS, name)
            L = np.loadtxt(scene.frames[0].path.parent / "light_directions.txt")
            gray = np.stack([f.corrected_rgb(scene.mask) @ weights for f in scene.frames])
            normals, _ = unit_vectors((np.linalg.pinv(L) @ np.clip(gray, 0, 1)).T)
            path = DATA / "estNormalNonLambert" / f"{name.lower()}PNG_Normal_l2.mat"
            ref = loadmat(path)["Normal_L2"][scene.mask]
            np.testing.assert_allclose(normals, ref, rtol=0, atol=1e-11, err_msg=name)
