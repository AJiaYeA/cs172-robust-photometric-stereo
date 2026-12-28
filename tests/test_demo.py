"""Light consistency checks for the stage-7 demo data path."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from photometric.config import irls_options, load_config
from photometric.diligent import load_scene
from photometric.metrics import angular_error
from photometric.robust import solve_methods

DATA = ROOT / "data" / "pmsData"
FULL = ROOT / "results" / "full"
SUBSETS = ROOT / "results" / "subsets"
SUBSETS_CSV = ROOT / "results" / "subsets.csv"


class DemoConsistency(unittest.TestCase):
    def test_single_pixel_matches_cached_a(self):
        config = load_config()
        scene = load_scene(DATA, "Ball")
        cached = np.load(FULL / "ball" / "A_96.npz")
        x, y = 308, 264
        Y = scene.brightness(pixel=(x, y))
        result = solve_methods(scene.directions, Y, scene.light_ids,
                               q=float(config["methods"]["B"]["q"]),
                               strong_q=float(config["methods"]["B"]["strong_q"]),
                               irls_options=irls_options(config))["A"]
        col = int(np.flatnonzero(scene.mask.ravel())[0])  # placeholder overwritten below
        ys, xs = np.where(scene.mask)
        col = int(np.flatnonzero((xs == x) & (ys == y))[0])
        truth = scene.truth[y, x][None, :]
        err_pixel = float(angular_error(result.normals, truth)[0])
        err_cached = float(angular_error(cached["normals"][col:col + 1], truth)[0])
        self.assertAlmostEqual(err_pixel, err_cached, delta=1e-6)

    def test_demo_cases_are_in_foreground(self):
        cases_path = ROOT / "results" / "demo_cases.json"
        if not cases_path.is_file():
            self.skipTest("run scripts/run_demo_cases.py first")
        payload = json.loads(cases_path.read_text(encoding="utf-8"))
        for tag in ("improved", "degraded"):
            for case in payload.get(tag, []):
                scene = load_scene(DATA, case["object"])
                self.assertTrue(scene.mask[case["y"], case["x"]],
                                f"{tag} pixel not in foreground: {case}")

    def test_summary_matches_full_for_96(self):
        full_summary = pd.read_csv(FULL / "full_summary.csv")
        subsets_summary = pd.read_csv(SUBSETS / "subsets_summary.csv")
        for _, row in full_summary.iterrows():
            method = row["method"]
            if method == "B_strong":
                continue  # subsets_summary uses q=0.40 under method B
            sub = subsets_summary[(subsets_summary["K"] == 96)
                                  & (subsets_summary["method"] == method)]
            self.assertFalse(sub.empty)
            self.assertAlmostEqual(float(sub["mae_mean_deg"].iloc[0]),
                                   float(row["mae_mean_deg"]), delta=1e-6)


if __name__ == "__main__":
    unittest.main()