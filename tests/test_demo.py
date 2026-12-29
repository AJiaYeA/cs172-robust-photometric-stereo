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

    def test_demo_controls_and_cases(self):
        from streamlit.testing.v1 import AppTest

        payload = json.loads((ROOT / "results/demo_cases.json").read_text("utf-8"))
        subsets = pd.read_csv(SUBSETS_CSV, dtype={"q": str})
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
        self.assertFalse(app.exception)
        app.sidebar.selectbox[1].select("Cow")
        app.sidebar.selectbox[2].select(12)
        app.radio[0].set_value("B").run()
        self.assertEqual([m.value for m in app.metric[:3]], ["23.9012°", "+2.4336°", "8"])
        app.radio[0].set_value("B_strong").run()
        self.assertEqual(len(app.metric), 6)
        self.assertEqual([m.value for m in app.metric[:3]], ["22.1210°", "+4.2138°", "4"])

        for tag, sign, count in (("improved", 1, 6), ("degraded", -1, 3)):
            self.assertEqual(len(payload[tag]), count)
            for case in payload[tag]:
                name, k, trial = case["object"], case["K"], case["trial"]
                method, q = case["method"], case["q"]
                x, y = case["x"], case["y"]
                label = f"{tag}: {name} K={k} trial={trial} {method} ({x},{y})"
                with self.subTest(case=label):
                    app.sidebar.selectbox[0].select(label).run()
                    self.assertFalse(app.exception)
                    self.assertEqual(app.radio[0].value, method)
                    self.assertEqual(app.slider[0].value, trial)
                    self.assertEqual([w.value for w in app.number_input], [x, y])
                    self.assertEqual(len(app.metric), 6)
                    self.assertEqual(app.metric[1].value, f"{case['delta']:+.4f}°")
                    self.assertGreater(sign * case["delta"], 0)
                    errors = app.dataframe[0].value.iloc[:, 1]
                    err = errors.iloc[["A", "B", "B_strong", "C"].index(method)]
                    self.assertAlmostEqual(err, case["pixel_error"], delta=1e-5)
                    self.assertGreater(sign * (errors.iloc[0] - err), 0)
                    if k == 96:
                        continue
                    self.assertEqual(method, "B_strong" if q == "0.40" else "B")
                    rows = subsets[(subsets.object == name) & (subsets.K == k)
                                   & (subsets.method == "B") & (subsets.q == q)
                                   & (subsets.light_set == "prefix")]
                    values = rows.set_index("trial").delta_vs_ls_deg
                    self.assertAlmostEqual(case["mean_delta"], values.mean())
                    self.assertAlmostEqual(case["delta"], values.loc[trial])
                    same = values[values * sign > 0]
                    self.assertEqual(trial, (same - values.mean()).abs().idxmin())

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