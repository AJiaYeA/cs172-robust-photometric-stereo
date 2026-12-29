"""Build results/demo_cases.json from the stage-5 and stage-6 tables.

Selects improved and degraded (object, K, trial, method) cases and locates the
largest matching change in angular error in each case's error map.
"""

import json
import sys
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
SUBSETS_JSON = ROOT / "results" / "subsets.json"
OUT = ROOT / "results" / "demo_cases.json"

METHOD_KEYS = {"A": "A", "B": "B", "B_strong": "B_strong", "C": "C"}


def light_ids_for(K, trial, design):
    if K == 96:
        return tuple(range(1, 97))
    return tuple(int(v) for v in design["permutations"][trial - 1]["lights"][:K])


def pick_pixel(name, K, trial, method, design, config, tag):
    ids = light_ids_for(K, trial, design)
    scene = load_scene(DATA, name, light_ids=list(ids) if K != 96 else None)
    Y = scene.brightness()
    q = float(config["methods"]["B"]["q"])
    strong_q = float(config["methods"]["B"]["strong_q"])
    irls = irls_options(config)
    results = solve_methods(scene.directions, Y, scene.light_ids, q=q,
                            strong_q=strong_q,
                            block_pixels=int(config["solver"]["block_pixels"]),
                            irls_options=irls)
    truth = scene.truth[scene.mask]
    err_a = angular_error(results["A"].normals, truth)
    err_m = angular_error(results[method].normals, truth)
    common = (scene.eval_mask[scene.mask] & results["A"].valid
              & results[method].direct & np.isfinite(err_a) & np.isfinite(err_m))
    if tag not in ("improved", "degraded"):
        raise ValueError(f"Unknown tag: {tag}")
    score = err_a - err_m if tag == "improved" else err_m - err_a
    candidates = common & (score > 0)
    if not candidates.any():
        raise ValueError(f"No {tag} pixel for {name} K={K} trial={trial} {method}")
    flat = np.argmax(np.where(candidates, score, -np.inf))
    ys, xs = np.where(scene.mask)
    return int(xs[flat]), int(ys[flat]), float(err_m[flat])


def main():
    config = load_config()
    design = json.loads(SUBSETS_JSON.read_text(encoding="utf-8"))
    subsets = pd.read_csv(SUBSETS_CSV, dtype={"q": str}, keep_default_na=False)
    full = pd.read_csv(FULL / "full.csv", dtype={"q": str}, keep_default_na=False)

    improved, degraded = [], []

    # 96 lights: B improves on all ten objects; B_strong degrades on Bear.
    for method in ("B", "B_strong", "C"):
        rows = full[(full["method"] == method)]
        best = rows.loc[rows["delta_vs_ls_deg"].idxmax()]
        improved.append({
            "object": best["object"], "K": 96, "trial": 1,
            "method": method, "q": best["q"],
            "delta": float(best["delta_vs_ls_deg"]),
        })
    bear = full[(full["object"] == "Bear") & (full["method"] == "B_strong")].iloc[0]
    degraded.append({
        "object": "Bear", "K": 96, "trial": 1, "method": "B_strong",
        "q": bear["q"], "delta": float(bear["delta_vs_ls_deg"]),
    })

    # K=6 and K=12: B q=0.20 / q=0.40 mixed by object.
    for K in (6, 12):
        rows = subsets[(subsets["K"] == K) & (subsets["light_set"] == "prefix")
                       & (subsets["method"] == "B")]
        for q in ("0.20", "0.40"):
            sub = rows[rows["q"] == q]
            if sub.empty:
                continue
            by_obj = sub.groupby("object")["delta_vs_ls_deg"].mean().sort_values()
            method = "B_strong" if q == "0.40" else "B"
            for obj, sign, cases in ((by_obj.index[0], -1, degraded),
                                     (by_obj.index[-1], 1, improved)):
                mean = by_obj.loc[obj]
                if sign * mean <= 0:
                    continue
                matching = sub[(sub["object"] == obj) & (sub["delta_vs_ls_deg"] * sign > 0)]
                idx = (matching["delta_vs_ls_deg"] - mean).abs().idxmin()
                row = matching.loc[idx]
                cases.append({
                    "object": obj, "K": K, "trial": int(row["trial"]),
                    "method": method, "q": q, "delta": float(row["delta_vs_ls_deg"]),
                    "mean_delta": float(mean),
                })

    def finalize(items, tag):
        output = []
        seen = set()
        for item in items:
            key = (item["object"], item["K"], item["trial"], item["method"], item["q"])
            if key in seen:
                continue
            seen.add(key)
            x, y, err = pick_pixel(item["object"], item["K"], item["trial"],
                                   item["method"], design, config, tag)
            output.append({**item, "x": x, "y": y, "pixel_error": err})
        return output

    payload = {
        "note": "Pixels maximize the indicated angular error change vs LS among direct estimates.",
        "improved": finalize(improved, "improved"),
        "degraded": finalize(degraded, "degraded"),
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(f"Wrote {OUT}")
    print(f"improved={len(payload['improved'])} degraded={len(payload['degraded'])}")


if __name__ == "__main__":
    main()