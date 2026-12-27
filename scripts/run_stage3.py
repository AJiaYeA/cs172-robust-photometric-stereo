"""Stage 3 checks: the 12-light single-pixel example and its diagnostics."""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from photometric.config import load_config
from photometric.ls import REASON_NAMES
from photometric.metrics import angular_error
from photometric.robust import STATUS_NAMES
from photometric.validation import (
    PSFCN_DIRECTIONS,
    PSFCN_IDS,
    SINGLE_PIXEL_NORMAL,
    run_single_pixel,
)

RESULTS = ROOT / "results" / "stage3"
q_names = {"A": "", "B": "0.20", "B_strong": "0.40", "C": "GM-IRLS"}


def main():
    config = load_config()
    q = float(config["methods"]["B"]["q"])
    strong_q = float(config["methods"]["B"]["strong_q"])
    values, results = run_single_pixel(q=q, strong_q=strong_q)
    RESULTS.mkdir(parents=True, exist_ok=True)
    truth = SINGLE_PIXEL_NORMAL[None, :]

    summary_rows = []
    diagnostic_rows = []
    for case, out in results.items():
        fits = {name: PSFCN_DIRECTIONS @ out[name].g[0] for name in out}
        for name, result in out.items():
            error = float(angular_error(result.normals, truth)[0])
            retained = ""
            kept = ""
            if result.selected is not None:
                kept_ids = [int(PSFCN_IDS[i]) for i in np.flatnonzero(result.selected[0])]
                retained = len(kept_ids)
                kept = ";".join(map(str, kept_ids))
            summary_rows.append({
                "case": case,
                "method": name,
                "q": q_names[name],
                "retained": retained,
                "effective_lights": f"{float(result.effective_lights[0]):.8f}",
                "iterations": ("" if result.iterations is None
                               else int(result.iterations[0])),
                "condition": f"{float(result.condition[0]):.8f}",
                "angle_error_deg": f"{error:.10f}",
                "status": STATUS_NAMES[int(result.status[0])],
                "reason": REASON_NAMES[int(result.reason[0])],
                "g_x": f"{float(result.g[0, 0]):.12f}",
                "g_y": f"{float(result.g[0, 1]):.12f}",
                "g_z": f"{float(result.g[0, 2]):.12f}",
                "kept_light_ids": kept,
            })

        for j, light_id in enumerate(PSFCN_IDS):
            row = {
                "case": case,
                "light_id": light_id,
                "lx": f"{PSFCN_DIRECTIONS[j, 0]:.10f}",
                "ly": f"{PSFCN_DIRECTIONS[j, 1]:.10f}",
                "lz": f"{PSFCN_DIRECTIONS[j, 2]:.10f}",
                "measured": f"{values[case][j]:.12f}",
            }
            for name in ("A", "B", "B_strong", "C"):
                result = out[name]
                row[f"{name}_fitted"] = f"{fits[name][j]:.12f}"
                row[f"{name}_residual"] = f"{values[case][j] - fits[name][j]:.12f}"
            row["B_kept"] = int(out["B"].selected[0, j])
            row["B_strong_kept"] = int(out["B_strong"].selected[0, j])
            row["C_weight"] = f"{out['C'].weights[0, j]:.12f}"
            diagnostic_rows.append(row)

    with (RESULTS / "single_pixel_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary_rows)
    with (RESULTS / "single_pixel.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=diagnostic_rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(diagnostic_rows)

    print("case       method    error(deg)  status    reason       iters  eff.lights")
    for row in summary_rows:
        print(f"{row['case']:<10} {row['method']:<9} {row['angle_error_deg']:>10}  "
              f"{row['status']:<9} {row['reason']:<12} {str(row['iterations']):>5}  "
              f"{row['effective_lights']:>10}")
    print(f"Wrote {RESULTS / 'single_pixel.csv'}")
    print(f"Wrote {RESULTS / 'single_pixel_summary.csv'}")


if __name__ == "__main__":
    main()
