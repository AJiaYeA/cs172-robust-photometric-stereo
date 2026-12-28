"""Run the 96-light baseline or trace one foreground pixel to its source images."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from photometric.diligent import OBJECTS, load_scene
from photometric.ls import solve_ls
from photometric.metrics import error_map

DATA = ROOT / "data"
RESULTS = ROOT / "results" / "ls"


def trace_pixel(name, x, y, light_ids=None):
    scene = load_scene(DATA / "pmsData", name, light_ids)
    values = scene.brightness(pixel=(x, y))
    estimate = solve_ls(scene.directions, values)
    fitted = scene.directions @ estimate.g[0]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("light_id", "file", "lx", "ly", "lz", "E_r", "E_g", "E_b",
                     "brightness", "fitted", "residual"))
    for frame, measured, fit in zip(scene.frames, values[:, 0], fitted, strict=True):
        writer.writerow((frame.number, frame.path.name, *frame.direction, *frame.intensity,
                         measured, fit, measured - fit))
    if not estimate.valid[0]:
        print("No valid LS normal for this selection. Fitted values are unavailable.", file=sys.stderr)


def run_baseline():
    from photometric.plots import save_ball

    rows, means = [], []
    for name in OBJECTS:
        scene = load_scene(DATA / "pmsData", name)
        estimate = solve_ls(scene.directions, scene.brightness())
        prediction = scene.normal_map(estimate.normals)
        errors = error_map(prediction, scene.truth, scene.eval_mask)
        scored = int(np.isfinite(errors).sum())
        if not scored:
            raise ValueError(f"{name}: no valid pixels for evaluation")
        mae = np.nanmean(errors)
        means.append(mae)

        # The released normals are for an independent check, never part of the fit.
        ref = DATA / "estNormalNonLambert" / f"{name.lower()}PNG_Normal_l2.mat"
        official = ""
        if ref.is_file():
            baseline = loadmat(ref, variable_names=["Normal_L2"])["Normal_L2"]
            official = f"{np.nanmean(error_map(baseline, scene.truth, scene.eval_mask)):.8f}"
        rows.append(dict(
            object=name, lights=len(scene.frames), foreground=int(scene.mask.sum()),
            eval_pixels=int(scene.eval_mask.sum()), solved=int(estimate.valid.sum()),
            scored=scored, coverage=f"{scored / scene.eval_mask.sum():.8f}",
            rank=estimate.rank, condition=f"{estimate.condition:.8f}",
            mae_deg=f"{mae:.8f}", official_l2_valid_deg=official,
        ))
        print(f"{name:<8}  {scored:>5}/{scene.eval_mask.sum()} pixels  {mae:8.4f} deg", flush=True)
        if name == "Ball":
            folder = RESULTS / "ball"
            folder.mkdir(parents=True, exist_ok=True)
            save_ball(folder, scene, prediction, errors)

    with (RESULTS / "metrics.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Object mean: {np.mean(means):.4f} deg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    pixel = parser.add_subparsers(dest="command").add_parser("pixel", help="Print per-light CSV")
    pixel.add_argument("object", choices=OBJECTS)
    pixel.add_argument("x", type=int, help="zero-based column")
    pixel.add_argument("y", type=int, help="zero-based row")
    pixel.add_argument("--lights", nargs="+", type=int, help="one-based light numbers, in order")
    args = parser.parse_args()
    if args.command == "pixel":
        try:
            trace_pixel(args.object, args.x, args.y, args.lights)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        run_baseline()


if __name__ == "__main__":
    main()
