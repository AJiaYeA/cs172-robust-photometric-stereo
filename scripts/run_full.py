"""Stage 5: all 96 lights on the ten DiLiGenT objects."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import TwoSlopeNorm

from photometric.config import irls_options, load_config
from photometric.diligent import OBJECTS, load_scene
from photometric.metrics import angular_error
from photometric.robust import (
    solve_methods,
    solve_trimmed_ls,
)
from photometric.plots import ERROR_LIMIT

DATA = ROOT / "data" / "pmsData"
RESULTS = ROOT / "results" / "full"
METHODS = ("A", "B", "B_strong", "C")
Q_LABEL = {"A": "", "B": "0.20", "B_strong": "0.40", "C": "GM-IRLS"}
METHOD_TITLE = {
    "A": "A · LS",
    "B": "B · trim q=0.20",
    "B_strong": "B · trim q=0.40",
    "C": "C · GM-IRLS",
}


def fmt(value):
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        return "" if np.isnan(value) else f"{float(value):.8f}"
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def write_csv(path, rows):
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: fmt(value) for key, value in row.items()})


def errors_for(results, truth):
    return {name: angular_error(result.normals, truth)
            for name, result in results.items()}


def make_rows(name, light_set, lights, foreground, truth, eval_mask, results, errors):
    common = eval_mask & results["A"].valid
    eval_pixels = int(eval_mask.sum())
    ls_mae = float(np.nanmean(errors["A"][common])) if common.any() else np.nan
    rows = []
    for method in METHODS:
        result = results[method]
        scored = common & result.valid
        direct = scored & result.direct
        fallback = scored & result.fallback
        mae = float(np.nanmean(errors[method][scored])) if scored.any() else np.nan
        delta = ls_mae - mae if np.isfinite(mae) else np.nan
        rows.append({
            "object": name,
            "light_set": light_set,
            "lights": int(lights),
            "foreground": int(foreground),
            "eval_pixels": eval_pixels,
            "method": method,
            "q": Q_LABEL[method],
            "scored": int(scored.sum()),
            "coverage": float(scored.sum() / eval_pixels) if eval_pixels else np.nan,
            "unsolved": int(eval_pixels - scored.sum()),
            "direct": int(direct.sum()),
            "fallback": int(fallback.sum()),
            "direct_rate": float(direct.sum() / scored.sum()) if scored.any() else np.nan,
            "fallback_rate": float(fallback.sum() / scored.sum()) if scored.any() else np.nan,
            "mae_deg": mae,
            "delta_vs_ls_deg": delta,
            "retained_lights": (int(result.retained[0])
                                 if result.retained is not None else ""),
            "effective_lights_mean": (float(np.nanmean(result.effective_lights[scored]))
                                       if scored.any() else np.nan),
            "condition_mean": (float(np.nanmean(result.condition[scored]))
                              if scored.any() else np.nan),
            "condition_max": (float(np.nanmax(result.condition[scored]))
                              if scored.any() else np.nan),
            "min_singular_mean": (float(np.nanmean(result.min_singular[scored]))
                                  if scored.any() else np.nan),
            "failed": int(scored.sum() == 0),
        })
    return rows, common, ls_mae


def normal_rgb(normals, mask):
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    valid = mask & np.isfinite(normals).all(axis=-1)
    rgb[valid] = np.rint(
        255 * np.clip((normals[valid] + 1.0) / 2.0, 0.0, 1.0)).astype(np.uint8)
    return rgb


def error_map_image(values, foreground, common):
    image = np.full(foreground.shape, np.nan)
    image[foreground] = np.where(common, values, np.nan)
    return image


def save_overview(scene, name, results, errors, common, ls_mae, rows, folder):
    folder.mkdir(parents=True, exist_ok=True)
    mask = scene.mask
    common_image = np.zeros(mask.shape, dtype=bool)
    common_image[mask] = common
    photo = scene.frames[0].rgb16().astype(np.float64) / 65535.0
    photo = np.rint(255 * np.clip(photo, 0, 1) ** (1 / 2.2)).astype(np.uint8)
    y, x = np.where(mask)
    crop = np.s_[max(int(y.min()) - 12, 0):int(y.max()) + 13,
                 max(int(x.min()) - 12, 0):int(x.max()) + 13]

    fig = plt.figure(figsize=(20, 11), constrained_layout=True)
    grid = fig.add_gridspec(3, 6, width_ratios=[1, 1, 1, 1, 1, 0.06])
    axes = [[fig.add_subplot(grid[row, col]) for col in range(6)] for row in range(3)]
    for row in range(3):
        for col in range(6):
            axes[row][col].set_axis_off()

    # Row 1: known normal and the four estimates.
    axes[0][0].imshow(normal_rgb(scene.truth, scene.eval_mask)[crop])
    axes[0][0].set_title("Ground truth", fontsize=10)
    for col, method in enumerate(METHODS, start=1):
        axes[0][col].imshow(normal_rgb(scene.normal_map(results[method].normals),
                                       common_image)[crop])
        axes[0][col].set_title(METHOD_TITLE[method], fontsize=10)

    # Row 2: one input photo and four angular-error maps.
    axes[1][0].imshow(photo[crop])
    axes[1][0].set_title(f"Input · {scene.frames[0].path.name}", fontsize=10)
    error_mesh = None
    for col, method in enumerate(METHODS, start=1):
        image = error_map_image(errors[method], mask, common)[crop]
        error_mesh = axes[1][col].imshow(image, cmap=colormaps["viridis"],
                                         vmin=0, vmax=ERROR_LIMIT)
        axes[1][col].set_title(f"Error · {method}", fontsize=10)
    fig.colorbar(error_mesh, cax=axes[1][5], label="Angular error (deg)")

    # Row 3: pixelwise improvement, central zero.
    improvement_mesh = None
    for col, method in enumerate(("B", "B_strong", "C")):
        difference = errors["A"] - errors[method]
        image = error_map_image(difference, mask, common)[crop]
        improvement_mesh = axes[2][col].imshow(
            image, cmap="coolwarm", norm=TwoSlopeNorm(vmin=-ERROR_LIMIT, vcenter=0,
                                                       vmax=ERROR_LIMIT))
        axes[2][col].set_title(f"Improvement · {METHOD_TITLE[method]}", fontsize=10)
    fig.colorbar(improvement_mesh, cax=axes[2][5],
                 label="LS error − method error (deg); positive = better")

    summary = [f"{name} · {len(scene.frames)} lights · {int(common.sum()):,} evaluated pixels",
               f"A  {ls_mae:.4f}°"]
    for method in ("B", "B_strong", "C"):
        row = next(row for row in rows if row["method"] == method)
        summary.append(f"{method}  {row['mae_deg']:.4f}°  (Δ {row['delta_vs_ls_deg']:+.4f}°)")
    summary.append("Normals: (n + 1) / 2. Error maps: 0–15°. Improvement: ±15°.")
    axes[2][3].text(0.02, 0.98, "\n".join(summary), va="top", ha="left",
                    fontsize=10, color="#203040")
    fig.suptitle(f"DiLiGenT / {name} · 96 lights", fontsize=16, weight="bold")
    fig.savefig(folder / "overview.png", dpi=150)
    plt.close(fig)


def delete_variants(name, scene, brightness, results, q, eval_p, truth):
    base = results["A"]
    K = brightness.shape[0]
    b = int(np.floor(q * K))
    common = eval_p & base.valid
    rows = []
    ls_errors = angular_error(base.normals, truth)
    ls_mae = float(np.nanmean(ls_errors[common])) if common.any() else np.nan
    specs = [
        ("A", "none", 0, 0, base),
        ("B", "darkest_2b", 2 * b, 0,
         solve_trimmed_ls(scene.directions, brightness, scene.light_ids, q,
                          base, trim_low=2 * b, trim_high=0)),
        ("B", "brightest_2b", 0, 2 * b,
         solve_trimmed_ls(scene.directions, brightness, scene.light_ids, q,
                          base, trim_low=0, trim_high=2 * b)),
        ("B", "both_ends_b", b, b,
         solve_trimmed_ls(scene.directions, brightness, scene.light_ids, q,
                          base, trim_low=b, trim_high=b)),
    ]
    for method, variant, low, high, result in specs:
        errors = angular_error(result.normals, truth)
        scored = common & result.valid
        mae = float(np.nanmean(errors[scored])) if scored.any() else np.nan
        rows.append({
            "object": name,
            "variant": variant,
            "method": method,
            "trim_low": low,
            "trim_high": high,
            "retained": K - low - high,
            "scored": int(scored.sum()),
            "mae_deg": mae,
            "delta_vs_ls_deg": ls_mae - mae if np.isfinite(mae) else np.nan,
            "fallback_rate": (float(result.fallback[scored].mean())
                              if scored.any() else np.nan),
        })
    return rows


def direct_rows(name, lights, truth, eval_p, results):
    masks = eval_p & results["A"].direct & results["B"].direct & results["C"].direct
    rows = []
    if not masks.any():
        return [{
            "object": name, "lights": lights, "pixels_all_direct": 0,
            "mae_A_deg": np.nan, "mae_B_deg": np.nan, "mae_C_deg": np.nan,
            "delta_B_deg": np.nan, "delta_C_deg": np.nan,
        }]
    values = {}
    for method in ("A", "B", "C"):
        errors = angular_error(results[method].normals, truth)
        values[method] = float(np.nanmean(errors[masks]))
    rows.append({
        "object": name,
        "lights": lights,
        "pixels_all_direct": int(masks.sum()),
        "mae_A_deg": values["A"],
        "mae_B_deg": values["B"],
        "mae_C_deg": values["C"],
        "delta_B_deg": values["A"] - values["B"],
        "delta_C_deg": values["A"] - values["C"],
    })
    return rows


def plot_object_summary(full_rows):
    objects = list(OBJECTS)
    colors = {"A": "#4c566a", "B": "#5e81ac", "B_strong": "#88c0d0", "C": "#bf616a"}
    fig, axes = plt.subplots(2, 1, figsize=(15, 8.5), constrained_layout=True)
    x = np.arange(len(objects))
    width = 0.2
    lookup = {(row["object"], row["method"]): row["mae_deg"] for row in full_rows}
    for offset, method in enumerate(METHODS):
        axes[0].bar(x + (offset - 1.5) * width,
                    [lookup[(name, method)] for name in objects],
                    width, label=METHOD_TITLE[method], color=colors[method])
    axes[0].set_xticks(x, objects)
    axes[0].set_ylabel("mean angular error (deg)")
    axes[0].set_title("96-light normal accuracy")
    axes[0].legend(ncol=4)
    axes[0].grid(True, axis="y", alpha=0.25)
    delta_lookup = {(row["object"], row["method"]): row["delta_vs_ls_deg"]
                    for row in full_rows}
    for offset, method in enumerate(("B", "B_strong", "C")):
        axes[1].bar(x + (offset - 1.0) * 0.25,
                    [delta_lookup[(name, method)] for name in objects],
                    0.25, label=METHOD_TITLE[method], color=colors[method])
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xticks(x, objects)
    axes[1].set_ylabel("Δ = LS − method (deg)")
    axes[1].set_title("Positive Δ is recovered accuracy")
    axes[1].legend(ncol=3)
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.savefig(RESULTS / "objects_summary.png", dpi=150)
    plt.close(fig)


def plot_delete_summary(delete_rows):
    variants = ("darkest_2b", "brightest_2b", "both_ends_b")
    labels = ("drop darkest 2b", "drop brightest 2b", "drop b from both ends")
    means = []
    for variant in variants:
        values = [row["delta_vs_ls_deg"] for row in delete_rows if row["variant"] == variant]
        means.append(float(np.nanmean(values)))
    fig, ax = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
    ax.bar(labels, means, color=("#5e81ac", "#88c0d0", "#bf616a"))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("mean Δ across objects (deg)")
    ax.set_title("Same total deletion (2b lights), different tails")
    ax.grid(True, axis="y", alpha=0.25)
    fig.savefig(RESULTS / "delete_variants.png", dpi=150)
    plt.close(fig)


def summarize(full_rows):
    summary = []
    for method in METHODS:
        rows = [row for row in full_rows if row["method"] == method and not row["failed"]]
        if not rows:
            continue
        maes = np.array([row["mae_deg"] for row in rows], dtype=np.float64)
        deltas = np.array([row["delta_vs_ls_deg"] for row in rows], dtype=np.float64)
        summary.append({
            "method": method,
            "objects_used": len(rows),
            "failed_objects": 10 - len(rows),
            "mae_mean_deg": float(maes.mean()),
            "mae_min_deg": float(maes.min()),
            "mae_max_deg": float(maes.max()),
            "mean_delta_vs_ls_deg": float(np.nanmean(deltas)),
            "median_delta_vs_ls_deg": float(np.nanmedian(deltas)),
            "min_delta_vs_ls_deg": float(np.nanmin(deltas)),
            "max_delta_vs_ls_deg": float(np.nanmax(deltas)),
            "coverage_mean": float(np.mean([row["coverage"] for row in rows])),
            "direct_rate_mean": float(np.mean([row["direct_rate"] for row in rows])),
            "fallback_rate_mean": float(np.mean([row["fallback_rate"] for row in rows])),
            "effective_lights_mean": float(np.mean([row["effective_lights_mean"] for row in rows])),
        })
    return summary


def main():
    config = load_config()
    q = float(config["methods"]["B"]["q"])
    strong_q = float(config["methods"]["B"]["strong_q"])
    block = int(config["solver"]["block_pixels"])
    irls = irls_options(config)
    RESULTS.mkdir(parents=True, exist_ok=True)

    full_rows = []
    direct = []
    delete = []
    bear_sensitivity = []
    for name in OBJECTS:
        scene = load_scene(DATA, name)
        brightness = scene.brightness()
        truth = scene.truth[scene.mask]
        eval_p = scene.eval_mask[scene.mask]
        results = solve_methods(
            scene.directions, brightness, scene.light_ids, q=q, strong_q=strong_q,
            block_pixels=block, irls_options=irls,
        )
        errors = errors_for(results, truth)
        rows, common, ls_mae = make_rows(
            name, "all_96", len(scene.frames), int(scene.mask.sum()),
            truth, eval_p, results, errors)
        full_rows.extend(rows)
        direct.extend(direct_rows(name, len(scene.frames), truth, eval_p, results))
        delete.extend(delete_variants(name, scene, brightness, results, q, eval_p, truth))
        # Cache A on the 96-light set for stage 6's random-retain fallback.
        cache = RESULTS / name.lower() / "A_96.npz"
        cache.parent.mkdir(parents=True, exist_ok=True)
        a = results["A"]
        np.savez_compressed(
            cache, g=a.g, normals=a.normals, valid=a.valid, direct=a.direct,
            fallback=a.fallback, reason=a.reason, condition=a.condition,
            min_singular=a.min_singular, effective_lights=a.effective_lights,
            status=a.status, rank=a.rank,
        )

        if name == "Bear":
            for label, indices in (("frames_1_20", slice(0, 20)),
                                   ("frames_21_96", slice(20, 96))):
                sub_results = solve_methods(
                    scene.directions[indices], brightness[indices],
                    scene.light_ids[indices], q=q, strong_q=strong_q,
                    block_pixels=block, irls_options=irls)
                sub_errors = errors_for(sub_results, truth)
                sub_rows, _, _ = make_rows(
                    name, label, len(scene.light_ids[indices]), int(scene.mask.sum()),
                    truth, eval_p, sub_results, sub_errors)
                bear_sensitivity.extend(sub_rows)
            # Keep the all-96 rows in the same sensitivity table for comparison.
            bear_sensitivity.extend(rows)

        save_overview(scene, name, results, errors, common, ls_mae, rows, RESULTS / name.lower())
        print(f"{name:<8} " + "  ".join(
            f"{row['method']}={row['mae_deg']:.4f}" for row in rows), flush=True)

    write_csv(RESULTS / "full.csv", full_rows)
    write_csv(RESULTS / "full_direct.csv", direct)
    write_csv(RESULTS / "full_delete_variants.csv", delete)
    write_csv(RESULTS / "full_bear_sensitivity.csv", bear_sensitivity)
    summary = summarize(full_rows)
    write_csv(RESULTS / "full_summary.csv", summary)
    plot_object_summary(full_rows)
    plot_delete_summary(delete)
    (RESULTS / "summary.json").write_text(
        json.dumps({
            "q": q, "strong_q": strong_q, "objects": list(OBJECTS),
            "summary": summary,
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Wrote", RESULTS / "full.csv")
    for row in summary:
        print(f"{row['method']:<9} mean={row['mae_mean_deg']:.4f}°  "
              f"Δ={row['mean_delta_vs_ls_deg']:+.4f}°")


if __name__ == "__main__":
    main()
