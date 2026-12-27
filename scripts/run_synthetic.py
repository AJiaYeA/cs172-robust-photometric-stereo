"""Stage 4: render a known sphere and measure shadow/highlight effects."""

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

from photometric.config import irls_options, load_config
from photometric.metrics import angular_error
from photometric.robust import (
    solve_irls,
    solve_ls_method,
    solve_methods,
    solve_trimmed_ls,
)
from photometric.synthetic import (
    light_counts,
    make_sphere,
    read_directions,
    sampled_noise,
)

RESULTS = ROOT / "results" / "synthetic"
ERROR_LIMIT = 15.0
CMAP = colormaps["viridis"]


def _fmt(value):
    return "" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{value:.8f}"


def _map(values, mask):
    image = np.full(mask.shape, np.nan)
    image[mask] = values
    return image


def _normal_rgb(normals):
    return np.clip((normals + 1.0) / 2.0, 0.0, 1.0)


def _affected_region(group, masks):
    if group == "occlusion":
        return masks["occlusion_mask"].any(axis=0)
    if group == "specular":
        return masks["specular_mask"].any(axis=0)
    if group == "both":
        return (masks["occlusion_mask"] | masks["specular_mask"]).any(axis=0)
    return None


def evaluate(sphere, groups, masks, config):
    q = float(config["methods"]["B"]["q"])
    strong_q = float(config["methods"]["B"]["strong_q"])
    block = int(config["solver"]["block_pixels"])
    irls = irls_options(config)
    ids = np.arange(1, len(sphere.directions) + 1)
    noise = sampled_noise(groups["diffuse"].shape, config["synthetic"]["noise_sigma"],
                          config["synthetic"]["noise_seed"])

    rows = []
    predictions = {}
    errors = {}
    results_by_key = {}
    for noisy, noise_name in ((False, "noisefree"), (True, "noisy")):
        for group, brightness in groups.items():
            observation = brightness + (noise if noisy else 0.0)
            results = solve_methods(
                sphere.directions, observation, ids, q=q, strong_q=strong_q,
                block_pixels=block, irls_options=irls,
            )
            method_errors = {
                name: angular_error(result.normals, sphere.normals)
                for name, result in results.items()
            }
            key = (noisy, group)
            results_by_key[key] = results
            errors[key] = method_errors
            if not noisy:
                predictions[key] = results

    def record(group, noise_name, noisy, region_name, region):
        base_region_errors = errors[(noisy, "diffuse")]
        row = {
            "group": group,
            "noise": noise_name,
            "region": region_name,
            "pixels": int(region.sum()),
        }
        maes = {}
        for name in ("A", "B", "B_strong", "C"):
            values = errors[(noisy, group)][name][region]
            maes[name] = float(np.nanmean(values)) if np.isfinite(values).any() else np.nan
            row[f"mae_{name}"] = _fmt(maes[name])
        baseline = float(np.nanmean(base_region_errors["A"][region])) if region.any() else np.nan
        row["ls_increase_deg"] = _fmt(maes["A"] - baseline) if group not in ("signed",) else ""
        for name in ("B", "B_strong", "C"):
            row[f"{name}_reduction_deg"] = _fmt(maes["A"] - maes[name])
        results = results_by_key[(noisy, group)]
        for name in ("A", "B", "B_strong", "C"):
            result = results[name]
            valid = result.valid[region]
            row[f"{name}_invalid"] = int((~valid).sum())
            row[f"{name}_fallback_rate"] = _fmt(
                float(result.fallback[region].mean()) if region.any() else np.nan)
            row[f"{name}_effective_lights_mean"] = _fmt(
                float(np.nanmean(result.effective_lights[region][valid]))
                if valid.any() else np.nan)
        rows.append(row)

    for noisy, noise_name in ((False, "noisefree"), (True, "noisy")):
        full = np.ones(len(sphere.normals), dtype=bool)
        record("diffuse", noise_name, noisy, "full", full)
        record("signed", noise_name, noisy, "full", full)
        for group in ("occlusion", "specular", "both"):
            record(group, noise_name, noisy, "full", full)
            region = _affected_region(group, masks)
            record(group, noise_name, noisy, "affected", region)
    return rows, predictions, errors, noise


def parameter_check(sphere, groups, config):
    """Sweep q and sigma on a fixed synthetic sample (never real truth)."""
    settings = config["synthetic"]["parameter_check"]
    q_values = [float(v) for v in settings["q_values"]]
    sigma_values = [float(v) for v in settings["sigma_factors"]]
    pixels = len(sphere.normals)
    stride = max(1, pixels // 20000)
    index = np.arange(0, pixels, stride)
    noise = sampled_noise(groups["diffuse"].shape, config["synthetic"]["noise_sigma"],
                          config["synthetic"]["noise_seed"])
    ids = np.arange(1, len(sphere.directions) + 1)
    block = int(config["solver"]["block_pixels"])
    base_irls = irls_options(config)
    rows = []
    for group_name in ("diffuse", "occlusion", "specular", "both"):
        observation = (groups[group_name] + noise)[:, index]
        truth = sphere.normals[index]
        base = solve_ls_method(sphere.directions, observation, block)
        def row(family, parameter, method, estimate):
            error = float(np.nanmean(angular_error(estimate.normals, truth)))
            valid = estimate.valid
            rows.append({
                "group": group_name,
                "family": family,
                "parameter": f"{parameter:.4g}" if isinstance(parameter, (int, float)) else parameter,
                "method": method,
                "mae_deg": f"{error:.8f}",
                "fallback_rate": f"{float(estimate.fallback.mean()):.8f}",
                "effective_lights_mean": f"{float(np.nanmean(estimate.effective_lights[valid])):.8f}",
            })
        row("baseline", 0.0, "A", base)
        for q in q_values:
            estimate = solve_trimmed_ls(
                sphere.directions, observation, ids, q=q, base=base,
                block_pixels=block,
            )
            row("trim_q", q, "B", estimate)
        for sigma in sigma_values:
            options = dict(base_irls)
            options["sigma_factor"] = sigma
            estimate = solve_irls(
                sphere.directions, observation, base, block_pixels=block,
                **options,
            )
            row("sigma_factor", sigma, "C", estimate)
    return rows


def save_figures(sphere, groups, masks, predictions, errors, rows, config):
    RESULTS.mkdir(parents=True, exist_ok=True)
    light_index = int(config["synthetic"].get("figure_light", 14)) - 1
    foreground = sphere.mask
    normal_rgb = np.zeros((*foreground.shape, 3))
    normal_rgb[foreground] = _normal_rgb(sphere.normal_map[foreground])
    max_brightness = max(float(np.nanmax(groups[g][light_index])) for g in
                         ("diffuse", "occlusion", "specular", "both"))
    fig, axes = plt.subplots(1, 5, figsize=(18, 4.2), constrained_layout=True)
    axes[0].imshow(normal_rgb)
    axes[0].set_title("Known normals")
    for ax, group in zip(axes[1:], ("diffuse", "occlusion", "specular", "both"), strict=True):
        image = np.zeros(foreground.shape)
        image[foreground] = groups[group][light_index]
        ax.imshow(image, cmap="gray", vmin=0.0, vmax=max_brightness)
        ax.set_title(group)
    for ax in axes:
        ax.set_axis_off()
    for ax in axes[1:]:
        # Known anomaly positions; yellow is occlusion, cyan is specular.
        if masks["occlusion_mask"][light_index].any():
            occl = _map(masks["occlusion_mask"][light_index].astype(float), foreground)
            ax.contour(np.nan_to_num(occl), levels=[0.5], colors="yellow", linewidths=0.7)
        if masks["specular_mask"][light_index].any():
            spec = _map(masks["specular_mask"][light_index].astype(float), foreground)
            ax.contour(np.nan_to_num(spec), levels=[0.5], colors="cyan", linewidths=0.7)
    fig.suptitle(
        f"Sphere, light {light_index + 1}: diffuse/self-shadow, occlusion, specular, both",
        fontsize=14)
    fig.savefig(RESULTS / "sphere_groups.png", dpi=150)
    plt.close(fig)

    # Per-light anomaly area: the occluder and the highlight move with the light.
    fig, ax = plt.subplots(figsize=(10, 3.8), constrained_layout=True)
    ids = np.arange(1, len(sphere.directions) + 1)
    ax.plot(ids, masks["occlusion_mask"].mean(axis=1) * 100, "o-", ms=3,
            label="occlusion")
    ax.plot(ids, masks["specular_mask"].mean(axis=1) * 100, "s-", ms=3,
            label="specular (thresholded)")
    ax.set_xlabel("light id")
    ax.set_ylabel("affected foreground (%)")
    ax.set_xlim(1, len(ids))
    ax.grid(True, alpha=0.25)
    ax.legend()
    ax.set_title("Anomaly positions change with the light direction")
    fig.savefig(RESULTS / "anomaly_by_light.png", dpi=150)
    plt.close(fig)

    # Error maps for the combined anomaly, with and without noise.
    methods = (("A", "A · LS"), ("B", "B · trim q=0.20"),
               ("B_strong", "B · trim q=0.40"), ("C", "C · GM-IRLS"))
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.8), constrained_layout=True)
    for row, (noisy, label) in enumerate(((False, "noise free"), (True, "noisy"))):
        for col, (method, title) in enumerate(methods):
            values = errors[(noisy, "both")][method]
            image = _map(values, foreground)
            mesh = axes[row, col].imshow(image, cmap=CMAP, vmin=0, vmax=ERROR_LIMIT)
            axes[row, col].set_title(f"{title}\n{label}" if row == 0 else label)
            axes[row, col].set_axis_off()
        fig.colorbar(mesh, ax=axes[row, :], fraction=0.02, pad=0.01,
                     label="angular error (deg)")
    fig.suptitle("Combined occlusion + specular, error maps (0–15°)", fontsize=14)
    fig.savefig(RESULTS / "error_maps_both.png", dpi=150)
    plt.close(fig)

    # Compact bar chart of full-foreground MAE for every group.
    groups_order = ("diffuse", "occlusion", "specular", "both")
    method_labels = ("A", "B", "B_strong", "C")
    colors = ("#4c566a", "#5e81ac", "#88c0d0", "#bf616a")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True, constrained_layout=True)
    for ax, (noisy, label) in zip(axes, ((False, "noise free"), (True, "noisy")), strict=True):
        x = np.arange(len(groups_order))
        width = 0.2
        for offset, method, color in zip(range(4), method_labels, colors, strict=True):
            values = []
            for group in groups_order:
                key = (noisy, group)
                values.append(float(np.nanmean(errors[key][method])))
            ax.bar(x + (offset - 1.5) * width, values, width, label=method, color=color)
        ax.set_xticks(x, groups_order)
        ax.set_title(label)
        ax.grid(True, axis="y", alpha=0.25)
    axes[0].set_ylabel("mean angular error (deg)")
    axes[0].legend(ncol=2)
    fig.suptitle("Synthetic sphere: full-foreground error", fontsize=14)
    fig.savefig(RESULTS / "error_bars.png", dpi=150)
    plt.close(fig)


def main():
    config = load_config()
    settings = config["synthetic"]
    directions = read_directions(ROOT / settings["direction_source"])
    sphere = make_sphere(
        directions,
        size=int(settings["size"]),
        radius_ratio=float(settings["radius_ratio"]),
        albedo_base=float(settings["albedo_base"]),
        albedo_amplitude=float(settings["albedo_amplitude"]),
        occluder_center=settings["occluder_center"],
        occluder_radius=float(settings["occluder_radius"]),
        specular_gain=float(settings["specular_gain"]),
        specular_power=float(settings["specular_power"]),
        specular_mask_threshold=float(settings["specular_mask_threshold"]),
    )
    groups, masks = light_counts(sphere)
    RESULTS.mkdir(parents=True, exist_ok=True)
    albedo_map = np.zeros(sphere.mask.shape)
    albedo_map[sphere.mask] = sphere.albedo
    np.savez_compressed(
        RESULTS / "anomaly_masks.npz",
        light_ids=np.arange(1, len(directions) + 1),
        occlusion_mask=masks["occlusion_mask"],
        specular_mask=masks["specular_mask"],
        occlusion_any=masks["occlusion_mask"].any(axis=0),
        specular_any=masks["specular_mask"].any(axis=0),
        foreground=sphere.mask,
        normals=sphere.normal_map,
        albedo=albedo_map,
    )

    rows, predictions, errors, noise = evaluate(sphere, groups, masks, config)
    with (RESULTS / "errors.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    save_figures(sphere, groups, masks, predictions, errors, rows, config)

    check_rows = parameter_check(sphere, groups, config)
    with (RESULTS / "parameter_check.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=check_rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(check_rows)

    summary = {
        "shape": list(sphere.mask.shape),
        "foreground_pixels": int(sphere.mask.sum()),
        "lights": int(len(directions)),
        "noise_sigma": float(settings["noise_sigma"]),
        "noise_seed": int(settings["noise_seed"]),
        "occluder_center": [float(v) for v in settings["occluder_center"]],
        "occluder_radius": float(settings["occluder_radius"]),
        "specular_gain": float(settings["specular_gain"]),
        "specular_power": float(settings["specular_power"]),
        "specular_mask_threshold": float(settings["specular_mask_threshold"]),
        "occlusion_fraction_mean": float(masks["occlusion_mask"].mean()),
        "specular_fraction_mean": float(masks["specular_mask"].mean()),
        "occlusion_any_fraction": float(masks["occlusion_mask"].any(axis=0).mean()),
        "specular_any_fraction": float(masks["specular_mask"].any(axis=0).mean()),
        "anomaly_union_fraction": float(
            (masks["occlusion_mask"] | masks["specular_mask"]).any(axis=0).mean()),
        "figure_light": int(settings.get("figure_light", 14)),
    }
    (RESULTS / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("Wrote", RESULTS / "errors.csv")
    print("Wrote", RESULTS / "parameter_check.csv")
    print("Wrote", RESULTS / "anomaly_masks.npz")
    for row in rows:
        if row["noise"] == "noisefree" and row["region"] == "full":
            print(f"{row['group']:<10} A={row['mae_A']:>9}  B={row['mae_B']:>9}  "
                  f"B40={row['mae_B_strong']:>9}  C={row['mae_C']:>9}")


if __name__ == "__main__":
    main()
