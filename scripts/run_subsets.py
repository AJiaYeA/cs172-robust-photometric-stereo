"""Stage 6: fewer lights, random retained lights, and K=12 direction groups."""

import os

# Keep one BLAS thread per worker; the objects are already parallelized.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from photometric.config import irls_options, load_config
from photometric.diligent import OBJECTS, load_scene
from photometric.metrics import angular_error
from photometric.robust import MethodEstimate, solve_methods, solve_subset_ls
from photometric.subset_design import (
    geometry,
    k12_groups,
    make_permutations,
    make_random_retain,
    sample_key,
)

DATA = ROOT / "data" / "pmsData"
FULL = ROOT / "results" / "full"
RESULTS = ROOT / "results" / "subsets"
BASELINE = ROOT / "results" / "subsets.json"
BASELINE_FIELDS = [
    "object", "trial", "K", "light_set", "method", "q", "retained", "scored",
    "coverage", "unsolved", "direct", "fallback", "direct_rate", "fallback_rate",
    "mae_deg", "delta_vs_ls_deg", "effective_lights_mean", "condition_mean",
    "condition_max", "min_singular_mean", "failed", "sample_key",
]


def fmt(value):
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        return "" if np.isnan(value) else f"{float(value):.8f}"
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def write_csv(path, rows):
    fieldnames = list(rows[0].keys()) if rows else BASELINE_FIELDS
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: fmt(value) for key, value in row.items()})


def read_csv(path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_full_metrics(name):
    rows = read_csv(FULL / "full.csv")
    output = {}
    for row in rows:
        if row["object"] != name or row["light_set"] != "all_96":
            continue
        method = "B" if row["method"] == "B_strong" else row["method"]
        output[(method, row["q"])] = row
    return output


def reconstruct_a(path):
    data = np.load(path)
    return MethodEstimate(
        name="A",
        g=data["g"], normals=data["normals"], valid=data["valid"],
        direct=data["direct"], fallback=data["fallback"], reason=data["reason"],
        condition=data["condition"], min_singular=data["min_singular"],
        effective_lights=data["effective_lights"], status=data["status"],
        rank=data["rank"],
    )


def metrics_row(name, trial, K, light_set, method, q_label, result, base,
                truth, eval_p, retained, ls_mae, sample_key_value=""):
    common = eval_p & base.valid
    scored = common & result.valid
    errors = angular_error(result.normals, truth)
    mae = float(np.nanmean(errors[scored])) if scored.any() else np.nan
    direct = scored & result.direct
    fallback = scored & result.fallback
    return {
        "object": name,
        "trial": int(trial),
        "K": int(K),
        "light_set": light_set,
        "method": method,
        "q": q_label,
        "retained": int(retained),
        "scored": int(scored.sum()),
        "coverage": float(scored.sum() / eval_p.sum()) if eval_p.any() else np.nan,
        "unsolved": int(eval_p.sum() - scored.sum()),
        "direct": int(direct.sum()),
        "fallback": int(fallback.sum()),
        "direct_rate": float(direct.sum() / scored.sum()) if scored.any() else np.nan,
        "fallback_rate": float(fallback.sum() / scored.sum()) if scored.any() else np.nan,
        "mae_deg": mae,
        "delta_vs_ls_deg": ls_mae - mae if np.isfinite(mae) else np.nan,
        "effective_lights_mean": (float(np.nanmean(result.effective_lights[scored]))
                                   if scored.any() else np.nan),
        "condition_mean": (float(np.nanmean(result.condition[scored]))
                           if scored.any() else np.nan),
        "condition_max": (float(np.nanmax(result.condition[scored]))
                          if scored.any() else np.nan),
        "min_singular_mean": (float(np.nanmean(result.min_singular[scored]))
                              if scored.any() else np.nan),
        "failed": int(scored.sum() == 0),
        "sample_key": sample_key_value,
    }


def baseline_row(row, trial, name):
    method = "B" if row["method"] == "B_strong" else row["method"]
    q_label = row["q"]
    retained = int(row["retained_lights"]) if row["retained_lights"] else 96
    return {
        "object": name,
        "trial": int(trial),
        "K": 96,
        "light_set": "all96",
        "method": method,
        "q": q_label,
        "retained": retained,
        "scored": int(row["scored"]),
        "coverage": float(row["coverage"]),
        "unsolved": int(row["unsolved"]),
        "direct": int(row["direct"]),
        "fallback": int(row["fallback"]),
        "direct_rate": float(row["direct_rate"]),
        "fallback_rate": float(row["fallback_rate"]),
        "mae_deg": float(row["mae_deg"]),
        "delta_vs_ls_deg": float(row["delta_vs_ls_deg"]),
        "effective_lights_mean": float(row["effective_lights_mean"]),
        "condition_mean": float(row["condition_mean"]),
        "condition_max": float(row["condition_max"]),
        "min_singular_mean": float(row["min_singular_mean"]),
        "failed": int(row["failed"]),
        "sample_key": "",
    }


def k12_row(name, trial, group_name, ids, result, geometry_values, truth, eval_p):
    base = result["A"]
    common = eval_p & base.valid
    values = {}
    for method in ("A", "B", "C"):
        scored = common & result[method].valid
        errors = angular_error(result[method].normals, truth)
        values[method] = (float(np.nanmean(errors[scored]))
                          if scored.any() else np.nan)
    row = {
        "object": name,
        "trial": int(trial),
        "group": group_name,
        "light_ids": ";".join(str(int(value)) for value in ids),
        **geometry_values,
        "mae_A": values["A"],
        "mae_B": values["B"],
        "mae_C": values["C"],
        "delta_B": values["A"] - values["B"],
        "delta_C": values["A"] - values["C"],
    }
    for method in ("B", "C"):
        scored = common & result[method].valid
        row[f"fallback_{method}"] = (float(result[method].fallback[scored].mean())
                                     if scored.any() else np.nan)
        row[f"effective_{method}"] = (
            float(np.nanmean(result[method].effective_lights[scored]))
            if scored.any() else np.nan)
    return row


def process_object(payload):
    name = payload["object"]
    config = payload["config"]
    design = payload["design"]
    q = float(config["methods"]["B"]["q"])
    strong_q = float(config["methods"]["B"]["strong_q"])
    block = int(config["solver"]["block_pixels"])
    irls = irls_options(config)
    sizes = [int(value) for value in design["subset_sizes"]]
    permutations = [np.asarray(value, dtype=np.int64) for value in design["permutations"]]
    r_lookup = {
        (int(sample["trial"]), int(sample["K"]), round(float(sample["q"]), 2)):
            np.asarray(sample["lights"], dtype=np.int64)
        for sample in design["random_retain"]
    }

    scene = load_scene(DATA, name)
    Y = scene.brightness()
    truth = scene.truth[scene.mask]
    eval_p = scene.eval_mask[scene.mask]
    full = load_full_metrics(name)
    cache_path = FULL / name.lower() / "A_96.npz"
    if cache_path.exists():
        base96 = reconstruct_a(cache_path)
    else:
        base96 = solve_methods(scene.directions, Y, scene.light_ids, q=q,
                               strong_q=strong_q, block_pixels=block,
                               irls_options=irls)["A"]

    rows = []
    k12_rows = []
    group_map = {}
    for trial, permutation in enumerate(permutations, start=1):
        for method, q_label in (("A", ""), ("B", "0.20"), ("B", "0.40"),
                                ("C", "GM-IRLS")):
            rows.append(baseline_row(full[(method, q_label)], trial, name))
        # 96-light R is repeated per trial and never uses a new A/B/C solve.
        full_a = full[("A", "")]
        ls_mae_96 = float(full_a["mae_deg"])
        for q_value in (q, strong_q):
            selected_ids = r_lookup[(trial, 96, round(q_value, 2))]
            selected_rows = selected_ids - 1
            retained = len(selected_rows)
            result = solve_subset_ls(
                scene.directions[selected_rows], Y[selected_rows], base96,
                block_pixels=block, name="R", base_light_count=96)
            rows.append(metrics_row(
                name, trial, 96, "random_retain", "R", f"{q_value:.2f}",
                result, base96, truth, eval_p, retained, ls_mae_96,
                sample_key(trial, 96, q_value)))

        k12_results = None
        for K in sizes:
            ids = permutation[:K]
            row_index = ids - 1
            results = solve_methods(
                scene.directions[row_index], Y[row_index], ids, q=q,
                strong_q=strong_q, block_pixels=block, irls_options=irls)
            base = results["A"]
            common = eval_p & base.valid
            base_errors = angular_error(base.normals, truth)
            ls_mae = float(np.nanmean(base_errors[common])) if common.any() else np.nan
            for method, result, q_label, retained in (
                ("A", base, "", K),
                ("B", results["B"], "0.20", K - 2 * int(np.floor(q * K))),
                ("B", results["B_strong"], "0.40",
                 K - 2 * int(np.floor(strong_q * K))),
                ("C", results["C"], "GM-IRLS", K),
            ):
                rows.append(metrics_row(
                    name, trial, K, "prefix", method, q_label, result, base,
                    truth, eval_p, retained, ls_mae))
            for q_value in (q, strong_q):
                selected_ids = r_lookup[(trial, K, round(q_value, 2))]
                positions = {int(light): index for index, light in enumerate(ids)}
                local = np.asarray([positions[int(light)] for light in selected_ids],
                                   dtype=np.int64)
                retained = len(local)
                result = solve_subset_ls(
                    scene.directions[row_index][local], Y[row_index][local], base,
                    block_pixels=block, name="R", base_light_count=K)
                rows.append(metrics_row(
                    name, trial, K, "random_retain", "R", f"{q_value:.2f}",
                    result, base, truth, eval_p, retained, ls_mae,
                    sample_key(trial, K, q_value)))
            if K == 12:
                k12_results = results

        groups = k12_groups(scene.directions, permutation)
        group_map[f"trial_{trial:02d}"] = groups
        for group_name in ("concentrated", "random", "dispersed"):
            ids = groups[group_name]
            if group_name == "random" and k12_results is not None:
                results = k12_results
            else:
                row_index = np.asarray(ids, dtype=np.int64) - 1
                results = solve_methods(
                    scene.directions[row_index], Y[row_index], ids, q=q,
                    strong_q=strong_q, block_pixels=block, irls_options=irls)
            k12_rows.append(k12_row(
                name, trial, group_name, ids, results,
                geometry(scene.directions, ids), truth, eval_p))

    return {
        "object": name,
        "rows": rows,
        "k12_rows": k12_rows,
        "k12_groups": group_map,
    }


def group_rows(rows):
    """Index detailed rows by (object, trial, K, method, q, light_set)."""
    return {(row["object"], int(row["trial"]), int(row["K"]), row["method"],
             row["q"], row["light_set"]): row for row in rows}


def mae_by_object(index, trial, K, method, q, light_set):
    output = {}
    for (name, tr, k_value, method_value, q_value, set_value), row in index.items():
        if (tr == trial and k_value == K and method_value == method
                and q_value == q and set_value == light_set
                and not int(row["failed"])):
            output[name] = float(row["mae_deg"])
    return output


def pair_differences(index, trial, K, method, q, left_set, right_set,
                     left_method="A", left_q=""):
    left = mae_by_object(index, trial, K, left_method, left_q, left_set)
    right = mae_by_object(index, trial, K, method, q, right_set)
    names = sorted(set(left) & set(right))
    return np.asarray([left[name] - right[name] for name in names], dtype=np.float64)


def trial_differences(rows):
    index = group_rows(rows)
    sizes = sorted({int(row["K"]) for row in rows})
    trials = sorted({int(row["trial"]) for row in rows})
    comparisons = []
    for K in sizes:
        if K == 96:
            base_set = "all96"
        else:
            base_set = "prefix"
        for method, q in (("B", "0.20"), ("B", "0.40"), ("C", "GM-IRLS")):
            target = "all96" if K == 96 else "prefix"
            per_trial, counts = [], []
            for trial in trials:
                values = pair_differences(index, trial, K, method, q, base_set, target)
                per_trial.append(float(values.mean()) if len(values) else np.nan)
                counts.append(int(len(values)))
            comparisons.append((K, f"A-{method}", q, per_trial, counts))
        for q in ("0.20", "0.40"):
            per_trial, counts = [], []
            for trial in trials:
                values = pair_differences(index, trial, K, "R", q, base_set,
                                          "random_retain")
                per_trial.append(float(values.mean()) if len(values) else np.nan)
                counts.append(int(len(values)))
            comparisons.append((K, "A-R", q, per_trial, counts))
            # R - B on the same objects.
            per_trial_rb, counts_rb = [], []
            for trial in trials:
                # B target at K=96 is all96, otherwise prefix.
                b_set = "all96" if K == 96 else "prefix"
                left = mae_by_object(index, trial, K, "R", q, "random_retain")
                right = mae_by_object(index, trial, K, "B", q, b_set)
                names = sorted(set(left) & set(right))
                values = np.asarray([left[name] - right[name] for name in names])
                per_trial_rb.append(float(values.mean()) if len(values) else np.nan)
                counts_rb.append(int(len(values)))
            comparisons.append((K, "R-B", q, per_trial_rb, counts_rb))
    return comparisons


def pair_summary(comparisons):
    rows = []
    for K, comparison, q, values, counts in comparisons:
        array = np.asarray(values, dtype=np.float64)
        array = array[np.isfinite(array)]
        rows.append({
            "K": int(K),
            "comparison": comparison,
            "q": q,
            "trials": int(len(array)),
            "mean_deg": float(array.mean()) if len(array) else np.nan,
            "std_deg": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
            "positive_trials": int((array > 0.001).sum()),
            "negative_trials": int((array < -0.001).sum()),
            "tie_trials": int((np.abs(array) <= 0.001).sum()),
            "objects_mean": float(np.mean(counts)) if counts else np.nan,
        })
    return rows


def summary_rows(rows):
    trials = sorted({int(row["trial"]) for row in rows})
    sizes = sorted({int(row["K"]) for row in rows})
    specifications = [
        ("A", ""), ("B", "0.20"), ("B", "0.40"),
        ("C", "GM-IRLS"), ("R", "0.20"), ("R", "0.40"),
    ]
    output = []
    for K in sizes:
        for method, q in specifications:
            if method in ("A", "B", "C"):
                target_set = "all96" if K == 96 else "prefix"
            else:
                target_set = "random_retain"
            per_trial = []
            for trial in trials:
                values = [float(row["mae_deg"]) for row in rows
                          if int(row["K"]) == K and row["method"] == method
                          and row["q"] == q and row["light_set"] == target_set
                          and int(row["trial"]) == trial
                          and not int(row["failed"])]
                if values:
                    per_trial.append(float(np.mean(values)))
            matches = [row for row in rows
                       if int(row["K"]) == K and row["method"] == method
                       and row["q"] == q and row["light_set"] == target_set
                       and not int(row["failed"])]
            retained = (K - 2 * int(np.floor(float(q) * K))
                        if method in ("B", "R") else K)
            output.append({
                "K": int(K),
                "method": method,
                "q": q,
                "light_set": target_set,
                "trials": len(per_trial),
                "mae_mean_deg": float(np.mean(per_trial)) if per_trial else np.nan,
                "mae_std_deg": (float(np.std(per_trial, ddof=1))
                                if len(per_trial) > 1 else 0.0),
                "retained": int(retained),
                "effective_lights_mean": float(np.mean(
                    [float(row["effective_lights_mean"]) for row in matches])),
                "fallback_rate_mean": float(np.mean(
                    [float(row["fallback_rate"]) for row in matches])),
                "direct_rate_mean": float(np.mean(
                    [float(row["direct_rate"]) for row in matches])),
                "coverage_mean": float(np.mean(
                    [float(row["coverage"]) for row in matches])),
            })
    return output


def object_summary(rows):
    index = group_rows(rows)
    trials = sorted({int(row["trial"]) for row in rows})
    sizes = sorted({int(row["K"]) for row in rows})
    objects = list(OBJECTS)
    output = []
    for name in objects:
        for K in sizes:
            base_set = "all96" if K == 96 else "prefix"
            base = {}
            for trial in trials:
                value = mae_by_object(index, trial, K, "A", "", base_set).get(name)
                if value is not None:
                    base[trial] = value
            specifications = [("A", "", base_set)]
            for method, q, light_set in (
                ("B", "0.20", "prefix"), ("B", "0.40", "prefix"),
                ("C", "GM-IRLS", "prefix"), ("R", "0.20", "random_retain"),
                ("R", "0.40", "random_retain"),
            ):
                if K == 96 and method in ("B", "C"):
                    light_set = "all96"
                specifications.append((method, q, light_set))
            for method, q, light_set in specifications:
                diffs = []
                for trial in trials:
                    value = mae_by_object(index, trial, K, method, q, light_set).get(name)
                    if value is not None and trial in base:
                        diffs.append(base[trial] - value)
                output.append({
                    "object": name,
                    "K": int(K),
                    "method": method,
                    "q": q,
                    "light_set": light_set,
                    "trials": len(diffs),
                    "benefit_mean_deg": float(np.mean(diffs)) if diffs else np.nan,
                    "benefit_std_deg": (float(np.std(diffs, ddof=1))
                                        if len(diffs) > 1 else 0.0),
                    "positive_trials": int(np.sum(np.asarray(diffs) > 0.001)) if diffs else 0,
                    "negative_trials": int(np.sum(np.asarray(diffs) < -0.001)) if diffs else 0,
                })
    return output


def transitions(pair_rows):
    levels = sorted({int(row["K"]) for row in pair_rows}, reverse=True)
    output = []
    for method, q in (("A-B", "0.20"), ("A-B", "0.40"), ("A-C", "GM-IRLS")):
        series = {int(row["K"]): row for row in pair_rows
                  if row["comparison"] == method and row["q"] == q}
        for higher, lower in zip(levels, levels[1:]):
            if higher not in series or lower not in series:
                continue
            if (int(series[higher]["positive_trials"]) >= 8
                    and int(series[lower]["negative_trials"]) >= 8):
                output.append({
                    "comparison": method,
                    "q": q,
                    "higher_K": int(higher),
                    "lower_K": int(lower),
                    "higher_positive_trials": int(series[higher]["positive_trials"]),
                    "lower_negative_trials": int(series[lower]["negative_trials"]),
                })
    return output


def plot_curves(pair_rows, output_dir):
    levels = sorted({int(row["K"]) for row in pair_rows})
    series = [
        ("A-B", "0.20", "B q=0.20", "#5e81ac"),
        ("A-B", "0.40", "B q=0.40", "#88c0d0"),
        ("A-C", "GM-IRLS", "C GM-IRLS", "#bf616a"),
        ("A-R", "0.20", "R q=0.20", "#a3be8c"),
    ]
    fig, ax = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
    for comparison, q, label, color in series:
        values = []
        std = []
        for K in levels:
            row = next(row for row in pair_rows
                       if row["comparison"] == comparison and row["q"] == q
                       and int(row["K"]) == K)
            values.append(float(row["mean_deg"]))
            std.append(float(row["std_deg"]))
        ax.errorbar(levels, values, yerr=std, marker="o", ms=4, capsize=3,
                    color=color, label=label)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("number of lights K")
    ax.set_ylabel("A − method (deg), trial mean")
    ax.set_title("Fewer lights: mean benefit and 10-trial fluctuation")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    # All-fallback points make B q=0.40 exactly equal to A.
    ax.text(0.02, 0.04, "B q=0.40 falls back to A at K=3, 6, 8 (retains <3 rows)",
            transform=ax.transAxes, fontsize=9, color="#405060")
    fig.savefig(output_dir / "benefit_curves.png", dpi=150)
    plt.close(fig)


def plot_decomposition(pair_rows, output_dir):
    levels = sorted({int(row["K"]) for row in pair_rows})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True,
                             constrained_layout=True)
    for ax, q in zip(axes, ("0.20", "0.40"), strict=True):
        for comparison, label, color in (
            ("A-R", "observation loss  A−R", "#a3be8c"),
            ("R-B", "screening gain  R−B", "#5e81ac"),
            ("A-B", "net  A−B", "#bf616a"),
        ):
            values = []
            for K in levels:
                row = next(row for row in pair_rows if row["comparison"] == comparison
                           and row["q"] == q and int(row["K"]) == K)
                values.append(float(row["mean_deg"]))
            ax.plot(levels, values, marker="o", ms=4, color=color, label=label)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xlabel("number of lights K")
        ax.set_title(f"q = {q}")
        ax.grid(True, which="both", alpha=0.25)
    axes[0].set_ylabel("mean paired difference (deg)")
    axes[0].legend(fontsize=9)
    fig.suptitle("Equal-count deletion: random lost lights versus brightness screening")
    fig.savefig(output_dir / "decomposition.png", dpi=150)
    plt.close(fig)


def plot_objects(rows, output_dir):
    levels = sorted({int(row["K"]) for row in rows})
    objects = list(OBJECTS)
    fig, axes = plt.subplots(5, 2, figsize=(13, 15), sharex=True,
                             constrained_layout=True)
    specifications = [
        ("B", "0.20", "B q=0.20", "#5e81ac"),
        ("B", "0.40", "B q=0.40", "#88c0d0"),
        ("C", "GM-IRLS", "C GM-IRLS", "#bf616a"),
        ("R", "0.20", "R q=0.20", "#a3be8c"),
    ]
    for ax, name in zip(axes.flat, objects, strict=True):
        for method, q, label, color in specifications:
            values, std = [], []
            for K in levels:
                matches = [row for row in rows if row["object"] == name
                           and int(row["K"]) == K and row["method"] == method
                           and row["q"] == q]
                if matches:
                    values.append(float(matches[0]["benefit_mean_deg"]))
                    std.append(float(matches[0]["benefit_std_deg"]))
                else:
                    values.append(np.nan)
                    std.append(0.0)
            ax.errorbar(levels, values, yerr=std, marker="o", ms=3, capsize=2,
                        color=color, label=label)
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_title(name, fontsize=10)
        ax.grid(True, which="both", alpha=0.2)
    for ax in axes.flat:
        ax.set_xlabel("K")
        ax.set_ylabel("Δ (deg)")
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("Per-object trial-mean benefit; error bars are trial std")
    fig.savefig(output_dir / "per_object_benefit.png", dpi=150)
    plt.close(fig)


def plot_fallbacks(summary, output_dir):
    levels = sorted({int(row["K"]) for row in summary})
    specifications = [
        ("B", "0.20", "B q=0.20", "#5e81ac"), ("B", "0.40", "B q=0.40", "#88c0d0"),
        ("C", "GM-IRLS", "C GM-IRLS", "#bf616a"), ("R", "0.20", "R q=0.20", "#a3be8c"),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    for method, q, label, color in specifications:
        values = []
        for K in levels:
            row = next((row for row in summary if int(row["K"]) == K
                        and row["method"] == method and row["q"] == q), None)
            values.append(float(row["fallback_rate_mean"]) * 100 if row else np.nan)
        ax.plot(levels, values, marker="o", ms=4, color=color, label=label)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("number of lights K")
    ax.set_ylabel("fallback to A (%)")
    ax.set_title("Fallback rate; 100% means the method can only reuse A")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.savefig(output_dir / "fallback_rates.png", dpi=150)
    plt.close(fig)


def plot_k12(k12_rows, group_map, output_dir):
    # Directions for the first trial, using Ball's object-specific calibration.
    ball_groups = group_map["Ball"]["trial_01"]
    directions = load_scene(DATA, "Ball").directions
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), constrained_layout=True)
    for ax, group in zip(axes, ("concentrated", "random", "dispersed"), strict=True):
        ax.scatter(directions[:, 0], directions[:, 1], s=10, color="#c8ccd4",
                   label="all 96")
        ids = np.asarray(ball_groups[group], dtype=np.int64) - 1
        ax.scatter(directions[ids, 0], directions[ids, 1], s=45, color="#bf616a",
                   label=group, zorder=3)
        ax.scatter(directions[ball_groups[group][0] - 1, 0],
                   directions[ball_groups[group][0] - 1, 1], marker="*", s=160,
                   color="#2e3440", label="start", zorder=4)
        values = geometry(directions, ball_groups[group])
        ax.set_title(f"{group}\nmin s={values['min_singular']:.3f}, "
                     f"cond={values['condition']:.2f}")
        ax.set_xlabel("light x")
        ax.set_ylabel("light y")
        ax.grid(True, alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("K=12 light directions, trial 1 (Ball calibration)")
    fig.savefig(output_dir / "directions_k12.png", dpi=150)
    plt.close(fig)

    groups = ("concentrated", "random", "dispersed")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    for ax, field, label in zip(
            axes,
            ("condition", "min_singular", "mae_A"),
            ("A light-matrix condition", "A minimum singular value", "A angular error (deg)"),
            strict=True):
        means = []
        errors = []
        for group in groups:
            values = [float(row[field]) for row in k12_rows if row["group"] == group]
            means.append(float(np.mean(values)))
            errors.append(float(np.std(values, ddof=1) / np.sqrt(len(values))))
        ax.bar(groups, means, yerr=errors, color=("#5e81ac", "#88c0d0", "#bf616a"))
        ax.set_title(label)
        ax.grid(True, axis="y", alpha=0.25)
    fig.suptitle("Concentrated, random and dispersed 12-light sets")
    fig.savefig(output_dir / "directions_k12_metrics.png", dpi=150)
    plt.close(fig)


def build_design(config):
    sampling = config["sampling"]
    seed = int(sampling["seed"])
    trials = int(sampling["trials"])
    sizes = [int(value) for value in sampling["subset_sizes"]]
    q = float(config["methods"]["B"]["q"])
    strong_q = float(config["methods"]["B"]["strong_q"])
    retain_seed = int(sampling.get("random_retain_seed", 1720))
    permutations = make_permutations(trials=trials, seed=seed)
    random_retain = make_random_retain(
        permutations, sizes, (q, strong_q), seed=retain_seed)
    return {
        "seed": seed,
        "trials": trials,
        "subset_sizes": sizes,
        "q_values": [q, strong_q],
        "random_retain_seed": retain_seed,
        "permutations": permutations,
        "random_retain": random_retain,
    }


def save_design(design):
    payload = {
        "seed": design["seed"],
        "trials": design["trials"],
        "lights": 96,
        "subset_sizes": design["subset_sizes"],
        "random_retain_seed": design["random_retain_seed"],
        "rule": "Each permutation is independent. A trial takes prefixes of that "
                "permutation. R samples K - 2 floor(qK) lights uniformly without "
                f"replacement from the current K lights; its generator is seeded "
                f"{design['random_retain_seed']}.",
        "permutations": [
            {"trial": index + 1, "lights": [int(value) for value in permutation]}
            for index, permutation in enumerate(design["permutations"])
        ],
        "random_retain": design["random_retain"],
    }
    BASELINE.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(len(OBJECTS), os.cpu_count() or 1))
    args = parser.parse_args()
    config = load_config()
    RESULTS.mkdir(parents=True, exist_ok=True)
    design = build_design(config)
    save_design(design)

    payloads = [{
        "object": name, "config": config,
        "design": {
            "subset_sizes": design["subset_sizes"],
            "permutations": [permutation.tolist() for permutation in design["permutations"]],
            "random_retain": design["random_retain"],
        },
    } for name in OBJECTS]
    rows, k12_rows, group_map = [], [], {}
    workers = max(1, min(int(args.workers), len(OBJECTS)))
    print(f"Running stage 6 with {workers} worker(s)", flush=True)
    if workers == 1:
        results = [process_object(payload) for payload in payloads]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(process_object, payload): payload["object"]
                       for payload in payloads}
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                print(f"  finished {result['object']}", flush=True)
    for result in results:
        rows.extend(result["rows"])
        k12_rows.extend(result["k12_rows"])
        group_map[result["object"]] = result["k12_groups"]

    rows.sort(key=lambda row: (row["object"], row["trial"], -row["K"],
                               row["method"], row["q"], row["light_set"]))
    k12_rows.sort(key=lambda row: (row["object"], row["trial"], row["group"]))
    write_csv(ROOT / "results" / "subsets.csv", rows)
    write_csv(RESULTS / "k12_directions.csv", k12_rows)
    (RESULTS / "k12_groups.json").write_text(
        json.dumps({"note": "Group ids use each object's own calibration. "
                            "random is the prefix of the trial permutation.",
                    "objects": group_map}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")

    pairs = pair_summary(trial_differences(rows))
    write_csv(RESULTS / "subsets_pairs.csv", pairs)
    summary = summary_rows(rows)
    write_csv(RESULTS / "subsets_summary.csv", summary)
    object_rows = object_summary(rows)
    write_csv(RESULTS / "subsets_object_summary.csv", object_rows)
    transition_rows = transitions(pairs)
    (RESULTS / "transitions.json").write_text(
        json.dumps(transition_rows, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")

    plot_curves(pairs, RESULTS)
    plot_decomposition(pairs, RESULTS)
    plot_objects(object_rows, RESULTS)
    plot_fallbacks(summary, RESULTS)
    plot_k12(k12_rows, group_map, RESULTS)

    print("Wrote", ROOT / "results" / "subsets.csv")
    print("Wrote", RESULTS / "subsets_pairs.csv")
    print("Wrote", RESULTS / "subsets_summary.csv")
    print("Candidate transitions:")
    for transition in transition_rows:
        print(transition)


if __name__ == "__main__":
    main()
