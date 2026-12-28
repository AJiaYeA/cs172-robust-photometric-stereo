"""Stage 7: local Streamlit demo for robust photometric stereo.

Run:  .\.venv\Scripts\python.exe -m streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import colormaps

from photometric.config import irls_options, load_config
from photometric.diligent import OBJECTS, load_scene
from photometric.metrics import angular_error
from photometric.plots import ERROR_LIMIT
from photometric.robust import (
    MethodEstimate,
    REASON_NAMES,
    STATUS_NAMES,
    solve_methods,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "pmsData"
FULL = ROOT / "results" / "full"
SUBSETS = ROOT / "results" / "subsets"
SUBSETS_CSV = ROOT / "results" / "subsets.csv"
SUBSETS_JSON = ROOT / "results" / "subsets.json"
CASES_JSON = ROOT / "results" / "demo_cases.json"

SIZES = (96, 72, 36, 24, 12, 8, 6, 3)
METHODS = ("A", "B", "B_strong", "C")
METHOD_TITLE = {
    "A": "A · LS",
    "B": "B · trim q=0.20",
    "B_strong": "B · trim q=0.40",
    "C": "C · GM-IRLS",
}
Q_OF = {"A": "", "B": "0.20", "B_strong": "0.40", "C": "GM-IRLS", "R": "0.20"}
CMAP = colormaps["viridis"]

st.set_page_config(page_title="鲁棒光度立体 Demo", layout="wide")


# ---------------------------------------------------------------- data loaders

@st.cache_data(show_spinner=False)
def load_config_cached():
    return load_config()


@st.cache_data(show_spinner=False)
def load_full_csv():
    return pd.read_csv(FULL / "full.csv", dtype={"q": str}, keep_default_na=False)


@st.cache_data(show_spinner=False)
def load_subsets_csv():
    return pd.read_csv(SUBSETS_CSV, dtype={"q": str}, keep_default_na=False)


@st.cache_data(show_spinner=False)
def load_subsets_summary():
    return pd.read_csv(SUBSETS / "subsets_summary.csv", dtype={"q": str},
                       keep_default_na=False)


@st.cache_data(show_spinner=False)
def load_subsets_pairs():
    return pd.read_csv(SUBSETS / "subsets_pairs.csv", dtype={"q": str},
                       keep_default_na=False)


@st.cache_data(show_spinner=False)
def load_subsets_json():
    return json.loads(SUBSETS_JSON.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_demo_cases():
    if CASES_JSON.is_file():
        return json.loads(CASES_JSON.read_text(encoding="utf-8"))
    return {"improved": [], "degraded": []}


def light_ids_for(K: int, trial: int) -> tuple[int, ...]:
    if K == 96:
        return tuple(range(1, 97))
    design = load_subsets_json()
    permutation = design["permutations"][trial - 1]["lights"]
    return tuple(int(v) for v in permutation[:K])


# ------------------------------------------------------------ scene and solver

@st.cache_resource(show_spinner=False, max_entries=16)
def scene_cached(name: str, light_ids: tuple[int, ...]):
    return load_scene(
        DATA, name,
        light_ids=list(light_ids) if light_ids != tuple(range(1, 97)) else None,
    )


@st.cache_resource(show_spinner=False)
def mask_index_cached(name: str) -> np.ndarray:
    scene = load_scene(DATA, name)
    index = np.full(scene.mask.shape, -1, dtype=np.int64)
    index[scene.mask] = np.arange(int(scene.mask.sum()), dtype=np.int64)
    return index


def reconstruct_a(path: Path) -> MethodEstimate:
    data = np.load(path)
    return MethodEstimate(
        name="A",
        g=data["g"], normals=data["normals"], valid=data["valid"],
        direct=data["direct"], fallback=data["fallback"], reason=data["reason"],
        condition=data["condition"], min_singular=data["min_singular"],
        effective_lights=data["effective_lights"], status=data["status"],
        rank=data["rank"],
    )


@st.cache_resource(show_spinner="求解当前灯组…", max_entries=8)
def solve_group_cached(name: str, K: int, trial: int):
    config = load_config_cached()
    q = float(config["methods"]["B"]["q"])
    strong_q = float(config["methods"]["B"]["strong_q"])
    block = int(config["solver"]["block_pixels"])
    irls = irls_options(config)

    ids = light_ids_for(K, trial)
    scene = scene_cached(name, ids)
    Y = scene.brightness()
    results = solve_methods(
        scene.directions, Y, scene.light_ids, q=q, strong_q=strong_q,
        block_pixels=block, irls_options=irls, diagnostics=True,
    )
    if K == 96:
        cache = FULL / name.lower() / "A_96.npz"
        if cache.is_file():
            results["A"] = reconstruct_a(cache)
    return scene, results, ids


@st.cache_resource(show_spinner="计算单像素诊断…", max_entries=64)
def solve_pixel_cached(name: str, K: int, trial: int, x: int, y: int):
    config = load_config_cached()
    q = float(config["methods"]["B"]["q"])
    strong_q = float(config["methods"]["B"]["strong_q"])
    irls = irls_options(config)
    ids = light_ids_for(K, trial)
    scene = load_scene(DATA, name,
                       light_ids=list(ids) if K != 96 else None)
    Y = scene.brightness(pixel=(x, y))
    results = solve_methods(
        scene.directions, Y, scene.light_ids, q=q, strong_q=strong_q,
        irls_options=irls, diagnostics=True,
    )
    return scene, Y, results


# ------------------------------------------------------------------ rendering

def normal_rgb(normals: np.ndarray, mask: np.ndarray) -> np.ndarray:
    rgb = np.zeros(normals.shape, dtype=np.uint8)
    valid = mask & np.isfinite(normals).all(axis=-1)
    rgb[valid] = np.rint(
        255 * np.clip((normals[valid] + 1.0) / 2.0, 0.0, 1.0)).astype(np.uint8)
    return rgb


def error_image(errors: np.ndarray, mask: np.ndarray,
                common: np.ndarray) -> np.ndarray:
    image = np.full(mask.shape, np.nan)
    image[mask] = np.where(common, errors, np.nan)
    return image


def error_rgb(errors: np.ndarray, mask: np.ndarray,
              common: np.ndarray) -> np.ndarray:
    image = error_image(errors, mask, common)
    scaled = np.clip(np.nan_to_num(image, nan=0.0) / ERROR_LIMIT, 0.0, 1.0)
    return CMAP(scaled, bytes=True)[..., :3]


def photo_rgb(scene, frame_index: int = 0) -> np.ndarray:
    raw = scene.frames[frame_index].rgb16().astype(np.float64) / 65535.0
    return np.rint(255 * np.clip(raw, 0, 1) ** (1 / 2.2)).astype(np.uint8)


def current_metrics(name: str, K: int, trial: int, method: str) -> dict | None:
    if method not in METHODS:
        return None
    if K == 96:
        frame = load_full_csv()
        rows = frame[(frame["object"] == name) & (frame["method"] == method)]
        if rows.empty:
            return None
        row = rows.iloc[0]
        retained = str(row["retained_lights"]) if row["retained_lights"] != "" else "—"
        return {
            "mae": float(row["mae_deg"]),
            "delta": float(row["delta_vs_ls_deg"]),
            "retained": retained,
            "effective": float(row["effective_lights_mean"]),
            "condition": float(row["condition_mean"]),
            "fallback_rate": float(row["fallback_rate"]),
            "coverage": float(row["coverage"]),
        }
    frame = load_subsets_csv()
    light_set = "random_retain" if method == "R" else "prefix"
    q = Q_OF[method]
    rows = frame[
        (frame["object"] == name) & (frame["K"] == K)
        & (frame["trial"] == trial) & (frame["method"] == method)
        & (frame["q"] == q) & (frame["light_set"] == light_set)
    ]
    if rows.empty:
        return None
    row = rows.iloc[0]
    return {
        "mae": float(row["mae_deg"]),
        "delta": float(row["delta_vs_ls_deg"]),
        "retained": str(row["retained"]),
        "effective": float(row["effective_lights_mean"]),
        "condition": float(row["condition_mean"]),
        "fallback_rate": float(row["fallback_rate"]),
        "coverage": float(row["coverage"]),
    }


def mean_metrics(K: int) -> pd.DataFrame:
    frame = load_subsets_summary()
    return frame[frame["K"] == K]


# --------------------------------------------------------------------- layout

st.title("鲁棒光度立体 · 交互演示")
st.caption("DiLiGenT 单视角 · 普通最小二乘 / 亮度截尾 / Geman–McClure IRLS")

cases = load_demo_cases()
case_labels = ["（手动输入坐标）"]
case_lookup = {}
for tag in ("improved", "degraded"):
    for c in cases.get(tag, []):
        label = (f"{tag}: {c['object']} K={c['K']} trial={c['trial']} "
                 f"{c['method']} ({c['x']},{c['y']})")
        case_labels.append(label)
        case_lookup[label] = c

with st.sidebar:
    st.header("选择")
    case_choice = st.selectbox("预设案例（自动切换）", case_labels, index=0)

    if case_choice in case_lookup:
        c = case_lookup[case_choice]
        default_name = c["object"] if c["object"] in OBJECTS else OBJECTS[0]
        default_K = int(c["K"]) if int(c["K"]) in SIZES else 96
        default_trial = int(c["trial"])
        default_method = c["method"] if c["method"] in METHODS else "A"
        st.session_state["px"] = int(c["x"])
        st.session_state["py"] = int(c["y"])
    else:
        default_name = st.session_state.get("sel_name", OBJECTS[0])
        default_K = st.session_state.get("sel_K", 96)
        default_trial = st.session_state.get("sel_trial", 1)
        default_method = st.session_state.get("sel_method", "A")

    name = st.selectbox("物体", list(OBJECTS), index=list(OBJECTS).index(default_name))
    K = st.selectbox("灯数 K", list(SIZES), index=list(SIZES).index(default_K))
    trial = st.slider("试次（排列）", 1, 10, default_trial, disabled=(K == 96))
    method = st.radio("方法", list(METHODS),
                      index=list(METHODS).index(default_method),
                      format_func=lambda m: METHOD_TITLE[m])
    st.session_state["sel_name"] = name
    st.session_state["sel_K"] = K
    st.session_state["sel_trial"] = trial
    st.session_state["sel_method"] = method

    st.divider()
    st.caption("单次结果看选定试次；多次抽样均值见下方“抽样统计”。")

metrics = current_metrics(name, K, trial, method)
if metrics:
    cols = st.columns(6)
    cols[0].metric("MAE", f"{metrics['mae']:.4f}°")
    cols[1].metric("Δ = LS − 方法", f"{metrics['delta']:+.4f}°")
    cols[2].metric("保留灯数", f"{metrics['retained']}")
    cols[3].metric("有效灯数", f"{metrics['effective']:.2f}")
    cols[4].metric("条件数均值", f"{metrics['condition']:.2f}")
    cols[5].metric("回退率", f"{metrics['fallback_rate'] * 100:.2f}%")

scene, results, ids = solve_group_cached(name, K, trial)
mask = scene.mask
common = scene.eval_mask[scene.mask] & results["A"].valid
common_image = np.zeros(mask.shape, dtype=bool)
common_image[mask] = common
truth = scene.truth

st.subheader(f"{name} · {K} 灯 · 试次 {trial}")

p1, p2, p3, p4 = st.columns(4)
with p1:
    st.image(photo_rgb(scene),
             caption=f"输入 · {scene.frames[0].path.name}", width="stretch")
with p2:
    st.image(normal_rgb(truth, scene.eval_mask), caption="真值法向", width="stretch")
with p3:
    st.image(normal_rgb(scene.normal_map(results["A"].normals), mask),
             caption=METHOD_TITLE["A"], width="stretch")
with p4:
    errors_a = angular_error(results["A"].normals, truth[scene.mask])
    st.image(error_rgb(errors_a, mask, common),
             caption=f"误差 · A（0–{ERROR_LIMIT}°）", width="stretch")

p5, p6, p7, p8 = st.columns(4)
for col, key in zip((p5, p6, p7), ("B", "B_strong", "C")):
    with col:
        st.image(normal_rgb(scene.normal_map(results[key].normals), mask),
                 caption=METHOD_TITLE[key], width="stretch")
with p8:
    if method != "A":
        errors_m = angular_error(results[method].normals, truth[scene.mask])
        st.image(error_rgb(errors_m, mask, common),
                 caption=f"误差 · {method}（0–{ERROR_LIMIT}°）", width="stretch")
    else:
        st.info("当前方法为 A，误差图见左上“误差 · A”。切换方法可查看对应误差图。")

st.divider()
st.subheader("点击像素 → 追溯单盏灯")

c1, c2, c3 = st.columns([1, 1, 2])
x = c1.number_input("x（列，零基）", 0, 611,
                    int(st.session_state.get("px", 308)))
y = c2.number_input("y（行，零基）", 0, 511,
                    int(st.session_state.get("py", 264)))
st.session_state["px"], st.session_state["py"] = x, y
st.caption(f"当前：{name} · {K} 灯 · 试次 {trial} · 方法 {METHOD_TITLE[method]}")

index_map = mask_index_cached(name)
col_index = int(index_map[y, x]) if (0 <= x < 612 and 0 <= y < 512) else -1

if col_index < 0:
    st.warning(f"像素 ({x},{y}) 不在 {name} 的前景内。"
               "若使用了预设案例，请确认已切到该案例对应的物体与灯组。")
else:
    pixel_scene, pixel_Y, pixel_results = solve_pixel_cached(name, K, trial, x, y)
    truth_pixel = truth[y, x][None, :]
    fit = {key: pixel_scene.directions @ pixel_results[key].g[0]
           for key in METHODS}
    rows = []
    for j, frame in enumerate(pixel_scene.frames):
        row = {
            "灯号": frame.number,
            "文件": frame.path.name,
            "实测亮度": float(pixel_Y[j, 0]),
        }
        for key in METHODS:
            row[f"{key} 拟合"] = float(fit[key][j])
            row[f"{key} 残差"] = float(pixel_Y[j, 0] - fit[key][j])
        row["B 保留"] = bool(pixel_results["B"].selected[0, j])
        row["B_strong 保留"] = bool(pixel_results["B_strong"].selected[0, j])
        row["C 权重"] = float(pixel_results["C"].weights[0, j])
        rows.append(row)
    per_light = pd.DataFrame(rows)

    summary = []
    for key in METHODS:
        r = pixel_results[key]
        err = float(angular_error(r.normals, truth_pixel)[0])
        summary.append({
            "方法": METHOD_TITLE[key],
            "角误差(°)": err,
            "状态": STATUS_NAMES[int(r.status[0])],
            "原因": REASON_NAMES[int(r.reason[0])],
            "保留灯数": str(int(r.retained[0])) if r.retained is not None else "—",
            "有效灯数": float(r.effective_lights[0]),
            "条件数": float(r.condition[0]),
            "迭代": str(int(r.iterations[0])) if r.iterations is not None else "—",
        })
    st.dataframe(pd.DataFrame(summary), width="stretch", hide_index=True)

    light_id_choice = c3.selectbox("查看对应照片的灯",
                                   pixel_scene.light_ids.tolist())
    frame_index = int(np.flatnonzero(pixel_scene.light_ids == light_id_choice)[0])
    photo = photo_rgb(pixel_scene, frame_index).copy()
    photo[max(y - 3, 0):y + 4, max(x - 3, 0):x + 4] = [255, 0, 0]
    st.image(photo,
             caption=f"灯 {light_id_choice} · "
                     f"{pixel_scene.frames[frame_index].path.name}"
                     f" · 红框为 ({x},{y})",
             width="stretch")
    st.dataframe(per_light, width="stretch", hide_index=True)

st.divider()
st.subheader("多次抽样均值（10 次排列）")
summary_df = mean_metrics(K)
st.dataframe(summary_df, width="stretch", hide_index=True)
pairs = load_subsets_pairs()
st.dataframe(pairs[pairs["K"] == K], width="stretch", hide_index=True)

st.caption("数据：results/full/full.csv、results/subsets.csv、"
           "results/subsets/subsets_*.csv。96 灯 A 复用 A_96.npz；"
           "其余现场重算并按 (物体,K,试次) 缓存。")