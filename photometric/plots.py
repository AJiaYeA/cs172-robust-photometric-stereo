"""Display transforms only. The solver and statistics use linear, unclipped data."""

import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from PIL import Image

ERROR_LIMIT = 15  # degrees, shared by the PNG and the overview
CMAP = colormaps["viridis"]


def _rgb8(colors):
    return np.rint(255 * np.clip(colors, 0, 1)).astype(np.uint8)


def _normal_rgb(normals, mask):
    rgb = np.zeros(normals.shape, dtype=np.uint8)
    valid = mask & np.isfinite(normals).all(axis=-1)
    rgb[valid] = _rgb8((normals[valid] + 1) / 2)
    return rgb


def save_ball(folder, scene, prediction, errors):
    """Save four registered full-resolution images plus a common crop with scale."""
    frame = scene.frames[0]
    photo = _rgb8((frame.rgb16() / 65535.0) ** (1 / 2.2))
    gt = _normal_rgb(scene.truth, scene.eval_mask)
    ls = _normal_rgb(prediction, scene.mask)
    heat = CMAP(errors / ERROR_LIMIT, bytes=True)[..., :3]
    panels = [
        ("input", "Input image", f"{frame.path.name}  ·  display γ = 2.2", photo),
        ("truth", "Ground truth", "x right  ·  y up  ·  z outward", gt),
        ("ls", "Least squares", f"{np.isfinite(errors).sum():,} evaluated pixels", ls),
        ("error", "Angular error", "", heat),
    ]
    for key, _, _, rgb in panels:
        Image.fromarray(rgb).save(folder / f"{key}.png")

    # Use identical image coordinates across all panels and preserve the native axes.
    y, x = np.where(scene.mask)
    crop = np.s_[y.min() - 12:y.max() + 13, x.min() - 12:x.max() + 13]
    fig = Figure(figsize=(12, 4.4), dpi=150, facecolor="white")
    ink = "#152a42"
    fig.text(0.025, 0.89, "DiLiGenT  /  Ball", color=ink, size=18, weight="bold")
    fig.text(0.975, 0.90, f"{len(scene.frames)} lights     |     Mean error  {np.nanmean(errors):.4f}°",
             ha="right", size=12, color=ink)
    for i, (_, title, note, rgb) in enumerate(panels):
        left = 0.025 + 0.24 * i
        ax = fig.add_axes([left, 0.205, 0.229, 0.625])
        ax.imshow(rgb[crop], interpolation="nearest")
        ax.set_axis_off()
        fig.text(left + 0.1145, 0.135, title, ha="center", size=11, color=ink, weight="bold")
        fig.text(left + 0.1145, 0.071, note, ha="center", size=9, color="#52647a")
    scale = fig.add_axes([0.759, 0.084, 0.201, 0.018])
    scale.imshow(np.linspace(0, ERROR_LIMIT, 256)[None], cmap=CMAP, aspect="auto",
                 extent=(0, ERROR_LIMIT, 0, 1))
    scale.set_yticks([])
    scale.set_xticks([0, 5, 10, ERROR_LIMIT], ["0°", "5°", "10°", f"≥{ERROR_LIMIT}°"])
    scale.tick_params(length=0, pad=2, labelsize=8, colors=ink)
    scale.set_frame_on(False)
    fig.savefig(folder / "overview.png")
