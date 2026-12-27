"""Read the original single-view DiLiGenT PNG release."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat

from .metrics import unit_vectors

OBJECTS = ("Ball", "Cat", "Pot1", "Bear", "Pot2", "Buddha", "Goblet", "Reading", "Cow", "Harvest")
SHAPE = (512, 612)
N_LIGHTS = 96


def _png(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def _table(path):
    rows = np.loadtxt(path, dtype=np.float64)
    if rows.shape == (3, N_LIGHTS):
        rows = rows.T
    if rows.shape != (N_LIGHTS, 3) or not np.isfinite(rows).all():
        raise ValueError(f"Expected {N_LIGHTS} finite triples in {path}")
    return rows


@dataclass(frozen=True)
class Frame:
    number: int  # one-based row in filenames.txt
    path: Path
    direction: np.ndarray
    intensity: np.ndarray

    def rgb16(self):
        bgr = _png(self.path)
        if bgr.dtype != np.uint16 or bgr.shape != (*SHAPE, 3):
            raise ValueError(f"Expected 612 x 512 RGB16 in {self.path}, got {bgr.shape} {bgr.dtype}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def corrected_rgb(self, indices):
        rgb = self.rgb16()[indices].astype(np.float64)
        return (rgb / 65535.0) / self.intensity


@dataclass(frozen=True)
class Scene:
    frames: tuple[Frame, ...]
    mask: np.ndarray
    truth: np.ndarray
    eval_mask: np.ndarray

    @property
    def directions(self):
        return np.stack([frame.direction for frame in self.frames])

    @property
    def light_ids(self):
        return np.array([frame.number for frame in self.frames], dtype=np.int64)

    def brightness(self, pixel=None):
        """K x P linear intensities, in mask order or for one zero-based (x, y)."""
        if pixel is None:
            indices = self.mask
            count = int(self.mask.sum())
        else:
            x, y = pixel
            h, w = self.mask.shape
            if not (0 <= x < w and 0 <= y < h and self.mask[y, x]):
                raise ValueError(f"Pixel ({x}, {y}) is outside the foreground")
            indices = (y, x)
            count = 1
        values = np.empty((len(self.frames), count), dtype=np.float64)
        for i, frame in enumerate(self.frames):
            values[i] = frame.corrected_rgb(indices).mean(axis=-1)
        return values

    def normal_map(self, normals):
        if normals.shape != (int(self.mask.sum()), 3):
            raise ValueError("Expected exactly one normal per foreground pixel")
        image = np.full((*self.mask.shape, 3), np.nan)
        image[self.mask] = normals
        return image


def load_scene(root, name, light_ids=None):
    """Bind each image to its original calibration row before selecting any lights."""
    if name not in OBJECTS:
        raise ValueError(f"Unknown DiLiGenT object: {name}")
    folder = Path(root) / f"{name.lower()}PNG"
    names = (folder / "filenames.txt").read_text(encoding="utf-8-sig").splitlines()
    expected = {f"{i:03}.png" for i in range(1, N_LIGHTS + 1)}
    numbered = {p.name for p in folder.glob("[0-9][0-9][0-9].png") if p.is_file()}
    if len(names) != N_LIGHTS or set(names) != expected or numbered != expected:
        raise ValueError(f"Expected 96 unique, matching image names and files in {folder}")

    directions = _table(folder / "light_directions.txt")
    lengths = np.linalg.norm(directions, axis=1)
    # The supplied unit directions are rounded to four decimal places.
    if np.any(np.abs(lengths - 1.0) > 1e-4):
        raise ValueError(f"Non-unit light direction in {folder}")
    directions /= lengths[:, None]
    intensities = _table(folder / "light_intensities.txt")
    if np.any(intensities <= 0):
        raise ValueError(f"Non-positive RGB light intensity in {folder}")
    frames = tuple(Frame(i + 1, folder / filename, directions[i], intensities[i])
                   for i, filename in enumerate(names))
    if light_ids is not None:
        ids = tuple(light_ids)
        if not ids or len(set(ids)) != len(ids) or any(i < 1 or i > N_LIGHTS for i in ids):
            raise ValueError("Select distinct light numbers in 1..96")
        frames = tuple(frames[i - 1] for i in ids)

    mask = _png(folder / "mask.png")
    if mask.ndim == 3 and np.all(mask == mask[..., :1]):
        mask = mask[..., 0]
    if mask.shape != SHAPE or not np.isin(mask, [0, 255]).all() or not mask.any():
        raise ValueError(f"Invalid binary foreground mask in {folder}")
    mask = mask == 255
    truth = loadmat(folder / "Normal_gt.mat", variable_names=["Normal_gt"])["Normal_gt"]
    if truth.shape != (*SHAPE, 3):
        raise ValueError(f"Invalid Normal_gt shape in {folder}: {truth.shape}")
    truth, valid_gt = unit_vectors(truth)
    return Scene(frames, mask, truth, mask & valid_gt)
