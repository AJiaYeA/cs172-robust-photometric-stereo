"""A known sphere with controlled self-shadow, occlusion and specularity."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .metrics import unit_vectors


@dataclass(frozen=True)
class Sphere:
    mask: np.ndarray              # H x W foreground
    normals: np.ndarray           # P x 3, unit length
    albedo: np.ndarray            # P
    directions: np.ndarray        # K x 3, unit length
    view: np.ndarray               # 3,
    center: np.ndarray            # 2, image coordinates
    radius: float
    occluder_center: np.ndarray   # 3, object coordinates
    occluder_radius: float
    specular_gain: float
    specular_power: float
    specular_mask_threshold: float

    @property
    def normal_map(self):
        image = np.full((*self.mask.shape, 3), np.nan)
        image[self.mask] = self.normals
        return image


def read_directions(path):
    L = np.loadtxt(path, dtype=np.float64)
    if L.shape == (3, 96):
        L = L.T
    if L.shape[1] != 3 or not np.isfinite(L).all():
        raise ValueError(f"Expected finite light directions in {path}")
    L, _ = unit_vectors(L)
    return L


def make_sphere(directions, *, size=320, radius_ratio=0.425, albedo_base=0.55,
                albedo_amplitude=0.10, occluder_center=(0.65, 0.40, 0.95),
                occluder_radius=0.20, specular_gain=0.50, specular_power=60,
                specular_mask_threshold=0.01):
    height = width = int(size)
    radius = radius_ratio * size
    center = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    u = (xx - center[0]) / radius
    v = -(yy - center[1]) / radius
    inside = u * u + v * v <= 1.0
    z = np.sqrt(np.maximum(1.0 - u * u - v * v, 0.0))
    normals = np.stack([u, v, z], axis=-1)[inside]
    albedo = (albedo_base
              + albedo_amplitude * np.sin(2.7 * u) * np.cos(2.1 * v))[inside]
    return Sphere(
        mask=inside, normals=normals, albedo=albedo,
        directions=np.asarray(directions, dtype=np.float64),
        view=np.array([0.0, 0.0, 1.0]), center=center, radius=float(radius),
        occluder_center=np.asarray(occluder_center, dtype=np.float64),
        occluder_radius=float(occluder_radius),
        specular_gain=float(specular_gain),
        specular_power=float(specular_power),
        specular_mask_threshold=float(specular_mask_threshold),
    )


def light_counts(sphere, occluder_radius=None, occluder_center=None):
    """Ray-sphere occlusion and Blinn--Phong highlights for every light."""
    L = sphere.directions
    normals = sphere.normals
    cosine = L @ normals.T                      # K x P
    diffuse = np.maximum(cosine, 0.0) * sphere.albedo[None, :]
    signed = cosine * sphere.albedo[None, :]

    center = (sphere.occluder_center if occluder_center is None
              else np.asarray(occluder_center, dtype=np.float64))
    radius = (sphere.occluder_radius if occluder_radius is None
              else float(occluder_radius))
    # Ray from p along l: ||p + t l - c||^2 = r^2, t > 0.
    dots = normals @ L.T - L @ center               # P x K
    distance2 = (np.sum(normals * normals, axis=1)
                 + float(center @ center)
                 - 2.0 * normals @ center)          # P
    discriminant = dots * dots - distance2[:, None] + radius * radius
    root = -dots + np.sqrt(np.maximum(discriminant, 0.0))
    blocked = ((discriminant > 0.0) & (root > 0.0)).T
    occlusion_mask = blocked & (diffuse > 0.0)

    half = L + sphere.view
    half /= np.linalg.norm(half, axis=1, keepdims=True)
    ndh = np.maximum(normals @ half.T, 0.0).T
    specular = (sphere.specular_gain * ndh ** sphere.specular_power
                * (cosine > 0.0))
    specular_mask = specular > sphere.specular_mask_threshold

    occlusion_group = diffuse * (~occlusion_mask)
    specular_group = diffuse + specular
    combined_group = np.where(occlusion_mask, 0.0, diffuse + specular)
    return {
        "signed": signed,
        "diffuse": diffuse,
        "occlusion": occlusion_group,
        "specular": specular_group,
        "both": combined_group,
    }, {
        "occlusion_mask": occlusion_mask,
        "specular_mask": specular_mask,
        "specular": specular,
        "blocked": blocked,
        "cosine": cosine,
    }


def sampled_noise(shape, sigma, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, sigma, size=shape)
