"""Ordinary least squares for pixels sharing one set of calibrated lights."""

from dataclasses import dataclass

import numpy as np

from .metrics import unit_vectors


@dataclass(frozen=True)
class Estimate:
    g: np.ndarray           # P x 3, including the albedo scale
    normals: np.ndarray     # P x 3, unit length or NaN
    valid: np.ndarray       # P
    rank: int
    singular_values: np.ndarray
    condition: float


def solve_ls(directions, brightness):
    """Solve L @ g.T ≈ Y in float64. Y is K x P or a single K-vector."""
    L = np.asarray(directions, dtype=np.float64)
    Y = np.asarray(brightness, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    if Y.ndim != 2 or L.shape != (Y.shape[0], 3) or not len(L):
        raise ValueError("Expected K x 3 directions and K x P brightness, K > 0")
    if not np.isfinite(L).all():
        raise ValueError("Non-finite light direction")

    # A bad observation only invalidates its own pixel.
    finite = np.isfinite(Y).all(axis=0)
    rhs = Y if finite.all() else np.where(finite, Y, 0.0)
    solution, _, rank, singular = np.linalg.lstsq(L, rhs, rcond=None)
    condition = float(singular[0] / singular[-1]) if rank == 3 else np.inf
    g = solution.T
    g[~finite] = np.nan
    if condition > 1e6:
        g[:] = np.nan
    normals, valid = unit_vectors(g, min_length=1e-12)
    g[~valid] = np.nan
    return Estimate(g, normals, valid, int(rank), singular, condition)
