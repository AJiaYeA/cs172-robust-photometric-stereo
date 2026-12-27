"""Ordinary least squares for pixels sharing one set of calibrated lights."""

from dataclasses import dataclass

import numpy as np

from .metrics import unit_vectors

# Per-pixel failure reasons shared by every solver in the project.
REASON_OK = 0
REASON_TOO_FEW_ROWS = 1
REASON_RANK_DEFICIENT = 2
REASON_ILL_CONDITIONED = 3
REASON_NONFINITE = 4
REASON_SMALL_NORM = 5
REASON_LS_UNSOLVED = 6

REASON_NAMES = {
    REASON_OK: "ok",
    REASON_TOO_FEW_ROWS: "fewer_than_3_rows",
    REASON_RANK_DEFICIENT: "rank_deficient",
    REASON_ILL_CONDITIONED: "ill_conditioned",
    REASON_NONFINITE: "non_finite",
    REASON_SMALL_NORM: "small_norm",
    REASON_LS_UNSOLVED: "ls_unsolved",
}


@dataclass(frozen=True)
class Estimate:
    g: np.ndarray           # P x 3, including the albedo scale
    normals: np.ndarray     # P x 3, unit length or NaN
    valid: np.ndarray       # P
    rank: int
    singular_values: np.ndarray
    condition: float
    reason: np.ndarray      # P, values in REASON_NAMES


def solve_ls(directions, brightness, max_condition=1e6, min_length=1e-12):
    """Solve L @ g.T ≈ Y in float64. Y is K x P or a single K-vector."""
    L = np.asarray(directions, dtype=np.float64)
    Y = np.asarray(brightness, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    if Y.ndim != 2 or L.shape != (Y.shape[0], 3) or not len(L):
        raise ValueError("Expected K x 3 directions and K x P brightness, K > 0")
    if not np.isfinite(L).all():
        raise ValueError("Non-finite light direction")

    count = Y.shape[1]
    reason = np.zeros(count, dtype=np.uint8)
    if len(L) < 3:
        g = np.full((count, 3), np.nan)
        singular = np.linalg.svd(L, compute_uv=False)
        return Estimate(g, g.copy(), np.zeros(count, dtype=bool),
                        int(np.linalg.matrix_rank(L)), singular, np.inf,
                        np.full(count, REASON_TOO_FEW_ROWS, dtype=np.uint8))

    # A bad observation only invalidates its own pixel.
    finite = np.isfinite(Y).all(axis=0)
    rhs = Y if finite.all() else np.where(finite, Y, 0.0)
    solution, _, rank, singular = np.linalg.lstsq(L, rhs, rcond=None)
    condition = float(singular[0] / singular[-1]) if rank == 3 else np.inf
    g = solution.T
    g[~finite] = np.nan

    if rank < 3:
        reason[:] = REASON_RANK_DEFICIENT
        g[:] = np.nan
    elif condition > max_condition:
        reason[:] = REASON_ILL_CONDITIONED
        g[:] = np.nan
    else:
        finite_g = np.isfinite(g).all(axis=1)
        lengths = np.linalg.norm(g, axis=1)
        reason[~finite | ~finite_g] = REASON_NONFINITE
        reason[finite & finite_g & (lengths <= min_length)] = REASON_SMALL_NORM
        g[~finite_g] = np.nan

    normals, valid = unit_vectors(g, min_length=min_length)
    reason[valid] = REASON_OK
    g[~valid] = np.nan
    return Estimate(g, normals, valid, int(rank), singular, condition, reason)
