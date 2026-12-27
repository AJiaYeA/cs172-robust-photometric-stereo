"""Robust normal estimation with explicit fallback and diagnostic records.

The three methods share one calibration and one foreground mask.  A is the
ordinary least-squares baseline.  B removes the darkest and brightest lights
per pixel.  C is Geman--McClure iteratively reweighted least squares.
"""

from dataclasses import dataclass

import numpy as np

from .ls import (
    REASON_ILL_CONDITIONED,
    REASON_NONFINITE,
    REASON_OK,
    REASON_RANK_DEFICIENT,
    REASON_SMALL_NORM,
    REASON_TOO_FEW_ROWS,
    REASON_NAMES,
    Estimate,
    solve_ls,
)
from .metrics import unit_vectors

STATUS_DIRECT = 0
STATUS_FALLBACK = 1
STATUS_UNSOLVED = 2
STATUS_NAMES = {
    STATUS_DIRECT: "direct",
    STATUS_FALLBACK: "fallback",
    STATUS_UNSOLVED: "unsolved",
}


@dataclass
class MethodEstimate:
    name: str
    g: np.ndarray                 # P x 3, albedo-scaled normals
    normals: np.ndarray           # P x 3, unit length or NaN
    valid: np.ndarray             # P, final solve has a normal
    direct: np.ndarray            # P, solved without fallback
    fallback: np.ndarray          # P, fell back to A
    reason: np.ndarray            # P, reason for the direct attempt
    condition: np.ndarray         # P, final light/weight matrix condition
    min_singular: np.ndarray       # P, smallest singular value
    effective_lights: np.ndarray  # P, final effective number of rows
    status: np.ndarray            # P, STATUS_DIRECT / FALLBACK / UNSOLVED
    rank: np.ndarray              # P, numerical rank
    retained: np.ndarray | None = None
    iterations: np.ndarray | None = None
    selected: np.ndarray | None = None
    weights: np.ndarray | None = None


def _check_inputs(directions, brightness):
    L = np.asarray(directions, dtype=np.float64)
    Y = np.asarray(brightness, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    if Y.ndim != 2 or L.shape != (Y.shape[0], 3) or not len(L):
        raise ValueError("Expected K x 3 directions and K x P brightness, K > 0")
    if not np.isfinite(L).all():
        raise ValueError("Non-finite light direction")
    return L, Y


def _ls_blocks(directions, brightness, block_pixels):
    """Solve A in independent pixel blocks; the light matrix is never refit."""
    L, Y = _check_inputs(directions, brightness)
    if not block_pixels or block_pixels >= Y.shape[1]:
        return solve_ls(L, Y)
    pieces = [solve_ls(L, Y[:, start:start + block_pixels])
              for start in range(0, Y.shape[1], block_pixels)]
    return Estimate(
        g=np.concatenate([piece.g for piece in pieces]),
        normals=np.concatenate([piece.normals for piece in pieces]),
        valid=np.concatenate([piece.valid for piece in pieces]),
        rank=pieces[0].rank,
        singular_values=pieces[0].singular_values,
        condition=pieces[0].condition,
        reason=np.concatenate([piece.reason for piece in pieces]),
    )


def _as_method(name, estimate, count):
    pixels = estimate.valid.shape[0]
    condition = np.full(pixels, estimate.condition, dtype=np.float64)
    minimum = (float(estimate.singular_values[-1])
               if len(estimate.singular_values) else np.nan)
    min_singular = np.full(pixels, minimum, dtype=np.float64)
    status = np.where(estimate.valid, STATUS_DIRECT, STATUS_UNSOLVED).astype(np.uint8)
    return MethodEstimate(
        name=name,
        g=estimate.g,
        normals=estimate.normals,
        valid=estimate.valid,
        direct=estimate.valid.copy(),
        fallback=np.zeros(pixels, dtype=bool),
        reason=estimate.reason.copy(),
        condition=condition,
        min_singular=min_singular,
        effective_lights=np.full(pixels, count, dtype=np.float64),
        status=status,
        rank=np.full(pixels, estimate.rank, dtype=np.uint8),
    )


def solve_ls_method(directions, brightness, block_pixels=4096, max_condition=1e6,
                    min_length=1e-12):
    L, Y = _check_inputs(directions, brightness)
    return _as_method("A", _ls_blocks(L, Y, block_pixels), Y.shape[0])


def _solve_rows(L, Y, max_condition=1e6, min_length=1e-12):
    """Solve many tiny 3-unknown systems with one light set per row.

    L is B x M x 3 and Y is B x M.  The Gram matrix is formed in float64;
    its square-root eigenvalue ratio is the two-norm condition number of the
    weighted light matrix.  Degenerate rows never fall back here; the caller
    records the reason and substitutes A.
    """
    count, rows, _ = L.shape
    reason = np.zeros(count, dtype=np.uint8)
    condition = np.full(count, np.inf, dtype=np.float64)
    minimum = np.zeros(count, dtype=np.float64)
    rank = np.zeros(count, dtype=np.uint8)
    g = np.full((count, 3), np.nan, dtype=np.float64)

    if rows < 3:
        reason[:] = REASON_TOO_FEW_ROWS
        return g, reason, condition, minimum, rank

    finite_rows = np.isfinite(Y).all(axis=1) & np.isfinite(L).all(axis=(1, 2))
    gram = np.einsum("bmi,bmj->bij", L, L)
    rhs = np.einsum("bmi,bm->bi", L, Y)
    eigenvalues = np.maximum(np.linalg.eigvalsh(gram), 0.0)
    largest = eigenvalues[:, -1]
    smallest = eigenvalues[:, 0]
    tolerance = (np.finfo(np.float64).eps * max(rows, 3)
                 * np.maximum(largest, 0.0))
    rank = (eigenvalues > tolerance[:, None]).sum(axis=1).astype(np.uint8)
    minimum = np.sqrt(smallest)
    has_condition = (rank == 3) & (smallest > 0)
    condition[has_condition] = np.sqrt(
        largest[has_condition] / smallest[has_condition])

    reason[~finite_rows] = REASON_NONFINITE
    reason[rank < 3] = REASON_RANK_DEFICIENT
    reason[(rank == 3) & (condition > max_condition)] = REASON_ILL_CONDITIONED

    solvable = (reason == REASON_OK) & (rank == 3) & (condition <= max_condition)
    if solvable.any():
        safe_gram = np.where(solvable[:, None, None], gram, np.eye(3))
        safe_rhs = np.where(solvable[:, None], rhs, 0.0)
        solved = np.linalg.solve(safe_gram, safe_rhs[..., None])[..., 0]
        g[solvable] = solved[solvable]
        bad = solvable & ~np.isfinite(g).all(axis=1)
        reason[bad] = REASON_NONFINITE
        lengths = np.linalg.norm(g, axis=1)
        small = solvable & ~bad & (lengths <= min_length)
        reason[small] = REASON_SMALL_NORM
    g[reason != REASON_OK] = np.nan
    return g, reason, condition, minimum, rank


def _ids(light_ids, count):
    if light_ids is None:
        return np.arange(1, count + 1, dtype=np.int64)
    ids = np.asarray(light_ids, dtype=np.int64)
    if ids.shape != (count,):
        raise ValueError("Expected one light id per light row")
    return ids


def solve_trimmed_ls(directions, brightness, light_ids=None, q=0.20, base=None,
                     block_pixels=4096, max_condition=1e6, min_length=1e-12,
                     diagnostics=False, trim_low=None, trim_high=None):
    """B: sort each pixel by (brightness, original light id), trim tails.

    By default each tail loses floor(q K) rows.  ``trim_low``/``trim_high``
    override the two counts for the stage-5 one-sided deletion controls.
    """
    if not (0.0 <= q < 0.5):
        raise ValueError("q must satisfy 0 <= q < 0.5")
    L, Y = _check_inputs(directions, brightness)
    K = Y.shape[0]
    pixels = Y.shape[1]
    ids = _ids(light_ids, K)
    if base is None:
        base = solve_ls_method(L, Y, block_pixels, max_condition, min_length)
    if base.valid.shape != (pixels,):
        raise ValueError("base estimate has a different number of pixels")

    if trim_low is None and trim_high is None:
        trim = int(np.floor(q * K))
        trim_low = trim_high = trim
    elif trim_low is None or trim_high is None:
        raise ValueError("Set both trim_low and trim_high, or neither")
    trim_low = int(trim_low)
    trim_high = int(trim_high)
    if trim_low < 0 or trim_high < 0 or trim_low + trim_high > K:
        raise ValueError("Trim counts must be non-negative and not exceed K")
    if trim_low + trim_high == 0:
        return MethodEstimate(
            name="B",
            g=base.g.copy(), normals=base.normals.copy(), valid=base.valid.copy(),
            direct=base.direct.copy(), fallback=base.fallback.copy(),
            reason=base.reason.copy(), condition=base.condition.copy(),
            min_singular=base.min_singular.copy(),
            effective_lights=base.effective_lights.copy(),
            status=base.status.copy(), rank=base.rank.copy(),
            retained=np.full(pixels, K, dtype=np.int16),
            selected=(np.ones((pixels, K), dtype=bool) if diagnostics else None),
        )

    kept = K - trim_low - trim_high
    g = base.g.copy()
    valid = base.valid.copy()
    direct = np.zeros(pixels, dtype=bool)
    fallback = base.valid.copy()
    status = np.where(base.valid, STATUS_FALLBACK, STATUS_UNSOLVED).astype(np.uint8)
    reason = base.reason.copy()
    condition = base.condition.copy()
    min_singular = base.min_singular.copy()
    effective = np.full(pixels, K, dtype=np.float64)
    rank = base.rank.copy()
    retained = np.full(pixels, kept, dtype=np.int16)
    selected = (np.zeros((pixels, K), dtype=bool) if diagnostics else None)
    order_ids = np.broadcast_to(ids, (block_pixels if block_pixels else pixels, K))

    for start in range(0, pixels, block_pixels or pixels):
        end = min(start + (block_pixels or pixels), pixels)
        size = end - start
        y_block = Y[:, start:end].T
        order = np.lexsort((order_ids[:size], y_block), axis=1)
        keep = order[:, trim_low:K - trim_high]
        if diagnostics:
            block_selected = np.zeros((size, K), dtype=bool)
            np.put_along_axis(block_selected, keep, True, axis=1)
            selected[start:end] = block_selected

        if kept < 3:
            attempt_g = np.full((size, 3), np.nan)
            attempt_reason = np.full(size, REASON_TOO_FEW_ROWS, dtype=np.uint8)
            attempt_condition = np.full(size, np.inf)
            attempt_minimum = np.zeros(size)
            attempt_rank = np.full(size, kept, dtype=np.uint8)
        else:
            L_keep = L[keep]
            y_keep = np.take_along_axis(y_block, keep, axis=1)
            (attempt_g, attempt_reason, attempt_condition,
             attempt_minimum, attempt_rank) = _solve_rows(
                L_keep, y_keep, max_condition, min_length)

        valid_base = base.valid[start:end]
        solved_here = valid_base & (attempt_reason == REASON_OK)
        failed_here = valid_base & ~solved_here
        direct[start:end] = solved_here
        fallback[start:end] = failed_here
        status[start:end] = np.where(
            solved_here, STATUS_DIRECT,
            np.where(failed_here, STATUS_FALLBACK, STATUS_UNSOLVED))

        g_block = base.g[start:end].copy()
        g_block[solved_here] = attempt_g[solved_here]
        g[start:end] = g_block

        reason_block = base.reason[start:end].copy()
        reason_block[solved_here] = REASON_OK
        reason_block[failed_here] = attempt_reason[failed_here]
        reason[start:end] = reason_block

        condition_block = base.condition[start:end].copy()
        condition_block[solved_here] = attempt_condition[solved_here]
        condition[start:end] = condition_block
        minimum_block = base.min_singular[start:end].copy()
        minimum_block[solved_here] = attempt_minimum[solved_here]
        min_singular[start:end] = minimum_block
        effective[start:end] = np.where(solved_here, kept, K)
        rank_block = base.rank[start:end].copy()
        rank_block[solved_here] = attempt_rank[solved_here]
        rank[start:end] = rank_block

    normals, valid_normals = unit_vectors(g, min_length=min_length)
    valid = valid_normals & base.valid
    g[~valid] = np.nan
    return MethodEstimate(
        name="B", g=g, normals=normals, valid=valid, direct=direct,
        fallback=fallback, reason=reason, condition=condition,
        min_singular=min_singular, effective_lights=effective, status=status,
        rank=rank, retained=retained, selected=selected,
    )


def solve_irls(directions, brightness, base=None, *, sigma_factor=2.5,
               mad_factor=1.4826, scale_floor=0.001,
               relative_tolerance=1e-4, denominator_floor=1e-12,
               max_iterations=10, block_pixels=4096, max_condition=1e6,
               min_length=1e-12, diagnostics=False):
    """C: Geman--McClure IRLS initialized from A, with a fixed residual scale."""
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    L, Y = _check_inputs(directions, brightness)
    K = Y.shape[0]
    pixels = Y.shape[1]
    if base is None:
        base = solve_ls_method(L, Y, block_pixels, max_condition, min_length)
    if base.valid.shape != (pixels,):
        raise ValueError("base estimate has a different number of pixels")

    g = base.g.copy()
    valid = base.valid.copy()
    direct = np.zeros(pixels, dtype=bool)
    fallback = np.zeros(pixels, dtype=bool)
    status = np.where(base.valid, STATUS_FALLBACK, STATUS_UNSOLVED).astype(np.uint8)
    reason = base.reason.copy()
    condition = base.condition.copy()
    min_singular = base.min_singular.copy()
    effective = np.full(pixels, K, dtype=np.float64)
    rank = base.rank.copy()
    iterations = np.zeros(pixels, dtype=np.int16)
    weights_out = (np.ones((pixels, K), dtype=np.float64) if diagnostics else None)

    for start in range(0, pixels, block_pixels or pixels):
        end = min(start + (block_pixels or pixels), pixels)
        size = end - start
        valid_block = base.valid[start:end]
        if not valid_block.any():
            continue
        y_block = Y[:, start:end].T
        g_work = base.g[start:end].copy()
        active = valid_block.copy()
        direct_block = np.zeros(size, dtype=bool)
        fallback_block = np.zeros(size, dtype=bool)
        reason_block = base.reason[start:end].copy()
        condition_block = base.condition[start:end].copy()
        minimum_block = base.min_singular[start:end].copy()
        rank_block = base.rank[start:end].copy()
        iterations_block = np.zeros(size, dtype=np.int16)
        effective_block = np.full(size, K, dtype=np.float64)
        weights_block = (np.ones((size, K), dtype=np.float64) if diagnostics else None)

        for iteration in range(1, max_iterations + 1):
            active_rows = np.flatnonzero(active)
            if not len(active_rows):
                break
            g_active = g_work[active_rows]
            y_active = y_block[active_rows]
            residual = y_active - g_active @ L.T
            median = np.median(residual, axis=1)
            mad = np.median(np.abs(residual - median[:, None]), axis=1)
            sigma = sigma_factor * np.maximum(mad_factor * mad, scale_floor)
            w = (1.0 + (residual / sigma[:, None]) ** 2) ** -2.0
            root = np.sqrt(w)
            weighted_L = L[None, :, :] * root[:, :, None]
            weighted_y = y_active * root
            (attempt_g, attempt_reason, attempt_condition,
             attempt_minimum, attempt_rank) = _solve_rows(
                weighted_L, weighted_y, max_condition, min_length)

            failed = ~(attempt_reason == REASON_OK)
            if failed.any():
                rows = active_rows[failed]
                fallback_block[rows] = True
                reason_block[rows] = attempt_reason[failed]
                condition_block[rows] = attempt_condition[failed]
                minimum_block[rows] = attempt_minimum[failed]
                rank_block[rows] = attempt_rank[failed]
                iterations_block[rows] = iteration
                effective_block[rows] = K
                active[rows] = False

            solved = ~failed
            if solved.any():
                rows = active_rows[solved]
                old = g_work[rows]
                new = attempt_g[solved]
                relative = (np.linalg.norm(new - old, axis=1)
                            / np.maximum(np.linalg.norm(old, axis=1),
                                         denominator_floor))
                g_work[rows] = new
                condition_block[rows] = attempt_condition[solved]
                minimum_block[rows] = attempt_minimum[solved]
                rank_block[rows] = attempt_rank[solved]
                iterations_block[rows] = iteration
                solved_w = w[solved]
                effective_block[rows] = (
                    solved_w.sum(axis=1) ** 2
                    / np.maximum((solved_w ** 2).sum(axis=1), denominator_floor))
                if diagnostics:
                    weights_block[rows] = solved_w
                done = relative < relative_tolerance
                if iteration == max_iterations:
                    done[:] = True
                finished = rows[done]
                direct_block[finished] = True
                active[finished] = False
                if iteration == max_iterations:
                    direct_block[rows] = True

        direct[start:end] = direct_block
        fallback[start:end] = fallback_block
        status[start:end] = np.where(
            direct_block, STATUS_DIRECT,
            np.where(fallback_block, STATUS_FALLBACK, STATUS_UNSOLVED))
        g_block = base.g[start:end].copy()
        g_block[direct_block] = g_work[direct_block]
        g[start:end] = g_block
        reason[start:end] = np.where(
            direct_block, REASON_OK,
            np.where(fallback_block, reason_block, base.reason[start:end]))
        condition[start:end] = np.where(
            direct_block, condition_block, base.condition[start:end])
        min_singular[start:end] = np.where(
            direct_block, minimum_block, base.min_singular[start:end])
        effective[start:end] = np.where(
            direct_block, effective_block, K)
        rank[start:end] = np.where(
            direct_block, rank_block, base.rank[start:end])
        iterations[start:end] = np.where(
            direct_block | fallback_block, iterations_block, 0)
        if diagnostics:
            weights_out[start:end] = weights_block

    normals, valid_normals = unit_vectors(g, min_length=min_length)
    valid = valid_normals & base.valid
    g[~valid] = np.nan
    return MethodEstimate(
        name="C", g=g, normals=normals, valid=valid, direct=direct,
        fallback=fallback, reason=reason, condition=condition,
        min_singular=min_singular, effective_lights=effective, status=status,
        rank=rank, iterations=iterations, weights=weights_out,
    )


def solve_subset_ls(directions, brightness, base, block_pixels=4096,
                    max_condition=1e6, min_length=1e-12, name="R",
                    base_light_count=None):
    """Solve one fixed subset (R) and fall back to A on any failed pixel."""
    L, Y = _check_inputs(directions, brightness)
    direct_estimate = _ls_blocks(L, Y, block_pixels)
    pixels = Y.shape[1]
    K_sub = Y.shape[0]
    # A carries the full current light count in effective_lights.  R's own
    # direct result retains K_sub rows; a fallback uses all K rows of A.
    if base_light_count is None:
        base_light_count = int(np.nanmax(base.effective_lights))
    K_base = int(base_light_count)

    direct = base.valid & direct_estimate.valid
    fallback = base.valid & ~direct_estimate.valid
    g = base.g.copy()
    g[direct] = direct_estimate.g[direct]
    normals, valid = unit_vectors(g, min_length=min_length)
    valid = valid & base.valid
    g[~valid] = np.nan
    status = np.where(direct, STATUS_DIRECT,
                      np.where(fallback, STATUS_FALLBACK, STATUS_UNSOLVED)).astype(np.uint8)
    reason = base.reason.copy()
    reason[direct] = REASON_OK
    reason[fallback] = direct_estimate.reason[fallback]
    condition = base.condition.copy()
    condition[direct] = direct_estimate.condition
    minimum = base.min_singular.copy()
    if len(direct_estimate.singular_values):
        minimum[direct] = direct_estimate.singular_values[-1]
    effective = np.where(direct, K_sub, K_base).astype(np.float64)
    return MethodEstimate(
        name=name, g=g, normals=normals, valid=valid, direct=direct,
        fallback=fallback, reason=reason, condition=condition,
        min_singular=minimum, effective_lights=effective, status=status,
        rank=np.where(direct, direct_estimate.rank, base.rank).astype(np.uint8),
        retained=np.full(pixels, K_sub, dtype=np.int16),
    )


def solve_methods(directions, brightness, light_ids=None, *, q=0.20, strong_q=0.40,
                  block_pixels=4096, max_condition=1e6, min_length=1e-12,
                  diagnostics=False, irls_options=None):
    """Run A, B, B-strong and C on one light set and one foreground."""
    L, Y = _check_inputs(directions, brightness)
    K = Y.shape[0]
    ids = _ids(light_ids, K)
    A = solve_ls_method(L, Y, block_pixels, max_condition, min_length)
    B = solve_trimmed_ls(L, Y, ids, q, A, block_pixels, max_condition,
                         min_length, diagnostics)
    B_strong = solve_trimmed_ls(L, Y, ids, strong_q, A, block_pixels,
                                max_condition, min_length, diagnostics)
    C = solve_irls(L, Y, A, block_pixels=block_pixels,
                   max_condition=max_condition, min_length=min_length,
                   diagnostics=diagnostics, **(irls_options or {}))
    return {"A": A, "B": B, "B_strong": B_strong, "C": C}


def summarize(estimate):
    """Compact counts used by every experiment table."""
    valid = int(estimate.valid.sum())
    direct = int(estimate.direct.sum())
    fallback = int(estimate.fallback.sum())
    unsolved = int((estimate.status == STATUS_UNSOLVED).sum())
    return {
        "solved": valid,
        "direct": direct,
        "fallback": fallback,
        "unsolved": unsolved,
        "direct_rate": direct / valid if valid else 0.0,
        "fallback_rate": fallback / valid if valid else 0.0,
        "coverage": valid / max(int(estimate.status.size), 1),
    }
