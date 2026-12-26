"""Normal masks and angular errors in degrees."""

import numpy as np


def unit_vectors(vectors, min_length=0.0):
    """Normalize along the final axis. Invalid vectors become NaN, never zero."""
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.shape[-1:] != (3,):
        raise ValueError("Expected vectors with three components")
    lengths = np.linalg.norm(vectors, axis=-1)
    valid = np.isfinite(lengths) & (lengths > min_length)
    unit = np.full_like(vectors, np.nan)
    np.divide(vectors, lengths[..., None], out=unit, where=valid[..., None])
    return unit, valid


def angular_error(prediction, truth):
    """Compute one angle per pair, preserving NaN for unscored pairs."""
    pred, _ = unit_vectors(prediction)
    gt, _ = unit_vectors(truth)
    if pred.shape != gt.shape:
        raise ValueError("Prediction and truth must have matching shapes")
    dots = np.sum(pred * gt, axis=-1)
    return np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))


def error_map(prediction, truth, eval_mask):
    """Keep the fixed evaluation domain separate from solver failures."""
    if prediction.shape != truth.shape or truth.shape != (*eval_mask.shape, 3):
        raise ValueError("Normal maps and mask dimensions do not match")
    errors = np.full(eval_mask.shape, np.nan)
    errors[eval_mask] = angular_error(prediction[eval_mask], truth[eval_mask])
    return errors
