"""Small, self-contained inputs used to verify the robust solvers.

The twelfth-light example follows the PS-FCN light table at commit
00cc18f222ed88cbf0df0a6935c66c60f5ddbf03 (datasets/util.py).  Only the twelve
requested rows are stored here; the real DiLiGenT experiments always use each
object's own calibration file.
"""

import numpy as np

from .robust import solve_methods

# Original row numbers in the PS-FCN/DiLiGenT direction table.
PSFCN_IDS = (44, 46, 14, 83, 18, 70, 85, 13, 34, 68, 71, 20)

PSFCN_DIRECTIONS = np.array([
    [-0.60370030, -0.04570002, 0.79590040],
    [-0.58486953, 0.17439091, 0.79215873],
    [-0.17500445, 0.19220488, 0.96562453],
    [0.50918069, -0.17409340, 0.84286803],
    [-0.31020115, -0.31660118, 0.89640333],
    [0.29588748, 0.18589214, 0.93696036],
    [0.51097962, 0.05899765, 0.85756580],
    [-0.18329657, 0.06229884, 0.98108166],
    [-0.51360334, -0.28130183, 0.81060526],
    [0.30640529, -0.07010121, 0.94931639],
    [0.28409783, 0.30349768, 0.90949304],
    [-0.31450962, -0.06640203, 0.94692897],
], dtype=np.float64)

SINGLE_PIXEL_NORMAL = np.array([0.0, 0.0, 1.0])


def single_pixel_cases():
    """Four 12-light observations: clean, shadow, highlight, and both."""
    j = np.arange(1, len(PSFCN_DIRECTIONS) + 1, dtype=np.float64)
    clean = PSFCN_DIRECTIONS @ SINGLE_PIXEL_NORMAL + 0.005 * np.sin(j)
    cases = {
        "clean": clean.copy(),
        "shadow": clean.copy(),
        "highlight": clean.copy(),
        "both": clean.copy(),
    }
    cases["shadow"][0] = 0.0
    cases["highlight"][1] += 0.7
    cases["both"][0] = 0.0
    cases["both"][1] += 0.7
    return cases


def run_single_pixel(q=0.20, strong_q=0.40):
    """Return the four cases with every method and its diagnostics."""
    case_values = single_pixel_cases()
    output = {}
    for name, values in case_values.items():
        output[name] = solve_methods(
            PSFCN_DIRECTIONS, values, PSFCN_IDS, q=q, strong_q=strong_q,
            diagnostics=True,
        )
    return case_values, output
