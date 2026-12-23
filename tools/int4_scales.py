"""Choose a signed INT4 scale per 32 weights by minimizing reconstruction error."""

import numpy as np


def fit_block_scales(blocks, initial):
    """Include the baseline scale and alternate rounding with least-squares fitting.

    The baseline only uses -7 through 7. A second start exploits the extra negative
    code on blocks whose largest-magnitude value is negative. Evaluate every
    candidate after rounding its scale to the actual on-disk precision.
    """
    result = initial.copy()
    for start in range(0, len(blocks), 8192):
        x = blocks[start : start + 8192]
        out = result[start : start + len(x)]
        best = np.full(len(x), np.inf)
        asymmetric = np.maximum(x.max(axis=1) / 7, -x.min(axis=1) / 8)
        for seed in (out.copy(), asymmetric, asymmetric * 0.9):
            scale = seed.astype("<f2")
            for _ in range(4):
                divisor = np.where(scale == 0, 1, scale).astype(np.float32)
                q = np.rint(x / divisor[:, None]).clip(-8, 7)
                error = np.sum((x - q * scale[:, None]) ** 2, axis=1)
                improved = error < best
                out[improved] = scale[improved]
                best[improved] = error[improved]
                norm = np.maximum(np.sum(q * q, axis=1), 1)
                scale = (np.sum(x * q, axis=1) / norm).astype("<f2")
    return result
