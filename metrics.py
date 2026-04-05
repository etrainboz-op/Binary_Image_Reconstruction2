"""
metrics.py
----------
Evaluation metrics matching the paper (Section 7).

E   = ||b - b'||_2          projection error
RME = (sum|p_i - p'_i| / sum(p_i)) * 100    pixel error (%)

These are computed against the CLEAN projection vector and ORIGINAL image,
regardless of whether the SA ran on noisy projections.
"""

import numpy as np
from sa import projection_vector


def compute_E(b_clean, F_reconstructed):
    """
    E = ||b_clean - b'||_2
    where b' are the projections of the reconstructed image.
    """
    b_rec = projection_vector(np.asarray(F_reconstructed, dtype=int))
    return float(np.linalg.norm(
        b_clean.astype(float) - b_rec.astype(float)
    ))


def compute_RME(F_original, F_reconstructed):
    """
    RME = (sum_i |p_i - p'_i| / sum_i p_i) * 100  (%)
    """
    F_orig = np.asarray(F_original, dtype=float)
    F_rec  = np.asarray(F_reconstructed, dtype=float)
    denom = F_orig.sum()
    if denom == 0:
        return 0.0
    return float(np.abs(F_orig - F_rec).sum() / denom * 100.0)


def evaluate(F_original, F_reconstructed, b_clean):
    """Return (E, RME) for a single reconstruction."""
    E   = compute_E(b_clean, F_reconstructed)
    RME = compute_RME(F_original, F_reconstructed)
    return E, RME
