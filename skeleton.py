"""
skeleton.py
-----------
Morphological skeleton extraction and reconstruction.

Implements Equations 2-5 of:
  Hantos, Ivan, Balazs & Palagyi (2015)
  "Binary image reconstruction from a small number of projections
   and the morphological skeleton"
  Ann. Math. Artif. Intell. 75:195-216

Structuring element Y (Eq. 6):
  Y = { (-1,0), (0,-1), (0,0), (0,1), (1,0) }  -- the 4-connected cross
"""

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from collections import defaultdict


# ---------------------------------------------------------------------------
# Structuring element
# ---------------------------------------------------------------------------

Y_MASK = np.array([
    [0, 1, 0],
    [1, 1, 1],
    [0, 1, 0],
], dtype=bool)


# ---------------------------------------------------------------------------
# Disk cache (GLOBAL)
# ---------------------------------------------------------------------------

# Dictionary to hold all structuring elements created
_disk_cache = {}


# Makes structuring element for given radius
def make_disk(k):
    """Return disk of radius k."""
    # If disk has already been made, return disk
    if k in _disk_cache:
        return _disk_cache[k]

    # Creates grid of manhattan distances from center
    size = 2 * k + 1
    y, x = np.ogrid[:size, :size]
    cx = k
    # If values are less than radius, then value is set to true
    disk = (np.abs(x - cx) + np.abs(y - cx)) <= k

    # Sends disk to cache dictionary and returns it
    _disk_cache[k] = disk
    return disk


# ---------------------------------------------------------------------------
# Morphological skeleton
# ---------------------------------------------------------------------------


def compute_skeleton(F):
    """
    Compute morphological skeleton S(F, Y).
    """
    F = np.asarray(F, dtype=bool)

    skeleton_points = {}
    k = 0
    eroded_k = F.copy()

    Y = Y_MASK  # local reference for speed

    while True:
        eroded_k1 = binary_erosion(eroded_k, structure=Y, border_value=0)

        if not eroded_k1.any():
            coords = np.column_stack(np.nonzero(eroded_k))
            for r, c in coords:
                skeleton_points[(int(r), int(c))] = k
            K = k
            break

        dilated_k1 = binary_dilation(eroded_k1, structure=Y)
        S_k = eroded_k & ~dilated_k1

        coords = np.column_stack(np.nonzero(S_k))
        for r, c in coords:
            skeleton_points[(int(r), int(c))] = k

        eroded_k = eroded_k1
        k += 1

    return skeleton_points, K


# ---------------------------------------------------------------------------
# Reconstruction
# ---------------------------------------------------------------------------

def reconstruct_from_skeleton(skeleton_points, shape):
    """
    Reconstruct binary image from skeleton.
    """
    F_rec = np.zeros(shape, dtype=bool)

    # Group points by radius for efficiency
    groups = defaultdict(list)
    for (r, c), kp in skeleton_points.items():
        groups[kp].append((r, c))

    for kp, points in groups.items():
        disk = make_disk(kp)
        h, w = disk.shape
        ch, cw = h // 2, w // 2

        for (r, c) in points:
            r_start = r - ch
            c_start = c - cw

            # Clip to boundaries
            dr_start = max(0, -r_start)
            dc_start = max(0, -c_start)
            r0 = max(0, r_start)
            c0 = max(0, c_start)
            r1 = min(shape[0], r_start + h)
            c1 = min(shape[1], c_start + w)

            dr_end = dr_start + (r1 - r0)
            dc_end = dc_start + (c1 - c0)

            F_rec[r0:r1, c0:c1] |= disk[dr_start:dr_end, dc_start:dc_end]

    return F_rec


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_skeleton(F):
    skel, K = compute_skeleton(F)
    F_rec = reconstruct_from_skeleton(skel, F.shape)

    match = np.array_equal(F, F_rec)

    print(f"  Skeleton points : {len(skel)}")
    print(f"  Max label K     : {K}")
    print(f"  Pixel-perfect   : {match}")

    if not match:
        diff = np.sum(F != F_rec)
        print(f"  *** MISMATCH: {diff} pixels differ ***")

    return match


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    F_test = np.zeros((9, 9), dtype=bool)
    F_test[1:8, 1:8] = True

    print("=== Skeleton verification on 7x7 filled square ===")
    ok = verify_skeleton(F_test)

    F_L = np.zeros((10, 10), dtype=bool)
    F_L[1:8, 1:3] = True
    F_L[6:8, 1:8] = True

    print("\n=== Skeleton verification on L-shape ===")
    ok2 = verify_skeleton(F_L)

    if ok and ok2:
        print("\nAll sanity checks passed.")
    else:
        print("\nSanity check FAILED.")