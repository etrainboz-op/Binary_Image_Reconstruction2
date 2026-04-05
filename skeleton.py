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


# ---------------------------------------------------------------------------
# Structuring element
# ---------------------------------------------------------------------------

# Y as a 3x3 binary mask (the 4-connected cross, Eq. 6)
Y_MASK = np.array([
    [0, 1, 0],
    [1, 1, 1],
    [0, 1, 0],
], dtype=bool)


def make_disk(k):
    """
    Compute Y^k: the cross structuring element dilated k times (Eq. 2).

    Y is the 4-connected cross, so Y^k = L1 ball of radius k:
        Y^k = { (r, c) : |r| + |c| <= k }
    which is a diamond of half-width k, represented on a (2k+1)x(2k+1) canvas.

    Y^0 is a single True pixel (the origin).
    """
    if k == 0:
        return np.array([[True]], dtype=bool)
    size = 2 * k + 1
    canvas = np.zeros((size, size), dtype=bool)
    cx = k  # centre
    for r in range(size):
        for c in range(size):
            if abs(r - cx) + abs(c - cx) <= k:
                canvas[r, c] = True
    return canvas


# ---------------------------------------------------------------------------
# Morphological skeleton (Eq. 3)
# ---------------------------------------------------------------------------

def compute_skeleton(F):
    """
    Compute the morphological skeleton S(F, Y) of a binary image F.

    Uses iterative single-step erosion by Y at each level, which is
    equivalent to eroding by Y^k but far faster than building disk
    structures of growing size.

    Returns
    -------
    skeleton_points : dict  mapping (row, col) -> skeletal label k_p
    K : int                 radius of the largest inscribed disk
    """
    F = np.asarray(F, dtype=bool)
    skeleton_points = {}
    k = 0
    eroded_k = F.copy()   # F eroded by Y^0 = F

    while True:
        # F eroded by Y^(k+1) = (F eroded by Y^k) eroded by Y
        eroded_k1 = binary_erosion(eroded_k, structure=Y_MASK, border_value=0)

        if not eroded_k1.any():
            # No more erosion possible: entire eroded_k goes into S_K
            for (r, c) in zip(*np.where(eroded_k)):
                if (int(r), int(c)) not in skeleton_points:
                    skeleton_points[(int(r), int(c))] = k
            K = k
            break

        # S_k = eroded_k \ (eroded_k1 dilated by Y)
        dilated_k1 = binary_dilation(eroded_k1, structure=Y_MASK)
        S_k = eroded_k & ~dilated_k1

        for (r, c) in zip(*np.where(S_k)):
            if (int(r), int(c)) not in skeleton_points:
                skeleton_points[(int(r), int(c))] = k

        eroded_k = eroded_k1
        k += 1

    return skeleton_points, K


# ---------------------------------------------------------------------------
# Reconstruction from labelled skeleton (Eq. 5)
# ---------------------------------------------------------------------------

def reconstruct_from_skeleton(skeleton_points, shape):
    """
    Reconstruct a binary image from a labelled skeleton (Eq. 5).

    F = union_{p in S(F,Y)} { p + Y^{k_p} }

    Parameters
    ----------
    skeleton_points : dict
        Maps (row, col) -> skeletal label k_p.
    shape : tuple (n_rows, n_cols)
        Size of the output image.

    Returns
    -------
    F_rec : 2D numpy bool array
        The reconstructed binary image.
    """
    F_rec = np.zeros(shape, dtype=bool)

    for (r, c), kp in skeleton_points.items():
        disk = make_disk(kp)
        h, w = disk.shape
        # Centre of disk is at (h//2, w//2)
        ch, cw = h // 2, w // 2

        # Compute slice positions in the output image
        r_start = r - ch
        c_start = c - cw

        # Clip to image boundaries
        dr_start = max(0, -r_start)
        dc_start = max(0, -c_start)
        r_start_clipped = max(0, r_start)
        c_start_clipped = max(0, c_start)
        r_end_clipped = min(shape[0], r_start + h)
        c_end_clipped = min(shape[1], c_start + w)
        dr_end = dr_start + (r_end_clipped - r_start_clipped)
        dc_end = dc_start + (c_end_clipped - c_start_clipped)

        F_rec[r_start_clipped:r_end_clipped,
              c_start_clipped:c_end_clipped] |= \
            disk[dr_start:dr_end, dc_start:dc_end]

    return F_rec


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

def verify_skeleton(F):
    """
    Extract the skeleton from F, then reconstruct and compare.
    Returns True if the reconstruction is pixel-perfect.
    This is the critical Day-1 sanity check.
    """
    F = np.asarray(F, dtype=bool)
    skel, K = compute_skeleton(F)
    F_rec = reconstruct_from_skeleton(skel, F.shape)
    match = np.array_equal(F, F_rec)
    n_skel = len(skel)
    print(f"  Skeleton points : {n_skel}")
    print(f"  Max label K     : {K}")
    print(f"  Pixel-perfect   : {match}")
    if not match:
        diff = np.sum(F != F_rec)
        print(f"  *** MISMATCH: {diff} pixels differ ***")
    return match


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Small hand-checkable test: a 7x7 filled square
    F_test = np.zeros((9, 9), dtype=bool)
    F_test[1:8, 1:8] = True

    print("=== Skeleton verification on 7x7 filled square ===")
    ok = verify_skeleton(F_test)

    # Slightly more complex: an L-shape
    F_L = np.zeros((10, 10), dtype=bool)
    F_L[1:8, 1:3] = True   # vertical bar
    F_L[6:8, 1:8] = True   # horizontal bar

    print("\n=== Skeleton verification on L-shape ===")
    ok2 = verify_skeleton(F_L)

    if ok and ok2:
        print("\nAll sanity checks passed. skeleton.py is ready.")
    else:
        print("\nSanity check FAILED. Debug skeleton.py before proceeding.")
