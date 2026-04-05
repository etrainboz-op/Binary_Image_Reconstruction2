"""
sa.py
-----
Simulated Annealing reconstruction variants.

Implements Algorithm 1 and the three variants from Section 6 of:
  Hantos, Ivan, Balazs & Palagyi (2015)
  Ann. Math. Artif. Intell. 75:195-216

Variants
--------
NSC  : No Skeletal Constraint  (Section 6, variant 1)
DSC  : Dynamic Skeletal Constraint  (Section 6, variant 2)
CEF  : Combined Energy Function  (Section 6, variant 3)

SA parameters (fixed as in the paper, Section 7.1)
---------------------------------------------------
T0 = 10       starting temperature
Ts = 0.001    controls cooling schedule shape
M  = 50000    max iterations  (reduce to 10000-20000 for quick tests)
"""

import numpy as np
from skeleton import compute_skeleton, reconstruct_from_skeleton, make_disk


# ---------------------------------------------------------------------------
# Projections and energy
# ---------------------------------------------------------------------------

def compute_projections(F):
    """Return (H, V): horizontal (row sums) and vertical (col sums)."""
    F = np.asarray(F, dtype=int)
    return F.sum(axis=1), F.sum(axis=0)


def projection_vector(F):
    """Concatenate H and V into the single vector b (length 2n)."""
    H, V = compute_projections(F)
    return np.concatenate([H, V])


def energy(b_target, F_current):
    """
    f(x) = ||Ax - b||^2_2  (Eq. 1, zero-noise case).
    Computed directly from projection sums -- no need to build A explicitly.
    """
    b_current = projection_vector(F_current)
    diff = b_current.astype(float) - b_target.astype(float)
    return float(np.dot(diff, diff))


# ---------------------------------------------------------------------------
# Label bounds (Lemmas 2 and 3)
# ---------------------------------------------------------------------------

def compute_label_bounds(skeleton_points, H, V, n):
    """
    For each skeletal point p=(i,j), compute the maximum allowed label
    from Lemmas 2 and 3.

    max_label(i,j) = min(i, j, n-1-i, n-1-j,
                         (H[i]-1)//2, (V[j]-1)//2,
                         floor((n+1)/2) - 1)

    All indices are 0-based here.
    """
    global_max = (n + 1) // 2 - 1   # Lemma 2 (floor((n+1)/2) - 1)
    bounds = {}
    for (r, c) in skeleton_points:
        bound = min(
            r,                          # distance to top
            c,                          # distance to left
            n - 1 - r,                  # distance to bottom
            n - 1 - c,                  # distance to right
            max(0, (int(H[r]) - 1) // 2),
            max(0, (int(V[c]) - 1) // 2),
            global_max,
        )
        bounds[(r, c)] = max(0, bound)
    return bounds


# ---------------------------------------------------------------------------
# Neighbour lookup (8-adjacent skeletal points, Manhattan distance <= 2)
# ---------------------------------------------------------------------------

def build_neighbour_map(skeleton_points):
    """
    For each skeletal point p, find all other skeletal points q with
    Manhattan distance d1(p, q) <= 2  (used for Theorem 1 / DSC / CEF).
    """
    pts = list(skeleton_points.keys())
    pt_set = set(pts)
    neighbours = {p: [] for p in pts}
    for p in pts:
        pr, pc = p
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                if abs(dr) + abs(dc) == 0:
                    continue
                if abs(dr) + abs(dc) <= 2:
                    q = (pr + dr, pc + dc)
                    if q in pt_set:
                        neighbours[p].append(q)
    return neighbours


# ---------------------------------------------------------------------------
# Image from label assignment
# ---------------------------------------------------------------------------

def image_from_labels(labels, shape):
    """Build binary image from a label dict {(r,c): k}."""
    return reconstruct_from_skeleton(labels, shape)


# ---------------------------------------------------------------------------
# Initialisation strategy
# ---------------------------------------------------------------------------

def initialise_labels(skeleton_points, bounds, neighbours):
    """
    Set initial labels so that Theorem 1 is locally satisfied for all
    8-adjacent pairs with Manhattan distance <= 2:
      d1(p, q) > |k_p - k_q|
    The simplest valid initialisation is all zeros (k_p = 0 for all p),
    which trivially satisfies the constraint since |0 - 0| = 0 < d1 >= 1.
    """
    return {p: 0 for p in skeleton_points}


# ---------------------------------------------------------------------------
# Cooling schedule
# ---------------------------------------------------------------------------

def temperature(t, T0=10.0, Ts=0.001, M=50000):
    """T(t) = T0 * (Ts/T0)^(t/M)  -- exponential cooling."""
    return T0 * ((Ts / T0) ** (t / M))


# ---------------------------------------------------------------------------
# g(x) for CEF: skeletal smoothness penalty
# ---------------------------------------------------------------------------

def g_skeletal(labels, neighbours):
    """
    g(x) = sum over pairs (p,q) with 0 < d1 <= 2 of h(k_p, k_q)
    where h(k_p, k_q) = 0 if |k_p - k_q| <= 1, else |k_p - k_q| / 2.
    Each pair counted once.
    """
    total = 0.0
    seen = set()
    for p, nbs in neighbours.items():
        for q in nbs:
            key = (min(p, q), max(p, q))
            if key in seen:
                continue
            seen.add(key)
            diff = abs(labels[p] - labels[q])
            if diff > 1:
                total += diff / 2.0
    return total


# ---------------------------------------------------------------------------
# VARIANT 1: NSC -- No Skeletal Constraint
# ---------------------------------------------------------------------------

def run_NSC(F_original, b_target, M=50000, T0=10.0, Ts=0.001,
            energy_fn=None, rng=None, verbose=False):
    """
    No Skeletal Constraint variant (Section 6, variant 1).

    Parameters
    ----------
    F_original : 2D bool array   -- original image (for skeleton extraction)
    b_target   : 1D int array    -- target projection vector (clean or noisy)
    M          : int             -- max iterations
    T0, Ts     : float           -- cooling schedule parameters
    energy_fn  : callable or None
        If None, uses standard squared projection error.
        If provided, called as energy_fn(b_target, F_current).
    rng        : numpy Generator  -- for reproducibility
    verbose    : bool

    Returns
    -------
    F_best     : 2D bool array   -- best reconstruction found
    E_best     : float           -- energy of best reconstruction
    history    : list of float   -- energy at each iteration (every 1000 steps)
    """
    if rng is None:
        rng = np.random.default_rng()

    n = F_original.shape[0]
    H_target = b_target[:n]
    V_target = b_target[n:]

    # Extract skeleton from the ORIGINAL image (skeleton is given as prior)
    skel_pts, _ = compute_skeleton(F_original)
    if not skel_pts:
        return F_original.copy(), 0.0, []

    bounds = compute_label_bounds(skel_pts, H_target, V_target, n)
    neighbours = build_neighbour_map(skel_pts)
    pts = list(skel_pts.keys())

    # Initialise
    labels = initialise_labels(skel_pts, bounds, neighbours)
    F_current = image_from_labels(labels, F_original.shape)

    _energy = energy_fn if energy_fn is not None else energy
    E_current = _energy(b_target, F_current)
    E_best = E_current
    labels_best = labels.copy()
    history = []

    for t in range(M):
        if E_current == 0:
            break

        # Pick a random skeletal point and propose a new label
        p = pts[rng.integers(len(pts))]
        old_k = labels[p]
        max_k = bounds[p]
        new_k = int(rng.integers(0, max_k + 1)) if max_k > 0 else 0
        if new_k == old_k:
            continue

        # Apply change and compute new energy
        labels[p] = new_k
        F_new = image_from_labels(labels, F_original.shape)
        E_new = _energy(b_target, F_new)

        delta_E = E_new - E_current
        T = temperature(t, T0, Ts, M)

        # Metropolis acceptance
        if delta_E < 0 or rng.random() < np.exp(-delta_E / (T + 1e-12)):
            F_current = F_new
            E_current = E_new
            if E_current < E_best:
                E_best = E_current
                labels_best = labels.copy()
        else:
            labels[p] = old_k   # revert

        if verbose and t % 1000 == 0:
            history.append(E_current)
            print(f"  NSC t={t:6d}  T={T:.4f}  E={E_current:.1f}")

    F_best = image_from_labels(labels_best, F_original.shape)
    return F_best, E_best, history


# ---------------------------------------------------------------------------
# VARIANT 2: DSC -- Dynamic Skeletal Constraint
# ---------------------------------------------------------------------------

def C_schedule(t, C0=10, Cs=0.15, M=50000):
    """C(t) = ceil( C0 * (Cs/C0)^(t/M) )  -- dynamic constraint (Section 6)."""
    return int(np.ceil(C0 * ((Cs / C0) ** (t / M))))


def run_DSC(F_original, b_target, C0=10, M=50000, T0=10.0, Ts=0.001,
            energy_fn=None, rng=None, verbose=False):
    """
    Dynamic Skeletal Constraint variant (Section 6, variant 2).

    C0 : starting constraint (paper uses C0=1, 5, 10; reported as DSC_1, DSC_5, DSC_10).
    """
    if rng is None:
        rng = np.random.default_rng()

    n = F_original.shape[0]
    H_target = b_target[:n]
    V_target = b_target[n:]

    skel_pts, _ = compute_skeleton(F_original)
    if not skel_pts:
        return F_original.copy(), 0.0, []

    bounds = compute_label_bounds(skel_pts, H_target, V_target, n)
    neighbours = build_neighbour_map(skel_pts)
    pts = list(skel_pts.keys())

    labels = initialise_labels(skel_pts, bounds, neighbours)
    F_current = image_from_labels(labels, F_original.shape)

    _energy = energy_fn if energy_fn is not None else energy
    E_current = _energy(b_target, F_current)
    E_best = E_current
    labels_best = labels.copy()
    history = []

    for t in range(M):
        if E_current == 0:
            break

        C = C_schedule(t, C0=C0, Cs=0.15, M=M)
        p = pts[rng.integers(len(pts))]
        old_k = labels[p]

        # Compute allowed range for k_p given the DSC constraint
        max_k = bounds[p]
        # k_p must satisfy |k_p - k_q| <= C for all 8-adjacent q
        neighbour_ks = [labels[q] for q in neighbours[p]]
        if neighbour_ks:
            lo = max(0, max(neighbour_ks) - C)
            hi = min(max_k, min(neighbour_ks) + C)
        else:
            lo, hi = 0, max_k

        if lo > hi:
            continue
        new_k = int(rng.integers(lo, hi + 1))
        if new_k == old_k:
            continue

        labels[p] = new_k
        F_new = image_from_labels(labels, F_original.shape)
        E_new = _energy(b_target, F_new)

        delta_E = E_new - E_current
        T = temperature(t, T0, Ts, M)

        if delta_E < 0 or rng.random() < np.exp(-delta_E / (T + 1e-12)):
            F_current = F_new
            E_current = E_new
            if E_current < E_best:
                E_best = E_current
                labels_best = labels.copy()
        else:
            labels[p] = old_k

        if verbose and t % 1000 == 0:
            history.append(E_current)
            print(f"  DSC(C0={C0}) t={t:6d}  C={C}  T={T:.4f}  E={E_current:.1f}")

    F_best = image_from_labels(labels_best, F_original.shape)
    return F_best, E_best, history


# ---------------------------------------------------------------------------
# VARIANT 3: CEF -- Combined Energy Function
# ---------------------------------------------------------------------------

def run_CEF(F_original, b_target, alpha=0.5, M=50000, T0=10.0, Ts=0.001,
            energy_fn=None, rng=None, verbose=False):
    """
    Combined Energy Function variant (Section 6, variant 3).

    f(x) = alpha * ||Ax - b||^2 + (1 - alpha) * g(x)

    alpha=1.0 is equivalent to NSC.
    Paper tests alpha in {0.3, 0.5, 0.7}.
    """
    if rng is None:
        rng = np.random.default_rng()

    n = F_original.shape[0]
    H_target = b_target[:n]
    V_target = b_target[n:]

    skel_pts, _ = compute_skeleton(F_original)
    if not skel_pts:
        return F_original.copy(), 0.0, []

    bounds = compute_label_bounds(skel_pts, H_target, V_target, n)
    neighbours = build_neighbour_map(skel_pts)
    pts = list(skel_pts.keys())

    labels = initialise_labels(skel_pts, bounds, neighbours)
    F_current = image_from_labels(labels, F_original.shape)

    _proj_energy = energy_fn if energy_fn is not None else energy

    def combined_energy(labels, F):
        E_proj = _proj_energy(b_target, F)
        E_skel = g_skeletal(labels, neighbours)
        return alpha * E_proj + (1.0 - alpha) * E_skel

    E_current = combined_energy(labels, F_current)
    E_best = E_current
    labels_best = labels.copy()
    history = []

    for t in range(M):
        p = pts[rng.integers(len(pts))]
        old_k = labels[p]
        max_k = bounds[p]
        new_k = int(rng.integers(0, max_k + 1)) if max_k > 0 else 0
        if new_k == old_k:
            continue

        labels[p] = new_k
        F_new = image_from_labels(labels, F_original.shape)
        E_new = combined_energy(labels, F_new)

        delta_E = E_new - E_current
        T = temperature(t, T0, Ts, M)

        if delta_E < 0 or rng.random() < np.exp(-delta_E / (T + 1e-12)):
            F_current = F_new
            E_current = E_new
            if E_current < E_best:
                E_best = E_current
                labels_best = labels.copy()
        else:
            labels[p] = old_k

        if verbose and t % 1000 == 0:
            history.append(E_current)
            print(f"  CEF(a={alpha}) t={t:6d}  T={T:.4f}  E={E_current:.4f}")

    F_best = image_from_labels(labels_best, F_original.shape)
    # Return projection-only energy for fair comparison
    proj_E = energy(b_target, F_best)
    return F_best, proj_E, history
