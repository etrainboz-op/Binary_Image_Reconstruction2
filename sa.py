import numpy as np
from skeleton import compute_skeleton, reconstruct_from_skeleton
from collections import defaultdict

# ---------------------------------------------------------------------------
# Projections
# ---------------------------------------------------------------------------

# Compute horizontal and vertical projections of a binary image
def compute_projections(F):
    # Turns F into a 2D binary array of integers
    F = np.asarray(F, dtype=int)
    # Returns horizontal and vertical projections as 1D arrays
    return F.sum(axis=1), F.sum(axis=0)

# Creates projection vector
def projection_vector(F):
    # Calls function to compute projections
    H, V = compute_projections(F)
    # Concatenates horizontal and vertical projections into one vector
    return np.concatenate([H, V])



# ---------------------------------------------------------------------------
# Unified Energy
# ---------------------------------------------------------------------------

def compute_energy(F, b_target, mode="L2",
                   noise=None,
                   projection_mode="both"):

    H, V = compute_projections(F)

    if projection_mode == "both":
        b_current = np.concatenate([H, V])
    elif projection_mode == "H":
        b_current = H
        b_target = b_target[:len(H)]
    elif projection_mode == "V":
        b_current = V
        b_target = b_target[len(H):]
    else:
        raise ValueError("Invalid projection_mode")

    diff = b_current.astype(float) - b_target.astype(float)

    if mode == "L2":
        return float(np.dot(diff, diff))

    elif mode == "gaussian":
        diff = np.abs(diff)
        diff = np.maximum(0, diff - noise) ** 2
        return float(np.sum(diff))

    elif mode == "poisson":
        diff = np.abs(diff)
        sigma = np.sqrt(b_target / noise)
        diff = np.maximum(0, diff - sigma) ** 2
        return float(np.sum(diff))

    else:
        raise ValueError("Unknown energy mode")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def compute_label_bounds(skeleton_points, H, V, n):
    global_max = (n + 1) // 2 - 1
    bounds = {}
    for (r, c) in skeleton_points:
        bound = min(
            r, c,
            n - 1 - r,
            n - 1 - c,
            max(0, (int(H[r]) - 1) // 2),
            max(0, (int(V[c]) - 1) // 2),
            global_max,
        )
        bounds[(r, c)] = max(0, bound)
    return bounds


def build_neighbour_map(skeleton_points):
    pts = list(skeleton_points.keys())
    pt_set = set(pts)
    neighbours = {p: [] for p in pts}
    for p in pts:
        pr, pc = p
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                if 0 < abs(dr) + abs(dc) <= 2:
                    q = (pr + dr, pc + dc)
                    if q in pt_set:
                        neighbours[p].append(q)
    return neighbours


def g_skeletal(labels, neighbours):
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


def temperature(t, T0, Ts, M):
    return T0 * ((Ts / T0) ** (t / M))


def C_schedule(t, C0, Cs, M):
    return int(np.ceil(C0 * ((Cs / C0) ** (t / M))))


# ---------------------------------------------------------------------------
# MAIN SA
# ---------------------------------------------------------------------------

def run_SA(F_original,
           b_target,
           variant="NSC",
           projection_mode="both",
           M=50000,
           T0=10.0,
           Ts=0.001,
           alpha=0.5,
           C0=10,
           energy_mode="L2",
           noise=None,
           rng=None,
           verbose=False):

    if rng is None:
        rng = np.random.default_rng()

    n = F_original.shape[0]

    skel_pts, _ = compute_skeleton(F_original)
    if not skel_pts:
        return F_original.copy(), 0.0, []

    H_full, V_full = compute_projections(F_original)
    bounds = compute_label_bounds(skel_pts, H_full, V_full, n)
    neighbours = build_neighbour_map(skel_pts)
    pts = list(skel_pts.keys())

    labels = {p: 0 for p in pts}
    F_current = reconstruct_from_skeleton(labels, F_original.shape)

    def energy_fn(F):
        return compute_energy(
            F, b_target,
            mode=energy_mode,
            noise=noise,
            projection_mode=projection_mode
        )

    def combined_energy(labels, F):
        return alpha * energy_fn(F) + (1 - alpha) * g_skeletal(labels, neighbours)

    E_current = energy_fn(F_current) if variant != "CEF" else combined_energy(labels, F_current)

    E_best = E_current
    labels_best = labels.copy()

    history = []

    for t in range(M):

        p = pts[rng.integers(len(pts))]
        old_k = labels[p]
        max_k = bounds[p]

        if variant == "DSC":
            C = C_schedule(t, C0, 0.15, M)
            neighbour_ks = [labels[q] for q in neighbours[p]]
            if neighbour_ks:
                lo = max(0, max(neighbour_ks) - C)
                hi = min(max_k, min(neighbour_ks) + C)
            else:
                lo, hi = 0, max_k
        else:
            lo, hi = 0, max_k

        if lo > hi:
            continue

        new_k = int(rng.integers(lo, hi + 1))
        if new_k == old_k:
            continue

        labels[p] = new_k
        F_new = reconstruct_from_skeleton(labels, F_original.shape)

        if variant == "CEF":
            E_new = combined_energy(labels, F_new)
        else:
            E_new = energy_fn(F_new)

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

    F_best = reconstruct_from_skeleton(labels_best, F_original.shape)
    return F_best, E_best, history
