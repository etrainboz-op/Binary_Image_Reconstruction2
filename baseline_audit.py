
"""
baseline_audit.py
-----------------
Sequential version (no multiprocessing).

Uses optimized sa.py (run_SA).
"""

import numpy as np
import csv
import time

from skimage.draw import ellipse, polygon

from skeleton import verify_skeleton
from sa2 import projection_vector, run_SA
from metrics import evaluate


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

IMAGE_SIZE = 64
N_RUNS     = 10
M_ITER     = 1000
RESULTS_CSV = "baseline_results.csv"

RANDOM_BASE_SEED = 42


# ---------------------------------------------------------------------------
# Test image generation
# ---------------------------------------------------------------------------

def make_image_ellipse(n):
    F = np.zeros((n, n), dtype=bool)
    rr, cc = ellipse(n // 2, n // 2, n // 3, n // 4, shape=F.shape)
    F[rr, cc] = True
    return F


def make_image_two_objects(n):
    F = np.zeros((n, n), dtype=bool)
    rr, cc = ellipse(n // 2, n // 4, n // 5, n // 6, shape=F.shape)
    F[rr, cc] = True
    rr, cc = ellipse(n // 2, 3 * n // 4, n // 5, n // 6, shape=F.shape)
    F[rr, cc] = True
    return F


def make_example_image_one(n):
    F = np.zeros((n, n), dtype=bool)
    c = [0.8 * n, 0, 0, 0.2 * n, 0.95 * n, n, n, 0.9 * n]
    r = [0, 0.73 * n, 0.83 * n, n, n, 0.95 * n, 0.1 * n, 0]
    rr, cc = polygon(c, r, shape=F.shape)
    F[rr, cc] = True
    return F


def make_example_image_two(n):
    F = np.zeros((n, n), dtype=bool)
    c = [0.3 * n, 0.8 * n, n, n, 0.8 * n, 0.3 * n, 0, 0]
    r = [0.1 * n, 0.1 * n, 0.3 * n, 0.7 * n, 0.9 * n, 0.9 * n, 0.6 * n, 0.4 * n]
    rr, cc = polygon(c, r, shape=F.shape)
    F[rr, cc] = True
    return F


# ---------------------------------------------------------------------------
# Single run
# ---------------------------------------------------------------------------

def run_single(method_name, F, b_clean, alpha=0.5, C0=10, run_id=0):
    t0 = time.time()

    rng = np.random.default_rng(RANDOM_BASE_SEED + run_id)

    if method_name == "NSC":
        variant = "NSC"
        kwargs = {}

    elif method_name == "DSC":
        variant = "DSC"
        kwargs = {"C0": C0}

    elif method_name == "CEF":
        variant = "CEF"
        kwargs = {"alpha": alpha}

    else:
        raise ValueError(f"Unknown method: {method_name}")

    F_rec, _, _ = run_SA(
        F,
        b_clean,
        variant=variant,
        M=M_ITER,
        rng=rng,
        **kwargs
    )

    cpu_ms = (time.time() - t0) * 1000
    E, RME = evaluate(F, F_rec, b_clean)

    return E, RME, cpu_ms


# ---------------------------------------------------------------------------
# Multi-run experiment (SEQUENTIAL)
# ---------------------------------------------------------------------------

def run_experiment(method_name, F, b_clean, label, alpha=0.5, C0=10):

    Es, RMEs, CPUs = [], [], []

    for i in range(N_RUNS):
        E, RME, cpu = run_single(
            method_name,
            F,
            b_clean,
            alpha=alpha,
            C0=C0,
            run_id=i
        )

        Es.append(E)
        RMEs.append(RME)
        CPUs.append(cpu)

    result = {
        "image": label,
        "method":
            f"NSC" if method_name == "NSC" else
            f"DSC_C0={C0}" if method_name == "DSC" else
            f"CEF_a={alpha}",
        "E_mean":   np.mean(Es),
        "E_std":    np.std(Es),
        "RME_mean": np.mean(RMEs),
        "RME_std":  np.std(RMEs),
        "CPU_mean": np.mean(CPUs),
    }

    print(f"  {result['method']:15s}  "
          f"E={result['E_mean']:8.1f} (+/-{result['E_std']:6.1f})  "
          f"RME={result['RME_mean']:6.2f}% (+/-{result['RME_std']:5.2f})  "
          f"CPU={result['CPU_mean']:6.0f}ms")

    return result


# ---------------------------------------------------------------------------
# Main audit
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("BASELINE AUDIT -- zero noise, all methods, all images")
    print(f"Image size: {IMAGE_SIZE}x{IMAGE_SIZE}   "
          f"Runs: {N_RUNS}   Iterations: {M_ITER}")
    print("=" * 70)

    images = {
        "ellipse": make_image_ellipse(IMAGE_SIZE),
        "two_objects": make_image_two_objects(IMAGE_SIZE),
        "example_image_1": make_example_image_one(IMAGE_SIZE),
        "example_image_2": make_example_image_two(IMAGE_SIZE),
    }

    # --- Skeleton verification ---
    print("\n--- Step 1: Skeleton verification ---")
    for name, F in images.items():
        print(f"\nImage: {name}  foreground pixels: {F.sum()}")
        ok = verify_skeleton(F)
        if not ok:
            print("\n*** Fix skeleton.py before continuing ***")
            return

    print("\nAll skeleton checks passed.\n")

    # --- Methods ---
    methods = [
        ("NSC", dict()),
        ("DSC", dict(C0=1)),
        ("DSC", dict(C0=10)),
        ("CEF", dict(alpha=0.5)),
        ("CEF", dict(alpha=0.7)),
    ]

    all_results = []

    for img_name, F in images.items():
        b_clean = projection_vector(F.astype(int))

        print(f"\n{'='*70}")
        print(f"Image: {img_name}")
        print(f"Foreground pixels: {F.sum()}")
        print(f"{'='*70}")

        for method_name, kwargs in methods:
            result = run_experiment(
                method_name,
                F,
                b_clean,
                label=img_name,
                **kwargs
            )
            result["image"] = img_name
            all_results.append(result)

    # --- Save CSV ---
    fieldnames = ["image", "method", "E_mean", "E_std",
                  "RME_mean", "RME_std", "CPU_mean"]

    with open(RESULTS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\nResults saved to {RESULTS_CSV}")


if __name__ == "__main__":
    main()

