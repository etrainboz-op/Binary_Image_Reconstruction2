"""
baseline_audit.py
-----------------
Day 1 task: verify the core pipeline at zero noise.

Steps
-----
1. Generate two synthetic binary test images.
2. Verify the skeleton extraction/reconstruction cycle is pixel-perfect.
3. Run all five method configurations (NSC, DSC_1, DSC_10, CEF_0.5, CEF_0.7)
   on each image, 10 runs each.
4. Print E and RME (mean +/- std) for each configuration.
5. Compare to the paper's Tables 1-2 and flag anything unexpected.

Usage
-----
    python baseline_audit.py

To use smaller images for a quick test, set IMAGE_SIZE = 32 below.
For the paper's full size use IMAGE_SIZE = 256 (expect longer runtimes).
"""

import numpy as np
import csv
import time
from skimage.draw import ellipse, disk as sk_disk

from skeleton import compute_skeleton, verify_skeleton
from sa import projection_vector, run_NSC, run_DSC, run_CEF
from metrics import evaluate

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

IMAGE_SIZE = 64        # use 256 to match the paper; 64 is fast for auditing
N_RUNS     = 10        # 10 runs per configuration, matching the paper
M_ITER     = 20000     # 50000 in the paper; 20000 is fine for baseline audit
RESULTS_CSV = "baseline_results.csv"

RANDOM_BASE_SEED = 42  # base seed; each run uses RANDOM_BASE_SEED + run_index

# ---------------------------------------------------------------------------
# Test image generation
# ---------------------------------------------------------------------------

def make_image_ellipse(n):
    """Simple image: single filled ellipse (analogous to paper's 'one object')."""
    F = np.zeros((n, n), dtype=bool)
    rr, cc = ellipse(n // 2, n // 2, n // 3, n // 4, shape=F.shape)
    F[rr, cc] = True
    return F


def make_image_two_objects(n):
    """Two ellipses side by side (more complex skeleton)."""
    F = np.zeros((n, n), dtype=bool)
    rr, cc = ellipse(n // 2, n // 4, n // 5, n // 6, shape=F.shape)
    F[rr, cc] = True
    rr, cc = ellipse(n // 2, 3 * n // 4, n // 5, n // 6, shape=F.shape)
    F[rr, cc] = True
    return F


# ---------------------------------------------------------------------------
# Single run
# ---------------------------------------------------------------------------

def run_single(method_name, F, b_clean, seed, alpha=0.5, C0=10):
    """Run one SA configuration, return (E, RME, cpu_ms)."""
    rng = np.random.default_rng(seed)
    t0  = time.time()

    if method_name == "NSC":
        F_rec, _, _ = run_NSC(F, b_clean, M=M_ITER, rng=rng)
    elif method_name.startswith("DSC"):
        F_rec, _, _ = run_DSC(F, b_clean, C0=C0, M=M_ITER, rng=rng)
    elif method_name.startswith("CEF"):
        F_rec, _, _ = run_CEF(F, b_clean, alpha=alpha, M=M_ITER, rng=rng)
    else:
        raise ValueError(f"Unknown method: {method_name}")

    cpu_ms = (time.time() - t0) * 1000
    E, RME = evaluate(F, F_rec, b_clean)
    return E, RME, cpu_ms


# ---------------------------------------------------------------------------
# Multi-run experiment
# ---------------------------------------------------------------------------

def run_experiment(method_name, F, b_clean, label, alpha=0.5, C0=10):
    """
    Run N_RUNS independent runs of a method and print summary statistics.
    Returns a dict with all results.
    """
    Es, RMEs, CPUs = [], [], []
    for i in range(N_RUNS):
        seed = RANDOM_BASE_SEED + i
        E, RME, cpu = run_single(method_name, F, b_clean, seed,
                                  alpha=alpha, C0=C0)
        Es.append(E)
        RMEs.append(RME)
        CPUs.append(cpu)

    result = {
        "image":    label,
        "method":   method_name if method_name not in ("DSC", "CEF")
                    else f"{method_name}_C0={C0}" if method_name == "DSC"
                    else f"CEF_a={alpha}",
        "E_mean":   np.mean(Es),
        "E_std":    np.std(Es),
        "RME_mean": np.mean(RMEs),
        "RME_std":  np.std(RMEs),
        "CPU_mean": np.mean(CPUs),
    }

    print(f"  {result['method']:20s}  "
          f"E={result['E_mean']:8.1f} (+/-{result['E_std']:6.1f})  "
          f"RME={result['RME_mean']:6.2f}% (+/-{result['RME_std']:5.2f})  "
          f"CPU={result['CPU_mean']:6.0f}ms")
    return result


# ---------------------------------------------------------------------------
# Main audit
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("BASELINE AUDIT -- zero noise, all variants")
    print(f"Image size: {IMAGE_SIZE}x{IMAGE_SIZE}   "
          f"Runs: {N_RUNS}   Iterations: {M_ITER}")
    print("=" * 70)

    images = {
        "ellipse":     make_image_ellipse(IMAGE_SIZE),
        "two_objects": make_image_two_objects(IMAGE_SIZE),
    }

    # --- Step 1: Skeleton sanity check ---
    print("\n--- Step 1: Skeleton pixel-perfect verification ---")
    all_ok = True
    for name, F in images.items():
        print(f"\nImage: {name}  foreground pixels: {F.sum()}")
        ok = verify_skeleton(F)
        if not ok:
            all_ok = False
    if not all_ok:
        print("\n*** SKELETON VERIFICATION FAILED. Fix skeleton.py first. ***")
        return
    print("\nAll skeleton checks passed.\n")

    # --- Step 2: Run all SA variants ---
    methods = [
        ("NSC",  dict()),
        ("DSC",  dict(C0=1)),
        ("DSC",  dict(C0=10)),
        ("CEF",  dict(alpha=0.5)),
        ("CEF",  dict(alpha=0.7)),
    ]

    all_results = []

    for img_name, F in images.items():
        b_clean = projection_vector(F.astype(int))
        print(f"\n{'='*70}")
        print(f"Image: {img_name}")
        print(f"  Foreground pixels : {F.sum()}")
        H = b_clean[:IMAGE_SIZE]
        V = b_clean[IMAGE_SIZE:]
        print(f"  H range: [{H.min()}, {H.max()}]   "
              f"V range: [{V.min()}, {V.max()}]")
        print(f"{'='*70}")

        for method_name, kwargs in methods:
            result = run_experiment(method_name, F, b_clean,
                                    label=img_name, **kwargs)
            result["image"] = img_name
            all_results.append(result)

    # --- Step 3: Save to CSV ---
    fieldnames = ["image", "method", "E_mean", "E_std",
                  "RME_mean", "RME_std", "CPU_mean"]
    with open(RESULTS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\nResults saved to {RESULTS_CSV}")

    # --- Step 4: Comparison note ---
    print("\n--- Comparison with paper (Tables 1-2) ---")
    print("Note: the paper uses 256x256 images and M=50000 iterations.")
    print(f"This audit uses {IMAGE_SIZE}x{IMAGE_SIZE} and M={M_ITER}.")
    print("Expect qualitatively similar rankings of methods,")
    print("but lower absolute E values due to smaller images.")
    print("Key checks:")
    print("  - DSC_1 should have the lowest RME for simple images.")
    print("  - NSC should be fastest.")
    print("  - CEF should be slowest.")
    print("  - RME = 0 is possible for DSC_1 on simple convex images.")
    print("\nIf rankings are inverted or E/RME are orders of magnitude off,")
    print("debug sa.py before proceeding to noise experiments.")


if __name__ == "__main__":
    main()
