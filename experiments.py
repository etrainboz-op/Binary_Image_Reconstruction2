
import numpy as np
import csv
import time
import sys

from sa2 import projection_vector, run_SA
from metrics import evaluate
from baseline_audit2 import (
    make_image_ellipse,
    make_image_two_objects,
    make_example_image_one,
    make_example_image_two
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

IMAGE_SIZE = 64
N_RUNS     = 10
M_ITER     = 1000

GAUS_CSV   = "gaussian_results.csv"
POIS_CSV   = "poisson_results.csv"
ONEPRO_CSV = "oneprojection_results.csv"
BASE_CSV  = "baseline_results.csv"

RANDOM_BASE_SEED = 42


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

images = {
    "ellipse": make_image_ellipse(IMAGE_SIZE),
    "two_objects": make_image_two_objects(IMAGE_SIZE),
    "example_image_1": make_example_image_one(IMAGE_SIZE),
    "example_image_2": make_example_image_two(IMAGE_SIZE)
}

methods = [
    ("NSC", dict()),
    ("DSC", dict(C0=1)),
    ("DSC", dict(C0=10)),
    ("CEF", dict(alpha=0.5)),
    ("CEF", dict(alpha=0.7)),
]


# ---------------------------------------------------------------------------
# Core runner (UPDATED)
# ---------------------------------------------------------------------------

def run_single(method_name, F, b_clean, projection_mode="both",
               energy_mode="L2", noise=None,
               alpha=0.5, C0=10, run_id=0):

    t0 = time.time()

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
        projection_mode=projection_mode,
        M=M_ITER,
        rng=None,
        energy_mode=energy_mode,
        noise=noise,
        **kwargs
    )

    cpu_ms = (time.time() - t0) * 1000
    E, RME = evaluate(F, F_rec, b_clean)

    return E, RME, cpu_ms


# ---------------------------------------------------------------------------
# Experiment loop
# ---------------------------------------------------------------------------

def run_experiment(method_name, F, b_clean, label,
                   energy_mode="L2", noise=None, projection_mode="both",
                   alpha=0.5, C0=10):

    Es, RMEs, CPUs = [], [], []

    for i in range(N_RUNS):
        E, RME, cpu = run_single(
            method_name,
            F,
            b_clean,
            projection_mode=projection_mode,
            energy_mode=energy_mode,
            noise=noise,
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
            "NSC" if method_name == "NSC" else
            f"DSC_C0={C0}" if method_name == "DSC" else
            f"CEF_a={alpha}",
        "projection_mode": projection_mode,
        "noise_mode": energy_mode,
        "noise": noise,
        "E_mean": np.mean(Es),
        "E_std": np.std(Es),
        "RME_mean": np.mean(RMEs),
        "RME_std": np.std(RMEs),
        "CPU_mean": np.mean(CPUs),
    }

    print(f"  {result['method']:15s}  "
          f"  Projection:{result['projection_mode']:6s}  "
          f"  {result['noise_mode']}:{result['noise']}        "
          f"E={result['E_mean']:8.1f} (+/-{result['E_std']:6.1f})  "
          f"RME={result['RME_mean']:6.2f}% (+/-{result['RME_std']:5.2f})  "
          f"CPU={result['CPU_mean']:6.0f}ms")

    return result



# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------

def baseline():
    print("=" * 70)
    print("BASELINE -- no noise, all methods, all images")
    print(f"Image size: {IMAGE_SIZE}x{IMAGE_SIZE}   "
          f"Runs: {N_RUNS}   Iterations: {M_ITER}")
    print("=" * 70)

    results = []

    for img_name, F in images.items():
        b_clean = projection_vector(F.astype(int))

        print(f"\n{'='*70}")
        print(f"Image: {img_name}")
        print(f"Foreground pixels: {F.sum()}")
        print(f"{'='*70}")

        for method_name, kwargs in methods:
            res = run_experiment(
                method_name, F, b_clean, img_name,
                energy_mode="L2", projection_mode="both",
                noise=None,
                **kwargs
            )
            results.append(res)

    save(results, BASE_CSV)


# ---------------------------------------------------------------------------
# Gaussian
# ---------------------------------------------------------------------------

def gaussian():
    print("=" * 70)
    print("GAUSSIAN NOISE -- all methods, all images")
    print(f"Image size: {IMAGE_SIZE}x{IMAGE_SIZE}   "
          f"Runs: {N_RUNS}   Iterations: {M_ITER}")
    print("=" * 70)

    sigmas = [1, 2, 5, 10, 20]
    results = []

    for img_name, F in images.items():
        b_clean = projection_vector(F.astype(int))

        print(f"\n{'='*70}")
        print(f"Image: {img_name}")
        print(f"Foreground pixels: {F.sum()}")
        print(f"{'='*70}")

        for sigma in sigmas:
            for method_name, kwargs in methods:
                res = run_experiment(
                    method_name, F, b_clean, img_name,
                    energy_mode="gaussian", projection_mode="both",
                    noise=sigma,
                    **kwargs
                )
                results.append(res)

    save(results, GAUS_CSV)


# ---------------------------------------------------------------------------
# Poisson
# ---------------------------------------------------------------------------

def poisson():
    print("=" * 70)
    print("POISSON NOISE -- all methods, all images")
    print(f"Image size: {IMAGE_SIZE}x{IMAGE_SIZE}   "
          f"Runs: {N_RUNS}   Iterations: {M_ITER}")
    print("=" * 70)

    lambdas = [0.1, 0.5, 1, 2, 5]
    results = []

    for img_name, F in images.items():
        b_clean = projection_vector(F.astype(int))

        print(f"\n{'='*70}")
        print(f"Image: {img_name}")
        print(f"Foreground pixels: {F.sum()}")
        print(f"{'='*70}")

        for lam in lambdas:
            for method_name, kwargs in methods:
                res = run_experiment(
                    method_name, F, b_clean, img_name,
                    energy_mode="poisson", projection_mode="both",
                    noise=lam,
                    **kwargs
                )
                results.append(res)

    save(results, POIS_CSV)


# ---------------------------------------------------------------------------
# One projection
# ---------------------------------------------------------------------------

def one_projection():
    print("=" * 70)
    print("ONE PROJECTION TESTS -- zero noise, all methods, all images")
    print(f"Image size: {IMAGE_SIZE}x{IMAGE_SIZE}   "
          f"Runs: {N_RUNS}   Iterations: {M_ITER}")
    print("=" * 70)

    results = []

    for img_name, F in images.items():
        b_clean = projection_vector(F.astype(int))

        print(f"\n{'='*70}")
        print(f"Image: {img_name}")
        print(f"Foreground pixels: {F.sum()}")
        print(f"{'='*70}")

        H = b_clean[:IMAGE_SIZE]
        V = b_clean[IMAGE_SIZE:]

        for pro_name, b_one in [("H", H), ("V", V)]:
            for method_name, kwargs in methods:

                res = run_experiment(
                    method_name,
                    F,
                    b_clean,
                    img_name,
                    energy_mode="L2",
                    projection_mode=pro_name,
                    **kwargs
                )
                results.append(res)

    save(results, ONEPRO_CSV)


# ---------------------------------------------------------------------------
# Save helper
# ---------------------------------------------------------------------------

def save(results, filename):
    if not results:
        return

    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved: {filename}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if "--gaussian" in sys.argv:
        gaussian()
    elif "--poisson" in sys.argv:
        poisson()
    elif "--onepro" in sys.argv:
        one_projection()
    elif "--baseline" in sys.argv:
        baseline()
    else:
        print("Usage: --baseline | --gaussian | --poisson | --onepro")

