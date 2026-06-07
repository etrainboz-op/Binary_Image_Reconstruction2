"""
plots.py
--------
Reads experiment result CSVs and saves all figures as PNG files
into the project folder. Open any PNG by clicking it in VS Code's
file panel, or double-clicking in Finder.

Usage
-----
    python3 plots.py

Expects these CSV files to exist (produced by baseline_audit.py
and experiments.py):
    baseline_results.csv        -- zero-noise baseline
    gaussian_results.csv        -- Gaussian noise experiments  (Week 1)
    poisson_results.csv         -- Poisson noise experiments   (Week 1)
    oneprojection_results.csv   -- one-projection experiments  (Week 2)

If a CSV is missing the corresponding plot is skipped with a warning.

All figures are saved to the figures/ subfolder.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # no display needed -- saves to file
import matplotlib.pyplot as plt
import csv
import sys

from skeleton import compute_skeleton, reconstruct_from_skeleton
from metrics import evaluate
from baseline_audit import make_example_image_one, make_example_image_two, make_image_ellipse, make_image_two_objects
from sa2 import compute_label_bounds, build_neighbour_map, temperature, C_schedule, g_skeletal, compute_energy, compute_projections, projection_vector
# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

FIGURES_DIR = "figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

# Consistent colours and markers for each method across all plots
METHOD_STYLE = {
    "NSC":       dict(color="#1f77b4", marker="o", linestyle="-"),
    "DSC_C0=1":     dict(color="#2ca02c", marker="s", linestyle="-"),
    "DSC_C0=10":    dict(color="#98df8a", marker="s", linestyle="--"),
    "CEF_a=0.5":   dict(color="#ff7f0e", marker="^", linestyle="-"),
    "CEF_a=0.7":   dict(color="#ffbb78", marker="^", linestyle="--"),
    "NSC_dz":    dict(color="#d62728", marker="D", linestyle="-"),  # dead-zone
}

METHOD_LABEL = {
    "NSC":     "NSC",
    "DSC_C0=1":   "DSC (C=1)",
    "DSC_C0=10":  "DSC (C=10)",
    "CEF_a=0.5": r"CEF ($\alpha$=0.5)",
    "CEF_a=0.7": r"CEF ($\alpha$=0.7)",
    "NSC_dz":  "NSC + dead-zone",
}

# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

def load_csv(path):
    """Load a CSV into a list of dicts. Returns [] if file not found."""
    if not os.path.exists(path):
        print(f"  [skip] {path} not found")
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def get_methods(rows):
    """Return unique method names preserving insertion order."""
    seen = {}
    for r in rows:
        seen[r["method"]] = True
    return list(seen)


def get_images(rows):
    seen = {}
    for r in rows:
        seen[r["image"]] = True
    return list(seen)


# ---------------------------------------------------------------------------
# Plot 1: Baseline bar chart (zero noise)
# ---------------------------------------------------------------------------

def plot_baseline(rows, image_name):
    """Bar chart of RME per method for one image at zero noise."""
    methods = [r["method"] for r in rows if r["image"] == image_name]
    rmes    = [float(r["RME_mean"]) for r in rows if r["image"] == image_name]
    errs    = [float(r["RME_std"])  for r in rows if r["image"] == image_name]

    if not methods:
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = [METHOD_STYLE.get(m, {}).get("color", "#888888") for m in methods]
    bars = ax.bar(methods, rmes, yerr=errs, capsize=4,
                  color=colors, edgecolor="black", linewidth=0.7)

    ax.set_title(f"Baseline (zero noise) — {image_name}", fontsize=13)
    ax.set_ylabel("RME (%)", fontsize=11)
    ax.set_xlabel("Method", fontsize=11)
    ax.set_ylim(bottom=0)
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    plt.tight_layout()

    fname = os.path.join(FIGURES_DIR, f"baseline_{image_name}.png")
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"  Saved: {fname}")


# ---------------------------------------------------------------------------
# Plot 2: Noise experiment line plot (E and RME vs noise level)
# ---------------------------------------------------------------------------

def plot_noise_results(rows, image_name, noise_col, noise_label,
                       title_prefix, file_prefix):
    """
    Line plot of E and RME vs noise level for all methods on one image.

    noise_col   : column name for the x-axis (e.g. "sigma" or "lambda")
    noise_label : x-axis label string
    """
    img_rows = [r for r in rows if r["image"] == image_name]
    if not img_rows:
        return

    methods = get_methods(img_rows)

    # Get sorted unique noise levels
    noise_levels = sorted(set(float(r[noise_col]) for r in img_rows))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"{title_prefix} — {image_name}", fontsize=13)

    for metric, ax, ylabel in [
        ("E_mean",   axes[0], "Projection error E"),
        ("RME_mean", axes[1], "RME (%)"),
    ]:
        std_col = metric.replace("mean", "std")
        for m in methods:
            m_rows = [r for r in img_rows if r["method"] == m]
            xs = sorted(set(float(r[noise_col]) for r in m_rows))
            ys = []
            es = []
            for x in xs:
                match = [r for r in m_rows if float(r[noise_col]) == x]
                if match:
                    ys.append(float(match[0][metric]))
                    es.append(float(match[0][std_col]))

            #style = METHOD_STYLE.get(m, dict(color="#888888", marker="o", linestyle="-"))
            style = METHOD_STYLE[m]
            
            label = METHOD_LABEL.get(m, m)
            ax.errorbar(xs, ys, yerr=es,
                        label=label,
                        color=style["color"],
                        marker=style["marker"],
                        linestyle=style["linestyle"],
                        linewidth=1.8,
                        markersize=6,
                        capsize=4)

        ax.set_xlabel(noise_label, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.legend(fontsize=9)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fname = os.path.join(FIGURES_DIR,
                         f"{file_prefix}_{image_name}.png")
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"  Saved: {fname}")


# ---------------------------------------------------------------------------
# Plot 3: One-projection vs two-projection comparison
# ---------------------------------------------------------------------------

def plot_projection_comparison(rows_2proj, rows_1proj, image_name):
    def extract(rows, label):
        img_rows = [
            r for r in rows
            if r["image"] == image_name and r["projection_mode"] == label
        ]

        methods = [r["method"] for r in img_rows]
        means   = [float(r["RME_mean"]) for r in img_rows]
        stds    = [float(r["RME_std"]) for r in img_rows]

        return methods, means, stds

    m2, y2, e2 = extract(rows_2proj, "both")
    mH, yH, eH = extract(rows_1proj, "H")
    mV, yV, eV = extract(rows_1proj, "V")

    if not m2 and not mH and not mV:
        return

    # Assume all have same method ordering
    methods = m2 if m2 else mH

    x = np.arange(len(methods))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(x - width, y2, width, yerr=e2, label="Both", capsize=4)
    ax.bar(x,         yH, width, yerr=eH, label="H only", capsize=4)
    ax.bar(x + width, yV, width, yerr=eV, label="V only", capsize=4)

    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=30)

    ax.set_title(f"Projection comparison — {image_name}")
    ax.set_ylabel("RME (%)")
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    fname = os.path.join(FIGURES_DIR, f"proj_comparison_{image_name}.png")
    fig.savefig(fname, dpi=150)
    plt.close(fig)

    print(f"Saved: {fname}")


# ---------------------------------------------------------------------------
# Plot 4: Visual reconstruction grid
# ---------------------------------------------------------------------------

def plot_reconstruction_grid(F_original, reconstructions, noise_labels,
                              method_labels, image_name, file_suffix=""):
    """
    Save a grid of binary images.
    reconstructions[i][j] = 2D numpy array for noise level i, method j.
    Row 0 = original (repeated). Rows 1+ = noise levels.
    """
    n_noise   = len(reconstructions)
    n_methods = len(reconstructions[0]) if reconstructions else 0
    n_cols    = n_methods + 1   # +1 for original column

    fig, axes = plt.subplots(n_noise, n_cols, figsize=(2.5 * n_cols, 2.5 * n_noise))

    # Handle single-row case
    if n_noise == 1:
        axes = [axes]

    for i, (row_axes, row_label) in enumerate(zip(axes, noise_labels)):
        # First column: original
        row_axes[0].imshow(F_original, cmap="gray_r", vmin=0, vmax=1)
        row_axes[0].set_title("Original" if i == 0 else "", fontsize=9)
        row_axes[0].set_ylabel(row_label, fontsize=9)
        row_axes[0].axis("off")

        # Remaining columns: reconstructions
        for j, (ax, rec) in enumerate(zip(row_axes[1:], reconstructions[i])):
            ax.imshow(rec, cmap="gray_r", vmin=0, vmax=1)
            if i == 0:
                ax.set_title(method_labels[j], fontsize=9)
            ax.axis("off")

    plt.suptitle(f"Reconstruction grid — {image_name}", fontsize=12, y=1.01)
    plt.tight_layout()
    fname = os.path.join(FIGURES_DIR,
                         f"grid_{image_name}{file_suffix}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Generating all figures → figures/ folder")
    print("=" * 60)

    # --- Baseline ---
    print("\n[1] Baseline (zero noise)")
    baseline_rows = load_csv("baseline_results.csv")
    if baseline_rows:
        for img in get_images(baseline_rows):
            plot_baseline(baseline_rows, img)

    # --- Gaussian noise ---
    print("\n[2] Gaussian noise")
    gauss_rows = load_csv("gaussian_results.csv")
    if gauss_rows:
        for img in get_images(gauss_rows):
            plot_noise_results(
                gauss_rows, img,
                noise_col="noise",
                noise_label=r"Noise level $\sigma$",
                title_prefix="Gaussian noise",
                file_prefix="gaussian"
            )

    # --- Poisson noise ---
    print("\n[3] Poisson noise")
    poisson_rows = load_csv("poisson_results.csv")
    if poisson_rows:
        for img in get_images(poisson_rows):
            plot_noise_results(
                poisson_rows, img,
                noise_col="noise",
                noise_label=r"Intensity $\lambda$ (lower = noisier)",
                title_prefix="Poisson noise",
                file_prefix="poisson"
            )

    # --- One-projection comparison ---
    print("\n[4] One vs two projections")
    one_rows = load_csv("oneprojection_results.csv")
    if one_rows and baseline_rows:
        for img in get_images(baseline_rows):
            plot_projection_comparison(
                baseline_rows, one_rows,
                image_name=img,
            )

    print("\nDone. Open the figures/ folder in VS Code to view all plots.")
    print("Click any .png file in the left file panel to preview it.")


if __name__ == "__main__" and "--all" in sys.argv:
    main()




# ---------------------------------------------------------------------------
# Plot 6: Object + projections + skeleton (diagnostic / poster figure)
# ---------------------------------------------------------------------------

def plot_object_projections_skeleton(F, image_name):

    F = np.asarray(F, dtype=bool)
    n_rows, n_cols = F.shape

    H = F.astype(int).sum(axis=1)   # horizontal projection: one value per row
    V = F.astype(int).sum(axis=0)   # vertical projection: one value per col

    skel, K = compute_skeleton(F)
    skel_pts    = list(skel.keys())
    skel_labels = list(skel.values())

    # Grid: 2 rows x 3 cols with size ratios
    fig = plt.figure(figsize=(14, 6))
    gs  = fig.add_gridspec(
        2, 3,
        width_ratios  = [1, 4, 4],
        height_ratios = [1, 4],
        hspace=0.05, wspace=0.05
    )

    ax_v    = fig.add_subplot(gs[0, 1])   # V projection above image
    ax_h    = fig.add_subplot(gs[1, 0])   # H projection left of image
    ax_img  = fig.add_subplot(gs[1, 1])   # original image (centre)
    ax_skel = fig.add_subplot(gs[1, 2])   # skeleton (right)

    fig.suptitle(
        f"Diagnostic: {image_name}  "
        f"({n_rows}×{n_cols} px,  {F.sum()} foreground,  "
        f"{len(skel_pts)} skeletal points,  max label K={K})",
        fontsize=11, y=1.01
    )

    # --- V projection: bars above the image, one per column ---
    ax_v.bar(np.arange(n_cols), V, color="#ff7f0e", width=0.8, edgecolor="none")
    ax_v.set_xlim(-0.5, n_cols - 0.5)
    ax_v.set_ylim(bottom=0)
    ax_v.set_ylabel("V (col sum)", fontsize=9)
    ax_v.tick_params(labelbottom=False, bottom=False)
    ax_v.set_title("Vertical projection V", fontsize=10, fontweight="bold")
    ax_v.grid(axis="y", alpha=0.3)

    # --- H projection: horizontal bars to the left, one per row ---
    ax_h.barh(np.arange(n_rows), H, color="#1f77b4", height=0.8, edgecolor="none")
    ax_h.set_ylim(n_rows - 0.5, -0.5)   # row 0 at top, matching image
    ax_h.set_xlim(left=0)
    ax_h.invert_xaxis()                  # bars grow leftward from image
    ax_h.set_xlabel("H (row sum)", fontsize=9)
    ax_h.yaxis.set_label_position("left")
    ax_h.set_ylabel("Horizontal projection H", fontsize=10, fontweight="bold")
    ax_h.tick_params(labelleft=False, left=False)
    ax_h.grid(axis="x", alpha=0.3)

    # --- Original image (centre) ---
    ax_img.imshow(F, cmap="gray_r", vmin=0, vmax=1, origin="upper",
                  aspect="equal")
    ax_img.set_title("Original image", fontsize=10, fontweight="bold", y=0.93)
    ax_img.tick_params(labelbottom=False, labelleft=False,
                       bottom=False, left=False)
    ax_img.set_xlim(-0.5, n_cols - 0.5)
    ax_img.set_ylim(n_rows - 0.5, -0.5)

    # --- Skeleton (right) ---
    ax_skel.imshow(F, cmap="gray_r", vmin=0, vmax=1,
                   origin="upper", alpha=0.35, aspect="equal")
    if skel_pts:
        rs = [p[0] for p in skel_pts]
        cs = [p[1] for p in skel_pts]
        sc = ax_skel.scatter(cs, rs, c=skel_labels, cmap="plasma",
                             s=55, zorder=3,
                             edgecolors="black", linewidths=0.3)
        cbar = fig.colorbar(sc, ax=ax_skel, fraction=0.046, pad=0.04)
        cbar.set_label("Label $k_p$", fontsize=8)
    ax_skel.set_title(
        f"Skeleton  ({len(skel_pts)} pts, K={K})",
        fontsize=10, fontweight="bold"
    )
    ax_skel.tick_params(labelbottom=False, labelleft=False,
                        bottom=False, left=False)
    ax_skel.set_xlim(-0.5, n_cols - 0.5)
    ax_skel.set_ylim(n_rows - 0.5, -0.5)

    plt.tight_layout()
    fname = os.path.join(FIGURES_DIR, f"diagnostic_{image_name}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}")


# ---------------------------------------------------------------------------
# Run diagnostics: python3 plots.py --diagnostic
# ---------------------------------------------------------------------------

if __name__ == "__main__" and "--diagnostic" in sys.argv:
    print("=" * 60)
    print("Generating diagnostic figures (image + projections + skeleton)")
    print("=" * 60)

    SIZE = 48

    F1 = make_image_ellipse(SIZE)
    F2 = make_image_two_objects(SIZE)
    F3 = make_example_image_one(SIZE)
    F4 = make_example_image_two(SIZE)

    print("\n[1] Ellipse")
    plot_object_projections_skeleton(F1, "ellipse")
    print("\n[2] Two objects")
    plot_object_projections_skeleton(F2, "two_objects")
    print("\n[2] Ex img 1")
    plot_object_projections_skeleton(F3, "Ex_img_1")
    print("\n[2] Ex img 2")
    plot_object_projections_skeleton(F4, "Ex_img_2")
    print("\nDone. Check the figures/ folder.")


# ---------------------------------------------------------------------------
# Plot 7: SA reconstruction sequence
# Shows the algorithm state at key iteration snapshots
# ---------------------------------------------------------------------------

def plot_reconstruction_sequence(F_original,
                                 b_target,
                                 variant="NSC",
                                 projection_mode="both",
                                 M=20000,
                                 n_snapshots=6,
                                 image_name="image",
                                 T0=10.0,
                                 Ts=0.001,
                                 alpha=0.5,
                                 C0=10,
                                 energy_mode="L2",
                                 noise=None):

    rng = np.random.default_rng()
    F_original = np.asarray(F_original, dtype=bool)
    n = F_original.shape[0]

    if variant == "CEF":
        var_name = f"CEF_a={alpha}"
    elif variant == "DSC":
        var_name = f"DSC_C={C0}"
    else:
        var_name = "NSC"

    if projection_mode == "H":
        pro_mode_name = "H_projection"
    elif projection_mode == "V":
        pro_mode_name = "V_projection"
    else:
        pro_mode_name = "both_projections"
    
    noise_name = f"{energy_mode}={noise}" if noise is not None else "noiseless"

    # --- Skeleton + bounds ---
    skel_pts, _ = compute_skeleton(F_original)
    pts = list(skel_pts.keys())

    H_full, V_full = compute_projections(F_original)
    bounds = compute_label_bounds(skel_pts, H_full, V_full, n)
    neighbours = build_neighbour_map(skel_pts)

    # --- Energy ---
    def energy_fn(F):
        return compute_energy(
            F, b_target,
            mode=energy_mode,
            noise=noise,
            projection_mode=projection_mode
        )

    def combined_energy(labels, F):
        return alpha * energy_fn(F) + (1 - alpha) * g_skeletal(labels, neighbours)

    # --- Checkpoints (log spacing) ---
    checkpoints = [0]
    for i in range(1, n_snapshots - 1):
        frac = (i / (n_snapshots - 1)) ** 3
        checkpoints.append(max(checkpoints[-1] + 1, int(frac * M)))
    checkpoints.append(M)

    # --- Init ---
    labels = {p: 0 for p in pts}
    F_current = reconstruct_from_skeleton(labels, F_original.shape)

    if variant == "CEF":
        E_current = combined_energy(labels, F_current)
    else:
        E_current = energy_fn(F_current)

    snapshots = []

    def snap(t):
        F_s = reconstruct_from_skeleton(labels, F_original.shape)
        E_s = energy_fn(F_s)
        _, RME = evaluate(F_original, F_s, b_target)
        snapshots.append((t, dict(labels), F_s.copy(), E_s, RME))

    snap(0)
    next_cp = 1

    # ------------------------------------------------------------------
    #  MAIN SA LOOP (same as your run_SA)
    # ------------------------------------------------------------------
    for t in range(1, M + 1):

        p = pts[rng.integers(len(pts))]
        old_k = labels[p]
        max_k = bounds[p]

        # --- Proposal ---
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

        # --- Energy ---
        if variant == "CEF":
            E_new = combined_energy(labels, F_new)
        else:
            E_new = energy_fn(F_new)

        delta_E = E_new - E_current
        T = temperature(t, T0, Ts, M)

        # --- Accept / reject ---
        if delta_E < 0 or rng.random() < np.exp(-delta_E / (T + 1e-12)):
            F_current = F_new
            E_current = E_new
        else:
            labels[p] = old_k

        # --- Snapshot ---
        if next_cp < len(checkpoints) and t >= checkpoints[next_cp]:
            snap(t)
            next_cp += 1

    # Pad if needed
    while len(snapshots) < n_snapshots:
        snapshots.append(snapshots[-1])

    # ------------------------------------------------------------------
    # PLOTTING
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, n_snapshots, figsize=(3.2 * n_snapshots, 4))

    fig.suptitle(
        f"SA sequence — {var_name} — {noise_name} — {image_name} — {pro_mode_name}",
        fontsize=11, y=1.05
    )

    for col, (t, lab, F_snap, E_val, RME_val) in enumerate(snapshots):

        ax = axes[col]

        overlay = np.ones((*F_original.shape, 3), dtype=float)

        # correct foreground = black
        overlay[F_snap == 1] = [0, 0, 0]

        # errors = red
        diff = (F_original.astype(int) != F_snap.astype(int))
        overlay[diff] = [1, 0, 0]

        ax.imshow(overlay)
        ax.set_title(f"t={t:,}", fontsize=9)
        ax.axis("off")

        ax.text(0.5, -0.05,
                f"E={E_val:.0f}\nRME={RME_val:.1f}%",
                ha="center", va="top",
                transform=ax.transAxes,
                fontsize=8)

    plt.tight_layout()

    fname = os.path.join("figures", f"sequence_{var_name}_{noise_name}_{image_name}_{pro_mode_name}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {fname}")


# ---------------------------------------------------------------------------
# Run sequence: python3 plots.py --sequence
# ---------------------------------------------------------------------------


if __name__ == "__main__" and "--sequence" in sys.argv:
    print("=" * 60)
    print("Generating SA reconstruction sequence")
    print("=" * 60)

    SIZE = 40

    images = {
    "ellipse": make_image_ellipse(SIZE),
    "two_objects": make_image_two_objects(SIZE),
    "example_image_1": make_example_image_one(SIZE),
    "example_image_2": make_example_image_two(SIZE)
    }

    methods = [
        ("NSC", dict()),
        ("DSC", dict(C0=1)),
        ("DSC", dict(C0=10)),
        ("CEF", dict(alpha=0.5)),
        ("CEF", dict(alpha=0.7)),
    ]

    for img_name, F in images.items():
        b_clean = projection_vector(F.astype(int))

        print(f"\n{'='*70}")
        print(f"Image: {img_name}")
        print(f"{'='*70}")

        for method_name, kwargs in methods:
            res = plot_reconstruction_sequence(
                F, variant=method_name, n_snapshots=4, b_target=b_clean, image_name=img_name,
                M=20000, energy_mode="L2", projection_mode="both",
                noise=None,
                **kwargs)
            
    print("\nDone. Check the figures/ folder.")




if __name__ == "__main__" and "--gausseq" in sys.argv:
    print("=" * 60)
    print("Generating SA reconstruction sequence")
    print("=" * 60)

    SIZE = 40

    images = {
    "ellipse": make_image_ellipse(SIZE),
    "two_objects": make_image_two_objects(SIZE),
    "example_image_1": make_example_image_one(SIZE),
    "example_image_2": make_example_image_two(SIZE)
    }

    methods = [
        ("NSC", dict()),
        ("DSC", dict(C0=1)),
        ("DSC", dict(C0=10)),
        ("CEF", dict(alpha=0.5)),
        ("CEF", dict(alpha=0.7)),
    ]

    sigmas = [1, 2, 5, 10, 20]

    for img_name, F in images.items():
        b_clean = projection_vector(F.astype(int))

        print(f"\n{'='*70}")
        print(f"Image: {img_name}")
        print(f"{'='*70}")

        for sigma in sigmas:
            for method_name, kwargs in methods:
                res = plot_reconstruction_sequence(
                    F, variant=method_name, n_snapshots=4, b_target=b_clean, image_name=img_name,
                    M=20000, energy_mode="gaussian", projection_mode="both",
                    noise=sigma,
                    **kwargs
                )
            
    print("\nDone. Check the figures/ folder.")




if __name__ == "__main__" and "--poisseq" in sys.argv:
    print("=" * 60)
    print("Generating SA reconstruction sequence")
    print("=" * 60)

    SIZE = 40

    images = {
    "ellipse": make_image_ellipse(SIZE),
    "two_objects": make_image_two_objects(SIZE),
    "example_image_1": make_example_image_one(SIZE),
    "example_image_2": make_example_image_two(SIZE)
    }

    methods = [
        ("NSC", dict()),
        ("DSC", dict(C0=1)),
        ("DSC", dict(C0=10)),
        ("CEF", dict(alpha=0.5)),
        ("CEF", dict(alpha=0.7)),
    ]

    lambdas = [0.1, 0.5, 1.0, 2.0, 5.0]

    for img_name, F in images.items():
        b_clean = projection_vector(F.astype(int))

        print(f"\n{'='*70}")
        print(f"Image: {img_name}")
        print(f"{'='*70}")

        for lam in lambdas:
            for method_name, kwargs in methods:
                res = plot_reconstruction_sequence(
                    F, variant=method_name, n_snapshots=4, b_target=b_clean, image_name=img_name,
                    M=20000, energy_mode="poisson", projection_mode="both",
                    noise=lam,
                    **kwargs
                )
            
    print("\nDone. Check the figures/ folder.")



if __name__ == "__main__" and "--oneseq" in sys.argv:
    print("=" * 60)
    print("Generating SA reconstruction sequence")
    print("=" * 60)

    SIZE = 40

    images = {
    "ellipse": make_image_ellipse(SIZE),
    "two_objects": make_image_two_objects(SIZE),
    "example_image_1": make_example_image_one(SIZE),
    "example_image_2": make_example_image_two(SIZE)
    }

    methods = [
        ("NSC", dict()),
        ("DSC", dict(C0=1)),
        ("DSC", dict(C0=10)),
        ("CEF", dict(alpha=0.5)),
        ("CEF", dict(alpha=0.7)),
    ]

    for img_name, F in images.items():
        b_clean = projection_vector(F.astype(int))

        print(f"\n{'='*70}")
        print(f"Image: {img_name}")
        print(f"{'='*70}")

        H = b_clean[:SIZE]
        V = b_clean[SIZE:]


        for pro_name, b_one in [("H", H), ("V", V)]:
            for method_name, kwargs in methods:
                res = plot_reconstruction_sequence(
                    F, variant=method_name, n_snapshots=4, b_target=b_clean, image_name=img_name,
                    M=20000, energy_mode="L2", projection_mode=pro_name,
                    noise=None,
                    **kwargs
                )
            
    print("\nDone. Check the figures/ folder.")
