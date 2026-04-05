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

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

FIGURES_DIR = "figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

# Consistent colours and markers for each method across all plots
METHOD_STYLE = {
    "NSC":       dict(color="#1f77b4", marker="o", linestyle="-"),
    "DSC_1":     dict(color="#2ca02c", marker="s", linestyle="-"),
    "DSC_10":    dict(color="#98df8a", marker="s", linestyle="--"),
    "CEF_0.5":   dict(color="#ff7f0e", marker="^", linestyle="-"),
    "CEF_0.7":   dict(color="#ffbb78", marker="^", linestyle="--"),
    "NSC_dz":    dict(color="#d62728", marker="D", linestyle="-"),  # dead-zone
}

METHOD_LABEL = {
    "NSC":     "NSC",
    "DSC_1":   "DSC (C=1)",
    "DSC_10":  "DSC (C=10)",
    "CEF_0.5": r"CEF ($\alpha$=0.5)",
    "CEF_0.7": r"CEF ($\alpha$=0.7)",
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

            style = METHOD_STYLE.get(m, dict(color="#888888",
                                             marker="o", linestyle="-"))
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

def plot_projection_comparison(rows_2proj, rows_1proj, image_name, noise_col,
                                noise_label, method):
    """
    Compare RME of one-projection vs two-projection at each noise level
    for a single method.
    """
    def extract(rows, label):
        img_rows = [r for r in rows
                    if r["image"] == image_name and r["method"] == method]
        xs = sorted(set(float(r[noise_col]) for r in img_rows))
        ys, es = [], []
        for x in xs:
            match = [r for r in img_rows if float(r[noise_col]) == x]
            if match:
                ys.append(float(match[0]["RME_mean"]))
                es.append(float(match[0]["RME_std"]))
        return xs, ys, es

    xs2, ys2, es2 = extract(rows_2proj, "two")
    xs1, ys1, es1 = extract(rows_1proj, "one")

    if not xs2 and not xs1:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(xs2, ys2, yerr=es2, label="Two projections",
                color="#1f77b4", marker="o", linewidth=1.8,
                markersize=6, capsize=4)
    ax.errorbar(xs1, ys1, yerr=es1, label="One projection (H only)",
                color="#d62728", marker="s", linewidth=1.8,
                linestyle="--", markersize=6, capsize=4)

    ax.set_title(f"One vs two projections ({method}) — {image_name}",
                 fontsize=12)
    ax.set_xlabel(noise_label, fontsize=11)
    ax.set_ylabel("RME (%)", fontsize=11)
    ax.legend(fontsize=10)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    fname = os.path.join(FIGURES_DIR,
                         f"proj_comparison_{method}_{image_name}.png")
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"  Saved: {fname}")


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

    fig, axes = plt.subplots(n_noise, n_cols,
                              figsize=(2.5 * n_cols, 2.5 * n_noise))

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
                noise_col="sigma",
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
                noise_col="lambda",
                noise_label=r"Intensity $\lambda$ (lower = noisier)",
                title_prefix="Poisson noise",
                file_prefix="poisson"
            )

    # --- One-projection comparison ---
    print("\n[4] One vs two projections")
    one_rows = load_csv("oneprojection_results.csv")
    if one_rows and gauss_rows:
        for img in get_images(gauss_rows):
            plot_projection_comparison(
                gauss_rows, one_rows,
                image_name=img,
                noise_col="sigma",
                noise_label=r"Noise level $\sigma$",
                method="NSC"
            )

    print("\nDone. Open the figures/ folder in VS Code to view all plots.")
    print("Click any .png file in the left file panel to preview it.")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# Plot 5: Side-by-side visual reconstruction (original vs each method)
# ---------------------------------------------------------------------------

def plot_visual_reconstructions(F_original, results_dict, image_name):
    """
    Show original image alongside each method's reconstruction.

    Parameters
    ----------
    F_original   : 2D bool array  -- the original image
    results_dict : dict  {method_label: F_reconstructed}
    image_name   : str
    """
    methods   = list(results_dict.keys())
    n_methods = len(methods)
    n_cols    = n_methods + 1   # +1 for original

    fig, axes = plt.subplots(1, n_cols, figsize=(3 * n_cols, 3.5))

    # Original
    axes[0].imshow(F_original, cmap="gray_r", vmin=0, vmax=1)
    axes[0].set_title("Original", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    # Each reconstruction
    for ax, method in zip(axes[1:], methods):
        F_rec = results_dict[method]
        # Highlight differences in red
        overlay = np.zeros((*F_original.shape, 3), dtype=float)
        overlay[F_original == 1]  = [0, 0, 0]      # foreground = black
        overlay[F_original == 0]  = [1, 1, 1]      # background = white
        diff = F_original.astype(int) != F_rec.astype(int)
        overlay[diff] = [1, 0, 0]                   # differences = red

        ax.imshow(overlay, vmin=0, vmax=1)
        from metrics import compute_E, compute_RME
        from sa import projection_vector
        b = projection_vector(F_original.astype(int))
        RME = compute_RME(F_original, F_rec)
        E   = compute_E(b, F_rec)
        ax.set_title(f"{METHOD_LABEL.get(method, method)}\n"
                     f"RME={RME:.1f}%  E={E:.0f}",
                     fontsize=9)
        ax.axis("off")

    fig.suptitle(f"Reconstructions — {image_name}\n"
                 f"(red pixels = differences from original)",
                 fontsize=11, y=1.02)
    plt.tight_layout()
    fname = os.path.join(FIGURES_DIR, f"visual_{image_name}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}")


def run_and_plot_visuals(image_name, F, M=20000, n=32):
    """
    Run all five methods on F and save the visual reconstruction plot.
    Call this from baseline_audit.py or directly.
    """
    from sa import projection_vector, run_NSC, run_DSC, run_CEF
    import numpy as np

    b   = projection_vector(F.astype(int))
    rng = np.random.default_rng(42)

    print(f"  Running reconstructions for {image_name}...")
    results = {}
    results["NSC"],    _, _ = run_NSC(F, b, M=M, rng=np.random.default_rng(42))
    results["DSC_1"],  _, _ = run_DSC(F, b, C0=1,  M=M, rng=np.random.default_rng(42))
    results["DSC_10"], _, _ = run_DSC(F, b, C0=10, M=M, rng=np.random.default_rng(42))
    results["CEF_0.5"],_, _ = run_CEF(F, b, alpha=0.5, M=M, rng=np.random.default_rng(42))
    results["CEF_0.7"],_, _ = run_CEF(F, b, alpha=0.7, M=M, rng=np.random.default_rng(42))

    plot_visual_reconstructions(F, results, image_name)


# ---------------------------------------------------------------------------
# Run visuals directly: python3 plots.py --visuals
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    if "--visuals" in sys.argv:
        print("=" * 60)
        print("Generating visual reconstructions")
        print("=" * 60)
        import numpy as np
        from skimage.draw import ellipse

        SIZE = 32   # small enough to be fast, big enough to look good

        F1 = np.zeros((SIZE, SIZE), dtype=bool)
        rr, cc = ellipse(SIZE//2, SIZE//2, SIZE//3, SIZE//4, shape=F1.shape)
        F1[rr, cc] = True

        F2 = np.zeros((SIZE, SIZE), dtype=bool)
        rr, cc = ellipse(SIZE//2, SIZE//4, SIZE//5, SIZE//6, shape=F2.shape)
        F2[rr, cc] = True
        rr, cc = ellipse(SIZE//2, 3*SIZE//4, SIZE//5, SIZE//6, shape=F2.shape)
        F2[rr, cc] = True

        print("\n[1] Ellipse")
        run_and_plot_visuals("ellipse", F1, M=8000)
        print("\n[2] Two objects")
        run_and_plot_visuals("two_objects", F2, M=8000)
        print("\nDone. Check the figures/ folder.")
    else:
        main()


# ---------------------------------------------------------------------------
# Plot 6: Object + projections + skeleton (diagnostic / poster figure)
# ---------------------------------------------------------------------------

def plot_object_projections_skeleton(F, image_name):
    """
    Diagnostic figure matching the paper's visual style (Fig. 4c):

    Layout (3x3 grid of axes):

        [empty]      [V projection]    [empty]
        [H proj]     [original image]  [skeleton]
        [empty]      [empty]           [empty]

    H projection runs vertically to the LEFT of the image (row sums).
    V projection runs horizontally ABOVE the image (column sums).
    Skeleton is shown to the RIGHT with points coloured by label.
    """
    from skeleton import compute_skeleton
    import numpy as np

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
    ax_img.set_title("Original image", fontsize=10, fontweight="bold")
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

if __name__ == "__main__" and "--diagnostic" in __import__("sys").argv:
    print("=" * 60)
    print("Generating diagnostic figures (image + projections + skeleton)")
    print("=" * 60)
    import numpy as np
    from skimage.draw import ellipse

    SIZE = 48

    F1 = np.zeros((SIZE, SIZE), dtype=bool)
    rr, cc = ellipse(SIZE//2, SIZE//2, SIZE//3, SIZE//4, shape=F1.shape)
    F1[rr, cc] = True

    F2 = np.zeros((SIZE, SIZE), dtype=bool)
    rr, cc = ellipse(SIZE//2, SIZE//4, SIZE//5, SIZE//6, shape=F2.shape)
    F2[rr, cc] = True
    rr, cc = ellipse(SIZE//2, 3*SIZE//4, SIZE//5, SIZE//6, shape=F2.shape)
    F2[rr, cc] = True

    print("\n[1] Ellipse")
    plot_object_projections_skeleton(F1, "ellipse")
    print("\n[2] Two objects")
    plot_object_projections_skeleton(F2, "two_objects")
    print("\nDone. Check the figures/ folder.")


# ---------------------------------------------------------------------------
# Plot 7: SA reconstruction sequence
# Shows the algorithm state at key iteration snapshots
# ---------------------------------------------------------------------------

def plot_reconstruction_sequence(F_original, method="NSC", M=20000,
                                 n_snapshots=6, image_name="image"):
    """
    Run SA and capture snapshots at evenly spaced iterations.
    Each column shows:
      Row 1 - current reconstructed image (with differences highlighted)
      Row 2 - current label assignment on skeleton points
      Row 3 - projection error bar (E dropping over time)

    Parameters
    ----------
    F_original  : 2D bool array
    method      : "NSC", "DSC_1", "DSC_10", "CEF_0.5"
    M           : total SA iterations
    n_snapshots : number of columns (including t=0 and t=M)
    image_name  : used in title and filename
    """
    import numpy as np
    from skeleton import compute_skeleton, reconstruct_from_skeleton
    from sa import (projection_vector, compute_label_bounds,
                    build_neighbour_map, initialise_labels,
                    temperature, C_schedule, g_skeletal, energy,
                    run_NSC, run_DSC, run_CEF)
    from metrics import compute_RME, compute_E

    F = np.asarray(F_original, dtype=bool)
    n = F.shape[0]
    b_clean = projection_vector(F.astype(int))
    H = b_clean[:n]; V = b_clean[n:]

    # Extract skeleton
    skel_pts, K = compute_skeleton(F)
    pts    = list(skel_pts.keys())
    bounds = compute_label_bounds(skel_pts, H, V, n)
    neighbours = build_neighbour_map(skel_pts)

    # Logarithmic checkpoints -- captures fast early changes and slow later ones
    # e.g. for M=20000, n=6: [0, 10, 100, 500, 3000, 20000]
    checkpoints = [0]
    for i in range(1, n_snapshots - 1):
        frac = (i / (n_snapshots - 1)) ** 3   # cubic gives log-like spacing
        checkpoints.append(max(checkpoints[-1] + 1, int(frac * M)))
    checkpoints.append(M)

    # ---- Run SA with checkpoints ----
    rng    = np.random.default_rng(42)
    labels = initialise_labels(skel_pts, bounds, neighbours)
    F_cur  = reconstruct_from_skeleton(labels, F.shape)
    C0     = int(method.split("_")[1]) if method.startswith("DSC") else 10
    alpha  = float(method.split("_")[1]) if method.startswith("CEF") else 0.5

    snapshots = []   # list of (t, labels_copy, F_copy, E, RME)

    def snap(t):
        F_s   = reconstruct_from_skeleton(labels, F.shape)
        E_s   = compute_E(b_clean, F_s)
        RME_s = compute_RME(F, F_s)
        snapshots.append((t, dict(labels), F_s.copy(), E_s, RME_s))

    snap(0)
    next_cp = 1   # index into checkpoints

    E_cur = energy(b_clean, F_cur)

    for t in range(1, M + 1):
        if E_cur == 0:
            # Perfect reconstruction -- fill remaining snapshots
            while len(snapshots) < n_snapshots:
                snap(t)
            break

        p       = pts[rng.integers(len(pts))]
        old_k   = labels[p]
        max_k   = bounds[p]

        if method == "NSC" or method.startswith("CEF"):
            new_k = int(rng.integers(0, max_k + 1)) if max_k > 0 else 0
        else:  # DSC
            C = C_schedule(t, C0=C0, Cs=0.15, M=M)
            nb_ks = [labels[q] for q in neighbours[p]]
            lo = max(0, max(nb_ks) - C) if nb_ks else 0
            hi = min(max_k, min(nb_ks) + C) if nb_ks else max_k
            if lo > hi:
                continue
            new_k = int(rng.integers(lo, hi + 1))

        if new_k == old_k:
            continue

        labels[p] = new_k
        F_new = reconstruct_from_skeleton(labels, F.shape)

        if method.startswith("CEF"):
            E_new = alpha * energy(b_clean, F_new) + \
                    (1 - alpha) * g_skeletal(labels, neighbours)
        else:
            E_new = energy(b_clean, F_new)

        dE = E_new - E_cur
        T  = temperature(t, M=M)

        if dE < 0 or rng.random() < np.exp(-dE / (T + 1e-12)):
            F_cur = F_new
            E_cur = E_new
        else:
            labels[p] = old_k

        if next_cp < n_snapshots and t >= checkpoints[next_cp]:
            snap(t)
            next_cp += 1

    # Pad if needed
    while len(snapshots) < n_snapshots:
        snapshots.append(snapshots[-1])

    # ---- Build figure: one image per snapshot ----
    n_cols = n_snapshots
    fig, axes = plt.subplots(1, n_cols, figsize=(3.2 * n_cols, 4))
    fig.suptitle(
        f"SA reconstruction sequence — {method} — {image_name}  "
        f"(black=correct, red=error, white=missing)",
        fontsize=11, y=1.03
    )

    all_E   = [s[3] for s in snapshots]
    max_E   = max(all_E) if max(all_E) > 0 else 1

    for col, (t, lab, F_snap, E_val, RME_val) in enumerate(snapshots):
        ax = axes[col]

        # Build RGB overlay:
        #   black = correctly reconstructed foreground
        #   white = correctly reconstructed background
        #   red   = pixel differs from original (either missed or spurious)
        overlay = np.ones((*F.shape, 3), dtype=float)
        overlay[F_snap == 1] = [0, 0, 0]
        diff = (F.astype(int) != F_snap.astype(int))
        overlay[diff] = [1, 0, 0]

        ax.imshow(overlay, origin="upper")
        ax.set_title(f"t = {t:,}", fontsize=10, fontweight="bold")
        ax.axis("off")
        # E and RME below each panel
        ax.text(0.5, -0.03,
                f"E = {E_val:.0f}  RME = {RME_val:.1f}%",
                ha="center", va="top", transform=ax.transAxes,
                fontsize=9, color="navy")

    plt.tight_layout()
    fname = os.path.join(FIGURES_DIR,
                         f"sequence_{method}_{image_name}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fname}")


# ---------------------------------------------------------------------------
# Run sequence: python3 plots.py --sequence
# ---------------------------------------------------------------------------

if __name__ == "__main__" and "--sequence" in __import__("sys").argv:
    print("=" * 60)
    print("Generating SA reconstruction sequence")
    print("=" * 60)
    import numpy as np
    from skimage.draw import ellipse

    SIZE = 40

    F1 = np.zeros((SIZE, SIZE), dtype=bool)
    rr, cc = ellipse(SIZE//2, SIZE//2, SIZE//3, SIZE//4, shape=F1.shape)
    F1[rr, cc] = True

    F2 = np.zeros((SIZE, SIZE), dtype=bool)
    rr, cc = ellipse(SIZE//2, SIZE//4, SIZE//5, SIZE//6, shape=F2.shape)
    F2[rr, cc] = True
    rr, cc = ellipse(SIZE//2, 3*SIZE//4, SIZE//5, SIZE//6, shape=F2.shape)
    F2[rr, cc] = True

    for method in ["NSC", "DSC_1"]:
        print(f"\n[{method}] ellipse")
        plot_reconstruction_sequence(F1, method=method, M=30000,
                                     n_snapshots=6, image_name="ellipse")
        print(f"\n[{method}] two_objects")
        plot_reconstruction_sequence(F2, method=method, M=30000,
                                     n_snapshots=6, image_name="two_objects")

    print("\nDone. Check the figures/ folder.")
