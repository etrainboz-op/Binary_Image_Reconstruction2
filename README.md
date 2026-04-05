# Binary Image Reconstruction from Projections and Morphological Skeleton

**Student:** Ethan Wimmer  
**Mentor:** Atish Mitra  
**Institution:** Montana Technological University  
**Event:** 15th Annual TechXpo, April 23 2026

---

## What this project is about

This project extends the work of:

> Hantos, Iván, Balázs & Palágy (2015).
> *Binary image reconstruction from a small number of projections and the morphological skeleton.*
> Annals of Mathematics and Artificial Intelligence, 75:195–216.

The paper reconstructs binary images from one or two projections (row/column sums)
plus the morphological skeleton of the image, using Simulated Annealing (SA).
It proves the problem is NP-complete and proposes three SA variants:

| Variant | Description |
|---------|-------------|
| **NSC** | No Skeletal Constraint — pure SA, most flexible |
| **DSC** | Dynamic Skeletal Constraint — enforces smoothness between neighbouring skeleton labels, tightening over time |
| **CEF** | Combined Energy Function — blends projection error with a skeletal smoothness penalty via a weighting parameter α |

**This project extends the paper by adding noise to the projections** —
motivated by real applications such as electron tomography and non-destructive
testing, where projection measurements are always corrupted by noise.
Two noise models are studied:

- **Gaussian noise** — additive, σ controls the noise level
- **Poisson noise** — multiplicative, λ controls intensity (lower = noisier)

A novel **dead-zone energy function** is also introduced and evaluated,
which prevents the SA from chasing pure noise by tolerating projection
errors smaller than the noise level.

---

## File structure

```
binary-image-reconstruction/
│
├── skeleton.py          # Morphological skeleton extraction and reconstruction
├── sa.py                # Simulated Annealing: NSC, DSC, CEF variants
├── metrics.py           # E and RME evaluation metrics
├── noise.py             # Gaussian/Poisson noise injection + dead-zone energy
├── baseline_audit.py    # Day 1: verify zero-noise baseline against the paper
├── experiments.py       # Run all noise experiments, save results to CSV
├── plots.py             # Generate all figures from CSV results
├── requirements.txt     # Python dependencies
└── figures/             # All output figures (auto-created when plots.py runs)
```

---

## Getting started

### 1. Install dependencies

```bash
pip3 install -r requirements.txt
```

### 2. Run the baseline audit (zero noise)

Verifies the core pipeline is working correctly before any noise experiments.
Compares results to Tables 1–2 of the paper.

```bash
python3 baseline_audit.py
```

Output: `baseline_results.csv`

### 3. Generate figures

```bash
# Bar charts of E and RME (reads CSV files)
python3 plots.py

# Side-by-side visual reconstructions (original vs each method)
python3 plots.py --visuals

# Image + projections + skeleton diagnostic figure
python3 plots.py --diagnostic

# SA convergence sequence (watch reconstruction improve step by step)
python3 plots.py --sequence
```

All figures are saved to the `figures/` folder.
In VS Code click any `.png` in the Explorer panel to preview it instantly.

---

## The math

### Projections

Given a binary image $F$ (an $n \times n$ matrix of 0s and 1s):

- **Horizontal projection** $\mathcal{H}(F)$ = vector of row sums (length $n$)
- **Vertical projection** $\mathcal{V}(F)$ = vector of column sums (length $n$)

The reconstruction task: given $\mathcal{H}(F)$ and $\mathcal{V}(F)$ and the
morphological skeleton $S(F, Y)$, recover $F$.

### Morphological skeleton

Uses the structuring element $Y$ (the 4-connected cross):

$$Y = \{(-1,0),\ (0,-1),\ (0,0),\ (0,1),\ (1,0)\}$$

The skeleton subset $S_k(F, Y)$ contains the centres of all maximal
inscribed disks of radius $k$:

$$S_k(F, Y) = (F \ominus Y^k) \setminus [(F \ominus Y^{k+1}) \oplus Y]$$

The full skeleton is $S(F,Y) = \bigcup_{k=0}^{K} S_k(F,Y)$.

The image can be exactly reconstructed from a **labelled** skeleton:

$$F = \bigcup_{p \in S(F,Y)} p \oplus Y^{k_p}$$

### Energy function (standard)

$$f(\mathbf{x}) = \|\mathbf{A}\mathbf{x} - \mathbf{b}\|_2^2$$

where $\mathbf{x}$ is the binary image vector, $\mathbf{b}$ is the
(possibly noisy) projection vector, and $\mathbf{A}$ maps pixels to projections.

### Dead-zone energy function (this project's contribution)

$$f_\sigma(\mathbf{x}) = \sum_{i} \max\!\bigl(0,\ |(\mathbf{A}\mathbf{x})_i - \tilde{b}_i| - \delta\bigr)^2$$

where $\delta = \sigma$ for Gaussian noise and
$\delta_i = \sqrt{\tilde{b}_i / \lambda}$ (entry-wise) for Poisson noise.
This prevents SA from penalising reconstructions whose projections differ
from the noisy measurement by less than the noise level.

### Evaluation metrics

$$E = \|\mathbf{b} - \mathbf{b}'\|_2 \qquad \text{(projection error)}$$

$$\text{RME} = \frac{\sum_i |p_i - p'_i|}{\sum_i p_i} \times 100\% \qquad \text{(pixel error)}$$

Both are computed against the **clean** projections and **original** image,
regardless of whether the SA ran on noisy data.

---

## SA parameters (matching the paper)

| Parameter | Value | Description |
|-----------|-------|-------------|
| $T_0$ | 10 | Starting temperature |
| $T_s$ | 0.001 | Controls cooling rate |
| $M$ | 50,000 | Max iterations (use 20,000 for quick tests) |
| $C_0$ | 1 or 10 | DSC starting constraint (DSC₁ or DSC₁₀) |
| $\alpha$ | 0.5 or 0.7 | CEF projection/skeleton weighting |

Cooling schedule: $T(t) = T_0 \cdot (T_s/T_0)^{t/M}$

---

## Noise parameters

| Noise type | Parameter | Values tested |
|------------|-----------|---------------|
| Gaussian | $\sigma$ | 1, 2, 5, 10, 20 |
| Poisson | $\lambda$ | 0.1, 0.5, 1, 2, 5 (lower = noisier) |

---

## Sprint timeline

| Dates | Task |
|-------|------|
| Apr 2–3 | Baseline audit, noise injection code |
| Apr 5–6 | Gaussian noise experiments |
| Apr 7–9 | Poisson noise experiments |
| Apr 9 | One-projection noisy experiments |
| Apr 10 | Parameter sensitivity (dead-zone δ sweep) |
| Apr 11 | Final figures and result tables |
| Apr 12 | Results summary write-up |
| Apr 13–14 | Code cleanup, send to mentor for review |
| **Apr 15** | **All results complete** |
| Apr 16 | Make TechXpo poster |
| **Apr 17** | **Submit poster for printing** |
| Apr 22 | Poster set-up at HPER (3:30–6:00 pm) |
| **Apr 23** | **TechXpo presentation, 1:00–5:30 pm** |

---

## References

1. Hantos N, Iván Sz, Balázs P, Palágy K (2015). Binary image reconstruction from a small number of projections and the morphological skeleton. *Ann Math Artif Intell* 75:195–216.
2. Kirkpatrick S, Gelatt CD, Vecchi MP (1983). Optimization by simulated annealing. *Science* 220:671–680.
3. Gonzalez RC, Woods RE (2008). *Digital Image Processing*, 3rd edn. Prentice Hall.
