"""
Emprical Investigation of Spectral Clustering in Stochastic Block Models
=======================================================================

Experiments:
  1  Misclassification rate vs n, extended to n=3200
     (handles the case where rate is exactly 0 by using a linear-scale
      companion plot in addition to log-log)
  2  Eigengap probe: rate vs eigengap with reference curve
  2b NEW: Davis-Kahan theoretical bound overlaid on empirical rate
     This is the money plot: it visually shows how loose DK is
  3  Regime map: heatmap over (a, b) in log regime
  4  DCSBM robustness

Requirements: numpy, scipy, scikit-learn, matplotlib
Run all: `python sbm_experiments.py`
Run one: `python sbm_experiments.py --exp 2b`
"""

import argparse
import numpy as np
from scipy.linalg import eigh
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt


# Core utilities

def sample_sbm(n, labels, B, rng):
    """Sample a symmetric SBM adjacency matrix with zero diagonal."""
    P = B[labels][:, labels]
    U = rng.random((n, n))
    A = (U < P).astype(np.float64)
    A = np.triu(A, k=1)
    A = A + A.T
    return A


def spectral_cluster(A, K):
    """Spectral clustering: top-K eigenvectors of A (by |eigval|), then k-means."""
    eigvals, eigvecs = eigh(A)
    order = np.argsort(-np.abs(eigvals))[:K]
    U_hat = eigvecs[:, order]
    km = KMeans(n_clusters=K, n_init=10, random_state=0).fit(U_hat)
    return km.labels_, eigvals, U_hat


def misclassification_rate(pred, true, K):
    """Min error over label permutations."""
    from itertools import permutations
    best = 1.0
    for perm in permutations(range(K)):
        mapped = np.array([perm[p] for p in pred])
        err = np.mean(mapped != true)
        if err < best:
            best = err
    return best


def population_eigengap(B, labels):
    """Gap between K-th and (K+1)-th eigenvalues of E[A] (in magnitude)."""
    P = B[labels][:, labels]
    np.fill_diagonal(P, 0)
    eigvals = eigh(P, eigvals_only=True)
    eigvals_sorted = np.sort(np.abs(eigvals))[::-1]
    K = B.shape[0]
    if len(eigvals_sorted) > K:
        return eigvals_sorted[K - 1] - eigvals_sorted[K]
    return eigvals_sorted[K - 1]


# Experiment 1: rate vs n, fixed to handle zeros

def experiment_1(n_trials=30):
    """
    Two panels:
      (a) log-log with a small floor added to zero rates for plotting
      (b) fraction of trials achieving exact recovery (rate == 0)
    """
    print("\n=== Experiment 1: Misclassification rate vs n ===")
    ns = [100, 200, 400, 800, 1600, 3200]
    p, q = 0.10, 0.03
    B = np.array([[p, q], [q, p]])

    mean_err = []
    std_err = []
    exact_recovery_frac = []

    for n in ns:
        labels = np.repeat([0, 1], n // 2)
        errs = []
        rng = np.random.default_rng(42)
        for t in range(n_trials):
            A = sample_sbm(n, labels, B, rng)
            pred, _, _ = spectral_cluster(A, K=2)
            errs.append(misclassification_rate(pred, labels, K=2))
        errs = np.array(errs)
        mean_err.append(np.mean(errs))
        std_err.append(np.std(errs))
        exact_recovery_frac.append(np.mean(errs == 0))
        print(f"  n={n:5d}  mean err={np.mean(errs):.5f}  "
              f"std={np.std(errs):.5f}  exact recovery={np.mean(errs == 0):.2f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    floor = 1e-4
    y = np.maximum(np.array(mean_err), floor)
    ax1.errorbar(ns, y, yerr=std_err, marker="o", capsize=3)
    ax1.axhline(floor, color="gray", linestyle=":", alpha=0.5,
                label=f"plot floor = {floor}")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("n")
    ax1.set_ylabel("Mean misclassification rate")
    ax1.set_title(f"Rate vs n  (p={p}, q={q}, {n_trials} trials)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend()

    ax2.plot(ns, exact_recovery_frac, marker="s", color="C2")
    ax2.set_xscale("log")
    ax2.set_xlabel("n")
    ax2.set_ylabel("P(exact recovery)")
    ax2.set_title("Fraction of trials with zero misclassification")
    ax2.set_ylim(-0.05, 1.05)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("figures/exp1_rate_vs_n.png", dpi=150)
    print("  saved: exp1_rate_vs_n.png")
    return ns, mean_err, std_err, exact_recovery_frac


# Experiment 2: eigengap probe

def experiment_2(n_trials=30):
    print("\n=== Experiment 2: Eigengap probe ===")
    n = 400
    p = 0.15
    qs = np.linspace(0.01, 0.14, 14)
    labels = np.repeat([0, 1], n // 2)

    mean_err = []
    mean_gap = []

    for q in qs:
        B = np.array([[p, q], [q, p]])
        gap_pop = population_eigengap(B, labels)
        errs = []
        rng = np.random.default_rng(123)
        for t in range(n_trials):
            A = sample_sbm(n, labels, B, rng)
            pred, _, _ = spectral_cluster(A, K=2)
            errs.append(misclassification_rate(pred, labels, K=2))
        mean_err.append(np.mean(errs))
        mean_gap.append(gap_pop)
        print(f"  q={q:.3f}  gap={gap_pop:.3f}  err={np.mean(errs):.4f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(qs, mean_err, marker="o", color="C0", label="misclassification rate")
    ax1b = ax1.twinx()
    ax1b.plot(qs, mean_gap, marker="s", color="C3", label="population eigengap")
    ax1.set_xlabel("q  (between-community probability)")
    ax1.set_ylabel("Misclassification rate", color="C0")
    ax1b.set_ylabel("Population eigengap", color="C3")
    ax1.set_title(f"Rate and eigengap vs q  (n={n}, p={p})")
    ax1.grid(True, alpha=0.3)

    ax2.plot(mean_gap, mean_err, marker="o", color="C0", label="empirical")
    ax2.set_xlabel("Population eigengap")
    ax2.set_ylabel("Misclassification rate")
    ax2.set_title("Rate as a function of eigengap")
    ax2.grid(True, alpha=0.3)
    xs = np.array(mean_gap)
    xs_sorted = np.sort(xs[xs > 0])
    if len(xs_sorted) > 0:
        ref = 1.0 / (xs_sorted ** 2)
        ref = ref * (max(mean_err) / max(ref)) * 0.8
        ax2.plot(xs_sorted, ref, "--", color="gray", label=r"$\propto 1/\mathrm{gap}^2$ shape")
        ax2.legend()

    fig.tight_layout()
    fig.savefig("figures/exp2_eigengap_probe.png", dpi=150)
    print("  saved: exp2_eigengap_probe.png")
    return qs, mean_err, mean_gap


# Experiment 2b: Davis-Kahan theoretical bound vs empirical rate

def experiment_2b(n_trials=40):
    """
    Shape comparison between Davis-Kahan / Lei-Rinaldo bound and empirical rate.

    Lei-Rinaldo (2015) Thm 3.1 gives:

        #{misclustered} / n  <=  C * K * || A - E[A] ||^2 / (n * gap^2)

    The precise constant C is large and conservative (arising from Frobenius-
    to-row-wise inequalities in the proof). Rather than pick a specific C, we
    compare the *shape* of the bound to the empirical rate by normalizing
    both curves to their max value. If the shapes match, Davis-Kahan captures
    the correct regime dependence; if they diverge, the bound is structurally
    misaligned, not just off by a constant.
    """
    print("\n=== Experiment 2b: Davis-Kahan bound shape vs empirical rate ===")
    n = 400
    p = 0.15
    qs = np.linspace(0.01, 0.14, 14)
    labels = np.repeat([0, 1], n // 2)
    K = 2

    mean_err = []
    mean_gap = []
    mean_op_norm = []
    bound_shape = []  # K * ||A - E[A]||^2 / (n * gap^2), without constant

    for q in qs:
        B = np.array([[p, q], [q, p]])
        P = B[labels][:, labels]
        np.fill_diagonal(P, 0)
        gap_pop = population_eigengap(B, labels)

        errs = []
        op_norms = []
        rng = np.random.default_rng(123)
        for t in range(n_trials):
            A = sample_sbm(n, labels, B, rng)
            pred, _, _ = spectral_cluster(A, K)
            errs.append(misclassification_rate(pred, labels, K))
            op_norms.append(np.linalg.norm(A - P, ord=2))

        mean_err.append(np.mean(errs))
        mean_gap.append(gap_pop)
        mean_op_norm.append(np.mean(op_norms))
        if gap_pop > 1e-9:
            shape = K * (np.mean(op_norms) ** 2) / (n * gap_pop ** 2)
        else:
            shape = np.inf
        bound_shape.append(shape)
        print(f"  q={q:.3f}  gap={gap_pop:6.3f}  op_norm={np.mean(op_norms):6.3f}  "
              f"empirical={np.mean(errs):.4f}  bound shape={shape:.4f}")

    mean_err = np.array(mean_err)
    bound_shape = np.array(bound_shape)

    # Normalize both to max = 1 for shape comparison
    emp_norm = mean_err / max(mean_err.max(), 1e-12)
    bound_norm = bound_shape / max(bound_shape[np.isfinite(bound_shape)].max(), 1e-12)

    # Figure: three panels
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.5))

    # Panel (a): normalized shape comparison
    ax1.plot(qs, emp_norm, marker="o", color="C0", label="Empirical rate (normalized)")
    ax1.plot(qs, bound_norm, marker="^", color="C3", linestyle="--",
             label=r"DK bound shape: $K \|A-\mathbb{E}A\|^2 / (n\,\mathrm{gap}^2)$ (normalized)")
    ax1.set_xlabel("q  (between-community probability)")
    ax1.set_ylabel("Normalized rate / bound  (scaled to max = 1)")
    ax1.set_title("Shape comparison: do the curves track?")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Panel (b): decompose the bound into its two ingredients
    # Show operator norm (concentration piece) and 1/gap^2 (perturbation piece)
    # separately, so the viewer sees *which* factor drives the transition.
    op_norm_sq = np.array(mean_op_norm) ** 2
    inv_gap_sq = 1.0 / (np.array(mean_gap) ** 2 + 1e-12)

    # Normalize for display
    op_norm_sq_norm = op_norm_sq / op_norm_sq.max()
    inv_gap_sq_norm = inv_gap_sq / inv_gap_sq.max()

    ax2.plot(qs, op_norm_sq_norm, marker="s", color="C2",
             label=r"$\|A-\mathbb{E}A\|^2$ (concentration)")
    ax2.plot(qs, inv_gap_sq_norm, marker="D", color="C4",
             label=r"$1/\mathrm{gap}^2$ (perturbation)")
    ax2.plot(qs, emp_norm, marker="o", color="C0", alpha=0.6,
             label="Empirical rate")
    ax2.set_xlabel("q  (between-community probability)")
    ax2.set_ylabel("Normalized value")
    ax2.set_title("Which factor drives the bound?")
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(True, alpha=0.3)

    # Panel (c): log-log of empirical vs bound shape in the recoverable regime
    # (excluding the q values where rate has plateaued near 0.5)
    recoverable = mean_err < 0.4
    if recoverable.sum() >= 3:
        ax3.loglog(bound_shape[recoverable], mean_err[recoverable] + 1e-6,
                   marker="o", color="C0", label="Empirical vs bound")
        # Reference: if bound shape = rate up to constant, should be a line
        xs = bound_shape[recoverable]
        xs_sorted = np.sort(xs[xs > 0])
        if len(xs_sorted) > 1:
            ax3.loglog(xs_sorted, xs_sorted * (mean_err[recoverable].max() / xs_sorted.max()),
                       "k--", alpha=0.5, label="Slope 1 reference")
        ax3.set_xlabel("DK bound shape (log scale)")
        ax3.set_ylabel("Empirical rate (log scale)")
        ax3.set_title("Is the relationship linear in log-log?")
        ax3.legend(fontsize=9)
        ax3.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig("figures/exp2b_dk_bound_vs_empirical.png", dpi=150)
    print("  saved: exp2b_dk_bound_vs_empirical.png")
    return qs, mean_err, bound_shape, mean_op_norm, mean_gap


# Experiment 3: regime map

def experiment_3(n_trials=15):
    print("\n=== Experiment 3: Regime map (logarithmic regime) ===")
    n = 300
    a_vals = np.linspace(1, 12, 10)
    b_vals = np.linspace(0.1, 6, 10)
    labels = np.repeat([0, 1], n // 2)
    log_n = np.log(n)

    err_grid = np.zeros((len(a_vals), len(b_vals)))
    for i, a in enumerate(a_vals):
        for j, b in enumerate(b_vals):
            p = min(a * log_n / n, 1.0)
            q = min(b * log_n / n, 1.0)
            if p <= q:
                err_grid[i, j] = 0.5
                continue
            B = np.array([[p, q], [q, p]])
            errs = []
            rng = np.random.default_rng(7)
            for t in range(n_trials):
                A = sample_sbm(n, labels, B, rng)
                pred, _, _ = spectral_cluster(A, K=2)
                errs.append(misclassification_rate(pred, labels, K=2))
            err_grid[i, j] = np.mean(errs)
        print(f"  a={a:.2f}  row done")

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(err_grid, origin="lower", aspect="auto",
                   extent=[b_vals[0], b_vals[-1], a_vals[0], a_vals[-1]],
                   cmap="viridis_r", vmin=0, vmax=0.5)
    bs = np.linspace(b_vals[0], b_vals[-1], 200)
    a_thresh = (np.sqrt(bs) + np.sqrt(2)) ** 2
    mask = (a_thresh >= a_vals[0]) & (a_thresh <= a_vals[-1])
    ax.plot(bs[mask], a_thresh[mask], "r--", lw=2,
            label=r"$(\sqrt{a}-\sqrt{b})^2=2$ (exact recovery threshold)")
    ax.set_xlabel("b  (between-community scaling)")
    ax.set_ylabel("a  (within-community scaling)")
    ax.set_title(f"Misclassification heatmap  (p=a log(n)/n, q=b log(n)/n, n={n})")
    ax.legend(loc="lower right")
    fig.colorbar(im, ax=ax, label="Misclassification rate")
    fig.tight_layout()
    fig.savefig("figures/exp3_regime_map.png", dpi=150)
    print("  saved: exp3_regime_map.png")
    return a_vals, b_vals, err_grid


# Experiment 4: DCSBM robustness

def experiment_4(n_trials=25):
    print("\n=== Experiment 4: Degree heterogeneity (DCSBM) ===")
    n = 400
    p, q = 0.15, 0.04
    B0 = np.array([[p, q], [q, p]])
    labels = np.repeat([0, 1], n // 2)

    alphas = [10.0, 5.0, 3.0, 2.0, 1.5]
    mean_err = []
    het_index = []

    for alpha in alphas:
        errs = []
        thetas_all = []
        rng = np.random.default_rng(2024)
        for t in range(n_trials):
            theta = (rng.pareto(alpha, size=n) + 1.0)
            theta = theta / theta.mean()
            thetas_all.append(theta.std() / theta.mean())
            P = B0[labels][:, labels] * np.outer(theta, theta)
            P = np.clip(P, 0, 1)
            np.fill_diagonal(P, 0)
            U = rng.random((n, n))
            A = (U < P).astype(np.float64)
            A = np.triu(A, k=1); A = A + A.T
            pred, _, _ = spectral_cluster(A, K=2)
            errs.append(misclassification_rate(pred, labels, K=2))
        mean_err.append(np.mean(errs))
        het_index.append(np.mean(thetas_all))
        print(f"  alpha={alpha:4.1f}  het_idx={np.mean(thetas_all):.3f}  "
              f"err={np.mean(errs):.4f}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(het_index, mean_err, marker="o")
    ax.set_xlabel("Heterogeneity index  std(theta) / mean(theta)")
    ax.set_ylabel("Misclassification rate")
    ax.set_title("Spectral clustering under degree heterogeneity")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("figures/exp4_dcsbm_robustness.png", dpi=150)
    print("  saved: exp4_dcsbm_robustness.png")
    return alphas, het_index, mean_err


# Main

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=str, default="0",
                        help="Which experiment: 1, 2, 2b, 3, 4, or 0 for all")
    args = parser.parse_args()

    if args.exp in ("0", "1"):
        experiment_1()
    if args.exp in ("0", "2"):
        experiment_2()
    if args.exp in ("0", "2b"):
        experiment_2b()
    if args.exp in ("0", "3"):
        experiment_3()
    if args.exp in ("0", "4"):
        experiment_4()

    print("\nAll done. PNGs written to current directory.")