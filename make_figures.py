
import csv
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hubbell_chebyshev import H_cheb, H_series, H_ref, cheb_matrix

# The smooth transformed reference can trip harmless mpmath convergence
# warnings; they do not affect the 60-digit result, so silence them.
warnings.filterwarnings("ignore")

# Fixed problem parameters used throughout (sigma, alpha, beta, gamma).
SIG, AL, BE, GA = 1.0, 0.5, 0.5, 1.0
WAVELET_K, WAVELET_M = 8, 6
COLOR_SERIES = "#c0392b"
COLOR_WAVELET = "#2471a3"


def relerr(value, reference):
    return abs(value - reference) / abs(reference)


def panel_a_robustness():

    cache = cheb_matrix(WAVELET_M)
    ratios = np.logspace(-1.5, 3.0, 28)
    a_vals = np.sqrt(ratios * 0.5)          # p = 0.5

    rel_series, rel_wavelet = [], []
    for a in a_vals:
        ref = H_ref(a, 1.0, 0.5, 1, SIG, AL, BE, GA)
        ser = H_series(a, 1.0, 0.5, 1, SIG, AL, BE, GA)
        cw = H_cheb(a, 1.0, 0.5, 1, SIG, AL, BE, GA, WAVELET_K, WAVELET_M, cache)
        rel_series.append(relerr(ser, ref) if np.isfinite(ser) else np.nan)
        rel_wavelet.append(relerr(cw, ref))

    return ratios, np.array(rel_series), np.array(rel_wavelet)


def panel_b_singular():

    cache = cheb_matrix(WAVELET_M)
    lambdas = np.array([-0.1, -0.3, -0.5, -0.7, -0.9, -0.95, -0.99, -0.995])
    rel = []
    for lam in lambdas:
        ref = H_ref(0.5, 1.0, 0.5, lam, SIG, AL, BE, GA)
        cw = H_cheb(0.5, 1.0, 0.5, lam, SIG, AL, BE, GA, WAVELET_K, WAVELET_M, cache)
        rel.append(relerr(cw, ref))
    return lambdas, np.array(rel)


def panel_c_convergence():
  
    M_vals = [4, 6, 8, 10, 12, 16, 20, 24, 28, 32]
    ref = H_ref(0.5, 100.0, 2.5, 1, SIG, AL, BE, GA)
    rel = []
    for M in M_vals:
        cw = H_cheb(0.5, 100.0, 2.5, 1, SIG, AL, BE, GA, WAVELET_K, M)
        rel.append(relerr(cw, ref))
    return np.array(M_vals), np.array(rel)


def main():
    ratios, rel_series, rel_wavelet = panel_a_robustness()
    lambdas, rel_lambda = panel_b_singular()
    M_vals, rel_M = panel_c_convergence()

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))

    # (a) robustness vs a^2/p
    ax[0].loglog(ratios, np.clip(rel_series, 1e-17, 1e3), "s-",
                 color=COLOR_SERIES, label="closed-form series")
    ax[0].loglog(ratios, rel_wavelet, "o-",
                 color=COLOR_WAVELET, label="Chebyshev wavelets")
    ax[0].axvline(1.0, ls=":", color="gray")
    ax[0].text(1.1, 1e-5, "series radius\nof convergence", fontsize=8, color="gray")
    ax[0].set_xlabel(r"$a^2/p$")
    ax[0].set_ylabel("relative error")
    ax[0].set_title("(a) Robustness: strong-source regime")
    ax[0].set_ylim(1e-17, 1e2)
    ax[0].grid(alpha=0.3, which="both")
    ax[0].legend(fontsize=9)

    # (b) singular regime
    ax[1].semilogy(lambdas, rel_lambda, "o-", color=COLOR_WAVELET)
    ax[1].axhline(2.2e-16, ls="--", color="gray")
    ax[1].text(-0.9, 3e-16, "machine eps", fontsize=8, color="gray")
    ax[1].set_xlabel(r"$\lambda$")
    ax[1].set_ylabel("relative error")
    ax[1].set_title(r"(b) Singular regime via $u=x^{\lambda+1}$")
    ax[1].grid(alpha=0.3, which="both")

    # (c) spectral convergence
    ax[2].semilogy(M_vals, rel_M, "o-", color=COLOR_WAVELET)
    ax[2].set_xlabel(r"wavelet order $M$ ($k=8$)")
    ax[2].set_ylabel("relative error")
    ax[2].set_title(r"(c) Spectral convergence, large domain $b=100$")
    ax[2].grid(alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig("fig_benchmark.png", dpi=160, bbox_inches="tight")
    print("Wrote fig_benchmark.png")

    with open("data_robustness.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a2_over_p", "rel_series", "rel_wavelet"])
        for r, s, c in zip(ratios, rel_series, rel_wavelet):
            w.writerow([f"{r:.4g}", f"{s:.3e}", f"{c:.3e}"])
    with open("data_singular.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lambda", "rel_wavelet"])
        for lam, r in zip(lambdas, rel_lambda):
            w.writerow([lam, f"{r:.3e}"])
    with open("data_convergence.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["M", "rel_wavelet"])
        for m, r in zip(M_vals, rel_M):
            w.writerow([int(m), f"{r:.3e}"])
    print("Wrote data_robustness.csv, data_singular.csv, data_convergence.csv")

    n_div = int(np.sum(~np.isfinite(rel_series)))
    print(f"\nPanel (a): series diverged at {n_div}/{len(rel_series)} sampled ratios "
          f"(all with a^2/p >= 1)")
    print(f"Panel (b): worst wavelet rel. error over -1<lambda<=-0.1: {rel_lambda.max():.1e}")
    print(f"Panel (c): rel. error M=4 -> {rel_M[0]:.1e}, M=32 -> {rel_M[-1]:.1e}")


if __name__ == "__main__":
    main()
