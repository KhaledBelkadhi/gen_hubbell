
import numpy as np
from scipy import special



def cheb_matrix(M):

    j = np.arange(1, M + 1)
    tau = np.cos((2 * j - 1) * np.pi / (2 * M))            # roots of T_M
    Tm = np.cos(np.outer(np.arccos(tau), np.arange(M)))    # T_m(tau_j)
    norm = np.full(M, np.sqrt(2 / np.pi)); norm[0] = 1 / np.sqrt(np.pi)
    return np.linalg.inv(Tm * norm), tau

def H_cheb(a, b, p, lam, sigma, alpha, beta, gamma, k=8, M=6, cache=None):
   
    Tinv, tau = cache if cache is not None else cheb_matrix(M)
    L = b ** (lam + 1)
    e = 2.0 / (lam + 1)
    npan = 2 ** (k - 1)
    n = np.arange(1, npan + 1)
    S = (tau[None, :] + 2 * n[:, None] - 1) / 2 ** k        # (npan, M) collocation
    w = (L * S) ** e + p
    G = w ** (-alpha) * special.hyp2f1(alpha, beta, gamma, -a * a / w)
    C = 2 ** (-k / 2) * (G @ Tinv.T)                        # panel Chebyshev coeffs
    l = np.arange(1, (M - 1) // 2 + 1)
    wodd = np.sqrt(2) / (1 - 4 * l * l)
    total = np.sum(C[:, 0] + C[:, 2 * l] @ wodd)
    return sigma * a / (4 * np.pi * (lam + 1)) * L * (2 ** (1 - k / 2) / np.sqrt(np.pi)) * total


def H_series(a, b, p, lam, sigma, alpha, beta, gamma, tol=1e-14, nmax=3000):
  
    pre = sigma * a / (4 * np.pi) * b ** (lam + 1) * p ** (-alpha) / (lam + 1)
    q = (lam + 1) / 2; c = q + 1; z2 = -b * b / p
    coef = 1.0; s = 0.0
    for n in range(nmax):
        try:
            term = coef * ((-a * a / p) ** n) * special.hyp2f1(alpha + n, q, c, z2)
        except OverflowError:
            return np.nan
        s += term
        if n > 0 and abs(term) < tol * abs(s):
            return pre * s
        coef *= (alpha + n) * (beta + n) / ((gamma + n) * (n + 1))
    return np.nan


def H_ref(a, b, p, lam, sigma, alpha, beta, gamma, dps=60):
   
    import mpmath as mp
    mp.mp.dps = dps
    e = mp.mpf(2) / (lam + 1); L = mp.mpf(b) ** (lam + 1)
    f = lambda u: (u ** e + p) ** (-alpha) * mp.hyp2f1(alpha, beta, gamma, -a * a / (u ** e + p))
    return float(sigma * a / (4 * mp.pi * (lam + 1)) * mp.quad(f, [0, L]))


if __name__ == "__main__":
    # Reproduces the published benchmark (Table 1).
    cache = cheb_matrix(6)
    print("Benchmark (sigma=1, alpha=beta=0.5, gamma=1, lambda=1):")
    for a, b, p in [(0.1, 0.2, 0.5), (0.5, 0.5, 0.5), (0.5, 1.0, 2.5)]:
        v = H_cheb(a, b, p, 1, 1, 0.5, 0.5, 1.0, cache=cache)
        r = H_ref(a, b, p, 1, 1, 0.5, 0.5, 1.0)
        print(f"  a={a} b={b} p={p}: H={v:.15g}  rel.err={abs(v-r)/abs(r):.1e}")
    # Strong-source regime where the series diverges but the wavelet method holds:
    a, p = 5.0, 0.1
    print(f"\nStrong source a^2/p={a*a/p:.0f}: "
          f"series={H_series(a,1,p,1,1,0.5,0.5,1.0)}, "
          f"wavelet={H_cheb(a,1,p,1,1,0.5,0.5,1.0,cache=cache):.10g}")
