# Chebyshev-wavelet evaluation of the generalized Hubbell integral



This code evaluates the generalized Hubbell rectangular source integral of
Murley & Saad,

```
H = (sigma * a / 4pi) * INT_0^b  x^lam (x^2 + p)^(-alpha)
                                 * 2F1(alpha, beta; gamma; -a^2 / (x^2 + p)) dx,
```

with `gamma > beta > 0`, `a, b, p > 0`, and `-1 < lam < 2*alpha - 1`.

The method combines an exact singularity-removing substitution `u = x^(lam+1)`
with Chebyshev-wavelet collocation on a reusable, integrand-independent
Vandermonde–Chebyshev matrix. It holds double-precision accuracy across the
**full** admissible parameter domain, including the two regimes where the
standard closed-form (hypergeometric / Appell-F2) representation fails:

- the **singular** regime `-1 < lam < 0`, where the integrand has an endpoint
  singularity `x^lam`; and
- the **strong-source** regime `a^2/p >= 1`, where the series representation
  diverges.

## Installation

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Files

| File                  | Purpose                                                        |
|-----------------------|----------------------------------------------------------------|
| `hubbell_chebyshev.py`| Numerical routines (the method, the series baseline, the reference). |
| `make_figures.py`     | Regenerates Figure 1 and the supporting CSV data.              |
| `requirements.txt`    | Pinned dependencies.                                           |

## Quick start

```python
from hubbell_chebyshev import H_cheb, cheb_matrix

# Build the reusable matrix once, then evaluate as many integrals as needed.
cache = cheb_matrix(M=6)
H = H_cheb(a=0.5, b=1.0, p=2.5, lam=1.0, sigma=1.0,
           alpha=0.5, beta=0.5, gamma=1.0, k=8, M=6, cache=cache)
print(H)        # 0.011293885774813...
```

Running the module directly reproduces three benchmark rows and demonstrates the
strong-source regime where the series diverges but the wavelet method holds:

```bash
python hubbell_chebyshev.py
```

## Reproducing the figure and data

```bash
python make_figures.py
```

writes `fig_benchmark.png` and `data_robustness.csv`, `data_singular.csv`,
`data_convergence.csv`. The script is the single source of truth for the
numbers reported in the paper's figure.

## The three routines

- **`H_cheb(...)`** — Chebyshev-wavelet evaluation. Robust over the full domain.
  Pass `cache=cheb_matrix(M)` to amortize the matrix build across many calls.
- **`H_series(...)`** — closed-form hypergeometric series. Fast where it
  converges (`a^2/p < 1`); returns `nan` otherwise. Used as a baseline.
- **`H_ref(...)`** — arbitrary-precision reference (`mpmath`) on the *smooth*
  transformed form. Used as ground truth; not intended for production use.

A note on the reference: arbitrary-precision quadrature applied to the
*original* singular integrand is unreliable (e.g. it returns 71.4 for
`INT_0^1 x^(-0.99) dx`, whose exact value is 100). `H_ref` therefore integrates
the smooth transformed form, against which all reported errors are measured.

## Reproducibility notes

- All quantitative results in the paper come from the two scripts above; no
  manual post-processing is involved.
- Numerical wavelet parameters used in the paper: `k = 8`, `M = 6` (with `M`
  increased only for the spectral-convergence panel).
- Tested with Python 3.12, NumPy 2.4, SciPy 1.17, Matplotlib 3.10, mpmath 1.3.

