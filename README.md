# MaVaTS

**MaVaTS** is a pure NumPy/SciPy library for matrix- and tensor-valued time series analysis, covering bilinear autoregression, Tucker and CP factor modeling, conditional volatility, online break monitoring, and distribution-free forecast uncertainty. Every estimator follows a time-first `(T, m, n)` or `(T, d_1, ..., d_K)` convention, returns structured diagnostic results, and links directly to its source literature.

## Quick Start

```python
import numpy as np
from mavats import fit_mar, conformal_forecast_intervals, fit_projected_pca
from mavats.simulation import simulate_mar, simulate_factor

# 1. Forecast a matrix time series with adaptive conformal intervals
X = simulate_mar(250, np.diag([0.6, 0.7]), np.diag([0.5, 0.6, 0.4]), random_state=42)
model = fit_mar(X, method="als")
future = model.forecast(5)  # shape (5, 2, 3)
intervals = conformal_forecast_intervals(
    X, fit_fn=lambda tr: fit_mar(tr, method="als"), horizon=1, alpha=0.1, adaptive=True
)

# 2. Recover low-rank row/column factor spaces
fac = fit_projected_pca(simulate_factor(200, (12, 15), (2, 3), random_state=7).observations, ranks=(2, 3))
print(model.summary())
```

## Method Overview

### Autoregression & Forecasting

| Method | Model | Entry point |
| --- | --- | --- |
| Matrix AR (MAR) | $X_t = C + \sum_{k=1}^p A_k X_{t-k} B_k^\top + E_t$ (projection, ALS, MLE, reduced-rank) | `fit_mar` |
| Envelope MAR (EMAR) | MAR with shared response-reducing innovation covariance spaces | `fit_envelope_mar` |
| Sparse MAR | Continuous spike-and-slab EM variable selection for MAR(1) | `fit_sparse_mar` |
| Matrix ARMA | Rank-one-per-lag conditional LS / separable Gaussian MLE | `fit_marma`, `filter_marma` |
| Cointegrated MAR (CMAR) | Matrix error-correction model for $I(1)$ levels | `fit_cmar`, `cmar_i1_diagnostics` |
| Tensor AR (TenAR) | Multi-term, multi-lag multilinear tensor autoregression | `fit_tensor_ar` |
| Baselines | Unrestricted ridge-VAR and naive last/mean/zero forecasters | `fit_var`, `fit_naive` |

### Factor Models & Dimension Reduction

| Method | Model | Entry point |
| --- | --- | --- |
| Projected / Alpha / Lagged PCA | $X_t = R F_t C^\top + E_t$ (orthonormal Tucker loadings) | `fit_projected_pca`, `fit_alpha_pca`, `fit_lagged_factor` |
| Tensor Tucker Factors | TOPUP, TIPUP, iTOPUP, iTIPUP for arbitrary-order tensors | `fit_tensor_factor` |
| Robust Factors | Matrix Kendall, matrixwise Huber, and entrywise IHR | `fit_matrix_kendall`, `fit_huber_factor`, `fit_ihr_factor` |
| Constrained Factors | Full, partial four-block, and multi-term loading constraints | `fit_constrained_factor`, `fit_partial_constrained_factor`, `fit_multiterm_constrained_factor` |
| CP & Dynamic Factors | Non-orthogonal CP factors; additive two-way dynamic factors | `fit_cp_factor`, `fit_two_way_dynamic` |
| Threshold & Decorrelation | Two-regime threshold factors; invertible block decorrelation | `fit_threshold_factors`, `fit_matrix_decorrelation` |

### Volatility & Online Monitoring

| Method | Model | Entry point |
| --- | --- | --- |
| Matrix GARCH | First-order matrix conditional covariance QMLE (full or diagonal) | `fit_matrix_garch`, `filter_matrix_garch` |
| Online Break Monitor | Sequential randomized loading-space break monitor + calibration | `MatrixFactorMonitor`, `calibrate_monitor` |

### Model Selection, Inference & Uncertainty

| Method | Model | Entry point |
| --- | --- | --- |
| Order & Dimension Selection | MAR lag order (AIC/BIC/HQIC/CV), MAR rank (EBIC), EMAR dims | `select_mar_order`, `select_mar_rank`, `select_envelope_dims` |
| Factor Rank Selection | Han-Chen-Zhang IC/ER criteria, subsample stability paths, IHR ranks | `select_tensor_rank`, `tensor_rank_stability`, `select_ihr_ranks` |
| MAR Inference & Tests | Asymptotic Wald intervals and Kronecker specification test | `mar_inference`, `mar_specification_test` |
| Forecast Uncertainty | Split conformal / ACI entrywise & Frobenius balls; MAR bootstrap | `conformal_forecast_intervals`, `bootstrap_mar_forecast`, `rolling_forecast` |

## Installation

Requires Python 3.10+, NumPy >= 1.26, and SciPy >= 1.13.

```bash
# Install the 0.2.0a3 prerelease from PyPI
python -m pip install "mavats==0.2.0a3"

# Or install from source with dev / plotting extras
git clone https://github.com/dx-li/MaVaTS.git
cd MaVaTS
python -m pip install -e ".[dev]"
```

## CLI & Agent-Native Interface

Every registered estimator is discoverable via `mavats` CLI commands and structured JSON schemas, and every `*Result` object exposes `.to_dict()`, `.to_json()`, `.summary()`, and a compact `__repr__` (summarizing large NumPy arrays by shape, extrema, and Frobenius norm by default).

```bash
mavats doctor --json
mavats methods --task autoregression
mavats describe fit_mar --json
mavats fit fit_mar data.npy --params '{"method": "als", "order": 1}' --horizon 5 --json
```

```python
from mavats import list_methods, describe_method, fit_mar

methods = list_methods(task="factor", robust=True)
schema = describe_method("fit_mar")
res = fit_mar(X, method="als")
payload = res.to_dict()            # compact JSON-ready diagnostics (include_arrays=False)
json_text = res.to_json(indent=2)
```

## Formal Verification in Lean 4

Core algebraic, spectral, optimization, and statistical-inference identities underlying MaVaTS are machine-checked in Lean 4 + Mathlib under [`formal/README.md`](https://github.com/dx-li/MaVaTS/blob/v0.2.0a3/formal/README.md) (**51 theorems across 4 modules, 0 `sorry`s**):

- `Kronecker.lean`: bilinear Kronecker identity, Van Loan rearrangement isometry, and gauge symmetries.
- `AlphaPCAAndTopup.lean`: $\alpha$-PCA PSD reformulation and TOPUP primal-dual trace equivalence.
- `RankAndGauge.lean`: sparse MAR coefficient/covariance gauge minimizers, Han-Chen-Zhang IC discrete convexity, and clamped-EM monotonicity analysis.
- `InferenceAndEnvelope.lean`: bordered MAR information matrix invertibility/sandwich identities and envelope Grassmann determinant identities.

## Documentation & Examples

- [Choosing a Method](https://github.com/dx-li/MaVaTS/blob/v0.2.0a3/docs/choosing-a-method.md) — 1-page decision guide and recipes
- [Method Inventory & Equations](https://github.com/dx-li/MaVaTS/blob/v0.2.0a3/docs/methods.md) — mathematical assumptions and algorithm notes
- [Real-World Gallery](https://github.com/dx-li/MaVaTS/blob/v0.2.0a3/docs/gallery/index.md) and [Data Protocol](https://github.com/dx-li/MaVaTS/blob/v0.2.0a3/docs/real-world-examples.md) — Beijing air-quality walkthroughs
- [API Reference](https://dx-li.github.io/MaVaTS/mavats.html) — generated module documentation
- [Citation Index](https://github.com/dx-li/MaVaTS/blob/v0.2.0a3/docs/citations.md) — canonical method-to-paper mapping
- [Benchmarks](https://github.com/dx-li/MaVaTS/blob/v0.2.0a3/benchmarks/README.md) and [Development Status](https://github.com/dx-li/MaVaTS/blob/v0.2.0a3/docs/development-status.md)
- [Changelog](https://github.com/dx-li/MaVaTS/blob/v0.2.0a3/CHANGELOG.md) and [Contributing](https://github.com/dx-li/MaVaTS/blob/v0.2.0a3/CONTRIBUTING.md)

## Citation & License

Please cite the methodological papers for the estimators you use; full BibTeX entries live in [`docs/references.bib`](https://github.com/dx-li/MaVaTS/blob/v0.2.0a3/docs/references.bib). MaVaTS is released under the [MIT License](https://github.com/dx-li/MaVaTS/blob/v0.2.0a3/LICENSE).
