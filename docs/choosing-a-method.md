# Choosing a Method in MaVaTS

Start here if you have a time-first array `X` of shape `(T, m, n)` (a sequence of `m × n` matrices) or `(T, d_1, ..., d_K)` (a sequence of `K`-way tensors).

## Quick Decision Table

| Goal | Data shape | Start with | When to switch |
| --- | --- | --- | --- |
| **Forecast stationary matrix series** | `(T, m, n)` | `fit_mar(X, method="als")` | Use `method="mle"` for separable error covariance, `select_mar_order` to choose lag `p`, `fit_mar(..., ranks=(r, s))` or `select_mar_rank` for low-rank transitions, `fit_envelope_mar` when mean and covariance share a reducing space, `fit_sparse_mar` for sparse support, or `fit_marma` when residuals show moving-average autocorrelation. |
| **Forecast non-stationary / I(1) levels** | `(T, m, n)` | `fit_cmar(X, ranks=(r1, r2))` | Check `result.i1_diagnostics()` for unit roots and full-rank complements. |
| **Forecast higher-order tensors** | `(T, d_1, ..., d_K)` | `fit_tensor_ar(X, terms=(1,))` | Increase `terms=(2, 1)` for multi-term or multi-lag dynamics; compare against `fit_var` / `fit_naive`. |
| **Forecast uncertainty intervals** | Matrix or tensor | `conformal_forecast_intervals` | Set `adaptive=True` (ACI) under distribution shift, or use `bootstrap_mar_forecast` for fast parametric residual/block bootstrap on a fitted `MARResult`. |
| **Extract latent factors (clean data)** | `(T, m, n)` | `fit_projected_pca(X, ranks=(r, c))` | Use `fit_alpha_pca` when the sample mean carries factor signal (`alpha > -1`), `fit_lagged_factor` when white noise is cross-sectionally correlated, `fit_two_way_dynamic` for additive row+column effects with forecasting, or `fit_cp_factor` for non-orthogonal rank-1 components. |
| **Extract tensor factors** | `(T, d_1, ..., d_K)` | `fit_tensor_factor(X, ranks=..., method="tipup", iterative=True)` | Switch to `method="topup"` if signal cancellation degrades TIPUP; choose ranks with `select_tensor_rank` or `tensor_rank_stability`. |
| **Handle outliers or heavy tails** | `(T, m, n)` | `fit_huber_factor` or `fit_matrix_kendall` | Use `fit_huber_factor` / `fit_matrix_kendall` for whole-matrix outliers or heavy tails; use `fit_ihr_factor` + `select_ihr_ranks` for scattered entrywise corruption. |
| **Incorporate known loading structure** | `(T, m, n)` | `fit_constrained_factor` | Use `fit_partial_constrained_factor` for constrained + unconstrained blocks, or `fit_multiterm_constrained_factor` for multiple overlapping constrained terms. |
| **Regime-switching factors** | `(T, m, n)` + `z` `(T,)` | `fit_threshold_factors(X, z=z, ranks=...)` | Supply `threshold=...` if known, or omit it to run the exact incremental grid search. |
| **Decouple correlated modes** | `(T, m, n)` | `fit_matrix_decorrelation(X)` | Use `blocks()` to model decoupled component groups separately and `inverse_blocks()` to reconstruct. |
| **Model conditional covariance / volatility** | `(T, m, n)` zero-mean | `fit_matrix_garch(X, dynamics="diagonal")` | Try `dynamics="full"` when sample size supports dense `A1, A2, B1, B2`; use `filter_matrix_garch` for fixed-parameter filtering. |
| **Detect loading breaks online** | `(T, m, n)` stream | `MatrixFactorMonitor` + `calibrate_monitor` | Call `.update(X_new)` sequentially; save/restore state with `state_dict()` and `from_state()`. |

---

## Concrete Recipes

### 1. Matrix Forecasting with Order Selection and Conformal Intervals

```python
from mavats import select_mar_order, fit_mar, conformal_forecast_intervals

sel = select_mar_order(X, max_order=3, criterion="bic", fit_intercept=True)
model = sel.result
point_forecast = model.forecast(5)

intervals = conformal_forecast_intervals(
    X,
    fit_fn=lambda train: fit_mar(train, order=sel.order, fit_intercept=True),
    horizon=1,
    alpha=0.1,
    adaptive=True,
)
print(intervals.summary())
```

### 2. Dimension Reduction & Rank Selection

```python
from mavats import select_tensor_rank, fit_projected_pca

rank_res = select_tensor_rank(X, max_ranks=(4, 4), method="tipup", criterion="ic", iterative=True)
fac = fit_projected_pca(X, ranks=rank_res.ranks)
scores = fac.transform(X_new)
reconstructed = fac.inverse_transform(scores)
```

### 3. Outlier-Contaminated Matrix Panels

```python
from mavats import fit_huber_factor, fit_ihr_factor, fit_matrix_kendall

# Whole-matrix spikes or heavy-tailed elliptical noise:
huber_fit = fit_huber_factor(X, ranks=(2, 2))
kendall_fit = fit_matrix_kendall(X, ranks=(2, 2))

# Scattered corrupted entries across rows/columns:
ihr_fit = fit_ihr_factor(X, ranks=(2, 2))
```

### 4. Non-Stationary / Cointegrated Series

```python
from mavats import fit_cmar

cmar = fit_cmar(X, ranks=(1, 1), difference_lags=1, method="mle", fit_intercept=True)
diag = cmar.i1_diagnostics()
levels_forecast = cmar.forecast(5)
```

### 5. Conditional Volatility (Matrix GARCH)

```python
from mavats import fit_matrix_garch

# Pass zero-mean returns or residuals from a mean model:
garch = fit_matrix_garch(residuals, dynamics="diagonal")
next_cov = garch.forecast_one()
print(garch.summary())
```

### 6. Online Structural-Break Monitoring

```python
from mavats import MatrixFactorMonitor, calibrate_monitor

cal = calibrate_monitor(horizon=100, alpha=0.05, statistic="max")
monitor = MatrixFactorMonitor(X_train, rank=2, projection_rank=2, horizon=100, **cal.monitor_kwargs)
for x_new in X_stream:
    step = monitor.update(x_new)
    if step.alarm:
        print(f"Alarm at monitoring step {step.monitoring_index}: stat={step.statistic:.3f}")
        break
```

---

## Programmatic Discovery

You can query all registered methods, equations, and parameter schemas directly from Python or the CLI:

```python
from mavats import list_methods, describe_method

robust_methods = list_methods(robust=True)
schema = describe_method("fit_mar")
```

```bash
mavats methods --task factor
mavats describe fit_envelope_mar --json
```
