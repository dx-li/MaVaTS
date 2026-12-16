# Development Status & Roadmap

MaVaTS (`0.2.0a3`) provides a pure NumPy/SciPy implementation of major published matrix- and tensor-valued time series methods, backed by formal Lean 4 proofs, real-world walkthroughs, and a machine-readable CLI/registry layer.

## Implemented Coverage

- **Autoregression & Forecasting**: MAR (projection, ALS, separable Gaussian MLE, multi-lag, ridge, reduced-rank LS and MLE, EBIC rank selection, AIC/BIC/HQIC/CV lag-order selection), Envelope MAR (`fit_envelope_mar`, `select_envelope_dims`), Sparse MAR (spike-and-slab EMVS), Matrix ARMA (`fit_marma`, `filter_marma`, `simulate_marma`), Cointegrated MAR (`fit_cmar`, `cmar_i1_diagnostics`), Multi-term Tensor AR (`fit_tensor_ar`), and VAR/naive baselines.
- **Factor Models & Dimension Reduction**: Projected PCA, $\alpha$-PCA, lagged matrix factors, tensor Tucker factors (TOPUP, TIPUP, iTOPUP, iTIPUP), robust factors (Matrix Kendall, matrixwise Huber, entrywise IHR), constrained / partially constrained / multi-term constrained factors, refined CP factors, additive two-way dynamic factors, two-regime threshold factors (exact incremental search), and simultaneous matrix decorrelation.
- **Volatility & Online Monitoring**: First-order Matrix GARCH (full and diagonal QMLE with reverse-mode analytic gradients, filtering, simulation, one-step covariance forecasting) and sequential matrix-factor break monitoring (`MatrixFactorMonitor`, `calibrate_monitor`).
- **Model Selection, Inference & Uncertainty**: Han-Chen-Zhang (2022) IC/ER rank criteria and cached nested-subsample rank stability paths, IHR oversized-pilot rank selectors, MAR(1) asymptotic inference and Kronecker specification test, split-conformal and Adaptive Conformal Inference (ACI) entrywise & Frobenius-ball forecast sets, and MAR residual/moving-block bootstrap forecast intervals.
- **Formal Verification & Agent-Native Tooling**: 51 machine-checked Lean 4 theorems in [`formal/README.md`](../formal/README.md) across 4 modules (`0` sorrys), structured method registry (`list_methods`, `describe_method`), uniform result JSON serialization and compact summaries (`MaVaTSResult`, `result_to_dict`, `result_to_json`, `summarize_result`), and the `mavats` CLI (`methods`, `describe`, `fit`, `doctor`).

## Verification

- **Unit & statistical test suite**: Python 3.10–3.13, NumPy >= 1.26, SciPy >= 1.13; covers numerical accuracy, gradient checks, edge cases, citation completeness, real-world gallery integrity, and CLI/serialization contracts.
- **Real-world gallery**: Executable Beijing 2014 air-quality walkthroughs under [`docs/gallery/index.md`](gallery/index.md) with pinned data provenance and auditable JSON/NPZ outputs.
- **Benchmarks**: Synthetic stress studies and retained results live under [`benchmarks/README.md`](../benchmarks/README.md).

## Open Roadmap

See [`docs/roadmap.md`](roadmap.md) and [`docs/methods.md`](methods.md) for detailed per-method gaps. Key items remaining before `0.2.0` stable:

1. **Inference & Uncertainty**: Post-selection inference for sparse/reduced-rank MAR, factor-loading confidence sets, and multistep Matrix GARCH covariance forecasts.
2. **Model Extensions**: Sparse envelope MAR (SEMAR), multiple-Kronecker MARMA, transition-rank tensor AR, multiple-threshold factor models, and missing-data-aware estimators.
3. **Ecosystem & Performance**: Optional compiled kernels only where profiled bottlenecks warrant them, expanded real-world datasets, and API stabilization for `0.2.0`.
