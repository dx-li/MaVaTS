# AGENTS.md — Developer & Scientific Agent Guide for MaVaTS

MaVaTS is a pure NumPy/SciPy Python library for matrix- and tensor-valued time series (`Python >= 3.10`, `numpy >= 1.26`, `scipy >= 1.13`), paired with machine-checked Lean 4 proofs (`formal/`) and an auditable real-world gallery (`docs/gallery/`).

## Architecture Map

| Directory / File | Purpose |
| --- | --- |
| `mavats/` | Core library (time-first arrays `(T, m, n)` or `(T, d_1, ..., d_K)`). |
| `mavats/autoregression.py`, `envelope.py`, `sparse.py`, `marma.py`, `cointegration.py`, `tensor_autoregression.py` | Bilinear & multilinear autoregression / ARMA / cointegration estimators. |
| `mavats/factors.py`, `tensor.py`, `robust.py`, `huber.py`, `ihr.py`, `constrained.py`, `cp.py`, `dynamic.py`, `threshold.py`, `decorrelation.py` | Tucker, CP, robust, constrained, additive dynamic, threshold, and decorrelation factor models. |
| `mavats/volatility.py`, `monitoring.py`, `calibration.py` | Matrix GARCH QMLE (with reverse-mode adjoint gradient) and online factor-break monitoring. |
| `mavats/model_selection.py`, `rank_selection.py`, `rank_stability.py`, `inference.py`, `uncertainty.py` | Lag/rank selection, MAR(1) inference & tests, split conformal/ACI and MAR bootstrap intervals. |
| `mavats/registry.py`, `serialization.py`, `cli.py`, `__main__.py` | Machine-readable method catalog (`list_methods`, `describe_method`), uniform result serialization (`MaVaTSResult`, `result_to_dict`, `result_to_json`, `summarize_result`), and `mavats` CLI. |
| `mavats/_validation.py`, `_envelope_optimization.py` | Private input validation and Grassmann optimization helpers. |
| `mavats/MAR.py`, `alphaPCA.py`, `factormodel.py` | Legacy compatibility entry points (preserve backward compatibility). |
| `formal/` | Lean 4 + Mathlib formal proofs (4 modules, 51 theorems, 0 `sorry`s). |
| `examples/air_quality/` & `docs/gallery/` | Bundled Beijing 2014 air-quality walkthroughs and pinned provenance. |
| `benchmarks/` | Synthetic stress studies and retained benchmark summaries. |
| `tests/` | Unit, numerical, oracle, citation, release-metadata, real-world gallery, and CLI tests. |

## Essential Commands

```bash
# Run full test suite
.venv/bin/pytest -q

# Fast targeted checks
.venv/bin/pytest -q tests/test_citations.py tests/test_release_metadata.py tests/test_real_world_documentation.py tests/test_agent_native.py

# Reinstall editable package after changing pyproject.toml entrypoints
uv pip install --python .venv/bin/python --no-deps -e .

# Formatting (Black + isort with black profile)
.venv/bin/black --check mavats tests
.venv/bin/isort --check mavats tests

# CLI discovery and execution
.venv/bin/mavats doctor --json
.venv/bin/mavats methods --json
.venv/bin/mavats describe fit_mar --json
.venv/bin/mavats fit fit_mar data.npy --params '{"method": "als"}' --horizon 3 --json

# Build Lean 4 proofs (requires Lean 4 / lake toolchain)
cd formal && lake build
```

## Key Mathematical & Numerical Invariants

1. **Time-first layout**: Observations always have shape `(T, m, n)` (matrices) or `(T, d_1, ..., d_K)` (tensors). Forecasts have shape `(horizon, *spatial_shape)`.
2. **Column-major (`vec_F`) Kronecker convention**: `vec_F(A X B^T) = (B kron A) vec_F(X)` (proved in `formal/MaVaTSFormal/Kronecker.lean`).
3. **Orthonormal Tucker loadings**: Modern Tucker factor estimators (`fit_projected_pca`, `fit_alpha_pca`, `fit_lagged_factor`, `fit_tensor_factor`, `fit_matrix_kendall`, `fit_huber_factor`, `fit_ihr_factor`) return orthonormal loading columns (`U.T @ U = I`). Compare loading *spaces* via `mavats.metrics.subspace_distance`, not raw coordinates.
4. **Scale-aware numerics**: Estimators rescale internally by `data_scale` to avoid floating-point overflow/underflow and restore physical units on output. Never silently replace non-converged or rejected fits.
5. **No data leakage in evaluation**: Chronological splits (`rolling_forecast`, `conformal_forecast_intervals`, `examples/air_quality`) must fit preprocessing and model parameters strictly on past observations.

## Naming & API Conventions

- Estimators: `fit_<model>(X, ...)` returning a `*Result` dataclass.
- Selectors: `select_<quantity>(X, ...)` returning a result dataclass with `.result` holding the refitted model when applicable.
- Filters / Simulators: `filter_<model>`, `simulate_<model>`.
- Diagnostics / Tests: `<model>_diagnostics`, `mar_inference`, `mar_specification_test`.
- Every public result dataclass exposes `.to_dict(include_arrays=False)`, `.to_json(include_arrays=False, indent=None)`, `.summary()`, and a compact `__repr__`. Use `include_arrays=False` (default) when inspecting results in an agent loop so large NumPy arrays stay summarized by shape/extrema/Frobenius norm.

## Mandatory Repository Guardrails (CI / Tests)

1. **Citation test (`tests/test_citations.py`)**:
   - Every top-level public function or class in every non-`_` module under `mavats/*.py` MUST have a row in `docs/citations.md` referencing a BibTeX key in `docs/references.bib`.
   - Every top-level public function in `mavats/*.py` MUST include a `References\n` section in its docstring with a primary-source URL (`doi.org`, `arxiv.org`, `academic.oup.com`, `yuefenghan.github.io`, or `link.springer.com`).
   - Keep internal helpers private (`_helper`) so only intentional public APIs enter the index.
2. **Release metadata (`tests/test_release_metadata.py`)**:
   - `mavats.__version__` must match `pyproject.toml`.
   - `README.md` must contain `mavats==<version>` and use absolute `https://` links (GitHub blob links must use `https://github.com/dx-li/MaVaTS/blob/v<version>/<existing-file>`).
3. **Real-world gallery (`tests/test_real_world_documentation.py`)**:
   - Every `fit_*` and `select_*` symbol exported in `mavats.__all__` must have an entry in `examples/air_quality/cases.py` and matching auditable files (`<id>.json`, `<id>.md`, `<id>.png`, `<id>.npz`) in `docs/gallery/`.
   - `docs/gallery/provenance.json` records SHA-256 fingerprints of `mavats/*.py` and `examples/air_quality/*.py`; update gallery outputs and provenance when modifying package sources.
4. **Method Registry (`mavats/registry.py`)**:
   - When adding a new public method, register a `MethodSpec` in `mavats/registry.py` and verify every `key_parameters` name matches the live signature (`describe_method`).
