"""Machine-readable catalog and live signature discovery for MaVaTS methods.

Provides structured metadata (:class:`MethodSpec`), task/modality filtering
(:func:`list_methods`), and live signature introspection
(:func:`describe_method`) for every public estimation, selection, inference,
monitoring, volatility, and uncertainty procedure in ``mavats``.
"""

from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MethodSpec:
    """Structured metadata describing a public MaVaTS method."""

    name: str
    module: str
    task: str
    data_kind: str
    equation: str
    robust: bool
    supports_forecast: bool
    supports_missing: bool
    key_parameters: tuple[str, ...]
    citation_keys: tuple[str, ...]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "name": self.name,
            "module": self.module,
            "task": self.task,
            "data_kind": self.data_kind,
            "equation": self.equation,
            "robust": self.robust,
            "supports_forecast": self.supports_forecast,
            "supports_missing": self.supports_missing,
            "key_parameters": list(self.key_parameters),
            "citation_keys": list(self.citation_keys),
            "summary": self.summary,
        }


_REGISTRY: tuple[MethodSpec, ...] = (
    # --- Autoregression & Forecasting ---
    MethodSpec(
        name="fit_mar",
        module="mavats.autoregression",
        task="autoregression",
        data_kind="matrix",
        equation="X_t = C + sum_{k=1}^p A_k X_{t-k} B_k^T + E_t",
        robust=False,
        supports_forecast=True,
        supports_missing=False,
        key_parameters=("method", "order", "fit_intercept", "ranks", "ridge"),
        citation_keys=("chen2021mar", "xiao2022rrmar"),
        summary="Bilinear Matrix Autoregressive model via projection, ALS, or separable Gaussian MLE, with multi-lag, intercept, ridge, and reduced-rank support.",
    ),
    MethodSpec(
        name="fit_envelope_mar",
        module="mavats.envelope",
        task="autoregression",
        data_kind="matrix",
        equation="X_t = C + sum_{k=1}^p A_k X_{t-k} B_k^T + E_t, span(A_k) subset E_R, span(B_k) subset E_C",
        robust=False,
        supports_forecast=True,
        supports_missing=False,
        key_parameters=("envelope_dims", "order", "fit_intercept", "max_iter"),
        citation_keys=("samadi2026envelope",),
        summary="Response-envelope MAR(p) linking shared autoregressive row/column spaces to reducing blocks of the separable innovation covariance.",
    ),
    MethodSpec(
        name="fit_sparse_mar",
        module="mavats.sparse",
        task="autoregression",
        data_kind="matrix",
        equation="X_t = A X_{t-1} B^T + E_t with continuous spike-and-slab priors on A, B",
        robust=False,
        supports_forecast=True,
        supports_missing=False,
        key_parameters=("spike_variance", "slab_variance", "max_iter"),
        citation_keys=("celani2024sparse",),
        summary="Sparse MAR(1) posterior mode and conditional inclusion probabilities via continuous spike-and-slab EM variable selection (EMVS).",
    ),
    MethodSpec(
        name="fit_marma",
        module="mavats.marma",
        task="autoregression",
        data_kind="matrix",
        equation="X_t = C + sum_{i=1}^p A_i X_{t-i} B_i^T + E_t - sum_{j=1}^q C_j E_{t-j} D_j^T",
        robust=False,
        supports_forecast=True,
        supports_missing=False,
        key_parameters=("ar_order", "ma_order", "method", "intercept", "n_starts"),
        citation_keys=("tsay2024marma",),
        summary="Rank-one-per-lag Matrix ARMA(p, q) via conditional least squares or separable Gaussian MLE with companion stability/invertibility checks.",
    ),
    MethodSpec(
        name="filter_marma",
        module="mavats.marma",
        task="autoregression",
        data_kind="matrix",
        equation="Conditional innovation recursion and fixed-parameter forecasting for MARMA(p, q)",
        robust=False,
        supports_forecast=True,
        supports_missing=False,
        key_parameters=("parameters",),
        citation_keys=("tsay2024marma",),
        summary="Filter conditional innovations and compute fixed-parameter forecasts for supplied MARMA parameters.",
    ),
    MethodSpec(
        name="fit_cmar",
        module="mavats.cointegration",
        task="autoregression",
        data_kind="matrix",
        equation="dX_t = C + A1 X_{t-1} A2^T + sum_{j=1}^{p-1} B1_j dX_{t-j} B2_j^T + E_t",
        robust=False,
        supports_forecast=True,
        supports_missing=False,
        key_parameters=("ranks", "difference_lags", "method", "intercept", "n_starts"),
        citation_keys=("li2024cointegration",),
        summary="Fixed-rank cointegrated matrix error-correction model (CMAR) via least squares or separable Gaussian MLE, forecasting matrix levels.",
    ),
    MethodSpec(
        name="fit_tensor_ar",
        module="mavats.tensor_autoregression",
        task="autoregression",
        data_kind="matrix_or_tensor",
        equation="X_t = sum_{l,r} X_{t-l} x_1 A_{l,r,1} ... x_K A_{l,r,K} + E_t",
        robust=False,
        supports_forecast=True,
        supports_missing=False,
        key_parameters=("terms", "method", "center", "max_iter"),
        citation_keys=("li2021tenar",),
        summary="Multi-term, multi-lag multilinear Tensor Autoregressive model (TenAR) via projection, least squares, or separable Gaussian MLE.",
    ),
    MethodSpec(
        name="fit_var",
        module="mavats.baselines",
        task="autoregression",
        data_kind="matrix_or_tensor",
        equation="vec(X_t) = c + sum_{k=1}^p Phi_k vec(X_{t-k}) + e_t",
        robust=False,
        supports_forecast=True,
        supports_missing=False,
        key_parameters=("order", "intercept", "ridge"),
        citation_keys=("chen2021mar", "hoerl1970ridge"),
        summary="Unrestricted vectorized VAR(p) baseline with optional quadratic ridge regularization.",
    ),
    MethodSpec(
        name="fit_naive",
        module="mavats.baselines",
        task="autoregression",
        data_kind="matrix_or_tensor",
        equation="X_hat_{T+h} = X_T (last) | mean(X) (mean) | 0 (zero)",
        robust=False,
        supports_forecast=True,
        supports_missing=False,
        key_parameters=("strategy",),
        citation_keys=("hyndman2006accuracy",),
        summary="Simple benchmark forecasters: random-walk last value, historical mean, or zero.",
    ),
    # --- Factor Models & Dimension Reduction ---
    MethodSpec(
        name="fit_projected_pca",
        module="mavats.factors",
        task="factor",
        data_kind="matrix",
        equation="X_t = R F_t C^T + E_t (iterative opposite-mode projection)",
        robust=False,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=("ranks", "center", "max_iter"),
        citation_keys=("yu2022projection",),
        summary="Projected PCA matrix factor estimator with orthonormal row/column loadings and iterative projection refinement.",
    ),
    MethodSpec(
        name="fit_alpha_pca",
        module="mavats.factors",
        task="factor",
        data_kind="matrix",
        equation="M_R(alpha) = (1/T) sum_t X_t X_t^T + alpha Xbar Xbar^T, alpha >= -1",
        robust=False,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=("ranks", "alpha"),
        citation_keys=("chen2021alphapca",),
        summary="Alpha-PCA matrix factor model combining first-moment (mean) and second-moment (covariance) information controlled by alpha.",
    ),
    MethodSpec(
        name="fit_lagged_factor",
        module="mavats.factors",
        task="factor",
        data_kind="matrix",
        equation="X_t = R F_t C^T + E_t via all-pair lag autocovariance matrices",
        robust=False,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=("ranks", "lags", "center"),
        citation_keys=("wang2019matrixfactor",),
        summary="Matrix factor model estimated from lagged auto-cross-covariances to separate dynamic factors from white noise.",
    ),
    MethodSpec(
        name="fit_tensor_factor",
        module="mavats.tensor",
        task="factor",
        data_kind="matrix_or_tensor",
        equation="X_t = F_t x_1 U_1 ... x_K U_K + E_t (TOPUP / TIPUP / iTOPUP / iTIPUP)",
        robust=False,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=("ranks", "method", "iterative", "lags", "center"),
        citation_keys=("chen2022tensorfactor", "han2024iterative"),
        summary="Tucker tensor factor model for matrices and higher-order tensors via TOPUP, TIPUP, iTOPUP, or iTIPUP.",
    ),
    MethodSpec(
        name="fit_matrix_kendall",
        module="mavats.robust",
        task="factor",
        data_kind="matrix",
        equation="K_R = (2 / (T(T-1))) sum_{s<t} (X_s - X_t)(X_s - X_t)^T / ||X_s - X_t||_F^2",
        robust=True,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=("ranks", "max_pairs", "random_state"),
        citation_keys=("he2025kendall",),
        summary="Heavy-tail-robust matrix factor estimator based on the matrix spatial-sign / Kendall pairwise kernel.",
    ),
    MethodSpec(
        name="fit_huber_factor",
        module="mavats.huber",
        task="factor",
        data_kind="matrix",
        equation="min_{R, C, F} sum_t H_tau(||X_t - R F_t C^T||_F)",
        robust=True,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=("ranks", "threshold", "max_iter"),
        citation_keys=("he2024huber",),
        summary="Matrixwise Huber-loss factor estimator robust to whole-matrix outliers and heavy-tailed innovations.",
    ),
    MethodSpec(
        name="fit_ihr_factor",
        module="mavats.ihr",
        task="factor",
        data_kind="matrix",
        equation="min_{R, C, F} sum_{t,i,j} H_tau(X_{t,i,j} - (R F_t C^T)_{i,j})",
        robust=True,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=("ranks", "threshold", "max_iter"),
        citation_keys=("he2023ihr",),
        summary="Iterative entrywise Huber regression (IHR) factor model robust to scattered cell-level outliers, with robust out-of-sample scoring.",
    ),
    MethodSpec(
        name="fit_constrained_factor",
        module="mavats.constrained",
        task="factor",
        data_kind="matrix",
        equation="X_t = (H_R Gamma_R) F_t (H_C Gamma_C)^T + E_t",
        robust=False,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=("ranks", "row_constraints", "column_constraints", "lags"),
        citation_keys=("chen2020constrained",),
        summary="Matrix factor model with linear subspace constraints on row and/or column loading matrices.",
    ),
    MethodSpec(
        name="fit_partial_constrained_factor",
        module="mavats.constrained",
        task="factor",
        data_kind="matrix",
        equation="X_t = [H_R Gamma_R, U_R] F_t [H_C Gamma_C, U_C]^T + E_t",
        robust=False,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=(
            "row_ranks",
            "column_ranks",
            "row_constraints",
            "column_constraints",
        ),
        citation_keys=("chen2020constrained",),
        summary="Partially constrained matrix factor model decomposing loadings into constrained and complementary unconstrained blocks.",
    ),
    MethodSpec(
        name="fit_multiterm_constrained_factor",
        module="mavats.constrained",
        task="factor",
        data_kind="matrix",
        equation="X_t = sum_{k=1}^K R_k F_{k,t} C_k^T + E_t, span(R_k) subset span(H_{R,k})",
        robust=False,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=("constraints", "ranks", "lags"),
        citation_keys=("chen2020constrained",),
        summary="Multi-term constrained matrix factor model separating identifiable overlapping constrained components with joint score reconstruction.",
    ),
    MethodSpec(
        name="fit_cp_factor",
        module="mavats.cp",
        task="factor",
        data_kind="matrix",
        equation="X_t = sum_{d=1}^D f_{t,d} a_d b_d^T + E_t",
        robust=False,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=("rank", "lags"),
        citation_keys=("chang2023cp",),
        summary="Refined CP matrix factor model recovering non-orthogonal rank-one loading pairs via generalized eigenanalysis.",
    ),
    MethodSpec(
        name="fit_two_way_dynamic",
        module="mavats.dynamic",
        task="factor",
        data_kind="matrix",
        equation="X_t = F_t L^T + Lambda G_t^T + E_t",
        robust=False,
        supports_forecast=True,
        supports_missing=False,
        key_parameters=("ranks", "orders", "max_iter"),
        citation_keys=("yuan2023dynamic",),
        summary="Additive two-way dynamic matrix factor model with covariance quasi-likelihood estimation and latent-factor forecasting.",
    ),
    MethodSpec(
        name="fit_threshold_factors",
        module="mavats.threshold",
        task="factor",
        data_kind="matrix",
        equation="X_t = R_1 F_{1,t} C_1^T 1(z_t <= r) + R_2 F_{2,t} C_2^T 1(z_t > r) + E_t",
        robust=False,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=("z", "ranks", "threshold", "trim", "max_lag"),
        citation_keys=("liu2022threshold",),
        summary="Two-regime threshold matrix factor model with exact incremental grid search over the threshold variable z_t.",
    ),
    MethodSpec(
        name="fit_matrix_decorrelation",
        module="mavats.decorrelation",
        task="factor",
        data_kind="matrix",
        equation="Z_t = W_R X_t W_C^T with block-diagonal cross-correlation structure",
        robust=False,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=("grouping", "correlation_threshold", "lags", "center"),
        citation_keys=("han2024decorrelation",),
        summary="Invertible bilinear matrix decorrelation into decoupled component blocks via threshold or adjacent-ratio grouping.",
    ),
    # --- Volatility ---
    MethodSpec(
        name="fit_matrix_garch",
        module="mavats.volatility",
        task="volatility",
        data_kind="matrix",
        equation="H_t = A0 A0^T + A1 X_{t-1} X_{t-1}^T A1^T + A2 H_{t-1} A2^T (and column factor B_t)",
        robust=False,
        supports_forecast=True,
        supports_missing=False,
        key_parameters=("dynamics", "n_starts", "max_iter", "constraint"),
        citation_keys=("yu2024garch",),
        summary="First-order Matrix GARCH conditional covariance QMLE with reverse-mode analytic gradients, full or diagonal dynamics, and one-step forecasting.",
    ),
    MethodSpec(
        name="filter_matrix_garch",
        module="mavats.volatility",
        task="volatility",
        data_kind="matrix",
        equation="Chronological recursion for (H_t, B_t, tr_t) given fixed MatrixGARCHParameters",
        robust=False,
        supports_forecast=True,
        supports_missing=False,
        key_parameters=("parameters", "initial_state"),
        citation_keys=("yu2024garch",),
        summary="Chronological conditional-covariance filter and one-step covariance forecaster for supplied Matrix GARCH parameters.",
    ),
    # --- Model & Rank Selection ---
    MethodSpec(
        name="select_mar_order",
        module="mavats.model_selection",
        task="selection",
        data_kind="matrix",
        equation="argmin_{1 <= p <= max_order} IC(p) or rolling-origin CV MSE(p)",
        robust=False,
        supports_forecast=True,
        supports_missing=False,
        key_parameters=("max_order", "criterion", "method", "fit_intercept", "ranks"),
        citation_keys=("chen2021mar", "tashman2000evaluation"),
        summary="Select MAR(p) lag order by common-sample AIC, BIC, HQIC, or rolling-origin cross-validation, returning the refitted MARResult.",
    ),
    MethodSpec(
        name="select_mar_rank",
        module="mavats.autoregression",
        task="selection",
        data_kind="matrix",
        equation="argmin_{r, s} EBIC(r, s) over reduced-rank MAR(1) fits",
        robust=False,
        supports_forecast=True,
        supports_missing=False,
        key_parameters=("max_ranks", "max_iter", "tol", "init"),
        citation_keys=("xiao2022rrmar",),
        summary="Joint row/column rank selection for reduced-rank MAR via Extended BIC (EBIC).",
    ),
    MethodSpec(
        name="select_envelope_dims",
        module="mavats.envelope",
        task="selection",
        data_kind="matrix",
        equation="argmin_{u, v} (-2 log L(u, v) + pen(N) * k(u, v))",
        robust=False,
        supports_forecast=True,
        supports_missing=False,
        key_parameters=("max_dims", "criterion", "order", "fit_intercept"),
        citation_keys=("samadi2026envelope",),
        summary="AIC, BIC, or HQIC grid selection over positive response-envelope dimensions (u, v) for EMAR(p).",
    ),
    MethodSpec(
        name="select_tensor_rank",
        module="mavats.rank_selection",
        task="selection",
        data_kind="matrix_or_tensor",
        equation="Han-Chen-Zhang (2022) IC and ER criteria for TOPUP/TIPUP/iTOPUP/iTIPUP",
        robust=False,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=("max_ranks", "method", "criterion", "penalty", "iterative"),
        citation_keys=("han2022rank",),
        summary="Published IC and eigenvalue-ratio (ER) factor-rank selection across all five penalties for TOPUP/TIPUP and iterative variants.",
    ),
    MethodSpec(
        name="tensor_rank_stability",
        module="mavats.rank_stability",
        task="selection",
        data_kind="matrix_or_tensor",
        equation="Var_{subsamples}(r_hat(c)) across penalty multiplier grid c_grid",
        robust=False,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=("c_grid", "spatial_subsets", "time_prefixes", "max_ranks"),
        citation_keys=("han2022rank",),
        summary="Nested-subsample IC rank stability paths and plateau detection across penalty multipliers.",
    ),
    MethodSpec(
        name="select_ihr_ranks",
        module="mavats.ihr",
        task="selection",
        data_kind="matrix",
        equation="Oversized-pilot ratio and threshold rank criteria from entrywise Huber factors",
        robust=True,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=("max_ranks", "method", "ridge"),
        citation_keys=("he2023ihr",),
        summary="Robust factor-rank selection using an oversized entrywise Huber pilot fit.",
    ),
    MethodSpec(
        name="eigenvalue_ratio",
        module="mavats.factors",
        task="selection",
        data_kind="matrix_or_tensor",
        equation="r_hat = argmax_k lambda_k / lambda_{k+1}",
        robust=False,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=("eigenvalues", "max_rank"),
        citation_keys=("wang2019matrixfactor",),
        summary="Eigenvalue-ratio rank heuristic for ordered non-negative spectra.",
    ),
    # --- Inference & Diagnostics ---
    MethodSpec(
        name="mar_inference",
        module="mavats.inference",
        task="inference",
        data_kind="matrix",
        equation="Asymptotic sandwich/MLE covariance and marginal Wald CIs for MAR(1)",
        robust=False,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=("method",),
        citation_keys=("chen2021mar",),
        summary="Asymptotic standard errors and marginal Wald confidence intervals for stationary zero-intercept MAR(1) coefficients.",
    ),
    MethodSpec(
        name="mar_specification_test",
        module="mavats.inference",
        task="inference",
        data_kind="matrix",
        equation="H0: Phi = B kron A (rank-one Kronecker restriction vs unrestricted VAR(1))",
        robust=False,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=(),
        citation_keys=("chen2021mar",),
        summary="Asymptotic Wald specification test for whether a VAR(1) transition matrix admits a single Kronecker MAR(1) factorization.",
    ),
    MethodSpec(
        name="cmar_i1_diagnostics",
        module="mavats.cointegration",
        task="inference",
        data_kind="matrix",
        equation="Companion-matrix unit-root count and complement full-rank check for CMAR",
        robust=False,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=("tolerance", "rcond"),
        citation_keys=("li2024cointegration",),
        summary="Numerical I(1) compatibility and companion-eigenvalue diagnostics for cointegrated matrix autoregression parameters.",
    ),
    MethodSpec(
        name="marma_diagnostics",
        module="mavats.marma",
        task="inference",
        data_kind="matrix",
        equation="Spectral radii of full AR and MA companion polynomials",
        robust=False,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=("tolerance", "max_dense_dimension"),
        citation_keys=("tsay2024marma",),
        summary="Full-polynomial companion stability and invertibility diagnostics for MARMA(p, q) parameters.",
    ),
    # --- Online Monitoring ---
    MethodSpec(
        name="MatrixFactorMonitor",
        module="mavats.monitoring",
        task="monitoring",
        data_kind="matrix",
        equation="Sequential randomized power-transformed loading-break test over trailing windows",
        robust=False,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=(
            "rank",
            "projection_rank",
            "horizon",
            "statistic",
            "critical_value",
        ),
        citation_keys=("he2024breaks",),
        summary="Stateful online monitor detecting structural breaks in matrix factor loading spaces one observation at a time.",
    ),
    MethodSpec(
        name="calibrate_monitor",
        module="mavats.calibration",
        task="monitoring",
        data_kind="matrix",
        equation="Finite-horizon zero-drift iid Gaussian reference boundary for MatrixFactorMonitor",
        robust=False,
        supports_forecast=False,
        supports_missing=False,
        key_parameters=("horizon", "alpha", "statistic", "eta", "replications"),
        citation_keys=("he2024breaks",),
        summary="Exact (max) or Monte Carlo (partial-sum) finite-horizon Gaussian-reference critical value calibration for MatrixFactorMonitor.",
    ),
    # --- Uncertainty & Evaluation ---
    MethodSpec(
        name="conformal_forecast_intervals",
        module="mavats.uncertainty",
        task="uncertainty",
        data_kind="matrix_or_tensor",
        equation="Split conformal and Adaptive Conformal Inference (ACI) entrywise & Frobenius balls",
        robust=True,
        supports_forecast=True,
        supports_missing=False,
        key_parameters=(
            "fit_fn",
            "horizon",
            "alpha",
            "calibration_size",
            "adaptive",
            "step_size",
        ),
        citation_keys=("gibbs2021aci", "tashman2000evaluation"),
        summary="Distribution-free split conformal and ACI entrywise intervals and Frobenius-norm prediction balls for any matrix/tensor forecaster.",
    ),
    MethodSpec(
        name="bootstrap_mar_forecast",
        module="mavats.uncertainty",
        task="uncertainty",
        data_kind="matrix",
        equation="Residual or moving-block bootstrap paths propagated through fitted MAR(p)",
        robust=False,
        supports_forecast=True,
        supports_missing=False,
        key_parameters=(
            "result",
            "observations",
            "horizon",
            "n_boot",
            "block_length",
            "alpha",
            "random_state",
        ),
        citation_keys=("politis1994bootstrap", "chen2021mar"),
        summary="Conditional residual and moving-block bootstrap forecast intervals and Frobenius balls for a fitted MARResult.",
    ),
    MethodSpec(
        name="rolling_forecast",
        module="mavats.model_selection",
        task="uncertainty",
        data_kind="matrix_or_tensor",
        equation="Chronological expanding- or rolling-window out-of-sample MSE evaluation",
        robust=False,
        supports_forecast=True,
        supports_missing=False,
        key_parameters=("fit", "initial_train_size", "horizon", "step", "window"),
        citation_keys=("tashman2000evaluation",),
        summary="Chronological rolling-origin forecast evaluator for arbitrary matrix/tensor forecaster factories.",
    ),
)

_BY_NAME: dict[str, MethodSpec] = {spec.name: spec for spec in _REGISTRY}


def _json_default(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else str(value)
    if isinstance(value, (tuple, list)):
        return [_json_default(v) for v in value]
    if isinstance(value, np.generic):
        return _json_default(value.item())
    return repr(value)


def _docstring_first_paragraph(obj: Any) -> str:
    doc = inspect.getdoc(obj) or ""
    if not doc:
        return ""
    return doc.split("\n\n", 1)[0].replace("\n", " ").strip()


def _resolve_callable(spec: MethodSpec) -> Any:
    module = importlib.import_module(spec.module)
    return getattr(module, spec.name)


def list_methods(
    task: str | None = None,
    data_kind: str | None = None,
    robust: bool | None = None,
) -> list[dict[str, Any]]:
    """Return a JSON-serializable list of registered MaVaTS methods.

    Parameters
    ----------
    task : str, optional
        Filter by task category (``'autoregression'``, ``'factor'``,
        ``'volatility'``, ``'selection'``, ``'inference'``, ``'monitoring'``,
        ``'uncertainty'``).
    data_kind : str, optional
        Filter by data modality: ``'matrix'`` returns methods supporting
        matrices (both ``'matrix'`` and ``'matrix_or_tensor'``); ``'tensor'``
        returns methods supporting higher-order tensors (``'tensor'`` and
        ``'matrix_or_tensor'``); ``'matrix_or_tensor'`` matches exact
        dual-modality methods.
    robust : bool, optional
        Filter by outlier/heavy-tail robustness flag.

    Returns
    -------
    list of dict
        Sorted list of JSON-serializable method descriptors.

    References
    ----------
    Method catalog indexing the estimators in ``docs/citations.md``
    (e.g. Chen, Xiao and Yang 2021,
    https://doi.org/10.1016/j.jeconom.2020.07.015; Chen, Yang and Zhang 2022,
    https://doi.org/10.1080/01621459.2021.1912757). Cite the individual
    estimator's ``citation_keys`` when using a discovered method.
    """
    task_norm = task.lower() if task is not None else None
    kind_norm = data_kind.lower() if data_kind is not None else None
    if kind_norm is not None and kind_norm not in (
        "matrix",
        "tensor",
        "matrix_or_tensor",
    ):
        raise ValueError("data_kind must be 'matrix', 'tensor', or 'matrix_or_tensor'")
    results: list[dict[str, Any]] = []
    for spec in _REGISTRY:
        if task_norm is not None and spec.task != task_norm:
            continue
        if kind_norm is not None:
            if kind_norm == "matrix_or_tensor":
                if spec.data_kind != "matrix_or_tensor":
                    continue
            elif spec.data_kind not in (kind_norm, "matrix_or_tensor"):
                continue
        if robust is not None and spec.robust is not bool(robust):
            continue
        results.append(spec.to_dict())
    return results


def describe_method(name: str) -> dict[str, Any]:
    """Inspect a registered method and return its structured JSON schema.

    Combines static catalog metadata (:class:`MethodSpec`) with live
    :func:`inspect.signature` parameter metadata (names, kinds, required flag,
    defaults, and annotations) from the imported callable.

    Parameters
    ----------
    name : str
        Registered method name (e.g. ``'fit_mar'``, ``'fit_projected_pca'``).

    Returns
    -------
    dict
        JSON-serializable schema describing the method and its parameters.

    References
    ----------
    Method introspection utility for estimators indexed in ``docs/citations.md``
    (e.g. Chen, Xiao and Yang 2021,
    https://doi.org/10.1016/j.jeconom.2020.07.015). Cite the returned
    ``citation_keys`` when using the described estimator.
    """
    spec = _BY_NAME.get(name)
    if spec is None:
        known = ", ".join(sorted(_BY_NAME))
        raise KeyError(f"Unknown MaVaTS method {name!r}. Registered methods: {known}")
    target = _resolve_callable(spec)
    sig = inspect.signature(target)
    parameters: list[dict[str, Any]] = []
    for param in sig.parameters.values():
        has_default = param.default is not inspect.Parameter.empty
        required = not has_default and param.kind not in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        )
        annotation = (
            None
            if param.annotation is inspect.Parameter.empty
            else (
                param.annotation.__name__
                if isinstance(param.annotation, type)
                else str(param.annotation)
            )
        )
        parameters.append(
            {
                "name": param.name,
                "kind": param.kind.name.lower(),
                "required": required,
                "has_default": has_default,
                "default": _json_default(param.default) if has_default else None,
                "annotation": annotation,
            }
        )
    payload = spec.to_dict()
    payload["canonical_name"] = f"{spec.module}.{spec.name}"
    payload["signature"] = f"{spec.name}{sig}"
    payload["docstring_summary"] = _docstring_first_paragraph(target)
    payload["parameters"] = parameters
    return payload
