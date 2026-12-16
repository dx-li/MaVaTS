"""Chronological out-of-sample evaluation, including all preprocessing.

References
----------
Tashman (2000), *Out-of-Sample Tests of Forecasting Accuracy: An Analysis and
Review*, https://doi.org/10.1016/S0169-2070(00)00065-0, discusses rolling origins,
recalibration and fixed/rolling windows. This module implements that evaluation
design; it does not claim a new matrix-specific estimator or an iid error test.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from ._validation import as_series, positive_int, ranks_tuple
from .autoregression import MARResult, fit_mar
from .metrics import mean_squared_error


@dataclass
class ForecastEvaluation:
    """One entry per forecast origin; errors have shape (origin, horizon)."""

    origins: np.ndarray
    errors: np.ndarray
    fit_seconds: np.ndarray
    predictions: np.ndarray

    @property
    def mse(self):
        """Aggregate over forecast origins and horizons."""
        scale = np.max(self.errors)
        if scale == 0 or np.isinf(scale):
            return float(scale)
        return float(np.mean(self.errors / scale) * scale)


def rolling_forecast(X, fit, *, initial_train_size, horizon=1, step=1, window=None):
    """Evaluate a model factory on expanding or fixed chronological windows.

    ``fit(training_array)`` must return an object with ``forecast(horizon)``.
    Preprocessing and tuning belong inside the factory and can see only the
    supplied training data. Overlapping horizons are allowed and have dependent
    errors; this function does not attach iid standard errors to them.

    References
    ----------
    Tashman (2000), *Out-of-Sample Tests of Forecasting Accuracy: An Analysis
    and Review*, https://doi.org/10.1016/S0169-2070(00)00065-0. The callable
    factory and arbitrary matrix/tensor output shapes are software extensions
    of the rolling-origin evaluation design.
    """
    X = as_series(X, ndim=None)
    initial = positive_int(initial_train_size, "initial_train_size")
    horizon = positive_int(horizon, "horizon")
    step = positive_int(step, "step")
    if initial + horizon > len(X):
        raise ValueError(
            "series must contain an initial training window and full test horizon"
        )
    if window is not None:
        window = positive_int(window, "window")
        if window > initial:
            raise ValueError("window cannot exceed initial_train_size")
    origins = np.arange(initial, len(X) - horizon + 1, step)
    predictions, errors, timings = [], [], []
    for origin in origins:
        start = 0 if window is None else origin - window
        training = X[start:origin].copy()
        begin = perf_counter()
        model = fit(training)
        timings.append(perf_counter() - begin)
        raw_prediction = np.asarray(model.forecast(horizon))
        if np.iscomplexobj(raw_prediction) or raw_prediction.dtype.kind not in "biuf":
            raise ValueError("forecast must contain real numeric values")
        prediction = np.asarray(raw_prediction, dtype=float)
        actual = X[origin : origin + horizon]
        if prediction.shape != actual.shape or not np.isfinite(prediction).all():
            raise ValueError(
                "forecast must be finite and match (horizon, *spatial_shape)"
            )
        predictions.append(prediction)
        errors.append([mean_squared_error(y, yp) for y, yp in zip(actual, prediction)])
    return ForecastEvaluation(
        origins, np.asarray(errors), np.asarray(timings), np.asarray(predictions)
    )


@dataclass(frozen=True)
class MAROrderSelectionResult:
    """Lag-order selection grid and refitted full-sample MAR result."""

    order: int
    criterion: str
    orders: np.ndarray
    scores: np.ndarray
    result: MARResult
    converged: np.ndarray


def _mar_param_count(order, shape, *, method, fit_intercept, ranks):
    m, n = shape
    if ranks is None:
        per_lag = m * m + n * n - 1
    else:
        r, s = ranks
        per_lag = r * (2 * m - r) + s * (2 * n - s) - 1
    total = order * per_lag
    if fit_intercept:
        total += m * n
    if method == "mle":
        total += (m * (m + 1)) // 2 + (n * (n + 1)) // 2 - 1
    return total


def select_mar_order(
    observations,
    max_order=4,
    criterion="bic",
    method="als",
    *,
    fit_intercept=False,
    ranks=None,
    cv_horizon=1,
    cv_origins=5,
    **fit_kwargs,
):
    """Select the MAR(p) lag order by information criterion or rolling-origin CV.

    All candidate orders ``1..max_order`` are scored on the same effective
    sample size ``N = T - max_order`` so likelihood/SSE deviances are directly
    comparable. Once the minimum-score order is chosen, the returned ``result``
    is refitted on the complete input series.

    Parameters
    ----------
    observations : array_like, shape (T, m, n)
        Finite real matrix time series.
    max_order : int, default 4
        Maximum candidate lag order (at least 1).
    criterion : {'bic', 'aic', 'hqic', 'cv'}, default 'bic'
        Selection criterion. ``'cv'`` evaluates rolling-origin forecast MSE
        over the final ``cv_origins`` origins at horizon ``cv_horizon``.
    method : {'als', 'mle', 'projection'}, default 'als'
        Estimation method passed to :func:`fit_mar`.
    fit_intercept : bool, default False
        Whether to profile a free matrix intercept.
    ranks : (row_rank, column_rank), optional
        Optional reduced-rank constraints forwarded to :func:`fit_mar`.
    cv_horizon : int, default 1
        Forecast horizon when ``criterion='cv'``.
    cv_origins : int, default 5
        Number of rolling forecast origins when ``criterion='cv'``.
    **fit_kwargs
        Additional keyword arguments forwarded to :func:`fit_mar`.

    Returns
    -------
    MAROrderSelectionResult
        Selected lag order, candidate score profile, convergence flags, and
        full-sample fitted :class:`MARResult`.

    References
    ----------
    Chen, R., Xiao, H. and Yang, D. (2021), "Autoregressive Models for
    Matrix-Valued Time Series", https://doi.org/10.1016/j.jeconom.2020.07.015.
    Tashman, L. J. (2000), "Out-of-Sample Tests of Forecasting Accuracy: An
    Analysis and Review", https://doi.org/10.1016/S0169-2070(00)00065-0.
    """
    max_order = positive_int(max_order, "max_order")
    criterion = str(criterion).lower()
    if criterion not in ("aic", "bic", "hqic", "cv"):
        raise ValueError("criterion must be 'aic', 'bic', 'hqic', or 'cv'")
    if method not in ("als", "mle", "projection"):
        raise ValueError("method must be 'als', 'mle', or 'projection'")
    X = as_series(observations, min_samples=max_order + 2)
    T, m, n = X.shape
    resolved_ranks = ranks_tuple(ranks, (m, n))
    orders = np.arange(1, max_order + 1, dtype=int)
    scores = np.empty(max_order, dtype=float)
    converged = np.empty(max_order, dtype=bool)
    n_eff = T - max_order
    if criterion == "cv":
        cv_horizon = positive_int(cv_horizon, "cv_horizon")
        cv_origins = positive_int(cv_origins, "cv_origins")
        initial_train = T - cv_horizon - cv_origins + 1
        if initial_train <= max_order + 1:
            raise ValueError(
                "series is too short for the requested max_order, cv_origins and cv_horizon"
            )
        for idx, p in enumerate(orders):
            eval_res = rolling_forecast(
                X,
                lambda train, order_p=int(p): fit_mar(
                    train,
                    method=method,
                    order=order_p,
                    fit_intercept=fit_intercept,
                    ranks=resolved_ranks,
                    **fit_kwargs,
                ),
                initial_train_size=initial_train,
                horizon=cv_horizon,
            )
            scores[idx] = eval_res.mse
            full_fit = fit_mar(
                X,
                method=method,
                order=int(p),
                fit_intercept=fit_intercept,
                ranks=resolved_ranks,
                **fit_kwargs,
            )
            converged[idx] = full_fit.converged
    else:
        for idx, p in enumerate(orders):
            # Align every candidate to the same response window X[max_order:].
            sub = X[max_order - int(p) :]
            fit = fit_mar(
                sub,
                method=method,
                order=int(p),
                fit_intercept=fit_intercept,
                ranks=resolved_ranks,
                **fit_kwargs,
            )
            k = _mar_param_count(
                int(p),
                (m, n),
                method=method,
                fit_intercept=fit_intercept,
                ranks=resolved_ranks,
            )
            if method == "mle":
                deviance = 2.0 * (
                    float(fit.objective_history[-1])
                    + fit.residuals.size * np.log(fit.data_scale)
                )
            else:
                sse = float(np.sum((fit.residuals / fit.data_scale) ** 2))
                if sse <= 0:
                    raise ValueError(
                        "information criterion is undefined for a zero-residual fit"
                    )
                deviance = (
                    n_eff
                    * m
                    * n
                    * (np.log(sse / (n_eff * m * n)) + 2.0 * np.log(fit.data_scale))
                )
            if criterion == "aic":
                penalty = 2.0 * k
            elif criterion == "bic":
                penalty = np.log(n_eff) * k
            else:
                penalty = 2.0 * np.log(np.log(max(n_eff, 3))) * k
            scores[idx] = deviance + penalty
            converged[idx] = fit.converged
    best_idx = int(np.argmin(scores))
    best_order = int(orders[best_idx])
    best_result = fit_mar(
        X,
        method=method,
        order=best_order,
        fit_intercept=fit_intercept,
        ranks=resolved_ranks,
        **fit_kwargs,
    )
    return MAROrderSelectionResult(
        order=best_order,
        criterion=criterion,
        orders=orders,
        scores=scores,
        result=best_result,
        converged=converged,
    )
