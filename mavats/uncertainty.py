"""Distribution-free conformal and residual-bootstrap forecast uncertainty.

Provides split conformal and Adaptive Conformal Inference (ACI) entrywise and
Frobenius-ball prediction sets for arbitrary matrix/tensor forecasters, plus
residual and moving-block bootstrap forecast intervals for fitted MAR models.

References
----------
Gibbs, I. and Candes, E. (2021), "Adaptive Conformal Inference Under
Distribution Shift", Advances in Neural Information Processing Systems 34,
https://arxiv.org/abs/2106.00170.
Politis, D. N. and Romano, J. P. (1994), "The Stationary Bootstrap",
Journal of the American Statistical Association 89(428), 1303--1313,
https://doi.org/10.1080/01621459.1994.10476870.
Chen, R., Xiao, H. and Yang, D. (2021), "Autoregressive Models for
Matrix-Valued Time Series", https://doi.org/10.1016/j.jeconom.2020.07.015.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

from ._validation import as_series, finite_scalar, positive_int, random_generator
from .autoregression import MARResult


def _alpha(value):
    val = finite_scalar(value, "alpha", minimum=0)
    if not 0.0 < val < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    return val


def _conformal_quantile(scores, level):
    """Finite-sample conformal quantile on axis 0 with conservative bounds."""
    arr = np.asarray(scores, dtype=float)
    n = len(arr)
    if n == 0:
        raise ValueError("calibration buffer must be nonempty")
    lvl = np.asarray(level, dtype=float)
    if lvl.ndim == 0:
        a = float(lvl)
        if a <= 0.0:
            return np.full(arr.shape[1:], np.inf) if arr.ndim > 1 else np.inf
        if a >= 1.0:
            return np.zeros(arr.shape[1:]) if arr.ndim > 1 else 0.0
        q = min(1.0, float(np.ceil((n + 1) * (1.0 - a)) / n))
        res = np.quantile(arr, q, axis=0, method="higher")
        return float(res) if arr.ndim == 1 else res
    out = np.empty(arr.shape[1:], dtype=float)
    for idx in np.ndindex(arr.shape[1:]):
        a = float(lvl[idx])
        if a <= 0.0:
            out[idx] = np.inf
        elif a >= 1.0:
            out[idx] = 0.0
        else:
            q = min(1.0, float(np.ceil((n + 1) * (1.0 - a)) / n))
            out[idx] = float(np.quantile(arr[(slice(None),) + idx], q, method="higher"))
    return out


@dataclass(frozen=True)
class ConformalIntervalResult:
    """Split-conformal or ACI entrywise and Frobenius-ball forecast intervals.

    Evaluation arrays cover ``origins`` with shape
    ``(n_eval, horizon, *spatial_shape)`` (and ``(n_eval, horizon)`` for
    Frobenius radii). ``next_prediction``, ``next_lower``, ``next_upper`` and
    ``next_frobenius_radius`` give the out-of-sample forecast intervals from
    fitting on the complete input series.
    """

    origins: np.ndarray
    predictions: np.ndarray
    actuals: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    frobenius_radius: np.ndarray
    entrywise_coverage: np.ndarray
    frobenius_coverage: np.ndarray
    effective_alphas: np.ndarray
    next_prediction: np.ndarray
    next_lower: np.ndarray
    next_upper: np.ndarray
    next_frobenius_radius: np.ndarray
    alpha: float
    horizon: int
    calibration_size: int
    adaptive: bool
    step_size: float

    @property
    def mean_entrywise_coverage(self):
        return float(np.mean(self.entrywise_coverage))

    @property
    def mean_frobenius_coverage(self):
        return float(np.mean(self.frobenius_coverage))


def conformal_forecast_intervals(
    observations,
    fit_fn,
    horizon=1,
    alpha=0.1,
    calibration_size=None,
    adaptive=False,
    step_size=0.05,
    *,
    initial_train_size=None,
    window=None,
):
    """Compute split-conformal or Adaptive Conformal Inference forecast intervals.

    Constructs both entrywise prediction intervals and joint Frobenius-norm
    prediction balls for any matrix- or tensor-valued forecaster factory
    ``fit_fn(train) -> model`` exposing ``model.forecast(horizon)``.

    When ``adaptive=False`` (split conformal), nonconformity scores from the
    ``calibration_size`` calibration origins determine fixed finite-sample
    quantiles applied to subsequent evaluation origins and the final forecast.
    When ``adaptive=True`` (Gibbs and Candes 2021, ACI), the effective
    miscoverage level ``alpha_t`` updates online via
    ``alpha_{t+1} = alpha_t + step_size * (alpha - err_t)`` on a sliding
    calibration window of length ``calibration_size`` without lookahead.

    Parameters
    ----------
    observations : array_like, shape (T, *spatial_shape)
        Finite real time-first observations.
    fit_fn : callable
        Factory ``fit_fn(training_array)`` returning an object with
        ``forecast(horizon)``.
    horizon : int, default 1
        Forecast horizon (number of steps ahead).
    alpha : float, default 0.1
        Target miscoverage level in ``(0, 1)`` (nominal coverage ``1 - alpha``).
    calibration_size : int, optional
        Number of chronological calibration origins. Defaults to a balanced
        split of available post-training origins.
    adaptive : bool, default False
        If True, use Adaptive Conformal Inference (ACI) online level updates.
    step_size : float, default 0.05
        ACI step size ``gamma > 0`` (ignored when ``adaptive=False``).
    initial_train_size : int, optional
        Number of initial observations before the first calibration origin.
    window : int, optional
        Fixed rolling training window length; ``None`` uses expanding windows.

    Returns
    -------
    ConformalIntervalResult
        Evaluation intervals, empirical coverage diagnostics, effective ACI
        levels, and full-sample next-horizon forecast intervals.

    References
    ----------
    Gibbs, I. and Candes, E. (2021), "Adaptive Conformal Inference Under
    Distribution Shift", Advances in Neural Information Processing Systems 34,
    https://arxiv.org/abs/2106.00170.
    Tashman, L. J. (2000), "Out-of-Sample Tests of Forecasting Accuracy: An
    Analysis and Review", https://doi.org/10.1016/S0169-2070(00)00065-0.
    """
    X = as_series(observations, min_samples=4, ndim=None)
    if not callable(fit_fn):
        raise ValueError("fit_fn must be callable")
    horizon = positive_int(horizon, "horizon")
    alpha = _alpha(alpha)
    if not isinstance(adaptive, (bool, np.bool_)):
        raise ValueError("adaptive must be boolean")
    step_size = finite_scalar(step_size, "step_size", minimum=0)
    if adaptive and step_size == 0:
        raise ValueError("step_size must be strictly positive when adaptive=True")
    T = len(X)
    spatial_shape = X.shape[1:]
    spatial_axes = tuple(range(1, X.ndim))
    if T <= horizon + 2:
        raise ValueError(
            "observations are too short for training, calibration and evaluation"
        )
    max_origin = T - horizon
    if calibration_size is None:
        if initial_train_size is None:
            initial = max(2, max_origin // 2)
            rem = max_origin - initial + 1
            if rem < 2:
                raise ValueError(
                    "observations are too short for calibration and evaluation"
                )
            cal_size = max(1, rem // 2)
        else:
            initial = positive_int(initial_train_size, "initial_train_size", minimum=2)
            rem = max_origin - initial + 1
            if rem < 2:
                raise ValueError(
                    "initial_train_size leaves fewer than two post-training origins"
                )
            cal_size = max(1, rem // 2)
    else:
        cal_size = positive_int(calibration_size, "calibration_size")
        if initial_train_size is None:
            rem = max_origin + 1 - cal_size
            if rem < 3:
                raise ValueError(
                    "calibration_size is too large for the observation length"
                )
            initial = max(2, min(max_origin - cal_size, int(round(0.6 * rem))))
        else:
            initial = positive_int(initial_train_size, "initial_train_size", minimum=2)
            if initial + cal_size > max_origin:
                raise ValueError(
                    "initial_train_size + calibration_size leaves no evaluation origin"
                )
    if window is not None:
        window = positive_int(window, "window")
        if window > initial:
            raise ValueError("window cannot exceed initial_train_size")

    def _predict_from(origin):
        start = 0 if window is None else origin - window
        model = fit_fn(X[start:origin].copy())
        raw = np.asarray(model.forecast(horizon))
        if np.iscomplexobj(raw) or raw.dtype.kind not in "biuf":
            raise ValueError("forecast must contain real numeric values")
        pred = np.asarray(raw, dtype=float)
        if pred.shape != (horizon, *spatial_shape) or not np.isfinite(pred).all():
            raise ValueError(
                "forecast must be finite and match (horizon, *spatial_shape)"
            )
        return pred

    # Calibration pass.
    cal_entry = [deque(maxlen=cal_size) for _ in range(horizon)]
    cal_frob = [deque(maxlen=cal_size) for _ in range(horizon)]
    for origin in range(initial, initial + cal_size):
        pred = _predict_from(origin)
        actual = X[origin : origin + horizon]
        abs_err = np.abs(actual - pred)
        frob_err = np.sqrt(np.sum((actual - pred) ** 2, axis=spatial_axes))
        for h in range(horizon):
            cal_entry[h].append(abs_err[h])
            cal_frob[h].append(float(frob_err[h]))

    eval_origins = np.arange(initial + cal_size, max_origin + 1)
    n_eval = len(eval_origins)
    predictions = np.empty((n_eval, horizon, *spatial_shape))
    actuals = np.empty((n_eval, horizon, *spatial_shape))
    lower = np.empty((n_eval, horizon, *spatial_shape))
    upper = np.empty((n_eval, horizon, *spatial_shape))
    frobenius_radius = np.empty((n_eval, horizon))
    effective_alphas = np.empty((n_eval, horizon))

    if not adaptive:
        q_entry = np.stack(
            [_conformal_quantile(list(cal_entry[h]), alpha) for h in range(horizon)]
        )
        q_frob = np.array(
            [_conformal_quantile(list(cal_frob[h]), alpha) for h in range(horizon)]
        )
        for idx, origin in enumerate(eval_origins):
            pred = _predict_from(int(origin))
            predictions[idx] = pred
            actuals[idx] = X[origin : origin + horizon]
            lower[idx] = pred - q_entry
            upper[idx] = pred + q_entry
            frobenius_radius[idx] = q_frob
            effective_alphas[idx] = alpha
        next_pred = _predict_from(T)
        next_lower = next_pred - q_entry
        next_upper = next_pred + q_entry
        next_frob = q_frob.copy()
    else:
        alpha_entry = [
            np.full(spatial_shape, alpha, dtype=float) for _ in range(horizon)
        ]
        alpha_frob = [float(alpha) for _ in range(horizon)]
        # Queue pending (reveal_time, h, abs_err, frob_err, q_e, q_f) for strict causality.
        pending = []
        for idx, origin in enumerate(eval_origins):
            origin = int(origin)
            # Incorporate all past forecasts whose targets have now been realized.
            still_pending = []
            for item in pending:
                reveal_t, h, e_abs, e_frob, q_e, q_f = item
                if reveal_t < origin:
                    miss_e = (e_abs > q_e).astype(float)
                    miss_f = float(e_frob > q_f)
                    alpha_entry[h] = alpha_entry[h] + step_size * (alpha - miss_e)
                    alpha_frob[h] = alpha_frob[h] + step_size * (alpha - miss_f)
                    cal_entry[h].append(e_abs)
                    cal_frob[h].append(e_frob)
                else:
                    still_pending.append(item)
            pending = still_pending

            pred = _predict_from(origin)
            actual = X[origin : origin + horizon]
            predictions[idx] = pred
            actuals[idx] = actual
            abs_err = np.abs(actual - pred)
            frob_err = np.sqrt(np.sum((actual - pred) ** 2, axis=spatial_axes))
            for h in range(horizon):
                q_e = _conformal_quantile(list(cal_entry[h]), alpha_entry[h])
                q_f = _conformal_quantile(list(cal_frob[h]), alpha_frob[h])
                lower[idx, h] = pred[h] - q_e
                upper[idx, h] = pred[h] + q_e
                frobenius_radius[idx, h] = q_f
                effective_alphas[idx, h] = alpha_frob[h]
                pending.append(
                    (origin + h, h, abs_err[h], float(frob_err[h]), q_e, q_f)
                )
        # Flush all realized targets through T - 1 before constructing next forecast.
        for reveal_t, h, e_abs, e_frob, q_e, q_f in pending:
            if reveal_t < T:
                miss_e = (e_abs > q_e).astype(float)
                miss_f = float(e_frob > q_f)
                alpha_entry[h] = alpha_entry[h] + step_size * (alpha - miss_e)
                alpha_frob[h] = alpha_frob[h] + step_size * (alpha - miss_f)
                cal_entry[h].append(e_abs)
                cal_frob[h].append(e_frob)
        next_pred = _predict_from(T)
        next_q_entry = np.stack(
            [
                _conformal_quantile(list(cal_entry[h]), alpha_entry[h])
                for h in range(horizon)
            ]
        )
        next_frob = np.array(
            [
                _conformal_quantile(list(cal_frob[h]), alpha_frob[h])
                for h in range(horizon)
            ]
        )
        next_lower = next_pred - next_q_entry
        next_upper = next_pred + next_q_entry

    entry_covered = (actuals >= lower) & (actuals <= upper)
    eval_frob_err = np.sqrt(
        np.sum((actuals - predictions) ** 2, axis=tuple(range(2, actuals.ndim)))
    )
    frob_covered = eval_frob_err <= frobenius_radius
    return ConformalIntervalResult(
        origins=eval_origins,
        predictions=predictions,
        actuals=actuals,
        lower=lower,
        upper=upper,
        frobenius_radius=frobenius_radius,
        entrywise_coverage=np.mean(entry_covered, axis=0),
        frobenius_coverage=np.mean(frob_covered, axis=0),
        effective_alphas=effective_alphas,
        next_prediction=next_pred,
        next_lower=next_lower,
        next_upper=next_upper,
        next_frobenius_radius=next_frob,
        alpha=alpha,
        horizon=horizon,
        calibration_size=cal_size,
        adaptive=bool(adaptive),
        step_size=step_size,
    )


@dataclass(frozen=True)
class BootstrapForecastResult:
    """Residual or moving-block bootstrap forecast distribution for MAR models."""

    point_forecast: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    std: np.ndarray
    frobenius_radius: np.ndarray
    samples: np.ndarray
    alpha: float
    horizon: int
    n_boot: int
    block_length: int


def bootstrap_mar_forecast(
    result,
    observations,
    horizon=1,
    n_boot=200,
    block_length=1,
    alpha=0.1,
    random_state=None,
):
    """Generate residual or moving-block bootstrap forecast intervals for a MAR fit.

    Resamples centered in-sample residuals (independently when
    ``block_length=1`` or in contiguous moving blocks when ``block_length>1``)
    and propagates them recursively through the fitted MAR transition to form
    empirical entrywise ``(1 - alpha)`` intervals and Frobenius prediction balls.
    This captures innovation uncertainty conditional on the fitted parameters;
    parameter estimation uncertainty is not refitted inside each replicate.

    Parameters
    ----------
    result : MARResult
        Fitted matrix autoregressive model from :func:`fit_mar`.
    observations : array_like, shape (T, m, n)
        Chronological history ending at the forecast origin (at least
        ``result.order`` observations).
    horizon : int, default 1
        Number of steps ahead to forecast.
    n_boot : int, default 200
        Number of bootstrap trajectories.
    block_length : int, default 1
        Contiguous residual block length; ``1`` is i.i.d. residual bootstrap.
    alpha : float, default 0.1
        Target miscoverage level in ``(0, 1)``.
    random_state : int or numpy.random.Generator, optional
        Seed or generator; never mutates NumPy's global RNG.

    Returns
    -------
    BootstrapForecastResult
        Point forecast, quantile intervals, standard deviations, Frobenius ball
        radii and simulated trajectories.

    References
    ----------
    Politis, D. N. and Romano, J. P. (1994), "The Stationary Bootstrap",
    Journal of the American Statistical Association 89(428), 1303--1313,
    https://doi.org/10.1080/01621459.1994.10476870.
    Chen, R., Xiao, H. and Yang, D. (2021), "Autoregressive Models for
    Matrix-Valued Time Series", https://doi.org/10.1016/j.jeconom.2020.07.015.
    """
    if not isinstance(result, MARResult):
        raise ValueError("result must be a MARResult instance")
    horizon = positive_int(horizon, "horizon")
    n_boot = positive_int(n_boot, "n_boot")
    block_length = positive_int(block_length, "block_length")
    alpha = _alpha(alpha)
    X = as_series(observations, min_samples=result.order)
    if X.shape[1:] != result.intercept.shape:
        raise ValueError("observations dimensions must match fitted MAR model")
    residuals = np.asarray(result.residuals, dtype=float)
    n_res = len(residuals)
    if block_length > n_res:
        raise ValueError("block_length cannot exceed the number of fitted residuals")
    centered_resid = residuals - residuals.mean(axis=0, keepdims=True)
    rng = random_generator(random_state)
    point = result.forecast(horizon, history=X)
    order = result.order
    m, n = result.intercept.shape
    samples = np.empty((n_boot, horizon, m, n))
    init_history = X[-order:].copy()
    n_blocks = (horizon + block_length - 1) // block_length
    max_start = n_res - block_length + 1
    for b in range(n_boot):
        if block_length == 1:
            idx = rng.integers(0, n_res, size=horizon)
            innovations = centered_resid[idx]
        else:
            starts = rng.integers(0, max_start, size=n_blocks)
            block_indices = np.concatenate(
                [np.arange(s, s + block_length) for s in starts]
            )[:horizon]
            innovations = centered_resid[block_indices]
        buf = [x.copy() for x in init_history]
        for h in range(horizon):
            pred = result.intercept.copy()
            for lag, (A, B) in enumerate(zip(result.left, result.right), 1):
                pred = pred + A @ buf[-lag] @ B.T
            step_val = pred + innovations[h]
            if not np.isfinite(step_val).all():
                raise FloatingPointError(
                    "bootstrap MAR trajectory exceeded floating-point range"
                )
            samples[b, h] = step_val
            buf.append(step_val)
    lower = np.quantile(samples, alpha / 2.0, axis=0)
    upper = np.quantile(samples, 1.0 - alpha / 2.0, axis=0)
    std = np.std(samples, axis=0, ddof=1) if n_boot > 1 else np.zeros_like(point)
    deviations = np.linalg.norm(samples - point[None], axis=(2, 3))
    frobenius_radius = np.quantile(deviations, 1.0 - alpha, axis=0)
    return BootstrapForecastResult(
        point_forecast=point,
        lower=lower,
        upper=upper,
        std=std,
        frobenius_radius=frobenius_radius,
        samples=samples,
        alpha=alpha,
        horizon=horizon,
        n_boot=n_boot,
        block_length=block_length,
    )
