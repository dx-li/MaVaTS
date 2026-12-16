"""Legacy alpha-PCA and loading-covariance interfaces.

References
----------
Chen and Fan (2023; online 2021), Statistical Inference for High-Dimensional
Matrix-Variate Factor Models. https://doi.org/10.1080/01621459.2021.1970569
"""

import math
from typing import Union

import numpy as np

from mavats._validation import as_series, finite_scalar, positive_int
from mavats.factors import _eigenspace, _factor_ranks, fit_alpha_pca


def estimate_alpha_PCA(
    Y: np.ndarray,
    alpha: Union[float, int],
    k: Union[int, None] = None,
    r: Union[int, None] = None,
):
    r"""
    Estimate the alpha-PCA model through the legacy tuple-returning interface,
    where $Y_t = R F_t C^T + E_t$

    Parameters
    ----------
    Y : (T, p, q) ndarray
        The observed data.
    alpha : float
        The hyperparameter $\alpha \geq -1$ that aims to balance information between first and second moments.
    k : int, optional
        Rank of the front loading matrix. If None, the rank is estimated.
    r : int, optional
        Rank of the back loading matrix. If None, the rank is estimated.

    Returns
    -------
    F : (T, k, r) ndarray
        The estimated factor matrix.
    S : (T, p, q) ndarray
        The estimated signal $S_t = R F_t C^T$.
    R : (p, k) ndarray
        The estimated front loading matrix.
    C : (q, r) ndarray
        The estimated back loading matrix.

    References
    ----------
    Chen and Fan (2023; online 2021), Statistical Inference for
    High-Dimensional Matrix-Variate Factor Models.
    https://doi.org/10.1080/01621459.2021.1970569
    This wrapper retains sqrt(d)-normalized loadings and legacy column order.
    Automatic ranks use the numerical ratio convention of ``eigenvalue_ratio``.
    """
    result = fit_alpha_pca(Y, (k, r), alpha=alpha)
    p, q = result.signal.shape[1:]
    # Keep the legacy ascending eigenvector order and sqrt(d) normalization.
    R = result.loadings[0][:, ::-1] * math.sqrt(p)
    C = result.loadings[1][:, ::-1] * math.sqrt(q)
    F = result.factors[:, ::-1, ::-1] / math.sqrt(p * q)
    return F, result.signal, R, C


def _compute_Y_tilde(Y, alpha):
    alpha_tilde = math.sqrt(alpha + 1) - 1
    Y_bar = np.mean(Y, axis=0)
    Y_tilde = Y + alpha_tilde * Y_bar
    return Y_tilde


def _compute_loading(M: np.ndarray, k: Union[int, None]) -> np.ndarray:
    M = np.asarray(M, dtype=float)
    if (
        M.ndim != 2
        or M.shape[0] != M.shape[1]
        or not M.size
        or not np.isfinite(M).all()
    ):
        raise ValueError("M must be a finite nonempty square matrix")
    k = _factor_ranks((k,), (len(M),))[0]
    return _eigenspace(M, k)[0][:, ::-1]


def estimate_cov_Ri(
    Y: np.ndarray,
    F: np.ndarray,
    R: np.ndarray,
    C: np.ndarray,
    i: int,
    alpha: Union[float, int],
    m: int,
) -> np.ndarray:
    r"""
    Estimates the covariance matrix of the $i$-th row (0 indexed) of $\hat{R}$.

    Parameters
    ----------
    Y : (T, p, q) ndarray
        The observed data.
    F : (T, k, r) ndarray
        The estimated factors.
    R : (p, k) ndarray
        The estimated front loading matrix.
    C : (q, r) ndarray
        The estimated back loading matrix.
    i : int
        The row index.
    alpha : float
        The hyperparameter $\alpha \geq -1$. Should be the same as the one used in `estimate_alpha_PCA`.
    m : int
        A tuning parameter. Theoretically, it satisfies $m \rightarrow \infty$ and $m/(qT)^{\frac{1}{4}} \rightarrow 0$.

    Returns
    -------
    Sig_Ri : (k, k) ndarray
        The estimated asymptotic covariance matrix of
        :math:`\sqrt{q T}(\hat{R}_i - H_R^\top R_i)`. Divide by ``q * T`` for
        the approximate finite-sample covariance of the ``i``-th row of
        ``hat(R)`` (and correspondingly by ``p * T`` in ``estimate_cov_Cj``).

    References
    ----------
    Chen and Fan (2023; online 2021), Statistical Inference for
    High-Dimensional Matrix-Variate Factor Models.
    https://doi.org/10.1080/01621459.2021.1970569
    Implements the Bartlett-weighted lag-covariance sandwich in the supplied
    legacy loading basis. This helper alone does not validate the paper's
    inferential assumptions or supply calibrated confidence intervals.
    """
    Y = as_series(Y)
    F = as_series(F)
    alpha = finite_scalar(alpha, "alpha", minimum=-1)
    m = positive_int(m, "m", minimum=0)
    i = positive_int(i, "i", minimum=0)
    R, C = np.asarray(R, dtype=float), np.asarray(C, dtype=float)
    T, p, q = Y.shape
    _, k, r = F.shape
    if len(F) != T or R.shape != (p, k) or C.shape != (q, r):
        raise ValueError("Y, F, R and C dimensions are incompatible")
    if not np.isfinite(R).all() or not np.isfinite(C).all():
        raise ValueError("loadings must be finite")
    if i >= p or m >= T:
        raise ValueError(
            "row index must be in range and bandwidth m must be smaller than T"
        )
    if not np.allclose(R.T @ R / p, np.eye(k)) or not np.allclose(
        C.T @ C / q, np.eye(r)
    ):
        raise ValueError("loadings must use the legacy sqrt(d) normalization")
    E = Y - R @ F @ C.T
    Y_tilde = _compute_Y_tilde(Y, alpha)
    YYT = (Y_tilde @ Y_tilde.transpose(0, 2, 1)).sum(axis=0) / (p * q * T)
    # Express the information matrix in the supplied loading basis, so column
    # permutations or orthogonal rotations give correspondingly rotated CIs.
    information = R.T @ YYT @ R / p
    F_bar = np.mean(F, axis=0)
    middle = _compute_D_Rnui(F, F_bar, C, E, alpha, 0, i, q)
    for nu in range(1, m + 1):
        D_Rnui = _compute_D_Rnui(F, F_bar, C, E, alpha, nu, i, q)
        middle += (1 - nu / (m + 1)) * (D_Rnui + D_Rnui.T)
    if np.linalg.matrix_rank(information) < k:
        raise ValueError(
            "loading covariance is unidentified: singular factor information"
        )
    covariance = np.linalg.solve(information, np.linalg.solve(information, middle).T).T
    return (covariance + covariance.T) / 2


def _compute_D_Rnui(
    F: np.ndarray,
    F_bar: np.ndarray,
    C: np.ndarray,
    E: np.ndarray,
    alpha: Union[float, int],
    nu: int,
    i: int,
    q: int,
):
    T, k, r = F.shape
    IaF = np.hstack([np.eye(k), alpha * F_bar])
    if nu > 0:
        F_nu = F[nu:]
        F_0nu = F[:-nu]
        E_nu = E[nu:]
        E_0nu = E[:-nu]
    else:
        F_nu = F
        F_0nu = F
        E_nu = E
        E_0nu = E
    # Contract e @ C in O(T q r) instead of forming the (T-nu, q, q) outer product.
    u = E_nu[:, i] @ C
    v = E_0nu[:, i] @ C
    Fu = np.einsum("tkr,tr->tk", F_nu, u)
    Fv = np.einsum("tkr,tr->tk", F_0nu, v)
    left = np.hstack([Fu, u])
    right = np.hstack([Fv, v])
    block = (left.T @ right) / (q * T)
    return IaF @ block @ IaF.T


def estimate_cov_Cj(
    Y: np.ndarray,
    F: np.ndarray,
    R: np.ndarray,
    C: np.ndarray,
    j: int,
    alpha: Union[float, int],
    m: int,
) -> np.ndarray:
    r"""
    Estimates the covariance matrix of the $j$-th row (0 indexed) of $\hat{C}$.

    Parameters
    ----------
    Y : (T, p, q) ndarray
        The observed data.
    F : (T, k, r) ndarray
        The estimated factors.
    R : (p, k) ndarray
        The estimated front loading matrix.
    C : (q, r) ndarray
        The estimated back loading matrix.
    j : int
        The row index.
    alpha : float
        The hyperparameter $\alpha \geq -1$. Should be the same as the one used in `estimate_alpha_PCA`.
    m : int
        A tuning parameter. Theoretically, it satisfies $m \rightarrow \infty$ and $m/(pT)^{\frac{1}{4}} \rightarrow 0$.

    Returns
    -------
    Sig_Cj : (r, r) ndarray
        The estimated asymptotic covariance matrix of
        :math:`\sqrt{p T}(\hat{C}_j - H_C^\top C_j)`. Divide by ``p * T`` for
        the approximate finite-sample covariance of the ``j``-th row of
        ``hat(C)``.

    References
    ----------
    Chen and Fan (2023; online 2021), Statistical Inference for
    High-Dimensional Matrix-Variate Factor Models.
    https://doi.org/10.1080/01621459.2021.1970569
    Transposed counterpart of ``estimate_cov_Ri`` with the same Bartlett
    sandwich and inferential limitations; not a confidence-interval procedure.
    """
    Y = as_series(Y)
    F = as_series(F)
    return estimate_cov_Ri(
        Y.transpose(0, 2, 1), F.transpose(0, 2, 1), C, R, j, alpha, m
    )


def _compute_D_Cnuj(
    F: np.ndarray,
    F_bar: np.ndarray,
    R: np.ndarray,
    E: np.ndarray,
    alpha: Union[float, int],
    nu: int,
    j: int,
    p: int,
):
    return _compute_D_Rnui(
        F.transpose(0, 2, 1),
        F_bar.T,
        R,
        E.transpose(0, 2, 1),
        alpha,
        nu,
        j,
        p,
    )
