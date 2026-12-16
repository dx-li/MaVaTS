"""Regression tests for P0 audit bug fixes and SoTA methodological upgrades."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import mavats
from mavats import (
    bootstrap_mar_forecast,
    conformal_forecast_intervals,
    fit_cmar,
    fit_envelope_mar,
    fit_huber_factor,
    fit_ihr_factor,
    fit_mar,
    fit_marma,
    fit_tensor_ar,
    fit_threshold_factors,
    fit_two_way_dynamic,
    select_envelope_dims,
    select_mar_order,
    simulate_marma,
    tensor_rank_stability,
)
from mavats.alphaPCA import _compute_D_Cnuj, _compute_D_Rnui, estimate_alpha_PCA
from mavats.autoregression import _negative_loglike
from mavats.huber import _initial_spaces
from mavats.ihr import _regression
from mavats.marma import MARMAParameters, _covariance_fit
from mavats.rank_selection import select_tensor_rank
from mavats.simulation import simulate_mar
from mavats.threshold import _incremental_scores, _moments, _score
from mavats.volatility import (
    MatrixGARCHParameters,
    _objective_gradient,
    _Parameterization,
)

# ---------------------------------------------------------------------------
# PART 1: P0 BUG FIXES
# ---------------------------------------------------------------------------


def test_dynamic_clamped_em_is_monotone_and_never_crashes_with_active_floor():
    """Clamped variance floors on pure noise / weak factors must never crash EM."""
    rng = np.random.default_rng(101)
    # Pure white noise with a large relative floor forces clamping on every sweep.
    Y_noise = rng.normal(size=(80, 5, 4))
    fit = fit_two_way_dynamic(Y_noise, ranks=(2, 2), variance_floor=0.25, max_iter=30)
    assert fit.variance_regularized
    assert np.isfinite(fit.objective_history).all()
    assert np.diff(fit.objective_history).min() >= -1e-9
    assert all(np.diff(h).min() >= -1e-9 for h in fit.em_objective_histories)

    # Weak factor signal with moderate floor.
    Lam = np.sqrt(5) * np.linalg.qr(rng.normal(size=(5, 1)))[0]
    L = np.sqrt(4) * np.linalg.qr(rng.normal(size=(4, 1)))[0]
    F = 0.02 * rng.normal(size=(90, 5, 1))
    G = 0.02 * rng.normal(size=(90, 4, 1))
    Y_weak = F @ L.T + Lam @ G.transpose(0, 2, 1) + rng.normal(size=(90, 5, 4))
    fit_weak = fit_two_way_dynamic(
        Y_weak, ranks=(1, 1), variance_floor=0.1, max_iter=30
    )
    assert np.isfinite(fit_weak.objective_history).all()
    assert np.diff(fit_weak.objective_history).min() >= -1e-9
    assert all(np.diff(h).min() >= -1e-9 for h in fit_weak.em_objective_histories)


def test_marma_off_diagonal_ma_recharts_without_pivot_singularity():
    """Off-diagonal / cyclic MA left matrix with (0,0)==0 must converge cleanly."""
    ma_left = np.array([[0.0, 1.0], [1.0, 0.0]]) / np.sqrt(2.0)
    ma_right = np.array([[0.55, 0.0], [0.0, 0.55]]) * np.sqrt(2.0)
    truth = MARMAParameters(
        [],
        [],
        [ma_left],
        [ma_right],
        np.zeros((2, 2)),
        np.eye(2),
        np.eye(2),
    )
    sim = simulate_marma(700, truth, random_state=202)
    true_ma = np.kron(ma_right, ma_left)

    # Even with n_starts=1 (starting from diagonal I/sqrt(2) with pivot (0,0)),
    # dynamic re-charting escapes the coordinate singularity.
    fit_single = fit_marma(
        sim.observations, 0, 1, intercept=False, n_starts=1, max_iter=200, tol=1e-7
    )
    est_single = np.kron(
        fit_single.parameters.ma_right[0], fit_single.parameters.ma_left[0]
    )
    assert np.linalg.norm(est_single - true_ma) < 0.25

    # Multistart also diversifies pivots and recovers accurately.
    fit_multi = fit_marma(
        sim.observations, 0, 1, intercept=False, n_starts=3, max_iter=200, tol=1e-7
    )
    est_multi = np.kron(
        fit_multi.parameters.ma_right[0], fit_multi.parameters.ma_left[0]
    )
    assert fit_multi.converged
    assert np.linalg.norm(est_multi - true_ma) < 0.25


def test_marma_covariance_fit_symmetric_cholesky_and_accurate():
    """_covariance_fit returns symmetric SPD factors matching true Kronecker cov."""
    rng = np.random.default_rng(203)
    R = np.array([[1.2, 0.4], [0.4, 0.8]])
    C = np.array([[1.0, -0.3, 0.2], [-0.3, 1.5, 0.1], [0.2, 0.1, 0.7]])
    errors = (
        np.linalg.cholesky(R) @ rng.normal(size=(4000, 2, 3)) @ np.linalg.cholesky(C).T
    )
    row, col = _covariance_fit(errors)
    assert_allclose(row, row.T, atol=0)
    assert_allclose(col, col.T, atol=0)
    assert np.linalg.eigvalsh(row)[0] > 0
    assert np.linalg.eigvalsh(col)[0] > 0
    est = np.kron(col, row)
    truth = np.kron(C, R)
    assert np.linalg.norm(est - truth) / np.linalg.norm(truth) < 0.08


def test_ihr_survives_1e14_gross_outlier_and_recovers_clean_signal():
    """A single 1e14 entry must not collapse pilot residual scale or hijack SVD."""
    rng = np.random.default_rng(301)
    T, p, q = 40, 6, 5
    row = np.linalg.qr(rng.normal(size=(p, 2)))[0] * np.sqrt(p)
    col = np.linalg.qr(rng.normal(size=(q, 2)))[0] * np.sqrt(q)
    core = rng.normal(size=(T, 2, 2))
    signal = row @ core @ col.T
    X = signal + 0.1 * rng.normal(size=(T, p, q))
    X[0, 0, 0] = 1e14

    fit = fit_ihr_factor(X, (2, 2), max_iter=30, inner_max_iter=200)
    assert np.isfinite(fit.signal).all()
    assert fit.threshold > 0 and fit.threshold < 100.0
    rel_err = np.linalg.norm(fit.signal[1:] - signal[1:]) / np.linalg.norm(signal[1:])
    assert rel_err < 0.12


def test_ihr_regression_1ulp_roundoff_does_not_falsely_stall():
    """Near-exact convex Huber regression must mark converged, not descent_stalled."""
    rng = np.random.default_rng(302)
    z = rng.normal(size=(60, 3))
    beta_true = np.array([1.5, -0.7, 0.3])
    y = z @ beta_true + 1e-13 * rng.normal(size=60)
    beta, info = _regression(z, y, threshold=1.0, initial=beta_true, tol=1e-9)
    assert info.converged
    assert info.stopping_reason != "descent_stalled"
    assert_allclose(beta, beta_true, atol=1e-10)


def test_huber_winsorized_init_resists_1e8_and_1e16_matrix_outliers():
    """Extreme matrix-norm outliers must not hijack _initial_spaces or crash auto threshold."""
    rng = np.random.default_rng(303)
    T, p, q = 80, 6, 5
    row = np.linalg.qr(rng.normal(size=(p, 2)))[0]
    col = np.linalg.qr(rng.normal(size=(q, 2)))[0]
    signal = row @ (3.0 * rng.normal(size=(T, 2, 2))) @ col.T
    X = signal + 0.15 * rng.normal(size=(T, p, q))
    X[0] = 1e8 * rng.normal(size=(p, q))

    scale = float(np.max(np.abs(X)))
    init_r, init_c = _initial_spaces(None, X / scale, (2, 2))
    assert np.linalg.norm(init_r @ init_r.T - row @ row.T) < 0.15
    assert np.linalg.norm(init_c @ init_c.T - col @ col.T) < 0.15

    # Even a 1e16 matrix outlier should not crash automatic median threshold.
    X[0] = 1e16 * rng.normal(size=(p, q))
    fit = fit_huber_factor(X, (2, 2), max_iter=10)
    assert np.isfinite(fit.threshold) and fit.threshold > 0
    assert np.isfinite(fit.signal).all()


def test_mar_escapes_zero_block_trap_and_handles_zero_crossing_nll():
    """MAR ALS/MLE must escape zero/e_1e_1^T traps and converge cleanly near NLL=0."""
    rng = np.random.default_rng(401)
    # Dynamics live strictly in row 1 and column 1 (row 0 / col 0 are pure noise).
    A_true = np.array([[0.0, 0.0], [0.0, 0.75]])
    B_true = np.array([[0.0, 0.0], [0.0, 0.8]])
    X = simulate_mar(400, A_true, B_true, random_state=401)
    true_kron = np.kron(B_true, A_true)

    # Start from all zeros AND from e_1 e_1^T (which previously blinded row 1 forever).
    e11 = np.array([[1.0, 0.0], [0.0, 0.0]])
    for init_pair in (
        (np.zeros((2, 2)), np.zeros((2, 2))),
        (e11, np.zeros((2, 2))),
    ):
        fit = fit_mar(X, initial=init_pair, max_iter=100, tol=1e-9)
        assert fit.converged
        assert np.linalg.norm(fit.coefficients[0] - true_kron) < 0.2

    # Zero-crossing NLL test: scale data near unit variance where scaled NLL can cross 0.
    X_mle = simulate_mar(
        300,
        np.array([[0.5, 0.1], [-0.1, 0.4]]),
        np.array([[0.4, 0.1], [0.0, 0.5]]),
        random_state=402,
    )
    fit_mle = fit_mar(X_mle, method="mle", tol=1e-9, max_iter=200)
    assert fit_mle.converged
    assert np.diff(fit_mle.objective_history).max() <= 1e-8


def test_tenar_zero_term_does_not_crash_rank_deficient():
    """TenAR with an initially zero or decaying extra term must not raise rank-deficient."""
    rng = np.random.default_rng(501)
    T = 100
    shape = (2, 2, 2)
    A0 = 0.5 * np.eye(2)
    B0 = 0.6 * np.eye(2)
    C0 = 0.5 * np.eye(2)
    X = np.zeros((T + 20, *shape))
    for t in range(1, len(X)):
        prev = X[t - 1]
        step = np.einsum("ia,jb,kc,abc->ijk", A0, B0, C0, prev)
        X[t] = step + 0.2 * rng.normal(size=shape)
    X = X[20:]

    # Explicitly supply a zero second term alongside the active first term.
    zero_term = [np.zeros((2, 2)), np.eye(2), np.zeros((2, 2))]
    init = [[[A0.copy(), B0.copy(), C0.copy()], zero_term]]
    fit = fit_tensor_ar(X, terms=(2,), initial=init, max_iter=15, n_starts=1)
    assert np.isfinite(fit.objective_history).all()
    assert np.diff(fit.objective_history).max() <= 1e-8
    assert fit.forecast(2).shape == (2, *shape)


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_cmar_and_tenar_balanced_covariance_scaling_above_1e154(scale):
    """Scales > 1e154 must not overflow scale**2 in CMAR or TenAR MLE covariances."""
    rng = np.random.default_rng(601)
    # CMAR (K=2)
    x_cmar = np.zeros((100, 2, 2))
    for t in range(1, len(x_cmar)):
        x_cmar[t] = (
            x_cmar[t - 1]
            + np.diag([-0.5, 0.0]) @ x_cmar[t - 1] @ np.diag([1.0, 0.0])
            + rng.normal(size=(2, 2))
        )
    base_cmar = fit_cmar(x_cmar, (1, 1), method="mle", intercept=False, n_starts=1)
    scaled_cmar = fit_cmar(
        x_cmar * scale, (1, 1), method="mle", intercept=False, n_starts=1
    )
    assert np.isfinite(scaled_cmar.row_covariance).all()
    assert np.isfinite(scaled_cmar.column_covariance).all()
    assert_allclose(
        scaled_cmar.row_covariance / scale, base_cmar.row_covariance, rtol=1e-9
    )
    assert_allclose(
        scaled_cmar.column_covariance / scale, base_cmar.column_covariance, rtol=1e-9
    )

    # TenAR (K=3)
    x_ten = rng.normal(size=(50, 2, 2, 2))
    init = [[[0.3 * np.eye(2), 0.3 * np.eye(2), 0.3 * np.eye(2)]]]
    base_ten = fit_tensor_ar(x_ten, method="mle", initial=init, max_iter=3, n_starts=1)
    scaled_ten = fit_tensor_ar(
        x_ten * scale, method="mle", initial=init, max_iter=3, n_starts=1
    )
    expected_mode_scale = float(np.exp(2.0 * np.log(scale) / 3.0))
    for c_s, c_b in zip(scaled_ten.covariance_factors, base_ten.covariance_factors):
        assert np.isfinite(c_s).all()
        assert_allclose(c_s / expected_mode_scale, c_b, rtol=1e-9)


def test_alphapca_fast_contraction_matches_dense_outer_product_oracle():
    """O(T q r) _compute_D_Rnui and _compute_D_Cnuj match explicit outer-product oracle."""
    rng = np.random.default_rng(701)
    T, p, q, k, r = 25, 6, 8, 2, 3
    Y = rng.normal(size=(T, p, q))
    alpha = 0.4
    F, _, R, C = estimate_alpha_PCA(Y, alpha, k, r)
    E = Y - R @ F @ C.T
    F_bar = np.mean(F, axis=0)

    for nu in (0, 2):
        F_nu = F[nu:] if nu else F
        F_0 = F[:-nu] if nu else F
        E_nu = E[nu:] if nu else E
        E_0 = E[:-nu] if nu else E

        # Oracle for D_Rnui
        e_outer = np.einsum("ti,tj->tij", E_nu[:, 1], E_0[:, 1])
        br = C.T @ e_outer @ C
        bl = br @ F_0.transpose(0, 2, 1)
        tr = F_nu @ br
        tl = F_nu @ bl
        block = np.block([[tl, tr], [bl, br]]).sum(axis=0) / (q * T)
        IaF = np.hstack([np.eye(k), alpha * F_bar])
        expected_r = IaF @ block @ IaF.T
        actual_r = _compute_D_Rnui(F, F_bar, C, E, alpha, nu, 1, q)
        assert_allclose(actual_r, expected_r, atol=1e-13)

        # Oracle for D_Cnuj
        e_outer_c = np.einsum("ti,tj->tij", E_nu[:, :, 2], E_0[:, :, 2])
        br_c = R.T @ e_outer_c @ R
        bl_c = br_c @ F_0
        tr_c = F_nu.transpose(0, 2, 1) @ br_c
        tl_c = tr_c @ F_0
        block_c = np.block([[tl_c, tr_c], [bl_c, br_c]]).sum(axis=0) / (p * T)
        IaFt = np.hstack([np.eye(r), alpha * F_bar.T])
        expected_c = IaFt @ block_c @ IaFt.T
        actual_c = _compute_D_Cnuj(F, F_bar, R, E, alpha, nu, 2, p)
        assert_allclose(actual_c, expected_c, atol=1e-13)


# ---------------------------------------------------------------------------
# PART 2: SoTA ALGORITHMIC & METHODOLOGICAL UPGRADES
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dynamics", ["full", "diagonal"])
def test_garch_reverse_mode_adjoint_matches_finite_differences(dynamics):
    """Reverse-mode Matrix GARCH(1,1) gradient must match central FD to rtol=1e-7."""
    rng = np.random.default_rng(801)
    m, n = 4, 3
    X = rng.normal(size=(45, m, n))
    A0 = np.tril(0.15 * rng.normal(size=(m, m))) + np.eye(m)
    A0[0, 0] = 1.0
    B0 = np.tril(0.15 * rng.normal(size=(n, n))) + np.eye(n)
    B0[0, 0] = 1.0
    if dynamics == "full":
        A1 = 0.1 * rng.normal(size=(m, m))
        A2 = 0.25 * np.eye(m) + 0.05 * rng.normal(size=(m, m))
        B1 = 0.1 * rng.normal(size=(n, n))
        B2 = 0.25 * np.eye(n) + 0.05 * rng.normal(size=(n, n))
    else:
        A1 = np.diag(0.1 + 0.05 * np.arange(m))
        A2 = np.diag(0.3 + 0.03 * np.arange(m))
        B1 = np.diag(0.12 + 0.04 * np.arange(n))
        B2 = np.diag(0.28 + 0.05 * np.arange(n))
    params = MatrixGARCHParameters(A0, A1, A2, B0, B1, B2, 0.4, 0.08, 0.72)
    codec = _Parameterization((m, n), dynamics)
    x0 = codec.pack(params)
    _, grad = _objective_gradient(X, params, codec)

    eps = 1e-6
    fd = np.empty_like(grad)
    for i in range(len(x0)):
        xp, xm = x0.copy(), x0.copy()
        xp[i] += eps
        xm[i] -= eps
        fp, _ = _objective_gradient(X, codec.unpack(xp), codec)
        fm, _ = _objective_gradient(X, codec.unpack(xm), codec)
        fd[i] = (fp - fm) / (2 * eps)
    assert_allclose(grad, fd, rtol=1e-7, atol=1e-8)


def test_threshold_incremental_scores_match_bruteforce_oracle():
    """Incremental pure-addition threshold search matches direct _moments/_score."""
    rng = np.random.default_rng(802)
    T, p, q = 120, 4, 3
    X = rng.normal(size=(T, p, q))
    z = rng.normal(size=T)
    # Introduce exact ties to exercise multi-observation bins.
    z[5:10] = z[4]
    z[40:44] = z[39]
    complements = (
        (
            np.linalg.qr(rng.normal(size=(p, 2)))[0],
            np.linalg.qr(rng.normal(size=(q, 1)))[0],
        ),
        (
            np.linalg.qr(rng.normal(size=(p, 1)))[0],
            np.linalg.qr(rng.normal(size=(q, 2)))[0],
        ),
    )
    grid = np.unique(z[(z > np.quantile(z, 0.15)) & (z < np.quantile(z, 0.85))])
    for max_lag in (1, 2):
        fast = _incremental_scores(X, z, grid, max_lag, complements)
        brute = np.array(
            [_score(_moments(X, (z < r, z >= r), max_lag), complements) for r in grid]
        )
        assert_allclose(fast, brute, rtol=1e-12, atol=1e-12)


def test_rank_stability_cached_eigenspectra_matches_per_cell_selector():
    """Cached noniterative IC path matches per-cell select_tensor_rank identically."""
    rng = np.random.default_rng(803)
    T, d1, d2 = 80, 6, 6
    u = np.linalg.qr(rng.normal(size=(d1, 2)))[0]
    v = np.linalg.qr(rng.normal(size=(d2, 2)))[0]
    F = np.zeros((T + 10, 2, 2))
    for t in range(1, len(F)):
        F[t] = 0.7 * F[t - 1] + rng.normal(size=(2, 2))
    X = u @ F[10:] @ v.T + 0.2 * rng.normal(size=(T, d1, d2))
    c_grid = np.geomspace(1e-3, 1e1, 12)
    subsets = (((0, 1, 2, 3), (0, 1, 2, 3)), (tuple(range(d1)), tuple(range(d2))))
    prefixes = (50, T)

    fast = tensor_rank_stability(
        X,
        c_grid,
        spatial_subsets=subsets,
        time_prefixes=prefixes,
        max_ranks=(2, 2),
        iterative=False,
    )
    for j, (idx_pair, stop) in enumerate(zip(subsets, prefixes)):
        sample = np.take(np.take(X[:stop], idx_pair[0], axis=1), idx_pair[1], axis=2)
        for ci, c in enumerate(c_grid):
            oracle = select_tensor_rank(
                sample,
                method="tipup",
                criterion="ic",
                penalty=2,
                max_ranks=(2, 2),
                lags=1,
                iterative=False,
                penalty_multiplier=float(c),
            )
            cell = fast.cells[ci][j].result
            assert cell.ranks == oracle.ranks
            assert_allclose(cell.signal, oracle.signal, rtol=1e-13, atol=1e-13)
            for s_c, s_o in zip(cell.diagnostics, oracle.diagnostics):
                assert_allclose(s_c.log_scores, s_o.log_scores, rtol=1e-13, atol=1e-13)


def test_reduced_rank_mar_mle_monotone_and_improves_likelihood_over_als():
    """Reduced-rank MAR MLE enforces rank bounds, descends monotonically, beats ALS NLL."""
    rng = np.random.default_rng(804)
    u = np.array([[0.8], [-0.5], [0.3]])
    v = np.array([[0.7], [0.4], [-0.2]])
    A = u @ v.T  # rank 1
    B = np.array([[0.6, 0.2, 0.0], [0.1, 0.5, 0.0], [0.0, 0.0, 0.0]])  # rank 2
    R = np.array([[1.0, 0.65, 0.3], [0.65, 1.5, 0.5], [0.3, 0.5, 0.9]])
    C = np.array([[1.2, -0.5, 0.2], [-0.5, 1.0, -0.3], [0.2, -0.3, 0.8]])
    X = simulate_mar(400, A, B, row_cov=R, column_cov=C, random_state=804)

    mle = fit_mar(X, method="mle", ranks=(1, 2), tol=1e-8, max_iter=200)
    als = fit_mar(X, method="als", ranks=(1, 2), tol=1e-8, max_iter=200)
    assert mle.converged
    assert mle.ranks == (1, 2)
    assert np.linalg.matrix_rank(mle.A) <= 1
    assert np.linalg.matrix_rank(mle.B) <= 2
    assert np.diff(mle.objective_history).max() <= 1e-8
    # MLE achieves strictly better (lower) Gaussian NLL than ALS residuals under MLE cov.
    als_nll = _negative_loglike(
        als.residuals / mle.data_scale,
        mle.row_covariance / mle.data_scale,
        mle.column_covariance / mle.data_scale,
    )
    assert mle.objective_history[-1] <= als_nll + 1e-6
    assert np.linalg.norm(mle.coefficients[0] - np.kron(B, A)) < 0.2

    # Multi-lag reduced-rank MLE also works cleanly.
    mle2 = fit_mar(X, method="mle", order=2, ranks=(1, 2), max_iter=50)
    assert all(np.linalg.matrix_rank(a) <= 1 for a in mle2.left)
    assert all(np.linalg.matrix_rank(b) <= 2 for b in mle2.right)
    assert np.diff(mle2.objective_history).max() <= 1e-7


def test_conformal_split_and_aci_coverage_and_causality():
    """Split conformal and ACI intervals achieve sensible coverage without lookahead."""
    A = np.array([[0.5, 0.1], [-0.1, 0.4]])
    B = np.array([[0.5, 0.0], [0.1, 0.45]])
    X = simulate_mar(160, A, B, random_state=901)

    split = conformal_forecast_intervals(
        X,
        lambda train: fit_mar(train, method="als", max_iter=50),
        horizon=2,
        alpha=0.1,
        calibration_size=30,
        adaptive=False,
    )
    assert split.predictions.shape == (len(split.origins), 2, 2, 2)
    assert split.lower.shape == split.predictions.shape
    assert split.upper.shape == split.predictions.shape
    assert np.all(split.lower <= split.predictions)
    assert np.all(split.predictions <= split.upper)
    assert split.next_prediction.shape == (2, 2, 2)
    assert split.next_frobenius_radius.shape == (2,)
    assert np.all(split.next_frobenius_radius > 0)
    assert 0.7 <= split.mean_entrywise_coverage <= 1.0
    assert 0.7 <= split.mean_frobenius_coverage <= 1.0

    # Adaptive Conformal Inference (ACI) under a sudden variance shift.
    X_shift = X.copy()
    X_shift[120:] *= 3.0
    aci = conformal_forecast_intervals(
        X_shift,
        lambda train: fit_mar(train, method="als", max_iter=50),
        horizon=1,
        alpha=0.1,
        calibration_size=25,
        adaptive=True,
        step_size=0.05,
    )
    assert aci.adaptive is True
    assert not np.allclose(aci.effective_alphas, 0.1)
    assert np.isfinite(aci.next_prediction).all()

    # Strict causality: mutating future observations cannot alter earlier intervals.
    X_mut = X.copy()
    X_mut[-1] += 1e4
    aci_base = conformal_forecast_intervals(
        X,
        lambda train: fit_mar(train, method="als", max_iter=30),
        horizon=1,
        alpha=0.1,
        calibration_size=20,
        adaptive=True,
    )
    aci_mut = conformal_forecast_intervals(
        X_mut,
        lambda train: fit_mar(train, method="als", max_iter=30),
        horizon=1,
        alpha=0.1,
        calibration_size=20,
        adaptive=True,
    )
    assert_allclose(aci_base.lower[:-1], aci_mut.lower[:-1], atol=1e-12)
    assert_allclose(aci_base.upper[:-1], aci_mut.upper[:-1], atol=1e-12)


def test_bootstrap_mar_forecast_iid_and_moving_block():
    """Residual and moving-block bootstrap produce valid reproducible intervals."""
    A = np.array([[0.55, 0.1], [-0.05, 0.45]])
    B = np.array([[0.5, 0.1], [0.0, 0.4]])
    X = simulate_mar(150, A, B, random_state=902)
    fit = fit_mar(X, fit_intercept=True)

    b1 = bootstrap_mar_forecast(
        fit, X, horizon=3, n_boot=150, block_length=1, alpha=0.1, random_state=77
    )
    b2 = bootstrap_mar_forecast(
        fit, X, horizon=3, n_boot=150, block_length=1, alpha=0.1, random_state=77
    )
    assert_allclose(b1.samples, b2.samples, atol=0)
    assert b1.point_forecast.shape == (3, 2, 2)
    assert b1.lower.shape == (3, 2, 2)
    assert b1.upper.shape == (3, 2, 2)
    assert np.all(b1.lower < b1.upper)
    assert np.all(b1.std > 0)
    assert np.all(b1.frobenius_radius > 0)
    # Multi-step forecast uncertainty grows with horizon for a persistent MAR(1).
    assert b1.frobenius_radius[-1] >= b1.frobenius_radius[0] * 0.9

    b_block = bootstrap_mar_forecast(
        fit, X, horizon=4, n_boot=120, block_length=3, alpha=0.1, random_state=88
    )
    assert b_block.block_length == 3
    assert b_block.samples.shape == (120, 4, 2, 2)
    assert np.all(b_block.lower < b_block.upper)


def test_select_mar_order_recovers_true_mar2_and_supports_all_criteria():
    """select_mar_order recovers true lag order 2 and works with bic/aic/hqic/cv."""
    rng = np.random.default_rng(903)
    T, m, n = 450, 2, 2
    A1 = np.array([[0.45, 0.1], [0.0, 0.4]])
    B1 = np.array([[0.45, 0.0], [0.1, 0.4]])
    A2 = np.array([[-0.5, 0.0], [0.1, -0.45]])
    B2 = np.array([[0.5, -0.1], [0.0, 0.5]])
    X = np.zeros((T + 50, m, n))
    for t in range(2, len(X)):
        X[t] = (
            A1 @ X[t - 1] @ B1.T + A2 @ X[t - 2] @ B2.T + 0.4 * rng.normal(size=(m, n))
        )
    X = X[50:]

    bic = select_mar_order(X, max_order=3, criterion="bic", method="als")
    assert bic.order == 2
    assert bic.result.order == 2
    assert bic.scores.shape == (3,)
    assert bic.converged.all()

    for crit in ("aic", "hqic"):
        sel = select_mar_order(X, max_order=3, criterion=crit, method="mle")
        assert sel.order == 2
        assert sel.result.method == "mle"

    cv = select_mar_order(X, max_order=3, criterion="cv", method="als", cv_origins=4)
    assert cv.order in (2, 3)
    assert cv.scores.shape == (3,)


def test_select_envelope_dims_recovers_low_dimensional_envelope():
    """select_envelope_dims recovers (1, 1) response envelope in (3, 3) EMAR(1)."""
    rng = np.random.default_rng(904)
    T, m, n = 350, 3, 3
    R = np.linalg.qr(rng.normal(size=(m, m)))[0]
    C = np.linalg.qr(rng.normal(size=(n, n)))[0]
    r_mat, r_imm = R[:, :1], R[:, 1:]
    c_mat, c_imm = C[:, :1], C[:, 1:]
    A = r_mat @ np.array([[0.75, -0.25, 0.15]])
    B = c_mat @ np.array([[0.7, 0.2, -0.1]])
    Sigma_r = 0.25 * (r_mat @ r_mat.T) + 2.5 * (r_imm @ r_imm.T)
    Sigma_c = 0.25 * (c_mat @ c_mat.T) + 2.5 * (c_imm @ c_imm.T)
    X = simulate_mar(T, A, B, row_cov=Sigma_r, column_cov=Sigma_c, random_state=904)

    sel = select_envelope_dims(
        X,
        max_dims=(2, 2),
        criterion="bic",
        fit_intercept=False,
        max_iter=40,
        inner_starts=2,
        random_state=0,
    )
    assert sel.scores.shape == (2, 2)
    assert sel.envelope_dims == (1, 1)
    assert sel.result.envelope_dims == (1, 1)

    for crit in ("aic", "hqic"):
        alt = select_envelope_dims(
            X,
            max_dims=(2, 2),
            criterion=crit,
            fit_intercept=False,
            max_iter=20,
            inner_starts=1,
            random_state=0,
        )
        assert alt.scores.shape == (2, 2)
        assert np.isfinite(alt.scores).any()


def test_top_level_exports_include_new_sota_apis():
    """Verify new UQ and model-selection APIs are exported at top-level mavats."""
    for name in (
        "ConformalIntervalResult",
        "conformal_forecast_intervals",
        "BootstrapForecastResult",
        "bootstrap_mar_forecast",
        "MAROrderSelectionResult",
        "select_mar_order",
        "EnvelopeSelectionResult",
        "select_envelope_dims",
    ):
        assert hasattr(mavats, name)
        assert name in mavats.__all__
