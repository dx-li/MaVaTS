# MaVaTS Formal Mathematical Foundations (Lean 4 + Mathlib)

Machine-checked Lean 4 proofs (`leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`) of the core
algebraic, spectral, optimization, and statistical-inference identities underlying `MaVaTS`.

## Building

```bash
cd formal
lake update
lake exe cache get
lake build
```

All theorems compile with zero `sorry`s, zero custom axioms, `autoImplicit = false`, and
`relaxedAutoImplicit = false`.

## Theorem-to-Code Map

### `MaVaTSFormal/Kronecker.lean`

| Lean Theorem | Statement | `mavats` Reference |
|---|---|---|
| `bilinear_kronecker_identity` | `vecF (A * X * Bᵀ) = (B ⊗ₖ A) *ᵥ vecF X` | `mavats/autoregression.py`, `mavats/inference.py`, `mavats/marma.py`, `mavats/cointegration.py` |
| `van_loan_rank_one_identity` | `rearrange (B ⊗ₖ A) = vecCol (vecF A) * (vecCol (vecF B))ᵀ` | `mavats/autoregression.py` (`_rearrange_phi`, `nearest_kronecker_product`, lines 52–84) |
| `van_loan_rank_one_componentwise` | `rearrange (B ⊗ₖ A) (i₂, i₁) (j₂, j₁) = A i₁ i₂ * B j₁ j₂` | `mavats/autoregression.py` (`_rearrange_phi`, lines 52–55) |
| `rearrange_frobenius_norm_sq` | `‖rearrange Φ‖_F² = ‖Φ‖_F²` (Frobenius isometry justifying rank-1 SVD) | `mavats/autoregression.py` (`nearest_kronecker_product`, lines 57–84) |
| `bilinear_gauge_symmetry` | `(c • A) * X * (c⁻¹ • B)ᵀ = A * X * Bᵀ` for `c ≠ 0` | `mavats/autoregression.py` (`_normalize`), `mavats/sparse.py` (`_balance_coefficients`) |
| `kronecker_gauge_symmetry` | `(c • Sr) ⊗ₖ (c⁻¹ • Sc) = Sr ⊗ₖ Sc` for `c ≠ 0` | `mavats/sparse.py` (`_balance_covariances`), `mavats/autoregression.py` |

### `MaVaTSFormal/AlphaPCAAndTopup.lean`

| Lean Theorem | Statement | `mavats` Reference |
|---|---|---|
| `alpha_pca_reformulation` | `(1/T) ∑ X̃_t X̃_tᵀ = (1/T) ∑ X_t X_tᵀ + α X̄ X̄ᵀ` for `α ≥ -1` | `mavats/factors.py` (`fit_alpha_pca`, lines 222–233) |
| `alpha_pca_posSemidef` | `Matrix.PosSemidef ((1/T) ∑ X_t X_tᵀ + α X̄ X̄ᵀ)` for `α ≥ -1` | `mavats/factors.py` (`fit_alpha_pca`, lines 222–233) |
| `alpha_pca_covariance_form` | `(1/T) ∑ (X_t - X̄)(X_t - X̄)ᵀ + (1 + α) X̄ X̄ᵀ = (1/T) ∑ X_t X_tᵀ + α X̄ X̄ᵀ` | `mavats/factors.py` (`fit_alpha_pca`, lines 200–202) |
| `timeGram_eq_trace` | `timeGram future s t = tr(future_s * future_tᵀ)` | `mavats/factors.py` (`_lagged_moment`, line 333), `mavats/tensor.py` |
| `topupDualMoment_eq_weighted_contraction` | Weighted-contraction form `(1/N²) ∑_s past_s (∑_t G_{s,t} past_t)ᵀ` | `mavats/factors.py` (`_lagged_moment`, lines 333–343) |
| `topup_primal_eq_dual` | `topupPrimalMoment past future = topupDualMoment past future` | `mavats/factors.py` (`_lagged_moment`, lines 324–360), `mavats/tensor.py` |
| `topup_dual_posSemidef` | `Matrix.PosSemidef (topupDualMoment past future)` | `mavats/factors.py` (`_lagged_moment`), `mavats/tensor.py` |
| `topup_dual_quadForm` | `vᵀ M_dual v = ∑ p, ((Cᵀ *ᵥ v) p)²` | `mavats/factors.py` (`_lagged_moment`), `mavats/tensor.py` |

### `MaVaTSFormal/RankAndGauge.lean`

| Lean Theorem | Statement | `mavats` Reference |
|---|---|---|
| `coeff_gauge_ge` | `2 √(Ea Eb) ≤ c² Ea + c⁻² Eb` for `Ea, Eb, c > 0` | `mavats/sparse.py` (`_balance_coefficients`, lines 144–151) |
| `coeff_gauge_eq_iff` | Equality iff `c = (Eb / Ea)^(1/4)` | `mavats/sparse.py` (`_balance_coefficients`, lines 144–151) |
| `coeff_gauge_exp_log_form` | `exp((1/4)(log Eb - log Ea)) = (Eb / Ea)^(1/4)` | `mavats/sparse.py` (`_balance_coefficients`, line 150) |
| `hasDerivAt_iwGaugeObj` | `d/dc (b c + a log c + r / c) = b + a / c - r / c²` | `mavats/sparse.py` (`_balance_covariances`, lines 154–166) |
| `iwGaugeOpt_pos`, `iwGaugeOpt_quad` | `c* = (-a + √(a² + 4 b r)) / (2 b) > 0` solves `b c² + a c - r = 0` | `mavats/sparse.py` (`_balance_covariances`, lines 154–166) |
| `iwGaugeDeriv_eq_zero_iff`, `iwGaugeDeriv_neg_of_lt`, `iwGaugeDeriv_pos_of_gt` | Unique critical point `c*` with `f'(c) < 0` on `(0, c*)` and `f'(c) > 0` on `(c*, ∞)` | `mavats/sparse.py` (`_balance_covariances`, lines 154–166) |
| `iwGaugeObj_min` | Global minimality `f(c*) ≤ f(c)` for all `c > 0` | `mavats/sparse.py` (`_balance_covariances`, lines 154–166) |
| `iwGaugeOpt_rationalized` | `2 r / (√(a² + 4 b r) + a) = c*` (cancellation-free branch for `a ≥ 0`) | `mavats/sparse.py` (`_balance_covariances`, lines 164–165) |
| `hczIC_succ_sub` | `IC(m + 1) - IC(m) = g - λ_m` | `mavats/rank_selection.py` (`_criterion`, line 61) |
| `hczIC_discrete_convex` | `IC(m + 2) - IC(m + 1) ≥ IC(m + 1) - IC(m)` for antitone `λ` | `mavats/rank_selection.py` (`_criterion`, lines 59–75) |
| `hczIC_threshold_minimizer`, `hczIC_strict_lt_left` | `m* = #{j | g < λ_j}` is the smallest global minimizer of `IC(m)` over `m ≤ d` | `mavats/rank_selection.py` (`_criterion`, lines 62, 103) |
| `unclamped_em_monotone` | Unclamped 1D EM satisfies `L(ψ, σ²) ≤ L(ψ_em, σ²_em)` for all `s, ψ, σ² > 0` | `mavats/dynamic.py` (`_em_step`, `_covariance_em`, lines 103–148) |
| `clamped_em_nonmonotone_counterexample` | Explicit rational counterexample (`s = 1, ψ₀ = 3/4, σ²₀ = 1/4, ε = 1/2`) with `L(max ε ψ_em, max ε σ²_em) < L(ψ₀, σ²₀)` | `mavats/dynamic.py` (`_em_step`, `_check_ascent`, lines 129–155) |

### `MaVaTSFormal/InferenceAndEnvelope.lean`

| Lean Theorem | Statement | `mavats` Reference |
|---|---|---|
| `bordered_info_posDef`, `bordered_info_isUnit_det` | `H = H0 + γ γᵀ` is strictly positive definite and invertible | `mavats/inference.py` (`mar_inference`, lines 323–328) |
| `bordered_info_mulVec_v`, `bordered_info_inv_mulVec_gamma` | `H *ᵥ v = γ` and `H⁻¹ *ᵥ γ = v` | `mavats/inference.py` (`mar_inference`, lines 323–328) |
| `bordered_info_mulVec_orth` | `γ · w = 0 → H *ᵥ w = H0 *ᵥ w` | `mavats/inference.py` (`mar_inference`, lines 323–328) |
| `bordered_info_sandwich_gamma_zero` | `Ξ *ᵥ v = 0 → γ · ((H⁻¹ Ξ H⁻¹) *ᵥ γ) = 0` | `mavats/inference.py` (`mar_inference`, line 328) |
| `bordered_info_mle_sandwich` | `H⁻¹ * H0 * H⁻¹ = H⁻¹ - vecMulVec v v` | `mavats/inference.py` (`mar_inference`, lines 321–328) |
| `envelopeBlockBasis_transpose_mul_self`, `envelopeBlockBasis_mul_transpose_self` | `Q = [R \| R0]` satisfies `Qᵀ * Q = 1` and `Q * Qᵀ = 1` | `mavats/envelope.py`, `mavats/_envelope_optimization.py` |
| `envelopeBlockBasis_dim_eq` | `u + k = m` from orthogonality and completeness of `[R \| R0]` | `mavats/envelope.py` |
| `envelope_det_identity`, `envelope_det_inv_identity` | `det(R0ᵀ S R0) = det(S) * det(Rᵀ S⁻¹ R)` and `det(R0ᵀ S R0) * det(S⁻¹) = det(Rᵀ S⁻¹ R)` | `mavats/_envelope_optimization.py` (`_profile_value_gradient`, lines 29–40) |
