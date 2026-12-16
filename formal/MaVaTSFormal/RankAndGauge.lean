import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Tactic

/-!
# Reciprocal Gauge Optimization, Han–Chen–Zhang IC Convexity, and Clamped-EM Non-Monotonicity

Formalizes three foundational optimization and estimation properties in `MaVaTS`:

1. **Prior-Preserving Reciprocal Gauge Optimization (`mavats/sparse.py:144-166`)**:
   * Coefficient balance: `c² Ea + c⁻² Eb ≥ 2 √(Ea Eb)` with unique minimizer `c = (Eb / Ea)^(1/4)`.
   * Inverse-Wishart covariance balance: `f(c) = b c + a log c + r / c` (`b, r > 0`) has
     unique positive critical point and strict global minimizer
     `c* = (-a + √(a² + 4 b r)) / (2 b) > 0`, with `f'(c) < 0` on `(0, c*)` and `f'(c) > 0`
     on `(c*, ∞)`, and matches the overflow-safe formula `2 r / (√(a² + 4 b r) + a)`.

2. **Discrete Convexity & Exact Minimizer of Han–Chen–Zhang IC (`mavats/rank_selection.py:54-90`)**:
   For antitone nonnegative eigenvalues `λ : Fin d → ℝ` and penalty `g > 0`,
   `IC(m) = (∑_{j ≥ m} λ_j) + m g` is discretely convex and uniquely minimized at the
   smallest rank `m* = #{j | g < λ_j}`.

3. **Clamped-EM Non-Monotonicity Counterexample (`mavats/dynamic.py:129-155`)**:
   In the 1D latent Gaussian factor model `y = f + e` (`f ~ N(0, ψ)`, `e ~ N(0, σ²)`),
   unclamped EM is always monotonically non-decreasing in the quasi-log-likelihood `L`,
   whereas simultaneously clamping `(ψ_em, σ²_em)` at a floor `ε` strictly decreases `L`
   on explicit rational parameters (`s = 1`, `ψ₀ = 3/4`, `σ²₀ = 1/4`, `ε = 1/2`).
-/

namespace MaVaTSFormal

section ReciprocalGauge

/-- **Coefficient Gauge Lower Bound (`sparse.py:144-151`)**:
For `Ea > 0`, `Eb > 0`, `c > 0`, `c² Ea + c⁻² Eb ≥ 2 √(Ea Eb)`. -/
theorem coeff_gauge_ge {Ea Eb c : ℝ} (hEa : 0 < Ea) (hEb : 0 < Eb) (hc : 0 < c) :
    2 * Real.sqrt (Ea * Eb) ≤ c ^ 2 * Ea + c⁻¹ ^ 2 * Eb := by
  have hsq : 0 ≤ (c * Real.sqrt Ea - c⁻¹ * Real.sqrt Eb) ^ 2 := sq_nonneg _
  have h1 : (c * Real.sqrt Ea - c⁻¹ * Real.sqrt Eb) ^ 2 =
      c ^ 2 * Ea + c⁻¹ ^ 2 * Eb - 2 * Real.sqrt (Ea * Eb) := by
    have hEa_sq : Real.sqrt Ea ^ 2 = Ea := Real.sq_sqrt hEa.le
    have hEb_sq : Real.sqrt Eb ^ 2 = Eb := Real.sq_sqrt hEb.le
    have hmul : Real.sqrt Ea * Real.sqrt Eb = Real.sqrt (Ea * Eb) :=
      (Real.sqrt_mul hEa.le Eb).symm
    have hcinv : c * c⁻¹ = 1 := mul_inv_cancel₀ hc.ne'
    calc
      (c * Real.sqrt Ea - c⁻¹ * Real.sqrt Eb) ^ 2
        = c ^ 2 * (Real.sqrt Ea ^ 2) + c⁻¹ ^ 2 * (Real.sqrt Eb ^ 2) -
          2 * (c * c⁻¹) * (Real.sqrt Ea * Real.sqrt Eb) := by ring
      _ = c ^ 2 * Ea + c⁻¹ ^ 2 * Eb - 2 * Real.sqrt (Ea * Eb) := by
        rw [hEa_sq, hEb_sq, hcinv, hmul, mul_one]
  linarith

/-- **Unique Minimizer of Coefficient Reciprocal Gauge**:
For `Ea > 0`, `Eb > 0`, `c > 0`, equality `c² Ea + c⁻² Eb = 2 √(Ea Eb)` holds
if and only if `c = (Eb / Ea)^(1/4)`. -/
theorem coeff_gauge_eq_iff {Ea Eb c : ℝ} (hEa : 0 < Ea) (hEb : 0 < Eb) (hc : 0 < c) :
    c ^ 2 * Ea + c⁻¹ ^ 2 * Eb = 2 * Real.sqrt (Ea * Eb) ↔
    c = (Eb / Ea) ^ ((1 : ℝ) / 4) := by
  have hratio : 0 < Eb / Ea := div_pos hEb hEa
  have hdiff : c ^ 2 * Ea + c⁻¹ ^ 2 * Eb - 2 * Real.sqrt (Ea * Eb) =
      (c * Real.sqrt Ea - c⁻¹ * Real.sqrt Eb) ^ 2 := by
    have hEa_sq : Real.sqrt Ea ^ 2 = Ea := Real.sq_sqrt hEa.le
    have hEb_sq : Real.sqrt Eb ^ 2 = Eb := Real.sq_sqrt hEb.le
    have hmul : Real.sqrt Ea * Real.sqrt Eb = Real.sqrt (Ea * Eb) :=
      (Real.sqrt_mul hEa.le Eb).symm
    have hcinv : c * c⁻¹ = 1 := mul_inv_cancel₀ hc.ne'
    calc
      c ^ 2 * Ea + c⁻¹ ^ 2 * Eb - 2 * Real.sqrt (Ea * Eb)
        = c ^ 2 * (Real.sqrt Ea ^ 2) + c⁻¹ ^ 2 * (Real.sqrt Eb ^ 2) -
          2 * (c * c⁻¹) * (Real.sqrt Ea * Real.sqrt Eb) := by
          rw [hEa_sq, hEb_sq, hcinv, hmul, mul_one]
      _ = (c * Real.sqrt Ea - c⁻¹ * Real.sqrt Eb) ^ 2 := by ring
  have hpow4 : ((Eb / Ea) ^ ((1 : ℝ) / 4)) ^ 4 = Eb / Ea := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hratio.le]
    norm_num
  constructor
  · intro heq
    have hsq0 : (c * Real.sqrt Ea - c⁻¹ * Real.sqrt Eb) ^ 2 = 0 := by linarith
    have hlin : c * Real.sqrt Ea = c⁻¹ * Real.sqrt Eb := sub_eq_zero.mp (sq_eq_zero_iff.mp hsq0)
    have hc2 : c ^ 2 * Real.sqrt Ea = Real.sqrt Eb := by
      have hmulc : c * (c * Real.sqrt Ea) = c * (c⁻¹ * Real.sqrt Eb) := congrArg (c * ·) hlin
      have hcinv : c * c⁻¹ = 1 := mul_inv_cancel₀ hc.ne'
      calc
        c ^ 2 * Real.sqrt Ea = c * (c * Real.sqrt Ea) := by ring
        _ = c * (c⁻¹ * Real.sqrt Eb) := hmulc
        _ = (c * c⁻¹) * Real.sqrt Eb := by ring
        _ = Real.sqrt Eb := by rw [hcinv, one_mul]
    have hc4 : c ^ 4 = Eb / Ea := by
      have hsq2 : (c ^ 2 * Real.sqrt Ea) ^ 2 = (Real.sqrt Eb) ^ 2 := congrArg (· ^ 2) hc2
      rw [mul_pow, Real.sq_sqrt hEa.le, Real.sq_sqrt hEb.le] at hsq2
      have hsq3 : c ^ 4 * Ea = Eb := by linarith
      exact (eq_div_iff hEa.ne').mpr hsq3
    have hpos_rhs : 0 < (Eb / Ea) ^ ((1 : ℝ) / 4) := Real.rpow_pos_of_pos hratio _
    have h4eq : c ^ 4 = ((Eb / Ea) ^ ((1 : ℝ) / 4)) ^ 4 := by rw [hc4, hpow4]
    have h2eq : c ^ 2 = ((Eb / Ea) ^ ((1 : ℝ) / 4)) ^ 2 := by
      nlinarith [sq_nonneg c, sq_nonneg ((Eb / Ea) ^ ((1 : ℝ) / 4))]
    nlinarith
  · intro hc_eq
    subst hc_eq
    have hc2_sq : (((Eb / Ea) ^ ((1 : ℝ) / 4)) ^ 2) ^ 2 = Eb / Ea := by
      calc
        (((Eb / Ea) ^ ((1 : ℝ) / 4)) ^ 2) ^ 2 = ((Eb / Ea) ^ ((1 : ℝ) / 4)) ^ 4 := by ring
        _ = Eb / Ea := hpow4
    have hc2_eq : ((Eb / Ea) ^ ((1 : ℝ) / 4)) ^ 2 = Real.sqrt (Eb / Ea) := by
      rw [← Real.sqrt_sq (sq_nonneg ((Eb / Ea) ^ ((1 : ℝ) / 4))), hc2_sq]
    have hcinv2_eq : (((Eb / Ea) ^ ((1 : ℝ) / 4))⁻¹) ^ 2 = Real.sqrt (Ea / Eb) := by
      rw [inv_pow, hc2_eq, ← Real.sqrt_inv, inv_div]
    rw [hc2_eq, hcinv2_eq]
    have h1 : Real.sqrt (Eb / Ea) * Ea = Real.sqrt (Ea * Eb) := by
      calc
        Real.sqrt (Eb / Ea) * Ea = Real.sqrt (Eb / Ea) * Real.sqrt (Ea ^ 2) := by
          rw [Real.sqrt_sq hEa.le]
        _ = Real.sqrt (Eb / Ea * Ea ^ 2) := (Real.sqrt_mul hratio.le _).symm
        _ = Real.sqrt (Ea * Eb) := by
          congr 1
          field_simp [hEa.ne']
    have h2 : Real.sqrt (Ea / Eb) * Eb = Real.sqrt (Ea * Eb) := by
      calc
        Real.sqrt (Ea / Eb) * Eb = Real.sqrt (Ea / Eb) * Real.sqrt (Eb ^ 2) := by
          rw [Real.sqrt_sq hEb.le]
        _ = Real.sqrt (Ea / Eb * Eb ^ 2) := (Real.sqrt_mul (div_pos hEa hEb).le _).symm
        _ = Real.sqrt (Ea * Eb) := by
          congr 1
          field_simp [hEb.ne']
    linarith

/-- Equivalence with the log-space implementation `exp(0.25 * (log Eb - log Ea))`
in `mavats/sparse.py:150`. -/
theorem coeff_gauge_exp_log_form {Ea Eb : ℝ} (hEa : 0 < Ea) (hEb : 0 < Eb) :
    Real.exp (((1 : ℝ) / 4) * (Real.log Eb - Real.log Ea)) = (Eb / Ea) ^ ((1 : ℝ) / 4) := by
  rw [← Real.log_div hEb.ne' hEa.ne', mul_comm, Real.rpow_def_of_pos (div_pos hEb hEa)]

/-- Inverse-Wishart reciprocal gauge objective `f(c) = b c + a log c + r / c`
(up to sign, the negative log-IW prior along `(c Σ_r, Σ_c / c)` in `sparse.py:154-166`). -/
noncomputable def iwGaugeObj (a b r c : ℝ) : ℝ :=
  b * c + a * Real.log c + r / c

/-- Derivative `f'(c) = b + a / c - r / c²` of `iwGaugeObj`. -/
noncomputable def iwGaugeDeriv (a b r c : ℝ) : ℝ :=
  b + a / c - r / c ^ 2

/-- Closed-form unique positive critical point `c* = (-a + √(a² + 4 b r)) / (2 b)`. -/
noncomputable def iwGaugeOpt (a b r : ℝ) : ℝ :=
  (-a + Real.sqrt (a ^ 2 + 4 * b * r)) / (2 * b)

/-- `iwGaugeDeriv` is the derivative of `iwGaugeObj` for every `c > 0`. -/
theorem hasDerivAt_iwGaugeObj {a b r c : ℝ} (hc : 0 < c) :
    HasDerivAt (iwGaugeObj a b r) (iwGaugeDeriv a b r c) c := by
  have hcne : c ≠ 0 := hc.ne'
  have h1 : HasDerivAt (fun x => b * x) b c := by
    simpa using (hasDerivAt_id c).const_mul b
  have h2 : HasDerivAt (fun x => a * Real.log x) (a / c) c := by
    simpa [div_eq_mul_inv] using (Real.hasDerivAt_log hcne).const_mul a
  have h3 : HasDerivAt (fun x => r / x) (-r / c ^ 2) c := by
    simpa [div_eq_mul_inv, neg_div] using (hasDerivAt_inv hcne).const_mul r
  have h : HasDerivAt (fun x => b * x + a * Real.log x + r / x) (b + a / c + -r / c ^ 2) c :=
    (h1.add h2).add h3
  have hderiv : b + a / c + -r / c ^ 2 = iwGaugeDeriv a b r c := by
    unfold iwGaugeDeriv
    ring
  rw [hderiv] at h
  exact h

/-- `iwGaugeOpt a b r` is strictly positive whenever `b > 0` and `r > 0`. -/
theorem iwGaugeOpt_pos {a b r : ℝ} (hb : 0 < b) (hr : 0 < r) :
    0 < iwGaugeOpt a b r := by
  unfold iwGaugeOpt
  have hdisc : a ^ 2 < a ^ 2 + 4 * b * r := by nlinarith
  have habs : |a| < Real.sqrt (a ^ 2 + 4 * b * r) := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_lt_sqrt (sq_nonneg a) hdisc
  have hnum : 0 < -a + Real.sqrt (a ^ 2 + 4 * b * r) := by
    linarith [le_abs_self a, neg_le_abs a]
  exact div_pos hnum (by positivity)

/-- `iwGaugeOpt` solves the quadratic first-order condition `b c² + a c - r = 0`. -/
theorem iwGaugeOpt_quad {a b r : ℝ} (hb : 0 < b) (hr : 0 < r) :
    b * (iwGaugeOpt a b r) ^ 2 + a * iwGaugeOpt a b r - r = 0 := by
  unfold iwGaugeOpt
  set s := Real.sqrt (a ^ 2 + 4 * b * r)
  have hdisc_nonneg : 0 ≤ a ^ 2 + 4 * b * r := by nlinarith [sq_nonneg a]
  have hsq : s ^ 2 = a ^ 2 + 4 * b * r := Real.sq_sqrt hdisc_nonneg
  have hbne : b ≠ 0 := hb.ne'
  field_simp [hbne]
  nlinarith [hsq]

/-- Factorization `b c² + a c - r = b (c - c*)(c - c₋)` with `c₋ < 0 < c*`,
determining the exact sign of `iwGaugeDeriv` on `(0, ∞)`. -/
theorem iwGaugeDeriv_eq_factorized {a b r c : ℝ} (hb : 0 < b) (hr : 0 < r) (hc : 0 < c) :
    iwGaugeDeriv a b r c =
      b * (c - iwGaugeOpt a b r) * (c + (a + Real.sqrt (a ^ 2 + 4 * b * r)) / (2 * b)) / c ^ 2 := by
  unfold iwGaugeDeriv iwGaugeOpt
  set s := Real.sqrt (a ^ 2 + 4 * b * r)
  have hdisc_nonneg : 0 ≤ a ^ 2 + 4 * b * r := by nlinarith [sq_nonneg a]
  have hsq : s ^ 2 = a ^ 2 + 4 * b * r := Real.sq_sqrt hdisc_nonneg
  have hbne : b ≠ 0 := hb.ne'
  have hcne : c ≠ 0 := hc.ne'
  field_simp [hbne, hcne]
  nlinarith [hsq]

/-- `iwGaugeOpt` is the unique positive root of `iwGaugeDeriv a b r c = 0`. -/
theorem iwGaugeDeriv_eq_zero_iff {a b r c : ℝ} (hb : 0 < b) (hr : 0 < r) (hc : 0 < c) :
    iwGaugeDeriv a b r c = 0 ↔ c = iwGaugeOpt a b r := by
  rw [iwGaugeDeriv_eq_factorized hb hr hc]
  have hdisc : a ^ 2 < a ^ 2 + 4 * b * r := by nlinarith
  have habs : |a| < Real.sqrt (a ^ 2 + 4 * b * r) := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_lt_sqrt (sq_nonneg a) hdisc
  have hother : 0 < c + (a + Real.sqrt (a ^ 2 + 4 * b * r)) / (2 * b) := by
    have hnum : 0 < a + Real.sqrt (a ^ 2 + 4 * b * r) := by
      linarith [neg_le_abs a]
    have hdiv : 0 < (a + Real.sqrt (a ^ 2 + 4 * b * r)) / (2 * b) :=
      div_pos hnum (by positivity)
    linarith
  have hc2 : (0 : ℝ) < c ^ 2 := sq_pos_of_pos hc
  constructor
  · intro h0
    have hnum0 : b * (c - iwGaugeOpt a b r) *
        (c + (a + Real.sqrt (a ^ 2 + 4 * b * r)) / (2 * b)) = 0 :=
      (div_eq_zero_iff.mp h0).resolve_right hc2.ne'
    rcases mul_eq_zero.mp hnum0 with h1 | h2
    · rcases mul_eq_zero.mp h1 with hb0 | hsub0
      · exact absurd hb0 hb.ne'
      · linarith
    · exact absurd h2 hother.ne'
  · intro hceq
    rw [hceq, sub_self, mul_zero, zero_mul, zero_div]

/-- `iwGaugeDeriv a b r c < 0` for `0 < c < iwGaugeOpt a b r`. -/
theorem iwGaugeDeriv_neg_of_lt {a b r c : ℝ} (hb : 0 < b) (hr : 0 < r)
    (hc : 0 < c) (hlt : c < iwGaugeOpt a b r) :
    iwGaugeDeriv a b r c < 0 := by
  rw [iwGaugeDeriv_eq_factorized hb hr hc]
  have hdisc : a ^ 2 < a ^ 2 + 4 * b * r := by nlinarith
  have habs : |a| < Real.sqrt (a ^ 2 + 4 * b * r) := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_lt_sqrt (sq_nonneg a) hdisc
  have hother : 0 < c + (a + Real.sqrt (a ^ 2 + 4 * b * r)) / (2 * b) := by
    have hnum : 0 < a + Real.sqrt (a ^ 2 + 4 * b * r) := by linarith [neg_le_abs a]
    linarith [div_pos hnum (by positivity : (0 : ℝ) < 2 * b)]
  have hsub : c - iwGaugeOpt a b r < 0 := sub_neg.mpr hlt
  have hnum : b * (c - iwGaugeOpt a b r) *
      (c + (a + Real.sqrt (a ^ 2 + 4 * b * r)) / (2 * b)) < 0 :=
    mul_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hb hsub) hother
  exact div_neg_of_neg_of_pos hnum (sq_pos_of_pos hc)

/-- `iwGaugeDeriv a b r c > 0` for `c > iwGaugeOpt a b r`. -/
theorem iwGaugeDeriv_pos_of_gt {a b r c : ℝ} (hb : 0 < b) (hr : 0 < r)
    (hgt : iwGaugeOpt a b r < c) :
    0 < iwGaugeDeriv a b r c := by
  have hc : 0 < c := lt_trans (iwGaugeOpt_pos hb hr) hgt
  rw [iwGaugeDeriv_eq_factorized hb hr hc]
  have hdisc : a ^ 2 < a ^ 2 + 4 * b * r := by nlinarith
  have habs : |a| < Real.sqrt (a ^ 2 + 4 * b * r) := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_lt_sqrt (sq_nonneg a) hdisc
  have hother : 0 < c + (a + Real.sqrt (a ^ 2 + 4 * b * r)) / (2 * b) := by
    have hnum : 0 < a + Real.sqrt (a ^ 2 + 4 * b * r) := by linarith [neg_le_abs a]
    linarith [div_pos hnum (by positivity : (0 : ℝ) < 2 * b)]
  have hsub : 0 < c - iwGaugeOpt a b r := sub_pos.mpr hgt
  have hnum : 0 < b * (c - iwGaugeOpt a b r) *
      (c + (a + Real.sqrt (a ^ 2 + 4 * b * r)) / (2 * b)) :=
    mul_pos (mul_pos hb hsub) hother
  exact div_pos hnum (sq_pos_of_pos hc)

/-- **Global Optimality of `iwGaugeOpt`**:
For all `c > 0`, `iwGaugeObj a b r (iwGaugeOpt a b r) ≤ iwGaugeObj a b r c`. -/
theorem iwGaugeObj_min {a b r c : ℝ} (hb : 0 < b) (hr : 0 < r) (hc : 0 < c) :
    iwGaugeObj a b r (iwGaugeOpt a b r) ≤ iwGaugeObj a b r c := by
  set cstar := iwGaugeOpt a b r
  have hcstar : 0 < cstar := iwGaugeOpt_pos hb hr
  rcases lt_trichotomy c cstar with hlt | rfl | hgt
  · have hcont : ContinuousOn (iwGaugeObj a b r) (Set.Icc c cstar) := fun x hx =>
      (hasDerivAt_iwGaugeObj (lt_of_lt_of_le hc hx.1)).continuousAt.continuousWithinAt
    have hderiv : ∀ x ∈ Set.Ioo c cstar,
        HasDerivAt (iwGaugeObj a b r) (iwGaugeDeriv a b r x) x := fun x hx =>
      hasDerivAt_iwGaugeObj (lt_trans hc hx.1)
    obtain ⟨ξ, hξ, hmv⟩ := exists_hasDerivAt_eq_slope (iwGaugeObj a b r) (iwGaugeDeriv a b r)
      hlt hcont hderiv
    have hneg : iwGaugeDeriv a b r ξ < 0 :=
      iwGaugeDeriv_neg_of_lt hb hr (lt_trans hc hξ.1) hξ.2
    have hpos_den : 0 < cstar - c := sub_pos.mpr hlt
    have hslope : (iwGaugeObj a b r cstar - iwGaugeObj a b r c) / (cstar - c) < 0 := by
      rwa [← hmv]
    have hsub : iwGaugeObj a b r cstar - iwGaugeObj a b r c < 0 := by
      rcases div_neg_iff.mp hslope with ⟨_, h2⟩ | ⟨h1, _⟩
      · linarith
      · exact h1
    linarith
  · exact le_rfl
  · have hcont : ContinuousOn (iwGaugeObj a b r) (Set.Icc cstar c) := fun x hx =>
      (hasDerivAt_iwGaugeObj (lt_of_lt_of_le hcstar hx.1)).continuousAt.continuousWithinAt
    have hderiv : ∀ x ∈ Set.Ioo cstar c,
        HasDerivAt (iwGaugeObj a b r) (iwGaugeDeriv a b r x) x := fun x hx =>
      hasDerivAt_iwGaugeObj (lt_trans hcstar hx.1)
    obtain ⟨ξ, hξ, hmv⟩ := exists_hasDerivAt_eq_slope (iwGaugeObj a b r) (iwGaugeDeriv a b r)
      hgt hcont hderiv
    have hpos : 0 < iwGaugeDeriv a b r ξ := iwGaugeDeriv_pos_of_gt hb hr hξ.1
    have hpos_den : 0 < c - cstar := sub_pos.mpr hgt
    have hslope : 0 < (iwGaugeObj a b r c - iwGaugeObj a b r cstar) / (c - cstar) := by
      rwa [← hmv]
    have hsub : 0 < iwGaugeObj a b r c - iwGaugeObj a b r cstar := by
      rcases div_pos_iff.mp hslope with ⟨h1, _⟩ | ⟨_, h2⟩
      · exact h1
      · linarith
    linarith

/-- Equivalence with the overflow-safe rationalized formula `2 r / (√(a² + 4 b r) + a)`
used in `mavats/sparse.py:165` when `a ≥ 0`. -/
theorem iwGaugeOpt_rationalized {a b r : ℝ} (hb : 0 < b) (hr : 0 < r) :
    2 * r / (Real.sqrt (a ^ 2 + 4 * b * r) + a) = iwGaugeOpt a b r := by
  unfold iwGaugeOpt
  set s := Real.sqrt (a ^ 2 + 4 * b * r)
  have hdisc : a ^ 2 < a ^ 2 + 4 * b * r := by nlinarith
  have habs : |a| < s := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_lt_sqrt (sq_nonneg a) hdisc
  have hden : s + a ≠ 0 := by
    linarith [neg_le_abs a]
  have hsq : s ^ 2 = a ^ 2 + 4 * b * r :=
    Real.sq_sqrt (by nlinarith [sq_nonneg a])
  have hbne : b ≠ 0 := hb.ne'
  rw [div_eq_div_iff hden (by positivity : 2 * b ≠ 0)]
  nlinarith [hsq]

end ReciprocalGauge

section HanChenZhangIC

/-- Han–Chen–Zhang (2022) Information Criterion (`rank_selection.py:59-75`):
`IC(m) = (∑_{j : Fin d, m ≤ j} λ_j) + m * g`. -/
def hczIC {d : ℕ} (ev : Fin d → ℝ) (g : ℝ) (m : ℕ) : ℝ :=
  (∑ j ∈ Finset.univ.filter (fun j : Fin d => m ≤ j.1), ev j) + (m : ℝ) * g

/-- Exact first difference of `hczIC`: `IC(m + 1) - IC(m) = g - λ_m`. -/
theorem hczIC_succ_sub {d : ℕ} (ev : Fin d → ℝ) (g : ℝ) {m : ℕ} (hm : m < d) :
    hczIC ev g (m + 1) - hczIC ev g m = g - ev ⟨m, hm⟩ := by
  unfold hczIC
  have hsplit :
      Finset.univ.filter (fun j : Fin d => m ≤ j.1) =
      insert ⟨m, hm⟩ (Finset.univ.filter (fun j : Fin d => m + 1 ≤ j.1)) := by
    ext j
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, Fin.ext_iff]
    omega
  have hnotmem : (⟨m, hm⟩ : Fin d) ∉ Finset.univ.filter (fun j : Fin d => m + 1 ≤ j.1) := by
    simp
  rw [hsplit, Finset.sum_insert hnotmem]
  push_cast
  ring

/-- **Discrete Convexity of Han–Chen–Zhang IC**:
For antitone eigenvalues `ev`, the discrete second difference is nonnegative:
`IC(m + 2) - IC(m + 1) ≥ IC(m + 1) - IC(m)` for all `m + 2 ≤ d`. -/
theorem hczIC_discrete_convex {d : ℕ} {ev : Fin d → ℝ} (hanti : Antitone ev)
    (g : ℝ) {m : ℕ} (hm : m + 2 ≤ d) :
    hczIC ev g (m + 1) - hczIC ev g m ≤ hczIC ev g (m + 2) - hczIC ev g (m + 1) := by
  have hm0 : m < d := by omega
  have hm1 : m + 1 < d := by omega
  rw [hczIC_succ_sub ev g hm0, hczIC_succ_sub ev g hm1]
  have hle : (⟨m, hm0⟩ : Fin d) ≤ ⟨m + 1, hm1⟩ := by
    change m ≤ m + 1
    omega
  linarith [hanti hle]

/-- Threshold rank `m* = #{j : Fin d | g < λ_j}` (`rank_selection.py:62`). -/
noncomputable def hczThresholdRank {d : ℕ} (ev : Fin d → ℝ) (g : ℝ) : ℕ :=
  letI := Classical.decPred (fun j : Fin d => g < ev j)
  (Finset.univ.filter (fun j : Fin d => g < ev j)).card

/-- For antitone `ev`, the filter `{j | g < ev j}` is exactly the prefix `{j | j < m*}`. -/
theorem hczThresholdRank_iff {d : ℕ} {ev : Fin d → ℝ} (hanti : Antitone ev) (g : ℝ)
    (j : Fin d) :
    g < ev j ↔ j.1 < hczThresholdRank ev g := by
  classical
  unfold hczThresholdRank
  set S := Finset.univ.filter (fun k : Fin d => g < ev k)
  have hdown : ∀ a b : Fin d, a ≤ b → b ∈ S → a ∈ S := by
    intro a b hab hb
    simp only [S, Finset.mem_filter, Finset.mem_univ, true_and] at hb ⊢
    exact lt_of_lt_of_le hb (hanti hab)
  have hS_eq : S = Finset.univ.filter (fun k : Fin d => k.1 < S.card) := by
    have hnotmem_le : ∀ k : Fin d, k ∉ S → S.card ≤ k.1 := by
      intro k hk
      have hsub : S ⊆ Finset.univ.filter (fun x : Fin d => x.1 < k.1) := by
        intro x hx
        simp only [Finset.mem_filter, Finset.mem_univ, true_and]
        by_contra hge
        have hle : k ≤ x := Nat.le_of_not_lt hge
        exact hk (hdown k x hle hx)
      have hcard_lt : (Finset.univ.filter (fun x : Fin d => x.1 < k.1)).card = k.1 := by
        have : (Finset.univ.filter (fun x : Fin d => x.1 < k.1)).card =
            (Finset.range k.1).card := by
          refine Finset.card_bij (fun x _ => x.1) ?_ ?_ ?_
          · intro x hx
            simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hx
            exact Finset.mem_range.mpr hx
          · intro x₁ _ x₂ _ h
            exact Fin.ext h
          · intro n hn
            have hn' : n < k.1 := Finset.mem_range.mp hn
            refine ⟨⟨n, lt_trans hn' k.2⟩, ?_, rfl⟩
            simp only [Finset.mem_filter, Finset.mem_univ, true_and]
            exact hn'
        rw [this, Finset.card_range]
      exact (Finset.card_le_card hsub).trans_eq hcard_lt
    have hmem_lt : ∀ k : Fin d, k ∈ S → k.1 < S.card := by
      intro k hk
      have hsub : Finset.univ.filter (fun x : Fin d => x.1 ≤ k.1) ⊆ S := by
        intro x hx
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hx
        exact hdown x k hx hk
      have hcard_le : (Finset.univ.filter (fun x : Fin d => x.1 ≤ k.1)).card = k.1 + 1 := by
        have : (Finset.univ.filter (fun x : Fin d => x.1 ≤ k.1)).card =
            (Finset.range (k.1 + 1)).card := by
          refine Finset.card_bij (fun x _ => x.1) ?_ ?_ ?_
          · intro x hx
            simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hx
            exact Finset.mem_range.mpr (Nat.lt_succ_of_le hx)
          · intro x₁ _ x₂ _ h
            exact Fin.ext h
          · intro n hn
            have hn' : n ≤ k.1 := Nat.lt_succ_iff.mp (Finset.mem_range.mp hn)
            refine ⟨⟨n, lt_of_le_of_lt hn' k.2⟩, ?_, rfl⟩
            simp only [Finset.mem_filter, Finset.mem_univ, true_and]
            exact hn'
        rw [this, Finset.card_range]
      have hcard := Finset.card_le_card hsub
      omega
    ext k
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    constructor
    · exact hmem_lt k
    · intro hlt
      by_contra hk
      exact absurd (hnotmem_le k hk) (not_le_of_gt hlt)
  have hmem : g < ev j ↔ j ∈ S := by simp [S]
  rw [hmem]
  have hj := congrArg (j ∈ ·) hS_eq
  simpa using hj

/-- Helper: `IC` is non-increasing on `[0, m*]`. -/
private theorem hczIC_antitone_left {d : ℕ} {ev : Fin d → ℝ} (hanti : Antitone ev) (g : ℝ) :
    ∀ k m : ℕ, m + k ≤ hczThresholdRank ev g → hczIC ev g (m + k) ≤ hczIC ev g m := by
  set mstar := hczThresholdRank ev g
  have hmstar_le : mstar ≤ d := by
    classical
    unfold mstar hczThresholdRank
    calc
      (Finset.univ.filter (fun j : Fin d => g < ev j)).card ≤ Finset.univ.card :=
        Finset.card_filter_le _ _
      _ = d := by simp
  intro k
  induction k with
  | zero =>
    intro m _
    simp
  | succ k ih =>
    intro m hmk
    have hlt : m + k < mstar := by omega
    have hmd : m + k < d := lt_of_lt_of_le hlt hmstar_le
    have hgt : g < ev ⟨m + k, hmd⟩ :=
      (hczThresholdRank_iff hanti g ⟨m + k, hmd⟩).mpr hlt
    have hstep : hczIC ev g (m + k + 1) ≤ hczIC ev g (m + k) := by
      linarith [hczIC_succ_sub ev g hmd]
    have hprev : hczIC ev g (m + k) ≤ hczIC ev g m := ih m (by omega)
    simpa [Nat.add_assoc] using hstep.trans hprev

/-- Helper: `IC` is non-decreasing on `[m*, d]`. -/
private theorem hczIC_monotone_right {d : ℕ} {ev : Fin d → ℝ} (hanti : Antitone ev) (g : ℝ) :
    ∀ k : ℕ, hczThresholdRank ev g + k ≤ d →
      hczIC ev g (hczThresholdRank ev g) ≤ hczIC ev g (hczThresholdRank ev g + k) := by
  set mstar := hczThresholdRank ev g
  intro k
  induction k with
  | zero =>
    intro _
    simp
  | succ k ih =>
    intro hmk
    have hmd : mstar + k < d := by omega
    have hnotlt : ¬ (mstar + k < mstar) := by omega
    have hle_ev : ev ⟨mstar + k, hmd⟩ ≤ g := by
      by_contra hgt
      push Not at hgt
      exact hnotlt ((hczThresholdRank_iff hanti g ⟨mstar + k, hmd⟩).mp hgt)
    have hstep : hczIC ev g (mstar + k) ≤ hczIC ev g (mstar + k + 1) := by
      linarith [hczIC_succ_sub ev g hmd]
    have hprev : hczIC ev g mstar ≤ hczIC ev g (mstar + k) := ih (by omega)
    simpa [Nat.add_assoc] using hprev.trans hstep

/-- **Exact Threshold Minimizer of Han–Chen–Zhang IC**:
For antitone nonnegative eigenvalues `ev : Fin d → ℝ` and `g > 0`,
`m* = hczThresholdRank ev g` globally minimizes `hczIC ev g m` over all `m ≤ d`. -/
theorem hczIC_threshold_minimizer {d : ℕ} {ev : Fin d → ℝ} (hanti : Antitone ev)
    (_hnonneg : ∀ j : Fin d, 0 ≤ ev j) {g : ℝ} (_hg : 0 < g) :
    ∀ m : ℕ, m ≤ d → hczIC ev g (hczThresholdRank ev g) ≤ hczIC ev g m := by
  set mstar := hczThresholdRank ev g
  intro m hm
  rcases le_total m mstar with hle | hge
  · obtain ⟨k, hk⟩ := Nat.exists_eq_add_of_le hle
    rw [hk]
    exact hczIC_antitone_left hanti g k m (by omega)
  · obtain ⟨k, hk⟩ := Nat.exists_eq_add_of_le hge
    rw [hk] at hm ⊢
    exact hczIC_monotone_right hanti g k hm

/-- Strict minimality on the left: `m*` is the smallest minimizer of `hczIC`
(matching `rank_selection.py:103`). -/
theorem hczIC_strict_lt_left {d : ℕ} {ev : Fin d → ℝ} (hanti : Antitone ev)
    (g : ℝ) {m : ℕ} (hm : m < hczThresholdRank ev g) :
    hczIC ev g (hczThresholdRank ev g) < hczIC ev g m := by
  set mstar := hczThresholdRank ev g
  have hmstar_le : mstar ≤ d := by
    classical
    unfold mstar hczThresholdRank
    calc
      (Finset.univ.filter (fun j : Fin d => g < ev j)).card ≤ Finset.univ.card :=
        Finset.card_filter_le _ _
      _ = d := by simp
  obtain ⟨k, hk⟩ := Nat.exists_eq_add_of_le (Nat.succ_le_of_lt hm)
  have hstep0 : hczIC ev g (m + 1) < hczIC ev g m := by
    have hmd : m < d := lt_of_lt_of_le hm hmstar_le
    have hgt : g < ev ⟨m, hmd⟩ := (hczThresholdRank_iff hanti g ⟨m, hmd⟩).mpr hm
    linarith [hczIC_succ_sub ev g hmd]
  have hle_rest : hczIC ev g mstar ≤ hczIC ev g (m + 1) := by
    rw [hk]
    exact hczIC_antitone_left hanti g k (m + 1) (by omega)
  exact lt_of_le_of_lt hle_rest hstep0

end HanChenZhangIC

section ClampedEM

/-- 1D Gaussian quasi-log-likelihood `L(ψ, σ²) = -(1/2)(log(ψ + σ²) + s / (ψ + σ²))`
for `y = f + e` with `f ~ N(0, ψ)`, `e ~ N(0, σ²)`, and `y² = s`. -/
noncomputable def quasiLogLik1D (s ψ σ2 : ℝ) : ℝ :=
  -(1 / 2 : ℝ) * (Real.log (ψ + σ2) + s / (ψ + σ2))

/-- Exact 1D EM update for latent factor variance `ψ`:
`ψ_em = E[f² | y] = (ψ / (ψ + σ²))² s + ψ σ² / (ψ + σ²)`. -/
noncomputable def emUpdatePsi (s ψ σ2 : ℝ) : ℝ :=
  (ψ / (ψ + σ2)) ^ 2 * s + ψ * σ2 / (ψ + σ2)

/-- Exact 1D EM update for noise variance `σ²`:
`σ²_em = E[e² | y] = (σ² / (ψ + σ²))² s + ψ σ² / (ψ + σ²)`. -/
noncomputable def emUpdateSigma2 (s ψ σ2 : ℝ) : ℝ :=
  (σ2 / (ψ + σ2)) ^ 2 * s + ψ * σ2 / (ψ + σ2)

/-- Helper: the scalar profile `v ↦ -(1/2)(log v + s / v)` strictly increases on `(0, s]`. -/
private theorem quasiLogLik_strict_lt_of_between_left {s v₁ v₂ : ℝ}
    (hv₁ : 0 < v₁) (hlt : v₁ < v₂) (hle : v₂ ≤ s) :
    -(1 / 2 : ℝ) * (Real.log v₁ + s / v₁) < -(1 / 2 : ℝ) * (Real.log v₂ + s / v₂) := by
  have hv₂ : 0 < v₂ := lt_trans hv₁ hlt
  have hlog : Real.log (v₂ / v₁) < v₂ / v₁ - 1 := by
    apply Real.log_lt_sub_one_of_pos (div_pos hv₂ hv₁)
    intro heq
    have : v₂ = v₁ := (div_eq_one_iff_eq hv₁.ne').mp heq
    linarith
  rw [Real.log_div hv₂.ne' hv₁.ne'] at hlog
  have hbound : v₂ / v₁ - 1 ≤ s / v₁ - s / v₂ := by
    have h1 : v₂ / v₁ - 1 = (v₂ - v₁) / v₁ := by field_simp [hv₁.ne']
    have h2 : s / v₁ - s / v₂ = (v₂ - v₁) / v₁ * (s / v₂) := by field_simp [hv₁.ne', hv₂.ne']
    rw [h1, h2]
    have hpos : 0 < (v₂ - v₁) / v₁ := div_pos (sub_pos.mpr hlt) hv₁
    have hge1 : 1 ≤ s / v₂ := (one_le_div hv₂).mpr hle
    nlinarith
  linarith

/-- Helper: the scalar profile `v ↦ -(1/2)(log v + s / v)` strictly decreases on `[s, ∞)`. -/
private theorem quasiLogLik_strict_lt_of_between_right {s v₁ v₂ : ℝ}
    (hs : 0 < s) (hle : s ≤ v₁) (hlt : v₁ < v₂) :
    -(1 / 2 : ℝ) * (Real.log v₂ + s / v₂) < -(1 / 2 : ℝ) * (Real.log v₁ + s / v₁) := by
  have hv₁ : 0 < v₁ := lt_of_lt_of_le hs hle
  have hv₂ : 0 < v₂ := lt_trans hv₁ hlt
  have hlog : Real.log (v₁ / v₂) < v₁ / v₂ - 1 := by
    apply Real.log_lt_sub_one_of_pos (div_pos hv₁ hv₂)
    intro heq
    have : v₁ = v₂ := (div_eq_one_iff_eq hv₂.ne').mp heq
    linarith
  rw [Real.log_div hv₁.ne' hv₂.ne'] at hlog
  have hbound : v₁ / v₂ - 1 ≤ s / v₂ - s / v₁ := by
    have h1 : v₁ / v₂ - 1 = -((v₂ - v₁) / v₂) := by field_simp [hv₂.ne']; ring
    have h2 : s / v₂ - s / v₁ = -((v₂ - v₁) / v₂ * (s / v₁)) := by
      field_simp [hv₁.ne', hv₂.ne']; ring
    rw [h1, h2]
    have hpos : 0 < (v₂ - v₁) / v₂ := div_pos (sub_pos.mpr hlt) hv₂
    have hle1 : s / v₁ ≤ 1 := (div_le_one hv₁).mpr hle
    nlinarith
  linarith

/-- **Unclamped 1D EM Monotonicity**:
For any `s > 0`, `ψ > 0`, `σ² > 0`, the exact unclamped 1D EM step never decreases
the quasi-log-likelihood: `L(ψ, σ²) ≤ L(ψ_em, σ²_em)`. -/
theorem unclamped_em_monotone {s ψ σ2 : ℝ} (hs : 0 < s) (hψ : 0 < ψ) (hσ2 : 0 < σ2) :
    quasiLogLik1D s ψ σ2 ≤ quasiLogLik1D s (emUpdatePsi s ψ σ2) (emUpdateSigma2 s ψ σ2) := by
  unfold quasiLogLik1D emUpdatePsi emUpdateSigma2
  set v0 := ψ + σ2
  have hv0 : 0 < v0 := add_pos hψ hσ2
  set t := (ψ ^ 2 + σ2 ^ 2) / v0 ^ 2
  have ht0 : 0 < t := div_pos (by positivity) (sq_pos_of_pos hv0)
  have ht1 : t < 1 := by
    rw [div_lt_one (sq_pos_of_pos hv0)]
    dsimp only [v0]
    nlinarith
  have hv_em : ((ψ / v0) ^ 2 * s + ψ * σ2 / v0) + ((σ2 / v0) ^ 2 * s + ψ * σ2 / v0) =
      t * s + (1 - t) * v0 := by
    dsimp only [t, v0]
    field_simp [hv0.ne']
    ring
  rw [hv_em]
  rcases lt_trichotomy v0 s with hlt | heq | hgt
  · have hv1 : v0 < t * s + (1 - t) * v0 := by nlinarith
    have hv2 : t * s + (1 - t) * v0 ≤ s := by nlinarith
    exact (quasiLogLik_strict_lt_of_between_left hv0 hv1 hv2).le
  · have : t * s + (1 - t) * v0 = v0 := by rw [heq]; ring
    rw [this]
  · have hv1 : s ≤ t * s + (1 - t) * v0 := by nlinarith
    have hv2 : t * s + (1 - t) * v0 < v0 := by nlinarith
    exact (quasiLogLik_strict_lt_of_between_right hs hv1 hv2).le

/-- **Clamped-EM Non-Monotonicity Counterexample (`mavats/dynamic.py:129-155`)**:
With concrete rational parameters `s = 1`, `ψ₀ = 3/4`, `σ²₀ = 1/4`, and floor `ε = 1/2`,
simultaneously clamping `ψ_em` and `σ²_em` at `ε` strictly decreases the quasi-log-likelihood:
`L(max ε ψ_em, max ε σ²_em) < L(ψ₀, σ²₀)`. -/
theorem clamped_em_nonmonotone_counterexample :
    let s : ℝ := 1
    let ψ₀ : ℝ := 3 / 4
    let σ2₀ : ℝ := 1 / 4
    let ε : ℝ := 1 / 2
    let ψ_em := emUpdatePsi s ψ₀ σ2₀
    let σ2_em := emUpdateSigma2 s ψ₀ σ2₀
    quasiLogLik1D s (max ε ψ_em) (max ε σ2_em) < quasiLogLik1D s ψ₀ σ2₀ := by
  dsimp only [quasiLogLik1D, emUpdatePsi, emUpdateSigma2]
  have hψ : ((3 / 4 : ℝ) / (3 / 4 + 1 / 4)) ^ 2 * 1 + 3 / 4 * (1 / 4) / (3 / 4 + 1 / 4) =
      3 / 4 := by norm_num
  have hσ : ((1 / 4 : ℝ) / (3 / 4 + 1 / 4)) ^ 2 * 1 + 3 / 4 * (1 / 4) / (3 / 4 + 1 / 4) =
      1 / 4 := by norm_num
  rw [hψ, hσ]
  have hmax1 : max (1 / 2 : ℝ) (3 / 4) = 3 / 4 := max_eq_right (by norm_num)
  have hmax2 : max (1 / 2 : ℝ) (1 / 4) = 1 / 2 := max_eq_left (by norm_num)
  rw [hmax1, hmax2]
  have hsum1 : (3 / 4 : ℝ) + 1 / 2 = 5 / 4 := by norm_num
  have hsum0 : (3 / 4 : ℝ) + 1 / 4 = 1 := by norm_num
  rw [hsum1, hsum0]
  exact quasiLogLik_strict_lt_of_between_right (by norm_num) (by norm_num) (by norm_num)

end ClampedEM

end MaVaTSFormal
