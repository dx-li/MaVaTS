import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Algebra.Order.Star.Real
import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Dimension.Finrank
import Mathlib.Tactic

/-!
# Bordered Rank-1 Constrained Information and Envelope Orthogonal-Complement Identities

Formalizes the inference and envelope identities in `mavats/inference.py`,
`mavats/envelope.py`, and `mavats/_envelope_optimization.py`:

1. **Bordered Rank-1 Augmented Constrained Information Identity (`inference.py:323-328`)**:
   Given symmetric PSD `H0` with 1D kernel spanned by `v` and normalization vector `γ`
   satisfying `v · γ = 1`, the augmented information matrix `H = H0 + γ γᵀ` is strictly
   positive definite (hence invertible), satisfies `H v = γ` (`H⁻¹ γ = v`), agrees with
   `H0` on `γ⊥`, yields `γᵀ (H⁻¹ Ξ H⁻¹) γ = 0` whenever `Ξ v = 0`, and satisfies the
   exact sandwich identity `H⁻¹ H0 H⁻¹ = H⁻¹ - v vᵀ`.

2. **Envelope Orthogonal-Complement Identities (`envelope.py`, `_envelope_optimization.py:29-40`)**:
   For complementary orthonormal bases `R : ℝ^{m × u}` and `R0 : ℝ^{m × k}`
   (`Rᵀ R = I`, `R0ᵀ R0 = I`, `R Rᵀ + R0 R0ᵀ = I`, `Rᵀ R0 = 0`), the block matrix
   `Q = [R | R0]` is orthogonal (`Qᵀ Q = I`, `Q Qᵀ = I`), and for every invertible
   `S : ℝ^{m × m}`, the Cook–Li–Chiaromonte determinant identity holds:
   `det (R0ᵀ S R0) = det S * det (Rᵀ S⁻¹ R)` and `det (R0ᵀ S R0) * det (S⁻¹) = det (Rᵀ S⁻¹ R)`.
-/

namespace MaVaTSFormal

open Matrix
open scoped Matrix

section ConstrainedInformation

/-- Helper: for a real symmetric PSD matrix `H0`, `wᵀ H0 w = 0` implies `H0 *ᵥ w = 0`. -/
theorem posSemidef_mulVec_eq_zero_of_dotProduct_eq_zero {p : ℕ}
    {H0 : Matrix (Fin p) (Fin p) ℝ} (hH0 : H0.PosSemidef)
    {w : Fin p → ℝ} (hw : dotProduct w (H0 *ᵥ w) = 0) :
    H0 *ᵥ w = 0 := by
  have hsym : H0ᵀ = H0 := by
    simpa [conjTranspose_eq_transpose_of_trivial] using hH0.1.eq
  have hnonneg : ∀ x : Fin p → ℝ, 0 ≤ dotProduct x (H0 *ᵥ x) := fun x => by
    simpa [star_trivial] using hH0.dotProduct_mulVec_nonneg x
  set u := H0 *ᵥ w
  have hquad : ∀ t : ℝ, 0 ≤ 2 * t * dotProduct u u + t ^ 2 * dotProduct u (H0 *ᵥ u) := by
    intro t
    have hpsd := hnonneg (w + t • u)
    have hmul : H0 *ᵥ (w + t • u) = u + t • (H0 *ᵥ u) := by
      rw [mulVec_add, mulVec_smul]
    have hcross : dotProduct w (H0 *ᵥ u) = dotProduct u u := by
      rw [dotProduct_mulVec, ← mulVec_transpose, hsym]
    have hexp : dotProduct (w + t • u) (H0 *ᵥ (w + t • u)) =
        dotProduct w u + 2 * t * dotProduct u u + t ^ 2 * dotProduct u (H0 *ᵥ u) := by
      rw [hmul, add_dotProduct, dotProduct_add, dotProduct_add, smul_dotProduct,
        dotProduct_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul,
        smul_eq_mul, smul_eq_mul, hcross]
      ring
    have hw' : dotProduct w u = 0 := hw
    linarith
  have huu : dotProduct u u = 0 := by
    by_contra hne
    have hpos : 0 < dotProduct u u := by
      have hge : 0 ≤ dotProduct u u := Finset.sum_nonneg fun i _ => mul_self_nonneg (u i)
      exact lt_of_le_of_ne hge (Ne.symm hne)
    set q := dotProduct u (H0 *ᵥ u)
    have hq : 0 ≤ q := hnonneg u
    set t := -(dotProduct u u) / (q + 1)
    have hq1 : 0 < q + 1 := by linarith
    have htest := hquad t
    have hcalc : 2 * t * dotProduct u u + t ^ 2 * q =
        -((dotProduct u u) ^ 2 * (q + 2)) / (q + 1) ^ 2 := by
      dsimp only [t]
      field_simp [hq1.ne']
      ring
    have hneg : -((dotProduct u u) ^ 2 * (q + 2)) / (q + 1) ^ 2 < 0 := by
      apply div_neg_of_neg_of_pos
      · nlinarith [sq_pos_of_pos hpos]
      · exact sq_pos_of_pos hq1
    linarith
  ext i
  have hsum : ∑ j : Fin p, u j * u j = 0 := huu
  have hi : u i * u i = 0 :=
    (Finset.sum_eq_zero_iff_of_nonneg fun j _ => mul_self_nonneg (u j)).mp hsum i (Finset.mem_univ i)
  exact mul_self_eq_zero.mp hi

/-- Helper: action of rank-1 outer product `vecMulVec γ γ` on a vector `w`. -/
theorem vecMulVec_mulVec {p : ℕ} (γ w : Fin p → ℝ) :
    Matrix.vecMulVec γ γ *ᵥ w = dotProduct γ w • γ := by
  ext i
  simp only [mulVec, dotProduct, Matrix.vecMulVec_apply, Pi.smul_apply, smul_eq_mul,
    mul_assoc, ← Finset.mul_sum]
  ring

/-- Helper: `A * vecMulVec u v * B = vecMulVec (A *ᵥ u) (v ᵥ* B)`. -/
theorem mul_vecMulVec_mul {p : ℕ} (A B : Matrix (Fin p) (Fin p) ℝ) (u v : Fin p → ℝ) :
    A * Matrix.vecMulVec u v * B = Matrix.vecMulVec (A *ᵥ u) (v ᵥ* B) := by
  ext i j
  simp only [Matrix.mul_apply, Matrix.vecMulVec_apply, mulVec, vecMul, dotProduct]
  simp_rw [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => ?_
  ring

/-- **(a) Strict Positive Definiteness of Bordered Information Matrix (`inference.py:323-328`)**:
If `H0` is symmetric PSD with 1D kernel spanned by `v`, and `v · γ = 1`, then
`H := H0 + γ γᵀ` is strictly positive definite (`H.PosDef`). -/
theorem bordered_info_posDef {p : ℕ}
    {H0 : Matrix (Fin p) (Fin p) ℝ} (hH0 : H0.PosSemidef)
    {v γ : Fin p → ℝ}
    (_hker : H0 *ᵥ v = 0)
    (hdot : dotProduct v γ = 1)
    (hker_unique : ∀ w : Fin p → ℝ, H0 *ᵥ w = 0 → ∃ c : ℝ, w = c • v) :
    (H0 + Matrix.vecMulVec γ γ).PosDef := by
  rw [Matrix.posDef_iff_dotProduct_mulVec]
  constructor
  · have hsym0 : H0.IsHermitian := hH0.1
    have hsym1 : (Matrix.vecMulVec γ γ).IsHermitian := by
      ext i j
      simp [conjTranspose_apply, Matrix.vecMulVec_apply, mul_comm]
    exact hsym0.add hsym1
  · intro w hw
    simp only [star_trivial, add_mulVec, dotProduct_add, vecMulVec_mulVec, dotProduct_smul,
      smul_eq_mul]
    have h1 : 0 ≤ dotProduct w (H0 *ᵥ w) := by
      simpa [star_trivial] using hH0.dotProduct_mulVec_nonneg w
    have h2 : dotProduct γ w * dotProduct w γ = (dotProduct γ w) ^ 2 := by
      rw [dotProduct_comm w γ, sq]
    rw [h2]
    have hge : 0 ≤ dotProduct w (H0 *ᵥ w) + (dotProduct γ w) ^ 2 := by positivity
    refine lt_of_le_of_ne hge (Ne.symm ?_)
    intro hzero
    have h1zero : dotProduct w (H0 *ᵥ w) = 0 := by nlinarith [sq_nonneg (dotProduct γ w)]
    have h2zero : dotProduct γ w = 0 := by nlinarith [sq_nonneg (dotProduct γ w)]
    have hH0w : H0 *ᵥ w = 0 := posSemidef_mulVec_eq_zero_of_dotProduct_eq_zero hH0 h1zero
    obtain ⟨c, rfl⟩ := hker_unique w hH0w
    rw [dotProduct_smul, smul_eq_mul, dotProduct_comm, hdot, mul_one] at h2zero
    exact hw (by simp [h2zero])

/-- **(a') Invertibility of Bordered Information Matrix**:
`IsUnit (H0 + vecMulVec γ γ).det`. -/
theorem bordered_info_isUnit_det {p : ℕ}
    {H0 : Matrix (Fin p) (Fin p) ℝ} (hH0 : H0.PosSemidef)
    {v γ : Fin p → ℝ}
    (hker : H0 *ᵥ v = 0)
    (hdot : dotProduct v γ = 1)
    (hker_unique : ∀ w : Fin p → ℝ, H0 *ᵥ w = 0 → ∃ c : ℝ, w = c • v) :
    IsUnit (H0 + Matrix.vecMulVec γ γ).det := by
  have hpd := bordered_info_posDef hH0 hker hdot hker_unique
  exact isUnit_iff_ne_zero.mpr (hpd.posSemidef.posDef_iff_det_ne_zero.mp hpd)

/-- **(b) Action on Gauge Direction**:
`H *ᵥ v = γ`. -/
theorem bordered_info_mulVec_v {p : ℕ}
    {H0 : Matrix (Fin p) (Fin p) ℝ} {v γ : Fin p → ℝ}
    (hker : H0 *ᵥ v = 0) (hdot : dotProduct v γ = 1) :
    (H0 + Matrix.vecMulVec γ γ) *ᵥ v = γ := by
  rw [add_mulVec, hker, zero_add, vecMulVec_mulVec, dotProduct_comm, hdot, one_smul]

/-- **(b') Inverse Action on Normalization Vector**:
`(H0 + vecMulVec γ γ)⁻¹ *ᵥ γ = v`. -/
theorem bordered_info_inv_mulVec_gamma {p : ℕ}
    {H0 : Matrix (Fin p) (Fin p) ℝ} (hH0 : H0.PosSemidef)
    {v γ : Fin p → ℝ}
    (hker : H0 *ᵥ v = 0)
    (hdot : dotProduct v γ = 1)
    (hker_unique : ∀ w : Fin p → ℝ, H0 *ᵥ w = 0 → ∃ c : ℝ, w = c • v) :
    (H0 + Matrix.vecMulVec γ γ)⁻¹ *ᵥ γ = v := by
  set H := H0 + Matrix.vecMulVec γ γ
  have hunit : IsUnit H.det := bordered_info_isUnit_det hH0 hker hdot hker_unique
  calc
    H⁻¹ *ᵥ γ = H⁻¹ *ᵥ (H *ᵥ v) := by rw [bordered_info_mulVec_v hker hdot]
    _ = (H⁻¹ * H) *ᵥ v := by rw [mulVec_mulVec]
    _ = 1 *ᵥ v := by rw [nonsing_inv_mul H hunit]
    _ = v := one_mulVec v

/-- **(c) Agreement on the Constrained Tangent Space `γ⊥`**:
Whenever `γ · w = 0`, `H *ᵥ w = H0 *ᵥ w`. -/
theorem bordered_info_mulVec_orth {p : ℕ}
    (H0 : Matrix (Fin p) (Fin p) ℝ) {γ w : Fin p → ℝ}
    (horth : dotProduct γ w = 0) :
    (H0 + Matrix.vecMulVec γ γ) *ᵥ w = H0 *ᵥ w := by
  rw [add_mulVec, vecMulVec_mulVec, horth, zero_smul, add_zero]

/-- **(d₁) Sandwich Covariance Vanishes Along `γ`**:
If `Ξ *ᵥ v = 0`, then `S := H⁻¹ * Ξ * H⁻¹` satisfies `γ · (S *ᵥ γ) = 0`. -/
theorem bordered_info_sandwich_gamma_zero {p : ℕ}
    {H0 Ξ : Matrix (Fin p) (Fin p) ℝ} (hH0 : H0.PosSemidef)
    {v γ : Fin p → ℝ}
    (hker : H0 *ᵥ v = 0)
    (hdot : dotProduct v γ = 1)
    (hker_unique : ∀ w : Fin p → ℝ, H0 *ᵥ w = 0 → ∃ c : ℝ, w = c • v)
    (hΞv : Ξ *ᵥ v = 0) :
    let H := H0 + Matrix.vecMulVec γ γ
    let S := H⁻¹ * Ξ * H⁻¹
    dotProduct γ (S *ᵥ γ) = 0 := by
  intro H S
  have hinvγ : H⁻¹ *ᵥ γ = v := bordered_info_inv_mulVec_gamma hH0 hker hdot hker_unique
  have hSγ : S *ᵥ γ = 0 := by
    dsimp only [S]
    rw [Matrix.mul_assoc, ← mulVec_mulVec, ← mulVec_mulVec, hinvγ, hΞv, mulVec_zero]
  rw [hSγ, dotProduct_zero]

/-- **(d₂) Exact MLE Sandwich Identity**:
When `Ξ = H0`, `H⁻¹ * H0 * H⁻¹ = H⁻¹ - vecMulVec v v`. -/
theorem bordered_info_mle_sandwich {p : ℕ}
    {H0 : Matrix (Fin p) (Fin p) ℝ} (hH0 : H0.PosSemidef)
    {v γ : Fin p → ℝ}
    (hker : H0 *ᵥ v = 0)
    (hdot : dotProduct v γ = 1)
    (hker_unique : ∀ w : Fin p → ℝ, H0 *ᵥ w = 0 → ∃ c : ℝ, w = c • v) :
    let H := H0 + Matrix.vecMulVec γ γ
    H⁻¹ * H0 * H⁻¹ = H⁻¹ - Matrix.vecMulVec v v := by
  intro H
  have hpd : H.PosDef := bordered_info_posDef hH0 hker hdot hker_unique
  have hunit : IsUnit H.det := bordered_info_isUnit_det hH0 hker hdot hker_unique
  have hinvγ : H⁻¹ *ᵥ γ = v := bordered_info_inv_mulVec_gamma hH0 hker hdot hker_unique
  have hHsym : Hᵀ = H := by simpa [conjTranspose_eq_transpose_of_trivial] using hpd.1.eq
  have hHinvsym : (H⁻¹)ᵀ = H⁻¹ := by
    rw [transpose_nonsing_inv, hHsym]
  have hγinv : γ ᵥ* H⁻¹ = v := by
    rw [← mulVec_transpose, hHinvsym, hinvγ]
  have hH0_eq : H0 = H - Matrix.vecMulVec γ γ := by
    dsimp only [H]
    abel
  calc
    H⁻¹ * H0 * H⁻¹ = H⁻¹ * (H - Matrix.vecMulVec γ γ) * H⁻¹ := by rw [hH0_eq]
    _ = H⁻¹ * H * H⁻¹ - H⁻¹ * Matrix.vecMulVec γ γ * H⁻¹ := by
      rw [Matrix.mul_sub, Matrix.sub_mul]
    _ = 1 * H⁻¹ - Matrix.vecMulVec (H⁻¹ *ᵥ γ) (γ ᵥ* H⁻¹) := by
      rw [nonsing_inv_mul H hunit, mul_vecMulVec_mul]
    _ = H⁻¹ - Matrix.vecMulVec v v := by
      rw [Matrix.one_mul, hinvγ, hγinv]

end ConstrainedInformation

section EnvelopeIdentities

/-- Block concatenation `Q = [R | R0] : ℝ^{m × (u + k)}` of complementary orthonormal bases. -/
def envelopeBlockBasis {m u k : ℕ}
    (R : Matrix (Fin m) (Fin u) ℝ)
    (R0 : Matrix (Fin m) (Fin k) ℝ) :
    Matrix (Fin m) (Fin u ⊕ Fin k) ℝ :=
  Matrix.of fun i => Sum.elim (R i) (R0 i)

/-- Transpose of `Q = [R | R0]` equals stacking `Rᵀ` above `R0ᵀ`. -/
theorem envelopeBlockBasis_transpose {m u k : ℕ}
    (R : Matrix (Fin m) (Fin u) ℝ)
    (R0 : Matrix (Fin m) (Fin k) ℝ) :
    (envelopeBlockBasis R R0)ᵀ = Matrix.of (Sum.elim Rᵀ R0ᵀ) := by
  ext (a | b) i <;> rfl

/-- Product of `Qᵀ * A * Q` decomposes into the 2×2 block matrix
`fromBlocks (Rᵀ A R) (Rᵀ A R0) (R0ᵀ A R) (R0ᵀ A R0)`. -/
theorem envelopeBlockBasis_conj_eq_fromBlocks {m u k : ℕ}
    (R : Matrix (Fin m) (Fin u) ℝ)
    (R0 : Matrix (Fin m) (Fin k) ℝ)
    (A : Matrix (Fin m) (Fin m) ℝ) :
    (envelopeBlockBasis R R0)ᵀ * A * envelopeBlockBasis R R0 =
    Matrix.fromBlocks (Rᵀ * A * R) (Rᵀ * A * R0) (R0ᵀ * A * R) (R0ᵀ * A * R0) := by
  ext (a | b) (c | d) <;>
    simp [envelopeBlockBasis, Matrix.mul_apply, Matrix.transpose_apply, Matrix.fromBlocks,
      Matrix.of_apply, Function.swap]

/-- **Orthogonality (`Qᵀ * Q = 1`) of the Envelope Block Basis**:
Given `Rᵀ R = 1`, `R0ᵀ R0 = 1`, and `Rᵀ R0 = 0`, we have `Qᵀ * Q = 1`. -/
theorem envelopeBlockBasis_transpose_mul_self {m u k : ℕ}
    {R : Matrix (Fin m) (Fin u) ℝ}
    {R0 : Matrix (Fin m) (Fin k) ℝ}
    (hR : Rᵀ * R = 1)
    (hR0 : R0ᵀ * R0 = 1)
    (horth : Rᵀ * R0 = 0) :
    (envelopeBlockBasis R R0)ᵀ * envelopeBlockBasis R R0 = 1 := by
  have horth' : R0ᵀ * R = 0 := by
    calc
      R0ᵀ * R = (Rᵀ * R0)ᵀ := by rw [transpose_mul, transpose_transpose]
      _ = 0ᵀ := by rw [horth]
      _ = 0 := transpose_zero
  have h := envelopeBlockBasis_conj_eq_fromBlocks R R0 1
  simp only [Matrix.mul_one] at h
  rw [h, hR, hR0, horth, horth', fromBlocks_one]

/-- **Completeness (`Q * Qᵀ = 1`) of the Envelope Block Basis**:
Given `R Rᵀ + R0 R0ᵀ = 1`, we have `Q * Qᵀ = 1`. -/
theorem envelopeBlockBasis_mul_transpose_self {m u k : ℕ}
    {R : Matrix (Fin m) (Fin u) ℝ}
    {R0 : Matrix (Fin m) (Fin k) ℝ}
    (hsum : R * Rᵀ + R0 * R0ᵀ = 1) :
    envelopeBlockBasis R R0 * (envelopeBlockBasis R R0)ᵀ = 1 := by
  ext i j
  rw [Matrix.mul_apply, Fintype.sum_sum_type]
  have h1 : ∑ a : Fin u, envelopeBlockBasis R R0 i (Sum.inl a) *
      (envelopeBlockBasis R R0)ᵀ (Sum.inl a) j = (R * Rᵀ) i j := by
    simp [envelopeBlockBasis, Matrix.mul_apply, Matrix.transpose_apply]
  have h2 : ∑ b : Fin k, envelopeBlockBasis R R0 i (Sum.inr b) *
      (envelopeBlockBasis R R0)ᵀ (Sum.inr b) j = (R0 * R0ᵀ) i j := by
    simp [envelopeBlockBasis, Matrix.mul_apply, Matrix.transpose_apply]
  rw [h1, h2]
  have hij := congrArg (fun M : Matrix (Fin m) (Fin m) ℝ => M i j) hsum
  simpa [Matrix.add_apply] using hij

/-- Dimension equality `u + k = m` follows automatically from `Qᵀ Q = 1` and `Q Qᵀ = 1`. -/
theorem envelopeBlockBasis_dim_eq {m u k : ℕ}
    {R : Matrix (Fin m) (Fin u) ℝ}
    {R0 : Matrix (Fin m) (Fin k) ℝ}
    (hR : Rᵀ * R = 1)
    (hR0 : R0ᵀ * R0 = 1)
    (hsum : R * Rᵀ + R0 * R0ᵀ = 1)
    (horth : Rᵀ * R0 = 0) :
    u + k = m := by
  set Q := envelopeBlockBasis R R0
  have hQtQ : Qᵀ * Q = 1 := envelopeBlockBasis_transpose_mul_self hR hR0 horth
  have hQQt : Q * Qᵀ = 1 := envelopeBlockBasis_mul_transpose_self hsum
  let e : (Fin u ⊕ Fin k → ℝ) ≃ₗ[ℝ] (Fin m → ℝ) :=
    { toLinearMap := Q.mulVecLin
      invFun := Qᵀ.mulVecLin
      left_inv := fun x => by
        change Qᵀ *ᵥ (Q *ᵥ x) = x
        rw [Matrix.mulVec_mulVec, hQtQ, Matrix.one_mulVec]
      right_inv := fun y => by
        change Q *ᵥ (Qᵀ *ᵥ y) = y
        rw [Matrix.mulVec_mulVec, hQQt, Matrix.one_mulVec] }
  have hfr := e.finrank_eq
  simp only [Module.finrank_pi, Fintype.card_sum, Fintype.card_fin] at hfr
  exact hfr

/-- **Cook–Li–Chiaromonte / Jacobi Complementary Determinant Identity (`_envelope_optimization.py:29-40`)**:
For complementary orthonormal bases `R : ℝ^{m × u}`, `R0 : ℝ^{m × k}` and any invertible
`S : ℝ^{m × m}`,
`det (R0ᵀ * S * R0) = det S * det (Rᵀ * S⁻¹ * R)`. -/
theorem envelope_det_identity {m u k : ℕ}
    {R : Matrix (Fin m) (Fin u) ℝ}
    {R0 : Matrix (Fin m) (Fin k) ℝ}
    (hR : Rᵀ * R = 1)
    (hR0 : R0ᵀ * R0 = 1)
    (hsum : R * Rᵀ + R0 * R0ᵀ = 1)
    (horth : Rᵀ * R0 = 0)
    {S : Matrix (Fin m) (Fin m) ℝ}
    (hS : IsUnit S.det) :
    (R0ᵀ * S * R0).det = S.det * (Rᵀ * S⁻¹ * R).det := by
  set Q := envelopeBlockBasis R R0
  have hQtQ : Qᵀ * Q = 1 := envelopeBlockBasis_transpose_mul_self hR hR0 horth
  have hQQt : Q * Qᵀ = 1 := envelopeBlockBasis_mul_transpose_self hsum
  have hdim : u + k = m := envelopeBlockBasis_dim_eq hR hR0 hsum horth
  let e : Fin u ⊕ Fin k ≃ Fin m := finSumFinEquiv.trans (finCongr hdim)
  set M : Matrix (Fin u ⊕ Fin k) (Fin u ⊕ Fin k) ℝ := Qᵀ * S * Q
  set Minv : Matrix (Fin u ⊕ Fin k) (Fin u ⊕ Fin k) ℝ := Qᵀ * S⁻¹ * Q
  have hM_mul_Minv : M * Minv = 1 := by
    dsimp only [M, Minv]
    calc
      Qᵀ * S * Q * (Qᵀ * S⁻¹ * Q)
        = (Qᵀ * S * (Q * Qᵀ)) * S⁻¹ * Q := by simp only [Matrix.mul_assoc]
      _ = Qᵀ * (S * S⁻¹) * Q := by rw [hQQt, Matrix.mul_one]; simp only [Matrix.mul_assoc]
      _ = Qᵀ * Q := by rw [mul_nonsing_inv S hS, Matrix.mul_one]
      _ = 1 := hQtQ
  have hdetM : M.det = S.det := by
    let Qsq : Matrix (Fin m) (Fin m) ℝ := Q.submatrix id e.symm
    have hQsq_orth : Qsqᵀ * Qsq = 1 := by
      ext i j
      have hij := congrArg (fun X => X (e.symm i) (e.symm j)) hQtQ
      simpa [Qsq, Matrix.mul_apply, Matrix.transpose_apply, Matrix.submatrix_apply,
        Matrix.one_apply] using hij
    have hM_eq : M = (Qsqᵀ * S * Qsq).submatrix e e := by
      ext a b
      simp only [M, Qsq, Matrix.submatrix_apply, Matrix.mul_apply, Matrix.transpose_apply,
        id_eq, Equiv.symm_apply_apply]
    rw [hM_eq, Matrix.det_submatrix_equiv_self, Matrix.det_mul, Matrix.det_mul,
      Matrix.det_transpose]
    have hdetQ2 : Qsq.det * Qsq.det = 1 := by
      calc
        Qsq.det * Qsq.det = Qsqᵀ.det * Qsq.det := by rw [Matrix.det_transpose]
        _ = (Qsqᵀ * Qsq).det := (Matrix.det_mul _ _).symm
        _ = 1 := by rw [hQsq_orth, Matrix.det_one]
    calc
      Qsq.det * S.det * Qsq.det = (Qsq.det * Qsq.det) * S.det := by ring
      _ = S.det := by rw [hdetQ2, one_mul]
  set A := Rᵀ * S * R
  set B := Rᵀ * S * R0
  set C := R0ᵀ * S * R
  set D := R0ᵀ * S * R0
  set E := Rᵀ * S⁻¹ * R
  set F := Rᵀ * S⁻¹ * R0
  set G := R0ᵀ * S⁻¹ * R
  set H := R0ᵀ * S⁻¹ * R0
  have hM_blk : M = Matrix.fromBlocks A B C D := envelopeBlockBasis_conj_eq_fromBlocks R R0 S
  have hMinv_blk : Minv = Matrix.fromBlocks E F G H :=
    envelopeBlockBasis_conj_eq_fromBlocks R R0 S⁻¹
  have hblk_prod :
      Matrix.fromBlocks (A * E + B * G) (A * F + B * H) (C * E + D * G) (C * F + D * H) =
      Matrix.fromBlocks (1 : Matrix (Fin u) (Fin u) ℝ) 0 0 1 := by
    rw [← Matrix.fromBlocks_multiply, ← hM_blk, ← hMinv_blk, hM_mul_Minv, Matrix.fromBlocks_one]
  have hAE_BG : A * E + B * G = 1 := by
    have := congrArg Matrix.toBlocks₁₁ hblk_prod
    simpa only [Matrix.toBlocks_fromBlocks₁₁] using this
  have hCE_DG : C * E + D * G = 0 := by
    have := congrArg Matrix.toBlocks₂₁ hblk_prod
    simpa only [Matrix.toBlocks_fromBlocks₂₁] using this
  have hkey :
      Matrix.fromBlocks A B C D * Matrix.fromBlocks E 0 G 1 =
      Matrix.fromBlocks 1 B 0 D := by
    rw [Matrix.fromBlocks_multiply]
    simp only [Matrix.mul_zero, zero_add, Matrix.mul_one, hAE_BG, hCE_DG]
  have hdet_eq := congrArg Matrix.det hkey
  simp only [Matrix.det_mul, Matrix.det_fromBlocks_zero₁₂, Matrix.det_fromBlocks_zero₂₁,
    Matrix.det_one, mul_one, one_mul, ← hM_blk, hdetM] at hdet_eq
  exact hdet_eq.symm

/-- **Inverse Form of the Envelope Determinant Identity**:
`det (R0ᵀ * S * R0) * det (S⁻¹) = det (Rᵀ * S⁻¹ * R)`. -/
theorem envelope_det_inv_identity {m u k : ℕ}
    {R : Matrix (Fin m) (Fin u) ℝ}
    {R0 : Matrix (Fin m) (Fin k) ℝ}
    (hR : Rᵀ * R = 1)
    (hR0 : R0ᵀ * R0 = 1)
    (hsum : R * Rᵀ + R0 * R0ᵀ = 1)
    (horth : Rᵀ * R0 = 0)
    {S : Matrix (Fin m) (Fin m) ℝ}
    (hS : IsUnit S.det) :
    (R0ᵀ * S * R0).det * (S⁻¹).det = (Rᵀ * S⁻¹ * R).det := by
  rw [envelope_det_identity hR hR0 hsum horth hS]
  have hdet_inv : S.det * (S⁻¹).det = 1 := by
    rw [← Matrix.det_mul, mul_nonsing_inv S hS, Matrix.det_one]
  calc
    S.det * (Rᵀ * S⁻¹ * R).det * (S⁻¹).det
      = (S.det * (S⁻¹).det) * (Rᵀ * S⁻¹ * R).det := by ring
    _ = (Rᵀ * S⁻¹ * R).det := by rw [hdet_inv, one_mul]

end EnvelopeIdentities

end MaVaTSFormal
