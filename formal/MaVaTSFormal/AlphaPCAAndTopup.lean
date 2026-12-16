import Mathlib.Data.Matrix.Basic
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Algebra.Order.Star.Real
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# α-PCA PSD Reformulation and Dual Time-Gram TOPUP Identity

Formalizes the matrix moment identities in `mavats/factors.py` and `mavats/tensor.py`:

1. **PSD α-PCA Reformulation (`factors.py:222-233`)**:
   For `T > 0`, `α ≥ -1`, sample mean `Xbar`, and `Xtilde t := X t + (√(1 + α) - 1) • Xbar`,
   the α-PCA moment matrix equals the uncentered second moment of `Xtilde`, and is therefore
   always symmetric positive semidefinite (`Matrix.PosSemidef`).

2. **Dual Time-Gram TOPUP Identity (`factors.py:324-360`)**:
   Forming the `N × N` temporal Gram matrix `G s t = ⟨future s, future t⟩_F` and contracting
   against `past` produces the exact same `d × d` row moment matrix as the primal
   `O(N d² c²)` mode-1 outer-product Gram matrix `C * Cᵀ`, proving exact equivalence and
   positive semidefiniteness.
-/

namespace MaVaTSFormal

open Matrix
open scoped Matrix

section AlphaPCA

/-- Sample mean of a sequence of `T` matrices of size `m × n`. -/
noncomputable def sampleMean {T m n : ℕ} (X : Fin T → Matrix (Fin m) (Fin n) ℝ) :
    Matrix (Fin m) (Fin n) ℝ :=
  (1 / (T : ℝ)) • ∑ t : Fin T, X t

/-- Mean-adjusted observation `X̃_t = X_t + (√(1 + α) - 1) X̄` for α-PCA. -/
noncomputable def alphaAdjusted {T m n : ℕ} (X : Fin T → Matrix (Fin m) (Fin n) ℝ) (α : ℝ)
    (t : Fin T) : Matrix (Fin m) (Fin n) ℝ :=
  X t + (Real.sqrt (1 + α) - 1) • sampleMean X

/-- **PSD α-PCA Algebraic Identity**:
For `T > 0` and `α ≥ -1`,
`(1/T) ∑ t, X̃_t X̃_tᵀ = (1/T) ∑ t, X_t X_tᵀ + α X̄ X̄ᵀ`. -/
theorem alpha_pca_reformulation {T m n : ℕ} (hT : 0 < T)
    (X : Fin T → Matrix (Fin m) (Fin n) ℝ) {α : ℝ} (hα : -1 ≤ α) :
    (1 / (T : ℝ)) • ∑ t : Fin T, alphaAdjusted X α t * (alphaAdjusted X α t)ᵀ =
    (1 / (T : ℝ)) • ∑ t : Fin T, X t * (X t)ᵀ + α • (sampleMean X * (sampleMean X)ᵀ) := by
  have hTne : (T : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.pos_iff_ne_zero.mp hT)
  set Xbar : Matrix (Fin m) (Fin n) ℝ := sampleMean X
  set w : ℝ := Real.sqrt (1 + α) - 1
  have hw : 2 * w + w * w = α := by
    have h1 : 0 ≤ 1 + α := by linarith
    have hsq : Real.sqrt (1 + α) * Real.sqrt (1 + α) = 1 + α := Real.mul_self_sqrt h1
    dsimp only [w]
    nlinarith
  have hsumX : (1 / (T : ℝ)) • ∑ t : Fin T, X t = Xbar := rfl
  have hsumXt : (1 / (T : ℝ)) • ∑ t : Fin T, (X t)ᵀ = Xbarᵀ := by
    rw [← transpose_sum, ← transpose_smul]
    rfl
  have hexpand : ∀ t : Fin T,
      alphaAdjusted X α t * (alphaAdjusted X α t)ᵀ =
      X t * (X t)ᵀ + w • (X t * Xbarᵀ) + w • (Xbar * (X t)ᵀ) + (w * w) • (Xbar * Xbarᵀ) := by
    intro t
    dsimp only [alphaAdjusted]
    rw [transpose_add, transpose_smul, Matrix.add_mul, Matrix.mul_add, Matrix.mul_add,
      Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_smul, Matrix.smul_mul, smul_smul]
    abel
  simp_rw [hexpand, Finset.sum_add_distrib, ← Finset.smul_sum, ← Matrix.sum_mul,
    ← Matrix.mul_sum, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  rw [smul_add, smul_add, smul_add]
  have hterm2 :
      (1 / (T : ℝ)) • (w • ((∑ t : Fin T, X t) * Xbarᵀ)) = w • (Xbar * Xbarᵀ) := by
    rw [smul_comm, ← Matrix.smul_mul, hsumX]
  have hterm3 :
      (1 / (T : ℝ)) • (w • (Xbar * ∑ t : Fin T, (X t)ᵀ)) = w • (Xbar * Xbarᵀ) := by
    rw [smul_comm, ← Matrix.mul_smul, hsumXt]
  have hterm4 :
      (1 / (T : ℝ)) • ((w * w) • ((T • Xbar) * Xbarᵀ)) = (w * w) • (Xbar * Xbarᵀ) := by
    rw [← Nat.cast_smul_eq_nsmul ℝ T Xbar, Matrix.smul_mul, smul_smul, smul_smul]
    congr 1
    field_simp [hTne]
  rw [hterm2, hterm3, hterm4, add_assoc, add_assoc, ← add_smul, ← add_smul]
  congr 2
  linarith [hw]

/-- **Positive Semidefiniteness of the α-PCA Moment Matrix**:
For `T > 0` and `α ≥ -1`, the α-PCA moment matrix
`(1/T) ∑ t, X_t X_tᵀ + α X̄ X̄ᵀ` is symmetric positive semidefinite. -/
theorem alpha_pca_posSemidef {T m n : ℕ} (hT : 0 < T)
    (X : Fin T → Matrix (Fin m) (Fin n) ℝ) {α : ℝ} (hα : -1 ≤ α) :
    ((1 / (T : ℝ)) • ∑ t : Fin T, X t * (X t)ᵀ +
      α • (sampleMean X * (sampleMean X)ᵀ)).PosSemidef := by
  rw [← alpha_pca_reformulation hT X hα]
  have hcoef : (0 : ℝ) ≤ 1 / (T : ℝ) := by positivity
  refine Matrix.PosSemidef.smul ?_ hcoef
  refine Matrix.posSemidef_sum Finset.univ fun t _ => ?_
  simpa [conjTranspose_eq_transpose_of_trivial] using
    Matrix.posSemidef_self_mul_conjTranspose (alphaAdjusted X α t)

/-- Covariance-plus-mean-outer-product form of the α-PCA moment matrix (`factors.py:200-202`):
`(1/T) ∑ t, (X_t - X̄)(X_t - X̄)ᵀ + (1 + α) X̄ X̄ᵀ = (1/T) ∑ t, X_t X_tᵀ + α X̄ X̄ᵀ`. -/
theorem alpha_pca_covariance_form {T m n : ℕ} (hT : 0 < T)
    (X : Fin T → Matrix (Fin m) (Fin n) ℝ) (α : ℝ) :
    (1 / (T : ℝ)) • ∑ t : Fin T, (X t - sampleMean X) * (X t - sampleMean X)ᵀ +
      (1 + α) • (sampleMean X * (sampleMean X)ᵀ) =
    (1 / (T : ℝ)) • ∑ t : Fin T, X t * (X t)ᵀ + α • (sampleMean X * (sampleMean X)ᵀ) := by
  have hTne : (T : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.pos_iff_ne_zero.mp hT)
  set Xbar : Matrix (Fin m) (Fin n) ℝ := sampleMean X
  have hsumX : (1 / (T : ℝ)) • ∑ t : Fin T, X t = Xbar := rfl
  have hsumXt : (1 / (T : ℝ)) • ∑ t : Fin T, (X t)ᵀ = Xbarᵀ := by
    rw [← transpose_sum, ← transpose_smul]
    rfl
  have hexpand : ∀ t : Fin T,
      (X t - Xbar) * (X t - Xbar)ᵀ =
      X t * (X t)ᵀ - X t * Xbarᵀ - Xbar * (X t)ᵀ + Xbar * Xbarᵀ := by
    intro t
    rw [transpose_sub, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub]
    abel
  simp_rw [hexpand, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Matrix.sum_mul,
    ← Matrix.mul_sum, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  rw [smul_add, smul_sub, smul_sub, ← Matrix.smul_mul, hsumX, ← Matrix.mul_smul, hsumXt,
    ← Nat.cast_smul_eq_nsmul ℝ T Xbar, Matrix.smul_mul, smul_smul]
  have h1 : (1 / (T : ℝ)) * (T : ℝ) = 1 := by field_simp [hTne]
  rw [h1, one_smul]
  ext i j
  simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
  ring

end AlphaPCA

section DualTimeGramTopup

/-- Primal mode-1 outer-product cross-covariance unfolding (`factors.py:351-360`):
For `past : Fin N → ℝ^{d × c}` and `future : Fin N → ℝ^{d' × c'}`,
`C_{a, (i, b, j)} = (1 / N) ∑_t past(t)_{a,i} * future(t)_{b,j}`. -/
noncomputable def topupPrimalCov {N d c d' c' : ℕ}
    (past : Fin N → Matrix (Fin d) (Fin c) ℝ)
    (future : Fin N → Matrix (Fin d') (Fin c') ℝ) :
    Matrix (Fin d) (Fin c × Fin d' × Fin c') ℝ :=
  fun a p => (1 / (N : ℝ)) * ∑ t : Fin N, past t a p.1 * future t p.2.1 p.2.2

/-- Primal TOPUP moment matrix `M_primal = C * Cᵀ`. -/
noncomputable def topupPrimalMoment {N d c d' c' : ℕ}
    (past : Fin N → Matrix (Fin d) (Fin c) ℝ)
    (future : Fin N → Matrix (Fin d') (Fin c') ℝ) :
    Matrix (Fin d) (Fin d) ℝ :=
  topupPrimalCov past future * (topupPrimalCov past future)ᵀ

/-- Temporal Frobenius Gram matrix `G_{s,t} = ⟨future_s, future_t⟩_F` (`factors.py:333`). -/
def timeGram {N d' c' : ℕ}
    (future : Fin N → Matrix (Fin d') (Fin c') ℝ) :
    Matrix (Fin N) (Fin N) ℝ :=
  fun s t => ∑ b : Fin d', ∑ j : Fin c', future s b j * future t b j

/-- Temporal Frobenius Gram entry equals the matrix trace `tr(future_s * future_tᵀ)`. -/
theorem timeGram_eq_trace {N d' c' : ℕ}
    (future : Fin N → Matrix (Fin d') (Fin c') ℝ) (s t : Fin N) :
    timeGram future s t = Matrix.trace (future s * (future t)ᵀ) := by
  simp only [timeGram, Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]

/-- Dual time-Gram TOPUP moment matrix (`factors.py:333-343`):
`M_dual = (1 / N²) ∑_s ∑_t G_{s,t} • (past_s * past_tᵀ)`. -/
noncomputable def topupDualMoment {N d c d' c' : ℕ}
    (past : Fin N → Matrix (Fin d) (Fin c) ℝ)
    (future : Fin N → Matrix (Fin d') (Fin c') ℝ) :
    Matrix (Fin d) (Fin d) ℝ :=
  (1 / ((N : ℝ) ^ 2)) •
    ∑ s : Fin N, ∑ t : Fin N, timeGram future s t • (past s * (past t)ᵀ)

/-- Weighted-contraction form of `topupDualMoment` directly matching `factors.py:334-342`:
`weighted_s = ∑_t G_{s,t} • past_t`, `M_dual = (1 / N²) ∑_s past_s * weighted_sᵀ`. -/
theorem topupDualMoment_eq_weighted_contraction {N d c d' c' : ℕ}
    (past : Fin N → Matrix (Fin d) (Fin c) ℝ)
    (future : Fin N → Matrix (Fin d') (Fin c') ℝ) :
    topupDualMoment past future =
    (1 / ((N : ℝ) ^ 2)) •
      ∑ s : Fin N, past s * (∑ t : Fin N, timeGram future s t • past t)ᵀ := by
  unfold topupDualMoment
  congr 1
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [transpose_sum, Matrix.mul_sum]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [transpose_smul, Matrix.mul_smul]

/-- **Dual Time-Gram TOPUP Identity**:
The `N × N` time-Gram contraction `topupDualMoment` equals the exact primal
`O(N d² c²)` TOPUP Gram matrix `topupPrimalMoment = C * Cᵀ`. -/
theorem topup_primal_eq_dual {N d c d' c' : ℕ}
    (past : Fin N → Matrix (Fin d) (Fin c) ℝ)
    (future : Fin N → Matrix (Fin d') (Fin c') ℝ) :
    topupPrimalMoment past future = topupDualMoment past future := by
  ext a₁ a₂
  simp only [topupPrimalMoment, topupDualMoment, Matrix.mul_apply, Matrix.transpose_apply,
    Matrix.smul_apply, Matrix.sum_apply, smul_eq_mul, topupPrimalCov, timeGram]
  rw [Fintype.sum_prod_type]
  simp_rw [Fintype.sum_prod_type]
  have hfactor : ∀ (i : Fin c) (b : Fin d') (j : Fin c'),
      ((1 / (N : ℝ)) * ∑ s : Fin N, past s a₁ i * future s b j) *
      ((1 / (N : ℝ)) * ∑ t : Fin N, past t a₂ i * future t b j) =
      (1 / ((N : ℝ) ^ 2)) *
        ∑ s : Fin N, ∑ t : Fin N,
          (future s b j * future t b j) * (past s a₁ i * past t a₂ i) := by
    intro i b j
    calc
      ((1 / (N : ℝ)) * ∑ s : Fin N, past s a₁ i * future s b j) *
          ((1 / (N : ℝ)) * ∑ t : Fin N, past t a₂ i * future t b j)
        = (1 / ((N : ℝ) ^ 2)) *
          ((∑ s : Fin N, past s a₁ i * future s b j) *
            (∑ t : Fin N, past t a₂ i * future t b j)) := by ring
      _ = (1 / ((N : ℝ) ^ 2)) *
          ∑ s : Fin N, ∑ t : Fin N,
            (future s b j * future t b j) * (past s a₁ i * past t a₂ i) := by
        congr 1
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun s _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun t _ => ?_
        ring
  simp_rw [hfactor, ← Finset.mul_sum]
  congr 1
  calc
    ∑ i : Fin c, ∑ b : Fin d', ∑ j : Fin c', ∑ s : Fin N, ∑ t : Fin N,
        (future s b j * future t b j) * (past s a₁ i * past t a₂ i)
      = ∑ i : Fin c, ∑ b : Fin d', ∑ s : Fin N, ∑ j : Fin c', ∑ t : Fin N,
          (future s b j * future t b j) * (past s a₁ i * past t a₂ i) := by
        refine Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => Finset.sum_comm
    _ = ∑ i : Fin c, ∑ b : Fin d', ∑ s : Fin N, ∑ t : Fin N, ∑ j : Fin c',
          (future s b j * future t b j) * (past s a₁ i * past t a₂ i) := by
        refine Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ =>
          Finset.sum_congr rfl fun _ _ => Finset.sum_comm
    _ = ∑ i : Fin c, ∑ s : Fin N, ∑ b : Fin d', ∑ t : Fin N, ∑ j : Fin c',
          (future s b j * future t b j) * (past s a₁ i * past t a₂ i) := by
        refine Finset.sum_congr rfl fun _ _ => Finset.sum_comm
    _ = ∑ i : Fin c, ∑ s : Fin N, ∑ t : Fin N, ∑ b : Fin d', ∑ j : Fin c',
          (future s b j * future t b j) * (past s a₁ i * past t a₂ i) := by
        refine Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => Finset.sum_comm
    _ = ∑ s : Fin N, ∑ i : Fin c, ∑ t : Fin N, ∑ b : Fin d', ∑ j : Fin c',
          (future s b j * future t b j) * (past s a₁ i * past t a₂ i) :=
        Finset.sum_comm
    _ = ∑ s : Fin N, ∑ t : Fin N, ∑ i : Fin c, ∑ b : Fin d', ∑ j : Fin c',
          (future s b j * future t b j) * (past s a₁ i * past t a₂ i) := by
        refine Finset.sum_congr rfl fun _ _ => Finset.sum_comm
    _ = ∑ s : Fin N, ∑ t : Fin N,
          (∑ b : Fin d', ∑ j : Fin c', future s b j * future t b j) *
          (∑ i : Fin c, past s a₁ i * past t a₂ i) := by
        refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun t _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun b _ => ?_
        rw [Finset.sum_mul]

/-- **Positive Semidefiniteness of Dual TOPUP**:
The dual time-Gram moment matrix is positive semidefinite. -/
theorem topup_dual_posSemidef {N d c d' c' : ℕ}
    (past : Fin N → Matrix (Fin d) (Fin c) ℝ)
    (future : Fin N → Matrix (Fin d') (Fin c') ℝ) :
    (topupDualMoment past future).PosSemidef := by
  rw [← topup_primal_eq_dual]
  simpa [topupPrimalMoment, conjTranspose_eq_transpose_of_trivial] using
    Matrix.posSemidef_self_mul_conjTranspose (topupPrimalCov past future)

/-- **Quadratic Form Equivalence of Dual TOPUP**:
`vᵀ M_dual v = vᵀ (C * Cᵀ) v = ∑ p, ((Cᵀ *ᵥ v) p)²`. -/
theorem topup_dual_quadForm {N d c d' c' : ℕ}
    (past : Fin N → Matrix (Fin d) (Fin c) ℝ)
    (future : Fin N → Matrix (Fin d') (Fin c') ℝ)
    (v : Fin d → ℝ) :
    dotProduct v (topupDualMoment past future *ᵥ v) =
    ∑ p : Fin c × Fin d' × Fin c', ((topupPrimalCov past future)ᵀ *ᵥ v) p ^ 2 := by
  rw [← topup_primal_eq_dual]
  unfold topupPrimalMoment
  rw [← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose]
  simp only [dotProduct, sq]

end DualTimeGramTopup

end MaVaTSFormal
