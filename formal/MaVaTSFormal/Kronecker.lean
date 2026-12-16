import Mathlib.LinearAlgebra.Matrix.Kronecker
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic

/-!
# Kronecker, Vectorization, Van Loan Rearrangement, and Bilinear Gauge Symmetry

Formalizes the core algebraic identities for matrix-variate bilinear operators
used across `mavats/autoregression.py`, `mavats/inference.py`, `mavats/marma.py`,
and `mavats/cointegration.py`:

* `vecF`: column-major (`order="F"`) vectorization of an `m × n` real matrix.
* `bilinear_kronecker_identity`: `vecF (A * X * Bᵀ) = (B ⊗ₖ A) *ᵥ vecF X`.
* `rearrange` and `van_loan_rank_one_identity`: Van Loan rearrangement turns
  `B ⊗ₖ A` into the exact rank-1 outer product `vecCol (vecF A) * (vecCol (vecF B))ᵀ`,
  and preserves the Frobenius norm (`rearrange_frobenius_norm_sq`), justifying exact
  recovery of `(A, B)` up to scale via rank-1 SVD in `nearest_kronecker_product`.
* `bilinear_gauge_symmetry` and `kronecker_gauge_symmetry`: invariance under
  reciprocal rescaling `(c • A, c⁻¹ • B)` for `c ≠ 0`.
-/

namespace MaVaTSFormal

open Matrix
open scoped Matrix Kronecker

/-- Column-major (`order="F"`) vectorization of an `m × n` real matrix.
A pair `(j, i) : Fin n × Fin m` indexes column `j` and row `i`. -/
def vecF {m n : ℕ} (X : Matrix (Fin m) (Fin n) ℝ) : Fin n × Fin m → ℝ :=
  fun p => X p.2 p.1

/-- View a vector `v : α → ℝ` as a single-column matrix `α × Fin 1`. -/
def vecCol {α : Type*} (v : α → ℝ) : Matrix α (Fin 1) ℝ :=
  fun i _ => v i

/-- **Bilinear–Kronecker Identity**:
For any `A : ℝ^{p × m}`, `X : ℝ^{m × n}`, and `B : ℝ^{q × n}`,
`vecF (A * X * Bᵀ) = (B ⊗ₖ A) *ᵥ vecF X`. -/
theorem bilinear_kronecker_identity {m n p q : ℕ}
    (A : Matrix (Fin p) (Fin m) ℝ)
    (X : Matrix (Fin m) (Fin n) ℝ)
    (B : Matrix (Fin q) (Fin n) ℝ) :
    vecF (A * X * Bᵀ) = (B ⊗ₖ A) *ᵥ vecF X := by
  ext ⟨j, i⟩
  simp only [vecF, mulVec, dotProduct, Matrix.mul_apply, Matrix.transpose_apply,
    kroneckerMap_apply]
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun l _ => ?_
  ring

/-- **Van Loan Rearrangement** (matching `_rearrange_phi` in `mavats/autoregression.py`):
Maps an `(n × m) × (n × m)` matrix `Φ` (indexed by `(col_out, row_out)` and
`(col_in, row_in)`) to an `(m × m) × (n × n)` matrix whose `(i₂, i₁), (j₂, j₁)`
entry is `Φ (j₁, i₁) (j₂, i₂)`. -/
def rearrange {m n : ℕ}
    (Φ : Matrix (Fin n × Fin m) (Fin n × Fin m) ℝ) :
    Matrix (Fin m × Fin m) (Fin n × Fin n) ℝ :=
  fun p q => Φ (q.2, p.2) (q.1, p.1)

/-- **Van Loan Rank-1 Identity (matrix form)**:
Rearranging `B ⊗ₖ A` yields the exact rank-1 matrix `vecCol (vecF A) * (vecCol (vecF B))ᵀ`. -/
theorem van_loan_rank_one_identity {m n : ℕ}
    (A : Matrix (Fin m) (Fin m) ℝ)
    (B : Matrix (Fin n) (Fin n) ℝ) :
    rearrange (B ⊗ₖ A) = vecCol (vecF A) * (vecCol (vecF B))ᵀ := by
  ext ⟨i₂, i₁⟩ ⟨j₂, j₁⟩
  simp only [rearrange, kroneckerMap_apply, Matrix.mul_apply, vecCol, vecF,
    Matrix.transpose_apply, Finset.univ_unique, Fin.default_eq_zero, Finset.sum_singleton]
  ring

/-- **Van Loan Rank-1 Identity (componentwise form)**:
`(rearrange (B ⊗ₖ A)) (i₂, i₁) (j₂, j₁) = A i₁ i₂ * B j₁ j₂`. -/
theorem van_loan_rank_one_componentwise {m n : ℕ}
    (A : Matrix (Fin m) (Fin m) ℝ)
    (B : Matrix (Fin n) (Fin n) ℝ)
    (i₁ i₂ : Fin m) (j₁ j₂ : Fin n) :
    rearrange (B ⊗ₖ A) (i₂, i₁) (j₂, j₁) = A i₁ i₂ * B j₁ j₂ := by
  simp only [rearrange, kroneckerMap_apply]
  ring

/-- Rearrangement is linear over `ℝ`. -/
theorem rearrange_sub {m n : ℕ}
    (Φ Ψ : Matrix (Fin n × Fin m) (Fin n × Fin m) ℝ) :
    rearrange (Φ - Ψ) = rearrange Φ - rearrange Ψ := by
  ext ⟨i₂, i₁⟩ ⟨j₂, j₁⟩
  rfl

/-- **Frobenius Isometry of Van Loan Rearrangement**:
`‖rearrange Φ‖_F² = ‖Φ‖_F²`, showing that minimizing `‖Φ - B ⊗ₖ A‖_F` is equivalent
to the best rank-1 approximation `‖rearrange Φ - vecF(A) vecF(B)ᵀ‖_F`. -/
theorem rearrange_frobenius_norm_sq {m n : ℕ}
    (Φ : Matrix (Fin n × Fin m) (Fin n × Fin m) ℝ) :
    (∑ p : Fin m × Fin m, ∑ q : Fin n × Fin n, (rearrange Φ p q) ^ 2) =
    (∑ r : Fin n × Fin m, ∑ c : Fin n × Fin m, (Φ r c) ^ 2) := by
  simp only [rearrange, Fintype.sum_prod_type]
  calc
    ∑ i₂ : Fin m, ∑ i₁ : Fin m, ∑ j₂ : Fin n, ∑ j₁ : Fin n, (Φ (j₁, i₁) (j₂, i₂)) ^ 2
      = ∑ i₂ : Fin m, ∑ i₁ : Fin m, ∑ j₁ : Fin n, ∑ j₂ : Fin n, (Φ (j₁, i₁) (j₂, i₂)) ^ 2 := by
        refine Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => Finset.sum_comm
    _ = ∑ i₂ : Fin m, ∑ j₁ : Fin n, ∑ i₁ : Fin m, ∑ j₂ : Fin n, (Φ (j₁, i₁) (j₂, i₂)) ^ 2 := by
        refine Finset.sum_congr rfl fun _ _ => Finset.sum_comm
    _ = ∑ j₁ : Fin n, ∑ i₂ : Fin m, ∑ i₁ : Fin m, ∑ j₂ : Fin n, (Φ (j₁, i₁) (j₂, i₂)) ^ 2 :=
        Finset.sum_comm
    _ = ∑ j₁ : Fin n, ∑ i₁ : Fin m, ∑ i₂ : Fin m, ∑ j₂ : Fin n, (Φ (j₁, i₁) (j₂, i₂)) ^ 2 := by
        refine Finset.sum_congr rfl fun _ _ => Finset.sum_comm
    _ = ∑ j₁ : Fin n, ∑ i₁ : Fin m, ∑ j₂ : Fin n, ∑ i₂ : Fin m, (Φ (j₁, i₁) (j₂, i₂)) ^ 2 := by
        refine Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => Finset.sum_comm

/-- **Bilinear Gauge Symmetry**:
For any nonzero `c : ℝ`, `(c • A) * X * (c⁻¹ • B)ᵀ = A * X * Bᵀ`. -/
theorem bilinear_gauge_symmetry {m n p q : ℕ}
    (A : Matrix (Fin p) (Fin m) ℝ)
    (X : Matrix (Fin m) (Fin n) ℝ)
    (B : Matrix (Fin q) (Fin n) ℝ)
    {c : ℝ} (hc : c ≠ 0) :
    (c • A) * X * (c⁻¹ • B)ᵀ = A * X * Bᵀ := by
  rw [transpose_smul, Matrix.smul_mul, Matrix.smul_mul, Matrix.mul_smul, smul_smul,
    mul_inv_cancel₀ hc, one_smul]

/-- **Kronecker Gauge Symmetry**:
For any nonzero `c : ℝ`, `(c • Sr) ⊗ₖ (c⁻¹ • Sc) = Sr ⊗ₖ Sc`. -/
theorem kronecker_gauge_symmetry {m n p q : ℕ}
    (Sr : Matrix (Fin m) (Fin n) ℝ)
    (Sc : Matrix (Fin p) (Fin q) ℝ)
    {c : ℝ} (hc : c ≠ 0) :
    (c • Sr) ⊗ₖ (c⁻¹ • Sc) = Sr ⊗ₖ Sc := by
  ext ⟨i₁, i₂⟩ ⟨j₁, j₂⟩
  simp only [kroneckerMap_apply, Matrix.smul_apply, smul_eq_mul]
  calc
    c * Sr i₁ j₁ * (c⁻¹ * Sc i₂ j₂) = (c * c⁻¹) * (Sr i₁ j₁ * Sc i₂ j₂) := by ring
    _ = Sr i₁ j₁ * Sc i₂ j₂ := by rw [mul_inv_cancel₀ hc, one_mul]

end MaVaTSFormal
