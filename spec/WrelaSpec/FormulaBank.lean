/-
  WrelaSpec.FormulaBank — Phase 28 Per-Block Programmatic Formula Compression
  (`FormulaBank`), Dual-Space `O(N log N)` WHT & Factored Tensor-Train Execution,
  Recursive Lobe Meta-Formulas, Awake-to-Sleep `RobustnessCert` Distillation,
  and Zero-SSD Speculative Bypass (`DefectM`).

  Pure integer / `BitVec` / `Int` / `Nat` arithmetic ONLY — zero `Float`,
  zero `sorry`, zero TCB growth.
-/
import WrelaSpec.DefectCore

namespace WrelaSpec

/-! ## 1. Pure Integer Vector / Matrix Primitives & Exact Finite-Sum Algebra -/

/-- Exact finite sum of `Int` list (structurally recursive for clean linearity proofs). -/
def fbSumInt : List Int → Int
  | [] => 0
  | x :: xs => x + fbSumInt xs

theorem fbSumInt_nil : fbSumInt [] = 0 := rfl

theorem fbSumInt_cons (x : Int) (xs : List Int) : fbSumInt (x :: xs) = x + fbSumInt xs := rfl

theorem fbSumInt_append (xs ys : List Int) : fbSumInt (xs ++ ys) = fbSumInt xs + fbSumInt ys := by
  induction xs with
  | nil => simp [fbSumInt]
  | cons x rest ih =>
      simp only [List.cons_append, fbSumInt, ih, Int.add_assoc]

theorem fbSumInt_map_zero {α : Type} (xs : List α) : fbSumInt (xs.map (fun _ => (0 : Int))) = 0 := by
  induction xs with
  | nil => rfl
  | cons _ rest ih => simp [fbSumInt, ih]

theorem fbSumInt_map_add {α : Type} (xs : List α) (f g : α → Int) :
    fbSumInt (xs.map (fun a => f a + g a)) = fbSumInt (xs.map f) + fbSumInt (xs.map g) := by
  induction xs with
  | nil => simp [fbSumInt]
  | cons a rest ih =>
      simp only [List.map_cons, fbSumInt, ih]
      omega

theorem fbSumInt_map_sub {α : Type} (xs : List α) (f g : α → Int) :
    fbSumInt (xs.map (fun a => f a - g a)) = fbSumInt (xs.map f) - fbSumInt (xs.map g) := by
  induction xs with
  | nil => simp [fbSumInt]
  | cons a rest ih =>
      simp only [List.map_cons, fbSumInt, ih]
      omega

theorem fbSumInt_map_mul_left {α : Type} (xs : List α) (c : Int) (f : α → Int) :
    fbSumInt (xs.map (fun a => c * f a)) = c * fbSumInt (xs.map f) := by
  induction xs with
  | nil => simp [fbSumInt]
  | cons a rest ih =>
      simp only [List.map_cons, fbSumInt, ih, Int.mul_add]

theorem fbSumInt_map_mul_right {α : Type} (xs : List α) (f : α → Int) (c : Int) :
    fbSumInt (xs.map (fun a => f a * c)) = fbSumInt (xs.map f) * c := by
  induction xs with
  | nil => simp [fbSumInt]
  | cons a rest ih =>
      simp only [List.map_cons, fbSumInt, ih, Int.add_mul]

theorem fbSumInt_swap {α β : Type} (xs : List α) (ys : List β) (f : α → β → Int) :
    fbSumInt (xs.map (fun a => fbSumInt (ys.map (fun b => f a b)))) =
    fbSumInt (ys.map (fun b => fbSumInt (xs.map (fun a => f a b)))) := by
  induction xs with
  | nil => simp [fbSumInt, fbSumInt_map_zero]
  | cons a rest ih =>
      simp only [List.map_cons, fbSumInt, ih]
      rw [← fbSumInt_map_add]

theorem fbSumInt_map_congr {α : Type} (xs : List α) (f g : α → Int)
    (h : ∀ a ∈ xs, f a = g a) :
    fbSumInt (xs.map f) = fbSumInt (xs.map g) := by
  induction xs with
  | nil => rfl
  | cons a rest ih =>
      simp only [List.map_cons, fbSumInt]
      rw [h a (List.mem_cons_self), ih (fun b hb => h b (List.mem_cons_of_mem a hb))]

/-- Dense integer vector represented as `List Int`. -/
abbrev IntVec := List Int

/-- Safe indexed read into an `IntVec` (returns `0` if out of bounds). -/
def vecAt (v : IntVec) (i : Nat) : Int :=
  v.getD i 0

/-- Dense integer matrix (`rows × cols`) represented as row-major `List (List Int)`. -/
structure BlockMatrix where
  rows : Nat
  cols : Nat
  entry : Nat → Nat → Int

/-- Dense matrix-vector product `y = M * x` over `Int` (`y_i = Σ_{j < cols} M(i, j) * x_j`). -/
def matmulInt (m : BlockMatrix) (x : IntVec) : IntVec :=
  (List.range m.rows).map fun i =>
    fbSumInt ((List.range m.cols).map fun j => m.entry i j * vecAt x j)

/-! ## 2. Sparse 2D Walsh-Hadamard Formulas & Dual-Space `O(N log N)` Execution -/

/-- Bitwise parity of the low `bits` bits of `n` (`true` iff odd popcount). -/
def popParityAux : Nat → Nat → Bool
  | 0, _ => false
  | k + 1, n => xor (n % 2 == 1) (popParityAux k (n / 2))

/-- 16-bit inner-product parity `<a, b> mod 2` for Walsh-Hadamard basis functions. -/
def whtParity (a b : Nat) : Bool :=
  popParityAux 16 (a &&& b)

/-- Walsh-Hadamard sign `(-1)^(<a, b> mod 2) ∈ {-1, +1}`. -/
def whtSign (a b : Nat) : Int :=
  if whtParity a b then -1 else 1

/-- 2D Walsh-Hadamard sign `(-1)^(<u, i> ^ <v, j>)` equals `whtSign u i * whtSign v j`. -/
theorem whtSign_2d_factor (u i v j : Nat) :
    (if xor (whtParity u i) (whtParity v j) then (-1 : Int) else 1) =
      whtSign u i * whtSign v j := by
  unfold whtSign
  cases whtParity u i <;> cases whtParity v j <;> decide

/-- One sparse 2D Walsh-Hadamard spectral term `coeff * (-1)^(<u, i> ^ <v, j>)`. -/
structure WhtTerm where
  u : Nat
  v : Nat
  coeff : Int
  deriving Repr, DecidableEq, BEq

/-- Sparse 2D Walsh-Hadamard formula for an `rows × cols` cortical block (`k ≤ 64` terms). -/
structure WhtFormula where
  rows : Nat
  cols : Nat
  terms : List WhtTerm
  deriving Repr, DecidableEq, BEq

/-- Expand a sparse `WhtFormula` into its dense `rows × cols` integer `BlockMatrix`. -/
def expandWht (f : WhtFormula) : BlockMatrix :=
  { rows := f.rows
    cols := f.cols
    entry := fun i j =>
      fbSumInt (f.terms.map fun t =>
        t.coeff * (if xor (whtParity t.u i) (whtParity t.v j) then (-1 : Int) else 1)) }

/-- 1D Walsh-Hadamard spectral component `(WHT(x))[v] = Σ_{j < cols} (-1)^<v, j> * x_j`.
    In `AuditWGSL` / Rust runtime, all `v` are computed simultaneously in one `O(N log N)` butterfly. -/
def wht1dAt (cols : Nat) (x : IntVec) (v : Nat) : Int :=
  fbSumInt ((List.range cols).map fun j => whtSign v j * vecAt x j)

/-- Dual-space `O(N log N + k * N)` evaluation of a sparse `WhtFormula` on input vector `x`
    WITHOUT expanding the dense `rows × cols` matrix:
    1. Forward WHT projection `p_m = (WHT(x))[v_m]` for each of the `k` sparse terms,
    2. Scale by `c_m` and inverse-WHT accumulate `y_i = Σ_m c_m * (-1)^<u_m, i> * p_m`. -/
def evalWhtDual (f : WhtFormula) (x : IntVec) : IntVec :=
  let proj := f.terms.map fun t => (t.u, t.coeff * wht1dAt f.cols x t.v)
  (List.range f.rows).map fun i =>
    fbSumInt (proj.map fun tu => tu.2 * whtSign tu.1 i)

/-- **Phase 28 Theorem 1 (`wht_dual_eval_exact`)**:
    Dual-space `O(N log N)` WHT evaluation equals dense matrix-vector multiplication
    `matmulInt (expandWht f) x` bit-for-bit for EVERY `WhtFormula` and EVERY input vector `x`! -/
theorem wht_dual_eval_exact (f : WhtFormula) (x : IntVec) :
    evalWhtDual f x = matmulInt (expandWht f) x := by
  unfold evalWhtDual matmulInt expandWht
  apply List.map_congr_left
  intro i _
  dsimp only
  rw [List.map_map]
  have hL :
      fbSumInt (f.terms.map fun t => t.coeff * wht1dAt f.cols x t.v * whtSign t.u i) =
      fbSumInt (f.terms.map fun t =>
        fbSumInt ((List.range f.cols).map fun j =>
          t.coeff * (whtSign t.u i * whtSign t.v j) * vecAt x j)) := by
    apply fbSumInt_map_congr
    intro t _
    unfold wht1dAt
    rw [← fbSumInt_map_mul_left (List.range f.cols) t.coeff,
        ← fbSumInt_map_mul_right (List.range f.cols) _ (whtSign t.u i)]
    apply fbSumInt_map_congr
    intro j _
    -- Pure Int ring rearrangement: `c * (sv * xj) * su = c * (su * sv) * xj`
    have h1 : t.coeff * (whtSign t.v j * vecAt x j) * whtSign t.u i =
        t.coeff * (whtSign t.u i * whtSign t.v j) * vecAt x j := by
      calc t.coeff * (whtSign t.v j * vecAt x j) * whtSign t.u i
          = t.coeff * ((whtSign t.v j * vecAt x j) * whtSign t.u i) := by rw [Int.mul_assoc]
        _ = t.coeff * (whtSign t.u i * (whtSign t.v j * vecAt x j)) := by rw [Int.mul_comm (whtSign t.v j * vecAt x j)]
        _ = t.coeff * ((whtSign t.u i * whtSign t.v j) * vecAt x j) := by rw [← Int.mul_assoc (whtSign t.u i)]
        _ = t.coeff * (whtSign t.u i * whtSign t.v j) * vecAt x j := by rw [← Int.mul_assoc]
    exact h1
  dsimp only [Function.comp_def]
  rw [hL, fbSumInt_swap]
  apply fbSumInt_map_congr
  intro j _
  rw [← fbSumInt_map_mul_right f.terms _ (vecAt x j)]
  apply fbSumInt_map_congr
  intro t _
  rw [whtSign_2d_factor t.u i t.v j]

/-! ## 3. Exact Integer Tensor-Train (TT) Factored Execution -/

/-- Exact integer 3-core Tensor-Train factorization of a `rows × cols` matrix:
    `M(i, j) = Σ_{r1 < rank1} Σ_{r2 < rank2} U(i, r1) * G(r1, r2) * V(r2, j)`. -/
structure TtFormula where
  rows : Nat
  cols : Nat
  rank1 : Nat
  rank2 : Nat
  uCore : Nat → Nat → Int
  gCore : Nat → Nat → Int
  vCore : Nat → Nat → Int

/-- Expand a 3-core integer `TtFormula` into its dense `rows × cols` `BlockMatrix`. -/
def expandTt (f : TtFormula) : BlockMatrix :=
  { rows := f.rows
    cols := f.cols
    entry := fun i j =>
      fbSumInt ((List.range f.rank1).map fun r1 =>
        fbSumInt ((List.range f.rank2).map fun r2 =>
          f.uCore i r1 * f.gCore r1 r2 * f.vCore r2 j)) }

/-- Factored `O((rows + cols) * r + r^2)` Tensor-Train contraction `U * (G * (V * x))`
    WITHOUT expanding the dense `rows × cols` matrix. -/
def evalTtFactored (f : TtFormula) (x : IntVec) : IntVec :=
  let vx := fun r2 => fbSumInt ((List.range f.cols).map fun j => f.vCore r2 j * vecAt x j)
  let gvx := fun r1 => fbSumInt ((List.range f.rank2).map fun r2 => f.gCore r1 r2 * vx r2)
  (List.range f.rows).map fun i =>
    fbSumInt ((List.range f.rank1).map fun r1 => f.uCore i r1 * gvx r1)

/-- **Phase 28 Theorem 2 (`tt_factored_eval_exact`)**:
    Contracted 3-core integer Tensor-Train evaluation equals dense expanded matrix-vector
    multiplication `matmulInt (expandTt f) x` bit-for-bit for EVERY `TtFormula` and `x`! -/
theorem tt_factored_eval_exact (f : TtFormula) (x : IntVec) :
    evalTtFactored f x = matmulInt (expandTt f) x := by
  unfold evalTtFactored matmulInt expandTt
  apply List.map_congr_left
  intro i _
  dsimp only
  have h1 :
      fbSumInt ((List.range f.rank1).map fun r1 =>
        f.uCore i r1 * fbSumInt ((List.range f.rank2).map fun r2 =>
          f.gCore r1 r2 * fbSumInt ((List.range f.cols).map fun j => f.vCore r2 j * vecAt x j))) =
      fbSumInt ((List.range f.rank1).map fun r1 =>
        fbSumInt ((List.range f.cols).map fun j =>
          fbSumInt ((List.range f.rank2).map fun r2 =>
            f.uCore i r1 * f.gCore r1 r2 * f.vCore r2 j * vecAt x j))) := by
    apply fbSumInt_map_congr
    intro r1 _
    rw [← fbSumInt_map_mul_left (List.range f.rank2) (f.uCore i r1)]
    have hInner :
        fbSumInt ((List.range f.rank2).map fun r2 =>
          f.uCore i r1 * (f.gCore r1 r2 * fbSumInt ((List.range f.cols).map fun j => f.vCore r2 j * vecAt x j))) =
        fbSumInt ((List.range f.rank2).map fun r2 =>
          fbSumInt ((List.range f.cols).map fun j =>
            f.uCore i r1 * f.gCore r1 r2 * f.vCore r2 j * vecAt x j)) := by
      apply fbSumInt_map_congr
      intro r2 _
      rw [← Int.mul_assoc (f.uCore i r1) (f.gCore r1 r2),
          ← fbSumInt_map_mul_left (List.range f.cols) (f.uCore i r1 * f.gCore r1 r2)]
      apply fbSumInt_map_congr
      intro j _
      rw [← Int.mul_assoc]
    rw [hInner, fbSumInt_swap]
  rw [h1, fbSumInt_swap]
  apply fbSumInt_map_congr
  intro j _
  rw [← fbSumInt_map_mul_right (List.range f.rank1) _ (vecAt x j)]
  apply fbSumInt_map_congr
  intro r1 _
  rw [← fbSumInt_map_mul_right (List.range f.rank2) _ (vecAt x j)]

/-! ## 4. Formula-Plus-Residual Lossless Representation & `FormulaSlab` -/

/-- One sparse residual exception `(row, col, delta)`. -/
structure SparseEntry where
  row : Nat
  col : Nat
  val : Int
  deriving Repr, DecidableEq, BEq

/-- Sparse exception list `R_block` (encoded in Rust/WGSL via Elias-Fano + 32-way tANS). -/
abbrev SparseResidual := List SparseEntry

/-- Exact bitwise-XOR residual entry for `BitVec 32` lossless weight reconstruction (`W = P ^ R`). -/
structure XorBlockMatrix where
  rows : Nat
  cols : Nat
  entry : Nat → Nat → BitVec 32

/-- Compute exact bitwise XOR residual `R(i, j) = W(i, j) ^^^ P(i, j)`. -/
def fitXorResidual (p w : XorBlockMatrix) : XorBlockMatrix :=
  { rows := w.rows, cols := w.cols, entry := fun i j => w.entry i j ^^^ p.entry i j }

/-- Reconstruct weights from formula plus XOR residual: `P(i, j) ^^^ R(i, j)`. -/
def reconstructXor (p r : XorBlockMatrix) : XorBlockMatrix :=
  { rows := r.rows, cols := r.cols, entry := fun i j => p.entry i j ^^^ r.entry i j }

/-- Complete per-block `FormulaSlab`: sparse WHT formula + integer TT formula + sparse residual. -/
structure FormulaSlab where
  rows : Nat
  cols : Nat
  wht : WhtFormula
  tt : Option TtFormula
  residual : SparseResidual

/-- Expanded dense matrix of the formula component `P_block = expandWht + expandTt` alone. -/
def expandFormulaOnly (slab : FormulaSlab) : BlockMatrix :=
  { rows := slab.rows
    cols := slab.cols
    entry := fun i j =>
      (expandWht slab.wht).entry i j +
      match slab.tt with
      | some t => (expandTt t).entry i j
      | none => 0 }

/-- Sparse matrix-vector product of `R_block` at row `i`. -/
def evalResidualRow (res : SparseResidual) (i : Nat) (x : IntVec) : Int :=
  fbSumInt (res.map fun e => if e.row == i then e.val * vecAt x e.col else 0)

/-- Evaluate ONLY the programmatic formula component `P_block * x` in dual/factored space
    (ZERO SSD / OPFS residual reads!). -/
def evalFormulaOnly (slab : FormulaSlab) (x : IntVec) : IntVec :=
  let yWht := evalWhtDual slab.wht x
  match slab.tt with
  | none => yWht
  | some t =>
      let yTt := evalTtFactored t x
      (List.range slab.rows).map fun i => vecAt yWht i + vecAt yTt i

/-- Evaluate full `FormulaSlab` in dual space: `(P_block * x) + (R_block * x)`. -/
def evalFormulaDual (slab : FormulaSlab) (x : IntVec) : IntVec :=
  let yP := evalFormulaOnly slab x
  (List.range slab.rows).map fun i => vecAt yP i + evalResidualRow slab.residual i x

/-- Construct the exact sparse additive residual list `R = W - P` over `rows × cols`. -/
def fitExactResidual (p w : BlockMatrix) : SparseResidual :=
  (List.range w.rows).flatMap fun i =>
    (List.range w.cols).filterMap fun j =>
      let d := w.entry i j - p.entry i j
      if d == 0 then none else some { row := i, col := j, val := d }

/-- Build a guaranteed-lossless `FormulaSlab` fitting target dense matrix `w` on top of
    any programmatic formula `(wht, tt)`. -/
def fitExactSlab (wht : WhtFormula) (tt : Option TtFormula) (w : BlockMatrix) : FormulaSlab :=
  let base : FormulaSlab := { rows := w.rows, cols := w.cols, wht := wht, tt := tt, residual := [] }
  { base with residual := fitExactResidual (expandFormulaOnly base) w }

private theorem vecAt_map_range (n : Nat) (f : Nat → Int) (i : Nat) (hi : i < n) :
    vecAt ((List.range n).map f) i = f i := by
  unfold vecAt
  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hi]
  rfl

private theorem evalResidualRow_append (r1 r2 : SparseResidual) (i : Nat) (x : IntVec) :
    evalResidualRow (r1 ++ r2) i x = evalResidualRow r1 i x + evalResidualRow r2 i x := by
  unfold evalResidualRow
  rw [List.map_append, fbSumInt_append]

private theorem evalResidualRow_filterMap_cols (i r : Nat) (cols : List Nat)
    (p w : BlockMatrix) (x : IntVec) :
    evalResidualRow
      (cols.filterMap fun j =>
        let d := w.entry r j - p.entry r j
        if d == 0 then none else some { row := r, col := j, val := d })
      i x =
    if r == i then fbSumInt (cols.map fun j => (w.entry r j - p.entry r j) * vecAt x j) else 0 := by
  induction cols with
  | nil =>
      by_cases hr : (r == i) = true <;> simp [evalResidualRow, fbSumInt, hr]
  | cons j rest ih =>
      simp only [List.filterMap_cons, List.map_cons]
      by_cases hd : (w.entry r j - p.entry r j == 0) = true
      · have hzero : w.entry r j - p.entry r j = 0 := by simpa using hd
        simp only [hd, ↓reduceIte]
        rw [ih, hzero]
        by_cases hri : (r == i) = true
        · simp [hri, fbSumInt]
        · simp [hri]
      · have hdf : (w.entry r j - p.entry r j == 0) = false := Bool.eq_false_iff.mpr hd
        simp only [hdf, Bool.false_eq_true, ↓reduceIte]
        have hstep :
            evalResidualRow
              (SparseEntry.mk r j (w.entry r j - p.entry r j) ::
                rest.filterMap (fun j =>
                  let d := w.entry r j - p.entry r j
                  if d == 0 then none else some (SparseEntry.mk r j d))) i x =
            (if r == i then (w.entry r j - p.entry r j) * vecAt x j else 0) +
            evalResidualRow
              (rest.filterMap fun j =>
                let d := w.entry r j - p.entry r j
                if d == 0 then none else some (SparseEntry.mk r j d)) i x := rfl
        rw [hstep, ih]
        by_cases hri : (r == i) = true
        · simp [hri, fbSumInt]
        · simp [hri]

private theorem evalResidualRow_flatMap_rows (rows : List Nat) (i cols : Nat)
    (p w : BlockMatrix) (x : IntVec) (hnodup : rows.Nodup) :
    evalResidualRow
      (rows.flatMap fun r =>
        (List.range cols).filterMap fun j =>
          let d := w.entry r j - p.entry r j
          if d == 0 then none else some { row := r, col := j, val := d })
      i x =
    if i ∈ rows then fbSumInt ((List.range cols).map fun j => (w.entry i j - p.entry i j) * vecAt x j) else 0 := by
  induction rows with
  | nil => simp [evalResidualRow, fbSumInt]
  | cons r rest ih =>
      rw [List.nodup_cons] at hnodup
      rw [List.flatMap_cons, evalResidualRow_append, evalResidualRow_filterMap_cols, ih hnodup.2]
      by_cases hri : r = i
      · subst hri
        have hnot : r ∉ rest := hnodup.1
        simp [hnot]
      · have hbf : (r == i) = false := beq_false_of_ne hri
        have hne : i ≠ r := Ne.symm hri
        simp [hbf, hne]

/-- **Phase 28 Theorem 3 (`formula_plus_residual_lossless`)**:
    1. Exact bitwise-XOR lossless weight reconstruction: for ALL `BitVec 32` weight blocks
       `w` and formula approximations `p`, `reconstructXor p (fitXorResidual p w) = w`.
    2. Exact dual-space matrix-vector product: for ANY dense weight matrix `w` and ANY
       `WhtFormula`/`TtFormula` basis with matching dimensions,
       `evalFormulaDual (fitExactSlab wht tt w) x = matmulInt w x` bit-for-bit! -/
theorem formula_plus_residual_lossless
    (pXor wXor : XorBlockMatrix)
    (wht : WhtFormula) (tt : Option TtFormula) (w : BlockMatrix) (x : IntVec)
    (hwhtR : wht.rows = w.rows) (hwhtC : wht.cols = w.cols)
    (htt : ∀ t, tt = some t → t.rows = w.rows ∧ t.cols = w.cols) :
    (∀ i j, (reconstructXor pXor (fitXorResidual pXor wXor)).entry i j = wXor.entry i j) ∧
    evalFormulaDual (fitExactSlab wht tt w) x = matmulInt w x := by
  constructor
  · intro i j
    simp only [reconstructXor, fitXorResidual]
    rw [BitVec.xor_comm (wXor.entry i j), ← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]
  · unfold evalFormulaDual fitExactSlab evalFormulaOnly fitExactResidual matmulInt
    apply List.map_congr_left
    intro i hi
    have hiLt : i < w.rows := List.mem_range.mp hi
    dsimp only
    rw [evalResidualRow_flatMap_rows (List.range w.rows) i w.cols _ w x List.nodup_range]
    simp only [hi, ↓reduceIte]
    rw [wht_dual_eval_exact wht x]
    cases tt with
    | none =>
        dsimp only
        have hWhtI : vecAt (matmulInt (expandWht wht) x) i =
            fbSumInt ((List.range w.cols).map fun j => (expandWht wht).entry i j * vecAt x j) := by
          unfold matmulInt expandWht
          dsimp only
          rw [hwhtR, hwhtC, vecAt_map_range w.rows _ i hiLt]
        rw [hWhtI]
        rw [← fbSumInt_map_add]
        apply fbSumInt_map_congr
        intro j _
        simp only [expandFormulaOnly, Int.add_zero, Int.sub_mul]
        omega
    | some t =>
        dsimp only
        obtain ⟨htR, htC⟩ := htt t rfl
        rw [tt_factored_eval_exact t x]
        have hBaseI : vecAt ((List.range w.rows).map fun k =>
            vecAt (matmulInt (expandWht wht) x) k + vecAt (matmulInt (expandTt t) x) k) i =
            fbSumInt ((List.range w.cols).map fun j =>
              ((expandWht wht).entry i j + (expandTt t).entry i j) * vecAt x j) := by
          rw [vecAt_map_range w.rows _ i hiLt]
          have hW : vecAt (matmulInt (expandWht wht) x) i =
              fbSumInt ((List.range w.cols).map fun j => (expandWht wht).entry i j * vecAt x j) := by
            unfold matmulInt expandWht; dsimp only; rw [hwhtR, hwhtC, vecAt_map_range w.rows _ i hiLt]
          have hT : vecAt (matmulInt (expandTt t) x) i =
              fbSumInt ((List.range w.cols).map fun j => (expandTt t).entry i j * vecAt x j) := by
            unfold matmulInt expandTt; dsimp only; rw [htR, htC, vecAt_map_range w.rows _ i hiLt]
          rw [hW, hT, ← fbSumInt_map_add]
          apply fbSumInt_map_congr; intro j _; rw [Int.add_mul]
        rw [hBaseI, ← fbSumInt_map_add]
        apply fbSumInt_map_congr
        intro j _
        simp only [expandFormulaOnly, Int.sub_mul]
        omega

/-! ## 5. Recursive Lobe Meta-Formulas (`lobe_meta_decode_exact`) -/

/-- Shared lobe-level spectral template `M_lobe` capturing common `(u, v)` basis coordinates
    and baseline coefficients across a neighborhood of cortical blocks. -/
structure LobeMetaFormula where
  rows : Nat
  cols : Nat
  baseTerms : List WhtTerm
  deriving Repr, DecidableEq, BEq

/-- Compact per-block delta relative to `LobeMetaFormula`:
    coefficient offsets on the shared lobe basis + optional block-specific extra terms. -/
structure BlockFormulaDelta where
  coeffDeltas : List Int
  extraTerms : List WhtTerm
  deriving Repr, DecidableEq, BEq

/-- Encode a block `WhtFormula` as a compact delta relative to lobe template `meta`. -/
def encodeLobeBlockDelta (metaF : LobeMetaFormula) (blk : WhtFormula) : BlockFormulaDelta :=
  let shared := List.zipWith (fun b m => b.coeff - m.coeff) blk.terms metaF.baseTerms
  let extra := blk.terms.drop metaF.baseTerms.length
  { coeffDeltas := shared, extraTerms := extra }

/-- Decode a block `WhtFormula` from `meta` plus its compact per-block `delta`. -/
def decodeLobeBlock (metaF : LobeMetaFormula) (delta : BlockFormulaDelta) : WhtFormula :=
  let shared := List.zipWith (fun m d => { m with coeff := m.coeff + d }) metaF.baseTerms delta.coeffDeltas
  { rows := metaF.rows
    cols := metaF.cols
    terms := shared ++ delta.extraTerms }

private theorem zipWith_reconstruct_terms :
    ∀ (ms bs : List WhtTerm),
      (∀ i (hm : i < ms.length) (hb : i < bs.length), ms[i].u = bs[i].u ∧ ms[i].v = bs[i].v) →
      ms.length ≤ bs.length →
      List.zipWith (fun m d => { m with coeff := m.coeff + d }) ms
        (List.zipWith (fun b m => b.coeff - m.coeff) bs ms) ++ bs.drop ms.length = bs
  | [], bs, _, _ => by simp
  | m :: ms, [], _, hlen => by simp at hlen
  | m :: ms, b :: bs, hcoord, hlen => by
      have h0 := hcoord 0 (by simp) (by simp)
      simp only [List.getElem_cons_zero] at h0
      have hmEq : { m with coeff := m.coeff + (b.coeff - m.coeff) } = b := by
        cases m; cases b
        simp only at h0
        simp only [h0.1, h0.2, WhtTerm.mk.injEq, true_and]
        omega
      simp only [List.zipWith_cons_cons, List.cons_append, hmEq]
      congr 1
      apply zipWith_reconstruct_terms ms bs
      · intro i hm hb
        have hi := hcoord (i + 1) (Nat.succ_lt_succ hm) (Nat.succ_lt_succ hb)
        simpa using hi
      · exact Nat.le_of_succ_le_succ hlen

/-- **Phase 28 Theorem 4 (`lobe_meta_decode_exact`)**:
    Reconstructing a block `WhtFormula` from lobe meta-formula `M_lobe` plus its
    compact delta (`encodeLobeBlockDelta`) matches the standalone block formula bit-for-bit! -/
theorem lobe_meta_decode_exact (metaF : LobeMetaFormula) (blk : WhtFormula)
    (hR : blk.rows = metaF.rows) (hC : blk.cols = metaF.cols)
    (hLen : metaF.baseTerms.length ≤ blk.terms.length)
    (hCoords : ∀ i (hm : i < metaF.baseTerms.length) (hb : i < blk.terms.length),
      metaF.baseTerms[i].u = blk.terms[i].u ∧ metaF.baseTerms[i].v = blk.terms[i].v) :
    decodeLobeBlock metaF (encodeLobeBlockDelta metaF blk) = blk := by
  unfold decodeLobeBlock encodeLobeBlockDelta
  cases blk
  simp only at hR hC hLen hCoords
  subst hR; subst hC
  simp only [WhtFormula.mk.injEq, true_and]
  exact zipWith_reconstruct_terms metaF.baseTerms _ hCoords hLen

/-! ## 6. Awake-to-Sleep `RobustnessCert` Distillation & Zero-SSD Bypass (`DefectM`) -/

/-- Exact integer L1 norm of all residual entries dropped on row `i` (pure `Nat` arithmetic). -/
def rowResidualL1 (res : SparseResidual) (i : Nat) : Nat :=
  (res.map fun e => if e.row == i then e.val.natAbs else 0).foldl (· + ·) 0

/-- Decidable certificate that pruning `dropped` residual entries from `orig` keeps
    EVERY output coordinate perturbation `|y'_i - y_i| ≤ margin` for every input `x`
    with `∀ j, (vecAt x j).natAbs ≤ xMaxAbs`! -/
def checkSleepDistillCert (rows : Nat) (dropped : SparseResidual)
    (xMaxAbs margin : Nat) : Bool :=
  (List.range rows).all fun i => decide (rowResidualL1 dropped i * xMaxAbs ≤ margin)

/-- Pruned residual list keeping entries NOT in `dropped` (represented cleanly by splitting
    `orig.residual = kept ++ dropped`). -/
def pruneSlab (orig : FormulaSlab) (kept : SparseResidual) : FormulaSlab :=
  { orig with residual := kept }

private theorem foldl_add_eq_fbSumInt_natAbs (xs : List Nat) (acc : Nat) :
    xs.foldl (· + ·) acc = acc + xs.foldl (· + ·) 0 := by
  induction xs generalizing acc with
  | nil => simp
  | cons a rest ih =>
      simp only [List.foldl_cons, Nat.zero_add]
      rw [ih (acc + a), ih a, Nat.add_assoc]

private theorem evalResidualRow_abs_le (res : SparseResidual) (i : Nat) (x : IntVec) (xMax : Nat)
    (hx : ∀ j, (vecAt x j).natAbs ≤ xMax) :
    (evalResidualRow res i x).natAbs ≤ rowResidualL1 res i * xMax := by
  induction res with
  | nil => simp [evalResidualRow, rowResidualL1, fbSumInt]
  | cons e rest ih =>
      unfold evalResidualRow rowResidualL1
      simp only [List.map_cons, fbSumInt, List.foldl_cons, Nat.zero_add]
      rw [foldl_add_eq_fbSumInt_natAbs]
      have hRest : (evalResidualRow rest i x).natAbs ≤ rowResidualL1 rest i * xMax := ih
      unfold evalResidualRow rowResidualL1 at hRest
      by_cases he : (e.row == i) = true
      · simp only [he, ↓reduceIte]
        have hTerm : (e.val * vecAt x e.col).natAbs ≤ e.val.natAbs * xMax := by
          rw [Int.natAbs_mul]
          exact Nat.mul_le_mul_left e.val.natAbs (hx e.col)
        have hTri : (e.val * vecAt x e.col + fbSumInt (rest.map fun e => if (e.row == i) = true then e.val * vecAt x e.col else 0)).natAbs ≤
            (e.val * vecAt x e.col).natAbs + (fbSumInt (rest.map fun e => if (e.row == i) = true then e.val * vecAt x e.col else 0)).natAbs :=
          Int.natAbs_add_le _ _
        calc _ ≤ (e.val * vecAt x e.col).natAbs + _ := hTri
          _ ≤ e.val.natAbs * xMax + _ := Nat.add_le_add_right hTerm _
          _ ≤ e.val.natAbs * xMax + (List.foldl (· + ·) 0 (rest.map fun e => if (e.row == i) = true then e.val.natAbs else 0)) * xMax :=
              Nat.add_le_add_left hRest _
          _ = (e.val.natAbs + List.foldl (· + ·) 0 (rest.map fun e => if (e.row == i) = true then e.val.natAbs else 0)) * xMax := by
              rw [Nat.add_mul]
      · simp only [he, Bool.false_eq_true, ↓reduceIte, Int.zero_add, Nat.zero_add]
        exact hRest

/-- Strict argmax margin predicate: coordinate `best` beats every other coordinate `k < rows`
    by strictly more than `2 * margin`. -/
def hasDecisionMargin (y : IntVec) (rows best margin : Nat) : Prop :=
  best < rows ∧ ∀ k, k < rows → k ≠ best → vecAt y best > vecAt y k + 2 * (margin : Int)

/-- **Phase 28 Theorem 5 (`sleep_distill_preserves_decisions`)**:
    Pruning residual exceptions `dropped` from a `FormulaSlab` inside a certified
    `RobustnessCert` margin (`checkSleepDistillCert rows dropped xMaxAbs margin = true`)
    preserves strict argmax decisions bit-for-bit across EVERY bounded input `x`! -/
theorem sleep_distill_preserves_decisions (orig : FormulaSlab) (kept dropped : SparseResidual)
    (hSplit : orig.residual = kept ++ dropped)
    (x : IntVec) (xMaxAbs margin best : Nat)
    (hx : ∀ j, (vecAt x j).natAbs ≤ xMaxAbs)
    (hCert : checkSleepDistillCert orig.rows dropped xMaxAbs margin = true)
    (hMargin : hasDecisionMargin (evalFormulaDual orig x) orig.rows best margin) :
    ∀ k, k < orig.rows → k ≠ best →
      vecAt (evalFormulaDual (pruneSlab orig kept) x) best >
      vecAt (evalFormulaDual (pruneSlab orig kept) x) k := by
  have hDiff : ∀ i, i < orig.rows →
      (vecAt (evalFormulaDual orig x) i - vecAt (evalFormulaDual (pruneSlab orig kept) x) i).natAbs ≤ margin := by
    intro i hi
    unfold evalFormulaDual pruneSlab
    dsimp only
    rw [vecAt_map_range orig.rows _ i hi, vecAt_map_range orig.rows _ i hi]
    have hP : evalFormulaOnly { orig with residual := kept } x = evalFormulaOnly orig x := rfl
    rw [hP, hSplit, evalResidualRow_append]
    have hSub : vecAt (evalFormulaOnly orig x) i + (evalResidualRow kept i x + evalResidualRow dropped i x) -
        (vecAt (evalFormulaOnly orig x) i + evalResidualRow kept i x) = evalResidualRow dropped i x := by omega
    rw [hSub]
    have hBnd := evalResidualRow_abs_le dropped i x xMaxAbs hx
    unfold checkSleepDistillCert at hCert
    have hRow := (List.all_eq_true.mp hCert) i (List.mem_range.mpr hi)
    simp only [decide_eq_true_eq] at hRow
    exact Nat.le_trans hBnd hRow
  intro k hk hne
  have hBestD := hDiff best hMargin.1
  have hKD := hDiff k hk
  have hM := hMargin.2 k hk hne
  omega

/-- RAM-resident syndrome/defect count for zero-SSD bypass (`0` iff `slab.residual = []`). -/
def formulaDefectMask (slab : FormulaSlab) : Nat :=
  slab.residual.length

/-- **Phase 28 Theorem 6 (`formula_zero_ssd_bypass_sound`)**:
    Whenever the RAM-resident `formulaDefectMask slab = 0` (zero sparse residual exceptions)
    and `slab.wht.rows = slab.rows`, skipping OPFS/NVMe `SparseResidual` reads and executing
    `evalFormulaOnly slab x` directly in dual/factored space equals `evalFormulaDual slab x`
    bit-for-bit! -/
theorem formula_zero_ssd_bypass_sound (slab : FormulaSlab) (x : IntVec)
    (hRows : slab.wht.rows = slab.rows)
    (hMask : formulaDefectMask slab = 0) :
    evalFormulaOnly slab x = evalFormulaDual slab x := by
  have hNil : slab.residual = [] := List.eq_nil_of_length_eq_zero hMask
  unfold evalFormulaDual
  rw [hNil]
  have hResZero : ∀ i, evalResidualRow [] i x = 0 := fun _ => rfl
  simp only [hResZero, Int.add_zero]
  have hLen : (evalFormulaOnly slab x).length = slab.rows := by
    unfold evalFormulaOnly
    cases slab.tt with
    | none => unfold evalWhtDual; simp [hRows]
    | some _ => simp
  apply List.ext_getElem (by simp [hLen])
  intro i h1 h2
  simp only [List.getElem_map, List.getElem_range]
  unfold vecAt
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h1]
  rfl

/-- Package zero-SSD speculative bypass directly as a Phase 15 `DefectM` stage (`DefectCore.lean`)!
    When RAM-resident `defectMask = 0`, fast path `evalFormulaOnly` skips OPFS/NVMe residual
    reads and matches `evalFormulaDual` with `0` error! -/
def formulaBypassDefectM (slab : FormulaSlab) : DefectM IntVec IntVec 0 :=
  { fast := evalFormulaOnly slab
    delta := fun _ => if slab.residual.isEmpty then 0#32 else 1#32
    exact := evalFormulaDual slab
    dist := fun a b => if a == b then 0 else 1 }

theorem formulaBypassDefectM_sound (slab : FormulaSlab) (hRows : slab.wht.rows = slab.rows) :
    (formulaBypassDefectM slab).sound := by
  intro x hzero
  unfold formulaBypassDefectM at hzero ⊢
  dsimp only at hzero ⊢
  cases hres : slab.residual with
  | nil =>
      have hMask : formulaDefectMask slab = 0 := by simp [formulaDefectMask, hres]
      rw [formula_zero_ssd_bypass_sound slab x hRows hMask]
      simp
  | cons _ _ =>
      simp [hres] at hzero

/-! ## 7. Concrete Positive & Negative Anti-Vacuity Witnesses -/

/-- Decidable exactness checker for a candidate residual against dense target `w` on input `x`. -/
def checkFormulaResidualExact (slab : FormulaSlab) (w : BlockMatrix) (x : IntVec) : Bool :=
  evalFormulaDual slab x == matmulInt w x

def phase28SampleWht : WhtFormula :=
  { rows := 4, cols := 4
    terms := [{ u := 0, v := 0, coeff := 3 }, { u := 1, v := 2, coeff := -2 }, { u := 3, v := 1, coeff := 5 }] }

def phase28SampleTt : TtFormula :=
  { rows := 4, cols := 4, rank1 := 2, rank2 := 2
    uCore := fun i r => (i + r + 1 : Int)
    gCore := fun r1 r2 => if r1 == r2 then 2 else -1
    vCore := fun r2 j => (j - r2 : Int) }

def phase28SampleTarget : BlockMatrix :=
  { rows := 4, cols := 4
    entry := fun i j => (expandWht phase28SampleWht).entry i j + (if i == j then 7 else 0) }

def phase28SampleInput : IntVec := [2, -1, 3, 1]

/-- **Phase 28 Theorem 7 (`phase28_anti_vacuity_witnesses`)**:
    1. Positive witnesses: WHT dual eval == dense matmul, TT factored eval == dense matmul,
       lossless `fitExactSlab` == dense matmul, lobe meta-formula encode/decode exact,
       sleep-distill preserves decision inside certified margin, and zero-SSD bypass exact.
    2. Negative witness 1 (Mismatched residual): tampered residual entry is REJECTED (`= false`).
    3. Negative witness 2 (Oversized sleep pruning): dropping an entry whose perturbation
       exceeds the `RobustnessCert` margin is REJECTED (`checkSleepDistillCert = false`). -/
theorem phase28_anti_vacuity_witnesses :
    evalWhtDual phase28SampleWht phase28SampleInput = matmulInt (expandWht phase28SampleWht) phase28SampleInput ∧
    evalTtFactored phase28SampleTt phase28SampleInput = matmulInt (expandTt phase28SampleTt) phase28SampleInput ∧
    checkFormulaResidualExact (fitExactSlab phase28SampleWht none phase28SampleTarget) phase28SampleTarget phase28SampleInput = true ∧
    (let metaF : LobeMetaFormula := { rows := 4, cols := 4, baseTerms := [{ u := 0, v := 0, coeff := 1 }, { u := 1, v := 2, coeff := 0 }] }
     decodeLobeBlock metaF (encodeLobeBlockDelta metaF phase28SampleWht) = phase28SampleWht) ∧
    checkSleepDistillCert 4 [{ row := 0, col := 1, val := 1 }] 3 4 = true ∧
    (let cleanSlab : FormulaSlab := { rows := 4, cols := 4, wht := phase28SampleWht, tt := none, residual := [] }
     evalFormulaOnly cleanSlab phase28SampleInput = evalFormulaDual cleanSlab phase28SampleInput) ∧
    (let badSlab : FormulaSlab := { fitExactSlab phase28SampleWht none phase28SampleTarget with residual := [{ row := 0, col := 0, val := 99 }] }
     checkFormulaResidualExact badSlab phase28SampleTarget phase28SampleInput = false) ∧
    checkSleepDistillCert 4 [{ row := 0, col := 1, val := 10 }] 3 4 = false := by
  refine ⟨wht_dual_eval_exact _ _, tt_factored_eval_exact _ _, ?_, ?_, by decide, ?_, by decide, by decide⟩
  · unfold checkFormulaResidualExact
    have hLoss := (formula_plus_residual_lossless
      { rows := 4, cols := 4, entry := fun _ _ => 0#32 }
      { rows := 4, cols := 4, entry := fun _ _ => 0#32 }
      phase28SampleWht none phase28SampleTarget phase28SampleInput rfl rfl (fun _ h => by cases h)).2
    simp [hLoss]
  · decide
  · exact formula_zero_ssd_bypass_sound
      { rows := 4, cols := 4, wht := phase28SampleWht, tt := none, residual := [] }
      phase28SampleInput rfl rfl

end WrelaSpec
