/-
  WrelaSpec/FrontierSuperopt.lean
  Phase 12 Frontier Proof-Carrying Superoptimization & Physics/Graph Certification:
  1. Exact Discrete Symplectic Shear & Leapfrog Maps over `BitVec w × BitVec w`:
     exact `@reversible` phase-space volume-preserving bijections (`symplectic_shearQ_bijective`,
     `symplectic_shearP_bijective`, `symplectic_leapfrog_iter_bijective`) for any
     step count `n` and arbitrary force/velocity maps `f, g`.
  2. Verified Incremental Dirty-Cell Stencil Recomputation & Cayley/Yoneda Pass Fusion:
     - `incremental_dirty_stencil_sound`: `O(Δ)` dirty-cell 3-tap stencil update is
       bit-identical to full-frame recomputation whenever the dirty mask covers every
       cell whose 3-tap neighborhood changed.
     - `yoneda_pass_fusion_sound`: fusing an arbitrary pipeline of `k` sequential
       streaming map passes into a single fused pass via endomorphism composition is
       semantically identical while eliminating intermediate memory passes.
  3. Explicit Ramanujan Expander Spectral-Gap `L D L^T` Certificate Checker:
     - `ramanujan_spectral_gap_cert_sound`: every integer `L D L^T` Gram certificate
       passing `checkRamanujanCert` certifies that the `d`-regular graph `A` satisfies
       `‖A v‖² ≤ boundSq · ‖v‖² ≤ 4(d - 1) · ‖v‖²` for ALL vectors `v ⊥ 1` (proving
       the exact Ramanujan spectral gap `λ₂ ≤ 2√(d - 1)`!).
     - Concrete kernel-certified 8-vertex 4-regular Ramanujan circulant expander
       `C_8(1, 2)` with `boundSq = 4 ≤ 4*(4-1) = 12`.
  4. Black-White Pebble-Game Register & Rematerialization Schedule Soundness:
     - `pebble_schedule_sound`: every pebble schedule passing `checkPebbleSchedule`
       respects the hard peak register budget `R` at every step (supporting full
       rematerialization) and computes the exact DAG root value `evalDagMemo`.
  5. Anti-Vacuity Positive + Negative Witnesses (`phase12_anti_vacuity_witnesses`).

  ZERO `sorry`, `admit`, `axiom`, `native_decide`, `Float`, `partial`, `unsafe`,
  `opaque`, `extern`. All theorems depend solely on `{propext, Quot.sound, Classical.choice}`.
-/

namespace WrelaSpec

/-! ## 1. Exact Discrete Symplectic Shear & Leapfrog Integrators -/

/-- Position-update symplectic shear `(q, p) ↦ (q + f p, p)` over `BitVec w × BitVec w`. -/
def shearQ {w : Nat} (f : BitVec w → BitVec w) (s : BitVec w × BitVec w) :
    BitVec w × BitVec w :=
  (s.1 + f s.2, s.2)

/-- Exact inverse of `shearQ`: `(q, p) ↦ (q - f p, p)`. -/
def shearQInv {w : Nat} (f : BitVec w → BitVec w) (s : BitVec w × BitVec w) :
    BitVec w × BitVec w :=
  (s.1 - f s.2, s.2)

/-- Momentum-update symplectic shear `(q, p) ↦ (q, p + g q)` over `BitVec w × BitVec w`. -/
def shearP {w : Nat} (g : BitVec w → BitVec w) (s : BitVec w × BitVec w) :
    BitVec w × BitVec w :=
  (s.1, s.2 + g s.1)

/-- Exact inverse of `shearP`: `(q, p) ↦ (q, p - g q)`. -/
def shearPInv {w : Nat} (g : BitVec w → BitVec w) (s : BitVec w × BitVec w) :
    BitVec w × BitVec w :=
  (s.1, s.2 - g s.1)

/-- One symmetric Störmer–Verlet / Velocity-Verlet discrete symplectic leapfrog step:
    half-drift `shearQ`, kick `shearP`, half-drift `shearQ`. -/
def leapfrogStep {w : Nat} (f g : BitVec w → BitVec w) (s : BitVec w × BitVec w) :
    BitVec w × BitVec w :=
  shearQ f (shearP g (shearQ f s))

/-- Exact inverse of one symplectic leapfrog step. -/
def leapfrogInv {w : Nat} (f g : BitVec w → BitVec w) (s : BitVec w × BitVec w) :
    BitVec w × BitVec w :=
  shearQInv f (shearPInv g (shearQInv f s))

/-- `n`-step discrete symplectic leapfrog integration. -/
def leapfrogIter {w : Nat} (n : Nat) (f g : BitVec w → BitVec w)
    (s : BitVec w × BitVec w) : BitVec w × BitVec w :=
  match n with
  | 0 => s
  | n + 1 => leapfrogIter n f g (leapfrogStep f g s)

/-- Exact `n`-step discrete symplectic leapfrog time-reversal inverse. -/
def leapfrogIterInv {w : Nat} (n : Nat) (f g : BitVec w → BitVec w)
    (s : BitVec w × BitVec w) : BitVec w × BitVec w :=
  match n with
  | 0 => s
  | n + 1 => leapfrogInv f g (leapfrogIterInv n f g s)

private theorem bv_add_sub_cancel {w : Nat} (a b : BitVec w) : (a + b) - b = a := by
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_sub, BitVec.toNat_add]
  have ha : a.toNat < 2 ^ w := a.isLt
  have hb : b.toNat < 2 ^ w := b.isLt
  have h1 : (2 ^ w - b.toNat + (a.toNat + b.toNat) % 2 ^ w) % 2 ^ w =
      (2 ^ w - b.toNat + (a.toNat + b.toNat)) % 2 ^ w := by
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  rw [h1]
  have h2 : 2 ^ w - b.toNat + (a.toNat + b.toNat) = a.toNat + 2 ^ w := by omega
  rw [h2, Nat.add_mod_right, Nat.mod_eq_of_lt ha]

private theorem bv_sub_add_cancel {w : Nat} (a b : BitVec w) : (a - b) + b = a := by
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_add, BitVec.toNat_sub]
  have ha : a.toNat < 2 ^ w := a.isLt
  have hb : b.toNat < 2 ^ w := b.isLt
  have h1 : ((2 ^ w - b.toNat + a.toNat) % 2 ^ w + b.toNat) % 2 ^ w =
      ((2 ^ w - b.toNat + a.toNat) + b.toNat) % 2 ^ w := by
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  rw [h1]
  have h2 : 2 ^ w - b.toNat + a.toNat + b.toNat = a.toNat + 2 ^ w := by omega
  rw [h2, Nat.add_mod_right, Nat.mod_eq_of_lt ha]

/-- **Theorem 1a**: `shearQ` is an exact bijection on `BitVec w × BitVec w` with inverse
    `shearQInv`, preserving discrete phase-space volume with zero drift. -/
theorem symplectic_shearQ_bijective {w : Nat} (f : BitVec w → BitVec w)
    (s : BitVec w × BitVec w) :
    shearQInv f (shearQ f s) = s ∧ shearQ f (shearQInv f s) = s := by
  cases s with
  | mk q p =>
    constructor
    · simp only [shearQ, shearQInv, bv_add_sub_cancel]
    · simp only [shearQ, shearQInv, bv_sub_add_cancel]

/-- **Theorem 1b**: `shearP` is an exact bijection on `BitVec w × BitVec w` with inverse
    `shearPInv`. -/
theorem symplectic_shearP_bijective {w : Nat} (g : BitVec w → BitVec w)
    (s : BitVec w × BitVec w) :
    shearPInv g (shearP g s) = s ∧ shearP g (shearPInv g s) = s := by
  cases s with
  | mk q p =>
    constructor
    · simp only [shearP, shearPInv, bv_add_sub_cancel]
    · simp only [shearP, shearPInv, bv_sub_add_cancel]

private theorem leapfrogStep_inv_left {w : Nat} (f g : BitVec w → BitVec w)
    (s : BitVec w × BitVec w) :
    leapfrogInv f g (leapfrogStep f g s) = s := by
  unfold leapfrogInv leapfrogStep
  rw [(symplectic_shearQ_bijective f _).1]
  rw [(symplectic_shearP_bijective g _).1]
  exact (symplectic_shearQ_bijective f s).1

private theorem leapfrogStep_inv_right {w : Nat} (f g : BitVec w → BitVec w)
    (s : BitVec w × BitVec w) :
    leapfrogStep f g (leapfrogInv f g s) = s := by
  unfold leapfrogInv leapfrogStep
  rw [(symplectic_shearQ_bijective f _).2]
  rw [(symplectic_shearP_bijective g _).2]
  exact (symplectic_shearQ_bijective f s).2

/-- **Theorem 1c**: Multi-step Störmer–Verlet discrete symplectic leapfrog integration
    `leapfrogIter n f g` is an exact `@reversible` bijection for ALL step counts `n`
    and arbitrary force/velocity functions `f, g`. -/
theorem symplectic_leapfrog_iter_bijective {w : Nat} (n : Nat)
    (f g : BitVec w → BitVec w) (s : BitVec w × BitVec w) :
    leapfrogIterInv n f g (leapfrogIter n f g s) = s ∧
      leapfrogIter n f g (leapfrogIterInv n f g s) = s := by
  induction n generalizing s with
  | zero => exact ⟨rfl, rfl⟩
  | succ k ih =>
    constructor
    · simp only [leapfrogIter, leapfrogIterInv]
      rw [(ih (leapfrogStep f g s)).1]
      exact leapfrogStep_inv_left f g s
    · simp only [leapfrogIter, leapfrogIterInv]
      rw [leapfrogStep_inv_right f g]
      exact (ih s).2

/-! ## 2. Verified Incremental Dirty-Cell Stencil & Cayley/Yoneda Pass Fusion -/

/-- 3-tap stencil evaluation at cell `i` with zero boundary padding at `i = 0` and `i + 1 ≥ len`. -/
def stencilAt (grid : List Int) (f : Int → Int → Int → Int) (i : Nat) : Int :=
  let left := if i = 0 then 0 else grid.getD (i - 1) 0
  let mid := grid.getD i 0
  let right := grid.getD (i + 1) 0
  f left mid right

/-- Full-frame `O(n)` 3-tap stencil evaluation over cells `0 .. n-1`. -/
def stencilFull (grid : List Int) (n : Nat) (f : Int → Int → Int → Int) : List Int :=
  (List.range n).map (stencilAt grid f)

/-- Incremental `O(Δ)` dirty-cell stencil evaluation: only recomputes cells where
    `dirty i = true`, reusing `oldOut[i]` on clean cells. -/
def stencilIncremental (newGrid oldOut : List Int) (dirty : Nat → Bool)
    (n : Nat) (f : Int → Int → Int → Int) : List Int :=
  (List.range n).map (fun i => if dirty i then stencilAt newGrid f i else oldOut.getD i 0)

/-- Soundness precondition for a dirty mask: every non-dirty cell `i < n` has an
    unchanged 3-tap neighborhood `(i-1, i, i+1)` between `oldGrid` and `newGrid`. -/
def DirtyCovers (oldGrid newGrid : List Int) (dirty : Nat → Bool) (n : Nat) : Prop :=
  ∀ i, i < n → dirty i = false →
    (if i = 0 then 0 else newGrid.getD (i - 1) 0) =
      (if i = 0 then 0 else oldGrid.getD (i - 1) 0) ∧
    newGrid.getD i 0 = oldGrid.getD i 0 ∧
    newGrid.getD (i + 1) 0 = oldGrid.getD (i + 1) 0

/-- Executable checker for `DirtyCovers` on finite grids of length `n`. -/
def checkDirtyCovers (oldGrid newGrid : List Int) (dirty : Nat → Bool) (n : Nat) : Bool :=
  (List.range n).all (fun i =>
    dirty i ||
      ((if i = 0 then 0 else newGrid.getD (i - 1) 0) ==
          (if i = 0 then 0 else oldGrid.getD (i - 1) 0) &&
       newGrid.getD i 0 == oldGrid.getD i 0 &&
       newGrid.getD (i + 1) 0 == oldGrid.getD (i + 1) 0))

theorem checkDirtyCovers_sound (oldGrid newGrid : List Int) (dirty : Nat → Bool) (n : Nat)
    (h : checkDirtyCovers oldGrid newGrid dirty n = true) :
    DirtyCovers oldGrid newGrid dirty n := by
  intro i hi hclean
  have hall := List.all_eq_true.mp h i (List.mem_range.mpr hi)
  simp only [hclean, Bool.false_or, Bool.and_eq_true, beq_iff_eq] at hall
  exact ⟨hall.1.1, hall.1.2, hall.2⟩

private theorem getD_map_range {α : Type} (g : Nat → α) (n i : Nat) (d : α) (hi : i < n) :
    ((List.range n).map g).getD i d = g i := by
  rw [List.getD_eq_getElem?_getD]
  rw [List.getElem?_map, List.getElem?_range hi]
  rfl

/-- **Theorem 2a**: Incremental dirty-cell stencil recomputation is bit-identical to
    full-frame recomputation whenever `DirtyCovers` holds. -/
theorem incremental_dirty_stencil_sound (oldGrid newGrid oldOut : List Int)
    (dirty : Nat → Bool) (n : Nat) (f : Int → Int → Int → Int)
    (hold : oldOut = stencilFull oldGrid n f)
    (hcov : DirtyCovers oldGrid newGrid dirty n) :
    stencilIncremental newGrid oldOut dirty n f = stencilFull newGrid n f := by
  unfold stencilIncremental stencilFull
  apply List.map_congr_left
  intro i hi
  have hlt : i < n := List.mem_range.mp hi
  cases hd : dirty i with
  | true => rfl
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte, hold, stencilFull]
    rw [getD_map_range (stencilAt oldGrid f) n i 0 hlt]
    obtain ⟨hl, hm, hr⟩ := hcov i hlt hd
    unfold stencilAt
    rw [hl, hm, hr]

/-- Cayley/Yoneda endomorphism composition of a pipeline of element transforms. -/
def yonedaCompose {α : Type} (fs : List (α → α)) : α → α :=
  fs.foldr (fun f g => f ∘ g) id

/-- Applying a pipeline of sequential map passes (`fs.foldr` from innermost to outermost). -/
def applyPasses {α : Type} (fs : List (α → α)) (xs : List α) : List α :=
  fs.foldr (fun f acc => acc.map f) xs

/-- **Theorem 2b (Cayley / Yoneda Pass Fusion)**: An arbitrary chain of `k` sequential
    streaming map passes fuses into a single pass over `yonedaCompose fs`, eliminating
    `k - 1` intermediate array allocations and memory passes. -/
theorem yoneda_pass_fusion_sound {α : Type} (fs : List (α → α)) (xs : List α) :
    applyPasses fs xs = xs.map (yonedaCompose fs) := by
  induction fs with
  | nil =>
    simp [applyPasses, yonedaCompose]
  | cons f rest ih =>
    change (applyPasses rest xs).map f = xs.map (f ∘ yonedaCompose rest)
    rw [ih, List.map_map]

/-! ## 3. Explicit Ramanujan Expander Spectral-Gap `L D L^T` Certificate Checker -/

/-- Exact integer list sum. -/
def sumInt (xs : List Int) : Int :=
  xs.foldr (· + ·) 0

/-- Exact integer dot product over two lists. -/
def dotInt (xs ys : List Int) : Int :=
  (List.zipWith (· * ·) xs ys).foldr (· + ·) 0

/-- Exact integer squared Euclidean norm `‖v‖² = ∑ vᵢ²`. -/
def normSq (v : List Int) : Int :=
  sumInt (v.map (fun x => x * x))

/-- Matrix-vector product `A v` where `A` is stored row-major. -/
def adjVecMul (A : List (List Int)) (v : List Int) : List Int :=
  A.map (fun row => dotInt row v)

/-- `(i, j)` entry of `Aᵀ A = ∑_k A[k][i] * A[k][j]`. -/
def ataEntry (A : List (List Int)) (i j : Nat) : Int :=
  sumInt (A.map (fun row => row.getD i 0 * row.getD j 0))

/-- `(i, j)` entry of PSD Gram matrix `∑_r diag[r] * cols[r][i] * cols[r][j]`. -/
def ldltGramEntry (diag : List Int) (cols : List (List Int)) (i j : Nat) : Int :=
  sumInt (List.zipWith (fun d col => d * col.getD i 0 * col.getD j 0) diag cols)

/-- Exact integer Ramanujan expander spectral-gap certificate verifying that a
    `d`-regular `n`-vertex graph `adj` satisfies:
      `scale · (boundSq · I - Aᵀ A) + allOnesCoeff · J = L D Lᵀ`
    with `scale > 0`, `diag ≥ 0`, and `boundSq ≤ 4 · (d - 1)`. -/
structure RamanujanSpecCert where
  n : Nat
  degree : Nat
  scale : Int
  boundSq : Int
  allOnesCoeff : Int
  adj : List (List Int)
  sosDiag : List Int
  sosCols : List (List Int)
  deriving Repr, DecidableEq

/-- `O(n² · (n + r))` decidable Lean kernel verifier for a Ramanujan spectral-gap
    `L D L^T` certificate. Checks:
    1. `n > 0`, `degree ≥ 1`, `scale > 0`, and Ramanujan threshold `boundSq ≤ 4 * (degree - 1)`.
    2. `adj` is an `n × n` symmetric `{0, 1}` adjacency matrix with every row sum `= degree`.
    3. `sosDiag` has non-negative entries and matches `sosCols` (`n`-vectors).
    4. Exact entrywise integer matrix identity:
       `scale * ((if i = j then boundSq else 0) - (Aᵀ A)_{ij}) + allOnesCoeff = (L D Lᵀ)_{ij}`. -/
def checkRamanujanCert (c : RamanujanSpecCert) : Bool :=
  let idxs := List.range c.n
  decide (c.n > 0) &&
  decide (c.degree ≥ 1) &&
  decide (c.scale > 0) &&
  decide (c.boundSq ≤ 4 * ((c.degree : Int) - 1)) &&
  (c.adj.length == c.n) &&
  c.adj.all (fun row =>
    (row.length == c.n) &&
    row.all (fun x => x == 0 || x == 1) &&
    (sumInt row == (c.degree : Int))) &&
  idxs.all (fun i =>
    idxs.all (fun j =>
      (c.adj.getD i []).getD j 0 == (c.adj.getD j []).getD i 0)) &&
  (c.sosDiag.length == c.sosCols.length) &&
  c.sosDiag.all (fun d => decide (d ≥ 0)) &&
  c.sosCols.all (fun col => col.length == c.n) &&
  idxs.all (fun i =>
    idxs.all (fun j =>
      c.scale * ((if i = j then c.boundSq else 0) - ataEntry c.adj i j) + c.allOnesCoeff ==
        ldltGramEntry c.sosDiag c.sosCols i j))

/-! ### Quadratic-form algebraic identities for `ramanujan_spectral_gap_cert_sound` -/

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Int.mul_nonneg hx hx
  · have hneg : 0 ≤ -x := by omega
    have heq : x * x = (-x) * (-x) := by rw [Int.neg_mul_neg]
    rw [heq]
    exact Int.mul_nonneg hneg hneg

private def sumRange (n : Nat) (f : Nat → Int) : Int :=
  sumInt ((List.range n).map f)

private theorem sumInt_nil : sumInt [] = 0 := rfl
private theorem sumInt_cons (x : Int) (xs : List Int) : sumInt (x :: xs) = x + sumInt xs := rfl

private theorem sumInt_append (xs ys : List Int) :
    sumInt (xs ++ ys) = sumInt xs + sumInt ys := by
  induction xs with
  | nil => simp [sumInt]
  | cons a t ih =>
    rw [List.cons_append, sumInt_cons, ih, sumInt_cons, Int.add_assoc]

private theorem sumRange_zero (f : Nat → Int) : sumRange 0 f = 0 := rfl

private theorem sumRange_succ (n : Nat) (f : Nat → Int) :
    sumRange (n + 1) f = sumRange n f + f n := by
  unfold sumRange
  rw [List.range_succ, List.map_append, sumInt_append]
  simp [sumInt]

private theorem sumRange_congr (n : Nat) (f g : Nat → Int) (h : ∀ i, i < n → f i = g i) :
    sumRange n f = sumRange n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    rw [sumRange_succ, sumRange_succ, ih (fun i hi => h i (Nat.lt_succ_of_lt hi)),
      h k (Nat.lt_succ_self k)]

private theorem sumRange_add (n : Nat) (f g : Nat → Int) :
    sumRange n (fun i => f i + g i) = sumRange n f + sumRange n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    rw [sumRange_succ, sumRange_succ, sumRange_succ, ih]
    omega

private theorem sumRange_sub (n : Nat) (f g : Nat → Int) :
    sumRange n (fun i => f i - g i) = sumRange n f - sumRange n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    rw [sumRange_succ, sumRange_succ, sumRange_succ, ih]
    omega

private theorem sumRange_mul_left (n : Nat) (c : Int) (f : Nat → Int) :
    sumRange n (fun i => c * f i) = c * sumRange n f := by
  induction n with
  | zero => simp [sumRange_zero]
  | succ k ih =>
    rw [sumRange_succ, sumRange_succ, ih, Int.mul_add]

private theorem sumRange_mul_right (n : Nat) (c : Int) (f : Nat → Int) :
    sumRange n (fun i => f i * c) = sumRange n f * c := by
  induction n with
  | zero => simp [sumRange_zero]
  | succ k ih =>
    rw [sumRange_succ, sumRange_succ, ih, Int.add_mul]

private theorem sumRange_zero_fn (n : Nat) : sumRange n (fun _ => (0 : Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih => rw [sumRange_succ, ih]; rfl

private theorem sumRange_delta (n i : Nat) (hi : i < n) (g : Nat → Int) :
    sumRange n (fun j => if i = j then g j else 0) = g i := by
  induction n with
  | zero => omega
  | succ k ih =>
    rw [sumRange_succ]
    by_cases hik : i = k
    · subst hik
      have hzero : sumRange i (fun j => if i = j then g j else 0) = 0 := by
        rw [sumRange_congr i _ (fun _ => 0) (fun j hj => by
          have hne : i ≠ j := by omega
          simp [hne])]
        exact sumRange_zero_fn i
      rw [hzero]
      simp
    · have hlt : i < k := by omega
      rw [ih hlt]
      simp [hik]

private theorem sumInt_eq_sumRange (xs : List Int) :
    sumInt xs = sumRange xs.length (fun i => xs.getD i 0) := by
  induction xs with
  | nil => rfl
  | cons a t ih =>
    rw [sumInt_cons, ih]
    have hshift : ∀ m (f : Nat → Int),
        sumRange (m + 1) f = f 0 + sumRange m (fun i => f (i + 1)) := by
      intro m f
      induction m with
      | zero => simp [sumRange_succ, sumRange_zero]
      | succ k ihk =>
        rw [sumRange_succ, ihk, sumRange_succ, Int.add_assoc]
    rw [List.length_cons, hshift]
    rfl

private theorem dotInt_eq_sumRange (xs ys : List Int) (hlen : xs.length = ys.length) :
    dotInt xs ys = sumRange xs.length (fun i => xs.getD i 0 * ys.getD i 0) := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => rfl
    | cons _ _ => simp at hlen
  | cons a t ih =>
    cases ys with
    | nil => simp at hlen
    | cons b u =>
      simp only [List.length_cons, Nat.succ.injEq] at hlen
      have hstep : dotInt (a :: t) (b :: u) = a * b + dotInt t u := rfl
      rw [hstep, ih u hlen]
      have hshift : ∀ m (f : Nat → Int),
          sumRange (m + 1) f = f 0 + sumRange m (fun i => f (i + 1)) := by
        intro m f
        induction m with
        | zero => simp [sumRange_succ, sumRange_zero]
        | succ k ihk =>
          rw [sumRange_succ, ihk, sumRange_succ, Int.add_assoc]
      rw [List.length_cons, hshift]
      rfl

private theorem normSq_eq_sumRange (v : List Int) :
    normSq v = sumRange v.length (fun i => v.getD i 0 * v.getD i 0) := by
  unfold normSq
  rw [sumInt_eq_sumRange]
  simp only [List.length_map]
  apply sumRange_congr
  intro i hi
  rw [List.getD_eq_getElem?_getD, List.getElem?_map,
    List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]
  rfl

private theorem double_sum_rank1 (n : Nat) (v w : List Int) (hlen : w.length = v.length) :
    sumRange v.length (fun i =>
      sumRange v.length (fun j => v.getD i 0 * v.getD j 0 * (w.getD i 0 * w.getD j 0))) =
    dotInt w v * dotInt w v := by
  have _ := n
  have hinner : ∀ i,
      sumRange v.length (fun j => v.getD i 0 * v.getD j 0 * (w.getD i 0 * w.getD j 0)) =
      (w.getD i 0 * v.getD i 0) * sumRange v.length (fun j => w.getD j 0 * v.getD j 0) := by
    intro i
    rw [← sumRange_mul_left]
    apply sumRange_congr
    intro j _
    have hcomm : v.getD i 0 * v.getD j 0 * (w.getD i 0 * w.getD j 0) =
        w.getD i 0 * v.getD i 0 * (w.getD j 0 * v.getD j 0) := by
      have h1 : v.getD i 0 * v.getD j 0 = v.getD j 0 * v.getD i 0 := Int.mul_comm _ _
      have h2 : w.getD i 0 * w.getD j 0 = w.getD j 0 * w.getD i 0 := Int.mul_comm _ _
      calc
        v.getD i 0 * v.getD j 0 * (w.getD i 0 * w.getD j 0)
            = v.getD i 0 * (v.getD j 0 * (w.getD i 0 * w.getD j 0)) := Int.mul_assoc _ _ _
        _ = v.getD i 0 * (w.getD i 0 * (v.getD j 0 * w.getD j 0)) := by
            rw [← Int.mul_assoc (v.getD j 0), Int.mul_comm (v.getD j 0) (w.getD i 0),
              Int.mul_assoc (w.getD i 0)]
        _ = (v.getD i 0 * w.getD i 0) * (v.getD j 0 * w.getD j 0) := (Int.mul_assoc _ _ _).symm
        _ = (w.getD i 0 * v.getD i 0) * (w.getD j 0 * v.getD j 0) := by
            rw [Int.mul_comm (v.getD i 0) (w.getD i 0), Int.mul_comm (v.getD j 0) (w.getD j 0)]
    exact hcomm
  rw [sumRange_congr v.length _ _ (fun i _ => hinner i)]
  rw [sumRange_mul_right]
  rw [dotInt_eq_sumRange w v hlen, hlen]

private theorem double_sum_ata (A : List (List Int)) (v : List Int)
    (hrows : ∀ row ∈ A, row.length = v.length) :
    sumRange v.length (fun i =>
      sumRange v.length (fun j => v.getD i 0 * v.getD j 0 * ataEntry A i j)) =
    normSq (adjVecMul A v) := by
  induction A with
  | nil =>
    have hzero : ∀ m, sumRange m (fun _ => (0 : Int)) = 0 := by
      intro m; induction m with | zero => rfl | succ k ih => rw [sumRange_succ, ih]; rfl
    simp only [ataEntry, List.map_nil, sumInt_nil, Int.mul_zero, adjVecMul, normSq, hzero]
  | cons row rest ih =>
    have hrow : row.length = v.length := hrows row (List.mem_cons_self ..)
    have hrest : ∀ r ∈ rest, r.length = v.length :=
      fun r hr => hrows r (List.mem_cons_of_mem row hr)
    have hsplit : ∀ i j,
        v.getD i 0 * v.getD j 0 * ataEntry (row :: rest) i j =
        v.getD i 0 * v.getD j 0 * (row.getD i 0 * row.getD j 0) +
        v.getD i 0 * v.getD j 0 * ataEntry rest i j := by
      intro i j
      simp only [ataEntry, List.map_cons, sumInt_cons, Int.mul_add]
    have heq :
        sumRange v.length (fun i =>
          sumRange v.length (fun j => v.getD i 0 * v.getD j 0 * ataEntry (row :: rest) i j)) =
        sumRange v.length (fun i =>
          sumRange v.length (fun j => v.getD i 0 * v.getD j 0 * (row.getD i 0 * row.getD j 0))) +
        sumRange v.length (fun i =>
          sumRange v.length (fun j => v.getD i 0 * v.getD j 0 * ataEntry rest i j)) := by
      rw [← sumRange_add]
      apply sumRange_congr
      intro i _
      rw [← sumRange_add]
      apply sumRange_congr
      intro j _
      exact hsplit i j
    rw [heq, double_sum_rank1 v.length v row hrow, ih hrest]
    simp [adjVecMul, normSq, sumInt]

private theorem double_sum_ldlt_nonneg (diag : List Int) (cols : List (List Int)) (v : List Int)
    (hlen : diag.length = cols.length)
    (hnonneg : ∀ d ∈ diag, d ≥ 0)
    (hcols : ∀ col ∈ cols, col.length = v.length) :
    0 ≤ sumRange v.length (fun i =>
      sumRange v.length (fun j => v.getD i 0 * v.getD j 0 * ldltGramEntry diag cols i j)) := by
  induction diag generalizing cols with
  | nil =>
    cases cols with
    | nil =>
      have hzero : ∀ m, sumRange m (fun _ => (0 : Int)) = 0 := by
        intro m; induction m with | zero => rfl | succ k ih => rw [sumRange_succ, ih]; rfl
      simp [ldltGramEntry, sumInt, hzero]
    | cons _ _ => simp at hlen
  | cons d ds ih =>
    cases cols with
    | nil => simp at hlen
    | cons col cs =>
      simp only [List.length_cons, Nat.succ.injEq] at hlen
      have hd : d ≥ 0 := hnonneg d (List.mem_cons_self ..)
      have hcol : col.length = v.length := hcols col (List.mem_cons_self ..)
      have hds : ∀ x ∈ ds, x ≥ 0 := fun x hx => hnonneg x (List.mem_cons_of_mem d hx)
      have hcs : ∀ c ∈ cs, c.length = v.length := fun c hc => hcols c (List.mem_cons_of_mem col hc)
      have hsplit : ∀ i j,
          v.getD i 0 * v.getD j 0 * ldltGramEntry (d :: ds) (col :: cs) i j =
          d * (v.getD i 0 * v.getD j 0 * (col.getD i 0 * col.getD j 0)) +
          v.getD i 0 * v.getD j 0 * ldltGramEntry ds cs i j := by
        intro i j
        simp only [ldltGramEntry, List.zipWith_cons_cons, sumInt_cons, Int.mul_add]
        have hrearr :
            v.getD i 0 * v.getD j 0 * (d * col.getD i 0 * col.getD j 0) =
            d * (v.getD i 0 * v.getD j 0 * (col.getD i 0 * col.getD j 0)) := by
          calc
            v.getD i 0 * v.getD j 0 * (d * col.getD i 0 * col.getD j 0)
                = v.getD i 0 * v.getD j 0 * (d * (col.getD i 0 * col.getD j 0)) := by
                  rw [Int.mul_assoc d]
            _ = (v.getD i 0 * v.getD j 0 * d) * (col.getD i 0 * col.getD j 0) :=
                  (Int.mul_assoc _ _ _).symm
            _ = (d * (v.getD i 0 * v.getD j 0)) * (col.getD i 0 * col.getD j 0) := by
                  rw [Int.mul_comm (v.getD i 0 * v.getD j 0) d]
            _ = d * (v.getD i 0 * v.getD j 0 * (col.getD i 0 * col.getD j 0)) :=
                  Int.mul_assoc d _ _
        rw [hrearr]
      have heq :
          sumRange v.length (fun i =>
            sumRange v.length (fun j =>
              v.getD i 0 * v.getD j 0 * ldltGramEntry (d :: ds) (col :: cs) i j)) =
          d * sumRange v.length (fun i =>
            sumRange v.length (fun j =>
              v.getD i 0 * v.getD j 0 * (col.getD i 0 * col.getD j 0))) +
          sumRange v.length (fun i =>
            sumRange v.length (fun j =>
              v.getD i 0 * v.getD j 0 * ldltGramEntry ds cs i j)) := by
        rw [← sumRange_mul_left, ← sumRange_add]
        apply sumRange_congr
        intro i _
        rw [← sumRange_mul_left, ← sumRange_add]
        apply sumRange_congr
        intro j _
        exact hsplit i j
      rw [heq, double_sum_rank1 v.length v col hcol]
      have hsq : 0 ≤ dotInt col v * dotInt col v := int_sq_nonneg (dotInt col v)
      have hterm1 : 0 ≤ d * (dotInt col v * dotInt col v) := Int.mul_nonneg hd hsq
      have hterm2 := ih cs hlen hds hcs
      omega

private theorem normSq_nonneg (v : List Int) : 0 ≤ normSq v := by
  induction v with
  | nil => exact Int.le_refl 0
  | cons a t ih =>
    have hstep : normSq (a :: t) = a * a + normSq t := rfl
    rw [hstep]
    have hsq := int_sq_nonneg a
    omega

private theorem double_sum_all_ones (v : List Int) :
    sumRange v.length (fun i => sumRange v.length (fun j => v.getD i 0 * v.getD j 0)) =
    sumInt v * sumInt v := by
  have hinner : ∀ i,
      sumRange v.length (fun j => v.getD i 0 * v.getD j 0) =
      v.getD i 0 * sumRange v.length (fun j => v.getD j 0) := fun i =>
    sumRange_mul_left v.length (v.getD i 0) (fun j => v.getD j 0)
  rw [sumRange_congr v.length _ _ (fun i _ => hinner i)]
  rw [sumRange_mul_right, ← sumInt_eq_sumRange]

private theorem double_sum_identity (v : List Int) (c : Int) :
    sumRange v.length (fun i =>
      sumRange v.length (fun j => v.getD i 0 * v.getD j 0 * (if i = j then c else 0))) =
    c * normSq v := by
  have hinner : ∀ i, i < v.length →
      sumRange v.length (fun j => v.getD i 0 * v.getD j 0 * (if i = j then c else 0)) =
      c * (v.getD i 0 * v.getD i 0) := by
    intro i hi
    have heq :
        sumRange v.length (fun j => v.getD i 0 * v.getD j 0 * (if i = j then c else 0)) =
        sumRange v.length (fun j => if i = j then v.getD i 0 * v.getD j 0 * c else 0) := by
      apply sumRange_congr
      intro j _
      by_cases hij : i = j
      · subst hij; simp
      · simp [hij]
    rw [heq, sumRange_delta v.length i hi (fun j => v.getD i 0 * v.getD j 0 * c)]
    exact Int.mul_comm _ c
  rw [sumRange_congr v.length _ _ hinner, sumRange_mul_left, ← normSq_eq_sumRange]

/-- **Theorem 3 (Ramanujan Expander Spectral-Gap `L D L^T` Soundness)**:
    If `checkRamanujanCert cert = true`, then for EVERY vector `v` of length `cert.n`
    orthogonal to the all-ones vector (`sumInt v = 0`):
    1. `‖A v‖² ≤ cert.boundSq · ‖v‖²`, and
    2. `‖A v‖² ≤ 4 · (cert.degree - 1) · ‖v‖²` (exact Ramanujan bound `λ₂ ≤ 2√(d-1)`!). -/
theorem ramanujan_spectral_gap_cert_sound (cert : RamanujanSpecCert)
    (hcert : checkRamanujanCert cert = true)
    (v : List Int) (hvlen : v.length = cert.n) (horth : sumInt v = 0) :
    normSq (adjVecMul cert.adj v) ≤ cert.boundSq * normSq v ∧
      normSq (adjVecMul cert.adj v) ≤ 4 * ((cert.degree : Int) - 1) * normSq v := by
  unfold checkRamanujanCert at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true] at hcert
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, hscale⟩, hram⟩, _⟩, hadjRows⟩, _⟩, hdl⟩, hdiagNN⟩, hcolLen⟩, hmatEq⟩ := hcert
  have hrowsV : ∀ row ∈ cert.adj, row.length = v.length := by
    intro row hrow
    have hr := hadjRows row hrow
    rw [hr.1.1, hvlen]
  have hdiagV : ∀ d ∈ cert.sosDiag, d ≥ 0 := fun d hd => hdiagNN d hd
  have hcolsV : ∀ col ∈ cert.sosCols, col.length = v.length := by
    intro col hcol
    rw [hcolLen col hcol, hvlen]
  -- Evaluate the exact matrix identity as a quadratic form on `v`:
  have hqf_eq :
      sumRange v.length (fun i =>
        sumRange v.length (fun j =>
          v.getD i 0 * v.getD j 0 *
            (cert.scale * ((if i = j then cert.boundSq else 0) - ataEntry cert.adj i j) +
              cert.allOnesCoeff))) =
      sumRange v.length (fun i =>
        sumRange v.length (fun j =>
          v.getD i 0 * v.getD j 0 * ldltGramEntry cert.sosDiag cert.sosCols i j)) := by
    apply sumRange_congr
    intro i hi
    apply sumRange_congr
    intro j hj
    have hi' : i ∈ List.range cert.n := List.mem_range.mpr (hvlen ▸ hi)
    have hj' : j ∈ List.range cert.n := List.mem_range.mpr (hvlen ▸ hj)
    have hij := hmatEq i hi' j hj'
    rw [hij]
  -- RHS ≥ 0 by PSD `L D L^T` factorization.
  have hrhs_nn :
      0 ≤ sumRange v.length (fun i =>
        sumRange v.length (fun j =>
          v.getD i 0 * v.getD j 0 * ldltGramEntry cert.sosDiag cert.sosCols i j)) :=
    double_sum_ldlt_nonneg cert.sosDiag cert.sosCols v hdl hdiagV hcolsV
  -- Simplify LHS into `cert.scale * (cert.boundSq * normSq v - normSq (A v)) + cert.allOnesCoeff * (sumInt v)^2`.
  have hlhs_simp :
      sumRange v.length (fun i =>
        sumRange v.length (fun j =>
          v.getD i 0 * v.getD j 0 *
            (cert.scale * ((if i = j then cert.boundSq else 0) - ataEntry cert.adj i j) +
              cert.allOnesCoeff))) =
      cert.scale * (cert.boundSq * normSq v - normSq (adjVecMul cert.adj v)) +
        cert.allOnesCoeff * (sumInt v * sumInt v) := by
    have hstep :
        sumRange v.length (fun i =>
          sumRange v.length (fun j =>
            v.getD i 0 * v.getD j 0 *
              (cert.scale * ((if i = j then cert.boundSq else 0) - ataEntry cert.adj i j) +
                cert.allOnesCoeff))) =
        cert.scale *
          (sumRange v.length (fun i =>
            sumRange v.length (fun j =>
              v.getD i 0 * v.getD j 0 * (if i = j then cert.boundSq else 0))) -
           sumRange v.length (fun i =>
            sumRange v.length (fun j =>
              v.getD i 0 * v.getD j 0 * ataEntry cert.adj i j))) +
        cert.allOnesCoeff *
          sumRange v.length (fun i =>
            sumRange v.length (fun j => v.getD i 0 * v.getD j 0)) := by
      rw [← sumRange_sub, ← sumRange_mul_left, ← sumRange_mul_left, ← sumRange_add]
      apply sumRange_congr
      intro i _
      rw [← sumRange_sub, ← sumRange_mul_left, ← sumRange_mul_left, ← sumRange_add]
      apply sumRange_congr
      intro j _
      have hterm :
          v.getD i 0 * v.getD j 0 *
              (cert.scale * ((if i = j then cert.boundSq else 0) - ataEntry cert.adj i j) +
                cert.allOnesCoeff) =
          cert.scale *
              (v.getD i 0 * v.getD j 0 * (if i = j then cert.boundSq else 0) -
               v.getD i 0 * v.getD j 0 * ataEntry cert.adj i j) +
            cert.allOnesCoeff * (v.getD i 0 * v.getD j 0) := by
        let a := v.getD i 0 * v.getD j 0
        let x := if i = j then cert.boundSq else 0
        let y := ataEntry cert.adj i j
        show a * (cert.scale * (x - y) + cert.allOnesCoeff) =
          cert.scale * (a * x - a * y) + cert.allOnesCoeff * a
        rw [Int.mul_add, Int.mul_comm a cert.allOnesCoeff,
          ← Int.mul_assoc a cert.scale, Int.mul_comm a cert.scale,
          Int.mul_assoc cert.scale, Int.mul_sub]
      exact hterm
    rw [hstep, double_sum_identity v cert.boundSq, double_sum_ata cert.adj v hrowsV,
      double_sum_all_ones v]
  rw [← hqf_eq, hlhs_simp, horth] at hrhs_nn
  simp only [Int.mul_zero, Int.add_zero] at hrhs_nn
  -- Since `cert.scale > 0` and `0 ≤ cert.scale * (boundSq * ‖v‖² - ‖A v‖²)`, we get `‖A v‖² ≤ boundSq * ‖v‖²`!
  have hgap : 0 ≤ cert.boundSq * normSq v - normSq (adjVecMul cert.adj v) := by
    by_cases hneg : cert.boundSq * normSq v - normSq (adjVecMul cert.adj v) < 0
    · have hprod : cert.scale * (cert.boundSq * normSq v - normSq (adjVecMul cert.adj v)) < 0 :=
        Int.mul_neg_of_pos_of_neg hscale hneg
      omega
    · omega
  have h1 : normSq (adjVecMul cert.adj v) ≤ cert.boundSq * normSq v := by omega
  have h2 : cert.boundSq * normSq v ≤ 4 * ((cert.degree : Int) - 1) * normSq v :=
    Int.mul_le_mul_of_nonneg_right hram (normSq_nonneg v)
  exact ⟨h1, Int.le_trans h1 h2⟩

/-- Concrete 8-vertex, 4-regular non-bipartite Ramanujan circulant expander `C_8(1, 2)`:
    eigenvalues `{4, √2, √2, 0, -√2, -√2, -2, -2}` → `λ₂² = 4 ≤ 4*(4 - 1) = 12`. -/
def ramanujanC8Adj : List (List Int) :=
  [ [0, 1, 1, 0, 0, 0, 1, 1],
    [1, 0, 1, 1, 0, 0, 0, 1],
    [1, 1, 0, 1, 1, 0, 0, 0],
    [0, 1, 1, 0, 1, 1, 0, 0],
    [0, 0, 1, 1, 0, 1, 1, 0],
    [0, 0, 0, 1, 1, 0, 1, 1],
    [1, 0, 0, 0, 1, 1, 0, 1],
    [1, 1, 0, 0, 0, 1, 1, 0] ]

/-- Exact integer `L D L^T` spectral-gap certificate for `C_8(1, 2)` certifying
    `6 · (4 · I - Aᵀ A) + 12 · J = L D Lᵀ` (exact tight bound `boundSq = 4 ≤ 12`). -/
def ramanujanC8Cert : RamanujanSpecCert :=
  { n := 8
    degree := 4
    scale := 6
    boundSq := 4
    allOnesCoeff := 12
    adj := ramanujanC8Adj
    sosDiag := [3, 3, 1, 1, 8, 8]
    sosCols :=
      [ [2, 0, 1, 0, 0, 0, 1, 0],
        [0, 2, 0, 1, 0, 0, 0, 1],
        [0, 0, 3, 0, 2, 0, -1, 0],
        [0, 0, 0, 3, 0, 2, 0, -1],
        [0, 0, 0, 0, 1, 0, 1, 0],
        [0, 0, 0, 0, 0, 1, 0, 1] ] }

theorem ramanujanC8Cert_valid : checkRamanujanCert ramanujanC8Cert = true := by decide

/-! ## 4. Black-White Pebble-Game Register & Rematerialization Schedule Soundness -/

/-- Expression DAG node for register-budgeted pebble-game scheduling. -/
inductive PebbleDagOp where
  | input (idx : Nat)
  | const (val : Int)
  | add (a b : Nat)
  | sub (a b : Nat)
  | mul (a b : Nat)
  deriving Repr, DecidableEq

/-- One step of a register-machine pebble schedule (supports rematerialization:
    overwriting a register frees its pebble, and any node may be recomputed later
    when its inputs are pebbled). -/
inductive PebbleStep where
  | compute (node : Nat) (reg : Nat)
  | clear (reg : Nat)
  deriving Repr, DecidableEq

/-- Evaluate a single `PebbleDagOp` against an array of already-computed node values. -/
def evalPebbleOp (inp vals : List Int) : PebbleDagOp → Int
  | .input idx => inp.getD idx 0
  | .const c => c
  | .add a b => vals.getD a 0 + vals.getD b 0
  | .sub a b => vals.getD a 0 - vals.getD b 0
  | .mul a b => vals.getD a 0 * vals.getD b 0

/-- Reference `O(|V|)` bottom-up DAG evaluation producing the value of every node `0 .. |V|-1`. -/
def evalDagMemoAux (dag : List PebbleDagOp) (inp : List Int) (vals : List Int) : List Int :=
  match dag with
  | [] => vals
  | op :: rest => evalDagMemoAux rest inp (vals ++ [evalPebbleOp inp vals op])

def evalDagMemo (dag : List PebbleDagOp) (inp : List Int) : List Int :=
  evalDagMemoAux dag inp []

/-- Acyclicity check: every binary operand index strictly precedes its node index. -/
def dagAcyclicFrom (idx : Nat) : List PebbleDagOp → Bool
  | [] => true
  | op :: rest =>
    let ok := match op with
      | .input _ => true
      | .const _ => true
      | .add a b => decide (a < idx) && decide (b < idx)
      | .sub a b => decide (a < idx) && decide (b < idx)
      | .mul a b => decide (a < idx) && decide (b < idx)
    ok && dagAcyclicFrom (idx + 1) rest

def dagAcyclic (dag : List PebbleDagOp) : Bool :=
  dagAcyclicFrom 0 dag

/-- Register file modeled as a fixed-length vector of `R` slots:
    `live : List (Option Nat)` maps each register `r < R` to the DAG node id
    currently pebbled in `r` (so peak live pebbles is structurally bounded by `R`!). -/
def findPebbledReg (live : List (Option Nat)) (node : Nat) : Option Nat :=
  let rec go (idx : Nat) : List (Option Nat) → Option Nat
    | [] => none
    | some n :: rest => if n == node then some idx else go (idx + 1) rest
    | none :: rest => go (idx + 1) rest
  go 0 live

/-- Check whether all operands of `op` are currently pebbled in `live`. -/
def opInputsReady (live : List (Option Nat)) : PebbleDagOp → Bool
  | .input _ => true
  | .const _ => true
  | .add a b => (findPebbledReg live a).isSome && (findPebbledReg live b).isSome
  | .sub a b => (findPebbledReg live a).isSome && (findPebbledReg live b).isSome
  | .mul a b => (findPebbledReg live a).isSome && (findPebbledReg live b).isSome

/-- Simulate a single pebble step on the abstract pebble map `live` (length `R`). -/
def checkPebbleStep (dag : List PebbleDagOp) (R : Nat)
    (live : List (Option Nat)) (step : PebbleStep) : Option (List (Option Nat)) :=
  match step with
  | .clear reg =>
    if reg < R then some (live.set reg none) else none
  | .compute node reg =>
    if reg < R then
      match dag[node]? with
      | none => none
      | some op =>
        if opInputsReady live op then some (live.set reg (some node)) else none
    else none

/-- Check an entire pebble schedule under register budget `R`, returning the final
    register index holding `root` if valid. -/
def checkPebbleScheduleLoop (dag : List PebbleDagOp) (R : Nat)
    (live : List (Option Nat)) : List PebbleStep → Option (List (Option Nat))
  | [] => some live
  | s :: rest =>
    match checkPebbleStep dag R live s with
    | none => none
    | some live' => checkPebbleScheduleLoop dag R live' rest

def checkPebbleSchedule (dag : List PebbleDagOp) (sched : List PebbleStep)
    (R : Nat) (root : Nat) : Bool :=
  dagAcyclic dag &&
  decide (root < dag.length) &&
  match checkPebbleScheduleLoop dag R (List.replicate R none) sched with
  | none => false
  | some liveFinal => (findPebbledReg liveFinal root).isSome

/-- Evaluate a single `PebbleDagOp` reading ONLY from the `R` live registers. -/
def evalPebbleOpReg (inp : List Int) (live : List (Option Nat)) (regs : List Int) :
    PebbleDagOp → Int
  | .input idx => inp.getD idx 0
  | .const c => c
  | .add a b =>
    regs.getD ((findPebbledReg live a).getD 0) 0 + regs.getD ((findPebbledReg live b).getD 0) 0
  | .sub a b =>
    regs.getD ((findPebbledReg live a).getD 0) 0 - regs.getD ((findPebbledReg live b).getD 0) 0
  | .mul a b =>
    regs.getD ((findPebbledReg live a).getD 0) 0 * regs.getD ((findPebbledReg live b).getD 0) 0

/-- Concrete register-machine execution of a pebble schedule with `R` integer registers
    and parallel pebble tags `live` (so `execPebbleSchedule` reads ONLY from the `R` live
    registers — zero hidden memory/cache!). -/
def execPebbleStep (dag : List PebbleDagOp) (inp : List Int)
    (st : List (Option Nat) × List Int) (step : PebbleStep) :
    List (Option Nat) × List Int :=
  let (live, regs) := st
  match step with
  | .clear reg => (live.set reg none, regs)
  | .compute node reg =>
    match dag[node]? with
    | none => st
    | some op =>
      (live.set reg (some node), regs.set reg (evalPebbleOpReg inp live regs op))

def execPebbleLoop (dag : List PebbleDagOp) (inp : List Int)
    (st : List (Option Nat) × List Int) : List PebbleStep → List (Option Nat) × List Int
  | [] => st
  | s :: rest => execPebbleLoop dag inp (execPebbleStep dag inp st s) rest

def execPebbleSchedule (dag : List PebbleDagOp) (inp : List Int)
    (sched : List PebbleStep) (R : Nat) (root : Nat) : Int :=
  let (liveFinal, regsFinal) :=
    execPebbleLoop dag inp (List.replicate R none, List.replicate R 0) sched
  match findPebbledReg liveFinal root with
  | some r => regsFinal.getD r 0
  | none => 0

/-! ### Soundness lemmas for `pebble_schedule_sound` -/

private theorem evalDagMemoAux_prefix (dag : List PebbleDagOp) (inp vals : List Int)
    (k : Nat) (hk : k < vals.length) :
    (evalDagMemoAux dag inp vals).getD k 0 = vals.getD k 0 := by
  induction dag generalizing vals with
  | nil => rfl
  | cons op rest ih =>
    simp only [evalDagMemoAux]
    have hlt : k < (vals ++ [evalPebbleOp inp vals op]).length := by simp; omega
    rw [ih (vals ++ [evalPebbleOp inp vals op]) hlt]
    rw [List.getD_eq_getElem?_getD, List.getElem?_append_left hk, ← List.getD_eq_getElem?_getD]

private theorem evalDagMemoAux_step (dag : List PebbleDagOp) (inp vals : List Int)
    (node : Nat) (op : PebbleDagOp)
    (hget : dag[node]? = some op)
    (hacyc : dagAcyclicFrom vals.length dag = true) :
    (evalDagMemoAux dag inp vals).getD (vals.length + node) 0 =
      evalPebbleOp inp (evalDagMemoAux dag inp vals) op := by
  induction dag generalizing vals node with
  | nil => simp at hget
  | cons hd tl ih =>
    simp only [dagAcyclicFrom, Bool.and_eq_true] at hacyc
    obtain ⟨hhd, htl⟩ := hacyc
    cases node with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hget
      subst hget
      simp only [Nat.add_zero, evalDagMemoAux]
      have hlen : vals.length < (vals ++ [evalPebbleOp inp vals hd]).length := by simp
      have hval : (evalDagMemoAux tl inp (vals ++ [evalPebbleOp inp vals hd])).getD vals.length 0 =
          evalPebbleOp inp vals hd := by
        rw [evalDagMemoAux_prefix tl inp (vals ++ [evalPebbleOp inp vals hd]) vals.length hlen]
        rw [List.getD_eq_getElem?_getD, List.getElem?_append_right (Nat.le_refl _)]
        simp
      rw [hval]
      cases hd with
      | input idx => rfl
      | const c => rfl
      | add a b =>
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hhd
        simp only [evalPebbleOp]
        have ha : a < (vals ++ [vals.getD a 0 + vals.getD b 0]).length := by simp; omega
        have hb : b < (vals ++ [vals.getD a 0 + vals.getD b 0]).length := by simp; omega
        rw [evalDagMemoAux_prefix tl inp _ a ha, evalDagMemoAux_prefix tl inp _ b hb]
        simp only [List.getD_eq_getElem?_getD, List.getElem?_append_left hhd.1,
          List.getElem?_append_left hhd.2]
      | sub a b =>
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hhd
        simp only [evalPebbleOp]
        have ha : a < (vals ++ [vals.getD a 0 - vals.getD b 0]).length := by simp; omega
        have hb : b < (vals ++ [vals.getD a 0 - vals.getD b 0]).length := by simp; omega
        rw [evalDagMemoAux_prefix tl inp _ a ha, evalDagMemoAux_prefix tl inp _ b hb]
        simp only [List.getD_eq_getElem?_getD, List.getElem?_append_left hhd.1,
          List.getElem?_append_left hhd.2]
      | mul a b =>
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hhd
        simp only [evalPebbleOp]
        have ha : a < (vals ++ [vals.getD a 0 * vals.getD b 0]).length := by simp; omega
        have hb : b < (vals ++ [vals.getD a 0 * vals.getD b 0]).length := by simp; omega
        rw [evalDagMemoAux_prefix tl inp _ a ha, evalDagMemoAux_prefix tl inp _ b hb]
        simp only [List.getD_eq_getElem?_getD, List.getElem?_append_left hhd.1,
          List.getElem?_append_left hhd.2]
    | succ m =>
      simp only [List.getElem?_cons_succ] at hget
      simp only [evalDagMemoAux]
      have hlen' : (vals ++ [evalPebbleOp inp vals hd]).length = vals.length + 1 := by simp
      have hih := ih (vals ++ [evalPebbleOp inp vals hd]) m hget (by rw [hlen']; exact htl)
      have hidx : vals.length + (m + 1) = (vals ++ [evalPebbleOp inp vals hd]).length + m := by
        rw [hlen']; omega
      rw [hidx]
      exact hih

private theorem evalDagMemo_eq (dag : List PebbleDagOp) (inp : List Int)
    (hacyc : dagAcyclic dag = true) (node : Nat) (op : PebbleDagOp)
    (hget : dag[node]? = some op) :
    (evalDagMemo dag inp).getD node 0 = evalPebbleOp inp (evalDagMemo dag inp) op := by
  simpa [evalDagMemo] using evalDagMemoAux_step dag inp [] node op hget hacyc

private theorem findPebbledReg_go_sound (live : List (Option Nat)) (node base r : Nat)
    (h : findPebbledReg.go node base live = some r) :
    base ≤ r ∧ r < base + live.length ∧ live[r - base]? = some (some node) := by
  induction live generalizing base with
  | nil => simp [findPebbledReg.go] at h
  | cons x rest ih =>
    cases x with
    | none =>
      simp only [findPebbledReg.go] at h
      obtain ⟨h1, h2, h3⟩ := ih (base + 1) h
      have hpos : r - base = (r - (base + 1)) + 1 := by omega
      refine ⟨by omega, by simp; omega, ?_⟩
      rw [hpos, List.getElem?_cons_succ]
      exact h3
    | some n =>
      simp only [findPebbledReg.go] at h
      by_cases hne : (n == node) = true
      · simp only [hne, ↓reduceIte, Option.some.injEq] at h
        have heqn : n = node := beq_iff_eq.mp hne
        subst h; subst heqn
        refine ⟨Nat.le_refl _, by simp, ?_⟩
        simp
      · simp only [hne, Bool.false_eq_true, ↓reduceIte] at h
        obtain ⟨h1, h2, h3⟩ := ih (base + 1) h
        have hpos : r - base = (r - (base + 1)) + 1 := by omega
        refine ⟨by omega, by simp; omega, ?_⟩
        rw [hpos, List.getElem?_cons_succ]
        exact h3

private theorem findPebbledReg_sound (live : List (Option Nat)) (node r : Nat)
    (h : findPebbledReg live node = some r) :
    r < live.length ∧ live[r]? = some (some node) := by
  obtain ⟨_, h2, h3⟩ := findPebbledReg_go_sound live node 0 r h
  exact ⟨by omega, by simpa using h3⟩

/-- Invariant tying the `R`-register machine state `(live, regs)` to `evalDagMemo dag inp`:
    both arrays have length `R` (so at most `R` live pebbles can ever exist!) and every
    pebbled register holds the exact reference DAG value of its pebbled node. -/
private def PebbleInv (dag : List PebbleDagOp) (inp : List Int) (R : Nat)
    (live : List (Option Nat)) (regs : List Int) : Prop :=
  live.length = R ∧ regs.length = R ∧
    ∀ r n, live[r]? = some (some n) → regs.getD r 0 = (evalDagMemo dag inp).getD n 0

private theorem pebble_step_preserves (dag : List PebbleDagOp) (inp : List Int) (R : Nat)
    (hacyc : dagAcyclic dag = true)
    (live live' : List (Option Nat)) (regs : List Int) (step : PebbleStep)
    (hinv : PebbleInv dag inp R live regs)
    (hchk : checkPebbleStep dag R live step = some live') :
    let (liveExec, regsExec) := execPebbleStep dag inp (live, regs) step
    liveExec = live' ∧ PebbleInv dag inp R live' regsExec := by
  obtain ⟨hlLen, hrLen, hagree⟩ := hinv
  cases step with
  | clear reg =>
    unfold checkPebbleStep at hchk
    by_cases hreg : reg < R
    · simp only [hreg, ↓reduceIte, Option.some.injEq] at hchk
      subst hchk
      dsimp only [execPebbleStep]
      refine ⟨rfl, by simp [hlLen], hrLen, ?_⟩
      intro r n hr
      by_cases hrr : r = reg
      · subst hrr
        have hrlt : r < live.length := by omega
        rw [List.getElem?_set_self hrlt] at hr
        simp at hr
      · rw [List.getElem?_set_ne (Ne.symm hrr)] at hr
        exact hagree r n hr
    · simp [hreg] at hchk
  | compute node reg =>
    unfold checkPebbleStep at hchk
    by_cases hreg : reg < R
    · simp only [hreg, ↓reduceIte] at hchk
      cases hget : dag[node]? with
      | none => simp [hget] at hchk
      | some op =>
        simp only [hget] at hchk
        cases hready : opInputsReady live op with
        | false => simp [hready] at hchk
        | true =>
          simp only [hready, ↓reduceIte, Option.some.injEq] at hchk
          subst hchk
          dsimp only [execPebbleStep]
          rw [hget]
          dsimp only
          have hvalEq :
              evalPebbleOpReg inp live regs op = (evalDagMemo dag inp).getD node 0 := by
            rw [evalDagMemo_eq dag inp hacyc node op hget]
            cases op with
            | input idx => rfl
            | const c => rfl
            | add a b =>
              simp only [opInputsReady, Bool.and_eq_true, Option.isSome_iff_exists] at hready
              obtain ⟨⟨ra, hra⟩, ⟨rb, hrb⟩⟩ := hready
              simp only [evalPebbleOpReg, evalPebbleOp, hra, hrb, Option.getD_some]
              rw [hagree ra a (findPebbledReg_sound live a ra hra).2,
                hagree rb b (findPebbledReg_sound live b rb hrb).2]
            | sub a b =>
              simp only [opInputsReady, Bool.and_eq_true, Option.isSome_iff_exists] at hready
              obtain ⟨⟨ra, hra⟩, ⟨rb, hrb⟩⟩ := hready
              simp only [evalPebbleOpReg, evalPebbleOp, hra, hrb, Option.getD_some]
              rw [hagree ra a (findPebbledReg_sound live a ra hra).2,
                hagree rb b (findPebbledReg_sound live b rb hrb).2]
            | mul a b =>
              simp only [opInputsReady, Bool.and_eq_true, Option.isSome_iff_exists] at hready
              obtain ⟨⟨ra, hra⟩, ⟨rb, hrb⟩⟩ := hready
              simp only [evalPebbleOpReg, evalPebbleOp, hra, hrb, Option.getD_some]
              rw [hagree ra a (findPebbledReg_sound live a ra hra).2,
                hagree rb b (findPebbledReg_sound live b rb hrb).2]
          refine ⟨rfl, by simp [hlLen], by simp [hrLen], ?_⟩
          intro r n hr
          by_cases hrr : r = reg
          · subst hrr
            have hrlt : r < live.length := by omega
            have hrltr : r < regs.length := by omega
            rw [List.getElem?_set_self hrlt] at hr
            simp only [Option.some.injEq] at hr
            subst hr
            rw [List.getD_eq_getElem?_getD, List.getElem?_set_self hrltr]
            simpa only [Option.getD_some] using hvalEq
          · rw [List.getElem?_set_ne (Ne.symm hrr)] at hr
            rw [List.getD_eq_getElem?_getD, List.getElem?_set_ne (Ne.symm hrr),
              ← List.getD_eq_getElem?_getD]
            exact hagree r n hr
    · simp [hreg] at hchk

private theorem pebble_loop_preserves (dag : List PebbleDagOp) (inp : List Int) (R : Nat)
    (hacyc : dagAcyclic dag = true)
    (sched : List PebbleStep)
    (live liveFinal : List (Option Nat)) (regs : List Int)
    (hinv : PebbleInv dag inp R live regs)
    (hchk : checkPebbleScheduleLoop dag R live sched = some liveFinal) :
    let (liveExec, regsExec) := execPebbleLoop dag inp (live, regs) sched
    liveExec = liveFinal ∧ PebbleInv dag inp R liveFinal regsExec := by
  induction sched generalizing live regs with
  | nil =>
    simp only [checkPebbleScheduleLoop, Option.some.injEq] at hchk
    subst hchk
    exact ⟨rfl, hinv⟩
  | cons s rest ih =>
    simp only [checkPebbleScheduleLoop] at hchk
    cases hst : checkPebbleStep dag R live s with
    | none => simp [hst] at hchk
    | some liveMid =>
      simp only [hst] at hchk
      have hstep := pebble_step_preserves dag inp R hacyc live liveMid regs s hinv hst
      simp only [execPebbleLoop]
      rcases hpair : execPebbleStep dag inp (live, regs) s with ⟨le, re⟩
      rw [hpair] at hstep
      dsimp only at hstep
      obtain ⟨hle, hinv'⟩ := hstep
      rw [hle]
      exact ih liveMid re hinv' hchk

/-- **Theorem 4 (Black-White Pebble-Game Register & Rematerialization Soundness)**:
    Every schedule certified by `checkPebbleSchedule dag sched R root = true` executes
    strictly within `R` live registers (enforcing peak register pressure `≤ R`, with
    full rematerialization support) and computes the exact DAG root value
    `(evalDagMemo dag inp).getD root 0` for ALL inputs `inp`. -/
theorem pebble_schedule_sound (dag : List PebbleDagOp) (sched : List PebbleStep)
    (R root : Nat) (inp : List Int)
    (hchk : checkPebbleSchedule dag sched R root = true) :
    execPebbleSchedule dag inp sched R root = (evalDagMemo dag inp).getD root 0 := by
  unfold checkPebbleSchedule at hchk
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hchk
  obtain ⟨⟨hacyc, _⟩, hloop⟩ := hchk
  cases hres : checkPebbleScheduleLoop dag R (List.replicate R none) sched with
  | none => simp [hres] at hloop
  | some liveFinal =>
    simp only [hres, Option.isSome_iff_exists] at hloop
    obtain ⟨rRoot, hrRoot⟩ := hloop
    have hinv0 : PebbleInv dag inp R (List.replicate R none) (List.replicate R 0) := by
      refine ⟨by simp, by simp, ?_⟩
      intro r n hr
      by_cases hlt : r < R
      · rw [List.getElem?_replicate] at hr
        simp [hlt] at hr
      · rw [List.getElem?_replicate] at hr
        simp [hlt] at hr
    have hfin := pebble_loop_preserves dag inp R hacyc sched
      (List.replicate R none) liveFinal (List.replicate R 0) hinv0 hres
    unfold execPebbleSchedule
    rcases hpair : execPebbleLoop dag inp (List.replicate R none, List.replicate R 0) sched with
      ⟨le, re⟩
    rw [hpair] at hfin
    dsimp only at hfin
    obtain ⟨hle, ⟨_, _, hagree⟩⟩ := hfin
    rw [hle]
    dsimp only
    rw [hrRoot]
    exact hagree rRoot root (findPebbledReg_sound liveFinal root rRoot hrRoot).2

/-! ## 5. Anti-Vacuity Positive + Negative Witnesses -/

/-- Sample DAG demonstrating rematerialization under tight register budget `R = 2`:
    - `0`: `input 0` (`x`)
    - `1`: `const 3`
    - `2`: `add 0 1` (`x + 3`)
    - `3`: `mul 2 2` (`(x + 3)^2`)
    - `4`: `add 3 0` (`(x + 3)^2 + x`) — notice `x` (node 0) is evicted to compute `3`,
      then **rematerialized** into reg 1 so peak registers stays `≤ 2`! -/
def sampleRematDag : List PebbleDagOp :=
  [ .input 0,
    .const 3,
    .add 0 1,
    .mul 2 2,
    .add 3 0 ]

/-- Certified 2-register rematerializing pebble schedule for `sampleRematDag`. -/
def sampleRematSched : List PebbleStep :=
  [ .compute 0 0,
    .compute 1 1,
    .compute 2 0,
    .compute 3 0,
    .compute 0 1,
    .compute 4 0 ]

/-- **Theorem 5 (Phase 12 Anti-Vacuity Positive + Negative Witnesses)**:
    Simultaneously verifies positive acceptance AND negative rejection across all
    four Phase 12 certification checkers:
    1. Symplectic leapfrog exact 3-step roundtrip on `BitVec 32` (`true`).
    2. Dirty-cell incremental stencil: valid mask (`true`) vs missing-dirty-bit mutant (`false`).
    3. Ramanujan `C_8(1, 2)` spectral-gap `L D L^T` cert: valid (`true`), overclaimed
       `boundSq = 3` (`false`), negative `sosDiag` (`false`), broken regularity (`false`).
    4. Black-White pebble schedule: valid `R = 2` rematerializing schedule (`true`),
       register-overflow `reg = 2 >= R` mutant (`false`), unpebbled-input mutant (`false`). -/
theorem phase12_anti_vacuity_witnesses :
    -- 1. Symplectic leapfrog exact 3-step roundtrip
    (let f : BitVec 32 → BitVec 32 := fun p => p + 7#32
     let g : BitVec 32 → BitVec 32 := fun q => (q <<< 1) ^^^ 13#32
     let s0 : BitVec 32 × BitVec 32 := (12345#32, 67890#32)
     leapfrogIterInv 3 f g (leapfrogIter 3 f g s0) == s0) = true ∧
    -- 2. Dirty-cell incremental stencil: positive + negative
    (let oldG : List Int := [1, 2, 3, 4, 5, 6]
     let newG : List Int := [1, 2, 9, 4, 5, 6]
     let goodDirty : Nat → Bool := fun i => i == 1 || i == 2 || i == 3
     let badDirty : Nat → Bool := fun i => i == 2
     checkDirtyCovers oldG newG goodDirty 6 == true &&
     checkDirtyCovers oldG newG badDirty 6 == false) = true ∧
    -- 3. Ramanujan C_8(1,2) spectral-gap cert: positive + 3 negative mutants
    (checkRamanujanCert ramanujanC8Cert == true &&
     checkRamanujanCert { ramanujanC8Cert with boundSq := 3 } == false &&
     checkRamanujanCert { ramanujanC8Cert with sosDiag := [-3, 3, 1, 1, 8, 8] } == false &&
     checkRamanujanCert { ramanujanC8Cert with degree := 3 } == false) = true ∧
    -- 4. Pebble-game register/rematerialization schedule: positive + 2 negative mutants
    (checkPebbleSchedule sampleRematDag sampleRematSched 2 4 == true &&
     checkPebbleSchedule sampleRematDag [.compute 0 0, .compute 1 2] 2 1 == false &&
     checkPebbleSchedule sampleRematDag [.compute 0 0, .clear 0, .compute 1 1, .compute 2 0] 2 2 == false) = true := by
  decide

end WrelaSpec
