/-
  WrelaSpec.DeclVerify — Phase 31 Part 1: Compile-Time Inductive `law` Proof Checker.

  Turns `.Wrela 2.0` `law` observers into zero-cost compile-time safety proofs checked by
  a small, total $O(n)$ Lean kernel checker (`checkInductiveLawCert`) with three certificate
  families:
  1. `FarkasInductiveCert` (Linear / Affine Farkas Certificate reusing `FrontierGeometry.lean`):
     non-negative integer Farkas multipliers certifying `Init(x₀) => I(x₀)`,
     `I(x) => I(M x + d)` identically for ALL `x ∈ ℤ^n`, and `I(x) => Law(x)` identically
     for ALL `x ∈ ℤ^n`.
  2. `SosLyapunovCert` (Polynomial Positivstellensatz SOS `L D L^T` Certificate reusing
     `FrontierGeometry.lean.sos_ldlt_nonneg`): exact integer `L D L^T` (`D ≥ 0`) Gram
     certificates proving quadratic/polynomial Lyapunov decay `V(T z) ≤ V(z)` and law
     implication `V(z) ≤ B => L(z) ≤ B_L` inductively for ALL `t ∈ ℕ`.
  3. `FluxConservationCert` (Algebraic Conservation Certificate directly over `.Wrela 2.0`
     `DeclProg`, `evalDeclStep`, and `evalDeclSteps`): verifies that a declared `law` checks
     `reduce(+, 0, for c: Dom => f[c]) == C` (including identity helpers like `SimWorld.Wrela`'s
     `energy_norm(x) { x }`) and that EVERY `dynamics` block modifies `f` EXCLUSIVELY via
     conserving `flux f[u -> v] = q` statements — proving exact mod-`2^32` sum conservation
     UNCONDITIONALLY for all `t ∈ ℕ` AND exact non-saturating `evalDeclLaw = some true` for
     all `t ∈ ℕ` when cells stay within `[0, maxCellVal]` with `card * maxCellVal < 2^31`!

  Kernel-checked theorems (zero `sorry`, axioms ⊆ `{propext, Quot.sound, Classical.choice}`):
  1. `farkasInductiveCert_sound`
  2. `sosLyapunovCert_sound`
  3. `fluxConservation_wrapSum32_invariant`
  4. `inductiveLawCert_sound`
  5. `staticallyProvedLaw_elision_sound`

  TCB hygiene: 100% pure total Lean 4; zero `sorry`, `admit`, `axiom`, `native_decide`,
  `Float`, `partial`, `unsafe`, `opaque`, `extern`.
-/
import WrelaSpec.FrontierGeometry
import WrelaSpec.DeclLower
import WrelaSpec.DeclPipeline

namespace WrelaSpec

/-! ## 1. Exact Matrix / Vector Algebra Helpers (Reusing `FrontierGeometry`) -/

/-- Matrix transpose for `rows × cols` rectangular `List (List Int)`. -/
def matTranspose (cols : Nat) (M : List (List Int)) : List (List Int) :=
  (List.range cols).map (fun j => M.map (fun row => row.getD j 0))

/-- Matrix-matrix product `A * B` where `B` has `bCols` columns. -/
def matMul (bCols : Nat) (A B : List (List Int)) : List (List Int) :=
  let Bt := matTranspose bCols B
  A.map (fun rA => Bt.map (fun cB => dotIntList rA cB))

/-- Matrix subtraction `A - B = matAdd A (matScale (-1) B)`. -/
def matSub (A B : List (List Int)) : List (List Int) :=
  matAdd A (matScale (-1) B)

/-- Vector-matrix product `a^T * M` (`M` has `cols` columns), represented as `List Int`. -/
def vecMatMul (cols : Nat) (a : List Int) (M : List (List Int)) : List Int :=
  (matTranspose cols M).map (fun col => dotIntList a col)

/-- Check that `M` is a `rows × cols` matrix. -/
def isRectMat (rows cols : Nat) (M : List (List Int)) : Bool :=
  decide (M.length = rows) && M.all (fun r => decide (r.length = cols))

private theorem list_getD_eq_getElem_of_lt {α : Type} (xs : List α) (j : Nat) (d : α)
    (hj : j < xs.length) : xs.getD j d = xs[j] := by
  induction xs generalizing j with
  | nil => simp at hj
  | cons x xs ih =>
      cases j with
      | zero => rfl
      | succ j' =>
          simp only [List.length_cons] at hj
          exact ih j' (by omega)

private theorem dotIntList_eq_sum_range : ∀ (as bs : List Int), as.length = bs.length →
    dotIntList as bs = ((List.range as.length).map (fun j => as.getD j 0 * bs.getD j 0)).foldl (· + ·) 0 := by
  have hfold_add : ∀ (xs : List Int) (acc : Int),
      xs.foldl (· + ·) acc = acc + xs.foldl (· + ·) 0 := by
    intro xs
    induction xs with
    | nil => intro acc; simp
    | cons y ys ih =>
        intro acc
        simp only [List.foldl_cons, Int.zero_add]
        rw [ih (acc + y), ih y]; omega
  intro as
  induction as with
  | nil =>
      intro bs hlen
      cases bs with
      | nil => rfl
      | cons _ _ => simp at hlen
  | cons a as ih =>
      intro bs hlen
      cases bs with
      | nil => simp at hlen
      | cons b bs =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
          simp only [dotIntList, List.length_cons, List.range_succ_eq_map, List.map_cons,
            List.map_map, List.getD_cons_zero, List.foldl_cons, Int.zero_add]
          rw [hfold_add _ (a * b), ih bs hlen]
          congr 1

private theorem foldl_add_comm_range (m n : Nat) (f : Nat → Nat → Int) :
    ((List.range m).map (fun i => ((List.range n).map (fun j => f i j)).foldl (· + ·) 0)).foldl (· + ·) 0 =
    ((List.range n).map (fun j => ((List.range m).map (fun i => f i j)).foldl (· + ·) 0)).foldl (· + ·) 0 := by
  have hfold_add : ∀ (xs : List Int) (acc : Int),
      xs.foldl (· + ·) acc = acc + xs.foldl (· + ·) 0 := by
    intro xs
    induction xs with
    | nil => intro acc; simp
    | cons y ys ih =>
        intro acc
        simp only [List.foldl_cons, Int.zero_add]
        rw [ih (acc + y), ih y]; omega
  have hfold_snoc : ∀ (xs : List Int) (v : Int),
      (xs ++ [v]).foldl (· + ·) 0 = xs.foldl (· + ·) 0 + v := by
    intro xs v; rw [List.foldl_append]; rfl
  have hzip : ∀ (k : Nat) (g1 g2 : Nat → Int),
      ((List.range k).map (fun j => g1 j + g2 j)).foldl (· + ·) 0 =
      ((List.range k).map g1).foldl (· + ·) 0 + ((List.range k).map g2).foldl (· + ·) 0 := by
    intro k g1 g2
    induction k with
    | zero => simp
    | succ k' ih =>
        rw [List.range_succ, List.map_append, List.map_append, List.map_append,
          List.map_singleton, List.map_singleton, List.map_singleton,
          hfold_snoc, hfold_snoc, hfold_snoc, ih]
        omega
  induction m with
  | zero =>
      simp only [List.range_zero, List.map_nil, List.foldl_nil]
      symm
      induction n with
      | zero => rfl
      | succ n' ihn =>
          rw [List.range_succ, List.map_append, List.map_singleton, hfold_snoc, ihn]; omega
  | succ m' ihm =>
      have hlhs :
          ((List.range (m' + 1)).map (fun i => ((List.range n).map (fun j => f i j)).foldl (· + ·) 0)).foldl (· + ·) 0 =
          ((List.range m').map (fun i => ((List.range n).map (fun j => f i j)).foldl (· + ·) 0)).foldl (· + ·) 0 +
          ((List.range n).map (fun j => f m' j)).foldl (· + ·) 0 := by
        rw [List.range_succ, List.map_append, List.map_singleton, hfold_snoc]
      have hrhs : ∀ j,
          ((List.range (m' + 1)).map (fun i => f i j)).foldl (· + ·) 0 =
          ((List.range m').map (fun i => f i j)).foldl (· + ·) 0 + f m' j := by
        intro j
        rw [List.range_succ, List.map_append, List.map_singleton, hfold_snoc]
      rw [hlhs, ihm]
      have hmap : (List.range n).map (fun j => ((List.range (m' + 1)).map (fun i => f i j)).foldl (· + ·) 0) =
          (List.range n).map (fun j => ((List.range m').map (fun i => f i j)).foldl (· + ·) 0 + f m' j) := by
        apply List.map_congr_left; intro j _; exact hrhs j
      rw [hmap, hzip]

/-- Fundamental duality identity: `a · (M x) = (a^T M) · x` for all `a ∈ ℤ^r`, `M ∈ ℤ^{r×c}`, `x ∈ ℤ^c`. -/
theorem dotIntList_matVecMul (r c : Nat) (a : List Int) (M : List (List Int)) (x : List Int)
    (ha : a.length = r) (hM : isRectMat r c M = true) (hx : x.length = c) :
    dotIntList a (matVecMul M x) = dotIntList (vecMatMul c a M) x := by
  simp only [isRectMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hM
  rcases hM with ⟨hMr, hMc⟩
  have hfold_mul_l : ∀ (k : Nat) (u : Int) (g : Nat → Int),
      u * ((List.range k).map g).foldl (· + ·) 0 = ((List.range k).map (fun j => u * g j)).foldl (· + ·) 0 := by
    intro k u g
    induction k with
    | zero => simp
    | succ k' ih =>
        have hsnoc : ∀ (xs : List Int) (v : Int), (xs ++ [v]).foldl (· + ·) 0 = xs.foldl (· + ·) 0 + v := by
          intro xs v; rw [List.foldl_append]; rfl
        rw [List.range_succ, List.map_append, List.map_singleton, hsnoc, Int.mul_add, ih,
          List.map_append, List.map_singleton, hsnoc]
  have hfold_mul_r : ∀ (k : Nat) (u : Int) (g : Nat → Int),
      ((List.range k).map g).foldl (· + ·) 0 * u = ((List.range k).map (fun j => g j * u)).foldl (· + ·) 0 := by
    intro k u g
    induction k with
    | zero => simp
    | succ k' ih =>
        have hsnoc : ∀ (xs : List Int) (v : Int), (xs ++ [v]).foldl (· + ·) 0 = xs.foldl (· + ·) 0 + v := by
          intro xs v; rw [List.foldl_append]; rfl
        rw [List.range_succ, List.map_append, List.map_singleton, hsnoc, Int.add_mul, ih,
          List.map_append, List.map_singleton, hsnoc]
  have hmv_len : (matVecMul M x).length = r := by simp [matVecMul, hMr]
  have hvm_len : (vecMatMul c a M).length = c := by simp [vecMatMul, matTranspose]
  rw [dotIntList_eq_sum_range a (matVecMul M x) (by omega)]
  rw [dotIntList_eq_sum_range (vecMatMul c a M) x (by omega)]
  rw [ha, hvm_len]
  have hgetM : ∀ i < r, (matVecMul M x).getD i 0 =
      ((List.range c).map (fun j => (M.getD i []).getD j 0 * x.getD j 0)).foldl (· + ·) 0 := by
    intro i hi
    have hi' : i < (matVecMul M x).length := by omega
    rw [list_getD_eq_getElem_of_lt _ i 0 hi']
    simp only [matVecMul, List.getElem_map]
    have hri : M[i].length = c := hMc M[i] (List.getElem_mem _)
    have heqM : M.getD i [] = M[i] := by
      have hiM : i < M.length := by omega
      exact list_getD_eq_getElem_of_lt M i [] hiM
    rw [heqM, dotIntList_eq_sum_range M[i] x (by omega), hri]
  have hgetV : ∀ j < c, (vecMatMul c a M).getD j 0 =
      ((List.range r).map (fun i => a.getD i 0 * (M.getD i []).getD j 0)).foldl (· + ·) 0 := by
    intro j hj
    have hj' : j < (vecMatMul c a M).length := by omega
    rw [list_getD_eq_getElem_of_lt _ j 0 hj']
    simp only [vecMatMul, matTranspose, List.getElem_map, List.getElem_range]
    have hcolLen : (M.map (fun row => row.getD j 0)).length = r := by simp [hMr]
    rw [dotIntList_eq_sum_range a (M.map (fun row => row.getD j 0)) (by omega), ha]
    congr 1
    apply List.map_congr_left
    intro i hi
    have hilt : i < r := List.mem_range.mp hi
    have h1 : (M.map (fun row => row.getD j 0)).getD i 0 = (M.getD i []).getD j 0 := by
      have hilt1 : i < (M.map (fun row => row.getD j 0)).length := by omega
      have hilt2 : i < M.length := by omega
      rw [list_getD_eq_getElem_of_lt _ i 0 hilt1, list_getD_eq_getElem_of_lt M i [] hilt2, List.getElem_map]
    rw [h1]
  have hL : ((List.range r).map (fun i => a.getD i 0 * (matVecMul M x).getD i 0)).foldl (· + ·) 0 =
      ((List.range r).map (fun i =>
        ((List.range c).map (fun j => a.getD i 0 * ((M.getD i []).getD j 0 * x.getD j 0))).foldl (· + ·) 0)).foldl (· + ·) 0 := by
    congr 1
    apply List.map_congr_left
    intro i hi
    rw [hgetM i (List.mem_range.mp hi), hfold_mul_l]
  have hR : ((List.range c).map (fun j => (vecMatMul c a M).getD j 0 * x.getD j 0)).foldl (· + ·) 0 =
      ((List.range c).map (fun j =>
        ((List.range r).map (fun i => a.getD i 0 * (M.getD i []).getD j 0 * x.getD j 0)).foldl (· + ·) 0)).foldl (· + ·) 0 := by
    congr 1
    apply List.map_congr_left
    intro j hj
    rw [hgetV j (List.mem_range.mp hj), hfold_mul_r]
  rw [hL, hR, foldl_add_comm_range]
  congr 1; apply List.map_congr_left; intro j _; congr 1; apply List.map_congr_left; intro i _
  exact (Int.mul_assoc _ _ _).symm

/-- Quadratic form pullback identity: `(T z)^T P (T z) = z^T (T^T P T) z`. -/
theorem quadForm_pullback (dim : Nat) (P T : List (List Int)) (z : List Int)
    (hP : isRectMat dim dim P = true) (hT : isRectMat dim dim T = true) (hz : z.length = dim) :
    quadForm P (matVecMul T z) = quadForm (matMul dim (matTranspose dim T) (matMul dim P T)) z := by
  have hP0 := hP; have hT0 := hT
  simp only [isRectMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hP hT
  rcases hP with ⟨hPr, hPc⟩
  rcases hT with ⟨hTr, hTc⟩
  have hTz_len : (matVecMul T z).length = dim := by simp [matVecMul, hTr]
  have hPT_rect : isRectMat dim dim (matMul dim P T) = true := by
    simp only [isRectMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, matMul,
      List.length_map, hPr, true_and]
    intro r hr
    rcases List.mem_map.mp hr with ⟨_, _, rfl⟩
    simp [matTranspose]
  have hPTz : matVecMul P (matVecMul T z) = matVecMul (matMul dim P T) z := by
    apply List.ext_getElem
    · simp [matVecMul, matMul, hPr]
    · intro i h1 h2
      have hiP : i < P.length := by simp [matVecMul] at h1; exact h1
      simp only [matVecMul, matMul, List.getElem_map]
      have hri : (P[i]'hiP).length = dim := hPc (P[i]'hiP) (List.getElem_mem _)
      exact dotIntList_matVecMul dim dim (P[i]'hiP) T z hri hT0 hz
  have hTt_rect : isRectMat dim dim (matTranspose dim T) = true := by
    simp only [isRectMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, matTranspose,
      List.length_map, List.length_range, true_and]
    intro r hr
    rcases List.mem_map.mp hr with ⟨_, _, rfl⟩
    simp [hTr]
  have hTtPTz : vecMatMul dim (matVecMul (matMul dim P T) z) T =
      matVecMul (matMul dim (matTranspose dim T) (matMul dim P T)) z := by
    have hmv_len : (matVecMul (matMul dim P T) z).length = dim := by
      simp [matVecMul, matMul, hPr]
    -- Show each entry `j` of both vectors equals `dotIntList (T^T[j]) (matVecMul (P*T) z)`
    apply List.ext_getElem
    · simp [vecMatMul, matVecMul, matMul, matTranspose]
    · intro j h1 h2
      simp only [vecMatMul, matVecMul, matMul, matTranspose, List.getElem_map, List.getElem_range]
      have hcol_len : (T.map (fun row => row.getD j 0)).length = dim := by simp [hTr]
      have hcomm : ∀ (u v : List Int), u.length = v.length → dotIntList u v = dotIntList v u := by
        intro u
        induction u with
        | nil => intro v hv; cases v <;> simp at hv ⊢
        | cons a as ih =>
            intro v hv
            cases v with
            | nil => simp at hv
            | cons b bs =>
                simp only [List.length_cons, Nat.add_right_cancel_iff] at hv
                simp [dotIntList, ih bs hv, Int.mul_comm]
      rw [hcomm _ _ (by simp [hPr, hTr])]
      have hd := dotIntList_matVecMul dim dim (T.map (fun row => row.getD j 0)) (matMul dim P T) z
        hcol_len hPT_rect hz
      exact hd
  unfold quadForm
  rw [hPTz]
  have hcomm : ∀ (u v : List Int), u.length = v.length → dotIntList u v = dotIntList v u := by
    intro u
    induction u with
    | nil => intro v hv; cases v <;> simp at hv ⊢
    | cons a as ih =>
        intro v hv
        cases v with
        | nil => simp at hv
        | cons b bs =>
            simp only [List.length_cons, Nat.add_right_cancel_iff] at hv
            simp [dotIntList, ih bs hv, Int.mul_comm]
  have hmv_len : (matVecMul (matMul dim P T) z).length = dim := by
    simp [matVecMul, matMul, hPr]
  rw [hcomm (matVecMul T z) _ (by omega)]
  rw [dotIntList_matVecMul dim dim _ T z hmv_len hT0 hz]
  rw [hTtPTz]
  exact hcomm _ z (by simp [matVecMul, matMul, matTranspose, hz])

/-! ## 2. Family 1: Linear / Affine Farkas Inductive Certificate (`FarkasInductiveCert`) -/

/-- Exact integer Farkas inductive certificate over an affine dynamical system
    `x_{t+1} = stepMat · x_t + stepBias` with invariant conjunction `I(x) := ∀ inv ∈ invs, evalAff inv x ≥ 0`
    and target law `evalAff law x ≥ 0`. -/
structure FarkasInductiveCert where
  dim : Nat
  invs : List AffTerm
  stepMat : List (List Int)
  stepBias : List Int
  law : AffTerm
  initState : List Int
  stepCerts : List (List Int × Int) -- per invariant `j`: `(weights_j, denom_j)`
  lawWeights : List Int
  lawDenom : Int
  deriving Repr, DecidableEq

/-- One affine transition step `x' = M x + d`. -/
def affineStep (M : List (List Int)) (d x : List Int) : List Int :=
  addVecInt (matVecMul M x) d

/-- Iterated `t`-tick affine trajectory. -/
def iterAffineStep (M : List (List Int)) (d : List Int) : Nat → List Int → List Int
  | 0, x => x
  | t + 1, x => iterAffineStep M d t (affineStep M d x)

/-- Weighted sum of constants `∑_i w_i * c_i`. -/
def weightedSumConst : List Int → List AffTerm → Int
  | [], _ => 0
  | _, [] => 0
  | w :: ws, t :: ts => w * t.2 + weightedSumConst ws ts

/-- Check a single Farkas implication `denom * (target · x + targetC) - ∑ w_i (inv_i · x + invC_i) ≥ 0`
    identically for ALL `x ∈ ℤ^dim` (exact linear coefficient match + non-negative slack). -/
def checkFarkasImplies (dim : Nat) (invs : List AffTerm) (target : AffTerm)
    (weights : List Int) (denom : Int) : Bool :=
  decide (0 < denom) &&
  decide (weights.length = invs.length) &&
  decide (target.1.length = dim) &&
  invs.all (fun t => decide (t.1.length = dim)) &&
  weights.all (fun w => decide (0 ≤ w)) &&
  decide (scaleVecInt denom target.1 == weightedSumVec dim weights invs) &&
  decide (weightedSumConst weights invs ≤ denom * target.2)

private theorem dotIntList_weightedSumVec (dim : Nat) (ws : List Int) (ts : List AffTerm) (x : List Int)
    (hlen : ws.length = ts.length) (hts : ∀ t ∈ ts, t.1.length = dim) (hx : x.length = dim) :
    dotIntList (weightedSumVec dim ws ts) x + weightedSumConst ws ts =
    (List.zipWith (fun w t => w * evalAff t x) ws ts).foldl (· + ·) 0 := by
  have hfold_add : ∀ (xs : List Int) (acc : Int),
      xs.foldl (· + ·) acc = acc + xs.foldl (· + ·) 0 := by
    intro xs
    induction xs with
    | nil => intro acc; simp
    | cons y ys ih =>
        intro acc
        simp only [List.foldl_cons, Int.zero_add]
        rw [ih (acc + y), ih y]; omega
  have hwsLen : ∀ (ws' : List Int) (ts' : List AffTerm),
      ws'.length = ts'.length → (∀ t ∈ ts', t.1.length = dim) →
      (weightedSumVec dim ws' ts').length = dim := by
    intro ws'
    induction ws' with
    | nil => intro ts' h _; cases ts' with | nil => simp [weightedSumVec, zeroVecInt] | cons _ _ => simp at h
    | cons w ws'' ih =>
        intro ts' h hts'
        cases ts' with
        | nil => simp at h
        | cons t ts'' =>
            simp only [List.length_cons, Nat.add_right_cancel_iff] at h
            simp only [weightedSumVec]
            have ht1 : (scaleVecInt w t.1).length = dim := by
              simp [scaleVecInt, hts' t (by simp)]
            have ht2 : (weightedSumVec dim ws'' ts'').length = dim :=
              ih ts'' h (fun u hu => hts' u (by simp [hu]))
            rw [addVecInt_length _ _ (by omega), ht1]
  induction ws generalizing ts with
  | nil =>
      cases ts with
      | nil =>
          simp only [weightedSumVec, weightedSumConst, List.zipWith_nil_left, List.foldl_nil]
          have hz : ∀ (d : Nat) (ys : List Int), dotIntList (List.replicate d 0) ys = 0 := by
            intro d
            induction d with
            | zero => intro ys; simp [dotIntList]
            | succ d' ihd =>
                intro ys
                cases ys with
                | nil => simp [dotIntList]
                | cons _ tl => simp [List.replicate_succ, dotIntList, ihd tl]
          have hz0 : dotIntList (zeroVecInt dim) x = 0 := hz dim x
          omega
      | cons _ _ => simp at hlen
  | cons w ws ih =>
      cases ts with
      | nil => simp at hlen
      | cons t ts =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
          simp only [weightedSumVec, weightedSumConst, List.zipWith_cons_cons, List.foldl_cons, Int.zero_add]
          have ht1 : (scaleVecInt w t.1).length = x.length := by
            simp [scaleVecInt, hts t (by simp), hx]
          have ht2 : (weightedSumVec dim ws ts).length = x.length := by
            rw [hwsLen ws ts hlen (fun u hu => hts u (by simp [hu])), hx]
          rw [dotIntList_add_left _ _ x ht1 ht2, dotIntList_scale_left]
          rw [hfold_add _ (w * evalAff t x)]
          rw [← ih ts hlen (fun u hu => hts u (by simp [hu]))]
          unfold evalAff
          rw [Int.mul_add]
          omega

private theorem zipWith_nonneg_foldl (ws : List Int) (ts : List AffTerm) (x : List Int)
    (hw : ∀ w ∈ ws, 0 ≤ w) (ht : ∀ t ∈ ts, 0 ≤ evalAff t x) :
    0 ≤ (List.zipWith (fun w t => w * evalAff t x) ws ts).foldl (· + ·) 0 := by
  have hfold_add : ∀ (xs : List Int) (acc : Int),
      xs.foldl (· + ·) acc = acc + xs.foldl (· + ·) 0 := by
    intro xs
    induction xs with
    | nil => intro acc; simp
    | cons y ys ih =>
        intro acc
        simp only [List.foldl_cons, Int.zero_add]
        rw [ih (acc + y), ih y]; omega
  induction ws generalizing ts with
  | nil => simp
  | cons w ws ih =>
      cases ts with
      | nil => simp
      | cons t ts =>
          simp only [List.zipWith_cons_cons, List.foldl_cons, Int.zero_add]
          rw [hfold_add]
          have h1 : 0 ≤ w * evalAff t x := Int.mul_nonneg (hw w (by simp)) (ht t (by simp))
          have h2 : 0 ≤ (List.zipWith (fun w t => w * evalAff t x) ws ts).foldl (· + ·) 0 :=
            ih ts (fun u hu => hw u (by simp [hu])) (fun u hu => ht u (by simp [hu]))
          omega

theorem checkFarkasImplies_sound (dim : Nat) (invs : List AffTerm) (target : AffTerm)
    (weights : List Int) (denom : Int) (x : List Int)
    (hchk : checkFarkasImplies dim invs target weights denom = true)
    (hx : x.length = dim) (hinv : ∀ inv ∈ invs, 0 ≤ evalAff inv x) :
    0 ≤ evalAff target x := by
  simp only [checkFarkasImplies, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
    beq_iff_eq] at hchk
  rcases hchk with ⟨⟨⟨⟨⟨⟨hden, hwlen⟩, _⟩, hinvLen⟩, hwNN⟩, hvecEq⟩, hcLe⟩
  have hdot := dotIntList_weightedSumVec dim weights invs x hwlen hinvLen hx
  have hsumNN := zipWith_nonneg_foldl weights invs x hwNN hinv
  have hcomb : 0 ≤ dotIntList (scaleVecInt denom target.1) x + weightedSumConst weights invs := by
    rw [hvecEq]; omega
  rw [dotIntList_scale_left] at hcomb
  have hmul : 0 ≤ denom * evalAff target x := by
    unfold evalAff; rw [Int.mul_add]; omega
  by_cases hge : 0 ≤ evalAff target x
  · exact hge
  · have hlt : evalAff target x ≤ -1 := by omega
    have hbad : denom * evalAff target x ≤ denom * (-1) := Int.mul_le_mul_of_nonneg_left hlt (by omega)
    have : denom * (-1) = -denom := by omega
    omega

/-- Pullback of an affine form `a · x + c` through `x' = M x + d`: `(a^T M) · x + (a · d + c)`. -/
def pullbackAff (dim : Nat) (M : List (List Int)) (d : List Int) (t : AffTerm) : AffTerm :=
  (vecMatMul dim t.1 M, dotIntList t.1 d + t.2)

theorem evalAff_pullbackAff (dim : Nat) (M : List (List Int)) (d x : List Int) (t : AffTerm)
    (hM : isRectMat dim dim M = true) (hd : d.length = dim) (hx : x.length = dim) (ht : t.1.length = dim) :
    evalAff t (affineStep M d x) = evalAff (pullbackAff dim M d t) x := by
  unfold evalAff pullbackAff affineStep
  have hM0 := hM
  simp only [isRectMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hM0
  have hmv : (matVecMul M x).length = dim := by simp [matVecMul, hM0.1]
  have hcomm : ∀ (u v : List Int), u.length = v.length → dotIntList u v = dotIntList v u := by
    intro u
    induction u with
    | nil => intro v hv; cases v <;> simp at hv ⊢
    | cons a as ih =>
        intro v hv
        cases v with
        | nil => simp at hv
        | cons b bs =>
            simp only [List.length_cons, Nat.add_right_cancel_iff] at hv
            simp [dotIntList, ih bs hv, Int.mul_comm]
  have hlenAdd : (addVecInt (matVecMul M x) d).length = dim := by
    rw [addVecInt_length _ _ (by omega), hmv]
  rw [hcomm t.1 _ (by omega)]
  rw [dotIntList_add_left (matVecMul M x) d t.1 (by omega) (by omega)]
  rw [hcomm (matVecMul M x) t.1 (by omega), hcomm d t.1 (by omega)]
  rw [dotIntList_matVecMul dim dim t.1 M x ht hM hx]
  dsimp only
  omega

/-- Check all step invariance Farkas certificates pairwise against `invs`. -/
def checkFarkasStepList (dim : Nat) (allInvs : List AffTerm) (M : List (List Int)) (d : List Int) :
    List AffTerm → List (List Int × Int) → Bool
  | [], [] => true
  | inv :: restInvs, (ws, den) :: restCerts =>
      checkFarkasImplies dim allInvs (pullbackAff dim M d inv) ws den &&
      checkFarkasStepList dim allInvs M d restInvs restCerts
  | _, _ => false

/-- Total $O(n)$ Lean kernel checker for `FarkasInductiveCert`:
    verifies base case `Init(x₀) => I(x₀)`, inductive step `I(x) => I(M x + d)` via exact
    integer Farkas identities, and law implication `I(x) => Law(x)` via exact Farkas identity. -/
def checkFarkasInductiveCert (c : FarkasInductiveCert) : Bool :=
  isRectMat c.dim c.dim c.stepMat &&
  decide (c.stepBias.length = c.dim) &&
  decide (c.initState.length = c.dim) &&
  c.invs.all (fun inv => decide (inv.1.length = c.dim) && decide (0 ≤ evalAff inv c.initState)) &&
  checkFarkasStepList c.dim c.invs c.stepMat c.stepBias c.invs c.stepCerts &&
  checkFarkasImplies c.dim c.invs c.law c.lawWeights c.lawDenom

private theorem checkFarkasStepList_sound (dim : Nat) (allInvs : List AffTerm)
    (M : List (List Int)) (d x : List Int)
    (hM : isRectMat dim dim M = true) (hd : d.length = dim) (hx : x.length = dim)
    (hinv : ∀ inv ∈ allInvs, 0 ≤ evalAff inv x) :
    ∀ (subInvs : List AffTerm) (certs : List (List Int × Int)),
      checkFarkasStepList dim allInvs M d subInvs certs = true →
      (∀ inv ∈ subInvs, inv.1.length = dim) →
      ∀ inv ∈ subInvs, 0 ≤ evalAff inv (affineStep M d x) := by
  intro subInvs
  induction subInvs with
  | nil => intro certs _ _ inv hmem; cases hmem
  | cons inv rest ih =>
      intro certs hchk hlen u hu
      cases certs with
      | nil => simp [checkFarkasStepList] at hchk
      | cons ct restC =>
          rcases ct with ⟨ws, den⟩
          simp only [checkFarkasStepList, Bool.and_eq_true] at hchk
          rcases List.mem_cons.mp hu with rfl | hrest
          · have hpb := evalAff_pullbackAff dim M d x u hM hd hx (hlen u (by simp))
            rw [hpb]
            exact checkFarkasImplies_sound dim allInvs _ ws den x hchk.1 hx hinv
          · exact ih restC hchk.2 (fun z hz => hlen z (by simp [hz])) u hrest

/-- Auxiliary invariant preservation theorem for `FarkasInductiveCert`:
    every invariant in `c.invs` holds along `iterAffineStep` for ALL `t : Nat` and ALL
    `x0` satisfying `c.invs` (in particular `c.initState`). -/
theorem farkasInductiveCert_invs (c : FarkasInductiveCert) (h : checkFarkasInductiveCert c = true) :
    ∀ (x0 : List Int), x0.length = c.dim → (∀ inv ∈ c.invs, 0 ≤ evalAff inv x0) →
      ∀ (t : Nat),
        (iterAffineStep c.stepMat c.stepBias t x0).length = c.dim ∧
        (∀ inv ∈ c.invs, 0 ≤ evalAff inv (iterAffineStep c.stepMat c.stepBias t x0)) := by
  simp only [checkFarkasInductiveCert, Bool.and_eq_true, List.all_eq_true,
    decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨hM, hbias⟩, _⟩, hinvs⟩, hstep⟩, _⟩
  have hinvLen : ∀ inv ∈ c.invs, inv.1.length = c.dim := fun inv hm => (hinvs inv hm).1
  have hstepLen : ∀ x, x.length = c.dim → (affineStep c.stepMat c.stepBias x).length = c.dim := by
    intro x hx
    unfold affineStep
    have hM0 := hM
    simp only [isRectMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hM0
    have hmv : (matVecMul c.stepMat x).length = c.dim := by simp [matVecMul, hM0.1]
    rw [addVecInt_length _ _ (by omega), hmv]
  intro x0 hx0 hi0 t
  induction t generalizing x0 with
  | zero => exact ⟨hx0, hi0⟩
  | succ t' ih =>
      exact ih (affineStep c.stepMat c.stepBias x0) (hstepLen x0 hx0)
        (checkFarkasStepList_sound c.dim c.invs c.stepMat c.stepBias x0 hM hbias hx0 hi0 c.invs c.stepCerts hstep hinvLen)

/-- **Theorem 1 (`farkasInductiveCert_sound`)**:
    If `checkFarkasInductiveCert c = true`, then for EVERY initial state `x0`
    satisfying `I(x0)` (and in particular `c.initState`) and EVERY `t : Nat`,
    the affine trajectory satisfies `evalAff c.law x_t ≥ 0` unconditionally! -/
theorem farkasInductiveCert_sound (c : FarkasInductiveCert) (h : checkFarkasInductiveCert c = true) :
    (∀ (x0 : List Int), x0.length = c.dim → (∀ inv ∈ c.invs, 0 ≤ evalAff inv x0) →
      ∀ (t : Nat), 0 ≤ evalAff c.law (iterAffineStep c.stepMat c.stepBias t x0)) ∧
    (∀ (t : Nat), 0 ≤ evalAff c.law (iterAffineStep c.stepMat c.stepBias t c.initState)) := by
  have h0 := h
  simp only [checkFarkasInductiveCert, Bool.and_eq_true, List.all_eq_true,
    decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨_, _⟩, hinit⟩, hinvs⟩, _⟩, hlaw⟩
  have hbase : ∀ inv ∈ c.invs, 0 ≤ evalAff inv c.initState := fun inv hm => (hinvs inv hm).2
  have hall : ∀ (x0 : List Int), x0.length = c.dim → (∀ inv ∈ c.invs, 0 ≤ evalAff inv x0) →
      ∀ (t : Nat), 0 ≤ evalAff c.law (iterAffineStep c.stepMat c.stepBias t x0) := by
    intro x0 hx0 hi0 t
    have hxt := farkasInductiveCert_invs c h0 x0 hx0 hi0 t
    exact checkFarkasImplies_sound c.dim c.invs c.law c.lawWeights c.lawDenom _ hlaw hxt.1 hxt.2
  exact ⟨hall, hall c.initState hinit hbase⟩

/-! ## 3. Family 2: Polynomial Positivstellensatz SOS (`L D L^T`) Lyapunov Certificate -/

/-- Exact integer SOS (`L D L^T`) inductive Lyapunov certificate over a lifted polynomial
    transition `z_{t+1} = T z_t` (with constant monomial coordinate `z[0] = 1` preserved by `T`):
    - Base case: `z0^T P z0 ≤ boundV`,
    - Step SOS: `stepDenom * (P - T^T P T) = L_s D_s L_s^T` (`D_s ≥ 0`) ⇒ `V(T z) ≤ V(z)`,
    - Law SOS: `lawDenom * (B_L e₀e₀^T - Q) - lawScale * (B e₀e₀^T - P) = L_l D_l L_l^T` (`D_l ≥ 0`)
      ⇒ `V(z) ≤ B → L(z) ≤ B_L`! -/
structure SosLyapunovCert where
  dim : Nat
  P : List (List Int)
  boundV : Int
  T : List (List Int)
  Q : List (List Int)
  boundL : Int
  z0 : List Int
  stepDenom : Int
  stepDiag : List Int
  stepCols : List (List Int)
  lawDenom : Int
  lawScale : Int
  lawDiag : List Int
  lawCols : List (List Int)
  deriving Repr, DecidableEq

/-- Iterated `t`-tick lifted matrix transition `z_t = T^t z_0`. -/
def iterMatStep (T : List (List Int)) : Nat → List Int → List Int
  | 0, z => z
  | t + 1, z => iterMatStep T t (matVecMul T z)

/-- Check that row 0 of `T` is `[1, 0, ..., 0]` so `z[0] = 1` is preserved by `T z`. -/
def matPreservesConstRow (dim : Nat) (T : List (List Int)) : Bool :=
  match dim, T with
  | d + 1, r0 :: _ => decide (r0 == 1 :: List.replicate d 0)
  | _, _ => false

/-- Total $O(n^3)$ Lean kernel checker for `SosLyapunovCert` (reusing `FrontierGeometry.ldltGramCols`). -/
def checkSosLyapunovCert (c : SosLyapunovCert) : Bool :=
  decide (0 < c.dim) &&
  isRectMat c.dim c.dim c.P &&
  isRectMat c.dim c.dim c.T &&
  isRectMat c.dim c.dim c.Q &&
  matPreservesConstRow c.dim c.T &&
  decide (c.z0.length = c.dim) &&
  decide (c.z0.head? = some 1) &&
  decide (quadForm c.P c.z0 ≤ c.boundV) &&
  decide (0 < c.stepDenom) &&
  decide (c.stepDiag.length = c.stepCols.length) &&
  c.stepDiag.all (fun dk => decide (0 ≤ dk)) &&
  c.stepCols.all (fun col => decide (col.length = c.dim)) &&
  decide (matScale c.stepDenom (matSub c.P (matMul c.dim (matTranspose c.dim c.T) (matMul c.dim c.P c.T))) ==
          ldltGramCols c.dim c.stepDiag c.stepCols) &&
  decide (0 < c.lawDenom) &&
  decide (0 ≤ c.lawScale) &&
  decide (c.lawDiag.length = c.lawCols.length) &&
  c.lawDiag.all (fun dk => decide (0 ≤ dk)) &&
  c.lawCols.all (fun col => decide (col.length = c.dim)) &&
  decide (matSub (matScale c.lawDenom (matSub (constQuadMat c.boundL c.dim) c.Q))
                 (matScale c.lawScale (matSub (constQuadMat c.boundV c.dim) c.P)) ==
          ldltGramCols c.dim c.lawDiag c.lawCols)

private theorem quadForm_matAdd_rect (dim : Nat) (A B : List (List Int)) (z : List Int)
    (hA : isRectMat dim dim A = true) (hB : isRectMat dim dim B = true) (hz : z.length = dim) :
    quadForm (matAdd A B) z = quadForm A z + quadForm B z := by
  simp only [isRectMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hA hB
  unfold quadForm matVecMul
  have hmv : ∀ (X Y : List (List Int)), X.length = Y.length →
      (∀ r ∈ X, r.length = dim) → (∀ r ∈ Y, r.length = dim) →
      (matAdd X Y).map (fun row => dotIntList row z) =
      addVecInt (X.map (fun row => dotIntList row z)) (Y.map (fun row => dotIntList row z)) := by
    intro X
    induction X with
    | nil => intro Y hxy _ _; cases Y with | nil => rfl | cons _ _ => simp at hxy
    | cons rx xs ih =>
        intro Y hxy hrx hry
        cases Y with
        | nil => simp at hxy
        | cons ry ys =>
            simp only [List.length_cons, Nat.add_right_cancel_iff] at hxy
            simp only [matAdd, List.map_cons, addVecInt]
            have hrx0 := hrx rx (by simp)
            have hry0 := hry ry (by simp)
            rw [dotIntList_add_left rx ry z (by omega) (by omega)]
            rw [ih ys hxy (fun r h => hrx r (by simp [h])) (fun r h => hry r (by simp [h]))]
  rw [hmv A B (by omega) hA.2 hB.2]
  have hcomm : ∀ (u v : List Int), u.length = v.length → dotIntList u v = dotIntList v u := by
    intro u
    induction u with
    | nil => intro v hv; cases v <;> simp at hv ⊢
    | cons a as ih =>
        intro v hv
        cases v with
        | nil => simp at hv
        | cons b bs =>
            simp only [List.length_cons, Nat.add_right_cancel_iff] at hv
            simp [dotIntList, ih bs hv, Int.mul_comm]
  have hlen1 : (A.map (fun row => dotIntList row z)).length = dim := by simp [hA.1]
  have hlen2 : (B.map (fun row => dotIntList row z)).length = dim := by simp [hB.1]
  have hlen12 : (addVecInt (A.map (fun row => dotIntList row z)) (B.map (fun row => dotIntList row z))).length = dim := by
    rw [addVecInt_length _ _ (by omega), hlen1]
  rw [hcomm z _ (by omega), dotIntList_add_left _ _ z (by omega) (by omega),
      hcomm _ z (by omega), hcomm _ z (by omega)]

private theorem quadForm_matScale_pub (k : Int) (M : List (List Int)) (z : List Int) :
    quadForm (matScale k M) z = k * quadForm M z := by
  unfold quadForm matVecMul matScale
  have hmv : (M.map (scaleVecInt k)).map (fun row => dotIntList row z) =
      (M.map (fun row => dotIntList row z)).map (fun y => k * y) := by
    rw [List.map_map, List.map_map]
    apply List.map_congr_left
    intro row _
    simp only [Function.comp_apply, dotIntList_scale_left]
  rw [hmv]
  have hmulR : ∀ (xs ys : List Int), dotIntList xs (ys.map (fun y => k * y)) = k * dotIntList xs ys := by
    intro xs
    induction xs with
    | nil => intro ys; simp [dotIntList]
    | cons a as ih =>
        intro ys
        cases ys with
        | nil => simp [dotIntList]
        | cons b bs =>
            simp only [List.map_cons, dotIntList, ih bs]
            have h1 : a * (k * b) = k * (a * b) := by grind
            rw [h1, ← Int.mul_add]
  exact hmulR z _

private theorem isRectMat_matScale (dim : Nat) (k : Int) (M : List (List Int))
    (hM : isRectMat dim dim M = true) : isRectMat dim dim (matScale k M) = true := by
  simp only [isRectMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, matScale,
    List.length_map] at hM ⊢
  refine ⟨hM.1, ?_⟩
  intro r hr
  rcases List.mem_map.mp hr with ⟨row, hrow, rfl⟩
  simp [scaleVecInt, hM.2 row hrow]

private theorem isRectMat_matSub (dim : Nat) (A B : List (List Int))
    (hA : isRectMat dim dim A = true) (hB : isRectMat dim dim B = true) :
    isRectMat dim dim (matSub A B) = true := by
  have hBs := isRectMat_matScale dim (-1) B hB
  simp only [isRectMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hA hBs ⊢
  unfold matSub
  have hlen : ∀ (X Y : List (List Int)), X.length = Y.length → (matAdd X Y).length = X.length := by
    intro X
    induction X with
    | nil => intro Y h; cases Y with | nil => rfl | cons _ _ => simp at h
    | cons _ xs ih => intro Y h; cases Y with | nil => simp at h | cons _ ys => simp at h; simp [matAdd, ih ys h]
  have hrow : ∀ (X Y : List (List Int)), X.length = Y.length →
      (∀ r ∈ X, r.length = dim) → (∀ r ∈ Y, r.length = dim) →
      ∀ r ∈ matAdd X Y, r.length = dim := by
    intro X
    induction X with
    | nil => intro Y h _ _ r hr; cases Y with | nil => cases hr | cons _ _ => simp at h
    | cons rx xs ih =>
        intro Y h hrx hry r hr
        cases Y with
        | nil => simp at h
        | cons ry ys =>
            simp only [List.length_cons, Nat.add_right_cancel_iff] at h
            simp only [matAdd, List.mem_cons] at hr
            rcases hr with rfl | hrest
            · have h1 := hrx rx (by simp); have h2 := hry ry (by simp)
              rw [addVecInt_length rx ry (by omega), h1]
            · exact ih ys h (fun u hu => hrx u (by simp [hu])) (fun u hu => hry u (by simp [hu])) r hrest
  exact ⟨by rw [hlen _ _ (by omega), hA.1], hrow _ _ (by omega) hA.2 hBs.2⟩

private theorem isRectMat_constQuadMat (c : Int) (dim : Nat) :
    isRectMat dim dim (constQuadMat c dim) = true := by
  cases dim with
  | zero => simp [isRectMat, constQuadMat]
  | succ d =>
      simp only [isRectMat, constQuadMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
        List.length_cons, List.length_replicate, true_and]
      intro r hr
      rcases List.mem_cons.mp hr with rfl | hrest
      · simp
      · rw [List.mem_replicate] at hrest
        rw [hrest.2]; simp

private theorem quadForm_constQuadMat_pub (c : Int) (dim : Nat) (z : List Int)
    (hz : z.length = dim) (hhead : z.head? = some 1) :
    quadForm (constQuadMat c dim) z = c := by
  cases z with
  | nil => simp at hhead
  | cons z0 zs =>
      simp only [List.head?_cons, Option.some.injEq] at hhead
      subst hhead
      cases dim with
      | zero => simp at hz
      | succ d =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hz
          have hdotZero : ∀ (k : Nat) (xs : List Int), dotIntList (List.replicate k 0) xs = 0 := by
            intro k; induction k with
            | zero => intro xs; simp [dotIntList]
            | succ k' ih => intro xs; cases xs with | nil => simp [dotIntList] | cons _ tl => simp [List.replicate, dotIntList, ih tl]
          have hdotZeroR : ∀ (xs : List Int) (k : Nat), dotIntList xs (List.replicate k 0) = 0 := by
            intro xs; induction xs with
            | nil => intro k; simp [dotIntList]
            | cons _ tl ih => intro k; cases k with | zero => simp [dotIntList] | succ k' => simp [List.replicate, dotIntList, ih k']
          unfold quadForm matVecMul constQuadMat
          simp only [List.map_cons, List.map_replicate, dotIntList, hdotZero d zs,
            Int.mul_one, Int.add_zero]
          have hzeroRow : dotIntList (List.replicate (d + 1) 0) (1 :: zs) = 0 := hdotZero (d + 1) (1 :: zs)
          rw [hzeroRow, hdotZeroR zs d]
          omega

private theorem matVecMul_preserves_head1 (dim : Nat) (T : List (List Int)) (z : List Int)
    (hrow0 : matPreservesConstRow dim T = true) (hhead : z.head? = some 1) :
    (matVecMul T z).head? = some 1 := by
  cases dim with
  | zero => simp [matPreservesConstRow] at hrow0
  | succ d =>
      cases T with
      | nil => simp [matPreservesConstRow] at hrow0
      | cons r0 rest =>
          simp only [matPreservesConstRow, decide_eq_true_eq, beq_iff_eq] at hrow0
          subst hrow0
          cases z with
          | nil => simp at hhead
          | cons z0 zs =>
              simp only [List.head?_cons, Option.some.injEq] at hhead
              subst hhead
              have hdotZero : ∀ (k : Nat) (xs : List Int), dotIntList (List.replicate k 0) xs = 0 := by
                intro k; induction k with
                | zero => intro xs; simp [dotIntList]
                | succ k' ih => intro xs; cases xs with | nil => simp [dotIntList] | cons _ tl => simp [List.replicate, dotIntList, ih tl]
              simp [matVecMul, dotIntList, hdotZero d zs]

/-- **Theorem 2 (`sosLyapunovCert_sound`)**:
    If `checkSosLyapunovCert c = true`, then for EVERY `t : Nat`, the lifted polynomial
    trajectory `z_t = T^t z_0` satisfies `V(z_t) ≤ c.boundV` AND `L(z_t) = z_t^T Q z_t ≤ c.boundL`! -/
theorem sosLyapunovCert_sound (c : SosLyapunovCert) (h : checkSosLyapunovCert c = true) :
    ∀ (t : Nat),
      quadForm c.P (iterMatStep c.T t c.z0) ≤ c.boundV ∧
      quadForm c.Q (iterMatStep c.T t c.z0) ≤ c.boundL := by
  simp only [checkSosLyapunovCert, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
    beq_iff_eq] at h
  rcases h with
    ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hdimPos, hP⟩, hT⟩, hQ⟩, hrow0⟩, hz0Len⟩, hz0Head⟩, hbase⟩,
      hsDen⟩, hsLen⟩, hsDiagNN⟩, hsColsLen⟩, hsGram⟩,
      hlDen⟩, hlScaleNN⟩, hlLen⟩, hlDiagNN⟩, hlColsLen⟩, hlGram⟩
  have hPullRect : isRectMat c.dim c.dim (matMul c.dim (matTranspose c.dim c.T) (matMul c.dim c.P c.T)) = true := by
    simp only [isRectMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, matMul,
      matTranspose, List.length_map, List.length_range, true_and]
    intro r hr
    rcases List.mem_map.mp hr with ⟨_, _, rfl⟩
    simp
  have hstepDec : ∀ z, z.length = c.dim → quadForm c.P (matVecMul c.T z) ≤ quadForm c.P z := by
    intro z hz
    have hnn := sos_ldlt_nonneg c.dim c.stepDiag c.stepCols z hsLen hz hsColsLen hsDiagNN
    rw [← hsGram] at hnn
    rw [quadForm_matScale_pub] at hnn
    unfold matSub at hnn
    rw [quadForm_matAdd_rect c.dim c.P _ z hP (isRectMat_matScale c.dim (-1) _ hPullRect) hz] at hnn
    rw [quadForm_matScale_pub, ← quadForm_pullback c.dim c.P c.T z hP hT hz] at hnn
    have hdiff : 0 ≤ quadForm c.P z + (-1) * quadForm c.P (matVecMul c.T z) := by
      by_cases hge : 0 ≤ quadForm c.P z + (-1) * quadForm c.P (matVecMul c.T z)
      · exact hge
      · have hle : quadForm c.P z + (-1) * quadForm c.P (matVecMul c.T z) ≤ -1 := by omega
        have hbad := Int.mul_le_mul_of_nonneg_left hle (show 0 ≤ c.stepDenom by omega)
        have : c.stepDenom * (-1) = -c.stepDenom := by omega
        omega
    omega
  have hlawImp : ∀ z, z.length = c.dim → z.head? = some 1 → quadForm c.P z ≤ c.boundV →
      quadForm c.Q z ≤ c.boundL := by
    intro z hz hhd hV
    have hnn := sos_ldlt_nonneg c.dim c.lawDiag c.lawCols z hlLen hz hlColsLen hlDiagNN
    rw [← hlGram] at hnn
    have h1 : isRectMat c.dim c.dim (matScale c.lawDenom (matSub (constQuadMat c.boundL c.dim) c.Q)) = true :=
      isRectMat_matScale c.dim c.lawDenom _ (isRectMat_matSub c.dim _ c.Q (isRectMat_constQuadMat c.boundL c.dim) hQ)
    have h2 : isRectMat c.dim c.dim (matScale c.lawScale (matSub (constQuadMat c.boundV c.dim) c.P)) = true :=
      isRectMat_matScale c.dim c.lawScale _ (isRectMat_matSub c.dim _ c.P (isRectMat_constQuadMat c.boundV c.dim) hP)
    unfold matSub at hnn h1 h2
    rw [quadForm_matAdd_rect c.dim _ _ z h1 (isRectMat_matScale c.dim (-1) _ h2) hz] at hnn
    rw [quadForm_matScale_pub, quadForm_matScale_pub, quadForm_matScale_pub] at hnn
    rw [quadForm_matAdd_rect c.dim _ _ z (isRectMat_constQuadMat c.boundL c.dim) (isRectMat_matScale c.dim (-1) _ hQ) hz] at hnn
    rw [quadForm_matAdd_rect c.dim _ _ z (isRectMat_constQuadMat c.boundV c.dim) (isRectMat_matScale c.dim (-1) _ hP) hz] at hnn
    rw [quadForm_matScale_pub, quadForm_matScale_pub,
        quadForm_constQuadMat_pub c.boundL c.dim z hz hhd,
        quadForm_constQuadMat_pub c.boundV c.dim z hz hhd] at hnn
    have hmulNN : 0 ≤ c.lawScale * (c.boundV - quadForm c.P z) :=
      Int.mul_nonneg hlScaleNN (by omega)
    have hterm : c.lawScale * (c.boundV + (-1) * quadForm c.P z) = c.lawScale * (c.boundV - quadForm c.P z) := by
      congr 1; omega
    have hLmul : 0 ≤ c.lawDenom * (c.boundL - quadForm c.Q z) := by
      have : c.lawDenom * (c.boundL + (-1) * quadForm c.Q z) = c.lawDenom * (c.boundL - quadForm c.Q z) := by
        congr 1; omega
      omega
    by_cases hle : quadForm c.Q z ≤ c.boundL
    · exact hle
    · have hneg : c.boundL - quadForm c.Q z ≤ -1 := by omega
      have hbad := Int.mul_le_mul_of_nonneg_left hneg (show 0 ≤ c.lawDenom by omega)
      have : c.lawDenom * (-1) = -c.lawDenom := by omega
      omega
  have hind : ∀ (t : Nat) (z : List Int), z.length = c.dim → z.head? = some 1 → quadForm c.P z ≤ c.boundV →
      (iterMatStep c.T t z).length = c.dim ∧
      (iterMatStep c.T t z).head? = some 1 ∧
      quadForm c.P (iterMatStep c.T t z) ≤ c.boundV := by
    intro t
    induction t with
    | zero => intro z hz hhd hV; exact ⟨hz, hhd, hV⟩
    | succ t' ih =>
        intro z hz hhd hV
        have hT0 := hT
        simp only [isRectMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hT0
        have hTzLen : (matVecMul c.T z).length = c.dim := by simp [matVecMul, hT0.1]
        have hTzHead : (matVecMul c.T z).head? = some 1 := matVecMul_preserves_head1 c.dim c.T z hrow0 hhd
        have hTzV : quadForm c.P (matVecMul c.T z) ≤ c.boundV := Int.le_trans (hstepDec z hz) hV
        exact ih (matVecMul c.T z) hTzLen hTzHead hTzV
  intro t
  have hzt := hind t c.z0 hz0Len hz0Head hbase
  exact ⟨hzt.2.2, hlawImp _ hzt.1 hzt.2.1 hzt.2.2⟩

/-! ## 4. Family 3: Direct `.Wrela 2.0` Algebraic Flux Conservation Certificate (`FluxConservationCert`) -/

/-- Direct structural conservation certificate over a `.Wrela 2.0` `DeclProg`:
    proves that field `fieldName` is modified EXCLUSIVELY by conserving `flux` statements
    (never `shear` on `fieldName`), conserving `∑_c f[c] (mod 2^32)` unconditionally for all `t ∈ ℕ`! -/
structure FluxConservationCert where
  fieldName : String
  expectedSum : Nat
  deriving Repr, DecidableEq

/-- Exact 32-bit wrapping sum of a `FieldSlot`'s elements in `Segment.state`:
    `∑_{i=0}^{card-1} (readI32 state (off + 4*i) mod 2^32) (mod 2^32)`. -/
def fieldWrapSum32Go (mem : Mem) (baseOff : Nat) : Nat → Nat → Nat
  | 0, _ => 0
  | rem + 1, idx =>
      let v := match declReadI32 mem .state (baseOff + 4 * idx) with
        | some w => w.toNat % 4294967296
        | none => 0
      (v + fieldWrapSum32Go mem baseOff rem (idx + 1)) % 4294967296

def fieldWrapSum32 (mem : Mem) (fs : FieldSlot) : Nat :=
  fieldWrapSum32Go mem fs.off fs.card 0

/-- Check whether a `DeclProg` `step` declaration resolves to an exact identity helper `step h(x) -> T { x }`
    (rejecting builtin/shape shadowing and `initial_*` constant shadowing). -/
def isIdentityStepHelper (p : DeclProg) (sm : DeclSlotMap) (fnName : String) : Bool :=
  fnName != "sheaf_h1" && fnName != "abs" && fnName != "min" && fnName != "max" &&
  (lookupDeclShape p fnName).isNone &&
  match lookupDeclStep p fnName with
  | some sd =>
      match sd.params, sd.body with
      | [(p0, _)], .var vn => vn == p0 && (sm.lookupInitialFieldConst vn).isNone
      | _, _ => false
  | none => false

/-- Check that `lawName` appears **uniquely** (exactly once) as a `lawDecl` in `p`.
    Prevents duplicate-law-name collisions where `any` matches a true law while `elideProvedLaw`
    or `evalDeclLaw` hits a different law with the same name. -/
def hasUniqueLawName (p : DeclProg) (lawName : String) : Bool :=
  (p.items.filter fun it =>
    match it with
    | .lawDecl ld => ld.name == lawName
    | _ => false).length == 1

/-- Check that a `LawDecl` has exact non-overflowing conservation form
    `reduce(+, 0, for c: Dom => f[c]) == C` or `reduce(+, 0, for c: Dom => idHelper(f[c])) == C`
    where `C = expectedSum < 2^31` (or `initial_<fieldName>`), rejecting `initial_*` shadowing on `c`. -/
def lawMatchesFieldSum (p : DeclProg) (sm : DeclSlotMap) (fs : FieldSlot) (expectedSum : Nat)
    (ld : LawDecl) : Bool :=
  let rhsOk (e : DeclExpr) : Bool :=
    match e with
    | .lit n => decide (n = expectedSum)
    | .var nm =>
        match sm.lookupInitialFieldConst nm with
        | some c => decide (c = expectedSum)
        | none => false
    | _ => false
  let bodyMatchesField (idxVar : String) (b : DeclExpr) : Bool :=
    (sm.lookupInitialFieldConst idxVar).isNone &&
    match b with
    | .indexGet fn (.var v) => fn == fs.name && v == idxVar
    | .call helper [.indexGet fn (.var v)] =>
        fn == fs.name && v == idxVar && isIdentityStepHelper p sm helper
    | _ => false
  decide (expectedSum < 2147483648) &&
  match ld.expr with
  | .binop .eq (.soacReduce .add (.lit 0) (.forExpr cVar dom body)) rhs =>
      dom == fs.indexSet && bodyMatchesField cVar body && rhsOk rhs
  | .binop .eq (.soacReduce .add (.lit 0) (.soacMap cVar dom body)) rhs =>
      dom == fs.indexSet && bodyMatchesField cVar body && rhsOk rhs
  | _ => false

/-- Structurally recursive check that EVERY `DynStmt` in a list preserves `fieldWrapSum32`
    of `fieldName` (forbids `.shear (.fieldT fieldName _) _ _`, allows `.flux fieldName _ _ _`,
    and recurses into `.forEach` / `.forEdge` bodies; fails closed on fuel 0). -/
def dynStmtsConserveField (fieldName : String) : Nat → List DynStmt → Bool
  | 0, _ => false
  | _, [] => true
  | fuel + 1, st :: rest =>
      let stOk :=
        match st with
        | .letS _ _ => true
        | .shear (.fieldT fn _) _ _ => fn != fieldName
        | .shear _ _ _ => true
        | .flux _ _ _ _ => true
        | .forEach _ _ body => dynStmtsConserveField fieldName fuel body
        | .forEdge _ _ _ body => dynStmtsConserveField fieldName fuel body
        | .spawn _ _ => true
        | .retire _ _ => true
        | .pushChan _ _ => true
        | .popChan _ _ => true
      stOk && dynStmtsConserveField fieldName fuel rest

/-- Check that EVERY `dynamics` item in `p` preserves `fieldWrapSum32` of `fieldName`. -/
def progConservesField (p : DeclProg) (fieldName : String) : Bool :=
  p.items.all (fun it =>
    match it with
    | .dynamicsDecl d => dynStmtsConserveField fieldName 64 d.body
    | _ => true)

/-- Check that NO `DynStmt` writes `fieldName` (neither `.shear (.fieldT fieldName _)` nor `.flux fieldName`). -/
def dynStmtsNoWriteField (fieldName : String) : Nat → List DynStmt → Bool
  | 0, _ => false
  | _, [] => true
  | fuel + 1, st :: rest =>
      let stOk :=
        match st with
        | .letS _ _ => true
        | .shear (.fieldT fn _) _ _ => fn != fieldName
        | .shear _ _ _ => true
        | .flux fn _ _ _ => fn != fieldName
        | .forEach _ _ body => dynStmtsNoWriteField fieldName fuel body
        | .forEdge _ _ _ body => dynStmtsNoWriteField fieldName fuel body
        | .spawn _ _ => true
        | .retire _ _ => true
        | .pushChan _ _ => true
        | .popChan _ _ => true
      stOk && dynStmtsNoWriteField fieldName fuel rest

/-- Check whether an edge body is a pure `prev`-snapshot diffusive flux
    `let q = (prev f[u] - prev f[v]) >> k; flux f[u -> v] = q;` or
    `flux f[u -> v] = (prev f[u] - prev f[v]) >> k;` with `1 ≤ k ≤ 30` and unshadowed variables. -/
def isPrevDiffusiveEdgeBody (sm : DeclSlotMap) (fieldName u v : String) : List DynStmt → Bool
  | [.letS q (.binop .shr (.binop .sub (.unop .prev (.indexGet f1 (.var u1)))
                                       (.unop .prev (.indexGet f2 (.var v1)))) (.lit k)),
     .flux f3 u2 v2 (.var q2)] =>
      f1 == fieldName && f2 == fieldName && f3 == fieldName &&
      u1 == u && u2 == u && v1 == v && v2 == v && u != v &&
      q2 == q && q != u && q != v &&
      decide (1 ≤ k ∧ k ≤ 30) &&
      (sm.lookupInitialFieldConst u).isNone &&
      (sm.lookupInitialFieldConst v).isNone &&
      (sm.lookupInitialFieldConst q).isNone
  | [.flux f3 u2 v2 (.binop .shr (.binop .sub (.unop .prev (.indexGet f1 (.var u1)))
                                              (.unop .prev (.indexGet f2 (.var v1)))) (.lit k))] =>
      f1 == fieldName && f2 == fieldName && f3 == fieldName &&
      u1 == u && u2 == u && v1 == v && v2 == v && u != v &&
      decide (1 ≤ k ∧ k ≤ 30) &&
      (sm.lookupInitialFieldConst u).isNone &&
      (sm.lookupInitialFieldConst v).isNone
  | _ => false

/-- Check whether a direct (non-`prev`) flux amount expression on `fieldName` is range-preserving
    on `[0, hi]` (literal `0` or `(f[u] - f[v]) >> k` with `1 ≤ k ≤ 30`). -/
def isDirectDiffusiveFlux (sm : DeclSlotMap) (fieldName u v : String) : DeclExpr → Bool
  | .lit 0 => true
  | .binop .shr (.binop .sub (.indexGet f1 (.var u1)) (.indexGet f2 (.var v1))) (.lit k) =>
      f1 == fieldName && f2 == fieldName && u1 == u && v1 == v &&
      decide (1 ≤ k ∧ k ≤ 30) &&
      (sm.lookupInitialFieldConst u).isNone &&
      (sm.lookupInitialFieldConst v).isNone
  | _ => false

/-- Check that every write to `fieldName` is a direct range-preserving diffusive (or zero) flux. -/
def dynStmtsDirectFluxBoxOk (sm : DeclSlotMap) (fieldName : String) : Nat → List DynStmt → Bool
  | 0, _ => false
  | _, [] => true
  | fuel + 1, st :: rest =>
      let stOk :=
        match st with
        | .letS _ _ => true
        | .shear (.fieldT fn _) _ _ => fn != fieldName
        | .shear _ _ _ => true
        | .flux fn u v amt =>
            if fn == fieldName then isDirectDiffusiveFlux sm fieldName u v amt else true
        | .forEach _ _ body => dynStmtsDirectFluxBoxOk sm fieldName fuel body
        | .forEdge _ _ _ body => dynStmtsDirectFluxBoxOk sm fieldName fuel body
        | .spawn _ _ => true
        | .retire _ _ => true
        | .pushChan _ _ => true
        | .popChan _ _ => true
      stOk && dynStmtsDirectFluxBoxOk sm fieldName fuel rest

/-- Check whether `body` splits as `pre ++ [.forEdge u v edgeDom edgeBody] ++ post` where
    `pre` and `post` never write `fs.name` and `edgeBody` is a certified `prev`-diffusive flux
    over `fs`'s index domain (`card + rad < 2^31`). -/
def dynBodyHasSinglePrevDiffusiveEdge (sm : DeclSlotMap) (fs : FieldSlot) :
    List DynStmt → Bool
  | [] => false
  | st :: rest =>
      let hereOk :=
        match st with
        | .forEdge u v edgeDom edgeBody =>
            match sm.neighborBaseOf edgeDom with
            | some (base, rad) =>
                base == fs.indexSet &&
                decide (0 < fs.card ∧ fs.card + rad < 2147483648) &&
                isPrevDiffusiveEdgeBody sm fs.name u v edgeBody &&
                dynStmtsNoWriteField fs.name 64 rest
            | none => false
        | _ => false
      hereOk || (dynStmtsNoWriteField fs.name 64 [st] && dynBodyHasSinglePrevDiffusiveEdge sm fs rest)

/-- Check that a `dynamics` body strictly preserves the non-negative box `[0, hi]` on `fs`
    (eliminating saturating `reduce(+)` vs wrapping `flux` divergence!). -/
def dynBodyFluxBoxOk (sm : DeclSlotMap) (fs : FieldSlot) (body : List DynStmt) : Bool :=
  dynStmtsDirectFluxBoxOk sm fs.name 64 body ||
  (dynStmtsNeedsSnapshot body && dynBodyHasSinglePrevDiffusiveEdge sm fs body)

/-- Check that EVERY `dynamics` item in `p` preserves the non-negative box `[0, hi]` on `fs`. -/
def progFluxBoxOk (p : DeclProg) (sm : DeclSlotMap) (fs : FieldSlot) : Bool :=
  p.items.all (fun it =>
    match it with
    | .dynamicsDecl d => dynBodyFluxBoxOk sm fs d.body
    | _ => true)

/-- Total $O(|sm|)$ kernel check verifying that `fs` (`[fs.off, fs.off + 4*fs.card)`)
    is strictly disjoint from `state[0..4)` (tick), every other field, every entity field,
    every pool slot (`count`, `active`, `data`), and that all channels live outside `Segment.state`. -/
def fieldSlotIsolated (sm : DeclSlotMap) (fs : FieldSlot) : Bool :=
  decide (0 < fs.card) &&
  decide (4 ≤ fs.off) &&
  decide (fs.bytes = 4 * fs.card) &&
  decide (fs.off + 4 * fs.card < 2147483648) &&
  sm.fields.all (fun fs2 =>
    if fs2.name == fs.name then true
    else
      decide (0 < fs2.card) &&
      decide (fs2.off + 4 * fs2.card < 2147483648) &&
      decide (fs2.off + 4 * fs2.card ≤ fs.off ∨ fs.off + 4 * fs.card ≤ fs2.off)) &&
  sm.entityFields.all (fun efs =>
    decide (0 < efs.card) &&
    decide (efs.off + 4 * efs.card < 2147483648) &&
    decide (efs.off + 4 * efs.card ≤ fs.off ∨ fs.off + 4 * fs.card ≤ efs.off)) &&
  sm.pools.all (fun ps =>
    decide (0 < ps.maxCap) &&
    decide (ps.activeOff + 4 * ps.maxCap < 2147483648) &&
    decide (ps.dataOff + 4 * ps.maxCap < 2147483648) &&
    decide (ps.countOff + 4 ≤ fs.off ∨ fs.off + 4 * fs.card ≤ ps.countOff) &&
    decide (ps.activeOff + 4 * ps.maxCap ≤ fs.off ∨ fs.off + 4 * fs.card ≤ ps.activeOff) &&
    decide (ps.dataOff + 4 * ps.maxCap ≤ fs.off ∨ fs.off + 4 * fs.card ≤ ps.dataOff)) &&
  sm.channels.all (fun ch => ch.seg != .state)

/-- Total $O(n)$ Lean kernel checker for `FluxConservationCert` on a `.Wrela 2.0` `DeclProg`:
    1. Checks `checkDeclProg p = true`, `hasUniqueLawName p lawName = true`, and `layoutOfDecl p = some (L, sm)`,
    2. Checks `sm.lookupField cert.fieldName = some fs` with `fieldSlotIsolated sm fs = true`,
       `fs.off + 4 * fs.card ≤ sm.usedStateBytes`, `fs.initVal < 1073741824`,
       `fs.initVal * fs.card < 2147483648`, and `cert.expectedSum = fs.initVal * fs.card`,
    3. Checks `p`'s unique `lawDecl` named `lawName` matches `reduce(+, 0, for c: Dom => f[c]) == C`
       with no `initial_*` shadowing on `c`,
    4. Checks EVERY `dynamics` block in `p` modifies `cert.fieldName` EXCLUSIVELY via
       range-preserving diffusive (or zero) `flux` (`progFluxBoxOk` ∧ `progConservesField`)! -/
def checkFluxConservationCert (p : DeclProg) (lawName : String) (cert : FluxConservationCert) : Bool :=
  if !checkDeclProg p || !hasUniqueLawName p lawName then false
  else
    match layoutOfDecl p with
    | none => false
    | some (_, sm) =>
        match sm.lookupField cert.fieldName with
        | none => false
        | some fs =>
            let hasLaw := p.items.any (fun it =>
              match it with
              | .lawDecl ld => ld.name == lawName && lawMatchesFieldSum p sm fs cert.expectedSum ld
              | _ => false)
            fieldSlotIsolated sm fs &&
            decide (sm.domainCard fs.indexSet = some fs.card) &&
            decide (fs.off % 4 = 0) &&
            decide (sm.usedStateBytes % 4 = 0) &&
            decide (sm.usedStateBytes < 2147483648) &&
            decide (fs.off + 4 * fs.card ≤ sm.usedStateBytes) &&
            decide (fs.initVal < 1073741824) &&
            decide (fs.initVal * fs.card < 2147483648) &&
            decide (cert.expectedSum = fs.initVal * fs.card) &&
            hasLaw &&
            progFluxBoxOk p sm fs &&
            progConservesField p cert.fieldName

/-! ### Byte-Level `declWriteI32` & `fieldWrapSum32` Conservation Proofs -/

private theorem byteList_setSeg_other (m : Mem) (seg : Segment) (bs : ByteArray)
    (hne : seg ≠ .state) : (setSeg m seg bs).state = m.state := by
  cases seg <;> simp [setSeg] at hne ⊢

private theorem declWriteI32_other_seg_state (m m2 : Mem) (seg : Segment) (off : Nat) (v : BitVec 128)
    (hne : seg ≠ .state) (hw : declWriteI32 m seg off v = some m2) : m2.state = m.state := by
  unfold declWriteI32 at hw
  dsimp only at hw
  split at hw
  · injection hw with hm; subst hm
    exact byteList_setSeg_other m seg _ hne
  · simp at hw

theorem encodeScalar_i32_len (v : BitVec 128) :
    (byteList (encodeScalar .i32 v)).length = 4 := by
  simp [encodeScalar, Ty.sizeOf, encodeLE, byteList, ofBytesList]

theorem declWriteI32_state_length (m m2 : Mem) (off : Nat) (v : BitVec 128)
    (hw : declWriteI32 m .state off v = some m2) :
    (byteList m2.state).length = (byteList m.state).length := by
  unfold declWriteI32 at hw
  dsimp only at hw
  split at hw
  · rename_i hle
    injection hw with hm; subst hm
    simp only [setSeg, getSeg, byteList_ofBytesList, List.length_append, List.length_take,
      List.length_drop, encodeScalar_i32_len] at hle ⊢
    omega
  · simp at hw

theorem list_drop_take_write_disj {α : Type} (bs enc : List α) (offW offR : Nat)
    (henc : enc.length = 4) (hle : offW + 4 ≤ bs.length)
    (hdisj : offW + 4 ≤ offR ∨ offR + 4 ≤ offW) :
    (((bs.take offW ++ enc ++ bs.drop (offW + 4)).drop offR).take 4) =
    (bs.drop offR).take 4 := by
  let newBs := bs.take offW ++ enc ++ bs.drop (offW + 4)
  have hlen : newBs.length = bs.length := by
    simp only [newBs, List.length_append, List.length_take, List.length_drop, henc]; omega
  have hget : ∀ k (hk : k < bs.length), (offW + 4 ≤ k ∨ k < offW) → newBs[k]'(by omega) = bs[k] := by
    intro k hk hkd
    have ht : (bs.take offW).length = offW := by simp [List.length_take]; omega
    have hte : (bs.take offW ++ enc).length = offW + 4 := by simp [ht, henc]
    simp only [newBs]
    rcases hkd with hge | hlt
    · rw [List.getElem_append_right (by omega), List.getElem_drop]
      congr 1; omega
    · rw [List.getElem_append_left (by omega), List.getElem_append_left (by omega), List.getElem_take]
  apply List.ext_getElem
  · simp only [List.length_take, List.length_drop, show (bs.take offW ++ enc ++ bs.drop (offW + 4)).length = bs.length from hlen]
  · intro i h1 h2
    simp only [List.getElem_take, List.getElem_drop]
    have hlt4 : i < 4 := by simp [List.length_take] at h1; omega
    have hkb : offR + i < bs.length := by simp [List.length_take, List.length_drop] at h2; omega
    exact hget (offR + i) hkb (by omega)

theorem list_drop_take_write_same {α : Type} (bs enc : List α) (off : Nat)
    (henc : enc.length = 4) (hle : off + 4 ≤ bs.length) :
    (((bs.take off ++ enc ++ bs.drop (off + 4)).drop off).take 4) = enc := by
  let newBs := bs.take off ++ enc ++ bs.drop (off + 4)
  have hlen : newBs.length = bs.length := by
    simp only [newBs, List.length_append, List.length_take, List.length_drop, henc]; omega
  have ht : (bs.take off).length = off := by simp [List.length_take]; omega
  apply List.ext_getElem
  · simp only [List.length_take, List.length_drop, show (bs.take off ++ enc ++ bs.drop (off + 4)).length = bs.length from hlen, henc]
    omega
  · intro i h1 h2
    simp only [List.getElem_take, List.getElem_drop]
    rw [List.getElem_append_left (by simp [ht, henc]; omega),
        List.getElem_append_right (by omega)]
    congr 1; omega

theorem declReadI32_writeI32_disj (m m2 : Mem) (offW offR : Nat) (v : BitVec 128)
    (hw : declWriteI32 m .state offW v = some m2)
    (hdisj : offW + 4 ≤ offR ∨ offR + 4 ≤ offW) :
    declReadI32 m2 .state offR = declReadI32 m .state offR := by
  have hlen := declWriteI32_state_length m m2 offW v hw
  unfold declWriteI32 at hw
  dsimp only at hw
  split at hw
  · rename_i hle
    injection hw with hm; subst hm
    unfold declReadI32
    dsimp only [setSeg, getSeg] at hle hlen ⊢
    rw [byteList_ofBytesList] at hlen ⊢
    have hslice := list_drop_take_write_disj (byteList m.state) (byteList (encodeScalar .i32 v))
      offW offR (encodeScalar_i32_len v) hle hdisj
    rw [hslice]
    by_cases hr : offR + 4 ≤ (byteList m.state).length
    · have hr2 : offR + 4 ≤ ((byteList m.state).take offW ++ byteList (encodeScalar .i32 v) ++ (byteList m.state).drop (offW + 4)).length := by omega
      simp only [hr, hr2, ↓reduceIte]
    · have hr2 : ¬(offR + 4 ≤ ((byteList m.state).take offW ++ byteList (encodeScalar .i32 v) ++ (byteList m.state).drop (offW + 4)).length) := by omega
      simp only [hr, hr2, ↓reduceIte]
  · simp at hw

theorem declReadI32_writeI32_same (m m2 : Mem) (off : Nat) (v : BitVec 128)
    (hw : declWriteI32 m .state off v = some m2) :
    declReadI32 m2 .state off = some (Val.maskToWidth 32 v) := by
  have hlen := declWriteI32_state_length m m2 off v hw
  unfold declWriteI32 at hw
  dsimp only at hw
  split at hw
  · rename_i hle
    injection hw with hm; subst hm
    unfold declReadI32
    dsimp only [setSeg, getSeg] at hle hlen ⊢
    rw [byteList_ofBytesList] at hlen ⊢
    have hr2 : off + 4 ≤ ((byteList m.state).take off ++ byteList (encodeScalar .i32 v) ++ (byteList m.state).drop (off + 4)).length := by omega
    simp only [hr2, ↓reduceIte, Option.some.injEq]
    rw [list_drop_take_write_same (byteList m.state) (byteList (encodeScalar .i32 v)) off (encodeScalar_i32_len v) hle,
        ofBytesList_byteList]
    have hdec_enc : decodeScalar .i32 (encodeScalar .i32 v) = Val.maskToWidth 32 v := by
      unfold decodeScalar encodeScalar
      simp only [Ty.sizeOf, byteList_ofBytesList]
      have hlenE : (List.map UInt8.ofNat (encodeLE 4 v.toNat)).length = 4 := by
        simp [encodeLE]
      rw [List.take_of_length_le (by omega : (List.map UInt8.ofNat (encodeLE 4 v.toNat)).length ≤ 4)]
      have hmap : List.map UInt8.toNat (List.map UInt8.ofNat (encodeLE 4 v.toNat)) = encodeLE 4 v.toNat := by
        have hlt256 : ∀ n x, ∀ b ∈ encodeLE n x, b < 256 := by
          intro n; induction n with
          | zero => intro _ _ hb; cases hb
          | succ k ih =>
              intro x b hb
              simp only [encodeLE, List.mem_cons] at hb
              rcases hb with rfl | hrest
              · exact Nat.mod_lt _ (by decide)
              · exact ih _ b hrest
        rw [List.map_map]
        have hcongr : List.map (UInt8.toNat ∘ UInt8.ofNat) (encodeLE 4 v.toNat) = List.map id (encodeLE 4 v.toNat) := by
          apply List.map_congr_left
          intro b hb
          simp only [Function.comp_apply, id_eq]
          exact Nat.mod_eq_of_lt (hlt256 4 v.toNat b hb)
        rw [hcongr, List.map_id]
      rw [hmap, decodeLE_encodeLE]
      simp only [Val.maskToWidth, BitVec.toNat_ofNat]
      have hpow : (256 : Nat) ^ 4 = 2 ^ 32 := by decide
      rw [hpow]
      have hlt1 : v.toNat % 2 ^ 32 < 2 ^ 128 := Nat.lt_trans (Nat.mod_lt _ (by decide)) (by decide)
      rw [Nat.mod_eq_of_lt hlt1, Nat.mod_mod]
    exact hdec_enc
  · simp at hw

private theorem fieldWrapSum32Go_disj_write (m m2 : Mem) (baseOff offW : Nat) (v : BitVec 128)
    (hw : declWriteI32 m .state offW v = some m2) :
    ∀ rem idx,
      (offW + 4 ≤ baseOff + 4 * idx ∨ baseOff + 4 * (idx + rem) ≤ offW) →
      fieldWrapSum32Go m2 baseOff rem idx = fieldWrapSum32Go m baseOff rem idx := by
  intro rem
  induction rem with
  | zero => intro _ _; rfl
  | succ r ih =>
      intro idx hdisj
      simp only [fieldWrapSum32Go]
      have hd1 : offW + 4 ≤ baseOff + 4 * idx ∨ (baseOff + 4 * idx) + 4 ≤ offW := by omega
      have hd2 : offW + 4 ≤ baseOff + 4 * (idx + 1) ∨ baseOff + 4 * (idx + 1 + r) ≤ offW := by omega
      rw [declReadI32_writeI32_disj m m2 offW (baseOff + 4 * idx) v hw hd1]
      rw [ih (idx + 1) hd2]

private theorem fieldWrapSum32Go_update_one (m m2 : Mem) (baseOff : Nat) (k : Nat) (v : BitVec 128)
    (hw : declWriteI32 m .state (baseOff + 4 * k) v = some m2) :
    ∀ rem idx, idx ≤ k → k < idx + rem →
      let oldV := match declReadI32 m .state (baseOff + 4 * k) with
        | some w => w.toNat % 4294967296
        | none => 0
      (fieldWrapSum32Go m2 baseOff rem idx + oldV) % 4294967296 =
      (fieldWrapSum32Go m baseOff rem idx + v.toNat % 4294967296) % 4294967296 := by
  intro rem
  induction rem with
  | zero => intro idx h1 h2; omega
  | succ r ih =>
      intro idx h1 h2
      dsimp only
      simp only [fieldWrapSum32Go]
      by_cases hk : idx = k
      · subst hk
        rw [declReadI32_writeI32_same m m2 (baseOff + 4 * idx) v hw]
        have hrest := fieldWrapSum32Go_disj_write m m2 baseOff (baseOff + 4 * idx) v hw r (idx + 1) (Or.inl (by omega))
        rw [hrest]
        have hmask : (Val.maskToWidth 32 v).toNat % 4294967296 = v.toNat % 4294967296 := by
          simp only [Val.maskToWidth, BitVec.toNat_ofNat]
          have : v.toNat % 2 ^ 32 < 2 ^ 128 := Nat.lt_trans (Nat.mod_lt _ (by decide)) (by decide)
          rw [Nat.mod_eq_of_lt this]
          omega
        dsimp only
        rw [hmask]
        omega
      · have hdisj : (baseOff + 4 * k) + 4 ≤ baseOff + 4 * idx ∨ (baseOff + 4 * idx) + 4 ≤ baseOff + 4 * k := by omega
        rw [declReadI32_writeI32_disj m m2 (baseOff + 4 * k) (baseOff + 4 * idx) v hw hdisj]
        have hih := ih (idx + 1) (by omega) (by omega)
        dsimp only at hih
        generalize (match declReadI32 m .state (baseOff + 4 * idx) with
          | some w => w.toNat % 4294967296 | none => 0) = a
        generalize (match declReadI32 m .state (baseOff + 4 * k) with
          | some w => w.toNat % 4294967296 | none => 0) = oldV at hih ⊢
        have hmod1 : ((a + fieldWrapSum32Go m2 baseOff r (idx + 1)) % 4294967296 + oldV) % 4294967296 =
            (a + (fieldWrapSum32Go m2 baseOff r (idx + 1) + oldV) % 4294967296) % 4294967296 := by omega
        have hmod2 : ((a + fieldWrapSum32Go m baseOff r (idx + 1)) % 4294967296 + v.toNat % 4294967296) % 4294967296 =
            (a + (fieldWrapSum32Go m baseOff r (idx + 1) + v.toNat % 4294967296) % 4294967296) % 4294967296 := by omega
        rw [hmod1, hmod2, hih]

private theorem fieldWrapSum32Go_lt (mem : Mem) (baseOff : Nat) :
    ∀ rem idx, fieldWrapSum32Go mem baseOff rem idx < 4294967296 := by
  intro rem
  induction rem with
  | zero => intro _; simp [fieldWrapSum32Go]
  | succ _ _ => intro _; simp [fieldWrapSum32Go]; exact Nat.mod_lt _ (by decide)

private theorem val_toIntOf_i32_of_toNat_lt (v : BitVec 128) (hlt : v.toNat < 2147483648) :
    Val.toIntOf .i32 v = (v.toNat : Int) := by
  have h1 : Val.toIntOf .i32 v = Val.toSigned 32 v := rfl
  rw [h1]
  unfold Val.toSigned
  have hm : (Val.maskToWidth 32 v).toNat = v.toNat := by
    simp only [Val.maskToWidth, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : v.toNat < 2 ^ 32), Nat.mod_eq_of_lt (by omega : v.toNat < 2 ^ 128)]
  simp only [show (32 : Nat) ≠ 0 by decide, ↓reduceIte, hm, show v.toNat < 2 ^ (32 - 1) by omega]

private theorem val_toIntOf_i32_of_lt (n : Nat) (hlt : n < 2147483648) :
    Val.toIntOf .i32 (Val.maskToWidth 32 (BitVec.ofNat 128 n)) = (n : Int) := by
  have hm : (Val.maskToWidth 32 (BitVec.ofNat 128 n)).toNat = n := by
    simp only [Val.maskToWidth, BitVec.toNat_ofNat]
    have h1 : n % 2 ^ 128 = n := Nat.mod_eq_of_lt (by omega)
    have h2 : n % 2 ^ 32 = n := Nat.mod_eq_of_lt (by omega)
    rw [h1, h2, h1]
  rw [val_toIntOf_i32_of_toNat_lt _ (by omega), hm]

private theorem clampPack_32_true_of_nonneg (k : Nat) (hlt : k < 2147483648) :
    (clampPack 32 true (k : Int)).toNat = k := by
  unfold clampPack
  simp only [show (32 : Nat) ≠ 0 by decide, ↓reduceIte]
  have hcl : max (-(2 ^ (32 - 1) : Int)) (min ((2 ^ (32 - 1) : Int) - 1) (k : Int)) = (k : Int) := by omega
  rw [hcl, BitVec.toNat_ofInt]
  have hmod : ((k : Int) % (2 ^ 32 : Int)).toNat = k := by omega
  exact hmod

private theorem declClampIdx_lt_card (card : Nat) (hpos : 0 < card) (hlt : card < 2147483648)
    (x : BitVec 128) : (declClampIdx card x).toNat < card := by
  unfold declClampIdx
  split
  · rename_i hp2
    simp only [isPow2U31, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hp2
    simp only [evalBinop, Val.maskToWidth, Ty.scalarWidth, BitVec.toNat_and, BitVec.toNat_ofNat]
    have h1 : (card - 1) % 2 ^ 128 = card - 1 := Nat.mod_eq_of_lt (by omega)
    have h2 : (card - 1) % 2 ^ 32 = card - 1 := Nat.mod_eq_of_lt (by omega)
    rw [h1, h2, h1]
    have hle : x.toNat &&& (card - 1) ≤ card - 1 := Nat.and_le_right
    have hm1 : (x.toNat &&& (card - 1)) % 2 ^ 32 = x.toNat &&& (card - 1) := Nat.mod_eq_of_lt (by omega)
    have hm2 : (x.toNat &&& (card - 1)) % 2 ^ 128 = x.toNat &&& (card - 1) := Nat.mod_eq_of_lt (by omega)
    rw [hm1, hm2]; omega
  · -- non-power-of-two case
    let nonneg := (evalBinop .i32 .band x (Val.maskToWidth 32 (BitVec.ofNat 128 0x7FFFFFFF))).1
    have hnn_lt : nonneg.toNat < 2147483648 := by
      have h1 : nonneg.toNat = ((x.toNat &&& 0x7FFFFFFF) % 2 ^ 32) % 2 ^ 128 := by
        simp only [nonneg, evalBinop, Val.maskToWidth, Ty.scalarWidth, BitVec.toNat_and, BitVec.toNat_ofNat]
      rw [h1]
      have h2 : x.toNat &&& 0x7FFFFFFF ≤ 0x7FFFFFFF := Nat.and_le_right
      have hm1 : (x.toNat &&& 0x7FFFFFFF) % 2 ^ 32 = x.toNat &&& 0x7FFFFFFF := Nat.mod_eq_of_lt (by omega)
      have hm2 : (x.toNat &&& 0x7FFFFFFF) % 2 ^ 128 = x.toNat &&& 0x7FFFFFFF := Nat.mod_eq_of_lt (by omega)
      rw [hm1, hm2]; omega
    have hnn_int : Val.toIntOf .i32 nonneg = (nonneg.toNat : Int) :=
      val_toIntOf_i32_of_toNat_lt nonneg hnn_lt
    have hcard_int : Val.toIntOf .i32 (Val.maskToWidth 32 (BitVec.ofNat 128 card)) = (card : Int) :=
      val_toIntOf_i32_of_lt card hlt
    change ((evalBinop .i32 .rem nonneg (Val.maskToWidth 32 (BitVec.ofNat 128 card))).1).toNat < card
    simp only [evalBinop, safeRem, Ty.scalarWidth, Ty.isScalar, Ty.isSigned, hcard_int, hnn_int]
    have hne : (card : Int) ≠ 0 := by omega
    simp only [show (32 : Nat) ≠ 0 by decide, ↓reduceIte, Bool.not_true, Bool.false_eq_true, hne]
    have hmod_eq : (nonneg.toNat : Int) % (card : Int) = ((nonneg.toNat % card : Nat) : Int) := rfl
    have hmod_lt : nonneg.toNat % card < card := Nat.mod_lt _ hpos
    rw [hmod_eq, clampPack_32_true_of_nonneg (nonneg.toNat % card) (by omega),
        BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
    exact hmod_lt

private theorem declElemByteOff_eq (baseOff card : Nat) (hpos : 0 < card)
    (hbound : baseOff + 4 * card < 2147483648) (x : BitVec 128) :
    ∃ k < card, (declElemByteOff baseOff card x).toNat = baseOff + 4 * k := by
  have hk := declClampIdx_lt_card card hpos (by omega) x
  refine ⟨(declClampIdx card x).toNat, hk, ?_⟩
  unfold declElemByteOff
  have hidx_int : Val.toIntOf .i32 (declClampIdx card x) = ((declClampIdx card x).toNat : Int) :=
    val_toIntOf_i32_of_toNat_lt (declClampIdx card x) (by omega)
  have h4_int : Val.toIntOf .i32 (Val.maskToWidth 32 (BitVec.ofNat 128 4)) = 4 := by decide
  have hb_int : Val.toIntOf .i32 (Val.maskToWidth 32 (BitVec.ofNat 128 baseOff)) = (baseOff : Int) :=
    val_toIntOf_i32_of_lt baseOff (by omega)
  have hscaled_nat : (fixMul .i32 (declClampIdx card x) (Val.maskToWidth 32 (BitVec.ofNat 128 4))).toNat =
      4 * (declClampIdx card x).toNat := by
    simp only [fixMul, Ty.scalarWidth, Ty.isScalar, Ty.isSigned, Ty.fracBits, hidx_int, h4_int]
    simp only [show (32 : Nat) ≠ 0 by decide, ↓reduceIte, Bool.not_true, Bool.false_eq_true]
    have hmul : (((declClampIdx card x).toNat : Int) * 4) / (2 ^ 0 : Int) =
        ((4 * (declClampIdx card x).toNat : Nat) : Int) := by omega
    rw [hmul, clampPack_32_true_of_nonneg (4 * (declClampIdx card x).toNat) (by omega),
        BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
  have hscaled_int : Val.toIntOf .i32 (fixMul .i32 (declClampIdx card x) (Val.maskToWidth 32 (BitVec.ofNat 128 4))) =
      ((4 * (declClampIdx card x).toNat : Nat) : Int) := by
    rw [val_toIntOf_i32_of_toNat_lt _ (by omega), hscaled_nat]
  simp only [evalBinop, satAdd, Ty.scalarWidth, Ty.isScalar, Ty.isSigned, hb_int, hscaled_int]
  simp only [show (32 : Nat) ≠ 0 by decide, ↓reduceIte, Bool.not_true, Bool.false_eq_true]
  have hsum : (baseOff : Int) + ((4 * (declClampIdx card x).toNat : Nat) : Int) =
      ((baseOff + 4 * (declClampIdx card x).toNat : Nat) : Int) := by omega
  rw [hsum, clampPack_32_true_of_nonneg (baseOff + 4 * (declClampIdx card x).toNat) (by omega),
      BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]

private theorem mask32_lt_u32 (v : BitVec 128) : (Val.maskToWidth 32 v).toNat < 4294967296 := by
  simp only [Val.maskToWidth, BitVec.toNat_ofNat]
  have hlt : v.toNat % 2 ^ 32 < 4294967296 := Nat.mod_lt _ (by decide)
  rw [Nat.mod_eq_of_lt (Nat.lt_trans hlt (by decide))]
  exact hlt

private theorem declReadI32_lt_u32 (m : Mem) (seg : Segment) (off : Nat) (v : BitVec 128)
    (h : declReadI32 m seg off = some v) : v.toNat < 4294967296 := by
  unfold declReadI32 at h
  dsimp only at h
  split at h
  · injection h with hv; subst hv
    unfold decodeScalar
    exact mask32_lt_u32 _
  · simp at h

/-- Any `.flux` step on `fs` preserves `fieldWrapSum32` mod `2^32` whenever `qv.toNat < 2^32`! -/
private theorem flux_same_field_preserves_sum (m m1 m2 : Mem) (fs : FieldSlot)
    (vu vv qv oldU oldV : BitVec 128)
    (hpos : 0 < fs.card) (hbound : fs.off + 4 * fs.card < 2147483648)
    (hqLt : qv.toNat < 4294967296)
    (hru : declReadI32 m .state (declElemByteOff fs.off fs.card vu).toNat = some oldU)
    (hwu : declWriteI32 m .state (declElemByteOff fs.off fs.card vu).toNat (declWrapSub32 oldU qv) = some m1)
    (hrv : declReadI32 m1 .state (declElemByteOff fs.off fs.card vv).toNat = some oldV)
    (hwv : declWriteI32 m1 .state (declElemByteOff fs.off fs.card vv).toNat (declWrapAdd32 oldV qv) = some m2) :
    fieldWrapSum32 m2 fs = fieldWrapSum32 m fs := by
  have holdU : oldU.toNat < 4294967296 := declReadI32_lt_u32 m .state _ oldU hru
  have holdV : oldV.toNat < 4294967296 := declReadI32_lt_u32 m1 .state _ oldV hrv
  rcases declElemByteOff_eq fs.off fs.card hpos hbound vu with ⟨ku, hku, hofU⟩
  rcases declElemByteOff_eq fs.off fs.card hpos hbound vv with ⟨kv, hkv, hofV⟩
  rw [hofU] at hru hwu
  rw [hofV] at hrv hwv
  have h1 := fieldWrapSum32Go_update_one m m1 fs.off ku (declWrapSub32 oldU qv) hwu fs.card 0 (Nat.zero_le ku) (by omega)
  have h2 := fieldWrapSum32Go_update_one m1 m2 fs.off kv (declWrapAdd32 oldV qv) hwv fs.card 0 (Nat.zero_le kv) (by omega)
  dsimp only at h1 h2
  rw [hru] at h1
  rw [hrv] at h2
  have hsub := declWrapSub32_toNat oldU qv holdU hqLt
  have hadd := declWrapAdd32_toNat oldV qv holdV hqLt
  have hlt0 := fieldWrapSum32Go_lt m fs.off fs.card 0
  have hlt1 := fieldWrapSum32Go_lt m1 fs.off fs.card 0
  have hlt2 := fieldWrapSum32Go_lt m2 fs.off fs.card 0
  unfold fieldWrapSum32
  rw [hsub] at h1
  rw [hadd] at h2
  let M : Nat := 4294967296
  have hcancel : ∀ (s1 r u : Nat), s1 < M → r < M → u < M → (s1 + u) % M = (r + u) % M → s1 = r := by
    intro s1 r u hs1 hr hu heq
    by_cases hc1 : s1 + u < M <;> by_cases hc2 : r + u < M
    · rw [Nat.mod_eq_of_lt hc1, Nat.mod_eq_of_lt hc2] at heq; omega
    · have hm2 : (r + u) % M = r + u - M := by
        rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
      rw [Nat.mod_eq_of_lt hc1, hm2] at heq; omega
    · have hm1 : (s1 + u) % M = s1 + u - M := by
        rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
      rw [hm1, Nat.mod_eq_of_lt hc2] at heq; omega
    · have hm1 : (s1 + u) % M = s1 + u - M := by
        rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
      have hm2 : (r + u) % M = r + u - M := by
        rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
      rw [hm1, hm2] at heq; omega
  have hreassoc : ∀ (s0 u d : Nat), (s0 + (u + d) % M) % M = ((s0 + d) % M + u) % M := by
    intro s0 u d
    rw [Nat.add_mod s0 ((u + d) % M), Nat.mod_mod, ← Nat.add_mod,
        show s0 + (u + d) = (s0 + d) + u by omega,
        Nat.add_mod (s0 + d) u, Nat.add_mod ((s0 + d) % M) u, Nat.mod_mod]
  have hstep1 : fieldWrapSum32Go m1 fs.off fs.card 0 =
      (fieldWrapSum32Go m fs.off fs.card 0 + (M - qv.toNat) % M) % M := by
    have h1' : (fieldWrapSum32Go m1 fs.off fs.card 0 + oldU.toNat) % M =
        ((fieldWrapSum32Go m fs.off fs.card 0 + (M - qv.toNat) % M) % M + oldU.toNat) % M := by
      rw [← hreassoc]
      have hu : oldU.toNat % M = oldU.toNat := Nat.mod_eq_of_lt holdU
      have hmod1 : ((oldU.toNat + (M - qv.toNat)) % M) % M = (oldU.toNat + (M - qv.toNat) % M) % M := by
        rw [Nat.mod_mod, Nat.add_mod, Nat.add_mod oldU.toNat ((M - qv.toNat) % M), Nat.mod_mod]
      have h1a : (fieldWrapSum32Go m1 fs.off fs.card 0 + oldU.toNat) % M =
          (fieldWrapSum32Go m fs.off fs.card 0 + ((oldU.toNat + (M - qv.toNat)) % M) % M) % M := by
        simpa [M, hu] using h1
      rw [h1a, hmod1]
    exact hcancel _ _ oldU.toNat hlt1 (Nat.mod_lt _ (by decide)) holdU h1'
  have hstep2 : fieldWrapSum32Go m2 fs.off fs.card 0 =
      (fieldWrapSum32Go m1 fs.off fs.card 0 + qv.toNat) % M := by
    have h2' : (fieldWrapSum32Go m2 fs.off fs.card 0 + oldV.toNat) % M =
        ((fieldWrapSum32Go m1 fs.off fs.card 0 + qv.toNat) % M + oldV.toNat) % M := by
      rw [← hreassoc]
      have hv : oldV.toNat % M = oldV.toNat := Nat.mod_eq_of_lt holdV
      have hmod2 : ((oldV.toNat + qv.toNat) % M) % M = (oldV.toNat + qv.toNat) % M := Nat.mod_mod _ _
      have h2a : (fieldWrapSum32Go m2 fs.off fs.card 0 + oldV.toNat) % M =
          (fieldWrapSum32Go m1 fs.off fs.card 0 + ((oldV.toNat + qv.toNat) % M) % M) % M := by
        simpa [M, hv] using h2
      rw [h2a, hmod2]
    exact hcancel _ _ oldV.toNat hlt2 (Nat.mod_lt _ (by decide)) holdV h2'
  rw [hstep2, hstep1]
  rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod, Nat.add_assoc]
  have hzero : ((M - qv.toNat) % M + qv.toNat) % M = 0 := by
    by_cases hq0 : qv.toNat = 0
    · simp [hq0, M]
    · have hltM : M - qv.toNat < M := by omega
      rw [Nat.mod_eq_of_lt hltM, show M - qv.toNat + qv.toNat = M by omega, Nat.mod_self]
  rw [Nat.add_mod, hzero, Nat.add_zero, Nat.mod_mod, Nat.mod_eq_of_lt hlt0]

/-- Extract pairwise disjointness between any two distinct spans in `spansPairwiseDisjoint`. -/
private theorem spansPairwiseDisjoint_of_mem {xs : List (Nat × Nat)} (h : spansPairwiseDisjoint xs = true)
    {a b : Nat × Nat} (ha : a ∈ xs) (hb : b ∈ xs) (hne : a ≠ b) :
    a.1 + a.2 ≤ b.1 ∨ b.1 + b.2 ≤ a.1 := by
  induction xs with
  | nil => cases ha
  | cons x rest ih =>
      simp only [spansPairwiseDisjoint, Bool.and_eq_true, List.all_eq_true] at h
      rcases List.mem_cons.mp ha with rfl | ha'
      · rcases List.mem_cons.mp hb with rfl | hb'
        · exact absurd rfl hne
        · have hd := h.1 b hb'
          simp only [spanDisjoint, decide_eq_true_eq] at hd
          exact hd
      · rcases List.mem_cons.mp hb with rfl | hb'
        · have hd := h.1 a ha'
          simp only [spanDisjoint, decide_eq_true_eq] at hd
          exact hd.symm
        · exact ih h.2 ha' hb'

private theorem spansValidIn_mem {lo hi : Nat} {xs : List (Nat × Nat)}
    (h : spansValidIn lo hi xs = true) {s : Nat × Nat} (hs : s ∈ xs) :
    lo ≤ s.1 ∧ s.1 % 4 = 0 ∧ s.1 + s.2 ≤ hi := by
  simp only [spansValidIn, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h
  exact h.1 s hs

private theorem lookupField_mem {sm : DeclSlotMap} {fn : String} {fs : FieldSlot}
    (h : sm.lookupField fn = some fs) : fs ∈ sm.fields ∧ fs.name = fn := by
  unfold DeclSlotMap.lookupField at h
  have h1 := List.mem_of_find?_eq_some h
  have h2 := List.find?_some h
  simp only [beq_iff_eq] at h2
  exact ⟨h1, h2⟩

private theorem lookupEntityField_mem {sm : DeclSlotMap} {en fld : String} {efs : EntityFieldSlot}
    (h : sm.lookupEntityField en fld = some efs) : efs ∈ sm.entityFields :=
  List.mem_of_find?_eq_some h

private theorem lookupPool_mem {sm : DeclSlotMap} {pn : String} {ps : PoolSlot}
    (h : sm.lookupPool pn = some ps) : ps ∈ sm.pools :=
  List.mem_of_find?_eq_some h

private theorem evalDeclCopyStateToScratch_preserves_state (n i : Nat) (m m' : Mem)
    (h : evalDeclCopyStateToScratch n i m = some m') : m'.state = m.state := by
  induction n generalizing i m with
  | zero =>
      simp only [evalDeclCopyStateToScratch, Option.some.injEq] at h
      subst h; rfl
  | succ k ih =>
      unfold evalDeclCopyStateToScratch at h
      dsimp only at h
      generalize hboff : (evalBinop .i32 .mul (Val.maskToWidth 32 (BitVec.ofNat 128 i))
        (Val.maskToWidth 32 (BitVec.ofNat 128 4))).1.toNat = boff at h
      cases hr : declReadI32 m .state boff with
      | none => simp [hr] at h
      | some v =>
          rw [hr] at h
          dsimp only at h
          cases hw : declWriteI32 m .scratch boff v with
          | none => simp [hw] at h
          | some m1 =>
              rw [hw] at h
              dsimp only at h
              have hs1 : m1.state = m.state := declWriteI32_other_seg_state m m1 .scratch boff v (by decide) hw
              rw [ih (i + 1) m1 h, hs1]

private theorem fieldWrapSum32_of_state_eq (m1 m2 : Mem) (fs : FieldSlot)
    (hs : m1.state = m2.state) : fieldWrapSum32 m1 fs = fieldWrapSum32 m2 fs := by
  have hread : ∀ off, declReadI32 m1 .state off = declReadI32 m2 .state off := by
    intro off; unfold declReadI32; simp only [getSeg, hs]; rfl
  have hgo : ∀ rem idx, fieldWrapSum32Go m1 fs.off rem idx = fieldWrapSum32Go m2 fs.off rem idx := by
    intro rem
    induction rem with
    | zero => intro _; rfl
    | succ r ih =>
        intro idx
        simp only [fieldWrapSum32Go, hread, ih]
  exact hgo fs.card 0

private theorem fieldWrapSum32_disj_write (m m2 : Mem) (fs : FieldSlot) (offW : Nat) (v : BitVec 128)
    (hw : declWriteI32 m .state offW v = some m2)
    (hdisj : offW + 4 ≤ fs.off ∨ fs.off + 4 * fs.card ≤ offW) :
    fieldWrapSum32 m2 fs = fieldWrapSum32 m fs := by
  unfold fieldWrapSum32
  exact fieldWrapSum32Go_disj_write m m2 fs.off offW v hw fs.card 0 (by simpa using hdisj)

private theorem clampPack_32_lt_u32 (s : Bool) (z : Int) :
    (BitVec.ofNat 128 (clampPack 32 s z).toNat).toNat < 4294967296 := by
  have hlt : (clampPack 32 s z).toNat < 4294967296 := (clampPack 32 s z).isLt
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (Nat.lt_trans hlt (by decide))]
  exact hlt

private theorem evalBinop_i32_lt_u32 (op : BinOp) (a b : BitVec 128) :
    (evalBinop .i32 op a b).1.toNat < 4294967296 := by
  cases op <;> simp only [evalBinop, satAdd, satSub, fixMul, safeDiv, safeRem, Ty.scalarWidth, Ty.isScalar, Ty.isSigned]
  · simp only [show (32 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    exact clampPack_32_lt_u32 true _
  · simp only [show (32 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    exact clampPack_32_lt_u32 true _
  · simp only [show (32 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    exact clampPack_32_lt_u32 true _
  · simp only [show (32 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    split
    · decide
    · exact clampPack_32_lt_u32 true _
  · simp only [show (32 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    split
    · decide
    · exact clampPack_32_lt_u32 true _
  · exact mask32_lt_u32 _
  · exact mask32_lt_u32 _
  · exact mask32_lt_u32 _
  · exact mask32_lt_u32 _
  · simp only [↓reduceIte]; exact clampPack_32_lt_u32 true _
  · split <;> decide
  · split <;> decide
  · split <;> decide
  · split <;> decide
  · split <;> decide
  · split <;> decide

private theorem evalUnop_i32_lt_u32 (op : UnOp) (a : BitVec 128) :
    (evalUnop .i32 op a).1.toNat < 4294967296 := by
  cases op with
  | neg =>
      simp only [evalUnop, satSub, Ty.scalarWidth, Ty.isScalar, Ty.isSigned,
        show (32 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      exact clampPack_32_lt_u32 true _
  | bnot =>
      simp only [evalUnop, Ty.scalarWidth]
      exact mask32_lt_u32 _
  | lnot =>
      simp only [evalUnop]
      split <;> decide

/-- Environment invariant: every bound scalar variable fits in 32 bits (`< 2^32`). -/
private def envIs32 (env : Env) : Prop :=
  ∀ nm v, envLookup env nm = some (.scalar v) → v.toNat < 4294967296

private theorem envIs32_nil : envIs32 [] := by
  intro nm v h; simp [envLookup] at h

private theorem envIs32_set (env : Env) (x : String) (v : BitVec 128)
    (he : envIs32 env) (hv : v.toNat < 4294967296) : envIs32 (envSet env x (.scalar v)) := by
  intro nm w hlu
  simp only [envLookup, envSet, List.find?] at hlu
  split at hlu
  · injection hlu with h1; injection h1 with h2; subst h2; exact hv
  · exact he nm w hlu

private theorem evalDeclShapeExpr_lt_u32 (lets : Env) (hlets : envIs32 lets) (pVal : BitVec 128)
    (hp : pVal.toNat < 4294967296) :
    ∀ s v, evalDeclShapeExpr lets pVal s = some v → v.toNat < 4294967296 := by
  intro s
  induction s generalizing pVal with
  | boxS _ _ _ | sphereS _ =>
      intro v h; simp only [evalDeclShapeExpr, Option.some.injEq] at h; subst h; exact evalBinop_i32_lt_u32 ..
  | varS nm =>
      intro v h; unfold evalDeclShapeExpr at h
      cases hlu : envLookup lets nm with
      | none => simp [hlu] at h
      | some val =>
          rw [hlu] at h; cases val with
          | scalar w => simp [scalarOf] at h; subst h; exact hlets nm w hlu
          | _ => simp [scalarOf] at h
  | unionS a b iha ihb =>
      intro v h; unfold evalDeclShapeExpr at h
      cases ha : evalDeclShapeExpr lets pVal a with
      | none => simp [ha] at h
      | some va =>
          cases hb : evalDeclShapeExpr lets pVal b with
          | none => simp [ha, hb] at h
          | some vb =>
              simp only [ha, hb, Option.some.injEq] at h; subst h
              unfold declMinI32; split
              · exact iha pVal hp va ha
              · exact ihb pVal hp vb hb
  | interS a b iha ihb =>
      intro v h; unfold evalDeclShapeExpr at h
      cases ha : evalDeclShapeExpr lets pVal a with
      | none => simp [ha] at h
      | some va =>
          cases hb : evalDeclShapeExpr lets pVal b with
          | none => simp [ha, hb] at h
          | some vb =>
              simp only [ha, hb, Option.some.injEq] at h; subst h
              unfold declMaxI32; split
              · exact iha pVal hp va ha
              · exact ihb pVal hp vb hb
  | diffS a b iha _ =>
      intro v h; unfold evalDeclShapeExpr at h
      cases ha : evalDeclShapeExpr lets pVal a with
      | none => simp [ha] at h
      | some va =>
          cases hb : evalDeclShapeExpr lets pVal b with
          | none => simp [ha, hb] at h
          | some vb =>
              simp only [ha, hb, Option.some.injEq] at h; subst h
              unfold declMaxI32; split
              · exact iha pVal hp va ha
              · exact evalUnop_i32_lt_u32 .neg vb
  | moveS s dx dy dz ihs =>
      intro v h; unfold evalDeclShapeExpr at h
      exact ihs _ (evalBinop_i32_lt_u32 ..) v h
  | repS s rx ry rz ihs =>
      intro v h; unfold evalDeclShapeExpr at h
      have hc : (declClampIdx (rx + ry + rz + 1) pVal).toNat < 4294967296 := by
        unfold declClampIdx; split
        · exact evalBinop_i32_lt_u32 ..
        · exact evalBinop_i32_lt_u32 ..
      exact ihs _ hc v h

private theorem evalDeclExpr_lt_u32 (sm : DeclSlotMap) (vars : Env) (hvars : envIs32 vars)
    (mem : Mem) : ∀ (inPrev : Bool) (e : DeclExpr) (v : BitVec 128),
      evalDeclExpr sm vars mem inPrev e = some v → v.toNat < 4294967296
  | _, .lit _, _, h => by
      simp only [evalDeclExpr, Option.some.injEq] at h; subst h; exact mask32_lt_u32 _
  | _, .boolLit b, _, h => by
      simp only [evalDeclExpr, Option.some.injEq] at h; subst h; cases b <;> decide
  | _, .strLit _, _, h => by
      simp only [evalDeclExpr, Option.some.injEq] at h; subst h; decide
  | _, .var nm, v, h => by
      unfold evalDeclExpr at h
      cases hic : sm.lookupInitialFieldConst nm with
      | some c =>
          rw [hic] at h; injection h with hv; subst hv; exact mask32_lt_u32 _
      | none =>
          rw [hic] at h
          cases hlu : envLookup vars nm with
          | none => simp [hlu] at h
          | some val =>
              rw [hlu] at h; cases val with
              | scalar w => simp [scalarOf] at h; subst h; exact hvars nm w hlu
              | _ => simp [scalarOf] at h
  | inPrev, .vec3Lit x y z, v, h => by
      unfold evalDeclExpr at h
      cases hx : evalDeclExpr sm vars mem inPrev x <;> simp [hx] at h
      cases hy : evalDeclExpr sm vars mem inPrev y <;> simp [hy] at h
      cases hz : evalDeclExpr sm vars mem inPrev z <;> simp [hz] at h
      subst h; exact evalBinop_i32_lt_u32 ..
  | inPrev, .binop op a b, v, h => by
      unfold evalDeclExpr at h
      cases ha : evalDeclExpr sm vars mem inPrev a <;> simp [ha] at h
      cases hb : evalDeclExpr sm vars mem inPrev b <;> simp [hb] at h
      subst h; unfold evalDeclBinOp; cases op <;> exact evalBinop_i32_lt_u32 ..
  | _, .unop .prev a, v, h => evalDeclExpr_lt_u32 sm vars hvars mem true a v h
  | _, .unop .hold a, v, h => evalDeclExpr_lt_u32 sm vars hvars mem false a v h
  | inPrev, .unop .neg a, v, h | inPrev, .unop .not a, v, h | inPrev, .unop .bitNot a, v, h => by
      unfold evalDeclExpr at h
      cases ha : evalDeclExpr sm vars mem inPrev a <;> simp [ha] at h
      subst h; exact evalUnop_i32_lt_u32 ..
  | inPrev, .indexGet f i, v, h => by
      unfold evalDeclExpr at h
      cases hlu : sm.lookupField f <;> simp [hlu] at h
      cases hi : evalDeclExpr sm vars mem inPrev i <;> simp [hi] at h
      exact declReadI32_lt_u32 _ _ _ v h
  | inPrev, .entityField en i fl, v, h => by
      unfold evalDeclExpr at h
      cases hlu : sm.lookupEntityField en fl <;> simp [hlu] at h
      cases hi : evalDeclExpr sm vars mem inPrev i <;> simp [hi] at h
      exact declReadI32_lt_u32 _ _ _ v h
  | inPrev, .fieldGet b _, v, h => evalDeclExpr_lt_u32 sm vars hvars mem inPrev b v h
  | inPrev, .sliceAll en fl, v, h => by
      unfold evalDeclExpr at h
      cases hlu : sm.lookupEntityField en fl <;> simp [hlu] at h
      exact declReadI32_lt_u32 _ _ _ v h
  | _, .letE _ _ _, _, h | _, .ifE _ _ _, _, h | _, .matchE _ _, _, h
  | _, .repeatE _ _ _ _, _, h | _, .foldE _ _ _ _ _, _, h
  | _, .forExpr _ _ _, _, h | _, .soacMap _ _ _, _, h
  | _, .soacReduce _ _ _, _, h | _, .soacScan _ _ _, _, h
  | _, .call _ _, _, h => by simp [evalDeclExpr] at h

private theorem evalDeclSoacOp_lt_u32 (op : SoacOp) (a b : BitVec 128)
    (ha : a.toNat < 4294967296) (hb : b.toNat < 4294967296) :
    (evalDeclSoacOp op a b).toNat < 4294967296 := by
  cases op with
  | add | xor | bitAnd | bitOr | sub => exact evalBinop_i32_lt_u32 ..
  | min =>
      simp only [evalDeclSoacOp, declMinI32]
      split
      · exact ha
      · exact hb
  | max =>
      simp only [evalDeclSoacOp, declMaxI32]
      split
      · exact ha
      · exact hb

private theorem evalDeclExprFull_lt_u32 (p : DeclProg) (sm : DeclSlotMap) :
    ∀ fuel inPrev vars, envIs32 vars → ∀ mem e v,
      evalDeclExprFull p sm fuel inPrev vars mem e = some v → v.toNat < 4294967296 := by
  intro fuel
  induction fuel with
  | zero => intro _ _ _ _ _ _ h; simp [evalDeclExprFull] at h
  | succ f ih =>
      intro inPrev vars hvars mem e v h
      unfold evalDeclExprFull at h
      split at h
      · exact evalDeclExpr_lt_u32 sm vars hvars mem inPrev e v h
      · cases e with
        | letE x rhs body =>
            dsimp only at h
            cases hr : evalDeclExprFull p sm f inPrev vars mem rhs with
            | none => simp [hr] at h
            | some vr =>
                rw [hr] at h
                exact ih inPrev _ (envIs32_set vars x vr hvars (ih inPrev vars hvars mem rhs vr hr)) mem body v h
        | ifE c t fl =>
            dsimp only at h
            cases hc : evalDeclExprFull p sm f inPrev vars mem c with
            | none => simp [hc] at h
            | some vc =>
                rw [hc] at h; dsimp only at h; split at h
                · exact ih inPrev vars hvars mem t v h
                · exact ih inPrev vars hvars mem fl v h
        | matchE sc arms =>
            dsimp only at h
            cases hsc : evalDeclExprFull p sm f inPrev vars mem sc with
            | none => simp [hsc] at h
            | some vs =>
                rw [hsc] at h; dsimp only at h
                have hvs : vs.toNat < 4294967296 := ih inPrev vars hvars mem sc vs hsc
                have harms : ∀ arms' vars', envIs32 vars' →
                    evalDeclArmsAux sm vs (fun e' b => evalDeclExprFull p sm f inPrev e' mem b) vars' arms' = some v →
                    v.toNat < 4294967296 := by
                  intro arms'
                  induction arms' with
                  | nil =>
                      intro _ _ hm
                      simp only [evalDeclArmsAux, Option.some.injEq] at hm
                      subst hm; decide
                  | cons hd tl iha =>
                      intro vars' hv' hm
                      rcases hd with ⟨pat, bd⟩
                      cases pat with
                      | wild => exact ih inPrev vars' hv' mem bd v hm
                      | lit _ =>
                          unfold evalDeclArmsAux at hm; dsimp only at hm; split at hm
                          · exact ih inPrev vars' hv' mem bd v hm
                          · exact iha vars' hv' hm
                      | boolLit b =>
                          unfold evalDeclArmsAux at hm
                          cases b
                          · simp only [Bool.false_eq_true, ↓reduceIte] at hm; split at hm
                            · exact ih inPrev vars' hv' mem bd v hm
                            · exact iha vars' hv' hm
                          · simp only [↓reduceIte] at hm; split at hm
                            · exact ih inPrev vars' hv' mem bd v hm
                            · exact iha vars' hv' hm
                      | variant _ bnd =>
                          unfold evalDeclArmsAux at hm; dsimp only at hm; split at hm
                          · cases bnd with
                            | none => exact ih inPrev vars' hv' mem bd v hm
                            | some nm => exact ih inPrev _ (envIs32_set vars' nm vs hv' hvs) mem bd v hm
                          · exact iha vars' hv' hm
                exact harms arms vars hvars h
        | repeatE k acc init body =>
            dsimp only at h
            cases hi : evalDeclExprFull p sm f inPrev vars mem init with
            | none => simp [hi] at h
            | some v0 =>
                rw [hi] at h
                have hrep : ∀ n a, a.toNat < 4294967296 →
                    evalDeclRepeatLoop (fun a' => evalDeclExprFull p sm f inPrev (envSet vars acc (.scalar a')) mem body) n a = some v →
                    v.toNat < 4294967296 := by
                  intro n; induction n with
                  | zero => intro a ha hm; simp only [evalDeclRepeatLoop, Option.some.injEq] at hm; subst hm; exact ha
                  | succ n' ihr =>
                      intro a ha hm; unfold evalDeclRepeatLoop at hm
                      cases hb : evalDeclExprFull p sm f inPrev (envSet vars acc (.scalar a)) mem body with
                      | none => simp [hb] at hm
                      | some a1 => rw [hb] at hm; exact ihr a1 (ih inPrev _ (envIs32_set vars acc a hvars ha) mem body a1 hb) hm
                exact hrep k v0 (ih inPrev vars hvars mem init v0 hi) h
        | foldE iv dom acc init body =>
            dsimp only at h
            cases hi : evalDeclExprFull p sm f inPrev vars mem init with
            | none => simp [hi] at h
            | some v0 =>
                rw [hi] at h
                have hfld : ∀ rem cur a, a.toNat < 4294967296 →
                    evalDeclFoldLoop (fun i a' => evalDeclExprFull p sm f inPrev (envSet (envSet vars acc (.scalar a')) iv (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i)))) mem body) rem cur a = some v →
                    v.toNat < 4294967296 := by
                  intro rem; induction rem with
                  | zero => intro _ a ha hm; simp only [evalDeclFoldLoop, Option.some.injEq] at hm; subst hm; exact ha
                  | succ r ihf =>
                      intro cur a ha hm; unfold evalDeclFoldLoop at hm
                      cases hb : evalDeclExprFull p sm f inPrev (envSet (envSet vars acc (.scalar a)) iv (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 cur)))) mem body with
                      | none => simp [hb] at hm
                      | some a1 =>
                          rw [hb] at hm
                          have he' := envIs32_set (envSet vars acc (.scalar a)) iv (Val.maskToWidth 32 (BitVec.ofNat 128 cur)) (envIs32_set vars acc a hvars ha) (mask32_lt_u32 (BitVec.ofNat 128 cur))
                          exact ihf (cur + 1) a1 (ih inPrev _ he' mem body a1 hb) hm
                exact hfld _ 0 v0 (ih inPrev vars hvars mem init v0 hi) h
        | forExpr iv dom body | soacMap iv dom body =>
            dsimp only at h
            have hfld : ∀ rem cur a, a.toNat < 4294967296 →
                evalDeclFoldLoop (fun i a' => (evalDeclExprFull p sm f inPrev (envSet vars iv (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i)))) mem body).map (fun b => (evalBinop .i32 .add a' b).1)) rem cur a = some v →
                v.toNat < 4294967296 := by
              intro rem; induction rem with
              | zero => intro _ a ha hm; simp only [evalDeclFoldLoop, Option.some.injEq] at hm; subst hm; exact ha
              | succ r ihf =>
                  intro cur a ha hm; unfold evalDeclFoldLoop at hm
                  cases hb : evalDeclExprFull p sm f inPrev (envSet vars iv (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 cur)))) mem body with
                  | none => simp [hb] at hm
                  | some b => rw [hb] at hm; simp only [Option.map_some] at hm; exact ihf (cur + 1) _ (evalBinop_i32_lt_u32 ..) hm
            exact hfld _ 0 0 (by decide) h
        | soacReduce op init src | soacScan op init src =>
            have hfoldSoac : ∀ (iv : String) (body : DeclExpr) (rem cur : Nat) (a : BitVec 128),
                a.toNat < 4294967296 →
                evalDeclFoldLoop (fun i a' => (evalDeclExprFull p sm f inPrev (envSet vars iv (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i)))) mem body).map (evalDeclSoacOp op a')) rem cur a = some v →
                v.toNat < 4294967296 := by
              intro iv body rem; induction rem with
              | zero => intro _ a ha hm; simp only [evalDeclFoldLoop, Option.some.injEq] at hm; subst hm; exact ha
              | succ r ihf =>
                  intro cur a ha hm; unfold evalDeclFoldLoop at hm
                  cases hb : evalDeclExprFull p sm f inPrev (envSet vars iv (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 cur)))) mem body with
                  | none => simp [hb] at hm
                  | some b =>
                      rw [hb] at hm; simp only [Option.map_some] at hm
                      have he' := envIs32_set vars iv (Val.maskToWidth 32 (BitVec.ofNat 128 cur)) hvars (mask32_lt_u32 (BitVec.ofNat 128 cur))
                      exact ihf (cur + 1) _ (evalDeclSoacOp_lt_u32 op a b ha (ih inPrev _ he' mem body b hb)) hm
            have hplain : ∀ s',
                (match evalDeclExprFull p sm f inPrev vars mem init, evalDeclExprFull p sm f inPrev vars mem s' with
                 | some vi, some vs => some (evalDeclSoacOp op vi vs) | _, _ => none) = some v →
                v.toNat < 4294967296 := by
              intro s' hm
              cases hi : evalDeclExprFull p sm f inPrev vars mem init <;> simp [hi] at hm
              cases hs : evalDeclExprFull p sm f inPrev vars mem s' <;> simp [hs] at hm
              subst hm
              exact evalDeclSoacOp_lt_u32 op _ _ (ih inPrev vars hvars mem init _ hi) (ih inPrev vars hvars mem s' _ hs)
            cases src with
            | forExpr iv dom body | soacMap iv dom body =>
                dsimp only at h
                cases hi : evalDeclExprFull p sm f inPrev vars mem init with
                | none => simp [hi] at h
                | some v0 => rw [hi] at h; exact hfoldSoac iv body _ 0 v0 (ih inPrev vars hvars mem init v0 hi) h
            | _ => exact hplain _ h
        | binop op a b =>
            dsimp only at h
            cases ha : evalDeclExprFull p sm f inPrev vars mem a <;> simp [ha] at h
            cases hb : evalDeclExprFull p sm f inPrev vars mem b <;> simp [hb] at h
            subst h; unfold evalDeclBinOp; cases op <;> exact evalBinop_i32_lt_u32 ..
        | unop op a =>
            cases op with
            | prev => exact ih true vars hvars mem a v h
            | hold => exact ih false vars hvars mem a v h
            | _ =>
                dsimp only at h
                cases ha : evalDeclExprFull p sm f inPrev vars mem a <;> simp [ha] at h
                subst h; exact evalUnop_i32_lt_u32 ..
        | vec3Lit x y z =>
            dsimp only at h
            cases hx : evalDeclExprFull p sm f inPrev vars mem x <;> simp [hx] at h
            cases hy : evalDeclExprFull p sm f inPrev vars mem y <;> simp [hy] at h
            cases hz : evalDeclExprFull p sm f inPrev vars mem z <;> simp [hz] at h
            subst h; exact evalBinop_i32_lt_u32 ..
        | call fn args =>
            dsimp only at h
            by_cases hsh : (fn == "sheaf_h1") = true
            · simp only [hsh, ↓reduceIte] at h
              cases args with
              | cons a1 r1 =>
                  cases a1 with
                  | sliceAll en fld =>
                      cases r1 with
                      | cons a2 r2 =>
                          cases a2 with
                          | var edgeDom =>
                              cases r2 with
                              | nil =>
                                  dsimp only at h
                                  cases h1 : sm.lookupEntityField en fld with
                                  | none => simp [h1] at h
                                  | some efs =>
                                      cases h2 : sm.neighborBaseOf edgeDom with
                                      | none => simp [h1, h2] at h
                                      | some br =>
                                          rw [h1, h2] at h; dsimp only at h
                                          have hsh_lt : ∀ rem cur acc, acc.toNat < 4294967296 →
                                              evalDeclSheafH1 mem inPrev efs.off efs.card br.2 rem cur acc = some v → v.toNat < 4294967296 := by
                                            intro rem; induction rem with
                                            | zero => intro _ a ha hm; simp only [evalDeclSheafH1, Option.some.injEq] at hm; subst hm; exact ha
                                            | succ r ihs =>
                                                intro cur a ha hm; unfold evalDeclSheafH1 at hm; dsimp only at hm
                                                split at hm
                                                · exact ihs (cur + 1) _ (evalBinop_i32_lt_u32 ..) hm
                                                · simp at hm
                                          exact hsh_lt efs.card 0 0 (by decide) h
                              | cons _ _ => simp at h
                          | _ => simp at h
                      | nil => simp at h
                  | _ => simp at h
              | nil => simp at h
            · simp only [hsh, Bool.false_eq_true, ↓reduceIte] at h
              by_cases h1 : (fn == "abs") = true
              · simp only [h1, ↓reduceIte] at h
                cases args with
                | cons a xs =>
                    cases xs with
                    | nil =>
                        dsimp only at h
                        cases ha : evalDeclExprFull p sm f inPrev vars mem a with
                        | none => simp [ha] at h
                        | some va =>
                            rw [ha] at h; simp only [Option.map_some, Option.some.injEq] at h
                            subst h; unfold declAbsI32; split
                            · exact evalUnop_i32_lt_u32 .neg va
                            · exact ih inPrev vars hvars mem a va ha
                    | cons _ _ => simp at h
                | nil => simp at h
              · simp only [h1, Bool.false_eq_true, ↓reduceIte] at h
                by_cases h2 : (fn == "min") = true
                · simp only [h2, ↓reduceIte] at h
                  cases args with
                  | cons a r1 =>
                      cases r1 with
                      | cons b r2 =>
                          cases r2 with
                          | nil =>
                              dsimp only at h
                              cases ha : evalDeclExprFull p sm f inPrev vars mem a with
                              | none => simp [ha] at h
                              | some va =>
                                  cases hb : evalDeclExprFull p sm f inPrev vars mem b with
                                  | none => simp [ha, hb] at h
                                  | some vb =>
                                      simp only [ha, hb, Option.some.injEq] at h
                                      subst h; unfold declMinI32; split
                                      · exact ih inPrev vars hvars mem a va ha
                                      · exact ih inPrev vars hvars mem b vb hb
                          | cons _ _ => simp at h
                      | nil => simp at h
                  | nil => simp at h
                · simp only [h2, Bool.false_eq_true, ↓reduceIte] at h
                  by_cases h3 : (fn == "max") = true
                  · simp only [h3, ↓reduceIte] at h
                    cases args with
                    | cons a r1 =>
                        cases r1 with
                        | cons b r2 =>
                            cases r2 with
                            | nil =>
                                dsimp only at h
                                cases ha : evalDeclExprFull p sm f inPrev vars mem a with
                                | none => simp [ha] at h
                                | some va =>
                                    cases hb : evalDeclExprFull p sm f inPrev vars mem b with
                                    | none => simp [ha, hb] at h
                                    | some vb =>
                                        simp only [ha, hb, Option.some.injEq] at h
                                        subst h; unfold declMaxI32; split
                                        · exact ih inPrev vars hvars mem a va ha
                                        · exact ih inPrev vars hvars mem b vb hb
                            | cons _ _ => simp at h
                        | nil => simp at h
                    | nil => simp at h
                  · simp only [h3, Bool.false_eq_true, ↓reduceIte] at h
                    cases hsd : lookupDeclShape p fn with
                    | some sd =>
                        rw [hsd] at h; dsimp only at h
                        cases args with
                        | cons a0 rest =>
                            cases rest with
                            | nil =>
                                dsimp only at h
                                cases ha : evalDeclExprFull p sm f inPrev vars mem a0 <;> simp [ha] at h
                                rename_i va
                                have hva := ih inPrev vars hvars mem a0 va ha
                                unfold evalDeclShape at h; dsimp only at h
                                have hlets32 : ∀ ls acc res, envIs32 acc →
                                    evalDeclShapeLets va ls acc = some res → envIs32 res := by
                                  intro ls; induction ls with
                                  | nil => intro acc res ha' hm; simp only [evalDeclShapeLets, Option.some.injEq] at hm; subst hm; exact ha'
                                  | cons pr tl ihl =>
                                      intro acc res ha' hm; unfold evalDeclShapeLets at hm
                                      cases he : evalDeclShapeExpr acc va pr.2 with
                                      | none => simp [he] at hm
                                      | some d =>
                                          rw [he] at hm; dsimp only at hm
                                          exact ihl _ res (envIs32_set acc pr.1 d ha' (evalDeclShapeExpr_lt_u32 acc ha' va hva pr.2 d he)) hm
                                cases hfl : evalDeclShapeLets va sd.lets (envSet [] sd.paramName (.scalar va)) with
                                | none => simp [hfl] at h
                                | some env1 =>
                                    rw [hfl] at h; dsimp only at h
                                    have henv1 := hlets32 sd.lets _ env1 (envIs32_set [] sd.paramName va envIs32_nil hva) hfl
                                    cases hlu : envLookup env1 sd.evalArg with
                                    | none => simp [hlu] at h
                                    | some val =>
                                        rw [hlu] at h; cases val with
                                        | scalar pv =>
                                            simp only [Option.bind_some, scalarOf] at h
                                            exact evalDeclShapeExpr_lt_u32 env1 henv1 pv (henv1 sd.evalArg pv hlu) sd.body v h
                                        | _ => simp [scalarOf] at h
                            | cons _ _ => simp at h
                        | nil => simp at h
                    | none =>
                        rw [hsd] at h; dsimp only at h
                        cases hst : lookupDeclStep p fn with
                        | none => simp [hst] at h
                        | some st =>
                            rw [hst] at h; dsimp only at h
                            split at h
                            · simp at h
                            · have hlist32 : ∀ as vs,
                                  evalDeclExprListAux (evalDeclExprFull p sm f inPrev vars mem) as = some vs →
                                  ∀ w ∈ vs, w.toNat < 4294967296 := by
                                intro as; induction as with
                                | nil => intro vs hm w hw; simp only [evalDeclExprListAux, Option.some.injEq] at hm; subst hm; cases hw
                                | cons a tl iha =>
                                    intro vs hm w hw; unfold evalDeclExprListAux at hm
                                    cases ha : evalDeclExprFull p sm f inPrev vars mem a with
                                    | none => simp [ha] at hm
                                    | some va =>
                                        rw [ha] at hm
                                        cases htl : evalDeclExprListAux (evalDeclExprFull p sm f inPrev vars mem) tl with
                                        | none => simp [htl] at hm
                                        | some vtl =>
                                            rw [htl] at hm; simp only [Option.some.injEq] at hm; subst hm
                                            rcases List.mem_cons.mp hw with rfl | hrest
                                            · exact ih inPrev vars hvars mem a w ha
                                            · exact iha vtl htl w hrest
                              cases hma : evalDeclExprListAux (evalDeclExprFull p sm f inPrev vars mem) args with
                              | none => simp [hma] at h
                              | some vals =>
                                  rw [hma] at h; dsimp only at h
                                  have hvals := hlist32 args vals hma
                                  have hcallEnv : envIs32 ((st.params.zip vals).map (fun pr => (pr.1.1, Val.scalar pr.2))) := by
                                    intro nm w hlu
                                    unfold envLookup at hlu
                                    cases hf : List.find? (fun p_1 => p_1.1 == nm) ((st.params.zip vals).map (fun pr => (pr.1.1, Val.scalar pr.2))) with
                                    | none => simp [hf] at hlu
                                    | some prf =>
                                        rw [hf] at hlu; simp only [Option.map_some, Option.some.injEq] at hlu
                                        have hmem := List.mem_of_find?_eq_some hf
                                        rcases List.mem_map.mp hmem with ⟨⟨pr1, pr2⟩, hzip, heq⟩
                                        have hwEq : Val.scalar pr2 = Val.scalar w := by rw [← hlu]; exact congrArg Prod.snd heq
                                        injection hwEq with hw'
                                        subst hw'
                                        exact hvals pr2 (List.of_mem_zip hzip).2
                                  exact ih false _ hcallEnv mem st.body v h
        | _ => simp at h

private theorem evalDeclCountLoop_conserves (bodyFn : Nat → Env → Mem → Option (Env × Mem))
    (fs : FieldSlot)
    (hbody : ∀ i e m e' m', envIs32 e → bodyFn i e m = some (e', m') →
      envIs32 e' ∧ fieldWrapSum32 m' fs = fieldWrapSum32 m fs) :
    ∀ v rem cur env mem env' mem', envIs32 env →
      evalDeclCountLoop bodyFn v rem cur env mem = some (env', mem') →
      envIs32 env' ∧ fieldWrapSum32 mem' fs = fieldWrapSum32 mem fs := by
  intro v rem
  induction rem with
  | zero =>
      intro cur env mem env' mem' he h
      simp only [evalDeclCountLoop, Option.some.injEq, Prod.mk.injEq] at h
      rw [← h.1, ← h.2]; exact ⟨he, rfl⟩
  | succ r ih =>
      intro cur env mem env' mem' he h
      unfold evalDeclCountLoop at h
      cases hb : bodyFn cur env mem with
      | none => simp [hb] at h
      | some res1 =>
          rcases res1 with ⟨e1, m1⟩
          rw [hb] at h; dsimp only at h
          have h1 := hbody cur env mem e1 m1 he hb
          have he1 : envIs32 (envSet e1 v (.scalar (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 cur)) (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1)) :=
            envIs32_set e1 v _ h1.1 (evalBinop_i32_lt_u32 ..)
          have h2 := ih (cur + 1) _ m1 env' mem' he1 h
          exact ⟨h2.1, by rw [h2.2, h1.2]⟩

private theorem evalDeclDynStmts_conserves_field (p : DeclProg) (sm : DeclSlotMap) (fs : FieldSlot)
    (hfsLookup : sm.lookupField fs.name = some fs)
    (hiso : fieldSlotIsolated sm fs = true) (exprFuel : Nat) :
    ∀ (fuel : Nat) (sts : List DynStmt) (env : Env) (mem : Mem) (env' : Env) (mem' : Mem),
      envIs32 env →
      dynStmtsConserveField fs.name fuel sts = true →
      evalDeclDynStmts p sm exprFuel env mem sts = some (env', mem') →
      envIs32 env' ∧ fieldWrapSum32 mem' fs = fieldWrapSum32 mem fs := by
  have hiso0 := hiso
  simp only [fieldSlotIsolated, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hiso
  rcases hiso with ⟨⟨⟨⟨⟨⟨⟨hpos, hge4⟩, hbytes⟩, hbound⟩, hfields⟩, hentities⟩, hpools⟩, hchans⟩
  intro fuel
  induction fuel with
  | zero =>
      intro sts _ _ _ _ _ hcons _
      simp [dynStmtsConserveField] at hcons
  | succ f ih =>
      intro sts env mem env' mem' henv hcons hev
      cases sts with
      | nil =>
          simp only [evalDeclDynStmts, Option.some.injEq, Prod.mk.injEq] at hev
          rw [← hev.1, ← hev.2]; exact ⟨henv, rfl⟩
      | cons st rest =>
          simp only [dynStmtsConserveField, Bool.and_eq_true] at hcons
          rcases hcons with ⟨hstOk, hrestOk⟩
          unfold evalDeclDynStmts at hev
          cases h1 : evalDeclDynStmt p sm exprFuel env mem st with
          | none => simp [h1] at hev
          | some res1 =>
              rcases res1 with ⟨e1, m1⟩
              rw [h1] at hev
              have hst : envIs32 e1 ∧ fieldWrapSum32 m1 fs = fieldWrapSum32 mem fs := by
                cases st with
                | letS x e =>
                    unfold evalDeclDynStmt at h1
                    cases hr : evalDeclExprFull p sm exprFuel false env mem e with
                    | none => simp [hr] at h1
                    | some v =>
                        rw [hr] at h1; simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h1
                        rw [← h1.1, ← h1.2]
                        exact ⟨envIs32_set env x v henv (evalDeclExprFull_lt_u32 p sm exprFuel false env henv mem e v hr), rfl⟩
                | shear tgt op rhs =>
                    cases tgt with
                    | varT vn =>
                        unfold evalDeclDynStmt at h1; dsimp only at h1
                        cases hlu : (envLookup env vn).bind scalarOf with
                        | none => simp [hlu] at h1
                        | some old =>
                            cases hr : evalDeclExprFull p sm exprFuel false env mem rhs with
                            | none => simp [hlu, hr] at h1
                            | some d =>
                                rw [hlu, hr] at h1; simp only [Option.some.injEq, Prod.mk.injEq] at h1
                                rw [← h1.1, ← h1.2]
                                refine ⟨envIs32_set env vn _ henv ?_, rfl⟩
                                cases op
                                · exact mask32_lt_u32 _
                                · exact evalBinop_i32_lt_u32 ..
                    | fieldT fn idxVar =>
                        have hne : fn ≠ fs.name := by simpa [bne_iff_ne] using hstOk
                        unfold evalDeclDynStmt at h1; dsimp only at h1
                        cases hlu : sm.lookupField fn with
                        | none => simp [hlu] at h1
                        | some fs2 =>
                            have hmem2 := lookupField_mem hlu
                            have hdisj2 := hfields fs2 hmem2.1
                            have hne2 : (fs2.name == fs.name) = false := by rw [hmem2.2]; exact beq_false_of_ne hne
                            rw [hne2] at hdisj2
                            simp only [Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hdisj2
                            cases hvi : (envLookup env idxVar).bind scalarOf with
                            | none => simp [hlu, hvi] at h1
                            | some vi =>
                                cases hd : evalDeclExprFull p sm exprFuel false env mem rhs with
                                | none => simp [hlu, hvi, hd] at h1
                                | some delta =>
                                    rw [hlu, hvi, hd] at h1; dsimp only at h1
                                    cases hro : declReadI32 mem .state (declElemByteOff fs2.off fs2.card vi).toNat with
                                    | none => simp [hro] at h1
                                    | some old =>
                                        rw [hro] at h1; dsimp only at h1
                                        cases op <;> dsimp only at h1
                                        · cases hw : declWriteI32 mem .state (declElemByteOff fs2.off fs2.card vi).toNat (declWrapAdd32 old delta) with
                                          | none => rw [hw] at h1; simp at h1
                                          | some m2 =>
                                              rw [hw] at h1; simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h1
                                              rw [← h1.1, ← h1.2]
                                              rcases declElemByteOff_eq fs2.off fs2.card hdisj2.1.1 hdisj2.1.2 vi with ⟨k, hk, heq⟩
                                              rw [heq] at hw
                                              exact ⟨henv, fieldWrapSum32_disj_write mem m2 fs (fs2.off + 4 * k) _ hw (by omega)⟩
                                        · cases hw : declWriteI32 mem .state (declElemByteOff fs2.off fs2.card vi).toNat (evalBinop .i32 .bxor old delta).1 with
                                          | none => rw [hw] at h1; simp at h1
                                          | some m2 =>
                                              rw [hw] at h1; simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h1
                                              rw [← h1.1, ← h1.2]
                                              rcases declElemByteOff_eq fs2.off fs2.card hdisj2.1.1 hdisj2.1.2 vi with ⟨k, hk, heq⟩
                                              rw [heq] at hw
                                              exact ⟨henv, fieldWrapSum32_disj_write mem m2 fs (fs2.off + 4 * k) _ hw (by omega)⟩
                    | entityT en idxVar fld =>
                        unfold evalDeclDynStmt at h1; dsimp only at h1
                        cases hlu : sm.lookupEntityField en fld with
                        | none => simp [hlu] at h1
                        | some efs =>
                            have hdisjE := hentities efs (lookupEntityField_mem hlu)
                            cases hvi : (envLookup env idxVar).bind scalarOf with
                            | none => simp [hlu, hvi] at h1
                            | some vi =>
                                cases hd : evalDeclExprFull p sm exprFuel false env mem rhs with
                                | none => simp [hlu, hvi, hd] at h1
                                | some delta =>
                                    rw [hlu, hvi, hd] at h1; dsimp only at h1
                                    cases hro : declReadI32 mem .state (declElemByteOff efs.off efs.card vi).toNat with
                                    | none => simp [hro] at h1
                                    | some old =>
                                        rw [hro] at h1; dsimp only at h1
                                        cases op <;> dsimp only at h1
                                        · cases hw : declWriteI32 mem .state (declElemByteOff efs.off efs.card vi).toNat (declWrapAdd32 old delta) with
                                          | none => rw [hw] at h1; simp at h1
                                          | some m2 =>
                                              rw [hw] at h1; simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h1
                                              rw [← h1.1, ← h1.2]
                                              rcases declElemByteOff_eq efs.off efs.card hdisjE.1.1 hdisjE.1.2 vi with ⟨k, hk, heq⟩
                                              rw [heq] at hw
                                              exact ⟨henv, fieldWrapSum32_disj_write mem m2 fs (efs.off + 4 * k) _ hw (by omega)⟩
                                        · cases hw : declWriteI32 mem .state (declElemByteOff efs.off efs.card vi).toNat (evalBinop .i32 .bxor old delta).1 with
                                          | none => rw [hw] at h1; simp at h1
                                          | some m2 =>
                                              rw [hw] at h1; simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h1
                                              rw [← h1.1, ← h1.2]
                                              rcases declElemByteOff_eq efs.off efs.card hdisjE.1.1 hdisjE.1.2 vi with ⟨k, hk, heq⟩
                                              rw [heq] at hw
                                              exact ⟨henv, fieldWrapSum32_disj_write mem m2 fs (efs.off + 4 * k) _ hw (by omega)⟩
                | flux fn uVar vVar qExpr =>
                    unfold evalDeclDynStmt at h1; dsimp only at h1
                    cases hlu : sm.lookupField fn with
                    | none => simp [hlu] at h1
                    | some fs2 =>
                        cases hvu : (envLookup env uVar).bind scalarOf with
                        | none => simp [hlu, hvu] at h1
                        | some vu =>
                            cases hvv : (envLookup env vVar).bind scalarOf with
                            | none => simp [hlu, hvu, hvv] at h1
                            | some vv =>
                                cases hq : evalDeclExprFull p sm exprFuel false env mem qExpr with
                                | none => simp [hlu, hvu, hvv, hq] at h1
                                | some qv =>
                                    rw [hlu, hvu, hvv, hq] at h1; dsimp only at h1
                                    cases hru : declReadI32 mem .state (declElemByteOff fs2.off fs2.card vu).toNat with
                                    | none => simp [hru] at h1
                                    | some oldU =>
                                        rw [hru] at h1; dsimp only at h1
                                        cases hwu : declWriteI32 mem .state (declElemByteOff fs2.off fs2.card vu).toNat (declWrapSub32 oldU qv) with
                                        | none => simp [hwu] at h1
                                        | some ma =>
                                            rw [hwu] at h1; dsimp only at h1
                                            cases hrv : declReadI32 ma .state (declElemByteOff fs2.off fs2.card vv).toNat with
                                            | none => simp [hrv] at h1
                                            | some oldV =>
                                                rw [hrv] at h1; dsimp only at h1
                                                cases hwv : declWriteI32 ma .state (declElemByteOff fs2.off fs2.card vv).toNat (declWrapAdd32 oldV qv) with
                                                | none => simp [hwv] at h1
                                                | some mb =>
                                                    rw [hwv] at h1; simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h1
                                                    rw [← h1.1, ← h1.2]
                                                    refine ⟨henv, ?_⟩
                                                    by_cases hsame : fn = fs.name
                                                    · subst hsame
                                                      rw [hfsLookup] at hlu
                                                      injection hlu with hfeq; subst hfeq
                                                      have hqLt := evalDeclExprFull_lt_u32 p sm exprFuel false env henv mem qExpr qv hq
                                                      exact flux_same_field_preserves_sum mem ma mb fs vu vv qv oldU oldV hpos hbound hqLt hru hwu hrv hwv
                                                    · have hmem2 := lookupField_mem hlu
                                                      have hdisj2 := hfields fs2 hmem2.1
                                                      have hne2 : (fs2.name == fs.name) = false := by rw [hmem2.2]; exact beq_false_of_ne hsame
                                                      rw [hne2] at hdisj2
                                                      simp only [Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hdisj2
                                                      rcases declElemByteOff_eq fs2.off fs2.card hdisj2.1.1 hdisj2.1.2 vu with ⟨ku, hku, heqU⟩
                                                      rcases declElemByteOff_eq fs2.off fs2.card hdisj2.1.1 hdisj2.1.2 vv with ⟨kv, hkv, heqV⟩
                                                      rw [heqU] at hwu; rw [heqV] at hwv
                                                      have hs1 := fieldWrapSum32_disj_write mem ma fs (fs2.off + 4 * ku) _ hwu (by omega)
                                                      have hs2 := fieldWrapSum32_disj_write ma mb fs (fs2.off + 4 * kv) _ hwv (by omega)
                                                      rw [hs2, hs1]
                | forEach v dom body =>
                    unfold evalDeclDynStmt at h1; dsimp only at h1
                    cases hdc : sm.domainCard dom with
                    | none => simp [hdc] at h1
                    | some card =>
                        rw [hdc] at h1; dsimp only at h1
                        exact evalDeclCountLoop_conserves _ fs (fun _ e m e' m' he hb => ih body e m e' m' he hstOk hb) v card 0
                          (envSet env v (.scalar 0)) mem e1 m1 (envIs32_set env v 0 henv (by decide)) h1
                | forEdge u v dom body =>
                    unfold evalDeclDynStmt at h1; dsimp only at h1
                    cases hnb : sm.neighborBaseOf dom with
                    | none => simp [hnb] at h1
                    | some br =>
                        rcases br with ⟨base, rad⟩
                        rw [hnb] at h1; dsimp only at h1
                        cases hdc : sm.domainCard base with
                        | none => simp [hdc] at h1
                        | some card =>
                            rw [hdc] at h1; dsimp only at h1
                            exact evalDeclCountLoop_conserves _ fs (fun ui e m e' m' he hb =>
                              have hci : (declClampIdx card (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 ui)) (Val.maskToWidth 32 (BitVec.ofNat 128 rad))).1).toNat < 4294967296 := by
                                unfold declClampIdx; split <;> exact evalBinop_i32_lt_u32 ..
                              ih body _ m e' m' (envIs32_set e v _ he hci) hstOk hb) u card 0
                              (envSet env u (.scalar 0)) mem e1 m1 (envIs32_set env u 0 henv (by decide)) h1
                | spawn poolNm init =>
                    unfold evalDeclDynStmt at h1; dsimp only at h1
                    cases hlp : sm.lookupPool poolNm with
                    | none => simp [hlp] at h1
                    | some ps =>
                        have hdp := hpools ps (lookupPool_mem hlp)
                        cases hv : evalDeclExprFull p sm exprFuel false env mem init with
                        | none => simp [hlp, hv] at h1
                        | some val =>
                            rw [hlp, hv] at h1; dsimp only at h1
                            cases hrc : declReadI32 mem .state ps.countOff with
                            | none => simp [hrc] at h1
                            | some cnt =>
                                rw [hrc] at h1; dsimp only at h1
                                cases hw1 : declWriteI32 mem .state (declElemByteOff ps.activeOff ps.maxCap cnt).toNat 1 with
                                | none => rw [hw1] at h1; simp at h1
                                | some ma =>
                                    rw [hw1] at h1; dsimp only at h1
                                    cases hw2 : declWriteI32 ma .state (declElemByteOff ps.dataOff ps.maxCap cnt).toNat val with
                                    | none => rw [hw2] at h1; simp at h1
                                    | some mb =>
                                        rw [hw2] at h1; dsimp only at h1
                                        generalize hcapW : declClampIdx ps.maxCap (evalBinop .i32 .add cnt (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1 = wcap at h1
                                        cases hw3 : declWriteI32 mb .state ps.countOff wcap with
                                        | none => rw [hw3] at h1; simp at h1
                                        | some mc =>
                                            rw [hw3] at h1; simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h1
                                            rw [← h1.1, ← h1.2]
                                            rcases declElemByteOff_eq ps.activeOff ps.maxCap hdp.1.1.1.1.1 hdp.1.1.1.1.2 cnt with ⟨k1, hk1, heq1⟩
                                            rcases declElemByteOff_eq ps.dataOff ps.maxCap hdp.1.1.1.1.1 hdp.1.1.1.2 cnt with ⟨k2, hk2, heq2⟩
                                            rw [heq1] at hw1; rw [heq2] at hw2
                                            have s1 := fieldWrapSum32_disj_write mem ma fs (ps.activeOff + 4 * k1) 1 hw1 (by omega)
                                            have s2 := fieldWrapSum32_disj_write ma mb fs (ps.dataOff + 4 * k2) val hw2 (by omega)
                                            have s3 := fieldWrapSum32_disj_write mb mc fs ps.countOff wcap hw3 (by omega)
                                            exact ⟨henv, by rw [s3, s2, s1]⟩
                | retire poolNm idxVar =>
                    unfold evalDeclDynStmt at h1; dsimp only at h1
                    cases hlp : sm.lookupPool poolNm with
                    | none => simp [hlp] at h1
                    | some ps =>
                        have hdp := hpools ps (lookupPool_mem hlp)
                        cases hvi : (envLookup env idxVar).bind scalarOf with
                        | none => simp [hlp, hvi] at h1
                        | some vi =>
                            rw [hlp, hvi] at h1; dsimp only at h1
                            cases hw1 : declWriteI32 mem .state (declElemByteOff ps.activeOff ps.maxCap vi).toNat 0 with
                            | none => rw [hw1] at h1; simp at h1
                            | some ma =>
                                rw [hw1] at h1; dsimp only at h1
                                cases hrc : declReadI32 ma .state ps.countOff with
                                | none => rw [hrc] at h1; simp at h1
                                | some cnt =>
                                    rw [hrc] at h1; dsimp only at h1
                                    generalize hdecW : (if (evalBinop .i32 .gt cnt 0).1 != 0 then (evalBinop .i32 .sub cnt (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1 else 0) = wdec at h1
                                    cases hw2 : declWriteI32 ma .state ps.countOff wdec with
                                    | none => rw [hw2] at h1; simp at h1
                                    | some mb =>
                                        rw [hw2] at h1; simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h1
                                        rw [← h1.1, ← h1.2]
                                        rcases declElemByteOff_eq ps.activeOff ps.maxCap hdp.1.1.1.1.1 hdp.1.1.1.1.2 vi with ⟨k1, hk1, heq1⟩
                                        rw [heq1] at hw1
                                        have s1 := fieldWrapSum32_disj_write mem ma fs (ps.activeOff + 4 * k1) 0 hw1 (by omega)
                                        have s2 := fieldWrapSum32_disj_write ma mb fs ps.countOff wdec hw2 (by omega)
                                        exact ⟨henv, by rw [s2, s1]⟩
                | pushChan chanNm val =>
                    unfold evalDeclDynStmt at h1; dsimp only at h1
                    cases hlc : sm.lookupChan chanNm with
                    | none => simp [hlc] at h1
                    | some cs =>
                        rw [hlc] at h1; dsimp only at h1
                        split at h1
                        · cases hv : evalDeclExprFull p sm exprFuel false env mem val with
                          | none => simp [hv] at h1
                          | some v =>
                              cases hrh : declReadI32 mem .output cs.headOff with
                              | none => simp [hv, hrh] at h1
                              | some hd =>
                                  rw [hv, hrh] at h1; dsimp only at h1
                                  cases hw1 : declWriteI32 mem .output (declElemByteOff cs.dataOff cs.cap hd).toNat v with
                                  | none => rw [hw1] at h1; simp at h1
                                  | some ma =>
                                      rw [hw1] at h1; dsimp only at h1
                                      generalize hnhW : declClampIdx cs.cap (evalBinop .i32 .add hd (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1 = wnh at h1
                                      cases hw2 : declWriteI32 ma .output cs.headOff wnh with
                                      | none => rw [hw2] at h1; simp at h1
                                      | some mb =>
                                          rw [hw2] at h1; simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h1
                                          rw [← h1.1, ← h1.2]
                                          have st1 := declWriteI32_other_seg_state mem ma .output _ v (by decide) hw1
                                          have st2 := declWriteI32_other_seg_state ma mb .output _ wnh (by decide) hw2
                                          exact ⟨henv, fieldWrapSum32_of_state_eq mb mem fs (by rw [st2, st1])⟩
                        · simp only [Option.some.injEq, Prod.mk.injEq] at h1
                          rw [← h1.1, ← h1.2]; exact ⟨henv, rfl⟩
                | popChan bindNm chanNm =>
                    unfold evalDeclDynStmt at h1; dsimp only at h1
                    cases hlc : sm.lookupChan chanNm with
                    | none => simp [hlc] at h1
                    | some cs =>
                        rw [hlc] at h1; dsimp only at h1
                        cases hrh : declReadI32 mem cs.seg cs.headOff with
                        | none => simp [hrh] at h1
                        | some hd =>
                            rw [hrh] at h1; dsimp only at h1
                            cases hrv : declReadI32 mem cs.seg (declElemByteOff cs.dataOff cs.cap hd).toNat with
                            | none => simp [hrv] at h1
                            | some v =>
                                rw [hrv] at h1; simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h1
                                rw [← h1.1, ← h1.2]
                                exact ⟨envIs32_set env bindNm v henv (declReadI32_lt_u32 _ _ _ v hrv), rfl⟩
              have hrest := ih rest e1 m1 env' mem' hst.1 hrestOk hev
              exact ⟨hrest.1, by rw [hrest.2, hst.2]⟩

private theorem evalDeclWorldItems_conserves_field (p : DeclProg) (sm : DeclSlotMap) (fs : FieldSlot)
    (hfsLookup : sm.lookupField fs.name = some fs)
    (hiso : fieldSlotIsolated sm fs = true) (exprFuel : Nat) (tick : BitVec 128) :
    ∀ (items : List WorldItem) (env : Env) (mem : Mem) (env' : Env) (mem' : Mem),
      envIs32 env →
      items.all (fun it => match it with | .dynamicsDecl d => dynStmtsConserveField fs.name 64 d.body | _ => true) = true →
      evalDeclWorldItems p sm exprFuel tick env mem items = some (env', mem') →
      fieldWrapSum32 mem' fs = fieldWrapSum32 mem fs := by
  intro items
  induction items with
  | nil =>
      intro env mem env' mem' _ _ hev
      simp only [evalDeclWorldItems, Option.some.injEq, Prod.mk.injEq] at hev
      rw [hev.2]
  | cons it rest ih =>
      intro env mem env' mem' henv hall hev
      simp only [List.all_cons, Bool.and_eq_true] at hall
      cases it with
      | dynamicsDecl d =>
          unfold evalDeclWorldItems at hev
          cases hclk : evalDeclClockCond sm tick mem d.clk with
          | none => simp [hclk] at hev
          | some c =>
              rw [hclk] at hev; dsimp only at hev
              split at hev
              · exact ih env mem env' mem' henv hall.2 hev
              · cases hsnap : (if dynStmtsNeedsSnapshot d.body then evalDeclCopyStateToScratch (sm.usedStateBytes / 4) 0 mem else some mem) with
                | none => simp [hsnap] at hev
                | some mSnap =>
                    rw [hsnap] at hev; dsimp only at hev
                    have hsnapEq : mSnap.state = mem.state := by
                      split at hsnap
                      · exact evalDeclCopyStateToScratch_preserves_state _ 0 mem mSnap hsnap
                      · injection hsnap with hm; rw [hm]
                    cases hdyn : evalDeclDynStmts p sm exprFuel env mSnap d.body with
                    | none => simp [hdyn] at hev
                    | some res1 =>
                        rcases res1 with ⟨e1, m1⟩
                        rw [hdyn] at hev; dsimp only at hev
                        have hd1 := evalDeclDynStmts_conserves_field p sm fs hfsLookup hiso exprFuel 64 d.body env mSnap e1 m1 henv hall.1 hdyn
                        have hrest := ih e1 m1 env' mem' hd1.1 hall.2 hev
                        rw [hrest, hd1.2, fieldWrapSum32_of_state_eq mSnap mem fs hsnapEq]
      | _ =>
          unfold evalDeclWorldItems at hev
          exact ih env mem env' mem' henv hall.2 hev

/-- **Theorem 3 (`fluxConservation_wrapSum32_invariant`)**:
    If `checkFluxConservationCert p lawName cert = true`, then for EVERY tick horizon `t : Nat`
    and EVERY initial memory `m0`, executing `evalDeclSteps p m0 t = some (mt, ret)` preserves
    `fieldWrapSum32 mt fs = fieldWrapSum32 m0 fs` (exact mod-`2^32` conservation for all `t ∈ ℕ`)! -/
theorem fluxConservation_wrapSum32_invariant (p : DeclProg) (lawName : String)
    (cert : FluxConservationCert) (hchk : checkFluxConservationCert p lawName cert = true)
    (L : MemoryLayout) (sm : DeclSlotMap) (hlay : layoutOfDecl p = some (L, sm))
    (fs : FieldSlot) (hfs : sm.lookupField cert.fieldName = some fs) :
    ∀ (t : Nat) (m0 mt : Mem) (ret : BitVec 128),
      evalDeclSteps p m0 t = some (mt, ret) →
      fieldWrapSum32 mt fs = fieldWrapSum32 m0 fs := by
  unfold checkFluxConservationCert at hchk
  split at hchk
  · simp at hchk
  · rw [hlay] at hchk; dsimp only at hchk
    rw [hfs] at hchk; dsimp only at hchk
    simp only [Bool.and_eq_true] at hchk
    have hiso : fieldSlotIsolated sm fs = true := hchk.1.1.1.1.1.1.1.1.1.1.1
    have hcons : progConservesField p cert.fieldName = true := hchk.2
    have hname : fs.name = cert.fieldName := (lookupField_mem hfs).2
    have hge4 : 4 ≤ fs.off := by
      simp only [fieldSlotIsolated, Bool.and_eq_true, decide_eq_true_eq] at hiso
      exact hiso.1.1.1.1.1.1.2
    have hstep1 : ∀ (m m' : Mem) (r : BitVec 128),
        evalDeclStep p m = some (m', r) → fieldWrapSum32 m' fs = fieldWrapSum32 m fs := by
      intro m m' r hst
      unfold evalDeclStep at hst
      rw [hlay] at hst; dsimp only at hst
      cases htick : declReadI32 m .state 0 with
      | none => simp [htick] at hst
      | some tick =>
          rw [htick] at hst; dsimp only at hst
          cases hw : evalDeclWorldItems p sm defaultDeclExprFuel tick [] m p.items with
          | none => simp [hw] at hst
          | some res1 =>
              rcases res1 with ⟨_, m1⟩
              rw [hw] at hst; dsimp only at hst
              generalize hntW : (evalBinop .i32 .add tick (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1 = wnt at hst
              cases hwt : declWriteI32 m1 .state 0 wnt with
              | none => rw [hwt] at hst; simp at hst
              | some m2 =>
                  rw [hwt] at hst
                  simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hst
                  rw [← hst.1]
                  have htickDisj := fieldWrapSum32_disj_write m1 m2 fs 0 wnt hwt (Or.inl hge4)
                  have hfs' : sm.lookupField fs.name = some fs := by rw [hname]; exact hfs
                  have hcons' : p.items.all (fun it => match it with | .dynamicsDecl d => dynStmtsConserveField fs.name 64 d.body | _ => true) = true := by
                    rw [hname]; exact hcons
                  have hwi := evalDeclWorldItems_conserves_field p sm fs hfs' hiso defaultDeclExprFuel tick p.items [] m _ m1 envIs32_nil hcons' hw
                  rw [htickDisj, hwi]
    intro t
    induction t with
    | zero =>
        intro m0 mt ret h
        simp only [evalDeclSteps] at h
        cases hr : declReadI32 m0 .state 0 with
        | none => simp [hr] at h
        | some tv => simp [hr] at h; rw [← h.1]
    | succ t' ih =>
        intro m0 mt ret h
        simp only [evalDeclSteps] at h
        cases hs : evalDeclStep p m0 with
        | none => simp [hs] at h
        | some res1 =>
            rcases res1 with ⟨m1, r1⟩
            rw [hs] at h; dsimp only at h
            split at h
            · simp only [Option.some.injEq, Prod.mk.injEq] at h
              rw [← h.1]
              exact hstep1 m0 m1 r1 hs
            · rw [ih m1 mt ret h, hstep1 m0 m1 r1 hs]

/-! ### Section 4b: Discrete Maximum Principle & `evalDeclLaw` Soundness for `FluxConservationCert` -/

/-- Valid initial memory state matching a `.Wrela 2.0` `DeclProg`'s declared field initializers
    and segment sizes (`layoutOfDecl p = some (L, sm)`). -/
def memMatchesDeclInit (p : DeclProg) (m : Mem) : Prop :=
  ∃ L sm, layoutOfDecl p = some (L, sm) ∧
    m.state.size = L.stateBytes ∧
    m.scratch.size = L.scratchBytes ∧
    ∀ fs ∈ sm.fields, ∀ i < fs.card,
      declReadI32 m .state (fs.off + 4 * i) = some (Val.maskToWidth 32 (BitVec.ofNat 128 fs.initVal))

/-- Every cell `i < fs.card` of field `fs` in `m.state` is readable and lies in `[0, hi]`. -/
def fieldInBox (m : Mem) (fs : FieldSlot) (hi : Nat) : Prop :=
  ∀ i < fs.card, ∃ v, declReadI32 m .state (fs.off + 4 * i) = some v ∧ v.toNat ≤ hi

/-- Exact Discrete Maximum Principle for integer arithmetic-shift diffusion (`k ≥ 1`):
    for any `a, b, c ∈ [0, hi]`, subtracting `q1 = (a - b) >>> k` and/or adding `q2 = (c - a) >>> k`
    keeps ALL intermediate and final values strictly inside `[0, hi]`. -/
private theorem diffShift_in_box (a b c hi k : Nat) (ha : a ≤ hi) (hb : b ≤ hi) (hc : c ≤ hi)
    (hk1 : 1 ≤ k) :
    let q1 : Int := ((a : Int) - (b : Int)) >>> k
    let q2 : Int := ((c : Int) - (a : Int)) >>> k
    0 ≤ (a : Int) - q1 ∧ (a : Int) - q1 ≤ hi ∧
    0 ≤ (a : Int) + q2 ∧ (a : Int) + q2 ≤ hi ∧
    0 ≤ (a : Int) - q1 + q2 ∧ (a : Int) - q1 + q2 ≤ hi := by
  have h2nat : 2 ≤ 2 ^ k := by
    have : 2 ^ 1 ≤ 2 ^ k := Nat.pow_le_pow_right (by omega) hk1
    omega
  have h2 : (2 : Int) ≤ ((2 ^ k : Nat) : Int) := by exact_mod_cast h2nat
  have hD : (0 : Int) < ((2 ^ k : Nat) : Int) := by omega
  have hd : ∀ (x : Int), x >>> k = x / ((2 ^ k : Nat) : Int) := fun x => Int.shiftRight_eq_div_pow x k
  simp only [hd]
  have hlo1 := Int.ediv_le_ediv hD (by omega : (a : Int) - b ≤ a)
  have hhi1 := Int.ediv_le_ediv hD (by omega : (a : Int) - hi ≤ (a : Int) - b)
  have hlo2 := Int.ediv_le_ediv hD (by omega : -(a : Int) ≤ (c : Int) - a)
  have hhi2 := Int.ediv_le_ediv hD (by omega : (c : Int) - a ≤ (hi : Int) - a)
  have hpair : ∀ (m : Int), 0 ≤ m → m / ((2 ^ k : Nat) : Int) - (-m) / ((2 ^ k : Nat) : Int) ≤ m := by
    intro m hm
    have h1 : m / ((2 ^ k : Nat) : Int) * ((2 ^ k : Nat) : Int) ≤ m := Int.ediv_mul_le m (by omega)
    have h2l : -m < ((-m) / ((2 ^ k : Nat) : Int) + 1) * ((2 ^ k : Nat) : Int) := by
      have := Int.emod_lt_of_pos (-m) hD
      have := Int.mul_ediv_add_emod (-m) ((2 ^ k : Nat) : Int)
      have hmul : ((-m) / ((2 ^ k : Nat) : Int) + 1) * ((2 ^ k : Nat) : Int) =
          ((2 ^ k : Nat) : Int) * ((-m) / ((2 ^ k : Nat) : Int)) + ((2 ^ k : Nat) : Int) := by grind
      omega
    have hmul : (m / ((2 ^ k : Nat) : Int) - (-m) / ((2 ^ k : Nat) : Int) - 1) * ((2 ^ k : Nat) : Int) < 2 * m := by
      have heq : (m / ((2 ^ k : Nat) : Int) - (-m) / ((2 ^ k : Nat) : Int) - 1) * ((2 ^ k : Nat) : Int) =
          m / ((2 ^ k : Nat) : Int) * ((2 ^ k : Nat) : Int) - ((-m) / ((2 ^ k : Nat) : Int) + 1) * ((2 ^ k : Nat) : Int) := by grind
      omega
    by_cases hok : m / ((2 ^ k : Nat) : Int) - (-m) / ((2 ^ k : Nat) : Int) ≤ m
    · exact hok
    · have h1m : m * ((2 ^ k : Nat) : Int) ≤
          (m / ((2 ^ k : Nat) : Int) - (-m) / ((2 ^ k : Nat) : Int) - 1) * ((2 ^ k : Nat) : Int) :=
        Int.mul_le_mul_of_nonneg_right (by omega) (by omega)
      have h2m : m * 2 ≤ m * ((2 ^ k : Nat) : Int) := Int.mul_le_mul_of_nonneg_left h2 hm
      omega
  have hnn : ∀ (m : Int), 0 ≤ m → 0 ≤ m / ((2 ^ k : Nat) : Int) := fun m hm => Int.ediv_nonneg hm (by omega)
  have hnp : ∀ (m : Int), 0 ≤ m → (-m) / ((2 ^ k : Nat) : Int) ≤ 0 := by
    intro m hm
    have := Int.ediv_le_ediv hD (by omega : -m ≤ 0)
    simpa using this
  have hp1 := hpair a (by omega)
  have hp2 := hpair ((hi : Int) - a) (by omega)
  have hneg : -((hi : Int) - a) = (a : Int) - hi := by omega
  rw [hneg] at hp2
  have ha1 := hnn a (by omega)
  have ha2 := hnp a (by omega)
  have hb1 := hnn ((hi : Int) - a) (by omega)
  have hb2 := hnp ((hi : Int) - a) (by omega)
  rw [hneg] at hb2
  omega

/-- Convert any signed integer `z ∈ [-2^31, 2^31 - 1]` to its canonical 32-bit `BitVec 128` encoding. -/
def i32Bv (z : Int) : BitVec 128 :=
  BitVec.ofNat 128 (clampPack 32 true z).toNat

private theorem clampPack_32_true_exact (z : Int) (hlo : -2147483648 ≤ z) (hhi : z ≤ 2147483647) :
    Val.toIntOf .i32 (i32Bv z) = z ∧ (i32Bv z).toNat = (z % 4294967296).toNat := by
  have hcp : (clampPack 32 true z).toNat = (z % 4294967296).toNat := by
    unfold clampPack
    simp only [↓reduceIte]
    have hcl : max (-(2 : Int) ^ (32 - 1)) (min ((2 : Int) ^ (32 - 1) - 1) z) = z := by omega
    rw [hcl]
    exact BitVec.toNat_ofInt z
  have hmodLt : (z % 4294967296).toNat < 4294967296 := by omega
  have htoNat : (i32Bv z).toNat = (z % 4294967296).toNat := by
    unfold i32Bv
    rw [hcp, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
  refine ⟨?_, htoNat⟩
  have h1 : Val.toIntOf .i32 (i32Bv z) = Val.toSigned 32 (i32Bv z) := rfl
  rw [h1]
  unfold Val.toSigned Val.maskToWidth
  simp only [show (32 : Nat) ≠ 0 by decide, ↓reduceIte, BitVec.toNat_ofNat, htoNat]
  rw [Nat.mod_eq_of_lt (by omega : (z % 4294967296).toNat < 2 ^ 32),
      Nat.mod_eq_of_lt (by omega : (z % 4294967296).toNat < 2 ^ 128)]
  split <;> omega

private theorem i32Bv_of_nonneg (n : Nat) (hlt : n < 2147483648) :
    i32Bv (n : Int) = BitVec.ofNat 128 n := by
  apply BitVec.eq_of_toNat_eq
  have h := (clampPack_32_true_exact (n : Int) (by omega) (by omega)).2
  rw [h, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
  omega

private theorem declWrapAdd32_i32Bv (a b : Int)
    (ha : -2147483648 ≤ a ∧ a ≤ 2147483647) (hb : -2147483648 ≤ b ∧ b ≤ 2147483647)
    (hsum : -2147483648 ≤ a + b ∧ a + b ≤ 2147483647) :
    declWrapAdd32 (i32Bv a) (i32Bv b) = i32Bv (a + b) := by
  apply BitVec.eq_of_toNat_eq
  have ha' := (clampPack_32_true_exact a ha.1 ha.2).2
  have hb' := (clampPack_32_true_exact b hb.1 hb.2).2
  have hs' := (clampPack_32_true_exact (a + b) hsum.1 hsum.2).2
  have hadd := declWrapAdd32_toNat (i32Bv a) (i32Bv b) (by omega) (by omega)
  rw [hadd, hs', ha', hb']
  omega

private theorem declWrapSub32_i32Bv (a b : Int)
    (ha : -2147483648 ≤ a ∧ a ≤ 2147483647) (hb : -2147483648 ≤ b ∧ b ≤ 2147483647)
    (hdiff : -2147483648 ≤ a - b ∧ a - b ≤ 2147483647) :
    declWrapSub32 (i32Bv a) (i32Bv b) = i32Bv (a - b) := by
  apply BitVec.eq_of_toNat_eq
  have ha' := (clampPack_32_true_exact a ha.1 ha.2).2
  have hb' := (clampPack_32_true_exact b hb.1 hb.2).2
  have hd' := (clampPack_32_true_exact (a - b) hdiff.1 hdiff.2).2
  have hsub := declWrapSub32_toNat (i32Bv a) (i32Bv b) (by omega) (by omega)
  rw [hsub, hd', ha', hb']
  omega

private theorem evalDeclBinOp_sub_shr_in_box (a b hi k : Nat)
    (ha : a ≤ hi) (hb : b ≤ hi) (hhi : hi < 1073741824) (hk1 : 1 ≤ k) (hk2 : k ≤ 30) :
    evalDeclBinOp .shr
      (evalDeclBinOp .sub (BitVec.ofNat 128 a) (BitVec.ofNat 128 b))
      (Val.maskToWidth 32 (BitVec.ofNat 128 k)) =
    i32Bv (((a : Int) - (b : Int)) >>> k) := by
  have hva : Val.toIntOf .i32 (BitVec.ofNat 128 a) = (a : Int) := by
    rw [← i32Bv_of_nonneg a (by omega)]
    exact (clampPack_32_true_exact a (by omega) (by omega)).1
  have hvb : Val.toIntOf .i32 (BitVec.ofNat 128 b) = (b : Int) := by
    rw [← i32Bv_of_nonneg b (by omega)]
    exact (clampPack_32_true_exact b (by omega) (by omega)).1
  have hsub : evalDeclBinOp .sub (BitVec.ofNat 128 a) (BitVec.ofNat 128 b) = i32Bv ((a : Int) - (b : Int)) := by
    unfold evalDeclBinOp declBinOpToCore evalBinop satSub i32Bv
    simp only [Ty.scalarWidth, Ty.isSigned, Ty.isScalar, hva, hvb]
    rfl
  rw [hsub]
  have hsubInt : Val.toIntOf .i32 (i32Bv ((a : Int) - (b : Int))) = (a : Int) - (b : Int) :=
    (clampPack_32_true_exact _ (by omega) (by omega)).1
  have hkNat : (Val.maskToWidth 32 (BitVec.ofNat 128 k)).toNat % 32 = k := by
    simp only [Val.maskToWidth, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : k < 2 ^ 128), Nat.mod_eq_of_lt (by omega : k < 2 ^ 32),
        Nat.mod_eq_of_lt (by omega : k < 2 ^ 128), Nat.mod_eq_of_lt (by omega : k < 32)]
  unfold evalDeclBinOp declBinOpToCore evalBinop
  simp only [Ty.scalarWidth, Ty.isSigned, ↓reduceIte, hsubInt, Nat.max_eq_left (by omega : 1 ≤ 32), hkNat]
  rfl

private theorem declReadI32_scratch_write_disj (m m2 : Mem) (offW offR : Nat) (v : BitVec 128)
    (hw : declWriteI32 m .scratch offW v = some m2) (hdisj : offW + 4 ≤ offR ∨ offR + 4 ≤ offW) :
    declReadI32 m2 .scratch offR = declReadI32 m .scratch offR := by
  unfold declWriteI32 at hw; dsimp only [getSeg] at hw
  split at hw
  · rename_i hle
    injection hw with hm; subst hm
    unfold declReadI32
    dsimp only [setSeg, getSeg] at hle ⊢
    rw [byteList_ofBytesList]
    have hlen : (byteList (encodeScalar .i32 v)).length = 4 := encodeScalar_i32_len v
    have hlen2 : ((byteList m.scratch).take offW ++ byteList (encodeScalar .i32 v) ++ (byteList m.scratch).drop (offW + 4)).length =
        (byteList m.scratch).length := by
      simp only [List.length_append, List.length_take, List.length_drop, hlen]; omega
    have hslice := list_drop_take_write_disj (byteList m.scratch) (byteList (encodeScalar .i32 v))
      offW offR hlen hle hdisj
    rw [hslice]
    by_cases hr : offR + 4 ≤ (byteList m.scratch).length
    · have hr2 : offR + 4 ≤ ((byteList m.scratch).take offW ++ byteList (encodeScalar .i32 v) ++ (byteList m.scratch).drop (offW + 4)).length := by omega
      simp only [hr, hr2, ↓reduceIte]
    · have hr2 : ¬(offR + 4 ≤ ((byteList m.scratch).take offW ++ byteList (encodeScalar .i32 v) ++ (byteList m.scratch).drop (offW + 4)).length) := by omega
      simp only [hr, hr2, ↓reduceIte]
  · simp at hw

private theorem declReadI32_scratch_write_same (m m2 : Mem) (off : Nat) (v : BitVec 128)
    (hw : declWriteI32 m .scratch off v = some m2) :
    declReadI32 m2 .scratch off = some (Val.maskToWidth 32 v) := by
  let mSwap : Mem := { m with state := m.scratch }
  have hle : off + 4 ≤ (byteList m.scratch).length := by
    unfold declWriteI32 at hw; dsimp only [getSeg] at hw
    split at hw
    · assumption
    · simp at hw
  have hwSwap : declWriteI32 mSwap .state off v = some { mSwap with state := ofBytesList ((byteList m.scratch).take off ++ byteList (encodeScalar .i32 v) ++ (byteList m.scratch).drop (off + 4)) } := by
    unfold declWriteI32; dsimp only [mSwap, getSeg, setSeg]; simp [hle]
  have hsame := declReadI32_writeI32_same mSwap _ off v hwSwap
  unfold declWriteI32 at hw; dsimp only [getSeg] at hw
  simp only [hle, ↓reduceIte, Option.some.injEq] at hw
  subst hw
  simpa [declReadI32, getSeg, setSeg, mSwap] using hsame

private theorem mul_four_toNat (n : Nat) (hlim : 4 * n < 2147483648) :
    ((evalBinop .i32 .mul (Val.maskToWidth 32 (BitVec.ofNat 128 n))
      (Val.maskToWidth 32 (BitVec.ofNat 128 4))).1).toNat = 4 * n := by
  have h1 : Val.toIntOf .i32 (Val.maskToWidth 32 (BitVec.ofNat 128 n)) = (n : Int) := by
    have : Val.maskToWidth 32 (BitVec.ofNat 128 n) = i32Bv n := by
      rw [i32Bv_of_nonneg n (by omega)]
      apply BitVec.eq_of_toNat_eq
      simp only [Val.maskToWidth, BitVec.toNat_ofNat]
      rw [Nat.mod_eq_of_lt (by omega : n < 2 ^ 128), Nat.mod_eq_of_lt (by omega : n < 2 ^ 32),
          Nat.mod_eq_of_lt (by omega : n < 2 ^ 128)]
    rw [this]; exact (clampPack_32_true_exact n (by omega) (by omega)).1
  have h4 : Val.toIntOf .i32 (Val.maskToWidth 32 (BitVec.ofNat 128 4)) = 4 := by decide
  unfold evalBinop fixMul
  simp only [Ty.scalarWidth, Ty.isSigned, Ty.isScalar, Ty.fracBits, h1, h4,
    show (32 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  have hcp4 : (clampPack 32 true ((n : Int) * 4)).toNat = 4 * n := by
    have := (clampPack_32_true_exact ((4 * n : Nat) : Int) (by omega) (by omega)).2
    unfold i32Bv at this
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)] at this
    have hcomm : (n : Int) * 4 = ((4 * n : Nat) : Int) := by omega
    rw [hcomm]; omega
  rw [show (2 : Int) ^ (0 : Nat) = 1 by decide, Int.ediv_one, BitVec.toNat_ofNat, hcp4,
      Nat.mod_eq_of_lt (by omega)]

private theorem evalDeclCopyStateToScratch_reads_eq (rem cur : Nat) (m mSnap : Mem)
    (hlim : 4 * (cur + rem) < 2147483648)
    (hcp : evalDeclCopyStateToScratch rem cur m = some mSnap) :
    mSnap.state = m.state ∧
    ∀ w, cur ≤ w → w < cur + rem →
      declReadI32 mSnap .scratch (4 * w) = declReadI32 m .state (4 * w) := by
  induction rem generalizing cur m with
  | zero =>
      simp only [evalDeclCopyStateToScratch, Option.some.injEq] at hcp
      subst hcp
      exact ⟨rfl, fun _ h1 h2 => by omega⟩
  | succ rem' ih =>
      unfold evalDeclCopyStateToScratch at hcp
      dsimp only at hcp
      rw [mul_four_toNat cur (by omega)] at hcp
      cases hr : declReadI32 m .state (4 * cur) with
      | none => simp [hr] at hcp
      | some v =>
          rw [hr] at hcp; dsimp only at hcp
          cases hw : declWriteI32 m .scratch (4 * cur) v with
          | none => simp [hw] at hcp
          | some m2 =>
              rw [hw] at hcp; dsimp only at hcp
              have hm2st : m2.state = m.state :=
                declWriteI32_other_seg_state m m2 .scratch (4 * cur) v (by decide) hw
              have hrec := ih (cur + 1) m2 (by omega) hcp
              refine ⟨by rw [hrec.1, hm2st], ?_⟩
              intro w hw1 hw2
              by_cases heq : w = cur
              · subst w
                have hnoChg : ∀ (r c : Nat) (ma mb : Mem),
                    4 * (c + r) < 2147483648 → cur < c →
                    evalDeclCopyStateToScratch r c ma = some mb →
                    declReadI32 mb .scratch (4 * cur) = declReadI32 ma .scratch (4 * cur) := by
                  intro r
                  induction r with
                  | zero => intro c ma mb _ _ h; simp [evalDeclCopyStateToScratch] at h; subst h; rfl
                  | succ r' ih2 =>
                      intro c ma mb hl hc h
                      unfold evalDeclCopyStateToScratch at h; dsimp only at h
                      rw [mul_four_toNat c (by omega)] at h
                      cases hr' : declReadI32 ma .state (4 * c) with
                      | none => simp [hr'] at h
                      | some vv =>
                          rw [hr'] at h; dsimp only at h
                          cases hw' : declWriteI32 ma .scratch (4 * c) vv with
                          | none => simp [hw'] at h
                          | some ma2 =>
                              rw [hw'] at h; dsimp only at h
                              rw [ih2 (c + 1) ma2 mb (by omega) (by omega) h]
                              exact declReadI32_scratch_write_disj ma ma2 (4 * c) (4 * cur) vv hw' (Or.inr (by omega))
                rw [hnoChg rem' (cur + 1) m2 mSnap (by omega) (by omega) hcp]
                rw [declReadI32_scratch_write_same m m2 (4 * cur) v hw, hr]
                have hvlt := declReadI32_lt_u32 m .state (4 * cur) v hr
                have hmask : Val.maskToWidth 32 v = v := by
                  apply BitVec.eq_of_toNat_eq
                  simp only [Val.maskToWidth, BitVec.toNat_ofNat]
                  rw [Nat.mod_eq_of_lt hvlt, Nat.mod_eq_of_lt (by omega : v.toNat < 2 ^ 128)]
                rw [hmask]
              · have h2 := hrec.2 w (by omega) (by omega)
                rw [h2]
                simp only [declReadI32, getSeg, hm2st]
                rfl

private theorem declWriteI32_state_preserves_scratch (m m2 : Mem) (off : Nat) (v : BitVec 128)
    (hw : declWriteI32 m .state off v = some m2) : m2.scratch = m.scratch := by
  unfold declWriteI32 at hw; dsimp only at hw
  split at hw
  · injection hw with hm; subst hm; rfl
  · simp at hw

private theorem declWriteI32_other_preserves_scratch (m m2 : Mem) (seg : Segment) (off : Nat) (v : BitVec 128)
    (hne : seg ≠ .scratch) (hw : declWriteI32 m seg off v = some m2) : m2.scratch = m.scratch := by
  unfold declWriteI32 at hw; dsimp only at hw
  split at hw
  · injection hw with hm; subst hm; cases seg <;> simp [setSeg] at hne ⊢
  · simp at hw

private theorem evalDeclCountLoop_preserves {P : Mem → Mem → Prop}
    (hRefl : ∀ m, P m m) (hTrans : ∀ a b c, P a b → P b c → P a c)
    (bodyFn : Nat → Env → Mem → Option (Env × Mem)) (v : String)
    (hbody : ∀ idx e m e1 m1, bodyFn idx e m = some (e1, m1) → P m m1) :
    ∀ rem idx e m e' m', evalDeclCountLoop bodyFn v rem idx e m = some (e', m') → P m m' := by
  intro rem; induction rem with
  | zero => intro idx e m e' m' h; simp [evalDeclCountLoop] at h; rw [← h.2]; exact hRefl m
  | succ r ih =>
      intro idx e m e' m' h; unfold evalDeclCountLoop at h; dsimp only at h
      split at h
      · simp at h
      · rename_i e1 m1 hb
        exact hTrans m m1 m' (hbody idx _ m e1 m1 hb) (ih (idx + 1) _ m1 e' m' h)

private theorem lookupChan_mem {sm : DeclSlotMap} {nm : String} {cs : ChanSlot}
    (h : sm.lookupChan nm = some cs) : cs ∈ sm.channels :=
  List.mem_of_find?_eq_some h

mutual
private theorem evalDeclDynStmt_preserves_scratch (p : DeclProg) (sm : DeclSlotMap) (exprFuel : Nat) :
    ∀ (st : DynStmt) (env : Env) (m : Mem) (env' : Env) (m' : Mem),
      evalDeclDynStmt p sm exprFuel env m st = some (env', m') → m'.scratch = m.scratch
  | .letS _ _, env, m, env', m', h => by
      unfold evalDeclDynStmt at h
      rcases Option.map_eq_some_iff.mp h with ⟨_, _, hp⟩
      injection hp with _ hm; exact congrArg Mem.scratch hm.symm
  | .shear (.varT _) _ _, env, m, env', m', h => by
      unfold evalDeclDynStmt at h; try dsimp at h
      split at h
      · injection h with hp; injection hp with _ hm; exact congrArg Mem.scratch hm.symm
      · simp at h
  | .shear (.fieldT _ _) _ _, env, m, env', m', h => by
      unfold evalDeclDynStmt at h; try dsimp at h
      split at h
      · (try dsimp at h); split at h
        · simp at h
        · rcases Option.map_eq_some_iff.mp h with ⟨m2, hw, hp⟩
          injection hp with _ hm; rw [← hm]
          exact declWriteI32_state_preserves_scratch m m2 _ _ hw
      · simp at h
  | .shear (.entityT _ _ _) _ _, env, m, env', m', h => by
      unfold evalDeclDynStmt at h; try dsimp at h
      split at h
      · (try dsimp at h); split at h
        · simp at h
        · rcases Option.map_eq_some_iff.mp h with ⟨m2, hw, hp⟩
          injection hp with _ hm; rw [← hm]
          exact declWriteI32_state_preserves_scratch m m2 _ _ hw
      · simp at h
  | .flux _ _ _ _, env, m, env', m', h => by
      unfold evalDeclDynStmt at h; try dsimp at h
      split at h
      · (try dsimp at h); split at h
        · simp at h
        · (try dsimp at h); split at h
          · simp at h
          · rename_i m1 hw1; (try dsimp at h); split at h
            · simp at h
            · (try dsimp at h); rcases Option.map_eq_some_iff.mp h with ⟨m2, hw2, hp⟩
              injection hp with _ hm; rw [← hm,
                declWriteI32_state_preserves_scratch m1 m2 _ _ hw2,
                declWriteI32_state_preserves_scratch m m1 _ _ hw1]
      · simp at h
  | .forEach v dom body, env, m, env', m', h => by
      unfold evalDeclDynStmt at h; try dsimp at h
      split at h
      · simp at h
      · exact evalDeclCountLoop_preserves (P := fun a b => b.scratch = a.scratch)
          (fun _ => rfl) (fun _ _ _ h1 h2 => h2.trans h1) _ _
          (fun _ e ma e1 m1 hb => evalDeclDynStmts_preserves_scratch p sm exprFuel body e ma e1 m1 hb)
          _ 0 _ m env' m' h
  | .forEdge u v dom body, env, m, env', m', h => by
      unfold evalDeclDynStmt at h; try dsimp at h
      split at h
      · simp at h
      · split at h
        · simp at h
        · exact evalDeclCountLoop_preserves (P := fun a b => b.scratch = a.scratch)
            (fun _ => rfl) (fun _ _ _ h1 h2 => h2.trans h1) _ _
            (fun _ e ma e1 m1 hb => evalDeclDynStmts_preserves_scratch p sm exprFuel body _ ma e1 m1 hb)
            _ 0 _ m env' m' h
  | .spawn _ _, env, m, env', m', h => by
      unfold evalDeclDynStmt at h; try dsimp at h
      split at h
      · split at h
        · simp at h
        · (try dsimp at h); split at h
          · simp at h
          · rename_i m1 hw1; split at h
            · simp at h
            · rename_i m2 hw2; try dsimp at h
              rcases Option.map_eq_some_iff.mp h with ⟨m3, hw3, hp⟩
              injection hp with _ hm; rw [← hm,
                declWriteI32_state_preserves_scratch m2 m3 _ _ hw3,
                declWriteI32_state_preserves_scratch m1 m2 _ _ hw2,
                declWriteI32_state_preserves_scratch m m1 _ _ hw1]
      · simp at h
  | .retire _ _, env, m, env', m', h => by
      unfold evalDeclDynStmt at h; try dsimp at h
      split at h
      · (try dsimp at h); split at h
        · simp at h
        · rename_i m1 hw1; split at h
          · simp at h
          · (try dsimp at h); rcases Option.map_eq_some_iff.mp h with ⟨m2, hw2, hp⟩
            injection hp with _ hm; rw [← hm,
              declWriteI32_state_preserves_scratch m1 m2 _ _ hw2,
              declWriteI32_state_preserves_scratch m m1 _ _ hw1]
      · simp at h
  | .pushChan _ _, env, m, env', m', h => by
      unfold evalDeclDynStmt at h; try dsimp at h
      split at h
      · split at h
        · split at h
          · split at h
            · simp at h
            · rename_i m1 hw1
              rcases Option.map_eq_some_iff.mp h with ⟨m2, hw2, hp⟩
              injection hp with _ hm; rw [← hm,
                declWriteI32_other_preserves_scratch m1 m2 .output _ _ (by decide) hw2,
                declWriteI32_other_preserves_scratch m m1 .output _ _ (by decide) hw1]
          · simp at h
        · injection h with hp; injection hp with _ hm; exact congrArg Mem.scratch hm.symm
      · simp at h
  | .popChan _ _, env, m, env', m', h => by
      unfold evalDeclDynStmt at h; try dsimp at h
      split at h
      · split at h
        · simp at h
        · rcases Option.map_eq_some_iff.mp h with ⟨_, _, hp⟩
          injection hp with _ hm; exact congrArg Mem.scratch hm.symm
      · simp at h

private theorem evalDeclDynStmts_preserves_scratch (p : DeclProg) (sm : DeclSlotMap) (exprFuel : Nat) :
    ∀ (stmts : List DynStmt) (env : Env) (m : Mem) (env' : Env) (m' : Mem),
      evalDeclDynStmts p sm exprFuel env m stmts = some (env', m') → m'.scratch = m.scratch
  | [], env, m, env', m', h => by simp [evalDeclDynStmts] at h; rw [← h.2]
  | st :: rest, env, m, env', m', h => by
      unfold evalDeclDynStmts at h
      split at h
      · simp at h
      · rename_i e1 m1 hs
        rw [evalDeclDynStmts_preserves_scratch p sm exprFuel rest e1 m1 env' m' h,
            evalDeclDynStmt_preserves_scratch p sm exprFuel st env m e1 m1 hs]
end

private theorem dynStmtsNoWriteField_preserves_cells (p : DeclProg) (sm : DeclSlotMap) (fs : FieldSlot)
    (_hfs : sm.lookupField fs.name = some fs) (hiso : fieldSlotIsolated sm fs = true) (exprFuel : Nat) :
    ∀ (fuel : Nat) (stmts : List DynStmt) (env : Env) (m : Mem) (env' : Env) (m' : Mem),
      dynStmtsNoWriteField fs.name fuel stmts = true →
      evalDeclDynStmts p sm exprFuel env m stmts = some (env', m') →
      ∀ i < fs.card, declReadI32 m' .state (fs.off + 4 * i) = declReadI32 m .state (fs.off + 4 * i) := by
  have hiso' := hiso
  simp only [fieldSlotIsolated, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hiso'
  intro fuel
  induction fuel with
  | zero => intro stmts _ _ _ _ h _; cases stmts <;> simp [dynStmtsNoWriteField] at h
  | succ f ih =>
      intro stmts env m env' m' hnw hev
      cases stmts with
      | nil => simp [evalDeclDynStmts] at hev; rw [← hev.2]; intro _ _; rfl
      | cons st rest =>
          unfold dynStmtsNoWriteField at hnw; simp only [Bool.and_eq_true] at hnw
          unfold evalDeclDynStmts at hev
          cases hs : evalDeclDynStmt p sm exprFuel env m st with
          | none => simp [hs] at hev
          | some res =>
              rcases res with ⟨e1, m1⟩; rw [hs] at hev; dsimp only at hev
              have hrest := ih rest e1 m1 env' m' hnw.2 hev
              have hcell1 : ∀ i < fs.card, declReadI32 m1 .state (fs.off + 4 * i) = declReadI32 m .state (fs.off + 4 * i) := by
                cases st with
                | letS _ _ =>
                    unfold evalDeclDynStmt at hs
                    rcases Option.map_eq_some_iff.mp hs with ⟨_, _, hp⟩; injection hp with _ hm; rw [← hm]; intro _ _; rfl
                | shear tgt _ _ =>
                    cases tgt with
                    | varT _ =>
                        unfold evalDeclDynStmt at hs; try dsimp at hs
                        split at hs
                        · injection hs with hp; injection hp with _ hm; rw [← hm]; intro _ _; rfl
                        · simp at hs
                    | fieldT fn idxVar =>
                        have hne : fn ≠ fs.name := by simpa [bne_iff_ne] using hnw.1
                        unfold evalDeclDynStmt at hs; try dsimp at hs
                        split at hs
                        · rename_i fs2 vi _ hlu _ _
                          have hmem2 := lookupField_mem hlu
                          have hdisj2 := hiso'.1.1.1.2 fs2 hmem2.1
                          have hne2 : (fs2.name == fs.name) = false := by rw [hmem2.2]; exact beq_false_of_ne hne
                          rw [hne2] at hdisj2; simp only [Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hdisj2
                          (try dsimp at hs); split at hs
                          · simp at hs
                          · rcases Option.map_eq_some_iff.mp hs with ⟨m2, hw, hp⟩
                            injection hp with _ hm; rw [← hm]
                            rcases declElemByteOff_eq fs2.off fs2.card hdisj2.1.1 hdisj2.1.2 vi with ⟨k, hk, hkeq⟩
                            intro i hi
                            apply declReadI32_writeI32_disj m m2 _ (fs.off + 4 * i) _ hw
                            rw [hkeq]; rcases hdisj2.2 with hL | hR
                            · exact Or.inl (by omega)
                            · exact Or.inr (by omega)
                        · simp at hs
                    | entityT en idxVar fld =>
                        unfold evalDeclDynStmt at hs; try dsimp at hs
                        split at hs
                        · rename_i efs vi _ hlu _ _
                          have hdisjE := hiso'.1.1.2 efs (lookupEntityField_mem hlu)
                          (try dsimp at hs); split at hs
                          · simp at hs
                          · rcases Option.map_eq_some_iff.mp hs with ⟨m2, hw, hp⟩
                            injection hp with _ hm; rw [← hm]
                            rcases declElemByteOff_eq efs.off efs.card hdisjE.1.1 hdisjE.1.2 vi with ⟨k, hk, hkeq⟩
                            intro i hi
                            apply declReadI32_writeI32_disj m m2 _ (fs.off + 4 * i) _ hw
                            rw [hkeq]; rcases hdisjE.2 with hL | hR
                            · exact Or.inl (by omega)
                            · exact Or.inr (by omega)
                        · simp at hs
                | flux fn u v q =>
                    have hne : fn ≠ fs.name := by simpa [bne_iff_ne] using hnw.1
                    unfold evalDeclDynStmt at hs; try dsimp at hs
                    split at hs
                    · rename_i fs2 vu vv _ hlu _ _ _
                      have hmem2 := lookupField_mem hlu
                      have hdisj2 := hiso'.1.1.1.2 fs2 hmem2.1
                      have hne2 : (fs2.name == fs.name) = false := by rw [hmem2.2]; exact beq_false_of_ne hne
                      rw [hne2] at hdisj2; simp only [Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hdisj2
                      (try dsimp at hs); split at hs
                      · simp at hs
                      · (try dsimp at hs); split at hs
                        · simp at hs
                        · rename_i ma hw1; (try dsimp at hs); split at hs
                          · simp at hs
                          · (try dsimp at hs); rcases Option.map_eq_some_iff.mp hs with ⟨mb, hw2, hp⟩
                            injection hp with _ hm; rw [← hm]
                            rcases declElemByteOff_eq fs2.off fs2.card hdisj2.1.1 hdisj2.1.2 vu with ⟨ku, hku, hkeu⟩
                            rcases declElemByteOff_eq fs2.off fs2.card hdisj2.1.1 hdisj2.1.2 vv with ⟨kv, hkv, hkev⟩
                            intro i hi
                            have hd1 : (declElemByteOff fs2.off fs2.card vu).toNat + 4 ≤ fs.off + 4 * i ∨
                                fs.off + 4 * i + 4 ≤ (declElemByteOff fs2.off fs2.card vu).toNat := by
                              rw [hkeu]; rcases hdisj2.2 with hL | hR
                              · exact Or.inl (by omega)
                              · exact Or.inr (by omega)
                            have hd2 : (declElemByteOff fs2.off fs2.card vv).toNat + 4 ≤ fs.off + 4 * i ∨
                                fs.off + 4 * i + 4 ≤ (declElemByteOff fs2.off fs2.card vv).toNat := by
                              rw [hkev]; rcases hdisj2.2 with hL | hR
                              · exact Or.inl (by omega)
                              · exact Or.inr (by omega)
                            rw [declReadI32_writeI32_disj ma mb _ _ _ hw2 hd2,
                                declReadI32_writeI32_disj m ma _ _ _ hw1 hd1]
                    · simp at hs
                | forEach v dom body =>
                    unfold evalDeclDynStmt at hs; try dsimp at hs
                    split at hs
                    · simp at hs
                    · exact evalDeclCountLoop_preserves
                        (P := fun a b => ∀ i < fs.card, declReadI32 b .state (fs.off + 4 * i) = declReadI32 a .state (fs.off + 4 * i))
                        (fun _ _ _ => rfl) (fun _ _ _ h1 h2 i hi => (h2 i hi).trans (h1 i hi)) _ _
                        (fun _ e ma ea m2 hb => ih body e ma ea m2 hnw.1 hb) _ 0 _ m e1 m1 hs
                | forEdge u v dom body =>
                    unfold evalDeclDynStmt at hs; try dsimp at hs
                    split at hs
                    · simp at hs
                    · split at hs
                      · simp at hs
                      · exact evalDeclCountLoop_preserves
                          (P := fun a b => ∀ i < fs.card, declReadI32 b .state (fs.off + 4 * i) = declReadI32 a .state (fs.off + 4 * i))
                          (fun _ _ _ => rfl) (fun _ _ _ h1 h2 i hi => (h2 i hi).trans (h1 i hi)) _ _
                          (fun _ e ma ea m2 hb => ih body _ ma ea m2 hnw.1 hb) _ 0 _ m e1 m1 hs
                | spawn poolNm _ =>
                    unfold evalDeclDynStmt at hs; try dsimp at hs
                    split at hs
                    · rename_i ps _ hlu _
                      have hdisjP := hiso'.1.2 ps (lookupPool_mem hlu)
                      split at hs
                      · simp at hs
                      · rename_i cnt _; (try dsimp at hs); split at hs
                        · simp at hs
                        · rename_i ma hw1; split at hs
                          · simp at hs
                          · rename_i mb hw2; try dsimp at hs
                            rcases Option.map_eq_some_iff.mp hs with ⟨mc, hw3, hp⟩
                            injection hp with _ hm; rw [← hm]
                            rcases declElemByteOff_eq ps.activeOff ps.maxCap hdisjP.1.1.1.1.1 hdisjP.1.1.1.1.2 cnt with ⟨ka, hka, hkea⟩
                            rcases declElemByteOff_eq ps.dataOff ps.maxCap hdisjP.1.1.1.1.1 hdisjP.1.1.1.2 cnt with ⟨kd, hkd, hked⟩
                            intro i hi
                            have hd3 : ps.countOff + 4 ≤ fs.off + 4 * i ∨ fs.off + 4 * i + 4 ≤ ps.countOff := by
                              rcases hdisjP.1.1.2 with hL | hR
                              · exact Or.inl (by omega)
                              · exact Or.inr (by omega)
                            have hd2 : (declElemByteOff ps.dataOff ps.maxCap cnt).toNat + 4 ≤ fs.off + 4 * i ∨
                                fs.off + 4 * i + 4 ≤ (declElemByteOff ps.dataOff ps.maxCap cnt).toNat := by
                              rw [hked]; rcases hdisjP.2 with hL | hR
                              · exact Or.inl (by omega)
                              · exact Or.inr (by omega)
                            have hd1 : (declElemByteOff ps.activeOff ps.maxCap cnt).toNat + 4 ≤ fs.off + 4 * i ∨
                                fs.off + 4 * i + 4 ≤ (declElemByteOff ps.activeOff ps.maxCap cnt).toNat := by
                              rw [hkea]; rcases hdisjP.1.2 with hL | hR
                              · exact Or.inl (by omega)
                              · exact Or.inr (by omega)
                            rw [declReadI32_writeI32_disj mb mc _ _ _ hw3 hd3,
                                declReadI32_writeI32_disj ma mb _ _ _ hw2 hd2,
                                declReadI32_writeI32_disj m ma _ _ _ hw1 hd1]
                    · simp at hs
                | retire poolNm _ =>
                    unfold evalDeclDynStmt at hs; try dsimp at hs
                    split at hs
                    · rename_i ps vi hlu _
                      have hdisjP := hiso'.1.2 ps (lookupPool_mem hlu)
                      (try dsimp at hs); split at hs
                      · simp at hs
                      · rename_i ma hw1; split at hs
                        · simp at hs
                        · (try dsimp at hs); rcases Option.map_eq_some_iff.mp hs with ⟨mb, hw2, hp⟩
                          injection hp with _ hm; rw [← hm]
                          rcases declElemByteOff_eq ps.activeOff ps.maxCap hdisjP.1.1.1.1.1 hdisjP.1.1.1.1.2 vi with ⟨ka, hka, hkea⟩
                          intro i hi
                          have hd2 : ps.countOff + 4 ≤ fs.off + 4 * i ∨ fs.off + 4 * i + 4 ≤ ps.countOff := by
                            rcases hdisjP.1.1.2 with hL | hR
                            · exact Or.inl (by omega)
                            · exact Or.inr (by omega)
                          have hd1 : (declElemByteOff ps.activeOff ps.maxCap vi).toNat + 4 ≤ fs.off + 4 * i ∨
                              fs.off + 4 * i + 4 ≤ (declElemByteOff ps.activeOff ps.maxCap vi).toNat := by
                            rw [hkea]; rcases hdisjP.1.2 with hL | hR
                            · exact Or.inl (by omega)
                            · exact Or.inr (by omega)
                          rw [declReadI32_writeI32_disj ma mb _ _ _ hw2 hd2,
                              declReadI32_writeI32_disj m ma _ _ _ hw1 hd1]
                    · simp at hs
                | pushChan _ _ =>
                    unfold evalDeclDynStmt at hs; try dsimp at hs
                    split at hs
                    · split at hs
                      · split at hs
                        · split at hs
                          · simp at hs
                          · rename_i ma hw1
                            rcases Option.map_eq_some_iff.mp hs with ⟨mb, hw2, hp⟩
                            injection hp with _ hm; rw [← hm]
                            have hstEq : mb.state = m.state := by
                              rw [declWriteI32_other_seg_state ma mb .output _ _ (by decide) hw2,
                                  declWriteI32_other_seg_state m ma .output _ _ (by decide) hw1]
                            intro i _; simp only [declReadI32, getSeg, hstEq]; rfl
                        · simp at hs
                      · injection hs with hp; injection hp with _ hm; rw [← hm]; intro _ _; rfl
                    · simp at hs
                | popChan _ _ =>
                    unfold evalDeclDynStmt at hs; try dsimp at hs
                    split at hs
                    · split at hs
                      · simp at hs
                      · rcases Option.map_eq_some_iff.mp hs with ⟨_, _, hp⟩
                        injection hp with _ hm; rw [← hm]; intro _ _; rfl
                    · simp at hs
              intro i hi
              rw [hrest i hi, hcell1 i hi]

private theorem nat_is_pow2_of_and_sub_one : ∀ (n : Nat), 0 < n → (n &&& (n - 1)) = 0 → ∃ k, n = 2 ^ k := by
  intro n
  induction n using Nat.strongRecOn with
  | ind n ih =>
      intro hpos hand
      by_cases h1 : n = 1
      · exact ⟨0, h1⟩
      · have hodd_or_even : n % 2 = 0 ∨ n % 2 = 1 := by omega
        rcases hodd_or_even with hev | hodd
        · have hmpos : 0 < n / 2 := by omega
          have hsub : n - 1 = 2 * (n / 2 - 1) + 1 := by omega
          have hn2 : n = 2 * (n / 2) := by omega
          have hand2 : (n / 2 &&& (n / 2 - 1)) = 0 := by
            have hbit : ((2 * (n / 2)) &&& (2 * (n / 2 - 1) + 1)) / 2 = (n / 2 &&& (n / 2 - 1)) := by
              rw [← Nat.shiftRight_eq_div_pow _ 1, Nat.shiftRight_and_distrib,
                  Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow]
              have hA : 2 * (n / 2) / 2 ^ 1 = n / 2 := by omega
              have hB : (2 * (n / 2 - 1) + 1) / 2 ^ 1 = n / 2 - 1 := by omega
              rw [hA, hB]
            rw [← hn2, ← hsub, hand] at hbit
            simpa using hbit.symm
          rcases ih (n / 2) (by omega) hmpos hand2 with ⟨k, hk⟩
          exact ⟨k + 1, by rw [Nat.pow_succ, ← hk]; omega⟩
        · exfalso
          have hsub : n - 1 = 2 * (n / 2) := by omega
          have hn2 : n = 2 * (n / 2) + 1 := by omega
          have hbit : ((2 * (n / 2) + 1) &&& (2 * (n / 2))) / 2 = (n / 2 &&& n / 2) := by
            rw [← Nat.shiftRight_eq_div_pow _ 1, Nat.shiftRight_and_distrib,
                Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow]
            have hA : (2 * (n / 2) + 1) / 2 ^ 1 = n / 2 := by omega
            have hB : (2 * (n / 2)) / 2 ^ 1 = n / 2 := by omega
            rw [hA, hB]
          rw [← hn2, ← hsub, hand, Nat.and_self] at hbit
          omega

theorem declClampIdx_nonneg_eq_mod (card x : Nat)
    (hpos : 0 < card) (hcardLt : card < 2147483648) (hxLt : x < 2147483648) :
    (declClampIdx card (Val.maskToWidth 32 (BitVec.ofNat 128 x))).toNat = x % card := by
  have hxMask : (Val.maskToWidth 32 (BitVec.ofNat 128 x)).toNat = x := by
    simp only [Val.maskToWidth, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : x < 2 ^ 128), Nat.mod_eq_of_lt (by omega : x < 2 ^ 32),
        Nat.mod_eq_of_lt (by omega : x < 2 ^ 128)]
  unfold declClampIdx
  split
  · rename_i hp2
    simp only [isPow2U31, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hp2
    rcases nat_is_pow2_of_and_sub_one card hp2.1.1 hp2.2 with ⟨k, hk⟩
    unfold evalBinop Val.maskToWidth
    simp only [Ty.scalarWidth, BitVec.toNat_ofNat, BitVec.toNat_and]
    rw [Nat.mod_eq_of_lt (by omega : x < 2 ^ 128), Nat.mod_eq_of_lt (by omega : x < 2 ^ 32),
        Nat.mod_eq_of_lt (by omega : x < 2 ^ 128),
        Nat.mod_eq_of_lt (by omega : card - 1 < 2 ^ 128), Nat.mod_eq_of_lt (by omega : card - 1 < 2 ^ 32),
        Nat.mod_eq_of_lt (by omega : card - 1 < 2 ^ 128), hk, Nat.and_two_pow_sub_one_eq_mod]
    have hmodLt : x % 2 ^ k < 2 ^ 32 := by rw [← hk]; exact Nat.lt_trans (Nat.mod_lt _ hpos) (by omega)
    rw [Nat.mod_eq_of_lt hmodLt, Nat.mod_eq_of_lt (by omega : x % 2 ^ k < 2 ^ 128)]
  · have hband : ((evalBinop .i32 .band (Val.maskToWidth 32 (BitVec.ofNat 128 x))
        (Val.maskToWidth 32 (BitVec.ofNat 128 0x7FFFFFFF))).1).toNat = x := by
      unfold evalBinop Val.maskToWidth
      simp only [Ty.scalarWidth, BitVec.toNat_ofNat, BitVec.toNat_and]
      rw [Nat.mod_eq_of_lt (by omega : x < 2 ^ 128), Nat.mod_eq_of_lt (by omega : x < 2 ^ 32),
          Nat.mod_eq_of_lt (by omega : x < 2 ^ 128),
          show 2147483647 % 2 ^ 128 % 2 ^ 32 % 2 ^ 128 = 2 ^ 31 - 1 by decide,
          Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt (by omega : x < 2 ^ 31),
          Nat.mod_eq_of_lt (by omega : x < 2 ^ 32), Nat.mod_eq_of_lt (by omega : x < 2 ^ 128)]
    have hnonnegInt : Val.toIntOf .i32 ((evalBinop .i32 .band (Val.maskToWidth 32 (BitVec.ofNat 128 x))
        (Val.maskToWidth 32 (BitVec.ofNat 128 0x7FFFFFFF))).1) = (x : Int) := by
      rw [val_toIntOf_i32_of_toNat_lt _ (by rw [hband]; omega), hband]
    have hcardInt : Val.toIntOf .i32 (Val.maskToWidth 32 (BitVec.ofNat 128 card)) = (card : Int) := by
      have hc : (Val.maskToWidth 32 (BitVec.ofNat 128 card)).toNat = card := by
        simp only [Val.maskToWidth, BitVec.toNat_ofNat]
        rw [Nat.mod_eq_of_lt (by omega : card < 2 ^ 128), Nat.mod_eq_of_lt (by omega : card < 2 ^ 32),
            Nat.mod_eq_of_lt (by omega : card < 2 ^ 128)]
      rw [val_toIntOf_i32_of_toNat_lt _ (by rw [hc]; omega), hc]
    dsimp only
    generalize hnn : (evalBinop .i32 .band (Val.maskToWidth 32 (BitVec.ofNat 128 x))
        (Val.maskToWidth 32 (BitVec.ofNat 128 0x7FFFFFFF))).1 = nonneg at hnonnegInt ⊢
    unfold evalBinop safeRem
    simp only [Ty.scalarWidth, Ty.isSigned, Ty.isScalar, hnonnegInt, hcardInt,
      show (card : Int) ≠ 0 by omega, show (32 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    have hremEq : (x : Int) % (card : Int) = ((x % card : Nat) : Int) := by omega
    rw [hremEq]
    have hlt := Nat.mod_lt x hpos
    have hcp := (clampPack_32_true_exact ((x % card : Nat) : Int) (by omega) (by omega)).2
    unfold i32Bv at hcp
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)] at hcp
    rw [BitVec.toNat_ofNat, hcp, Nat.mod_eq_of_lt (by omega)]
    omega

theorem declElemByteOff_of_lt (baseOff card idx : Nat)
    (hpos : 0 < card) (hbound : baseOff + 4 * card < 2147483648) (hidx : idx < card) :
    (declElemByteOff baseOff card (Val.maskToWidth 32 (BitVec.ofNat 128 idx))).toNat = baseOff + 4 * idx := by
  have hcl : (declClampIdx card (Val.maskToWidth 32 (BitVec.ofNat 128 idx))).toNat = idx := by
    rw [declClampIdx_nonneg_eq_mod card idx hpos (by omega) (by omega), Nat.mod_eq_of_lt hidx]
  unfold declElemByteOff
  have hclInt : Val.toIntOf .i32 (declClampIdx card (Val.maskToWidth 32 (BitVec.ofNat 128 idx))) = (idx : Int) := by
    rw [val_toIntOf_i32_of_toNat_lt _ (by rw [hcl]; omega), hcl]
  have h4Int : Val.toIntOf .i32 (Val.maskToWidth 32 (BitVec.ofNat 128 4)) = 4 := by decide
  have hsc : ((evalBinop .i32 .mul (declClampIdx card (Val.maskToWidth 32 (BitVec.ofNat 128 idx)))
      (Val.maskToWidth 32 (BitVec.ofNat 128 4))).1).toNat = 4 * idx := by
    unfold evalBinop fixMul
    simp only [Ty.scalarWidth, Ty.isSigned, Ty.isScalar, Ty.fracBits, hclInt, h4Int,
      show (32 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    have hcp := (clampPack_32_true_exact ((4 * idx : Nat) : Int) (by omega) (by omega)).2
    unfold i32Bv at hcp
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)] at hcp
    have hcomm : (idx : Int) * 4 = ((4 * idx : Nat) : Int) := by omega
    rw [show (2 : Int) ^ (0 : Nat) = 1 by decide, Int.ediv_one, hcomm, BitVec.toNat_ofNat, hcp,
        Nat.mod_eq_of_lt (by omega)]
    omega
  have hscInt : Val.toIntOf .i32 ((evalBinop .i32 .mul (declClampIdx card (Val.maskToWidth 32 (BitVec.ofNat 128 idx)))
      (Val.maskToWidth 32 (BitVec.ofNat 128 4))).1) = ((4 * idx : Nat) : Int) := by
    rw [val_toIntOf_i32_of_toNat_lt _ (by rw [hsc]; omega), hsc]
  have hbInt : Val.toIntOf .i32 (Val.maskToWidth 32 (BitVec.ofNat 128 baseOff)) = (baseOff : Int) := by
    have hb : (Val.maskToWidth 32 (BitVec.ofNat 128 baseOff)).toNat = baseOff := by
      simp only [Val.maskToWidth, BitVec.toNat_ofNat]
      rw [Nat.mod_eq_of_lt (by omega : baseOff < 2 ^ 128), Nat.mod_eq_of_lt (by omega : baseOff < 2 ^ 32),
          Nat.mod_eq_of_lt (by omega : baseOff < 2 ^ 128)]
    rw [val_toIntOf_i32_of_toNat_lt _ (by rw [hb]; omega), hb]
  dsimp only
  generalize hscV : (evalBinop .i32 .mul (declClampIdx card (Val.maskToWidth 32 (BitVec.ofNat 128 idx)))
      (Val.maskToWidth 32 (BitVec.ofNat 128 4))).1 = scaled at hscInt ⊢
  unfold evalBinop satAdd
  simp only [Ty.scalarWidth, Ty.isSigned, Ty.isScalar, hbInt, hscInt,
    show (32 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  have hcp := (clampPack_32_true_exact ((baseOff + 4 * idx : Nat) : Int) (by omega) (by omega)).2
  unfold i32Bv at hcp
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)] at hcp
  have hsum : (baseOff : Int) + ((4 * idx : Nat) : Int) = ((baseOff + 4 * idx : Nat) : Int) := by omega
  rw [hsum, BitVec.toNat_ofNat, hcp, Nat.mod_eq_of_lt (by omega)]
  omega

theorem evalBinop_add_nonneg_exact (a b : Nat) (hsum : a + b < 2147483648) :
    (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 a))
      (Val.maskToWidth 32 (BitVec.ofNat 128 b))).1 = Val.maskToWidth 32 (BitVec.ofNat 128 (a + b)) := by
  have ha : (Val.maskToWidth 32 (BitVec.ofNat 128 a)).toNat = a := by
    simp only [Val.maskToWidth, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : a < 2 ^ 128), Nat.mod_eq_of_lt (by omega : a < 2 ^ 32),
        Nat.mod_eq_of_lt (by omega : a < 2 ^ 128)]
  have hb : (Val.maskToWidth 32 (BitVec.ofNat 128 b)).toNat = b := by
    simp only [Val.maskToWidth, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : b < 2 ^ 128), Nat.mod_eq_of_lt (by omega : b < 2 ^ 32),
        Nat.mod_eq_of_lt (by omega : b < 2 ^ 128)]
  have haI : Val.toIntOf .i32 (Val.maskToWidth 32 (BitVec.ofNat 128 a)) = (a : Int) := by
    rw [val_toIntOf_i32_of_toNat_lt _ (by rw [ha]; omega), ha]
  have hbI : Val.toIntOf .i32 (Val.maskToWidth 32 (BitVec.ofNat 128 b)) = (b : Int) := by
    rw [val_toIntOf_i32_of_toNat_lt _ (by rw [hb]; omega), hb]
  apply BitVec.eq_of_toNat_eq
  unfold evalBinop satAdd
  simp only [Ty.scalarWidth, Ty.isSigned, Ty.isScalar, haI, hbI,
    show (32 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  have hcp := (clampPack_32_true_exact ((a + b : Nat) : Int) (by omega) (by omega)).2
  unfold i32Bv at hcp
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)] at hcp
  have hAB : (a : Int) + (b : Int) = ((a + b : Nat) : Int) := by omega
  rw [hAB, BitVec.toNat_ofNat, hcp, Nat.mod_eq_of_lt (by omega)]
  simp only [Val.maskToWidth, BitVec.toNat_ofNat]
  rw [Nat.mod_eq_of_lt (by omega : a + b < 2 ^ 128), Nat.mod_eq_of_lt (by omega : a + b < 2 ^ 32),
      Nat.mod_eq_of_lt (by omega : a + b < 2 ^ 128)]
  omega

private theorem declWriteI32_preserves_box_on_update (m m2 : Mem) (fs : FieldSlot) (hi k : Nat) (v : BitVec 128)
    (hk : k < fs.card) (hv : v.toNat ≤ hi) (hhi : hi < 1073741824)
    (hbox : fieldInBox m fs hi) (hw : declWriteI32 m .state (fs.off + 4 * k) v = some m2) :
    fieldInBox m2 fs hi := by
  intro i hi'
  by_cases heq : i = k
  · subst heq
    refine ⟨Val.maskToWidth 32 v, declReadI32_writeI32_same m m2 (fs.off + 4 * i) v hw, ?_⟩
    simp only [Val.maskToWidth, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : v.toNat < 2 ^ 32), Nat.mod_eq_of_lt (by omega : v.toNat < 2 ^ 128)]
    exact hv
  · rw [declReadI32_writeI32_disj m m2 (fs.off + 4 * k) (fs.off + 4 * i) v hw (by omega)]
    exact hbox i hi'

private theorem directDiffusiveFlux_preserves_box (p : DeclProg) (sm : DeclSlotMap) (fs : FieldSlot) (hi : Nat)
    (hfs : sm.lookupField fs.name = some fs) (hiso : fieldSlotIsolated sm fs = true) (hhi : hi < 1073741824)
    (exprFuel : Nat) (hf3 : 3 ≤ exprFuel) :
    ∀ (fuel : Nat) (stmts : List DynStmt) (env : Env) (m : Mem) (env' : Env) (m' : Mem),
      dynStmtsDirectFluxBoxOk sm fs.name fuel stmts = true →
      fieldInBox m fs hi →
      evalDeclDynStmts p sm exprFuel env m stmts = some (env', m') →
      fieldInBox m' fs hi := by
  have hiso' := hiso
  simp only [fieldSlotIsolated, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hiso'
  have hpos : 0 < fs.card := hiso'.1.1.1.1.1.1.1
  have hbound : fs.off + 4 * fs.card < 2147483648 := hiso'.1.1.1.1.2
  intro fuel
  induction fuel with
  | zero => intro stmts _ _ _ _ h _ _; cases stmts <;> simp [dynStmtsDirectFluxBoxOk] at h
  | succ f ih =>
      intro stmts env m env' m' hok hbox hev
      cases stmts with
      | nil => simp [evalDeclDynStmts] at hev; rw [← hev.2]; exact hbox
      | cons st rest =>
          unfold dynStmtsDirectFluxBoxOk at hok; simp only [Bool.and_eq_true] at hok
          unfold evalDeclDynStmts at hev
          cases hs : evalDeclDynStmt p sm exprFuel env m st with
          | none => simp [hs] at hev
          | some res =>
              rcases res with ⟨e1, m1⟩; rw [hs] at hev; dsimp only at hev
              apply ih rest e1 m1 env' m' hok.2 _ hev
              cases st with
              | forEach v dom body =>
                  unfold evalDeclDynStmt at hs; dsimp only at hs
                  split at hs
                  · simp at hs
                  · have hloop : ∀ rem idx e ma e' mb, fieldInBox ma fs hi →
                        evalDeclCountLoop (fun _ e0 m0 => evalDeclDynStmts p sm exprFuel e0 m0 body) v rem idx e ma = some (e', mb) →
                        fieldInBox mb fs hi := by
                      intro rem; induction rem with
                      | zero => intro idx e ma e' mb hb hl; simp [evalDeclCountLoop] at hl; rw [← hl.2]; exact hb
                      | succ r ih2 =>
                          intro idx e ma e' mb hb hl; unfold evalDeclCountLoop at hl; dsimp only at hl
                          split at hl
                          · simp at hl
                          · rename_i ea m2 hbd
                            exact ih2 (idx + 1) _ m2 e' mb (ih body _ ma ea m2 hok.1 hb hbd) hl
                    exact hloop _ 0 _ m e1 m1 hbox hs
              | forEdge u v dom body =>
                  unfold evalDeclDynStmt at hs; dsimp only at hs
                  split at hs
                  · simp at hs
                  · rename_i base rad _; split at hs
                    · simp at hs
                    · rename_i card _; have hloop : ∀ rem idx e ma e' mb, fieldInBox ma fs hi →
                          evalDeclCountLoop (fun ui e0 m0 =>
                            let rawV := (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 ui))
                              (Val.maskToWidth 32 (BitVec.ofNat 128 rad))).1
                            let vi := declClampIdx card rawV
                            evalDeclDynStmts p sm exprFuel (envSet e0 v (.scalar vi)) m0 body) u rem idx e ma = some (e', mb) →
                          fieldInBox mb fs hi := by
                        intro rem; induction rem with
                        | zero => intro idx e ma e' mb hb hl; simp [evalDeclCountLoop] at hl; rw [← hl.2]; exact hb
                        | succ r ih2 =>
                            intro idx e ma e' mb hb hl; unfold evalDeclCountLoop at hl; dsimp only at hl
                            split at hl
                            · simp at hl
                            · rename_i ea m2 hbd
                              exact ih2 (idx + 1) _ m2 e' mb (ih body _ ma ea m2 hok.1 hb hbd) hl
                      exact hloop _ 0 _ m e1 m1 hbox hs
              | flux fn u v amt =>
                  by_cases hfn : fn = fs.name
                  · subst hfn
                    have hamt : isDirectDiffusiveFlux sm fs.name u v amt = true := by simpa using hok.1
                    unfold evalDeclDynStmt at hs
                    rw [hfs] at hs; dsimp only at hs
                    cases hluU : (envLookup env u).bind scalarOf with
                    | none => simp [hluU] at hs
                    | some vu =>
                        cases hluV : (envLookup env v).bind scalarOf with
                        | none => simp [hluU, hluV] at hs
                        | some vv =>
                            cases hevA : evalDeclExprFull p sm exprFuel false env m amt with
                            | none => simp [hluU, hluV, hevA] at hs
                            | some qv =>
                                simp only [hluU, hluV, hevA] at hs
                                rcases declElemByteOff_eq fs.off fs.card hpos hbound vu with ⟨ku, hku, hkeu⟩
                                rcases declElemByteOff_eq fs.off fs.card hpos hbound vv with ⟨kv, hkv, hkev⟩
                                rw [hkeu] at hs
                                rcases hbox ku hku with ⟨oldU, hru, holdULt⟩
                                rw [hru] at hs; dsimp only at hs
                                cases hw1 : declWriteI32 m .state (fs.off + 4 * ku) (declWrapSub32 oldU qv) with
                                | none => rw [hw1] at hs; simp at hs
                                | some ma =>
                                    rw [hw1] at hs; dsimp only at hs; rw [hkev] at hs
                                    cases hrv : declReadI32 ma .state (fs.off + 4 * kv) with
                                    | none => rw [hrv] at hs; simp at hs
                                    | some oldV =>
                                        rw [hrv] at hs; dsimp only at hs
                                        rcases Option.map_eq_some_iff.mp hs with ⟨mb, hw2, hp⟩
                                        injection hp with _ hm; rw [← hm]
                                        -- Case 1: ku = kv (self-edge -> no-op!)
                                        by_cases hsame : ku = kv
                                        · subst hsame
                                          have hrvEq := declReadI32_writeI32_same m ma (fs.off + 4 * ku) (declWrapSub32 oldU qv) hw1
                                          rw [hrvEq] at hrv; injection hrv with holdVEq; subst holdVEq
                                          have hqvLt : qv.toNat < 4294967296 := by
                                            cases amt with
                                            | lit n =>
                                                cases n with
                                                | zero => obtain ⟨ef', rfl⟩ : ∃ ef', exprFuel = ef' + 1 := ⟨exprFuel - 1, by omega⟩; unfold evalDeclExprFull at hevA; have hp : declExprIsPureCore sm (.lit 0) = true := rfl; rw [hp] at hevA; simp only [↓reduceIte, evalDeclExpr, Option.some.injEq] at hevA; rw [← hevA]; decide
                                                | succ _ => simp [isDirectDiffusiveFlux] at hamt
                                            | binop bop a1 b1 =>
                                                cases bop <;> try simp [isDirectDiffusiveFlux] at hamt
                                                obtain ⟨ef', rfl⟩ : ∃ ef', exprFuel = ef' + 1 := ⟨exprFuel - 1, by omega⟩
                                                cases a1 <;> try simp [isDirectDiffusiveFlux] at hamt
                                                rename_i bop2 x1 x2; cases bop2 <;> try simp [isDirectDiffusiveFlux] at hamt
                                                cases x1 <;> try simp [isDirectDiffusiveFlux] at hamt
                                                rename_i f1 iv1; cases iv1 <;> try simp [isDirectDiffusiveFlux] at hamt
                                                rename_i u1
                                                cases x2 <;> try simp [isDirectDiffusiveFlux] at hamt
                                                rename_i f2 iv2; cases iv2 <;> try simp [isDirectDiffusiveFlux] at hamt
                                                rename_i v1
                                                cases b1 <;> try simp [isDirectDiffusiveFlux] at hamt
                                                rename_i k
                                                unfold evalDeclExprFull at hevA
                                                rcases hamt with ⟨⟨⟨⟨⟨⟨hf1, hf2⟩, _⟩, _⟩, _⟩, _⟩, _⟩; subst f1; subst f2; have hp : declExprIsPureCore sm (.binop .shr (.binop .sub (.indexGet fs.name (.var u1)) (.indexGet fs.name (.var v1))) (.lit k)) = true := by simp [declExprIsPureCore, hfs]
                                                rw [hp] at hevA; simp only [↓reduceIte, evalDeclExpr] at hevA
                                                split at hevA <;> try simp at hevA
                                                rename_i va vb _ _
                                                rw [← hevA]
                                                exact evalBinop_i32_lt_u32 .shr va vb
                                            | _ => simp [isDirectDiffusiveFlux] at hamt
                                          have holdULt32 : oldU.toNat < 4294967296 := by omega
                                          have hsubLt : (declWrapSub32 oldU qv).toNat < 4294967296 := by
                                            rw [declWrapSub32_toNat oldU qv holdULt32 hqvLt]; exact Nat.mod_lt _ (by decide)
                                          have hcancel : (declWrapAdd32 (Val.maskToWidth 32 (declWrapSub32 oldU qv)) qv).toNat = oldU.toNat := by
                                            have hm32 : (Val.maskToWidth 32 (declWrapSub32 oldU qv)).toNat = (declWrapSub32 oldU qv).toNat := by
                                              simp only [Val.maskToWidth, BitVec.toNat_ofNat]
                                              rw [Nat.mod_eq_of_lt hsubLt, Nat.mod_eq_of_lt (by omega : (declWrapSub32 oldU qv).toNat < 2 ^ 128)]
                                            rw [declWrapAdd32_toNat _ qv (by rw [hm32]; exact hsubLt) hqvLt, hm32,
                                                declWrapSub32_toNat oldU qv holdULt32 hqvLt]
                                            omega
                                          have hbox1 : ∀ i < fs.card, i ≠ ku → ∃ w, declReadI32 ma .state (fs.off + 4 * i) = some w ∧ w.toNat ≤ hi := by
                                            intro i hi' hne
                                            rw [declReadI32_writeI32_disj m ma (fs.off + 4 * ku) (fs.off + 4 * i) _ hw1 (by omega)]
                                            exact hbox i hi'
                                          intro i hi'
                                          by_cases hik : i = ku
                                          · subst hik
                                            refine ⟨Val.maskToWidth 32 (declWrapAdd32 (Val.maskToWidth 32 (declWrapSub32 oldU qv)) qv),
                                              declReadI32_writeI32_same ma mb (fs.off + 4 * i) _ hw2, ?_⟩
                                            have hval : (Val.maskToWidth 32 (declWrapAdd32 (Val.maskToWidth 32 (declWrapSub32 oldU qv)) qv)).toNat = oldU.toNat := by
                                              simp only [Val.maskToWidth, BitVec.toNat_ofNat]
                                              have : (declWrapAdd32 (BitVec.ofNat 128 ((declWrapSub32 oldU qv).toNat % 2 ^ 32)) qv).toNat = oldU.toNat := by
                                                simpa [Val.maskToWidth] using hcancel
                                              rw [this, Nat.mod_eq_of_lt (by omega : oldU.toNat < 2 ^ 32), Nat.mod_eq_of_lt (by omega : oldU.toNat < 2 ^ 128)]
                                            rw [hval]
                                            exact holdULt
                                          · rw [declReadI32_writeI32_disj ma mb (fs.off + 4 * ku) (fs.off + 4 * i) _ hw2 (by omega)]
                                            exact hbox1 i hi' hik
                                        · -- Case 2: ku ≠ kv
                                          have hrvOrig : declReadI32 m .state (fs.off + 4 * kv) = some oldV := by
                                            rw [← declReadI32_writeI32_disj m ma (fs.off + 4 * ku) (fs.off + 4 * kv) _ hw1 (by omega)]
                                            exact hrv
                                          rcases hbox kv hkv with ⟨oldV', hrv', holdVLt⟩
                                          rw [hrvOrig] at hrv'; injection hrv' with heqV; subst heqV
                                          have holdUBv : oldU = i32Bv (oldU.toNat : Int) := by
                                            rw [i32Bv_of_nonneg oldU.toNat (by omega)]
                                            apply BitVec.eq_of_toNat_eq; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
                                          have holdVBv : oldV = i32Bv (oldV.toNat : Int) := by
                                            rw [i32Bv_of_nonneg oldV.toNat (by omega)]
                                            apply BitVec.eq_of_toNat_eq; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
                                          -- Analyze isDirectDiffusiveFlux
                                          cases amt with
                                          | lit n =>
                                              cases n with
                                              | zero =>
                                                  have hqv0 : qv = i32Bv 0 := by
                                                    obtain ⟨ef', rfl⟩ : ∃ ef', exprFuel = ef' + 1 := ⟨exprFuel - 1, by omega⟩
                                                    simp [evalDeclExprFull, evalDeclExpr, i32Bv, clampPack] at hevA
                                                    rw [← hevA.2]; decide
                                                  rw [hqv0, holdUBv, declWrapSub32_i32Bv _ _ (by omega) (by omega) (by omega)] at hw1
                                                  rw [hqv0, holdVBv, declWrapAdd32_i32Bv _ _ (by omega) (by omega) (by omega)] at hw2
                                                  have hb1 := declWriteI32_preserves_box_on_update m ma fs hi ku _ hku (by
                                                    have := (clampPack_32_true_exact ((oldU.toNat : Int) - 0) (by omega) (by omega)).2; omega) hhi hbox hw1
                                                  exact declWriteI32_preserves_box_on_update ma mb fs hi kv _ hkv (by
                                                    have := (clampPack_32_true_exact ((oldV.toNat : Int) + 0) (by omega) (by omega)).2; omega) hhi hb1 hw2
                                              | succ _ => simp [isDirectDiffusiveFlux] at hamt
                                          | binop bop a1 b1 =>
                                              cases bop <;> try (simp [isDirectDiffusiveFlux] at hamt)
                                              cases a1 <;> try (simp [isDirectDiffusiveFlux] at hamt)
                                              rename_i bop2 x1 x2
                                              cases bop2 <;> try (simp [isDirectDiffusiveFlux] at hamt)
                                              cases x1 <;> try (simp [isDirectDiffusiveFlux] at hamt)
                                              rename_i f1 iv1
                                              cases iv1 <;> try (simp [isDirectDiffusiveFlux] at hamt)
                                              rename_i u1
                                              cases x2 <;> try (simp [isDirectDiffusiveFlux] at hamt)
                                              rename_i f2 iv2
                                              cases iv2 <;> try (simp [isDirectDiffusiveFlux] at hamt)
                                              rename_i v1
                                              cases b1 <;> try (simp [isDirectDiffusiveFlux] at hamt)
                                              rename_i k
                                              rcases hamt with ⟨⟨⟨⟨⟨⟨hf1, hf2⟩, hu1⟩, hv1⟩, hk1, hk2⟩, hnu⟩, hnv⟩
                                              subst f1; subst f2; subst u1; subst v1
                                              obtain ⟨ef3, rfl⟩ : ∃ ef3, exprFuel = ef3 + 3 := ⟨exprFuel - 3, by omega⟩
                                              unfold evalDeclExprFull at hevA
                                              have hp : declExprIsPureCore sm (.binop .shr (.binop .sub (.indexGet fs.name (.var u)) (.indexGet fs.name (.var v))) (.lit k)) = true := by
                                                simp [declExprIsPureCore, hfs]
                                              rw [hp] at hevA
                                              simp only [Bool.false_eq_true, ↓reduceIte, evalDeclExpr, hnu, hnv, hluU, hluV, scalarOf, hfs, hkeu, hkev,
                                                hru, hrvOrig, Option.bind_some, Option.some.injEq] at hevA
                                              have hqEq : qv = i32Bv (((oldU.toNat : Int) - (oldV.toNat : Int)) >>> k) := by
                                                rw [← hevA]
                                                have huB : oldU = BitVec.ofNat 128 oldU.toNat := by
                                                  apply BitVec.eq_of_toNat_eq; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
                                                have hvB : oldV = BitVec.ofNat 128 oldV.toNat := by
                                                  apply BitVec.eq_of_toNat_eq; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
                                                have h0 := evalDeclBinOp_sub_shr_in_box oldU.toNat oldV.toNat hi k holdULt holdVLt hhi hk1 hk2
                                                rw [← huB, ← hvB] at h0; exact h0
                                              have hdmpU := diffShift_in_box oldU.toNat oldV.toNat oldU.toNat hi k holdULt holdVLt holdULt hk1
                                              have hdmpV := diffShift_in_box oldV.toNat oldV.toNat oldU.toNat hi k holdVLt holdVLt holdULt hk1
                                              dsimp only at hdmpU hdmpV
                                              rcases hdmpU with ⟨huLo, huHi, _, _, _, _⟩
                                              rcases hdmpV with ⟨_, _, hvLo, hvHi, _, _⟩
                                              have hqBnd : -2147483648 ≤ ((oldU.toNat : Int) - (oldV.toNat : Int)) >>> k ∧
                                                  ((oldU.toNat : Int) - (oldV.toNat : Int)) >>> k ≤ 2147483647 := by omega
                                              have hwsub : declWrapSub32 oldU qv = i32Bv ((oldU.toNat : Int) - ((oldU.toNat : Int) - (oldV.toNat : Int)) >>> k) := by
                                                have h0 := declWrapSub32_i32Bv (oldU.toNat : Int) (((oldU.toNat : Int) - (oldV.toNat : Int)) >>> k) (by omega) hqBnd (by omega)
                                                rw [← holdUBv, ← hqEq] at h0; exact h0
                                              have hwadd : declWrapAdd32 oldV qv = i32Bv ((oldV.toNat : Int) + ((oldU.toNat : Int) - (oldV.toNat : Int)) >>> k) := by
                                                have h0 := declWrapAdd32_i32Bv (oldV.toNat : Int) (((oldU.toNat : Int) - (oldV.toNat : Int)) >>> k) (by omega) hqBnd (by omega)
                                                rw [← holdVBv, ← hqEq] at h0; exact h0
                                              rw [hwsub] at hw1
                                              rw [hwadd] at hw2
                                              have hnewULt : (i32Bv ((oldU.toNat : Int) - ((oldU.toNat : Int) - (oldV.toNat : Int)) >>> k)).toNat ≤ hi := by
                                                have h2 := (clampPack_32_true_exact ((oldU.toNat : Int) - ((oldU.toNat : Int) - (oldV.toNat : Int)) >>> k) (by omega) (by omega)).2; omega
                                              have hnewVLt : (i32Bv ((oldV.toNat : Int) + ((oldU.toNat : Int) - (oldV.toNat : Int)) >>> k)).toNat ≤ hi := by
                                                have h2 := (clampPack_32_true_exact ((oldV.toNat : Int) + ((oldU.toNat : Int) - (oldV.toNat : Int)) >>> k) (by omega) (by omega)).2; omega
                                              have hb1 := declWriteI32_preserves_box_on_update m ma fs hi ku _ hku hnewULt hhi hbox hw1
                                              exact declWriteI32_preserves_box_on_update ma mb fs hi kv _ hkv hnewVLt hhi hb1 hw2
                                          | _ => simp [isDirectDiffusiveFlux] at hamt
                  · -- flux on a DIFFERENT field: preserves all cells of fs!
                    have hnw1 : dynStmtsNoWriteField fs.name 2 [.flux fn u v amt] = true := by
                      simp [dynStmtsNoWriteField, bne_iff_ne, hfn]
                    have hev1 : evalDeclDynStmts p sm exprFuel env m [.flux fn u v amt] = some (e1, m1) := by
                      unfold evalDeclDynStmts; rw [hs]; simp [evalDeclDynStmts]
                    have hpres := dynStmtsNoWriteField_preserves_cells p sm fs hfs hiso exprFuel 2 [.flux fn u v amt] env m e1 m1 hnw1 hev1
                    intro i hi'; rw [hpres i hi']; exact hbox i hi'
              | letS nm val =>
                  have hnw1 : dynStmtsNoWriteField fs.name 2 [.letS nm val] = true := rfl
                  have hev1 : evalDeclDynStmts p sm exprFuel env m [.letS nm val] = some (e1, m1) := by unfold evalDeclDynStmts; rw [hs]; simp [evalDeclDynStmts]
                  have hpres := dynStmtsNoWriteField_preserves_cells p sm fs hfs hiso exprFuel 2 [.letS nm val] env m e1 m1 hnw1 hev1
                  intro i hi'; rw [hpres i hi']; exact hbox i hi'
              | shear tgt op rhs =>
                  have hnw1 : dynStmtsNoWriteField fs.name 2 [.shear tgt op rhs] = true := by
                    cases tgt with
                    | varT _ => rfl
                    | entityT _ _ _ => rfl
                    | fieldT fn iv => simp only [dynStmtsNoWriteField, Bool.and_true]; exact hok.1
                  have hev1 : evalDeclDynStmts p sm exprFuel env m [.shear tgt op rhs] = some (e1, m1) := by unfold evalDeclDynStmts; rw [hs]; simp [evalDeclDynStmts]
                  have hpres := dynStmtsNoWriteField_preserves_cells p sm fs hfs hiso exprFuel 2 [.shear tgt op rhs] env m e1 m1 hnw1 hev1
                  intro i hi'; rw [hpres i hi']; exact hbox i hi'
              | spawn pn ini =>
                  have hnw1 : dynStmtsNoWriteField fs.name 2 [.spawn pn ini] = true := rfl
                  have hev1 : evalDeclDynStmts p sm exprFuel env m [.spawn pn ini] = some (e1, m1) := by unfold evalDeclDynStmts; rw [hs]; simp [evalDeclDynStmts]
                  have hpres := dynStmtsNoWriteField_preserves_cells p sm fs hfs hiso exprFuel 2 [.spawn pn ini] env m e1 m1 hnw1 hev1
                  intro i hi'; rw [hpres i hi']; exact hbox i hi'
              | retire pn iv =>
                  have hnw1 : dynStmtsNoWriteField fs.name 2 [.retire pn iv] = true := rfl
                  have hev1 : evalDeclDynStmts p sm exprFuel env m [.retire pn iv] = some (e1, m1) := by unfold evalDeclDynStmts; rw [hs]; simp [evalDeclDynStmts]
                  have hpres := dynStmtsNoWriteField_preserves_cells p sm fs hfs hiso exprFuel 2 [.retire pn iv] env m e1 m1 hnw1 hev1
                  intro i hi'; rw [hpres i hi']; exact hbox i hi'
              | pushChan cn val =>
                  have hnw1 : dynStmtsNoWriteField fs.name 2 [.pushChan cn val] = true := rfl
                  have hev1 : evalDeclDynStmts p sm exprFuel env m [.pushChan cn val] = some (e1, m1) := by unfold evalDeclDynStmts; rw [hs]; simp [evalDeclDynStmts]
                  have hpres := dynStmtsNoWriteField_preserves_cells p sm fs hfs hiso exprFuel 2 [.pushChan cn val] env m e1 m1 hnw1 hev1
                  intro i hi'; rw [hpres i hi']; exact hbox i hi'
              | popChan bn cn =>
                  have hnw1 : dynStmtsNoWriteField fs.name 2 [.popChan bn cn] = true := rfl
                  have hev1 : evalDeclDynStmts p sm exprFuel env m [.popChan bn cn] = some (e1, m1) := by unfold evalDeclDynStmts; rw [hs]; simp [evalDeclDynStmts]
                  have hpres := dynStmtsNoWriteField_preserves_cells p sm fs hfs hiso exprFuel 2 [.popChan bn cn] env m e1 m1 hnw1 hev1
                  intro i hi'; rw [hpres i hi']; exact hbox i hi'

private theorem prevDiffusiveEdge_preserves_box (p : DeclProg) (sm : DeclSlotMap) (fs : FieldSlot) (hi : Nat)
    (hfs : sm.lookupField fs.name = some fs) (hiso : fieldSlotIsolated sm fs = true) (hhi : hi < 1073741824)
    (hdomCard : sm.domainCard fs.indexSet = some fs.card)
    (u v edgeDom : String) (edgeBody : List DynStmt) (base : String) (rad : Nat)
    (hnb : sm.neighborBaseOf edgeDom = some (base, rad))
    (hbase : base = fs.indexSet) (hrad : fs.card + rad < 2147483648)
    (hebody : isPrevDiffusiveEdgeBody sm fs.name u v edgeBody = true)
    (exprFuel : Nat) (hf4 : 4 ≤ exprFuel)
    (env : Env) (m m' : Mem) (env' : Env)
    (hbox : fieldInBox m fs hi)
    (hsnap : ∀ i < fs.card, declReadI32 m .scratch (fs.off + 4 * i) = declReadI32 m .state (fs.off + 4 * i))
    (hev : evalDeclDynStmt p sm exprFuel env m (.forEdge u v edgeDom edgeBody) = some (env', m')) :
    fieldInBox m' fs hi := by
  have hiso' := hiso
  simp only [fieldSlotIsolated, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hiso'
  have hpos : 0 < fs.card := hiso'.1.1.1.1.1.1.1
  have hbound : fs.off + 4 * fs.card < 2147483648 := hiso'.1.1.1.1.2
  subst hbase
  -- Define s0(c) as the initial value of cell c in m.state (= m.scratch)
  let s0 : Nat → Nat := fun c => match declReadI32 m .state (fs.off + 4 * c) with | some w => w.toNat | none => 0
  have hs0_read : ∀ c < fs.card, declReadI32 m .state (fs.off + 4 * c) = some (BitVec.ofNat 128 (s0 c)) ∧ s0 c ≤ hi := by
    intro c hc
    rcases hbox c hc with ⟨w, hr, hlt⟩
    have hs0eq : s0 c = w.toNat := by simp [s0, hr]
    refine ⟨?_, by omega⟩
    rw [hr, hs0eq]
    congr 1; apply BitVec.eq_of_toNat_eq; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
  -- Extract shift amount k and prove one edge step updates (ui, (ui + rad) % card) by exact q(ui)!
  have extractK : ∃ k : Nat, 1 ≤ k ∧ k ≤ 30 ∧
      ∀ (ui : Nat) (e0 : Env) (ma : Mem) (e1 : Env) (mb : Mem),
        ui < fs.card →
        ma.scratch = m.scratch →
        (∀ c < fs.card, ∃ w, declReadI32 ma .state (fs.off + 4 * c) = some w ∧ w.toNat ≤ hi) →
        envLookup e0 u = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 ui))) →
        let viNat := (ui + rad) % fs.card
        let eIn := envSet e0 v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 viNat)))
        evalDeclDynStmts p sm exprFuel eIn ma edgeBody = some (e1, mb) →
        mb.scratch = m.scratch ∧
        let qInt : Int := ((s0 ui : Int) - (s0 viNat : Int)) >>> k
        ∀ c < fs.card,
          match declReadI32 ma .state (fs.off + 4 * c) with
          | none => False
          | some oldC =>
              let newInt : Int :=
                if ui = viNat then (oldC.toNat : Int)
                else if c = ui then (oldC.toNat : Int) - qInt
                else if c = viNat then (oldC.toNat : Int) + qInt
                else (oldC.toNat : Int);
              (-2147483648 ≤ newInt ∧ newInt ≤ 2147483647) →
              declReadI32 mb .state (fs.off + 4 * c) = some (i32Bv newInt) := by
    -- Helper proving the single flux update once qv = i32Bv (((s0 ui) - (s0 viNat)) >>> k)
    have hfluxStep : ∀ (k ui : Nat) (e0 : Env) (ma : Mem) (e1 : Env) (mb : Mem) (qv : BitVec 128),
        1 ≤ k → k ≤ 30 → ui < fs.card →
        ma.scratch = m.scratch →
        (∀ c < fs.card, ∃ w, declReadI32 ma .state (fs.off + 4 * c) = some w ∧ w.toNat ≤ hi) →
        let viNat := (ui + rad) % fs.card
        let qInt : Int := ((s0 ui : Int) - (s0 viNat : Int)) >>> k
        qv = i32Bv qInt →
        (match declReadI32 ma .state (fs.off + 4 * ui) with
         | none => none
         | some oldU =>
             match declWriteI32 ma .state (fs.off + 4 * ui) (declWrapSub32 oldU qv) with
             | none => none
             | some m1 =>
                 match declReadI32 m1 .state (fs.off + 4 * viNat) with
                 | none => none
                 | some oldV =>
                     (declWriteI32 m1 .state (fs.off + 4 * viNat) (declWrapAdd32 oldV qv)).map (fun m2 => (e0, m2))) = some (e1, mb) →
        mb.scratch = m.scratch ∧
        ∀ c < fs.card,
          match declReadI32 ma .state (fs.off + 4 * c) with
          | none => False
          | some oldC =>
              let newInt : Int :=
                if ui = viNat then (oldC.toNat : Int)
                else if c = ui then (oldC.toNat : Int) - qInt
                else if c = viNat then (oldC.toNat : Int) + qInt
                else (oldC.toNat : Int);
              (-2147483648 ≤ newInt ∧ newInt ≤ 2147483647) →
              declReadI32 mb .state (fs.off + 4 * c) = some (i32Bv newInt) := by
      intro k ui e0 ma e1 mb qv hk1 hk2 hui hscr hboxA viNat qInt hqv hfl
      have hviLt : viNat < fs.card := Nat.mod_lt _ hpos
      have hs0U := (hs0_read ui hui).2
      have hs0V := (hs0_read viNat hviLt).2
      have hqBnd : -2147483648 ≤ qInt ∧ qInt ≤ 2147483647 := by
        have hdmp := diffShift_in_box (s0 ui) (s0 viNat) (s0 ui) hi k hs0U hs0V hs0U hk1
        omega
      rcases hboxA ui hui with ⟨oldU, hru, holdULt⟩
      rw [hru] at hfl; dsimp only at hfl
      cases hw1 : declWriteI32 ma .state (fs.off + 4 * ui) (declWrapSub32 oldU qv) with
      | none => simp [hw1] at hfl
      | some m1 =>
          rw [hw1] at hfl; dsimp only at hfl
          cases hrv : declReadI32 m1 .state (fs.off + 4 * viNat) with
          | none => simp [hrv] at hfl
          | some oldV =>
              rw [hrv] at hfl; dsimp only at hfl
              rcases Option.map_eq_some_iff.mp hfl with ⟨m2, hw2, hp⟩
              injection hp with _ hm; subst hm
              refine ⟨by rw [declWriteI32_state_preserves_scratch m1 m2 _ _ hw2,
                             declWriteI32_state_preserves_scratch ma m1 _ _ hw1, hscr], ?_⟩
              intro c hc
              rcases hboxA c hc with ⟨oldC, hrc, holdCLt⟩
              rw [hrc]; dsimp only
              intro hbnd
              by_cases hsame : ui = viNat
              · simp only [hsame, ↓reduceIte] at hbnd ⊢
                by_cases hcv : c = viNat
                · subst c
                  rw [hsame] at hru hw1
                  rw [declReadI32_writeI32_same ma m1 (fs.off + 4 * viNat) _ hw1] at hrv
                  injection hrv with heqV; subst heqV
                  rw [declReadI32_writeI32_same m1 m2 (fs.off + 4 * viNat) _ hw2]
                  rw [hrc] at hru; injection hru with heqU; subst oldU
                  have hqvLt : qv.toNat < 4294967296 := by
                    rw [hqv]; have := (clampPack_32_true_exact qInt hqBnd.1 hqBnd.2).2; omega
                  have hsubLt : (declWrapSub32 oldC qv).toNat < 4294967296 := by
                    rw [declWrapSub32_toNat oldC qv (by omega) hqvLt]; exact Nat.mod_lt _ (by decide)
                  congr 1; apply BitVec.eq_of_toNat_eq
                  have hm32 : (Val.maskToWidth 32 (declWrapSub32 oldC qv)).toNat = (declWrapSub32 oldC qv).toNat := by
                    simp only [Val.maskToWidth, BitVec.toNat_ofNat]
                    rw [Nat.mod_eq_of_lt hsubLt, Nat.mod_eq_of_lt (by omega : (declWrapSub32 oldC qv).toNat < 2 ^ 128)]
                  have hadd := declWrapAdd32_toNat (Val.maskToWidth 32 (declWrapSub32 oldC qv)) qv (by rw [hm32]; exact hsubLt) hqvLt
                  have hsub := declWrapSub32_toNat oldC qv (by omega) hqvLt
                  have hcancel : ((oldC.toNat + (4294967296 - qv.toNat)) % 4294967296 + qv.toNat) % 4294967296 = oldC.toNat := by
                    by_cases hq : qv.toNat ≤ oldC.toNat
                    · have h1 : (oldC.toNat + (4294967296 - qv.toNat)) % 4294967296 = oldC.toNat - qv.toNat := by
                        rw [show oldC.toNat + (4294967296 - qv.toNat) = (oldC.toNat - qv.toNat) + 4294967296 by omega,
                            Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
                      rw [h1, show oldC.toNat - qv.toNat + qv.toNat = oldC.toNat by omega, Nat.mod_eq_of_lt (by omega)]
                    · have h1 : (oldC.toNat + (4294967296 - qv.toNat)) % 4294967296 = oldC.toNat + (4294967296 - qv.toNat) :=
                        Nat.mod_eq_of_lt (by omega)
                      rw [h1, show oldC.toNat + (4294967296 - qv.toNat) + qv.toNat = oldC.toNat + 4294967296 by omega,
                          Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
                  have hlhs : (Val.maskToWidth 32 (declWrapAdd32 (Val.maskToWidth 32 (declWrapSub32 oldC qv)) qv)).toNat = oldC.toNat := by
                    have h1 : (declWrapAdd32 (Val.maskToWidth 32 (declWrapSub32 oldC qv)) qv).toNat = oldC.toNat := by
                      rw [hadd, hm32, hsub]; exact hcancel
                    simp only [Val.maskToWidth, BitVec.toNat_ofNat]
                    have h2 : (declWrapAdd32 (BitVec.ofNat 128 ((declWrapSub32 oldC qv).toNat % 2 ^ 32)) qv).toNat = oldC.toNat := by
                      simpa [Val.maskToWidth] using h1
                    rw [h2, Nat.mod_eq_of_lt (by omega : oldC.toNat < 2 ^ 32), Nat.mod_eq_of_lt (by omega : oldC.toNat < 2 ^ 128)]
                  rw [hlhs, (clampPack_32_true_exact (oldC.toNat : Int) (by omega) (by omega)).2]; omega
                · rw [declReadI32_writeI32_disj m1 m2 (fs.off + 4 * viNat) (fs.off + 4 * c) _ hw2 (by omega),
                      declReadI32_writeI32_disj ma m1 (fs.off + 4 * ui) (fs.off + 4 * c) _ hw1 (by rw [hsame]; omega), hrc]
                  congr 1; rw [i32Bv_of_nonneg oldC.toNat (by omega)]
                  apply BitVec.eq_of_toNat_eq; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
              · simp only [hsame, ↓reduceIte] at hbnd ⊢
                by_cases hcu : c = ui
                · rw [hcu] at hrc hbnd ⊢
                  simp only [↓reduceIte] at hbnd ⊢
                  have hdisj : fs.off + 4 * viNat + 4 ≤ fs.off + 4 * ui ∨ fs.off + 4 * ui + 4 ≤ fs.off + 4 * viNat := by omega
                  rw [declReadI32_writeI32_disj m1 m2 (fs.off + 4 * viNat) (fs.off + 4 * ui) _ hw2 hdisj,
                      declReadI32_writeI32_same ma m1 (fs.off + 4 * ui) _ hw1]
                  rw [hrc] at hru; injection hru with heqU; subst oldU
                  have holdCBv : oldC = i32Bv (oldC.toNat : Int) := by
                    rw [i32Bv_of_nonneg oldC.toNat (by omega)]
                    apply BitVec.eq_of_toNat_eq; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
                  conv => lhs; rw [hqv, holdCBv, declWrapSub32_i32Bv _ _ (by omega) hqBnd hbnd]
                  congr 1; apply BitVec.eq_of_toNat_eq
                  have hci := (clampPack_32_true_exact ((oldC.toNat : Int) - qInt) hbnd.1 hbnd.2).2
                  simp only [Val.maskToWidth, BitVec.toNat_ofNat, hci]
                  rw [Nat.mod_eq_of_lt (by omega : (((oldC.toNat : Int) - qInt) % 4294967296).toNat < 2 ^ 32),
                      Nat.mod_eq_of_lt (by omega : (((oldC.toNat : Int) - qInt) % 4294967296).toNat < 2 ^ 128)]
                · simp only [hcu, ↓reduceIte] at hbnd ⊢
                  by_cases hcv : c = viNat
                  · rw [hcv] at hrc hbnd ⊢
                    simp only [↓reduceIte] at hbnd ⊢
                    have hdisj : fs.off + 4 * ui + 4 ≤ fs.off + 4 * viNat ∨ fs.off + 4 * viNat + 4 ≤ fs.off + 4 * ui := by omega
                    rw [declReadI32_writeI32_same m1 m2 (fs.off + 4 * viNat) _ hw2]
                    rw [declReadI32_writeI32_disj ma m1 (fs.off + 4 * ui) (fs.off + 4 * viNat) _ hw1 hdisj, hrc] at hrv
                    injection hrv with heqV; subst oldV
                    have holdCBv : oldC = i32Bv (oldC.toNat : Int) := by
                      rw [i32Bv_of_nonneg oldC.toNat (by omega)]
                      apply BitVec.eq_of_toNat_eq; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
                    conv => lhs; rw [hqv, holdCBv, declWrapAdd32_i32Bv _ _ (by omega) hqBnd hbnd]
                    congr 1; apply BitVec.eq_of_toNat_eq
                    have hci := (clampPack_32_true_exact ((oldC.toNat : Int) + qInt) hbnd.1 hbnd.2).2
                    simp only [Val.maskToWidth, BitVec.toNat_ofNat, hci]
                    rw [Nat.mod_eq_of_lt (by omega : (((oldC.toNat : Int) + qInt) % 4294967296).toNat < 2 ^ 32),
                        Nat.mod_eq_of_lt (by omega : (((oldC.toNat : Int) + qInt) % 4294967296).toNat < 2 ^ 128)]
                  · simp only [hcv, ↓reduceIte] at hbnd ⊢
                    rw [declReadI32_writeI32_disj m1 m2 (fs.off + 4 * viNat) (fs.off + 4 * c) _ hw2 (by omega),
                        declReadI32_writeI32_disj ma m1 (fs.off + 4 * ui) (fs.off + 4 * c) _ hw1 (by omega), hrc]
                    congr 1; rw [i32Bv_of_nonneg oldC.toNat (by omega)]
                    apply BitVec.eq_of_toNat_eq; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
    -- Split directly on `isPrevDiffusiveEdgeBody` (2 valid shapes + false catch-all)
    unfold isPrevDiffusiveEdgeBody at hebody
    split at hebody
    · rename_i q f1 u1 f2 v1 k f3 u2 v2 q2
      have h := hebody
      simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne, decide_eq_true_eq,
        Option.isNone_iff_eq_none] at h
      rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hf1, hf2⟩, hf3⟩, hu1⟩, hu2⟩, hv1⟩, hv2⟩, huv⟩, hq2⟩, hqu⟩, hqv⟩, hk1, hk2⟩, hnu⟩, hnv⟩, hnq⟩
      subst f1; subst f2; subst f3; subst u1; subst u2; subst v1; subst v2; subst q2
      refine ⟨k, hk1, hk2, ?_⟩
      intro ui e0 ma e1 mb hui hscr hboxA hluU0 viNat eIn hevB
      have hviLt : viNat < fs.card := Nat.mod_lt _ hpos
      obtain ⟨ef4, rfl⟩ : ∃ ef4, exprFuel = ef4 + 4 := ⟨exprFuel - 4, by omega⟩
      have hluU : envLookup eIn u = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 ui))) := by
        unfold envLookup; simp only [eIn, envSet, List.find?_cons, beq_false_of_ne (Ne.symm huv), ↓reduceIte]; exact hluU0
      have hluV : envLookup eIn v = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 viNat))) := by
        simp [eIn, envLookup, envSet]
      have hscrU : declReadI32 ma .scratch (fs.off + 4 * ui) = some (BitVec.ofNat 128 (s0 ui)) := by
        have : declReadI32 ma .scratch (fs.off + 4 * ui) = declReadI32 m .scratch (fs.off + 4 * ui) := by
          simp only [declReadI32, getSeg, hscr]; rfl
        rw [this, hsnap ui hui]; exact (hs0_read ui hui).1
      have hscrV : declReadI32 ma .scratch (fs.off + 4 * viNat) = some (BitVec.ofNat 128 (s0 viNat)) := by
        have : declReadI32 ma .scratch (fs.off + 4 * viNat) = declReadI32 m .scratch (fs.off + 4 * viNat) := by
          simp only [declReadI32, getSeg, hscr]; rfl
        rw [this, hsnap viNat hviLt]; exact (hs0_read viNat hviLt).1
      have hoffU := declElemByteOff_of_lt fs.off fs.card ui hpos hbound hui
      have hoffV := declElemByteOff_of_lt fs.off fs.card viNat hpos hbound hviLt
      have hqEval : evalDeclExprFull p sm (ef4 + 4) false eIn ma
          (.binop .shr (.binop .sub (.unop .prev (.indexGet fs.name (.var u)))
                                    (.unop .prev (.indexGet fs.name (.var v)))) (.lit k)) =
          some (i32Bv (((s0 ui : Int) - (s0 viNat : Int)) >>> k)) := by
        unfold evalDeclExprFull
        have hpure : declExprIsPureCore sm
            (.binop .shr (.binop .sub (.unop .prev (.indexGet fs.name (.var u)))
                                      (.unop .prev (.indexGet fs.name (.var v)))) (.lit k)) = true := by simp [declExprIsPureCore, hfs]
        rw [hpure]
        simp only [↓reduceIte, evalDeclExpr, hnu, hnv, hluU, hluV,
          scalarOf, hfs, hoffU, hoffV, hscrU, hscrV, Option.bind_some, Option.some.injEq]
        exact evalDeclBinOp_sub_shr_in_box (s0 ui) (s0 viNat) hi k (hs0_read ui hui).2 (hs0_read viNat hviLt).2 hhi hk1 hk2
      unfold evalDeclDynStmts at hevB
      have hlet1 : evalDeclDynStmt p sm (ef4 + 4) eIn ma
          (.letS q (.binop .shr (.binop .sub (.unop .prev (.indexGet fs.name (.var u)))
                                             (.unop .prev (.indexGet fs.name (.var v)))) (.lit k))) =
          some (envSet eIn q (.scalar (i32Bv (((s0 ui : Int) - (s0 viNat : Int)) >>> k))), ma) := by
        unfold evalDeclDynStmt; rw [hqEval]; rfl
      rw [hlet1] at hevB; dsimp only at hevB
      have hluU2 : envLookup (envSet eIn q (.scalar (i32Bv (((s0 ui : Int) - (s0 viNat : Int)) >>> k)))) u =
          some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 ui))) := by
        unfold envLookup envSet; simp only [List.find?_cons, beq_false_of_ne hqu, Bool.false_eq_true, ↓reduceIte]; exact hluU
      have hluV2 : envLookup (envSet eIn q (.scalar (i32Bv (((s0 ui : Int) - (s0 viNat : Int)) >>> k)))) v =
          some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 viNat))) := by
        unfold envLookup envSet; simp only [List.find?_cons, beq_false_of_ne hqv, Bool.false_eq_true, ↓reduceIte]; exact hluV
      have hluQ2 : evalDeclExprFull p sm (ef4 + 4) false
          (envSet eIn q (.scalar (i32Bv (((s0 ui : Int) - (s0 viNat : Int)) >>> k)))) ma (.var q) =
          some (i32Bv (((s0 ui : Int) - (s0 viNat : Int)) >>> k)) := by
        unfold evalDeclExprFull; have hp : declExprIsPureCore sm (.var q) = true := rfl; rw [hp]; simp [evalDeclExpr, hnq, envLookup, envSet, scalarOf]
      unfold evalDeclDynStmts at hevB
      have hflEq : evalDeclDynStmt p sm (ef4 + 4) (envSet eIn q (.scalar (i32Bv (((s0 ui : Int) - (s0 viNat : Int)) >>> k)))) ma (.flux fs.name u v (.var q)) =
          (match declReadI32 ma .state (fs.off + 4 * ui) with
           | none => none
           | some oldU =>
               match declWriteI32 ma .state (fs.off + 4 * ui) (declWrapSub32 oldU (i32Bv (((s0 ui : Int) - (s0 viNat : Int)) >>> k))) with
               | none => none
               | some m1 =>
                   match declReadI32 m1 .state (fs.off + 4 * viNat) with
                   | none => none
                   | some oldV =>
                       (declWriteI32 m1 .state (fs.off + 4 * viNat) (declWrapAdd32 oldV (i32Bv (((s0 ui : Int) - (s0 viNat : Int)) >>> k)))).map
                         (fun m2 => (envSet eIn q (.scalar (i32Bv (((s0 ui : Int) - (s0 viNat : Int)) >>> k))), m2))) := by
        unfold evalDeclDynStmt; rw [hfs, hluU2, hluV2, hluQ2]; simp only [Option.bind_some, scalarOf, hoffU, hoffV]; rfl
      rw [hflEq] at hevB
      -- Peel trailing `evalDeclDynStmts []`
      cases hstep : (match declReadI32 ma .state (fs.off + 4 * ui) with
        | none => none
        | some oldU =>
            match declWriteI32 ma .state (fs.off + 4 * ui) (declWrapSub32 oldU (i32Bv (((s0 ui : Int) - (s0 viNat : Int)) >>> k))) with
            | none => none
            | some m1 =>
                match declReadI32 m1 .state (fs.off + 4 * viNat) with
                | none => none
                | some oldV =>
                    (declWriteI32 m1 .state (fs.off + 4 * viNat) (declWrapAdd32 oldV (i32Bv (((s0 ui : Int) - (s0 viNat : Int)) >>> k)))).map
                      (fun m2 => (envSet eIn q (.scalar (i32Bv (((s0 ui : Int) - (s0 viNat : Int)) >>> k))), m2))) with
      | none => rw [hstep] at hevB; simp at hevB
      | some res =>
          rcases res with ⟨er, mr⟩
          rw [hstep] at hevB; simp only [evalDeclDynStmts, Option.some.injEq, Prod.mk.injEq] at hevB
          rw [← hevB.2]
          exact hfluxStep k ui _ ma er mr _ hk1 hk2 hui hscr hboxA rfl hstep
    · rename_i f3 u2 v2 f1 u1 f2 v1 k
      have h := hebody
      simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne, decide_eq_true_eq,
        Option.isNone_iff_eq_none] at h
      rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hf1, hf2⟩, hf3⟩, hu1⟩, hu2⟩, hv1⟩, hv2⟩, huv⟩, hk1, hk2⟩, hnu⟩, hnv⟩
      subst f1; subst f2; subst f3; subst u1; subst u2; subst v1; subst v2
      refine ⟨k, hk1, hk2, ?_⟩
      intro ui e0 ma e1 mb hui hscr hboxA hluU0 viNat eIn hevB
      have hviLt : viNat < fs.card := Nat.mod_lt _ hpos
      obtain ⟨ef4, rfl⟩ : ∃ ef4, exprFuel = ef4 + 4 := ⟨exprFuel - 4, by omega⟩
      have hluU : envLookup eIn u = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 ui))) := by
        unfold envLookup; simp only [eIn, envSet, List.find?_cons, beq_false_of_ne (Ne.symm huv), ↓reduceIte]; exact hluU0
      have hluV : envLookup eIn v = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 viNat))) := by
        simp [eIn, envLookup, envSet]
      have hscrU : declReadI32 ma .scratch (fs.off + 4 * ui) = some (BitVec.ofNat 128 (s0 ui)) := by
        have : declReadI32 ma .scratch (fs.off + 4 * ui) = declReadI32 m .scratch (fs.off + 4 * ui) := by
          simp only [declReadI32, getSeg, hscr]; rfl
        rw [this, hsnap ui hui]; exact (hs0_read ui hui).1
      have hscrV : declReadI32 ma .scratch (fs.off + 4 * viNat) = some (BitVec.ofNat 128 (s0 viNat)) := by
        have : declReadI32 ma .scratch (fs.off + 4 * viNat) = declReadI32 m .scratch (fs.off + 4 * viNat) := by
          simp only [declReadI32, getSeg, hscr]; rfl
        rw [this, hsnap viNat hviLt]; exact (hs0_read viNat hviLt).1
      have hoffU := declElemByteOff_of_lt fs.off fs.card ui hpos hbound hui
      have hoffV := declElemByteOff_of_lt fs.off fs.card viNat hpos hbound hviLt
      have hqEval : evalDeclExprFull p sm (ef4 + 4) false eIn ma
          (.binop .shr (.binop .sub (.unop .prev (.indexGet fs.name (.var u)))
                                    (.unop .prev (.indexGet fs.name (.var v)))) (.lit k)) =
          some (i32Bv (((s0 ui : Int) - (s0 viNat : Int)) >>> k)) := by
        unfold evalDeclExprFull
        have hpure : declExprIsPureCore sm
            (.binop .shr (.binop .sub (.unop .prev (.indexGet fs.name (.var u)))
                                      (.unop .prev (.indexGet fs.name (.var v)))) (.lit k)) = true := by simp [declExprIsPureCore, hfs]
        rw [hpure]
        simp only [↓reduceIte, evalDeclExpr, hnu, hnv, hluU, hluV,
          scalarOf, hfs, hoffU, hoffV, hscrU, hscrV, Option.bind_some, Option.some.injEq]
        exact evalDeclBinOp_sub_shr_in_box (s0 ui) (s0 viNat) hi k (hs0_read ui hui).2 (hs0_read viNat hviLt).2 hhi hk1 hk2
      unfold evalDeclDynStmts at hevB
      have hflEq : evalDeclDynStmt p sm (ef4 + 4) eIn ma (.flux fs.name u v (.binop .shr (.binop .sub (.unop .prev (.indexGet fs.name (.var u))) (.unop .prev (.indexGet fs.name (.var v)))) (.lit k))) =
          (match declReadI32 ma .state (fs.off + 4 * ui) with
           | none => none
           | some oldU =>
               match declWriteI32 ma .state (fs.off + 4 * ui) (declWrapSub32 oldU (i32Bv (((s0 ui : Int) - (s0 viNat : Int)) >>> k))) with
               | none => none
               | some m1 =>
                   match declReadI32 m1 .state (fs.off + 4 * viNat) with
                   | none => none
                   | some oldV =>
                       (declWriteI32 m1 .state (fs.off + 4 * viNat) (declWrapAdd32 oldV (i32Bv (((s0 ui : Int) - (s0 viNat : Int)) >>> k)))).map
                         (fun m2 => (eIn, m2))) := by
        unfold evalDeclDynStmt; rw [hfs, hluU, hluV, hqEval]; simp only [Option.bind_some, scalarOf, hoffU, hoffV]; rfl
      rw [hflEq] at hevB
      cases hstep : (match declReadI32 ma .state (fs.off + 4 * ui) with
        | none => none
        | some oldU =>
            match declWriteI32 ma .state (fs.off + 4 * ui) (declWrapSub32 oldU (i32Bv (((s0 ui : Int) - (s0 viNat : Int)) >>> k))) with
            | none => none
            | some m1 =>
                match declReadI32 m1 .state (fs.off + 4 * viNat) with
                | none => none
                | some oldV =>
                    (declWriteI32 m1 .state (fs.off + 4 * viNat) (declWrapAdd32 oldV (i32Bv (((s0 ui : Int) - (s0 viNat : Int)) >>> k)))).map
                      (fun m2 => (eIn, m2))) with
      | none => rw [hstep] at hevB; simp at hevB
      | some res =>
          rcases res with ⟨er, mr⟩
          rw [hstep] at hevB; simp only [evalDeclDynStmts, Option.some.injEq, Prod.mk.injEq] at hevB
          rw [← hevB.2]
          exact hfluxStep k ui _ ma er mr _ hk1 hk2 hui hscr hboxA rfl hstep
    · simp at hebody
  -- Now run the exact Discrete Maximum Principle loop invariant across ui = 0..fs.card-1!
  rcases extractK with ⟨k, hk1, hk2, hstep⟩
  unfold evalDeclDynStmt at hev
  rw [hnb] at hev; dsimp only at hev; rw [hdomCard] at hev; dsimp only at hev
  let pred : Nat → Nat := fun c => (c + fs.card - rad % fs.card) % fs.card
  let qOf : Nat → Int := fun ui => ((s0 ui : Int) - (s0 ((ui + rad) % fs.card) : Int)) >>> k
  let valAt : Nat → Nat → Int := fun s c =>
    if rad % fs.card = 0 then (s0 c : Int)
    else (s0 c : Int) - (if c < s then qOf c else 0) + (if pred c < s then qOf (pred c) else 0)
  have hvalInBox : ∀ s c, c < fs.card → 0 ≤ valAt s c ∧ valAt s c ≤ hi := by
    intro s c hc
    have hpredLt : pred c < fs.card := Nat.mod_lt _ hpos
    have hsuccLt : (c + rad) % fs.card < fs.card := Nat.mod_lt _ hpos
    have hpredNext : (pred c + rad) % fs.card = c := by
      dsimp only [pred]
      have hrm : rad % fs.card < fs.card := Nat.mod_lt _ hpos
      have h1 : (c + fs.card - rad % fs.card) + rad % fs.card = c + fs.card := by omega
      have h2 : ((c + fs.card - rad % fs.card) % fs.card + rad) % fs.card =
          ((c + fs.card - rad % fs.card) + rad % fs.card) % fs.card := by
        rw [Nat.add_mod, Nat.mod_mod]
        conv => rhs; rw [Nat.add_mod, Nat.mod_mod]
      rw [h2, h1, Nat.add_mod_right, Nat.mod_eq_of_lt hc]
    have hdmp := diffShift_in_box (s0 c) (s0 ((c + rad) % fs.card)) (s0 (pred c)) hi k
      (hs0_read c hc).2 (hs0_read _ hsuccLt).2 (hs0_read _ hpredLt).2 hk1
    dsimp only at hdmp
    rcases hdmp with ⟨hd1, hd2, hd3, hd4, hd5, hd6⟩
    have hqp : qOf (pred c) = ((s0 (pred c) : Int) - (s0 c : Int)) >>> k := by
      dsimp only [qOf]; rw [hpredNext]
    dsimp only [valAt]
    split
    · exact ⟨by omega, by exact_mod_cast (hs0_read c hc).2⟩
    · have hs0c : s0 c ≤ hi := (hs0_read c hc).2
      rw [hqp]; dsimp only [qOf]
      split <;> split <;> omega
  have hloopInv : ∀ rem s e ma e' mb,
      s + rem = fs.card →
      ma.scratch = m.scratch →
      envLookup e u = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 s))) →
      (∀ c < fs.card, declReadI32 ma .state (fs.off + 4 * c) = some (i32Bv (valAt s c))) →
      evalDeclCountLoop (fun ui e0 m0 =>
        let rawV := (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 ui))
          (Val.maskToWidth 32 (BitVec.ofNat 128 rad))).1
        let vi := declClampIdx fs.card rawV
        evalDeclDynStmts p sm exprFuel (envSet e0 v (.scalar vi)) m0 edgeBody) u rem s e ma = some (e', mb) →
      ∀ c < fs.card, declReadI32 mb .state (fs.off + 4 * c) = some (i32Bv (valAt fs.card c)) := by
    intro rem
    induction rem with
    | zero =>
        intro s e ma e' mb hsum _ _ hinv hl
        have hsEq : s = fs.card := by omega
        subst hsEq; simp [evalDeclCountLoop] at hl; rw [← hl.2]; exact hinv
    | succ r ih =>
        intro s e ma e' mb hsum hscr hluS hinv hl
        unfold evalDeclCountLoop at hl; dsimp only at hl
        have hsLt : s < fs.card := by omega
        have hrawV : (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 s))
            (Val.maskToWidth 32 (BitVec.ofNat 128 rad))).1 =
            Val.maskToWidth 32 (BitVec.ofNat 128 (s + rad)) :=
          evalBinop_add_nonneg_exact s rad (by omega)
        have hviEq : declClampIdx fs.card (Val.maskToWidth 32 (BitVec.ofNat 128 (s + rad))) =
            Val.maskToWidth 32 (BitVec.ofNat 128 ((s + rad) % fs.card)) := by
          apply BitVec.eq_of_toNat_eq
          rw [declClampIdx_nonneg_eq_mod fs.card (s + rad) hpos (by omega) (by omega)]
          have hlt := Nat.mod_lt (s + rad) hpos
          simp only [Val.maskToWidth, BitVec.toNat_ofNat]
          rw [Nat.mod_eq_of_lt (by omega : (s + rad) % fs.card < 2 ^ 128),
              Nat.mod_eq_of_lt (by omega : (s + rad) % fs.card < 2 ^ 32),
              Nat.mod_eq_of_lt (by omega : (s + rad) % fs.card < 2 ^ 128)]
        rw [hrawV, hviEq] at hl
        cases hb : evalDeclDynStmts p sm exprFuel
            (envSet e v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 ((s + rad) % fs.card))))) ma edgeBody with
        | none => rw [hb] at hl; simp at hl
        | some res =>
            rcases res with ⟨e1, m1⟩
            rw [hb] at hl; dsimp only at hl
            have hboxA : fieldInBox ma fs hi := by
              intro c hc
              have hbnd := hvalInBox s c hc
              refine ⟨i32Bv (valAt s c), hinv c hc, ?_⟩
              have htn := (clampPack_32_true_exact (valAt s c) (by omega) (by omega)).2; omega
            have hst := hstep s e ma e1 m1 hsLt hscr hboxA hluS hb
            have hluS1 : envLookup (envSet e1 u (.scalar (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 s)) (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1)) u =
                some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 (s + 1)))) := by
              rw [evalBinop_add_nonneg_exact s 1 (by omega)]
              simp only [envLookup, envSet, List.find?_cons, beq_self_eq_true, ↓reduceIte, Option.map_some]
            apply ih (s + 1) _ m1 e' mb (by omega) hst.1 hluS1 _ hl
            intro c hc
            have hstepC := hst.2 c hc
            rw [hinv c hc] at hstepC; dsimp only at hstepC
            have hcurBnd := hvalInBox s c hc
            have hcurToNat : ((i32Bv (valAt s c)).toNat : Int) = valAt s c := by
              have htn := (clampPack_32_true_exact (valAt s c) (by omega) (by omega)).2; omega
            have hnextBnd := hvalInBox (s + 1) c hc
            have hnextEq : (if s = (s + rad) % fs.card then ((i32Bv (valAt s c)).toNat : Int)
                else if c = s then ((i32Bv (valAt s c)).toNat : Int) - qOf s
                else if c = (s + rad) % fs.card then ((i32Bv (valAt s c)).toNat : Int) + qOf s
                else ((i32Bv (valAt s c)).toNat : Int)) = valAt (s + 1) c := by
              rw [hcurToNat]
              have hmod0 : s = (s + rad) % fs.card ↔ rad % fs.card = 0 := by
                constructor
                · intro heq
                  have h1 : (s + rad % fs.card) % fs.card = s := by
                    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]; exact heq.symm
                  have hrm : rad % fs.card < fs.card := Nat.mod_lt _ hpos
                  by_cases hlt : s + rad % fs.card < fs.card
                  · rw [Nat.mod_eq_of_lt hlt] at h1; omega
                  · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)] at h1; omega
                · intro h0
                  rw [Nat.add_mod, h0, Nat.add_zero, Nat.mod_mod, Nat.mod_eq_of_lt hsLt]
              by_cases hz : rad % fs.card = 0
              · have hsEq : s = (s + rad) % fs.card := hmod0.mpr hz
                simp only [← hsEq, ↓reduceIte, valAt, hz]
              · have hsNe : s ≠ (s + rad) % fs.card := fun h => hz (hmod0.mp h)
                have hpredIff : pred c = s ↔ c = (s + rad) % fs.card := by
                  constructor
                  · intro hp
                    have hrm : rad % fs.card < fs.card := Nat.mod_lt _ hpos
                    have h1 : (c + fs.card - rad % fs.card) + rad % fs.card = c + fs.card := by omega
                    have h2 : (pred c + rad) % fs.card = c := by
                      dsimp only [pred]
                      have h2' : ((c + fs.card - rad % fs.card) % fs.card + rad) % fs.card =
                          ((c + fs.card - rad % fs.card) + rad % fs.card) % fs.card := by
                        rw [Nat.add_mod, Nat.mod_mod]
                        conv => rhs; rw [Nat.add_mod, Nat.mod_mod]
                      rw [h2', h1, Nat.add_mod_right, Nat.mod_eq_of_lt hc]
                    rw [hp] at h2; exact h2.symm
                  · intro hce
                    subst hce
                    dsimp only [pred]
                    have hrm : rad % fs.card < fs.card := Nat.mod_lt _ hpos
                    by_cases hlt : s + rad % fs.card < fs.card
                    · have hm : (s + rad) % fs.card = s + rad % fs.card := by
                        rw [Nat.add_mod, Nat.mod_eq_of_lt hsLt, Nat.mod_eq_of_lt hlt]
                      rw [hm, show s + rad % fs.card + fs.card - rad % fs.card = s + fs.card by omega,
                          Nat.add_mod_right, Nat.mod_eq_of_lt hsLt]
                    · have hm : (s + rad) % fs.card = s + rad % fs.card - fs.card := by
                        rw [Nat.add_mod, Nat.mod_eq_of_lt hsLt, Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
                      rw [hm, show s + rad % fs.card - fs.card + fs.card - rad % fs.card = s by omega,
                          Nat.mod_eq_of_lt hsLt]
                simp only [hsNe, ↓reduceIte, valAt, hz]
                by_cases hcs : c = s
                · subst hcs
                  have hps : pred c ≠ c := fun hp => hsNe (hpredIff.mp hp)
                  have hlt1 : ¬(c < c) := by omega
                  have hlt2 : c < c + 1 := by omega
                  have hplt : (pred c < c + 1) ↔ (pred c < c) := by omega
                  simp only [↓reduceIte, hlt1, hlt2]
                  by_cases hpc : pred c < c
                  · have hpc2 : pred c < c + 1 := by omega
                    simp only [hpc, hpc2, ↓reduceIte]; omega
                  · have hpc2 : ¬(pred c < c + 1) := by omega
                    simp only [hpc, hpc2, ↓reduceIte]; omega
                · simp only [hcs, ↓reduceIte]
                  have hclt : (c < s + 1) ↔ (c < s) := by omega
                  by_cases hcv : c = (s + rad) % fs.card
                  · have hps : pred c = s := hpredIff.mpr hcv
                    have h1 : ¬(s < s) := by omega
                    have h2 : s < s + 1 := by omega
                    by_cases hcs' : c < s
                    · have hcs1 : (s + rad) % fs.card < s := hcv ▸ hcs'
                      have hcs2 : (s + rad) % fs.card < s + 1 := by omega
                      rw [hps]; simp only [hcv, ↓reduceIte, h1, h2, hcs1, hcs2]; omega
                    · have hcs1 : ¬((s + rad) % fs.card < s) := by rw [← hcv]; exact hcs'
                      have hcs2 : ¬((s + rad) % fs.card < s + 1) := by omega
                      rw [hps]; simp only [hcv, ↓reduceIte, h1, h2, hcs1, hcs2]; omega
                  · have hps : pred c ≠ s := fun hp => hcv (hpredIff.mp hp)
                    simp only [hcv, ↓reduceIte]
                    by_cases hcs' : c < s
                    · have hcs'' : c < s + 1 := by omega
                      by_cases hpc : pred c < s
                      · have hpc2 : pred c < s + 1 := by omega
                        simp only [hcs', hcs'', hpc, hpc2, ↓reduceIte]
                      · have hpc2 : ¬(pred c < s + 1) := by omega
                        simp only [hcs', hcs'', hpc, hpc2, ↓reduceIte]
                    · have hcs'' : ¬(c < s + 1) := by omega
                      by_cases hpc : pred c < s
                      · have hpc2 : pred c < s + 1 := by omega
                        simp only [hcs', hcs'', hpc, hpc2, ↓reduceIte]
                      · have hpc2 : ¬(pred c < s + 1) := by omega
                        simp only [hcs', hcs'', hpc, hpc2, ↓reduceIte]
            rw [hnextEq] at hstepC
            exact hstepC (by omega)
  have hinitInv : ∀ c < fs.card, declReadI32 m .state (fs.off + 4 * c) = some (i32Bv (valAt 0 c)) := by
    intro c hc
    have hval0 : valAt 0 c = (s0 c : Int) := by dsimp only [valAt]; split <;> simp
    rw [hval0, i32Bv_of_nonneg (s0 c) (by have := (hs0_read c hc).2; omega)]
    exact (hs0_read c hc).1
  have hlu0 : envLookup (envSet env u (.scalar 0)) u = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 0))) := by simp only [envLookup, envSet, List.find?_cons, beq_self_eq_true, ↓reduceIte, Option.map_some]; rfl
  have hfin := hloopInv fs.card 0 _ m env' m' (by omega) rfl hlu0 hinitInv hev
  intro c hc
  have hbnd := hvalInBox fs.card c hc
  refine ⟨i32Bv (valAt fs.card c), hfin c hc, ?_⟩
  have htn := (clampPack_32_true_exact (valAt fs.card c) (by omega) (by omega)).2; omega

private theorem dynBodyHasSinglePrevDiffusiveEdge_preserves_box
    (p : DeclProg) (sm : DeclSlotMap) (fs : FieldSlot) (hi : Nat)
    (hfs : sm.lookupField fs.name = some fs) (hiso : fieldSlotIsolated sm fs = true) (hhi : hi < 1073741824)
    (hdomCard : sm.domainCard fs.indexSet = some fs.card) (exprFuel : Nat) (hf4 : 4 ≤ exprFuel) :
    ∀ (body : List DynStmt) (env : Env) (m : Mem) (env' : Env) (m' : Mem),
      dynBodyHasSinglePrevDiffusiveEdge sm fs body = true →
      fieldInBox m fs hi →
      (∀ i < fs.card, declReadI32 m .scratch (fs.off + 4 * i) = declReadI32 m .state (fs.off + 4 * i)) →
      evalDeclDynStmts p sm exprFuel env m body = some (env', m') →
      fieldInBox m' fs hi := by
  intro body
  induction body with
  | nil => intro _ _ _ _ h; simp [dynBodyHasSinglePrevDiffusiveEdge] at h
  | cons st rest ih =>
      intro env m env' m' hok hbox hsnap hev
      unfold evalDeclDynStmts at hev
      cases hs : evalDeclDynStmt p sm exprFuel env m st with
      | none => simp [hs] at hev
      | some res =>
          rcases res with ⟨e1, m1⟩; rw [hs] at hev; dsimp only at hev
          unfold dynBodyHasSinglePrevDiffusiveEdge at hok
          simp only [Bool.or_eq_true, Bool.and_eq_true] at hok
          rcases hok with hhere | ⟨hnw1, hrest⟩
          · cases st with
            | forEdge u v edgeDom edgeBody =>
                dsimp only at hhere
                cases hnb : sm.neighborBaseOf edgeDom with
                | none => simp [hnb] at hhere
                | some br =>
                    rcases br with ⟨base, rad⟩
                    rw [hnb] at hhere
                    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hhere
                    rcases hhere with ⟨⟨⟨hbase, _, hrad⟩, hebody⟩, hnwRest⟩
                    have hbox1 := prevDiffusiveEdge_preserves_box p sm fs hi hfs hiso hhi hdomCard
                      u v edgeDom edgeBody base rad hnb hbase hrad hebody exprFuel hf4 env m m1 e1 hbox hsnap hs
                    have hpres := dynStmtsNoWriteField_preserves_cells p sm fs hfs hiso exprFuel 64 rest e1 m1 env' m' hnwRest hev
                    intro i hi'; rw [hpres i hi']; exact hbox1 i hi'
            | _ => simp at hhere
          · have hev1 : evalDeclDynStmts p sm exprFuel env m [st] = some (e1, m1) := by
              unfold evalDeclDynStmts; rw [hs]; simp [evalDeclDynStmts]
            have hpres := dynStmtsNoWriteField_preserves_cells p sm fs hfs hiso exprFuel 64 [st] env m e1 m1 hnw1 hev1
            have hscr := evalDeclDynStmt_preserves_scratch p sm exprFuel st env m e1 m1 hs
            have hbox1 : fieldInBox m1 fs hi := fun i hi' => by rw [hpres i hi']; exact hbox i hi'
            have hsnap1 : ∀ i < fs.card, declReadI32 m1 .scratch (fs.off + 4 * i) = declReadI32 m1 .state (fs.off + 4 * i) := by
              intro i hi'
              rw [hpres i hi', ← hsnap i hi']
              simp only [declReadI32, getSeg, hscr]; rfl
            exact ih e1 m1 env' m' hrest hbox1 hsnap1 hev

private theorem evalDeclWorldItems_preserves_box (p : DeclProg) (sm : DeclSlotMap) (fs : FieldSlot) (hi : Nat)
    (hfs : sm.lookupField fs.name = some fs) (hiso : fieldSlotIsolated sm fs = true) (hhi : hi < 1073741824)
    (hdomCard : sm.domainCard fs.indexSet = some fs.card)
    (hoff4 : fs.off % 4 = 0) (hused4 : sm.usedStateBytes % 4 = 0)
    (husedLt : sm.usedStateBytes < 2147483648) (husedGe : fs.off + 4 * fs.card ≤ sm.usedStateBytes)
    (exprFuel : Nat) (hf4 : 4 ≤ exprFuel) (tick : BitVec 128) :
    ∀ (items : List WorldItem) (env : Env) (m : Mem) (env' : Env) (m' : Mem),
      items.all (fun it => match it with | .dynamicsDecl d => dynBodyFluxBoxOk sm fs d.body | _ => true) = true →
      fieldInBox m fs hi →
      evalDeclWorldItems p sm exprFuel tick env m items = some (env', m') →
      fieldInBox m' fs hi := by
  intro items
  induction items with
  | nil => intro env m env' m' _ hbox hev; simp [evalDeclWorldItems] at hev; rw [← hev.2]; exact hbox
  | cons it rest ih =>
      intro env m env' m' hall hbox hev
      simp only [List.all_cons, Bool.and_eq_true] at hall
      cases it with
      | dynamicsDecl d =>
          unfold evalDeclWorldItems at hev
          cases hck : evalDeclClockCond sm tick m d.clk with
          | none => simp [hck] at hev
          | some c =>
              rw [hck] at hev; dsimp only at hev
              split at hev
              · exact ih env m env' m' hall.2 hbox hev
              · cases hsn : (if dynStmtsNeedsSnapshot d.body then evalDeclCopyStateToScratch (sm.usedStateBytes / 4) 0 m else some m) with
                | none => rw [hsn] at hev; simp at hev
                | some mSnap =>
                    rw [hsn] at hev; dsimp only at hev
                    cases hbd : evalDeclDynStmts p sm exprFuel env mSnap d.body with
                    | none => rw [hbd] at hev; simp at hev
                    | some res =>
                        rcases res with ⟨e1, m1⟩
                        rw [hbd] at hev; dsimp only at hev
                        apply ih e1 m1 env' m' hall.2 _ hev
                        have hboxSnap : fieldInBox mSnap fs hi := by
                          by_cases hns : dynStmtsNeedsSnapshot d.body = true
                          · simp only [hns, ↓reduceIte] at hsn
                            have hcp := evalDeclCopyStateToScratch_reads_eq (sm.usedStateBytes / 4) 0 m mSnap (by omega) hsn
                            intro i hi'; simp only [declReadI32, getSeg, hcp.1]; exact hbox i hi'
                          · simp only [hns, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hsn
                            subst hsn; exact hbox
                        have hok : dynBodyFluxBoxOk sm fs d.body = true := hall.1
                        unfold dynBodyFluxBoxOk at hok
                        simp only [Bool.or_eq_true, Bool.and_eq_true] at hok
                        rcases hok with hdir | ⟨hneeds, hprev⟩
                        · exact directDiffusiveFlux_preserves_box p sm fs hi hfs hiso hhi exprFuel (by omega) 64 d.body env mSnap e1 m1 hdir hboxSnap hbd
                        · simp only [hneeds, ↓reduceIte] at hsn
                          have hcp := evalDeclCopyStateToScratch_reads_eq (sm.usedStateBytes / 4) 0 m mSnap (by omega) hsn
                          have hsnap : ∀ i < fs.card, declReadI32 mSnap .scratch (fs.off + 4 * i) = declReadI32 mSnap .state (fs.off + 4 * i) := by
                            intro i hi'
                            have hw : 4 * (fs.off / 4 + i) = fs.off + 4 * i := by omega
                            have h2 := hcp.2 (fs.off / 4 + i) (by omega) (by omega)
                            rw [hw] at h2
                            rw [h2]; simp only [declReadI32, getSeg, hcp.1]; rfl
                          exact dynBodyHasSinglePrevDiffusiveEdge_preserves_box p sm fs hi hfs hiso hhi hdomCard exprFuel hf4
                            d.body env mSnap e1 m1 hprev hboxSnap hsnap hbd
      | _ =>
          unfold evalDeclWorldItems at hev
          exact ih env m env' m' hall.2 hbox hev

private theorem fieldWrapSum32Go_exact_in_box (m : Mem) (fs : FieldSlot) (hi : Nat)
    (hbox : fieldInBox m fs hi) (hsumLt : hi * fs.card < 2147483648) :
    ∀ rem idx, idx + rem ≤ fs.card →
      fieldWrapSum32Go m fs.off rem idx ≤ hi * rem := by
  intro rem
  induction rem with
  | zero => intro idx _; simp [fieldWrapSum32Go]
  | succ r ih =>
      intro idx hle
      unfold fieldWrapSum32Go
      rcases hbox idx (by omega) with ⟨v, hr, hvlt⟩
      rw [hr]; dsimp only
      have hrec := ih (idx + 1) (by omega)
      have hmod1 : v.toNat % 4294967296 = v.toNat := Nat.mod_eq_of_lt (by
        have hpos : 0 < fs.card := by omega
        have : hi ≤ hi * fs.card := Nat.le_mul_of_pos_right hi hpos
        omega)
      rw [hmod1]
      have hlt : v.toNat + fieldWrapSum32Go m fs.off r (idx + 1) < 4294967296 := by
        have : hi * (r + 1) ≤ hi * fs.card := Nat.mul_le_mul_left hi (by omega)
        have : hi * r + hi = hi * (r + 1) := by rw [Nat.mul_succ]
        omega
      rw [Nat.mod_eq_of_lt hlt]
      have : hi * (r + 1) = hi * r + hi := Nat.mul_succ hi r
      omega

private theorem evalDeclReduceSum_in_box (p : DeclProg) (sm : DeclSlotMap) (fs : FieldSlot)
    (hi expectedSum : Nat) (ld : LawDecl)
    (hfs : sm.lookupField fs.name = some fs) (hiso : fieldSlotIsolated sm fs = true)
    (hdomCard : sm.domainCard fs.indexSet = some fs.card)
    (hsumLt : hi * fs.card < 2147483648)
    (hlaw : lawMatchesFieldSum p sm fs expectedSum ld = true)
    (m : Mem) (hbox : fieldInBox m fs hi) (hsumEq : fieldWrapSum32 m fs = expectedSum) :
    evalDeclExprFull p sm defaultDeclExprFuel false [] m ld.expr = some 1 := by
  have hiso' := hiso
  simp only [fieldSlotIsolated, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hiso'
  have hpos : 0 < fs.card := hiso'.1.1.1.1.1.1.1
  have hbound : fs.off + 4 * fs.card < 2147483648 := hiso'.1.1.1.1.2
  have hhiLt : hi < 2147483648 := by
    have : hi ≤ hi * fs.card := Nat.le_mul_of_pos_right hi hpos
    omega
  -- Prove fold loop computes exact fieldWrapSum32Go
  have hbodyVal : ∀ (cVar : String) (body : DeclExpr),
      (sm.lookupInitialFieldConst cVar).isNone = true →
      (match body with
       | .indexGet fn (.var v) => fn == fs.name && v == cVar
       | .call helper [.indexGet fn (.var v)] => fn == fs.name && v == cVar && isIdentityStepHelper p sm helper
       | _ => false) = true →
      ∀ idx < fs.card,
        evalDeclExprFull p sm 62 false (envSet [] cVar (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 idx)))) m body =
        declReadI32 m .state (fs.off + 4 * idx) := by
    intro cVar body hnoInit hbMatch idx hidx
    rw [Option.isNone_iff_eq_none] at hnoInit
    have hoff := declElemByteOff_of_lt fs.off fs.card idx hpos hbound hidx
    cases body with
    | indexGet fn idxE =>
        cases idxE with
        | var v =>
            simp only [Bool.and_eq_true, beq_iff_eq] at hbMatch
            rcases hbMatch with ⟨rfl, rfl⟩
            unfold evalDeclExprFull
            have hpure : declExprIsPureCore sm (.indexGet fs.name (.var v)) = true := by simp [declExprIsPureCore, hfs]
            rw [hpure]; simp [evalDeclExpr, hnoInit, envLookup, envSet, scalarOf, hfs, hoff]
        | _ => simp at hbMatch
    | call helper args =>
        cases args with
        | cons a1 tl =>
            cases tl with
            | nil =>
                cases a1 with
                | indexGet fn idxE =>
                    cases idxE with
                    | var v =>
                        simp only [Bool.and_eq_true, beq_iff_eq] at hbMatch
                        rcases hbMatch with ⟨⟨rfl, rfl⟩, hid⟩
                        unfold isIdentityStepHelper at hid
                        simp only [Bool.and_eq_true, bne_iff_ne, Option.isNone_iff_eq_none] at hid
                        rcases hid with ⟨⟨⟨⟨⟨hne1, hne2⟩, hne3⟩, hne4⟩, hnoSh⟩, hst⟩
                        cases hluSt : lookupDeclStep p helper with
                        | none => rw [hluSt] at hst; simp at hst
                        | some sd =>
                            rw [hluSt] at hst; dsimp only at hst
                            cases hp : sd.params with
                            | nil => rw [hp] at hst; simp at hst
                            | cons p0 ptl =>
                                cases ptl with
                                | cons _ _ => rw [hp] at hst; simp at hst
                                | nil =>
                                    cases hbd : sd.body with
                                    | var vn =>
                                        rw [hp, hbd] at hst
                                        simp only [Bool.and_eq_true, beq_iff_eq, Option.isNone_iff_eq_none] at hst
                                        rcases hst with ⟨hvn, hnoInitP⟩
                                        subst hvn
                                        have harg : evalDeclExprFull p sm 61 false
                                            (envSet [] v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 idx)))) m
                                            (.indexGet fs.name (.var v)) = declReadI32 m .state (fs.off + 4 * idx) := by
                                          unfold evalDeclExprFull
                                          have hpure : declExprIsPureCore sm (.indexGet fs.name (.var v)) = true := by simp [declExprIsPureCore, hfs]
                                          rw [hpure]
                                          simp [evalDeclExpr, hnoInit, envLookup, envSet, scalarOf, hfs, hoff]
                                        unfold evalDeclExprFull
                                        simp only [declExprIsPureCore, Bool.false_eq_true, ↓reduceIte,
                                          beq_false_of_ne hne1, beq_false_of_ne hne2,
                                          beq_false_of_ne hne3, beq_false_of_ne hne4,
                                          hnoSh, hluSt, hp, hbd, List.length_cons, List.length_nil,
                                          bne_self_eq_false, evalDeclExprListAux, harg]
                                        cases hr : declReadI32 m .state (fs.off + 4 * idx) with
                                        | none => rfl
                                        | some val =>
                                            simp only [List.zip_cons_cons, List.zip_nil_right, List.map_cons, List.map_nil]
                                            unfold evalDeclExprFull
                                            have hpure2 : declExprIsPureCore sm (.var p0.1) = true := rfl
                                            rw [hpure2]
                                            simp [evalDeclExpr, hnoInitP, envLookup, scalarOf]
                                    | _ => rw [hp, hbd] at hst; simp at hst
                    | _ => simp at hbMatch
                | _ => simp at hbMatch
            | cons _ _ => simp at hbMatch
        | nil => simp at hbMatch
    | _ => simp at hbMatch
  have hfold : ∀ (cVar : String) (body : DeclExpr),
      (sm.lookupInitialFieldConst cVar).isNone = true →
      (match body with
       | .indexGet fn (.var v) => fn == fs.name && v == cVar
       | .call helper [.indexGet fn (.var v)] => fn == fs.name && v == cVar && isIdentityStepHelper p sm helper
       | _ => false) = true →
      ∀ rem idx acc, idx + rem = fs.card → acc ≤ hi * idx →
        evalDeclFoldLoop (fun i a =>
          let env' := envSet [] cVar (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i)))
          (evalDeclExprFull p sm 62 false env' m body).map (evalDeclSoacOp .add a))
          rem idx (Val.maskToWidth 32 (BitVec.ofNat 128 acc)) =
        some (Val.maskToWidth 32 (BitVec.ofNat 128 (acc + fieldWrapSum32Go m fs.off rem idx))) := by
    intro cVar body hnoInit hbMatch rem
    induction rem with
    | zero => intro idx acc _ _; simp [evalDeclFoldLoop, fieldWrapSum32Go]
    | succ r ih =>
        intro idx acc hlen hacc
        unfold evalDeclFoldLoop; dsimp only
        have hidxLt : idx < fs.card := by omega
        rw [hbodyVal cVar body hnoInit hbMatch idx hidxLt]
        rcases hbox idx hidxLt with ⟨v, hr, hvlt⟩
        rw [hr]; simp only [Option.map_some]
        have hvMask : v = Val.maskToWidth 32 (BitVec.ofNat 128 v.toNat) := by
          apply BitVec.eq_of_toNat_eq
          simp only [Val.maskToWidth, BitVec.toNat_ofNat]
          rw [Nat.mod_eq_of_lt (by omega : v.toNat < 2 ^ 128), Nat.mod_eq_of_lt (by omega : v.toNat < 2 ^ 32),
              Nat.mod_eq_of_lt (by omega : v.toNat < 2 ^ 128)]
        have haccV : acc + v.toNat ≤ hi * (idx + 1) := by rw [Nat.mul_succ]; omega
        have haccVLt : acc + v.toNat < 2147483648 := by
          have : hi * (idx + 1) ≤ hi * fs.card := Nat.mul_le_mul_left hi (by omega)
          omega
        have hsoac : evalDeclSoacOp .add (Val.maskToWidth 32 (BitVec.ofNat 128 acc)) v =
            Val.maskToWidth 32 (BitVec.ofNat 128 (acc + v.toNat)) := by
          unfold evalDeclSoacOp; dsimp only; conv => lhs; rw [hvMask]
          exact evalBinop_add_nonneg_exact acc v.toNat haccVLt
        rw [hsoac, ih (idx + 1) (acc + v.toNat) (by omega) haccV]
        apply congrArg some; apply congrArg (Val.maskToWidth 32); apply congrArg (BitVec.ofNat 128)
        conv => rhs; unfold fieldWrapSum32Go
        rw [hr]; dsimp only
        have hmodV : v.toNat % 4294967296 = v.toNat := Nat.mod_eq_of_lt (by omega)
        have hrecLe := fieldWrapSum32Go_exact_in_box m fs hi hbox hsumLt r (idx + 1) (by omega)
        have hmodS : (v.toNat + fieldWrapSum32Go m fs.off r (idx + 1)) % 4294967296 =
            v.toNat + fieldWrapSum32Go m fs.off r (idx + 1) := by
          have hlt : v.toNat + fieldWrapSum32Go m fs.off r (idx + 1) < 4294967296 :=
            calc v.toNat + fieldWrapSum32Go m fs.off r (idx + 1)
                ≤ hi + hi * r := Nat.add_le_add hvlt hrecLe
              _ = hi * (r + 1) := by rw [Nat.mul_succ]; omega
              _ ≤ hi * fs.card := Nat.mul_le_mul_left hi (by omega)
              _ < 4294967296 := by omega
          exact Nat.mod_eq_of_lt hlt
        rw [hmodV, hmodS]; omega
  -- Evaluate the equality expression `reduce(...) == rhs`
  unfold lawMatchesFieldSum at hlaw
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hlaw
  rcases hlaw with ⟨hexpLt, hmatch⟩
  have hrhsVal : ∀ rhs,
      (match rhs with
       | .lit n => decide (n = expectedSum)
       | .var nm => match sm.lookupInitialFieldConst nm with | some c => decide (c = expectedSum) | none => false
       | _ => false) = true →
      evalDeclExprFull p sm 63 false [] m rhs = some (Val.maskToWidth 32 (BitVec.ofNat 128 expectedSum)) := by
    intro rhs hrhs
    cases rhs with
    | lit n =>
        simp only [decide_eq_true_eq] at hrhs; subst hrhs
        unfold evalDeclExprFull; simp only [declExprIsPureCore, ↓reduceIte, evalDeclExpr]
    | var nm =>
        dsimp only at hrhs
        cases hlu : sm.lookupInitialFieldConst nm with
        | none => rw [hlu] at hrhs; simp at hrhs
        | some c =>
            rw [hlu] at hrhs; simp only [decide_eq_true_eq] at hrhs; subst hrhs
            unfold evalDeclExprFull; simp only [declExprIsPureCore, ↓reduceIte, evalDeclExpr, hlu]
    | _ => simp at hrhs
  have heq1 : evalDeclBinOp .eq (Val.maskToWidth 32 (BitVec.ofNat 128 expectedSum))
      (Val.maskToWidth 32 (BitVec.ofNat 128 expectedSum)) = 1 := by
    unfold evalDeclBinOp declBinOpToCore evalBinop; simp
  cases hlexpr : ld.expr with
  | binop bop lhs rhs =>
      rw [hlexpr] at hmatch
      cases bop <;> try simp at hmatch
      cases lhs <;> try simp at hmatch
      rename_i sop initE srcE
      cases sop <;> try simp at hmatch
      cases initE <;> try simp at hmatch
      rename_i n0
      cases n0 <;> try simp at hmatch
      cases srcE <;> try simp at hmatch
      · rename_i cVar dom body
        rcases hmatch with ⟨⟨hdom, hnoInit, hbMatch⟩, hrhs⟩
        subst hdom
        have hfl := hfold cVar body (Option.isNone_iff_eq_none.mpr hnoInit) hbMatch fs.card 0 0 (by omega) (by omega)
        simp only [Nat.zero_add] at hfl
        change evalDeclExprFull p sm 64 false [] m
          (.binop .eq (.soacReduce .add (.lit 0) (.forExpr cVar fs.indexSet body)) rhs) = some 1
        have hlhs : evalDeclExprFull p sm 63 false [] m
            (.soacReduce .add (.lit 0) (.forExpr cVar fs.indexSet body)) =
            some (Val.maskToWidth 32 (BitVec.ofNat 128 expectedSum)) := by
          unfold evalDeclExprFull
          simp only [declExprIsPureCore, Bool.false_eq_true, ↓reduceIte, hdomCard, Option.getD_some]
          have hinit0 : evalDeclExprFull p sm 62 false [] m (.lit 0) = some (Val.maskToWidth 32 (BitVec.ofNat 128 0)) := by
            unfold evalDeclExprFull; simp only [declExprIsPureCore, ↓reduceIte, evalDeclExpr]
          rw [hinit0]; dsimp only
          rw [hfl, show fieldWrapSum32Go m fs.off fs.card 0 = expectedSum from hsumEq]
        unfold evalDeclExprFull
        simp only [declExprIsPureCore, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
        rw [hlhs, hrhsVal rhs hrhs]; simp [heq1]
      · rename_i cVar dom body
        rcases hmatch with ⟨⟨hdom, hnoInit, hbMatch⟩, hrhs⟩
        subst hdom
        have hfl := hfold cVar body (Option.isNone_iff_eq_none.mpr hnoInit) hbMatch fs.card 0 0 (by omega) (by omega)
        simp only [Nat.zero_add] at hfl
        change evalDeclExprFull p sm 64 false [] m
          (.binop .eq (.soacReduce .add (.lit 0) (.soacMap cVar fs.indexSet body)) rhs) = some 1
        have hlhs : evalDeclExprFull p sm 63 false [] m
            (.soacReduce .add (.lit 0) (.soacMap cVar fs.indexSet body)) =
            some (Val.maskToWidth 32 (BitVec.ofNat 128 expectedSum)) := by
          unfold evalDeclExprFull
          simp only [declExprIsPureCore, Bool.false_eq_true, ↓reduceIte, hdomCard, Option.getD_some]
          have hinit0 : evalDeclExprFull p sm 62 false [] m (.lit 0) = some (Val.maskToWidth 32 (BitVec.ofNat 128 0)) := by
            unfold evalDeclExprFull; simp only [declExprIsPureCore, ↓reduceIte, evalDeclExpr]
          rw [hinit0]; dsimp only
          rw [hfl, show fieldWrapSum32Go m fs.off fs.card 0 = expectedSum from hsumEq]
        unfold evalDeclExprFull
        simp only [declExprIsPureCore, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
        rw [hlhs, hrhsVal rhs hrhs]; simp [heq1]
  | _ => rw [hlexpr] at hmatch; simp at hmatch

private theorem findSome_law_unique (items : List WorldItem) (lawName : String)
    (P : LawDecl → Bool)
    (huniq : (items.filter fun it => match it with | .lawDecl ld => ld.name == lawName | _ => false).length = 1)
    (hany : items.any (fun it => match it with | .lawDecl ld => ld.name == lawName && P ld | _ => false) = true) :
    ∃ ld, items.findSome? (fun it => match it with | .lawDecl ld => if ld.name == lawName then some ld else none | _ => none) = some ld ∧
      ld.name = lawName ∧ P ld = true := by
  induction items with
  | nil => simp at hany
  | cons it rest ih =>
      cases it with
      | lawDecl ld =>
          by_cases hnm : ld.name = lawName
          · have hbeq : (ld.name == lawName) = true := beq_iff_eq.mpr hnm
            simp only [List.filter_cons, hbeq, ↓reduceIte, List.length_cons, Nat.add_right_cancel_iff] at huniq
            have hnoneRest : ∀ it2 ∈ rest, (match it2 with | .lawDecl ld2 => ld2.name == lawName | _ => false) = false := by
              intro it2 hmem
              cases hval : (match it2 with | .lawDecl ld2 => ld2.name == lawName | _ => false) with
              | false => rfl
              | true =>
                  exfalso
                  have hmemF : it2 ∈ rest.filter (fun it => match it with | .lawDecl ld => ld.name == lawName | _ => false) :=
                    List.mem_filter.mpr ⟨hmem, hval⟩
                  have hpos : 0 < (rest.filter (fun it => match it with | .lawDecl ld => ld.name == lawName | _ => false)).length :=
                    List.length_pos_of_mem hmemF
                  omega
            simp only [List.any_cons, hbeq, Bool.true_and, Bool.or_eq_true] at hany
            rcases hany with hp | hrestAny
            · exact ⟨ld, by simp [List.findSome?, hbeq], hnm, hp⟩
            · exfalso
              rcases List.any_eq_true.mp hrestAny with ⟨it2, hmem2, hmatch2⟩
              have hf := hnoneRest it2 hmem2
              cases it2 <;> simp at hmatch2 hf
              simp [hf] at hmatch2
          · have hbeq : (ld.name == lawName) = false := beq_false_of_ne hnm
            simp only [List.filter_cons, hbeq, Bool.false_eq_true, ↓reduceIte] at huniq
            simp only [List.any_cons, hbeq, Bool.false_and, Bool.false_or] at hany
            rcases ih huniq hany with ⟨ld2, hfind, hnm2, hp2⟩
            exact ⟨ld2, by simp only [List.findSome?, hbeq, Bool.false_eq_true, ↓reduceIte]; exact hfind, hnm2, hp2⟩
      | _ =>
          simp only [List.filter_cons, Bool.false_eq_true, ↓reduceIte] at huniq
          simp only [List.any_cons, Bool.false_or] at hany
          rcases ih huniq hany with ⟨ld2, hfind, hnm2, hp2⟩
          exact ⟨ld2, by simp only [List.findSome?]; exact hfind, hnm2, hp2⟩

/-- Evaluate a named `law` directly on `DeclAST` via `evalDeclExprFull`, returning `some true`
    iff the law predicate evaluates non-zero. -/
def evalDeclLaw (p : DeclProg) (lawName : String) (mem : Mem) : Option Bool :=
  match layoutOfDecl p with
  | none => none
  | some (_, sm) =>
      match p.items.findSome? (fun it =>
        match it with
        | .lawDecl ld => if ld.name == lawName then some ld else none
        | _ => none) with
      | none => none
      | some ld =>
          (evalDeclExprFull p sm defaultDeclExprFuel false [] mem ld.expr).map (fun v => v != 0)

/-- **Theorem 3b (`fluxConservation_evalDeclLaw_sound`)**:
    If `checkFluxConservationCert p lawName cert = true`, then starting from ANY initial memory
    `m0` matching `p`'s declared field initializers (`memMatchesDeclInit p m0`), for EVERY tick
    horizon `t : Nat` and `evalDeclSteps p m0 t = some (mt, ret)`:
    1. Every cell of `cert.fieldName` stays strictly in `[0, fs.initVal]` (Discrete Maximum Principle),
    2. `fieldWrapSum32 mt fs = cert.expectedSum` (exact non-overflowing sum), AND
    3. **`evalDeclLaw p lawName mt = some true`** unconditionally for all `t ∈ ℕ`! -/
theorem fluxConservation_evalDeclLaw_sound (p : DeclProg) (lawName : String)
    (cert : FluxConservationCert) (hchk : checkFluxConservationCert p lawName cert = true)
    (m0 : Mem) (hinit : memMatchesDeclInit p m0) :
    ∀ (t : Nat) (mt : Mem) (ret : BitVec 128),
      evalDeclSteps p m0 t = some (mt, ret) →
      evalDeclLaw p lawName mt = some true := by
  have hchk0 := hchk
  unfold checkFluxConservationCert at hchk
  split at hchk
  · simp at hchk
  · rename_i hpre
    simp only [Bool.or_eq_true, Bool.not_eq_true', not_or, Bool.not_eq_false] at hpre
    have huniq : hasUniqueLawName p lawName = true := hpre.2
    rcases hinit with ⟨L, sm, hlay, _, _, hinitFields⟩
    rw [hlay] at hchk; dsimp only at hchk
    cases hfs : sm.lookupField cert.fieldName with
    | none => simp [hfs] at hchk
    | some fs =>
        rw [hfs] at hchk; dsimp only at hchk
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hchk
        rcases hchk with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hiso, hdomCard⟩, hoff4⟩, hused4⟩, husedLt⟩, husedGe⟩, hinitLt⟩, hsumLt⟩, hexpEq⟩, hhasLaw⟩, hboxProg⟩, _⟩
        have hfsMem := lookupField_mem hfs
        have hfs' : sm.lookupField fs.name = some fs := by rw [hfsMem.2]; exact hfs
        have hiso' := hiso
        simp only [fieldSlotIsolated, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hiso'
        have hge4 : 4 ≤ fs.off := hiso'.1.1.1.1.1.1.2
        have hbox0 : fieldInBox m0 fs fs.initVal := by
          intro i hi
          refine ⟨Val.maskToWidth 32 (BitVec.ofNat 128 fs.initVal), hinitFields fs hfsMem.1 i hi, ?_⟩
          simp only [Val.maskToWidth, BitVec.toNat_ofNat]
          rw [Nat.mod_eq_of_lt (by omega : fs.initVal < 2 ^ 128),
              Nat.mod_eq_of_lt (by omega : fs.initVal < 2 ^ 32),
              Nat.mod_eq_of_lt (by omega : fs.initVal < 2 ^ 128)]
          exact Nat.le_refl _
        have hsum0 : fieldWrapSum32 m0 fs = cert.expectedSum := by
          have hgo : ∀ rem idx, idx + rem = fs.card →
              fieldWrapSum32Go m0 fs.off rem idx = fs.initVal * rem := by
            intro rem
            induction rem with
            | zero => intro idx _; simp [fieldWrapSum32Go]
            | succ r ih =>
                intro idx hlen
                unfold fieldWrapSum32Go
                rw [hinitFields fs hfsMem.1 idx (by omega)]; dsimp only
                rw [ih (idx + 1) (by omega)]
                have hm1 : (Val.maskToWidth 32 (BitVec.ofNat 128 fs.initVal)).toNat % 4294967296 = fs.initVal := by
                  simp only [Val.maskToWidth, BitVec.toNat_ofNat]
                  rw [Nat.mod_eq_of_lt (by omega : fs.initVal < 2 ^ 128),
                      Nat.mod_eq_of_lt (by omega : fs.initVal < 2 ^ 32),
                      Nat.mod_eq_of_lt (by omega : fs.initVal < 2 ^ 128),
                      Nat.mod_eq_of_lt (by omega : fs.initVal < 4294967296)]
                rw [hm1, show fs.initVal + fs.initVal * r = fs.initVal * (r + 1) by rw [Nat.mul_succ]; omega]
                have : fs.initVal * (r + 1) ≤ fs.initVal * fs.card := Nat.mul_le_mul_left _ (by omega)
                exact Nat.mod_eq_of_lt (by omega)
          unfold fieldWrapSum32; rw [hgo fs.card 0 (by omega), hexpEq]
        have hboxStep : ∀ m m' r, fieldInBox m fs fs.initVal → evalDeclStep p m = some (m', r) →
            fieldInBox m' fs fs.initVal := by
          intro m m' r hb hst
          unfold evalDeclStep at hst; rw [hlay] at hst; dsimp only at hst
          cases htick : declReadI32 m .state 0 with
          | none => simp [htick] at hst
          | some tick =>
              rw [htick] at hst; dsimp only at hst
              cases hw : evalDeclWorldItems p sm defaultDeclExprFuel tick [] m p.items with
              | none => simp [hw] at hst
              | some res =>
                  rcases res with ⟨_, m1⟩; rw [hw] at hst; dsimp only at hst
                  rcases Option.map_eq_some_iff.mp hst with ⟨m2, hwt, hp⟩
                  injection hp with hm2 _; subst hm2
                  have hb1 := evalDeclWorldItems_preserves_box p sm fs fs.initVal hfs' hiso hinitLt hdomCard
                    hoff4 hused4 husedLt husedGe defaultDeclExprFuel (by decide) tick p.items [] m _ m1 hboxProg hb hw
                  intro i hi
                  rw [declReadI32_writeI32_disj m1 m2 0 (fs.off + 4 * i) _ hwt (Or.inl (by omega))]
                  exact hb1 i hi
        have hboxSteps : ∀ t ma mb ret, fieldInBox ma fs fs.initVal → evalDeclSteps p ma t = some (mb, ret) →
            fieldInBox mb fs fs.initVal := by
          intro t
          induction t with
          | zero =>
              intro ma mb ret hb h; simp only [evalDeclSteps] at h
              rcases Option.map_eq_some_iff.mp h with ⟨_, _, hp⟩; injection hp with hm _; rw [← hm]; exact hb
          | succ t' ih =>
              intro ma mb ret hb h; simp only [evalDeclSteps] at h
              cases hs1 : evalDeclStep p ma with
              | none => simp [hs1] at h
              | some res =>
                  rcases res with ⟨m1, r1⟩; rw [hs1] at h; dsimp only at h
                  have hb1 := hboxStep ma m1 r1 hb hs1
                  split at h
                  · simp only [Option.some.injEq, Prod.mk.injEq] at h; rw [← h.1]; exact hb1
                  · exact ih m1 mb ret hb1 h
        have huniq' : (p.items.filter fun it => match it with | .lawDecl ld => ld.name == lawName | _ => false).length = 1 := by
          simpa [hasUniqueLawName, beq_iff_eq] using huniq
        rcases findSome_law_unique p.items lawName (lawMatchesFieldSum p sm fs cert.expectedSum) huniq' hhasLaw
          with ⟨ld, hfindLd, _, hmatchLd⟩
        intro t mt ret hsteps
        have hboxT := hboxSteps t m0 mt ret hbox0 hsteps
        have hsumT : fieldWrapSum32 mt fs = cert.expectedSum := by
          rw [fluxConservation_wrapSum32_invariant p lawName cert hchk0 L sm hlay fs hfs t m0 mt ret hsteps, hsum0]
        unfold evalDeclLaw
        rw [hlay, hfindLd]; dsimp only
        rw [evalDeclReduceSum_in_box p sm fs fs.initVal cert.expectedSum ld hfs' hiso hdomCard hsumLt hmatchLd mt hboxT hsumT]
        rfl

/-! ## 4d. Binding `FarkasInductiveCert` & `SosLyapunovCert` to `DeclProg` Semantics -/

/-- A single scalar field cell `(fieldName, cellIdx)` in `DeclSlotMap.fields`. -/
structure DeclStateSlot where
  fieldName : String
  cellIdx : Nat
  byteOff : Nat
  initVal : Nat
  deriving Repr, DecidableEq

/-- Flatten every declared `FieldSlot` in `sm.fields` into its ordered scalar cells. -/
def declStateSlots (sm : DeclSlotMap) : List DeclStateSlot :=
  sm.fields.flatMap fun fs =>
    (List.range fs.card).map fun c =>
      { fieldName := fs.name, cellIdx := c, byteOff := fs.off + 4 * c, initVal := fs.initVal }

/-- Initial integer state vector `x₀` read directly from `sm.fields`. -/
def declInitStateVec (sm : DeclSlotMap) : List Int :=
  (declStateSlots sm).map fun s => (s.initVal : Int)

/-- Check pairwise distinctness of a `List String`. -/
def listStrNoDup : List String → Bool
  | [] => true
  | a :: as => !(as.any (fun b => a == b)) && listStrNoDup as

/-- Check that every declared `FieldSlot` in `sm.fields` is isolated, has distinct names,
    valid `domainCard`, non-overflowing initial values, and pairwise-disjoint state cell offsets. -/
def allFieldsIsolated (sm : DeclSlotMap) : Bool :=
  let slots := declStateSlots sm
  listStrNoDup (sm.fields.map FieldSlot.name) &&
  sm.fields.all (fun fs =>
    fieldSlotIsolated sm fs &&
    decide (sm.domainCard fs.indexSet = some fs.card) &&
    decide (fs.initVal < 2147483648)) &&
  (List.range slots.length).all (fun i =>
    (List.range slots.length).all (fun j =>
      if i == j then true
      else
        let s1 := slots.getD i ⟨"", 0, 0, 0⟩
        let s2 := slots.getD j ⟨"", 0, 0, 0⟩
        decide (s1.byteOff + 4 ≤ s2.byteOff ∨ s2.byteOff + 4 ≤ s1.byteOff)))

/-- Find the unique slot index `k` of `(fn, c)` in `slots`. -/
def findDeclStateSlotIdx (slots : List DeclStateSlot) (fn : String) (c : Nat) : Option Nat :=
  let rec go : List DeclStateSlot → Nat → Option Nat
    | [], _ => none
    | s :: rest, k => if s.fieldName == fn && s.cellIdx == c then some k else go rest (k + 1)
  go slots 0

/-- Unit vector `e_k` of length `n`. -/
def unitVecInt (n k : Nat) : List Int :=
  (List.range n).map fun i => if i == k then 1 else 0

/-- Identity matrix `I_n`. -/
def idMatInt (n : Nat) : List (List Int) :=
  (List.range n).map fun i => unitVecInt n i

/-- Outer product `u v^T` (`u.length × v.length`). -/
def outerProdInt (u v : List Int) : List (List Int) :=
  u.map fun a => v.map fun b => a * b

/-- Lift an `n`-dimensional affine step `(M, d)` to an `(n+1)×(n+1)` homogeneous matrix `T`
    acting on `z = 1 :: x` via `T (1 :: x) = 1 :: (M x + d)`. -/
def liftAffineToMat (n : Nat) (M : List (List Int)) (d : List Int) : List (List Int) :=
  (1 :: List.replicate n 0) :: List.zipWith (fun b row => b :: row) d M

/-- Evaluate a static cell index (`lit c` or loop variable `var v` in `varEnv`, never shadowed by `initial_*`). -/
def evalStaticSlotIdx (sm : DeclSlotMap) (varEnv : List (String × Nat)) : DeclExpr → Option Nat
  | .lit c => if c < 2147483648 then some c else none
  | .var v =>
      if (sm.lookupInitialFieldConst v).isSome then none
      else (varEnv.find? (fun pr => pr.1 == v)).map Prod.snd
  | _ => none

/-- Extract a numeric literal `c` from `.lit c`. -/
def declExprLitNat : DeclExpr → Option Nat
  | .lit c => some c
  | _ => none

/-- Compile a pure-core affine `DeclExpr` into `(aff, absBnd)` with certified static overflow bound `absBnd ≤ 2^31 - 1`
    under the assumption `∀ k, |x[k]| ≤ boxB`. -/
def declExprToAff (slots : List DeclStateSlot) (sm : DeclSlotMap)
    (varEnv : List (String × Nat)) (boxB : Nat) : DeclExpr → Option (AffTerm × Nat)
  | .lit n =>
      if n ≤ 2147483647 then some ((zeroVecInt slots.length, (n : Int)), n) else none
  | .indexGet fn idxExpr =>
      match sm.lookupField fn, evalStaticSlotIdx sm varEnv idxExpr with
      | some fs, some c =>
          if c < fs.card && boxB ≤ 2147483647 then
            match findDeclStateSlotIdx slots fn c with
            | some k => some ((unitVecInt slots.length k, 0), boxB)
            | none => none
          else none
      | _, _ => none
  | .unop .neg a =>
      match declExprToAff slots sm varEnv boxB a with
      | some (aff, bA) =>
          if bA ≤ 2147483647 then some ((scaleVecInt (-1) aff.1, -aff.2), bA) else none
      | none => none
  | .binop .add a b =>
      match declExprToAff slots sm varEnv boxB a, declExprToAff slots sm varEnv boxB b with
      | some (affA, bA), some (affB, bB) =>
          if bA + bB ≤ 2147483647 then
            some ((addVecInt affA.1 affB.1, affA.2 + affB.2), bA + bB)
          else none
      | _, _ => none
  | .binop .sub a b =>
      match declExprToAff slots sm varEnv boxB a, declExprToAff slots sm varEnv boxB b with
      | some (affA, bA), some (affB, bB) =>
          if bA + bB ≤ 2147483647 then
            some ((addVecInt affA.1 (scaleVecInt (-1) affB.1), affA.2 - affB.2), bA + bB)
          else none
      | _, _ => none
  | .binop .mul a b =>
      match declExprLitNat a with
      | some c =>
          match declExprToAff slots sm varEnv boxB b with
          | some (affB, bB) =>
              if c ≤ 2147483647 && c * bB ≤ 2147483647 then
                some ((scaleVecInt (c : Int) affB.1, (c : Int) * affB.2), c * bB)
              else none
          | none => none
      | none =>
          match declExprLitNat b with
          | some c =>
              match declExprToAff slots sm varEnv boxB a with
              | some (affA, bA) =>
                  if c ≤ 2147483647 && bA * c ≤ 2147483647 then
                    some ((scaleVecInt (c : Int) affA.1, affA.2 * (c : Int)), bA * c)
                  else none
              | none => none
          | none => none
  | _ => none

/-- Compile a pure-core quadratic (degree ≤ 2) `DeclExpr` over `z = 1 :: x` (`dim = slots.length + 1`)
    into `(Q, absBnd)` with certified static overflow bound `absBnd ≤ 2^31 - 1` under `|x[k]| ≤ boxB`. -/
def declExprToQuad (slots : List DeclStateSlot) (sm : DeclSlotMap)
    (varEnv : List (String × Nat)) (boxB : Nat) : DeclExpr → Option (List (List Int) × Nat)
  | .binop .add a b =>
      match declExprToQuad slots sm varEnv boxB a, declExprToQuad slots sm varEnv boxB b with
      | some (qA, bA), some (qB, bB) =>
          if bA + bB ≤ 2147483647 then some (matAdd qA qB, bA + bB) else none
      | _, _ => none
  | .binop .sub a b =>
      match declExprToQuad slots sm varEnv boxB a, declExprToQuad slots sm varEnv boxB b with
      | some (qA, bA), some (qB, bB) =>
          if bA + bB ≤ 2147483647 then some (matSub qA qB, bA + bB) else none
      | _, _ => none
  | .unop .neg a =>
      match declExprToQuad slots sm varEnv boxB a with
      | some (qA, bA) =>
          if bA ≤ 2147483647 then some (matScale (-1) qA, bA) else none
      | none => none
  | .binop .mul a b =>
      match declExprToAff slots sm varEnv boxB a, declExprToAff slots sm varEnv boxB b with
      | some (affA, bA), some (affB, bB) =>
          if bA * bB ≤ 2147483647 then
            some (outerProdInt (affA.2 :: affA.1) (affB.2 :: affB.1), bA * bB)
          else none
      | _, _ => none
  | e =>
      match declExprToAff slots sm varEnv boxB e with
      | some (aff, bE) =>
          let e0 : List Int := 1 :: List.replicate slots.length 0
          some (outerProdInt e0 (aff.2 :: aff.1), bE)
      | none => none

/-- Structural fold summing pure-core affine terms over `i = cur .. cur + rem - 1`. -/
def sumAffLoop (slots : List DeclStateSlot) (sm : DeclSlotMap) (v : String) (boxB : Nat)
    (body : DeclExpr) : Nat → Nat → AffTerm × Nat → Option (AffTerm × Nat)
  | 0, _, acc => some acc
  | rem + 1, i, (accAff, accB) =>
      match declExprToAff slots sm [(v, i)] boxB body with
      | none => none
      | some (itemAff, itemB) =>
          if accB + itemB ≤ 2147483647 then
            sumAffLoop slots sm v boxB body rem (i + 1)
              ((addVecInt accAff.1 itemAff.1, accAff.2 + itemAff.2), accB + itemB)
          else none

/-- Compile one side of a Farkas `law` predicate: either a direct pure-core affine expr
    or a Dex-typed `reduce(+, 0, for v: Dom => body)` reduction over pure-core affine `body`. -/
def declLawSideToAff (slots : List DeclStateSlot) (sm : DeclSlotMap) (boxB : Nat) :
    DeclExpr → Option (AffTerm × Nat)
  | .soacReduce .add (.lit 0) (.forExpr v dom body)
  | .soacReduce .add (.lit 0) (.soacMap v dom body) =>
      if (sm.lookupInitialFieldConst v).isSome then none
      else
        match sm.domainCard dom with
        | some card =>
            if card < 2147483648 then
              sumAffLoop slots sm v boxB body card 0 ((zeroVecInt slots.length, 0), 0)
            else none
        | none => none
  | e => declExprToAff slots sm [] boxB e

/-- Structural fold summing pure-core quadratic Gram matrices over `i = cur .. cur + rem - 1`. -/
def sumQuadLoop (slots : List DeclStateSlot) (sm : DeclSlotMap) (v : String) (boxB : Nat)
    (body : DeclExpr) : Nat → Nat → List (List Int) × Nat → Option (List (List Int) × Nat)
  | 0, _, acc => some acc
  | rem + 1, i, (accQ, accB) =>
      match declExprToQuad slots sm [(v, i)] boxB body with
      | none => none
      | some (itemQ, itemB) =>
          if accB + itemB ≤ 2147483647 then
            sumQuadLoop slots sm v boxB body rem (i + 1) (matAdd accQ itemQ, accB + itemB)
          else none

/-- Compile the quadratic side of an SOS `law` predicate: either a direct pure-core quadratic expr
    or a Dex-typed `reduce(+, 0, for v: Dom => body)` reduction over pure-core quadratic `body`. -/
def declLawSideToQuad (slots : List DeclStateSlot) (sm : DeclSlotMap) (boxB : Nat) :
    DeclExpr → Option (List (List Int) × Nat)
  | .soacReduce .add (.lit 0) (.forExpr v dom body)
  | .soacReduce .add (.lit 0) (.soacMap v dom body) =>
      if (sm.lookupInitialFieldConst v).isSome then none
      else
        match sm.domainCard dom with
        | some card =>
            if card < 2147483648 then
              let d := slots.length + 1
              sumQuadLoop slots sm v boxB body card 0 (List.replicate d (zeroVecInt d), 0)
            else none
        | none => none
  | e => declExprToQuad slots sm [] boxB e

/-- Replace element `k` of a list with `v`. -/
def listSetAt {α : Type} : List α → Nat → α → List α
  | [], _, _ => []
  | _ :: xs, 0, v => v :: xs
  | x :: xs, k + 1, v => x :: listSetAt xs k v

/-- Maximum element of a `List Nat`. -/
def listMaxNat (xs : List Nat) : Nat :=
  xs.foldl max 0

/-- Structural loop helper for `stepAffineStmts` (100% kernel-reducible, zero `WellFounded.fix`). -/
def stepAffineLoop (stepBody : Nat → List (List Int) × List Int × List Nat →
    Option (List (List Int) × List Int × List Nat)) :
    Nat → Nat → List (List Int) × List Int × List Nat → Option (List (List Int) × List Int × List Nat)
  | 0, _, cur => some cur
  | rem + 1, i, cur =>
      match stepBody i cur with
      | none => none
      | some cur' => stepAffineLoop stepBody rem (i + 1) cur'

/-- Abstractly execute a list of affine `DynStmt`s (`shear f[i] += aff` and `for i: Dom`)
    updating `(M, d, curBnds)` and verifying every intermediate value stays in `[-2^31+1, 2^31-1]`. -/
def stepAffineStmts (slots : List DeclStateSlot) (sm : DeclSlotMap) :
    Nat → List (String × Nat) → List DynStmt →
    List (List Int) × List Int × List Nat → Option (List (List Int) × List Int × List Nat)
  | 0, _, _, _ => none
  | _ + 1, _, [], st => some st
  | f + 1, varEnv, stmt :: rest, (M, d, bnds) =>
      match stmt with
      | .shear (.fieldT fn idxVar) .addEq rhs =>
          let maxB := listMaxNat bnds
          match sm.lookupField fn, evalStaticSlotIdx sm varEnv (.var idxVar), declExprToAff slots sm varEnv maxB rhs with
          | some fs, some c, some (affRhs, bRhs) =>
              if c < fs.card then
                match findDeclStateSlotIdx slots fn c with
                | some k =>
                    let oldB := bnds.getD k 0
                    if oldB + bRhs ≤ 2147483647 then
                      let n := slots.length
                      let rowK := M.getD k (zeroVecInt n)
                      let pb := pullbackAff n M d affRhs
                      let newRowK := addVecInt rowK pb.1
                      let newBiasK := d.getD k 0 + pb.2
                      let M' := listSetAt M k newRowK
                      let d' := listSetAt d k newBiasK
                      let bnds' := listSetAt bnds k (oldB + bRhs)
                      stepAffineStmts slots sm f varEnv rest (M', d', bnds')
                    else none
                | none => none
              else none
          | _, _, _ => none
      | .forEach v dom body =>
          if (sm.lookupInitialFieldConst v).isSome || varEnv.any (fun pr => pr.1 == v) then none
          else
            match sm.domainCard dom with
            | none => none
            | some card =>
                if card < 2147483648 then
                  match stepAffineLoop (fun i cur => stepAffineStmts slots sm f ((v, i) :: varEnv) body cur) card 0 (M, d, bnds) with
                  | none => none
                  | some st' => stepAffineStmts slots sm f varEnv rest st'
                else none
      | _ => none

/-- Check that a clock name is an unconditional `@1x` clock (`evalDeclClockCond = some 1`). -/
def isUncond1xClock (sm : DeclSlotMap) (clkName : String) : Bool :=
  match sm.lookupClock clkName with
  | some info => decide (info.rate = .rate1x)
  | none => false

/-- Extract the exact one-tick affine state transition `(M, d)` of `p` under box bound `boxB`,
    failing closed if any `dynamics` block is non-`@1x`, uses `prev`, or executes non-affine / overflowing ops. -/
def extractDeclAffineStep (p : DeclProg) (sm : DeclSlotMap) (boxB : Nat) :
    Option (List (List Int) × List Int) :=
  let slots := declStateSlots sm
  if slots.isEmpty || !allFieldsIsolated sm || !(boxB ≤ 2147483647) then none
  else
    let n := slots.length
    let initSt : List (List Int) × List Int × List Nat :=
      (idMatInt n, zeroVecInt n, List.replicate n boxB)
    let rec goItems : List WorldItem → List (List Int) × List Int × List Nat →
        Option (List (List Int) × List Int × List Nat)
      | [], st => some st
      | it :: rest, st =>
          match it with
          | .dynamicsDecl d =>
              if !isUncond1xClock sm d.clk || dynStmtsNeedsSnapshot d.body then none
              else
                match stepAffineStmts slots sm 64 [] d.body st with
                | none => none
                | some st' => goItems rest st'
          | _ => goItems rest st
    (goItems p.items initSt).map fun st => (st.1, st.2.1)

/-- Check that a single invariant `inv` implies `-B ≤ x[k]` (`c * x[k] + b ≥ 0`, `c > 0`, `b ≤ c * B`). -/
def isCoordLowerBoundAff (dim k B : Nat) (inv : AffTerm) : Bool :=
  decide (inv.1.length = dim) &&
  let ck := inv.1.getD k 0
  decide (0 < ck) &&
  (List.range dim).all (fun j => if j == k then true else decide (inv.1.getD j 0 = 0)) &&
  decide (inv.2 ≤ ck * (B : Int))

/-- Check that a single invariant `inv` implies `x[k] ≤ B` (`-c * x[k] + b ≥ 0`, `c > 0`, `b ≤ c * B`). -/
def isCoordUpperBoundAff (dim k B : Nat) (inv : AffTerm) : Bool :=
  decide (inv.1.length = dim) &&
  let ck := inv.1.getD k 0
  decide (ck < 0) &&
  (List.range dim).all (fun j => if j == k then true else decide (inv.1.getD j 0 = 0)) &&
  decide (inv.2 ≤ (-ck) * (B : Int))

/-- Check that `invs` implies the box bound `∀ k < dim, -B ≤ x[k] ≤ B`. -/
def checkFarkasBoxBound (dim : Nat) (invs : List AffTerm) (B : Nat) : Bool :=
  (List.range dim).all fun k =>
    invs.any (isCoordLowerBoundAff dim k B) &&
    invs.any (isCoordUpperBoundAff dim k B)

/-- Infer a candidate box bound `B` directly from `FarkasInductiveCert.invs`. -/
def farkasInferBoxBound (c : FarkasInductiveCert) : Nat :=
  c.invs.foldl (fun acc inv => max acc inv.2.natAbs) 0

/-- Check that a law expression matches an affine target `law : AffTerm` under box bound `boxB`
    (with certified overflow freedom so `evalDeclExprFull` returns `1` iff `evalAff law x ≥ 0`). -/
def lawExprMatchesAff (slots : List DeclStateSlot) (sm : DeclSlotMap) (boxB : Nat)
    (e : DeclExpr) (law : AffTerm) : Bool :=
  match e with
  | .binop .le a b =>
      match declLawSideToAff slots sm boxB a, declLawSideToAff slots sm boxB b with
      | some (affA, _), some (affB, _) =>
          decide (law == (addVecInt affB.1 (scaleVecInt (-1) affA.1), affB.2 - affA.2))
      | _, _ => false
  | .binop .ge a b =>
      match declLawSideToAff slots sm boxB a, declLawSideToAff slots sm boxB b with
      | some (affA, _), some (affB, _) =>
          decide (law == (addVecInt affA.1 (scaleVecInt (-1) affB.1), affA.2 - affB.2))
      | _, _ => false
  | .binop .lt a b =>
      match declLawSideToAff slots sm boxB a, declLawSideToAff slots sm boxB b with
      | some (affA, _), some (affB, _) =>
          decide (law == (addVecInt affB.1 (scaleVecInt (-1) affA.1), affB.2 - affA.2 - 1))
      | _, _ => false
  | .binop .gt a b =>
      match declLawSideToAff slots sm boxB a, declLawSideToAff slots sm boxB b with
      | some (affA, _), some (affB, _) =>
          decide (law == (addVecInt affA.1 (scaleVecInt (-1) affB.1), affA.2 - affB.2 - 1))
      | _, _ => false
  | _ => false

/-- Check that `FarkasInductiveCert` `fc` is genuinely bound to `DeclProg` `p` and `lawName`:
    1. `checkDeclProg p`, unique `lawName`, valid layout `(L, sm)`,
    2. `fc.invs` certifies a finite box bound `B ≤ 2^31 - 1` (`checkFarkasBoxBound`),
    3. `p`'s actual `dynamics` extract to `(fc.stepMat, fc.stepBias)` with zero overflow under `B`,
    4. `p`'s actual field initializers equal `fc.initState`, AND
    5. `lawName`'s AST predicate equals `fc.law` with zero overflow under `B`! -/
def checkDeclMatchesFarkas (p : DeclProg) (lawName : String) (fc : FarkasInductiveCert) : Bool :=
  if !checkDeclProg p || !hasUniqueLawName p lawName then false
  else
    match layoutOfDecl p with
    | none => false
    | some (_, sm) =>
        let slots := declStateSlots sm
        let B := farkasInferBoxBound fc
        decide (fc.dim = slots.length) &&
        decide (0 < slots.length) &&
        decide (B ≤ 2147483647) &&
        checkFarkasBoxBound fc.dim fc.invs B &&
        decide (declInitStateVec sm == fc.initState) &&
        (match extractDeclAffineStep p sm B with
         | some (M, d) => decide (M == fc.stepMat && d == fc.stepBias)
         | none => false) &&
        p.items.any (fun it =>
          match it with
          | .lawDecl ld => ld.name == lawName && lawExprMatchesAff slots sm B ld.expr fc.law
          | _ => false)

/-- Check that a `(n+1)×(n+1)` matrix `P` is symmetric, decoupled from coordinate `0`,
    and strictly diagonally dominant (`P[i][i] - ∑_{j≠i, j≥1} |P[i][j]| ≥ 1`) on `1..n`,
    guaranteeing `quadForm P (1 :: x) ≥ ∑_k x[k]^2`. -/
def checkSosDiagDom (dim : Nat) (P : List (List Int)) : Bool :=
  decide (2 ≤ dim) &&
  isRectMat dim dim P &&
  decide (0 ≤ (P.getD 0 []).getD 0 0) &&
  (List.range dim).all (fun i =>
    (List.range dim).all fun j =>
      decide ((P.getD i []).getD j 0 = (P.getD j []).getD i 0)) &&
  (List.range (dim - 1)).all (fun k =>
    let idx := k + 1
    decide ((P.getD 0 []).getD idx 0 = 0) &&
    decide ((P.getD idx []).getD 0 0 = 0) &&
    let row := P.getD idx []
    let diag := row.getD idx 0
    let offSum := ((List.range (dim - 1)).map fun j =>
      let jdx := j + 1
      if jdx == idx then (0 : Int) else Int.ofNat (row.getD jdx 0).natAbs).foldl (· + ·) 0
    decide (1 ≤ diag - offSum))

/-- Infer a certified coordinate box bound `B` from `SosLyapunovCert` (`boundV ≤ B^2`). -/
def sosInferBoxBound (c : SosLyapunovCert) : Nat :=
  if c.boundV ≤ 0 then 0 else Nat.sqrt c.boundV.toNat + 1

/-- Check that a law expression `e <= boundL` (or `boundL >= e`) matches quadratic matrix `Q`
    (via exact symmetrized Gram identity `Q + Q^T = Qe + Qe^T`) under box bound `boxB`. -/
def lawExprMatchesQuad (slots : List DeclStateSlot) (sm : DeclSlotMap) (boxB : Nat)
    (e : DeclExpr) (Q : List (List Int)) (boundL : Int) : Bool :=
  let dim := slots.length + 1
  match e with
  | .binop .le lhs (.lit c) =>
      if c ≤ 2147483647 && boundL == (c : Int) then
        match declLawSideToQuad slots sm boxB lhs with
        | some (Qe, _) =>
            decide (matAdd Q (matTranspose dim Q) == matAdd Qe (matTranspose dim Qe))
        | none => false
      else false
  | .binop .ge (.lit c) rhs =>
      if c ≤ 2147483647 && boundL == (c : Int) then
        match declLawSideToQuad slots sm boxB rhs with
        | some (Qe, _) =>
            decide (matAdd Q (matTranspose dim Q) == matAdd Qe (matTranspose dim Qe))
        | none => false
      else false
  | _ => false

/-- Check that `SosLyapunovCert` `sc` is genuinely bound to `DeclProg` `p` and `lawName`:
    1. `checkDeclProg p`, unique `lawName`, valid layout `(L, sm)`,
    2. `sc.P` is symmetric diagonally dominant (`checkSosDiagDom`), certifying box bound `B ≤ 2^31 - 1`,
    3. `p`'s actual `dynamics` extract to `(M, d)` with `liftAffineToMat n M d == sc.T` and zero overflow under `B`,
    4. `1 :: declInitStateVec sm == sc.z0`, AND
    5. `lawName`'s AST predicate equals `quadForm sc.Q z ≤ sc.boundL` with zero overflow under `B`! -/
def checkDeclMatchesSos (p : DeclProg) (lawName : String) (sc : SosLyapunovCert) : Bool :=
  if !checkDeclProg p || !hasUniqueLawName p lawName then false
  else
    match layoutOfDecl p with
    | none => false
    | some (_, sm) =>
        let slots := declStateSlots sm
        let n := slots.length
        let B := sosInferBoxBound sc
        decide (sc.dim = n + 1) &&
        decide (0 < n) &&
        decide (0 ≤ sc.boundV) &&
        decide (B ≤ 2147483647) &&
        checkSosDiagDom sc.dim sc.P &&
        decide (1 :: declInitStateVec sm == sc.z0) &&
        (match extractDeclAffineStep p sm B with
         | some (M, d) => decide (liftAffineToMat n M d == sc.T)
         | none => false) &&
        p.items.any (fun it =>
          match it with
          | .lawDecl ld => ld.name == lawName && lawExprMatchesQuad slots sm B ld.expr sc.Q sc.boundL
          | _ => false)

/-! ### Exact Semantics Lemmas for Section 4d -/

private def memHasStateVec (sm : DeclSlotMap) (m : Mem) (x : List Int) : Prop :=
  let slots := declStateSlots sm
  x.length = slots.length ∧
  ∀ k (hk : k < slots.length),
    let s := slots[k]
    let v := x.getD k 0
    (-2147483648 ≤ v ∧ v ≤ 2147483647) ∧
    declReadI32 m .state s.byteOff = some (i32Bv v)

private theorem evalBinop_i32_add_exact (a b : Int)
    (ha : -2147483648 ≤ a ∧ a ≤ 2147483647)
    (hb : -2147483648 ≤ b ∧ b ≤ 2147483647)
    (hab : -2147483648 ≤ a + b ∧ a + b ≤ 2147483647) :
    (evalBinop .i32 .add (i32Bv a) (i32Bv b)).1 = i32Bv (a + b) := by
  have h1 := (clampPack_32_true_exact a ha.1 ha.2).1
  have h2 := (clampPack_32_true_exact b hb.1 hb.2).1
  simp only [evalBinop, satAdd, Ty.scalarWidth, Ty.isScalar, Ty.isSigned, h1, h2]; rfl

private theorem evalBinop_i32_sub_exact (a b : Int)
    (ha : -2147483648 ≤ a ∧ a ≤ 2147483647)
    (hb : -2147483648 ≤ b ∧ b ≤ 2147483647)
    (hab : -2147483648 ≤ a - b ∧ a - b ≤ 2147483647) :
    (evalBinop .i32 .sub (i32Bv a) (i32Bv b)).1 = i32Bv (a - b) := by
  have h1 := (clampPack_32_true_exact a ha.1 ha.2).1
  have h2 := (clampPack_32_true_exact b hb.1 hb.2).1
  simp only [evalBinop, satSub, Ty.scalarWidth, Ty.isScalar, Ty.isSigned, h1, h2]; rfl

private theorem evalBinop_i32_mul_exact (a b : Int)
    (ha : -2147483648 ≤ a ∧ a ≤ 2147483647)
    (hb : -2147483648 ≤ b ∧ b ≤ 2147483647)
    (hab : -2147483648 ≤ a * b ∧ a * b ≤ 2147483647) :
    (evalBinop .i32 .mul (i32Bv a) (i32Bv b)).1 = i32Bv (a * b) := by
  have h1 := (clampPack_32_true_exact a ha.1 ha.2).1
  have h2 := (clampPack_32_true_exact b hb.1 hb.2).1
  simp only [evalBinop, fixMul, Ty.scalarWidth, Ty.isScalar, Ty.isSigned, Ty.fracBits, h1, h2]
  show BitVec.ofNat 128 (clampPack 32 true (a * b / 1)).toNat = i32Bv (a * b)
  rw [Int.ediv_one]; rfl

private theorem evalUnop_i32_neg_exact (a : Int)
    (ha : -2147483647 ≤ a ∧ a ≤ 2147483647) :
    (evalUnop .i32 .neg (i32Bv a)).1 = i32Bv (-a) := by
  have h1 := (clampPack_32_true_exact a (by omega) ha.2).1
  have h0 : Val.toIntOf .i32 0 = 0 := by decide
  simp only [evalUnop, satSub, Ty.scalarWidth, Ty.isScalar, Ty.isSigned, h0, h1]
  show BitVec.ofNat 128 (clampPack 32 true (0 - a)).toNat = i32Bv (-a)
  rw [Int.zero_sub]; rfl

private theorem evalBinop_i32_cmp_exact (a b : Int)
    (ha : -2147483648 ≤ a ∧ a ≤ 2147483647)
    (hb : -2147483648 ≤ b ∧ b ≤ 2147483647) :
    (evalBinop .i32 .le (i32Bv a) (i32Bv b)).1 = (if a ≤ b then 1 else 0) ∧
    (evalBinop .i32 .ge (i32Bv a) (i32Bv b)).1 = (if a ≥ b then 1 else 0) ∧
    (evalBinop .i32 .lt (i32Bv a) (i32Bv b)).1 = (if a < b then 1 else 0) ∧
    (evalBinop .i32 .gt (i32Bv a) (i32Bv b)).1 = (if a > b then 1 else 0) := by
  have h1 := (clampPack_32_true_exact a ha.1 ha.2).1
  have h2 := (clampPack_32_true_exact b hb.1 hb.2).1
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold evalBinop; rw [h1, h2]
  · unfold evalBinop; rw [h1, h2]
  · unfold evalBinop; rw [h1, h2]
  · unfold evalBinop; rw [h1, h2]

private theorem dotIntList_zeroVecInt (n : Nat) (x : List Int) :
    dotIntList (zeroVecInt n) x = 0 := by
  induction n generalizing x with
  | zero => simp [zeroVecInt, dotIntList]
  | succ k ih =>
      cases x with
      | nil => simp [zeroVecInt, List.replicate_succ, dotIntList]
      | cons y ys =>
          simp only [zeroVecInt, List.replicate_succ, dotIntList, Int.zero_mul, Int.zero_add]
          exact ih ys

private theorem dotIntList_unitVecInt (n k : Nat) (x : List Int) (hk : k < n) (hx : x.length = n) :
    dotIntList (unitVecInt n k) x = x.getD k 0 := by
  have hlen : (unitVecInt n k).length = n := by simp [unitVecInt]
  rw [dotIntList_eq_sum_range _ x (by omega), hlen]
  have hsplit : ∀ (m : Nat), m ≤ n →
      ((List.range m).map (fun i => (unitVecInt n k).getD i 0 * x.getD i 0)).foldl (· + ·) 0 =
      if k < m then x.getD k 0 else 0 := by
    intro m
    induction m with
    | zero => intro _; simp
    | succ r ih =>
        intro hr
        rw [List.range_succ, List.map_append, List.map_singleton, List.foldl_append, List.foldl_cons, List.foldl_nil]
        rw [ih (by omega)]
        have hrLt : r < (unitVecInt n k).length := by omega
        have hu : (unitVecInt n k).getD r 0 = if r == k then 1 else 0 := by
          rw [list_getD_eq_getElem_of_lt _ r 0 hrLt]
          simp [unitVecInt]
        rw [hu]
        by_cases hrk : r = k
        · subst hrk; simp
        · have hne : (r == k) = false := beq_false_of_ne hrk
          simp only [hne, Bool.false_eq_true, ↓reduceIte, Int.zero_mul, Int.add_zero]
          by_cases hkr : k < r
          · have : k < r + 1 := by omega
            simp [hkr, this]
          · have : ¬ k < r + 1 := by omega
            simp [hkr, this]
  simpa [hk] using hsplit n (Nat.le_refl n)

private theorem findDeclStateSlotIdx_spec (slots : List DeclStateSlot) (fn : String) (c k : Nat)
    (hf : findDeclStateSlotIdx slots fn c = some k) :
    ∃ (hk : k < slots.length), (slots[k]'hk).fieldName = fn ∧ (slots[k]'hk).cellIdx = c := by
  unfold findDeclStateSlotIdx at hf
  have hgo : ∀ (xs : List DeclStateSlot) (off : Nat),
      findDeclStateSlotIdx.go fn c xs off = some k →
      off ≤ k ∧ ∃ (hk : k - off < xs.length), (xs[k - off]'hk).fieldName = fn ∧ (xs[k - off]'hk).cellIdx = c := by
    intro xs
    induction xs with
    | nil => intro off h; simp [findDeclStateSlotIdx.go] at h
    | cons s rest ih =>
        intro off h
        unfold findDeclStateSlotIdx.go at h
        split at h
        · rename_i hc
          simp only [Option.some.injEq] at h; subst h
          simp only [Bool.and_eq_true, beq_iff_eq] at hc
          exact ⟨Nat.le_refl _, by simp, by simpa [Nat.sub_self] using hc.1, by simpa [Nat.sub_self] using hc.2⟩
        · rcases ih (off + 1) h with ⟨hle, hk, hf1, hc1⟩
          refine ⟨by omega, by simp; omega, ?_, ?_⟩
          · have hsub : k - off = (k - (off + 1)) + 1 := by omega
            simpa [hsub] using hf1
          · have hsub : k - off = (k - (off + 1)) + 1 := by omega
            simpa [hsub] using hc1
  rcases hgo slots 0 hf with ⟨_, hk, h1, h2⟩
  simpa using ⟨hk, h1, h2⟩

private theorem lookupField_of_listStrNoDup (fs : FieldSlot) :
    ∀ (xs : List FieldSlot), listStrNoDup (xs.map FieldSlot.name) = true → fs ∈ xs →
      xs.find? (fun f => f.name == fs.name) = some fs
  | [], _, hmem => by cases hmem
  | f :: rest, hnd, hmem => by
      simp only [List.map_cons, listStrNoDup, Bool.and_eq_true, Bool.not_eq_true'] at hnd
      rcases List.mem_cons.mp hmem with rfl | hrest
      · simp
      · have hne : (f.name == fs.name) = false := by
          cases hb : (f.name == fs.name) with
          | false => rfl
          | true =>
              exfalso
              have hmemN : fs.name ∈ rest.map FieldSlot.name := List.mem_map.mpr ⟨fs, hrest, rfl⟩
              have hany : (rest.map FieldSlot.name).any (fun b => f.name == b) = true :=
                List.any_eq_true.mpr ⟨fs.name, hmemN, hb⟩
              rw [hany] at hnd; simp at hnd
        simp only [List.find?_cons, hne]
        exact lookupField_of_listStrNoDup fs rest hnd.2 hrest

private theorem declStateSlot_lookupField (sm : DeclSlotMap) (hiso : allFieldsIsolated sm = true)
    (k : Nat) (hk : k < (declStateSlots sm).length) :
    let s := (declStateSlots sm)[k]'hk
    ∃ fs, sm.lookupField s.fieldName = some fs ∧
      fs ∈ sm.fields ∧
      s.cellIdx < fs.card ∧
      s.byteOff = fs.off + 4 * s.cellIdx ∧
      s.initVal = fs.initVal ∧
      4 ≤ s.byteOff ∧ s.byteOff + 4 ≤ 2147483648 := by
  have hiso0 := hiso
  simp only [allFieldsIsolated, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hiso0
  have hmem : (declStateSlots sm)[k]'hk ∈ declStateSlots sm := List.getElem_mem hk
  have hmem' : (declStateSlots sm)[k]'hk ∈ sm.fields.flatMap (fun fs => (List.range fs.card).map (fun c =>
      { fieldName := fs.name, cellIdx := c, byteOff := fs.off + 4 * c, initVal := fs.initVal : DeclStateSlot })) := hmem
  rcases List.mem_flatMap.mp hmem' with ⟨fs, hfsMem, hcMem⟩
  rcases List.mem_map.mp hcMem with ⟨c, hcRange, heq⟩
  have hcLt : c < fs.card := List.mem_range.mp hcRange
  have hfl := lookupField_of_listStrNoDup fs sm.fields hiso0.1.1 hfsMem
  have hfsIso := (hiso0.1.2 fs hfsMem).1.1
  simp only [fieldSlotIsolated, Bool.and_eq_true, decide_eq_true_eq] at hfsIso
  have hge4 : 4 ≤ fs.off := hfsIso.1.1.1.1.1.1.2
  have hlt : fs.off + 4 * fs.card < 2147483648 := hfsIso.1.1.1.1.2
  refine ⟨fs, ?_, hfsMem, ?_, ?_, ?_, ?_, ?_⟩
  · rw [← heq]; exact hfl
  · rw [← heq]; exact hcLt
  · rw [← heq]
  · rw [← heq]
  · rw [← heq]; dsimp only; omega
  · rw [← heq]; dsimp only; omega

private theorem declStateSlots_disjoint (sm : DeclSlotMap) (hiso : allFieldsIsolated sm = true)
    (k1 k2 : Nat) (hk1 : k1 < (declStateSlots sm).length) (hk2 : k2 < (declStateSlots sm).length)
    (hne : k1 ≠ k2) :
    let s1 := (declStateSlots sm)[k1]'hk1
    let s2 := (declStateSlots sm)[k2]'hk2
    s1.byteOff + 4 ≤ s2.byteOff ∨ s2.byteOff + 4 ≤ s1.byteOff := by
  simp only [allFieldsIsolated, Bool.and_eq_true, List.all_eq_true] at hiso
  have h1 := hiso.2 k1 (List.mem_range.mpr hk1) k2 (List.mem_range.mpr hk2)
  have hbeq : (k1 == k2) = false := beq_false_of_ne hne
  simp only [hbeq, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h1
  rw [list_getD_eq_getElem_of_lt _ k1 _ hk1, list_getD_eq_getElem_of_lt _ k2 _ hk2] at h1
  exact h1

private theorem declExprToAff_pure (slots : List DeclStateSlot) (sm : DeclSlotMap)
    (varEnv : List (String × Nat)) (boxB : Nat) :
    ∀ (e : DeclExpr) (r : AffTerm × Nat),
      declExprToAff slots sm varEnv boxB e = some r → declExprIsPureCore sm e = true
  | .lit _, _, _ => rfl
  | .indexGet f ix, _, hr => by
      unfold declExprToAff at hr
      cases hf : sm.lookupField f with
      | none => simp [hf] at hr
      | some fs =>
          rw [hf] at hr
          cases hi : evalStaticSlotIdx sm varEnv ix with
          | none => simp [hi] at hr
          | some _ =>
              simp only [declExprIsPureCore, hf, Option.isSome_some, Bool.true_and]
              cases ix <;> simp [evalStaticSlotIdx] at hi <;> rfl
  | .unop op a, _, hr => by
      cases op <;> simp [declExprToAff] at hr
      cases ha : declExprToAff slots sm varEnv boxB a with
      | none => simp [ha] at hr
      | some ra => exact declExprToAff_pure slots sm varEnv boxB a ra ha
  | .binop op a b, _, hr => by
      cases op with
      | add =>
          unfold declExprToAff at hr
          cases ha : declExprToAff slots sm varEnv boxB a with
          | none => simp [ha] at hr
          | some ra =>
              cases hb : declExprToAff slots sm varEnv boxB b with
              | none => simp [ha, hb] at hr
              | some rb =>
                  simp [declExprIsPureCore, declExprToAff_pure slots sm varEnv boxB a ra ha,
                    declExprToAff_pure slots sm varEnv boxB b rb hb]
      | sub =>
          unfold declExprToAff at hr
          cases ha : declExprToAff slots sm varEnv boxB a with
          | none => simp [ha] at hr
          | some ra =>
              cases hb : declExprToAff slots sm varEnv boxB b with
              | none => simp [ha, hb] at hr
              | some rb =>
                  simp [declExprIsPureCore, declExprToAff_pure slots sm varEnv boxB a ra ha,
                    declExprToAff_pure slots sm varEnv boxB b rb hb]
      | mul =>
          unfold declExprToAff at hr
          cases hla : declExprLitNat a with
          | some c =>
              have haLit : a = .lit c := by cases a <;> simp [declExprLitNat] at hla; rw [hla]
              rw [hla] at hr; dsimp only at hr
              cases hb : declExprToAff slots sm varEnv boxB b with
              | none => simp [hb] at hr
              | some rb => simp [haLit, declExprIsPureCore, declExprToAff_pure slots sm varEnv boxB b rb hb]
          | none =>
              rw [hla] at hr; dsimp only at hr
              cases hlb : declExprLitNat b with
              | none => simp [hlb] at hr
              | some c =>
                  have hbLit : b = .lit c := by cases b <;> simp [declExprLitNat] at hlb; rw [hlb]
                  rw [hlb] at hr; dsimp only at hr
                  cases ha : declExprToAff slots sm varEnv boxB a with
                  | none => simp [ha] at hr
                  | some ra => simp [hbLit, declExprIsPureCore, declExprToAff_pure slots sm varEnv boxB a ra ha]
      | _ => unfold declExprToAff at hr; simp at hr
  | .boolLit _, _, hr | .strLit _, _, hr | .var _, _, hr | .vec3Lit _ _ _, _, hr
  | .entityField _ _ _, _, hr | .fieldGet _ _, _, hr | .sliceAll _ _, _, hr
  | .letE _ _ _, _, hr | .ifE _ _ _, _, hr | .matchE _ _, _, hr | .repeatE _ _ _ _, _, hr
  | .foldE _ _ _ _ _, _, hr | .forExpr _ _ _, _, hr | .soacMap _ _ _, _, hr
  | .soacReduce _ _ _, _, hr | .soacScan _ _ _, _, hr | .soacScatter _ _ _ _, _, hr
  | .call _ _, _, hr => by simp [declExprToAff] at hr

private theorem declExprToAff_sound (p : DeclProg) (sm : DeclSlotMap) (hiso : allFieldsIsolated sm = true)
    (varEnv : List (String × Nat)) (boxB : Nat) :
    ∀ (e : DeclExpr) (aff : AffTerm) (absBnd : Nat),
      declExprToAff (declStateSlots sm) sm varEnv boxB e = some (aff, absBnd) →
      ∀ (env : Env) (m : Mem) (x : List Int),
        memHasStateVec sm m x →
        (∀ k < (declStateSlots sm).length, -(boxB : Int) ≤ x.getD k 0 ∧ x.getD k 0 ≤ (boxB : Int)) →
        (∀ v idx, (varEnv.find? (fun pr => pr.1 == v)).map Prod.snd = some idx →
          envLookup env v = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 idx)))) →
        ∀ (fuel : Nat), 1 ≤ fuel →
          aff.1.length = (declStateSlots sm).length ∧
          absBnd ≤ 2147483647 ∧
          (-(absBnd : Int) ≤ evalAff aff x ∧ evalAff aff x ≤ (absBnd : Int)) ∧
          evalDeclExprFull p sm fuel false env m e = some (i32Bv (evalAff aff x))
  | .lit n, aff, absBnd, hcomp, env, m, x, hmem, _, _, fuel, hfuel => by
      unfold declExprToAff at hcomp
      split at hcomp
      · rename_i hle
        simp only [Option.some.injEq, Prod.mk.injEq] at hcomp
        rcases hcomp with ⟨rfl, rfl⟩
        obtain ⟨f0, rfl⟩ : ∃ f0, fuel = f0 + 1 := ⟨fuel - 1, by omega⟩
        have hev : evalAff (zeroVecInt (declStateSlots sm).length, (n : Int)) x = (n : Int) := by
          unfold evalAff; rw [dotIntList_zeroVecInt]; omega
        refine ⟨by simp [zeroVecInt], hle, by rw [hev]; omega, ?_⟩
        rw [hev]
        simp only [evalDeclExprFull, declExprIsPureCore, ↓reduceIte, evalDeclExpr, Option.some.injEq]
        rw [i32Bv_of_nonneg n (by omega)]
        apply BitVec.eq_of_toNat_eq
        simp only [Val.maskToWidth, BitVec.toNat_ofNat]
        rw [Nat.mod_eq_of_lt (by omega : n < 2 ^ 128), Nat.mod_eq_of_lt (by omega : n < 2 ^ 32),
            Nat.mod_eq_of_lt (by omega : n < 2 ^ 128)]
      · simp at hcomp
  | .indexGet fn idxExpr, aff, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel => by
      unfold declExprToAff at hcomp
      cases hfs : sm.lookupField fn with
      | none => simp [hfs] at hcomp
      | some fs =>
          rw [hfs] at hcomp
          cases hidx : evalStaticSlotIdx sm varEnv idxExpr with
          | none => simp [hidx] at hcomp
          | some c =>
              rw [hidx] at hcomp; dsimp only at hcomp
              split at hcomp
              · rename_i hcb
                simp only [Bool.and_eq_true, decide_eq_true_eq] at hcb
                cases hfk : findDeclStateSlotIdx (declStateSlots sm) fn c with
                | none => simp [hfk] at hcomp
                | some k =>
                    rw [hfk] at hcomp; simp only [Option.some.injEq, Prod.mk.injEq] at hcomp
                    rcases hcomp with ⟨rfl, rfl⟩
                    rcases findDeclStateSlotIdx_spec _ fn c k hfk with ⟨hk, hfn, hci⟩
                    rcases declStateSlot_lookupField sm hiso k hk with ⟨fs2, hfs2, _, _, hbo, _, _, _⟩
                    rw [hfn, hfs] at hfs2; injection hfs2 with hfsEq; subst hfsEq
                    have hisoF : fieldSlotIsolated sm fs = true := by
                      simp only [allFieldsIsolated, Bool.and_eq_true, List.all_eq_true] at hiso
                      exact (hiso.1.2 fs (lookupField_mem hfs).1).1.1
                    simp only [fieldSlotIsolated, Bool.and_eq_true, decide_eq_true_eq] at hisoF
                    have hpos : 0 < fs.card := hisoF.1.1.1.1.1.1.1
                    have hbd : fs.off + 4 * fs.card < 2147483648 := hisoF.1.1.1.1.2
                    obtain ⟨f0, rfl⟩ : ∃ f0, fuel = f0 + 1 := ⟨fuel - 1, by omega⟩
                    have hval : evalAff (unitVecInt (declStateSlots sm).length k, 0) x = x.getD k 0 := by
                      unfold evalAff; rw [dotIntList_unitVecInt _ k x hk hmem.1]; omega
                    have hidxPure : declExprIsPureCore sm idxExpr = true ∧
                        evalDeclExpr sm env m false idxExpr = some (Val.maskToWidth 32 (BitVec.ofNat 128 c)) ∧
                        c < 2147483648 := by
                      cases idxExpr with
                      | lit cn =>
                          simp only [evalStaticSlotIdx] at hidx
                          split at hidx
                          · rename_i hlt; simp only [Option.some.injEq] at hidx; subst hidx
                            exact ⟨rfl, rfl, hlt⟩
                          · simp at hidx
                      | var v =>
                          simp only [evalStaticSlotIdx] at hidx
                          split at hidx
                          · simp at hidx
                          · rename_i hni
                            have hnone : sm.lookupInitialFieldConst v = none := by
                              cases hb : sm.lookupInitialFieldConst v with
                              | none => rfl | some _ => simp [hb] at hni
                            have hlu := henv v c hidx
                            refine ⟨rfl, ?_, by omega⟩
                            simp [evalDeclExpr, hnone, hlu, scalarOf]
                      | _ => simp [evalStaticSlotIdx] at hidx
                    have hoff : (declElemByteOff fs.off fs.card (Val.maskToWidth 32 (BitVec.ofNat 128 c))).toNat = fs.off + 4 * c :=
                      declElemByteOff_of_lt fs.off fs.card c hpos hbd hcb.1
                    have hread := (hmem.2 k hk).2
                    rw [hbo, hci] at hread
                    refine ⟨by simp [unitVecInt], hcb.2, by rw [hval]; exact hbox k hk, ?_⟩
                    rw [hval]
                    unfold evalDeclExprFull
                    have hpure : declExprIsPureCore sm (.indexGet fn idxExpr) = true := by
                      simp [declExprIsPureCore, hfs, hidxPure.1]
                    rw [hpure]; simp only [↓reduceIte, evalDeclExpr, hfs, hidxPure.2.1, hoff]
                    exact hread
              · simp at hcomp
  | .unop op a, aff, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel => by
      cases op with
      | neg =>
          unfold declExprToAff at hcomp
          cases ha : declExprToAff (declStateSlots sm) sm varEnv boxB a with
          | none => simp [ha] at hcomp
          | some pr =>
              rcases pr with ⟨affA, bA⟩
              rw [ha] at hcomp; dsimp only at hcomp
              split at hcomp
              · rename_i hle
                simp only [Option.some.injEq, Prod.mk.injEq] at hcomp
                rcases hcomp with ⟨rfl, rfl⟩
                rcases declExprToAff_sound p sm hiso varEnv boxB a affA bA ha env m x hmem hbox henv fuel hfuel with ⟨hlenA, hbA, hvalA, hevA⟩
                obtain ⟨f0, rfl⟩ : ∃ f0, fuel = f0 + 1 := ⟨fuel - 1, by omega⟩
                have hpA := declExprToAff_pure (declStateSlots sm) sm varEnv boxB a (affA, bA) ha
                have hnegVal : evalAff (scaleVecInt (-1) affA.1, -affA.2) x = -evalAff affA x := by
                  unfold evalAff; rw [dotIntList_scale_left]; omega
                refine ⟨by simp [scaleVecInt, hlenA], hle, by rw [hnegVal]; omega, ?_⟩
                rw [hnegVal]
                unfold evalDeclExprFull at hevA ⊢
                simp only [declExprIsPureCore, hpA, ↓reduceIte, evalDeclExpr, declUnOpToCore] at hevA ⊢
                rw [hevA]; simp only [Option.map_some, Option.some.injEq]
                exact evalUnop_i32_neg_exact (evalAff affA x) (by omega)
              · simp at hcomp
      | _ => simp [declExprToAff] at hcomp
  | .binop op a b, aff, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel => by
      obtain ⟨f0, rfl⟩ : ∃ f0, fuel = f0 + 1 := ⟨fuel - 1, by omega⟩
      cases op with
      | add =>
          unfold declExprToAff at hcomp
          cases ha : declExprToAff (declStateSlots sm) sm varEnv boxB a with
          | none => simp [ha] at hcomp
          | some pA =>
              cases hb : declExprToAff (declStateSlots sm) sm varEnv boxB b with
              | none => simp [ha, hb] at hcomp
              | some pB =>
                  rcases pA with ⟨affA, bA⟩; rcases pB with ⟨affB, bB⟩
                  rw [ha, hb] at hcomp; dsimp only at hcomp
                  split at hcomp
                  · rename_i hle
                    simp only [Option.some.injEq, Prod.mk.injEq] at hcomp
                    rcases hcomp with ⟨rfl, rfl⟩
                    rcases declExprToAff_sound p sm hiso varEnv boxB a affA bA ha env m x hmem hbox henv (f0 + 1) (by omega) with ⟨hlenA, hbA, hvalA, hevA⟩
                    rcases declExprToAff_sound p sm hiso varEnv boxB b affB bB hb env m x hmem hbox henv (f0 + 1) (by omega) with ⟨hlenB, hbB, hvalB, hevB⟩
                    have haddVal : evalAff (addVecInt affA.1 affB.1, affA.2 + affB.2) x = evalAff affA x + evalAff affB x := by
                      unfold evalAff; rw [dotIntList_add_left _ _ x (by rw [hlenA, hmem.1]) (by rw [hlenB, hmem.1])]; omega
                    refine ⟨by rw [addVecInt_length _ _ (by omega), hlenA], hle, by rw [haddVal]; omega, ?_⟩
                    rw [haddVal]
                    have hpA := declExprToAff_pure (declStateSlots sm) sm varEnv boxB a (affA, bA) ha
                    have hpB := declExprToAff_pure (declStateSlots sm) sm varEnv boxB b (affB, bB) hb
                    unfold evalDeclExprFull at hevA hevB ⊢
                    simp only [declExprIsPureCore, hpA, hpB, Bool.and_self, ↓reduceIte, evalDeclExpr, evalDeclBinOp, declBinOpToCore] at hevA hevB ⊢
                    rw [hevA, hevB]; simp only [Option.some.injEq]
                    exact evalBinop_i32_add_exact _ _ (by omega) (by omega) (by omega)
                  · simp at hcomp
      | sub =>
          unfold declExprToAff at hcomp
          cases ha : declExprToAff (declStateSlots sm) sm varEnv boxB a with
          | none => simp [ha] at hcomp
          | some pA =>
              cases hb : declExprToAff (declStateSlots sm) sm varEnv boxB b with
              | none => simp [ha, hb] at hcomp
              | some pB =>
                  rcases pA with ⟨affA, bA⟩; rcases pB with ⟨affB, bB⟩
                  rw [ha, hb] at hcomp; dsimp only at hcomp
                  split at hcomp
                  · rename_i hle
                    simp only [Option.some.injEq, Prod.mk.injEq] at hcomp
                    rcases hcomp with ⟨rfl, rfl⟩
                    rcases declExprToAff_sound p sm hiso varEnv boxB a affA bA ha env m x hmem hbox henv (f0 + 1) (by omega) with ⟨hlenA, hbA, hvalA, hevA⟩
                    rcases declExprToAff_sound p sm hiso varEnv boxB b affB bB hb env m x hmem hbox henv (f0 + 1) (by omega) with ⟨hlenB, hbB, hvalB, hevB⟩
                    have hsubVal : evalAff (addVecInt affA.1 (scaleVecInt (-1) affB.1), affA.2 - affB.2) x = evalAff affA x - evalAff affB x := by
                      unfold evalAff
                      have hscLen : (scaleVecInt (-1) affB.1).length = x.length := by simp [scaleVecInt, hlenB, hmem.1]
                      rw [dotIntList_add_left _ _ x (by rw [hlenA, hmem.1]) hscLen, dotIntList_scale_left]; omega
                    refine ⟨by rw [addVecInt_length _ _ (by simp [scaleVecInt, hlenA, hlenB]), hlenA], hle, by rw [hsubVal]; omega, ?_⟩
                    rw [hsubVal]
                    have hpA := declExprToAff_pure (declStateSlots sm) sm varEnv boxB a (affA, bA) ha
                    have hpB := declExprToAff_pure (declStateSlots sm) sm varEnv boxB b (affB, bB) hb
                    unfold evalDeclExprFull at hevA hevB ⊢
                    simp only [declExprIsPureCore, hpA, hpB, Bool.and_self, ↓reduceIte, evalDeclExpr, evalDeclBinOp, declBinOpToCore] at hevA hevB ⊢
                    rw [hevA, hevB]; simp only [Option.some.injEq]
                    exact evalBinop_i32_sub_exact _ _ (by omega) (by omega) (by omega)
                  · simp at hcomp
      | mul =>
          unfold declExprToAff at hcomp
          cases hla : declExprLitNat a with
          | some c =>
              have haLit : a = .lit c := by cases a <;> simp [declExprLitNat] at hla; rw [hla]
              rw [hla] at hcomp; dsimp only at hcomp
              cases hb : declExprToAff (declStateSlots sm) sm varEnv boxB b with
              | none => simp [hb] at hcomp
              | some pB =>
                  rcases pB with ⟨affB, bB⟩
                  rw [hb] at hcomp; dsimp only at hcomp
                  split at hcomp
                  · rename_i hle
                    simp only [Bool.and_eq_true, decide_eq_true_eq] at hle
                    simp only [Option.some.injEq, Prod.mk.injEq] at hcomp
                    rcases hcomp with ⟨rfl, rfl⟩
                    rcases declExprToAff_sound p sm hiso varEnv boxB b affB bB hb env m x hmem hbox henv (f0 + 1) (by omega) with ⟨hlenB, hbB, hvalB, hevB⟩
                    have hmulVal : evalAff (scaleVecInt (c : Int) affB.1, (c : Int) * affB.2) x = (c : Int) * evalAff affB x := by
                      unfold evalAff; rw [dotIntList_scale_left, Int.mul_add]
                    have hmulBnd : -((c * bB : Nat) : Int) ≤ (c : Int) * evalAff affB x ∧ (c : Int) * evalAff affB x ≤ ((c * bB : Nat) : Int) := by
                      have h1 : (c : Int) * (-(bB : Int)) ≤ (c : Int) * evalAff affB x :=
                        Int.mul_le_mul_of_nonneg_left hvalB.1 (by omega)
                      have h2 : (c : Int) * evalAff affB x ≤ (c : Int) * (bB : Int) :=
                        Int.mul_le_mul_of_nonneg_left hvalB.2 (by omega)
                      have h3 : ((c * bB : Nat) : Int) = (c : Int) * (bB : Int) := Int.natCast_mul c bB
                      have h4 : (c : Int) * (-(bB : Int)) = -((c : Int) * (bB : Int)) := by rw [Int.mul_neg]
                      omega
                    refine ⟨by simp [scaleVecInt, hlenB], hle.2, by rw [hmulVal]; exact hmulBnd, ?_⟩
                    rw [hmulVal, haLit]
                    have hpB := declExprToAff_pure (declStateSlots sm) sm varEnv boxB b (affB, bB) hb
                    unfold evalDeclExprFull at hevB ⊢
                    simp only [declExprIsPureCore, hpB, Bool.true_and, ↓reduceIte, evalDeclExpr, evalDeclBinOp, declBinOpToCore] at hevB ⊢
                    rw [hevB]; simp only [Option.some.injEq]
                    have hcBv : Val.maskToWidth 32 (BitVec.ofNat 128 c) = i32Bv (c : Int) := by
                      rw [i32Bv_of_nonneg c (by omega)]
                      apply BitVec.eq_of_toNat_eq
                      simp only [Val.maskToWidth, BitVec.toNat_ofNat]
                      rw [Nat.mod_eq_of_lt (by omega : c < 2 ^ 128), Nat.mod_eq_of_lt (by omega : c < 2 ^ 32),
                          Nat.mod_eq_of_lt (by omega : c < 2 ^ 128)]
                    rw [hcBv]
                    exact evalBinop_i32_mul_exact (c : Int) (evalAff affB x) (by omega) (by omega) (by omega)
                  · simp at hcomp
          | none =>
              rw [hla] at hcomp; dsimp only at hcomp
              cases hlb : declExprLitNat b with
              | none => simp [hlb] at hcomp
              | some c =>
                  have hbLit : b = .lit c := by cases b <;> simp [declExprLitNat] at hlb; rw [hlb]
                  rw [hlb] at hcomp; dsimp only at hcomp
                  cases ha : declExprToAff (declStateSlots sm) sm varEnv boxB a with
                  | none => simp [ha] at hcomp
                  | some pA =>
                      rcases pA with ⟨affA, bA⟩
                      rw [ha] at hcomp; dsimp only at hcomp
                      split at hcomp
                      · rename_i hle
                        simp only [Bool.and_eq_true, decide_eq_true_eq] at hle
                        simp only [Option.some.injEq, Prod.mk.injEq] at hcomp
                        rcases hcomp with ⟨rfl, rfl⟩
                        rcases declExprToAff_sound p sm hiso varEnv boxB a affA bA ha env m x hmem hbox henv (f0 + 1) (by omega) with ⟨hlenA, hbA, hvalA, hevA⟩
                        have hmulVal : evalAff (scaleVecInt (c : Int) affA.1, affA.2 * (c : Int)) x = evalAff affA x * (c : Int) := by
                          unfold evalAff; rw [dotIntList_scale_left, Int.add_mul, Int.mul_comm (c : Int) (dotIntList affA.1 x)]
                        have hmulBnd : -((bA * c : Nat) : Int) ≤ evalAff affA x * (c : Int) ∧ evalAff affA x * (c : Int) ≤ ((bA * c : Nat) : Int) := by
                          have h1 : (-(bA : Int)) * (c : Int) ≤ evalAff affA x * (c : Int) :=
                            Int.mul_le_mul_of_nonneg_right hvalA.1 (by omega)
                          have h2 : evalAff affA x * (c : Int) ≤ (bA : Int) * (c : Int) :=
                            Int.mul_le_mul_of_nonneg_right hvalA.2 (by omega)
                          have h3 : ((bA * c : Nat) : Int) = (bA : Int) * (c : Int) := Int.natCast_mul bA c
                          have h4 : (-(bA : Int)) * (c : Int) = -((bA : Int) * (c : Int)) := by rw [Int.neg_mul]
                          omega
                        refine ⟨by simp [scaleVecInt, hlenA], hle.2, by rw [hmulVal]; exact hmulBnd, ?_⟩
                        rw [hmulVal, hbLit]
                        have hpA := declExprToAff_pure (declStateSlots sm) sm varEnv boxB a (affA, bA) ha
                        unfold evalDeclExprFull at hevA ⊢
                        simp only [declExprIsPureCore, hpA, Bool.and_true, ↓reduceIte, evalDeclExpr, evalDeclBinOp, declBinOpToCore] at hevA ⊢
                        rw [hevA]; simp only [Option.some.injEq]
                        have hcBv : Val.maskToWidth 32 (BitVec.ofNat 128 c) = i32Bv (c : Int) := by
                          rw [i32Bv_of_nonneg c (by omega)]
                          apply BitVec.eq_of_toNat_eq
                          simp only [Val.maskToWidth, BitVec.toNat_ofNat]
                          rw [Nat.mod_eq_of_lt (by omega : c < 2 ^ 128), Nat.mod_eq_of_lt (by omega : c < 2 ^ 32),
                              Nat.mod_eq_of_lt (by omega : c < 2 ^ 128)]
                        rw [hcBv]
                        exact evalBinop_i32_mul_exact (evalAff affA x) (c : Int) (by omega) (by omega) (by omega)
                      · simp at hcomp
      | _ => simp [declExprToAff] at hcomp
  | .boolLit _, _, _, hcomp, _, _, _, _, _, _, _, _ | .strLit _, _, _, hcomp, _, _, _, _, _, _, _, _
  | .var _, _, _, hcomp, _, _, _, _, _, _, _, _ | .vec3Lit _ _ _, _, _, hcomp, _, _, _, _, _, _, _, _
  | .entityField _ _ _, _, _, hcomp, _, _, _, _, _, _, _, _ | .fieldGet _ _, _, _, hcomp, _, _, _, _, _, _, _, _
  | .sliceAll _ _, _, _, hcomp, _, _, _, _, _, _, _, _ | .letE _ _ _, _, _, hcomp, _, _, _, _, _, _, _, _
  | .ifE _ _ _, _, _, hcomp, _, _, _, _, _, _, _, _ | .matchE _ _, _, _, hcomp, _, _, _, _, _, _, _, _
  | .repeatE _ _ _ _, _, _, hcomp, _, _, _, _, _, _, _, _ | .foldE _ _ _ _ _, _, _, hcomp, _, _, _, _, _, _, _, _
  | .forExpr _ _ _, _, _, hcomp, _, _, _, _, _, _, _, _ | .soacMap _ _ _, _, _, hcomp, _, _, _, _, _, _, _, _
  | .soacReduce _ _ _, _, _, hcomp, _, _, _, _, _, _, _, _ | .soacScan _ _ _, _, _, hcomp, _, _, _, _, _, _, _, _
  | .soacScatter _ _ _ _, _, _, hcomp, _, _, _, _, _, _, _, _ | .call _ _, _, _, hcomp, _, _, _, _, _, _, _, _ => by
      simp [declExprToAff] at hcomp

private theorem isRectMat_outerProdInt (u v : List Int) (d : Nat) (hu : u.length = d) (hv : v.length = d) :
    isRectMat d d (outerProdInt u v) = true := by
  simp only [isRectMat, outerProdInt, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
    List.length_map, hu, true_and]
  intro r hr
  rcases List.mem_map.mp hr with ⟨a, _, rfl⟩
  simp [hv]

private theorem quadForm_outerProdInt (u v z : List Int) (hu : u.length = z.length) :
    quadForm (outerProdInt u v) z = dotIntList u z * dotIntList v z := by
  have hmulR : ∀ (xs ys : List Int) (k : Int),
      dotIntList xs (ys.map (fun y => k * y)) = k * dotIntList xs ys := by
    intro xs
    induction xs with
    | nil => intro _ _; simp [dotIntList]
    | cons a as ih =>
        intro ys k
        cases ys with
        | nil => simp [dotIntList]
        | cons b bs =>
            simp only [List.map_cons, dotIntList, ih bs k]
            have : a * (k * b) = k * (a * b) := by grind
            rw [this, ← Int.mul_add]
  have hmv : matVecMul (outerProdInt u v) z = u.map (fun a => a * dotIntList v z) := by
    unfold matVecMul outerProdInt
    rw [List.map_map]
    apply List.map_congr_left
    intro a _
    simp only [Function.comp_apply]
    have hsc : v.map (fun b => a * b) = scaleVecInt a v := rfl
    rw [hsc, dotIntList_scale_left]
  unfold quadForm; rw [hmv]
  have hmap : u.map (fun a => a * dotIntList v z) = u.map (fun a => dotIntList v z * a) := by
    apply List.map_congr_left; intro a _; exact Int.mul_comm a _
  rw [hmap, hmulR z u (dotIntList v z)]
  have hcomm : ∀ (a b : List Int), a.length = b.length → dotIntList a b = dotIntList b a := by
    intro a
    induction a with
    | nil => intro b hb; cases b <;> simp at hb ⊢
    | cons h t ih =>
        intro b hb; cases b with
        | nil => simp at hb
        | cons h2 t2 => simp at hb; simp [dotIntList, ih t2 hb, Int.mul_comm]
  rw [hcomm z u hu.symm, Int.mul_comm]

private theorem quadForm_matTranspose (d : Nat) (M : List (List Int)) (z : List Int)
    (hM : isRectMat d d M = true) (hz : z.length = d) :
    quadForm (matTranspose d M) z = quadForm M z := by
  have hM0 := hM
  simp only [isRectMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hM0
  have hMt : isRectMat d d (matTranspose d M) = true := by
    simp only [isRectMat, matTranspose, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
      List.length_map, List.length_range, true_and]
    intro r hr; rcases List.mem_map.mp hr with ⟨_, _, rfl⟩; simp [hM0.1]
  have hcomm : ∀ (a b : List Int), a.length = b.length → dotIntList a b = dotIntList b a := by
    intro a
    induction a with
    | nil => intro b hb; cases b <;> simp at hb ⊢
    | cons h t ih =>
        intro b hb; cases b with
        | nil => simp at hb
        | cons h2 t2 => simp at hb; simp [dotIntList, ih t2 hb, Int.mul_comm]
  unfold quadForm
  have h1 : dotIntList z (matVecMul (matTranspose d M) z) = dotIntList (vecMatMul d z M) z := by
    rw [hcomm z _ (by simp [matVecMul, matTranspose, hz])]
    congr 1
    apply List.ext_getElem
    · simp [matVecMul, matTranspose, vecMatMul]
    · intro j hj1 hj2
      simp only [matVecMul, matTranspose, vecMatMul, List.getElem_map, List.getElem_range]
      exact hcomm _ z (by simp [hM0.1, hz])
  rw [h1, ← dotIntList_matVecMul d d z M z hz hM hz]

private theorem isRectMat_matAdd (d : Nat) (A B : List (List Int))
    (hA : isRectMat d d A = true) (hB : isRectMat d d B = true) :
    isRectMat d d (matAdd A B) = true := by
  simp only [isRectMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hA hB ⊢
  have hlen : ∀ (X Y : List (List Int)), X.length = Y.length → (matAdd X Y).length = X.length := by
    intro X; induction X with
    | nil => intro Y h; cases Y with | nil => rfl | cons _ _ => simp at h
    | cons _ xs ih => intro Y h; cases Y with | nil => simp at h | cons _ ys => simp at h; simp [matAdd, ih ys h]
  have hrow : ∀ (X Y : List (List Int)), X.length = Y.length →
      (∀ r ∈ X, r.length = d) → (∀ r ∈ Y, r.length = d) → ∀ r ∈ matAdd X Y, r.length = d := by
    intro X; induction X with
    | nil => intro Y h _ _ r hr; cases Y with | nil => cases hr | cons _ _ => simp at h
    | cons rx xs ih =>
        intro Y h hrx hry r hr
        cases Y with
        | nil => simp at h
        | cons ry ys =>
            simp only [List.length_cons, Nat.add_right_cancel_iff] at h
            simp only [matAdd, List.mem_cons] at hr
            rcases hr with rfl | hrest
            · have h1 := hrx rx (by simp); have h2 := hry ry (by simp)
              rw [addVecInt_length rx ry (by omega), h1]
            · exact ih ys h (fun u hu => hrx u (by simp [hu])) (fun u hu => hry u (by simp [hu])) r hrest
  exact ⟨by rw [hlen A B (by omega), hA.1], hrow A B (by omega) hA.2 hB.2⟩

private theorem declExprToQuad_pure (slots : List DeclStateSlot) (sm : DeclSlotMap)
    (varEnv : List (String × Nat)) (boxB : Nat) :
    ∀ (e : DeclExpr) (r : List (List Int) × Nat),
      declExprToQuad slots sm varEnv boxB e = some r → declExprIsPureCore sm e = true
  | .binop op a b, _, hr => by
      cases op with
      | add =>
          unfold declExprToQuad at hr
          cases ha : declExprToQuad slots sm varEnv boxB a with
          | none => simp [ha] at hr
          | some ra =>
              cases hb : declExprToQuad slots sm varEnv boxB b with
              | none => simp [ha, hb] at hr
              | some rb => simp [declExprIsPureCore, declExprToQuad_pure slots sm varEnv boxB a ra ha, declExprToQuad_pure slots sm varEnv boxB b rb hb]
      | sub =>
          unfold declExprToQuad at hr
          cases ha : declExprToQuad slots sm varEnv boxB a with
          | none => simp [ha] at hr
          | some ra =>
              cases hb : declExprToQuad slots sm varEnv boxB b with
              | none => simp [ha, hb] at hr
              | some rb => simp [declExprIsPureCore, declExprToQuad_pure slots sm varEnv boxB a ra ha, declExprToQuad_pure slots sm varEnv boxB b rb hb]
      | mul =>
          unfold declExprToQuad at hr
          cases ha : declExprToAff slots sm varEnv boxB a with
          | none => simp [ha] at hr
          | some ra =>
              cases hb : declExprToAff slots sm varEnv boxB b with
              | none => simp [ha, hb] at hr
              | some rb => simp [declExprIsPureCore, declExprToAff_pure slots sm varEnv boxB a ra ha, declExprToAff_pure slots sm varEnv boxB b rb hb]
      | _ =>
          unfold declExprToQuad at hr; dsimp only at hr
          cases ha : declExprToAff slots sm varEnv boxB (.binop _ a b) with
          | none => rw [ha] at hr; simp at hr
          | some ra => exact declExprToAff_pure slots sm varEnv boxB _ ra ha
  | .unop op a, _, hr => by
      cases op with
      | neg =>
          unfold declExprToQuad at hr
          cases ha : declExprToQuad slots sm varEnv boxB a with
          | none => simp [ha] at hr
          | some ra => exact declExprToQuad_pure slots sm varEnv boxB a ra ha
      | _ =>
          unfold declExprToQuad at hr; dsimp only at hr
          cases ha : declExprToAff slots sm varEnv boxB (.unop _ a) with
          | none => rw [ha] at hr; simp at hr
          | some ra => exact declExprToAff_pure slots sm varEnv boxB _ ra ha
  | .lit _, _, _ | .boolLit _, _, _ | .strLit _, _, _ | .var _, _, _ => rfl
  | .vec3Lit _ _ _, _, hr | .indexGet _ _, _, hr | .entityField _ _ _, _, hr
  | .fieldGet _ _, _, hr | .sliceAll _ _, _, hr | .letE _ _ _, _, hr
  | .ifE _ _ _, _, hr | .matchE _ _, _, hr | .repeatE _ _ _ _, _, hr
  | .foldE _ _ _ _ _, _, hr | .forExpr _ _ _, _, hr | .soacMap _ _ _, _, hr
  | .soacReduce _ _ _, _, hr | .soacScan _ _ _, _, hr | .soacScatter _ _ _ _, _, hr
  | .call _ _, _, hr => by
      unfold declExprToQuad at hr; dsimp only at hr
      split at hr
      · rename_i aff bE heq
        exact declExprToAff_pure slots sm varEnv boxB _ (aff, bE) heq
      · simp at hr

private theorem declExprToQuad_baseAff (p : DeclProg) (sm : DeclSlotMap) (hiso : allFieldsIsolated sm = true)
    (varEnv : List (String × Nat)) (boxB : Nat) (e : DeclExpr) (Q : List (List Int)) (absBnd : Nat)
    (hcomp : (match declExprToAff (declStateSlots sm) sm varEnv boxB e with
       | some (aff, bE) => some (outerProdInt (1 :: List.replicate (declStateSlots sm).length 0) (aff.2 :: aff.1), bE)
       | none => none) = some (Q, absBnd))
    (env : Env) (m : Mem) (x : List Int) (hmem : memHasStateVec sm m x)
    (hbox : ∀ k < (declStateSlots sm).length, -(boxB : Int) ≤ x.getD k 0 ∧ x.getD k 0 ≤ (boxB : Int))
    (henv : ∀ v idx, (varEnv.find? (fun pr => pr.1 == v)).map Prod.snd = some idx →
      envLookup env v = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 idx))))
    (fuel : Nat) (hfuel : 1 ≤ fuel) :
    let dim := (declStateSlots sm).length + 1
    isRectMat dim dim Q = true ∧
    absBnd ≤ 2147483647 ∧
    (-(absBnd : Int) ≤ quadForm Q (1 :: x) ∧ quadForm Q (1 :: x) ≤ (absBnd : Int)) ∧
    evalDeclExprFull p sm fuel false env m e = some (i32Bv (quadForm Q (1 :: x))) := by
  cases ha : declExprToAff (declStateSlots sm) sm varEnv boxB e with
  | none => simp [ha] at hcomp
  | some pr =>
      rcases pr with ⟨aff, bE⟩
      rw [ha] at hcomp; simp only [Option.some.injEq, Prod.mk.injEq] at hcomp
      rcases hcomp with ⟨rfl, rfl⟩
      rcases declExprToAff_sound p sm hiso varEnv boxB e aff bE ha env m x hmem hbox henv fuel hfuel
        with ⟨hlenA, hbE, hvalA, hevA⟩
      have hqEq : quadForm (outerProdInt (1 :: List.replicate (declStateSlots sm).length 0) (aff.2 :: aff.1)) (1 :: x) = evalAff aff x := by
        rw [quadForm_outerProdInt _ _ (1 :: x) (by simp [hmem.1])]
        have he0 : dotIntList (1 :: List.replicate (declStateSlots sm).length 0) (1 :: x) = 1 := by
          simp only [dotIntList, Int.one_mul]
          have := dotIntList_zeroVecInt (declStateSlots sm).length x
          unfold zeroVecInt at this; omega
        have he1 : dotIntList (aff.2 :: aff.1) (1 :: x) = evalAff aff x := by
          simp only [dotIntList, evalAff, Int.mul_one]; omega
        rw [he0, he1, Int.one_mul]
      refine ⟨isRectMat_outerProdInt _ _ _ (by simp) (by simp [hlenA]), hbE, by rw [hqEq]; exact hvalA, ?_⟩
      rw [hqEq]; exact hevA

private theorem declExprToQuad_sound (p : DeclProg) (sm : DeclSlotMap) (hiso : allFieldsIsolated sm = true)
    (varEnv : List (String × Nat)) (boxB : Nat) :
    ∀ (e : DeclExpr) (Q : List (List Int)) (absBnd : Nat),
      declExprToQuad (declStateSlots sm) sm varEnv boxB e = some (Q, absBnd) →
      ∀ (env : Env) (m : Mem) (x : List Int),
        memHasStateVec sm m x →
        (∀ k < (declStateSlots sm).length, -(boxB : Int) ≤ x.getD k 0 ∧ x.getD k 0 ≤ (boxB : Int)) →
        (∀ v idx, (varEnv.find? (fun pr => pr.1 == v)).map Prod.snd = some idx →
          envLookup env v = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 idx)))) →
        ∀ (fuel : Nat), 1 ≤ fuel →
          let dim := (declStateSlots sm).length + 1
          isRectMat dim dim Q = true ∧
          absBnd ≤ 2147483647 ∧
          (-(absBnd : Int) ≤ quadForm Q (1 :: x) ∧ quadForm Q (1 :: x) ≤ (absBnd : Int)) ∧
          evalDeclExprFull p sm fuel false env m e = some (i32Bv (quadForm Q (1 :: x)))
  | .binop op a b, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel => by
      obtain ⟨f0, rfl⟩ : ∃ f0, fuel = f0 + 1 := ⟨fuel - 1, by omega⟩
      cases op with
      | add =>
          unfold declExprToQuad at hcomp
          cases ha : declExprToQuad (declStateSlots sm) sm varEnv boxB a with
          | none => simp [ha] at hcomp
          | some pA =>
              cases hb : declExprToQuad (declStateSlots sm) sm varEnv boxB b with
              | none => simp [ha, hb] at hcomp
              | some pB =>
                  rcases pA with ⟨qA, bA⟩; rcases pB with ⟨qB, bB⟩
                  rw [ha, hb] at hcomp; dsimp only at hcomp
                  split at hcomp
                  · rename_i hle
                    simp only [Option.some.injEq, Prod.mk.injEq] at hcomp
                    rcases hcomp with ⟨rfl, rfl⟩
                    rcases declExprToQuad_sound p sm hiso varEnv boxB a qA bA ha env m x hmem hbox henv (f0 + 1) (by omega) with ⟨hrA, hbA, hvA, hevA⟩
                    rcases declExprToQuad_sound p sm hiso varEnv boxB b qB bB hb env m x hmem hbox henv (f0 + 1) (by omega) with ⟨hrB, hbB, hvB, hevB⟩
                    have hqAdd : quadForm (matAdd qA qB) (1 :: x) = quadForm qA (1 :: x) + quadForm qB (1 :: x) :=
                      quadForm_matAdd_rect _ qA qB (1 :: x) hrA hrB (by simp [hmem.1])
                    refine ⟨isRectMat_matAdd _ qA qB hrA hrB, hle, by rw [hqAdd]; omega, ?_⟩
                    rw [hqAdd]
                    have hpA := declExprToQuad_pure (declStateSlots sm) sm varEnv boxB a (qA, bA) ha
                    have hpB := declExprToQuad_pure (declStateSlots sm) sm varEnv boxB b (qB, bB) hb
                    unfold evalDeclExprFull at hevA hevB ⊢
                    simp only [declExprIsPureCore, hpA, hpB, Bool.and_self, ↓reduceIte, evalDeclExpr, evalDeclBinOp, declBinOpToCore] at hevA hevB ⊢
                    rw [hevA, hevB]; simp only [Option.some.injEq]
                    exact evalBinop_i32_add_exact _ _ (by omega) (by omega) (by omega)
                  · simp at hcomp
      | sub =>
          unfold declExprToQuad at hcomp
          cases ha : declExprToQuad (declStateSlots sm) sm varEnv boxB a with
          | none => simp [ha] at hcomp
          | some pA =>
              cases hb : declExprToQuad (declStateSlots sm) sm varEnv boxB b with
              | none => simp [ha, hb] at hcomp
              | some pB =>
                  rcases pA with ⟨qA, bA⟩; rcases pB with ⟨qB, bB⟩
                  rw [ha, hb] at hcomp; dsimp only at hcomp
                  split at hcomp
                  · rename_i hle
                    simp only [Option.some.injEq, Prod.mk.injEq] at hcomp
                    rcases hcomp with ⟨rfl, rfl⟩
                    rcases declExprToQuad_sound p sm hiso varEnv boxB a qA bA ha env m x hmem hbox henv (f0 + 1) (by omega) with ⟨hrA, hbA, hvA, hevA⟩
                    rcases declExprToQuad_sound p sm hiso varEnv boxB b qB bB hb env m x hmem hbox henv (f0 + 1) (by omega) with ⟨hrB, hbB, hvB, hevB⟩
                    have hqSub : quadForm (matSub qA qB) (1 :: x) = quadForm qA (1 :: x) - quadForm qB (1 :: x) := by
                      unfold matSub
                      rw [quadForm_matAdd_rect _ qA (matScale (-1) qB) (1 :: x) hrA (isRectMat_matScale _ (-1) qB hrB) (by simp [hmem.1]),
                          quadForm_matScale_pub]; omega
                    refine ⟨isRectMat_matSub _ qA qB hrA hrB, hle, by rw [hqSub]; omega, ?_⟩
                    rw [hqSub]
                    have hpA := declExprToQuad_pure (declStateSlots sm) sm varEnv boxB a (qA, bA) ha
                    have hpB := declExprToQuad_pure (declStateSlots sm) sm varEnv boxB b (qB, bB) hb
                    unfold evalDeclExprFull at hevA hevB ⊢
                    simp only [declExprIsPureCore, hpA, hpB, Bool.and_self, ↓reduceIte, evalDeclExpr, evalDeclBinOp, declBinOpToCore] at hevA hevB ⊢
                    rw [hevA, hevB]; simp only [Option.some.injEq]
                    exact evalBinop_i32_sub_exact _ _ (by omega) (by omega) (by omega)
                  · simp at hcomp
      | mul =>
          unfold declExprToQuad at hcomp
          cases ha : declExprToAff (declStateSlots sm) sm varEnv boxB a with
          | none => simp [ha] at hcomp
          | some pA =>
              cases hb : declExprToAff (declStateSlots sm) sm varEnv boxB b with
              | none => simp [ha, hb] at hcomp
              | some pB =>
                  rcases pA with ⟨affA, bA⟩; rcases pB with ⟨affB, bB⟩
                  rw [ha, hb] at hcomp; dsimp only at hcomp
                  split at hcomp
                  · rename_i hle
                    simp only [Option.some.injEq, Prod.mk.injEq] at hcomp
                    rcases hcomp with ⟨rfl, rfl⟩
                    rcases declExprToAff_sound p sm hiso varEnv boxB a affA bA ha env m x hmem hbox henv (f0 + 1) (by omega)
                      with ⟨hlenA, hbA, hvA, hevA⟩
                    rcases declExprToAff_sound p sm hiso varEnv boxB b affB bB hb env m x hmem hbox henv (f0 + 1) (by omega)
                      with ⟨hlenB, hbB, hvB, hevB⟩
                    have hqMul : quadForm (outerProdInt (affA.2 :: affA.1) (affB.2 :: affB.1)) (1 :: x) =
                        evalAff affA x * evalAff affB x := by
                      rw [quadForm_outerProdInt _ _ (1 :: x) (by simp [hlenA, hmem.1])]
                      have h1 : dotIntList (affA.2 :: affA.1) (1 :: x) = evalAff affA x := by simp [dotIntList, evalAff]; omega
                      have h2 : dotIntList (affB.2 :: affB.1) (1 :: x) = evalAff affB x := by simp [dotIntList, evalAff]; omega
                      rw [h1, h2]
                    have hmulBnd : -((bA * bB : Nat) : Int) ≤ evalAff affA x * evalAff affB x ∧
                        evalAff affA x * evalAff affB x ≤ ((bA * bB : Nat) : Int) := by
                      have haAbs : (evalAff affA x).natAbs ≤ bA := by omega
                      have hbAbs : (evalAff affB x).natAbs ≤ bB := by omega
                      have hprod : (evalAff affA x * evalAff affB x).natAbs ≤ bA * bB := by
                        rw [Int.natAbs_mul]; exact Nat.mul_le_mul haAbs hbAbs
                      omega
                    refine ⟨isRectMat_outerProdInt _ _ _ (by simp [hlenA]) (by simp [hlenB]), hle, by rw [hqMul]; exact hmulBnd, ?_⟩
                    rw [hqMul]
                    have hpA := declExprToAff_pure (declStateSlots sm) sm varEnv boxB a (affA, bA) ha
                    have hpB := declExprToAff_pure (declStateSlots sm) sm varEnv boxB b (affB, bB) hb
                    unfold evalDeclExprFull at hevA hevB ⊢
                    simp only [declExprIsPureCore, hpA, hpB, Bool.and_self, ↓reduceIte, evalDeclExpr, evalDeclBinOp, declBinOpToCore] at hevA hevB ⊢
                    rw [hevA, hevB]; simp only [Option.some.injEq]
                    exact evalBinop_i32_mul_exact _ _ (by omega) (by omega) (by omega)
                  · simp at hcomp
      | _ =>
          unfold declExprToQuad at hcomp; dsimp only at hcomp
          exact declExprToQuad_baseAff p sm hiso varEnv boxB _ Q absBnd hcomp env m x hmem hbox henv (f0 + 1) (by omega)
  | .unop op a, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel => by
      obtain ⟨f0, rfl⟩ : ∃ f0, fuel = f0 + 1 := ⟨fuel - 1, by omega⟩
      cases op with
      | neg =>
          unfold declExprToQuad at hcomp
          cases ha : declExprToQuad (declStateSlots sm) sm varEnv boxB a with
          | none => simp [ha] at hcomp
          | some pA =>
              rcases pA with ⟨qA, bA⟩
              rw [ha] at hcomp; dsimp only at hcomp
              split at hcomp
              · rename_i hle
                simp only [Option.some.injEq, Prod.mk.injEq] at hcomp
                rcases hcomp with ⟨rfl, rfl⟩
                rcases declExprToQuad_sound p sm hiso varEnv boxB a qA bA ha env m x hmem hbox henv (f0 + 1) (by omega) with ⟨hrA, hbA, hvA, hevA⟩
                have hqNeg : quadForm (matScale (-1) qA) (1 :: x) = -quadForm qA (1 :: x) := by
                  rw [quadForm_matScale_pub]; omega
                refine ⟨isRectMat_matScale _ (-1) qA hrA, hle, by rw [hqNeg]; omega, ?_⟩
                rw [hqNeg]
                have hpA := declExprToQuad_pure (declStateSlots sm) sm varEnv boxB a (qA, bA) ha
                unfold evalDeclExprFull at hevA ⊢
                simp only [declExprIsPureCore, hpA, ↓reduceIte, evalDeclExpr, declUnOpToCore] at hevA ⊢
                rw [hevA]; simp only [Option.map_some, Option.some.injEq]
                exact evalUnop_i32_neg_exact _ (by omega)
              · simp at hcomp
      | _ =>
          unfold declExprToQuad at hcomp; dsimp only at hcomp
          exact declExprToQuad_baseAff p sm hiso varEnv boxB _ Q absBnd hcomp env m x hmem hbox henv (f0 + 1) (by omega)
  | .lit _, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel
  | .boolLit _, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel
  | .strLit _, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel
  | .var _, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel
  | .vec3Lit _ _ _, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel
  | .indexGet _ _, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel
  | .entityField _ _ _, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel
  | .fieldGet _ _, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel
  | .sliceAll _ _, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel
  | .letE _ _ _, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel
  | .ifE _ _ _, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel
  | .matchE _ _, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel
  | .repeatE _ _ _ _, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel
  | .foldE _ _ _ _ _, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel
  | .forExpr _ _ _, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel
  | .soacMap _ _ _, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel
  | .soacReduce _ _ _, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel
  | .soacScan _ _ _, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel
  | .soacScatter _ _ _ _, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel
  | .call _ _, Q, absBnd, hcomp, env, m, x, hmem, hbox, henv, fuel, hfuel => by
      unfold declExprToQuad at hcomp; dsimp only at hcomp
      exact declExprToQuad_baseAff p sm hiso varEnv boxB _ Q absBnd hcomp env m x hmem hbox henv fuel hfuel

private theorem evalDeclExprFull_binop_eq (p : DeclProg) (sm : DeclSlotMap) (f : Nat) (hf : 1 ≤ f)
    (vars : Env) (m : Mem) (op : DeclBinOp) (a b : DeclExpr) (va vb : BitVec 128)
    (ha : evalDeclExprFull p sm f false vars m a = some va)
    (hb : evalDeclExprFull p sm f false vars m b = some vb) :
    evalDeclExprFull p sm (f + 1) false vars m (.binop op a b) = some (evalDeclBinOp op va vb) := by
  obtain ⟨f0, rfl⟩ : ∃ f0, f = f0 + 1 := ⟨f - 1, by omega⟩
  unfold evalDeclExprFull
  by_cases hpc : declExprIsPureCore sm (.binop op a b) = true
  · simp only [hpc, ↓reduceIte]
    have hpc' : declExprIsPureCore sm a = true ∧ declExprIsPureCore sm b = true := by
      simp only [declExprIsPureCore, Bool.and_eq_true] at hpc; exact hpc
    unfold evalDeclExprFull at ha hb
    simp only [hpc'.1, hpc'.2, ↓reduceIte] at ha hb
    simp only [evalDeclExpr, ha, hb]
  · simp only [hpc, Bool.false_eq_true, ↓reduceIte, ha, hb]

private theorem declLawSideToAff_sound (p : DeclProg) (sm : DeclSlotMap) (hiso : allFieldsIsolated sm = true)
    (boxB : Nat) (e : DeclExpr) (aff : AffTerm) (absBnd : Nat)
    (hcomp : declLawSideToAff (declStateSlots sm) sm boxB e = some (aff, absBnd))
    (m : Mem) (x : List Int) (hmem : memHasStateVec sm m x)
    (hbox : ∀ k < (declStateSlots sm).length, -(boxB : Int) ≤ x.getD k 0 ∧ x.getD k 0 ≤ (boxB : Int))
    (fuel : Nat) (hfuel : 2 ≤ fuel) :
    aff.1.length = (declStateSlots sm).length ∧
    absBnd ≤ 2147483647 ∧
    (-(absBnd : Int) ≤ evalAff aff x ∧ evalAff aff x ≤ (absBnd : Int)) ∧
    evalDeclExprFull p sm fuel false [] m e = some (i32Bv (evalAff aff x)) := by
  have hfoldAff : ∀ (v : String) (body : DeclExpr) (rem cur : Nat)
      (accAff resAff : AffTerm) (accB resB : Nat),
      accAff.1.length = (declStateSlots sm).length →
      accB ≤ 2147483647 →
      (-(accB : Int) ≤ evalAff accAff x ∧ evalAff accAff x ≤ (accB : Int)) →
      sumAffLoop (declStateSlots sm) sm v boxB body rem cur (accAff, accB) = some (resAff, resB) →
      resAff.1.length = (declStateSlots sm).length ∧
      resB ≤ 2147483647 ∧
      (-(resB : Int) ≤ evalAff resAff x ∧ evalAff resAff x ≤ (resB : Int)) ∧
      evalDeclFoldLoop
        (fun i a =>
          (evalDeclExprFull p sm (fuel - 1) false (envSet [] v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i)))) m body).map
            (evalDeclSoacOp .add a))
        rem cur (i32Bv (evalAff accAff x)) = some (i32Bv (evalAff resAff x)) := by
    intro v body rem
    induction rem with
    | zero =>
        intro cur accAff resAff accB resB hlen hle hval hlp
        simp only [sumAffLoop, Option.some.injEq, Prod.mk.injEq] at hlp
        rcases hlp with ⟨rfl, rfl⟩
        exact ⟨hlen, hle, hval, rfl⟩
    | succ r ih =>
        intro cur accAff resAff accB resB hlen hle hval hlp
        unfold sumAffLoop at hlp
        cases hitem : declExprToAff (declStateSlots sm) sm [(v, cur)] boxB body with
        | none => simp [hitem] at hlp
        | some pr =>
            rcases pr with ⟨itemAff, itemB⟩
            rw [hitem] at hlp; dsimp only at hlp
            split at hlp
            · rename_i hsumLe
              have henv1 : ∀ w idx, ([(v, cur)].find? (fun pr => pr.1 == w)).map Prod.snd = some idx →
                  envLookup (envSet [] v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 cur)))) w =
                  some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 idx))) := by
                intro w idx hfw
                by_cases hwv : v = w
                · subst hwv; simp [envLookup, envSet] at hfw ⊢; rw [hfw]
                · simp [List.find?_cons, beq_false_of_ne hwv] at hfw
              rcases declExprToAff_sound p sm hiso [(v, cur)] boxB body itemAff itemB hitem
                (envSet [] v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 cur)))) m x hmem hbox henv1 (fuel - 1) (by omega)
                with ⟨hlenI, hbI, hvalI, hevI⟩
              have haddVal : evalAff (addVecInt accAff.1 itemAff.1, accAff.2 + itemAff.2) x =
                  evalAff accAff x + evalAff itemAff x := by
                unfold evalAff
                rw [dotIntList_add_left _ _ _ (by rw [hlen, hmem.1]) (by rw [hlenI, hmem.1])]; omega
              have hlenNext : (addVecInt accAff.1 itemAff.1).length = (declStateSlots sm).length := by
                rw [addVecInt_length _ _ (by omega), hlen]
              rcases ih (cur + 1) (addVecInt accAff.1 itemAff.1, accAff.2 + itemAff.2) resAff (accB + itemB) resB
                hlenNext hsumLe (by rw [haddVal]; omega) hlp with ⟨hrL, hrB, hrV, hrEv⟩
              refine ⟨hrL, hrB, hrV, ?_⟩
              simp only [evalDeclFoldLoop, hevI, Option.map_some, evalDeclSoacOp]
              have haddBv := evalBinop_i32_add_exact (evalAff accAff x) (evalAff itemAff x)
                (by omega) (by omega) (by omega)
              rw [haddBv, ← haddVal]; exact hrEv
            · simp at hlp
  have hzeroAff : evalAff (zeroVecInt (declStateSlots sm).length, 0) x = 0 := by
    unfold evalAff; rw [dotIntList_zeroVecInt]; rfl
  have hzeroBv : Val.maskToWidth 32 (BitVec.ofNat 128 0) = i32Bv 0 := by decide
  obtain ⟨f0, rfl⟩ : ∃ f0, fuel = f0 + 1 := ⟨fuel - 1, by omega⟩
  cases e with
  | soacReduce op init src =>
      cases op with
      | add =>
          cases init with
          | lit n0 =>
              cases n0 with
              | zero =>
                  cases src with
                  | forExpr v dom body | soacMap v dom body =>
                      simp only [declLawSideToAff] at hcomp
                      split at hcomp
                      · simp at hcomp
                      · cases hdc : sm.domainCard dom with
                        | none => simp [hdc] at hcomp
                        | some card =>
                            rw [hdc] at hcomp; dsimp only at hcomp
                            split at hcomp
                            · rcases hfoldAff v body card 0 (zeroVecInt (declStateSlots sm).length, 0) aff 0 absBnd
                                (by simp [zeroVecInt]) (by decide) (by rw [hzeroAff]; omega) hcomp
                                with ⟨hrL, hrB, hrV, hrEv⟩
                              refine ⟨hrL, hrB, hrV, ?_⟩
                              unfold evalDeclExprFull
                              simp only [declExprIsPureCore, Bool.false_eq_true, ↓reduceIte, hdc, Option.getD_some]
                              have hinit0 : evalDeclExprFull p sm f0 false [] m (.lit 0) = some (i32Bv 0) := by
                                obtain ⟨f1, rfl⟩ : ∃ f1, f0 = f1 + 1 := ⟨f0 - 1, by omega⟩
                                unfold evalDeclExprFull; simp [declExprIsPureCore, evalDeclExpr, hzeroBv]
                              rw [hinit0]; dsimp only
                              simpa [Nat.add_sub_cancel, hzeroAff] using hrEv
                            · simp at hcomp
                  | _ =>
                      unfold declLawSideToAff at hcomp
                      exact declExprToAff_sound p sm hiso [] boxB _ aff absBnd hcomp [] m x hmem hbox (fun _ _ h => by simp at h) (f0 + 1) (by omega)
              | succ _ =>
                  unfold declLawSideToAff at hcomp
                  exact declExprToAff_sound p sm hiso [] boxB _ aff absBnd hcomp [] m x hmem hbox (fun _ _ h => by simp at h) (f0 + 1) (by omega)
          | _ =>
              unfold declLawSideToAff at hcomp
              exact declExprToAff_sound p sm hiso [] boxB _ aff absBnd hcomp [] m x hmem hbox (fun _ _ h => by simp at h) (f0 + 1) (by omega)
      | _ =>
          unfold declLawSideToAff at hcomp
          exact declExprToAff_sound p sm hiso [] boxB _ aff absBnd hcomp [] m x hmem hbox (fun _ _ h => by simp at h) (f0 + 1) (by omega)
  | _ =>
      unfold declLawSideToAff at hcomp
      exact declExprToAff_sound p sm hiso [] boxB _ aff absBnd hcomp [] m x hmem hbox (fun _ _ h => by simp at h) (f0 + 1) (by omega)

private theorem declLawSideToQuad_sound (p : DeclProg) (sm : DeclSlotMap) (hiso : allFieldsIsolated sm = true)
    (boxB : Nat) (e : DeclExpr) (Q : List (List Int)) (absBnd : Nat)
    (hcomp : declLawSideToQuad (declStateSlots sm) sm boxB e = some (Q, absBnd))
    (m : Mem) (x : List Int) (hmem : memHasStateVec sm m x)
    (hbox : ∀ k < (declStateSlots sm).length, -(boxB : Int) ≤ x.getD k 0 ∧ x.getD k 0 ≤ (boxB : Int))
    (fuel : Nat) (hfuel : 2 ≤ fuel) :
    let dim := (declStateSlots sm).length + 1
    isRectMat dim dim Q = true ∧
    absBnd ≤ 2147483647 ∧
    (-(absBnd : Int) ≤ quadForm Q (1 :: x) ∧ quadForm Q (1 :: x) ≤ (absBnd : Int)) ∧
    evalDeclExprFull p sm fuel false [] m e = some (i32Bv (quadForm Q (1 :: x))) := by
  let d := (declStateSlots sm).length + 1
  have hfoldQuad : ∀ (v : String) (body : DeclExpr) (rem cur : Nat)
      (accQ resQ : List (List Int)) (accB resB : Nat),
      isRectMat d d accQ = true →
      accB ≤ 2147483647 →
      (-(accB : Int) ≤ quadForm accQ (1 :: x) ∧ quadForm accQ (1 :: x) ≤ (accB : Int)) →
      sumQuadLoop (declStateSlots sm) sm v boxB body rem cur (accQ, accB) = some (resQ, resB) →
      isRectMat d d resQ = true ∧
      resB ≤ 2147483647 ∧
      (-(resB : Int) ≤ quadForm resQ (1 :: x) ∧ quadForm resQ (1 :: x) ≤ (resB : Int)) ∧
      evalDeclFoldLoop
        (fun i a =>
          (evalDeclExprFull p sm (fuel - 1) false (envSet [] v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i)))) m body).map
            (evalDeclSoacOp .add a))
        rem cur (i32Bv (quadForm accQ (1 :: x))) = some (i32Bv (quadForm resQ (1 :: x))) := by
    intro v body rem
    induction rem with
    | zero =>
        intro cur accQ resQ accB resB hrect hle hval hlp
        simp only [sumQuadLoop, Option.some.injEq, Prod.mk.injEq] at hlp
        rcases hlp with ⟨rfl, rfl⟩
        exact ⟨hrect, hle, hval, rfl⟩
    | succ r ih =>
        intro cur accQ resQ accB resB hrect hle hval hlp
        unfold sumQuadLoop at hlp
        cases hitem : declExprToQuad (declStateSlots sm) sm [(v, cur)] boxB body with
        | none => simp [hitem] at hlp
        | some pr =>
            rcases pr with ⟨itemQ, itemB⟩
            rw [hitem] at hlp; dsimp only at hlp
            split at hlp
            · rename_i hsumLe
              have henv1 : ∀ w idx, ([(v, cur)].find? (fun pr => pr.1 == w)).map Prod.snd = some idx →
                  envLookup (envSet [] v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 cur)))) w =
                  some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 idx))) := by
                intro w idx hfw
                by_cases hwv : v = w
                · subst hwv; simp [envLookup, envSet] at hfw ⊢; rw [hfw]
                · simp [List.find?_cons, beq_false_of_ne hwv] at hfw
              rcases declExprToQuad_sound p sm hiso [(v, cur)] boxB body itemQ itemB hitem
                (envSet [] v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 cur)))) m x hmem hbox henv1 (fuel - 1) (by omega)
                with ⟨hrI, hbI, hvalI, hevI⟩
              have haddVal : quadForm (matAdd accQ itemQ) (1 :: x) = quadForm accQ (1 :: x) + quadForm itemQ (1 :: x) :=
                quadForm_matAdd_rect d accQ itemQ (1 :: x) hrect hrI (by simp [d, hmem.1])
              rcases ih (cur + 1) (matAdd accQ itemQ) resQ (accB + itemB) resB
                (isRectMat_matAdd d accQ itemQ hrect hrI) hsumLe (by rw [haddVal]; omega) hlp with ⟨hrR, hrB, hrV, hrEv⟩
              refine ⟨hrR, hrB, hrV, ?_⟩
              simp only [evalDeclFoldLoop, hevI, Option.map_some, evalDeclSoacOp]
              have haddBv := evalBinop_i32_add_exact (quadForm accQ (1 :: x)) (quadForm itemQ (1 :: x))
                (by omega) (by omega) (by omega)
              rw [haddBv, ← haddVal]; exact hrEv
            · simp at hlp
  have hzeroRect : isRectMat d d (List.replicate d (zeroVecInt d)) = true := by
    simp only [isRectMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, List.length_replicate, true_and]
    intro r hr; rcases List.eq_of_mem_replicate hr with rfl; simp [zeroVecInt]
  have hzeroQuad : quadForm (List.replicate d (zeroVecInt d)) (1 :: x) = 0 := by
    unfold quadForm matVecMul
    have hmv : (List.replicate d (zeroVecInt d)).map (fun row => dotIntList row (1 :: x)) = zeroVecInt d := by
      rw [List.map_replicate, dotIntList_zeroVecInt]; rfl
    rw [hmv]
    have hcomm : ∀ (a b : List Int), dotIntList a (zeroVecInt b.length) = 0 := by
      intro a
      induction a with
      | nil => intro _; rfl
      | cons hd tl ih =>
          intro b; cases b with
          | nil => rfl
          | cons _ bt =>
              simp only [List.length_cons, zeroVecInt, List.replicate_succ, dotIntList, Int.mul_zero, Int.zero_add]
              exact ih bt
    have hlen : d = (1 :: x).length := by simp [d, hmem.1]
    rw [hlen]; exact hcomm (1 :: x) (1 :: x)
  have hzeroBv : Val.maskToWidth 32 (BitVec.ofNat 128 0) = i32Bv 0 := by decide
  obtain ⟨f0, rfl⟩ : ∃ f0, fuel = f0 + 1 := ⟨fuel - 1, by omega⟩
  cases e with
  | soacReduce op init src =>
      cases op with
      | add =>
          cases init with
          | lit n0 =>
              cases n0 with
              | zero =>
                  cases src with
                  | forExpr v dom body | soacMap v dom body =>
                      simp only [declLawSideToQuad] at hcomp
                      split at hcomp
                      · simp at hcomp
                      · cases hdc : sm.domainCard dom with
                        | none => simp [hdc] at hcomp
                        | some card =>
                            rw [hdc] at hcomp; dsimp only at hcomp
                            split at hcomp
                            · rcases hfoldQuad v body card 0 (List.replicate d (zeroVecInt d)) Q 0 absBnd
                                hzeroRect (by decide) (by rw [hzeroQuad]; omega) hcomp
                                with ⟨hrR, hrB, hrV, hrEv⟩
                              refine ⟨hrR, hrB, hrV, ?_⟩
                              unfold evalDeclExprFull
                              simp only [declExprIsPureCore, Bool.false_eq_true, ↓reduceIte, hdc, Option.getD_some]
                              have hinit0 : evalDeclExprFull p sm f0 false [] m (.lit 0) = some (i32Bv 0) := by
                                obtain ⟨f1, rfl⟩ : ∃ f1, f0 = f1 + 1 := ⟨f0 - 1, by omega⟩
                                unfold evalDeclExprFull; simp [declExprIsPureCore, evalDeclExpr, hzeroBv]
                              rw [hinit0]; dsimp only
                              simpa [Nat.add_sub_cancel, hzeroQuad] using hrEv
                            · simp at hcomp
                  | _ =>
                      unfold declLawSideToQuad at hcomp
                      exact declExprToQuad_sound p sm hiso [] boxB _ Q absBnd hcomp [] m x hmem hbox (fun _ _ h => by simp at h) (f0 + 1) (by omega)
              | succ _ =>
                  unfold declLawSideToQuad at hcomp
                  exact declExprToQuad_sound p sm hiso [] boxB _ Q absBnd hcomp [] m x hmem hbox (fun _ _ h => by simp at h) (f0 + 1) (by omega)
          | _ =>
              unfold declLawSideToQuad at hcomp
              exact declExprToQuad_sound p sm hiso [] boxB _ Q absBnd hcomp [] m x hmem hbox (fun _ _ h => by simp at h) (f0 + 1) (by omega)
      | _ =>
          unfold declLawSideToQuad at hcomp
          exact declExprToQuad_sound p sm hiso [] boxB _ Q absBnd hcomp [] m x hmem hbox (fun _ _ h => by simp at h) (f0 + 1) (by omega)
  | _ =>
      unfold declLawSideToQuad at hcomp
      exact declExprToQuad_sound p sm hiso [] boxB _ Q absBnd hcomp [] m x hmem hbox (fun _ _ h => by simp at h) (f0 + 1) (by omega)

private theorem listSetAt_length {α : Type} (xs : List α) (k : Nat) (v : α) :
    (listSetAt xs k v).length = xs.length := by
  induction xs generalizing k with
  | nil => simp [listSetAt]
  | cons x rest ih => cases k with | zero => simp [listSetAt] | succ k' => simp [listSetAt, ih]

private theorem listSetAt_getD {α : Type} (xs : List α) (k j : Nat) (v d : α) (hk : k < xs.length) :
    (listSetAt xs k v).getD j d = if j = k then v else xs.getD j d := by
  induction xs generalizing k j with
  | nil => simp at hk
  | cons x rest ih =>
      cases k with
      | zero =>
          cases j with
          | zero => simp [listSetAt]
          | succ j' => simp [listSetAt]
      | succ k' =>
          cases j with
          | zero => simp [listSetAt]
          | succ j' =>
              simp only [listSetAt, List.getD_cons_succ, Nat.succ.injEq]
              exact ih k' j' (by simp at hk; omega)

private theorem listMaxNat_ge (xs : List Nat) (k : Nat) : xs.getD k 0 ≤ listMaxNat xs := by
  have hfold : ∀ (ys : List Nat) (acc : Nat), acc ≤ ys.foldl max acc ∧ ∀ y ∈ ys, y ≤ ys.foldl max acc := by
    intro ys
    induction ys with
    | nil => intro acc; exact ⟨Nat.le_refl _, fun _ h => by cases h⟩
    | cons y rest ih =>
        intro acc
        simp only [List.foldl_cons]
        have h1 := ih (max acc y)
        refine ⟨Nat.le_trans (Nat.le_max_left _ _) h1.1, ?_⟩
        intro z hz
        rcases List.mem_cons.mp hz with rfl | hrest
        · exact Nat.le_trans (Nat.le_max_right _ _) h1.1
        · exact h1.2 z hrest
  by_cases hk : k < xs.length
  · rw [list_getD_eq_getElem_of_lt xs k 0 hk]
    exact (hfold xs 0).2 (xs[k]'hk) (List.getElem_mem hk)
  · simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_none (by omega : xs.length ≤ k), Option.getD_none]
    exact Nat.zero_le _

private theorem addVecInt_getD (u v : List Int) (idx : Nat) (huv : u.length = v.length) (hi : idx < u.length) :
    (addVecInt u v).getD idx 0 = u.getD idx 0 + v.getD idx 0 := by
  induction u generalizing v idx with
  | nil => simp at hi
  | cons a as ihu =>
      cases v with
      | nil => simp at huv
      | cons b bs =>
          cases idx with
          | zero => simp [addVecInt]
          | succ i' =>
              simp only [addVecInt, List.getD_cons_succ]
              exact ihu bs i' (by simp at huv; omega) (by simp at hi; omega)

private theorem affineStep_getD (n : Nat) (Mat : List (List Int)) (bias x0 : List Int) (j : Nat)
    (hMat : isRectMat n n Mat = true) (hbi : bias.length = n) (hj : j < n) :
    (affineStep Mat bias x0).getD j 0 = dotIntList (Mat.getD j (zeroVecInt n)) x0 + bias.getD j 0 := by
  simp only [isRectMat, Bool.and_eq_true, decide_eq_true_eq] at hMat
  have hmvL : (matVecMul Mat x0).length = n := by simp [matVecMul, hMat.1]
  unfold affineStep
  rw [addVecInt_getD (matVecMul Mat x0) bias j (by omega) (by omega)]
  congr 1
  rw [list_getD_eq_getElem_of_lt (matVecMul Mat x0) j 0 (by omega),
      list_getD_eq_getElem_of_lt Mat j (zeroVecInt n) (by omega)]
  simp [matVecMul]

private theorem stepAffineStmts_sound (p : DeclProg) (sm : DeclSlotMap) (hiso : allFieldsIsolated sm = true)
    (exprFuel : Nat) (hf1 : 1 ≤ exprFuel) (x0 : List Int) (hx0 : x0.length = (declStateSlots sm).length) :
    let n := (declStateSlots sm).length
    ∀ (sf : Nat) (sts : List DynStmt)
      (varEnv : List (String × Nat)) (M M' : List (List Int)) (d d' : List Int) (bnds bnds' : List Nat)
      (env env' : Env) (m m' : Mem),
      isRectMat n n M = true → d.length = n → bnds.length = n →
      (∀ j < n, bnds.getD j 0 ≤ 2147483647) →
      memHasStateVec sm m (affineStep M d x0) →
      (∀ j < n, -((bnds.getD j 0 : Nat) : Int) ≤ (affineStep M d x0).getD j 0 ∧
                (affineStep M d x0).getD j 0 ≤ ((bnds.getD j 0 : Nat) : Int)) →
      (∀ v idx, (varEnv.find? (fun pr => pr.1 == v)).map Prod.snd = some idx →
        envLookup env v = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 idx)))) →
      stepAffineStmts (declStateSlots sm) sm sf varEnv sts (M, d, bnds) = some (M', d', bnds') →
      evalDeclDynStmts p sm exprFuel env m sts = some (env', m') →
      isRectMat n n M' = true ∧ d'.length = n ∧ bnds'.length = n ∧
      (∀ j < n, bnds'.getD j 0 ≤ 2147483647) ∧
      memHasStateVec sm m' (affineStep M' d' x0) ∧
      (∀ j < n, -((bnds'.getD j 0 : Nat) : Int) ≤ (affineStep M' d' x0).getD j 0 ∧
                (affineStep M' d' x0).getD j 0 ≤ ((bnds'.getD j 0 : Nat) : Int)) ∧
      (∀ w idx, (varEnv.find? (fun pr => pr.1 == w)).map Prod.snd = some idx →
        envLookup env' w = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 idx)))) := by
  intro n sf
  induction sf with
  | zero =>
      intro _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hstep _
      simp [stepAffineStmts] at hstep
  | succ sf' ih =>
      intro sts varEnv M M' d d' bnds bnds' env env' m m' hM hd hbLen hbLe hmem hxb henv hstep hev
      cases sts with
      | nil =>
          simp only [stepAffineStmts, Option.some.injEq, Prod.mk.injEq] at hstep
          simp only [evalDeclDynStmts, Option.some.injEq, Prod.mk.injEq] at hev
          rcases hstep with ⟨rfl, rfl, rfl⟩
          rcases hev with ⟨rfl, rfl⟩
          exact ⟨hM, hd, hbLen, hbLe, hmem, hxb, henv⟩
      | cons stmt rest =>
          cases stmt with
          | shear tgt op rhs =>
              cases tgt with
              | fieldT fn idxVar =>
                  cases op with
                  | addEq =>
                      unfold stepAffineStmts at hstep; dsimp only at hstep
                      cases hfs : sm.lookupField fn with
                      | none => simp [hfs] at hstep
                      | some fs =>
                          cases hidx : evalStaticSlotIdx sm varEnv (.var idxVar) with
                          | none => simp [hfs, hidx] at hstep
                          | some c =>
                              cases haff : declExprToAff (declStateSlots sm) sm varEnv (listMaxNat bnds) rhs with
                              | none => simp [hfs, hidx, haff] at hstep
                              | some pr =>
                                  rcases pr with ⟨affRhs, bRhs⟩
                                  rw [hfs, hidx, haff] at hstep; dsimp only at hstep
                                  split at hstep
                                  · rename_i hcLt
                                    cases hfk : findDeclStateSlotIdx (declStateSlots sm) fn c with
                                    | none => simp [hfk] at hstep
                                    | some k =>
                                        rw [hfk] at hstep; dsimp only at hstep
                                        split at hstep
                                        · rename_i hsumLe
                                          rcases findDeclStateSlotIdx_spec _ fn c k hfk with ⟨hk, hfn, hci⟩
                                          rcases declStateSlot_lookupField sm hiso k hk with ⟨fs2, hfs2, _, _, hbo, _, _, _⟩
                                          rw [hfn, hfs] at hfs2; injection hfs2 with hfsEq; subst hfsEq
                                          have hisoF : fieldSlotIsolated sm fs = true := by
                                            simp only [allFieldsIsolated, Bool.and_eq_true, List.all_eq_true] at hiso
                                            exact (hiso.1.2 fs (lookupField_mem hfs).1).1.1
                                          simp only [fieldSlotIsolated, Bool.and_eq_true, decide_eq_true_eq] at hisoF
                                          have hpos : 0 < fs.card := hisoF.1.1.1.1.1.1.1
                                          have hbd : fs.off + 4 * fs.card < 2147483648 := hisoF.1.1.1.1.2
                                          -- Evaluate `rhs` using `declExprToAff_sound`
                                          have hboxMax : ∀ j < n, -((listMaxNat bnds : Nat) : Int) ≤ (affineStep M d x0).getD j 0 ∧
                                              (affineStep M d x0).getD j 0 ≤ ((listMaxNat bnds : Nat) : Int) := by
                                            intro j hj
                                            have h1 := hxb j hj
                                            have h2 := listMaxNat_ge bnds j
                                            omega
                                          rcases declExprToAff_sound p sm hiso varEnv (listMaxNat bnds) rhs affRhs bRhs haff
                                            env m (affineStep M d x0) hmem hboxMax henv exprFuel hf1
                                            with ⟨hlenRhs, hbRhsLe, hvalRhs, hevRhs⟩
                                          -- Look up `idxVar` in `env`
                                          have hidxLu : (envLookup env idxVar).bind scalarOf =
                                              some (Val.maskToWidth 32 (BitVec.ofNat 128 c)) := by
                                            simp only [evalStaticSlotIdx] at hidx
                                            split at hidx
                                            · simp at hidx
                                            · rw [henv idxVar c hidx]; rfl
                                          -- Peel `evalDeclDynStmts` on the `shear` statement
                                          unfold evalDeclDynStmts at hev
                                          have hoff : (declElemByteOff fs.off fs.card (Val.maskToWidth 32 (BitVec.ofNat 128 c))).toNat = fs.off + 4 * c :=
                                            declElemByteOff_of_lt fs.off fs.card c hpos hbd hcLt
                                          have hreadK := (hmem.2 k hk).2
                                          rw [hbo, hci] at hreadK
                                          have hshearEq : evalDeclDynStmt p sm exprFuel env m (.shear (.fieldT fn idxVar) .addEq rhs) =
                                              (declWriteI32 m .state (fs.off + 4 * c)
                                                (declWrapAdd32 (i32Bv ((affineStep M d x0).getD k 0)) (i32Bv (evalAff affRhs (affineStep M d x0))))).map
                                                (fun m1 => (env, m1)) := by
                                            unfold evalDeclDynStmt; dsimp only
                                            rw [hfs, hidxLu, hevRhs]; simp only [Option.bind_some, hoff, hreadK]
                                          rw [hshearEq] at hev
                                          cases hw1 : declWriteI32 m .state (fs.off + 4 * c)
                                              (declWrapAdd32 (i32Bv ((affineStep M d x0).getD k 0)) (i32Bv (evalAff affRhs (affineStep M d x0)))) with
                                          | none => rw [hw1] at hev; simp at hev
                                          | some m1 =>
                                              rw [hw1] at hev; simp only [Option.map_some] at hev
                                              -- Now compute the updated `(M1, d1, bnds1)` and check all invariants!
                                              let pb := pullbackAff n M d affRhs
                                              let newRowK := addVecInt (M.getD k (zeroVecInt n)) pb.1
                                              let newBiasK := d.getD k 0 + pb.2
                                              let M1 := listSetAt M k newRowK
                                              let d1 := listSetAt d k newBiasK
                                              let bnds1 := listSetAt bnds k (bnds.getD k 0 + bRhs)
                                              have hM0 := hM
                                              simp only [isRectMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hM0
                                              have hpbLen : pb.1.length = n := by simp [pb, pullbackAff, vecMatMul, matTranspose]
                                              have hrowKLen : (M.getD k (zeroVecInt n)).length = n := by
                                                rw [list_getD_eq_getElem_of_lt M k _ (by omega)]
                                                exact hM0.2 (M[k]'(by omega)) (List.getElem_mem _)
                                              have hnewRowLen : newRowK.length = n := by
                                                rw [addVecInt_length _ _ (by omega), hrowKLen]
                                              have hM1 : isRectMat n n M1 = true := by
                                                simp only [isRectMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq]
                                                refine ⟨by rw [listSetAt_length, hM0.1], ?_⟩
                                                intro r hr
                                                -- Every row of `listSetAt M k newRowK` is either `newRowK` or in `M`
                                                have hmemSet : ∀ (xs : List (List Int)) (idx : Nat) (v : List Int),
                                                    r ∈ listSetAt xs idx v → r = v ∨ r ∈ xs := by
                                                  intro xs; induction xs with
                                                  | nil => intro _ _ h; simp [listSetAt] at h
                                                  | cons hd tl ihx =>
                                                      intro idx v h; cases idx with
                                                      | zero =>
                                                          simp only [listSetAt, List.mem_cons] at h
                                                          rcases h with rfl | ht; exact Or.inl rfl; exact Or.inr (List.mem_cons_of_mem _ ht)
                                                      | succ i' =>
                                                          simp only [listSetAt, List.mem_cons] at h
                                                          rcases h with rfl | ht
                                                          · exact Or.inr (List.mem_cons_self ..)
                                                          · rcases ihx i' v ht with h1 | h2
                                                            · exact Or.inl h1
                                                            · exact Or.inr (List.mem_cons_of_mem _ h2)
                                                rcases hmemSet M k newRowK hr with rfl | hmM
                                                · exact hnewRowLen
                                                · exact hM0.2 r hmM
                                              have hd1 : d1.length = n := by rw [listSetAt_length, hd]
                                              have hb1Len : bnds1.length = n := by rw [listSetAt_length, hbLen]
                                              have hb1Le : ∀ j < n, bnds1.getD j 0 ≤ 2147483647 := by
                                                intro j hj
                                                rw [listSetAt_getD bnds k j _ 0 (by omega)]
                                                split
                                                · exact hsumLe
                                                · exact hbLe j hj
                                              have haffLen : (affineStep M1 d1 x0).length = n := by
                                                unfold affineStep
                                                have hmv : (matVecMul M1 x0).length = n := by
                                                  simp only [isRectMat, Bool.and_eq_true, decide_eq_true_eq] at hM1
                                                  simp [matVecMul, hM1.1]
                                                rw [addVecInt_length _ _ (by omega), hmv]
                                              have haffAt : ∀ j < n, (affineStep M1 d1 x0).getD j 0 =
                                                  if j = k then (affineStep M d x0).getD k 0 + evalAff affRhs (affineStep M d x0)
                                                  else (affineStep M d x0).getD j 0 := by
                                                intro j hj
                                                rw [affineStep_getD n M1 d1 x0 j hM1 hd1 hj,
                                                    affineStep_getD n M d x0 j hM hd hj]
                                                rw [listSetAt_getD M k j newRowK (zeroVecInt n) (by omega),
                                                    listSetAt_getD d k j newBiasK 0 (by omega)]
                                                split
                                                · rename_i hjk; subst hjk
                                                  have hdotNew : dotIntList newRowK x0 =
                                                      dotIntList (M.getD j (zeroVecInt n)) x0 + dotIntList pb.1 x0 := by
                                                    exact dotIntList_add_left _ _ x0 (by rw [hrowKLen, hx0]) (by rw [hpbLen, hx0])
                                                  rw [hdotNew]
                                                  have hpbEq := evalAff_pullbackAff n M d x0 affRhs hM hd hx0 hlenRhs
                                                  rw [hpbEq, affineStep_getD n M d x0 j hM hd hj]
                                                  dsimp only [newBiasK, pb, evalAff, pullbackAff]
                                                  omega
                                                · rfl
                                              have hxb1 : ∀ j < n, -((bnds1.getD j 0 : Nat) : Int) ≤ (affineStep M1 d1 x0).getD j 0 ∧
                                                  (affineStep M1 d1 x0).getD j 0 ≤ ((bnds1.getD j 0 : Nat) : Int) := by
                                                intro j hj
                                                rw [haffAt j hj, listSetAt_getD bnds k j _ 0 (by omega)]
                                                split
                                                · rename_i hjk; subst hjk
                                                  have h1 := hxb j hj
                                                  omega
                                                · exact hxb j hj
                                              have hmem1 : memHasStateVec sm m1 (affineStep M1 d1 x0) := by
                                                refine ⟨haffLen, ?_⟩
                                                intro j hj
                                                have hbj := hxb1 j hj
                                                have hble := hb1Le j hj
                                                refine ⟨by omega, ?_⟩
                                                by_cases hjk : j = k
                                                · subst hjk
                                                  rw [haffAt j hj]; simp only [↓reduceIte]
                                                  rw [hbo, hci]
                                                  rw [declReadI32_writeI32_same m m1 (fs.off + 4 * c) _ hw1]
                                                  have hwrap := declWrapAdd32_i32Bv ((affineStep M d x0).getD j 0)
                                                    (evalAff affRhs (affineStep M d x0))
                                                    (hmem.2 j hj).1 (by omega) (by
                                                      have := hxb j hj; omega)
                                                  rw [hwrap]
                                                  congr 1; apply BitVec.eq_of_toNat_eq
                                                  have hci2 := (clampPack_32_true_exact
                                                    ((affineStep M d x0).getD j 0 + evalAff affRhs (affineStep M d x0))
                                                    (by have := hxb j hj; omega) (by have := hxb j hj; omega)).2
                                                  simp only [Val.maskToWidth, BitVec.toNat_ofNat, hci2]
                                                  rw [Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
                                                · rw [haffAt j hj]; simp only [hjk, ↓reduceIte]
                                                  have hdisj := declStateSlots_disjoint sm hiso k j hk hj (Ne.symm hjk)
                                                  dsimp only at hdisj
                                                  rw [hbo, hci] at hdisj
                                                  rw [declReadI32_writeI32_disj m m1 (fs.off + 4 * c) ((declStateSlots sm)[j]'hj).byteOff _ hw1 hdisj]
                                                  exact (hmem.2 j hj).2
                                              exact ih rest varEnv M1 M' d1 d' bnds1 bnds' env env' m1 m'
                                                hM1 hd1 hb1Len hb1Le hmem1 hxb1 henv hstep hev
                                        · simp at hstep
                                  · simp at hstep
                  | _ => unfold stepAffineStmts at hstep; simp at hstep
              | _ => unfold stepAffineStmts at hstep; simp at hstep
          | forEach v dom body =>
              unfold stepAffineStmts at hstep; dsimp only at hstep
              split at hstep
              · simp at hstep
              · rename_i hni
                cases hdc : sm.domainCard dom with
                | none => simp [hdc] at hstep
                | some card =>
                    rw [hdc] at hstep; dsimp only at hstep
                    split at hstep
                    · rename_i hcardLt
                      cases hlp : stepAffineLoop (fun i cur => stepAffineStmts (declStateSlots sm) sm sf' ((v, i) :: varEnv) body cur) card 0 (M, d, bnds) with
                      | none => simp [hlp] at hstep
                      | some st1 =>
                          rcases st1 with ⟨M1, d1, bnds1⟩
                          rw [hlp] at hstep
                          unfold evalDeclDynStmts at hev
                          unfold evalDeclDynStmt at hev
                          rw [hdc] at hev; dsimp only at hev
                          have hnotIn : varEnv.any (fun pr => pr.1 == v) = false := by
                            simp only [Bool.or_eq_true, not_or] at hni
                            cases hb : varEnv.any (fun pr => pr.1 == v) with
                            | false => rfl | true => exact False.elim (hni.2 hb)
                          have henv0 : ∀ w idx, (varEnv.find? (fun pr => pr.1 == w)).map Prod.snd = some idx →
                              envLookup (envSet env v (.scalar 0)) w = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 idx))) := by
                            intro w idx hfw
                            rcases Option.map_eq_some_iff.mp hfw with ⟨pr, hfind, rfl⟩
                            have hmemPr := List.mem_of_find?_eq_some hfind
                            have hEqW : pr.1 = w := of_decide_eq_true (by simpa using List.find?_some hfind)
                            have hne : v ≠ w := by
                              intro hvw; subst hvw
                              have hany : varEnv.any (fun p => p.1 == v) = true :=
                                List.any_eq_true.mpr ⟨pr, hmemPr, by simp [hEqW]⟩
                              rw [hnotIn] at hany; cases hany
                            unfold envLookup envSet
                            simp only [List.find?_cons, beq_false_of_ne hne]
                            exact henv w pr.2 hfw
                          cases hloopEv : evalDeclCountLoop (fun _ e m0 => evalDeclDynStmts p sm exprFuel e m0 body) v card 0 (envSet env v (.scalar 0)) m with
                          | none => rw [hloopEv] at hev; simp at hev
                          | some res1 =>
                              rcases res1 with ⟨env1, m1⟩
                              rw [hloopEv] at hev; dsimp only at hev
                              -- Prove `stepAffineLoop` matches `evalDeclCountLoop` by induction on `rem`!
                              have hloopSound : ∀ (rem cur : Nat)
                                  (Ma Mb : List (List Int)) (da db : List Int) (ba bb : List Nat)
                                  (ea eb : Env) (ma mb : Mem),
                                  cur + rem < 2147483648 →
                                  isRectMat n n Ma = true → da.length = n → ba.length = n →
                                  (∀ j < n, ba.getD j 0 ≤ 2147483647) →
                                  memHasStateVec sm ma (affineStep Ma da x0) →
                                  (∀ j < n, -((ba.getD j 0 : Nat) : Int) ≤ (affineStep Ma da x0).getD j 0 ∧
                                            (affineStep Ma da x0).getD j 0 ≤ ((ba.getD j 0 : Nat) : Int)) →
                                  (∀ w idx, (((v, cur) :: varEnv).find? (fun pr => pr.1 == w)).map Prod.snd = some idx →
                                    envLookup ea w = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 idx)))) →
                                  stepAffineLoop (fun i cur => stepAffineStmts (declStateSlots sm) sm sf' ((v, i) :: varEnv) body cur) rem cur (Ma, da, ba) = some (Mb, db, bb) →
                                  evalDeclCountLoop (fun _ e m0 => evalDeclDynStmts p sm exprFuel e m0 body) v rem cur ea ma = some (eb, mb) →
                                  isRectMat n n Mb = true ∧ db.length = n ∧ bb.length = n ∧
                                  (∀ j < n, bb.getD j 0 ≤ 2147483647) ∧
                                  memHasStateVec sm mb (affineStep Mb db x0) ∧
                                  (∀ j < n, -((bb.getD j 0 : Nat) : Int) ≤ (affineStep Mb db x0).getD j 0 ∧
                                            (affineStep Mb db x0).getD j 0 ≤ ((bb.getD j 0 : Nat) : Int)) ∧
                                  (∀ w idx, (varEnv.find? (fun pr => pr.1 == w)).map Prod.snd = some idx →
                                    envLookup eb w = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 idx)))) := by
                                intro rem
                                induction rem with
                                | zero =>
                                    intro cur Ma Mb da db ba bb ea eb ma mb _ hMa hda hba hbaLe hma hxba hea hls hle
                                    simp only [stepAffineLoop, Option.some.injEq, Prod.mk.injEq] at hls
                                    simp only [evalDeclCountLoop, Option.some.injEq, Prod.mk.injEq] at hle
                                    rcases hls with ⟨rfl, rfl, rfl⟩; rcases hle with ⟨rfl, rfl⟩
                                    refine ⟨hMa, hda, hba, hbaLe, hma, hxba, ?_⟩
                                    intro w idx hfw
                                    rcases Option.map_eq_some_iff.mp hfw with ⟨pr, hfind, rfl⟩
                                    have hmemPr := List.mem_of_find?_eq_some hfind
                                    have hEqW : pr.1 = w := of_decide_eq_true (by simpa using List.find?_some hfind)
                                    have hne : v ≠ w := by
                                      intro hvw; subst hvw
                                      have hany : varEnv.any (fun p => p.1 == v) = true :=
                                        List.any_eq_true.mpr ⟨pr, hmemPr, by simp [hEqW]⟩
                                      rw [hnotIn] at hany; cases hany
                                    exact hea w pr.2 (by simp [List.find?_cons, beq_false_of_ne hne, hfw])
                                | succ r ihr =>
                                    intro cur Ma Mb da db ba bb ea eb ma mb hcurLt hMa hda hba hbaLe hma hxba hea hls hle
                                    unfold stepAffineLoop at hls
                                    cases hbd1 : stepAffineStmts (declStateSlots sm) sm sf' ((v, cur) :: varEnv) body (Ma, da, ba) with
                                    | none => simp [hbd1] at hls
                                    | some stMid =>
                                        rcases stMid with ⟨Mm, dm, bm⟩
                                        rw [hbd1] at hls
                                        unfold evalDeclCountLoop at hle
                                        cases hevB : evalDeclDynStmts p sm exprFuel ea ma body with
                                        | none => rw [hevB] at hle; simp at hle
                                        | some resM =>
                                            rcases resM with ⟨em, mm⟩
                                            rw [hevB] at hle; dsimp only at hle
                                            rcases ih body ((v, cur) :: varEnv) Ma Mm da dm ba bm ea em ma mm
                                              hMa hda hba hbaLe hma hxba hea hbd1 hevB
                                              with ⟨hMm, hdm, hbm, hbmLe, hmm, hxbm, hem⟩
                                            have hnextVal : (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 cur))
                                                (Val.maskToWidth 32 1#128)).1 = Val.maskToWidth 32 (BitVec.ofNat 128 (cur + 1)) := by
                                              have hcurBv : Val.maskToWidth 32 (BitVec.ofNat 128 cur) = i32Bv (cur : Int) := by
                                                rw [i32Bv_of_nonneg cur (by omega)]; apply BitVec.eq_of_toNat_eq
                                                simp only [Val.maskToWidth, BitVec.toNat_ofNat]
                                                rw [Nat.mod_eq_of_lt (by omega : cur < 2 ^ 128), Nat.mod_eq_of_lt (by omega : cur < 2 ^ 32),
                                                    Nat.mod_eq_of_lt (by omega : cur < 2 ^ 128)]
                                              have honeBv : Val.maskToWidth 32 1#128 = i32Bv 1 := by decide
                                              rw [hcurBv, honeBv, evalBinop_i32_add_exact (cur : Int) 1 (by omega) (by omega) (by omega)]
                                              have hsum : (cur : Int) + 1 = ((cur + 1 : Nat) : Int) := by omega
                                              rw [hsum, i32Bv_of_nonneg (cur + 1) (by omega)]
                                              apply BitVec.eq_of_toNat_eq
                                              simp only [Val.maskToWidth, BitVec.toNat_ofNat]
                                              rw [Nat.mod_eq_of_lt (by omega : cur + 1 < 2 ^ 128), Nat.mod_eq_of_lt (by omega : cur + 1 < 2 ^ 32),
                                                  Nat.mod_eq_of_lt (by omega : cur + 1 < 2 ^ 128)]
                                            have henvNext : ∀ w idx, (((v, cur + 1) :: varEnv).find? (fun pr => pr.1 == w)).map Prod.snd = some idx →
                                                envLookup (envSet em v (.scalar (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 cur)) (Val.maskToWidth 32 1#128)).1)) w =
                                                some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 idx))) := by
                                              intro w idx hfw
                                              rw [hnextVal]
                                              by_cases hwv : v = w
                                              · subst hwv; simp [envLookup, envSet] at hfw ⊢; rw [hfw]
                                              · have hne : (v == w) = false := beq_false_of_ne hwv
                                                simp only [List.find?_cons, hne] at hfw
                                                unfold envLookup envSet; simp only [List.find?_cons, hne]
                                                exact hem w idx (by simp [List.find?_cons, hne, hfw])
                                            exact ihr (cur + 1) Mm Mb dm db bm bb _ eb mm mb (by omega) hMm hdm hbm hbmLe hmm hxbm henvNext hls hle
                              have henvInit : ∀ w idx, (((v, 0) :: varEnv).find? (fun pr => pr.1 == w)).map Prod.snd = some idx →
                                  envLookup (envSet env v (.scalar 0)) w = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 idx))) := by
                                intro w idx hfw
                                by_cases hwv : v = w
                                · subst hwv; simp [envLookup, envSet] at hfw ⊢; subst hfw; decide
                                · have hne : (v == w) = false := beq_false_of_ne hwv
                                  simp only [List.find?_cons, hne] at hfw
                                  exact henv0 w idx hfw
                              rcases hloopSound card 0 M M1 d d1 bnds bnds1 (envSet env v (.scalar 0)) env1 m m1 (by omega) hM hd hbLen hbLe hmem hxb henvInit hlp hloopEv
                                with ⟨hM1, hd1, hb1, hb1Le, hmem1, hxb1, henv1⟩
                              exact ih rest varEnv M1 M' d1 d' bnds1 bnds' env1 env' m1 m'
                                hM1 hd1 hb1 hb1Le hmem1 hxb1 henv1 hstep hev
                    · simp at hstep
          | _ => unfold stepAffineStmts at hstep; simp at hstep

private theorem extractDeclAffineStep_sound (p : DeclProg) (L : MemoryLayout) (sm : DeclSlotMap)
    (hlay : layoutOfDecl p = some (L, sm)) (boxB : Nat) (M : List (List Int)) (d : List Int)
    (hext : extractDeclAffineStep p sm boxB = some (M, d))
    (m m' : Mem) (r : BitVec 128) (x : List Int)
    (hmem : memHasStateVec sm m x)
    (hbox : ∀ k < (declStateSlots sm).length, -(boxB : Int) ≤ x.getD k 0 ∧ x.getD k 0 ≤ (boxB : Int))
    (hstep : evalDeclStep p m = some (m', r)) :
    memHasStateVec sm m' (affineStep M d x) := by
  unfold extractDeclAffineStep at hext; dsimp only at hext
  split at hext
  · simp at hext
  · rename_i hpre
    simp only [Bool.or_eq_true, Bool.not_eq_true', not_or, Bool.not_eq_false] at hpre
    have hiso : allFieldsIsolated sm = true := hpre.1.2
    have hboxLe : boxB ≤ 2147483647 := by
      have : decide (boxB ≤ 2147483647) = true := hpre.2
      exact of_decide_eq_true this
    rcases Option.map_eq_some_iff.mp hext with ⟨⟨M1, d1, b1⟩, hgo, hpair⟩
    injection hpair with hM1 hd1; subst hM1; subst hd1
    let n := (declStateSlots sm).length
    have hxLen : x.length = n := hmem.1
    have hIdRect : isRectMat n n (idMatInt n) = true := by
      simp only [isRectMat, idMatInt, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
        List.length_map, List.length_range, true_and]
      intro row hr; rcases List.mem_map.mp hr with ⟨i, _, rfl⟩; simp [unitVecInt]
    have hIdStep : affineStep (idMatInt n) (zeroVecInt n) x = x := by
      apply List.ext_getElem
      · unfold affineStep
        have hmv : (matVecMul (idMatInt n) x).length = n := by simp [matVecMul, idMatInt]
        have hz : (zeroVecInt n).length = n := by simp [zeroVecInt]
        rw [addVecInt_length _ _ (by omega), hmv, hxLen]
      · intro i hi1 hi2
        have hilt : i < n := by omega
        have hmv : (matVecMul (idMatInt n) x).length = n := by simp [matVecMul, idMatInt]
        have hz : (zeroVecInt n).length = n := by simp [zeroVecInt]
        have hget : (affineStep (idMatInt n) (zeroVecInt n) x)[i]'hi1 =
            (affineStep (idMatInt n) (zeroVecInt n) x).getD i 0 :=
          (list_getD_eq_getElem_of_lt _ i 0 hi1).symm
        rw [hget]
        have haddG : ∀ (u v : List Int) (idx : Nat), u.length = v.length → idx < u.length →
            (addVecInt u v).getD idx 0 = u.getD idx 0 + v.getD idx 0 := by
          intro u; induction u with
          | nil => intro _ _ _ h; simp at h
          | cons a as ihu =>
              intro v idx huv hi; cases v with
              | nil => simp at huv
              | cons b bs =>
                  cases idx with
                  | zero => simp [addVecInt]
                  | succ i' => simp only [addVecInt, List.getD_cons_succ]; exact ihu bs i' (by simp at huv; omega) (by simp at hi; omega)
        unfold affineStep
        rw [haddG _ _ i (by omega) (by omega)]
        rw [list_getD_eq_getElem_of_lt _ i 0 (by omega), list_getD_eq_getElem_of_lt _ i 0 (by omega)]
        simp only [matVecMul, idMatInt, zeroVecInt, List.getElem_map, List.getElem_range, List.getElem_replicate, Int.add_zero]
        rw [dotIntList_unitVecInt n i x hilt hxLen, list_getD_eq_getElem_of_lt x i 0 hi2]
    unfold evalDeclStep at hstep; rw [hlay] at hstep; dsimp only at hstep
    cases htick : declReadI32 m .state 0 with
    | none => simp [htick] at hstep
    | some tick =>
        rw [htick] at hstep; dsimp only at hstep
        cases hwi : evalDeclWorldItems p sm defaultDeclExprFuel tick [] m p.items with
        | none => simp [hwi] at hstep
        | some res =>
            rcases res with ⟨envF, mF⟩
            rw [hwi] at hstep; dsimp only at hstep
            rcases Option.map_eq_some_iff.mp hstep with ⟨m2, hwt, hp⟩
            injection hp with hm2 _; subst hm2
            have hitems : ∀ (items : List WorldItem)
                (Ma Mb : List (List Int)) (da db : List Int) (ba bb : List Nat)
                (ea eb : Env) (ma mb : Mem),
                isRectMat n n Ma = true → da.length = n → ba.length = n →
                (∀ j < n, ba.getD j 0 ≤ 2147483647) →
                memHasStateVec sm ma (affineStep Ma da x) →
                (∀ j < n, -((ba.getD j 0 : Nat) : Int) ≤ (affineStep Ma da x).getD j 0 ∧
                          (affineStep Ma da x).getD j 0 ≤ ((ba.getD j 0 : Nat) : Int)) →
                extractDeclAffineStep.goItems sm (declStateSlots sm) items (Ma, da, ba) = some (Mb, db, bb) →
                evalDeclWorldItems p sm defaultDeclExprFuel tick ea ma items = some (eb, mb) →
                memHasStateVec sm mb (affineStep Mb db x) := by
              intro items
              induction items with
              | nil =>
                  intro Ma Mb da db ba bb ea eb ma mb _ _ _ _ hma _ hgoI hwiI
                  simp only [extractDeclAffineStep.goItems, Option.some.injEq, Prod.mk.injEq] at hgoI
                  simp only [evalDeclWorldItems, Option.some.injEq, Prod.mk.injEq] at hwiI
                  rcases hgoI with ⟨rfl, rfl, rfl⟩; rcases hwiI with ⟨_, rfl⟩; exact hma
              | cons it rest ih =>
                  intro Ma Mb da db ba bb ea eb ma mb hMa hda hba hbaLe hma hxba hgoI hwiI
                  cases it with
                  | dynamicsDecl dd =>
                      unfold extractDeclAffineStep.goItems at hgoI; dsimp only at hgoI
                      split at hgoI
                      · simp at hgoI
                      · rename_i hdynOk
                        simp only [Bool.or_eq_true, Bool.not_eq_true', not_or, Bool.not_eq_false] at hdynOk
                        cases hstB : stepAffineStmts (declStateSlots sm) sm 64 [] dd.body (Ma, da, ba) with
                        | none => simp [hstB] at hgoI
                        | some stMid =>
                            rcases stMid with ⟨Mm, dm, bm⟩
                            rw [hstB] at hgoI
                            unfold evalDeclWorldItems at hwiI
                            have hclk : evalDeclClockCond sm tick ma dd.clk = some 1 := by
                              have h1x := hdynOk.1
                              unfold isUncond1xClock at h1x
                              cases hlc : sm.lookupClock dd.clk with
                              | none => simp [hlc] at h1x
                              | some info =>
                                  rw [hlc] at h1x; simp only [decide_eq_true_eq] at h1x
                                  simp [evalDeclClockCond, hlc, h1x]
                            have hns : dynStmtsNeedsSnapshot dd.body = false := by
                              cases hb : dynStmtsNeedsSnapshot dd.body with
                              | false => rfl | true => exact False.elim (hdynOk.2 hb)
                            rw [hclk] at hwiI; simp only [Option.bind_some, show (1 : BitVec 128) ≠ 0 by decide, ↓reduceIte, hns, Bool.false_eq_true] at hwiI
                            cases hevB : evalDeclDynStmts p sm defaultDeclExprFuel ea ma dd.body with
                            | none => rw [hevB] at hwiI; simp at hwiI
                            | some resM =>
                                rcases resM with ⟨em, mm⟩
                                rw [hevB] at hwiI
                                rcases stepAffineStmts_sound p sm hiso defaultDeclExprFuel (by decide) x hxLen
                                  64 dd.body [] Ma Mm da dm ba bm ea em ma mm
                                  hMa hda hba hbaLe hma hxba (fun _ _ h => by simp at h) hstB hevB
                                  with ⟨hMm, hdm, hbm, hbmLe, hmm, hxbm, _⟩
                                exact ih Mm Mb dm db bm bb em eb mm mb hMm hdm hbm hbmLe hmm hxbm hgoI hwiI
                  | _ =>
                      exact ih Ma Mb da db ba bb ea eb ma mb hMa hda hba hbaLe hma hxba hgoI hwiI
            have hmemF := hitems p.items (idMatInt n) M1 (zeroVecInt n) d1 (List.replicate n boxB) b1 [] envF m mF
              hIdRect (by simp [zeroVecInt]) (by simp)
              (fun j hj => by rw [list_getD_eq_getElem_of_lt _ j 0 (by simp; omega)]; simp [hboxLe])
              (by rw [hIdStep]; exact hmem)
              (fun j hj => by rw [hIdStep, list_getD_eq_getElem_of_lt _ j 0 (by simp; omega)]; simp; exact hbox j hj)
              hgo hwi
            refine ⟨hmemF.1, ?_⟩
            intro k hk
            refine ⟨(hmemF.2 k hk).1, ?_⟩
            rcases declStateSlot_lookupField sm hiso k hk with ⟨_, _, _, _, _, _, hge4, _⟩
            rw [declReadI32_writeI32_disj mF m2 0 ((declStateSlots sm)[k]'hk).byteOff _ hwt (Or.inl (by omega))]
            exact (hmemF.2 k hk).2

private theorem checkFarkasBoxBound_sound (dim : Nat) (invs : List AffTerm) (B : Nat) (x : List Int)
    (hchk : checkFarkasBoxBound dim invs B = true) (hx : x.length = dim)
    (hinv : ∀ inv ∈ invs, 0 ≤ evalAff inv x) :
    ∀ k < dim, -(B : Int) ≤ x.getD k 0 ∧ x.getD k 0 ≤ (B : Int) := by
  simp only [checkFarkasBoxBound, List.all_eq_true, Bool.and_eq_true] at hchk
  have hsingleDot : ∀ (a : List Int) (k : Nat), a.length = dim → k < dim →
      (∀ j < dim, j ≠ k → a.getD j 0 = 0) → dotIntList a x = a.getD k 0 * x.getD k 0 := by
    intro a k ha hk hzero
    rw [dotIntList_eq_sum_range a x (by omega), ha]
    have hsplit : ∀ (m : Nat), m ≤ dim →
        ((List.range m).map (fun i => a.getD i 0 * x.getD i 0)).foldl (· + ·) 0 =
        if k < m then a.getD k 0 * x.getD k 0 else 0 := by
      intro m; induction m with
      | zero => intro _; simp
      | succ r ih =>
          intro hr
          rw [List.range_succ, List.map_append, List.map_singleton, List.foldl_append, List.foldl_cons, List.foldl_nil, ih (by omega)]
          by_cases hrk : r = k
          · subst hrk; simp
          · rw [hzero r (by omega) hrk, Int.zero_mul, Int.add_zero]
            by_cases hkr : k < r
            · have : k < r + 1 := by omega
              simp [hkr, this]
            · have : ¬ k < r + 1 := by omega
              simp [hkr, this]
    simpa [hk] using hsplit dim (Nat.le_refl dim)
  intro k hk
  rcases hchk k (List.mem_range.mpr hk) with ⟨hlo, hhi⟩
  rcases List.any_eq_true.mp hlo with ⟨invLo, hmemLo, hokLo⟩
  rcases List.any_eq_true.mp hhi with ⟨invHi, hmemHi, hokHi⟩
  simp only [isCoordLowerBoundAff, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hokLo
  simp only [isCoordUpperBoundAff, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hokHi
  rcases hokLo with ⟨hloLen, ⟨hloPos, hloZero⟩, hloBias⟩
  rcases hokHi with ⟨hhiLen, ⟨hhiNeg, hhiZero⟩, hhiBias⟩
  have hevLo := hinv invLo hmemLo
  have hevHi := hinv invHi hmemHi
  unfold evalAff at hevLo hevHi
  have hdotLo := hsingleDot invLo.1 k hloLen hk (fun j hj hne => by
    have h := hloZero j (List.mem_range.mpr hj)
    have hb : (j == k) = false := beq_false_of_ne hne
    simpa [hb] using h)
  have hdotHi := hsingleDot invHi.1 k hhiLen hk (fun j hj hne => by
    have h := hhiZero j (List.mem_range.mpr hj)
    have hb : (j == k) = false := beq_false_of_ne hne
    simpa [hb] using h)
  rw [hdotLo] at hevLo; rw [hdotHi] at hevHi
  constructor
  · by_cases hge : -(B : Int) ≤ x.getD k 0
    · exact hge
    · have hlt : x.getD k 0 ≤ -(B : Int) - 1 := by omega
      have hm := Int.mul_le_mul_of_nonneg_left hlt (by omega : 0 ≤ invLo.1.getD k 0)
      have h1 : invLo.1.getD k 0 * (-(B : Int) - 1) = -(invLo.1.getD k 0 * (B : Int)) - invLo.1.getD k 0 := by grind
      omega
  · by_cases hle : x.getD k 0 ≤ (B : Int)
    · exact hle
    · have hgt : (B : Int) + 1 ≤ x.getD k 0 := by omega
      have hm := Int.mul_le_mul_of_nonneg_left hgt (by omega : 0 ≤ -(invHi.1.getD k 0))
      have h1 : -(invHi.1.getD k 0) * ((B : Int) + 1) = (-(invHi.1.getD k 0)) * (B : Int) + (-(invHi.1.getD k 0)) := by grind
      have h2 : -(invHi.1.getD k 0) * x.getD k 0 = -(invHi.1.getD k 0 * x.getD k 0) := by rw [Int.neg_mul]
      omega

private theorem memHasStateVec_of_init (p : DeclProg) (L : MemoryLayout) (sm : DeclSlotMap)
    (hlay : layoutOfDecl p = some (L, sm)) (hiso : allFieldsIsolated sm = true)
    (m0 : Mem) (hinit : memMatchesDeclInit p m0) :
    memHasStateVec sm m0 (declInitStateVec sm) := by
  rcases hinit with ⟨L2, sm2, hlay2, _, _, hinitF⟩
  rw [hlay] at hlay2; injection hlay2 with hpair
  have hsm : sm = sm2 := (Prod.mk.inj hpair).2; subst hsm
  refine ⟨by simp [declInitStateVec], ?_⟩
  intro k hk
  rcases declStateSlot_lookupField sm hiso k hk with ⟨fs, _, hfsMem, hcLt, hbo, hiv, _, _⟩
  have hiso0 := hiso
  simp only [allFieldsIsolated, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hiso0
  have hivLt : fs.initVal < 2147483648 := (hiso0.1.2 fs hfsMem).2
  have hvEq : (declInitStateVec sm).getD k 0 = (fs.initVal : Int) := by
    rw [list_getD_eq_getElem_of_lt _ k 0 (by simp [declInitStateVec]; exact hk)]
    simp [declInitStateVec, hiv]
  rw [hvEq]
  refine ⟨by omega, ?_⟩
  rw [hbo, hinitF fs hfsMem _ hcLt]
  congr 1; rw [i32Bv_of_nonneg fs.initVal (by omega)]
  apply BitVec.eq_of_toNat_eq
  simp only [Val.maskToWidth, BitVec.toNat_ofNat]
  rw [Nat.mod_eq_of_lt (by omega : fs.initVal < 2 ^ 128),
      Nat.mod_eq_of_lt (by omega : fs.initVal < 2 ^ 32),
      Nat.mod_eq_of_lt (by omega : fs.initVal < 2 ^ 128)]

/-- **Theorem 1b (`farkasDecl_evalDeclLaw_sound`)**:
    If `checkFarkasInductiveCert fc = true` AND `checkDeclMatchesFarkas p lawName fc = true`,
    then from ANY `m0` matching `p`'s field initializers (`memMatchesDeclInit p m0`),
    for ALL `t ∈ ℕ` and `evalDeclSteps p m0 t = some (mt, ret)`,
    **`evalDeclLaw p lawName mt = some true`** holds unconditionally! -/
theorem farkasDecl_evalDeclLaw_sound (p : DeclProg) (lawName : String) (fc : FarkasInductiveCert)
    (hfc : checkFarkasInductiveCert fc = true) (hmatch : checkDeclMatchesFarkas p lawName fc = true)
    (m0 : Mem) (hinit : memMatchesDeclInit p m0) :
    ∀ (t : Nat) (mt : Mem) (ret : BitVec 128),
      evalDeclSteps p m0 t = some (mt, ret) →
      evalDeclLaw p lawName mt = some true := by
  unfold checkDeclMatchesFarkas at hmatch
  split at hmatch
  · simp at hmatch
  · rename_i hpre
    simp only [Bool.or_eq_true, Bool.not_eq_true', not_or, Bool.not_eq_false] at hpre
    rcases hinit with ⟨L, sm, hlay, hst, hscr, hinitF⟩
    have hinit' : memMatchesDeclInit p m0 := ⟨L, sm, hlay, hst, hscr, hinitF⟩
    rw [hlay] at hmatch; dsimp only at hmatch
    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hmatch
    rcases hmatch with ⟨⟨⟨⟨⟨⟨hdim, hpos⟩, hBLe⟩, hboxChk⟩, hinitVec⟩, hextMatch⟩, hhasLaw⟩
    cases hext : extractDeclAffineStep p sm (farkasInferBoxBound fc) with
    | none => simp [hext] at hextMatch
    | some md =>
        rcases md with ⟨M, d⟩
        rw [hext] at hextMatch; simp only [decide_eq_true_eq, Bool.and_eq_true, beq_iff_eq] at hextMatch
        rcases hextMatch with ⟨hMeq, hdeq⟩
        have hiso : allFieldsIsolated sm = true := by
          unfold extractDeclAffineStep at hext; dsimp only at hext; split at hext
          · simp at hext
          · rename_i hp; simp only [Bool.or_eq_true, Bool.not_eq_true', not_or, Bool.not_eq_false] at hp; exact hp.1.2
        have hfc0 := hfc
        simp only [checkFarkasInductiveCert, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hfc0
        have hbaseInvs : ∀ inv ∈ fc.invs, 0 ≤ evalAff inv fc.initState := fun inv hm => (hfc0.1.1.2 inv hm).2
        have hinitLen : fc.initState.length = fc.dim := hfc0.1.1.1.2
        -- Induction on `t`: `memHasStateVec sm mt (iterAffineStep fc.stepMat fc.stepBias t fc.initState)`
        have htraj : ∀ (t : Nat) (xCur : List Int) (ma mb : Mem) (ret : BitVec 128),
            xCur.length = fc.dim → (∀ inv ∈ fc.invs, 0 ≤ evalAff inv xCur) →
            memHasStateVec sm ma xCur →
            evalDeclSteps p ma t = some (mb, ret) →
            memHasStateVec sm mb (iterAffineStep fc.stepMat fc.stepBias t xCur) ∧
            (∀ inv ∈ fc.invs, 0 ≤ evalAff inv (iterAffineStep fc.stepMat fc.stepBias t xCur)) ∧
            0 ≤ evalAff fc.law (iterAffineStep fc.stepMat fc.stepBias t xCur) := by
          intro t
          induction t with
          | zero =>
              intro xCur ma mb ret hxL hinvC hma hst0
              unfold evalDeclSteps at hst0
              rcases Option.map_eq_some_iff.mp hst0 with ⟨_, _, hp⟩; injection hp with hm _; subst hm
              exact ⟨hma, hinvC, (farkasInductiveCert_sound fc hfc).1 xCur hxL hinvC 0⟩
          | succ t' ih =>
              intro xCur ma mb ret hxL hinvC hma hst1
              unfold evalDeclSteps at hst1
              cases hs1 : evalDeclStep p ma with
              | none => simp [hs1] at hst1
              | some res =>
                  rcases res with ⟨m1, r1⟩
                  rw [hs1] at hst1; dsimp only at hst1
                  have hboxC := checkFarkasBoxBound_sound fc.dim fc.invs (farkasInferBoxBound fc) xCur hboxChk hxL hinvC
                  have hmem1 := extractDeclAffineStep_sound p L sm hlay (farkasInferBoxBound fc) M d hext ma m1 r1 xCur hma
                    (by rw [← hdim]; exact hboxC) hs1
                  rw [hMeq, hdeq] at hmem1
                  have hnext := farkasInductiveCert_invs fc hfc xCur hxL hinvC 1
                  simp only [iterAffineStep] at hnext
                  cases t' with
                  | zero =>
                      simp only [↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hst1
                      rcases hst1 with ⟨rfl, _⟩
                      exact ⟨by simpa [iterAffineStep] using hmem1,
                             by simpa [iterAffineStep] using hnext.2,
                             by simpa [iterAffineStep] using (farkasInductiveCert_sound fc hfc).1 xCur hxL hinvC 1⟩
                  | succ t'' =>
                      simp only [Nat.succ_ne_zero, ↓reduceIte] at hst1
                      exact ih (affineStep fc.stepMat fc.stepBias xCur) m1 mb ret hnext.1 hnext.2 hmem1 hst1
        have huniq' : (p.items.filter fun it => match it with | .lawDecl ld => ld.name == lawName | _ => false).length = 1 := by
          simpa [hasUniqueLawName, beq_iff_eq] using hpre.2
        rcases findSome_law_unique p.items lawName (fun ld => lawExprMatchesAff (declStateSlots sm) sm (farkasInferBoxBound fc) ld.expr fc.law)
          huniq' hhasLaw with ⟨ld, hfindLd, _, hmatchLd⟩
        intro t mt ret hsteps
        have hmem0 : memHasStateVec sm m0 fc.initState := by
          rw [← hinitVec]; exact memHasStateVec_of_init p L sm hlay hiso m0 hinit'
        rcases htraj t fc.initState m0 mt ret hinitLen hbaseInvs hmem0 hsteps with ⟨hmemT, hinvT, hlawT⟩
        have hboxT := checkFarkasBoxBound_sound fc.dim fc.invs (farkasInferBoxBound fc) _ hboxChk
          (by rw [hmemT.1, hdim]) hinvT
        unfold evalDeclLaw; rw [hlay, hfindLd]; dsimp only
        unfold lawExprMatchesAff at hmatchLd
        cases hle : ld.expr with
        | binop op a b =>
            rw [hle] at hmatchLd
            have hcmpBin : ∀ (opB : DeclBinOp),
                (opB = .le ∨ opB = .ge ∨ opB = .lt ∨ opB = .gt) →
                lawExprMatchesAff (declStateSlots sm) sm (farkasInferBoxBound fc) (.binop opB a b) fc.law = true →
                ((evalDeclExprFull p sm defaultDeclExprFuel false [] mt (.binop opB a b)).map (fun v => v != 0)) = some true := by
              intro opB hopB hml
              unfold lawExprMatchesAff at hml
              rcases hopB with rfl | rfl | rfl | rfl <;> (
                dsimp only at hml
                cases ha : declLawSideToAff (declStateSlots sm) sm (farkasInferBoxBound fc) a with
                | none => simp [ha] at hml
                | some pA =>
                    cases hb : declLawSideToAff (declStateSlots sm) sm (farkasInferBoxBound fc) b with
                    | none => simp [ha, hb] at hml
                    | some pB =>
                        rcases pA with ⟨affA, bA⟩; rcases pB with ⟨affB, bB⟩
                        rw [ha, hb] at hml; simp only [decide_eq_true_eq, beq_iff_eq] at hml
                        rcases declLawSideToAff_sound p sm hiso (farkasInferBoxBound fc) a affA bA ha mt _ hmemT
                          (by rw [← hdim]; exact hboxT) (defaultDeclExprFuel - 1) (by decide)
                          with ⟨hlenA, hbA, hvA, hevA⟩
                        rcases declLawSideToAff_sound p sm hiso (farkasInferBoxBound fc) b affB bB hb mt _ hmemT
                          (by rw [← hdim]; exact hboxT) (defaultDeclExprFuel - 1) (by decide)
                          with ⟨hlenB, hbB, hvB, hevB⟩
                        have hsubEval : evalAff (addVecInt affB.1 (scaleVecInt (-1) affA.1), affB.2 - affA.2) (iterAffineStep fc.stepMat fc.stepBias t fc.initState) =
                            evalAff affB (iterAffineStep fc.stepMat fc.stepBias t fc.initState) - evalAff affA (iterAffineStep fc.stepMat fc.stepBias t fc.initState) := by
                          unfold evalAff
                          rw [dotIntList_add_left _ _ _ (by rw [hlenB, hmemT.1]) (by simp [scaleVecInt, hlenA, hmemT.1]), dotIntList_scale_left]; omega
                        have hsubEval2 : evalAff (addVecInt affA.1 (scaleVecInt (-1) affB.1), affA.2 - affB.2) (iterAffineStep fc.stepMat fc.stepBias t fc.initState) =
                            evalAff affA (iterAffineStep fc.stepMat fc.stepBias t fc.initState) - evalAff affB (iterAffineStep fc.stepMat fc.stepBias t fc.initState) := by
                          unfold evalAff
                          rw [dotIntList_add_left _ _ _ (by rw [hlenA, hmemT.1]) (by simp [scaleVecInt, hlenB, hmemT.1]), dotIntList_scale_left]; omega
                        rw [hml] at hlawT
                        rw [show defaultDeclExprFuel = (defaultDeclExprFuel - 1) + 1 by decide,
                            evalDeclExprFull_binop_eq p sm (defaultDeclExprFuel - 1) (by decide) [] mt _ a b _ _ hevA hevB]
                        simp only [Option.map_some, Option.some.injEq, evalDeclBinOp, declBinOpToCore]
                        have hcmp := evalBinop_i32_cmp_exact (evalAff affA (iterAffineStep fc.stepMat fc.stepBias t fc.initState))
                          (evalAff affB (iterAffineStep fc.stepMat fc.stepBias t fc.initState)) (by omega) (by omega)
                        first
                        | (rw [hcmp.1]; have hok : evalAff affA (iterAffineStep fc.stepMat fc.stepBias t fc.initState) ≤ evalAff affB (iterAffineStep fc.stepMat fc.stepBias t fc.initState) := (by unfold evalAff at hlawT hsubEval ⊢; dsimp only at hlawT hsubEval; omega); simp only [hok, ↓reduceIte]; decide)
                        | (rw [hcmp.2.1]; have hok : evalAff affA (iterAffineStep fc.stepMat fc.stepBias t fc.initState) ≥ evalAff affB (iterAffineStep fc.stepMat fc.stepBias t fc.initState) := (by unfold evalAff at hlawT hsubEval2 ⊢; dsimp only at hlawT hsubEval2; omega); simp only [hok, ↓reduceIte]; decide)
                        | (rw [hcmp.2.2.1]; have hok : evalAff affA (iterAffineStep fc.stepMat fc.stepBias t fc.initState) < evalAff affB (iterAffineStep fc.stepMat fc.stepBias t fc.initState) := (by unfold evalAff at hlawT hsubEval ⊢; dsimp only at hlawT hsubEval; omega); simp only [hok, ↓reduceIte]; decide)
                        | (rw [hcmp.2.2.2]; have hok : evalAff affA (iterAffineStep fc.stepMat fc.stepBias t fc.initState) > evalAff affB (iterAffineStep fc.stepMat fc.stepBias t fc.initState) := (by unfold evalAff at hlawT hsubEval2 ⊢; dsimp only at hlawT hsubEval2; omega); simp only [hok, ↓reduceIte]; decide))
            cases op with
            | le => exact hcmpBin .le (Or.inl rfl) hmatchLd
            | ge => exact hcmpBin .ge (Or.inr (Or.inl rfl)) hmatchLd
            | lt => exact hcmpBin .lt (Or.inr (Or.inr (Or.inl rfl))) hmatchLd
            | gt => exact hcmpBin .gt (Or.inr (Or.inr (Or.inr rfl))) hmatchLd
            | _ => simp [lawExprMatchesAff] at hmatchLd
        | _ => rw [hle] at hmatchLd; simp [lawExprMatchesAff] at hmatchLd

private theorem checkSosDiagDom_sound (dim : Nat) (P : List (List Int)) (x : List Int)
    (hdd : checkSosDiagDom dim P = true) (hx : x.length + 1 = dim) :
    ∀ k < x.length, x.getD k 0 * x.getD k 0 ≤ quadForm P (1 :: x) := by
  have hdd0 := hdd
  simp only [checkSosDiagDom, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hdd0
  rcases hdd0 with ⟨⟨⟨⟨hdim2, hrect⟩, hP00⟩, hsym⟩, hdiag⟩
  have hrect0 := hrect
  simp only [isRectMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hrect0
  let z := 1 :: x
  have hzLen : z.length = dim := by simp [z, hx]
  have hmvLen : (matVecMul P z).length = dim := by simp [matVecMul, hrect0.1]
  -- Expand `quadForm P z = ∑_i ∑_j z[i] * P[i][j] * z[j]`
  have hquadExp : quadForm P z =
      ((List.range dim).map fun i =>
        ((List.range dim).map fun j => z.getD i 0 * (P.getD i []).getD j 0 * z.getD j 0).foldl (· + ·) 0).foldl (· + ·) 0 := by
    unfold quadForm
    rw [dotIntList_eq_sum_range z (matVecMul P z) (by omega), hzLen]
    congr 1; apply List.map_congr_left; intro i hi
    have hilt : i < dim := List.mem_range.mp hi
    have hri : (P.getD i []).length = dim := by
      rw [list_getD_eq_getElem_of_lt P i [] (by omega)]; exact hrect0.2 _ (List.getElem_mem _)
    have hgetM : (matVecMul P z).getD i 0 = ((List.range dim).map fun j => (P.getD i []).getD j 0 * z.getD j 0).foldl (· + ·) 0 := by
      rw [list_getD_eq_getElem_of_lt _ i 0 (by omega), list_getD_eq_getElem_of_lt P i [] (by omega)]
      simp only [matVecMul, List.getElem_map]
      have hri0 : (P[i]'(by omega)).length = dim := hrect0.2 (P[i]'(by omega)) (List.getElem_mem _)
      rw [dotIntList_eq_sum_range _ z (by omega), hri0]
    rw [hgetM]
    have hmulL : ∀ (xs : List Int) (c acc : Int),
        c * xs.foldl (· + ·) acc = (xs.map (fun v => c * v)).foldl (· + ·) (c * acc) := by
      intro xs; induction xs with
      | nil => intro _ _; rfl
      | cons a as ih => intro c acc; simp only [List.foldl_cons, List.map_cons, ih, Int.mul_add]
    have h1 := hmulL ((List.range dim).map fun j => (P.getD i []).getD j 0 * z.getD j 0) (z.getD i 0) 0
    simp only [Int.mul_zero, List.map_map] at h1
    rw [h1]; congr 1; apply List.map_congr_left; intro j _; simp only [Function.comp_apply, Int.mul_assoc]
  -- Bound `2 * quadForm P z ≥ 2 * ∑_{k=0}^{n-1} x[k]^2` using `2 * P[i][j] * z[i] * z[j] ≥ -|P[i][j]| * (z[i]^2 + z[j]^2)`!
  have hsqNN : ∀ (w : Int), 0 ≤ w * w := fun w => by
    by_cases hw : 0 ≤ w
    · exact Int.mul_nonneg hw hw
    · have : w * w = (-w) * (-w) := by grind
      rw [this]; exact Int.mul_nonneg (by omega) (by omega)
  have hfold_add : ∀ (xs : List Int) (acc : Int), xs.foldl (· + ·) acc = acc + xs.foldl (· + ·) 0 := by
    intro xs; induction xs with
    | nil => intro _; simp
    | cons y ys ih => intro acc; simp only [List.foldl_cons, Int.zero_add]; rw [ih (acc + y), ih y]; omega
  have hfold_mono : ∀ (xs ys : List Int) (hlen : xs.length = ys.length),
      (∀ i (hi : i < xs.length), xs[i]'hi ≤ ys[i]'(by omega)) →
      xs.foldl (· + ·) 0 ≤ ys.foldl (· + ·) 0 := by
    intro xs; induction xs with
    | nil => intro ys h _; cases ys with | nil => exact Int.le_refl 0 | cons _ _ => simp at h
    | cons a as ih =>
        intro ys h hle; cases ys with
        | nil => simp at h
        | cons b bs =>
            simp only [List.length_cons, Nat.add_right_cancel_iff] at h
            simp only [List.foldl_cons, Int.zero_add]
            rw [hfold_add as a, hfold_add bs b]
            have h0 : a ≤ b := hle 0 (Nat.zero_lt_succ _)
            have h1 := ih bs h (fun i hi => hle (i + 1) (Nat.succ_lt_succ hi))
            omega
  have hfold_sum : ∀ (m : Nat) (f g : Nat → Int),
      ((List.range m).map (fun i => f i + g i)).foldl (· + ·) 0 =
      ((List.range m).map f).foldl (· + ·) 0 + ((List.range m).map g).foldl (· + ·) 0 := by
    intro m f g; induction m with
    | zero => simp
    | succ r ih =>
        rw [List.range_succ, List.map_append, List.map_singleton, List.foldl_append, List.foldl_cons, List.foldl_nil,
            List.map_append, List.map_singleton, List.foldl_append, List.foldl_cons, List.foldl_nil,
            List.map_append, List.map_singleton, List.foldl_append, List.foldl_cons, List.foldl_nil, ih]
        omega
  have hfold_mulR : ∀ (m : Nat) (f : Nat → Int) (c : Int),
      ((List.range m).map (fun i => f i * c)).foldl (· + ·) 0 =
      ((List.range m).map f).foldl (· + ·) 0 * c := by
    intro m f c; induction m with
    | zero => simp
    | succ r ih =>
        rw [List.range_succ, List.map_append, List.map_singleton, List.foldl_append, List.foldl_cons, List.foldl_nil,
            List.map_append, List.map_singleton, List.foldl_append, List.foldl_cons, List.foldl_nil, ih, Int.add_mul]
  have hfold_scale : ∀ (m : Nat) (f : Nat → Int) (c : Int),
      ((List.range m).map (fun i => c * f i)).foldl (· + ·) 0 =
      c * ((List.range m).map f).foldl (· + ·) 0 := by
    intro m f c; induction m with
    | zero => simp
    | succ r ih =>
        rw [List.range_succ, List.map_append, List.map_singleton, List.foldl_append, List.foldl_cons, List.foldl_nil,
            List.map_append, List.map_singleton, List.foldl_append, List.foldl_cons, List.foldl_nil, ih, Int.mul_add]
  have htermBound : ∀ (a b p : Int), -(Int.ofNat p.natAbs) * (a * a + b * b) ≤ 2 * (a * p * b) := by
    intro a b p
    have hsq1 : 0 ≤ (a - b) * (a - b) := hsqNN (a - b)
    have hsq2 : 0 ≤ (a + b) * (a + b) := hsqNN (a + b)
    have h1 : 2 * (a * b) ≤ a * a + b * b := by
      have : (a - b) * (a - b) = a * a - 2 * (a * b) + b * b := by grind
      omega
    have h2 : -(a * a + b * b) ≤ 2 * (a * b) := by
      have : (a + b) * (a + b) = a * a + 2 * (a * b) + b * b := by grind
      omega
    by_cases hp : 0 ≤ p
    · have habs : (Int.ofNat p.natAbs) = p := Int.natAbs_of_nonneg hp
      rw [habs]
      have hm := Int.mul_le_mul_of_nonneg_left h2 hp
      have he1 : p * -(a * a + b * b) = -p * (a * a + b * b) := by grind
      have he2 : p * (2 * (a * b)) = 2 * (a * p * b) := by grind
      rw [he1, he2] at hm; exact hm
    · have habs : (Int.ofNat p.natAbs) = -p := Int.ofNat_natAbs_of_nonpos (by omega)
      rw [habs]
      have hm := Int.mul_le_mul_of_nonneg_left h1 (by omega : 0 ≤ -p)
      have he1 : (-p) * (2 * (a * b)) = -(2 * (a * p * b)) := by grind
      have he2 : (-p) * (a * a + b * b) = -(-(-p) * (a * a + b * b)) := by grind
      rw [he1, he2] at hm; omega
  -- Peel `i = 0` and `j = 0` from `quadForm P z` using `P[0][j] = P[i][0] = 0`!
  let n := dim - 1
  have hdimEq : dim = n + 1 := by omega
  have hpeelRange : ∀ (f : Nat → Int),
      ((List.range (n + 1)).map f).foldl (· + ·) 0 =
      f 0 + ((List.range n).map (fun k => f (k + 1))).foldl (· + ·) 0 := by
    intro f
    have hcons : ∀ k, List.range (k + 1) = 0 :: (List.range k).map (· + 1) := by
      intro k; induction k with
      | zero => rfl
      | succ m ihm =>
          conv => lhs; rw [List.range_succ, ihm]
          rw [List.range_succ, List.map_append, List.map_singleton]; rfl
    rw [hcons n, List.map_cons, List.foldl_cons, Int.zero_add, hfold_add, List.map_map]
    rfl
  have hquadSplit : quadForm P z = (P.getD 0 []).getD 0 0 +
      ((List.range n).map fun i =>
        ((List.range n).map fun j => z.getD (i + 1) 0 * (P.getD (i + 1) []).getD (j + 1) 0 * z.getD (j + 1) 0).foldl (· + ·) 0).foldl (· + ·) 0 := by
    rw [hquadExp, hdimEq, hpeelRange]
    congr 1
    · rw [hpeelRange]
      have hz0 : z.getD 0 0 = 1 := rfl
      have hrest0 : ((List.range n).map fun j => z.getD 0 0 * (P.getD 0 []).getD (j + 1) 0 * z.getD (j + 1) 0).foldl (· + ·) 0 = 0 := by
        have hzero : ∀ (ys : List Int), (∀ y ∈ ys, y = 0) → ys.foldl (· + ·) 0 = 0 := by
          intro ys; induction ys with
          | nil => intro _; rfl
          | cons y tl ihy =>
              intro h; simp only [List.foldl_cons, h y (by simp), Int.add_zero]
              exact ihy (fun u hu => h u (by simp [hu]))
        apply hzero; intro y hy
        rcases List.mem_map.mp hy with ⟨j, hj, rfl⟩
        have h0j := (hdiag j (by simpa [n] using hj)).1.1
        rw [h0j]; simp
      rw [hrest0, hz0]; omega
    · congr 1; apply List.map_congr_left; intro i hi
      rw [hpeelRange]
      have hi0 := (hdiag i (by simpa [n] using hi)).1.2
      rw [hi0]; simp
  -- Now prove `2 * ∑_i ∑_j z[i+1] P[i+1][j+1] z[j+1] ≥ 2 * ∑_i z[i+1]^2`!
  let F : Nat → Nat → Int := fun i j =>
    if i = j then 2 * (P.getD (i + 1) []).getD (i + 1) 0 * (z.getD (i + 1) 0 * z.getD (i + 1) 0)
    else -(Int.ofNat ((P.getD (i + 1) []).getD (j + 1) 0).natAbs) *
          (z.getD (i + 1) 0 * z.getD (i + 1) 0 + z.getD (j + 1) 0 * z.getD (j + 1) 0)
  have h2le :
      ((List.range n).map fun i => ((List.range n).map fun j => F i j).foldl (· + ·) 0).foldl (· + ·) 0 ≤
      2 * ((List.range n).map fun i =>
        ((List.range n).map fun j => z.getD (i + 1) 0 * (P.getD (i + 1) []).getD (j + 1) 0 * z.getD (j + 1) 0).foldl (· + ·) 0).foldl (· + ·) 0 := by
    rw [← hfold_scale]
    apply hfold_mono _ _ (by simp)
    intro i hi
    simp only [List.getElem_map, List.getElem_range]
    rw [← hfold_scale]
    apply hfold_mono _ _ (by simp)
    intro j hj
    simp only [List.getElem_map, List.getElem_range]
    dsimp only [F]
    split
    · rename_i hij; subst hij; grind
    · exact htermBound _ _ _
  -- Simplify `∑_i ∑_j F i j = 2 * ∑_i (diag_i - offSum_i) * z[i+1]^2` using symmetry `|P[i+1][j+1]| = |P[j+1][i+1]|`!
  let absOff : Nat → Nat → Int := fun i j =>
    if j + 1 == i + 1 then (0 : Int) else Int.ofNat ((P.getD (i + 1) []).getD (j + 1) 0).natAbs
  have hFsplit : ∀ i j, F i j =
      ((if i = j then 2 * (P.getD (i + 1) []).getD (i + 1) 0 else -absOff i j) * (z.getD (i + 1) 0 * z.getD (i + 1) 0)) +
      ((-absOff i j) * (z.getD (j + 1) 0 * z.getD (j + 1) 0)) := by
    intro i j
    dsimp only [F, absOff]
    by_cases hij : i = j
    · subst hij; simp
    · have hne : (j + 1 == i + 1) = false := beq_false_of_ne (by omega)
      simp only [hij, ↓reduceIte, hne, Bool.false_eq_true]
      grind
  have hFsum :
      ((List.range n).map fun i => ((List.range n).map fun j => F i j).foldl (· + ·) 0).foldl (· + ·) 0 =
      ((List.range n).map fun i =>
        2 * ((P.getD (i + 1) []).getD (i + 1) 0 - ((List.range n).map (fun j => absOff i j)).foldl (· + ·) 0) *
        (z.getD (i + 1) 0 * z.getD (i + 1) 0)).foldl (· + ·) 0 := by
    have h1 : ∀ i, ((List.range n).map fun j => F i j).foldl (· + ·) 0 =
        ((List.range n).map fun j => (if i = j then 2 * (P.getD (i + 1) []).getD (i + 1) 0 else -absOff i j) * (z.getD (i + 1) 0 * z.getD (i + 1) 0)).foldl (· + ·) 0 +
        ((List.range n).map fun j => (-absOff i j) * (z.getD (j + 1) 0 * z.getD (j + 1) 0)).foldl (· + ·) 0 := by
      intro i
      rw [← hfold_sum]
      congr 1; apply List.map_congr_left; intro j _; exact hFsplit i j
    have houter : ((List.range n).map fun i => ((List.range n).map fun j => F i j).foldl (· + ·) 0).foldl (· + ·) 0 =
        ((List.range n).map fun i =>
          ((List.range n).map fun j => (if i = j then 2 * (P.getD (i + 1) []).getD (i + 1) 0 else -absOff i j) * (z.getD (i + 1) 0 * z.getD (i + 1) 0)).foldl (· + ·) 0).foldl (· + ·) 0 +
        ((List.range n).map fun i =>
          ((List.range n).map fun j => (-absOff i j) * (z.getD (j + 1) 0 * z.getD (j + 1) 0)).foldl (· + ·) 0).foldl (· + ·) 0 := by
      rw [← hfold_sum]; congr 1; apply List.map_congr_left; intro i _; exact h1 i
    rw [houter]
    -- Commute double sum on the second term & use symmetry `absOff j i = absOff i j`!
    rw [foldl_add_comm_range n n (fun i j => (-absOff i j) * (z.getD (j + 1) 0 * z.getD (j + 1) 0))]
    rw [← hfold_sum]
    congr 1; apply List.map_congr_left; intro i hi
    have hiLt : i < n := List.mem_range.mp hi
    rw [hfold_mulR, hfold_mulR, ← Int.add_mul]
    congr 1
    have hdiagSplit : ((List.range n).map fun j => if i = j then 2 * (P.getD (i + 1) []).getD (i + 1) 0 else -absOff i j).foldl (· + ·) 0 =
        2 * (P.getD (i + 1) []).getD (i + 1) 0 + ((List.range n).map fun j => -absOff i j).foldl (· + ·) 0 := by
      have hsub : ∀ (m : Nat), m ≤ n →
          ((List.range m).map fun j => if i = j then 2 * (P.getD (i + 1) []).getD (i + 1) 0 else -absOff i j).foldl (· + ·) 0 =
          (if i < m then 2 * (P.getD (i + 1) []).getD (i + 1) 0 else 0) +
          ((List.range m).map fun j => -absOff i j).foldl (· + ·) 0 := by
        intro m; induction m with
        | zero => intro _; simp
        | succ r ihr =>
            intro hr
            rw [List.range_succ, List.map_append, List.map_singleton, List.foldl_append, List.foldl_cons, List.foldl_nil,
                List.map_append, List.map_singleton, List.foldl_append, List.foldl_cons, List.foldl_nil, ihr (by omega)]
            by_cases hir : i = r
            · subst hir; have h0 : absOff i i = 0 := by simp [absOff]
              simp only [Nat.lt_irrefl, ↓reduceIte, Nat.lt_succ_self, h0, Int.neg_zero, Int.add_zero, Int.zero_add]
              exact Int.add_comm _ _
            · have : (i < r) ↔ (i < r + 1) := by omega
              by_cases hlt : i < r
              · have hlt2 : i < r + 1 := by omega
                simp only [hir, hlt, hlt2, ↓reduceIte]; omega
              · have hlt2 : ¬ i < r + 1 := by omega
                simp only [hir, hlt, hlt2, ↓reduceIte]; omega
      simpa [hiLt] using hsub n (Nat.le_refl n)
    have hsymAbs : ((List.range n).map fun j => -absOff j i).foldl (· + ·) 0 =
        ((List.range n).map fun j => -absOff i j).foldl (· + ·) 0 := by
      congr 1; apply List.map_congr_left; intro j hj
      have hjLt : j < n := List.mem_range.mp hj
      dsimp only [absOff]
      by_cases hij : i = j
      · subst hij; simp
      · have hb1 : (i + 1 == j + 1) = false := beq_false_of_ne (by omega)
        have hb2 : (j + 1 == i + 1) = false := beq_false_of_ne (by omega)
        simp only [hb1, hb2, Bool.false_eq_true, ↓reduceIte]
        have hs := hsym (j + 1) (List.mem_range.mpr (by omega)) (i + 1) (List.mem_range.mpr (by omega))
        rw [hs]
    have hnegFold : ((List.range n).map fun j => -absOff i j).foldl (· + ·) 0 =
        -((List.range n).map fun j => absOff i j).foldl (· + ·) 0 := by
      have hsc := hfold_scale n (fun j => absOff i j) (-1)
      have h1 : ((List.range n).map fun j => -absOff i j) = ((List.range n).map fun j => (-1) * absOff i j) := by
        apply List.map_congr_left; intro j _; omega
      rw [h1, hsc]; omega
    rw [hdiagSplit, hsymAbs, hnegFold]; omega
  -- Finally, each summand is `≥ 2 * z[i+1]^2 ≥ 0`, so the sum is `≥ 2 * z[k+1]^2`!
  have hgeTerm : ∀ k < n, 2 * (z.getD (k + 1) 0 * z.getD (k + 1) 0) ≤
      ((List.range n).map fun i =>
        2 * ((P.getD (i + 1) []).getD (i + 1) 0 - ((List.range n).map (fun j => absOff i j)).foldl (· + ·) 0) *
        (z.getD (i + 1) 0 * z.getD (i + 1) 0)).foldl (· + ·) 0 := by
    intro k hk
    have hnn : ∀ i < n,
        2 * (z.getD (i + 1) 0 * z.getD (i + 1) 0) ≤
        2 * ((P.getD (i + 1) []).getD (i + 1) 0 - ((List.range n).map (fun j => absOff i j)).foldl (· + ·) 0) *
          (z.getD (i + 1) 0 * z.getD (i + 1) 0) := by
      intro i hi
      have hdi : 1 ≤ (P.getD (i + 1) []).getD (i + 1) 0 - ((List.range n).map (fun j => absOff i j)).foldl (· + ·) 0 :=
        (hdiag i (List.mem_range.mpr (by simpa [n] using hi))).2
      have hsq : 0 ≤ z.getD (i + 1) 0 * z.getD (i + 1) 0 := hsqNN _
      exact Int.mul_le_mul_of_nonneg_right (by omega) hsq
    have hall : ∀ (m : Nat), m ≤ n →
        (if k < m then 2 * (z.getD (k + 1) 0 * z.getD (k + 1) 0) else 0) ≤
        ((List.range m).map fun i =>
          2 * ((P.getD (i + 1) []).getD (i + 1) 0 - ((List.range n).map (fun j => absOff i j)).foldl (· + ·) 0) *
          (z.getD (i + 1) 0 * z.getD (i + 1) 0)).foldl (· + ·) 0 := by
      intro m; induction m with
      | zero => intro _; simp
      | succ r ihr =>
          intro hr
          rw [List.range_succ, List.map_append, List.map_singleton, List.foldl_append, List.foldl_cons, List.foldl_nil]
          have hprev := ihr (by omega)
          have hrNN := hnn r (by omega)
          have hsqR : 0 ≤ z.getD (r + 1) 0 * z.getD (r + 1) 0 := hsqNN _
          by_cases hkr : k < r
          · have hkr2 : k < r + 1 := by omega
            simp only [hkr, hkr2, ↓reduceIte] at hprev ⊢; omega
          · by_cases heq : k = r
            · subst heq; simp only [Nat.lt_irrefl, ↓reduceIte, Nat.lt_succ_self] at hprev ⊢; omega
            · have hkr2 : ¬ k < r + 1 := by omega
              simp only [hkr, hkr2, ↓reduceIte] at hprev ⊢; omega
    simpa [hk] using hall n (Nat.le_refl n)
  intro k hk
  have hkN : k < n := by omega
  have hzk : z.getD (k + 1) 0 = x.getD k 0 := rfl
  have h1 := hgeTerm k hkN
  rw [← hFsum] at h1
  have h2 := Int.le_trans h1 h2le
  rw [hzk] at h2
  rw [hquadSplit]; omega

private theorem sq_le_imp_box (v : Int) (B : Nat) (h : v * v ≤ (B : Int) * (B : Int)) :
    -(B : Int) ≤ v ∧ v ≤ (B : Int) := by
  constructor
  · by_cases hge : -(B : Int) ≤ v
    · exact hge
    · have h1 : (B : Int) + 1 ≤ -v := by omega
      have h2 : ((B : Int) + 1) * ((B : Int) + 1) ≤ (-v) * (-v) :=
        Int.mul_le_mul h1 h1 (by omega) (by omega)
      have h3 : (-v) * (-v) = v * v := by grind
      have h4 : ((B : Int) + 1) * ((B : Int) + 1) = (B : Int) * (B : Int) + 2 * (B : Int) + 1 := by grind
      omega
  · by_cases hle : v ≤ (B : Int)
    · exact hle
    · have h1 : (B : Int) + 1 ≤ v := by omega
      have h2 : ((B : Int) + 1) * ((B : Int) + 1) ≤ v * v :=
        Int.mul_le_mul h1 h1 (by omega) (by omega)
      have h3 : ((B : Int) + 1) * ((B : Int) + 1) = (B : Int) * (B : Int) + 2 * (B : Int) + 1 := by grind
      omega

private theorem matVecMul_liftAffineToMat (n : Nat) (M : List (List Int)) (d x : List Int)
    (hM : isRectMat n n M = true) (hd : d.length = n) (hx : x.length = n) :
    matVecMul (liftAffineToMat n M d) (1 :: x) = 1 :: affineStep M d x := by
  simp only [isRectMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hM
  unfold liftAffineToMat matVecMul affineStep
  simp only [List.map_cons, dotIntList, Int.one_mul]
  congr 1
  · have := dotIntList_zeroVecInt n x; unfold zeroVecInt at this; omega
  · have hzip : ∀ (bs : List Int) (rows : List (List Int)), bs.length = rows.length →
        (List.zipWith (fun b row => b :: row) bs rows).map (fun r => dotIntList r (1 :: x)) =
        addVecInt (rows.map (fun row => dotIntList row x)) bs := by
      intro bs; induction bs with
      | nil => intro rows h; cases rows with | nil => rfl | cons _ _ => simp at h
      | cons b restB ih =>
          intro rows h; cases rows with
          | nil => simp at h
          | cons row restR =>
              simp only [List.length_cons, Nat.add_right_cancel_iff] at h
              simp only [List.zipWith_cons_cons, List.map_cons, addVecInt, dotIntList, Int.mul_one, ih restR h]
              congr 1; omega
    exact hzip d M (by omega)

/-- **Theorem 2b (`sosDecl_evalDeclLaw_sound`)**:
    If `checkSosLyapunovCert sc = true` AND `checkDeclMatchesSos p lawName sc = true`,
    then from ANY `m0` matching `p`'s field initializers (`memMatchesDeclInit p m0`),
    for ALL `t ∈ ℕ` and `evalDeclSteps p m0 t = some (mt, ret)`,
    **`evalDeclLaw p lawName mt = some true`** holds unconditionally! -/
theorem sosDecl_evalDeclLaw_sound (p : DeclProg) (lawName : String) (sc : SosLyapunovCert)
    (hsc : checkSosLyapunovCert sc = true) (hmatch : checkDeclMatchesSos p lawName sc = true)
    (m0 : Mem) (hinit : memMatchesDeclInit p m0) :
    ∀ (t : Nat) (mt : Mem) (ret : BitVec 128),
      evalDeclSteps p m0 t = some (mt, ret) →
      evalDeclLaw p lawName mt = some true := by
  unfold checkDeclMatchesSos at hmatch
  split at hmatch
  · simp at hmatch
  · rename_i hpre
    simp only [Bool.or_eq_true, Bool.not_eq_true', not_or, Bool.not_eq_false] at hpre
    rcases hinit with ⟨L, sm, hlay, hst, hscr, hinitF⟩
    have hinit' : memMatchesDeclInit p m0 := ⟨L, sm, hlay, hst, hscr, hinitF⟩
    rw [hlay] at hmatch; dsimp only at hmatch
    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hmatch
    rcases hmatch with ⟨⟨⟨⟨⟨⟨⟨hdim, hpos⟩, hbvNN⟩, hBLe⟩, hdd⟩, hz0Eq⟩, hextMatch⟩, hhasLaw⟩
    cases hext : extractDeclAffineStep p sm (sosInferBoxBound sc) with
    | none => simp [hext] at hextMatch
    | some md =>
        rcases md with ⟨M, d⟩
        rw [hext] at hextMatch; simp only [decide_eq_true_eq] at hextMatch
        have hiso : allFieldsIsolated sm = true := by
          unfold extractDeclAffineStep at hext; dsimp only at hext; split at hext
          · simp at hext
          · rename_i hp; simp only [Bool.or_eq_true, Bool.not_eq_true', not_or, Bool.not_eq_false] at hp; exact hp.1.2
        have hMdShape : isRectMat (declStateSlots sm).length (declStateSlots sm).length M = true ∧
            d.length = (declStateSlots sm).length := by
          have hscT : isRectMat sc.dim sc.dim sc.T = true := by
            simp only [checkSosLyapunovCert, Bool.and_eq_true] at hsc; exact hsc.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
          rw [← hextMatch] at hscT
          simp only [isRectMat, liftAffineToMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
            List.length_cons, List.length_zipWith, hdim, Nat.add_right_cancel_iff] at hscT
          have hlenGo : ∀ items (Ma Mb : List (List Int)) (da db : List Int) (ba bb : List Nat),
              Ma.length = (declStateSlots sm).length → da.length = (declStateSlots sm).length →
              extractDeclAffineStep.goItems sm (declStateSlots sm) items (Ma, da, ba) = some (Mb, db, bb) →
              Mb.length = (declStateSlots sm).length ∧ db.length = (declStateSlots sm).length := by
            have hstLen : ∀ sf sts varEnv (Ma Mb : List (List Int)) (da db : List Int) (ba bb : List Nat),
                Ma.length = (declStateSlots sm).length → da.length = (declStateSlots sm).length →
                stepAffineStmts (declStateSlots sm) sm sf varEnv sts (Ma, da, ba) = some (Mb, db, bb) →
                Mb.length = (declStateSlots sm).length ∧ db.length = (declStateSlots sm).length := by
              intro sf; induction sf with
              | zero => intro _ _ _ _ _ _ _ _ _ _ hs; simp [stepAffineStmts] at hs
              | succ sf' ih =>
                  intro sts varEnv Ma Mb da db ba bb hMa hda hs
                  cases sts with
                  | nil => simp [stepAffineStmts] at hs; rcases hs with ⟨rfl, rfl, rfl⟩; exact ⟨hMa, hda⟩
                  | cons st rest =>
                      cases st with
                      | shear tgt op rhs =>
                          cases tgt with
                          | fieldT fn ix =>
                              cases op with
                              | addEq =>
                                  unfold stepAffineStmts at hs; dsimp only at hs
                                  cases h1 : sm.lookupField fn with
                                  | none => simp [h1] at hs
                                  | some fs =>
                                      cases h2 : evalStaticSlotIdx sm varEnv (.var ix) with
                                      | none => simp [h1, h2] at hs
                                      | some c =>
                                          cases h3 : declExprToAff (declStateSlots sm) sm varEnv (listMaxNat ba) rhs with
                                          | none => simp [h1, h2, h3] at hs
                                          | some pr =>
                                              rw [h1, h2, h3] at hs; dsimp only at hs
                                              split at hs
                                              · cases h4 : findDeclStateSlotIdx (declStateSlots sm) fn c with
                                                | none => simp [h4] at hs
                                                | some k =>
                                                    rw [h4] at hs; dsimp only at hs
                                                    split at hs
                                                    · exact ih rest varEnv _ Mb _ db _ bb (by rw [listSetAt_length, hMa]) (by rw [listSetAt_length, hda]) hs
                                                    · simp at hs
                                              · simp at hs
                              | xorEq => unfold stepAffineStmts at hs; simp at hs
                          | varT _ | entityT _ _ _ => unfold stepAffineStmts at hs; simp at hs
                      | forEach v dom body =>
                          unfold stepAffineStmts at hs; dsimp only at hs
                          split at hs
                          · simp at hs
                          · cases h1 : sm.domainCard dom with
                            | none => simp [h1] at hs
                            | some card =>
                                rw [h1] at hs; dsimp only at hs
                                split at hs
                                · cases hlp : stepAffineLoop (fun i cur => stepAffineStmts (declStateSlots sm) sm sf' ((v, i) :: varEnv) body cur) card 0 (Ma, da, ba) with
                                  | none => simp [hlp] at hs
                                  | some stM =>
                                      rcases stM with ⟨Mm, dm, bm⟩; rw [hlp] at hs
                                      have hl : ∀ rem cur (M0 M1 : List (List Int)) (d0 d1 : List Int) (b0 b1 : List Nat),
                                          M0.length = (declStateSlots sm).length → d0.length = (declStateSlots sm).length →
                                          stepAffineLoop (fun i cur => stepAffineStmts (declStateSlots sm) sm sf' ((v, i) :: varEnv) body cur) rem cur (M0, d0, b0) = some (M1, d1, b1) →
                                          M1.length = (declStateSlots sm).length ∧ d1.length = (declStateSlots sm).length := by
                                        intro rem; induction rem with
                                        | zero => intro _ _ _ _ _ _ _ h1 h2 h; simp [stepAffineLoop] at h; rcases h with ⟨rfl, rfl, rfl⟩; exact ⟨h1, h2⟩
                                        | succ r ihr =>
                                            intro cur M0 M1 d0 d1 b0 b1 h1 h2 h
                                            unfold stepAffineLoop at h
                                            cases hb : stepAffineStmts (declStateSlots sm) sm sf' ((v, cur) :: varEnv) body (M0, d0, b0) with
                                            | none => simp [hb] at h
                                            | some sm0 =>
                                                rcases sm0 with ⟨Mi, di, bi⟩; rw [hb] at h
                                                have hmid := ih body ((v, cur) :: varEnv) M0 Mi d0 di b0 bi h1 h2 hb
                                                exact ihr (cur + 1) Mi M1 di d1 bi b1 hmid.1 hmid.2 h
                                      have hm := hl card 0 Ma Mm da dm ba bm hMa hda hlp
                                      exact ih rest varEnv Mm Mb dm db bm bb hm.1 hm.2 hs
                                · simp at hs
                      | _ => unfold stepAffineStmts at hs; simp at hs
            intro items; induction items with
            | nil => intro Ma Mb da db ba bb h1 h2 h; simp [extractDeclAffineStep.goItems] at h; rcases h with ⟨rfl, rfl, rfl⟩; exact ⟨h1, h2⟩
            | cons it rest ih =>
                intro Ma Mb da db ba bb h1 h2 h
                cases it with
                | dynamicsDecl dd =>
                    unfold extractDeclAffineStep.goItems at h; dsimp only at h
                    split at h
                    · simp at h
                    · cases hs : stepAffineStmts (declStateSlots sm) sm 64 [] dd.body (Ma, da, ba) with
                      | none => simp [hs] at h
                      | some stM =>
                          rcases stM with ⟨Mm, dm, bm⟩; rw [hs] at h
                          have hm := hstLen 64 dd.body [] Ma Mm da dm ba bm h1 h2 hs
                          exact ih Mm Mb dm db bm bb hm.1 hm.2 h
                | _ => exact ih Ma Mb da db ba bb h1 h2 h
          have hMdLen : M.length = (declStateSlots sm).length ∧ d.length = (declStateSlots sm).length := by
            unfold extractDeclAffineStep at hext; dsimp only at hext; split at hext
            · simp at hext
            · rcases Option.map_eq_some_iff.mp hext with ⟨⟨M1, d1, b1⟩, hgo, hp⟩
              injection hp with h1 h2; subst h1; subst h2
              exact hlenGo p.items _ M1 _ d1 _ b1 (by simp [idMatInt]) (by simp [zeroVecInt]) hgo
          refine ⟨?_, hMdLen.2⟩
          simp only [isRectMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq]
          refine ⟨hMdLen.1, ?_⟩
          intro row hrow
          rcases List.getElem_of_mem hrow with ⟨i, hi, rfl⟩
          have hiD : i < d.length := by omega
          have hmemZip : (d[i]'hiD :: M[i]'hi) ∈ List.zipWith (fun b r => b :: r) d M := by
            rw [List.mem_iff_getElem]
            refine ⟨i, by simp; omega, by simp⟩
          have hrLen := hscT.2 _ (List.mem_cons_of_mem _ hmemZip)
          simp at hrLen; omega
        have hbvSq : sc.boundV ≤ (sosInferBoxBound sc : Int) * (sosInferBoxBound sc : Int) := by
          unfold sosInferBoxBound
          by_cases h0 : sc.boundV ≤ 0
          · simp [h0]
          · simp only [h0, ↓reduceIte]
            have hsq : sc.boundV.toNat < (Nat.sqrt sc.boundV.toNat + 1) * (Nat.sqrt sc.boundV.toNat + 1) :=
              Nat.lt_succ_sqrt sc.boundV.toNat
            have h1 : sc.boundV = Int.ofNat sc.boundV.toNat := (Int.toNat_of_nonneg (by omega)).symm
            have h2 : ((Nat.sqrt sc.boundV.toNat + 1 : Nat) : Int) * ((Nat.sqrt sc.boundV.toNat + 1 : Nat) : Int) =
                Int.ofNat ((Nat.sqrt sc.boundV.toNat + 1) * (Nat.sqrt sc.boundV.toNat + 1)) :=
              (Int.natCast_mul _ _).symm
            rw [h2]; rw [h1]; exact Int.ofNat_le.mpr (Nat.le_of_lt hsq)
        -- Induction on `t`: `iterMatStep sc.T t sc.z0 = 1 :: iterAffineStep M d t (declInitStateVec sm)`
        -- and `memHasStateVec sm mt (iterAffineStep M d t (declInitStateVec sm))`!
        have hliftIter : ∀ (t : Nat) (xCur : List Int), xCur.length = (declStateSlots sm).length →
            iterMatStep sc.T t (1 :: xCur) = 1 :: iterAffineStep M d t xCur := by
          intro t; induction t with
          | zero => intro xCur _; rfl
          | succ t' ih =>
              intro xCur hxL
              unfold iterMatStep iterAffineStep
              rw [← hextMatch, matVecMul_liftAffineToMat _ M d xCur hMdShape.1 hMdShape.2 hxL, hextMatch]
              have hnextL : (affineStep M d xCur).length = (declStateSlots sm).length := by
                unfold affineStep
                have hM0 := hMdShape.1; simp only [isRectMat, Bool.and_eq_true, decide_eq_true_eq] at hM0
                have hmv : (matVecMul M xCur).length = (declStateSlots sm).length := by simp [matVecMul, hM0.1]
                rw [addVecInt_length _ _ (by omega), hmv]
              exact ih _ hnextL
        have htraj : ∀ (t : Nat) (k0 : Nat) (ma mb : Mem) (ret : BitVec 128),
            memHasStateVec sm ma (iterAffineStep M d k0 (declInitStateVec sm)) →
            evalDeclSteps p ma t = some (mb, ret) →
            memHasStateVec sm mb (iterAffineStep M d (k0 + t) (declInitStateVec sm)) := by
          intro t; induction t with
          | zero =>
              intro k0 ma mb ret hma hst0
              unfold evalDeclSteps at hst0
              rcases Option.map_eq_some_iff.mp hst0 with ⟨_, _, hp⟩; injection hp with hm _; subst hm
              simpa [Nat.add_zero] using hma
          | succ t' ih =>
              intro k0 ma mb ret hma hst1
              unfold evalDeclSteps at hst1
              cases hs1 : evalDeclStep p ma with
              | none => simp [hs1] at hst1
              | some res =>
                  rcases res with ⟨m1, r1⟩
                  rw [hs1] at hst1; dsimp only at hst1
                  have hPbd := (sosLyapunovCert_sound sc hsc k0).1
                  have hinitL : (declInitStateVec sm).length = (declStateSlots sm).length := by simp [declInitStateVec]
                  rw [← hz0Eq, hliftIter k0 _ hinitL] at hPbd
                  have hboxC : ∀ j < (declStateSlots sm).length,
                      -((sosInferBoxBound sc : Nat) : Int) ≤ (iterAffineStep M d k0 (declInitStateVec sm)).getD j 0 ∧
                      (iterAffineStep M d k0 (declInitStateVec sm)).getD j 0 ≤ ((sosInferBoxBound sc : Nat) : Int) := by
                    intro j hj
                    have hsq := checkSosDiagDom_sound sc.dim sc.P _ hdd (by rw [hma.1, hdim]) j (by rw [hma.1]; exact hj)
                    exact sq_le_imp_box _ (sosInferBoxBound sc) (Int.le_trans hsq (Int.le_trans hPbd hbvSq))
                  have hmem1 := extractDeclAffineStep_sound p L sm hlay (sosInferBoxBound sc) M d hext ma m1 r1 _ hma hboxC hs1
                  have hiterSucc : ∀ (s : Nat) (x0 : List Int),
                      affineStep M d (iterAffineStep M d s x0) = iterAffineStep M d (s + 1) x0 := by
                    intro s; induction s with
                    | zero => intro x0; rfl
                    | succ s' ihs => intro x0; simp only [iterAffineStep]; exact ihs (affineStep M d x0)
                  rw [hiterSucc k0 _] at hmem1
                  cases t' with
                  | zero =>
                      simp only [↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hst1
                      rcases hst1 with ⟨rfl, _⟩; exact hmem1
                  | succ t'' =>
                      simp only [Nat.succ_ne_zero, ↓reduceIte] at hst1
                      have hfin := ih (k0 + 1) m1 mb ret hmem1 hst1
                      simpa [Nat.add_assoc, Nat.add_comm 1 (t'' + 1)] using hfin
        have huniq' : (p.items.filter fun it => match it with | .lawDecl ld => ld.name == lawName | _ => false).length = 1 := by
          simpa [hasUniqueLawName, beq_iff_eq] using hpre.2
        rcases findSome_law_unique p.items lawName (fun ld => lawExprMatchesQuad (declStateSlots sm) sm (sosInferBoxBound sc) ld.expr sc.Q sc.boundL)
          huniq' hhasLaw with ⟨ld, hfindLd, _, hmatchLd⟩
        intro t mt ret hsteps
        have hmem0 := memHasStateVec_of_init p L sm hlay hiso m0 hinit'
        have hmemT := htraj t 0 m0 mt ret hmem0 hsteps
        simp only [Nat.zero_add] at hmemT
        have hQbd := sosLyapunovCert_sound sc hsc t
        have hinitL : (declInitStateVec sm).length = (declStateSlots sm).length := by simp [declInitStateVec]
        rw [← hz0Eq, hliftIter t _ hinitL] at hQbd
        have hboxT : ∀ j < (declStateSlots sm).length,
            -((sosInferBoxBound sc : Nat) : Int) ≤ (iterAffineStep M d t (declInitStateVec sm)).getD j 0 ∧
            (iterAffineStep M d t (declInitStateVec sm)).getD j 0 ≤ ((sosInferBoxBound sc : Nat) : Int) := by
          intro j hj
          have hsq := checkSosDiagDom_sound sc.dim sc.P _ hdd (by rw [hmemT.1, hdim]) j (by rw [hmemT.1]; exact hj)
          exact sq_le_imp_box _ (sosInferBoxBound sc) (Int.le_trans hsq (Int.le_trans hQbd.1 hbvSq))
        have hQrect : isRectMat sc.dim sc.dim sc.Q = true := by
          simp only [checkSosLyapunovCert, Bool.and_eq_true] at hsc; exact hsc.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
        unfold evalDeclLaw; rw [hlay, hfindLd]; dsimp only
        unfold lawExprMatchesQuad at hmatchLd
        cases hle : ld.expr with
        | binop op a b =>
            rw [hle] at hmatchLd
            cases op with
            | le =>
                cases b with
                | lit c =>
                    dsimp only at hmatchLd; split at hmatchLd
                    · rename_i hcOk
                      simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcOk
                      cases hq : declLawSideToQuad (declStateSlots sm) sm (sosInferBoxBound sc) a with
                      | none => simp [hq] at hmatchLd
                      | some pr =>
                          rcases pr with ⟨Qe, bE⟩
                          rw [hq] at hmatchLd; simp only [decide_eq_true_eq, beq_iff_eq] at hmatchLd
                          rcases declLawSideToQuad_sound p sm hiso (sosInferBoxBound sc) a Qe bE hq mt _ hmemT hboxT (defaultDeclExprFuel - 1) (by decide)
                            with ⟨hQeRect, hbELe, hvE, hevA⟩
                          have hqSame : quadForm Qe (1 :: iterAffineStep M d t (declInitStateVec sm)) =
                              quadForm sc.Q (1 :: iterAffineStep M d t (declInitStateVec sm)) := by
                            have hQt : isRectMat ((declStateSlots sm).length + 1) ((declStateSlots sm).length + 1)
                                (matTranspose ((declStateSlots sm).length + 1) sc.Q) = true := by
                              have h0 := hQrect; rw [hdim] at h0
                              simp only [isRectMat, matTranspose, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
                                List.length_map, List.length_range, true_and] at h0 ⊢
                              intro r hr; rcases List.mem_map.mp hr with ⟨_, _, rfl⟩; simp [h0.1]
                            have hQet : isRectMat ((declStateSlots sm).length + 1) ((declStateSlots sm).length + 1)
                                (matTranspose ((declStateSlots sm).length + 1) Qe) = true := by
                              have h0 := hQeRect
                              simp only [isRectMat, matTranspose, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
                                List.length_map, List.length_range, true_and] at h0 ⊢
                              intro r hr; rcases List.mem_map.mp hr with ⟨_, _, rfl⟩; simp [h0.1]
                            have hL := quadForm_matAdd_rect _ sc.Q (matTranspose _ sc.Q) (1 :: iterAffineStep M d t (declInitStateVec sm))
                              (by rw [← hdim]; exact hQrect) hQt (by simp [hmemT.1])
                            have hR := quadForm_matAdd_rect _ Qe (matTranspose _ Qe) (1 :: iterAffineStep M d t (declInitStateVec sm))
                              hQeRect hQet (by simp [hmemT.1])
                            rw [quadForm_matTranspose _ sc.Q _ (by rw [← hdim]; exact hQrect) (by simp [hmemT.1])] at hL
                            rw [quadForm_matTranspose _ Qe _ hQeRect (by simp [hmemT.1])] at hR
                            rw [hmatchLd] at hL; omega
                          have hcBv : Val.maskToWidth 32 (BitVec.ofNat 128 c) = i32Bv (c : Int) := by
                            rw [i32Bv_of_nonneg c (by omega)]
                            apply BitVec.eq_of_toNat_eq
                            simp only [Val.maskToWidth, BitVec.toNat_ofNat]
                            rw [Nat.mod_eq_of_lt (by omega : c < 2 ^ 128), Nat.mod_eq_of_lt (by omega : c < 2 ^ 32),
                                Nat.mod_eq_of_lt (by omega : c < 2 ^ 128)]
                          have hevC : evalDeclExprFull p sm (defaultDeclExprFuel - 1) false [] mt (.lit c) = some (i32Bv (c : Int)) := by
                            unfold evalDeclExprFull; simp [defaultDeclExprFuel, declExprIsPureCore, evalDeclExpr, hcBv]
                          have hevBin := evalDeclExprFull_binop_eq p sm (defaultDeclExprFuel - 1) (by decide) [] mt .le a (.lit c) _ _ hevA hevC
                          have hfEq : (defaultDeclExprFuel - 1) + 1 = defaultDeclExprFuel := by decide
                          rw [hfEq] at hevBin
                          rw [hevBin]; simp only [Option.map_some, Option.some.injEq, evalDeclBinOp, declBinOpToCore]
                          rw [(evalBinop_i32_cmp_exact _ (c : Int) (by omega) (by omega)).1]
                          have hleVal : quadForm Qe (1 :: iterAffineStep M d t (declInitStateVec sm)) ≤ (c : Int) := by
                            rw [hqSame, ← hcOk.2]; exact hQbd.2
                          simp [hleVal]
                    · simp at hmatchLd
                | _ => simp at hmatchLd
            | ge =>
                cases a with
                | lit c =>
                    dsimp only at hmatchLd; split at hmatchLd
                    · rename_i hcOk
                      simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcOk
                      cases hq : declLawSideToQuad (declStateSlots sm) sm (sosInferBoxBound sc) b with
                      | none => simp [hq] at hmatchLd
                      | some pr =>
                          rcases pr with ⟨Qe, bE⟩
                          rw [hq] at hmatchLd; simp only [decide_eq_true_eq, beq_iff_eq] at hmatchLd
                          rcases declLawSideToQuad_sound p sm hiso (sosInferBoxBound sc) b Qe bE hq mt _ hmemT hboxT (defaultDeclExprFuel - 1) (by decide)
                            with ⟨hQeRect, hbELe, hvE, hevB⟩
                          have hqSame : quadForm Qe (1 :: iterAffineStep M d t (declInitStateVec sm)) =
                              quadForm sc.Q (1 :: iterAffineStep M d t (declInitStateVec sm)) := by
                            have hQt : isRectMat ((declStateSlots sm).length + 1) ((declStateSlots sm).length + 1)
                                (matTranspose ((declStateSlots sm).length + 1) sc.Q) = true := by
                              have h0 := hQrect; rw [hdim] at h0
                              simp only [isRectMat, matTranspose, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
                                List.length_map, List.length_range, true_and] at h0 ⊢
                              intro r hr; rcases List.mem_map.mp hr with ⟨_, _, rfl⟩; simp [h0.1]
                            have hQet : isRectMat ((declStateSlots sm).length + 1) ((declStateSlots sm).length + 1)
                                (matTranspose ((declStateSlots sm).length + 1) Qe) = true := by
                              have h0 := hQeRect
                              simp only [isRectMat, matTranspose, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
                                List.length_map, List.length_range, true_and] at h0 ⊢
                              intro r hr; rcases List.mem_map.mp hr with ⟨_, _, rfl⟩; simp [h0.1]
                            have hL := quadForm_matAdd_rect _ sc.Q (matTranspose _ sc.Q) (1 :: iterAffineStep M d t (declInitStateVec sm))
                              (by rw [← hdim]; exact hQrect) hQt (by simp [hmemT.1])
                            have hR := quadForm_matAdd_rect _ Qe (matTranspose _ Qe) (1 :: iterAffineStep M d t (declInitStateVec sm))
                              hQeRect hQet (by simp [hmemT.1])
                            rw [quadForm_matTranspose _ sc.Q _ (by rw [← hdim]; exact hQrect) (by simp [hmemT.1])] at hL
                            rw [quadForm_matTranspose _ Qe _ hQeRect (by simp [hmemT.1])] at hR
                            rw [hmatchLd] at hL; omega
                          have hcBv : Val.maskToWidth 32 (BitVec.ofNat 128 c) = i32Bv (c : Int) := by
                            rw [i32Bv_of_nonneg c (by omega)]
                            apply BitVec.eq_of_toNat_eq
                            simp only [Val.maskToWidth, BitVec.toNat_ofNat]
                            rw [Nat.mod_eq_of_lt (by omega : c < 2 ^ 128), Nat.mod_eq_of_lt (by omega : c < 2 ^ 32),
                                Nat.mod_eq_of_lt (by omega : c < 2 ^ 128)]
                          have hevC : evalDeclExprFull p sm (defaultDeclExprFuel - 1) false [] mt (.lit c) = some (i32Bv (c : Int)) := by
                            unfold evalDeclExprFull; simp [defaultDeclExprFuel, declExprIsPureCore, evalDeclExpr, hcBv]
                          have hevBin := evalDeclExprFull_binop_eq p sm (defaultDeclExprFuel - 1) (by decide) [] mt .ge (.lit c) b _ _ hevC hevB
                          have hfEq : (defaultDeclExprFuel - 1) + 1 = defaultDeclExprFuel := by decide
                          rw [hfEq] at hevBin
                          rw [hevBin]; simp only [Option.map_some, Option.some.injEq, evalDeclBinOp, declBinOpToCore]
                          rw [(evalBinop_i32_cmp_exact (c : Int) _ (by omega) (by omega)).2.1]
                          have hgeVal : (c : Int) ≥ quadForm Qe (1 :: iterAffineStep M d t (declInitStateVec sm)) := by
                            rw [hqSame, ← hcOk.2]; exact hQbd.2
                          simp [hgeVal]
                    · simp at hmatchLd
                | _ => simp at hmatchLd
            | _ => simp at hmatchLd
        | _ => rw [hle] at hmatchLd; simp at hmatchLd

/-! ## 5. Unified `InductiveLawCert`, Kernel Checker, Soundness, & Law Elision Soundness -/

/-- Unified compile-time inductive `law` certificate supporting all 3 mathematical families:
    1. `.farkasAffine`: Linear / Affine Farkas certificate (`FrontierGeometry.lean`),
    2. `.sosLyapunov`: Polynomial Positivstellensatz SOS `L D L^T` certificate (`FrontierGeometry.lean`),
    3. `.fluxConservation`: Direct `.Wrela 2.0` algebraic `flux` conservation certificate. -/
inductive InductiveLawCert where
  | farkasAffine (cert : FarkasInductiveCert)
  | sosLyapunov (cert : SosLyapunovCert)
  | fluxConservation (cert : FluxConservationCert)
  deriving Repr, DecidableEq

/-- Total $O(n)$ Lean kernel checker for any `InductiveLawCert` on `(p, lawName)`.
    ALL three families are bound directly to `p`'s unique `lawName`, field initializers,
    and `dynamics` transition semantics! -/
def checkInductiveLawCert (p : DeclProg) (lawName : String) (cert : InductiveLawCert) : Bool :=
  if !checkDeclProg p || !hasUniqueLawName p lawName then false
  else
    match cert with
    | .farkasAffine fc => checkFarkasInductiveCert fc && checkDeclMatchesFarkas p lawName fc
    | .sosLyapunov sc => checkSosLyapunovCert sc && checkDeclMatchesSos p lawName sc
    | .fluxConservation cc => checkFluxConservationCert p lawName cc

/-- **Theorem 4 (`inductiveLawCert_sound`)**:
    ONE unified zero-gap soundness theorem across ALL THREE mathematical families!
    For EVERY `InductiveLawCert` accepted by `checkInductiveLawCert p lawName cert = true`:
    Starting from ANY initial memory `m0` matching `p`'s field initializers (`memMatchesDeclInit p m0`),
    for EVERY tick horizon `t ∈ ℕ` and `evalDeclSteps p m0 t = some (mt, ret)`,
    the actual `.Wrela 2.0` `law` predicate evaluates to **`evalDeclLaw p lawName mt = some true`**! -/
theorem inductiveLawCert_sound (p : DeclProg) (lawName : String) (cert : InductiveLawCert)
    (hchk : checkInductiveLawCert p lawName cert = true)
    (m0 : Mem) (hinit : memMatchesDeclInit p m0) :
    ∀ (t : Nat) (mt : Mem) (ret : BitVec 128),
      evalDeclSteps p m0 t = some (mt, ret) →
      evalDeclLaw p lawName mt = some true := by
  unfold checkInductiveLawCert at hchk
  split at hchk
  · simp at hchk
  · cases cert with
    | farkasAffine fc =>
        simp only [Bool.and_eq_true] at hchk
        exact farkasDecl_evalDeclLaw_sound p lawName fc hchk.1 hchk.2 m0 hinit
    | sosLyapunov sc =>
        simp only [Bool.and_eq_true] at hchk
        exact sosDecl_evalDeclLaw_sound p lawName sc hchk.1 hchk.2 m0 hinit
    | fluxConservation cc =>
        exact fluxConservation_evalDeclLaw_sound p lawName cc hchk m0 hinit

/-- Elide a statically proved `lawDecl` from `p` (ONLY when `checkInductiveLawCert p lawName cert = true`). -/
def elideProvedLaw (p : DeclProg) (lawName : String) (cert : InductiveLawCert) : DeclProg :=
  if checkInductiveLawCert p lawName cert then
    { p with items := p.items.filter (fun it =>
        match it with
        | .lawDecl ld => ld.name != lawName
        | _ => true) }
  else p

/-- Two `DeclSlotMap`s agree on all 15 runtime fields (differing at most on `@eval` `laws`/`usedEvalBytes`). -/
def slotMapRuntimeEq (sm1 sm2 : DeclSlotMap) : Prop :=
  sm1.fields = sm2.fields ∧
  sm1.entityFields = sm2.entityFields ∧
  sm1.pools = sm2.pools ∧
  sm1.channels = sm2.channels ∧
  sm1.cortices = sm2.cortices ∧
  sm1.shapes = sm2.shapes ∧
  sm1.steps = sm2.steps ∧
  sm1.enums = sm2.enums ∧
  sm1.domains = sm2.domains ∧
  sm1.neighbors = sm2.neighbors ∧
  sm1.clocks = sm2.clocks ∧
  sm1.usedStateBytes = sm2.usedStateBytes ∧
  sm1.usedInputBytes = sm2.usedInputBytes ∧
  sm1.usedTableBytes = sm2.usedTableBytes ∧
  sm1.usedOutputBytes = sm2.usedOutputBytes

private theorem buildDeclEnv_go_elideLaw (lawName : String) :
    ∀ (items : List WorldItem) (env : DeclEnv),
      buildDeclEnv.go env (items.filter (fun it => match it with | .lawDecl ld => ld.name != lawName | _ => true)) =
      buildDeclEnv.go env items
  | [], _ => rfl
  | it :: rest, env => by
      cases it with
      | lawDecl ld =>
          simp only [List.filter_cons]
          by_cases hnm : (ld.name != lawName) = true
          · simp only [hnm, ↓reduceIte, buildDeclEnv.go]
            exact buildDeclEnv_go_elideLaw lawName rest env
          · have hf : (ld.name != lawName) = false := by cases hb : (ld.name != lawName) <;> simp_all
            simp only [hf, Bool.false_eq_true, ↓reduceIte, buildDeclEnv.go]
            exact buildDeclEnv_go_elideLaw lawName rest env
      | typeDecl d =>
          simp only [List.filter_cons, ↓reduceIte, buildDeclEnv.go]
          split
          · rfl
          · cases d.body with
            | enumT vs =>
                dsimp only; split
                · rfl
                · exact buildDeclEnv_go_elideLaw lawName rest _
            | recordT fs =>
                dsimp only; split
                · rfl
                · exact buildDeclEnv_go_elideLaw lawName rest _
      | indexDecl d =>
          simp only [List.filter_cons, ↓reduceIte, buildDeclEnv.go]
          split
          · rfl
          · cases d.kind <;> dsimp only
            · split
              · rfl
              · exact buildDeclEnv_go_elideLaw lawName rest _
            · split
              · rfl
              · exact buildDeclEnv_go_elideLaw lawName rest _
            · split
              · rfl
              · split
                · rfl
                · exact buildDeclEnv_go_elideLaw lawName rest _
      | poolDecl d =>
          simp only [List.filter_cons, ↓reduceIte, buildDeclEnv.go]
          split
          · rfl
          · exact buildDeclEnv_go_elideLaw lawName rest _
      | clockDecl d =>
          simp only [List.filter_cons, ↓reduceIte, buildDeclEnv.go]
          split
          · rfl
          · cases d.rate <;> (dsimp only; try (split; · rfl); exact buildDeclEnv_go_elideLaw lawName rest _)
      | fieldDecl d =>
          simp only [List.filter_cons, ↓reduceIte, buildDeclEnv.go]
          split
          · rfl
          · exact buildDeclEnv_go_elideLaw lawName rest _
      | channelDecl d =>
          simp only [List.filter_cons, ↓reduceIte, buildDeclEnv.go]
          split
          · rfl
          · exact buildDeclEnv_go_elideLaw lawName rest _
      | entityDecl d =>
          simp only [List.filter_cons, ↓reduceIte, buildDeclEnv.go]
          split
          · rfl
          · exact buildDeclEnv_go_elideLaw lawName rest _
      | shapeDecl d =>
          simp only [List.filter_cons, ↓reduceIte, buildDeclEnv.go]
          split
          · rfl
          · exact buildDeclEnv_go_elideLaw lawName rest _
      | cortexDecl d =>
          simp only [List.filter_cons, ↓reduceIte, buildDeclEnv.go]
          exact buildDeclEnv_go_elideLaw lawName rest _
      | stepDecl d =>
          simp only [List.filter_cons, ↓reduceIte, buildDeclEnv.go]
          split
          · rfl
          · exact buildDeclEnv_go_elideLaw lawName rest _
      | dynamicsDecl _ | probeDecl _ | tuneDecl _ | bundleDecl _ | testDecl _ =>
          simp only [List.filter_cons, ↓reduceIte, buildDeclEnv.go]
          exact buildDeclEnv_go_elideLaw lawName rest env

private def buildSlotMapStep (sm : DeclSlotMap) (it : WorldItem) : DeclSlotMap :=
  match it with
  | .typeDecl d =>
      match d.body with
      | .enumT vs => { sm with enums := sm.enums ++ [{ name := d.name, variants := vs.map Prod.fst }] }
      | .recordT _ => sm
  | .fieldDecl d =>
      let card := (sm.domainCard d.indexSet).getD 1
      let bytes := 4 * card
      let off := sm.usedStateBytes
      { sm with
        fields := sm.fields ++ [{ name := d.name, indexSet := d.indexSet, card, off, bytes, initVal := d.initVal }]
        usedStateBytes := off + bytes }
  | .entityDecl d =>
      let card := (sm.domainCard d.indexSet).getD 1
      let colBytes := 4 * card
      d.fields.foldl (fun sm' pr =>
        let off := sm'.usedStateBytes
        { sm' with
          entityFields := sm'.entityFields ++
            [{ entityName := d.name, fieldName := pr.1, indexSet := d.indexSet, card, off, bytes := colBytes }]
          usedStateBytes := off + colBytes }) sm
  | .poolDecl d =>
      let countOff := sm.usedStateBytes
      let activeOff := countOff + 4
      let dataOff := activeOff + 4 * d.maxCap
      let totalBytes := 4 + 8 * d.maxCap
      { sm with
        pools := sm.pools ++ [{ name := d.name, countOff, activeOff, dataOff, maxCap := d.maxCap, totalBytes }]
        usedStateBytes := countOff + totalBytes }
  | .channelDecl d =>
      match d.dir with
      | .input =>
          let headOff := sm.usedInputBytes
          let dataOff := headOff + 4
          let totalBytes := 4 + 4 * d.cap
          { sm with
            channels := sm.channels ++
              [{ name := d.name, seg := .input, headOff, dataOff, cap := d.cap, totalBytes, dir := .input }]
            usedInputBytes := headOff + totalBytes }
      | .output =>
          let headOff := sm.usedOutputBytes
          let dataOff := headOff + 4
          let totalBytes := 4 + 4 * d.cap
          { sm with
            channels := sm.channels ++
              [{ name := d.name, seg := .output, headOff, dataOff, cap := d.cap, totalBytes, dir := .output }]
            usedOutputBytes := headOff + totalBytes }
  | .cortexDecl d =>
      let stateOff := sm.usedStateBytes
      let tableOff := sm.usedTableBytes
      let hasFormula := d.entries.any fun e =>
        match e with | .formulaSlab _ _ _ _ _ => true | _ => false
      { sm with
        cortices := sm.cortices ++
          [{ name := d.name, stateOff, tableOff, minActive := d.minActive,
             maxActive := d.maxActive, hasFormulaSlab := hasFormula }]
        usedStateBytes := stateOff + 64
        usedTableBytes := tableOff + 64 }
  | .shapeDecl d =>
      let tableOff := sm.usedTableBytes
      { sm with
        shapes := sm.shapes ++ [{ name := d.name, tableOff, brickWords := 16 }]
        usedTableBytes := tableOff + 64 }
  | .stepDecl d =>
      { sm with
        steps := sm.steps ++ [{ name := d.name, arity := d.params.length }] }
  | .lawDecl d =>
      let evalOff := sm.usedEvalBytes
      { sm with
        laws := sm.laws ++ [{ name := d.name, evalOff, isProbe := false }]
        usedEvalBytes := evalOff + 4 }
  | .probeDecl d =>
      let evalOff := sm.usedEvalBytes
      { sm with
        laws := sm.laws ++ [{ name := d.name, evalOff, isProbe := true }]
        usedEvalBytes := evalOff + 4 }
  | _ => sm

private theorem slotMapRuntimeEq_step (sm1 sm2 : DeclSlotMap) (h : slotMapRuntimeEq sm1 sm2)
    (it : WorldItem) :
    slotMapRuntimeEq (buildSlotMapStep sm1 it) (buildSlotMapStep sm2 it) := by
  rcases h with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15⟩
  have hdom : ∀ nm, sm1.domainCard nm = sm2.domainCard nm := by
    intro nm; simp [DeclSlotMap.domainCard, h9]
  cases it with
  | typeDecl d =>
      rcases d with ⟨nm, bd⟩
      cases bd <;> (unfold slotMapRuntimeEq; simp only [buildSlotMapStep]; exact ⟨h1, h2, h3, h4, h5, h6, h7, by simp [h8], h9, h10, h11, h12, h13, h14, h15⟩)
  | fieldDecl d =>
      unfold slotMapRuntimeEq; simp only [buildSlotMapStep, hdom]
      exact ⟨by simp [h1, h12], h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, by simp [h12], h13, h14, h15⟩
  | entityDecl d =>
      simp only [buildSlotMapStep, hdom]
      generalize hcard : (sm2.domainCard d.indexSet).getD 1 = card
      clear hcard hdom
      generalize hfs : d.fields = fs
      clear hfs
      induction fs generalizing sm1 sm2 with
      | nil => exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15⟩
      | cons pr rest ih =>
          simp only [List.foldl_cons]
          exact ih _ _ h1 (by simp [h2, h12]) h3 h4 h5 h6 h7 h8 h9 h10 h11 (by simp [h12]) h13 h14 h15
  | poolDecl d =>
      unfold slotMapRuntimeEq; simp only [buildSlotMapStep]
      exact ⟨h1, h2, by simp [h3, h12], h4, h5, h6, h7, h8, h9, h10, h11, by simp [h12], h13, h14, h15⟩
  | channelDecl d =>
      cases hdir : d.dir
      · unfold slotMapRuntimeEq; simp only [buildSlotMapStep, hdir]
        exact ⟨h1, h2, h3, by simp [h4, h13], h5, h6, h7, h8, h9, h10, h11, h12, by simp [h13], h14, h15⟩
      · unfold slotMapRuntimeEq; simp only [buildSlotMapStep, hdir]
        exact ⟨h1, h2, h3, by simp [h4, h15], h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, by simp [h15]⟩
  | cortexDecl d =>
      unfold slotMapRuntimeEq; simp only [buildSlotMapStep]
      exact ⟨h1, h2, h3, h4, by simp [h5, h12, h14], h6, h7, h8, h9, h10, h11, by simp [h12], h13, by simp [h14], h15⟩
  | shapeDecl d =>
      unfold slotMapRuntimeEq; simp only [buildSlotMapStep]
      exact ⟨h1, h2, h3, h4, h5, by simp [h6, h14], h7, h8, h9, h10, h11, h12, h13, by simp [h14], h15⟩
  | stepDecl d =>
      unfold slotMapRuntimeEq; simp only [buildSlotMapStep]
      exact ⟨h1, h2, h3, h4, h5, h6, by simp [h7], h8, h9, h10, h11, h12, h13, h14, h15⟩
  | lawDecl d =>
      unfold slotMapRuntimeEq; simp only [buildSlotMapStep]
      exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15⟩
  | probeDecl d =>
      unfold slotMapRuntimeEq; simp only [buildSlotMapStep]
      exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15⟩
  | indexDecl _ | clockDecl _ | dynamicsDecl _ | tuneDecl _ | bundleDecl _ | testDecl _ =>
      unfold slotMapRuntimeEq; simp only [buildSlotMapStep]
      exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15⟩

private theorem buildSlotMap_elideLaw_inv (lawName : String) (items : List WorldItem)
    (sm1 sm2 : DeclSlotMap) (hreq : slotMapRuntimeEq sm1 sm2)
    (hle : sm1.usedEvalBytes ≤ sm2.usedEvalBytes)
    (hmod : sm1.usedEvalBytes % 4 = 0)
    (hsp : ∀ s ∈ sm1.evalSpans, s.1 % 4 = 0 ∧ s.1 + s.2 ≤ sm1.usedEvalBytes)
    (hpd : spansPairwiseDisjoint sm1.evalSpans = true) :
    let r1 := (items.filter (fun it => match it with | .lawDecl ld => ld.name != lawName | _ => true)).foldl buildSlotMapStep sm1
    let r2 := items.foldl buildSlotMapStep sm2
    slotMapRuntimeEq r1 r2 ∧
    r1.usedEvalBytes ≤ r2.usedEvalBytes ∧
    r1.usedEvalBytes % 4 = 0 ∧
    (∀ s ∈ r1.evalSpans, s.1 % 4 = 0 ∧ s.1 + s.2 ≤ r1.usedEvalBytes) ∧
    spansPairwiseDisjoint r1.evalSpans = true := by
  have hpd_append : ∀ (xs : List (Nat × Nat)) (u : Nat × Nat),
      spansPairwiseDisjoint xs = true →
      (∀ s ∈ xs, s.1 + s.2 ≤ u.1) →
      spansPairwiseDisjoint (xs ++ [u]) = true := by
    intro xs u
    induction xs with
    | nil => intro _ _; simp [spansPairwiseDisjoint]
    | cons x rest ih =>
        intro hpx hall
        simp only [spansPairwiseDisjoint, Bool.and_eq_true, List.all_eq_true] at hpx
        simp only [List.cons_append, spansPairwiseDisjoint, Bool.and_eq_true, List.all_eq_true,
          List.mem_append, List.mem_singleton]
        refine ⟨?_, ih hpx.2 (fun s hs => hall s (by simp [hs]))⟩
        intro b hb
        rcases hb with hbm | rfl
        · exact hpx.1 b hbm
        · have hxle := hall x (by simp)
          simp [spanDisjoint]; omega
  have hEntityEval : ∀ (d : EntityDecl) (fs : List (String × DeclTy)) (card : Nat) (sm : DeclSlotMap),
      let res := fs.foldl (fun sm' pr =>
        let off := sm'.usedStateBytes
        { sm' with
          entityFields := sm'.entityFields ++
            [{ entityName := d.name, fieldName := pr.1, indexSet := d.indexSet, card, off, bytes := 4 * card }]
          usedStateBytes := off + 4 * card }) sm
      res.laws = sm.laws ∧ res.usedEvalBytes = sm.usedEvalBytes := by
    intro d fs card
    induction fs with
    | nil => intro sm; exact ⟨rfl, rfl⟩
    | cons pr tl iht =>
        intro sm
        simp only [List.foldl_cons]
        exact iht _
  induction items generalizing sm1 sm2 with
  | nil => exact ⟨hreq, hle, hmod, hsp, hpd⟩
  | cons it rest ih =>
      simp only [List.filter_cons, List.foldl_cons]
      cases it with
      | lawDecl ld =>
          by_cases hnm : (ld.name != lawName) = true
          · simp only [hnm, ↓reduceIte, List.foldl_cons]
            apply ih _ _ (slotMapRuntimeEq_step sm1 sm2 hreq (.lawDecl ld))
            · simp only [buildSlotMapStep]; omega
            · simp only [buildSlotMapStep]; omega
            · intro s hs
              simp only [buildSlotMapStep, DeclSlotMap.evalSpans, List.map_append,
                List.mem_append, List.mem_map, List.mem_singleton] at hs
              rcases hs with h1 | ⟨ls, rfl, rfl⟩
              · have := hsp s (by simpa [DeclSlotMap.evalSpans] using h1); simp only [buildSlotMapStep]; omega
              · simp only [buildSlotMapStep]; omega
            · simp only [buildSlotMapStep, DeclSlotMap.evalSpans, List.map_append]
              exact hpd_append sm1.evalSpans (sm1.usedEvalBytes, 4) hpd (fun s hs => (hsp s hs).2)
          · have hf : (ld.name != lawName) = false := by cases hb : (ld.name != lawName) <;> simp_all
            simp only [hf, Bool.false_eq_true, ↓reduceIte]
            have hreq' : slotMapRuntimeEq sm1 (buildSlotMapStep sm2 (.lawDecl ld)) := by
              rcases hreq with ⟨a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15⟩
              unfold slotMapRuntimeEq; simp only [buildSlotMapStep]
              exact ⟨a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15⟩
            exact ih sm1 _ hreq' (by simp only [buildSlotMapStep]; omega) hmod hsp hpd
      | probeDecl d =>
          simp only [↓reduceIte, List.foldl_cons]
          apply ih _ _ (slotMapRuntimeEq_step sm1 sm2 hreq (.probeDecl d))
          · simp only [buildSlotMapStep]; omega
          · simp only [buildSlotMapStep]; omega
          · intro s hs
            simp only [buildSlotMapStep, DeclSlotMap.evalSpans, List.map_append,
              List.mem_append, List.mem_map, List.mem_singleton] at hs
            rcases hs with h1 | ⟨ls, rfl, rfl⟩
            · have := hsp s (by simpa [DeclSlotMap.evalSpans] using h1); simp only [buildSlotMapStep]; omega
            · simp only [buildSlotMapStep]; omega
          · simp only [buildSlotMapStep, DeclSlotMap.evalSpans, List.map_append]
            exact hpd_append sm1.evalSpans (sm1.usedEvalBytes, 4) hpd (fun s hs => (hsp s hs).2)
      | entityDecl d =>
          simp only [↓reduceIte, List.foldl_cons]
          have he1 := hEntityEval d d.fields ((sm1.domainCard d.indexSet).getD 1) sm1
          have he2 := hEntityEval d d.fields ((sm2.domainCard d.indexSet).getD 1) sm2
          have h1l : (buildSlotMapStep sm1 (.entityDecl d)).laws = sm1.laws := he1.1
          have h1u : (buildSlotMapStep sm1 (.entityDecl d)).usedEvalBytes = sm1.usedEvalBytes := he1.2
          have h2u : (buildSlotMapStep sm2 (.entityDecl d)).usedEvalBytes = sm2.usedEvalBytes := he2.2
          apply ih _ _ (slotMapRuntimeEq_step sm1 sm2 hreq (.entityDecl d))
          · rw [h1u, h2u]; exact hle
          · rw [h1u]; exact hmod
          · intro s hs; unfold DeclSlotMap.evalSpans at hs; rw [h1l] at hs; rw [h1u]; exact hsp s hs
          · unfold DeclSlotMap.evalSpans; rw [h1l]; exact hpd
      | typeDecl d =>
          simp only [↓reduceIte, List.foldl_cons]
          rcases d with ⟨nm, bd⟩
          cases bd
          · exact ih _ _ (slotMapRuntimeEq_step sm1 sm2 hreq (.typeDecl ⟨nm, _⟩)) hle hmod hsp hpd
          · exact ih _ _ (slotMapRuntimeEq_step sm1 sm2 hreq (.typeDecl ⟨nm, _⟩)) hle hmod hsp hpd
      | channelDecl d =>
          simp only [↓reduceIte, List.foldl_cons]
          cases hdir : d.dir
          · have h1u : (buildSlotMapStep sm1 (.channelDecl d)).usedEvalBytes = sm1.usedEvalBytes := by simp [buildSlotMapStep, hdir]
            have h2u : (buildSlotMapStep sm2 (.channelDecl d)).usedEvalBytes = sm2.usedEvalBytes := by simp [buildSlotMapStep, hdir]
            have h1l : (buildSlotMapStep sm1 (.channelDecl d)).laws = sm1.laws := by simp [buildSlotMapStep, hdir]
            apply ih _ _ (slotMapRuntimeEq_step sm1 sm2 hreq (.channelDecl d))
            · rw [h1u, h2u]; exact hle
            · rw [h1u]; exact hmod
            · intro s hs; unfold DeclSlotMap.evalSpans at hs; rw [h1l] at hs; rw [h1u]; exact hsp s hs
            · unfold DeclSlotMap.evalSpans; rw [h1l]; exact hpd
          · have h1u : (buildSlotMapStep sm1 (.channelDecl d)).usedEvalBytes = sm1.usedEvalBytes := by simp [buildSlotMapStep, hdir]
            have h2u : (buildSlotMapStep sm2 (.channelDecl d)).usedEvalBytes = sm2.usedEvalBytes := by simp [buildSlotMapStep, hdir]
            have h1l : (buildSlotMapStep sm1 (.channelDecl d)).laws = sm1.laws := by simp [buildSlotMapStep, hdir]
            apply ih _ _ (slotMapRuntimeEq_step sm1 sm2 hreq (.channelDecl d))
            · rw [h1u, h2u]; exact hle
            · rw [h1u]; exact hmod
            · intro s hs; unfold DeclSlotMap.evalSpans at hs; rw [h1l] at hs; rw [h1u]; exact hsp s hs
            · unfold DeclSlotMap.evalSpans; rw [h1l]; exact hpd
      | fieldDecl d => exact ih _ _ (slotMapRuntimeEq_step sm1 sm2 hreq (.fieldDecl d)) hle hmod hsp hpd
      | poolDecl d => exact ih _ _ (slotMapRuntimeEq_step sm1 sm2 hreq (.poolDecl d)) hle hmod hsp hpd
      | cortexDecl d => exact ih _ _ (slotMapRuntimeEq_step sm1 sm2 hreq (.cortexDecl d)) hle hmod hsp hpd
      | shapeDecl d => exact ih _ _ (slotMapRuntimeEq_step sm1 sm2 hreq (.shapeDecl d)) hle hmod hsp hpd
      | stepDecl d => exact ih _ _ (slotMapRuntimeEq_step sm1 sm2 hreq (.stepDecl d)) hle hmod hsp hpd
      | indexDecl d => exact ih _ _ (slotMapRuntimeEq_step sm1 sm2 hreq (.indexDecl d)) hle hmod hsp hpd
      | clockDecl d => exact ih _ _ (slotMapRuntimeEq_step sm1 sm2 hreq (.clockDecl d)) hle hmod hsp hpd
      | dynamicsDecl d => exact ih _ _ (slotMapRuntimeEq_step sm1 sm2 hreq (.dynamicsDecl d)) hle hmod hsp hpd
      | tuneDecl d => exact ih _ _ (slotMapRuntimeEq_step sm1 sm2 hreq (.tuneDecl d)) hle hmod hsp hpd
      | bundleDecl d => exact ih _ _ (slotMapRuntimeEq_step sm1 sm2 hreq (.bundleDecl d)) hle hmod hsp hpd
      | testDecl d => exact ih _ _ (slotMapRuntimeEq_step sm1 sm2 hreq (.testDecl d)) hle hmod hsp hpd

private theorem declExprIsPureCore_of_runtimeEq (sm1 sm2 : DeclSlotMap) (h : slotMapRuntimeEq sm1 sm2) :
    ∀ e, declExprIsPureCore sm1 e = declExprIsPureCore sm2 e
  | .lit _ | .boolLit _ | .strLit _ | .var _ => rfl
  | .vec3Lit x y z => by
      simp only [declExprIsPureCore,
        declExprIsPureCore_of_runtimeEq sm1 sm2 h x,
        declExprIsPureCore_of_runtimeEq sm1 sm2 h y,
        declExprIsPureCore_of_runtimeEq sm1 sm2 h z]
  | .binop _ a b => by
      simp only [declExprIsPureCore,
        declExprIsPureCore_of_runtimeEq sm1 sm2 h a,
        declExprIsPureCore_of_runtimeEq sm1 sm2 h b]
  | .unop _ a => by
      simp only [declExprIsPureCore, declExprIsPureCore_of_runtimeEq sm1 sm2 h a]
  | .indexGet f i => by
      have hfld : sm1.lookupField f = sm2.lookupField f := by simp [DeclSlotMap.lookupField, h.1]
      simp only [declExprIsPureCore, hfld, declExprIsPureCore_of_runtimeEq sm1 sm2 h i]
  | .entityField en i fl => by
      have hent : sm1.lookupEntityField en fl = sm2.lookupEntityField en fl := by simp [DeclSlotMap.lookupEntityField, h.2.1]
      simp only [declExprIsPureCore, hent, declExprIsPureCore_of_runtimeEq sm1 sm2 h i]
  | .fieldGet b _ => by
      simp only [declExprIsPureCore, declExprIsPureCore_of_runtimeEq sm1 sm2 h b]
  | .sliceAll en fl => by
      have hent : sm1.lookupEntityField en fl = sm2.lookupEntityField en fl := by simp [DeclSlotMap.lookupEntityField, h.2.1]
      simp only [declExprIsPureCore, hent]
  | .letE _ _ _ | .ifE _ _ _ | .matchE _ _ | .repeatE _ _ _ _ | .foldE _ _ _ _ _
  | .forExpr _ _ _ | .soacMap _ _ _ | .soacReduce _ _ _ | .soacScan _ _ _
  | .soacScatter _ _ _ _ | .call _ _ => rfl

private theorem evalDeclExpr_of_runtimeEq (sm1 sm2 : DeclSlotMap) (h : slotMapRuntimeEq sm1 sm2)
    (vars : Env) (mem : Mem) :
    ∀ inPrev e, evalDeclExpr sm1 vars mem inPrev e = evalDeclExpr sm2 vars mem inPrev e
  | _, .lit _ | _, .boolLit _ | _, .strLit _ => rfl
  | _, .var nm => by
      have hinit : sm1.lookupInitialFieldConst nm = sm2.lookupInitialFieldConst nm := by
        simp [DeclSlotMap.lookupInitialFieldConst, DeclSlotMap.lookupField, h.1]
      simp only [evalDeclExpr, hinit]
  | inPrev, .vec3Lit x y z => by
      simp only [evalDeclExpr,
        evalDeclExpr_of_runtimeEq sm1 sm2 h vars mem inPrev x,
        evalDeclExpr_of_runtimeEq sm1 sm2 h vars mem inPrev y,
        evalDeclExpr_of_runtimeEq sm1 sm2 h vars mem inPrev z]
  | inPrev, .binop op a b => by
      simp only [evalDeclExpr,
        evalDeclExpr_of_runtimeEq sm1 sm2 h vars mem inPrev a,
        evalDeclExpr_of_runtimeEq sm1 sm2 h vars mem inPrev b]
  | _, .unop .prev a => evalDeclExpr_of_runtimeEq sm1 sm2 h vars mem true a
  | _, .unop .hold a => evalDeclExpr_of_runtimeEq sm1 sm2 h vars mem false a
  | inPrev, .unop .neg a | inPrev, .unop .not a | inPrev, .unop .bitNot a => by
      simp only [evalDeclExpr, evalDeclExpr_of_runtimeEq sm1 sm2 h vars mem inPrev a]
  | inPrev, .indexGet f i => by
      have hfld : sm1.lookupField f = sm2.lookupField f := by simp [DeclSlotMap.lookupField, h.1]
      simp only [evalDeclExpr, hfld, evalDeclExpr_of_runtimeEq sm1 sm2 h vars mem inPrev i]
  | inPrev, .entityField en i fl => by
      have hent : sm1.lookupEntityField en fl = sm2.lookupEntityField en fl := by simp [DeclSlotMap.lookupEntityField, h.2.1]
      simp only [evalDeclExpr, hent, evalDeclExpr_of_runtimeEq sm1 sm2 h vars mem inPrev i]
  | inPrev, .fieldGet b _ => evalDeclExpr_of_runtimeEq sm1 sm2 h vars mem inPrev b
  | _, .sliceAll en fl => by
      have hent : sm1.lookupEntityField en fl = sm2.lookupEntityField en fl := by simp [DeclSlotMap.lookupEntityField, h.2.1]
      simp only [evalDeclExpr, hent]
  | _, .letE _ _ _ | _, .ifE _ _ _ | _, .matchE _ _ | _, .repeatE _ _ _ _ | _, .foldE _ _ _ _ _
  | _, .forExpr _ _ _ | _, .soacMap _ _ _ | _, .soacReduce _ _ _ | _, .soacScan _ _ _
  | _, .soacScatter _ _ _ _ | _, .call _ _ => rfl

private theorem findSome_nonLaw_eq {α : Type} (f : WorldItem → Option α)
    (hlaw : ∀ ld, f (.lawDecl ld) = none) (lawName : String) :
    ∀ (xs : List WorldItem),
      (xs.filter (fun it => match it with | .lawDecl ld => ld.name != lawName | _ => true)).findSome? f =
      xs.findSome? f
  | [] => rfl
  | x :: xs => by
      cases x with
      | lawDecl ld =>
          simp only [List.filter_cons, List.findSome?, hlaw ld]
          split
          · simp only [List.findSome?, hlaw ld]; exact findSome_nonLaw_eq f hlaw lawName xs
          · exact findSome_nonLaw_eq f hlaw lawName xs
      | _ =>
          simp only [List.filter_cons, ↓reduceIte, List.findSome?]
          cases f _ with
          | some v => rfl
          | none => exact findSome_nonLaw_eq f hlaw lawName xs

private theorem evalDeclExprFull_of_elideLaw (p : DeclProg) (lawName : String) (cert : InductiveLawCert)
    (sm1 sm2 : DeclSlotMap) (hreq : slotMapRuntimeEq sm1 sm2) :
    ∀ fuel inPrev vars mem e,
      evalDeclExprFull (elideProvedLaw p lawName cert) sm1 fuel inPrev vars mem e =
      evalDeclExprFull p sm2 fuel inPrev vars mem e := by
  have hreq0 := hreq
  rcases hreq with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15⟩
  have hdom : ∀ nm, sm1.domainCard nm = sm2.domainCard nm := fun nm => by simp [DeclSlotMap.domainCard, h9]
  have hnbr : ∀ nm, sm1.neighborBaseOf nm = sm2.neighborBaseOf nm := fun nm => by simp [DeclSlotMap.neighborBaseOf, h10]
  have hent : ∀ en fn, sm1.lookupEntityField en fn = sm2.lookupEntityField en fn := fun en fn => by simp [DeclSlotMap.lookupEntityField, h2]
  have hvar : ∀ nm, sm1.lookupVariantTag nm = sm2.lookupVariantTag nm := fun nm => by simp [DeclSlotMap.lookupVariantTag, h8]
  have hshape : ∀ fn,
      (elideProvedLaw p lawName cert).items.findSome? (fun it => match it with | .shapeDecl sd => if sd.name == fn then some sd else none | _ => none) =
      p.items.findSome? (fun it => match it with | .shapeDecl sd => if sd.name == fn then some sd else none | _ => none) := by
    intro fn; unfold elideProvedLaw; split
    · exact findSome_nonLaw_eq _ (fun _ => rfl) lawName p.items
    · rfl
  have hstep : ∀ fn,
      (elideProvedLaw p lawName cert).items.findSome? (fun it => match it with | .stepDecl sd => if sd.name == fn then some sd else none | _ => none) =
      p.items.findSome? (fun it => match it with | .stepDecl sd => if sd.name == fn then some sd else none | _ => none) := by
    intro fn; unfold elideProvedLaw; split
    · exact findSome_nonLaw_eq _ (fun _ => rfl) lawName p.items
    · rfl
  intro fuel
  induction fuel with
  | zero => intro _ _ _ _; rfl
  | succ f ih =>
      intro inPrev vars mem e
      simp only [evalDeclExprFull, declExprIsPureCore_of_runtimeEq sm1 sm2 hreq0 e]
      split
      · exact evalDeclExpr_of_runtimeEq sm1 sm2 hreq0 vars mem inPrev e
      · cases e with
        | letE x rhs body =>
            dsimp only
            rw [ih inPrev vars mem rhs]
            cases evalDeclExprFull p sm2 f inPrev vars mem rhs with
            | none => rfl
            | some vr => exact ih inPrev (envSet vars x (.scalar vr)) mem body
        | ifE c t fl =>
            dsimp only
            rw [ih inPrev vars mem c]
            cases evalDeclExprFull p sm2 f inPrev vars mem c with
            | none => rfl
            | some vc =>
                dsimp only
                split
                · exact ih inPrev vars mem t
                · exact ih inPrev vars mem fl
        | matchE sc arms =>
            dsimp only
            rw [ih inPrev vars mem sc]
            cases evalDeclExprFull p sm2 f inPrev vars mem sc with
            | none => rfl
            | some vs =>
                have harms : ∀ arms' vars',
                    evalDeclArmsAux sm1 vs (fun v b => evalDeclExprFull (elideProvedLaw p lawName cert) sm1 f inPrev v mem b) vars' arms' =
                    evalDeclArmsAux sm2 vs (fun v b => evalDeclExprFull p sm2 f inPrev v mem b) vars' arms' := by
                  intro arms'
                  induction arms' with
                  | nil => intro _; rfl
                  | cons hd tl iha =>
                      intro vars'
                      rcases hd with ⟨pat, body⟩
                      cases pat with
                      | wild => exact ih inPrev vars' mem body
                      | lit n =>
                          simp only [evalDeclArmsAux]
                          split
                          · exact ih inPrev vars' mem body
                          · exact iha vars'
                      | boolLit b =>
                          cases b
                          · simp only [evalDeclArmsAux, Bool.false_eq_true, ↓reduceIte]
                            split
                            · exact ih inPrev vars' mem body
                            · exact iha vars'
                          · simp only [evalDeclArmsAux, ↓reduceIte]
                            split
                            · exact ih inPrev vars' mem body
                            · exact iha vars'
                      | variant vn bnd =>
                          simp only [evalDeclArmsAux, hvar vn]
                          split
                          · cases bnd <;> exact ih inPrev _ mem body
                          · exact iha vars'
                exact harms arms vars
        | repeatE k acc init body =>
            dsimp only
            rw [ih inPrev vars mem init]
            cases evalDeclExprFull p sm2 f inPrev vars mem init with
            | none => rfl
            | some v0 =>
                have hrep : ∀ n a,
                    evalDeclRepeatLoop (fun a' => evalDeclExprFull (elideProvedLaw p lawName cert) sm1 f inPrev (envSet vars acc (.scalar a')) mem body) n a =
                    evalDeclRepeatLoop (fun a' => evalDeclExprFull p sm2 f inPrev (envSet vars acc (.scalar a')) mem body) n a := by
                  intro n; induction n with
                  | zero => intro _; rfl
                  | succ n' ihr =>
                      intro a
                      unfold evalDeclRepeatLoop
                      rw [ih inPrev _ mem body]
                      cases evalDeclExprFull p sm2 f inPrev _ mem body with
                      | none => rfl
                      | some a1 => exact ihr a1
                exact hrep k v0
        | foldE v dom acc init body =>
            dsimp only
            rw [hdom dom, ih inPrev vars mem init]
            cases evalDeclExprFull p sm2 f inPrev vars mem init with
            | none => rfl
            | some v0 =>
                have hfld : ∀ rem cur a,
                    evalDeclFoldLoop (fun i a' => evalDeclExprFull (elideProvedLaw p lawName cert) sm1 f inPrev (envSet (envSet vars acc (.scalar a')) v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i)))) mem body) rem cur a =
                    evalDeclFoldLoop (fun i a' => evalDeclExprFull p sm2 f inPrev (envSet (envSet vars acc (.scalar a')) v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i)))) mem body) rem cur a := by
                  intro rem; induction rem with
                  | zero => intro _ _; rfl
                  | succ r ihf =>
                      intro cur a
                      unfold evalDeclFoldLoop
                      rw [ih inPrev _ mem body]
                      cases evalDeclExprFull p sm2 f inPrev _ mem body with
                      | none => rfl
                      | some a1 => exact ihf (cur + 1) a1
                exact hfld _ 0 v0
        | forExpr v dom body | soacMap v dom body =>
            dsimp only
            rw [hdom dom]
            have hfld : ∀ rem cur a,
                evalDeclFoldLoop (fun i a' => (evalDeclExprFull (elideProvedLaw p lawName cert) sm1 f inPrev (envSet vars v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i)))) mem body).map (fun b => (evalBinop .i32 .add a' b).1)) rem cur a =
                evalDeclFoldLoop (fun i a' => (evalDeclExprFull p sm2 f inPrev (envSet vars v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i)))) mem body).map (fun b => (evalBinop .i32 .add a' b).1)) rem cur a := by
              intro rem; induction rem with
              | zero => intro _ _; rfl
              | succ r ihf =>
                  intro cur a
                  unfold evalDeclFoldLoop
                  rw [ih inPrev _ mem body]
                  cases (evalDeclExprFull p sm2 f inPrev _ mem body).map _ with
                  | none => rfl
                  | some a1 => exact ihf (cur + 1) a1
            exact hfld _ 0 0
        | soacReduce op init src | soacScan op init src =>
            cases src with
            | forExpr v dom body | soacMap v dom body =>
                dsimp only
                rw [hdom dom, ih inPrev vars mem init]
                cases evalDeclExprFull p sm2 f inPrev vars mem init with
                | none => rfl
                | some v0 =>
                    have hfld : ∀ rem cur a,
                        evalDeclFoldLoop (fun i a' => (evalDeclExprFull (elideProvedLaw p lawName cert) sm1 f inPrev (envSet vars v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i)))) mem body).map (evalDeclSoacOp op a')) rem cur a =
                        evalDeclFoldLoop (fun i a' => (evalDeclExprFull p sm2 f inPrev (envSet vars v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i)))) mem body).map (evalDeclSoacOp op a')) rem cur a := by
                      intro rem; induction rem with
                      | zero => intro _ _; rfl
                      | succ r ihf =>
                          intro cur a
                          unfold evalDeclFoldLoop
                          rw [ih inPrev _ mem body]
                          cases (evalDeclExprFull p sm2 f inPrev _ mem body).map _ with
                          | none => rfl
                          | some a1 => exact ihf (cur + 1) a1
                    exact hfld _ 0 v0
            | _ =>
                dsimp only
                rw [ih inPrev vars mem init, ih inPrev vars mem _]
        | binop op a b => dsimp only; rw [ih inPrev vars mem a, ih inPrev vars mem b]
        | unop op a => cases op <;> simp [ih]
        | vec3Lit x y z => dsimp only; rw [ih inPrev vars mem x, ih inPrev vars mem y, ih inPrev vars mem z]
        | call fn args =>
            dsimp only
            by_cases hsh : (fn == "sheaf_h1") = true
            · simp only [hsh, ↓reduceIte]
              cases args with
              | cons a1 rest =>
                  cases a1 <;> try rfl
                  cases rest with
                  | cons a2 rest2 =>
                      cases a2 <;> try rfl
                      cases rest2 <;> simp [hent, hnbr]
                  | nil => rfl
              | nil => rfl
            · simp only [hsh, Bool.false_eq_true, ↓reduceIte]
              have hlistEq : ∀ as,
                  evalDeclExprListAux (evalDeclExprFull (elideProvedLaw p lawName cert) sm1 f inPrev vars mem) as =
                  evalDeclExprListAux (evalDeclExprFull p sm2 f inPrev vars mem) as := by
                intro as; induction as with
                | nil => rfl
                | cons a tl iha =>
                    simp only [evalDeclExprListAux, ih inPrev vars mem a]
                    cases evalDeclExprFull p sm2 f inPrev vars mem a with
                    | none => rfl
                    | some va => rw [iha]
              by_cases h1 : (fn == "abs") = true
              · simp only [h1, ↓reduceIte]
                cases args with
                | cons a xs => cases xs with
                  | nil => dsimp only; rw [ih inPrev vars mem a]
                  | cons _ _ => rfl
                | nil => rfl
              · simp only [h1, Bool.false_eq_true, ↓reduceIte]
                by_cases h2 : (fn == "min") = true
                · simp only [h2, ↓reduceIte]
                  cases args with
                  | cons a r1 => cases r1 with
                    | cons b r2 => cases r2 with
                      | nil => dsimp only; rw [ih inPrev vars mem a, ih inPrev vars mem b]
                      | cons _ _ => rfl
                    | nil => rfl
                  | nil => rfl
                · simp only [h2, Bool.false_eq_true, ↓reduceIte]
                  by_cases h3 : (fn == "max") = true
                  · simp only [h3, ↓reduceIte]
                    cases args with
                    | cons a r1 => cases r1 with
                      | cons b r2 => cases r2 with
                        | nil => dsimp only; rw [ih inPrev vars mem a, ih inPrev vars mem b]
                        | cons _ _ => rfl
                      | nil => rfl
                    | nil => rfl
                  · simp only [h3, Bool.false_eq_true, ↓reduceIte]
                    have hshEq : lookupDeclShape (elideProvedLaw p lawName cert) fn = lookupDeclShape p fn := hshape fn
                    have hstEq : lookupDeclStep (elideProvedLaw p lawName cert) fn = lookupDeclStep p fn := hstep fn
                    rw [hshEq, hstEq]
                    cases lookupDeclShape p fn with
                    | some sd =>
                        dsimp only
                        cases args with
                        | cons a0 rest => cases rest with
                          | nil => dsimp only; rw [ih inPrev vars mem a0]
                          | cons _ _ => rfl
                        | nil => rfl
                    | none =>
                        dsimp only
                        cases lookupDeclStep p fn with
                        | none => rfl
                        | some st =>
                            dsimp only
                            split
                            · rfl
                            · rw [hlistEq args]
                              cases evalDeclExprListAux (evalDeclExprFull p sm2 f inPrev vars mem) args with
                              | none => rfl
                              | some vals => dsimp only; exact ih false _ mem st.body
        | _ => rfl

private theorem evalDeclDynStmts_of_elideLaw (p : DeclProg) (lawName : String) (cert : InductiveLawCert)
    (sm1 sm2 : DeclSlotMap) (hreq : slotMapRuntimeEq sm1 sm2) (exprFuel : Nat) :
    (∀ st env mem,
      evalDeclDynStmt (elideProvedLaw p lawName cert) sm1 exprFuel env mem st =
      evalDeclDynStmt p sm2 exprFuel env mem st) ∧
    (∀ sts env mem,
      evalDeclDynStmts (elideProvedLaw p lawName cert) sm1 exprFuel env mem sts =
      evalDeclDynStmts p sm2 exprFuel env mem sts) := by
  have hreq0 := hreq
  rcases hreq with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15⟩
  have hfld : ∀ nm, sm1.lookupField nm = sm2.lookupField nm := fun nm => by simp [DeclSlotMap.lookupField, h1]
  have hent : ∀ en fn, sm1.lookupEntityField en fn = sm2.lookupEntityField en fn := fun en fn => by simp [DeclSlotMap.lookupEntityField, h2]
  have hpl : ∀ nm, sm1.lookupPool nm = sm2.lookupPool nm := fun nm => by simp [DeclSlotMap.lookupPool, h3]
  have hch : ∀ nm, sm1.lookupChan nm = sm2.lookupChan nm := fun nm => by simp [DeclSlotMap.lookupChan, h4]
  have hdom : ∀ nm, sm1.domainCard nm = sm2.domainCard nm := fun nm => by simp [DeclSlotMap.domainCard, h9]
  have hnbr : ∀ nm, sm1.neighborBaseOf nm = sm2.neighborBaseOf nm := fun nm => by simp [DeclSlotMap.neighborBaseOf, h10]
  have hexpr : ∀ vars mem e,
      evalDeclExprFull (elideProvedLaw p lawName cert) sm1 exprFuel false vars mem e =
      evalDeclExprFull p sm2 exprFuel false vars mem e :=
    fun vars mem e => evalDeclExprFull_of_elideLaw p lawName cert sm1 sm2 hreq0 exprFuel false vars mem e
  have hloop : ∀ (f1 f2 : Nat → Env → Mem → Option (Env × Mem)),
      (∀ i e m, f1 i e m = f2 i e m) →
      ∀ v rem cur e m, evalDeclCountLoop f1 v rem cur e m = evalDeclCountLoop f2 v rem cur e m := by
    intro f1 f2 hf v rem
    induction rem with
    | zero => intro _ _ _; rfl
    | succ r ihr =>
        intro cur e m
        simp only [evalDeclCountLoop, hf]
        cases f2 cur e m with
        | none => rfl
        | some res => exact ihr (cur + 1) _ res.2
  -- Prove mutually by `DynStmt` / `List DynStmt` structural induction
  suffices hmut : ∀ n,
      (∀ st, sizeOf st ≤ n → ∀ env mem,
        evalDeclDynStmt (elideProvedLaw p lawName cert) sm1 exprFuel env mem st =
        evalDeclDynStmt p sm2 exprFuel env mem st) ∧
      (∀ sts, sizeOf sts ≤ n → ∀ env mem,
        evalDeclDynStmts (elideProvedLaw p lawName cert) sm1 exprFuel env mem sts =
        evalDeclDynStmts p sm2 exprFuel env mem sts) by
    exact ⟨fun st env mem => (hmut (sizeOf st)).1 st (Nat.le_refl _) env mem,
           fun sts env mem => (hmut (sizeOf sts)).2 sts (Nat.le_refl _) env mem⟩
  intro n
  induction n with
  | zero =>
      constructor
      · intro st hsz; cases st <;> simp at hsz
      · intro sts hsz; cases sts <;> simp at hsz
  | succ k ih =>
      constructor
      · intro st hsz env mem
        cases st with
        | letS x e => simp [evalDeclDynStmt, hexpr]
        | shear tgt op rhs =>
            cases tgt <;> simp [evalDeclDynStmt, hfld, hent, hexpr]
        | flux f u v q => simp [evalDeclDynStmt, hfld, hexpr]
        | forEach v dom body =>
            simp only [evalDeclDynStmt, hdom]
            cases sm2.domainCard dom with
            | none => rfl
            | some card =>
                have hbd : sizeOf body ≤ k := by simp at hsz; omega
                exact hloop _ _ (fun _ e m => ih.2 body hbd e m) v card 0 _ mem
        | forEdge u v dom body =>
            simp only [evalDeclDynStmt, hnbr]
            cases sm2.neighborBaseOf dom with
            | none => rfl
            | some br =>
                dsimp only; rw [hdom br.1]
                cases sm2.domainCard br.1 with
                | none => rfl
                | some card =>
                    have hbd : sizeOf body ≤ k := by simp at hsz; omega
                    exact hloop _ _ (fun _ e m => ih.2 body hbd _ m) u card 0 _ mem
        | spawn pn init => simp [evalDeclDynStmt, hpl, hexpr]
        | retire pn iv => simp [evalDeclDynStmt, hpl]
        | pushChan cn val => simp [evalDeclDynStmt, hch, hexpr]
        | popChan bn cn => simp [evalDeclDynStmt, hch]
      · intro sts hsz env mem
        cases sts with
        | nil => rfl
        | cons st rest =>
            have hs1 : sizeOf st ≤ k := by simp at hsz; omega
            have hs2 : sizeOf rest ≤ k := by simp at hsz; omega
            simp only [evalDeclDynStmts, ih.1 st hs1 env mem]
            cases evalDeclDynStmt p sm2 exprFuel env mem st with
            | none => rfl
            | some res => exact ih.2 rest hs2 res.1 res.2

private theorem evalDeclWorldItems_of_elideLaw (p : DeclProg) (lawName : String) (cert : InductiveLawCert)
    (sm1 sm2 : DeclSlotMap) (hreq : slotMapRuntimeEq sm1 sm2) (exprFuel : Nat) (tick : BitVec 128) :
    ∀ items env mem,
      evalDeclWorldItems (elideProvedLaw p lawName cert) sm1 exprFuel tick env mem
        (items.filter (fun it => match it with | .lawDecl ld => ld.name != lawName | _ => true)) =
      evalDeclWorldItems p sm2 exprFuel tick env mem items := by
  have hclk : ∀ c m, evalDeclClockCond sm1 tick m c = evalDeclClockCond sm2 tick m c := by
    intro c m
    simp only [evalDeclClockCond, DeclSlotMap.lookupClock, DeclSlotMap.lookupField,
      DeclSlotMap.lookupChan, hreq.1, hreq.2.2.2.1, hreq.2.2.2.2.2.2.2.2.2.2.1]
  have hstU : sm1.usedStateBytes = sm2.usedStateBytes := hreq.2.2.2.2.2.2.2.2.2.2.2.1
  have hdyn := (evalDeclDynStmts_of_elideLaw p lawName cert sm1 sm2 hreq exprFuel).2
  intro items
  induction items with
  | nil => intro _ _; rfl
  | cons it rest ih =>
      intro env mem
      cases it with
      | lawDecl ld =>
          simp only [List.filter_cons, evalDeclWorldItems]
          split
          · simp only [evalDeclWorldItems]; exact ih env mem
          · exact ih env mem
      | dynamicsDecl d =>
          simp only [List.filter_cons, ↓reduceIte, evalDeclWorldItems, hclk, hstU]
          cases evalDeclClockCond sm2 tick mem d.clk with
          | none => rfl
          | some c =>
              dsimp only
              by_cases hc : c = 0
              · simp only [hc, ↓reduceIte]; exact ih env mem
              · simp only [hc, ↓reduceIte]
                cases (if dynStmtsNeedsSnapshot d.body then evalDeclCopyStateToScratch (sm2.usedStateBytes / 4) 0 mem else some mem) with
                | none => rfl
                | some mSnap =>
                    dsimp only
                    rw [hdyn d.body env mSnap]
                    cases evalDeclDynStmts p sm2 exprFuel env mSnap d.body with
                    | none => rfl
                    | some res => exact ih res.1 res.2
      | _ =>
          simp only [List.filter_cons, ↓reduceIte, evalDeclWorldItems]
          exact ih env mem

/-- **Theorem 5 (`staticallyProvedLaw_elision_sound`)**:
    When `checkInductiveLawCert p lawName cert = true`, eliding the runtime `@eval` law check
    via `elideProvedLaw p lawName cert`:
    1. Strictly preserves EVERY non-law world item in identical declaration order,
    2. Certifies that the elided `law` holds unconditionally (`evalDeclLaw p lawName mt = some true`)
       for ALL ticks `t ∈ ℕ` from ANY initial memory `m0` matching `p`'s field initializers,
    3. Synthesizes a valid `MemoryLayout` & `DeclSlotMap` preserving EVERY runtime segment
       allocation (`fields`, `entityFields`, `pools`, `channels`, `usedStateBytes`, etc.), AND
    4. Guarantees `evalDeclStep` on `elideProvedLaw p lawName cert` produces **100% bit-identical**
       final `state`, `output`, `stateHash`, and return tick to `p` on EVERY memory state `m`! -/
theorem staticallyProvedLaw_elision_sound (p : DeclProg) (lawName : String)
    (cert : InductiveLawCert) (hchk : checkInductiveLawCert p lawName cert = true)
    (L : MemoryLayout) (sm : DeclSlotMap) (hlay : layoutOfDecl p = some (L, sm)) :
    let p' := elideProvedLaw p lawName cert
    p'.items.filter (fun it => match it with | .lawDecl _ => false | _ => true) =
      p.items.filter (fun it => match it with | .lawDecl _ => false | _ => true) ∧
    (∀ (m0 : Mem), memMatchesDeclInit p m0 →
      ∀ (t : Nat) (mt : Mem) (ret : BitVec 128),
        evalDeclSteps p m0 t = some (mt, ret) → evalDeclLaw p lawName mt = some true) ∧
    (∃ L' sm', layoutOfDecl p' = some (L', sm') ∧
      slotMapRuntimeEq sm' sm ∧
      ∀ (m : Mem), evalDeclStep p' m = evalDeclStep p m ∧
        ∀ m' r, evalDeclStep p m = some (m', r) →
          ∃ m2 r2, evalDeclStep p' m = some (m2, r2) ∧
            m2.state = m'.state ∧ m2.output = m'.output ∧
            stateHash m2 = stateHash m' ∧ r2 = r) := by
  have hlay0 := hlay
  have hp'eq : elideProvedLaw p lawName cert =
      { p with items := p.items.filter (fun it => match it with | .lawDecl ld => ld.name != lawName | _ => true) } := by
    unfold elideProvedLaw; simp [hchk]
  have hnonlaw : (elideProvedLaw p lawName cert).items.filter (fun it => match it with | .lawDecl _ => false | _ => true) =
      p.items.filter (fun it => match it with | .lawDecl _ => false | _ => true) := by
    rw [hp'eq]
    have hflt : ∀ (xs : List WorldItem),
        (xs.filter (fun it => match it with | .lawDecl ld => ld.name != lawName | _ => true)).filter
          (fun it => match it with | .lawDecl _ => false | _ => true) =
        xs.filter (fun it => match it with | .lawDecl _ => false | _ => true) := by
      intro xs; induction xs with
      | nil => rfl
      | cons x rest ih =>
          cases x with
          | lawDecl ld =>
              simp only [List.filter_cons]
              split
              · simp only [List.filter_cons]; exact ih
              · exact ih
          | _ => simp only [List.filter_cons, ↓reduceIte, ih]
    exact hflt p.items
  unfold layoutOfDecl at hlay
  cases henv : buildDeclEnv p with
  | none => simp [henv] at hlay
  | some env =>
      simp only [henv] at hlay
      split at hlay
      · rename_i hcond
        injection hlay with hpair
        have hL : { stateBytes := align64Pos (buildSlotMap env p).usedStateBytes
                    inputBytes := align64Pos (buildSlotMap env p).usedInputBytes
                    tableBytes := align64Pos (buildSlotMap env p).usedTableBytes
                    outputBytes := align64Pos (buildSlotMap env p).usedOutputBytes
                    evalBytes := align64Pos (buildSlotMap env p).usedEvalBytes
                    scratchBytes := align64Pos (buildSlotMap env p).usedStateBytes
                    maxAstNodes := 16384 } = L := congrArg Prod.fst hpair
        have hsm : buildSlotMap env p = sm := congrArg Prod.snd hpair
        subst hL; subst hsm
        simp only [Bool.and_eq_true] at hcond
        rcases hcond with ⟨hLv, ⟨⟨⟨⟨hs1, hs2⟩, hs3⟩, hs4⟩, hs5⟩⟩
        have henv' : buildDeclEnv (elideProvedLaw p lawName cert) = some env := by
          rw [hp'eq]; unfold buildDeclEnv; rw [buildDeclEnv_go_elideLaw]; exact henv
        let sm' := buildSlotMap env (elideProvedLaw p lawName cert)
        let initSm : DeclSlotMap :=
          { domains := env.indices.filterMap (fun ii => (domainCard env ii.name).map (fun c => (ii.name, c))) ++ env.pools.map (fun pi => (pi.name, pi.maxCap))
            neighbors := env.indices.filterMap (fun ii => match ii.neighborBase with | some base => some (ii.name, (base, ii.neighborRadius)) | none => none)
            clocks := env.clocks, usedStateBytes := 4 }
        have hsmDef : buildSlotMap env p = p.items.foldl buildSlotMapStep initSm := rfl
        have hsm'Def : sm' = (p.items.filter (fun it => match it with | .lawDecl ld => ld.name != lawName | _ => true)).foldl buildSlotMapStep initSm := by
          change buildSlotMap env (elideProvedLaw p lawName cert) = _
          rw [hp'eq]; rfl
        have hbaseEq : slotMapRuntimeEq initSm initSm :=
          ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩
        have hinv := buildSlotMap_elideLaw_inv lawName p.items initSm initSm hbaseEq (Nat.le_refl 0) rfl (fun _ h => by cases h) rfl
        have hreq : slotMapRuntimeEq sm' (buildSlotMap env p) := by
          rw [hsm'Def, hsmDef]; exact hinv.1
        have hevLe : sm'.usedEvalBytes ≤ (buildSlotMap env p).usedEvalBytes := by
          rw [hsm'Def, hsmDef]; exact hinv.2.1
        have hevSp : ∀ s ∈ sm'.evalSpans, s.1 % 4 = 0 ∧ s.1 + s.2 ≤ sm'.usedEvalBytes := by
          rw [hsm'Def]; exact hinv.2.2.2.1
        have hevPd : spansPairwiseDisjoint sm'.evalSpans = true := by
          rw [hsm'Def]; exact hinv.2.2.2.2
        have halignLe : align64Pos sm'.usedEvalBytes ≤ align64Pos (buildSlotMap env p).usedEvalBytes := by
          unfold align64Pos; dsimp only; split <;> split <;> omega
        let L' : MemoryLayout :=
          { stateBytes := align64Pos sm'.usedStateBytes
            inputBytes := align64Pos sm'.usedInputBytes
            tableBytes := align64Pos sm'.usedTableBytes
            outputBytes := align64Pos sm'.usedOutputBytes
            evalBytes := align64Pos sm'.usedEvalBytes
            scratchBytes := align64Pos sm'.usedStateBytes
            maxAstNodes := 16384 }
        have hLv' : L'.valid = true := by
          unfold MemoryLayout.valid MemoryLayout.totalBytes at hLv ⊢
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hLv ⊢
          have hst := hreq.2.2.2.2.2.2.2.2.2.2.2.1
          have hin := hreq.2.2.2.2.2.2.2.2.2.2.2.2.1
          have htb := hreq.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          have hout := hreq.2.2.2.2.2.2.2.2.2.2.2.2.2.2
          have hp0 := align64Pos_pos sm'.usedEvalBytes
          have hm0 := align64Pos_mod64 sm'.usedEvalBytes
          simp only [L', hst, hin, htb, hout] at hLv ⊢
          omega
        have hsp_eq : sm'.stateSpans = (buildSlotMap env p).stateSpans ∧
            sm'.inputSpans = (buildSlotMap env p).inputSpans ∧
            sm'.outputSpans = (buildSlotMap env p).outputSpans ∧
            sm'.tableSpans = (buildSlotMap env p).tableSpans := by
          rcases hreq with ⟨f1, f2, f3, f4, f5, f6, _, _, _, _, _, _, _, _, _⟩
          exact ⟨by simp [DeclSlotMap.stateSpans, f1, f2, f3, f5],
                 by simp [DeclSlotMap.inputSpans, f4],
                 by simp [DeclSlotMap.outputSpans, f4],
                 by simp [DeclSlotMap.tableSpans, f6, f5]⟩
        have hevValid : spansValidIn 0 L'.evalBytes sm'.evalSpans = true := by
          unfold spansValidIn
          simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq]
          refine ⟨?_, hevPd⟩
          intro s hs
          have h1 := hevSp s hs
          have h2 := le_align64Pos sm'.usedEvalBytes
          exact ⟨Nat.zero_le _, h1.1, Nat.le_trans h1.2 h2⟩
        have hslots' :
            spansValidIn 4 L'.stateBytes sm'.stateSpans = true ∧
            spansValidIn 0 L'.inputBytes sm'.inputSpans = true ∧
            spansValidIn 0 L'.outputBytes sm'.outputSpans = true ∧
            spansValidIn 0 L'.tableBytes sm'.tableSpans = true ∧
            spansValidIn 0 L'.evalBytes sm'.evalSpans = true := by
          rw [hsp_eq.1, hsp_eq.2.1, hsp_eq.2.2.1, hsp_eq.2.2.2]
          have hst := hreq.2.2.2.2.2.2.2.2.2.2.2.1
          have hin := hreq.2.2.2.2.2.2.2.2.2.2.2.2.1
          have htb := hreq.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          have hout := hreq.2.2.2.2.2.2.2.2.2.2.2.2.2.2
          exact ⟨by simpa [L', hst] using hs1,
                 by simpa [L', hin] using hs2,
                 by simpa [L', hout] using hs3,
                 by simpa [L', htb] using hs4,
                 hevValid⟩
        have hlay' : layoutOfDecl (elideProvedLaw p lawName cert) = some (L', sm') := by
          unfold layoutOfDecl
          rw [henv']
          dsimp only
          have hc : (L'.valid && (spansValidIn 4 L'.stateBytes sm'.stateSpans &&
              spansValidIn 0 L'.inputBytes sm'.inputSpans &&
              spansValidIn 0 L'.outputBytes sm'.outputSpans &&
              spansValidIn 0 L'.tableBytes sm'.tableSpans &&
              spansValidIn 0 L'.evalBytes sm'.evalSpans)) = true := by
            simp [hLv', hslots'.1, hslots'.2.1, hslots'.2.2.1, hslots'.2.2.2.1, hslots'.2.2.2.2]
          simp [L', sm', hc]
        refine ⟨hnonlaw, fun m0 hinit => inductiveLawCert_sound p lawName cert hchk m0 hinit, L', sm', hlay', hreq, ?_⟩
        intro m
        have hstepEq : evalDeclStep (elideProvedLaw p lawName cert) m = evalDeclStep p m := by
          unfold evalDeclStep
          rw [hlay', hlay0]
          dsimp only
          cases declReadI32 m .state 0 with
          | none => rfl
          | some tick =>
              dsimp only
              have hwi := evalDeclWorldItems_of_elideLaw p lawName cert sm' (buildSlotMap env p) hreq defaultDeclExprFuel tick p.items [] m
              have hitems : (elideProvedLaw p lawName cert).items = p.items.filter (fun it => match it with | .lawDecl ld => ld.name != lawName | _ => true) := by
                rw [hp'eq]
              rw [hitems, hwi]
        refine ⟨hstepEq, ?_⟩
        intro m' r hst
        rw [hstepEq]
        exact ⟨m', r, hst, rfl, rfl, rfl, rfl⟩
      · simp at hlay

/-- Auto-synthesize `FluxConservationCert` for every conserving `law` in a `.Wrela 2.0` `DeclProg`
    (used by `wrela-oracle prove-laws` / `wrela prove`). -/
def autoProveFluxLaws (p : DeclProg) : List (String × Option FluxConservationCert) :=
  if !checkDeclProg p then []
  else
    match layoutOfDecl p with
    | none => []
    | some (_, sm) =>
        p.items.filterMap (fun it =>
          match it with
          | .lawDecl ld =>
              let found := sm.fields.findSome? (fun fs =>
                let cert : FluxConservationCert :=
                  { fieldName := fs.name, expectedSum := (fs.initVal * fs.card) % 4294967296 }
                if checkInductiveLawCert p ld.name (.fluxConservation cert) then some cert else none)
              some (ld.name, found)
          | _ => none)

/-- Pure numeric problem extracted by Lean for untrusted Rust Farkas/SOS synthesis
    (keeps Rust 100% syntax-blind on `.Wrela 2.0` source). -/
inductive DeclLawProblem where
  | farkas (lawName : String) (dim : Nat) (stepMat : List (List Int))
      (stepBias : List Int) (initState : List Int) (law : AffTerm)
  | sos (lawName : String) (dim : Nat) (T : List (List Int))
      (z0 : List Int) (Q : List (List Int)) (boundL : Int)
  deriving Repr, DecidableEq

/-- Symmetrize `Qe` to an exact integer symmetric matrix `Q` with `Q + Q^T = Qe + Qe^T`
    when every off-diagonal sum `Qe[i][j] + Qe[j][i]` is even. -/
def trySymmetrizeQuad (dim : Nat) (Qe : List (List Int)) : Option (List (List Int)) :=
  let sumM := matAdd Qe (matTranspose dim Qe)
  if sumM.all (fun row => row.all (fun v => decide (v % 2 = 0))) then
    some (sumM.map (fun row => row.map (fun v => v / 2)))
  else none

/-- Extract pure numeric Farkas / SOS synthesis problems for every unproved `law` in `p`
    (emitted by `wrela-oracle prove-laws` so Rust `wrela prove` synthesizes real certs
    and submits them back to `wrela-oracle check-law-cert`). -/
def extractLawProblems (p : DeclProg) : List DeclLawProblem :=
  if !checkDeclProg p then []
  else
    match layoutOfDecl p with
    | none => []
    | some (_, sm) =>
        let slots := declStateSlots sm
        let n := slots.length
        let probeB : Nat := 1000
        match extractDeclAffineStep p sm probeB with
        | none => []
        | some (M, d) =>
            let x0 := declInitStateVec sm
            let T := liftAffineToMat n M d
            let z0 := 1 :: x0
            p.items.filterMap fun it =>
              match it with
              | .lawDecl ld =>
                  if !hasUniqueLawName p ld.name then none
                  else
                    -- First try linear Farkas law form
                    let tryAff : Option AffTerm :=
                      match ld.expr with
                      | .binop .le a b =>
                          match declLawSideToAff slots sm probeB a, declLawSideToAff slots sm probeB b with
                          | some (affA, _), some (affB, _) => some (addVecInt affB.1 (scaleVecInt (-1) affA.1), affB.2 - affA.2)
                          | _, _ => none
                      | .binop .ge a b =>
                          match declLawSideToAff slots sm probeB a, declLawSideToAff slots sm probeB b with
                          | some (affA, _), some (affB, _) => some (addVecInt affA.1 (scaleVecInt (-1) affB.1), affA.2 - affB.2)
                          | _, _ => none
                      | .binop .lt a b =>
                          match declLawSideToAff slots sm probeB a, declLawSideToAff slots sm probeB b with
                          | some (affA, _), some (affB, _) => some (addVecInt affB.1 (scaleVecInt (-1) affA.1), affB.2 - affA.2 - 1)
                          | _, _ => none
                      | .binop .gt a b =>
                          match declLawSideToAff slots sm probeB a, declLawSideToAff slots sm probeB b with
                          | some (affA, _), some (affB, _) => some (addVecInt affA.1 (scaleVecInt (-1) affB.1), affA.2 - affB.2 - 1)
                          | _, _ => none
                      | _ => none
                    match tryAff with
                    | some aff => some (.farkas ld.name n M d x0 aff)
                    | none =>
                        -- Otherwise try quadratic SOS law form (`e <= c` or `c >= e`)
                        match ld.expr with
                        | .binop .le lhs (.lit c) =>
                            if c ≤ 2147483647 then
                              match declLawSideToQuad slots sm probeB lhs with
                              | some (Qe, _) =>
                                  (trySymmetrizeQuad (n + 1) Qe).map fun Q =>
                                    .sos ld.name (n + 1) T z0 Q (c : Int)
                              | none => none
                            else none
                        | .binop .ge (.lit c) rhs =>
                            if c ≤ 2147483647 then
                              match declLawSideToQuad slots sm probeB rhs with
                              | some (Qe, _) =>
                                  (trySymmetrizeQuad (n + 1) Qe).map fun Q =>
                                    .sos ld.name (n + 1) T z0 Q (c : Int)
                              | none => none
                            else none
                        | _ => none
              | _ => none

end WrelaSpec

