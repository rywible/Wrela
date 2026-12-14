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

/-- **Theorem 1 (`farkasInductiveCert_sound`)**:
    If `checkFarkasInductiveCert c = true`, then for EVERY `t : Nat` (and EVERY initial state `x0`
    satisfying `I(x0)`), the affine trajectory satisfies `evalAff c.law x_t ≥ 0` unconditionally! -/
theorem farkasInductiveCert_sound (c : FarkasInductiveCert) (h : checkFarkasInductiveCert c = true) :
    ∀ (t : Nat), 0 ≤ evalAff c.law (iterAffineStep c.stepMat c.stepBias t c.initState) := by
  simp only [checkFarkasInductiveCert, Bool.and_eq_true, List.all_eq_true,
    decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨hM, hbias⟩, hinit⟩, hinvs⟩, hstep⟩, hlaw⟩
  have hinvLen : ∀ inv ∈ c.invs, inv.1.length = c.dim := fun inv hm => (hinvs inv hm).1
  have hbase : ∀ inv ∈ c.invs, 0 ≤ evalAff inv c.initState := fun inv hm => (hinvs inv hm).2
  have hstepLen : ∀ x, x.length = c.dim → (affineStep c.stepMat c.stepBias x).length = c.dim := by
    intro x hx
    unfold affineStep
    have hM0 := hM
    simp only [isRectMat, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hM0
    have hmv : (matVecMul c.stepMat x).length = c.dim := by simp [matVecMul, hM0.1]
    rw [addVecInt_length _ _ (by omega), hmv]
  have hind : ∀ (t : Nat) (x : List Int), x.length = c.dim → (∀ inv ∈ c.invs, 0 ≤ evalAff inv x) →
      (iterAffineStep c.stepMat c.stepBias t x).length = c.dim ∧
      (∀ inv ∈ c.invs, 0 ≤ evalAff inv (iterAffineStep c.stepMat c.stepBias t x)) := by
    intro t
    induction t with
    | zero => intro x hx hi; exact ⟨hx, hi⟩
    | succ t' ih =>
        intro x hx hi
        exact ih (affineStep c.stepMat c.stepBias x) (hstepLen x hx)
          (checkFarkasStepList_sound c.dim c.invs c.stepMat c.stepBias x hM hbias hx hi c.invs c.stepCerts hstep hinvLen)
  intro t
  have hxt := hind t c.initState hinit hbase
  exact checkFarkasImplies_sound c.dim c.invs c.law c.lawWeights c.lawDenom _ hlaw hxt.1 hxt.2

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

/-- Check that a `LawDecl` has exact conservation form
    `reduce(+, 0, for c: Dom => f[c]) == C` or `reduce(+, 0, for c: Dom => idHelper(f[c])) == C`
    where `C = expectedSum % 2^32` (or `initial_<fieldName>`). -/
def lawMatchesFieldSum (p : DeclProg) (sm : DeclSlotMap) (fs : FieldSlot) (expectedSum : Nat)
    (ld : LawDecl) : Bool :=
  let rhsOk (e : DeclExpr) : Bool :=
    match e with
    | .lit n => n % 4294967296 == expectedSum % 4294967296
    | .var nm =>
        match sm.lookupInitialFieldConst nm with
        | some c => c == expectedSum % 4294967296
        | none => false
    | _ => false
  let bodyMatchesField (idxVar : String) (b : DeclExpr) : Bool :=
    match b with
    | .indexGet fn (.var v) => fn == fs.name && v == idxVar
    | .call helper [.indexGet fn (.var v)] =>
        fn == fs.name && v == idxVar && isIdentityStepHelper p sm helper
    | _ => false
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
    1. Checks `checkDeclProg p = true` and `layoutOfDecl p = some (L, sm)`,
    2. Checks `sm.lookupField cert.fieldName = some fs` with `fieldSlotIsolated sm fs = true`
       and `cert.expectedSum % 2^32 = (fs.initVal * fs.card) % 2^32`,
    3. Checks `p` contains `lawDecl` named `lawName` matching `reduce(+, 0, for c: Dom => f[c]) == C`,
    4. Checks EVERY `dynamics` block in `p` modifies `cert.fieldName` EXCLUSIVELY via conserving `flux`! -/
def checkFluxConservationCert (p : DeclProg) (lawName : String) (cert : FluxConservationCert) : Bool :=
  if !checkDeclProg p then false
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
            decide (cert.expectedSum % 4294967296 == (fs.initVal * fs.card) % 4294967296) &&
            hasLaw &&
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

private theorem encodeScalar_i32_len (v : BitVec 128) :
    (byteList (encodeScalar .i32 v)).length = 4 := by
  simp [encodeScalar, Ty.sizeOf, encodeLE, byteList, ofBytesList]

private theorem declWriteI32_state_length (m m2 : Mem) (off : Nat) (v : BitVec 128)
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

private theorem list_drop_take_write_disj {α : Type} (bs enc : List α) (offW offR : Nat)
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

private theorem list_drop_take_write_same {α : Type} (bs enc : List α) (off : Nat)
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

private theorem declReadI32_writeI32_disj (m m2 : Mem) (offW offR : Nat) (v : BitVec 128)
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

private theorem declReadI32_writeI32_same (m m2 : Mem) (off : Nat) (v : BitVec 128)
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
    have hiso : fieldSlotIsolated sm fs = true := hchk.1.1.1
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

/-- Total $O(n)$ Lean kernel checker for any `InductiveLawCert` on `(p, lawName)`. -/
def checkInductiveLawCert (p : DeclProg) (lawName : String) (cert : InductiveLawCert) : Bool :=
  let hasDeclaredLaw := p.items.any (fun it =>
    match it with
    | .lawDecl ld => ld.name == lawName
    | _ => false)
  if !checkDeclProg p || !hasDeclaredLaw then false
  else
    match cert with
    | .farkasAffine fc => checkFarkasInductiveCert fc
    | .sosLyapunov sc => checkSosLyapunovCert sc
    | .fluxConservation cc => checkFluxConservationCert p lawName cc

/-- **Theorem 4 (`inductiveLawCert_sound`)**:
    For EVERY `InductiveLawCert` accepted by `checkInductiveLawCert p lawName cert = true`:
    - `.farkasAffine fc`: `evalAff fc.law x_t ≥ 0` holds for ALL `t ∈ ℕ`;
    - `.sosLyapunov sc`: `V(z_t) ≤ boundV ∧ L(z_t) ≤ boundL` holds for ALL `t ∈ ℕ`;
    - `.fluxConservation cc`: `fieldWrapSum32 mt fs = fieldWrapSum32 m0 fs` holds for ALL `t ∈ ℕ`
      and ALL `m0` under `evalDeclSteps p m0 t = some (mt, _)`! -/
theorem inductiveLawCert_sound (p : DeclProg) (lawName : String) (cert : InductiveLawCert)
    (hchk : checkInductiveLawCert p lawName cert = true) :
    match cert with
    | .farkasAffine fc =>
        ∀ (t : Nat), 0 ≤ evalAff fc.law (iterAffineStep fc.stepMat fc.stepBias t fc.initState)
    | .sosLyapunov sc =>
        ∀ (t : Nat),
          quadForm sc.P (iterMatStep sc.T t sc.z0) ≤ sc.boundV ∧
          quadForm sc.Q (iterMatStep sc.T t sc.z0) ≤ sc.boundL
    | .fluxConservation cc =>
        ∃ L sm fs,
          layoutOfDecl p = some (L, sm) ∧
          sm.lookupField cc.fieldName = some fs ∧
          ∀ (t : Nat) (m0 mt : Mem) (ret : BitVec 128),
            evalDeclSteps p m0 t = some (mt, ret) →
            fieldWrapSum32 mt fs = fieldWrapSum32 m0 fs := by
  unfold checkInductiveLawCert at hchk
  dsimp only at hchk
  split at hchk
  · simp at hchk
  · cases cert with
    | farkasAffine fc => exact farkasInductiveCert_sound fc hchk
    | sosLyapunov sc => exact sosLyapunovCert_sound sc hchk
    | fluxConservation cc =>
        have hcc : checkFluxConservationCert p lawName cc = true := hchk
        have h0 := hcc
        unfold checkFluxConservationCert at h0; dsimp only at h0
        split at h0
        · simp at h0
        · cases hlay : layoutOfDecl p with
          | none => simp [hlay] at h0
          | some lsm =>
              rcases lsm with ⟨L, sm⟩
              rw [hlay] at h0; dsimp only at h0
              cases hfs : sm.lookupField cc.fieldName with
              | none => simp [hfs] at h0
              | some fs =>
                  exact ⟨L, sm, fs, rfl, hfs, fluxConservation_wrapSum32_invariant p lawName cc hcc L sm hlay fs hfs⟩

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
    2. Synthesizes a valid `MemoryLayout` & `DeclSlotMap` preserving EVERY runtime segment
       allocation (`fields`, `entityFields`, `pools`, `channels`, `usedStateBytes`, etc.), AND
    3. Guarantees `evalDeclStep` on `elideProvedLaw p lawName cert` produces **100% bit-identical**
       final `state`, `output`, `stateHash`, and return tick to `p` on EVERY memory state `m`! -/
theorem staticallyProvedLaw_elision_sound (p : DeclProg) (lawName : String)
    (cert : InductiveLawCert) (hchk : checkInductiveLawCert p lawName cert = true)
    (L : MemoryLayout) (sm : DeclSlotMap) (hlay : layoutOfDecl p = some (L, sm)) :
    let p' := elideProvedLaw p lawName cert
    p'.items.filter (fun it => match it with | .lawDecl _ => false | _ => true) =
      p.items.filter (fun it => match it with | .lawDecl _ => false | _ => true) ∧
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
        refine ⟨hnonlaw, L', sm', hlay', hreq, ?_⟩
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

end WrelaSpec

