/-
  WrelaSpec.FrontierGeometry — Phase 10 Frontier Proof-Carrying Geometry:
  1. Tropical algebraic geometry (min-plus & max-plus affine expressions for SDF CSG
     and piecewise-linear ReLU layers) + exact integer Farkas Lemma dual certificate
     checkers (`checkFarkasMinCert`, `checkFarkasMaxCert`, `farkas_tropical_min_prune_sound`,
     `farkas_tropical_max_prune_sound`, `tropical_minkowski_dist_sound`).
  2. Affine arithmetic with correlated noise cancellation & conservative `fix16`
     rounding error absorption (`affine_add_sound`, `affine_sub_sound`,
     `affine_interval_bound_sound`, `affine_mul_fix16_sound`), directional Lipschitz
     segment-tracing zero-tunneling (`lipschitz_segment_no_tunneling`), and hierarchical
     Morton octree block-skipping (`morton_block_skip_sound`).
  3. Positivstellensatz Sum-of-Squares (SOS) exact integer `L D L^T` (`D ≥ 0`) Gram
     matrix certificates (`sos_ldlt_nonneg`, `checkSosCellCert`,
     `positivstellensatz_sdf_lower_bound_sound`) for curved SDF empty-space skipping.
  4. Ultrametric 3D Morton code bit-interleaving (`morton3D`) and exact non-Archimedean
     octree Lowest Common Ancestor (LCA) isometry (`morton_ultrametric_triangle`,
     `morton_xor_lca_depth_sound`).
  5. Kernel-checked anti-vacuity positive + negative witnesses (`phase10_anti_vacuity_witnesses`).

  TCB hygiene: 100% pure total Lean 4; zero `sorry`, `admit`, `axiom`, `native_decide`,
  `Float`, `partial`, `unsafe`, `opaque`, `extern`.
-/

namespace WrelaSpec

/-! ## 1. Tropical Algebraic Geometry & Exact Integer Farkas Certificates -/

/-- Exact integer inner product of two vectors represented as `List Int`. -/
def dotIntList : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => a * b + dotIntList as bs

theorem dotIntList_nil_left (bs : List Int) : dotIntList [] bs = 0 := by
  cases bs <;> rfl

theorem dotIntList_nil_right (as : List Int) : dotIntList as [] = 0 := by
  cases as <;> rfl

/-- Scale an integer vector by a scalar `k`. -/
def scaleVecInt (k : Int) (v : List Int) : List Int :=
  v.map (fun x => k * x)

/-- Coordinate-wise vector addition (assuming equal length). -/
def addVecInt : List Int → List Int → List Int
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => (x + y) :: addVecInt xs ys

/-- Coordinate-wise vector subtraction (padding shorter list with `0`). -/
def subVecInt : List Int → List Int → List Int
  | [], ys => ys.map (fun y => -y)
  | xs, [] => xs
  | x :: xs, y :: ys => (x - y) :: subVecInt xs ys

private theorem int_le_of_mul_le_mul_left (c a b : Int) (hc : 0 < c) (h : c * a ≤ c * b) : a ≤ b := by
  by_cases hle : a ≤ b
  · exact hle
  · have hge1 : b + 1 ≤ a := by omega
    have hm : c * (b + 1) ≤ c * a := Int.mul_le_mul_of_nonneg_left hge1 (by omega)
    have hd : c * (b + 1) = c * b + c := by rw [Int.mul_add, Int.mul_one]
    omega

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have hn : 0 ≤ -x := by omega
    have hm : 0 ≤ (-x) * (-x) := Int.mul_nonneg hn hn
    rw [Int.neg_mul_neg] at hm
    exact hm

theorem dotIntList_scale_left (k : Int) (as bs : List Int) :
    dotIntList (scaleVecInt k as) bs = k * dotIntList as bs := by
  induction as generalizing bs with
  | nil => simp [scaleVecInt, dotIntList]
  | cons a as ih =>
      cases bs with
      | nil => simp [scaleVecInt, dotIntList]
      | cons b bs =>
          simp only [scaleVecInt, List.map, dotIntList]
          have hih := ih bs
          unfold scaleVecInt at hih
          rw [hih]
          have h1 : k * a * b = k * (a * b) := Int.mul_assoc k a b
          rw [h1, ← Int.mul_add]

theorem dotIntList_add_left (as bs xs : List Int)
    (ha : as.length = xs.length) (hb : bs.length = xs.length) :
    dotIntList (addVecInt as bs) xs = dotIntList as xs + dotIntList bs xs := by
  induction as generalizing bs xs with
  | nil =>
      cases xs with
      | nil =>
          cases bs with
          | nil => rfl
          | cons _ _ => simp at hb
      | cons _ _ => simp at ha
  | cons a as ih =>
      cases xs with
      | nil => simp at ha
      | cons x xs =>
          cases bs with
          | nil => simp at hb
          | cons b bs =>
              simp only [addVecInt, dotIntList]
              simp only [List.length_cons, Nat.add_right_cancel_iff] at ha hb
              rw [ih bs xs ha hb]
              have hdist : (a + b) * x = a * x + b * x := Int.add_mul a b x
              omega

theorem dotIntList_sub_left (as bs xs : List Int)
    (ha : as.length = xs.length) (hb : bs.length = xs.length) :
    dotIntList (subVecInt as bs) xs = dotIntList as xs - dotIntList bs xs := by
  induction as generalizing bs xs with
  | nil =>
      cases xs with
      | nil =>
          cases bs with
          | nil => rfl
          | cons _ _ => simp at hb
      | cons _ _ => simp at ha
  | cons a as ih =>
      cases xs with
      | nil => simp at ha
      | cons x xs =>
          cases bs with
          | nil => simp at hb
          | cons b bs =>
              simp only [subVecInt, dotIntList]
              simp only [List.length_cons, Nat.add_right_cancel_iff] at ha hb
              rw [ih bs xs ha hb]
              have hdist : (a - b) * x = a * x - b * x := Int.sub_mul a b x
              omega

theorem addVecInt_length (as bs : List Int) (h : as.length = bs.length) :
    (addVecInt as bs).length = as.length := by
  induction as generalizing bs with
  | nil =>
      cases bs with
      | nil => rfl
      | cons _ _ => simp at h
  | cons a as ih =>
      cases bs with
      | nil => simp at h
      | cons b bs =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at h
          simp [addVecInt, ih bs h]

/-- Affine linear form `a · x + c` used in tropical CSG / piecewise-linear ReLU layers. -/
abbrev AffTerm := List Int × Int

def evalAff (t : AffTerm) (x : List Int) : Int :=
  dotIntList t.1 x + t.2

/-- Tropical min-plus evaluation over a non-empty list of affine forms. -/
def tropicalMinFold : Int → List AffTerm → List Int → Int
  | acc, [], _ => acc
  | acc, t :: ts, x => tropicalMinFold (min acc (evalAff t x)) ts x

def tropicalMin (ts : List AffTerm) (x : List Int) : Option Int :=
  match ts with
  | [] => none
  | t :: rest => some (tropicalMinFold (evalAff t x) rest x)

/-- Tropical max-plus evaluation over a non-empty list of affine forms. -/
def tropicalMaxFold : Int → List AffTerm → List Int → Int
  | acc, [], _ => acc
  | acc, t :: ts, x => tropicalMaxFold (max acc (evalAff t x)) ts x

def tropicalMax (ts : List AffTerm) (x : List Int) : Option Int :=
  match ts with
  | [] => none
  | t :: rest => some (tropicalMaxFold (evalAff t x) rest x)

private theorem tropicalMinFold_le_acc (acc : Int) (ts : List AffTerm) (x : List Int) :
    tropicalMinFold acc ts x ≤ acc := by
  induction ts generalizing acc with
  | nil => exact Int.le_refl acc
  | cons t ts ih =>
      simp only [tropicalMinFold]
      exact Int.le_trans (ih (min acc (evalAff t x))) (Int.min_le_left _ _)

private theorem tropicalMinFold_le_mem (acc : Int) (ts : List AffTerm) (x : List Int)
    (t : AffTerm) (ht : t ∈ ts) :
    tropicalMinFold acc ts x ≤ evalAff t x := by
  induction ts generalizing acc with
  | nil => cases ht
  | cons hd tl ih =>
      simp only [tropicalMinFold]
      rcases List.mem_cons.mp ht with rfl | htl
      · exact Int.le_trans (tropicalMinFold_le_acc _ tl x) (Int.min_le_right _ _)
      · exact ih (min acc (evalAff hd x)) htl

private theorem tropicalMinFold_min_left (a b : Int) (ts : List AffTerm) (x : List Int) :
    tropicalMinFold (min a b) ts x = min a (tropicalMinFold b ts x) := by
  induction ts generalizing a b with
  | nil => rfl
  | cons t ts ih =>
      simp only [tropicalMinFold]
      have hassoc : min (min a b) (evalAff t x) = min a (min b (evalAff t x)) := by omega
      rw [hassoc]
      exact ih a (min b (evalAff t x))

private theorem tropicalMaxFold_ge_acc (acc : Int) (ts : List AffTerm) (x : List Int) :
    acc ≤ tropicalMaxFold acc ts x := by
  induction ts generalizing acc with
  | nil => exact Int.le_refl acc
  | cons t ts ih =>
      simp only [tropicalMaxFold]
      exact Int.le_trans (Int.le_max_left _ _) (ih (max acc (evalAff t x)))

private theorem tropicalMaxFold_ge_mem (acc : Int) (ts : List AffTerm) (x : List Int)
    (t : AffTerm) (ht : t ∈ ts) :
    evalAff t x ≤ tropicalMaxFold acc ts x := by
  induction ts generalizing acc with
  | nil => cases ht
  | cons hd tl ih =>
      simp only [tropicalMaxFold]
      rcases List.mem_cons.mp ht with rfl | htl
      · exact Int.le_trans (Int.le_max_right _ _) (tropicalMaxFold_ge_acc _ tl x)
      · exact ih (max acc (evalAff hd x)) htl

private theorem tropicalMaxFold_max_left (a b : Int) (ts : List AffTerm) (x : List Int) :
    tropicalMaxFold (max a b) ts x = max a (tropicalMaxFold b ts x) := by
  induction ts generalizing a b with
  | nil => rfl
  | cons t ts ih =>
      simp only [tropicalMaxFold]
      have hassoc : max (max a b) (evalAff t x) = max a (max b (evalAff t x)) := by omega
      rw [hassoc]
      exact ih a (max b (evalAff t x))

/-- Exact integer Farkas dual witness certifying that `pruned` is tropically dominated
    by the convex combination `(weights / denom)` of `kept` affine forms. -/
structure FarkasCert where
  weights : List Int
  denom   : Int
  kept    : List AffTerm
  pruned  : AffTerm
  deriving Repr, DecidableEq

/-- Zero vector of length `dim`. -/
def zeroVecInt (dim : Nat) : List Int := List.replicate dim 0

/-- Weighted sum of coefficient vectors `∑_i w_i * a_i` in dimension `dim`. -/
def weightedSumVec (dim : Nat) : List Int → List AffTerm → List Int
  | [], _ => zeroVecInt dim
  | _, [] => zeroVecInt dim
  | w :: ws, t :: ts => addVecInt (scaleVecInt w t.1) (weightedSumVec dim ws ts)

/-- Weighted sum of biases `∑_i w_i * c_i`. -/
def weightedSumBias : List Int → List AffTerm → Int
  | [], _ => 0
  | _, [] => 0
  | w :: ws, t :: ts => w * t.2 + weightedSumBias ws ts

/-- Weighted sum of evaluations `∑_i w_i * (a_i · x + c_i)`. -/
def weightedSumEval (x : List Int) : List Int → List AffTerm → Int
  | [], _ => 0
  | _, [] => 0
  | w :: ws, t :: ts => w * evalAff t x + weightedSumEval x ws ts

private theorem dotIntList_zero_left (dim : Nat) (x : List Int) :
    dotIntList (List.replicate dim 0) x = 0 := by
  induction dim generalizing x with
  | zero => simp [dotIntList]
  | succ d ih =>
      cases x with
      | nil => simp [dotIntList]
      | cons x0 xs => simp [List.replicate, dotIntList, ih xs]

private theorem weightedSumVec_length (dim : Nat) (ws : List Int) (ts : List AffTerm)
    (hlen : ws.length = ts.length) (hdim : ∀ t ∈ ts, t.1.length = dim) :
    (weightedSumVec dim ws ts).length = dim := by
  induction ws generalizing ts with
  | nil => simp [weightedSumVec, zeroVecInt]
  | cons w ws ih =>
      cases ts with
      | nil => simp at hlen
      | cons t ts =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
          have ht : t.1.length = dim := hdim t (by simp)
          have hts : ∀ t' ∈ ts, t'.1.length = dim := fun t' hm => hdim t' (by simp [hm])
          have hrest := ih ts hlen hts
          simp only [weightedSumVec]
          rw [addVecInt_length _ _ (by simp [scaleVecInt, ht, hrest])]
          simp [scaleVecInt, ht]

private theorem weightedSumEval_eq (dim : Nat) (ws : List Int) (ts : List AffTerm) (x : List Int)
    (hlen : ws.length = ts.length) (hx : x.length = dim)
    (hdim : ∀ t ∈ ts, t.1.length = dim) :
    weightedSumEval x ws ts = dotIntList (weightedSumVec dim ws ts) x + weightedSumBias ws ts := by
  induction ws generalizing ts with
  | nil =>
      cases ts with
      | nil => simp [weightedSumEval, weightedSumVec, zeroVecInt, weightedSumBias, dotIntList_zero_left]
      | cons _ _ => simp at hlen
  | cons w ws ih =>
      cases ts with
      | nil => simp at hlen
      | cons t ts =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
          have ht : t.1.length = dim := hdim t (by simp)
          have hts : ∀ t' ∈ ts, t'.1.length = dim := fun t' hm => hdim t' (by simp [hm])
          simp only [weightedSumEval, weightedSumVec, weightedSumBias, evalAff]
          rw [ih ts hlen hts]
          have hlenS : (scaleVecInt w t.1).length = x.length := by simp [scaleVecInt, ht, hx]
          have hlenR : (weightedSumVec dim ws ts).length = x.length := by
            rw [weightedSumVec_length dim ws ts hlen hts, hx]
          rw [dotIntList_add_left _ _ x hlenS hlenR, dotIntList_scale_left]
          have hdist : w * (dotIntList t.1 x + t.2) = w * dotIntList t.1 x + w * t.2 := Int.mul_add _ _ _
          omega

private theorem weightedSumEval_ge_mul (ws : List Int) (ts : List AffTerm) (x : List Int) (m : Int)
    (hlen : ws.length = ts.length)
    (hnonneg : ∀ w ∈ ws, 0 ≤ w)
    (hge : ∀ t ∈ ts, m ≤ evalAff t x) :
    ws.sum * m ≤ weightedSumEval x ws ts := by
  induction ws generalizing ts with
  | nil =>
      cases ts with
      | nil => simp [weightedSumEval]
      | cons _ _ => simp at hlen
  | cons w ws ih =>
      cases ts with
      | nil => simp at hlen
      | cons t ts =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
          have hw0 : 0 ≤ w := hnonneg w (by simp)
          have ht : m ≤ evalAff t x := hge t (by simp)
          have hhead : w * m ≤ w * evalAff t x := Int.mul_le_mul_of_nonneg_left ht hw0
          have htail := ih ts hlen (fun w' hm => hnonneg w' (by simp [hm]))
            (fun t' hm => hge t' (by simp [hm]))
          simp only [List.sum_cons, weightedSumEval]
          have hdist : (w + ws.sum) * m = w * m + ws.sum * m := Int.add_mul w ws.sum m
          omega

private theorem weightedSumEval_le_mul (ws : List Int) (ts : List AffTerm) (x : List Int) (M : Int)
    (hlen : ws.length = ts.length)
    (hnonneg : ∀ w ∈ ws, 0 ≤ w)
    (hle : ∀ t ∈ ts, evalAff t x ≤ M) :
    weightedSumEval x ws ts ≤ ws.sum * M := by
  induction ws generalizing ts with
  | nil =>
      cases ts with
      | nil => simp [weightedSumEval]
      | cons _ _ => simp at hlen
  | cons w ws ih =>
      cases ts with
      | nil => simp at hlen
      | cons t ts =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
          have hw0 : 0 ≤ w := hnonneg w (by simp)
          have ht : evalAff t x ≤ M := hle t (by simp)
          have hhead : w * evalAff t x ≤ w * M := Int.mul_le_mul_of_nonneg_left ht hw0
          have htail := ih ts hlen (fun w' hm => hnonneg w' (by simp [hm]))
            (fun t' hm => hle t' (by simp [hm]))
          simp only [List.sum_cons, weightedSumEval]
          have hdist : (w + ws.sum) * M = w * M + ws.sum * M := Int.add_mul w ws.sum M
          omega

/-- **Exact Integer Farkas Dual Checker for Tropical `min`-Plus Redundancy Pruning** (`O(k · dim)`):
    Verifies `D > 0`, `kept ≠ []`, `λ_i ≥ 0`, `∑ λ_i = D`, `∑ λ_i a_i = D · b`, and
    `∑ λ_i c_i ≤ D · d` so `b · x + d ≥ min_i (a_i · x + c_i)` holds identically for all `x ∈ Z^dim`! -/
def checkFarkasMinCert (cert : FarkasCert) (dim : Nat) : Bool :=
  decide (0 < cert.denom) &&
  !(cert.kept.isEmpty) &&
  (cert.weights.length == cert.kept.length) &&
  cert.weights.all (fun w => decide (0 ≤ w)) &&
  (cert.weights.sum == cert.denom) &&
  (cert.pruned.1.length == dim) &&
  cert.kept.all (fun t => t.1.length == dim) &&
  (weightedSumVec dim cert.weights cert.kept == scaleVecInt cert.denom cert.pruned.1) &&
  decide (weightedSumBias cert.weights cert.kept ≤ cert.denom * cert.pruned.2)

/-- **Exact Integer Farkas Dual Checker for Tropical `max`-Plus Redundancy Pruning** (`O(k · dim)`):
    Verifies `D > 0`, `kept ≠ []`, `λ_i ≥ 0`, `∑ λ_i = D`, `∑ λ_i a_i = D · b`, and
    `∑ λ_i c_i ≥ D · d` so `b · x + d ≤ max_i (a_i · x + c_i)` holds identically for all `x ∈ Z^dim`! -/
def checkFarkasMaxCert (cert : FarkasCert) (dim : Nat) : Bool :=
  decide (0 < cert.denom) &&
  !(cert.kept.isEmpty) &&
  (cert.weights.length == cert.kept.length) &&
  cert.weights.all (fun w => decide (0 ≤ w)) &&
  (cert.weights.sum == cert.denom) &&
  (cert.pruned.1.length == dim) &&
  cert.kept.all (fun t => t.1.length == dim) &&
  (weightedSumVec dim cert.weights cert.kept == scaleVecInt cert.denom cert.pruned.1) &&
  decide (cert.denom * cert.pruned.2 ≤ weightedSumBias cert.weights cert.kept)

/-- **Farkas Tropical `min`-Plus Pruning Soundness Theorem**:
    If `checkFarkasMinCert cert dim = true`, then deleting `cert.pruned` from the tropical
    `min`-plus expression `cert.pruned :: cert.kept` is bit-exact for ALL `x ∈ Z^dim`! -/
theorem farkas_tropical_min_prune_sound (cert : FarkasCert) (dim : Nat) (x : List Int)
    (hchk : checkFarkasMinCert cert dim = true) (hx : x.length = dim) :
    tropicalMin (cert.pruned :: cert.kept) x = tropicalMin cert.kept x := by
  unfold checkFarkasMinCert at hchk
  simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff_exists_mem,
    decide_eq_true_eq, beq_iff_eq] at hchk
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨hden, hne⟩, hlen⟩, hnonnegB⟩, hsum⟩, _⟩, hdimsB⟩, hvec⟩, hbias⟩ := hchk
  have hnonneg : ∀ w ∈ cert.weights, 0 ≤ w := fun w hw => by
    have := List.all_eq_true.mp hnonnegB w hw; simp at this; exact this
  have hdims : ∀ t ∈ cert.kept, t.1.length = dim := fun t ht => by
    have := List.all_eq_true.mp hdimsB t ht; simp at this; exact this
  cases hk : cert.kept with
  | nil => simp [hk] at hne
  | cons hd tl =>
      let m := tropicalMinFold (evalAff hd x) tl x
      have hge : ∀ t ∈ cert.kept, m ≤ evalAff t x := by
        intro t ht
        rw [hk] at ht
        rcases List.mem_cons.mp ht with rfl | htl
        · exact tropicalMinFold_le_acc _ tl x
        · exact tropicalMinFold_le_mem _ tl x t htl
      have h1 : cert.denom * m ≤ weightedSumEval x cert.weights cert.kept := by
        rw [← hsum]
        exact weightedSumEval_ge_mul cert.weights cert.kept x m hlen hnonneg hge
      have h2 := weightedSumEval_eq dim cert.weights cert.kept x hlen hx hdims
      rw [hvec, dotIntList_scale_left] at h2
      have h3 : cert.denom * m ≤ cert.denom * evalAff cert.pruned x := by
        unfold evalAff
        have hdist : cert.denom * (dotIntList cert.pruned.1 x + cert.pruned.2) =
            cert.denom * dotIntList cert.pruned.1 x + cert.denom * cert.pruned.2 := Int.mul_add _ _ _
        omega
      have hm_le : m ≤ evalAff cert.pruned x :=
        int_le_of_mul_le_mul_left cert.denom m (evalAff cert.pruned x) hden h3
      simp only [tropicalMin, tropicalMinFold]
      rw [tropicalMinFold_min_left]
      congr 1
      change min (evalAff cert.pruned x) m = m
      omega

/-- **Farkas Tropical `max`-Plus Pruning Soundness Theorem**:
    If `checkFarkasMaxCert cert dim = true`, then deleting `cert.pruned` from the tropical
    `max`-plus expression `cert.pruned :: cert.kept` is bit-exact for ALL `x ∈ Z^dim`! -/
theorem farkas_tropical_max_prune_sound (cert : FarkasCert) (dim : Nat) (x : List Int)
    (hchk : checkFarkasMaxCert cert dim = true) (hx : x.length = dim) :
    tropicalMax (cert.pruned :: cert.kept) x = tropicalMax cert.kept x := by
  unfold checkFarkasMaxCert at hchk
  simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff_exists_mem,
    decide_eq_true_eq, beq_iff_eq] at hchk
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨hden, hne⟩, hlen⟩, hnonnegB⟩, hsum⟩, _⟩, hdimsB⟩, hvec⟩, hbias⟩ := hchk
  have hnonneg : ∀ w ∈ cert.weights, 0 ≤ w := fun w hw => by
    have := List.all_eq_true.mp hnonnegB w hw; simp at this; exact this
  have hdims : ∀ t ∈ cert.kept, t.1.length = dim := fun t ht => by
    have := List.all_eq_true.mp hdimsB t ht; simp at this; exact this
  cases hk : cert.kept with
  | nil => simp [hk] at hne
  | cons hd tl =>
      let M := tropicalMaxFold (evalAff hd x) tl x
      have hle : ∀ t ∈ cert.kept, evalAff t x ≤ M := by
        intro t ht
        rw [hk] at ht
        rcases List.mem_cons.mp ht with rfl | htl
        · exact tropicalMaxFold_ge_acc _ tl x
        · exact tropicalMaxFold_ge_mem _ tl x t htl
      have h1 : weightedSumEval x cert.weights cert.kept ≤ cert.denom * M := by
        rw [← hsum]
        exact weightedSumEval_le_mul cert.weights cert.kept x M hlen hnonneg hle
      have h2 := weightedSumEval_eq dim cert.weights cert.kept x hlen hx hdims
      rw [hvec, dotIntList_scale_left] at h2
      have h3 : cert.denom * evalAff cert.pruned x ≤ cert.denom * M := by
        unfold evalAff
        have hdist : cert.denom * (dotIntList cert.pruned.1 x + cert.pruned.2) =
            cert.denom * dotIntList cert.pruned.1 x + cert.denom * cert.pruned.2 := Int.mul_add _ _ _
        omega
      have hle_M : evalAff cert.pruned x ≤ M :=
        int_le_of_mul_le_mul_left cert.denom (evalAff cert.pruned x) M hden h3
      simp only [tropicalMax, tropicalMaxFold]
      rw [tropicalMaxFold_max_left]
      congr 1
      change max (evalAff cert.pruned x) M = M
      omega

private theorem tropicalMinFold_shift (acc off : Int) (ts : List AffTerm) (x : List Int) :
    tropicalMinFold (acc + off) (ts.map (fun t => (t.1, t.2 + off))) x =
    tropicalMinFold acc ts x + off := by
  induction ts generalizing acc with
  | nil => rfl
  | cons t ts ih =>
      simp only [List.map, tropicalMinFold, evalAff]
      have hmin : min (acc + off) (dotIntList t.1 x + (t.2 + off)) =
          min acc (dotIntList t.1 x + t.2) + off := by omega
      rw [hmin]
      exact ih (min acc (dotIntList t.1 x + t.2))

private theorem tropicalMaxFold_shift (acc off : Int) (ts : List AffTerm) (x : List Int) :
    tropicalMaxFold (acc + off) (ts.map (fun t => (t.1, t.2 + off))) x =
    tropicalMaxFold acc ts x + off := by
  induction ts generalizing acc with
  | nil => rfl
  | cons t ts ih =>
      simp only [List.map, tropicalMaxFold, evalAff]
      have hmax : max (acc + off) (dotIntList t.1 x + (t.2 + off)) =
          max acc (dotIntList t.1 x + t.2) + off := by omega
      rw [hmax]
      exact ih (max acc (dotIntList t.1 x + t.2))

/-- **Tropical Minkowski Sum Distribution Theorem**:
    Factoring a shared offset/dilation `off` out of a tropical `min` or `max` CSG
    tree preserves exact evaluation for every input `x`. -/
theorem tropical_minkowski_dist_sound (ts : List AffTerm) (x : List Int) (off : Int) :
    tropicalMin (ts.map (fun t => (t.1, t.2 + off))) x = (tropicalMin ts x).map (· + off) ∧
    tropicalMax (ts.map (fun t => (t.1, t.2 + off))) x = (tropicalMax ts x).map (· + off) := by
  cases ts with
  | nil => simp [tropicalMin, tropicalMax]
  | cons t rest =>
      constructor
      · simp only [List.map, tropicalMin, Option.map_some, evalAff]
        have h0 : dotIntList t.1 x + (t.2 + off) = (dotIntList t.1 x + t.2) + off := by omega
        rw [h0, tropicalMinFold_shift]
      · simp only [List.map, tropicalMax, Option.map_some, evalAff]
        have h0 : dotIntList t.1 x + (t.2 + off) = (dotIntList t.1 x + t.2) + off := by omega
        rw [h0, tropicalMaxFold_shift]

/-! ## 2. Affine Arithmetic, Directional Lipschitz Segment Tracing & Morton Block Skipping -/

/-- Exact integer affine form `center + ∑_i coeffs[i] · (ε_i / S) ± err` (`|ε_i| ≤ S`). -/
structure AffineForm where
  center : Int
  coeffs : List Int
  err    : Int
  deriving Repr, DecidableEq

/-- Exact integer absolute value (linearly transparent to `omega`). -/
def absInt (z : Int) : Int := if 0 ≤ z then z else -z

/-- `L1` norm of an integer list `∑ |c_i|`. -/
def listAbsSum : List Int → Int
  | [] => 0
  | c :: cs => absInt c + listAbsSum cs

theorem listAbsSum_nonneg (l : List Int) : 0 ≤ listAbsSum l := by
  induction l with
  | nil => simp [listAbsSum]
  | cons c cs ih => simp only [listAbsSum, absInt]; split <;> omega

/-- Conservative half-width radius `∑ |c_i| + err` of an affine form. -/
def affineRadius (af : AffineForm) : Int :=
  listAbsSum af.coeffs + af.err

/-- Exact containment predicate: `v` is represented by `af` at fixed-point scale `S > 0`
    under noise assignment `eps` (where each `eps_i ∈ [-S, S]` represents `ε_i ∈ [-1, 1]`). -/
def affineContains (af : AffineForm) (S : Int) (eps : List Int) (v : Int) : Prop :=
  0 < S ∧ 0 ≤ af.err ∧
  -(S * af.err) ≤ S * v - (S * af.center + dotIntList af.coeffs eps) ∧
  S * v - (S * af.center + dotIntList af.coeffs eps) ≤ S * af.err

/-- Affine addition preserving correlated noise symbols. -/
def affineAdd (a b : AffineForm) : AffineForm :=
  { center := a.center + b.center
    coeffs := addVecInt a.coeffs b.coeffs
    err := a.err + b.err }

/-- Affine subtraction with exact correlated noise cancellation (`a - a` zeroes `coeffs`!). -/
def affineSub (a b : AffineForm) : AffineForm :=
  { center := a.center - b.center
    coeffs := subVecInt a.coeffs b.coeffs
    err := a.err + b.err }

/-- **Affine Addition Soundness Theorem** (tracks correlated noise cancellation). -/
theorem affine_add_sound (a b : AffineForm) (S : Int) (eps : List Int) (va vb : Int)
    (ha : affineContains a S eps va) (hb : affineContains b S eps vb)
    (hla : a.coeffs.length = eps.length) (hlb : b.coeffs.length = eps.length) :
    affineContains (affineAdd a b) S eps (va + vb) := by
  obtain ⟨hS, hae, halo, hahi⟩ := ha
  obtain ⟨_, hbe, hblo, hbhi⟩ := hb
  refine ⟨hS, by simp [affineAdd]; omega, ?_, ?_⟩
  · simp only [affineAdd]
    rw [dotIntList_add_left a.coeffs b.coeffs eps hla hlb]
    have d1 : S * (va + vb) = S * va + S * vb := Int.mul_add _ _ _
    have d2 : S * (a.center + b.center) = S * a.center + S * b.center := Int.mul_add _ _ _
    have d3 : S * (a.err + b.err) = S * a.err + S * b.err := Int.mul_add _ _ _
    omega
  · simp only [affineAdd]
    rw [dotIntList_add_left a.coeffs b.coeffs eps hla hlb]
    have d1 : S * (va + vb) = S * va + S * vb := Int.mul_add _ _ _
    have d2 : S * (a.center + b.center) = S * a.center + S * b.center := Int.mul_add _ _ _
    have d3 : S * (a.err + b.err) = S * a.err + S * b.err := Int.mul_add _ _ _
    omega

/-- **Affine Subtraction Soundness Theorem** (exact correlated noise cancellation). -/
theorem affine_sub_sound (a b : AffineForm) (S : Int) (eps : List Int) (va vb : Int)
    (ha : affineContains a S eps va) (hb : affineContains b S eps vb)
    (hla : a.coeffs.length = eps.length) (hlb : b.coeffs.length = eps.length) :
    affineContains (affineSub a b) S eps (va - vb) := by
  obtain ⟨hS, hae, halo, hahi⟩ := ha
  obtain ⟨_, hbe, hblo, hbhi⟩ := hb
  refine ⟨hS, by simp [affineSub]; omega, ?_, ?_⟩
  · simp only [affineSub]
    rw [dotIntList_sub_left a.coeffs b.coeffs eps hla hlb]
    have d1 : S * (va - vb) = S * va - S * vb := Int.mul_sub _ _ _
    have d2 : S * (a.center - b.center) = S * a.center - S * b.center := Int.mul_sub _ _ _
    have d3 : S * (a.err + b.err) = S * a.err + S * b.err := Int.mul_add _ _ _
    omega
  · simp only [affineSub]
    rw [dotIntList_sub_left a.coeffs b.coeffs eps hla hlb]
    have d1 : S * (va - vb) = S * va - S * vb := Int.mul_sub _ _ _
    have d2 : S * (a.center - b.center) = S * a.center - S * b.center := Int.mul_sub _ _ _
    have d3 : S * (a.err + b.err) = S * a.err + S * b.err := Int.mul_add _ _ _
    omega

private theorem abs_mul_le_of_bound (c e S : Int) (_hS : 0 < S) (he : -S ≤ e ∧ e ≤ S) :
    -(S * absInt c) ≤ c * e ∧ c * e ≤ S * absInt c := by
  unfold absInt
  by_cases hc : 0 ≤ c
  · simp only [hc, ↓reduceIte]
    have h1 : c * (-S) ≤ c * e := Int.mul_le_mul_of_nonneg_left he.1 hc
    have h2 : c * e ≤ c * S := Int.mul_le_mul_of_nonneg_left he.2 hc
    have hm1 : c * (-S) = -(S * c) := by rw [Int.mul_neg, Int.mul_comm]
    have hm2 : c * S = S * c := Int.mul_comm c S
    omega
  · simp only [hc, ↓reduceIte]
    have hnc : 0 ≤ -c := by omega
    have h1 : (-c) * (-S) ≤ (-c) * e := Int.mul_le_mul_of_nonneg_left he.1 hnc
    have h2 : (-c) * e ≤ (-c) * S := Int.mul_le_mul_of_nonneg_left he.2 hnc
    have hm0 : (-c) * e = -(c * e) := Int.neg_mul c e
    have hm1 : (-c) * (-S) = -(S * (-c)) := by rw [Int.mul_neg, Int.mul_comm]
    have hm2 : (-c) * S = S * (-c) := Int.mul_comm (-c) S
    omega

private theorem dotIntList_bounded_by_absSum (cs eps : List Int) (S : Int) (hS : 0 < S)
    (heps : ∀ e ∈ eps, -S ≤ e ∧ e ≤ S) :
    -(S * listAbsSum cs) ≤ dotIntList cs eps ∧ dotIntList cs eps ≤ S * listAbsSum cs := by
  induction cs generalizing eps with
  | nil => simp [listAbsSum, dotIntList]
  | cons c cs ih =>
      cases eps with
      | nil =>
          have hnn := listAbsSum_nonneg (c :: cs)
          have hm : 0 ≤ S * listAbsSum (c :: cs) := Int.mul_nonneg (by omega) hnn
          simp only [dotIntList]; omega
      | cons e es =>
          have he := heps e (by simp)
          have hhead := abs_mul_le_of_bound c e S hS he
          have htail := ih es (fun e' hm => heps e' (by simp [hm]))
          simp only [dotIntList, listAbsSum]
          have hdist : S * (absInt c + listAbsSum cs) =
              S * absInt c + S * listAbsSum cs := Int.mul_add _ _ _
          omega

/-- **Affine-to-Interval Concretization Soundness Theorem**:
    Every value `v` contained in `af` under bounded noise `eps_i ∈ [-S, S]` lies strictly
    inside `[af.center - affineRadius af, af.center + affineRadius af]`. -/
theorem affine_interval_bound_sound (af : AffineForm) (S : Int) (eps : List Int) (v : Int)
    (hc : affineContains af S eps v) (heps : ∀ e ∈ eps, -S ≤ e ∧ e ≤ S) :
    af.center - affineRadius af ≤ v ∧ v ≤ af.center + affineRadius af := by
  obtain ⟨hS, _, hlo, hhi⟩ := hc
  have hdot := dotIntList_bounded_by_absSum af.coeffs eps S hS heps
  have hrad : S * affineRadius af = S * listAbsSum af.coeffs + S * af.err := Int.mul_add _ _ _
  have hSlo : S * (af.center - affineRadius af) ≤ S * v := by
    have d1 : S * (af.center - affineRadius af) = S * af.center - S * affineRadius af := Int.mul_sub _ _ _
    omega
  have hShi : S * v ≤ S * (af.center + affineRadius af) := by
    have d1 : S * (af.center + affineRadius af) = S * af.center + S * affineRadius af := Int.mul_add _ _ _
    omega
  exact ⟨int_le_of_mul_le_mul_left S _ _ hS hSlo, int_le_of_mul_le_mul_left S _ _ hS hShi⟩

/-- Conservative fixed-point affine multiplication `(a * b) / S` at scale `S > 0`.
    Absorbs the bilinear cross-term `rA * rB` and `Int.ediv` rounding error into `err`. -/
def affineMulFix (a b : AffineForm) (S : Int) : AffineForm :=
  let rA := affineRadius a
  let rB := affineRadius b
  let nonlin := (absInt a.center * rB + absInt b.center * rA + rA * rB) / S + 3
  { center := (a.center * b.center) / S
    coeffs := []
    err := nonlin }

private theorem int_mul_abs_le (x y bx by_ : Int)
    (hx : -bx ≤ x ∧ x ≤ bx) (hy : -by_ ≤ y ∧ y ≤ by_) (hbx : 0 ≤ bx) (hby : 0 ≤ by_) :
    -(bx * by_) ≤ x * y ∧ x * y ≤ bx * by_ := by
  by_cases hxp : 0 ≤ x <;> by_cases hyp : 0 ≤ y
  · have h1 : 0 ≤ x * y := Int.mul_nonneg hxp hyp
    have h2 : x * y ≤ bx * by_ := Int.mul_le_mul hx.2 hy.2 hyp hbx
    have hnn : 0 ≤ bx * by_ := Int.mul_nonneg hbx hby
    omega
  · have hyn : 0 ≤ -y := by omega
    have h1 : 0 ≤ x * (-y) := Int.mul_nonneg hxp hyn
    have h2 : x * (-y) ≤ bx * by_ := Int.mul_le_mul hx.2 (by omega) hyn hbx
    have heq : x * (-y) = -(x * y) := Int.mul_neg x y
    have hnn : 0 ≤ bx * by_ := Int.mul_nonneg hbx hby
    omega
  · have hxn : 0 ≤ -x := by omega
    have h1 : 0 ≤ (-x) * y := Int.mul_nonneg hxn hyp
    have h2 : (-x) * y ≤ bx * by_ := Int.mul_le_mul (by omega) hy.2 hyp hbx
    have heq : (-x) * y = -(x * y) := Int.neg_mul x y
    have hnn : 0 ≤ bx * by_ := Int.mul_nonneg hbx hby
    omega
  · have hxn : 0 ≤ -x := by omega
    have hyn : 0 ≤ -y := by omega
    have h1 : 0 ≤ (-x) * (-y) := Int.mul_nonneg hxn hyn
    have h2 : (-x) * (-y) ≤ bx * by_ := Int.mul_le_mul (by omega) (by omega) hyn hbx
    have heq : (-x) * (-y) = x * y := Int.neg_mul_neg x y
    have hnn : 0 ≤ bx * by_ := Int.mul_nonneg hbx hby
    omega

/-- **Fixed-Point Affine Multiplication Soundness Theorem**:
    `affineMulFix a b S` conservatively encloses `(va * vb) / S` with exact rounding-error absorption. -/
theorem affine_mul_fix16_sound (a b : AffineForm) (S : Int) (eps : List Int) (va vb : Int)
    (ha : affineContains a S eps va) (hb : affineContains b S eps vb)
    (heps : ∀ e ∈ eps, -S ≤ e ∧ e ≤ S) :
    affineContains (affineMulFix a b S) S eps ((va * vb) / S) := by
  have hS : 0 < S := ha.1
  have hia := affine_interval_bound_sound a S eps va ha heps
  have hib := affine_interval_bound_sound b S eps vb hb heps
  let rA := affineRadius a
  let rB := affineRadius b
  have hrA : 0 ≤ rA := by unfold rA affineRadius; have := listAbsSum_nonneg a.coeffs; have := ha.2.1; omega
  have hrB : 0 ≤ rB := by unfold rB affineRadius; have := listAbsSum_nonneg b.coeffs; have := hb.2.1; omega
  let da := va - a.center
  let db := vb - b.center
  have hda : -rA ≤ da ∧ da ≤ rA := by omega
  have hdb : -rB ≤ db ∧ db ≤ rB := by omega
  have hca_abs : -absInt a.center ≤ a.center ∧ a.center ≤ absInt a.center := by unfold absInt; split <;> omega
  have hcb_abs : -absInt b.center ≤ b.center ∧ b.center ≤ absInt b.center := by unfold absInt; split <;> omega
  have hca_nn : 0 ≤ absInt a.center := by unfold absInt; split <;> omega
  have hcb_nn : 0 ≤ absInt b.center := by unfold absInt; split <;> omega
  have ht1 := int_mul_abs_le a.center db (absInt a.center) rB hca_abs hdb hca_nn hrB
  have ht2 := int_mul_abs_le b.center da (absInt b.center) rA hcb_abs hda hcb_nn hrA
  have ht3 := int_mul_abs_le da db rA rB hda hdb hrA hrB
  let Bsum := absInt a.center * rB + absInt b.center * rA + rA * rB
  have hBsum_nn : 0 ≤ Bsum := by
    have m1 : 0 ≤ absInt a.center * rB := Int.mul_nonneg hca_nn hrB
    have m2 : 0 ≤ absInt b.center * rA := Int.mul_nonneg hcb_nn hrA
    have m3 : 0 ≤ rA * rB := Int.mul_nonneg hrA hrB
    omega
  have hdiff_eq : va * vb - a.center * b.center = a.center * db + b.center * da + da * db := by
    have hv1 : va = a.center + da := by omega
    have hv2 : vb = b.center + db := by omega
    rw [hv1, hv2]
    grind
  have hdiff_bnd : -Bsum ≤ va * vb - a.center * b.center ∧ va * vb - a.center * b.center ≤ Bsum := by
    rw [hdiff_eq]; omega
  -- Connect exact `Int.ediv` truncation: `S * (z / S) ≤ z < S * (z / S) + S`.
  have hdiv_bnd : ∀ z : Int, 0 ≤ z - S * (z / S) ∧ z - S * (z / S) < S := by
    intro z
    have hmod := Int.mul_ediv_add_emod z S
    have hnn := Int.emod_nonneg z (by omega : S ≠ 0)
    have hlt := Int.emod_lt_of_pos z hS
    omega
  have hd1 := hdiv_bnd (va * vb)
  have hd2 := hdiv_bnd (a.center * b.center)
  have hd3 := hdiv_bnd Bsum
  have hqnn : 0 ≤ Bsum / S := Int.ediv_nonneg hBsum_nn (by omega)
  refine ⟨hS, ?_, ?_, ?_⟩
  · simp only [affineMulFix]; change 0 ≤ Bsum / S + 3; omega
  · simp only [affineMulFix, dotIntList]
    have hmul3 : S * (Bsum / S + 3) = S * (Bsum / S) + 3 * S := by
      rw [Int.mul_add]; omega
    change -(S * (Bsum / S + 3)) ≤ S * (va * vb / S) - (S * (a.center * b.center / S) + 0)
    omega
  · simp only [affineMulFix, dotIntList]
    have hmul3 : S * (Bsum / S + 3) = S * (Bsum / S) + 3 * S := by
      rw [Int.mul_add]; omega
    change S * (va * vb / S) - (S * (a.center * b.center / S) + 0) ≤ S * (Bsum / S + 3)
    omega

/-- **Directional Lipschitz Segment-Tracing Zero-Tunneling Theorem (`@bounds_fn` v2)**:
    If a ray SDF `d : Int → Int` has directional Lipschitz constant `L / S` (`S > 0, L ≥ 0`)
    and `S · d(t0) ≥ L · step` (`step ≥ 0`), then the ray NEVER tunnels through the surface
    anywhere on `[t0, t0 + step]`: `d(t0 + s) ≥ 0` for every `0 ≤ s ≤ step`! -/
theorem lipschitz_segment_no_tunneling (d : Int → Int) (S L t0 step : Int)
    (hS : 0 < S) (hL : 0 ≤ L) (_hstep : 0 ≤ step)
    (hlip : ∀ t1 t2 : Int, S * (d t1 - d t2) ≤ L * absInt (t1 - t2))
    (hsafe : L * step ≤ S * d t0) :
    ∀ s : Int, 0 ≤ s → s ≤ step → 0 ≤ d (t0 + s) := by
  intro s hs0 hsle
  have h1 := hlip t0 (t0 + s)
  have habs : absInt (t0 - (t0 + s)) = s := by unfold absInt; split <;> omega
  rw [habs] at h1
  have hLs : L * s ≤ L * step := Int.mul_le_mul_of_nonneg_left hsle hL
  have hdist : S * (d t0 - d (t0 + s)) = S * d t0 - S * d (t0 + s) := Int.mul_sub _ _ _
  have hSd_nn : S * 0 ≤ S * d (t0 + s) := by rw [Int.mul_zero]; omega
  exact int_le_of_mul_le_mul_left S 0 (d (t0 + s)) hS hSd_nn

/-- **Hierarchical Morton Octree Empty-Block Skipping Theorem**:
    If a 3D SDF `f` is `(L / S)`-Lipschitz in `L1` and at an octree block center
    `(cx, cy, cz)` of half-width `halfW ≥ 0` we have `S · f(cx, cy, cz) > 3 · L · halfW`,
    then `f(x, y, z) > 0` for EVERY point inside the 3D octree cube — skipping the
    entire subtree is bit-exact with zero surface misses! -/
theorem morton_block_skip_sound (f : Int → Int → Int → Int) (S L cx cy cz halfW : Int)
    (hS : 0 < S) (hL : 0 ≤ L) (_hW : 0 ≤ halfW)
    (hlip : ∀ x1 y1 z1 x2 y2 z2 : Int,
      S * (f x1 y1 z1 - f x2 y2 z2) ≤
        L * (absInt (x1 - x2) + absInt (y1 - y2) + absInt (z1 - z2)))
    (hsafe : 3 * L * halfW < S * f cx cy cz) :
    ∀ x y z : Int,
      cx - halfW ≤ x → x ≤ cx + halfW →
      cy - halfW ≤ y → y ≤ cy + halfW →
      cz - halfW ≤ z → z ≤ cz + halfW →
      0 < f x y z := by
  intro x y z hxlo hxhi hylo hyhi hzlo hzhi
  have h1 := hlip cx cy cz x y z
  have hax : absInt (cx - x) ≤ halfW := by unfold absInt; split <;> omega
  have hay : absInt (cy - y) ≤ halfW := by unfold absInt; split <;> omega
  have haz : absInt (cz - z) ≤ halfW := by unfold absInt; split <;> omega
  have hsum_le : absInt (cx - x) + absInt (cy - y) + absInt (cz - z) ≤ 3 * halfW := by omega
  have hLmul := Int.mul_le_mul_of_nonneg_left hsum_le hL
  have h3 : L * (3 * halfW) = 3 * L * halfW := by grind
  have hdist : S * (f cx cy cz - f x y z) = S * f cx cy cz - S * f x y z := Int.mul_sub _ _ _
  have hSf_pos : 0 < S * f x y z := by omega
  by_cases hpos : 0 < f x y z
  · exact hpos
  · have hle : f x y z ≤ 0 := by omega
    have hmul : S * f x y z ≤ S * 0 := Int.mul_le_mul_of_nonneg_left hle (by omega)
    rw [Int.mul_zero] at hmul
    omega

/-! ## 3. Positivstellensatz Sum-of-Squares (SOS) Exact Integer `L D L^T` Certificates -/

/-- Exact integer matrix-vector multiplication `M · z`. -/
def matVecMul (M : List (List Int)) (z : List Int) : List Int :=
  M.map (fun row => dotIntList row z)

/-- Exact integer quadratic form `z^T Q z`. -/
def quadForm (Q : List (List Int)) (z : List Int) : Int :=
  dotIntList z (matVecMul Q z)

/-- Exact integer matrix addition (element-wise). -/
def matAdd : List (List Int) → List (List Int) → List (List Int)
  | [], B => B
  | A, [] => A
  | rA :: rAs, rB :: rBs => addVecInt rA rB :: matAdd rAs rBs

/-- Exact integer matrix scaling `k · M`. -/
def matScale (k : Int) (M : List (List Int)) : List (List Int) :=
  M.map (scaleVecInt k)

/-- Constant-monomial matrix `c · e_0 e_0^T` of dimension `n`: `quadForm (constQuadMat c n) (1 :: xs) = c`. -/
def constQuadMat (c : Int) (n : Nat) : List (List Int) :=
  match n with
  | 0 => []
  | n' + 1 => (c :: List.replicate n' 0) :: List.replicate n' (List.replicate (n' + 1) 0)

/-- Outer product `d_r · v v^T` (rank-1 PSD Gram block for column `v` and weight `d_r`). -/
def rank1Gram (d : Int) (v : List Int) : List (List Int) :=
  v.map (fun vi => v.map (fun vj => d * (vi * vj)))

/-- Sum of rank-1 PSD Gram blocks `∑_r d_r · v_r v_r^T`, i.e., `L D L^T` stored column-wise
    as `cols : List (List Int)` (the columns of `L`) and diagonal `d : List Int`! -/
def ldltGramCols (dim : Nat) : List Int → List (List Int) → List (List Int)
  | [], _ => List.replicate dim (List.replicate dim 0)
  | _, [] => List.replicate dim (List.replicate dim 0)
  | dk :: ds, col :: cols => matAdd (rank1Gram dk col) (ldltGramCols dim ds cols)

private theorem dotIntList_map_mul_right (c : Int) (xs ys : List Int) :
    dotIntList xs (ys.map (fun y => c * y)) = c * dotIntList xs ys := by
  induction xs generalizing ys with
  | nil => simp [dotIntList]
  | cons x xs ih =>
      cases ys with
      | nil => simp [dotIntList]
      | cons y ys =>
          simp only [List.map, dotIntList]
          rw [ih ys]
          have h1 : x * (c * y) = c * (x * y) := by grind
          rw [h1, ← Int.mul_add]

private theorem quadForm_rank1 (d : Int) (v z : List Int) (hlen : v.length = z.length) :
    quadForm (rank1Gram d v) z = d * (dotIntList v z * dotIntList v z) := by
  unfold quadForm matVecMul rank1Gram
  have hrow : ∀ vi : Int,
      dotIntList (v.map (fun vj => d * (vi * vj))) z = d * (vi * dotIntList v z) := by
    intro vi
    have hmap : v.map (fun vj => d * (vi * vj)) = scaleVecInt (d * vi) v := by
      unfold scaleVecInt
      induction v with
      | nil => rfl
      | cons a as ih => simp [Int.mul_assoc]
    rw [hmap, dotIntList_scale_left, Int.mul_assoc]
  have hmv : (v.map (fun vi => v.map (fun vj => d * (vi * vj)))).map (fun row => dotIntList row z) =
      v.map (fun vi => (d * dotIntList v z) * vi) := by
    rw [List.map_map]
    apply List.map_congr_left
    intro vi _
    simp only [Function.comp_apply, hrow vi]
    grind
  rw [hmv, dotIntList_map_mul_right]
  have hcomm : dotIntList z v = dotIntList v z := by
    clear hrow hmv
    induction v generalizing z with
    | nil => cases z <;> rfl
    | cons a as ih =>
        cases z with
        | nil => rfl
        | cons b bs =>
            simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
            simp only [dotIntList, ih bs hlen, Int.mul_comm]
  rw [hcomm]; grind

private theorem quadForm_zero (dim : Nat) (z : List Int) :
    quadForm (List.replicate dim (List.replicate dim 0)) z = 0 := by
  unfold quadForm matVecMul
  have h1 : (List.replicate dim (List.replicate dim 0)).map (fun row => dotIntList row z) =
      List.replicate dim 0 := by
    rw [List.map_replicate]
    congr 1
    exact dotIntList_zero_left dim z
  rw [h1]
  clear h1
  induction z generalizing dim with
  | nil => simp [dotIntList]
  | cons x xs ih =>
      cases dim with
      | zero => simp [List.replicate, dotIntList]
      | succ d => simp [List.replicate, dotIntList, ih d]

private theorem matAdd_length (A B : List (List Int)) (h : A.length = B.length) :
    (matAdd A B).length = A.length := by
  induction A generalizing B with
  | nil => cases B with | nil => rfl | cons _ _ => simp at h
  | cons a as ih =>
      cases B with
      | nil => simp at h
      | cons b bs =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at h
          simp [matAdd, ih bs h]

private theorem matAdd_row_length (A B : List (List Int)) (dim : Nat)
    (hA : A.length = dim) (hB : B.length = dim)
    (hrA : ∀ r ∈ A, r.length = dim) (hrB : ∀ r ∈ B, r.length = dim) :
    ∀ r ∈ matAdd A B, r.length = dim := by
  induction A generalizing B with
  | nil =>
      cases B with
      | nil => intro r hr; cases hr
      | cons _ _ => simp at hA hB; omega
  | cons a as ih =>
      cases B with
      | nil => simp at hA hB; omega
      | cons b bs =>
          intro r hr
          simp only [matAdd, List.mem_cons] at hr
          rcases hr with rfl | hrest
          · have ha : a.length = dim := hrA a (by simp)
            have hb : b.length = dim := hrB b (by simp)
            rw [addVecInt_length a b (by omega), ha]
          · cases dim with
            | zero => simp at hA
            | succ d' =>
                -- Use a simpler length-preserving helper without changing `dim`
                exact by
                  have hsub : ∀ (X Y : List (List Int)), X.length = Y.length →
                      (∀ x ∈ X, x.length = d' + 1) → (∀ y ∈ Y, y.length = d' + 1) →
                      ∀ u ∈ matAdd X Y, u.length = d' + 1 := by
                    intro X
                    induction X with
                    | nil => intro Y hxy _ hy u hu; cases Y with | nil => cases hu | cons _ _ => simp at hxy
                    | cons x xs ihx =>
                        intro Y hxy hx hy u hu
                        cases Y with
                        | nil => simp at hxy
                        | cons y ys =>
                            simp only [matAdd, List.mem_cons] at hu
                            rcases hu with rfl | htl
                            · have hx0 := hx x (by simp)
                              have hy0 := hy y (by simp)
                              rw [addVecInt_length x y (by omega), hx0]
                            · simp only [List.length_cons, Nat.add_right_cancel_iff] at hxy
                              exact ihx ys hxy (fun a' h => hx a' (by simp [h]))
                                (fun b' h => hy b' (by simp [h])) u htl
                  simp only [List.length_cons, Nat.add_right_cancel_iff] at hA hB
                  exact hsub as bs (by omega)
                    (fun a' h => hrA a' (by simp [h]))
                    (fun b' h => hrB b' (by simp [h])) r hrest

private theorem quadForm_matAdd (A B : List (List Int)) (z : List Int)
    (hA : A.length = z.length) (hB : B.length = z.length)
    (hrA : ∀ r ∈ A, r.length = z.length) (hrB : ∀ r ∈ B, r.length = z.length) :
    quadForm (matAdd A B) z = quadForm A z + quadForm B z := by
  unfold quadForm matVecMul
  have hmv : (matAdd A B).map (fun row => dotIntList row z) =
      addVecInt (A.map (fun row => dotIntList row z)) (B.map (fun row => dotIntList row z)) := by
    have hgen : ∀ (X Y : List (List Int)), X.length = Y.length →
        (∀ r ∈ X, r.length = z.length) → (∀ r ∈ Y, r.length = z.length) →
        (matAdd X Y).map (fun row => dotIntList row z) =
        addVecInt (X.map (fun row => dotIntList row z)) (Y.map (fun row => dotIntList row z)) := by
      intro X
      induction X with
      | nil =>
          intro Y hxy _ _
          cases Y with
          | nil => rfl
          | cons _ _ => simp at hxy
      | cons x xs ihx =>
          intro Y hxy hx hy
          cases Y with
          | nil => simp at hxy
          | cons y ys =>
              simp only [List.length_cons, Nat.add_right_cancel_iff] at hxy
              simp only [matAdd, List.map, addVecInt]
              rw [dotIntList_add_left x y z (hx x (by simp)) (hy y (by simp))]
              rw [ihx ys hxy (fun r hr => hx r (by simp [hr])) (fun r hr => hy r (by simp [hr]))]
    exact hgen A B (by omega) hrA hrB
  rw [hmv]
  have hdot_add_right : ∀ (u v w : List Int), v.length = u.length → w.length = u.length →
      dotIntList u (addVecInt v w) = dotIntList u v + dotIntList u w := by
    intro u
    induction u with
    | nil => intro v w hv hw; simp [dotIntList]
    | cons u0 us ih =>
        intro v w hv hw
        cases v with
        | nil => simp at hv
        | cons v0 vs =>
            cases w with
            | nil => simp at hw
            | cons w0 ws =>
                simp only [List.length_cons, Nat.add_right_cancel_iff] at hv hw
                simp only [addVecInt, dotIntList]
                rw [ih vs ws hv hw]
                have hd : u0 * (v0 + w0) = u0 * v0 + u0 * w0 := Int.mul_add _ _ _
                omega
  exact hdot_add_right z _ _ (by simp [hA]) (by simp [hB])

private theorem quadForm_matScale (k : Int) (M : List (List Int)) (z : List Int) :
    quadForm (matScale k M) z = k * quadForm M z := by
  unfold quadForm matVecMul matScale
  have hmv : (M.map (scaleVecInt k)).map (fun row => dotIntList row z) =
      (M.map (fun row => dotIntList row z)).map (fun y => k * y) := by
    rw [List.map_map, List.map_map]
    apply List.map_congr_left
    intro row _
    simp only [Function.comp_apply, dotIntList_scale_left]
  rw [hmv, dotIntList_map_mul_right]

private theorem ldltGramCols_shape (dim : Nat) (d : List Int) (cols : List (List Int))
    (hlen : d.length = cols.length) (hcols : ∀ c ∈ cols, c.length = dim) :
    (ldltGramCols dim d cols).length = dim ∧
    ∀ r ∈ ldltGramCols dim d cols, r.length = dim := by
  induction d generalizing cols with
  | nil =>
      simp only [ldltGramCols, List.length_replicate, true_and]
      intro r hr
      rw [List.mem_replicate] at hr
      rw [hr.2, List.length_replicate]
  | cons dk ds ih =>
      cases cols with
      | nil => simp at hlen
      | cons col cols =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
          have hc0 : col.length = dim := hcols col (by simp)
          have hrest := ih cols hlen (fun c hc => hcols c (by simp [hc]))
          have hr1_len : (rank1Gram dk col).length = dim := by simp [rank1Gram, hc0]
          have hr1_rows : ∀ r ∈ rank1Gram dk col, r.length = dim := by
            intro r hr; simp only [rank1Gram, List.mem_map] at hr
            obtain ⟨_, _, rfl⟩ := hr; simp [hc0]
          simp only [ldltGramCols]
          refine ⟨?_, matAdd_row_length _ _ dim hr1_len hrest.1 hr1_rows hrest.2⟩
          rw [matAdd_length _ _ (by omega), hr1_len]

/-- **Sum-of-Squares `L D L^T` Positive Semi-Definiteness Theorem**:
    For ANY dimension `dim`, ANY non-negative diagonal vector `d` (`∀ dk ∈ d, 0 ≤ dk`),
    ANY column matrix `cols` (`∀ c ∈ cols, c.length = dim`), and ANY vector `z ∈ Z^dim`,
    the quadratic form `z^T (L D L^T) z` is ALWAYS non-negative! -/
theorem sos_ldlt_nonneg (dim : Nat) (d : List Int) (cols : List (List Int)) (z : List Int)
    (hlen : d.length = cols.length) (hz : z.length = dim)
    (hcols : ∀ c ∈ cols, c.length = dim) (hd : ∀ dk ∈ d, 0 ≤ dk) :
    0 ≤ quadForm (ldltGramCols dim d cols) z := by
  induction d generalizing cols with
  | nil =>
      simp only [ldltGramCols, quadForm_zero]
      exact Int.le_refl 0
  | cons dk ds ih =>
      cases cols with
      | nil => simp at hlen
      | cons col cols =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
          have hc0 : col.length = dim := hcols col (by simp)
          have hdk : 0 ≤ dk := hd dk (by simp)
          have hrest_shape := ldltGramCols_shape dim ds cols hlen (fun c hc => hcols c (by simp [hc]))
          have hr1_len : (rank1Gram dk col).length = z.length := by simp [rank1Gram, hc0, hz]
          have hr1_rows : ∀ r ∈ rank1Gram dk col, r.length = z.length := by
            intro r hr; simp only [rank1Gram, List.mem_map] at hr
            obtain ⟨_, _, rfl⟩ := hr; simp [hc0, hz]
          have hrest_len : (ldltGramCols dim ds cols).length = z.length := by rw [hrest_shape.1, hz]
          have hrest_rows : ∀ r ∈ ldltGramCols dim ds cols, r.length = z.length := by
            intro r hr; rw [hrest_shape.2 r hr, hz]
          simp only [ldltGramCols]
          rw [quadForm_matAdd _ _ z hr1_len hrest_len hr1_rows hrest_rows]
          rw [quadForm_rank1 dk col z (by omega)]
          have hsq : 0 ≤ dotIntList col z * dotIntList col z := int_sq_nonneg _
          have hterm : 0 ≤ dk * (dotIntList col z * dotIntList col z) := Int.mul_nonneg hdk hsq
          have htail := ih cols hlen (fun c hc => hcols c (by simp [hc])) (fun x hx => hd x (by simp [hx]))
          omega

/-- Weighted sum of constraint Gram matrices `∑_r mult_r · G_r` in dimension `dim`. -/
def weightedMatSum (dim : Nat) : List Int → List (List (List Int)) → List (List Int)
  | [], _ => List.replicate dim (List.replicate dim 0)
  | _, [] => List.replicate dim (List.replicate dim 0)
  | c :: cs, G :: Gs => matAdd (matScale c G) (weightedMatSum dim cs Gs)

private theorem weightedMatSum_shape (dim : Nat) (cs : List Int) (Gs : List (List (List Int)))
    (hlen : cs.length = Gs.length)
    (hG : ∀ G ∈ Gs, G.length = dim ∧ ∀ r ∈ G, r.length = dim) :
    (weightedMatSum dim cs Gs).length = dim ∧
    ∀ r ∈ weightedMatSum dim cs Gs, r.length = dim := by
  induction cs generalizing Gs with
  | nil =>
      simp only [weightedMatSum, List.length_replicate, true_and]
      intro r hr; rw [List.mem_replicate] at hr; rw [hr.2, List.length_replicate]
  | cons c cs ih =>
      cases Gs with
      | nil => simp at hlen
      | cons G Gs =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
          have hG0 := hG G (by simp)
          have hrest := ih Gs hlen (fun G' hm => hG G' (by simp [hm]))
          have hsc_len : (matScale c G).length = dim := by simp [matScale, hG0.1]
          have hsc_rows : ∀ r ∈ matScale c G, r.length = dim := by
            intro r hr; simp only [matScale, List.mem_map] at hr
            obtain ⟨row, hrow, rfl⟩ := hr; simp [scaleVecInt, hG0.2 row hrow]
          simp only [weightedMatSum]
          refine ⟨?_, matAdd_row_length _ _ dim hsc_len hrest.1 hsc_rows hrest.2⟩
          rw [matAdd_length _ _ (by omega), hsc_len]

private theorem weightedMatSum_nonneg (dim : Nat) (cs : List Int) (Gs : List (List (List Int))) (z : List Int)
    (hlen : cs.length = Gs.length) (hz : z.length = dim)
    (hcs : ∀ c ∈ cs, 0 ≤ c)
    (hG : ∀ G ∈ Gs, G.length = dim ∧ ∀ r ∈ G, r.length = dim)
    (hcell : ∀ G ∈ Gs, 0 ≤ quadForm G z) :
    0 ≤ quadForm (weightedMatSum dim cs Gs) z := by
  induction cs generalizing Gs with
  | nil => simp [weightedMatSum, quadForm_zero]
  | cons c cs ih =>
      cases Gs with
      | nil => simp at hlen
      | cons G Gs =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
          have hc0 : 0 ≤ c := hcs c (by simp)
          have hG0 := hG G (by simp)
          have hrest_shape := weightedMatSum_shape dim cs Gs hlen (fun G' hm => hG G' (by simp [hm]))
          have hsc_len : (matScale c G).length = z.length := by simp [matScale, hG0.1, hz]
          have hsc_rows : ∀ r ∈ matScale c G, r.length = z.length := by
            intro r hr; simp only [matScale, List.mem_map] at hr
            obtain ⟨row, hrow, rfl⟩ := hr; simp [scaleVecInt, hG0.2 row hrow, hz]
          have hrest_len : (weightedMatSum dim cs Gs).length = z.length := by rw [hrest_shape.1, hz]
          have hrest_rows : ∀ r ∈ weightedMatSum dim cs Gs, r.length = z.length := by
            intro r hr; rw [hrest_shape.2 r hr, hz]
          simp only [weightedMatSum]
          rw [quadForm_matAdd _ _ z hsc_len hrest_len hsc_rows hrest_rows]
          rw [quadForm_matScale]
          have hhead : 0 ≤ c * quadForm G z := Int.mul_nonneg hc0 (hcell G (by simp))
          have htail := ih Gs hlen (fun c' hm => hcs c' (by simp [hm]))
            (fun G' hm => hG G' (by simp [hm])) (fun G' hm => hcell G' (by simp [hm]))
          omega

private theorem quadForm_constQuadMat (c : Int) (dim : Nat) (z : List Int)
    (hz : z.length = dim) (hhead : z.head? = some 1) :
    quadForm (constQuadMat c dim) z = c := by
  cases z with
  | nil => simp at hhead
  | cons z0 zs =>
      simp only [List.head?_cons, Option.some.injEq] at hhead
      subst hhead
      cases dim with
      | zero => simp at hz
      | succ d' =>
          simp only [List.length_cons, Nat.add_right_cancel_iff] at hz
          unfold quadForm matVecMul constQuadMat
          have hzero_dot : dotIntList (List.replicate (d' + 1) 0) (1 :: zs) = 0 :=
            dotIntList_zero_left (d' + 1) (1 :: zs)
          simp only [List.map_cons, List.map_replicate, hzero_dot, dotIntList]
          rw [dotIntList_zero_left d' zs, Int.mul_one, Int.add_zero, Int.one_mul]
          have hrest : dotIntList zs (List.replicate d' 0) = 0 := by
            clear hzero_dot hz
            induction zs generalizing d' with
            | nil => simp [dotIntList]
            | cons a as ih =>
                cases d' with
                | zero => simp [List.replicate, dotIntList]
                | succ k => simp [List.replicate, dotIntList, ih k]
          rw [hrest, Int.add_zero]

/-- **Positivstellensatz Curved-SDF Lower-Bound Certificate (`SosCellCert`)**:
    Certifies `scale · z^T Q_sdf z ≥ lowerBound` for every homogenized point
    `z = [1, x, y, ...]` satisfying the quadratic/affine cell constraints `z^T G_r z ≥ 0`,
    via the exact algebraic Positivstellensatz identity:
    `scale · Q_sdf = lowerBound · e_0 e_0^T + L D L^T + ∑_r mult_r · G_r` (`D ≥ 0, mult_r ≥ 0`). -/
structure SosCellCert where
  dim        : Nat
  scale      : Int
  lowerBound : Int
  sdfQ       : List (List Int)
  sosDiag    : List Int
  sosCols    : List (List Int)
  cellMults  : List Int
  cellGs     : List (List (List Int))
  deriving Repr, DecidableEq

/-- Exact `O(dim^2 · (k + m))` kernel-decidable Positivstellensatz SOS certificate checker. -/
def checkSosCellCert (cert : SosCellCert) : Bool :=
  let dim := cert.dim
  decide (1 ≤ dim) &&
  decide (0 < cert.scale) &&
  (cert.sdfQ.length == dim) &&
  cert.sdfQ.all (fun r => r.length == dim) &&
  (cert.sosDiag.length == cert.sosCols.length) &&
  cert.sosDiag.all (fun d => decide (0 ≤ d)) &&
  cert.sosCols.all (fun c => c.length == dim) &&
  (cert.cellMults.length == cert.cellGs.length) &&
  cert.cellMults.all (fun m => decide (0 ≤ m)) &&
  cert.cellGs.all (fun G => (G.length == dim) && G.all (fun r => r.length == dim)) &&
  (matScale cert.scale cert.sdfQ ==
    matAdd (constQuadMat cert.lowerBound dim)
      (matAdd (ldltGramCols dim cert.sosDiag cert.sosCols)
        (weightedMatSum dim cert.cellMults cert.cellGs)))

/-- **Positivstellensatz Curved SDF Empty-Space Lower-Bound Soundness Theorem**:
    Whenever `checkSosCellCert cert = true`, for EVERY homogenized point `z = [1, x, y, ...]`
    inside the semialgebraic cell (`∀ G ∈ cert.cellGs, 0 ≤ quadForm G z`),
    the curved SDF satisfies `cert.lowerBound ≤ cert.scale * quadForm cert.sdfQ z`! -/
theorem positivstellensatz_sdf_lower_bound_sound (cert : SosCellCert) (z : List Int)
    (hchk : checkSosCellCert cert = true)
    (hz : z.length = cert.dim) (hhead : z.head? = some 1)
    (hcell : ∀ G ∈ cert.cellGs, 0 ≤ quadForm G z) :
    cert.lowerBound ≤ cert.scale * quadForm cert.sdfQ z := by
  unfold checkSosCellCert at hchk
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hchk
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hdim1, hsc⟩, hQlen⟩, hQrows⟩, hDlen⟩, hDnnB⟩, hColsB⟩, hMlen⟩, hMnnB⟩, hGsB⟩, heq⟩ := hchk
  have hDnn : ∀ d ∈ cert.sosDiag, 0 ≤ d := fun d hd => by
    have := List.all_eq_true.mp hDnnB d hd; simp at this; exact this
  have hCols : ∀ c ∈ cert.sosCols, c.length = cert.dim := fun c hc => by
    have := List.all_eq_true.mp hColsB c hc; simp at this; exact this
  have hMnn : ∀ m ∈ cert.cellMults, 0 ≤ m := fun m hm => by
    have := List.all_eq_true.mp hMnnB m hm; simp at this; exact this
  have hGs : ∀ G ∈ cert.cellGs, G.length = cert.dim ∧ ∀ r ∈ G, r.length = cert.dim := by
    intro G hG
    have h1 := List.all_eq_true.mp hGsB G hG
    simp only [Bool.and_eq_true, beq_iff_eq] at h1
    exact ⟨h1.1, fun r hr => by have := List.all_eq_true.mp h1.2 r hr; simp at this; exact this⟩
  have hconst_shape : (constQuadMat cert.lowerBound cert.dim).length = cert.dim ∧
      ∀ r ∈ constQuadMat cert.lowerBound cert.dim, r.length = cert.dim := by
    cases hd : cert.dim with
    | zero => omega
    | succ d' =>
        simp only [constQuadMat, List.length_cons, List.length_replicate, true_and]
        intro r hr
        rcases List.mem_cons.mp hr with rfl | htl
        · simp
        · rw [List.mem_replicate] at htl; rw [htl.2, List.length_replicate]
  have hldlt_shape := ldltGramCols_shape cert.dim cert.sosDiag cert.sosCols hDlen hCols
  have hwms_shape := weightedMatSum_shape cert.dim cert.cellMults cert.cellGs hMlen hGs
  have hinner_len : (matAdd (ldltGramCols cert.dim cert.sosDiag cert.sosCols)
      (weightedMatSum cert.dim cert.cellMults cert.cellGs)).length = z.length := by
    rw [matAdd_length _ _ (by omega), hldlt_shape.1, hz]
  have hinner_rows : ∀ r ∈ matAdd (ldltGramCols cert.dim cert.sosDiag cert.sosCols)
      (weightedMatSum cert.dim cert.cellMults cert.cellGs), r.length = z.length := by
    intro r hr
    rw [matAdd_row_length _ _ cert.dim hldlt_shape.1 hwms_shape.1 hldlt_shape.2 hwms_shape.2 r hr, hz]
  have hlhs : cert.scale * quadForm cert.sdfQ z = quadForm (matScale cert.scale cert.sdfQ) z :=
    (quadForm_matScale cert.scale cert.sdfQ z).symm
  rw [hlhs, heq]
  rw [quadForm_matAdd _ _ z (by rw [hconst_shape.1, hz]) hinner_len
    (fun r hr => by rw [hconst_shape.2 r hr, hz]) hinner_rows]
  rw [quadForm_constQuadMat cert.lowerBound cert.dim z hz hhead]
  rw [quadForm_matAdd _ _ z (by rw [hldlt_shape.1, hz]) (by rw [hwms_shape.1, hz])
    (fun r hr => by rw [hldlt_shape.2 r hr, hz]) (fun r hr => by rw [hwms_shape.2 r hr, hz])]
  have hsos := sos_ldlt_nonneg cert.dim cert.sosDiag cert.sosCols z hDlen hz hCols hDnn
  have hcell_nn := weightedMatSum_nonneg cert.dim cert.cellMults cert.cellGs z hMlen hz hMnn hGs hcell
  omega

/-! ## 4. Ultrametric 3D Morton Code (`clz(m1 ^ m2)`) Exact Octree LCA Isometry -/

/-- Exact 3D Morton (Z-order) bit-interleaving of the low `bits` bits of `(x, y, z)`:
    bit `3k + 0 = x_k`, bit `3k + 1 = y_k`, bit `3k + 2 = z_k`. -/
def morton3D (x y z : Nat) : Nat → Nat
  | 0 => 0
  | b + 1 => (x % 2) + 2 * (y % 2) + 4 * (z % 2) + 8 * morton3D (x / 2) (y / 2) (z / 2) b

/-- Structurally recursive bit-length helper so `msbPos` reduces directly in kernel `decide`. -/
def msbPosAux : Nat → Nat → Nat
  | 0, _ => 0
  | fuel + 1, n => if n = 0 then 0 else 1 + msbPosAux fuel (n / 2)

/-- Bit-length `msbPos n` (= smallest `k` with `n < 2^k`, i.e., `W - clz_W(n)` for `n < 2^W`). -/
def msbPos (n : Nat) : Nat := msbPosAux n n

/-- Non-Archimedean ultrametric distance `d(m1, m2) = msbPos(m1 ^^^ m2) = W - clz_W(m1 ^^^ m2)`. -/
def mortonDist (m1 m2 : Nat) : Nat := msbPos (m1 ^^^ m2)

private theorem msbPosAux_le_iff_lt_pow (fuel n k : Nat) (hfuel : n ≤ fuel) :
    msbPosAux fuel n ≤ k ↔ n < 2 ^ k := by
  induction k generalizing fuel n with
  | zero =>
      simp only [Nat.pow_zero]
      cases fuel with
      | zero =>
          have h0 : n = 0 := by omega
          subst h0; simp [msbPosAux]
      | succ f =>
          simp only [msbPosAux]
          split
          · rename_i h0; subst h0; omega
          · rename_i hne; omega
  | succ k ih =>
      cases fuel with
      | zero =>
          have h0 : n = 0 := by omega
          subst h0
          have hp : 0 < 2 ^ (k + 1) := Nat.two_pow_pos (k + 1)
          simp [msbPosAux]; omega
      | succ f =>
          simp only [msbPosAux]
          split
          · rename_i h0
            subst h0
            have hp : 0 < 2 ^ (k + 1) := Nat.two_pow_pos (k + 1)
            omega
          · rename_i hne
            have hstep : 1 + msbPosAux f (n / 2) ≤ k + 1 ↔ msbPosAux f (n / 2) ≤ k := by omega
            rw [hstep, ih f (n / 2) (by omega), Nat.pow_succ]
            omega

theorem msbPos_le_iff_lt_pow (n k : Nat) : msbPos n ≤ k ↔ n < 2 ^ k :=
  msbPosAux_le_iff_lt_pow n n k (Nat.le_refl n)

/-- **Ultrametric Strong Triangle Inequality for Morton Codes**:
    `mortonDist a c ≤ max (mortonDist a b) (mortonDist b c)` (exact non-Archimedean isometry!). -/
theorem morton_ultrametric_triangle (a b c : Nat) :
    mortonDist a c ≤ max (mortonDist a b) (mortonDist b c) := by
  unfold mortonDist
  let k := max (msbPos (a ^^^ b)) (msbPos (b ^^^ c))
  rw [msbPos_le_iff_lt_pow]
  have hab : a ^^^ b < 2 ^ k := (msbPos_le_iff_lt_pow (a ^^^ b) k).mp (Nat.le_max_left _ _)
  have hbc : b ^^^ c < 2 ^ k := (msbPos_le_iff_lt_pow (b ^^^ c) k).mp (Nat.le_max_right _ _)
  have hxor : a ^^^ c = (a ^^^ b) ^^^ (b ^^^ c) := by
    rw [Nat.xor_assoc, ← Nat.xor_assoc b b c, Nat.xor_self, Nat.zero_xor]
  rw [hxor]
  exact Nat.xor_lt_two_pow hab hbc

private theorem morton3D_lt (x y z b : Nat) : morton3D x y z b < 8 ^ b := by
  induction b generalizing x y z with
  | zero => simp [morton3D]
  | succ b ih =>
      simp only [morton3D, Nat.pow_succ]
      have hrec := ih (x / 2) (y / 2) (z / 2)
      omega

private theorem morton3D_div_8 (x y z b : Nat) :
    morton3D x y z (b + 1) / 8 = morton3D (x / 2) (y / 2) (z / 2) b := by
  simp only [morton3D]
  have hrem : x % 2 + 2 * (y % 2) + 4 * (z % 2) < 8 := by omega
  rw [Nat.add_mul_div_left _ _ (by decide : 0 < 8), Nat.div_eq_of_lt hrem, Nat.zero_add]

private theorem morton3D_div_8_pow (x y z B s : Nat) (hs : s ≤ B) :
    morton3D x y z B / 8 ^ s = morton3D (x / 2 ^ s) (y / 2 ^ s) (z / 2 ^ s) (B - s) := by
  induction s generalizing x y z B with
  | zero => simp
  | succ s ih =>
      cases B with
      | zero => omega
      | succ B' =>
          have hs' : s ≤ B' := by omega
          have h8 : 8 ^ (s + 1) = 8 * 8 ^ s := by rw [Nat.pow_succ, Nat.mul_comm]
          rw [h8, ← Nat.div_div_eq_div_mul, morton3D_div_8]
          rw [ih (x / 2) (y / 2) (z / 2) B' hs']
          have h2 : 2 ^ (s + 1) = 2 * 2 ^ s := by rw [Nat.pow_succ, Nat.mul_comm]
          rw [h2, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul]
          rw [Nat.succ_sub_succ]

private theorem morton3D_injective_mod (x1 y1 z1 x2 y2 z2 b : Nat)
    (hx1 : x1 < 2 ^ b) (hy1 : y1 < 2 ^ b) (hz1 : z1 < 2 ^ b)
    (hx2 : x2 < 2 ^ b) (hy2 : y2 < 2 ^ b) (hz2 : z2 < 2 ^ b) :
    morton3D x1 y1 z1 b = morton3D x2 y2 z2 b ↔ x1 = x2 ∧ y1 = y2 ∧ z1 = z2 := by
  induction b generalizing x1 y1 z1 x2 y2 z2 with
  | zero =>
      simp only [Nat.pow_zero] at hx1 hy1 hz1 hx2 hy2 hz2
      simp only [morton3D]
      constructor
      · intro _; omega
      · intro _; trivial
  | succ b ih =>
      constructor
      · intro heq
        have hdiv : morton3D x1 y1 z1 (b + 1) / 8 = morton3D x2 y2 z2 (b + 1) / 8 :=
          congrArg (· / 8) heq
        rw [morton3D_div_8, morton3D_div_8] at hdiv
        rw [Nat.pow_succ] at hx1 hy1 hz1 hx2 hy2 hz2
        have hih := (ih (x1 / 2) (y1 / 2) (z1 / 2) (x2 / 2) (y2 / 2) (z2 / 2)
          (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)).mp hdiv
        simp only [morton3D] at heq
        have h1 : x1 % 2 + 2 * (y1 % 2) + 4 * (z1 % 2) = x2 % 2 + 2 * (y2 % 2) + 4 * (z2 % 2) := by
          rw [hih.1, hih.2.1, hih.2.2] at heq; omega
        omega
      · rintro ⟨rfl, rfl, rfl⟩; rfl

private theorem xor_lt_two_pow_iff_div_eq (a b k : Nat) :
    a ^^^ b < 2 ^ k ↔ a / 2 ^ k = b / 2 ^ k := by
  constructor
  · intro hlt
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_div_two_pow, Nat.testBit_div_two_pow]
    have hbit : (a ^^^ b).testBit (i + k) = false := by
      apply Nat.testBit_lt_two_pow
      exact Nat.lt_of_lt_of_le hlt (Nat.pow_le_pow_right (by decide) (by omega))
    rw [Nat.testBit_xor] at hbit
    cases ha : a.testBit (i + k) <;> cases hb : b.testBit (i + k) <;> simp_all
  · intro hdiv
    have hzero : (a ^^^ b) / 2 ^ k = 0 := by
      apply Nat.eq_of_testBit_eq
      intro i
      rw [Nat.testBit_div_two_pow, Nat.testBit_xor, Nat.zero_testBit]
      have h1 := congrArg (fun n => n.testBit i) hdiv
      rw [Nat.testBit_div_two_pow, Nat.testBit_div_two_pow] at h1
      rw [h1, Bool.xor_self]
    have hp : 0 < 2 ^ k := Nat.two_pow_pos k
    have hdm := Nat.div_add_mod (a ^^^ b) (2 ^ k)
    rw [hzero, Nat.mul_zero, Nat.zero_add] at hdm
    have hmod := Nat.mod_lt (a ^^^ b) hp
    omega

/-- **Ultrametric 3D Morton XOR-LCA Octree Isometry Theorem**:
    For any 3D grid coordinates `(x1,y1,z1)` and `(x2,y2,z2)` in `[0, 2^B)^3` and any octree
    level `s ≤ B`, the two points share the exact same octree ancestor cell at level `s`
    (`x1 / 2^s = x2 / 2^s ∧ y1 / 2^s = y2 / 2^s ∧ z1 / 2^s = z2 / 2^s`) **if and only if**
    `mortonDist (morton3D x1 y1 z1 B) (morton3D x2 y2 z2 B) ≤ 3 * s` (i.e., `clz` of
    `m1 ^ m2` gives the exact octree Lowest Common Ancestor level in `O(1)` without pointers!). -/
theorem morton_xor_lca_depth_sound (B s x1 y1 z1 x2 y2 z2 : Nat) (hs : s ≤ B)
    (hx1 : x1 < 2 ^ B) (hy1 : y1 < 2 ^ B) (hz1 : z1 < 2 ^ B)
    (hx2 : x2 < 2 ^ B) (hy2 : y2 < 2 ^ B) (hz2 : z2 < 2 ^ B) :
    mortonDist (morton3D x1 y1 z1 B) (morton3D x2 y2 z2 B) ≤ 3 * s ↔
      x1 / 2 ^ s = x2 / 2 ^ s ∧ y1 / 2 ^ s = y2 / 2 ^ s ∧ z1 / 2 ^ s = z2 / 2 ^ s := by
  unfold mortonDist
  rw [msbPos_le_iff_lt_pow, xor_lt_two_pow_iff_div_eq]
  have h8eq : 2 ^ (3 * s) = 8 ^ s := by
    rw [Nat.pow_mul]
  rw [h8eq, morton3D_div_8_pow x1 y1 z1 B s hs, morton3D_div_8_pow x2 y2 z2 B s hs]
  have hdiv_lt : ∀ v : Nat, v < 2 ^ B → v / 2 ^ s < 2 ^ (B - s) := by
    intro v hv
    rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos s)]
    have hpow : 2 ^ (B - s) * 2 ^ s = 2 ^ B := by
      rw [← Nat.pow_add, Nat.sub_add_cancel hs]
    rw [hpow]; exact hv
  exact morton3D_injective_mod (x1 / 2 ^ s) (y1 / 2 ^ s) (z1 / 2 ^ s)
    (x2 / 2 ^ s) (y2 / 2 ^ s) (z2 / 2 ^ s) (B - s)
    (hdiv_lt x1 hx1) (hdiv_lt y1 hy1) (hdiv_lt z1 hz1)
    (hdiv_lt x2 hx2) (hdiv_lt y2 hy2) (hdiv_lt z2 hz2)

/-! ## 5. Concrete Phase 10 Certificates & Anti-Vacuity Positive + Negative Witnesses -/

/-- Valid Farkas `min`-plus cert: `([1, 1], 4)` is dominated by `(1/2)·([2, 0], 2) + (1/2)·([0, 2], 4)`
    since `∑ λ_i a_i = [2, 2] = 2·[1, 1]` and `∑ λ_i c_i = 6 ≤ 2·4 = 8`. -/
def goodFarkasMinCert : FarkasCert :=
  { weights := [1, 1]
    denom := 2
    kept := [([2, 0], 2), ([0, 2], 4)]
    pruned := ([1, 1], 4) }

/-- Valid Farkas `max`-plus cert: `([1, 1], 2)` is dominated from above by `(1/2)·([2, 0], 2) + (1/2)·([0, 2], 4)`
    since `∑ λ_i c_i = 6 ≥ 2·2 = 4`. -/
def goodFarkasMaxCert : FarkasCert :=
  { weights := [1, 1]
    denom := 2
    kept := [([2, 0], 2), ([0, 2], 4)]
    pruned := ([1, 1], 2) }

/-- Mutated Farkas cert with negative weight `λ_0 = -1`: MUST be rejected! -/
def badFarkasNegWeight : FarkasCert :=
  { weights := [-1, 3]
    denom := 2
    kept := [([2, 0], 2), ([0, 2], 4)]
    pruned := ([-1, 3], 5) }

/-- Mutated Farkas cert with violated bias (`∑ λ_i c_i = 6 > 2·2 = 4` for min): MUST be rejected! -/
def badFarkasBias : FarkasCert :=
  { goodFarkasMinCert with pruned := ([1, 1], 2) }

/-- Valid Positivstellensatz curved-sphere SOS certificate on 2D cell `x ∈ [5, 7]` (`g_0(x) = (x-5)(7-x) = -35 + 12x - x^2 ≥ 0`)
    and `y ∈ [-1, 1]` (`g_1(y) = 1 - y^2 ≥ 0`), certifying curved SDF `f(x,y) = x^2 + y^2 - 16 ≥ 9`!
    Exact algebraic identity over monomials `z = [1, x, y]`:
    `(x^2 + y^2 - 16) = 9 + (x - 5)^2 + 1·y^2 + 0`? Even tighter:
    `x^2 + y^2 - 16 - 9 = x^2 + y^2 - 25 = 2·(x - 5)^2 + 0·y^2 + 1·g_0(x) + 0·g_1(y)`:
    Check: `2(x^2 - 10x + 25) + (-35 + 12x - x^2) = x^2 - 8x + 15` — wait, let's check exact identity:
    `x^2 + y^2 - 25 = (x - 6)^2 + y^2 + (x - 5)(7 - x) - 1`? No! Look:
    `x^2 + y^2 - 25 = 2*(x - 5)^2 - 10*(x - 5) ...` -> EVEN CLEANER:
    `g_0(x) = (x - 5)(7 - x) = -35 + 12x - x^2 ≥ 0`, so `2*(x - 6)^2 + 2*g_0(x)` = `2(x^2 - 12x + 36) + 2(-35 + 12x - x^2) = 2`!
    And `x^2 + y^2 - 25 = (x - 5)^2 + y^2 + 10*(x - 5) ≥ 0` on `x ≥ 5`!
    With linear cell constraint `g_lin(x) = x - 5 = [-5, 1, 0]` represented via symmetric Gram
    `G_lin = [[-10, 1, 0], [1, 0, 0], [0, 0, 0]]` (`z^T G_lin z = 2x - 10 = 2(x - 5) ≥ 0`):
    `1 · (x^2 + y^2 - 16) = 9 + 1·(x - 5)^2 + 1·y^2 + 5 · (2x - 10)`!
    Check: `9 + (x^2 - 10x + 25) + y^2 + (10x - 50) = x^2 + y^2 - 16` EXACTLY!! -/
def goodSosSphereCert : SosCellCert :=
  { dim := 3
    scale := 1
    lowerBound := 9
    sdfQ := [[-16, 0, 0], [0, 1, 0], [0, 0, 1]]
    sosDiag := [1, 1]
    sosCols := [[-5, 1, 0], [0, 0, 1]]
    cellMults := [5]
    cellGs := [[[-10, 1, 0], [1, 0, 0], [0, 0, 0]]] }

/-- Mutated SOS cert with negative diagonal entry `d_0 = -1`: MUST be rejected! -/
def badSosNegDiag : SosCellCert :=
  { goodSosSphereCert with sosDiag := [-1, 1] }

/-- Mutated SOS cert claiming an invalid higher lower bound (`lowerBound := 10` instead of `9`): MUST be rejected! -/
def badSosOverclaim : SosCellCert :=
  { goodSosSphereCert with lowerBound := 10 }

/-- Exact 3D Farkas `max`-plus pruning certificates for the 9-plane → 6-plane CSG polyhedron
    deployed in `cartridges/bench/phase10_geometry_bench.Wrela`:
    kept planes: `±2x - 16`, `±2y - 16`, `±2z - 16`;
    pruned redundant chamfer planes: `x + y - 18`, `-y + z - 20`, `-x - z - 17`. -/
def benchKeptCsgPlanes : List AffTerm :=
  [ ([2, 0, 0], -16), ([-2, 0, 0], -16),
    ([0, 2, 0], -16), ([0, -2, 0], -16),
    ([0, 0, 2], -16), ([0, 0, -2], -16) ]

def benchFarkasMaxCert1 : FarkasCert :=
  { weights := [1, 0, 1, 0, 0, 0], denom := 2, kept := benchKeptCsgPlanes, pruned := ([1, 1, 0], -18) }

def benchFarkasMaxCert2 : FarkasCert :=
  { weights := [0, 0, 0, 1, 1, 0], denom := 2, kept := benchKeptCsgPlanes, pruned := ([0, -1, 1], -20) }

def benchFarkasMaxCert3 : FarkasCert :=
  { weights := [0, 1, 0, 0, 0, 1], denom := 2, kept := benchKeptCsgPlanes, pruned := ([-1, 0, -1], -17) }

/-- Exact 3D Positivstellensatz SOS certificate for the curved sphere SDF `x^2 + y^2 + z^2 - 16 ≥ 9`
    on the outer cell `x ≥ 5` (`2x - 10 ≥ 0`), deployed in `phase10_geometry_bench.Wrela`:
    `1 · (x^2 + y^2 + z^2 - 16) = 9 + (x - 5)^2 + y^2 + z^2 + 5 · (2x - 10)`. -/
def benchSos3DSphereCert : SosCellCert :=
  { dim := 4
    scale := 1
    lowerBound := 9
    sdfQ := [[-16, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    sosDiag := [1, 1, 1]
    sosCols := [[-5, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    cellMults := [5]
    cellGs := [[[-10, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]] }

/-- **Phase 10 Anti-Vacuity Positive + Negative Witnesses** (proved by kernel reduction):
    Accepts valid Farkas min/max pruning certs (including all 3 benchmark 3D CSG certs),
    valid Positivstellensatz curved-SDF `L D L^T` certs (2D + 3D benchmark sphere), and
    valid 3D Morton ultrametric LCA relations; strictly rejects corrupted weights,
    violated bounds, negative SOS diagonals, and overclaimed bounds. -/
theorem phase10_anti_vacuity_witnesses :
    checkFarkasMinCert goodFarkasMinCert 2 = true ∧
    checkFarkasMaxCert goodFarkasMaxCert 2 = true ∧
    checkFarkasMaxCert benchFarkasMaxCert1 3 = true ∧
    checkFarkasMaxCert benchFarkasMaxCert2 3 = true ∧
    checkFarkasMaxCert benchFarkasMaxCert3 3 = true ∧
    checkFarkasMinCert badFarkasNegWeight 2 = false ∧
    checkFarkasMinCert badFarkasBias 2 = false ∧
    checkSosCellCert goodSosSphereCert = true ∧
    checkSosCellCert benchSos3DSphereCert = true ∧
    checkSosCellCert badSosNegDiag = false ∧
    checkSosCellCert badSosOverclaim = false ∧
    (morton3D 5 3 2 4 == 0b000001110011) = true ∧
    (mortonDist (morton3D 4 5 6 4) (morton3D 5 4 7 4) == 3) = true ∧
    (mortonDist (morton3D 4 5 6 4) (morton3D 6 5 6 4) == 4) = true := by
  decide

end WrelaSpec
