/-
  WrelaSpec.ExactDistill — Phase 15 Part B: Exact Zero-Loss Distillation Pipeline.

  Proves end-to-end bit-exact equivalence (`verifyDistillCert_sound`) between an
  uncompressed layered integer `TropicalNet` (3D CSG SDF trees + multi-layer
  piecewise-linear ReLU graphs) and a compressed `CompressedKernel`, chaining
  four verified sub-certificates:
  1. Phase 8 interval polytope domain bounds (`DomainBox`, `evalAffBox_sound`),
  2. Phase 10 exact integer Farkas Lemma dual weights (`FarkasCert`,
     `checkFarkasMinCert`/`checkFarkasMaxCert`, `farkas_tropical_min_prune_sound`,
     `farkas_tropical_max_prune_sound`) + polytope interval dominance pruning,
  3. Phase 9 Weyl `W(E8)` quotient unfolding (`weylUnfold`) + sequential tANS
     stream bijection (`tansDecodeStream`, `tans_stream_roundtrip`),
  4. Phase 11 Re-Pair DAG monoid homomorphism (`evalDagMonoid`,
     `dag_monoid_homomorphism_sound`) evaluating compressed tropical leaves
     without grammar expansion.

  TCB hygiene: 100% pure total Lean 4; zero `sorry`, `admit`, `axiom`,
  `native_decide`, `Float`, `partial`, `unsafe`, `opaque`, `extern`.
-/
import WrelaSpec.FrontierGeometry
import WrelaSpec.FrontierOctonionTans
import WrelaSpec.FrontierSynth

namespace WrelaSpec

/-! ## 1. Stage 1 (Phase 8): Interval Polytope Domain Bounds (`DomainBox`) -/

/-- Axis-aligned integer polytope box `[lo_i, hi_i]` per coordinate (from Phase 8
    demanded-bits / interval narrowing). -/
abbrev DomainBox := List (Int × Int)

/-- Membership of an integer input vector `x` inside `DomainBox`. -/
def inDomainBox (x : List Int) (box : DomainBox) : Prop :=
  x.length = box.length ∧
  ∀ (i : Nat) (hx : i < x.length) (hb : i < box.length),
    box[i].1 ≤ x[i] ∧ x[i] ≤ box[i].2

/-- Conservative exact interval evaluation of `dotIntList a x` over `box`. -/
def dotIntBox : List Int → DomainBox → Int × Int
  | [], _ => (0, 0)
  | _, [] => (0, 0)
  | a :: as, (lo, hi) :: bs =>
      let (rlo, rhi) := dotIntBox as bs
      let p1 := a * lo
      let p2 := a * hi
      (min p1 p2 + rlo, max p1 p2 + rhi)

/-- Conservative exact interval `[lo, hi]` for `evalAff t x` over `box`. -/
def evalAffBox (t : AffTerm) (box : DomainBox) : Int × Int :=
  let (dlo, dhi) := dotIntBox t.1 box
  (dlo + t.2, dhi + t.2)

private theorem int_mul_interval (a x lo hi : Int) (h1 : lo ≤ x) (h2 : x ≤ hi) :
    min (a * lo) (a * hi) ≤ a * x ∧ a * x ≤ max (a * lo) (a * hi) := by
  by_cases ha : 0 ≤ a
  · have hle1 : a * lo ≤ a * x := Int.mul_le_mul_of_nonneg_left h1 ha
    have hle2 : a * x ≤ a * hi := Int.mul_le_mul_of_nonneg_left h2 ha
    omega
  · have hna : 0 ≤ -a := by omega
    have h1' : (-a) * lo ≤ (-a) * x := Int.mul_le_mul_of_nonneg_left h1 hna
    have h2' : (-a) * x ≤ (-a) * hi := Int.mul_le_mul_of_nonneg_left h2 hna
    rw [Int.neg_mul, Int.neg_mul] at h1' h2'
    omega

theorem dotIntBox_sound : ∀ (as : List Int) (x : List Int) (box : DomainBox),
    inDomainBox x box →
    (dotIntBox as box).1 ≤ dotIntList as x ∧ dotIntList as x ≤ (dotIntBox as box).2
  | [], x, box, _ => by cases box <;> simp [dotIntBox, dotIntList]
  | a :: as, [], [], _ => by simp [dotIntBox, dotIntList]
  | a :: as, [], _ :: _, h => by simp [inDomainBox] at h
  | a :: as, _ :: _, [], h => by simp [inDomainBox] at h
  | a :: as, x0 :: xs, (lo, hi) :: bs, h => by
      obtain ⟨hlen, hmem⟩ := h
      have h0 := hmem 0 (by simp) (by simp)
      simp only [List.getElem_cons_zero] at h0
      have hsub : inDomainBox xs bs := by
        refine ⟨by simpa using hlen, fun i hx hb => ?_⟩
        have hi' := hmem (i + 1) (by simpa using hx) (by simpa using hb)
        simpa using hi'
      have htail := dotIntBox_sound as xs bs hsub
      have hhd := int_mul_interval a x0 lo hi h0.1 h0.2
      simp only [dotIntBox, dotIntList]
      omega

theorem evalAffBox_sound (t : AffTerm) (x : List Int) (box : DomainBox)
    (h : inDomainBox x box) :
    (evalAffBox t box).1 ≤ evalAff t x ∧ evalAff t x ≤ (evalAffBox t box).2 := by
  have hd := dotIntBox_sound t.1 x box h
  unfold evalAffBox evalAff
  cases hbox : dotIntBox t.1 box with
  | mk dlo dhi =>
      rw [hbox] at hd
      simp only [] at hd ⊢
      omega

/-! ## 2. Layered Integer `TropicalNet` (3D CSG SDF Trees & Multi-Layer ReLU Graphs) -/

/-- Layered integer piecewise-linear tropical network & 3D CSG SDF tree. -/
inductive TropicalNet where
  | const (c : Int)
  | leafMin (terms : List AffTerm)
  | leafMax (terms : List AffTerm)
  | add (lhs rhs : TropicalNet)
  | minNode (lhs rhs : TropicalNet)
  | maxNode (lhs rhs : TropicalNet)
  deriving Repr, DecidableEq

/-- Exact integer semantics of a `TropicalNet` on input vector `x : List Int`. -/
def evalTropicalNet (x : List Int) : TropicalNet → Int
  | .const c => c
  | .leafMin terms => (tropicalMin terms x).getD 0
  | .leafMax terms => (tropicalMax terms x).getD 0
  | .add l r => evalTropicalNet x l + evalTropicalNet x r
  | .minNode l r => min (evalTropicalNet x l) (evalTropicalNet x r)
  | .maxNode l r => max (evalTropicalNet x l) (evalTropicalNet x r)

/-! ## 3. Stage 2 (Phase 10): Certified Farkas + Box-Dominance Pruning -/

private theorem minFold_le_acc (acc : Int) (ts : List AffTerm) (x : List Int) :
    tropicalMinFold acc ts x ≤ acc := by
  induction ts generalizing acc with
  | nil => exact Int.le_refl acc
  | cons t ts ih =>
      simp only [tropicalMinFold]
      exact Int.le_trans (ih (min acc (evalAff t x))) (Int.min_le_left _ _)

private theorem minFold_le_mem (acc : Int) (ts : List AffTerm) (x : List Int)
    (t : AffTerm) (ht : t ∈ ts) :
    tropicalMinFold acc ts x ≤ evalAff t x := by
  induction ts generalizing acc with
  | nil => cases ht
  | cons hd tl ih =>
      simp only [tropicalMinFold]
      rcases List.mem_cons.mp ht with rfl | htl
      · exact Int.le_trans (minFold_le_acc _ tl x) (Int.min_le_right _ _)
      · exact ih (min acc (evalAff hd x)) htl

private theorem minFold_min_left (a b : Int) (ts : List AffTerm) (x : List Int) :
    tropicalMinFold (min a b) ts x = min a (tropicalMinFold b ts x) := by
  induction ts generalizing a b with
  | nil => rfl
  | cons t ts ih =>
      simp only [tropicalMinFold]
      have hassoc : min (min a b) (evalAff t x) = min a (min b (evalAff t x)) := by omega
      rw [hassoc]
      exact ih a (min b (evalAff t x))

private theorem maxFold_ge_acc (acc : Int) (ts : List AffTerm) (x : List Int) :
    acc ≤ tropicalMaxFold acc ts x := by
  induction ts generalizing acc with
  | nil => exact Int.le_refl acc
  | cons t ts ih =>
      simp only [tropicalMaxFold]
      exact Int.le_trans (Int.le_max_left _ _) (ih (max acc (evalAff t x)))

private theorem maxFold_ge_mem (acc : Int) (ts : List AffTerm) (x : List Int)
    (t : AffTerm) (ht : t ∈ ts) :
    evalAff t x ≤ tropicalMaxFold acc ts x := by
  induction ts generalizing acc with
  | nil => cases ht
  | cons hd tl ih =>
      simp only [tropicalMaxFold]
      rcases List.mem_cons.mp ht with rfl | htl
      · exact Int.le_trans (Int.le_max_right _ _) (maxFold_ge_acc _ tl x)
      · exact ih (max acc (evalAff hd x)) htl

private theorem maxFold_max_left (a b : Int) (ts : List AffTerm) (x : List Int) :
    tropicalMaxFold (max a b) ts x = max a (tropicalMaxFold b ts x) := by
  induction ts generalizing a b with
  | nil => rfl
  | cons t ts ih =>
      simp only [tropicalMaxFold]
      have hassoc : max (max a b) (evalAff t x) = max a (max b (evalAff t x)) := by omega
      rw [hassoc]
      exact ih a (max b (evalAff t x))

/-- Proof witness justifying deletion of one redundant affine branch from a leaf. -/
inductive PruneStepCert where
  /-- Exact integer Farkas dual certificate (from Phase 10 `FrontierGeometry`). -/
  | farkas (cert : FarkasCert)
  /-- Interval polytope dominance: kept branch at index `domIdx` dominates `pruned`
      on every point in `DomainBox` (Phase 8 narrowed bounds). -/
  | boxDom (domIdx : Nat)
  deriving Repr, DecidableEq

/-- Check one pruning step removing `pruned` from `pruned :: kept` for `min` (`isMin = true`)
    or `max` (`isMin = false`) over `box` of dimension `dim`. -/
def checkPruneStep (isMin : Bool) (dim : Nat) (box : DomainBox)
    (pruned : AffTerm) (kept : List AffTerm) : PruneStepCert → Bool
  | .farkas cert =>
      (cert.pruned == pruned) && (cert.kept == kept) &&
      (if isMin then checkFarkasMinCert cert dim else checkFarkasMaxCert cert dim)
  | .boxDom domIdx =>
      match kept[domIdx]? with
      | none => false
      | some domTerm =>
          let (dlo, dhi) := evalAffBox domTerm box
          let (plo, phi) := evalAffBox pruned box
          if isMin then decide (dhi ≤ plo) else decide (phi ≤ dlo)

theorem checkPruneStep_sound (isMin : Bool) (dim : Nat) (box : DomainBox)
    (pruned : AffTerm) (kept : List AffTerm) (w : PruneStepCert) (x : List Int)
    (hchk : checkPruneStep isMin dim box pruned kept w = true)
    (hbox : inDomainBox x box) (hdim : box.length = dim) :
    (if isMin then tropicalMin (pruned :: kept) x = tropicalMin kept x
     else tropicalMax (pruned :: kept) x = tropicalMax kept x) := by
  have hxdim : x.length = dim := by rw [hbox.1, hdim]
  cases w with
  | farkas cert =>
      simp only [checkPruneStep, Bool.and_eq_true, beq_iff_eq] at hchk
      obtain ⟨⟨hp, hk⟩, hf⟩ := hchk
      subst hp; subst hk
      cases isMin with
      | true =>
          simp only [↓reduceIte] at hf ⊢
          exact farkas_tropical_min_prune_sound cert dim x hf hxdim
      | false =>
          simp only [Bool.false_eq_true, ↓reduceIte] at hf ⊢
          exact farkas_tropical_max_prune_sound cert dim x hf hxdim
  | boxDom domIdx =>
      simp only [checkPruneStep] at hchk
      cases hget : kept[domIdx]? with
      | none => simp [hget] at hchk
      | some domTerm =>
          simp only [hget] at hchk
          have hmem : domTerm ∈ kept := List.mem_of_getElem? hget
          have hdomB := evalAffBox_sound domTerm x box hbox
          have hprB := evalAffBox_sound pruned x box hbox
          cases hkept : kept with
          | nil => rw [hkept] at hmem; cases hmem
          | cons kh kt =>
              rw [hkept] at hmem
              cases isMin with
              | true =>
                  simp only [↓reduceIte, decide_eq_true_eq] at hchk ⊢
                  have hmin_le : tropicalMinFold (evalAff kh x) kt x ≤ evalAff domTerm x := by
                    rcases List.mem_cons.mp hmem with rfl | htl
                    · exact minFold_le_acc (evalAff domTerm x) kt x
                    · exact minFold_le_mem (evalAff kh x) kt x domTerm htl
                  simp only [tropicalMin, tropicalMinFold, Option.some.injEq]
                  rw [minFold_min_left]
                  omega
              | false =>
                  simp only [Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hchk ⊢
                  have hmax_ge : evalAff domTerm x ≤ tropicalMaxFold (evalAff kh x) kt x := by
                    rcases List.mem_cons.mp hmem with rfl | htl
                    · exact maxFold_ge_acc (evalAff domTerm x) kt x
                    · exact maxFold_ge_mem (evalAff kh x) kt x domTerm htl
                  simp only [tropicalMax, tropicalMaxFold, Option.some.injEq]
                  rw [maxFold_max_left]
                  omega

/-- Check a chain of pruning steps transforming `origTerms` into `keptTerms` by
    repeatedly certifying deletion of the head (or retaining a head term).
    Each step either keeps a term (moving it to `kept`) or drops a term with
    a verified `PruneStepCert` against the remaining terms! -/
def checkPruneSequence (isMin : Bool) (dim : Nat) (box : DomainBox)
    (origTerms keptTerms : List AffTerm) (steps : List (Option PruneStepCert)) : Bool :=
  match origTerms, steps with
  | [], [] => keptTerms.isEmpty
  | t :: rest, none :: srest =>
      match keptTerms with
      | [] => false
      | k :: krest => (t == k) && checkPruneSequence isMin dim box rest krest srest
  | t :: rest, some w :: srest =>
      checkPruneStep isMin dim box t rest w &&
      checkPruneSequence isMin dim box rest keptTerms srest
  | _, _ => false

theorem checkPruneSequence_sound (isMin : Bool) (dim : Nat) (box : DomainBox)
    (x : List Int) (hbox : inDomainBox x box) (hdim : box.length = dim) :
    ∀ (origTerms keptTerms : List AffTerm) (steps : List (Option PruneStepCert)),
      checkPruneSequence isMin dim box origTerms keptTerms steps = true →
      (if isMin then tropicalMin origTerms x = tropicalMin keptTerms x
       else tropicalMax origTerms x = tropicalMax keptTerms x)
  | [], [], [], _ => by cases isMin <;> rfl
  | [], _ :: _, [], h => by simp [checkPruneSequence] at h
  | t :: rest, keptTerms, none :: srest, h => by
      cases keptTerms with
      | nil => simp [checkPruneSequence] at h
      | cons k krest =>
          simp only [checkPruneSequence, Bool.and_eq_true, beq_iff_eq] at h
          obtain ⟨rfl, hrec⟩ := h
          have ih := checkPruneSequence_sound isMin dim box x hbox hdim rest krest srest hrec
          cases isMin with
          | true =>
              simp only [↓reduceIte] at ih ⊢
              cases rest with
              | nil =>
                  cases krest with
                  | nil => rfl
                  | cons _ _ =>
                      cases srest <;> simp [checkPruneSequence] at hrec
              | cons r0 rs =>
                  cases krest with
                  | nil =>
                      simp [tropicalMin] at ih
                  | cons k0 ks =>
                      simp only [tropicalMin, tropicalMinFold, Option.some.injEq] at ih ⊢
                      rw [minFold_min_left, minFold_min_left, ih]
          | false =>
              simp only [Bool.false_eq_true, ↓reduceIte] at ih ⊢
              cases rest with
              | nil =>
                  cases krest with
                  | nil => rfl
                  | cons _ _ =>
                      cases srest <;> simp [checkPruneSequence] at hrec
              | cons r0 rs =>
                  cases krest with
                  | nil =>
                      simp [tropicalMax] at ih
                  | cons k0 ks =>
                      simp only [tropicalMax, tropicalMaxFold, Option.some.injEq] at ih ⊢
                      rw [maxFold_max_left, maxFold_max_left, ih]
  | t :: rest, keptTerms, some w :: srest, h => by
      simp only [checkPruneSequence, Bool.and_eq_true] at h
      have hstep := checkPruneStep_sound isMin dim box t rest w x h.1 hbox hdim
      have ih := checkPruneSequence_sound isMin dim box x hbox hdim rest keptTerms srest h.2
      cases isMin with
      | true =>
          simp only [↓reduceIte] at hstep ih ⊢
          rw [hstep, ih]
      | false =>
          simp only [Bool.false_eq_true, ↓reduceIte] at hstep ih ⊢
          rw [hstep, ih]
  | [], _, _ :: _, h => by simp [checkPruneSequence] at h
  | _ :: _, _, [], h => by simp [checkPruneSequence] at h

/-! ## 4. Stage 3 & Stage 4 (Phases 9 & 11): Weyl `W(E8)` + tANS Weight Stream + Re-Pair DAG -/

/-- One Weyl `W(E8)` quotient orbit entry mapping an 8D base codeword + sign/perm
    symmetry + bias into an exact `AffTerm` of dimension `dim ≤ 8`. -/
structure WeylAffineCodeword where
  base8 : List Int
  signMask : Nat
  perm : List Nat
  applyH4 : Bool
  dim : Nat
  bias : Int
  deriving Repr, DecidableEq

/-- Reconstruct an exact `AffTerm` from a `WeylAffineCodeword` via Phase 9's
    `applyWeylSignPerm` + optional `weylH4x2` (`H4 ⊕ H4` Weyl reflection). -/
def decodeWeylAffine (cw : WeylAffineCodeword) : AffTerm :=
  let v8 : Vec8Int := fun i => cw.base8.getD i.val 0
  let pFn : Fin 8 → Fin 8 := fun i => ⟨(cw.perm.getD i.val i.val) % 8, Nat.mod_lt _ (by decide)⟩
  let g : WeylSignPerm := { perm := pFn, invPerm := pFn, signMask := cw.signMask }
  let step1 := applyWeylSignPerm g v8
  let unfolded := if cw.applyH4 then weylH4x2 step1 else step1
  let coeffs := (List.range cw.dim).map (fun i =>
    if h : i < 8 then unfolded ⟨i, h⟩ else 0)
  (coeffs, cw.bias)

/-- Compressed tropical monoid operation over `Option Int` (`none` = monoid identity)
    for Stage 4 Re-Pair DAG evaluation without grammar expansion. -/
def optTropicalOp (isMin : Bool) : Option Int → Option Int → Option Int
  | none, y => y
  | x, none => x
  | some a, some b => some (if isMin then min a b else max a b)

theorem optTropicalOp_left_id (isMin : Bool) (x : Option Int) :
    optTropicalOp isMin none x = x := by
  cases x <;> rfl

theorem optTropicalOp_right_id (isMin : Bool) (x : Option Int) :
    optTropicalOp isMin x none = x := by
  cases x <;> rfl

theorem optTropicalOp_assoc (isMin : Bool) (x y z : Option Int) :
    optTropicalOp isMin (optTropicalOp isMin x y) z =
      optTropicalOp isMin x (optTropicalOp isMin y z) := by
  cases x <;> cases y <;> cases z <;> simp only [optTropicalOp, Option.some.injEq]
  cases isMin <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> omega

private theorem foldl_optTropical_eq (isMin : Bool) (f : Int → Int) :
    ∀ (ids : List Int),
      ids.foldl (fun acc v => optTropicalOp isMin acc (some (f v))) none =
        (if isMin then tropicalMin (ids.map (fun v => ([], f v))) []
         else tropicalMax (ids.map (fun v => ([], f v))) []) := by
  have hshift : ∀ (ids : List Int) (a : Int),
      ids.foldl (fun acc v => optTropicalOp isMin acc (some (f v))) (some a) =
        some (if isMin then tropicalMinFold a (ids.map (fun v => ([], f v))) []
              else tropicalMaxFold a (ids.map (fun v => ([], f v))) []) := by
    intro ids
    induction ids with
    | nil => intro a; cases isMin <;> rfl
    | cons id rest ih =>
        intro a
        rw [List.foldl_cons]
        cases isMin with
        | true =>
            have hstep : optTropicalOp true (some a) (some (f id)) = some (min a (f id)) := rfl
            rw [hstep, ih (min a (f id))]
            simp only [↓reduceIte, List.map, tropicalMinFold, evalAff, dotIntList, Int.zero_add]
        | false =>
            have hstep : optTropicalOp false (some a) (some (f id)) = some (max a (f id)) := rfl
            rw [hstep, ih (max a (f id))]
            simp only [Bool.false_eq_true, ↓reduceIte, List.map, tropicalMaxFold, evalAff,
              dotIntList, Int.zero_add]
  intro ids
  cases ids with
  | nil => cases isMin <;> rfl
  | cons id rest =>
      rw [List.foldl_cons]
      have h0 : optTropicalOp isMin none (some (f id)) = some (f id) := rfl
      rw [h0, hshift rest (f id)]
      cases isMin <;> simp [tropicalMin, tropicalMax, evalAff, dotIntList]

private theorem tropicalMin_map_eval (ts : List AffTerm) (x : List Int) :
    tropicalMin (ts.map (fun t => ([], evalAff t x))) [] = tropicalMin ts x := by
  have hfold : ∀ (l : List AffTerm) (acc : Int),
      tropicalMinFold acc (l.map (fun t => ([], evalAff t x))) [] = tropicalMinFold acc l x := by
    intro l
    induction l with
    | nil => intro _; rfl
    | cons hd tl ih =>
        intro acc
        simp only [List.map, tropicalMinFold, evalAff, dotIntList, Int.zero_add]
        exact ih (min acc (dotIntList hd.1 x + hd.2))
  cases ts with
  | nil => rfl
  | cons hd tl =>
      simp only [List.map, tropicalMin, evalAff, dotIntList, Int.zero_add, Option.some.injEq]
      exact hfold tl (dotIntList hd.1 x + hd.2)

private theorem tropicalMax_map_eval (ts : List AffTerm) (x : List Int) :
    tropicalMax (ts.map (fun t => ([], evalAff t x))) [] = tropicalMax ts x := by
  have hfold : ∀ (l : List AffTerm) (acc : Int),
      tropicalMaxFold acc (l.map (fun t => ([], evalAff t x))) [] = tropicalMaxFold acc l x := by
    intro l
    induction l with
    | nil => intro _; rfl
    | cons hd tl ih =>
        intro acc
        simp only [List.map, tropicalMaxFold, evalAff, dotIntList, Int.zero_add]
        exact ih (max acc (dotIntList hd.1 x + hd.2))
  cases ts with
  | nil => rfl
  | cons hd tl =>
      simp only [List.map, tropicalMax, evalAff, dotIntList, Int.zero_add, Option.some.injEq]
      exact hfold tl (dotIntList hd.1 x + hd.2)

/-! ## 5. Compressed Kernel & End-to-End `DistillPipelineCert` -/

/-- One compressed tropical leaf backed by a Re-Pair grammar DAG indexing into
    the kernel's Weyl-`W(E8)` + tANS decoded affine dictionary. -/
structure CompressedLeaf where
  isMin : Bool
  dagRules : List DagRule
  dagRoot : Nat
  deriving Repr, DecidableEq

/-- Compressed tree mirror of `TropicalNet`. -/
inductive CompressedTree where
  | const (c : Int)
  | leaf (cl : CompressedLeaf)
  | add (lhs rhs : CompressedTree)
  | minNode (lhs rhs : CompressedTree)
  | maxNode (lhs rhs : CompressedTree)
  deriving Repr, DecidableEq

/-- End-to-end distilled kernel storing:
    - Phase 9 tANS table + compressed weight-symbol bitstream + Weyl `W(E8)` quotient codebook,
    - Phase 11 Re-Pair DAG compressed tree referencing decoded Weyl affine terms. -/
structure CompressedKernel where
  tansTable : TansTable
  numSyms : Nat
  finalState : Nat
  bitStream : List Bool
  weylCodebook : List WeylAffineCodeword
  tree : CompressedTree
  deriving Repr, DecidableEq

/-- Decode the kernel's Weyl-`W(E8)` affine term table from its sequential tANS stream. -/
def decodeKernelTerms (comp : CompressedKernel) : Option (List AffTerm) :=
  match tansDecodeStream comp.tansTable comp.numSyms comp.finalState comp.bitStream with
  | none => none
  | some (syms, _, _) =>
      some (syms.map (fun s =>
        match comp.weylCodebook[s]? with
        | some cw => decodeWeylAffine cw
        | none => ([], 0)))

/-- Evaluate a `CompressedTree` directly in the compressed Re-Pair DAG domain
    using `evalDagMonoid` (never expanding the grammar!). -/
def evalCompressedTree (terms : List AffTerm) (x : List Int) : CompressedTree → Int
  | .const c => c
  | .leaf cl =>
      let inj : Int → Option Int := fun idx =>
        some (evalAff (terms.getD idx.toNat ([], 0)) x)
      (evalDagMonoid none (optTropicalOp cl.isMin) inj cl.dagRules cl.dagRoot).getD 0
  | .add l r => evalCompressedTree terms x l + evalCompressedTree terms x r
  | .minNode l r => min (evalCompressedTree terms x l) (evalCompressedTree terms x r)
  | .maxNode l r => max (evalCompressedTree terms x l) (evalCompressedTree terms x r)

/-- Evaluate an end-to-end `CompressedKernel` on input vector `x : List Int`. -/
def evalCompressed (comp : CompressedKernel) (x : List Int) : Int :=
  match decodeKernelTerms comp with
  | none => 0
  | some terms => evalCompressedTree terms x comp.tree

/-- Per-node certificate tree pairing each tropical leaf with its Stage 2 pruning
    sequence (Farkas dual + box dominance). -/
inductive DistillTreeCert where
  | const
  | leaf (pruneSteps : List (Option PruneStepCert))
  | add (lhs rhs : DistillTreeCert)
  | minNode (lhs rhs : DistillTreeCert)
  | maxNode (lhs rhs : DistillTreeCert)
  deriving Repr, DecidableEq

/-- Complete 4-stage `DistillPipelineCert` chaining Phases 8, 9, 10, and 11. -/
structure DistillPipelineCert where
  dim : Nat
  domain : DomainBox
  tansInitState : Nat
  expectedSyms : List Nat
  treeCert : DistillTreeCert
  deriving Repr, DecidableEq

/-- Recursive structural checker matching `TropicalNet`, `CompressedTree`, and `DistillTreeCert`
    against the decoded Weyl+tANS dictionary `terms`. -/
def verifyTreeCert (dim : Nat) (box : DomainBox) (terms : List AffTerm) :
    TropicalNet → CompressedTree → DistillTreeCert → Bool
  | .const c1, .const c2, .const => c1 == c2
  | .leafMin origTerms, .leaf cl, .leaf pruneSteps =>
      cl.isMin &&
      checkSlpAcyclic cl.dagRules &&
      let expandedIds := expandDag cl.dagRules cl.dagRoot
      let keptTerms := expandedIds.map (fun idx => terms.getD idx.toNat ([], 0))
      checkPruneSequence true dim box origTerms keptTerms pruneSteps
  | .leafMax origTerms, .leaf cl, .leaf pruneSteps =>
      (!cl.isMin) &&
      checkSlpAcyclic cl.dagRules &&
      let expandedIds := expandDag cl.dagRules cl.dagRoot
      let keptTerms := expandedIds.map (fun idx => terms.getD idx.toNat ([], 0))
      checkPruneSequence false dim box origTerms keptTerms pruneSteps
  | .add l1 r1, .add l2 r2, .add lc rc =>
      verifyTreeCert dim box terms l1 l2 lc && verifyTreeCert dim box terms r1 r2 rc
  | .minNode l1 r1, .minNode l2 r2, .minNode lc rc =>
      verifyTreeCert dim box terms l1 l2 lc && verifyTreeCert dim box terms r1 r2 rc
  | .maxNode l1 r1, .maxNode l2 r2, .maxNode lc rc =>
      verifyTreeCert dim box terms l1 l2 lc && verifyTreeCert dim box terms r1 r2 rc
  | _, _, _ => false

/-- **End-to-End 4-Stage Distillation Certificate Checker (`verifyDistillCert`)**:
    1. Checks `cert.domain.length == cert.dim` (Phase 8 box dimension),
    2. Checks `tansEncodeStream comp.tansTable cert.expectedSyms cert.tansInitState == some (comp.finalState, comp.bitStream)`
       and `comp.numSyms == cert.expectedSyms.length` (Phase 9 tANS stream bijection),
    3. Reconstructs the Weyl `W(E8)` affine table via `decodeKernelTerms`,
    4. Checks every tropical leaf's Farkas/box pruning sequence (Phase 10) and
       acyclic Re-Pair DAG grammar (Phase 11). -/
def verifyDistillCert (orig : TropicalNet) (comp : CompressedKernel)
    (cert : DistillPipelineCert) : Bool :=
  (cert.domain.length == cert.dim) &&
  (comp.numSyms == cert.expectedSyms.length) &&
  (tansEncodeStream comp.tansTable cert.expectedSyms cert.tansInitState ==
    some (comp.finalState, comp.bitStream)) &&
  match decodeKernelTerms comp with
  | none => false
  | some terms => verifyTreeCert cert.dim cert.domain terms orig comp.tree cert.treeCert

private theorem verifyTreeCert_sound (dim : Nat) (box : DomainBox)
    (terms : List AffTerm) (x : List Int)
    (hbox : inDomainBox x box) (hdim : box.length = dim) :
    ∀ (orig : TropicalNet) (ct : CompressedTree) (tc : DistillTreeCert),
      verifyTreeCert dim box terms orig ct tc = true →
      evalCompressedTree terms x ct = evalTropicalNet x orig
  | .const c1, .const c2, .const, h => by
      simp only [verifyTreeCert, beq_iff_eq] at h
      subst h; rfl
  | .leafMin origTerms, .leaf cl, .leaf pruneSteps, h => by
      simp only [verifyTreeCert, Bool.and_eq_true] at h
      obtain ⟨⟨hmin, _⟩, hprune⟩ := h
      have hp := checkPruneSequence_sound true dim box x hbox hdim
        origTerms ((expandDag cl.dagRules cl.dagRoot).map (fun idx => terms.getD idx.toNat ([], 0)))
        pruneSteps hprune
      simp only [↓reduceIte] at hp
      simp only [evalCompressedTree, evalTropicalNet, hmin]
      let inj : Int → Option Int := fun idx => some (evalAff (terms.getD idx.toNat ([], 0)) x)
      rw [dag_monoid_homomorphism_sound none (optTropicalOp true) inj
        (optTropicalOp_left_id true) (optTropicalOp_right_id true) (optTropicalOp_assoc true)
        cl.dagRules cl.dagRoot]
      have hf := foldl_optTropical_eq true (fun idx => evalAff (terms.getD idx.toNat ([], 0)) x)
        (expandDag cl.dagRules cl.dagRoot)
      simp only [↓reduceIte] at hf
      rw [hf]
      have hmap : (expandDag cl.dagRules cl.dagRoot).map
            (fun v => (([] : List Int), evalAff (terms.getD v.toNat ([], 0)) x)) =
          ((expandDag cl.dagRules cl.dagRoot).map (fun idx => terms.getD idx.toNat ([], 0))).map
            (fun t => (([] : List Int), evalAff t x)) := by
        rw [List.map_map]; rfl
      rw [hmap, tropicalMin_map_eval, ← hp]
  | .leafMax origTerms, .leaf cl, .leaf pruneSteps, h => by
      simp only [verifyTreeCert, Bool.and_eq_true, Bool.not_eq_true'] at h
      obtain ⟨⟨hmax, _⟩, hprune⟩ := h
      have hp := checkPruneSequence_sound false dim box x hbox hdim
        origTerms ((expandDag cl.dagRules cl.dagRoot).map (fun idx => terms.getD idx.toNat ([], 0)))
        pruneSteps hprune
      simp only [Bool.false_eq_true, ↓reduceIte] at hp
      simp only [evalCompressedTree, evalTropicalNet, hmax]
      let inj : Int → Option Int := fun idx => some (evalAff (terms.getD idx.toNat ([], 0)) x)
      rw [dag_monoid_homomorphism_sound none (optTropicalOp false) inj
        (optTropicalOp_left_id false) (optTropicalOp_right_id false) (optTropicalOp_assoc false)
        cl.dagRules cl.dagRoot]
      have hf := foldl_optTropical_eq false (fun idx => evalAff (terms.getD idx.toNat ([], 0)) x)
        (expandDag cl.dagRules cl.dagRoot)
      simp only [Bool.false_eq_true, ↓reduceIte] at hf
      rw [hf]
      have hmap : (expandDag cl.dagRules cl.dagRoot).map
            (fun v => (([] : List Int), evalAff (terms.getD v.toNat ([], 0)) x)) =
          ((expandDag cl.dagRules cl.dagRoot).map (fun idx => terms.getD idx.toNat ([], 0))).map
            (fun t => (([] : List Int), evalAff t x)) := by
        rw [List.map_map]; rfl
      rw [hmap, tropicalMax_map_eval, ← hp]
  | .add l1 r1, .add l2 r2, .add lc rc, h => by
      simp only [verifyTreeCert, Bool.and_eq_true] at h
      simp only [evalCompressedTree, evalTropicalNet,
        verifyTreeCert_sound dim box terms x hbox hdim l1 l2 lc h.1,
        verifyTreeCert_sound dim box terms x hbox hdim r1 r2 rc h.2]
  | .minNode l1 r1, .minNode l2 r2, .minNode lc rc, h => by
      simp only [verifyTreeCert, Bool.and_eq_true] at h
      simp only [evalCompressedTree, evalTropicalNet,
        verifyTreeCert_sound dim box terms x hbox hdim l1 l2 lc h.1,
        verifyTreeCert_sound dim box terms x hbox hdim r1 r2 rc h.2]
  | .maxNode l1 r1, .maxNode l2 r2, .maxNode lc rc, h => by
      simp only [verifyTreeCert, Bool.and_eq_true] at h
      simp only [evalCompressedTree, evalTropicalNet,
        verifyTreeCert_sound dim box terms x hbox hdim l1 l2 lc h.1,
        verifyTreeCert_sound dim box terms x hbox hdim r1 r2 rc h.2]
  | .const _, .leaf _, _, h | .const _, .add _ _, _, h | .const _, .minNode _ _, _, h | .const _, .maxNode _ _, _, h
  | .const _, .const _, .leaf _, h | .const _, .const _, .add _ _, h | .const _, .const _, .minNode _ _, h | .const _, .const _, .maxNode _ _, h
  | .leafMin _, .const _, _, h | .leafMin _, .add _ _, _, h | .leafMin _, .minNode _ _, _, h | .leafMin _, .maxNode _ _, _, h
  | .leafMin _, .leaf _, .const, h | .leafMin _, .leaf _, .add _ _, h | .leafMin _, .leaf _, .minNode _ _, h | .leafMin _, .leaf _, .maxNode _ _, h
  | .leafMax _, .const _, _, h | .leafMax _, .add _ _, _, h | .leafMax _, .minNode _ _, _, h | .leafMax _, .maxNode _ _, _, h
  | .leafMax _, .leaf _, .const, h | .leafMax _, .leaf _, .add _ _, h | .leafMax _, .leaf _, .minNode _ _, h | .leafMax _, .leaf _, .maxNode _ _, h
  | .add _ _, .const _, _, h | .add _ _, .leaf _, _, h | .add _ _, .minNode _ _, _, h | .add _ _, .maxNode _ _, _, h
  | .add _ _, .add _ _, .const, h | .add _ _, .add _ _, .leaf _, h | .add _ _, .add _ _, .minNode _ _, h | .add _ _, .add _ _, .maxNode _ _, h
  | .minNode _ _, .const _, _, h | .minNode _ _, .leaf _, _, h | .minNode _ _, .add _ _, _, h | .minNode _ _, .maxNode _ _, _, h
  | .minNode _ _, .minNode _ _, .const, h | .minNode _ _, .minNode _ _, .leaf _, h | .minNode _ _, .minNode _ _, .add _ _, h | .minNode _ _, .minNode _ _, .maxNode _ _, h
  | .maxNode _ _, .const _, _, h | .maxNode _ _, .leaf _, _, h | .maxNode _ _, .add _ _, _, h | .maxNode _ _, .minNode _ _, _, h
  | .maxNode _ _, .maxNode _ _, .const, h | .maxNode _ _, .maxNode _ _, .leaf _, h | .maxNode _ _, .maxNode _ _, .add _ _, h | .maxNode _ _, .maxNode _ _, .minNode _ _, h => by
      simp [verifyTreeCert] at h

/-- **Exact Zero-Loss Distillation Soundness Theorem (`verifyDistillCert_sound`)**:
    If `verifyDistillCert orig comp cert = true`, then for EVERY integer input
    vector `x` inside `cert.domain`, evaluating the compressed Weyl+tANS+Re-Pair
    kernel `evalCompressed comp x` is bit-for-bit identical to evaluating the
    full uncompressed `TropicalNet` `evalTropicalNet x orig`!
    Moreover, the tANS decoder recovers `cert.expectedSyms` bit-exact via
    `tans_stream_roundtrip`. -/
theorem verifyDistillCert_sound (orig : TropicalNet) (comp : CompressedKernel)
    (cert : DistillPipelineCert)
    (hchk : verifyDistillCert orig comp cert = true) :
    (∀ x : List Int, inDomainBox x cert.domain →
      evalCompressed comp x = evalTropicalNet x orig) ∧
    tansDecodeStream comp.tansTable comp.numSyms comp.finalState comp.bitStream =
      some (cert.expectedSyms, cert.tansInitState, []) := by
  unfold verifyDistillCert at hchk
  simp only [Bool.and_eq_true, beq_iff_eq] at hchk
  obtain ⟨⟨⟨hdim, hnum⟩, henc⟩, hdec⟩ := hchk
  have hrt : tansDecodeStream comp.tansTable comp.numSyms comp.finalState comp.bitStream =
      some (cert.expectedSyms, cert.tansInitState, []) := by
    rw [hnum]
    simpa using tans_stream_roundtrip comp.tansTable cert.expectedSyms cert.tansInitState
      comp.finalState comp.bitStream [] henc
  refine ⟨?_, hrt⟩
  intro x hbox
  unfold evalCompressed
  cases hd : decodeKernelTerms comp with
  | none => simp [hd] at hdec
  | some terms =>
      simp only [hd] at hdec
      exact verifyTreeCert_sound cert.dim cert.domain terms x hbox hdim orig comp.tree cert.treeCert hdec

end WrelaSpec
