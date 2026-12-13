/-
  WrelaSpec.DefectCore — Phase 15 Part 0: Unified Metric Defect-Graded Core (`DefectM`).

  Establishes the single unifying proof-carrying speculation abstraction shared
  across Phases 14–28:
  1. `DefectM (X Y : Type) (eps : Nat)`: pairs a fast speculative path `fast`,
     a pure 32-bit syndrome guard `delta : X → BitVec 32`, a reference `exact`,
     and an integer distance metric `dist : Y → Y → Nat`, certified by
     `DefectM.sound : ∀ x, delta x = 0#32 → dist (fast x) (exact x) ≤ eps`.
  2. Sequential composition (`defectSeq`, `defectSeq_sound` for exact `eps = 0`
     staging, and `defectSeq_metric_sound` for general `K`-Lipschitz metric staging).
  3. Multi-stage fuel-graded Levin cascades (`LevinCascade`, `evalLevinCascade`,
     `levinCascade_sound`) chaining `p_1/S_1 → p_2/S_2 → ... → exact`, plus a
     decidable finite-domain checker (`checkLevinCascadeFinite`) rejecting leaky stages.
  4. Parallel SIMD / GPU warp-ballot composition (`defectWarpPar`, `warpBallot`,
     `defectWarpPar_sound`) via lane-wise bitwise OR (`reduce (|||) deltas`),
     guaranteeing zero branch divergence when `warpBallot = 0#32`.
  5. Direct wrappers lifting Phase 14's `SpeculativeRule` (`specRuleToDefectM`,
     `specRuleToDefectM_sound`) and `spec_swar_i8x16_sound` (`swarI8x16Defect`,
     `swarI8x16Defect_sound`) into `DefectM 0`.

  TCB hygiene: 100% pure total Lean 4; zero `sorry`, `admit`, `axiom`,
  `native_decide`, `Float`, `partial`, `unsafe`, `opaque`, `extern`.
-/
import WrelaSpec.SpeculativeSuperopt

namespace WrelaSpec

/-! ## 1. Metric Defect-Graded Speculation Structure (`DefectM`) -/

/-- Metric defect-graded speculative kernel `(fast, delta, exact, dist)` with
    maximum certified error budget `eps : Nat` whenever `delta x = 0#32`. -/
structure DefectM (X Y : Type) (eps : Nat) where
  fast : X → Y
  delta : X → BitVec 32
  exact : X → Y
  dist : Y → Y → Nat

/-- Soundness invariant of `DefectM`: whenever the 32-bit defect syndrome is zero,
    the fast path stays within metric distance `≤ eps` of `exact`. -/
def DefectM.sound {X Y : Type} {eps : Nat} (m : DefectM X Y eps) : Prop :=
  ∀ x : X, m.delta x = 0#32 → m.dist (m.fast x) (m.exact x) ≤ eps

/-- Runtime speculative execution of `DefectM`: executes `fast x` when `delta x == 0`,
    otherwise falls back to `exact x`. -/
def DefectM.run {X Y : Type} {eps : Nat} (m : DefectM X Y eps) (x : X) : Y :=
  if m.delta x == 0#32 then m.fast x else m.exact x

/-- Discrete exact-equality distance metric (`0` if equal, `1` otherwise). -/
def discreteDist {Y : Type} [DecidableEq Y] (a b : Y) : Nat :=
  if a = b then 0 else 1

theorem discreteDist_refl {Y : Type} [DecidableEq Y] (y : Y) : discreteDist y y = 0 := by
  simp [discreteDist]

theorem discreteDist_eq_zero_iff {Y : Type} [DecidableEq Y] (a b : Y) :
    discreteDist a b = 0 ↔ a = b := by
  unfold discreteDist
  by_cases h : a = b <;> simp [h]

/-- Universal execution soundness of `DefectM.run`: for EVERY input `x`,
    `dist (m.run x) (m.exact x) ≤ eps`. -/
theorem defectM_run_sound {X Y : Type} {eps : Nat} (m : DefectM X Y eps)
    (hs : m.sound) (hrefl : ∀ y : Y, m.dist y y = 0) (x : X) :
    m.dist (m.run x) (m.exact x) ≤ eps := by
  unfold DefectM.run
  cases h : (m.delta x == 0#32) with
  | true =>
      simp only [↓reduceIte]
      exact hs x (beq_iff_eq.mp h)
  | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, hrefl]
      exact Nat.zero_le eps

/-- Exact bit-for-bit equality for `eps = 0` `DefectM` with discrete metric. -/
theorem defectM_zero_exact {X Y : Type} [DecidableEq Y] (m : DefectM X Y 0)
    (hs : m.sound) (hdist : m.dist = discreteDist) (x : X) :
    m.run x = m.exact x := by
  have hle := defectM_run_sound m hs (fun y => by rw [hdist]; exact discreteDist_refl y) x
  rw [hdist] at hle
  exact (discreteDist_eq_zero_iff _ _).mp (Nat.eq_zero_of_le_zero hle)

/-! ## 2. BitVec 32 Syndrome Algebra & Sequential Composition (`defectSeq`) -/

theorem bv32_or_eq_zero_iff (a b : BitVec 32) :
    (a ||| b) = 0#32 ↔ a = 0#32 ∧ b = 0#32 := by
  constructor
  · intro h
    constructor
    · apply BitVec.eq_of_getLsbD_eq
      intro i _
      have hi := congrArg (fun v : BitVec 32 => v.getLsbD i) h
      simp only [BitVec.getLsbD_or, BitVec.getLsbD_zero, Bool.or_eq_false_iff] at hi
      simp [hi.1]
    · apply BitVec.eq_of_getLsbD_eq
      intro i _
      have hi := congrArg (fun v : BitVec 32 => v.getLsbD i) h
      simp only [BitVec.getLsbD_or, BitVec.getLsbD_zero, Bool.or_eq_false_iff] at hi
      simp [hi.2]
  · rintro ⟨rfl, rfl⟩
    rfl

/-- Sequential composition of two defect-graded stages `f : X → Y` and `g : Y → Z`,
    combining syndromes via bitwise OR `delta x = f.delta x ||| g.delta (f.fast x)`. -/
def defectSeq {X Y Z : Type} {eps1 eps2 : Nat}
    (f : DefectM X Y eps1) (g : DefectM Y Z eps2) (epsOut : Nat) :
    DefectM X Z epsOut where
  fast x := g.fast (f.fast x)
  delta x := f.delta x ||| g.delta (f.fast x)
  exact x := g.exact (f.exact x)
  dist := g.dist

/-- **Sequential Composition Soundness (`defectSeq_sound`, exact first stage `eps1 = 0`)**:
    When stage `f` has `eps = 0` (with definite metric `dist a b = 0 → a = b`) and
    stage `g` has error budget `eps2`, their sequential composition `defectSeq f g eps2`
    is sound with combined syndrome `f.delta x ||| g.delta (f.fast x)`. -/
theorem defectSeq_sound {X Y Z : Type} {eps2 : Nat}
    (f : DefectM X Y 0) (g : DefectM Y Z eps2)
    (hf : f.sound) (hg : g.sound)
    (hdef : ∀ a b : Y, f.dist a b = 0 → a = b) :
    (defectSeq f g eps2).sound := by
  intro x hdelta
  obtain ⟨hf0, hg0⟩ := (bv32_or_eq_zero_iff _ _).mp hdelta
  have hfeq : f.fast x = f.exact x := hdef _ _ (Nat.eq_zero_of_le_zero (hf x hf0))
  have hgle : g.dist (g.fast (f.fast x)) (g.exact (f.fast x)) ≤ eps2 := hg (f.fast x) hg0
  simpa [defectSeq, hfeq] using hgle

/-- **General Metric Sequential Composition Soundness (`defectSeq_metric_sound`)**:
    When `f` has budget `eps1`, `g` has budget `eps2`, `g.exact` is `kLip`-Lipschitz
    from `(Y, f.dist)` to `(Z, g.dist)`, and `g.dist` satisfies the triangle inequality,
    `defectSeq f g (eps2 + kLip * eps1)` is sound! -/
theorem defectSeq_metric_sound {X Y Z : Type} {eps1 eps2 kLip : Nat}
    (f : DefectM X Y eps1) (g : DefectM Y Z eps2)
    (hf : f.sound) (hg : g.sound)
    (htri : ∀ a b c : Z, g.dist a c ≤ g.dist a b + g.dist b c)
    (hlip : ∀ y1 y2 : Y, g.dist (g.exact y1) (g.exact y2) ≤ kLip * f.dist y1 y2) :
    (defectSeq f g (eps2 + kLip * eps1)).sound := by
  intro x hdelta
  obtain ⟨hf0, hg0⟩ := (bv32_or_eq_zero_iff _ _).mp hdelta
  have h1 : f.dist (f.fast x) (f.exact x) ≤ eps1 := hf x hf0
  have h2 : g.dist (g.fast (f.fast x)) (g.exact (f.fast x)) ≤ eps2 := hg (f.fast x) hg0
  have h3 : g.dist (g.exact (f.fast x)) (g.exact (f.exact x)) ≤ kLip * eps1 :=
    Nat.le_trans (hlip (f.fast x) (f.exact x)) (Nat.mul_le_mul_left kLip h1)
  have ht := htri (g.fast (f.fast x)) (g.exact (f.fast x)) (g.exact (f.exact x))
  dsimp only [defectSeq]
  omega

/-! ## 3. Multi-Stage Fuel-Graded Levin Cascade (`LevinCascade`) -/

/-- One speculative stage in a fuel-graded Levin cascade (`p_i`, syndrome `S_i`, fuel cost). -/
structure CascadeStage (X Y : Type) where
  fast : X → Y
  delta : X → BitVec 32
  fuelEst : Nat

/-- Fuel-graded multi-stage `LevinCascade` chaining `p_1/S_1 → p_2/S_2 → ... → exact`. -/
structure LevinCascade (X Y : Type) (eps : Nat) where
  stages : List (CascadeStage X Y)
  exact : X → Y
  exactFuelEst : Nat
  dist : Y → Y → Nat

/-- Execute a stage list sequentially, taking the first stage with `delta x == 0#32`,
    otherwise falling back to `exact x`. -/
def evalLevinStages {X Y : Type} : List (CascadeStage X Y) → (X → Y) → X → Y
  | [], exact, x => exact x
  | st :: rest, exact, x =>
      if st.delta x == 0#32 then st.fast x else evalLevinStages rest exact x

/-- Execute a `LevinCascade` on input `x`. -/
def evalLevinCascade {X Y : Type} {eps : Nat} (c : LevinCascade X Y eps) (x : X) : Y :=
  evalLevinStages c.stages c.exact x

/-- Soundness obligation for one stage in a `LevinCascade`. -/
def levinStageSound {X Y : Type} (exact : X → Y) (dist : Y → Y → Nat) (eps : Nat)
    (st : CascadeStage X Y) : Prop :=
  ∀ x : X, st.delta x = 0#32 → dist (st.fast x) (exact x) ≤ eps

/-- **Multi-Stage Levin Cascade Soundness Theorem (`levinCascade_sound`)**:
    If every stage `st ∈ c.stages` is certified sound within `eps`, then for EVERY
    input `x`, `evalLevinCascade c x` is within distance `≤ eps` of `c.exact x`
    (and exact equality when `eps = 0` with `discreteDist`). -/
theorem levinCascade_sound {X Y : Type} {eps : Nat} (c : LevinCascade X Y eps)
    (hstages : ∀ st ∈ c.stages, levinStageSound c.exact c.dist eps st)
    (hrefl : ∀ y : Y, c.dist y y = 0) :
    ∀ x : X, c.dist (evalLevinCascade c x) (c.exact x) ≤ eps := by
  intro x
  unfold evalLevinCascade
  have haux : ∀ (stages : List (CascadeStage X Y)),
      (∀ st ∈ stages, levinStageSound c.exact c.dist eps st) →
      c.dist (evalLevinStages stages c.exact x) (c.exact x) ≤ eps := by
    intro stages
    induction stages with
    | nil =>
        intro _
        simp only [evalLevinStages, hrefl]
        exact Nat.zero_le eps
    | cons st rest ih =>
        intro hs
        simp only [evalLevinStages]
        cases h : (st.delta x == 0#32) with
        | true =>
            simp only [↓reduceIte]
            exact hs st (by simp) x (beq_iff_eq.mp h)
        | false =>
            simp only [Bool.false_eq_true, ↓reduceIte]
            exact ih (fun s hmem => hs s (by simp [hmem]))
  exact haux c.stages hstages

/-- Decidable finite-domain checker for `LevinCascade` over a domain list `dom`:
    returns `true` iff EVERY stage satisfies `delta x = 0#32 → dist (fast x) (exact x) ≤ eps`
    for every `x ∈ dom`. Rejects any leaky cascade stage! -/
def checkLevinCascadeFinite {X Y : Type} {eps : Nat}
    (c : LevinCascade X Y eps) (dom : List X) : Bool :=
  c.stages.all (fun st =>
    dom.all (fun x =>
      if st.delta x == 0#32 then decide (c.dist (st.fast x) (c.exact x) ≤ eps) else true))

theorem checkLevinCascadeFinite_sound {X Y : Type} {eps : Nat}
    (c : LevinCascade X Y eps) (dom : List X)
    (hchk : checkLevinCascadeFinite c dom = true)
    (hrefl : ∀ y : Y, c.dist y y = 0)
    (x : X) (hx : x ∈ dom) :
    c.dist (evalLevinCascade c x) (c.exact x) ≤ eps := by
  unfold checkLevinCascadeFinite at hchk
  rw [List.all_eq_true] at hchk
  unfold evalLevinCascade
  have haux : ∀ (stages : List (CascadeStage X Y)),
      (∀ st ∈ stages, dom.all (fun x =>
        if st.delta x == 0#32 then decide (c.dist (st.fast x) (c.exact x) ≤ eps) else true) = true) →
      c.dist (evalLevinStages stages c.exact x) (c.exact x) ≤ eps := by
    intro stages
    induction stages with
    | nil =>
        intro _
        simp only [evalLevinStages, hrefl]
        exact Nat.zero_le eps
    | cons st rest ih =>
        intro hs
        simp only [evalLevinStages]
        cases hd : (st.delta x == 0#32) with
        | true =>
            simp only [↓reduceIte]
            have hst := hs st (by simp)
            rw [List.all_eq_true] at hst
            have hdx := hst x hx
            simp only [hd, ↓reduceIte, decide_eq_true_eq] at hdx
            exact hdx
        | false =>
            simp only [Bool.false_eq_true, ↓reduceIte]
            exact ih (fun s hmem => hs s (by simp [hmem]))
  exact haux c.stages hchk

/-! ## 4. Parallel Lane-OR Warp Ballot Composition (`defectWarpPar`) -/

/-- Bitwise OR reduction over a list of 32-bit lane syndromes (`reduce (|||) deltas`). -/
def reduceOrBv32 : List (BitVec 32) → BitVec 32
  | [] => 0#32
  | d :: ds => d ||| reduceOrBv32 ds

theorem reduceOrBv32_eq_zero_iff (ds : List (BitVec 32)) :
    reduceOrBv32 ds = 0#32 ↔ ∀ d ∈ ds, d = 0#32 := by
  induction ds with
  | nil => simp [reduceOrBv32]
  | cons d rest ih =>
      simp only [reduceOrBv32, bv32_or_eq_zero_iff, ih]
      constructor
      · rintro ⟨hd, hrest⟩ x hx
        rcases List.mem_cons.mp hx with rfl | hmem
        · exact hd
        · exact hrest x hmem
      · intro hall
        exact ⟨hall d (by simp), fun x hx => hall x (by simp [hx])⟩

/-- Warp-wide lane-OR ballot across `n` parallel `DefectM` lanes:
    `warpBallot lanes xs = reduce (|||) (map (fun i => (lanes i).delta (xs i)))`. -/
def warpBallot {X Y : Type} {eps n : Nat}
    (lanes : Fin n → DefectM X Y eps) (xs : Fin n → X) : BitVec 32 :=
  reduceOrBv32 ((List.finRange n).map (fun i => (lanes i).delta (xs i)))

private theorem foldl_max_le (l : List Nat) (acc bound : Nat)
    (hacc : acc ≤ bound) (hl : ∀ v ∈ l, v ≤ bound) :
    l.foldl max acc ≤ bound := by
  induction l generalizing acc with
  | nil => exact hacc
  | cons a rest ih =>
      simp only [List.foldl]
      have ha : a ≤ bound := hl a (by simp)
      exact ih (max acc a) (by omega) (fun v hv => hl v (by simp [hv]))

/-- Parallel SIMD / GPU warp composition of `n` `DefectM` lanes sharing one uniform
    `warpBallot` guard (`L_∞` max distance across lanes). -/
def defectWarpPar {X Y : Type} {eps n : Nat}
    (lanes : Fin n → DefectM X Y eps) :
    DefectM (Fin n → X) (Fin n → Y) eps where
  fast xs i := (lanes i).fast (xs i)
  delta xs := warpBallot lanes xs
  exact xs i := (lanes i).exact (xs i)
  dist ys zs := ((List.finRange n).map (fun i => (lanes i).dist (ys i) (zs i))).foldl max 0

/-- **Parallel Warp Ballot Soundness Theorem (`defectWarpPar_sound`)**:
    When every lane `i : Fin n` satisfies `DefectM.sound`:
    1. `(defectWarpPar lanes).sound` holds with the uniform `warpBallot` guard, AND
    2. Whenever `warpBallot lanes xs = 0#32`, EVERY individual lane `i : Fin n`
       has `(lanes i).delta (xs i) = 0#32` and satisfies `(lanes i).dist (fast) (exact) ≤ eps`
       with zero intra-warp branch divergence! -/
theorem defectWarpPar_sound {X Y : Type} {eps n : Nat}
    (lanes : Fin n → DefectM X Y eps)
    (hlanes : ∀ i : Fin n, (lanes i).sound) :
    (defectWarpPar lanes).sound ∧
    ∀ (xs : Fin n → X), warpBallot lanes xs = 0#32 →
      ∀ i : Fin n,
        (lanes i).delta (xs i) = 0#32 ∧
        (lanes i).dist ((lanes i).fast (xs i)) ((lanes i).exact (xs i)) ≤ eps := by
  have hlane_all : ∀ (xs : Fin n → X), warpBallot lanes xs = 0#32 →
      ∀ i : Fin n,
        (lanes i).delta (xs i) = 0#32 ∧
        (lanes i).dist ((lanes i).fast (xs i)) ((lanes i).exact (xs i)) ≤ eps := by
    intro xs hbal i
    have hall := (reduceOrBv32_eq_zero_iff _).mp hbal
    have hdi : (lanes i).delta (xs i) = 0#32 :=
      hall _ (List.mem_map.mpr ⟨i, List.mem_finRange i, rfl⟩)
    exact ⟨hdi, hlanes i (xs i) hdi⟩
  refine ⟨?_, hlane_all⟩
  intro xs hbal
  dsimp only [defectWarpPar]
  apply foldl_max_le _ 0 eps (Nat.zero_le eps)
  intro v hv
  rcases List.mem_map.mp hv with ⟨i, _, rfl⟩
  exact (hlane_all xs hbal i).2

/-! ## 5. Wrapping Phase 14 `SpeculativeRule` & SWAR `i8x16` as `DefectM 0` Instances -/

/-- Validated evaluation context for a Phase 14 `SpeculativeRule`: any `(kind, slices, env, mem)`
    on which `r.exactExpr` evaluates cleanly. -/
structure SpecEvalInput (r : SpeculativeRule) where
  kind : FnKind
  slices : List SliceRef
  env : Env
  mem : Mem
  vExact : Val
  cExact : CovMask
  hExact : evalRvsdgExpr kind slices env mem r.exactExpr = some (vExact, cExact)

/-- Lift any Phase 14 `SpeculativeRule` into a `DefectM 0` instance over `SpecEvalInput r`!
    `delta` inspects ONLY `r.syndromeExpr` (never evaluating `r.exactExpr`). -/
def specRuleToDefectM (r : SpeculativeRule) : DefectM (SpecEvalInput r) (Option Val) 0 where
  fast inp := (evalRvsdgExpr inp.kind inp.slices inp.env inp.mem r.fastExpr).map Prod.fst
  delta inp :=
    match evalRvsdgExpr inp.kind inp.slices inp.env inp.mem r.syndromeExpr with
    | some (.scalar bs, _) => if Val.toIntOf .i32 bs == 0 then 0#32 else 1#32
    | _ => 1#32
  exact inp := some inp.vExact
  dist := discreteDist

/-- **Phase 14 Bridge Theorem (`specRuleToDefectM_sound`)**:
    Any Phase 14 `SpeculativeRule` satisfying `speculativeGuardOk r` (including every
    rule certified by `checkSpecSyndromeCert_sound`) yields a sound `DefectM 0` instance! -/
theorem specRuleToDefectM_sound (r : SpeculativeRule) (hok : speculativeGuardOk r) :
    (specRuleToDefectM r).sound := by
  intro inp hdelta
  obtain ⟨bs, cS, hsR, hzero⟩ := hok inp.kind inp.slices inp.env inp.mem inp.vExact inp.cExact inp.hExact
  dsimp only [specRuleToDefectM] at hdelta ⊢
  rw [hsR] at hdelta
  by_cases hz : Val.toIntOf .i32 bs = 0
  · obtain ⟨cF, hfR⟩ := hzero hz
    simp only [hfR, Option.map_some, discreteDist, ↓reduceIte, Nat.le_refl]
  · have hne : (Val.toIntOf .i32 bs == 0) = false := beq_false_of_ne hz
    simp only [hne, Bool.false_eq_true, ↓reduceIte] at hdelta
    cases hdelta

/-- Collapse a 128-bit SWAR syndrome into a 32-bit `DefectM` syndrome via 4-way 32-bit OR. -/
def foldBv128To32 (v : BitVec 128) : BitVec 32 :=
  let w0 : BitVec 32 := v.truncate 32
  let w1 : BitVec 32 := (v >>> 32).truncate 32
  let w2 : BitVec 32 := (v >>> 64).truncate 32
  let w3 : BitVec 32 := (v >>> 96).truncate 32
  w0 ||| w1 ||| w2 ||| w3

theorem foldBv128To32_eq_zero_iff (v : BitVec 128) :
    foldBv128To32 v = 0#32 ↔ v = 0#128 := by
  unfold foldBv128To32
  simp only [bv32_or_eq_zero_iff]
  constructor
  · rintro ⟨⟨⟨h0, h1⟩, h2⟩, h3⟩
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp only [BitVec.getLsbD_zero]
    by_cases hlt32 : i < 32
    · have := congrArg (fun x : BitVec 32 => x.getLsbD i) h0
      simpa [BitVec.truncate, BitVec.getLsbD_setWidth, hlt32] using this
    · by_cases hlt64 : i < 64
      · have := congrArg (fun x : BitVec 32 => x.getLsbD (i - 32)) h1
        have hlt : i - 32 < 32 := by omega
        have heq : 32 + (i - 32) = i := by omega
        simpa [BitVec.truncate, BitVec.getLsbD_setWidth, BitVec.getLsbD_ushiftRight, hlt, heq] using this
      · by_cases hlt96 : i < 96
        · have := congrArg (fun x : BitVec 32 => x.getLsbD (i - 64)) h2
          have hlt : i - 64 < 32 := by omega
          have heq : 64 + (i - 64) = i := by omega
          simpa [BitVec.truncate, BitVec.getLsbD_setWidth, BitVec.getLsbD_ushiftRight, hlt, heq] using this
        · have := congrArg (fun x : BitVec 32 => x.getLsbD (i - 96)) h3
          have hlt : i - 96 < 32 := by omega
          have heq : 96 + (i - 96) = i := by omega
          simpa [BitVec.truncate, BitVec.getLsbD_setWidth, BitVec.getLsbD_ushiftRight, hlt, heq] using this
  · rintro rfl
    decide

/-- Phase 14's 16-lane `i8x16` speculative SWAR addition wrapped directly as `DefectM 0`. -/
def swarI8x16Defect : DefectM (BitVec 128 × BitVec 128) (BitVec 128) 0 where
  fast p := fastSwarAdd8 p.1 p.2
  delta p := foldBv128To32 (specSwarI8x16Syndrome p.1 p.2)
  exact p := (evalLane .satAdd8 p.1 p.2).1
  dist := discreteDist

theorem swarI8x16Defect_sound : swarI8x16Defect.sound := by
  intro ⟨va, vb⟩ hdelta
  have hs : specSwarI8x16Syndrome va vb = 0#128 := (foldBv128To32_eq_zero_iff _).mp hdelta
  dsimp only [swarI8x16Defect, discreteDist]
  rw [spec_swar_i8x16_sound va vb hs]
  simp

end WrelaSpec
