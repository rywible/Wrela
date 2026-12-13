/-
  WrelaSpec.LightCone — Phase 15 Part A: Relativistic Discrete Spacetime Light-Cone Theorem.

  Proves that causally separated 3D Morton regions can advance asynchronously
  (`asyncAdvance`) and sleeping zero-gradient regions outside the causal horizon
  can be skipped in O(1) (`sleeping_region_o1_skip`) while producing the exact
  same global `WorldState` and FNV-1a `worldStateHash` as global lockstep ticks.

  TCB hygiene: 100% pure total Lean 4; zero `sorry`, `admit`, `axiom`,
  `native_decide`, `Float`, `partial`, `unsafe`, `opaque`, `extern`.
-/
import WrelaSpec.Memory
import WrelaSpec.FrontierGeometry

namespace WrelaSpec

/-! ## 1. 3D Cell Coordinates, Morton LCA Depth, and Chebyshev Metric -/

/-- Discrete 3D grid cell coordinate (`1024 x 1024 x 1024` spatial volume). -/
abbrev CellCoord := BitVec 10 × BitVec 10 × BitVec 10

/-- 30-bit 3D Morton Z-order code for a `CellCoord`, reusing `FrontierGeometry.morton3D`. -/
def mortonOfCell (c : CellCoord) : Nat :=
  morton3D c.1.toNat c.2.1.toNat c.2.2.toNat 10

/-- Ultrametric octree Lowest Common Ancestor (LCA) level computed directly from
    `mortonDist` (`clz(m1 ^ m2)`): `mortonLcaDepth a b ≤ s` iff `a` and `b` share
    the same level-`s` octree ancestor cube of side `2^s`. -/
def mortonLcaDepth (a b : CellCoord) : Nat :=
  (mortonDist (mortonOfCell a) (mortonOfCell b) + 2) / 3

/-- Exact octree LCA correspondence lifting `FrontierGeometry.morton_xor_lca_depth_sound`
    to `CellCoord`. -/
theorem mortonLcaDepth_le_iff (a b : CellCoord) (s : Nat) (hs : s ≤ 10) :
    mortonLcaDepth a b ≤ s ↔
      a.1.toNat / 2 ^ s = b.1.toNat / 2 ^ s ∧
      a.2.1.toNat / 2 ^ s = b.2.1.toNat / 2 ^ s ∧
      a.2.2.toNat / 2 ^ s = b.2.2.toNat / 2 ^ s := by
  have hiff : mortonLcaDepth a b ≤ s ↔ mortonDist (mortonOfCell a) (mortonOfCell b) ≤ 3 * s := by
    unfold mortonLcaDepth; omega
  rw [hiff]
  exact morton_xor_lca_depth_sound 10 s
    a.1.toNat a.2.1.toNat a.2.2.toNat
    b.1.toNat b.2.1.toNat b.2.2.toNat
    hs a.1.isLt a.2.1.isLt a.2.2.isLt b.1.isLt b.2.1.isLt b.2.2.isLt

/-- Absolute difference on `Nat`. -/
def natDist (x y : Nat) : Nat :=
  if x ≤ y then y - x else x - y

theorem natDist_refl (x : Nat) : natDist x x = 0 := by
  simp [natDist]

theorem natDist_symm (x y : Nat) : natDist x y = natDist y x := by
  unfold natDist; split <;> split <;> omega

theorem natDist_triangle (x y z : Nat) : natDist x z ≤ natDist x y + natDist y z := by
  unfold natDist; split <;> split <;> split <;> omega

/-- 3D Chebyshev (`L_∞`) distance between two grid cells. -/
def chebyshevDist (a b : CellCoord) : Nat :=
  max (natDist a.1.toNat b.1.toNat)
      (max (natDist a.2.1.toNat b.2.1.toNat) (natDist a.2.2.toNat b.2.2.toNat))

theorem chebyshevDist_refl (a : CellCoord) : chebyshevDist a a = 0 := by
  simp [chebyshevDist, natDist_refl]

theorem chebyshevDist_symm (a b : CellCoord) : chebyshevDist a b = chebyshevDist b a := by
  unfold chebyshevDist
  rw [natDist_symm a.1.toNat b.1.toNat, natDist_symm a.2.1.toNat b.2.1.toNat,
      natDist_symm a.2.2.toNat b.2.2.toNat]

theorem chebyshevDist_triangle (a b c : CellCoord) :
    chebyshevDist a c ≤ chebyshevDist a b + chebyshevDist b c := by
  unfold chebyshevDist
  have hx := natDist_triangle a.1.toNat b.1.toNat c.1.toNat
  have hy := natDist_triangle a.2.1.toNat b.2.1.toNat c.2.1.toNat
  have hz := natDist_triangle a.2.2.toNat b.2.2.toNat c.2.2.toNat
  omega

/-- If `a` and `b` share a level-`s` octree cell (`mortonLcaDepth a b ≤ s`), their
    Chebyshev distance is strictly less than `2^s`. -/
theorem chebyshevDist_lt_of_mortonLcaDepth (a b : CellCoord) (s : Nat) (hs : s ≤ 10)
    (h : mortonLcaDepth a b ≤ s) :
    chebyshevDist a b < 2 ^ s := by
  obtain ⟨hx, hy, hz⟩ := (mortonLcaDepth_le_iff a b s hs).mp h
  have h1d : ∀ u v : Nat, u / 2 ^ s = v / 2 ^ s → natDist u v < 2 ^ s := by
    intro u v hdiv
    have hp : 0 < 2 ^ s := Nat.pow_pos (by decide)
    have hdu := Nat.div_add_mod u (2 ^ s)
    have hdv := Nat.div_add_mod v (2 ^ s)
    rw [hdiv] at hdu
    have hmu := Nat.mod_lt u hp
    have hmv := Nat.mod_lt v hp
    unfold natDist; split <;> omega
  unfold chebyshevDist
  have h1 := h1d a.1.toNat b.1.toNat hx
  have h2 := h1d a.2.1.toNat b.2.1.toNat hy
  have h3 := h1d a.2.2.toNat b.2.2.toNat hz
  omega

/-! ## 2. World State, FNV-1a State Hash, Local Stencils & Async Execution -/

/-- Boolean membership predicate defining a spatial region of cells. -/
abbrev CellSet := CellCoord → Bool

/-- Functional world state assigning an exact integer value to every 3D cell. -/
abbrev WorldState := CellCoord → Int

/-- Encode a signed integer into 4 little-endian bytes (low 32 bits) for hashing. -/
def encodeCellInt4 (v : Int) : List UInt8 :=
  let n : Nat := (v % (2 ^ 32 : Int)).toNat
  [ UInt8.ofNat (n % 256),
    UInt8.ofNat ((n / 256) % 256),
    UInt8.ofNat ((n / 65536) % 256),
    UInt8.ofNat ((n / 16777216) % 256) ]

/-- Canonical FNV-1a 64-bit `stateHash` of a `WorldState` sampled over an ordered
    list of monitored coordinates, reusing `WrelaSpec.stateHashBytes`. -/
def worldStateHash (coords : List CellCoord) (w : WorldState) : BitVec 64 :=
  stateHashBytes (ofBytesList (coords.flatMap (fun c => encodeCellInt4 (w c))))

/-- Discrete locality radius `r_step`: a single tick at cell `p` depends ONLY
    on cells `q` with `chebyshevDist p q ≤ r_step`. -/
def LocalStepRadius (r_step : Nat) (step : WorldState → CellCoord → Int) : Prop :=
  ∀ (w1 w2 : WorldState) (p : CellCoord),
    (∀ q : CellCoord, chebyshevDist p q ≤ r_step → w1 q = w2 q) →
    step w1 p = step w2 p

/-- Single global lockstep tick updating every cell simultaneously. -/
def lockstepTick (step : WorldState → CellCoord → Int) (w : WorldState) : WorldState :=
  fun p => step w p

/-- `k` sequential global lockstep ticks. -/
def lockstepAdvance (step : WorldState → CellCoord → Int) (w : WorldState) : Nat → WorldState
  | 0 => w
  | k + 1 => lockstepTick step (lockstepAdvance step w k)

/-- Single local region tick updating only cells in `mask`. -/
def regionTick (mask : CellSet) (step : WorldState → CellCoord → Int) (w : WorldState) : WorldState :=
  fun p => if mask p then step w p else w p

/-- `k` local ticks restricted to `mask`. -/
def regionAdvance (mask : CellSet) (step : WorldState → CellCoord → Int) (w : WorldState) : Nat → WorldState
  | 0 => w
  | k + 1 => regionTick mask step (regionAdvance mask step w k)

/-- Relativistic asynchronous region fast-forward: advance region `A` locally
    for `k` ticks, then advance region `B` locally for `k` ticks. -/
def asyncAdvance (step : WorldState → CellCoord → Int) (world : WorldState)
    (A B : CellSet) (k : Nat) : WorldState :=
  regionAdvance B step (regionAdvance A step world k) k

/-- Pairwise Chebyshev separation between two regions: `dist(A, B) > d`. -/
def RegionsSeparated (A B : CellSet) (d : Nat) : Prop :=
  ∀ a b : CellCoord, A a = true → B b = true → d < chebyshevDist a b

/-- Partition splitting active world cells into two separated regions `A` and `B`
    for a locality radius `r_step` and asynchronous horizon `horizon`. -/
structure RegionPartition where
  regionA : CellSet
  regionB : CellSet
  r_step : Nat
  horizon : Nat

/-! ## 3. Core Causal Light-Cone & Sleeping-Region Theorems -/

/-- Cells outside `mask` are never modified by `regionAdvance mask`. -/
theorem regionAdvance_outside (mask : CellSet) (step : WorldState → CellCoord → Int)
    (w : WorldState) (p : CellCoord) (hout : mask p = false) :
    ∀ t : Nat, regionAdvance mask step w t p = w p
  | 0 => rfl
  | t + 1 => by
      simp only [regionAdvance, regionTick, hout, Bool.false_eq_true, ↓reduceIte]
      exact regionAdvance_outside mask step w p hout t

/-- **Causal Cone Invariance Lemma**:
    If `w1` and `w2` agree on the `r_step * t`-ball around `p`, then after `t`
    lockstep ticks they still agree at `p`! -/
theorem lockstepAdvance_local_cone (r_step : Nat) (step : WorldState → CellCoord → Int)
    (hloc : LocalStepRadius r_step step) :
    ∀ (t : Nat) (w1 w2 : WorldState) (p : CellCoord),
      (∀ q : CellCoord, chebyshevDist p q ≤ r_step * t → w1 q = w2 q) →
      lockstepAdvance step w1 t p = lockstepAdvance step w2 t p
  | 0, w1, w2, p, hagree => by
      simpa [lockstepAdvance, Nat.mul_zero] using hagree p (by rw [chebyshevDist_refl]; exact Nat.le_refl 0)
  | t + 1, w1, w2, p, hagree => by
      simp only [lockstepAdvance, lockstepTick]
      apply hloc
      intro q hdist
      apply lockstepAdvance_local_cone r_step step hloc t w1 w2 q
      intro r hr
      apply hagree r
      have htri := chebyshevDist_triangle p q r
      have hmul : r_step * (t + 1) = r_step * t + r_step := by rw [Nat.mul_succ]
      omega

/-- **Relativistic Light-Cone Commutation Theorem (`light_cone_commutes`)**:
    Suppose:
    1. `step` has discrete Chebyshev locality radius `r_step`,
    2. active cells are partitioned into `A` and `B` (`step w p = w p` outside `A ∪ B`),
    3. `dist(A, B) > 2 * r_step * k` (`RegionsSeparated A B (2 * r_step * k)`).
    Then advancing `A` locally `k` ticks followed by advancing `B` locally `k` ticks
    (`asyncAdvance`) produces the **exact same `WorldState`** and **bit-identical
    FNV-1a `worldStateHash`** as `k` global lockstep ticks (`lockstepAdvance`)! -/
theorem light_cone_commutes (r_step k : Nat) (step : WorldState → CellCoord → Int)
    (world : WorldState) (A B : CellSet) (coords : List CellCoord)
    (hloc : LocalStepRadius r_step step)
    (hsep : RegionsSeparated A B (2 * r_step * k))
    (hquiet : ∀ (w : WorldState) (p : CellCoord), A p = false → B p = false → step w p = w p) :
    asyncAdvance step world A B k = lockstepAdvance step world k ∧
    worldStateHash coords (asyncAdvance step world A B k) =
      worldStateHash coords (lockstepAdvance step world k) := by
  have hdisj : ∀ p : CellCoord, A p = true → B p = false := by
    intro p hA
    cases hB : B p with
    | false => rfl
    | true =>
        have hlt := hsep p p hA hB
        rw [chebyshevDist_refl] at hlt
        omega
  have hdisjBA : ∀ p : CellCoord, B p = true → A p = false := by
    intro p hB
    cases hA : A p with
    | false => rfl
    | true =>
        have hlt := hsep p p hA hB
        rw [chebyshevDist_refl] at hlt
        omega
  -- Global lockstep never modifies cells outside `A ∪ B`.
  have hlock_out : ∀ (t : Nat) (p : CellCoord), A p = false → B p = false →
      lockstepAdvance step world t p = world p := by
    intro t p hA hB
    induction t with
    | zero => rfl
    | succ m ih =>
        simp only [lockstepAdvance, lockstepTick]
        rw [hquiet _ p hA hB, ih]
  -- Phase 1: `regionAdvance A step world t` matches `lockstepAdvance` on every cell
  -- with distance `> r_step * t` from `B` (and in particular on all of `A`!).
  have hA_eq : ∀ t : Nat, t ≤ k → ∀ p : CellCoord,
      (∀ b : CellCoord, B b = true → r_step * t < chebyshevDist p b) →
      regionAdvance A step world t p = lockstepAdvance step world t p := by
    intro t
    induction t with
    | zero => intro _ _ _; rfl
    | succ m ih =>
        intro hm p hfar
        simp only [regionAdvance, regionTick, lockstepAdvance, lockstepTick]
        cases hAp : A p with
        | true =>
            simp only [↓reduceIte]
            apply hloc
            intro q hdist
            apply ih (by omega) q
            intro b hB
            have hpb := hfar b hB
            have htri := chebyshevDist_triangle p q b
            have hmul : r_step * (m + 1) = r_step * m + r_step := Nat.mul_succ r_step m
            omega
        | false =>
            have hBp : B p = false := by
              cases hB : B p with
              | false => rfl
              | true =>
                  have := hfar p hB
                  rw [chebyshevDist_refl] at this; omega
            simp only [Bool.false_eq_true, ↓reduceIte]
            rw [hquiet _ p hAp hBp, regionAdvance_outside A step world p hAp m, hlock_out m p hAp hBp]
  -- Phase 2: starting from `wA := regionAdvance A step world k`, `regionAdvance B step wA t`
  -- matches `lockstepAdvance step world t` on every cell with distance `> r_step * t` from `A`!
  let wA := regionAdvance A step world k
  have hB_eq : ∀ t : Nat, t ≤ k → ∀ p : CellCoord,
      (∀ a : CellCoord, A a = true → r_step * t < chebyshevDist p a) →
      regionAdvance B step wA t p = lockstepAdvance step world t p := by
    intro t
    induction t with
    | zero =>
        intro _ p hfar
        simp only [regionAdvance, lockstepAdvance, wA]
        have hAp : A p = false := by
          cases hA : A p with
          | false => rfl
          | true =>
              have := hfar p hA
              rw [chebyshevDist_refl] at this; omega
        exact regionAdvance_outside A step world p hAp k
    | succ m ih =>
        intro hm p hfar
        simp only [regionAdvance, regionTick, lockstepAdvance, lockstepTick]
        cases hBp : B p with
        | true =>
            simp only [↓reduceIte]
            apply hloc
            intro q hdist
            apply ih (by omega) q
            intro a hA
            have hpa := hfar a hA
            have htri := chebyshevDist_triangle p q a
            have hmul : r_step * (m + 1) = r_step * m + r_step := Nat.mul_succ r_step m
            omega
        | false =>
            have hAp : A p = false := by
              cases hA : A p with
              | false => rfl
              | true =>
                  have := hfar p hA
                  rw [chebyshevDist_refl] at this; omega
            simp only [Bool.false_eq_true, ↓reduceIte]
            rw [hquiet _ p hAp hBp, regionAdvance_outside B step wA p hBp m]
            dsimp only [wA]
            rw [regionAdvance_outside A step world p hAp k, hlock_out m p hAp hBp]
  have hstate : asyncAdvance step world A B k = lockstepAdvance step world k := by
    have h2rk : r_step * k ≤ 2 * r_step * k := by
      rw [Nat.mul_assoc]; exact Nat.le_mul_of_pos_left _ (by decide)
    funext p
    unfold asyncAdvance
    cases hAp : A p with
    | true =>
        have hBp : B p = false := hdisj p hAp
        rw [regionAdvance_outside B step (regionAdvance A step world k) p hBp k]
        apply hA_eq k (Nat.le_refl k) p
        intro b hB
        have := hsep p b hAp hB
        omega
    | false =>
        cases hBp : B p with
        | true =>
            apply hB_eq k (Nat.le_refl k) p
            intro a hA
            have := hsep a p hA hBp
            rw [chebyshevDist_symm] at this
            omega
        | false =>
            rw [regionAdvance_outside B step (regionAdvance A step world k) p hBp k,
                regionAdvance_outside A step world p hAp k,
                hlock_out k p hAp hBp]
  exact ⟨hstate, congrArg (worldStateHash coords) hstate⟩

/-- **O(1) Sleeping Region Skip Theorem (`sleeping_region_o1_skip`)**:
    Suppose:
    1. `step` has locality radius `r_step`,
    2. sleeping region `R` has zero gradient at `world` (`∀ p, R p = true → step world p = world p`),
    3. `R` is separated from `Active` beyond the causal horizon (`dist(R, Active) > r_step * k`),
    4. cells outside `Active ∪ R` are quiescent (`step w p = w p`).
    Then skipping `R` completely (`regionAdvance Active step world k`) produces
    the **exact same `WorldState`** and **bit-identical `worldStateHash`** as
    `k` global lockstep ticks (`lockstepAdvance step world k`)! -/
theorem sleeping_region_o1_skip (r_step k : Nat) (step : WorldState → CellCoord → Int)
    (world : WorldState) (Active R : CellSet) (coords : List CellCoord)
    (hloc : LocalStepRadius r_step step)
    (hgrad : ∀ p : CellCoord, R p = true → step world p = world p)
    (hsep : RegionsSeparated R Active (r_step * k))
    (hquiet : ∀ (w : WorldState) (p : CellCoord), Active p = false → R p = false → step w p = w p) :
    regionAdvance Active step world k = lockstepAdvance step world k ∧
    worldStateHash coords (regionAdvance Active step world k) =
      worldStateHash coords (lockstepAdvance step world k) := by
  -- First prove by induction on `t ≤ k` that NO cell at distance `> r_step * t` from `Active`
  -- ever changes from `world` during global lockstep ticks `0..t`!
  have hfrozen : ∀ t : Nat, t ≤ k → ∀ p : CellCoord,
      (∀ a : CellCoord, Active a = true → r_step * t < chebyshevDist p a) →
      lockstepAdvance step world t p = world p := by
    intro t
    induction t with
    | zero => intro _ _ _; rfl
    | succ m ih =>
        intro hm p hfar
        simp only [lockstepAdvance, lockstepTick]
        have hAct : Active p = false := by
          cases hA : Active p with
          | false => rfl
          | true =>
              have := hfar p hA
              rw [chebyshevDist_refl] at this; omega
        cases hRp : R p with
        | false =>
            rw [hquiet _ p hAct hRp]
            exact ih (by omega) p (fun a hA => by
              have h1 := hfar a hA
              have h2 : r_step * (m + 1) = r_step * m + r_step := Nat.mul_succ r_step m
              omega)
        | true =>
            have hagree : ∀ q : CellCoord, chebyshevDist p q ≤ r_step →
                lockstepAdvance step world m q = world q := by
              intro q hdist
              apply ih (by omega) q
              intro a hA
              have hpa := hfar a hA
              have htri := chebyshevDist_triangle p q a
              have hmul : r_step * (m + 1) = r_step * m + r_step := Nat.mul_succ r_step m
              omega
            rw [hloc _ world p hagree, hgrad p hRp]
  -- Now prove by induction on `t ≤ k` that `regionAdvance Active step world t = lockstepAdvance step world t`!
  have hstep_eq : ∀ t : Nat, t ≤ k →
      regionAdvance Active step world t = lockstepAdvance step world t := by
    intro t
    induction t with
    | zero => intro _; rfl
    | succ m ih =>
        intro hm
        have hprev := ih (by omega)
        funext p
        simp only [regionAdvance, regionTick, lockstepAdvance, lockstepTick, hprev]
        cases hAp : Active p with
        | true => simp
        | false =>
            simp only [Bool.false_eq_true, ↓reduceIte]
            cases hRp : R p with
            | false =>
                rw [hquiet _ p hAp hRp]
            | true =>
                have hfar_p : ∀ a : CellCoord, Active a = true → r_step * (m + 1) < chebyshevDist p a := by
                  intro a hA
                  have := hsep p a hRp hA
                  have hle : r_step * (m + 1) ≤ r_step * k := Nat.mul_le_mul_left r_step hm
                  omega
                have hcur := hfrozen m (by omega) p (fun a hA => by
                  have h1 := hfar_p a hA
                  have h2 : r_step * (m + 1) = r_step * m + r_step := Nat.mul_succ r_step m
                  omega)
                have hnext := hfrozen (m + 1) hm p hfar_p
                simp only [lockstepAdvance, lockstepTick] at hnext
                rw [hcur, hnext]
  have hstate := hstep_eq k (Nat.le_refl k)
  exact ⟨hstate, congrArg (worldStateHash coords) hstate⟩

/-! ## 4. Decidable Finite Light-Cone Separation Certificate (`checkLightConeCert`) -/

/-- Decidable certificate validating an asynchronous two-region light-cone horizon `k`. -/
structure LightConeCert where
  cellsA : List CellCoord
  cellsB : List CellCoord
  r_step : Nat
  horizon : Nat
  deriving DecidableEq, Repr

/-- Membership predicate backed by a finite `List CellCoord`. -/
def memCellList (cs : List CellCoord) (p : CellCoord) : Bool :=
  cs.contains p

/-- Decidable O(|A|*|B|) kernel checker verifying `dist(A, B) > 2 * r_step * horizon`. -/
def checkLightConeCert (cert : LightConeCert) : Bool :=
  decide (0 < cert.horizon) &&
  cert.cellsA.all (fun a =>
    cert.cellsB.all (fun b =>
      decide (2 * cert.r_step * cert.horizon < chebyshevDist a b)))

theorem checkLightConeCert_sound (cert : LightConeCert)
    (h : checkLightConeCert cert = true) :
    RegionsSeparated (memCellList cert.cellsA) (memCellList cert.cellsB)
      (2 * cert.r_step * cert.horizon) := by
  unfold checkLightConeCert at h
  simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h
  intro a b hA hB
  have ha_mem : a ∈ cert.cellsA := by simpa [memCellList] using hA
  have hb_mem : b ∈ cert.cellsB := by simpa [memCellList] using hB
  exact h.2 a ha_mem b hb_mem

end WrelaSpec
