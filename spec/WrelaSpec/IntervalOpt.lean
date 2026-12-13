/-
  WrelaSpec/IntervalOpt.lean
  Phase 13 Certified Static Interval Analysis for Overflow-Free `i32` Lowering:
  - Flow-sensitive abstract interpretation over `CoreExpr` and `CoreStmt`
    tracking sound `[lo, hi]` signed 32-bit integer intervals for `i32` locals.
  - Certified `binopFitsI32`: proves when saturating `i32` `.add`, `.sub`, `.mul`
    cannot overflow `[-2^31, 2^31 - 1]`, allowing `compileDevLayout` (`optI32 = true`)
    to emit a single native `.i32Add` / `.i32Sub` / `.i32Mul` instead of the
    19-instruction `i64` widen + clamp + narrow sequence.
  - Heuristic loop-invariant synthesis guarded by a decidable kernel-proved
    invariant verifier (`vbSubset`).

  ZERO `sorry`, `admit`, `axiom`, `native_decide`, `Float`, `partial`, `unsafe`,
  `opaque`, `extern`.
-/
import WrelaSpec.MemoryLayout

namespace WrelaSpec

/-! ## 1. Signed `i32` Interval Environment (`VarBounds`) -/

def i32Lo : Int := -(2 ^ 31 : Int)
def i32Hi : Int := 2 ^ 31 - 1

/-- Flow-sensitive interval map assigning signed `[lo, hi]` bounds to `i32` variables. -/
abbrev VarBounds := List (String × Int × Int)

def vbLookup : VarBounds → String → Option (Int × Int)
  | [], _ => none
  | (k, b) :: rest, x => if k == x then some b else vbLookup rest x

def vbErase (vb : VarBounds) (x : String) : VarBounds :=
  vb.filter (fun p => !(p.1 == x))

def vbSet (vb : VarBounds) (x : String) (b : Option (Int × Int)) : VarBounds :=
  match b with
  | none => vbErase vb x
  | some iv => (x, iv) :: vbErase vb x

/-- Decidable soundness preorder: `vbSubset sub sup = true` implies every bound
    claimed in `sup` is entailed by a tighter or equal bound in `sub`. -/
def vbSubset (sub sup : VarBounds) : Bool :=
  sup.all (fun (x, lo2, hi2) =>
    match vbLookup sub x with
    | some (lo1, hi1) => decide (lo2 ≤ lo1 ∧ hi1 ≤ hi2)
    | none => false)

/-- Join (upper bound) of two interval environments, self-verified via `vbSubset`
    so soundness holds unconditionally without requiring key-uniqueness invariants. -/
def vbJoin (a b : VarBounds) : VarBounds :=
  let cand := a.filterMap (fun (x, _, _) =>
    match vbLookup a x, vbLookup b x with
    | some (lo1, hi1), some (lo2, hi2) => some (x, min lo1 lo2, max hi1 hi2)
    | _, _ => none)
  if vbSubset a cand && vbSubset b cand then cand else []

/-! ## 2. Semantic Invariant (`BoundsHold`) & Core Lemmas -/

/-- Runtime invariant: every `(x, lo, hi)` in `vb` corresponds to an `i32`
    variable in `env` whose signed value lies in `[lo, hi]`. -/
def BoundsHold (scope : Scope) (env : Env) (vb : VarBounds) : Prop :=
  ∀ (x : String) (lo hi : Int),
    vbLookup vb x = some (lo, hi) →
    scopeTy scope x = some .i32 ∧
    ∃ b : BitVec 128,
      envLookup env x = some (.scalar b) ∧
      checkTy (.scalar b) .i32 = true ∧
      lo ≤ Val.toIntOf .i32 b ∧ Val.toIntOf .i32 b ≤ hi

/-- Runtime environment well-typedness matching `LocalsMatch` in `CompileDevSound`. -/
def EnvTyped (scope : Scope) (env : Env) : Prop :=
  ∀ (x : String) (ty : Ty),
    scopeTy scope x = some ty →
    ∃ v, envLookup env x = some v ∧ checkTy v ty = true

theorem boundsHold_nil (scope : Scope) (env : Env) :
    BoundsHold scope env [] := by
  intro _ _ _ h; simp [vbLookup] at h

theorem vbLookup_erase_eq : ∀ (vb : VarBounds) (x : String),
    vbLookup (vbErase vb x) x = none
  | [], _ => rfl
  | (k, b) :: rest, x => by
      unfold vbErase
      by_cases h : k == x
      · simp [h, List.filter]; exact vbLookup_erase_eq rest x
      · have hne : (k == x) = false := by cases hk : (k == x) <;> simp_all
        simp [hne, List.filter, vbLookup]; exact vbLookup_erase_eq rest x

theorem vbLookup_erase_ne : ∀ (vb : VarBounds) (x y : String),
    x ≠ y → vbLookup (vbErase vb x) y = vbLookup vb y
  | [], _, _, _ => rfl
  | (k, b) :: rest, x, y, hne => by
      unfold vbErase
      by_cases hkx : k == x
      · have hk : k = x := beq_iff_eq.mp hkx
        subst hk
        have hky : (k == y) = false := beq_false_of_ne hne
        simp [List.filter, vbLookup, hky]
        exact vbLookup_erase_ne rest k y hne
      · have hkx' : (k == x) = false := by cases hb : (k == x) <;> simp_all
        simp only [List.filter, hkx', Bool.not_false, vbLookup]
        by_cases hky : k == y
        · simp [hky]
        · have hky' : (k == y) = false := by cases hb : (k == y) <;> simp_all
          simp [hky']
          exact vbLookup_erase_ne rest x y hne

theorem vbLookup_mem : ∀ (vb : VarBounds) (x : String) (iv : Int × Int),
    vbLookup vb x = some iv → (x, iv) ∈ vb
  | [], _, _, h => by simp [vbLookup] at h
  | (k, b) :: rest, x, iv, h => by
      simp only [vbLookup] at h
      by_cases hk : k == x
      · have heq : k = x := beq_iff_eq.mp hk
        simp only [hk, ↓reduceIte, Option.some.injEq] at h
        subst heq; subst h
        exact List.mem_cons_self
      · have hk' : (k == x) = false := by cases hb : (k == x) <;> simp_all
        simp only [hk', Bool.false_eq_true, ↓reduceIte] at h
        exact List.mem_cons_of_mem _ (vbLookup_mem rest x iv h)

theorem boundsHold_of_vbSubset {scope : Scope} {env : Env} {sub sup : VarBounds}
    (hsub : vbSubset sub sup = true) (hh : BoundsHold scope env sub) :
    BoundsHold scope env sup := by
  intro x lo2 hi2 hlu
  have hmem := vbLookup_mem sup x (lo2, hi2) hlu
  unfold vbSubset at hsub
  have hall := List.all_eq_true.mp hsub (x, lo2, hi2) hmem
  cases h1 : vbLookup sub x with
  | none => simp [h1] at hall
  | some iv1 =>
      rcases iv1 with ⟨lo1, hi1⟩
      simp only [h1, decide_eq_true_eq] at hall
      obtain ⟨hty, b, helu, hct, hlo, hhi⟩ := hh x lo1 hi1 h1
      exact ⟨hty, b, helu, hct, by omega, by omega⟩

theorem boundsHold_erase {scope : Scope} {env : Env} {vb : VarBounds}
    (hh : BoundsHold scope env vb) (x : String) (v : Val) :
    BoundsHold scope (envSet env x v) (vbErase vb x) := by
  intro y lo hi hlu
  by_cases hxy : x = y
  · subst hxy; rw [vbLookup_erase_eq] at hlu; cases hlu
  · rw [vbLookup_erase_ne vb x y hxy] at hlu
    obtain ⟨hty, b, helu, hct, hlo, hhi⟩ := hh y lo hi hlu
    have hbeq : (x == y) = false := beq_false_of_ne hxy
    refine ⟨hty, b, ?_, hct, hlo, hhi⟩
    simpa [envLookup, envSet, hbeq] using helu

theorem boundsHold_set_some {scope : Scope} {env : Env} {vb : VarBounds}
    (hh : BoundsHold scope env vb) (x : String) (b : BitVec 128) (lo hi : Int)
    (hty : scopeTy scope x = some .i32)
    (hct : checkTy (.scalar b) .i32 = true)
    (hlo : lo ≤ Val.toIntOf .i32 b) (hhi : Val.toIntOf .i32 b ≤ hi) :
    BoundsHold scope (envSet env x (.scalar b)) (vbSet vb x (some (lo, hi))) := by
  intro y lo' hi' hlu
  simp only [vbSet, vbLookup] at hlu
  by_cases hxy : x == y
  · have heq : x = y := beq_iff_eq.mp hxy
    subst heq
    simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hlu
    obtain ⟨rfl, rfl⟩ := hlu
    exact ⟨hty, b, by simp [envLookup, envSet], hct, hlo, hhi⟩
  · have hne : x ≠ y := fun h => hxy (beq_iff_eq.mpr h)
    have hxy' : (x == y) = false := beq_false_of_ne hne
    simp only [hxy', Bool.false_eq_true, ↓reduceIte] at hlu
    exact boundsHold_erase hh x (.scalar b) y lo' hi' hlu

theorem boundsHold_set_none {scope : Scope} {env : Env} {vb : VarBounds}
    (hh : BoundsHold scope env vb) (x : String) (v : Val) :
    BoundsHold scope (envSet env x v) (vbSet vb x none) :=
  boundsHold_erase hh x v

theorem boundsHold_join_left {scope : Scope} {env : Env} {a b : VarBounds}
    (hh : BoundsHold scope env a) :
    BoundsHold scope env (vbJoin a b) := by
  unfold vbJoin
  dsimp only
  split
  · rename_i hc
    simp only [Bool.and_eq_true] at hc
    exact boundsHold_of_vbSubset hc.1 hh
  · exact boundsHold_nil scope env

theorem boundsHold_join_right {scope : Scope} {env : Env} {a b : VarBounds}
    (hh : BoundsHold scope env b) :
    BoundsHold scope env (vbJoin a b) := by
  unfold vbJoin
  dsimp only
  split
  · rename_i hc
    simp only [Bool.and_eq_true] at hc
    exact boundsHold_of_vbSubset hc.2 hh
  · exact boundsHold_nil scope env

/-! ## 3. Arithmetic Helpers for `Val.toIntOf .i32` & `clampPack` -/

theorem toIntOf_i32_def (b : BitVec 128) :
    Val.toIntOf .i32 b =
      if (b.toNat % 2 ^ 32) < 2 ^ 31 then ((b.toNat % 2 ^ 32 : Nat) : Int)
      else ((b.toNat % 2 ^ 32 : Nat) : Int) - (2 ^ 32 : Int) := by
  have hlt128 : b.toNat % 2 ^ 32 < 2 ^ 128 := by
    have := Nat.mod_lt b.toNat (show 0 < 2 ^ 32 by decide); omega
  simp only [Val.toIntOf, Ty.scalarWidth, Ty.isSigned, Val.toSigned, Val.maskToWidth,
    BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt128, show (32 : Nat) ≠ 0 by decide, ↓reduceIte]

theorem toIntOf_i32_bounds (b : BitVec 128) :
    i32Lo ≤ Val.toIntOf .i32 b ∧ Val.toIntOf .i32 b ≤ i32Hi := by
  rw [toIntOf_i32_def]
  have hlt := Nat.mod_lt b.toNat (show 0 < 2 ^ 32 by decide)
  unfold i32Lo i32Hi
  split <;> omega

theorem toIntOf_i32_clampPack (x : Int) :
    Val.toIntOf .i32 (BitVec.ofNat 128 (clampPack 32 true x).toNat) = max i32Lo (min i32Hi x) := by
  rw [toIntOf_i32_def]
  simp only [clampPack, i32Lo, i32Hi, show (32 : Nat) ≠ 0 by decide, ↓reduceIte]
  have hcl : -(2 ^ 31 : Int) ≤ max (-(2 ^ 31 : Int)) (min (2 ^ 31 - 1) x) ∧
      max (-(2 ^ 31 : Int)) (min (2 ^ 31 - 1) x) ≤ 2 ^ 31 - 1 := by omega
  generalize max (-(2 ^ 31 : Int)) (min (2 ^ 31 - 1) x) = c at hcl ⊢
  have hlt128 : (BitVec.ofInt 32 c).toNat < 2 ^ 128 := by
    have := (BitVec.ofInt 32 c).isLt; omega
  have hlt32 : (BitVec.ofInt 32 c).toNat < 2 ^ 32 := (BitVec.ofInt 32 c).isLt
  simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt128, Nat.mod_eq_of_lt hlt32,
    BitVec.toNat_ofInt]
  by_cases hneg : c < 0
  · have hmod : c % ((2 ^ 32 : Nat) : Int) = c + 2 ^ 32 := by
      have h := Int.emod_eq_of_lt (a := c + 2 ^ 32) (b := 2 ^ 32) (by omega) (by omega)
      rw [Int.add_emod_right] at h; exact h
    rw [hmod]
    have hlt32' : (c + (2 ^ 32 : Int)).toNat < 2 ^ 32 := by omega
    have hlt128' : (c + (2 ^ 32 : Int)).toNat < 2 ^ 128 := by omega
    have hge31 : ¬((c + (2 ^ 32 : Int)).toNat < 2 ^ 31) := by omega
    simp only [Nat.mod_eq_of_lt hlt128', Nat.mod_eq_of_lt hlt32', hge31, ↓reduceIte]; omega
  · have hmod : c % ((2 ^ 32 : Nat) : Int) = c := Int.emod_eq_of_lt (by omega) (by omega)
    rw [hmod]
    have hlt32' : c.toNat < 2 ^ 32 := by omega
    have hlt128' : c.toNat < 2 ^ 128 := by omega
    have hlt31 : c.toNat < 2 ^ 31 := by omega
    simp only [Nat.mod_eq_of_lt hlt128', Nat.mod_eq_of_lt hlt32', hlt31, ↓reduceIte]; omega

theorem satAdd_i32_eq (a b : BitVec 128) :
    satAdd .i32 a b = BitVec.ofNat 128 (clampPack 32 true (Val.toIntOf .i32 a + Val.toIntOf .i32 b)).toNat := rfl

theorem satSub_i32_eq (a b : BitVec 128) :
    satSub .i32 a b = BitVec.ofNat 128 (clampPack 32 true (Val.toIntOf .i32 a - Val.toIntOf .i32 b)).toNat := rfl

theorem fixMul_i32_eq (a b : BitVec 128) :
    fixMul .i32 a b = BitVec.ofNat 128 (clampPack 32 true (Val.toIntOf .i32 a * Val.toIntOf .i32 b)).toNat := by
  change BitVec.ofNat 128 (clampPack 32 true ((Val.toIntOf .i32 a * Val.toIntOf .i32 b) / 1)).toNat = _
  rw [Int.ediv_one]

private theorem checkTy_scalar_lt_iopt (b : BitVec 128) (ty : Ty) (hs : ty.isScalar = true)
    (h : checkTy (.scalar b) ty = true) : b.toNat < 2 ^ ty.scalarWidth := by
  have hw : ty.scalarWidth ≤ 64 := by
    cases ty <;> first | (simp [Ty.isScalar] at hs; done) | (simp [Ty.scalarWidth])
  have heq : (Val.maskToWidth ty.scalarWidth b).toNat = b.toNat := by
    have h' : (!(ty.scalarWidth == 0) && ((Val.maskToWidth ty.scalarWidth b).toNat == b.toNat)) = true := h
    exact beq_iff_eq.mp (Bool.and_eq_true_iff.mp h').2
  rw [← heq]
  simp only [Val.maskToWidth, BitVec.toNat_ofNat]
  have h1 : b.toNat % 2 ^ ty.scalarWidth < 2 ^ ty.scalarWidth := Nat.mod_lt _ (Nat.two_pow_pos _)
  have h2 : 2 ^ ty.scalarWidth ≤ 2 ^ 128 := Nat.pow_le_pow_right (by decide) (by omega)
  rw [Nat.mod_eq_of_lt (by omega)]
  exact h1

def clampI32Int (x : Int) : Int := max i32Lo (min i32Hi x)

theorem clampI32Int_mono {x y : Int} (h : x ≤ y) : clampI32Int x ≤ clampI32Int y := by
  unfold clampI32Int i32Lo i32Hi; omega

theorem mul_interval_bounds (x y lo1 hi1 lo2 hi2 : Int)
    (hx1 : lo1 ≤ x) (hx2 : x ≤ hi1) (hy1 : lo2 ≤ y) (hy2 : y ≤ hi2) :
    min (min (lo1 * lo2) (lo1 * hi2)) (min (hi1 * lo2) (hi1 * hi2)) ≤ x * y ∧
    x * y ≤ max (max (lo1 * lo2) (lo1 * hi2)) (max (hi1 * lo2) (hi1 * hi2)) := by
  have hmul_le : ∀ (a b c : Int), 0 ≤ c → a ≤ b → a * c ≤ b * c := fun a b c hc hab => by
    have : 0 ≤ (b - a) * c := Int.mul_nonneg (by omega) hc
    rw [Int.sub_mul] at this; omega
  have hmul_le_neg : ∀ (a b c : Int), c ≤ 0 → a ≤ b → b * c ≤ a * c := fun a b c hc hab => by
    have : 0 ≤ (b - a) * (-c) := Int.mul_nonneg (by omega) (by omega)
    rw [Int.sub_mul, Int.mul_neg, Int.mul_neg] at this; omega
  have hstep1 : min (lo1 * y) (hi1 * y) ≤ x * y ∧ x * y ≤ max (lo1 * y) (hi1 * y) := by
    by_cases hy : 0 ≤ y
    · have h1 := hmul_le lo1 x y hy hx1
      have h2 := hmul_le x hi1 y hy hx2
      omega
    · have h1 := hmul_le_neg lo1 x y (by omega) hx1
      have h2 := hmul_le_neg x hi1 y (by omega) hx2
      omega
  have hstep2 : ∀ (k : Int),
      min (k * lo2) (k * hi2) ≤ k * y ∧ k * y ≤ max (k * lo2) (k * hi2) := by
    intro k
    by_cases hk : 0 ≤ k
    · have h1 := hmul_le lo2 y k hk hy1
      have h2 := hmul_le y hi2 k hk hy2
      rw [Int.mul_comm lo2 k, Int.mul_comm y k] at h1
      rw [Int.mul_comm y k, Int.mul_comm hi2 k] at h2
      omega
    · have h1 := hmul_le_neg lo2 y k (by omega) hy1
      have h2 := hmul_le_neg y hi2 k (by omega) hy2
      rw [Int.mul_comm lo2 k, Int.mul_comm y k] at h1
      rw [Int.mul_comm y k, Int.mul_comm hi2 k] at h2
      omega
  have hlo := hstep2 lo1
  have hhi := hstep2 hi1
  omega

theorem toIntOf_i32_band_right (a b : BitVec 128) (hge : 0 ≤ Val.toIntOf .i32 b) :
    0 ≤ Val.toIntOf .i32 (Val.maskToWidth 32 (a &&& b)) ∧
    Val.toIntOf .i32 (Val.maskToWidth 32 (a &&& b)) ≤ Val.toIntOf .i32 b := by
  simp only [toIntOf_i32_def] at hge ⊢
  have hblt : b.toNat % 2 ^ 32 < 2 ^ 31 := by
    split at hge
    · assumption
    · omega
  simp only [hblt, ↓reduceIte]
  have hle : (Val.maskToWidth 32 (a &&& b)).toNat % 2 ^ 32 ≤ b.toNat % 2 ^ 32 := by
    simp only [Val.maskToWidth, BitVec.toNat_ofNat, BitVec.toNat_and]
    have hlt128 : (a.toNat &&& b.toNat) % 2 ^ 32 < 2 ^ 128 := by
      have := Nat.mod_lt (a.toNat &&& b.toNat) (show 0 < 2 ^ 32 by decide); omega
    rw [Nat.mod_eq_of_lt hlt128, Nat.mod_mod]
    have hmod_and : (a.toNat &&& b.toNat) % 2 ^ 32 = (a.toNat % 2 ^ 32) &&& (b.toNat % 2 ^ 32) := by
      apply Nat.eq_of_testBit_eq
      intro i
      simp only [Nat.testBit_mod_two_pow, Nat.testBit_and]
      cases decide (i < 32) <;> cases a.toNat.testBit i <;> cases b.toNat.testBit i <;> rfl
    rw [hmod_and]
    exact Nat.and_le_right
  have hlt31 : (Val.maskToWidth 32 (a &&& b)).toNat % 2 ^ 32 < 2 ^ 31 := by omega
  simp only [hlt31, ↓reduceIte]
  omega

theorem toIntOf_i32_band_left (a b : BitVec 128) (hge : 0 ≤ Val.toIntOf .i32 a) :
    0 ≤ Val.toIntOf .i32 (Val.maskToWidth 32 (a &&& b)) ∧
    Val.toIntOf .i32 (Val.maskToWidth 32 (a &&& b)) ≤ Val.toIntOf .i32 a := by
  have hcomm : a &&& b = b &&& a := BitVec.and_comm a b
  rw [hcomm]
  exact toIntOf_i32_band_right b a hge

theorem toIntOf_i32_shr_nonneg (a : BitVec 128) (s : Nat) (hge : 0 ≤ Val.toIntOf .i32 a) :
    0 ≤ Val.toIntOf .i32 (BitVec.ofNat 128 (clampPack 32 true (Val.toIntOf .i32 a >>> s)).toNat) ∧
    Val.toIntOf .i32 (BitVec.ofNat 128 (clampPack 32 true (Val.toIntOf .i32 a >>> s)).toNat) ≤
      Val.toIntOf .i32 a := by
  have hb := toIntOf_i32_bounds a
  have hnat : Val.toIntOf .i32 a = ((Val.toIntOf .i32 a).toNat : Int) := by omega
  have hsr : Val.toIntOf .i32 a >>> s = (((Val.toIntOf .i32 a).toNat >>> s : Nat) : Int) := by
    conv => lhs; rw [hnat]
    rfl
  have hle : (Val.toIntOf .i32 a).toNat >>> s ≤ (Val.toIntOf .i32 a).toNat := by
    rw [Nat.shiftRight_eq_div_pow]
    exact Nat.div_le_self _ _
  have hsr_ge : (0 : Int) ≤ (((Val.toIntOf .i32 a).toNat >>> s : Nat) : Int) := Int.natCast_nonneg _
  have hsr_le : (((Val.toIntOf .i32 a).toNat >>> s : Nat) : Int) ≤ Val.toIntOf .i32 a := by omega
  rw [toIntOf_i32_clampPack, hsr]
  unfold i32Lo i32Hi at hb ⊢
  omega

theorem toIntOf_i32_shr31 (a : BitVec 128) :
    (-1 : Int) ≤ Val.toIntOf .i32 (BitVec.ofNat 128 (clampPack 32 true (Val.toIntOf .i32 a >>> (31 : Nat))).toNat) ∧
    Val.toIntOf .i32 (BitVec.ofNat 128 (clampPack 32 true (Val.toIntOf .i32 a >>> (31 : Nat))).toNat) ≤ 0 := by
  have hb := toIntOf_i32_bounds a
  rw [toIntOf_i32_clampPack, Int.shiftRight_eq_div_pow]
  unfold i32Lo i32Hi at hb ⊢
  have hdiv : (-1 : Int) ≤ Val.toIntOf .i32 a / (2 ^ 31 : Int) ∧
      Val.toIntOf .i32 a / (2 ^ 31 : Int) ≤ 0 := by omega
  omega

theorem bytesOf128_getD_lt_256 (v : BitVec 128) (i : Nat) :
    (bytesOf128 v).getD i 0 < 256 := by
  have hall : ∀ (len n : Nat), ∀ x ∈ encodeLE len n, x < 256 := by
    intro len
    induction len with
    | zero => intro _ _ hx; simp [encodeLE] at hx
    | succ k ih =>
        intro n x hx
        simp only [encodeLE, List.mem_cons] at hx
        rcases hx with rfl | htl
        · exact Nat.mod_lt n (by decide)
        · exact ih (n / 256) x htl
  unfold bytesOf128
  by_cases hi : i < (encodeLE 16 v.toNat).length
  · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi, Option.getD_some]
    exact hall 16 v.toNat _ (List.getElem_mem hi)
  · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none (by omega), Option.getD_none]
    decide

theorem lanes16Of128_getD_lt_65536 (v : BitVec 128) (i : Nat) :
    (lanes16Of128 v).getD i 0 < 65536 := by
  unfold lanes16Of128
  by_cases hi : i < ((List.range 8).map (fun j => (v.toNat / 65536 ^ j) % 65536)).length
  · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi, Option.getD_some]
    simp only [List.getElem_map]
    exact Nat.mod_lt _ (by decide)
  · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none (by omega), Option.getD_none]
    decide

/-! ## 4. Expression Interval Analysis (`exprInterval` & `binopFitsI32`) -/

/-- Sound static interval analysis for `i32` expressions.
    Returns `some (lo, hi)` only when `e` is guaranteed to evaluate to an `i32`
    value in `[lo, hi]`. -/
def exprInterval (scope : Scope) (vb : VarBounds) : CoreExpr → Option (Int × Int)
  | .lit .i32 v =>
      let n := Val.toIntOf .i32 (Val.maskToWidth 32 v)
      some (n, n)
  | .var x =>
      if scopeTy scope x == some .i32 then vbLookup vb x else none
  | .binop .i32 op a b =>
      match op with
      | .band =>
          match exprInterval scope vb b with
          | some (lo2, hi2) =>
              if 0 ≤ lo2 then some (0, hi2)
              else
                match exprInterval scope vb a with
                | some (lo1, hi1) => if 0 ≤ lo1 then some (0, hi1) else none
                | none => none
          | none =>
              match exprInterval scope vb a with
              | some (lo1, hi1) => if 0 ≤ lo1 then some (0, hi1) else none
              | none => none
      | .add =>
          match exprInterval scope vb a, exprInterval scope vb b with
          | some (lo1, hi1), some (lo2, hi2) =>
              some (clampI32Int (lo1 + lo2), clampI32Int (hi1 + hi2))
          | _, _ => none
      | .sub =>
          match exprInterval scope vb a, exprInterval scope vb b with
          | some (lo1, hi1), some (lo2, hi2) =>
              some (clampI32Int (lo1 - hi2), clampI32Int (hi1 - lo2))
          | _, _ => none
      | .mul =>
          match exprInterval scope vb a, exprInterval scope vb b with
          | some (lo1, hi1), some (lo2, hi2) =>
              let p1 := lo1 * lo2
              let p2 := lo1 * hi2
              let p3 := hi1 * lo2
              let p4 := hi1 * hi2
              some (clampI32Int (min (min p1 p2) (min p3 p4)),
                    clampI32Int (max (max p1 p2) (max p3 p4)))
          | _, _ => none
      | .shr =>
          match b with
          | .lit .i32 sv =>
              if sv.toNat % 32 == 31 then some (-1, 0)
              else
                match exprInterval scope vb a with
                | some (lo1, hi1) => if 0 ≤ lo1 then some (0, hi1) else none
                | none => none
          | _ =>
              match exprInterval scope vb a with
              | some (lo1, hi1) => if 0 ≤ lo1 then some (0, hi1) else none
              | none => none
      | _ => none
  | .unop .i32 .neg a =>
      match exprInterval scope vb a with
      | some (lo1, hi1) => some (clampI32Int (-hi1), clampI32Int (-lo1))
      | none => none
  | .castE .i32 a =>
      match a with
      | .lit ty v =>
          if ty.isScalar || ty == .v128 then
            let n := Val.toIntOf .i32 (Val.maskToWidth 32 (Val.maskToWidth ty.scalarWidth v))
            some (n, n)
          else none
      | .laneE (.extract8 _) _ _ => some (0, 255)
      | .laneE (.extract16 _) _ _ => some (0, 65535)
      | .var x =>
          match scopeTy scope x with
          | some .u8 | some .i8 => some (0, 255)
          | some .u16 | some .i16 | some .fix16 | some .q15 | some .q12 | some .bam16 =>
              some (0, 65535)
          | _ => none
      | _ => none
  | _ => none

/-- Decidable certificate that `a op b` (at type `i32`) cannot overflow signed
    32-bit range `[-2^31, 2^31 - 1]`. -/
def binopFitsI32 (scope : Scope) (vb : VarBounds) (op : BinOp) (a b : CoreExpr) : Bool :=
  match op, exprInterval scope vb a, exprInterval scope vb b with
  | .add, some (lo1, hi1), some (lo2, hi2) =>
      decide (i32Lo ≤ lo1 + lo2 ∧ hi1 + hi2 ≤ i32Hi)
  | .sub, some (lo1, hi1), some (lo2, hi2) =>
      decide (i32Lo ≤ lo1 - hi2 ∧ hi1 - lo2 ≤ i32Hi)
  | .mul, some (lo1, hi1), some (lo2, hi2) =>
      let p1 := lo1 * lo2
      let p2 := lo1 * hi2
      let p3 := hi1 * lo2
      let p4 := hi1 * hi2
      decide (i32Lo ≤ min (min p1 p2) (min p3 p4) ∧
              max (max p1 p2) (max p3 p4) ≤ i32Hi)
  | _, _, _ => false

theorem exprInterval_sound (scope : Scope) (kind : FnKind) (slices : List SliceRef)
    (env : Env) (mem : Mem) (vb : VarBounds)
    (htyp : EnvTyped scope env) (hh : BoundsHold scope env vb) :
    ∀ (e : CoreExpr) (lo hi : Int) (v : Val) (c : CovMask),
      exprInterval scope vb e = some (lo, hi) →
      evalExpr kind slices env mem e = some (v, c) →
      ∃ b : BitVec 128, v = .scalar b ∧ lo ≤ Val.toIntOf .i32 b ∧ Val.toIntOf .i32 b ≤ hi
  | .lit ty val, lo, hi, v, c, hiv, hev => by
      cases ty <;> try (simp [exprInterval] at hiv; done)
      simp only [exprInterval, Option.some.injEq, Prod.mk.injEq] at hiv
      obtain ⟨rfl, rfl⟩ := hiv
      have hof : Val.ofTy .i32 val = some (.scalar (Val.maskToWidth 32 val)) := rfl
      simp only [evalExpr, hof, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev
      obtain ⟨rfl, _⟩ := hev
      exact ⟨Val.maskToWidth 32 val, rfl, Int.le_refl _, Int.le_refl _⟩
  | .var x, lo, hi, v, c, hiv, hev => by
      simp only [exprInterval] at hiv
      by_cases hty : scopeTy scope x == some .i32
      · simp only [hty, ↓reduceIte] at hiv
        obtain ⟨_, b, hlu, _, hlo, hhi⟩ := hh x lo hi hiv
        simp only [evalExpr, hlu, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev
        obtain ⟨rfl, _⟩ := hev
        exact ⟨b, rfl, hlo, hhi⟩
      · simp [hty] at hiv
  | .binop ty op a b, lo, hi, v, c, hiv, hev => by
      have iha := exprInterval_sound scope kind slices env mem vb htyp hh a
      have ihb := exprInterval_sound scope kind slices env mem vb htyp hh b
      cases ty <;> try (simp [exprInterval] at hiv; done)
      simp only [exprInterval] at hiv
      simp only [evalExpr] at hev
      cases hea : evalExpr kind slices env mem a with
      | none => simp [hea] at hev
      | some ra =>
          rcases ra with ⟨va, ca⟩
          simp only [hea] at hev
          cases heb : evalExpr kind slices env mem b with
          | none => simp [heb] at hev
          | some rb =>
              rcases rb with ⟨vb', cb⟩
              simp only [heb] at hev
              cases hsa : scalarOf va with
              | none => simp [hsa] at hev
              | some ba =>
                  cases hsb : scalarOf vb' with
                  | none => simp [hsa, hsb] at hev
                  | some bb =>
                      simp only [hsa, hsb, Option.some.injEq, Prod.mk.injEq] at hev
                      obtain ⟨rfl, _⟩ := hev
                      cases op with
                      | band =>
                          simp only [evalBinop, Ty.scalarWidth]
                          cases h2 : exprInterval scope vb b with
                          | some iv2 =>
                              rcases iv2 with ⟨lo2, hi2⟩
                              simp only [h2] at hiv
                              by_cases hge2 : 0 ≤ lo2
                              · simp only [hge2, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hiv
                                obtain ⟨rfl, rfl⟩ := hiv
                                obtain ⟨bb', hvb', hlo2, hhi2⟩ := ihb lo2 hi2 vb' cb h2 heb
                                subst hvb'; simp only [scalarOf, Option.some.injEq] at hsb; subst hsb
                                have hbr := toIntOf_i32_band_right ba bb' (by omega)
                                exact ⟨_, rfl, hbr.1, by omega⟩
                              · simp only [hge2, ↓reduceIte] at hiv
                                cases h1 : exprInterval scope vb a with
                                | none => simp [h1] at hiv
                                | some iv1 =>
                                    rcases iv1 with ⟨lo1, hi1⟩
                                    simp only [h1] at hiv
                                    by_cases hge1 : 0 ≤ lo1
                                    · simp only [hge1, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hiv
                                      obtain ⟨rfl, rfl⟩ := hiv
                                      obtain ⟨ba', hva', hlo1, hhi1⟩ := iha lo1 hi1 va ca h1 hea
                                      subst hva'; simp only [scalarOf, Option.some.injEq] at hsa; subst hsa
                                      have hbl := toIntOf_i32_band_left ba' bb (by omega)
                                      exact ⟨_, rfl, hbl.1, by omega⟩
                                    · simp [hge1] at hiv
                          | none =>
                              simp only [h2] at hiv
                              cases h1 : exprInterval scope vb a with
                              | none => simp [h1] at hiv
                              | some iv1 =>
                                  rcases iv1 with ⟨lo1, hi1⟩
                                  simp only [h1] at hiv
                                  by_cases hge1 : 0 ≤ lo1
                                  · simp only [hge1, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hiv
                                    obtain ⟨rfl, rfl⟩ := hiv
                                    obtain ⟨ba', hva', hlo1, hhi1⟩ := iha lo1 hi1 va ca h1 hea
                                    subst hva'; simp only [scalarOf, Option.some.injEq] at hsa; subst hsa
                                    have hbl := toIntOf_i32_band_left ba' bb (by omega)
                                    exact ⟨_, rfl, hbl.1, by omega⟩
                                  · simp [hge1] at hiv
                      | add =>
                          cases h1 : exprInterval scope vb a with
                          | none => simp [h1] at hiv
                          | some iv1 =>
                              rcases iv1 with ⟨lo1, hi1⟩
                              cases h2 : exprInterval scope vb b with
                              | none => simp [h1, h2] at hiv
                              | some iv2 =>
                                  rcases iv2 with ⟨lo2, hi2⟩
                                  simp only [h1, h2, Option.some.injEq, Prod.mk.injEq] at hiv
                                  obtain ⟨rfl, rfl⟩ := hiv
                                  obtain ⟨ba', hva', hlo1, hhi1⟩ := iha lo1 hi1 va ca h1 hea
                                  obtain ⟨bb', hvb', hlo2, hhi2⟩ := ihb lo2 hi2 vb' cb h2 heb
                                  subst hva'; subst hvb'
                                  simp only [scalarOf, Option.some.injEq] at hsa hsb
                                  subst hsa; subst hsb
                                  have hcp := toIntOf_i32_clampPack (Val.toIntOf .i32 ba' + Val.toIntOf .i32 bb')
                                  refine ⟨_, rfl, ?_, ?_⟩
                                  · simp only [evalBinop, satAdd_i32_eq, hcp]; exact clampI32Int_mono (by omega)
                                  · simp only [evalBinop, satAdd_i32_eq, hcp]; exact clampI32Int_mono (by omega)
                      | sub =>
                          cases h1 : exprInterval scope vb a with
                          | none => simp [h1] at hiv
                          | some iv1 =>
                              rcases iv1 with ⟨lo1, hi1⟩
                              cases h2 : exprInterval scope vb b with
                              | none => simp [h1, h2] at hiv
                              | some iv2 =>
                                  rcases iv2 with ⟨lo2, hi2⟩
                                  simp only [h1, h2, Option.some.injEq, Prod.mk.injEq] at hiv
                                  obtain ⟨rfl, rfl⟩ := hiv
                                  obtain ⟨ba', hva', hlo1, hhi1⟩ := iha lo1 hi1 va ca h1 hea
                                  obtain ⟨bb', hvb', hlo2, hhi2⟩ := ihb lo2 hi2 vb' cb h2 heb
                                  subst hva'; subst hvb'
                                  simp only [scalarOf, Option.some.injEq] at hsa hsb
                                  subst hsa; subst hsb
                                  have hcp := toIntOf_i32_clampPack (Val.toIntOf .i32 ba' - Val.toIntOf .i32 bb')
                                  refine ⟨_, rfl, ?_, ?_⟩
                                  · simp only [evalBinop, satSub_i32_eq, hcp]; exact clampI32Int_mono (by omega)
                                  · simp only [evalBinop, satSub_i32_eq, hcp]; exact clampI32Int_mono (by omega)
                      | mul =>
                          cases h1 : exprInterval scope vb a with
                          | none => simp [h1] at hiv
                          | some iv1 =>
                              rcases iv1 with ⟨lo1, hi1⟩
                              cases h2 : exprInterval scope vb b with
                              | none => simp [h1, h2] at hiv
                              | some iv2 =>
                                  rcases iv2 with ⟨lo2, hi2⟩
                                  simp only [h1, h2, Option.some.injEq, Prod.mk.injEq] at hiv
                                  obtain ⟨rfl, rfl⟩ := hiv
                                  obtain ⟨ba', hva', hlo1, hhi1⟩ := iha lo1 hi1 va ca h1 hea
                                  obtain ⟨bb', hvb', hlo2, hhi2⟩ := ihb lo2 hi2 vb' cb h2 heb
                                  subst hva'; subst hvb'
                                  simp only [scalarOf, Option.some.injEq] at hsa hsb
                                  subst hsa; subst hsb
                                  have hmb := mul_interval_bounds (Val.toIntOf .i32 ba') (Val.toIntOf .i32 bb')
                                    lo1 hi1 lo2 hi2 hlo1 hhi1 hlo2 hhi2
                                  have hcp := toIntOf_i32_clampPack (Val.toIntOf .i32 ba' * Val.toIntOf .i32 bb')
                                  refine ⟨_, rfl, ?_, ?_⟩
                                  · simp only [evalBinop, fixMul_i32_eq, hcp]; exact clampI32Int_mono (by omega)
                                  · simp only [evalBinop, fixMul_i32_eq, hcp]; exact clampI32Int_mono (by omega)
                      | shr =>
                          have handleNonneg :
                              (match exprInterval scope vb a with
                               | some (lo1, hi1) => if 0 ≤ lo1 then some (0, hi1) else none
                               | none => none) = some (lo, hi) →
                              ∃ b, Val.scalar (evalBinop .i32 .shr ba bb).1 = .scalar b ∧
                                lo ≤ Val.toIntOf .i32 b ∧ Val.toIntOf .i32 b ≤ hi := by
                            intro hnn
                            cases h1 : exprInterval scope vb a with
                            | none => simp [h1] at hnn
                            | some iv1 =>
                                rcases iv1 with ⟨lo1, hi1⟩
                                simp only [h1] at hnn
                                by_cases hge1 : 0 ≤ lo1
                                · simp only [hge1, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hnn
                                  obtain ⟨rfl, rfl⟩ := hnn
                                  obtain ⟨ba', hva', hlo1, hhi1⟩ := iha lo1 hi1 va ca h1 hea
                                  subst hva'; simp only [scalarOf, Option.some.injEq] at hsa; subst hsa
                                  have hsr := toIntOf_i32_shr_nonneg ba' (bb.toNat % max 32 1) (by omega)
                                  refine ⟨_, rfl, ?_, ?_⟩
                                  · simpa [evalBinop, Ty.scalarWidth, Ty.isSigned] using hsr.1
                                  · have hle := hsr.2
                                    simp only [evalBinop, Ty.scalarWidth, Ty.isSigned, ↓reduceIte]
                                    omega
                                · simp [hge1] at hnn
                          cases b with
                          | lit tyB sv =>
                              cases tyB with
                              | i32 =>
                                  by_cases h31 : sv.toNat % 32 == 31
                                  · simp only [h31, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hiv
                                    obtain ⟨rfl, rfl⟩ := hiv
                                    simp only [evalExpr, Val.ofTy, Ty.scalarWidth,
                                      show (32 : Nat) ≠ 0 by decide, ↓reduceIte,
                                      Option.map_some, Option.some.injEq, Prod.mk.injEq] at heb
                                    obtain ⟨hvb', _⟩ := heb
                                    subst hvb'
                                    simp only [scalarOf, Option.some.injEq] at hsb
                                    subst hsb
                                    have hmod31 : (Val.maskToWidth 32 sv).toNat % 32 = 31 := by
                                      have hs31 : sv.toNat % 32 = 31 := beq_iff_eq.mp h31
                                      simp only [Val.maskToWidth, BitVec.toNat_ofNat]
                                      have hlt128 : sv.toNat % 2 ^ 32 < 2 ^ 128 := by
                                        have := Nat.mod_lt sv.toNat (show 0 < 2 ^ 32 by decide); omega
                                      rw [Nat.mod_eq_of_lt hlt128,
                                        show (2 ^ 32 : Nat) = 32 * 2 ^ 27 by decide,
                                        Nat.mod_mul_right_mod, hs31]
                                    have hsr31 := toIntOf_i32_shr31 ba
                                    refine ⟨_, rfl, ?_, ?_⟩
                                    · simp only [evalBinop, Ty.scalarWidth, Ty.isSigned,
                                        show max 32 1 = 32 by decide, ↓reduceIte, hmod31]
                                      exact hsr31.1
                                    · simp only [evalBinop, Ty.scalarWidth, Ty.isSigned,
                                        show max 32 1 = 32 by decide, ↓reduceIte, hmod31]
                                      exact hsr31.2
                                  · simp only [h31, Bool.false_eq_true, ↓reduceIte] at hiv
                                    exact handleNonneg hiv
                              | _ => exact handleNonneg hiv
                          | _ => exact handleNonneg hiv
                      | div | rem | bor | bxor | shl | eq | ne | lt | gt | le | ge =>
                          cases hiv
  | .unop ty op a, lo, hi, v, c, hiv, hev => by
      have iha := exprInterval_sound scope kind slices env mem vb htyp hh a
      cases ty <;> try (simp [exprInterval] at hiv; done)
      cases op <;> try (simp [exprInterval] at hiv; done)
      simp only [exprInterval] at hiv
      cases h1 : exprInterval scope vb a with
      | none => simp [h1] at hiv
      | some iv1 =>
          rcases iv1 with ⟨lo1, hi1⟩
          simp only [h1, Option.some.injEq, Prod.mk.injEq] at hiv
          obtain ⟨rfl, rfl⟩ := hiv
          simp only [evalExpr] at hev
          cases hea : evalExpr kind slices env mem a with
          | none => simp [hea] at hev
          | some ra =>
              rcases ra with ⟨va, ca⟩
              simp only [hea] at hev
              obtain ⟨ba, hva, hlo1, hhi1⟩ := iha lo1 hi1 va ca h1 hea
              subst hva
              simp only [scalarOf, Option.bind_some, Option.some.injEq, Prod.mk.injEq] at hev
              obtain ⟨rfl, _⟩ := hev
              have h0 : Val.toIntOf .i32 0 = 0 := by decide
              have hcp := toIntOf_i32_clampPack (0 - Val.toIntOf .i32 ba)
              refine ⟨_, rfl, ?_, ?_⟩
              · simp only [evalUnop, satSub_i32_eq, h0, hcp]; exact clampI32Int_mono (by omega)
              · simp only [evalUnop, satSub_i32_eq, h0, hcp]; exact clampI32Int_mono (by omega)
  | .castE ty a, lo, hi, v, c, hiv, hev => by
      cases ty <;> try (simp [exprInterval] at hiv; done)
      simp only [exprInterval] at hiv
      simp only [evalExpr] at hev
      cases hea : evalExpr kind slices env mem a with
      | none => simp [hea] at hev
      | some ra =>
          rcases ra with ⟨va, ca⟩
          simp only [hea] at hev
          cases hsa : scalarOf va with
          | none => simp [hsa] at hev
          | some ba =>
              simp only [hsa, Option.bind_some, Val.ofTy, Ty.scalarWidth,
                Option.some.injEq, Prod.mk.injEq] at hev
              obtain ⟨rfl, _⟩ := hev
              cases a with
              | lit tyA valA =>
                  by_cases hsc : tyA.isScalar || tyA == .v128
                  · simp only [hsc, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hiv
                    obtain ⟨rfl, rfl⟩ := hiv
                    simp only [evalExpr] at hea
                    have hvalA : Val.ofTy tyA valA = some (.scalar (Val.maskToWidth tyA.scalarWidth valA)) := by
                      cases tyA <;> simp_all [Val.ofTy, Ty.isScalar, Ty.scalarWidth, Val.maskToWidth]
                    rw [hvalA] at hea
                    simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hea
                    obtain ⟨hva, _⟩ := hea
                    subst hva; simp only [scalarOf, Option.some.injEq] at hsa; subst hsa
                    exact ⟨_, rfl, Int.le_refl _, Int.le_refl _⟩
                  · simp [hsc] at hiv
              | laneE lop la lb =>
                  cases lop with
                  | extract8 idx =>
                      simp only [Option.some.injEq, Prod.mk.injEq] at hiv
                      obtain ⟨rfl, rfl⟩ := hiv
                      simp only [evalExpr] at hea
                      cases h1 : evalExpr kind slices env mem la with
                      | none => simp [h1] at hea
                      | some r1 =>
                          cases h2 : evalExpr kind slices env mem lb with
                          | none => simp [h1, h2] at hea
                          | some r2 =>
                              simp only [h1, h2] at hea
                              cases hs1 : scalarOf r1.1 with
                              | none => simp [hs1] at hea
                              | some b1 =>
                                  cases hs2 : scalarOf r2.1 with
                                  | none => simp [hs1, hs2] at hea
                                  | some b2 =>
                                      simp only [hs1, hs2, Option.bind_some, Option.some.injEq,
                                        Prod.mk.injEq, evalLane] at hea
                                      obtain ⟨hva, _⟩ := hea
                                      subst hva; simp only [scalarOf, Option.some.injEq] at hsa; subst hsa
                                      have hlt := bytesOf128_getD_lt_256 b1 idx
                                      have h128 : (bytesOf128 b1).getD idx 0 < 2 ^ 128 := by omega
                                      have h32 : (bytesOf128 b1).getD idx 0 < 2 ^ 32 := by omega
                                      have h31 : (bytesOf128 b1).getD idx 0 < 2 ^ 31 := by omega
                                      refine ⟨_, rfl, ?_, ?_⟩
                                      · rw [toIntOf_i32_def]
                                        simp only [Val.maskToWidth, BitVec.toNat_ofNat,
                                          Nat.mod_eq_of_lt h128, Nat.mod_eq_of_lt h32, h31, ↓reduceIte]
                                        omega
                                      · rw [toIntOf_i32_def]
                                        simp only [Val.maskToWidth, BitVec.toNat_ofNat,
                                          Nat.mod_eq_of_lt h128, Nat.mod_eq_of_lt h32, h31, ↓reduceIte]
                                        omega
                  | extract16 idx =>
                      simp only [Option.some.injEq, Prod.mk.injEq] at hiv
                      obtain ⟨rfl, rfl⟩ := hiv
                      simp only [evalExpr] at hea
                      cases h1 : evalExpr kind slices env mem la with
                      | none => simp [h1] at hea
                      | some r1 =>
                          cases h2 : evalExpr kind slices env mem lb with
                          | none => simp [h1, h2] at hea
                          | some r2 =>
                              simp only [h1, h2] at hea
                              cases hs1 : scalarOf r1.1 with
                              | none => simp [hs1] at hea
                              | some b1 =>
                                  cases hs2 : scalarOf r2.1 with
                                  | none => simp [hs1, hs2] at hea
                                  | some b2 =>
                                      simp only [hs1, hs2, Option.bind_some, Option.some.injEq,
                                        Prod.mk.injEq, evalLane] at hea
                                      obtain ⟨hva, _⟩ := hea
                                      subst hva; simp only [scalarOf, Option.some.injEq] at hsa; subst hsa
                                      have hlt := lanes16Of128_getD_lt_65536 b1 idx
                                      have h128 : (lanes16Of128 b1).getD idx 0 < 2 ^ 128 := by omega
                                      have h32 : (lanes16Of128 b1).getD idx 0 < 2 ^ 32 := by omega
                                      have h31 : (lanes16Of128 b1).getD idx 0 < 2 ^ 31 := by omega
                                      refine ⟨_, rfl, ?_, ?_⟩
                                      · rw [toIntOf_i32_def]
                                        simp only [Val.maskToWidth, BitVec.toNat_ofNat,
                                          Nat.mod_eq_of_lt h128, Nat.mod_eq_of_lt h32, h31, ↓reduceIte]
                                        omega
                                      · rw [toIntOf_i32_def]
                                        simp only [Val.maskToWidth, BitVec.toNat_ofNat,
                                          Nat.mod_eq_of_lt h128, Nat.mod_eq_of_lt h32, h31, ↓reduceIte]
                                        omega
                  | satAdd8 | satSub8 | satUAdd8 | satUSub8
                  | satAdd16 | satSub16 | satUAdd16 | satUSub16
                  | swizzle | dotI16 | popcnt8 | splat8 | splat16
                  | shl8 | shr8 | shrS8 | shl16 | shr16 | shrS16
                  | insert8 _ | insert16 _ => cases hiv
              | var x =>
                  cases hst : scopeTy scope x with
                  | none => simp [hst] at hiv
                  | some tx =>
                      simp only [hst] at hiv
                      obtain ⟨vx, hlux, hctx⟩ := htyp x tx hst
                      simp only [evalExpr, hlux, Option.map_some, Option.some.injEq,
                        Prod.mk.injEq] at hea
                      obtain ⟨hva, _⟩ := hea
                      subst hva
                      cases vx with
                      | scalar bx =>
                          simp only [scalarOf, Option.some.injEq] at hsa; subst hsa
                          cases tx <;> try (cases hiv; done)
                          all_goals (
                            simp only [Option.some.injEq, Prod.mk.injEq] at hiv
                            obtain ⟨rfl, rfl⟩ := hiv
                            have hlt := checkTy_scalar_lt_iopt bx _ rfl hctx
                            simp only [Ty.scalarWidth] at hlt
                            have h128 : bx.toNat < 2 ^ 128 := bx.isLt
                            have h32 : bx.toNat < 2 ^ 32 := by omega
                            have h31 : bx.toNat < 2 ^ 31 := by omega
                            refine ⟨_, rfl, ?_, ?_⟩
                            · rw [toIntOf_i32_def]
                              simp only [Val.maskToWidth, BitVec.toNat_ofNat,
                                Nat.mod_eq_of_lt h32, Nat.mod_eq_of_lt h128, h31, ↓reduceIte]
                              omega
                            · rw [toIntOf_i32_def]
                              simp only [Val.maskToWidth, BitVec.toNat_ofNat,
                                Nat.mod_eq_of_lt h32, Nat.mod_eq_of_lt h128, h31, ↓reduceIte]
                              omega)
                      | _ => simp [scalarOf] at hsa
              | _ => cases hiv
  | .loadE _ _ _, _, _, _, _, hiv, _
  | .sizeOfE _, _, _, _, _, hiv, _
  | .alignOfE _, _, _, _, _, hiv, _
  | .offsetOfE _ _, _, _, _, _, hiv, _
  | .laneE _ _ _, _, _, _, _, hiv, _
  | .enumMk _ _ _, _, _, _, _, hiv, _
  | .structMk _ _, _, _, _, _, hiv, _ => by simp [exprInterval] at hiv

theorem binopFitsI32_sound (scope : Scope) (kind : FnKind) (slices : List SliceRef)
    (env : Env) (mem : Mem) (vb : VarBounds) (op : BinOp) (a b : CoreExpr)
    (ba bb : BitVec 128) (ca cb : CovMask)
    (htyp : EnvTyped scope env) (hh : BoundsHold scope env vb)
    (hfit : binopFitsI32 scope vb op a b = true)
    (hea : evalExpr kind slices env mem a = some (.scalar ba, ca))
    (heb : evalExpr kind slices env mem b = some (.scalar bb, cb)) :
    match op with
    | .add => i32Lo ≤ Val.toIntOf .i32 ba + Val.toIntOf .i32 bb ∧
              Val.toIntOf .i32 ba + Val.toIntOf .i32 bb ≤ i32Hi
    | .sub => i32Lo ≤ Val.toIntOf .i32 ba - Val.toIntOf .i32 bb ∧
              Val.toIntOf .i32 ba - Val.toIntOf .i32 bb ≤ i32Hi
    | .mul => i32Lo ≤ Val.toIntOf .i32 ba * Val.toIntOf .i32 bb ∧
              Val.toIntOf .i32 ba * Val.toIntOf .i32 bb ≤ i32Hi
    | _ => False := by
  unfold binopFitsI32 at hfit
  cases op <;> simp only at hfit <;> try exact Bool.noConfusion hfit
  · cases h1 : exprInterval scope vb a with
    | none => simp [h1] at hfit
    | some iv1 =>
        rcases iv1 with ⟨lo1, hi1⟩
        cases h2 : exprInterval scope vb b with
        | none => simp [h1, h2] at hfit
        | some iv2 =>
            rcases iv2 with ⟨lo2, hi2⟩
            simp only [h1, h2, decide_eq_true_eq] at hfit
            obtain ⟨ba', hba, hlo1, hhi1⟩ := exprInterval_sound scope kind slices env mem vb htyp hh a lo1 hi1 _ ca h1 hea
            obtain ⟨bb', hbb, hlo2, hhi2⟩ := exprInterval_sound scope kind slices env mem vb htyp hh b lo2 hi2 _ cb h2 heb
            cases hba; cases hbb; omega
  · cases h1 : exprInterval scope vb a with
    | none => simp [h1] at hfit
    | some iv1 =>
        rcases iv1 with ⟨lo1, hi1⟩
        cases h2 : exprInterval scope vb b with
        | none => simp [h1, h2] at hfit
        | some iv2 =>
            rcases iv2 with ⟨lo2, hi2⟩
            simp only [h1, h2, decide_eq_true_eq] at hfit
            obtain ⟨ba', hba, hlo1, hhi1⟩ := exprInterval_sound scope kind slices env mem vb htyp hh a lo1 hi1 _ ca h1 hea
            obtain ⟨bb', hbb, hlo2, hhi2⟩ := exprInterval_sound scope kind slices env mem vb htyp hh b lo2 hi2 _ cb h2 heb
            cases hba; cases hbb; omega
  · cases h1 : exprInterval scope vb a with
    | none => simp [h1] at hfit
    | some iv1 =>
        rcases iv1 with ⟨lo1, hi1⟩
        cases h2 : exprInterval scope vb b with
        | none => simp [h1, h2] at hfit
        | some iv2 =>
            rcases iv2 with ⟨lo2, hi2⟩
            simp only [h1, h2, decide_eq_true_eq] at hfit
            obtain ⟨ba', hba, hlo1, hhi1⟩ := exprInterval_sound scope kind slices env mem vb htyp hh a lo1 hi1 _ ca h1 hea
            obtain ⟨bb', hbb, hlo2, hhi2⟩ := exprInterval_sound scope kind slices env mem vb htyp hh b lo2 hi2 _ cb h2 heb
            cases hba; cases hbb
            have hmb := mul_interval_bounds (Val.toIntOf .i32 ba) (Val.toIntOf .i32 bb)
              lo1 hi1 lo2 hi2 hlo1 hhi1 hlo2 hhi2
            omega

/-! ## 5. Statement-Level Flow-Sensitive Interval Propagation & Certified Loop Invariants -/

/-- Refine bounds under a truthy `while`/`if` condition `x < c`. -/
def refineCond (scope : Scope) (vb : VarBounds) : CoreExpr → VarBounds
  | .binop .i32 .lt (.var x) (.lit .i32 c) =>
      if scopeTy scope x == some .i32 then
        let cn := Val.toIntOf .i32 (Val.maskToWidth 32 c)
        match vbLookup vb x with
        | some (lo, hi) =>
            if lo ≤ cn - 1 then vbSet vb x (some (lo, min hi (cn - 1))) else vb
        | none =>
            if i32Lo ≤ cn - 1 then vbSet vb x (some (i32Lo, cn - 1)) else vb
      else vb
  | _ => vb

theorem refineCond_sound (scope : Scope) (kind : FnKind) (slices : List SliceRef)
    (env : Env) (mem : Mem) (vb : VarBounds) (cond : CoreExpr) (bc : BitVec 128) (cc : CovMask)
    (htyp : EnvTyped scope env) (hh : BoundsHold scope env vb)
    (heval : evalExpr kind slices env mem cond = some (.scalar bc, cc))
    (htruth : bc ≠ 0) :
    BoundsHold scope env (refineCond scope vb cond) := by
  cases cond with
  | binop ty op a b =>
      cases ty <;> try exact hh
      cases op <;> try exact hh
      cases a <;> try exact hh
      cases b <;> try exact hh
      rename_i x tyC valC
      cases tyC <;> try exact hh
      simp only [refineCond]
      by_cases hty : scopeTy scope x == some .i32
      · simp only [hty, ↓reduceIte]
        have hty' : scopeTy scope x = some .i32 := beq_iff_eq.mp hty
        obtain ⟨vx, hlux, hctx⟩ := htyp x .i32 hty'
        cases vx with
        | scalar bx =>
            have hof : Val.ofTy .i32 valC = some (.scalar (Val.maskToWidth 32 valC)) := rfl
            simp only [evalExpr, hlux, hof, Option.map_some, scalarOf, Option.bind_some,
              evalBinop, Option.some.injEq, Prod.mk.injEq, Val.scalar.injEq] at heval
            have hbc : (if Val.toIntOf .i32 bx < Val.toIntOf .i32 (Val.maskToWidth 32 valC) then (1 : BitVec 128) else 0) = bc := heval.1
            have hlt : Val.toIntOf .i32 bx < Val.toIntOf .i32 (Val.maskToWidth 32 valC) := by
              by_cases hlt' : Val.toIntOf .i32 bx < Val.toIntOf .i32 (Val.maskToWidth 32 valC)
              · exact hlt'
              · simp only [hlt', ↓reduceIte] at hbc
                exact absurd hbc.symm htruth
            have hbxB := toIntOf_i32_bounds bx
            cases hlu : vbLookup vb x with
            | some iv =>
                rcases iv with ⟨lo, hi⟩
                simp only
                by_cases hle : lo ≤ Val.toIntOf .i32 (Val.maskToWidth 32 valC) - 1
                · simp only [hle, ↓reduceIte]
                  obtain ⟨_, bx', hlux', _, hlo, hhi⟩ := hh x lo hi hlu
                  rw [hlux] at hlux'; cases hlux'
                  intro y lo' hi' hly
                  simp only [vbSet, vbLookup] at hly
                  by_cases hxy : x == y
                  · have heq : x = y := beq_iff_eq.mp hxy
                    subst heq
                    simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hly
                    obtain ⟨rfl, rfl⟩ := hly
                    exact ⟨hty', bx, hlux, hctx, hlo, by omega⟩
                  · have hne : x ≠ y := fun h => hxy (beq_iff_eq.mpr h)
                    have hxy' : (x == y) = false := beq_false_of_ne hne
                    simp only [hxy', Bool.false_eq_true, ↓reduceIte] at hly
                    rw [vbLookup_erase_ne vb x y hne] at hly
                    exact hh y lo' hi' hly
                · simp only [hle, ↓reduceIte]; exact hh
            | none =>
                simp only
                by_cases hle : i32Lo ≤ Val.toIntOf .i32 (Val.maskToWidth 32 valC) - 1
                · simp only [hle, ↓reduceIte]
                  intro y lo' hi' hly
                  simp only [vbSet, vbLookup] at hly
                  by_cases hxy : x == y
                  · have heq : x = y := beq_iff_eq.mp hxy
                    subst heq
                    simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hly
                    obtain ⟨rfl, rfl⟩ := hly
                    exact ⟨hty', bx, hlux, hctx, hbxB.1, by omega⟩
                  · have hne : x ≠ y := fun h => hxy (beq_iff_eq.mpr h)
                    have hxy' : (x == y) = false := beq_false_of_ne hne
                    simp only [hxy', Bool.false_eq_true, ↓reduceIte] at hly
                    rw [vbLookup_erase_ne vb x y hne] at hly
                    exact hh y lo' hi' hly
                · simp only [hle, ↓reduceIte]; exact hh
        | structVal _ | enumVal _ _ | voidVal => cases hctx
      · simp only [hty, Bool.false_eq_true, ↓reduceIte]; exact hh
  | lit _ _ | var _ | unop _ _ _ | loadE _ _ _ | sizeOfE _ | alignOfE _
  | offsetOfE _ _ | laneE _ _ _ | castE _ _ | enumMk _ _ _ | structMk _ _ => exact hh

-- Check whether `s` may execute a `break` targeting an enclosing loop.
mutual
def hasBreakStmt : CoreStmt → Bool
  | .breakStmt => true
  | .comptimeFor _ _ _ _ => true
  | .assignComptime _ _ _ => true
  | .seq a b => hasBreakStmt a || hasBreakStmt b
  | .ifStmt _ t e => hasBreakStmt t || hasBreakStmt e
  | .matchStmt _ arms d => hasBreakArms arms || hasBreakStmt d
  | .catchBreak _ ob => hasBreakStmt ob
  | _ => false

def hasBreakArms : ArmList → Bool
  | .nil => false
  | .cons _ b rest => hasBreakStmt b || hasBreakArms rest
end

/-- Heuristic collector of bitwise-masked assignments `x = e & m` inside a loop
    body, used solely to propose candidate loop-invariant ranges (always verified
    by `vbSubset` before acceptance). -/
def collectMaskWidens : CoreStmt → List (String × Int)
  | .seq a b => collectMaskWidens a ++ collectMaskWidens b
  | .assign x (.binop .i32 .band _ (.lit .i32 m)) =>
      let mv := Val.toIntOf .i32 (Val.maskToWidth 32 m)
      if 0 ≤ mv then [(x, mv)] else []
  | .assign x (.binop .i32 .band (.lit .i32 m) _) =>
      let mv := Val.toIntOf .i32 (Val.maskToWidth 32 m)
      if 0 ≤ mv then [(x, mv)] else []
  | .ifStmt _ t e => collectMaskWidens t ++ collectMaskWidens e
  | .catchBreak b ob => collectMaskWidens b ++ collectMaskWidens ob
  | _ => []

def verifyLoopInvCand (scope : Scope) (vb0 : VarBounds) (cond : CoreExpr) (body : CoreStmt)
    (stepBody : VarBounds → VarBounds) : VarBounds :=
  let vb1 :=
    match cond with
    | .binop .i32 .lt (.var x) (.lit .i32 c) =>
        let cn := Val.toIntOf .i32 (Val.maskToWidth 32 c)
        match vbLookup vb0 x with
        | some (lo, hi) => vbSet vb0 x (some (lo, max hi cn))
        | none => vb0
    | _ => vb0
  let vb2 := (collectMaskWidens body).foldl (fun acc (x, mv) =>
    match vbLookup acc x with
    | some (lo, hi) => vbSet acc x (some (min lo 0, max hi mv))
    | none => acc) vb1
  let shrink := fun (cand : VarBounds) =>
    let after := stepBody (refineCond scope cand cond)
    cand.filter (fun (x, lo, hi) =>
      match vbLookup after x with
      | some (lo', hi') => decide (lo ≤ lo' ∧ hi' ≤ hi)
      | none => false)
  shrink (shrink (shrink vb2))

/-- Heuristic loop-invariant proposer parameterized by the body transformer
    `stepBody`, always guarded by the decidable kernel-checked `vbSubset` gate. -/
def verifyLoopInv (scope : Scope) (vb0 : VarBounds) (cond : CoreExpr) (body : CoreStmt)
    (stepBody : VarBounds → VarBounds) : VarBounds :=
  let cand := verifyLoopInvCand scope vb0 cond body stepBody
  if vbSubset vb0 cand && vbSubset (stepBody (refineCond scope cand cond)) cand then cand
  else []

mutual
/-- Flow-sensitive interval propagation across post-comptime `CoreStmt`. -/
def stepBoundsStmt (scope : Scope) (vb : VarBounds) : CoreStmt → VarBounds
  | .skip | .bakeLut _ _ | .store _ _ _ _ => vb
  | .seq a b => stepBoundsStmt scope (stepBoundsStmt scope vb a) b
  | .assign x e =>
      if scopeTy scope x == some .i32 then vbSet vb x (exprInterval scope vb e)
      else vbErase vb x
  | .ifStmt cond t e =>
      let vt := stepBoundsStmt scope (refineCond scope vb cond) t
      let ve := stepBoundsStmt scope vb e
      vbJoin vt ve
  | .whileStmt cond body =>
      let vbInv := verifyLoopInv scope vb cond body (stepBoundsStmt scope · body)
      if hasBreakStmt body then [] else vbInv
  | .callStmt _ _ result => vbErase vb result
  | .matchStmt _ arms defaultS =>
      stepBoundsArms scope vb arms defaultS
  | .catchBreak body onBreak =>
      let vbB := stepBoundsStmt scope vb body
      let vbO := stepBoundsStmt scope [] onBreak
      vbJoin vbB vbO
  | .breakStmt | .returnStmt _ | .assignComptime _ _ _ | .comptimeFor _ _ _ _ => []
termination_by s => stmtSize s
decreasing_by all_goals (simp [stmtSize]; try omega)

def stepBoundsArms (scope : Scope) (vb : VarBounds) : ArmList → CoreStmt → VarBounds
  | .nil, defaultS => stepBoundsStmt scope vb defaultS
  | .cons _ body rest, defaultS =>
      vbJoin (stepBoundsStmt scope vb body) (stepBoundsArms scope vb rest defaultS)
termination_by arms defaultS => armsSize arms + stmtSize defaultS
decreasing_by all_goals (simp [stmtSize, armsSize]; try omega)
end

/-- Loop invariant used by both `stepBoundsStmt` and `compileStmtCoreLayout`. -/
def loopInvFor (scope : Scope) (vb : VarBounds) (cond : CoreExpr) (body : CoreStmt) : VarBounds :=
  verifyLoopInv scope vb cond body (stepBoundsStmt scope · body)

theorem verifyLoopInv_spec (scope : Scope) (vb0 : VarBounds) (cond : CoreExpr) (body : CoreStmt)
    (stepBody : VarBounds → VarBounds) :
    let inv := verifyLoopInv scope vb0 cond body stepBody
    vbSubset vb0 inv = true ∧ vbSubset (stepBody (refineCond scope inv cond)) inv = true := by
  unfold verifyLoopInv
  dsimp only
  split
  · rename_i hc
    exact Bool.and_eq_true_iff.mp hc
  · simp [vbSubset]

/-- Initial interval environment at function entry: every `i32` local (NOT parameter)
    starts at exact constant `0`. -/
def initFnBounds (f : CoreFn) : VarBounds :=
  let scope := f.params ++ f.locals
  f.locals.filterMap (fun (x, ty) =>
    if ty == .i32 && scopeTy scope x == some .i32 then some (x, 0, 0) else none)

/-! ## 6. Overflow-Free `BitVec 32` Fast-Op Equivalence & `hasBreakStmt` Soundness -/

theorem bv32_ofInt_toIntOf_i32 (a : BitVec 128) :
    BitVec.ofInt 32 (Val.toIntOf .i32 a) = BitVec.ofNat 32 a.toNat := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_ofInt, BitVec.toNat_ofNat, toIntOf_i32_def]
  have hlt := Nat.mod_lt a.toNat (show 0 < 2 ^ 32 by decide)
  by_cases h : a.toNat % 2 ^ 32 < 2 ^ 31
  · simp only [h, ↓reduceIte]
    have hm : ((a.toNat % 2 ^ 32 : Nat) : Int) % ((2 ^ 32 : Nat) : Int) = (a.toNat % 2 ^ 32 : Nat) :=
      Int.emod_eq_of_lt (by omega) (by omega)
    rw [hm]; omega
  · simp only [h, ↓reduceIte]
    have hm : (((a.toNat % 2 ^ 32 : Nat) : Int) - 2 ^ 32) % ((2 ^ 32 : Nat) : Int) =
        (a.toNat % 2 ^ 32 : Nat) := by
      have h1 : ((a.toNat % 2 ^ 32 : Nat) : Int) - 2 ^ 32 + ((2 ^ 32 : Nat) : Int) =
          (a.toNat % 2 ^ 32 : Nat) := by omega
      rw [← Int.add_emod_right, h1]
      exact Int.emod_eq_of_lt (by omega) (by omega)
    rw [hm]; omega

theorem bv32_ofNat_clampPack_no_overflow (r : Int)
    (hlo : i32Lo ≤ r) (hhi : r ≤ i32Hi) :
    BitVec.ofNat 32 (BitVec.ofNat 128 (clampPack 32 true r).toNat).toNat = BitVec.ofInt 32 r := by
  apply BitVec.eq_of_toNat_eq
  unfold i32Lo at hlo
  unfold i32Hi at hhi
  unfold clampPack
  simp only [show (32 : Nat) ≠ 0 by decide, ↓reduceIte]
  have hcl : max (-(2 ^ 31 : Int)) (min (2 ^ 31 - 1) r) = r := by omega
  rw [hcl]
  have hlt32 : (BitVec.ofInt 32 r).toNat < 2 ^ 32 := (BitVec.ofInt 32 r).isLt
  have hlt128 : (BitVec.ofInt 32 r).toNat < 2 ^ 128 := by omega
  simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt128, Nat.mod_eq_of_lt hlt32]

theorem bv32_add_eq_satAdd_i32 (a b : BitVec 128)
    (hlo : i32Lo ≤ Val.toIntOf .i32 a + Val.toIntOf .i32 b)
    (hhi : Val.toIntOf .i32 a + Val.toIntOf .i32 b ≤ i32Hi) :
    BitVec.ofNat 32 a.toNat + BitVec.ofNat 32 b.toNat =
      BitVec.ofNat 32 (satAdd .i32 a b).toNat := by
  rw [satAdd_i32_eq, bv32_ofNat_clampPack_no_overflow _ hlo hhi,
    ← bv32_ofInt_toIntOf_i32 a, ← bv32_ofInt_toIntOf_i32 b, ← BitVec.ofInt_add]

theorem bv32_sub_eq_satSub_i32 (a b : BitVec 128)
    (hlo : i32Lo ≤ Val.toIntOf .i32 a - Val.toIntOf .i32 b)
    (hhi : Val.toIntOf .i32 a - Val.toIntOf .i32 b ≤ i32Hi) :
    BitVec.ofNat 32 a.toNat - BitVec.ofNat 32 b.toNat =
      BitVec.ofNat 32 (satSub .i32 a b).toNat := by
  rw [satSub_i32_eq, bv32_ofNat_clampPack_no_overflow _ hlo hhi,
    ← bv32_ofInt_toIntOf_i32 a, ← bv32_ofInt_toIntOf_i32 b]
  rw [Int.sub_eq_add_neg, BitVec.ofInt_add, BitVec.ofInt_neg, BitVec.sub_eq_add_neg]

theorem bv32_mul_eq_fixMul_i32 (a b : BitVec 128)
    (hlo : i32Lo ≤ Val.toIntOf .i32 a * Val.toIntOf .i32 b)
    (hhi : Val.toIntOf .i32 a * Val.toIntOf .i32 b ≤ i32Hi) :
    BitVec.ofNat 32 a.toNat * BitVec.ofNat 32 b.toNat =
      BitVec.ofNat 32 (fixMul .i32 a b).toNat := by
  rw [fixMul_i32_eq, bv32_ofNat_clampPack_no_overflow _ hlo hhi,
    ← bv32_ofInt_toIntOf_i32 a, ← bv32_ofInt_toIntOf_i32 b, ← BitVec.ofInt_mul]

private theorem hasBreakArms_findArm :
    ∀ (al : ArmList) (tag : Nat) (chosen : CoreStmt),
      hasBreakArms al = false → findArm al tag = some chosen → hasBreakStmt chosen = false
  | .nil, _, _, _, h => by simp [findArm] at h
  | .cons t bd rest, tag, chosen, ha, hfa => by
      simp only [hasBreakArms, Bool.or_eq_false_iff] at ha
      simp only [findArm] at hfa
      by_cases ht : t = tag
      · simp only [ht, ↓reduceIte, Option.some.injEq] at hfa; subst hfa; exact ha.1
      · simp only [ht, ↓reduceIte] at hfa; exact hasBreakArms_findArm rest tag chosen ha.2 hfa

private theorem evalWhile_no_break (prog : CoreProg) (kind : FnKind)
    (slices : List SliceRef) (cond : CoreExpr) (body : CoreStmt) :
    ∀ (fuel count : Nat) (e0 : Env) (m0 : Mem) (e' : Env) (m' : Mem) (c' : CovMask) (f' : Flow),
      evalWhile prog fuel kind slices count e0 m0 cond body = some (e', m', c', f') →
      f' ≠ .breakF := by
  intro fuel
  induction fuel with
  | zero => intro _ _ _ _ _ _ _ h; simp [evalWhile] at h
  | succ fuel' ih =>
      intro count e0 m0 e' m' c' f' h
      simp only [evalWhile] at h
      cases hc : evalExpr kind slices e0 m0 cond with
      | none => simp [hc] at h
      | some rc =>
          simp only [hc] at h
          cases hs : scalarOf rc.1 with
          | none => simp [hs] at h
          | some bc =>
              simp only [hs] at h
              by_cases hz : bc = 0
              · simp only [hz, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at h
                rcases h with ⟨_, _, _, rfl⟩; simp
              · simp only [hz, ↓reduceIte] at h
                cases hb : evalStmt prog fuel' kind slices e0 m0 body with
                | none => simp [hb] at h
                | some rb =>
                    rcases rb with ⟨e1, m1, c1, fl1⟩
                    simp only [hb] at h
                    cases fl1 with
                    | returnF rv => simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨_, _, _, rfl⟩; simp
                    | breakF => simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨_, _, _, rfl⟩; simp
                    | normal =>
                        cases hr : evalWhile prog fuel' kind slices (count + 1) e1 m1 cond body with
                        | none => simp [hr] at h
                        | some rr =>
                            rcases rr with ⟨e2, m2, c2, fl2⟩
                            simp only [hr, Option.some.injEq, Prod.mk.injEq] at h
                            rcases h with ⟨rfl, rfl, _, rfl⟩
                            exact ih (count + 1) e1 m1 e2 m2 c2 fl2 hr

theorem hasBreakStmt_false_no_break :
    ∀ (fuel : Nat) (prog : CoreProg) (kind : FnKind) (slices : List SliceRef)
      (env : Env) (mem : Mem) (s : CoreStmt) (e' : Env) (m' : Mem) (c' : CovMask) (f' : Flow),
      hasBreakStmt s = false →
      evalStmt prog fuel kind slices env mem s = some (e', m', c', f') →
      f' ≠ .breakF
  | 0, _, _, _, _, _, _, _, _, _, _, _, hev => by simp [evalStmt] at hev
  | fuel + 1, prog, kind, slices, env, mem, s, e', m', c', f', hnb, hev => by
      cases s with
      | skip =>
          simp only [evalStmt, Option.some.injEq, Prod.mk.injEq] at hev
          rcases hev with ⟨_, _, _, rfl⟩; simp
      | bakeLut _ _ =>
          simp only [evalStmt, Option.some.injEq, Prod.mk.injEq] at hev
          rcases hev with ⟨_, _, _, rfl⟩; simp
      | breakStmt => simp [hasBreakStmt] at hnb
      | comptimeFor _ _ _ _ => simp [hasBreakStmt] at hnb
      | assignComptime _ _ _ => simp [hasBreakStmt] at hnb
      | assign name e =>
          simp only [evalStmt] at hev
          cases ha : evalExpr kind slices env mem e with
          | none => simp [ha] at hev
          | some ra =>
              simp only [ha, Option.some.injEq, Prod.mk.injEq] at hev
              rcases hev with ⟨_, _, _, rfl⟩; simp
      | store sl idx ty e =>
          simp only [evalStmt] at hev
          cases h1 : evalExpr kind slices env mem idx with
          | none => simp [h1] at hev
          | some r1 =>
              simp only [h1] at hev
              cases h2 : evalExpr kind slices env mem e with
              | none => simp [h2] at hev
              | some r2 =>
                  simp only [h2] at hev
                  cases hs1 : scalarOf r1.1 with
                  | none => simp [hs1] at hev
                  | some b1 =>
                      simp only [hs1] at hev
                      cases hs2 : scalarOf r2.1 with
                      | none => simp [hs2] at hev
                      | some b2 =>
                          simp only [hs2] at hev
                          split at hev
                          · split at hev
                            · simp at hev
                            · simp only [Option.some.injEq, Prod.mk.injEq] at hev
                              rcases hev with ⟨_, _, _, rfl⟩; simp
                          · simp at hev
      | returnStmt e =>
          simp only [evalStmt] at hev
          cases ha : evalExpr kind slices env mem e with
          | none => simp [ha] at hev
          | some ra =>
              simp only [ha, Option.some.injEq, Prod.mk.injEq] at hev
              rcases hev with ⟨_, _, _, rfl⟩; simp
      | seq a b =>
          simp only [hasBreakStmt, Bool.or_eq_false_iff] at hnb
          simp only [evalStmt] at hev
          cases ha : evalStmt prog fuel kind slices env mem a with
          | none => simp [ha] at hev
          | some ra =>
              rcases ra with ⟨e1, m1, c1, fl1⟩
              simp only [ha] at hev
              cases fl1 with
              | returnF rv => simp only [Option.some.injEq, Prod.mk.injEq] at hev; rcases hev with ⟨_, _, _, rfl⟩; simp
              | breakF => exact absurd rfl (hasBreakStmt_false_no_break fuel prog kind slices env mem a e1 m1 c1 .breakF hnb.1 ha)
              | normal =>
                  cases hb : evalStmt prog fuel kind slices e1 m1 b with
                  | none => simp [hb] at hev
                  | some rb =>
                      rcases rb with ⟨e2, m2, c2, fl2⟩
                      simp only [hb, Option.some.injEq, Prod.mk.injEq] at hev
                      rcases hev with ⟨_, _, _, rfl⟩
                      exact hasBreakStmt_false_no_break fuel prog kind slices e1 m1 b e2 m2 c2 fl2 hnb.2 hb
      | ifStmt cond t e =>
          simp only [hasBreakStmt, Bool.or_eq_false_iff] at hnb
          simp only [evalStmt] at hev
          cases hc : evalExpr kind slices env mem cond with
          | none => simp [hc] at hev
          | some rc =>
              simp only [hc] at hev
              cases hs : scalarOf rc.1 with
              | none => simp [hs] at hev
              | some bc =>
                  simp only [hs] at hev
                  by_cases hz : bc = 0
                  · simp only [hz, ↓reduceIte] at hev
                    cases he : evalStmt prog fuel kind slices env mem e with
                    | none => simp [he] at hev
                    | some re =>
                        rcases re with ⟨e2, m2, c2, fl2⟩
                        simp only [he, Option.some.injEq, Prod.mk.injEq] at hev
                        rcases hev with ⟨_, _, _, rfl⟩
                        exact hasBreakStmt_false_no_break fuel prog kind slices env mem e e2 m2 c2 fl2 hnb.2 he
                  · simp only [hz, ↓reduceIte] at hev
                    cases ht : evalStmt prog fuel kind slices env mem t with
                    | none => simp [ht] at hev
                    | some rt =>
                        rcases rt with ⟨e2, m2, c2, fl2⟩
                        simp only [ht, Option.some.injEq, Prod.mk.injEq] at hev
                        rcases hev with ⟨_, _, _, rfl⟩
                        exact hasBreakStmt_false_no_break fuel prog kind slices env mem t e2 m2 c2 fl2 hnb.1 ht
      | whileStmt cond body =>
          simp only [evalStmt] at hev
          exact evalWhile_no_break prog kind slices cond body fuel 0 env mem e' m' c' f' hev
      | callStmt fn args result =>
          simp only [evalStmt] at hev
          cases hlu : lookupFn prog fn with
          | none => simp [hlu] at hev
          | some cf =>
              simp only [hlu] at hev
              cases ha : evalExprList kind slices env mem args with
              | none => simp [ha] at hev
              | some ra =>
                  simp only [ha] at hev
                  cases hb : evalStmt prog fuel cf.kind (cf.slices ++ slices) (envInit cf ra.1) mem cf.body with
                  | none => simp [hb] at hev
                  | some rb =>
                      rcases rb with ⟨e1, m1, c1, fl1⟩
                      simp only [hb] at hev
                      cases fl1 with
                      | returnF rv => simp only [Option.some.injEq, Prod.mk.injEq] at hev; rcases hev with ⟨_, _, _, rfl⟩; simp
                      | normal => simp only [Option.some.injEq, Prod.mk.injEq] at hev; rcases hev with ⟨_, _, _, rfl⟩; simp
                      | breakF => simp at hev
      | catchBreak body onBreak =>
          simp only [hasBreakStmt] at hnb
          simp only [evalStmt] at hev
          cases hb : evalStmt prog fuel kind slices env mem body with
          | none => simp [hb] at hev
          | some rb =>
              rcases rb with ⟨e1, m1, c1, fl1⟩
              simp only [hb] at hev
              cases fl1 with
              | returnF rv => simp only [Option.some.injEq, Prod.mk.injEq] at hev; rcases hev with ⟨_, _, _, rfl⟩; simp
              | normal => simp only [Option.some.injEq, Prod.mk.injEq] at hev; rcases hev with ⟨_, _, _, rfl⟩; simp
              | breakF =>
                  cases ho : evalStmt prog fuel kind slices e1 m1 onBreak with
                  | none => simp [ho] at hev
                  | some ro =>
                      rcases ro with ⟨e2, m2, c2, fl2⟩
                      simp only [ho, Option.some.injEq, Prod.mk.injEq] at hev
                      rcases hev with ⟨_, _, _, rfl⟩
                      exact hasBreakStmt_false_no_break fuel prog kind slices e1 m1 onBreak e2 m2 c2 fl2 hnb ho
      | matchStmt scrut arms defaultS =>
          simp only [hasBreakStmt, Bool.or_eq_false_iff] at hnb
          simp only [evalStmt] at hev
          cases hs : evalExpr kind slices env mem scrut with
          | none => simp [hs] at hev
          | some rs =>
              simp only [hs] at hev
              have hrun : ∀ (chosen : CoreStmt) (cm : CovMask), hasBreakStmt chosen = false →
                  (match evalStmt prog fuel kind slices env mem chosen with
                   | none => none
                   | some (e2, m2, c2, f) => some (e2, m2, rs.2 ||| c2 ||| cm, f)) = some (e', m', c', f') →
                  f' ≠ .breakF := by
                intro chosen cm hcb hch
                cases hc2 : evalStmt prog fuel kind slices env mem chosen with
                | none => simp [hc2] at hch
                | some r2 =>
                    rcases r2 with ⟨e2, m2, c2, fl2⟩
                    simp only [hc2, Option.some.injEq, Prod.mk.injEq] at hch
                    rcases hch with ⟨_, _, _, rfl⟩
                    exact hasBreakStmt_false_no_break fuel prog kind slices env mem chosen e2 m2 c2 fl2 hcb hc2
              cases hv : rs.1 with
              | structVal _ => simp [hv] at hev
              | voidVal => simp [hv] at hev
              | scalar b =>
                  simp only [hv] at hev
                  cases hfa : findArm arms b.toNat with
                  | some chosen =>
                      simp only [hfa] at hev
                      exact hrun chosen covMatch (hasBreakArms_findArm arms b.toNat chosen hnb.1 hfa) hev
                  | none =>
                      simp only [hfa] at hev
                      exact hrun defaultS covMatchDefault hnb.2 hev
              | enumVal tag _ =>
                  simp only [hv] at hev
                  cases hfa : findArm arms tag with
                  | some chosen =>
                      simp only [hfa] at hev
                      exact hrun chosen covMatch (hasBreakArms_findArm arms tag chosen hnb.1 hfa) hev
                  | none =>
                      simp only [hfa] at hev
                      exact hrun defaultS covMatchDefault hnb.2 hev

end WrelaSpec
