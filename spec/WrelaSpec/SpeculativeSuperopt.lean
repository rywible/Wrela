/-
  WrelaSpec.SpeculativeSuperopt — Phase 14 Speculative Proof-Carrying Superoptimization.

  TRUSTED module (zero `sorry`, zero extra axioms beyond Lean core
  `{propext, Quot.sound, Classical.choice}`).

  Provides:
  1. `SpeculativeRule`: `(exactExpr, fastExpr, syndromeExpr, rnsModuli)` triple.
  2. `mkSpeculativeRegion`: emits RVSDG `gamma (eq syndrome 0) (assign dst fast) (assign dst exact)`.
  3. `speculativeGuardOk` + `mkSpeculativeRegion_refines`: universal RVSDG region refinement
     whenever `syndrome = 0 -> fast = exact` and `syndrome` evaluates cleanly.
  4. `SpecSyndromeCert` + `checkSpecSyndromeCert` + `checkSpecSyndromeCert_sound`:
     decidable RNS-plus-overflow bitmask certificate checker covering 8-bit, 16-bit, and
     32-bit lane widths with canonical coprime RNS moduli `{251, 253, 255}`.
  5. `synthesizeSpecCert` + `synthesizeSpecCert_valid`: linear-time pattern recognizer
     used by `Tier2Rule.speculativeFastPath` in `RewriteRules.lean` and `CompileProd.lean`.
  6. Universal BitVec 128 SWAR speculative theorem (`spec_swar_i8x16_sound`) and
     RNS `{251, 253, 255}` CRT injectivity (`rns_crt_injective_251_253_255`).
-/
import WrelaSpec.FrontierAlgebra

namespace WrelaSpec

/-! ## 1. Core Speculative Rule & Universal RVSDG Refinement -/

/-- Speculative superoptimization rule pairing an exact kernel expression with a
    fast speculative expression, a pure integer `SpecSyndrome` guard expression,
    and the canonical RNS modulus basis. -/
structure SpeculativeRule where
  exactExpr : RvsdgExpr
  fastExpr : RvsdgExpr
  syndromeExpr : RvsdgExpr
  rnsModuli : List Nat
  deriving DecidableEq, Repr, Inhabited

/-- Emit the guarded speculative RVSDG region:
    `if (syndrome == 0) { dst = fast; } else { dst = exact; }`. -/
def mkSpeculativeRegion (r : SpeculativeRule) (dst : String) : RvsdgRegion :=
  .gamma (.binop .i32 .eq r.syndromeExpr (.lit .i32 0))
    (.assign dst r.fastExpr)
    (.assign dst r.exactExpr)

/-- Semantic guard soundness predicate: whenever `exactExpr` evaluates cleanly,
    `syndromeExpr` evaluates cleanly to a scalar `bs`, and whenever `bs = 0`
    (interpreted as `i32`), `fastExpr` evaluates to the exact same value `v`. -/
def speculativeGuardOk (r : SpeculativeRule) : Prop :=
  ∀ (kind : FnKind) (slices : List SliceRef) (env : Env) (mem : Mem) (v : Val) (cE : CovMask),
    evalRvsdgExpr kind slices env mem r.exactExpr = some (v, cE) →
    ∃ (bs : BitVec 128) (cS : CovMask),
      evalRvsdgExpr kind slices env mem r.syndromeExpr = some (.scalar bs, cS) ∧
      (Val.toIntOf .i32 bs = 0 →
        ∃ cF, evalRvsdgExpr kind slices env mem r.fastExpr = some (v, cF))

/-- Universal RVSDG soundness of speculative execution: if `speculativeGuardOk r`
    holds, replacing `assign dst r.exactExpr` with `mkSpeculativeRegion r dst`
    preserves exact operational semantics for EVERY input state and bit pattern. -/
theorem mkSpeculativeRegion_refines (r : SpeculativeRule) (dst : String)
    (hok : speculativeGuardOk r) :
    RegionRefines (.assign dst r.exactExpr) (mkSpeculativeRegion r dst) := by
  intro prog fuel kind slices env mem e' m' c1 fl h1
  unfold evalRvsdgRegion liftRegion at h1
  cases fuel with
  | zero => simp [evalStmt] at h1
  | succ f0 =>
      simp only [evalStmt] at h1
      cases hev : evalExpr kind slices env mem (liftExpr r.exactExpr) with
      | none => simp [hev] at h1
      | some pE =>
          rcases pE with ⟨v, cE⟩
          simp only [hev, Option.some.injEq, Prod.mk.injEq] at h1
          obtain ⟨he', hm', _, hfl⟩ := h1
          subst he'; subst hm'; subst hfl
          have hevR : evalRvsdgExpr kind slices env mem r.exactExpr = some (v, cE) := hev
          obtain ⟨bs, cS, hsR, hzero⟩ := hok kind slices env mem v cE hevR
          have hs : evalExpr kind slices env mem (liftExpr r.syndromeExpr) = some (.scalar bs, cS) := hsR
          have hz0 : Val.toIntOf .i32 (0 : BitVec 128) = 0 := by
            unfold Val.toIntOf Val.toSigned Val.maskToWidth
            simp [Ty.scalarWidth, Ty.isSigned]
          have hof0 : Val.ofTy .i32 0 = some (.scalar 0) := by
            simp [Val.ofTy, Ty.scalarWidth, Val.maskToWidth]
          by_cases hcond : Val.toIntOf .i32 bs = 0
          · obtain ⟨cF, hfR⟩ := hzero hcond
            have hf : evalExpr kind slices env mem (liftExpr r.fastExpr) = some (v, cF) := hfR
            refine ⟨f0 + 2, ((cS ||| 0 ||| 0) ||| cF), ?_⟩
            unfold evalRvsdgRegion mkSpeculativeRegion
            simp only [evalStmt, liftRegion, liftExpr, evalExpr, hs, hof0, scalarOf, evalBinop, hcond, hz0,
              ↓reduceIte, show (1 : BitVec 128) ≠ 0 by decide, hf]
          · refine ⟨f0 + 2, ((cS ||| 0 ||| 0) ||| cE), ?_⟩
            unfold evalRvsdgRegion mkSpeculativeRegion
            simp only [evalStmt, liftRegion, liftExpr, evalExpr, hs, hof0, scalarOf, evalBinop, hcond, hz0,
              ↓reduceIte, hev]

/-! ## 2. Canonical Coprime RNS `{251, 253, 255}` CRT Injectivity -/

/-- Canonical Phase 14 RNS coprime modulus list (`251 * 253 * 255 = 16,193,265`). -/
def rnsModuliCanonical : List Nat := [251, 253, 255]

def rnsCanonicalProduct : Nat := 251 * 253 * 255

private theorem dvd_of_mod_eq_nat {m a b : Nat} (hle : a ≤ b) (h : a % m = b % m) :
    m ∣ (b - a) := by
  have h1 : a = m * (a / m) + a % m := (Nat.div_add_mod a m).symm
  have h2 : b = m * (b / m) + b % m := (Nat.div_add_mod b m).symm
  have hq : a / m ≤ b / m := Nat.div_le_div_right hle
  refine ⟨b / m - a / m, ?_⟩
  rw [Nat.mul_sub_left_distrib]
  omega

private theorem mul_dvd_of_bezout {p q u v d : Nat}
    (hbez : u * p = v * q + 1) (hp : p ∣ d) (hq : q ∣ d) : (p * q) ∣ d := by
  obtain ⟨kp, hkp⟩ := hp
  obtain ⟨kq, hkq⟩ := hq
  refine ⟨u * kq - v * kp, ?_⟩
  have h1 : (p * q) * (u * kq) = (u * p) * (q * kq) := by
    calc (p * q) * (u * kq)
        = p * (q * (u * kq)) := Nat.mul_assoc _ _ _
      _ = p * (u * (q * kq)) := by rw [Nat.mul_left_comm q u kq]
      _ = (p * u) * (q * kq) := (Nat.mul_assoc _ _ _).symm
      _ = (u * p) * (q * kq) := by rw [Nat.mul_comm p u]
  have h2 : (p * q) * (v * kp) = (v * q) * (p * kp) := by
    calc (p * q) * (v * kp)
        = (q * p) * (v * kp) := by rw [Nat.mul_comm p q]
      _ = q * (p * (v * kp)) := Nat.mul_assoc _ _ _
      _ = q * (v * (p * kp)) := by rw [Nat.mul_left_comm p v kp]
      _ = (q * v) * (p * kp) := (Nat.mul_assoc _ _ _).symm
      _ = (v * q) * (p * kp) := by rw [Nat.mul_comm q v]
  rw [Nat.mul_sub_left_distrib, h1, h2, ← hkp, ← hkq, hbez, Nat.add_mul, Nat.one_mul]
  omega

/-- CRT uniqueness over the canonical coprime RNS moduli `{251, 253, 255}`:
    two non-negative integers below `16,193,265` with identical residues mod
    `251`, `253`, and `255` are bit-for-bit equal. -/
theorem rns_crt_injective_251_253_255 (a b : Nat)
    (ha : a < rnsCanonicalProduct) (hb : b < rnsCanonicalProduct)
    (h251 : a % 251 = b % 251) (h253 : a % 253 = b % 253) (h255 : a % 255 = b % 255) :
    a = b := by
  have hbez12 : 126 * 251 = 125 * 253 + 1 := by omega
  have hbez123 : 32 * (251 * 253) = 7969 * 255 + 1 := by omega
  have hstep : ∀ x y : Nat, x < rnsCanonicalProduct → y < rnsCanonicalProduct →
      x ≤ y → x % 251 = y % 251 → x % 253 = y % 253 → x % 255 = y % 255 → x = y := by
    intro x y hx hy hle hm1 hm2 hm3
    have hd1 : 251 ∣ (y - x) := dvd_of_mod_eq_nat hle hm1
    have hd2 : 253 ∣ (y - x) := dvd_of_mod_eq_nat hle hm2
    have hd3 : 255 ∣ (y - x) := dvd_of_mod_eq_nat hle hm3
    have hd12 : (251 * 253) ∣ (y - x) := mul_dvd_of_bezout hbez12 hd1 hd2
    have hd123 : rnsCanonicalProduct ∣ (y - x) := by
      simpa [rnsCanonicalProduct] using mul_dvd_of_bezout hbez123 hd12 hd3
    obtain ⟨k, hk⟩ := hd123
    cases k with
    | zero =>
        rw [Nat.mul_zero] at hk
        exact Nat.le_antisymm hle (Nat.sub_eq_zero_iff_le.mp hk)
    | succ k' =>
        have hge : rnsCanonicalProduct ≤ rnsCanonicalProduct * (k' + 1) :=
          Nat.le_mul_of_pos_right _ (Nat.succ_pos k')
        exact False.elim (Nat.not_lt_of_ge hge (hk ▸ Nat.lt_of_le_of_lt (Nat.sub_le y x) hy))
  by_cases hle : a ≤ b
  · exact hstep a b ha hb hle h251 h253 h255
  · exact (hstep b a hb ha (Nat.le_of_not_ge hle) h251.symm h253.symm h255.symm).symm

/-! ## 3. Bit-Vector Lemmas for Speculative 8/16/32-Bit & Magic-Div Guards -/

/-- High-17-bit mask `0xFFFF_8000` (`-32768` as `i32`). When `x & (-32768) = 0`,
    the signed 32-bit value of `x` is guaranteed to lie in `[0, 32767]`. -/
def maskHigh17I32 : BitVec 128 := BitVec.ofNat 128 0xFFFF8000

private theorem maskHigh17_bit (i : Nat) (h1 : 15 ≤ i) (h2 : i < 32) :
    maskHigh17I32.getLsbD i = true := by
  have hall : ∀ k : Fin 32, 15 ≤ k.val → maskHigh17I32.getLsbD k.val = true := by decide
  exact hall ⟨i, h2⟩ h1

private theorem maskLow15_bit (i : Nat) (h : i < 15) :
    (BitVec.ofNat 128 32767).toNat.testBit i = true := by
  have hall : ∀ k : Fin 15, (BitVec.ofNat 128 32767).toNat.testBit k.val = true := by decide
  exact hall ⟨i, h⟩

private theorem clampPack_i32_nonneg (k : Nat) (hk : k < 2 ^ 31) :
    BitVec.ofNat 128 (clampPack 32 true (k : Int)).toNat = BitVec.ofNat 128 k := by
  unfold clampPack
  simp only [show (32 : Nat) ≠ 0 by decide, ↓reduceIte]
  have hcl : max (-(2 ^ (32 - 1) : Int)) (min (2 ^ (32 - 1) - 1 : Int) (k : Int)) = (k : Int) := by omega
  rw [hcl]
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_ofNat, BitVec.toNat_ofInt]
  have hmod : (k : Int) % ((2 ^ 32 : Nat) : Int) = (k : Int) := by omega
  rw [hmod]
  have hk128 : k < 2 ^ 128 := by omega
  simp [Nat.mod_eq_of_lt hk128]

theorem maskHigh17_zero_implies_range (bx : BitVec 128)
    (hz : Val.toIntOf .i32 (Val.maskToWidth 32 (bx &&& Val.maskToWidth 32 maskHigh17I32)) = 0) :
    (Val.maskToWidth 32 bx).toNat < 32768 ∧
    Val.toIntOf .i32 bx = ((Val.maskToWidth 32 bx).toNat : Int) ∧
    Val.maskToWidth 32 (bx &&& Val.maskToWidth 32 (BitVec.ofNat 128 32767)) =
      Val.maskToWidth 32 bx := by
  have hm_mask : Val.maskToWidth 32 maskHigh17I32 = maskHigh17I32 := by decide
  rw [hm_mask] at hz
  have hm0 : (Val.maskToWidth 32 (bx &&& maskHigh17I32)).toNat = 0 := by
    unfold Val.toIntOf Val.toSigned at hz
    dsimp only [Ty.scalarWidth, Ty.isSigned] at hz
    simp only [show (32 : Nat) ≠ 0 by decide, ↓reduceIte] at hz
    have hid : Val.maskToWidth 32 (Val.maskToWidth 32 (bx &&& maskHigh17I32)) =
        Val.maskToWidth 32 (bx &&& maskHigh17I32) := by
      unfold Val.maskToWidth; apply BitVec.eq_of_toNat_eq; simp only [BitVec.toNat_ofNat]
      have h1 : (bx &&& maskHigh17I32).toNat % 2 ^ 32 < 2 ^ 32 := Nat.mod_lt _ (by decide)
      have h2 : (bx &&& maskHigh17I32).toNat % 2 ^ 32 < 2 ^ 128 := Nat.lt_trans h1 (by decide)
      rw [Nat.mod_eq_of_lt h2, Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2]
    rw [hid] at hz
    by_cases hltS : (Val.maskToWidth 32 (bx &&& maskHigh17I32)).toNat < 2 ^ (32 - 1)
    · simp only [hltS, ↓reduceIte] at hz; omega
    · simp only [hltS, ↓reduceIte] at hz
      have hlt32 : (Val.maskToWidth 32 (bx &&& maskHigh17I32)).toNat < 2 ^ 32 := by
        unfold Val.maskToWidth; rw [BitVec.toNat_ofNat]
        exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) (Nat.mod_lt _ (by decide))
      omega
  have hbits_hi : ∀ i : Nat, 15 ≤ i → i < 32 → (Val.maskToWidth 32 bx).getLsbD i = false := by
    intro i hi1 hi2
    have h0 : (Val.maskToWidth 32 (bx &&& maskHigh17I32)).getLsbD i = false := by
      have heq : Val.maskToWidth 32 (bx &&& maskHigh17I32) = 0#128 :=
        BitVec.eq_of_toNat_eq (by simpa using hm0)
      rw [heq]; simp
    have hget : ∀ (b : BitVec 128) (k : Nat), k < 32 →
        (Val.maskToWidth 32 b).getLsbD k = b.getLsbD k := by
      intro b k hk
      unfold Val.maskToWidth; rw [BitVec.getLsbD_ofNat]
      have hk128 : k < 128 := by omega
      simp only [hk128, decide_true, Bool.true_and, Nat.testBit_mod_two_pow, hk, BitVec.getLsbD]
    rw [hget (bx &&& maskHigh17I32) i hi2, BitVec.getLsbD_and, maskHigh17_bit i hi1 hi2, Bool.and_true] at h0
    rw [hget bx i hi2]; exact h0
  have hlt32k : (Val.maskToWidth 32 bx).toNat < 32768 := by
    have hlt32 : (Val.maskToWidth 32 bx).toNat < 2 ^ 32 := by
      unfold Val.maskToWidth; rw [BitVec.toNat_ofNat]
      exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) (Nat.mod_lt _ (by decide))
    have hdiv0 : (Val.maskToWidth 32 bx).toNat / 2 ^ 15 = 0 := by
      apply Nat.eq_of_testBit_eq; intro j
      rw [Nat.zero_testBit, Nat.testBit_div_two_pow]
      by_cases hj : 15 + j < 32
      · have hb := hbits_hi (15 + j) (by omega) hj
        simpa [BitVec.getLsbD, Nat.add_comm] using hb
      · exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hlt32 (Nat.pow_le_pow_right (by decide) (by omega)))
    have hdm := Nat.div_add_mod (Val.maskToWidth 32 bx).toNat (2 ^ 15)
    have hmod_lt : (Val.maskToWidth 32 bx).toNat % 2 ^ 15 < 32768 := Nat.mod_lt _ (by decide)
    omega
  have htoInt : Val.toIntOf .i32 bx = ((Val.maskToWidth 32 bx).toNat : Int) := by
    unfold Val.toIntOf Val.toSigned
    simp only [Ty.scalarWidth, Ty.isSigned, show (32 : Nat) ≠ 0 by decide, ↓reduceIte]
    have hltS : (Val.maskToWidth 32 bx).toNat < 2 ^ (32 - 1) := by omega
    simp [hltS]
  have hlow : Val.maskToWidth 32 (bx &&& Val.maskToWidth 32 (BitVec.ofNat 128 32767)) =
      Val.maskToWidth 32 bx := by
    have hm32k : Val.maskToWidth 32 (BitVec.ofNat 128 32767) = BitVec.ofNat 128 32767 := by decide
    rw [hm32k]
    apply BitVec.eq_of_getLsbD_eq; intro i hi
    unfold Val.maskToWidth
    rw [BitVec.getLsbD_ofNat, BitVec.getLsbD_ofNat]
    simp only [hi, decide_true, Bool.true_and, Nat.testBit_mod_two_pow]
    by_cases h32 : i < 32
    · simp only [h32, decide_true, Bool.true_and]
      have htb : (bx &&& BitVec.ofNat 128 32767).toNat.testBit i =
          (bx.toNat.testBit i && (BitVec.ofNat 128 32767).toNat.testBit i) := by
        simp
      rw [htb]
      by_cases h15 : i < 15
      · rw [maskLow15_bit i h15, Bool.and_true]
      · have hbx0 : bx.toNat.testBit i = false := by
          have hb := hbits_hi i (by omega) h32
          unfold Val.maskToWidth at hb
          rw [BitVec.getLsbD_ofNat] at hb
          simp only [hi, decide_true, Bool.true_and, Nat.testBit_mod_two_pow, h32] at hb
          exact hb
        rw [hbx0, Bool.false_and]
    · simp [h32]
  exact ⟨hlt32k, htoInt, hlow⟩

private theorem maskLow15_of_lt (bx : BitVec 128) (hlo : (Val.maskToWidth 32 bx).toNat < 32768) :
    Val.maskToWidth 32 (bx &&& Val.maskToWidth 32 (BitVec.ofNat 128 32767)) =
      Val.maskToWidth 32 bx := by
  have hm32k : Val.maskToWidth 32 (BitVec.ofNat 128 32767) = BitVec.ofNat 128 32767 := by decide
  rw [hm32k]
  apply BitVec.eq_of_getLsbD_eq; intro i hi
  unfold Val.maskToWidth
  rw [BitVec.getLsbD_ofNat, BitVec.getLsbD_ofNat]
  simp only [hi, decide_true, Bool.true_and, Nat.testBit_mod_two_pow]
  by_cases h32 : i < 32
  · simp only [h32, decide_true, Bool.true_and]
    have htb : (bx &&& BitVec.ofNat 128 32767).toNat.testBit i =
        (bx.toNat.testBit i && (BitVec.ofNat 128 32767).toNat.testBit i) := by
      simp
    rw [htb]
    by_cases h15 : i < 15
    · rw [maskLow15_bit i h15, Bool.and_true]
    · have hbx0 : bx.toNat.testBit i = false := by
        have hlt_pow : (Val.maskToWidth 32 bx).toNat < 2 ^ i :=
          Nat.lt_of_lt_of_le hlo (Nat.pow_le_pow_right (by decide : 0 < 2) (show 15 ≤ i by omega))
        have hb0 := Nat.testBit_lt_two_pow hlt_pow
        unfold Val.maskToWidth at hb0
        rw [BitVec.toNat_ofNat] at hb0
        have h128 : bx.toNat % 2 ^ 32 < 2 ^ 128 := Nat.lt_trans (Nat.mod_lt _ (by decide)) (by decide)
        rw [Nat.mod_eq_of_lt h128, Nat.testBit_mod_two_pow] at hb0
        simpa [h32] using hb0
      rw [hbx0, Bool.false_and]
  · simp [h32]

private theorem toIntOf_i32_ofNat_lt (k : Nat) (hk : k < 2 ^ 31) :
    Val.toIntOf .i32 (BitVec.ofNat 128 k) = (k : Int) := by
  unfold Val.toIntOf Val.toSigned Val.maskToWidth
  have hk32 : k < 2 ^ 32 := by omega
  have hk128 : k < 2 ^ 128 := by omega
  simp only [Ty.scalarWidth, Ty.isSigned, show (32 : Nat) ≠ 0 by decide, ↓reduceIte,
    BitVec.toNat_ofNat, Nat.mod_eq_of_lt hk128, Nat.mod_eq_of_lt hk32]
  have hltS : k < 2 ^ (32 - 1) := by omega
  simp [hltS]

private theorem toIntOf_i32_mask_ofNat_lt (k : Nat) (hk : k < 2 ^ 31) :
    Val.toIntOf .i32 (Val.maskToWidth 32 (BitVec.ofNat 128 k)) = (k : Int) := by
  have hm : Val.maskToWidth 32 (BitVec.ofNat 128 k) = BitVec.ofNat 128 k := by
    unfold Val.maskToWidth; apply BitVec.eq_of_toNat_eq
    have hk32 : k < 2 ^ 32 := by omega
    have hk128 : k < 2 ^ 128 := by omega
    simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hk128, Nat.mod_eq_of_lt hk32]
  rw [hm]; exact toIntOf_i32_ofNat_lt k hk

private theorem evalBinop_i32_div_nat (bx : BitVec 128) (d : Nat)
    (hd_pos : 0 < d) (hd_lt : d < 2 ^ 31) (hlo : (Val.maskToWidth 32 bx).toNat < 32768) :
    (evalBinop .i32 .div bx (Val.maskToWidth 32 (BitVec.ofNat 128 d))).1 =
      BitVec.ofNat 128 ((Val.maskToWidth 32 bx).toNat / d) := by
  have hx_int : Val.toIntOf .i32 bx = ((Val.maskToWidth 32 bx).toNat : Int) := by
    unfold Val.toIntOf Val.toSigned
    simp only [Ty.scalarWidth, Ty.isSigned, show (32 : Nat) ≠ 0 by decide, ↓reduceIte]
    have hltS : (Val.maskToWidth 32 bx).toNat < 2 ^ (32 - 1) := by omega
    simp [hltS]
  simp only [evalBinop, safeDiv, Ty.scalarWidth, Ty.isSigned, Ty.isScalar, Ty.fracBits,
    hx_int, toIntOf_i32_mask_ofNat_lt d hd_lt, show (32 : Nat) ≠ 0 by decide,
    Bool.not_true, Bool.false_eq_true, ↓reduceIte, Int.pow_zero, Int.mul_one]
  have hd_ne : (d : Int) ≠ 0 := by omega
  simp only [hd_ne, ↓reduceIte]
  have hediv : (((Val.maskToWidth 32 bx).toNat : Int) / (d : Int)) =
      (((Val.maskToWidth 32 bx).toNat / d : Nat) : Int) := rfl
  rw [hediv]
  exact clampPack_i32_nonneg _ (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) (by omega))

/-- Exact signed `i32` magic division over `[0, 32768)` certified by `MagicDivCert`. -/
theorem evalBinop_i32_div_eq_magic15 (bx : BitVec 128) (d m s : Nat)
    (hd_pos : 0 < d) (hd_lt : d < 2 ^ 31)
    (hm_lt : 32767 * m < 2 ^ 31) (hs_lt : s < 32)
    (hcert : checkMagicDivCert { d := d, m := m, s := s, bound := 32768 } = true)
    (hlo : (Val.maskToWidth 32 bx).toNat < 32768) :
    let masked := Val.maskToWidth 32 (bx &&& Val.maskToWidth 32 (BitVec.ofNat 128 32767))
    let prod := (evalBinop .i32 .mul masked (Val.maskToWidth 32 (BitVec.ofNat 128 m))).1
    let quot := (evalBinop .i32 .shr prod (Val.maskToWidth 32 (BitVec.ofNat 128 s))).1
    quot = (evalBinop .i32 .div bx (Val.maskToWidth 32 (BitVec.ofNat 128 d))).1 := by
  intro masked prod quot
  have hmask_eq : masked = BitVec.ofNat 128 (Val.maskToWidth 32 bx).toNat := by
    dsimp only [masked]; rw [maskLow15_of_lt bx hlo]
    apply BitVec.eq_of_toNat_eq; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
  have hm_lt31 : m < 2 ^ 31 := by omega
  have hprod_lt : (Val.maskToWidth 32 bx).toNat * m < 2 ^ 31 := by
    calc (Val.maskToWidth 32 bx).toNat * m ≤ 32767 * m := Nat.mul_le_mul_right m (by omega)
      _ < 2 ^ 31 := hm_lt
  have hprod_eq : prod = BitVec.ofNat 128 ((Val.maskToWidth 32 bx).toNat * m) := by
    dsimp only [prod]; rw [hmask_eq]
    simp only [evalBinop, fixMul, Ty.scalarWidth, Ty.isSigned, Ty.isScalar, Ty.fracBits,
      show (32 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
      toIntOf_i32_ofNat_lt _ (show (Val.maskToWidth 32 bx).toNat < 2 ^ 31 by omega),
      toIntOf_i32_mask_ofNat_lt m hm_lt31, Int.pow_zero, Int.ediv_one]
    have hmul_cast : (((Val.maskToWidth 32 bx).toNat : Int) * (m : Int)) =
        (((Val.maskToWidth 32 bx).toNat * m : Nat) : Int) := rfl
    rw [hmul_cast]
    exact clampPack_i32_nonneg _ hprod_lt
  have hquot_val : quot = BitVec.ofNat 128 (((Val.maskToWidth 32 bx).toNat * m) / 2 ^ s) := by
    dsimp only [quot]; rw [hprod_eq]
    simp only [evalBinop, Ty.scalarWidth, Ty.isSigned, ↓reduceIte]
    have hs_toNat : (Val.maskToWidth 32 (BitVec.ofNat 128 s)).toNat % max 32 1 = s := by
      unfold Val.maskToWidth
      have hs32 : s < 2 ^ 32 := by omega
      have hs128 : s < 2 ^ 128 := by omega
      simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hs128, Nat.mod_eq_of_lt hs32]
      exact Nat.mod_eq_of_lt (by omega)
    rw [hs_toNat, toIntOf_i32_ofNat_lt _ hprod_lt]
    have hshr : ((((Val.maskToWidth 32 bx).toNat * m : Nat) : Int) >>> s) =
        ((((Val.maskToWidth 32 bx).toNat * m) / 2 ^ s : Nat) : Int) := by
      rw [Int.shiftRight_eq_div_pow]; rfl
    rw [hshr]
    exact clampPack_i32_nonneg _ (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) hprod_lt)
  rw [hquot_val, evalBinop_i32_div_nat bx d hd_pos hd_lt hlo,
      magicDiv_sound { d := d, m := m, s := s, bound := 32768 } hcert _ hlo]

/-- Exact signed `i32` magic remainder over `[0, 32768)` certified by `MagicDivCert`. -/
theorem evalBinop_i32_rem_eq_magic15 (bx : BitVec 128) (d m s : Nat)
    (hd_pos : 0 < d) (hd_lt : d < 2 ^ 31)
    (hm_lt : 32767 * m < 2 ^ 31) (hs_lt : s < 32)
    (hcert : checkMagicDivCert { d := d, m := m, s := s, bound := 32768 } = true)
    (hlo : (Val.maskToWidth 32 bx).toNat < 32768) :
    let masked := Val.maskToWidth 32 (bx &&& Val.maskToWidth 32 (BitVec.ofNat 128 32767))
    let prod := (evalBinop .i32 .mul masked (Val.maskToWidth 32 (BitVec.ofNat 128 m))).1
    let quot := (evalBinop .i32 .shr prod (Val.maskToWidth 32 (BitVec.ofNat 128 s))).1
    let qd := (evalBinop .i32 .mul quot (Val.maskToWidth 32 (BitVec.ofNat 128 d))).1
    let rem := (evalBinop .i32 .sub masked qd).1
    rem = (evalBinop .i32 .rem bx (Val.maskToWidth 32 (BitVec.ofNat 128 d))).1 := by
  intro masked prod quot qd rem
  have hq_eq : quot = BitVec.ofNat 128 ((Val.maskToWidth 32 bx).toNat / d) := by
    dsimp only [quot, prod, masked]
    rw [evalBinop_i32_div_eq_magic15 bx d m s hd_pos hd_lt hm_lt hs_lt hcert hlo,
        evalBinop_i32_div_nat bx d hd_pos hd_lt hlo]
  have hmask_eq : masked = BitVec.ofNat 128 (Val.maskToWidth 32 bx).toNat := by
    dsimp only [masked]; rw [maskLow15_of_lt bx hlo]
    apply BitVec.eq_of_toNat_eq; rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
  have hqd_le : ((Val.maskToWidth 32 bx).toNat / d) * d ≤ (Val.maskToWidth 32 bx).toNat := by
    rw [Nat.mul_comm]; exact Nat.mul_div_le _ _
  have hqd_eq : qd = BitVec.ofNat 128 (((Val.maskToWidth 32 bx).toNat / d) * d) := by
    dsimp only [qd]; rw [hq_eq]
    simp only [evalBinop, fixMul, Ty.scalarWidth, Ty.isSigned, Ty.isScalar, Ty.fracBits,
      show (32 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
      toIntOf_i32_mask_ofNat_lt d hd_lt, Int.pow_zero, Int.ediv_one]
    rw [toIntOf_i32_ofNat_lt _ (Nat.lt_of_le_of_lt (Nat.div_le_self _ _) (by omega))]
    have hmul_cast : ((((Val.maskToWidth 32 bx).toNat / d : Nat) : Int) * (d : Int)) =
        ((((Val.maskToWidth 32 bx).toNat / d) * d : Nat) : Int) := rfl
    rw [hmul_cast]
    exact clampPack_i32_nonneg _ (by omega)
  have hrem_nat : rem = BitVec.ofNat 128 ((Val.maskToWidth 32 bx).toNat % d) := by
    dsimp only [rem]; rw [hmask_eq, hqd_eq]
    simp only [evalBinop, satSub, Ty.scalarWidth, Ty.isSigned, Ty.isScalar,
      show (32 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
      toIntOf_i32_ofNat_lt _ (show (Val.maskToWidth 32 bx).toNat < 2 ^ 31 by omega),
      toIntOf_i32_ofNat_lt _ (show ((Val.maskToWidth 32 bx).toNat / d) * d < 2 ^ 31 by omega)]
    have hsub_eq : (((Val.maskToWidth 32 bx).toNat : Int) -
        ((((Val.maskToWidth 32 bx).toNat / d) * d : Nat) : Int)) =
        (((Val.maskToWidth 32 bx).toNat % d : Nat) : Int) := by
      have hdm := Nat.div_add_mod (Val.maskToWidth 32 bx).toNat d
      have hc : ((Val.maskToWidth 32 bx).toNat / d) * d = d * ((Val.maskToWidth 32 bx).toNat / d) :=
        Nat.mul_comm _ _
      omega
    rw [hsub_eq]
    exact clampPack_i32_nonneg _ (Nat.lt_of_le_of_lt (Nat.mod_le _ _) (by omega))
  have hx_int : Val.toIntOf .i32 bx = ((Val.maskToWidth 32 bx).toNat : Int) := by
    unfold Val.toIntOf Val.toSigned
    simp only [Ty.scalarWidth, Ty.isSigned, show (32 : Nat) ≠ 0 by decide, ↓reduceIte]
    have hltS : (Val.maskToWidth 32 bx).toNat < 2 ^ (32 - 1) := by omega
    simp [hltS]
  have hex_rem : (evalBinop .i32 .rem bx (Val.maskToWidth 32 (BitVec.ofNat 128 d))).1 =
      BitVec.ofNat 128 ((Val.maskToWidth 32 bx).toNat % d) := by
    simp only [evalBinop, safeRem, Ty.scalarWidth, Ty.isSigned, Ty.isScalar,
      show (32 : Nat) ≠ 0 by decide, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
      hx_int, toIntOf_i32_mask_ofNat_lt d hd_lt]
    have hd_ne : (d : Int) ≠ 0 := by omega
    simp only [hd_ne, ↓reduceIte]
    have hemid : (((Val.maskToWidth 32 bx).toNat : Int) % (d : Int)) =
        (((Val.maskToWidth 32 bx).toNat % d : Nat) : Int) := rfl
    rw [hemid]
    exact clampPack_i32_nonneg _ (Nat.lt_of_le_of_lt (Nat.mod_le _ _) (by omega))
  rw [hrem_nat, hex_rem]

/-! ## 4. Universal 16-Lane `i8x16` SWAR Speculative Theorem -/

/-- 16-lane `i8x16` sign-extension speculative syndrome:
    zero iff EVERY one of the 16 signed 8-bit lanes of both `va` and `vb`
    lies in `[-64, 63]` (bit 7 == bit 6 in every byte), guaranteeing zero signed
    overflow across all 16 lanes simultaneously. -/
def specSwarI8x16Syndrome (va vb : BitVec 128) : BitVec 128 :=
  (((va ^^^ (va >>> 1)) ||| (vb ^^^ (vb >>> 1))) &&&
    BitVec.ofNat 128 0x40404040404040404040404040404040)

/-- Carry-free 16-lane SWAR wrapping byte addition (zero saturation logic). -/
def fastSwarAdd8 (va vb : BitVec 128) : BitVec 128 :=
  let m7f := BitVec.ofNat 128 0x7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f
  let m80 := BitVec.ofNat 128 0x80808080808080808080808080808080
  ((va &&& m7f) + (vb &&& m7f)) ^^^ ((va ^^^ vb) &&& m80)

private theorem byte_range_of_syndrome (x : Nat) (hx : x < 256)
    (hsx : ((x ^^^ (x / 2)) &&& 64) = 0) : x < 64 ∨ 192 ≤ x := by
  have h1 : ∀ a : Fin 16, ∀ b : Fin 16,
      let v := a.val * 16 + b.val
      ((v ^^^ (v / 2)) &&& 64) = 0 → (v < 64 ∨ 192 ≤ v) := by decide
  have h := h1 ⟨x / 16, by omega⟩ ⟨x % 16, Nat.mod_lt _ (by decide)⟩
  have heq : (x / 16) * 16 + x % 16 = x := by omega
  simp only [heq] at h
  exact h hsx

private theorem byte_satAdd8_eq_wrap_of_syndrome (a b : Nat) (ha : a < 256) (hb : b < 256)
    (hsa : ((a ^^^ (a / 2)) &&& 64) = 0) (hsb : ((b ^^^ (b / 2)) &&& 64) = 0) :
    satAddBV true (BitVec.ofNat 8 a) (BitVec.ofNat 8 b) =
      BitVec.ofNat 8 (((a % 128 + b % 128) ^^^ ((a ^^^ b) &&& 128)) % 256) := by
  have hra := byte_range_of_syndrome a ha hsa
  have hrb := byte_range_of_syndrome b hb hsb
  have hxor_hi : ∀ x y : Nat, x < 256 → y < 256 →
      (((x % 128 + y % 128) ^^^ ((x ^^^ y) &&& 128)) % 256) = (x + y) % 256 := by
    intro x y hx hy
    apply Nat.eq_of_testBit_eq; intro j
    rw [show (256 : Nat) = 2 ^ 8 by decide, Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow]
    by_cases hj8 : j < 8
    · simp only [hj8, decide_true, Bool.true_and, Nat.testBit_xor, Nat.testBit_and]
      by_cases hj7 : j < 7
      · have h128j : (128 : Nat).testBit j = false := by
          have hall : ∀ k : Fin 7, (128 : Nat).testBit k.val = false := by decide
          exact hall ⟨j, hj7⟩
        rw [h128j, Bool.and_false, Bool.xor_false]
        have hm1 : (x % 128 + y % 128) % 2 ^ 7 = (x + y) % 2 ^ 7 := by omega
        have ht1 := Nat.testBit_mod_two_pow (x % 128 + y % 128) 7 j
        have ht2 := Nat.testBit_mod_two_pow (x + y) 7 j
        rw [hm1] at ht1
        simp only [hj7, decide_true, Bool.true_and] at ht1 ht2
        rw [← ht1, ht2]
      · have hj_eq : j = 7 := by omega
        subst hj_eq
        have h128_7 : (128 : Nat).testBit 7 = true := by decide
        rw [h128_7, Bool.and_true]
        have htb7 : ∀ z : Nat, z.testBit 7 = decide ((z / 128) % 2 = 1) := by
          intro z
          have h := Nat.testBit_div_two_pow (x := z) (i := 0) (n := 7)
          rw [show (2 ^ 7 : Nat) = 128 by decide, Nat.testBit_zero] at h
          simpa [Nat.zero_add] using h.symm
        rw [htb7 (x % 128 + y % 128), htb7 x, htb7 y, htb7 (x + y)]
        have hcarry : ((x + y) / 128) % 2 =
            (((x % 128 + y % 128) / 128) + (x / 128) + (y / 128)) % 2 := by omega
        rw [hcarry]
        have hq0 : (x % 128 + y % 128) / 128 < 2 := by omega
        have hqx : x / 128 < 2 := by omega
        have hqy : y / 128 < 2 := by omega
        have hfin : ∀ c0 cx cy : Fin 2,
            (decide (c0.val % 2 = 1) ^^ (decide (cx.val % 2 = 1) ^^ decide (cy.val % 2 = 1))) =
              decide ((c0.val + cx.val + cy.val) % 2 = 1) := by decide
        exact hfin ⟨(x % 128 + y % 128) / 128, hq0⟩ ⟨x / 128, hqx⟩ ⟨y / 128, hqy⟩
    · simp [hj8]
  rw [hxor_hi a b ha hb]
  have hsum_bv : BitVec.ofNat 8 ((a + b) % 256) = BitVec.ofNat 8 a + BitVec.ofNat 8 b := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_add, BitVec.toNat_ofNat, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb, Nat.mod_mod]
  rw [hsum_bv]
  unfold satAddBV
  simp only [show (8 : Nat) ≠ 0 by decide, ↓reduceIte]
  have hmsb_of : ∀ x : Nat, x < 256 → (BitVec.ofNat 8 x).msb = decide (128 ≤ x) := by
    intro x hx
    rw [BitVec.msb_eq_getLsbD_last, BitVec.getLsbD_ofNat]
    simp only [show (8 - 1 : Nat) < 8 by decide, decide_true, Bool.true_and]
    have h := Nat.testBit_div_two_pow (x := x) (i := 0) (n := 7)
    rw [show (2 ^ 7 : Nat) = 128 by decide, Nat.testBit_zero] at h
    have hq : (x / 128) % 2 = if 128 ≤ x then 1 else 0 := by split <;> omega
    rw [show (8 - 1 : Nat) = 7 by decide, show (7 : Nat) = 0 + 7 by decide, ← h, hq]
    split <;> rename_i hge <;> simp [hge]
  have hmsb_sum : (BitVec.ofNat 8 a + BitVec.ofNat 8 b).msb = decide (128 ≤ (a + b) % 256) := by
    rw [← hsum_bv]; exact hmsb_of _ (Nat.mod_lt _ (by decide))
  rw [hmsb_of a ha, hmsb_of b hb, hmsb_sum]
  rcases hra with ha1 | ha2 <;> rcases hrb with hb1 | hb2
  · have h1 : ¬(128 ≤ a) := by omega
    have h2 : ¬(128 ≤ b) := by omega
    have h3 : ¬(128 ≤ (a + b) % 256) := by omega
    simp [h1, h2, h3]
  · have h1 : ¬(128 ≤ a) := by omega
    have h2 : 128 ≤ b := by omega
    simp [h1, h2]
  · have h1 : 128 ≤ a := by omega
    have h2 : ¬(128 ≤ b) := by omega
    simp [h1, h2]
  · have h1 : 128 ≤ a := by omega
    have h2 : 128 ≤ b := by omega
    have h3 : 128 ≤ (a + b) % 256 := by omega
    simp [h1, h2, h3]

private theorem encodeLE_getElem? : ∀ (n v k : Nat), k < n →
    (encodeLE n v)[k]? = some ((v / 2 ^ (8 * k)) % 256)
  | 0, _, _, hk => absurd hk (by omega)
  | n + 1, v, 0, _ => by simp [encodeLE]
  | n + 1, v, k + 1, hk => by
      simp only [encodeLE, List.getElem?_cons_succ]
      rw [encodeLE_getElem? n (v / 256) k (by omega)]
      congr 2
      rw [Nat.div_div_eq_div_mul]
      have hp : 256 * 2 ^ (8 * k) = 2 ^ (8 * (k + 1)) := by
        rw [Nat.mul_add, Nat.mul_one, Nat.pow_add, Nat.mul_comm]
      rw [hp]

private theorem decodeLE_byte : ∀ (l : List Nat) (k : Nat),
    (∀ x ∈ l, x < 256) → k < l.length →
    (decodeLE l / 2 ^ (8 * k)) % 256 = l.getD k 0
  | [], _, _, hk => absurd hk (by simp)
  | b :: bs, 0, h, _ => by
      have hb : b < 256 := h b (by simp)
      simp only [decodeLE, Nat.mul_zero, Nat.pow_zero, Nat.div_one, List.getD_cons_zero]
      rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hb]
  | b :: bs, k + 1, h, hk => by
      have hb : b < 256 := h b (by simp)
      have hpow : 2 ^ (8 * (k + 1)) = 256 * 2 ^ (8 * k) := by
        rw [Nat.mul_add, Nat.mul_one, Nat.pow_add, Nat.mul_comm]
      simp only [decodeLE, hpow, ← Nat.div_div_eq_div_mul, List.getD_cons_succ]
      have hdiv : (b + 256 * decodeLE bs) / 256 = decodeLE bs := by
        rw [Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt hb, Nat.zero_add]
      rw [hdiv]
      exact decodeLE_byte bs k (fun x hx => h x (by simp [hx])) (by simp at hk; omega)

/-- Universal 16-lane `i8x16` speculative SWAR soundness theorem:
    whenever `specSwarI8x16Syndrome va vb = 0`, carry-free wrapping 16-lane SWAR
    byte addition `fastSwarAdd8 va vb` equals `(evalLane .satAdd8 va vb).1`
    across ALL 16 lanes bit-for-bit. -/
theorem spec_swar_i8x16_sound (va vb : BitVec 128)
    (hs : specSwarI8x16Syndrome va vb = 0#128) :
    fastSwarAdd8 va vb = (evalLane .satAdd8 va vb).1 := by
  let m40 := BitVec.ofNat 128 0x40404040404040404040404040404040
  let m7f := BitVec.ofNat 128 0x7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f
  let m80 := BitVec.ofNat 128 0x80808080808080808080808080808080
  have hm40_bit : ∀ k : Nat, k < 16 → m40.getLsbD (8 * k + 6) = true := by
    intro k hk
    have hall : ∀ r : Fin 16, m40.getLsbD (8 * r.val + 6) = true := by decide
    exact hall ⟨k, hk⟩
  have hm7f_hi : ∀ k : Nat, k < 16 → m7f.getLsbD (8 * k + 7) = false := by
    intro k hk
    have hall : ∀ r : Fin 16, m7f.getLsbD (8 * r.val + 7) = false := by decide
    exact hall ⟨k, hk⟩
  have hm7f_lo : ∀ k j : Nat, k < 16 → j < 7 → m7f.getLsbD (8 * k + j) = true := by
    intro k j hk hj
    have hall : ∀ r : Fin 16, ∀ s : Fin 7, m7f.getLsbD (8 * r.val + s.val) = true := by decide
    exact hall ⟨k, hk⟩ ⟨j, hj⟩
  have hm80_hi : ∀ k : Nat, k < 16 → m80.getLsbD (8 * k + 7) = true := by
    intro k hk
    have hall : ∀ r : Fin 16, m80.getLsbD (8 * r.val + 7) = true := by decide
    exact hall ⟨k, hk⟩
  have hm80_lo : ∀ k j : Nat, k < 16 → j < 7 → m80.getLsbD (8 * k + j) = false := by
    intro k j hk hj
    have hall : ∀ r : Fin 16, ∀ s : Fin 7, m80.getLsbD (8 * r.val + s.val) = false := by decide
    exact hall ⟨k, hk⟩ ⟨j, hj⟩
  have hno_carry : ∀ m : Nat, m ≤ 16 →
      ((va &&& m7f).toNat % 2 ^ (8 * m)) + ((vb &&& m7f).toNat % 2 ^ (8 * m)) < 2 ^ (8 * m) := by
    intro m hm
    induction m with
    | zero => simp [Nat.mod_one]
    | succ m' ih =>
        have hm' : m' ≤ 16 := by omega
        have hm'_lt : m' < 16 := by omega
        have hsub := ih hm'
        let A := (va &&& m7f).toNat
        let B := (vb &&& m7f).toNat
        have hbyte_lt : ∀ v : BitVec 128, ((v &&& m7f).toNat / 2 ^ (8 * m')) % 256 < 128 := by
          intro v
          have hbit : (v &&& m7f).toNat.testBit (8 * m' + 7) = false := by
            have h2 := BitVec.getLsbD_and (x := v) (y := m7f) (i := 8 * m' + 7)
            rw [hm7f_hi m' hm'_lt, Bool.and_false] at h2
            simpa [BitVec.getLsbD] using h2
          have ht7 : (((v &&& m7f).toNat / 2 ^ (8 * m')) % 256).testBit 7 = false := by
            rw [show (256 : Nat) = 2 ^ 8 by decide, Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow,
                Nat.add_comm 7 (8 * m')]
            simp only [show (7 : Nat) < 8 by decide, decide_true, Bool.true_and]
            exact hbit
          have hdiv := Nat.testBit_div_two_pow (x := ((v &&& m7f).toNat / 2 ^ (8 * m')) % 256) (i := 0) (n := 7)
          rw [show (2 ^ 7 : Nat) = 128 by decide, Nat.testBit_zero, show (0 + 7 : Nat) = 7 by decide, ht7] at hdiv
          have hlt256 : ((v &&& m7f).toNat / 2 ^ (8 * m')) % 256 < 256 := Nat.mod_lt _ (by decide)
          have hq0 : (((v &&& m7f).toNat / 2 ^ (8 * m')) % 256 / 128) % 2 = 0 := by
            cases hmod : (((v &&& m7f).toNat / 2 ^ (8 * m')) % 256 / 128) % 2 with
            | zero => rfl
            | succ r =>
                have : r = 0 := by omega
                subst this; rw [hmod] at hdiv; simp at hdiv
          omega
        have hAl := hbyte_lt va
        have hBl := hbyte_lt vb
        have hdecomp : ∀ X : Nat, X % 2 ^ (8 * (m' + 1)) =
            ((X / 2 ^ (8 * m')) % 256) * 2 ^ (8 * m') + X % 2 ^ (8 * m') := by
          intro X
          have hp : 2 ^ (8 * (m' + 1)) = 2 ^ (8 * m') * 256 := by
            rw [Nat.mul_add, Nat.mul_one, Nat.pow_add]
          have hdiv_mod := Nat.div_add_mod (X % (2 ^ (8 * m') * 256)) (2 ^ (8 * m'))
          have h1 : (X % (2 ^ (8 * m') * 256)) / 2 ^ (8 * m') = (X / 2 ^ (8 * m')) % 256 := by
            rw [Nat.mod_mul_right_div_self]
          have h2 : (X % (2 ^ (8 * m') * 256)) % 2 ^ (8 * m') = X % 2 ^ (8 * m') := by
            rw [Nat.mod_mul_right_mod]
          rw [hp]; rw [h1, h2] at hdiv_mod
          rw [Nat.mul_comm _ (2 ^ (8 * m'))]; exact hdiv_mod.symm
        rw [hdecomp A, hdecomp B]
        have hpow : 2 ^ (8 * (m' + 1)) = 256 * 2 ^ (8 * m') := by
          rw [Nat.mul_add, Nat.mul_one, Nat.pow_add, Nat.mul_comm]
        have hmul_le : ((A / 2 ^ (8 * m')) % 256 + (B / 2 ^ (8 * m')) % 256) * 2 ^ (8 * m') ≤
            254 * 2 ^ (8 * m') := Nat.mul_le_mul_right _ (by
              change ((va &&& m7f).toNat / 2 ^ (8 * m')) % 256 + ((vb &&& m7f).toNat / 2 ^ (8 * m')) % 256 ≤ 254
              omega)
        rw [Nat.add_mul] at hmul_le
        have h256 : 254 * 2 ^ (8 * m') + 2 ^ (8 * m') < 256 * 2 ^ (8 * m') := by
          have hpos : 0 < 2 ^ (8 * m') := Nat.pow_pos (by decide)
          omega
        omega
  have hlane : ∀ k : Nat, k < 16 →
      ((fastSwarAdd8 va vb).toNat / 2 ^ (8 * k)) % 256 =
      (satAddBV true (BitVec.ofNat 8 ((va.toNat / 2 ^ (8 * k)) % 256))
                     (BitVec.ofNat 8 ((vb.toNat / 2 ^ (8 * k)) % 256))).toNat := by
    intro k hk
    let ak := (va.toNat / 2 ^ (8 * k)) % 256
    let bk := (vb.toNat / 2 ^ (8 * k)) % 256
    have hak : ak < 256 := Nat.mod_lt _ (by decide)
    have hbk : bk < 256 := Nat.mod_lt _ (by decide)
    have hbit_syn : (specSwarI8x16Syndrome va vb).getLsbD (8 * k + 6) = false := by
      rw [hs]; simp
    unfold specSwarI8x16Syndrome at hbit_syn
    rw [BitVec.getLsbD_and, hm40_bit k hk, Bool.and_true, BitVec.getLsbD_or,
      BitVec.getLsbD_xor, BitVec.getLsbD_xor, BitVec.getLsbD_ushiftRight,
      BitVec.getLsbD_ushiftRight] at hbit_syn
    have hba67 : va.getLsbD (8 * k + 6) = va.getLsbD (8 * k + 7) := by
      have h67 : (va.getLsbD (8 * k + 6) ^^ va.getLsbD (1 + (8 * k + 6))) = false := by
        cases h1 : (va.getLsbD (8 * k + 6) ^^ va.getLsbD (1 + (8 * k + 6))) <;> simp_all
      have h7 : 1 + (8 * k + 6) = 8 * k + 7 := by omega
      rw [h7] at h67
      cases h1 : va.getLsbD (8 * k + 6) <;> cases h2 : va.getLsbD (8 * k + 7) <;> simp_all
    have hbb67 : vb.getLsbD (8 * k + 6) = vb.getLsbD (8 * k + 7) := by
      have h67 : (vb.getLsbD (8 * k + 6) ^^ vb.getLsbD (1 + (8 * k + 6))) = false := by
        cases h1 : (vb.getLsbD (8 * k + 6) ^^ vb.getLsbD (1 + (8 * k + 6))) <;> simp_all
      have h7 : 1 + (8 * k + 6) = 8 * k + 7 := by omega
      rw [h7] at h67
      cases h1 : vb.getLsbD (8 * k + 6) <;> cases h2 : vb.getLsbD (8 * k + 7) <;> simp_all
    have hlane_tb : ∀ (v : BitVec 128) (j : Nat), j < 8 →
        ((v.toNat / 2 ^ (8 * k)) % 256).testBit j = v.getLsbD (8 * k + j) := by
      intro v j hj
      rw [show (256 : Nat) = 2 ^ 8 by decide, Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow,
          Nat.add_comm j (8 * k)]
      simp [hj, BitVec.getLsbD]
    have hsyn_lane : ∀ (v : BitVec 128), v.getLsbD (8 * k + 6) = v.getLsbD (8 * k + 7) →
        let x := (v.toNat / 2 ^ (8 * k)) % 256
        ((x ^^^ (x / 2)) &&& 64) = 0 := by
      intro v heq67 x
      apply Nat.eq_of_testBit_eq; intro j
      rw [Nat.zero_testBit, Nat.testBit_and]
      by_cases hj : j = 6
      · subst hj
        have h64 : (64 : Nat).testBit 6 = true := by decide
        rw [h64, Bool.and_true, Nat.testBit_xor]
        have hd : (x / 2).testBit 6 = x.testBit 7 := by
          have h := Nat.testBit_div_two_pow (x := x) (i := 6) (n := 1)
          simpa using h
        rw [hd, hlane_tb v 6 (by decide), hlane_tb v 7 (by decide), heq67]; simp
      · have h64 : (64 : Nat).testBit j = false := by
          by_cases hj8 : j < 8
          · have hall : ∀ r : Fin 8, r.val ≠ 6 → (64 : Nat).testBit r.val = false := by decide
            exact hall ⟨j, hj8⟩ hj
          · exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by decide : 64 < 2 ^ 8)
              (Nat.pow_le_pow_right (by decide) (by omega)))
        rw [h64, Bool.and_false]
    have hsat := byte_satAdd8_eq_wrap_of_syndrome ak bk hak hbk (hsyn_lane va hba67) (hsyn_lane vb hbb67)
    rw [hsat, BitVec.toNat_ofNat, Nat.mod_mod]
    have hsum_byte : (((va &&& m7f) + (vb &&& m7f)).toNat / 2 ^ (8 * k)) % 256 =
        (ak % 128 + bk % 128) % 256 := by
      have hnc16 := hno_carry 16 (by decide)
      have hncK := hno_carry k (by omega)
      have hsum_no_ov : (va &&& m7f).toNat + (vb &&& m7f).toNat < 2 ^ 128 := by
        have h1 : (va &&& m7f).toNat % 2 ^ 128 = (va &&& m7f).toNat := Nat.mod_eq_of_lt (va &&& m7f).isLt
        have h2 : (vb &&& m7f).toNat % 2 ^ 128 = (vb &&& m7f).toNat := Nat.mod_eq_of_lt (vb &&& m7f).isLt
        change (va &&& m7f).toNat % 2 ^ 128 + (vb &&& m7f).toNat % 2 ^ 128 < 2 ^ 128 at hnc16
        omega
      rw [BitVec.toNat_add, Nat.mod_eq_of_lt hsum_no_ov]
      have hdiv_add : ((va &&& m7f).toNat + (vb &&& m7f).toNat) / 2 ^ (8 * k) =
          (va &&& m7f).toNat / 2 ^ (8 * k) + (vb &&& m7f).toNat / 2 ^ (8 * k) := by
        have hp : 0 < 2 ^ (8 * k) := Nat.pow_pos (by decide)
        have hda := Nat.div_add_mod (va &&& m7f).toNat (2 ^ (8 * k))
        have hdb := Nat.div_add_mod (vb &&& m7f).toNat (2 ^ (8 * k))
        have hsum_eq : (va &&& m7f).toNat + (vb &&& m7f).toNat =
            ((va &&& m7f).toNat % 2 ^ (8 * k) + (vb &&& m7f).toNat % 2 ^ (8 * k)) +
            ((va &&& m7f).toNat / 2 ^ (8 * k) + (vb &&& m7f).toNat / 2 ^ (8 * k)) * 2 ^ (8 * k) := by
          rw [Nat.add_mul, Nat.mul_comm _ (2 ^ (8 * k)), Nat.mul_comm _ (2 ^ (8 * k))]; omega
        rw [hsum_eq, Nat.add_mul_div_right _ _ hp, Nat.div_eq_of_lt hncK, Nat.zero_add]
      rw [hdiv_add, Nat.add_mod]
      have hmask_lane : ∀ v : BitVec 128,
          ((v &&& m7f).toNat / 2 ^ (8 * k)) % 256 = ((v.toNat / 2 ^ (8 * k)) % 256) % 128 := by
        intro v
        apply Nat.eq_of_testBit_eq; intro j
        change ((v &&& m7f).toNat / 2 ^ (8 * k) % 2 ^ 8).testBit j =
            (v.toNat / 2 ^ (8 * k) % 2 ^ 8 % 2 ^ 7).testBit j
        rw [Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow,
            Nat.add_comm j (8 * k)]
        by_cases hj7 : j < 7
        · have hj8 : j < 8 := by omega
          simp only [hj8, hj7, decide_true, Bool.true_and]
          rw [Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow, Nat.add_comm j (8 * k)]
          simp only [hj8, decide_true, Bool.true_and]
          have h2 := BitVec.getLsbD_and (x := v) (y := m7f) (i := 8 * k + j)
          rw [hm7f_lo k j hk hj7, Bool.and_true] at h2
          simpa [BitVec.getLsbD] using h2
        · by_cases hj8 : j < 8
          · have hj_eq : j = 7 := by omega
            subst hj_eq
            simp only [show (7 : Nat) < 8 by decide, show ¬((7 : Nat) < 7) by decide,
              decide_true, decide_false, Bool.true_and, Bool.false_and]
            have h2 := BitVec.getLsbD_and (x := v) (y := m7f) (i := 8 * k + 7)
            rw [hm7f_hi k hk, Bool.and_false] at h2
            simpa [BitVec.getLsbD] using h2
          · simp [hj8, show ¬(j < 7) by omega]
      rw [hmask_lane va, hmask_lane vb]
    have hxor_byte : (((va ^^^ vb) &&& m80).toNat / 2 ^ (8 * k)) % 256 =
        ((ak ^^^ bk) &&& 128) := by
      apply Nat.eq_of_testBit_eq; intro j
      rw [show (256 : Nat) = 2 ^ 8 by decide, Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow,
          Nat.add_comm j (8 * k), Nat.testBit_and, Nat.testBit_xor]
      by_cases hj : j = 7
      · subst hj
        have h128 : (128 : Nat).testBit 7 = true := by decide
        simp only [h128, Bool.and_true, show (7 : Nat) < 8 by decide, decide_true, Bool.true_and]
        have h2 := BitVec.getLsbD_and (x := va ^^^ vb) (y := m80) (i := 8 * k + 7)
        rw [hm80_hi k hk, Bool.and_true, BitVec.getLsbD_xor] at h2
        rw [hlane_tb va 7 (by decide), hlane_tb vb 7 (by decide)]
        simpa [BitVec.getLsbD] using h2
      · have h128 : (128 : Nat).testBit j = false := by
          by_cases hj8 : j < 8
          · have hall : ∀ r : Fin 8, r.val ≠ 7 → (128 : Nat).testBit r.val = false := by decide
            exact hall ⟨j, hj8⟩ hj
          · exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (by decide : 128 < 2 ^ 8)
              (Nat.pow_le_pow_right (by decide) (by omega)))
        rw [h128, Bool.and_false]
        by_cases hj8 : j < 8
        · have hj7 : j < 7 := by omega
          simp only [hj8, decide_true, Bool.true_and]
          have h2 := BitVec.getLsbD_and (x := va ^^^ vb) (y := m80) (i := 8 * k + j)
          rw [hm80_lo k j hk hj7, Bool.and_false] at h2
          simpa [BitVec.getLsbD] using h2
        · simp [hj8]
    apply Nat.eq_of_testBit_eq; intro j
    rw [show (256 : Nat) = 2 ^ 8 by decide, Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow,
        Nat.testBit_div_two_pow, Nat.add_comm j (8 * k)]
    by_cases hj8 : j < 8
    · simp only [hj8, decide_true, Bool.true_and, Nat.testBit_xor]
      have hfs : (fastSwarAdd8 va vb).getLsbD (8 * k + j) =
          (((va &&& m7f) + (vb &&& m7f)).getLsbD (8 * k + j) ^^
           (((va ^^^ vb) &&& m80).getLsbD (8 * k + j))) := by
        unfold fastSwarAdd8; exact BitVec.getLsbD_xor
      have h1 : (((va &&& m7f) + (vb &&& m7f)).toNat / 2 ^ (8 * k) % 256).testBit j =
          (((va &&& m7f) + (vb &&& m7f)).getLsbD (8 * k + j)) := by
        rw [show (256 : Nat) = 2 ^ 8 by decide, Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow,
            Nat.add_comm j (8 * k)]
        simp [hj8, BitVec.getLsbD]
      have h2 : (((va ^^^ vb) &&& m80).toNat / 2 ^ (8 * k) % 256).testBit j =
          (((va ^^^ vb) &&& m80).getLsbD (8 * k + j)) := by
        rw [show (256 : Nat) = 2 ^ 8 by decide, Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow,
            Nat.add_comm j (8 * k)]
        simp [hj8, BitVec.getLsbD]
      have h3 : ((ak % 128 + bk % 128) % 256).testBit j = (ak % 128 + bk % 128).testBit j := by
        rw [show (256 : Nat) = 2 ^ 8 by decide, Nat.testBit_mod_two_pow]; simp [hj8]
      rw [← h3, ← hsum_byte, ← hxor_byte, h1, h2]
      simpa [BitVec.getLsbD] using hfs
    · simp [hj8]
  -- Combine all 16 byte lanes to prove full 128-bit equality against `(evalLane .satAdd8 va vb).1`
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  let k := i / 8
  let j := i % 8
  have hk : k < 16 := by omega
  have hj : j < 8 := Nat.mod_lt _ (by decide)
  have hik : j + 8 * k = i := by
    have := Nat.div_add_mod i 8; omega
  have hL : (fastSwarAdd8 va vb).getLsbD i =
      (((fastSwarAdd8 va vb).toNat / 2 ^ (8 * k)) % 256).testBit j := by
    rw [show (256 : Nat) = 2 ^ 8 by decide, Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow, hik]
    simp [hj, BitVec.getLsbD]
  rw [hL, hlane k hk]
  simp only [evalLane, laneOp8, packBytes128, bytesOf128, Bool.false_eq_true, ↓reduceIte]
  let bs := List.zipWith (fun x y => (x, y)) (encodeLE 16 va.toNat) (encodeLE 16 vb.toNat)
  let ys := bs.map (fun p => laneSat 8 true p.1 p.2)
  have hlenEnc : ∀ n v, (encodeLE n v).length = n := fun n => by
    induction n with
    | zero => intro _; rfl
    | succ m ih => intro v; simp [encodeLE, ih]
  have hlen_ys : ys.length = 16 := by
    simp [ys, bs, List.length_zipWith, hlenEnc]
  have hlt_ys : ∀ x ∈ ys, x < 256 := by
    intro x hx
    simp only [ys, List.mem_map] at hx
    obtain ⟨p, _, rfl⟩ := hx
    exact (satAddBV true (BitVec.ofNat 8 p.1) (BitVec.ofNat 8 p.2)).isLt
  have hR : (BitVec.ofNat 128 (decodeLE ys)).getLsbD i = (ys.getD k 0).testBit j := by
    rw [BitVec.getLsbD_ofNat]
    simp only [hi, decide_true, Bool.true_and]
    rw [← decodeLE_byte ys k hlt_ys (by rw [hlen_ys]; exact hk)]
    rw [show (256 : Nat) = 2 ^ 8 by decide, Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow, hik]
    simp [hj]
  rw [hR]
  have hys_k : ys.getD k 0 = laneSat 8 true ((va.toNat / 2 ^ (8 * k)) % 256)
      ((vb.toNat / 2 ^ (8 * k)) % 256) := by
    rw [List.getD_eq_getElem?_getD]
    have hgeA := encodeLE_getElem? 16 va.toNat k hk
    have hgeB := encodeLE_getElem? 16 vb.toNat k hk
    have hge_bs : bs[k]? = some ((va.toNat / 2 ^ (8 * k)) % 256, (vb.toNat / 2 ^ (8 * k)) % 256) := by
      simp [bs, List.getElem?_zipWith, hgeA, hgeB]
    simp [ys, List.getElem?_map, hge_bs]
  rw [hys_k]; rfl

/-! ## 5. Decidable RNS + Overflow Bitmask Certificate (`checkSpecSyndromeCert`) -/

/-- Supported lane widths for Phase 14 speculative certificates. -/
inductive SpecLaneWidth where
  | w8
  | w16
  | w32
  deriving DecidableEq, Repr, Inhabited

def SpecLaneWidth.bits : SpecLaneWidth → Nat
  | .w8 => 8
  | .w16 => 16
  | .w32 => 32

def SpecLaneWidth.signedTy : SpecLaneWidth → Ty
  | .w8 => .i8
  | .w16 => .i16
  | .w32 => .i32

/-- Certified speculative rewrite pattern kind validated in O(1) by Lean's kernel. -/
inductive SpecCertKind where
  | divMagic15 (varName : String) (d m s : Nat)
  | remMagic15 (varName : String) (d m s : Nat)
  | nonnegHalfSatAdd (w : SpecLaneWidth) (varA varB : String)
  | sloppyI8x16Add (varA varB : String)
  deriving DecidableEq, Repr, Inhabited

/-- Certificate bundling a `SpeculativeRule` with its target lane width and
    verifiable algebraic/bitmask proof witness. -/
structure SpecSyndromeCert where
  kind : SpecCertKind
  laneWidth : SpecLaneWidth
  rule : SpeculativeRule
  deriving DecidableEq, Repr, Inhabited

/-- Exact `i32` magic-division parameters over `[0, 32768)` for canonical RNS
    moduli `{251, 253, 255}` and common small divisors `{3, 5, 7, 10}`. -/
def specMagicDiv15Params : Nat → Option (Nat × Nat)
  | 3 => some (10923, 15)
  | 5 => some (26215, 17)
  | 7 => some (18725, 17)
  | 10 => some (26215, 18)
  | 251 => some (33421, 23)
  | 253 => some (33157, 23)
  | 255 => some (32897, 23)
  | _ => none

/-- Construct the canonical `divMagic15` speculative rule for `varName / d`. -/
def mkDivMagic15Rule (varName : String) (d m s : Nat) : SpeculativeRule :=
  let v := RvsdgExpr.var varName
  let masked := RvsdgExpr.binop .i32 .band v (.lit .i32 (BitVec.ofNat 128 32767))
  { exactExpr := .binop .i32 .div v (.lit .i32 (BitVec.ofNat 128 d))
    fastExpr := .binop .i32 .shr (.binop .i32 .mul masked (.lit .i32 (BitVec.ofNat 128 m)))
                  (.lit .i32 (BitVec.ofNat 128 s))
    syndromeExpr := .binop .i32 .band v (.lit .i32 maskHigh17I32)
    rnsModuli := rnsModuliCanonical }

/-- Construct the canonical `remMagic15` speculative rule for `varName % d`. -/
def mkRemMagic15Rule (varName : String) (d m s : Nat) : SpeculativeRule :=
  let v := RvsdgExpr.var varName
  let masked := RvsdgExpr.binop .i32 .band v (.lit .i32 (BitVec.ofNat 128 32767))
  let quot := RvsdgExpr.binop .i32 .shr (.binop .i32 .mul masked (.lit .i32 (BitVec.ofNat 128 m)))
                (.lit .i32 (BitVec.ofNat 128 s))
  { exactExpr := .binop .i32 .rem v (.lit .i32 (BitVec.ofNat 128 d))
    fastExpr := .binop .i32 .sub masked (.binop .i32 .mul quot (.lit .i32 (BitVec.ofNat 128 d)))
    syndromeExpr := .binop .i32 .band v (.lit .i32 maskHigh17I32)
    rnsModuli := rnsModuliCanonical }

/-- Low half-range mask `(2^(w-2) - 1)` for non-negative overflow-free `i8`/`i16`/`i32` lanes. -/
def halfRangeLowMask : SpecLaneWidth → Nat
  | .w8 => 63
  | .w16 => 16383
  | .w32 => 1073741823

/-- High overflow-guard mask `(2^w - 1) - (2^(w-2) - 1)` for `i8`/`i16`/`i32` lanes. -/
def halfRangeSyndromeMask : SpecLaneWidth → Nat
  | .w8 => 192
  | .w16 => 49152
  | .w32 => 3221225472

/-- Construct the canonical `nonnegHalfSatAdd` speculative rule for `i8`, `i16`, or `i32`. -/
def mkNonnegHalfSatAddRule (w : SpecLaneWidth) (varA varB : String) : SpeculativeRule :=
  let ty := w.signedTy
  let loM := BitVec.ofNat 128 (halfRangeLowMask w)
  let hiM := BitVec.ofNat 128 (halfRangeSyndromeMask w)
  let a := RvsdgExpr.var varA
  let b := RvsdgExpr.var varB
  { exactExpr := .binop ty .add a b
    fastExpr := .binop ty .add (.binop ty .band a (.lit ty loM)) (.binop ty .band b (.lit ty loM))
    syndromeExpr := .castE .i32 (.binop ty .band (.binop ty .bor a b) (.lit ty hiM))
    rnsModuli := rnsModuliCanonical }

/-- 128-bit packed `i8x16` high-2-bit overflow-guard mask (`0xC0` in all 16 lanes). -/
def mC0_128 : BitVec 128 :=
  BitVec.ofNat 128 0xC0C0C0C0C0C0C0C0C0C0C0C0C0C0C0C0

/-- Prefix builder for the exact 16-lane scalar-extracted `i8x16` signed
    saturating add (`0..n-1` lanes packed via `extract8`/`castE .i8`/`satAdd .i8`/`insert8`). -/
def mkExactScalarI8x16AddPrefix (varA varB : String) : Nat → RvsdgExpr
  | 0 => .lit .v128 0
  | k + 1 =>
      .laneE (.insert8 k) (mkExactScalarI8x16AddPrefix varA varB k)
        (.binop .i8 .add
          (.castE .i8 (.laneE (.extract8 k) (.var varA) (.lit .i32 0)))
          (.castE .i8 (.laneE (.extract8 k) (.var varB) (.lit .i32 0))))

/-- Exact 16-lane scalar-emulated `i8x16` signed saturating add RVSDG expression. -/
def mkExactScalarI8x16AddExpr (varA varB : String) : RvsdgExpr :=
  mkExactScalarI8x16AddPrefix varA varB 16

/-- Compact `i8x16` syndrome expression reducing `((varA ||| varB) &&& 0xC0..C0)`
    across all 16 lanes into a single `i32` value (`0` iff every lane lies in `[0, 63]`). -/
def mkI8x16NonnegHalfSyndromeExpr (varA varB : String) : RvsdgExpr :=
  let svec : RvsdgExpr :=
    .binop .v128 .band (.binop .v128 .bor (.var varA) (.var varB)) (.lit .v128 mC0_128)
  let ext (j : Nat) : RvsdgExpr := .laneE (.extract16 j) svec (.lit .i32 0)
  let q01 := RvsdgExpr.binop .i32 .bor (ext 0) (ext 1)
  let q23 := RvsdgExpr.binop .i32 .bor (ext 2) (ext 3)
  let q45 := RvsdgExpr.binop .i32 .bor (ext 4) (ext 5)
  let q67 := RvsdgExpr.binop .i32 .bor (ext 6) (ext 7)
  .binop .i32 .bor (.binop .i32 .bor q01 q23) (.binop .i32 .bor q45 q67)

/-- Construct the canonical `sloppyI8x16Add` speculative rule replacing 16-lane
    exact scalar-emulated `i8x16` saturating add with the sloppy unsigned
    `i8x16.add_sat_u` fast path guarded by `mkI8x16NonnegHalfSyndromeExpr`. -/
def mkSloppyI8x16AddRule (varA varB : String) : SpeculativeRule :=
  { exactExpr := mkExactScalarI8x16AddExpr varA varB
    fastExpr := .laneE .satUAdd8 (.var varA) (.var varB)
    syndromeExpr := mkI8x16NonnegHalfSyndromeExpr varA varB
    rnsModuli := rnsModuliCanonical }

/-- Decidable O(1) RNS-plus-overflow bitmask certificate checker covering
    8-bit, 16-bit, 32-bit, and packed 16-lane `i8x16` widths with canonical RNS moduli `{251, 253, 255}`. -/
def checkSpecSyndromeCert (cert : SpecSyndromeCert) : Bool :=
  (cert.rule.rnsModuli == rnsModuliCanonical) &&
  match cert.kind with
  | .divMagic15 varName d m s =>
      (cert.laneWidth == .w32) &&
      decide (0 < d) && decide (d < 2 ^ 31) &&
      decide (32767 * m < 2 ^ 31) && decide (s < 32) &&
      checkMagicDivCert { d := d, m := m, s := s, bound := 32768 } &&
      (cert.rule == mkDivMagic15Rule varName d m s)
  | .remMagic15 varName d m s =>
      (cert.laneWidth == .w32) &&
      decide (0 < d) && decide (d < 2 ^ 31) &&
      decide (32767 * m < 2 ^ 31) && decide (s < 32) &&
      checkMagicDivCert { d := d, m := m, s := s, bound := 32768 } &&
      (cert.rule == mkRemMagic15Rule varName d m s)
  | .nonnegHalfSatAdd w varA varB =>
      (cert.laneWidth == w) &&
      (cert.rule == mkNonnegHalfSatAddRule w varA varB)
  | .sloppyI8x16Add varA varB =>
      (cert.laneWidth == .w8) &&
      (cert.rule == mkSloppyI8x16AddRule varA varB)

/-- Linear-time speculative certificate recognizer for `Tier2Rule.speculativeFastPath`. -/
def synthesizeSpecCert (e : RvsdgExpr) : Option SpecSyndromeCert :=
  match e with
  | .binop .i32 .div (.var v) (.lit .i32 dv) =>
      let d := (Val.maskToWidth 32 dv).toNat
      match specMagicDiv15Params d with
      | some (m, s) =>
          if dv == BitVec.ofNat 128 d then
            let cert : SpecSyndromeCert :=
              { kind := .divMagic15 v d m s
                laneWidth := .w32
                rule := mkDivMagic15Rule v d m s }
            if checkSpecSyndromeCert cert then some cert else none
          else none
      | none => none
  | .binop .i32 .rem (.var v) (.lit .i32 dv) =>
      let d := (Val.maskToWidth 32 dv).toNat
      match specMagicDiv15Params d with
      | some (m, s) =>
          if dv == BitVec.ofNat 128 d then
            let cert : SpecSyndromeCert :=
              { kind := .remMagic15 v d m s
                laneWidth := .w32
                rule := mkRemMagic15Rule v d m s }
            if checkSpecSyndromeCert cert then some cert else none
          else none
      | none => none
  | .binop .i8 .add (.var a) (.var b) =>
      let cert : SpecSyndromeCert :=
        { kind := .nonnegHalfSatAdd .w8 a b
          laneWidth := .w8
          rule := mkNonnegHalfSatAddRule .w8 a b }
      if checkSpecSyndromeCert cert then some cert else none
  | .binop .i16 .add (.var a) (.var b) =>
      let cert : SpecSyndromeCert :=
        { kind := .nonnegHalfSatAdd .w16 a b
          laneWidth := .w16
          rule := mkNonnegHalfSatAddRule .w16 a b }
      if checkSpecSyndromeCert cert then some cert else none
  | .binop .i32 .add (.var a) (.var b) =>
      let cert : SpecSyndromeCert :=
        { kind := .nonnegHalfSatAdd .w32 a b
          laneWidth := .w32
          rule := mkNonnegHalfSatAddRule .w32 a b }
      if checkSpecSyndromeCert cert then some cert else none
  | .laneE (.insert8 15) _
      (.binop .i8 .add
        (.castE .i8 (.laneE (.extract8 15) (.var a) (.lit .i32 0)))
        (.castE .i8 (.laneE (.extract8 15) (.var b) (.lit .i32 0)))) =>
      if e == mkExactScalarI8x16AddExpr a b then
        let cert : SpecSyndromeCert :=
          { kind := .sloppyI8x16Add a b
            laneWidth := .w8
            rule := mkSloppyI8x16AddRule a b }
        if checkSpecSyndromeCert cert then some cert else none
      else none
  | _ => none

theorem synthesizeSpecCert_valid (e : RvsdgExpr) (cert : SpecSyndromeCert)
    (h : synthesizeSpecCert e = some cert) :
    checkSpecSyndromeCert cert = true ∧ cert.rule.exactExpr = e := by
  unfold synthesizeSpecCert at h
  split at h
  · rename_i v dv
    dsimp only at h
    split at h
    · rename_i m s _
      split at h
      · rename_i hdv
        split at h
        · rename_i hck
          injection h with hcert; subst hcert
          exact ⟨hck, by simp only [mkDivMagic15Rule, ← beq_iff_eq.mp hdv]⟩
        · cases h
      · cases h
    · cases h
  · rename_i v dv
    dsimp only at h
    split at h
    · rename_i m s _
      split at h
      · rename_i hdv
        split at h
        · rename_i hck
          injection h with hcert; subst hcert
          exact ⟨hck, by simp only [mkRemMagic15Rule, ← beq_iff_eq.mp hdv]⟩
        · cases h
      · cases h
    · cases h
  · rename_i a b
    dsimp only at h
    split at h
    · rename_i hck; injection h with hcert; subst hcert; exact ⟨hck, rfl⟩
    · cases h
  · rename_i a b
    dsimp only at h
    split at h
    · rename_i hck; injection h with hcert; subst hcert; exact ⟨hck, rfl⟩
    · cases h
  · rename_i a b
    dsimp only at h
    split at h
    · rename_i hck; injection h with hcert; subst hcert; exact ⟨hck, rfl⟩
    · cases h
  · rename_i _ a b _
    dsimp only at h
    split at h
    · rename_i heq
      split at h
      · rename_i hck
        injection h with hcert; subst hcert
        exact ⟨hck, (beq_iff_eq.mp heq).symm⟩
      · cases h
    · cases h
  · cases h

private theorem halfRange_zero_implies_masked (w : SpecLaneWidth) (ba bb : BitVec 128)
    (hz : Val.toIntOf .i32
      (Val.maskToWidth 32
        (Val.maskToWidth w.signedTy.scalarWidth
          ((Val.maskToWidth w.signedTy.scalarWidth (ba ||| bb)) &&&
            Val.maskToWidth w.signedTy.scalarWidth (BitVec.ofNat 128 (halfRangeSyndromeMask w))))) = 0) :
    Val.maskToWidth w.signedTy.scalarWidth (ba &&& Val.maskToWidth w.signedTy.scalarWidth (BitVec.ofNat 128 (halfRangeLowMask w))) =
      Val.maskToWidth w.signedTy.scalarWidth ba ∧
    Val.maskToWidth w.signedTy.scalarWidth (bb &&& Val.maskToWidth w.signedTy.scalarWidth (BitVec.ofNat 128 (halfRangeLowMask w))) =
      Val.maskToWidth w.signedTy.scalarWidth bb := by
  have hmask_aux : ∀ (W lo hi : Nat) (x y : BitVec 128),
      (W = 8 ∧ lo = 63 ∧ hi = 192) ∨ (W = 16 ∧ lo = 16383 ∧ hi = 49152) ∨ (W = 32 ∧ lo = 1073741823 ∧ hi = 3221225472) →
      Val.toIntOf .i32
        (Val.maskToWidth 32
          (Val.maskToWidth W ((Val.maskToWidth W (x ||| y)) &&& Val.maskToWidth W (BitVec.ofNat 128 hi)))) = 0 →
      Val.maskToWidth W (x &&& Val.maskToWidth W (BitVec.ofNat 128 lo)) = Val.maskToWidth W x ∧
      Val.maskToWidth W (y &&& Val.maskToWidth W (BitVec.ofNat 128 lo)) = Val.maskToWidth W y := by
    intro W lo hi x y hcases hzero
    have hW_le32 : W ≤ 32 := by rcases hcases with ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ | ⟨rfl, _, _⟩ <;> decide
    let syn := Val.maskToWidth W ((Val.maskToWidth W (x ||| y)) &&& Val.maskToWidth W (BitVec.ofNat 128 hi))
    have hsyn_lt32 : syn.toNat < 2 ^ 32 := by
      dsimp only [syn]; unfold Val.maskToWidth; rw [BitVec.toNat_ofNat]
      exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) (Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.pow_pos (by decide)))
        (Nat.pow_le_pow_right (by decide) hW_le32))
    have hsyn_m32 : Val.maskToWidth 32 syn = syn := by
      apply BitVec.eq_of_toNat_eq; unfold Val.maskToWidth
      rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hsyn_lt32,
          Nat.mod_eq_of_lt (Nat.lt_trans hsyn_lt32 (by decide))]
    have hsyn0 : syn.toNat = 0 := by
      change Val.toIntOf .i32 (Val.maskToWidth 32 syn) = 0 at hzero
      rw [hsyn_m32] at hzero
      unfold Val.toIntOf Val.toSigned at hzero
      simp only [Ty.scalarWidth, Ty.isSigned, show (32 : Nat) ≠ 0 by decide, ↓reduceIte, hsyn_m32] at hzero
      split at hzero <;> omega
    have hsyn_bv : syn = 0#128 := BitVec.eq_of_toNat_eq (by simpa using hsyn0)
    have hbits_hi : ∀ i : Nat, W - 2 ≤ i → i < W → x.getLsbD i = false ∧ y.getLsbD i = false := by
      intro i hi1 hi2
      have h0 : syn.getLsbD i = false := by rw [hsyn_bv]; simp
      have hhi_bit : (BitVec.ofNat 128 hi).getLsbD i = true := by
        rcases hcases with ⟨rfl, _, rfl⟩ | ⟨rfl, _, rfl⟩ | ⟨rfl, _, rfl⟩
        · have hall : ∀ k : Fin 8, 6 ≤ k.val → (BitVec.ofNat 128 192).getLsbD k.val = true := by decide
          exact hall ⟨i, hi2⟩ hi1
        · have hall : ∀ k : Fin 16, 14 ≤ k.val → (BitVec.ofNat 128 49152).getLsbD k.val = true := by decide
          exact hall ⟨i, hi2⟩ hi1
        · have hall : ∀ k : Fin 32, 30 ≤ k.val → (BitVec.ofNat 128 3221225472).getLsbD k.val = true := by decide
          exact hall ⟨i, hi2⟩ hi1
      have hm_get : ∀ (b : BitVec 128), (Val.maskToWidth W b).getLsbD i = b.getLsbD i := by
        intro b; unfold Val.maskToWidth; rw [BitVec.getLsbD_ofNat]
        have hi128 : i < 128 := by omega
        simp only [hi128, decide_true, Bool.true_and, Nat.testBit_mod_two_pow, hi2, BitVec.getLsbD]
      dsimp only [syn] at h0
      rw [hm_get, BitVec.getLsbD_and, hm_get, hm_get, hhi_bit, Bool.and_true, BitVec.getLsbD_or] at h0
      cases hx : x.getLsbD i <;> cases hy : y.getLsbD i <;> simp_all
    have hmk_eq : ∀ z : BitVec 128, (∀ i, W - 2 ≤ i → i < W → z.getLsbD i = false) →
        Val.maskToWidth W (z &&& Val.maskToWidth W (BitVec.ofNat 128 lo)) = Val.maskToWidth W z := by
      intro z hz
      apply BitVec.eq_of_getLsbD_eq; intro i hi128
      unfold Val.maskToWidth
      rw [BitVec.getLsbD_ofNat, BitVec.getLsbD_ofNat]
      simp only [hi128, decide_true, Bool.true_and, Nat.testBit_mod_two_pow]
      by_cases hiW : i < W
      · simp only [hiW, decide_true, Bool.true_and]
        have htb : (z &&& BitVec.ofNat 128 ((BitVec.ofNat 128 lo).toNat % 2 ^ W)).toNat.testBit i =
            (z.toNat.testBit i && (BitVec.ofNat 128 ((BitVec.ofNat 128 lo).toNat % 2 ^ W)).toNat.testBit i) := by
          simp
        rw [htb]
        by_cases hiLo : i < W - 2
        · have hlo_bit : (BitVec.ofNat 128 ((BitVec.ofNat 128 lo).toNat % 2 ^ W)).toNat.testBit i = true := by
            rcases hcases with ⟨rfl, rfl, _⟩ | ⟨rfl, rfl, _⟩ | ⟨rfl, rfl, _⟩
            · have hall : ∀ k : Fin 6, (BitVec.ofNat 128 ((BitVec.ofNat 128 63).toNat % 2 ^ 8)).toNat.testBit k.val = true := by decide
              exact hall ⟨i, hiLo⟩
            · have hall : ∀ k : Fin 14, (BitVec.ofNat 128 ((BitVec.ofNat 128 16383).toNat % 2 ^ 16)).toNat.testBit k.val = true := by decide
              exact hall ⟨i, hiLo⟩
            · have hall : ∀ k : Fin 30, (BitVec.ofNat 128 ((BitVec.ofNat 128 1073741823).toNat % 2 ^ 32)).toNat.testBit k.val = true := by decide
              exact hall ⟨i, hiLo⟩
          rw [hlo_bit, Bool.and_true]
        · have hz0 : z.toNat.testBit i = false := by
            simpa [BitVec.getLsbD] using hz i (by omega) hiW
          rw [hz0, Bool.false_and]
      · simp [hiW]
    exact ⟨hmk_eq x (fun i h1 h2 => (hbits_hi i h1 h2).1),
           hmk_eq y (fun i h1 h2 => (hbits_hi i h1 h2).2)⟩
  cases w with
  | w8 => exact hmask_aux 8 63 192 ba bb (Or.inl ⟨rfl, rfl, rfl⟩) hz
  | w16 => exact hmask_aux 16 16383 49152 ba bb (Or.inr (Or.inl ⟨rfl, rfl, rfl⟩)) hz
  | w32 => exact hmask_aux 32 1073741823 3221225472 ba bb (Or.inr (Or.inr ⟨rfl, rfl, rfl⟩)) hz

private theorem satAdd_i8_byte_eq (a b : Nat) (ha : a < 256) (hb : b < 256) :
    (satAdd .i8 (BitVec.ofNat 128 a) (BitVec.ofNat 128 b)).toNat % 256 =
      laneSat 8 true a b := by
  have hmsbof : ∀ x : Nat, x < 256 → (BitVec.ofNat 8 x).msb = decide (128 ≤ x) := by
    intro x hx
    rw [BitVec.msb_eq_getLsbD_last, BitVec.getLsbD_ofNat]
    simp only [show (8 - 1 : Nat) < 8 by decide, decide_true, Bool.true_and]
    have h := Nat.testBit_div_two_pow (x := x) (i := 0) (n := 7)
    rw [show (2 ^ 7 : Nat) = 128 by decide, Nat.testBit_zero] at h
    have hq : (x / 128) % 2 = if 128 ≤ x then 1 else 0 := by split <;> omega
    rw [show (8 - 1 : Nat) = 7 by decide, show (7 : Nat) = 0 + 7 by decide, ← h, hq]
    split <;> rename_i hge <;> simp [hge]
  have hsum_bv : BitVec.ofNat 8 a + BitVec.ofNat 8 b = BitVec.ofNat 8 ((a + b) % 256) := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_add, BitVec.toNat_ofNat, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb, Nat.mod_mod]
  have htoInt : ∀ x : Nat, x < 256 →
      Val.toIntOf .i8 (BitVec.ofNat 128 x) = if x < 128 then (x : Int) else (x : Int) - 256 := by
    intro x hx
    unfold Val.toIntOf Val.toSigned Val.maskToWidth
    simp only [Ty.isSigned, Ty.scalarWidth, show (8 : Nat) ≠ 0 by decide, ↓reduceIte,
      BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show x < 2 ^ 128 by omega),
      Nat.mod_eq_of_lt (show x < 2 ^ 8 by omega)]
    rfl
  unfold satAdd laneSat satAddBV
  simp only [Ty.scalarWidth, Ty.isSigned, show (8 : Nat) ≠ 0 by decide,
    show (!Ty.isScalar .i8) = false by decide, Bool.false_eq_true, ↓reduceIte,
    htoInt a ha, htoInt b hb, hsum_bv, hmsbof a ha, hmsbof b hb,
    hmsbof ((a + b) % 256) (Nat.mod_lt _ (by decide))]
  unfold clampPack
  simp only [↓reduceIte, BitVec.toNat_ofNat]
  by_cases ha1 : a < 128 <;> by_cases hb1 : b < 128
  · have hna : ¬(128 ≤ a) := by omega
    have hnb : ¬(128 ≤ b) := by omega
    by_cases hov : a + b < 128
    · have hns : ¬(128 ≤ (a + b) % 256) := by omega
      have hc : (max (-128 : Int) (min 127 ((a : Int) + (b : Int))) % 256).toNat = a + b := by omega
      simp [ha1, hb1, hna, hnb, hns, hc]
    · have hs : 128 ≤ (a + b) % 256 := by omega
      have hc : (max (-128 : Int) (min 127 ((a : Int) + (b : Int))) % 256).toNat = 127 := by omega
      simp [ha1, hb1, hna, hnb, hs, hc]
  · have hna : ¬(128 ≤ a) := by omega
    have hhb : 128 ≤ b := by omega
    have hc : (max (-128 : Int) (min 127 ((a : Int) + ((b : Int) - 256))) % 256).toNat = (a + b) % 256 := by omega
    simp [ha1, hb1, hna, hhb, hc]
  · have hha : 128 ≤ a := by omega
    have hnb : ¬(128 ≤ b) := by omega
    have hc : (max (-128 : Int) (min 127 (((a : Int) - 256) + (b : Int))) % 256).toNat = (a + b) % 256 := by omega
    simp [ha1, hb1, hha, hnb, hc]
  · have hha : 128 ≤ a := by omega
    have hhb : 128 ≤ b := by omega
    by_cases hov : 384 ≤ a + b
    · have hs : 128 ≤ (a + b) % 256 := by omega
      have hc : (max (-128 : Int) (min 127 (((a : Int) - 256) + ((b : Int) - 256))) % 256).toNat = (a + b) % 256 := by omega
      simp [ha1, hb1, hha, hhb, hs, hc]
    · have hns : ¬(128 ≤ (a + b) % 256) := by omega
      have hc : (max (-128 : Int) (min 127 (((a : Int) - 256) + ((b : Int) - 256))) % 256).toNat = 128 := by omega
      simp [ha1, hb1, hha, hhb, hns, hc]

private theorem bytesOf128_packBytes128_eq_of_len (xs : List Nat) (hlen : xs.length = 16)
    (hlt : ∀ x ∈ xs, x < 256) :
    bytesOf128 (packBytes128 xs) = xs := by
  have hlenEnc : ∀ n v, (encodeLE n v).length = n := fun n => by
    induction n with
    | zero => intro _; rfl
    | succ m ih => intro v; simp [encodeLE, ih]
  have hdec_lt : decodeLE xs < 2 ^ 128 := by
    have haux : ∀ l : List Nat, (∀ x ∈ l, x < 256) → decodeLE l < 256 ^ l.length := by
      intro l
      induction l with
      | nil => intro _; simp [decodeLE]
      | cons hd tl ih =>
          intro hall
          have hhd : hd < 256 := hall hd (List.mem_cons_self)
          have htl := ih (fun x hx => hall x (List.mem_cons_of_mem _ hx))
          simp only [decodeLE, List.length_cons, Nat.pow_succ]
          omega
    have h1 := haux xs hlt
    rw [hlen] at h1
    simpa [show (256 : Nat) ^ 16 = 2 ^ 128 by decide] using h1
  apply List.ext_getElem
  · simp [bytesOf128, hlenEnc, hlen]
  · intro i h1 h2
    have hi : i < 16 := by rw [hlen] at h2; exact h2
    have hge := encodeLE_getElem? 16 (packBytes128 xs).toNat i hi
    have hval : (bytesOf128 (packBytes128 xs))[i]'h1 = ((packBytes128 xs).toNat / 2 ^ (8 * i)) % 256 := by
      have h0 : (bytesOf128 (packBytes128 xs))[i]? = some ((bytesOf128 (packBytes128 xs))[i]'h1) :=
        List.getElem?_eq_getElem h1
      unfold bytesOf128 at h0
      rw [hge] at h0
      exact (Option.some.inj h0).symm
    rw [hval]
    have htoNat : (packBytes128 xs).toNat = decodeLE xs := by
      simp [packBytes128, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hdec_lt]
    rw [htoNat, decodeLE_byte xs i hlt (by rw [hlen]; exact hi)]
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h2, Option.getD_some]

private theorem evalExactScalarI8x16Prefix_sound (kind : FnKind) (slices : List SliceRef)
    (env : Env) (mem : Mem) (varA varB : String) (ba bb : BitVec 128)
    (hluA : envLookup env varA = some (.scalar ba))
    (hluB : envLookup env varB = some (.scalar bb)) :
    ∀ n : Nat, n ≤ 16 →
      ∃ cov : CovMask,
        evalExpr kind slices env mem (liftExpr (mkExactScalarI8x16AddPrefix varA varB n)) =
          some (.scalar (packBytes128 (List.ofFn fun i : Fin 16 =>
            if i.val < n then laneSat 8 true ((bytesOf128 ba).getD i.val 0) ((bytesOf128 bb).getD i.val 0) else 0)), cov) := by
  intro n
  induction n with
  | zero =>
      intro _
      refine ⟨0, ?_⟩
      simp only [mkExactScalarI8x16AddPrefix, liftExpr, evalExpr, Val.ofTy, Ty.scalarWidth,
        show (128 : Nat) ≠ 0 by decide, ↓reduceIte, Option.some.injEq, Prod.mk.injEq, and_true]
      have h0eq : Val.maskToWidth 128 (0 : BitVec 128) = packBytes128 (List.ofFn fun _ : Fin 16 => 0) := by decide
      exact congrArg Val.scalar h0eq
  | succ k ih =>
      intro hle
      obtain ⟨cPrev, hPrev⟩ := ih (by omega)
      have hk : k < 16 := by omega
      have hlenA : (bytesOf128 ba).length = 16 := by
        have hlenEnc : ∀ m v, (encodeLE m v).length = m := fun m => by
          induction m with | zero => intro _; rfl | succ r ihr => intro v; simp [encodeLE, ihr]
        exact hlenEnc 16 ba.toNat
      have hltByte : ∀ (v : BitVec 128) (j : Nat), j < 16 → (bytesOf128 v).getD j 0 < 256 := by
        intro v j hj
        rw [List.getD_eq_getElem?_getD, bytesOf128, encodeLE_getElem? 16 v.toNat j hj, Option.getD_some]
        exact Nat.mod_lt _ (by decide)
      have ha_lt := hltByte ba k hk
      have hb_lt := hltByte bb k hk
      have hof8 : ∀ x : Nat, x < 256 →
          Val.ofTy .i8 (BitVec.ofNat 128 x) = some (.scalar (BitVec.ofNat 128 x)) := by
        intro x hx
        simp only [Val.ofTy, Ty.scalarWidth, show (8 : Nat) ≠ 0 by decide, ↓reduceIte,
          Option.some.injEq, Val.scalar.injEq]
        unfold Val.maskToWidth
        apply BitVec.eq_of_toNat_eq
        simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show x < 2 ^ 128 by omega),
          Nat.mod_eq_of_lt (show x < 2 ^ 8 by omega)]
      have hof32_0 : Val.ofTy .i32 0 = some (.scalar 0) := by
        simp [Val.ofTy, Ty.scalarWidth, Val.maskToWidth]
      let prevList : List Nat := List.ofFn fun i : Fin 16 =>
        if i.val < k then laneSat 8 true ((bytesOf128 ba).getD i.val 0) ((bytesOf128 bb).getD i.val 0) else 0
      have hprev_len : prevList.length = 16 := by simp [prevList]
      have hprev_lt : ∀ x ∈ prevList, x < 256 := by
        intro x hx
        simp only [prevList, List.mem_ofFn] at hx
        obtain ⟨i, rfl⟩ := hx
        split
        · exact (satAddBV true _ _).isLt
        · decide
      have hbytes_prev : bytesOf128 (packBytes128 prevList) = prevList :=
        bytesOf128_packBytes128_eq_of_len prevList hprev_len hprev_lt
      have hset_eq : prevList.set k (laneSat 8 true ((bytesOf128 ba).getD k 0) ((bytesOf128 bb).getD k 0)) =
          List.ofFn fun i : Fin 16 =>
            if i.val < k + 1 then laneSat 8 true ((bytesOf128 ba).getD i.val 0) ((bytesOf128 bb).getD i.val 0) else 0 := by
        apply List.ext_getElem
        · simp [prevList]
        · intro i h1 h2
          have hi : i < 16 := by simpa [prevList] using h1
          by_cases hik : i = k
          · subst hik
            rw [List.getElem_set_self, List.getElem_ofFn]
            simp
          · rw [List.getElem_set_ne (Ne.symm hik), List.getElem_ofFn]
            simp only [List.getElem_ofFn]
            have hiff : (i < k) ↔ (i < k + 1) := by omega
            simp [hiff]
      exact ⟨_, by
        simp only [mkExactScalarI8x16AddPrefix, liftExpr, evalExpr, hPrev, hluA, hluB, hof32_0,
          scalarOf, evalLane, Option.bind_some, Option.map_some, hof8 _ ha_lt, hof8 _ hb_lt,
          evalBinop, Option.some.injEq, Prod.mk.injEq]
        refine ⟨congrArg Val.scalar ?_, rfl⟩
        rw [hbytes_prev, satAdd_i8_byte_eq _ _ ha_lt hb_lt, hset_eq]⟩

private theorem evalExactScalarI8x16_eq_laneOp8 (kind : FnKind) (slices : List SliceRef)
    (env : Env) (mem : Mem) (varA varB : String) (ba bb : BitVec 128)
    (hluA : envLookup env varA = some (.scalar ba))
    (hluB : envLookup env varB = some (.scalar bb)) :
    ∃ cov : CovMask,
      evalExpr kind slices env mem (liftExpr (mkExactScalarI8x16AddExpr varA varB)) =
        some (.scalar (laneOp8 false true ba bb).1, cov) := by
  obtain ⟨cov, hev⟩ := evalExactScalarI8x16Prefix_sound kind slices env mem varA varB ba bb hluA hluB 16 (Nat.le_refl 16)
  refine ⟨cov, ?_⟩
  rw [mkExactScalarI8x16AddExpr, hev]
  apply congrArg (fun (x : BitVec 128) => some (Val.scalar x, cov))
  unfold laneOp8
  simp only [Bool.false_eq_true, ↓reduceIte]
  apply congrArg packBytes128
  have hlenEnc : ∀ m v, (encodeLE m v).length = m := fun m => by
    induction m with | zero => intro _; rfl | succ r ihr => intro v; simp [encodeLE, ihr]
  have hlenA : (bytesOf128 ba).length = 16 := hlenEnc 16 ba.toNat
  have hlenB : (bytesOf128 bb).length = 16 := hlenEnc 16 bb.toNat
  apply List.ext_getElem
  · simp [List.length_zipWith, hlenA, hlenB]
  · intro i h1 h2
    have hi : i < 16 := by simpa using h1
    simp only [List.getElem_ofFn, hi, ↓reduceIte, List.getElem_map, List.getElem_zipWith]
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by rw [hlenA]; exact hi), Option.getD_some]
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by rw [hlenB]; exact hi), Option.getD_some]

private theorem evalExactScalarI8x16_needs_vars (kind : FnKind) (slices : List SliceRef)
    (env : Env) (mem : Mem) (varA varB : String) (v : Val) (cE : CovMask)
    (hev : evalExpr kind slices env mem (liftExpr (mkExactScalarI8x16AddExpr varA varB)) = some (v, cE)) :
    ∃ ba bb : BitVec 128,
      envLookup env varA = some (.scalar ba) ∧ envLookup env varB = some (.scalar bb) := by
  have hev' :
      evalExpr kind slices env mem
        (.laneE (.insert8 15) (liftExpr (mkExactScalarI8x16AddPrefix varA varB 15))
          (.binop .i8 .add
            (.castE .i8 (.laneE (.extract8 15) (.var varA) (.lit .i32 0)))
            (.castE .i8 (.laneE (.extract8 15) (.var varB) (.lit .i32 0))))) = some (v, cE) := hev
  simp only [evalExpr] at hev'
  cases hp15 : evalExpr kind slices env mem (liftExpr (mkExactScalarI8x16AddPrefix varA varB 15)) with
  | none => simp [hp15] at hev'
  | some _ =>
      simp only [hp15] at hev'
      cases hA : envLookup env varA with
      | none => simp [hA] at hev'
      | some va =>
          cases va with
          | scalar ba =>
              cases hB : envLookup env varB with
              | none => simp [hA, hB] at hev'
              | some vb =>
                  cases vb with
                  | scalar bb => exact ⟨ba, bb, rfl, rfl⟩
                  | _ => simp [hA, hB, scalarOf, Val.ofTy, Ty.scalarWidth, Val.maskToWidth] at hev'
          | _ => simp [hA, scalarOf, Val.ofTy, Ty.scalarWidth, Val.maskToWidth] at hev'

private theorem i8x16_nonnegHalf_syndrome_implies_satU_eq_satS (ba bb : BitVec 128)
    (hzero : ((ba ||| bb) &&& mC0_128) = 0#128) :
    (laneOp8 false false ba bb).1 = (laneOp8 false true ba bb).1 := by
  have hmC0_6 : ∀ k : Nat, k < 16 → mC0_128.getLsbD (8 * k + 6) = true := by
    have hall : ∀ k : Fin 16, mC0_128.getLsbD (8 * k.val + 6) = true := by decide
    intro k hk; exact hall ⟨k, hk⟩
  have hmC0_7 : ∀ k : Nat, k < 16 → mC0_128.getLsbD (8 * k + 7) = true := by
    have hall : ∀ k : Fin 16, mC0_128.getLsbD (8 * k.val + 7) = true := by decide
    intro k hk; exact hall ⟨k, hk⟩
  have hbyte_lt64 : ∀ (v : BitVec 128) (k : Nat), k < 16 →
      (v.getLsbD (8 * k + 6) = false) → (v.getLsbD (8 * k + 7) = false) →
      (v.toNat / 2 ^ (8 * k)) % 256 < 64 := by
    intro v k hk h6 h7
    let b := (v.toNat / 2 ^ (8 * k)) % 256
    have hb256 : b < 256 := Nat.mod_lt _ (by decide)
    have htb : ∀ j : Nat, j < 8 → b.testBit j = v.getLsbD (8 * k + j) := by
      intro j hj
      show ((v.toNat / 2 ^ (8 * k)) % 256).testBit j = _
      rw [show (256 : Nat) = 2 ^ 8 by decide, Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow,
          Nat.add_comm j (8 * k)]
      simp [hj, BitVec.getLsbD]
    have hb6 : b.testBit 6 = false := by rw [htb 6 (by decide)]; exact h6
    have hb7 : b.testBit 7 = false := by rw [htb 7 (by decide)]; exact h7
    have hd6 := Nat.testBit_div_two_pow (x := b) (i := 0) (n := 6)
    rw [show (2 ^ 6 : Nat) = 64 by decide, Nat.testBit_zero, show (0 + 6 : Nat) = 6 by decide, hb6] at hd6
    have hd7 := Nat.testBit_div_two_pow (x := b) (i := 0) (n := 7)
    rw [show (2 ^ 7 : Nat) = 128 by decide, Nat.testBit_zero, show (0 + 7 : Nat) = 7 by decide, hb7] at hd7
    have hq6 : (b / 64) % 2 = 0 := by
      by_cases h0 : (b / 64) % 2 = 0
      · exact h0
      · have h1 : (b / 64) % 2 = 1 := by omega
        rw [h1] at hd6; simp at hd6
    have hq7 : (b / 128) % 2 = 0 := by
      by_cases h0 : (b / 128) % 2 = 0
      · exact h0
      · have h1 : (b / 128) % 2 = 1 := by omega
        rw [h1] at hd7; simp at hd7
    omega
  have hlane_lt64 : ∀ k : Nat, k < 16 →
      ((bytesOf128 ba).getD k 0 < 64) ∧ ((bytesOf128 bb).getD k 0 < 64) := by
    intro k hk
    have hbit6 : ((ba ||| bb) &&& mC0_128).getLsbD (8 * k + 6) = false := by rw [hzero]; simp
    have hbit7 : ((ba ||| bb) &&& mC0_128).getLsbD (8 * k + 7) = false := by rw [hzero]; simp
    rw [BitVec.getLsbD_and, hmC0_6 k hk, Bool.and_true, BitVec.getLsbD_or] at hbit6
    rw [BitVec.getLsbD_and, hmC0_7 k hk, Bool.and_true, BitVec.getLsbD_or] at hbit7
    have ha6 : ba.getLsbD (8 * k + 6) = false := (Bool.or_eq_false_iff.mp hbit6).1
    have hb6 : bb.getLsbD (8 * k + 6) = false := (Bool.or_eq_false_iff.mp hbit6).2
    have ha7 : ba.getLsbD (8 * k + 7) = false := (Bool.or_eq_false_iff.mp hbit7).1
    have hb7 : bb.getLsbD (8 * k + 7) = false := (Bool.or_eq_false_iff.mp hbit7).2
    have hget : ∀ (v : BitVec 128), (bytesOf128 v).getD k 0 = (v.toNat / 2 ^ (8 * k)) % 256 := fun v => by
      rw [List.getD_eq_getElem?_getD, bytesOf128, encodeLE_getElem? 16 v.toNat k hk, Option.getD_some]
    rw [hget ba, hget bb]
    exact ⟨hbyte_lt64 ba k hk ha6 ha7, hbyte_lt64 bb k hk hb6 hb7⟩
  have hsat_u_s : ∀ a b : Nat, a < 64 → b < 64 → laneSat 8 false a b = laneSat 8 true a b := by
    have hfin : ∀ a b : Fin 64, laneSat 8 false a.val b.val = laneSat 8 true a.val b.val := by decide
    intro a b ha hb; exact hfin ⟨a, ha⟩ ⟨b, hb⟩
  unfold laneOp8
  simp only [Bool.false_eq_true, ↓reduceIte]
  apply congrArg packBytes128
  have hlenEnc : ∀ m v, (encodeLE m v).length = m := fun m => by
    induction m with | zero => intro _; rfl | succ r ihr => intro v; simp [encodeLE, ihr]
  have hlenA : (bytesOf128 ba).length = 16 := hlenEnc 16 ba.toNat
  have hlenB : (bytesOf128 bb).length = 16 := hlenEnc 16 bb.toNat
  apply List.ext_getElem
  · simp [List.length_zipWith, hlenA, hlenB]
  · intro i h1 h2
    have hi : i < 16 := by simpa [List.length_zipWith, hlenA, hlenB] using h1
    simp only [List.getElem_map, List.getElem_zipWith]
    have hlt := hlane_lt64 i hi
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by rw [hlenA]; exact hi), Option.getD_some] at hlt
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by rw [hlenB]; exact hi), Option.getD_some] at hlt
    exact hsat_u_s _ _ hlt.1 hlt.2

private theorem or8_lanes16_zero_implies_vec_zero (svec : BitVec 128)
    (hz : Val.toIntOf .i32
      (Val.maskToWidth 32
        (Val.maskToWidth 32
          (Val.maskToWidth 32 (BitVec.ofNat 128 ((lanes16Of128 svec).getD 0 0) |||
                               BitVec.ofNat 128 ((lanes16Of128 svec).getD 1 0)) |||
           Val.maskToWidth 32 (BitVec.ofNat 128 ((lanes16Of128 svec).getD 2 0) |||
                               BitVec.ofNat 128 ((lanes16Of128 svec).getD 3 0))) |||
         Val.maskToWidth 32
          (Val.maskToWidth 32 (BitVec.ofNat 128 ((lanes16Of128 svec).getD 4 0) |||
                               BitVec.ofNat 128 ((lanes16Of128 svec).getD 5 0)) |||
           Val.maskToWidth 32 (BitVec.ofNat 128 ((lanes16Of128 svec).getD 6 0) |||
                               BitVec.ofNat 128 ((lanes16Of128 svec).getD 7 0))))) = 0) :
    svec = 0#128 := by
  have hlane_lt : ∀ j : Nat, j < 8 → (lanes16Of128 svec).getD j 0 < 65536 := by
    intro j hj
    simp only [lanes16Of128, List.getD_eq_getElem?_getD, List.getElem?_map,
      List.getElem?_range hj, Option.map_some, Option.getD_some]
    exact Nat.mod_lt _ (by decide)
  have hmask_id : ∀ x : BitVec 128, x.toNat < 65536 → Val.maskToWidth 32 x = x := by
    intro x hx
    unfold Val.maskToWidth
    apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show x.toNat < 2 ^ 32 by omega),
      Nat.mod_eq_of_lt (show x.toNat < 2 ^ 128 by omega)]
  have hor_lt : ∀ x y : BitVec 128, x.toNat < 65536 → y.toNat < 65536 → (x ||| y).toNat < 65536 := by
    intro x y hx hy
    rw [BitVec.toNat_or]
    exact Nat.or_lt_two_pow (n := 16) hx hy
  let v (j : Nat) : BitVec 128 := BitVec.ofNat 128 ((lanes16Of128 svec).getD j 0)
  have hv_lt : ∀ j : Nat, j < 8 → (v j).toNat < 65536 := by
    intro j hj
    have h1 := hlane_lt j hj
    simp only [v, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show (lanes16Of128 svec).getD j 0 < 2 ^ 128 by omega)]
    exact h1
  have h01 := hor_lt (v 0) (v 1) (hv_lt 0 (by decide)) (hv_lt 1 (by decide))
  have h23 := hor_lt (v 2) (v 3) (hv_lt 2 (by decide)) (hv_lt 3 (by decide))
  have h45 := hor_lt (v 4) (v 5) (hv_lt 4 (by decide)) (hv_lt 5 (by decide))
  have h67 := hor_lt (v 6) (v 7) (hv_lt 6 (by decide)) (hv_lt 7 (by decide))
  have h03 := hor_lt _ _ h01 h23
  have h47 := hor_lt _ _ h45 h67
  have h07 := hor_lt _ _ h03 h47
  change Val.toIntOf .i32
    (Val.maskToWidth 32
      (Val.maskToWidth 32 (Val.maskToWidth 32 (v 0 ||| v 1) ||| Val.maskToWidth 32 (v 2 ||| v 3)) |||
       Val.maskToWidth 32 (Val.maskToWidth 32 (v 4 ||| v 5) ||| Val.maskToWidth 32 (v 6 ||| v 7)))) = 0 at hz
  rw [hmask_id _ h01, hmask_id _ h23, hmask_id _ h45, hmask_id _ h67,
      hmask_id _ h03, hmask_id _ h47, hmask_id _ h07] at hz
  have htoNat0 : (((v 0 ||| v 1) ||| (v 2 ||| v 3)) ||| ((v 4 ||| v 5) ||| (v 6 ||| v 7))).toNat = 0 := by
    unfold Val.toIntOf Val.toSigned at hz
    simp only [Ty.isSigned, Ty.scalarWidth, show (32 : Nat) ≠ 0 by decide, ↓reduceIte,
      hmask_id _ h07] at hz
    split at hz <;> omega
  have hor_zero : ∀ x y : BitVec 128, (x ||| y).toNat = 0 → x.toNat = 0 ∧ y.toNat = 0 := by
    intro x y hxy
    have hboth : ∀ k : Nat, x.toNat.testBit k = false ∧ y.toNat.testBit k = false := by
      intro k
      have h := congrArg (fun n => n.testBit k) hxy
      rw [BitVec.toNat_or, Nat.testBit_or, Nat.zero_testBit] at h
      exact Bool.or_eq_false_iff.mp h
    exact ⟨Nat.eq_of_testBit_eq (fun k => by rw [(hboth k).1, Nat.zero_testBit]),
           Nat.eq_of_testBit_eq (fun k => by rw [(hboth k).2, Nat.zero_testBit])⟩
  obtain ⟨h03z, h47z⟩ := hor_zero _ _ htoNat0
  obtain ⟨h01z, h23z⟩ := hor_zero _ _ h03z
  obtain ⟨h45z, h67z⟩ := hor_zero _ _ h47z
  obtain ⟨hv0, hv1⟩ := hor_zero _ _ h01z
  obtain ⟨hv2, hv3⟩ := hor_zero _ _ h23z
  obtain ⟨hv4, hv5⟩ := hor_zero _ _ h45z
  obtain ⟨hv6, hv7⟩ := hor_zero _ _ h67z
  have hall_lane0 : ∀ j : Nat, j < 8 → (svec.toNat / 2 ^ (16 * j)) % 65536 = 0 := by
    intro j hj
    have hvj : (v j).toNat = 0 := by
      match j with
      | 0 => exact hv0 | 1 => exact hv1 | 2 => exact hv2 | 3 => exact hv3
      | 4 => exact hv4 | 5 => exact hv5 | 6 => exact hv6 | 7 => exact hv7
      | _ + 8 => omega
    have hlt := hlane_lt j hj
    simp only [v, BitVec.toNat_ofNat, lanes16Of128, List.getD_eq_getElem?_getD, List.getElem?_map,
      List.getElem?_range hj, Option.map_some, Option.getD_some] at hvj
    rw [show (65536 : Nat) ^ j = 2 ^ (16 * j) by rw [show (65536 : Nat) = 2 ^ 16 by decide, ← Nat.pow_mul]] at hvj
    have hlt128 : (svec.toNat / 2 ^ (16 * j)) % 65536 < 2 ^ 128 :=
      Nat.lt_trans (Nat.mod_lt _ (by decide)) (by decide)
    rw [Nat.mod_eq_of_lt hlt128] at hvj
    exact hvj
  apply BitVec.eq_of_getLsbD_eq; intro i hi
  let j := i / 16
  let r := i % 16
  have hj : j < 8 := by omega
  have hr : r < 16 := by omega
  have hij : r + 16 * j = i := by omega
  have h1 := congrArg (fun n => n.testBit r) (hall_lane0 j hj)
  rw [show (65536 : Nat) = 2 ^ 16 by decide, Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow,
      hij, Nat.zero_testBit] at h1
  simp only [hr, decide_true, Bool.true_and] at h1
  simpa [BitVec.getLsbD] using h1

/-- Universal soundness of `checkSpecSyndromeCert`: any certificate accepted by
    Lean's O(1) checker satisfies `speculativeGuardOk cert.rule`, guaranteeing
    bit-exact agreement between `fastExpr` and `exactExpr` whenever `syndrome = 0`. -/
theorem checkSpecSyndromeCert_sound (cert : SpecSyndromeCert)
    (h : checkSpecSyndromeCert cert = true) :
    speculativeGuardOk cert.rule := by
  unfold checkSpecSyndromeCert at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨hrns, hbody⟩ := h
  cases hk : cert.kind with
  | divMagic15 varName d m s =>
      rw [hk] at hbody
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hbody
      obtain ⟨⟨⟨⟨⟨⟨_, hd_pos⟩, hd_lt⟩, hm_lt⟩, hs_lt⟩, hmc⟩, hrule⟩ := hbody
      rw [hrule]
      intro kind slices env mem v cE hev
      unfold evalRvsdgExpr mkDivMagic15Rule at hev ⊢
      simp only [liftExpr, evalExpr] at hev
      cases hlu : envLookup env varName with
      | none => simp [hlu] at hev
      | some vx =>
          cases vx with
          | scalar bx =>
              have hw32 : Ty.i32.scalarWidth ≠ 0 := by decide
              simp only [hlu, Val.ofTy, Ty.scalarWidth, show (32 : Nat) ≠ 0 by decide, ↓reduceIte,
                Option.map_some, scalarOf, Option.some.injEq, Prod.mk.injEq] at hev
              obtain ⟨rfl, _⟩ := hev
              refine ⟨(evalBinop .i32 .band bx (Val.maskToWidth 32 maskHigh17I32)).1, 0, ?_, ?_⟩
              · simp [liftExpr, evalExpr, hlu, Val.ofTy, Ty.scalarWidth, scalarOf, evalBinop]
              · intro hz
                simp only [evalBinop, Ty.scalarWidth] at hz
                have hrange := maskHigh17_zero_implies_range bx hz
                have hmagic := evalBinop_i32_div_eq_magic15 bx d m s hd_pos hd_lt hm_lt hs_lt hmc hrange.1
                exact ⟨_, by
                  simp only [liftExpr, evalExpr, hlu, Val.ofTy, Ty.scalarWidth,
                    show (32 : Nat) ≠ 0 by decide, ↓reduceIte, Option.map_some,
                    scalarOf, Option.some.injEq, Prod.mk.injEq]
                  exact ⟨congrArg Val.scalar (by simpa [evalBinop, Ty.scalarWidth] using hmagic), rfl⟩⟩
          | _ => simp [hlu, Option.map_some, Val.ofTy, Ty.scalarWidth, scalarOf] at hev
  | remMagic15 varName d m s =>
      rw [hk] at hbody
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hbody
      obtain ⟨⟨⟨⟨⟨⟨_, hd_pos⟩, hd_lt⟩, hm_lt⟩, hs_lt⟩, hmc⟩, hrule⟩ := hbody
      rw [hrule]
      intro kind slices env mem v cE hev
      unfold evalRvsdgExpr mkRemMagic15Rule at hev ⊢
      simp only [liftExpr, evalExpr] at hev
      cases hlu : envLookup env varName with
      | none => simp [hlu] at hev
      | some vx =>
          cases vx with
          | scalar bx =>
              simp only [hlu, Val.ofTy, Ty.scalarWidth, show (32 : Nat) ≠ 0 by decide, ↓reduceIte,
                Option.map_some, scalarOf, Option.some.injEq, Prod.mk.injEq] at hev
              obtain ⟨rfl, _⟩ := hev
              refine ⟨(evalBinop .i32 .band bx (Val.maskToWidth 32 maskHigh17I32)).1, 0, ?_, ?_⟩
              · simp [liftExpr, evalExpr, hlu, Val.ofTy, Ty.scalarWidth, scalarOf, evalBinop]
              · intro hz
                simp only [evalBinop, Ty.scalarWidth] at hz
                have hrange := maskHigh17_zero_implies_range bx hz
                have hmagic := evalBinop_i32_rem_eq_magic15 bx d m s hd_pos hd_lt hm_lt hs_lt hmc hrange.1
                exact ⟨_, by
                  simp only [liftExpr, evalExpr, hlu, Val.ofTy, Ty.scalarWidth,
                    show (32 : Nat) ≠ 0 by decide, ↓reduceIte, Option.map_some,
                    scalarOf, Option.some.injEq, Prod.mk.injEq]
                  exact ⟨congrArg Val.scalar (by simpa [evalBinop, Ty.scalarWidth] using hmagic), rfl⟩⟩
          | _ => simp [hlu, Option.map_some, Val.ofTy, Ty.scalarWidth, scalarOf] at hev
  | nonnegHalfSatAdd w varA varB =>
      rw [hk] at hbody
      simp only [Bool.and_eq_true, beq_iff_eq] at hbody
      obtain ⟨_, hrule⟩ := hbody
      rw [hrule]
      intro kind slices env mem v cE hev
      unfold evalRvsdgExpr mkNonnegHalfSatAddRule at hev ⊢
      simp only [liftExpr, evalExpr] at hev
      cases hluA : envLookup env varA with
      | none => simp [hluA] at hev
      | some va =>
          cases va with
          | scalar ba =>
              cases hluB : envLookup env varB with
              | none => simp [hluA, hluB] at hev
              | some vb =>
                  cases vb with
                  | scalar bb =>
                      simp only [hluA, hluB, Option.map_some, scalarOf,
                        Option.some.injEq, Prod.mk.injEq] at hev
                      obtain ⟨rfl, _⟩ := hev
                      have hw_ne0 : w.signedTy.scalarWidth ≠ 0 := by cases w <;> decide
                      let synVal := Val.maskToWidth 32
                        (Val.maskToWidth w.signedTy.scalarWidth
                          ((Val.maskToWidth w.signedTy.scalarWidth (ba ||| bb)) &&&
                            Val.maskToWidth w.signedTy.scalarWidth (BitVec.ofNat 128 (halfRangeSyndromeMask w))))
                      refine ⟨synVal, 0, ?_, ?_⟩
                      · cases w <;>
                          simp [liftExpr, evalExpr, hluA, hluB, Val.ofTy, Ty.scalarWidth,
                            SpecLaneWidth.signedTy, scalarOf, evalBinop, synVal]
                      · intro hz
                        have hms := halfRange_zero_implies_masked w ba bb hz
                        have hsat_eq :
                            (evalBinop w.signedTy .add
                              (Val.maskToWidth w.signedTy.scalarWidth
                                (ba &&& Val.maskToWidth w.signedTy.scalarWidth (BitVec.ofNat 128 (halfRangeLowMask w))))
                              (Val.maskToWidth w.signedTy.scalarWidth
                                (bb &&& Val.maskToWidth w.signedTy.scalarWidth (BitVec.ofNat 128 (halfRangeLowMask w))))).1 =
                            (evalBinop w.signedTy .add ba bb).1 := by
                          simp only [evalBinop]
                          unfold satAdd Val.toIntOf Val.toSigned
                          have hsig : w.signedTy.isSigned = true := by cases w <;> decide
                          simp only [hsig, ↓reduceIte]
                          rw [hms.1, hms.2]
                          have hid : ∀ z : BitVec 128,
                              Val.maskToWidth w.signedTy.scalarWidth (Val.maskToWidth w.signedTy.scalarWidth z) =
                                Val.maskToWidth w.signedTy.scalarWidth z := by
                            intro z; unfold Val.maskToWidth; apply BitVec.eq_of_toNat_eq
                            simp only [BitVec.toNat_ofNat]
                            have hW128 : 2 ^ w.signedTy.scalarWidth ≤ 2 ^ 128 := by cases w <;> decide
                            have h1 : z.toNat % 2 ^ w.signedTy.scalarWidth < 2 ^ w.signedTy.scalarWidth :=
                              Nat.mod_lt _ (Nat.pow_pos (by decide))
                            have h2 : z.toNat % 2 ^ w.signedTy.scalarWidth < 2 ^ 128 := Nat.lt_of_lt_of_le h1 hW128
                            rw [Nat.mod_eq_of_lt h2, Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2]
                          rw [hid ba, hid bb]
                        exact ⟨_, by
                          simp only [liftExpr, evalExpr, hluA, hluB, Val.ofTy, hw_ne0, ↓reduceIte,
                            Option.map_some, scalarOf, evalBinop,
                            Option.some.injEq, Prod.mk.injEq]
                          exact ⟨congrArg Val.scalar (by simpa [evalBinop] using hsat_eq), rfl⟩⟩
                  | _ => simp [hluA, hluB, Option.map_some, scalarOf] at hev
          | _ =>
              cases hluB : envLookup env varB <;> simp [hluA, hluB, Option.map_some, scalarOf] at hev
  | sloppyI8x16Add varA varB =>
      rw [hk] at hbody
      simp only [Bool.and_eq_true, beq_iff_eq] at hbody
      obtain ⟨_, hrule⟩ := hbody
      rw [hrule]
      intro kind slices env mem v cE hev
      unfold evalRvsdgExpr mkSloppyI8x16AddRule at hev ⊢
      obtain ⟨ba, bb, hluA, hluB⟩ := evalExactScalarI8x16_needs_vars kind slices env mem varA varB v cE hev
      obtain ⟨covExact, hExact⟩ := evalExactScalarI8x16_eq_laneOp8 kind slices env mem varA varB ba bb hluA hluB
      rw [hExact] at hev
      injection hev with hp
      have hv_eq : v = .scalar (laneOp8 false true ba bb).1 := (Prod.mk.inj hp).1.symm
      subst hv_eq
      let svec : BitVec 128 := Val.maskToWidth 128 (Val.maskToWidth 128 (ba ||| bb) &&& Val.maskToWidth 128 mC0_128)
      have hsvec_eq : svec = (ba ||| bb) &&& mC0_128 := by
        simp only [svec, Val.maskToWidth]
        have hm128 : ∀ x : BitVec 128, BitVec.ofNat 128 (x.toNat % 2 ^ 128) = x := fun x => by
          apply BitVec.eq_of_toNat_eq; simp [Nat.mod_eq_of_lt x.isLt]
        rw [hm128, hm128, hm128]
      let synVal : BitVec 128 :=
        Val.maskToWidth 32
          (Val.maskToWidth 32
            (Val.maskToWidth 32 (BitVec.ofNat 128 ((lanes16Of128 svec).getD 0 0) |||
                                 BitVec.ofNat 128 ((lanes16Of128 svec).getD 1 0)) |||
             Val.maskToWidth 32 (BitVec.ofNat 128 ((lanes16Of128 svec).getD 2 0) |||
                                 BitVec.ofNat 128 ((lanes16Of128 svec).getD 3 0))) |||
           Val.maskToWidth 32
            (Val.maskToWidth 32 (BitVec.ofNat 128 ((lanes16Of128 svec).getD 4 0) |||
                                 BitVec.ofNat 128 ((lanes16Of128 svec).getD 5 0)) |||
             Val.maskToWidth 32 (BitVec.ofNat 128 ((lanes16Of128 svec).getD 6 0) |||
                                 BitVec.ofNat 128 ((lanes16Of128 svec).getD 7 0))))
      refine ⟨synVal, 0, ?_, ?_⟩
      · have hof128 : Val.ofTy .v128 mC0_128 = some (.scalar (Val.maskToWidth 128 mC0_128)) := by
          simp [Val.ofTy, Ty.scalarWidth]
        have hof32_0 : Val.ofTy .i32 0 = some (.scalar 0) := by
          simp [Val.ofTy, Ty.scalarWidth, Val.maskToWidth]
        simp only [mkI8x16NonnegHalfSyndromeExpr, liftExpr, evalExpr, hluA, hluB, hof128, hof32_0,
          Option.map_some, scalarOf, evalBinop, evalLane, Ty.scalarWidth, svec, synVal]
        rfl
      · intro hz
        have hsvec0 : svec = 0#128 := or8_lanes16_zero_implies_vec_zero svec hz
        rw [hsvec_eq] at hsvec0
        have hsat_eq := i8x16_nonnegHalf_syndrome_implies_satU_eq_satS ba bb hsvec0
        exact ⟨_, by
          simp only [liftExpr, evalExpr, hluA, hluB, Option.map_some, scalarOf, evalLane, hsat_eq]; rfl⟩

end WrelaSpec
