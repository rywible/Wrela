/-
  WrelaSpec.CompileDevArith — complete mathematical equivalence proofs
  between `.Wrela` Core scalar/fixed-point/v128 operational semantics
  (`Types.lean`, `Eval.lean`) and audited WebAssembly operations
  (`WasmAudit.lean`):
  * All sub-32-bit & 32-bit scalar/fixed-point types (`i8`, `u8`, `i16`,
    `u16`, `fix16`, `q15`, `q12`, `bam16`, `i32`): widening, saturating
    add/sub, fixed-point saturating multiply, bitwise, shifts, comparisons,
    unary ops.
  * 64-bit signed saturating `add`, `sub`, and `mul` (via exact 32×32
    split overflow detection, no 128-bit hardware ops).
  * Software binary restoring `udivmod64` (64 iterations, zero hardware
    `div`/`rem` opcodes) and exact Euclidean `safeDiv`/`safeRem` adjustment
    for all scalar and fixed-point types.
  * Remaining `v128` lane ops (`popcnt8`, `shl8`, `shr8`, `shrS8`,
    `shl16`, `shr16`, `shrS16`, `insert8`, `insert16`).
-/
import WrelaSpec.CompileDevCore

namespace WrelaSpec

/-! ## 1. Universal sub-32-bit & 32-bit scalar/fixed-point arithmetic -/

/-- Exact signed/unsigned range bounds for scalar types of width `≤ 32`. -/
def scalarLoInt (ty : Ty) : Int :=
  if ty.isSigned then -(2 ^ (ty.scalarWidth - 1) : Int) else 0

def scalarHiInt (ty : Ty) : Int :=
  if ty.isSigned then (2 ^ (ty.scalarWidth - 1) : Int) - 1
  else (2 ^ ty.scalarWidth : Int) - 1

theorem scalarBounds_in_i64 (ty : Ty) (hs : ty.isScalar = true) (hw : ty.scalarWidth ≤ 32) :
    -(2 ^ 63 : Int) ≤ scalarLoInt ty ∧ scalarLoInt ty ≤ scalarHiInt ty ∧
    scalarHiInt ty < 2 ^ 63 := by
  cases ty with
  | i8 | u8 | i16 | u16 | fix16 | q15 | q12 | bam16 | i32 => decide
  | i64 => exact absurd hw (by decide)
  | _ => exact Bool.noConfusion hs

theorem toIntOf_in_scalarBounds (ty : Ty) (hs : ty.isScalar = true) (hw : ty.scalarWidth ≤ 32)
    (a : BitVec 128) :
    scalarLoInt ty ≤ Val.toIntOf ty a ∧ Val.toIntOf ty a ≤ scalarHiInt ty := by
  have hlt128 : ∀ w : Nat, w ≤ 32 → a.toNat % 2 ^ w < 2 ^ 128 := by
    intro w hle
    exact Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.pow_pos (by decide)))
      (Nat.pow_le_pow_right (by decide) (by omega))
  cases ty with
  | i8 | u8 | i16 | u16 | fix16 | q15 | q12 | bam16 | i32 =>
      unfold Val.toIntOf Val.toSigned Val.toUnsigned Val.maskToWidth scalarLoInt scalarHiInt
      simp only [Ty.isSigned, Ty.scalarWidth, BitVec.toNat_ofNat, ↓reduceIte,
        Bool.false_eq_true, show ¬(8 = 0) by decide, show ¬(16 = 0) by decide,
        show ¬(32 = 0) by decide]
      first
      | (rw [Nat.mod_eq_of_lt (hlt128 8 (by decide))]; split <;> omega)
      | (rw [Nat.mod_eq_of_lt (hlt128 16 (by decide))]; split <;> omega)
      | (rw [Nat.mod_eq_of_lt (hlt128 32 (by decide))]; split <;> omega)
      | (rw [Nat.mod_eq_of_lt (hlt128 8 (by decide))]; omega)
      | (rw [Nat.mod_eq_of_lt (hlt128 16 (by decide))]; omega)
  | i64 => exact absurd hw (by decide)
  | _ => exact Bool.noConfusion hs

/-- Sign-extension of an 8-bit or 16-bit value inside `BitVec 32` via
    `(a <<< (32 - w)) >>>_s (32 - w)` equals `Val.toIntOf ty`. -/
theorem s32_sext8 (a : BitVec 32) (ha : a.toNat < 256) :
    WVal.s32 (BitVec.ofInt 32 (WVal.s32 (a <<< 24) / 2 ^ 24)) =
      if a.toNat < 128 then (a.toNat : Int) else (a.toNat : Int) - 256 := by
  have hshl : (a <<< 24).toNat = a.toNat * 2 ^ 24 % 2 ^ 32 := by
    simp [BitVec.toNat_shiftLeft, Nat.shiftLeft_eq]
  have hlt32 : a.toNat * 2 ^ 24 < 2 ^ 32 := by omega
  rw [Nat.mod_eq_of_lt hlt32] at hshl
  unfold WVal.s32
  by_cases h1 : a.toNat < 128
  · have hs1 : (a <<< 24).toNat < 2 ^ 31 := by omega
    rw [ite_eq_left hs1, hshl, ite_eq_left h1]
    have hdiv : ((a.toNat * 2 ^ 24 : Nat) : Int) / (2 ^ 24 : Int) = (a.toNat : Int) := by
      rw [Int.natCast_mul, Int.natCast_pow]; exact Int.mul_ediv_cancel _ (by decide)
    rw [hdiv]
    have hbv : (BitVec.ofInt 32 (a.toNat : Int)).toNat = a.toNat := by
      simp only [BitVec.toNat_ofInt]
      rw [show ((2 ^ 32 : Nat) : Int) = (2 ^ 32 : Int) by rfl,
        Int.emod_eq_of_lt (by omega : (0 : Int) ≤ a.toNat) (by omega)]
      omega
    rw [hbv, ite_eq_left (by omega)]
  · have hs1 : ¬((a <<< 24).toNat < 2 ^ 31) := by omega
    rw [ite_eq_right hs1, hshl, ite_eq_right h1]
    have hdiv : (((a.toNat * 2 ^ 24 : Nat) : Int) - 2 ^ 32) / (2 ^ 24 : Int) =
        (a.toNat : Int) - 256 := by
      have heq : ((a.toNat * 2 ^ 24 : Nat) : Int) - 2 ^ 32 =
          ((a.toNat : Int) - 256) * 2 ^ 24 := by
        rw [Int.natCast_mul, Int.natCast_pow, Int.sub_mul]; omega
      rw [heq, Int.mul_ediv_cancel _ (by decide)]
    rw [hdiv]
    have hbv : (BitVec.ofInt 32 ((a.toNat : Int) - 256)).toNat = 2 ^ 32 + a.toNat - 256 := by
      simp only [BitVec.toNat_ofInt]
      have hm : ((a.toNat : Int) - 256) % (2 ^ 32 : Int) = (a.toNat : Int) - 256 + 2 ^ 32 := by
        have h := Int.emod_eq_of_lt (a := (a.toNat : Int) - 256 + 2 ^ 32) (b := 2 ^ 32)
          (by omega) (by omega)
        rwa [Int.add_emod_right] at h
      rw [show ((2 ^ 32 : Nat) : Int) = (2 ^ 32 : Int) by rfl, hm]
      omega
    rw [hbv, ite_eq_right (by omega)]
    omega

theorem s32_sext16 (a : BitVec 32) (ha : a.toNat < 65536) :
    WVal.s32 (BitVec.ofInt 32 (WVal.s32 (a <<< 16) / 2 ^ 16)) =
      if a.toNat < 32768 then (a.toNat : Int) else (a.toNat : Int) - 65536 := by
  have hshl : (a <<< 16).toNat = a.toNat * 2 ^ 16 % 2 ^ 32 := by
    simp [BitVec.toNat_shiftLeft, Nat.shiftLeft_eq]
  have hlt32 : a.toNat * 2 ^ 16 < 2 ^ 32 := by omega
  rw [Nat.mod_eq_of_lt hlt32] at hshl
  unfold WVal.s32
  by_cases h1 : a.toNat < 32768
  · have hs1 : (a <<< 16).toNat < 2 ^ 31 := by omega
    rw [ite_eq_left hs1, hshl, ite_eq_left h1]
    have hdiv : ((a.toNat * 2 ^ 16 : Nat) : Int) / (2 ^ 16 : Int) = (a.toNat : Int) := by
      rw [Int.natCast_mul, Int.natCast_pow]; exact Int.mul_ediv_cancel _ (by decide)
    rw [hdiv]
    have hbv : (BitVec.ofInt 32 (a.toNat : Int)).toNat = a.toNat := by
      simp only [BitVec.toNat_ofInt]
      rw [show ((2 ^ 32 : Nat) : Int) = (2 ^ 32 : Int) by rfl,
        Int.emod_eq_of_lt (by omega : (0 : Int) ≤ a.toNat) (by omega)]
      omega
    rw [hbv, ite_eq_left (by omega)]
  · have hs1 : ¬((a <<< 16).toNat < 2 ^ 31) := by omega
    rw [ite_eq_right hs1, hshl, ite_eq_right h1]
    have hdiv : (((a.toNat * 2 ^ 16 : Nat) : Int) - 2 ^ 32) / (2 ^ 16 : Int) =
        (a.toNat : Int) - 65536 := by
      have heq : ((a.toNat * 2 ^ 16 : Nat) : Int) - 2 ^ 32 =
          ((a.toNat : Int) - 65536) * 2 ^ 16 := by
        rw [Int.natCast_mul, Int.natCast_pow, Int.sub_mul]; omega
      rw [heq, Int.mul_ediv_cancel _ (by decide)]
    rw [hdiv]
    have hbv : (BitVec.ofInt 32 ((a.toNat : Int) - 65536)).toNat = 2 ^ 32 + a.toNat - 65536 := by
      simp only [BitVec.toNat_ofInt]
      have hm : ((a.toNat : Int) - 65536) % (2 ^ 32 : Int) = (a.toNat : Int) - 65536 + 2 ^ 32 := by
        have h := Int.emod_eq_of_lt (a := (a.toNat : Int) - 65536 + 2 ^ 32) (b := 2 ^ 32)
          (by omega) (by omega)
        rwa [Int.add_emod_right] at h
      rw [show ((2 ^ 32 : Nat) : Int) = (2 ^ 32 : Int) by rfl, hm]
      omega
    rw [hbv, ite_eq_right (by omega)]
    omega

/-- Generalized `clampI64` + wrap + mask = `clampPack ty.scalarWidth ty.isSigned x`
    for ALL scalar/fixed-point types of width `≤ 32`. -/
theorem clampI64_to_ty_eq_clampPack (ty : Ty) (hs : ty.isScalar = true)
    (hw : ty.scalarWidth ≤ 32) (x : Int)
    (hlo : -(2 ^ 63 : Int) ≤ x) (hhi : x < 2 ^ 63) :
    let v0 : BitVec 64 := BitVec.ofInt 64 x
    let lo64 : BitVec 64 := BitVec.ofInt 64 (scalarLoInt ty)
    let hi64 : BitVec 64 := BitVec.ofInt 64 (scalarHiInt ty)
    let v1 : BitVec 64 := if WVal.s64 v0 < WVal.s64 lo64 then lo64 else v0
    let v2 : BitVec 64 := if WVal.s64 v1 > WVal.s64 hi64 then hi64 else v1
    let w32 : BitVec 32 := BitVec.ofNat 32 (v2.toNat % 2 ^ 32)
    let res : BitVec 32 :=
      if ty.scalarWidth == 8 then w32 &&& BitVec.ofNat 32 255
      else if ty.scalarWidth == 16 then w32 &&& BitVec.ofNat 32 65535
      else w32
    res = BitVec.ofNat 32 (clampPack ty.scalarWidth ty.isSigned x).toNat := by
  intro v0 lo64 hi64 v1 v2 w32 res
  have hsb := scalarBounds_in_i64 ty hs hw
  have hs0 : WVal.s64 v0 = x := s64_ofInt_in_range x hlo hhi
  have hsl : WVal.s64 lo64 = scalarLoInt ty :=
    s64_ofInt_in_range (scalarLoInt ty) hsb.1 (by omega)
  have hsh : WVal.s64 hi64 = scalarHiInt ty :=
    s64_ofInt_in_range (scalarHiInt ty) (by omega) hsb.2.2
  have hv2 : v2 = BitVec.ofInt 64 (max (scalarLoInt ty) (min (scalarHiInt ty) x)) := by
    show (if WVal.s64 v1 > WVal.s64 hi64 then hi64 else v1) = _
    by_cases h1 : x < scalarLoInt ty
    · have hv1 : v1 = lo64 := by
        show (if WVal.s64 v0 < WVal.s64 lo64 then lo64 else v0) = lo64
        rw [hs0, hsl, ite_eq_left h1]
      rw [hv1, hsl, hsh, ite_eq_right (by omega)]
      exact congrArg (BitVec.ofInt 64) (by omega)
    · have hv1 : v1 = v0 := by
        show (if WVal.s64 v0 < WVal.s64 lo64 then lo64 else v0) = v0
        rw [hs0, hsl, ite_eq_right h1]
      rw [hv1, hs0, hsh]
      by_cases h2 : x > scalarHiInt ty
      · rw [ite_eq_left h2]
        exact congrArg (BitVec.ofInt 64) (by omega)
      · rw [ite_eq_right h2]
        exact congrArg (BitVec.ofInt 64) (by omega)
  have hcl_range : scalarLoInt ty ≤ max (scalarLoInt ty) (min (scalarHiInt ty) x) ∧
      max (scalarLoInt ty) (min (scalarHiInt ty) x) ≤ scalarHiInt ty := by omega
  have hmask8 : ∀ n : Nat, (BitVec.ofNat 32 n &&& BitVec.ofNat 32 255).toNat = n % 256 := by
    intro n
    simp only [BitVec.toNat_and, BitVec.toNat_ofNat,
      show 255 % 2 ^ 32 = 2 ^ 8 - 1 by decide]
    rw [Nat.and_two_pow_sub_one_eq_mod (n % 2 ^ 32) 8]
    exact Nat.mod_mod_of_dvd n (by decide : 2 ^ 8 ∣ 2 ^ 32)
  have hmask16 : ∀ n : Nat, (BitVec.ofNat 32 n &&& BitVec.ofNat 32 65535).toNat = n % 65536 := by
    intro n
    simp only [BitVec.toNat_and, BitVec.toNat_ofNat,
      show 65535 % 2 ^ 32 = 2 ^ 16 - 1 by decide]
    rw [Nat.and_two_pow_sub_one_eq_mod (n % 2 ^ 32) 16]
    exact Nat.mod_mod_of_dvd n (by decide : 2 ^ 16 ∣ 2 ^ 32)
  apply BitVec.eq_of_toNat_eq
  show res.toNat = (BitVec.ofNat 32 (clampPack ty.scalarWidth ty.isSigned x).toNat).toNat
  cases ty with
  | i8 | u8 | i16 | u16 | fix16 | q15 | q12 | bam16 | i32 =>
      simp only [res, w32, hv2, clampPack, scalarLoInt, scalarHiInt,
        Ty.scalarWidth, Ty.isSigned, ↓reduceIte,
        show ¬(8 = 0) by decide, show ¬(16 = 0) by decide, show ¬(32 = 0) by decide,
        show (8 == 8) = true by decide, show (16 == 8) = false by decide,
        show (16 == 16) = true by decide, show (32 == 8) = false by decide,
        show (32 == 16) = false by decide, Bool.false_eq_true] at hcl_range ⊢
      generalize max _ (min _ x) = c at hcl_range ⊢
      try rw [hmask8]
      try rw [hmask16]
      simp only [BitVec.toNat_ofNat, BitVec.toNat_ofInt]
      by_cases hneg : 0 ≤ c
      · have hm64 : c % (2 ^ 64 : Int) = c := Int.emod_eq_of_lt hneg (by omega)
        rw [show ((2 ^ 64 : Nat) : Int) = (2 ^ 64 : Int) by rfl, hm64]
        first
        | (rw [show ((2 ^ 8 : Nat) : Int) = (2 ^ 8 : Int) by rfl,
             Int.emod_eq_of_lt hneg (by omega)]; omega)
        | (rw [show ((2 ^ 16 : Nat) : Int) = (2 ^ 16 : Int) by rfl,
             Int.emod_eq_of_lt hneg (by omega)]; omega)
        | (rw [show ((2 ^ 32 : Nat) : Int) = (2 ^ 32 : Int) by rfl,
             Int.emod_eq_of_lt hneg (by omega)]; omega)
      · have hm64 : c % (2 ^ 64 : Int) = c + 2 ^ 64 := by
          have h := Int.emod_eq_of_lt (a := c + 2 ^ 64) (b := 2 ^ 64) (by omega) (by omega)
          rwa [Int.add_emod_right] at h
        rw [show ((2 ^ 64 : Nat) : Int) = (2 ^ 64 : Int) by rfl, hm64]
        first
        | (have hmW : c % (2 ^ 8 : Int) = c + 2 ^ 8 := by
             have h := Int.emod_eq_of_lt (a := c + 2 ^ 8) (b := 2 ^ 8) (by omega) (by omega)
             rwa [Int.add_emod_right] at h
           rw [show ((2 ^ 8 : Nat) : Int) = (2 ^ 8 : Int) by rfl, hmW]; omega)
        | (have hmW : c % (2 ^ 16 : Int) = c + 2 ^ 16 := by
             have h := Int.emod_eq_of_lt (a := c + 2 ^ 16) (b := 2 ^ 16) (by omega) (by omega)
             rwa [Int.add_emod_right] at h
           rw [show ((2 ^ 16 : Nat) : Int) = (2 ^ 16 : Int) by rfl, hmW]; omega)
        | (have hmW : c % (2 ^ 32 : Int) = c + 2 ^ 32 := by
             have h := Int.emod_eq_of_lt (a := c + 2 ^ 32) (b := 2 ^ 32) (by omega) (by omega)
             rwa [Int.add_emod_right] at h
           rw [show ((2 ^ 32 : Nat) : Int) = (2 ^ 32 : Int) by rfl, hmW]; omega)
        | omega
  | i64 => exact absurd hw (by decide)
  | _ => exact Bool.noConfusion hs

/-! ## 2. 64-bit signed saturating `add`, `sub`, and `mul` -/

theorem satAdd_i64_branchless (a b : BitVec 64) :
    let sum := a + b
    let max64 : BitVec 64 := BitVec.ofInt 64 (2 ^ 63 - 1)
    let min64 : BitVec 64 := BitVec.ofInt 64 (-(2 ^ 63 : Int))
    let ovPos : Bool := decide (WVal.s64 b > 0) && decide (WVal.s64 a > WVal.s64 (max64 - b))
    let r1 : BitVec 64 := if !ovPos then sum else max64
    let ovNeg : Bool := decide (WVal.s64 b < 0) && decide (WVal.s64 a < WVal.s64 (min64 - b))
    let r2 : BitVec 64 := if !ovNeg then r1 else min64
    r2 = clampPack 64 true (WVal.s64 a + WVal.s64 b) := by
  intro sum max64 min64 ovPos r1 ovNeg r2
  have ha := s64_range a
  have hb := s64_range b
  have hmax : WVal.s64 max64 = 2 ^ 63 - 1 :=
    s64_ofInt_in_range (2 ^ 63 - 1) (by decide) (by decide)
  have hmin : WVal.s64 min64 = -(2 ^ 63 : Int) :=
    s64_ofInt_in_range (-(2 ^ 63 : Int)) (by decide) (by decide)
  have hsum_eq : sum = BitVec.ofInt 64 (WVal.s64 a + WVal.s64 b) := by
    have ha' : a = BitVec.ofInt 64 (WVal.s64 a) := by
      apply s64_injective; rw [s64_ofInt_in_range _ ha.1 ha.2]
    have hb' : b = BitVec.ofInt 64 (WVal.s64 b) := by
      apply s64_injective; rw [s64_ofInt_in_range _ hb.1 hb.2]
    calc a + b = BitVec.ofInt 64 (WVal.s64 a) + BitVec.ofInt 64 (WVal.s64 b) := by rw [← ha', ← hb']
      _ = BitVec.ofInt 64 (WVal.s64 a + WVal.s64 b) := (BitVec.ofInt_add (n := 64) _ _).symm
  have hmb : ∀ (_ : WVal.s64 b > 0), WVal.s64 (max64 - b) = 2 ^ 63 - 1 - WVal.s64 b := by
    intro hbp
    have hb' : b = BitVec.ofInt 64 (WVal.s64 b) := by
      apply s64_injective; rw [s64_ofInt_in_range _ hb.1 hb.2]
    have hsub : max64 - b = BitVec.ofInt 64 (2 ^ 63 - 1 - WVal.s64 b) := by
      calc max64 - b = BitVec.ofInt 64 (2 ^ 63 - 1) - BitVec.ofInt 64 (WVal.s64 b) := by rw [← hb']
        _ = BitVec.ofInt 64 (2 ^ 63 - 1 - WVal.s64 b) := bv64_ofInt_sub _ _
    rw [hsub]
    exact s64_ofInt_in_range _ (by omega) (by omega)
  have hnb : ∀ (_ : WVal.s64 b < 0), WVal.s64 (min64 - b) = -(2 ^ 63 : Int) - WVal.s64 b := by
    intro hbn
    have hb' : b = BitVec.ofInt 64 (WVal.s64 b) := by
      apply s64_injective; rw [s64_ofInt_in_range _ hb.1 hb.2]
    have hsub : min64 - b = BitVec.ofInt 64 (-(2 ^ 63 : Int) - WVal.s64 b) := by
      calc min64 - b = BitVec.ofInt 64 (-(2 ^ 63 : Int)) - BitVec.ofInt 64 (WVal.s64 b) := by rw [← hb']
        _ = BitVec.ofInt 64 (-(2 ^ 63 : Int) - WVal.s64 b) := bv64_ofInt_sub _ _
    rw [hsub]
    exact s64_ofInt_in_range _ (by omega) (by omega)
  unfold clampPack
  simp only [show ¬(64 = 0) by decide, ↓reduceIte, show (2 ^ (64 - 1) : Int) = 2 ^ 63 by decide]
  by_cases hbp : WVal.s64 b > 0
  · have hbn : ¬(WVal.s64 b < 0) := by omega
    have hovN : ovNeg = false := by simp [ovNeg, hbn]
    have hm := hmb hbp
    by_cases hov : WVal.s64 a + WVal.s64 b > 2 ^ 63 - 1
    · have hovP : ovPos = true := by simp [ovPos, hbp, hm]; omega
      simp only [r2, r1, hovN, hovP, Bool.not_false, Bool.not_true, ↓reduceIte]
      exact congrArg (BitVec.ofInt 64) (by omega)
    · have hovP : ovPos = false := by simp [ovPos, hbp, hm]; omega
      simp only [r2, r1, hovN, hovP, Bool.not_false, ↓reduceIte, hsum_eq]
      exact congrArg (BitVec.ofInt 64) (by omega)
  · by_cases hbn : WVal.s64 b < 0
    · have hovP : ovPos = false := by simp [ovPos, hbp]
      have hn := hnb hbn
      by_cases hov : WVal.s64 a + WVal.s64 b < -(2 ^ 63 : Int)
      · have hovN : ovNeg = true := by simp [ovNeg, hbn, hn]; omega
        simp only [r2, hovN, Bool.not_true, ↓reduceIte]
        exact congrArg (BitVec.ofInt 64) (by omega)
      · have hovN : ovNeg = false := by simp [ovNeg, hbn, hn]; omega
        simp only [r2, r1, hovN, hovP, Bool.not_false, ↓reduceIte, hsum_eq]
        exact congrArg (BitVec.ofInt 64) (by omega)
    · have hb0 : WVal.s64 b = 0 := by omega
      have hovP : ovPos = false := by simp [ovPos, hbp]
      have hovN : ovNeg = false := by simp [ovNeg, hbn]
      simp only [r2, r1, hovN, hovP, Bool.not_false, ↓reduceIte, hsum_eq]
      exact congrArg (BitVec.ofInt 64) (by omega)

theorem satSub_i64_branchless (a b : BitVec 64) :
    let diff := a - b
    let max64 : BitVec 64 := BitVec.ofInt 64 (2 ^ 63 - 1)
    let min64 : BitVec 64 := BitVec.ofInt 64 (-(2 ^ 63 : Int))
    let ovPos : Bool := decide (WVal.s64 b < 0) && decide (WVal.s64 a > WVal.s64 (max64 + b))
    let r1 : BitVec 64 := if !ovPos then diff else max64
    let ovNeg : Bool := decide (WVal.s64 b > 0) && decide (WVal.s64 a < WVal.s64 (min64 + b))
    let r2 : BitVec 64 := if !ovNeg then r1 else min64
    r2 = clampPack 64 true (WVal.s64 a - WVal.s64 b) := by
  intro diff max64 min64 ovPos r1 ovNeg r2
  have ha := s64_range a
  have hb := s64_range b
  have hdiff_eq : diff = BitVec.ofInt 64 (WVal.s64 a - WVal.s64 b) := by
    have ha' : a = BitVec.ofInt 64 (WVal.s64 a) := by
      apply s64_injective; rw [s64_ofInt_in_range _ ha.1 ha.2]
    have hb' : b = BitVec.ofInt 64 (WVal.s64 b) := by
      apply s64_injective; rw [s64_ofInt_in_range _ hb.1 hb.2]
    calc a - b = BitVec.ofInt 64 (WVal.s64 a) - BitVec.ofInt 64 (WVal.s64 b) := by rw [← ha', ← hb']
      _ = BitVec.ofInt 64 (WVal.s64 a - WVal.s64 b) := bv64_ofInt_sub _ _
  have hmb : ∀ (_ : WVal.s64 b < 0), WVal.s64 (max64 + b) = 2 ^ 63 - 1 + WVal.s64 b := by
    intro hbn
    have hb' : b = BitVec.ofInt 64 (WVal.s64 b) := by
      apply s64_injective; rw [s64_ofInt_in_range _ hb.1 hb.2]
    have hadd : max64 + b = BitVec.ofInt 64 (2 ^ 63 - 1 + WVal.s64 b) := by
      calc max64 + b = BitVec.ofInt 64 (2 ^ 63 - 1) + BitVec.ofInt 64 (WVal.s64 b) := by rw [← hb']
        _ = BitVec.ofInt 64 (2 ^ 63 - 1 + WVal.s64 b) := (BitVec.ofInt_add (n := 64) _ _).symm
    rw [hadd]
    exact s64_ofInt_in_range _ (by omega) (by omega)
  have hnb : ∀ (_ : WVal.s64 b > 0), WVal.s64 (min64 + b) = -(2 ^ 63 : Int) + WVal.s64 b := by
    intro hbp
    have hb' : b = BitVec.ofInt 64 (WVal.s64 b) := by
      apply s64_injective; rw [s64_ofInt_in_range _ hb.1 hb.2]
    have hadd : min64 + b = BitVec.ofInt 64 (-(2 ^ 63 : Int) + WVal.s64 b) := by
      calc min64 + b = BitVec.ofInt 64 (-(2 ^ 63 : Int)) + BitVec.ofInt 64 (WVal.s64 b) := by rw [← hb']
        _ = BitVec.ofInt 64 (-(2 ^ 63 : Int) + WVal.s64 b) := (BitVec.ofInt_add (n := 64) _ _).symm
    rw [hadd]
    exact s64_ofInt_in_range _ (by omega) (by omega)
  unfold clampPack
  simp only [show ¬(64 = 0) by decide, ↓reduceIte, show (2 ^ (64 - 1) : Int) = 2 ^ 63 by decide]
  by_cases hbn : WVal.s64 b < 0
  · have hbp : ¬(WVal.s64 b > 0) := by omega
    have hovN : ovNeg = false := by simp [ovNeg, hbp]
    have hm := hmb hbn
    by_cases hov : WVal.s64 a - WVal.s64 b > 2 ^ 63 - 1
    · have hovP : ovPos = true := by simp [ovPos, hbn, hm]; omega
      simp only [r2, r1, hovN, hovP, Bool.not_false, Bool.not_true, ↓reduceIte]
      exact congrArg (BitVec.ofInt 64) (by omega)
    · have hovP : ovPos = false := by simp [ovPos, hbn, hm]; omega
      simp only [r2, r1, hovN, hovP, Bool.not_false, ↓reduceIte, hdiff_eq]
      exact congrArg (BitVec.ofInt 64) (by omega)
  · by_cases hbp : WVal.s64 b > 0
    · have hovP : ovPos = false := by simp [ovPos, hbn]
      have hn := hnb hbp
      by_cases hov : WVal.s64 a - WVal.s64 b < -(2 ^ 63 : Int)
      · have hovN : ovNeg = true := by simp [ovNeg, hbp, hn]; omega
        simp only [r2, hovN, Bool.not_true, ↓reduceIte]
        exact congrArg (BitVec.ofInt 64) (by omega)
      · have hovN : ovNeg = false := by simp [ovNeg, hbp, hn]; omega
        simp only [r2, r1, hovN, hovP, Bool.not_false, ↓reduceIte, hdiff_eq]
        exact congrArg (BitVec.ofInt 64) (by omega)
    · have hb0 : WVal.s64 b = 0 := by omega
      have hovP : ovPos = false := by simp [ovPos, hbn]
      have hovN : ovNeg = false := by simp [ovNeg, hbp]
      simp only [r2, r1, hovN, hovP, Bool.not_false, ↓reduceIte, hdiff_eq]
      exact congrArg (BitVec.ofInt 64) (by omega)

theorem abs_bv64_toNat (a : BitVec 64) :
    (if WVal.s64 a < 0 then (0 : BitVec 64) - a else a).toNat = (WVal.s64 a).natAbs := by
  unfold WVal.s64
  have ha := a.isLt
  by_cases h : a.toNat < 2 ^ 63
  · rw [ite_eq_left h, ite_eq_right (by omega)]
    omega
  · rw [ite_eq_right h, ite_eq_left (by omega)]
    simp only [BitVec.toNat_sub]
    have h0 : (0 : BitVec 64).toNat = 0 := rfl
    rw [h0, Nat.add_zero, Nat.mod_eq_of_lt (by omega)]
    omega

/-- Exact 32×32 split saturating 64-bit signed multiply: zero 128-bit
    operations required, matches `clampPack 64 true (s64 a * s64 b)`. -/
theorem satMul_i64_split32 (a b : BitVec 64) :
    let negA : Bool := decide (WVal.s64 a < 0)
    let negB : Bool := decide (WVal.s64 b < 0)
    let ua : BitVec 64 := if negA then 0 - a else a
    let ub : BitVec 64 := if negB then 0 - b else b
    let ahi : BitVec 64 := ua >>> 32
    let alo : BitVec 64 := ua &&& BitVec.ofNat 64 (2 ^ 32 - 1)
    let bhi : BitVec 64 := ub >>> 32
    let blo : BitVec 64 := ub &&& BitVec.ofNat 64 (2 ^ 32 - 1)
    let bothHi : Bool := decide (ahi ≠ 0) && decide (bhi ≠ 0)
    let mid : BitVec 64 := ahi * blo + alo * bhi
    let midOv : Bool := decide (mid >>> 32 ≠ 0)
    let plo : BitVec 64 := alo * blo
    let p : BitVec 64 := plo + (mid <<< 32)
    let carry : Bool := decide (p.toNat < plo.toNat)
    let ov64 : Bool := bothHi || midOv || carry
    let negRes : Bool := negA != negB
    let max64 : BitVec 64 := BitVec.ofInt 64 (2 ^ 63 - 1)
    let min64 : BitVec 64 := BitVec.ofInt 64 (-(2 ^ 63 : Int))
    let posRes : BitVec 64 := if ov64 || decide (p.toNat ≥ 2 ^ 63) then max64 else p
    let negResV : BitVec 64 := if ov64 || decide (p.toNat > 2 ^ 63) then min64 else (0 - p)
    (if negRes then negResV else posRes) = clampPack 64 true (WVal.s64 a * WVal.s64 b) := by
  intro negA negB ua ub ahi alo bhi blo bothHi mid midOv plo p carry ov64 negRes max64 min64 posRes negResV
  have hua : ua.toNat = (WVal.s64 a).natAbs := by
    simpa [ua, negA] using abs_bv64_toNat a
  have hub : ub.toNat = (WVal.s64 b).natAbs := by
    simpa [ub, negB] using abs_bv64_toNat b
  have ha := s64_range a
  have hb := s64_range b
  have hua_le : ua.toNat ≤ 2 ^ 63 := by omega
  have hub_le : ub.toNat ≤ 2 ^ 63 := by omega
  have hahi : ahi.toNat = ua.toNat / 2 ^ 32 := by
    simp only [ahi, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
  have halo : alo.toNat = ua.toNat % 2 ^ 32 := by
    simp only [alo, BitVec.toNat_and, BitVec.toNat_ofNat,
      show (2 ^ 32 - 1) % 2 ^ 64 = 2 ^ 32 - 1 by decide]
    exact Nat.and_two_pow_sub_one_eq_mod ua.toNat 32
  have hbhi : bhi.toNat = ub.toNat / 2 ^ 32 := by
    simp only [bhi, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
  have hblo : blo.toNat = ub.toNat % 2 ^ 32 := by
    simp only [blo, BitVec.toNat_and, BitVec.toNat_ofNat,
      show (2 ^ 32 - 1) % 2 ^ 64 = 2 ^ 32 - 1 by decide]
    exact Nat.and_two_pow_sub_one_eq_mod ub.toNat 32
  have hdecompA : ua.toNat = ahi.toNat * 2 ^ 32 + alo.toNat := by
    rw [hahi, halo]; have := Nat.div_add_mod ua.toNat (2 ^ 32); omega
  have hdecompB : ub.toNat = bhi.toNat * 2 ^ 32 + blo.toNat := by
    rw [hbhi, hblo]; have := Nat.div_add_mod ub.toNat (2 ^ 32); omega
  have hprodAbs : (WVal.s64 a * WVal.s64 b).natAbs = ua.toNat * ub.toNat := by
    rw [Int.natAbs_mul, hua, hub]
  have halo_lt : alo.toNat < 2 ^ 32 := by rw [halo]; exact Nat.mod_lt _ (by decide)
  have hblo_lt : blo.toNat < 2 ^ 32 := by rw [hblo]; exact Nat.mod_lt _ (by decide)
  have hahi_le : ahi.toNat ≤ 2 ^ 31 := by omega
  have hbhi_le : bhi.toNat ≤ 2 ^ 31 := by omega
  have hplo_lt : alo.toNat * blo.toNat < 2 ^ 64 := by
    calc alo.toNat * blo.toNat
        ≤ (2 ^ 32 - 1) * (2 ^ 32 - 1) := Nat.mul_le_mul (by omega) (by omega)
      _ < 2 ^ 64 := by decide
  have hplo : plo.toNat = alo.toNat * blo.toNat := by
    simp only [plo, BitVec.toNat_mul, Nat.mod_eq_of_lt hplo_lt]
  -- Exact relation between `ov64` and `ua * ub < 2^64`
  have hov_spec : (ov64 = false → ua.toNat * ub.toNat < 2 ^ 64 ∧ p.toNat = ua.toNat * ub.toNat) ∧
      (ov64 = true → 2 ^ 64 ≤ ua.toNat * ub.toNat) := by
    have hboth : bothHi = true ↔ ahi.toNat ≠ 0 ∧ bhi.toNat ≠ 0 := by
      simp only [bothHi, Bool.and_eq_true, decide_eq_true_eq, ne_eq]
      constructor
      · intro ⟨h1, h2⟩
        exact ⟨fun ht => h1 (BitVec.eq_of_toNat_eq ht),
               fun ht => h2 (BitVec.eq_of_toNat_eq ht)⟩
      · intro ⟨h1, h2⟩
        exact ⟨fun heq => h1 (congrArg BitVec.toNat heq),
               fun heq => h2 (congrArg BitVec.toNat heq)⟩
    by_cases hbh : ahi.toNat ≠ 0 ∧ bhi.toNat ≠ 0
    · have hbt : bothHi = true := hboth.mpr hbh
      have hovT : ov64 = true := by simp [ov64, hbt]
      refine ⟨fun h => by simp [hovT] at h, fun _ => ?_⟩
      have h1 : 2 ^ 32 ≤ ua.toNat := by omega
      have h2 : 2 ^ 32 ≤ ub.toNat := by omega
      calc 2 ^ 64 = 2 ^ 32 * 2 ^ 32 := by decide
        _ ≤ ua.toNat * ub.toNat := Nat.mul_le_mul h1 h2
    · have hbf : bothHi = false := by
        cases h : bothHi
        · rfl
        · exact absurd (hboth.mp h) hbh
      have hmid_lt : ahi.toNat * blo.toNat + alo.toNat * bhi.toNat < 2 ^ 64 := by
        by_cases ha0 : ahi.toNat = 0
        · rw [ha0, Nat.zero_mul, Nat.zero_add]
          calc alo.toNat * bhi.toNat ≤ (2 ^ 32 - 1) * 2 ^ 31 := Nat.mul_le_mul (by omega) hbhi_le
            _ < 2 ^ 64 := by decide
        · have hb0 : bhi.toNat = 0 := by
            by_cases hb0' : bhi.toNat = 0
            · exact hb0'
            · exact absurd ⟨ha0, hb0'⟩ hbh
          rw [hb0, Nat.mul_zero, Nat.add_zero]
          calc ahi.toNat * blo.toNat ≤ 2 ^ 31 * (2 ^ 32 - 1) := Nat.mul_le_mul hahi_le (by omega)
            _ < 2 ^ 64 := by decide
      have hab_zero : ahi.toNat * bhi.toNat = 0 := by
        by_cases ha0 : ahi.toNat = 0
        · simp [ha0]
        · have hb0 : bhi.toNat = 0 := by
            by_cases hb0' : bhi.toNat = 0
            · exact hb0'
            · exact absurd ⟨ha0, hb0'⟩ hbh
          simp [hb0]
      have hmid : mid.toNat = ahi.toNat * blo.toNat + alo.toNat * bhi.toNat := by
        have h1 : ahi.toNat * blo.toNat < 2 ^ 64 := by omega
        have h2 : alo.toNat * bhi.toNat < 2 ^ 64 := by omega
        simp only [mid, BitVec.toNat_add, BitVec.toNat_mul,
          Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2, Nat.mod_eq_of_lt hmid_lt]
      have hexact : ua.toNat * ub.toNat =
          (ahi.toNat * blo.toNat + alo.toNat * bhi.toNat) * 2 ^ 32 + alo.toNat * blo.toNat := by
        rw [hdecompA, hdecompB]
        have h1 : (ahi.toNat * 2 ^ 32 + alo.toNat) * (bhi.toNat * 2 ^ 32 + blo.toNat) =
            (ahi.toNat * bhi.toNat) * (2 ^ 32 * 2 ^ 32) +
            (ahi.toNat * blo.toNat + alo.toNat * bhi.toNat) * 2 ^ 32 +
            alo.toNat * blo.toNat := by
          rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.add_mul]
          have e1 : ahi.toNat * 2 ^ 32 * (bhi.toNat * 2 ^ 32) =
              ahi.toNat * bhi.toNat * (2 ^ 32 * 2 ^ 32) := by
            rw [Nat.mul_assoc, Nat.mul_left_comm (2 ^ 32), ← Nat.mul_assoc, Nat.mul_assoc]
          have e2 : ahi.toNat * 2 ^ 32 * blo.toNat = ahi.toNat * blo.toNat * 2 ^ 32 := by
            rw [Nat.mul_right_comm]
          have e3 : alo.toNat * (bhi.toNat * 2 ^ 32) = alo.toNat * bhi.toNat * 2 ^ 32 := by
            rw [Nat.mul_assoc]
          omega
        rw [h1, hab_zero, Nat.zero_mul, Nat.zero_add]
      have hmov : midOv = true ↔ 2 ^ 32 ≤ mid.toNat := by
        simp only [midOv, decide_eq_true_eq, ne_eq]
        constructor
        · intro hne
          by_cases hlt : mid.toNat < 2 ^ 32
          · exfalso; apply hne; apply BitVec.eq_of_toNat_eq
            simp [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt hlt]
          · omega
        · intro hge heq
          have ht := congrArg BitVec.toNat heq
          have h0 : (0 : BitVec 64).toNat = 0 := rfl
          simp only [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, h0] at ht
          have hpos : 1 ≤ mid.toNat / 2 ^ 32 := Nat.div_pos hge (by decide)
          omega
      by_cases hmo : 2 ^ 32 ≤ mid.toNat
      · have hmt : midOv = true := hmov.mpr hmo
        have hovT : ov64 = true := by simp [ov64, hmt]
        refine ⟨fun h => by simp [hovT] at h, fun _ => ?_⟩
        rw [hexact, ← hmid]
        have h1 : 2 ^ 32 * 2 ^ 32 ≤ mid.toNat * 2 ^ 32 := Nat.mul_le_mul_right (2 ^ 32) hmo
        have h2 : 2 ^ 64 ≤ mid.toNat * 2 ^ 32 := by
          exact Nat.le_trans (by decide : 2 ^ 64 ≤ 2 ^ 32 * 2 ^ 32) h1
        exact Nat.le_trans h2 (Nat.le_add_right _ _)
      · have hmf : midOv = false := by
          cases h : midOv
          · rfl
          · exact absurd (hmov.mp h) hmo
        have hms : (mid <<< 32).toNat = mid.toNat * 2 ^ 32 := by
          simp only [BitVec.toNat_shiftLeft, Nat.shiftLeft_eq]
          have hlt : mid.toNat * 2 ^ 32 < 2 ^ 64 := by
            calc mid.toNat * 2 ^ 32 ≤ (2 ^ 32 - 1) * 2 ^ 32 := Nat.mul_le_mul_right _ (by omega)
              _ < 2 ^ 64 := by decide
          exact Nat.mod_eq_of_lt hlt
        have hp_def : p.toNat = (plo.toNat + mid.toNat * 2 ^ 32) % 2 ^ 64 := by
          simp only [p, BitVec.toNat_add, hms]
        have hsum_eq : plo.toNat + mid.toNat * 2 ^ 32 = ua.toNat * ub.toNat := by
          rw [hexact, hplo, hmid]; omega
        by_cases hc : 2 ^ 64 ≤ plo.toNat + mid.toNat * 2 ^ 32
        · have hplt : p.toNat < plo.toNat := by
            have hlt2 : plo.toNat + mid.toNat * 2 ^ 32 < 2 ^ 64 + plo.toNat := by
              have : mid.toNat * 2 ^ 32 < 2 ^ 64 := by
                calc mid.toNat * 2 ^ 32 ≤ (2 ^ 32 - 1) * 2 ^ 32 := Nat.mul_le_mul_right _ (by omega)
                  _ < 2 ^ 64 := by decide
              omega
            rw [hp_def]; omega
          have hct : carry = true := by simp [carry, hplt]
          have hovT : ov64 = true := by simp [ov64, hct]
          exact ⟨fun h => by simp [hovT] at h, fun _ => by omega⟩
        · have hpeq : p.toNat = plo.toNat + mid.toNat * 2 ^ 32 := by
            rw [hp_def, Nat.mod_eq_of_lt (by omega)]
          have hcf : carry = false := by simp [carry]; omega
          have hovF : ov64 = false := by simp [ov64, hbf, hmf, hcf]
          exact ⟨fun _ => ⟨by omega, by omega⟩, fun h => by simp [hovF] at h⟩
  -- Assemble signed clamp result from `hov_spec`
  unfold clampPack
  simp only [show ¬(64 = 0) by decide, ↓reduceIte, show (2 ^ (64 - 1) : Int) = 2 ^ 63 by decide]
  have hsign : (negRes = false → 0 ≤ WVal.s64 a * WVal.s64 b) ∧
      (negRes = true → WVal.s64 a * WVal.s64 b ≤ 0) := by
    constructor
    · intro h
      by_cases h1 : WVal.s64 a < 0 <;> by_cases h2 : WVal.s64 b < 0 <;>
        simp [negRes, negA, negB, h1, h2] at h
      · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
      · exact Int.mul_nonneg (by omega) (by omega)
    · intro h
      by_cases h1 : WVal.s64 a < 0 <;> by_cases h2 : WVal.s64 b < 0 <;>
        simp [negRes, negA, negB, h1, h2] at h
      · exact Int.mul_nonpos_of_nonpos_of_nonneg (by omega) (by omega)
      · exact Int.mul_nonpos_of_nonneg_of_nonpos (by omega) (by omega)
  cases hnr : negRes
  · simp only [Bool.false_eq_true, ↓reduceIte]
    have hnn := hsign.1 hnr
    have hval : WVal.s64 a * WVal.s64 b = (ua.toNat * ub.toNat : Int) := by omega
    cases hov : ov64
    · obtain ⟨hlt64, hpeq⟩ := hov_spec.1 hov
      simp only [posRes, hov, Bool.false_or]
      by_cases hge : p.toNat ≥ 2 ^ 63
      · simp only [decide_eq_true hge, ↓reduceIte]
        exact congrArg (BitVec.ofInt 64) (by omega)
      · simp only [decide_eq_false hge, Bool.false_eq_true, ↓reduceIte]
        have hcl : max (-(2 ^ 63 : Int)) (min (2 ^ 63 - 1 : Int) (WVal.s64 a * WVal.s64 b)) =
            (p.toNat : Int) := by omega
        rw [hcl]
        apply BitVec.eq_of_toNat_eq
        simp only [BitVec.toNat_ofInt]
        rw [show ((2 ^ 64 : Nat) : Int) = (2 ^ 64 : Int) by rfl,
          Int.emod_eq_of_lt (by omega : (0 : Int) ≤ p.toNat) (by omega)]
        omega
    · have hge64 := hov_spec.2 hov
      simp only [posRes, hov, Bool.true_or, ↓reduceIte]
      exact congrArg (BitVec.ofInt 64) (by omega)
  · simp only [↓reduceIte]
    have hnp := hsign.2 hnr
    have hval : WVal.s64 a * WVal.s64 b = -(ua.toNat * ub.toNat : Int) := by omega
    cases hov : ov64
    · obtain ⟨hlt64, hpeq⟩ := hov_spec.1 hov
      simp only [negResV, hov, Bool.false_or]
      by_cases hgt : p.toNat > 2 ^ 63
      · simp only [decide_eq_true hgt, ↓reduceIte]
        exact congrArg (BitVec.ofInt 64) (by omega)
      · simp only [decide_eq_false hgt, Bool.false_eq_true, ↓reduceIte]
        have hcl : max (-(2 ^ 63 : Int)) (min (2 ^ 63 - 1 : Int) (WVal.s64 a * WVal.s64 b)) =
            -(p.toNat : Int) := by omega
        rw [hcl]
        apply BitVec.eq_of_toNat_eq
        by_cases hp0 : p.toNat = 0
        · simp [BitVec.toNat_sub, BitVec.toNat_ofInt, hp0]
        · simp only [BitVec.toNat_sub, BitVec.toNat_ofInt]
          have h0 : (0 : BitVec 64).toNat = 0 := rfl
          have hm : (-(p.toNat : Int)) % (2 ^ 64 : Int) = 2 ^ 64 - (p.toNat : Int) := by
            have h := Int.emod_eq_of_lt (a := 2 ^ 64 - (p.toNat : Int)) (b := 2 ^ 64)
              (by omega) (by omega)
            have heq : (2 ^ 64 - (p.toNat : Int)) % (2 ^ 64 : Int) = (-(p.toNat : Int)) % (2 ^ 64 : Int) := by
              rw [show (2 ^ 64 - (p.toNat : Int)) = -(p.toNat : Int) + 2 ^ 64 by omega,
                Int.add_emod_right]
            omega
          rw [h0, Nat.add_zero, show ((2 ^ 64 : Nat) : Int) = (2 ^ 64 : Int) by rfl, hm,
            Nat.mod_eq_of_lt (by omega)]
          omega
    · have hge64 := hov_spec.2 hov
      simp only [negResV, hov, Bool.true_or, ↓reduceIte]
      exact congrArg (BitVec.ofInt 64) (by omega)

/-! ## 3. Software restoring unsigned division (`udivmod64`) & Euclidean `safeDiv`/`safeRem` -/

/-- One step of the 64-iteration binary restoring division loop (bit `i`). -/
def udivStep (num den q r : BitVec 64) (i : Nat) : BitVec 64 × BitVec 64 :=
  let bit := (num >>> i) &&& 1
  let r1 := (r <<< 1) ||| bit
  if den.toNat ≤ r1.toNat then (q ||| (1#64 <<< i), r1 - den) else (q, r1)

/-- Run `k` iterations of restoring division starting from `(q, r)` with
    loop index decreasing from `k` down to `0` (`i = k-1, ..., 0`). -/
def udivLoop (num den : BitVec 64) : Nat → BitVec 64 → BitVec 64 → BitVec 64 × BitVec 64
  | 0, q, r => (q, r)
  | i + 1, q, r =>
      let (q', r') := udivStep num den q r i
      udivLoop num den i q' r'

theorem udivLoop_invariant (num den : BitVec 64) (hden0 : 0 < den.toNat)
    (hdenLe : den.toNat ≤ 2 ^ 63) :
    ∀ (k : Nat) (hk : k ≤ 64) (q r : BitVec 64),
      q.toNat = (num.toNat / 2 ^ k / den.toNat) * 2 ^ k →
      r.toNat = (num.toNat / 2 ^ k) % den.toNat →
      let res := udivLoop num den k q r
      res.1.toNat = num.toNat / den.toNat ∧ res.2.toNat = num.toNat % den.toNat := by
  intro k
  induction k with
  | zero =>
      intro _ q r hq hr
      simp only [udivLoop, Nat.pow_zero, Nat.div_one, Nat.mul_one] at hq hr ⊢
      exact ⟨hq, hr⟩
  | succ i ih =>
      intro hk q r hq hr
      simp only [udivLoop]
      unfold udivStep
      have hbit : (((num >>> i) &&& 1).toNat) = (num.toNat / 2 ^ i) % 2 := by
        simp only [BitVec.toNat_and, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow,
          BitVec.toNat_ofNat, show 1 % 2 ^ 64 = 2 ^ 1 - 1 by decide]
        exact Nat.and_two_pow_sub_one_eq_mod (num.toNat / 2 ^ i) 1
      have hr_lt : r.toNat < den.toNat := by rw [hr]; exact Nat.mod_lt _ hden0
      have hr1_lt64 : 2 * r.toNat + (num.toNat / 2 ^ i) % 2 < 2 ^ 64 := by
        have : (num.toNat / 2 ^ i) % 2 ≤ 1 := by omega
        omega
      have hr1 : ((r <<< 1) ||| ((num >>> i) &&& 1)).toNat =
          2 * r.toNat + (num.toNat / 2 ^ i) % 2 := by
        have hshl : (r <<< 1).toNat = 2 * r.toNat := by
          simp only [BitVec.toNat_shiftLeft, Nat.shiftLeft_eq]
          rw [Nat.mul_comm, Nat.mod_eq_of_lt (by omega)]
        rw [BitVec.toNat_or, hshl, hbit]
        have hbit_lt : (num.toNat / 2 ^ i) % 2 < 2 := Nat.mod_lt _ (by decide)
        -- 2 * r ||| b = 2 * r + b for b ∈ {0, 1}
        have hor : ∀ x y : Nat, y < 2 → (2 * x ||| y) = 2 * x + y := by
          intro x y hy
          cases y with
          | zero => simp
          | succ y' =>
              have hy0 : y' = 0 := by omega
              subst hy0
              rw [Nat.or_comm]
              apply Nat.eq_of_testBit_eq
              intro j
              cases j with
              | zero => simp [Nat.testBit_or, Nat.testBit_zero]
              | succ j' =>
                  rw [Nat.testBit_or, Nat.testBit_succ, Nat.testBit_succ, Nat.testBit_succ,
                    Nat.div_eq_of_lt (by decide : 1 < 2), Nat.zero_testBit, Bool.false_or]
                  have h1 : (2 * x + 1) / 2 = x := by omega
                  have h2 : (2 * x) / 2 = x := by omega
                  rw [h1, h2]
        exact hor r.toNat _ hbit_lt
      have hN : num.toNat / 2 ^ i = 2 * (num.toNat / 2 ^ (i + 1)) + (num.toNat / 2 ^ i) % 2 := by
        have hdiv : num.toNat / 2 ^ (i + 1) = (num.toNat / 2 ^ i) / 2 := by
          rw [Nat.pow_succ, Nat.div_div_eq_div_mul]
        rw [hdiv]; have := Nat.div_add_mod (num.toNat / 2 ^ i) 2; omega
      have hdiv_step : num.toNat / 2 ^ i / den.toNat =
          2 * (num.toNat / 2 ^ (i + 1) / den.toNat) +
            (if den.toNat ≤ 2 * r.toNat + (num.toNat / 2 ^ i) % 2 then 1 else 0) ∧
          num.toNat / 2 ^ i % den.toNat =
            if den.toNat ≤ 2 * r.toNat + (num.toNat / 2 ^ i) % 2 then
              2 * r.toNat + (num.toNat / 2 ^ i) % 2 - den.toNat
            else 2 * r.toNat + (num.toNat / 2 ^ i) % 2 := by
        have hdm := Nat.div_add_mod (num.toNat / 2 ^ (i + 1)) den.toNat
        have hdm2 := Nat.div_add_mod (num.toNat / 2 ^ i) den.toNat
        have hmod_lt : (num.toNat / 2 ^ i) % den.toNat < den.toNat := Nat.mod_lt _ hden0
        have hbit_le : (num.toNat / 2 ^ i) % 2 ≤ 1 := by omega
        have heqN : num.toNat / 2 ^ i =
            den.toNat * (2 * (num.toNat / 2 ^ (i + 1) / den.toNat)) +
              (2 * r.toNat + (num.toNat / 2 ^ i) % 2) := by
          rw [hN, hr]; have h2 : 2 * (den.toNat * (num.toNat / 2 ^ (i + 1) / den.toNat)) =
              den.toNat * (2 * (num.toNat / 2 ^ (i + 1) / den.toNat)) := by
            rw [Nat.mul_left_comm]
          omega
        by_cases hge : den.toNat ≤ 2 * r.toNat + (num.toNat / 2 ^ i) % 2
        · simp only [hge, ↓reduceIte]
          have hrem : 2 * r.toNat + (num.toNat / 2 ^ i) % 2 - den.toNat < den.toNat := by omega
          have heq2 : num.toNat / 2 ^ i =
              den.toNat * (2 * (num.toNat / 2 ^ (i + 1) / den.toNat) + 1) +
                (2 * r.toNat + (num.toNat / 2 ^ i) % 2 - den.toNat) := by
            rw [Nat.mul_add, Nat.mul_one]; omega
          have hq1 : num.toNat / 2 ^ i / den.toNat =
              2 * (num.toNat / 2 ^ (i + 1) / den.toNat) + 1 := by
            calc num.toNat / 2 ^ i / den.toNat
                = (den.toNat * (2 * (num.toNat / 2 ^ (i + 1) / den.toNat) + 1) +
                    (2 * r.toNat + (num.toNat / 2 ^ i) % 2 - den.toNat)) / den.toNat := by
                  exact congrArg (· / den.toNat) heq2
              _ = 2 * (num.toNat / 2 ^ (i + 1) / den.toNat) + 1 := by
                  rw [Nat.mul_add_div hden0, Nat.div_eq_of_lt hrem, Nat.add_zero]
          have hr1' : num.toNat / 2 ^ i % den.toNat =
              2 * r.toNat + (num.toNat / 2 ^ i) % 2 - den.toNat := by
            calc num.toNat / 2 ^ i % den.toNat
                = (den.toNat * (2 * (num.toNat / 2 ^ (i + 1) / den.toNat) + 1) +
                    (2 * r.toNat + (num.toNat / 2 ^ i) % 2 - den.toNat)) % den.toNat := by
                  exact congrArg (· % den.toNat) heq2
              _ = 2 * r.toNat + (num.toNat / 2 ^ i) % 2 - den.toNat := by
                  rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hrem]
          exact ⟨hq1, hr1'⟩
        · simp only [hge, ↓reduceIte, Nat.add_zero]
          have hrem : 2 * r.toNat + (num.toNat / 2 ^ i) % 2 < den.toNat := by omega
          have hq1 : num.toNat / 2 ^ i / den.toNat =
              2 * (num.toNat / 2 ^ (i + 1) / den.toNat) := by
            calc num.toNat / 2 ^ i / den.toNat
                = (den.toNat * (2 * (num.toNat / 2 ^ (i + 1) / den.toNat)) +
                    (2 * r.toNat + (num.toNat / 2 ^ i) % 2)) / den.toNat := by
                  exact congrArg (· / den.toNat) heqN
              _ = 2 * (num.toNat / 2 ^ (i + 1) / den.toNat) := by
                  rw [Nat.mul_add_div hden0, Nat.div_eq_of_lt hrem, Nat.add_zero]
          have hr1' : num.toNat / 2 ^ i % den.toNat =
              2 * r.toNat + (num.toNat / 2 ^ i) % 2 := by
            calc num.toNat / 2 ^ i % den.toNat
                = (den.toNat * (2 * (num.toNat / 2 ^ (i + 1) / den.toNat)) +
                    (2 * r.toNat + (num.toNat / 2 ^ i) % 2)) % den.toNat := by
                  exact congrArg (· % den.toNat) heqN
              _ = 2 * r.toNat + (num.toNat / 2 ^ i) % 2 := by
                  rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hrem]
          exact ⟨hq1, hr1'⟩
      have hpow_lt : 2 ^ i < 2 ^ 64 := Nat.pow_lt_pow_right (by decide) (by omega)
      have h1shl : (1#64 <<< i).toNat = 2 ^ i := by
        simp only [BitVec.toNat_shiftLeft, BitVec.toNat_ofNat, Nat.shiftLeft_eq,
          show 1 % 2 ^ 64 = 1 by decide, Nat.one_mul, Nat.mod_eq_of_lt hpow_lt]
      have hq_or : (q ||| (1#64 <<< i)).toNat = q.toNat + 2 ^ i := by
        rw [BitVec.toNat_or, h1shl, hq]
        have hor2 : ∀ m : Nat, (m * 2 ^ (i + 1) ||| 2 ^ i) = m * 2 ^ (i + 1) + 2 ^ i := by
          intro m
          apply Nat.eq_of_testBit_eq
          intro j
          rw [Nat.testBit_or, Nat.pow_succ]
          have heq : m * (2 ^ i * 2) + 2 ^ i = (2 * m + 1) * 2 ^ i := by
            rw [Nat.mul_comm (2 ^ i) 2, ← Nat.mul_assoc, Nat.add_mul, Nat.one_mul, Nat.mul_comm 2 m]
          have heqL : m * (2 ^ i * 2) = (m * 2) * 2 ^ i := by
            rw [Nat.mul_comm (2 ^ i) 2, ← Nat.mul_assoc]
          rw [heq, heqL, Nat.testBit_mul_two_pow, Nat.testBit_mul_two_pow, Nat.testBit_two_pow]
          by_cases hji : j < i
          · simp [show ¬(i ≤ j) by omega, show ¬(i = j) by omega]
          · have hge : i ≤ j := by omega
            simp only [hge, decide_true, Bool.true_and]
            by_cases heqj : i = j
            · subst heqj
              simp [Nat.sub_self, Nat.testBit_zero]
            · have hsub : j - i = (j - i - 1) + 1 := by omega
              simp only [decide_eq_false heqj, Bool.or_false]
              rw [hsub, Nat.testBit_succ, Nat.testBit_succ]
              have h1 : m * 2 / 2 = m := by omega
              have h2 : (2 * m + 1) / 2 = m := by omega
              rw [h1, h2]
        exact hor2 (num.toNat / 2 ^ (i + 1) / den.toNat)
      by_cases hge : den.toNat ≤ ((r <<< 1) ||| ((num >>> i) &&& 1)).toNat
      · simp only [hge, ↓reduceIte]
        rw [hr1] at hge
        apply ih (by omega)
        · rw [hq_or, hq, hdiv_step.1, ite_eq_left hge, Nat.add_mul, Nat.one_mul, Nat.pow_succ]
          have hc : ∀ x y z : Nat, x * (y * z) = z * x * y := by
            intro x y z; rw [Nat.mul_comm y z, ← Nat.mul_assoc, Nat.mul_comm x z]
          rw [hc]
        · rw [BitVec.toNat_sub, hr1, hdiv_step.2, ite_eq_left hge]
          have hsub_eq : (2 ^ 64 - den.toNat + (2 * r.toNat + num.toNat / 2 ^ i % 2)) % 2 ^ 64 =
              2 * r.toNat + num.toNat / 2 ^ i % 2 - den.toNat := by omega
          exact hsub_eq
      · simp only [hge, ↓reduceIte]
        rw [hr1] at hge
        apply ih (by omega)
        · rw [hq, hdiv_step.1, ite_eq_right hge, Nat.add_zero, Nat.pow_succ]
          have hc : ∀ x y z : Nat, x * (y * z) = z * x * y := by
            intro x y z; rw [Nat.mul_comm y z, ← Nat.mul_assoc, Nat.mul_comm x z]
          exact hc _ _ _
        · rw [hr1, hdiv_step.2, ite_eq_right hge]

theorem udivLoop_64_spec (num den : BitVec 64) (hden0 : 0 < den.toNat)
    (hdenLe : den.toNat ≤ 2 ^ 63) :
    let res := udivLoop num den 64 0 0
    res.1.toNat = num.toNat / den.toNat ∧ res.2.toNat = num.toNat % den.toNat := by
  apply udivLoop_invariant num den hden0 hdenLe 64 (Nat.le_refl 64) 0 0
  · simp [Nat.div_eq_of_lt num.isLt]
  · simp [Nat.div_eq_of_lt num.isLt]

/-- Exact Euclidean division/remainder adjustment from unsigned `(q, r)` of `(|a|, |b|)`:
    for any `a b : Int` with `b ≠ 0`, `q = a.natAbs / b.natAbs`, `r = a.natAbs % b.natAbs`,
    the Euclidean quotient `a / b` and remainder `a % b` match the branchless sign formula. -/
theorem ediv_emod_from_unsigned (a b : Int) (hb : b ≠ 0) :
    let q : Int := (a.natAbs / b.natAbs : Nat)
    let r : Int := (a.natAbs % b.natAbs : Nat)
    let ediv : Int :=
      if 0 ≤ a then (if 0 < b then q else -q)
      else if r = 0 then (if 0 < b then -q else q)
      else (if 0 < b then -(q + 1) else q + 1)
    let emod : Int :=
      if 0 ≤ a then r
      else if r = 0 then 0
      else (b.natAbs : Int) - r
    a / b = ediv ∧ a % b = emod := by
  intro q r ediv emod
  have hb_pos : 0 < b.natAbs := Int.natAbs_pos.mpr hb
  have hdm : b.natAbs * (a.natAbs / b.natAbs) + a.natAbs % b.natAbs = a.natAbs :=
    Nat.div_add_mod a.natAbs b.natAbs
  have hr_lt : a.natAbs % b.natAbs < b.natAbs := Nat.mod_lt _ hb_pos
  have hdmZ : (b.natAbs : Int) * q + r = (a.natAbs : Int) := by
    have h1 := congrArg (fun n : Nat => (n : Int)) hdm
    simpa [q, r, Int.natCast_add, Int.natCast_mul] using h1
  have hcheck : b * ediv + emod = a ∧ 0 ≤ emod ∧ emod < (b.natAbs : Int) := by
    by_cases ha : 0 ≤ a <;> by_cases hbp : 0 < b
    · simp only [ediv, emod, ha, hbp, ↓reduceIte]
      have hb_eq : b = (b.natAbs : Int) := by omega
      have ha_eq : a = (a.natAbs : Int) := by omega
      refine ⟨?_, by omega, by omega⟩
      rw [hb_eq, ha_eq]; exact hdmZ
    · simp only [ediv, emod, ha, hbp, ↓reduceIte]
      have hb_eq : b = -(b.natAbs : Int) := by omega
      have ha_eq : a = (a.natAbs : Int) := by omega
      refine ⟨?_, by omega, by omega⟩
      rw [hb_eq, ha_eq, Int.neg_mul_neg]; exact hdmZ
    · by_cases hr0 : r = 0
      · simp only [ediv, emod, ha, hbp, hr0, ↓reduceIte]
        have hb_eq : b = (b.natAbs : Int) := by omega
        have ha_eq : a = -(a.natAbs : Int) := by omega
        refine ⟨?_, by omega, by omega⟩
        rw [hb_eq, ha_eq, Int.mul_neg, Int.add_zero]; omega
      · simp only [ediv, emod, ha, hbp, hr0, ↓reduceIte]
        have hb_eq : b = (b.natAbs : Int) := by omega
        have ha_eq : a = -(a.natAbs : Int) := by omega
        refine ⟨?_, by omega, by omega⟩
        rw [hb_eq, ha_eq, Int.mul_neg, Int.mul_add, Int.mul_one]; omega
    · by_cases hr0 : r = 0
      · simp only [ediv, emod, ha, hbp, hr0, ↓reduceIte]
        have hb_eq : b = -(b.natAbs : Int) := by omega
        have ha_eq : a = -(a.natAbs : Int) := by omega
        refine ⟨?_, by omega, by omega⟩
        rw [hb_eq, ha_eq, Int.neg_mul, Int.add_zero]; omega
      · simp only [ediv, emod, ha, hbp, hr0, ↓reduceIte]
        have hb_eq : b = -(b.natAbs : Int) := by omega
        have ha_eq : a = -(a.natAbs : Int) := by omega
        refine ⟨?_, by omega, by omega⟩
        rw [hb_eq, ha_eq, Int.neg_mul, Int.mul_add, Int.mul_one]; omega
  obtain ⟨heq, hrem0, hremLt⟩ := hcheck
  have h1 : a % b = emod := by
    rw [← heq, Int.mul_add_emod_self_left]
    by_cases hbp : 0 < b
    · have hb_eq : (b.natAbs : Int) = b := by omega
      rw [← hb_eq]; exact Int.emod_eq_of_lt hrem0 hremLt
    · have hbm : b < 0 := by omega
      have hneg : emod % b = emod % (-b) := by rw [Int.emod_neg]
      rw [hneg]
      exact Int.emod_eq_of_lt hrem0 (by omega)
  have h2 : a / b = ediv := by
    have hmul := Int.mul_ediv_add_emod a b
    rw [h1] at hmul
    have hbm : b * (a / b) = b * ediv := by omega
    exact Int.eq_of_mul_eq_mul_left hb hbm
  exact ⟨h2, h1⟩

/-! ## 4. Remaining `v128` lane equivalences (`popcnt8`, lane shifts, `insert8/16`) -/

theorem popcnt32_eq_popcnt8 (byte : Nat) (hb : byte < 256) :
    WVal.popcnt 32 byte =
      ((List.range 8).filter (fun i => Nat.testBit byte i)).length := by
  unfold WVal.popcnt
  have hgen : ∀ (k : Nat),
      (List.range k).foldl (fun acc i => if byte.testBit i then acc + 1 else acc) 0 =
        ((List.range k).filter (fun i => byte.testBit i)).length := by
    intro k
    induction k with
    | zero => rfl
    | succ m ih =>
        rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
          List.filter_append, List.length_append, ih]
        cases h : byte.testBit m <;> simp [h]
  rw [hgen 32]
  have hsplit : List.range 32 = List.range 8 ++ (List.range 24).map (· + 8) := by decide
  rw [hsplit, List.filter_append, List.length_append]
  have hzero : ((List.range 24).map (· + 8)).filter (fun i => byte.testBit i) = [] := by
    rw [List.filter_eq_nil_iff]
    intro i hi
    rw [List.mem_map] at hi
    obtain ⟨j, _, rfl⟩ := hi
    have hdiv : byte / 2 ^ (j + 8) = 0 := by
      have hp : 256 ≤ 2 ^ (j + 8) := by
        rw [Nat.pow_add]; have := @Nat.one_le_two_pow j; omega
      exact Nat.div_eq_of_lt (by omega)
    simp [Nat.testBit, Nat.shiftRight_eq_div_pow, hdiv]
  rw [hzero, List.length_nil, Nat.add_zero]

theorem replace8_spec (a : BitVec 128) (lane : Nat) (hl : lane < 16) (v : BitVec 32) :
    let base := a.toNat % 2 ^ (8 * lane) +
      a.toNat / 2 ^ (8 * lane + 8) * 2 ^ (8 * lane + 8)
    BitVec.ofNat 128 (base + (v.toNat % 256) * 2 ^ (8 * lane)) =
      packBytes128 ((bytesOf128 a).set lane (v.toNat % 256)) := by
  intro base
  have hset : (bytesOf128 a).set lane (v.toNat % 256) =
      (List.range 16).map (fun i => if i = lane then v.toNat % 256 else laneU 8 a i) := by
    rw [bytesOf128_eq_range]
    apply List.ext_getElem
    · simp
    · intro i h1 h2
      have hi : i < 16 := by simpa using h2
      by_cases heq : i = lane
      · subst heq; simp [hl]
      · simp [heq, List.getElem_set_ne (Ne.symm heq)]
  rw [hset, packBytes128_eq_packLanes8]
  -- Prove the packLanes sum matches `base + (v % 256) * 2^(8*lane)`
  have hfull : (packLanes 8 16 (fun i => laneU 8 a i)).toNat = a.toNat := by
    have h1 := packBytes128_eq_packLanes8 (fun i => laneU 8 a i)
    rw [← bytesOf128_eq_range] at h1
    rw [← h1]
    unfold packBytes128 bytesOf128
    rw [decodeLE_encodeLE, BitVec.toNat_ofNat]
    have hp : (256 : Nat) ^ 16 = 2 ^ 128 := by decide
    rw [hp, Nat.mod_eq_of_lt a.isLt, Nat.mod_eq_of_lt a.isLt]
  have hdiff : ∀ (n : Nat) (f g : Nat → Nat),
      (∀ i < n, i ≠ lane → f i = g i) → lane < n →
      (List.range n).foldl (fun acc i => acc + f i * 2 ^ (8 * i)) 0 + g lane * 2 ^ (8 * lane) =
      (List.range n).foldl (fun acc i => acc + g i * 2 ^ (8 * i)) 0 + f lane * 2 ^ (8 * lane) := by
    intro n f g hfg hln
    induction n with
    | zero => omega
    | succ m ih =>
        rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
          List.foldl_append, List.foldl_cons, List.foldl_nil]
        by_cases hm : m = lane
        · subst hm
          have hsame : (List.range m).foldl (fun acc i => acc + f i * 2 ^ (8 * i)) 0 =
              (List.range m).foldl (fun acc i => acc + g i * 2 ^ (8 * i)) 0 := by
            clear ih
            have hgen : ∀ k ≤ m,
                (List.range k).foldl (fun acc i => acc + f i * 2 ^ (8 * i)) 0 =
                (List.range k).foldl (fun acc i => acc + g i * 2 ^ (8 * i)) 0 := by
              intro k hk
              induction k with
              | zero => rfl
              | succ k' ihk =>
                  rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
                    List.foldl_append, List.foldl_cons, List.foldl_nil,
                    ihk (by omega), hfg k' (by omega) (by omega)]
            exact hgen m (Nat.le_refl m)
          rw [hsame]; omega
        · have hstep := ih (fun i hi hne => hfg i (by omega) hne) (by omega)
          have hfm := hfg m (by omega) hm
          rw [hfm]; omega
  have hbase : base + laneU 8 a lane * 2 ^ (8 * lane) = a.toNat := by
    unfold base laneU
    rw [show (2 : Nat) ^ 8 = 256 by decide]
    have hpow : 2 ^ (8 * lane + 8) = 2 ^ (8 * lane) * 256 := by rw [Nat.pow_add]
    have h1 := Nat.div_add_mod a.toNat (2 ^ (8 * lane))
    have h2 := Nat.div_add_mod (a.toNat / 2 ^ (8 * lane)) 256
    have h3 : a.toNat / 2 ^ (8 * lane + 8) = (a.toNat / 2 ^ (8 * lane)) / 256 := by
      rw [hpow, Nat.div_div_eq_div_mul]
    rw [h3, hpow]
    have h4 : (a.toNat / 2 ^ (8 * lane) / 256) * (2 ^ (8 * lane) * 256) =
        2 ^ (8 * lane) * (256 * (a.toNat / 2 ^ (8 * lane) / 256)) := by
      rw [Nat.mul_comm (2 ^ (8 * lane)) 256, Nat.mul_comm _ (256 * 2 ^ (8 * lane)),
        Nat.mul_assoc, Nat.mul_left_comm]
    have h5 : (a.toNat / 2 ^ (8 * lane) % 256) * 2 ^ (8 * lane) =
        2 ^ (8 * lane) * (a.toNat / 2 ^ (8 * lane) % 256) := Nat.mul_comm _ _
    have h6 := congrArg (fun t => 2 ^ (8 * lane) * t) h2
    rw [Nat.mul_add] at h6
    omega
  have hd := hdiff 16 (fun i => if i = lane then v.toNat % 256 else laneU 8 a i)
    (fun i => laneU 8 a i) (fun i _ hne => by simp [hne]) hl
  simp only [↓reduceIte] at hd
  have hsum_eq : (List.range 16).foldl (fun acc i => acc + laneU 8 a i * 2 ^ (8 * i)) 0 = a.toNat := by
    have h1 : (List.range 16).foldl (fun acc i => acc + laneU 8 a i * 2 ^ (8 * i)) 0 =
        decodeLE (bytesOf128 a) := by
      rw [bytesOf128_eq_range, decodeLE_map_range]
    rw [h1]
    unfold bytesOf128
    rw [decodeLE_encodeLE]
    have hp : (256 : Nat) ^ 16 = 2 ^ 128 := by decide
    rw [hp, Nat.mod_eq_of_lt a.isLt]
  unfold packLanes
  apply congrArg (BitVec.ofNat 128)
  have hres : (List.range 16).foldl
      (fun acc i => acc + (if i = lane then v.toNat % 256 else laneU 8 a i) * 2 ^ (8 * i)) 0 =
      base + v.toNat % 256 * 2 ^ (8 * lane) := by omega
  exact hres.symm

theorem replace16_spec (a : BitVec 128) (lane : Nat) (hl : lane < 8) (v : BitVec 32) :
    let base := a.toNat % 2 ^ (16 * lane) +
      a.toNat / 2 ^ (16 * lane + 16) * 2 ^ (16 * lane + 16)
    BitVec.ofNat 128 (base + (v.toNat % 65536) * 2 ^ (16 * lane)) =
      packLanes16 ((lanes16Of128 a).set lane (v.toNat % 65536)) := by
  intro base
  have hset : (lanes16Of128 a).set lane (v.toNat % 65536) =
      (List.range 8).map (fun i => if i = lane then v.toNat % 65536 else laneU 16 a i) := by
    rw [lanes16Of128_eq_range]
    apply List.ext_getElem
    · simp
    · intro i h1 h2
      by_cases heq : i = lane
      · subst heq; simp [hl]
      · simp [heq, List.getElem_set_ne (Ne.symm heq)]
  rw [hset, packLanes16_eq_packLanes16]
  · have hdiff : ∀ (n : Nat) (f g : Nat → Nat),
        (∀ i < n, i ≠ lane → f i = g i) → lane < n →
        (List.range n).foldl (fun acc i => acc + f i * 2 ^ (16 * i)) 0 + g lane * 2 ^ (16 * lane) =
        (List.range n).foldl (fun acc i => acc + g i * 2 ^ (16 * i)) 0 + f lane * 2 ^ (16 * lane) := by
      intro n f g hfg hln
      induction n with
      | zero => omega
      | succ m ih =>
          rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
            List.foldl_append, List.foldl_cons, List.foldl_nil]
          by_cases hm : m = lane
          · subst hm
            have hsame : (List.range m).foldl (fun acc i => acc + f i * 2 ^ (16 * i)) 0 =
                (List.range m).foldl (fun acc i => acc + g i * 2 ^ (16 * i)) 0 := by
              clear ih
              have hgen : ∀ k ≤ m,
                  (List.range k).foldl (fun acc i => acc + f i * 2 ^ (16 * i)) 0 =
                  (List.range k).foldl (fun acc i => acc + g i * 2 ^ (16 * i)) 0 := by
                intro k hk
                induction k with
                | zero => rfl
                | succ k' ihk =>
                    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
                      List.foldl_append, List.foldl_cons, List.foldl_nil,
                      ihk (by omega), hfg k' (by omega) (by omega)]
              exact hgen m (Nat.le_refl m)
            rw [hsame]; omega
          · have hstep := ih (fun i hi hne => hfg i (by omega) hne) (by omega)
            have hfm := hfg m (by omega) hm
            rw [hfm]; omega
    have hbase : base + laneU 16 a lane * 2 ^ (16 * lane) = a.toNat := by
      unfold base laneU
      rw [show (2 : Nat) ^ 16 = 65536 by decide]
      have hpow : 2 ^ (16 * lane + 16) = 2 ^ (16 * lane) * 65536 := by rw [Nat.pow_add]
      have h1 := Nat.div_add_mod a.toNat (2 ^ (16 * lane))
      have h2 := Nat.div_add_mod (a.toNat / 2 ^ (16 * lane)) 65536
      have h3 : a.toNat / 2 ^ (16 * lane + 16) = (a.toNat / 2 ^ (16 * lane)) / 65536 := by
        rw [hpow, Nat.div_div_eq_div_mul]
      rw [h3, hpow]
      have h4 : (a.toNat / 2 ^ (16 * lane) / 65536) * (2 ^ (16 * lane) * 65536) =
          2 ^ (16 * lane) * (65536 * (a.toNat / 2 ^ (16 * lane) / 65536)) := by
        rw [Nat.mul_comm (2 ^ (16 * lane)) 65536, Nat.mul_comm _ (65536 * 2 ^ (16 * lane)),
          Nat.mul_assoc, Nat.mul_left_comm]
      have h5 : (a.toNat / 2 ^ (16 * lane) % 65536) * 2 ^ (16 * lane) =
          2 ^ (16 * lane) * (a.toNat / 2 ^ (16 * lane) % 65536) := Nat.mul_comm _ _
      have h6 := congrArg (fun t => 2 ^ (16 * lane) * t) h2
      rw [Nat.mul_add] at h6
      omega
    have hsum_eq : (List.range 8).foldl (fun acc i => acc + laneU 16 a i * 2 ^ (16 * i)) 0 = a.toNat := by
      have hgen : ∀ k ≤ 8,
          (List.range k).foldl (fun acc i => acc + laneU 16 a i * 2 ^ (16 * i)) 0 =
            a.toNat % 2 ^ (16 * k) := by
        intro k hk
        induction k with
        | zero => simp [List.range_zero, Nat.mod_one]
        | succ m ih =>
            rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
              ih (by omega)]
            unfold laneU
            rw [show (2 : Nat) ^ 16 = 65536 by decide]
            have hpow : 2 ^ (16 * (m + 1)) = 2 ^ (16 * m) * 65536 := by
              rw [Nat.mul_add, Nat.pow_add]
            rw [hpow]
            have h1 := Nat.div_add_mod a.toNat (2 ^ (16 * m))
            have h2 := Nat.div_add_mod (a.toNat / 2 ^ (16 * m)) 65536
            have h3 := Nat.div_add_mod a.toNat (2 ^ (16 * m) * 65536)
            have h4 : a.toNat / (2 ^ (16 * m) * 65536) = (a.toNat / 2 ^ (16 * m)) / 65536 :=
              (Nat.div_div_eq_div_mul _ _ _).symm
            have h5 : (a.toNat / 2 ^ (16 * m) % 65536) * 2 ^ (16 * m) =
                2 ^ (16 * m) * (a.toNat / 2 ^ (16 * m) % 65536) := Nat.mul_comm _ _
            have h6 : 2 ^ (16 * m) * 65536 * ((a.toNat / 2 ^ (16 * m)) / 65536) =
                2 ^ (16 * m) * (65536 * ((a.toNat / 2 ^ (16 * m)) / 65536)) := by
              rw [Nat.mul_assoc]
            have h7 := congrArg (fun t => 2 ^ (16 * m) * t) h2
            rw [Nat.mul_add] at h7
            rw [h4] at h3
            omega
      rw [hgen 8 (Nat.le_refl 8), show 2 ^ (16 * 8) = 2 ^ 128 by decide, Nat.mod_eq_of_lt a.isLt]
    have hd := hdiff 8 (fun i => if i = lane then v.toNat % 65536 else laneU 16 a i)
      (fun i => laneU 16 a i) (fun i _ hne => by simp [hne]) hl
    simp only [↓reduceIte] at hd
    unfold packLanes
    apply congrArg (BitVec.ofNat 128)
    have hres : (List.range 8).foldl
        (fun acc i => acc + (if i = lane then v.toNat % 65536 else laneU 16 a i) * 2 ^ (16 * i)) 0 =
        base + v.toNat % 65536 * 2 ^ (16 * lane) := by omega
    exact hres.symm
  · intro i _
    split
    · exact Nat.mod_lt _ (by decide)
    · exact Nat.mod_lt _ (by decide)

/-! ## 5. Certified Fast-Path Arithmetic Lemmas (Phase 13 `optI32`) -/

private theorem toIntOf_i32_eq_s32 (a : BitVec 128) :
    Val.toIntOf .i32 a = WVal.s32 (BitVec.ofNat 32 a.toNat) := by
  have hlt128 : a.toNat % 2 ^ 32 < 2 ^ 128 := by
    have := Nat.mod_lt a.toNat (show 0 < 2 ^ 32 by decide); omega
  unfold Val.toIntOf Val.toSigned Val.maskToWidth WVal.s32
  simp only [Ty.scalarWidth, Ty.isSigned, show (32 : Nat) ≠ 0 by decide, ↓reduceIte,
    BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt128]

private theorem s32_ofInt_in_range (z : Int) (hlo : -(2 ^ 31 : Int) ≤ z) (hhi : z < 2 ^ 31) :
    WVal.s32 (BitVec.ofInt 32 z) = z := by
  unfold WVal.s32
  rw [BitVec.toNat_ofInt]
  by_cases hz : z < 0
  · have hmod : z % ((2 ^ 32 : Nat) : Int) = z + 2 ^ 32 := by
      have h := Int.emod_eq_of_lt (a := z + 2 ^ 32) (b := 2 ^ 32) (by omega) (by omega)
      rw [Int.add_emod_right] at h; exact h
    rw [hmod]
    have hge : ¬((z + (2 ^ 32 : Int)).toNat < 2 ^ 31) := by omega
    simp only [hge, ↓reduceIte]; omega
  · have hmod : z % ((2 ^ 32 : Nat) : Int) = z := Int.emod_eq_of_lt (by omega) (by omega)
    rw [hmod]
    have hlt : z.toNat < 2 ^ 31 := by omega
    simp only [hlt, ↓reduceIte]; omega

private theorem bv32_ofInt_clampPack_i32 (z : Int) :
    BitVec.ofInt 32 (max (-(2 ^ 31 : Int)) (min (2 ^ 31 - 1) z)) =
      BitVec.ofNat 32 (BitVec.ofNat 128 (clampPack 32 true z).toNat).toNat := by
  apply BitVec.eq_of_toNat_eq
  simp only [clampPack, show (32 : Nat) ≠ 0 by decide, ↓reduceIte,
    show (32 - 1 : Nat) = 31 by decide, BitVec.toNat_ofNat]
  have hlt := (BitVec.ofInt 32 (max (-(2 ^ 31 : Int)) (min (2 ^ 31 - 1) z))).isLt
  have hlt128 : (BitVec.ofInt 32 (max (-(2 ^ 31 : Int)) (min (2 ^ 31 - 1) z))).toNat < 2 ^ 128 := by omega
  rw [Nat.mod_eq_of_lt hlt128, Nat.mod_eq_of_lt hlt]

private theorem bv32_eq_ofInt_s32 (x : BitVec 32) : x = BitVec.ofInt 32 (WVal.s32 x) := by
  apply BitVec.eq_of_toNat_eq
  have hlt := x.isLt
  unfold WVal.s32
  rw [BitVec.toNat_ofInt]
  split
  · rename_i h
    have hm : (x.toNat : Int) % (2 ^ 32 : Int) = (x.toNat : Int) :=
      Int.emod_eq_of_lt (by omega) (by omega)
    rw [show ((2 ^ 32 : Nat) : Int) = (2 ^ 32 : Int) by rfl, hm]; omega
  · rename_i h
    have hm : ((x.toNat : Int) - (2 ^ 32 : Int)) % (2 ^ 32 : Int) = (x.toNat : Int) := by
      have h1 := Int.emod_eq_of_lt (a := (x.toNat : Int)) (b := 2 ^ 32) (by omega) (by omega)
      rw [show (x.toNat : Int) - 2 ^ 32 = (x.toNat : Int) + (-1) * 2 ^ 32 by omega, Int.add_mul_emod_self_right]
      exact h1
    rw [show ((2 ^ 32 : Nat) : Int) = (2 ^ 32 : Int) by rfl, hm]; omega

private theorem bv32_add_ofInt (x y : BitVec 32) :
    x + y = BitVec.ofInt 32 (WVal.s32 x + WVal.s32 y) := by
  conv => lhs; rw [bv32_eq_ofInt_s32 x, bv32_eq_ofInt_s32 y]
  exact (BitVec.ofInt_add (n := 32) (WVal.s32 x) (WVal.s32 y)).symm

private theorem bv32_sub_ofInt (x y : BitVec 32) :
    x - y = BitVec.ofInt 32 (WVal.s32 x - WVal.s32 y) := by
  conv => lhs; rw [bv32_eq_ofInt_s32 x, bv32_eq_ofInt_s32 y]
  have h : BitVec.ofInt 32 (WVal.s32 x) - BitVec.ofInt 32 (WVal.s32 y) =
      BitVec.ofInt 32 (WVal.s32 x - WVal.s32 y) := by
    rw [BitVec.sub_eq_add_neg, ← BitVec.ofInt_neg, ← BitVec.ofInt_add]; rfl
  exact h

private theorem s32_bounds (x : BitVec 32) :
    -(2 ^ 31 : Int) ≤ WVal.s32 x ∧ WVal.s32 x ≤ 2 ^ 31 - 1 := by
  have hlt := x.isLt; unfold WVal.s32; split <;> omega

theorem satAdd_i32_pos_rhs (a b : BitVec 128) (hb : 0 ≤ Val.toIntOf .i32 b) :
    let a32 := BitVec.ofNat 32 a.toNat
    let b32 := BitVec.ofNat 32 b.toNat
    (if WVal.s32 a32 ≤ WVal.s32 (BitVec.ofInt 32 (2 ^ 31 - 1) - b32) then a32 + b32
     else BitVec.ofInt 32 (2 ^ 31 - 1)) =
    BitVec.ofNat 32 (satAdd .i32 a b).toNat := by
  intro a32 b32
  have ha_eq : Val.toIntOf .i32 a = WVal.s32 a32 := toIntOf_i32_eq_s32 a
  have hb_eq : Val.toIntOf .i32 b = WVal.s32 b32 := toIntOf_i32_eq_s32 b
  have ha_b := s32_bounds a32
  have hb_b := s32_bounds b32
  have hb0 : 0 ≤ WVal.s32 b32 := by rw [← hb_eq]; exact hb
  have hth : WVal.s32 (BitVec.ofInt 32 (2 ^ 31 - 1) - b32) = (2 ^ 31 - 1) - WVal.s32 b32 := by
    rw [bv32_sub_ofInt, s32_ofInt_in_range (2 ^ 31 - 1) (by omega) (by omega),
      s32_ofInt_in_range _ (by omega) (by omega)]
  change (if WVal.s32 a32 ≤ WVal.s32 (BitVec.ofInt 32 (2 ^ 31 - 1) - b32) then a32 + b32
     else BitVec.ofInt 32 (2 ^ 31 - 1)) =
    BitVec.ofNat 32 (BitVec.ofNat 128 (clampPack 32 true (Val.toIntOf .i32 a + Val.toIntOf .i32 b)).toNat).toNat
  rw [← bv32_ofInt_clampPack_i32, ha_eq, hb_eq, hth, bv32_add_ofInt]
  by_cases h : WVal.s32 a32 ≤ 2 ^ 31 - 1 - WVal.s32 b32
  · rw [ite_eq_left h]; exact congrArg (BitVec.ofInt 32) (by omega)
  · rw [ite_eq_right h]; exact congrArg (BitVec.ofInt 32) (by omega)

theorem satAdd_i32_neg_rhs (a b : BitVec 128)
    (hb1 : -(2 ^ 31 : Int) < Val.toIntOf .i32 b) (hb2 : Val.toIntOf .i32 b ≤ 0) :
    let a32 := BitVec.ofNat 32 a.toNat
    let b32 := BitVec.ofNat 32 b.toNat
    (if WVal.s32 a32 ≥ WVal.s32 (BitVec.ofInt 32 (-(2 ^ 31 : Int)) - b32) then a32 + b32
     else BitVec.ofInt 32 (-(2 ^ 31 : Int))) =
    BitVec.ofNat 32 (satAdd .i32 a b).toNat := by
  intro a32 b32
  have ha_eq : Val.toIntOf .i32 a = WVal.s32 a32 := toIntOf_i32_eq_s32 a
  have hb_eq : Val.toIntOf .i32 b = WVal.s32 b32 := toIntOf_i32_eq_s32 b
  have ha_b := s32_bounds a32
  have hb_b := s32_bounds b32
  have hb1' : -(2 ^ 31 : Int) < WVal.s32 b32 := by rw [← hb_eq]; exact hb1
  have hb2' : WVal.s32 b32 ≤ 0 := by rw [← hb_eq]; exact hb2
  have hth : WVal.s32 (BitVec.ofInt 32 (-(2 ^ 31 : Int)) - b32) = -(2 ^ 31 : Int) - WVal.s32 b32 := by
    rw [bv32_sub_ofInt, s32_ofInt_in_range (-(2 ^ 31 : Int)) (by omega) (by omega),
      s32_ofInt_in_range _ (by omega) (by omega)]
  change (if WVal.s32 a32 ≥ WVal.s32 (BitVec.ofInt 32 (-(2 ^ 31 : Int)) - b32) then a32 + b32
     else BitVec.ofInt 32 (-(2 ^ 31 : Int))) =
    BitVec.ofNat 32 (BitVec.ofNat 128 (clampPack 32 true (Val.toIntOf .i32 a + Val.toIntOf .i32 b)).toNat).toNat
  rw [← bv32_ofInt_clampPack_i32, ha_eq, hb_eq, hth, bv32_add_ofInt]
  by_cases h : WVal.s32 a32 ≥ -(2 ^ 31 : Int) - WVal.s32 b32
  · rw [ite_eq_left h]; exact congrArg (BitVec.ofInt 32) (by omega)
  · rw [ite_eq_right h]; exact congrArg (BitVec.ofInt 32) (by omega)

theorem satSub_i32_pos_rhs (a b : BitVec 128) (hb : 0 ≤ Val.toIntOf .i32 b) :
    let a32 := BitVec.ofNat 32 a.toNat
    let b32 := BitVec.ofNat 32 b.toNat
    (if WVal.s32 a32 ≥ WVal.s32 (BitVec.ofInt 32 (-(2 ^ 31 : Int)) + b32) then a32 - b32
     else BitVec.ofInt 32 (-(2 ^ 31 : Int))) =
    BitVec.ofNat 32 (satSub .i32 a b).toNat := by
  intro a32 b32
  have ha_eq : Val.toIntOf .i32 a = WVal.s32 a32 := toIntOf_i32_eq_s32 a
  have hb_eq : Val.toIntOf .i32 b = WVal.s32 b32 := toIntOf_i32_eq_s32 b
  have ha_b := s32_bounds a32
  have hb_b := s32_bounds b32
  have hb0 : 0 ≤ WVal.s32 b32 := by rw [← hb_eq]; exact hb
  have hth : WVal.s32 (BitVec.ofInt 32 (-(2 ^ 31 : Int)) + b32) = -(2 ^ 31 : Int) + WVal.s32 b32 := by
    rw [bv32_add_ofInt, s32_ofInt_in_range (-(2 ^ 31 : Int)) (by omega) (by omega),
      s32_ofInt_in_range _ (by omega) (by omega)]
  change (if WVal.s32 a32 ≥ WVal.s32 (BitVec.ofInt 32 (-(2 ^ 31 : Int)) + b32) then a32 - b32
     else BitVec.ofInt 32 (-(2 ^ 31 : Int))) =
    BitVec.ofNat 32 (BitVec.ofNat 128 (clampPack 32 true (Val.toIntOf .i32 a - Val.toIntOf .i32 b)).toNat).toNat
  rw [← bv32_ofInt_clampPack_i32, ha_eq, hb_eq, hth, bv32_sub_ofInt]
  by_cases h : WVal.s32 a32 ≥ -(2 ^ 31 : Int) + WVal.s32 b32
  · rw [ite_eq_left h]; exact congrArg (BitVec.ofInt 32) (by omega)
  · rw [ite_eq_right h]; exact congrArg (BitVec.ofInt 32) (by omega)

theorem satSub_i32_neg_rhs (a b : BitVec 128)
    (hb1 : -(2 ^ 31 : Int) < Val.toIntOf .i32 b) (hb2 : Val.toIntOf .i32 b ≤ 0) :
    let a32 := BitVec.ofNat 32 a.toNat
    let b32 := BitVec.ofNat 32 b.toNat
    (if WVal.s32 a32 ≤ WVal.s32 (BitVec.ofInt 32 (2 ^ 31 - 1) + b32) then a32 - b32
     else BitVec.ofInt 32 (2 ^ 31 - 1)) =
    BitVec.ofNat 32 (satSub .i32 a b).toNat := by
  intro a32 b32
  have ha_eq : Val.toIntOf .i32 a = WVal.s32 a32 := toIntOf_i32_eq_s32 a
  have hb_eq : Val.toIntOf .i32 b = WVal.s32 b32 := toIntOf_i32_eq_s32 b
  have ha_b := s32_bounds a32
  have hb_b := s32_bounds b32
  have hb1' : -(2 ^ 31 : Int) < WVal.s32 b32 := by rw [← hb_eq]; exact hb1
  have hb2' : WVal.s32 b32 ≤ 0 := by rw [← hb_eq]; exact hb2
  have hth : WVal.s32 (BitVec.ofInt 32 (2 ^ 31 - 1) + b32) = (2 ^ 31 - 1) + WVal.s32 b32 := by
    rw [bv32_add_ofInt, s32_ofInt_in_range (2 ^ 31 - 1) (by omega) (by omega),
      s32_ofInt_in_range _ (by omega) (by omega)]
  change (if WVal.s32 a32 ≤ WVal.s32 (BitVec.ofInt 32 (2 ^ 31 - 1) + b32) then a32 - b32
     else BitVec.ofInt 32 (2 ^ 31 - 1)) =
    BitVec.ofNat 32 (BitVec.ofNat 128 (clampPack 32 true (Val.toIntOf .i32 a - Val.toIntOf .i32 b)).toNat).toNat
  rw [← bv32_ofInt_clampPack_i32, ha_eq, hb_eq, hth, bv32_sub_ofInt]
  by_cases h : WVal.s32 a32 ≤ 2 ^ 31 - 1 + WVal.s32 b32
  · rw [ite_eq_left h]; exact congrArg (BitVec.ofInt 32) (by omega)
  · rw [ite_eq_right h]; exact congrArg (BitVec.ofInt 32) (by omega)

theorem satAdd_i32_zero_rhs (a b : BitVec 128) (hb : Val.toIntOf .i32 b = 0) :
    BitVec.ofNat 32 a.toNat = BitVec.ofNat 32 (satAdd .i32 a b).toNat := by
  have ha_eq := toIntOf_i32_eq_s32 a
  have ha_b := s32_bounds (BitVec.ofNat 32 a.toNat)
  change BitVec.ofNat 32 a.toNat =
    BitVec.ofNat 32 (BitVec.ofNat 128 (clampPack 32 true (Val.toIntOf .i32 a + Val.toIntOf .i32 b)).toNat).toNat
  rw [← bv32_ofInt_clampPack_i32, hb, Int.add_zero, ha_eq]
  rw [show max (-(2 ^ 31 : Int)) (min (2 ^ 31 - 1) (WVal.s32 (BitVec.ofNat 32 a.toNat))) =
    WVal.s32 (BitVec.ofNat 32 a.toNat) by omega]
  exact bv32_eq_ofInt_s32 _

theorem satSub_i32_zero_rhs (a b : BitVec 128) (hb : Val.toIntOf .i32 b = 0) :
    BitVec.ofNat 32 a.toNat = BitVec.ofNat 32 (satSub .i32 a b).toNat := by
  have ha_eq := toIntOf_i32_eq_s32 a
  have ha_b := s32_bounds (BitVec.ofNat 32 a.toNat)
  change BitVec.ofNat 32 a.toNat =
    BitVec.ofNat 32 (BitVec.ofNat 128 (clampPack 32 true (Val.toIntOf .i32 a - Val.toIntOf .i32 b)).toNat).toNat
  rw [← bv32_ofInt_clampPack_i32, hb, Int.sub_zero, ha_eq]
  rw [show max (-(2 ^ 31 : Int)) (min (2 ^ 31 - 1) (WVal.s32 (BitVec.ofNat 32 a.toNat))) =
    WVal.s32 (BitVec.ofNat 32 a.toNat) by omega]
  exact bv32_eq_ofInt_s32 _

/-- For narrow signed scalar types (`w ∈ {8, 16}`), left-shifting into the MSB
    of `i32` scales the exact signed value by `2 ^ (32 - w)`, preserving order! -/
theorem s32_shl_narrow_signed (ty : Ty) (a : BitVec 128)
    (hs : ty.isScalar = true) (hw : ty.scalarWidth < 32) (hsig : ty.isSigned = true)
    (hlt : a.toNat < 2 ^ ty.scalarWidth) :
    WVal.s32 (BitVec.ofNat 32 a.toNat <<< (32 - ty.scalarWidth)) =
      (2 ^ (32 - ty.scalarWidth) : Int) * Val.toIntOf ty a := by
  cases ty <;> first
    | exact Bool.noConfusion hs
    | exact Bool.noConfusion hsig
    | exact absurd hw (by decide)
    | (simp only [Ty.scalarWidth, Ty.isSigned] at hlt ⊢
       have hlt32 : a.toNat < 2 ^ 32 := by omega
       have hlt128 : a.toNat < 2 ^ 128 := by omega
       unfold WVal.s32 Val.toIntOf Val.toSigned Val.maskToWidth
       simp only [Ty.scalarWidth, Ty.isSigned, BitVec.toNat_shiftLeft, BitVec.toNat_ofNat,
         Nat.shiftLeft_eq, Nat.mod_eq_of_lt hlt32, Nat.mod_eq_of_lt hlt128,
         Nat.mod_eq_of_lt hlt, ↓reduceIte, show (8 : Nat) ≠ 0 by decide, show (16 : Nat) ≠ 0 by decide]
       first
       | (have hm : a.toNat * 2 ^ 24 < 2 ^ 32 := by omega
          rw [Nat.mod_eq_of_lt hm]
          by_cases h1 : a.toNat < 128 <;> simp [h1] <;> omega)
       | (have hm : a.toNat * 2 ^ 16 < 2 ^ 32 := by omega
          rw [Nat.mod_eq_of_lt hm]
          by_cases h1 : a.toNat < 32768 <;> simp [h1] <;> omega))

/-- For narrow unsigned scalar types (`u8`, `u16`, `bam16`), the raw `i32`
    representation is in `[0, 65535] < 2^31`, so `WVal.s32` equals `Val.toIntOf`. -/
theorem s32_narrow_unsigned (ty : Ty) (a : BitVec 128)
    (hs : ty.isScalar = true) (hw : ty.scalarWidth < 32) (huns : ty.isSigned = false)
    (hlt : a.toNat < 2 ^ ty.scalarWidth) :
    WVal.s32 (BitVec.ofNat 32 a.toNat) = Val.toIntOf ty a := by
  cases ty <;> first
    | exact Bool.noConfusion hs
    | exact Bool.noConfusion huns
    | exact absurd hw (by decide)
    | (simp only [Ty.scalarWidth] at hlt ⊢
       have hlt31 : a.toNat < 2 ^ 31 := by omega
       have hlt32 : a.toNat < 2 ^ 32 := by omega
       have hlt128 : a.toNat < 2 ^ 128 := by omega
       unfold WVal.s32 Val.toIntOf Val.toUnsigned Val.maskToWidth
       simp only [Ty.scalarWidth, Ty.isSigned, BitVec.toNat_ofNat,
         Nat.mod_eq_of_lt hlt32, Nat.mod_eq_of_lt hlt128, Nat.mod_eq_of_lt hlt,
         hlt31, ↓reduceIte, Bool.false_eq_true])

/-- Reference single-byte popcount matching `lanePopcnt8`. -/
def bytePopcntRef (byte : Nat) : Nat :=
  ((List.range 8).filter (fun i => Nat.testBit byte i)).length

/-- Single-byte SWAR popcount matching `bytePopcntRef` over all 256 byte values. -/
def swarPopcntByte (b : Nat) : Nat :=
  let s1 := b - ((b / 2) &&& 0x55)
  let s2 := (s1 &&& 0x33) + ((s1 / 4) &&& 0x33)
  (s2 + (s2 / 16)) &&& 0x0f

private def allUnder16 (f : Nat → Bool) : Bool :=
  f 0 && f 1 && f 2 && f 3 && f 4 && f 5 && f 6 && f 7 &&
  f 8 && f 9 && f 10 && f 11 && f 12 && f 13 && f 14 && f 15

private theorem allUnder16_sound (f : Nat → Bool) (h : allUnder16 f = true) (k : Nat) (hk : k < 16) :
    f k = true := by
  unfold allUnder16 at h
  simp only [Bool.and_eq_true] at h
  match k with
  | 0 => exact h.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  | 1 => exact h.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  | 2 => exact h.1.1.1.1.1.1.1.1.1.1.1.1.1.2
  | 3 => exact h.1.1.1.1.1.1.1.1.1.1.1.1.2
  | 4 => exact h.1.1.1.1.1.1.1.1.1.1.1.2
  | 5 => exact h.1.1.1.1.1.1.1.1.1.1.2
  | 6 => exact h.1.1.1.1.1.1.1.1.1.2
  | 7 => exact h.1.1.1.1.1.1.1.1.2
  | 8 => exact h.1.1.1.1.1.1.1.2
  | 9 => exact h.1.1.1.1.1.1.2
  | 10 => exact h.1.1.1.1.1.2
  | 11 => exact h.1.1.1.1.2
  | 12 => exact h.1.1.1.2
  | 13 => exact h.1.1.2
  | 14 => exact h.1.2
  | 15 => exact h.2
  | k + 16 => omega

private def allUnder256 (f : Nat → Bool) : Bool :=
  allUnder16 (fun hi => allUnder16 (fun lo => f (hi * 16 + lo)))

private theorem allUnder256_sound (f : Nat → Bool) (h : allUnder256 f = true) (b : Nat) (hb : b < 256) :
    f b = true := by
  have h1 := allUnder16_sound _ h (b / 16) (by omega)
  have h2 := allUnder16_sound _ h1 (b % 16) (by omega)
  have heq : b / 16 * 16 + b % 16 = b := by omega
  rwa [heq] at h2

private def swarByteAllOk (b : Nat) : Bool :=
  let s1 := b - ((b / 2) &&& 0x55)
  let s2 := (s1 &&& 0x33) + ((s1 / 4) &&& 0x33)
  decide (((b / 2) &&& 0x55) ≤ b) &&
  decide (s2 < 69) &&
  decide (s2 % 16 ≤ 4) &&
  decide (swarPopcntByte b = bytePopcntRef b) &&
  allUnder16 (fun hi => decide (((s2 + (s2 / 16) + hi * 16) % 256) &&& 0x0f = swarPopcntByte b))

private theorem swarByteAllOk_true : allUnder256 swarByteAllOk = true := by decide

/-- 64-bit SWAR parallel 8-lane byte popcount value. -/
def swarPopcnt64Val (x : BitVec 64) : BitVec 64 :=
  let s1 := x - ((x >>> 1) &&& BitVec.ofNat 64 0x5555555555555555)
  let s2 := (s1 &&& BitVec.ofNat 64 0x3333333333333333) + ((s1 >>> 2) &&& BitVec.ofNat 64 0x3333333333333333)
  (s2 + (s2 >>> 4)) &&& BitVec.ofNat 64 0x0f0f0f0f0f0f0f0f

private theorem swar_mask_rep (m : Nat) (hm : m < 256) :
    ∀ k : Nat, ∀ j < k,
      (((List.range k).foldl (fun acc i => acc + m * 256 ^ i) 0) / 256 ^ j) % 256 = m := by
  intro k
  induction k with
  | zero => intro j hj; omega
  | succ k ih =>
      intro j hj
      rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
      let base := (List.range k).foldl (fun acc i => acc + m * 256 ^ i) 0
      change ((base + m * 256 ^ k) / 256 ^ j) % 256 = m
      have hbase_lt : base < 256 ^ k := by
        clear ih hj
        dsimp only [base]
        induction k with
        | zero => simp
        | succ r ihr =>
            rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
            have : 256 ^ (r + 1) = 256 ^ r + 255 * 256 ^ r := by rw [Nat.pow_succ]; omega
            have hmul : m * 256 ^ r ≤ 255 * 256 ^ r := Nat.mul_le_mul_right _ (by omega)
            omega
      by_cases hjk : j < k
      · have hpow : 256 ^ k = 256 ^ j * 256 ^ (k - j) := by rw [← Nat.pow_add, Nat.add_sub_of_le (by omega)]
        have hge1 : 1 ≤ k - j := by omega
        have h256 : 256 ∣ 256 ^ (k - j) := by
          obtain ⟨d, hd⟩ : ∃ d, k - j = d + 1 := ⟨k - j - 1, by omega⟩
          rw [hd, Nat.pow_succ]; exact Nat.dvd_mul_left 256 _
        obtain ⟨q, hq⟩ := h256
        have hdiv : (base + m * 256 ^ k) / 256 ^ j = base / 256 ^ j + m * 256 ^ (k - j) := by
          rw [hpow, ← Nat.mul_assoc, Nat.mul_comm m (256 ^ j), Nat.mul_assoc,
            Nat.add_mul_div_left _ _ (Nat.pow_pos (by decide : 0 < 256))]
        rw [hdiv, hq, ← Nat.mul_assoc, Nat.mul_right_comm m 256 q, Nat.mul_comm (m * q) 256,
          Nat.add_mul_mod_self_left]
        exact ih j hjk
      · have hjeq : j = k := by omega
        subst hjeq
        rw [Nat.add_mul_div_right _ _ (Nat.pow_pos (by decide : 0 < 256)),
          Nat.div_eq_of_lt hbase_lt, Nat.zero_add, Nat.mod_eq_of_lt hm]

private theorem nat_byte_sub_no_borrow (a b : Nat)
    (hnb : ∀ i, (b / 256 ^ i) % 256 ≤ (a / 256 ^ i) % 256) :
    ∀ k i, i < k → a < 256 ^ k → b < 256 ^ k →
      ((a - b) / 256 ^ i) % 256 = (a / 256 ^ i) % 256 - (b / 256 ^ i) % 256 := by
  intro k
  induction k generalizing a b with
  | zero => intro i hi; omega
  | succ k ih =>
      intro i hi ha hb
      have h0 := hnb 0
      simp only [Nat.pow_zero, Nat.div_one] at h0
      have hdmA := Nat.div_add_mod a 256
      have hdmB := Nat.div_add_mod b 256
      have hq_le : b / 256 ≤ a / 256 := by
        have hgen : ∀ n (x y : Nat), x < 256 ^ n → y < 256 ^ n →
            (∀ j, (y / 256 ^ j) % 256 ≤ (x / 256 ^ j) % 256) → y ≤ x := by
          intro n
          induction n with
          | zero => intro x y hx hy _; simp at hx hy; omega
          | succ m ihm =>
              intro x y hx hy hle
              have hm0 := hle 0; simp at hm0
              have hrec := ihm (x / 256) (y / 256)
                (Nat.div_lt_of_lt_mul (by rw [Nat.pow_succ, Nat.mul_comm] at hx; exact hx))
                (Nat.div_lt_of_lt_mul (by rw [Nat.pow_succ, Nat.mul_comm] at hy; exact hy))
                (fun j => by
                  have h := hle (j + 1)
                  rwa [Nat.pow_succ, Nat.mul_comm, ← Nat.div_div_eq_div_mul,
                    ← Nat.div_div_eq_div_mul] at h)
              omega
        exact hgen k (a / 256) (b / 256)
          (Nat.div_lt_of_lt_mul (by rw [Nat.pow_succ, Nat.mul_comm] at ha; exact ha))
          (Nat.div_lt_of_lt_mul (by rw [Nat.pow_succ, Nat.mul_comm] at hb; exact hb))
          (fun j => by
            have h := hnb (j + 1)
            rwa [Nat.pow_succ, Nat.mul_comm, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul] at h)
      have hsub_eq : a - b = 256 * (a / 256 - b / 256) + (a % 256 - b % 256) := by omega
      have hr_lt : a % 256 - b % 256 < 256 := by have := Nat.mod_lt a (by decide : 0 < 256); omega
      cases i with
      | zero =>
          simp only [Nat.pow_zero, Nat.div_one]
          rw [hsub_eq, Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hr_lt]
      | succ i' =>
          have hdiv_sub : (a - b) / 256 = a / 256 - b / 256 := by
            rw [hsub_eq, Nat.mul_add_div (by decide : 0 < 256), Nat.div_eq_of_lt hr_lt, Nat.add_zero]
          rw [Nat.pow_succ, Nat.mul_comm (256 ^ i') 256, ← Nat.div_div_eq_div_mul,
            ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul, hdiv_sub]
          exact ih (a / 256) (b / 256) (fun j => by
            have h := hnb (j + 1)
            rwa [Nat.pow_succ, Nat.mul_comm, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul] at h)
            i' (by omega)
            (Nat.div_lt_of_lt_mul (by rw [Nat.pow_succ, Nat.mul_comm] at ha; exact ha))
            (Nat.div_lt_of_lt_mul (by rw [Nat.pow_succ, Nat.mul_comm] at hb; exact hb))

private theorem nat_byte_add_no_carry (a b : Nat)
    (hnc : ∀ i, (a / 256 ^ i) % 256 + (b / 256 ^ i) % 256 < 256) :
    ∀ k i, i < k →
      ((a + b) / 256 ^ i) % 256 = (a / 256 ^ i) % 256 + (b / 256 ^ i) % 256 := by
  intro k
  induction k generalizing a b with
  | zero => intro i hi; omega
  | succ k ih =>
      intro i hi
      have h0 := hnc 0; simp only [Nat.pow_zero, Nat.div_one] at h0
      have hdmA := Nat.div_add_mod a 256
      have hdmB := Nat.div_add_mod b 256
      have hadd_eq : a + b = 256 * (a / 256 + b / 256) + (a % 256 + b % 256) := by omega
      cases i with
      | zero =>
          simp only [Nat.pow_zero, Nat.div_one]
          rw [hadd_eq, Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt h0]
      | succ i' =>
          have hdiv_add : (a + b) / 256 = a / 256 + b / 256 := by
            rw [hadd_eq, Nat.mul_add_div (by decide : 0 < 256), Nat.div_eq_of_lt h0, Nat.add_zero]
          rw [Nat.pow_succ, Nat.mul_comm (256 ^ i') 256, ← Nat.div_div_eq_div_mul,
            ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul, hdiv_add]
          exact ih (a / 256) (b / 256) (fun j => by
            have h := hnc (j + 1)
            rwa [Nat.pow_succ, Nat.mul_comm, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul] at h)
            i' (by omega)

private theorem nat_byte_and (a b i : Nat) :
    ((a &&& b) / 256 ^ i) % 256 = ((a / 256 ^ i) % 256) &&& ((b / 256 ^ i) % 256) := by
  apply Nat.eq_of_testBit_eq
  intro t
  have h256 : (256 : Nat) ^ i = 2 ^ (8 * i) := by rw [show (256 : Nat) = 2 ^ 8 by decide, ← Nat.pow_mul]
  rw [h256, show (256 : Nat) = 2 ^ 8 by decide, Nat.testBit_mod_two_pow, Nat.testBit_and,
    Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow,
    Nat.testBit_div_two_pow, Nat.testBit_div_two_pow, Nat.testBit_div_two_pow, Nat.testBit_and]
  cases decide (t < 8) <;> cases a.testBit (8 * i + t) <;> cases b.testBit (8 * i + t) <;> rfl

private theorem nat_byte_div_and (a s m i : Nat)
    (hs : s ≤ 8) (hm : m < 2 ^ (8 - s)) :
    (((a / 2 ^ s) / 256 ^ i) % 256) &&& m = (((a / 256 ^ i) % 256) / 2 ^ s) &&& m := by
  apply Nat.eq_of_testBit_eq
  intro t
  have h256 : (256 : Nat) ^ i = 2 ^ (8 * i) := by rw [show (256 : Nat) = 2 ^ 8 by decide, ← Nat.pow_mul]
  rw [Nat.testBit_and, Nat.testBit_and]
  by_cases ht : t < 8 - s
  · have ht8 : t < 8 := by omega
    have hts8 : s + t < 8 := by omega
    rw [h256, show (256 : Nat) = 2 ^ 8 by decide, Nat.testBit_mod_two_pow,
      Nat.testBit_div_two_pow, Nat.testBit_div_two_pow, Nat.testBit_div_two_pow,
      Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow]
    simp only [decide_eq_true ht8, Bool.true_and, show decide (t + s < 8) = true from decide_eq_true (by omega)]
    exact congrArg (fun k => a.testBit k && m.testBit t) (by omega)
  · have hm0 : m.testBit t = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hm (Nat.pow_le_pow_right (by decide : 0 < 2) (by omega)))
    simp [hm0]

private theorem swar_step1_le (b : Nat) (hb : b < 256) : ((b / 2) &&& 0x55) ≤ b := by
  have h := allUnder256_sound swarByteAllOk swarByteAllOk_true b hb
  unfold swarByteAllOk at h; simp only [Bool.and_eq_true, decide_eq_true_eq] at h; exact h.1.1.1.1

private theorem swar_step2_add_lt (b : Nat) (hb : b < 256) :
    let s1 := b - ((b / 2) &&& 0x55)
    (s1 &&& 0x33) + ((s1 / 4) &&& 0x33) < 69 := by
  have h := allUnder256_sound swarByteAllOk swarByteAllOk_true b hb
  unfold swarByteAllOk at h; simp only [Bool.and_eq_true, decide_eq_true_eq] at h; exact h.1.1.1.2

private theorem swar_step2_low4 (b : Nat) (hb : b < 256) :
    let s1 := b - ((b / 2) &&& 0x55)
    (((s1 &&& 0x33) + ((s1 / 4) &&& 0x33)) % 16) ≤ 4 := by
  have h := allUnder256_sound swarByteAllOk swarByteAllOk_true b hb
  unfold swarByteAllOk at h; simp only [Bool.and_eq_true, decide_eq_true_eq] at h; exact h.1.1.2

private theorem swarPopcntByte_eq_ref (b : Nat) (hb : b < 256) :
    swarPopcntByte b = bytePopcntRef b := by
  have h := allUnder256_sound swarByteAllOk swarByteAllOk_true b hb
  unfold swarByteAllOk at h; simp only [Bool.and_eq_true, decide_eq_true_eq] at h; exact h.1.2

private theorem swar_step3_byte_eq (b : Nat) (hb : b < 256) (hi : Nat) (hhi : hi < 16) :
    let s1 := b - ((b / 2) &&& 0x55)
    let s2 := (s1 &&& 0x33) + ((s1 / 4) &&& 0x33)
    ((s2 + (s2 / 16) + hi * 16) % 256) &&& 0x0f = swarPopcntByte b := by
  have h := allUnder256_sound swarByteAllOk swarByteAllOk_true b hb
  unfold swarByteAllOk at h; simp only [Bool.and_eq_true] at h
  exact of_decide_eq_true (allUnder16_sound _ h.2 hi hhi)

private theorem nat_byte_sub_no_borrow_all (a b : Nat) (ha : a < 256 ^ 8) (hb : b < 256 ^ 8)
    (hnb : ∀ i < 8, (b / 256 ^ i) % 256 ≤ (a / 256 ^ i) % 256) :
    b ≤ a ∧ ∀ i < 8, ((a - b) / 256 ^ i) % 256 = (a / 256 ^ i) % 256 - (b / 256 ^ i) % 256 := by
  have hall : ∀ i, (b / 256 ^ i) % 256 ≤ (a / 256 ^ i) % 256 := by
    intro i
    by_cases hi : i < 8
    · exact hnb i hi
    · have hge : 256 ^ 8 ≤ 256 ^ i := Nat.pow_le_pow_right (by decide : 0 < 256) (by omega)
      rw [Nat.div_eq_of_lt (by omega : b < 256 ^ i), Nat.zero_mod]
      exact Nat.zero_le _
  have hle : b ≤ a := by
    have hgen : ∀ n (x y : Nat), x < 256 ^ n → y < 256 ^ n →
        (∀ j, (y / 256 ^ j) % 256 ≤ (x / 256 ^ j) % 256) → y ≤ x := by
      intro n
      induction n with
      | zero => intro x y hx hy _; simp at hx hy; omega
      | succ m ihm =>
          intro x y hx hy hle'
          have hm0 := hle' 0; simp at hm0
          have hrec := ihm (x / 256) (y / 256)
            (Nat.div_lt_of_lt_mul (by rw [Nat.pow_succ, Nat.mul_comm] at hx; exact hx))
            (Nat.div_lt_of_lt_mul (by rw [Nat.pow_succ, Nat.mul_comm] at hy; exact hy))
            (fun j => by
              have h := hle' (j + 1)
              rwa [Nat.pow_succ, Nat.mul_comm, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul] at h)
          omega
    exact hgen 8 a b ha hb hall
  exact ⟨hle, fun i hi => nat_byte_sub_no_borrow a b hall 8 i hi ha hb⟩

private theorem nat_byte_add_no_carry_all (a b : Nat) (ha : a < 256 ^ 8) (hb : b < 256 ^ 8)
    (hnc : ∀ i < 8, (a / 256 ^ i) % 256 + (b / 256 ^ i) % 256 < 256) :
    a + b < 256 ^ 8 ∧ ∀ i < 8, ((a + b) / 256 ^ i) % 256 = (a / 256 ^ i) % 256 + (b / 256 ^ i) % 256 := by
  have hall : ∀ i, (a / 256 ^ i) % 256 + (b / 256 ^ i) % 256 < 256 := by
    intro i
    by_cases hi : i < 8
    · exact hnc i hi
    · have hge : 256 ^ 8 ≤ 256 ^ i := Nat.pow_le_pow_right (by decide : 0 < 256) (by omega)
      rw [Nat.div_eq_of_lt (by omega : a < 256 ^ i), Nat.div_eq_of_lt (by omega : b < 256 ^ i)]
      decide
  have hlt : a + b < 256 ^ 8 := by
    have hgen : ∀ n (x y : Nat), x < 256 ^ n → y < 256 ^ n →
        (∀ j, (x / 256 ^ j) % 256 + (y / 256 ^ j) % 256 < 256) → x + y < 256 ^ n := by
      intro n
      induction n with
      | zero => intro x y hx hy _; simp at hx hy; omega
      | succ m ihm =>
          intro x y hx hy hnc'
          have hm0 := hnc' 0; simp at hm0
          have hrec := ihm (x / 256) (y / 256)
            (Nat.div_lt_of_lt_mul (by rw [Nat.pow_succ, Nat.mul_comm] at hx; exact hx))
            (Nat.div_lt_of_lt_mul (by rw [Nat.pow_succ, Nat.mul_comm] at hy; exact hy))
            (fun j => by
              have h := hnc' (j + 1)
              rwa [Nat.pow_succ, Nat.mul_comm, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul] at h)
          rw [Nat.pow_succ]
          omega
    exact hgen 8 a b ha hb hall
  exact ⟨hlt, fun i hi => nat_byte_add_no_carry a b hall 8 i hi⟩

theorem swarPopcnt64Val_byte (x : BitVec 64) (i : Nat) (hi : i < 8) :
    ((swarPopcnt64Val x).toNat / 256 ^ i) % 256 = bytePopcntRef ((x.toNat / 256 ^ i) % 256) := by
  have hx64 : x.toNat < 256 ^ 8 := by simpa [show (256 : Nat) ^ 8 = 2 ^ 64 by decide] using x.isLt
  have hm55 : ∀ j < 8, ((0x5555555555555555 : Nat) / 256 ^ j) % 256 = 0x55 := by
    intro j hj
    have hrep : (0x5555555555555555 : Nat) = (List.range 8).foldl (fun acc k => acc + 0x55 * 256 ^ k) 0 := by decide
    rw [hrep]; exact swar_mask_rep 0x55 (by decide) 8 j hj
  have hm33 : ∀ j < 8, ((0x3333333333333333 : Nat) / 256 ^ j) % 256 = 0x33 := by
    intro j hj
    have hrep : (0x3333333333333333 : Nat) = (List.range 8).foldl (fun acc k => acc + 0x33 * 256 ^ k) 0 := by decide
    rw [hrep]; exact swar_mask_rep 0x33 (by decide) 8 j hj
  have hm0f : ∀ j < 8, ((0x0f0f0f0f0f0f0f0f : Nat) / 256 ^ j) % 256 = 0x0f := by
    intro j hj
    have hrep : (0x0f0f0f0f0f0f0f0f : Nat) = (List.range 8).foldl (fun acc k => acc + 0x0f * 256 ^ k) 0 := by decide
    rw [hrep]; exact swar_mask_rep 0x0f (by decide) 8 j hj
  let m1 : BitVec 64 := (x >>> 1) &&& BitVec.ofNat 64 0x5555555555555555
  have hm1_toNat : m1.toNat = (x.toNat / 2) &&& 0x5555555555555555 := by
    simp only [m1, BitVec.toNat_and, BitVec.toNat_ushiftRight, BitVec.toNat_ofNat,
      Nat.shiftRight_eq_div_pow, Nat.pow_one,
      Nat.mod_eq_of_lt (by decide : 0x5555555555555555 < 2 ^ 64)]
  have hm1_byte : ∀ j < 8, (m1.toNat / 256 ^ j) % 256 = (((x.toNat / 256 ^ j) % 256) / 2) &&& 0x55 := by
    intro j hj
    rw [hm1_toNat, nat_byte_and, hm55 j hj]
    exact nat_byte_div_and x.toNat 1 0x55 j (by decide) (by decide)
  have hs1_nb := nat_byte_sub_no_borrow_all x.toNat m1.toNat hx64
    (by simpa [show (256 : Nat) ^ 8 = 2 ^ 64 by decide] using m1.isLt)
    (fun j hj => by
      rw [hm1_byte j hj]
      exact swar_step1_le _ (Nat.mod_lt _ (by decide)))
  let s1 : BitVec 64 := x - m1
  have hs1_toNat : s1.toNat = x.toNat - m1.toNat := by
    rw [BitVec.toNat_sub_of_le (BitVec.le_def.mpr hs1_nb.1)]
  have hs1_byte : ∀ j < 8, (s1.toNat / 256 ^ j) % 256 =
      ((x.toNat / 256 ^ j) % 256) - ((((x.toNat / 256 ^ j) % 256) / 2) &&& 0x55) := by
    intro j hj
    rw [hs1_toNat, hs1_nb.2 j hj, hm1_byte j hj]
  let a2 : BitVec 64 := s1 &&& BitVec.ofNat 64 0x3333333333333333
  let b2 : BitVec 64 := (s1 >>> 2) &&& BitVec.ofNat 64 0x3333333333333333
  have ha2_byte : ∀ j < 8, (a2.toNat / 256 ^ j) % 256 = ((s1.toNat / 256 ^ j) % 256) &&& 0x33 := by
    intro j hj
    simp only [a2, BitVec.toNat_and, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt (by decide : 0x3333333333333333 < 2 ^ 64)]
    rw [nat_byte_and, hm33 j hj]
  have hb2_byte : ∀ j < 8, (b2.toNat / 256 ^ j) % 256 = (((s1.toNat / 256 ^ j) % 256) / 4) &&& 0x33 := by
    intro j hj
    simp only [b2, BitVec.toNat_and, BitVec.toNat_ushiftRight, BitVec.toNat_ofNat,
      Nat.shiftRight_eq_div_pow, show (2 : Nat) ^ 2 = 4 by decide,
      Nat.mod_eq_of_lt (by decide : 0x3333333333333333 < 2 ^ 64)]
    rw [nat_byte_and, hm33 j hj]
    exact nat_byte_div_and s1.toNat 2 0x33 j (by decide) (by decide)
  have hs2_nc := nat_byte_add_no_carry_all a2.toNat b2.toNat
    (by simpa [show (256 : Nat) ^ 8 = 2 ^ 64 by decide] using a2.isLt)
    (by simpa [show (256 : Nat) ^ 8 = 2 ^ 64 by decide] using b2.isLt)
    (fun j hj => by
      rw [ha2_byte j hj, hb2_byte j hj, hs1_byte j hj]
      have h69 := swar_step2_add_lt ((x.toNat / 256 ^ j) % 256) (Nat.mod_lt _ (by decide))
      omega)
  let s2 : BitVec 64 := a2 + b2
  have hs2_toNat : s2.toNat = a2.toNat + b2.toNat := by
    rw [BitVec.toNat_add, Nat.mod_eq_of_lt (by simpa [show (256 : Nat) ^ 8 = 2 ^ 64 by decide] using hs2_nc.1)]
  have hs2_byte : ∀ j < 8, (s2.toNat / 256 ^ j) % 256 =
      let b := (x.toNat / 256 ^ j) % 256
      let s1b := b - ((b / 2) &&& 0x55)
      (s1b &&& 0x33) + ((s1b / 4) &&& 0x33) := by
    intro j hj
    rw [hs2_toNat, hs2_nc.2 j hj, ha2_byte j hj, hb2_byte j hj, hs1_byte j hj]
  let b3 : BitVec 64 := s2 >>> 4
  have hb3_byte : ∀ j < 8, ∃ hi_n : Nat, hi_n < 16 ∧
      (b3.toNat / 256 ^ j) % 256 = ((s2.toNat / 256 ^ j) % 256) / 16 + hi_n * 16 ∧
      (s2.toNat / 256 ^ j) % 256 + (b3.toNat / 256 ^ j) % 256 < 256 := by
    intro j hj
    have hb3_toNat : b3.toNat = s2.toNat / 16 := by
      simp only [b3, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, show (2 : Nat) ^ 4 = 16 by decide]
    have hs2_lt : (s2.toNat / 256 ^ j) % 256 < 69 := by
      rw [hs2_byte j hj]; exact swar_step2_add_lt _ (Nat.mod_lt _ (by decide))
    have hdiv_eq : (s2.toNat / 16) / 256 ^ j = (s2.toNat / 256 ^ j) / 16 := by
      rw [Nat.div_div_eq_div_mul, Nat.mul_comm, ← Nat.div_div_eq_div_mul]
    let q := s2.toNat / 256 ^ j
    have hq_split : q / 16 = (q / 256) * 16 + (q % 256) / 16 := by omega
    have hmod_eq : (q / 16) % 256 = (q % 256) / 16 + ((q / 256) % 16) * 16 := by
      rw [hq_split]; omega
    have hnext_lt : (q / 256) % 16 ≤ 4 := by
      have hqdiv : q / 256 = s2.toNat / 256 ^ (j + 1) := by
        simp only [q, Nat.pow_succ, Nat.div_div_eq_div_mul]
      by_cases hj1 : j + 1 < 8
      · have hmod256 : (q / 256) % 16 = ((s2.toNat / 256 ^ (j + 1)) % 256) % 16 := by
          rw [hqdiv, show (256 : Nat) = 16 * 16 by decide, Nat.mod_mul_right_mod]
        rw [hmod256, hs2_byte (j + 1) hj1]
        exact swar_step2_low4 _ (Nat.mod_lt _ (by decide))
      · have hj7 : j = 7 := by omega
        subst hj7
        have hs2_lt64 : s2.toNat < 256 ^ 8 := by simpa [show (256 : Nat) ^ 8 = 2 ^ 64 by decide] using s2.isLt
        rw [hqdiv, Nat.div_eq_of_lt hs2_lt64]; decide
    refine ⟨(q / 256) % 16, by omega, ?_, ?_⟩
    · rw [hb3_toNat, hdiv_eq, hmod_eq]
    · rw [hb3_toNat, hdiv_eq, hmod_eq]; omega
  have hs3_nc := nat_byte_add_no_carry_all s2.toNat b3.toNat
    (by simpa [show (256 : Nat) ^ 8 = 2 ^ 64 by decide] using s2.isLt)
    (by simpa [show (256 : Nat) ^ 8 = 2 ^ 64 by decide] using b3.isLt)
    (fun j hj => by obtain ⟨_, _, _, hlt⟩ := hb3_byte j hj; exact hlt)
  have hsum_toNat : (s2 + b3).toNat = s2.toNat + b3.toNat := by
    rw [BitVec.toNat_add, Nat.mod_eq_of_lt (by simpa [show (256 : Nat) ^ 8 = 2 ^ 64 by decide] using hs3_nc.1)]
  change (((s2 + b3) &&& BitVec.ofNat 64 0x0f0f0f0f0f0f0f0f).toNat / 256 ^ i) % 256 = _
  rw [BitVec.toNat_and, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt (by decide : 0x0f0f0f0f0f0f0f0f < 2 ^ 64),
    nat_byte_and, hm0f i hi, hsum_toNat, hs3_nc.2 i hi]
  obtain ⟨hi_n, hhi_lt, hbi_eq, hsum_lt256⟩ := hb3_byte i hi
  rw [hbi_eq] at hsum_lt256 ⊢
  rw [hs2_byte i hi] at hsum_lt256 ⊢
  have hst3 := swar_step3_byte_eq ((x.toNat / 256 ^ i) % 256) (Nat.mod_lt _ (by decide)) hi_n hhi_lt
  have hpop := swarPopcntByte_eq_ref ((x.toNat / 256 ^ i) % 256) (Nat.mod_lt _ (by decide))
  rw [← hpop, ← hst3]
  dsimp only at hsum_lt256 ⊢
  congr 1
  have hsum_lt' : (((x.toNat / 256 ^ i) % 256 - ((x.toNat / 256 ^ i) % 256 / 2 &&& 0x55) &&& 0x33) +
      (((x.toNat / 256 ^ i) % 256 - ((x.toNat / 256 ^ i) % 256 / 2 &&& 0x55)) / 4 &&& 0x33) +
      (((x.toNat / 256 ^ i) % 256 - ((x.toNat / 256 ^ i) % 256 / 2 &&& 0x55) &&& 0x33) +
      (((x.toNat / 256 ^ i) % 256 - ((x.toNat / 256 ^ i) % 256 / 2 &&& 0x55)) / 4 &&& 0x33)) / 16 +
      hi_n * 16) < 256 := by omega
  rw [Nat.mod_eq_of_lt hsum_lt']
  omega

/-- Combining the two 64-bit SWAR popcount halves into a `v128` matches
    `(evalLane .popcnt8 a b).1` bit-for-bit. -/
theorem swarPopcnt64_v128_eq_evalLane_popcnt8 (a b : BitVec 128) :
    let lo64 := swarPopcnt64Val (BitVec.ofNat 64 (a.toNat % 2 ^ 64))
    let hi64 := swarPopcnt64Val (BitVec.ofNat 64 (a.toNat / 2 ^ 64 % 2 ^ 64))
    BitVec.ofNat 128 (lo64.toNat + hi64.toNat * 2 ^ 64) = (evalLane .popcnt8 a b).1 := by
  intro lo64 hi64
  have hbytes : ∀ i < 16,
      ((BitVec.ofNat 128 (lo64.toNat + hi64.toNat * 2 ^ 64)).toNat / 256 ^ i) % 256 =
      bytePopcntRef ((a.toNat / 256 ^ i) % 256) := by
    intro i hi
    have hlt128 : lo64.toNat + hi64.toNat * 2 ^ 64 < 2 ^ 128 := by
      have h1 := lo64.isLt; have h2 := hi64.isLt; omega
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt128]
    by_cases hi8 : i < 8
    · have hpow : 2 ^ 64 = 256 ^ i * 256 ^ (8 - i) := by
        rw [show (2 : Nat) ^ 64 = 256 ^ 8 by decide, ← Nat.pow_add, Nat.add_sub_of_le (by omega)]
      have hdiv256 : 256 ∣ 256 ^ (8 - i) := by
        obtain ⟨d, hd⟩ : ∃ d, 8 - i = d + 1 := ⟨8 - i - 1, by omega⟩
        rw [hd, Nat.pow_succ]; exact Nat.dvd_mul_left 256 _
      obtain ⟨q, hq⟩ := hdiv256
      have hdiv : (lo64.toNat + hi64.toNat * 2 ^ 64) / 256 ^ i =
          lo64.toNat / 256 ^ i + hi64.toNat * 256 ^ (8 - i) := by
        rw [hpow, ← Nat.mul_assoc, Nat.mul_comm hi64.toNat (256 ^ i), Nat.mul_assoc,
          Nat.add_mul_div_left _ _ (Nat.pow_pos (by decide : 0 < 256))]
      rw [hdiv, hq, ← Nat.mul_assoc, Nat.mul_right_comm hi64.toNat 256 q,
        Nat.mul_comm (hi64.toNat * q) 256, Nat.add_mul_mod_self_left]
      have hb := swarPopcnt64Val_byte (BitVec.ofNat 64 (a.toNat % 2 ^ 64)) i hi8
      have hmod64 : ((BitVec.ofNat 64 (a.toNat % 2 ^ 64)).toNat / 256 ^ i) % 256 =
          (a.toNat / 256 ^ i) % 256 := by
        rw [BitVec.toNat_ofNat, Nat.mod_mod]
        have hdm := Nat.div_add_mod a.toNat (2 ^ 64)
        have hdiv' : a.toNat / 256 ^ i = (a.toNat / 2 ^ 64) * 256 ^ (8 - i) + (a.toNat % 2 ^ 64) / 256 ^ i := by
          have : a.toNat = 256 ^ i * ((a.toNat / 2 ^ 64) * 256 ^ (8 - i)) + a.toNat % 2 ^ 64 := by
            rw [← Nat.mul_assoc, Nat.mul_comm (256 ^ i), Nat.mul_assoc, ← hpow]; omega
          conv => lhs; rw [this]
          rw [Nat.mul_add_div (Nat.pow_pos (by decide : 0 < 256))]
        rw [hdiv', hq, ← Nat.mul_assoc, Nat.mul_right_comm (a.toNat / 2 ^ 64) 256 q,
          Nat.mul_comm ((a.toNat / 2 ^ 64) * q) 256, Nat.mul_add_mod_self_left]
      rw [← hmod64]; exact hb
    · have hi' : i - 8 < 8 := by omega
      have hpow : 256 ^ i = 2 ^ 64 * 256 ^ (i - 8) := by
        rw [show (2 : Nat) ^ 64 = 256 ^ 8 by decide, ← Nat.pow_add, Nat.add_sub_of_le (by omega)]
      rw [hpow, ← Nat.div_div_eq_div_mul,
        Nat.add_mul_div_right _ _ (by decide : 0 < 2 ^ 64),
        Nat.div_eq_of_lt lo64.isLt, Nat.zero_add]
      have hb := swarPopcnt64Val_byte (BitVec.ofNat 64 (a.toNat / 2 ^ 64 % 2 ^ 64)) (i - 8) hi'
      have hhi64 : (BitVec.ofNat 64 (a.toNat / 2 ^ 64 % 2 ^ 64)).toNat = a.toNat / 2 ^ 64 := by
        have hlt64 : a.toNat / 2 ^ 64 < 2 ^ 64 := by have := a.isLt; omega
        rw [BitVec.toNat_ofNat, Nat.mod_mod, Nat.mod_eq_of_lt hlt64]
      rw [hhi64] at hb
      rw [← Nat.div_div_eq_div_mul]
      exact hb
  have h1 : BitVec.ofNat 128 (lo64.toNat + hi64.toNat * 2 ^ 64) =
      packBytes128 (encodeLE 16 (BitVec.ofNat 128 (lo64.toNat + hi64.toNat * 2 ^ 64)).toNat) := by
    unfold packBytes128
    rw [decodeLE_encodeLE]
    apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_ofNat, show (256 : Nat) ^ 16 = 2 ^ 128 by decide, Nat.mod_mod]
  rw [h1]
  simp only [evalLane, lanePopcnt8]
  congr 1
  apply List.ext_getElem
  · simp [bytesOf128, encodeLE_length]
  · intro i hlen1 hlen2
    have hi16 : i < 16 := by simpa [encodeLE_length] using hlen1
    have hpow8 : (2 : Nat) ^ (8 * i) = 256 ^ i := by rw [Nat.pow_mul]
    have hg1 : (encodeLE 16 (BitVec.ofNat 128 (lo64.toNat + hi64.toNat * 2 ^ 64)).toNat)[i]'hlen1 =
        ((BitVec.ofNat 128 (lo64.toNat + hi64.toNat * 2 ^ 64)).toNat / 256 ^ i) % 256 := by
      have := encodeLE_getD_eq 16 (BitVec.ofNat 128 (lo64.toNat + hi64.toNat * 2 ^ 64)).toNat i hi16
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hlen1, Option.getD_some, hpow8] at this
      exact this
    have hlenA : i < (bytesOf128 a).length := by simpa [bytesOf128, encodeLE_length] using hi16
    have hbyte : (bytesOf128 a)[i]'hlenA = (a.toNat / 256 ^ i) % 256 := by
      have := encodeLE_getD_eq 16 a.toNat i hi16
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by simpa [bytesOf128] using hlenA),
        Option.getD_some, hpow8] at this
      exact this
    rw [hg1, List.getElem_map, hbyte]
    exact hbytes i hi16

end WrelaSpec
