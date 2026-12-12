/-
  WrelaSpec.Types — value types, fixed-point formats, canonical ABI.
  Background references (facts, not copied code) are listed in
  spec/README.md; E8/Hamming/Morton facts are cited in Contracts.lean.
-/
namespace WrelaSpec

/- List of types as an explicit mutual inductive so that
    `DecidableEq` deriving works in Lean core (no Mathlib/Batteries). -/
mutual
/-- Scalar, fixed-point, vector and aggregate types of .Wrela.
    `fix16` is Q8.8, `q15` is Q1.15, `q12` is Q4.12, `bam16` is a
    16-bit binary-angle measure (2^16 units per turn). -/
inductive Ty where
  | i8 | i16 | u8 | u16 | i32 | i64
  | fix16 | q15 | q12 | bam16
  | v128 | void
  | structTy (fields : TyList)
  | enumTy (variants : Nat)
  | sliceTy (elem : Ty) (mutable : Bool)
  deriving DecidableEq, Repr, Inhabited

inductive TyList where
  | nil
  | cons (hd : Ty) (tl : TyList)
  deriving DecidableEq, Repr, Inhabited
end

/- Runtime values. Scalars are held widened to `BitVec 128`, always
    normalised to the width of their type (see `Val.maskToWidth`). -/
mutual
inductive Val where
  | scalar (b : BitVec 128)
  | structVal (fields : ValList)
  | enumVal (tag : Nat) (payload : Val)
  | voidVal
  deriving DecidableEq, Repr, Inhabited

inductive ValList where
  | nil
  | cons (hd : Val) (tl : ValList)
  deriving DecidableEq, Repr, Inhabited
end

/-- Smallest multiple of `a` that is ≥ `n` (callers use a ≥ 1). -/
def alignUp (n a : Nat) : Nat := ((n + a - 1) / a) * a

namespace Ty

/-- Bit width of scalar types; aggregates report 0 here (use sizeOf). -/
def scalarWidth : Ty → Nat
  | .i8 => 8 | .u8 => 8
  | .i16 => 16 | .u16 => 16 | .fix16 => 16 | .q15 => 16 | .q12 => 16 | .bam16 => 16
  | .i32 => 32 | .i64 => 64 | .v128 => 128 | .void => 0
  | .structTy _ => 0 | .enumTy _ => 0 | .sliceTy _ _ => 128

def isSigned : Ty → Bool
  | .i8 | .i16 | .i32 | .i64 | .fix16 | .q15 | .q12 => true
  | _ => false

/-- Number of fractional bits for fixed-point types, 0 otherwise. -/
def fracBits : Ty → Nat
  | .fix16 => 8 | .q15 => 15 | .q12 => 12 | .bam16 => 16
  | _ => 0

/-- Enum tag width in bytes: frozen 1/2/4-byte tags. -/
def tagBytes (variants : Nat) : Nat :=
  if variants ≤ 256 then 1 else if variants ≤ 65536 then 2 else 4

end Ty

/- Alignment and size are mutually recursive with the struct-field
    walks below (all structural on `Ty`/`TyList`). -/
mutual
def Ty.alignOf : Ty → Nat
  | .i8 | .u8 | .void => 1
  | .i16 | .u16 | .fix16 | .q15 | .q12 | .bam16 => 2
  | .i32 => 4
  | .i64 | .sliceTy _ _ => 8
  | .v128 => 16
  | .enumTy n => Ty.tagBytes n
  | .structTy fs => maxAlignList fs

def Ty.sizeOf : Ty → Nat
  | .void => 0
  | .i8 | .u8 => 1
  | .i16 | .u16 | .fix16 | .q15 | .q12 | .bam16 => 2
  | .i32 => 4
  | .i64 => 8
  | .v128 => 16
  | .enumTy n => Ty.tagBytes n
  | .sliceTy _ _ => 16
  | .structTy fs => alignUp (structSizeFrom fs 0) (maxAlignList fs)

def maxAlignList : TyList → Nat
  | .nil => 1
  | .cons f rest => Nat.max f.alignOf (maxAlignList rest)

def structSizeFrom : TyList → Nat → Nat
  | .nil, acc => acc
  | .cons f rest, acc =>
      structSizeFrom rest (alignUp acc f.alignOf + f.sizeOf)

/-- Running-offset walk: byte offset of field `idx` given the current
    accumulated offset `acc`. Each field starts at the next multiple of
    its own alignment (C-style). `none` when `idx` is out of range. -/
def offsetFrom : TyList → Nat → Nat → Option Nat
  | .nil, _, _ => none
  | .cons f _, 0, acc => some (alignUp acc f.alignOf)
  | .cons f rest, n + 1, acc =>
      offsetFrom rest n (alignUp acc f.alignOf + f.sizeOf)

/-- Byte offset of field `idx`; `none` if the struct has no such field. -/
def offsetOf (fs : TyList) (idx : Nat) : Option Nat :=
  offsetFrom fs idx 0

/-- The `idx`-th field type, `none` if out of range. -/
def fieldAt : TyList → Nat → Option Ty
  | .nil, _ => none
  | .cons f _, 0 => some f
  | .cons _ rest, n + 1 => fieldAt rest n
end

/-- Alignment never shrinks an offset. -/
theorem alignUp_ge (n a : Nat) (ha : 0 < a) : n ≤ alignUp n a := by
  unfold alignUp
  have hdecomp : (n + a - 1) % a + a * ((n + a - 1) / a) = n + a - 1 :=
    Nat.mod_add_div _ _
  rw [Nat.mul_comm a ((n + a - 1) / a)] at hdecomp
  have hr : (n + a - 1) % a < a := Nat.mod_lt _ ha
  omega

theorem alignUp_le_alignUp {x y a : Nat} (h : x ≤ y) :
    alignUp x a ≤ alignUp y a := by
  unfold alignUp
  exact Nat.mul_le_mul_right a
    (Nat.div_le_div_right (by omega : x + a - 1 ≤ y + a - 1))

theorem maxAlignList_pos : ∀ fs : TyList, 0 < maxAlignList fs
  | .nil => Nat.one_pos
  | .cons _ rest =>
      Nat.lt_of_lt_of_le (maxAlignList_pos rest) (Nat.le_max_right _ _)

theorem tagBytes_pos (n : Nat) : 0 < Ty.tagBytes n := by
  by_cases h1 : n ≤ 256 <;> by_cases h2 : n ≤ 65536 <;>
    simp [Ty.tagBytes, h1, h2]

theorem alignOf_pos (ty : Ty) : 0 < ty.alignOf := by
  cases ty with
  | structTy fs => exact maxAlignList_pos fs
  | enumTy n => exact tagBytes_pos n
  | sliceTy _ _ =>
      show (0 : Nat) < 8
      omega
  | _ => decide

theorem structSizeFrom_mono : ∀ (fs : TyList) (x y : Nat), x ≤ y →
    structSizeFrom fs x ≤ structSizeFrom fs y
  | .nil, _, _, h => h
  | .cons _ rest, _, _, h =>
      structSizeFrom_mono rest _ _
        (Nat.add_le_add_right (alignUp_le_alignUp h) _)

theorem structSizeFrom_ge_acc : ∀ (fs : TyList) (acc : Nat),
    acc ≤ structSizeFrom fs acc
  | .nil, _acc => Nat.le_refl _
  | .cons f rest, acc =>
      Nat.le_trans
        (Nat.le_add_right_of_le (alignUp_ge acc f.alignOf (alignOf_pos f)))
        (structSizeFrom_ge_acc rest _)

theorem offsetFrom_field_le : ∀ (fs : TyList) (idx acc : Nat) (f : Ty),
    fieldAt fs idx = some f → ∀ o : Nat, offsetFrom fs idx acc = some o →
      o + f.sizeOf ≤ structSizeFrom fs acc
  | .nil, _, _, _, hf, _, _ => by simp [fieldAt] at hf
  | .cons g rest, 0, acc, f, hf, o, ho => by
      simp only [fieldAt, Option.some_inj] at hf
      subst hf
      simp only [offsetFrom, Option.some_inj] at ho
      subst ho
      simp only [structSizeFrom]
      exact structSizeFrom_ge_acc rest _
  | .cons g rest, n + 1, acc, f, hf, o, ho => by
      simp only [fieldAt] at hf
      simp only [offsetFrom] at ho
      exact offsetFrom_field_le rest n
        (alignUp acc g.alignOf + g.sizeOf) f hf o ho

theorem offsetOf_field_within_struct (fs : TyList) (idx : Nat) (f : Ty)
    (hf : fieldAt fs idx = some f) :
    ∀ o : Nat, offsetOf fs idx = some o →
      o + f.sizeOf ≤ (Ty.structTy fs).sizeOf := by
  intro o ho
  have hraw := offsetFrom_field_le fs idx 0 f hf o ho
  have hge : structSizeFrom fs 0 ≤ (Ty.structTy fs).sizeOf := by
    show structSizeFrom fs 0 ≤ alignUp (structSizeFrom fs 0) (maxAlignList fs)
    exact alignUp_ge _ _ (maxAlignList_pos fs)
  exact Nat.le_trans hraw hge

namespace Val

def zero : Val := .scalar 0

/-- Mask keeping the low `w` bits (w ≤ 128). -/
def maskToWidth (w : Nat) (b : BitVec 128) : BitVec 128 :=
  b &&& BitVec.ofNat 128 (2 ^ w - 1)

/-- Normalise a widened scalar to the width of `ty`. -/
def ofTy (ty : Ty) (b : BitVec 128) : Val :=
  .scalar (maskToWidth ty.scalarWidth b)

/-- Signed interpretation of the low `w` bits of a widened scalar. -/
def toSigned (w : Nat) (b : BitVec 128) : Int :=
  if w = 0 then 0
  else
    let v := (maskToWidth w b).toNat
    if v < 2 ^ (w - 1) then (v : Int) else (v : Int) - 2 ^ w

/-- Unsigned interpretation of the low `w` bits. -/
def toUnsigned (w : Nat) (b : BitVec 128) : Nat :=
  (maskToWidth w b).toNat

/-- Integer value of a scalar according to its type's signedness. -/
def toIntOf (ty : Ty) (b : BitVec 128) : Int :=
  if ty.isSigned then toSigned ty.scalarWidth b
  else (toUnsigned ty.scalarWidth b : Int)

end Val

/-- Clamp an integer to the signed/unsigned range of width `w` and pack
    it into `BitVec w`. This is the saturating clamp used everywhere. -/
def clampPack (w : Nat) (signed : Bool) (x : Int) : BitVec w :=
  if w = 0 then 0
  else if signed then
    BitVec.ofInt w (max (-(2 ^ (w - 1) : Int)) (min (2 ^ (w - 1) - 1 : Int) x))
  else
    BitVec.ofInt w (max 0 (min (2 ^ w - 1 : Int) x))

/-- Saturating add on widened scalars of type `ty`. -/
def satAdd (ty : Ty) (a b : BitVec 128) : BitVec 128 :=
  if ty.scalarWidth = 0 then 0
  else
    let r := clampPack ty.scalarWidth ty.isSigned
      (Val.toIntOf ty a + Val.toIntOf ty b)
    BitVec.ofNat 128 r.toNat

/-- Saturating subtract on widened scalars of type `ty`. -/
def satSub (ty : Ty) (a b : BitVec 128) : BitVec 128 :=
  if ty.scalarWidth = 0 then 0
  else
    let r := clampPack ty.scalarWidth ty.isSigned
      (Val.toIntOf ty a - Val.toIntOf ty b)
    BitVec.ofNat 128 r.toNat

/-- Fixed-point multiply: exact product shifted right by `fracBits`
    (floor division on the exact integer product), then saturated to
    the type's range. For non-fixed types this is plain saturating
    multiplication (shift 0). -/
def fixMul (ty : Ty) (a b : BitVec 128) : BitVec 128 :=
  if ty.scalarWidth = 0 then 0
  else
    let p := Val.toIntOf ty a * Val.toIntOf ty b
    let q := p / (2 ^ ty.fracBits : Int)
    BitVec.ofNat 128
      (clampPack ty.scalarWidth ty.isSigned q).toNat

/-- Integer division with the frozen rule: division by zero yields 0. -/
def safeDiv (ty : Ty) (a b : BitVec 128) : BitVec 128 :=
  if ty.scalarWidth = 0 then 0
  else
    let bv := Val.toIntOf ty b
    if bv = 0 then 0
    else
      BitVec.ofNat 128
        (clampPack ty.scalarWidth ty.isSigned (Val.toIntOf ty a / bv)).toNat

/-- Remainder with the same zero rule (0 on division by zero). -/
def safeRem (ty : Ty) (a b : BitVec 128) : BitVec 128 :=
  if ty.scalarWidth = 0 then 0
  else
    let bv := Val.toIntOf ty b
    if bv = 0 then 0
    else
      BitVec.ofNat 128
        (clampPack ty.scalarWidth ty.isSigned (Val.toIntOf ty a % bv)).toNat

/-- Little-endian byte encoding of the low `len` bytes of `v`. -/
def encodeLE : Nat → Nat → List Nat
  | 0, _ => []
  | n + 1, v => (v % 256) :: encodeLE n (v / 256)

def decodeLE : List Nat → Nat
  | [] => 0
  | b :: bs => b + 256 * decodeLE bs

theorem decodeLE_encodeLE (n : Nat) (v : Nat) :
    decodeLE (encodeLE n v) = v % 256 ^ n := by
  induction n generalizing v with
  | zero =>
      show (0 : Nat) = v % 1
      rw [Nat.mod_one]
  | succ k ih =>
      simp only [encodeLE, decodeLE, ih]
      have h1 : (256 : Nat) ^ (k + 1) = 256 * 256 ^ k := by
        rw [Nat.pow_succ]; exact Nat.mul_comm _ _
      rw [h1]
      -- div/mod decomposition identity with m := 256 ^ k
      have hm : 0 < 256 ^ k := Nat.pow_pos (by decide)
      have hv : v % 256 + 256 * (v / 256) = v := Nat.mod_add_div v 256
      have hb : v / 256 % 256 ^ k + 256 ^ k * (v / 256 / 256 ^ k) = v / 256 :=
        Nat.mod_add_div _ _
      have h2 : 256 * (v / 256 % 256 ^ k) + (256 * 256 ^ k) * (v / 256 / 256 ^ k)
          = 256 * (v / 256) := by
        have h3 := congrArg (fun t => 256 * t) hb
        rw [Nat.mul_add, ← Nat.mul_assoc] at h3
        exact h3
      have hdecomp : v = (v % 256 + 256 * (v / 256 % 256 ^ k))
          + (256 * 256 ^ k) * (v / 256 / 256 ^ k) := by omega
      have hlt : v % 256 + 256 * (v / 256 % 256 ^ k) < 256 * 256 ^ k := by
        have ha : v % 256 < 256 := Nat.mod_lt _ (by decide)
        have hr : v / 256 % 256 ^ k < 256 ^ k := Nat.mod_lt _ hm
        omega
      have hmod := congrArg (fun t => t % (256 * 256 ^ k)) hdecomp
      rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hlt] at hmod
      exact hmod.symm

theorem encodeLE_mem_lt (n : Nat) (v x : Nat) (h : x ∈ encodeLE n v) :
    x < 256 := by
  induction n generalizing v with
  | zero => simp [encodeLE] at h
  | succ k ih =>
      simp only [encodeLE, List.mem_cons] at h
      rcases h with rfl | h
      · exact Nat.mod_lt _ (by decide)
      · exact ih _ h

/-- Construct a ByteArray from a list of bytes. -/
def ofBytesList (l : List UInt8) : ByteArray := ⟨l.toArray⟩

/-- The byte list of a ByteArray (via its underlying Array data). -/
def byteList (b : ByteArray) : List UInt8 := b.data.toList

theorem byteList_ofBytesList (l : List UInt8) :
    byteList (ofBytesList l) = l := rfl

/-- Encode a scalar value to its canonical little-endian bytes. -/
def encodeScalar (ty : Ty) (b : BitVec 128) : ByteArray :=
  ofBytesList ((encodeLE ty.sizeOf b.toNat).map (fun n => UInt8.ofNat n))

/-- Decode canonical little-endian bytes to a widened scalar. -/
def decodeScalar (_ty : Ty) (bs : ByteArray) : BitVec 128 :=
  BitVec.ofNat 128 (decodeLE ((byteList bs).map UInt8.toNat))

theorem decode_encode_scalar (ty : Ty) (hsz : ty.sizeOf ≤ 16) (b : BitVec 128) :
    (decodeScalar ty (encodeScalar ty b)).toNat = b.toNat % 256 ^ ty.sizeOf := by
  unfold decodeScalar encodeScalar
  simp only [byteList_ofBytesList, List.map_map, BitVec.toNat_ofNat]
  have hmap : (List.map (UInt8.toNat ∘ fun n => UInt8.ofNat n)
      (encodeLE ty.sizeOf b.toNat))
      = encodeLE ty.sizeOf b.toNat := by
    have hgen : ∀ l : List Nat, (∀ x ∈ l, x < 256) →
        l.map (fun n => (UInt8.ofNat n).toNat) = l := by
      intro l hl
      induction l with
      | nil => rfl
      | cons x xs ih =>
          simp only [List.map_cons, List.mem_cons, forall_eq_or_imp] at hl ⊢
          have hpt : (UInt8.ofNat x).toNat = x :=
            UInt8.toNat_ofNat.trans (Nat.mod_eq_of_lt hl.1)
          rw [hpt, ih hl.2]
    exact hgen _ (fun x hx => encodeLE_mem_lt _ _ _ hx)
  rw [hmap, decodeLE_encodeLE]
  have hpow : 256 ^ ty.sizeOf ≤ 2 ^ 128 := by
    calc 256 ^ ty.sizeOf = 2 ^ (8 * ty.sizeOf) := by
          have hgen : ∀ n : Nat, 256 ^ n = 2 ^ (8 * n) := by
            intro n
            induction n with
            | zero => rfl
            | succ k ih =>
                rw [Nat.pow_succ, ih]
                have h8 : 8 * (k + 1) = 8 * k + 8 := by omega
                rw [h8, Nat.pow_add]
          exact hgen _
      _ ≤ 2 ^ 128 := Nat.pow_le_pow_right (by decide) (by omega)
  exact Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.pow_pos (by decide))) hpow)

/-! Frozen ABI spot checks and arithmetic laws. -/

theorem sizeOf_i8 : Ty.i8.sizeOf = 1 := rfl
theorem sizeOf_v128 : Ty.v128.sizeOf = 16 := rfl
theorem alignOf_v128 : Ty.v128.alignOf = 16 := rfl
theorem alignOf_i64 : Ty.i64.alignOf = 8 := rfl
theorem tagBytes_small : Ty.tagBytes 3 = 1 := rfl
theorem tagBytes_mid : Ty.tagBytes 300 = 2 := rfl
theorem offsetOf_struct_example :
    offsetOf (.cons .i8 (.cons .i32 (.cons .i8 .nil))) 1 = some 4 ∧
    offsetOf (.cons .i8 (.cons .i32 (.cons .i8 .nil))) 2 = some 8 := by
  constructor <;> decide

theorem offsetOf_three_field_i8_i8_i32 :
    offsetOf (.cons .i8 (.cons .i8 (.cons .i32 .nil))) 2 = some 4 := by decide

theorem offsetOf_three_field_i8_i8_i16 :
    offsetOf (.cons .i8 (.cons .i8 (.cons .i16 .nil))) 2 = some 2 := by decide

theorem offsetOf_three_field_u8_u8_i64 :
    offsetOf (.cons .u8 (.cons .u8 (.cons .i64 .nil))) 2 = some 8 := by decide

theorem offsetOf_three_field_i32_i8_i64 :
    offsetOf (.cons .i32 (.cons .i8 (.cons .i64 .nil))) 2 = some 8 := by decide

theorem offsetOf_oob : offsetOf (.cons .i8 .nil) 7 = none := by decide

theorem decode_encode_scalar_of_inrange (ty : Ty) (hsz : ty.sizeOf ≤ 16)
    (b : BitVec 128) (h : b.toNat < 256 ^ ty.sizeOf) :
    decodeScalar ty (encodeScalar ty b) = b := by
  have h1 := decode_encode_scalar ty hsz b
  rw [Nat.mod_eq_of_lt h] at h1
  exact BitVec.eq_of_toNat_eq h1

theorem toSigned_zero (w : Nat) : Val.toSigned w 0 = 0 := by
  cases w with
  | zero => rfl
  | succ w =>
      have hpos : 0 < 2 ^ w := Nat.pow_pos (by decide)
      simp [Val.toSigned, Val.maskToWidth, hpos]

theorem toIntOf_zero (ty : Ty) : Val.toIntOf ty 0 = 0 := by
  unfold Val.toIntOf
  by_cases hs : ty.isSigned
  · rw [ite_eq_left hs]
    exact toSigned_zero _
  · rw [ite_eq_right hs]
    unfold Val.toUnsigned
    simp [Val.maskToWidth]

theorem clampPack_zero (w : Nat) (s : Bool) : clampPack w s 0 = 0 := by
  unfold clampPack
  by_cases hw : w = 0
  · rw [ite_eq_left hw]
  · rw [ite_eq_right hw]
    by_cases hs : s = true
    · rw [ite_eq_left hs]
      have h1 : (1 : Int) ≤ 2 ^ (w - 1) := by
        have h := @Nat.one_le_two_pow (w - 1)
        exact_mod_cast h
      have hmin : min (2 ^ (w - 1) - 1 : Int) 0 = 0 := by omega
      have hmax : max (-(2 ^ (w - 1) : Int)) 0 = 0 := by omega
      rw [hmin, hmax]
      simp
    · rw [ite_eq_right hs]
      have h1 : (1 : Int) ≤ 2 ^ w := by
        have h := @Nat.one_le_two_pow w
        exact_mod_cast h
      have hmin : min (2 ^ w - 1 : Int) 0 = 0 := by omega
      rw [hmin]
      simp

theorem satAdd_comm (ty : Ty) (a b : BitVec 128) :
    satAdd ty a b = satAdd ty b a := by
  unfold satAdd
  rw [Int.add_comm]

theorem fixMul_zero_right (ty : Ty) (a : BitVec 128) :
    fixMul ty a 0 = 0 := by
  unfold fixMul
  by_cases hw : ty.scalarWidth = 0
  · rw [ite_eq_left hw]
  · rw [ite_eq_right hw, toIntOf_zero]
    simp [clampPack_zero]

theorem safeDiv_zero_right (ty : Ty) (a : BitVec 128) :
    safeDiv ty a 0 = 0 := by
  unfold safeDiv
  by_cases hw : ty.scalarWidth = 0
  · rw [ite_eq_left hw]
  · rw [ite_eq_right hw, toIntOf_zero]
    simp

end WrelaSpec
