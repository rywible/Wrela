import WrelaLang.HTable

/- The word-sized FNV prefix in WordHTable also serves the shared table.
   The 32-bit accumulator must supply the same low bits as FNV-1a 64. -/
namespace WrelaVerify.HashWord
open WrelaCore WrelaLang

abbrev Word := BitVec 32

def step (h byte : Word) := (h ^^^ byte) * 435

def byteStep (h : Word) (b : UInt8) := step h (BitVec.ofNat 32 b.toNat)

def full (h : BitVec 64) (b : UInt8) :=
  BitVec.ofNat 64 (((h ^^^ BitVec.ofNat 64 b.toNat).toNat * 1099511628211) % 2 ^ 64)

theorem low_step (h : BitVec 64) (b : UInt8) :
    (full h b).setWidth 32 = byteStep (h.setWidth 32) b := by
  have mod64 (x : Nat) : BitVec.ofNat 64 (x % 2^64) = BitVec.ofNat 64 x := by
    simp [← BitVec.toNat_inj]
  have low (x : Nat) : (BitVec.ofNat 64 x).setWidth 32 = BitVec.ofNat 32 x := by
    rw [← BitVec.toNat_inj,BitVec.toNat_setWidth,BitVec.toNat_ofNat,
      BitVec.toNat_ofNat,Nat.mod_mod_of_dvd _ (by decide : 2^32 ∣ 2^64)]
  rw [full,mod64,BitVec.ofNat_mul,BitVec.ofNat_toNat,BitVec.setWidth_eq,
    BitVec.setWidth_mul _ _ (by decide),BitVec.setWidth_xor,low]
  rfl

theorem low_fold (h : BitVec 64) (bs : List UInt8) :
    (bs.foldl full h).setWidth 32 = bs.foldl byteStep (h.setWidth 32) := by
  induction bs generalizing h with
  | nil => rfl
  | cons b bs ih =>
    rw [List.foldl_cons,List.foldl_cons,ih,low_step]

theorem hash (bs : List UInt8) :
    bs.foldl byteStep 2216829733 = BitVec.ofNat 32 (fnv1a64 bs).toNat := by
  unfold fnv1a64 stateHashBytes byteList
  rw [show (ByteArray.mk bs.toArray).data.toList = bs by simp, UInt64.toNat_ofNat']
  have narrow (x : Nat) : BitVec.ofNat 32 (x % 2^64) = BitVec.ofNat 32 x := by
    rw [← BitVec.toNat_inj,BitVec.toNat_ofNat,BitVec.toNat_ofNat,
      Nat.mod_mod_of_dvd _ (by decide : 2^32 ∣ 2^64)]
  rw [narrow,BitVec.ofNat_toNat]
  exact (low_fold (BitVec.ofNat 64 14695981039346656037) bs).symm

def octet (x : Word) (shift : Nat) := (x >>> shift) &&& (255 : Word)

theorem octet_eq (x : Word) (shift : Nat) :
    octet x shift = BitVec.ofNat 32 (UInt8.ofNat (x.toNat / 2^shift % 256)).toNat := by
  rw [← BitVec.toNat_inj,octet,BitVec.toNat_and,BitVec.toNat_ushiftRight,
    Nat.shiftRight_eq_div_pow,BitVec.toNat_ofNat,UInt8.toNat_ofNat']
  change x.toNat / 2^shift &&& (2^8-1) = x.toNat / 2^shift % 2^8 % 2^8 % 2^32
  rw [Nat.and_two_pow_sub_one_eq_mod,Nat.mod_mod,Nat.mod_eq_of_lt (by omega :
    x.toNat / 2^shift % 2^8 < 2^32)]

/-- The four shifts and multiplies in the word lowering. -/
def hash32 (x : Word) :=
  step (step (step (step 2216829733 (octet x 0))
    (octet x 8)) (octet x 16)) (octet x 24)

theorem word (x : Word) :
    hash32 x = BitVec.ofNat 32 (fnv1a64 (encodeLEBytes 4 x.toNat)).toNat := by
  rw [← hash]
  simp only [hash32,octet_eq,encodeLEBytes,List.foldl_cons,List.foldl_nil,byteStep,
    Nat.div_div_eq_div_mul, Nat.pow_zero, Nat.div_one]

theorem position (x : Word) :
    (hash32 x &&& 7).toNat = (fnv1a64 (encodeLEBytes 4 x.toNat)).toNat % 8 := by
  rw [word,BitVec.toNat_and,BitVec.toNat_ofNat]
  exact (Nat.and_two_pow_sub_one_eq_mod _ 3).trans (Nat.mod_mod_of_dvd _ (by decide))
end WrelaVerify.HashWord
