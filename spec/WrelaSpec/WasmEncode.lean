/-
  WrelaSpec.WasmEncode — binary `.wasm` wire encoder for
  audit modules and the binary-audit predicate.

  `encodeWasm` is the inverse of `decodeAuditWasm` on
  well-formed modules (`decode_encode_audit` below):
  canonical section order (type, function, memory,
  global, export, code, data), minimal LEB128, locals
  encoded one group per local, fixed-width SLEB for
  constants (5 bytes for i32, 10 for i64) and blocktype
  type indices. `passesBinaryAudit` is acceptance by the
  determinism / opcode-subset audit decoder (`decodeAuditWasm`).
  `wellFormedAudit` additionally enforces Wasmtime-compatible
  structural validity: strict ASCII (valid UTF-8) unique export
  names, `"memory"` reservation when `memPages > 0`, active data
  segments requiring memory 0 and staying within `memPages * 65536`,
  valid local/func/global/memory instruction indices, label-depth
  validity, and section-length bounds.
-/
import WrelaSpec.WasmAudit

namespace WrelaSpec

/-! ## LEB128 encoding -/

/-- Unsigned LEB128 encoder with byte fuel. -/
def encUlebAux : Nat → Nat → List UInt8
  | 0, _ => []
  | fuel + 1, n =>
      if n < 128 then [UInt8.ofNat n]
      else UInt8.ofNat (128 + n % 128) :: encUlebAux fuel (n / 128)

/-- Canonical unsigned LEB128 (≤ 5 bytes for the u32
    fields the decoder accepts). -/
def encUleb (n : Nat) : List UInt8 := encUlebAux 5 n

theorem decodeUleb_encUlebAux : ∀ (fuel n : Nat) (rest : List UInt8),
    n < 128 ^ (fuel + 1) →
    decodeUleb (fuel + 1) (encUlebAux (fuel + 1) n ++ rest) =
      some (n, rest) := by
  intro fuel
  induction fuel with
  | zero =>
      intro n rest hn
      have hn128 : n < 128 := by simpa using hn
      unfold encUlebAux
      rw [if_pos hn128]
      unfold decodeUleb
      simp only [List.cons_append, List.nil_append]
      rw [if_pos (by
        have h1 : (UInt8.ofNat n).toNat = n := by
          show n % 256 = n
          exact Nat.mod_eq_of_lt (by omega)
        omega)]
      rw [show (UInt8.ofNat n).toNat = n from by
        show n % 256 = n
        exact Nat.mod_eq_of_lt (by omega)]
  | succ fuel ih =>
      intro n rest hn
      by_cases hlt : n < 128
      · unfold encUlebAux
        rw [if_pos hlt]
        unfold decodeUleb
        simp only [List.cons_append, List.nil_append]
        rw [if_pos (by
          have h1 : (UInt8.ofNat n).toNat = n := by
            show n % 256 = n
            exact Nat.mod_eq_of_lt (by omega)
          omega)]
        rw [show (UInt8.ofNat n).toNat = n from by
          show n % 256 = n
          exact Nat.mod_eq_of_lt (by omega)]
      · have hn' : n / 128 < 128 ^ (fuel + 1) := by
          have hpow : (128 : Nat) ^ (fuel + 1 + 1) =
              128 ^ (fuel + 1) * 128 := by
            rw [Nat.pow_succ]
          rw [hpow] at hn
          exact Nat.div_lt_of_lt_mul (by omega)
        unfold encUlebAux
        rw [if_neg hlt]
        unfold decodeUleb
        simp only [List.cons_append]
        have hb : (UInt8.ofNat (128 + n % 128)).toNat =
            128 + n % 128 := by
          show (128 + n % 128) % 256 = 128 + n % 128
          exact Nat.mod_eq_of_lt (by omega)
        rw [if_neg (by omega : ¬ (UInt8.ofNat (128 + n % 128)).toNat < 128)]
        rw [ih (n / 128) rest hn']
        simp only [hb]
        have hdm : (128 + n % 128) % 128 + 128 * (n / 128) = n := by
          have h1 : (128 + n % 128) % 128 = n % 128 := by omega
          rw [h1]
          omega
        rw [hdm]

theorem decodeUleb_encUleb (n : Nat) (hn : n < 2 ^ 32)
    (rest : List UInt8) :
    decodeUleb 5 (encUleb n ++ rest) = some (n, rest) := by
  apply decodeUleb_encUlebAux
  have h : (128 : Nat) ^ 5 = 2 ^ 35 := by decide
  omega

/-- Fixed-width 5-byte SLEB for i32-range values: chunks
    of `v mod 2^35`, continuation bits on the first four. -/
def encSleb5 (v : Int) : List UInt8 :=
  let w := (v % 34359738368).toNat
  [UInt8.ofNat (128 + w % 128),
   UInt8.ofNat (128 + (w / 128) % 128),
   UInt8.ofNat (128 + (w / 16384) % 128),
   UInt8.ofNat (128 + (w / 2097152) % 128),
   UInt8.ofNat ((w / 268435456) % 128)]

theorem decodeSleb_encSleb5 (v : Int) (rest : List UInt8)
    (hlo : -(2^31 : Int) ≤ v) (hhi : v < 2^31) :
    decodeSleb 5 (encSleb5 v ++ rest) = some (v, rest) := by
  have hw : (v % 34359738368).toNat =
      if 0 ≤ v then v.toNat else (v + 34359738368).toNat := by
    by_cases hv : 0 ≤ v
    · rw [if_pos hv, Int.emod_eq_of_lt hv (by omega)]
    · rw [if_neg hv]
      have h1 : (v + 34359738368) % 34359738368 = v + 34359738368 :=
        Int.emod_eq_of_lt (by omega) (by omega)
      have h2 : (v + 34359738368) % (34359738368 : Int) =
          v % 34359738368 := by
        have h := Int.add_mul_emod_self_left v (34359738368 : Int) 1
        simpa using h
      have hv2 : v % 34359738368 = v + 34359738368 := by omega
      rw [hv2]
  have hchunk : ∀ n : Nat, n < 256 → (UInt8.ofNat n).toNat = n := by
    intro n hn
    show n % 256 = n
    exact Nat.mod_eq_of_lt hn
  unfold encSleb5 decodeSleb
  by_cases hv : 0 ≤ v
  · have hw' : (v % 34359738368).toNat = v.toNat := by
      rw [hw, if_pos hv]
    simp only [decodeSlebAux, List.cons_append, List.nil_append, hw',
      UInt8.toNat_ofNat]
    rw [hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega)]
    simp only [
    show ¬ (128 + v.toNat % 128 < 128) by omega,
    show ¬ (128 + (v.toNat / 128) % 128 < 128) by omega,
    show ¬ (128 + (v.toNat / 16384) % 128 < 128) by omega,
    show ¬ (128 + (v.toNat / 2097152) % 128 < 128) by omega,
    show ((v.toNat / 268435456) % 128 < 128) by exact Nat.mod_lt _ (by decide),
    show ¬ ((v.toNat / 268435456) % 128 % 128 ≥ 64) by omega,
    (show ((2 : Int) ^ (0 + 7)) = 128 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7)) = 16384 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7 + 7)) = 2097152 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7 + 7 + 7)) = 268435456 by decide),
    ite_false, ite_true, Option.some.injEq, Prod.mk.injEq,
    show ((v.toNat : Int)) = v from Int.toNat_of_nonneg hv]
    simp
    omega
  · have hw' : (v % 34359738368).toNat = (v + 34359738368).toNat := by
      rw [hw, if_neg hv]
    simp only [decodeSlebAux, List.cons_append, List.nil_append, hw',
      UInt8.toNat_ofNat]
    rw [hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega)]
    simp only [
    show ¬ (128 + (v + 34359738368).toNat % 128 < 128) by omega,
    show ¬ (128 + ((v + 34359738368).toNat / 128) % 128 < 128) by omega,
    show ¬ (128 + ((v + 34359738368).toNat / 16384) % 128 < 128) by omega,
    show ¬ (128 + ((v + 34359738368).toNat / 2097152) % 128 < 128) by omega,
    show (((v + 34359738368).toNat / 268435456) % 128 < 128) by exact Nat.mod_lt _ (by decide),
    show (((v + 34359738368).toNat / 268435456) % 128 % 128 ≥ 64) by omega,
    (show ((2 : Int) ^ (0 + 7)) = 128 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7)) = 16384 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7 + 7)) = 2097152 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7 + 7 + 7)) = 268435456 by decide),
    ite_false, ite_true, Option.some.injEq, Prod.mk.injEq,
    show (((v + 34359738368).toNat : Int)) = v + 34359738368 from Int.toNat_of_nonneg (by omega)]
    simp
    omega

/-- Fixed-width 10-byte SLEB for i64-range values. -/
def encSleb10 (v : Int) : List UInt8 :=
  let w := (v % 1208925819614629174706176).toNat
  [UInt8.ofNat (128 + w % 128),
   UInt8.ofNat (128 + (w / 128) % 128),
   UInt8.ofNat (128 + (w / 16384) % 128),
   UInt8.ofNat (128 + (w / 2097152) % 128),
   UInt8.ofNat (128 + (w / 268435456) % 128),
   UInt8.ofNat (128 + (w / 34359738368) % 128),
   UInt8.ofNat (128 + (w / 4398046511104) % 128),
   UInt8.ofNat (128 + (w / 562949953421312) % 128),
   UInt8.ofNat (128 + (w / 72057594037927936) % 128),
   UInt8.ofNat ((w / 9223372036854775808) % 128)]

theorem decodeSleb_encSleb10 (v : Int) (rest : List UInt8)
    (hlo : -(2^63 : Int) ≤ v) (hhi : v < 2^63) :
    decodeSleb 10 (encSleb10 v ++ rest) = some (v, rest) := by
  have hw : (v % 1208925819614629174706176).toNat =
      if 0 ≤ v then v.toNat else (v + 1208925819614629174706176).toNat := by
    by_cases hv : 0 ≤ v
    · rw [if_pos hv, Int.emod_eq_of_lt hv (by omega)]
    · rw [if_neg hv]
      have h1 : (v + 1208925819614629174706176) %
            1208925819614629174706176 =
          v + 1208925819614629174706176 :=
        Int.emod_eq_of_lt (by omega) (by omega)
      have h2 : (v + 1208925819614629174706176) %
            (1208925819614629174706176 : Int) =
          v % 1208925819614629174706176 := by
        have h := Int.add_mul_emod_self_left v
          (1208925819614629174706176 : Int) 1
        simpa using h
      have hv2 : v % 1208925819614629174706176 =
          v + 1208925819614629174706176 := by omega
      rw [hv2]
  have hchunk : ∀ n : Nat, n < 256 → (UInt8.ofNat n).toNat = n := by
    intro n hn
    show n % 256 = n
    exact Nat.mod_eq_of_lt hn
  unfold encSleb10 decodeSleb
  by_cases hv : 0 ≤ v
  · have hw' : (v % 1208925819614629174706176).toNat = v.toNat := by
      rw [hw, if_pos hv]
    simp only [decodeSlebAux, List.cons_append, List.nil_append, hw',
      UInt8.toNat_ofNat]
    rw [hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega)]
    simp only [
    show ¬ (128 + v.toNat % 128 < 128) by omega,
    show ¬ (128 + (v.toNat / 128) % 128 < 128) by omega,
    show ¬ (128 + (v.toNat / 16384) % 128 < 128) by omega,
    show ¬ (128 + (v.toNat / 2097152) % 128 < 128) by omega,
    show ¬ (128 + (v.toNat / 268435456) % 128 < 128) by omega,
    show ¬ (128 + (v.toNat / 34359738368) % 128 < 128) by omega,
    show ¬ (128 + (v.toNat / 4398046511104) % 128 < 128) by omega,
    show ¬ (128 + (v.toNat / 562949953421312) % 128 < 128) by omega,
    show ¬ (128 + (v.toNat / 72057594037927936) % 128 < 128) by omega,
    show ((v.toNat / 9223372036854775808) % 128 < 128) by exact Nat.mod_lt _ (by decide),
    show ¬ ((v.toNat / 9223372036854775808) % 128 % 128 ≥ 64) by omega,
    (show ((2 : Int) ^ (0 + 7)) = 128 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7)) = 16384 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7 + 7)) = 2097152 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7 + 7 + 7)) = 268435456 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7 + 7 + 7 + 7)) = 34359738368 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7 + 7 + 7 + 7 + 7)) = 4398046511104 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7 + 7 + 7 + 7 + 7 + 7)) = 562949953421312 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7 + 7 + 7 + 7 + 7 + 7 + 7)) = 72057594037927936 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7 + 7 + 7 + 7 + 7 + 7 + 7 + 7)) = 9223372036854775808 by decide),
    ite_false, ite_true, Option.some.injEq, Prod.mk.injEq,
    show ((v.toNat : Int)) = v from Int.toNat_of_nonneg hv]
    simp
    omega
  · have hw' : (v % 1208925819614629174706176).toNat = (v + 1208925819614629174706176).toNat := by
      rw [hw, if_neg hv]
    simp only [decodeSlebAux, List.cons_append, List.nil_append, hw',
      UInt8.toNat_ofNat]
    rw [hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega), hchunk _ (by omega)]
    simp only [
    show ¬ (128 + (v + 1208925819614629174706176).toNat % 128 < 128) by omega,
    show ¬ (128 + ((v + 1208925819614629174706176).toNat / 128) % 128 < 128) by omega,
    show ¬ (128 + ((v + 1208925819614629174706176).toNat / 16384) % 128 < 128) by omega,
    show ¬ (128 + ((v + 1208925819614629174706176).toNat / 2097152) % 128 < 128) by omega,
    show ¬ (128 + ((v + 1208925819614629174706176).toNat / 268435456) % 128 < 128) by omega,
    show ¬ (128 + ((v + 1208925819614629174706176).toNat / 34359738368) % 128 < 128) by omega,
    show ¬ (128 + ((v + 1208925819614629174706176).toNat / 4398046511104) % 128 < 128) by omega,
    show ¬ (128 + ((v + 1208925819614629174706176).toNat / 562949953421312) % 128 < 128) by omega,
    show ¬ (128 + ((v + 1208925819614629174706176).toNat / 72057594037927936) % 128 < 128) by omega,
    show (((v + 1208925819614629174706176).toNat / 9223372036854775808) % 128 < 128) by exact Nat.mod_lt _ (by decide),
    show (((v + 1208925819614629174706176).toNat / 9223372036854775808) % 128 % 128 ≥ 64) by omega,
    (show ((2 : Int) ^ (0 + 7)) = 128 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7)) = 16384 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7 + 7)) = 2097152 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7 + 7 + 7)) = 268435456 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7 + 7 + 7 + 7)) = 34359738368 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7 + 7 + 7 + 7 + 7)) = 4398046511104 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7 + 7 + 7 + 7 + 7 + 7)) = 562949953421312 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7 + 7 + 7 + 7 + 7 + 7 + 7)) = 72057594037927936 by decide),
    (show ((2 : Int) ^ (0 + 7 + 7 + 7 + 7 + 7 + 7 + 7 + 7 + 7)) = 9223372036854775808 by decide),
    ite_false, ite_true, Option.some.injEq, Prod.mk.injEq,
    show (((v + 1208925819614629174706176).toNat : Int)) = v + 1208925819614629174706176 from Int.toNat_of_nonneg (by omega)]
    simp
    omega

/-! ## Instruction encoding -/

/-- `ofInt32` inverts the signed interpretation. -/
theorem ofInt32_s32 (v : BitVec 32) :
    BitVec.ofInt 32 (WVal.s32 v) = v := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_ofInt]
  unfold WVal.s32
  by_cases h : v.toNat < 2^31 <;> simp [h] <;> omega

/-- `ofInt64` inverts the signed interpretation. -/
theorem ofInt64_s64 (v : BitVec 64) :
    BitVec.ofInt 64 (WVal.s64 v) = v := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_ofInt]
  unfold WVal.s64
  by_cases h : v.toNat < 2^63 <;> simp [h] <;> omega

def valtyByte : WTy → UInt8
  | .i32 => 0x7F
  | .i64 => 0x7E
  | .v128 => 0x7B

/-- First index of `(p, r)` in `types` (0 if absent),
    by direct recursion. -/
def findTypeIdxAux : Nat → List (List WTy × List WTy) →
    List WTy → List WTy → Nat
  | _, [], _, _ => 0
  | n, t :: ts, p, r =>
      if decide (t = (p, r)) then n else findTypeIdxAux (n + 1) ts p r

def findTypeIdx (types : List (List WTy × List WTy))
    (p r : List WTy) : Nat :=
  findTypeIdxAux 0 types p r

theorem findTypeIdxAux_spec : ∀ (n : Nat)
    (ts : List (List WTy × List WTy)) (p r : List WTy),
    (p, r) ∈ ts →
    n ≤ findTypeIdxAux n ts p r ∧
    findTypeIdxAux n ts p r < n + ts.length ∧
    ts[findTypeIdxAux n ts p r - n]? = some (p, r) := by
  intro n ts
  induction ts generalizing n with
  | nil =>
      intro p r h
      simp at h
  | cons x xs ih =>
      intro p r h
      by_cases hx : x = (p, r)
      · subst hx
        have hf : findTypeIdxAux n ((p, r) :: xs) p r = n := by
          simp [findTypeIdxAux]
        refine ⟨by simp [hf], ?_, ?_⟩
        · rw [hf]
          simp only [List.length_cons]
          omega
        · simp [hf]
      · have htail : (p, r) ∈ xs := by
          cases List.mem_cons.mp h with
          | inl hh => exact absurd hh (Ne.symm hx)
          | inr ht => exact ht
        have hfind : findTypeIdxAux n (x :: xs) p r =
            findTypeIdxAux (n + 1) xs p r := by
          simp [findTypeIdxAux, hx]
        obtain ⟨hge, hlt, hget⟩ := ih (n + 1) p r htail
        refine ⟨?_, ?_, ?_⟩
        · rw [hfind]; omega
        · rw [hfind]
          simp only [List.length_cons] at *
          omega
        · rw [hfind]
          have hidx : findTypeIdxAux (n + 1) xs p r - n =
              (findTypeIdxAux (n + 1) xs p r - (n + 1)) + 1 := by omega
          rw [hidx, List.getElem?_cons_succ]
          exact hget

theorem findTypeIdx_spec (types : List (List WTy × List WTy))
    (p r : List WTy) (h : (p, r) ∈ types) :
    types[findTypeIdx types p r]? = some (p, r) ∧
      findTypeIdx types p r < types.length := by
  obtain ⟨h1, h2, h3⟩ := findTypeIdxAux_spec 0 types p r h
  simp only [Nat.zero_add, Nat.sub_zero] at h2 h3
  exact ⟨h3, h2⟩

/-- Encode a resolved blocktype: shorthand for empty and
    single-result forms, otherwise a type-index SLEB. -/
def encBlocktype (types : List (List WTy × List WTy))
    (p r : List WTy) : List UInt8 :=
  if p == [] && r == [] then [0x40]
  else if p == [] && r.length == 1 then [valtyByte (r.getD 0 .i32)]
  else encSleb5 ((findTypeIdx types p r : Nat) : Int)

/-- Encode one audit instruction (inverse of
    `decodeInstr1` on well-formed inputs). -/
def encInstr (types : List (List WTy × List WTy)) :
    AuditInstr → List UInt8
  | .unreachable => [0x00]
  | .nop => [0x01]
  | .block p r => 0x02 :: encBlocktype types p r
  | .loop p r => 0x03 :: encBlocktype types p r
  | .if_ p r => 0x04 :: encBlocktype types p r
  | .else_ => [0x05]
  | .end_ => [0x0B]
  | .br n => 0x0C :: encUleb n
  | .brIf n => 0x0D :: encUleb n
  | .brTable ts d =>
      0x0E :: encUleb ts.length ++ ts.flatMap encUleb ++ encUleb d
  | .return_ => [0x0F]
  | .call f => 0x10 :: encUleb f
  | .drop_ => [0x1A]
  | .select => [0x1B]
  | .localGet i => 0x20 :: encUleb i
  | .localSet i => 0x21 :: encUleb i
  | .localTee i => 0x22 :: encUleb i
  | .globalGet i => 0x23 :: encUleb i
  | .i32Const v => 0x41 :: encSleb5 (WVal.s32 v)
  | .i64Const v => 0x42 :: encSleb10 (WVal.s64 v)
  | .v128Const v =>
      0xFD :: encUleb 12 ++
        (List.range 16).map (fun i => WVal.leByte v.toNat i)
  | .i32Load a o => 0x28 :: encUleb a ++ encUleb o
  | .i32Load8u a o => 0x2D :: encUleb a ++ encUleb o
  | .i32Load16u a o => 0x2F :: encUleb a ++ encUleb o
  | .i64Load a o => 0x29 :: encUleb a ++ encUleb o
  | .i64Load8u a o => 0x31 :: encUleb a ++ encUleb o
  | .i64Load16u a o => 0x33 :: encUleb a ++ encUleb o
  | .i32Store a o => 0x36 :: encUleb a ++ encUleb o
  | .i32Store8 a o => 0x3A :: encUleb a ++ encUleb o
  | .i32Store16 a o => 0x3B :: encUleb a ++ encUleb o
  | .i64Store a o => 0x37 :: encUleb a ++ encUleb o
  | .i64Store8 a o => 0x3C :: encUleb a ++ encUleb o
  | .i64Store16 a o => 0x3D :: encUleb a ++ encUleb o
  | .v128Load a o => 0xFD :: encUleb 0 ++ encUleb a ++ encUleb o
  | .v128Store a o => 0xFD :: encUleb 11 ++ encUleb a ++ encUleb o
  | .memorySize => [0x3F, 0x00]
  | .i32Eqz => [0x45] | .i32Eq => [0x46] | .i32Ne => [0x47]
  | .i32LtS => [0x48] | .i32LtU => [0x49] | .i32GtS => [0x4A]
  | .i32GtU => [0x4B] | .i32LeS => [0x4C] | .i32LeU => [0x4D]
  | .i32GeS => [0x4E] | .i32GeU => [0x4F]
  | .i32Clz => [0x67] | .i32Ctz => [0x68] | .i32Popcnt => [0x69]
  | .i32Add => [0x6A] | .i32Sub => [0x6B] | .i32Mul => [0x6C]
  | .i32And => [0x71] | .i32Or => [0x72] | .i32Xor => [0x73]
  | .i32Shl => [0x74] | .i32ShrS => [0x75] | .i32ShrU => [0x76]
  | .i32Rotl => [0x77] | .i32Rotr => [0x78]
  | .i64Eqz => [0x50] | .i64Eq => [0x51] | .i64Ne => [0x52]
  | .i64LtS => [0x53] | .i64LtU => [0x54] | .i64GtS => [0x55]
  | .i64GtU => [0x56] | .i64LeS => [0x57] | .i64LeU => [0x58]
  | .i64GeS => [0x59] | .i64GeU => [0x5A]
  | .i64Clz => [0x79] | .i64Ctz => [0x7A] | .i64Popcnt => [0x7B]
  | .i64Add => [0x7C] | .i64Sub => [0x7D] | .i64Mul => [0x7E]
  | .i64And => [0x83] | .i64Or => [0x84] | .i64Xor => [0x85]
  | .i64Shl => [0x86] | .i64ShrS => [0x87] | .i64ShrU => [0x88]
  | .i64Rotl => [0x89] | .i64Rotr => [0x8A]
  | .v128Splat8 => 0xFD :: encUleb 15
  | .v128Splat16 => 0xFD :: encUleb 16
  | .v128Splat32 => 0xFD :: encUleb 17
  | .v128Splat64 => 0xFD :: encUleb 18
  | .v128Extract8s l => 0xFD :: encUleb 21 ++ [UInt8.ofNat l]
  | .v128Extract8u l => 0xFD :: encUleb 22 ++ [UInt8.ofNat l]
  | .v128Extract16s l => 0xFD :: encUleb 24 ++ [UInt8.ofNat l]
  | .v128Extract16u l => 0xFD :: encUleb 25 ++ [UInt8.ofNat l]
  | .v128Extract32 l => 0xFD :: encUleb 27 ++ [UInt8.ofNat l]
  | .v128Extract64 l => 0xFD :: encUleb 29 ++ [UInt8.ofNat l]
  | .v128Replace8 l => 0xFD :: encUleb 23 ++ [UInt8.ofNat l]
  | .v128Replace16 l => 0xFD :: encUleb 26 ++ [UInt8.ofNat l]
  | .v128Replace32 l => 0xFD :: encUleb 28 ++ [UInt8.ofNat l]
  | .v128Replace64 l => 0xFD :: encUleb 30 ++ [UInt8.ofNat l]
  | .v128Shuffle lanes => 0xFD :: encUleb 13 ++ lanes
  | .v128Swizzle => 0xFD :: encUleb 14
  | .v128And => 0xFD :: encUleb 78
  | .v128Andnot => 0xFD :: encUleb 79
  | .v128Or => 0xFD :: encUleb 80
  | .v128Xor => 0xFD :: encUleb 81
  | .v128Not => 0xFD :: encUleb 77
  | .v128Bitselect => 0xFD :: encUleb 82
  | .v128Add8 => 0xFD :: encUleb 110
  | .v128AddSat8s => 0xFD :: encUleb 111
  | .v128AddSat8u => 0xFD :: encUleb 112
  | .v128Sub8 => 0xFD :: encUleb 113
  | .v128SubSat8s => 0xFD :: encUleb 114
  | .v128SubSat8u => 0xFD :: encUleb 115
  | .v128Add16 => 0xFD :: encUleb 142
  | .v128AddSat16s => 0xFD :: encUleb 143
  | .v128AddSat16u => 0xFD :: encUleb 144
  | .v128Sub16 => 0xFD :: encUleb 145
  | .v128SubSat16s => 0xFD :: encUleb 146
  | .v128SubSat16u => 0xFD :: encUleb 147
  | .v128Mul16 => 0xFD :: encUleb 149
  | .v128Add32 => 0xFD :: encUleb 174
  | .v128Sub32 => 0xFD :: encUleb 175
  | .v128Mul32 => 0xFD :: encUleb 177
  | .v128Dot16 => 0xFD :: encUleb 186
  | .i64ExtendI32S => [0xAC]
  | .i32WrapI64 => [0xA7]

/-- Blocktype is encodable: empty/single-result shorthand
    or present in the module's type list. -/
def blocktypeOk (types : List (List WTy × List WTy))
    (p r : List WTy) : Bool :=
  (p == [] && r == []) || (p == [] && r.length == 1) ||
    types.any (fun t => decide (t = (p, r)))

/-- Per-instruction well-formedness for round-tripping:
    alignment bounds matching the decoder, u32-bounded
    immediates, lane bounds, shuffle lane bounds. -/
def instrOk (types : List (List WTy × List WTy)) :
    AuditInstr → Bool
  | .block p r => blocktypeOk types p r
  | .loop p r => blocktypeOk types p r
  | .if_ p r => blocktypeOk types p r
  | .i32Load a o => a ≤ 2 && o < 2^32
  | .i32Load8u a o => a ≤ 0 && o < 2^32
  | .i32Load16u a o => a ≤ 1 && o < 2^32
  | .i64Load a o => a ≤ 3 && o < 2^32
  | .i64Load8u a o => a ≤ 0 && o < 2^32
  | .i64Load16u a o => a ≤ 1 && o < 2^32
  | .i32Store a o => a ≤ 2 && o < 2^32
  | .i32Store8 a o => a ≤ 0 && o < 2^32
  | .i32Store16 a o => a ≤ 1 && o < 2^32
  | .i64Store a o => a ≤ 3 && o < 2^32
  | .i64Store8 a o => a ≤ 0 && o < 2^32
  | .i64Store16 a o => a ≤ 1 && o < 2^32
  | .v128Load a o => a ≤ 4 && o < 2^32
  | .v128Store a o => a ≤ 4 && o < 2^32
  | .br n => n < 2^32
  | .brIf n => n < 2^32
  | .brTable ts d =>
      ts.all (fun n => n < 2^32) && d < 2^32 &&
        ts.length < 2^32
  | .call f => f < 2^32
  | .localGet i => i < 2^32
  | .localSet i => i < 2^32
  | .localTee i => i < 2^32
  | .globalGet i => i < 2^32
  | .v128Extract8s l => l < 16
  | .v128Extract8u l => l < 16
  | .v128Extract16s l => l < 8
  | .v128Extract16u l => l < 8
  | .v128Extract32 l => l < 4
  | .v128Extract64 l => l < 2
  | .v128Replace8 l => l < 16
  | .v128Replace16 l => l < 8
  | .v128Replace32 l => l < 4
  | .v128Replace64 l => l < 2
  | .v128Shuffle lanes =>
      lanes.length == 16 && lanes.all (fun b => b.toNat < 32)
  | _ => true

/-- Label-index validity of one instruction at block depth `d`
    (mirrors the `brOk` check in `decodeInstrsAux`). -/
def labelOkInstr (d : Nat) (i : AuditInstr) : Bool :=
  match i with
  | .br n => decide (n < d)
  | .brIf n => decide (n < d)
  | .brTable ts df => ts.all (fun n => n < d) && decide (df < d)
  | _ => true

/-- End depth of an instruction sequence starting at depth `d`:
    block-like instructions nest, `end_` must close one, and
    label indices must be in range (via `labelOkInstr`). -/
def endDepth : Nat → List AuditInstr → Option Nat
  | d, [] => some d
  | d, i :: is =>
      if labelOkInstr d i then
        match i with
        | .block _ _ => endDepth (d + 1) is
        | .loop _ _ => endDepth (d + 1) is
        | .if_ _ _ => endDepth (d + 1) is
        | .end_ => if d = 0 then none else endDepth (d - 1) is
        | _ => endDepth d is
      else none

/-- A function body is label-valid iff it ends at depth 0
    starting from depth 0 (so the encoder's appended final
    `end` is consumed at depth 0). -/
def bodyLabelOk (is : List AuditInstr) : Bool :=
  match endDepth 0 is with
  | some 0 => true
  | _ => false

theorem bodyLabelOk_iff (is : List AuditInstr) :
    bodyLabelOk is = true ↔ endDepth 0 is = some 0 := by
  cases h : endDepth 0 is with
  | none => simp [bodyLabelOk, h]
  | some n =>
      cases n with
      | zero => simp [bodyLabelOk, h]
      | succ n => simp [bodyLabelOk, h]


/-! ## Section encoding -/

def encVec (items : List (List UInt8)) : List UInt8 :=
  encUleb items.length ++ items.flatten

def encSection (sid : Nat) (payload : List UInt8) : List UInt8 :=
  encUleb sid ++ encUleb payload.length ++ payload

def encTypes (ts : List (List WTy × List WTy)) : List UInt8 :=
  encVec (ts.map (fun t =>
    0x60 :: encUleb t.1.length ++ t.1.map valtyByte ++
      encUleb t.2.length ++ t.2.map valtyByte))

def encFuncs (idxs : List Nat) : List UInt8 :=
  encVec (idxs.map encUleb)

def encMemory (pages : Nat) : List UInt8 :=
  encUleb 1 ++ [0] ++ encUleb pages

def leBytes16 (v : BitVec 128) : List UInt8 :=
  (List.range 16).map (fun i => WVal.leByte v.toNat i)

def encGlobals (gs : List WVal) : List UInt8 :=
  encVec (gs.map (fun g =>
    match g with
    | .i32 v => [0x7F, 0x00, 0x41] ++ encSleb5 (WVal.s32 v) ++ [0x0B]
    | .i64 v => [0x7E, 0x00, 0x42] ++ encSleb10 (WVal.s64 v) ++ [0x0B]
    | .v128 v =>
        [0x7B, 0x00, 0xFD, 12] ++ leBytes16 v ++ [0x0B]))

def encExports (es : List (String × Nat)) : List UInt8 :=
  encVec (es.map (fun e =>
    encUleb e.1.toList.length ++
      e.1.toList.map (fun c : Char => UInt8.ofNat c.toNat) ++
      [0x00] ++ encUleb e.2))

def encLocals (ls : List WTy) : List UInt8 :=
  encUleb ls.length ++ ls.flatMap (fun t => [1, valtyByte t])

def encBody (types : List (List WTy × List WTy)) (locals : List WTy)
    (body : List AuditInstr) : List UInt8 :=
  let bs := encLocals locals ++ body.flatMap (encInstr types) ++ [0x0B]
  encUleb bs.length ++ bs

def encCode (types : List (List WTy × List WTy))
    (localsList : List (List WTy)) (bodies : List (List AuditInstr)) :
    List UInt8 :=
  encVec ((bodies.zip localsList).map
    (fun p => encBody types p.2 p.1))

def encData (segs : List (Nat × List UInt8)) : List UInt8 :=
  encVec (segs.map (fun s =>
    [0x00, 0x41] ++ encSleb5 (WVal.s32 (BitVec.ofNat 32 s.1)) ++
      [0x0B] ++ encUleb s.2.length ++ s.2))

/-- Export entry for linear memory 0 (`(export "memory" (memory 0))`),
    emitted whenever `memPages > 0` so Wasmtime hosts can inspect
    segments directly; `parseExportsAux` skips kind=2 exports so
    `decode_encode_audit` still round-trips identically. -/
def encMemExport : List UInt8 :=
  [6, 109, 101, 109, 111, 114, 121, 2, 0]

def encExportsFor (memPages : Nat) (es : List (String × Nat)) : List UInt8 :=
  if memPages == 0 then encExports es
  else
    encUleb (es.length + 1) ++ encMemExport ++
      (es.map (fun e =>
        encUleb e.1.toList.length ++
          e.1.toList.map (fun c : Char => UInt8.ofNat c.toNat) ++
          [0x00] ++ encUleb e.2)).flatten

/-- Encode an audit module to `.wasm` bytes (canonical
    section order; empty optional sections omitted). -/
def encodeWasm (m : AuditModule) : ByteArray :=
  ofBytesList
    ([0, 97, 115, 109, 1, 0, 0, 0] ++
     encSection 1 (encTypes m.types) ++
     encSection 3 (encFuncs m.funcTypeIdx) ++
     (if m.memPages == 0 then []
      else encSection 5 (encMemory m.memPages)) ++
     (if m.globals == [] then []
      else encSection 6 (encGlobals m.globals)) ++
     encSection 7 (encExportsFor m.memPages m.exports) ++
     encSection 10 (encCode m.types m.funcLocals m.funcBodies) ++
     (if m.dataSegs == [] then []
      else encSection 11 (encData m.dataSegs)))

/-- Decidable duplicate-free check on a list of strings (used for export names). -/
def listNoDup : List String → Bool
  | [] => true
  | x :: xs => !(xs.any (fun y => y == x)) && listNoDup xs

theorem listNoDup_iff_nodup : ∀ xs : List String, listNoDup xs = true ↔ xs.Nodup
  | [] => by simp [listNoDup]
  | x :: xs => by
      simp only [listNoDup, Bool.and_eq_true, Bool.not_eq_true', List.any_eq_false,
        beq_iff_eq, List.nodup_cons, listNoDup_iff_nodup xs]
      constructor
      · intro ⟨h1, h2⟩; exact ⟨fun hm => h1 x hm rfl, h2⟩
      · intro ⟨h1, h2⟩; exact ⟨fun y hy heq => h1 (heq ▸ hy), h2⟩

/-- Instruction-level index and memory-existence validity check. -/
def instrRefsOk (nFuncs nGlobals nLocals : Nat) (hasMem : Bool) : AuditInstr → Bool
  | .call f => decide (f < nFuncs)
  | .localGet i | .localSet i | .localTee i => decide (i < nLocals)
  | .globalGet i => decide (i < nGlobals)
  | .memorySize
  | .i32Load _ _ | .i64Load _ _ | .i32Load8u _ _ | .i32Load16u _ _
  | .i64Load8u _ _ | .i64Load16u _ _ | .v128Load _ _
  | .i32Store _ _ | .i32Store8 _ _ | .i32Store16 _ _
  | .i64Store _ _ | .i64Store8 _ _ | .i64Store16 _ _ | .v128Store _ _ => hasMem
  | _ => true

/-- Structured `else` placement check: `else` may appear at most once and only
    directly inside an open `if` block (never at top level, inside `block`/`loop`,
    or duplicated). -/
def elseOkAux : List Bool → List AuditInstr → Bool
  | st, [] => st.isEmpty
  | st, .block _ _ :: rest => elseOkAux (false :: st) rest
  | st, .loop _ _ :: rest => elseOkAux (false :: st) rest
  | st, .if_ _ _ :: rest => elseOkAux (true :: st) rest
  | true :: st, .else_ :: rest => elseOkAux (false :: st) rest
  | _, .else_ :: _ => false
  | _ :: st, .end_ :: rest => elseOkAux st rest
  | [], .end_ :: _ => false
  | st, _ :: rest => elseOkAux st rest

def bodyElseOk (body : List AuditInstr) : Bool := elseOkAux [] body

/-- The determinism / opcode-subset binary audit: acceptance by `decodeAuditWasm`.
    Note: `decodeAuditWasm` checks opcode-subset safety and structural section
    order (skipping kind=2 memory exports and passive/custom sections); structural
    validity (UTF-8 unique export names, `"memory"` reservation, data-segment
    bounds, local/func/global/memory indices, label depth) is enforced by
    `wellFormedAudit`, and dynamic stack/type safety for compiled `.Wrela`
    modules is established by `compileDev_sound*`. -/
def passesBinaryAudit (bs : ByteArray) : Bool :=
  (decodeAuditWasm bs).isSome

/-- Well-formedness for the encode/decode round trip and Wasm structural
    validity: reference validity, decoder size caps, strict ASCII (valid UTF-8)
    unique export names with `"memory"` reserved when `memPages > 0`, active
    data segments requiring memory 0 and staying within `memPages * 65536`,
    valid local/func/global/memory instruction references, per-instruction
    encodability, label-depth validity of bodies, and encoded section sizes
    below `2^32`. -/
def wellFormedAudit (m : AuditModule) : Bool :=
  m.types.length ≤ 100000 &&
  m.types.all (fun t => t.1.length ≤ 100000 && t.2.length ≤ 100000) &&
  m.funcTypeIdx.length == m.funcBodies.length &&
  m.funcLocals.length == m.funcBodies.length &&
  m.funcTypeIdx.all (fun i => i < m.types.length) &&
  m.funcLocals.all (fun ls => ls.length ≤ 50000) &&
  m.funcBodies.length ≤ 100000 &&
  m.funcBodies.all (fun b => b.length ≤ 4000000) &&
  m.memPages ≤ 65536 &&
  m.globals.length < 2^32 &&
  m.exports.length + 1 < 2^32 &&
  m.dataSegs.length < 2^32 &&
  m.exports.all (fun e => e.2 < m.funcTypeIdx.length) &&
  m.exports.all (fun e => e.1.toList.all (fun c => c.toNat < 128)) &&
  listNoDup (m.exports.map Prod.fst) &&
  (m.memPages == 0 || m.exports.all (fun e => !(e.1 == "memory"))) &&
  m.funcBodies.all (fun body => body.all (instrOk m.types)) &&
  m.funcBodies.all bodyLabelOk &&
  m.funcBodies.all bodyElseOk &&
  (List.range m.funcBodies.length).all (fun i =>
    match m.funcTypeIdx[i]?, m.funcLocals[i]?, m.funcBodies[i]? with
    | some ti, some ls, some body =>
        match m.types[ti]? with
        | some (ps, _) =>
            body.all (instrRefsOk m.funcBodies.length m.globals.length
              (ps.length + ls.length) (decide (m.memPages > 0)))
        | none => false
    | _, _, _ => false) &&
  (decide (m.memPages > 0) || m.dataSegs.isEmpty) &&
  m.dataSegs.all (fun s => s.1 < 2^32 && s.2.length ≤ 268435456 && s.1 + s.2.length ≤ m.memPages * 65536) &&
  (encTypes m.types).length < 2^32 &&
  (encFuncs m.funcTypeIdx).length < 2^32 &&
  (encGlobals m.globals).length < 2^32 &&
  (encExportsFor m.memPages m.exports).length < 2^32 &&
  (encCode m.types m.funcLocals m.funcBodies).length < 2^32 &&
  (encData m.dataSegs).length < 2^32

/-! ## Decoder inverse lemmas -/

theorem uleb32_encUleb (n : Nat) (hn : n < 4294967296) (rest : List UInt8) :
    uleb32 (encUleb n ++ rest) = some (n, rest) := by
  unfold uleb32
  rw [decodeUleb_encUleb n hn rest]
  simp [hn]

theorem s32_range (v : BitVec 32) :
    -(2^31 : Int) ≤ WVal.s32 v ∧ WVal.s32 v < 2^31 := by
  unfold WVal.s32
  by_cases h : v.toNat < 2^31 <;> simp [h] <;>
    have hb := v.isLt <;> omega

theorem s64_range (v : BitVec 64) :
    -(2^63 : Int) ≤ WVal.s64 v ∧ WVal.s64 v < 2^63 := by
  unfold WVal.s64
  by_cases h : v.toNat < 2^63 <;> simp [h] <;>
    have hb := v.isLt <;> omega

theorem decodeSleb_encSleb5_s32 (v : BitVec 32) (rest : List UInt8) :
    decodeSleb 5 (encSleb5 (WVal.s32 v) ++ rest) =
      some (WVal.s32 v, rest) :=
  decodeSleb_encSleb5 _ rest (s32_range v).1 (s32_range v).2

theorem decodeSleb_encSleb10_s64 (v : BitVec 64) (rest : List UInt8) :
    decodeSleb 10 (encSleb10 (WVal.s64 v) ++ rest) =
      some (WVal.s64 v, rest) :=
  decodeSleb_encSleb10 _ rest (s64_range v).1 (s64_range v).2

theorem hchunkU8 (n : Nat) (hn : n < 256) :
    (UInt8.ofNat n).toNat = n := by
  show n % 256 = n
  exact Nat.mod_eq_of_lt hn

theorem decodeLE_append_singleton : ∀ (l : List Nat) (x : Nat),
    decodeLE (l ++ [x]) = decodeLE l + x * 256 ^ l.length := by
  intro l
  induction l with
  | nil =>
      intro x
      simp [decodeLE]
  | cons a l ih =>
      intro x
      simp only [List.cons_append, decodeLE, List.length_cons, ih]
      rw [Nat.pow_succ]
      have h : x * (256 ^ l.length * 256) =
          256 * (x * 256 ^ l.length) := by
        rw [Nat.mul_comm (256 ^ l.length) 256, ← Nat.mul_assoc,
          Nat.mul_comm x 256, Nat.mul_assoc]
      rw [h]
      omega

theorem readLE_succ (bs : List UInt8) (len : Nat) :
    WVal.readLE bs 0 (len + 1) =
      WVal.readLE bs 0 len + (bs.getD len 0).toNat * 2 ^ (8 * len) := by
  unfold WVal.readLE
  rw [List.range_succ, List.foldl_append]
  simp only [List.foldl_cons, List.foldl_nil, Nat.zero_add]

theorem readLE_eq_decodeLE : ∀ (len : Nat) (bs : List UInt8),
    len ≤ bs.length →
    WVal.readLE bs 0 len = decodeLE ((bs.take len).map UInt8.toNat) := by
  intro len
  induction len with
  | zero =>
      intro bs _
      simp [WVal.readLE, decodeLE]
  | succ len ih =>
      intro bs hlen
      have hlt : len < bs.length := by omega
      rw [readLE_succ, ih bs (by omega)]
      have htake : bs.take (len + 1) =
          bs.take len ++ [bs[len]'hlt] := by
        rw [List.take_succ, List.getElem?_eq_getElem hlt]
        simp
        try omega
      rw [htake]
      simp only [List.map_append, List.map_cons, List.map_nil,
        decodeLE_append_singleton]
      have hlen2 : ((bs.take len).map UInt8.toNat).length = len := by
        rw [List.length_map, List.length_take, Nat.min_eq_left (by omega)]
      rw [hlen2]
      have hget : bs.getD len 0 = bs[len]'hlt := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hlt]
        simp
      rw [hget]
      have hpow : (256 : Nat) ^ len = 2 ^ (8 * len) := by
        have h256 : (256 : Nat) = 2 ^ 8 := by decide
        rw [h256, ← Nat.pow_mul]
      rw [hpow]

theorem map_range_succ_cons : ∀ (k : Nat) (g : Nat → Nat),
    (List.range (k + 1)).map g =
      g 0 :: (List.range k).map (fun i => g (i + 1)) := by
  intro k
  induction k with
  | zero =>
      intro g
      rfl
  | succ k ih =>
      intro g
      rw [List.range_succ, List.map_append, ih]
      simp [List.range_succ]

theorem encodeLE_eq_map_range : ∀ (k m : Nat),
    encodeLE k m = (List.range k).map (fun i => (m / 256 ^ i) % 256) := by
  intro k
  induction k with
  | zero =>
      intro m
      rfl
  | succ k ih =>
      intro m
      show (m % 256) :: encodeLE k (m / 256) = _
      rw [ih, map_range_succ_cons]
      congr 1
      · simp
      · congr 1
        funext i
        show ((m / 256) / 256 ^ i) % 256 = (m / 256 ^ (i + 1)) % 256
        rw [Nat.div_div_eq_div_mul, Nat.pow_succ, Nat.mul_comm (256 : Nat) (256 ^ i)]

theorem map_leBytes16_encodeLE (v : BitVec 128) :
    (leBytes16 v).map UInt8.toNat = encodeLE 16 v.toNat := by
  unfold leBytes16
  have hpow : ∀ i : Nat, (256 : Nat) ^ i = 2 ^ (8 * i) := by
    intro i
    show ((2 ^ 8 : Nat)) ^ i = 2 ^ (8 * i)
    exact (Nat.pow_mul 2 8 i).symm
  rw [List.map_map, encodeLE_eq_map_range]
  congr 1
  funext i
  simp only [Function.comp_apply]
  unfold WVal.leByte
  show (UInt8.ofNat (v.toNat / 2 ^ (8 * i))).toNat =
    (v.toNat / 256 ^ i) % 256
  rw [hpow i]
  rfl

theorem readLE_leBytes16 (v : BitVec 128) :
    WVal.readLE (leBytes16 v) 0 16 = v.toNat := by
  have hb := v.isLt
  have hlen : (leBytes16 v).length = 16 := by
    simp [leBytes16]
  rw [readLE_eq_decodeLE 16 _ (by omega)]
  have htake : (leBytes16 v).take 16 = leBytes16 v :=
    List.take_of_length_le (by omega)
  rw [htake, map_leBytes16_encodeLE, decodeLE_encodeLE]
  exact Nat.mod_eq_of_lt (by
    have h256 : (256 : Nat) ^ 16 = 2 ^ 128 := by decide
    omega)

theorem readLE_leBytes16_append (v : BitVec 128) (rest : List UInt8) :
    WVal.readLE (leBytes16 v ++ rest) 0 16 = v.toNat := by
  have hb := v.isLt
  have hlen16 : (leBytes16 v).length = 16 := by
    simp [leBytes16]
  rw [readLE_eq_decodeLE 16 _ (by
    rw [List.length_append, hlen16]; omega)]
  have htake : (leBytes16 v ++ rest).take 16 = leBytes16 v := by
    rw [← hlen16]
    exact List.take_left
  rw [htake, map_leBytes16_encodeLE, decodeLE_encodeLE]
  exact Nat.mod_eq_of_lt (by
    have h256 : (256 : Nat) ^ 16 = 2 ^ 128 := by decide
    omega)

theorem decodeBlocktype_encBlocktype
    (types : List (List WTy × List WTy)) (p r : List WTy)
    (h : blocktypeOk types p r = true) (rest : List UInt8)
    (hlen : types.length ≤ 100000) :
    decodeBlocktype types (encBlocktype types p r ++ rest) =
      some ((p, r), rest) := by
  by_cases h1 : p == [] && r == []
  · have hp : p = [] :=
      beq_iff_eq.mp (Bool.and_eq_true_iff.mp h1).1
    have hr : r = [] :=
      beq_iff_eq.mp (Bool.and_eq_true_iff.mp h1).2
    subst hp
    subst hr
    simp [encBlocktype, h1, decodeBlocktype, decodeSleb, decodeSlebAux]
  · by_cases h2 : p == [] && r.length == 1
    · have hp : p = [] :=
        beq_iff_eq.mp (Bool.and_eq_true_iff.mp h2).1
      have hrlen : r.length = 1 :=
        beq_iff_eq.mp (Bool.and_eq_true_iff.mp h2).2
      subst hp
      cases r with
      | nil => simp at hrlen
      | cons t rrest =>
          cases rrest with
          | nil =>
              simp only [encBlocktype, List.length_cons, List.length_nil,
                h1, h2, Bool.and_eq_true, beq_iff_eq, if_true, if_false,
                List.cons_append, List.nil_append]
              cases t <;>
                simp [decodeBlocktype, decodeSleb, decodeSlebAux,
                  valtyByte]
          | cons a rrest =>
              simp at hrlen
    · have hmem : (p, r) ∈ types := by
        have h' : ((p == [] && r == []) ||
            (p == [] && r.length == 1) ||
            types.any (fun t => decide (t = (p, r)))) = true := h
        simp only [h1, h2, Bool.false_or, Bool.or_false] at h'
        obtain ⟨t, htmem, ht⟩ := List.any_eq_true.mp h'
        have hteq : t = (p, r) := of_decide_eq_true ht
        rwa [hteq] at htmem
      obtain ⟨hget, hidxlt⟩ := findTypeIdx_spec types p r hmem
      have henc : encBlocktype types p r =
          encSleb5 ((findTypeIdx types p r : Nat) : Int) := by
        unfold encBlocktype
        rw [if_neg (by simpa using h1), if_neg (by simpa using h2)]
      rw [henc]
      have hdec : decodeSleb 5
          (encSleb5 (((findTypeIdx types p r : Nat) : Int)) ++ rest) =
          some ((((findTypeIdx types p r : Nat) : Int)), rest) :=
        decodeSleb_encSleb5 (((findTypeIdx types p r : Nat) : Int)) rest
          (by omega) (by omega)
      unfold decodeBlocktype
      rw [hdec]
      simp only [show ¬ (((findTypeIdx types p r : Nat) : Int) =
          -64) by omega,
        show ¬ (((findTypeIdx types p r : Nat) : Int) =
          -1) by omega,
        show ¬ (((findTypeIdx types p r : Nat) : Int) =
          -2) by omega,
        show ¬ (((findTypeIdx types p r : Nat) : Int) =
          -5) by omega,
        show (0 : Int) ≤ ((findTypeIdx types p r : Nat) : Int) ∧
          ((findTypeIdx types p r : Nat) : Int) < 2^31 by omega,
        ite_false, ite_true]
      have htoNat : (((findTypeIdx types p r : Nat) : Int)).toNat =
          findTypeIdx types p r := by omega
      rw [if_pos ⟨trivial, trivial⟩, htoNat, hget]


theorem encUleb_append_ne_nil (m : Nat) (r : List UInt8) :
    encUleb m ++ r ≠ [] := by
  have h1 : encUleb m ≠ [] := by
    unfold encUleb encUlebAux
    by_cases h : m < 128 <;> simp [h]
  intro hcon
  cases henc : encUleb m with
  | nil => exact h1 henc
  | cons b t =>
      rw [henc] at hcon
      simp at hcon

theorem decodeIdxVecAux_succ_of_uleb (fuel : Nat) (bs : List UInt8)
    (hbs : bs ≠ []) (n : Nat) (r : List UInt8)
    (h : uleb32 bs = some (n, r)) (xs : List Nat) (r' : List UInt8)
    (h2 : decodeIdxVecAux fuel r = some (xs, r')) :
    decodeIdxVecAux (fuel + 1) bs = some (n :: xs, r') := by
  cases bs with
  | nil => exact absurd rfl hbs
  | cons b r'' =>
      have hstep : decodeIdxVecAux (fuel + 1) (b :: r'') =
          match uleb32 (b :: r'') with
          | some (n, r1) =>
              match decodeIdxVecAux fuel r1 with
              | some (xs, r') => some (n :: xs, r')
              | none => none
          | none => none := rfl
      simp only [hstep, h, h2]

theorem decodeIdxVecAux_encUleb (d : Nat) (hd : d < 4294967296) :
    ∀ (l : List Nat) (rest : List UInt8),
      (∀ n ∈ l, n < 4294967296) →
      decodeIdxVecAux (l.length + 1)
          (l.flatMap encUleb ++ (encUleb d ++ rest)) =
        some (l ++ [d], rest) := by
  intro l
  induction l with
  | nil =>
      intro rest _
      show decodeIdxVecAux (0 + 1) (encUleb d ++ rest) = some ([d], rest)
      exact decodeIdxVecAux_succ_of_uleb 0 _ (encUleb_append_ne_nil d rest)
        d rest (uleb32_encUleb d hd rest) [] rest rfl
  | cons n l ih =>
      intro rest hl
      have hn : n < 4294967296 := hl n List.mem_cons_self
      have hl' : ∀ x ∈ l, x < 4294967296 :=
        fun x hx => hl x (List.mem_cons_of_mem n hx)
      simp only [List.length_cons, List.flatMap_cons, List.append_assoc]
      exact decodeIdxVecAux_succ_of_uleb (l.length + 1) _
        (encUleb_append_ne_nil n _) n _ (uleb32_encUleb n hn _) (l ++ [d]) rest
        (ih rest hl')

theorem encUleb_length_pos (n : Nat) : 0 < (encUleb n).length := by
  unfold encUleb encUlebAux
  by_cases h : n < 128 <;> simp [h]

theorem length_flatMap_encUleb_ge :
    ∀ (l : List Nat), l.length ≤ (l.flatMap encUleb).length := by
  intro l
  induction l with
  | nil => simp
  | cons n l ih =>
      simp only [List.flatMap_cons, List.length_append, List.length_cons]
      have h1 := encUleb_length_pos n
      omega

theorem brTable_length_guard (l : List Nat) (d : Nat) (rest : List UInt8) :
    l.length + 1 ≤ (l.flatMap encUleb ++ (encUleb d ++ rest)).length := by
  simp only [List.length_append]
  have h1 := length_flatMap_encUleb_ge l
  have h2 := encUleb_length_pos d
  omega

theorem uleb32_encUleb_le (n b : Nat) (hn : n ≤ b) (hb : b < 4294967296)
    (rest : List UInt8) :
    uleb32 (encUleb n ++ rest) = some (n, rest) :=
  uleb32_encUleb n (by omega) rest

theorem uleb32_encUleb_lt (n b : Nat) (hn : n < b) (hb : b ≤ 4294967296)
    (rest : List UInt8) :
    uleb32 (encUleb n ++ rest) = some (n, rest) :=
  uleb32_encUleb n (by omega) rest

theorem length_le_sum_encUleb_lengths (l : List Nat) :
    l.length ≤ (l.map (fun a => (encUleb a).length)).sum := by
  induction l with
  | nil => simp
  | cons n l ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons]
      have h1 := encUleb_length_pos n
      omega

theorem brTable_length_guard' (l : List Nat) (d : Nat) (rest : List UInt8) :
    l.length + 1 ≤ (l.map (fun a => (encUleb a).length)).sum +
      ((encUleb d).length + rest.length) := by
  have h1 := length_le_sum_encUleb_lengths l
  have h2 := encUleb_length_pos d
  omega

theorem readLE_map_leByte_append (v : BitVec 128) (rest : List UInt8) :
    WVal.readLE ((List.range 16).map (fun i => WVal.leByte v.toNat i) ++ rest)
        0 16 =
      v.toNat := by
  have h : (List.range 16).map (fun i => WVal.leByte v.toNat i) =
      leBytes16 v := rfl
  rw [h]
  exact readLE_leBytes16_append v rest


set_option maxRecDepth 8192 in
set_option maxHeartbeats 6400000 in
theorem decodeInstr1_encInstr
    (types : List (List WTy × List WTy))
    (hlen : types.length ≤ 100000) :
    ∀ (instr : AuditInstr) (rest : List UInt8),
      instrOk types instr = true →
      decodeInstr1 types (encInstr types instr ++ rest) =
        some (instr, rest) := by
  intro instr
  cases instr <;> intro rest hok <;>
    simp only [instrOk] at hok <;>
    simp [encInstr, decodeInstr1, decodeV128Instr,
      decodeMemarg, hchunkU8, uleb32_encUleb,
      decodeSleb_encSleb5_s32, decodeSleb_encSleb10_s64,
      ofInt32_s32, ofInt64_s64, readLE_leBytes16, readLE_leBytes16_append,
      (decodeBlocktype_encBlocktype (types := types) (hlen := hlen)), hok] <;>
    (try simp only [Bool.and_eq_true, List.all_eq_true,
        decide_eq_true_eq] at hok) <;>
      (try rw [uleb32_encUleb _ hok]) <;>
      (try rw [uleb32_encUleb _ (of_decide_eq_true hok)]) <;>
      (try rw [uleb32_encUleb _ hok.2]) <;>
      (try rw [uleb32_encUleb_le _ _ hok.1 (by decide)]) <;>
      (try rw [uleb32_encUleb 0 (by decide)]) <;>
      (try simp only [uleb32_encUleb _ hok.2]) <;>
      (try exact ⟨(s32_range _).1, (s32_range _).2⟩) <;>
      (try exact ⟨(s64_range _).1, (s64_range _).2⟩) <;>
      (try simp [brTable_length_guard', List.reverse_append,
        List.reverse_reverse, readLE_map_leByte_append, hok]) <;>
      (try rw [decodeIdxVecAux_encUleb _ hok.1.2 _ _ hok.1.1]) <;>
      (try simp [List.reverse_append, List.reverse_reverse, hok]) <;>
      (try simp_all [instrOk]) <;> (try omega)



theorem encUlebAux_length_le : ∀ (fuel n : Nat),
    (encUlebAux fuel n).length ≤ fuel := by
  intro fuel
  induction fuel with
  | zero => intro n; simp [encUlebAux]
  | succ fuel ih =>
      intro n
      unfold encUlebAux
      by_cases h : n < 128 <;> simp [h]
      have h2 := ih (n / 128)
      simp
      omega

theorem encUleb_length_le (n : Nat) : (encUleb n).length ≤ 5 :=
  encUlebAux_length_le 5 n

theorem length_flatten_map_ge {α : Type} (f : α → List UInt8)
    (hf : ∀ a, 0 < (f a).length) :
    ∀ (l : List α), l.length ≤ (l.map f).flatten.length := by
  intro l
  induction l with
  | nil => simp
  | cons a l ih =>
      simp only [List.map_cons, List.flatten_cons, List.length_append,
        List.length_cons]
      have h1 := hf a
      omega

theorem length_flatMap_ge {α : Type} (f : α → List UInt8)
    (hf : ∀ a, 0 < (f a).length) :
    ∀ (l : List α), l.length ≤ (l.flatMap f).length := by
  intro l
  induction l with
  | nil => simp
  | cons a l ih =>
      simp only [List.flatMap_cons, List.length_append, List.length_cons]
      have h1 := hf a
      omega

theorem mem_length_le_flatten_length :
    ∀ (l : List (List UInt8)) (x : List UInt8), x ∈ l →
      x.length ≤ l.flatten.length := by
  intro l
  induction l with
  | nil => intro x hx; simp at hx
  | cons y l ih =>
      intro x hx
      simp only [List.flatten_cons, List.length_append]
      cases List.mem_cons.mp hx with
      | inl h =>
          rw [h]
          omega
      | inr hx' =>
          have h1 := ih x hx'
          omega

theorem encSection_length_pos (sid : Nat) (p : List UInt8) :
    0 < (encSection sid p).length := by
  unfold encSection
  simp only [List.length_append]
  have h1 := encUleb_length_pos sid
  omega

theorem encInstr_length_pos (types : List (List WTy × List WTy))
    (i : AuditInstr) : 0 < (encInstr types i).length := by
  cases i <;> simp [encInstr]

theorem encInstr_append_ne_nil (types : List (List WTy × List WTy))
    (i : AuditInstr) (r : List UInt8) :
    encInstr types i ++ r ≠ [] := by
  have h := encInstr_length_pos types i
  intro hcon
  have hlen := congrArg List.length hcon
  simp only [List.length_append, List.length_nil] at hlen
  omega

/-- Depth after one instruction (mirrors `decodeInstrsAux`). -/
def depthAfter (d : Nat) (i : AuditInstr) : Nat :=
  match i with
  | .block _ _ => d + 1
  | .loop _ _ => d + 1
  | .if_ _ _ => d + 1
  | .end_ => d - 1
  | _ => d

theorem endDepth_cons_iff (d : Nat) (i : AuditInstr) (is : List AuditInstr) :
    endDepth d (i :: is) = some 0 ↔
      labelOkInstr d i = true ∧ endDepth (depthAfter d i) is = some 0 ∧
        (i = AuditInstr.end_ → d ≠ 0) := by
  simp only [endDepth]
  cases i <;> by_cases hd : d = 0 <;> simp [depthAfter, labelOkInstr, hd]

theorem decodeInstrsAux_succ_cons (types : List (List WTy × List WTy))
    (fuel depth : Nat) (b : UInt8) (r : List UInt8) :
    decodeInstrsAux types (fuel + 1) depth (b :: r) =
      match decodeInstr1 types (b :: r) with
      | none => none
      | some (.end_, r) =>
          if depth = 0 then some ([], r)
          else
            match decodeInstrsAux types fuel (depth - 1) r with
            | some (rest, r') => some (.end_ :: rest, r')
            | none => none
      | some h =>
          let depth' :=
            match h.1 with
            | .block _ _ => depth + 1
            | .loop _ _ => depth + 1
            | .if_ _ _ => depth + 1
            | _ => depth
          let brOk :=
            match h.1 with
            | .br n => decide (n < depth)
            | .brIf n => decide (n < depth)
            | .brTable ts d =>
                ts.all (fun n => n < depth) && decide (d < depth)
            | _ => true
          if brOk then
              match decodeInstrsAux types fuel depth' h.2 with
            | some (rest, r') => some (h.1 :: rest, r')
            | none => none
          else none := rfl


theorem decodeInstrsAux_enc_cons (types : List (List WTy × List WTy))
    (hlen : types.length ≤ 100000) (fuel d : Nat) (i : AuditInstr)
    (is : List AuditInstr) (rest : List UInt8)
    (hi : instrOk types i = true)
    (hlab : labelOkInstr d i = true)
    (hend : i = AuditInstr.end_ → d ≠ 0)
    (ih : decodeInstrsAux types fuel (depthAfter d i)
        (is.flatMap (encInstr types) ++ [0x0B] ++ rest) = some (is, rest)) :
    decodeInstrsAux types (fuel + 1) d
        (encInstr types i ++
          (is.flatMap (encInstr types) ++ [0x0B] ++ rest)) =
      some (i :: is, rest) := by
  obtain ⟨b, t, ht⟩ := List.exists_cons_of_ne_nil
    (encInstr_append_ne_nil types i _)
  rw [ht, decodeInstrsAux_succ_cons, ← ht,
    decodeInstr1_encInstr types hlen i _ hi]
  cases i <;> simp only [depthAfter] at ih <;>
    (first
      | (simp only [if_neg (hend rfl)]; rw [ih])
      | (simp only [labelOkInstr] at hlab; dsimp only; rw [ih, if_pos hlab])
      | (dsimp only; rw [ih])) <;>
    rfl

theorem decodeInstrsAux_encInstrs (types : List (List WTy × List WTy))
    (hlen : types.length ≤ 100000) :
    ∀ (fuel d : Nat) (body : List AuditInstr) (rest : List UInt8),
      body.length < fuel →
      endDepth d body = some 0 →
      (∀ i ∈ body, instrOk types i = true) →
      decodeInstrsAux types fuel d
          (body.flatMap (encInstr types) ++ [0x0B] ++ rest) =
        some (body, rest) := by
  intro fuel d body
  induction body generalizing fuel d with
  | nil =>
      intro rest hfuel hdepth _
      have hd : d = 0 := Option.some.inj hdepth
      subst hd
      cases fuel with
      | zero => simp at hfuel
      | succ fuel =>
          show decodeInstrsAux types (fuel + 1) 0 (0x0B :: rest) =
            some ([], rest)
          rw [decodeInstrsAux_succ_cons]
          have h1 : decodeInstr1 types (0x0B :: rest) =
              some (AuditInstr.end_, rest) := by
            have hh := decodeInstr1_encInstr types hlen AuditInstr.end_
              rest (by simp [instrOk])
            simpa [encInstr] using hh
          simp [h1]
  | cons i is ih =>
      intro rest hfuel hdepth hok
      obtain ⟨hlab, hdepth', hend⟩ := (endDepth_cons_iff d i is).mp hdepth
      have hi : instrOk types i = true := hok i List.mem_cons_self
      have hok' : ∀ x ∈ is, instrOk types x = true :=
        fun x hx => hok x (List.mem_cons_of_mem i hx)
      cases fuel with
      | zero => simp at hfuel
      | succ fuel =>
          have hlen' : is.length < fuel := by
            simp only [List.length_cons] at hfuel
            omega
          have hbs : (i :: is).flatMap (encInstr types) ++ [0x0B] ++ rest =
              encInstr types i ++
                (is.flatMap (encInstr types) ++ [0x0B] ++ rest) := by
            simp [List.flatMap_cons, List.append_assoc]
          rw [hbs]
          exact decodeInstrsAux_enc_cons types hlen fuel d i is rest hi
            hlab hend (ih fuel (depthAfter d i) rest hlen' hdepth' hok')

theorem decodeInstrs_enc (types : List (List WTy × List WTy))
    (hlen : types.length ≤ 100000) (body : List AuditInstr)
    (rest : List UInt8) (hlabel : bodyLabelOk body = true)
    (hok : ∀ i ∈ body, instrOk types i = true) :
    decodeInstrs types (body.flatMap (encInstr types) ++ [0x0B] ++ rest) =
      some (body, rest) := by
  have hdepth : endDepth 0 body = some 0 := (bodyLabelOk_iff body).mp hlabel
  unfold decodeInstrs
  apply decodeInstrsAux_encInstrs types hlen _ 0 body rest _ hdepth hok
  simp only [List.length_append, List.length_cons, List.length_nil]
  have h1 := length_flatMap_ge (encInstr types)
    (fun a => encInstr_length_pos types a) body
  omega


theorem readValty_valtyByte (t : WTy) (r : List UInt8) :
    readValty (valtyByte t :: r) = some (t, r) := by
  cases t <;> rfl

theorem decodeValtyVecAux_succ_cons (fuel : Nat) (b : UInt8)
    (r : List UInt8) :
    decodeValtyVecAux (fuel + 1) (b :: r) =
      let t : Option WTy :=
        if b.toNat = 0x7F then some .i32
        else if b.toNat = 0x7E then some .i64
        else if b.toNat = 0x7B then some .v128
        else none
      match t, decodeValtyVecAux fuel r with
      | some x, some (rest, r') => some (x :: rest, r')
      | _, _ => none := rfl

theorem decodeValtyVecAux_enc : ∀ (l : List WTy) (rest : List UInt8),
    decodeValtyVecAux l.length (l.map valtyByte ++ rest) = some (l, rest) := by
  intro l
  induction l with
  | nil => intro rest; rfl
  | cons t l ih =>
      intro rest
      have happ : (t :: l).map valtyByte ++ rest =
          valtyByte t :: (l.map valtyByte ++ rest) := by simp
      show decodeValtyVecAux (l.length + 1)
          ((t :: l).map valtyByte ++ rest) = some (t :: l, rest)
      rw [happ, decodeValtyVecAux_succ_cons, ih rest]
      cases t <;> rfl

theorem decodeValtyVec_enc (l : List WTy) (rest : List UInt8)
    (hlen : l.length < 4294967296) :
    decodeValtyVec (encUleb l.length ++ (l.map valtyByte ++ rest)) =
      some (l, rest) := by
  unfold decodeValtyVec
  simp only [uleb32_encUleb l.length hlen, List.length_append, List.length_map,
    show ∀ (a b : Nat), a ≤ a + b from fun a b => Nat.le_add_right a b,
    decodeValtyVecAux_enc, if_true]

theorem parseTypesAux_succ_cons (fuel : Nat) (b : UInt8) (r : List UInt8) :
    parseTypesAux (fuel + 1) (b :: r) =
      if b.toNat = 0x60 then
        match decodeValtyVec r with
        | some (ps, r1) =>
            match decodeValtyVec r1 with
            | some (qs, r2) =>
                match parseTypesAux fuel r2 with
                | some (rest, r3) => some ((ps, qs) :: rest, r3)
                | none => none
            | none => none
        | none => none
      else none := rfl

theorem parseTypesAux_enc (types : List (List WTy × List WTy)) :
    ∀ (rest : List UInt8),
      (∀ t ∈ types, t.1.length < 4294967296 ∧ t.2.length < 4294967296) →
      parseTypesAux types.length
          ((types.map (fun t =>
            0x60 :: encUleb t.1.length ++ t.1.map valtyByte ++
              encUleb t.2.length ++ t.2.map valtyByte)).flatten ++ rest) =
        some (types, rest) := by
  induction types with
  | nil => intro rest _; rfl
  | cons t types ih =>
      intro rest hpar
      have ht1 : t.1.length < 4294967296 := (hpar t List.mem_cons_self).1
      have ht2 : t.2.length < 4294967296 := (hpar t List.mem_cons_self).2
      have hpar' : ∀ x ∈ types,
          x.1.length < 4294967296 ∧ x.2.length < 4294967296 :=
        fun x hx => hpar x (List.mem_cons_of_mem t hx)
      have happ : ((0x60 :: encUleb t.1.length ++ t.1.map valtyByte ++
              encUleb t.2.length ++ t.2.map valtyByte) ++
            (types.map (fun t =>
              0x60 :: encUleb t.1.length ++ t.1.map valtyByte ++
                encUleb t.2.length ++ t.2.map valtyByte)).flatten) ++ rest =
          0x60 :: (encUleb t.1.length ++ (t.1.map valtyByte ++
            (encUleb t.2.length ++ (t.2.map valtyByte ++
              ((types.map (fun t =>
                0x60 :: encUleb t.1.length ++ t.1.map valtyByte ++
                  encUleb t.2.length ++
                    t.2.map valtyByte)).flatten ++ rest))))) := by
        simp [List.append_assoc]
      simp only [List.length_cons, List.map_cons, List.flatten_cons, happ,
        parseTypesAux_succ_cons,
        if_pos (by decide : ((0x60 : UInt8).toNat = 0x60)),
        decodeValtyVec_enc t.1 _ ht1, decodeValtyVec_enc t.2 _ ht2,
        ih rest hpar', Prod.eta]

theorem parseTypes_enc (types : List (List WTy × List WTy))
    (hlen : types.length < 4294967296)
    (hpar : ∀ t ∈ types, t.1.length < 4294967296 ∧
      t.2.length < 4294967296) :
    parseTypes (encTypes types) = some types := by
  unfold parseTypes encTypes encVec
  have haux := parseTypesAux_enc types [] hpar
  simp only [List.append_nil] at haux
  simp only [List.length_map, uleb32_encUleb types.length hlen, haux]
  rw [if_pos (length_flatten_map_ge _ (fun t => by simp) types)]

theorem parseIdxVecAux_succ_of_uleb (fuel : Nat) (bs : List UInt8)
    (hbs : bs ≠ []) (n : Nat) (r : List UInt8)
    (h : uleb32 bs = some (n, r)) (xs : List Nat) (r' : List UInt8)
    (h2 : parseIdxVecAux fuel r = some (xs, r')) :
    parseIdxVecAux (fuel + 1) bs = some (n :: xs, r') := by
  cases bs with
  | nil => exact absurd rfl hbs
  | cons b r'' =>
      have hstep : parseIdxVecAux (fuel + 1) (b :: r'') =
          match uleb32 (b :: r'') with
          | some (n, r) =>
              match parseIdxVecAux fuel r with
              | some (rest, r') => some (n :: rest, r')
              | none => none
          | none => none := rfl
      simp only [hstep, h, h2]

theorem parseIdxVecAux_enc : ∀ (l : List Nat) (rest : List UInt8),
    (∀ n ∈ l, n < 4294967296) →
    parseIdxVecAux l.length ((l.map encUleb).flatten ++ rest) =
      some (l, rest) := by
  intro l
  induction l with
  | nil => intro rest _; rfl
  | cons n l ih =>
      intro rest hl
      have hn : n < 4294967296 := hl n List.mem_cons_self
      have hl' : ∀ x ∈ l, x < 4294967296 :=
        fun x hx => hl x (List.mem_cons_of_mem n hx)
      simp only [List.length_cons, List.map_cons, List.flatten_cons,
        List.append_assoc]
      exact parseIdxVecAux_succ_of_uleb l.length _
        (encUleb_append_ne_nil n _) n _ (uleb32_encUleb n hn _) l rest
        (ih rest hl')

theorem parseIdxVec_enc (l : List Nat) (hlen : l.length < 4294967296)
    (hidx : ∀ n ∈ l, n < 4294967296) :
    parseIdxVec (encFuncs l) = some l := by
  unfold parseIdxVec encFuncs encVec
  have haux := parseIdxVecAux_enc l [] hidx
  simp only [List.append_nil] at haux
  simp only [List.length_map, uleb32_encUleb l.length hlen, haux]
  rw [if_pos (length_flatten_map_ge encUleb
    (fun a => encUleb_length_pos a) l)]

theorem flatMap_valtyByte_length : ∀ (l : List WTy),
    (l.flatMap (fun t => [1, valtyByte t])).length = 2 * l.length := by
  intro l
  induction l with
  | nil => simp
  | cons t l ih =>
      simp only [List.flatMap_cons, List.length_append, List.length_cons, ih]
      simp
      omega

theorem parseLocalsAux_succ_of_uleb (fuel : Nat) (bs : List UInt8)
    (hbs : bs ≠ []) (n : Nat) (r : List UInt8)
    (h : uleb32 bs = some (n, r)) (hn : n ≤ 10000)
    (t : WTy) (r2 : List UInt8) (ht : readValty r = some (t, r2))
    (xs : List WTy) (r' : List UInt8)
    (h2 : parseLocalsAux fuel r2 = some (xs, r')) :
    parseLocalsAux (fuel + 1) bs = some (List.replicate n t ++ xs, r') := by
  cases bs with
  | nil => exact absurd rfl hbs
  | cons b r'' =>
      have hstep : parseLocalsAux (fuel + 1) (b :: r'') =
          match uleb32 (b :: r'') with
          | some (n, r1) =>
              if n ≤ 10000 then
                match readValty r1 with
                | some (t, r2) =>
                    match parseLocalsAux fuel r2 with
                    | some (rest, r3) =>
                        some (List.replicate n t ++ rest, r3)
                    | none => none
                | none => none
              else none
          | none => none := rfl
      simp only [hstep, h, if_pos hn, ht, h2]

theorem parseLocalsAux_enc : ∀ (l : List WTy) (rest : List UInt8),
    parseLocalsAux l.length
        (l.flatMap (fun t => [1, valtyByte t]) ++ rest) =
      some (l, rest) := by
  intro l
  induction l with
  | nil => intro rest; rfl
  | cons t l ih =>
      intro rest
      simp only [List.length_cons, List.flatMap_cons, List.append_assoc]
      have huleb : uleb32 ([1, valtyByte t] ++
            (l.flatMap (fun t => [1, valtyByte t]) ++ rest)) =
          some (1, valtyByte t ::
            (l.flatMap (fun t => [1, valtyByte t]) ++ rest)) := by
        have hcons : [1, valtyByte t] ++
              (l.flatMap (fun t => [1, valtyByte t]) ++ rest) =
            encUleb 1 ++ (valtyByte t ::
              (l.flatMap (fun t => [1, valtyByte t]) ++ rest)) := by
          rw [show encUleb 1 = [1] from by decide]
          simp
        rw [hcons, uleb32_encUleb 1 (by decide)]
      exact parseLocalsAux_succ_of_uleb l.length _ (by simp) 1 _ huleb
        (by decide) t _ (readValty_valtyByte t _) l rest (ih rest)

theorem parseBody_enc (types : List (List WTy × List WTy))
    (hlen : types.length ≤ 100000) (ls : List WTy)
    (body : List AuditInstr) (hlabel : bodyLabelOk body = true)
    (hok : ∀ i ∈ body, instrOk types i = true)
    (hls : ls.length ≤ 50000) (hls32 : ls.length < 4294967296) :
    parseBody types (encLocals ls ++ body.flatMap (encInstr types) ++ [0x0B]) =
      some (ls, body) := by
  unfold parseBody encLocals
  simp only [List.append_assoc,
    uleb32_encUleb ls.length hls32]
  rw [if_pos (by
    simp only [List.length_append, flatMap_valtyByte_length]
    omega)]
  rw [parseLocalsAux_enc ls (body.flatMap (encInstr types) ++ [0x0B])]
  simp only [show ¬ (50000 < ls.length) by omega, if_false]
  have hdi := decodeInstrs_enc types hlen body [] hlabel hok
  simp only [List.append_nil] at hdi
  rw [hdi]

theorem encBody_length_pos (types : List (List WTy × List WTy))
    (ls : List WTy) (body : List AuditInstr) :
    0 < (encBody types ls body).length := by
  have h1 : (encBody types ls body).length =
      (encUleb (encLocals ls ++ body.flatMap (encInstr types) ++
          [0x0B]).length).length +
        (encLocals ls ++ body.flatMap (encInstr types) ++ [0x0B]).length := by
    unfold encBody
    simp only [List.length_append]
  rw [h1]
  have h2 := encUleb_length_pos (encLocals ls ++
    body.flatMap (encInstr types) ++ [0x0B]).length
  omega

theorem parseCodeAux_succ_cons (types : List (List WTy × List WTy))
    (fuel : Nat) (b : UInt8) (r : List UInt8) :
    parseCodeAux types (fuel + 1) (b :: r) =
      match uleb32 (b :: r) with
      | some (size, r1) =>
          if size ≤ r1.length then
            match parseBody types (r1.take size) with
            | some (locs, instrs) =>
                match parseCodeAux types fuel (r1.drop size) with
                | some ((locss, bodiess, cnt), r2) =>
                    some ((locs :: locss, instrs :: bodiess, cnt + 1), r2)
                | none => none
            | none => none
          else none
      | none => none := rfl

theorem parseCodeAux_enc (types : List (List WTy × List WTy))
    (hlen : types.length ≤ 100000) :
    ∀ (bodies : List (List AuditInstr)) (localsList : List (List WTy))
      (rest : List UInt8),
      bodies.length = localsList.length →
      (∀ ls ∈ localsList, ls.length ≤ 50000) →
      (∀ b ∈ bodies, bodyLabelOk b = true ∧
        ∀ i ∈ b, instrOk types i = true) →
      (∀ p ∈ bodies.zip localsList,
        (encBody types p.2 p.1).length < 4294967296) →
      parseCodeAux types bodies.length
          (((bodies.zip localsList).map
            (fun p => encBody types p.2 p.1)).flatten ++ rest) =
        some ((localsList, bodies, bodies.length), rest) := by
  intro bodies
  induction bodies with
  | nil =>
      intro localsList rest hlen2 _ _ _
      cases localsList with
      | nil => rfl
      | cons ls lss => simp at hlen2
  | cons b bodies ih =>
      intro localsList rest hlen2 hls hb hbodylen
      cases localsList with
      | nil => simp at hlen2
      | cons ls localsList =>
          have hlen2' : bodies.length = localsList.length := by
            simp only [List.length_cons] at hlen2
            omega
          have hls' : ∀ x ∈ localsList, x.length ≤ 50000 :=
            fun x hx => hls x (List.mem_cons_of_mem ls hx)
          have hb' : ∀ x ∈ bodies, bodyLabelOk x = true ∧
              ∀ i ∈ x, instrOk types i = true :=
            fun x hx => hb x (List.mem_cons_of_mem b hx)
          have hb0 := hb b List.mem_cons_self
          have hls0 : ls.length ≤ 50000 := hls ls List.mem_cons_self
          have hbody0 : (encBody types ls b).length < 4294967296 :=
            hbodylen (b, ls) (by simp)
          have hbody' : ∀ p ∈ bodies.zip localsList,
              (encBody types p.2 p.1).length < 4294967296 :=
            fun p hp => hbodylen p (by
              simp only [List.zip_cons_cons, List.mem_cons]
              exact Or.inr hp)
          have hB : (encLocals ls ++ b.flatMap (encInstr types) ++
                [0x0B]).length < 4294967296 := by
            have h1 : (encLocals ls ++ b.flatMap (encInstr types) ++
                  [0x0B]).length ≤ (encBody types ls b).length := by
              unfold encBody
              simp only [List.length_append]
              omega
            omega
          have happ : ((encBody types ls b) ++
                (((bodies.zip localsList).map
                  (fun p => encBody types p.2 p.1)).flatten)) ++ rest =
              encUleb (encLocals ls ++ b.flatMap (encInstr types) ++
                [0x0B]).length ++
                ((encLocals ls ++ b.flatMap (encInstr types) ++ [0x0B]) ++
                  ((((bodies.zip localsList).map
                    (fun p => encBody types p.2 p.1)).flatten) ++ rest)) := by
            unfold encBody
            simp [List.append_assoc]
          simp only [List.length_cons, List.zip_cons_cons, List.map_cons,
            List.flatten_cons, happ]
          obtain ⟨b0, t0, ht⟩ := List.exists_cons_of_ne_nil
            (encUleb_append_ne_nil _ _)
          rw [ht, parseCodeAux_succ_cons, ← ht]
          simp only [uleb32_encUleb _ hB]
          rw [if_pos (by simp only [List.length_append]; omega)]
          simp only [List.take_left, List.drop_left,
            parseBody_enc types hlen ls b hb0.1 hb0.2 hls0 (by omega),
            ih localsList rest hlen2' hls' hb' hbody']

set_option maxHeartbeats 6400000 in
theorem parseCode_enc (types : List (List WTy × List WTy))
    (hlen : types.length ≤ 100000) (localsList : List (List WTy))
    (bodies : List (List AuditInstr))
    (hlen2 : bodies.length = localsList.length)
    (hblen : bodies.length < 4294967296)
    (hls : ∀ ls ∈ localsList, ls.length ≤ 50000)
    (hb : ∀ b ∈ bodies, bodyLabelOk b = true ∧
      ∀ i ∈ b, instrOk types i = true)
    (hbodylen : ∀ p ∈ bodies.zip localsList,
      (encBody types p.2 p.1).length < 4294967296) :
    parseCode types (encCode types localsList bodies) =
      some (localsList, bodies) := by
  unfold parseCode encCode encVec
  have hzip : (bodies.zip localsList).length = bodies.length := by
    simp only [List.length_zip, ← hlen2, Nat.min_self]
  have haux := parseCodeAux_enc types hlen bodies localsList [] hlen2 hls hb
    hbodylen
  simp only [List.append_nil] at haux
  simp only [List.length_map, hzip, uleb32_encUleb bodies.length hblen, haux]
  have hge := length_flatten_map_ge (fun p => encBody types p.2 p.1)
    (fun p => encBody_length_pos types p.2 p.1)
    (bodies.zip localsList)
  rw [hzip] at hge
  rw [if_pos hge]


theorem decodeInstrs_const_i32 (v : BitVec 32) (rest : List UInt8) :
    decodeInstrs [] (encInstr [] (.i32Const v) ++ [0x0B] ++ rest) =
      some ([.i32Const v], rest) := by
  have h := decodeInstrs_enc [] (by simp) [AuditInstr.i32Const v] rest
    (by simp [bodyLabelOk, endDepth, labelOkInstr])
    (by intro x hx; simp at hx; rw [hx]; simp [instrOk])
  simpa using h

theorem decodeInstrs_const_i64 (v : BitVec 64) (rest : List UInt8) :
    decodeInstrs [] (encInstr [] (.i64Const v) ++ [0x0B] ++ rest) =
      some ([.i64Const v], rest) := by
  have h := decodeInstrs_enc [] (by simp) [AuditInstr.i64Const v] rest
    (by simp [bodyLabelOk, endDepth, labelOkInstr])
    (by intro x hx; simp at hx; rw [hx]; simp [instrOk])
  simpa using h

theorem decodeInstrs_const_v128 (v : BitVec 128) (rest : List UInt8) :
    decodeInstrs [] (encInstr [] (.v128Const v) ++ [0x0B] ++ rest) =
      some ([.v128Const v], rest) := by
  have h := decodeInstrs_enc [] (by simp) [AuditInstr.v128Const v] rest
    (by simp [bodyLabelOk, endDepth, labelOkInstr])
    (by intro x hx; simp at hx; rw [hx]; simp [instrOk])
  simpa using h

theorem parseGlobalsAux_succ_cons (fuel : Nat) (acc : List WVal)
    (b : UInt8) (r : List UInt8) :
    parseGlobalsAux (fuel + 1) acc (b :: r) =
      match readValty (b :: r) with
      | some (_, r1) =>
          match r1 with
          | m :: r2 =>
              if m.toNat = 0 then
                match decodeInstrs [] r2 with
                | some (instrs, r3) =>
                    match evalConstExpr acc instrs with
                    | some v => parseGlobalsAux fuel (acc ++ [v]) r3
                    | none => none
                | none => none
              else none
          | [] => none
      | none => none := rfl

theorem parseGlobalsAux_enc (gs0 : List WVal) :
    ∀ (acc : List WVal) (rest : List UInt8),
      parseGlobalsAux gs0.length acc
          ((gs0.map (fun g =>
            match g with
            | .i32 v => [0x7F, 0x00, 0x41] ++ encSleb5 (WVal.s32 v) ++ [0x0B]
            | .i64 v =>
                [0x7E, 0x00, 0x42] ++ encSleb10 (WVal.s64 v) ++ [0x0B]
            | .v128 v =>
                [0x7B, 0x00, 0xFD, 12] ++ leBytes16 v ++ [0x0B])).flatten ++
            rest) =
        some (acc ++ gs0, rest) := by
  induction gs0 with
  | nil => intro acc rest; simp [parseGlobalsAux]
  | cons g gs ih =>
      intro acc rest
      cases g with
      | i32 v =>
          have happ : (([0x7F, 0x00, 0x41] ++ encSleb5 (WVal.s32 v) ++ [0x0B]) ++
                ((gs.map (fun g =>
                  match g with
                  | .i32 v =>
                      [0x7F, 0x00, 0x41] ++ encSleb5 (WVal.s32 v) ++ [0x0B]
                  | .i64 v =>
                      [0x7E, 0x00, 0x42] ++ encSleb10 (WVal.s64 v) ++ [0x0B]
                  | .v128 v =>
                      [0x7B, 0x00, 0xFD, 12] ++ leBytes16 v ++ [0x0B])).flatten)) ++
                rest =
              (0x7F : UInt8) :: (0x00 ::
                (encInstr [] (.i32Const v) ++ [0x0B] ++
                  (((gs.map (fun g =>
                    match g with
                    | .i32 v =>
                        [0x7F, 0x00, 0x41] ++ encSleb5 (WVal.s32 v) ++ [0x0B]
                    | .i64 v =>
                        [0x7E, 0x00, 0x42] ++ encSleb10 (WVal.s64 v) ++ [0x0B]
                    | .v128 v =>
                        [0x7B, 0x00, 0xFD, 12] ++ leBytes16 v ++ [0x0B])).flatten ++
                    rest)))) := by
            simp [encInstr, List.append_assoc]
          simp only [List.length_cons, List.map_cons, List.flatten_cons, happ,
            parseGlobalsAux_succ_cons,
            show ∀ r : List UInt8, readValty ((0x7F : UInt8) :: r) =
              some (WTy.i32, r) from fun r => readValty_valtyByte .i32 r,
            ]
          simp only [if_pos (by decide : ((0 : UInt8).toNat = 0)), decodeInstrs_const_i32,
            show evalConstExpr acc [AuditInstr.i32Const v] =
              some (WVal.i32 v) from rfl,
            ih (acc ++ [WVal.i32 v]) rest]
          simp only [List.append_assoc, List.cons_append, List.nil_append]
      | i64 v =>
          have happ : (([0x7E, 0x00, 0x42] ++ encSleb10 (WVal.s64 v) ++ [0x0B]) ++
                ((gs.map (fun g =>
                  match g with
                  | .i32 v =>
                      [0x7F, 0x00, 0x41] ++ encSleb5 (WVal.s32 v) ++ [0x0B]
                  | .i64 v =>
                      [0x7E, 0x00, 0x42] ++ encSleb10 (WVal.s64 v) ++ [0x0B]
                  | .v128 v =>
                      [0x7B, 0x00, 0xFD, 12] ++ leBytes16 v ++ [0x0B])).flatten)) ++
                rest =
              (0x7E : UInt8) :: (0x00 ::
                (encInstr [] (.i64Const v) ++ [0x0B] ++
                  (((gs.map (fun g =>
                    match g with
                    | .i32 v =>
                        [0x7F, 0x00, 0x41] ++ encSleb5 (WVal.s32 v) ++ [0x0B]
                    | .i64 v =>
                        [0x7E, 0x00, 0x42] ++ encSleb10 (WVal.s64 v) ++ [0x0B]
                    | .v128 v =>
                        [0x7B, 0x00, 0xFD, 12] ++ leBytes16 v ++ [0x0B])).flatten ++
                    rest)))) := by
            simp [encInstr, List.append_assoc]
          simp only [List.length_cons, List.map_cons, List.flatten_cons, happ,
            parseGlobalsAux_succ_cons,
            show ∀ r : List UInt8, readValty ((0x7E : UInt8) :: r) =
              some (WTy.i64, r) from fun r => readValty_valtyByte .i64 r,
            ]
          simp only [if_pos (by decide : ((0 : UInt8).toNat = 0)), decodeInstrs_const_i64,
            show evalConstExpr acc [AuditInstr.i64Const v] =
              some (WVal.i64 v) from rfl,
            ih (acc ++ [WVal.i64 v]) rest]
          simp only [List.append_assoc, List.cons_append, List.nil_append]
      | v128 v =>
          have happ : (([0x7B, 0x00, 0xFD, 12] ++ leBytes16 v ++ [0x0B]) ++
                ((gs.map (fun g =>
                  match g with
                  | .i32 v =>
                      [0x7F, 0x00, 0x41] ++ encSleb5 (WVal.s32 v) ++ [0x0B]
                  | .i64 v =>
                      [0x7E, 0x00, 0x42] ++ encSleb10 (WVal.s64 v) ++ [0x0B]
                  | .v128 v =>
                      [0x7B, 0x00, 0xFD, 12] ++ leBytes16 v ++ [0x0B])).flatten)) ++
                rest =
              (0x7B : UInt8) :: (0x00 ::
                (encInstr [] (.v128Const v) ++ [0x0B] ++
                  (((gs.map (fun g =>
                    match g with
                    | .i32 v =>
                        [0x7F, 0x00, 0x41] ++ encSleb5 (WVal.s32 v) ++ [0x0B]
                    | .i64 v =>
                        [0x7E, 0x00, 0x42] ++ encSleb10 (WVal.s64 v) ++ [0x0B]
                    | .v128 v =>
                        [0x7B, 0x00, 0xFD, 12] ++ leBytes16 v ++ [0x0B])).flatten ++
                    rest)))) := by
            simp [encInstr, leBytes16, List.append_assoc,
              show encUleb 12 = [(12 : UInt8)] from by decide]
          simp only [List.length_cons, List.map_cons, List.flatten_cons, happ,
            parseGlobalsAux_succ_cons,
            show ∀ r : List UInt8, readValty ((0x7B : UInt8) :: r) =
              some (WTy.v128, r) from fun r => readValty_valtyByte .v128 r,
            ]
          simp only [if_pos (by decide : ((0 : UInt8).toNat = 0)), decodeInstrs_const_v128,
            show evalConstExpr acc [AuditInstr.v128Const v] =
              some (WVal.v128 v) from rfl,
            ih (acc ++ [WVal.v128 v]) rest]
          simp only [List.append_assoc, List.cons_append, List.nil_append]

theorem parseGlobals_enc (gs : List WVal) (hlen : gs.length < 4294967296) :
    parseGlobals (encGlobals gs) = some gs := by
  unfold parseGlobals encGlobals encVec
  have haux := parseGlobalsAux_enc gs [] []
  simp only [List.append_nil, List.nil_append] at haux
  simp only [List.length_map, uleb32_encUleb gs.length hlen, haux]
  rw [if_pos (length_flatten_map_ge _ (fun g => by cases g <;> simp) gs)]

theorem decodeBytes_enc (bs : List UInt8) (rest : List UInt8)
    (h : bs.length < 4294967296) :
    decodeBytes (encUleb bs.length ++ (bs ++ rest)) = some (bs, rest) := by
  unfold decodeBytes
  simp only [uleb32_encUleb bs.length h,
    if_pos (show bs.length ≤ (bs ++ rest).length by
      simp only [List.length_append]; omega),
    List.take_left, List.drop_left]

theorem parseExportsAux_succ_cons (fuel : Nat) (b : UInt8) (r : List UInt8) :
    parseExportsAux (fuel + 1) (b :: r) =
      match decodeBytes (b :: r) with
      | some (nameBs, r1) =>
          match r1 with
          | kind :: r2 =>
              if kind.toNat = 0 then
                match uleb32 r2 with
                | some (idx, r3) =>
                    match parseExportsAux fuel r3 with
                    | some (rest, r4) =>
                        some ((String.ofList
                          (nameBs.map (fun b => Char.ofNat b.toNat)), idx) ::
                          rest, r4)
                    | none => none
                | none => none
              else if kind.toNat = 2 || kind.toNat = 3 then
                match uleb32 r2 with
                | some (_, r3) => parseExportsAux fuel r3
                | none => none
              else none
          | [] => none
      | none => none := rfl

theorem map_charOfNat_ofNat_toNat : ∀ (l : List Char),
    (∀ c ∈ l, c.toNat < 256) →
    (l.map (fun c => UInt8.ofNat c.toNat)).map
        (fun b => Char.ofNat b.toNat) = l := by
  intro l
  induction l with
  | nil => intro _; rfl
  | cons c l ih =>
      intro hs
      have hc : c.toNat < 256 := hs c List.mem_cons_self
      have hl : ∀ x ∈ l, x.toNat < 256 :=
        fun x hx => hs x (List.mem_cons_of_mem c hx)
      simp only [List.map_cons, ih hl]
      have h1 : (UInt8.ofNat c.toNat).toNat = c.toNat := by
        show c.toNat % 256 = c.toNat
        exact Nat.mod_eq_of_lt hc
      rw [h1, Char.ofNat_toNat]

theorem stringOfList_bytes_enc (s : String)
    (hs : ∀ c ∈ s.toList, c.toNat < 256) :
    String.ofList ((s.toList.map (fun c => UInt8.ofNat c.toNat)).map
      (fun b => Char.ofNat b.toNat)) = s := by
  rw [map_charOfNat_ofNat_toNat s.toList hs, String.ofList_toList]

theorem parseExportsAux_succ_of_decbytes (fuel : Nat) (bs : List UInt8)
    (hbs : bs ≠ []) (nameBs r1 : List UInt8)
    (h : decodeBytes bs = some (nameBs, r1))
    (kind : UInt8) (r2 : List UInt8) (hr1 : r1 = kind :: r2)
    (hk : kind.toNat = 0)
    (idx : Nat) (r3 : List UInt8) (h2 : uleb32 r2 = some (idx, r3))
    (xs : List (String × Nat)) (r4 : List UInt8)
    (h3 : parseExportsAux fuel r3 = some (xs, r4)) :
    parseExportsAux (fuel + 1) bs =
      some ((String.ofList (nameBs.map (fun b => Char.ofNat b.toNat)), idx) ::
        xs, r4) := by
  cases bs with
  | nil => exact absurd rfl hbs
  | cons b r'' =>
      have hstep : parseExportsAux (fuel + 1) (b :: r'') =
          match decodeBytes (b :: r'') with
          | some (nameBs, r1) =>
              match r1 with
              | kind :: r2 =>
                  if kind.toNat = 0 then
                    match uleb32 r2 with
                    | some (idx, r3) =>
                        match parseExportsAux fuel r3 with
                        | some (rest, r4) =>
                            some ((String.ofList
                              (nameBs.map (fun b => Char.ofNat b.toNat)), idx) ::
                              rest, r4)
                        | none => none
                    | none => none
                  else if kind.toNat = 2 || kind.toNat = 3 then
                    match uleb32 r2 with
                    | some (_, r3) => parseExportsAux fuel r3
                    | none => none
                  else none
              | [] => none
          | none => none := rfl
      rw [hr1] at h
      simp only [hstep, h, if_pos hk, h2, h3]

theorem parseExportsAux_enc (es0 : List (String × Nat)) :
    ∀ (rest : List UInt8),
      (∀ e ∈ es0, e.1.toList.length < 4294967296 ∧ e.2 < 4294967296 ∧
        ∀ c ∈ e.1.toList, c.toNat < 256) →
      parseExportsAux es0.length
          ((es0.map (fun e =>
            encUleb e.1.toList.length ++
              e.1.toList.map (fun c : Char => UInt8.ofNat c.toNat) ++
              [0x00] ++ encUleb e.2)).flatten ++ rest) =
        some (es0, rest) := by
  induction es0 with
  | nil => intro rest _; simp [parseExportsAux]
  | cons e es ih =>
      intro rest hes
      cases e with
      | mk name idx =>
          have hname : name.toList.length < 4294967296 :=
            (hes (name, idx) List.mem_cons_self).1
          have hidx : idx < 4294967296 :=
            (hes (name, idx) List.mem_cons_self).2.1
          have hchars : ∀ c ∈ name.toList, c.toNat < 256 :=
            (hes (name, idx) List.mem_cons_self).2.2
          have hes' : ∀ x ∈ es, x.1.toList.length < 4294967296 ∧
              x.2 < 4294967296 ∧ ∀ c ∈ x.1.toList, c.toNat < 256 :=
            fun x hx => hes x (List.mem_cons_of_mem (name, idx) hx)
          have hbytes : (name.toList.map (fun c => UInt8.ofNat c.toNat)).length <
              4294967296 := by
            rw [List.length_map]; exact hname
          have happ : ((encUleb name.toList.length ++
                  name.toList.map (fun c => UInt8.ofNat c.toNat) ++
                  [0x00] ++ encUleb idx) ++
                ((es.map (fun e =>
                  encUleb e.1.toList.length ++
                    e.1.toList.map (fun c : Char => UInt8.ofNat c.toNat) ++
                    [0x00] ++ encUleb e.2)).flatten)) ++ rest =
              encUleb (name.toList.map
                  (fun c => UInt8.ofNat c.toNat)).length ++
                ((name.toList.map (fun c => UInt8.ofNat c.toNat)) ++
                  ((0 : UInt8) :: (encUleb idx ++
                    (((es.map (fun e =>
                      encUleb e.1.toList.length ++
                        e.1.toList.map (fun c : Char => UInt8.ofNat c.toNat) ++
                        [0x00] ++ encUleb e.2)).flatten) ++ rest)))) := by
            simp [List.append_assoc, List.length_map]
          simp only [List.length_cons, List.map_cons, List.flatten_cons, happ]
          have key := parseExportsAux_succ_of_decbytes es.length _
            (encUleb_append_ne_nil _ _)
            (name.toList.map (fun c => UInt8.ofNat c.toNat)) _
            (decodeBytes_enc _ _ hbytes) 0 _ rfl (by decide) idx _
            (uleb32_encUleb idx hidx _) es rest (ih rest hes')
          rw [stringOfList_bytes_enc name hchars] at key
          exact key

theorem parseExports_enc (es : List (String × Nat))
    (hlen : es.length < 4294967296)
    (hes : ∀ e ∈ es, e.1.toList.length < 4294967296 ∧ e.2 < 4294967296 ∧
      ∀ c ∈ e.1.toList, c.toNat < 256) :
    parseExports (encExports es) = some es := by
  unfold parseExports encExports encVec
  have haux := parseExportsAux_enc es [] hes
  simp only [List.append_nil] at haux
  simp only [List.length_map, uleb32_encUleb es.length hlen, haux]
  rw [if_pos (length_flatten_map_ge _
    (fun e => by
      simp only [List.length_append]
      have h1 := encUleb_length_pos e.1.toList.length
      omega) es)]

theorem parseExports_encFor (memPages : Nat) (es : List (String × Nat))
    (hlen : es.length + 1 < 4294967296)
    (hes : ∀ e ∈ es, e.1.toList.length < 4294967296 ∧ e.2 < 4294967296 ∧
      ∀ c ∈ e.1.toList, c.toNat < 256) :
    parseExports (encExportsFor memPages es) = some es := by
  unfold encExportsFor
  by_cases hm : memPages = 0
  · simp [hm, parseExports_enc es (by omega) hes]
  · simp only [hm, beq_iff_eq, ↓reduceIte]
    unfold parseExports
    rw [List.append_assoc, uleb32_encUleb (es.length + 1) hlen]
    have hge : es.length + 1 ≤
        (encMemExport ++ (es.map (fun e : String × Nat =>
          encUleb e.1.toList.length ++
            e.1.toList.map (fun c : Char => UInt8.ofNat c.toNat) ++
            [0x00] ++ encUleb e.2)).flatten).length := by
      have h1 := length_flatten_map_ge (fun e : String × Nat =>
        encUleb e.1.toList.length ++
          e.1.toList.map (fun c : Char => UInt8.ofNat c.toNat) ++
          [0x00] ++ encUleb e.2)
        (fun e => by
          simp only [List.length_append]
          have hp := encUleb_length_pos e.1.toList.length
          omega) es
      simp only [List.length_append, encMemExport, List.length_cons,
        List.length_nil]
      omega
    simp only [hge, ↓reduceIte]
    have haux := parseExportsAux_enc es [] hes
    simp only [List.append_nil] at haux
    have hstep : parseExportsAux (es.length + 1)
        (encMemExport ++ (es.map (fun e =>
          encUleb e.1.toList.length ++
            e.1.toList.map (fun c : Char => UInt8.ofNat c.toNat) ++
            [0x00] ++ encUleb e.2)).flatten) =
        parseExportsAux es.length
          ((es.map (fun e =>
            encUleb e.1.toList.length ++
              e.1.toList.map (fun c : Char => UInt8.ofNat c.toNat) ++
              [0x00] ++ encUleb e.2)).flatten) := by
      unfold encMemExport
      simp [parseExportsAux, decodeBytes, uleb32, decodeUleb]
    rw [hstep, haux]

theorem parseDataAux_succ_cons (fuel : Nat) (b : UInt8) (r : List UInt8) :
    parseDataAux (fuel + 1) (b :: r) =
      match uleb32 (b :: r) with
      | some (1, r1) =>
          match decodeBytes r1 with
          | some (_, r2) =>
              match parseDataAux fuel r2 with
              | some ((segs, cnt), r3) => some ((segs, cnt + 1), r3)
              | none => none
          | none => none
      | some (0, r1) =>
          match decodeInstrs [] r1 with
          | some (instrs, r2) =>
              match evalConstExpr [] instrs with
              | some (.i32 v) =>
                  match decodeBytes r2 with
                  | some (data, r3) =>
                      match parseDataAux fuel r3 with
                      | some ((segs, cnt), r4) =>
                          some (((v.toNat, data) :: segs, cnt + 1), r4)
                      | none => none
                  | none => none
              | _ => none
          | none => none
      | some (2, r1) =>
          match uleb32 r1 with
          | some (0, r2) =>
              match decodeInstrs [] r2 with
              | some (instrs, r3) =>
                  match evalConstExpr [] instrs with
                  | some (.i32 v) =>
                      match decodeBytes r3 with
                      | some (data, r4) =>
                          match parseDataAux fuel r4 with
                          | some ((segs, cnt), r5) =>
                              some (((v.toNat, data) :: segs, cnt + 1), r5)
                          | none => none
                      | none => none
                  | _ => none
              | none => none
          | _ => none
      | _ => none := rfl

theorem parseDataAux_enc (segs0 : List (Nat × List UInt8)) :
    ∀ (rest : List UInt8),
      (∀ s ∈ segs0, s.1 < 4294967296 ∧ s.2.length < 4294967296) →
      parseDataAux segs0.length
          ((segs0.map (fun s =>
            [0x00, 0x41] ++
              encSleb5 (WVal.s32 (BitVec.ofNat 32 s.1)) ++ [0x0B] ++
              encUleb s.2.length ++ s.2)).flatten ++ rest) =
        some ((segs0, segs0.length), rest) := by
  induction segs0 with
  | nil => intro rest _; simp [parseDataAux]
  | cons s segs ih =>
      intro rest hsegs
      cases s with
      | mk off data =>
          have hoff : off < 4294967296 :=
            (hsegs (off, data) List.mem_cons_self).1
          have hdata : data.length < 4294967296 :=
            (hsegs (off, data) List.mem_cons_self).2
          have hsegs' : ∀ x ∈ segs, x.1 < 4294967296 ∧
              x.2.length < 4294967296 :=
            fun x hx => hsegs x (List.mem_cons_of_mem (off, data) hx)
          have happ : (([0x00, 0x41] ++
                  encSleb5 (WVal.s32 (BitVec.ofNat 32 off)) ++ [0x0B] ++
                  encUleb data.length ++ data) ++
                ((segs.map (fun s =>
                  [0x00, 0x41] ++
                    encSleb5 (WVal.s32 (BitVec.ofNat 32 s.1)) ++ [0x0B] ++
                    encUleb s.2.length ++ s.2)).flatten)) ++ rest =
              encUleb 0 ++
                ((encInstr [] (.i32Const (BitVec.ofNat 32 off)) ++ [0x0B]) ++
                  (encUleb data.length ++ (data ++
                    (((segs.map (fun s =>
                      [0x00, 0x41] ++
                        encSleb5 (WVal.s32 (BitVec.ofNat 32 s.1)) ++ [0x0B] ++
                        encUleb s.2.length ++ s.2)).flatten) ++ rest)))) := by
            simp [encInstr, List.append_assoc,
              show encUleb 0 = [(0 : UInt8)] from by decide]
          have hoffNat : (BitVec.ofNat 32 off).toNat = off := by
            show off % 4294967296 = off
            exact Nat.mod_eq_of_lt hoff
          obtain ⟨b0, t0, ht⟩ := List.exists_cons_of_ne_nil
            (encUleb_append_ne_nil _ _)
          simp only [List.length_cons, List.map_cons, List.flatten_cons, happ]
          rw [ht, parseDataAux_succ_cons, ← ht]
          simp only [uleb32_encUleb 0 (by decide),
            decodeInstrs_const_i32,
            show evalConstExpr [] [AuditInstr.i32Const (BitVec.ofNat 32 off)] =
              some (WVal.i32 (BitVec.ofNat 32 off)) from rfl,
            decodeBytes_enc data _ hdata, hoffNat, ih rest hsegs']

theorem parseData_enc (segs : List (Nat × List UInt8))
    (hlen : segs.length < 4294967296)
    (hsegs : ∀ s ∈ segs, s.1 < 4294967296 ∧ s.2.length < 4294967296) :
    parseData (encData segs) = some (segs, segs.length) := by
  unfold parseData encData encVec
  have haux := parseDataAux_enc segs [] hsegs
  simp only [List.append_nil] at haux
  simp only [List.length_map, uleb32_encUleb segs.length hlen, haux]
  rw [if_pos (length_flatten_map_ge _ (fun s => by simp) segs)]

theorem parseMemory_enc (pages : Nat) (hpages : pages ≤ 65536)
    (h32 : pages < 4294967296) :
    parseMemory (encMemory pages) = some pages := by
  unfold parseMemory encMemory
  simp only [List.append_assoc]
  have h2 : uleb32 (encUleb pages) = some (pages, []) := by
    rw [← List.append_nil (encUleb pages)]
    exact uleb32_encUleb pages h32 []
  simp [uleb32_encUleb 1 (by decide), h2,
    show ¬ (65536 < pages) by omega]


theorem parseSectionsAux_succ_cons (fuel : Nat) (b : UInt8) (r : List UInt8) :
    parseSectionsAux (fuel + 1) (b :: r) =
      match uleb32 (b :: r) with
      | some (sid, r1) =>
          match uleb32 r1 with
          | some (size, r2) =>
              if size ≤ r2.length then
                match parseSectionsAux fuel (r2.drop size) with
                | some rest => some ((sid, r2.take size) :: rest)
                | none => none
              else none
          | none => none
      | none => none := rfl

theorem parseSectionsAux_mono : ∀ (f₁ f₂ : Nat) (bs : List UInt8)
    (ss : List (Nat × List UInt8)),
    f₁ ≤ f₂ → parseSectionsAux f₁ bs = some ss →
    parseSectionsAux f₂ bs = some ss := by
  intro f₁
  induction f₁ with
  | zero =>
      intro f₂ bs ss _ h
      simp [parseSectionsAux] at h
  | succ f₁ ih =>
      intro f₂ bs ss hle h
      cases f₂ with
      | zero => simp at hle
      | succ f₂ =>
          cases bs with
          | nil => simpa [parseSectionsAux] using h
          | cons b r =>
              rw [parseSectionsAux_succ_cons] at h ⊢
              cases hu1 : uleb32 (b :: r) with
              | none => simp [hu1] at h
              | some p =>
                  cases p with
                  | mk sid r1 =>
                      cases hu2 : uleb32 r1 with
                      | none => simp [hu1, hu2] at h
                      | some q =>
                          cases q with
                          | mk size r2 =>
                              by_cases hsize : size ≤ r2.length
                              · simp only [hu1, hu2, if_pos hsize] at h ⊢
                                cases haux : parseSectionsAux f₁ (r2.drop size) with
                                | none => simp [haux] at h
                                | some rest =>
                                    simp only [haux] at h
                                    have hss : ss = (sid, r2.take size) :: rest :=
                                      (Option.some.inj h).symm
                                    rw [hss]
                                    simp only [ih f₂ (r2.drop size) rest
                                      (by omega) haux]
                              · simp [hu1, hu2, hsize] at h

theorem parseSectionsAux_encSections :
    ∀ (secs : List (Nat × List UInt8)) (fuel : Nat) (rest : List UInt8)
      (ss : List (Nat × List UInt8)),
      1 ≤ fuel →
      parseSectionsAux fuel rest = some ss →
      (∀ s ∈ secs, s.1 < 4294967296 ∧ s.2.length < 4294967296) →
      parseSectionsAux (fuel + secs.length)
          (secs.flatMap (fun s => encSection s.1 s.2) ++ rest) =
        some (secs ++ ss) := by
  intro secs
  induction secs with
  | nil =>
      intro fuel rest ss _ hss _
      simpa using hss
  | cons s secs ih =>
      intro fuel rest ss hge hss hsecs
      cases s with
      | mk sid payload =>
          have hsid : sid < 4294967296 :=
            (hsecs (sid, payload) List.mem_cons_self).1
          have hlen : payload.length < 4294967296 :=
            (hsecs (sid, payload) List.mem_cons_self).2
          have hsecs' : ∀ x ∈ secs, x.1 < 4294967296 ∧
              x.2.length < 4294967296 :=
            fun x hx => hsecs x (List.mem_cons_of_mem (sid, payload) hx)
          have happ : (((sid, payload) :: secs).flatMap
                (fun s => encSection s.1 s.2)) ++ rest =
              encUleb sid ++ (encUleb payload.length ++
                (payload ++
                  (secs.flatMap (fun s => encSection s.1 s.2) ++ rest))) := by
            simp [encSection, List.append_assoc]
          cases fuel with
          | zero => exact absurd hge (by decide)
          | succ fuel =>
              simp only [List.length_cons]
              rw [show fuel + 1 + (secs.length + 1) =
                  (fuel + secs.length + 1) + 1 from by omega, happ]
              obtain ⟨b0, t0, ht⟩ := List.exists_cons_of_ne_nil
                (encUleb_append_ne_nil _ _)
              rw [ht, parseSectionsAux_succ_cons, ← ht]
              simp only [uleb32_encUleb sid hsid,
                uleb32_encUleb payload.length hlen,
                if_pos (show payload.length ≤ (payload ++
                    (secs.flatMap (fun s => encSection s.1 s.2) ++ rest)).length by
                  simp only [List.length_append]; omega),
                List.take_left, List.drop_left,
                show fuel + secs.length + 1 = (fuel + 1) + secs.length from
                  by omega,
                ih (fuel + 1) rest ss (by omega) hss hsecs']
              rfl


theorem foldSectionsAux_succ_cons (fuel : Nat) (st : ModBuild)
    (sid : Nat) (payload : List UInt8) (rest : List (Nat × List UInt8)) :
    foldSectionsAux (fuel + 1) st ((sid, payload) :: rest) =
      let rank := sectionRank sid
      if sid = 0 then
        match foldSectionsAux fuel st rest with
        | some st' => some st'
        | none => none
      else if st.lastRank < rank ∧ rank < 99 then
        match applySection st sid payload with
        | some st1 => foldSectionsAux fuel { st1 with lastRank := rank } rest
        | none => none
      else none := rfl


theorem decode_encode_audit (m : AuditModule) (h : wellFormedAudit m = true) :
    decodeAuditWasm (encodeWasm m) = some m ∧
      passesBinaryAudit (encodeWasm m) = true := by
  cases m with
  | mk types funcTypeIdx funcLocals funcBodies memPages globals exports dataSegs =>
      simp only [wellFormedAudit, Bool.and_eq_true, List.all_eq_true,
        decide_eq_true_eq, beq_iff_eq, and_assoc] at h
      obtain ⟨ht1, ht2, hlen1, hlen2, hidx, hlocs, hbodies1, hbodies2, hpages,
        hgloblen, hexplen, hdatalen, hexpidx, hexpchars128, _hexpnodup, _hexpmem,
        hinstrk, hlabelok, _helseok, _hrefsok, _hdatanem, hdatabounds,
        hencT, hencF, hencG, hencE, hencC, hencD⟩ := h
      have hexpchars : ∀ x ∈ exports, ∀ c ∈ x.1.toList, c.toNat < 256 := fun x hx c hc =>
        Nat.lt_trans (hexpchars128 x hx c hc) (by decide)
      have hdatabounds : ∀ s ∈ dataSegs, s.1 < 2 ^ 32 ∧ s.2.length ≤ 268435456 := fun s hs =>
        ⟨(hdatabounds s hs).1, (hdatabounds s hs).2.1⟩
      have hTypes32 : types.length < 4294967296 := by omega
      have hFunc32 : funcTypeIdx.length < 4294967296 := by omega
      have hBodies32 : funcBodies.length < 4294967296 := by omega
      have hGlob32 : globals.length < 4294967296 := by omega
      have hExp32 : exports.length + 1 < 4294967296 := by omega
      have hData32 : dataSegs.length < 4294967296 := by omega
      have hParams : ∀ t ∈ types, t.1.length < 4294967296 ∧
          t.2.length < 4294967296 := by
        intro t ht
        have h2 := ht2 t ht
        omega
      have hIdx32 : ∀ i ∈ funcTypeIdx, i < 4294967296 := by
        intro i hi
        have h2 := hidx i hi
        omega
      have hBodyOk : ∀ b ∈ funcBodies, bodyLabelOk b = true ∧
          ∀ i ∈ b, instrOk types i = true := by
        intro b hb
        exact ⟨hlabelok b hb, hinstrk b hb⟩
      have hMemEnc : (encMemory memPages).length < 4294967296 := by
        unfold encMemory
        simp only [List.length_append, List.length_cons, List.length_nil]
        have h1 := encUleb_length_le 1
        have h2 := encUleb_length_le memPages
        omega
      have hEncT : (encTypes types).length < 4294967296 := by omega
      have hEncF : (encFuncs funcTypeIdx).length < 4294967296 := by omega
      have hEncG : (encGlobals globals).length < 4294967296 := by omega
      have hEncE : (encExportsFor memPages exports).length < 4294967296 := by omega
      have hEncC : (encCode types funcLocals funcBodies).length < 4294967296 := by
        omega
      have hEncD : (encData dataSegs).length < 4294967296 := by omega
      have hCodeBodies : ∀ p ∈ funcBodies.zip funcLocals,
          (encBody types p.2 p.1).length < 4294967296 := by
        intro p hp
        obtain ⟨b, ls⟩ := p
        have hentry : encBody types ls b ∈
            (funcBodies.zip funcLocals).map (fun p => encBody types p.2 p.1) :=
          List.mem_map.mpr ⟨(b, ls), hp, rfl⟩
        have h1 := mem_length_le_flatten_length _ _ hentry
        have hEncC' := hEncC
        simp only [encCode, encVec, List.length_append] at hEncC'
        show (encBody types ls b).length < 4294967296
        omega
      have hExpHyps : ∀ e ∈ exports, e.1.toList.length < 4294967296 ∧
          e.2 < 4294967296 ∧ ∀ c ∈ e.1.toList, c.toNat < 256 := by
        intro e he
        have hentry : (encUleb e.1.toList.length ++
              e.1.toList.map (fun c : Char => UInt8.ofNat c.toNat) ++
              [0x00] ++ encUleb e.2) ∈
            (exports.map (fun e => encUleb e.1.toList.length ++
              e.1.toList.map (fun c : Char => UInt8.ofNat c.toNat) ++
              [0x00] ++ encUleb e.2)) :=
          List.mem_map.mpr ⟨e, he, rfl⟩
        have h1 := mem_length_le_flatten_length _ _ hentry
        have hEncE' := hEncE
        have hEncFlat : ((exports.map (fun e => encUleb e.1.toList.length ++
              e.1.toList.map (fun c : Char => UInt8.ofNat c.toNat) ++
              [0x00] ++ encUleb e.2)).flatten).length ≤ (encExportsFor memPages exports).length := by
          unfold encExportsFor
          by_cases hmp : memPages = 0
          · simp [hmp, encExports, encVec]
          · simp [hmp]
            omega
        have h2 : e.1.toList.length ≤ (encUleb e.1.toList.length ++
              e.1.toList.map (fun c : Char => UInt8.ofNat c.toNat) ++
              [0x00] ++ encUleb e.2).length := by
          simp only [List.length_append, List.length_map, List.length_cons,
            List.length_nil]
          have h3 := encUleb_length_pos e.2
          omega
        have h4 := hexpidx e he
        refine ⟨by omega, by omega, ?_⟩
        exact fun c hc => hexpchars e he c hc
      have hDataHyps : ∀ s ∈ dataSegs, s.1 < 4294967296 ∧
          s.2.length < 4294967296 := by
        intro s hs
        have h2 := hdatabounds s hs
        obtain ⟨ha, hb⟩ := h2
        omega
      have hPT := parseTypes_enc types hTypes32 hParams
      have hPF := parseIdxVec_enc funcTypeIdx hFunc32 hIdx32
      have hPM := parseMemory_enc memPages hpages (by omega)
      have hPG := parseGlobals_enc globals hGlob32
      have hPE := parseExports_encFor memPages exports hExp32 hExpHyps
      have hPC := parseCode_enc types ht1 funcLocals funcBodies hlen2.symm
        hBodies32 hlocs hBodyOk hCodeBodies
      have hPD := parseData_enc dataSegs hData32 hDataHyps
      have hAll1 : funcTypeIdx.all (fun i => i < types.length) = true := by
        simp only [List.all_eq_true, decide_eq_true_eq]
        exact hidx
      have hAll2 : exports.all (fun e => e.2 < funcTypeIdx.length) = true := by
        simp only [List.all_eq_true, decide_eq_true_eq]
        exact hexpidx
      by_cases hm : memPages = 0 <;> by_cases hg : globals = [] <;>
        by_cases hd : dataSegs = []
      · have hbytes : byteList (encodeWasm ⟨types, funcTypeIdx, funcLocals,
              funcBodies, memPages, globals, exports, dataSegs⟩) =
            [0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies))))) := by
          simp [encodeWasm, byteList, ofBytesList, hm, hg, hd, beq_iff_eq,
            List.append_assoc]
        have hb : ∀ s ∈ [(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)], s.1 < 4294967296 ∧
            s.2.length < 4294967296 := by
          intro s hs
          simp only [List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false] at hs
          rcases hs with h | h | h | h <;>
            first
              | (simp only [← h] <;>
                  first
                  | exact ⟨by decide, hEncT⟩
                  | exact ⟨by decide, hEncF⟩
                  | exact ⟨by decide, hMemEnc⟩
                  | exact ⟨by decide, hEncG⟩
                  | exact ⟨by decide, hEncE⟩
                  | exact ⟨by decide, hEncC⟩
                  | exact ⟨by decide, hEncD⟩)
              | (simp only [h] <;>
                  first
                  | exact ⟨by decide, hEncT⟩
                  | exact ⟨by decide, hEncF⟩
                  | exact ⟨by decide, hMemEnc⟩
                  | exact ⟨by decide, hEncG⟩
                  | exact ⟨by decide, hEncE⟩
                  | exact ⟨by decide, hEncC⟩
                  | exact ⟨by decide, hEncD⟩)
        have hsec : parseSectionsAux
            (([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies)))))).length + 1)
            (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies))))) = some [(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)] := by
          have h := parseSectionsAux_encSections [(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)] 1 [] [] (by decide)
            (by simp [parseSectionsAux]) hb
          have h' : parseSectionsAux (1 + [(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)].length)
              ([(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)].flatMap (fun s => encSection s.1 s.2)) =
              some [(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)] := by
            simpa using h
          have hmono : parseSectionsAux
              (([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies)))))).length + 1)
              ([(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)].flatMap (fun s => encSection s.1 s.2)) =
              some [(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)] := by
            apply parseSectionsAux_mono _ _ _ _ _ h'
            have hSeq : (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies))))) =
                [(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)].flatMap (fun s => encSection s.1 s.2) := by
              simp [List.flatMap_cons, List.append_assoc]
            have h1 := length_flatMap_ge (fun s => encSection s.1 s.2)
              (fun s => encSection_length_pos s.1 s.2) [(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)]
            rw [hSeq]
            simp only [List.length_append, List.length_cons, List.length_nil]
              at h1 ⊢
            omega
          simpa [List.flatMap_cons, List.append_assoc] using hmono
        have hfold : foldSectionsAux ([(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)].length + 1) ModBuild.empty
            [(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)] =
            some ⟨types, funcTypeIdx, funcLocals, funcBodies, memPages, globals,
              exports, dataSegs, none, dataSegs.length, 11⟩ := by
          simp [foldSectionsAux_succ_cons, foldSectionsAux, sectionRank,
            ModBuild.empty, applySection, hPT, hPF, hPM, hPG, hPE, hPC, hPD]
          try simp [hm, hg, hd]
        have htake : ([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies)))))).take 8 =
            [0, 97, 115, 109, 1, 0, 0, 0] := by
          rw [show (8 : Nat) =
            ([0, 97, 115, 109, 1, 0, 0, 0] : List UInt8).length from rfl]
          exact List.take_left
        have hdrop : ([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies)))))).drop 8 =
            (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies))))) := by
          rw [show (8 : Nat) =
            ([0, 97, 115, 109, 1, 0, 0, 0] : List UInt8).length from rfl]
          exact List.drop_left
        have hdec : decodeAuditWasm (encodeWasm ⟨types, funcTypeIdx, funcLocals,
              funcBodies, memPages, globals, exports, dataSegs⟩) =
            some ⟨types, funcTypeIdx, funcLocals, funcBodies, memPages, globals,
              exports, dataSegs⟩ := by
          unfold decodeAuditWasm
          rw [hbytes]
          simp only [htake, hdrop, hsec, hfold]
          simp [hlen1, hidx, hexpidx]
          exact ⟨hidx, fun a b hab => by
            have h2 : b < funcTypeIdx.length := hexpidx (a, b) hab
            omega⟩
        exact ⟨hdec, by rw [passesBinaryAudit, hdec]; rfl⟩
      · have hbytes : byteList (encodeWasm ⟨types, funcTypeIdx, funcLocals,
              funcBodies, memPages, globals, exports, dataSegs⟩) =
            [0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs)))))) := by
          simp [encodeWasm, byteList, ofBytesList, hm, hg, hd, beq_iff_eq,
            List.append_assoc]
        have hb : ∀ s ∈ [(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)], s.1 < 4294967296 ∧
            s.2.length < 4294967296 := by
          intro s hs
          simp only [List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false] at hs
          rcases hs with h | h | h | h | h <;>
            first
              | (simp only [← h] <;>
                  first
                  | exact ⟨by decide, hEncT⟩
                  | exact ⟨by decide, hEncF⟩
                  | exact ⟨by decide, hMemEnc⟩
                  | exact ⟨by decide, hEncG⟩
                  | exact ⟨by decide, hEncE⟩
                  | exact ⟨by decide, hEncC⟩
                  | exact ⟨by decide, hEncD⟩)
              | (simp only [h] <;>
                  first
                  | exact ⟨by decide, hEncT⟩
                  | exact ⟨by decide, hEncF⟩
                  | exact ⟨by decide, hMemEnc⟩
                  | exact ⟨by decide, hEncG⟩
                  | exact ⟨by decide, hEncE⟩
                  | exact ⟨by decide, hEncC⟩
                  | exact ⟨by decide, hEncD⟩)
        have hsec : parseSectionsAux
            (([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs))))))).length + 1)
            (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs)))))) = some [(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)] := by
          have h := parseSectionsAux_encSections [(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)] 1 [] [] (by decide)
            (by simp [parseSectionsAux]) hb
          have h' : parseSectionsAux (1 + [(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)].length)
              ([(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)].flatMap (fun s => encSection s.1 s.2)) =
              some [(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)] := by
            simpa using h
          have hmono : parseSectionsAux
              (([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs))))))).length + 1)
              ([(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)].flatMap (fun s => encSection s.1 s.2)) =
              some [(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)] := by
            apply parseSectionsAux_mono _ _ _ _ _ h'
            have hSeq : (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs)))))) =
                [(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)].flatMap (fun s => encSection s.1 s.2) := by
              simp [List.flatMap_cons, List.append_assoc]
            have h1 := length_flatMap_ge (fun s => encSection s.1 s.2)
              (fun s => encSection_length_pos s.1 s.2) [(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)]
            rw [hSeq]
            simp only [List.length_append, List.length_cons, List.length_nil]
              at h1 ⊢
            omega
          simpa [List.flatMap_cons, List.append_assoc] using hmono
        have hfold : foldSectionsAux ([(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)].length + 1) ModBuild.empty
            [(1, encTypes types), (3, encFuncs funcTypeIdx), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)] =
            some ⟨types, funcTypeIdx, funcLocals, funcBodies, memPages, globals,
              exports, dataSegs, none, dataSegs.length, 12⟩ := by
          simp [foldSectionsAux_succ_cons, foldSectionsAux, sectionRank,
            ModBuild.empty, applySection, hPT, hPF, hPM, hPG, hPE, hPC, hPD]
          try simp [hm, hg, hd]
        have htake : ([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs))))))).take 8 =
            [0, 97, 115, 109, 1, 0, 0, 0] := by
          rw [show (8 : Nat) =
            ([0, 97, 115, 109, 1, 0, 0, 0] : List UInt8).length from rfl]
          exact List.take_left
        have hdrop : ([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs))))))).drop 8 =
            (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs)))))) := by
          rw [show (8 : Nat) =
            ([0, 97, 115, 109, 1, 0, 0, 0] : List UInt8).length from rfl]
          exact List.drop_left
        have hdec : decodeAuditWasm (encodeWasm ⟨types, funcTypeIdx, funcLocals,
              funcBodies, memPages, globals, exports, dataSegs⟩) =
            some ⟨types, funcTypeIdx, funcLocals, funcBodies, memPages, globals,
              exports, dataSegs⟩ := by
          unfold decodeAuditWasm
          rw [hbytes]
          simp only [htake, hdrop, hsec, hfold]
          simp [hlen1, hidx, hexpidx]
          exact ⟨hidx, fun a b hab => by
            have h2 : b < funcTypeIdx.length := hexpidx (a, b) hab
            omega⟩
        exact ⟨hdec, by rw [passesBinaryAudit, hdec]; rfl⟩
      · have hbytes : byteList (encodeWasm ⟨types, funcTypeIdx, funcLocals,
              funcBodies, memPages, globals, exports, dataSegs⟩) =
            [0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies)))))) := by
          simp [encodeWasm, byteList, ofBytesList, hm, hg, hd, beq_iff_eq,
            List.append_assoc]
        have hb : ∀ s ∈ [(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)], s.1 < 4294967296 ∧
            s.2.length < 4294967296 := by
          intro s hs
          simp only [List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false] at hs
          rcases hs with h | h | h | h | h <;>
            first
              | (simp only [← h] <;>
                  first
                  | exact ⟨by decide, hEncT⟩
                  | exact ⟨by decide, hEncF⟩
                  | exact ⟨by decide, hMemEnc⟩
                  | exact ⟨by decide, hEncG⟩
                  | exact ⟨by decide, hEncE⟩
                  | exact ⟨by decide, hEncC⟩
                  | exact ⟨by decide, hEncD⟩)
              | (simp only [h] <;>
                  first
                  | exact ⟨by decide, hEncT⟩
                  | exact ⟨by decide, hEncF⟩
                  | exact ⟨by decide, hMemEnc⟩
                  | exact ⟨by decide, hEncG⟩
                  | exact ⟨by decide, hEncE⟩
                  | exact ⟨by decide, hEncC⟩
                  | exact ⟨by decide, hEncD⟩)
        have hsec : parseSectionsAux
            (([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies))))))).length + 1)
            (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies)))))) = some [(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)] := by
          have h := parseSectionsAux_encSections [(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)] 1 [] [] (by decide)
            (by simp [parseSectionsAux]) hb
          have h' : parseSectionsAux (1 + [(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)].length)
              ([(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)].flatMap (fun s => encSection s.1 s.2)) =
              some [(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)] := by
            simpa using h
          have hmono : parseSectionsAux
              (([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies))))))).length + 1)
              ([(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)].flatMap (fun s => encSection s.1 s.2)) =
              some [(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)] := by
            apply parseSectionsAux_mono _ _ _ _ _ h'
            have hSeq : (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies)))))) =
                [(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)].flatMap (fun s => encSection s.1 s.2) := by
              simp [List.flatMap_cons, List.append_assoc]
            have h1 := length_flatMap_ge (fun s => encSection s.1 s.2)
              (fun s => encSection_length_pos s.1 s.2) [(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)]
            rw [hSeq]
            simp only [List.length_append, List.length_cons, List.length_nil]
              at h1 ⊢
            omega
          simpa [List.flatMap_cons, List.append_assoc] using hmono
        have hfold : foldSectionsAux ([(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)].length + 1) ModBuild.empty
            [(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)] =
            some ⟨types, funcTypeIdx, funcLocals, funcBodies, memPages, globals,
              exports, dataSegs, none, dataSegs.length, 11⟩ := by
          simp [foldSectionsAux_succ_cons, foldSectionsAux, sectionRank,
            ModBuild.empty, applySection, hPT, hPF, hPM, hPG, hPE, hPC, hPD]
          try simp [hm, hg, hd]
        have htake : ([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies))))))).take 8 =
            [0, 97, 115, 109, 1, 0, 0, 0] := by
          rw [show (8 : Nat) =
            ([0, 97, 115, 109, 1, 0, 0, 0] : List UInt8).length from rfl]
          exact List.take_left
        have hdrop : ([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies))))))).drop 8 =
            (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies)))))) := by
          rw [show (8 : Nat) =
            ([0, 97, 115, 109, 1, 0, 0, 0] : List UInt8).length from rfl]
          exact List.drop_left
        have hdec : decodeAuditWasm (encodeWasm ⟨types, funcTypeIdx, funcLocals,
              funcBodies, memPages, globals, exports, dataSegs⟩) =
            some ⟨types, funcTypeIdx, funcLocals, funcBodies, memPages, globals,
              exports, dataSegs⟩ := by
          unfold decodeAuditWasm
          rw [hbytes]
          simp only [htake, hdrop, hsec, hfold]
          simp [hlen1, hidx, hexpidx]
          exact ⟨hidx, fun a b hab => by
            have h2 : b < funcTypeIdx.length := hexpidx (a, b) hab
            omega⟩
        exact ⟨hdec, by rw [passesBinaryAudit, hdec]; rfl⟩
      · have hbytes : byteList (encodeWasm ⟨types, funcTypeIdx, funcLocals,
              funcBodies, memPages, globals, exports, dataSegs⟩) =
            [0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs))))))) := by
          simp [encodeWasm, byteList, ofBytesList, hm, hg, hd, beq_iff_eq,
            List.append_assoc]
        have hb : ∀ s ∈ [(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)], s.1 < 4294967296 ∧
            s.2.length < 4294967296 := by
          intro s hs
          simp only [List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false] at hs
          rcases hs with h | h | h | h | h | h <;>
            first
              | (simp only [← h] <;>
                  first
                  | exact ⟨by decide, hEncT⟩
                  | exact ⟨by decide, hEncF⟩
                  | exact ⟨by decide, hMemEnc⟩
                  | exact ⟨by decide, hEncG⟩
                  | exact ⟨by decide, hEncE⟩
                  | exact ⟨by decide, hEncC⟩
                  | exact ⟨by decide, hEncD⟩)
              | (simp only [h] <;>
                  first
                  | exact ⟨by decide, hEncT⟩
                  | exact ⟨by decide, hEncF⟩
                  | exact ⟨by decide, hMemEnc⟩
                  | exact ⟨by decide, hEncG⟩
                  | exact ⟨by decide, hEncE⟩
                  | exact ⟨by decide, hEncC⟩
                  | exact ⟨by decide, hEncD⟩)
        have hsec : parseSectionsAux
            (([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs)))))))).length + 1)
            (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs))))))) = some [(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)] := by
          have h := parseSectionsAux_encSections [(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)] 1 [] [] (by decide)
            (by simp [parseSectionsAux]) hb
          have h' : parseSectionsAux (1 + [(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)].length)
              ([(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)].flatMap (fun s => encSection s.1 s.2)) =
              some [(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)] := by
            simpa using h
          have hmono : parseSectionsAux
              (([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs)))))))).length + 1)
              ([(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)].flatMap (fun s => encSection s.1 s.2)) =
              some [(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)] := by
            apply parseSectionsAux_mono _ _ _ _ _ h'
            have hSeq : (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs))))))) =
                [(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)].flatMap (fun s => encSection s.1 s.2) := by
              simp [List.flatMap_cons, List.append_assoc]
            have h1 := length_flatMap_ge (fun s => encSection s.1 s.2)
              (fun s => encSection_length_pos s.1 s.2) [(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)]
            rw [hSeq]
            simp only [List.length_append, List.length_cons, List.length_nil]
              at h1 ⊢
            omega
          simpa [List.flatMap_cons, List.append_assoc] using hmono
        have hfold : foldSectionsAux ([(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)].length + 1) ModBuild.empty
            [(1, encTypes types), (3, encFuncs funcTypeIdx), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)] =
            some ⟨types, funcTypeIdx, funcLocals, funcBodies, memPages, globals,
              exports, dataSegs, none, dataSegs.length, 12⟩ := by
          simp [foldSectionsAux_succ_cons, foldSectionsAux, sectionRank,
            ModBuild.empty, applySection, hPT, hPF, hPM, hPG, hPE, hPC, hPD]
          try simp [hm, hg, hd]
        have htake : ([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs)))))))).take 8 =
            [0, 97, 115, 109, 1, 0, 0, 0] := by
          rw [show (8 : Nat) =
            ([0, 97, 115, 109, 1, 0, 0, 0] : List UInt8).length from rfl]
          exact List.take_left
        have hdrop : ([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs)))))))).drop 8 =
            (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs))))))) := by
          rw [show (8 : Nat) =
            ([0, 97, 115, 109, 1, 0, 0, 0] : List UInt8).length from rfl]
          exact List.drop_left
        have hdec : decodeAuditWasm (encodeWasm ⟨types, funcTypeIdx, funcLocals,
              funcBodies, memPages, globals, exports, dataSegs⟩) =
            some ⟨types, funcTypeIdx, funcLocals, funcBodies, memPages, globals,
              exports, dataSegs⟩ := by
          unfold decodeAuditWasm
          rw [hbytes]
          simp only [htake, hdrop, hsec, hfold]
          simp [hlen1, hidx, hexpidx]
          exact ⟨hidx, fun a b hab => by
            have h2 : b < funcTypeIdx.length := hexpidx (a, b) hab
            omega⟩
        exact ⟨hdec, by rw [passesBinaryAudit, hdec]; rfl⟩
      · have hbytes : byteList (encodeWasm ⟨types, funcTypeIdx, funcLocals,
              funcBodies, memPages, globals, exports, dataSegs⟩) =
            [0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies)))))) := by
          simp [encodeWasm, byteList, ofBytesList, hm, hg, hd, beq_iff_eq,
            List.append_assoc]
        have hb : ∀ s ∈ [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)], s.1 < 4294967296 ∧
            s.2.length < 4294967296 := by
          intro s hs
          simp only [List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false] at hs
          rcases hs with h | h | h | h | h <;>
            first
              | (simp only [← h] <;>
                  first
                  | exact ⟨by decide, hEncT⟩
                  | exact ⟨by decide, hEncF⟩
                  | exact ⟨by decide, hMemEnc⟩
                  | exact ⟨by decide, hEncG⟩
                  | exact ⟨by decide, hEncE⟩
                  | exact ⟨by decide, hEncC⟩
                  | exact ⟨by decide, hEncD⟩)
              | (simp only [h] <;>
                  first
                  | exact ⟨by decide, hEncT⟩
                  | exact ⟨by decide, hEncF⟩
                  | exact ⟨by decide, hMemEnc⟩
                  | exact ⟨by decide, hEncG⟩
                  | exact ⟨by decide, hEncE⟩
                  | exact ⟨by decide, hEncC⟩
                  | exact ⟨by decide, hEncD⟩)
        have hsec : parseSectionsAux
            (([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies))))))).length + 1)
            (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies)))))) = some [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)] := by
          have h := parseSectionsAux_encSections [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)] 1 [] [] (by decide)
            (by simp [parseSectionsAux]) hb
          have h' : parseSectionsAux (1 + [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)].length)
              ([(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)].flatMap (fun s => encSection s.1 s.2)) =
              some [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)] := by
            simpa using h
          have hmono : parseSectionsAux
              (([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies))))))).length + 1)
              ([(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)].flatMap (fun s => encSection s.1 s.2)) =
              some [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)] := by
            apply parseSectionsAux_mono _ _ _ _ _ h'
            have hSeq : (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies)))))) =
                [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)].flatMap (fun s => encSection s.1 s.2) := by
              simp [List.flatMap_cons, List.append_assoc]
            have h1 := length_flatMap_ge (fun s => encSection s.1 s.2)
              (fun s => encSection_length_pos s.1 s.2) [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)]
            rw [hSeq]
            simp only [List.length_append, List.length_cons, List.length_nil]
              at h1 ⊢
            omega
          simpa [List.flatMap_cons, List.append_assoc] using hmono
        have hfold : foldSectionsAux ([(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)].length + 1) ModBuild.empty
            [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)] =
            some ⟨types, funcTypeIdx, funcLocals, funcBodies, memPages, globals,
              exports, dataSegs, none, dataSegs.length, 11⟩ := by
          simp [foldSectionsAux_succ_cons, foldSectionsAux, sectionRank,
            ModBuild.empty, applySection, hPT, hPF, hPM, hPG, hPE, hPC, hPD]
          try simp [hm, hg, hd]
        have htake : ([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies))))))).take 8 =
            [0, 97, 115, 109, 1, 0, 0, 0] := by
          rw [show (8 : Nat) =
            ([0, 97, 115, 109, 1, 0, 0, 0] : List UInt8).length from rfl]
          exact List.take_left
        have hdrop : ([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies))))))).drop 8 =
            (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies)))))) := by
          rw [show (8 : Nat) =
            ([0, 97, 115, 109, 1, 0, 0, 0] : List UInt8).length from rfl]
          exact List.drop_left
        have hdec : decodeAuditWasm (encodeWasm ⟨types, funcTypeIdx, funcLocals,
              funcBodies, memPages, globals, exports, dataSegs⟩) =
            some ⟨types, funcTypeIdx, funcLocals, funcBodies, memPages, globals,
              exports, dataSegs⟩ := by
          unfold decodeAuditWasm
          rw [hbytes]
          simp only [htake, hdrop, hsec, hfold]
          simp [hlen1, hidx, hexpidx]
          exact ⟨hidx, fun a b hab => by
            have h2 : b < funcTypeIdx.length := hexpidx (a, b) hab
            omega⟩
        exact ⟨hdec, by rw [passesBinaryAudit, hdec]; rfl⟩
      · have hbytes : byteList (encodeWasm ⟨types, funcTypeIdx, funcLocals,
              funcBodies, memPages, globals, exports, dataSegs⟩) =
            [0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs))))))) := by
          simp [encodeWasm, byteList, ofBytesList, hm, hg, hd, beq_iff_eq,
            List.append_assoc]
        have hb : ∀ s ∈ [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)], s.1 < 4294967296 ∧
            s.2.length < 4294967296 := by
          intro s hs
          simp only [List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false] at hs
          rcases hs with h | h | h | h | h | h <;>
            first
              | (simp only [← h] <;>
                  first
                  | exact ⟨by decide, hEncT⟩
                  | exact ⟨by decide, hEncF⟩
                  | exact ⟨by decide, hMemEnc⟩
                  | exact ⟨by decide, hEncG⟩
                  | exact ⟨by decide, hEncE⟩
                  | exact ⟨by decide, hEncC⟩
                  | exact ⟨by decide, hEncD⟩)
              | (simp only [h] <;>
                  first
                  | exact ⟨by decide, hEncT⟩
                  | exact ⟨by decide, hEncF⟩
                  | exact ⟨by decide, hMemEnc⟩
                  | exact ⟨by decide, hEncG⟩
                  | exact ⟨by decide, hEncE⟩
                  | exact ⟨by decide, hEncC⟩
                  | exact ⟨by decide, hEncD⟩)
        have hsec : parseSectionsAux
            (([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs)))))))).length + 1)
            (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs))))))) = some [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)] := by
          have h := parseSectionsAux_encSections [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)] 1 [] [] (by decide)
            (by simp [parseSectionsAux]) hb
          have h' : parseSectionsAux (1 + [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)].length)
              ([(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)].flatMap (fun s => encSection s.1 s.2)) =
              some [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)] := by
            simpa using h
          have hmono : parseSectionsAux
              (([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs)))))))).length + 1)
              ([(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)].flatMap (fun s => encSection s.1 s.2)) =
              some [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)] := by
            apply parseSectionsAux_mono _ _ _ _ _ h'
            have hSeq : (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs))))))) =
                [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)].flatMap (fun s => encSection s.1 s.2) := by
              simp [List.flatMap_cons, List.append_assoc]
            have h1 := length_flatMap_ge (fun s => encSection s.1 s.2)
              (fun s => encSection_length_pos s.1 s.2) [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)]
            rw [hSeq]
            simp only [List.length_append, List.length_cons, List.length_nil]
              at h1 ⊢
            omega
          simpa [List.flatMap_cons, List.append_assoc] using hmono
        have hfold : foldSectionsAux ([(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)].length + 1) ModBuild.empty
            [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)] =
            some ⟨types, funcTypeIdx, funcLocals, funcBodies, memPages, globals,
              exports, dataSegs, none, dataSegs.length, 12⟩ := by
          simp [foldSectionsAux_succ_cons, foldSectionsAux, sectionRank,
            ModBuild.empty, applySection, hPT, hPF, hPM, hPG, hPE, hPC, hPD]
          try simp [hm, hg, hd]
        have htake : ([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs)))))))).take 8 =
            [0, 97, 115, 109, 1, 0, 0, 0] := by
          rw [show (8 : Nat) =
            ([0, 97, 115, 109, 1, 0, 0, 0] : List UInt8).length from rfl]
          exact List.take_left
        have hdrop : ([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs)))))))).drop 8 =
            (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs))))))) := by
          rw [show (8 : Nat) =
            ([0, 97, 115, 109, 1, 0, 0, 0] : List UInt8).length from rfl]
          exact List.drop_left
        have hdec : decodeAuditWasm (encodeWasm ⟨types, funcTypeIdx, funcLocals,
              funcBodies, memPages, globals, exports, dataSegs⟩) =
            some ⟨types, funcTypeIdx, funcLocals, funcBodies, memPages, globals,
              exports, dataSegs⟩ := by
          unfold decodeAuditWasm
          rw [hbytes]
          simp only [htake, hdrop, hsec, hfold]
          simp [hlen1, hidx, hexpidx]
          exact ⟨hidx, fun a b hab => by
            have h2 : b < funcTypeIdx.length := hexpidx (a, b) hab
            omega⟩
        exact ⟨hdec, by rw [passesBinaryAudit, hdec]; rfl⟩
      · have hbytes : byteList (encodeWasm ⟨types, funcTypeIdx, funcLocals,
              funcBodies, memPages, globals, exports, dataSegs⟩) =
            [0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies))))))) := by
          simp [encodeWasm, byteList, ofBytesList, hm, hg, hd, beq_iff_eq,
            List.append_assoc]
        have hb : ∀ s ∈ [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)], s.1 < 4294967296 ∧
            s.2.length < 4294967296 := by
          intro s hs
          simp only [List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false] at hs
          rcases hs with h | h | h | h | h | h <;>
            first
              | (simp only [← h] <;>
                  first
                  | exact ⟨by decide, hEncT⟩
                  | exact ⟨by decide, hEncF⟩
                  | exact ⟨by decide, hMemEnc⟩
                  | exact ⟨by decide, hEncG⟩
                  | exact ⟨by decide, hEncE⟩
                  | exact ⟨by decide, hEncC⟩
                  | exact ⟨by decide, hEncD⟩)
              | (simp only [h] <;>
                  first
                  | exact ⟨by decide, hEncT⟩
                  | exact ⟨by decide, hEncF⟩
                  | exact ⟨by decide, hMemEnc⟩
                  | exact ⟨by decide, hEncG⟩
                  | exact ⟨by decide, hEncE⟩
                  | exact ⟨by decide, hEncC⟩
                  | exact ⟨by decide, hEncD⟩)
        have hsec : parseSectionsAux
            (([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies)))))))).length + 1)
            (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies))))))) = some [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)] := by
          have h := parseSectionsAux_encSections [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)] 1 [] [] (by decide)
            (by simp [parseSectionsAux]) hb
          have h' : parseSectionsAux (1 + [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)].length)
              ([(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)].flatMap (fun s => encSection s.1 s.2)) =
              some [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)] := by
            simpa using h
          have hmono : parseSectionsAux
              (([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies)))))))).length + 1)
              ([(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)].flatMap (fun s => encSection s.1 s.2)) =
              some [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)] := by
            apply parseSectionsAux_mono _ _ _ _ _ h'
            have hSeq : (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies))))))) =
                [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)].flatMap (fun s => encSection s.1 s.2) := by
              simp [List.flatMap_cons, List.append_assoc]
            have h1 := length_flatMap_ge (fun s => encSection s.1 s.2)
              (fun s => encSection_length_pos s.1 s.2) [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)]
            rw [hSeq]
            simp only [List.length_append, List.length_cons, List.length_nil]
              at h1 ⊢
            omega
          simpa [List.flatMap_cons, List.append_assoc] using hmono
        have hfold : foldSectionsAux ([(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)].length + 1) ModBuild.empty
            [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies)] =
            some ⟨types, funcTypeIdx, funcLocals, funcBodies, memPages, globals,
              exports, dataSegs, none, dataSegs.length, 11⟩ := by
          simp [foldSectionsAux_succ_cons, foldSectionsAux, sectionRank,
            ModBuild.empty, applySection, hPT, hPF, hPM, hPG, hPE, hPC, hPD]
          try simp [hm, hg, hd]
        have htake : ([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies)))))))).take 8 =
            [0, 97, 115, 109, 1, 0, 0, 0] := by
          rw [show (8 : Nat) =
            ([0, 97, 115, 109, 1, 0, 0, 0] : List UInt8).length from rfl]
          exact List.take_left
        have hdrop : ([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies)))))))).drop 8 =
            (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies))))))) := by
          rw [show (8 : Nat) =
            ([0, 97, 115, 109, 1, 0, 0, 0] : List UInt8).length from rfl]
          exact List.drop_left
        have hdec : decodeAuditWasm (encodeWasm ⟨types, funcTypeIdx, funcLocals,
              funcBodies, memPages, globals, exports, dataSegs⟩) =
            some ⟨types, funcTypeIdx, funcLocals, funcBodies, memPages, globals,
              exports, dataSegs⟩ := by
          unfold decodeAuditWasm
          rw [hbytes]
          simp only [htake, hdrop, hsec, hfold]
          simp [hlen1, hidx, hexpidx]
          exact ⟨hidx, fun a b hab => by
            have h2 : b < funcTypeIdx.length := hexpidx (a, b) hab
            omega⟩
        exact ⟨hdec, by rw [passesBinaryAudit, hdec]; rfl⟩
      · have hbytes : byteList (encodeWasm ⟨types, funcTypeIdx, funcLocals,
              funcBodies, memPages, globals, exports, dataSegs⟩) =
            [0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs)))))))) := by
          simp [encodeWasm, byteList, ofBytesList, hm, hg, hd, beq_iff_eq,
            List.append_assoc]
        have hb : ∀ s ∈ [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)], s.1 < 4294967296 ∧
            s.2.length < 4294967296 := by
          intro s hs
          simp only [List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false] at hs
          rcases hs with h | h | h | h | h | h | h <;>
            first
              | (simp only [← h] <;>
                  first
                  | exact ⟨by decide, hEncT⟩
                  | exact ⟨by decide, hEncF⟩
                  | exact ⟨by decide, hMemEnc⟩
                  | exact ⟨by decide, hEncG⟩
                  | exact ⟨by decide, hEncE⟩
                  | exact ⟨by decide, hEncC⟩
                  | exact ⟨by decide, hEncD⟩)
              | (simp only [h] <;>
                  first
                  | exact ⟨by decide, hEncT⟩
                  | exact ⟨by decide, hEncF⟩
                  | exact ⟨by decide, hMemEnc⟩
                  | exact ⟨by decide, hEncG⟩
                  | exact ⟨by decide, hEncE⟩
                  | exact ⟨by decide, hEncC⟩
                  | exact ⟨by decide, hEncD⟩)
        have hsec : parseSectionsAux
            (([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs))))))))).length + 1)
            (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs)))))))) = some [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)] := by
          have h := parseSectionsAux_encSections [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)] 1 [] [] (by decide)
            (by simp [parseSectionsAux]) hb
          have h' : parseSectionsAux (1 + [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)].length)
              ([(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)].flatMap (fun s => encSection s.1 s.2)) =
              some [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)] := by
            simpa using h
          have hmono : parseSectionsAux
              (([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs))))))))).length + 1)
              ([(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)].flatMap (fun s => encSection s.1 s.2)) =
              some [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)] := by
            apply parseSectionsAux_mono _ _ _ _ _ h'
            have hSeq : (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs)))))))) =
                [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)].flatMap (fun s => encSection s.1 s.2) := by
              simp [List.flatMap_cons, List.append_assoc]
            have h1 := length_flatMap_ge (fun s => encSection s.1 s.2)
              (fun s => encSection_length_pos s.1 s.2) [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)]
            rw [hSeq]
            simp only [List.length_append, List.length_cons, List.length_nil]
              at h1 ⊢
            omega
          simpa [List.flatMap_cons, List.append_assoc] using hmono
        have hfold : foldSectionsAux ([(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)].length + 1) ModBuild.empty
            [(1, encTypes types), (3, encFuncs funcTypeIdx), (5, encMemory memPages), (6, encGlobals globals), (7, encExportsFor memPages exports), (10, encCode types funcLocals funcBodies), (11, encData dataSegs)] =
            some ⟨types, funcTypeIdx, funcLocals, funcBodies, memPages, globals,
              exports, dataSegs, none, dataSegs.length, 12⟩ := by
          simp [foldSectionsAux_succ_cons, foldSectionsAux, sectionRank,
            ModBuild.empty, applySection, hPT, hPF, hPM, hPG, hPE, hPC, hPD]
          try simp [hm, hg, hd]
        have htake : ([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs))))))))).take 8 =
            [0, 97, 115, 109, 1, 0, 0, 0] := by
          rw [show (8 : Nat) =
            ([0, 97, 115, 109, 1, 0, 0, 0] : List UInt8).length from rfl]
          exact List.take_left
        have hdrop : ([0, 97, 115, 109, 1, 0, 0, 0] ++ (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs))))))))).drop 8 =
            (encSection 1 (encTypes types) ++ (encSection 3 (encFuncs funcTypeIdx) ++ (encSection 5 (encMemory memPages) ++ (encSection 6 (encGlobals globals) ++ (encSection 7 (encExportsFor memPages exports) ++ (encSection 10 (encCode types funcLocals funcBodies) ++ (encSection 11 (encData dataSegs)))))))) := by
          rw [show (8 : Nat) =
            ([0, 97, 115, 109, 1, 0, 0, 0] : List UInt8).length from rfl]
          exact List.drop_left
        have hdec : decodeAuditWasm (encodeWasm ⟨types, funcTypeIdx, funcLocals,
              funcBodies, memPages, globals, exports, dataSegs⟩) =
            some ⟨types, funcTypeIdx, funcLocals, funcBodies, memPages, globals,
              exports, dataSegs⟩ := by
          unfold decodeAuditWasm
          rw [hbytes]
          simp only [htake, hdrop, hsec, hfold]
          simp [hlen1, hidx, hexpidx]
          exact ⟨hidx, fun a b hab => by
            have h2 : b < funcTypeIdx.length := hexpidx (a, b) hab
            omega⟩
        exact ⟨hdec, by rw [passesBinaryAudit, hdec]; rfl⟩

theorem wellFormedAudit_initialMem_some (m : AuditModule) (h : wellFormedAudit m = true) :
    ∃ mem, initialMem m = some mem ∧ mem.length = m.memPages * 65536 := by
  have hbounds : ∀ s ∈ m.dataSegs, s.1 + s.2.length ≤ m.memPages * 65536 := by
    simp only [wellFormedAudit, Bool.and_eq_true, List.all_eq_true,
      decide_eq_true_eq, beq_iff_eq, and_assoc] at h
    intro s hs
    exact (h.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1 s hs).2.2
  have hfold : ∀ (segs : List (Nat × List UInt8)) (mem0 : List UInt8),
      mem0.length = m.memPages * 65536 →
      (∀ s ∈ segs, s.1 + s.2.length ≤ m.memPages * 65536) →
      ∃ mem, segs.foldl (fun acc seg =>
        match acc with
        | none => none
        | some mem =>
            if seg.1 + seg.2.length ≤ mem.length then
              some (WVal.writeLE mem seg.1 seg.2.length (WVal.readLE seg.2 0 seg.2.length))
            else none) (some mem0) = some mem ∧ mem.length = m.memPages * 65536 := by
    intro segs
    induction segs with
    | nil => intro mem0 hlen _; exact ⟨mem0, rfl, hlen⟩
    | cons s rest ih =>
        intro mem0 hlen hbs
        have hs := hbs s List.mem_cons_self
        have hle : s.1 + s.2.length ≤ mem0.length := by omega
        simp only [List.foldl_cons, hle, ↓reduceIte]
        apply ih
        · unfold WVal.writeLE
          simp only [List.length_append, List.length_take, List.length_drop, List.length_map,
            List.length_range]
          omega
        · intro x hx; exact hbs x (List.mem_cons_of_mem _ hx)
  exact hfold m.dataSegs (List.replicate (m.memPages * 65536) 0) (by simp) hbounds

end WrelaSpec
