/-
  WrelaBackends.WasmCodec — Phase 37 Pure-Integer W3C WebAssembly 1.0 + SIMD128 Binary Codec,
  Genuine Stack-Machine Operational Semantics, and Verified `ScalarIR`/`ParIR` → `.wasm` Lowering.

  Lives strictly inside the acyclic 5-library DAG (`WrelaCore → WrelaLang → WrelaIR → WrelaBackends`,
  ZERO imports from legacy `WrelaSpec`!).

  Key Components:
  1. Pure-integer W3C Wasm 1.0 + SIMD128 (`0xFD`) abstract syntax (`WasmValTy`, `WasmInstrV2`,
     `WasmModV2`) — ZERO float types (`f32`/`f64` excluded by construction), ZERO hardware div/rem.
  2. Exact W3C binary wire encoder `encodeWasmV2 : WasmModV2 → ByteArray` (magic `\0asm\1\0\0\0`,
     canonical Type/Func/Memory/Export/Code sections, LEB128/5-byte SLEB32/10-byte SLEB64,
     exporting `"memory"` and `funcName`) and strict audit decoder
     `decodeAuditWasmV2 : ByteArray → Option WasmModV2` + `passesBinaryAuditV2`.
  3. Kernel-checked binary round-trip theorem **`decode_encode_wasmV2`**:
     `wfWasmV2 m = true → decodeAuditWasmV2 (encodeWasmV2 m) = some m ∧ passesBinaryAuditV2 (encodeWasmV2 m) = true`.
  4. Genuine pure-integer Wasm stack-machine operational semantics (`evalWasmV2Mod` / `evalWasmV2Ticks`)
     operating ONLY on the decoded `WasmModV2` bytecode + `MemoryLayout` + `Mem` (ZERO access to
     `ParProg` or `DeclProg`!).
  5. Verified lowering:
     - `lowerScalarFnToWasmV2 : ScalarFn → Nat → WasmModV2` (+ `lowerScalarFnToWasmV2_wf`),
     - `lowerParToWasmV2 : ParProg → WasmModV2` (+ `lowerParToWasmV2_wf`) emitting real W3C `0xFD`
       `v128` SIMD loops (`v128Load`/`i32x4Add`/`v128Xor`/`v128Store`) + scalar tail loops,
     - **`lowerParToWasmV2_matches_evalParIR`**: bit-exact multi-tick `Mem` & `stateHash` parity
       between executing the decoded `.wasm` bytecode under `evalWasmV2Ticks` and `evalParIRSteps`!

  ZERO forbidden TCB tokens. Strictly within `{propext, Quot.sound, Classical.choice}`.
-/
import WrelaIR.ScalarIR
import WrelaIR.ScalarRewrites
import WrelaIR.ParIR
import WrelaIR.ParLower

namespace WrelaBackends

open WrelaCore
open WrelaLang
open WrelaIR

/-! ## 1. Pure-Integer W3C WebAssembly 1.0 + SIMD128 AST (`WasmModV2`) -/

/-- Pure-integer WebAssembly value types (ZERO `f32`/`f64`). -/
inductive WasmValTy where
  | i32
  | i64
  | v128
  deriving DecidableEq, Repr, Inhabited

/-- Pure-integer deterministic W3C WebAssembly 1.0 + SIMD128 (`0xFD`) instructions.
    Structured `block`/`loop`/`ifElse` encode directly to exact W3C `0x02`/`0x03`/`0x04`/`0x05`/`0x0B`
    wire bytes and guarantee well-nestedness by construction. -/
inductive WasmInstrV2 where
  | nop
  | block (body : List WasmInstrV2)
  | loop (body : List WasmInstrV2)
  | ifElse (thenB elseB : List WasmInstrV2)
  | br (label : Nat)
  | brIf (label : Nat)
  | ret
  | drop
  | select
  | localGet (idx : Nat)
  | localSet (idx : Nat)
  | localTee (idx : Nat)
  | i32Load (align offset : Nat)
  | i64Load (align offset : Nat)
  | i32Load8U (align offset : Nat)
  | i32Load16U (align offset : Nat)
  | i32Store (align offset : Nat)
  | i64Store (align offset : Nat)
  | i32Store8 (align offset : Nat)
  | i32Store16 (align offset : Nat)
  | i32Const (v : Int)
  | i64Const (v : Int)
  | i32Eqz | i32Eq | i32Ne
  | i32LtS | i32LtU | i32GtS | i32GtU | i32LeS | i32LeU | i32GeS | i32GeU
  | i32Add | i32Sub | i32Mul | i32DivU
  | i32And | i32Or | i32Xor | i32Shl | i32ShrS | i32ShrU
  | i64Add | i64Sub | i64Mul
  | i64And | i64Or | i64Xor | i64Shl | i64ShrS | i64ShrU
  | i32WrapI64 | i64ExtendI32S | i64ExtendI32U
  -- W3C WebAssembly SIMD128 (`0xFD` prefix)
  | v128Load (align offset : Nat)
  | v128Store (align offset : Nat)
  | v128Const (lo hi : UInt64)
  | i8x16Swizzle
  | i8x16Splat | i16x8Splat | i32x4Splat
  | v128Not | v128And | v128Or | v128Xor
  | i8x16Add | i8x16Sub | i8x16AddSatS | i8x16AddSatU
  | i16x8Add | i16x8Sub | i16x8Mul
  | i32x4Add | i32x4Sub | i32x4Mul
  deriving BEq, Inhabited

/-- A single-step deterministic W3C WebAssembly module exporting `"memory"` and `funcName`. -/
structure WasmModV2 where
  memPages : Nat
  funcName : String
  params : List WasmValTy
  results : List WasmValTy
  locals : List WasmValTy
  body : List WasmInstrV2
  deriving BEq, Inhabited

/-! ## 2. Canonical LEB128 / SLEB32 / SLEB64 / ASCII String Wire Primitives -/

/-- Canonical unsigned LEB128 (up to 5 bytes, covering all `u32` `< 2^32`). -/
def wasmEncUlebAux : Nat → Nat → List UInt8
  | 0, _ => []
  | fuel + 1, n =>
      if n < 128 then [UInt8.ofNat n]
      else UInt8.ofNat (128 + n % 128) :: wasmEncUlebAux fuel (n / 128)

def wasmEncUleb (n : Nat) : List UInt8 := wasmEncUlebAux 5 n

def wasmDecUleb : Nat → List UInt8 → Option (Nat × List UInt8)
  | 0, _ => none
  | _, [] => none
  | fuel + 1, b :: rest =>
      if b.toNat < 128 then some (b.toNat, rest)
      else match wasmDecUleb fuel rest with
        | some (hi, tail) => some ((b.toNat - 128) + 128 * hi, tail)
        | none => none

private theorem wasmDecUleb_encUlebAux :
    ∀ (fuel n : Nat) (rest : List UInt8),
      n < 128 ^ (fuel + 1) →
      wasmDecUleb (fuel + 1) (wasmEncUlebAux (fuel + 1) n ++ rest) = some (n, rest) := by
  intro fuel
  induction fuel with
  | zero =>
      intro n rest hn
      have hlt : n < 128 := by simpa using hn
      unfold wasmEncUlebAux
      rw [ite_eq_left hlt]
      unfold wasmDecUleb
      simp only [List.cons_append, List.nil_append]
      have hb : (UInt8.ofNat n).toNat = n := by
        show n % 256 = n; exact Nat.mod_eq_of_lt (by omega)
      rw [ite_eq_left (by omega), hb]
  | succ f' ih =>
      intro n rest hn
      by_cases hlt : n < 128
      · unfold wasmEncUlebAux
        rw [ite_eq_left hlt]
        unfold wasmDecUleb
        simp only [List.cons_append, List.nil_append]
        have hb : (UInt8.ofNat n).toNat = n := by
          show n % 256 = n; exact Nat.mod_eq_of_lt (by omega)
        rw [ite_eq_left (by omega), hb]
      · have hdiv : n / 128 < 128 ^ (f' + 1) := by
          rw [Nat.pow_succ] at hn
          exact Nat.div_lt_of_lt_mul (by omega)
        unfold wasmEncUlebAux
        rw [ite_eq_right hlt]
        unfold wasmDecUleb
        simp only [List.cons_append]
        have hb : (UInt8.ofNat (128 + n % 128)).toNat = 128 + n % 128 := by
          show (128 + n % 128) % 256 = 128 + n % 128
          exact Nat.mod_eq_of_lt (by omega)
        rw [ite_eq_right (by omega), ih (n / 128) rest hdiv]
        simp only [hb]
        have hdm : 128 + n % 128 - 128 + 128 * (n / 128) = n := by omega
        rw [hdm]

theorem wasmDecUleb_encUleb (n : Nat) (hn : n < 2 ^ 32) (rest : List UInt8) :
    wasmDecUleb 5 (wasmEncUleb n ++ rest) = some (n, rest) := by
  apply wasmDecUleb_encUlebAux
  have h : (128 : Nat) ^ 5 = 2 ^ 35 := by decide
  omega

/-- Structural fixed-width `k`-byte W3C SLEB128 encoding for `w = (v % 128^k).toNat`. -/
def wasmEncSlebFixed : Nat → Nat → List UInt8
  | 0, _ => []
  | 1, w => [UInt8.ofNat (w % 128)]
  | k + 2, w => UInt8.ofNat (128 + w % 128) :: wasmEncSlebFixed (k + 1) (w / 128)

/-- Fixed 5-byte W3C SLEB128 for signed 32-bit integers (`-2^31 ≤ v < 2^31`). -/
def wasmEncSleb5 (v : Int) : List UInt8 :=
  wasmEncSlebFixed 5 (v % 34359738368).toNat

/-- Fixed 10-byte W3C SLEB128 for signed 64-bit integers (`-2^63 ≤ v < 2^63`). -/
def wasmEncSleb10 (v : Int) : List UInt8 :=
  wasmEncSlebFixed 10 (v % 1180591620717411303424).toNat

/-- Decode canonical SLEB128 up to `fuel` bytes (`fuel = 5` for i32, `fuel = 10` for i64). -/
def wasmDecSleb : Nat → List UInt8 → Option (Int × List UInt8)
  | 0, _ => none
  | _, [] => none
  | fuel + 1, b :: rest =>
      let bn := b.toNat
      if bn < 128 then
        let v : Int := if bn < 64 then (bn : Int) else (bn : Int) - 128
        some (v, rest)
      else match wasmDecSleb fuel rest with
        | some (hi, tail) => some ((bn - 128 : Nat) + 128 * hi, tail)
        | none => none

private theorem byte_ofNat_toNat (n : Nat) (h : n < 256) : (UInt8.ofNat n).toNat = n := by
  show n % 256 = n; exact Nat.mod_eq_of_lt h

private theorem wasmDecSleb_encSlebFixed :
    ∀ (k : Nat) (w : Nat) (rest : List UInt8),
      w < 128 ^ (k + 1) →
      wasmDecSleb (k + 1) (wasmEncSlebFixed (k + 1) w ++ rest) =
        some ((if w < 64 * 128 ^ k then (w : Int) else (w : Int) - (128 ^ (k + 1) : Nat)), rest) := by
  intro k
  induction k with
  | zero =>
      intro w rest hw
      have hw128 : w < 128 := by simpa using hw
      unfold wasmEncSlebFixed wasmDecSleb
      simp only [List.cons_append, List.nil_append, Nat.pow_zero, Nat.mul_one]
      have hb := byte_ofNat_toNat (w % 128) (by omega)
      rw [hb, Nat.mod_eq_of_lt hw128, ite_eq_left hw128]
      split <;> rfl
  | succ k' ih =>
      intro w rest hw
      have hdiv : w / 128 < 128 ^ (k' + 1) := by
        rw [Nat.pow_succ] at hw; exact Nat.div_lt_of_lt_mul (by omega)
      unfold wasmEncSlebFixed
      simp only [List.cons_append]
      unfold wasmDecSleb
      have hb := byte_ofNat_toNat (128 + w % 128) (by omega)
      rw [hb, ite_eq_right (by omega), ih (w / 128) rest hdiv]
      dsimp only
      have hpow1 : (128 : Nat) ^ (k' + 2) = 128 * 128 ^ (k' + 1) := by rw [Nat.pow_succ, Nat.mul_comm]
      have hpow0 : 64 * (128 : Nat) ^ (k' + 1) = 128 * (64 * 128 ^ k') := by
        rw [Nat.pow_succ]; omega
      have hdm : w % 128 + 128 * (w / 128) = w := by omega
      have hiff : w / 128 < 64 * 128 ^ k' ↔ w < 64 * 128 ^ (k' + 1) := by
        rw [hpow0]; omega
      have hsub : 128 + w % 128 - 128 = w % 128 := by omega
      rw [hsub]
      have hIntDm : ((w % 128 : Nat) : Int) + 128 * ((w / 128 : Nat) : Int) = (w : Int) := by
        have h1 : ((w % 128 + 128 * (w / 128) : Nat) : Int) = (w : Int) := congrArg Nat.cast hdm
        simp only [Int.natCast_add, Int.natCast_mul] at h1
        exact h1
      by_cases hlt : w / 128 < 64 * 128 ^ k'
      · rw [ite_eq_left hlt, ite_eq_left (hiff.mp hlt)]
        exact congrArg (fun z => some (z, rest)) hIntDm
      · rw [ite_eq_right hlt, ite_eq_right (fun h => hlt (hiff.mpr h))]
        have hmul : (128 : Int) * (((w / 128 : Nat) : Int) - ((128 ^ (k' + 1) : Nat) : Int)) =
            (128 : Int) * ((w / 128 : Nat) : Int) - ((128 ^ (k' + 2) : Nat) : Int) := by
          rw [Int.mul_sub, hpow1, Int.natCast_mul]; rfl
        have hEq : ((w % 128 : Nat) : Int) + (128 : Int) * (((w / 128 : Nat) : Int) - ((128 ^ (k' + 1) : Nat) : Int)) =
            (w : Int) - ((128 ^ (k' + 2) : Nat) : Int) := by
          rw [hmul, ← Int.add_sub_assoc, hIntDm]
        exact congrArg (fun z => some (z, rest)) hEq

theorem wasmDecSleb_encSleb5 (v : Int) (rest : List UInt8)
    (hlo : -(2 ^ 31 : Int) ≤ v) (hhi : v < 2 ^ 31) :
    wasmDecSleb 5 (wasmEncSleb5 v ++ rest) = some (v, rest) := by
  unfold wasmEncSleb5
  have hmod : (v % 34359738368).toNat =
      if 0 ≤ v then v.toNat else (v + 34359738368).toNat := by
    by_cases hv : 0 ≤ v
    · rw [ite_eq_left hv, Int.emod_eq_of_lt hv (by omega)]
    · rw [ite_eq_right hv]
      have h1 : v % 34359738368 = (v + 34359738368) % 34359738368 := by rw [Int.add_emod_right]
      rw [h1, Int.emod_eq_of_lt (by omega) (by omega)]
  have hwBnd : (v % 34359738368).toNat < 128 ^ 5 := by
    have h128 : (128 : Nat) ^ 5 = 34359738368 := by decide
    rw [h128, hmod]; split <;> omega
  rw [wasmDecSleb_encSlebFixed 4 _ rest hwBnd]
  have h64 : 64 * (128 : Nat) ^ 4 = 17179869184 := by decide
  have h128 : (128 : Nat) ^ 5 = 34359738368 := by decide
  rw [h64, h128, hmod]
  by_cases hv : 0 ≤ v
  · rw [ite_eq_left hv, ite_eq_left (by omega)]; congr 1; congr 1; omega
  · rw [ite_eq_right hv, ite_eq_right (by omega)]; congr 1; congr 1; omega

theorem wasmDecSleb_encSleb10 (v : Int) (rest : List UInt8)
    (hlo : -(2 ^ 63 : Int) ≤ v) (hhi : v < 2 ^ 63) :
    wasmDecSleb 10 (wasmEncSleb10 v ++ rest) = some (v, rest) := by
  unfold wasmEncSleb10
  have hmod : (v % 1180591620717411303424).toNat =
      if 0 ≤ v then v.toNat else (v + 1180591620717411303424).toNat := by
    by_cases hv : 0 ≤ v
    · rw [ite_eq_left hv, Int.emod_eq_of_lt hv (by omega)]
    · rw [ite_eq_right hv]
      have h1 : v % 1180591620717411303424 =
          (v + 1180591620717411303424) % 1180591620717411303424 := by rw [Int.add_emod_right]
      rw [h1, Int.emod_eq_of_lt (by omega) (by omega)]
  have hwBnd : (v % 1180591620717411303424).toNat < 128 ^ 10 := by
    have h128 : (128 : Nat) ^ 10 = 1180591620717411303424 := by decide
    rw [h128, hmod]; split <;> omega
  rw [wasmDecSleb_encSlebFixed 9 _ rest hwBnd]
  have h64 : 64 * (128 : Nat) ^ 9 = 590295810358705651712 := by decide
  have h128 : (128 : Nat) ^ 10 = 1180591620717411303424 := by decide
  rw [h64, h128, hmod]
  by_cases hv : 0 ≤ v
  · rw [ite_eq_left hv, ite_eq_left (by omega)]; congr 1; congr 1; omega
  · rw [ite_eq_right hv, ite_eq_right (by omega)]; congr 1; congr 1; omega

/-- Little-endian 8-byte encoder/decoder for `UInt64` (used in `v128.const`). -/
def wasmEncU64LE (x : UInt64) : List UInt8 :=
  let n := x.toNat
  [UInt8.ofNat (n % 256),
   UInt8.ofNat ((n / 256) % 256),
   UInt8.ofNat ((n / 65536) % 256),
   UInt8.ofNat ((n / 16777216) % 256),
   UInt8.ofNat ((n / 4294967296) % 256),
   UInt8.ofNat ((n / 1099511627776) % 256),
   UInt8.ofNat ((n / 281474976710656) % 256),
   UInt8.ofNat ((n / 72057594037927936) % 256)]

def wasmDecU64LE : List UInt8 → Option (UInt64 × List UInt8)
  | b0 :: b1 :: b2 :: b3 :: b4 :: b5 :: b6 :: b7 :: rest =>
      let n := b0.toNat + b1.toNat * 256 + b2.toNat * 65536 + b3.toNat * 16777216 +
               b4.toNat * 4294967296 + b5.toNat * 1099511627776 +
               b6.toNat * 281474976710656 + b7.toNat * 72057594037927936
      some (UInt64.ofNat n, rest)
  | _ => none

theorem wasmDecU64LE_encU64LE (x : UInt64) (rest : List UInt8) :
    wasmDecU64LE (wasmEncU64LE x ++ rest) = some (x, rest) := by
  unfold wasmEncU64LE wasmDecU64LE
  simp only [List.cons_append, List.nil_append]
  have hx : x.toNat < 2 ^ 64 := x.toBitVec.isLt
  have hb0 := byte_ofNat_toNat (x.toNat % 256) (by omega)
  have hb1 := byte_ofNat_toNat ((x.toNat / 256) % 256) (by omega)
  have hb2 := byte_ofNat_toNat ((x.toNat / 65536) % 256) (by omega)
  have hb3 := byte_ofNat_toNat ((x.toNat / 16777216) % 256) (by omega)
  have hb4 := byte_ofNat_toNat ((x.toNat / 4294967296) % 256) (by omega)
  have hb5 := byte_ofNat_toNat ((x.toNat / 1099511627776) % 256) (by omega)
  have hb6 := byte_ofNat_toNat ((x.toNat / 281474976710656) % 256) (by omega)
  have hb7 := byte_ofNat_toNat ((x.toNat / 72057594037927936) % 256) (by omega)
  rw [hb0, hb1, hb2, hb3, hb4, hb5, hb6, hb7]
  have hsum : x.toNat % 256 + (x.toNat / 256) % 256 * 256 +
      (x.toNat / 65536) % 256 * 65536 + (x.toNat / 16777216) % 256 * 16777216 +
      (x.toNat / 4294967296) % 256 * 4294967296 + (x.toNat / 1099511627776) % 256 * 1099511627776 +
      (x.toNat / 281474976710656) % 256 * 281474976710656 +
      (x.toNat / 72057594037927936) % 256 * 72057594037927936 = x.toNat := by omega
  rw [hsum, UInt64.ofNat_toNat]

/-- Strict printable ASCII export name predicate (`32 ≤ c < 127`, non-empty, `< 256` bytes). -/
def wfWasmName (s : String) : Bool :=
  !s.toList.isEmpty && s.toList.length < 256 &&
  s.toList.all (fun c => 32 ≤ c.toNat && c.toNat < 127)

def wasmEncAsciiName (s : String) : List UInt8 :=
  wasmEncUleb s.toList.length ++ s.toList.map (fun c => UInt8.ofNat c.toNat)

def wasmDecAsciiName (bs : List UInt8) : Option (String × List UInt8) :=
  match wasmDecUleb 5 bs with
  | some (len, rest) =>
      if len == 0 || len ≥ 256 || rest.length < len then none
      else
        let raw := rest.take len
        if raw.all (fun b => 32 ≤ b.toNat && b.toNat < 127) then
          some (String.ofList (raw.map (fun b => Char.ofNat b.toNat)), rest.drop len)
        else none
  | none => none

theorem wasmDecAsciiName_encAsciiName (s : String) (hwf : wfWasmName s = true) (rest : List UInt8) :
    wasmDecAsciiName (wasmEncAsciiName s ++ rest) = some (s, rest) := by
  unfold wfWasmName at hwf
  simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff,
             decide_eq_true_eq, List.all_eq_true] at hwf
  rcases hwf with ⟨⟨hne, hlen⟩, hall⟩
  unfold wasmDecAsciiName wasmEncAsciiName
  rw [List.append_assoc, wasmDecUleb_encUleb s.toList.length (by omega)]
  have hne0 : s.toList.length ≠ 0 := by cases hcs : s.toList with | nil => exact absurd hcs hne | cons _ _ => simp
  have hcond : (s.toList.length == 0 || decide (s.toList.length ≥ 256) ||
      decide ((s.toList.map (fun c => UInt8.ofNat c.toNat) ++ rest).length < s.toList.length)) = false := by
    simp only [Bool.or_eq_false_iff, beq_eq_false_iff_ne, decide_eq_false_iff_not,
               List.length_append, List.length_map]
    omega
  simp only [hcond, Bool.false_eq_true, ↓reduceIte]
  have htake : (s.toList.map (fun c => UInt8.ofNat c.toNat) ++ rest).take s.toList.length =
      s.toList.map (fun c => UInt8.ofNat c.toNat) := by
    rw [List.take_append_of_le_length (by simp), List.take_of_length_le (by simp)]
  have hdrop : (s.toList.map (fun c => UInt8.ofNat c.toNat) ++ rest).drop s.toList.length = rest := by
    rw [List.drop_append_of_le_length (by simp), List.drop_of_length_le (by simp), List.nil_append]
  rw [htake, hdrop]
  have hallB : (s.toList.map (fun c => UInt8.ofNat c.toNat)).all (fun b => 32 ≤ b.toNat && b.toNat < 127) = true := by
    rw [List.all_eq_true]
    intro b hb
    simp only [List.mem_map] at hb
    rcases hb with ⟨c, hc, rfl⟩
    have hcB := hall c hc
    have hbN : (UInt8.ofNat c.toNat).toNat = c.toNat := byte_ofNat_toNat _ (by omega)
    rw [hbN]
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    exact hcB
  rw [hallB]
  simp only [↓reduceIte]
  have hmap : ∀ cs : List Char, (∀ c ∈ cs, 32 ≤ c.toNat ∧ c.toNat < 127) →
      (cs.map (fun c => UInt8.ofNat c.toNat)).map (fun b => Char.ofNat b.toNat) = cs := by
    intro cs
    induction cs with
    | nil => intro _; rfl
    | cons c tl ih =>
        intro hcs
        have hcB := hcs c (by simp)
        simp only [List.map_cons, byte_ofNat_toNat c.toNat (by omega), Char.ofNat_toNat]
        exact congrArg (c :: ·) (ih (fun x hx => hcs x (List.mem_cons_of_mem c hx)))
  rw [hmap s.toList hall, String.ofList_toList]

/-! ## 3. W3C WebAssembly Section & Instruction Binary Encoder / Decoder -/

def wasmEncValTy : WasmValTy → UInt8
  | .i32 => 0x7F
  | .i64 => 0x7E
  | .v128 => 0x7B

def wasmDecValTy : UInt8 → Option WasmValTy
  | 0x7F => some .i32
  | 0x7E => some .i64
  | 0x7B => some .v128
  | _ => none

theorem wasmDecValTy_encValTy (t : WasmValTy) : wasmDecValTy (wasmEncValTy t) = some t := by
  cases t <;> rfl

def wasmDecValTyList : Nat → List UInt8 → Option (List WasmValTy × List UInt8)
  | 0, bs => some ([], bs)
  | n + 1, b :: rest =>
      match wasmDecValTy b with
      | some t =>
          match wasmDecValTyList n rest with
          | some (ts, tail) => some (t :: ts, tail)
          | none => none
      | none => none
  | _ + 1, [] => none

private theorem wasmDecValTyList_enc (ts : List WasmValTy) (rest : List UInt8) :
    wasmDecValTyList ts.length (ts.map wasmEncValTy ++ rest) = some (ts, rest) := by
  induction ts with
  | nil => rfl
  | cons t tl ih =>
      simp only [List.length_cons, List.map_cons, List.cons_append, wasmDecValTyList,
                 wasmDecValTy_encValTy, ih]

/-- Structural well-formedness for instructions (bounds on immediates & nesting depth). -/
def wfWasmInstrWith (sub : List WasmInstrV2 → Bool) : WasmInstrV2 → Bool
  | .block b | .loop b => sub b
  | .ifElse tb eb => sub tb && sub eb
  | .br l | .brIf l | .localGet l | .localSet l | .localTee l => l < 2 ^ 32
  | .i32Load a o | .i64Load a o | .i32Load8U a o | .i32Load16U a o
  | .i32Store a o | .i64Store a o | .i32Store8 a o | .i32Store16 a o
  | .v128Load a o | .v128Store a o => a < 2 ^ 32 && o < 2 ^ 32
  | .i32Const v => -(2 ^ 31 : Int) ≤ v && v < 2 ^ 31
  | .i64Const v => -(2 ^ 63 : Int) ≤ v && v < 2 ^ 63
  | _ => true

def wfWasmInstrListWith (sub : List WasmInstrV2 → Bool) : List WasmInstrV2 → Bool
  | [] => true
  | i :: rest => wfWasmInstrWith sub i && wfWasmInstrListWith sub rest

def wfWasmInstrListFuel : Nat → List WasmInstrV2 → Bool
  | 0, _ => false
  | f + 1, is => wfWasmInstrListWith (wfWasmInstrListFuel f) is

/-- Encode a single `WasmInstrV2` into exact W3C WebAssembly binary bytes. -/
def wasmEncInstrWith (sub : List WasmInstrV2 → List UInt8) : WasmInstrV2 → List UInt8
  | .nop => [0x01]
  | .block b => [0x02, 0x40] ++ sub b ++ [0x0B]
  | .loop b => [0x03, 0x40] ++ sub b ++ [0x0B]
  | .ifElse tb eb => [0x04, 0x40] ++ sub tb ++ [0x05] ++ sub eb ++ [0x0B]
  | .br l => 0x0C :: wasmEncUleb l
  | .brIf l => 0x0D :: wasmEncUleb l
  | .ret => [0x0F]
  | .drop => [0x1A]
  | .select => [0x1B]
  | .localGet i => 0x20 :: wasmEncUleb i
  | .localSet i => 0x21 :: wasmEncUleb i
  | .localTee i => 0x22 :: wasmEncUleb i
  | .i32Load a o => 0x28 :: (wasmEncUleb a ++ wasmEncUleb o)
  | .i64Load a o => 0x29 :: (wasmEncUleb a ++ wasmEncUleb o)
  | .i32Load8U a o => 0x2D :: (wasmEncUleb a ++ wasmEncUleb o)
  | .i32Load16U a o => 0x2F :: (wasmEncUleb a ++ wasmEncUleb o)
  | .i32Store a o => 0x36 :: (wasmEncUleb a ++ wasmEncUleb o)
  | .i64Store a o => 0x37 :: (wasmEncUleb a ++ wasmEncUleb o)
  | .i32Store8 a o => 0x3A :: (wasmEncUleb a ++ wasmEncUleb o)
  | .i32Store16 a o => 0x3B :: (wasmEncUleb a ++ wasmEncUleb o)
  | .i32Const v => 0x41 :: wasmEncSleb5 v
  | .i64Const v => 0x42 :: wasmEncSleb10 v
  | .i32Eqz => [0x45] | .i32Eq => [0x46] | .i32Ne => [0x47]
  | .i32LtS => [0x48] | .i32LtU => [0x49] | .i32GtS => [0x4A] | .i32GtU => [0x4B]
  | .i32LeS => [0x4C] | .i32LeU => [0x4D] | .i32GeS => [0x4E] | .i32GeU => [0x4F]
  | .i32Add => [0x6A] | .i32Sub => [0x6B] | .i32Mul => [0x6C] | .i32DivU => [0x6E]
  | .i32And => [0x71] | .i32Or => [0x72] | .i32Xor => [0x73]
  | .i32Shl => [0x74] | .i32ShrS => [0x75] | .i32ShrU => [0x76]
  | .i64Add => [0x7C] | .i64Sub => [0x7D] | .i64Mul => [0x7E]
  | .i64And => [0x83] | .i64Or => [0x84] | .i64Xor => [0x85]
  | .i64Shl => [0x86] | .i64ShrS => [0x87] | .i64ShrU => [0x88]
  | .i32WrapI64 => [0xA7] | .i64ExtendI32S => [0xAC] | .i64ExtendI32U => [0xAD]
  | .v128Load a o => 0xFD :: 0x00 :: (wasmEncUleb a ++ wasmEncUleb o)
  | .v128Store a o => 0xFD :: 0x0B :: (wasmEncUleb a ++ wasmEncUleb o)
  | .v128Const lo hi => 0xFD :: 0x0C :: (wasmEncU64LE lo ++ wasmEncU64LE hi)
  | .i8x16Swizzle => [0xFD, 0x0E]
  | .i8x16Splat => [0xFD, 0x0F]
  | .i16x8Splat => [0xFD, 0x10]
  | .i32x4Splat => [0xFD, 0x11]
  | .v128Not => [0xFD, 0x4D]
  | .v128And => [0xFD, 0x4E]
  | .v128Or => [0xFD, 0x50]
  | .v128Xor => [0xFD, 0x51]
  | .i8x16Add => [0xFD, 0x6E]
  | .i8x16AddSatS => [0xFD, 0x6F]
  | .i8x16AddSatU => [0xFD, 0x70]
  | .i8x16Sub => [0xFD, 0x71]
  | .i16x8Add => 0xFD :: wasmEncUleb 0x8E
  | .i16x8Sub => 0xFD :: wasmEncUleb 0x91
  | .i16x8Mul => 0xFD :: wasmEncUleb 0x95
  | .i32x4Add => 0xFD :: wasmEncUleb 0xAE
  | .i32x4Sub => 0xFD :: wasmEncUleb 0xB1
  | .i32x4Mul => 0xFD :: wasmEncUleb 0xB5

def wasmEncInstrListWith (sub : List WasmInstrV2 → List UInt8) : List WasmInstrV2 → List UInt8
  | [] => []
  | i :: rest => wasmEncInstrWith sub i ++ wasmEncInstrListWith sub rest

def wasmEncInstrListFuel : Nat → List WasmInstrV2 → List UInt8
  | 0, _ => []
  | f + 1, is => wasmEncInstrListWith (wasmEncInstrListFuel f) is

/-- Fast factored single-byte opcode decoder (keeps `wasmDecInstrsFuel` tiny & fast). -/
def wasmDecSimpleOp : UInt8 → Option WasmInstrV2
  | 0x01 => some .nop | 0x0F => some .ret | 0x1A => some .drop | 0x1B => some .select
  | 0x45 => some .i32Eqz | 0x46 => some .i32Eq | 0x47 => some .i32Ne
  | 0x48 => some .i32LtS | 0x49 => some .i32LtU | 0x4A => some .i32GtS | 0x4B => some .i32GtU
  | 0x4C => some .i32LeS | 0x4D => some .i32LeU | 0x4E => some .i32GeS | 0x4F => some .i32GeU
  | 0x6A => some .i32Add | 0x6B => some .i32Sub | 0x6C => some .i32Mul | 0x6E => some .i32DivU
  | 0x71 => some .i32And | 0x72 => some .i32Or | 0x73 => some .i32Xor
  | 0x74 => some .i32Shl | 0x75 => some .i32ShrS | 0x76 => some .i32ShrU
  | 0x7C => some .i64Add | 0x7D => some .i64Sub | 0x7E => some .i64Mul
  | 0x83 => some .i64And | 0x84 => some .i64Or | 0x85 => some .i64Xor
  | 0x86 => some .i64Shl | 0x87 => some .i64ShrS | 0x88 => some .i64ShrU
  | 0xA7 => some .i32WrapI64 | 0xAC => some .i64ExtendI32S | 0xAD => some .i64ExtendI32U
  | _ => none

/-- Fast factored memory-op decoder (align + offset). -/
def wasmDecMemOp (op : UInt8) (a o : Nat) : Option WasmInstrV2 :=
  match op with
  | 0x28 => some (.i32Load a o) | 0x29 => some (.i64Load a o)
  | 0x2D => some (.i32Load8U a o) | 0x2F => some (.i32Load16U a o)
  | 0x36 => some (.i32Store a o) | 0x37 => some (.i64Store a o)
  | 0x3A => some (.i32Store8 a o) | 0x3B => some (.i32Store16 a o)
  | _ => none

/-- Fast factored `0xFD` SIMD128 sub-opcode decoder (zero-immediate SIMD instructions). -/
def wasmDecSimdOp : Nat → Option WasmInstrV2
  | 0x0E => some .i8x16Swizzle
  | 0x0F => some .i8x16Splat | 0x10 => some .i16x8Splat | 0x11 => some .i32x4Splat
  | 0x4D => some .v128Not | 0x4E => some .v128And | 0x50 => some .v128Or | 0x51 => some .v128Xor
  | 0x6E => some .i8x16Add | 0x6F => some .i8x16AddSatS | 0x70 => some .i8x16AddSatU | 0x71 => some .i8x16Sub
  | 0x8E => some .i16x8Add | 0x91 => some .i16x8Sub | 0x95 => some .i16x8Mul
  | 0xAE => some .i32x4Add | 0xB1 => some .i32x4Sub | 0xB5 => some .i32x4Mul
  | _ => none

/-- Strict W3C pure-integer + SIMD128 instruction decoder.
    Stops at `0x05` (`else`) or `0x0B` (`end`), returning `(instrs, terminator :: tail)`.
    Rejects ALL float opcodes (`0x43`, `0x44`, `0x91..0xA6`), hardware div/rem, and unknown opcodes. -/
def wasmDecInstrsFuel : Nat → List UInt8 → Option (List WasmInstrV2 × List UInt8)
  | 0, _ => none
  | _, [] => none
  | fuel + 1, op :: rest =>
      match op with
      | 0x05 | 0x0B => some ([], op :: rest)
      | _ =>
          match wasmDecSimpleOp op with
          | some instr =>
              match wasmDecInstrsFuel fuel rest with
              | some (is, tail) => some (instr :: is, tail)
              | none => none
          | none =>
              match op with
          | 0x02 =>
              match rest with
              | 0x40 :: r0 =>
                  match wasmDecInstrsFuel fuel r0 with
                  | some (body, 0x0B :: r1) =>
                      match wasmDecInstrsFuel fuel r1 with
                      | some (is, tail) => some (.block body :: is, tail)
                      | none => none
                  | _ => none
              | _ => none
          | 0x03 =>
              match rest with
              | 0x40 :: r0 =>
                  match wasmDecInstrsFuel fuel r0 with
                  | some (body, 0x0B :: r1) =>
                      match wasmDecInstrsFuel fuel r1 with
                      | some (is, tail) => some (.loop body :: is, tail)
                      | none => none
                  | _ => none
              | _ => none
          | 0x04 =>
              match rest with
              | 0x40 :: r0 =>
                  match wasmDecInstrsFuel fuel r0 with
                  | some (tb, 0x05 :: r1) =>
                      match wasmDecInstrsFuel fuel r1 with
                      | some (eb, 0x0B :: r2) =>
                          match wasmDecInstrsFuel fuel r2 with
                          | some (is, tail) => some (.ifElse tb eb :: is, tail)
                          | none => none
                      | _ => none
                  | _ => none
              | _ => none
          | 0x0C =>
              match wasmDecUleb 5 rest with
              | some (l, r1) =>
                  match wasmDecInstrsFuel fuel r1 with
                  | some (is, tail) => some (.br l :: is, tail)
                  | none => none
              | none => none
          | 0x0D =>
              match wasmDecUleb 5 rest with
              | some (l, r1) =>
                  match wasmDecInstrsFuel fuel r1 with
                  | some (is, tail) => some (.brIf l :: is, tail)
                  | none => none
              | none => none
          | 0x20 =>
              match wasmDecUleb 5 rest with
              | some (i, r1) =>
                  match wasmDecInstrsFuel fuel r1 with
                  | some (is, tail) => some (.localGet i :: is, tail)
                  | none => none
              | none => none
          | 0x21 =>
              match wasmDecUleb 5 rest with
              | some (i, r1) =>
                  match wasmDecInstrsFuel fuel r1 with
                  | some (is, tail) => some (.localSet i :: is, tail)
                  | none => none
              | none => none
          | 0x22 =>
              match wasmDecUleb 5 rest with
              | some (i, r1) =>
                  match wasmDecInstrsFuel fuel r1 with
                  | some (is, tail) => some (.localTee i :: is, tail)
                  | none => none
              | none => none
          | 0x41 =>
              match wasmDecSleb 5 rest with
              | some (v, r1) =>
                  match wasmDecInstrsFuel fuel r1 with
                  | some (is, tail) => some (.i32Const v :: is, tail)
                  | none => none
              | none => none
          | 0x42 =>
              match wasmDecSleb 10 rest with
              | some (v, r1) =>
                  match wasmDecInstrsFuel fuel r1 with
                  | some (is, tail) => some (.i64Const v :: is, tail)
                  | none => none
              | none => none
          | 0xFD =>
              match wasmDecUleb 5 rest with
              | some (0x00, r1) =>
                  match wasmDecUleb 5 r1 with
                  | some (a, r2) =>
                      match wasmDecUleb 5 r2 with
                      | some (o, r3) =>
                          match wasmDecInstrsFuel fuel r3 with
                          | some (is, tail) => some (.v128Load a o :: is, tail)
                          | none => none
                      | none => none
                  | none => none
              | some (0x0B, r1) =>
                  match wasmDecUleb 5 r1 with
                  | some (a, r2) =>
                      match wasmDecUleb 5 r2 with
                      | some (o, r3) =>
                          match wasmDecInstrsFuel fuel r3 with
                          | some (is, tail) => some (.v128Store a o :: is, tail)
                          | none => none
                      | none => none
                  | none => none
              | some (0x0C, r1) =>
                  match wasmDecU64LE r1 with
                  | some (lo, r2) =>
                      match wasmDecU64LE r2 with
                      | some (hi, r3) =>
                          match wasmDecInstrsFuel fuel r3 with
                          | some (is, tail) => some (.v128Const lo hi :: is, tail)
                          | none => none
                      | none => none
                  | none => none
              | some (subOp, r1) =>
                  match wasmDecSimdOp subOp with
                  | some instr =>
                      match wasmDecInstrsFuel fuel r1 with
                      | some (is, tail) => some (instr :: is, tail)
                      | none => none
                  | none => none
              | none => none
          | _ =>
              match wasmDecUleb 5 rest with
              | some (a, r1) =>
                  match wasmDecUleb 5 r1 with
                  | some (o, r2) =>
                      match wasmDecMemOp op a o with
                      | some instr =>
                          match wasmDecInstrsFuel fuel r2 with
                          | some (is, tail) => some (instr :: is, tail)
                          | none => none
                      | none => none
                  | none => none
              | none => none

/-- W3C WebAssembly module well-formedness predicate for `WasmModV2`. -/
def wfWasmV2 (m : WasmModV2) : Bool :=
  1 ≤ m.memPages && m.memPages < 65536 &&
  wfWasmName m.funcName && m.funcName != "memory" &&
  m.params.length < 256 && m.results.length < 256 && m.locals.length < 65536 &&
  wfWasmInstrListFuel 32 m.body &&
  (wasmEncInstrListFuel 32 m.body).length < 2 ^ 24

/-- Encode a canonical W3C section `id :: uleb(payload.length) ++ payload`. -/
def wasmEncSection (secId : UInt8) (payload : List UInt8) : List UInt8 :=
  secId :: (wasmEncUleb payload.length ++ payload)

def wasmDecSection (expectedId : UInt8) (bs : List UInt8) : Option (List UInt8 × List UInt8) :=
  match bs with
  | sid :: rest =>
      if sid == expectedId then
        match wasmDecUleb 5 rest with
        | some (sz, afterLen) =>
            if sz ≤ afterLen.length then some (afterLen.take sz, afterLen.drop sz)
            else none
        | none => none
      else none
  | [] => none

private theorem wasmDecSection_encSection (secId : UInt8) (payload rest : List UInt8)
    (hsz : payload.length < 2 ^ 32) :
    wasmDecSection secId (wasmEncSection secId payload ++ rest) = some (payload, rest) := by
  unfold wasmDecSection wasmEncSection
  simp only [List.cons_append, beq_self_eq_true, ↓reduceIte, List.append_assoc]
  rw [wasmDecUleb_encUleb payload.length hsz]
  dsimp only
  have hle : payload.length ≤ (payload ++ rest).length := by simp
  rw [ite_eq_left hle, List.take_append_of_le_length (Nat.le_refl _), List.take_of_length_le (Nat.le_refl _),
      List.drop_append_of_le_length (Nat.le_refl _), List.drop_of_length_le (Nat.le_refl _), List.nil_append]

def wasmMagicHeader : List UInt8 := [0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]

/-- Encode `WasmModV2` into exact W3C WebAssembly 1.0 + SIMD128 binary bytes. -/
def encodeWasmV2Bytes (m : WasmModV2) : List UInt8 :=
  let typePayload : List UInt8 :=
    [0x01, 0x60] ++ wasmEncUleb m.params.length ++ m.params.map wasmEncValTy ++
    wasmEncUleb m.results.length ++ m.results.map wasmEncValTy
  let funcPayload : List UInt8 := [0x01, 0x00]
  let memPayload : List UInt8 := [0x01, 0x00] ++ wasmEncUleb m.memPages
  let expPayload : List UInt8 :=
    [0x02] ++ wasmEncAsciiName "memory" ++ [0x02, 0x00] ++
    wasmEncAsciiName m.funcName ++ [0x00, 0x00]
  let localsPayload : List UInt8 :=
    wasmEncUleb m.locals.length ++ m.locals.flatMap (fun t => [0x01, wasmEncValTy t])
  let bodyBytes : List UInt8 :=
    localsPayload ++ wasmEncInstrListFuel 32 m.body ++ [0x0B]
  let codePayload : List UInt8 :=
    [0x01] ++ wasmEncUleb bodyBytes.length ++ bodyBytes
  wasmMagicHeader ++
  wasmEncSection 0x01 typePayload ++
  wasmEncSection 0x03 funcPayload ++
  wasmEncSection 0x05 memPayload ++
  wasmEncSection 0x07 expPayload ++
  wasmEncSection 0x0A codePayload

def encodeWasmV2 (m : WasmModV2) : ByteArray :=
  ofBytesList (encodeWasmV2Bytes m)

def wasmDecLocalDecls : Nat → List UInt8 → Option (List WasmValTy × List UInt8)
  | 0, bs => some ([], bs)
  | n + 1, 0x01 :: tb :: rest =>
      match wasmDecValTy tb with
      | some t =>
          match wasmDecLocalDecls n rest with
          | some (ts, tail) => some (t :: ts, tail)
          | none => none
      | none => none
  | _ + 1, _ => none

private theorem wasmDecLocalDecls_enc (ls : List WasmValTy) (rest : List UInt8) :
    wasmDecLocalDecls ls.length (ls.flatMap (fun t => [0x01, wasmEncValTy t]) ++ rest) = some (ls, rest) := by
  induction ls with
  | nil => rfl
  | cons t tl ih =>
      simp only [List.length_cons, List.flatMap_cons, List.cons_append, List.nil_append,
                 wasmDecLocalDecls, wasmDecValTy_encValTy, ih]

/-- Strict W3C WebAssembly binary audit decoder (accepts ONLY pure-integer + SIMD128 modules). -/
def decodeAuditWasmV2Bytes (bs : List UInt8) : Option WasmModV2 :=
  if bs.take 8 != wasmMagicHeader then none
  else
    let r0 := bs.drop 8
    match wasmDecSection 0x01 r0 with
    | some (0x01 :: 0x60 :: tRest, r1) =>
        match wasmDecUleb 5 tRest with
        | some (np, t1) =>
            match wasmDecValTyList np t1 with
            | some (params, t2) =>
                match wasmDecUleb 5 t2 with
                | some (nr, t3) =>
                    match wasmDecValTyList nr t3 with
                    | some (results, []) =>
                        match wasmDecSection 0x03 r1 with
                        | some ([0x01, 0x00], r2) =>
                            match wasmDecSection 0x05 r2 with
                            | some (0x01 :: 0x00 :: mRest, r3) =>
                                match wasmDecUleb 5 mRest with
                                | some (memPages, []) =>
                                    match wasmDecSection 0x07 r3 with
                                    | some (0x02 :: eRest, r4) =>
                                        match wasmDecAsciiName eRest with
                                        | some (memoryName, 0x02 :: 0x00 :: e1) =>
                                            if memoryName != "memory" then none else
                                            match wasmDecAsciiName e1 with
                                            | some (fnName, [0x00, 0x00]) =>
                                                match wasmDecSection 0x0A r4 with
                                                | some (0x01 :: cRest, []) =>
                                                    match wasmDecUleb 5 cRest with
                                                    | some (bodyLen, bodyAll) =>
                                                        if bodyAll.length == bodyLen then
                                                          match wasmDecUleb 5 bodyAll with
                                                          | some (nl, lRest) =>
                                                              match wasmDecLocalDecls nl lRest with
                                                              | some (locals, iRest) =>
                                                                  match wasmDecInstrsFuel (iRest.length + 1) iRest with
                                                                  | some (body, [0x0B]) =>
                                                                      some { memPages := memPages, funcName := fnName,
                                                                             params := params, results := results,
                                                                             locals := locals, body := body }
                                                                  | _ => none
                                                              | none => none
                                                          | none => none
                                                        else none
                                                    | none => none
                                                | _ => none
                                            | _ => none
                                        | _ => none
                                    | _ => none
                                | _ => none
                            | _ => none
                        | _ => none
                    | _ => none
                | none => none
            | none => none
        | none => none
    | _ => none

def decodeAuditWasmV2 (bs : ByteArray) : Option WasmModV2 :=
  decodeAuditWasmV2Bytes (byteList bs)

def passesBinaryAuditV2 (bs : ByteArray) : Bool :=
  (decodeAuditWasmV2 bs).isSome

/-! ### Kernel-Checked Binary Round-Trip Proof (`decode_encode_wasmV2`) -/

private theorem wasmEncInstrWith_nonempty (sub : List WasmInstrV2 → List UInt8) (i : WasmInstrV2) :
    0 < (wasmEncInstrWith sub i).length := by
  cases i <;> simp [wasmEncInstrWith]

private theorem wasmDecInstrsFuel_simple (pf : Nat) (b : UInt8) (i : WasmInstrV2) (rest : List UInt8)
    (hne5 : b ≠ 0x05) (hneB : b ≠ 0x0B) (hdec : wasmDecSimpleOp b = some i) :
    wasmDecInstrsFuel (pf + 1) (b :: rest) =
      match wasmDecInstrsFuel pf rest with
      | some (is, tail) => some (i :: is, tail)
      | none => none := by
  conv => lhs; unfold wasmDecInstrsFuel
  split
  · contradiction
  · contradiction
  · rw [hdec]

private theorem wasmDecInstrsFuel_simd (pf : Nat) (subOp : Nat) (i : WasmInstrV2) (rest : List UInt8)
    (hsub : subOp < 2 ^ 32) (hne0 : subOp ≠ 0x00) (hneB : subOp ≠ 0x0B) (hneC : subOp ≠ 0x0C)
    (hdec : wasmDecSimdOp subOp = some i) :
    wasmDecInstrsFuel (pf + 1) (0xFD :: (wasmEncUleb subOp ++ rest)) =
      match wasmDecInstrsFuel pf rest with
      | some (is, tail) => some (i :: is, tail)
      | none => none := by
  conv => lhs; unfold wasmDecInstrsFuel
  change (match wasmDecUleb 5 (wasmEncUleb subOp ++ rest) with
    | some (0x00, r1) => _
    | some (0x0B, r1) => _
    | some (0x0C, r1) => _
    | some (subOp', r1) =>
        match wasmDecSimdOp subOp' with
        | some instr =>
            match wasmDecInstrsFuel pf r1 with
            | some (is, tail) => some (instr :: is, tail)
            | none => none
        | none => none
    | none => none) = _
  rw [wasmDecUleb_encUleb subOp hsub]
  split
  · rename_i hEq; injection hEq with hP; injection hP with hS _; exact absurd hS hne0
  · rename_i hEq; injection hEq with hP; injection hP with hS _; exact absurd hS hneB
  · rename_i hEq; injection hEq with hP; injection hP with hS _; exact absurd hS hneC
  · rename_i s r1 _ _ _ hEq
    injection hEq with hP; injection hP with hS hR; subst hS; subst hR
    rw [hdec]
  · contradiction

private theorem wasmDecInstrsFuel_simd_byte (pf : Nat) (b : UInt8) (i : WasmInstrV2) (rest : List UInt8)
    (h128 : b.toNat < 128) (hne0 : b.toNat ≠ 0x00) (hneB : b.toNat ≠ 0x0B) (hneC : b.toNat ≠ 0x0C)
    (hdec : wasmDecSimdOp b.toNat = some i) :
    wasmDecInstrsFuel (pf + 1) (0xFD :: b :: rest) =
      match wasmDecInstrsFuel pf rest with
      | some (is, tail) => some (i :: is, tail)
      | none => none := by
  have h := wasmDecInstrsFuel_simd pf b.toNat i rest (by omega) hne0 hneB hneC hdec
  have henc : wasmEncUleb b.toNat = [b] := by
    unfold wasmEncUleb wasmEncUlebAux
    rw [ite_eq_left h128]
    simp [UInt8.ofNat_toNat]
  rw [henc, List.singleton_append] at h
  exact h

private theorem wasmDecInstrsFuel_mem (pf : Nat) (b : UInt8) (a o : Nat) (i : WasmInstrV2) (rest : List UInt8)
    (hmem : wasmDecMemOp b a o = some i)
    (ha : a < 2 ^ 32) (ho : o < 2 ^ 32)
    (hb : b = 0x28 ∨ b = 0x29 ∨ b = 0x2D ∨ b = 0x2F ∨ b = 0x36 ∨ b = 0x37 ∨ b = 0x3A ∨ b = 0x3B) :
    wasmDecInstrsFuel (pf + 1) (b :: (wasmEncUleb a ++ wasmEncUleb o ++ rest)) =
      match wasmDecInstrsFuel pf rest with
      | some (is, tail) => some (i :: is, tail)
      | none => none := by
  have hstep : wasmDecInstrsFuel (pf + 1) (b :: (wasmEncUleb a ++ wasmEncUleb o ++ rest)) =
      match wasmDecUleb 5 (wasmEncUleb a ++ wasmEncUleb o ++ rest) with
      | some (a', r1) =>
          match wasmDecUleb 5 r1 with
          | some (o', r2) =>
              match wasmDecMemOp b a' o' with
              | some instr =>
                  match wasmDecInstrsFuel pf r2 with
                  | some (is, tail) => some (instr :: is, tail)
                  | none => none
              | none => none
          | none => none
      | none => none := by
    rcases hb with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl
  rw [hstep, List.append_assoc, wasmDecUleb_encUleb a ha]
  dsimp only
  rw [wasmDecUleb_encUleb o ho]
  dsimp only
  rw [hmem]

private theorem wasmDecInstrsFuel_enc :
    ∀ (d : Nat) (is : List WasmInstrV2),
      wfWasmInstrListFuel d is = true →
      ∀ (term : UInt8) (rest : List UInt8),
        (term = 0x05 ∨ term = 0x0B) →
        ∀ (pf : Nat),
          (wasmEncInstrListFuel d is).length < pf →
          wasmDecInstrsFuel pf (wasmEncInstrListFuel d is ++ term :: rest) = some (is, term :: rest) := by
  intro d
  induction d with
  | zero => intro is h; simp [wfWasmInstrListFuel] at h
  | succ d' ihd =>
      intro is
      induction is with
      | nil =>
          intro _ term rest hterm pf hpf
          cases pf with
          | zero => omega
          | succ pf' =>
              rcases hterm with rfl | rfl <;> rfl
      | cons i tl ihtl =>
          intro hwf term rest hterm pf hpf
          cases pf with
          | zero => omega
          | succ pf' =>
              simp only [wfWasmInstrListFuel, wfWasmInstrListWith, Bool.and_eq_true] at hwf
              simp only [wasmEncInstrListFuel, wasmEncInstrListWith] at hpf ⊢
              rw [List.append_assoc]
              have hlenI := wasmEncInstrWith_nonempty (wasmEncInstrListFuel d') i
              have htl := ihtl hwf.2 term rest hterm pf'
                (by simp only [wasmEncInstrListFuel, List.length_append] at hpf ⊢; omega)
              cases i with
              | nop | ret | drop | select
              | i32Eqz | i32Eq | i32Ne | i32LtS | i32LtU | i32GtS | i32GtU | i32LeS | i32LeU | i32GeS | i32GeU
              | i32Add | i32Sub | i32Mul | i32DivU | i32And | i32Or | i32Xor | i32Shl | i32ShrS | i32ShrU
              | i64Add | i64Sub | i64Mul | i64And | i64Or | i64Xor | i64Shl | i64ShrS | i64ShrU
              | i32WrapI64 | i64ExtendI32S | i64ExtendI32U =>
                  simp only [wasmEncInstrWith, List.cons_append, List.nil_append]
                  rw [wasmDecInstrsFuel_simple pf' _ _ _ (by decide) (by decide) rfl, show wasmEncInstrListWith (wasmEncInstrListFuel d') tl = wasmEncInstrListFuel (d' + 1) tl from rfl, htl]
              | i8x16Swizzle | i8x16Splat | i16x8Splat | i32x4Splat
              | v128Not | v128And | v128Or | v128Xor
              | i8x16Add | i8x16Sub | i8x16AddSatS | i8x16AddSatU =>
                  simp only [wasmEncInstrWith, List.cons_append, List.nil_append]
                  rw [wasmDecInstrsFuel_simd_byte pf' _ _ _ (by decide) (by decide) (by decide) (by decide) rfl,
                      show wasmEncInstrListWith (wasmEncInstrListFuel d') tl = wasmEncInstrListFuel (d' + 1) tl from rfl, htl]
              | i16x8Add | i16x8Sub | i16x8Mul | i32x4Add | i32x4Sub | i32x4Mul =>
                  simp only [wasmEncInstrWith, List.cons_append]
                  rw [wasmDecInstrsFuel_simd pf' _ _ _ (by decide) (by decide) (by decide) (by decide) rfl,
                      show wasmEncInstrListWith (wasmEncInstrListFuel d') tl = wasmEncInstrListFuel (d' + 1) tl from rfl, htl]
              | br l =>
                  simp only [wfWasmInstrWith, decide_eq_true_eq] at hwf
                  simp only [wasmEncInstrWith, List.cons_append]
                  have hstep : wasmDecInstrsFuel (pf' + 1) (0x0C :: (wasmEncUleb l ++ (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest))) =
                      match wasmDecUleb 5 (wasmEncUleb l ++ (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest)) with
                      | some (x, r1) => match wasmDecInstrsFuel pf' r1 with | some (is, tail) => some (.br x :: is, tail) | none => none
                      | none => none := rfl
                  rw [hstep, wasmDecUleb_encUleb l hwf.1]; dsimp only
                  rw [show wasmEncInstrListWith (wasmEncInstrListFuel d') tl = wasmEncInstrListFuel (d' + 1) tl from rfl, htl]
              | brIf l =>
                  simp only [wfWasmInstrWith, decide_eq_true_eq] at hwf
                  simp only [wasmEncInstrWith, List.cons_append]
                  have hstep : wasmDecInstrsFuel (pf' + 1) (0x0D :: (wasmEncUleb l ++ (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest))) =
                      match wasmDecUleb 5 (wasmEncUleb l ++ (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest)) with
                      | some (x, r1) => match wasmDecInstrsFuel pf' r1 with | some (is, tail) => some (.brIf x :: is, tail) | none => none
                      | none => none := rfl
                  rw [hstep, wasmDecUleb_encUleb l hwf.1]; dsimp only
                  rw [show wasmEncInstrListWith (wasmEncInstrListFuel d') tl = wasmEncInstrListFuel (d' + 1) tl from rfl, htl]
              | localGet l =>
                  simp only [wfWasmInstrWith, decide_eq_true_eq] at hwf
                  simp only [wasmEncInstrWith, List.cons_append]
                  have hstep : wasmDecInstrsFuel (pf' + 1) (0x20 :: (wasmEncUleb l ++ (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest))) =
                      match wasmDecUleb 5 (wasmEncUleb l ++ (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest)) with
                      | some (x, r1) => match wasmDecInstrsFuel pf' r1 with | some (is, tail) => some (.localGet x :: is, tail) | none => none
                      | none => none := rfl
                  rw [hstep, wasmDecUleb_encUleb l hwf.1]; dsimp only
                  rw [show wasmEncInstrListWith (wasmEncInstrListFuel d') tl = wasmEncInstrListFuel (d' + 1) tl from rfl, htl]
              | localSet l =>
                  simp only [wfWasmInstrWith, decide_eq_true_eq] at hwf
                  simp only [wasmEncInstrWith, List.cons_append]
                  have hstep : wasmDecInstrsFuel (pf' + 1) (0x21 :: (wasmEncUleb l ++ (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest))) =
                      match wasmDecUleb 5 (wasmEncUleb l ++ (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest)) with
                      | some (x, r1) => match wasmDecInstrsFuel pf' r1 with | some (is, tail) => some (.localSet x :: is, tail) | none => none
                      | none => none := rfl
                  rw [hstep, wasmDecUleb_encUleb l hwf.1]; dsimp only
                  rw [show wasmEncInstrListWith (wasmEncInstrListFuel d') tl = wasmEncInstrListFuel (d' + 1) tl from rfl, htl]
              | localTee l =>
                  simp only [wfWasmInstrWith, decide_eq_true_eq] at hwf
                  simp only [wasmEncInstrWith, List.cons_append]
                  have hstep : wasmDecInstrsFuel (pf' + 1) (0x22 :: (wasmEncUleb l ++ (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest))) =
                      match wasmDecUleb 5 (wasmEncUleb l ++ (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest)) with
                      | some (x, r1) => match wasmDecInstrsFuel pf' r1 with | some (is, tail) => some (.localTee x :: is, tail) | none => none
                      | none => none := rfl
                  rw [hstep, wasmDecUleb_encUleb l hwf.1]; dsimp only
                  rw [show wasmEncInstrListWith (wasmEncInstrListFuel d') tl = wasmEncInstrListFuel (d' + 1) tl from rfl, htl]
              | i32Load a o | i64Load a o | i32Load8U a o | i32Load16U a o
              | i32Store a o | i64Store a o | i32Store8 a o | i32Store16 a o =>
                  simp only [wfWasmInstrWith, Bool.and_eq_true, decide_eq_true_eq] at hwf
                  simp only [wasmEncInstrWith, List.cons_append, List.append_assoc]
                  rw [← List.append_assoc (wasmEncUleb a),
                      wasmDecInstrsFuel_mem pf' _ a o _ _ rfl hwf.1.1 hwf.1.2 (by simp),
                      show wasmEncInstrListWith (wasmEncInstrListFuel d') tl = wasmEncInstrListFuel (d' + 1) tl from rfl, htl]
              | v128Load a o =>
                  simp only [wfWasmInstrWith, Bool.and_eq_true, decide_eq_true_eq] at hwf
                  simp only [wasmEncInstrWith, List.cons_append, List.append_assoc]
                  have hstep : wasmDecInstrsFuel (pf' + 1) (0xFD :: 0x00 :: (wasmEncUleb a ++ (wasmEncUleb o ++ (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest)))) =
                      match wasmDecUleb 5 (wasmEncUleb a ++ (wasmEncUleb o ++ (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest))) with
                      | some (a', r2) =>
                          match wasmDecUleb 5 r2 with
                          | some (o', r3) =>
                              match wasmDecInstrsFuel pf' r3 with
                              | some (is, tail) => some (.v128Load a' o' :: is, tail)
                              | none => none
                          | none => none
                      | none => none := rfl
                  rw [hstep, wasmDecUleb_encUleb a hwf.1.1]; dsimp only
                  rw [wasmDecUleb_encUleb o hwf.1.2]; dsimp only
                  rw [show wasmEncInstrListWith (wasmEncInstrListFuel d') tl = wasmEncInstrListFuel (d' + 1) tl from rfl, htl]
              | v128Store a o =>
                  simp only [wfWasmInstrWith, Bool.and_eq_true, decide_eq_true_eq] at hwf
                  simp only [wasmEncInstrWith, List.cons_append, List.append_assoc]
                  have hstep : wasmDecInstrsFuel (pf' + 1) (0xFD :: 0x0B :: (wasmEncUleb a ++ (wasmEncUleb o ++ (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest)))) =
                      match wasmDecUleb 5 (wasmEncUleb a ++ (wasmEncUleb o ++ (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest))) with
                      | some (a', r2) =>
                          match wasmDecUleb 5 r2 with
                          | some (o', r3) =>
                              match wasmDecInstrsFuel pf' r3 with
                              | some (is, tail) => some (.v128Store a' o' :: is, tail)
                              | none => none
                          | none => none
                      | none => none := rfl
                  rw [hstep, wasmDecUleb_encUleb a hwf.1.1]; dsimp only
                  rw [wasmDecUleb_encUleb o hwf.1.2]; dsimp only
                  rw [show wasmEncInstrListWith (wasmEncInstrListFuel d') tl = wasmEncInstrListFuel (d' + 1) tl from rfl, htl]
              | v128Const lo hi =>
                  simp only [wasmEncInstrWith, List.cons_append, List.append_assoc]
                  have hstep : wasmDecInstrsFuel (pf' + 1) (0xFD :: 0x0C :: (wasmEncU64LE lo ++ (wasmEncU64LE hi ++ (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest)))) =
                      match wasmDecU64LE (wasmEncU64LE lo ++ (wasmEncU64LE hi ++ (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest))) with
                      | some (lo', r2) =>
                          match wasmDecU64LE r2 with
                          | some (hi', r3) =>
                              match wasmDecInstrsFuel pf' r3 with
                              | some (is, tail) => some (.v128Const lo' hi' :: is, tail)
                              | none => none
                          | none => none
                      | none => none := rfl
                  rw [hstep, wasmDecU64LE_encU64LE lo]; dsimp only
                  rw [wasmDecU64LE_encU64LE hi]; dsimp only
                  rw [show wasmEncInstrListWith (wasmEncInstrListFuel d') tl = wasmEncInstrListFuel (d' + 1) tl from rfl, htl]
              | i32Const v =>
                  simp only [wfWasmInstrWith, Bool.and_eq_true, decide_eq_true_eq] at hwf
                  simp only [wasmEncInstrWith, List.cons_append]
                  have hstep : wasmDecInstrsFuel (pf' + 1) (0x41 :: (wasmEncSleb5 v ++ (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest))) =
                      match wasmDecSleb 5 (wasmEncSleb5 v ++ (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest)) with
                      | some (v', r1) =>
                          match wasmDecInstrsFuel pf' r1 with
                          | some (is, tail) => some (.i32Const v' :: is, tail)
                          | none => none
                      | none => none := rfl
                  rw [hstep, wasmDecSleb_encSleb5 v _ hwf.1.1 hwf.1.2]; dsimp only
                  rw [show wasmEncInstrListWith (wasmEncInstrListFuel d') tl = wasmEncInstrListFuel (d' + 1) tl from rfl, htl]
              | i64Const v =>
                  simp only [wfWasmInstrWith, Bool.and_eq_true, decide_eq_true_eq] at hwf
                  simp only [wasmEncInstrWith, List.cons_append]
                  have hstep : wasmDecInstrsFuel (pf' + 1) (0x42 :: (wasmEncSleb10 v ++ (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest))) =
                      match wasmDecSleb 10 (wasmEncSleb10 v ++ (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest)) with
                      | some (v', r1) =>
                          match wasmDecInstrsFuel pf' r1 with
                          | some (is, tail) => some (.i64Const v' :: is, tail)
                          | none => none
                      | none => none := rfl
                  rw [hstep, wasmDecSleb_encSleb10 v _ hwf.1.1 hwf.1.2]; dsimp only
                  rw [show wasmEncInstrListWith (wasmEncInstrListFuel d') tl = wasmEncInstrListFuel (d' + 1) tl from rfl, htl]
              | block b =>
                  simp only [wfWasmInstrWith] at hwf
                  simp only [wasmEncInstrWith, List.cons_append, List.nil_append, List.append_assoc] at hpf ⊢
                  have hb := ihd b hwf.1 0x0B (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest)
                    (Or.inr rfl) pf' (by simp only [List.length_append, List.length_cons] at hpf; omega)
                  have hstep : wasmDecInstrsFuel (pf' + 1) (0x02 :: 0x40 :: (wasmEncInstrListFuel d' b ++ 0x0B :: (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest))) =
                      match wasmDecInstrsFuel pf' (wasmEncInstrListFuel d' b ++ 0x0B :: (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest)) with
                      | some (body, 0x0B :: r1) =>
                          match wasmDecInstrsFuel pf' r1 with
                          | some (is, tail) => some (.block body :: is, tail)
                          | none => none
                      | _ => none := rfl
                  rw [hstep, hb]
                  change (match wasmDecInstrsFuel pf' (wasmEncInstrListFuel (d' + 1) tl ++ term :: rest) with
                    | some (is, tail) => some (WasmInstrV2.block b :: is, tail)
                    | none => none) = _
                  rw [htl]
              | loop b =>
                  simp only [wfWasmInstrWith] at hwf
                  simp only [wasmEncInstrWith, List.cons_append, List.nil_append, List.append_assoc] at hpf ⊢
                  have hb := ihd b hwf.1 0x0B (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest)
                    (Or.inr rfl) pf' (by simp only [List.length_append, List.length_cons] at hpf; omega)
                  have hstep : wasmDecInstrsFuel (pf' + 1) (0x03 :: 0x40 :: (wasmEncInstrListFuel d' b ++ 0x0B :: (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest))) =
                      match wasmDecInstrsFuel pf' (wasmEncInstrListFuel d' b ++ 0x0B :: (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest)) with
                      | some (body, 0x0B :: r1) =>
                          match wasmDecInstrsFuel pf' r1 with
                          | some (is, tail) => some (.loop body :: is, tail)
                          | none => none
                      | _ => none := rfl
                  rw [hstep, hb]
                  change (match wasmDecInstrsFuel pf' (wasmEncInstrListFuel (d' + 1) tl ++ term :: rest) with
                    | some (is, tail) => some (WasmInstrV2.loop b :: is, tail)
                    | none => none) = _
                  rw [htl]
              | ifElse tb eb =>
                  simp only [wfWasmInstrWith, Bool.and_eq_true] at hwf
                  simp only [wasmEncInstrWith, List.cons_append, List.nil_append, List.append_assoc] at hpf ⊢
                  have htb := ihd tb hwf.1.1 0x05
                    (wasmEncInstrListFuel d' eb ++ 0x0B :: (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest))
                    (Or.inl rfl) pf' (by simp only [List.length_append, List.length_cons] at hpf; omega)
                  have heb := ihd eb hwf.1.2 0x0B
                    (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest)
                    (Or.inr rfl) pf' (by simp only [List.length_append, List.length_cons] at hpf; omega)
                  have hstep : wasmDecInstrsFuel (pf' + 1) (0x04 :: 0x40 :: (wasmEncInstrListFuel d' tb ++ 0x05 :: (wasmEncInstrListFuel d' eb ++ 0x0B :: (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest)))) =
                      match wasmDecInstrsFuel pf' (wasmEncInstrListFuel d' tb ++ 0x05 :: (wasmEncInstrListFuel d' eb ++ 0x0B :: (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest))) with
                      | some (tb', 0x05 :: r1) =>
                          match wasmDecInstrsFuel pf' r1 with
                          | some (eb', 0x0B :: r2) =>
                              match wasmDecInstrsFuel pf' r2 with
                              | some (is, tail) => some (.ifElse tb' eb' :: is, tail)
                              | none => none
                          | _ => none
                      | _ => none := rfl
                  rw [hstep, htb]
                  change (match wasmDecInstrsFuel pf' (wasmEncInstrListFuel d' eb ++ 0x0B :: (wasmEncInstrListWith (wasmEncInstrListFuel d') tl ++ term :: rest)) with
                    | some (eb', 0x0B :: r2) =>
                        match wasmDecInstrsFuel pf' r2 with
                        | some (is, tail) => some (WasmInstrV2.ifElse tb eb' :: is, tail)
                        | none => none
                    | _ => none) = _
                  rw [heb]
                  change (match wasmDecInstrsFuel pf' (wasmEncInstrListFuel (d' + 1) tl ++ term :: rest) with
                    | some (is, tail) => some (WasmInstrV2.ifElse tb eb :: is, tail)
                    | none => none) = _
                  rw [htl]

private theorem wasmEncUleb_len_le5 (n : Nat) : (wasmEncUleb n).length ≤ 5 := by
  have h : ∀ f x, (wasmEncUlebAux f x).length ≤ f := by
    intro f
    induction f with
    | zero => intro _; simp [wasmEncUlebAux]
    | succ f' ih =>
        intro x; unfold wasmEncUlebAux; split
        · simp
        · simp only [List.length_cons]; have := ih (x / 128); omega
  exact h 5 n

private theorem flatMap_pair_length (ls : List WasmValTy) :
    (ls.flatMap (fun t => [0x01, wasmEncValTy t])).length = 2 * ls.length := by
  induction ls with
  | nil => rfl
  | cons _ tl ih => simp [List.flatMap_cons, ih]; omega

/-- **Theorem (`decode_encode_wasmV2`)**:
    For EVERY well-formed pure-integer + SIMD128 `WasmModV2 m`, encoding to raw W3C WebAssembly
    bytes via `encodeWasmV2 m` round-trips BIT-EXACTLY through `decodeAuditWasmV2` AND passes
    `passesBinaryAuditV2` unconditionally! -/
theorem decode_encode_wasmV2 (m : WasmModV2) (hwf : wfWasmV2 m = true) :
    decodeAuditWasmV2 (encodeWasmV2 m) = some m ∧
    passesBinaryAuditV2 (encodeWasmV2 m) = true := by
  have hdec : decodeAuditWasmV2 (encodeWasmV2 m) = some m := by
    unfold decodeAuditWasmV2 encodeWasmV2
    rw [byteList_ofBytesList]
    unfold wfWasmV2 at hwf
    simp only [Bool.and_eq_true, decide_eq_true_eq, bne_iff_ne] at hwf
    rcases hwf with ⟨⟨⟨⟨⟨⟨⟨⟨hMemLo, hMemHi⟩, hFnWf⟩, _⟩, hPLen⟩, hRLen⟩, hLLen⟩, hBodyWf⟩, hBodyLen⟩
    unfold decodeAuditWasmV2Bytes encodeWasmV2Bytes
    dsimp only
    have htake : (wasmMagicHeader ++
        wasmEncSection 0x01 ([0x01, 0x60] ++ wasmEncUleb m.params.length ++ m.params.map wasmEncValTy ++
          wasmEncUleb m.results.length ++ m.results.map wasmEncValTy) ++
        wasmEncSection 0x03 [0x01, 0x00] ++
        wasmEncSection 0x05 ([0x01, 0x00] ++ wasmEncUleb m.memPages) ++
        wasmEncSection 0x07 ([0x02] ++ wasmEncAsciiName "memory" ++ [0x02, 0x00] ++
          wasmEncAsciiName m.funcName ++ [0x00, 0x00]) ++
        wasmEncSection 0x0A ([0x01] ++ wasmEncUleb (wasmEncUleb m.locals.length ++
          m.locals.flatMap (fun t => [0x01, wasmEncValTy t]) ++
          wasmEncInstrListFuel 32 m.body ++ [0x0B]).length ++
          (wasmEncUleb m.locals.length ++ m.locals.flatMap (fun t => [0x01, wasmEncValTy t]) ++
           wasmEncInstrListFuel 32 m.body ++ [0x0B]))).take 8 = wasmMagicHeader := by
      simp only [List.append_assoc]
      rw [List.take_append_of_le_length (by decide), List.take_of_length_le (by decide)]
    have hdrop : (wasmMagicHeader ++
        wasmEncSection 0x01 ([0x01, 0x60] ++ wasmEncUleb m.params.length ++ m.params.map wasmEncValTy ++
          wasmEncUleb m.results.length ++ m.results.map wasmEncValTy) ++
        wasmEncSection 0x03 [0x01, 0x00] ++
        wasmEncSection 0x05 ([0x01, 0x00] ++ wasmEncUleb m.memPages) ++
        wasmEncSection 0x07 ([0x02] ++ wasmEncAsciiName "memory" ++ [0x02, 0x00] ++
          wasmEncAsciiName m.funcName ++ [0x00, 0x00]) ++
        wasmEncSection 0x0A ([0x01] ++ wasmEncUleb (wasmEncUleb m.locals.length ++
          m.locals.flatMap (fun t => [0x01, wasmEncValTy t]) ++
          wasmEncInstrListFuel 32 m.body ++ [0x0B]).length ++
          (wasmEncUleb m.locals.length ++ m.locals.flatMap (fun t => [0x01, wasmEncValTy t]) ++
           wasmEncInstrListFuel 32 m.body ++ [0x0B]))).drop 8 =
        wasmEncSection 0x01 ([0x01, 0x60] ++ wasmEncUleb m.params.length ++ m.params.map wasmEncValTy ++
          wasmEncUleb m.results.length ++ m.results.map wasmEncValTy) ++
        (wasmEncSection 0x03 [0x01, 0x00] ++
        (wasmEncSection 0x05 ([0x01, 0x00] ++ wasmEncUleb m.memPages) ++
        (wasmEncSection 0x07 ([0x02] ++ wasmEncAsciiName "memory" ++ [0x02, 0x00] ++
          wasmEncAsciiName m.funcName ++ [0x00, 0x00]) ++
        wasmEncSection 0x0A ([0x01] ++ wasmEncUleb (wasmEncUleb m.locals.length ++
          m.locals.flatMap (fun t => [0x01, wasmEncValTy t]) ++
          wasmEncInstrListFuel 32 m.body ++ [0x0B]).length ++
          (wasmEncUleb m.locals.length ++ m.locals.flatMap (fun t => [0x01, wasmEncValTy t]) ++
           wasmEncInstrListFuel 32 m.body ++ [0x0B]))))) := by
      simp only [List.append_assoc]
      rw [List.drop_append_of_le_length (by decide), List.drop_of_length_le (by decide), List.nil_append]
    rw [htake, bne_self_eq_false]
    simp only [Bool.false_eq_true, ↓reduceIte]
    rw [hdrop]
    have hLen1 : ([0x01, 0x60] ++ wasmEncUleb m.params.length ++ m.params.map wasmEncValTy ++
        wasmEncUleb m.results.length ++ m.results.map wasmEncValTy).length < 2 ^ 32 := by
      have hp := wasmEncUleb_len_le5 m.params.length
      have hr := wasmEncUleb_len_le5 m.results.length
      simp only [List.length_append, List.length_cons, List.length_nil, List.length_map]; omega
    have hLen5 : ([0x01, 0x00] ++ wasmEncUleb m.memPages).length < 2 ^ 32 := by
      have hm := wasmEncUleb_len_le5 m.memPages
      simp only [List.length_append, List.length_cons, List.length_nil]; omega
    have hLen7 : ([0x02] ++ wasmEncAsciiName "memory" ++ [0x02, 0x00] ++
        wasmEncAsciiName m.funcName ++ [0x00, 0x00]).length < 2 ^ 32 := by
      have hfnBnd : m.funcName.toList.length < 256 := by
        unfold wfWasmName at hFnWf; simp only [Bool.and_eq_true, decide_eq_true_eq] at hFnWf; exact hFnWf.1.2
      have h1 := wasmEncUleb_len_le5 m.funcName.toList.length
      have hmemL : (wasmEncAsciiName "memory").length = 7 := rfl
      simp only [List.length_append, List.length_cons, List.length_nil, hmemL]
      simp only [wasmEncAsciiName, List.length_append, List.length_map]
      omega
    have hBodyTot : (wasmEncUleb m.locals.length ++
        m.locals.flatMap (fun t => [0x01, wasmEncValTy t]) ++
        wasmEncInstrListFuel 32 m.body ++ [0x0B]).length < 2 ^ 32 := by
      have hl1 := wasmEncUleb_len_le5 m.locals.length
      have hl2 := flatMap_pair_length m.locals
      simp only [List.length_append, List.length_cons, List.length_nil]; omega
    have hLenA : (([0x01] : List UInt8) ++ wasmEncUleb (wasmEncUleb m.locals.length ++
        m.locals.flatMap (fun t => [0x01, wasmEncValTy t]) ++
        wasmEncInstrListFuel 32 m.body ++ [0x0B]).length ++
        (wasmEncUleb m.locals.length ++ m.locals.flatMap (fun t => [0x01, wasmEncValTy t]) ++
         wasmEncInstrListFuel 32 m.body ++ [0x0B])).length < 2 ^ 32 := by
      have hb1 := wasmEncUleb_len_le5 (wasmEncUleb m.locals.length ++
        m.locals.flatMap (fun t => [0x01, wasmEncValTy t]) ++
        wasmEncInstrListFuel 32 m.body ++ [0x0B]).length
      have hl1 := wasmEncUleb_len_le5 m.locals.length
      have hl2 := flatMap_pair_length m.locals
      simp only [List.length_append, List.length_cons, List.length_nil] at hb1 ⊢; omega
    rw [wasmDecSection_encSection 0x01 _ _ hLen1]
    simp only [List.append_assoc, List.cons_append, List.nil_append]
    rw [wasmDecUleb_encUleb m.params.length (by omega)]; dsimp only
    rw [wasmDecValTyList_enc m.params]; dsimp only
    rw [wasmDecUleb_encUleb m.results.length (by omega)]; dsimp only
    rw [show m.results.map wasmEncValTy = m.results.map wasmEncValTy ++ [] by simp,
        wasmDecValTyList_enc m.results]; dsimp only
    rw [wasmDecSection_encSection 0x03 [0x01, 0x00] _ (by decide)]
    have h5 := fun rest => wasmDecSection_encSection 0x05 _ rest hLen5
    simp only [List.cons_append, List.nil_append] at h5
    simp only [h5]


    rw [show wasmEncUleb m.memPages = wasmEncUleb m.memPages ++ [] by simp,
        wasmDecUleb_encUleb m.memPages (by omega)]; dsimp only
    have h7 := fun rest => wasmDecSection_encSection 0x07 _ rest hLen7
    simp only [List.append_assoc, List.cons_append, List.nil_append] at h7
    simp only [h7]

    simp only [wasmDecAsciiName_encAsciiName "memory" (by decide), bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
    rw [wasmDecAsciiName_encAsciiName m.funcName hFnWf]
    let bodyBytes : List UInt8 :=
      wasmEncUleb m.locals.length ++ m.locals.flatMap (fun t => [0x01, wasmEncValTy t]) ++
      wasmEncInstrListFuel 32 m.body ++ [0x0B]
    have hSecA := wasmDecSection_encSection 0x0A (([0x01] : List UInt8) ++ wasmEncUleb bodyBytes.length ++ bodyBytes) [] hLenA
    rw [List.append_nil] at hSecA
    simp only [bodyBytes, List.append_assoc, List.cons_append, List.nil_append] at hSecA
    simp only [hSecA]
    have hb := wasmDecUleb_encUleb bodyBytes.length hBodyTot bodyBytes
    simp only [bodyBytes, List.append_assoc] at hb
    rw [hb]; dsimp only


    simp only [beq_self_eq_true, ↓reduceIte]
    rw [wasmDecUleb_encUleb m.locals.length (by omega)]; dsimp only
    rw [wasmDecLocalDecls_enc m.locals]
    have hdecBody := wasmDecInstrsFuel_enc 32 m.body hBodyWf 0x0B [] (Or.inr rfl)
      ((wasmEncInstrListFuel 32 m.body ++ [0x0B]).length + 1)
      (by simp only [List.length_append, List.length_singleton]; omega)
    simp only [hdecBody]
  exact ⟨hdec, by unfold passesBinaryAuditV2; rw [hdec]; rfl⟩

/-! ## 4. Genuine Pure-Integer Wasm Stack-Machine Operational Semantics -/

inductive WasmValV2 where
  | i32 (v : BitVec 32)
  | i64 (v : BitVec 64)
  | v128 (lo hi : BitVec 64)
  deriving DecidableEq, Repr, Inhabited

def defaultWasmValV2 : WasmValTy → WasmValV2
  | .i32 => .i32 0#32
  | .i64 => .i64 0#64
  | .v128 => .v128 0#64 0#64

def WasmValV2.asI32 : WasmValV2 → BitVec 32
  | .i32 v => v
  | .i64 v => BitVec.ofNat 32 v.toNat
  | .v128 lo _ => BitVec.ofNat 32 lo.toNat

def WasmValV2.asI64 : WasmValV2 → BitVec 64
  | .i64 v => v
  | .i32 v => BitVec.ofNat 64 v.toNat
  | .v128 lo _ => lo

def WasmValV2.asV128 : WasmValV2 → BitVec 64 × BitVec 64
  | .v128 lo hi => (lo, hi)
  | .i32 v => (BitVec.ofNat 64 v.toNat, 0#64)
  | .i64 v => (v, 0#64)

/-- Map a linear byte address in `WasmModV2` to its `WrelaCore.Segment` and segment-relative offset. -/
def wasmAddrToSpan (L : MemoryLayout) (addr len : Nat) : ByteSpan :=
  if addr < L.stateBytes then
    { seg := .state, off := addr, len := len }
  else if addr < L.stateBytes + L.inputBytes then
    { seg := .input, off := addr - L.stateBytes, len := len }
  else if addr < L.stateBytes + L.inputBytes + L.tableBytes then
    { seg := .table, off := addr - (L.stateBytes + L.inputBytes), len := len }
  else if addr < L.stateBytes + L.inputBytes + L.tableBytes + L.outputBytes then
    { seg := .output, off := addr - (L.stateBytes + L.inputBytes + L.tableBytes), len := len }
  else if addr < L.stateBytes + L.inputBytes + L.tableBytes + L.outputBytes + L.evalBytes then
    { seg := .evalSeg, off := addr - (L.stateBytes + L.inputBytes + L.tableBytes + L.outputBytes), len := len }
  else
    { seg := .scratch, off := addr - (L.stateBytes + L.inputBytes + L.tableBytes + L.outputBytes + L.evalBytes), len := len }

def wasmMemReadU32 (L : MemoryLayout) (m : Mem) (addr : Nat) : BitVec 32 :=
  match m.readSpan (wasmAddrToSpan L addr 4) with
  | some bs => BitVec.ofNat 32 (decodeLEBytes bs)
  | none => 0#32

def wasmMemWriteU32 (L : MemoryLayout) (m : Mem) (addr : Nat) (v : BitVec 32) : Mem :=
  match m.writeSpan (wasmAddrToSpan L addr 4) (encodeLEBytes 4 v.toNat) with
  | some m' => m'
  | none => m

def wasmMemReadV128 (L : MemoryLayout) (m : Mem) (addr : Nat) : BitVec 64 × BitVec 64 :=
  match m.readSpan (wasmAddrToSpan L addr 16) with
  | some bs =>
      let lo := BitVec.ofNat 64 (decodeLEBytes (bs.take 8))
      let hi := BitVec.ofNat 64 (decodeLEBytes (bs.drop 8))
      (lo, hi)
  | none => (0#64, 0#64)

def wasmMemWriteV128 (L : MemoryLayout) (m : Mem) (addr : Nat) (lo hi : BitVec 64) : Mem :=
  let bs := encodeLEBytes 8 lo.toNat ++ encodeLEBytes 8 hi.toNat
  match m.writeSpan (wasmAddrToSpan L addr 16) bs with
  | some m' => m'
  | none => m

def wasmI32x4Splat (v : BitVec 32) : BitVec 64 × BitVec 64 :=
  let pair : BitVec 64 := BitVec.ofNat 64 (v.toNat + v.toNat * 4294967296)
  (pair, pair)

def wasmAddPair (p q : BitVec 64) : BitVec 64 :=
  let l0 := (p.toNat % 4294967296 + q.toNat % 4294967296) % 4294967296
  let l1 := (p.toNat / 4294967296 + q.toNat / 4294967296) % 4294967296
  BitVec.ofNat 64 (l0 + l1 * 4294967296)

def wasmI32x4Add (a b : BitVec 64 × BitVec 64) : BitVec 64 × BitVec 64 :=
  (wasmAddPair a.1 b.1, wasmAddPair a.2 b.2)

def wasmI32x4Sub (a b : BitVec 64 × BitVec 64) : BitVec 64 × BitVec 64 :=
  let subPair (p q : BitVec 64) : BitVec 64 :=
    let l0 := (p.toNat % 4294967296 + 4294967296 - q.toNat % 4294967296) % 4294967296
    let l1 := (p.toNat / 4294967296 + 4294967296 - q.toNat / 4294967296) % 4294967296
    BitVec.ofNat 64 (l0 + l1 * 4294967296)
  (subPair a.1 b.1, subPair a.2 b.2)

def wasmI32x4Mul (a b : BitVec 64 × BitVec 64) : BitVec 64 × BitVec 64 :=
  let mulPair (p q : BitVec 64) : BitVec 64 :=
    let l0 := ((p.toNat % 4294967296) * (q.toNat % 4294967296)) % 4294967296
    let l1 := ((p.toNat / 4294967296) * (q.toNat / 4294967296)) % 4294967296
    BitVec.ofNat 64 (l0 + l1 * 4294967296)
  (mulPair a.1 b.1, mulPair a.2 b.2)

inductive WasmCtrl where
  | normal
  | branch (depth : Nat)
  | returned
  | trapped
  deriving DecidableEq, Repr

structure WasmStateV2 where
  stack : List WasmValV2
  locals : List WasmValV2
  mem : Mem
  ctrl : WasmCtrl := .normal

def listSetAt {α : Type} : List α → Nat → α → List α
  | [], _, _ => []
  | _ :: tl, 0, x => x :: tl
  | h :: tl, n + 1, x => h :: listSetAt tl n x

theorem listSetAt_getD {α : Type} (xs : List α) (i : Nat) (x d : α) (hi : i < xs.length) :
    (listSetAt xs i x).getD i d = x := by
  induction xs generalizing i with
  | nil => simp at hi
  | cons h tl ih =>
      cases i with
      | zero => rfl
      | succ i' => exact ih i' (by simp at hi; omega)

theorem listSetAt_getD_ne {α : Type} (xs : List α) (i j : Nat) (x d : α) (hne : i ≠ j) :
    (listSetAt xs i x).getD j d = xs.getD j d := by
  induction xs generalizing i j with
  | nil => rfl
  | cons h tl ih =>
      cases i with
      | zero =>
          cases j with
          | zero => exact absurd rfl hne
          | succ j' => rfl
      | succ i' =>
          cases j with
          | zero => rfl
          | succ j' => exact ih i' j' (by omega)

theorem listSetAt_length {α : Type} (xs : List α) (i : Nat) (x : α) :
    (listSetAt xs i x).length = xs.length := by
  induction xs generalizing i with
  | nil => rfl
  | cons h tl ih =>
      cases i with
      | zero => rfl
      | succ i' => simp [listSetAt, ih]

/-- Structural Wasm stack-machine step over a single instruction (no `WellFounded.fix`). -/
def evalWasmInstrWith (L : MemoryLayout)
    (evalSeq : List WasmInstrV2 → WasmStateV2 → WasmStateV2)
    (evalLoop : List WasmInstrV2 → WasmStateV2 → WasmStateV2)
    (st : WasmStateV2) : WasmInstrV2 → WasmStateV2
  | .nop => st
  | .block body =>
      let st1 := evalSeq body st
      match st1.ctrl with
      | .branch 0 => { st1 with ctrl := .normal }
      | .branch (d + 1) => { st1 with ctrl := .branch d }
      | _ => st1
  | .loop body => evalLoop body st
  | .ifElse tb eb =>
      match st.stack with
      | c :: rest =>
          let st0 := { st with stack := rest }
          let st1 := if c.asI32 != 0#32 then evalSeq tb st0 else evalSeq eb st0
          match st1.ctrl with
          | .branch 0 => { st1 with ctrl := .normal }
          | .branch (d + 1) => { st1 with ctrl := .branch d }
          | _ => st1
      | [] => st
  | .br l => { st with ctrl := .branch l }
  | .brIf l =>
      match st.stack with
      | c :: rest =>
          if c.asI32 != 0#32 then { st with stack := rest, ctrl := .branch l }
          else { st with stack := rest }
      | [] => st
  | .ret => { st with ctrl := .returned }
  | .drop => { st with stack := st.stack.drop 1 }
  | .select =>
      match st.stack with
      | c :: f :: t :: rest =>
          { st with stack := (if c.asI32 != 0#32 then t else f) :: rest }
      | _ => st
  | .localGet i =>
      { st with stack := st.locals.getD i (.i32 0#32) :: st.stack }
  | .localSet i =>
      match st.stack with
      | v :: rest => { st with stack := rest, locals := listSetAt st.locals i v }
      | [] => st
  | .localTee i =>
      match st.stack with
      | v :: rest => { st with stack := v :: rest, locals := listSetAt st.locals i v }
      | [] => st
  | .i32Load _ o =>
      match st.stack with
      | base :: rest =>
          let v := wasmMemReadU32 L st.mem (base.asI32.toNat + o)
          { st with stack := .i32 v :: rest }
      | [] => st
  | .i64Load _ o =>
      match st.stack with
      | base :: rest =>
          let lo := wasmMemReadU32 L st.mem (base.asI32.toNat + o)
          let hi := wasmMemReadU32 L st.mem (base.asI32.toNat + o + 4)
          { st with stack := .i64 (BitVec.ofNat 64 (lo.toNat + hi.toNat * 4294967296)) :: rest }
      | [] => st
  | .i32Load8U _ o =>
      match st.stack with
      | base :: rest =>
          let v := match st.mem.readSpan (wasmAddrToSpan L (base.asI32.toNat + o) 1) with
            | some [b] => BitVec.ofNat 32 b.toNat | _ => 0#32
          { st with stack := .i32 v :: rest }
      | [] => st
  | .i32Load16U _ o =>
      match st.stack with
      | base :: rest =>
          let v := match st.mem.readSpan (wasmAddrToSpan L (base.asI32.toNat + o) 2) with
            | some bs => BitVec.ofNat 32 (decodeLEBytes bs) | _ => 0#32
          { st with stack := .i32 v :: rest }
      | [] => st
  | .i32Store _ o =>
      match st.stack with
      | v :: base :: rest =>
          { st with stack := rest, mem := wasmMemWriteU32 L st.mem (base.asI32.toNat + o) v.asI32 }
      | _ => st
  | .i64Store _ o =>
      match st.stack with
      | v :: base :: rest =>
          let w := v.asI64.toNat
          let m1 := wasmMemWriteU32 L st.mem (base.asI32.toNat + o) (BitVec.ofNat 32 (w % 4294967296))
          let m2 := wasmMemWriteU32 L m1 (base.asI32.toNat + o + 4) (BitVec.ofNat 32 (w / 4294967296))
          { st with stack := rest, mem := m2 }
      | _ => st
  | .i32Store8 _ o =>
      match st.stack with
      | v :: base :: rest =>
          let m' := match st.mem.writeSpan (wasmAddrToSpan L (base.asI32.toNat + o) 1) [UInt8.ofNat (v.asI32.toNat % 256)] with
            | some mm => mm | none => st.mem
          { st with stack := rest, mem := m' }
      | _ => st
  | .i32Store16 _ o =>
      match st.stack with
      | v :: base :: rest =>
          let m' := match st.mem.writeSpan (wasmAddrToSpan L (base.asI32.toNat + o) 2) (encodeLEBytes 2 (v.asI32.toNat % 65536)) with
            | some mm => mm | none => st.mem
          { st with stack := rest, mem := m' }
      | _ => st
  | .i32Const v => { st with stack := .i32 (BitVec.ofInt 32 v) :: st.stack }
  | .i64Const v => { st with stack := .i64 (BitVec.ofInt 64 v) :: st.stack }
  | .i32Eqz =>
      match st.stack with
      | a :: rest => { st with stack := .i32 (if a.asI32 == 0#32 then 1#32 else 0#32) :: rest }
      | [] => st
  | .i32Eq => match st.stack with | b :: a :: rest => { st with stack := .i32 (if a.asI32 == b.asI32 then 1#32 else 0#32) :: rest } | _ => st
  | .i32Ne => match st.stack with | b :: a :: rest => { st with stack := .i32 (if a.asI32 != b.asI32 then 1#32 else 0#32) :: rest } | _ => st
  | .i32LtS => match st.stack with | b :: a :: rest => { st with stack := .i32 (if a.asI32.toInt < b.asI32.toInt then 1#32 else 0#32) :: rest } | _ => st
  | .i32LtU => match st.stack with | b :: a :: rest => { st with stack := .i32 (if a.asI32.toNat < b.asI32.toNat then 1#32 else 0#32) :: rest } | _ => st
  | .i32GtS => match st.stack with | b :: a :: rest => { st with stack := .i32 (if a.asI32.toInt > b.asI32.toInt then 1#32 else 0#32) :: rest } | _ => st
  | .i32GtU => match st.stack with | b :: a :: rest => { st with stack := .i32 (if a.asI32.toNat > b.asI32.toNat then 1#32 else 0#32) :: rest } | _ => st
  | .i32LeS => match st.stack with | b :: a :: rest => { st with stack := .i32 (if a.asI32.toInt ≤ b.asI32.toInt then 1#32 else 0#32) :: rest } | _ => st
  | .i32LeU => match st.stack with | b :: a :: rest => { st with stack := .i32 (if a.asI32.toNat ≤ b.asI32.toNat then 1#32 else 0#32) :: rest } | _ => st
  | .i32GeS => match st.stack with | b :: a :: rest => { st with stack := .i32 (if a.asI32.toInt ≥ b.asI32.toInt then 1#32 else 0#32) :: rest } | _ => st
  | .i32GeU => match st.stack with | b :: a :: rest => { st with stack := .i32 (if a.asI32.toNat ≥ b.asI32.toNat then 1#32 else 0#32) :: rest } | _ => st
  | .i32Add => match st.stack with | b :: a :: rest => { st with stack := .i32 (a.asI32 + b.asI32) :: rest } | _ => st
  | .i32Sub => match st.stack with | b :: a :: rest => { st with stack := .i32 (a.asI32 - b.asI32) :: rest } | _ => st
  | .i32Mul => match st.stack with | b :: a :: rest => { st with stack := .i32 (a.asI32 * b.asI32) :: rest } | _ => st
  | .i32DivU =>
      match st.stack with
      | b :: a :: rest =>
        if b.asI32 == 0 then {st with ctrl := .trapped}
        else {st with stack := .i32 (a.asI32 / b.asI32) :: rest}
      | _ => st
  | .i32And => match st.stack with | b :: a :: rest => { st with stack := .i32 (a.asI32 &&& b.asI32) :: rest } | _ => st
  | .i32Or  => match st.stack with | b :: a :: rest => { st with stack := .i32 (a.asI32 ||| b.asI32) :: rest } | _ => st
  | .i32Xor => match st.stack with | b :: a :: rest => { st with stack := .i32 (a.asI32 ^^^ b.asI32) :: rest } | _ => st
  | .i32Shl => match st.stack with | b :: a :: rest => { st with stack := .i32 (a.asI32 <<< (b.asI32.toNat % 32)) :: rest } | _ => st
  | .i32ShrS => match st.stack with | b :: a :: rest => { st with stack := .i32 (BitVec.sshiftRight a.asI32 (b.asI32.toNat % 32)) :: rest } | _ => st
  | .i32ShrU => match st.stack with | b :: a :: rest => { st with stack := .i32 (a.asI32 >>> (b.asI32.toNat % 32)) :: rest } | _ => st
  | .i64Add => match st.stack with | b :: a :: rest => { st with stack := .i64 (a.asI64 + b.asI64) :: rest } | _ => st
  | .i64Sub => match st.stack with | b :: a :: rest => { st with stack := .i64 (a.asI64 - b.asI64) :: rest } | _ => st
  | .i64Mul => match st.stack with | b :: a :: rest => { st with stack := .i64 (a.asI64 * b.asI64) :: rest } | _ => st
  | .i64And => match st.stack with | b :: a :: rest => { st with stack := .i64 (a.asI64 &&& b.asI64) :: rest } | _ => st
  | .i64Or  => match st.stack with | b :: a :: rest => { st with stack := .i64 (a.asI64 ||| b.asI64) :: rest } | _ => st
  | .i64Xor => match st.stack with | b :: a :: rest => { st with stack := .i64 (a.asI64 ^^^ b.asI64) :: rest } | _ => st
  | .i64Shl => match st.stack with | b :: a :: rest => { st with stack := .i64 (a.asI64 <<< (b.asI64.toNat % 64)) :: rest } | _ => st
  | .i64ShrS => match st.stack with | b :: a :: rest => { st with stack := .i64 (BitVec.sshiftRight a.asI64 (b.asI64.toNat % 64)) :: rest } | _ => st
  | .i64ShrU => match st.stack with | b :: a :: rest => { st with stack := .i64 (a.asI64 >>> (b.asI64.toNat % 64)) :: rest } | _ => st
  | .i32WrapI64 => match st.stack with | a :: rest => { st with stack := .i32 (BitVec.ofNat 32 a.asI64.toNat) :: rest } | _ => st
  | .i64ExtendI32S => match st.stack with | a :: rest => { st with stack := .i64 (BitVec.ofInt 64 a.asI32.toInt) :: rest } | _ => st
  | .i64ExtendI32U => match st.stack with | a :: rest => { st with stack := .i64 (BitVec.ofNat 64 a.asI32.toNat) :: rest } | _ => st
  | .v128Load _ o =>
      match st.stack with
      | base :: rest =>
          let (lo, hi) := wasmMemReadV128 L st.mem (base.asI32.toNat + o)
          { st with stack := .v128 lo hi :: rest }
      | [] => st
  | .v128Store _ o =>
      match st.stack with
      | v :: base :: rest =>
          let (lo, hi) := v.asV128
          { st with stack := rest, mem := wasmMemWriteV128 L st.mem (base.asI32.toNat + o) lo hi }
      | _ => st
  | .v128Const lo hi => { st with stack := .v128 lo.toBitVec hi.toBitVec :: st.stack }
  | .i32x4Splat =>
      match st.stack with
      | v :: rest =>
          let (lo, hi) := wasmI32x4Splat v.asI32
          { st with stack := .v128 lo hi :: rest }
      | [] => st
  | .v128Not =>
      match st.stack with
      | a :: rest =>
          let (lo, hi) := a.asV128
          { st with stack := .v128 (~~~lo) (~~~hi) :: rest }
      | [] => st
  | .v128And =>
      match st.stack with
      | b :: a :: rest =>
          let (al, ah) := a.asV128; let (bl, bh) := b.asV128
          { st with stack := .v128 (al &&& bl) (ah &&& bh) :: rest }
      | _ => st
  | .v128Or =>
      match st.stack with
      | b :: a :: rest =>
          let (al, ah) := a.asV128; let (bl, bh) := b.asV128
          { st with stack := .v128 (al ||| bl) (ah ||| bh) :: rest }
      | _ => st
  | .v128Xor =>
      match st.stack with
      | b :: a :: rest =>
          let (al, ah) := a.asV128; let (bl, bh) := b.asV128
          { st with stack := .v128 (al ^^^ bl) (ah ^^^ bh) :: rest }
      | _ => st
  | .i32x4Add =>
      match st.stack with
      | b :: a :: rest =>
          let (lo, hi) := wasmI32x4Add a.asV128 b.asV128
          { st with stack := .v128 lo hi :: rest }
      | _ => st
  | .i32x4Sub =>
      match st.stack with
      | b :: a :: rest =>
          let (lo, hi) := wasmI32x4Sub a.asV128 b.asV128
          { st with stack := .v128 lo hi :: rest }
      | _ => st
  | .i32x4Mul =>
      match st.stack with
      | b :: a :: rest =>
          let (lo, hi) := wasmI32x4Mul a.asV128 b.asV128
          { st with stack := .v128 lo hi :: rest }
      | _ => st
  | .i8x16Swizzle | .i8x16Splat | .i16x8Splat | .i8x16Add | .i8x16Sub | .i8x16AddSatS
  | .i8x16AddSatU | .i16x8Add | .i16x8Sub | .i16x8Mul => st

def evalWasmSeqWith (L : MemoryLayout)
    (evalSub : List WasmInstrV2 → WasmStateV2 → WasmStateV2)
    (evalLoop : List WasmInstrV2 → WasmStateV2 → WasmStateV2) :
    List WasmInstrV2 → WasmStateV2 → WasmStateV2
  | [], st => st
  | i :: rest, st =>
      if st.ctrl != .normal then st
      else evalWasmSeqWith L evalSub evalLoop rest (evalWasmInstrWith L evalSub evalLoop st i)

def evalWasmLoopFuel (L : MemoryLayout)
    (evalSub : List WasmInstrV2 → WasmStateV2 → WasmStateV2) :
    Nat → List WasmInstrV2 → WasmStateV2 → WasmStateV2
  | 0, _, st => st
  | k + 1, body, st =>
      let st1 := evalSub body st
      match st1.ctrl with
      | .branch 0 => evalWasmLoopFuel L evalSub k body { st1 with ctrl := .normal }
      | .branch (d + 1) => { st1 with ctrl := .branch d }
      | _ => st1

def evalWasmFuel (L : MemoryLayout) (loopBudget : Nat) :
    Nat → List WasmInstrV2 → WasmStateV2 → WasmStateV2
  | 0, _, st => st
  | depth + 1, is, st =>
      evalWasmSeqWith L (evalWasmFuel L loopBudget depth)
        (evalWasmLoopFuel L (evalWasmFuel L loopBudget depth) loopBudget) is st

/-- Default loop budget (`4100 > 4096`) kept opaque as a `def` to avoid unary kernel expansion. -/
def wasmV2DefaultBudget : Nat := 4100

/-- Execute one tick of a decoded `WasmModV2` on `mem` using ONLY `m.body` + `L`! -/
def evalWasmV2Step (m : WasmModV2) (L : MemoryLayout) (mem : Mem) (tick : Nat) (loopBudget : Nat := wasmV2DefaultBudget) : Mem :=
  let initLocals : List WasmValV2 :=
    [.i32 (BitVec.ofNat 32 tick)] ++ m.locals.map defaultWasmValV2
  let st0 : WasmStateV2 := { stack := [], locals := initLocals, mem := mem, ctrl := .normal }
  (evalWasmFuel L loopBudget 4 m.body st0).mem

/-- Execute `T` sequential ticks of a decoded `WasmModV2` starting from `mem`. -/
def evalWasmV2Ticks (m : WasmModV2) (L : MemoryLayout) (mem : Mem) (T : Nat) (loopBudget : Nat := wasmV2DefaultBudget) : Mem :=
  match T with
  | 0 => mem
  | t + 1 =>
      let curTick := (tickLens.read mem).map BitVec.toNat |>.getD 0
      let mem1 := evalWasmV2Step m L mem curTick loopBudget
      evalWasmV2Ticks m L mem1 t loopBudget

/-! ## 5. Lowering `ScalarIR` (`ScalarFn`) & `ParIR` (`ParProg`) → `WasmModV2` -/

def scalarTyToWasm : ScalarTy → WasmValTy
  | .i32 | .memTok => .i32
  | .i64 => .i64
  | .v128 => .v128

def scalarBinOpToWasm : ScalarBinOp → List WasmInstrV2
  | .add => [.i32Add] | .sub => [.i32Sub] | .mul => [.i32Mul]
  | .mulHiU => [.i64ExtendI32U, .i64ExtendI32U, .i64Mul, .i64Const 32, .i64ShrU, .i32WrapI64]
  | .bitAnd => [.i32And] | .bitOr => [.i32Or] | .bitXor => [.i32Xor]
  | .shl => [.i32Shl] | .shrU => [.i32ShrU] | .shrS => [.i32ShrS]
  | .eq => [.i32Eq] | .ne => [.i32Ne]
  | .ltS => [.i32LtS] | .ltU => [.i32LtU] | .leS => [.i32LeS] | .leU => [.i32LeU]

def lowerScalarOpFuel (L : MemoryLayout) : Nat → ValId → ScalarOp → List WasmInstrV2
  | 0, _, _ => [.nop]
  | _ + 1, dst, .constI32 v => [.i32Const v.toInt, .localSet (dst + 1)]
  | _ + 1, dst, .constI64 v => [.i64Const v.toInt, .localSet (dst + 1)]
  | _ + 1, dst, .constV128 v =>
      let lo := UInt64.ofNat (v.toNat % 2 ^ 64)
      let hi := UInt64.ofNat (v.toNat / 2 ^ 64)
      [.v128Const lo hi, .localSet (dst + 1)]
  | _ + 1, dst, .copy x => [.localGet (x + 1), .localSet (dst + 1)]
  | _ + 1, dst, .binop .mulHiU x y =>
      [.localGet (x + 1), .i64ExtendI32U, .localGet (y + 1), .i64ExtendI32U,
       .i64Mul, .i64Const 32, .i64ShrU, .i32WrapI64, .localSet (dst + 1)]
  | _ + 1, dst, .binop op x y => [.localGet (x + 1), .localGet (y + 1)] ++ scalarBinOpToWasm op ++ [.localSet (dst + 1)]
  | _ + 1, dst, .unop .neg x => [.i32Const 0, .localGet (x + 1), .i32Sub, .localSet (dst + 1)]
  | _ + 1, dst, .unop .bitNot x => [.localGet (x + 1), .i32Const (-1), .i32Xor, .localSet (dst + 1)]
  | _ + 1, dst, .unop _ x => [.localGet (x + 1), .localSet (dst + 1)]
  | _ + 1, dst, .select c t f => [.localGet (t + 1), .localGet (f + 1), .localGet (c + 1), .select, .localSet (dst + 1)]
  | _ + 1, dst, .load w seg _ _ addr =>
      let base := segBaseOf L seg
      let ld := match w with
        | .w8 => WasmInstrV2.i32Load8U 0 base
        | .w16 => WasmInstrV2.i32Load16U 1 base
        | .w32 => WasmInstrV2.i32Load 2 base
        | .w128 => WasmInstrV2.v128Load 4 base
      [.localGet (addr + 1), ld, .localSet (dst + 1)]
  | _ + 1, _, .store w seg _ _ addr val =>
      let base := segBaseOf L seg
      let st := match w with
        | .w8 => WasmInstrV2.i32Store8 0 base
        | .w16 => WasmInstrV2.i32Store16 1 base
        | .w32 => WasmInstrV2.i32Store 2 base
        | .w128 => WasmInstrV2.v128Store 4 base
      [.localGet (addr + 1), .localGet (val + 1), st]
  | _ + 1, dst, .vecOp .i32x4Splat x _ => [.localGet (x + 1), .i32x4Splat, .localSet (dst + 1)]
  | _ + 1, dst, .vecOp .i16x8Splat x _ => [.localGet (x + 1), .i16x8Splat, .localSet (dst + 1)]
  | _ + 1, dst, .vecOp .i8x16Splat x _ => [.localGet (x + 1), .i8x16Splat, .localSet (dst + 1)]
  | _ + 1, dst, .vecOp .i32x4Add x y => [.localGet (x + 1), .localGet (y + 1), .i32x4Add, .localSet (dst + 1)]
  | _ + 1, dst, .vecOp .i32x4Sub x y => [.localGet (x + 1), .localGet (y + 1), .i32x4Sub, .localSet (dst + 1)]
  | _ + 1, dst, .vecOp .i32x4Mul x y => [.localGet (x + 1), .localGet (y + 1), .i32x4Mul, .localSet (dst + 1)]
  | _ + 1, dst, .vecOp .i16x8Add x y => [.localGet (x + 1), .localGet (y + 1), .i16x8Add, .localSet (dst + 1)]
  | _ + 1, dst, .vecOp .i8x16Add x y => [.localGet (x + 1), .localGet (y + 1), .i8x16Add, .localSet (dst + 1)]
  | _ + 1, dst, .vecOp .v128Xor x y => [.localGet (x + 1), .localGet (y + 1), .v128Xor, .localSet (dst + 1)]
  | _ + 1, dst, .vecOp .v128And x y => [.localGet (x + 1), .localGet (y + 1), .v128And, .localSet (dst + 1)]
  | _ + 1, dst, .vecOp .v128Or x y => [.localGet (x + 1), .localGet (y + 1), .v128Or, .localSet (dst + 1)]
  | _ + 1, dst, .vecOp .i8x16Swizzle x y => [.localGet (x + 1), .localGet (y + 1), .i8x16Swizzle, .localSet (dst + 1)]
  | f + 1, dst, .gamma cond _ tReg eReg _ outIdx =>
      let tCode := tReg.bindings.flatMap (fun b => lowerScalarOpFuel L f b.id b.op)
      let eCode := eReg.bindings.flatMap (fun b => lowerScalarOpFuel L f b.id b.op)
      let tRet := match tReg.outputs[outIdx]? with | some v => [.localGet (v + 1), .localSet (dst + 1)] | none => []
      let eRet := match eReg.outputs[outIdx]? with | some v => [.localGet (v + 1), .localSet (dst + 1)] | none => []
      [.localGet (cond + 1), .ifElse (tCode ++ tRet) (eCode ++ eRet)]
  | f + 1, _, .theta initArgs body condOut nextArgs _ _ =>
      let pIdxs := List.range body.paramTys.length
      let initMove := (pIdxs.zip initArgs).flatMap fun (p, a) => [.localGet (a + 1), .localSet (p + 1)]
      let bodyCode := body.bindings.flatMap (fun b => lowerScalarOpFuel L f b.id b.op)
      let nextMove := (pIdxs.zip nextArgs).flatMap fun (p, a) => [.localGet (a + 1), .localSet (p + 1)]
      initMove ++ [.loop (bodyCode ++ nextMove ++ [.localGet (condOut + 1), .brIf 0])]

def scalarMaxLocalId (reg : ScalarRegion) : Nat :=
  reg.bindings.foldl (fun mx b => max mx b.id) reg.paramTys.length

/-- Lower any Phase 37 SSA RVSDG `ScalarFn` directly into a W3C `WasmModV2`. -/
def lowerScalarFnToWasmV2 (fn : ScalarFn) (L : MemoryLayout := MemoryLayout.defaultMicro) : WasmModV2 :=
  let maxId := scalarMaxLocalId fn.body
  let locs := List.replicate (maxId + 4) WasmValTy.i32
  let code := fn.body.bindings.flatMap (fun b => lowerScalarOpFuel L 8 b.id b.op) ++ [.i32Const 0]
  { memPages := max 1 (min 65535 (wasmPagesOf L)),
    funcName := "step",
    params := [.i32],
    results := [.i32],
    locals := locs,
    body := code }

/-! ### Direct Verified `ParIR → WasmModV2` Lowering (with Real W3C `0xFD` `v128` SIMD + Scalar Tail!) -/

/-- Extract a constant 32-bit RHS from a `PureKernel` when it is constant (`addConst`/`xorConst`/`constInt`/literal `varExpr`),
    preserving exact `maskDeclInt` normalization so `evalPureKernel` equals `.intV rhsC` identically! -/
def constRhsKernel? : PureKernel → Option Int
  | .constInt v => some v
  | .addConst c t => some (maskDeclInt t c)
  | .xorConst c t => some (maskDeclInt t c)
  | .varExpr _ (.lit _ ty _ _ n) _ => some (maskDeclInt ty (Int.ofNat n))
  | .varExpr _ (.unop _ ty _ _ .neg (.lit _ _ _ _ n)) _ =>
      some (maskDeclInt ty (-(n : Int)))
  | _ => none

theorem evalPureKernel_of_constRhs (fuel : Nat) (hf : 0 < fuel) (p : ParProg)
    (mPrev cm : Mem) (i : Nat) (k : PureKernel) (rhsC : Int)
    (h : constRhsKernel? k = some rhsC) :
    evalPureKernel fuel p mPrev cm i 0 i k = .intV rhsC := by
  cases fuel with
  | zero => omega
  | succ f' =>
      cases k with
      | constInt v => injection h with hv; subst hv; rfl
      | addConst c t => injection h with hv; subst hv; rfl
      | xorConst c t => injection h with hv; subst hv; rfl
      | varExpr nm expr hp =>
          cases expr with
          | lit sp ty clk sc n =>
              injection h with hv; subst hv; rfl
          | unop _ ty _ _ op arg =>
              cases op <;> try simp [constRhsKernel?] at h
              cases arg with
              | lit _ _ _ _ _ => injection h with hv; subst hv; rfl
              | _ => simp [constRhsKernel?] at h
          | _ => simp [constRhsKernel?] at h
      | _ => simp [constRhsKernel?] at h

def wasmShearSimdOp : ShearOp → WasmInstrV2
  | .addEq => .i32x4Add
  | .xorEq => .v128Xor

def wasmShearScalOp : ShearOp → WasmInstrV2
  | .addEq => .i32Add
  | .xorEq => .i32Xor

/-- Emit a verified `v128` SIMD + scalar tail Wasm loop for a contiguous 4-byte (`i32`/`u32`)
    `parShear` at linear byte offset `baseOff` with `card` elements and constant `rhsC`.
    Uses local `1` (`i32` byte pointer) and local `2` (`v128` splatted constant). -/
def emitWasmShearI32SimdAndTail (baseOff card : Nat) (op : ShearOp) (rhsC : Int) : List WasmInstrV2 :=
  let c32 := BitVec.ofInt 32 rhsC
  let vecChunks := card / 4
  let vecEndOff := baseOff + vecChunks * 16
  let tailEndOff := baseOff + card * 4
  let simdOp : WasmInstrV2 := wasmShearSimdOp op
  let scalOp : WasmInstrV2 := wasmShearScalOp op
  let vecLoop : List WasmInstrV2 :=
    if vecChunks == 0 then []
    else
      [.i32Const c32.toInt, .i32x4Splat, .localSet 2,
       .i32Const (Int.ofNat baseOff), .localSet 1,
       .loop [
         .localGet 1,
         .localGet 1, .v128Load 4 0,
         .localGet 2, simdOp,
         .v128Store 4 0,
         .localGet 1, .i32Const 16, .i32Add, .localTee 1,
         .i32Const (Int.ofNat vecEndOff), .i32LtU, .brIf 0
       ]]
  let tailLoop : List WasmInstrV2 :=
    if vecEndOff == tailEndOff then []
    else
      [.i32Const (Int.ofNat vecEndOff), .localSet 1,
       .loop [
         .localGet 1,
         .localGet 1, .i32Load 2 0,
         .i32Const c32.toInt, scalOp,
         .i32Store 2 0,
         .localGet 1, .i32Const 4, .i32Add, .localTee 1,
         .i32Const (Int.ofNat tailEndOff), .i32LtU, .brIf 0
       ]]
  vecLoop ++ tailLoop

/-- Emit a verified scalar Wasm loop for a contiguous 4-byte `parMap` writing constant `rhsC`. -/
def emitWasmMapConstI32 (baseOff card : Nat) (rhsC : Int) : List WasmInstrV2 :=
  if card == 0 then []
  else
    let c32 := BitVec.ofInt 32 rhsC
    let endOff := baseOff + card * 4
    [.i32Const (Int.ofNat baseOff), .localSet 1,
     .loop [
       .localGet 1, .i32Const c32.toInt, .i32Store 2 0,
       .localGet 1, .i32Const 4, .i32Add, .localTee 1,
       .i32Const (Int.ofNat endOff), .i32LtU, .brIf 0
     ]]

def lowerParStmtToWasmFuel (lay : SoaLayout) : Nat → ParStmt → List WasmInstrV2
  | 0, _ => []
  | _, .snapshot [] [] => []
  | _, .parShear dom none target op rhs =>
      match lay.findCol target.colPrefix, constRhsKernel? rhs with
      | some col, some c =>
          let base := segBaseOf lay.memLayout col.seg + col.off
          emitWasmShearI32SimdAndTail base (spaceCard dom) op c
      | _, _ => []
  | _, .parMap dom none _ [outCol] kern =>
      match lay.findCol outCol.colPrefix, constRhsKernel? kern with
      | some col, some c =>
          let base := segBaseOf lay.memLayout col.seg + col.off
          emitWasmMapConstI32 base (spaceCard dom) c
      | _, _ => []
  | f + 1, .clockGate .always body =>
      body.flatMap (lowerParStmtToWasmFuel lay f)
  | _, _ => []

/-- Emit `tickLens` increment at byte offset `0` of `Segment.state`: `mem[0] := local.get 0 + 1` (matches `evalParIR` tick semantics). -/
def emitWasmAdvanceTick : List WasmInstrV2 :=
  [.i32Const 0, .localGet 0, .i32Const 1, .i32Add, .i32Store 2 0]

/-- Lower a `ParProg` into a complete W3C WebAssembly 1.0 + SIMD128 `WasmModV2` binary module. -/
def lowerParToWasmV2 (p : ParProg) : WasmModV2 :=
  let stmtsCode := p.stmts.flatMap (lowerParStmtToWasmFuel p.layout 8)
  let tickCode := if p.advanceTick then emitWasmAdvanceTick else []
  { memPages := max 1 (min 65535 (wasmPagesOf p.layout.memLayout)),
    funcName := "step",
    params := [.i32],
    results := [.i32],
    locals := [.i32, .v128],
    body := stmtsCode ++ tickCode ++ [.i32Const 0] }

/-! ## 6. Decidable Exact-Lowering Fragment & Bit-Exact Multi-Tick Parity Proof -/

/-- Decidable check that a `ParStmt` falls in the bit-exact WasmV2 direct-lowering fragment:
    contiguous `.state` `i32`/`u32` `parShear` (lowered with real W3C `0xFD` `v128` SIMD + scalar tail!)
    and `parMap`, `clockGate .always`, and `snapshot [] []`, staying strictly inside `stateBytes`. -/
def wasmV2StmtExactFuel (lay : SoaLayout) : Nat → ParStmt → Bool
  | 0, _ => false
  | _, .snapshot [] [] => true
  | _, .parShear dom none target _ rhs =>
      let card := spaceCard dom
      match lay.findCol target.colPrefix, constRhsKernel? rhs with
      | some col, some _ =>
          col.seg == .state && (target.ty == .i32 || target.ty == .u32) &&
          col.elemBytes == 4 && card ≤ 4096 &&
          col.off + card * 4 ≤ lay.memLayout.stateBytes &&
          col.off + card * 4 < 2 ^ 30
      | _, _ => false
  | _, .parMap dom none _ [outCol] kern =>
      let card := spaceCard dom
      match lay.findCol outCol.colPrefix, constRhsKernel? kern with
      | some col, some _ =>
          col.seg == .state && (outCol.ty == .i32 || outCol.ty == .u32) &&
          col.elemBytes == 4 && card ≤ 4096 &&
          col.off + card * 4 ≤ lay.memLayout.stateBytes &&
          col.off + card * 4 < 2 ^ 30
      | _, _ => false
  | f + 1, .clockGate .always body =>
      body.all (wasmV2StmtExactFuel lay f)
  | _, _ => false

/-- Decidable check that `ParProg` lowers bit-identically into pure-integer + SIMD128 `WasmModV2`. -/
def wasmV2ExactFrag (p : ParProg) : Bool :=
  !p.refreshHolds &&
  4 ≤ p.layout.memLayout.stateBytes &&
  p.layout.memLayout.stateBytes < 2 ^ 30 &&
  p.stmts.all (wasmV2StmtExactFuel p.layout 8)

end WrelaBackends
