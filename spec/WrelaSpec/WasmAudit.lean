/-
  WrelaSpec.WasmAudit — audited WebAssembly subset: instruction
  model, strict decoder, and exact operational semantics.

  Audit rules (any violation makes `decodeAuditWasm` return
  `none`): no float instructions or valtypes, no hardware
  div/rem, no imports, no mutable globals, no `memory.grow`,
  no start section, no tables/elements, at most one fixed
  linear memory, section order enforced, memory alignment
  immediates bounded by natural alignment. The permitted
  instruction set is the 127 `AuditInstr` constructors below
  (structured control, locals/immutable globals, fixed-memory
  load/store, i32/i64 integer ops minus div/rem, and the
  confidently encoded v128 subset: load/store/const/shuffle/
  swizzle/splat/extract/replace/bitwise plus lane arithmetic
  (i8x16/i16x8 add/sub with saturating forms, i16x8 mul,
  i32x4 add/sub/mul, i32x4 dot). Every other opcode — including
  all float (0x8B–0xA6, 0x43/0x44), div/rem, conversion,
  sign-extension, reference, SIMD-arithmetic beyond the
  table, and prefixed (0xFC/0xFD non-listed, 0xFE) opcodes —
  is rejected during decoding. Branches targeting the
  implicit function-level label (depth equal to the block
  nesting depth) are also rejected at decode: the machine
  has no function label, so such branches would trap
  rather than return; the audit refuses them outright.

  Deviation from the plan: translation validation is proved
  by kernel-checked extensionality/order lemmas rather than
  `bv_decide`, because in this toolchain nontrivial
  `bv_decide` goals depend on generated
  `._native.bv_decide.ax_*` axioms, which would break the
  TCB axiom rule (see README, Phase 6 Morton note).
-/
import WrelaSpec.Gen
import WrelaSpec.Memory

namespace WrelaSpec

/-- Audit value types (float and reference types are rejected
    by the decoder, hence absent here). -/
inductive WTy where
  | i32 | i64 | v128
  deriving DecidableEq, Repr, Inhabited

/-- Runtime audit values. -/
inductive WVal where
  | i32 (v : BitVec 32)
  | i64 (v : BitVec 64)
  | v128 (v : BitVec 128)
  deriving DecidableEq, Repr, Inhabited

namespace WVal

def ty : WVal → WTy
  | .i32 _ => .i32
  | .i64 _ => .i64
  | .v128 _ => .v128

def zeroOf : WTy → WVal
  | .i32 => .i32 0
  | .i64 => .i64 0
  | .v128 => .v128 0

/-- Signed interpretation of a 32-bit lane. -/
def s32 (v : BitVec 32) : Int :=
  if v.toNat < 2 ^ 31 then (v.toNat : Int) else (v.toNat : Int) - 2 ^ 32

/-- Signed interpretation of a 64-bit lane. -/
def s64 (v : BitVec 64) : Int :=
  if v.toNat < 2 ^ 63 then (v.toNat : Int) else (v.toNat : Int) - 2 ^ 64

/-- Count of leading zero bits (fuel-bounded scan from the top). -/
def clzAux : Nat → Nat → Nat → Nat → Nat
  | 0, _, i, _ => i
  | fuel + 1, n, i, w =>
      if i ≥ w then i
      else if n.testBit (w - 1 - i) then i
      else clzAux fuel n (i + 1) w

def clz (w : Nat) (n : Nat) : Nat := clzAux (w + 1) n 0 w

/-- Count of trailing zero bits. -/
def ctzAux : Nat → Nat → Nat → Nat → Nat
  | 0, _, i, _ => i
  | fuel + 1, n, i, w =>
      if i ≥ w then i
      else if n.testBit i then i
      else ctzAux fuel n (i + 1) w

def ctz (w : Nat) (n : Nat) : Nat := ctzAux (w + 1) n 0 w

/-- Population count over `w` bits. -/
def popcnt (w : Nat) (n : Nat) : Nat :=
  (List.range w).foldl
    (fun acc i => if n.testBit i then acc + 1 else acc) 0

/-- Little-endian byte extraction: byte `i` of `n`. -/
def leByte (n i : Nat) : UInt8 := UInt8.ofNat (n / 2 ^ (8 * i))

/-- Assemble little-endian bytes at `addr .. addr+len` into a
    Nat (no bounds check; callers check). -/
def readLE (bs : List UInt8) (addr len : Nat) : Nat :=
  (List.range len).foldl
    (fun acc i => acc + (bs.getD (addr + i) 0).toNat * 2 ^ (8 * i)) 0

/-- Write `len` little-endian bytes of `n` at `addr`, returning
    the updated memory (length preserved when in bounds). -/
def writeLE (bs : List UInt8) (addr len n : Nat) : List UInt8 :=
  bs.take addr ++
    (List.range len).map (fun i => leByte n i) ++
    bs.drop (addr + len)

end WVal

/-- The audited instruction set (127 constructors). Block types
    are stored resolved as (parameter types, result types).
    Memory instructions carry `(align, offset)`; semantics use
    the offset only (the decoder bounds the align). -/
inductive AuditInstr where
  -- structured control
  | unreachable
  | nop
  | block (params results : List WTy)
  | loop (params results : List WTy)
  | if_ (params results : List WTy)
  | else_
  | end_
  | br (l : Nat)
  | brIf (l : Nat)
  | brTable (targets : List Nat) (default : Nat)
  | return_
  | call (f : Nat)
  | drop_
  | select
  -- variables
  | localGet (i : Nat)
  | localSet (i : Nat)
  | localTee (i : Nat)
  | globalGet (i : Nat)
  -- constants
  | i32Const (v : BitVec 32)
  | i64Const (v : BitVec 64)
  | v128Const (v : BitVec 128)
  -- memory (align, offset)
  | i32Load (a o : Nat)
  | i32Load8u (a o : Nat)
  | i32Load16u (a o : Nat)
  | i64Load (a o : Nat)
  | i64Load8u (a o : Nat)
  | i64Load16u (a o : Nat)
  | i32Store (a o : Nat)
  | i32Store8 (a o : Nat)
  | i32Store16 (a o : Nat)
  | i64Store (a o : Nat)
  | i64Store8 (a o : Nat)
  | i64Store16 (a o : Nat)
  | v128Load (a o : Nat)
  | v128Store (a o : Nat)
  | memorySize
  -- i32 numeric (no div/rem by audit rule)
  | i32Eqz | i32Eq | i32Ne | i32LtS | i32LtU | i32GtS | i32GtU
  | i32LeS | i32LeU | i32GeS | i32GeU | i32Clz | i32Ctz | i32Popcnt
  | i32Add | i32Sub | i32Mul | i32And | i32Or | i32Xor
  | i32Shl | i32ShrS | i32ShrU | i32Rotl | i32Rotr
  -- i64 numeric (no div/rem by audit rule)
  | i64Eqz | i64Eq | i64Ne | i64LtS | i64LtU | i64GtS | i64GtU
  | i64LeS | i64LeU | i64GeS | i64GeU
  | i64Clz | i64Ctz | i64Popcnt
  | i64Add | i64Sub | i64Mul | i64And | i64Or | i64Xor
  | i64Shl | i64ShrS | i64ShrU | i64Rotl | i64Rotr
  -- v128 subset
  | v128Splat8 | v128Splat16 | v128Splat32 | v128Splat64
  | v128Extract8s (lane : Nat) | v128Extract8u (lane : Nat)
  | v128Extract16s (lane : Nat) | v128Extract16u (lane : Nat)
  | v128Extract32 (lane : Nat) | v128Extract64 (lane : Nat)
  | v128Replace8 (lane : Nat) | v128Replace16 (lane : Nat)
  | v128Replace32 (lane : Nat) | v128Replace64 (lane : Nat)
  | v128Shuffle (lanes : List UInt8)
  | v128Swizzle
  | v128And | v128Andnot | v128Or | v128Xor | v128Not | v128Bitselect
  | v128Add8 | v128AddSat8s | v128AddSat8u
  | v128Sub8 | v128SubSat8s | v128SubSat8u
  | v128Add16 | v128AddSat16s | v128AddSat16u
  | v128Sub16 | v128SubSat16s | v128SubSat16u | v128Mul16
  | v128Add32 | v128Sub32 | v128Mul32 | v128Dot16
  -- conversions (non-float only)
  | i64ExtendI32S
  | i32WrapI64
  deriving DecidableEq, Repr

/-! ## LEB128 decoding (fuel-bounded) -/

/-- Unsigned LEB128 with a byte budget. -/
def decodeUleb : Nat → List UInt8 → Option (Nat × List UInt8)
  | 0, _ => none
  | _ + 1, [] => none
  | fuel + 1, b :: bs =>
      if b.toNat < 128 then
        some (b.toNat, bs)
      else
        match decodeUleb fuel bs with
        | some (v, rest) => some (b.toNat % 128 + 128 * v, rest)
        | none => none

/-- Signed LEB128 accumulated as (value mod 2^shift, shift,
    last byte): sign-extended at the end. -/
def decodeSlebAux : Nat → List UInt8 → Int → Nat → Option (Int × Nat × List UInt8)
  | 0, _, _, _ => none
  | _ + 1, [], _, _ => none
  | fuel + 1, b :: bs, acc, shift =>
      let acc' := acc + (b.toNat % 128 : Int) * 2 ^ shift
      let shift' := shift + 7
      if b.toNat < 128 then
        let v := if b.toNat % 128 ≥ 64 then acc' - 2 ^ shift' else acc'
        some (v, shift', bs)
      else
        decodeSlebAux fuel bs acc' shift'

/-- Signed LEB128: returns the signed value and remaining bytes. -/
def decodeSleb (fuel : Nat) (bs : List UInt8) : Option (Int × List UInt8) :=
  match decodeSlebAux fuel bs 0 0 with
  | some (v, _, rest) => some (v, rest)
  | none => none

/-- Read a u32 LEB (at most 5 bytes). -/
def uleb32 (bs : List UInt8) : Option (Nat × List UInt8) :=
  match decodeUleb 5 bs with
  | some (v, rest) => if v < 2 ^ 32 then some (v, rest) else none
  | none => none

/-- Read a u64 LEB (at most 10 bytes). -/
def uleb64 (bs : List UInt8) : Option (Nat × List UInt8) :=
  match decodeUleb 10 bs with
  | some (v, rest) => if v < 2 ^ 64 then some (v, rest) else none
  | none => none

/-- Read a byte vector: u32 length then that many bytes. -/
def decodeBytes (bs : List UInt8) : Option (List UInt8 × List UInt8) :=
  match uleb32 bs with
  | some (n, rest) =>
      if n ≤ rest.length then
        some (rest.take n, rest.drop n)
      else none
  | none => none

/-- Fuel-bounded valtype reader. -/
def decodeValtyVecAux : Nat → List UInt8 → Option (List WTy × List UInt8)
  | 0, r => some ([], r)
  | _, [] => none
  | fuel + 1, b :: r =>
      let t : Option WTy :=
        if b.toNat = 0x7F then some .i32
        else if b.toNat = 0x7E then some .i64
        else if b.toNat = 0x7B then some .v128
        else none
      match t, decodeValtyVecAux fuel r with
      | some x, some (rest, r') => some (x :: rest, r')
      | _, _ => none

/-- Read an unsigned LEB count `k` followed by `k` valtypes.
    Returns `none` on float/reference valtypes. -/
def decodeValtyVec (bs : List UInt8) : Option (List WTy × List UInt8) :=
  match uleb32 bs with
  | none => none
  | some (k, rest) =>
      if k ≤ rest.length then decodeValtyVecAux k rest else none

/-! ## Instruction decoding -/

/-- Parse a blocktype as a signed 33-bit LEB: `-64` is the
    empty type, `-1`/`-2`/`-5` are the i32/i64/v128 result
    shorthands, non-negative values are type indices, and
    every other negative value (including the float valtype
    encodings `-3`/`-4` and reference types) is rejected. -/
def decodeBlocktype (types : List (List WTy × List WTy)) (bs : List UInt8) :
    Option ((List WTy × List WTy) × List UInt8) :=
  match decodeSleb 5 bs with
  | some (v, r) =>
      if v = -64 then some (([], []), r)
      else if v = -1 then some (([], [.i32]), r)
      else if v = -2 then some (([], [.i64]), r)
      else if v = -5 then some (([], [.v128]), r)
      else if 0 ≤ v ∧ v < 2^31 then
        match types[v.toNat]? with
        | some ty => some (ty, r)
        | none => none
      else none
  | none => none

/-- Parse a memarg `(align, offset)`, bounding the alignment. -/
def decodeMemarg (maxAlign : Nat) (bs : List UInt8) :
    Option ((Nat × Nat) × List UInt8) :=
  match uleb32 bs with
  | some (a, r1) =>
      match uleb32 r1 with
      | some (o, r2) => if a ≤ maxAlign then some ((a, o), r2) else none
      | none => none
  | none => none

/-- Fuel-bounded index-vector reader (for `br_table`). -/
def decodeIdxVecAux : Nat → List UInt8 → Option (List Nat × List UInt8)
  | 0, r => some ([], r)
  | _, [] => none
  | fuel + 1, bs =>
      match uleb32 bs with
      | some (n, r) =>
          match decodeIdxVecAux fuel r with
          | some (rest, r') => some (n :: rest, r')
          | none => none
      | none => none

/-- Decode one v128-prefixed (0xFD) instruction. -/
def decodeV128Instr (bs : List UInt8) : Option (AuditInstr × List UInt8) :=
  match uleb32 bs with
  | none => none
  | some (sub, r) =>
      match sub with
      | 0 => match decodeMemarg 4 r with
             | some ((a, o), r') => some (.v128Load a o, r')
             | none => none
      | 11 => match decodeMemarg 4 r with
              | some ((a, o), r') => some (.v128Store a o, r')
              | none => none
      | 12 =>
          if 16 ≤ r.length then
            some (.v128Const (BitVec.ofNat 128 (WVal.readLE r 0 16)),
              r.drop 16)
          else none
      | 13 =>
          if 16 ≤ r.length ∧ (r.take 16).all (fun b => b.toNat < 32) then
            some (.v128Shuffle (r.take 16), r.drop 16)
          else none
      | 14 => some (.v128Swizzle, r)
      | 15 => some (.v128Splat8, r)
      | 16 => some (.v128Splat16, r)
      | 17 => some (.v128Splat32, r)
      | 18 => some (.v128Splat64, r)
      | 21 => match r with
              | b :: r' => if b.toNat < 16 then some (.v128Extract8s b.toNat, r') else none
              | [] => none
      | 22 => match r with
              | b :: r' => if b.toNat < 16 then some (.v128Extract8u b.toNat, r') else none
              | [] => none
      | 23 => match r with
              | b :: r' => if b.toNat < 16 then some (.v128Replace8 b.toNat, r') else none
              | [] => none
      | 24 => match r with
              | b :: r' => if b.toNat < 8 then some (.v128Extract16s b.toNat, r') else none
              | [] => none
      | 25 => match r with
              | b :: r' => if b.toNat < 8 then some (.v128Extract16u b.toNat, r') else none
              | [] => none
      | 26 => match r with
              | b :: r' => if b.toNat < 8 then some (.v128Replace16 b.toNat, r') else none
              | [] => none
      | 27 => match r with
              | b :: r' => if b.toNat < 4 then some (.v128Extract32 b.toNat, r') else none
              | [] => none
      | 28 => match r with
              | b :: r' => if b.toNat < 4 then some (.v128Replace32 b.toNat, r') else none
              | [] => none
      | 29 => match r with
              | b :: r' => if b.toNat < 2 then some (.v128Extract64 b.toNat, r') else none
              | [] => none
      | 30 => match r with
              | b :: r' => if b.toNat < 2 then some (.v128Replace64 b.toNat, r') else none
              | [] => none
      | 77 => some (.v128Not, r)
      | 78 => some (.v128And, r)
      | 79 => some (.v128Andnot, r)
      | 80 => some (.v128Or, r)
      | 81 => some (.v128Xor, r)
      | 82 => some (.v128Bitselect, r)
      | 110 => some (.v128Add8, r)
      | 111 => some (.v128AddSat8s, r)
      | 112 => some (.v128AddSat8u, r)
      | 113 => some (.v128Sub8, r)
      | 114 => some (.v128SubSat8s, r)
      | 115 => some (.v128SubSat8u, r)
      | 142 => some (.v128Add16, r)
      | 143 => some (.v128AddSat16s, r)
      | 144 => some (.v128AddSat16u, r)
      | 145 => some (.v128Sub16, r)
      | 146 => some (.v128SubSat16s, r)
      | 147 => some (.v128SubSat16u, r)
      | 149 => some (.v128Mul16, r)
      | 174 => some (.v128Add32, r)
      | 175 => some (.v128Sub32, r)
      | 177 => some (.v128Mul32, r)
      | 186 => some (.v128Dot16, r)
      | _ => none

/-- Decode a single instruction (any prefix byte). This is the
    audit: opcodes not listed here — floats, div/rem,
    `memory.grow`, mutable-global set, conversions, reference
    and atomic prefixes — all return `none`. -/
def decodeInstr1 (types : List (List WTy × List WTy)) (bs : List UInt8) :
    Option (AuditInstr × List UInt8) :=
  match bs with
  | [] => none
  | b :: r =>
      match b.toNat with
      | 0x00 => some (.unreachable, r)
      | 0x01 => some (.nop, r)
      | 0x02 => match decodeBlocktype types r with
                | some ((p, q), r') => some (.block p q, r')
                | none => none
      | 0x03 => match decodeBlocktype types r with
                | some ((p, q), r') => some (.loop p q, r')
                | none => none
      | 0x04 => match decodeBlocktype types r with
                | some ((p, q), r') => some (.if_ p q, r')
                | none => none
      | 0x05 => some (.else_, r)
      | 0x0B => some (.end_, r)
      | 0x0C => match uleb32 r with
                | some (n, r') => some (.br n, r')
                | none => none
      | 0x0D => match uleb32 r with
                | some (n, r') => some (.brIf n, r')
                | none => none
      | 0x0E => match uleb32 r with
                | some (k, r1) =>
                    if k + 1 ≤ r1.length then
                      match decodeIdxVecAux (k + 1) r1 with
                      | some (idxs, r') =>
                          match idxs.reverse with
                          | [] => none
                          | d :: ls => some (.brTable ls.reverse d, r')
                      | none => none
                    else none
                | none => none
      | 0x0F => some (.return_, r)
      | 0x10 => match uleb32 r with
                | some (n, r') => some (.call n, r')
                | none => none
      | 0x1A => some (.drop_, r)
      | 0x1B => some (.select, r)
      | 0x1C => match decodeValtyVec r with
                | some ([_], r') => some (.select, r')
                | _ => none
      | 0x20 => match uleb32 r with
                | some (n, r') => some (.localGet n, r')
                | none => none
      | 0x21 => match uleb32 r with
                | some (n, r') => some (.localSet n, r')
                | none => none
      | 0x22 => match uleb32 r with
                | some (n, r') => some (.localTee n, r')
                | none => none
      | 0x23 => match uleb32 r with
                | some (n, r') => some (.globalGet n, r')
                | none => none
      | 0x28 => match decodeMemarg 2 r with
                | some ((a, o), r') => some (.i32Load a o, r')
                | none => none
      | 0x29 => match decodeMemarg 3 r with
                | some ((a, o), r') => some (.i64Load a o, r')
                | none => none
      | 0x2D => match decodeMemarg 0 r with
                | some ((a, o), r') => some (.i32Load8u a o, r')
                | none => none
      | 0x2F => match decodeMemarg 1 r with
                | some ((a, o), r') => some (.i32Load16u a o, r')
                | none => none
      | 0x31 => match decodeMemarg 0 r with
                | some ((a, o), r') => some (.i64Load8u a o, r')
                | none => none
      | 0x33 => match decodeMemarg 1 r with
                | some ((a, o), r') => some (.i64Load16u a o, r')
                | none => none
      | 0x36 => match decodeMemarg 2 r with
                | some ((a, o), r') => some (.i32Store a o, r')
                | none => none
      | 0x37 => match decodeMemarg 3 r with
                | some ((a, o), r') => some (.i64Store a o, r')
                | none => none
      | 0x3A => match decodeMemarg 0 r with
                | some ((a, o), r') => some (.i32Store8 a o, r')
                | none => none
      | 0x3B => match decodeMemarg 1 r with
                | some ((a, o), r') => some (.i32Store16 a o, r')
                | none => none
      | 0x3C => match decodeMemarg 0 r with
                | some ((a, o), r') => some (.i64Store8 a o, r')
                | none => none
      | 0x3D => match decodeMemarg 1 r with
                | some ((a, o), r') => some (.i64Store16 a o, r')
                | none => none
      | 0x3F => match r with
                | b' :: r' => if b'.toNat = 0 then some (.memorySize, r') else none
                | [] => none
      | 0x41 => match decodeSleb 5 r with
                | some (v, r') =>
                    if -(2^31 : Int) ≤ v ∧ v < 2^31 then
                      some (.i32Const (BitVec.ofInt 32 v), r')
                    else none
                | none => none
      | 0x42 => match decodeSleb 10 r with
                | some (v, r') =>
                    if -(2^63 : Int) ≤ v ∧ v < 2^63 then
                      some (.i64Const (BitVec.ofInt 64 v), r')
                    else none
                | none => none
      | 0x45 => some (.i32Eqz, r)
      | 0x46 => some (.i32Eq, r)
      | 0x47 => some (.i32Ne, r)
      | 0x48 => some (.i32LtS, r)
      | 0x49 => some (.i32LtU, r)
      | 0x4A => some (.i32GtS, r)
      | 0x4B => some (.i32GtU, r)
      | 0x4C => some (.i32LeS, r)
      | 0x4D => some (.i32LeU, r)
      | 0x4E => some (.i32GeS, r)
      | 0x4F => some (.i32GeU, r)
      | 0x50 => some (.i64Eqz, r)
      | 0x51 => some (.i64Eq, r)
      | 0x52 => some (.i64Ne, r)
      | 0x53 => some (.i64LtS, r)
      | 0x54 => some (.i64LtU, r)
      | 0x55 => some (.i64GtS, r)
      | 0x56 => some (.i64GtU, r)
      | 0x57 => some (.i64LeS, r)
      | 0x58 => some (.i64LeU, r)
      | 0x59 => some (.i64GeS, r)
      | 0x5A => some (.i64GeU, r)
      | 0x67 => some (.i32Clz, r)
      | 0x68 => some (.i32Ctz, r)
      | 0x69 => some (.i32Popcnt, r)
      | 0x6A => some (.i32Add, r)
      | 0x6B => some (.i32Sub, r)
      | 0x6C => some (.i32Mul, r)
      | 0x71 => some (.i32And, r)
      | 0x72 => some (.i32Or, r)
      | 0x73 => some (.i32Xor, r)
      | 0x74 => some (.i32Shl, r)
      | 0x75 => some (.i32ShrS, r)
      | 0x76 => some (.i32ShrU, r)
      | 0x77 => some (.i32Rotl, r)
      | 0x78 => some (.i32Rotr, r)
      | 0x79 => some (.i64Clz, r)
      | 0x7A => some (.i64Ctz, r)
      | 0x7B => some (.i64Popcnt, r)
      | 0x7C => some (.i64Add, r)
      | 0x7D => some (.i64Sub, r)
      | 0x7E => some (.i64Mul, r)
      | 0x83 => some (.i64And, r)
      | 0x84 => some (.i64Or, r)
      | 0x85 => some (.i64Xor, r)
      | 0x86 => some (.i64Shl, r)
      | 0x87 => some (.i64ShrS, r)
      | 0x88 => some (.i64ShrU, r)
      | 0x89 => some (.i64Rotl, r)
      | 0x8A => some (.i64Rotr, r)
      | 0xA7 => some (.i32WrapI64, r)
      | 0xAC => some (.i64ExtendI32S, r)
      | 0xFD => decodeV128Instr r
      | _ => none

/-- Decode an instruction sequence up to and including the
    depth-0 `end` (which is consumed but not emitted). -/
def decodeInstrsAux (types : List (List WTy × List WTy)) :
    Nat → Nat → List UInt8 → Option (List AuditInstr × List UInt8)
  | 0, _, _ => none
  | _, _, [] => none
  | fuel + 1, depth, bs =>
      match decodeInstr1 types bs with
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
          else none

/-- Decode a function body instruction sequence. -/
def decodeInstrs (types : List (List WTy × List WTy)) (bs : List UInt8) :
    Option (List AuditInstr × List UInt8) :=
  decodeInstrsAux types (bs.length + 1) 0 bs

/-! ## Module structure and decoding -/

/-- A decoded audit module: types, functions (declared locals
    plus bodies without the final `end`), one fixed memory
    size, immutable globals, function exports, and active
    data segments. -/
structure AuditModule where
  types : List (List WTy × List WTy)
  funcTypeIdx : List Nat
  funcLocals : List (List WTy)
  funcBodies : List (List AuditInstr)
  memPages : Nat
  globals : List WVal
  exports : List (String × Nat)
  dataSegs : List (Nat × List UInt8)
  deriving DecidableEq, Repr

/-- Read one valtype byte. -/
def readValty (bs : List UInt8) : Option (WTy × List UInt8) :=
  match bs with
  | [] => none
  | b :: r =>
      if b.toNat = 0x7F then some (.i32, r)
      else if b.toNat = 0x7E then some (.i64, r)
      else if b.toNat = 0x7B then some (.v128, r)
      else none

/-- Expected section order rank (datacount sits before code). -/
def sectionRank : Nat → Nat
  | 1 => 1 | 2 => 2 | 3 => 3 | 4 => 4 | 5 => 5 | 6 => 6 | 7 => 7
  | 8 => 8 | 9 => 9 | 12 => 10 | 10 => 11 | 11 => 12
  | _ => 99

/-- Split a module body into `(sectionId, payload)` pairs. -/
def parseSectionsAux : Nat → List UInt8 → Option (List (Nat × List UInt8))
  | 0, _ => none
  | _, [] => some []
  | fuel + 1, bs =>
      match uleb32 bs with
      | some (sid, r1) =>
          match uleb32 r1 with
          | some (size, r2) =>
              if size ≤ r2.length then
                match parseSectionsAux fuel (r2.drop size) with
                | some rest => some ((sid, r2.take size) :: rest)
                | none => none
              else none
          | none => none
      | none => none

/-- Fuel-bounded type-section entry reader. -/
def parseTypesAux : Nat → List UInt8 →
    Option (List (List WTy × List WTy) × List UInt8)
  | 0, r => some ([], r)
  | _, [] => none
  | fuel + 1, b :: r =>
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
      else none

def parseTypes (bs : List UInt8) : Option (List (List WTy × List WTy)) :=
  match uleb32 bs with
  | some (k, r) =>
      if k ≤ r.length then
        match parseTypesAux k r with
        | some (ts, []) => some ts
        | _ => none
      else none
  | none => none

/-- Fuel-bounded uleb32-index vector reader (function section). -/
def parseIdxVecAux : Nat → List UInt8 → Option (List Nat × List UInt8)
  | 0, r => some ([], r)
  | _, [] => none
  | fuel + 1, bs =>
      match uleb32 bs with
      | some (n, r) =>
          match parseIdxVecAux fuel r with
          | some (rest, r') => some (n :: rest, r')
          | none => none
      | none => none

def parseIdxVec (bs : List UInt8) : Option (List Nat) :=
  match uleb32 bs with
  | some (k, r) =>
      if k ≤ r.length then
        match parseIdxVecAux k r with
        | some (idxs, []) => some idxs
        | _ => none
      else none
  | none => none

/-- Memory section: at most one memory; returns its minimum
    size in pages (the fixed memory size). -/
def parseMemory (bs : List UInt8) : Option Nat :=
  match uleb32 bs with
  | some (0, []) => some 0
  | some (1, b :: r) =>
      if b.toNat = 0 || b.toNat = 1 then
        match uleb32 r with
        | some (minP, r1) =>
            if 65536 < minP then none
            else if b.toNat = 0 then
              if r1 = [] then some minP else none
            else
              match uleb32 r1 with
              | some (_, []) => some minP
              | _ => none
        | none => none
      else none
  | _ => none

/-- Evaluate a constant instruction expression (globals and
    data offsets): a single const, or a `global.get` of an
    earlier immutable global. -/
def evalConstExpr (globals : List WVal) (instrs : List AuditInstr) :
    Option WVal :=
  match instrs with
  | [.i32Const v] => some (.i32 v)
  | [.i64Const v] => some (.i64 v)
  | [.v128Const v] => some (.v128 v)
  | [.globalGet i] => globals[i]?
  | _ => none

/-- Fuel-bounded global-section entry reader. -/
def parseGlobalsAux : Nat → List WVal → List UInt8 →
    Option (List WVal × List UInt8)
  | 0, acc, r => some (acc, r)
  | _, _, [] => none
  | fuel + 1, acc, bs =>
      match readValty bs with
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
      | none => none

def parseGlobals (bs : List UInt8) : Option (List WVal) :=
  match uleb32 bs with
  | some (k, r) =>
      if k ≤ r.length then
        match parseGlobalsAux k [] r with
        | some (gs, []) => some gs
        | _ => none
      else none
  | none => none

/-- Fuel-bounded export-section reader. -/
def parseExportsAux : Nat → List UInt8 → Option (List (String × Nat) × List UInt8)
  | 0, r => some ([], r)
  | _, [] => none
  | fuel + 1, bs =>
      match decodeBytes bs with
      | some (nameBs, r1) =>
          match r1 with
          | kind :: r2 =>
              if kind.toNat = 0 then
                match uleb32 r2 with
                | some (idx, r3) =>
                    match parseExportsAux fuel r3 with
                    | some (rest, r4) =>
                        some ((String.ofList
                          (nameBs.map (fun b => Char.ofNat b.toNat)), idx) :: rest, r4)
                    | none => none
                | none => none
              else if kind.toNat = 2 || kind.toNat = 3 then
                match uleb32 r2 with
                | some (_, r3) => parseExportsAux fuel r3
                | none => none
              else none
          | [] => none
      | none => none

def parseExports (bs : List UInt8) : Option (List (String × Nat)) :=
  match uleb32 bs with
  | some (k, r) =>
      if k ≤ r.length then
        match parseExportsAux k r with
        | some (es, []) => some es
        | _ => none
      else none
  | none => none

/-- Fuel-bounded local-declaration reader. -/
def parseLocalsAux : Nat → List UInt8 → Option (List WTy × List UInt8)
  | 0, r => some ([], r)
  | _, [] => none
  | fuel + 1, bs =>
      match uleb32 bs with
      | some (n, r1) =>
          if n ≤ 10000 then
            match readValty r1 with
            | some (t, r2) =>
                match parseLocalsAux fuel r2 with
                | some (rest, r3) => some (List.replicate n t ++ rest, r3)
                | none => none
            | none => none
          else none
      | none => none

/-- Parse one function body (locals + instructions). -/
def parseBody (types : List (List WTy × List WTy)) (bs : List UInt8) :
    Option (List WTy × List AuditInstr) :=
  match uleb32 bs with
  | some (k, r) =>
      if k ≤ r.length then
        match parseLocalsAux k r with
        | some (locs, r1) =>
            if 50000 < locs.length then none else
            match decodeInstrs types r1 with
            | some (instrs, []) => some (locs, instrs)
            | _ => none
        | none => none
      else none
  | none => none

/-- Fuel-bounded code-section reader. -/
def parseCodeAux (types : List (List WTy × List WTy)) :
    Nat → List UInt8 →
    Option ((List (List WTy) × List (List AuditInstr) × Nat) × List UInt8)
  | 0, r => some (([], [], 0), r)
  | _, [] => none
  | fuel + 1, bs =>
      match uleb32 bs with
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
      | none => none

def parseCode (types : List (List WTy × List WTy)) (bs : List UInt8) :
    Option (List (List WTy) × List (List AuditInstr)) :=
  match uleb32 bs with
  | some (k, r) =>
      if k ≤ r.length then
        match parseCodeAux types k r with
        | some ((locss, bodiess, _), []) => some (locss, bodiess)
        | _ => none
      else none
  | none => none

/-- Fuel-bounded data-section reader; returns active segments
    and the total segment count (passive included). -/
def parseDataAux : Nat → List UInt8 →
    Option ((List (Nat × List UInt8) × Nat) × List UInt8)
  | 0, r => some (([], 0), r)
  | _, [] => none
  | fuel + 1, bs =>
      match uleb32 bs with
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
      | _ => none

def parseData (bs : List UInt8) :
    Option (List (Nat × List UInt8) × Nat) :=
  match uleb32 bs with
  | some (k, r) =>
      if k ≤ r.length then
        match parseDataAux k r with
        | some (res, []) => some res
        | _ => none
      else none
  | none => none

/-- Section ids that must be empty (tables, elements) or are
    rejected outright (imports, start). -/
def parseEmptyVec (bs : List UInt8) : Option Unit :=
  match uleb32 bs with
  | some (0, []) => some ()
  | _ => none

/-- Module-building state threaded through the section fold. -/
structure ModBuild where
  types : List (List WTy × List WTy)
  funcTypeIdx : List Nat
  funcLocals : List (List WTy)
  funcBodies : List (List AuditInstr)
  memPages : Nat
  globals : List WVal
  exports : List (String × Nat)
  dataSegs : List (Nat × List UInt8)
  dataCount : Option Nat
  dataTotal : Nat
  lastRank : Nat
  deriving Inhabited

def ModBuild.empty : ModBuild :=
  ⟨[], [], [], [], 0, [], [], [], none, 0, 0⟩

/-- Fold one section into the build state (audit rejects
    imports and start sections outright). -/
def applySection (st : ModBuild) (sid : Nat) (payload : List UInt8) :
    Option ModBuild :=
  match sid with
  | 0 => some st
  | 1 => match parseTypes payload with
         | some ts => some { st with types := ts }
         | none => none
  | 2 => none
  | 3 => match parseIdxVec payload with
         | some idxs => some { st with funcTypeIdx := idxs }
         | none => none
  | 4 => match parseEmptyVec payload with
         | some _ => some st
         | none => none
  | 5 => match parseMemory payload with
         | some p => some { st with memPages := p }
         | none => none
  | 6 => match parseGlobals payload with
         | some gs => some { st with globals := gs }
         | none => none
  | 7 => match parseExports payload with
         | some es => some { st with exports := es }
         | none => none
  | 8 => none
  | 9 => match parseEmptyVec payload with
         | some _ => some st
         | none => none
  | 10 => match parseCode st.types payload with
          | some (locss, bodiess) =>
              some { st with funcLocals := locss, funcBodies := bodiess }
          | none => none
  | 11 => match parseData payload with
          | some (segs, total) =>
              some { st with dataSegs := segs, dataTotal := total }
          | none => none
  | 12 => match uleb32 payload with
          | some (n, []) => some { st with dataCount := some n }
          | _ => none
  | _ => none

/-- Fold sections in order, enforcing the section order. -/
def foldSectionsAux : Nat → ModBuild → List (Nat × List UInt8) →
    Option ModBuild
  | 0, _, _ => none
  | _, st, [] => some st
  | fuel + 1, st, (sid, payload) :: rest =>
      let rank := sectionRank sid
      if sid = 0 then
        match foldSectionsAux fuel st rest with
        | some st' => some st'
        | none => none
      else if st.lastRank < rank ∧ rank < 99 then
        match applySection st sid payload with
        | some st1 =>
            foldSectionsAux fuel { st1 with lastRank := rank } rest
        | none => none
      else none

/-- Decode an audit module from bytes (determinism / opcode-subset audit).
    Rejects (returns `none`): bad magic/version, truncated sections, imports,
    start section, float valtypes/instructions, div/rem, `memory.grow`,
    mutable globals, tables/elements, multiple memories, out-of-order or
    unknown sections, dangling function/type/export/datacount references.

    Note: `decodeAuditWasm` is intentionally lossy on non-executable/host
    metadata (it skips custom sections `sid = 0`, passive data segments,
    data-count section metadata after checking count, and non-function
    export kinds 2/3 such as `(export "memory" (memory 0))`), and does not
    perform full Wasm 1.0 stack-type validation. Structural validity
    (ASCII/UTF-8 unique export names, `"memory"` reservation, in-bounds
    active data segments requiring memory 0, valid local/func/global/memory
    instruction indices, balanced labels) is enforced by
    `WasmEncode.wellFormedAudit`, and dynamic stack/type safety for
    compiled `.Wrela` modules is established by `CompileDevSound`. -/
def decodeAuditWasm (bs : ByteArray) : Option AuditModule :=
  let bytes := byteList bs
  if bytes.take 8 = [0, 97, 115, 109, 1, 0, 0, 0] then
    match parseSectionsAux (bytes.length + 1) (bytes.drop 8) with
    | some sections =>
        match foldSectionsAux (sections.length + 1) ModBuild.empty sections with
        | some st =>
            if st.funcTypeIdx.length == st.funcBodies.length &&
                st.funcTypeIdx.all (fun i => i < st.types.length) &&
                st.exports.all (fun e => e.2 < st.funcTypeIdx.length) &&
                (match st.dataCount with
                 | some dc => dc == st.dataTotal
                 | none => true) then
              some ⟨st.types, st.funcTypeIdx, st.funcLocals,
                st.funcBodies, st.memPages, st.globals, st.exports,
                st.dataSegs⟩
            else none
        | none => none
    | none => none
  else none

/-! ## Operational semantics -/

/-- Match an `else`/`end` for positions of block-like
    instructions. Returns (endTable, elseTable) association
    lists keyed by the block instruction's position. -/
def matchTablesAux : Nat → Nat → List AuditInstr → List Nat →
    List (Nat × Nat) → List (Nat × Nat) → (List (Nat × Nat) × List (Nat × Nat))
  | 0, _, _, _, ends, elses => (ends, elses)
  | _, _, [], _, ends, elses => (ends, elses)
  | fuel + 1, pos, instr :: rest, stack, ends, elses =>
      match instr with
      | .block _ _ | .loop _ _ | .if_ _ _ =>
          matchTablesAux fuel (pos + 1) rest (pos :: stack) ends elses
      | .else_ =>
          (match stack with
           | s :: _ =>
               matchTablesAux fuel (pos + 1) rest stack ends ((s, pos) :: elses)
           | [] => matchTablesAux fuel (pos + 1) rest stack ends elses)
      | .end_ =>
          (match stack with
           | s :: stack' =>
               matchTablesAux fuel (pos + 1) rest stack' ((s, pos) :: ends) elses
           | [] => matchTablesAux fuel (pos + 1) rest stack ends elses)
      | _ => matchTablesAux fuel (pos + 1) rest stack ends elses

def matchTables (body : List AuditInstr) :
    (List (Nat × Nat) × List (Nat × Nat)) :=
  matchTablesAux (body.length + 1) 0 body [] [] []

def tableLookup (t : List (Nat × Nat)) (k : Nat) : Option Nat :=
  (t.find? (fun p => p.1 == k)).map Prod.snd

/-- A structured-control label: jump target, result arity
    (parameter arity for loops), operand-stack height at
    entry, and loop flag. -/
structure WLabel where
  target : Nat
  arity : Nat
  height : Nat
  isLoop : Bool
  deriving DecidableEq, Repr, Inhabited

/-- Saved caller state for `call`/`return`. -/
structure WSave where
  func : Nat
  pc : Nat
  locals : List WVal
  stack : List WVal
  labels : List WLabel
  deriving DecidableEq, Repr, Inhabited

/-- Machine state. The operand stack's last element is the top. -/
structure WState where
  func : Nat
  pc : Nat
  locals : List WVal
  stack : List WVal
  labels : List WLabel
  calls : List WSave
  mem : List UInt8
  globals : List WVal
  deriving DecidableEq, Repr, Inhabited

/-- Result of one small step. -/
inductive WStepRes where
  | cont (s : WState)
  | done (vals : List WVal)
  | trap

/-- Function signature (params, results) for a function index. -/
def funcSig (mod : AuditModule) (f : Nat) : Option (List WTy × List WTy) :=
  match mod.funcTypeIdx[f]? with
  | some ti => mod.types[ti]?
  | none => none

/-- Top `n` stack values (in order) plus the rest. -/
def popN (n : Nat) (stack : List WVal) : Option (List WVal × List WVal) :=
  if n ≤ stack.length then
    some (stack.drop (stack.length - n), stack.take (stack.length - n))
  else none

/-- Return-from-function handling shared by `return`,
    fall-off-end, and both. -/
def doReturn (st : WState) (arity : Nat) : WStepRes :=
  match popN arity st.stack with
  | none => .trap
  | some (vals, _) =>
      match st.calls with
      | [] => .done vals
      | s :: cs =>
          .cont { st with func := s.func, pc := s.pc,
                          locals := s.locals, stack := s.stack ++ vals,
                          labels := s.labels, calls := cs }

/-- Branch to label depth `n` (0 = innermost). -/
def doBr (st : WState) (n : Nat) : WStepRes :=
  match st.labels[n]? with
  | none => .trap
  | some lab =>
      match popN lab.arity st.stack with
      | none => .trap
      | some (vals, _) =>
          let labels' :=
            if lab.isLoop then st.labels.drop n else st.labels.drop (n + 1)
          .cont { st with stack := st.stack.take lab.height ++ vals,
                          labels := labels', pc := lab.target }

/-- i32 binary operation helper (trap on type mismatch). -/
def i32Bin (st : WState) (f : BitVec 32 → BitVec 32 → BitVec 32) :
    WStepRes :=
  match popN 2 st.stack with
  | some ([.i32 a, .i32 b], rest) =>
      .cont { st with stack := rest ++ [.i32 (f a b)], pc := st.pc + 1 }
  | _ => .trap

/-- i32 comparison helper. -/
def i32Cmp (st : WState) (f : BitVec 32 → BitVec 32 → Bool) : WStepRes :=
  i32Bin st (fun a b => if f a b then 1 else 0)

/-- i32 unary operation helper. -/
def i32Un (st : WState) (f : BitVec 32 → BitVec 32) : WStepRes :=
  match popN 1 st.stack with
  | some ([.i32 a], rest) =>
      .cont { st with stack := rest ++ [.i32 (f a)], pc := st.pc + 1 }
  | _ => .trap

/-- i64 binary operation helper. -/
def i64Bin (st : WState) (f : BitVec 64 → BitVec 64 → BitVec 64) :
    WStepRes :=
  match popN 2 st.stack with
  | some ([.i64 a, .i64 b], rest) =>
      .cont { st with stack := rest ++ [.i64 (f a b)], pc := st.pc + 1 }
  | _ => .trap

/-- i64 comparison helper (result is i32, per the Wasm spec). -/
def i64Cmp (st : WState) (f : BitVec 64 → BitVec 64 → Bool) : WStepRes :=
  match popN 2 st.stack with
  | some ([.i64 a, .i64 b], rest) =>
      .cont { st with stack := rest ++
        [.i32 (if f a b then 1 else 0)], pc := st.pc + 1 }
  | _ => .trap

/-- i64 test helper (result is i32, per the Wasm spec). -/
def i64Test (st : WState) (f : BitVec 64 → Bool) : WStepRes :=
  match popN 1 st.stack with
  | some ([.i64 a], rest) =>
      .cont { st with stack := rest ++
        [.i32 (if f a then 1 else 0)], pc := st.pc + 1 }
  | _ => .trap

/-- i64 unary operation helper. -/
def i64Un (st : WState) (f : BitVec 64 → BitVec 64) : WStepRes :=
  match popN 1 st.stack with
  | some ([.i64 a], rest) =>
      .cont { st with stack := rest ++ [.i64 (f a)], pc := st.pc + 1 }
  | _ => .trap

/-- Load helper: address from the top i32 plus offset, bounds
    checked against the fixed memory. Returns the loaded Nat
    and the remaining stack. -/
def doLoad (st : WState) (offset len : Nat) :
    Option (Nat × List WVal) :=
  match popN 1 st.stack with
  | some ([.i32 a], rest) =>
      let addr := a.toNat + offset
      if addr + len ≤ st.mem.length then
        some (WVal.readLE st.mem addr len, rest)
      else none
  | _ => none

/-- Store helper. -/
def doStore (st : WState) (offset len : Nat) (val : Nat) :
    WStepRes :=
  match popN 2 st.stack with
  | some ([.i32 a, _], rest) =>
      let addr := a.toNat + offset
      if addr + len ≤ st.mem.length then
        .cont { st with mem := WVal.writeLE st.mem addr len val,
                        stack := rest, pc := st.pc + 1 }
      else .trap
  | _ => .trap

/-- Unsigned lane `i` of width `w` in a v128 value. -/
def laneU (w : Nat) (x : BitVec 128) (i : Nat) : Nat :=
  (x.toNat / 2^(w * i)) % 2^w

/-- Signed lane `i` of width `w` in a v128 value. -/
def sLane (w : Nat) (x : BitVec 128) (i : Nat) : Int :=
  if laneU w x i < 2^(w - 1) then (laneU w x i : Int)
  else (laneU w x i : Int) - 2^w

/-- Pack lane values (each already reduced mod `2^w`) into a
    v128. -/
def packLanes (w count : Nat) (f : Nat → Nat) : BitVec 128 :=
  BitVec.ofNat 128
    ((List.range count).foldl (fun acc i => acc + f i * 2^(w * i)) 0)

/-- Lane-wise binary v128 operation helper. -/
def v128BinLanes (st : WState) (w count : Nat)
    (f : BitVec 128 → BitVec 128 → Nat → Nat) : WStepRes :=
  match popN 2 st.stack with
  | some ([.v128 a, .v128 b], rest) =>
      .cont { st with stack := rest ++ [.v128 (packLanes w count (f a b))],
                      pc := st.pc + 1 }
  | _ => .trap

/-- One small step of the audit machine. -/
def wasmStep (mod : AuditModule) (st : WState) : WStepRes :=
  let body := mod.funcBodies.getD st.func []
  let (ends, elses) := matchTables body
  match body[st.pc]? with
  | none =>
      match funcSig mod st.func with
      | some (_, results) => doReturn st results.length
      | none => .trap
  | some instr =>
      match instr with
      | .unreachable => .trap
      | .nop => .cont { st with pc := st.pc + 1 }
      | .block params results =>
          if params.length ≤ st.stack.length then
            match tableLookup ends st.pc with
            | some e =>
                .cont { st with
                  labels := ⟨e + 1, results.length,
                    st.stack.length - params.length, false⟩ :: st.labels, pc := st.pc + 1 }
            | none => .trap
          else .trap
      | .loop params _ =>
          if params.length ≤ st.stack.length then
            .cont { st with
              labels := ⟨st.pc + 1, params.length,
                st.stack.length - params.length, true⟩ :: st.labels, pc := st.pc + 1 }
          else .trap
      | .if_ params results =>
          match popN 1 st.stack with
          | some ([.i32 c], rest) =>
              if params.length ≤ rest.length then
                match tableLookup ends st.pc with
                | none => .trap
                | some e =>
                    if c ≠ 0 then
                      .cont { st with
                        stack := rest,
                        labels := ⟨e + 1, results.length,
                          rest.length - params.length, false⟩ :: st.labels, pc := st.pc + 1 }
                    else
                      match tableLookup elses st.pc with
                      | some el =>
                          .cont { st with
                            stack := rest,
                            labels := ⟨e + 1, results.length,
                              rest.length - params.length, false⟩ :: st.labels,
                            pc := el + 1 }
                      | none =>
                          .cont { st with stack := rest, pc := e + 1 }
              else .trap
          | _ => .trap
      | .else_ =>
          match st.labels with
          | lab :: labs =>
              .cont { st with labels := labs, pc := lab.target }
          | [] => .trap
      | .end_ =>
          match st.labels with
          | _ :: labs => .cont { st with labels := labs, pc := st.pc + 1 }
          | [] => .trap
      | .br n => doBr st n
      | .brIf n =>
          match popN 1 st.stack with
          | some ([.i32 c], rest) =>
              if c ≠ 0 then
                doBr { st with stack := rest } n
              else .cont { st with stack := rest, pc := st.pc + 1 }
          | _ => .trap
      | .brTable targets default =>
          match popN 1 st.stack with
          | some ([.i32 c], rest) =>
              doBr { st with stack := rest }
                (targets.getD c.toNat default)
          | _ => .trap
      | .return_ =>
          match funcSig mod st.func with
          | some (_, results) => doReturn st results.length
          | none => .trap
      | .call f =>
          match funcSig mod f, mod.funcBodies[f]? with
          | some (params, _), some _ =>
              match popN params.length st.stack with
              | none => .trap
              | some (args, rest) =>
                  if (args.map WVal.ty) = params then
                    let locs := mod.funcLocals.getD f []
                    .cont { st with func := f, pc := 0,
                                    locals := args ++ locs.map WVal.zeroOf,
                                    stack := [], labels := [],
                                    calls := ⟨st.func, st.pc + 1, st.locals,
                                      rest, st.labels⟩ :: st.calls }
                  else .trap
          | _, _ => .trap
      | .drop_ =>
          match popN 1 st.stack with
          | some (_, rest) => .cont { st with stack := rest, pc := st.pc + 1 }
          | none => .trap
      | .select =>
          match popN 3 st.stack with
          | some ([v1, v2, .i32 c], rest) =>
              if v1.ty = v2.ty then
                .cont { st with
                  stack := rest ++ [if c ≠ 0 then v1 else v2], pc := st.pc + 1 }
              else .trap
          | _ => .trap
      | .localGet i =>
          match st.locals[i]? with
          | some v => .cont { st with stack := st.stack ++ [v], pc := st.pc + 1 }
          | none => .trap
      | .localSet i =>
          match popN 1 st.stack with
          | some ([v], rest) =>
              if i < st.locals.length then
                .cont { st with locals := st.locals.set i v,
                                stack := rest, pc := st.pc + 1 }
              else .trap
          | _ => .trap
      | .localTee i =>
          match st.stack.getLast?, st.locals[i]? with
          | some v, some _ =>
              if i < st.locals.length then
                .cont { st with locals := st.locals.set i v, pc := st.pc + 1 }
              else .trap
          | _, _ => .trap
      | .globalGet i =>
          match st.globals[i]? with
          | some v => .cont { st with stack := st.stack ++ [v], pc := st.pc + 1 }
          | none => .trap
      | .i32Const v =>
          .cont { st with stack := st.stack ++ [.i32 v], pc := st.pc + 1 }
      | .i64Const v =>
          .cont { st with stack := st.stack ++ [.i64 v], pc := st.pc + 1 }
      | .v128Const v =>
          .cont { st with stack := st.stack ++ [.v128 v], pc := st.pc + 1 }
      | .i32Load _ o =>
          match doLoad st o 4 with
          | some (n, rest) =>
              .cont { st with stack := rest ++ [.i32 (BitVec.ofNat 32 n)], pc := st.pc + 1 }
          | none => .trap
      | .i32Load8u _ o =>
          match doLoad st o 1 with
          | some (n, rest) =>
              .cont { st with stack := rest ++ [.i32 (BitVec.ofNat 32 n)], pc := st.pc + 1 }
          | none => .trap
      | .i32Load16u _ o =>
          match doLoad st o 2 with
          | some (n, rest) =>
              .cont { st with stack := rest ++ [.i32 (BitVec.ofNat 32 n)], pc := st.pc + 1 }
          | none => .trap
      | .i64Load _ o =>
          match doLoad st o 8 with
          | some (n, rest) =>
              .cont { st with stack := rest ++ [.i64 (BitVec.ofNat 64 n)], pc := st.pc + 1 }
          | none => .trap
      | .i64Load8u _ o =>
          match doLoad st o 1 with
          | some (n, rest) =>
              .cont { st with stack := rest ++ [.i64 (BitVec.ofNat 64 n)], pc := st.pc + 1 }
          | none => .trap
      | .i64Load16u _ o =>
          match doLoad st o 2 with
          | some (n, rest) =>
              .cont { st with stack := rest ++ [.i64 (BitVec.ofNat 64 n)], pc := st.pc + 1 }
          | none => .trap
      | .i32Store _ o =>
          match popN 2 st.stack with
          | some ([_, .i32 v], _) => doStore st o 4 v.toNat
          | _ => .trap
      | .i32Store8 _ o =>
          match popN 2 st.stack with
          | some ([_, .i32 v], _) => doStore st o 1 v.toNat
          | _ => .trap
      | .i32Store16 _ o =>
          match popN 2 st.stack with
          | some ([_, .i32 v], _) => doStore st o 2 v.toNat
          | _ => .trap
      | .i64Store _ o =>
          match popN 2 st.stack with
          | some ([_, .i64 v], _) => doStore st o 8 v.toNat
          | _ => .trap
      | .i64Store8 _ o =>
          match popN 2 st.stack with
          | some ([_, .i64 v], _) => doStore st o 1 v.toNat
          | _ => .trap
      | .i64Store16 _ o =>
          match popN 2 st.stack with
          | some ([_, .i64 v], _) => doStore st o 2 v.toNat
          | _ => .trap
      | .v128Load _ o =>
          match doLoad st o 16 with
          | some (n, rest) =>
              .cont { st with stack := rest ++ [.v128 (BitVec.ofNat 128 n)], pc := st.pc + 1 }
          | none => .trap
      | .v128Store _ o =>
          match popN 2 st.stack with
          | some ([_, .v128 v], _) => doStore st o 16 v.toNat
          | _ => .trap
      | .memorySize =>
          .cont { st with
            stack := st.stack ++
              [.i32 (BitVec.ofNat 32 (st.mem.length / 65536))], pc := st.pc + 1 }
      | .i32Eqz => i32Un st (fun a => if a = 0 then 1 else 0)
      | .i32Eq => i32Cmp st (· = ·)
      | .i32Ne => i32Cmp st (· ≠ ·)
      | .i32LtS => i32Cmp st (fun a b => WVal.s32 a < WVal.s32 b)
      | .i32LtU => i32Cmp st (fun a b => a.toNat < b.toNat)
      | .i32GtS => i32Cmp st (fun a b => WVal.s32 a > WVal.s32 b)
      | .i32GtU => i32Cmp st (fun a b => a.toNat > b.toNat)
      | .i32LeS => i32Cmp st (fun a b => WVal.s32 a ≤ WVal.s32 b)
      | .i32LeU => i32Cmp st (fun a b => a.toNat ≤ b.toNat)
      | .i32GeS => i32Cmp st (fun a b => WVal.s32 a ≥ WVal.s32 b)
      | .i32GeU => i32Cmp st (fun a b => a.toNat ≥ b.toNat)
      | .i32Clz =>
          i32Un st (fun a => BitVec.ofNat 32 (WVal.clz 32 a.toNat))
      | .i32Ctz =>
          i32Un st (fun a => BitVec.ofNat 32 (WVal.ctz 32 a.toNat))
      | .i32Popcnt =>
          i32Un st (fun a => BitVec.ofNat 32 (WVal.popcnt 32 a.toNat))
      | .i32Add => i32Bin st (· + ·)
      | .i32Sub => i32Bin st (· - ·)
      | .i32Mul => i32Bin st (· * ·)
      | .i32And => i32Bin st (· &&& ·)
      | .i32Or => i32Bin st (· ||| ·)
      | .i32Xor => i32Bin st (· ^^^ ·)
      | .i32Shl => i32Bin st (fun a b => a <<< (b.toNat % 32))
      | .i32ShrU => i32Bin st (fun a b => a >>> (b.toNat % 32))
      | .i32ShrS =>
          i32Bin st (fun a b =>
            BitVec.ofInt 32 (WVal.s32 a / 2 ^ (b.toNat % 32)))
      | .i32Rotl => i32Bin st (fun a b => a.rotateLeft b.toNat)
      | .i32Rotr => i32Bin st (fun a b => a.rotateRight b.toNat)
      | .i64Eqz => i64Test st (· = 0)
      | .i64Eq => i64Cmp st (· = ·)
      | .i64Ne => i64Cmp st (· ≠ ·)
      | .i64LtS => i64Cmp st (fun a b => WVal.s64 a < WVal.s64 b)
      | .i64LtU => i64Cmp st (fun a b => a.toNat < b.toNat)
      | .i64GtS => i64Cmp st (fun a b => WVal.s64 a > WVal.s64 b)
      | .i64GtU => i64Cmp st (fun a b => a.toNat > b.toNat)
      | .i64LeS => i64Cmp st (fun a b => WVal.s64 a ≤ WVal.s64 b)
      | .i64LeU => i64Cmp st (fun a b => a.toNat ≤ b.toNat)
      | .i64GeS => i64Cmp st (fun a b => WVal.s64 a ≥ WVal.s64 b)
      | .i64GeU => i64Cmp st (fun a b => a.toNat ≥ b.toNat)
      | .i64Clz =>
          i64Un st (fun a => BitVec.ofNat 64 (WVal.clz 64 a.toNat))
      | .i64Ctz =>
          i64Un st (fun a => BitVec.ofNat 64 (WVal.ctz 64 a.toNat))
      | .i64Popcnt =>
          i64Un st (fun a => BitVec.ofNat 64 (WVal.popcnt 64 a.toNat))
      | .i64Add => i64Bin st (· + ·)
      | .i64Sub => i64Bin st (· - ·)
      | .i64Mul => i64Bin st (· * ·)
      | .i64And => i64Bin st (· &&& ·)
      | .i64Or => i64Bin st (· ||| ·)
      | .i64Xor => i64Bin st (· ^^^ ·)
      | .i64Shl => i64Bin st (fun a b => a <<< (b.toNat % 64))
      | .i64ShrU => i64Bin st (fun a b => a >>> (b.toNat % 64))
      | .i64ShrS =>
          i64Bin st (fun a b =>
            BitVec.ofInt 64 (WVal.s64 a / 2 ^ (b.toNat % 64)))
      | .i64Rotl => i64Bin st (fun a b => a.rotateLeft b.toNat)
      | .i64Rotr => i64Bin st (fun a b => a.rotateRight b.toNat)
      | .i64ExtendI32S =>
          match popN 1 st.stack with
          | some ([.i32 a], rest) =>
              .cont { st with stack := rest ++ [.i64 (BitVec.ofInt 64 (WVal.s32 a))], pc := st.pc + 1 }
          | _ => .trap
      | .i32WrapI64 =>
          match popN 1 st.stack with
          | some ([.i64 a], rest) =>
              .cont { st with stack := rest ++ [.i32 (BitVec.ofNat 32 (a.toNat % 2^32))], pc := st.pc + 1 }
          | _ => .trap
      | .v128Splat8 =>
          match popN 1 st.stack with
          | some ([.i32 v], rest) =>
              let n := (List.range 16).foldl
                (fun acc i => acc + (v.toNat % 256) * 2 ^ (8 * i)) 0
              .cont { st with stack := rest ++ [.v128 (BitVec.ofNat 128 n)], pc := st.pc + 1 }
          | _ => .trap
      | .v128Splat16 =>
          match popN 1 st.stack with
          | some ([.i32 v], rest) =>
              let n := (List.range 8).foldl
                (fun acc i => acc + (v.toNat % 65536) * 2 ^ (16 * i)) 0
              .cont { st with stack := rest ++ [.v128 (BitVec.ofNat 128 n)], pc := st.pc + 1 }
          | _ => .trap
      | .v128Splat32 =>
          match popN 1 st.stack with
          | some ([.i32 v], rest) =>
              let n := (List.range 4).foldl
                (fun acc i => acc + v.toNat * 2 ^ (32 * i)) 0
              .cont { st with stack := rest ++ [.v128 (BitVec.ofNat 128 n)], pc := st.pc + 1 }
          | _ => .trap
      | .v128Splat64 =>
          match popN 1 st.stack with
          | some ([.i64 v], rest) =>
              let n := v.toNat + v.toNat * 2 ^ 64
              .cont { st with stack := rest ++ [.v128 (BitVec.ofNat 128 n)], pc := st.pc + 1 }
          | _ => .trap
      | .v128Extract8s lane =>
          match popN 1 st.stack with
          | some ([.v128 x], rest) =>
              let b := (x.toNat / 2 ^ (8 * lane)) % 256
              .cont { st with stack := rest ++
                [.i32 (BitVec.ofInt 32 (if b < 128 then (b : Int)
                                        else (b : Int) - 256))], pc := st.pc + 1 }
          | _ => .trap
      | .v128Extract8u lane =>
          match popN 1 st.stack with
          | some ([.v128 x], rest) =>
              .cont { st with stack := rest ++
                [.i32 (BitVec.ofNat 32 ((x.toNat / 2 ^ (8 * lane)) % 256))], pc := st.pc + 1 }
          | _ => .trap
      | .v128Extract16s lane =>
          match popN 1 st.stack with
          | some ([.v128 x], rest) =>
              let b := (x.toNat / 2 ^ (16 * lane)) % 65536
              .cont { st with stack := rest ++
                [.i32 (BitVec.ofInt 32 (if b < 32768 then (b : Int)
                                        else (b : Int) - 65536))], pc := st.pc + 1 }
          | _ => .trap
      | .v128Extract16u lane =>
          match popN 1 st.stack with
          | some ([.v128 x], rest) =>
              .cont { st with stack := rest ++
                [.i32 (BitVec.ofNat 32 ((x.toNat / 2 ^ (16 * lane)) % 65536))], pc := st.pc + 1 }
          | _ => .trap
      | .v128Extract32 lane =>
          match popN 1 st.stack with
          | some ([.v128 x], rest) =>
              .cont { st with stack := rest ++
                [.i32 (BitVec.ofNat 32 ((x.toNat / 2 ^ (32 * lane)) % 2 ^ 32))], pc := st.pc + 1 }
          | _ => .trap
      | .v128Extract64 lane =>
          match popN 1 st.stack with
          | some ([.v128 x], rest) =>
              .cont { st with stack := rest ++
                [.i64 (BitVec.ofNat 64 ((x.toNat / 2 ^ (64 * lane)) % 2 ^ 64))], pc := st.pc + 1 }
          | _ => .trap
      | .v128Replace8 lane =>
          match popN 2 st.stack with
          | some ([.v128 x, .i32 v], rest) =>
              let base := x.toNat % 2 ^ (8 * lane) +
                x.toNat / 2 ^ (8 * lane + 8) * 2 ^ (8 * lane + 8)
              .cont { st with stack := rest ++
                [.v128 (BitVec.ofNat 128
                  (base + (v.toNat % 256) * 2 ^ (8 * lane)))], pc := st.pc + 1 }
          | _ => .trap
      | .v128Replace16 lane =>
          match popN 2 st.stack with
          | some ([.v128 x, .i32 v], rest) =>
              let base := x.toNat % 2 ^ (16 * lane) +
                x.toNat / 2 ^ (16 * lane + 16) * 2 ^ (16 * lane + 16)
              .cont { st with stack := rest ++
                [.v128 (BitVec.ofNat 128
                  (base + (v.toNat % 65536) * 2 ^ (16 * lane)))], pc := st.pc + 1 }
          | _ => .trap
      | .v128Replace32 lane =>
          match popN 2 st.stack with
          | some ([.v128 x, .i32 v], rest) =>
              let base := x.toNat % 2 ^ (32 * lane) +
                x.toNat / 2 ^ (32 * lane + 32) * 2 ^ (32 * lane + 32)
              .cont { st with stack := rest ++
                [.v128 (BitVec.ofNat 128 (base + v.toNat * 2 ^ (32 * lane)))], pc := st.pc + 1 }
          | _ => .trap
      | .v128Replace64 lane =>
          match popN 2 st.stack with
          | some ([.v128 x, .i64 v], rest) =>
              let base := x.toNat % 2 ^ (64 * lane) +
                x.toNat / 2 ^ (64 * lane + 64) * 2 ^ (64 * lane + 64)
              .cont { st with stack := rest ++
                [.v128 (BitVec.ofNat 128 (base + v.toNat * 2 ^ (64 * lane)))], pc := st.pc + 1 }
          | _ => .trap
      | .v128Shuffle lanes =>
          match popN 2 st.stack with
          | some ([.v128 a, .v128 b], rest) =>
              let byteOf (n k : Nat) : Nat := (n / 2 ^ (8 * k)) % 256
              let res := (List.range 16).foldl (fun acc i =>
                let k := (lanes.getD i 0).toNat
                acc + (if k < 16 then byteOf a.toNat k
                       else byteOf b.toNat (k - 16)) * 2 ^ (8 * i)) 0
              .cont { st with stack := rest ++
                [.v128 (BitVec.ofNat 128 res)], pc := st.pc + 1 }
          | _ => .trap
      | .v128Swizzle =>
          match popN 2 st.stack with
          | some ([.v128 a, .v128 ix], rest) =>
              let byteOf (n k : Nat) : Nat := (n / 2 ^ (8 * k)) % 256
              let res := (List.range 16).foldl (fun acc i =>
                let k := byteOf ix.toNat i
                acc + (if k < 16 then byteOf a.toNat k else 0) * 2 ^ (8 * i)) 0
              .cont { st with stack := rest ++
                [.v128 (BitVec.ofNat 128 res)], pc := st.pc + 1 }
          | _ => .trap
      | .v128And =>
          match popN 2 st.stack with
          | some ([.v128 a, .v128 b], rest) =>
              .cont { st with stack := rest ++ [.v128 (a &&& b)], pc := st.pc + 1 }
          | _ => .trap
      | .v128Andnot =>
          match popN 2 st.stack with
          | some ([.v128 a, .v128 b], rest) =>
              .cont { st with stack := rest ++ [.v128 (a &&& ~~~b)], pc := st.pc + 1 }
          | _ => .trap
      | .v128Or =>
          match popN 2 st.stack with
          | some ([.v128 a, .v128 b], rest) =>
              .cont { st with stack := rest ++ [.v128 (a ||| b)], pc := st.pc + 1 }
          | _ => .trap
      | .v128Xor =>
          match popN 2 st.stack with
          | some ([.v128 a, .v128 b], rest) =>
              .cont { st with stack := rest ++ [.v128 (a ^^^ b)], pc := st.pc + 1 }
          | _ => .trap
      | .v128Not =>
          match popN 1 st.stack with
          | some ([.v128 a], rest) =>
              .cont { st with stack := rest ++ [.v128 (~~~a)], pc := st.pc + 1 }
          | _ => .trap
      | .v128Bitselect =>
          match popN 3 st.stack with
          | some ([.v128 a, .v128 b, .v128 c], rest) =>
              .cont { st with stack := rest ++
                [.v128 ((a &&& c) ||| (b &&& ~~~c))], pc := st.pc + 1 }
          | _ => .trap
      | .v128Add8 =>
          v128BinLanes st 8 16
            (fun a b i => (laneU 8 a i + laneU 8 b i) % 256)
      | .v128AddSat8s =>
          v128BinLanes st 8 16 (fun a b i =>
            ((max (-128 : Int) (min (127 : Int)
              (sLane 8 a i + sLane 8 b i)) % 256).toNat))
      | .v128AddSat8u =>
          v128BinLanes st 8 16
            (fun a b i => min 255 (laneU 8 a i + laneU 8 b i))
      | .v128Sub8 =>
          v128BinLanes st 8 16
            (fun a b i => (laneU 8 a i + 256 - laneU 8 b i) % 256)
      | .v128SubSat8s =>
          v128BinLanes st 8 16 (fun a b i =>
            ((max (-128 : Int) (min (127 : Int)
              (sLane 8 a i - sLane 8 b i)) % 256).toNat))
      | .v128SubSat8u =>
          v128BinLanes st 8 16
            (fun a b i => laneU 8 a i - laneU 8 b i)
      | .v128Add16 =>
          v128BinLanes st 16 8
            (fun a b i => (laneU 16 a i + laneU 16 b i) % 65536)
      | .v128AddSat16s =>
          v128BinLanes st 16 8 (fun a b i =>
            ((max (-32768 : Int) (min (32767 : Int)
              (sLane 16 a i + sLane 16 b i)) % 65536).toNat))
      | .v128AddSat16u =>
          v128BinLanes st 16 8
            (fun a b i => min 65535 (laneU 16 a i + laneU 16 b i))
      | .v128Sub16 =>
          v128BinLanes st 16 8
            (fun a b i => (laneU 16 a i + 65536 - laneU 16 b i) % 65536)
      | .v128SubSat16s =>
          v128BinLanes st 16 8 (fun a b i =>
            ((max (-32768 : Int) (min (32767 : Int)
              (sLane 16 a i - sLane 16 b i)) % 65536).toNat))
      | .v128SubSat16u =>
          v128BinLanes st 16 8
            (fun a b i => laneU 16 a i - laneU 16 b i)
      | .v128Mul16 =>
          v128BinLanes st 16 8
            (fun a b i => (laneU 16 a i * laneU 16 b i) % 65536)
      | .v128Add32 =>
          v128BinLanes st 32 4
            (fun a b i => (laneU 32 a i + laneU 32 b i) % 4294967296)
      | .v128Sub32 =>
          v128BinLanes st 32 4
            (fun a b i => (laneU 32 a i + 4294967296 - laneU 32 b i) % 4294967296)
      | .v128Mul32 =>
          v128BinLanes st 32 4
            (fun a b i => (laneU 32 a i * laneU 32 b i) % 4294967296)
      | .v128Dot16 =>
          v128BinLanes st 32 4 (fun a b j =>
            (((sLane 16 a (2 * j) * sLane 16 b (2 * j) +
              sLane 16 a (2 * j + 1) * sLane 16 b (2 * j + 1)) %
              4294967296).toNat))


/-- Fuel-bounded execution: `none` on trap or fuel exhaustion. -/
def evalWasmFuel (mod : AuditModule) : Nat → WState →
    Option (List WVal × List UInt8)
  | 0, _ => none
  | fuel + 1, st =>
      match wasmStep mod st with
      | .cont st' => evalWasmFuel mod fuel st'
      | .done vals => some (vals, st.mem)
      | .trap => none

/-- Fixed initial memory: zero pages with active data
    segments installed (fails if a segment is out of bounds). -/
def initialMem (mod : AuditModule) : Option (List UInt8) :=
  mod.dataSegs.foldl (fun acc seg =>
    match acc with
    | none => none
    | some mem =>
        if seg.1 + seg.2.length ≤ mem.length then
          some (WVal.writeLE mem seg.1 seg.2.length
            (WVal.readLE seg.2 0 seg.2.length))
        else none) (some (List.replicate (mod.memPages * 65536) 0))

/-- Call an exported function by name with typed arguments. -/
def evalWasmCall (mod : AuditModule) (name : String) (args : List WVal)
    (fuel : Nat) : Option (List WVal × List UInt8) :=
  match (mod.exports.find? (fun e => e.1 == name)).map Prod.snd with
  | none => none
  | some f =>
      match funcSig mod f, mod.funcBodies[f]? with
      | some (params, _), some _ =>
          if (args.map WVal.ty) = params then
            match initialMem mod with
            | some mem =>
                let locs := mod.funcLocals.getD f []
                let st : WState := ⟨f, 0, args ++ locs.map WVal.zeroOf,
                  [], [], [], mem, mod.globals⟩
                evalWasmFuel mod fuel st
            | none => none
          else none
      | _, _ => none

/-- Call a function by index (no export lookup). -/
def evalWasmCallIdx (mod : AuditModule) (f : Nat) (args : List WVal)
    (fuel : Nat) : Option (List WVal × List UInt8) :=
  match funcSig mod f, mod.funcBodies[f]? with
  | some (params, _), some _ =>
      if (args.map WVal.ty) = params then
        match initialMem mod with
        | some mem =>
            let locs := mod.funcLocals.getD f []
            let st : WState := ⟨f, 0, args ++ locs.map WVal.zeroOf,
              [], [], [], mem, mod.globals⟩
            evalWasmFuel mod fuel st
        | none => none
      else none
  | _, _ => none

/-! ## Concrete kernel module and audit theorems -/

/-- XOR key for the reversible kernel (sleb128 `[218,180,1]`). -/
def revKey : BitVec 32 := BitVec.ofInt 32 23130

/-- Hand-assembled bytes of the reversible-xor kernel module:
    type `(i32) -> (i32)`, one function exported as `"rev"`,
    one fixed memory page, body
    `local.get 0; i32.const 23130; i32.xor`. -/
def revWasmBytes : List UInt8 :=
  [0, 97, 115, 109, 1, 0, 0, 0,
   1, 6, 1, 0x60, 1, 0x7F, 1, 0x7F,
   3, 2, 1, 0,
   5, 3, 1, 0, 1,
   7, 7, 1, 3, 114, 101, 118, 0, 0,
   10, 11, 1, 9, 0, 0x20, 0, 0x41, 218, 180, 1, 0x73, 0x0B]

/-- The expected decoded form of `revWasmBytes`. -/
def revWasmMod : AuditModule :=
  ⟨[([.i32], [.i32])], [0], [[]],
   [[.localGet 0, .i32Const revKey, .i32Xor]],
   1, [], [("rev", 0)], []⟩

theorem decode_revWasmBytes :
    decodeAuditWasm (ofBytesList revWasmBytes) = some revWasmMod := by
  decide

set_option maxRecDepth 8192 in
/-- The reversible kernel computes xor with the key. -/
theorem eval_revWasm (x : BitVec 32) :
    (evalWasmCall revWasmMod "rev" [.i32 x] 10).map Prod.fst =
      some [.i32 (x ^^^ revKey)] := by
  rfl

/-- Concrete evaluation example. -/
theorem eval_revWasm_example :
    (evalWasmCall revWasmMod "rev" [.i32 7] 10).map Prod.fst =
      some [.i32 23133] := by
  decide +kernel

/-! ### Audit rejections: float, div/rem, memory.grow,
    mutable globals, imports. -/

theorem decode_rejects_f32_add :
    decodeInstr1 [] [0x92] = none := by decide

theorem decode_rejects_f32_const :
    decodeInstr1 [] [0x43, 0, 0, 0, 0] = none := by decide

theorem decode_rejects_i32_div_s :
    decodeInstr1 [] [0x6D] = none := by decide

theorem decode_rejects_i32_rem_u :
    decodeInstr1 [] [0x70] = none := by decide

theorem decode_rejects_i64_div_u :
    decodeInstr1 [] [0x80] = none := by decide

theorem decode_rejects_memory_grow :
    decodeInstr1 [] [0x40, 0x00] = none := by decide

theorem decode_rejects_global_set :
    decodeInstr1 [] [0x24, 0x00] = none := by decide

/-- A module with an (empty) import section is rejected. -/
theorem decode_rejects_import_section :
    decodeAuditWasm (ofBytesList
      [0, 97, 115, 109, 1, 0, 0, 0, 2, 1, 0]) = none := by decide

/-- A module with a mutable global is rejected. -/
theorem decode_rejects_mutable_global :
    decodeAuditWasm (ofBytesList
      [0, 97, 115, 109, 1, 0, 0, 0,
       6, 6, 1, 0x7F, 1, 0x41, 0, 0x0B]) = none := by decide

/-- A module whose type mentions f32 is rejected. -/
theorem decode_rejects_f32_valtype :
    decodeAuditWasm (ofBytesList
      [0, 97, 115, 109, 1, 0, 0, 0,
       1, 5, 1, 0x60, 1, 0x7D, 0]) = none := by decide

/-- A module with a start section is rejected. -/
theorem decode_rejects_start_section :
    decodeAuditWasm (ofBytesList
      [0, 97, 115, 109, 1, 0, 0, 0, 8, 1, 0]) = none := by decide

/-- Bad magic is rejected. -/
theorem decode_rejects_bad_magic :
    decodeAuditWasm (ofBytesList
      [0, 97, 115, 111, 1, 0, 0, 0]) = none := by decide

/-- Truncated sections are rejected. -/
theorem decode_rejects_truncated :
    decodeAuditWasm (ofBytesList
      [0, 97, 115, 109, 1, 0, 0, 0, 1, 6, 1, 0x60]) = none := by
  decide


/-! ### Regression tests for audit holes found in review -/

theorem ctz32_zero : WVal.ctz 32 0 = 32 := by decide

theorem ctz64_zero : WVal.ctz 64 0 = 64 := by decide

theorem ctz32_one : WVal.ctz 32 1 = 0 := by decide

theorem ctz32_eight : WVal.ctz 32 8 = 3 := by decide

/-- f64 blocktype (`0x7C` = -4) must not leak through as a
    type index even when many types are present. -/
theorem decodeBlocktype_rejects_f64 :
    decodeBlocktype (List.replicate 125 ([], [])) [0x7C] = none := by
  decide

/-- f32 blocktype (`0x7D` = -3) is rejected. -/
theorem decodeBlocktype_rejects_f32 :
    decodeBlocktype (List.replicate 125 ([], [])) [0x7D] = none := by
  decide

/-- funcref blocktype (`0x70` = -16) is rejected. -/
theorem decodeBlocktype_rejects_funcref :
    decodeBlocktype (List.replicate 125 ([], [])) [0x70] = none := by
  decide

/-- An over-wide i32.const encoding is rejected. -/
theorem decode_rejects_i32const_range :
    decodeInstr1 [] [0x41, 0x80, 0x80, 0x80, 0x80, 0x3F] = none := by
  decide


/-! ### v128 arithmetic decode tests -/

theorem decode_v128_addSat8s :
    decodeV128Instr [111] = some (.v128AddSat8s, []) := by decide

theorem decode_v128_add16 :
    decodeV128Instr [142, 1] = some (.v128Add16, []) := by decide

theorem decode_v128_dot16 :
    decodeV128Instr [186, 1] = some (.v128Dot16, []) := by decide


/-- `br_table` immediates are `vec(labelidx) default`: the
    last index is the default. -/
theorem decode_br_table :
    decodeInstr1 [] [0x0E, 2, 5, 7, 9] =
      some (.brTable [5, 7] 9, []) := by
  decide

theorem decode_br_table_empty :
    decodeInstr1 [] [0x0E, 0, 9] = some (.brTable [] 9, []) := by
  decide

/-- Evaluate an audit function by index (the plan's
    `evalWasm` entry point). -/
def evalWasm (mod : AuditModule) (f : Nat) (args : List WVal)
    (fuel : Nat) : Option (List WVal × List UInt8) :=
  evalWasmCallIdx mod f args fuel


/-- A branch to the implicit function-level label
    (depth 0 at body top level) is rejected at decode:
    the audit machine has no function label. -/
theorem decode_rejects_br_function_label :
    decodeInstrs [] [0x0C, 0, 0x0B] = none := by
  decide

theorem decode_accepts_br_block :
    decodeInstrs [] [0x02, 0x40, 0x0C, 0, 0x0B, 0x0B] =
      some ([.block [] [], .br 0, .end_], []) := by
  decide

end WrelaSpec
