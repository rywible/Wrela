/- Zero-float multi-function WebAssembly binary encoder for modular
   multi-pass Wrela observation films (i32 + native i64 only). -/
namespace WrelaBackends.WasmMulti

inductive ValTy where
  | i32
  | i64
  deriving DecidableEq, Repr

inductive BlockTy where
  | empty
  | val (t : ValTy)
  deriving DecidableEq, Repr

inductive Op where
  | nop
  | block (bt : BlockTy) (body : List Op)
  | loop (bt : BlockTy) (body : List Op)
  | ifElse (bt : BlockTy) (thn els : List Op)
  | br (depth : Nat)
  | brIf (depth : Nat)
  | ret
  | call (fnIdx : Nat)
  | drop
  | select
  | localGet (idx : Nat)
  | localSet (idx : Nat)
  | localTee (idx : Nat)
  | globalGet (idx : Nat)
  | globalSet (idx : Nat)
  | i32Load (align offset : Nat)
  | i64Load (align offset : Nat)
  | i32Store (align offset : Nat)
  | i64Store (align offset : Nat)
  | i32Const (v : Int)
  | i64Const (v : Int)
  | i32Eqz | i32Eq | i32Ne
  | i32LtS | i32LtU | i32GtS | i32GtU | i32LeS | i32LeU | i32GeS | i32GeU
  | i64Eqz | i64Eq | i64Ne
  | i64LtS | i64LtU | i64GtS | i64GtU | i64LeS | i64LeU | i64GeS | i64GeU
  | i32Add | i32Sub | i32Mul | i32DivS | i32DivU | i32RemS | i32RemU
  | i32And | i32Or | i32Xor | i32Shl | i32ShrS | i32ShrU
  | i64Add | i64Sub | i64Mul | i64DivS | i64DivU | i64RemS | i64RemU
  | i64And | i64Or | i64Xor | i64Shl | i64ShrS | i64ShrU
  | i32WrapI64 | i64ExtendI32S | i64ExtendI32U
  | memoryGrow
  deriving Repr

structure FuncSig where
  params : List ValTy
  results : List ValTy
  deriving DecidableEq, Repr

structure FuncDef where
  sig : FuncSig
  locals : List ValTy
  body : List Op
  deriving Repr

structure GlobalDef where
  ty : ValTy
  mutable : Bool
  init : Int
  deriving Repr

structure ModuleDef where
  memPages : Nat
  globals : List GlobalDef
  funcs : List FuncDef
  exports : List (String × Nat)
  deriving Repr

private def encUlebAux : Nat → Nat → List UInt8
  | 0, n => [UInt8.ofNat (n &&& 0x7f)]
  | f + 1, n =>
      let b := n &&& 0x7f
      let rest := n >>> 7
      if rest == 0 then [UInt8.ofNat b]
      else UInt8.ofNat (b ||| 0x80) :: encUlebAux f rest

def encUleb (n : Nat) : List UInt8 :=
  encUlebAux 10 n

private def encSlebAux : Nat → Int → List UInt8
  | 0, v => [UInt8.ofNat (Int.toNat (Int.emod v 128))]
  | f + 1, v =>
      let byte := Int.toNat (Int.emod v 128)
      let next := Int.ediv (v - (byte : Int)) 128
      let signBit := (byte &&& 0x40) != 0
      if (next == 0 && !signBit) || (next == -1 && signBit) then
        [UInt8.ofNat byte]
      else
        UInt8.ofNat (byte ||| 0x80) :: encSlebAux f next

def encSleb32 (v : Int) : List UInt8 :=
  let m := Int.emod v 4294967296
  let s := if m ≥ 2147483648 then m - 4294967296 else m
  encSlebAux 5 s

def encSleb64 (v : Int) : List UInt8 :=
  let m := Int.emod v 18446744073709551616
  let s := if m ≥ 9223372036854775808 then m - 18446744073709551616 else m
  encSlebAux 10 s

private def encValTy : ValTy → UInt8
  | .i32 => 0x7f
  | .i64 => 0x7e

private def encBlockTy : BlockTy → UInt8
  | .empty => 0x40
  | .val t => encValTy t

private def encStr (s : String) : List UInt8 :=
  let bs := s.toUTF8.toList
  encUleb bs.length ++ bs

private def encSection (id : UInt8) (payload : List UInt8) : List UInt8 :=
  id :: encUleb payload.length ++ payload

private def encOpFuel : Nat → Op → List UInt8
  | 0, _ => [0x00]
  | f + 1, op =>
    match op with
    | .nop => [0x01]
    | .block bt body =>
        [0x02, encBlockTy bt] ++ (body.flatMap (encOpFuel f)) ++ [0x0b]
    | .loop bt body =>
        [0x03, encBlockTy bt] ++ (body.flatMap (encOpFuel f)) ++ [0x0b]
    | .ifElse bt thn els =>
        let th := thn.flatMap (encOpFuel f)
        if els.isEmpty then [0x04, encBlockTy bt] ++ th ++ [0x0b]
        else [0x04, encBlockTy bt] ++ th ++ [0x05] ++ (els.flatMap (encOpFuel f)) ++ [0x0b]
    | .br d => 0x0c :: encUleb d
    | .brIf d => 0x0d :: encUleb d
    | .ret => [0x0f]
    | .call idx => 0x10 :: encUleb idx
    | .drop => [0x1a]
    | .select => [0x1b]
    | .localGet i => 0x20 :: encUleb i
    | .localSet i => 0x21 :: encUleb i
    | .localTee i => 0x22 :: encUleb i
    | .globalGet i => 0x23 :: encUleb i
    | .globalSet i => 0x24 :: encUleb i
    | .i32Load a o => 0x28 :: (encUleb a ++ encUleb o)
    | .i64Load a o => 0x29 :: (encUleb a ++ encUleb o)
    | .i32Store a o => 0x36 :: (encUleb a ++ encUleb o)
    | .i64Store a o => 0x37 :: (encUleb a ++ encUleb o)
    | .i32Const v => 0x41 :: encSleb32 v
    | .i64Const v => 0x42 :: encSleb64 v
    | .i32Eqz => [0x45] | .i32Eq => [0x46] | .i32Ne => [0x47]
    | .i32LtS => [0x48] | .i32LtU => [0x49] | .i32GtS => [0x4a] | .i32GtU => [0x4b]
    | .i32LeS => [0x4c] | .i32LeU => [0x4d] | .i32GeS => [0x4e] | .i32GeU => [0x4f]
    | .i64Eqz => [0x50] | .i64Eq => [0x51] | .i64Ne => [0x52]
    | .i64LtS => [0x53] | .i64LtU => [0x54] | .i64GtS => [0x55] | .i64GtU => [0x56]
    | .i64LeS => [0x57] | .i64LeU => [0x58] | .i64GeS => [0x59] | .i64GeU => [0x5a]
    | .i32Add => [0x6a] | .i32Sub => [0x6b] | .i32Mul => [0x6c]
    | .i32DivS => [0x6d] | .i32DivU => [0x6e] | .i32RemS => [0x6f] | .i32RemU => [0x70]
    | .i32And => [0x71] | .i32Or => [0x72] | .i32Xor => [0x73]
    | .i32Shl => [0x74] | .i32ShrS => [0x75] | .i32ShrU => [0x76]
    | .i64Add => [0x7c] | .i64Sub => [0x7d] | .i64Mul => [0x7e]
    | .i64DivS => [0x7f] | .i64DivU => [0x80] | .i64RemS => [0x81] | .i64RemU => [0x82]
    | .i64And => [0x83] | .i64Or => [0x84] | .i64Xor => [0x85]
    | .i64Shl => [0x86] | .i64ShrS => [0x87] | .i64ShrU => [0x88]
    | .i32WrapI64 => [0xa7] | .i64ExtendI32S => [0xac] | .i64ExtendI32U => [0xad]
    | .memoryGrow => [0x40, 0x00]

private def rleLocals : List ValTy → List (Nat × ValTy)
  | [] => []
  | t :: rest =>
      match rleLocals rest with
      | (n, t') :: tail => if t == t' then (n + 1, t) :: tail else (1, t) :: (n, t') :: tail
      | [] => [(1, t)]

private def encFuncBody (f : FuncDef) : List UInt8 :=
  let runs := rleLocals f.locals
  let locBytes := encUleb runs.length ++ runs.flatMap fun (n, t) => encUleb n ++ [encValTy t]
  let codeBytes := f.body.flatMap (encOpFuel 256) ++ [0x0b]
  let full := locBytes ++ codeBytes
  encUleb full.length ++ full

private def dedupSigs (funcs : List FuncDef) : List FuncSig × List Nat :=
  let rec go (fs : List FuncDef) (sigs : List FuncSig) (idxs : List Nat) : List FuncSig × List Nat :=
    match fs with
    | [] => (sigs, idxs.reverse)
    | fn :: rest =>
        match sigs.findIdx? (· == fn.sig) with
        | some i => go rest sigs (i :: idxs)
        | none => go rest (sigs ++ [fn.sig]) (sigs.length :: idxs)
  go funcs [] []

/-- Encode a pure-integer multi-function WebAssembly 1.0 binary (`ByteArray`). -/
def encodeModule (m : ModuleDef) : ByteArray :=
  let header : List UInt8 := [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]
  let (sigs, fnTypeIdxs) := dedupSigs m.funcs
  let typePayload := encUleb sigs.length ++ sigs.flatMap fun s =>
    [0x60] ++ encUleb s.params.length ++ s.params.map encValTy ++
    encUleb s.results.length ++ s.results.map encValTy
  let funcPayload := encUleb fnTypeIdxs.length ++ fnTypeIdxs.flatMap encUleb
  let memPayload := encUleb 1 ++ [0x00] ++ encUleb m.memPages
  let globPayload := encUleb m.globals.length ++ m.globals.flatMap fun g =>
    let initOp := match g.ty with
      | .i32 => 0x41 :: encSleb32 g.init ++ [0x0b]
      | .i64 => 0x42 :: encSleb64 g.init ++ [0x0b]
    [encValTy g.ty, if g.mutable then 0x01 else 0x00] ++ initOp
  let expEntries : List (List UInt8) :=
    (encStr "memory" ++ [0x02, 0x00]) ::
    m.exports.map fun (nm, idx) => encStr nm ++ [0x00] ++ encUleb idx
  let expPayload := encUleb expEntries.length ++ expEntries.flatten
  let codePayload := encUleb m.funcs.length ++ m.funcs.flatMap encFuncBody
  let all :=
    header ++
    encSection 1 typePayload ++
    encSection 3 funcPayload ++
    encSection 5 memPayload ++
    (if m.globals.isEmpty then [] else encSection 6 globPayload) ++
    encSection 7 expPayload ++
    encSection 10 codePayload
  ByteArray.mk all.toArray

end WrelaBackends.WasmMulti
