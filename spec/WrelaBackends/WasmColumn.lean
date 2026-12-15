/- Exact lowering of one same-index column shear. Local one is a byte
   displacement shared by the vector loop and its bounded scalar tail. -/
import WrelaBackends.WasmCodec

namespace WrelaBackends.WasmColumn
open WrelaLang WrelaCore WrelaIR

structure Kernel where
  dst : Nat
  src : Nat
  op : ShearOp

structure Within (l : MemoryLayout) (k : Kernel) (n : Nat) : Prop where
  cap : n ≤ 4096
  dst : k.dst+n*4 ≤ l.stateBytes
  src : k.src+n*4 ≤ l.stateBytes
  apart : k.src+n*4 ≤ k.dst ∨ k.dst+n*4 ≤ k.src

inductive Width where
  | one
  | four

def Width.words : Width → Nat
  | .one => 1
  | .four => 4

def Kernel.body (k : Kernel) (w : Width) (endIndex : Nat) : List WasmInstrV2 :=
  let load := match w with | .one => WasmInstrV2.i32Load 2 | .four => WasmInstrV2.v128Load 2
  let op := match w with | .one => wasmShearScalOp k.op | .four => wasmShearSimdOp k.op
  let store := match w with | .one => WasmInstrV2.i32Store 2 | .four => WasmInstrV2.v128Store 2
  [.localGet 1, .localGet 1, load k.dst, .localGet 1, load k.src, op, store k.dst,
    .localGet 1, .i32Const (Int.ofNat (w.words * 4)), .i32Add, .localTee 1, .i32Const (Int.ofNat (endIndex * 4)),
    .i32LtU, .brIf 0]

def Kernel.segment (k : Kernel) (w : Width) (start count : Nat) : List WasmInstrV2 :=
  if count == 0 then [] else [.loop (k.body w (start + count*w.words))]

def Kernel.emit (k : Kernel) (n : Nat) : List WasmInstrV2 :=
  [.i32Const 0, .localSet 1] ++ k.segment .four 0 (n/4) ++ k.segment .one (n/4*4) (n%4)

end WrelaBackends.WasmColumn
