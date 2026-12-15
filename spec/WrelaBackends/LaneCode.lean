/- Match whole register intervals in one instruction sequence. Nested
   bodies are separate sequences. Concatenation across arms is forbidden. -/
import WrelaBackends.WordRegion

namespace WrelaBackends.WordCode
open WrelaIR

def shaderCode (load : Nat → WgslExpr → WgslExpr) : Nat → List WordOp → List WgslStmt
  | _, [] => []
  | i, op :: ops => bindShader load op i :: shaderCode load (i+1) ops

def wasmCode (base state axis : Nat) : Nat → List WordOp → List WasmInstrV2
  | _, [] => []
  | i, op :: ops => bindWasm base state axis false op i ++ wasmCode base state axis (i+1) ops

namespace Interval

variable {α : Type}

def starts (eq : α → α → Bool) : List α → List α → Bool
  | [], _ => true
  | _ :: _, [] => false
  | a :: xs, b :: ys => eq a b && starts eq xs ys

def localMatch (eq : α → α → Bool) (needle : List α) : List α → Bool
  | [] => false
  | x :: xs => starts eq needle (x :: xs) || localMatch eq needle xs

def occurs (eq : α → α → Bool) (children : α → List (List α)) (needle : List α) :
    Nat → List α → Bool
  | 0, _ => false
  | n+1, xs => localMatch eq needle xs ||
      xs.any (fun op => (children op).any (occurs eq children needle n))

def wasmBodies : WasmInstrV2 → List (List WasmInstrV2)
  | .block body | .loop body => [body]
  | .ifElse yes no => [yes,no]
  | _ => []

def wgslBodies : WgslStmt → List (List WgslStmt)
  | .block body | .forRange _ _ _ body => [body]
  | .ifStmt _ yes no => [yes,no]
  | _ => []

/-- Match only the constructors needed by the local selection block. -/
def sameWasm : WasmInstrV2 → WasmInstrV2 → Bool
  | .i32Const x, .i32Const y => x == y
  | .localSet x, .localSet y | .localGet x, .localGet y => x == y
  | .i32GtS, .i32GtS | .i32Eq, .i32Eq | .i32LtU, .i32LtU
  | .i32And, .i32And | .i32Or, .i32Or | .select, .select => true
  | _, _ => false

def sameShader : WgslStmt → WgslStmt → Bool
  | .letBind x .u32 a, .letBind y .u32 b => x == y && decide (a = b)
  | _, _ => false

def check (wasm : WasmModV2) (shader : WgslModule) (pass : Nat)
    (ops : Array WordOp) (b : LaneBlock) : Bool :=
  match b.op with
  | .parTopK .. =>
    let body := (ops.extract b.start (b.start+b.count)).toList
    let w := wasmCode 0 0 0 b.start body
    let g := shaderCode stateWord b.start body
    b.count > 0 && b.start+b.count+2 ≤ wasm.locals.length+1 &&
      occurs sameWasm wasmBodies w 64 wasm.body &&
      shader.entries[pass]?.any (fun e =>
        e.name == s!"pass_{pass}" && occurs sameShader wgslBodies g 64 e.body)
  | _ => true

def region (wasm : WasmModV2) (shader : WgslModule) (r : WordRegion × Nat) :=
  if r.1.blocks.isEmpty then true
  else r.1.blocks.all (check wasm shader r.2 r.1.ops.toArray)

def verified (wasm : WasmModV2) (shader : WgslModule) (rs : List WordRegion) :=
  rs.zipIdx.all (region wasm shader)

end Interval
end WrelaBackends.WordCode
