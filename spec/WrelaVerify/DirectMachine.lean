/- Executable unsigned fragment of the canonical WGSL AST. This interpreter
   takes only decoded instructions, the state binding and invocation IDs.
   A missing binding, unsupported expression or out-of-range access fails. -/
import WrelaBackends.DirectWgsl

namespace WrelaVerify.Shader
open WrelaBackends

abbrev Word := BitVec 32
abbrev Heap := Word → Option Word
abbrev Locals := String → Option Word

def cell (i : Word) := WrelaCore.MemLens.u32Lens .state (i.toNat * 4)
def view (m : WrelaCore.Mem) : Heap := fun i => (cell i).read m

def store (m : Heap) (i v : Word) : Option Heap := do
  let _ ← m i
  return fun j => if j == i then some v else m j

def compareWords (x y : Word) : WgslBinOp → Option Bool
  | .eq => some (x == y)
  | .ne => some (x != y)
  | .lt => some (decide (x < y))
  | .le => some (decide (x ≤ y))
  | .ge => some (decide (x ≥ y))
  | .gt => some (decide (x > y))
  | _ => none

def compareSigned (x y : Word) : WgslBinOp → Option Bool
  | .eq => some (x == y)
  | .ne => some (x != y)
  | .lt => some (decide (x.toInt < y.toInt))
  | .le => some (decide (x.toInt ≤ y.toInt))
  | .ge => some (decide (x.toInt ≥ y.toInt))
  | .gt => some (decide (x.toInt > y.toInt))
  | _ => none

def eval (id : Word) (m : Heap) (env : Locals) : WgslExpr → Option Word
  | .litU32 n => if n < 2^32 then some (BitVec.ofNat 32 n) else none
  | .var v => env v
  | .builtin .gidX => some id
  -- One-dimensional dispatch with 256 invocations per workgroup.
  | .builtin .widX => some (BitVec.ofNat 32 (id.toNat / 256))
  | .builtin .lidX => some (BitVec.ofNat 32 (id.toNat % 256))
  | .index "seg_state" addr => (eval id m env addr).bind m
  | .binop op a b => do
    let x ← eval id m env a
    let y ← eval id m env b
    match op with
    | .add => some (x + y)
    | .sub => some (x - y)
    | .mul => some (x * y)
    | .udiv => if y == 0 then none else some (x / y)
    | .bitAnd => some (x &&& y)
    | .bitOr => some (x ||| y)
    | .bitXor => some (x ^^^ y)
    | .shl => some (x <<< (y.toNat % 32))
    | .shr => some (x >>> (y.toNat % 32))
    | _ => none
  | .unop .bitcastU32 (.binop .shr (.unop .bitcastI32 a) b) => do
    let x ← eval id m env a
    let y ← eval id m env b
    return x.sshiftRight (y.toNat % 32)
  | .select f t (.binop cmp (.unop .bitcastI32 a) (.unop .bitcastI32 b)) => do
    let no ← eval id m env f
    let yes ← eval id m env t
    let cond ← compareSigned (← eval id m env a) (← eval id m env b) cmp
    return if cond then yes else no
  | .select f t (.binop cmp a b) => do
    -- WGSL select evaluates both candidates, even for a masked load.
    let no ← eval id m env f
    let yes ← eval id m env t
    let cond ← compareWords (← eval id m env a) (← eval id m env b) cmp
    return if cond then yes else no
  | _ => none

def test (id : Word) (m : Heap) (env : Locals) : WgslExpr → Option Bool
  | .binop cmp a b => do
    let x ← eval id m env a
    let y ← eval id m env b
    compareWords x y cmp
  | _ => none

def extend (env : Locals) (name : String) (v : Word) : Locals :=
  fun s => if s == name then some v else env s

mutual
def step (id : Word) : WgslStmt → Locals → Heap → Option (Locals × Heap)
  | .letBind x .u32 e, env, m => do
    let v ← eval id m env e
    return (extend env x v, m)
  | .assignIndex "seg_state" addr e, env, m => do
    let i ← eval id m env addr
    let v ← eval id m env e
    return (env, ← store m i v)
  | .ifStmt cond yes no, env, m => do
    let c ← test id m env cond
    let next ← if c then exec id yes env m else exec id no env m
    return (env, next)
  | _, _, _ => none
termination_by structural s => s

def exec (id : Word) : List WgslStmt → Locals → Heap → Option Heap
  | [], _, m => some m
  | s :: ss, env, m => do
    let (env',next) ← step id s env m
    exec id ss env' next
termination_by structural ss => ss
end

def invoke (body : List WgslStmt) (m : Heap) (lane : Word) : Option Heap :=
  exec lane body (fun _ => none) m

def execute : List WgslEntryPoint → List (List Word) → Heap → Option Heap
  | [], [], m => some m
  | e :: es, ids :: rest, m => do
    let next ← ids.foldlM (invoke e.body) m
    execute es rest next
  | _, _, _ => none

end WrelaVerify.Shader
