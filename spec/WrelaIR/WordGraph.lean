/- Register ownership, lexical scope, storage and bounded fold construction. -/
import WrelaIR.ParLower

namespace WrelaIR
open WrelaLang WrelaCore

/-- Straight-line operations on one lane of a dense 32-bit column. Each
    operand is an earlier register. Comparisons return canonical 0/1. -/
inductive WordBin where
  | add | sub | mul | band | bor | bxor | shl | shr | eq | ne | lt | le | gt | ge
  deriving DecidableEq, BEq, Repr

structure PortAddress where
  input : Bool
  off : Nat
  absolute : Nat
  deriving BEq, DecidableEq, Repr

inductive WordOp where
  | port (addr : PortAddress) (index : Nat)
  | literal (value : Nat)
  | lane
  | carry (start count : Nat) (stopNegative : Bool)
  | ordinal
  | finish (acc next : Nat)
  | axis (dim : Nat)
  | gather (off index : Nat)
  | load (off : Nat)
  | binary (op : WordBin) (signed : Bool) (a b : Nat)
  | choose (cond yes no : Nat)
  deriving DecidableEq, BEq, Repr

structure HeldColumn where
  slot : HoldSlotDesc
  src : Nat
  dst : Nat
  period : Nat

/-- Indexed stores are committed only after all operands have been
    evaluated. A serial traversal owns all aliases in iteration order. -/
structure Effect where
  ports : List (PortAddress × Nat × Nat) := []
  stream : Option (Nat × Nat × Nat × Nat) := none
  stores : List (Nat × Nat × Nat) := []
  guardReg : Option Nat := none
  serial : Bool := false
  pairs : Bool := false

structure WordRegion where
  name : String
  span : Span
  card : Nat
  period : Nat
  ops : List WordOp
  writes : List (Nat × Nat)
  requested : Nat
  edges : Nat := 0
  holds : List HeldColumn := []
  axes : Nat := 0
  copyBack : Bool := false
  effect : Effect := {}
  topology : Option Topology := none

def WordRegion.width (r : WordRegion) : Nat :=
  r.topology.elim 1 (fun t => 2 * t.radius + 1)

namespace WordRegion

/-- Local value numbering. All loads denote the immutable entering version.
    A current read after a write resolves to the new register instead. -/
def intern (ops : List WordOp) (op : WordOp) : List WordOp × Nat :=
  let i := ops.findIdx (fun x => decide (x = op))
  if ops[i]? = some op then (ops,i) else (ops ++ [op],ops.length)

theorem intern_resolves (ops : List WordOp) (op : WordOp) :
    (intern ops op).1[(intern ops op).2]? = some op ∧
    ∀ i < ops.length, (intern ops op).1[i]? = ops[i]? := by
  dsimp only [intern]
  split
  · exact ⟨by assumption, fun _ _ => rfl⟩
  · exact ⟨by simp, fun i hi => List.getElem?_append_left hi⟩

def operands : WordOp → List Nat
  | .binary _ _ a b => [a,b]
  | .choose c a b => [c,a,b]
  | .carry init _ _ => [init]
  | .ordinal => []
  | .finish a n => [a,n]
  | .gather _ index | .port _ index => [index]
  | .load _ | .literal _ | .lane | .axis _ => []

/-- Lexical dominance matters as well as register order. The value
    yielded by a fold is the only local that escapes its body. -/
def wellScoped (r : WordRegion) : Bool := Id.run do
  let mut live : List Nat := []
  let mut stack : List (Nat × List Nat) := []
  let mut published := r.effect.stream.isNone
  for (op,i) in r.ops.zipIdx do
    unless (operands op).all live.contains do return false
    match op with
    | .carry _ count _ =>
      unless count > 0 && count ≤ 4096 && r.ops[i+1]? == some .ordinal do return false
      stack := (i,live) :: stack
    | .ordinal =>
      let some (j,_) := stack.head? | return false
      if j+1 != i then return false
    | .finish acc _ =>
      let (j,outer) :: rest := stack | return false
      if j != acc then return false
      if let some (owner,_,k,v) := r.effect.stream then
        if owner == acc then published := live.contains k && live.contains v
      live := outer
      stack := rest
    | .axis d => if d ≥ r.axes then return false
    | _ => pure ()
    live := i :: live
  return stack.isEmpty && published && r.writes.all (fun (_,i) => live.contains i) &&
    r.effect.ports.all (fun (_,i,v) => live.contains i && live.contains v) &&
    r.effect.stores.all (fun (_,i,v) => live.contains i && live.contains v) &&
    r.effect.guardReg.all live.contains

structure Graph where
  structured : Bool := false
  halves : List Nat := []
  effect : Effect := {}
  holds : List HeldColumn := []
  ops : List WordOp := []
  writes : List (Nat × Nat) := []
  requested : Nat := 0

abbrev Build := StateT Graph (Except Diag)
def emit (op : WordOp) : Build Nat := do
  let g ← get
  let (ops, i) := if g.structured then (g.ops ++ [op], g.ops.length) else intern g.ops op
  set { g with ops, requested := g.requested + 1 }
  return i

def unsupported {α} (sp : Span) (reason : String) : Build α :=
  throw {code := "E9110", span := sp, message := reason}

structure Env where
  p : ParProg
  dom : String
  card : Nat
  lane : String
  indices : List (String × Nat) := []
  endpoints : List (String × Nat) := []
  locals : List (String × Nat) := []
  prev : Bool := false
  path : String := ""
  component : String := ""

def Env.child (env : Env) (tag : String) : Env :=
  {env with path := holdPathChild env.path tag}

def clockPeriod (p : ParProg) (sp : Span) : ClockId → CheckM Nat
  | .always => .ok 1
  | .clk name =>
    match p.prog.env.findClock name with
    | some .rate1x => .ok 1
    | some .rate4x => .ok 4
    | some .rate16x => .ok 16
    | some .rate64x => .ok 64
    | _ => CheckM.fail "E9110" sp s!"Unsupported event or delayed clock {name}"


def word (t : DeclTy) : Bool := t == .i32 || t == .u32

def address (env : Env) (sp : Span) (name : String) (ty : DeclTy) : Build Nat := do
  let some info := env.p.prog.env.findField name | unsupported sp s!"Missing field {name}"
  let some col := env.p.layout.findCol ("field." ++ name) | unsupported sp s!"Missing storage for {name}"
  unless word ty && info.ty == ty && info.dom == env.dom && col.seg == .state &&
      col.elemTy == ty && col.card == env.card && col.elemBytes == 4 && col.off ≥ 4 &&
      col.off % 4 == 0 && col.off + 4 * env.card ≤ env.p.layout.memLayout.stateBytes do
    unsupported sp s!"Expected aligned dense word field {name} on {env.dom}"
  return col.off

def read (off : Nat) (prev : Bool) : Build Nat := do
  unless prev do
    if let some i := (← get).writes.lookup off then return i
  emit (.load off)

def binary (op : WordBin) (a b : Nat) (signed := false) := emit (.binary op signed a b)

def literal (v : Nat) := emit (.literal v)

def sign16 (reg : Nat) : Build Nat := do
  let n ← literal 16
  binary .shr (← binary .shl reg n) n true

def sat16 (reg : Nat) : Build Nat := do
  let lo ← literal 4294934528
  let hi ← literal 32767
  let bounded ← emit (.choose (← binary .lt reg lo true) lo reg)
  emit (.choose (← binary .gt reg hi true) hi bounded)

def storage (p : ParProg) (sp : Span) (name : String) (bytes card : Nat) : Build Nat := do
  let some col := p.layout.findCol name | unsupported sp s!"No such column {name}"
  unless col.seg == .state && col.elemBytes == bytes && col.card == card &&
      col.off ≥ 4 && col.off % 4 == 0 && col.off + bytes * card ≤ p.layout.memLayout.stateBytes do
    unsupported sp s!"Invalid storage for {name}"
  return col.off

def packedAddress (env : Env) (sp : Span) (name index : String) (ty : DeclTy) : Build Nat := do
  unless index == env.lane && (env.locals.lookup index).isNone && env.indices.isEmpty &&
      ((ty == .vec3 .fix16 && ["x","y","z"].contains env.component) || ty == .fix16) do
    unsupported sp "Expected a same-lane fix16 scalar or vector component"
  storage env.p sp (if ty == .fix16 then name else name ++ "." ++ env.component) 2 env.card

private def halfIndex : Build (Nat × Nat) := do
  let lane ← emit .lane
  let oneSlot ← literal 1
  let idx ← binary .shr lane oneSlot
  let shift ← binary .shl (← binary .band lane oneSlot) (← literal 4)
  return (idx,shift)

def readHalf (off : Nat) (prev : Bool) : Build Nat := do
  unless prev do
    if let some i := (← get).writes.lookup off then return i
  let (idx,shift) ← halfIndex
  sign16 (← binary .shr (← emit (.gather off idx)) shift)

def finishHalves : Build Unit := do
  let g ← get
  if g.halves.isEmpty then return
  let (idx,shift) ← halfIndex
  let mask ← binary .shl (← literal 65535) shift
  let keep ← binary .bxor mask (← literal 4294967295)
  let mut stores := []
  for (off,v) in g.writes do
    if g.halves.contains off then
      let before ← emit (.gather off idx)
      let bits ← binary .band mask (← binary .shl v shift)
      let after ← binary .bor bits (← binary .band before keep)
      stores := (off,idx,after) :: stores
  modify fun graph => {graph with
    writes := g.writes.filter (fun w => !g.halves.contains w.1)
    effect := {g.effect with pairs := true, stores := stores ++ g.effect.stores}}


/-- A structured fold owns its accumulator and ordinal. A completed fold
    exposes only its result. Never hoist a load across an iteration. -/
private def fresh (op : WordOp) : Build Nat := do
  let g ← get
  set {g with ops := g.ops ++ [op], requested := g.requested + 1, structured := true}
  return g.ops.length

def repeatWord (start count : Nat) (stopNegative : Bool)
    (body : Nat → Nat → Build Nat) : Build Nat := do
  let acc ← fresh (.carry start count stopNegative)
  let i ← fresh .ordinal
  let next ← body acc i
  fresh (.finish acc next)

def litI (v : Int) := literal (v % 4294967296).toNat
def neg (a : Nat) : Build Nat := do binary .sub (← literal 0) a

end WordRegion
end WrelaIR
