/- Register ownership, lexical scope, storage and bounded fold construction. -/
import WrelaIR.ParLower

namespace WrelaIR
open WrelaLang WrelaCore

/-- Straight-line operations on one lane of a dense 32-bit column. Each
    operand is an earlier register. Comparisons return canonical 0/1. -/
inductive WordBin where
  | add | sub | mul
  /-- Unsigned quotient with divisor 1 on zero. Both emitters guard before
      dividing. Source division separately maps a zero divisor to zero. -/
  | udiv
  | band | bor | bxor | shl | shr | eq | ne | lt | le | gt | ge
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

/-- A ParIR kernel on registers local to one invocation. The endpoints
    are word indices in the enclosing graph, never shared owner addresses. -/
structure LaneBlock where
  op : ParStmt
  path : String
  start : Nat
  count : Nat
  inputs : List Nat
  outputs : List Nat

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
  startTick : Nat := 0
  blocks : List LaneBlock := []

/-- An inclusive delay gates the whole region, including indexed and I/O
    stores. Periodic clocks have no delay. The entering tick owns the gate. -/
def WordRegion.fires (r : WordRegion) (tick : Nat) : Bool :=
  tick ≥ r.startTick && tick % r.period == 0

def WordRegion.always (r : WordRegion) : Bool := r.startTick == 0 && r.period == 1

def WordRegion.validClock (r : WordRegion) : Bool :=
  if r.startTick == 0 then [1,4,16,64].contains r.period
  else r.period == 1 && r.startTick < 4294967296

def WordRegion.width (r : WordRegion) : Nat :=
  r.topology.elim 1 (fun t => 2 * t.radius + 1)

namespace WordRegion

/-- Local value numbering. All loads denote the immutable entering version.
    A current read after a write resolves to the new register instead. -/
def reuseAt (ops : List WordOp) (op : WordOp) (i : Nat) : List WordOp × Nat :=
  if ops[i]? = some op then (ops,i) else (ops ++ [op],ops.length)

def intern (ops : List WordOp) (op : WordOp) : List WordOp × Nat :=
  reuseAt ops op (ops.findIdx (fun x => decide (x = op)))

theorem intern_resolves (ops : List WordOp) (op : WordOp) :
    (intern ops op).1[(intern ops op).2]? = some op ∧
    ∀ i < ops.length, (intern ops op).1[i]? = ops[i]? := by
  dsimp only [intern,reuseAt]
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
  let ops := r.ops.toArray
  let n := ops.size
  let mut live : Array Bool := Array.replicate n false
  let mut stack : List (Nat × Array Nat) := []
  let mut published := r.effect.stream.isNone
  let isLive (arr : Array Bool) (k : Nat) : Bool := k < n && arr[k]!
  for i in [:n] do
    let some op := ops[i]? | return false
    unless (operands op).all (isLive live) do return false
    match op with
    | .carry _ count _ =>
      unless count > 0 && count ≤ 4096 && ops[i+1]? == some .ordinal do return false
      stack := (i, #[]) :: stack
    | .ordinal =>
      let some (j,_) := stack.head? | return false
      if j+1 != i then return false
    | .finish acc _ =>
      let (j, inner) :: rest := stack | return false
      if j != acc then return false
      if let some (owner,_,k,v) := r.effect.stream then
        if owner == acc then published := isLive live k && isLive live v
      for k in inner do
        live := live.set! k false
      stack := rest
    | .axis d => if d ≥ r.axes then return false
    | _ => pure ()
    live := live.set! i true
    if let (j, inner) :: rest := stack then
      stack := (j, inner.push i) :: rest
  return stack.isEmpty && published && r.writes.all (fun (_,i) => isLive live i) &&
    r.effect.ports.all (fun (_,i,v) => isLive live i && isLive live v) &&
    r.effect.stores.all (fun (_,i,v) => isLive live i && isLive live v) &&
    r.effect.guardReg.all (isLive live)

structure Graph where
  blocksRev : List LaneBlock := []
  packets : List (Nat × Array Nat) := []
  -- Columns read using an index owned by another iteration.
  sharedReads : List (Nat × Span) := []
  -- Value numbering stops at the first fold. Accumulate subsequent
  -- operations in reverse, with a cached next register index.
  nextFresh : Option Nat := none
  suffixRev : List WordOp := []
  halves : List Nat := []
  effect : Effect := {}
  holds : List HeldColumn := []
  interned : List WordOp := []
  -- Distinguish source occurrences from each other and from lowering
  -- immediates. An edit at one site cannot acquire a different site's
  -- register just because their current values happen to agree.
  literals : List ((Option Span × Nat) × Nat) := []
  writes : List (Nat × Nat) := []
  requested : Nat := 0

def Graph.ops (g : Graph) := g.interned ++ g.suffixRev.reverse

def Graph.pushFresh (g : Graph) (op : WordOp) : Graph × Nat :=
  let i := g.nextFresh.getD g.interned.length
  ({g with suffixRev := op :: g.suffixRev, nextFresh := some (i+1),
           requested := g.requested + 1}, i)

theorem Graph.pushFresh_eq (g : Graph) (op : WordOp)
    (h : g.nextFresh.getD g.interned.length = g.ops.length) :
    let (next,i) := g.pushFresh op
    next.ops = g.ops ++ [op] ∧ i = g.ops.length ∧
    next.nextFresh = some next.ops.length := by
  simp [Graph.ops] at h
  simp [Graph.pushFresh, Graph.ops, h, Nat.add_assoc]

abbrev Build := StateT Graph (Except Diag)
def emitAt (site : Option Span) (op : WordOp) : Build Nat := do
  let g ← get
  if g.nextFresh.isSome then
    let (next,i) := g.pushFresh op
    set next
    return i
  if let .literal v := op then
    let key := (site,v)
    let found := g.literals.lookup key
    let (interned,i) := reuseAt g.interned op (found.getD g.interned.length)
    let literals := if found == some i then g.literals else (key,i) :: g.literals
    set {g with interned,literals,requested := g.requested+1}
    return i
  let (interned, i) := intern g.interned op
  set { g with interned, requested := g.requested + 1 }
  return i

def emit (op : WordOp) : Build Nat := emitAt none op

def unsupported {α} (sp : Span) (reason : String) : Build α :=
  throw {code := "E9110", span := sp, message := reason}

structure FoldIndex where
  dom : String
  card : Nat
  reg : Nat

structure Env where
  packetVars : List (String × Array Nat) := []
  foldIndices : List (String × FoldIndex) := []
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
  scope : BlanketScope := .world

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

def indexStorage (env : Env) (sp : Span) (name dest : String) : Build Nat := do
  let some info := env.p.prog.env.findField name | unsupported sp "Unknown index field"
  unless info.dom == env.dom && info.ty == .idx dest do unsupported sp "Index type mismatch"
  storage env.p sp ("field." ++ name) 4 env.card

def halfScalar (ty : DeclTy) := ty == .fix16 || ty == .q15
def halfField (ty : DeclTy) := halfScalar ty || ty == .vec3 .fix16

def packedAddress (env : Env) (sp : Span) (name index : String) (ty : DeclTy) : Build Nat := do
  unless index == env.lane && (env.locals.lookup index).isNone && env.indices.isEmpty &&
      ((ty == .vec3 .fix16 && ["x","y","z"].contains env.component) || halfScalar ty) do
    unsupported sp "Expected a same-lane fix16, q15 or fixed vector component"
  storage env.p sp (if halfScalar ty then name else name ++ "." ++ env.component) 2 env.card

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
  let (next,i) := g.pushFresh op
  set next
  return i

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
