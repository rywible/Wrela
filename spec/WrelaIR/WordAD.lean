import WrelaIR.WordRegion
import WrelaIR.WordEval

namespace WrelaIR.WordAD
open WrelaCore WrelaLang WordRegion

/- Offline, lane-local sensitivity. Primal arithmetic is the original i32
   program. Derivatives use a rational lift at each operation, treating
   rounding and wrapping as straight-through and selecting the executed arm.
   They are not finite differences of the discrete word function. -/
private abbrev W := BitVec 32
private abbrev Columns (α : Type) := List (Nat × α)

private structure Node where
  value : W
  active : Bool := false
  input : Option Nat := none
  terms : List (Nat × Rat) := []
  deriving Inhabited

private def opNode (code : WordBin) (s : Bool) (a b : Nat) (x y : Node) : Option Node := do
  let value := evalBinary code s x.value y.value
  if !x.active && !y.active then return {value}
  let terms ← match code with
    | .add => some [(a,(1:Rat)),(b,1)]
    | .sub => some [(a,1),(b,-1)]
    | .mul => some [(a,Rat.ofInt y.value.toInt),(b,Rat.ofInt x.value.toInt)]
    | .shr | .shl => do
      guard (!y.active && (s || code == .shl))
      let scale : Rat := 2^(y.value.toNat % 32)
      pure [(a, if code == .shr then 1/scale else scale)]
    | .eq | .ne | .lt | .le | .gt | .ge => some []
    | .udiv | .band | .bxor | .bor => none
  return {value,active := true,terms}

private def evaluateAt (ops : List (WordOp × Nat)) (count lane : Nat) (state : Columns W) :
    Option (Array Node) := do
  let mut regs := Array.replicate count (default : Node)
  for (op,i) in ops do
    let v ← match op with
      | .literal n => pure {value := BitVec.ofNat 32 n : Node}
      | .load off => pure {value := ← state.lookup off, active := true, input := some off}
      | .lane => pure {value := BitVec.ofNat 32 lane}
      | .binary k s a b => opNode k s a b (← regs[a]?) (← regs[b]?)
      | .choose c a b => do
        let j := if (← regs[c]?).value != 0 then a else b
        let chosen ← regs[j]?
        pure {value := chosen.value,active := chosen.active,terms := [(j,1)]}
      | _ => none
    regs := regs.set! i v
  return regs

private def evaluate (ops : List WordOp) (lane : Nat) (state : Columns W) : Option (Array Node) :=
  evaluateAt ops.zipIdx ops.length lane state

private def jvp (tape : Array Node) (dx : Columns Rat) : Option (Array Rat) := do
  let mut d := #[]
  for op in tape do
    let mut tangent : Rat := 0
    if let some off := op.input then tangent ← dx.lookup off
    for (i,k) in op.terms do tangent := tangent + k * (← d[i]?)
    d := d.push tangent
  return d

private def add (v : Columns Rat) (off : Nat) (x : Rat) : Columns Rat :=
  (off,x + (v.lookup off).getD 0) :: v.filter (·.1 != off)

private def vjp (tape : Array Node) (seed : Columns Rat) (residual : Columns Rat) :
    Option (Columns Rat) := do
  let mut d := Array.replicate tape.size (0 : Rat)
  for (i,k) in seed do d := d.set! i ((← d[i]?) + k)
  let mut dx := residual
  for j in [:tape.size] do
    let i := tape.size-1-j
    let adj ← d[i]?
    let node ← tape[i]?
    if let some off := node.input then dx := add dx off adj
    for (r,k) in node.terms do d := d.set! r ((← d[r]?) + k * adj)
  return dx

/-- Each update must be an additive shear. A prior shear output can
    be read from memory, but the overwritten entering value cannot. -/
structure Undo where
  off : Nat
  rhs : Nat
  ops : List (WordOp × Nat)

private def inverse (r : WordRegion) : Option (List Undo) := do
  guard (r.writes.map Prod.fst).Nodup
  let mut rules := []
  for ((off,target),i) in r.writes.zipIdx do
    let .binary .add _ old rhs ← r.ops[target]? | none
    guard (r.ops[old]? == some (.load off))
    let pending := r.writes.drop (i+1)
    let redirect := pending.map fun (a,b) => (b,a)
    let mut required := [rhs]
    let mut ops := []
    for (op,j) in r.ops.zipIdx.reverse do
      unless required.contains j do continue
      if let some src := redirect.lookup j then
        ops := (WordOp.load src,j) :: ops
      else
        if let .load src := op then
          guard (src != off && (pending.lookup src).isNone)
        required := operands op ++ required
        ops := (op,j) :: ops
    rules := {off,rhs,ops : Undo} :: rules
  return rules.reverse

private def restore (rules : List Undo) (lane : Nat) (endState : Columns W) :
    Option (Columns W) := do
  let mut state := endState
  for rule in rules do
    let regs ← evaluateAt rule.ops (rule.rhs+1) lane state
    let old := (← state.lookup rule.off) - (← regs[rule.rhs]?).value
    state := (rule.off,old) :: state.filter (·.1 != rule.off)
  return state

structure Evidence where
  loss : BitVec 32 := 0
  tangent : Rat := 0
  gradients : List (Nat × Rat) := []
  finalState : Mem
  recovered : Nat := 0
  lanesRev : List (BitVec 32 × List (Nat × Rat)) := []

private def laneTrace (r : WordRegion) (rules : List Undo) (objective : Graph) (output : Nat)
    (initial : Columns W) (lane ticks : Nat) (prior : Evidence) : Option Evidence := do
  let mut x := initial
  let mut dx := initial.map fun (off,_) => (off,(1:Rat))
  for _ in [:ticks] do
    let tape ← evaluate r.ops lane x
    let values ← jvp tape dx
    for (off,i) in r.writes do
      x := (off,(← tape[i]?).value) :: x.filter (·.1 != off)
      dx := (off,← values[i]?) :: dx.filter (·.1 != off)
  let mut result := prior.finalState
  for (off,v) in x do result ← (MemLens.u32Lens .state (off+lane*4)).write result v
  let probe ← evaluate objective.ops lane x
  let score := (← probe[output]?).value
  let tangent ← (← jvp probe dx)[output]?
  let mut grad ← vjp probe [(output,1)] []
  for _ in [:ticks] do
    let prev ← restore rules lane x
    let tape ← evaluate r.ops lane prev
    let mut seed := []
    for (off,i) in r.writes do
      guard (x.lookup off == some (← tape[i]?).value)
      seed := (i,(grad.lookup off).getD 0) :: seed
    grad ← vjp tape seed (grad.filter fun (off,_) => (r.writes.lookup off).isNone)
    x := prev
  guard (initial.all fun (off,v) => x.lookup off == some v)
  guard (grad.foldl (fun acc g => acc+g.2) 0 == tangent)
  let gradients := grad.foldl (fun g x => add g x.1 x.2) prior.gradients
  return {loss := prior.loss + score,tangent := prior.tangent + tangent,gradients,
          finalState := result,recovered := prior.recovered+ticks,
          lanesRev := (score,grad) :: prior.lanesRev}

structure Model where
  region : WordRegion
  objective : Graph
  output : Nat
  offsets : List Nat
  rules : List Undo

/-- Extract the same-lane additive objective once for the exact rational
    interpreter and for construction of the integral reverse program. -/
def model (p : ParProg) (rs : List WordRegion) : Option Model := do
  let [r] := rs | none
  let [probe] := p.prog.probes | none
  let .soacReduce _ .i32 _ _ .add (.lit _ .i32 _ _ 0) (.forExpr _ .i32 _ _ lane dom expr) := probe.expr | none
  guard (r.card > 0 && r.wellScoped && r.always && !r.writes.isEmpty && r.edges == 0 &&
    r.effect.guardReg.isNone && r.effect.stores.isEmpty && r.effect.stream.isNone &&
    r.effect.ports.isEmpty && p.layout.holdSlots.isEmpty &&
    domainCardOf p.prog.env dom == some r.card && (p.prog.env.findPool dom).isNone)
  let (output,objective) ← ((lowerExpr {p,dom,card := r.card,lane} 64 expr).run {}).toOption
  let offsets := ((r.ops ++ objective.ops).filterMap fun | .load off => some off | _ => none).eraseDups
  guard (offsets.all fun off => p.layout.columns.any fun c =>
    c.seg == .state && c.off == off && c.card == r.card && c.elemTy == .i32 && c.elemBytes == 4)
  let rules ← inverse r
  return ⟨r,objective,output,offsets,rules⟩

def check (p : ParProg) (rs : List WordRegion) (ticks : Nat) : Option Evidence := do
  guard (ticks > 0)
  let ⟨r,objective,output,offsets,rules⟩ ← model p rs
  let m := initDeclMem p.prog p.layout
  let mut evidence : Evidence := {finalState := m}
  for i in [:r.card] do
    let initial ← offsets.mapM fun off => do pure (off,← (MemLens.u32Lens .state (off+4*i)).read m)
    evidence ← laneTrace r rules objective output initial i ticks evidence
  let finalState ← tickLens.write evidence.finalState (BitVec.ofNat 32 ticks)
  return {evidence with finalState}

end WrelaIR.WordAD
