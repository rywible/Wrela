/- Short register blocks. Scores and winners are per invocation. Lowering
   cannot look up another lane or allocate a workgroup-global score array. -/
import WrelaIR.WordGraph

namespace WrelaIR.WordRegion
open WrelaLang WrelaCore

namespace Ranking

/-- Register numbers for (index, score). -/
abbrev Key := Nat × Nat

structure Fragment (α : Type) where
  ops : List WordOp
  out : α

/-- An insertion comparator with no subtraction or packed ordering key.
    A displaced winner can tie the next entry, so use both indices. -/
def compare (base : Nat) (a b : Key) : Fragment (Key × Key) :=
  ⟨[.binary .gt true a.2 b.2,
    .binary .eq false a.2 b.2,
    .binary .lt false a.1 b.1,
    .binary .band false (base+1) (base+2),
    .binary .bor false base (base+3),
    .choose (base+4) a.1 b.1,
    .choose (base+4) a.2 b.2,
    .choose (base+4) b.1 a.1,
    .choose (base+4) b.2 a.2],
   ((base+5,base+6),(base+7,base+8))⟩

def insert (base : Nat) (p : Key) : List Key → Fragment (List Key)
  | [] => ⟨[],[p]⟩
  | h :: rest =>
    let a := compare base p h
    let b := insert (base+a.ops.length) a.out.2 rest
    ⟨a.ops ++ b.ops, a.out.1 :: b.out⟩

def select (k base : Nat) (acc : List Key) : List (Nat × Nat) → Fragment (List Key)
  | [] => ⟨[],acc⟩
  | (idx,score) :: tail =>
    let a := insert (base+1) (base,score) acc
    let b := select k (base+1+a.ops.length) (a.out.take k) tail
    ⟨.literal idx :: a.ops ++ b.ops, b.out⟩

def compile (k base : Nat) (scores : List Nat) : Fragment (List Nat) :=
  let sentinel := base
  let code := select k (base+1) [] ((List.range scores.length).zip scores)
  ⟨.literal 4294967295 :: code.ops,code.out.map Prod.fst ++ List.replicate (8-k) sentinel⟩

def append (g : Graph) (code : Fragment (List Nat)) : Graph :=
  { g with
    suffixRev := code.ops.reverse ++ g.suffixRev
    nextFresh := some (g.ops.length+code.ops.length)
    requested := g.requested+code.ops.length }

theorem append_ops (g : Graph) (code : Fragment (List Nat)) :
    (append g code).ops = g.ops ++ code.ops := by
  simp [append,Graph.ops]

end Ranking

/-- Three ordered stages on signed coefficients. Both source transforms
    use the existing full-word linear operator followed by the requested
    projection or repacking. -/
def walshRegisters (values : Array Nat) : Build (Array Nat) := do
  let mut v := values
  for step in [1,2,4] do
    let prev := v
    for i in [:8] do
      if i &&& step == 0 then
        v := v.set! i (← binary .add prev[i]! prev[i+step]!)
        v := v.set! (i+step) (← binary .sub prev[i]! prev[i+step]!)
  return v

/-- References denote private eight-lane register views within the enclosing
    typed expression. No load, store, queue or device binding is introduced. -/
def blockRef (env : Env) (label : String) (n : Nat) : ColRef :=
  { colPrefix := env.path ++ "/" ++ label, ty := .i32,
    dom := env.dom, card := n, blanket := env.scope }

def localKernel (env : Env) (sp : Span) (kernel : ParStmt) (input : Array Nat) :
    Build (Array Nat) := do
  let start := (← get).ops.length
  unless input.size == 8 && input.all (· < start) do
    unsupported sp "Expected eight existing local word registers"
  let output ← match kernel with
    | .parLinearOp .fwht ⟨"",0⟩ src dst => do
      unless src = blockRef env "input" 8 ∧ dst = blockRef env "transform" 8 do
        unsupported sp "Mismatched local transform views"
      walshRegisters input
    | .parTopK (.fin 8) k src dst => do
      unless 0 < k && k ≤ 8 && decide (src = blockRef env "scores" 8) &&
          decide (dst = blockRef env "winners" k) do
        unsupported sp "Expected 1..8 ranked local columns"
      let code := Ranking.compile k start input.toList
      modify (fun g => Ranking.append g code)
      pure code.out.toArray
    | _ => unsupported sp "Unsupported local kernel"
  let stop := (← get).ops.length
  unless output.size == 8 && output.all (· < stop) do
    unsupported sp "Incomplete register assignment in local kernel"
  let info : LaneBlock := ⟨kernel,env.path,start,stop-start,input.toList,output.toList⟩
  modify (fun g => {g with blocksRev := info :: g.blocksRev})
  return output

def executeFwht (env : Env) (sp : Span) (v : Array Nat) :=
  localKernel env sp (.parLinearOp .fwht ⟨"",0⟩ (blockRef env "input" 8)
    (blockRef env "transform" 8)) v

def executeTopK (env : Env) (sp : Span) (k : Nat) (v : Array Nat) :=
  localKernel env sp (.parTopK (.fin 8) k (blockRef env "scores" 8)
    (blockRef env "winners" k)) v

end WrelaIR.WordRegion
