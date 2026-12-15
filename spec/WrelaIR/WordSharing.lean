/- Exact register sharing inside a read-only word region. The producer
   is untrusted. A second, table-free pass checks every renamed operand,
   copy and control boundary before either emitter can use the result. -/
import WrelaIR.WordGraph
import Std.Data.HashMap

namespace WrelaIR.WordSharing

deriving instance Hashable for WordBin
deriving instance Hashable for PortAddress
deriving instance Hashable for WordOp

structure Plan where
  ops : Array WordOp := #[]
  rename : Array Nat := #[]

/-- No store, port or versioned column can be a candidate. Reuse of
    a gather requires the identical public column and identical index
    register in the same immutable snapshot and straight-line interval. -/
def remap (reg : Array Nat) : WordOp → Option WordOp
  | .port .. | .load .. => none
  | .binary op signed a b => do return .binary op signed (← reg[a]?) (← reg[b]?)
  | .choose c a b => do return .choose (← reg[c]?) (← reg[a]?) (← reg[b]?)
  | .gather off i => do return .gather off (← reg[i]?)
  | .carry seed count stop => do return .carry (← reg[seed]?) count stop
  | .finish acc next => do return .finish (← reg[acc]?) (← reg[next]?)
  | op => some op

def boundary : WordOp → Bool
  | .ordinal | .carry .. | .finish .. => true
  | _ => false

def propose (input : List WordOp) : Option Plan := do
  let mut localTable : Std.HashMap WordOp Nat := {}
  let mut rename := #[]
  let mut ops := #[]
  for raw in input do
    let op ← remap rename raw
    if boundary op then localTable := {}
    let target := localTable.getD op ops.size
    if target == ops.size then
      if !boundary op then localTable := localTable.insert op target
      ops := ops.push op
    rename := rename.push target
  return ⟨ops,rename⟩

def Plan.instruction (p : Plan) (i : Nat) : Option WordOp :=
  p.rename[i]?.bind fun target => p.ops[target]?

def same (p : Plan) (op : WordOp) (i : Nat) : Bool :=
  match remap p.rename op with
  | none => false
  | some wanted => decide (p.instruction i = some wanted)

/-- Existing register scope checks still apply. A new instruction must
    be the next fresh register. A duplicate cannot point to a control
    register, a different operation or a previous iteration's locals. -/
def control (input : List WordOp) (plan : Plan) : Bool := Id.run do
  let mut floor := 0
  let mut next := 0
  let mut n := 0
  for raw in input do
    unless (WordRegion.operands raw).all (· < n) do return false
    let some target := plan.rename[n]? | return false
    if target < floor || next < target then return false
    if boundary raw then
      if target != next then return false
      floor := next + 1
    if target == next then next := next + 1
    n := n+1
  return plan.rename.size == n && plan.ops.size == next

def check (input : List WordOp) (plan : Plan) : Bool :=
  control input plan && input.zipIdx.all fun (op,i) => same plan op i

def checked (input : List WordOp) : Option Plan := do
  let plan ← propose input
  if check input plan then some plan else none

theorem checked_accepts {src : List WordOp} {p : Plan} (ok : checked src = some p) :
    check src p = true := by
  unfold checked at ok
  cases h : propose src with
  | none => simp [h] at ok
  | some q =>
    cases test : check src q with
    | false => simp [h,test] at ok
    | true =>
      simp [h,test] at ok
      subst p
      exact test

/-- Including gathers, signedness, loop arguments and both arms of
    every selection. No assumption about hashing or the producer. -/
theorem checked_instruction {src : List WordOp} {p : Plan} {op : WordOp} {i : Nat}
    (ok : checked src = some p) (atOp : src[i]? = some op) :
    ∃ renamed, remap p.rename op = some renamed ∧ p.instruction i = some renamed := by
  have good := checked_accepts ok
  simp only [check, Bool.and_eq_true] at good
  have present : (op,i) ∈ src.zipIdx := List.mk_mem_zipIdx_iff_getElem?.mpr atOp
  have eq : same p op i = true := List.all_eq_true.mp good.2 (op,i) present
  unfold same at eq
  cases h : remap p.rename op with
  | none => simp [h] at eq
  | some mapped =>
    simp [h] at eq
    exact ⟨mapped,rfl,eq⟩

-- The two additions below are deliberately separated by a fold.
-- Its negative stop, cursor and result may never be numbered away.
private def witness : List WordOp :=
  [.literal 3,.literal 3,.binary .add false 0 1,.binary .add false 1 0,
   .carry 3 4 true,.ordinal,.literal 3,.binary .add false 4 6,.finish 4 7,.literal 3]

private def good : Plan :=
  ⟨#[.literal 3,.binary .add false 0 0,.carry 1 4 true,.ordinal,.literal 3,
     .binary .add false 2 4,.finish 2 5,.literal 3],#[0,0,1,1,2,3,4,5,6,7]⟩

#guard check witness good
#guard (checked witness).map (·.rename) == some good.rename
#guard !check witness {good with rename := good.rename.set! 6 0}
#guard !check witness {good with ops := good.ops.set! 2 (.carry 1 4 false)}
#guard !check [.literal 1,.gather 64 0] ⟨#[.literal 1,.gather 68 0],#[0,1]⟩
#guard !check [.literal 1,.literal 2,.gather 64 0] ⟨#[.literal 1,.literal 2,.gather 64 1],#[0,1,2]⟩
#guard (checked [.load 64]).isNone

end WrelaIR.WordSharing
