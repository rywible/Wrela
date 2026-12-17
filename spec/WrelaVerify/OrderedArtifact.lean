/- The accepted source and the decoded module have the same sequence of
   state bindings. Valid grids include padding and permit an independent
   permutation for each actual dispatch on each commit. -/
import WrelaVerify.ColumnLoop
import WrelaVerify.DirectArtifact

namespace WrelaVerify.ExecutionPlan
open WrelaLang WrelaCore WrelaIR WrelaBackends Shader

/-- A legal regrouping of the same checked ordered writes has exactly the
    same projected trace. This is a decoded integer shader theorem, not a
    statement about vendor drivers, runtime latency, or private state. -/
theorem ordered_valid_program_execution {tp : TypedDeclProg} {lay : SoaLayout}
    {code : Direct.Program} {ls : List Columns.Loop}
    (lowered : tp.dynamics.mapM (Columns.lower tp lay) = .ok ls)
    (holds : lay.holdSlots.isEmpty = true) (size : 4 ≤ lay.memLayout.stateBytes)
    (accepted : Columns.accepts ls code = true) (legal : code.valid = true)
    (frames : List ByteArray)
    (sizes : ∀ frame ∈ frames, (byteList frame).length = lay.memLayout.inputBytes)
    (m : Mem) (wf : Mem.WFLayout lay.memLayout m)
    (orders : Nat → List (List Word)) (valid : ∀ i, ValidGrids (code.passes.map (·.groups)) (orders i)) :
    shaderTrace (emitWgslText code.shader) (fun i => orders i ++ [[0]]) (view m) frames.length =
      some ((commitTrace (fun x => (evalDeclStep tp lay x).1) m frames).map view) := by
  have cover := accepted
  simp only [Columns.accepts,Bool.and_eq_true,decide_eq_true_eq] at cover
  have ready (i : Nat) : Orders code.passes (orders i) := valid_orders _ _ (valid i)
  induction frames generalizing m with
  | nil => rfl
  | cons f fs ih =>
    let x := {m with input := f}
    have input := loadInput_wf _ m wf f (sizes f (List.mem_cons_self ..))
    obtain ⟨next,_,sim⟩ := Columns.step_matches lowered holds size input (f := 1023) (by decide)
    have rule := decoded_columns code legal (view m) (ready fs.length)
    rw [cover.1,cover.2] at rule
    have step : executeText (emitWgslText code.shader) (orders fs.length ++ [[0]]) (view m) =
        some (view (evalDeclStep tp lay x).1) := rule.trans sim
    rw [List.length_cons,shaderTrace,step,commitTrace,List.map_cons]
    simp only [Option.bind_eq_bind,Option.bind_some]
    rw [ih (fun g hg => sizes g (List.mem_cons_of_mem _ hg)) _ next]
    rfl

theorem ordered_execution {tp : TypedDeclProg} {lay : SoaLayout} {plan : ExecutionPlan}
    (ok : build tp lay = .ok plan) (route : plan.route = .orderedColumns)
    (frames : List ByteArray)
    (sizes : ∀ frame ∈ frames, (byteList frame).length = lay.memLayout.inputBytes)
    (m : Mem) (wf : Mem.WFLayout lay.memLayout m)
    (orders : Nat → List (List Word)) (valid : ∀ i, ValidGrids plan.groups (orders i)) :
    shaderTrace (emitWgslText plan.shader) (fun i => orders i ++ [[0]]) (view m) frames.length =
      some ((commitTrace (fun x => (evalDeclStep tp lay x).1) m frames).map view) := by
  obtain ⟨_,code,compiled,shaderEq,groupsEq,holds,size,ls,lowered,cover,_⟩ :=
    ordered_route (ordered_selection ok route)
  rw [shaderEq]
  apply ordered_valid_program_execution lowered holds size cover (Direct.check_valid compiled)
    frames sizes m wf orders
  simpa only [groupsEq] using valid

/-- Offer one adjacent join. Guards and lane limits remain in
    the original writes. The combined grid covers the union of both grids. -/
private def joinAt (p : Direct.Program) (i : Nat) : Option Direct.Program := do
  let a ← p.passes[i]?
  let b ← p.passes[i+1]?
  let join := { a with rest := a.rest ++ b.writes, groups := max a.groups b.groups }
  let first :: rest := p.passes.take i ++ [join] ++ p.passes.drop (i+2) | none
  return { p with first, rest }

/-- An actual candidate retains proofs of both structural admission checks
    used by the live ordered plan. No trust is given to the join heuristic. -/
structure OrderedShadow (ls : List Columns.Loop) where
  index : Nat
  code : Direct.Program
  legal : code.valid = true
  accepted : Columns.accepts ls code = true

/-- Bound the number of checked alternatives as well as quadratic alias
    checking per alternative. This does not cap the incumbent compiler job. -/
def shadowWithinBudget (base : Direct.Program) : Bool :=
  base.passes.length ≤ 64 && (base.passes.flatMap Direct.Dispatch.writes).length ≤ 256

/-- Inspect only a single adjacent join; therefore every surviving proposal
    has the same positive dispatch reduction. First legal index wins ties.
    Runtime cost, hardware behavior, and all other schedule classes are
    outside this selection. Every proposal must pass the same checked column
    stream as the incumbent, the structural WGSL check, and the size bounds.
    Speculation is separate from the live selected plan. -/
def shadowOrderedJoins (ls : List Columns.Loop) (base : Direct.Program) :
    Option (OrderedShadow ls) :=
  if !shadowWithinBudget base then none
  else (List.range (base.passes.length - 1)).findSome? fun i => do
    let code ← joinAt base i
    if ok : code.valid = true ∧ Columns.accepts ls code = true then
      if code.passes.length + 1 == base.passes.length && wellFormedWgsl code.shader then
        some ⟨i,code,ok.1,ok.2⟩
      else none
    else none

end WrelaVerify.ExecutionPlan
