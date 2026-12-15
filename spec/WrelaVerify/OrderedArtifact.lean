/- The accepted source and the decoded module have the same sequence of
   state bindings. Valid grids include padding and permit an independent
   permutation for each actual dispatch on each commit. -/
import WrelaVerify.ColumnLoop
import WrelaVerify.DirectArtifact

namespace WrelaVerify.ExecutionPlan
open WrelaLang WrelaCore WrelaIR WrelaBackends Shader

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
  change tp.dynamics.mapM (Columns.lower tp lay) = .ok ls at lowered
  simp only [Columns.accepts,Bool.and_eq_true,decide_eq_true_eq] at cover
  have ready : ∀ i, Orders code.passes (orders i) := by
    intro i
    apply valid_orders
    rw [← groupsEq]
    exact valid i
  rw [shaderEq]
  induction frames generalizing m with
  | nil => rfl
  | cons f fs ih =>
    let x := {m with input := f}
    have input := loadInput_wf _ m wf f (sizes f (List.mem_cons_self ..))
    obtain ⟨next,_,sim⟩ := Columns.step_matches lowered holds size input (f := 1023) (by decide)
    have rule := decoded_columns code (Direct.check_valid compiled) (view m) (ready fs.length)
    rw [cover.1,cover.2] at rule
    have step : executeText (emitWgslText code.shader) (orders fs.length ++ [[0]]) (view m) =
        some (view (evalDeclStep tp lay x).1) := rule.trans sim
    rw [List.length_cons,shaderTrace,step,commitTrace,List.map_cons]
    simp only [Option.bind_eq_bind,Option.bind_some]
    rw [ih (fun g hg => sizes g (List.mem_cons_of_mem _ hg)) _ next]
    rfl

end WrelaVerify.ExecutionPlan