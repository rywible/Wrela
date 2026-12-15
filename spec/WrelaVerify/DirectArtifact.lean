/- Bind the shader execution result to the exact artifact selected by
   ExecutionPlan.build and to its serialized dispatch dimensions. -/
import WrelaVerify.PlanLowering

namespace WrelaVerify.ExecutionPlan
open WrelaLang WrelaCore WrelaIR WrelaBackends

theorem direct_compiled {route : PlanRoute} {p : ParProg} {wasm : WasmModV2} {n : Nat}
    {plan : ExecutionPlan} (ok : direct route p wasm n = .ok plan) :
    ∃ code, Direct.check p = .ok code ∧
      plan = ⟨route,p,wasm,code.shader,code.passes.map (·.groups),n,[]⟩ := by
  unfold direct at ok
  obtain ⟨code,checked,h⟩ := Shader.bound_ok ok
  cases h
  exact ⟨_,checked,rfl⟩

theorem ordered_route {p : ParProg} {plan : ExecutionPlan} (ok : ordered p = .ok plan) :
    plan.route = .orderedColumns ∧ ∃ code, Direct.check plan.program = .ok code ∧
    plan.shader = code.shader ∧ plan.groups = code.passes.map (·.groups) ∧
    p.layout.holdSlots.isEmpty = true ∧ 4 ≤ p.layout.memLayout.stateBytes ∧
    ∃ ls, p.prog.dynamics.mapM (Columns.lower p.prog p.layout) = .ok ls ∧
      Columns.accepts ls code = true ∧ plan.wasm = Columns.wasmModule p ls ∧
      wfWasmV2 plan.wasm = true ∧ plan.regions = [] := by
  unfold ordered at ok
  obtain ⟨rs,lowered,h⟩ := Shader.bound_ok ok
  dsimp only at h
  split at h <;> split at h <;> try contradiction
  all_goals
    split at h
    · rename_i well
      obtain ⟨code,eq,chosen⟩ := Shader.bound_ok h
      split at chosen
      · rename_i valid
        simp only [Bool.and_eq_true,decide_eq_true_eq] at valid
        cases chosen
        exact ⟨rfl,_,eq,rfl,rfl,valid.1.1,valid.1.2,_,lowered,valid.2,rfl,well,rfl⟩
      · contradiction
    · contradiction

theorem selected {tp : TypedDeclProg} {lay : SoaLayout} {plan : ExecutionPlan}
    (ok : build tp lay = .ok plan) : selectPlan tp lay = .ok plan := by
  unfold build at ok
  split at ok <;> try contradiction
  split at ok
  · cases ok; assumption
  · contradiction

theorem literal_route {tp : TypedDeclProg} {lay : SoaLayout} {plan : ExecutionPlan}
    (ok : build tp lay = .ok plan) (route : plan.route = .constantShears) :
    let c : CompiledCartridge := ⟨tp,lay,[]⟩
    c.supported = true ∧ ∃ code, c.direct = .ok code ∧ plan.program = c.parProg ∧
      plan.shader = code.shader ∧ plan.groups = code.passes.map (·.groups) ∧ plan.wasm = c.wasm := by
  have sel := selected ok
  unfold selectPlan at sel
  dsimp only at sel
  split at sel
  · rename_i yes
    obtain ⟨p,h,he⟩ := Shader.bound_ok sel
    cases he
    exact ⟨(Bool.and_eq_true _ _).mp yes |>.1,_,h,rfl,rfl,rfl,rfl⟩
  · split at sel
    · contradiction
    · split at sel
      case' isFalse =>
        split at sel
        case h_1 =>
          rename_i _ res made
          cases sel
          have rule := (ordered_route made).1
          rw [rule] at route
          contradiction
      all_goals
        obtain ⟨_,_,h⟩ := Shader.bound_ok sel
        obtain ⟨_,_,h⟩ := Shader.bound_ok h
        obtain ⟨_,_,h⟩ := Shader.bound_ok h
        cases h
        contradiction

theorem ordered_selection {tp : TypedDeclProg} {lay : SoaLayout} {plan : ExecutionPlan}
    (ok : build tp lay = .ok plan) (route : plan.route = .orderedColumns) :
    ordered (lowerToParIR tp lay) = .ok plan := by
  have sel := selected ok
  unfold selectPlan at sel
  dsimp only at sel
  split at sel
  · obtain ⟨p,h,he⟩ := Shader.bound_ok sel
    cases he
    contradiction
  · split at sel
    · contradiction
    · split at sel
      case' isFalse =>
        split at sel
        case h_1 =>
          cases sel
          assumption
      all_goals
        obtain ⟨_,_,h⟩ := Shader.bound_ok sel
        obtain ⟨_,_,h⟩ := Shader.bound_ok h
        obtain ⟨_,_,h⟩ := Shader.bound_ok h
        cases h
        contradiction

/-- Serialized group counts fix the grid. Each step may use different
    invocation orders, including the last, partially active workgroup. -/
def ValidGrids : List Nat → List (List Shader.Word) → Prop
  | [], [] => True
  | g :: gs, ids :: xs => ids.Perm (Shader.grid (256*g)) ∧ ValidGrids gs xs
  | _, _ => False

theorem valid_orders (ds : List Direct.Dispatch) (orders : List (List Shader.Word))
    (valid : ValidGrids (ds.map (·.groups)) orders) : Shader.Orders ds orders := by
  induction ds generalizing orders with
  | nil =>
    cases orders
    · exact .nil
    · contradiction
  | cons d ds ih =>
    cases orders
    · contradiction
    · rw [List.map_cons,ValidGrids] at valid
      exact .pass valid.1 (ih _ valid.2)

theorem literal_execution {tp : TypedDeclProg} {lay : SoaLayout} {plan : ExecutionPlan}
    (ok : build tp lay = .ok plan) (route : plan.route = .constantShears)
    (frames : List ByteArray)
    (sizes : ∀ frame ∈ frames, (byteList frame).length = lay.memLayout.inputBytes)
    (m : Mem) (wf : Mem.WFLayout lay.memLayout m)
    (orders : Nat → List (List Shader.Word)) (valid : ∀ i, ValidGrids plan.groups (orders i)) :
    shaderTrace (emitWgslText plan.shader) (fun i => orders i ++ [[0]]) (Shader.view m) frames.length =
      some ((commitTrace (fun x => (evalDeclStep tp lay x).1) m frames).map Shader.view) := by
  obtain ⟨h,code,directEq,_,shaderEq,groupsEq,_⟩ := literal_route ok route
  let c : CompiledCartridge := ⟨tp,lay,[]⟩
  have tick : code.advanceTick = true := (Shader.compiled_passes (p := c.parProg) directEq).2.1
  have ready : ∀ i, Shader.Orders code.passes (orders i) := by
    intro i
    apply valid_orders
    rw [← groupsEq]
    exact valid i
  have trace := decodedWgsl_commitTrace c h code directEq frames sizes m wf orders ready
  rw [shaderEq]
  simpa only [Shader.gridOrders,tick,↓reduceIte] using trace

end WrelaVerify.ExecutionPlan
