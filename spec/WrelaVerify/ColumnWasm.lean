/- Full-memory refinement of emitted, audited Wasm for ordered columns. -/
import WrelaVerify.ColumnWasmCell
import WrelaVerify.OrderedArtifact
import WrelaVerify.ExecutionPlan

namespace WrelaVerify.Columns
open WrelaLang WrelaCore WrelaIR WrelaBackends WrelaBackends.Direct Shader

theorem same_memory {l : MemoryLayout} {m x y : Mem} {ws : List Write}
    (a : Sim l m x ws) (b : Sim l m y ws) : x = y :=
  view_complete a.wf b.wf (a.rest.trans b.rest.symm)
    (Option.some.inj (a.shader.symm.trans b.shader))

theorem finish (l : MemoryLayout) (budget d : Nat) (st : WasmStateV2) :
    (evalWasmFuel l budget (d+1) [.i32Const 0] st).mem = st.mem := by
  rw [evalWasmFuel,evalWasmSeqWith]
  split <;> rfl


def start (tick : Nat) (m : Mem) : WasmStateV2 :=
  ⟨[],[.i32 (BitVec.ofNat 32 tick),.i32 0#32,.v128 0#64 0#64],m,.normal⟩

theorem tick_correct {tp : TypedDeclProg} {lay : SoaLayout} {ls : List Loop}
    (ok : tp.dynamics.mapM (lower tp lay) = .ok ls)
    (noHold : lay.holdSlots.isEmpty = true) (size : 4 ≤ lay.memLayout.stateBytes)
    {m : Mem} (wf : WFLayout lay.memLayout m) (budget d : Nat) (enough : 4097 ≤ budget)
    {f : Nat} (depth : 3 ≤ f) :
    let t := (tickLens.read m).map BitVec.toNat |>.getD 0
    let out := evalWasmFuel lay.memLayout budget (d+2)
      (ls.flatMap Loop.wasm ++ emitWasmAdvanceTick ++ [.i32Const 0]) (start t m)
    WFLayout lay.memLayout out.mem ∧ out.mem = (evalDeclStep tp lay m (f+1)).1 := by
  let t := (tickLens.read m).map BitVec.toNat |>.getD 0
  let types : List TypeDecl := tp.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  have sim := dynamics_match ok types t wf 0 depth
  obtain ⟨ready,target⟩ := sequence_correct ok budget d t (start t m) enough wf
    ⟨rfl,rfl,by exact Nat.le_refl 3,rfl⟩
  have eq := same_memory target sim
  obtain ⟨_,_,_,done,clock⟩ := evalWasmAdvanceTick_eq lay.memLayout size t _
    target.wf ready.ctrl ready.stack ready.time budget (d+2) (by omega)
  dsimp only
  rw [WasmColumn.append,WasmColumn.append,finish]
  refine ⟨done,?_⟩
  rw [clock,eq,evalDeclStep]
  simp only [refreshHoldSlots,noHold,↓reduceIte]
  rfl

theorem decoded_tick {tp : TypedDeclProg} {lay : SoaLayout} {ls : List Loop}
    (ok : tp.dynamics.mapM (lower tp lay) = .ok ls)
    (noHold : lay.holdSlots.isEmpty = true) (size : 4 ≤ lay.memLayout.stateBytes)
    {m : Mem} (wf : WFLayout lay.memLayout m) (budget : Nat) (enough : 4097 ≤ budget) :
    let t := (tickLens.read m).map BitVec.toNat |>.getD 0
    let out := ExecutionPlan.evalDecoded (wasmModule (lowerToParIR tp lay) ls)
      lay.memLayout m t budget
    WFLayout lay.memLayout out ∧ out = (evalDeclStep tp lay m).1 := by
  let module := wasmModule (lowerToParIR tp lay) ls
  have d : ∃ d, max 4 (ExecutionPlan.nesting module.body) = d+2 :=
    ⟨max 4 (ExecutionPlan.nesting module.body) - 2,by omega⟩
  obtain ⟨depth,h⟩ := d
  dsimp only [ExecutionPlan.evalDecoded]
  rw [h]
  exact tick_correct ok noHold size wf budget depth enough (f := 1023) (by decide)
end WrelaVerify.Columns
namespace WrelaVerify.ExecutionPlan
open WrelaLang WrelaCore WrelaIR WrelaBackends

/-- Exact decoded Wasm refinement at the selected evaluator's actual loop
    and control budgets. All six memory segments agree at every commit. -/
theorem ordered_wasm {tp : TypedDeclProg} {lay : SoaLayout} {plan : ExecutionPlan}
    (ok : build tp lay = .ok plan) (route : plan.route = .orderedColumns)
    (frames : List ByteArray)
    (sizes : ∀ frame ∈ frames, (byteList frame).length = lay.memLayout.inputBytes)
    (m : Mem) (wf : Mem.WFLayout lay.memLayout m) :
    passesBinaryAuditV2 (encodeWasmV2 plan.wasm) = true ∧
    (decodeAuditWasmV2 (encodeWasmV2 plan.wasm)).map (fun code =>
      commitTrace (fun x => evalDecoded code lay.memLayout x
        ((tickLens.read x).map BitVec.toNat |>.getD 0) plan.loopBudget) m frames) =
      some (commitTrace (fun x => (evalDeclStep tp lay x).1) m frames) := by
  obtain ⟨_,_,_,_,_,holds,size,ls,lowered,_,moduleEq,well,empty⟩ :=
    ordered_route (ordered_selection ok route)
  change tp.dynamics.mapM (Columns.lower tp lay) = .ok ls at lowered
  have budget : 4097 ≤ plan.loopBudget := by rw [loopBudget,empty]; decide
  obtain ⟨decoded,audit⟩ := decode_encode_wasmV2 plan.wasm well
  refine ⟨audit,?_⟩
  rw [decoded,Option.map_some,moduleEq]
  induction frames generalizing m with
  | nil => rfl
  | cons f fs ih =>
    have input := loadInput_wf _ m wf f (sizes f (List.mem_cons_self ..))
    obtain ⟨next,eq⟩ := Columns.decoded_tick lowered holds size input _ budget
    rw [eq] at next
    rw [commitTrace,commitTrace,eq]
    have tail := ih (fun g hg => sizes g (List.mem_cons_of_mem _ hg)) _ next
    rw [Option.some.inj tail]

end WrelaVerify.ExecutionPlan
