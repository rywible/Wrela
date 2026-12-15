/- S1 and S6. A backend supplies a trace of a particular view. A policy
   expressed on that view can also run on the complete reference state. -/
import WrelaVerify.HistoryRun
import WrelaVerify.ColumnWasm
import WrelaVerify.OrderedArtifact
import WrelaVerify.TimeBridge

namespace WrelaVerify.History
open WrelaCore WrelaLang WrelaBackends ExecutionPlan

variable {W V D F R : Type}

/-- Restrict all reads, including validation, to the proved view. -/
def pull (view : W → V) (p : Policy V D F R) : Policy W D F R :=
  ⟨fun a b => p.check (view a) (view b), fun d a b => p.observe d (view a) (view b)⟩

def project (view : W → V) (s : Cursor W D F R) : Cursor V D F R :=
  ⟨⟨view s.state.world, s.state.detector, s.state.committedRev.map view⟩,
    s.seenRev.map view, s.reasons⟩

theorem project_push (view : W → V) (p : Policy V D F R) (s : Cursor W D F R) (w : W) :
    project view (FirstStop.push (accept (pull view p)) s w) =
    FirstStop.push (accept p) (project view s) (view w) := by
  simp only [FirstStop.push,accept,pull,project]
  split <;> rfl

theorem project_trace (view : W → V) (p : Policy V D F R) (s : Cursor W D F R) (xs : List W) :
    project view (FirstStop.inspect (accept (pull view p)) s xs) =
    FirstStop.inspect (accept p) (project view s) (xs.map view) := by
  induction xs generalizing s with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons,FirstStop.inspect,show (project view s).reasons = s.reasons from rfl]
    split
    · rw [ih,project_push]
    · rfl

theorem observer (view : W → V) (p : Policy V D F R) (s : Cursor W D F R) :
    Sufficient (List.map view) (fun xs =>
      project view (FirstStop.inspect (accept (pull view p)) s xs)) := by
  intro xs ys eq
  dsimp only
  rw [project_trace,project_trace,eq]

def load (step : Mem → Mem) (m : Mem) (frame : ByteArray) := step {m with input := frame}

/-- Serial execution stops before evaluating another tick. Inspecting a
    speculative trace gives the same cursor, even on a failed invariant. -/
theorem serial (step : Mem → Mem) (p : Policy Mem D F R)
    (s : Cursor Mem D F R) (frames : List ByteArray) :
    advance p (load step) s frames =
      FirstStop.inspect (accept p) s (commitTrace step s.state.world frames) := by
  induction frames generalizing s with
  | nil => rfl
  | cons i xs ih =>
    rw [advance,commitTrace,FirstStop.inspect]
    split
    · rw [ih]
      cases bad : p.check s.state.world (load step s.state.world i) with
      | none =>
        have eq : (FirstStop.push (accept p) s (load step s.state.world i)).state.world =
            load step s.state.world i := by simp [FirstStop.push,accept,bad]
        rw [eq]
        rfl
      | some f =>
        have hit : (FirstStop.push (accept p) s (load step s.state.world i)).reasons ≠ [] := by
          simp [FirstStop.push,accept,bad]
        rw [FirstStop.sealed _ _ hit]
        exact (FirstStop.sealed _ _ hit _).symm
    · rfl

def wasmTrace (plan : ExecutionPlan) (lay : SoaLayout) (m : Mem) (frames : List ByteArray) :=
  (decodeAuditWasmV2 (encodeWasmV2 plan.wasm)).map (fun code =>
    commitTrace (fun x => evalDecoded code lay.memLayout x
      ((tickLens.read x).map BitVec.toNat |>.getD 0) plan.loopBudget) m frames)

def gpuTrace (plan : ExecutionPlan) (orders : Nat → List (List Shader.Word)) (m : Mem) (n : Nat) :=
  shaderTrace (emitWgslText plan.shader) (fun i => orders i ++ [[0]]) (Shader.view m) n

/-- Successful paced replay gives the source trace. The decoded Wasm
    observer can use full memory. WGSL supplies only state words. -/
theorem ordered {tp : TypedDeclProg} {lay : SoaLayout} {plan : ExecutionPlan}
    (ok : build tp lay = .ok plan) (route : plan.route = .orderedColumns)
    {law : TimeBridge.Law} {start last : TimeBridge.Cursor} {events : List TimeBridge.Event}
    (s : Cursor Mem D F R) (wf : Mem.WFLayout lay.memLayout s.state.world)
    (sizes : ∀ frame ∈ TimeBridge.tape events, (byteList frame).length = lay.memLayout.inputBytes)
    (orders : Nat → List (List Shader.Word)) (valid : ∀ i, ValidGrids plan.groups (orders i))
    (xs ys : List Mem)
    (played : TimeBridge.play (fun x => (evalDeclStep tp lay x).1) law start s.state.world events =
      some (xs ++ ys,last))
    (p : Policy Shader.Heap D F R) :
    let frames := TimeBridge.tape events
    let spec := pull Shader.view p
    let inspect := FirstStop.inspect (accept spec)
    let result := advance spec (load (fun x => (evalDeclStep tp lay x).1)) s frames
    result = inspect (inspect s xs) ys ∧
    (wasmTrace plan lay s.state.world frames).map (inspect s) = some result ∧
    (gpuTrace plan orders s.state.world frames.length).map
      (FirstStop.inspect (accept p) (project Shader.view s)) = some (project Shader.view result) := by
  have tape := TimeBridge.projected played
  have hw := (ordered_wasm ok route _ sizes _ wf).2
  have hg := ordered_execution ok route _ sizes _ wf orders valid
  dsimp only [wasmTrace,gpuTrace]
  rw [serial,hw,hg,Option.map_some,Option.map_some,project_trace,← tape,FirstStop.append]
  exact ⟨rfl,rfl,rfl⟩

end WrelaVerify.History
