/- Offline derivative programs have their own ABI. Both schedules are built
   from one checked primal. Neither adds an instruction to the world. -/
import WrelaVerify.ExecutionPlan
import WrelaVerify.Residue
import WrelaVerify.SpectralAD
import WrelaIR.WordAdjoint

namespace WrelaVerify.AdjointPlan
open WrelaCore WrelaIR WrelaLang WrelaBackends

structure Bundle where
  source : ExecutionPlan
  code : WordAdjoint.Plan
  auxiliary : ParProg
  terminal : Thunk (CheckM ExecutionPlan)
  reverse : Thunk (CheckM ExecutionPlan)

def artifact (pp : ParProg) (rs : List WordRegion) : CheckM ExecutionPlan := do
  let wasm ← WordCode.wasm pp rs
  let shader ← WordCode.wgsl pp rs
  let groups := rs.map fun r => wgCount256 r.card
  let plan : ExecutionPlan := ⟨.wordRegions,pp,wasm,shader,groups,rs.length,rs⟩
  unless wfWasmV2 wasm && wellFormedWgsl shader && plan.executable?.isSome do
    CheckM.fail "E9114" pp.prog.span "Invalid reverse artifacts"
  return plan

theorem artifact_decodes {pp : ParProg} {rs : List WordRegion} {plan : ExecutionPlan}
    (ok : artifact pp rs = .ok plan) :
    decodeWgslText (emitWgslText plan.shader) = some plan.shader ∧
    passesBinaryAuditV2 (encodeWasmV2 plan.wasm) = true ∧
    decodeAuditWasmV2 (encodeWasmV2 plan.wasm) = some plan.wasm := by
  simp only [artifact,bind,Except.bind,pure,Except.pure] at ok
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  split at ok <;> try contradiction
  next wf =>
    simp only [Bool.and_eq_true] at wf
    injection ok with eq
    subst plan
    have ⟨hd,ha⟩ := decode_encode_wasmV2 _ wf.1.1
    exact ⟨decode_emit_wgsl _ wf.1.2,ha,hd⟩

def build (c : ExecutionPlan) : CheckM Bundle := do
  let [probe] := c.program.prog.probes |
    CheckM.fail "E9114" c.program.prog.span "Expected one loss probe"
  let transformed ← adTransformParIR c.program probe.name .offlineDistill false
  let some code := transformed.executable |
    CheckM.fail "E9114" c.program.prog.span "An executable integral reverse schedule is required"
  let some pp := WordAdjoint.auxiliary code.storage c.program |
    CheckM.fail "E9114" c.program.prog.span "Invalid adjoint layout"
  return ⟨c,code,pp,Thunk.mk fun _ => artifact pp [code.seed],
    Thunk.mk fun _ => artifact pp [code.undo,code.vjp]⟩

theorem fixed_storage (b : Bundle) :
    let s := b.code.storage
    s.bytes = 64 + (2*s.inputs.length+4)*(s.samples*32)*4 := by rfl

end WrelaVerify.AdjointPlan
