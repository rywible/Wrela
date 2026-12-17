import WrelaVerify.EndToEndV2
import WrelaVerify.ColumnPlan
import WrelaBackends.LaneCode
import WrelaBackends.WasmRegs
import WrelaIR.WordEval
import WrelaIR.LaneCheck
import WrelaVerify.StepChoice

namespace WrelaVerify
open WrelaLang WrelaCore WrelaIR WrelaBackends

/-- A complete direct build. The Wasm proof boundary differs from WGSL. -/
inductive PlanRoute where
  | constantShears
  | orderedColumns
  | wordRegions
  deriving BEq

structure ExecutionPlan where
  route : PlanRoute
  program : ParProg
  wasm : WasmModV2
  shader : WgslModule
  groups : List Nat
  beforeFusion : Nat
  regions : List WordRegion := []

namespace ExecutionPlan

def executable? (plan : ExecutionPlan) : Option ScheduledPar :=
  match plan.route, plan.regions with
  | .wordRegions, first :: rest => some (.words first rest)
  | .wordRegions, [] => none
  | _, [] =>
    if h : plan.program.stmts.flatMap (referenceKernels 8) = [] then
      some (.gates plan.program h)
    else none
  | _, _ => none

private def blocked {α} (span : Span) (message : String) : CheckM α :=
  CheckM.fail "E9100" span message

/-- The device grid and the shader body come from the same checked dispatch. -/
def direct (route : PlanRoute) (program : ParProg) (wasm : WasmModV2)
    (before : Nat) : CheckM ExecutionPlan := do
  let gpu ← Direct.check program
  return ⟨route,program,wasm,gpu.shader,gpu.passes.map (·.groups),before,[]⟩

def ordered (raw : ParProg) : CheckM ExecutionPlan := do
  let tp := raw.prog
  let lay := raw.layout
  let checked ← tp.dynamics.mapM (Columns.lower tp lay)
  let regions := checked.map Columns.Loop.stmts
  let stmts := regions.flatten
  let planned := if (compileTuneConfig raw).fusePasses then
      (applyTuneSchedule { raw with stmts } []).1
    else
      let scheduled := List.zipWith (fun d body =>
        if requestsFusion tp d.name then fuseDispatches body else body) tp.dynamics regions
      { raw with stmts := scheduled.flatten }
  let loops := extractParSimdLoops planned
  unless !stmts.isEmpty && loops.length == stmts.length do
    blocked tp.span "Missing direct loop coverage"
  let wasm := Columns.wasmModule raw checked
  unless wfWasmV2 wasm do blocked tp.span "Invalid direct Wasm module"
  let gpu ← Direct.check planned
  unless lay.holdSlots.isEmpty && 4 ≤ lay.memLayout.stateBytes && Columns.accepts checked gpu do
    blocked tp.span "The scheduled writes do not match the ordered source"
  return ⟨.orderedColumns,planned,wasm,gpu.shader,gpu.passes.map (·.groups),stmts.length,[]⟩

def selectPlan (tp : TypedDeclProg) (lay : SoaLayout) : CheckM ExecutionPlan := do
  let c : CompiledCartridge := ⟨tp, lay, []⟩
  if c.supported && lay.holdSlots.isEmpty then return ← direct .constantShears c.parProg c.wasm tp.dynamics.length
  let raw := lowerToParIR tp lay
  if lay.memLayout.stateBytes >= 2 ^ 30 then blocked tp.span "State exceeds direct address range"
  unless raw.refreshHolds do
    if let .ok result := ordered raw then return result
  let regions ← WordRegion.lowerProgram raw
  let wasm ← WordCode.wasm raw regions
  let shader ← WordCode.wgsl raw regions
  -- Retain the admitted reference graph; specialize only the emitted pair.
  let (wasm,shader) := (StepChoice.artifacts? raw regions wasm).getD (wasm,shader)
  return ⟨.wordRegions, raw, wasm, shader, regions.map (fun r => if r.effect.serial then 1 else wgCount256 (if r.effect.pairs then (r.card+1)/2 else r.card)), regions.length, regions⟩

/-- Check the two concrete artifacts after all schedule decisions. -/
def build (tp : TypedDeclProg) (lay : SoaLayout) : CheckM ExecutionPlan :=
  match selectPlan tp lay with
  | .error d => .error (Site.enrich tp lay d)
  | .ok plan =>
    if wfWasmV2 plan.wasm && wellFormedWgsl plan.shader && plan.executable?.isSome &&
        (plan.regions.all LaneCheck.region &&
          WordCode.Interval.verified plan.wasm plan.shader plan.regions) then .ok plan
    else .error (Site.enrich tp lay {
      code := "E9100",span := tp.span,message := "Artifact failed final structural audit"})

/-- Scalar comparison always uses the unvectorized region emitter.
    Direct schedules carry no regions. Reconstruct the raw ParIR of the
    same checked source before lowering it for this independent baseline. -/
def scalarBaseline (plan : ExecutionPlan) : CheckM (WasmModV2 × List WordRegion) := do
  let p := plan.program
  let regions ← match plan.route with
    | .wordRegions => pure plan.regions
    | .orderedColumns | .constantShears =>
      WordRegion.lowerProgram (lowerToParIR p.prog p.layout)
  return (← WordCode.wasm p regions false,regions)

def checkSource (src : ByteArray) : CheckM TypedDeclProg := do
  let (prog, _) ← declSpanParse src
  elabDeclProg prog

def compileSource (src : ByteArray) : CheckM ExecutionPlan :=
  match checkSource src with
  | .error d => .error d
  | .ok tp =>
    match buildSoaLayout tp with
    | none => blocked tp.span "Missing layout"
    | some lay => build tp lay

end ExecutionPlan
end WrelaVerify
