/- Verify a configured pure step against the *unchanged* full schedule.
   From spec/: lake env lean -j1 --run WrelaStepChoiceSmoke.lean -/
import WrelaVerify.ExecutionPlan
import WrelaVerify.StepChoice

open WrelaCore WrelaLang WrelaIR WrelaVerify WrelaBackends

private def demand (ok : Bool) (reason : String) : IO Unit :=
  unless ok do throw (IO.userError s!"step choice: {reason}")

private def checked (stage : String) (r : CheckM α) : IO α :=
  match r with
  | .ok a => pure a
  | .error d => throw (IO.userError s!"{stage}: {d.code} {d.message}")

private def source : String := r#"
world Configured {
  index Lane = fin(8);
  clock fast = @1x;
  field amount[Lane] : i32 = 3 @world;
  step calc(i:i32)->i32 {
    if 0==0 { (i*9+101)/(1+(i&3)) } else { (i*7+13)/(2+(i&7)) }
  }
  dynamics test_step @fast (locality: 0, rewind: none) {
    for l:Lane { store amount[l] = calc(amount[l]); }
  }
  probe utility @fast { reduce(+,0,for l:Lane => amount[l]); }
}
"#

private def allBytes (a b : Mem) : Bool :=
  a.state == b.state && a.input == b.input && a.output == b.output &&
  a.table == b.table && a.evalSeg == b.evalSeg && a.scratch == b.scratch

private def verify (condition : String) (changed : Bool) (mixed := false) (touch := false) : IO (ByteArray × ByteArray) := do
  let text := if mixed then
    let relay := r#"
  clock slow = @4x;
  field echo[Lane] : i32 = 0 @world;
  dynamics slow_tick @slow (locality: 0, rewind: none) {
    for l:Lane { store echo[l] = hold(amount[l])<tap>; }
  }
  probe utility"#
    source.replace "  probe utility" (relay.replace "<tap>" (if touch then " + calc(3)" else ""))
  else source
  let plan ← checked "compile" (ExecutionPlan.compileSource (text.replace "0==0" condition).toUTF8)
  demand (plan.route == .wordRegions) "fixture did not use the word path"
  let p := plan.program
  let rs ← checked "full graph" (WordRegion.lowerProgram p)
  let shape := fun (xs : List WordRegion) => xs.map fun r => (r.ops,r.writes)
  demand (shape rs == shape plan.regions) "ordinary AD and reference graph changed"
  let full ← checked "full Wasm" (WordCode.wasm p rs)
  let normal ← checked "full shader" (WordCode.wgsl p rs)
  let selected := StepChoice.specialize? p rs
  demand (selected.isSome == changed) "specialized a dynamic equality or ignored a static one"
  let some step := p.prog.steps.find? (·.name == "calc") | throw (IO.userError "step missing")
  demand (StepChoice.body? {step with snapshot := true}).isNone "snapshot unexpectedly eligible"
  let some out := selected.getD rs |>.head? | throw (IO.userError "no selected region")
  let some before := rs.head? | throw (IO.userError "no full region")
  if mixed then
    let n := rs.length - p.layout.holdSlots.length
    demand (p.layout.holdSlots.length == 1 && shape (rs.drop n) == shape ((selected.getD rs).drop n))
      "proposal touched the hold refresh suffix"
  if changed then
    demand ((StepChoice.splice before {out with period := out.period+1}).isNone &&
      (StepChoice.splice before {out with effect := {out.effect with serial := true}}).isNone &&
      (StepChoice.splice before {out with writes := out.writes.map (fun (a,b) => (a+4,b))}).isNone)
      "a candidate changed period, serial policy or destination"
    let src := before.ops
    demand ((StepChoice.splice before {out with ops := .load 4294967292 :: src}).isNone)
      "an oversized graph passed"
  let candidate := selected.getD rs
  let expected ← checked "configured shader" (WordCode.wgsl p candidate)
  let code := encodeWasmV2 plan.wasm
  let old := encodeWasmV2 full
  demand (if changed then code.size < old.size else code == old) "wrong encoded size comparison"
  demand (emitWgslText plan.shader == emitWgslText expected &&
    (emitWgslText expected != emitWgslText normal) == changed) "shader not derived from the same selection"
  let some newW := decodeAuditWasmV2 code | throw (IO.userError "configured audit")
  let some oldW := decodeAuditWasmV2 old | throw (IO.userError "baseline audit")
  let some schedule := plan.executable? | throw (IO.userError "missing schedule")
  let mut m := initDeclMem p.prog p.layout
  for i in [:8] do
    let typed := (evalDeclStep p.prog p.layout m).1
    let .ok scheduled := schedule.step m | throw (IO.userError "schedule failure")
    let .ok alternative := WordRegion.executeSchedule candidate m | throw (IO.userError "selected region failure")
    let tick := (tickLens.read m).map BitVec.toNat |>.getD 0
    let replay := fun w => ExecutionPlan.evalDecoded w p.layout.memLayout m tick plan.loopBudget
    demand (allBytes (replay oldW) (replay newW) && allBytes scheduled alternative &&
      ExecutionPlan.sameFrame typed scheduled && ExecutionPlan.sameFrame typed (replay newW))
      s!"schedule/typed/decoded mismatch at step {i}"
    m := typed
  return (code,m.state)

def main : IO Unit := do
  let yes ← verify "0==0" true
  let no ← verify "0==1" true
  demand (yes.1 != no.1 && yes.2 != no.2) "literal edit reused its old selected artifact or state"
  let _ ← verify "i==0" false
  let _ ← verify "0==0" true true
  let _ ← verify "0==0" false true true
  let invalid := source.replace "(i*7+13)/(2+(i&7))" "missing(i)"
  demand (!(ExecutionPlan.compileSource invalid.toUTF8).isOk) "inadmissible dead arm accepted"
  IO.println "Configured pure step: both branches, clock isolation, dynamic fallback, dead-arm rejection and full-memory audit parity."
