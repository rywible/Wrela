/- A legal but wrong register graph must not reach either emitter. -/
import WrelaVerify.RankArtifact
import WrelaBackends.LineTile

open WrelaVerify WrelaIR WrelaBackends

private def witness (name : String) : IO (ExecutionPlan × WordRegion × LaneBlock) := do
  let src ← IO.FS.readBinFile s!"../cartridges/examples/{name}.Wrela"
  let .ok plan := ExecutionPlan.compileSource src | throw (IO.userError s!"cannot lower {name}")
  let [r] := plan.regions.filter (fun g => !g.blocks.isEmpty) |
    throw (IO.userError "expected one register region")
  let [b] := r.blocks | throw (IO.userError "expected one register block")
  unless LaneCheck.region r && (WordCode.tiled plan.program plan.regions).toOption.isSome do
    throw (IO.userError "positive control did not tile")
  return (plan,r,b)

private def reject (plan : ExecutionPlan) (r : WordRegion) : IO Unit := do
  let regions := plan.regions.map fun g => if g.name == r.name then r else g
  unless r.wellScoped do throw (IO.userError "fixture has a dangling operand")
  if LaneCheck.region r ||
      (WordCode.wasm plan.program regions).toOption.isSome ||
      (WordCode.wgsl plan.program regions).toOption.isSome ||
      (WordCode.tiled plan.program regions).toOption.isSome then
    throw (IO.userError s!"accepted a displaced register in {r.name}")

private def unsigned : Nat → List WasmInstrV2 → List WasmInstrV2
  | 0, code => code
  | d+1, code => code.map fun
    | .block xs => .block (unsigned d xs)
    | .loop xs => .loop (unsigned d xs)
    | .ifElse a b => .ifElse (unsigned d a) (unsigned d b)
    | .i32GtS => .i32GtU
    | op => op

private def overwrite (reg : String) : Nat → List WgslStmt → List WgslStmt
  | 0, code => code
  | d+1, code => code.map fun
    | .block xs => .block (overwrite reg d xs)
    | .forRange v x y body => .forRange v x y (overwrite reg d body)
    | .ifStmt cond x y => .ifStmt cond (overwrite reg d x) (overwrite reg d y)
    | .letBind name .u32 expr =>
      .letBind name .u32 (if name == reg then .litU32 0 else expr)
    | op => op

private def artifacts (plan : ExecutionPlan) (b : LaneBlock) : IO Unit := do
  let some wasm := decodeAuditWasmV2 (encodeWasmV2 plan.wasm) |
    throw (IO.userError "Wasm did not decode")
  let some shader := decodeWgslText (emitWgslText plan.shader) |
    throw (IO.userError "shader did not decode")
  let accept := fun w s => WordCode.Interval.verified w s plan.regions
  unless accept wasm shader do throw (IO.userError "no contiguous ranking sequence")
  let .ok (tile,_) := WordCode.tiled plan.program plan.regions | throw (IO.userError "no pair")
  let some pair := decodeWgslText (emitWgslText tile) | throw (IO.userError "bad tiled codec")
  let wrongPair := {pair with entries := pair.entries.map fun e =>
      {e with body := overwrite s!"r{b.start}" 32 e.body}}
  unless RankArtifact.pairedRanks pair plan.regions == some true &&
      RankArtifact.pairedRanks wrongPair plan.regions == some false do
    throw (IO.userError "incorrect resident placement check")
  let badW := {wasm with body := unsigned 32 wasm.body}
  let badS := {shader with entries := shader.entries.map fun e =>
      {e with body := overwrite s!"r{b.start}" 32 e.body}}
  let some wrongW := decodeAuditWasmV2 (encodeWasmV2 badW) |
    throw (IO.userError "unsigned comparison should still decode")
  let some wrongS := decodeWgslText (emitWgslText badS) |
    throw (IO.userError "zero fill should still decode")
  if accept wrongW shader || accept wasm wrongS then
    throw (IO.userError "accepted a mutated instruction in the decoded artifact")

def main : IO Unit := do
  let (plan,r,b) ← witness "Rank"
  artifacts plan b
  let .parTopK dom k src dst := b.op | throw (IO.userError "no ranked block")
  let some (.binary .gt true i j) := r.ops[b.start + 3]? |
    throw (IO.userError "missing comparison")
  let some (.binary .lt false x y) := r.ops[b.start + 5]? |
    throw (IO.userError "missing tie comparison")
  reject plan {r with ops := r.ops.set (b.start + 3) (.binary .gt false i j)}
  reject plan {r with ops := r.ops.set (b.start + 5) (.binary .lt false y x)}
  reject plan {r with ops := r.ops.set b.start (.literal 0)}
  let peer := ParStmt.parTopK dom k src {dst with blanket := .world}
  for bad in [{b with op := peer}, {b with inputs := b.inputs.reverse},
      {b with outputs := b.outputs.reverse}, {b with count := b.count-1}] do
    reject plan {r with blocks := [bad]}
  let (plan,r,b) ← witness "Fovea"
  let some root := b.outputs.head? | throw (IO.userError "no butterfly output")
  let some (.binary .add false i j) := r.ops[root]? | throw (IO.userError "missing sum")
  reject plan {r with ops := r.ops.set root (.binary .sub false i j)}
  reject plan {r with ops := r.ops.set root (.binary .add false i i)}
  reject plan {r with blocks := [{b with outputs := b.outputs.reverse}]}
  IO.println "Both register blocks tiled. Ten graph corruptions and three decoded artifact mutations rejected."
