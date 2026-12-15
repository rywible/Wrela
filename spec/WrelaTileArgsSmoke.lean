/- Exercise the literal table using a typed program with local ranking.
   The replacement score equals another source occurrence. -/
import WrelaVerify.TileOperands
import WrelaVerify.RankArtifact

open WrelaBackends WrelaBackends.TileArgs WrelaVerify

private def witness (src : String) : IO (WgslModule × Package) := do
  let .ok plan := ExecutionPlan.compileSource src.toUTF8 | throw (IO.userError "cannot lower Rank")
  let .ok (tile,_) := WordCode.tiled plan.program plan.regions | throw (IO.userError "missing pair")
  let .ok p := prepare plan.regions tile | throw (IO.userError "missing operands")
  unless p.words.size > 1 && valid tile p &&
         RankArtifact.pairedRanks p.code plan.regions == some true do
    throw (IO.userError "operand control lost ranking certificate")
  let some sh := decodeWgslText (emitWgslText p.code) | throw (IO.userError "WGSL decode")
  unless valid tile {p with code := sh} do throw (IO.userError "cannot specialize decoded shader")
  return (tile,p)

private def reject (title : String) (m : WgslModule) (p : Package) : IO Unit := do
  unless wellFormedWgsl p.code && (decodeWgslText (emitWgslText p.code)).isSome do
    throw (IO.userError s!"{title} lost structural validity")
  if valid m p then throw (IO.userError s!"accepted {title}")

private def change (p : Package) (f : String → Nat → WgslStmt) : Package :=
  let es := Id.run (entries (fun
    | .letBind name .u32 (.index "tile_words" (.litU32 j)) => pure (f name j)
    | s => pure s) p.code)
  {p with code := {p.code with entries := es}}

private def tokenChecks : IO Unit := do
  let bad := ["f32","f16","f64","vec2<f","vec3<f","vec4<f","mat2x","mat3x","mat4x",
              "sin(","cos(","sqrt(","pow("]
  for pat in bad do
    for s in [pat,"aa" ++ pat,pat ++ "_a","0a" ++ pat ++ "0","π" ++ pat ++ "ω"] do
      if wgslTokZeroFloat s || WgslScan.token s || wgslTextZeroFloatAudit ("a " ++ s ++ " b") then
        throw (IO.userError s!"illegal token accepted {s}")
  for s in ["","u32","v0","workgroupBarrier","vec4<u32>","f3","vec2<i32>","cosine"] do
    unless wgslTokZeroFloat s && WgslScan.token s && wgslTextZeroFloatAudit ("a " ++ s ++ " b") do
      throw (IO.userError s!"legal token rejected {s}")

def main : IO Unit := do
  tokenChecks
  let src ← IO.FS.readFile "../cartridges/examples/Rank.Wrela"
  let (m,p) ← witness src
  let (_,q) ← witness (src.replace "(3, 7, 7" "(7, 7, 7")
  unless emitWgslTokens p.code == emitWgslTokens q.code && p.words != q.words do
    throw (IO.userError "same-value edit changed the shape or lost a value")
  reject "stale payload" m q
  reject "missing word" m {p with words := p.words.pop}
  reject "surplus word" m {p with words := p.words.push 7}
  reject "out of range" m {p with words := p.words.setIfInBounds 0 (2^32)}
  reject "wrong index" m (change p fun name i => reference name (i+1))
  reject "alias" m (change p fun name _ => reference name 0)
  reject "wrong value" m (change p fun name _ => .letBind name .u32 (.litU32 0))
  let wrong := p.code.storageBindings.take 5 ++ [{binding with access := .readWrite}]
  reject "writable" m {p with code := {p.code with storageBindings := wrong}}
  IO.println s!"{p.words.size} immutable words. Eight decoded operand faults rejected."
