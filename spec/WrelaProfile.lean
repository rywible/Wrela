/- Development profiler for the C2 matrix. Time the same reference functions as
   the worker, on one closed cartridge and the same entering state. Never use
   these timings in place of the full wall-time hardware qualification. -/
import WrelaVerify.ExecutionPlan
import WrelaBackends.TileArgs
import Lean.Data.Json

open WrelaLang WrelaCore WrelaIR WrelaVerify WrelaBackends
open Lean (Json toJson)

private def logTime (tick : Nat) (stage : String) (ns : Nat) : IO Unit := do
  let out ← IO.getStdout
  out.putStrLn (Json.mkObj [("tick", toJson tick), ("stage", toJson stage), ("ns", toJson ns)]).compress
  out.flush

@[noinline] private def timed {α} (tick : Nat) (stage : String) (compute : Unit → α) : IO α := do
  let start ← IO.monoNanosNow
  let result := compute ()
  let stop ← IO.monoNanosNow
  logTime tick stage (stop - start)
  return result

private def shaderStats (i : Nat) (label : String) (m : WgslModule) : IO Unit := do
  let valid ← timed i (label ++ "-wf") fun _ => wellFormedWgsl m
  unless valid do throw (IO.userError s!"invalid {label} shader")
  let text ← timed i (label ++ "-text") fun _ => emitWgslText m
  let clean ← timed i (label ++ "-text-audit") fun _ => wgslTextZeroFloatAudit text
  unless clean do throw (IO.userError s!"invalid {label} text")
  let hash ← timed i (label ++ "-fnv") fun _ => stateHashBytes text.toUTF8
  IO.println (Json.mkObj [("shader", toJson label), ("bytes",toJson text.utf8ByteSize),
      ("fnv", toJson hash.toNat)]).compress

private def emission (plan : ExecutionPlan) (i : Nat) : IO Unit := do
  shaderStats i "ordinary" plan.shader
  let .ok (m,_) ← timed i "tiled" (fun _ => WordCode.tiled plan.program plan.regions)
    | throw (IO.userError "no paired route")
  let .ok package ← timed i "prepare" (fun _ => TileArgs.prepare plan.regions m)
    | throw (IO.userError "failed operand specialization")
  shaderStats i "paired" package.code

def main (args : List String) : IO Unit := do
  let emit := args.head? == some "--emission"
  let [path, count] := if emit then args.drop 1 else args
    | throw (IO.userError "usage: wrela-profile [--emission] CLOSED.Wrela COUNT")
  let some ticks := count.toNat? | throw (IO.userError "invalid tick count")
  if ticks == 0 then throw (IO.userError "expected at least one transition")
  let src ← IO.FS.readBinFile path
  let .ok plan ← timed 0 "compile" (fun _ => ExecutionPlan.compileSource src) |
    throw (IO.userError "direct compilation failed")
  if emit then
    for i in [:ticks] do emission plan (i+1)
    return
  let p := plan.program
  let some schedule := plan.executable? | throw (IO.userError "no executable schedule")
  let some decoded ← timed 0 "encode-decode" (fun _ => decodeAuditWasmV2 (encodeWasmV2 plan.wasm)) |
    throw (IO.userError "Wasm audit failed")
  let mut m ← timed 0 "init" (fun _ => initDeclMem p.prog p.layout)
  for i in [:ticks] do
    let before := m
    let step := i+1
    let some clock := tickLens.read before | throw (IO.userError "invalid clock")
    let expected ← timed step "typed" (fun _ => (evalDeclStep p.prog p.layout before).1)
    let .ok scheduled ← timed step "scheduled" (fun _ => schedule.step before) |
      throw (IO.userError "failed schedule")
    unless ExecutionPlan.sameFrame scheduled expected do throw (IO.userError s!"ParIR mismatch step {step}")
    let audited ← timed step "audit-wasm" (fun _ =>
      ExecutionPlan.evalDecoded decoded p.layout.memLayout before clock.toNat plan.loopBudget)
    unless ExecutionPlan.sameFrame audited expected do throw (IO.userError s!"Wasm mismatch step {step}")
    let laws ← timed step "laws" (fun _ => evalLaws p.prog p.layout expected)
    let probes ← timed step "probes" (fun _ => evalProbes p.prog p.layout expected)
    let key ← timed step "hash" (fun _ => stateHashBytes expected.state)
    let abi ← timed step "manifest" (fun _ => buildCartridgeManifest p.prog p.layout)
    IO.println (Json.mkObj [("step", toJson step), ("abiHash", toJson abi.abiHash.toNat), ("laws", toJson laws),
      ("probes", toJson (probes.map Prod.fst)), ("stateHash", toJson key.toNat)]).compress
    m := expected
