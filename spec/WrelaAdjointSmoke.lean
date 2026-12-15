/- Execute the checked reverse schedule with an active clamp and a tail.
   Force a tape error after recovery, before the actual VJP reads it. -/
import WrelaVerify.PlanLowering
import WrelaVerify.AdjointPlan

open WrelaVerify WrelaIR WrelaLang WrelaCore

def main : IO Unit := do
  let src := "world Clamp {
    index I = fin(1); clock fast = @1x;
    field x[I] : i32 = -3; field p[I] : i32 = 2;
    field g[I] : i32 = 3;
    dynamics mix @fast (locality: 0, rewind: landauer) {
      for i: I {
        shear p[i] += 4 - clamp(g[i]*x[i],-16,16);
        shear x[i] += p[i];
      }
    }
    probe loss { reduce(+, 0, for i: I => x[i]*x[i]); }
  }"
  let .ok c := ExecutionPlan.compileSource src.toUTF8 | throw (IO.userError "forward")
  for wrong in [adTransformParIR c.program "loss" .offlineDistill true,
                adTransformParIR c.program "loss" (.agentInternal "I") true,
                adTransformParIR c.program "other" .offlineDistill false] do
    if wrong.isOk then throw (IO.userError "unowned derivative")
  let .ok b := AdjointPlan.build c | throw (IO.userError "transform")
  let d := b.code
  for n in [1,1000,1000000] do
    let .ok ad := adTransformParIR c.program "loss" .offlineDistill false n | throw (IO.userError "horizon")
    unless ad.tapeBitsPerStep == 1 && ad.executable.isSome &&
        adAuxMemoryBytes ad == (WordAdjoint.memory d.storage).totalBytes do
      throw (IO.userError "tape storage")
  for z in [0,-1,1,-2147483648,(2 : Int)^240,-((2 : Int)^240),WrelaIR.Residue.modulus/2] do
    unless WrelaIR.Residue.decode (WrelaIR.Residue.encode z) == some z do
      throw (IO.userError "signed reconstruction")
  if (WrelaIR.Residue.decode ((WrelaIR.Residue.encode 1).set 0 65535)).isSome then
    throw (IO.userError "non-residue accepted")
  let some e := WordAD.check c.program c.regions 2 | throw (IO.userError "rational lift")
  let some expected := WordAdjoint.expected d.storage e | throw (IO.userError "lift range")
  let initial := initDeclMem c.program.prog c.program.layout
  let some start := WordAdjoint.start d.storage e.finalState | throw (IO.userError "layout")
  let .ok seed := WordRegion.executeSchedule [d.seed] start | throw (IO.userError "terminal")
  let .ok step := WordRegion.executeSchedule [d.undo,d.vjp] seed | throw (IO.userError "step 1")
  let some before := WordRegion.execute d.undo step | throw (IO.userError "step 2")
  let lens := MemLens.u32Lens .state d.storage.mask
  unless lens.read before == some 1 && lens.read step == some 0 && d.tapeBits == 1 do
    throw (IO.userError "mask changed")
  for corrupt in [false,true] do
    let some entering := lens.write before (if corrupt then 0 else 1) | throw (IO.userError "edit")
    let .ok out := WordRegion.executeSchedule [d.vjp] entering | throw (IO.userError "pullback")
    let got := WordAdjoint.readback d initial out.state
    if corrupt then
      let fault := (MemLens.u32Lens .state d.storage.fault).read out
      unless got.isNone && fault == some 1 do throw (IO.userError "undetected mask error")
    else unless got == some (3,expected) do throw (IO.userError s!"{reprStr got} vs {reprStr expected}")
  IO.println s!"2 steps, {d.tapeBits} active bit, detected corrupt tape, {reprStr expected}"
