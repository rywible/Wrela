/- Fast source-level counterexamples. Run directly in the Lean interpreter
   after building the affected proof module. The CLI and hardware suites
   exercise native code separately. -/
import WrelaVerify.SourceLaws
import WrelaLang.DeclModule

open WrelaLang WrelaVerify

private def requireLaw (src : String) (expected : Bool) : IO Unit := do
  let .ok p := ExecutionPlan.checkSource src.toUTF8 | throw (IO.userError "Cohort did not elaborate")
  let some lay := buildSoaLayout p | throw (IO.userError "Cohort layout missing")
  let [law] := p.laws | throw (IO.userError "expected one law")
  if law.name != "shared" || certifyLaw p lay law != expected then
    throw (IO.userError s!"unexpected proof result for {law.name}, expected {expected}")
  if Projection.certifySheaf p lay law.name 0 then
    throw (IO.userError "one enrollment step cannot certify this recurrence")

private def requireLedger (src : String) (expected : Bool) : IO Unit := do
  let .ok p := ExecutionPlan.checkSource src.toUTF8 | throw (IO.userError "Ledger did not elaborate")
  let some lay := buildSoaLayout p | throw (IO.userError "Ledger layout missing")
  let [law] := p.laws | throw (IO.userError "expected one energy law")
  if law.name != "closed" || Ledger.certify p lay law.name != expected ||
      certifyLaw p lay law != expected then
    throw (IO.userError s!"unexpected ledger result, expected {expected}")

private def requireConduction (world physics : String) (expected : Bool) : IO Unit := do
  let .ok (root,_) := declSpanParseUnit "<root>" world.toUTF8
    | throw (IO.userError "Conduction did not parse")
  let .ok (dep,_) := declSpanParseUnit "std/physics.Wrela" physics.toUTF8 (world.utf8ByteSize+1)
    | throw (IO.userError "physics did not parse")
  let .ok src := monomorphizeWorld {entryPath := root.path, units := [dep,root]}
    | throw (IO.userError "Conduction did not link")
  let .ok p := elabDeclProg src | throw (IO.userError "Conduction did not elaborate")
  let some lay := buildSoaLayout p | throw (IO.userError "Conduction layout missing")
  let [law] := p.laws | throw (IO.userError "expected one heat law")
  if law.name != "closed" || Ledger.certify p lay law.name != expected || !certifySum p lay law then
    throw (IO.userError s!"unexpected heat law result, expected integer conservation {expected}")

def main : IO Unit := do
  let src ← IO.FS.readFile "../cartridges/examples/Cohort.Wrela"
  requireLaw src true
  requireLaw (src.replace "= 47;" "= at(0, 47);") false
  requireLaw (src.replace "for slot: Slot { spawn Member(1); }" "") false
  IO.println "Cohort proved. Unequal roles, inactive pool and premature recurrence rejected."
  let ledger ← IO.FS.readFile "../cartridges/examples/Ledger.Wrela"
  requireLedger ledger true
  requireLedger (ledger.replace "heat[a] + paid;" "heat[a] + paid + 1;") false
  requireLedger (ledger.replace "4, 0, stock[a]" "4, 0, demand[a]") false
  IO.println "Ledger proved. Extra credit and wrong funding source rejected."
  let heat ← IO.FS.readFile "../cartridges/examples/Conduction.Wrela"
  let physics ← IO.FS.readFile "../cartridges/std/physics.Wrela"
  requireConduction heat physics true
  requireConduction heat (physics.replace ">> 5" ">> 4") false
  IO.println "Conduction proved. Overdraft retains the modular sum only."
