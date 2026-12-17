/- Run through the frontier_secondary_optics integration test. It supplies
   the linked checked BrowserWalk cartridge and a regenerated Wasm commit.
   These are raw terrain/stock queries, not a second film entry. -/
import WrelaLang.DeclSpanParse
import WrelaLang.DeclElab
import WrelaLang.DeclEval

open WrelaCore WrelaLang
set_option maxRecDepth 1000000
set_option maxHeartbeats 0

private def need (b : Bool) (message : String) : IO Unit :=
  unless b do throw (IO.userError message)

private def checked (stage : String) (value : CheckM α) : IO α :=
  match value with
  | .ok a => pure a
  | .error d => throw (IO.userError s!"{stage}: {d.code} {d.message}")

def main (args : List String) : IO Unit := do
  let [source, state] := args | throw (IO.userError "expected linked source and commit")
  let (raw, _) ← checked "linked source parse" (declSpanParse (← IO.FS.readBinFile source))
  let p ← checked "linked source check" (elabDeclProg raw)
  let some l := buildSoaLayout p | throw (IO.userError "no checked layout")
  let mem : Mem := ⟨← IO.FS.readBinFile state, .empty, .empty, .empty, .empty, .empty⟩
  let val := fun (col : String) (i : Nat) => readColU32 l mem s!"field.Valley__{col}" i
  need (val "water" 3740 >= 10 && val "tree_cm" 3740 == 0 &&
    val "drowned_snag" 3740 == 0 && val "tree_cm" 3741 > 20) "not the committed stock control"
  let types := raw.items.filterMap (fun | .typeDecl t => some t | _ => none)
  let sample := fun (name : String) (point : List Int) => do
    let some f := p.steps.find? (·.name == name) | throw (IO.userError s!"missing {name}")
    need (f.snapshot && f.params.length == point.length) s!"wrong query {name}"
    let ctx : EvalCtx := {
      prog := p
      types := types
      lay := l
      mPrev := mem
      locals := (f.params.map Prod.fst).zip (point.map DeclVal.intV)
    }
    let (result, after) := evalTypedExpr 512 ctx mem f.body
    need (after.state == mem.state) "observer modified committed state"
    pure result.asInt
  -- On a mature dry spot the old straight lookup placed the bed at -159
  -- Q8; the actual shared warped chart has it at -120. At -137 both paths
  -- must encounter terrain (tagged t=0). No camera or water-height edit.
  let bank := [0,3639,-137,4108,0,0,0]
  need ((← sample "relief" [0,31748,57844]) == -120 &&
    (← sample "reach" bank) == -2 && (← sample "refl_reach" bank) == -2)
    "secondary sampled a different bed"
  let wetEmpty := [0,303,-268,2680,0,0,0]
  need ((← sample "reach" wetEmpty) > 0 && (← sample "refl_reach" wetEmpty) > 0)
    "physical water without woody stock manufactured a snag"
  let living := [0,1692,-242,2558,0,0,0]
  need ((← sample "reach" living) == -524290 && (← sample "refl_reach" living) == -524290)
    "positive tree no longer blocks the two rays"
  IO.println "Exterior secondary rays share the bed; a wet empty cell stays clear, and a real tree occludes."
