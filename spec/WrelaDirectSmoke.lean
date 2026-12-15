/- Edit-loop check of the direct WGSL machine. Keep imports below the
   refinement theorem so a broken interpreter can run as a negative control. -/
import WrelaVerify.DirectMachine
import WrelaLang
import WrelaIR

open WrelaVerify.Shader WrelaLang WrelaIR WrelaBackends

private def demo :=
  "world Pulse { index I = fin(35); clock fast = @1x;
    field x[I] : i32 = 1;
    dynamics rise @fast (locality: 0, rewind: landauer) {
      for i: I { shear x[i] += 7; }
    }
  }"

def main : IO Unit := do
  let .ok (raw,_) := declSpanParse demo.toUTF8 | throw (IO.userError "direct parse")
  let .ok prog := elabDeclProg raw | throw (IO.userError "direct elab")
  let some lay := buildSoaLayout prog | throw (IO.userError "direct layout")
  let some col := lay.findCol "field.x" | throw (IO.userError "direct column")
  let p := (applyTuneSchedule (lowerToParIR prog lay) []).1
  let .ok d := Direct.check p | throw (IO.userError "direct translation")
  let text := emitWgslText d.shader
  let some shader := decodeWgslText text | throw (IO.userError "direct decode")
  let bad := text.replace "cur +" "cur -"
  let some wrong := decodeWgslText bad | throw (IO.userError "mutation decode")
  let orders := d.passes.map (fun pass =>
    ((List.range (pass.groups * 256)).map (BitVec.ofNat 32)).reverse) ++ [[(0 : Word)]]
  let mut m := initDeclMem prog lay
  let mut heap := view m
  for t in [:2] do
    let some h := execute shader.entries orders heap | throw (IO.userError "wrong shader step")
    let some fault := execute wrong.entries orders heap | throw (IO.userError "mutation diverged before comparison")
    m := (evalDeclStep prog lay m).1
    for i in [:35] do
      let addr := BitVec.ofNat 32 (col.off / 4 + i)
      let expected := some (BitVec.ofNat 32 (1 + (t+1) * 7))
      if view m addr != expected then throw (IO.userError "reference changed")
      if h addr != expected then throw (IO.userError "wrong shader step")
      if fault addr == expected then throw (IO.userError "missed changed operator")
    if h 0 != some (BitVec.ofNat 32 (t+1)) then throw (IO.userError "wrong shader step")
    heap := h
  IO.println "Decoded direct shader matched both commits and rejected subtraction."
