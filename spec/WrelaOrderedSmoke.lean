/- C3.2. Fusing and splitting must preserve the source's same-lane order.
   A second read of frozen x0 has the right shape and the wrong value. -/
import WrelaVerify.OrderedArtifact

open WrelaVerify WrelaVerify.Shader WrelaLang WrelaIR WrelaBackends WrelaCore

private def source (ty : String) (fused frozen : Bool) : String :=
  "world Ordered { index I = fin(35); clock base = @1x;
    field x[I] : " ++ ty ++ " = 3;
    field y[I] : " ++ ty ++ " = 5;
    field x0[I] : " ++ ty ++ " = 3;
    dynamics shift @base (locality: 0, rewind: landauer) {
      for i: I { shear x[i] += y[i]; shear y[i] ^= " ++
    (if frozen then "x0" else "x") ++ "[i]; }
    } " ++ (if fused then "tune generic { shift: fuse; } " else "") ++ "}"

private def demand (m : Heap) (x y : SoaColumn) (a b t : Word) : IO Unit := do
  for i in [:35] do
    for (c,v) in [(x,a),(y,b)] do
      let actual := m (BitVec.ofNat 32 (c.off / 4 + i))
      unless actual == some v do
        throw (IO.userError s!"tick {t.toNat} {c.colName}[{i}] expected {v} got {reprStr actual}")
  unless m 0 == some t do throw (IO.userError "bad tick")

private def check (ty : String) (fused frozen : Bool) : IO Unit := do
  let .ok tp := ExecutionPlan.checkSource (source ty fused frozen).toUTF8
    | throw (IO.userError s!"bad {ty} ordered source")
  let some l := buildSoaLayout tp | throw (IO.userError "missing layout")
  let .ok p := ExecutionPlan.build tp l | throw (IO.userError "failed build")
  unless p.route == .orderedColumns && p.groups == (if fused then [1] else [1,1]) do
    throw (IO.userError "wrong ordered schedule")
  let .ok ls := tp.dynamics.mapM (Columns.lower tp l) | throw (IO.userError "ordered checker")
  let .ok code := Direct.check p.program | throw (IO.userError "ordered artifact")
  let [a,b] := code.passes.flatMap Direct.Dispatch.writes | throw (IO.userError "expected two operations")
  let one := { code.first with first := b, rest := [a] }
  let reordered := { code with first := one, rest := [] }
  let shifted := { code with first := { code.first with first := { a with dst := a.dst+1 } } }
  unless Columns.accepts ls code && reordered.valid &&
      !Columns.accepts ls reordered && !Columns.accepts ls shifted do
    throw (IO.userError "missed a changed schedule or base")
  let overlap := { b with dst := a.dst+1, rhs := .bits 3 }
  let left : Direct.Dispatch := ⟨a,[],1⟩
  let right : Direct.Dispatch := ⟨overlap,[],1⟩
  let beforeSplit : Direct.Dispatch := ⟨a,[overlap],1⟩
  unless left.valid && right.valid && !beforeSplit.valid do
    throw (IO.userError "missed a cross-dispatch alias")
  let shadow := ExecutionPlan.shadowOrderedJoins ls code
  unless shadow.isSome == !fused do throw (IO.userError "wrong shadow eligibility")
  let mutation := { code with first := { code.first with first := { a with rhs := .bits 99 } } }
  unless mutation.valid && (ExecutionPlan.shadowOrderedJoins ls mutation).isNone do
    throw (IO.userError "shadow accepted a structurally valid changed operand")
  let oversized := { code with rest := List.replicate 64 code.first }
  unless (ExecutionPlan.shadowOrderedJoins ls oversized).isNone do
    throw (IO.userError "shadow exceeded pass limit")
  if let some proposal := shadow then
    unless proposal.index == 0 && proposal.code.passes.length == 1 do
      throw (IO.userError "wrong shadow choice")
  let some x := l.findCol "field.x" | throw (IO.userError "missing x")
  let some y := l.findCol "field.y" | throw (IO.userError "missing y")
  let some shader := decodeWgslText (emitWgslText p.shader) | throw (IO.userError "decode")
  let orders := p.groups.map (fun n => (grid (n * 256)).reverse) ++ [[(0 : Word)]]
  let some start := tickLens.write (initDeclMem tp l) (BitVec.ofNat 32 (2^32-1))
    | throw (IO.userError "set tick")
  let mut m := start
  let mut h := view m
  let mut a : Word := 3
  let mut b : Word := 5
  for t in [:3] do
    let some next := execute shader.entries orders h | throw (IO.userError "execution")
    m := (evalDeclStep tp l m).1
    a := a + b
    b := b ^^^ (if frozen then 3 else a)
    if t == 0 && (a != 8 || b != (if frozen then 6 else 13)) then
      throw (IO.userError "wrong first witness")
    demand (view m) x y a b (BitVec.ofNat 32 t)
    demand next x y a b (BitVec.ofNat 32 t)
    if let some proposal := shadow then
      let gridOrders := proposal.code.passes.map (fun pass => (grid (pass.groups * 256)).reverse)
        ++ [[(0 : Word)]]
      let some actual := executeText (emitWgslText proposal.code.shader) gridOrders h |
        throw (IO.userError "shadow shader decoding or execution failed")
      demand actual x y a b (BitVec.ofNat 32 t)
    h := next

def main : IO Unit := do
  for ty in ["i32","u32"] do
    for fused in [false,true] do
      check ty fused false
      check ty fused true
  IO.println "Ordered 35 x 3 matched, including padded ids, tick wrap and the changed operand."
