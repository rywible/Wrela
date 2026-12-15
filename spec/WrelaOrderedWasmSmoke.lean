/- C3.2. The vector and tail have separate load displacements. Mutating
   one must leave the other group intact. Compare after binary decoding. -/
import WrelaVerify.PlanLowering

open WrelaVerify WrelaVerify.Shader WrelaLang WrelaIR WrelaBackends WrelaCore

private def witness := "world Width {
  index I = fin(7); clock fast = @1x;
  field x[I] : i32 = 0;
  field y[I] : i32 = 1;
  dynamics mix @fast (locality: 0, rewind: landauer) {
    for i: I { shear x[i] += y[i]; shear y[i] ^= x[i]; }
  }
}"

inductive Fault where
  | none | vector | tail
  deriving BEq, Repr

private def redirect (f : Fault) (src dst : Nat) : WasmInstrV2 → WasmInstrV2
  | .v128Load al o => .v128Load al (if f == .vector && o == src then dst else o)
  | .i32Load al o => .i32Load al (if f == .tail && o == src then dst else o)
  | op => op

def main : IO Unit := do
  let .ok tp := ExecutionPlan.checkSource witness.toUTF8 | throw (IO.userError "ordered source")
  let some lay := buildSoaLayout tp | throw (IO.userError "layout")
  let .ok p := ExecutionPlan.build tp lay | throw (IO.userError "lower")
  unless p.route == .orderedColumns do throw (IO.userError "wrong mixed route")
  let some x := lay.findCol "field.x" | throw (IO.userError "missing x")
  let some y := lay.findCol "field.y" | throw (IO.userError "missing y")
  for variant in [ {y with bytes := 0}, {y with elemMult := 2},
      {y with bytes := 0, off := x.off} ] do
    let malformed := {lay with columns := lay.columns.map (fun c =>
      if c.colName == y.colName then variant else c)}
    if (ExecutionPlan.ordered (lowerToParIR tp malformed)).toOption.isSome then
      throw (IO.userError s!"accepted inconsistent field.y layout {reprStr variant}")
  let mut m := initDeclMem tp lay
  let a : Array Word := #[0xffffffff,0,0x7fffffff,1,2,3,4]
  let b : Array Word := #[1,0x1234,2,0x80000000,9,0xfffffffe,6]
  for i in [:7] do
    m := writeSoaVal 16 [] lay m "field.x" .i32 i (.intV a[i]!.toInt)
    m := writeSoaVal 16 [] lay m "field.y" .i32 i (.intV b[i]!.toInt)
  let reference := view (evalDeclStep tp lay m).1
  for f in [Fault.none,.vector,.tail] do
    let body := p.wasm.body.map fun
      | .loop ops => .loop (ops.map (redirect f y.off x.off))
      | op => op
    let bytes := encodeWasmV2 { p.wasm with body }
    let some w := decodeAuditWasmV2 bytes | throw (IO.userError "decode")
    let actual := view (evalWasmV2Step w lay.memLayout m 0)
    let mut failures := #[]
    for i in [:7] do
      let u := BitVec.ofNat 32 (x.off / 4 + i)
      let v := BitVec.ofNat 32 (y.off / 4 + i)
      let value := a[i]! + b[i]!
      unless reference u == some value && reference v == some (b[i]! ^^^ value) do
        throw (IO.userError s!"wrong reference at lane {i}")
      if actual u != reference u || actual v != reference v then
        failures := failures.push i
    let expected := match f with
      | .none => #[]
      | .vector => #[0,1,2,3]
      | .tail => #[4,5,6]
    unless expected == failures do
      throw (IO.userError s!"{reprStr f} tick 1 expected {expected} got {failures}")
    IO.println s!"{reprStr f} tick 1 divergent indices {failures}"
