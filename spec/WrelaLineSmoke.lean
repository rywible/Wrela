/- C3.4. Exercise the checked line register file and reject operand
   changes made after lowering but before the SRAM dispatch. -/
import WrelaVerify.PlanLowering
import WrelaVerify.LineAccess

open WrelaVerify WrelaLang WrelaIR WrelaBackends WrelaCore

def main : IO Unit := do
  let src ← IO.FS.readBinFile "../crates/wrela-cli/tests/fixtures/regions/Interval.Wrela"
  let .ok p := ExecutionPlan.compileSource src | throw (IO.userError "cannot lower interval")
  let .ok plan := WordCode.linePlan p.program p.regions | throw (IO.userError "missing line")
  let .ok (shader,groups) := WordCode.tiled p.program p.regions |
    throw (IO.userError "no line tile")
  unless groups == [(2,4096),(1,4)] && wellFormedWgsl shader &&
      decodeWgslText (emitWgslText shader) == some shader do
    throw (IO.userError "incorrect dispatch or WGSL")
  let g := plan.gather
  let some stock := p.program.layout.findCol "field.stock" | throw (IO.userError "no inventory")
  unless g.card == 257 && g.width == 5 && g.writes.map Prod.fst == [stock.off] do
    throw (IO.userError "changed witness")
  let mut m := initDeclMem p.program.prog p.program.layout
  if ok : LineAccess.valid g then
    for t in [:2] do
      let row := fun i off => if off == stock.off then
          ((MemLens.u32Lens .state (off + 4*i)).read m).getD 0xffffffff else 0xffffffff
      let next := (evalDeclStep p.program.prog p.program.layout m).1
      for i in [:g.card] do
        let got := LineRegs.tick g ok row i stock.off
        let want := if i == (if t == 0 then 256 else 254) then 1 else 0
        let value := (MemLens.u32Lens .state (stock.off + 4*i)).read next
        unless value == some got && got.toNat == want do
          throw (IO.userError s!"interval step {t+1} cell {i}: {got} / {repr value} / {want}")
      m := next
  else throw (IO.userError "rejected checked line")
  let axis := g.ops.findIdx (· == .axis 0)
  let badAddress := g.ops.map fun
    | .gather off _ => WordOp.gather off axis
    | op => op
  let negate := g.ops.map fun
    | .binary .lt false a b => WordOp.binary .lt false b a
    | op => op
  let sentinel := [(stock.off,g.ops.length)]
  for bad in [{g with ops := badAddress}, {g with ops := negate}, {g with writes := sentinel}] do
    if LineAccess.valid bad then throw (IO.userError "accepted displaced line register")
    let rs := p.regions.map fun r => if r.axes == 1 then bad else r
    if (WordCode.linePlan p.program rs).toOption.isSome || (WordCode.tiled p.program rs).toOption.isSome then
      throw (IO.userError "mutated line entered the shader")
  -- Only the second lane overlaps. A test of the base offset alone misses it.
  let twin := (String.fromUTF8! src).replace "fin(1)" "fin(2)"
  let .ok q := ExecutionPlan.compileSource twin.toUTF8 | throw (IO.userError "cannot lower two sensors")
  let some base := q.program.layout.findCol "field.stock" | throw (IO.userError "no stock column")
  let badRead := q.regions.map fun r => if r.name == "sample" then
    { r with ops := r.ops.map fun
      | .gather _ _ => WordOp.load (base.off-4)
      | op => op } else r
  unless (WordCode.tiled q.program q.regions).toOption.isSome &&
      (WordCode.wgsl q.program badRead).toOption.isSome do throw (IO.userError "missing controls")
  if (WordCode.tiled q.program badRead).toOption.isSome then
    throw (IO.userError "accepted dense read spanning the publication boundary")
  IO.println "Two 257-cell commits matched. Address, comparison and register mutations rejected."
