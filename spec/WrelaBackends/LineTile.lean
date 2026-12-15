/- Paired clipped line stencil with optional downstream resident consumers.
   The first dispatch computes both versions of the large columns. The second
   consumes the appropriate version on each substep. All dependencies across
   this cut flow in one direction. -/
import WrelaBackends.WordRegion
import WrelaIR.LineAccess

namespace WrelaBackends.WordCode
open WrelaIR WrelaCore

structure LinePlan where
  gather : WordRegion
  snapshots : List WordRegion
  residentRows : List WordRegion
  published : List Nat

private def pureLine (r : WordRegion) : Bool :=
  r.always && r.effect.guardReg.isNone && r.effect.stores.isEmpty &&
  r.effect.ports.isEmpty && r.effect.stream.isNone && !r.effect.pairs &&
  !r.effect.serial && !r.writes.isEmpty && r.holds.isEmpty

def lineOutside (card : Nat) (published : List Nat) (off bytes : Nat) : Bool :=
  published.all fun b => off + bytes ≤ b || b + 4*card ≤ off

/-- Bind every access to its whole column. Use the padded word extent for
    packed elements. Dense lanes must fit even when the base lies just
    before a published column. Dynamic indices still have their own bounds. -/
def lineColumn (p : ParProg) (card : Nat) (published : List Nat) (consumer : Bool)
    (off lanes : Nat) : Bool :=
  let col := p.layout.columns.find? fun c => c.seg == .state && c.off == off
  col.any fun c =>
    let bytes := (c.bytes+3)/4*4
    off ≥ 4 && off % 4 == 0 && bytes ≥ 4*lanes &&
    off+bytes ≤ p.layout.memLayout.stateBytes &&
      (lineOutside card published off bytes || (consumer && published.contains off &&
        bytes == 4*card))

def lineSeparated (p : ParProg) (card : Nat) (published : List Nat) (consumer : Bool)
    (r : WordRegion) : Bool :=
  let read := lineColumn p card published consumer
  let write := lineColumn p card published false
  let reads := r.ops.all fun
    | .load off => read off r.card
    | .gather off _ => read off 1
    | _ => true
  r.card > 0 && r.card ≤ 256 && reads &&
    r.writes.all (fun w => write w.1 r.card) &&
    r.effect.stores.all (fun w => write w.1 1) &&
    r.effect.stream.all (fun w => write w.2.1 1)

def lineOutputs (p : ParProg) (card : Nat) (outputs : List Nat) : Bool :=
  outputs.Nodup && outputs.all (fun off =>
    off ≥ 4 && off % 4 == 0 && off + 4*card ≤ p.layout.memLayout.stateBytes &&
    (outputs.all fun b => off == b || off + 4*card ≤ b || b + 4*card ≤ off) &&
    p.layout.columns.any (fun c => c.seg == .state && c.off == off &&
      c.elemBytes == 4 && c.card == card && c.bytes == 4*card))

private def lineCandidate (p : ParProg) (rs : List WordRegion) : CheckM LinePlan := do
  let sp := p.prog.span
  let pre := rs.takeWhile (·.card ≤ 256)
  let tail := rs.drop pre.length
  let large := tail.takeWhile (·.card > 256)
  let post := tail.drop large.length
  let commit :: g :: reversed := large.reverse |
    CheckM.fail "E9113" sp "Expected a contiguous line gather and commit"
  let cols := g.writes.map Prod.fst
  let snaps := reversed.reverse
  let outputs := cols ++ snaps.flatMap (fun r => r.writes.map Prod.fst)
  unless WordRegion.lineAddresses g && commit.copyBack && pairedGathers large &&
      wgCount256 g.card ≤ 65535 && large.all (fun r => pureLine r && r.card == g.card) &&
      cols.length ≤ 4 && lineOutputs p g.card outputs do
    CheckM.fail "E9113" g.span "Expected a clipped line, aligned disjoint word columns and paired gather"
  unless g.ops.all (fun | .load off | .gather off _ => cols.contains off | _ => true) do
    CheckM.fail "E9113" g.span "Line stencil reads outside its closed evolving columns"
  for r in snaps do
    unless r.axes == 0 && !r.copyBack && r.ops.all (fun
        | .load off => cols.contains off
        | .gather .. | .axis .. | .carry .. | .ordinal | .finish .. | .port .. => false
        | _ => true) do
      CheckM.fail "E9113" r.span "Only local readouts of the entering columns may precede the line gather"
  for r in pre do
    unless lineSeparated p g.card outputs false r do
      CheckM.fail "E9113" r.span "Early read or write crosses the line snapshot boundary"
  for r in post do
    unless lineSeparated p g.card outputs true r do
      CheckM.fail "E9113" r.span "Consumer can affect line state or access an unversioned alias"
  return ⟨g, snaps, pre ++ post, outputs⟩

def linePlan (p : ParProg) (rs : List WordRegion) : CheckM LinePlan := do
  let candidate ← lineCandidate p rs
  if LineAccess.valid candidate.gather then return candidate
  else CheckM.fail "E9113" candidate.gather.span "Unverified line register or address expression"

private def version (second : Bool) (off : Nat) : String :=
  (if second then "after_" else "before_") ++ toString off

def lineSlot (i : WgslExpr) : WgslExpr := .binop .bitAnd i (.litU32 511)

def lineCore : WgslExpr := .binop .eq (.binop .shr (.var "idx") (.litU32 8)) (.builtin .widX)

def lineOrigin : WgslExpr := .binop .shl (.builtin .widX) (.litU32 8)

def lineOffset : WgslExpr := .binop .add (.builtin .lidX) (.binop .shl (.var "batch") (.litU32 8))

def lineIndex (margin : Nat) : WgslExpr :=
  .binop .sub (.binop .add (.var "origin") (.var "offset")) (.litU32 margin)

/-- At radius r the first evaluation needs 256+2r outputs and 256+4r
    inputs. For r ≤ 3 their residues modulo 512 are injective. Clip only
    at global faces. Negative coordinates underflow to unsigned outliers. -/
def lineEntry (plan : LinePlan) : WgslEntryPoint :=
  let g := plan.gather
  let cols := g.writes.map Prod.fst
  let radius := g.width / 2
  let here := lineSlot (.var "idx")
  let visit := fun (margin : Nat) (body : List WgslStmt) =>
    let count := 256 + 2*margin
    WgslStmt.forRange "batch" (.litU32 0) (.litU32 ((count+255)/256)) [
      .letBind "offset" .u32 lineOffset,
      .letBind "idx" .u32 (lineIndex margin),
      .ifStmt (.binop .lt (.var "offset") (.litU32 count))
        [.ifStmt (.binop .lt (.var "idx") (.litU32 g.card)) body []] []]
  let init := visit (2*radius) (cols.map fun off =>
    .assignIndex (version false off) here (.index "entering" (addr off)))
  let phase := fun (second : Bool) =>
    let dst := if second then "seg_state" else "midpoint"
    let read := fun off i => WgslExpr.index (version second off) (lineSlot i)
    let eval := fun (r : WordRegion) => r.ops.zipIdx.map fun (op,i) =>
      WgslStmt.letBind s!"r{i}" .u32 (wgslOp read op)
    let snapshots := plan.snapshots.map fun r => WgslStmt.block (eval r ++
      r.writes.map (fun (off,i) => .assignIndex dst (addr off) (reg i)))
    let start := cols.map fun off => WgslStmt.varBind s!"sum{off}" .u32 (read off (.var "idx"))
    let adds := g.writes.map fun (off,i) =>
      WgslStmt.assignVar s!"sum{off}" (.binop .add (.var s!"sum{off}") (reg i))
    let walk := WgslStmt.forRange "axis0" (.litU32 0) (.litU32 g.width) (eval g ++ adds)
    let localSave := if second then [] else cols.map fun off =>
      WgslStmt.assignIndex (version true off) here (.var s!"sum{off}")
    let publish := snapshots ++ cols.map fun off =>
      WgslStmt.assignIndex dst (addr off) (.var s!"sum{off}")
    visit (if second then 0 else radius)
      (start ++ [walk] ++ localSave ++ [.ifStmt lineCore publish []])
  { name := "pass_0", wx := 256, wy := 1, wz := 1
    body := [.letBind "origin" .u32 lineOrigin,
             init, .workgroupBarrier, phase false, .workgroupBarrier, phase true] }

def lineResident (p : ParProg) (plan : LinePlan) (cost : Nat) :
    CheckM (WgslModule × List (Nat × Nat)) :=
  if plan.residentRows.isEmpty then
    pure (({storageBindings := wordBindings ++
              [{group := 0,binding := 4,access := .readWrite,name := "midpoint",elemTy := .u32}],
            workgroupVars := [], entries := [pairTick]} : WgslModule), [])
  else do
    let (m,n,b) ← resident p plan.residentRows plan.published
    let [run,tick] := m.entries | CheckM.fail "E9113" p.prog.span "Missing resident substeps"
    unless cost + b ≤ 16384 && n == 1 do
      CheckM.fail "E9113" p.prog.span "Shared line and resident memory exceed 16 KiB"
    pure ({m with entries := [{run with name := "pass_1"}, tick]}, [(n,b)])

def lineProgram (p : ParProg) (plan : LinePlan) :
    CheckM (WgslModule × List (Nat × Nat)) := do
  let cols := plan.gather.writes.map Prod.fst
  let scratch := [false,true].flatMap fun b =>
    cols.map (fun off => WgslWorkgroupVar.arrayVar (version b off) .u32 512)
  let cost := 4096 * cols.length
  let (small,extra) ← lineResident p plan cost
  let shader : WgslModule := {
    storageBindings := small.storageBindings ++ [{
      group := 0, binding := small.storageBindings.length
      access := .readWrite,name := "entering",elemTy := .u32}]
    workgroupVars := scratch ++ small.workgroupVars
    entries := lineEntry plan :: small.entries }
  if wellFormedWgsl shader then
    return (shader, (wgCount256 plan.gather.card,cost) :: extra)
  else CheckM.fail "E9113" p.prog.span "Invalid line SRAM shader"

/-- A cross-workgroup read in a row is safe when the gathered columns
    are disjoint from *all* of that row's outputs. Each dispatch finishes
    before the next begins. The last row of tick one and first row of tick
    two run together, with the midpoint and destination in distinct storage.
    The cut carries every last-row write through workgroup memory. -/
def splitEligible (r : WordRegion) (card : Nat) : Bool :=
  let dst := r.writes.map Prod.fst
  r.card == card && r.axes == 0 && r.edges == 0 && !r.copyBack &&
    !r.effect.pairs && !r.effect.serial && r.effect.stream.isNone &&
    r.effect.stores.isEmpty && r.effect.ports.isEmpty && r.effect.guardReg.isNone &&
    !dst.isEmpty && dst.Nodup && r.ops.all (fun
      | .gather off _ => !dst.contains off
      | .port .. | .axis .. => false
      | _ => true)

def accessedWords (r : WordRegion) : List Nat :=
  r.writes.map Prod.fst ++ r.ops.filterMap (fun
    | .load off | .gather off _ => some off
    | _ => none)

/-- The reference appends one explicit copy per hold slot. A copy used
    by the first row may move to the cut only within this suffix. Each
    destination is unique and every source lies outside that set. -/
def orderForCut (p : ParProg) (rs : List WordRegion) : CheckM (List WordRegion) := do
  let n := p.layout.holdSlots.length
  let body := rs.take (rs.length-n)
  let copies := rs.drop (rs.length-n)
  let sp := p.prog.span
  let taps := body.flatMap (·.holds)
  let dst := taps.map (·.dst)
  let some first := body.head? | CheckM.fail "E9113" sp "Missing paired producer"
  unless p.refreshHolds == (n != 0) && copies.length == n && taps.length == n &&
      dst.Nodup && taps.all (fun h => !dst.contains h.src) &&
      body.all (fun r => r.writes.all fun w => !dst.contains w.1) do
    CheckM.fail "E9113" sp "Expected independent hold refreshes"
  for (slot,copy) in p.layout.holdSlots.zip copies do
    let [h] := taps.filter (·.slot.structKey == slot.structKey) |
      CheckM.fail "E9113" slot.span "Missing or duplicate sampled column"
    unless h.slot == slot && copy.name == slot.structKey && copy.holds.isEmpty &&
        copy.startTick == 0 && copy.period == h.period &&
        copy.ops == [.load h.src] && copy.writes == [(h.dst,0)] do
      CheckM.fail "E9113" slot.span "Unverified hold copy at the paired boundary"
  let used := fun (r : WordRegion) => first.ops.any fun
    | .load off => r.writes.any (·.1 == off)
    | _ => false
  return body ++ copies.filter (fun r => !used r) ++ copies.filter used

def splitPair (p : ParProg) (rs : List WordRegion) :
    CheckM (WgslModule × List (Nat × Nat)) := do
  let sp := p.prog.span
  let rs ← orderForCut p rs
  let some first := rs.head? | CheckM.fail "E9113" sp "Missing initial row"
  let some last := rs.getLast? | CheckM.fail "E9113" sp "Missing final row"
  let card := first.card
  let groups := wgCount256 card
  let outputs := last.writes.map Prod.fst
  let footprint := outputs.length * 256
  let cols := (rs.flatMap accessedWords).eraseDups
  unless card ≥ 2 && groups ≤ 65535 && rs.length ≥ 2 &&
      rs.all (splitEligible · card) && lineOutputs p card cols do
    CheckM.fail "E9113" sp "Expected disjoint full word columns with snapshot-safe gathers"
  -- A first-row gather can use an already completed column directly
  -- from global storage. Never gather the forwarded columns, even with
  -- a workgroup barrier. A neighbor may belong to a different group.
  -- splitEligible also excludes the consumer's own destinations.
  unless footprint ≤ 4096 &&
      first.ops.all (fun | .gather off _ => !outputs.contains off | _ => true) &&
      first.ops.any (fun | .load off => outputs.contains off | _ => false) do
    CheckM.fail "E9113" first.span "Pair boundary needs a lane-local consumer of the final writes, stable gathers and at most 16 KiB of shared state"
  let _ ← wgsl p rs
  let slots := SharedWords.pack 0 (outputs.map (·,256))
  let before := rs.dropLast.zipIdx.map fun (r,i) => entry r i [] [] (some false)
  let after := rs.tail.zipIdx rs.length |>.map fun (r,i) => entry r i [] [] (some true)
  let produce := entry last 0 [] [] (some false) [] (some slots)
  let consume := entry first 0 [] [] (some true) [] (some slots)
  let join : WgslEntryPoint := {
    name := s!"pass_{before.length}", wx := 256, wy := 1, wz := 1
    body := [.block produce.body, .workgroupBarrier, .block consume.body] }
  let m : WgslModule := {
    entries := before ++ [join] ++ after ++ [pairTick]
    storageBindings := wordBindings ++
      [{group := 0, binding := 4, access := .readWrite, name := "midpoint", elemTy := .u32}]
    workgroupVars := [.arrayVar "shared_words" .u32 footprint] }
  unless wellFormedWgsl m do CheckM.fail "E9113" sp "Invalid row-paired shader"
  let bulk := List.replicate before.length (groups,0)
  return (m, bulk ++ [(groups,4*footprint)] ++ bulk)

def tiled (p : ParProg) (rs : List WordRegion) :
    CheckM (WgslModule × List (Nat × Nat)) :=
  if rs.any (fun r => r.axes == 1 && r.card > 256) then do
    let _ ← wgsl p rs
    let plan ← linePlan p rs
    lineProgram p plan
  else if rs.length > 1 && rs.all (fun r => r.axes == 0 && r.card > 256) then
    splitPair p rs
  -- A short, wide graph can fill 16 KiB with its mutable columns even
  -- when all lanes fit in one group. Share just the verified boundary.
  else if rs.length > 1 && rs.all (fun r => r.axes == 0 && r.card ≥ 2 && r.card ≤ 256) &&
      (rs.flatMap (fun r => r.writes.map Prod.fst)).eraseDups.length *
        ((rs.head?.map (·.card)).getD 0) > 4096 &&
      rs.all (fun r => some r.card == rs.head?.map (·.card)) then
    splitPair p rs
  else do
    let (m,n,b) ← uniformTile p rs
    return (m, [(n,b)])

end WrelaBackends.WordCode
