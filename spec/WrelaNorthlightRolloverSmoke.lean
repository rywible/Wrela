/- Northlight production-cartridge regression. Run from spec/:
     lake env lean -j1 --run WrelaNorthlightRolloverSmoke.lean
   Exercises DeclEval and the production WordRegion schedule, not generated Wasm/WGSL. -/
import WrelaLang.DeclSpanParse
import WrelaLang.DeclModule
import WrelaLang.DeclEval
import WrelaIR.WordRegion
import WrelaIR.WordEval

open WrelaCore WrelaLang WrelaIR

private def demand (ok : Bool) (msg : String) : IO Unit :=
  unless ok do throw (IO.userError s!"Northlight rollover: {msg}")

private def checked (stage : String) (result : CheckM α) : IO α :=
  match result with
  | .ok a => pure a
  | .error d => throw (IO.userError s!"{stage}: {d.code} {d.message}")

private def entry := "showcase/NorthlightLiving.Wrela"
private def cartridgeRoot : System.FilePath := "../cartridges"

-- Load the repository's checked-in import closure, not ambient std overrides.
-- Source parsing, closure expansion and evaluation all use the production code.
private def sourceGraph (src : String) : IO ModuleGraph := do
  let (root, _) ← checked entry (declSpanParseUnit entry src.toUTF8)
  let mut units := [root]
  let mut pending := root.allImports.map (·.path)
  let mut offset := src.utf8ByteSize + 1
  while let key :: rest := pending do
    pending := rest
    unless units.any (·.path == key) do
      demand (key.startsWith "std/" && !(key.splitOn "/").contains ".." && (key.splitOn "\\").length == 1)
        s!"unexpected import path {key}"
      let bytes ← IO.FS.readBinFile (cartridgeRoot / key)
      let (dep, _) ← checked key (declSpanParseUnit key bytes offset)
      units := dep :: units
      offset := offset + bytes.size + 1
      pending := dep.allImports.map (·.path) ++ pending
  return {entryPath := entry, units}

private def compileWorld (graph : ModuleGraph) : IO (TypedDeclProg × SoaLayout) := do
  let world ← checked "module" (monomorphizeWorld graph)
  let typed ← checked "elaboration" (elabDeclProg world)
  let some layout := buildSoaLayout typed | throw (IO.userError "Northlight layout missing")
  return (typed, layout)

-- A missing or duplicate mutation site is a test failure, not a skipped control.
private def replaceOnce (src old new : String) : IO String := do
  demand ((src.splitOn old).length == 2) s!"expected one mutation site: {old}"
  return src.replace old new

private def restoreClockGuards (src : String) : IO String := do
  let src ← replaceOnce src "let is_init = piece_kind[piece_anchor[b]] == 0;"
    "let is_init = world_tick[b] == 0;"
  let src ← replaceOnce src "let start = piece_kind[piece_anchor[b]] == 0;"
    "let start = world_tick[b] == 0;"
  replaceOnce src "let is_init = piece_kind[p] == 0;"
    "let is_init = world_tick[piece_basin[p]] == 0;"

private def readField (l : SoaLayout) (m : Mem) (name : String) (i : Nat := 0) : Nat :=
  readColU32 l m ("field." ++ name) i

private def sameFrame (left right : Mem) : Bool :=
  left.state == right.state && left.input == right.input && left.output == right.output

private def studyState (l : SoaLayout) (m : Mem) : List Nat :=
  [("piece_square", 32), ("piece_kind", 32), ("piece_on_board", 32), ("piece_in_tray", 32),
   ("chess_sq_pid", 64), ("chess_sq_piece", 64), ("chess_board_digest", 1),
   ("chess_moves_applied", 1), ("chess_tray_count", 1),
   ("human_energy_mj", 1), ("human_reserve_mj", 1), ("human_heat_mj", 1), ("human_acoustic_mj", 1)]
  |>.flatMap fun (name, count) => (List.range count).map (fun i => readField l m name i)

private def stageInputs (p : TypedDeclProg) (l : SoaLayout) (m : Mem)
    (cfg chess : Int) : IO Mem := do
  let types := p.raw.items.filterMap (fun | .typeDecl t => some t | _ => none)
  let mut staged := m
  for (name, value) in [("valley_cfg", cfg), ("chess_cmd", chess)] do
    let some ch := l.channels.find? (·.chanName == name)
      | throw (IO.userError s!"Northlight channel missing: {name}")
    let count := readColU32 l staged ch.countCol 0
    demand (count < ch.cap) s!"unexpected full input ring {name}"
    staged := channelPush types l staged ch (.intV value)
  return staged

private def tickWith (p : TypedDeclProg) (l : SoaLayout) (m : Mem)
    (cfg chess : Int) : IO Mem := do
  return (evalDeclStep p l (← stageInputs p l m cfg chess)).1

private def tickParity (p : TypedDeclProg) (l : SoaLayout) (regions : List WordRegion)
    (m : Mem) (cfg chess : Int) : IO Mem := do
  let staged ← stageInputs p l m cfg chess
  let .ok actual := WordRegion.executeSchedule regions staged
    | throw (IO.userError "Northlight WordRegion execution failed")
  let expected := (evalDeclStep p l staged).1
  demand (sameFrame expected actual) "WordRegion changed the complete tick frame"
  return expected

private def indexedFixture := r#"world NestedIndex {
  index Group = fin(2);
  index Data = fin(2);
  clock fast = @1x;
  field group_next[Group] : idx<Group> = 0;
  field group_data[Group] : idx<Data> = 0;
  field values[Data] : i32 = 0;
  field result[Group] : i32 = 0;
  dynamics query @fast (locality: 0, rewind: none) {
    for g: Group {
      let next = group_next[g];
      let data = group_data[next];
      store result[g] = values[data];
    }
  }
}"#

private def compileFixture (source : String) : IO (TypedDeclProg × SoaLayout) := do
  let (raw, _) ← checked "index fixture parse" (declSpanParse source.toUTF8)
  let p ← checked "index fixture elaboration" (elabDeclProg raw)
  let some l := buildSoaLayout p | throw (IO.userError "index fixture layout missing")
  return (p,l)

private def checkNestedIndex : IO Unit := do
  let (p,l) ← compileFixture indexedFixture
  let regions ← checked "nested address lowering" (WordRegion.lowerProgram (lowerToParIR p l))
  let defaults := initDeclMem p l
  let seeded := writeColU32 l defaults "field.values" 0 17
  let seeded := writeColU32 l seeded "field.values" 1 23
  let seeded := writeColU32 l seeded "field.group_data" 0 1
  -- When the intermediate address is invalid the read value defaults to index
  -- zero. When the final address is invalid the scalar result defaults to zero.
  for (first, second, want) in [(1, 0, 17), (0, 0, 23), (4294967295, 0, 17), (1, 2, 0)] do
    let m := writeColU32 l seeded "field.group_next" 0 first
    let m := writeColU32 l m "field.group_data" 1 second
    let reference := (evalDeclStep p l m).1
    let .ok lowered := WordRegion.executeSchedule regions m
      | throw (IO.userError "nested address execution failed")
    demand (sameFrame reference lowered && readField l lowered "result" == want)
      s!"nested index mismatch for {first}, {second}"

  let src ← replaceOnce indexedFixture "store result[g] = values[data];"
    "store result[g] = values[data]; store group_data[g] = group_data[g];"
  let (pAlias,lAlias) ← compileFixture src
  match WordRegion.lowerProgram (lowerToParIR pAlias lAlias) with
  | .ok _ => throw (IO.userError "same-region index read/write was accepted")
  | .error d =>
    demand (d.code == "E9110" && d.message == "Fold reads a column written by this loop. Separate the passes.")
      s!"alias mutation was not rejected at the shared read: {d.message}"

  let wrong := { l with columns := l.columns.map fun c =>
    if c.colName == "field.group_data" then {c with elemTy := .i32} else c }
  match WordRegion.lowerProgram (lowerToParIR p wrong) with
  | .ok _ => throw (IO.userError "forged index layout was accepted")
  | .error d =>
    demand (d.code == "E9110" && d.message == "Stored index type differs from layout")
      s!"type mutation was not rejected at the stored index: {d.message}"

private def boundary : Nat := 2^30 - 1

private def atBoundary (l : SoaLayout) (m : Mem) : IO Mem := do
  let some m := tickLens.write m (BitVec.ofNat 32 boundary)
    | throw (IO.userError "Northlight header missing")
  let m := writeColU32 l m "field.world_tick" 0 boundary
  demand (readField l m "world_tick" == boundary) "could not seed local clock"
  return m

def main : IO Unit := do
  checkNestedIndex
  let source ← IO.FS.readFile (cartridgeRoot / entry)
  let graph ← sourceGraph source
  let (good, l) ← compileWorld graph
  let regions ← checked "Northlight WordRegion lowering" (WordRegion.lowerProgram (lowerToParIR good l))
  let old ← restoreClockGuards source
  let (root, _) ← checked "clock guard mutant" (declSpanParseUnit entry old.toUTF8)
  let (bad, k) ← compileWorld { graph with units := root :: graph.units.filter (·.path != entry) }
  demand (decide (l.columns = k.columns)) "mutation changed the columns"
  let boot := initDeclMem good l
  let cold := initDeclMem bad k
  demand (sameFrame boot cold) "mutation changed the initial frame"
  -- Paid physical move e2→e4, with a startup budget of 100 mJ.
  let first ← tickParity good l regions boot (1 + 101 * 4) (1 + 12 * 4 + 28 * 256)
  let firstBad ← tickWith bad k cold (1 + 101 * 4) (1 + 12 * 4 + 28 * 256)
  demand (sameFrame first firstBad && readField l first "chess_sq_pid" 28 == 12 &&
    readField l first "human_energy_mj" == 98 && readField l first "human_reserve_mj" == 19900)
    "first-tick move or startup budget failed"
  -- Move the same piece onto occupied a1. The original anchor stays carved in
  -- the tray. This exercises the startup sentinel independently of occupancy.
  let moved ← tickParity good l regions first 1 (1 + 28 * 4)
  let movedBad ← tickWith bad k firstBad 1 (1 + 28 * 4)
  demand (sameFrame moved movedBad && readField l moved "chess_sq_pid" == 12 &&
    readField l moved "piece_in_tray" == 1 && readField l moved "piece_kind" != 0)
    "anchor capture did not create the expected control state"

  let before ← atBoundary l moved
  let beforeBad ← atBoundary k movedBad
  -- Try to reapply the startup budget at and just beyond the counter wrap.
  let wrap ← tickParity good l regions before 5 0
  let wrapBad ← tickWith bad k beforeBad 5 0
  demand (sameFrame wrap wrapBad && readField l wrap "world_tick" == 0 &&
    (tickLens.read wrap).map BitVec.toNat == some (boundary + 1) &&
    studyState l wrap == studyState l moved) "exact wrap boundary or pre-mutation state mismatch"

  let after ← tickParity good l regions wrap 5 0
  let afterBad ← tickWith bad k wrapBad 5 0
  demand (readField l after "world_tick" == 1 && studyState l after == studyState l moved)
    "rollover altered the Study board, tray or budget"
  demand ((evalLaws good l after).all (·.2)) "a checked source law fails at the rollover endpoint"
  demand (readField k afterBad "world_tick" == 1 && readField k afterBad "chess_sq_pid" == 0 &&
    readField k afterBad "piece_in_tray" == 1 && readField k afterBad "human_reserve_mj" == 19996)
    "negative control did not reproduce the board/energy reset"
  IO.println "Northlight source rollover passed: captures and budget preserved; old guards reset both."
