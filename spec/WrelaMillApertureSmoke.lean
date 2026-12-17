/- GPU-free checks over the production aperture and Mill cartridge.
   Run from spec/: lake env lean -j1 --run WrelaMillApertureSmoke.lean -/
import WrelaLang.DeclSpanParse
import WrelaLang.DeclModule
import WrelaLang.DeclEval
import WrelaIR.WordRegion
import WrelaIR.WordEval

open WrelaCore WrelaLang WrelaIR

private def demand (ok : Bool) (msg : String) : IO Unit :=
  unless ok do throw (IO.userError s!"Mill aperture: {msg}")

private def checked (stage : String) (result : CheckM α) : IO α :=
  match result with
  | .ok a => pure a
  | .error d => throw (IO.userError s!"{stage}: {d.code} {d.message}")

private def entry := "showcase/MillFrontier.Wrela"
private def cartridgeRoot : System.FilePath := "../cartridges"

-- Load the repository's checked-in import closure, not ambient std overrides.
-- Source parsing, closure expansion and evaluation all use the production code.
private def sourceGraph (entry src : String) : IO ModuleGraph := do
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
  let some layout := buildSoaLayout typed | throw (IO.userError "Mill layout missing")
  return (typed, layout)

private def readField (l : SoaLayout) (m : Mem) (name : String) (i : Nat := 0) : Nat :=
  readColU32 l m ("field." ++ name) i

private def sameFrame (left right : Mem) : Bool :=
  left.state == right.state && left.input == right.input && left.output == right.output

private def stageInputs (p : TypedDeclProg) (l : SoaLayout) (m : Mem)
    (cfg cmd pay : Int) : IO Mem := do
  let types := p.raw.items.filterMap (fun | .typeDecl t => some t | _ => none)
  let mut staged := m
  for (name, value) in [("env_config", cfg), ("actor_cmd", cmd), ("actor_payload", pay)] do
    let some ch := l.channels.find? (·.chanName == name)
      | throw (IO.userError s!"Mill channel missing: {name}")
    let count := readColU32 l staged ch.countCol 0
    demand (count < ch.cap) s!"unexpected full input ring {name}"
    staged := channelPush types l staged ch (.intV value)
  return staged

private def tickParity (p : TypedDeclProg) (l : SoaLayout) (regions : List WordRegion)
    (m : Mem) (cfg cmd pay : Int) : IO Mem := do
  let staged ← stageInputs p l m cfg cmd pay
  let .ok actual := WordRegion.executeSchedule regions staged
    | throw (IO.userError "Mill WordRegion execution failed")
  let expected := (evalDeclStep p l staged).1
  demand (sameFrame expected actual) "WordRegion changed the complete tick frame"
  return expected

private def findShelf (p : TypedDeclProg) (l : SoaLayout) (rs : List WordRegion)
    (m : Mem) (cfg : Int) : IO Mem := do
  let mut cur := m
  for _ in [:12] do
    cur ← tickParity p l rs cur cfg 4 0
    if readField l cur "obs_at_station" == 1 && readField l cur "obs_nearest" == 3 then
      return cur
  throw (IO.userError "shelf not reached")

private def verifyTrial (p : TypedDeclProg) (l : SoaLayout) (regions : List WordRegion) (seed : Int) : IO Unit := do
  let tick := tickParity p l regions
  let ok := fun m spent v glyph =>
    readField l m "obs_energy_spent_mj" == spent &&
    readField l m "obs_scroll_valid" == v &&
    readField l m "obs_scroll_word" == glyph &&
    (evalLaws p l m).all (·.2)
  let default := initDeclMem p l
  let rest ← tick default seed 0 0
  let writingAtWrongSite ← tick rest seed 11 4444
  demand (ok writingAtWrongSite 0 0 0 && readField l writingAtWrongSite "scroll_word" == 0)
    "remote write changed stock"
  let nearby ← findShelf p l regions writingAtWrongSite seed
  let noInk ← tick nearby seed 10 3333
  demand (ok noInk 2 0 0) "paid empty shelf produced a glyph"
  let inscribed ← tick noInk seed 11 5050
  demand (ok inscribed 5 0 0 && readField l inscribed "scroll_word" == 5050) "write was not committed"
  let readback ← tick inscribed seed 10 1919
  demand (ok readback 2 1 5050) "nearby paid read did not return only committed ink"
  let withoutRead ← tick readback seed 7 5050
  demand (ok withoutRead 3 0 0) "ordinary inspect leaked stock"
  let banked := readField l withoutRead "energy_mj"
  let e := writeColU32 l withoutRead "field.energy_mj" 0 0
  let unpaid := writeColU32 l e "field.energy_reserve_mj" 0 banked
  let powerless ← tick unpaid seed 10 5050
  demand (ok powerless 0 0 0) "unpaid optical read leaked stock"
  let mut remote := withoutRead
  for _ in [:12] do
    remote ← tick remote seed 1 0
    if readField l remote "obs_at_station" == 1 && readField l remote "obs_nearest" == 0 then
      break
  demand (readField l remote "obs_nearest" == 0) "control failed to move away"
  let tooFar ← tick remote seed 10 5050
  demand (ok tooFar 0 0 0 && readField l tooFar "scroll_word" == 5050)
    "remote read sent stock or altered the source"

-- Only synthetic identifiers are used. No held-out volume is opened.
private def sterileFixture := r#"import "std/library_3d.Wrela" as Lib;
world LocalApertureFixture {
  index Case = fin(10);
  clock fast = @1x;
  field sight[Case] : i32 = 0 @sensorium;
  dynamics read_locally @fast (locality: 0, rewind: none) {
    for item: Case {
      let i = to_i32(item);
      let x = match i {
        1 => 501;
        2 => 250;
        3 => -2147483647 - 1;
        _ => -500;
      };
      let z = if i == 2 { 251 } else { 0 };
      let id = if i == 5 { 9600 } else { if i == 6 { 10240 } else { 0 } };
      let paid = if i == 8 { 1 } else { 2 };
      let r = if i == 9 { 1000001 } else { 500 };
      store sight[item] = Lib__paid_local_shelf_glyph(
        4235, id, i != 7, true, paid, x, 0, z, r, i != 4);
    }
  }
}
"#

private def verifyAperture : IO Unit := do
  let (p,l) ← compileWorld (← sourceGraph "tests/LocalApertureFixture.Wrela" sterileFixture)
  let rs ← checked "lower aperture fixture" (WordRegion.lowerProgram (lowerToParIR p l))
  let m := initDeclMem p l
  let .ok actual := WordRegion.executeSchedule rs m | throw (IO.userError "execute aperture fixture")
  let expected := (evalDeclStep p l m).1
  demand (sameFrame actual expected) "aperture counterfactual frames diverged"
  demand (((List.range 10).map (fun i => readField l actual "sight" i)) == [4235,0,0,0,0,0,0,0,0,0])
    "aperture failed boundary, overflow, LOS, zone, license, payment or policy control"

def main : IO Unit := do
  verifyAperture
  let src ← IO.FS.readFile (cartridgeRoot / entry)
  let (p,l) ← compileWorld (← sourceGraph entry src)
  let rs ← checked "lower Mill" (WordRegion.lowerProgram (lowerToParIR p l))
  for seed in [0,7,31] do
    verifyTrial p l rs seed
  IO.println s!"Mill receipt: 3 complete-frame WordRegion-parity trials through {rs.length} regions; paid, empty, wrong site, unpaid, and input substitution controlled"
