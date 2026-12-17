/- Canonical authored NativeRig geometry. Checked typed rays, no asset
   pack, raster, host geometry, or duplicate copy of the former tracer. -/
import WrelaLang.DeclSpanParse
import WrelaLang.DeclModule
import WrelaLang.DeclEval

open WrelaCore WrelaLang

private def need (ok : Bool) (why : String) : IO Unit :=
  unless ok do throw <| IO.userError s!"native rig: {why}"

private def checked (r : CheckM α) : IO α := do
  match r with
  | .ok v => pure v
  | .error d => throw <| IO.userError s!"native rig: {d.code}: {d.message}"

-- Observe an actual checked step without mutating any world or port bytes.
private def observe (p : TypedDeclProg) (l : SoaLayout) (m : Mem)
    (name : String) (args : List DeclVal) : IO DeclVal := do
  let some fn := p.steps.find? (·.name == name) | throw <| IO.userError s!"missing {name}"
  let types := p.raw.items.filterMap (fun | .typeDecl t => some t | _ => none)
  let ctx : EvalCtx := {prog:=p, types, lay:=l, mPrev:=m, locals:=(fn.params.map Prod.fst).zip args}
  let (v, after) := evalTypedExpr 1024 ctx m fn.body
  need (after.state == m.state && after.input == m.input && after.output == m.output)
    s!"observer {name} wrote world or port bytes"
  pure v

private def packet (x : DeclVal) : IO (List Int) := do
  let .fiber8V lanes := x | throw <| IO.userError "expected rig packet"
  need (lanes.length == 8) "malformed rig packet"
  return lanes

-- Use the current checked-in live world and its std imports, never a
-- hand-authored fixture with imitated resident/world state.
private def loadLive : IO (TypedDeclProg × SoaLayout) := do
  let entry := "showcase/NorthlightLiving.Wrela"
  let root : System.FilePath := "../cartridges"
  let src ← IO.FS.readBinFile (root / entry)
  let (unit,_) ← checked (declSpanParseUnit entry src)
  let mut units := [unit]
  let mut pending := unit.allImports.map (·.path)
  let mut offset := 1 + src.size
  while let key :: rest := pending do
    pending := rest
    unless units.any (·.path == key) do
      need (key.startsWith "std/" && !(key.splitOn "/").contains ".." && (key.splitOn "\\").length == 1)
        s!"unexpected live import {key}"
      let src ← IO.FS.readBinFile (root / key)
      let (unit,_) ← checked (declSpanParseUnit key src offset)
      units := unit :: units
      offset := offset + 1 + src.size
      pending := unit.allImports.map (·.path) ++ pending
  let raw ← checked (monomorphizeWorld {entryPath:=entry, units})
  let p ← checked (elabDeclProg raw)
  let some l := buildSoaLayout p | throw <| IO.userError "missing live rig layout"
  return (p,l)

private def checkLive : IO Unit := do
  let (p,l) ← loadLive
  let cold := initDeclMem p l
  let committed := (evalDeclStep p l cold).1
  let sample := observe p l committed
  let ints := List.map DeclVal.intV
  let miss : List Int := [-1,0,0,4096,0,0,0,0]
  let mut bodies := []
  for a in [0,1,2] do
    bodies := bodies ++ [← packet (← sample "alcove_rig_body" (ints [0,a]))]
  need ((← packet (← observe p l cold "alcove_rig_hit" (ints [0,0,0,80,0,0,0,256,-1]))) == miss)
    "cold world manufactured a resident hit"
  let rayCheck := fun (closed : Bool) (ray : List Int) => do
    let depth := (← sample "alcove_scene_hit" (.boolV closed :: ints ray)).asInt
    -- Pure ABI conversion: decimetres to Q8 metres, Q8 directions to Q12;
    -- opaque scene hit packs a 15-bit distance in its low bits.
    let limit := if depth < 0 then 419430 else (depth % 32768) * 256 / 10
    let rr := (ray.take 3).map (fun n => n * 256 / 10) ++ (ray.drop 3).map (· * 16)
    let mut incumbent := miss
    for body in bodies do
      incumbent ← packet (← sample "Cinema__native_rig_ray" (ints rr ++
        [.fiber8V body, .fiber8V [0,0,0,0,0,0,0,0], .intV limit, .fiber8V incumbent]))
    let live0 ← packet (← sample "alcove_rig_hit" (ints ([0,0] ++ ray ++ [depth])))
    let live2 ← packet (← sample "alcove_rig_hit" (ints ([0,2] ++ ray ++ [depth])))
    -- Lane 7 is an internal scalar traversal index; the observer uses 0–6.
    need (live0 == live2 && live0.take 7 == incumbent.take 7)
      s!"live winner differs from unculled shared packet fold: ray={ray}, wall={closed}"
    return live0
  for (owner,ray) in [(0,[96,80,37,256,0,0]), (1,[136,80,77,256,0,0]), (2,[-24,80,-3,256,0,0])] do
    let hit ← rayCheck false ray
    need (hit.head! >= 2 && hit[5]! / 4096 == owner) s!"ray did not hit committed owner {owner}"
  let throughWall := [90,78,1,-256,0,0]
  let openHit ← rayCheck false throughWall
  let closedHit ← rayCheck true throughWall
  need (openHit.head! >= 2 && openHit[5]! / 4096 == 2 && closedHit == miss)
    "wall control did not clip an otherwise reachable committed resident"
  IO.println "NativeRig live: all three committed owners, wall clip, cold miss, and exact unculled packet-fold parity."

private def probe := "import \"std/cinema_film.Wrela\" as Cinema;
world RigWitness {
  clock fast = @1x;
  index One = fin(1);
  field stable[One] : i32 = 1 @world;
  step observe_rig(ox: i32, oy: i32, oz: i32, dx: i32, dy: i32, dz: i32,
      body: fiber8<i32>, contact: fiber8<i32>, limit: i32, incumbent: fiber8<i32>) -> fiber8<i32> {
    Cinema__native_rig_ray(ox, oy, oz, dx, dy, dz, body, contact, limit, incumbent)
  }
  step observe_hover(shard: i32, zoom: i32, vibration: i32) -> fiber8<i32> {
    Cinema__native_rig_hover_offset_q8(shard, zoom, vibration)
  }
}"

private structure Ray where
  ray : List Int
  pose : Int
  owner : Int
  vibration : Int
  packet : List Int

-- Golden packets from the checked pre-extraction path tracer, with all
-- eight lanes intact: distance, material, actual XYZ normal, packed
-- owner/mode/bevel, thickness, and the cleared traversal cursor.
private def witnesses : List Ray := [
  ⟨[-14,201,1410,0,0,4096],0,0,-3,[628,21,1182,-1089,-3768,128,22,0]⟩,
  ⟨[106,333,1580,0,0,4096],2559,0,-2,[366,20,2863,-2360,-1736,0,33,0]⟩,
  ⟨[59,228,2799,0,0,-4096],6144,1,-2,[717,21,3399,882,2103,4832,105,0]⟩,
  ⟨[-576,260,1948,4096,0,0],6272,2,-2,[674,20,-1771,-2360,-2841,8704,14,0]⟩,
  ⟨[-783,336,2048,4096,0,0],11819,2,2,[550,21,-2673,-281,3096,9440,40,0]⟩,
  ⟨[-72,206,1590,0,0,4096],8320,0,-4,[421,20,551,-1888,-3590,1216,16,0]⟩]

private def shifted (vs : List Int) : List Int :=
  (vs.take 3).zipWith (·+·) [431,-73,217] ++ vs.drop 3

def main : IO Unit := do
  let key := "RigWitness.Wrela"
  let (root,_) ← checked (declSpanParseUnit key probe.toUTF8)
  let bytes ← IO.FS.readBinFile "../cartridges/std/cinema_film.Wrela"
  let (film,_) ← checked (declSpanParseUnit "std/cinema_film.Wrela" bytes (probe.utf8ByteSize+1))
  let raw ← checked (monomorphizeWorld { entryPath:=key, units:=[root,film] })
  let p ← checked (elabDeclProg raw)
  let some lay := buildSoaLayout p | throw <| IO.userError "missing rig layout"
  let m := initDeclMem p lay
  let sample := fun name args => do packet (← observe p lay m name args)
  let trace := fun (w : Ray) body contact (limit : Int) prior =>
    sample "observe_rig" (w.ray.map DeclVal.intV ++ [
      .fiber8V (body ++ [w.pose,w.owner,w.vibration,0,0]),
      .fiber8V contact, .intV limit, .fiber8V prior])
  let miss : List Int := [-1,91,92,-93,94,95,96,97]
  let center := [0,300,2000]
  let prop : List Int := [50,226,2040,-18,276,2024,0,0]
  let moved : List Int := [660,226,2040,-628,276,2024,0,0]
  let mut forge := false
  let mut scroll := false
  for w in witnesses do
    let depth := w.packet.head!
    let got ← trace w center prop 1600 miss
    need (got == w.packet) s!"packet {w.pose}/{w.owner}: expected {w.packet}, got {got}"
    need ((← trace w center prop depth miss) == miss.take 7 ++ [0] &&
      (← trace w center prop (depth+1) miss) == got) "strict distance boundary"
    let tied := [depth] ++ miss.drop 1
    let later := [depth+1] ++ miss.drop 1
    need ((← trace w center prop 1600 tied) == tied.take 7 ++ [0] &&
      (← trace w center prop 1600 later) == got) "wrong incumbent tie or nearest hit"
    let translated := {w with ray:=shifted w.ray}
    let shiftedProp := (shifted prop).take 3 ++ (shifted (prop.drop 3)).take 3 ++ [0,0]
    need ((← trace translated (shifted center) shiftedProp 1600 miss) == got)
      "world translation altered relative geometry"
    let displaced ← trace w center moved 1600 miss
    let mode := (w.pose / 4096) % 8
    if mode == 0 then forge := forge || displaced != got
    if mode == 1 then need (displaced == got) "hover became attached to an irrelevant prop"
    if mode == 2 then scroll := scroll || displaced != got
  need (forge && scroll) "fixtures no longer resolve both real contact anchors"

  -- Separate signed Q8 displacements for all eight actual shard positions.
  -- Sensory quartz positions do not gain the speech vibration of basalt.
  let small : List (List Int) := [
    [-112,62,-36],[108,74,38],[-57,-34,54],[64,-22,-48],
    [-108,118,26],[102,114,-28],[-24,178,-12],[36,-82,18]]
  let large : List (List Int) := [
    [-175,62,-36],[169,74,38],[-90,-34,54],[101,-22,-48],
    [-108,130,26],[102,102,-28],[-24,178,-12],[36,-70,18]]
  for (zoom, vibration, expected) in [(0,-6,small),(7,6,large)] do
    for (v,i) in expected.zipIdx do
      let got ← sample "observe_hover" [.intV i,.intV zoom,.intV vibration]
      need (got == v ++ [0,0,0,0,0]) s!"signed offsets at shard {i}: {got}"
  IO.println "NativeRig: six exact packets, signed offsets for all eight shards, true contact motion, and strict clip/tie/nearest controls."
  checkLive
