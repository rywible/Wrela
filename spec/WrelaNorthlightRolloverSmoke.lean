/- Northlight production-cartridge rollover and mounted-stock regressions. Run from spec/:
     lake env lean -j1 --run WrelaNorthlightRolloverSmoke.lean
   Exercises DeclEval and the production WordRegion schedule, not generated Wasm/WGSL.
   Focus only the live NativeRig cast with the additional --rig-cast argument. -/
import WrelaLang.DeclSpanParse
import WrelaLang.DeclModule
import WrelaLang.DeclEval
import WrelaIR.WordRegion
import WrelaIR.WordEval
import WrelaVerify.StagedLedger
import WrelaBackends.FilmModular
import WrelaBackends.Scanout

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

private def stageValues (p : TypedDeclProg) (l : SoaLayout) (m : Mem)
    (inputs : List (String × Int)) : IO Mem := do
  let types := p.raw.items.filterMap (fun | .typeDecl t => some t | _ => none)
  let mut staged := m
  for (name, value) in inputs do
    let some ch := l.channels.find? (·.chanName == name)
      | throw (IO.userError s!"Northlight channel missing: {name}")
    let count := readColU32 l staged ch.countCol 0
    demand (count < ch.cap) s!"unexpected full input ring {name}"
    staged := channelPush types l staged ch (.intV value)
  return staged

private def stageInputs (p : TypedDeclProg) (l : SoaLayout) (m : Mem)
    (cfg chess : Int) : IO Mem :=
  stageValues p l m [("valley_cfg", cfg), ("chess_cmd", chess)]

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

-- Use actual paid actions, not a host-inserted sensor result or film-only
-- fixture. The two comparison forks have equal coordinates and wall state.
private def checkMountedStock (p : TypedDeclProg) (l : SoaLayout) (rs : List WordRegion) : IO Unit := do
  let tickWithPreview := fun m wall cmd0 cmd2 pay preview => do
    let staged ← stageValues p l m
      [("valley_cfg", wall), ("agent_cmd0", cmd0), ("agent_cmd2", cmd2),
       ("shared_payload", pay), ("library_cmd", preview)]
    let source := (evalDeclStep p l staged).1
    let .ok actual := WordRegion.executeSchedule rs staged
      | throw (IO.userError "mounted stock WordRegion execution failed")
    demand (sameFrame source actual && (evalLaws p l actual).all (·.2))
      "mounted stock tick conservation or all-segment parity failed"
    pure actual
  let tickBoth := fun m wall cmd0 cmd2 pay => tickWithPreview m wall cmd0 cmd2 pay 0
  let tick := fun m wall cmd pay => tickBoth m wall 0 cmd pay
  let boot := initDeclMem p l
  let author := fun m => readField l m "mounted_scroll_writer_v1"
  let ink := fun m => readField l m "scroll_word"
  let receipt := fun m => readField l m "obs_mounted_stock_v1" 2
  let previewOnly ← tick boot 1 14 5050
  demand (ink previewOnly == 5050 && author previewOnly == 0)
    "nonlocal legacy inscription should preserve preview without accrediting a physical writer"
  let previewNear ← tick previewOnly 1 3 0
  let previewRead ← tick previewNear 1 15 0
  demand (receipt previewRead == 0 && readField l previewRead "obs_scroll_out" 2 == 5050)
    "legacy read was treated as an optical receipt, or legacy preview changed"
  let atMount ← tick boot 1 3 0
  let nearby ← tick atMount 1 14 5050
  let emptyNear ← tick atMount 1 14 0
  demand (ink nearby == 5050 && author nearby == 3 &&
      readField l atMount "res_energy_mj" 2 == readField l nearby "res_energy_mj" 2 + 5)
    "paid first-hit inscription did not establish physical write custody"
  let read ← tick nearby 1 15 1919
  let readEmpty ← tick emptyNear 1 15 5050
  demand (receipt read == 1 && receipt readEmpty == 0 && ink read == 5050)
    "paid first hit failed, or incoming payload bypassed empty stock"
  demand (readField l nearby "res_energy_mj" 2 == readField l read "res_energy_mj" 2 + 2)
    "physical receipt did not debit the stock aperture"
  demand (receipt (← tick read 1 0 5050) == 0) "receipt persisted without an optical action"
  let openWorld ← tick nearby 0 15 0
  let openEmpty ← tick emptyNear 0 15 0
  demand (receipt openWorld == 0 && ink openWorld == 5050)
    "old committed ink teleported after its partition was removed"
  let behind ← tick nearby 1 3 0
  demand (receipt (← tick behind 1 15 0) == 0) "the rear of the face admitted an optical receipt"
  let distant ← tick nearby 1 1 0
  demand (receipt (← tick distant 1 15 0) == 0) "out-of-range reader saw mounted stock"
  let rem := readField l nearby "res_energy_mj" 2
  let reserve := readField l nearby "res_reserve_mj" 2
  let noPower := writeColU32 l nearby "field.res_energy_mj" 2 0
  let noPower := writeColU32 l noPower "field.res_reserve_mj" 2 (reserve + rem)
  demand (receipt (← tick noPower 1 15 0) == 0) "unpaid viewport action yielded a receipt"

  -- Simultaneous same-value writes still have exactly one winner. A local
  -- losing writer cannot bless a nonlocal winner's physical custody.
  let contest ← tickBoth nearby 1 14 14 5050
  demand (ink contest == 5050 && readField l contest "mounted_write_offer_v1" 2 == 3 && author contest == 0)
    "same-value winning legacy write did not clear custody, or a losing writer certified it"
  demand (receipt (← tick contest 1 15 0) == 0) "custody survived a nonlocal winning overwrite"
  demand (author (← tick contest 1 14 5050) == 3) "same-value local write could not reestablish custody"

  -- Move the mount within the very same supporting wall before any write.
  -- The old sight line cannot commission it, but the physically moved body can.
  let shifted := writeColU32 l atMount "field.mounted_scroll_u_dm" 0 40
  let wrongAim ← tick shifted 1 14 9090
  demand (author wrongAim == 0) "fixed origin commissioned a laterally moved mount"
  let shiftedNear ← tick shifted 1 2 0
  let shiftedStock ← tick shiftedNear 1 14 9090
  let shiftedEmpty ← tick shiftedNear 1 14 0
  demand (author shiftedStock == 3 && receipt (← tick shiftedStock 1 15 0) == 1)
    "committed face-local offset and moved body did not agree"
  let shiftedWrongAim ← tick shiftedStock 1 4 0
  demand (receipt (← tick shiftedWrongAim 1 15 0) == 0) "aperture snapped toward moved stock"

  -- Independent synthetic held-out patterns, never from a catalog. At
  -- (0,80,40) the actual first hits are x=-2 and x=1, or cells 17 and 18.
  -- Mutate each visible cell and an unobserved cell separately.
  let packet := fun frame a =>
    match readSoaVal 8 [] l frame "field.Sense__sensorium" .leech24 a with
    | .leech24V lanes => lanes
    | _ => []
  let optics := fun frame a => ((packet frame a)[21]?.getD (-1), (packet frame a)[22]?.getD (-1))
  let baseInk : Int := 109
  let baseStock ← tick atMount 1 14 baseInk
  let leftStock ← tick atMount 1 14 (baseInk + 2^17)
  let rightStock ← tick atMount 1 14 (baseInk + 2^18)
  let hiddenStock ← tick atMount 1 14 (baseInk + 2^23)
  let baseSeen ← tick baseStock 1 15 0
  let leftSeen ← tick leftStock 1 15 0
  let rightSeen ← tick rightStock 1 15 0
  let hiddenSeen ← tick hiddenStock 1 15 0
  let (lightL,lightR) := optics baseSeen 2
  let (inkL,clearR) := optics leftSeen 2
  let (clearL,inkR) := optics rightSeen 2
  demand (lightL > 0 && lightR > 0 && 0 < inkL && inkL < lightL && clearR == lightR &&
      0 < inkR && inkR < lightR && clearL == lightL) "actual rays did not resolve independent pigment cells"
  demand (ink hiddenStock != ink baseStock && packet hiddenSeen 2 == packet baseSeen 2)
    "an unobserved ink edit leaked into the exact packet"
  for unavailable in [previewRead, readEmpty, openWorld, (← tick behind 1 15 0),
      (← tick distant 1 15 0), (← tick noPower 1 15 0), (← tick baseSeen 1 0 0)] do
    demand (optics unavailable 2 == (0,0)) "an unavailable or expired aperture returned contrast"
  let simultaneous ← tickBoth baseStock 1 15 15 0
  demand (optics simultaneous 0 == (0,0) && optics simultaneous 1 == (0,0) &&
      optics simultaneous 2 == optics baseSeen 2) "other agents acquired someone else's sample"
  let spoof ← tickWithPreview baseStock 1 0 15 7919 (1 + 2^19)
  demand (readField l spoof "obs_library_glyph" 2 == 7919 && packet spoof 2 == packet baseSeen 2)
    "passive host preview affected the active resident packet"

  let some film := filmStep p "northlight_walled" | throw (IO.userError "authored snapshot lost")
  let view := WrelaBackends.eyePose 0 80 40 0 0 0 64
  let reverse := WrelaBackends.eyePose 0 80 70 0 64 0 0
  let sample := fun m pose => filmWord p l m film pose 9 9 4 4
  demand (sample nearby view != 0 && sample nearby view != sample emptyNear view)
    "front view did not observe the same committed mounted stock"
  demand (sample nearby reverse == sample emptyNear reverse)
    "occluded back face revealed ink occupancy"
  demand (sample openWorld view == sample openEmpty view)
    "open partition revealed a surface that is no longer present"
  let movedView := WrelaBackends.eyePose 40 80 40 0 0 0 64
  demand (sample shiftedStock view == sample shiftedEmpty view &&
      sample shiftedStock movedView != sample shiftedEmpty movedView)
    "film and physical aperture disagreed on the committed face-local transform"
  let leftView := WrelaBackends.eyePose (-2) 80 40 0 0 0 64
  let rightView := WrelaBackends.eyePose 1 80 40 0 0 0 64
  demand (sample baseStock leftView != sample leftStock leftView &&
      sample baseStock rightView == sample leftStock rightView &&
      sample baseStock leftView == sample rightStock leftView &&
      sample baseStock rightView != sample rightStock rightView &&
      sample baseStock leftView == sample hiddenStock leftView &&
      sample baseStock rightView == sample hiddenStock rightView)
    "viewer and body did not share the visible pigment sampling law"
  let target := ObserveTarget.humanScanout "northlight_walled" view 9 9 8 0
  let cert : ScanoutCert := ⟨9,9,8,observeTileSramBytes 8,0,0,32,1⟩
  let pipe := buildObservePipe (lowerToParIR p l) target cert
  demand (AuthoredFilm.accepted pipe target cert) "stock observer lost read-only snapshot admission"
  let lowering ← checked "stock observer modular WGSL lowering"
    (WrelaBackends.FilmModular.compile pipe film target (some 9))
  demand (lowering.isSome) "stock observer could not lower to the existing modular path"
  IO.println "Northlight mounted stock: paid custody and two actual contrast rays; held-out pigment, occlusion and preview controls; all-segment parity and checked view"

private def checkAlcoveAir (p : TypedDeclProg) (l : SoaLayout) : IO Unit := do
  let dry := initDeclMem p l
  -- Synthetic held-out control: move existing water from pore to vapour
  -- without adding mass or moving the observed material/camera.
  let pore := readField l dry "basin_pore"
  let vapour := readField l dry "basin_vapour"
  demand (pore > 0) "the optical moisture control lost its source"
  let wet := writeColU32 l dry "field.basin_pore" 0 0
  let wet := writeColU32 l wet "field.basin_vapour" 0 (vapour + pore)
  demand ((evalLaws p l dry).all (·.2) && (evalLaws p l wet).all (·.2))
    "optical moisture ablation violated a world conservation law"
  let some film := filmStep p "northlight_walled" | throw (IO.userError "authored snapshot lost")
  let near := WrelaBackends.eyePose 120 80 305 0 0 0 64
  let far := WrelaBackends.eyePose 120 80 65 0 0 0 64
  let away := WrelaBackends.eyePose 120 80 65 (-64) 0 0 64
  let sample := fun frame pose => filmWord p l frame film pose 9 9 4 4
  let rgbDiff := fun (a b : Nat) => ([0, 8, 16] : List Nat).foldl
    (fun d shift =>
      let x := (a >>> shift) &&& 255
      let y := (b >>> shift) &&& 255
      d + (x - y) + (y - x)) 0
  let nearDelta := rgbDiff (sample dry near) (sample wet near)
  let farDelta := rgbDiff (sample dry far) (sample wet far)
  demand (farDelta > nearDelta && farDelta > 0)
    s!"committed vapour did not preferentially affect the long path: {nearDelta}, {farDelta}"
  demand (sample dry away != 0 && sample wet away != 0)
    "an upward ray escaped to an unlit placeholder"
  IO.println s!"Northlight optical air: conserved moisture transfer gives nearer/farther RGB deltas {nearDelta}/{farDelta}; upward ray lit."

private def checkAlcoveReflections (p : TypedDeclProg) (l : SoaLayout) : IO Unit := do
  let boot := initDeclMem p l
  let staged ← stageValues p l boot [("valley_cfg", 1)]
  let committed := (evalDeclStep p l staged).1
  demand ((evalLaws p l committed).all (·.2) && readField l committed "cell_water" 26 > 0)
    "reflectance baseline did not contain accepted conserved reach water"
  -- Optical ablation only: remove the existing derived Cell water from
  -- this one read-only sample, not the mass from the canonical world.
  let dry := writeColU32 l committed "field.cell_water" 26 0
  let some film := filmStep p "northlight_walled" | throw (IO.userError "authored snapshot lost")
  let down := fun x z => WrelaBackends.eyePose x 24 z 64 0 0 64
  let sample := fun m pose => filmWord p l m film pose 9 9 4 4
  demand (sample committed (down 80 120) != sample dry (down 80 120) &&
      sample committed (down 80 80) == sample dry (down 80 80))
    "wet material did not respond at its actual Cell, or leaked to a dry neighbour"

  let some bounce := p.steps.find? (·.name == "alcove_water_reflection")
    | throw (IO.userError "checked reflected path missing")
  let some sky := p.steps.find? (·.name == "alcove_air_hdr")
    | throw (IO.userError "checked air source missing")
  let types := p.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  let observe := fun (m : Mem) (st : TypedStepDecl) (args : List DeclVal) => do
    let locals := (st.params.map Prod.fst).zip args
    let ctx : EvalCtx := {prog := p, types, lay := l, mPrev := m, locals}
    let (value, after) := evalTypedExpr 512 ctx m st.body
    demand (sameFrame m after) s!"wet observer changed the complete frame at {st.name}"
    pure value
  let shade := fun (st : TypedStepDecl) (args : List DeclVal) => do
    return (← observe committed st args).asInt
  let reflected := fun closed => shade bounce
    ([.intV 0, .intV 0, .boolV closed] ++ ([0,40,0,-180,180,20] : List Int).map DeclVal.intV ++
      [.boolV false,.intV 0,.intV 0,.intV 0,.intV 0,.intV 320,.intV 320])
  let openAir ← shade sky [ .intV 0,.intV 180,.intV 180,.intV 20 ]
  let openWater ← reflected false
  let closedWater ← reflected true
  demand (openWater == openAir && closedWater != openAir)
    "water returned an always-sky reflection through the real partition"

  -- Ask the ordinary movement channels for a real grazing view of Cell 26:
  -- (-4000,2400,2000) mm maps to (80,24,80) dm. The fixed rotor is the
  -- independently emitted camera for a (0,-8429,14048) Q14 request. Its two
  -- center samples in the 320 padded square are rows 159/160 of the 180 crop.
  let moved ← stageValues p l committed [("visitor_motion_v1",1),
    ("visitor_motion_x_mm_v1",28769), ("visitor_motion_y_mm_v1",35169), ("visitor_motion_z_mm_v1",34769)]
  let grazing := (evalDeclStep p l moved).1
  demand ((evalLaws p l grazing).all (·.2) && readField l grazing "visitor_motion_receipt_v1" == 1 &&
      readField l grazing "visitor_pose_x_mm_v1" == 4294963296 &&
      readField l grazing "visitor_pose_y_mm_v1" == 2400 &&
      readField l grazing "visitor_pose_z_mm_v1" == 2000)
    "wet grazing camera never reached the committed point"
  let some ray := p.steps.find? (·.name == "alcove_camera_ray")
    | throw (IO.userError "wet aperture lost checked camera ray")
  let some recv := p.steps.find? (·.name == "northlight_ground_receipt")
    | throw (IO.userError "wet aperture lost checked ground receipt")
  let some fresnel := p.steps.find? (·.name == "Cinema__schlick_fresnel_q8")
    | throw (IO.userError "wet aperture lost checked Fresnel")
  let water := readField l grazing "cell_water" 26
  let dryGrazing := writeColU32 l grazing "field.cell_water" 26 0
  let pose := WrelaBackends.eyePose 80 24 80 254 0 0 917
  -- Removing water also changes the primary coating. Instead, vary only
  -- the return value of the reflected path in a matched evaluator control;
  -- a bypassed reflection would then return identical film words.
  let dark := {bounce with body := .lit bounce.span .i32 bounce.body.clk bounce.body.scope 0}
  let black := {p with steps := p.steps.map fun st => if st.name == bounce.name then dark else st}
  let mut receivesBounce := false
  let mut affected := false
  for n in [159,160] do
    let params : List Int := [254,0,0,917,n,n,320,320]
    let .fiber8V lanes ← observe grazing ray (params.map DeclVal.intV)
      | throw (IO.userError "wet aperture missing film ray")
    let cell := (← observe grazing recv (([80,24,80] ++ params ++ [0,0,0]).map DeclVal.intV)).asInt % 128
    let gain := (← observe grazing fresnel [.intV (0 - (lanes[1]!)), .intV 5]).asInt
    -- e.g. Q8 Fresnel 10 applied to wet coating 120 gives weight 4.
    -- Do not pin the amount of water, radiance, sky color, or compiler work.
    demand (cell == 27 && (gain * Int.ofNat (min 128 water * 2)) / 256 > 0)
      "a supposed positive reflection control hit a dry cell, a wall, or a rig"
    affected := affected || filmWord p l grazing film pose 320 320 n.toNat n.toNat !=
      filmWord p l dryGrazing film pose 320 320 n.toNat n.toNat
    let control := fun model m => filmWord model l m film pose 320 320 n.toNat n.toNat
    demand (control p dryGrazing == control black dryGrazing)
      "a reflected path contributed to a zero-weight ray"
    receivesBounce := receivesBounce || control p grazing != control black grazing
  demand receivesBounce "grazing wet film bypassed its reflected path"
  demand affected "the actual grazing film ignored committed water"
  IO.println "Northlight wet optics: wet/dry neighbours, real reflected partition, and a reached 320-wide grazing view with nonzero checked reflection."

private def checkQuartzInterface (p : TypedDeclProg) (l : SoaLayout) (source : String) : IO Unit := do
  let disabled ← replaceOnce source "let reflect_quartz = primary && quartz && lane8_i32(rig, 0) >= 2;"
    "let reflect_quartz = false;"
  let (control,k) ← (sourceGraph disabled >>= compileWorld)
  let boot := initDeclMem p l
  let m := (evalDeclStep p l (← stageValues p l boot [("valley_cfg",1)])).1
  let other := (evalDeclStep control k (← stageValues control k (initDeclMem control k) [("valley_cfg",1)])).1
  demand (sameFrame m other && (evalLaws p l m).all (·.2)) "quartz optical ablation changed real world"
  let eval := fun name args => do
    let some st := p.steps.find? (·.name == name) | throw (IO.userError name)
    demand (st.params.length == args.length) s!"unexpected quartz witness signature: {name}"
    let types := p.raw.items.filterMap (fun | .typeDecl d => some d | _ => none)
    let ctx : EvalCtx := {prog := p, types, lay := l, mPrev := m, locals := (st.params.map Prod.fst).zip args}
    let (v, after) := evalTypedExpr 512 ctx m st.body
    demand (sameFrame m after) s!"quartz probe wrote state at {name}"
    pure v
  let some film := filmStep p "northlight_walled" | throw (IO.userError "live quartz film missing")
  let some bare := filmStep control "northlight_walled" | throw (IO.userError "quartz ablation lost film")
  let pose := WrelaBackends.eyePose 120 80 60 0 1 0 0
  -- Actual initial visitor, straight north-chart-facing (towards -Z).
  -- These are three independent primary observations in the same 320x180
  -- crop: a verified quartz plate, a basalt plate, and an empty opening.
  for (x,y,material) in ([(179,149,20),(162,104,21),(150,162,0)] : List (Nat × Nat × Int)) do
    let .fiber8V ray ← eval "alcove_camera_ray"
      (([0,1,0,0,x,y,320,320] : List Int).map DeclVal.intV)
      | throw (IO.userError "quartz fixture lost camera ray")
    let inputs : List Int := [120,80,60] ++ ray.take 3
    let depth := (← eval "alcove_scene_hit" (.boolV true :: inputs.map DeclVal.intV)).asInt
    let .fiber8V rig ← eval "alcove_rig_hit" (([0,0] ++ inputs ++ [depth]).map DeclVal.intV)
      | throw (IO.userError "quartz fixture lost real prism")
    let new := filmWord p l m film pose 320 320 x y
    let old := filmWord control k other bare pose 320 320 x y
    demand (rig[1]! == material && ((new != old) == (material == 20)))
      s!"quartz-only reflection affected material {rig[1]!} at {x}/{y}: {old} vs {new}"
  -- A separate facet is lit through a reflecting direction that crosses
  -- the closed partition. Only the actual obstruction changes in this ablation.
  let args := ([80,24,30,256,0,0,-4096,0,0,256,20] : List Int).map DeclVal.intV
  let bounced := fun closed => eval "alcove_quartz_environment"
    (.boolV closed :: args ++ [.boolV false,.intV 0,.intV 0,.intV 0,
      .intV 0,.intV 320,.intV 320,.intV 0])
  let openLight := (← bounced false).asInt
  let closedLight := (← bounced true).asInt
  let wallRay := fun closed => eval "alcove_scene_hit"
    (.boolV closed :: ([80,24,30,-256,0,0] : List Int).map DeclVal.intV)
  let openDistance := (← wallRay false).asInt
  let closedDistance := (← wallRay true).asInt
  demand (closedDistance > 0 && openDistance > closedDistance && closedLight != openLight)
    "quartz secondary ray ignored an actual nearer stone partition"
  IO.println "Northlight quartz: exact closed-world plate/basalt/gap classes, only quartz changes, secondary real wall occludes"

private theorem primaryHitPacking (hit shard : Int)
    (lo : -1 ≤ hit) (hi : hit ≤ 49152) (a : 0 ≤ shard) (b : shard ≤ 8) :
    -16 ≤ 16*hit+shard ∧ 16*hit+shard ≤ 786440 ∧
      (16*hit+shard)/16 = hit ∧ (16*hit+shard)%16 = shard := by omega

private def checkCommonPrimaryHit (p : TypedDeclProg) (l : SoaLayout) : IO Unit := do
  let initial := initDeclMem p l
  let stage := fun closed => do
    let input ← stageValues p l initial [("valley_cfg",if closed then 1 else 0)]
    let output := (evalDeclStep p l input).1
    demand ((evalLaws p l output).all (·.2) && readField l output "world_tick" == 1)
      "primary witness did not start in a real checked world"
    pure output
  let types := p.raw.items.filterMap (fun | .typeDecl d => some d | _ => none)
  let eval := fun (m : Mem) (name : String) (args : List DeclVal) => do
    let some step := p.steps.find? (·.name == name) | throw (IO.userError name)
    demand (step.params.length == args.length) "primary witness argument drift"
    let locals := (step.params.map Prod.fst).zip args
    let ctx : EvalCtx := {prog := p, types, lay := l, mPrev := m, locals}
    let (v,out) := evalTypedExpr 512 ctx m step.body
    demand (sameFrame m out) s!"first-hit route modified state at {name}"
    pure v
  let mut miss := false
  let mut floor := false
  let mut solid := false
  let mut prism := false
  let iv := List.map DeclVal.intV
  for closed in [false,true] do
    let m ← stage closed
    let .fiber8V oblique ← eval m "alcove_camera_ray" (iv [0,1,0,0,179,149,320,320])
      | throw (IO.userError "lost original real quartz direction")
    let rays : List (List Int) :=
      [[120,80,60,0,256,0],[120,80,60,0,-256,0],[120,80,60,-256,0,0],
       [120,80,60] ++ oblique.take 3]
    for ray in rays do
      let scene ← eval m "alcove_scene_hit" (.boolV closed :: iv ray)
      let .fiber8V oldRig ← eval m "alcove_rig_hit" (iv ([0,0] ++ ray ++ [scene.asInt]))
        | throw (IO.userError "undecodable original rig")
      let .fiber8V hit ← eval m "alcove_primary_hit" (iv ([0,0] ++ ray))
        | throw (IO.userError "undecodable shared primary")
      demand (hit.take 7 == oldRig.take 7 && hit[7]! / 16 == scene.asInt &&
        hit[7]! % 16 == oldRig[7]!) "common primary changed original hit, material or prism"
      miss := miss || scene.asInt == -1
      floor := floor || scene.asInt >= 32768 && oldRig[0]! < 0
      solid := solid || scene.asInt >= 0 && scene.asInt < 32768 && oldRig[0]! < 0
      prism := prism || oldRig[0]! >= 2 && oldRig[1]! == 20
  demand (miss && floor && solid && prism) "did not exercise every primary first-hit class"
  IO.println "Northlight common primary: signed miss, real floor/shell/rim and quartz lanes exact in both wall states."

private def checkAlcoveQuartzGround (p : TypedDeclProg) (l : SoaLayout)
    (source : String) : IO Unit := do
  let old ← replaceOnce source "let base = if ground >= 0 { ground } else { slate };"
    "let base = slate;"
  let (control,k) ← (sourceGraph old >>= compileWorld)
  let evolve := fun model layout m pins => do
    let staged ← stageValues model layout m (("valley_cfg",1) :: pins)
    let committed := (evalDeclStep model layout staged).1
    demand ((evalLaws model layout committed).length == 10 &&
      (evalLaws model layout committed).all (·.2)) "quartz walk violated conservation"
    pure committed
  let motion := fun (x y z : Int) =>
    [("visitor_motion_v1",1),("visitor_motion_x_mm_v1",32769+x),
      ("visitor_motion_y_mm_v1",32769+y),("visitor_motion_z_mm_v1",32769+z)]
  let prepare := fun model layout => do
    let a ← evolve model layout (initDeclMem model layout)
      (motion 4000 10000 4000 ++ [("agent_cmd0",3),("agent_cmd1",3)])
    demand (readField layout a "visitor_motion_receipt_v1" == 1 &&
      readField layout a "agent_x" 1 == 4 && readField layout a "agent_z" 1 == 3)
      "Study-to-Reach motion did not reach a real outer site"
    let b ← evolve model layout a (motion 7000 9300 4500 ++ [("agent_cmd0",3)])
    demand (readField layout b "visitor_motion_receipt_v1" == 1 &&
      readField layout b "visitor_pose_x_mm_v1" == 7000 &&
      readField layout b "visitor_pose_y_mm_v1" == 9300 &&
      readField layout b "visitor_pose_z_mm_v1" == 4500 &&
      readField layout b "wall_present" == 1) "quartz observer bypassed accepted pose or partition"
    let up ← evolve model layout b [("agent_cmd0",13)]
    let downstream ← evolve model layout b [("agent_cmd1",13)]
    let stock := fun m => (List.range 16).foldl (fun n j => n + readField layout m "weir_stone" j) 0
    let budget := fun m => (List.range 3).foldl (fun n j => n + readField layout m "res_energy_mj" j) 0
    demand (stock up == 1 && stock downstream == 1 &&
      readField layout up "weir_applied_actor_v1" 1 == 1 &&
      readField layout downstream "weir_applied_actor_v1" 2 == 2 &&
      budget up == budget downstream) "quartz proof used an unpaid or unequal placement"
    let settle := fun m => do
      let a ← evolve model layout m []
      let b ← evolve model layout a []
      evolve model layout b []
    return (← settle up, ← settle downstream)
  let (up,current) ← prepare p l
  let (oldUp,oldCurrent) ← prepare control k
  demand (sameFrame up oldUp && sameFrame current oldCurrent &&
    readField l up "cell_water" 28 < readField l current "cell_water" 28 &&
    readField l up "soil" 28 > readField l current "soil" 28 &&
    readField l up "wrack_load" 28 < readField l current "wrack_load" 28)
    "paired optical change touched physical frames or lacked a real settled stock contrast"
  let types := p.raw.items.filterMap (fun | .typeDecl d => some d | _ => none)
  let probe := fun (m : Mem) (name : String) (args : List DeclVal) => do
    let some st := p.steps.find? (·.name == name) | throw (IO.userError name)
    demand (st.params.length == args.length) "ground proof route signature drift"
    let ctx : EvalCtx := {prog := p, types, lay := l, mPrev := m, locals := st.params.map Prod.fst |>.zip args}
    let (value, out) := evalTypedExpr 512 ctx m st.body
    demand (sameFrame m out) "quartz route wrote the physical frame"
    pure value
  let iv := List.map DeclVal.intV
  let some goodFilm := filmStep p "northlight_walled" | throw (IO.userError "live film missing")
  let some coarseFilm := filmStep control "northlight_walled" | throw (IO.userError "quartz knockout missing")
  let pose := WrelaBackends.eyePose 190 93 105 102 (-336) 63 544
  let mut positives := 0
  for (x,y) in ([(148,164),(150,165),(167,166),(152,168)] : List (Nat × Nat)) do
    let .fiber8V ray ← probe up "alcove_camera_ray" (iv [102,-336,63,544,x,y,320,320])
      | throw (IO.userError "no actual camera ray")
    let head := [190,93,105]
    let d := ray.take 3
    let s := (← probe up "alcove_scene_hit" (.boolV true :: iv (head ++ d))).asInt
    let .fiber8V rig ← probe up "alcove_rig_hit" (iv ([0,0] ++ head ++ d ++ [s]))
      | throw (IO.userError "not actual quartz")
    demand (rig[1]! == 20 && rig[0]! >= 2) "paid witness did not strike real quartz"
    let t := rig[0]! * 10 / 256
    let launch := (head.zip d).map (fun (o,v) => o + v*t/256)
    let normals := (rig.drop 2).take 3
    let dot := ((d.zip normals).map (fun (a,b) => a*b)).foldl (·+·) 0
    let facing := min 256 (max 0 ((0-dot)/4096))
    let .fiber8V reflect ← probe up "alcove_quartz_direction" (iv (d ++ normals ++ [facing]))
      | throw (IO.userError "no actual secondary direction")
    let rd := reflect.take 3
    let hit := (← probe up "alcove_scene_hit" (.boolV true :: iv (launch ++ rd))).asInt
    let ground := (launch.zip rd).map (fun (o,v) => o + v*(hit%32768)/256)
    let id := (← probe up "northlight_floor_cell_id" (iv [ground[0]!,ground[2]!])).asInt
    demand (hit >= 32768 && id == 28) "any change outside the actually hit registered Cell gets no credit"
    let front ← probe up "northlight_ground_receipt"
      (iv [190,93,105,102,-336,63,544,x,y,320,320,0,0,0])
    demand (front.asInt == 0) "nearer quartz is first physical contact, not direct ground"
    let a := filmWord p l up goodFilm pose 320 320 x y
    let b := filmWord p l current goodFilm pose 320 320 x y
    let beforeA := filmWord control k oldUp coarseFilm pose 320 320 x y
    let beforeB := filmWord control k oldCurrent coarseFilm pose 320 320 x y
    if a != b && beforeA == beforeB then positives := positives + 1
  demand (positives ≥ 2) "equal-cost paid substrate did not causally enter the actual quartz reflection"
  IO.println s!"Northlight quartz ground: same reached camera and equal paid stones, {positives} reflected points respond to only the correctly sampled committed ground."

private def checkedSlateMaterial (p : TypedDeclProg) (l : SoaLayout)
    (closed occupied : Bool) (ray : List Int) : IO (Int × List Int) := do
  let m := initDeclMem p l
  let types := p.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  let args := .boolV closed :: ray.map DeclVal.intV
  let run : String → List DeclVal → IO DeclVal := fun name values => do
    let some st := p.steps.find? (·.name == name) | throw (IO.userError name)
    demand (st.params.length == values.length) s!"wrong chart fixture signature: {name}"
    let locals := (st.params.map Prod.fst).zip values
    let ctx : EvalCtx := {prog := p, types, lay := l, mPrev := m, locals}
    let (word, after) := evalTypedExpr 512 ctx m st.body
    demand (sameFrame m after) s!"material observation wrote state: {name}"
    pure word
  let hit ← run "alcove_scene_hit" args
  let .fiber8V material ← run "alcove_hit_material"
      (args ++ [hit,.boolV occupied,.intV 5050,.intV 0,.intV 80])
    | throw (IO.userError "slate lost actual first-hit material")
  return (hit.asInt, material)

private def checkAlcoveSlateChart (p : TypedDeclProg) (l : SoaLayout)
    (source : String) : IO Unit := do
  let rounded ← replaceOnce source
    "let ux = if refined { tx + tz } else { ((ox + oz) << 8) + (dx + dz) * hit };"
    "let ux = (hx + hz) * 256;"
  let rounded ← replaceOnce rounded "let vy = if refined { ty } else { (oy << 8) + dy * hit };"
    "let vy = hy * 256;"
  let (old, k) ← (sourceGraph rounded >>= compileWorld)
  let shape := "let alcove_stone = box(6, 160, 65) @ move(60, 80, 25);"
  let movedShape := "let alcove_stone = box(6, 160, 65) @ move(70, 80, 25);"
  let moved ← replaceOnce source shape movedShape
  let movedOld ← replaceOnce rounded shape movedShape
  let (pMoved,lMoved) ← (sourceGraph moved >>= compileWorld)
  let (kMoved,oMoved) ← (sourceGraph movedOld >>= compileWorld)
  -- Two accepted rays resolve distinct tangent samples within exactly the
  -- same quantized collision. Move the authored wall (not the hit result)
  -- and the probe origin by one metre in an independent source arm.
  for (c, lc, coarse, lk, offset) in [(p,l,old,k,0),(pMoved,lMoved,kMoved,oMoved,10)] do
    let first : List Int := [80+offset,24,26,-255,0,0]
    let second : List Int := [80+offset,24,26,-255,0,16]
    let (d0,m0) ← checkedSlateMaterial c lc true false first
    let (d1,m1) ← checkedSlateMaterial c lc true false second
    let (e0,o0) ← checkedSlateMaterial coarse lk true false first
    let (e1,o1) ← checkedSlateMaterial coarse lk true false second
    let witness : List Int := [66+offset,24,26,0,1,0,0]
    demand (d0 == 14 && d0 == d1 && d0 == e0 && e0 == e1 &&
      m0.drop 1 == witness && m1.drop 1 == witness && o0.drop 1 == witness && o0 == o1 &&
      m0[0]! != m1[0]!) "whole-dm slate alias persisted, or material changed the actual wall hit"
    for (closed,occupied,ray,tag) in [(false,false,second,[0,0,0]),
        (true,false,[80,24,120,0,-256,0],[1,0,0]),
        (true,true,[0,80,40,0,0,256],[0,1,1])] do
      let (dn,mat) ← checkedSlateMaterial c lc closed occupied ray
      let (dp,before) ← checkedSlateMaterial coarse lk closed occupied ray
      demand (dn == dp && mat == before && (mat.drop 4).take 3 == tag)
        "slate precision leaked to the open shell, floor or actual mounted pigment"
  IO.println "Northlight slate chart: actual same-dm rays resolve sub-dm mortar at two authored walls; exact open/floor/mount controls."

/-- Keep the original world metres' integer sample. Only the intermediate
    whole-dm ray depth is gone. This is the signed floor of the actual
    rational projection, including negative tangent coordinates. -/
private theorem floorPlaneTangent (origin dir height drop : Int) (pos : 0 < drop) :
    (origin * 256 + (dir * height * 256) / drop) / 10 =
      (origin * 256 * drop + dir * height * 256) / (drop * 10) := by
  have divides : drop ∣ origin * 256 * drop :=
    ⟨origin * 256, Int.mul_comm _ _⟩
  calc
    _ = ((origin * 256 * drop + dir * height * 256) / drop) / 10 := by
      rw [Int.add_ediv_of_dvd_left divides, Int.mul_ediv_cancel _ (by omega)]
    _ = _ := by
      rw [Int.ediv_ediv]
      simp [show ¬drop < 0 by omega]

private theorem floorPlaneNoWrap (o d h : Nat) (ho : o ≤ 1048576) (hd : d ≤ 256)
    (hh : h ≤ 16384) :
    d * h * 256 ≤ 1073741824 ∧
      o * 256 + d * h * 256 ≤ 1342177280 := by
  have h1 := Nat.mul_le_mul (Nat.mul_le_mul hd hh) (Nat.le_refl 256)
  have h2 := Nat.mul_le_mul ho (Nat.le_refl 256)
  omega

private def checkAlcoveFloorChart (p : TypedDeclProg) (l : SoaLayout) (source : String) : IO Unit := do
  let oldSource ← replaceOnce source
    "let shift = (d * clamp(oy, 0, 16384) * 256) / max(1, 0 - dy);"
    "let down = max(1, 0 - dy); let shift = d * ((clamp(oy, 0, 16384) * 256 + down - 1) / down);"
  let (old, k) ← (sourceGraph oldSource >>= compileWorld)
  -- Two rays land at exactly the same point on the fixed y=0 surface:
  -- 120 * 24 = 40 * 72. Their accepted integer ray depths differ.
  let near : List Int := [77,24,120,120,-169,0]
  let far : List Int := [77,72,120,40,-169,0]
  let (n0,m0) ← checkedSlateMaterial p l true false near
  let (n1,m1) ← checkedSlateMaterial p l true false far
  let (b0,o0) ← checkedSlateMaterial old k true false near
  let (b1,o1) ← checkedSlateMaterial old k true false far
  let sameFloor : List Int := [94,0,120,1,0,0,0]
  demand (n0 == 32768 + 37 && n1 == 32768 + 110 && n0 == b0 && n1 == b1 &&
    m0.drop 1 == sameFloor && m1 == m0 && o0.drop 1 == sameFloor && o1.drop 1 == sameFloor &&
    o0[0]! != o1[0]!) "floor reintroduced depth-dependent slate, or altered the geometric hit"
  let wall : List Int := [80,24,26,-255,0,16]
  let wallBefore ← checkedSlateMaterial old k true false wall
  let wallNow ← checkedSlateMaterial p l true false wall
  demand (wallBefore == wallNow && wallNow.1 == 14 && wallNow.2[5]! == 1)
    "floor tangent leaked to real partition optics"
  IO.println "Northlight floor: exact tangent texel shared across depths; geometry and opaque wall controls unchanged."

-- Negative or positive fractional part of a signed coordinate is represented
-- by its lower dm integer and a floor remainder in [0,255].
private theorem planarChartPackBound (x y z fx fy fz : Int)
    (hx : -512 ≤ x ∧ x ≤ 512) (hy : -512 ≤ y ∧ y ≤ 512)
    (hz : -512 ≤ z ∧ z ≤ 512)
    (sx : 0 ≤ fx ∧ fx < 256) (sy : 0 ≤ fy ∧ fy < 256) (sz : 0 ≤ fz ∧ fz < 256) :
    -32768 ≤ ((x+z)*256+fx+fz)/10 ∧ ((x+z)*256+fx+fz)/10 < 32768 ∧
      -32768 ≤ (y*256+fy)/10 ∧ (y*256+fy)/10 < 32768 := by omega

private def checkAlcovePlanarWall (p : TypedDeclProg) (l : SoaLayout)
    (source : String) : IO Unit := do
  let old ← replaceOnce source
    "let refined = (pure_x || pure_z) && (tx >> 8) == hx && (ty >> 8) == hy && (tz >> 8) == hz;"
    "let refined = false;"
  let (coarse,k) ← (sourceGraph old >>= compileWorld)
  let initial := "let alcove_stone = box(6, 160, 65) @ move(60, 80, 25);"
  let moved := "let alcove_stone = box(6, 160, 65) @ move(70, 80, 25);"
  let shifted ← replaceOnce source initial moved
  let shiftedOld ← replaceOnce old initial moved
  let (other,h) ← (sourceGraph shifted >>= compileWorld)
  let (otherCoarse,j) ← (sourceGraph shiftedOld >>= compileWorld)
  let checkPair := fun model layout muted mutedLayout (a b : List Int) (lane : List Int) (da db : Int) => do
    let (na,ma) ← checkedSlateMaterial model layout true false a
    let (nb,mb) ← checkedSlateMaterial model layout true false b
    let (oa,ba) ← checkedSlateMaterial muted mutedLayout true false a
    let (ob,bb) ← checkedSlateMaterial muted mutedLayout true false b
    demand (na == da && nb == db && oa == na && ob == nb &&
      ma == mb && ma.drop 1 == lane && ba.drop 1 == lane && bb.drop 1 == lane &&
      ba[0]! != bb[0]!) "the same rational wall point changed texel with distance or changed authority"
  -- 21*14 = 7*42 (east-facing actual x=66/76 plane), and 27*14 = 9*42
  -- (south-facing z=54 plane). This tests both signs of the plane denominator
  -- and signed x on the second wall. The weak rival uses accepted integer t.
  checkPair p l coarse k [80,24,26,-169,0,21] [108,24,26,-169,0,7] [66,24,27,0,1,0,0] 20 63
  checkPair other h otherCoarse j [90,24,26,-169,0,21] [118,24,26,-169,0,7] [76,24,27,0,1,0,0] 20 63
  checkPair p l coarse k [-26,24,40,27,0,169] [-26,24,12,9,0,169] [-24,24,54,0,1,0,0] 22 64
  for (wall,stock,ray,tag) in [(false,false,[80,24,26,-169,0,21],[0,0,0]),
      (true,false,[80,24,120,0,-256,0],[1,0,0]),
      (true,true,[0,80,40,0,0,256],[0,1,1]),
      (true,false,[80,24,26,-57,0,0],[0,1,0])] do
    let (a,v) ← checkedSlateMaterial p l wall stock ray
    let (b,z) ← checkedSlateMaterial coarse k wall stock ray
    demand (a == b && v == z && (v.drop 4).take 3 == tag)
      "wall projection reached open shell, physical floor, mounted pigment or grazing fallback"
  IO.println "Northlight planar walls: same material at two directions/depths on both actual partitions, independent shifted wall, exact nonwall and paid pigment."

private def checkOutdoorSubstrate (p : TypedDeclProg) (l : SoaLayout) : IO Unit := do
  let boot := initDeclMem p l
  let sampleChange := fun (id : Nat) =>
    let stock := readField l boot "soil" id
    let loose := readField l boot "wrack_load" id
    let moved := stock / 2
    let rest := writeColU32 l boot "field.soil" id (stock - moved)
    writeColU32 l rest "field.wrack_load" id (loose + moved)
  -- A synthetic read-only attribution, not a fabricated accepted action.
  -- Soil-to-loose transfer is on the existing common soil inventory only.
  let changed := sampleChange 26
  let nonSiteChanged := sampleChange 25
  demand (readField l boot "soil" 26 > 0 &&
      ([boot,changed,nonSiteChanged].all fun m => (evalLaws p l m).all (·.2)))
    "substrate control lost exact conservation"
  let some film := filmStep p "northlight_walled"
    | throw (IO.userError "checked film entry missing")
  let some pick := p.steps.find? (·.name == "northlight_ground_receipt")
    | throw (IO.userError "same-ray ground receipt missing")
  let down := fun x z => WrelaBackends.eyePose x 24 z 1 0 0 1
  let site := down 80 120
  let anotherSite := down 160 160
  let nonSite := down 40 120
  let wall := WrelaBackends.eyePose 0 80 40 48 65 (-20) 156
  let openWorld := fun m => writeColU32 l m "field.wall_present" 0 0
  for n in [9,33] do
    let sample := fun m pose => filmWord p l m film pose n n (n/2) (n/2)
    let cell := fun m pose => filmWord p l m pick pose n n (n/2) (n/2) % 128
    demand (cell boot site == 27 && cell boot anotherSite == 37 && cell boot nonSite == 26 &&
        cell boot wall == 0 && cell (openWorld boot) wall == 27)
      "substrate controls no longer intersect their promised physical cell/wall"
    demand (sample boot site != sample changed site &&
        sample boot anotherSite == sample changed anotherSite &&
        sample boot nonSite == sample nonSiteChanged nonSite &&
        sample boot wall == sample changed wall &&
        sample (openWorld boot) wall != sample (openWorld changed) wall)
      s!"committed soil didn't influence only its visible mapped outdoor site at raster {n}"
  IO.println "Northlight outdoor substrate: conserved local material, second-site and non-site isolation, real closed/open ray and two aperture resolutions."

private def checkPreviewIsolation (graph : ModuleGraph) (source : String) : IO Unit := do
  let source ← replaceOnce source "let ink_mix = (lane24(pkt, 21) * 31) ^ lane24(pkt, 22);"
    "let ink_mix = obs_library_glyph[a];"
  let (root, _) ← checked "preview bypass mutant parse" (declSpanParseUnit entry source.toUTF8)
  let raw ← checked "preview bypass mutant link"
    (monomorphizeWorld {graph with units := root :: graph.units.filter (·.path != entry)})
  match elabDeclProg raw with
  | .ok _ => throw (IO.userError "blanket accepted the raw host preview bypass mutant")
  | .error d => demand (d.code == "E3005") s!"wrong preview bypass rejection: {d.code} {d.message}"

-- The wire key has no collisions between admitted site/ordinal pairs
-- and zero remains available for the no-material result.
private theorem weirHandleInjective (a b i j : Int) (ia : 1 ≤ i) (ib : i ≤ 8)
    (ja : 1 ≤ j) (jb : j ≤ 8) (eq : (a+1)*16+i = (b+1)*16+j) :
    a = b ∧ i = j := by omega

private def readSnapshotWord (p : TypedDeclProg) (l : SoaLayout) (m : Mem)
    (name : String) (args : List Int) : IO Int := do
  let some entry := p.steps.find? (·.name == name) | throw (IO.userError name)
  demand (entry.snapshot && entry.params.length == args.length && entry.retTy == .i32)
    s!"bad material snapshot signature: {name}"
  let types := p.raw.items.filterMap (fun | .typeDecl t => some t | _ => none)
  let ctx : EvalCtx := {
    prog := p
    types := types
    lay := l
    mPrev := m
    locals := (entry.params.map Prod.fst).zip (args.map DeclVal.intV)
  }
  let (value, after) := evalTypedExpr 512 ctx m entry.body
  demand (sameFrame m after) s!"material read changed the snapshot: {name}"
  pure value.asInt

-- The raw receipt and the film share the checked camera projection and
-- nearest-hit query. This exercises real paid material/transport, not a
-- host-followed probe or a newly painted shape.
private def checkNativeRigCast (p : TypedDeclProg) (l : SoaLayout) (rs : List WordRegion) : IO Unit := do
  let boot := initDeclMem p l
  let settle := fun (cmd : Int) => do
    let staged ← stageValues p l boot [("valley_cfg", 0), ("agent_cmd0", cmd)]
    let reference := (evalDeclStep p l staged).1
    let .ok lowered := WordRegion.executeSchedule rs staged
      | throw (IO.userError "NativeRig movement did not lower")
    demand (sameFrame reference lowered && (evalLaws p l lowered).all (·.2)) "NativeRig motion changed lawful frame"
    pure lowered
  let home ← settle 0
  let moved ← settle 2
  demand (readField l home "agent_x" == 3 && readField l moved "agent_x" == 4 &&
      readField l home "agent_z" == 1 && readField l moved "agent_z" == 1 &&
      readField l home "res_energy_mj" == readField l moved "res_energy_mj" + 1)
    "the body did not make its actual paid four-metre movement"
  let cast := fun m (x z : Int) => readSnapshotWord p l m "alcove_floor_rig_transmission_q8"
    [0,0,x * 256 / 10,z * 256 / 10]
  -- A specific unobstructed front-to-light ray sees quartz, then an actual
  -- opening, then basalt. Do not accredit a box/silhouette proxy as a caster.
  for (x, expected) in ([(154,136),(156,256),(159,0)] : List (Int × Int)) do
    let absent ← cast boot x 36
    let before ← cast home x 36
    let after ← cast moved (x+40) 36
    let vacant ← cast moved x 36
    demand (absent == 256 && before == expected && after == expected && vacant == 256)
      s!"body shadow did not follow actual quartz/gap/basalt at {x}: {absent}/{before}/{after}/{vacant}"
  let some film := filmStep p "northlight_walled"
    | throw (IO.userError "NativeRig cast lost live observer")
  -- The observer is below the rig and the straight-down camera ray hits
  -- floor in both images; the independent upward key alone can see the body.
  let down := fun (m : Mem) (x : Int) => filmWord p l m film (WrelaBackends.eyePose x 24 36 64 0 0 64) 9 9 4 4
  let red := fun (m : Mem) (x : Int) => down m x &&& 255
  demand (red home 159 < red moved 159 && red moved 199 < red home 199 &&
      down home 156 == down moved 156)
    s!"shadow not projected on the live floor, or gap filled: old {down home 159}/{down moved 159}, moved {down home 199}/{down moved 199}, gap {down home 156}/{down moved 156}"
  IO.println "Northlight rig cast: quartz/gap/basalt transmit 136/256/0; still shadows follow one real paid four-metre move."

private def checkGroundJoin (p : TypedDeclProg) (l : SoaLayout) (rs : List WordRegion) : IO Unit := do
  let tick := fun m cmd => do
    let staged ← stageValues p l m [("valley_cfg", 1), ("agent_cmd0", cmd)]
    let source := (evalDeclStep p l staged).1
    let .ok actual := WordRegion.executeSchedule rs staged
      | throw (IO.userError "ground join WordRegion execution failed")
    demand (sameFrame source actual && (evalLaws p l actual).all (·.2))
      "paid ground-join tick lost full frame parity or conservation"
    pure actual
  let boot := initDeclMem p l
  let walked ← tick (← tick boot 3) 3
  demand (readField l walked "obs_cell_x" 0 == 3 && readField l walked "obs_cell_z" 0 == 3 &&
      readField l walked "obs_world_x_q8" 0 == 0 && readField l walked "obs_world_z_q8" 0 == 1536)
    "paid weir site and authored camera charts disagree"
  let placed ← tick walked 13
  let control ← tick walked 0
  demand (readField l placed "weir_applied_rock_v1" 1 == 1 &&
      readField l control "weir_applied_rock_v1" 1 == 0 &&
      readField l placed "rock" 1 + 1 == readField l control "rock" 1 &&
      readField l placed "res_energy_mj" 0 + 5 == readField l walked "res_energy_mj" 0)
    "weir intervention did not spend paid, conserved material"
  let retained := fun m site i => readSnapshotWord p l m "northlight_retained_weir_piece" [site,i]
  let accepted := fun m site => readSnapshotWord p l m "northlight_accepted_weir_piece" [site]
  let first ← accepted placed 1
  demand (first == 33 && (← retained placed 1 1) == first &&
      (← accepted control 1) == 0 && (← retained control 1 1) == 0 &&
      (← accepted placed 0) == 0 && (← retained placed 1 0) == 0 &&
      (← retained placed 1 2) == 0 && (← retained placed 1 9) == 0)
    "paid placement did not establish a unique bounded retained-material handle"
  let second ← tick placed 13
  let later ← tick second 0
  demand ((← accepted second 1) == 34 && (← retained second 1 1) == first &&
      (← retained second 1 2) == 34 && (← accepted later 1) == 0 &&
      (← retained later 1 1) == first && (← retained later 1 2) == 34)
    "retained handle changed after another material commit or receipt expiry"
  let impossible := writeColU32 l placed "field.weir_stone" 1 9
  demand ((← retained impossible 1 1) == 0)
    "out-of-domain retained counts licensed a material handle"
  let some query := p.steps.find? (·.name == "northlight_ground_receipt")
    | throw (IO.userError "ground integration receipt missing")
  let wxMm := 1000 * (readField l walked "obs_world_x_q8" 0 : Int) / 256
  let wzMm := 1000 * (readField l walked "obs_world_z_q8" 0 : Int) / 256
  let down := fun x z => WrelaBackends.eyePose x 24 z 64 0 0 64
  -- Same integer mm->dm conversion as the live visitor-pose adapter.
  let weirView := down (wxMm/100+120) (wzMm/100+60)
  let seamView := down (wxMm/100+200) (wzMm/100+60)
  let sample := fun m pose => filmWord p l m query pose 9 9 4 4
  let slot := fun n : Nat => n % 128
  let inflow := fun n : Nat => (n / 128) % 512
  let stone := fun n : Nat => n / 65536
  let picked := sample placed weirView
  let baseline := sample control weirView
  demand (slot picked == 28 && slot baseline == 28 && stone picked == 1 && stone baseline == 0 &&
      inflow picked == readField l placed "cell_inflow" 27 &&
      inflow baseline == readField l control "cell_inflow" 27 && inflow picked < inflow baseline)
    "visible weir footprint did not bind retained material and accepted inflow"
  let justDownstream := sample placed seamView
  demand (slot justDownstream == 30 && stone justDownstream == 0 &&
      inflow justDownstream == readField l placed "reach_seam_released_v1" &&
      inflow justDownstream == inflow (sample control seamView))
    "downstream showed premature or uncommitted flow"
  let after ← tick (← tick placed 0) 0
  let afterControl ← tick (← tick control 0) 0
  demand (inflow (sample after seamView) == readField l after "reach_seam_released_v1" &&
      inflow (sample afterControl seamView) == readField l afterControl "reach_seam_released_v1" &&
      inflow (sample after seamView) < inflow (sample afterControl seamView))
    "local paid placement did not propagate through the accepted downstream seam"

  let wallView := WrelaBackends.eyePose 0 80 40 15 0 0 64
  let opened := writeColU32 l placed "field.wall_present" 0 0
  demand (sample placed wallView == 0 && sample opened wallView != 0)
    "an opaque nearer hit leaked the ground receipt, or the open control had no ray"
  demand (sample placed (down 310 120) == 0 &&
      slot (sample placed (down 19 120)) == 25 &&
      slot (sample placed (down 20 120)) == 26)
    "finite chart bounds or half-open footprint picks changed"

  let target := ObserveTarget.humanScanout "northlight_walled" weirView 9 9 8 0
  let cert : ScanoutCert := ⟨9,9,8,observeTileSramBytes 8,0,0,32,1⟩
  let pipe := buildObservePipe (lowerToParIR p l) target cert
  demand (AuthoredFilm.accepted pipe target cert) "shared live camera lost read-only scanout checks"
  let compiled ← checked "checked dynamic read-only ground query"
    (WrelaBackends.FilmModular.compile pipe query target (some 9))
  demand (compiled.isSome) "committed chart lookup failed to lower on the checked film path"
  IO.println "Northlight ground join: exact live chart, paid stone handles and delayed seam readback, opaque and finite-margin controls"

private def checkSiteArbitration (p : TypedDeclProg) (l : SoaLayout)
    (regions : List WordRegion) : IO Unit := do
  let run := fun m a b => do
    let staged ← stageValues p l m
      [("valley_cfg",1),("agent_cmd0",a),("agent_cmd1",b),("shared_payload",65)]
    let .ok actual := WordRegion.executeSchedule regions staged
      | throw (IO.userError "site arbitration WordRegion failed")
    let ref := (evalDeclStep p l staged).1
    demand (sameFrame actual ref && (evalLaws p l actual).all (·.2))
      "site arbitration lost complete-frame parity or conservation"
    pure actual
  -- Move via the public bodily inputs. Both residents reach Terrace (4,3)
  -- from their own initial poses without switching off the Alcove wall.
  let boot := initDeclMem p l
  let together ← run (← run (← run boot 2 3) 3 0) 3 0
  let site := 2
  let word := fun m key i => readField l m key i
  demand (word together "agent_site_id" 0 == site && word together "agent_site_id" 1 == site &&
      word together "wall_present" 0 == 1) "site arbitration lacked two colocated bodies"
  let work ← run together 13 0
  let voice ← run together 13 6
  let scroll ← run together 13 15
  let none ← run together 0 6
  let double ← run together 13 13
  let mine ← run together 13 9
  let ore := word together "crust_fe" site
  let stock := word together "rock" site
  let prior := fun i => word together "res_energy_mj" i
  let placed := fun m actor => word m "weir_applied_actor_v1" site == actor &&
    word m "weir_applied_rock_v1" site == 1 &&
    word m "rock" site + 1 == stock &&
    word m "weir_stone" site == word together "weir_stone" site + 1
  let unplaced := fun m => word m "weir_applied_actor_v1" site == 0 &&
    word m "weir_applied_rock_v1" site == 0 && word m "rock" site == stock
  demand (placed work 1 && placed voice 1 && placed scroll 1 &&
      word voice "agent_spoke_ok" 1 == 1 && word scroll "agent_scroll_rd_ok" 1 == 1 &&
      word voice "res_energy_mj" 1 + 8 == prior 1 &&
      word voice "res_acoustic_mj" 1 == word together "res_acoustic_mj" 1 + 4 &&
      word scroll "res_energy_mj" 1 + 2 == prior 1 &&
      ([work,voice,scroll].all fun f => word f "res_energy_mj" 0 + 5 == prior 0))
    "real work was displaced by a paid non-site action or pricing changed"
  -- One radiated pulse is sampled, not deposited by each receiver.
  -- The work command and an idle control see the same co-located wave.
  for f in [voice,none] do
    demand (word f "peer_dist_dm" 0 == 0 && word f "peer_gain_q16" 0 == 65536 &&
        word f "peer_open_uj" 0 == 4000 && word f "peer_recv_uj" 0 == 4000 &&
        word f "obs_peer_byte_v1" 0 == 66 && word f "peer_recv_uj" 1 == 0)
      "co-located transfer amplified the paid pulse or fed back to its emitter"
  demand (unplaced none && word none "agent_spoke_ok" 1 == 1 &&
      placed double 2 && word double "res_energy_mj" 1 + 5 == prior 1)
    "speech manufactured stock or simultaneous competitors duplicated the transfer"
  demand (unplaced mine && word mine "mine_depth" site == word together "mine_depth" site + 1 &&
      word mine "crust_fe" site + 2 == ore && word mine "res_energy_mj" 1 + 5 == prior 1)
    "a real competing site operation did not retain its existing priority"
  for frame in [work,voice,scroll,none,double,mine] do
    for i in [:3] do
      demand (word frame "res_energy_mj" i + word frame "res_reserve_mj" i +
        word frame "res_heat_mj" i + word frame "res_acoustic_mj" i == 20000)
        "site arbitration charged a different owner's balances"
  IO.println "Northlight site arbitration: voice and scroll do not displace paid work; one conserved transfer and exact winning owner"

-- The one-tick receipt is provenance of contact, not what teaches the
-- resident. Match the effort and show the later, local physical stimulus.
private def checkLocalConstructionSense (p : TypedDeclProg) (l : SoaLayout)
    (regions : List WordRegion) : IO Unit := do
  let tick := fun m cmd0 cmd1 => do
    let staged ← stageValues p l m [
      ("valley_cfg", 1), ("agent_cmd0", cmd0), ("agent_cmd1", cmd1)]
    let ref := (evalDeclStep p l staged).1
    let .ok actual := WordRegion.executeSchedule regions staged
      | throw (IO.userError "local construction WordRegion execution failed")
    demand (sameFrame ref actual && (evalLaws p l actual).all (·.2))
      "paid construction observation divergence or broken conservation"
    pure actual
  let boot := initDeclMem p l
  let located ← tick (← tick boot 3 0) 3 0
  -- Read temperature-insensitive, non-destructive sham: inscribing costs
  -- 5 mJ (like placing), but no writable Alcove surface exists at z=3.
  let written ← tick located 13 0
  let sham ← tick located 14 0
  demand (readField l written "Teleop__paid" 0 == 13 && readField l sham "Teleop__paid" 0 == 14 &&
      readField l written "res_energy_mj" 0 == readField l sham "res_energy_mj" 0 &&
      readField l written "weir_applied_rock_v1" 1 == 1 && readField l sham "weir_applied_rock_v1" 1 == 0 &&
      readField l written "obs_weir_placed_v1" 0 == 1 && readField l sham "obs_weir_placed_v1" 0 == 0 &&
      readField l sham "scroll_word" == readField l located "scroll_word")
    "placement and equal-cost nonconstruction controls did not settle as expected"
  let observed ← tick written 0 3
  let equallyPaid ← tick sham 0 3
  demand (readField l observed "obs_weir_placed_v1" 0 == 0 &&
      readField l equallyPaid "obs_weir_placed_v1" 0 == 0)
    "stale action receipt survived into a later observation"
  let packet := fun m a =>
    match readSoaVal 8 [] l m "field.Sense__sensorium" .leech24 a with
    | .leech24V lanes => lanes
    | _ => []
  let waterLanes := fun m a =>
    [10,11,13].map fun j => ((packet m a)[j]?.getD (-1))
  let observedLanes := waterLanes observed 0
  let shamLanes := waterLanes equallyPaid 0
  let expected := fun m a => ["obs_local_water","obs_local_flow","obs_local_weir"].map
    fun name => Int.ofNat (readField l m name a)
  demand ((packet observed 0).length == 24 && observedLanes == expected observed 0 &&
      shamLanes == expected equallyPaid 0 &&
      (observedLanes.take 2) != shamLanes.take 2 &&
      observedLanes[2]? == some 1 && shamLanes[2]? == some 0)
    "retained local material and water response did not reach the checked packet"
  demand (packet observed 2 == packet equallyPaid 2 &&
      readField l observed "obs_weir_placed_v1" 2 == 0)
    "isolated resident could observe another site's construction"

  let shared ← tick observed 0 4
  demand (readField l shared "obs_cell_x" 1 == 3 && readField l shared "obs_cell_z" 1 == 3 &&
      waterLanes shared 0 == waterLanes shared 1 && readField l shared "obs_weir_placed_v1" 1 == 0)
    "nearby observer did not sense the same material and flow, or inherited authorship"
  let departed ← tick shared 4 0
  demand (readField l departed "obs_cell_x" 0 == 2 && readField l departed "obs_local_weir" 0 == 0 &&
      readField l departed "weir_stone" 1 == 1)
    "old site material followed the walking observer or vanished"

  -- Sensitivity control, never a production write: replay only the existing
  -- checked private policy from one identical entering frame, replacing
  -- measured hydrology lanes and tannin by the actual equal-cost sham's.
  -- No other input or private accumulator changes between these starts.
  let ls := packet observed 0
  let donor := packet equallyPaid 0
  let swapped := ls.zipIdx.map fun (v,i) =>
    if i == 10 || i == 11 || i == 13 then donor[i]?.getD v else v
  let swappedFrame := writeSoaVal 8 [] l observed "field.Sense__sensorium" .leech24 0 (.leech24V swapped)
  let swappedFrame := writeColU32 l swappedFrame "field.obs_local_tannin" 0
    (readField l equallyPaid "obs_local_tannin" 0)
  let policy := p.dynamics.filter (·.name == "policy")
  demand (policy.length == 1) "checked construction consumer not found"
  let pOnly := {p with dynamics := policy}
  let actual := (evalDeclStep pOnly l observed).1
  let ablated := (evalDeclStep pOnly l swappedFrame).1
  demand (readField l actual "mind_ssm_state" 0 != readField l ablated "mind_ssm_state" 0)
    "measured consequences did not reach the existing checked policy state"
  IO.println "Northlight construction sensory provenance: matched spend, expired receipt, same-site observer, isolation and SSM sensitivity"

private def checkResidentLedger (p : TypedDeclProg) (l : SoaLayout) (rs : List WordRegion)
    (source : String) (graph : ModuleGraph) : IO Unit := do
  let k := WrelaVerify.StagedLedger.northlightSlot p
  let wire := WrelaVerify.StagedLedger.northlight
  demand (WrelaVerify.StagedLedger.certifyNorthlight p l)
    "the real four resident balances and their three ordered transfers failed admission"
  let m ← stageValues p l (initDeclMem p l)
    [("valley_cfg",41),("agent_cmd0",6),("agent_cmd1",2),("shared_payload",65)]
  let .ok actual := WordRegion.executeSchedule rs m
      | throw (IO.userError "resident ledger WordRegion execution failed")
  let ref := (evalDeclStep p l m).1
  demand (sameFrame actual ref && (evalLaws p l actual).all (·.2))
    "real reserve/work/acoustic posting diverged or violated a law"
  let before := WrelaVerify.Projection.atEntry p l k m
  let plan := (List.range 3).foldl (fun mm i =>
    wire.transfers.foldl (fun ss t => WrelaVerify.StagedLedger.post l ss i t) mm) before
  let watched := WrelaVerify.Ledger.view l (WrelaVerify.StagedLedger.money wire 3)
  demand (WrelaVerify.Projection.equalOn watched actual plan)
    "canonical staged plan was not the live account posting"
  let books := fun i => wire.accounts.map (fun key => readField l actual key i)
  demand (books 0 == [1,19991,4,4] && books 1 == [7,19991,2,0] && books 2 == [8,19991,1,0])
    "same source balance did not fund reserve first, work second and radiate last"
  let hold := "      let held = clamp(pending_r_hold[a], 0, res_energy_mj[a]);\n      store res_energy_mj[a] = res_energy_mj[a] - held;\n      store res_reserve_mj[a] = res_reserve_mj[a] + held;\n"
  let spent := "      let spent = clamp(pending_r_spent[a], 0, res_energy_mj[a]);\n      store res_energy_mj[a] = res_energy_mj[a] - spent;\n      store res_heat_mj[a] = res_heat_mj[a] + spent;\n"
  let foreign ← replaceOnce source "clamp(pending_r_spent[a], 0, res_energy_mj[a])"
    "clamp(pending_r_spent[index_at(a, 2 - to_i32(a))], 0, res_energy_mj[a])"
  let reordered ← replaceOnce source (hold ++ spent) (spent ++ hold)
  let uncredited ← replaceOnce source "store res_acoustic_mj[a] = res_acoustic_mj[a] + rad;"
    "store res_acoustic_mj[a] = res_acoustic_mj[a];"
  for (name, mutant) in [("foreign owner quote",foreign),("reserve order",reordered),("missing credit",uncredited)] do
    let (root, _) ← checked name (declSpanParseUnit entry mutant.toUTF8)
    let (altered,layout) ← compileWorld { graph with units := root :: graph.units.filter (·.path != entry) }
    demand (!WrelaVerify.StagedLedger.certifyNorthlight altered layout)
      s!"exact live ledger admitted {name}"
  IO.println "Northlight resident ledger: exact reserve, work and acoustic posting; foreign quote, order and credit rejected"

def main (args : List String) : IO Unit := do
  demand (args.isEmpty || args == ["--rig-cast"] || args == ["--slate-chart"] || args == ["--floor-chart"] || args == ["--wall-chart"] || args == ["--quartz-ground"] || args == ["--primary-hit"])
    "usage: WrelaNorthlightRolloverSmoke.lean [--rig-cast | --slate-chart | --floor-chart | --wall-chart | --quartz-ground | --primary-hit]"
  if args.isEmpty then checkNestedIndex
  let source ← IO.FS.readFile (cartridgeRoot / entry)
  let graph ← sourceGraph source
  let (good, l) ← compileWorld graph
  if args == ["--slate-chart"] then
    checkAlcoveSlateChart good l source
    return
  if args == ["--floor-chart"] then
    checkAlcoveFloorChart good l source
    return
  if args == ["--wall-chart"] then
    checkAlcovePlanarWall good l source
    return
  if args == ["--quartz-ground"] then
    checkAlcoveAir good l
    checkAlcoveReflections good l
    checkQuartzInterface good l source
    checkAlcoveQuartzGround good l source
    return
  if args == ["--primary-hit"] then
    checkCommonPrimaryHit good l
    checkAlcoveQuartzGround good l source
    return
  let regions ← checked "Northlight WordRegion lowering" (WordRegion.lowerProgram (lowerToParIR good l))
  if args == ["--rig-cast"] then
    checkNativeRigCast good l regions
    return
  checkResidentLedger good l regions source graph
  checkMountedStock good l regions
  checkAlcoveAir good l
  checkAlcoveReflections good l
  checkNativeRigCast good l regions
  checkQuartzInterface good l source
  checkCommonPrimaryHit good l
  checkAlcoveQuartzGround good l source
  checkAlcoveSlateChart good l source
  checkAlcoveFloorChart good l source
  checkAlcovePlanarWall good l source
  checkOutdoorSubstrate good l
  checkGroundJoin good l regions
  checkSiteArbitration good l regions
  checkLocalConstructionSense good l regions
  checkPreviewIsolation graph source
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
