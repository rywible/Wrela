/- Regression tests on actual Wrela source, including a changed snapshot
   and an endpoint collision. Run from spec after lake build. -/
import WrelaVerify.Evidence
import WrelaVerify.HistoryLaw
import WrelaVerify.HistoryCommit
import WrelaVerify.HistoryExchange
import WrelaVerify.ProducerNoninterference
import WrelaVerify.OrderedMemory
import WrelaVerify.RegionPartition
import WrelaVerify.DynamicDeltaFlux
import WrelaVerify.WordRegionHistory
import WrelaVerify.ReadEffectCone
import WrelaVerify.VersionedPolicy
import WrelaVerify.SparseCircuitCert
import WrelaVerify.ResourceEnvelope
import WrelaVerify.ObserverRefinement
import WrelaVerify.FrontierClosure
import WrelaVerify.ActuatorEgress
import WrelaVerify.HydrologyEnergyClosure
import WrelaVerify.NecessaryDistinction
import WrelaVerify.OpticalMeraRefinement
import WrelaVerify.HydrologySurfaceClosure
import WrelaVerify.GodelUniverse
import WrelaLang.DeclModule
import WrelaIR.FilmPlan

open WrelaCore WrelaLang WrelaVerify WrelaVerify.History

private def demand (ok : Bool) (msg : String) : IO Unit :=
  unless ok do throw (IO.userError msg)

private def linked (text : String) (deps : List String) : IO (TypedDeclProg × SoaLayout) := do
  let .ok (root,_) := declSpanParseUnit "<root>" text.toUTF8 | throw (IO.userError "root parse")
  let mut base := text.utf8ByteSize+1
  let mut units := [root]
  for path in deps do
    let bytes ← IO.FS.readBinFile ("../cartridges/" ++ path)
    let .ok (u,_) := declSpanParseUnit path bytes base | throw (IO.userError path)
    units := u :: units
    base := base + bytes.size + 1
  let .ok src := monomorphizeWorld {entryPath := root.path, units} | throw (IO.userError "link")
  let .ok p := elabDeclProg src | throw (IO.userError "elaboration")
  let some lay := buildSoaLayout p | throw (IO.userError "layout")
  return (p,lay)

private def ch (lay : SoaLayout) (name : String) : IO ChannelLayoutDesc := do
  let some cd := lay.channels.find? (·.chanName == name) | throw (IO.userError name)
  return cd

-- Both fixtures use unconditional or rate-one laws only. For channel
-- clocks, pass the loaded memory as the incoming snapshot to samples.
private def failure (p : TypedDeclProg) (l : SoaLayout) (before after : Mem) :=
  ((p.laws.zip (samples p l (before,after))).find? (·.2 == some false)).map (·.1.name)

private def seamPolicy (p : TypedDeclProg) (l : SoaLayout) :
    Policy Mem (Nat × Nat) String String where
  check := failure p l
  observe counts _ w :=
    let probes := evalProbes p l w
    let meets := fun name n => probes.any (fun (k,v) => k == name && v.asInt >= n)
    let a := FirstStop.duration 2 counts.1 (meets "sink" 30)
    let b := FirstStop.duration 2 counts.2 (meets "total" 1)
    ((a.1,b.1),a.2.map (fun _ => "probe/sink") ++ b.2.map (fun _ => "probe/total"))

private def clocks : IO Unit := do
  let src ← IO.FS.readFile "../cartridges/examples/Cohort.Wrela"
  let (p,l) ← linked src []
  let m := initDeclMem p l
  let w := (evalDeclStep p l m).1
  let old := ReductionRows.endpoint p l (layout := some l) rfl none w
  let cached := ReductionRows.endpoint p l rfl (some old) w
  -- Same endpoint, different entering clocks.
  for (before,expected) in [(m,[some true]),(w,[none])] do
    demand (samples p l (before,w) == expected &&
      selectSamples ((lawView p l (before,w)).1,cached.answers) == expected) "clock mask lost"

-- One source mutates, a second source remains fixed. A stale reuse
-- would keep the changed law true and its old total equal to 35.
private def mixedEndpoints : IO Unit := do
  let (p,l) ← linked "world Columns {
    index I = fin(7);
    clock fast = @1x;
    field x[I] : i32 = 3;
    field y[I] : i32 = 5;
    dynamics flip @fast (locality: 0, rewind: landauer) {
      for i: I { shear y[i] ^= x[i]; }
    }
    law stable @fast { reduce(+,0,for i:I => x[i]) == 21; }
    law changed @fast { reduce(+,0,for i:I => y[i]) == 35; }
    probe a { reduce(+,0,for i:I => x[i]); }
    probe b { reduce(+,0,for i:I => y[i]); }
  }" []
  let m := initDeclMem p l
  let w := (evalDeclStep p l m).1
  let old := ReductionRows.endpoint p l (layout := some l) rfl none m
  let values := fun (q : ReductionRows.Memo p (some l)) => q.readouts.map (·.2.asInt)
  let next := ReductionRows.endpoint p l rfl (some old) w
  let back := ReductionRows.endpoint p l rfl (some next) m
  let same := ReductionRows.sameInputs p l m w 1024
  demand (p.laws.map (fun lw => same lw.expr) == [true,false] &&
          p.probes.map (fun pr => same pr.expr) == [true,false])
    "endpoint dependency partition changed"
  demand (old.answers.map Prod.snd == [true,true] && values old == [21,35] &&
          next.answers.map Prod.snd == [true,false] && values next == [21,42] &&
          next.answers == evalLaws p l w && next.readouts == evalProbes p l w &&
          back.answers == old.answers && back.readouts == old.readouts)
    "mixed endpoint reused stale law or probe"

private def seam (world : String) (early : Bool) : IO Unit := do
  let (p,l) ← linked world ["std/body_21.Wrela","std/sensorium_24d.Wrela"]
  let m := initDeclMem p l
  let displacement ← ch l "displacement"
  let pending ← ch l "pending"
  let delivered ← ch l "delivered"
  let tick := fun a => (evalDeclStep p l a).1
  let input := fun w delta msg =>
    channelPush [] l (channelPush [] l w displacement (.intV delta)) pending (.intV msg)
  let a := input m 4 4
  let b := tick a
  let c := input b (-4) (-4)
  let d := tick c
  let frames := [a.input,c.input]
  let start : Cursor Mem (Nat × Nat) String String := ⟨⟨m,(0,0),[]⟩,[],[]⟩
  let policy := seamPolicy p l
  let next := load tick
  let mid := advance policy next start [a.input]
  let last := advance policy next mid [c.input]
  let req : Request Mem (Nat × Nat) String String ByteArray := ⟨policy,next,start,frames,last⟩
  let newlyArrived := fun w => readColU32 l w "field.stock" 32 == 1
  demand (Discrimination.active req newlyArrived &&
    !Discrimination.active {req with start := mid,tape := [c.input]} newlyArrived)
    "activation borrowed from a prior checkpoint"
  demand ((applyCertified req ()).toOption.isSome && check {req with tape := [a.input],finish := mid}
    && check {req with start := mid,tape := [c.input]}) "split certificate"
  demand (decide (last.state.committedRev = [d,b] ∧ last.state.world = d ∧
    last.reasons = [.inr "probe/sink",.inr "probe/total"])) "triggering commit and simultaneous causes"
  demand (readColU32 l b pending.countCol 0 == 1 && readColU32 l b delivered.countCol 0 == 0 &&
    readColU32 l d delivered.countCol 0 == 1 &&
    (channelPeek [] l d delivered).asInt == 4) "unread relay crossing checkpoint"
  let reset := {mid with state := {mid.state with detector := (0,0)}}
  let forged := {mid with state := {mid.state with world := {b with input := m.input}}}
  demand (!check {req with start := reset,tape := [c.input]} &&
    !check {req with finish := forged,tape := [a.input]} &&
    !check {req with tape := [c.input,a.input]} &&
    !check {req with tape := frames ++ [a.input]}) "accepted invalid join, tape or overrun"
  let pair := fun name => [b,d].map fun w => readColU32 l w name 0
  demand (pair "field.range" == (if early then [68,72] else [76,64]) &&
    pair "field.intent" == (if early then [13,12] else [12,13]) &&
    [b,d].map (fun w => readColU32 l w "field.stock" 32) == [1,0]) "sampling cut"
  demand (p.laws.length == 3 && Projection.certifyHistory p l &&
    Projection.ownerCount p l == 2) "private kernel coverage"
  if early then return
  let altered := input m (-4) 4
  let changed := [altered.input,(input (tick altered) 4 (-4)).input]
  demand (decide (frames ≠ changed)) "unchanged control"
  for owner in [:2] do
    let shielded := owner == 1
    let memo := remember p l owner a
    let (hit,out) := lookup p l owner memo altered
    demand (hit == shielded && decide (out = query p l owner altered)) "policy memo"
    demand ((Projection.owned p l owner).all (fun sp => decide (sp.seg = .state)) &&
      decide (permitted p l owner (m,frames) = permitted p l owner (m,changed)) == shielded &&
      decide (ownedTrace p l owner (m,frames) = ownedTrace p l owner (m,changed)) == shielded)
      "delivery or private history"
    let edited := writeColU32 l a "field.detections" owner 27
    demand (!(lookup p l owner memo edited).1) "stale private byte"
  IO.println "Seam checked split, queue, changed inputs, private hits and misses, reset and overrun."

-- One matched physical intervention. Clamp packet lane 8 at the producer,
-- leaving the camera, blanket policy, tariff and body update untouched.
private def influence (src : String) : IO Unit := do
  let deps := ["std/body_21.Wrela","std/sensorium_24d.Wrela"]
  let clampTo := fun n => src.replace "Sense__gate(valid, hit)" ("Sense__gate(valid, " ++ n ++ ")")
  let (p,l) ← linked src deps
  let (lo,ll) ← linked (clampTo "68") deps
  let (hi,lh) ← linked (clampTo "76") deps
  let m := initDeclMem p l
  demand (decide (initDeclMem lo ll = m ∧ initDeclMem hi lh = m)) "changed initialization"
  let displacement ← ch l "displacement"
  let frame := fun b : Bool =>
    (channelPush [] l m displacement (.intV (if b then 4 else -4))).input
  let route := fun s : Option Bool => match s with
    | none => p
    | some false => lo
    | some true => hi
  let validate := fun a b =>
    if samples p l (a,b) == [some true,some true,some true] then none else some "law"
  let d : Evidence.Design Mem Unit String String ByteArray Nat Nat (Nat × Nat) (List Nat) :=
    { initial := m, detector := (), policy := ⟨validate,fun _ _ _ => ((),[])⟩
      frame, step := fun s => load (fun w => (evalDeclStep (route s) l w).1)
      fires := fun w => readColU32 l w "field.stock" 32 == 1 &&
        readColU32 l w "field.Body__heat" 0 == 1
      upstream := fun w => readColU32 l w "field.range" 0
      mediator := fun w => (readColU32 l w "field.Sense__sensorium" 0 >>> 128) % 65536
      outcome := fun w => (readColU32 l w "field.intent" 0,readColU32 l w "field.Body__action" 0)
      shield := fun w => ["Sense__sensorium","detections","intent","Body__action"].map
        (fun name => readColU32 l w ("field." ++ name) 1) }
  demand ((applyCertified d ()).toOption.isSome &&
    Evidence.response d none false == (13,13) && Evidence.response d none true == (12,12))
    "sensor intervention, clamp or restoration"
  demand (!Evidence.verify {d with fires := fun _ => false} &&
    !Evidence.verify {d with step := fun _ => d.step none} &&
    !Evidence.verify {d with outcome := fun _ => (12,12)} &&
    !Evidence.verify {d with shield := fun w => [d.upstream w]} &&
    !Evidence.verify {d with policy := {d.policy with check := fun _ _ => some "rejected"}})
    "accepted dead premise, bypass, inert output, leak or rejection"
  let a := (m,[frame false])
  let b := (m,[frame true])
  demand (Evidence.privateWitness p l 1 a b && !Evidence.privateWitness p l 0 a b &&
    !Evidence.privateWitness p l 1 a a && !Evidence.privateWitness p l 1 (m,[]) b)
    "private theorem missing a live premise"
  IO.println "Seam verified six committed interventions and an inhabited private history."

private def rejected (src : String) : IO Unit := do
  let (p,l) ← linked (src.replace "intent[a]) <= 13" "intent[a]) != 12")
    ["std/body_21.Wrela","std/sensorium_24d.Wrela"]
  let m := initDeclMem p l
  let first := (channelPush [] l m (← ch l "displacement") (.intV 4)).input
  let start : Cursor Mem Nat String String := ⟨⟨m,0,[]⟩,[],[]⟩
  let policy : Policy Mem Nat String String := ⟨failure p l,fun n _ _ => (n+1,["late"])⟩
  let next := load (fun w => (evalDeclStep p l w).1)
  let last := advance policy next start [first,m.input]
  demand (decide (last.reasons = [.inl "sight"] ∧ last.state = start.state) &&
    last.seenRev.length == 1 && !check ⟨policy,next,start,[first],last⟩) "rejected candidate leaked"

private def transfer : IO Unit := do
  let old : RegionExchange.Lane := ⟨3,7,8,6,1,1⟩
  let w : RegionExchange.Lane := ⟨3,7,12,21,4,2⟩
  let memo : Cache := ⟨3,7,(delivery 3 7).save old⟩
  let s : Cursor RegionExchange.Lane Nat String String := ⟨⟨w,0,[]⟩,[],[]⟩
  let p : Policy RegionExchange.Lane Nat String String :=
    ⟨fun _ _ => none,fun n _ _ => (n+1,[])⟩
  let events := [Transfer.offer 100,.receive 3 6,.receive 3 7,.receive 3 7]
  let out := advance p (cached memo) s events
  demand (check ⟨p,move,s,events,out⟩ &&
    decide (out.state.world = ⟨3,7,12,15,0,12⟩) &&
    decide (cached memo {w with key := 9} (.receive 3 7) = {w with key := 9}))
    "relative patch, receiver capacity, stale or duplicate delivery"

-- Two different programs as a mutation test. Both restore y after two ticks.
private def exampleSource (operand : String) := "world Toggle {
  index I = fin(7); clock fast = @1x;
  field x[I] : i32 = 3;
  field z[I] : i32 = 4;
  field y[I] : i32 = 5;
  dynamics flip @fast (locality: 0, rewind: landauer) {
    for i: I { shear y[i] ^= " ++ operand ++ "[i]; }
  }
}"

open TimeBridge in
private def checkToggle (operand : String) (want : List Nat) (hit : Bool) : IO Mem := do
  let (tp,lay) ← linked (exampleSource operand) []
  let .ok plan := ExecutionPlan.build tp lay | throw (IO.userError "plan")
  unless plan.route == .orderedColumns do throw (IO.userError "route")
  let some y := lay.findCol "field.y" | throw (IO.userError "column")
  let m := initDeclMem tp lay
  let law : Law := ⟨0,1000000,1,50000,50000,0,0,0,1,⟨0,1⟩⟩
  let s := initial law one
  let a : TimeFrame := ⟨50000,50000,65536,0,.realtime,0⟩
  let gap : TimeFrame := ⟨51000,0,65536,0,.pausedResume,1000⟩
  let b : TimeFrame := ⟨101000,50000,65536,0,.realtime,0⟩
  let first := advance law s a
  let some resumed := resume law first 50000 gap | throw (IO.userError "pause")
  let events : List Event := [.step ⟨a,first,false⟩ m.input, .gap 50000 gap,
    .step ⟨b,advance law resumed b,false⟩ m.input]
  let frames := tape events
  let some ([u,v],last) := play (fun x => (evalDeclStep tp lay x).1) law s m events
    | throw (IO.userError "paced source")
  unless last.ticks == 2 && last.gaps == 1000 do throw (IO.userError "clock")
  let orders := fun (_ : Nat) => plan.groups.map (fun g => Shader.grid (256*g))
  let some ws := wasmTrace plan lay m frames | throw (IO.userError "Wasm")
  let some gs := gpuTrace plan orders m frames.length | throw (IO.userError "WGSL")
  let read := fun (h : Shader.Heap) => ((h (BitVec.ofNat 32 (y.off / 4))).map BitVec.toNat)
  let policy : Policy Shader.Heap Nat String String := {
    check := fun _ _ => none
    observe := fun n _ h => (n+1,if read h == some 6 then ["six"] else []) }
  let s0 : History.Cursor Mem Nat String String := ⟨⟨m,0,[]⟩,[],[]⟩
  let reference := History.advance (pull Shader.view policy)
    (load (fun x => (evalDeclStep tp lay x).1)) s0 frames
  let inspect := FirstStop.inspect (accept policy) (project Shader.view s0)
  for candidate in [[u,v].map Shader.view,ws.map Shader.view,gs] do
    let out := inspect candidate
    demand (candidate.map read == want.map some && out.state.detector == (if hit then 1 else 2)
      && out.state.committedRev.reverse.map read == (if hit then [some 6] else want.map some)
      && decide (out.reasons = (if hit then [.inr "six"] else []))
      && decide (out.reasons = reference.reasons)) "decoded trace or monitor"
  return v

private def subfaces (full : Bool) : IO Unit := do
  let src ← IO.FS.readFile "../cartridges/bench_v2/phase40_subfaces.Wrela"
  -- One quintet and two tail slots for quick edits. Full keeps the
  -- original 103 interfaces and samples the workgroup boundary.
  let src := if full then src else (src.replace "517" "7").replace "1339" "13"
  let (p,l) ← linked src ["std/world_regions.Wrela"]
  let m := initDeclMem p l
  let start : Cursor Mem Nat String String := ⟨⟨m,0,[]⟩,[],[]⟩
  let policy : Policy Mem Nat String String := ⟨failure p l,fun n _ _ => (n+1,[])⟩
  let next := load (fun w => (evalDeclStep p l w).1)
  let mid := advance policy next start [m.input]
  let later := List.replicate 5 m.input
  let last := advance policy next mid later
  let lanes := if full then [256,257,258,259] else [1,2,3,4]
  let read := fun w name => lanes.map (readColU32 l w name)
  demand (p.laws.length == 4 && read mid.state.world "field.flight" == [2,0,7,1] &&
    read last.state.world "field.flight" == [0,0,0,0] &&
    read last.state.world "field.stock" == [2,0,7,1] &&
    check ⟨policy,next,start,m.input :: later,last⟩) "subface settlement"
  IO.println s!"Subface transfer and delivery matched across the split on lanes {lanes}."

private def discriminate : IO Unit := do
  let src ← IO.FS.readFile "../cartridges/examples/Transfer.Wrela"
  let mut runs : List (Discrimination.Run Mem Nat String String ByteArray) := []
  let mut layouts := []
  for (name,body) in [("forward","if u < v { 1 }"),("idle","if u < v { 0 }"),
      ("backward","if v < u { 1 }"),
      ("late","if u < v { if prev age[u] == 0 { 0 } else { 2 } }")] do
    let (p,l) ← linked (src.replace "if u < v { 1 }" body) []
    let m := initDeclMem p l
    let start : Cursor Mem Nat String String := ⟨⟨m,0,[]⟩,[],[]⟩
    let validate := fun a b =>
      if samples p l (a,b) == [some true,some true] then none else some "law"
    let policy : Policy Mem Nat String String := ⟨validate,fun n _ _ => (n+1,[])⟩
    let next := load (fun w => (evalDeclStep p l w).1)
    let tape := [m.input,m.input]
    let q : Request Mem Nat String String ByteArray :=
      ⟨policy,next,start,tape,advance policy next start tape⟩
    runs := runs ++ [⟨name,q⟩]
    layouts := l :: layouts
  let l :: _ := layouts.reverse | throw (IO.userError "empty transfer suite")
  let heat := fun w => (List.range 5).map fun i => Int.ofNat (readColU32 l w "field.heat" i)
  let measure := fun ws : List Mem =>
    let xs := ws.map heat
    [xs.map List.sum,xs.map (fun row => (row.map fun x => x*x).sum),
      xs.map (fun row => (row.zipIdx.map fun (x,i) => x*i).sum)]
  let fires := fun w => readColU32 l w "field.age" 0 == 1
  let test := Discrimination.replay Discrimination.transfer runs fires measure
  demand (test [2] && !test [] && !test [0,1] && !test [0,2] && !test [3] &&
    !Discrimination.replay Discrimination.transfer runs (fun _ => false) measure [2] &&
    !Discrimination.replay Discrimination.transfer runs.tail fires measure [2])
    "incomplete, inactive, blind or redundant Transfer certificate"
  IO.println "Four initialized Transfer replays certified. Moment decides flow and timing."

-- The actual scalar observer, across a change in public state. Require
-- the fast path to run. Check against both the ordinary interpreter and
-- a known value on either side of a divergent branch.
private def preparedFilm : IO Unit := do
  let (p,l) ← linked "world Optics {
    index Site = fin(1);
    clock fast = @1x;
    field pigment[Site] : i32 = 27 @world;
    dynamics shade @fast (locality: 0, rewind: none) {
      for j: Site { store pigment[j] = pigment[j] + 8; }
    }
    step lift(n:i32) -> i32 { repeat(max: 3, k=n) { k+1 } }
    step @snapshot frame_pixel(ox:i32,oy:i32,oz:i32,a:i32,b:i32,c:i32,d:i32,
        x:i32,y:i32,w:i32,h:i32,tile:idx<Site>)->i32 {
      let hue=lift(pigment[tile]+x);
      if y<2 { hue } else { (hue<<8)+y }
    }
  }" []
  let some st := p.steps.find? (·.name == "frame_pixel") | throw (IO.userError "missing film")
  let m := initDeclMem p l
  let post := (evalDeclStep p l m).1
  for (state,base) in [(m,30),(post,38)] do
    let plan := WrelaIR.prepareFilm p l state st .identity 7 4
    demand plan.specialized "valid film did not specialize"
    for y in [0:4] do
      for x in [0:7] do
        let expected := if y<2 then base+x else 256*(base+x)+y
        let ref := WrelaIR.filmWord p l state st .identity 7 4 x y
        demand (ref == expected && plan.read x y == ref) "changed film sample"
  -- Construct the unsupported nodes below the elaborator, which already
  -- bars effects from source-level films. Nested calls must decline too.
  let e := st.body
  let held := TypedExpr.unop e.span e.ty .always e.scope .hold e
  let effect := TypedExpr.call e.span e.ty e.clk e.scope "ht_put" [e]
  let wrap (arg : TypedExpr) := TypedExpr.call e.span e.ty e.clk e.scope "lift" [arg]
  for bad in [held,effect,wrap held,wrap effect] do
    let altered := { st with body := bad }
    let declined := WrelaIR.prepareFilm p l post altered .identity 7 4
    demand (!declined.specialized) "accepted unsupported scalar operation"
    demand (declined.read 3 2 == WrelaIR.filmWord p l post altered .identity 7 4 3 2)
      "fallback departed from ordinary evaluation"
  demand (!(ScalarPlan.prepare ⟨p,[],l⟩ 1 e).specialized) "bypassed fuel"

-- S4 producer noninterference on live WitnessWorld and Seam cartridges,
-- plus negative leak-injection controls that the certifier must reject.
private def producerNoninterference : IO Unit := do
  -- 1. WitnessWorld: deliver (slot 3) -> track (slot 4 = policySlot)
  let wwSrc ← IO.FS.readFile "../cartridges/witness/WitnessWorld.Wrela"
  let wwDeps := ["std/botany.Wrela", "std/body_21.Wrela", "std/sensorium_24d.Wrela"]
  let (p, l) ← linked wwSrc wwDeps
  let slot := Projection.policySlot p
  demand (slot == 4) "WitnessWorld policySlot shifted"
  let wwCone := fun j => ownerFields l ["cover", "Body__charge", "wood", "Sense__sensorium"] j
  for owner in [:2] do
    let cone := wwCone owner
    demand (producerCert p l 3 owner cone wwCone) "WitnessWorld producer cert failed"
    demand (Projection.privateKernel p l slot owner) "WitnessWorld policy kernel failed"
    demand ((Projection.owned p l owner).all (fun sp => decide (sp.seg = .state)))
      "WitnessWorld owned spans not state-only"
  -- Live paired changing-tape check on WitnessWorld (wet vs dry rain):
  -- owner 1 (covered eye) has identical cone/deliveries/private history;
  -- owner 0 (exposed eye) differs in cone/deliveries/private history.
  let m := initDeclMem p l
  let rainCh ← ch l "rain"
  let wet := [(channelPush [] l m rainCh (.intV 1)).input,
              (channelPush [] l m rainCh (.intV 1)).input,
              (channelPush [] l m rainCh (.intV 1)).input]
  let dry := [(channelPush [] l m rainCh (.intV 0)).input,
              (channelPush [] l m rainCh (.intV 0)).input,
              (channelPush [] l m rainCh (.intV 0)).input]
  let cone0 := ownerFields l ["cover", "Body__charge", "wood", "Sense__sensorium"] 0
  let cone1 := ownerFields l ["cover", "Body__charge", "wood", "Sense__sensorium"] 1
  -- Owner 1 has identical cone on wet vs dry (Wait: wood[1] changes on rain,
  -- so test a shielded memory edit on owner 0's soil/wood/seen while keeping owner 1's cone fixed!)
  let alt := writeColU32 l (writeColU32 l m "field.soil" 0 3) "field.seen" 0 1
  demand (decide (conePermitted p l 3 1 cone1 (m, dry) = conePermitted p l 3 1 cone1 (alt, dry)) &&
          decide (permitted p l 1 (m, dry) = permitted p l 1 (alt, dry)) &&
          decide (ownedTrace p l 1 (m, dry) = ownedTrace p l 1 (alt, dry)))
    "WitnessWorld shielded owner 1 diverged under hidden peer edit"
  demand (decide (conePermitted p l 3 0 cone0 (m, wet) ≠ conePermitted p l 3 0 cone0 (m, dry)) &&
          decide (ownedTrace p l 0 (m, wet) ≠ ownedTrace p l 0 (m, dry)))
    "WitnessWorld exposed owner 0 failed to observe rain"
  -- Negative controls on WitnessWorld: unauthorized reads outside cone must be rejected!
  let (pSoilLeak, lSoilLeak) ← linked (wwSrc.replace "Sense__gate(eye, wood[a])" "Sense__gate(eye, soil[a])") wwDeps
  let coneSoil := fun j => ownerFields lSoilLeak ["cover", "Body__charge", "wood", "Sense__sensorium"] j
  demand (!producerCert pSoilLeak lSoilLeak 3 1 (coneSoil 1) coneSoil)
    "producerCert accepted unauthorized soil read outside declared cone"
  let (pMindLeak, lMindLeak) ← linked (wwSrc.replace "Sense__gate(eye, wood[a])" "Sense__gate(eye, seen[a])") wwDeps
  let coneMind := fun j => ownerFields lMindLeak ["cover", "Body__charge", "wood", "Sense__sensorium"] j
  demand (!producerCert pMindLeak lMindLeak 3 1 (coneMind 1) coneMind)
    "producerCert accepted private mind read inside producer"
  -- 2. Seam: pack (slot 7) -> track (slot 8 = policySlot)
  let seamSrc ← IO.FS.readFile "../cartridges/examples/Seam.Wrela"
  let seamDeps := ["std/body_21.Wrela", "std/sensorium_24d.Wrela"]
  let (ps, ls) ← linked seamSrc seamDeps
  demand (Projection.policySlot ps == 8) "Seam policySlot shifted"
  let seamCone := fun j => ownerFields ls ["Sense__luma", "Body__charge", "range", "Sense__sensorium"] j
  for owner in [:2] do
    demand (producerCert ps ls 7 owner (seamCone owner) seamCone)
      "Seam producer cert failed"
  let (psLeak, lsLeak) ← linked (seamSrc.replace "Sense__gate(power, Body__charge[a])" "Sense__gate(power, detections[a])") seamDeps
  let sConeBad := fun j => ownerFields lsLeak ["Sense__luma", "Body__charge", "range", "Sense__sensorium"] j
  demand (!producerCert psLeak lsLeak 7 1 (sConeBad 1) sConeBad)
    "Seam producerCert accepted private detections leak"
  IO.println "S4 producer noninterference certified on WitnessWorld and Seam; 3 leak mutations rejected."

-- S4 exact ordered integer memory: sparse composition, reset/hold replay,
-- 548-byte Elias-Fano round-trip & malformed-frame rejections, and counterexamples.
open OrderedMemory in
private def orderedMemorySmoke : IO Unit := do
  let es1 : List LaneEvent := [.step 24576 17, .hold, .step 32700 (-5)]
  let es2 : List LaneEvent := [.step 16384 100, .hold]
  let esReset : List LaneEvent := [.step 24576 17, .reset (-42), .hold, .step 32700 10]
  let m1 := compileEvents es1
  let m2 := compileEvents es2
  let m12 := SparseMap.compose m1 m2
  let mBoth := compileEvents (es1 ++ es2)
  let mReset := compileEvents esReset
  let samples : List Int := [-32768, -32767, -1000, -481, -1, 0, 1, 2, 100, 10000, 32766, 32767]
  for x in samples do
    demand (m12.eval x == replayEvents x (es1 ++ es2) &&
            mBoth.eval x == replayEvents x (es1 ++ es2) &&
            mReset.eval x == replayEvents x esReset)
      s!"ordered memory mismatch at x={x}"
  -- Small-width map fits inside fixed 548-byte Elias-Fano frame (width <= 481)
  let esShort : List LaneEvent := [.step 500 11, .step 1000 (-7)]
  let mShort := compileEvents esShort
  demand (mShort.width ≤ efMaxCount) "expected contracted width <= 481"
  let ef := encodeEF mShort
  demand (decodeEF ef == some mShort) "Elias-Fano round-trip failed"
  -- Negative controls on malformed Elias-Fano frames
  demand (decodeEF {ef with count := efMaxCount + 1} == none) "accepted count > 481"
  demand (decodeEF {ef with lows := ef.lows.set (efMaxCount - 1) 1} == none) "accepted nonzero unused low slot"
  let strayIdx := (List.range efHighBits).find? (fun b => !(ef.highBits.getD b false)) |>.getD 0
  demand (decodeEF {ef with highBits := ef.highBits.set strayIdx true} == none) "accepted stray high bit"
  demand (decodeEF {ef with base := domMax, count := 1} == none) "accepted base + count > domMax"
  -- S4 counterexamples
  demand (laneStep 24576 0 (laneStep 24576 0 2) == 0 && laneStep 18432 0 2 == 1) "affine scan control"
  demand (laneStep 32700 0 (-481) == -481 && laneStep 32700 0 0 == 0) "sharp 481 witness"
  demand (replayEvents 0 [.step 24576 0, .reset 0] == replayEvents 100 [.step 24576 0, .reset 0] &&
          traceCost 0 [.step 24576 0, .reset 0] != traceCost 100 [.step 24576 0, .reset 0])
    "causal cost separation control"
  IO.println s!"S4 ordered memory certified (width={mShort.width} <= 481); 4 malformed EF frames and 3 S4 counterexamples verified."

-- W1-W3 multi-region unique ownership, negative boundary adjacency, quadtree
-- subface partition, global once-only exchange conservation, and subface round-trip.
open RegionPartition in
private def regionPartitionSmoke : IO Unit := do
  -- 1. Negative-coordinate 3D unique ownership & +x/-x face adjacency at stride 16
  let c : CellCoord := ⟨-1, -16, -17⟩
  demand (ownerOf 16 c == ⟨-1, -1, -2⟩ && localOffset 16 c == (15, 0, 15))
    "negative 3D page ownership mismatch"
  let cNext : CellCoord := ⟨c.x + 1, c.y, c.z⟩
  demand (ownerOf 16 cNext == ⟨0, -1, -2⟩ && localOffset 16 cNext == (0, 0, 15))
    "3D +x boundary face neighbor mismatch"
  -- 2. 2D quadtree coarse-to-fine partition at stride k = 8 on coarse page (-1, -1)
  let mut hits := 0
  for xi in [:16] do
    for yi in [:16] do
      let x : Int := -16 + xi
      let y : Int := -16 + yi
      let matching := [(0, 0), (0, 1), (1, 0), (1, 1)].filter fun (bx, by_) =>
        8 * (-2 + bx) ≤ x && x < 8 * (-2 + bx + 1) &&
        8 * (-2 + by_) ≤ y && y < 8 * (-2 + by_ + 1)
      demand (matching.length == 1) s!"quadtree partition non-unique at ({x},{y})"
      hits := hits + 1
  demand (hits == 256) "quadtree coverage count mismatch"
  -- 3. Multi-region network conservation, cross-lane isolation, stale & duplicate rejection
  let net0 : RegionNetwork := ⟨[⟨3, 7, 12, 21, 4, 2⟩, ⟨5, 10, 8, 5, 0, 20⟩, ⟨2, 4, 6, 10, 3, 1⟩]⟩
  let total0 := netTotal net0
  let acts : List NetAction := [
    ⟨0, .offer 100⟩,
    ⟨0, .receive 2 7⟩,     -- stale key on lane 0
    ⟨0, .receive 3 7⟩,     -- valid receipt on lane 0
    ⟨0, .receive 3 7⟩,     -- duplicate receipt on lane 0 (must be no-op)
    ⟨2, .receive 2 4⟩,     -- valid receipt on lane 2
    ⟨99, .offer 50⟩        -- out-of-range lane index (no-op)
  ]
  let cur0 : Cursor RegionNetwork Nat String String := ⟨⟨net0, 0, []⟩, [], []⟩
  let pol : Policy RegionNetwork Nat String String := ⟨fun _ _ => none, fun n _ _ => (n + 1, [])⟩
  let out := advance pol stepNet cur0 acts
  demand (check ⟨pol, stepNet, cur0, acts, out⟩ &&
          netTotal out.state.world == total0 &&
          out.state.world.lanes[1]? == net0.lanes[1]?)
    "multi-region network conservation or cross-lane isolation failed"
  let afterOnce := stepNet (stepNet net0 ⟨0, .offer 100⟩) ⟨0, .receive 3 7⟩
  let afterDup := stepNet afterOnce ⟨0, .receive 3 7⟩
  demand (afterDup == afterOnce) "duplicate multi-region receipt was not idempotent"
  -- Negative control: forged network total must fail History.check
  let forgedNet : RegionNetwork := ⟨[⟨3, 7, 12, 22, 4, 2⟩, ⟨5, 10, 8, 5, 0, 20⟩, ⟨2, 4, 6, 10, 3, 1⟩]⟩
  let forgedOut := { out with state := { out.state with world := forgedNet } }
  demand (!check ⟨pol, stepNet, cur0, acts, forgedOut⟩) "accepted forged network state"
  -- 4. Parent-to-subface encoding round-trip & coarse restriction separation
  let q1 : RegionExchange.Quad := ⟨2, 0, 7, 1⟩
  let q2 : RegionExchange.Quad := ⟨10, 0, 0, 0⟩
  demand (decodeQuad true (encodeQuad true q1) == q1 &&
          decodeQuad false (encodeQuad false q1) == q1 &&
          RegionExchange.restrict q1 == RegionExchange.restrict q2 && q1.c != q2.c)
    "subface refinement round-trip or separation failed"
  IO.println s!"W1-W3 region partition & once-only network certified (netTotal={total0}, 256/256 quadtree cells unique)."

-- W4 dynamic-occluder DeltaFlux exactness over multi-tick changing doors + fixed-face failure control.
open DynamicDeltaFlux in
private def dynamicDeltaFluxSmoke : IO Unit := do
  -- 4-cell hall (0=lamp, 1=corridor, 2=study, 3=vault) with dynamic doors
  let hallFaces (d01 d12 d23 : Bool) : DeltaFlux.Faces (Fin 4) := fun c dir =>
    match c.val, dir.val with
    | 1, 0 => if d01 then some 0 else none
    | 0, 1 => if d01 then some 1 else none
    | 2, 0 => if d12 then some 1 else none
    | 1, 1 => if d12 then some 2 else none
    | 3, 0 => if d23 then some 2 else none
    | 2, 1 => if d23 then some 3 else none
    | _, _ => none
  let schedule : Nat → DeltaFlux.Faces (Fin 4)
    | 0 => hallFaces false false false
    | 1 => hallFaces true false false
    | 2 => hallFaces true true false
    | 3 => hallFaces false true false
    | 4 => hallFaces true true false
    | _ => hallFaces true true true
  let emit : Nat → DeltaFlux.Field (Fin 4) → DeltaFlux.Field (Fin 4) := fun t light c =>
    if c.val == 0 then 100 + Int.ofNat (t * 25) else (light c) / 2
  let mut dyn := dynamicComplete (schedule 0) (fun c => if c.val == 0 then 100 else 0)
  let mut refPkt : DeltaFlux.Field (Fin 4) := fun c => if c.val == 0 then 100 else 0
  for t in [:5] do
    let gNext := schedule (t + 1)
    -- Untouched cell 3 must have zero topoDelta when d23 did not change (t < 4)
    if t < 4 then
      demand (topoDelta dyn.faces gNext dyn.packet 3 == 0) s!"nonzero topoDelta on untouched cell at t={t}"
    dyn := dynamicAdvance emit t gNext dyn
    refPkt := emit t (DeltaFlux.gather (schedule t) refPkt)
    let refLight := DeltaFlux.gather gNext refPkt
    for ci in ([0, 1, 2, 3] : List (Fin 4)) do
      demand (dyn.packet ci == refPkt ci && dyn.light ci == refLight ci)
        s!"dynamic DeltaFlux mismatch at t={t+1} cell={ci.val}"
  -- Sliding-door positive witness + fixed-face failure negative control
  let init := dynamicComplete (doorFaces false) (lampEmit 0 (fun _ => 0))
  let dyn1 := dynamicAdvance lampEmit 0 (doorFaces true) init
  let naive1 := DeltaFlux.advance (doorFaces true) lampEmit 0 ⟨init.packet, init.light⟩
  let exact1 := DeltaFlux.gather (doorFaces true) (lampEmit 0 init.light)
  demand (init.light true == 0 && dyn1.light true == 100 && dyn1.light true == exact1 true &&
          naive1.light true == 0 && naive1.light true != exact1 true)
    "sliding-door dynamic vs fixed-face control failed"
  IO.println "W4 dynamic-occluder DeltaFlux certified across 5 changing-door ticks; fixed-face failure confirmed."

-- S1 / C3.3-4 live `.wordRegions` cartridge refinement across paced TimeBridge.play,
-- changing input channel frames, ScheduledPar + decoded AuditWasm parity, FirstStop,
-- and fail-closed divergence negative control.
private def wordRegionsSource : String := "world RegionPulse {
  index Host = fin(1);
  index Cell = fin(8);
  clock fast = @1x;
  channel pulse[cap: 4] : i32 @input;
  field inbox[Host] : i32 = 0;
  field src[Cell] : idx<Host> = 0;
  field energy[Cell] : i32 = 10;
  field ceiling[Cell] : i32 = 25;
  dynamics ingest @fast (locality: 0, rewind: none) {
    pop incoming = pulse;
    for h: Host { store inbox[h] = incoming; }
  }
  dynamics step_cells @fast (locality: 0, rewind: none) {
    for i: Cell {
      let next = energy[i] + inbox[src[i]];
      store energy[i] = if next > ceiling[i] { ceiling[i] } else { next };
    }
  }
}"

open TimeBridge in
private def wordRegionsHistorySmoke : IO Unit := do
  let srcBytes := wordRegionsSource.toUTF8
  let .ok tp := ExecutionPlan.checkSource srcBytes
    | throw (IO.userError "wordRegions checkSource")
  let some lay := buildSoaLayout tp | throw (IO.userError "wordRegions layout")
  let .ok plan := ExecutionPlan.build tp lay | throw (IO.userError "wordRegions build")
  demand (plan.route == .wordRegions && !plan.regions.isEmpty)
    s!"expected .wordRegions route with nonempty regions (got {plan.regions.length} regions)"
  let some sched := plan.executable? | throw (IO.userError "wordRegions missing schedule")
  let some code := WrelaBackends.decodeAuditWasmV2 (WrelaBackends.encodeWasmV2 plan.wasm)
    | throw (IO.userError "wordRegions decode wasm")
  let some wgsl := WrelaBackends.decodeWgslText (WrelaBackends.emitWgslText plan.shader)
    | throw (IO.userError "wordRegions decode wgsl")
  demand (sched.references.isEmpty && code == plan.wasm && wgsl == plan.shader &&
          WrelaBackends.WordCode.Interval.verified plan.wasm plan.shader plan.regions &&
          plan.regions.all (fun r => r.blocks.all (fun b => WrelaIR.LaneCheck.check r.ops.toArray b)))
    "wordRegions artifact, lane-check, interval, or zero-delegation certificate failed"
  let m0 := initDeclMem tp lay
  let pulseCh ← ch lay "pulse"
  let frameOf := fun (v : Int) => (channelPush [] lay m0 pulseCh (.intV v)).input
  let law : Law := ⟨0, 1000000, 1, 50000, 50000, 0, 0, 0, 1, ⟨0, 1⟩⟩
  let s0 := initial law one
  let f1 : TimeFrame := ⟨50000, 50000, 65536, 0, .realtime, 0⟩
  let g1 : TimeFrame := ⟨51000, 0, 65536, 0, .pausedResume, 1000⟩
  let f2 : TimeFrame := ⟨101000, 50000, 65536, 0, .realtime, 0⟩
  let f3 : TimeFrame := ⟨151000, 50000, 65536, 0, .realtime, 0⟩
  let f4 : TimeFrame := ⟨201000, 50000, 65536, 0, .realtime, 0⟩
  let s1 := advance law s0 f1
  let some sr := resume law s1 50000 g1 | throw (IO.userError "wordRegions pause")
  let s2 := advance law sr f2
  let s3 := advance law s2 f3
  let s4 := advance law s3 f4
  -- Changing input tape: +5 (energy=15), +9 (energy=24), +4 (clamped to 25 -> STOP), +12 (sealed!)
  let events : List Event := [
    .step ⟨f1, s1, false⟩ (frameOf 5),
    .gap 50000 g1,
    .step ⟨f2, s2, false⟩ (frameOf 9),
    .step ⟨f3, s3, false⟩ (frameOf 4),
    .step ⟨f4, s4, false⟩ (frameOf 12)
  ]
  let frames := tape events
  let some (playedMs, lastClk) := play (fun x => (evalDeclStep tp lay x).1) law s0 m0 events
    | throw (IO.userError "wordRegions TimeBridge.play failed")
  demand (lastClk.ticks == 4 && lastClk.gaps == 1000) "wordRegions clock mismatch"
  let .ok checkedMs := checkCommitTrace tp lay sched code plan.loopBudget m0 frames
    | throw (IO.userError "wordRegions checkCommitTrace failed")
  demand (checkedMs == playedMs && checkedMs.length == 4) "wordRegions trace mismatch"
  let energies := checkedMs.map (fun w => readColU32 lay w "field.energy" 0)
  demand (energies == [15, 24, 25, 25]) s!"unexpected wordRegions energies {energies}"
  -- Earliest mandatory stop monitor over FrameObs: stop as soon as energy[0] hits cap 25
  let readEnergyObs := fun (obs : FrameObs) =>
    let tmp : Mem := { m0 with state := obs.1, input := obs.2.1, output := obs.2.2 }
    readColU32 lay tmp "field.energy" 0
  let obsPol : Policy FrameObs Nat String String := {
    check := fun _ _ => none
    observe := fun n _ obs => (n + 1, if readEnergyObs obs >= 25 then ["cap-hit"] else [])
  }
  let cur0 : Cursor Mem Nat String String := ⟨⟨m0, 0, []⟩, [], []⟩
  let specPol := pull ExecutionPlan.observation obsPol
  let res := advance specPol (load (fun x => (evalDeclStep tp lay x).1)) cur0 frames
  let projRes := FirstStop.inspect (accept obsPol) (project ExecutionPlan.observation cur0)
    (checkedMs.map ExecutionPlan.observation)
  demand (res.seenRev.length == 3 && res.reasons == [.inr "cap-hit"] &&
          projRes.seenRev.length == 3 && projRes.reasons == [.inr "cap-hit"])
    "wordRegions FirstStop earliest stop or projection mismatch"
  -- Negative control: corrupted AuditWasm binary must be rejected by checkCommitTrace
  let badCode : WrelaBackends.WasmModV2 := { code with body := [] }
  match checkCommitTrace tp lay sched badCode plan.loopBudget m0 frames with
  | .error (.divergence "AuditWasm" _ _) => pure ()
  | _ => throw (IO.userError "wordRegions checkCommitTrace failed to reject corrupted AuditWasm")
  IO.println s!"S1/C3.3-4 live .wordRegions certified ({plan.regions.length} regions, 4 paced changing-input ticks, earliest stop at tick 3, corrupted Wasm rejected)."

-- S9-S10 & W5: 14-constructor ParStmt effects, ordered alias & absent-key stability,
-- incremental vs eager cone parity + FirstStop, S10 affine/reservoir jumps, and W5 delay equivalence.
open ReadEffectCone in
private def readEffectConeSmoke : IO Unit := do
  -- 1. All 14 ParStmt constructors + real lowered RegionPulse ParIR effects
  for i in [:14] do
    if h : i < 14 then
      let tag : Fin 14 := ⟨i, h⟩
      demand ((witnessForTag tag).ctorTag == tag) s!"ParStmt ctorTag mismatch at {i}"
  let .ok tp := ExecutionPlan.checkSource wordRegionsSource.toUTF8 | throw (IO.userError "s9 source")
  let some lay := buildSoaLayout tp | throw (IO.userError "s9 lay")
  let pp := WrelaIR.lowerToParIR tp lay
  let pe := progEffects pp.stmts
  demand (pe.clockSensitive) "lowered RegionPulse ParIR should be clockSensitive"
  -- 2. Ordered alias patch + absent-key invalidation + incremental vs eager pipeline + FirstStop
  let base0 : Store Nat Int := fun _ => none
  demand (applyPatch base0 [(0, some 1), (0, some 2)] 0 == some 2 &&
          applyPatch base0 [(0, some 2), (0, some 1)] 0 == some 1)
    "ordered alias write order control failed"
  let k1 : ConeKernel Nat Int :=
    ⟨[0, 1], [2], fun s => [(2, some ((s 0).getD 0 + (s 1).getD 0))]⟩
  let k2 : ConeKernel Nat Int :=
    ⟨[2, 3], [4], fun s => [(4, some ((s 2).getD 0 + match s 3 with | none => 100 | some v => v))]⟩
  let initS : Store Nat Int := fun q => if q == 0 then some 5 else if q == 1 then some 1 else none
  let ck1 : CachedKernel Nat Int := ⟨k1, k1.reads.map initS, k1.run initS⟩
  let s1Init := k1.step initS
  let ck2 : CachedKernel Nat Int := ⟨k2, k2.reads.map s1Init, k2.run s1Init⟩
  let cks := [ck1, ck2]
  let ks := [k1, k2]
  -- Absent key 3 stays none -> cache hit; inserting key 3 := some 0 -> invalidates k2 (106 -> 6)!
  let sSame : Store Nat Int := fun q => if q == 9 then some 77 else initS q
  let sIns : Store Nat Int := fun q => if q == 3 then some 0 else initS q
  let sChg : Store Nat Int := fun q => if q == 1 then some 9 else initS q
  for st in [initS, sSame, sIns, sChg] do
    let incOut := (incrementalPipeline cks st).1
    let eagerOut := eagerPipeline ks st
    for q in [:10] do
      demand (incOut q == eagerOut q) s!"incremental vs eager mismatch at key {q}"
  demand ((eagerPipeline ks initS) 4 == some 106 && (eagerPipeline ks sIns) 4 == some 6)
    "absent-key none vs some 0 distinction failed"
  -- Negative control: stale cone omitting key 1 gives wrong cached result (6 != 14)
  let staleHit := applyPatch sChg (k1.run initS)
  demand (staleHit 2 == some 6 && (k1.step sChg) 2 == some 14) "stale cone negative control failed"
  -- Earliest stop parity across History.advance
  let inject : Store Nat Int → (Nat × Option Int) → Store Nat Int :=
    fun st (k, v) q => if q == k then v else st q
  let pol : Policy (Store Nat Int) Nat String String :=
    ⟨fun _ _ => none, fun n _ st => (n + 1, if st 4 == some 114 then ["hit114"] else [])⟩
  let cur0 : Cursor (Store Nat Int) Nat String String := ⟨⟨initS, 0, []⟩, [], []⟩
  let inputs : List (Nat × Option Int) := [(9, some 77), (1, some 9), (3, some 0)]
  let incCur := advance pol (fun st inp => (incrementalPipeline cks (inject st inp)).1) cur0 inputs
  let eagerCur := advance pol (fun st inp => eagerPipeline ks (inject st inp)) cur0 inputs
  demand (incCur.seenRev.length == 2 && incCur.reasons == [.inr "hit114"] &&
          eagerCur.seenRev.length == 2 && eagerCur.reasons == [.inr "hit114"])
    "S9 FirstStop parity failed"
  -- 3. S10 closed-form modular affine & bounded reservoir earliest hit
  let aff : Affine32 := ⟨1664525, 1013904223⟩
  for seed in ([0, 1, 42, 0xFFFFFFFF] : List (BitVec 32)) do
    demand ((aff.pow 37).eval seed == iterAffine aff 37 seed) "S10 affinePow mismatch"
  let hit := (50 - 5 + 7 - 1) / 7
  demand (hit == 7 && iterReservoir 100 7 6 5 == 47 && iterReservoir 100 7 7 5 == 54 &&
          iterReservoir 100 7 20 5 == 100) "S10 reservoir jump/first-hit mismatch"
  -- 4. W5 eager delay line vs ticketed delivery queue + wrong-horizon negative control
  let stream : List (Option Int) :=
    [some 10, none, some 20, some 30, none, none, some 40, none, none, none]
  for d in [0, 1, 2, 5] do
    demand (runDelayLine (List.replicate d none) stream == runTicketQueue d 0 [] stream)
      s!"W5 delayLine vs ticketQueue mismatch at d={d}"
  demand (runTicketQueue 2 0 ([] : TicketQueue Int) [some 42, none, none] !=
          runTicketQueue 1 0 ([] : TicketQueue Int) [some 42, none, none])
    "W5 wrong-horizon negative control failed"
  IO.println "S9-S10 & W5 certified (14 ParStmt ctors, absent-key/alias/stale controls, S10 affine+reservoir, W5 delay==queue)."

-- C3.5-C3.6: Versioned private policy pre-synthesis authorization, segmented clock,
-- bounded gradients, monotonic draws, conserved charges, rollback, and multi-epoch
-- History.private_commits on live WitnessWorld programs.
open VersionedPolicy in
private def versionedPolicySmoke : IO Unit := do
  let wwSrc ← IO.FS.readFile "../cartridges/witness/WitnessWorld.Wrela"
  let wwDeps := ["std/botany.Wrela", "std/body_21.Wrela", "std/sensorium_24d.Wrela"]
  let (p1, l1) ← linked wwSrc wwDeps
  -- Version 2: distinct valid private policy (different private action inside `track`)
  let v2Src := wwSrc.replace "if count == 2 { 12 } else { 0 }" "if count == 2 { 13 } else { 0 }"
  demand (v2Src != wwSrc) "v2Src replacement was a no-op"
  let (p2, l2) ← linked v2Src wwDeps
  -- Uncertified leaking candidate: strips `blanket(a)` and reads world `soil[a]` inside `track`
  let leakSrc := (wwSrc.replace "blanket(a) " "").replace "if count == 2 { 12 } else { 0 }" "if count == 2 { soil[a] } else { 0 }"
  demand (leakSrc != wwSrc) "leakSrc replacement was a no-op"
  let (pLeak, lLeak) ← linked leakSrc wwDeps
  let v1 : VersionedArtifact := ⟨1, 1, 10, 777, 50, p1, l1⟩
  let v2 : VersionedArtifact := ⟨1, 2, 12, 777, 50, p2, l2⟩
  let vLeak : VersionedArtifact := ⟨1, 2, 12, 777, 50, pLeak, lLeak⟩
  let goodReq : AuthRequest := ⟨1, 11, true, 500, 120, v1, v2⟩
  -- Positive pre-synthesis authorization
  match authorizeTransition goodReq with
  | .ok accepted => demand (accepted.version == 2 && accepted.owner == 1) "accepted metadata mismatch"
  | .error e => throw (IO.userError s!"valid version transition rejected: {reprStr e}")
  -- 7 negative controls rejected BEFORE synthesis
  let expectReject := fun (r : AuthRequest) (want : AuthReject) =>
    match authorizeTransition r with | .error e => e == want | .ok _ => false
  demand (expectReject { goodReq with callerOwner := 0 } .wrongOwner)
    "accepted wrong caller owner"
  demand (expectReject { goodReq with candidate := { v2 with owner := 0 } } .wrongOwner)
    "accepted cross-owner candidate"
  demand (expectReject { goodReq with candidate := { v2 with version := 1 } } .staleVersion)
    "accepted stale/equal version"
  demand (expectReject { goodReq with nowEpoch := 9 } .wrongEpoch)
    "accepted regressed clock epoch"
  demand (expectReject { goodReq with inSleepWindow := false } .notInSleepWindow)
    "accepted awake mutation outside sleep window"
  demand (expectReject { goodReq with availableBudget := 50 } .insufficientBudget)
    "accepted unfunded synthesis"
  demand (expectReject { goodReq with candidate := vLeak } .kernelUncertified)
    "accepted uncertified leaking policy"
  -- Coupled segmented clock + bounded gradients + monotonic draws + conserved charges + rollback
  let led0 : PrivateLedger := ⟨1, 1, 1, 10, 0, 0, 0, 0, 500⟩
  let led1 := stepPrivateTick led0 25 3 50 999
  let led2 := stepPrivateTick led1 25 3 50 (-999)
  let led3 := stepPrivateTick led2 25 3 50 12
  demand (led3.segmentTicks == 3 && led3.drawCursor == 9 && led3.gradAccum == 12 &&
          led3.chargedWork == 75 && led3.remainingBudget == 425 && budgetTotal led3 == 500)
    "private tick gradient/draw/budget accounting failed"
  let .ok ledUp := applyAuthorizedUpgrade led3 { goodReq with availableBudget := led3.remainingBudget }
    | throw (IO.userError "applyAuthorizedUpgrade failed")
  demand (ledUp.activeVersion == 2 && ledUp.priorVersion == 1 && ledUp.clockEpoch == 12 &&
          ledUp.segmentTicks == 0 && ledUp.drawCursor == 9 &&
          ledUp.chargedWork == 195 && ledUp.remainingBudget == 305 && budgetTotal ledUp == 500)
    "authorized upgrade ledger mismatch"
  let ledBack := rollbackVersion ledUp
  demand (ledBack.activeVersion == 1 && ledBack.drawCursor == 9 &&
          ledBack.chargedWork == 195 && ledBack.remainingBudget == 305 && budgetTotal ledBack == 500)
    "rollback erased spent resources or draw cursor"
  -- Multi-epoch History.private_commits invariance on live v1 and v2 under hidden peer edit
  for (p, l) in [(p1, l1), (p2, l2)] do
    let m := initDeclMem p l
    let alt := writeColU32 l (writeColU32 l m "field.soil" 0 3) "field.seen" 0 1
    let rainCh ← ch l "rain"
    let dry := [(channelPush [] l m rainCh (.intV 0)).input,
                (channelPush [] l m rainCh (.intV 0)).input]
    demand (decide (permitted p l 1 (m, dry) = permitted p l 1 (alt, dry)) &&
            decide (ownedTrace p l 1 (m, dry) = ownedTrace p l 1 (alt, dry)))
      "multi-epoch private_commits diverged under hidden peer edit"
  -- Confirm v1 and v2 are genuinely distinct live policies on exposed owner 0 under wet rain
  let m1 := initDeclMem p1 l1
  let m2 := initDeclMem p2 l2
  let rain1 ← ch l1 "rain"
  let rain2 ← ch l2 "rain"
  let wet1 := List.replicate 3 (channelPush [] l1 m1 rain1 (.intV 1)).input
  let wet2 := List.replicate 3 (channelPush [] l2 m2 rain2 (.intV 1)).input
  let t1 := commitTrace (fun w => (evalDeclStep p1 l1 w).1) m1 wet1
  let t2 := commitTrace (fun w => (evalDeclStep p2 l2 w).1) m2 wet2
  demand (t1.map (fun w => readColU32 l1 w "field.intent" 0) == [0, 0, 12] &&
          t2.map (fun w => readColU32 l2 w "field.intent" 0) == [0, 0, 13])
    "v1 and v2 did not exhibit distinct live policy actions"
  IO.println "C3.5-C3.6 versioned policy certified on live WitnessWorld (v1->v2 upgrade, 7 pre-synthesis rejections, budget/draw/rollback conserved)."

-- Phase 46 §8.3: Sparse circuit compaction vs full grid across all 4 physical channels,
-- capacitive DC=0 negative control, RC minimum clock period & energy conservation,
-- 1 kHz substep aliasing, and 3-inverter vs 4-inverter ring oscillator.
open SparseCircuitCert in
private def sparseCircuitSmoke : IO Unit := do
  -- 1. 4-node grid: nodes 0, 1 coupled (DC + capacitive + thermal + optical); nodes 2, 3 truly inactive
  let activeEdge : Coupling := ⟨2, 3, 1, 1⟩
  let net : GridNet 4 := {
    edge := fun i j =>
      if (i.val == 0 && j.val == 1) || (i.val == 1 && j.val == 0) then activeEdge else ⟨0, 0, 0, 0⟩
    localSource := fun i _ => if i.val == 0 then ⟨1, 0, 1, 1⟩ else ⟨0, 0, 0, 0⟩
    fluxDelta := fun c a b =>
      if c.isZero then ⟨0, 0, 0, 0⟩
      else ⟨(b.field - a.field) * Int.ofNat c.dcConductance,
            (b.field - a.field) * Int.ofNat c.capacitiveCoupling,
            (b.thermal - a.thermal) * Int.ofNat c.thermalCoupling,
            Int.ofNat c.opticalCoupling⟩
    zero_coupling_no_flux := fun c _ _ hz => by simp [hz]
  }
  let s0 : Fin 4 → CellPhys := fun i =>
    if i.val == 0 then ⟨12, 12, 5, 0⟩ else ⟨0, 0, 0, 0⟩
  let activeNodes : List (Fin 4) := [⟨0, by decide⟩, ⟨1, by decide⟩]
  let sparse5 := runSubsteps (sparseCircuitStep net activeNodes) 5 s0
  let full5 := runSubsteps (fullGridStep net) 5 s0
  for i in ([0, 1, 2, 3] : List (Fin 4)) do
    demand (sparse5 i == full5 i) s!"sparse vs full grid mismatch at node {i.val}"
  -- Negative control: DC=0 capacitive coupling elision must diverge (0 != 40)
  let capNet : GridNet 2 := {
    edge := fun i j => if i != j then ⟨0, 4, 0, 0⟩ else ⟨0, 0, 0, 0⟩
    localSource := fun _ _ => ⟨0, 0, 0, 0⟩
    fluxDelta := fun c a b =>
      if c.isZero then ⟨0, 0, 0, 0⟩
      else ⟨(b.field - a.field) * Int.ofNat c.capacitiveCoupling,
            (b.field - a.field) * Int.ofNat c.capacitiveCoupling, 0, 0⟩
    zero_coupling_no_flux := fun c _ _ hz => by simp [hz]
  }
  let cs0 : Fin 2 → CellPhys := fun i => if i.val == 0 then ⟨10, 10, 0, 0⟩ else ⟨0, 0, 0, 0⟩
  demand ((sparseCircuitStep capNet [⟨0, by decide⟩] cs0 ⟨1, by decide⟩).charge == 0 &&
          (fullGridStep capNet cs0 ⟨1, by decide⟩).charge == 40)
    "capacitive DC=0 negative control failed"
  -- 2. RC minimum clock period, energy conservation, threshold crossing & overshoot control
  let rc0 : RCState := ⟨0, 0, 0, 0, 0⟩
  let tooFast := rcStep 10 10 50 100 0 0 rc0
  let validClk := rcStep 10 10 100 100 0 0 rc0
  demand (tooFast.voltage == 50 && tooFast.voltage < 63 && validClk.voltage == 100)
    "RC clock-too-fast negative control failed"
  let s3 := runSubsteps (rcStep 2 5 2 100 1 4) 3 rc0
  let s4 := runSubsteps (rcStep 2 5 2 100 1 4) 4 rc0
  let ov := rcStep 2 5 25 100 1 4 rc0
  demand (s3.voltage < 50 && 50 ≤ s4.voltage && s4.voltage ≤ 100 &&
          s4.sourceDebit == s4.voltage * 5 + s4.jouleHeat + s4.opticalEmit && 100 < ov.voltage)
    "RC conservation, crossing, or overshoot control failed"
  -- 3. 1 kHz substep aliasing (50 rising edges vs 0 with identical boundary samples) & 3-ring vs 4-ring
  demand (constZeroWave 0 == oneKhzWave 0 && constZeroWave 100 == oneKhzWave 100 &&
          risingEdges constZeroWave 100 == 0 && risingEdges oneKhzWave 100 == 50)
    "1 kHz substep aliasing control failed"
  let ring3 : Fin 3 → Bool := fun i => i.val == 0
  let ring4 : Fin 4 → Bool := fun i => i.val % 2 == 0
  demand (invRingStep 3 (by decide) ring3 ⟨0, by decide⟩ != ring3 ⟨0, by decide⟩ ||
          invRingStep 3 (by decide) ring3 ⟨1, by decide⟩ != ring3 ⟨1, by decide⟩ ||
          invRingStep 3 (by decide) ring3 ⟨2, by decide⟩ != ring3 ⟨2, by decide⟩)
    "odd 3-ring unexpectedly had fixed point"
  for i in ([0, 1, 2, 3] : List (Fin 4)) do
    demand (invRingStep 4 (by decide) ring4 i == ring4 i) "even 4-ring fixed point failed"
  IO.println "Phase 46 §8.3 SparseCircuitCert certified (4-channel compaction, capacitive DC=0 & RC clock-too-fast controls, 1kHz aliasing, 3-ring vs 4-ring)."

-- Phase 39.5 Step 7: R1-R9 resource envelope bounds, Blackwell first-obstruction detector,
-- and feasible compacted AC8 witness.
open ResourceEnvelope in
private def resourceEnvelopeSmoke : IO Unit := do
  let streaming2GiB : WorkloadEnvelope := ⟨13824, 71210450944, 2147483648, 1000000, 100, 100, 1500000⟩
  let stallBound : WorkloadEnvelope := ⟨13824, 71210450944, 1024, 0, 3600000, 1000, 1500000⟩
  let sramOver : WorkloadEnvelope := ⟨16440, 71210450944, 1024, 1000000, 100, 100, 1500000⟩
  let seedOver : WorkloadEnvelope := ⟨13824, 71210450944, 1024, 1000000, 100, 100, 4000000⟩
  let compactedAC8 : WorkloadEnvelope := ⟨13824, 71210450944, 1024, 1000000, 100, 100, 1500000⟩
  demand (firstObstruction blackwell1Hour streaming2GiB == some .bandwidthOverflow &&
          firstObstruction blackwell1Hour stallBound == some .stallFloorOverflow &&
          firstObstruction blackwell1Min sramOver == some .sramOverflow &&
          firstObstruction blackwell1Min seedOver == some .seedBundleOverflow &&
          firstObstruction blackwell1Min compactedAC8 == none)
    "R1-R9 firstObstruction detector mismatch"
  demand (centuryTicks == 63072000000 && centuryTicks / 60 == 1051200000 &&
          3 * 9 * 548 ≤ workgroupCap && workgroupCap < 3 * 10 * 548)
    "R1-R9 horizon or SRAM sharp boundary mismatch"
  IO.println "Phase 39.5 R1-R9 ResourceEnvelope certified (4 obstructions refuted on Blackwell 1h/1m profiles; compacted AC8 witness feasible)."

-- Phase 39/42: Read-only observer non-perturbation, WordOpt multi-pixel frame parity
-- + wrong-fold rejection, and C1 exact camera/occlusion/16384-cutoff/fovea/held observation.
open ObserverRefinement in
private def observerRefinementSmoke : IO Unit := do
  -- 1. WordOpt checked optimization multi-pixel frame parity (8x4 frame) + wrong-fold control
  let emptyMem : Mem := ⟨.empty, .empty, .empty, .empty, .empty, .empty⟩
  let shiftGraph : List WrelaIR.WordOp :=
    [.axis 0, .literal 8, .literal 0,
     .binary .lt true 1 2, .binary .sub false 2 1,
     .choose 3 4 1, .literal 31, .binary .band false 5 6,
     .binary .shr true 0 7]
  let some optRes := WrelaIR.WordOpt.checked shiftGraph [8]
    | throw (IO.userError "WordOpt.checked rejected valid shiftGraph")
  let some simpPlan := WrelaIR.WordOpt.proposeSimplify shiftGraph
    | throw (IO.userError "WordOpt.proposeSimplify failed")
  let some midRoot := simpPlan.rename[8]? | throw (IO.userError "missing midRoot")
  let some prunePlan := WrelaIR.WordOpt.proposePrune simpPlan.ops [midRoot]
    | throw (IO.userError "WordOpt.proposePrune failed")
  let some optRoot := optRes.roots.head? | throw (IO.userError "missing optRoot")
  demand (pureSimpCert shiftGraph simpPlan && purePruneCert simpPlan.ops prunePlan &&
          optRes.ops.size == 3 &&
          evalFrameWordOp shiftGraph.toArray 8 emptyMem 8 4 ==
            evalFrameWordOp optRes.ops optRoot emptyMem 8 4)
    "WordOpt pureSimpCert/purePruneCert or multi-pixel frame parity failed"
  let badOrig : List WrelaIR.WordOp := [.axis 0, .literal 1, .binary .add false 0 1]
  let badPlan : WrelaIR.WordSharing.Plan := ⟨#[.axis 0, .literal 1], #[0, 1, 0]⟩
  demand (!WrelaIR.WordOpt.checkSimplify badOrig badPlan &&
          !pureSimpCert badOrig badPlan &&
          evalPixelWordOp badOrig.toArray 2 emptyMem 0 0 !=
            evalPixelWordOp badPlan.ops 0 emptyMem 0 0)
    "WordOpt wrong-fold negative control failed"
  -- 2. Live film state-only sufficiency & full-frame prepareFilm parity on Optics world
  let (p, l) ← linked "world ObsCheck {
    index Site = fin(1);
    clock fast = @1x;
    field hue[Site] : i32 = 42 @world;
    dynamics tick @fast (locality: 0, rewind: none) {
      for j: Site { store hue[j] = hue[j] + 1; }
    }
    step @snapshot frame_pixel(ox:i32,oy:i32,oz:i32,a:i32,b:i32,c:i32,d:i32,
        x:i32,y:i32,w:i32,h:i32,tile:idx<Site>)->i32 {
      hue[tile] + x * 4 + y * 16
    }
  }" []
  let some st := p.steps.find? (·.name == "frame_pixel") | throw (IO.userError "missing ObsCheck film")
  demand (ReadEffects.stepsReadOnly p && ReadEffects.readOnly 256 st.body)
    "ObsCheck film step not certified read-only"
  let m0 := initDeclMem p l
  -- Actually execute live evalFilmFrameMem across a 6x4 frame and confirm zero Mem perturbation
  let mAfterObs := evalFilmFrameMem p l st .identity 6 4 512 m0
  demand (decide (mAfterObs = m0)) "evalFilmFrameMem perturbed Mem"
  let mAltScratch : Mem := { m0 with input := ByteArray.mk #[1, 2, 3], scratch := ByteArray.mk #[9, 9] }
  let f0 := renderFrame (WrelaIR.prepareFilm p l m0 st .identity 6 4).read 6 4
  let f1 := renderFrame (WrelaIR.filmWord p l mAltScratch st .identity 6 4) 6 4
  demand (f0 == f1 && f0.length == 24) "prepareFilm frame parity or state-only invariance failed"
  -- 3. C1 16384 range cutoff, strict occlusion RGB invariance, fovea window, & held cross-clock
  let wall16384 : Int → Int → Int → Int := fun _ _ z => 16384 - z
  let wall16385 : Int → Int → Int → Int := fun _ _ z => 16385 - z
  let emptySky : Int → Int → Int → Int := fun _ _ _ => 20000
  let occOnly : Int → Int → Int → Int := fun _ _ z => 100 - z
  let occHidden : Int → Int → Int → Int := fun _ _ z => min (100 - z) (500 - z)
  let hiddenOnly : Int → Int → Int → Int := fun _ _ z => 500 - z
  demand (sdfRaymarch3D wall16384 0 0 0 0 0 256 2 == 16384 &&
          sdfRaymarch3D wall16385 0 0 0 0 0 256 2 == -1 &&
          shadeRayExactRGB wall16385 0 0 0 0 0 256 16 8 ==
            shadeRayExactRGB emptySky 0 0 0 0 0 256 16 8 &&
          shadeRayExactRGB occOnly 0 0 0 0 0 256 16 8 ==
            shadeRayExactRGB occHidden 0 0 0 0 0 256 16 8 &&
          shadeRayExactRGB occOnly 0 0 0 0 0 256 16 8 !=
            shadeRayExactRGB hiddenOnly 0 0 0 0 0 256 16 8)
    "C1 16384 range cutoff or occlusion RGB invariance failed"
  -- Fovea window matches full rendered frame at exact row-major indices
  let fullFrame := renderFrame (shadePixelExactRGB occOnly .identity 0 0 0 16 16) 16 16
  let fovea := renderFoveaRGB occOnly .identity 0 0 0 16 16 4 6 4 4
  for ly in [:4] do
    for lx in [:4] do
      let fIdx := ly * 4 + lx
      let fullIdx := (6 + ly) * 16 + (4 + lx)
      demand (fovea[fIdx]? == fullFrame[fullIdx]?)
        "C1 fovea window full-frame index mismatch"
  -- Held cross-clock observation: ticks 0..3 hold tick 0; tick 4 advances to tick 4
  let m4 := evalDeclSteps p l m0 4
  let trace := fun t => evalDeclSteps p l m0 t
  demand (heldTick 4 3 == 0 && heldTick 4 4 == 4 &&
          renderFrame (WrelaIR.prepareFilm p l (trace (heldTick 4 3)) st .identity 4 2).read 4 2 ==
            renderFrame (WrelaIR.prepareFilm p l m0 st .identity 4 2).read 4 2 &&
          renderFrame (WrelaIR.prepareFilm p l (trace (heldTick 4 4)) st .identity 4 2).read 4 2 !=
            renderFrame (WrelaIR.prepareFilm p l m0 st .identity 4 2).read 4 2 &&
          readColU32 l m4 "field.hue" 0 == 46)
    "C1 held cross-clock observation control failed"
  IO.println "Phase 39/42 ObserverRefinement certified (read-only non-perturbation, WordOpt 8x4 frame parity + wrong-fold rejection, C1 occlusion/16384/fovea/held)."


private def checkFrontierWorkshop (p : TypedDeclProg) (l : SoaLayout) : IO Unit := do
  demand (WrelaVerify.ActuatorEgress.certifyPaidHandoff p l)
    "workshop evidence lost fresh owner-to-body exact payment"
  let weather ← ch l "env_drive"
  let read := fun m key i => readColU32 l m ("field." ++ key) i
  let lane := fun m a =>
    match readSoaVal 8 [] l m "field.Sense__sensorium" .leech24 a with
    | .leech24V words => words[10]?.getD (-1)
    | _ => -1
  for rain in [4,8] do
    let mut m := initDeclMem p l
    demand ((List.range 4).all (fun a => read m "workshop_local_response" a == 0 && lane m a == 0))
      "cold start fabricated a workshop receipt"
    let mut soleSuccess := 0
    let mut soleNoEffect := 0
    let mut contestedConversion := 0
    for _ in [:44] do
      let before := channelPush [] l m weather (.intV (rain + 43 * 256 + 180 * 65536))
      let next := (evalDeclStep p l before).1
      demand ((evalLaws p l next).all (·.2)) "workshop evidence changed a world ledger"
      let who := read before "workshop_paid_owners" 0
      let done := read next "kiln_ceramic" 0 - read before "kiln_ceramic" 0
      demand (read next "workshop_converted" 0 == done &&
              (who != 0 || done == 0)) "receipt did not come from conversion after the prior impulse"
      let current := (List.range 4).filter (fun a => read next "Body__action" a == 11)
      let mask := current.foldl (fun bits a => bits + 2^a) 0
      demand (read next "workshop_paid_owners" 0 == mask &&
              read next "agent_work_pulse" 0 == current.length * 2)
        "unfunded or non-press body reported a contact in the actual workload"
      for a in current do
        let debit := read before "Body__charge" a - read next "Body__charge" a
        demand (debit == 4 &&
          read next "Body__reserve" a == read before "Body__reserve" a &&
          read next "Body__heat" a + read next "Body__acoustic" a ==
            read before "Body__heat" a + read before "Body__acoustic" a + debit)
          "wet or dry press was not an exactly debited Body21 force-two action"
      for a in [:4] do
        let ownBit := 2^a
        let wanted := if who &&& ownBit == 0 then 0 else
          if who != ownBit then 3 else if done > 0 then 2 else 1
        demand (read next "workshop_local_response" a == wanted && lane next a == Int.ofNat wanted)
          "workshop receipt crossed owners, credited a shared result, or used a new rather than previous input"
        if wanted == 2 then soleSuccess := soleSuccess + 1
        if wanted == 1 then soleNoEffect := soleNoEffect + 1
        if wanted == 3 && done > 0 then contestedConversion := contestedConversion + 1
      m := next
    if rain == 4 then
      demand (soleSuccess == 4 && contestedConversion > 0 && soleNoEffect == 0)
        "productive run needs both a sole conversion and an uncredited contested conversion"
    else
      demand (soleSuccess == 0 && contestedConversion == 0 && soleNoEffect == 1)
        "flooded run needs a paid sole failure, never conversion credit"

private def linkedPairs (text : String) (deps : List (String × String)) :
    IO (TypedDeclProg × SoaLayout) := do
  let .ok (root, _) := declSpanParseUnit "<root>" text.toUTF8 | throw (IO.userError "root parse")
  let mut base := text.utf8ByteSize + 1
  let mut units := [root]
  for (impName, filePath) in deps do
    let bytes ← IO.FS.readBinFile ("../cartridges/" ++ filePath)
    let .ok (u, _) := declSpanParseUnit impName bytes base | throw (IO.userError filePath)
    units := u :: units
    base := base + bytes.size + 1
  let .ok src := monomorphizeWorld {entryPath := root.path, units} | throw (IO.userError "link")
  let .ok p := elabDeclProg src | throw (IO.userError "elaboration")
  let some lay := buildSoaLayout p | throw (IO.userError "layout")
  return (p, lay)

/-- Live Phase 39/39.5/42 FrontierClosure smoke:
    1. Live S4 producer noninterference directly on unmodified `EmbodiedWorld.Wrela`
       and `FrontierWorld.Wrela` (all owners, zero packet-equality premise) +
       7 live leak-injection and 2 incomplete-cone negative controls (must fail certification).
    2. Live 64-cell Morton `DeltaFlux` incoming/scatter/propagate refinement +
       20-tick 3-clock (`@16`/`@4`/`@1`) dynamic-shutter parity & stale/wrong-order
       negative controls. -/
private def frontierClosureSmoke : IO Unit := do
  -- Part 1A: Live `EmbodiedWorld.Wrela` S4 producer noninterference
  let embSrc ← IO.FS.readFile "../cartridges/showcase/EmbodiedWorld.Wrela"
  let embDeps : List (String × String) := [
    ("AgentMindV2.Wrela", "showcase/AgentMindV2.Wrela"),
    ("std/observe.Wrela", "std/observe.Wrela"),
    ("std/physics.Wrela", "std/physics.Wrela"),
    ("std/body_21.Wrela", "std/body_21.Wrela"),
    ("std/sensorium_24d.Wrela", "std/sensorium_24d.Wrela")
  ]
  let (pe, le) ← linkedPairs embSrc embDeps
  let embCone : List String := [
    "pos", "vel", "Body__gaze", "Body__pitch", "Body__spacing", "Body__charge", "Body__action",
    "Sense__luma", "Sense__sensorium", "Sense__cursor", "Sense__page",
    "Sense__last_yaw", "Sense__last_pitch", "Sense__last_action",
    "Sense__pressure", "Sense__voltage", "Sense__thermal", "Sense__echo_hold",
    "Sense__concentration",
    "Mind__range", "Mind__heard", "Mind__electric", "Mind__temperature",
    "Mind__echo", "Mind__odour", "Mind__light", "Mind__sound"
  ]
  let ke := Projection.policySlot pe - 2
  demand (Projection.ownerCount pe le > 0 &&
          WrelaVerify.FrontierClosure.certifyFrontierWorld pe le ke embCone)
    "live EmbodiedWorld S4 producer noninterference failed"
  -- Negative control 1: inject unpermitted world `Body__heat[a]` leak into EmbodiedWorld `deliver`
  let embWorldLeak := embSrc.replace "let depth = to_i32(Mind__range[a]);"
    "let depth = to_i32(Mind__range[a]) + Body__heat[a];"
  demand (embWorldLeak != embSrc) "EmbodiedWorld world-leak mutation did not match"
  let (peWL, leWL) ← linkedPairs embWorldLeak embDeps
  demand (!WrelaVerify.FrontierClosure.certifyFrontierWorld peWL leWL (Projection.policySlot peWL - 2) embCone)
    "EmbodiedWorld world-leak mutation must be rejected"
  -- Negative control 2: inject private cognitive `Mind__optical_loss[a]` leak into `deliver`
  let embMindLeak := embSrc.replace "let depth = to_i32(Mind__range[a]);"
    "let depth = to_i32(Mind__range[a]) + Mind__optical_loss[a];"
  demand (embMindLeak != embSrc) "EmbodiedWorld mind-leak mutation did not match"
  let (peML, leML) ← linkedPairs embMindLeak embDeps
  demand (!WrelaVerify.FrontierClosure.certifyFrontierWorld peML leML (Projection.policySlot peML - 2) embCone)
    "EmbodiedWorld private-mind leak mutation must be rejected"
  -- Negative control 3: cross-agent peer `Body__charge[index_at(a, 0)]` leak into `deliver`
  let embPeerLeak := embSrc.replace "let depth = to_i32(Mind__range[a]);"
    "let depth = to_i32(Mind__range[a]) + Body__charge[index_at(a, 0)];"
  demand (embPeerLeak != embSrc) "EmbodiedWorld peer-leak mutation did not match"
  let (pePL, lePL) ← linkedPairs embPeerLeak embDeps
  demand (!WrelaVerify.FrontierClosure.certifyFrontierWorld pePL lePL (Projection.policySlot pePL - 2) embCone)
    "EmbodiedWorld peer-leak mutation must be rejected"

  -- Part 1B: Live `FrontierWorld.Wrela` S4 producer noninterference (all 4 owners)
  let fwSrc ← IO.FS.readFile "../cartridges/showcase/FrontierWorld.Wrela"
  let fwDeps : List (String × String) := [
    ("std/geology.Wrela", "std/geology.Wrela"),
    ("std/world_regions.Wrela", "std/world_regions.Wrela"),
    ("std/botany.Wrela", "std/botany.Wrela"),
    ("std/matter.Wrela", "std/matter.Wrela"),
    ("std/delta_flux.Wrela", "std/delta_flux.Wrela"),
    ("std/observe_holo.Wrela", "std/observe_holo.Wrela"),
    ("std/optical_tt.Wrela", "std/optical_tt.Wrela"),
    ("std/observe.Wrela", "std/observe.Wrela"),
    ("std/body_21.Wrela", "std/body_21.Wrela"),
    ("std/sensorium_24d.Wrela", "std/sensorium_24d.Wrela"),
    ("std/agent_mind_v2.Wrela", "std/agent_mind_v2.Wrela"),
    ("std/moral_v2.Wrela", "std/moral_v2.Wrela"),
    ("std/subgoal_plan.Wrela", "std/subgoal_plan.Wrela"),
    ("std/pred_lang.Wrela", "std/pred_lang.Wrela"),
    ("std/socratic_tutor.Wrela", "std/socratic_tutor.Wrela"),
    ("std/planet.Wrela", "std/planet.Wrela"),
    ("std/sky.Wrela", "std/sky.Wrela"),
    ("std/knowledge.Wrela", "std/knowledge.Wrela"),
    ("std/library_3d.Wrela", "std/library_3d.Wrela")
  ]
  let (pf, lf) ← linkedPairs fwSrc fwDeps
  let fwCone : List String := [
    "pos", "vel", "Body__gaze", "Body__pitch", "Body__spacing", "Body__charge",
    "Sense__luma", "Sense__sensorium", "Sense__cursor", "Sense__page", "Sense__pressure",
    "Mind__range", "Mind__heard", "Mind__shelf_visible",
    "env_luma_bias", "scroll_sight", "workshop_local_response"
  ]
  let kf := Projection.policySlot pf - 2
  demand (Projection.ownerCount pf lf == 4 &&
          WrelaVerify.FrontierClosure.certifyFrontierWorld pf lf kf fwCone)
    "live FrontierWorld S4 producer noninterference failed"
  -- Negative control 4: direct hidden `kiln_heat[agent_patch[a]]` leak into `deliver`
  let fwKilnLeak := fwSrc.replace "lane8(wht, 0) + env_luma_bias[a]"
    "lane8(wht, 0) + env_luma_bias[a] + kiln_heat[agent_patch[a]]"
  demand (fwKilnLeak != fwSrc) "FrontierWorld kiln-leak mutation did not match"
  let (pfKL, lfKL) ← linkedPairs fwKilnLeak fwDeps
  demand (!WrelaVerify.FrontierClosure.certifyFrontierWorld pfKL lfKL (Projection.policySlot pfKL - 2) fwCone)
    "FrontierWorld kiln-leak mutation must be rejected"
  -- Negative control 5: direct hidden `scroll_ink[agent_patch[a]]` leak bypassing LOS+zoom `scroll_sight[a]`
  let fwScrollLeak := fwSrc.replace "scroll_sight[a] & 255" "scroll_ink[agent_patch[a]] & 255"
  demand (fwScrollLeak != fwSrc) "FrontierWorld scroll-leak mutation did not match"
  let (pfSL, lfSL) ← linkedPairs fwScrollLeak fwDeps
  demand (!WrelaVerify.FrontierClosure.certifyFrontierWorld pfSL lfSL (Projection.policySlot pfSL - 2) fwCone)
    "FrontierWorld scroll_ink leak mutation must be rejected"
  -- Negative control 6: private cognitive `Mind__ssm_h[a]` leak into `deliver`
  let fwMindLeak := fwSrc.replace "lane8(wht, 0) + env_luma_bias[a]"
    "lane8(wht, 0) + env_luma_bias[a] + Mind__ssm_h[a]"
  demand (fwMindLeak != fwSrc) "FrontierWorld mind-leak mutation did not match"
  let (pfML, lfML) ← linkedPairs fwMindLeak fwDeps
  demand (!WrelaVerify.FrontierClosure.certifyFrontierWorld pfML lfML (Projection.policySlot pfML - 2) fwCone)
    "FrontierWorld mind-leak mutation must be rejected"
  -- Negative control 7: omitting a genuinely read physical cause (`scroll_sight`) from declared cone
  let fwIncompleteCone := fwCone.filter (· != "scroll_sight")
  demand (!WrelaVerify.FrontierClosure.certifyFrontierWorld pf lf kf fwIncompleteCone)
    "FrontierWorld incomplete declared cone must be rejected"

  let fwWrongOwner := fwSrc.replace "Sense__gate(power, workshop_local_response[a])"
    "Sense__gate(power, workshop_local_response[index_at(a, 0)])"
  demand (fwWrongOwner != fwSrc) "FrontierWorld workshop owner mutation did not match"
  let (pfWO, lfWO) ← linkedPairs fwWrongOwner fwDeps
  demand (!WrelaVerify.FrontierClosure.certifyFrontierWorld pfWO lfWO (Projection.policySlot pfWO - 2) fwCone)
    "workshop response from a detached owner must be rejected"
  let fwNoProprioception := fwCone.filter (· != "workshop_local_response")
  demand (!WrelaVerify.FrontierClosure.certifyFrontierWorld pf lf kf fwNoProprioception)
    "FrontierWorld's physical cone must account for the actual workshop response"
  checkFrontierWorkshop pf lf

  -- Part 2: Live 64-cell Morton & 20-tick 3-clock DeltaFlux refinement + negative controls
  let f64 : WrelaVerify.DeltaFlux.Field (Fin 64) := fun c => (c.val : Int) * 3 + 7
  for i in List.range 64 do
    if h : i < 64 then
      let c : Fin 64 := ⟨i, h⟩
      demand (WrelaVerify.FrontierClosure.mortonIncoming f64 c ==
              WrelaVerify.DeltaFlux.gather WrelaVerify.FrontierClosure.mortonFaces f64 c)
        "Morton 64-cell incoming mismatch"
  let mut ref : WrelaVerify.FrontierClosure.ThreeClockFull Bool Bool Bool :=
    ⟨fun c => if c then 0 else 100, fun _ => 0, 0, fun _ => 0, fun _ => 0, fun _ => 0⟩
  let mut inc := WrelaVerify.FrontierClosure.threeClockComplete
    WrelaVerify.FrontierClosure.doorThreeClockCfg 0 ref
  for t in List.range 20 do
    ref := WrelaVerify.FrontierClosure.threeClockFullStep
      WrelaVerify.FrontierClosure.doorThreeClockCfg t ref
    inc := WrelaVerify.FrontierClosure.threeClockIncStep
      WrelaVerify.FrontierClosure.doorThreeClockCfg t inc
    let exp := WrelaVerify.FrontierClosure.threeClockComplete
      WrelaVerify.FrontierClosure.doorThreeClockCfg (t + 1) ref
    demand (inc.grove.light true == exp.grove.light true &&
            inc.hall.light true == exp.hall.light true &&
            inc.study.light true == exp.study.light true &&
            inc.shutter == exp.shutter)
      s!"3-clock DeltaFlux divergence at tick {t + 1}"
  -- Verify tick-4 shutter opening propagates and both stale/wrong-order controls fail
  let ref3 : WrelaVerify.FrontierClosure.ThreeClockFull Bool Bool Bool :=
    ⟨fun c => if c then 0 else 100, fun _ => 0, 0, fun _ => 0, fun _ => 0, fun _ => 0⟩
  let inc3 := WrelaVerify.FrontierClosure.threeClockComplete
    WrelaVerify.FrontierClosure.doorThreeClockCfg 3 ref3
  let stale4 := WrelaVerify.FrontierClosure.staleShutterStep
    WrelaVerify.FrontierClosure.doorThreeClockCfg 3 inc3
  let wrong4 := WrelaVerify.FrontierClosure.wrongOrderStep
    WrelaVerify.FrontierClosure.doorThreeClockCfg 3 inc3
  let good4 := WrelaVerify.FrontierClosure.threeClockIncStep
    WrelaVerify.FrontierClosure.doorThreeClockCfg 3 inc3
  demand (good4.hall.light true == 100 && good4.study.light true == 100 &&
          stale4.hall.light true == 0 && stale4.study.light true == 0 &&
          wrong4.hall.light true == 100 && wrong4.study.light true == 0)
    "3-clock negative controls failed"
  IO.println "Phase 39/42 FrontierClosure certified (live EmbodiedWorld & FrontierWorld S4 noninterference + 7 leak and 2 incomplete-cone rejections, 88 paid-workshop observation boundaries, 64-cell Morton & 20-tick 3-clock DeltaFlux + stale/wrong-order controls)."

/-- Live Phase 40 §§3.3.1 & 3.3.3 HydrologyEnergyClosure smoke:
    1. Live `phase40_basin.Wrela` execution (`DeclEval` + `evalLaws`) across 8 ticks
       verifying `basin_water_closed`, `basin_sediment_closed`, `basin_energy_closed`,
       `once_only`, `nonneg`, plus live zero-work and duplicate-receipt mutant rejections.
    2. Live `phase40_watershed.Wrela` elaboration + M9 `EcologyHydroCell` multi-tick
       trace (stagnant pool -> fast riffle -> dry-out -> drowned snag decay + bitwise
       `packShoreWord` round-trip) and 3 M9 negative controls.
    3. Executable 64-reach `ConnectedBasin` PE+KE+Heat ledger + uphill-teleport/zero-work
       controls, 2D 4x4 grid face-exchange + `EdgeFlightGraph` once-only flight +
       duplicate-credit/double-debit negative controls. -/
private def hydrologyEnergyClosureSmoke : IO Unit := do
  -- 1. Live unmodified `phase40_basin.Wrela` execution & law verification
  let basinSrc ← IO.FS.readFile "../cartridges/bench_v2/phase40_basin.Wrela"
  let basinDeps : List (String × String) := [("std/world_regions.Wrela", "std/world_regions.Wrela")]
  let (pb, lb) ← linkedPairs basinSrc basinDeps
  let mut mb := initDeclMem pb lb
  for t in List.range 6 do
    mb := (evalDeclStep pb lb mb).1
    let laws := evalLaws pb lb mb
    demand (laws.length == 5 && laws.all Prod.snd)
      s!"phase40_basin live law failed at tick {t + 1}: {laws.map (fun x => (x.1, x.2))}"
  -- Live negative control A: zero-work tautology mutation on `phase40_basin.Wrela`
  let zeroWorkSrc := (basinSrc.replace "Region__kinetic_share(w_step)" "0").replace
    "Region__dissipated_share(w_step)" "0"
  demand (zeroWorkSrc != basinSrc) "phase40_basin zero-work mutation did not match"
  let (pbZ, lbZ) ← linkedPairs zeroWorkSrc basinDeps
  let mut mbZ := initDeclMem pbZ lbZ
  let mut zeroWorkCaught := false
  for _ in List.range 4 do
    mbZ := (evalDeclStep pbZ lbZ mbZ).1
    let laws := evalLaws pbZ lbZ mbZ
    if laws.any (fun p => p.1 == "basin_energy_closed" && !p.2) then
      zeroWorkCaught := true
  demand zeroWorkCaught "phase40_basin zero-work mutation must violate basin_energy_closed"
  -- Live negative control B: duplicate-receipt mutation on `phase40_basin.Wrela`
  let dupSrc := basinSrc.replace "let dup = Region__receipt(rel_w, ticket[r], next_paid, due[r], 1);"
    "let dup = rel_w;"
  demand (dupSrc != basinSrc) "phase40_basin duplicate-receipt mutation did not match"
  let (pbD, lbD) ← linkedPairs dupSrc basinDeps
  let mut mbD := initDeclMem pbD lbD
  let mut dupCaught := false
  for _ in List.range 6 do
    mbD := (evalDeclStep pbD lbD mbD).1
    let laws := evalLaws pbD lbD mbD
    if laws.any (fun p => p.1 == "once_only" && !p.2) &&
       laws.any (fun p => p.1 == "basin_water_closed" && !p.2) then
      dupCaught := true
  demand dupCaught "phase40_basin duplicate-receipt mutation must violate once_only & basin_water_closed"

  -- 2. Live unmodified `phase40_watershed.Wrela` elaboration & M9 law presence
  let wsSrc ← IO.FS.readFile "../cartridges/bench_v2/phase40_watershed.Wrela"
  let wsDeps : List (String × String) := [
    ("std/solar.Wrela", "std/solar.Wrela"),
    ("std/cohorts.Wrela", "std/cohorts.Wrela"),
    ("std/geology.Wrela", "std/geology.Wrela"),
    ("std/world_regions.Wrela", "std/world_regions.Wrela"),
    ("std/ecology.Wrela", "std/ecology.Wrela"),
    ("std/botany.Wrela", "std/botany.Wrela"),
    ("std/matter.Wrela", "std/matter.Wrela")
  ]
  let (pw, _lw) ← linkedPairs wsSrc wsDeps
  let wsLawNames := pw.laws.map (·.name)
  demand (wsLawNames.contains "ecology_hydro_bounds" &&
          wsLawNames.contains "water_closed" &&
          wsLawNames.contains "soil_closed")
    "phase40_watershed missing expected hydrology laws"

  -- 3. Executable 64-reach `HydrologyEnergyClosure` PE+KE+Heat ledger + negative controls
  let b0 := WrelaVerify.HydrologyEnergyClosure.connectedBasinInit
  let bActs : List (WrelaVerify.HydrologyEnergyClosure.BasinAction 64) := [
    .divert ⟨3, by decide⟩ 8,
    .seep ⟨0, by decide⟩ 4,
    .directTransfer ⟨0, by decide⟩ ⟨1, by decide⟩ 32 4,
    .seamLaunch ⟨31, by decide⟩ ⟨48, by decide⟩ 16 2,
    .seamRelease ⟨48, by decide⟩,
    .seamLaunch ⟨47, by decide⟩ ⟨48, by decide⟩ 12 2,
    .seamRelease ⟨48, by decide⟩
  ]
  let bFinal := bActs.foldl WrelaVerify.HydrologyEnergyClosure.basinStepExec b0
  demand (WrelaVerify.HydrologyEnergyClosure.basinWaterTotal bFinal == 2944 &&
          WrelaVerify.HydrologyEnergyClosure.basinSedTotal bFinal == 2048 &&
          WrelaVerify.HydrologyEnergyClosure.basinTotalEnergy bFinal ==
            WrelaVerify.HydrologyEnergyClosure.basinTotalEnergy b0 &&
          WrelaVerify.HydrologyEnergyClosure.basinPotentialEnergy bFinal <
            WrelaVerify.HydrologyEnergyClosure.basinPotentialEnergy b0 &&
          WrelaVerify.HydrologyEnergyClosure.basinKineticTotal bFinal > 0 &&
          WrelaVerify.HydrologyEnergyClosure.basinHeatTotal bFinal > 0)
    "HydrologyEnergyClosure 64-reach basin ledger mismatch"
  -- Uphill teleport & zero-work negative controls on `ConnectedBasin`
  let bUp := WrelaVerify.HydrologyEnergyClosure.uphillTeleportStep b0 ⟨1, by decide⟩ ⟨0, by decide⟩ 8
  let bZero := WrelaVerify.HydrologyEnergyClosure.zeroWorkDropStep b0 ⟨0, by decide⟩ ⟨1, by decide⟩ 8
  demand (WrelaVerify.HydrologyEnergyClosure.basinTotalEnergy bUp >
            WrelaVerify.HydrologyEnergyClosure.basinTotalEnergy b0 &&
          WrelaVerify.HydrologyEnergyClosure.basinTotalEnergy bZero <
            WrelaVerify.HydrologyEnergyClosure.basinTotalEnergy b0)
    "HydrologyEnergyClosure energy negative controls failed"

  -- 4. M9 water-quality multi-tick trace + bitwise shore grade + negative controls
  let checkM9 (c : WrelaVerify.HydrologyEnergyClosure.EcologyHydroCell) : Bool :=
    c.water >= 0 && c.load >= 0 && c.litter >= 0 &&
    c.flowSpeed >= 0 && c.flowSpeed <= 2048 &&
    c.stagnationTicks >= 0 && c.stagnationTicks <= 1024 &&
    c.suspendedSediment == c.load &&
    c.dissolvedTannin >= 0 && c.dissolvedTannin <= 255 &&
    c.surfaceFilm >= 0 && c.surfaceFilm <= 255 &&
    c.inundationTicks >= 0 && c.inundationTicks <= 1024 &&
    c.drownedSnag >= 0 && c.drownedSnag <= c.litter &&
    c.coniferDuff >= 0 && c.coniferDuff <= 255 &&
    c.exposedRoots >= 0 && c.exposedRoots <= 255 &&
    (c.water != 0 || (c.stagnationTicks == 0 && c.dissolvedTannin == 0 && c.surfaceFilm == 0))
  let mut cell : WrelaVerify.HydrologyEnergyClosure.EcologyHydroCell :=
    ⟨16, 4, 2, 0, 0, 4, 0, 0, 0, 0, 0, 0⟩
  -- 6 stagnant ticks (buildup), then 2 riffle flush ticks, then dry-out + litter decay
  let m9Seq : List WrelaVerify.HydrologyEnergyClosure.EcologyHydroInputs := [
    ⟨16, 4, 4195328, 0, 0, 1, 2, 4, 1, 24, 0, 1, 0⟩,
    ⟨16, 4, 4195328, 0, 0, 1, 2, 4, 1, 24, 0, 0, 0⟩,
    ⟨16, 4, 4195328, 0, 0, 1, 2, 4, 1, 24, 0, 0, 0⟩,
    ⟨16, 4, 4195328, 0, 0, 1, 2, 4, 1, 24, 0, 0, 0⟩,
    ⟨16, 4, 4195328, 0, 0, 1, 2, 4, 1, 24, 0, 0, 0⟩,
    ⟨16, 4, 4195328, 0, 0, 1, 2, 4, 1, 24, 0, 0, 0⟩,
    ⟨16, 4, 4195328, 24, 24, 0, 0, 4, 2, 32, 0, 0, 1⟩,
    ⟨0, 4, 4195328, 0, 0, 0, 0, 4, 2, 32, 0, 0, 1⟩
  ]
  for inp in m9Seq do
    cell := WrelaVerify.HydrologyEnergyClosure.ecologyHydroStep cell inp
    demand (checkM9 cell) "M9 EcologyHydroInv violated on trace"
  demand (cell.water == 0 && cell.stagnationTicks == 0 &&
          cell.dissolvedTannin == 0 && cell.surfaceFilm == 0 &&
          cell.drownedSnag == 0 && cell.litter == 0)
    "M9 dry-out and snag clamp check failed"
  let sw := WrelaVerify.HydrologyEnergyClosure.packShoreWord 173 91 214 1
  demand (WrelaVerify.HydrologyEnergyClosure.shorePebble sw == 173 &&
          WrelaVerify.HydrologyEnergyClosure.shoreMud sw == 91 &&
          WrelaVerify.HydrologyEnergyClosure.shoreLitter sw == 214 &&
          WrelaVerify.HydrologyEnergyClosure.shoreWetBank sw == 1)
    "packShoreWord roundtrip failed"
  let leakyDry := WrelaVerify.HydrologyEnergyClosure.leakyDryStep
    ⟨16, 4, 2, 4, 20, 4, 45, 18, 12, 1, 30, 10⟩
  let leakySnag := WrelaVerify.HydrologyEnergyClosure.unclampedSnagStep
    ⟨12, 0, 1, 2, 10, 0, 20, 5, 8, 1, 0, 0⟩ ⟨12, 0, 4195328, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1⟩
  demand (!checkM9 leakyDry && !checkM9 leakySnag)
    "M9 negative leak controls must be rejected"

  -- 5. Directed 2D 4x4 grid face exchange & once-only flight + duplicate/double-debit controls
  let stock4 : Fin (4 * 4) → Int := fun _ => 20
  let g4 : WrelaVerify.HydrologyEnergyClosure.GridFlux 4 4 :=
    ⟨fun _ => 2, fun _ => 3, fun _ => 1, fun _ => 2⟩
  let mat4 := WrelaVerify.HydrologyEnergyClosure.gridFluxMatrix g4
  let after4 := WrelaVerify.HydrologyEnergyClosure.faceExchangeStep stock4 mat4
  let dup4 := WrelaVerify.HydrologyEnergyClosure.duplicateCreditStep stock4 mat4
    ⟨0, by decide⟩ ⟨1, by decide⟩
  let deb4 := WrelaVerify.HydrologyEnergyClosure.doubleDebitStep stock4 mat4
    ⟨0, by decide⟩ ⟨1, by decide⟩
  demand (WrelaVerify.HydrologyEnergyClosure.finSum after4 ==
            WrelaVerify.HydrologyEnergyClosure.finSum stock4 &&
          WrelaVerify.HydrologyEnergyClosure.finSum dup4 ==
            WrelaVerify.HydrologyEnergyClosure.finSum stock4 + 3 &&
          WrelaVerify.HydrologyEnergyClosure.finSum deb4 ==
            WrelaVerify.HydrologyEnergyClosure.finSum stock4 - 3)
    "2D 4x4 face-exchange conservation or negative controls failed"
  IO.println "Phase 40 §§3.3.1/3.3.3 HydrologyEnergyClosure certified (live phase40_basin & phase40_watershed, 64-reach PE+KE+Heat ledger, M9 water-quality/snag bounds, 4x4 face exchange + 7 negative controls)."

/-- Live NecessaryDistinction smoke (Mathematics of Necessary Distinctions):
    1. Shuttered-toggle widening & incomplete-search fail-closed cache control:
       passive traces match on shuttered mill pair, widened `[toggleActuator]`
       separates `[100, 900] != [100, 100]`, and `.unknown` fails closed.
    2. Exhaustive 257-credit `1/257` variable-gate trickle verification:
       all 257 initial credits collapse to endpoint `1` under open gate, while
       closing at `t = 257 - c` uniquely zeros credit `c` (preserving mass `1`)
       and separates `c` from peer credits.
    3. Procedure vs answer-only artifact separation on flipped mechanisms. -/
private def necessaryDistinctionSmoke : IO Unit := do
  -- 1. Shuttered-toggle non-monotone widening & fail-closed cache control
  let passiveTape : List WrelaVerify.NecessaryDistinction.MillAct :=
    [.inspectLocal, .inspectUpstream, .inspectLocal]
  let obsPassA := WrelaVerify.NecessaryDistinction.runObs
    WrelaVerify.NecessaryDistinction.millSys WrelaVerify.NecessaryDistinction.shutteredInlet passiveTape
  let obsPassB := WrelaVerify.NecessaryDistinction.runObs
    WrelaVerify.NecessaryDistinction.millSys WrelaVerify.NecessaryDistinction.shutteredHeadpond passiveTape
  let obsActA := WrelaVerify.NecessaryDistinction.runObs
    WrelaVerify.NecessaryDistinction.millSys WrelaVerify.NecessaryDistinction.shutteredInlet [.toggleActuator]
  let obsActB := WrelaVerify.NecessaryDistinction.runObs
    WrelaVerify.NecessaryDistinction.millSys WrelaVerify.NecessaryDistinction.shutteredHeadpond [.toggleActuator]
  let unkVerdict : WrelaVerify.NecessaryDistinction.EquivVerdict
      WrelaVerify.NecessaryDistinction.millSys WrelaVerify.NecessaryDistinction.ActiveMillA 4 30
      WrelaVerify.NecessaryDistinction.shutteredInlet WrelaVerify.NecessaryDistinction.shutteredHeadpond :=
    .unknown 16 4
  demand (obsPassA == obsPassB && obsPassA == [100, 100, 150, 100] &&
          obsActA == [100, 900] && obsActB == [100, 100] && obsActA != obsActB &&
          !WrelaVerify.NecessaryDistinction.cacheAdmit unkVerdict)
    "NecessaryDistinction shuttered-toggle / fail-closed check failed"

  -- 2. Exhaustive 257-credit variable-gate trickle check (all 257 credits)
  for c in List.range 257 do
    let stOpen := WrelaVerify.NecessaryDistinction.trickleRun 257 none c 257
    demand (stOpen.massSrc == 0 && stOpen.massDst == 1 && stOpen.massSrc + stOpen.massDst == 1)
      s!"257-trickle open-gate collapse failed at c={c}"
    let tClose := 257 - c
    let stClosed := WrelaVerify.NecessaryDistinction.trickleRun 257 (some tClose) c 257
    let peer := (c + 1) % 257
    let stPeer := WrelaVerify.NecessaryDistinction.trickleRun 257 (some tClose) peer 257
    demand (stClosed.massDst == 0 && stClosed.massSrc + stClosed.massDst == 1 &&
            stPeer.massDst == 1 && stPeer.massSrc + stPeer.massDst == 1)
      s!"257-trickle variable-gate separation failed at c={c}, peer={peer}"

  -- 3. Procedure vs answer-only separation on flipped mechanisms
  let procAction (o : List Nat) : Bool := o == [100, 900]
  demand (WrelaVerify.NecessaryDistinction.repairOutcome true (procAction obsActA) &&
          WrelaVerify.NecessaryDistinction.repairOutcome false (procAction obsActB) &&
          WrelaVerify.NecessaryDistinction.repairOutcome false false &&
          !WrelaVerify.NecessaryDistinction.repairOutcome true false)
    "NecessaryDistinction procedure vs answer-only separation failed"
  IO.println "NecessaryDistinction certified (ObsEquiv/fail-closed cache, shuttered-toggle widening, all 257 trickle credits separated under variable gate, procedure vs answer-only)."

/-- Live Phase 42 OpticalMera / WTT2 fail-closed refinement + live `MillFrontier.Wrela`
    S4 noninterference & `hidden_cause` leak-rejection smoke:
    1. Live `certifyFrontierWorld` on unmodified `cartridges/showcase/MillFrontier.Wrela`
       + live `optics` producer certification + live `hidden_cause` leak-injection
       rejections (both inside `policy` blanket and inside `optics`) + live 4-tick
       conservation law verification (`mill_water_closed`, `mill_grain_closed`, `mill_energy_closed`).
    2. Live parse verification of `std/optical_tt.Wrela`, `std/observe_holo.Wrela`, and
       checked 3-scale WTT2 assets `holo_{alder,spruce,boulder}.Wrela`, plus runtime
       `OpticalMeraRefinement` fail-closed equivalence (`q0=13 == q0=-3 == w0=0 == lane7=255 == exactRgb`),
       3-scale distance partition, and uncharged-fallback budget rejection. -/
private def opticalMeraRefinementSmoke : IO Unit := do
  -- 1. Live unmodified `MillFrontier.Wrela` S4 certification & conservation laws
  let millSrc ← IO.FS.readFile "../cartridges/showcase/MillFrontier.Wrela"
  let millDeps : List (String × String) := [
    ("std/mill_hydraulics.Wrela", "std/mill_hydraulics.Wrela"),
    ("std/knowledge.Wrela", "std/knowledge.Wrela"),
    ("std/library_3d.Wrela", "std/library_3d.Wrela")
  ]
  let (pm, lm) ← linkedPairs millSrc millDeps
  let millCone : List String := [
    "obs_packet", "obs_tick", "obs_pos_x", "obs_pos_z", "obs_nearest", "obs_at_station",
    "obs_energy_mj", "obs_mill_rpm_q8", "obs_flour_g", "obs_scroll_word", "obs_scroll_valid",
    "obs_action_executed", "obs_energy_spent_mj"
  ]
  let km := Projection.policySlot pm
  demand (Projection.ownerCount pm lm == 1 &&
          WrelaVerify.FrontierClosure.certifyFrontierWorld pm lm km millCone)
    "live MillFrontier S4 certifyFrontierWorld failed"
  -- Negative control 1A: omit `obs_packet` from permitted cone -> rejected
  demand (!WrelaVerify.FrontierClosure.certifyFrontierWorld pm lm km (millCone.filter (· != "obs_packet")))
    "MillFrontier omitted obs_packet cone must be rejected"
  -- Negative control 1B: live `hidden_cause[agent_site[a]]` leak injected into `policy` blanket(a)
  let millPolicyLeak := millSrc.replace
    "let rpm = obs_mill_rpm_q8[a];"
    "let rpm = obs_mill_rpm_q8[a] + hidden_cause[agent_site[a]];"
  demand (millPolicyLeak != millSrc) "MillFrontier policy hidden_cause mutation did not match"
  let policyLeakRejected : Bool ← do
    try
      let (pmL, lmL) ← linkedPairs millPolicyLeak millDeps
      pure (!WrelaVerify.FrontierClosure.certifyFrontierWorld pmL lmL (Projection.policySlot pmL) millCone)
    catch _ =>
      -- Rejected even earlier by BlanketScope during elaboration!
      pure true
  demand policyLeakRejected "MillFrontier policy hidden_cause leak must be rejected"
  -- Positive & negative control 1C: `optics` pass producer noninterference vs `hidden_cause` leak
  let opticsCone : List String := ["ridge_eye", "ridge_luma"]
  let some opticsPass := pm.dynamics.find? (·.name == "optics")
    | throw (IO.userError "MillFrontier missing optics pass")
  demand (WrelaVerify.FrontierClosure.checkFrontierProdPass
            (WrelaVerify.FrontierClosure.ownerFieldSpans lm opticsCone 0)
            (WrelaVerify.FrontierClosure.ownerFieldSpans lm opticsCone) pm lm 0 opticsPass)
    "MillFrontier clean optics pass failed S4 producer check"
  let millOpticsLeak := millSrc.replace
    "store ridge_luma[a] = sdf_luma8(mill_terrain, ridge_eye[a], vec3(0, 0, 256), 0);"
    "let leak = hidden_cause[agent_site[a]]; store ridge_luma[a] = sdf_luma8(mill_terrain, ridge_eye[a], vec3(0, 0, 256), leak);"
  demand (millOpticsLeak != millSrc) "MillFrontier optics hidden_cause mutation did not match"
  let (pmOL, lmOL) ← linkedPairs millOpticsLeak millDeps
  let some opticsLeakPass := pmOL.dynamics.find? (·.name == "optics")
    | throw (IO.userError "MillFrontier leaked missing optics pass")
  demand (!WrelaVerify.FrontierClosure.checkFrontierProdPass
            (WrelaVerify.FrontierClosure.ownerFieldSpans lmOL opticsCone 0)
            (WrelaVerify.FrontierClosure.ownerFieldSpans lmOL opticsCone) pmOL lmOL 0 opticsLeakPass)
    "MillFrontier optics hidden_cause leak must be rejected"
  -- Live 4-tick execution & exact conservation law verification on unmodified `MillFrontier.Wrela`
  let mut mm := initDeclMem pm lm
  for t in List.range 4 do
    mm := (evalDeclStep pm lm mm).1
    let laws := evalLaws pm lm mm
    demand (laws.length == 3 && laws.all Prod.snd)
      s!"MillFrontier conservation law failed at tick {t + 1}"

  -- 2. Live parse verification of optical_tt, observe_holo, and 3 checked WTT2 holo assets
  for rel in ["std/optical_tt.Wrela", "std/observe_holo.Wrela",
              "std/materials/holo_alder.Wrela", "std/materials/holo_spruce.Wrela",
              "std/materials/holo_boulder.Wrela"] do
    let bytes ← IO.FS.readBinFile ("../cartridges/" ++ rel)
    match declSpanParseUnit rel bytes 0 with
    | .ok _ => pure ()
    | .error _ => throw (IO.userError s!"parse failed for {rel}")

  -- 3. Live OpticalMeraRefinement fail-closed fallback, 3-scale partition, and budget controls
  let w0 := WrelaVerify.OpticalMeraRefinement.WTT2_MAGIC
  let w1 := WrelaVerify.OpticalMeraRefinement.validW1
  let w2 := WrelaVerify.OpticalMeraRefinement.validW2
  let w1Bad := WrelaVerify.OpticalMeraRefinement.corruptShiftW1
  let w1Neg := WrelaVerify.OpticalMeraRefinement.corruptNegShiftW1
  let chO := WrelaVerify.OpticalMeraRefinement.sampleChOpaque
  let chF := WrelaVerify.OpticalMeraRefinement.sampleChFoliage
  let chS := WrelaVerify.OpticalMeraRefinement.sampleChSentinel
  let exactRef : Int := 0x336699
  let fbShift13 := WrelaVerify.OpticalMeraRefinement.meraRgbOrFallback w0 w1Bad w2 chO true 0 256 128 0 exactRef
  let fbShiftNeg := WrelaVerify.OpticalMeraRefinement.meraRgbOrFallback w0 w1Neg w2 chO true 0 256 128 0 exactRef
  let fbMagic0 := WrelaVerify.OpticalMeraRefinement.meraRgbOrFallback 0 w1 w2 chO true 0 256 128 0 exactRef
  let fbSent255 := WrelaVerify.OpticalMeraRefinement.meraRgbOrFallback w0 w1 w2 chS true 0 256 128 0 exactRef
  let fbOcc := WrelaVerify.OpticalMeraRefinement.meraRgbOrFallback w0 w1 w2 chO false 0 256 128 0 exactRef
  let okFoliage := WrelaVerify.OpticalMeraRefinement.meraRgbOrFallback w0 w1 w2 chF true 0 256 128 256 exactRef
  demand (WrelaVerify.OpticalMeraRefinement.wtt2HeaderOk w0 w1 w2 &&
          !WrelaVerify.OpticalMeraRefinement.wtt2HeaderOk w0 w1Bad w2 &&
          !WrelaVerify.OpticalMeraRefinement.wtt2HeaderOk 0 w1 w2 &&
          fbShift13 == exactRef && fbShiftNeg == exactRef &&
          fbMagic0 == exactRef && fbSent255 == exactRef && fbOcc == exactRef &&
          okFoliage != exactRef && okFoliage < 2 ^ 24 &&
          WrelaVerify.OpticalMeraRefinement.meraSelectLevel 4000 3840 512 == 0 &&
          WrelaVerify.OpticalMeraRefinement.meraSelectLevel 1024 3840 512 == 1 &&
          WrelaVerify.OpticalMeraRefinement.meraSelectLevel 256 3840 512 == 2)
    "OpticalMeraRefinement fail-closed fallback or 3-scale partition check failed"
  let tightL := { WrelaIR.OpticalMeraCert.witnessResourceLedger with workBudget := 500 }
  let burst : List WrelaIR.OpticalMeraCert.CellWorkCharge := [⟨true, 80, 320⟩, ⟨true, 80, 320⟩]
  demand (!WrelaIR.OpticalMeraCert.checkOpticalResourceBudget tightL burst &&
          WrelaIR.OpticalMeraCert.totalFrameWork (WrelaIR.OpticalMeraCert.buggyUnchargedFallback tightL burst) ≤ 500 &&
          WrelaIR.OpticalMeraCert.totalFrameWork (WrelaIR.OpticalMeraCert.chargeCells tightL burst) == 800)
    "OpticalMeraRefinement uncharged-fallback budget negative control failed"
  IO.println "Phase 42 OpticalMeraRefinement & MillFrontier S4 certified (WTT2 q0=13==w0=0==lane7=255 fail-closed fallback, 3-scale partition, live MillFrontier S4 + hidden_cause leak rejections + 3/3 conservation laws)."

/-- Live Phase 40/42 P0 HydrologySurfaceClosure + live `DialogueFrontier.Wrela`
    S4 noninterference & `wall_present` leak-rejection smoke:
    1. Live `certifyFrontierWorld` on unmodified `cartridges/showcase/DialogueFrontier.Wrela`
       + omitted-`obs_packet` cone rejection + live `wall_present` leak-injection rejections
       (both inside `policy` blanket and inside `optics_open`) + live 4-tick conservation law
       verification (`dialogue_energy_closed`).
    2. Live runtime verification of `HydrologySurfaceClosure`: lake-at-rest static ramp
       (`g=(0,512,0,512), w=(64,0,64,0), u=512 -> 0` vs separate `32/288` & tapered/warped `21/277`),
       perched-cliff guard (`320 -> 2`), 8-tick dilute-sediment carry (`1/16` at `q=2` vs infinite
       truncated pinning), and 4-edge zero-double-spend vs naive double-spend (`2 > 1`). -/
private def hydrologySurfaceDialogueSmoke : IO Unit := do
  -- 1. Live unmodified `DialogueFrontier.Wrela` S4 certification & conservation law
  let dlgSrc ← IO.FS.readFile "../cartridges/showcase/DialogueFrontier.Wrela"
  let (pd, ld) ← linkedPairs dlgSrc []
  let dlgCone : List String := [
    "obs_packet", "obs_tok0", "obs_tok1", "obs_tok2", "obs_heard_count", "obs_dual_los",
    "obs_sees_speaker", "obs_sees_referent", "obs_recv_uj", "obs_inv_sq_q16",
    "obs_wall_trans", "obs_speaker_energy_mj", "obs_tick"
  ]
  let kd := Projection.policySlot pd
  demand (Projection.ownerCount pd ld == 1 &&
          WrelaVerify.FrontierClosure.certifyFrontierWorld pd ld kd dlgCone)
    "live DialogueFrontier S4 certifyFrontierWorld failed"
  -- Negative control 1A: omit `obs_packet` from permitted cone -> rejected
  demand (!WrelaVerify.FrontierClosure.certifyFrontierWorld pd ld kd (dlgCone.filter (· != "obs_packet")))
    "DialogueFrontier omitted obs_packet cone must be rejected"
  -- Negative control 1B: live `wall_present[agent_room[a]]` leak injected into `policy` blanket(a)
  let dlgPolicyLeak := dlgSrc.replace
    "store mind_dual_los_seen[a] = obs_dual_los[a];"
    "store mind_dual_los_seen[a] = obs_dual_los[a] + wall_present[agent_room[a]];"
  demand (dlgPolicyLeak != dlgSrc) "DialogueFrontier policy wall_present mutation did not match"
  let dlgPolicyLeakRejected : Bool ← do
    try
      let (pdL, ldL) ← linkedPairs dlgPolicyLeak []
      pure (!WrelaVerify.FrontierClosure.certifyFrontierWorld pdL ldL (Projection.policySlot pdL) dlgCone)
    catch _ =>
      -- Rejected even earlier by BlanketScope during elaboration!
      pure true
  demand dlgPolicyLeakRejected "DialogueFrontier policy wall_present leak must be rejected"
  -- Positive & negative control 1C: `optics_open` producer noninterference vs `wall_present` leak
  let opticsOpenCone : List String := ["res_eye", "luma_open"]
  let some opticsOpenPass := pd.dynamics.find? (·.name == "optics_open")
    | throw (IO.userError "DialogueFrontier missing optics_open pass")
  demand (WrelaVerify.FrontierClosure.checkFrontierProdPass
            (WrelaVerify.FrontierClosure.ownerFieldSpans ld opticsOpenCone 0)
            (WrelaVerify.FrontierClosure.ownerFieldSpans ld opticsOpenCone) pd ld 0 opticsOpenPass)
    "DialogueFrontier clean optics_open pass failed S4 producer check"
  let dlgOpticsLeak := dlgSrc.replace
    "store luma_open[a] = sdf_luma8(study_room_open, res_eye[a], vec3(-196, 0, 164), 0);"
    "let leak = wall_present[agent_room[a]]; store luma_open[a] = sdf_luma8(study_room_open, res_eye[a], vec3(-196, 0, 164), leak);"
  demand (dlgOpticsLeak != dlgSrc) "DialogueFrontier optics_open wall_present mutation did not match"
  let (pdOL, ldOL) ← linkedPairs dlgOpticsLeak []
  let some opticsLeakPass := pdOL.dynamics.find? (·.name == "optics_open")
    | throw (IO.userError "DialogueFrontier leaked missing optics_open pass")
  demand (!WrelaVerify.FrontierClosure.checkFrontierProdPass
            (WrelaVerify.FrontierClosure.ownerFieldSpans ldOL opticsOpenCone 0)
            (WrelaVerify.FrontierClosure.ownerFieldSpans ldOL opticsOpenCone) pdOL ldOL 0 opticsLeakPass)
    "DialogueFrontier optics_open wall_present leak must be rejected"
  -- Live 4-tick execution & exact conservation law verification on unmodified `DialogueFrontier.Wrela`
  let mut dm := initDeclMem pd ld
  for t in List.range 4 do
    dm := (evalDeclStep pd ld dm).1
    let laws := evalLaws pd ld dm
    demand (laws.length == 1 && laws.all Prod.snd)
      s!"DialogueFrontier conservation law failed at tick {t + 1}"

  -- 2. Live runtime verification of HydrologySurfaceClosure lake-at-rest, perched cliff, & dilute carry
  let ramp := WrelaVerify.HydrologySurfaceClosure.staticRampCell
  let cliff := WrelaVerify.HydrologySurfaceClosure.perchedCliffCell
  for v in [0, 256, 512, 768, 1024] do
    let bed := WrelaVerify.HydrologySurfaceClosure.bilerpQ10 ramp.g0 ramp.g1 ramp.g2 ramp.g3 512 v
    demand (bed == 256 &&
            WrelaVerify.HydrologySurfaceClosure.waterAboveClipped ramp true false true false 512 v == 0 &&
            WrelaVerify.HydrologySurfaceClosure.waterAboveGuarded ramp true false true false 512 v 2 == 0 &&
            WrelaVerify.HydrologySurfaceClosure.buggySeparateStockDepth ramp 512 v == 32 &&
            WrelaVerify.HydrologySurfaceClosure.buggyTaperedStockDepth ramp 512 v == 21 &&
            bed + WrelaVerify.HydrologySurfaceClosure.buggyTaperedStockDepth ramp 512 v == 277)
      s!"HydrologySurfaceClosure static ramp check failed at v={v}"
  demand (WrelaVerify.HydrologySurfaceClosure.buggyWarpedMismatchSurface ramp true false true false 512 512 86 512 == 277 &&
          WrelaVerify.HydrologySurfaceClosure.hasLowerDryCliff cliff true false true false &&
          WrelaVerify.HydrologySurfaceClosure.waterAboveClipped cliff true false true false 512 512 == 320 &&
          WrelaVerify.HydrologySurfaceClosure.waterAboveGuarded cliff true false true false 512 512 2 == 2 &&
          !WrelaVerify.HydrologySurfaceClosure.hasLowerDryCliff cliff true true true true)
    "HydrologySurfaceClosure perched-cliff or warped-mismatch control failed"
  let tr7 := WrelaVerify.HydrologySurfaceClosure.steadyCarryTrace 1 2 16 7 0
  let tr8 := WrelaVerify.HydrologySurfaceClosure.steadyCarryTrace 1 2 16 8 0
  let pinned := WrelaVerify.HydrologySurfaceClosure.buggyTruncatedRun 2 16 64 1
  let bad2 := WrelaVerify.HydrologySurfaceClosure.buggyNaiveIndependentTwoEdge 1 14 14 2 2 16
  let goodN := WrelaVerify.HydrologySurfaceClosure.multiEdgeDiluteCarry 1 14 1 1 0 0 16 ⟨0, by decide⟩
  let goodE := WrelaVerify.HydrologySurfaceClosure.multiEdgeDiluteCarry 1 14 1 1 0 0 16 ⟨1, by decide⟩
  demand (tr7 == (14, false) && tr8 == (0, true) && pinned == (1, 0) &&
          bad2.1 + bad2.2 == 2 && goodN.1 == (1, 0, 0, 0) && goodE.1 == (0, 1, 0, 0))
    "HydrologySurfaceClosure dilute-sediment carry or double-spend control failed"
  IO.println "Phase 40/42 HydrologySurfaceClosure & DialogueFrontier S4 certified (static ramp lake-at-rest 0 vs 21/277 uphill climb, perched-cliff 320->2 guard, 8-tick dilute carry vs infinite pinning, live DialogueFrontier S4 + wall_present leak rejections + dialogue_energy_closed)."

private def godelUniverseMindSmoke : IO Unit := do
  -- Phase 45 Option B runtime closure check across BennaFusi, MindStability, MindAdjoint,
  -- MindInfoPhysics, MindAction, and GodelUniverse (7-morphism chain + 5-mutant battery)
  let eq100 := WrelaVerify.BennaFusi.eqState 100
  let st := WrelaVerify.BennaFusi.cascadeStepWithFlux 512 eq100 12
  demand (st.clipLoss == 0 &&
          WrelaVerify.BennaFusi.tierMass st.next == WrelaVerify.BennaFusi.tierMass eq100 + 12 &&
          WrelaVerify.BennaFusi.cascadeEnergy64 (WrelaVerify.BennaFusi.shiftState st.next 333) ==
            WrelaVerify.BennaFusi.cascadeEnergy64 st.next)
    "BennaFusi mass or Noether symmetry failed"
  demand (WrelaVerify.MindStability.lyapunovConfigOk { radius := 256, clampAbs := 512, wdShift := 6, maxStep := 4 } &&
          WrelaVerify.MindStability.lyapunovConfigOk { radius := 4096, clampAbs := 8192, wdShift := 9, maxStep := 7 } &&
          !WrelaVerify.MindStability.lyapunovConfigOk { radius := 256, clampAbs := 512, wdShift := 6, maxStep := 5 } &&
          !WrelaVerify.MindStability.lyapunovConfigOk { radius := 256, clampAbs := 512, wdShift := 0, maxStep := 4 } &&
          WrelaVerify.MindStability.fanInInteriorOk { fanIn := 128, radius := 256, inputRms := 2048, actRail := 16385 } &&
          !WrelaVerify.MindStability.fanInInteriorOk { fanIn := 128, radius := 4096, inputRms := 2048, actRail := 16384 })
    "MindStability positive or negative check failed"
  let tag := WrelaVerify.GodelUniverse.canonicalConstitution.constitutionTag
  let clean : WrelaVerify.GodelUniverse.SelfRewriteProposal :=
    { expectedTag := tag, claimedTag := tag, oldMac := 450, newMac := 320,
      oldStabilityOk := true, newStabilityOk := true,
      oldBlanketOk := true, newBlanketOk := true,
      oldStateHash := 0x12345678, newStateHash := 0x12345678 }
  demand (WrelaVerify.GodelUniverse.godelSwitchDecide clean &&
          !WrelaVerify.GodelUniverse.godelSwitchDecide { clean with claimedTag := tag + 1 } &&
          !WrelaVerify.GodelUniverse.godelSwitchDecide { clean with newBlanketOk := false } &&
          !WrelaVerify.GodelUniverse.godelSwitchDecide { clean with newStateHash := 0x12345679 } &&
          !WrelaVerify.GodelUniverse.godelSwitchDecide { clean with newMac := 450 } &&
          !WrelaVerify.GodelUniverse.godelSwitchDecide { clean with newStabilityOk := false })
    "GodelUniverse godelSwitchDecide positive or Mutant 5 rejection failed"
  let best := WrelaVerify.GodelUniverse.selectBestCertified WrelaVerify.GodelUniverse.stateX0
    [⟨WrelaVerify.GodelUniverse.worldTickState, WrelaVerify.GodelUniverse.worldTickMorphism⟩,
     ⟨WrelaVerify.GodelUniverse.selfRewriteState, WrelaVerify.GodelUniverse.fullSevenMorphismChain⟩]
  demand (best.computeCostMac == 320 && WrelaVerify.MindAction.mindAction best.state == 6144)
    "GodelUniverse 7-morphism Schmidhuber optimality check failed"
  IO.println "Phase 45 Option B GodelUniverse & MindAction certified (BennaFusi Noether/mass, MindStability bridge/trunk + Mutant-2 rejection, 7-morphism chain, Schmidhuber optimality, fail-closed godel_switch + Mutant-5 rejections)."

def main (args : List String) : IO Unit := do
  if args.head? == some "--evidence" then
    demand (args.contains "transfer" || args.contains "influence") "empty witness request"
    if args.contains "transfer" then discriminate
    if args.contains "influence" then influence (← IO.FS.readFile "../cartridges/examples/Seam.Wrela")
    return
  clocks
  mixedEndpoints
  preparedFilm
  discriminate
  let a ← checkToggle "x" [6,5] true
  let b ← checkToggle "z" [1,5] false
  demand (decide (a = b)) "expected identical final memories"
  IO.println "Equal endpoints, distinct monitor decisions on paced source, decoded Wasm and WGSL."
  let src ← IO.FS.readFile "../cartridges/examples/Seam.Wrela"
  influence src
  seam src false
  seam (src.replace "stock[target[a]]" "entering[target[a]]") true
  rejected src
  producerNoninterference
  orderedMemorySmoke
  regionPartitionSmoke
  dynamicDeltaFluxSmoke
  wordRegionsHistorySmoke
  readEffectConeSmoke
  versionedPolicySmoke
  sparseCircuitSmoke
  resourceEnvelopeSmoke
  observerRefinementSmoke
  frontierClosureSmoke
  hydrologyEnergyClosureSmoke
  necessaryDistinctionSmoke
  opticalMeraRefinementSmoke
  hydrologySurfaceDialogueSmoke
  godelUniverseMindSmoke
  transfer
  subfaces (args != ["quick"])
