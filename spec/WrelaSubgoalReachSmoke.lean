/- Exact paired replay of one selected-row S8 candidate, never an active
   world replacement. Run from spec/ with lean --run WrelaSubgoalReachSmoke.lean. -/
import WrelaLang.DeclSpanParse
import WrelaLang.DeclModule
import WrelaVerify.ExecutionPlan
import WrelaVerify.FloorPayment
import WrelaVerify.PrivateHistory
import WrelaVerify.SubgoalReach
import WrelaVerify.ReachCycle

open WrelaCore WrelaLang WrelaIR WrelaVerify WrelaBackends

private def demand (ok : Bool) (msg : String) : IO Unit :=
  unless ok do throw (IO.userError s!"reach projection: {msg}")

private def checked (stage : String) (r : CheckM α) : IO α :=
  match r with
  | .ok a => pure a
  | .error d => throw (IO.userError s!"{stage}: {d.code} {d.message}")

private def graph (entry src : String) : IO ModuleGraph := do
  let (root,_) ← checked "entry" (declSpanParseUnit entry src.toUTF8)
  let mut pending := root.allImports.map (·.path)
  let mut units := [root]
  let mut offset := src.utf8ByteSize + 1
  while let dep :: rest := pending do
    pending := rest
    unless units.any (·.path == dep) do
      demand (dep.startsWith "std/" && (dep.splitOn "/").length == 2 &&
        !(dep.splitOn "/").contains ".." && (dep.splitOn "\\").length == 1 && dep.endsWith ".Wrela")
        "dependency is not a repo-native std module"
      let bytes ← IO.FS.readBinFile ("../cartridges/" ++ dep)
      let (unit,_) ← checked "import" (declSpanParseUnit dep bytes offset)
      units := unit :: units
      offset := offset + bytes.size + 1
      pending := unit.allImports.map (·.path) ++ pending
  return {entryPath := entry, units}

private structure Arm where
  tp : TypedDeclProg
  layout : SoaLayout
  plan : ExecutionPlan
  scheduled : ScheduledPar
  decoded : WasmModV2
  codeBytes : Nat

private def ofRaw (raw : DeclProg) : IO Arm := do
  let tp ← checked "elaborate" (elabDeclProg raw)
  let some layout := buildSoaLayout tp | throw (IO.userError "missing reach layout")
  let plan ← checked "actual plan" (ExecutionPlan.build tp layout)
  let some scheduled := plan.executable? | throw (IO.userError "missing schedule")
  demand (plan.route == .wordRegions && scheduled.references.isEmpty) "not a direct word-region carrier"
  let encoded := encodeWasmV2 plan.wasm
  let some code := decodeAuditWasmV2 encoded | throw (IO.userError "reach artifact failed audit")
  return ⟨tp,layout,plan,scheduled,code,encoded.size⟩

private def arm (entry source : String) : IO Arm := do
  ofRaw (← checked "link" (monomorphizeWorld (← graph entry source)))

private def equalAll (a b : Mem) : Bool :=
  a.state == b.state && a.input == b.input && a.output == b.output &&
  a.table == b.table && a.evalSeg == b.evalSeg && a.scratch == b.scratch

private def evaluate (f : Arm) (before : Mem) : IO (Mem × Mem) := do
  let expected := (evalDeclStep f.tp f.layout before).1
  let .ok scheduled := f.scheduled.step before | throw (IO.userError "reach schedule rejected")
  let tick := (tickLens.read before).map BitVec.toNat |>.getD 0
  let decoded := ExecutionPlan.evalDecoded f.decoded f.layout.memLayout before tick f.plan.loopBudget
  demand (ExecutionPlan.sameFrame expected scheduled && ExecutionPlan.sameFrame expected decoded)
    "TypedDecl, WordRegions and decoded emitted Wasm must agree"
  demand ((evalLaws f.tp f.layout expected).all (·.2)) "a declared conservation law failed"
  return (expected,decoded)

private def readWord (f : Arm) (m : Mem) (name : String) (i : Nat) : Nat :=
  readColU32 f.layout m ("field." ++ name) i

private def probeSource (queriedRow : String) := (r#"
import "std/subgoal_plan.Wrela" as Plan;
world SelectedRowCheck {
  index Q = fin(18);
  clock fast = @1x;
  field links[Q] : fiber8<i32> = 0 @world;
  field query_src[Q] : i32 = 0 @world;
  field query_dst[Q] : i32 = 0 @world;
  field full_answer[Q] : i32 = 0 @world;
  field selected_answer[Q] : i32 = 0 @world;
  dynamics query @fast (locality: 0, rewind: none) {
    for q: Q {
      let adj = Plan__reach_init(links[q]);
      let all = Plan__reach_square(adj);
      store full_answer[q] = if Plan__backward_reachable(all, query_src[q], query_dst[q]) { 1 } else { 0 };
      store selected_answer[q] = if Plan__reach_selected(adj, QUERY_ROW, query_dst[q]) { 1 } else { 0 };
    }
  }
}"#).replace "QUERY_ROW" queriedRow

private def twoHop (s mid dst : Nat) : List Int :=
  (List.range 8).map fun i => if i == s then Int.ofNat (2^mid)
    else if i == mid then Int.ofNat (2^dst) else 0

private def queryCases : List (List Int × Int × Int × Nat) :=
  (List.range 8).flatMap (fun s =>
    let rows := twoHop s ((s+1)%8) ((s+2)%8)
    [(rows,Int.ofNat s,Int.ofNat ((s+2)%8),1),
     (rows,Int.ofNat s,Int.ofNat ((s+3)%8),0)]) ++
  [(twoHop 0 3 7, -2147483648, 2147483647, 1),
   (twoHop 7 3 0, 2147483647, -2147483648, 1)]

private def probe (mutated : Bool) : IO Nat := do
  let r := if mutated then "query_src[q] ^ 4" else "query_src[q]"
  let f ← arm "bench_v2/SubgoalSelectionProbe.Wrela" (probeSource r)
  let mut initial := initDeclMem f.tp f.layout
  for ((rows,src,dst,_),i) in queryCases.zipIdx do
    initial := writeSoaVal 16 [] f.layout initial "field.links" (.fiber8 .i32) i (.fiber8V rows)
    initial := writeSoaVal 16 [] f.layout initial "field.query_src" .i32 i (.intV src)
    initial := writeSoaVal 16 [] f.layout initial "field.query_dst" .i32 i (.intV dst)
  let (committed,_) ← evaluate f initial
  let mut mismatches := 0
  for ((_,_,_,expected),i) in queryCases.zipIdx do
    demand (readWord f committed "full_answer" i == expected) "full square did not match the physical query table"
    if readWord f committed "selected_answer" i != expected then mismatches := mismatches + 1
  return mismatches

private def forcing (f : Arm) (m : Mem) (v : Int) : IO Mem := do
  let some ch := f.layout.channels.find? (·.chanName == "env_drive")
    | throw (IO.userError "missing real Frontier weather input")
  demand (readColU32 f.layout m ch.countCol 0 < ch.cap) "Frontier weather ring is full"
  return channelPush [] f.layout m ch (.intV v)

private def policyOps (f : Arm) : IO Nat := do
  let some region := f.plan.regions.find? (·.name == "policy")
    | throw (IO.userError "missing active Frontier policy")
  pure region.ops.length

private def appendWord (out : ByteArray) (x : Nat) : ByteArray :=
  (List.range 4).foldl (fun b i => b.push (x >>> (8*i)).toUInt8) out

private def fixtureHeader (lay : MemoryLayout) (ctrl water rows : Nat) : ByteArray :=
  [lay.stateBytes,lay.inputBytes,lay.tableBytes,lay.outputBytes,lay.evalBytes,
   lay.scratchBytes,lay.maxAstNodes,ctrl,water,rows].foldl appendWord "WRLM".toUTF8

private def fixtureCode (out : ByteArray) (a : Arm) : ByteArray :=
  let wasm := encodeWasmV2 a.plan.wasm
  appendWord out wasm.size ++ wasm

private def fixtureMemory (m : Mem) : ByteArray :=
  m.state ++ m.input ++ m.table ++ m.output ++ m.evalSeg ++ m.scratch

private def fixtureRow (out : ByteArray) (before after : Mem) (ctrl : Nat) : ByteArray :=
  appendWord out ctrl ++ fixtureMemory before ++ fixtureMemory after

private def publicOffset (f : Arm) (name : String) : IO Nat := do
  let some c := f.layout.findCol ("field." ++ name) | throw (IO.userError "missing public fixture column")
  demand (c.seg == .state && c.elemBytes == 4 && c.card > 0) "unexpected public fixture column"
  return c.off

private def changePolicyLet (p : DeclProg) (name : String) (f : DeclExpr → DeclExpr) : DeclProg :=
  {p with items := p.items.map fun
    | .dynamicsDecl d => match d.name,d.body with
        | "policy", [.forEach sp idx dom body] =>
          .dynamicsDecl {d with body := [.forEach sp idx dom (body.map fun
            | .letS s n e => .letS s n (if n == name then f e else e)
            | stmt => stmt)]}
        | _,_ => .dynamicsDecl d
    | it => it}

def main (args : List String) : IO Unit := do
  let sink ← IO.getStdout
  let native := args == ["--native-fuel-fixture"]
  demand (args.isEmpty || native) "expected normal smoke or a native test pipe"
  if native then
    demand (!(← sink.isTty) && (← (← IO.getStdin).getLine) == "selected-row-fuel-fixture/1\n")
      "native fuel fixtures are only sent to the test pipe"
  demand ((← probe false) == 0 && (← probe true) > 0)
    "the signed-clamp or discriminating wrong-row check failed"
  let entry := "showcase/FrontierWorld.Wrela"
  let source ← IO.FS.readFile ("../cartridges/" ++ entry)
  let incumbent ← arm entry source
  let raw := incumbent.tp.raw
  let changedHelper := {raw with items := raw.items.map fun
    | .stepDecl d => if d.name == "Plan__reach_selected" then
        .stepDecl {d with body := .boolLit d.span false}
      else .stepDecl d
    | it => it}
  let reusedSquare := {raw with items := raw.items.map fun
    | .dynamicsDecl d => match d.name,d.body with
        | "policy",[.forEach sp idx dom body] =>
          .dynamicsDecl {d with body := [.forEach sp idx dom
            (body ++ [.letS sp "other_square_use" (.var sp "r1")])]}
        | _,_ => .dynamicsDecl d
    | it => it}
  let .ok () := ReachCycle.checkLiveShape raw |
    throw (IO.userError "the active Frontier's exact forced cycle dependency was not recognized")
  let edgeRemoved := changePolicyLet raw "adj" fun
    | .call sp "pack8_i32" (.binop _ _ fromGraph _ :: rest) =>
      .call sp "pack8_i32" (fromGraph :: rest)
    | x => x
  let goalChanged := changePolicyLet raw "goal_state" fun e => .lit e.span 3
  for mutant in [edgeRemoved,goalChanged] do
    let _ ← checked "drifted source is still valid" (elabDeclProg mutant)
    let .ok _ := SubgoalReach.specializeSource mutant |
      throw (IO.userError "drift must still satisfy the general selected-row law")
    let .error "cycleDependencyShapeRejected" := ReachCycle.checkLiveShape mutant |
      throw (IO.userError "a removed authored edge or changed goal kept the vacuity certificate")
  let .error "squareBindingReused" := ReachCycle.checkLiveShape reusedSquare |
    throw (IO.userError "cycle diagnosis must not ignore another use of the square")
  let .error "sourceLawShapeChanged" := SubgoalReach.specializeSource changedHelper |
    throw (IO.userError "the source guard did not reject the changed helper")
  let .error "squareBindingReused" := SubgoalReach.specializeSource reusedSquare |
    throw (IO.userError "the source guard did not reject the reused binding")
  let .ok specialization := SubgoalReach.specializeSource raw |
    throw (IO.userError "actual closed source did not match the checked reach specialization")
  let proposed ← ofRaw specialization.program
  for f in [incumbent,proposed] do
    demand (Projection.certifyHistory f.tp f.layout &&
      WrelaVerify.Floor.Billing.transfers f.tp f.layout) "isolation or paid Body21 accounting regressed"
  let originalOps ← policyOps incumbent
  let proposedOps ← policyOps proposed
  demand (proposedOps < originalOps && proposed.codeBytes < incumbent.codeBytes)
    "selected row did not reduce the actual compiled plan"
  let mut oldState := initDeclMem incumbent.tp incumbent.layout
  let mut newState := initDeclMem proposed.tp proposed.layout
  demand (equalAll oldState newState) "the candidate changed the initialized layout or contents"
  let initState := oldState
  let some sensor := incumbent.layout.findCol "field.Sense__sensorium"
    | throw (IO.userError "missing actual Frontier delivery")
  let mut changedDeliveries := 0
  let inputs : List Int := [0x00272b01,0x0f9b1207,0x1a3fbb08,0x40147911,0x35015402,0x5979a90b,0x1728bc00,0x1f1e0206]
  let mut frames := ByteArray.empty
  if native then
    demand (incumbent.layout.memLayout == proposed.layout.memLayout)
      "the candidate changed the native ABI"
    frames := fixtureCode (fixtureCode (fixtureHeader incumbent.layout.memLayout
      (← publicOffset incumbent "ctrl_word") (← publicOffset incumbent "surface_water")
      (inputs.length + 1)) incumbent) proposed
  for v in inputs do
    let beforeA ← forcing incumbent oldState v
    let beforeB ← forcing proposed newState v
    let (a,wa) ← evaluate incumbent beforeA
    let (b,wb) ← evaluate proposed beforeB
    if native then
      demand (equalAll beforeA beforeB) "fuel pair diverged before the step"
      frames := fixtureRow frames beforeA wa v.toNat
    demand (equalAll a b && equalAll wa wb) "commit or decoded scratch diverged across Frontier arms"
    demand (readWord incumbent a "ctrl_word" 0 == v.toNat) "real weather input did not commit"
    if a.readSpan (sensor.elemSpan 0) != oldState.readSpan (sensor.elemSpan 0) then
      changedDeliveries := changedDeliveries + 1
    oldState := a
    newState := b
  demand (changedDeliveries > 1 && readWord incumbent oldState "surface_water" 0 !=
           readWord incumbent initState "surface_water" 0) "no changing delivery or public water response"
  demand (oldState.state != initState.state) "Frontier trajectory did not actually advance"
  if native then
    -- The first input and its fork differ only in the low weather byte (rain amount).
    -- Both are actual external ring inputs into the same initialized world.
    let rainFork := 0x00272b19
    let before ← forcing incumbent initState rainFork
    let (a,wa) ← evaluate incumbent before
    let (b,wb) ← evaluate proposed before
    demand (equalAll a b && equalAll wa wb) "rain fork did not preserve the six decoded segments"
    demand (readWord incumbent a "ctrl_word" 0 == rainFork.toNat) "rain fork did not commit"
    sink.write (fixtureRow frames before wa rainFork.toNat)
    sink.flush
    return
  IO.println s!"{queryCases.length} changing-graph/clamp controls plus a rejected wrong row; {inputs.length} paired real Frontier inputs; policy word ops {originalOps}→{proposedOps}; encoded Wasm bytes {incumbent.codeBytes}→{proposed.codeBytes}; no runtime switch or timing claim."
