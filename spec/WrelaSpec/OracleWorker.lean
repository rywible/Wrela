import WrelaIR.ObserveRows
import WrelaIR.PacketLens
import WrelaIR.WordAD
import WrelaIR.WordEval
import WrelaBackends.ObserveWasm
import WrelaBackends.Readout
import WrelaBackends.LineTile
import WrelaBackends.ParADCode
import WrelaVerify.ExecutionPlan
import WrelaVerify.OrderedArtifact
import WrelaVerify.ParAD
import WrelaVerify.HistoryLaw
import WrelaVerify.RankArtifact
import WrelaVerify.TileOperands
import WrelaVerify.AdjointPlan
import WrelaVerify.ColumnWasm
import WrelaVerify.SourceLaws
import WrelaVerify.FloorPayment
import WrelaVerify.StagedLedger
import WrelaVerify.PrivateHistory
import WrelaVerify.ActuatorEgress
import WrelaVerify.OnlineGain
import WrelaVerify.MindStability
import WrelaVerify.GodelUniverse
import WrelaVerify.GodelSearch
import WrelaVerify.SubgoalReach
import WrelaSpec.OracleOps
import WrelaSpec.SightReport
import WrelaCore.OracleOp
import WrelaCore.IndexedFrame
import Lean.Data.Json

namespace WrelaSpec
open Lean (Json toJson)
open WrelaCore (OracleFrame)

private def reply (j : Json) (data : ByteArray := {}) : OracleFrame :=
  (0, j.compress.toUTF8, data)

private def failure (stage : String) : OracleFrame :=
  (1, (Json.mkObj [("ok", toJson false), ("stage", toJson stage)]).compress.toUTF8, {})

private def diagnostic (d : WrelaCore.Diag) (unit : Option (String × Nat) := none) : OracleFrame :=
  let base := (unit.map Prod.snd).getD 0
  let origin := unit.toList.map fun (name,_) => ("source", toJson name)
  (1, (Json.mkObj (origin ++ siteFieldsCli d ++ [("ok", toJson false), ("code", toJson d.code), ("message", toJson d.message),
    ("byteStart", toJson (d.span.byteStart - base)), ("byteEnd", toJson (d.span.byteEnd - base)),
    ("hint", toJson d.hint)])).compress.toUTF8, {})

private def jsonOf (s : String) : Json := (Json.parse s).toOption.getD .null

/-- One immutable, closed source per worker. Link changes replace the key.
    Inspection, compilation and execution share the elaboration and plan.
    Mutable memory stays with the caller. -/
private structure CheckedV2 where
  source : ByteArray
  tp : WrelaLang.TypedDeclProg
  layout : Thunk (Option WrelaLang.SoaLayout)
  raw : Thunk (Option (WrelaLang.TypedDeclProg × WrelaLang.SoaLayout))
  zero : Thunk (Option WrelaCore.Mem)
  init : Thunk (Option WrelaCore.Mem)
  initHash : Thunk Nat
  plan : Thunk (WrelaCore.CheckM WrelaVerify.ExecutionPlan)
  decoded : Thunk (Option WrelaBackends.WasmModV2)
  adjoint : Thunk (WrelaCore.CheckM WrelaVerify.AdjointPlan.Bundle)
  endpoint : Option (WrelaVerify.ReductionRows.Memo tp layout.get)

private def CheckedV2.ofTyped (src : ByteArray) (tp : WrelaLang.TypedDeclProg) : CheckedV2 :=
  let layout := Thunk.mk fun _ => WrelaLang.buildSoaLayout tp
  let plan := Thunk.mk fun _ => do
    let some lay := layout.get | WrelaCore.CheckM.fail "layout" tp.span "Cannot allocate world layout"
    WrelaVerify.ExecutionPlan.build tp lay
  let decoded := Thunk.mk fun _ => do
    let c ← plan.get.toOption
    WrelaBackends.decodeAuditWasmV2 (WrelaBackends.encodeWasmV2 c.wasm)
  -- The three transient segments resume as all zeros on every request.
  -- Share the immutable initial buffers across prefixes. Updating any
  -- segment produces a fresh memory, never a change to the template.
  let zero := Thunk.mk fun _ => layout.get.map (fun lay =>
    WrelaLang.zeroMemForLayout lay.memLayout)
  let init := Thunk.mk fun _ => layout.get.map (fun lay =>
    WrelaLang.initDeclMem tp lay)
  let initHash := Thunk.mk fun _ =>
    (init.get.map (fun m => (WrelaCore.stateHash m).toNat)).getD 0
  ⟨src, tp, layout, Thunk.mk (fun _ => WrelaVerify.ExecutionPlan.rawProgram src), zero, init, initHash, plan, decoded,
    (Thunk.mk fun _ => plan.get.bind WrelaVerify.AdjointPlan.build), none⟩

private def prepareV2 (src : ByteArray) : WrelaCore.CheckM CheckedV2 := do
  let tp ← WrelaVerify.ExecutionPlan.checkSource src
  if let some (code, err) := WrelaVerify.MindStability.checkDeclProgMindStabilityDiag tp.raw then
    WrelaCore.CheckM.fail code tp.span err
  return CheckedV2.ofTyped src tp

private def laneBlock (b : WrelaIR.LaneBlock) : Json :=
  let (kernel,k,scope) := match b.op with
    | .parTopK _ k src _ => ("parTopK",k,src.blanket)
    | .parLinearOp .fwht _ src _ => ("parLinearOp.fwht",8,src.blanket)
    | _ => ("invalid",0,WrelaLang.BlanketScope.world)
  let owner : Option String := match scope with
    | .agent name => some name
    | .world => none
  Json.mkObj [("kernel",toJson kernel), ("owner",toJson owner), ("k",toJson k),
    ("path",toJson b.path), ("start",toJson b.start), ("count",toJson b.count),
    ("inputs",toJson b.inputs), ("outputs",toJson b.outputs)]

private def planDetails (c : WrelaVerify.ExecutionPlan) (stage : String) :
    List (String × Json) :=
  let regular := stage != "sram" && stage != "wasm-scalar"
  let wasmProof := if regular then
      match c.route with
      | .constantShears => some ``WrelaVerify.decodedWasm_commitTrace
      | .orderedColumns => some ``WrelaVerify.ExecutionPlan.ordered_wasm
      | .wordRegions => none
    else none
  let wgslProof := if regular then
      match c.route with
      | .constantShears => some ``WrelaVerify.ExecutionPlan.literal_execution
      | .orderedColumns => some ``WrelaVerify.ExecutionPlan.ordered_execution
      | .wordRegions => none
    else none
  let route := match c.route with
    | .constantShears => "constant"
    | .orderedColumns => "orderedColumns"
    | .wordRegions => "wordRegions"
  let ranked := c.regions.any fun r =>
    r.blocks.any fun b => match b.op with | .parTopK .. => true | _ => false
  let regions := c.regions.map fun r =>
    Json.mkObj [("name", toJson r.name), ("card", toJson r.card), ("period", toJson r.period),
      ("startTick", toJson r.startTick),
      ("byteStart", toJson r.span.byteStart), ("byteEnd", toJson r.span.byteEnd),
      ("laneBlocks", toJson (r.blocks.map laneBlock)),
      ("directedEdges", toJson r.edges), ("axes", toJson r.axes),
      ("wasmGatherScopes", toJson (r.gatherScopes.map fun scope =>
        (List.range (r.axes + 1)).map fun i => scope.toList.count i)), ("copyBack", toJson r.copyBack), ("ops", toJson r.ops.length), ("reused", toJson (r.requested - r.ops.length)),
      ("serial", toJson r.effect.serial), ("packedPairs", toJson r.effect.pairs),
      ("masked", toJson r.effect.guardReg.isSome),
      ("reads", toJson (r.ops.filterMap fun | .load off | .gather off _ => some off | _ => none)),
      ("writes", toJson (r.writes.map Prod.fst ++ r.effect.stores.map Prod.fst ++
        (r.effect.stream.map (·.2.1)).toList)),
      ("portReads", toJson (r.ops.filterMap fun | .port a _ => some (a.input,a.off) | _ => none)),
      ("portWrites", toJson (r.effect.ports.map fun (a,_,_) => (a.input,a.off)))]
  [("exactLowering", toJson true), ("route", toJson route),
   ("rankIntervalTheorem",if ranked && regular then
      toJson (toString ``WrelaVerify.RankArtifact.decoded) else Json.null),
   ("regions", toJson regions), ("wasmEligible", toJson true), ("wgslEligible", toJson true),
   ("controlDepth", toJson (WrelaVerify.ExecutionPlan.nesting c.wasm.body)), ("loopBudget", toJson c.loopBudget), ("hardwareExecuted", toJson false),
   ("wasmModelProof", toJson wasmProof.isSome), ("wasmTheorem", toJson (wasmProof.map toString)),
   ("wgslExecutionProof", toJson wgslProof.isSome),
   ("wgslTheorem", toJson (wgslProof.map toString)),
   ("wgslScope", if wgslProof.isSome then toJson "decoded integer state words, every commit and grid permutation"
     else Json.null),
   ("dispatchesBeforeFusion", toJson c.beforeFusion), ("dispatches", toJson c.groups.length),
   ("simdLoops", toJson (WrelaVerify.ExecutionPlan.vectorLoops c.wasm))]
private def planInfo (w : CheckedV2) (stage : String := "") : List (String × Json) :=
  match w.plan.get with
  | .error d => [("exactLowering", toJson false), ("route", toJson "typed"),
      ("wasmEligible",if d.code == "E9112" then Json.null else toJson false),
      ("wgslEligible",if d.code == "E9111" then Json.null else toJson false),
      ("wasmModelProof",toJson false),("wgslExecutionProof",toJson false),
      ("hardwareExecuted",toJson false),("blocked", Json.mkObj (loweringDetails d))]
  | .ok c => planDetails c stage

private def blockedVariant (w : CheckedV2) (stage : String) (d : WrelaCore.Diag) : OracleFrame :=
  let block := loweringDetails d
  let info := [("ok",toJson false),("world",toJson w.tp.name),("stage",toJson stage),
    ("checked",toJson true),("artifact",toJson false),("hardwareExecuted",toJson false),
    ("exactLowering",toJson false),("wasmModelProof",toJson false),
    ("wgslExecutionProof",toJson false),("message",toJson d.message),
    ("blocked",Json.mkObj (("variant",toJson stage) :: block))]
  (1,(Json.mkObj (info ++ block)).compress.toUTF8,{})

private def rowJson (rows : List WrelaIR.WordAdjoint.Row) : Json :=
  toJson (rows.map fun (loss,xs) => Json.mkObj [
    ("loss",toJson loss),("gradients",toJson (xs.map toString))])

open WrelaVerify.Floor in
private def settlementInfo (tp : WrelaLang.TypedDeclProg) (lay : WrelaLang.SoaLayout) : Json :=
  let ok := WrelaVerify.Floor.certify tp lay
  let paid := ok && Billing.transfers tp lay
  let reason := if ok then Json.null
    else if !ports tp then toJson "command, force, charge and action require their declared owner and role"
    else if owners tp == 0 then toJson "empty owner domain"
    else if !Tariff.checked tp then toJson "unrecognized command tariff"
    else if !Guard.checked tp then toJson "unrecognized approval predicate"
    else if !WrelaVerify.ReadEffects.stepsReadOnly tp then toJson "step has effects"
    else if !addresses tp lay then toJson "missing, overlapping or invalid owner words"
    else toJson "settlement, schedule or action ownership"
  let paymentReason := if paid then Json.null
    else if !ok then reason
    else if !Rest.checked tp then toJson "unrecognized reserve withdrawal"
    else if !Radiation.checked tp then toJson "unrecognized acoustic transfer"
    else if !Billing.schema tp lay then toJson "missing or overlapping account words"
    else if !Billing.schedule tp lay then toJson "account must immediately follow settlement with three exact transfers"
    else toJson "invalid initial account balances"
  Json.mkObj [
    ("proved",toJson ok), ("owners",toJson (owners tp)), ("reason",reason),
    ("paid",toJson paid), ("paymentReason",paymentReason),
    ("statement",if paid then toJson (toString ``Billing.statement) else Json.null),
    ("ownerLedger",if paid then toJson (toString ``Billing.owner_closed) else Json.null),
    ("payment",if paid then toJson (toString ``Billing.paid_action) else Json.null),
    ("scope",toJson "typed source, each owner at every successor tick from initialization"),
    ("theorem",if ok then toJson (toString ``WrelaVerify.Floor.settled_action) else Json.null),
    ("bound",if ok then toJson (toString ``WrelaVerify.Floor.admissible) else Json.null)]

/-- Observe only public compiler artifacts. This stage has no memory, input
    tape, backend or permission to install a schedule. -/
private def inspectScheduleShadow (w : CheckedV2) (lay : WrelaLang.SoaLayout) : OracleFrame := Id.run do
  let .ok plan := w.plan.get | return failure "schedule-shadow"
  let receipt := fun fields => reply (Json.mkObj ([
    ("ok", toJson true), ("stage", toJson "schedule-shadow"),
    ("deployed", toJson false), ("hardwareExecuted", toJson false),
    ("candidateSpace", toJson "singleAdjacentOrderedDispatchJoin"),
    ("artifactIdentity", toJson "fnv1a64CompilerBytesNotAuthentication"),
    ("objective", toJson "WGSLDispatchesPerStepIncludingTick")
  ] ++ fields))
  unless plan.route == .orderedColumns do
    return receipt [("status", toJson "unsupportedRoute")]
  let tp := w.tp
  let .ok cells := tp.dynamics.mapM (WrelaVerify.Columns.lower tp lay) |
    return failure "schedule-shadow column lowering"
  let .ok base := WrelaBackends.Direct.check plan.program |
    return failure "schedule-shadow incumbent"
  let dispatches := base.passes.length
  let incumbent := WrelaBackends.emitWgslText plan.shader
  unless WrelaVerify.Columns.accepts cells base &&
      base.passes.map (·.groups) == plan.groups &&
      WrelaBackends.emitWgslText base.shader == incumbent do
    return failure "schedule-shadow incumbent binding"
  let identity := [
    ("incumbentDispatches", toJson (dispatches + 1)),
    ("incumbentArtifactHash", toJson ("0x" ++ hexU64 (WrelaCore.stateHashBytes incumbent.toUTF8).toNat))
  ]
  let some proposal := WrelaVerify.ExecutionPlan.shadowOrderedJoins cells base |
    return receipt (identity ++ [
      ("status", toJson (if WrelaVerify.ExecutionPlan.shadowWithinBudget base then "retainIncumbent" else "speculationBound"))
    ])
  let candidate := WrelaBackends.emitWgslText proposal.code.shader
  return receipt (identity ++ [
    ("status", toJson "shadowCandidate"),
    ("candidateDispatches", toJson (proposal.code.passes.length + 1)),
    ("joinedAt", toJson proposal.index),
    ("candidateArtifactHash", toJson ("0x" ++ hexU64 (WrelaCore.stateHashBytes candidate.toUTF8).toNat)),
    ("proof", toJson (toString ``WrelaVerify.ExecutionPlan.ordered_valid_program_execution)),
    ("proofScope", toJson "decoded integer state words at each commit for valid grids and inputs")
  ])

/-- Bound the exploratory replay before emitting an alternative. Expanded
    word visits count nested lexical folds and stencil axes; they are a
    workload envelope, not measured time or a bound on vendor execution. -/
private def shadowWordVisits (cap : Nat) (r : WrelaIR.WordRegion) : Nat := Id.run do
  let mut stack := [min (cap+1) (r.card * r.width ^ r.axes)]
  let mut work := 0
  for op in r.ops do
    if let .carry _ n _ := op then
      stack := min (cap+1) (stack.headD 0 * n) :: stack
    work := work + stack.headD 0
    if work > cap then return cap+1
    if let .finish .. := op then
      stack := stack.drop 1
  return work

/-- Segment names are public. A receipt never includes values or memory digests. -/
private def shadowDivergence (a b : WrelaCore.Mem) : Option String :=
  let segments := [("state",a.state,b.state), ("input",a.input,b.input),
    ("output",a.output,b.output), ("table",a.table,b.table),
    ("eval",a.evalSeg,b.evalSeg), ("scratch",a.scratch,b.scratch)]
  (segments.find? (fun (_, x, y) => x != y)).map (·.1)

#guard
  let m := WrelaCore.defaultMem
  (shadowDivergence m m).isNone &&
    shadowDivergence m {m with scratch := ⟨#[1]⟩} == some "scratch" &&
    shadowDivergence m {m with output := ⟨#[1]⟩} == some "output"

private inductive WasmSizeRefusal where
  | scalarDecode
  | incumbentDecode
  | missingSchedule
  | missingInitialization
  | incumbentReplay (matched : Nat)
  | alternativeReplay (matched : Nat) (segment : String)

/-- Observation only. Both alternatives come from the live typed plan,
    not from candidate source or a caller-supplied cost. Retain the selected
    compiler plan even when the alternative is smaller and passes replay. -/
private def inspectWasmSizeShadow (w : CheckedV2) (lay : WrelaLang.SoaLayout) : OracleFrame := Id.run do
  let prefixSteps : Nat := 4
  let regionCap := 64
  let opCap := 20000
  let visitCap := 2000000
  let memCap := 4 * 1024 * 1024
  let receipt := fun status compared emitted fields => reply (Json.mkObj ([
    ("ok", toJson true), ("stage", toJson "wasm-size-shadow"),
    ("status", toJson (status : String)), ("deployed", toJson false),
    ("executionAuthority", toJson false), ("hardwareExecuted", toJson false),
    ("wasmtimeExecuted", toJson false),
    ("candidateSpace", toJson "selectedWordRegionsVsScalarEmitter"),
    ("objective", toJson "encodedAuditWasmBytes"),
    ("artifactIdentity", toJson "fnv1a64CompilerBytesNotAuthentication"),
    ("alternativeEmissionsAttempted", toJson (emitted : Nat)),
    ("matchedSteps", toJson (compared : Nat)), ("prefixLimit", toJson prefixSteps),
    ("decodedEvaluationsLimit", toJson (2 * prefixSteps)),
    ("initializationScope", toJson "checked source, never running world memory"),
    ("externalInputs", toJson false),
    ("prefixAdmission", if status == "shadowCandidate" then toJson true else
      if status == "retainIncumbentReplayRejected" || status == "retainAlternativeReplayDiverged" then
        toJson false else Json.null),
    ("verificationScope", toJson "criterion: no-input initialized prefix; require both bounded audit interpreters to match all six memory segments and agree with TypedDecl and scheduled ParIR on state, input and output"),
    ("runtimeGainMeasured", toJson false),
    ("regionLimit", toJson regionCap), ("wordOpLimit", toJson opCap),
    ("wordVisitsPerStepLimit", toJson visitCap), ("memoryLayoutBytesLimit", toJson memCap)
  ] ++ fields))
  let .ok plan := w.plan.get | return failure "wasm-size-shadow no accepted plan"
  unless plan.route == .wordRegions do return receipt "unsupportedRoute" 0 0 []
  let l := lay.memLayout
  let regions := plan.regions
  let count := (regions.map (·.ops.length)).sum
  let observed := [
    ("regions", toJson regions.length), ("wordOps", toJson count),
    ("memoryLayoutBytes", toJson l.totalBytes)]
  if regions.length > regionCap || count > opCap || l.totalBytes > memCap then
    return receipt "speculationBound" 0 0 observed
  let visits := (regions.map (shadowWordVisits visitCap)).sum
  let observed := observed ++ [("wordVisitsPerStepCapped", toJson (min (visitCap+1) visits)),
    ("auditLoopBudget", toJson plan.loopBudget)]
  if visits > visitCap then return receipt "speculationBound" 0 0 observed
  let original := WrelaBackends.encodeWasmV2 plan.wasm
  let measured := observed ++ [("incumbentBytes", toJson original.size),
    ("incumbentArtifactHash", toJson ("0x" ++ hexU64 (WrelaCore.stateHashBytes original).toNat))]
  let .ok (alt, rs) := plan.scalarBaseline |
    return receipt "retainScalarEmissionRejected" 0 1 measured
  unless WrelaBackends.WordCode.Interval.verified alt plan.shader rs do
    return receipt "retainScalarAuditRejected" 0 1 measured
  let reduced := WrelaBackends.encodeWasmV2 alt
  let measured := measured ++ [("alternativeBytes", toJson reduced.size)]
  let trial (_ : Unit) : Except WasmSizeRefusal Unit := do
    let some code := WrelaBackends.decodeAuditWasmV2 reduced | throw .scalarDecode
    let some base := WrelaBackends.decodeAuditWasmV2 original | throw .incumbentDecode
    let some schedule := plan.executable? | throw .missingSchedule
    let some init := w.init.get | throw .missingInitialization
    let mut before := init
    for i in [:prefixSteps] do
      let tick := (WrelaLang.tickLens.read before).map BitVec.toNat |>.getD 0
      let expected := (WrelaLang.evalDeclStep w.tp lay before).1
      let .ok par := schedule.step before | throw (.incumbentReplay i)
      let current := WrelaVerify.ExecutionPlan.evalDecoded base l before tick plan.loopBudget
      unless WrelaVerify.ExecutionPlan.sameFrame par expected &&
          WrelaVerify.ExecutionPlan.sameFrame current expected do
        throw (.incumbentReplay i)
      let next := WrelaVerify.ExecutionPlan.evalDecoded code l before tick plan.loopBudget
      if let some seg := shadowDivergence current next then throw (.alternativeReplay i seg)
      before := current
  let measured := measured ++ [
    ("selectionTheorem", toJson (toString ``WrelaVerify.GodelSearch.selectBytes_contract)),
    ("selectionScope", toJson "minimize bytes only over the incumbent and its one trial-admitted alternative; ties keep the incumbent")]
  let selected := WrelaVerify.GodelSearch.selectBytes original reduced trial
  match selected with
  | .retainNoGain => return receipt "retainIncumbent" 0 1 measured
  | .retainRejected .scalarDecode => return receipt "retainScalarAuditRejected" 0 1 measured
  | .retainRejected .incumbentDecode => return failure "wasm-size-shadow incumbent decode"
  | .retainRejected .missingSchedule => return failure "wasm-size-shadow schedule"
  | .retainRejected .missingInitialization => return failure "wasm-size-shadow init"
  | .retainRejected (.incumbentReplay i) =>
    return receipt "retainIncumbentReplayRejected" i 1 measured
  | .retainRejected (.alternativeReplay i seg) =>
    return receipt "retainAlternativeReplayDiverged" i 1
      (measured ++ [("firstDivergentSegment", toJson seg), ("firstDivergentBoundary", toJson (i+1))])
  | .smaller () =>
    let bytes := selected.selected original reduced
    return receipt "shadowCandidate" prefixSteps 1 (measured ++ [
      ("savedBytes", toJson (original.size - bytes.size)),
      ("candidateArtifactHash", toJson ("0x" ++ hexU64 (WrelaCore.stateHashBytes bytes).toNat))])

private def inspectSource (w : CheckedV2) (stage : String) : OracleFrame := Id.run do
  let tp := w.tp
  let info := [("ok", toJson true), ("checked", toJson true), ("world", toJson tp.name)]
  let result := fun (fields : List (String × Json)) => reply (Json.mkObj (info ++ fields))
  if stage == "elab" then
    return result [("steps", toJson tp.steps.length), ("dynamics", toJson tp.dynamics.length),
      ("laws", toJson tp.laws.length), ("probes", toJson tp.probes.length),
      ("topologies", toJson (tp.env.topologies.map (jsonOf ∘ topoEntryJsonCli)))]
  let some lay := w.layout.get | return failure "layout"
  if stage == "schedule-shadow" then return inspectScheduleShadow w lay
  if stage == "wasm-size-shadow" then return inspectWasmSizeShadow w lay
  if stage == "isolation" then
    let k := WrelaVerify.Projection.policySlot tp
    let actuatorHistory := WrelaVerify.Projection.certifyHistory tp lay
    let paidHandoff := WrelaVerify.ActuatorEgress.certifyPaidHandoff tp lay
    let mindOnly := !actuatorHistory && WrelaVerify.Projection.certifyMindHistory tp lay
    let fields := fun (select : WrelaLang.FieldInfo → Bool) =>
      toJson ((tp.env.fields.filter select).map (·.name))
    return result [
      ("policy",toJson (tp.dynamics[k]?.map (·.name))),
      ("slot",toJson k), ("owners",toJson (WrelaVerify.Projection.ownerCount tp lay)),
      ("packetFields", fields WrelaVerify.Projection.packetField),
      ("privatePackets", fields fun f => f.blanket == .mind && f.ty == .leech24),
      ("privateTables", fields fun f => f.blanket == .mind && f.ty == .htable8),
      ("privateWords", fields fun f => f.blanket == .mind && f.ty == .i32),
      ("privateAndIntentFields", fields WrelaVerify.Projection.privateField),
      ("privateHistory",toJson (actuatorHistory || mindOnly)),
      ("privateHistoryScope", if actuatorHistory then toJson "privateStateAndActuatorHistory"
        else if mindOnly then toJson "actuatorlessPrivateRecurrenceHistory"
        else Json.null),
      ("privateHistoryProof", if actuatorHistory then toJson (toString ``WrelaVerify.Projection.certifyHistory_sound)
        else if mindOnly then toJson (toString ``WrelaVerify.Projection.certifyMindHistory_sound)
        else Json.null),
      ("actuatorEgress", Json.mkObj [
        ("fields", toJson (WrelaVerify.ActuatorEgress.listed tp lay)),
        ("proof", toJson (toString ``WrelaVerify.ActuatorEgress.custody_history)),
        ("scope", toJson "sole own-index writer; identical initial owner state and delivered sensor packets"),
        ("paidHandoff", Json.mkObj [
          ("proved",toJson paidHandoff),
          ("proof",if paidHandoff then toJson (toString ``WrelaVerify.ActuatorEgress.paid_handoff)
            else Json.null),
          ("scope",toJson "exact owner policy to settlement to account in one source tick")
        ]),
        ("physicalProducerVerified", toJson false),
        ("executionAuthority", toJson false),
        ("freshness", toJson "staticSourceOnlyNoCommittedActuation")
      ]),
      ("settlement",settlementInfo tp lay),
      ("northlightResidentLedger", by
        let ok := WrelaVerify.StagedLedger.certifyNorthlight tp lay
        exact Json.mkObj [
          ("proved", toJson ok),
          ("posting", if ok then toJson (toString ``WrelaVerify.StagedLedger.one_step) else Json.null),
          ("reachable", if ok then toJson (toString ``WrelaVerify.StagedLedger.reachable) else Json.null),
          ("scope", toJson "same-owner source posting from staged amounts; not production or action authority")
        ]),
      ("physicalDependencies",toJson false)]
  let manifest := WrelaLang.buildCartridgeManifest tp lay
  let pp := match w.plan.get with
    | .ok c => c.program
    | .error _ => WrelaIR.lowerToParIR tp lay
  let hw := stage.startsWith "adjoint:start:"
  if stage.startsWith "ad:" || hw then
    let some ticks := (stage.drop (if hw then "adjoint:start:".length else 3)).toString.toNat? | return failure "Expected an AD horizon"
    let .ok plan := w.plan.get | return failure "Missing direct plan"
    let some ad := WrelaIR.WordAD.check pp plan.regions ticks |
      return diagnostic {
        code := "E9114",span := tp.span,
        message := "Expected reversible lane-local i32 shears and a single sum probe with matching JVP and VJP"}
    let gradients := ad.gradients.map fun (off,v) =>
      let name := (lay.columns.find? fun c => c.seg == .state && c.off == off).map (·.colName)
      (name.getD (toString off), toJson (toString v))
    let mut data := ad.finalState.state
    let mut aux := []
    if hw then
      let .ok b := w.adjoint.get | return failure "integral adjoint"
      let s := b.code.storage
      let some m := WrelaIR.WordAdjoint.start s ad.finalState | return failure "adjoint memory"
      let some rows := WrelaIR.WordAdjoint.expected s ad | return diagnostic {
        code := "E9114",span := tp.span,message := "Gradient outside the centered residue range"}
      let names := s.inputs.map fun off =>
        ((lay.columns.find? fun c => c.seg == .state && c.off == off).map (·.colName)).getD (toString off)
      aux := [("primalBytes",toJson data.size),("expectedRows",rowJson rows),
        ("adjointBytes",toJson s.bytes),("samples",toJson s.samples),("columns",toJson names),
        ("moduli",toJson WrelaIR.Residue.basis),("maskBitsPerSample",toJson b.code.tapeBits),
        ("replicas",toJson WrelaIR.Residue.basis.length),
        ("tapeBytes",toJson (4*s.card)),("auxiliarySegmentsBytes",toJson (WrelaIR.WordAdjoint.memory s).totalBytes)]
      data := data ++ m.state
    return reply (Json.mkObj (info ++ aux ++ [
      ("mode",toJson "offline"), ("ticks",toJson ticks), ("inverseLaneSteps",toJson ad.recovered),
      ("probe",toJson (tp.probes.map (·.name))), ("value",toJson ad.loss.toInt),
      ("gradientSums", Json.mkObj gradients), ("allOnesJvp",toJson (toString ad.tangent)),
      ("nonzero",toJson (ad.gradients.any (·.2 != 0))),
      ("convention",toJson "rational lift, straight-through rounding and wrap, executed branches"),
      ("hardwareExecuted",toJson false)])) data
  match stage with
  | "abi" => return reply (jsonOf manifest.toJson) (WrelaLang.cartridgeManifestCodec.encode manifest)
  | "readout" =>
    let some (rows,code) := WrelaBackends.Readout.checked pp |
      return diagnostic {
        code := "E9116",span := tp.span,
        message := "Readout requires public, same-clock dense i32 affine sums or lane predicates with bounded integer totals"}
    let bs := WrelaBackends.encodeWasmV2 code
    let base := WrelaBackends.Readout.outputBase pp
    let labels := rows.zipIdx.map fun (r,i) => Json.mkObj [
      ("name",toJson r.name), ("expected",toJson r.expected),
      ("offset",toJson (base+8*i)), ("card",toJson r.lanes)]
    return reply (Json.mkObj (info ++ [
      ("stage",toJson stage), ("version",toJson 1), ("rows",toJson labels),
      ("period",toJson ((rows.head?.map (·.period)).getD 0)),
      ("stateBytes",toJson lay.memLayout.stateBytes),
      ("audit",toJson (WrelaBackends.passesBinaryAuditV2 bs)),
      ("roundtrip",toJson (toString ``WrelaBackends.Readout.roundtrip)),
      ("executionProof",toJson false),
      ("artifactHash",toJson (WrelaCore.stateHashBytes bs).toNat),
      ("manifestHash",toJson (WrelaLang.fnv1a64 (jsonOf manifest.toJson).compress.toUTF8.data.toList).toNat),
      ("abiHash",toJson manifest.abiHash.toNat)])) bs
  | "observe" => return result [("observePipes", ((jsonOf manifest.toJson).getObjVal? "observePipes").toOption.getD .null)]
  | "laws" =>
    let base := WrelaIR.lowerToParIR tp lay
    return result [("settlement",settlementInfo tp lay), ("laws", toJson (tp.laws.map fun law =>
      let proved := WrelaVerify.certifyLaw tp lay law
      let inventory := WrelaVerify.Ledger.certify tp lay law.name
      let status := if !proved then "runtime monitor only"
        else if (WrelaVerify.Projection.heldZero? law.expr).isSome then
          "PROVED held agreement, all ticks from initialization"
        else if inventory then
          "PROVED nonnegative integer ledger, all intermediate transfers and all ticks from initialization"
        else "PROVED modular sum, all ticks from initialization"
      Json.mkObj [("name", toJson law.name), ("proved", toJson proved),
        ("integerConservation", toJson inventory),
        ("modularTransferComponent", toJson (WrelaVerify.checkTransferComponent base law)),
        ("status", toJson status)]))]
  | "par" =>
    let raw := pp.stmts.flatMap (referenceKernels 8)
    let selected := w.plan.get.toOption.bind (·.executable?)
    return result (planInfo w ++ [("rawReferenceKernels", toJson raw),
      ("referenceKernels", toJson ((selected.map (·.references)).getD raw)),
      ("passes", toJson (pp.stmts.map (jsonOf ∘ parStmtSummaryJsonCli 8)))])
  | "ssa" =>
    let r := (WrelaIR.lowerParToScalarIR pp).body
    let opt := WrelaIR.optScalarIR r
    return result (planInfo w ++ [("scope", toJson "extracted loops"), ("usedForEmission", toJson false),
      ("bindings", toJson r.bindings.length), ("wellFormed", toJson r.wf),
      ("optimizedBindings", toJson opt.bindings.length), ("optimizedWellFormed", toJson opt.wf),
      ("candidateLoops", toJson (WrelaIR.extractParSimdLoops pp).length)])
  | "wasm" | "wasm-scalar" | "wgsl" | "sram" =>
    let .ok c := w.plan.get | return reply (Json.mkObj (planInfo w ++ [
      ("ok",toJson false),("checked",toJson true),("world",toJson tp.name),
      ("artifact",toJson false),("stage",toJson stage)]))
    let artifactInfo := fun plan =>
      ("artifact", toJson true) :: (info ++ planDetails plan stage ++
      [("manifestHash", toJson (WrelaLang.fnv1a64 (jsonOf manifest.toJson).compress.toUTF8.data.toList).toNat),
       ("abiHash", toJson manifest.abiHash.toNat)])
    let common := artifactInfo c
    if stage == "wasm" || stage == "wasm-scalar" then
      let mut wasm := c.wasm
      let mut common := common
      if stage == "wasm-scalar" then
        match c.scalarBaseline with
        | .error d => return blockedVariant w stage (WrelaIR.Site.enrich tp lay d)
        | .ok (scalar,regions) =>
          wasm := scalar
          common := artifactInfo {c with wasm, regions, route := .wordRegions} ++
            [("baseline",toJson "scalar")]
      let bs := WrelaBackends.encodeWasmV2 wasm
      return reply (Json.mkObj (common ++ [("bytes", toJson bs.size),
        ("artifactHash", toJson (WrelaCore.stateHashBytes bs).toNat),
        ("audit", toJson (WrelaBackends.passesBinaryAuditV2 bs))])) bs
    let mut shader := c.shader
    let mut groups := c.groups.map (fun n => (n, 0))
    let mut operands := Json.null
    if stage == "sram" then
      match WrelaBackends.WordCode.tiled pp c.regions with
      | .error d => return blockedVariant w stage (WrelaIR.Site.enrich tp lay d)
      | .ok (m,passes) =>
        let package ← match WrelaBackends.TileArgs.prepare c.regions m with
          | .error d => return blockedVariant w stage (WrelaIR.Site.enrich tp lay d)
          | .ok b => pure b
        shader := package.code
        if !package.words.isEmpty then
          operands := Json.mkObj [
            ("binding",toJson WrelaBackends.TileArgs.binding.binding),
            ("words",toJson package.words),
            ("bytes",toJson package.bytes.size),
            ("hash",toJson (WrelaCore.stateHashBytes package.bytes).toNat),
            ("theorem",toJson (toString ``WrelaVerify.TileOperands.decoded))]
        groups := passes
    let common := if stage == "sram" then
        common.filter (fun item => item.1 != "dispatches" && item.1 != "dispatchesBeforeFusion") ++
          [("dispatches", toJson groups.length), ("midpointBinding", toJson 4),
           ("tileOperands",operands),
           ("pairedCut", if groups.length > 2 then Json.mkObj [
             ("rows",toJson c.regions.length),
             ("lanes",toJson ((c.regions.head?.map (·.card)).getD 0)),
             ("sharedPass",toJson (c.regions.length-1)),
             ("laneXor",toJson 1)] else Json.null),
           ("pairedRankTheorem", if WrelaVerify.RankArtifact.pairedRanks shader c.regions == some true then
             toJson (toString ``WrelaVerify.RankArtifact.pair_decoded) else Json.null),
           ("enteringBinding", toJson ((shader.storageBindings.find? (·.name == "entering")).map (·.binding)))]
      else common
    let text := WrelaBackends.emitWgslText shader
    let bytes := text.toUTF8
    let passes := groups.map fun (n,shared) =>
      Json.mkObj [("workgroupSize", toJson 256), ("sharedBytes", toJson shared), ("workgroups", toJson n)]
    let tick := Json.mkObj [("workgroupSize", toJson 1), ("sharedBytes", toJson 0), ("workgroups", toJson 1)]
    return reply (Json.mkObj (common ++ [("passes", toJson (passes ++ [tick])),
      ("writesInput", toJson (c.regions.any fun r => !r.effect.ports.isEmpty)),
      ("scratchBinding", if stage != "sram" && c.regions.any (·.axes > 0) then toJson 4 else Json.null),
      ("stepsPerDispatch", toJson (if stage == "sram" then 2 else 1)),
      ("bytes", toJson text.utf8ByteSize),
      ("artifactHash", toJson (WrelaCore.stateHashBytes bytes).toNat),
      ("zeroFloat", toJson (WrelaBackends.wgslTextZeroFloatAudit text))])) bytes
  | _ => return failure "stage"
/-- Single source-bound alternative for the existing read-only Scout.
    The compiler receives no candidate implementation or live frame. -/
private def inspectSelectedReachShadow (w : CheckedV2) : OracleFrame := Id.run do
  let refused := fun (status : String) =>
    (1, (Json.mkObj [("ok",toJson false),("status",toJson status),
      ("shadowVariant",toJson "selectedReachV1"),("executionAuthority",toJson false),
      ("deployed",toJson false)]).compress.toUTF8, {})
  if w.source.size > 2 * 1024 * 1024 then return refused "sourceBound"
  let matchResult := WrelaVerify.SubgoalReach.specializeSource w.tp.raw
  if let .error why := matchResult then return refused why
  let .ok source := matchResult | return refused "unrecognizedSource"
  let .ok v := prepareV2 (WrelaLang.declRenderBytes source.program 0) | return refused "candidateElaborationRejected"
  let some l := w.layout.get | return refused "incumbentLayoutRejected"
  let some lv := v.layout.get | return refused "candidateLayoutRejected"
  let .ok p := w.plan.get | return refused "incumbentPlanRejected"
  let .ok q := v.plan.get | return refused "candidatePlanRejected"
  let bounded := fun (p : WrelaVerify.ExecutionPlan) =>
    p.route == .wordRegions && p.regions.length ≤ 64 &&
      (p.regions.map (·.ops.length)).sum ≤ 20000
  if l.memLayout.totalBytes > 1024 * 1024 || !bounded p || !bounded q then
    return refused "speculationBound"
  let manifest := WrelaLang.cartridgeManifestCodec.encode (WrelaLang.buildCartridgeManifest w.tp l)
  let mv := WrelaLang.cartridgeManifestCodec.encode (WrelaLang.buildCartridgeManifest v.tp lv)
  unless manifest == mv do return refused "changedManifest"
  unless WrelaVerify.Projection.certifyHistory w.tp l && WrelaVerify.Projection.certifyHistory v.tp lv &&
      WrelaVerify.Floor.Billing.transfers w.tp l && WrelaVerify.Floor.Billing.transfers v.tp lv do
    return refused "sourceAdmissionRejected"
  let original := WrelaBackends.encodeWasmV2 p.wasm
  let alternate := WrelaBackends.encodeWasmV2 q.wasm
  if original.size > 2 * 1024 * 1024 then return refused "artifactBound"
  let trial (_ : Unit) : Except String Unit := do
    let some base := w.init.get | throw "missingInitialization"
    let some other := v.init.get | throw "missingInitialization"
    if (shadowDivergence base other).isSome then throw "changedInitialization"
    unless w.decoded.get.isSome && v.decoded.get.isSome do throw "candidateDecodeRejected"
    let some pa := p.executable? | throw "incumbentScheduleRejected"
    let some pb := q.executable? | throw "candidateScheduleRejected"
    unless pa.references.isEmpty && pb.references.isEmpty do throw "referenceScheduleRejected"
    let some zero := w.zero.get | throw "missingInitialization"
    unless base.table == zero.table && base.evalSeg == zero.evalSeg &&
        base.scratch == zero.scratch do throw "unsupportedNativeInitialization"
    unless (WrelaLang.evalLaws w.tp l base).all (·.2) &&
        (WrelaLang.evalLaws v.tp lv other).all (·.2) do throw "initialSourceLawsRejected"
  match WrelaVerify.GodelSearch.selectBytes original alternate trial with
  | .retainNoGain => return refused "notStrictlySmaller"
  | .retainRejected why => return refused why
  | .smaller () =>
    let (code, metadata, artifact) := inspectSource v "wasm"
    let .ok fields := (jsonOf ((String.fromUTF8? metadata).getD "")).getObj? |
      return refused "candidateArtifactRejected"
    if code != 0 || artifact != alternate then return refused "candidateArtifactRejected"
    return reply (Json.mkObj (fields.toList ++ [
      ("shadowVariant",toJson "selectedReachV1"),("executionAuthority",toJson false),("deployed",toJson false),
      ("sourceLaw",toJson (toString ``WrelaVerify.SubgoalReach.selected_exact)),
      ("zeroAncillaryInitializationChecked",toJson true),
      ("requiredColdPreflight",toJson "fuelBoundedWasmtimeSixSegmentsV1"),
      ("decodedColdExecutionChecked",toJson false),
      ("incumbentBytes",toJson original.size),("candidateBytes",toJson alternate.size)
    ])) artifact

/-- Reuse the regular manifest, binary audit, and shader metadata for
    both kernels. No entry point accepts a user-provided schedule. -/
private def inspectAdjoint (w : CheckedV2) (opts : ByteArray) : OracleFrame := Id.run do
  let .ok b := w.adjoint.get | return match w.adjoint.get with
    | .error d => diagnostic d
    | .ok _ => failure "adjoint"
  let header := "adjoint:result\n".toUTF8
  if opts.extract 0 header.size == header then
    let pp := b.source.program
    let m := WrelaLang.initDeclMem pp.prog pp.layout
    let some (tick,rows) := WrelaIR.WordAdjoint.readback b.code m (opts.extract header.size opts.size) |
      return diagnostic {
        code := "E9114",span := w.tp.span,
        message := "Recovered state, tape, replay or gradient residues disagree"}
    return reply (Json.mkObj [("ok",toJson true),("ticks",toJson tick),("rows",rowJson rows)])
  let some stage := String.fromUTF8? opts | return failure "adjoint request"
  if stage.startsWith "adjoint:start:" then return inspectSource w stage
  let [_,part,kind] := stage.splitOn ":" | return failure "adjoint stage"
  unless (part == "terminal" || part == "reverse") &&
      ["abi","wasm","wgsl","wasm-scalar"].contains kind do return failure "adjoint artifact"
  let plan := if part == "terminal" then b.terminal else b.reverse
  if let .error d := plan.get then return diagnostic d
  let pp := b.auxiliary
  return inspectSource {w with
    tp := pp.prog,layout := Thunk.mk fun _ => some pp.layout,
    plan, decoded := Thunk.mk fun _ => none, endpoint := none} kind

private def rescopeProbeExpr (dom : String) : Nat → WrelaLang.TypedExpr → WrelaLang.TypedExpr
  | 0, e => e
  | f + 1, e =>
    let s := WrelaLang.BlanketScope.agent dom
    match e with
    | .lit sp ty clk _ n => .lit sp ty clk s n
    | .boolLit sp clk _ b => .boolLit sp clk s b
    | .strLit sp clk _ str => .strLit sp clk s str
    | .var sp ty clk _ nm => .var sp ty clk s nm
    | .vec3Lit sp ty clk _ x y z =>
        .vec3Lit sp ty clk s (rescopeProbeExpr dom f x) (rescopeProbeExpr dom f y) (rescopeProbeExpr dom f z)
    | .binop sp ty clk _ op a b =>
        .binop sp ty clk s op (rescopeProbeExpr dom f a) (rescopeProbeExpr dom f b)
    | .unop sp ty clk _ op a =>
        .unop sp ty clk s op (rescopeProbeExpr dom f a)
    | .call sp ty clk _ fn args =>
        .call sp ty clk s fn (args.map (rescopeProbeExpr dom f))
    | .indexGet sp ty clk _ base d idx =>
        .indexGet sp ty clk s base d (rescopeProbeExpr dom f idx)
    | .indexGet2 sp ty clk _ base d1 d2 i1 i2 =>
        .indexGet2 sp ty clk s base d1 d2 (rescopeProbeExpr dom f i1) (rescopeProbeExpr dom f i2)
    | .entityField sp ty clk _ ent d idx fld =>
        .entityField sp ty clk s ent d (rescopeProbeExpr dom f idx) fld
    | .entityField2 sp ty clk _ ent d1 d2 i1 i2 fld =>
        .entityField2 sp ty clk s ent d1 d2 (rescopeProbeExpr dom f i1) (rescopeProbeExpr dom f i2) fld
    | .fieldGet sp ty clk _ base fld =>
        .fieldGet sp ty clk s (rescopeProbeExpr dom f base) fld
    | .sliceAll sp ty clk _ ent d fld =>
        .sliceAll sp ty clk s ent d fld
    | .letE sp ty clk _ nm v b =>
        .letE sp ty clk s nm (rescopeProbeExpr dom f v) (rescopeProbeExpr dom f b)
    | .ifE sp ty clk _ c t el =>
        .ifE sp ty clk s (rescopeProbeExpr dom f c) (rescopeProbeExpr dom f t) (rescopeProbeExpr dom f el)
    | .matchE sp ty clk _ sc arms =>
        .matchE sp ty clk s (rescopeProbeExpr dom f sc) (arms.map fun (p, a) => (p, rescopeProbeExpr dom f a))
    | .repeatE sp ty clk _ ms av init body =>
        .repeatE sp ty clk s ms av (rescopeProbeExpr dom f init) (rescopeProbeExpr dom f body)
    | .foldE sp ty clk _ iv d av init body =>
        .foldE sp ty clk s iv d av (rescopeProbeExpr dom f init) (rescopeProbeExpr dom f body)
    | .forExpr sp ty clk _ iv d body =>
        .forExpr sp ty clk s iv d (rescopeProbeExpr dom f body)
    | .soacMap sp ty clk _ iv d body =>
        .soacMap sp ty clk s iv d (rescopeProbeExpr dom f body)
    | .soacReduce sp ty clk _ op init src =>
        .soacReduce sp ty clk s op (rescopeProbeExpr dom f init) (rescopeProbeExpr dom f src)
    | .soacScan sp ty clk _ op init src =>
        .soacScan sp ty clk s op (rescopeProbeExpr dom f init) (rescopeProbeExpr dom f src)
    | .soacScatter sp ty clk _ op dst idx src =>
        .soacScatter sp ty clk s op dst (rescopeProbeExpr dom f idx) (rescopeProbeExpr dom f src)

private def litIntOf? : WrelaLang.TypedExpr → Option Int
  | .lit _ _ _ _ n => some (Int.ofNat n)
  | .unop _ _ _ _ .neg (.lit _ _ _ _ n) => some (-(Int.ofNat n))
  | _ => none

/-- Normalize lowered `ParIR` for `ADMode.agentInternal(agentDom)` without weakening
    any blanket boundary:
    - Only statements ALREADY tagged `.agent _` over `dst.dom == agentDom` normalize
      their binder-name scope `.agent bVar` to `.agent agentDom` (never `.world`!).
    - Recognizes `clamp(f[v], lo, hi)` -> `.reluClamp ("field." ++ f)` and `f[v]` ->
      `.addCol ("field." ++ f)` preserving exact field names so `@world` reads still
      fail `WrelaVerify.adTransformParIR` with `E8001`.
    - Lowers `@1x` `clockGate` to `.always`. -/
private def normalizeAgentParStmt (env : WrelaLang.ElabEnv) (agentDom : String) :
    Nat → WrelaIR.ParStmt → WrelaIR.ParStmt
  | 0, st => st
  | f + 1, st =>
    match st with
    | .clockGate (.clk c) body =>
        let is1x := env.clocks.any fun (cn, r) => cn == c && r == .rate1x
        let body' := body.map (normalizeAgentParStmt env agentDom f)
        if is1x then .clockGate .always body' else .clockGate (.clk c) body'
    | .clockGate .always body =>
        .clockGate .always (body.map (normalizeAgentParStmt env agentDom f))
    | .parShear sk pool dst op rhs =>
        let dst' := match dst.blanket with
          | .agent _ => if dst.dom == agentDom then { dst with blanket := .agent agentDom } else dst
          | .world => dst
        let rhs' := match rhs with
          | .varExpr v e _ =>
              match e with
              | .call _ .i32 _ _ "clamp" [.indexGet _ ty _ _ fld _ (.var _ _ _ _ iv), loE, hiE] =>
                  if iv == v then
                    match litIntOf? loE, litIntOf? hiE with
                    | some lo, some hi => .reluClamp ("field." ++ fld) lo hi ty
                    | _, _ => rhs
                  else rhs
              | .indexGet _ ty _ _ fld _ (.var _ _ _ _ iv) =>
                  if iv == v then .addCol ("field." ++ fld) ty else rhs
              | .lit _ ty _ _ n => .addConst (Int.ofNat n) ty
              | _ => rhs
          | _ => rhs
        .parShear sk pool dst' op rhs'
    | other => other

private def normalizeAgentParProg (pp : WrelaIR.ParProg) (agentDom probeName : String) :
    WrelaIR.ParProg :=
  let stmts' := pp.stmts.map (normalizeAgentParStmt pp.prog.env agentDom 32)
  let probes' := pp.prog.probes.map fun pr =>
    if pr.name == probeName then { pr with expr := rescopeProbeExpr agentDom 64 pr.expr } else pr
  { pp with stmts := stmts', prog := { pp.prog with probes := probes' } }

/-- Certified `ParAD` batched GPU/Wasm sequence trainer compilation under
    `ADMode.agentInternal` (strict compile-time BlanketScope gate rejecting
    any `@world` field access with `E8001`). -/
private def inspectParAD (w : CheckedV2) (opts : ByteArray) : OracleFrame := Id.run do
  let some stage := String.fromUTF8? opts | return failure "parad request"
  let [_, kind, agentDom, probeName, horizonStr] := stage.splitOn ":"
    | return failure "parad stage"
  let some horizon := horizonStr.toNat? | return failure "parad horizon"
  let readCredit := kind == "wasm-delta-read-credit" || kind == "wgsl-delta-read-credit"
  unless (kind == "wgsl" || kind == "wasm" || kind == "wasm-dense-work" || readCredit) && horizon > 0 do
    return failure "parad artifact"
  let some lay := w.layout.get | return failure "layout"
  let ppRaw := WrelaIR.lowerToParIR w.tp lay
  let pp := normalizeAgentParProg ppRaw agentDom probeName
  let adProg ← match WrelaVerify.adTransformParIR pp probeName (.agentInternal agentDom) true horizon with
    | .ok a => a
    | .error d => return diagnostic d
  let steps ← match WrelaBackends.ParADCode.resolveTrainerSteps pp with
    | .ok s => s
    | .error d => return diagnostic d
  let stepNames := [
    steps.bpttForward.name, steps.bpttActiveMask.name,
    steps.huberLossVal.name, steps.huberLossGrad.name,
    steps.bpttAdjoint.name, steps.muonMomentum.name,
    steps.muonNsCombine.name, steps.muonWeightUpdate.name ]
  let common : List (String × Json) := [
    ("ok", toJson true),
    ("stage", toJson stage),
    ("world", toJson w.tp.name),
    ("adMode", toJson "agentInternal"),
    ("agentDomain", toJson agentDom),
    ("probeName", toJson probeName),
    ("horizonTicks", toJson horizon),
    ("reluOpCount", toJson adProg.reluOpCount),
    ("tapeBitsPerStep", toJson adProg.tapeBitsPerStep),
    ("auxMemoryBytes", toJson (WrelaVerify.adAuxMemoryBytes adProg)),
    ("stepFunctions", toJson stepNames) ]
  if readCredit then
    let artifact := if kind == "wgsl-delta-read-credit" then
      (WrelaBackends.ParADCode.compileParADWgslDeltaReadCredit pp).map fun text =>
        (text.toUTF8, WrelaBackends.wgslTextZeroFloatAudit text,
          ["deltanet_episode_read_tape_main", "deltanet_episode_read_pull_main", "deltanet_clip_credit_main"])
      else (WrelaBackends.ParADCode.compileParADWasmDeltaReadCredit pp).map fun bytes =>
        (bytes, true, ["parad_deltanet_episode_read_tape", "parad_deltanet_episode_read_pull", "parad_deltanet_clip_credit"])
    match artifact with
    | .error d => return diagnostic d
    | .ok (bytes, zf, entries) =>
      return reply (Json.mkObj (common ++ [
        ("zeroFloat", toJson zf), ("bytes", toJson bytes.size),
        ("artifactHash", toJson (WrelaCore.stateHashBytes bytes).toNat),
        ("scope", toJson "diagnostic-same-row-delta-query-credit"),
        ("entries", toJson entries)])) bytes
  else if kind == "wgsl" then
    match WrelaBackends.ParADCode.compileParADWgsl pp with
    | .error d => return diagnostic d
    | .ok text =>
        let bytes := text.toUTF8
        let zf := WrelaBackends.wgslTextZeroFloatAudit text
        return reply (Json.mkObj (common ++ [
          ("zeroFloat", toJson zf),
          ("bytes", toJson bytes.size),
          ("artifactHash", toJson (WrelaCore.stateHashBytes bytes).toNat),
          ("entries", toJson ["bptt_fwd_bwd_main", "grad_reduce_main", "muon_ortho_update_main", "e8_requant_main"])])) bytes
  else if kind == "wasm-dense-work" then
    match WrelaBackends.ParADCode.compileParADWasmDenseWork pp with
    | .error d => return diagnostic d
    | .ok bytes =>
        return reply (Json.mkObj (common ++ [
          ("zeroFloat", toJson true),
          ("bytes", toJson bytes.size),
          ("artifactHash", toJson (WrelaCore.stateHashBytes bytes).toNat),
          ("scope", toJson "diagnostic-logical-dense-forward-visits"),
          ("entries", toJson ["parad_probe_dense_q12_work", "parad_probe_dense_q12_work_cap"])])) bytes
  else
    match WrelaBackends.ParADCode.compileParADWasm pp with
    | .error d => return diagnostic d
    | .ok bytes =>
        return reply (Json.mkObj (common ++ [
          ("zeroFloat", toJson true),
          ("bytes", toJson bytes.size),
          ("artifactHash", toJson (WrelaCore.stateHashBytes bytes).toNat),
          ("entries", toJson ["parad_bptt_fwd_bwd", "parad_grad_reduce", "parad_muon_ortho_update", "parad_e8_requant", "parad_grow_pages"])])) bytes

private def jsonReply (data : String) (bytes : ByteArray := {}) : OracleFrame :=
  let j := jsonOf data
  if (j.getObjVal? "ok").toOption == some (toJson true) then (0, data.toUTF8, bytes) else (1, data.toUTF8, bytes)

/-- Dual artifacts are transported without text escaping. The first four bytes
    encode the Wasm length and the remaining suffix is UTF-8 WGSL. -/
private def dual (out : String × ByteArray × String) : OracleFrame :=
  let (info, wasm, wgsl) := out
  jsonReply info (WrelaCore.Codec.uint32.encode wasm.size.toUInt32 ++ wasm ++ wgsl.toUTF8)

private def compileFrame (src : ByteArray) (opts : String) : OracleFrame := Id.run do
  let [mode, surface, trace, kernels, entry, target, kernel] := opts.splitOn "\n"
    | return failure "options"
  return dual (OracleOps.runCompileRaw src trace (if mode == "strict" then 1 else 0)
    kernels entry target kernel (if surface == "core" then 1 else 0))

private def evaluateDecl (src : ByteArray) (opts : String) : OracleFrame := Id.run do
  let [state, input, count] := opts.splitOn "\n" | return failure "options"
  let some stBs := hexDecode state | return failure "state"
  let some inBs := hexDecode input | return failure "input"
  let some ticks := parseNat count | return failure "ticks"
  let some toks := declLex src | return failure "decl-lex"
  let some (prog, _) := declParse toks | return failure "decl-parse"
  let some res := lowerDecl prog | return failure "lower-decl"
  let L := res.layout
  let base := withTableLayout L res.core (defaultMemLayout L)
  let stPadded := (stBs ++ List.replicate L.stateBytes 0).take L.stateBytes
  let inPadded := (inBs ++ List.replicate L.inputBytes 0).take L.inputBytes
  let m0 : Mem :=
    { base with
      state := ofBytesList stPadded
      input := ofBytesList inPadded }
  let fuel := Nat.max 16384 (L.stateBytes * 2)
  let rec runTicks (k : Nat) (mD mC mW : Mem) (vD vC vW : Val) :
      Option (Mem × Mem × Mem × Val × Val × Val) :=
    match k with
    | 0 => some (mD, mC, mW, vD, vC, vW)
    | k' + 1 =>
        match evalDeclStep prog mD,
              evalStep res.core "step_world" mC fuel,
              evalWgslStep res.wgsl "step_world" mW fuel with
        | some (mD', vD'), some (mC', _, vC'), some (mW', vW') =>
            runTicks k' mD' mC' mW' (.scalar vD') vC' vW'
        | _, _, _ => none
  let wasmBytes := compileDevLayoutBytes L false res.core
  let wgslText := emitWgslText res.wgsl "step_world"
  match runTicks ticks m0 m0 m0 .voidVal .voidVal .voidVal with
  | none => return failure "eval-ticks"
  | some (mD, mC, mW, vD, vC, vW) =>
      let hD := (stateHash mD).toNat
      let hC := (stateHash mC).toNat
      let hW := (stateHash mW).toNat
      let oD := hexEncode (byteList mD.output)
      let oC := hexEncode (byteList mC.output)
      let oW := hexEncode (byteList mW.output)
      let rD := match vD with | .scalar b => b.toNat | _ => 0
      let rC := match vC with | .scalar b => b.toNat | _ => 0
      let rW := match vW with | .scalar b => b.toNat | _ => 0
      let matchDC := (hD == hC) && (oD == oC) && (rD == rC)
      let matchCW := (hC == hW) && (oC == oW) && (rC == rW)
      return reply (Json.mkObj [("ok", toJson true), ("world", toJson prog.name),
        ("layout", jsonOf (layoutJson L)), ("tableHex", toJson (hexEncode (byteList m0.table))),
        ("wgsl", toJson wgslText), ("wgslZeroFloatAudit", toJson (wgslZeroFloatAudit res.wgsl)),
        ("directLowerable", toJson (progDirectLowerable res.slotMap prog)), ("ticks", toJson ticks),
        ("declStateHash", toJson (hexU64 hD)), ("coreStateHash", toJson (hexU64 hC)),
        ("wgslStateHash", toJson (hexU64 hW)), ("declOutputHex", toJson oD),
        ("coreOutputHex", toJson oC), ("wgslOutputHex", toJson oW), ("declRet", toJson rD),
        ("coreRet", toJson rC), ("wgslRet", toJson rW), ("declMatchesCore", toJson matchDC),
        ("coreMatchesWgsl", toJson matchCW)]) wasmBytes

private structure LawSamples where
  count : Nat := 0
  firstFailure : Option Nat := none

@[noinline] private def rawChecks (typed : Task (Option WrelaCore.Mem))
    (par : Option (WrelaCore.Mem × BitVec 64)) :=
  (typed.get, par)

private def compareRaw (raw : Thunk (Option (WrelaLang.TypedDeclProg × WrelaLang.SoaLayout)))
    (tp : WrelaLang.TypedDeclProg)
    (lay : WrelaLang.SoaLayout) (p : WrelaIR.ParProg) (before : WrelaCore.Mem) :=
  -- Segment allocation rounds up to Wasm pages even for a two-lane
  -- column. Re-elaboration on a second thread only pays for large loops.
  let typed := if lay.columns.any (·.card ≥ 4096) then
      Task.spawn fun _ => WrelaVerify.ExecutionPlan.replayPrepared raw.get before
    else Task.pure (some (WrelaLang.evalDeclStep tp lay before).1)
  rawChecks typed (WrelaIR.evalParIR p before)

/-- Fail a direct comparison with location data only. Ring payloads and
    state bytes can contain private resident state; the compiler's public
    layout names do not make any of the bytes public. -/
private def mismatch (columns : List WrelaLang.SoaColumn) (backend : String) (tick : Nat)
    (got want : WrelaCore.Mem) : OracleFrame := Id.run do
  let report := fun (stage : String) (details : List (String × Json)) =>
    (1, (Json.mkObj ([
      ("ok", toJson false), ("stage", toJson stage), ("backend", toJson backend),
      ("enteringTick", toJson tick)
    ] ++ details)).compress.toUTF8, {})
  for (name,seg) in [("state", WrelaCore.Segment.state), ("input", .input), ("output", .output)] do
    let a := WrelaCore.getSeg got seg
    let b := WrelaCore.getSeg want seg
    if a.size != b.size then
      return report s!"{backend} {name} size mismatch at tick {tick}" [
        ("segment", toJson name), ("actualLength", toJson a.size), ("expectedLength", toJson b.size)]
    if a != b then
      for i in [:a.size] do
        if a[i]! != b[i]! then
          let col := columns.find? (fun c => c.seg == seg && c.off ≤ i && i < c.off + c.bytes)
          let location := if seg == .state && i < 4 then "tickWord"
            else (col.map (·.colName)).getD "headerOrPadding"
          let detail := col.map fun c => (i - c.off) / (c.elemBytes * c.elemMult)
          return report s!"{backend} mismatch at tick {tick}, {name}[{i}] ({location})" [
            ("segment", toJson name), ("byteOffset", toJson i), ("column", toJson location),
            ("lane", toJson detail)]
  return report s!"{backend} mismatch at tick {tick}" []

-- Neither lane nor its metadata changes when the underlying payload changes
-- at the same first mismatching byte. Preserve the rejection and its address.
#guard
  let column : WrelaLang.SoaColumn := ⟨"channel.test", .input, .i32, 4, 1, 2, 0, 8⟩
  let m (b : UInt8) : WrelaCore.Mem := { WrelaCore.defaultMem with input := ⟨#[0,0,0,0,b]⟩ }
  let a := mismatch [column] "AuditWasm" 42 (m 219) (m 47)
  let b := mismatch [column] "AuditWasm" 42 (m 198) (m 132)
  let j := jsonOf ((String.fromUTF8? a.2.1).getD "")
  a.1 == 1 && a.2.2.isEmpty && a.2.1 == b.2.1 &&
    (j.getObjValAs? Bool "ok").toOption == some false &&
    (j.getObjValAs? Nat "enteringTick").toOption == some 42 &&
    (j.getObjValAs? String "segment").toOption == some "input" &&
    (j.getObjValAs? Nat "byteOffset").toOption == some 4 &&
    (j.getObjValAs? String "column").toOption == some "channel.test" &&
    (j.getObjValAs? Nat "lane").toOption == some 1

/-- Sample the committed successor on the clock of the entering state.
    Keep endpoint queries separate from the interval monitor. -/
private def runV2 (w : CheckedV2) (data : ByteArray) (op : WrelaCore.OracleOp) :
    StateM (Option (WrelaVerify.ReductionRows.Memo w.tp w.layout.get)) OracleFrame := do
  let some (ticks, _) := WrelaCore.Codec.uint32.decode data 0 | return failure "ticks"
  let tp := w.tp
  let some ⟨lay,hl⟩ := w.layout.get.attach | return failure "layout"
  let l := lay.memLayout
  let off := 4 + l.stateBytes
  let out := off + l.inputBytes
  if data.size != 4 && data.size != out + l.outputBytes then return failure "size"
  let some base := (if data.size == 4 then w.init.get else w.zero.get) |
    return failure "missing continuation layout"
  let start := if data.size == 4 then base else
    {base with state := data.extract 4 off, input := data.extract off out,
                    output := data.extract out data.size}
  let decoded := if op == .CrossCheckV2 then w.decoded.get else none
  if op == .CrossCheckV2 && decoded.isNone then
    if let .error d := w.plan.get then return diagnostic d
    return failure "Direct artifact failed to decode"
  let par := if op == .CrossCheckV2 || op == .CheckParV2 then
    some (match w.plan.get with
      | .ok c => c.program
      | .error _ => WrelaIR.lowerToParIR tp lay)
    else none
  let types := tp.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  let budget := if op == .CrossCheckV2 then (w.plan.get.toOption.map (·.loopBudget)).getD 0 else 0
  let schedule := if op == .CrossCheckV2 then w.plan.get.toOption.bind (·.executable?) else none
  if op == .CrossCheckV2 && schedule.isNone then return failure "No independent ParIR schedule"
  let undo := op == .CrossCheckV2 && (w.plan.get.toOption.any fun c => c.route != .wordRegions)
  let mut result := start
  let indexedLaws := tp.laws.zipIdx
  let mut samples : List LawSamples := tp.laws.map (fun _ => {})
  for i in [:ticks.toNat] do
    let before := result
    let tick := (WrelaLang.tickLens.read before).map BitVec.toNat |>.getD 0
    match schedule, decoded with
    | some s, some wasm =>
      match WrelaVerify.ExecutionPlan.checkCommit tp lay s wasm budget before with
      | .error (.schedule reason) => return failure s!"Scheduled ParIR failed at tick {tick}, {reason}"
      | .error (.divergence stage actual expected) => return mismatch lay.columns stage tick actual expected
      | .ok next => result := next
    | none, none =>
      if let some pp := par then
        let (typed, actual) := compareRaw w.raw tp lay pp before
        let some expected := typed | return failure "TypedDecl replay failed"
        let some (next, _) := actual | return failure "ParIR failed"
        result := expected
        if !sameFrame next result then return mismatch lay.columns "ParIR" tick next result
      else
        result := (WrelaLang.evalDeclStep tp lay before).1
    | _, _ => return failure "Incomplete direct comparison"
    if !tp.laws.isEmpty then
      samples := List.zipWith (fun stat item =>
        match WrelaVerify.History.sampleLaw tp lay types before tick result item with
        | none => stat
        | some ok =>
          { count := stat.count + 1,
            firstFailure := if ok || stat.firstFailure.isSome then stat.firstFailure else some (i+1) }) samples indexedLaws
  let monitor := Json.mkObj (List.zipWith (fun law stat =>
    (law.name, Json.mkObj [("samples", toJson stat.count), ("firstFailedStep", toJson stat.firstFailure)]))
    tp.laws samples)
  if undo then
    let .ok plan := w.plan.get | return failure "missing direct plan"
    let mut recovered := result
    for _ in [:ticks.toNat] do
      let some prev := plan.rewind recovered | return failure "incomplete inverse"
      recovered := prev
    if !sameFrame recovered start then return failure "rewind mismatch"
  -- Scheduled samples above always run. This endpoint can reuse a
  -- certified answer only after comparing its complete input bytes.
  let memo := WrelaVerify.ReductionRows.endpoint tp lay hl (← get) result
  set (some memo)
  let laws := memo.answers
  let probes := memo.readouts
  let manifest := WrelaLang.buildCartridgeManifest tp lay
  let evidence := match par with
    | none => [("route", toJson "typed")]
    | some pp =>
      let raw := pp.stmts.flatMap (referenceKernels 8)
      planInfo w ++ [("rawReferenceKernels", toJson raw),
        ("referenceKernels", toJson ((schedule.map (·.references)).getD raw)),
        ("scheduledParSteps", toJson (if schedule.isNone then 0 else ticks.toNat)),
        ("verified", toJson (if ticks == 0 then [] else if op == .CrossCheckV2 then ["TypedDecl","ParIR","AuditWasm"]
                             else ["TypedDecl","ParIR"]))]
  return reply (Json.mkObj (evidence ++ [("ok", toJson true), ("abiHash", toJson manifest.abiHash.toNat),
    ("stateHash", toJson (WrelaCore.stateHash result).toNat),
    ("lawMonitor", monitor), ("checkedSteps", toJson ticks.toNat),
    ("rewindChecked", toJson (undo && ticks != 0)),
    ("lawViolation", toJson (samples.any fun st => st.firstFailure.isSome)),
    ("probes", Json.mkObj (probes.map fun (k,v) => (k,jsonOf (declValToJsonCli 32 v)))),
    ("laws", Json.mkObj (laws.map fun (k,v) => (k,toJson v)))]))
    (result.state ++ result.input ++ result.output)

private def linkWorld (src : ByteArray) (deps : String) (explain : Option String := none) : OracleFrame := Id.run do
  let parsed := WrelaLang.parseEntryUnit "<root>" src
  if let .error d := parsed then return diagnostic d
  let .ok (entry, _) := parsed | return failure "parse"
  let .ok inputs := (jsonOf deps).getObj? | return failure "dependencies"
  let root := entry.unit
  let mut units := [entry]
  let mut base := src.size + 1
  let mut origins : List (String × Nat) := []
  for (name, contents) in inputs.toList do
    let .ok text := contents.getStr? | return failure "module"
    let dep := WrelaLang.parseEntryUnit name text.toUTF8 base
    if let .error d := dep then return diagnostic d (some (name,base))
    let .ok (unit, _) := dep | return failure "module"
    units := unit :: units
    origins := (name,base) :: origins
    base := base + text.utf8ByteSize + 1
  let mut missing := #[]
  for unit in units do
    for imp in unit.requests do
      if !inputs.contains imp.path then missing := missing.push imp.path
  if !missing.isEmpty then
    let key := entry.rootTemplate?.toList.map (fun name => ("rootTemplate",toJson name))
    return reply (Json.mkObj (("missing", toJson missing) :: key))
  let configured := units.any (·.explicit)
  if !configured && root.world.isNone then
    if root.modules.isEmpty then return failure "missing world or module"
    if let some (code, err) := root.modules.findSome? WrelaVerify.MindStability.checkModuleDeclMindStabilityDiag then
      return diagnostic { code, span := ⟨0, 0⟩, message := err }
    return reply (Json.mkObj [("modules", toJson (root.modules.map (·.name)))])
  if !configured && explain.isNone && inputs.isEmpty && root.modules.isEmpty then return reply (Json.mkObj [("closed", toJson true)]) src
  let report := fun (d : WrelaCore.Diag) =>
    diagnostic d (origins.find? fun (_,start) => start ≤ d.span.byteStart)
  match WrelaLang.closeEntry root.path units with
  | .error d => return report d
  | .ok p =>
    match WrelaLang.elabDeclProg p with
    | .error d => return report d
    | .ok tp =>
      if let some (code, err) := WrelaVerify.MindStability.checkDeclProgMindStabilityDiag p then
        return report { code, span := tp.span, message := err }
      if let some stage := explain then
        let metadata := (inspectSource (CheckedV2.ofTyped src tp) stage).2.1
        let some json := String.fromUTF8? metadata | return failure "explain"
        let .ok block := (jsonOf json).getObjVal? "blocked" |
          return reply (Json.mkObj [("blocked",Json.null)])
        let .ok start := block.getObjValAs? Nat "byteStart" | return failure "span"
        let .ok stop := block.getObjValAs? Nat "byteEnd" | return failure "span"
        let origin := origins.find? fun (_,offset) => offset ≤ start
        let offset := (origin.map Prod.snd).getD 0
        let fields := origin.toList.map fun (name,_) => ("source",toJson name)
        let result := Json.mkObj (fields ++ [("blocked",block),
          ("byteStart",toJson (start - offset)),("byteEnd",toJson (stop - offset))])
        return reply result
      return reply (Json.mkObj [("closed", toJson true)]) (WrelaLang.declRenderBytes p 0)

private structure PairCache where
  n : Nat
  left : SightReport.Snapshot n
  right : SightReport.Snapshot n

private def snapshotAt (src : ByteArray) (n : Nat) (last : Option PairCache) (left : Bool) :
    Option (SightReport.Snapshot n) := do
  if let some c := last then
    if h : c.n = n then
      let side := if left then c.left else c.right
      if side.source == src then return h ▸ side
  let p ← (prepareV2 src).toOption
  let lay ← p.layout.get
  return SightReport.snapshot src (WrelaIR.lowerToParIR p.tp lay) n

private def sightFrame (src : ByteArray) (name width height : String) (words : List String) :
    StateM (Option PairCache) OracleFrame := do
  let cut :: args := words | return failure "pair length"
  let some n := cut.toNat? | return failure "pair length"
  unless 0 < n && n < src.size do return failure "empty world"
  let history ← match args.drop 9 with
    | [] => pure none
    | [i,n] => do
      let some owner := i.toNat? | return failure "owner"
      let some ticks := n.toNat? | return failure "ticks"
      unless ticks > 0 do return failure "empty history"
      pure (some (owner,ticks))
    | _ => return failure "sight history needs owner and ticks"
  let [some x,some y,some z,some yaw,some pitch,some spacing,some u,some v,some w] :=
      (args.take 9).map String.toInt? | return failure "sight needs camera, gaze, spacing and witness"
  let some a := width.toNat? | return failure "width"
  let some b := height.toNat? | return failure "height"
  unless (spacing == 1 || spacing == 2) && yaw.natAbs ≤ 256 && pitch.natAbs ≤ 256 do
    return failure "expected signed gaze in [-256,256] and spacing 1 or 2"
  let pose := {WrelaLang.Pga16Motor.identity with tx := x,ty := y,tz := z}
  let view : WrelaVerify.Sight.View := ⟨name,pose,a,b,⟨yaw,pitch,spacing⟩,(u,v,w)⟩
  let left := src.extract 0 n
  let right := src.extract n src.size
  let prior ← get
  let count := (history.map Prod.snd).getD 0
  let some p := snapshotAt left count prior true | return failure "first source or layout"
  let some q := snapshotAt right count prior false | return failure "second source or layout"
  set (some (PairCache.mk count p q))
  return reply (SightReport.report view p q (history.map Prod.fst))


private def cameraCeilRoot (n : Nat) : Nat :=
  let r := Nat.sqrt n
  if r*r < n then r+1 else r

-- Last convergent plus its bounded intermediate candidate. Compare actual
-- rational errors, and keep the pitch proper for every nonvertical look.
private def cameraProperFraction (num den cap : Nat) : Nat × Nat := Id.run do
  let mut p := 0
  let mut q := 1
  let mut a := 1
  let mut b := 0
  let mut n := num
  let mut d := den
  for _ in [:64] do
    if d == 0 then break
    let k := n / d
    let next := q + k*b
    if cap < next then break
    let rem := n % d
    n := d
    d := rem
    let newA := p + k*a
    p := a
    q := b
    a := newA
    b := next
  if b == 0 then return (0,1)
  let k := (cap-q)/b
  let u := p+k*a
  let v := q+k*b
  let valid := fun i j => 0 < j && i < j
  let err := fun (i j : Nat) => (Int.ofNat (num*j) - Int.ofNat (den*i)).natAbs
  if valid a b && (!valid u v || err a b * v ≤ err u v * b) then return (a,b)
  if valid u v then return (u,v)
  return (cap-1,cap)

private def cameraForwardNumerator (a b c w : Int) : Int × Int × Int :=
  (2*(a*c+w*b), 2*(b*c-w*a), w*w-a*a-b*b+c*c)

/-- Use exact integer products of a world-Y yaw and a local-X pitch.
    With q=(W*A,B*D,-B*A,W*D), the camera-right Y numerator cancels
    identically; camera-up Y is (W²+B²)(D²-A²). A strictly proper
    pitch keeps it positive off the two explicit vertical poles. -/
private def alcoveLevelRotor (dx dy dz : Int) : Option (Int × Int × Int × Int) := Id.run do
  let h2 := dx*dx + dz*dz
  if h2 == 0 then
    if dy == 0 then return none
    return some (if dy > 0 then -1 else 1, 0, 0, 1)
  -- Preserve the original canonical level words and cardinal tie.
  if dx == 0 && dy == 0 then
    return some (if dz < 0 then (0,1,0,0) else (0,0,0,512))
  let scale := 1048576
  let h := cameraCeilRoot (h2.toNat * scale*scale)
  let len := cameraCeilRoot ((h2+dy*dy).toNat * scale*scale)
  let ax := dx.natAbs * scale
  let z := dz.natAbs * scale
  let (yawB,yawW) := if dz < 0 then (h+z,ax) else (ax,h+z)
  let peak := max yawB yawW
  let pitchNum := dy.natAbs * scale
  let pitchDen := len+h
  let mut best : Option (Int × Nat × (Int × Int × Int × Int)) := none
  let mut seen : List (Nat × Nat) := []
  for i in [:96] do
    let m := i+1
    let rawB := (yawB*m+peak/2)/peak
    let rawW := (yawW*m+peak/2)/peak
    let g := Nat.gcd rawB rawW
    let smallB := rawB / g
    let smallW := rawW / g
    if seen.contains (smallB,smallW) then continue
    seen := (smallB,smallW) :: seen
    let yawErr := (Int.ofNat (yawB*smallW)-Int.ofNat (yawW*smallB)).natAbs
    let yawDen := peak * max smallB smallW
    -- Preserve the heading about world up as well as the center ray.
    if yawErr * 64 > yawDen then continue
    let cap := Nat.sqrt (WrelaBackends.rotorLimit / (2*(smallB*smallB+smallW*smallW)))
    if cap == 0 then continue
    let (ap,wp) := cameraProperFraction pitchNum pitchDen cap
    let B : Int := if dx < 0 then -(Int.ofNat smallB) else Int.ofNat smallB
    let A : Int := if dy > 0 then -(Int.ofNat ap) else Int.ofNat ap
    let W : Int := Int.ofNat smallW
    let D : Int := Int.ofNat wp
    let q := (W*A, B*D, -B*A, W*D)
    let (x,y,z) := cameraForwardNumerator q.1 q.2.1 q.2.2.1 q.2.2.2
    let n := (smallB*smallB+smallW*smallW)*(ap*ap+wp*wp)
    let alignment := ((x*dx+y*dy+z*dz) * (Int.ofNat scale)) / Int.ofNat n
    let yawResidual := yawErr*scale/yawDen
    if best.all (fun (old,tie,_) => old < alignment ||
        (old == alignment && yawResidual < tie)) then
      best := some (alignment,yawResidual,q)
  return best.map fun (_,_,rotor) => rotor

/-- Convert the live host pose, not an arbitrary request camera. The chart
    is the existing Northlight visitor speech chart (Euclidean division).
    Construct a deterministic level camera using world up, with an explicit
    vertical-pole convention and no caller-controlled roll. -/
private def alcoveVisitorCamera (x y z dx dy dz : Int) : Option (List Int) := do
  guard (-20000 ≤ x && x ≤ 28000 && 0 ≤ y && y ≤ 16000 && -12000 ≤ z && z ≤ 32000)
  guard (dx.natAbs ≤ 16384 && dy.natAbs ≤ 16384 && dz.natAbs ≤ 16384)
  let (a,b,c,w) ← alcoveLevelRotor dx dy dz
  let norm := a*a+b*b+c*c+w*w
  let upY := w*w-a*a+b*b-c*c
  guard (0 < norm && norm.toNat ≤ WrelaBackends.rotorLimit && a*b+w*c == 0)
  guard (if dx == 0 && dz == 0 then upY == 0 else 0 < upY)
  let (fx,fy,fz) := cameraForwardNumerator a b c w
  let dot := fx*dx + fy*dy + fz*dz
  let cx := fy*dz-fz*dy
  let cy := fz*dx-fx*dz
  let cz := fx*dy-fy*dx
  -- Exact admission: tangent of center-ray error is at most 1/16.
  guard (0 < dot && 256*(cx*cx+cy*cy+cz*cz) ≤ dot*dot)
  return [x/100+120, y/100, z/100+60, a,b,c,w]

#guard alcoveVisitorCamera (-6199) 2400 (-1) 0 0 16384 == some [58,24,59,0,0,0,512]
#guard alcoveVisitorCamera 0 0 0 0 0 (-16384) == some [120,0,60,0,1,0,0]
#guard alcoveVisitorCamera 0 0 0 0 16384 0 == some [120,0,60,-1,0,0,1]
#guard alcoveVisitorCamera 0 0 0 0 (-16384) 0 == some [120,0,60,1,0,0,1]
#guard (alcoveVisitorCamera 0 0 0 0 0 0).isNone
#guard (alcoveVisitorCamera (-20001) 0 0 0 0 1).isNone
#guard (alcoveVisitorCamera 0 0 0 16385 0 0).isNone

private def leveledAlcoveTest (dx dy dz : Int) : Bool :=
  match alcoveVisitorCamera 0 8000 0 dx dy dz with
  | some [120,80,60,a,b,c,w] =>
    let q := WrelaBackends.eyePose 120 80 60 a b c w
    let (_,rightY,_) := q.rotateDir 256 0 0
    let (_,upY,_) := q.rotateDir 0 4096 0
    rightY == 0 && upY > 0 && q.applyPoint 0 0 (-1024) == (120,80,60)
  | _ => false

private def alcoveCenterRay (dx dy dz : Int) : Option (Int × Int × Int) := do
  let [x,y,z,a,b,c,w] ← alcoveVisitorCamera 0 8000 0 dx dy dz | none
  return (WrelaBackends.eyePose x y z a b c w).rotateDir 0 0 4096

#guard alcoveCenterRay 0 0 16384 == some (0,0,4096)
#guard alcoveCenterRay 0 0 (-16384) == some (0,0,-4096)
#guard alcoveCenterRay 0 16384 0 == some (0,4096,0)
#guard alcoveCenterRay 0 (-16384) 0 == some (0,-4096,0)
#guard alcoveCenterRay 16384 0 0 == some (4096,0,0)
#guard leveledAlcoveTest 0 (-1800) (-16285)
#guard leveledAlcoveTest 1450 (-3016) (-15370)
#guard leveledAlcoveTest (-9352) 4411 (-6042)
#guard leveledAlcoveTest 1 16384 1
#guard leveledAlcoveTest (-1) (-16384) (-2)

open WrelaIR in
private def scanoutFrame (src : ByteArray) (opts : String)
    (cached : Option CheckedV2) : StateM (Option PairCache) (OracleFrame × Option CheckedV2) := do
  let (inputSize,args) := match opts.splitOn "\n" with
    | "snapshot-v1" :: n :: rest => (n.toNat?.getD 0, rest)
    | other => (src.size,other)
  if inputSize == 0 || inputSize > src.size then return (failure "invalid source partition", cached)
  let supplied := src.extract inputSize src.size
  let src := if supplied.isEmpty then src else src.extract 0 inputSize
  let shape :: width :: height :: mode :: camera := args | return (failure "scanout options", cached)
  if mode == "sight" then return (← sightFrame src shape width height camera, cached)
  let still := mode == "wasm-alcove-uniform-still-v2" || mode == "wasm-alcove-still-v2"
  let nativeCamera := mode == "wasm-alcove-uniform-v1" || mode == "wasm-alcove-uniform-still-v2"
  let liveAlcove := mode == "wasm-alcove-v1" || nativeCamera || still
  let (liveWidth,liveHeight) := if still then ("320","180") else ("160","90")
  if liveAlcove && (shape != "northlight_walled" || width != liveWidth ||
      height != liveHeight || supplied.size != 65536) then
    return (failure "invalid live Alcove extent or committed frame", cached)
  if mode == "multipass-wgsl" || mode == "multipass-wgsl-view" ||
      mode == "multipass-wasm" || mode == "multipass-wasm-view" then
    let view := mode == "multipass-wgsl-view" || mode == "multipass-wasm-view"
    let mut pose := WrelaLang.Pga16Motor.identity
    let mut cameraWords : List Int := [0,0,0]
    if view then
      let [some x,some y,some z,some a,some b,some c,some d] := camera.map String.toInt? |
        return (failure "view requires an eye point and a rotor", cached)
      cameraWords := [x,y,z,0,a,b,c,d]
      pose := WrelaBackends.eyePose x y z a b c d
    else if !camera.isEmpty then
      let [some tx,some ty,some tz] := camera.map String.toInt? | return (failure "camera translation", cached)
      cameraWords := [tx,ty,tz]
      pose := {pose with tx,ty,tz}
    let some w := width.toNat? | return (failure "width", cached)
    let some rows := height.toNat? | return (failure "height", cached)
    let h := if view then w else rows
    if w == 0 || w > 8192 || rows == 0 || rows > h || (view && (h - rows) % 2 != 0) then
      return (failure "invalid multipass observation extent", cached)
    let world : WrelaCore.CheckM CheckedV2 := match cached with
      | some cw => if cw.source == src then .ok cw else prepareV2 src
      | none => prepareV2 src
    let wv ← match world with
      | .error d => return (diagnostic d, cached)
      | .ok cw => pure cw
    let nextCache := some wv
    let some lay := wv.layout.get | return (failure "layout", nextCache)
    let pipe := lowerToParIR wv.tp lay
    let stateSize := WrelaBackends.MultiPassFilm.stateBytes pipe shape
    if !supplied.isEmpty && supplied.size != stateSize then return (failure "snapshot length mismatch", nextCache)
    let some initMem := wv.init.get | return (failure "init", nextCache)
    let memory := if supplied.isEmpty then initMem else {initMem with state := supplied}
    let stateDigest := if stateSize == 0 then 0
      else if supplied.isEmpty then wv.initHash.get
      else (WrelaCore.stateHash memory).toNat
    let banks := WrelaBackends.MultiPassFilm.bvhBanks pipe
    let baseInfo := [
      ("shape", toJson shape), ("camera", toJson cameraWords),
      ("multiPass", toJson true), ("denoisePasses", toJson (4 : Nat)),
      ("denoiseStrides", toJson ([1, 2, 4, 8] : List Nat)),
      ("bvhBankCount", toJson banks.length),
      ("filmStateBytes", toJson stateSize),
      ("filmStateOffset", toJson WrelaBackends.MultiPassFilm.wasmDataOffset),
      ("filmStateHash", toJson stateDigest),
      ("authoredFilm", toJson true), ("filmEntry", toJson (shape ++ "_gbuf")),
      ("filmPlanChecked", toJson true),
      ("viewUniform", toJson view), ("filmHeight", toJson h),
      ("eyeLimit", toJson WrelaBackends.eyeLimit), ("rotorLimit", toJson WrelaBackends.rotorLimit),
      ("format", toJson "rgba8"), ("width", toJson w), ("height", toJson rows),
      ("deltaLsb", toJson (0 : Nat)), ("scanoutCert", toJson true)]
    if mode == "multipass-wgsl" || mode == "multipass-wgsl-view" then
      match WrelaBackends.MultiPassFilm.compileWgsl pipe shape pose w h rows view with
      | .error d => return (diagnostic d, nextCache)
      | .ok (wgslSrc, fnCount, usesExtBvh, usesExtTex) =>
        let bytes := wgslSrc.toUTF8
        return (reply (Json.mkObj ([
          ("artifactHash", toJson (WrelaCore.stateHashBytes bytes).toNat),
          ("filmFunctions", toJson fnCount), ("filmModular", toJson true),
          ("usesExtBvh", toJson usesExtBvh), ("usesExtTex", toJson usesExtTex)] ++ baseInfo)) bytes, nextCache)
    else
      let maxBandRows := min rows 128
      match WrelaBackends.MultiPassFilm.compileWasm pipe shape pose w h rows maxBandRows with
      | .error d => return (diagnostic d, nextCache)
      | .ok (wasmBytes, fnCount, pages, usesExtBvh, usesExtTex) =>
        return (reply (Json.mkObj ([
          ("artifactHash", toJson (WrelaCore.stateHashBytes wasmBytes).toNat),
          ("wasmFunctions", toJson fnCount), ("memoryPages", toJson pages),
          ("outRowOffset", toJson WrelaBackends.MultiPassFilm.wasmOutRowOffset),
          ("dataOffset", toJson WrelaBackends.MultiPassFilm.wasmDataOffset),
          ("maxBandRows", toJson maxBandRows),
          ("usesExtBvh", toJson usesExtBvh), ("usesExtTex", toJson usesExtTex)] ++ baseInfo)) wasmBytes, nextCache)
  let view := mode == "wgsl-view" || mode == "reference-view" || mode == "wasm-view" || mode == "rows-view" || liveAlcove
  let streaming := mode == "rows-view" || mode == "rows"
  let strip := if streaming then camera.take 2 else []
  let camera := if streaming then camera.drop 2 else camera
  let mut pose := WrelaLang.Pga16Motor.identity
  let mut cameraWords : List Int := [0,0,0]
  if liveAlcove then
    let [some px,some py,some pz,some dx,some dy,some dz] := camera.map String.toInt? |
      return (failure "live Alcove requires visitor mm and Q14 look", cached)
    let some [x,y,z,a,b,c,d] := alcoveVisitorCamera px py pz dx dy dz |
      return (failure "live visitor pose outside Alcove chart", cached)
    cameraWords := [x,y,z,0,a,b,c,d]
    pose := WrelaBackends.eyePose x y z a b c d
  else if view then
    let [some x,some y,some z,some a,some b,some c,some d] := camera.map String.toInt? |
      return (failure "view requires an eye point and a rotor", cached)
    cameraWords := [x,y,z,0,a,b,c,d]
    pose := WrelaBackends.eyePose x y z a b c d
  else if !camera.isEmpty then
    let [some tx,some ty,some tz] := camera.map String.toInt? | return (failure "camera translation", cached)
    cameraWords := [tx,ty,tz]
    pose := {pose with tx,ty,tz}
  let some w := width.toNat? | return (failure "width", cached)
  let some rows := height.toNat? | return (failure "height", cached)
  let h := if view then w else rows
  let world : WrelaCore.CheckM CheckedV2 := match cached with
    | some cw => if cw.source == src then .ok cw else prepareV2 src
    | none => prepareV2 src
  let wv ← match world with
    | .error d => return (diagnostic d, cached)
    | .ok cw => pure cw
  let tp := wv.tp
  let nextCache := some wv
  let some lay := wv.layout.get | return (failure "layout", nextCache)
  if liveAlcove then
    unless tp.name == "NorthlightLiving" && (lay.findCol "field.wall_present").isSome &&
        (filmStep tp shape).any (·.snapshot) do
      return (failure "no checked live Northlight observer", nextCache)
    let m : WrelaCore.Mem := ⟨supplied, .empty, .empty, .empty, .empty, .empty⟩
    if still then
      let poseFields := ["visitor_pose_x_mm_v1","visitor_pose_y_mm_v1","visitor_pose_z_mm_v1"]
      let visitorFields := poseFields.all fun name =>
        (tp.env.findField name).any (fun f => f.ty == .i32 && f.dom == "Basin" && f.blanket == .world) &&
        (lay.findCol ("field." ++ name)).any (fun c =>
          c.seg == .state && c.elemTy == .i32 && c.card == 1 && c.elemBytes == 4)
      unless visitorFields do return (failure "missing checked committed visitor position", nextCache)
      let actual := poseFields.map fun name =>
        WrelaLang.fromTwosComp .i32 (WrelaLang.readColU32 lay m ("field." ++ name) 0)
      unless (camera.take 3).map String.toInt? == actual.map some do
        return (failure "still pose does not match committed visitor position", nextCache)
    let wall := WrelaLang.readColU32 lay m "field.wall_present" 0 != 0
    let some geometry := WrelaLang.shapeNamed tp (if wall then "northlight_walled" else "northlight_open") |
      return (failure "missing Northlight collision shape", nextCache)
    let (ex,ey,ez) := pose.applyPoint 0 0 (-1024)
    if WrelaLang.evalShapeDecl3D geometry ex ey ez ≤ 0 then
      return (failure "visitor eye is inside solid geometry", nextCache)
  let sensor := mode == "wgsl-wht" || mode == "reference-wht" || mode == "wasm-wht"
  let target := if sensor then ObserveTarget.agentSensorium 0 shape pose w h 8
                else ObserveTarget.humanScanout shape pose w h 8 0
  let cert : ScanoutCert := ⟨w,h,8,observeTileSramBytes 8,0,0,32,1⟩
  let pipe := buildObservePipe (lowerToParIR tp lay) target cert
  let some horizontal := (if view && !liveAlcove then WrelaBackends.authoredViewEyeLimit pipe target
      else some WrelaBackends.eyeLimit) |
    return (diagnostic {
      code := "E9104", span := tp.span,
      message := "Invalid authored horizontal view limit; require a bounded static integer for the film"}, nextCache)
  let needWgsl := mode == "wgsl" || mode == "wgsl-wht" || mode == "wgsl-view"
  let mut filmRegisters := 0
  let mut filmFunctions := 0
  let mut loweredFilm : Option ((Nat × Nat × Nat) × WordRegion.Graph) := none
  let mut modularFilm : Option String := none
  if let some st := filmStep tp shape then
    unless filmSignature st do
      return (diagnostic {
        code := "E9104", span := st.span,
        message := "Expected eleven i32 inputs (origin, rotor, film position, extent), trailing idx witnesses only on @snapshot, and packed i32 RGB"}, nextCache)
    match WrelaBackends.FilmModular.compile pipe st target (if view then some rows else none) with
    | .error d => return (diagnostic d, nextCache)
    | .ok (some (modCode, fnCount)) =>
      modularFilm := some modCode
      filmFunctions := fnCount
    | .ok none =>
      match WrelaBackends.FilmCode.lowerFilm pipe st with
      | .error d => return (diagnostic d, nextCache)
      | .ok pair =>
        filmRegisters := pair.2.ops.length
        if filmRegisters ≥ 65534 then
          return (diagnostic {
            code := "E9101", span := st.span,
            message := s!"Film requires {filmRegisters} registers, exceeding the 65533-register limit"}, nextCache)
        loweredFilm := some pair
  let some shader := WrelaBackends.emitScanoutWithFilm pipe target cert (if view then some rows else none)
      loweredFilm modularFilm needWgsl horizontal |
    return (diagnostic {
      code := "E9101", span := tp.span,
      message := "No exact shader for this shape, camera, arithmetic range or frame size"}, nextCache)
  let authored := (filmStep tp shape).isSome
  let stateSize := AuthoredFilm.stateBytes pipe target
  if !supplied.isEmpty && supplied.size != stateSize then return (failure "snapshot length mismatch", nextCache)
  let some initMem := wv.init.get | return (failure "init", nextCache)
  let memory := if supplied.isEmpty then initMem else
    {initMem with state := supplied}
  let stateDigest := if stateSize == 0 then 0
    else if supplied.isEmpty then wv.initHash.get
    else (WrelaCore.stateHash memory).toNat
  let info := [("shape", toJson shape), ("camera", toJson cameraWords),
    ("filmRegisters", toJson filmRegisters), ("filmFunctions", toJson filmFunctions), ("filmModular", toJson modularFilm.isSome), ("filmStateBytes", toJson stateSize), ("filmStateOffset",toJson (AuthoredFilm.stateOffset pipe target)),
    ("filmStateHash", toJson stateDigest),
    ("authoredFilm", toJson authored), ("filmEntry",toJson (if authored then shape ++ "_pixel" else "")),
    ("filmPlanChecked",toJson (if authored then true else false)),
    ("viewUniform",toJson view), ("filmHeight",toJson h),
    ("eyeLimit",toJson horizontal), ("eyeVerticalLimit",toJson WrelaBackends.eyeLimit),
    ("rotorLimit",toJson WrelaBackends.rotorLimit),
    ("format", toJson (if sensor then "wht8-i32" else "rgba8")),
    ("normBits", toJson 64), ("wgslExecutionProof", toJson false), ("width", toJson w), ("height", toJson rows),
    ("sramBudget", toJson cert.sramBytes), ("deltaLsb", toJson cert.deltaLsb),
    ("losMaxSteps", toJson cert.losMaxSteps), ("scanoutCert", toJson true)]
  if streaming then
    let [some first,some count] := strip.map String.toNat? | return (failure "missing row interval", nextCache)
    if first + count > rows then return (failure "outside displayed rows", nextCache)
    let start := (h-rows)/2 + first
    let some payload := (if authored then
        AuthoredFilm.strip pipe memory target cert start count
      else Observation.Rows.strip pipe target cert start count) |
      return (failure "unverified observation strip or transport size", nextCache)
    return (reply (Json.mkObj ([
      ("start",toJson start), ("first",toJson first), ("count",toJson count),
      ("parIRExecuted",toJson false), ("rowRefinement",toJson true),
      ("artifactHash", toJson (WrelaCore.stateHashBytes payload).toNat)] ++ info)) payload, nextCache)
  if mode == "wasm" || mode == "wasm-wht" || mode == "wasm-view" || liveAlcove then
    let some m := (if nativeCamera && still then WrelaBackends.ObserveWasm.checkedNativeStillCamera
      else if nativeCamera then WrelaBackends.ObserveWasm.checkedNativeCamera
      else WrelaBackends.ObserveWasm.checked) pipe target cert rows |
      return (diagnostic {
        code := "E9103", span := tp.span,
        message := "No exact Wasm observation for this plan or arithmetic range"}, nextCache)
    let bytes := WrelaBackends.encodeWasmV2 m
    return (reply (Json.mkObj ([
      ("artifactHash", toJson (WrelaCore.stateHashBytes bytes).toNat),
      ("memoryPages", toJson m.memPages), ("rowBytes",toJson (4*w)),
      ("wasmLocals", toJson m.locals.length),
      ("entry",toJson m.funcName), ("binaryRoundtrip",toJson true),
      ("wasmExecutionProof",toJson false)] ++ (if nativeCamera then [
        ("nativeCameraOffset",toJson (if still then WrelaBackends.ObserveWasm.nativeStillCameraOffset
          else WrelaBackends.ObserveWasm.nativeCameraOffset)),
        ("nativeCameraWords",toJson ((filmArgs pose w h 0 0).take 7))] else []) ++ info)) bytes, nextCache)
  if needWgsl then
    return (reply (Json.mkObj (("artifactHash", toJson (WrelaLang.fnv1a64 shader.toUTF8.data.toList).toNat) :: info)) shader.toUTF8, nextCache)
  if (mode != "reference" && mode != "reference-wht" && mode != "reference-view") || w * h > 65536 then
    return (failure "reference size or mode", nextCache)
  let compare := if authored then AuthoredFilm.compare else Observation.compare
  let some obs := compare pipe memory target cert |
    return (diagnostic {
      code := "E9102", span := tp.span,
      message := "Observation execution failed or diverged from direct ray evaluation"}, nextCache)
  let start := (h-rows)/2*w*3
  let payload := if view then obs.payload.extract start (start+rows*w*3) else obs.payload
  let payloadHash := (WrelaCore.stateHashBytes payload).toNat
  let rgbHash := if view then payloadHash else obs.rgbHash.toNat
  return (reply (Json.mkObj ([
    ("frameHash", toJson rgbHash), ("uncroppedRgbHash",toJson obs.rgbHash.toNat),
    ("stateHash", toJson obs.stateDigest.toNat),
    ("parIRExecuted", toJson true),
    ("parIRPayloadHash", toJson payloadHash)] ++ info)) payload, nextCache)

private def packetFrame (data : ByteArray) (mode : String) : OracleFrame := Id.run do
  let some n := WrelaIR.PacketLens.rows? data | return failure "incomplete packet rows"
  let info := [("ok",toJson true),("stage",toJson "lens"),("width",toJson 16),("height",toJson n),
    ("format",toJson "rgba8"),("coefficientsHash",toJson (WrelaCore.stateHashBytes data).toNat),
    ("wgslExecutionProof",toJson false),("wasmExecutionProof",toJson false)]
  let result := fun (bytes : ByteArray) (fields : List (String × Json)) =>
    reply (Json.mkObj (("artifactHash",toJson (WrelaCore.stateHashBytes bytes).toNat) :: (fields ++ info))) bytes
  match mode with
  | "reference" =>
    let some rgb := WrelaIR.PacketLens.rgb data | return failure "packet size"
    return result rgb [("frameHash",toJson (WrelaCore.stateHashBytes rgb).toNat)]
  | "wasm" =>
    let some wasm := WrelaBackends.ObserveWasm.packetLens n | return failure "packet Wasm"
    let bytes := WrelaBackends.encodeWasmV2 wasm
    unless WrelaBackends.passesBinaryAuditV2 bytes do return failure "packet Wasm audit"
    return result bytes [("memoryPages",toJson wasm.memPages), ("rowBytes",toJson 64),
      ("inputOffset",toJson 64),("entry",toJson wasm.funcName), ("binaryRoundtrip",toJson true)]
  | "wgsl" => return result WrelaBackends.packetLensShader.toUTF8 [("sharedBytes",toJson 768)]
  | _ => return failure "packet mode"

private def dispatchUncached (op : WrelaCore.OracleOp) (src options : ByteArray) :
    StateM (Option PairCache) OracleFrame := do
  let some opts := String.fromUTF8? options | return failure "utf8"
  match op with
  | .Link => return linkWorld src opts
  | .ExplainV2 =>
    let stage :: deps := opts.splitOn "\n" | return failure "explain"
    unless ["wgsl","wasm","wasm-scalar","sram"].contains stage do return failure "explain"
    return linkWorld src (String.intercalate "\n" deps) (some stage)
  | .PacketLens => return packetFrame src opts
  | .ReplayGain =>
    match WrelaVerify.OnlineGain.replay src with
    | .error msg =>
      return (1,(Json.mkObj [("ok",toJson false),("message",toJson msg)]).compress.toUTF8,{})
    | .ok r =>
      return reply (Json.mkObj [("ok",toJson true),("ticks",toJson r.ticks),
        ("deliveries",toJson r.deliveries),("opticalLoss",toJson r.score),
        ("maxAbsGradientQ8",toJson r.maxGradient),("horizon",toJson 1),
        ("recordHash",toJson (WrelaCore.stateHashBytes src).toNat)])
  | .Scanout => return failure "expected scanout handler"
  | .Compile => return compileFrame src opts
  | .EvaluateDecl => return evaluateDecl src opts
  | .Prove => return jsonReply (OracleOps.runProveLawsJson src)
  | .LowerAdjoint => return dual (OracleOps.runLowerAdjointRaw src opts)
  | .VerifyCert =>
    let law :: rest := opts.splitOn "\n" | return failure "law"
    return jsonReply (OracleOps.runCheckLawCertJson src law (String.intercalate "\n" rest))
  | .CompileEndToEnd =>
    let [strict, par, simd] := opts.toList | return failure "options"
    let bit := fun c => if c == '1' then (1 : UInt8) else 0
    return dual (OracleOps.runCompileEndToEndRaw src (bit strict) (bit par) (bit simd))
  | .EvaluateAudit =>
    let [st, inp, count] := opts.splitOn "\n" | return failure "options"
    let some state := hexDecode st | return failure "state"
    let some input := hexDecode inp | return failure "input"
    let some ticks := count.toNat? | return failure "ticks"
    return jsonReply (OracleOps.runEvalDeclJson src (ofBytesList state) (ofBytesList input) ticks.toUInt32)
  | .RunV2 | .CrossCheckV2 | .CheckParV2 | .Check | .Inspect => return failure "expected cached operation"

private def dispatchCached (request : OracleFrame) (cached : Option CheckedV2) :
    StateM (Option PairCache) (OracleFrame × Option CheckedV2) := do
  let (tag, src, opts) := request
  let some op := WrelaCore.OracleOp.ofTag tag | return (failure "tag", cached)
  if op == .Scanout then
    let some s := String.fromUTF8? opts | return (failure "utf8", cached)
    return ← scanoutFrame src s cached
  unless op.cached do return (← dispatchUncached op src opts, cached)
  let world : WrelaCore.CheckM CheckedV2 := match cached with
    | some w => if w.source == src then .ok w else prepareV2 src
    | none => prepareV2 src
  match world with
  | .error d => return (diagnostic d, cached)
  | .ok w =>
    if op == .RunV2 || op == .CrossCheckV2 || op == .CheckParV2 then
      let (frame,endpoint) := runV2 w opts op w.endpoint
      return (frame, some {w with endpoint})
    if op == .Inspect && opts.extract 0 8 == "adjoint:".toUTF8 then
      return (inspectAdjoint w opts, some w)
    if op == .Inspect && opts.extract 0 6 == "parad:".toUTF8 then
      return (inspectParAD w opts, some w)
    let some stage := String.fromUTF8? opts | return (failure "utf8", some w)
    if op == .Inspect && stage == "wasm-selected-reach-shadow" then
      return (inspectSelectedReachShadow w, some w)
    return (inspectSource w (if op == .Check then "elab" else stage), some w)

def dispatchFrame (request : OracleFrame) : OracleFrame := (dispatchCached request none none).1.1

private def readExactly (input : IO.FS.Stream) (n : Nat) : IO ByteArray := do
  let mut bs := ByteArray.empty
  while bs.size < n do
    let chunk ← input.read (n - bs.size).toUSize
    if chunk.isEmpty then break
    bs := bs ++ chunk
  return bs

def framedWorker : IO UInt32 := do
  let input ← IO.getStdin
  let output ← IO.getStdout
  let mut cached := none
  let mut paired := none
  repeat
    let hdr ← readExactly input 4
    if hdr.isEmpty then return 0
    let some (len, _) := WrelaCore.Codec.uint32.decode hdr 0 | return 2
    if len == 0xffffffff then return 0
    if len.toNat > WrelaCore.frameLimit then return 2
    let bs ← readExactly input len.toNat
    if bs.size != len.toNat then return 2
    let ((resp, next), worlds) := match WrelaCore.decodeOracleFrame bs with
      | some req => dispatchCached req cached paired
      | none => ((failure "frame", cached), paired)
    cached := next
    paired := worlds
    let raw := WrelaCore.oracleFrameCodec.encode resp
    let body := if raw.size ≤ WrelaCore.frameLimit then raw else WrelaCore.oracleFrameCodec.encode (failure "size")
    output.write (WrelaCore.Codec.uint32.encode body.size.toUInt32 ++ body)
    output.flush
  return 0

/-- Phase 45 Option B executable fail-closed `godel_switch` checker over two live `.Wrela`
    sources (`oldSrc`, `newSrc`):
    1. Elaborates BOTH sources through `WrelaVerify.ExecutionPlan.checkSource` (fail-closed on any
       parse/type/blanket/locality error).
    2. Runs `MindStability` diagnostics on both ASTs; only recognized configurations are checked.
    3. Enforces `BlanketScope` non-degradation (`Projection.certifyHistory`: never weakens isolation,
       and if `requireBlanket = true` requires BOTH worlds to certify `BlanketScope`!).
    4. Default: compare final 64-bit state-segment hashes. Exact-prefix mode also requires
       byte equality of every memory segment from initialization through `ticks`.
       Neither mode observes a running world or supplies external inputs.
    5. `GodelUniverse.godelSwitchDecide` compares tag inputs and checks `newMac < oldMac`
       on supplied counts. It does not authenticate a constitution or meter execution. -/
structure GodelSwitchOutcome where
  accepted : Bool
  expectedTag : UInt64
  claimedTag : UInt64
  oldMac : Nat
  newMac : Nat
  ticks : Nat
  oldStabilityOk : Bool
  newStabilityOk : Bool
  oldBlanketOk : Bool
  newBlanketOk : Bool
  oldStateHash : UInt64
  newStateHash : UInt64
  exactPrefixOk : Option Bool := none
  reason : String
  deriving Repr

private def runDeclTicksHash (tp : WrelaLang.TypedDeclProg) (lay : WrelaLang.SoaLayout)
    (ticks : Nat) : UInt64 := Id.run do
  let mut m := WrelaLang.initDeclMem tp lay
  for _ in [:ticks] do
    m := (WrelaLang.evalDeclStep tp lay m).1
  return UInt64.ofBitVec (WrelaCore.stateHash m)

/-- One deterministic trace from source initialization, with no delivered inputs.
    Check all six memory segments at every boundary, including tick zero.
    Replay does not inspect a running world's memory. -/
private def runDeclExactPrefix (old new : WrelaLang.TypedDeclProg)
    (oldLayout newLayout : WrelaLang.SoaLayout) (ticks : Nat) : Option UInt64 := Id.run do
  let mut a := WrelaLang.initDeclMem old oldLayout
  let mut b := WrelaLang.initDeclMem new newLayout
  if a ≠ b then return none
  for _ in [:ticks] do
    a := (WrelaLang.evalDeclStep old oldLayout a).1
    b := (WrelaLang.evalDeclStep new newLayout b).1
    if a ≠ b then return none
  return some (UInt64.ofBitVec (WrelaCore.stateHash a))

private def exactPrefixLimit : Nat := 64

def godelSwitchCheckSources (oldSrc newSrc : ByteArray)
    (expectedTag claimedTag : UInt64) (oldMac newMac ticks : Nat)
    (requireBlanket : Bool := false) (requireExactPrefix : Bool := false) : GodelSwitchOutcome :=
  let fail (reason : String) : GodelSwitchOutcome :=
    { accepted := false, expectedTag, claimedTag, oldMac, newMac, ticks,
      oldStabilityOk := false, newStabilityOk := false,
      oldBlanketOk := false, newBlanketOk := false,
      oldStateHash := 0, newStateHash := 0, reason }
  if requireExactPrefix && (ticks == 0 || ticks > exactPrefixLimit) then
    fail s!"exact prefix requires between 1 and {exactPrefixLimit} ticks"
  else
  match WrelaVerify.ExecutionPlan.checkSource oldSrc, WrelaVerify.ExecutionPlan.checkSource newSrc with
  | .error d, _ => fail s!"old source check failed ({d.code}): {d.message}"
  | _, .error d => fail s!"new source check failed ({d.code}): {d.message}"
  | .ok tpOld, .ok tpNew =>
    match WrelaLang.buildSoaLayout tpOld, WrelaLang.buildSoaLayout tpNew with
    | none, _ => fail "old source SoA layout failed"
    | _, none => fail "new source SoA layout failed"
    | some layOld, some layNew =>
      let oldStabErr := WrelaVerify.MindStability.checkDeclProgMindStability tpOld.raw
      let newStabErr := WrelaVerify.MindStability.checkDeclProgMindStability tpNew.raw
      let oldStabOk := oldStabErr.isNone
      let newStabOk := newStabErr.isNone
      let oldCert := WrelaVerify.Projection.certifyHistory tpOld layOld
      let newCert := WrelaVerify.Projection.certifyHistory tpNew layNew
      let oldBlanketOk := if requireBlanket then oldCert else true
      let newBlanketOk := if requireBlanket then newCert else (!oldCert || newCert)
      let (oldHash, newHash, exactPrefixOk) :=
        if requireExactPrefix then
          match runDeclExactPrefix tpOld tpNew layOld layNew ticks with
          | some h => (h, h, some true)
          | none => (0, 0, some false)
        else (runDeclTicksHash tpOld layOld ticks, runDeclTicksHash tpNew layNew ticks, none)
      let prop : WrelaVerify.GodelUniverse.SelfRewriteProposal :=
        { expectedTag, claimedTag, oldMac, newMac,
          oldStabilityOk := oldStabOk, newStabilityOk := newStabOk,
          oldBlanketOk, newBlanketOk,
          oldStateHash := oldHash, newStateHash := newHash }
      let ok := exactPrefixOk.getD true && WrelaVerify.GodelUniverse.godelSwitchDecide prop
      let reason :=
        if ok then
          if requireExactPrefix then "accepted: exact initialized memory prefix matches and supplied MAC count decreases"
          else "accepted: Tier-A endpoint state hashes match and supplied MAC count decreases"
        else if claimedTag != expectedTag then "rejected: constitution tag inputs differ"
        else if !oldStabOk then s!"rejected: old world failed MindStability ({oldStabErr.getD ""})"
        else if !newStabOk then s!"rejected: new world failed MindStability ({newStabErr.getD ""})"
        else if !oldBlanketOk || !newBlanketOk then "rejected: BlanketScope isolation weakened or uncertified"
        else if exactPrefixOk == some false then "rejected: initialized memory prefix diverges"
        else if oldHash != newHash then s!"rejected: endpoint stateHash divergence ({oldHash.toNat} != {newHash.toNat})"
        else s!"rejected: supplied MAC count did not strictly improve ({newMac} >= {oldMac})"
      { accepted := ok, expectedTag, claimedTag, oldMac, newMac, ticks,
        oldStabilityOk := oldStabOk, newStabilityOk := newStabOk,
        oldBlanketOk, newBlanketOk,
        oldStateHash := oldHash, newStateHash := newHash, exactPrefixOk, reason }

private def parseHexOrDecU64 (s : String) : Option UInt64 :=
  if s.startsWith "0x" || s.startsWith "0X" then
    let digits := (s.drop 2).toString.toList
    if digits.isEmpty then none
    else
      digits.foldlM (fun acc c =>
        let d? : Option Nat :=
          if '0' ≤ c && c ≤ '9' then some (c.toNat - '0'.toNat)
          else if 'a' ≤ c && c ≤ 'f' then some (10 + c.toNat - 'a'.toNat)
          else if 'A' ≤ c && c ≤ 'F' then some (10 + c.toNat - 'A'.toNat)
          else none
        d?.map fun d => acc * 16 + d.toUInt64) 0
  else
    (parseNat s).map UInt64.ofNat

/-- A bounded tag with no modular wraparound. The legacy CLI parser keeps
    its historical input and default behavior outside exact-prefix requests. -/
private def parseExactPrefixTag (s : String) : Option UInt64 := do
  if s.startsWith "0x" || s.startsWith "0X" then
    if s.length ≤ 18 then parseHexOrDecU64 s else none
  else
    if s.length > 20 || !s.toList.all Char.isDigit then none
    else
      let n ← s.toNat?
      if n < UInt64.size then some (UInt64.ofNat n) else none

/-- Phase 45 Option B Tier-C pure-integer Azuma-Hoeffding gear-selection outcome (`#642` §2). -/
structure GodelSwitchTierCOutcome where
  accepted : Bool
  expectedTag : UInt64
  claimedTag : UInt64
  baseLossQ12 : Int
  candLossQ12 : Int
  nSamples : Nat
  rangeQ12 : Nat
  logInvDeltaQ12 : Nat
  baseStabilityOk : Bool
  candStabilityOk : Bool
  baseBlanketOk : Bool
  candBlanketOk : Bool
  reason : String
  deriving Repr

/-- Executable fail-closed Tier-C gear-selection checker (`#642` §2):
    elaborates both sources, runs `MindStability` diagnostics on recognized configurations,
    checks `BlanketScope` non-degradation (or both certificates on request),
    and checks the supplied summary via `GodelUniverse.tierCHoeffdingDecide`. The oracle
    neither runs the trials nor validates the sampling assumptions. -/
def godelSwitchTierCCheckSources (baseSrc candSrc : ByteArray)
    (expectedTag claimedTag : UInt64)
    (baseLossQ12 candLossQ12 : Int) (nSamples rangeQ12 logInvDeltaQ12 : Nat)
    (requireBlanket : Bool := false) : GodelSwitchTierCOutcome :=
  let fail (reason : String) : GodelSwitchTierCOutcome :=
    { accepted := false, expectedTag, claimedTag, baseLossQ12, candLossQ12,
      nSamples, rangeQ12, logInvDeltaQ12,
      baseStabilityOk := false, candStabilityOk := false,
      baseBlanketOk := false, candBlanketOk := false, reason }
  match WrelaVerify.ExecutionPlan.checkSource baseSrc, WrelaVerify.ExecutionPlan.checkSource candSrc with
  | .error d, _ => fail s!"base source check failed ({d.code}): {d.message}"
  | _, .error d => fail s!"cand source check failed ({d.code}): {d.message}"
  | .ok tpBase, .ok tpCand =>
    match WrelaLang.buildSoaLayout tpBase, WrelaLang.buildSoaLayout tpCand with
    | none, _ => fail "base source SoA layout failed"
    | _, none => fail "cand source SoA layout failed"
    | some layBase, some layCand =>
      let baseStabErr := WrelaVerify.MindStability.checkDeclProgMindStabilityDiag tpBase.raw
      let candStabErr := WrelaVerify.MindStability.checkDeclProgMindStabilityDiag tpCand.raw
      let baseStabOk := baseStabErr.isNone
      let candStabOk := candStabErr.isNone
      let baseCert := WrelaVerify.Projection.certifyHistory tpBase layBase
      let candCert := WrelaVerify.Projection.certifyHistory tpCand layCand
      let baseBlanketOk := if requireBlanket then baseCert else true
      let candBlanketOk := if requireBlanket then candCert else (!baseCert || candCert)
      let prop : WrelaVerify.GodelUniverse.TierCGearProposal :=
        { expectedTag, claimedTag,
          baseStabilityOk := baseStabOk, candStabilityOk := candStabOk,
          baseBlanketOk, candBlanketOk,
          nSamples, rangeQ12, logInvDeltaQ12,
          baseLossQ12, candLossQ12 }
      let ok := WrelaVerify.GodelUniverse.tierCHoeffdingDecide prop
      let reason :=
        if ok then "accepted: Tier-C supplied summary satisfies the integer Hoeffding margin"
        else if claimedTag != expectedTag then "rejected: constitution tag inputs differ"
        else if !baseStabOk then
          let (c, m) := baseStabErr.getD ("E9301", "")
          s!"rejected: base gear failed {c} ({m})"
        else if !candStabOk then
          let (c, m) := candStabErr.getD ("E9301", "")
          s!"rejected: candidate gear failed {c} ({m})"
        else if !baseBlanketOk || !candBlanketOk then "rejected: BlanketScope isolation weakened or uncertified"
        else if nSamples == 0 || rangeQ12 == 0 || logInvDeltaQ12 == 0 then "rejected: invalid Tier-C sample/range/confidence parameters"
        else if candLossQ12 ≥ baseLossQ12 || candLossQ12 < 0 then s!"rejected: candidate loss {candLossQ12} did not strictly beat base loss {baseLossQ12}"
        else s!"rejected: Azuma-Hoeffding margin not satisfied (gap={baseLossQ12 - candLossQ12}, n={nSamples}, range={rangeQ12}, logInvDeltaQ12={logInvDeltaQ12})"
      { accepted := ok, expectedTag, claimedTag, baseLossQ12, candLossQ12,
        nSamples, rangeQ12, logInvDeltaQ12,
        baseStabilityOk := baseStabOk, candStabilityOk := candStabOk,
        baseBlanketOk, candBlanketOk, reason }

/-- Strict requests may not silently default malformed or ambiguous flags. -/
private def validExactPrefixArgs (args : List String) (seen : List String := []) : Bool :=
  match args with
  | [] => true
  | flag :: rest =>
    if seen.contains flag then false
    else if flag == "--require-exact-prefix" || flag == "--require-blanket" then
      validExactPrefixArgs rest (flag :: seen)
    else
      match rest with
      | [] => false
      | value :: tail =>
        let ok :=
          if value.isEmpty || value.startsWith "--" then false
          else if flag == "--old" || flag == "--new" then true
          else if flag == "--tag" || flag == "--claimed-tag" then
            (parseExactPrefixTag value).isSome
          else if flag == "--ticks" || flag == "--old-mac" || flag == "--new-mac" then
            (parseNat value).isSome
          else false
        ok && validExactPrefixArgs tail (flag :: seen)

/-- Exact-prefix replay rejects omitted, zero and oversized horizons. -/
private def exactPrefixUsage : String :=
  s!"godel-switch --require-exact-prefix --old F1 --new F2 --old-mac N --new-mac M --ticks 1..{exactPrefixLimit} [--tag HEX] [--claimed-tag HEX] [--require-blanket]"

/-- Upper bound on what a positive decision establishes, independent of the verdict.
    A rejected source can stop before any comparison. The blanket flags report the
    configured policy, not necessarily two independent history certificates. -/
private def godelEvidenceScope (expectedInput claimedInput : Option UInt64) (requireBlanket : Bool)
    (traceCompared : Bool) (details : List (String × Json)) : Json :=
  Json.mkObj ([
    ("deploymentAuthority", toJson false),
    ("traceCompared", toJson traceCompared),
    ("tagCheck", toJson "equalityOnly"),
    ("stabilityCheck", toJson "staticSourceDiagnostics"),
    ("expectedTagSource", toJson (if expectedInput.isSome then "caller" else "canonicalDefault")),
    ("claimedTagSource", toJson (if claimedInput.isSome then "caller" else "expectedTagDefault")),
    ("blanketPolicy", toJson (if requireBlanket then "requireBoth" else "nonDegradation"))
  ] ++ details)

/-- Live CLI entrypoint:
    Tier A: `wrela-oracle godel-switch --old F1 --new F2 --old-mac N --new-mac M [--tag HEX] [--claimed-tag HEX] [--ticks T] [--require-blanket]`
    Exact prefix (Tier A only): additionally use `--require-exact-prefix` and specify `--ticks 1..64`.
    Tier C: `wrela-oracle godel-switch --tier-c --old F1 --new F2 --base-bpb-q12 A --cand-bpb-q12 B --samples N --range-q12 R [--log-inv-delta-q12 L] [--tag HEX] [--claimed-tag HEX] [--require-blanket]` -/
def godelSwitchCmd (args : List String) : IO UInt32 := do
  let canonicalTag := WrelaVerify.GodelUniverse.canonicalConstitution.constitutionTag
  let requireExactPrefix := hasFlag args "--require-exact-prefix"
  let parseTag := if requireExactPrefix then parseExactPrefixTag else parseHexOrDecU64
  let expectedInput := flagVal args "--tag" >>= parseTag
  let claimedInput := flagVal args "--claimed-tag" >>= parseTag
  let expectedTag := expectedInput.getD canonicalTag
  let claimedTag := claimedInput.getD expectedTag
  let requireBlanket := hasFlag args "--require-blanket"
  let scope := godelEvidenceScope expectedInput claimedInput requireBlanket
  if requireExactPrefix && (!validExactPrefixArgs args ||
      !((flagVal args "--ticks" >>= parseNat).any (fun n => 0 < n && n ≤ exactPrefixLimit))) then
    return ← usage exactPrefixUsage
  if hasFlag args "--tier-c" then
    match flagVal args "--old", flagVal args "--new",
          flagVal args "--base-bpb-q12" >>= parseNat,
          flagVal args "--cand-bpb-q12" >>= parseNat,
          flagVal args "--samples" >>= parseNat,
          flagVal args "--range-q12" >>= parseNat with
    | some oldPath, some newPath, some baseBpb, some candBpb, some nSamples, some rangeQ12 =>
      let logInput := flagVal args "--log-inv-delta-q12" >>= parseNat
      let logInvDelta := logInput.getD 18864
      match ← readFileBytes oldPath, ← readFileBytes newPath with
      | some baseSrc, some candSrc =>
        let res := godelSwitchTierCCheckSources baseSrc candSrc expectedTag claimedTag
          (baseBpb : Int) (candBpb : Int) nSamples rangeQ12 logInvDelta requireBlanket
        let j := Json.mkObj [
          ("ok", toJson true),
          ("tier", toJson "C"),
          ("evidenceScope", scope false [
            ("comparison", toJson "integerHoeffdingMargin"),
            ("lossSampleRangeSource", toJson "callerSummary"),
            ("logInvDeltaSource", toJson (if logInput.isSome then "caller" else "default")),
            ("trialsReproduced", toJson false)
          ]),
          ("accepted", toJson res.accepted),
          ("expectedTag", toJson ("0x" ++ hexU64 res.expectedTag.toNat)),
          ("claimedTag", toJson ("0x" ++ hexU64 res.claimedTag.toNat)),
          ("baseLossQ12", toJson res.baseLossQ12),
          ("candLossQ12", toJson res.candLossQ12),
          ("nSamples", toJson res.nSamples),
          ("rangeQ12", toJson res.rangeQ12),
          ("logInvDeltaQ12", toJson res.logInvDeltaQ12),
          ("baseStabilityOk", toJson res.baseStabilityOk),
          ("candStabilityOk", toJson res.candStabilityOk),
          ("baseBlanketOk", toJson res.baseBlanketOk),
          ("candBlanketOk", toJson res.candBlanketOk),
          ("reason", toJson res.reason)
        ]
        IO.println j.compress
        return (if res.accepted then 0 else 2)
      | _, _ =>
        IO.println "{\"ok\":false,\"tier\":\"C\",\"accepted\":false,\"stage\":\"io\"}"
        return 1
    | _, _, _, _, _, _ =>
      usage "godel-switch --tier-c --old F1 --new F2 --base-bpb-q12 A --cand-bpb-q12 B --samples N --range-q12 R [--log-inv-delta-q12 L] [--tag HEX] [--claimed-tag HEX] [--require-blanket]"
  else
    match flagVal args "--old", flagVal args "--new",
          flagVal args "--old-mac" >>= parseNat, flagVal args "--new-mac" >>= parseNat with
    | some oldPath, some newPath, some oldMac, some newMac =>
      let ticks := (flagVal args "--ticks" >>= parseNat).getD 4
      match ← readFileBytes oldPath, ← readFileBytes newPath with
      | some oldSrc, some newSrc =>
        let res := godelSwitchCheckSources oldSrc newSrc expectedTag claimedTag oldMac newMac ticks
          requireBlanket requireExactPrefix
        let comparison :=
          if requireExactPrefix then [
            ("comparison", toJson "exactMemoryPrefix"),
            ("coverage", toJson "initialAndEveryTickAllSegments"),
            ("inputDelivery", toJson "none")
          ] else [("comparison", toJson "endpointStateHash64")]
        let result :=
          if requireExactPrefix then [("exactPrefixOk", toJson res.exactPrefixOk)]
          else [
            ("oldStateHash", toJson ("0x" ++ hexU64 res.oldStateHash.toNat)),
            ("newStateHash", toJson ("0x" ++ hexU64 res.newStateHash.toNat))
          ]
        let j := Json.mkObj ([
          ("ok", toJson true),
          ("tier", toJson "A"),
          ("evidenceScope", scope res.exactPrefixOk.isSome (comparison ++ [
            ("initialState", toJson "sourceInitialization"),
            ("macSource", toJson "caller"),
            ("costMeasured", toJson false)
          ])),
          ("accepted", toJson res.accepted),
          ("expectedTag", toJson ("0x" ++ hexU64 res.expectedTag.toNat)),
          ("claimedTag", toJson ("0x" ++ hexU64 res.claimedTag.toNat)),
          ("oldMac", toJson res.oldMac),
          ("newMac", toJson res.newMac),
          ("ticks", toJson res.ticks),
          ("oldStabilityOk", toJson res.oldStabilityOk),
          ("newStabilityOk", toJson res.newStabilityOk),
          ("oldBlanketOk", toJson res.oldBlanketOk),
          ("newBlanketOk", toJson res.newBlanketOk),
          ("reason", toJson res.reason)
        ] ++ result)
        IO.println j.compress
        return (if res.accepted then 0 else 2)
      | _, _ =>
        IO.println "{\"ok\":false,\"tier\":\"A\",\"accepted\":false,\"stage\":\"io\"}"
        return 1
    | _, _, _, _ =>
      usage (if requireExactPrefix then exactPrefixUsage else
        "godel-switch [--tier-c ...] --old F1 --new F2 --old-mac N --new-mac M [--tag HEX] [--claimed-tag HEX] [--ticks T] [--require-blanket] [--require-exact-prefix]")

end WrelaSpec
