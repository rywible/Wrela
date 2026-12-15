import WrelaIR.WordAD
import WrelaIR.WordEval
import WrelaBackends.Scanout
import WrelaVerify.ExecutionPlan
import WrelaSpec.OracleOps
import WrelaCore.OracleFrame
import Lean.Data.Json

namespace WrelaSpec
open Lean (Json toJson)
open WrelaCore (OracleFrame)

private def reply (j : Json) (data : ByteArray := {}) : OracleFrame :=
  (0, j.compress.toUTF8, data)

private def failure (stage : String) : OracleFrame :=
  (1, (Json.mkObj [("ok", toJson false), ("stage", toJson stage)]).compress.toUTF8, {})

private def diagnostic (d : WrelaCore.Diag) : OracleFrame :=
  (1, (Json.mkObj [("ok", toJson false), ("code", toJson d.code), ("message", toJson d.message),
    ("byteStart", toJson d.span.byteStart), ("byteEnd", toJson d.span.byteEnd),
    ("hint", toJson d.hint)]).compress.toUTF8, {})

private def jsonOf (s : String) : Json := (Json.parse s).toOption.getD .null

/-- One immutable, closed source per worker. Link changes replace the key.
    Inspection, compilation and execution share the elaboration and plan.
    Mutable memory stays with the caller. -/
private structure CheckedV2 where
  source : ByteArray
  tp : WrelaLang.TypedDeclProg
  layout : Thunk (Option WrelaLang.SoaLayout)
  plan : Thunk (WrelaCore.CheckM WrelaVerify.ExecutionPlan)
  decoded : Thunk (Option WrelaBackends.WasmModV2)

private def prepareV2 (src : ByteArray) : WrelaCore.CheckM CheckedV2 := do
  let tp ← WrelaVerify.ExecutionPlan.checkSource src
  let layout := Thunk.mk fun _ => WrelaLang.buildSoaLayout tp
  let plan := Thunk.mk fun _ => do
    let some lay := layout.get | WrelaCore.CheckM.fail "layout" tp.span "Cannot allocate world layout"
    WrelaVerify.ExecutionPlan.build tp lay
  let decoded := Thunk.mk fun _ => do
    let c ← plan.get.toOption
    WrelaBackends.decodeAuditWasmV2 (WrelaBackends.encodeWasmV2 c.wasm)
  return ⟨src, tp, layout, plan, decoded⟩

private def planInfo (w : CheckedV2) : List (String × Json) :=
  match w.plan.get with
  | .error d => [("exactLowering", toJson false), ("route", toJson "typed"),
      ("blocked", Json.mkObj [("code", toJson d.code),
        ("target", toJson (if d.code == "E9111" then "wasm" else if d.code == "E9112" then "wgsl" else "shared")),
        ("reason", toJson d.message), ("byteStart", toJson d.span.byteStart),
        ("byteEnd", toJson d.span.byteEnd)])]
  | .ok c =>
    let proved := c.route == .constantShears
    let route := match c.route with
      | .constantShears => "constant"
      | .orderedColumns => "orderedColumns"
      | .wordRegions => "wordRegions"
    let regions := c.regions.map fun r =>
      Json.mkObj [("name", toJson r.name), ("card", toJson r.card), ("period", toJson r.period),
        ("byteStart", toJson r.span.byteStart), ("byteEnd", toJson r.span.byteEnd),
        ("directedEdges", toJson r.edges), ("axes", toJson r.axes), ("copyBack", toJson r.copyBack), ("ops", toJson r.ops.length), ("reused", toJson (r.requested - r.ops.length)),
        ("serial", toJson r.effect.serial), ("packedPairs", toJson r.effect.pairs),
        ("masked", toJson r.effect.guardReg.isSome),
        ("reads", toJson (r.ops.filterMap fun | .load off | .gather off _ => some off | _ => none)),
        ("writes", toJson (r.writes.map Prod.fst ++ r.effect.stores.map Prod.fst ++
          (r.effect.stream.map (·.2.1)).toList)),
        ("portReads", toJson (r.ops.filterMap fun | .port a _ => some (a.input,a.off) | _ => none)),
        ("portWrites", toJson (r.effect.ports.map fun (a,_,_) => (a.input,a.off)))]
    [("exactLowering", toJson true), ("route", toJson route),
     ("regions", toJson regions), ("wasmEligible", toJson true), ("wgslEligible", toJson true),
     ("controlDepth", toJson (WrelaVerify.ExecutionPlan.nesting c.wasm.body)), ("loopBudget", toJson c.loopBudget), ("hardwareExecuted", toJson false),
     ("wasmModelProof", toJson proved), ("wgslExecutionProof", toJson false),
     ("dispatchesBeforeFusion", toJson c.beforeFusion), ("dispatches", toJson c.groups.length),
     ("simdLoops", toJson (WrelaVerify.ExecutionPlan.vectorLoops c.wasm))]

private def inspectSource (w : CheckedV2) (stage : String) : OracleFrame := Id.run do
  let tp := w.tp
  let info := [("ok", toJson true), ("world", toJson tp.name)]
  let result := fun (fields : List (String × Json)) => reply (Json.mkObj (info ++ fields))
  if stage == "elab" then
    return result [("steps", toJson tp.steps.length), ("dynamics", toJson tp.dynamics.length),
      ("laws", toJson tp.laws.length), ("probes", toJson tp.probes.length),
      ("topologies", toJson (tp.env.topologies.map (jsonOf ∘ topoEntryJsonCli)))]
  let some lay := w.layout.get | return failure "layout"
  let manifest := WrelaLang.buildCartridgeManifest tp lay
  let pp := match w.plan.get with
    | .ok c => c.program
    | .error _ => WrelaIR.lowerToParIR tp lay
  if stage.startsWith "ad:" then
    let some ticks := (stage.drop 3).toString.toNat? | return failure "Expected an AD horizon"
    let .ok plan := w.plan.get | return failure "Missing direct plan"
    let some ad := WrelaIR.WordAD.check pp plan.regions ticks |
      return diagnostic {
        code := "E9114",span := tp.span,
        message := "Expected reversible lane-local i32 shears and a single sum probe with matching JVP and VJP"}
    let gradients := ad.gradients.map fun (off,v) =>
      let name := (lay.columns.find? fun c => c.seg == .state && c.off == off).map (·.colName)
      (name.getD (toString off), toJson (toString v))
    return reply (Json.mkObj (info ++ [
      ("mode",toJson "offline"), ("ticks",toJson ticks), ("inverseLaneSteps",toJson ad.recovered),
      ("probe",toJson (tp.probes.map (·.name))), ("value",toJson ad.loss.toInt),
      ("gradientSums", Json.mkObj gradients), ("allOnesJvp",toJson (toString ad.tangent)),
      ("nonzero",toJson (ad.gradients.any (·.2 != 0))),
      ("convention",toJson "rational lift, straight-through rounding and wrap, executed branches"),
      ("hardwareExecuted",toJson false)])) ad.finalState.state
  match stage with
  | "abi" => return reply (jsonOf manifest.toJson) (WrelaLang.cartridgeManifestCodec.encode manifest)
  | "observe" => return result [("observePipes", ((jsonOf manifest.toJson).getObjVal? "observePipes").toOption.getD .null)]
  | "laws" =>
    let base := WrelaIR.lowerToParIR tp lay
    return result [("laws", toJson (tp.laws.map fun law =>
      let proved := WrelaVerify.proveSumLaw base law
      Json.mkObj [("name", toJson law.name), ("proved", toJson proved),
        ("modularTransferComponent", toJson (WrelaVerify.checkTransferComponent base law)),
        ("status", toJson (if proved then "PROVED modular sum, all ticks from initialization"
                            else "runtime monitor only"))]))]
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
    let .ok c := w.plan.get | return result (planInfo w ++ [("stage", toJson stage)])
    let common := info ++ planInfo w ++
      [("manifestHash", toJson (WrelaLang.fnv1a64 (jsonOf manifest.toJson).compress.toUTF8.data.toList).toNat),
       ("abiHash", toJson manifest.abiHash.toNat)]
    if stage == "wasm" || stage == "wasm-scalar" then
      let mut wasm := c.wasm
      let mut common := common
      if stage == "wasm-scalar" then
        match WrelaBackends.WordCode.wasm pp c.regions false with
        | .error d => return diagnostic d
        | .ok scalar =>
          wasm := scalar
          common := common.filter (fun item => item.1 != "simdLoops" && item.1 != "controlDepth") ++
            [("simdLoops",toJson (WrelaVerify.ExecutionPlan.vectorLoops scalar)),
             ("controlDepth",toJson (WrelaVerify.ExecutionPlan.nesting scalar.body)),("baseline",toJson "scalar")]
      let bs := WrelaBackends.encodeWasmV2 wasm
      return reply (Json.mkObj (common ++ [("bytes", toJson bs.size),
        ("artifactHash", toJson (WrelaLang.fnv1a64 bs.data.toList).toNat),
        ("audit", toJson (WrelaBackends.passesBinaryAuditV2 bs))])) bs
    let mut shader := c.shader
    let mut groups := c.groups
    let mut shared := 0
    if stage == "sram" then
      match WrelaBackends.WordCode.tiled pp c.regions with
      | .error d => return diagnostic d
      | .ok (m,n,b) =>
        shader := m
        groups := [n]
        shared := b
    let common := if stage == "sram" then
        common.filter (fun item => item.1 != "dispatches" && item.1 != "dispatchesBeforeFusion") ++
          [("dispatches", toJson groups.length), ("midpointBinding", toJson 4),
           ("enteringBinding", if shader.storageBindings.any (·.name == "entering") then toJson 5 else Json.null)]
      else common
    let text := WrelaBackends.emitWgslText shader
    let passes := groups.map fun n =>
      Json.mkObj [("workgroupSize", toJson 256), ("sharedBytes", toJson shared), ("workgroups", toJson n)]
    let tick := Json.mkObj [("workgroupSize", toJson 1), ("sharedBytes", toJson 0), ("workgroups", toJson 1)]
    return reply (Json.mkObj (common ++ [("passes", toJson (passes ++ [tick])),
      ("writesInput", toJson (c.regions.any fun r => !r.effect.ports.isEmpty)),
      ("scratchBinding", if stage != "sram" && c.regions.any (·.axes > 0) then toJson 4 else Json.null),
      ("stepsPerDispatch", toJson (if stage == "sram" then 2 else 1)),
      ("bytes", toJson text.utf8ByteSize),
      ("artifactHash", toJson (WrelaLang.fnv1a64 text.toUTF8.data.toList).toNat),
      ("zeroFloat", toJson (WrelaBackends.wgslTextZeroFloatAudit text))])) text.toUTF8
  | _ => return failure "stage"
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

/-- Sample the committed successor on the clock of the entering state.
    Keep endpoint queries separate from the interval monitor. -/
private def mismatch (stage : String) (tick : Nat) (got want : WrelaCore.Mem) : OracleFrame := Id.run do
  for (segment,a,b) in [("state",got.state,want.state), ("input",got.input,want.input), ("output",got.output,want.output)] do
    if a.size != b.size then return failure s!"{stage} {segment} size mismatch at tick {tick}"
    if a != b then
      for i in [:a.size] do
        if a[i]! != b[i]! then return failure s!"{stage} mismatch at tick {tick}, {segment}[{i}] was {a[i]!}, expected {b[i]!}"
  return failure s!"{stage} mismatch at tick {tick}"

private def runV2 (w : CheckedV2) (data : ByteArray) (op : UInt8) : OracleFrame := Id.run do
  let some (ticks, _) := WrelaCore.Codec.uint32.decode data 0 | return failure "ticks"
  let tp := w.tp
  let some lay := w.layout.get | return failure "layout"
  let l := lay.memLayout
  let off := 4 + l.stateBytes
  let out := off + l.inputBytes
  if data.size != 4 && data.size != out + l.outputBytes then return failure "size"
  let start := if data.size == 4 then WrelaLang.initDeclMem tp lay else
    { WrelaLang.zeroMemForLayout l with state := data.extract 4 off, input := data.extract off out, output := data.extract out data.size }
  let decoded := if op == 12 then w.decoded.get else none
  if op == 12 && decoded.isNone then return failure "direct lowering or decode unavailable"
  let par := if op == 12 || op == 14 then
    some (match w.plan.get with
      | .ok c => c.program
      | .error _ => WrelaIR.lowerToParIR tp lay)
    else none
  let types := tp.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  let budget := if op == 12 then (w.plan.get.toOption.map (·.loopBudget)).getD 0 else 0
  let schedule := if op == 12 then w.plan.get.toOption.bind (·.executable?) else none
  if op == 12 && schedule.isNone then return failure "No independent ParIR schedule"
  let undo := op == 12 && (w.plan.get.toOption.any fun c => c.route != .wordRegions)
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
      | .error (.divergence stage actual expected) => return mismatch stage tick actual expected
      | .ok next => result := next
    | none, none =>
      result := (WrelaLang.evalDeclStep tp lay before).1
      if let some pp := par then
        let some (next, _) := WrelaIR.evalParIR pp before | return failure "ParIR failed"
        if !sameFrame next result then return mismatch "ParIR" tick next result
    | _, _ => return failure "Incomplete direct comparison"
    if !tp.laws.isEmpty then
      samples := List.zipWith (fun stat item =>
        if WrelaLang.clockFiresAt tp.env types lay before tick item.1.clk then
          let ok := WrelaLang.evalLawAt tp lay types result item.1 item.2
          { count := stat.count + 1,
            firstFailure := if ok || stat.firstFailure.isSome then stat.firstFailure else some (i+1) }
        else stat) samples indexedLaws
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
  let probes := WrelaLang.evalProbes tp lay result
  let laws := WrelaLang.evalLaws tp lay result
  let manifest := WrelaLang.buildCartridgeManifest tp lay
  let evidence := match par with
    | none => [("route", toJson "typed")]
    | some pp =>
      let raw := pp.stmts.flatMap (referenceKernels 8)
      planInfo w ++ [("rawReferenceKernels", toJson raw),
        ("referenceKernels", toJson ((schedule.map (·.references)).getD raw)),
        ("scheduledParSteps", toJson (if schedule.isNone then 0 else ticks.toNat)),
        ("verified", toJson (if ticks == 0 then [] else if op == 12 then ["TypedDecl","ParIR","AuditWasm"]
                             else ["TypedDecl","ParIR"]))]
  return reply (Json.mkObj (evidence ++ [("ok", toJson true), ("abiHash", toJson manifest.abiHash.toNat),
    ("stateHash", toJson (WrelaCore.stateHash result).toNat),
    ("lawMonitor", monitor), ("checkedSteps", toJson ticks.toNat),
    ("rewindChecked", toJson (undo && ticks != 0)),
    ("lawViolation", toJson (samples.any fun st => st.firstFailure.isSome)),
    ("probes", Json.mkObj (probes.map fun (k,v) => (k,jsonOf (declValToJsonCli 32 v)))),
    ("laws", Json.mkObj (laws.map fun (k,v) => (k,toJson v)))]))
    (result.state ++ result.input ++ result.output)

private def linkWorld (src : ByteArray) (deps : String) : OracleFrame := Id.run do
  let parsed := WrelaLang.declSpanParseUnit "<root>" src
  if let .error d := parsed then return diagnostic d
  let .ok (root, _) := parsed | return failure "parse"
  let .ok inputs := (jsonOf deps).getObj? | return failure "dependencies"
  let mut units := [root]
  for (name, contents) in inputs.toList do
    let .ok text := contents.getStr? | return failure "module"
    let dep := WrelaLang.declSpanParseUnit name text.toUTF8
    if let .error d := dep then return diagnostic d
    let .ok (unit, _) := dep | return failure "module"
    units := unit :: units
  let mut missing := #[]
  for unit in units do
    for imp in unit.allImports do
      if !inputs.contains imp.path then missing := missing.push imp.path
  if !missing.isEmpty then return reply (Json.mkObj [("missing", toJson missing)])
  if root.world.isNone then
    if root.modules.isEmpty then return failure "missing world or module"
    return reply (Json.mkObj [("modules", toJson (root.modules.map (·.name)))])
  if inputs.isEmpty && root.modules.isEmpty then return reply (Json.mkObj [("closed", toJson true)]) src
  match WrelaLang.monomorphizeWorld { entryPath := root.path, units } with
  | .error d => return diagnostic d
  | .ok p =>
    match WrelaLang.elabDeclProg p with
    | .error d => return diagnostic d
    | .ok _ => return reply (Json.mkObj [("closed", toJson true)]) (WrelaLang.declRenderBytes p 0)

open WrelaIR in
private def scanoutFrame (src : ByteArray) (opts : String) : OracleFrame := Id.run do
  let shape :: width :: height :: mode :: camera := opts.splitOn "\n" | return failure "scanout options"
  let mut pose := WrelaLang.Pga16Motor.identity
  unless camera.isEmpty do
    let [x,y,z] := camera.map String.toInt? | return failure "camera translation"
    let (some tx,some ty,some tz) := (x,y,z) | return failure "camera translation"
    pose := {pose with tx,ty,tz}
  let some w := width.toNat? | return failure "width"
  let some h := height.toNat? | return failure "height"
  let .ok (raw, _) := WrelaLang.declSpanParse src | return failure "parse"
  let .ok tp := WrelaLang.elabDeclProg raw | return failure "elab"
  let some lay := WrelaLang.buildSoaLayout tp | return failure "layout"
  let target := ObserveTarget.humanScanout shape pose w h 8 0
  let cert : ScanoutCert := ⟨w,h,8,observeTileSramBytes 8,0,0,32,1⟩
  let pipe := buildObservePipe (lowerToParIR tp lay) target cert
  let some shader := WrelaBackends.emitScanout pipe target cert |
    return diagnostic {
      code := "E9101", span := tp.span,
      message := "No exact shader for this shape, camera, arithmetic range or frame size"}
  let info := [("shape", toJson shape), ("camera", toJson [pose.tx,pose.ty,pose.tz]),
    ("normBits", toJson 64), ("wgslExecutionProof", toJson false), ("width", toJson w), ("height", toJson h),
    ("sramBudget", toJson cert.sramBytes), ("deltaLsb", toJson cert.deltaLsb),
    ("losMaxSteps", toJson cert.losMaxSteps), ("scanoutCert", toJson true)]
  if mode == "wgsl" then
    return reply (Json.mkObj (("artifactHash", toJson (WrelaLang.fnv1a64 shader.toUTF8.data.toList).toNat) :: info)) shader.toUTF8
  if mode != "reference" || w * h > 65536 then return failure "reference size or mode"
  let frame := evalObservePipe pipe WrelaCore.defaultMem target cert
  return reply (Json.mkObj (("frameHash", toJson frame.frameHash.toNat) :: info)) ⟨frame.rgb.toArray⟩

private def dispatchLegacy (request : OracleFrame) : OracleFrame := Id.run do
  let (tag, src, options) := request
  let some opts := String.fromUTF8? options | return failure "utf8"
  match tag.toNat with
  | 11 => return linkWorld src opts
  | 13 => return scanoutFrame src opts
  | 3 => return compileFrame src opts
  | 7 => return evaluateDecl src opts
  | 4 => return jsonReply (OracleOps.runProveLawsJson src)
  | 5 => return dual (OracleOps.runLowerAdjointRaw src opts)
  | 6 =>
    let law :: rest := opts.splitOn "\n" | return failure "law"
    return jsonReply (OracleOps.runCheckLawCertJson src law (String.intercalate "\n" rest))
  | 8 =>
    let [strict, par, simd] := opts.toList | return failure "options"
    let bit := fun c => if c == '1' then (1 : UInt8) else 0
    return dual (OracleOps.runCompileEndToEndRaw src (bit strict) (bit par) (bit simd))
  | 9 =>
    let [st, inp, count] := opts.splitOn "\n" | return failure "options"
    let some state := hexDecode st | return failure "state"
    let some input := hexDecode inp | return failure "input"
    let some ticks := count.toNat? | return failure "ticks"
    return jsonReply (OracleOps.runEvalDeclJson src (ofBytesList state) (ofBytesList input) ticks.toUInt32)
  | _ => return failure "tag"

private def dispatchCached (request : OracleFrame) (cached : Option CheckedV2) :
    OracleFrame × Option CheckedV2 := Id.run do
  let (tag, src, opts) := request
  if !([1, 2, 10, 12, 14] : List UInt8).contains tag then return (dispatchLegacy request, cached)
  let world : WrelaCore.CheckM CheckedV2 := match cached with
    | some w => if w.source == src then .ok w else prepareV2 src
    | none => prepareV2 src
  match world with
  | .error d => return (diagnostic d, cached)
  | .ok w =>
    if tag == 10 || tag == 12 || tag == 14 then return (runV2 w opts tag, some w)
    let some stage := String.fromUTF8? opts | return (failure "utf8", some w)
    return (inspectSource w (if tag == 1 then "elab" else stage), some w)

def dispatchFrame (request : OracleFrame) : OracleFrame := (dispatchCached request none).1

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
  repeat
    let hdr ← readExactly input 4
    if hdr.isEmpty then return 0
    let some (len, _) := WrelaCore.Codec.uint32.decode hdr 0 | return 2
    if len == 0xffffffff then return 0
    if len.toNat > WrelaCore.frameLimit then return 2
    let bs ← readExactly input len.toNat
    if bs.size != len.toNat then return 2
    let (resp, next) := match WrelaCore.decodeOracleFrame bs with
      | some req => dispatchCached req cached
      | none => (failure "frame", cached)
    cached := next
    let raw := WrelaCore.oracleFrameCodec.encode resp
    let body := if raw.size ≤ WrelaCore.frameLimit then raw else WrelaCore.oracleFrameCodec.encode (failure "size")
    output.write (WrelaCore.Codec.uint32.encode body.size.toUInt32 ++ body)
    output.flush
  return 0

end WrelaSpec
