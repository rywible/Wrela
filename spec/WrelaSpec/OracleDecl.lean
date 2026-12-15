import WrelaSpec.OracleCommands

namespace WrelaSpec

/-- Phase 22: declarative `.Wrela 2.0` front-end parser CLI (`parse-decl --source F`). -/
def parseDeclCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | none => usage "parse-decl --source F"
  | some sp => do
      match ← readFileBytes sp with
      | none => do
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          IO.Process.exit 1
      | some bs => do
          match declLex bs with
          | none => do
              IO.println "{\"ok\":false,\"stage\":\"decl-lex\"}"
              IO.Process.exit 1
          | some toks => do
              match declParse toks with
              | none => do
                  IO.println ("{\"ok\":false,\"stage\":\"decl-parse\",\"tokenCount\":" ++ toString toks.length ++ "}")
                  IO.Process.exit 1
              | some (prog, mask) => do
                  let cov := mask &&& declAllGrammarBits
                  let full := cov == declAllGrammarBits
                  IO.println ("{\"ok\":true,\"world\":\"" ++ escapeJson prog.name ++
                    "\",\"items\":" ++ toString prog.items.length ++
                    ",\"tokens\":" ++ toString toks.length ++
                    ",\"covMask\":\"0x" ++ hexU64 cov.toNat ++
                    "\",\"fullCoverage\":" ++ boolStr full ++ "}")
                  return 0

/-- Phase 22: hostile-rendering round-trip & grammar-coverage batch verifier
    (`decl-gen-cov --seed N --count K [--emit-source P]`). -/
def declGenCovCmd (args : List String) : IO UInt32 := do
  let startSeed := (flagVal args "--seed").bind parseNat |>.getD 0
  let count := (flagVal args "--count").bind parseNat |>.getD 1
  match flagVal args "--emit-source" with
  | some outPath => do
      let bs := declRenderBytes (declGenProg startSeed) startSeed
      IO.FS.writeBinFile outPath bs
  | none => pure ()
  match declGenBatchCov startSeed count with
  | none => do
      IO.println "{\"ok\":false,\"stage\":\"decl-gen-roundtrip\"}"
      IO.Process.exit 1
  | some (mask, okCount) => do
      let cov := mask &&& declAllGrammarBits
      let full := cov == declAllGrammarBits
      IO.println ("{\"ok\":" ++ boolStr (okCount == count) ++
        ",\"startSeed\":" ++ toString startSeed ++
        ",\"count\":" ++ toString okCount ++
        ",\"covMask\":\"0x" ++ hexU64 cov.toNat ++
        "\",\"expectedMask\":\"0x" ++ hexU64 declAllGrammarBits.toNat ++
        "\",\"fullCoverage\":" ++ boolStr full ++ "}")
      if okCount == count && full then return 0 else IO.Process.exit 1

/-- Phase 23: declarative `.Wrela 2.0` static type, index-set, clock, shear, flux,
    SOAC, capacity, and locality checker CLI (`check-decl --source F`). -/
def checkDeclCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | none => usage "check-decl --source F"
  | some sp => do
      match ← readFileBytes sp with
      | none => do
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          IO.Process.exit 1
      | some bs => do
          match declLex bs with
          | none => do
              IO.println "{\"ok\":false,\"stage\":\"decl-lex\"}"
              IO.Process.exit 1
          | some toks => do
              match declParse toks with
              | none => do
                  IO.println ("{\"ok\":false,\"stage\":\"decl-parse\",\"tokenCount\":" ++ toString toks.length ++ "}")
                  IO.Process.exit 1
              | some (prog, _) => do
                  let rep := checkDeclProgReport prog
                  IO.println ("{\"ok\":" ++ boolStr rep.ok ++
                    ",\"world\":\"" ++ escapeJson prog.name ++
                    "\",\"envOk\":" ++ boolStr rep.envOk ++
                    ",\"indexBoundsOk\":" ++ boolStr rep.indexBoundsOk ++
                    ",\"stepPurityOk\":" ++ boolStr rep.stepPurityOk ++
                    ",\"clocksOk\":" ++ boolStr rep.clocksOk ++
                    ",\"shearOk\":" ++ boolStr rep.shearOk ++
                    ",\"fluxOk\":" ++ boolStr rep.fluxOk ++
                    ",\"soacOk\":" ++ boolStr rep.soacOk ++
                    ",\"poolChannelOk\":" ++ boolStr rep.poolChannelOk ++
                    ",\"plasticityOk\":" ++ boolStr rep.plasticityOk ++
                    ",\"localityOk\":" ++ boolStr rep.localityOk ++
                    ",\"inferredLocality\":" ++ toString rep.inferredLocality ++
                    ",\"firstFailure\":\"" ++ escapeJson rep.firstFailure ++ "\"}")
                  if rep.ok then return 0 else IO.Process.exit 1

/-- Render `DeclSlotMap` allocated segment byte offsets as JSON so callers never hardcode offsets. -/
def slotMapJson (sm : DeclSlotMap) : String :=
  let fieldsJ := "[" ++ String.intercalate "," (sm.fields.map fun fs =>
    "{\"name\":\"" ++ escapeJson fs.name ++ "\",\"off\":" ++ toString fs.off ++
    ",\"card\":" ++ toString fs.card ++ ",\"bytes\":" ++ toString fs.bytes ++
    ",\"initVal\":" ++ toString fs.initVal ++ "}") ++ "]"
  let entJ := "[" ++ String.intercalate "," (sm.entityFields.map fun efs =>
    "{\"entity\":\"" ++ escapeJson efs.entityName ++ "\",\"field\":\"" ++ escapeJson efs.fieldName ++
    "\",\"off\":" ++ toString efs.off ++ ",\"card\":" ++ toString efs.card ++
    ",\"bytes\":" ++ toString efs.bytes ++ "}") ++ "]"
  let poolsJ := "[" ++ String.intercalate "," (sm.pools.map fun ps =>
    "{\"name\":\"" ++ escapeJson ps.name ++ "\",\"countOff\":" ++ toString ps.countOff ++
    ",\"activeOff\":" ++ toString ps.activeOff ++ ",\"dataOff\":" ++ toString ps.dataOff ++
    ",\"maxCap\":" ++ toString ps.maxCap ++ "}") ++ "]"
  let chansJ := "[" ++ String.intercalate "," (sm.channels.map fun cs =>
    "{\"name\":\"" ++ escapeJson cs.name ++ "\",\"headOff\":" ++ toString cs.headOff ++
    ",\"dataOff\":" ++ toString cs.dataOff ++ ",\"cap\":" ++ toString cs.cap ++
    ",\"isOutput\":" ++ boolStr (cs.dir == .output) ++ "}") ++ "]"
  let corticesJ := "[" ++ String.intercalate "," (sm.cortices.map fun cs =>
    "{\"name\":\"" ++ escapeJson cs.name ++ "\",\"stateOff\":" ++ toString cs.stateOff ++
    ",\"tableOff\":" ++ toString cs.tableOff ++ "}") ++ "]"
  let shapesJ := "[" ++ String.intercalate "," (sm.shapes.map fun ss =>
    "{\"name\":\"" ++ escapeJson ss.name ++ "\",\"tableOff\":" ++ toString ss.tableOff ++ "}") ++ "]"
  "{\"usedStateBytes\":" ++ toString sm.usedStateBytes ++
  ",\"fields\":" ++ fieldsJ ++
  ",\"entityFields\":" ++ entJ ++
  ",\"pools\":" ++ poolsJ ++
  ",\"channels\":" ++ chansJ ++
  ",\"cortices\":" ++ corticesJ ++
  ",\"shapes\":" ++ shapesJ ++ "}"

/-- Phase 24: certified declarative lowering CLI
    (`lower-decl --source F [--emit-wasm P] [--emit-wgsl P] [--emit-tags P]
      [--eval-state HEX] [--eval-input HEX] [--ticks N] [--fuel N] [--eval-fn NAME]`). -/
def lowerDeclCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | none => usage "lower-decl --source F [--emit-wasm P] [--emit-wgsl P] [--emit-tags P] [--eval-state HEX] [--eval-input HEX] [--ticks N] [--fuel N] [--eval-fn NAME]"
  | some sp => do
      match ← readFileBytes sp with
      | none => do
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          IO.Process.exit 1
      | some bs => do
          match declLex bs with
          | none => do
              IO.println "{\"ok\":false,\"stage\":\"decl-lex\"}"
              IO.Process.exit 1
          | some toks => do
              match declParse toks with
              | none => do
                  IO.println ("{\"ok\":false,\"stage\":\"decl-parse\",\"tokenCount\":" ++ toString toks.length ++ "}")
                  IO.Process.exit 1
              | some (prog, _) => do
                  match lowerDecl prog with
                  | none => do
                      let rep := checkDeclProgReport prog
                      IO.println ("{\"ok\":false,\"stage\":\"lower-decl\",\"world\":\"" ++
                        escapeJson prog.name ++ "\",\"firstFailure\":\"" ++
                        escapeJson rep.firstFailure ++ "\"}")
                      IO.Process.exit 1
                  | some res => do
                      let L := res.layout
                      let wasmBytes := compileDevLayoutBytes L false res.core
                      let wgslText := emitWgslText res.wgsl "step_world"
                      let tagsStr := lowerTagsJson res.tags
                      let smStr := slotMapJson res.slotMap
                      match flagVal args "--emit-wasm" with
                      | some wp => IO.FS.writeBinFile wp wasmBytes
                      | none => pure ()
                      match flagVal args "--emit-wgsl" with
                      | some gp => IO.FS.writeFile gp wgslText
                      | none => pure ()
                      match flagVal args "--emit-tags" with
                      | some tp => IO.FS.writeFile tp tagsStr
                      | none => pure ()
                      let fnNames := res.core.fns.map CoreFn.name
                      let wantEval := (flagVal args "--eval-state").isSome ||
                        (flagVal args "--eval-input").isSome ||
                        (flagVal args "--ticks").isSome ||
                        (flagVal args "--fuel").isSome ||
                        (flagVal args "--eval-fn").isSome
                      let mut evalExtra := ""
                      if wantEval then
                        let stBs ← match flagVal args "--eval-state" with
                          | none => pure []
                          | some hx =>
                              match hexDecode hx with
                              | some xs => pure xs
                              | none => do
                                  IO.println "{\"ok\":false,\"stage\":\"hex\",\"flag\":\"--eval-state\"}"
                                  IO.Process.exit 1
                        let inBs ← match flagVal args "--eval-input" with
                          | none => pure []
                          | some hx =>
                              match hexDecode hx with
                              | some xs => pure xs
                              | none => do
                                  IO.println "{\"ok\":false,\"stage\":\"hex\",\"flag\":\"--eval-input\"}"
                                  IO.Process.exit 1
                        let fuel ← match flagVal args "--fuel" with
                          | none => pure (Nat.max 16384 (L.stateBytes * 2))
                          | some fs =>
                              match parseNat fs with
                              | some n => pure (if n == 0 then 1 else n)
                              | none => do
                                  IO.println "{\"ok\":false,\"stage\":\"fuel\"}"
                                  IO.Process.exit 1
                        let nTicks ← match flagVal args "--ticks" with
                          | none => pure 1
                          | some ts =>
                              match parseNat ts with
                              | some n => pure (if n == 0 then 1 else n)
                              | none => do
                                  IO.println "{\"ok\":false,\"stage\":\"ticks\"}"
                                  IO.Process.exit 1
                        let base := withTableLayout L res.core (defaultMemLayout L)
                        let stPadded := (stBs ++ List.replicate L.stateBytes 0).take L.stateBytes
                        let inPadded := (inBs ++ List.replicate L.inputBytes 0).take L.inputBytes
                        let m0 : Mem :=
                          { base with
                            state := ofBytesList stPadded
                            input := ofBytesList inPadded }
                        match flagVal args "--eval-fn" with
                        | some fnName =>
                            match evalStep res.core fnName m0 fuel with
                            | none => do
                                IO.println ("{\"ok\":false,\"stage\":\"eval-fn\",\"fn\":\"" ++ escapeJson fnName ++ "\"}")
                                IO.Process.exit 1
                            | some (m1, _, rv) =>
                                let h0 := (stateHash m0).toNat
                                let h1 := (stateHash m1).toNat
                                let o0 := hexEncode (byteList m0.output)
                                let o1 := hexEncode (byteList m1.output)
                                let rNat := match rv with | .scalar b => b.toNat | _ => 0
                                evalExtra := ",\"evalFn\":\"" ++ escapeJson fnName ++
                                  "\",\"fuel\":" ++ toString fuel ++
                                  ",\"stateHashBefore\":\"" ++ hexU64 h0 ++
                                  "\",\"stateHashAfter\":\"" ++ hexU64 h1 ++
                                  "\",\"outputBefore\":\"" ++ o0 ++
                                  "\",\"outputAfter\":\"" ++ o1 ++
                                  "\",\"nonInterfering\":" ++ boolStr ((h0 == h1) && (o0 == o1)) ++
                                  ",\"ret\":" ++ toString rNat
                        | none =>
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
                            match runTicks nTicks m0 m0 m0 .voidVal .voidVal .voidVal with
                            | none => do
                                IO.println "{\"ok\":false,\"stage\":\"eval-ticks\"}"
                                IO.Process.exit 1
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
                                evalExtra := ",\"ticks\":" ++ toString nTicks ++
                                  ",\"fuel\":" ++ toString fuel ++
                                  ",\"declStateHash\":\"" ++ hexU64 hD ++
                                  "\",\"coreStateHash\":\"" ++ hexU64 hC ++
                                  "\",\"wgslStateHash\":\"" ++ hexU64 hW ++
                                  "\",\"declOutputHex\":\"" ++ oD ++
                                  "\",\"coreOutputHex\":\"" ++ oC ++
                                  "\",\"wgslOutputHex\":\"" ++ oW ++
                                  "\",\"declRet\":" ++ toString rD ++
                                  ",\"coreRet\":" ++ toString rC ++
                                  ",\"wgslRet\":" ++ toString rW ++
                                  ",\"declMatchesCore\":" ++ boolStr ((hD == hC) && (oD == oC) && (rD == rC)) ++
                                  ",\"coreMatchesWgsl\":" ++ boolStr ((hC == hW) && (oC == oW) && (rC == rW))
                      IO.println ("{\"ok\":true,\"world\":\"" ++ escapeJson prog.name ++
                        "\",\"layout\":{\"stateBytes\":" ++ toString L.stateBytes ++
                        ",\"inputBytes\":" ++ toString L.inputBytes ++
                        ",\"tableBytes\":" ++ toString L.tableBytes ++
                        ",\"outputBytes\":" ++ toString L.outputBytes ++
                        ",\"evalBytes\":" ++ toString L.evalBytes ++
                        ",\"scratchBytes\":" ++ toString L.scratchBytes ++
                        "},\"wasmBytes\":" ++ toString (byteList wasmBytes).length ++
                        ",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                        ",\"wgslZeroFloatAudit\":" ++ boolStr (wgslZeroFloatAudit res.wgsl) ++
                        ",\"directLowerable\":" ++ boolStr (progDirectLowerable res.slotMap prog) ++
                        ",\"wgslTaskPhases\":" ++ toString (extractDeclWgslTaskPhases res.slotMap prog).length ++
                        ",\"fns\":" ++ jsonStrArray fnNames ++
                        ",\"slotMap\":" ++ smStr ++
                        ",\"tags\":" ++ tagsStr ++ evalExtra ++ "}")
                      return 0

/-- Render `BundleManifest` as JSON for `crates/wrela-web`. -/
def bundleManifestJson (m : BundleManifest) : String :=
  let streamsJ := "[" ++ String.intercalate "," (m.opfsStreams.map fun s =>
    "{\"name\":\"" ++ escapeJson s.name ++ "\",\"maxBytes\":" ++ toString s.maxBytes ++
    ",\"persistent\":" ++ boolStr s.persistent ++ "}") ++ "]"
  "{\"bundleName\":\"" ++ escapeJson m.bundleName ++
  "\",\"worldName\":\"" ++ escapeJson m.worldName ++
  "\",\"budgetBytes\":" ++ toString m.budgetBytes ++
  ",\"bundleBytes\":" ++ toString m.bundleBytes ++
  ",\"growSecs\":" ++ toString m.growSecs ++
  ",\"growClock\":\"" ++ escapeJson m.growClock ++
  "\",\"primerPath\":\"" ++ escapeJson m.primerPath ++
  "\",\"lineageEvery\":" ++ toString m.lineageEvery ++
  ",\"seedUrlFormat\":\"" ++ escapeJson m.seedUrlFormat ++
  "\",\"wasmBytes\":" ++ toString m.wasmBytes ++
  ",\"wgslBytes\":" ++ toString m.wgslBytes ++
  ",\"safariRamCapBytes\":" ++ toString m.safariRamCapBytes ++
  ",\"opfsStreams\":" ++ streamsJ ++ "}"

/-- Phase 26: browser `SeedBundle` lowering & compile-time `< 2 MB` budget enforcement
    (`lower-bundle --source F [--payload-bytes N] [--trace T | --trace-file TF]
      [--strict-prod] [--hot-kernel K1,K2] [--out W] [--wgsl-out G] [--entry E]`). -/
def lowerBundleCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | none => usage "lower-bundle --source F [--payload-bytes N] [--trace T | --trace-file TF] [--strict-prod] [--out W] [--wgsl-out G]"
  | some sp => do
      let strictProd := hasFlag args "--strict-prod"
      let hotKernels : List String :=
        match flagVal args "--hot-kernel" with
        | none => []
        | some s => (s.splitOn ",").filter (fun nm => !nm.isEmpty)
      let payloadBytes ←
        match flagVal args "--payload-bytes" with
        | none => pure 0
        | some ps =>
            match parseNat ps with
            | some n => pure n
            | none => do
                IO.println "{\"ok\":false,\"stage\":\"args\",\"flag\":\"--payload-bytes\"}"
                IO.Process.exit 1
      let traceOpt ←
        match flagVal args "--trace", flagVal args "--trace-file" with
        | some tStr, _ => pure (parseRewriteTrace tStr)
        | none, some tf => do
            match ← readFileBytes tf with
            | none => pure none
            | some bs =>
                let txt := String.ofList ((byteList bs).map (fun b => Char.ofNat b.toNat))
                pure (parseRewriteTrace txt)
        | none, none => pure (some [])
      match traceOpt with
      | none => do
          IO.println "{\"ok\":false,\"stage\":\"trace-parse\"}"
          IO.Process.exit 1
      | some tr => do
          match ← readFileBytes sp with
          | none => do
              IO.println "{\"ok\":false,\"stage\":\"io\"}"
              IO.Process.exit 1
          | some bs => do
              match lowerBundleSource bs tr strictProd payloadBytes hotKernels with
              | none => do
                  IO.println ("{\"ok\":false,\"stage\":\"lower-bundle\",\"payloadBytes\":" ++
                    toString payloadBytes ++ ",\"maxBudgetBytes\":" ++
                    toString maxSeedBundleBudgetBytes ++ "}")
                  IO.Process.exit 1
              | some (out, man) => do
                  let entryFn := (flagVal args "--entry").getD "step_world"
                  let wgslText := emitWgslText out.wgsl entryFn
                  match flagVal args "--out" with
                  | some wp => IO.FS.writeBinFile wp out.wasm
                  | none => pure ()
                  match flagVal args "--wgsl-out" with
                  | some gp => IO.FS.writeFile gp wgslText
                  | none => pure ()
                  let modeStr := match out.mode with
                    | .optimized => "optimized"
                    | .fallbackDev => "fallback_dev"
                  let L := out.layout
                  IO.println ("{\"ok\":true,\"mode\":\"" ++ modeStr ++
                    "\",\"world\":\"" ++ escapeJson out.worldName ++
                    "\",\"layout\":{\"stateBytes\":" ++ toString L.stateBytes ++
                    ",\"inputBytes\":" ++ toString L.inputBytes ++
                    ",\"tableBytes\":" ++ toString L.tableBytes ++
                    ",\"outputBytes\":" ++ toString L.outputBytes ++
                    ",\"evalBytes\":" ++ toString L.evalBytes ++
                    ",\"scratchBytes\":" ++ toString L.scratchBytes ++
                    "},\"wgslZeroFloatAudit\":" ++ boolStr (wgslZeroFloatAudit out.wgsl) ++
                    ",\"manifest\":" ++ bundleManifestJson { man with wgslBytes := wgslText.utf8ByteSize } ++
                    ",\"tags\":" ++ lowerTagsJson out.tags ++ "}")
                  return 0

/-- Phase 26: declarative proof-carrying Gödel Machine check
    (`decl-godel-check --source F --cand C [--trace T | --trace-file TF]
      [--strict-prod] [--hot-kernel K1,K2] [--floor-guard G] [--energy-fn E]
      [--max-erased N] [--out W] [--wgsl-out G] [--entry E]`). -/
def declGodelCheckCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source", flagVal args "--cand" with
  | some curPath, some candPath => do
      let strictProd := hasFlag args "--strict-prod"
      let hotKernels : List String :=
        match flagVal args "--hot-kernel" with
        | none => []
        | some s => (s.splitOn ",").filter (fun nm => !nm.isEmpty)
      let floorGuard := (flagVal args "--floor-guard").getD ""
      let energyFn := (flagVal args "--energy-fn").getD ""
      let entryFn := (flagVal args "--entry").getD "step_world"
      let maxErased ←
        match flagVal args "--max-erased" with
        | none => pure 0
        | some ns =>
            match parseNat ns with
            | some n => pure n
            | none => do
                IO.println "{\"ok\":false,\"stage\":\"args\",\"flag\":\"--max-erased\"}"
                IO.Process.exit 1
      let traceOpt ←
        match flagVal args "--trace", flagVal args "--trace-file" with
        | some tStr, _ => pure (parseRewriteTrace tStr)
        | none, some tf => do
            match ← readFileBytes tf with
            | none => pure none
            | some bs =>
                let txt := String.ofList ((byteList bs).map (fun b => Char.ofNat b.toNat))
                pure (parseRewriteTrace txt)
        | none, none => pure (some [])
      match traceOpt with
      | none => do
          IO.println "{\"ok\":false,\"stage\":\"trace-parse\"}"
          IO.Process.exit 1
      | some tr => do
          match ← readFileBytes curPath, ← readFileBytes candPath with
          | some curBs, some candBs => do
              let layerA : LayerAConstraint :=
                { floorGuardFn := floorGuard
                  entryFn := entryFn
                  requireFloorBeforeOutput := !floorGuard.isEmpty
                  energyConservedFn := energyFn
                  maxErasedBits := maxErased
                  requiredTablePrefix := [] }
              match declGodelSwitchSource curBs candBs tr strictProd layerA hotKernels with
              | none => do
                  IO.println "{\"ok\":false,\"stage\":\"decl-godel-check\"}"
                  IO.Process.exit 1
              | some gout => do
                  let wgslText := emitWgslText gout.candOut.wgsl entryFn
                  match flagVal args "--out" with
                  | some wp => IO.FS.writeBinFile wp gout.candOut.wasm
                  | none => pure ()
                  match flagVal args "--wgsl-out" with
                  | some gp => IO.FS.writeFile gp wgslText
                  | none => pure ()
                  let modeStr := match gout.candOut.mode with
                    | .optimized => "optimized"
                    | .fallbackDev => "fallback_dev"
                  let L := gout.candOut.layout
                  let fnNames := gout.candOut.core.fns.map CoreFn.name
                  IO.println ("{\"ok\":true,\"mode\":\"" ++ modeStr ++
                    "\",\"world\":\"" ++ escapeJson gout.candOut.worldName ++
                    "\",\"layoutPreserved\":" ++ boolStr gout.layoutPreserved ++
                    ",\"lawsPreserved\":" ++ boolStr gout.lawsPreserved ++
                    ",\"tuneOnlyMutation\":" ++ boolStr gout.tuneOnlyMutation ++
                    ",\"layout\":{\"stateBytes\":" ++ toString L.stateBytes ++
                    ",\"inputBytes\":" ++ toString L.inputBytes ++
                    ",\"tableBytes\":" ++ toString L.tableBytes ++
                    ",\"outputBytes\":" ++ toString L.outputBytes ++
                    ",\"evalBytes\":" ++ toString L.evalBytes ++
                    ",\"scratchBytes\":" ++ toString L.scratchBytes ++
                    "},\"wasmBytes\":" ++ toString (byteList gout.candOut.wasm).length ++
                    ",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                    ",\"wgslZeroFloatAudit\":" ++ boolStr (wgslZeroFloatAudit gout.candOut.wgsl) ++
                    ",\"fns\":" ++ jsonStrArray fnNames ++
                    ",\"tags\":" ++ lowerTagsJson gout.candOut.tags ++ "}")
                  return 0
          | _, _ => do
              IO.println "{\"ok\":false,\"stage\":\"io\"}"
              IO.Process.exit 1
  | _, _ => usage "decl-godel-check --source F --cand C [--trace T | --trace-file TF] [--strict-prod] [--out W] [--wgsl-out G]"

/-- Parse a signed decimal integer string (supporting optional leading `-`). -/
private def parseIntCli (s : String) : Option Int :=
  match s.toList with
  | '-' :: rest =>
      if rest.isEmpty then none
      else (parseNat (String.ofList rest)).map (fun n => -(Int.ofNat n))
  | _ => (parseNat s).map Int.ofNat

/-- Construct the exact masked `i32` LHS and RHS `RvsdgExpr` pair for a GPU miner
    candidate `(lhsOp, lhsImm, rhsMode, rhsImm, auxImm)`. -/
private def buildGpuCandidateExprs (lhsOp : Nat) (lhsImm : Int)
    (rhsMode : Nat) (rhsImm auxImm : Int) : Option (RvsdgExpr × RvsdgExpr) :=
  let toI32BV (z : Int) : BitVec 128 := Val.maskToWidth 32 (BitVec.ofInt 128 z)
  let mx : RvsdgExpr := .binop .i32 .band (.var "x") (.lit .i32 (BitVec.ofNat 128 0xffffffff))
  let litL : RvsdgExpr := .lit .i32 (toI32BV lhsImm)
  let litR : RvsdgExpr := .lit .i32 (toI32BV rhsImm)
  let litA : RvsdgExpr := .lit .i32 (toI32BV auxImm)
  let lhsOpt : Option RvsdgExpr :=
    match lhsOp with
    | 0 => some (.binop .i32 .add mx litL)
    | 1 => some (.binop .i32 .sub mx litL)
    | 2 => some (.binop .i32 .mul mx litL)
    | 3 => some (.binop .i32 .bxor mx litL)
    | 4 => some (.binop .i32 .band mx litL)
    | 5 => some (.binop .i32 .bor mx litL)
    | 6 => some (.binop .i32 .shl mx litL)
    | 7 => some (.binop .i32 .bxor (.binop .i32 .bxor mx litL) litL)
    | 8 => some (.binop .i32 .band (.binop .i32 .band mx litL) litA)
    | 9 => some (.binop .i32 .bxor mx mx)
    | 10 => some (.binop .i32 .sub mx mx)
    | 11 => some (.binop .i32 .mul litL mx)
    | _ => none
  let rhsOpt : Option RvsdgExpr :=
    match rhsMode with
    | 0 => some mx
    | 1 => some litR
    | 2 => some (.binop .i32 .shl mx litR)
    | 3 => some (.binop .i32 .band mx litR)
    | 4 => some (.binop .i32 .bxor mx litR)
    | 5 => some (.binop .i32 .band mx (.lit .i32 (Val.maskToWidth 32 (toI32BV lhsImm &&& toI32BV auxImm))))
    | _ => none
  match lhsOpt, rhsOpt with
  | some lhs, some rhs => some (lhs, rhs)
  | _, _ => none

/-- Evaluate an `RvsdgExpr` in Lean's exact semantics on a single `i32` input `x`. -/
private def evalI32CandidateInLean (e : RvsdgExpr) (x : Int) : Option Int :=
  let emptyMem : Mem :=
    { state := ByteArray.empty, input := ByteArray.empty, table := ByteArray.empty,
      output := ByteArray.empty, evalSeg := ByteArray.empty, scratch := ByteArray.empty }
  let env : Env := [("x", .scalar (Val.maskToWidth 32 (BitVec.ofInt 128 x)))]
  match evalRvsdgExpr .step [] env emptyMem e with
  | some (.scalar bv, _) => some (Val.toIntOf .i32 bv)
  | _ => none

/-- Phase 29 Lean 4 candidate certification command:
    `wrela-oracle certify-candidate --lhs-op N --lhs-imm Z --rhs-mode N --rhs-imm Z --aux-imm Z`
    Uses Lean's kernel-proved `applyTier1` across `tier1RuleCatalog` to certify whether a
    proved `Tier1Rule` rewrites `lhs` directly to `rhs`. On rejection, runs Lean's own
    `evalRvsdgExpr` over adversarial boundary probes to emit a Lean-evaluated counterexample! -/
def certifyCandidateCmd (args : List String) : IO UInt32 := do
  match flagVal args "--lhs-op", flagVal args "--lhs-imm",
        flagVal args "--rhs-mode", flagVal args "--rhs-imm", flagVal args "--aux-imm" with
  | some opS, some limS, some rmS, some rimS, some auxS =>
      match parseNat opS, parseIntCli limS, parseNat rmS, parseIntCli rimS, parseIntCli auxS with
      | some lhsOp, some lhsImm, some rhsMode, some rhsImm, some auxImm =>
          match buildGpuCandidateExprs lhsOp lhsImm rhsMode rhsImm auxImm with
          | none =>
              IO.println "{\"ok\":false,\"certified\":false,\"reason\":\"invalid candidate encoding\"}"
              return 1
          | some (lhs, rhs) =>
              -- Check whether ANY kernel-proved Tier1Rule transforms `lhs` directly into `rhs`
              let hit := tier1RuleCatalog.find? (fun entry =>
                match applyTier1 entry.2.1 lhs with
                | some out => out == rhs
                | none => false)
              match hit with
              | some entry =>
                  let guard := tier1RuleGuard entry.2.1
                  IO.println ("{\"ok\":true,\"certified\":true,\"rule\":\"" ++ escapeJson entry.1 ++
                    "\",\"lhs\":\"" ++ escapeJson entry.2.2.1 ++
                    "\",\"rhs\":\"" ++ escapeJson entry.2.2.2 ++
                    "\",\"guard\":\"" ++ escapeJson guard ++ "\"}")
                  return 0
              | none =>
                  -- Rejected by Lean kernel: find a Lean-evaluated counterexample where `evalRvsdgExpr` diverges
                  let probes : List Int :=
                    [1073741825, 1073741824, 2147483647, -2147483648, -2147483647,
                     -1073741825, 1001, 2147483646, -1, 0, 1, 2]
                  let cexOpt := probes.findSome? (fun px =>
                    match evalI32CandidateInLean lhs px, evalI32CandidateInLean rhs px with
                    | some lv, some rv => if lv != rv then some (px, lv, rv) else none
                    | _, _ => none)
                  match cexOpt with
                  | some (px, lv, rv) =>
                      let reason :=
                        "Lean kernel applyTier1 rejected candidate; Lean evalRvsdgExpr diverged at x=" ++
                        toString px ++ " (lhs=" ++ toString lv ++ ", rhs=" ++ toString rv ++ ")"
                      IO.println ("{\"ok\":true,\"certified\":false,\"cexX\":" ++ toString px ++
                        ",\"lhsVal\":" ++ toString lv ++ ",\"rhsVal\":" ++ toString rv ++
                        ",\"reason\":\"" ++ escapeJson reason ++ "\"}")
                      return 0
                  | none =>
                      let reason := "Lean kernel applyTier1 rejected candidate: no certified Tier1Rule proves lhs -> rhs"
                      IO.println ("{\"ok\":true,\"certified\":false,\"cexX\":null,\"lhsVal\":null,\"rhsVal\":null,\"reason\":\"" ++
                        escapeJson reason ++ "\"}")
                      return 0
      | _, _, _, _, _ => usage "certify-candidate --lhs-op N --lhs-imm Z --rhs-mode N --rhs-imm Z --aux-imm Z"
  | _, _, _, _, _ => usage "certify-candidate --lhs-op N --lhs-imm Z --rhs-mode N --rhs-imm Z --aux-imm Z"

/-- Build a concrete masked `i32` witness expression for an `i32` Tier1Rule so
    `promoteDefectCombinator` (via `godelSwitchCheck`) can genuinely replay & certify it. -/
private def i32WitnessExprForRule (r : Tier1Rule) : Option CoreExpr :=
  let mx : CoreExpr := .binop .i32 .band (.var "x") (.lit .i32 (BitVec.ofNat 128 0xffffffff))
  let k : CoreExpr := .lit .i32 (BitVec.ofNat 128 0x09249249)
  match r with
  | .addI32ZeroR => some (.binop .i32 .add mx (.lit .i32 0))
  | .addI32ZeroL => some (.binop .i32 .add (.lit .i32 0) mx)
  | .subI32ZeroR => some (.binop .i32 .sub mx (.lit .i32 0))
  | .mulI32OneR => some (.binop .i32 .mul mx (.lit .i32 1))
  | .mulI32OneL => some (.binop .i32 .mul (.lit .i32 1) mx)
  | .xorI32ZeroR => some (.binop .i32 .bxor mx (.lit .i32 0))
  | .orI32ZeroR => some (.binop .i32 .bor mx (.lit .i32 0))
  | .shlI32Zero => some (.binop .i32 .shl mx (.lit .i32 0))
  | .xorI32CancelR => some (.binop .i32 .bxor (.binop .i32 .bxor mx k) k)
  | .xorSelf => some (.binop .i32 .bxor mx mx)
  | .subSelf => some (.binop .i32 .sub mx mx)
  | .andZeroR => some (.binop .i32 .band mx (.lit .i32 0))
  | .fix16MulZeroR => some (.binop .i32 .mul mx (.lit .i32 0))
  | .andMaskFold => some (.binop .i32 .band (.binop .i32 .band mx (.lit .i32 255)) (.lit .i32 15))
  | _ => none

/-- Phase 29 DreamCoder combinator promotion command:
    `wrela-oracle promote-combinator --name NAME --rules r1,r2,...`
    Verifies every rule is a certified `i32` Tier1Rule and runs Lean's real
    `promoteDefectCombinator` (`godelSwitchCheck`) on a witness `CoreProg`! -/
def promoteCombinatorCmd (args : List String) : IO UInt32 := do
  match flagVal args "--name", flagVal args "--rules" with
  | some name, some rulesCsv =>
      if name.isEmpty || rulesCsv.isEmpty then
        IO.println "{\"ok\":false,\"promoted\":false,\"reason\":\"empty name or rules\"}"
        return 1
      let ruleNames := (rulesCsv.splitOn ",").filter (fun s => !s.isEmpty)
      let pairsOpt := ruleNames.mapM (fun rn =>
        match tier1RuleOfName rn with
        | none => none
        | some r => (i32WitnessExprForRule r).map (fun ex => (r, ex)))
      match pairsOpt with
      | none =>
          IO.println "{\"ok\":false,\"promoted\":false,\"reason\":\"unknown or non-i32 rule in combinator\"}"
          return 1
      | some pairs =>
          -- Build sequential statements `y = witness_0; y = witness_1; ...; return y`
          let body : CoreStmt :=
            pairs.foldr (fun (_, ex) acc => .seq (.assign "y" ex) acc) (.returnStmt (.var "y"))
          let fn : CoreFn :=
            { name := "combinator_witness", kind := .step, isComptime := false,
              params := [("x", .i32)], locals := [("y", .i32)], slices := [],
              retTy := .i32, body := body }
          let prog : CoreProg := { fns := [fn], tableBytes := ByteArray.empty }
          -- Build RewriteTrace targeting each `assign "y" witness_k` at `seqR^k / seqL`
          let rec mkSteps (idx : Nat) (ps : List (Tier1Rule × CoreExpr)) : RewriteTrace :=
            match ps with
            | [] => []
            | (r, _) :: rest =>
                let rPath := List.replicate idx RegionPathStep.seqR ++ [RegionPathStep.seqL]
                RewriteStep.tier1 0 rPath 0 [] r :: mkSteps (idx + 1) rest
          let trace := mkSteps 0 pairs
          let comb : SleepDefectCombinator :=
            { name := name, macroTrace := trace, expectedMinReduction := pairs.length }
          let layerA : LayerAConstraint :=
            { floorGuardFn := "", entryFn := "combinator_witness",
              requireFloorBeforeOutput := false, energyConservedFn := "",
              maxErasedBits := 0, requiredTablePrefix := [] }
          match promoteDefectCombinator prog comb layerA with
          | some _ =>
              IO.println ("{\"ok\":true,\"promoted\":true,\"name\":\"" ++ escapeJson name ++
                "\",\"steps\":" ++ toString trace.length ++
                ",\"verifiedRules\":" ++ jsonStrArray ruleNames ++ "}")
              return 0
          | none =>
              IO.println "{\"ok\":false,\"promoted\":false,\"reason\":\"promoteDefectCombinator rejected combinator\"}"
              return 1
  | _, _ => usage "promote-combinator --name NAME --rules r1,r2,..."

/-- Phase 30 certified polyhedral time-skewed GPU stencil tiling checker & WGSL emitter:
    `wrela-oracle check-poly-tile --gx N --gy N --gz N --tx N --ty N --tz N --r N --k N --halo N --wc Z --wn Z --shift N --sx N --sy N --sz N --bufs N [--wgsl-out F]` -/
def checkPolyTileCmd (args : List String) : IO UInt32 := do
  let natFlag (k : String) (dflt : Option Nat := none) : Option Nat :=
    match flagVal args k with
    | some s => parseNat s
    | none => dflt
  let intFlag (k : String) (dflt : Int) : Option Int :=
    match flagVal args k with
    | some s => parseIntCli s
    | none => some dflt
  match natFlag "--gx", natFlag "--gy", natFlag "--gz",
        natFlag "--tx", natFlag "--ty", natFlag "--tz",
        natFlag "--r", natFlag "--k", natFlag "--halo",
        intFlag "--wc" 2, intFlag "--wn" 1, natFlag "--shift" (some 3),
        natFlag "--sx", natFlag "--sy", natFlag "--sz", natFlag "--bufs" (some 2) with
  | some gx, some gy, some gz, some tx, some ty, some tz,
    some r, some k, some halo, some wc, some wn, some sh,
    some sx, some sy, some sz, some bufs =>
      let cert : PolyTileCert :=
        { gridX := gx, gridY := gy, gridZ := gz,
          tileX := tx, tileY := ty, tileZ := tz,
          haloRadius := r, temporalDepth := k, declaredHalo := halo,
          stencilWeightCenter := wc, stencilWeightNbr := wn, stencilShift := sh,
          outputTileStrideX := sx, outputTileStrideY := sy, outputTileStrideZ := sz,
          numStorageBuffers := bufs }
      let sram := polyTileSharedBytes cert
      let wgs := polyTotalWorkgroups cert
      let wgX := polyGridWgs cert.gridX cert.tileX
      let wgY := polyGridWgs cert.gridY cert.tileY
      let wgZ := polyGridWgs cert.gridZ cert.tileZ
      let progOk ←
        match flagVal args "--source" with
        | none => pure true
        | some sp => do
            match ← readFileBytes sp with
            | none => pure false
            | some bs =>
                match declLex bs with
                | none => pure false
                | some toks =>
                    match declParse toks with
                    | none => pure false
                    | some (p, _) => pure (checkPolyTileCertForProg p cert)
      let ok := progOk && checkPolyTileCert cert
      if ok then
        match compilePolyTiledWgslShader MemoryLayout.defaultMicro cert, emitPolyTiledWgsl cert with
        | some sh, some wgsl =>
            let zf := wgslZeroFloatAudit sh && wgslTextZeroFloatAudit wgsl
            if !zf then
              IO.println "{\"ok\":false,\"accepted\":false,\"reason\":\"zero-float audit failed\"}"
              return 1
            match flagVal args "--wgsl-out" with
            | some outP => IO.FS.writeFile outP wgsl
            | none => pure ()
            IO.println ("{\"ok\":true,\"accepted\":true,\"zeroFloat\":true,\"sharedBytes\":" ++ toString sram ++
              ",\"totalWorkgroups\":" ++ toString wgs ++
              ",\"wgX\":" ++ toString wgX ++ ",\"wgY\":" ++ toString wgY ++ ",\"wgZ\":" ++ toString wgZ ++
              ",\"wgslBytes\":" ++ toString wgsl.utf8ByteSize ++ "}")
            return 0
        | _, _ =>
            IO.println "{\"ok\":false,\"accepted\":false,\"reason\":\"emitPolyTiledWgsl failed\"}"
            return 1
      else
        IO.println ("{\"ok\":true,\"accepted\":false,\"sharedBytes\":" ++ toString sram ++
          ",\"totalWorkgroups\":" ++ toString wgs ++
          ",\"reason\":\"checkPolyTileCert rejected certificate (halo/stride/SRAM/program/budget violation)\"}")
        return 1
  | _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ =>
      usage "check-poly-tile --gx N --gy N --gz N --tx N --ty N --tz N --r N --k N --halo N --sx N --sy N --sz N [--wc Z] [--wn Z] [--shift N] [--bufs N] [--source F] [--wgsl-out F]"

/-- Phase 30 rich-type SoA ABI inspector (runs `checkDeclProg` via `buildRichAbi`):
    `wrela-oracle check-decl-abi --source F` -/
def checkDeclAbiCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | none => usage "check-decl-abi --source F"
  | some path =>
      match ← readFileBytes path with
      | none =>
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          return 1
      | some bs =>
          match declLex bs with
          | none =>
              IO.println "{\"ok\":false,\"stage\":\"decl-lex\"}"
              return 1
          | some toks =>
              match declParse toks with
              | none =>
                  IO.println "{\"ok\":false,\"stage\":\"decl-parse\"}"
                  return 1
              | some (p, _) =>
                  match buildRichAbi p with
                  | none =>
                      IO.println "{\"ok\":false,\"stage\":\"abi-layout\"}"
                      return 1
                  | some (abi, L) =>
                      let segName : Segment → String
                        | .state => "state"
                        | .input => "input"
                        | .table => "table"
                        | .output => "output"
                        | .evalSeg => "eval"
                        | .scratch => "scratch"
                      let colsJson := abi.columns.map (fun c =>
                        "{\"name\":\"" ++ escapeJson c.colName ++
                        "\",\"seg\":\"" ++ segName c.seg ++
                        "\",\"elemBytes\":" ++ toString c.elemBytes ++
                        ",\"card\":" ++ toString c.card ++
                        ",\"off\":" ++ toString c.off ++
                        ",\"bytes\":" ++ toString c.bytes ++ "}")
                      IO.println ("{\"ok\":true,\"validLayout\":" ++ boolStr L.valid ++
                        ",\"stateBytes\":" ++ toString L.stateBytes ++
                        ",\"inputBytes\":" ++ toString L.inputBytes ++
                        ",\"outputBytes\":" ++ toString L.outputBytes ++
                        ",\"usedStateBytes\":" ++ toString abi.usedStateBytes ++
                        ",\"usedInputBytes\":" ++ toString abi.usedInputBytes ++
                        ",\"usedOutputBytes\":" ++ toString abi.usedOutputBytes ++
                        ",\"columnCount\":" ++ toString abi.columns.length ++
                        ",\"columns\":[" ++ String.intercalate "," colsJson ++ "]}")
                      return 0

/-- Phase 30 parallel `@workgroup_size(256)` WGSL emitter:
    `wrela-oracle compile-par-wgsl --kind shear|flux|reduce|reduce-final --card N --dst-word W [--src-word W] [--edges M] [--op add|xor|add-src|xor-src|and|or|min|max|sub] [--const N] [--shift N] [--wgsl-out F]` -/
def compileParWgslCmd (args : List String) : IO UInt32 := do
  let kindStr := (flagVal args "--kind").getD ""
  let card := (flagVal args "--card").bind parseNat
  let dstWord := (flagVal args "--dst-word").bind parseNat
  let srcWord := ((flagVal args "--src-word").bind parseNat).getD 0
  let constVal := ((flagVal args "--const").bind parseNat).getD 1
  let shiftVal := ((flagVal args "--shift").bind parseNat).getD 4
  let opStr := (flagVal args "--op").getD "add"
  let parseSoac : String → Option SoacOp
    | "add" => some .add
    | "xor" => some .xor
    | "and" => some .bitAnd
    | "or" => some .bitOr
    | "min" => some .min
    | "max" => some .max
    | "sub" => some .sub
    | _ => none
  match card, dstWord with
  | some n, some dWord =>
      if kindStr == "reduce-final" then
        match parseSoac opStr with
        | none =>
            IO.println "{\"ok\":false,\"reason\":\"invalid --op for reduce-final\"}"
            return 1
        | some op =>
            match emitParReduceFinalWgsl op n srcWord dWord with
            | none =>
                IO.println "{\"ok\":true,\"accepted\":false,\"reason\":\"emitParReduceFinalWgsl rejected op or numPartials\"}"
                return 2
            | some wgsl =>
                if !wgslTextZeroFloatAudit wgsl then
                  IO.println "{\"ok\":false,\"accepted\":false,\"reason\":\"zero-float text audit failed\"}"
                  return 1
                match flagVal args "--wgsl-out" with
                | some outP => IO.FS.writeFile outP wgsl
                | none => pure ()
                IO.println ("{\"ok\":true,\"accepted\":true,\"zeroFloat\":true,\"wgslBytes\":" ++
                  toString wgsl.utf8ByteSize ++ "}")
                return 0
      else
        let pass? : Option ParWgslPass :=
          match kindStr with
          | "shear" =>
              match opStr with
              | "add" => some (.forEachShear dWord n (.addConst (UInt32.ofNat constVal)))
              | "xor" => some (.forEachShear dWord n (.xorConst (UInt32.ofNat constVal)))
              | "add-src" => some (.forEachShear dWord n (.addFromSrc srcWord))
              | "xor-src" => some (.forEachShear dWord n (.xorFromSrc srcWord))
              | _ => none
          | "flux" =>
              let edgeCount := ((flagVal args "--edges").bind parseNat).getD n
              let modN := if n == 0 then 1 else n
              let edges := (List.range edgeCount).map (fun i => (i % modN, (i + 1) % modN))
              some (.forEdgeFlux dWord n edges shiftVal)
          | "reduce" =>
              (parseSoac opStr).map (fun op => .treeReduce op (UInt32.ofNat constVal) srcWord n dWord)
          | _ => none
        match pass? with
        | none =>
            IO.println "{\"ok\":false,\"reason\":\"invalid --kind or --op\"}"
            return 1
        | some pass =>
            let numPartials := (n + 255) / 256
            let needWords := max (max (dWord + n) (srcWord + n)) (dWord + numPartials)
            let stateBytes := alignUpPageAbi (max (needWords * 4 + 64) 65536)
            let L : MemoryLayout :=
              { stateBytes := stateBytes, inputBytes := 65536, tableBytes := 65536,
                outputBytes := 65536, evalBytes := 65536, scratchBytes := stateBytes }
            let sched : ParWgslSchedule := { layout := L, passes := [pass] }
            match parScheduleToWgslShader sched, emitParPassWgsl pass with
            | some sh, some wgsl =>
                let zf := wgslZeroFloatAudit sh && wgslTextZeroFloatAudit wgsl
                if !zf then
                  IO.println "{\"ok\":false,\"accepted\":false,\"reason\":\"zero-float audit failed\"}"
                  return 1
                match flagVal args "--wgsl-out" with
                | some outP => IO.FS.writeFile outP wgsl
                | none => pure ()
                IO.println ("{\"ok\":true,\"accepted\":true,\"zeroFloat\":true,\"fnCount\":" ++
                  toString sh.fns.length ++ ",\"wgslBytes\":" ++ toString wgsl.utf8ByteSize ++ "}")
                return 0
            | _, _ =>
                IO.println "{\"ok\":true,\"accepted\":false,\"reason\":\"checkParWgslSchedule or emitParPassWgsl rejected pass\"}"
                return 2
  | _, _ =>
      usage "compile-par-wgsl --kind shear|flux|reduce|reduce-final --card N --dst-word W [--src-word W] [--edges M] [--op add|xor|add-src|xor-src|and|or|min|max|sub] [--const N] [--shift N] [--wgsl-out F]"

/-- Phase 30 certified `v128` SIMD vs scalar `AuditWasm` compiler (ALL 4 ops: `add-const`,
    `add-src`, `xor-const`, `xor-src` across `i32x4`, `i16x8`, `i8x16`; strictly rejects
    overlapping `dstOff`/`srcOff` on `src`-reading ops):
    `wrela-oracle compile-simd-loop --width i32x4|i16x8|i8x16 --op add-const|add-src|xor-const|xor-src --card N --dst-off B --src-off B [--const N] --scalar-out F --simd-out F` -/
def compileSimdLoopCmd (args : List String) : IO UInt32 := do
  let wStr := (flagVal args "--width").getD "i32x4"
  let opStr := (flagVal args "--op").getD "xor-const"
  let card := (flagVal args "--card").bind parseNat
  let dstOff := (flagVal args "--dst-off").bind parseNat
  let srcOff := (flagVal args "--src-off").bind parseNat
  let cVal := ((flagVal args "--const").bind parseNat).getD 0x5A5A5A5A
  let scalarOut := flagVal args "--scalar-out"
  let simdOut := flagVal args "--simd-out"
  let w? : Option VecLaneWidth :=
    match wStr with
    | "i32x4" => some .i32x4
    | "i16x8" => some .i16x8
    | "i8x16" => some .i8x16
    | _ => none
  let op? : Option SimdLoopOp :=
    match opStr with
    | "add-const" => some (.wrapAddConst cVal)
    | "add-src" => some .wrapAddSrc
    | "xor-const" => some (.xorConst cVal)
    | "xor-src" => some .xorSrc
    | _ => none
  match w?, op?, card, dstOff, srcOff, scalarOut, simdOut with
  | some w, some op, some n, some dOff, some sOff, some scP, some smP =>
      let loop : SoaVecLoop := { width := w, op := op, dstOff := dOff, srcOff := sOff, card := n }
      let need := max (dOff + n * w.elemBytes) (sOff + n * w.elemBytes)
      let stateBytes := alignUpPageAbi (max (need + 64) 65536)
      let L : MemoryLayout :=
        { stateBytes := stateBytes, inputBytes := 65536, tableBytes := 65536,
          outputBytes := 65536, evalBytes := 65536, scratchBytes := stateBytes }
      match emitSimdAuditPair L loop with
      | none =>
          IO.println "{\"ok\":true,\"accepted\":false,\"stage\":\"emit-simd-audit\",\"reason\":\"overlapping dst/src or out-of-bounds loop rejected\"}"
          return 2
      | some (scMod, smMod) =>
          let scBytes := encodeWasm scMod
          let smBytes := encodeWasm smMod
          IO.FS.writeBinFile scP scBytes
          IO.FS.writeBinFile smP smBytes
          IO.println ("{\"ok\":true,\"accepted\":true,\"width\":\"" ++ wStr ++
            "\",\"op\":\"" ++ opStr ++
            "\",\"card\":" ++ toString n ++
            ",\"scalarIters\":" ++ toString n ++
            ",\"simdIters\":" ++ toString (vecLoopIterations loop) ++
            ",\"stateBytes\":" ++ toString L.stateBytes ++
            ",\"scalarWasmBytes\":" ++ toString scBytes.size ++
            ",\"simdWasmBytes\":" ++ toString smBytes.size ++ "}")
          return 0
  | _, _, _, _, _, _, _ =>
      usage "compile-simd-loop --width i32x4|i16x8|i8x16 --op add-const|add-src|xor-const|xor-src --card N --dst-off B --src-off B [--const N] --scalar-out F --simd-out F"

/-- Simple total JSON value AST for `check-law-cert` certificate parsing (zero `partial`). -/
private inductive MiniJson where
  | str (s : String)
  | num (n : Int)
  | arr (xs : List MiniJson)
  | obj (kvs : List (String × MiniJson))
  deriving Repr

private def skipWsChars : List Char → List Char
  | ' ' :: cs | '\n' :: cs | '\r' :: cs | '\t' :: cs => skipWsChars cs
  | cs => cs

private def parseJsonStringChars : Nat → List Char → List Char → Option (String × List Char)
  | 0, _, _ => none
  | _ + 1, [], _ => none
  | _ + 1, '"' :: rest, acc => some (String.ofList acc.reverse, rest)
  | f + 1, '\\' :: '"' :: rest, acc => parseJsonStringChars f rest ('"' :: acc)
  | f + 1, '\\' :: '\\' :: rest, acc => parseJsonStringChars f rest ('\\' :: acc)
  | f + 1, '\\' :: '/' :: rest, acc => parseJsonStringChars f rest ('/' :: acc)
  | f + 1, '\\' :: 'b' :: rest, acc => parseJsonStringChars f rest (Char.ofNat 8 :: acc)
  | f + 1, '\\' :: 'f' :: rest, acc => parseJsonStringChars f rest (Char.ofNat 12 :: acc)
  | f + 1, '\\' :: 'n' :: rest, acc => parseJsonStringChars f rest ('\n' :: acc)
  | f + 1, '\\' :: 'r' :: rest, acc => parseJsonStringChars f rest ('\r' :: acc)
  | f + 1, '\\' :: 't' :: rest, acc => parseJsonStringChars f rest ('\t' :: acc)
  | _ + 1, '\\' :: _, _ => none
  | f + 1, c :: rest, acc => parseJsonStringChars f rest (c :: acc)

private def parseJsonNumChars : List Char → List Char → String × List Char
  | c :: rest, acc =>
      if c == '-' || (c ≥ '0' && c ≤ '9') then parseJsonNumChars rest (c :: acc)
      else (String.ofList acc.reverse, c :: rest)
  | [], acc => (String.ofList acc.reverse, [])

private def parseMiniJson : Nat → List Char → Option (MiniJson × List Char)
  | 0, _ => none
  | f + 1, cs =>
      match skipWsChars cs with
      | '"' :: rest =>
          (parseJsonStringChars (f + 1) rest []).map fun (s, r) => (.str s, r)
      | '[' :: rest =>
          match skipWsChars rest with
          | ']' :: r => some (.arr [], r)
          | cs0 =>
              let rec goArr : Nat → List Char → List MiniJson → Option (List MiniJson × List Char)
                | 0, _, _ => none
                | k + 1, cs1, acc =>
                    match parseMiniJson f cs1 with
                    | none => none
                    | some (v, r1) =>
                        match skipWsChars r1 with
                        | ',' :: r2 => goArr k (skipWsChars r2) (v :: acc)
                        | ']' :: r2 => some ((v :: acc).reverse, r2)
                        | _ => none
              (goArr (f + 1) cs0 []).map fun (xs, r) => (.arr xs, r)
      | '{' :: rest =>
          match skipWsChars rest with
          | '}' :: r => some (.obj [], r)
          | cs0 =>
              let rec goObj : Nat → List Char → List (String × MiniJson) → Option (List (String × MiniJson) × List Char)
                | 0, _, _ => none
                | k + 1, cs1, acc =>
                    match skipWsChars cs1 with
                    | '"' :: r0 =>
                        match parseJsonStringChars (f + 1) r0 [] with
                        | none => none
                        | some (key, r1) =>
                            match skipWsChars r1 with
                            | ':' :: r2 =>
                                match parseMiniJson f r2 with
                                | none => none
                                | some (v, r3) =>
                                    match skipWsChars r3 with
                                    | ',' :: r4 => goObj k r4 ((key, v) :: acc)
                                    | '}' :: r4 => some (((key, v) :: acc).reverse, r4)
                                    | _ => none
                            | _ => none
                    | _ => none
              (goObj (f + 1) cs0 []).map fun (kvs, r) => (.obj kvs, r)
      | cs1 =>
          let (numS, r) := parseJsonNumChars cs1 []
          if numS.isEmpty then none
          else (parseIntCli numS).map fun n => (.num n, r)

private def mjField (j : MiniJson) (k : String) : Option MiniJson :=
  match j with
  | .obj kvs => (kvs.find? (fun pr => pr.1 == k)).map Prod.snd
  | _ => none

private def mjStr : MiniJson → Option String | .str s => some s | _ => none
private def mjInt : MiniJson → Option Int | .num n => some n | _ => none
private def mjNat (j : MiniJson) : Option Nat :=
  (mjInt j).bind fun z => if z ≥ 0 then some z.toNat else none

private def mjIntList : MiniJson → Option (List Int)
  | .arr xs => xs.mapM mjInt
  | _ => none

private def mjIntMat : MiniJson → Option (List (List Int))
  | .arr rows => rows.mapM mjIntList
  | _ => none

private def mjAffTerm (j : MiniJson) : Option AffTerm := do
  let cs ← (mjField j "coeffs").bind mjIntList
  let b ← (mjField j "bias").bind mjInt
  return (cs, b)

private def mjStepCert (j : MiniJson) : Option (List Int × Int) := do
  let ws ← (mjField j "weights").bind mjIntList
  let d ← (mjField j "denom").bind mjInt
  return (ws, d)

def parseLawCertJson (s : String) : Option (String × InductiveLawCert) := do
  let (j, rest) ← parseMiniJson (s.length + 64) s.toList
  if !(skipWsChars rest).isEmpty then none
  let fam ← (mjField j "family").bind mjStr
  match fam with
  | "flux_conservation" =>
      let fn ← (mjField j "fieldName").bind mjStr
      let es ← (mjField j "expectedSum").bind mjNat
      return (fam, .fluxConservation { fieldName := fn, expectedSum := es })
  | "farkas" =>
      let dim ← (mjField j "dim").bind mjNat
      let invArr ← match mjField j "invs" with | some (.arr xs) => some xs | _ => none
      let invs ← invArr.mapM mjAffTerm
      let stepMat ← (mjField j "stepMat").bind mjIntMat
      let stepBias ← (mjField j "stepBias").bind mjIntList
      let law ← (mjField j "law").bind mjAffTerm
      let initState ← (mjField j "initState").bind mjIntList
      let scArr ← match mjField j "stepCerts" with | some (.arr xs) => some xs | _ => none
      let stepCerts ← scArr.mapM mjStepCert
      let lawWeights ← (mjField j "lawWeights").bind mjIntList
      let lawDenom ← (mjField j "lawDenom").bind mjInt
      return (fam, .farkasAffine
        { dim, invs, stepMat, stepBias, law, initState, stepCerts, lawWeights, lawDenom })
  | "sos" =>
      let dim ← (mjField j "dim").bind mjNat
      let P ← (mjField j "P").bind mjIntMat
      let boundV ← (mjField j "boundV").bind mjInt
      let T ← (mjField j "T").bind mjIntMat
      let Q ← (mjField j "Q").bind mjIntMat
      let boundL ← (mjField j "boundL").bind mjInt
      let z0 ← (mjField j "z0").bind mjIntList
      let stepDenom ← (mjField j "stepDenom").bind mjInt
      let stepDiag ← (mjField j "stepDiag").bind mjIntList
      let stepCols ← (mjField j "stepCols").bind mjIntMat
      let lawDenom ← (mjField j "lawDenom").bind mjInt
      let lawScale ← (mjField j "lawScale").bind mjInt
      let lawDiag ← (mjField j "lawDiag").bind mjIntList
      let lawCols ← (mjField j "lawCols").bind mjIntMat
      return (fam, .sosLyapunov
        { dim, P, boundV, T, Q, boundL, z0,
          stepDenom, stepDiag, stepCols, lawDenom, lawScale, lawDiag, lawCols })
  | _ => none

/-- Phase 31 compile-time inductive `law` certificate checker:
    `wrela-oracle check-law-cert --source F --law L (--cert-json J | --cert-file P)` -/
def checkLawCertCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source", flagVal args "--law" with
  | some srcPath, some lawName =>
      let certStr? : Option String ← match flagVal args "--cert-json", flagVal args "--cert-file" with
        | some s, _ => pure (some s)
        | none, some p =>
            let s ← IO.FS.readFile p
            pure (some s)
        | none, none => pure none
      match certStr? with
      | none => usage "check-law-cert --source F --law L (--cert-json J | --cert-file P)"
      | some certStr =>
          let bs ← IO.FS.readBinFile srcPath
          match declLex bs with
          | none =>
              IO.println "{\"ok\":false,\"stage\":\"decl-lex\"}"
              return 1
          | some toks =>
              match declParse toks with
              | none =>
                  IO.println "{\"ok\":false,\"stage\":\"decl-parse\"}"
                  return 1
              | some (prog, _) =>
                  match parseLawCertJson certStr with
                  | none =>
                      IO.println "{\"ok\":false,\"accepted\":false,\"stage\":\"cert-parse\"}"
                      return 1
                  | some (fam, cert) =>
                      let accepted := checkInductiveLawCert prog lawName cert
                      let elidedCount :=
                        if accepted then (elideProvedLaw prog lawName cert).items.length
                        else prog.items.length
                      IO.println ("{\"ok\":true,\"accepted\":" ++ boolStr accepted ++
                        ",\"world\":\"" ++ escapeJson prog.name ++
                        "\",\"law\":\"" ++ escapeJson lawName ++
                        "\",\"family\":\"" ++ escapeJson fam ++
                        "\",\"origItems\":" ++ toString prog.items.length ++
                        ",\"elidedItems\":" ++ toString elidedCount ++ "}")
                      return (if accepted then 0 else 2)
  | _, _ =>
      usage "check-law-cert --source F --law L (--cert-json J | --cert-file P)"

private def intListJsonCli (xs : List Int) : String :=
  "[" ++ String.intercalate "," (xs.map toString) ++ "]"

private def intMatJsonCli (m : List (List Int)) : String :=
  "[" ++ String.intercalate "," (m.map intListJsonCli) ++ "]"

def declLawProblemJson : DeclLawProblem → String
  | .farkas lawName dim stepMat stepBias initState (lawCoeffs, lawBias) =>
      "{\"kind\":\"farkas\",\"law\":\"" ++ escapeJson lawName ++
      "\",\"dim\":" ++ toString dim ++
      ",\"stepMat\":" ++ intMatJsonCli stepMat ++
      ",\"stepBias\":" ++ intListJsonCli stepBias ++
      ",\"initState\":" ++ intListJsonCli initState ++
      ",\"lawCoeffs\":" ++ intListJsonCli lawCoeffs ++
      ",\"lawBias\":" ++ toString lawBias ++ "}"
  | .sos lawName dim T z0 Q boundL =>
      "{\"kind\":\"sos\",\"law\":\"" ++ escapeJson lawName ++
      "\",\"dim\":" ++ toString dim ++
      ",\"T\":" ++ intMatJsonCli T ++
      ",\"z0\":" ++ intListJsonCli z0 ++
      ",\"Q\":" ++ intMatJsonCli Q ++
      ",\"boundL\":" ++ toString boundL ++ "}"

/-- Phase 31 automatic static `law` prover for `.Wrela 2.0` worlds:
    `wrela-oracle prove-laws --source F` -/
def proveLawsCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | some srcPath =>
      let bs ← IO.FS.readBinFile srcPath
      match declLex bs with
      | none =>
          IO.println "{\"ok\":false,\"stage\":\"decl-lex\"}"
          return 1
      | some toks =>
          match declParse toks with
          | none =>
              IO.println "{\"ok\":false,\"stage\":\"decl-parse\"}"
              return 1
          | some (prog, _) =>
              if !checkDeclProg prog then
                IO.println "{\"ok\":false,\"stage\":\"check-decl\"}"
                return 1
              else
                let results := autoProveFluxLaws prog
                let provedNames := results.filterMap fun (nm, c?) =>
                  if c?.isSome then some nm else none
                let problems := (extractLawProblems prog).filter fun pr =>
                  let nm := match pr with | .farkas n .. => n | .sos n .. => n
                  !provedNames.contains nm
                let lawObjs := results.map fun (nm, cert?) =>
                  match cert? with
                  | some c =>
                      "{\"law\":\"" ++ escapeJson nm ++
                      "\",\"proved\":true,\"status\":\"PROVED ∀ t ∈ ℕ\",\"family\":\"flux_conservation\"" ++
                      ",\"fieldName\":\"" ++ escapeJson c.fieldName ++
                      "\",\"expectedSum\":" ++ toString c.expectedSum ++ "}"
                  | none =>
                      "{\"law\":\"" ++ escapeJson nm ++
                      "\",\"proved\":false,\"status\":\"RUNTIME-DST\"}"
                let provedCnt := (results.filter (fun r => r.2.isSome)).length
                IO.println ("{\"ok\":true,\"world\":\"" ++ escapeJson prog.name ++
                  "\",\"totalLaws\":" ++ toString results.length ++
                  ",\"provedLaws\":" ++ toString provedCnt ++
                  ",\"laws\":[" ++ String.intercalate "," lawObjs ++
                  "],\"lawProblems\":[" ++ String.intercalate "," (problems.map declLawProblemJson) ++ "]}")
                return 0
  | none =>
      usage "prove-laws --source F"

/-- Phase 31 certified $O(1)$-memory reversible adjoint compiler:
    `wrela-oracle lower-adjoint --source F [--loss P] [--out W] [--wgsl-out G]` -/
def lowerAdjointCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | some srcPath =>
      let lossProbe? := flagVal args "--loss"
      let bs ← IO.FS.readBinFile srcPath
      match declLex bs with
      | none =>
          IO.println "{\"ok\":false,\"stage\":\"decl-lex\"}"
          return 1
      | some toks =>
          match declParse toks with
          | none =>
              IO.println "{\"ok\":false,\"stage\":\"decl-parse\"}"
              return 1
          | some (prog, _) =>
              match lowerReversibleAdjointAuto prog lossProbe? with
              | none =>
                  IO.println "{\"ok\":true,\"accepted\":false,\"stage\":\"lower-adjoint\",\"reason\":\"world or requested loss probe is not in certified reversible linear/affine AD fragment\"}"
                  return 2
              | some (L, adProg, cp) =>
                  let wasmBytes := compileDevLayoutBytes L false cp
                  match compileWgslLayout L cp with
                  | some wgslShader =>
                      let wasmAudit := passesBinaryAudit wasmBytes
                      let wgslText := emitWgslText wgslShader "step_adjoint"
                      let wgslAudit := wgslZeroFloatAudit wgslShader && wgslTextZeroFloatAudit wgslText
                      if !wasmAudit || !wgslAudit then
                        IO.println "{\"ok\":false,\"accepted\":false,\"stage\":\"audit-adjoint\"}"
                        return 1
                      else
                        match flagVal args "--out" with
                        | some outP => IO.FS.writeBinFile outP wasmBytes
                        | none => pure ()
                        match flagVal args "--wgsl-out" with
                        | some wgslP => IO.FS.writeFile wgslP wgslText
                        | none => pure ()
                        let intArrJson (xs : List Int) : String :=
                          "[" ++ String.intercalate "," (xs.map toString) ++ "]"
                        IO.println ("{\"ok\":true,\"accepted\":true,\"world\":\"" ++ escapeJson prog.name ++
                          "\",\"nState\":" ++ toString adProg.nState ++
                          ",\"nParam\":" ++ toString adProg.nParam ++
                          ",\"opsCount\":" ++ toString adProg.ops.length ++
                          ",\"initState\":" ++ intArrJson adProg.initState ++
                          ",\"initParams\":" ++ intArrJson adProg.initParams ++
                          ",\"lossWeights\":" ++ intArrJson adProg.lossWeights ++
                          ",\"stateBytes\":" ++ toString L.stateBytes ++
                          ",\"inputBytes\":" ++ toString L.inputBytes ++
                          ",\"tableBytes\":" ++ toString L.tableBytes ++
                          ",\"outputBytes\":" ++ toString L.outputBytes ++
                          ",\"evalBytes\":" ++ toString L.evalBytes ++
                          ",\"scratchBytes\":" ++ toString L.scratchBytes ++
                          ",\"wasmBytes\":" ++ toString wasmBytes.size ++
                          ",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                          ",\"passesBinaryAudit\":true,\"wgslZeroFloatAudit\":true}")
                        return 0
                  | none =>
                      IO.println "{\"ok\":false,\"accepted\":false,\"stage\":\"compile-adjoint\"}"
                      return 1
  | none =>
      usage "lower-adjoint --source F [--loss P] [--out W] [--wgsl-out G]"


end WrelaSpec
