import WrelaSpec.OracleCore

namespace WrelaSpec

/-! ## IO layer -/

def readFileBytes (path : String) : IO (Option ByteArray) := do
  try
    return some (← IO.FS.readBinFile path)
  catch _ =>
    return none

def usage (cmd : String) : IO UInt32 := do
  IO.eprintln ("usage: wrela-oracle " ++ cmd)
  IO.Process.exit 2

def genCmd (args : List String) : IO UInt32 := do
  match flagVal args "--seed" >>= parseNat,
      flagVal args "--count" >>= parseNat,
      flagVal args "--depth" >>= parseNat with
  | some seed, some count, some depth =>
      if 10000 < depth then
        usage "gen --seed N --count K --depth D (depth ≤ 10000)"
      else do
      (List.range count).forM
        (fun i => IO.println (genLine (seed + i) depth))
      return 0
  | _, _, _ => usage "gen --seed N --count K --depth D"

def evalCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source", flagVal args "--state",
      flagVal args "--input" with
  | some sp, some stp, some ip => do
      let s ← readFileBytes sp
      let st ← readFileBytes stp
      let ib ← readFileBytes ip
      match s, st, ib with
      | some source, some state, some input => do
          let fuel := match flagVal args "--fuel" with
            | none => comptimeFuel
            | some fs => (parseNat fs).getD comptimeFuel
          match evalPipeline source state input fuel
              (flagVal args "--fn") with
          | some out =>
              IO.println (evalJson out)
              return 0
          | none =>
              IO.println "{\"ok\":false,\"stage\":\"pipeline\"}"
              IO.Process.exit 1
      | _, _, _ => do
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          IO.Process.exit 1
  | _, _, _ =>
      usage "eval --source F --state S --input I [--fuel N] [--fn NAME]"

def parseCheckCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | some sp => do
      match ← readFileBytes sp with
      | some source =>
          let ok := parseCheck source
          IO.println ("{\"ok\":" ++ boolStr ok ++ "}")
          IO.Process.exit (if ok then 0 else 1)
      | none => do
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          IO.Process.exit 1
  | none => usage "parse-check --source F"

def verifyCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source", flagVal args "--wasm",
      flagVal args "--fn" with
  | some sp, some wp, some fn => do
      let s ← readFileBytes sp
      let w ← readFileBytes wp
      match s, w with
      | some source, some wasm => do
          let (ok, mode) := verifyPipeline source wasm fn
          IO.println ("{\"ok\":" ++ boolStr ok ++ ",\"mode\":\"" ++
            mode ++ "\",\"fn\":\"" ++ escapeJson fn ++ "\"}")
          IO.Process.exit (if ok then 0 else 1)
      | _, _ => do
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          IO.Process.exit 1
  | _, _, _ => usage "verify --source F --wasm M --fn NAME"

def hasFlag (args : List String) (flag : String) : Bool :=
  args.any (fun a => a == flag)

def layoutJson (L : MemoryLayout) : String :=
  "{\"stateBytes\":" ++ toString L.stateBytes ++
  ",\"inputBytes\":" ++ toString L.inputBytes ++
  ",\"tableBytes\":" ++ toString L.tableBytes ++
  ",\"outputBytes\":" ++ toString L.outputBytes ++
  ",\"evalBytes\":" ++ toString L.evalBytes ++
  ",\"scratchBytes\":" ++ toString L.scratchBytes ++ "}"

def tunePassJson (p : TunePass) : String :=
  match p.arg with
  | none => "{\"name\":\"" ++ escapeJson p.name ++ "\"}"
  | some n => "{\"name\":\"" ++ escapeJson p.name ++ "\",\"arg\":" ++ toString n ++ "}"

def tuneEntryJson (e : TuneEntry) : String :=
  "{\"target\":\"" ++ escapeJson e.target ++
  "\",\"passes\":[" ++ String.intercalate "," (e.passes.map tunePassJson) ++ "]}"

def tuneDeclsJson (ts : List TuneDecl) : String :=
  "[" ++ String.intercalate "," (ts.map fun td =>
    "{\"name\":\"" ++ escapeJson td.name ++
    "\",\"entries\":[" ++ String.intercalate "," (td.entries.map tuneEntryJson) ++ "]}") ++ "]"

/-- Render a list of strings as a JSON string array. -/
def jsonStrArray (xs : List String) : String :=
  "[" ++ String.intercalate "," (xs.map (fun s => "\"" ++ escapeJson s ++ "\"")) ++ "]"

/-- Render `LowerTags` metadata as JSON for Phase 25 automatic `wrela-tune` dispatch. -/
def lowerTagsJson (t : LowerTags) : String :=
  "{\"worldName\":\"" ++ escapeJson t.worldName ++
  "\",\"shapes\":" ++ jsonStrArray t.shapes ++
  ",\"cortices\":" ++ jsonStrArray t.cortices ++
  ",\"dynamics\":" ++ jsonStrArray t.dynamics ++
  ",\"laws\":" ++ jsonStrArray t.laws ++
  ",\"probes\":" ++ jsonStrArray t.probes ++
  ",\"steps\":" ++ jsonStrArray t.steps ++
  ",\"localityRadius\":" ++ toString t.localityRadius ++
  ",\"landauerRewind\":" ++ boolStr t.landauerRewind ++
  ",\"parallelCommutative\":" ++ boolStr t.parallelCommutative ++ "}"

def compileCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | none => usage "compile --source F [--out W] [--wgsl-out G] [--trace T | --trace-file TF | --target wasm|wgsl|both|CPU [--kernel K]] [--entry E] [--strict-prod] [--hot-kernel K1,K2] [--internal-core-ir]"
  | some sp => do
      let strictProd := hasFlag args "--strict-prod"
      let internalCoreIr := hasFlag args "--internal-core-ir"
      let hotKernels : List String :=
        match flagVal args "--hot-kernel" with
        | none => []
        | some s => (s.splitOn ",").filter (fun nm => !nm.isEmpty)
      let s ← readFileBytes sp
      match s with
      | none => do
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          IO.Process.exit 1
      | some source => do
          let targetFlag := flagVal args "--target"
          let isBackendTarget := match targetFlag with
            | none | some "wasm" | some "wgsl" | some "both" => true
            | _ => false
          if !internalCoreIr then do
            -- Phase 25 default: strictly declarative `.Wrela 2.0` surface only.
            if !isBackendTarget || (flagVal args "--kernel").isSome then do
              IO.println "{\"ok\":false,\"stage\":\"args\",\"hint\":\"CPU --target/--kernel schedules require --internal-core-ir\"}"
              IO.Process.exit 1
            let traceOpt ←
              match flagVal args "--trace", flagVal args "--trace-file" with
              | some tStr, _ =>
                  match parseRewriteTrace tStr with
                  | some tr => pure (some tr)
                  | none => pure none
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
                match compileDeclSource source tr strictProd hotKernels with
                | none => do
                    IO.println ("{\"ok\":false,\"stage\":\"decl-compile\",\"strictProd\":" ++
                      boolStr strictProd ++
                      ",\"hint\":\"declarative .Wrela 2.0 required by default; pass --internal-core-ir for raw CoreAST\"}")
                    IO.Process.exit 1
                | some out => do
                    let tgtStr := targetFlag.getD "wasm"
                    let modeStr := match out.mode with
                      | .optimized => "optimized"
                      | .fallbackDev => "fallback_dev"
                    let entryFn := (flagVal args "--entry").getD "step_world"
                    let wgslText := emitWgslText out.wgsl entryFn
                    let bs := byteList out.wasm
                    let wgslAudited := wgslZeroFloatAudit out.wgsl
                    let mut extra := ""
                    if tgtStr == "wgsl" then do
                      match flagVal args "--wgsl-out", flagVal args "--out" with
                      | some gp, _ =>
                          IO.FS.writeFile gp wgslText
                          extra := ",\"out\":\"" ++ escapeJson gp ++ "\",\"wgslOut\":\"" ++ escapeJson gp ++ "\""
                      | none, some op =>
                          IO.FS.writeFile op wgslText
                          extra := ",\"out\":\"" ++ escapeJson op ++ "\",\"wgslOut\":\"" ++ escapeJson op ++ "\""
                      | none, none =>
                          extra := ",\"wgsl\":\"" ++ escapeJson wgslText ++ "\""
                    else if tgtStr == "both" then do
                      let wasmField ← match flagVal args "--out" with
                        | some op => do
                            IO.FS.writeBinFile op out.wasm
                            pure (",\"out\":\"" ++ escapeJson op ++ "\"")
                        | none => pure (",\"wasmHex\":\"" ++ hexEncode bs ++ "\"")
                      let wgslField ← match flagVal args "--wgsl-out" with
                        | some gp => do
                            IO.FS.writeFile gp wgslText
                            pure (",\"wgslOut\":\"" ++ escapeJson gp ++ "\"")
                        | none => pure (",\"wgsl\":\"" ++ escapeJson wgslText ++ "\"")
                      extra := wasmField ++ wgslField
                    else do
                      let wasmField ← match flagVal args "--out" with
                        | some op => do
                            IO.FS.writeBinFile op out.wasm
                            pure (",\"out\":\"" ++ escapeJson op ++ "\"")
                        | none => pure (",\"wasmHex\":\"" ++ hexEncode bs ++ "\"")
                      let wgslField ← match flagVal args "--wgsl-out" with
                        | some gp => do
                            IO.FS.writeFile gp wgslText
                            pure (",\"wgslOut\":\"" ++ escapeJson gp ++ "\"")
                        | none => pure ""
                      extra := wasmField ++ wgslField
                    IO.println ("{\"ok\":true,\"surface\":\"declarative\",\"world\":\"" ++
                      escapeJson out.worldName ++ "\",\"target\":\"" ++ escapeJson tgtStr ++
                      "\",\"mode\":\"" ++ modeStr ++ "\",\"entryFn\":\"" ++ escapeJson entryFn ++
                      "\",\"layout\":" ++ layoutJson out.layout ++
                      ",\"wasmBytes\":" ++ toString bs.length ++
                      ",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                      ",\"wgslZeroFloatAudit\":" ++ boolStr wgslAudited ++
                      ",\"tags\":" ++ lowerTagsJson out.tags ++
                      ",\"tunes\":" ++ tuneDeclsJson out.tunes ++ extra ++ "}")
                    return 0
          -- Explicit `--internal-core-ir` opt-in: Phase 1–21 imperative CoreAST path.
          let hasTrace := (flagVal args "--trace").isSome || (flagVal args "--trace-file").isSome
          let hasTarget := (flagVal args "--target").isSome
          let hasKernel := (flagVal args "--kernel").isSome
          if (hasTarget && hasTrace) || (hasKernel && !hasTarget) then do
            IO.println "{\"ok\":false,\"stage\":\"args\"}"
            IO.Process.exit 1
          -- Optional explicit Lean per-target schedule lookup (`--target <cpu> --kernel <name>`).
          let targetRes ←
            match flagVal args "--target" with
            | none => pure (some (none : Option (CpuTarget × String)))
            | some tName =>
                match CpuTarget.ofString tName, flagVal args "--kernel" with
                | some tgt, some kn => pure (some (some (tgt, kn)))
                | _, _ => pure none
          match targetRes with
          | none => do
              IO.println "{\"ok\":false,\"stage\":\"target-parse\"}"
              IO.Process.exit 1
          | some (some (tgt, kn)) => do
              let outOpt :=
                match oraclePipeline source with
                | none => none
                | some (prog, tableBytes) =>
                    compileWithSchedule { prog with tableBytes := tableBytes }
                      defaultTargetSchedules tgt kn strictProd
              match outOpt with
              | none => do
                  IO.println ("{\"ok\":false,\"stage\":\"compile\",\"target\":\"" ++
                    escapeJson tgt.name ++ "\",\"kernel\":\"" ++ escapeJson kn ++
                    "\",\"strictProd\":" ++ boolStr strictProd ++ "}")
                  IO.Process.exit 1
              | some out => do
                  let modeStr := match out.mode with
                    | .optimized => "optimized"
                    | .fallbackDev => "fallback_dev"
                  let bs := byteList out.wasm
                  match flagVal args "--out" with
                  | some outPath => do
                      IO.FS.writeBinFile outPath out.wasm
                      IO.println ("{\"ok\":true,\"surface\":\"internal_core_ir\",\"mode\":\"" ++ modeStr ++
                        "\",\"target\":\"" ++ escapeJson tgt.name ++
                        "\",\"kernel\":\"" ++ escapeJson kn ++
                        "\",\"wasmBytes\":" ++ toString bs.length ++
                        ",\"out\":\"" ++ escapeJson outPath ++ "\"}")
                      return 0
                  | none => do
                      IO.println ("{\"ok\":true,\"surface\":\"internal_core_ir\",\"mode\":\"" ++ modeStr ++
                        "\",\"target\":\"" ++ escapeJson tgt.name ++
                        "\",\"kernel\":\"" ++ escapeJson kn ++
                        "\",\"wasmBytes\":" ++ toString bs.length ++
                        ",\"wasmHex\":\"" ++ hexEncode bs ++ "\"}")
                      return 0
          | some none => do
              let traceOpt ←
                match flagVal args "--trace", flagVal args "--trace-file" with
                | some tStr, _ =>
                    match parseRewriteTrace tStr with
                    | some tr => pure (some (some tr))
                    | none => pure none
                | none, some tf => do
                    match ← readFileBytes tf with
                    | none => pure none
                    | some bs =>
                        let txt := String.ofList ((byteList bs).map (fun b => Char.ofNat b.toNat))
                        match parseRewriteTrace txt with
                        | some tr => pure (some (some tr))
                        | none => pure none
                | none, none => pure (some none)
              match traceOpt with
              | none => do
                  IO.println "{\"ok\":false,\"stage\":\"trace-parse\"}"
                  IO.Process.exit 1
              | some tr? => do
                  match compileSourceProd source tr? strictProd hotKernels with
                  | none => do
                      IO.println ("{\"ok\":false,\"stage\":\"compile\",\"strictProd\":" ++
                        boolStr strictProd ++ "}")
                      IO.Process.exit 1
                  | some out => do
                      let modeStr := match out.mode with
                        | .optimized => "optimized"
                        | .fallbackDev => "fallback_dev"
                      let bs := byteList out.wasm
                      match flagVal args "--out" with
                      | some outPath => do
                          IO.FS.writeBinFile outPath out.wasm
                          IO.println ("{\"ok\":true,\"surface\":\"internal_core_ir\",\"mode\":\"" ++ modeStr ++
                            "\",\"wasmBytes\":" ++ toString bs.length ++
                            ",\"out\":\"" ++ escapeJson outPath ++ "\"}")
                          return 0
                      | none => do
                          IO.println ("{\"ok\":true,\"surface\":\"internal_core_ir\",\"mode\":\"" ++ modeStr ++
                            "\",\"wasmBytes\":" ++ toString bs.length ++
                            ",\"wasmHex\":\"" ++ hexEncode bs ++ "\"}")
                          return 0

def exportRulesCmd : IO UInt32 := do
  IO.println exportRewriteCatalogJson
  return 0

def exportRvsdgCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | none => usage "export-rvsdg --source F [--internal-core-ir]"
  | some sp => do
      let internalCoreIr := hasFlag args "--internal-core-ir"
      match ← readFileBytes sp with
      | none => do
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          IO.Process.exit 1
      | some source => do
          if !internalCoreIr then do
            match declLex source with
            | none => do
                IO.println "{\"ok\":false,\"stage\":\"decl-lex\"}"
                IO.Process.exit 1
            | some toks => do
                match declParse toks with
                | none => do
                    IO.println "{\"ok\":false,\"stage\":\"decl-parse\"}"
                    IO.Process.exit 1
                | some (prog, _) => do
                    match lowerDecl prog with
                    | none => do
                        IO.println "{\"ok\":false,\"stage\":\"lower-decl\"}"
                        IO.Process.exit 1
                    | some res => do
                        let baseJson := exportRvsdgJson (lowerProg res.core)
                        let metaJson :=
                          ",\"declMeta\":{\"world\":\"" ++ escapeJson prog.name ++
                          "\",\"layout\":" ++ layoutJson res.layout ++
                          ",\"tags\":" ++ lowerTagsJson res.tags ++
                          ",\"tunes\":" ++ tuneDeclsJson (extractTuneDecls prog) ++ "}}"
                        let cs := baseJson.toList
                        let trimmed := if baseJson.endsWith "}" then String.ofList cs.dropLast else baseJson
                        IO.println (trimmed ++ metaJson)
                        return 0
          else do
            match oraclePipeline source with
            | none => do
                IO.println "{\"ok\":false,\"stage\":\"pipeline\"}"
                IO.Process.exit 1
            | some (prog, tableBytes) => do
                let prog' := { prog with tableBytes := tableBytes }
                IO.println (exportRvsdgJson (lowerProg prog'))
                return 0

/-- Format a 64-bit unsigned integer as 16 lowercase hex digits. -/
def hexU64 (n : Nat) : String :=
  let rec go (k : Nat) (v : Nat) (acc : List Char) : List Char :=
    match k with
    | 0 => acc
    | k' + 1 => go k' (v / 16) (hexDigit (v % 16) :: acc)
  String.ofList (go 16 n [])

def godelCheckCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source", flagVal args "--trace" with
  | some sp, some trStr => do
      match ← readFileBytes sp with
      | none => do
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          IO.Process.exit 1
      | some source => do
          match oraclePipeline source with
          | none => do
              IO.println "{\"ok\":false,\"stage\":\"pipeline\"}"
              IO.Process.exit 1
          | some (prog, tableBytes) => do
              let cur : CoreProg := { prog with tableBytes := tableBytes }
              match parseRewriteTrace trStr with
              | none => do
                  IO.println "{\"ok\":false,\"stage\":\"trace-parse\"}"
                  IO.Process.exit 1
              | some tr => do
                  let fg := (flagVal args "--floor-guard").getD ""
                  let en := (flagVal args "--entry").getD ""
                  let ec := (flagVal args "--energy-fn").getD ""
                  let maxE := ((flagVal args "--max-erased").bind parseNat).getD 0
                  let constraint : LayerAConstraint :=
                    { floorGuardFn := fg
                      entryFn := en
                      requireFloorBeforeOutput := fg != ""
                      energyConservedFn := ec
                      maxErasedBits := maxE
                      requiredTablePrefix := [] }
                  match godelSwitchCheck cur tr constraint with
                  | none => do
                      IO.println "{\"ok\":false,\"stage\":\"godel-reject\"}"
                      IO.Process.exit 1
                  | some cand => do
                      let wasm := compileDevLayoutBytes MemoryLayout.defaultMicro true cand
                      let bs := byteList wasm
                      match flagVal args "--out" with
                      | some outPath => do
                          IO.FS.writeBinFile outPath wasm
                          IO.println ("{\"ok\":true,\"mode\":\"godel_verified\",\"wasmBytes\":" ++
                            toString bs.length ++ ",\"out\":\"" ++ escapeJson outPath ++ "\"}")
                          return 0
                      | none => do
                          IO.println ("{\"ok\":true,\"mode\":\"godel_verified\",\"wasmBytes\":" ++
                            toString bs.length ++ ",\"wasmHex\":\"" ++ hexEncode bs ++ "\"}")
                          return 0
  | _, _ => usage "godel-check --source F --trace TR [--floor-guard G] [--entry E] [--energy-fn M] [--max-erased N] [--out W]"

def compileWgslCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | none => usage "compile-wgsl --source F [--entry E] [--trace TR | --trace-file TF] [--strict-prod] [--hot-kernel K1,K2] [--out W] [--internal-core-ir]"
  | some sp => do
      let internalCoreIr := hasFlag args "--internal-core-ir"
      let strictProd := hasFlag args "--strict-prod"
      let hotKernels : List String :=
        match flagVal args "--hot-kernel" with
        | none => []
        | some s => (s.splitOn ",").filter (fun nm => !nm.isEmpty)
      match ← readFileBytes sp with
      | none => do
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          IO.Process.exit 1
      | some source => do
          if !internalCoreIr then do
            let traceStrOpt ←
              match flagVal args "--trace-file" with
              | some tfp => do
                  match ← readFileBytes tfp with
                  | some bs => pure (some (String.ofList ((byteList bs).map (fun b => Char.ofNat b.toNat))))
                  | none => do
                      IO.println "{\"ok\":false,\"stage\":\"trace-io\"}"
                      IO.Process.exit 1
              | none => pure (flagVal args "--trace")
            let tr ← match traceStrOpt with
              | none => pure []
              | some trStr =>
                  match parseRewriteTrace trStr with
                  | some t => pure t
                  | none => do
                      IO.println "{\"ok\":false,\"stage\":\"trace-parse\"}"
                      IO.Process.exit 1
            match compileDeclSource source tr strictProd hotKernels with
            | none => do
                IO.println ("{\"ok\":false,\"stage\":\"decl-compile-wgsl\",\"strictProd\":" ++
                  boolStr strictProd ++
                  ",\"hint\":\"declarative .Wrela 2.0 required by default; pass --internal-core-ir for raw CoreAST\"}")
                IO.Process.exit 1
            | some out => do
                let sh := out.wgsl
                let entryFnReq := (flagVal args "--entry").getD ""
                let resolvedEntry := if !entryFnReq.isEmpty then entryFnReq else "step_world"
                let wgslText := emitWgslText sh resolvedEntry
                let audited := wgslZeroFloatAudit sh
                let modeStr := match out.mode with | .optimized => "optimized" | .fallbackDev => "fallback_dev"
                match flagVal args "--out" with
                | some outPath => do
                    IO.FS.writeFile outPath wgslText
                    IO.println ("{\"ok\":true,\"surface\":\"declarative\",\"world\":\"" ++
                      escapeJson out.worldName ++ "\",\"mode\":\"" ++ modeStr ++
                      "\",\"layout\":" ++ layoutJson out.layout ++
                      ",\"wgslZeroFloatAudit\":" ++ boolStr audited ++
                      ",\"entryFn\":\"" ++ escapeJson resolvedEntry ++
                      "\",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                      ",\"fnCount\":" ++ toString sh.fns.length ++
                      ",\"bindings\":" ++ toString sh.bindings.length ++
                      ",\"tags\":" ++ lowerTagsJson out.tags ++
                      ",\"tunes\":" ++ tuneDeclsJson out.tunes ++
                      ",\"out\":\"" ++ escapeJson outPath ++ "\"}")
                    return 0
                | none => do
                    IO.println ("{\"ok\":true,\"surface\":\"declarative\",\"world\":\"" ++
                      escapeJson out.worldName ++ "\",\"mode\":\"" ++ modeStr ++
                      "\",\"layout\":" ++ layoutJson out.layout ++
                      ",\"wgslZeroFloatAudit\":" ++ boolStr audited ++
                      ",\"entryFn\":\"" ++ escapeJson resolvedEntry ++
                      "\",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                      ",\"fnCount\":" ++ toString sh.fns.length ++
                      ",\"bindings\":" ++ toString sh.bindings.length ++
                      ",\"tags\":" ++ lowerTagsJson out.tags ++
                      ",\"tunes\":" ++ tuneDeclsJson out.tunes ++
                      ",\"wgsl\":\"" ++ escapeJson wgslText ++ "\"}")
                    return 0
          match oraclePipeline source with
          | none => do
              IO.println "{\"ok\":false,\"stage\":\"pipeline\"}"
              IO.Process.exit 1
          | some (prog, tableBytes) => do
              let cur : CoreProg := { prog with tableBytes := tableBytes }
              let traceStrOpt ←
                match flagVal args "--trace-file" with
                | some tfp => do
                    match ← readFileBytes tfp with
                    | some bs => pure (some (String.ofList ((byteList bs).map (fun b => Char.ofNat b.toNat))))
                    | none => do
                        IO.println "{\"ok\":false,\"stage\":\"trace-io\"}"
                        IO.Process.exit 1
                | none => pure (flagVal args "--trace")
              let finalProg ←
                match traceStrOpt with
                | none => pure cur
                | some trStr =>
                    match parseRewriteTrace trStr with
                    | none => do
                        IO.println "{\"ok\":false,\"stage\":\"trace-parse\"}"
                        IO.Process.exit 1
                    | some tr =>
                        match replayRewrites (lowerProg cur) tr with
                        | none => do
                            IO.println "{\"ok\":false,\"stage\":\"trace-replay\"}"
                            IO.Process.exit 1
                        | some r' =>
                            let cand := { liftProg r' with tableBytes := tableBytes }
                            match compileProdLayout MemoryLayout.defaultMicro cur (some (cand, tr)) true [] with
                            | some out => pure out.core
                            | none => do
                                IO.println "{\"ok\":false,\"stage\":\"prod-reject\"}"
                                IO.Process.exit 1
              match compileWgsl finalProg with
              | none => do
                  IO.println "{\"ok\":false,\"stage\":\"compile-wgsl\"}"
                  IO.Process.exit 1
              | some sh => do
                  let entryFnReq := (flagVal args "--entry").getD ""
                  let resolvedEntry :=
                    if !entryFnReq.isEmpty then entryFnReq
                    else match sh.fns.find? (fun f => f.kind == .step) with
                      | some f => f.name
                      | none => match sh.fns.head? with
                        | some f => f.name
                        | none => ""
                  let wgslText := emitWgslText sh resolvedEntry
                  let audited := wgslZeroFloatAudit sh
                  match flagVal args "--out" with
                  | some outPath => do
                      IO.FS.writeFile outPath wgslText
                      IO.println ("{\"ok\":true,\"surface\":\"internal_core_ir\",\"wgslZeroFloatAudit\":" ++ boolStr audited ++
                        ",\"entryFn\":\"" ++ escapeJson resolvedEntry ++
                        "\",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                        ",\"fnCount\":" ++ toString sh.fns.length ++
                        ",\"bindings\":" ++ toString sh.bindings.length ++
                        ",\"out\":\"" ++ escapeJson outPath ++ "\"}")
                      return 0
                  | none => do
                      IO.println ("{\"ok\":true,\"surface\":\"internal_core_ir\",\"wgslZeroFloatAudit\":" ++ boolStr audited ++
                        ",\"entryFn\":\"" ++ escapeJson resolvedEntry ++
                        "\",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                        ",\"fnCount\":" ++ toString sh.fns.length ++
                        ",\"bindings\":" ++ toString sh.bindings.length ++
                        ",\"wgsl\":\"" ++ escapeJson wgslText ++ "\"}")
                      return 0


end WrelaSpec
