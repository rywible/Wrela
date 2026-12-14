/-
  WrelaFfi — Phase 32 Zero-Subprocess In-Process C-FFI Entrypoints.

  IMPORTANT TCB BOUNDARY:
  This file intentionally lives OUTSIDE `spec/WrelaSpec/` so that every formal
  specification module under `spec/WrelaSpec/*.lean` remains 100% pure (zero
  `@[export]`, zero `extern`, zero `unsafe`, zero `partial`, verified by
  `spec/check-axioms.sh`).

  Every function here delegates directly to the exact same pure Lean compiler
  functions called by `WrelaSpec.Cli` and `WrelaSpec.EndToEndSound`, guaranteeing
  bit-identical `.wasm` bytes and `.wgsl` text between in-process FFI and the
  standalone `wrela-oracle` subprocess CLI — while returning raw `(metaJson,
  wasmBytes, wgslText)` across C-FFI with zero hex encoding or WGSL JSON escaping.
-/
import WrelaSpec.Cli
import WrelaSpec.EndToEndSound

namespace WrelaFfi

open WrelaSpec

private def parseHotKernels (csv : String) : List String :=
  if csv.isEmpty then []
  else (csv.splitOn ",").filter (fun nm => !nm.isEmpty)

private def modeToStr : ProdMode → String
  | .optimized => "optimized"
  | .fallbackDev => "fallback_dev"

private def intListJsonFfi (xs : List Int) : String :=
  "[" ++ String.intercalate "," (xs.map toString) ++ "]"

private def errTriple (metaJson : String) : String × ByteArray × String :=
  (metaJson, ByteArray.empty, "")

/-- Zero-copy in-process compiler returning `(metaJson, wasmBytes, wgslText)` directly
    matching `wrela-oracle compile` & `wrela-oracle compile-wgsl` bit-for-bit across
    both declarative `.Wrela 2.0` and `--internal-core-ir` sources. -/
@[export wrela_ffi_compile_raw]
def ffiCompileRaw (source : ByteArray) (traceStr : String) (strictProdU8 : UInt8)
    (hotKernelsCsv : String) (entryFn : String) (targetStr : String) (kernelStr : String)
    (internalCoreIrU8 : UInt8) : String × ByteArray × String :=
  let strictProd := strictProdU8 != 0
  let internalCoreIr := internalCoreIrU8 != 0
  let hotKernels := parseHotKernels hotKernelsCsv
  let tgt := if targetStr.isEmpty then "wasm" else targetStr
  if !internalCoreIr then
    let isBackendTarget := tgt == "wasm" || tgt == "wgsl" || tgt == "both"
    if !isBackendTarget || !kernelStr.isEmpty then
      errTriple "{\"ok\":false,\"stage\":\"args\",\"hint\":\"CPU --target/--kernel schedules require --internal-core-ir\"}"
    else
      let traceOpt : Option RewriteTrace :=
        if traceStr.isEmpty then some []
        else parseRewriteTrace traceStr
      match traceOpt with
      | none => errTriple "{\"ok\":false,\"stage\":\"trace-parse\"}"
      | some tr =>
          match compileDeclSource source tr strictProd hotKernels with
          | none =>
              errTriple ("{\"ok\":false,\"stage\":\"decl-compile\",\"strictProd\":" ++ boolStr strictProd ++
                ",\"hint\":\"declarative .Wrela 2.0 required by default; pass --internal-core-ir for raw CoreAST\"}")
          | some out =>
              let modeStr := modeToStr out.mode
              let resolvedEntry := if !entryFn.isEmpty then entryFn else "step_world"
              let wgslText :=
                if tgt == "wasm" then ""
                else if resolvedEntry == "step_world" then out.wgslSource
                else emitWgslText out.wgsl resolvedEntry
              let wasmOut := if tgt == "wgsl" then ByteArray.empty else out.wasm
              let wgslAudited := wgslZeroFloatAudit out.wgsl
              let metaJson :=
                "{\"ok\":true,\"surface\":\"declarative\",\"world\":\"" ++
                escapeJson out.worldName ++ "\",\"target\":\"" ++ escapeJson tgt ++
                "\",\"mode\":\"" ++ modeStr ++ "\",\"entryFn\":\"" ++ escapeJson resolvedEntry ++
                "\",\"layout\":" ++ layoutJson out.layout ++
                ",\"wasmBytes\":" ++ toString out.wasm.size ++
                ",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                ",\"wgslZeroFloatAudit\":" ++ boolStr wgslAudited ++
                ",\"fnCount\":" ++ toString out.wgsl.fns.length ++
                ",\"bindings\":" ++ toString out.wgsl.bindings.length ++
                ",\"tags\":" ++ lowerTagsJson out.tags ++
                ",\"tunes\":" ++ tuneDeclsJson out.tunes ++ "}"
              (metaJson, wasmOut, wgslText)
  else
    -- Explicit `--internal-core-ir` opt-in (Phase 1–21 imperative CoreAST path).
    if tgt == "wgsl" then
      match oraclePipeline source with
      | none => errTriple "{\"ok\":false,\"stage\":\"pipeline\"}"
      | some (prog, tableBytes) =>
          let cur : CoreProg := { prog with tableBytes := tableBytes }
          let finalProgOpt : Option (CoreProg ⊕ String) :=
            if traceStr.isEmpty then some (.inl cur)
            else
              match parseRewriteTrace traceStr with
              | none => some (.inr "trace-parse")
              | some tr =>
                  match replayRewrites (lowerProg cur) tr with
                  | none => some (.inr "trace-replay")
                  | some r' =>
                      let cand := { liftProg r' with tableBytes := tableBytes }
                      match compileProdLayout MemoryLayout.defaultMicro cur (some (cand, tr)) true [] with
                      | some out => some (.inl out.core)
                      | none => some (.inr "prod-reject")
          match finalProgOpt with
          | some (.inr stage) => errTriple ("{\"ok\":false,\"stage\":\"" ++ stage ++ "\"}")
          | none => errTriple "{\"ok\":false,\"stage\":\"compile-wgsl\"}"
          | some (.inl finalProg) =>
              match compileWgsl finalProg with
              | none => errTriple "{\"ok\":false,\"stage\":\"compile-wgsl\"}"
              | some sh =>
                  let resolvedEntry :=
                    if !entryFn.isEmpty then entryFn
                    else match sh.fns.find? (fun f => f.kind == .step) with
                      | some f => f.name
                      | none => match sh.fns.head? with
                        | some f => f.name
                        | none => ""
                  let wgslText := emitWgslText sh resolvedEntry
                  let audited := wgslZeroFloatAudit sh
                  let metaJson :=
                    "{\"ok\":true,\"surface\":\"internal_core_ir\",\"wgslZeroFloatAudit\":" ++ boolStr audited ++
                    ",\"entryFn\":\"" ++ escapeJson resolvedEntry ++
                    "\",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                    ",\"fnCount\":" ++ toString sh.fns.length ++
                    ",\"bindings\":" ++ toString sh.bindings.length ++ "}"
                  (metaJson, ByteArray.empty, wgslText)
    else if tgt != "wasm" && tgt != "both" then
      if !traceStr.isEmpty || kernelStr.isEmpty then
        errTriple "{\"ok\":false,\"stage\":\"args\"}"
      else
        match CpuTarget.ofString tgt with
        | none => errTriple "{\"ok\":false,\"stage\":\"target-parse\"}"
        | some cpuTgt =>
            let outOpt :=
              match oraclePipeline source with
              | none => none
              | some (prog, tableBytes) =>
                  compileWithSchedule { prog with tableBytes := tableBytes }
                    defaultTargetSchedules cpuTgt kernelStr strictProd
            match outOpt with
            | none =>
                errTriple ("{\"ok\":false,\"stage\":\"compile\",\"target\":\"" ++
                  escapeJson cpuTgt.name ++ "\",\"kernel\":\"" ++ escapeJson kernelStr ++
                  "\",\"strictProd\":" ++ boolStr strictProd ++ "}")
            | some out =>
                let metaJson :=
                  "{\"ok\":true,\"surface\":\"internal_core_ir\",\"mode\":\"" ++ modeToStr out.mode ++
                  "\",\"target\":\"" ++ escapeJson cpuTgt.name ++
                  "\",\"kernel\":\"" ++ escapeJson kernelStr ++
                  "\",\"wasmBytes\":" ++ toString out.wasm.size ++ "}"
                (metaJson, out.wasm, "")
    else
      if !kernelStr.isEmpty then
        errTriple "{\"ok\":false,\"stage\":\"args\"}"
      else
        let trOpt : Option (Option RewriteTrace) :=
          if traceStr.isEmpty then some none
          else (parseRewriteTrace traceStr).map some
        match trOpt with
        | none => errTriple "{\"ok\":false,\"stage\":\"trace-parse\"}"
        | some tr? =>
            match compileSourceProd source tr? strictProd hotKernels with
            | none =>
                errTriple ("{\"ok\":false,\"stage\":\"compile\",\"strictProd\":" ++ boolStr strictProd ++ "}")
            | some out =>
                let (wgslText, extraMeta) :=
                  if tgt == "both" then
                    match compileWgsl out.core with
                    | none => ("", "")
                    | some sh =>
                        let resolvedEntry :=
                          if !entryFn.isEmpty then entryFn
                          else match sh.fns.find? (fun f => f.kind == .step) with
                            | some f => f.name
                            | none => match sh.fns.head? with
                              | some f => f.name
                              | none => ""
                        let txt := emitWgslText sh resolvedEntry
                        (txt, ",\"entryFn\":\"" ++ escapeJson resolvedEntry ++
                          "\",\"wgslZeroFloatAudit\":" ++ boolStr (wgslZeroFloatAudit sh) ++
                          ",\"wgslBytes\":" ++ toString txt.utf8ByteSize)
                  else ("", "")
                let metaJson :=
                  "{\"ok\":true,\"surface\":\"internal_core_ir\",\"mode\":\"" ++ modeToStr out.mode ++
                  "\",\"wasmBytes\":" ++ toString out.wasm.size ++ extraMeta ++ "}"
                (metaJson, out.wasm, wgslText)

/-- Zero-subprocess in-process `prove-laws` matching `wrela-oracle prove-laws` bit-for-bit. -/
@[export wrela_ffi_prove_laws_json]
def ffiProveLawsJson (source : ByteArray) : String :=
  match declLex source with
  | none => "{\"ok\":false,\"stage\":\"decl-lex\"}"
  | some toks =>
      match declParse toks with
      | none => "{\"ok\":false,\"stage\":\"decl-parse\"}"
      | some (prog, _) =>
          if !checkDeclProg prog then
            "{\"ok\":false,\"stage\":\"check-decl\"}"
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
            "{\"ok\":true,\"world\":\"" ++ escapeJson prog.name ++
            "\",\"totalLaws\":" ++ toString results.length ++
            ",\"provedLaws\":" ++ toString provedCnt ++
            ",\"laws\":[" ++ String.intercalate "," lawObjs ++
            "],\"lawProblems\":[" ++ String.intercalate "," (problems.map declLawProblemJson) ++ "]}"

/-- Zero-subprocess in-process `check-law-cert` matching `wrela-oracle check-law-cert` bit-for-bit. -/
@[export wrela_ffi_check_law_cert_json]
def ffiCheckLawCertJson (source : ByteArray) (lawName : String) (certStr : String) : String :=
  match declLex source with
  | none => "{\"ok\":false,\"stage\":\"decl-lex\"}"
  | some toks =>
      match declParse toks with
      | none => "{\"ok\":false,\"stage\":\"decl-parse\"}"
      | some (prog, _) =>
          match parseLawCertJson certStr with
          | none => "{\"ok\":false,\"accepted\":false,\"stage\":\"cert-parse\"}"
          | some (fam, cert) =>
              let accepted := checkInductiveLawCert prog lawName cert
              let elidedCount :=
                if accepted then (elideProvedLaw prog lawName cert).items.length
                else prog.items.length
              "{\"ok\":true,\"accepted\":" ++ boolStr accepted ++
              ",\"world\":\"" ++ escapeJson prog.name ++
              "\",\"law\":\"" ++ escapeJson lawName ++
              "\",\"family\":\"" ++ escapeJson fam ++
              "\",\"origItems\":" ++ toString prog.items.length ++
              ",\"elidedItems\":" ++ toString elidedCount ++ "}"

/-- Zero-copy in-process `lower-adjoint` returning `(metaJson, wasmBytes, wgslText)` directly,
    matching `wrela-oracle lower-adjoint` bit-for-bit with zero temp-file I/O. -/
@[export wrela_ffi_lower_adjoint_raw]
def ffiLowerAdjointRaw (source : ByteArray) (lossProbe : String) : String × ByteArray × String :=
  let lossProbe? := if lossProbe.isEmpty then none else some lossProbe
  match declLex source with
  | none => errTriple "{\"ok\":false,\"stage\":\"decl-lex\"}"
  | some toks =>
      match declParse toks with
      | none => errTriple "{\"ok\":false,\"stage\":\"decl-parse\"}"
      | some (prog, _) =>
          match lowerReversibleAdjointAuto prog lossProbe? with
          | none =>
              errTriple "{\"ok\":true,\"accepted\":false,\"stage\":\"lower-adjoint\",\"reason\":\"world or requested loss probe is not in certified reversible linear/affine AD fragment\"}"
          | some (L, adProg, cp) =>
              let wasmBytes := compileDevLayoutBytes L false cp
              match compileWgslLayout L cp with
              | some wgslShader =>
                  let wasmAudit := passesBinaryAudit wasmBytes
                  let wgslText := emitWgslText wgslShader "step_adjoint"
                  let wgslAudit := wgslZeroFloatAudit wgslShader && wgslTextZeroFloatAudit wgslText
                  if !wasmAudit || !wgslAudit then
                    errTriple "{\"ok\":false,\"accepted\":false,\"stage\":\"audit-adjoint\"}"
                  else
                    let metaJson :=
                      "{\"ok\":true,\"accepted\":true,\"world\":\"" ++ escapeJson prog.name ++
                      "\",\"nState\":" ++ toString adProg.nState ++
                      ",\"nParam\":" ++ toString adProg.nParam ++
                      ",\"opsCount\":" ++ toString adProg.ops.length ++
                      ",\"initState\":" ++ intListJsonFfi adProg.initState ++
                      ",\"initParams\":" ++ intListJsonFfi adProg.initParams ++
                      ",\"lossWeights\":" ++ intListJsonFfi adProg.lossWeights ++
                      ",\"stateBytes\":" ++ toString L.stateBytes ++
                      ",\"inputBytes\":" ++ toString L.inputBytes ++
                      ",\"tableBytes\":" ++ toString L.tableBytes ++
                      ",\"outputBytes\":" ++ toString L.outputBytes ++
                      ",\"evalBytes\":" ++ toString L.evalBytes ++
                      ",\"scratchBytes\":" ++ toString L.scratchBytes ++
                      ",\"wasmBytes\":" ++ toString wasmBytes.size ++
                      ",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                      ",\"passesBinaryAudit\":true,\"wgslZeroFloatAudit\":true}"
                    (metaJson, wasmBytes, wgslText)
              | none =>
                  errTriple "{\"ok\":false,\"accepted\":false,\"stage\":\"compile-adjoint\"}"

/-- Zero-subprocess in-process declarative 4-way Lean evaluator (`evalDeclStep` == `evalStep` ==
    `evalWgslStep` == `evalWasmCallMem`) for 5-way hardware parity testing. -/
@[export wrela_ffi_eval_decl_json]
def ffiEvalDeclJson (source : ByteArray) (stateBytes : ByteArray) (inputBytes : ByteArray)
    (ticksU32 : UInt32) : String :=
  let ticks := if ticksU32.toNat == 0 then 1 else ticksU32.toNat
  match declLex source with
  | none => "{\"ok\":false,\"stage\":\"decl-lex\"}"
  | some toks =>
      match declParse toks with
      | none => "{\"ok\":false,\"stage\":\"decl-parse\"}"
      | some (prog, _) =>
          match lowerDecl prog with
          | none =>
              let rep := checkDeclProgReport prog
              "{\"ok\":false,\"stage\":\"lower-decl\",\"firstFailure\":\"" ++
              escapeJson rep.firstFailure ++ "\"}"
          | some res =>
              let L := res.layout
              let base := withTableLayout L res.core (defaultMemLayout L)
              let stBs := byteList stateBytes
              let inBs := byteList inputBytes
              let stPadded := (stBs ++ List.replicate L.stateBytes 0).take L.stateBytes
              let inPadded := (inBs ++ List.replicate L.inputBytes 0).take L.inputBytes
              let m0 : Mem :=
                { base with
                  state := ofBytesList stPadded
                  input := ofBytesList inPadded }
              let fuel := Nat.max 16384 (L.stateBytes * 2)
              let wasmBytes := compileDevLayoutBytes L false res.core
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
              match runTicks ticks m0 m0 m0 .voidVal .voidVal .voidVal with
              | none => "{\"ok\":false,\"stage\":\"eval-ticks\"}"
              | some (mD, mC, mW, vD, vC, vW) =>
                  let wasmEvalJson :=
                    match decodeAuditWasm wasmBytes with
                    | none => ",\"wasmDecoded\":false"
                    | some mod =>
                        let wasmFuel := Nat.max 1000000 (L.stateBytes * 64)
                        let rec runWasmTicks (k : Nat) (wmem : List UInt8) : Option (List UInt8) :=
                          match k with
                          | 0 => some wmem
                          | k' + 1 =>
                              match evalWasmCallMem mod (sanitizeExportName "step_world") [] wmem wasmFuel with
                              | some (_, wmem') => runWasmTicks k' wmem'
                              | none => none
                        match runWasmTicks ticks (wasmMemOfLayout L m0) with
                        | none => ",\"wasmDecoded\":true,\"wasmEvalOk\":false"
                        | some wmemF =>
                            let wHash := (stateHashBytes (ofBytesList (wmemF.take L.stateBytes))).toNat
                            let wOut := hexEncode ((wmemF.drop (segBaseOf L .output)).take L.outputBytes)
                            ",\"wasmDecoded\":true,\"wasmEvalOk\":true,\"wasmStateHash\":\"" ++
                            hexU64 wHash ++ "\",\"wasmOutputHex\":\"" ++ wOut ++ "\""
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
                  "{\"ok\":true,\"world\":\"" ++ escapeJson prog.name ++
                  "\",\"layout\":" ++ layoutJson L ++
                  ",\"tableHex\":\"" ++ hexEncode (byteList m0.table) ++
                  "\",\"wgslZeroFloatAudit\":" ++ boolStr (wgslZeroFloatAudit res.wgsl) ++
                  ",\"directLowerable\":" ++ boolStr (progDirectLowerable res.slotMap prog) ++
                  ",\"ticks\":" ++ toString ticks ++
                  ",\"declStateHash\":\"" ++ hexU64 hD ++
                  "\",\"coreStateHash\":\"" ++ hexU64 hC ++
                  "\",\"wgslStateHash\":\"" ++ hexU64 hW ++
                  "\",\"declOutputHex\":\"" ++ oD ++
                  "\",\"coreOutputHex\":\"" ++ oC ++
                  "\",\"wgslOutputHex\":\"" ++ oW ++
                  "\",\"declRet\":" ++ toString rD ++
                  ",\"coreRet\":" ++ toString rC ++
                  ",\"wgslRet\":" ++ toString rW ++
                  ",\"declMatchesCore\":" ++ boolStr matchDC ++
                  ",\"coreMatchesWgsl\":" ++ boolStr matchCW ++
                  wasmEvalJson ++ "}"

/-- Zero-copy in-process invocation of the Phase 32 top-level certified
    `compileWrelaEndToEnd` pipeline (whose soundness is proved by `wrela_end_to_end_sound`). -/
@[export wrela_ffi_compile_end_to_end_raw]
def ffiCompileEndToEndRaw (source : ByteArray) (strictProdU8 : UInt8)
    (enableParWgslU8 : UInt8) (enableSimdU8 : UInt8) : String × ByteArray × String :=
  let sched : EndToEndSchedule :=
    { strictProd := strictProdU8 != 0
      enableParWgsl := enableParWgslU8 != 0
      enableSimd := enableSimdU8 != 0 }
  match compileWrelaEndToEnd source sched with
  | none => errTriple "{\"ok\":false,\"stage\":\"end-to-end\"}"
  | some art =>
      let wgslText := emitWgslText art.wgslShader "step_world"
      let parPassCount := match art.parWgsl? with | some (ps, _) => ps.passes.length | none => 0
      let metaJson :=
        "{\"ok\":true,\"world\":\"" ++ escapeJson art.sourceProg.name ++
        "\",\"mode\":\"" ++ modeToStr art.mode ++
        "\",\"layout\":" ++ layoutJson art.layout ++
        ",\"wasmBytes\":" ++ toString art.wasmBytes.size ++
        ",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
        ",\"passesBinaryAudit\":" ++ boolStr (passesBinaryAudit art.wasmBytes) ++
        ",\"wgslZeroFloatAudit\":" ++ boolStr (wgslZeroFloatAudit art.wgslShader) ++
        ",\"hasParWgsl\":" ++ boolStr art.parWgsl?.isSome ++
        ",\"parPassCount\":" ++ toString parPassCount ++
        ",\"simdLoopCount\":" ++ toString art.simdLoops.length ++ "}"
      (metaJson, art.wasmBytes, wgslText)

end WrelaFfi
