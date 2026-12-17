/-
  Executable declarations shared by the oracle and EndToEndSound.
  The latter proves properties of these exact definitions and remains a
  mandatory import of WrelaSpec and the full axiom audit. Building the
  oracle alone does not establish the end-to-end theorem.
-/
import WrelaSpec.DeclPipeline
import WrelaSpec.DeclWgslPar
import WrelaSpec.DeclPolyTile
import WrelaSpec.DeclSimd
import WrelaSpec.DeclVerify
import WrelaSpec.DeclAD
import WrelaLang
import WrelaIR
import WrelaBackends
import WrelaVerify.ExecutionPlan

namespace WrelaSpec

/-! ## 1. Unified Top-Level Schedule, Multi-Tick Evaluators, & Certified Compiler Pipeline -/

/-- Unified compile-time schedule & certificate bundle for `compileWrelaEndToEnd`. -/
structure EndToEndSchedule where
  trace : RewriteTrace := []
  strictProd : Bool := false
  hotKernels : List String := []
  lawCerts : List (String × InductiveLawCert) := []
  polyTileCert? : Option PolyTileCert := none
  enableParWgsl : Bool := true
  enableSimd : Bool := true
  deriving Repr, DecidableEq

/-- Complete certified output artifact returned by `compileWrelaEndToEnd`.
    Phase 36: ZERO detached sidecar fields (`parWgsl?`, `polyTile?`, `simdLoops` removed);
    `wasmBytes` embeds real `0xFD` `v128` SIMD loop functions directly in the single
    audited module, and `parProg?` / `parWgslText` flow directly from `ParIR`. -/
structure EndToEndArtifact where
  sourceProg : DeclProg
  elidedProg : DeclProg
  provedLaws : List (String × InductiveLawCert)
  layout : MemoryLayout
  slotMap : DeclSlotMap
  origCore : CoreProg
  core : CoreProg
  mode : ProdMode
  wasmBytes : ByteArray
  wgslShader : WgslShader
  parProg? : Option WrelaIR.ParProg
  parWgslText : String
  parPassCount : Nat
  simdLoopCount : Nat
  tuneDecls : List TuneDecl

/-- Check whether a raw `.wasm` binary contains at least one `0xFD` Wasm `v128` SIMD opcode prefix. -/
def bytesContainV128Prefix (bs : ByteArray) : Bool :=
  bs.data.any (fun b => b == (0xFD : UInt8))

/-- Structural precondition guaranteeing that appending new functions at the tail of `mod`
    leaves every existing function's execution bit-identical. -/
def origModExtensible (mod : AuditModule) : Bool :=
  (mod.funcTypeIdx.length == mod.funcBodies.length) &&
  (mod.funcLocals.length == mod.funcBodies.length) &&
  mod.funcTypeIdx.all (fun ti => ti < mod.types.length) &&
  mod.exports.all (fun e => e.2 < mod.funcBodies.length) &&
  mod.funcBodies.all (fun body => body.all (fun | .call f => f < mod.funcBodies.length | _ => true))

/-- Append unified `v128` SIMD loop functions (each containing `v128` main loop + scalar tail)
    directly to the tail of a compiled `AuditModule` without altering any existing export or index. -/
def appendSimdFuncs (mod : AuditModule) (extras : List (String × List AuditInstr)) : AuditModule :=
  if extras.isEmpty then mod
  else
    let baseIdx := mod.funcBodies.length
    let tyIdx := mod.types.length
    { mod with
      types := mod.types ++ [([], [.i32])]
      funcTypeIdx := mod.funcTypeIdx ++ extras.map (fun _ => tyIdx)
      funcLocals := mod.funcLocals ++ extras.map (fun _ => [.i32])
      funcBodies := mod.funcBodies ++ extras.map Prod.snd
      exports := mod.exports ++ (extras.zipIdx).map (fun ((nm, _), k) => (nm, baseIdx + k)) }

/-- Build the candidate SIMD exports before validating the extended module. -/
def simdLoopExports (simdL : MemoryLayout) (loops : List SoaVecLoop) :
    List (String × List AuditInstr) :=
  (loops.zipIdx).filterMap fun (lp, idx) =>
    match emitSimdAuditPair simdL lp with
    | some (_, smMod) =>
        match smMod.funcBodies[0]? with
        | some body => some ("__wrela_simd_" ++ toString idx, body)
        | none => none
    | none => none

/-- Build unified `v128` SIMD loop bodies for eligible SoA loops in `elidedP` and embed them
    directly into the single compiled `wasmBytes` binary. Fails closed to `(outWasm, 0)` if no
    eligible loops exist or if binary audit rejects the extended module. -/
def embedSimdLoopsInWasm (outWasm : ByteArray) (elidedP : DeclProg) (enableSimd : Bool) :
    ByteArray × Nat :=
  if !enableSimd then (outWasm, 0)
  else
    match decodeAuditWasm outWasm, detectSimdLoopsFromDecl elidedP with
    | some mod, some (simdL, loops) =>
        if !origModExtensible mod then (outWasm, 0)
        else
          let extras := simdLoopExports simdL loops
          if extras.isEmpty then (outWasm, 0)
          else
            let mod' := appendSimdFuncs mod extras
            let enc := encodeWasm mod'
            if wellFormedAudit mod' && (decodeAuditWasm enc == some mod') then
              (enc, extras.length)
            else
              (outWasm, 0)
    | _, _ => (outWasm, 0)

/-- Lower raw `.Wrela 2.0` ASCII bytes to unified `ParIR` + checked `@workgroup_size(256)` WGSL text
    (fail-closed if any pass exceeds `16,384` B SRAM or any SoA column has `elemBytes = 0`). -/
def lowerAsciiToParBundle (asciiBytes : ByteArray) (enableParWgsl : Bool) :
    Option WrelaIR.ParProg × String × Nat :=
  if !enableParWgsl then (none, "", 0)
  else
    match WrelaLang.declSpanParse asciiBytes with
    | .ok (p, _) =>
        match WrelaLang.elabDeclProg p with
        | .ok tp =>
            match WrelaLang.buildSoaLayout tp with
            | some lay =>
                let pp := WrelaIR.lowerToParIR tp lay
                if pp.layout.columns.all (fun c => decide (0 < c.elemBytes)) then
                  match WrelaBackends.lowerParToWgslChecked pp with
                  | some _ =>
                    match WrelaVerify.ExecutionPlan.build tp lay with
                    | .ok c => (some pp, WrelaBackends.emitWgslText c.shader, c.groups.length)
                    | .error _ => (none, "", 0)
                  | none => (none, "", 0)
                else (none, "", 0)
            | none => (none, "", 0)
        | .error _ => (none, "", 0)
    | .error _ => (none, "", 0)

/-- Verify that a `PolyTileCert`'s grid dimensions genuinely match an index space declared in `p`
    (prevents accepting e.g. a `16×16×1` stencil cert on a `fin(8)` world!). -/
def declProgSupportsPolyTile (p : DeclProg) (ptc : PolyTileCert) : Bool :=
  p.items.any fun
    | .indexDecl id =>
        match id.kind with
        | .morton3d s => s == ptc.gridX && s == ptc.gridY && s == ptc.gridZ
        | .fin n => n == ptc.gridX && ptc.gridY == 1 && ptc.gridZ == 1
        | _ => false
    | _ => false

/-- Multi-tick Wasm execution trace: executes `fuels.length` sequential calls to `exportName`
    on `mod`, threading linear memory `wmem` across ticks. -/
def evalWasmStepTicks (mod : AuditModule) (exportName : String) (args : List WVal)
    (wmem : List UInt8) : List Nat → Option (List WVal × List UInt8)
  | [] => some ([], wmem)
  | [f] => evalWasmCallMem mod exportName args wmem f
  | f :: fs =>
      match evalWasmCallMem mod exportName args wmem f with
      | none => none
      | some (_, wmem1) => evalWasmStepTicks mod exportName args wmem1 fs

/-- Multi-tick WGSL execution trace: executes `fuels.length` sequential calls to `fnName`
    on `sh`, threading `Mem` across ticks. -/
def evalWgslStepTicks (sh : WgslShader) (fnName : String) (mem : Mem) :
    List Nat → Option (Mem × Val)
  | [] => some (mem, .scalar 0)
  | [f] => evalWgslStep sh fnName mem f
  | f :: fs =>
      match evalWgslStep sh fnName mem f with
      | none => none
      | some (mem1, _) => evalWgslStepTicks sh fnName mem1 fs

/-- Verify and elide a list of compile-time `(lawName, InductiveLawCert)` certificates,
    failing closed (`none`) if ANY certificate fails `checkInductiveLawCert`. -/
def applyProvedLawCerts (origP : DeclProg) :
    DeclProg → List (String × InductiveLawCert) → Option (DeclProg × List (String × InductiveLawCert))
  | curP, [] => some (curP, [])
  | curP, (lawName, cert) :: rest =>
      if checkInductiveLawCert origP lawName cert && checkInductiveLawCert curP lawName cert then
        match applyProvedLawCerts origP (elideProvedLaw curP lawName cert) rest with
        | none => none
        | some (finalP, provedRest) => some (finalP, (lawName, cert) :: provedRest)
      else none

/-- A supplied tile certificate must match the world domain and successfully compile. -/
def polyTileAdmissible (p : DeclProg) (layout : MemoryLayout) : Option PolyTileCert → Bool
  | none => true
  | some ptc => declProgSupportsPolyTile p ptc && (compilePolyTiledWgslShader layout ptc).isSome

/-- **Unified Top-Level Certified `.Wrela 2.0` Compiler (`compileWrelaEndToEnd`)**:
    Pure total composition from raw ASCII bytes:
    `asciiBytes → declLex → declParse → checkDeclProg → layoutOfDecl → applyProvedLawCerts →
     compileDeclProd (lowerDecl → compileProdFromTraceLayout → AuditWasm & AuditWGSL) →
     optional ParWgslSchedule (@workgroup_size(256)) & PolyTileCert (K-step SRAM) &
     v128 SIMD loop vectorization`.
    Fails closed (`none`) on ANY lex/parse/check/certificate/layout/audit/strict-prod failure! -/
def compileWrelaEndToEnd (asciiBytes : ByteArray) (sched : EndToEndSchedule) :
    Option EndToEndArtifact :=
  match declLex asciiBytes with
  | none => none
  | some toks =>
      match declParse toks with
      | none => none
      | some (p, _) =>
          if !checkDeclProg p then none
          else
            match layoutOfDecl p with
            | none => none
            | some _ =>
                match applyProvedLawCerts p p sched.lawCerts with
                | none => none
                | some (elidedP, provedLaws) =>
                    match compileDeclProd elidedP sched.trace sched.strictProd sched.hotKernels with
                    | none => none
                    | some out =>
                        let polyOk := polyTileAdmissible elidedP out.layout sched.polyTileCert?
                        if !polyOk then none
                        else
                          let (finalWasm, simdCnt) := embedSimdLoopsInWasm out.wasm elidedP sched.enableSimd
                          let (parProg?, parWgslText, parPassCount) := lowerAsciiToParBundle asciiBytes sched.enableParWgsl
                          some
                            { sourceProg := p
                              elidedProg := elidedP
                              provedLaws := provedLaws
                              layout := out.layout
                              slotMap := out.slotMap
                              origCore := out.origCore
                              core := out.core
                              mode := out.mode
                              wasmBytes := finalWasm
                              wgslShader := out.wgsl
                              parProg? := parProg?
                              parWgslText := parWgslText
                              parPassCount := parPassCount
                              simdLoopCount := simdCnt
                              tuneDecls := extractTuneDecls p }

end WrelaSpec
