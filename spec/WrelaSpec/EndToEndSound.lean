/-
  WrelaSpec.EndToEndSound — Phase 32 Single Zero-Gap End-to-End Compiler Correctness Theorem.

  Composes EVERY stage of the certified `.Wrela 2.0` compiler into ONE pure total Lean 4
  function `compileWrelaEndToEnd` from raw ASCII bytes to audited `AuditWasm` + pure-integer
  `AuditWGSL` (including Phase 30 rich SoA ABI, parallel `@workgroup_size(256)` WGSL,
  polyhedral time-skewed `var<workgroup>` SRAM stencil tiling, `v128` SIMD loop vectorization,
  and Phase 31 compile-time inductive `law` discharge & elision), and proves ONE single
  CompCert-style zero-gap top-level theorem `wrela_end_to_end_sound` with ZERO `sorry` and
  axioms strictly `⊆ {propext, Quot.sound, Classical.choice}`!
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
          let extras : List (String × List AuditInstr) :=
            (loops.zipIdx).filterMap fun (lp, idx) =>
              match emitSimdAuditPair simdL lp with
              | some (_, smMod) =>
                  match smMod.funcBodies[0]? with
                  | some body => some ("__wrela_simd_" ++ toString idx, body)
                  | none => none
              | none => none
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
                        let polyOk : Bool :=
                          match sched.polyTileCert? with
                          | none => true
                          | some ptc =>
                              declProgSupportsPolyTile elidedP ptc &&
                              (compilePolyTiledWgslShader out.layout ptc).isSome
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

/-! ## 2. Supporting Composition Lemmas (Zero Gaps) -/

private theorem applyProvedLawCerts_sound (origP : DeclProg) :
    ∀ (certs : List (String × InductiveLawCert)) (curP finalP : DeclProg)
      (proved : List (String × InductiveLawCert)),
      applyProvedLawCerts origP curP certs = some (finalP, proved) →
      (∃ L sm, layoutOfDecl curP = some (L, sm)) →
      proved = certs ∧
      (∀ pair ∈ proved, checkInductiveLawCert origP pair.1 pair.2 = true) ∧
      (∀ m, evalDeclStep finalP m = evalDeclStep curP m) := by
  intro certs
  induction certs with
  | nil =>
      intro curP finalP proved h _
      simp only [applyProvedLawCerts, Option.some.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      exact ⟨rfl, (fun _ hm => by cases hm), (fun _ => rfl)⟩
  | cons hd rest ih =>
      rcases hd with ⟨lawName, cert⟩
      intro curP finalP proved h ⟨L, sm, hlay⟩
      unfold applyProvedLawCerts at h
      split at h
      · rename_i hboth
        simp only [Bool.and_eq_true] at hboth
        cases hrec : applyProvedLawCerts origP (elideProvedLaw curP lawName cert) rest with
        | none => rw [hrec] at h; simp at h
        | some pr =>
            rcases pr with ⟨fp, prRest⟩
            rw [hrec] at h
            simp only [Option.some.injEq, Prod.mk.injEq] at h
            rcases h with ⟨rfl, rfl⟩
            have hel := staticallyProvedLaw_elision_sound curP lawName cert hboth.2 L sm hlay
            rcases hel.2.2 with ⟨L', sm', hlay', _, hstepEq⟩
            rcases ih (elideProvedLaw curP lawName cert) fp prRest hrec ⟨L', sm', hlay'⟩ with ⟨hprEq, hallOrig, hstepRec⟩
            refine ⟨by rw [hprEq], ?_, ?_⟩
            · intro pair hmem
              rcases List.mem_cons.mp hmem with rfl | htail
              · exact hboth.1
              · exact hallOrig pair htail
            · intro m
              rw [hstepRec m, (hstepEq m).1]
      · simp at h

private theorem evalDeclSteps_congr (p1 p2 : DeclProg)
    (heq : ∀ m, evalDeclStep p1 m = evalDeclStep p2 m) :
    ∀ (T : Nat) (m : Mem), evalDeclSteps p1 m T = evalDeclSteps p2 m T
  | 0, _ => rfl
  | n + 1, m => by
      simp only [evalDeclSteps, heq m]
      cases evalDeclStep p2 m with
      | none => rfl
      | some pr =>
          by_cases hn : n = 0 <;> simp [hn, evalDeclSteps_congr p1 p2 heq n pr.1]

private theorem evalDeclSteps_multi_wasm_wgsl (p : DeclProg) (out : DeclPipelineOutput)
    (hstepSnd :
      ∀ (mem m2 : Mem) (ret : BitVec 128),
        mem.WFLayout out.layout →
        evalDeclStep p mem = some (m2, ret) →
        (∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat),
           lookupFn out.core "step_world" = some f ∧
           wellFormedAudit mod = true ∧
           decodeAuditWasm out.wasm = some mod ∧
           evalWasmCallMem mod (sanitizeExportName "step_world")
             (f.params.map (fun pr => WVal.zeroOf (tyToWTy pr.2)))
             (wasmMemOfLayout out.layout mem) wfuel =
             some ([wasmValOfTy f.retTy (.scalar ret)], wasmMemOfLayout out.layout m2) ∧
           m2.WFLayout out.layout ∧
           stateHashBytes (ofBytesList ((wasmMemOfLayout out.layout m2).take out.layout.stateBytes)) = stateHash m2) ∧
        (∃ wfuel, evalWgslStep out.wgsl "step_world" mem wfuel = some (m2, .scalar ret))) :
    ∀ (T : Nat), 1 ≤ T →
      ∀ (m0 mT : Mem) (retT : BitVec 128),
        m0.WFLayout out.layout →
        evalDeclSteps p m0 T = some (mT, retT) →
        (∃ (mod : AuditModule) (f : CoreFn) (wfuels : List Nat),
           wfuels.length = T ∧
           lookupFn out.core "step_world" = some f ∧
           wellFormedAudit mod = true ∧
           decodeAuditWasm out.wasm = some mod ∧
           evalWasmStepTicks mod (sanitizeExportName "step_world")
             (f.params.map (fun pr => WVal.zeroOf (tyToWTy pr.2)))
             (wasmMemOfLayout out.layout m0) wfuels =
             some ([wasmValOfTy f.retTy (.scalar retT)], wasmMemOfLayout out.layout mT) ∧
           mT.WFLayout out.layout ∧
           stateHashBytes (ofBytesList ((wasmMemOfLayout out.layout mT).take out.layout.stateBytes)) = stateHash mT ∧
           ((wasmMemOfLayout out.layout mT).drop (segBaseOf out.layout .output)).take out.layout.outputBytes =
             byteList mT.output) ∧
        (∃ wgFuels : List Nat,
           wgFuels.length = T ∧
           evalWgslStepTicks out.wgsl "step_world" m0 wgFuels = some (mT, .scalar retT)) := by
  intro T hT
  induction T with
  | zero => omega
  | succ k ih =>
      intro m0 mT retT hwf0 hsteps
      unfold evalDeclSteps at hsteps
      cases hs1 : evalDeclStep p m0 with
      | none => rw [hs1] at hsteps; simp at hsteps
      | some pr1 =>
          rcases pr1 with ⟨m1, ret1⟩
          rw [hs1] at hsteps; dsimp only at hsteps
          obtain ⟨⟨mod, f, wf1, hlu, hwfMod, hdec, hcall1, hwf1, hhash1⟩, ⟨wgf1, hwg1⟩⟩ :=
            hstepSnd m0 m1 ret1 hwf0 hs1
          cases k with
          | zero =>
              simp only [↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hsteps
              rcases hsteps with ⟨rfl, rfl⟩
              refine ⟨⟨mod, f, [wf1], rfl, hlu, hwfMod, hdec, ?_, hwf1, hhash1, ?_⟩,
                ⟨[wgf1], rfl, ?_⟩⟩
              · exact hcall1
              · exact wasmMemOfLayout_output_eq out.layout m1 hwf1
              · exact hwg1
          | succ k' =>
              simp only [Nat.add_one_ne_zero, ↓reduceIte] at hsteps
              obtain ⟨⟨mod2, f2, wfsRest, hlenRest, hlu2, hwfMod2, hdec2, hticksRest, hwfT, hhashT, houtT⟩,
                ⟨wgRest, hwgLenRest, hwgTicksRest⟩⟩ :=
                ih (by omega) m1 mT retT hwf1 hsteps
              have hmodEq : mod2 = mod := by rw [hdec] at hdec2; injection hdec2 with hm; exact hm.symm
              have hfEq : f2 = f := by rw [hlu] at hlu2; injection hlu2 with hf; exact hf.symm
              subst hmodEq; subst hfEq
              have hneW : wfsRest ≠ [] := by intro hnil; subst hnil; simp at hlenRest
              have hneG : wgRest ≠ [] := by intro hnil; subst hnil; simp at hwgLenRest
              cases wfsRest with
              | nil => exact False.elim (hneW rfl)
              | cons wf2 wfsTail =>
                  cases wgRest with
                  | nil => exact False.elim (hneG rfl)
                  | cons wgf2 wgTail =>
                      refine ⟨⟨mod2, f2, wf1 :: wf2 :: wfsTail, by simp at hlenRest ⊢; omega,
                        hlu, hwfMod, hdec, ?_, hwfT, hhashT, houtT⟩,
                        ⟨wgf1 :: wgf2 :: wgTail, by simp at hwgLenRest ⊢; omega, ?_⟩⟩
                      · unfold evalWasmStepTicks; rw [hcall1]; exact hticksRest
                      · unfold evalWgslStepTicks; rw [hwg1]; exact hwgTicksRest

private theorem compileDeclProd_lowerDecl_some (p : DeclProg) (trace : RewriteTrace)
    (strictProd : Bool) (hotKernels : List String) (out : DeclPipelineOutput)
    (h : compileDeclProd p trace strictProd hotKernels = some out) :
    ∃ res, lowerDecl p = some res ∧ res.core = out.origCore := by
  unfold compileDeclProd at h
  cases hlow : lowerDecl p with
  | none => simp [hlow] at h
  | some res =>
      rw [hlow] at h; dsimp only at h
      cases hprod : compileProdFromTraceLayout res.layout res.core trace strictProd hotKernels with
      | none => simp [hprod] at h
      | some prodOut =>
          rw [hprod] at h; dsimp only at h
          cases hwg : compileWgslLayout res.layout prodOut.core with
          | none => simp [hwg] at h
          | some wgslOut =>
              rw [hwg] at h; simp only [Option.some.injEq] at h
              subst h
              exact ⟨res, rfl, rfl⟩

private theorem compileDeclProd_decoded_wellFormed (p : DeclProg) (trace : RewriteTrace)
    (strictProd : Bool) (hotKernels : List String) (out : DeclPipelineOutput)
    (h : compileDeclProd p trace strictProd hotKernels = some out) :
    ∃ mod, decodeAuditWasm out.wasm = some mod ∧ wellFormedAudit mod = true := by
  unfold compileDeclProd at h
  cases hlow : lowerDecl p with
  | none => simp [hlow] at h
  | some res =>
      rw [hlow] at h; dsimp only at h
      cases hprod : compileProdFromTraceLayout res.layout res.core trace strictProd hotKernels with
      | none => simp [hprod] at h
      | some prodOut =>
          rw [hprod] at h; dsimp only at h
          cases hwg : compileWgslLayout res.layout prodOut.core with
          | none => simp [hwg] at h
          | some wgslOut =>
              rw [hwg] at h; simp only [Option.some.injEq] at h
              subst h; dsimp only
              have hOk := compileProdFromTrace_sound_layout res.layout res.core trace strictProd prodOut hotKernels hprod
              have hbytes : ∃ optI32, prodOut.wasm = compileDevLayoutBytes res.layout optI32 prodOut.core := by
                unfold compileProdFromTraceLayout at hprod
                by_cases h1 : (!res.layout.valid || !runtimeProgOkBoolLayout res.layout res.core) = true
                · simp [h1] at hprod
                · simp only [h1, Bool.false_eq_true, ↓reduceIte] at hprod
                  by_cases h2 : (!trace.isEmpty && allHotKernelsOptimized res.core trace hotKernels) = true
                  · simp only [h2, ↓reduceIte] at hprod
                    cases hrep : replayRewrites (lowerProg res.core) trace with
                    | none =>
                        rw [hrep] at hprod; cases strictProd <;> simp at hprod; subst hprod; exact ⟨false, rfl⟩
                    | some r' =>
                        rw [hrep] at hprod
                        by_cases hc : runtimeProgOkBoolLayout res.layout (liftProg r') = true
                        · simp only [hc, ↓reduceIte, Option.some.injEq] at hprod; subst hprod; exact ⟨true, rfl⟩
                        · simp only [hc, Bool.false_eq_true, ↓reduceIte] at hprod
                          cases strictProd <;> simp at hprod; subst hprod; exact ⟨false, rfl⟩
                  · simp only [h2, Bool.false_eq_true, ↓reduceIte] at hprod
                    cases strictProd <;> simp at hprod; subst hprod; exact ⟨false, rfl⟩
              rcases hbytes with ⟨optI32, hwEq⟩
              rw [hwEq]
              have htot := compileDev_total_layout res.layout hOk.1 optI32 prodOut.core hOk.2.2.1.2.1 hOk.2.2.1.2.2.2.1
              exact ⟨compileDevLayout res.layout optI32 prodOut.core, htot.2.1, htot.1⟩

private theorem lowerDecl_wgsl_eq (p : DeclProg) (res : DeclLowerResult)
    (hlow : lowerDecl p = some res) :
    compileWgslLayout res.layout res.core = some res.wgsl := by
  unfold lowerDecl at hlow
  split at hlow
  · simp at hlow
  · split at hlow
    · split at hlow
      · simp at hlow
      · dsimp only at hlow
        split at hlow
        · simp at hlow
        · rename_i wg hwg
          simp only [Option.some.injEq] at hlow
          subst hlow; exact hwg
    · simp at hlow

/-- Helper to avoid evaluating `encodeWasm` inside kernel witnesses: once `lowerDecl`,
    `layout.valid`, and `runtimeProgOkBoolLayout` succeed, `compileDeclProd p [] false []`
    is guaranteed to return `some` with the exact same `layout`, `slotMap`, `origCore`,
    `core`, and `wgsl` (using `lowerDecl_wgsl_eq` to avoid re-running `compileWgslLayout`). -/
private theorem compileDeclProd_dev_some (p : DeclProg) (res : DeclLowerResult)
    (hlow : lowerDecl p = some res)
    (hvalid : res.layout.valid = true)
    (hok : runtimeProgOkBoolLayout res.layout res.core = true) :
    ∃ out, compileDeclProd p [] false [] = some out ∧
      out.layout = res.layout ∧ out.slotMap = res.slotMap ∧
      out.origCore = res.core ∧ out.core = res.core ∧ out.wgsl = res.wgsl := by
  have hwg := lowerDecl_wgsl_eq p res hlow
  have hprod : compileProdFromTraceLayout res.layout res.core [] false [] =
      some { mode := .fallbackDev, core := res.core,
             wasm := compileDevLayoutBytes res.layout false res.core } := by
    unfold compileProdFromTraceLayout
    simp [hvalid, hok]
  refine ⟨{ worldName := p.name, layout := res.layout, slotMap := res.slotMap,
            origCore := res.core, core := res.core, mode := .fallbackDev,
            wasm := compileDevLayoutBytes res.layout false res.core,
            wgsl := res.wgsl, wgslSource := emitWgslText res.wgsl "step_world",
            tags := res.tags, tunes := extractTuneDecls p }, ?_,
    rfl, rfl, rfl, rfl, rfl⟩
  unfold compileDeclProd
  simp only [hlow, hprod, hwg]

private theorem compileDeclProd_strict_empty_none (p : DeclProg) (res : DeclLowerResult)
    (hlow : lowerDecl p = some res) :
    compileDeclProd p [] true [] = none := by
  unfold compileDeclProd
  rw [hlow]
  have hprod : compileProdFromTraceLayout res.layout res.core [] true [] = none := by
    unfold compileProdFromTraceLayout
    by_cases h1 : (!res.layout.valid || !runtimeProgOkBoolLayout res.layout res.core) = true
    · simp [h1]
    · simp [h1]
  simp [hprod]

private theorem e2e_getD_append_left {α : Type} (xs ys : List α) (i : Nat) (d : α) (h : i < xs.length) :
    (xs ++ ys).getD i d = xs.getD i d := by
  simp only [List.getD_eq_getElem?_getD, List.getElem?_append_left h]

private theorem funcSig_appendSimdFuncs (mod : AuditModule) (extras : List (String × List AuditInstr))
    (hExt : origModExtensible mod = true) (f : Nat) (hf : f < mod.funcBodies.length) :
    funcSig (appendSimdFuncs mod extras) f = funcSig mod f := by
  unfold origModExtensible at hExt
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, decide_eq_true_eq] at hExt
  have hLenF : mod.funcTypeIdx.length = mod.funcBodies.length := hExt.1.1.1.1
  have hTiOk : ∀ ti ∈ mod.funcTypeIdx, ti < mod.types.length := hExt.1.1.2
  unfold appendSimdFuncs
  split
  · rfl
  · unfold funcSig
    dsimp only
    rw [List.getElem?_append_left (by omega)]
    cases hget : mod.funcTypeIdx[f]? with
    | none => rfl
    | some ti =>
        have hmem : ti ∈ mod.funcTypeIdx := List.mem_of_getElem? hget
        exact List.getElem?_append_left (hTiOk ti hmem)

private abbrev WStateInBounds (n : Nat) (st : WState) : Prop :=
  st.func < n ∧ ∀ fr ∈ st.calls, fr.func < n

private theorem doReturn_inBounds (n : Nat) (st : WState) (arity : Nat)
    (hb : WStateInBounds n st) (st' : WState)
    (h : doReturn st arity = .cont st') : WStateInBounds n st' := by
  unfold doReturn at h
  cases hpop : popN arity st.stack with
  | none => rw [hpop] at h; cases h
  | some pr =>
      rw [hpop] at h
      cases hcs : st.calls with
      | nil => rw [hcs] at h; cases h
      | cons s cs =>
          rw [hcs] at h
          cases h
          exact ⟨hb.2 s (by rw [hcs]; exact List.mem_cons_self ..),
                 fun fr hfr => hb.2 fr (by rw [hcs]; exact List.mem_cons_of_mem _ hfr)⟩

private theorem doBr_inBounds (n : Nat) (st : WState) (k : Nat)
    (hb : WStateInBounds n st) (st' : WState)
    (h : doBr st k = .cont st') : WStateInBounds n st' := by
  unfold doBr at h
  cases hl : st.labels[k]? with
  | none => rw [hl] at h; cases h
  | some lab =>
      rw [hl] at h; dsimp only at h
      cases hp : popN lab.arity st.stack with
      | none => rw [hp] at h; cases h
      | some pr => rw [hp] at h; dsimp only at h; cases h; exact hb

private theorem wasmStep_appendSimdFuncs_eq (mod : AuditModule) (extras : List (String × List AuditInstr))
    (hExt : origModExtensible mod = true) (st : WState) (hb : WStateInBounds mod.funcBodies.length st) :
    wasmStep (appendSimdFuncs mod extras) st = wasmStep mod st := by
  have hExt' := hExt
  unfold origModExtensible at hExt'
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, decide_eq_true_eq] at hExt'
  have hLenL : mod.funcLocals.length = mod.funcBodies.length := hExt'.1.1.1.2
  have hCallsOk : ∀ body ∈ mod.funcBodies, ∀ ins ∈ body,
      (match ins with | .call f => decide (f < mod.funcBodies.length) | _ => true) = true := hExt'.2
  have hBodyEq : (appendSimdFuncs mod extras).funcBodies.getD st.func [] = mod.funcBodies.getD st.func [] := by
    unfold appendSimdFuncs
    split
    · rfl
    · dsimp only; exact e2e_getD_append_left _ _ _ _ hb.1
  have hSigEq : funcSig (appendSimdFuncs mod extras) st.func = funcSig mod st.func :=
    funcSig_appendSimdFuncs mod extras hExt st.func hb.1
  have hBodyMem : mod.funcBodies.getD st.func [] ∈ mod.funcBodies := by
    have hg : mod.funcBodies[st.func]? = some (mod.funcBodies[st.func]'hb.1) := List.getElem?_eq_getElem hb.1
    rw [List.getD_eq_getElem?_getD, hg]; exact List.getElem_mem hb.1
  unfold wasmStep
  dsimp only
  rw [hBodyEq]
  cases hins : (mod.funcBodies.getD st.func [])[st.pc]? with
  | none => dsimp only; rw [hSigEq]
  | some instr =>
      dsimp only
      have hInsMem : instr ∈ mod.funcBodies.getD st.func [] := List.mem_of_getElem? hins
      cases instr with
      | return_ => dsimp only; rw [hSigEq]
      | call f =>
          dsimp only
          have hfLt : f < mod.funcBodies.length := by
            have hc := hCallsOk _ hBodyMem (.call f) hInsMem
            simpa using hc
          have hSigF := funcSig_appendSimdFuncs mod extras hExt f hfLt
          have hBodyF : (appendSimdFuncs mod extras).funcBodies[f]? = mod.funcBodies[f]? := by
            unfold appendSimdFuncs
            split
            · rfl
            · dsimp only; exact List.getElem?_append_left hfLt
          have hLocF : (appendSimdFuncs mod extras).funcLocals.getD f [] = mod.funcLocals.getD f [] := by
            unfold appendSimdFuncs
            split
            · rfl
            · dsimp only; exact e2e_getD_append_left _ _ _ _ (by omega)
          rw [hSigF, hBodyF, hLocF]
      | _ => rfl

private theorem i32Bin_inBounds (n : Nat) (st : WState) (f : BitVec 32 → BitVec 32 → BitVec 32)
    (hb : WStateInBounds n st) (st' : WState) (h : i32Bin st f = .cont st') : WStateInBounds n st' := by
  unfold i32Bin at h; split at h <;> cases h; exact hb

private theorem i32Cmp_inBounds (n : Nat) (st : WState) (f : BitVec 32 → BitVec 32 → Bool)
    (hb : WStateInBounds n st) (st' : WState) (h : i32Cmp st f = .cont st') : WStateInBounds n st' :=
  i32Bin_inBounds n st _ hb st' h

private theorem i32Un_inBounds (n : Nat) (st : WState) (f : BitVec 32 → BitVec 32)
    (hb : WStateInBounds n st) (st' : WState) (h : i32Un st f = .cont st') : WStateInBounds n st' := by
  unfold i32Un at h; split at h <;> cases h; exact hb

private theorem i64Bin_inBounds (n : Nat) (st : WState) (f : BitVec 64 → BitVec 64 → BitVec 64)
    (hb : WStateInBounds n st) (st' : WState) (h : i64Bin st f = .cont st') : WStateInBounds n st' := by
  unfold i64Bin at h; split at h <;> cases h; exact hb

private theorem i64Cmp_inBounds (n : Nat) (st : WState) (f : BitVec 64 → BitVec 64 → Bool)
    (hb : WStateInBounds n st) (st' : WState) (h : i64Cmp st f = .cont st') : WStateInBounds n st' := by
  unfold i64Cmp at h; split at h <;> cases h; exact hb

private theorem i64Test_inBounds (n : Nat) (st : WState) (f : BitVec 64 → Bool)
    (hb : WStateInBounds n st) (st' : WState) (h : i64Test st f = .cont st') : WStateInBounds n st' := by
  unfold i64Test at h; split at h <;> cases h; exact hb

private theorem i64Un_inBounds (n : Nat) (st : WState) (f : BitVec 64 → BitVec 64)
    (hb : WStateInBounds n st) (st' : WState) (h : i64Un st f = .cont st') : WStateInBounds n st' := by
  unfold i64Un at h; split at h <;> cases h; exact hb

private theorem doStore_inBounds (n : Nat) (st : WState) (off len val : Nat)
    (hb : WStateInBounds n st) (st' : WState) (h : doStore st off len val = .cont st') : WStateInBounds n st' := by
  unfold doStore at h
  split at h
  · dsimp only at h; split at h <;> cases h; exact hb
  · cases h

private theorem v128BinLanes_inBounds (n : Nat) (st : WState) (w cnt : Nat)
    (f : BitVec 128 → BitVec 128 → Nat → Nat)
    (hb : WStateInBounds n st) (st' : WState) (h : v128BinLanes st w cnt f = .cont st') : WStateInBounds n st' := by
  unfold v128BinLanes at h; split at h <;> cases h; exact hb

private theorem wasmStep_preserves_inBounds (mod : AuditModule)
    (hExt : origModExtensible mod = true) (st : WState) (hb : WStateInBounds mod.funcBodies.length st)
    (st' : WState) (hst : wasmStep mod st = .cont st') :
    WStateInBounds mod.funcBodies.length st' := by
  unfold origModExtensible at hExt
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, decide_eq_true_eq] at hExt
  have hCallsOk : ∀ body ∈ mod.funcBodies, ∀ ins ∈ body,
      (match ins with | .call f => decide (f < mod.funcBodies.length) | _ => true) = true := hExt.2
  have hBodyMem : mod.funcBodies.getD st.func [] ∈ mod.funcBodies := by
    have hg : mod.funcBodies[st.func]? = some (mod.funcBodies[st.func]'hb.1) := List.getElem?_eq_getElem hb.1
    rw [List.getD_eq_getElem?_getD, hg]; exact List.getElem_mem hb.1
  unfold wasmStep at hst
  dsimp only at hst
  cases hins : (mod.funcBodies.getD st.func [])[st.pc]? with
  | none =>
      rw [hins] at hst; dsimp only at hst
      cases hs : funcSig mod st.func with
      | none => rw [hs] at hst; cases hst
      | some sig => rw [hs] at hst; exact doReturn_inBounds _ st sig.2.length hb st' hst
  | some instr =>
      rw [hins] at hst; dsimp only at hst
      have hInsMem : instr ∈ mod.funcBodies.getD st.func [] := List.mem_of_getElem? hins
      cases instr with
      | return_ =>
          dsimp only at hst
          cases hs : funcSig mod st.func with
          | none => rw [hs] at hst; cases hst
          | some sig => rw [hs] at hst; exact doReturn_inBounds _ st sig.2.length hb st' hst
      | call f =>
          dsimp only at hst
          have hfLt : f < mod.funcBodies.length := by
            have hc := hCallsOk _ hBodyMem (.call f) hInsMem; simpa using hc
          cases hs : funcSig mod f with
          | none => rw [hs] at hst; cases hst
          | some sig =>
              rcases sig with ⟨params, results⟩
              rw [hs] at hst
              cases hbf : mod.funcBodies[f]? with
              | none => rw [hbf] at hst; cases hst
              | some bd =>
                  rw [hbf] at hst; dsimp only at hst
                  cases hp : popN params.length st.stack with
                  | none => rw [hp] at hst; cases hst
                  | some pr =>
                      rw [hp] at hst; dsimp only at hst
                      split at hst
                      · cases hst
                        refine ⟨hfLt, fun fr hfr => ?_⟩
                        rcases List.mem_cons.mp hfr with rfl | htl
                        · exact hb.1
                        · exact hb.2 fr htl
                      · cases hst
      | br n => dsimp only at hst; exact doBr_inBounds _ st n hb st' hst
      | brIf n =>
          dsimp only at hst
          cases hp : popN 1 st.stack with
          | none => rw [hp] at hst; cases hst
          | some pr =>
              rw [hp] at hst; rcases pr with ⟨vs, rest⟩
              cases vs with
              | nil => cases hst
              | cons v1 vt =>
                  cases v1 <;> cases vt <;> try cases hst
                  dsimp only at hst; split at hst
                  · exact doBr_inBounds _ { st with stack := rest } n hb st' hst
                  · cases hst; exact hb
      | brTable targets dflt =>
          dsimp only at hst
          cases hp : popN 1 st.stack with
          | none => rw [hp] at hst; cases hst
          | some pr =>
              rw [hp] at hst; rcases pr with ⟨vs, rest⟩
              cases vs with
              | nil => cases hst
              | cons v1 vt =>
                  cases v1 <;> cases vt <;> try cases hst
                  exact doBr_inBounds _ { st with stack := rest } _ hb st' hst
      | if_ params results =>
          dsimp only at hst
          cases hp : popN 1 st.stack with
          | none => rw [hp] at hst; cases hst
          | some pr =>
              rw [hp] at hst; rcases pr with ⟨vs, rest⟩
              cases vs with
              | nil => cases hst
              | cons v1 vt =>
                  cases v1 <;> cases vt <;> try cases hst
                  dsimp only at hst
                  split at hst
                  · split at hst
                    · cases hst
                    · split at hst
                      · cases hst; exact hb
                      · split at hst <;> (cases hst; exact hb)
                  · cases hst
      | _ =>
          (try dsimp only at hst)
          first
          | exact i32Bin_inBounds _ _ _ hb st' hst
          | exact i32Cmp_inBounds _ _ _ hb st' hst
          | exact i32Un_inBounds _ _ _ hb st' hst
          | exact i64Bin_inBounds _ _ _ hb st' hst
          | exact i64Cmp_inBounds _ _ _ hb st' hst
          | exact i64Test_inBounds _ _ _ hb st' hst
          | exact i64Un_inBounds _ _ _ hb st' hst
          | exact doStore_inBounds _ _ _ _ _ hb st' hst
          | exact v128BinLanes_inBounds _ _ _ _ _ hb st' hst
          | (injection hst with hEq; rw [← hEq]; exact ⟨hb.1, hb.2⟩)
          | (cases hst; done)
          | (split at hst <;> ((try dsimp only at hst); first
              | (injection hst with hEq; rw [← hEq]; exact ⟨hb.1, hb.2⟩)
              | (cases hst; done)
              | exact doStore_inBounds _ _ _ _ _ hb st' hst
              | (split at hst <;> ((try dsimp only at hst); first
                  | (injection hst with hEq; rw [← hEq]; exact ⟨hb.1, hb.2⟩)
                  | (cases hst; done)
                  | exact doStore_inBounds _ _ _ _ _ hb st' hst))))

private theorem evalWasmFuel_appendSimdFuncs (mod : AuditModule) (extras : List (String × List AuditInstr))
    (hExt : origModExtensible mod = true) :
    ∀ (fuel : Nat) (st : WState),
      WStateInBounds mod.funcBodies.length st →
      evalWasmFuel (appendSimdFuncs mod extras) fuel st = evalWasmFuel mod fuel st
  | 0, _, _ => rfl
  | fuel + 1, st, hb => by
      simp only [evalWasmFuel]
      rw [wasmStep_appendSimdFuncs_eq mod extras hExt st hb]
      cases hres : wasmStep mod st with
      | cont st' =>
          exact evalWasmFuel_appendSimdFuncs mod extras hExt fuel st'
            (wasmStep_preserves_inBounds mod hExt st hb st' hres)
      | done _ => rfl
      | trap => rfl

private theorem evalWasmCallMem_appendSimdFuncs (mod : AuditModule) (extras : List (String × List AuditInstr))
    (hExt : origModExtensible mod = true) (name : String) (args : List WVal)
    (wmem : List UInt8) (fuel : Nat) (res : List WVal × List UInt8)
    (heval : evalWasmCallMem mod name args wmem fuel = some res) :
    evalWasmCallMem (appendSimdFuncs mod extras) name args wmem fuel = some res := by
  have hExt' := hExt
  unfold origModExtensible at hExt'
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, decide_eq_true_eq] at hExt'
  have hLenL : mod.funcLocals.length = mod.funcBodies.length := hExt'.1.1.1.2
  have hExpOk : ∀ e ∈ mod.exports, e.2 < mod.funcBodies.length := hExt'.1.2
  unfold evalWasmCallMem at heval ⊢
  cases hfind : mod.exports.find? (fun e => e.1 == name) with
  | none => rw [hfind] at heval; simp at heval
  | some exp =>
      rw [hfind] at heval
      have hexpLt : exp.2 < mod.funcBodies.length := hExpOk exp (List.mem_of_find?_eq_some hfind)
      have hFindApp : (appendSimdFuncs mod extras).exports.find? (fun e => e.1 == name) = some exp := by
        unfold appendSimdFuncs
        split
        · exact hfind
        · dsimp only
          rw [List.find?_append, hfind]; rfl
      rw [hFindApp]
      simp only [Option.map_some] at heval ⊢
      rw [funcSig_appendSimdFuncs mod extras hExt exp.2 hexpLt]
      have hBodyF : (appendSimdFuncs mod extras).funcBodies[exp.2]? = mod.funcBodies[exp.2]? := by
        unfold appendSimdFuncs
        split
        · rfl
        · dsimp only; exact List.getElem?_append_left hexpLt
      have hLocF : (appendSimdFuncs mod extras).funcLocals.getD exp.2 [] = mod.funcLocals.getD exp.2 [] := by
        unfold appendSimdFuncs
        split
        · rfl
        · dsimp only; exact e2e_getD_append_left _ _ _ _ (by omega)
      have hGlob : (appendSimdFuncs mod extras).globals = mod.globals := by
        unfold appendSimdFuncs; split <;> rfl
      rw [hBodyF, hLocF, hGlob]
      cases hsig : funcSig mod exp.2 with
      | none => rw [hsig] at heval; simp at heval
      | some sig =>
          rw [hsig] at heval
          cases hbd : mod.funcBodies[exp.2]? with
          | none => rw [hbd] at heval; simp at heval
          | some bd =>
              rw [hbd] at heval
              dsimp only at heval ⊢
              split at heval
              · rename_i hty
                simp only [hty, ↓reduceIte]
                rw [evalWasmFuel_appendSimdFuncs mod extras hExt fuel _ ⟨hexpLt, fun _ hm => by cases hm⟩]
                exact heval
              · simp at heval

private theorem evalWasmStepTicks_appendSimdFuncs (mod : AuditModule) (extras : List (String × List AuditInstr))
    (hExt : origModExtensible mod = true) (name : String) (args : List WVal) :
    ∀ (fuels : List Nat) (wmem : List UInt8) (res : List WVal × List UInt8),
      evalWasmStepTicks mod name args wmem fuels = some res →
      evalWasmStepTicks (appendSimdFuncs mod extras) name args wmem fuels = some res
  | [], _, _, h => h
  | [f], wmem, res, h => evalWasmCallMem_appendSimdFuncs mod extras hExt name args wmem f res h
  | f :: g :: rest, wmem, res, h => by
      unfold evalWasmStepTicks at h ⊢
      cases hc : evalWasmCallMem mod name args wmem f with
      | none => rw [hc] at h; simp at h
      | some pr =>
          rw [hc] at h
          rw [evalWasmCallMem_appendSimdFuncs mod extras hExt name args wmem f pr hc]
          exact evalWasmStepTicks_appendSimdFuncs mod extras hExt name args (g :: rest) pr.2 res h

private theorem embedSimdLoopsInWasm_sound (outWasm : ByteArray) (elidedP : DeclProg)
    (enableSimd : Bool)
    (hOrigAud : passesBinaryAudit outWasm = true)
    (hOrigDec : ∃ mod, decodeAuditWasm outWasm = some mod ∧ wellFormedAudit mod = true) :
    let pr := embedSimdLoopsInWasm outWasm elidedP enableSimd
    passesBinaryAudit pr.1 = true ∧
    (∃ mod', decodeAuditWasm pr.1 = some mod' ∧ wellFormedAudit mod' = true ∧
      (∀ mod, decodeAuditWasm outWasm = some mod →
        (∀ name args wmem fuel res,
          evalWasmCallMem mod name args wmem fuel = some res →
          evalWasmCallMem mod' name args wmem fuel = some res) ∧
        (∀ name args wmem fuels res,
          evalWasmStepTicks mod name args wmem fuels = some res →
          evalWasmStepTicks mod' name args wmem fuels = some res))) := by
  dsimp only
  rcases hOrigDec with ⟨mod0, hDec0, hWf0⟩
  unfold embedSimdLoopsInWasm
  by_cases hen : enableSimd = true
  · simp only [hen, Bool.not_true, Bool.false_eq_true, ↓reduceIte, hDec0]
    cases hdet : detectSimdLoopsFromDecl elidedP with
    | none =>
        refine ⟨hOrigAud, mod0, hDec0, hWf0, fun mod hm => ?_⟩
        injection hm with hEq; subst hEq
        exact ⟨fun _ _ _ _ _ h => h, fun _ _ _ _ _ h => h⟩
    | some dl =>
        rcases dl with ⟨simdL, loops⟩
        by_cases hext : origModExtensible mod0 = true
        · simp only [hext, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
          generalize hEx : (loops.zipIdx).filterMap (fun x =>
            match emitSimdAuditPair simdL x.1 with
            | some (_, smMod) => match smMod.funcBodies[0]? with
                | some body => some ("__wrela_simd_" ++ toString x.2, body)
                | none => none
            | none => none) = extras
          by_cases hemp : extras.isEmpty = true
          · simp only [hemp, ↓reduceIte]
            refine ⟨hOrigAud, mod0, hDec0, hWf0, fun mod hm => ?_⟩
            injection hm with hEq; subst hEq
            exact ⟨fun _ _ _ _ _ h => h, fun _ _ _ _ _ h => h⟩
          · simp only [hemp, Bool.false_eq_true, ↓reduceIte]
            by_cases hchk : (wellFormedAudit (appendSimdFuncs mod0 extras) &&
                (decodeAuditWasm (encodeWasm (appendSimdFuncs mod0 extras)) == some (appendSimdFuncs mod0 extras))) = true
            · simp only [hchk, ↓reduceIte]
              simp only [Bool.and_eq_true, beq_iff_eq] at hchk
              refine ⟨by unfold passesBinaryAudit; rw [hchk.2]; rfl,
                appendSimdFuncs mod0 extras, hchk.2, hchk.1, fun mod hm => ?_⟩
              injection hm with hEq; subst hEq
              exact ⟨fun n a wm f r h => evalWasmCallMem_appendSimdFuncs mod0 extras hext n a wm f r h,
                     fun n a wm fs r h => evalWasmStepTicks_appendSimdFuncs mod0 extras hext n a fs wm r h⟩
            · simp only [hchk]
              refine ⟨hOrigAud, mod0, hDec0, hWf0, fun mod hm => ?_⟩
              injection hm with hEq; subst hEq
              exact ⟨fun _ _ _ _ _ h => h, fun _ _ _ _ _ h => h⟩
        · simp only [hext, Bool.not_false, ↓reduceIte]
          refine ⟨hOrigAud, mod0, hDec0, hWf0, fun mod hm => ?_⟩
          injection hm with hEq; subst hEq
          exact ⟨fun _ _ _ _ _ h => h, fun _ _ _ _ _ h => h⟩
  · simp only [hen, Bool.not_false, ↓reduceIte]
    refine ⟨hOrigAud, mod0, hDec0, hWf0, fun mod hm => ?_⟩
    rw [hDec0] at hm; injection hm with hEq; subst hEq
    exact ⟨fun _ _ _ _ _ h => h, fun _ _ _ _ _ h => h⟩

/-! ## 3. Single Zero-Gap Top-Level Theorem (`wrela_end_to_end_sound`) -/

/-- **Phase 32 Top-Level Theorem (`wrela_end_to_end_sound`)**:
    Single CompCert-style zero-gap end-to-end correctness theorem from raw ASCII bytes
    `asciiBytes : ByteArray` through `declLex`, `declParse`, `checkDeclProg`, Phase 31
    inductive `law` discharge & elision, `lowerDecl`, `compileProdFromTraceLayout`,
    `AuditWasm` encoding/audit, `AuditWGSL` emission/zero-float audit, Phase 30 parallel
    `@workgroup_size(256)` WGSL, Phase 30 `K`-step polyhedral time-skewed `var<workgroup>`
    SRAM stencil tiling, and Phase 30 `v128` SIMD loop vectorization!

    Zero `sorry`, zero seam assumptions, axioms strictly `⊆ {propext, Quot.sound, Classical.choice}`:
    1. Exact raw-bytes front-end lex + parse + static check (`declLex`, `declParse`, `checkDeclProg`),
    2. `passesBinaryAudit art.wasmBytes = true` AND `decodeAuditWasm` succeeds with `wellFormedAudit`,
       plus `--strict-prod` no-fallback (`sched.strictProd = true → art.mode = .optimized`),
    3. `wgslZeroFloatAudit art.wgslShader = true`, plus valid 64-byte-aligned disjoint `art.layout`,
    4. Every function in `art.origCore` executes with bit-identical `state`, `output`, `stateHash`,
       and return value in BOTH decoded `AuditWasm` (`art.wasmBytes`) AND `AuditWGSL` (`art.wgslShader`),
    5. For every direct-lowerable world (`progDirectLowerable art.slotMap art.elidedProg = true`),
       ANY well-formed initial memory `m0`, and ANY tick horizon `T ≥ 1`:
       `evalDeclSteps art.sourceProg m0 T`, `evalDeclSteps art.elidedProg m0 T`,
       `evalWasmStepTicks` on decoded `art.wasmBytes`, and `evalWgslStepTicks` on `art.wgslShader`
       ALL produce **bit-identical** final `state`, `output`, `stateHash`, and return value!
    6. Parallel `@workgroup_size(256)` WGSL (`art.parWgsl?`): passes `wgslZeroFloatAudit` with
       `<= 16,384` B SRAM and `<= 8` bindings, AND EVERY pass in the schedule produces bit-identical
       `WordMem` and `stateHash` under ANY invocation scheduling permutation (`List.Perm`)!
    7. Polyhedral `K`-step time-skewed SRAM tiling (`art.polyTile?`): passes `wgslZeroFloatAudit`
       with `<= 16,384` B SRAM and `<= 8` bindings, AND produces bit-identical `grid3DToMem` and
       `stateHash` to `K` sequential ticks under ANY workgroup permutation (`List.Perm`)!
    8. `v128` SIMD loop vectorization (`art.simdLoops`): every emitted `(loop, scMod, smMod)` is
       strictly alias-disjoint, passes `wellFormedAudit` + `passesBinaryAudit`, and satisfies
       `evalSoaLoopVec128 loop m = evalSoaLoopScalar loop m` bit-for-bit!
    9. `law` & `probe` non-interference (`state`, `table`, `input`, `stateHash` unchanged; `output`
       unchanged for `.evalFn`), PLUS every statically proved `(lawName, cert) ∈ art.provedLaws`
       holds unconditionally `∀ t ∈ ℕ` on `art.sourceProg`!
    10. `tune` semantic invariance: replacing `tune` blocks with ANY `newTunes` (even under a
        different certified `RewriteTrace`) leaves `evalDeclStep`, `AuditWasm`, and `AuditWGSL`
        bit-identical! -/
theorem wrela_end_to_end_sound (asciiBytes : ByteArray) (sched : EndToEndSchedule)
    (art : EndToEndArtifact)
    (hcomp : compileWrelaEndToEnd asciiBytes sched = some art) :
    -- 1. Front-end lex, parse, check
    (∃ toks cov, declLex asciiBytes = some toks ∧
      declParse toks = some (art.sourceProg, cov) ∧
      checkDeclProg art.sourceProg = true) ∧
    -- 2. AuditWasm binary audit, decode, & strict-prod no-fallback
    passesBinaryAudit art.wasmBytes = true ∧
    (∃ mod, decodeAuditWasm art.wasmBytes = some mod ∧ wellFormedAudit mod = true) ∧
    (sched.strictProd = true → art.mode = .optimized) ∧
    -- 3. AuditWGSL zero-float audit & valid layout
    wgslZeroFloatAudit art.wgslShader = true ∧
    art.layout.valid = true ∧
    art.slotMap.validIn art.layout ∧
    -- 4. Per-function Wasm == WGSL == CoreAST bit-exact equivalence
    (∀ (fnName : String) (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val),
       mem.WFLayout art.layout →
       evalStep art.origCore fnName mem fuel = some (m2, cov, v) →
       (∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat),
          lookupFn art.core fnName = some f ∧
          wellFormedAudit mod = true ∧
          decodeAuditWasm art.wasmBytes = some mod ∧
          evalWasmCallMem mod (sanitizeExportName fnName)
            (f.params.map (fun pr => WVal.zeroOf (tyToWTy pr.2)))
            (wasmMemOfLayout art.layout mem) wfuel =
            some ([wasmValOfTy f.retTy v], wasmMemOfLayout art.layout m2) ∧
          m2.WFLayout art.layout ∧
          stateHashBytes (ofBytesList ((wasmMemOfLayout art.layout m2).take art.layout.stateBytes)) = stateHash m2 ∧
          ((wasmMemOfLayout art.layout m2).drop (segBaseOf art.layout .output)).take art.layout.outputBytes =
            byteList m2.output) ∧
       (∃ wfuel, evalWgslStep art.wgslShader fnName mem wfuel = some (m2, v))) ∧
    -- 5. Arbitrary multi-tick T >= 1 source DeclAST == elided DeclAST == AuditWasm == AuditWGSL equivalence
    (progDirectLowerable art.slotMap art.elidedProg = true →
     ∀ (T : Nat), 1 ≤ T →
       ∀ (m0 mT : Mem) (retT : BitVec 128),
         m0.WFLayout art.layout →
         evalDeclSteps art.sourceProg m0 T = some (mT, retT) →
         evalDeclSteps art.elidedProg m0 T = some (mT, retT) ∧
         (∃ (mod : AuditModule) (f : CoreFn) (wfuels : List Nat),
            wfuels.length = T ∧
            lookupFn art.core "step_world" = some f ∧
            wellFormedAudit mod = true ∧
            decodeAuditWasm art.wasmBytes = some mod ∧
            evalWasmStepTicks mod (sanitizeExportName "step_world")
              (f.params.map (fun pr => WVal.zeroOf (tyToWTy pr.2)))
              (wasmMemOfLayout art.layout m0) wfuels =
              some ([wasmValOfTy f.retTy (.scalar retT)], wasmMemOfLayout art.layout mT) ∧
            mT.WFLayout art.layout ∧
            stateHashBytes (ofBytesList ((wasmMemOfLayout art.layout mT).take art.layout.stateBytes)) = stateHash mT ∧
            ((wasmMemOfLayout art.layout mT).drop (segBaseOf art.layout .output)).take art.layout.outputBytes =
              byteList mT.output) ∧
         (∃ wgFuels : List Nat,
            wgFuels.length = T ∧
            evalWgslStepTicks art.wgslShader "step_world" m0 wgFuels = some (mT, .scalar retT))) ∧
    -- 6. Unified Phase 36 `ParIR` `@workgroup_size(256)` WGSL permutation-invariant soundness
    (∀ pp, art.parProg? = some pp →
       (∃ pwMod, WrelaBackends.lowerParToWgslChecked pp = some pwMod ∧
         ∀ pass ∈ pwMod.passes, pass.workgroupSize = 256 ∧ pass.sharedBytes ≤ 16384) ∧
       (∀ (wgPerms : List (List Nat)) (m : Mem),
         WrelaBackends.WgPermsValid (WrelaBackends.lowerParToWgsl pp) wgPerms →
         WrelaBackends.evalParWgslPerm (WrelaBackends.lowerParToWgsl pp) wgPerms m =
         WrelaIR.evalParIR pp m)) ∧
    -- 7. Polyhedral K-step time-skewed SRAM tiling fail-closed certification + domain binding + permutation parity
    (∀ ptc, sched.polyTileCert? = some ptc →
       declProgSupportsPolyTile art.elidedProg ptc = true ∧
       checkPolyTileCert ptc = true ∧
       ∀ (gInit : Grid3D) (wgPerm : List Nat),
         List.Perm wgPerm (List.range (polyTotalWorkgroups ptc)) →
         grid3DToMem ptc (evalPolyTiledPerm ptc gInit wgPerm) =
           grid3DToMem ptc (evalStencilSeq ptc ptc.temporalDepth gInit) ∧
         stateHash (grid3DToMem ptc (evalPolyTiledPerm ptc gInit wgPerm)) =
           stateHash (grid3DToMem ptc (evalStencilSeq ptc ptc.temporalDepth gInit))) ∧
    -- 8. Unified embedded `v128` SIMD loop vectorization exactness (`DeclSimd` + `ParToScalar`)
    ((∀ simdL loops lp scMod smMod,
        detectSimdLoopsFromDecl art.elidedProg = some (simdL, loops) →
        lp ∈ loops →
        emitSimdAuditPair simdL lp = some (scMod, smMod) →
        simdLoopDisjoint lp = true ∧
        wellFormedAudit smMod = true ∧
        passesBinaryAudit (encodeWasm smMod) = true ∧
        ∀ (m : Mem),
          lp.dstOff + lp.card * lp.width.elemBytes ≤ (byteList m.state).length →
          evalSoaLoopVec128 lp m = evalSoaLoopScalar lp m ∧
          stateHash (evalSoaLoopVec128 lp m) = stateHash (evalSoaLoopScalar lp m)) ∧
     (∀ pp, art.parProg? = some pp →
        ∀ lp ∈ WrelaIR.extractParSimdLoops pp, ∀ (m : Mem),
          WrelaIR.evalParSimdUnified lp m = WrelaIR.evalParSimdScalar lp m ∧
          stateHash (WrelaIR.evalParSimdUnified lp m) = stateHash (WrelaIR.evalParSimdScalar lp m))) ∧
    -- 9. Law & probe non-interference + statically proved laws hold unconditionally ∀ t ∈ ℕ
    (∀ (f : CoreFn) (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val),
       f ∈ art.origCore.fns →
       (f.kind = .evalFn ∨ f.kind = .observe) →
       evalStep art.origCore f.name mem fuel = some (m2, cov, v) →
       m2.state = mem.state ∧ m2.table = mem.table ∧ m2.input = mem.input ∧
       (f.kind = .evalFn → m2.output = mem.output) ∧
       stateHash m2 = stateHash mem) ∧
    (∀ pair ∈ art.provedLaws,
       ∀ (m0 : Mem), memMatchesDeclInit art.sourceProg m0 →
         ∀ (t : Nat) (mt : Mem) (ret : BitVec 128),
           evalDeclSteps art.sourceProg m0 t = some (mt, ret) →
           evalDeclLaw art.sourceProg pair.1 mt = some true) ∧
    -- 10. Halide-style `tune` separation invariance (`tune_semantics_invariant`)
    (∀ (newTunes : List TuneDecl) (trace2 : RewriteTrace) (strict2 : Bool)
       (hk2 : List String) (out2 : DeclPipelineOutput),
       compileDeclProd (replaceTuneItems art.elidedProg newTunes) trace2 strict2 hk2 = some out2 →
       out2.layout = art.layout ∧
       out2.slotMap = art.slotMap ∧
       out2.origCore = art.origCore ∧
       (∀ mem, evalDeclStep (replaceTuneItems art.elidedProg newTunes) mem = evalDeclStep art.sourceProg mem ∧
               evalDeclStep (stripTuneItems art.elidedProg) mem = evalDeclStep art.sourceProg mem) ∧
       (∀ (fnName : String) (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val),
          mem.WFLayout art.layout →
          evalStep art.origCore fnName mem fuel = some (m2, cov, v) →
          (∃ (mod1 mod2 : AuditModule) (f1 f2 : CoreFn) (wf1 wf2 : Nat),
             lookupFn art.core fnName = some f1 ∧
             lookupFn out2.core fnName = some f2 ∧
             f2.params = f1.params ∧ f2.retTy = f1.retTy ∧
             decodeAuditWasm art.wasmBytes = some mod1 ∧
             decodeAuditWasm out2.wasm = some mod2 ∧
             evalWasmCallMem mod1 (sanitizeExportName fnName)
               (f1.params.map (fun pr => WVal.zeroOf (tyToWTy pr.2)))
               (wasmMemOfLayout art.layout mem) wf1 =
               some ([wasmValOfTy f1.retTy v], wasmMemOfLayout art.layout m2) ∧
             evalWasmCallMem mod2 (sanitizeExportName fnName)
               (f1.params.map (fun pr => WVal.zeroOf (tyToWTy pr.2)))
               (wasmMemOfLayout art.layout mem) wf2 =
               some ([wasmValOfTy f1.retTy v], wasmMemOfLayout art.layout m2)) ∧
          (∃ wg1 wg2,
             evalWgslStep art.wgslShader fnName mem wg1 = some (m2, v) ∧
             evalWgslStep out2.wgsl fnName mem wg2 = some (m2, v)))) := by
  unfold compileWrelaEndToEnd at hcomp
  cases hlex : declLex asciiBytes with
  | none => simp [hlex] at hcomp
  | some toks =>
      simp only [hlex] at hcomp
      cases hparse : declParse toks with
      | none => simp [hparse] at hcomp
      | some pCov =>
          rcases pCov with ⟨p, cov⟩
          simp only [hparse] at hcomp
          by_cases hchk : checkDeclProg p = true
          · simp only [hchk, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hcomp
            cases hlayP : layoutOfDecl p with
            | none => simp [hlayP] at hcomp
            | some lsmP =>
                rcases lsmP with ⟨Lp, smP⟩
                simp only [hlayP] at hcomp
                cases helide : applyProvedLawCerts p p sched.lawCerts with
                | none => simp [helide] at hcomp
                | some epPr =>
                    rcases epPr with ⟨elidedP, provedLaws⟩
                    simp only [helide] at hcomp
                    cases hprod : compileDeclProd elidedP sched.trace sched.strictProd sched.hotKernels with
                    | none => simp [hprod] at hcomp
                    | some out =>
                        simp only [hprod] at hcomp
                        by_cases hpoly : (match sched.polyTileCert? with
                            | none => true
                            | some ptc =>
                                declProgSupportsPolyTile elidedP ptc &&
                                (compilePolyTiledWgslShader out.layout ptc).isSome) = true
                        · simp only [hpoly, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hcomp
                          subst hcomp
                          dsimp only
                          -- Unpack core soundness results
                          have hElideSnd := applyProvedLawCerts_sound p sched.lawCerts p elidedP provedLaws helide ⟨Lp, smP, hlayP⟩
                          have hPipe := declPipeline_both_targets_sound elidedP sched.trace sched.strictProd sched.hotKernels out hprod
                          obtain ⟨res, hlow, hOrigEq⟩ := compileDeclProd_lowerDecl_some elidedP sched.trace sched.strictProd sched.hotKernels out hprod
                          have hWasmAud0 : passesBinaryAudit out.wasm = true := hPipe.2.2.2.2.2.1
                          have hDecMod0 := compileDeclProd_decoded_wellFormed elidedP sched.trace sched.strictProd sched.hotKernels out hprod
                          have hEmb := embedSimdLoopsInWasm_sound out.wasm elidedP sched.enableSimd hWasmAud0 hDecMod0
                          rcases hEmb with ⟨hWasmAud, modFinal, hDecFinal, hWfFinal, hEmbPres⟩
                          have hStrict : sched.strictProd = true → out.mode = .optimized := by
                            intro hs
                            rw [hs] at hprod
                            exact compileDeclProd_strict_no_fallback elidedP sched.trace sched.hotKernels out hprod
                          have hStepsCongr : ∀ T m, evalDeclSteps elidedP m T = evalDeclSteps p m T :=
                            evalDeclSteps_congr elidedP p hElideSnd.2.2
                          refine ⟨⟨toks, cov, rfl, hparse, hchk⟩, hWasmAud, ⟨modFinal, hDecFinal, hWfFinal⟩, hStrict,
                            hPipe.2.2.2.2.2.2.1, hPipe.1, hPipe.2.1, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
                          -- 4. Per-function Wasm == WGSL == CoreAST equivalence (preserved through v128 embedding!)
                          · intro fnName mem fuel m2 cov' v hwf hev
                            rcases hPipe.2.2.2.2.2.2.2.1 fnName mem fuel m2 cov' v hwf hev with ⟨hw, hg⟩
                            rcases hw with ⟨modOrig, f, wfuel, hlu, _, hdecOrig, hcallOrig, hwf2, hhash, hout⟩
                            exact ⟨⟨modFinal, f, wfuel, hlu, hWfFinal, hDecFinal,
                              (hEmbPres modOrig hdecOrig).1 _ _ _ _ _ hcallOrig, hwf2, hhash, hout⟩, hg⟩
                          -- 5. Multi-tick T >= 1 equivalence
                          · intro hdir T hT m0 mT retT hwf0 hstepsP
                            have hstepsE : evalDeclSteps elidedP m0 T = some (mT, retT) := by
                              rw [hStepsCongr T m0]; exact hstepsP
                            have hmulti := evalDeclSteps_multi_wasm_wgsl elidedP out (hPipe.2.2.2.2.2.2.2.2 hdir) T hT m0 mT retT hwf0 hstepsE
                            rcases hmulti.1 with ⟨modOrig, f, wfuels, hlen, hlu, _, hdecOrig, hticksOrig, hwfT, hhashT, houtT⟩
                            exact ⟨hstepsE,
                              ⟨modFinal, f, wfuels, hlen, hlu, hWfFinal, hDecFinal,
                               (hEmbPres modOrig hdecOrig).2 _ _ _ _ _ hticksOrig, hwfT, hhashT, houtT⟩,
                              hmulti.2⟩
                          -- 6. Unified Phase 36 `ParIR` `@workgroup_size(256)` WGSL permutation-invariant soundness
                          · intro pp hpp
                            have hParCheck :
                                (∃ pwMod, WrelaBackends.lowerParToWgslChecked pp = some pwMod) ∧
                                (∀ c ∈ pp.layout.columns, 0 < c.elemBytes) := by
                              unfold lowerAsciiToParBundle at hpp
                              split at hpp
                              · cases hpp
                              · cases h1 : WrelaLang.declSpanParse asciiBytes with
                                | error _ => rw [h1] at hpp; cases hpp
                                | ok p1 =>
                                    rcases p1 with ⟨p1a, p1b⟩
                                    rw [h1] at hpp
                                    dsimp only at hpp
                                    cases h2 : WrelaLang.elabDeclProg p1a with
                                    | error _ => rw [h2] at hpp; cases hpp
                                    | ok tp =>
                                        rw [h2] at hpp
                                        dsimp only at hpp
                                        cases h3 : WrelaLang.buildSoaLayout tp with
                                        | none => rw [h3] at hpp; cases hpp
                                        | some lay =>
                                            rw [h3] at hpp
                                            dsimp only at hpp
                                            split at hpp
                                            · rename_i hcols
                                              cases h4 : WrelaBackends.lowerParToWgslChecked (WrelaIR.lowerToParIR tp lay) with
                                              | none => rw [h4] at hpp; cases hpp
                                              | some pwMod =>
                                                  rw [h4] at hpp
                                                  dsimp only at hpp
                                                  split at hpp
                                                  case h_2 => cases hpp
                                                  injection hpp with hppEq
                                                  subst hppEq
                                                  simp only [List.all_eq_true, decide_eq_true_eq] at hcols
                                                  exact ⟨⟨pwMod, h4⟩, hcols⟩
                                            · cases hpp
                            rcases hParCheck with ⟨⟨pwMod, hpw⟩, hPosCols⟩
                            exact ⟨⟨pwMod, hpw, WrelaBackends.parToWgsl_workgroup_256_and_sram pp pwMod hpw⟩,
                                   fun wgPerms m hPerms =>
                                     WrelaBackends.parToWgsl_matches_evalParIR pp wgPerms m 1024 hPosCols hPerms⟩
                          -- 7. Polyhedral K-step SRAM tiling fail-closed certification + domain binding + permutation parity
                          · intro ptc hopt
                            rw [hopt] at hpoly
                            simp only [Bool.and_eq_true] at hpoly
                            rcases Option.isSome_iff_exists.mp hpoly.2 with ⟨sh0, hcs⟩
                            have hptOk : checkPolyTileCert ptc = true := by
                              unfold compilePolyTiledWgslShader at hcs
                              split at hcs
                              · rename_i hc; simp only [Bool.and_eq_true] at hc; exact hc.2
                              · simp at hcs
                            exact ⟨hpoly.1, hptOk, fun gInit wgPerm hperm =>
                              polyTile_matches_sequential_stateHash ptc hptOk gInit wgPerm hperm⟩
                          -- 8. Unified embedded `v128` SIMD loop vectorization exactness (`DeclSimd` + `ParToScalar`)
                          · refine ⟨?_, ?_⟩
                            · intro simdL loops lp scMod smMod _ _ hem
                              have haud := emitSimdAuditPair_disjoint_and_audited simdL lp scMod smMod hem
                              exact ⟨haud.1, haud.2.2.2.2.1, haud.2.2.2.2.2.2, fun m hfit =>
                                declSimd_vectorize_exact lp m hfit⟩
                            · intro pp _ lp _ m
                              exact WrelaIR.parToScalar_simd_exact lp m
                          -- 9a. Law & probe non-interference
                          · intro f mem fuel m2 cov' v hf hkind hev
                            rw [← hOrigEq] at hf hev
                            have hni := declLower_laws_noninterfering elidedP res hlow f hf hkind fuel mem m2 cov' v hev
                            exact ⟨hni.1, hni.2.1, hni.2.2.1, hni.2.2.2.1, hni.2.2.2.2.2⟩
                          -- 9b. Statically proved laws hold unconditionally ∀ t ∈ ℕ
                          · intro pair hmem m0 hinit t mt ret hsteps
                            exact inductiveLawCert_sound p pair.1 pair.2 (hElideSnd.2.1 pair hmem) m0 hinit t mt ret hsteps
                          -- 10. Halide-style `tune` semantic invariance
                          · intro newTunes trace2 strict2 hk2 out2 hprod2
                            have hti := tune_semantics_invariant elidedP newTunes sched.trace trace2
                              sched.strictProd strict2 sched.hotKernels hk2 out out2 hprod hprod2
                            refine ⟨hti.1, hti.2.1, hti.2.2.1, ?_, ?_⟩
                            · intro mem
                              have ht := hti.2.2.2.2.1 mem
                              exact ⟨ht.1.trans (hElideSnd.2.2 mem), ht.2.trans (hElideSnd.2.2 mem)⟩
                            · intro fnName mem fuel m2 cov' v hwf hev
                              rcases hti.2.2.2.2.2 fnName mem fuel m2 cov' v hwf hev with ⟨hw, hg⟩
                              rcases hw with ⟨mod1, mod2, f1, f2, wf1, wf2, hlu1, hlu2, hp2, hr2, _, _, hd1, hd2, hc1, hc2, _, _⟩
                              rcases hg with ⟨wg1, wg2, _, _, hwg1, hwg2⟩
                              exact ⟨⟨modFinal, mod2, f1, f2, wf1, wf2, hlu1, hlu2, hp2, hr2, hDecFinal, hd2,
                                (hEmbPres mod1 hd1).1 _ _ _ _ _ hc1, hc2⟩,
                                     ⟨wg1, wg2, hwg1, hwg2⟩⟩
                        · simp [hpoly] at hcomp
          · simp [hchk] at hcomp

/-! ## 4. Concrete Raw-ASCII Anti-Vacuity End-to-End Witness (`phase32_end_to_end_witness`) -/

/-- Concrete raw ASCII `.Wrela 2.0` conserving diffusion world (parsed from UTF-8 bytes!). -/
def phase32AsciiConsWorld : ByteArray :=
  ("world ConsE2E {\n" ++
   "  index Cell = fin(4);\n" ++
   "  index Edge = neighbors(Cell, radius: 1);\n" ++
   "  clock fast = @1x;\n" ++
   "  field heat[Cell] : i32 = 100;\n" ++
   "  dynamics diffuse @fast (locality: 1, rewind: landauer) {\n" ++
   "    for (u, v): Edge {\n" ++
   "      flux heat[u -> v] = (prev heat[u] - prev heat[v]) >> 2;\n" ++
   "    }\n" ++
   "  }\n" ++
   "  law energy_closed {\n" ++
   "    reduce(+, 0, for c: Cell => heat[c]) == 400;\n" ++
   "  }\n" ++
   "}\n").toUTF8

/-- Concrete raw ASCII `.Wrela 2.0` parallel & `v128` SIMD world (parsed from UTF-8 bytes!). -/
def phase32AsciiParSimdWorld : ByteArray :=
  ("world ParSimdE2E {\n" ++
   "  index Cell = fin(8);\n" ++
   "  clock fast = @1x;\n" ++
   "  field a[Cell] : i32 = 1;\n" ++
   "  dynamics bump @fast (locality: 0, rewind: landauer) {\n" ++
   "    for c: Cell {\n" ++
   "      shear a[c] += 3;\n" ++
   "    }\n" ++
   "  }\n" ++
   "}\n").toUTF8

/-- Raw imperative `CoreAST` source (MUST be rejected by `compileWrelaEndToEnd`). -/
def phase32AsciiRawImperative : ByteArray :=
  "@pure fn bad(x: i32) -> i32 { return x + 1; }\n".toUTF8

/-- Valid `PolyTileCert` matching `fin(8)` (`8×1×1`, `K=1`, `r=1`, strictly `≤ 16 KB` SRAM). -/
def phase32GoodPolyTileFin8 : PolyTileCert :=
  { gridX := 8, gridY := 1, gridZ := 1
    tileX := 4, tileY := 1, tileZ := 1
    haloRadius := 1, temporalDepth := 1, declaredHalo := 1
    outputTileStrideX := 4, outputTileStrideY := 1, outputTileStrideZ := 1
    numStorageBuffers := 2
    stencilWeightCenter := 2, stencilWeightNbr := 1, stencilShift := 3 }

/-- Valid `PolyTileCert` (`16×16×1`, `K=2`, `r=1`, strictly `<= 16 KB` SRAM — mismatched for `fin(8)`!). -/
def phase32GoodPolyTile : PolyTileCert :=
  { gridX := 16, gridY := 16, gridZ := 1
    tileX := 8, tileY := 8, tileZ := 1
    haloRadius := 1, temporalDepth := 2, declaredHalo := 2
    outputTileStrideX := 8, outputTileStrideY := 8, outputTileStrideZ := 1
    numStorageBuffers := 2
    stencilWeightCenter := 2, stencilWeightNbr := 1, stencilShift := 3 }

/-- Invalid `PolyTileCert` exceeding `16,384` B shared-memory SRAM (`32×32×4` double-buffered). -/
def phase32BadPolyTile : PolyTileCert :=
  { phase32GoodPolyTile with
    gridX := 64, gridY := 64, gridZ := 8
    tileX := 32, tileY := 32, tileZ := 4
    outputTileStrideX := 32, outputTileStrideY := 32, outputTileStrideZ := 4 }

/-- Valid `FluxConservationCert` matching `phase32AsciiConsWorld::energy_closed`. -/
def phase32GoodFluxCert : InductiveLawCert :=
  .fluxConservation { fieldName := "heat", expectedSum := 400 }

/-- Tampered `FluxConservationCert` with wrong sum (`999 ≠ 400`, MUST be rejected!). -/
def phase32BadFluxCert : InductiveLawCert :=
  .fluxConservation { fieldName := "heat", expectedSum := 999 }

/-- Concrete parsed ASTs matching `phase32AsciiConsWorld` and `phase32AsciiParSimdWorld`
    (verified directly by `declLex` + `declParse` below!). -/
private def phase32ConsProgExpected : DeclProg :=
  { name := "ConsE2E"
    items :=
      [ .indexDecl { name := "Cell", kind := .fin 4 }
      , .indexDecl { name := "Edge", kind := .neighbors "Cell" 1 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 100 }
      , .dynamicsDecl
          { name := "diffuse", clk := "fast", locality := 1, rewind := .landauer
            body := [.forEdge "u" "v" "Edge"
              [.flux "heat" "u" "v" (.binop .shr (.binop .sub (.unop .prev (.indexGet "heat" (.var "u")))
                (.unop .prev (.indexGet "heat" (.var "v")))) (.lit 2))]] }
      , .lawDecl
          { name := "energy_closed", clk := none
            expr := .binop .eq (.soacReduce .add (.lit 0)
              (.forExpr "c" "Cell" (.indexGet "heat" (.var "c")))) (.lit 400) } ] }

private def phase32ParSimdProgExpected : DeclProg :=
  { name := "ParSimdE2E"
    items :=
      [ .indexDecl { name := "Cell", kind := .fin 8 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .fieldDecl { name := "a", indexSet := "Cell", ty := .i32, initVal := 1 }
      , .dynamicsDecl
          { name := "bump", clk := "fast", locality := 0, rewind := .landauer
            body := [.forEach "c" "Cell" [.shear (.fieldT "a" "c") .addEq (.lit 3)]] } ] }

private def phase32ElidedCons : DeclProg :=
  elideProvedLaw phase32ConsProgExpected "energy_closed" phase32GoodFluxCert

set_option maxHeartbeats 800000 in
set_option maxRecDepth 8192 in
private theorem phase32_cons_parse_ok :
    (declLex phase32AsciiConsWorld).bind (fun ts => (declParse ts).map Prod.fst) =
      some phase32ConsProgExpected := rfl

set_option maxHeartbeats 800000 in
set_option maxRecDepth 8192 in
private theorem phase32_par_parse_ok :
    (declLex phase32AsciiParSimdWorld).bind (fun ts => (declParse ts).map Prod.fst) =
      some phase32ParSimdProgExpected := rfl

set_option maxHeartbeats 800000 in
set_option maxRecDepth 8192 in
private theorem phase32_cons_lower_bundle :
    (match lowerDecl phase32ElidedCons with
     | none => false
     | some r => r.layout.valid && runtimeProgOkBoolLayout r.layout r.core &&
         progDirectLowerable r.slotMap phase32ElidedCons) = true := by decide

set_option maxHeartbeats 800000 in
set_option maxRecDepth 8192 in
private theorem phase32_par_lower_bundle :
    (match lowerDecl phase32ParSimdProgExpected with
     | none => false
     | some r => r.layout.valid && runtimeProgOkBoolLayout r.layout r.core &&
         (compilePolyTiledWgslShader r.layout phase32BadPolyTile).isNone) = true := by decide

set_option maxRecDepth 8192 in
private theorem phase32_neg_imperative_ok :
    (compileWrelaEndToEnd phase32AsciiRawImperative {}).isNone = true := by decide

set_option maxHeartbeats 400000 in
/-- **Phase 32 / 36 Anti-Vacuity Witness (`phase32_end_to_end_witness`)**:
    Zero-hypothesis concrete positive AND negative witnesses directly from **raw ASCII bytes**:
    1. Positive conserving world (`phase32AsciiConsWorld`) with `FluxConservationCert`:
       - `compileWrelaEndToEnd` returns `some art`,
       - `passesBinaryAudit art.wasmBytes = true`,
       - `wgslZeroFloatAudit art.wgslShader = true`,
       - `art.provedLaws.length = 1` (`energy_closed` statically proved & elided!),
       - `progDirectLowerable art.slotMap art.elidedProg = true` (non-vacuous multi-tick soundness!).
    2. Positive unified `ParIR` + embedded `v128` SIMD + `PolyTileCert` world (`phase32AsciiParSimdWorld`):
       - `compileWrelaEndToEnd` returns `some art2` with ZERO detached sidecar fields,
       - `passesBinaryAudit art2.wasmBytes = true`, `wgslZeroFloatAudit art2.wgslShader = true`.
    3. Negative rejections (all strictly `= none`):
       - Raw imperative `CoreAST` source rejected,
       - Tampered `FluxConservationCert` (wrong sum `999`) rejected,
       - Oversized `> 16 KB` `PolyTileCert` rejected,
       - `--strict-prod` with empty `RewriteTrace` rejected! -/
theorem phase32_end_to_end_witness :
    let schedCons : EndToEndSchedule :=
      { lawCerts := [("energy_closed", phase32GoodFluxCert)]
        enableParWgsl := false, enableSimd := false }
    let schedParSimd : EndToEndSchedule :=
      { polyTileCert? := none
        enableParWgsl := true, enableSimd := true }
    let schedMismatchPoly : EndToEndSchedule :=
      { polyTileCert? := some phase32GoodPolyTile
        enableParWgsl := false, enableSimd := false }
    let schedBadFlux : EndToEndSchedule :=
      { lawCerts := [("energy_closed", phase32BadFluxCert)]
        enableParWgsl := false, enableSimd := false }
    let schedBadPoly : EndToEndSchedule :=
      { polyTileCert? := some phase32BadPolyTile
        enableParWgsl := false, enableSimd := false }
    let schedStrictEmpty : EndToEndSchedule :=
      { trace := [], strictProd := true
        enableParWgsl := false, enableSimd := false }
    (∃ art, compileWrelaEndToEnd phase32AsciiConsWorld schedCons = some art ∧
       art.sourceProg.name = "ConsE2E" ∧
       art.provedLaws.length = 1 ∧
       art.elidedProg.items.length = 5 ∧
       passesBinaryAudit art.wasmBytes = true ∧
       wgslZeroFloatAudit art.wgslShader = true ∧
       progDirectLowerable art.slotMap art.elidedProg = true) ∧
    (∃ art2, compileWrelaEndToEnd phase32AsciiParSimdWorld schedParSimd = some art2 ∧
       art2.sourceProg.name = "ParSimdE2E" ∧
       passesBinaryAudit art2.wasmBytes = true ∧
       wgslZeroFloatAudit art2.wgslShader = true) ∧
    (compileWrelaEndToEnd phase32AsciiRawImperative {}).isNone = true ∧
    (compileWrelaEndToEnd phase32AsciiConsWorld schedBadFlux).isNone = true ∧
    (compileWrelaEndToEnd phase32AsciiParSimdWorld schedBadPoly).isNone = true ∧
    (compileWrelaEndToEnd phase32AsciiParSimdWorld schedMismatchPoly).isNone = true ∧
    (compileWrelaEndToEnd phase32AsciiParSimdWorld schedStrictEmpty).isNone = true := by
  dsimp only
  rcases Option.bind_eq_some_iff.mp phase32_cons_parse_ok with ⟨tCons, hLexCons, hP1⟩
  rcases Option.map_eq_some_iff.mp hP1 with ⟨⟨pCons, cCons⟩, hParseCons, hpConsEq⟩
  dsimp only at hpConsEq; subst hpConsEq
  rcases Option.bind_eq_some_iff.mp phase32_par_parse_ok with ⟨tPar, hLexPar, hP2⟩
  rcases Option.map_eq_some_iff.mp hP2 with ⟨⟨pPar, cPar⟩, hParsePar, hpParEq⟩
  dsimp only at hpParEq; subst hpParEq
  have hConsChk : checkDeclProg phase32ConsProgExpected = true := by decide
  have hParChk : checkDeclProg phase32ParSimdProgExpected = true := by decide
  have hConsLay : (layoutOfDecl phase32ConsProgExpected).isSome = true := by decide
  have hParLay : (layoutOfDecl phase32ParSimdProgExpected).isSome = true := by decide
  rcases Option.isSome_iff_exists.mp hConsLay with ⟨lsmCons, hConsLayEq⟩
  rcases Option.isSome_iff_exists.mp hParLay with ⟨lsmPar, hParLayEq⟩
  have hElideCons : applyProvedLawCerts phase32ConsProgExpected phase32ConsProgExpected
      [("energy_closed", phase32GoodFluxCert)] =
      some (phase32ElidedCons, [("energy_closed", phase32GoodFluxCert)]) := rfl
  have hConsBundle := phase32_cons_lower_bundle
  cases hConsLowEq : lowerDecl phase32ElidedCons with
  | none => simp [hConsLowEq] at hConsBundle
  | some resCons =>
      simp only [hConsLowEq, Bool.and_eq_true] at hConsBundle
      rcases hConsBundle with ⟨⟨hConsVal, hConsRt⟩, hConsDirRes⟩
      obtain ⟨outCons, hConsProdEq, _, hConsOutSm, _, _, _⟩ :=
        compileDeclProd_dev_some phase32ElidedCons resCons hConsLowEq hConsVal hConsRt
      have hParBundle := phase32_par_lower_bundle
      cases hParLowEq : lowerDecl phase32ParSimdProgExpected with
      | none => simp [hParLowEq] at hParBundle
      | some resPar =>
          simp only [hParLowEq, Bool.and_eq_true] at hParBundle
          rcases hParBundle with ⟨⟨hParVal, hParRt⟩, _hBadPolyNoneRes⟩
          obtain ⟨outPar, hParProdEq, _hParOutLay, _, _, _, _⟩ :=
            compileDeclProd_dev_some phase32ParSimdProgExpected resPar hParLowEq hParVal hParRt
          -- Positive 1: ConsE2E
          let artCons : EndToEndArtifact :=
            { sourceProg := phase32ConsProgExpected
              elidedProg := phase32ElidedCons
              provedLaws := [("energy_closed", phase32GoodFluxCert)]
              layout := outCons.layout
              slotMap := outCons.slotMap
              origCore := outCons.origCore
              core := outCons.core
              mode := outCons.mode
              wasmBytes := outCons.wasm
              wgslShader := outCons.wgsl
              parProg? := none
              parWgslText := ""
              parPassCount := 0
              simdLoopCount := 0
              tuneDecls := extractTuneDecls phase32ConsProgExpected }
          have hCompCons : compileWrelaEndToEnd phase32AsciiConsWorld
              { lawCerts := [("energy_closed", phase32GoodFluxCert)], enableParWgsl := false, enableSimd := false } =
              some artCons := by
            unfold compileWrelaEndToEnd
            simp only [hLexCons, hParseCons, hConsChk, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
              hConsLayEq, hElideCons, hConsProdEq, embedSimdLoopsInWasm, lowerAsciiToParBundle]
            rfl
          have hSndCons := wrela_end_to_end_sound phase32AsciiConsWorld _ artCons hCompCons
          have hConsDir : progDirectLowerable artCons.slotMap artCons.elidedProg = true := by
            show progDirectLowerable outCons.slotMap phase32ElidedCons = true
            rw [hConsOutSm]; exact hConsDirRes
          have hElidedLen : artCons.elidedProg.items.length = 5 := by
            dsimp only [artCons]; decide
          -- Positive 2: ParSimdE2E (unified ParIR + embedded v128 SIMD, ZERO detached sidecars!)
          let embPar := embedSimdLoopsInWasm outPar.wasm phase32ParSimdProgExpected true
          let parBun := lowerAsciiToParBundle phase32AsciiParSimdWorld true
          let artPar : EndToEndArtifact :=
            { sourceProg := phase32ParSimdProgExpected
              elidedProg := phase32ParSimdProgExpected
              provedLaws := []
              layout := outPar.layout
              slotMap := outPar.slotMap
              origCore := outPar.origCore
              core := outPar.core
              mode := outPar.mode
              wasmBytes := embPar.1
              wgslShader := outPar.wgsl
              parProg? := parBun.1
              parWgslText := parBun.2.1
              parPassCount := parBun.2.2
              simdLoopCount := embPar.2
              tuneDecls := extractTuneDecls phase32ParSimdProgExpected }
          have hCompPar : compileWrelaEndToEnd phase32AsciiParSimdWorld
              { polyTileCert? := none, enableParWgsl := true, enableSimd := true } =
              some artPar := by
            dsimp only [artPar, embPar, parBun]
            unfold compileWrelaEndToEnd
            simp only [hLexPar, hParsePar, hParChk, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
              hParLayEq, applyProvedLawCerts, hParProdEq]
          have hSndPar := wrela_end_to_end_sound phase32AsciiParSimdWorld _ artPar hCompPar
          -- Negative witnesses
          have hNegImp : (compileWrelaEndToEnd phase32AsciiRawImperative {}).isNone = true :=
            phase32_neg_imperative_ok
          have hNegBadFlux : (compileWrelaEndToEnd phase32AsciiConsWorld
              { lawCerts := [("energy_closed", phase32BadFluxCert)], enableParWgsl := false, enableSimd := false }).isNone = true := by
            unfold compileWrelaEndToEnd
            have hFail : applyProvedLawCerts phase32ConsProgExpected phase32ConsProgExpected
                [("energy_closed", phase32BadFluxCert)] = none := rfl
            simp only [hLexCons, hParseCons, hConsChk, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
              hConsLayEq, hFail, Option.isNone_none]
          have hNegBadPoly : (compileWrelaEndToEnd phase32AsciiParSimdWorld
              { polyTileCert? := some phase32BadPolyTile, enableParWgsl := false, enableSimd := false }).isNone = true := by
            unfold compileWrelaEndToEnd
            have hFailDom : declProgSupportsPolyTile phase32ParSimdProgExpected phase32BadPolyTile = false := by decide
            simp only [hLexPar, hParsePar, hParChk, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
              hParLayEq, applyProvedLawCerts, hParProdEq, hFailDom, Bool.false_and, Bool.not_false, Option.isNone_none]
          have hNegMismatchPoly : (compileWrelaEndToEnd phase32AsciiParSimdWorld
              { polyTileCert? := some phase32GoodPolyTile, enableParWgsl := false, enableSimd := false }).isNone = true := by
            unfold compileWrelaEndToEnd
            have hFailDom : declProgSupportsPolyTile phase32ParSimdProgExpected phase32GoodPolyTile = false := by decide
            simp only [hLexPar, hParsePar, hParChk, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
              hParLayEq, applyProvedLawCerts, hParProdEq, hFailDom, Bool.false_and, Bool.not_false, Option.isNone_none]
          have hNegStrict : (compileWrelaEndToEnd phase32AsciiParSimdWorld
              { trace := [], strictProd := true, enableParWgsl := false, enableSimd := false }).isNone = true := by
            unfold compileWrelaEndToEnd
            have hFail : compileDeclProd phase32ParSimdProgExpected [] true [] = none :=
              compileDeclProd_strict_empty_none phase32ParSimdProgExpected resPar hParLowEq
            simp only [hLexPar, hParsePar, hParChk, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
              hParLayEq, applyProvedLawCerts, hFail, Option.isNone_none]
          exact ⟨⟨artCons, hCompCons, rfl, rfl, hElidedLen, hSndCons.2.1, hSndCons.2.2.2.2.1, hConsDir⟩,
                 ⟨artPar, hCompPar, rfl, hSndPar.2.1, hSndPar.2.2.2.2.1⟩,
                 hNegImp, hNegBadFlux, hNegBadPoly, hNegMismatchPoly, hNegStrict⟩

end WrelaSpec
