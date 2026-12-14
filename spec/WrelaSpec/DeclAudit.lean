/-
  WrelaSpec.DeclAudit — Phase 27 Grand End-to-End Declarative Closure
  (Phases 22 to 27: `DeclAST` -> `DeclRender` -> `DeclLex` -> `DeclParse` ->
  `DeclCheck` -> `DeclLower` -> `DeclPipeline` -> `DeclGodel` -> `AuditWasm` &
  zero-float `AuditWGSL` & `< 2 MB` `SeedBundle`).

  Unifies every declarative soundness theorem across Phases 22 to 26 into three
  top-level audited closure theorems with zero TCB growth and strict §1.7 Option B
  non-vitalist naming hygiene.
-/
import WrelaSpec.DeclGodel

namespace WrelaSpec

/-! ## 1. Round-Trip Bridges for `lowerBundleSource` and `declGodelSwitchSource` -/

/-- Helper extracting explicit `declLex` and `declParse` witnesses from `decl_roundtrip_sound`. -/
private theorem decl_roundtrip_parts (p : DeclProg) (seed : Nat) (h : DeclProgWF p) :
    ∃ toks cov, declLex (declRenderBytes p seed) = some toks ∧ declParse toks = some (p, cov) := by
  obtain ⟨cov, hrt⟩ := decl_roundtrip_sound p seed h
  unfold declLexAndParse at hrt
  cases hlex : declLex (declRenderBytes p seed) with
  | none => simp [hlex] at hrt
  | some toks =>
      simp only [hlex] at hrt
      exact ⟨toks, cov, rfl, hrt⟩

/-- Compiling rendered declarative `.Wrela 2.0` source bytes through `lowerBundleSource`
    agrees identically with `lowerBundle` on the underlying `DeclProg` for every
    well-formed program and arbitrary hostile unparsing seed. -/
theorem lowerBundleSource_declRenderBytes (p : DeclProg) (seed : Nat) (h : DeclProgWF p)
    (trace : RewriteTrace) (strictProd : Bool) (gzipPayloadBytes : Nat)
    (hotKernels : List String) :
    lowerBundleSource (declRenderBytes p seed) trace strictProd gzipPayloadBytes hotKernels =
      lowerBundle p trace strictProd gzipPayloadBytes hotKernels := by
  obtain ⟨toks, cov, hlex, hparse⟩ := decl_roundtrip_parts p seed h
  unfold lowerBundleSource
  simp only [hlex, hparse]

/-- Validating rendered declarative `.Wrela 2.0` source bytes through `declGodelSwitchSource`
    agrees identically with `declGodelSwitchCheck` on the underlying `DeclProg` pair. -/
theorem declGodelSwitchSource_declRenderBytes (pCur pCand : DeclProg) (s1 s2 : Nat)
    (h1 : DeclProgWF pCur) (h2 : DeclProgWF pCand)
    (trace : RewriteTrace) (strictProd : Bool) (c : LayerAConstraint)
    (hotKernels : List String) :
    declGodelSwitchSource (declRenderBytes pCur s1) (declRenderBytes pCand s2) trace strictProd c hotKernels =
      declGodelSwitchCheck pCur pCand trace strictProd c hotKernels := by
  obtain ⟨t1, c1, hlex1, hparse1⟩ := decl_roundtrip_parts pCur s1 h1
  obtain ⟨t2, c2, hlex2, hparse2⟩ := decl_roundtrip_parts pCand s2 h2
  unfold declGodelSwitchSource
  simp only [hlex1, hlex2, hparse1, hparse2]

/-! ## 2. Phase 27 Top-Level Closure Theorems -/

/-- **Phase 27 Theorem 1 (`decl_full_pipeline_closure`)**:
    End-to-end closure from hostile-unparsed `.Wrela 2.0` UTF-8 source bytes through
    `DeclLex`, `DeclParse`, `DeclCheck`, `DeclLower`, `DeclPipeline`, and `DeclGodel.lowerBundle`:
    1. Exact round-trip lex + parse preservation (`declParse (declLex src) = some (p, cov)`),
    2. Compile-time `< 2 MB` `SeedBundle` budget & Mobile Safari `<= 128 MB` RAM cap,
    3. Valid 64-byte-aligned synthesized `MemoryLayout`,
    4. Strict `--strict-prod` no-fallback guarantee (`strictProd = true → out.mode = .optimized`),
    5. Certified dual-backend outputs (`passesBinaryAudit out.wasm = true` AND
       `wgslZeroFloatAudit out.wgsl = true`),
    6. Every `law_*`/`probe_*` observer leaves `state`, `table`, `input`, and `stateHash`
       bit-identical (zero interference),
    7. Bit-exact `evalDeclStep == evalStep == AuditWasm == AuditWGSL` operational equivalence! -/
theorem decl_full_pipeline_closure (p : DeclProg) (seed : Nat) (hwf : DeclProgWF p)
    (trace : RewriteTrace) (strictProd : Bool) (gzipPayloadBytes : Nat)
    (hotKernels : List String) (out : DeclPipelineOutput) (manifest : BundleManifest)
    (h : lowerBundleSource (declRenderBytes p seed) trace strictProd gzipPayloadBytes hotKernels = some (out, manifest)) :
    (∃ toks cov, declLex (declRenderBytes p seed) = some toks ∧ declParse toks = some (p, cov)) ∧
    manifest.bundleBytes = gzipPayloadBytes ∧
    0 < manifest.budgetBytes ∧
    manifest.bundleBytes ≤ manifest.budgetBytes ∧
    manifest.budgetBytes ≤ maxSeedBundleBudgetBytes ∧
    manifest.safariRamCapBytes ≤ safariSafeModeRamCapBytes ∧
    out.layout.valid = true ∧
    (strictProd = true → out.mode = .optimized) ∧
    passesBinaryAudit out.wasm = true ∧
    wgslZeroFloatAudit out.wgsl = true ∧
    (∀ (f : CoreFn) (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val),
       f ∈ out.origCore.fns →
       (f.kind = .evalFn ∨ f.kind = .observe) →
       evalStep out.origCore f.name mem fuel = some (m2, cov, v) →
       m2.state = mem.state ∧ m2.table = mem.table ∧ m2.input = mem.input ∧
       (f.kind = .evalFn → m2.output = mem.output) ∧
       stateHash m2 = stateHash mem) ∧
    (∀ (fnName : String) (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val),
       mem.WFLayout out.layout →
       evalStep out.origCore fnName mem fuel = some (m2, cov, v) →
       (∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat),
          lookupFn out.core fnName = some f ∧
          wellFormedAudit mod = true ∧
          decodeAuditWasm out.wasm = some mod ∧
          evalWasmCallMem mod (sanitizeExportName fnName)
            (f.params.map (fun pr => WVal.zeroOf (tyToWTy pr.2)))
            (wasmMemOfLayout out.layout mem) wfuel =
            some ([wasmValOfTy f.retTy v], wasmMemOfLayout out.layout m2) ∧
          m2.WFLayout out.layout ∧
          stateHashBytes (ofBytesList ((wasmMemOfLayout out.layout m2).take out.layout.stateBytes)) = stateHash m2 ∧
          ((wasmMemOfLayout out.layout m2).drop (segBaseOf out.layout .output)).take out.layout.outputBytes =
            byteList m2.output) ∧
       (∃ wfuel, evalWgslStep out.wgsl fnName mem wfuel = some (m2, v))) ∧
    (progDirectLowerable out.slotMap p = true →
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
        (∃ wfuel, evalWgslStep out.wgsl "step_world" mem wfuel = some (m2, .scalar ret))) := by
  have hRT := decl_roundtrip_parts p seed hwf
  rw [lowerBundleSource_declRenderBytes p seed hwf] at h
  have hBud := lowerBundle_budget_sound p trace strictProd gzipPayloadBytes hotKernels out manifest h
  unfold lowerBundle at h
  cases hb : (extractBundleDecls p).head? with
  | none => simp [hb] at h
  | some b =>
      simp only [hb] at h
      by_cases hchk : checkBundleBudget b gzipPayloadBytes = true
      · simp only [hchk, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
        cases hc : compileDeclProd p trace strictProd hotKernels with
        | none => simp [hc] at h
        | some out0 =>
            simp only [hc, Option.some.injEq, Prod.mk.injEq] at h
            obtain ⟨hout, _⟩ := h
            subst hout
            have hSnd := declPipeline_both_targets_sound p trace strictProd hotKernels out0 hc
            have hOrigRes : ∃ res, lowerDecl p = some res ∧ res.core = out0.origCore := by
              unfold compileDeclProd at hc
              cases hlow : lowerDecl p with
              | none => simp [hlow] at hc
              | some res =>
                  simp only [hlow] at hc
                  cases hp : compileProdFromTraceLayout res.layout res.core trace strictProd hotKernels with
                  | none => simp [hp] at hc
                  | some prodOut =>
                      simp only [hp] at hc
                      cases hw : compileWgslLayout res.layout prodOut.core with
                      | none => simp [hw] at hc
                      | some wgslOut =>
                          simp only [hw, Option.some.injEq] at hc
                          subst hc; exact ⟨res, rfl, rfl⟩
            obtain ⟨res, hlow, hOrig⟩ := hOrigRes
            have hLawNI : ∀ (f : CoreFn) (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val),
                f ∈ out0.origCore.fns →
                (f.kind = .evalFn ∨ f.kind = .observe) →
                evalStep out0.origCore f.name mem fuel = some (m2, cov, v) →
                m2.state = mem.state ∧ m2.table = mem.table ∧ m2.input = mem.input ∧
                (f.kind = .evalFn → m2.output = mem.output) ∧
                stateHash m2 = stateHash mem := by
              intro f mem fuel m2 cov v hf hkind hev
              rw [← hOrig] at hf hev
              have hni := declLower_laws_noninterfering p res hlow f hf hkind fuel mem m2 cov v hev
              exact ⟨hni.1, hni.2.1, hni.2.2.1, hni.2.2.2.1, hni.2.2.2.2.2⟩
            exact ⟨hRT, hBud.1, hBud.2.1, hBud.2.2.1, hBud.2.2.2.1, hBud.2.2.2.2.1,
              hBud.2.2.2.2.2.1, hBud.2.2.2.2.2.2.2.2, hBud.2.2.2.2.2.2.1, hBud.2.2.2.2.2.2.2.1,
              hLawNI, hSnd.2.2.2.2.2.2.2.1, hSnd.2.2.2.2.2.2.2.2⟩
      · have hf := Bool.eq_false_iff.mpr hchk
        simp [hf] at h

/-- **Phase 27 Theorem 2 (`decl_godel_closure_sound`)**:
    End-to-end closure for live self-modification on rendered `.Wrela 2.0` source pairs:
    proves constitutional & `law` preservation, exact `MemoryLayout`/`DeclSlotMap` ABI
    compatibility, Layer-A guard & transitive `law`-callee immutability, dual-backend
    `AuditWasm` & zero-float `AuditWGSL` certification, and `tune`-stripping semantic
    invariance (`evalDeclStep (stripTuneItems pCand) = evalDeclStep pCand`). -/
theorem decl_godel_closure_sound (pCur pCand : DeclProg) (s1 s2 : Nat)
    (h1 : DeclProgWF pCur) (h2 : DeclProgWF pCand)
    (trace : RewriteTrace) (strictProd : Bool) (c : LayerAConstraint)
    (hotKernels : List String) (gout : DeclGodelOutput)
    (h : declGodelSwitchSource (declRenderBytes pCur s1) (declRenderBytes pCand s2) trace strictProd c hotKernels = some gout) :
    pCand.name = pCur.name ∧
    constitutionItems pCand = constitutionItems pCur ∧
    extractLawDecls pCand = extractLawDecls pCur ∧
    gout.candOut.layout = gout.curOut.layout ∧
    gout.candOut.slotMap = gout.curOut.slotMap ∧
    checkLayerAInvariants gout.candOut.core c = true ∧
    (c.floorGuardFn ≠ "" → lookupFn gout.candOut.core c.floorGuardFn = lookupFn gout.curOut.core c.floorGuardFn) ∧
    (c.energyConservedFn ≠ "" → lookupFn gout.candOut.core c.energyConservedFn = lookupFn gout.curOut.core c.energyConservedFn) ∧
    (∀ s ∈ protectedStepClosure pCur c,
       lookupStepDecl pCand s = lookupStepDecl pCur s ∧
       lookupFn gout.candOut.core ("step_" ++ s) = lookupFn gout.curOut.core ("step_" ++ s)) ∧
    (strictProd = true → gout.candOut.mode = .optimized) ∧
    passesBinaryAudit gout.candOut.wasm = true ∧
    wgslZeroFloatAudit gout.candOut.wgsl = true ∧
    (∀ mem, evalDeclStep (stripTuneItems pCand) mem = evalDeclStep pCand mem) := by
  rw [declGodelSwitchSource_declRenderBytes pCur pCand s1 s2 h1 h2] at h
  have hS := declGodelSwitch_sound pCur pCand trace strictProd c hotKernels gout h
  exact ⟨hS.1, hS.2.1, hS.2.2.1, hS.2.2.2.1, hS.2.2.2.2.1, hS.2.2.2.2.2.1,
    hS.2.2.2.2.2.2.1, hS.2.2.2.2.2.2.2.1, hS.2.2.2.2.2.2.2.2.1,
    hS.2.2.2.2.2.2.2.2.2.1, hS.2.2.2.2.2.2.2.2.2.2.1, hS.2.2.2.2.2.2.2.2.2.2.2.1,
    fun mem => evalDeclStep_stripTuneItems pCand mem⟩

/-! ## 3. Phase 27 Concrete Anti-Vacuity Closure Witnesses -/

private theorem phase26BaseWorld_wf : DeclProgWF phase26BaseWorld := by
  simp [DeclProgWF, phase26BaseWorld, worldItemWF, declTyWF, declExprWF, declExprListWF,
    dynStmtListWF, dynStmtWF, shearTargetWF]
  repeat (first | constructor | decide)

private theorem phase26ValidCand_wf :
    DeclProgWF (applyDeclMutations phase26BaseWorld phase26ValidMutations) := by
  simp [DeclProgWF, applyDeclMutations, applyDeclMutation, replaceTuneItems, tuneFiltered,
    isTuneItem, phase26BaseWorld, phase26ValidMutations, worldItemWF, declTyWF, declExprWF,
    declExprListWF, dynStmtListWF, dynStmtWF, shearTargetWF]
  repeat (first | constructor | decide)

private theorem phase26HostileFloorGuard_wf : DeclProgWF phase26HostileFloorGuardWorld := by
  simp [DeclProgWF, phase26HostileFloorGuardWorld, applyDeclMutation, phase26BaseWorld,
    worldItemWF, declTyWF, declExprWF, declExprListWF, dynStmtListWF, dynStmtWF, shearTargetWF]
  repeat (first | constructor | decide)

private theorem phase26HostileLawHelper_wf : DeclProgWF phase26HostileLawHelperWorld := by
  simp [DeclProgWF, phase26HostileLawHelperWorld, applyDeclMutation, phase26BaseWorld,
    worldItemWF, declTyWF, declExprWF, declExprListWF, dynStmtListWF, dynStmtWF, shearTargetWF]
  repeat (first | constructor | decide)

/-- **Phase 27 Theorem 3 (`phase27_showcase_anti_vacuity`)**:
    End-to-end rendered-source positive and negative anti-vacuity witnesses closing
    Phases 22 through 27:
    1. Positive rendered-source `SeedBundle` closure (`lowerBundleSource` on hostile-unparsed
       bytes succeeds with `< 2 MB` budget, `AuditWasm` binary audit, zero-float `AuditWGSL`),
    2. Positive rendered-source live Gödel self-modification under non-empty Layer-A
       `step_floor_guard` (`declGodelSwitchSource` succeeds in `.optimized` mode preserving
       `layout`, `extractLawDecls`, `step_floor_guard`, and transitive `step_law_helper`),
    3. Negative rendered-source oversized `SeedBundle` (`2 MB + 1`) REJECTED (`= none`),
    4. Negative rendered-source hostile `step floor_guard` mutation REJECTED (`= none`),
    5. Negative rendered-source hostile transitive `step law_helper` mutation REJECTED (`= none`),
    6. Negative raw imperative `CoreAST` source REJECTED (`= none`). -/
theorem phase27_showcase_anti_vacuity :
    (∃ outB man,
       lowerBundleSource (declRenderBytes phase26BaseWorld 17) [] false 4096 [] = some (outB, man) ∧
       man.bundleBytes ≤ man.budgetBytes ∧
       passesBinaryAudit outB.wasm = true ∧
       wgslZeroFloatAudit outB.wgsl = true) ∧
    (∃ gout,
       declGodelSwitchSource
         (declRenderBytes phase26BaseWorld 3)
         (declRenderBytes (applyDeclMutations phase26BaseWorld phase26ValidMutations) 5)
         phase26OptTrace true phase26LayerA [] = some gout ∧
       gout.candOut.mode = .optimized ∧
       lookupFn gout.candOut.core "step_floor_guard" = lookupFn gout.curOut.core "step_floor_guard" ∧
       lookupFn gout.candOut.core "step_law_helper" = lookupFn gout.curOut.core "step_law_helper" ∧
       passesBinaryAudit gout.candOut.wasm = true ∧
       wgslZeroFloatAudit gout.candOut.wgsl = true) ∧
    lowerBundleSource (declRenderBytes phase26BaseWorld 17) [] false (2 * 1024 * 1024 + 1) [] = none ∧
    declGodelSwitchSource
      (declRenderBytes phase26BaseWorld 3)
      (declRenderBytes phase26HostileFloorGuardWorld 5)
      [] false phase26LayerA [] = none ∧
    declGodelSwitchSource
      (declRenderBytes phase26BaseWorld 3)
      (declRenderBytes phase26HostileLawHelperWorld 5)
      [] false phase26LayerA [] = none ∧
    compileDeclSource phase25ImperativeRawSource [] false [] = none := by
  have h26 := phase26_anti_vacuity_witnesses
  have h25 := phase25_anti_vacuity_witnesses
  obtain ⟨⟨gout, hG, hMode, _, _, _, hFloor, hHelp, _, hWasmG, hWgslG⟩,
          ⟨outB, man, hB, _, _, hLe⟩, _, hNegFloor, hNegHelp, hNegOver⟩ := h26
  have hBSrc : lowerBundleSource (declRenderBytes phase26BaseWorld 17) [] false 4096 [] = some (outB, man) := by
    rw [lowerBundleSource_declRenderBytes phase26BaseWorld 17 phase26BaseWorld_wf]
    exact hB
  have hClos := decl_full_pipeline_closure phase26BaseWorld 17 phase26BaseWorld_wf [] false 4096 [] outB man hBSrc
  have hGSrc : declGodelSwitchSource
      (declRenderBytes phase26BaseWorld 3)
      (declRenderBytes (applyDeclMutations phase26BaseWorld phase26ValidMutations) 5)
      phase26OptTrace true phase26LayerA [] = some gout := by
    rw [declGodelSwitchSource_declRenderBytes _ _ 3 5 phase26BaseWorld_wf phase26ValidCand_wf]
    exact hG
  have hNegOverSrc : lowerBundleSource (declRenderBytes phase26BaseWorld 17) [] false (2 * 1024 * 1024 + 1) [] = none := by
    rw [lowerBundleSource_declRenderBytes phase26BaseWorld 17 phase26BaseWorld_wf]
    exact hNegOver
  have hNegFloorSrc : declGodelSwitchSource
      (declRenderBytes phase26BaseWorld 3)
      (declRenderBytes phase26HostileFloorGuardWorld 5)
      [] false phase26LayerA [] = none := by
    rw [declGodelSwitchSource_declRenderBytes _ _ 3 5 phase26BaseWorld_wf phase26HostileFloorGuard_wf]
    exact hNegFloor
  have hNegHelpSrc : declGodelSwitchSource
      (declRenderBytes phase26BaseWorld 3)
      (declRenderBytes phase26HostileLawHelperWorld 5)
      [] false phase26LayerA [] = none := by
    rw [declGodelSwitchSource_declRenderBytes _ _ 3 5 phase26BaseWorld_wf phase26HostileLawHelper_wf]
    exact hNegHelp
  exact ⟨⟨outB, man, hBSrc, hLe, hClos.2.2.2.2.2.2.2.2.1, hClos.2.2.2.2.2.2.2.2.2.1⟩,
    ⟨gout, hGSrc, hMode, hFloor, hHelp, hWasmG, hWgslG⟩,
    hNegOverSrc, hNegFloorSrc, hNegHelpSrc, h25.2.1⟩

end WrelaSpec
