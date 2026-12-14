/-
  WrelaSpec.CompileProd — Phase 4 trusted `Prod` witness validator,
  linear-time RVSDG rewrite-path replayer, and certified `compileProd`
  entry point with `--strict-prod` enforcement and `compileDev` fallback.

  Trusted boundary:
  * `replayRewrites`: replays an explicit `RewriteTrace` of certified
    `Tier1Rule` and `Tier2Rule` steps in linear time over `RvsdgProg`.
  * `replayRewrites_sound`: kernel-checked proof that replaying any valid
    rewrite trace produces a semantically refining `CoreProg` (`ProgRefines`).
  * `validateWitness`: checks rewrite-trace replay against a candidate
    `CoreProg` plus decidable post-comptime well-typedness (`runtimeProgOkBool`).
  * `compileProd` / `compileSourceProd`: emits audited `.wasm` bytes from
    validated optimized candidates, falling back to `compileDevBytes` unless
    `strictProd = true` (in which case fallback is forbidden and fails).
  * `compileProd_sound`: universal theorem composing `replayRewrites_sound`
    with `compileDev_sound_step_mem` to guarantee bit-exact Wasm execution
    and `passesBinaryAudit` for every emitted binary (optimized or fallback).
  * Certified rule-catalog and trace/RVSDG wire helpers for Phase 5
    (`crates/wrela-tune`), keeping Rust 100% syntax-blind and semantics-blind.
-/
import WrelaSpec.RewriteRules
import WrelaSpec.CompileDevSound

namespace WrelaSpec

/-! ## 1. Decidable `RuntimeProgOk` Checker & Soundness -/

/-- Decidable check for `ExportNamesOk`. -/
def exportNamesOkBool (prog : CoreProg) : Bool :=
  listNoDup (prog.fns.map (fun f => sanitizeExportName f.name)) &&
  prog.fns.all (fun f => !(sanitizeExportName f.name == "memory"))

theorem exportNamesOkBool_sound (prog : CoreProg) (h : exportNamesOkBool prog = true) :
    ExportNamesOk prog := by
  unfold exportNamesOkBool at h
  simp only [Bool.and_eq_true] at h
  obtain ⟨hnd, hmem⟩ := h
  refine ⟨(listNoDup_iff_nodup _).mp hnd, ?_⟩
  intro f hf heq
  have h1 := List.all_eq_true.mp hmem f hf
  simp [heq] at h1

/-- Decidable well-typedness and certification precondition for post-comptime
    `CoreProg` values under parameterized `MemoryLayout L` (`RuntimeProgOkLayout`). -/
def runtimeProgOkBoolLayout (L : MemoryLayout) (prog : CoreProg) : Bool :=
  checkProg prog &&
  decide (progSize prog ≤ L.maxAstNodes) &&
  listNoDup (prog.fns.map CoreFn.name) &&
  exportNamesOkBool prog &&
  prog.fns.all (fun f =>
    let scope := f.params ++ f.locals
    listNoDup (scope.map Prod.fst) &&
    scope.all (fun p => isValueTy p.2) &&
    isValueTy f.retTy &&
    (f.retTy == .void || definitelyReturns f.body) &&
    runtimeStmtOk prog scope f.retTy false f.body)

abbrev runtimeProgOkBool (prog : CoreProg) : Bool :=
  runtimeProgOkBoolLayout MemoryLayout.defaultMicro prog

theorem runtimeProgOkBoolLayout_sound (L : MemoryLayout) (prog : CoreProg)
    (h : runtimeProgOkBoolLayout L prog = true) :
    RuntimeProgOkLayout L prog := by
  unfold runtimeProgOkBoolLayout at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨hck, hsz⟩, hnd⟩, hexp⟩, hfns⟩ := h
  refine ⟨hck, hsz, (listNoDup_iff_nodup _).mp hnd, exportNamesOkBool_sound prog hexp, ?_⟩
  intro f hf
  have hf' := List.all_eq_true.mp hfns f hf
  simp only [Bool.and_eq_true] at hf'
  obtain ⟨⟨⟨⟨hsnd, hsty⟩, hret⟩, hdef⟩, hst⟩ := hf'
  refine ⟨(listNoDup_iff_nodup _).mp hsnd, ?_, hret, hdef, hst⟩
  intro p hp
  exact List.all_eq_true.mp hsty p hp

theorem runtimeProgOkBool_sound (prog : CoreProg) (h : runtimeProgOkBool prog = true) :
    RuntimeProgOk prog :=
  runtimeProgOkBoolLayout_sound MemoryLayout.defaultMicro prog h

/-! ## 2. Certified Rewrite Trace & Linear-Time Replayer -/

/-- A single certified rewrite step targeting a specific AST node inside an
    `RvsdgProg` function body. -/
inductive RewriteStep where
  /-- Apply a certified Tier 1 expression rule at
      `(fnIdx, regionPath, exprSlot, exprPath)`. -/
  | tier1 (fnIdx : Nat) (rPath : RegionPath) (slot : Nat) (ePath : ExprPath) (rule : Tier1Rule)
  /-- Apply a certified Tier 2 structural rule at `(fnIdx, regionPath)`. -/
  | tier2 (fnIdx : Nat) (rPath : RegionPath) (rule : Tier2Rule)
  deriving DecidableEq, Repr

/-- Ordered list of certified rewrite steps forming an optimization witness. -/
abbrev RewriteTrace := List RewriteStep

/-- Single-pass update of function `idx` in an `RvsdgFn` list. -/
def updateFnAt : List RvsdgFn → Nat → (RvsdgFn → Option RvsdgFn) → Option (List RvsdgFn)
  | [], _, _ => none
  | f :: fs, 0, g => (g f).map (fun f' => f' :: fs)
  | f :: fs, k + 1, g => (updateFnAt fs k g).map (fun fs' => f :: fs')

/-- Apply a single certified `RewriteStep` to an `RvsdgProg` in linear time. -/
def applyStep (p : RvsdgProg) (step : RewriteStep) : Option RvsdgProg :=
  match step with
  | .tier1 fnIdx rPath slot ePath rule =>
      (updateFnAt p.fns fnIdx (fun f =>
        match getRegionAt f.body rPath with
        | none => none
        | some subR =>
            match getRegionExprSlot subR slot with
            | none => none
            | some slotE =>
                match getExprAt slotE ePath with
                | none => none
                | some subE =>
                    match applyTier1 rule subE with
                    | none => none
                    | some subE' =>
                        match setExprAt slotE ePath subE' with
                        | none => none
                        | some slotE' =>
                            match setRegionExprSlot subR slot slotE' with
                            | none => none
                            | some subR' =>
                                match setRegionAt f.body rPath subR' with
                                | none => none
                                | some body' => some { f with body := body' })).map
        (fun fns' => { p with fns := fns' })
  | .tier2 fnIdx rPath rule =>
      (updateFnAt p.fns fnIdx (fun f =>
        match getRegionAt f.body rPath with
        | none => none
        | some subR =>
            match applyTier2 rule subR with
            | none => none
            | some subR' =>
                match setRegionAt f.body rPath subR' with
                | none => none
                | some body' => some { f with body := body' })).map
        (fun fns' => { p with fns := fns' })

/-- Replay an entire rewrite trace linearly over an `RvsdgProg`. -/
def replayRewrites : RvsdgProg → RewriteTrace → Option RvsdgProg
  | p, [] => some p
  | p, step :: rest =>
      match applyStep p step with
      | none => none
      | some p' => replayRewrites p' rest

/-! ## 3. Soundness Proofs for `applyStep` and `replayRewrites` -/

private theorem updateFnAt_fnsBodyRefines :
    ∀ (fns : List RvsdgFn) (idx : Nat) (g : RvsdgFn → Option RvsdgFn) (fns' : List RvsdgFn),
      (∀ f f', g f = some f' →
        f'.name = f.name ∧ f'.kind = f.kind ∧ f'.isComptime = f.isComptime ∧
        f'.params = f.params ∧ f'.locals = f.locals ∧ f'.slices = f.slices ∧
        f'.retTy = f.retTy ∧ RegionRefines f.body f'.body) →
      updateFnAt fns idx g = some fns' →
      FnsBodyRefines (fns.map liftFn) (fns'.map liftFn)
  | [], _, _, _, _, h => by simp [updateFnAt] at h
  | f :: fs, 0, g, fns', hg, h => by
      simp only [updateFnAt] at h
      cases hgf : g f with
      | none => simp [hgf] at h
      | some f' =>
          simp only [hgf, Option.map_some, Option.some.injEq] at h
          subst h
          obtain ⟨hn, hk, hct, hp, hl, hsl, hr, hbody⟩ := hg f f' hgf
          refine ⟨?_, fnsBodyRefines_refl (fs.map liftFn)⟩
          refine ⟨hn.symm, hk.symm, hct.symm, hp.symm, hl.symm, hsl.symm, hr.symm, ?_⟩
          simpa [liftFn, lowerStmt_liftRegion] using hbody
  | f :: fs, k + 1, g, fns', hg, h => by
      simp only [updateFnAt] at h
      cases hrec : updateFnAt fs k g with
      | none => simp [hrec] at h
      | some fs' =>
          simp only [hrec, Option.map_some, Option.some.injEq] at h
          subst h
          exact ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, regionRefines_refl (lowerStmt (liftFn f).body)⟩,
            updateFnAt_fnsBodyRefines fs k g fs' hg hrec⟩

/-- Soundness of a single certified `RewriteStep` on an `RvsdgProg`. -/
theorem applyStep_sound (p p' : RvsdgProg) (step : RewriteStep)
    (h : applyStep p step = some p') :
    ProgRefines (liftProg p) (liftProg p') := by
  cases step with
  | tier1 fnIdx rPath slot ePath rule =>
      unfold applyStep at h
      cases hu : updateFnAt p.fns fnIdx (fun f =>
        match getRegionAt f.body rPath with
        | none => none
        | some subR =>
            match getRegionExprSlot subR slot with
            | none => none
            | some slotE =>
                match getExprAt slotE ePath with
                | none => none
                | some subE =>
                    match applyTier1 rule subE with
                    | none => none
                    | some subE' =>
                        match setExprAt slotE ePath subE' with
                        | none => none
                        | some slotE' =>
                            match setRegionExprSlot subR slot slotE' with
                            | none => none
                            | some subR' =>
                                match setRegionAt f.body rPath subR' with
                                | none => none
                                | some body' => some { f with body := body' }) with
      | none => simp [hu] at h
      | some fns' =>
          simp only [hu, Option.map_some, Option.some.injEq] at h
          subst h
          apply progRefines_of_fnsBodyRefines (p1 := liftProg p) (p2 := liftProg { p with fns := fns' }) rfl
          exact updateFnAt_fnsBodyRefines p.fns fnIdx _ fns' (by
            intro f f' hg
            cases hgr : getRegionAt f.body rPath with
            | none => simp [hgr] at hg
            | some subR =>
                simp only [hgr] at hg
                cases hgs : getRegionExprSlot subR slot with
                | none => simp [hgs] at hg
                | some slotE =>
                    simp only [hgs] at hg
                    cases hge : getExprAt slotE ePath with
                    | none => simp [hge] at hg
                    | some subE =>
                        simp only [hge] at hg
                        cases ht1 : applyTier1 rule subE with
                        | none => simp [ht1] at hg
                        | some subE' =>
                            simp only [ht1] at hg
                            cases hse : setExprAt slotE ePath subE' with
                            | none => simp [hse] at hg
                            | some slotE' =>
                                simp only [hse] at hg
                                cases hss : setRegionExprSlot subR slot slotE' with
                                | none => simp [hss] at hg
                                | some subR' =>
                                    simp only [hss] at hg
                                    cases hsr : setRegionAt f.body rPath subR' with
                                    | none => simp [hsr] at hg
                                    | some body' =>
                                        simp only [hsr, Option.some.injEq] at hg
                                        subst hg
                                        have href1 := applyTier1_sound rule subE subE' ht1
                                        have href2 := setExprAt_sound slotE ePath subE subE' slotE' hge hse href1
                                        have href3 := setRegionExprSlot_sound subR slot slotE slotE' subR' hgs hss href2
                                        have href4 := setRegionAt_sound f.body rPath subR subR' body' hgr hsr href3
                                        exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, href4⟩) hu
  | tier2 fnIdx rPath rule =>
      unfold applyStep at h
      cases hu : updateFnAt p.fns fnIdx (fun f =>
        match getRegionAt f.body rPath with
        | none => none
        | some subR =>
            match applyTier2 rule subR with
            | none => none
            | some subR' =>
                match setRegionAt f.body rPath subR' with
                | none => none
                | some body' => some { f with body := body' }) with
      | none => simp [hu] at h
      | some fns' =>
          simp only [hu, Option.map_some, Option.some.injEq] at h
          subst h
          apply progRefines_of_fnsBodyRefines (p1 := liftProg p) (p2 := liftProg { p with fns := fns' }) rfl
          exact updateFnAt_fnsBodyRefines p.fns fnIdx _ fns' (by
            intro f f' hg
            cases hgr : getRegionAt f.body rPath with
            | none => simp [hgr] at hg
            | some subR =>
                simp only [hgr] at hg
                cases ht2 : applyTier2 rule subR with
                | none => simp [ht2] at hg
                | some subR' =>
                    simp only [ht2] at hg
                    cases hsr : setRegionAt f.body rPath subR' with
                    | none => simp [hsr] at hg
                    | some body' =>
                        simp only [hsr, Option.some.injEq] at hg
                        subst hg
                        have href1 := applyTier2_sound rule subR subR' ht2
                        have href2 := setRegionAt_sound f.body rPath subR subR' body' hgr hsr href1
                        exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, href2⟩) hu

/-- **Linear-Time Rewrite-Replay Soundness (`replayRewrites_sound`)**:
    Any rewrite trace replayed successfully by `replayRewrites` preserves
    `evalStep` semantics (exact `Mem` and `Val`) across all functions,
    inter-function calls, and loops. -/
theorem replayRewrites_sound : ∀ (trace : RewriteTrace) (p p' : RvsdgProg),
    replayRewrites p trace = some p' →
    ProgRefines (liftProg p) (liftProg p')
  | [], p, p', h => by
      simp only [replayRewrites, Option.some.injEq] at h
      subst h
      exact progRefines_refl _
  | step :: rest, p, p', h => by
      simp only [replayRewrites] at h
      cases hs : applyStep p step with
      | none => simp [hs] at h
      | some pMid =>
          simp only [hs] at h
          exact progRefines_trans
            (applyStep_sound p pMid step hs)
            (replayRewrites_sound rest pMid p' h)

/-! ## 4. Witness Validator, `compileProd`, and `--strict-prod` -/

/-- Exact structural + byte-level equality check on `RvsdgProg`. -/
def rvsdgProgEq (a b : RvsdgProg) : Bool :=
  (a.fns == b.fns) && (byteList a.tableBytes == byteList b.tableBytes)

theorem rvsdgProgEq_sound (a b : RvsdgProg) (h : rvsdgProgEq a b = true) : a = b := by
  unfold rvsdgProgEq at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨hfns, htab⟩ := h
  cases a with
  | mk f1 t1 =>
      cases b with
      | mk f2 t2 =>
          simp only at hfns htab
          subst hfns
          have htb : t1 = t2 := by
            rw [← ofBytesList_byteList t1, ← ofBytesList_byteList t2, htab]
          subst htb
          rfl

/-- Trusted witness validator under parameterized `MemoryLayout L`: verifies
    that `trace` is non-empty, that `cand` is reached from `orig` by replaying
    `trace`, AND that `cand` passes `runtimeProgOkBoolLayout L`. -/
def validateWitnessLayout (L : MemoryLayout) (orig cand : CoreProg) (trace : RewriteTrace) : Bool :=
  !trace.isEmpty &&
  (match replayRewrites (lowerProg orig) trace with
   | some r' => rvsdgProgEq r' (lowerProg cand)
   | none => false) &&
  runtimeProgOkBoolLayout L cand

abbrev validateWitness (orig cand : CoreProg) (trace : RewriteTrace) : Bool :=
  validateWitnessLayout MemoryLayout.defaultMicro orig cand trace

theorem validateWitnessLayout_sound (L : MemoryLayout) (orig cand : CoreProg) (trace : RewriteTrace)
    (h : validateWitnessLayout L orig cand trace = true) :
    ProgRefines orig cand ∧ RuntimeProgOkLayout L cand := by
  unfold validateWitnessLayout at h
  simp only [Bool.and_eq_true] at h
  obtain ⟨⟨_, hrep⟩, hok⟩ := h
  cases hr : replayRewrites (lowerProg orig) trace with
  | none => simp [hr] at hrep
  | some r' =>
      simp only [hr] at hrep
      have heq := rvsdgProgEq_sound r' (lowerProg cand) hrep
      subst heq
      have href := replayRewrites_sound trace (lowerProg orig) (lowerProg cand) hr
      simp only [liftProg_lowerProg] at href
      exact ⟨href, runtimeProgOkBoolLayout_sound L cand hok⟩

theorem validateWitness_sound (orig cand : CoreProg) (trace : RewriteTrace)
    (h : validateWitness orig cand trace = true) :
    ProgRefines orig cand ∧ RuntimeProgOk cand :=
  validateWitnessLayout_sound MemoryLayout.defaultMicro orig cand trace h

/-- Function index targeted by a `RewriteStep`. -/
def rewriteStepFnIdx : RewriteStep → Nat
  | .tier1 fnIdx _ _ _ _ => fnIdx
  | .tier2 fnIdx _ _ => fnIdx

/-- Check whether `trace` applies at least one rewrite step to the named
    function inside `prog`. -/
def traceTouchesFn (prog : CoreProg) (trace : RewriteTrace) (fnName : String) : Bool :=
  match prog.fns.findIdx? (fun f => f.name == fnName) with
  | none => false
  | some idx => trace.any (fun s => rewriteStepFnIdx s == idx)

/-- Check that every marked hot kernel in `hotKernels` received at least one
    validated optimization step in `trace` (or when `hotKernels` is empty, that
    `trace` is non-empty). -/
def allHotKernelsOptimized (prog : CoreProg) (trace : RewriteTrace)
    (hotKernels : List String) : Bool :=
  if hotKernels.isEmpty then !trace.isEmpty
  else hotKernels.all (fun nm => traceTouchesFn prog trace nm)

/-- Whether `compileProd` emitted the certified optimized candidate or fell
    back to the certified baseline (`compileDev`). -/
inductive ProdMode where
  | optimized
  | fallbackDev
  deriving DecidableEq, Repr

/-- Output of `compileProd`. -/
structure ProdOutput where
  mode : ProdMode
  core : CoreProg
  wasm : ByteArray

/-- Trusted `Prod` compiler parameterized by `MemoryLayout L`:
    * Requires `L.valid = true` and `runtimeProgOkBoolLayout L orig = true`.
    * Emits certified overflow-free `i32` lowering (`optI32 = true`) for
      `.optimized` candidates and conservative `optI32 = false` fallback
      (`compileDevLayoutBytes L false orig`) when `strictProd = false`. -/
def compileProdLayout (L : MemoryLayout) (orig : CoreProg)
    (cand? : Option (CoreProg × RewriteTrace))
    (strictProd : Bool) (hotKernels : List String := []) : Option ProdOutput :=
  if !L.valid || !runtimeProgOkBoolLayout L orig then
    none
  else
    match cand? with
    | some (cand, trace) =>
        if validateWitnessLayout L orig cand trace && allHotKernelsOptimized orig trace hotKernels then
          some { mode := .optimized, core := cand, wasm := compileDevLayoutBytes L true cand }
        else if strictProd then
          none
        else
          some { mode := .fallbackDev, core := orig, wasm := compileDevLayoutBytes L false orig }
    | none =>
        if strictProd then
          none
        else
          some { mode := .fallbackDev, core := orig, wasm := compileDevLayoutBytes L false orig }

def compileProd (orig : CoreProg) (cand? : Option (CoreProg × RewriteTrace))
    (strictProd : Bool) (hotKernels : List String := []) : Option ProdOutput :=
  compileProdLayout MemoryLayout.defaultMicro orig cand? strictProd hotKernels

/-- Single-pass trace compilation parameterized by `MemoryLayout L` with
    certified overflow-free `i32` lowering (`optI32 = true`) on `.optimized`. -/
def compileProdFromTraceLayout (L : MemoryLayout) (orig : CoreProg) (trace : RewriteTrace)
    (strictProd : Bool) (hotKernels : List String := []) : Option ProdOutput :=
  if !L.valid || !runtimeProgOkBoolLayout L orig then
    none
  else if !trace.isEmpty && allHotKernelsOptimized orig trace hotKernels then
    match replayRewrites (lowerProg orig) trace with
    | some r' =>
        let cand := liftProg r'
        if runtimeProgOkBoolLayout L cand then
          some { mode := .optimized, core := cand, wasm := compileDevLayoutBytes L true cand }
        else if strictProd then
          none
        else
          some { mode := .fallbackDev, core := orig, wasm := compileDevLayoutBytes L false orig }
    | none =>
        if strictProd then none
        else some { mode := .fallbackDev, core := orig, wasm := compileDevLayoutBytes L false orig }
  else if strictProd then
    none
  else
    some { mode := .fallbackDev, core := orig, wasm := compileDevLayoutBytes L false orig }

def compileProdFromTrace (orig : CoreProg) (trace : RewriteTrace)
    (strictProd : Bool) (hotKernels : List String := []) : Option ProdOutput :=
  compileProdFromTraceLayout MemoryLayout.defaultMicro orig trace strictProd hotKernels

/-- End-to-end raw-source `.Wrela` `Prod` compilation pipeline:
    `oraclePipeline` (`lex → parse → desugar → elaborateComptime`) →
    `compileProdFromTrace` (or `compileProd` fallback when `trace? = none`). -/
def compileSourceProd (src : ByteArray) (trace? : Option RewriteTrace)
    (strictProd : Bool) (hotKernels : List String := []) : Option ProdOutput :=
  (oraclePipeline src).bind (fun (prog, tableBytes) =>
    let prog' := { prog with tableBytes := tableBytes }
    match trace? with
    | some tr => compileProdFromTrace prog' tr strictProd hotKernels
    | none => compileProd prog' none strictProd hotKernels)

/-- `--strict-prod` NEVER silently falls back to `compileDev`. -/
theorem compileProd_strict_no_fallback (orig : CoreProg)
    (cand? : Option (CoreProg × RewriteTrace)) (out : ProdOutput)
    (hotKernels : List String := [])
    (h : compileProd orig cand? true hotKernels = some out) :
    out.mode = .optimized := by
  unfold compileProd compileProdLayout at h
  simp only [defaultMicro_valid, Bool.not_true, Bool.false_or] at h
  by_cases ho : runtimeProgOkBool orig = true
  · simp only [ho, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
    cases cand? with
    | none => simp at h
    | some p =>
        obtain ⟨cand, trace⟩ := p
        by_cases hv : (validateWitness orig cand trace && allHotKernelsOptimized orig trace hotKernels) = true
        · simp only [hv, ↓reduceIte, Option.some.injEq] at h
          subst h; rfl
        · simp [hv] at h
  · have hof : runtimeProgOkBool orig = false := Bool.eq_false_iff.mpr ho
    simp [hof] at h

/-- **Universal Certified `Prod` Soundness Theorem over Parameterized `MemoryLayout L`**:
    Every `.wasm` binary emitted by `compileProdLayout L` (whether `.optimized`
    with `optI32 = true` or `.fallbackDev`) passes `passesBinaryAudit` AND
    forward-simulates `orig`'s `evalStep` semantics bit-for-bit on return value,
    linear memory (`wasmMemOfLayout L m2`), and `stateHash`. -/
theorem compileProd_sound_layout (L : MemoryLayout) (orig : CoreProg)
    (cand? : Option (CoreProg × RewriteTrace)) (strictProd : Bool)
    (out : ProdOutput) (hotKernels : List String := [])
    (hcomp : compileProdLayout L orig cand? strictProd hotKernels = some out) :
    L.valid = true ∧
    ProgRefines orig out.core ∧
    RuntimeProgOkLayout L out.core ∧
    passesBinaryAudit out.wasm = true ∧
    ∀ (fnName : String) (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val),
      mem.WFLayout L →
      evalStep orig fnName mem fuel = some (m2, cov, v) →
      ∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat),
        lookupFn out.core fnName = some f ∧
        wellFormedAudit mod = true ∧
        decodeAuditWasm out.wasm = some mod ∧
        evalWasmCallMem mod (sanitizeExportName fnName)
          (f.params.map (fun p => WVal.zeroOf (tyToWTy p.2)))
          (wasmMemOfLayout L mem) wfuel =
          some ([wasmValOfTy f.retTy v], wasmMemOfLayout L m2) ∧
        m2.WFLayout L ∧
        stateHashBytes (ofBytesList ((wasmMemOfLayout L m2).take L.stateBytes)) = stateHash m2 := by
  have hcore : L.valid = true ∧ ProgRefines orig out.core ∧ RuntimeProgOkLayout L out.core ∧
      ∃ optI32, out.wasm = compileDevLayoutBytes L optI32 out.core := by
    unfold compileProdLayout at hcomp
    by_cases hLv : L.valid = true
    · simp only [hLv, Bool.not_true, Bool.false_or] at hcomp
      by_cases ho : runtimeProgOkBoolLayout L orig = true
      · simp only [ho, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hcomp
        have hokOrig := runtimeProgOkBoolLayout_sound L orig ho
        cases cand? with
        | none =>
            cases strictProd with
            | true => simp at hcomp
            | false =>
                simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hcomp
                subst hcomp
                exact ⟨hLv, progRefines_refl orig, hokOrig, false, rfl⟩
        | some p =>
            obtain ⟨cand, trace⟩ := p
            by_cases hv : (validateWitnessLayout L orig cand trace && allHotKernelsOptimized orig trace hotKernels) = true
            · simp only [hv, ↓reduceIte, Option.some.injEq] at hcomp
              subst hcomp
              have hv1 : validateWitnessLayout L orig cand trace = true := (Bool.and_eq_true _ _).mp hv |>.1
              obtain ⟨href, hokCand⟩ := validateWitnessLayout_sound L orig cand trace hv1
              exact ⟨hLv, href, hokCand, true, rfl⟩
            · have hvf : (validateWitnessLayout L orig cand trace && allHotKernelsOptimized orig trace hotKernels) = false :=
                Bool.eq_false_iff.mpr hv
              cases strictProd with
              | true => simp [hvf] at hcomp
              | false =>
                  simp only [hvf, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hcomp
                  subst hcomp
                  exact ⟨hLv, progRefines_refl orig, hokOrig, false, rfl⟩
      · have hof : runtimeProgOkBoolLayout L orig = false := Bool.eq_false_iff.mpr ho
        simp [hof] at hcomp
    · have hLf : L.valid = false := Bool.eq_false_iff.mpr hLv
      simp [hLf] at hcomp
  obtain ⟨hLv, href, hokOut, optI32, hwasm⟩ := hcore
  have haudit : passesBinaryAudit out.wasm = true := by
    rw [hwasm]
    exact (compileDev_total_layout L hLv optI32 out.core hokOut.2.1 hokOut.2.2.2.1).2.2
  refine ⟨hLv, href, hokOut, haudit, ?_⟩
  intro fnName mem fuel m2 cov v hwf hev
  obtain ⟨fuel2, cov2, hev2⟩ := href.2 fnName mem fuel m2 cov v hev
  rw [hwasm]
  exact compileDev_sound_step_mem_layout L hLv optI32 out.core fnName mem fuel2 m2 cov2 v hokOut hwf hev2

theorem compileProd_sound (orig : CoreProg)
    (cand? : Option (CoreProg × RewriteTrace)) (strictProd : Bool)
    (out : ProdOutput) (hotKernels : List String := [])
    (hcomp : compileProd orig cand? strictProd hotKernels = some out) :
    ProgRefines orig out.core ∧
    RuntimeProgOk out.core ∧
    passesBinaryAudit out.wasm = true ∧
    ∀ (fnName : String) (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val),
      mem.WF →
      evalStep orig fnName mem fuel = some (m2, cov, v) →
      ∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat),
        lookupFn out.core fnName = some f ∧
        wellFormedAudit mod = true ∧
        decodeAuditWasm out.wasm = some mod ∧
        evalWasmCallMem mod (sanitizeExportName fnName)
          (f.params.map (fun p => WVal.zeroOf (tyToWTy p.2)))
          (wasmMemOf mem) wfuel =
          some ([wasmValOfTy f.retTy v], wasmMemOf m2) ∧
        m2.WF ∧
        stateHashBytes (ofBytesList ((wasmMemOf m2).take 1024)) = stateHash m2 := by
  obtain ⟨_, href, hokOut, haudit, hsim⟩ :=
    compileProd_sound_layout MemoryLayout.defaultMicro orig cand? strictProd out hotKernels hcomp
  refine ⟨href, hokOut, haudit, fun fnName mem fuel m2 cov v hwf hev => ?_⟩
  have h := hsim fnName mem fuel m2 cov v ((mem_WFLayout_defaultMicro_iff mem).mpr hwf) hev
  have hst1024 : MemoryLayout.defaultMicro.stateBytes = 1024 := rfl
  rw [hst1024] at h
  simpa [wasmMemOfLayout_defaultMicro, mem_WFLayout_defaultMicro_iff] using h

/-- **Universal Single-Pass Trace Soundness Theorem over Parameterized `MemoryLayout L`**:
    Guarantees `L.valid`, `ProgRefines`, `RuntimeProgOkLayout L`, `passesBinaryAudit`,
    and bit-exact `evalWasmCallMem` simulation (including `optI32 = true` lowering)
    for every binary emitted by `compileProdFromTraceLayout L`. -/
theorem compileProdFromTrace_sound_layout (L : MemoryLayout) (orig : CoreProg) (trace : RewriteTrace)
    (strictProd : Bool) (out : ProdOutput) (hotKernels : List String := [])
    (h : compileProdFromTraceLayout L orig trace strictProd hotKernels = some out) :
    L.valid = true ∧
    ProgRefines orig out.core ∧
    RuntimeProgOkLayout L out.core ∧
    passesBinaryAudit out.wasm = true ∧
    ∀ (fnName : String) (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val),
      mem.WFLayout L →
      evalStep orig fnName mem fuel = some (m2, cov, v) →
      ∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat),
        lookupFn out.core fnName = some f ∧
        wellFormedAudit mod = true ∧
        decodeAuditWasm out.wasm = some mod ∧
        evalWasmCallMem mod (sanitizeExportName fnName)
          (f.params.map (fun p => WVal.zeroOf (tyToWTy p.2)))
          (wasmMemOfLayout L mem) wfuel =
          some ([wasmValOfTy f.retTy v], wasmMemOfLayout L m2) ∧
        m2.WFLayout L ∧
        stateHashBytes (ofBytesList ((wasmMemOfLayout L m2).take L.stateBytes)) = stateHash m2 := by
  have hcore : L.valid = true ∧ ProgRefines orig out.core ∧ RuntimeProgOkLayout L out.core ∧
      ∃ optI32, out.wasm = compileDevLayoutBytes L optI32 out.core := by
    unfold compileProdFromTraceLayout at h
    by_cases hLv : L.valid = true
    · simp only [hLv, Bool.not_true, Bool.false_or] at h
      by_cases ho : runtimeProgOkBoolLayout L orig = true
      · simp only [ho, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
        have hokOrig := runtimeProgOkBoolLayout_sound L orig ho
        by_cases hopt : (!trace.isEmpty && allHotKernelsOptimized orig trace hotKernels) = true
        · simp only [hopt, ↓reduceIte] at h
          cases hrep : replayRewrites (lowerProg orig) trace with
          | none =>
              simp only [hrep] at h
              cases strictProd with
              | true => simp at h
              | false =>
                  simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at h
                  subst h
                  exact ⟨hLv, progRefines_refl orig, hokOrig, false, rfl⟩
          | some r' =>
              simp only [hrep] at h
              by_cases hc : runtimeProgOkBoolLayout L (liftProg r') = true
              · simp only [hc, ↓reduceIte, Option.some.injEq] at h
                subst h
                have href := replayRewrites_sound trace (lowerProg orig) r' hrep
                simp only [liftProg_lowerProg] at href
                exact ⟨hLv, href, runtimeProgOkBoolLayout_sound L (liftProg r') hc, true, rfl⟩
              · have hcf : runtimeProgOkBoolLayout L (liftProg r') = false := Bool.eq_false_iff.mpr hc
                simp only [hcf, Bool.false_eq_true, ↓reduceIte] at h
                cases strictProd with
                | true => simp at h
                | false =>
                    simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at h
                    subst h
                    exact ⟨hLv, progRefines_refl orig, hokOrig, false, rfl⟩
        · have hoptf : (!trace.isEmpty && allHotKernelsOptimized orig trace hotKernels) = false :=
            Bool.eq_false_iff.mpr hopt
          simp only [hoptf, Bool.false_eq_true, ↓reduceIte] at h
          cases strictProd with
          | true => simp at h
          | false =>
              simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at h
              subst h
              exact ⟨hLv, progRefines_refl orig, hokOrig, false, rfl⟩
      · have hof : runtimeProgOkBoolLayout L orig = false := Bool.eq_false_iff.mpr ho
        simp [hof] at h
    · have hLf : L.valid = false := Bool.eq_false_iff.mpr hLv
      simp [hLf] at h
  obtain ⟨hLv, href, hokOut, optI32, hwasm⟩ := hcore
  have haudit : passesBinaryAudit out.wasm = true := by
    rw [hwasm]
    exact (compileDev_total_layout L hLv optI32 out.core hokOut.2.1 hokOut.2.2.2.1).2.2
  refine ⟨hLv, href, hokOut, haudit, ?_⟩
  intro fnName mem fuel m2 cov v hwf hev
  obtain ⟨fuel2, cov2, hev2⟩ := href.2 fnName mem fuel m2 cov v hev
  rw [hwasm]
  exact compileDev_sound_step_mem_layout L hLv optI32 out.core fnName mem fuel2 m2 cov2 v hokOut hwf hev2

theorem compileProdFromTrace_sound (orig : CoreProg) (trace : RewriteTrace)
    (strictProd : Bool) (out : ProdOutput) (hotKernels : List String := [])
    (h : compileProdFromTrace orig trace strictProd hotKernels = some out) :
    ProgRefines orig out.core ∧
    RuntimeProgOk out.core ∧
    passesBinaryAudit out.wasm = true ∧
    ∀ (fnName : String) (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val),
      mem.WF →
      evalStep orig fnName mem fuel = some (m2, cov, v) →
      ∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat),
        lookupFn out.core fnName = some f ∧
        wellFormedAudit mod = true ∧
        decodeAuditWasm out.wasm = some mod ∧
        evalWasmCallMem mod (sanitizeExportName fnName)
          (f.params.map (fun p => WVal.zeroOf (tyToWTy p.2)))
          (wasmMemOf mem) wfuel =
          some ([wasmValOfTy f.retTy v], wasmMemOf m2) ∧
        m2.WF ∧
        stateHashBytes (ofBytesList ((wasmMemOf m2).take 1024)) = stateHash m2 := by
  obtain ⟨_, href, hokOut, haudit, hsim⟩ :=
    compileProdFromTrace_sound_layout MemoryLayout.defaultMicro orig trace strictProd out hotKernels h
  refine ⟨href, hokOut, haudit, fun fnName mem fuel m2 cov v hwf hev => ?_⟩
  have h := hsim fnName mem fuel m2 cov v ((mem_WFLayout_defaultMicro_iff mem).mpr hwf) hev
  have hst1024 : MemoryLayout.defaultMicro.stateBytes = 1024 := rfl
  rw [hst1024] at h
  simpa [wasmMemOfLayout_defaultMicro, mem_WFLayout_defaultMicro_iff] using h

/-! ## 5. Certified Rule Catalog & Trace Wire Serialization (for Phase 5 `wrela-tune`) -/

/-- Canonical `(name, rule, lhs_pattern, rhs_pattern)` catalog of all 54
    certified Tier 1 rewrite rules exported to `crates/wrela-tune`. -/
def tier1RuleCatalog : List (String × Tier1Rule × String × String) :=
  [ ("xor_self", .xorSelf, "(bxor ?t ?a ?a)", "(lit ?t 0)"),
    ("xor_zero_r", .xorZeroR, "(bxor v128 ?a (lit v128 0))", "?a"),
    ("xor_zero_l", .xorZeroL, "(bxor v128 (lit v128 0) ?a)", "?a"),
    ("xor_comm", .xorComm, "(bxor ?t ?a ?b)", "(bxor ?t ?b ?a)"),
    ("xor_assoc_r", .xorAssocR, "(bxor ?t (bxor ?t ?a ?b) ?c)", "(bxor ?t ?a (bxor ?t ?b ?c))"),
    ("xor_assoc_l", .xorAssocL, "(bxor ?t ?a (bxor ?t ?b ?c))", "(bxor ?t (bxor ?t ?a ?b) ?c)"),
    ("xor_cancel_r", .xorCancelR, "(bxor v128 (bxor v128 ?a ?b) ?b)", "?a"),
    ("xor_cancel_l", .xorCancelL, "(bxor v128 ?a (bxor v128 ?a ?c))", "?c"),
    ("and_zero_r", .andZeroR, "(band ?t ?a (lit ?t 0))", "(lit ?t 0)"),
    ("and_zero_l", .andZeroL, "(band ?t (lit ?t 0) ?a)", "(lit ?t 0)"),
    ("and_self", .andSelf, "(band v128 ?a ?a)", "?a"),
    ("and_comm", .andComm, "(band ?t ?a ?b)", "(band ?t ?b ?a)"),
    ("or_zero_r", .orZeroR, "(bor v128 ?a (lit v128 0))", "?a"),
    ("or_zero_l", .orZeroL, "(bor v128 (lit v128 0) ?a)", "?a"),
    ("or_self", .orSelf, "(bor v128 ?a ?a)", "?a"),
    ("or_comm", .orComm, "(bor ?t ?a ?b)", "(bor ?t ?b ?a)"),
    ("bnot_invol", .bnotInvol, "(bnot v128 (bnot v128 ?a))", "?a"),
    ("shl_zero", .shlZero, "(shl v128 ?a (lit v128 0))", "?a"),
    ("shr_zero_u", .shrZeroU, "(shr v128 ?a (lit v128 0))", "?a"),
    ("lane_shl8_zero", .laneShl8Zero, "(lane shl8 ?a (lit ?t 0))", "?a"),
    ("lane_shr8_zero", .laneShr8Zero, "(lane shr8 ?a (lit ?t 0))", "?a"),
    ("lane_shl16_zero", .laneShl16Zero, "(lane shl16 ?a (lit ?t 0))", "?a"),
    ("lane_shr16_zero", .laneShr16Zero, "(lane shr16 ?a (lit ?t 0))", "?a"),
    ("lane_shrS8_zero", .laneShrS8Zero, "(lane shrS8 ?a (lit ?t 0))", "?a"),
    ("lane_shrS16_zero", .laneShrS16Zero, "(lane shrS16 ?a (lit ?t 0))", "?a"),
    ("sat_add16_comm", .satAdd16Comm, "(lane satAdd16 ?a ?b)", "(lane satAdd16 ?b ?a)"),
    ("sat_add16_zero_r", .satAdd16ZeroR, "(lane satAdd16 ?a (lit v128 0))", "?a"),
    ("sat_add16_zero_l", .satAdd16ZeroL, "(lane satAdd16 (lit v128 0) ?a)", "?a"),
    ("sat_sub16_zero_r", .satSub16ZeroR, "(lane satSub16 ?a (lit v128 0))", "?a"),
    ("sat_sub16_self", .satSub16Self, "(lane satSub16 ?a ?a)", "(lit v128 0)"),
    ("sat_add8_comm", .satAdd8Comm, "(lane satAdd8 ?a ?b)", "(lane satAdd8 ?b ?a)"),
    ("sat_add8_zero_r", .satAdd8ZeroR, "(lane satAdd8 ?a (lit v128 0))", "?a"),
    ("sat_sub8_zero_r", .satSub8ZeroR, "(lane satSub8 ?a (lit v128 0))", "?a"),
    ("sat_sub8_self", .satSub8Self, "(lane satSub8 ?a ?a)", "(lit v128 0)"),
    ("sat_uadd8_comm", .satUAdd8Comm, "(lane satUAdd8 ?a ?b)", "(lane satUAdd8 ?b ?a)"),
    ("sat_uadd16_comm", .satUAdd16Comm, "(lane satUAdd16 ?a ?b)", "(lane satUAdd16 ?b ?a)"),
    ("swizzle_id", .swizzleId, "(lane swizzle ?a (lit v128 id16))", "?a"),
    ("swizzle_zero_data", .swizzleZeroData, "(lane swizzle (lit v128 0) ?idx)", "(lit v128 0)"),
    ("swizzle_out_of_range", .swizzleOutOfRange, "(lane swizzle ?a (lit v128 oob))", "(lit v128 0)"),
    ("swizzle_xor_fuse", .swizzleXorFuse, "(bxor v128 (lane swizzle ?a ?idx) (lane swizzle ?b ?idx))", "(lane swizzle (bxor v128 ?a ?b) ?idx)"),
    ("swizzle_and_fuse", .swizzleAndFuse, "(band v128 (lane swizzle ?a ?idx) (lane swizzle ?b ?idx))", "(lane swizzle (band v128 ?a ?b) ?idx)"),
    ("dot_i16_comm", .dotI16Comm, "(lane dotI16 ?a ?b)", "(lane dotI16 ?b ?a)"),
    ("dot_i16_zero_r", .dotI16ZeroR, "(lane dotI16 ?a (lit v128 0))", "(lit v128 0)"),
    ("dot_i16_zero_l", .dotI16ZeroL, "(lane dotI16 (lit v128 0) ?a)", "(lit v128 0)"),
    ("popcnt8_zero", .popcnt8Zero, "(lane popcnt8 (lit v128 0) ?b)", "(lit v128 0)"),
    ("popcnt8_xor_self", .popcnt8XorSelf, "(lane popcnt8 (bxor v128 ?a ?a) ?b)", "(lit v128 0)"),
    ("popcnt8_xor_comm", .popcnt8XorComm, "(lane popcnt8 (bxor v128 ?a ?b) ?c)", "(lane popcnt8 (bxor v128 ?b ?a) ?c)"),
    ("add_comm", .addComm, "(add ?t ?a ?b)", "(add ?t ?b ?a)"),
    ("sub_self", .subSelf, "(sub ?t ?a ?a)", "(lit ?t 0)"),
    ("add_i32_zero_r", .addI32ZeroR, "(add i32 ?a (lit i32 0))", "?a"),
    ("add_i32_zero_l", .addI32ZeroL, "(add i32 (lit i32 0) ?a)", "?a"),
    ("sub_i32_zero_r", .subI32ZeroR, "(sub i32 ?a (lit i32 0))", "?a"),
    ("mul_i32_one_r", .mulI32OneR, "(mul i32 ?a (lit i32 1))", "?a"),
    ("mul_i32_one_l", .mulI32OneL, "(mul i32 (lit i32 1) ?a)", "?a"),
    ("xor_i32_zero_r", .xorI32ZeroR, "(bxor i32 ?a (lit i32 0))", "?a"),
    ("or_i32_zero_r", .orI32ZeroR, "(bor i32 ?a (lit i32 0))", "?a"),
    ("shl_i32_zero", .shlI32Zero, "(shl i32 ?a (lit i32 0))", "?a"),
    ("xor_i32_cancel_r", .xorI32CancelR, "(bxor i32 (bxor i32 ?a ?b) ?b)", "?a"),
    ("fix16_mul_comm", .fix16MulComm, "(mul ?t ?a ?b)", "(mul ?t ?b ?a)"),
    ("fix16_mul_zero_r", .fix16MulZeroR, "(mul ?t ?a (lit ?t 0))", "(lit ?t 0)"),
    ("fix16_mul_one_r", .fix16MulOneR, "(mul fix16 (band fix16 ?a ?b) (lit fix16 256))", "(band fix16 ?a ?b)"),
    ("morton_mask_idemp", .mortonMaskIdemp, "(band i32 (band i32 ?a (lit i32 ?m)) (lit i32 ?m))", "(band i32 ?a (lit i32 ?m))"),
    ("morton_mask_disjoint_and", .mortonMaskDisjointAnd, "(band i32 (shl i32 (band i32 ?a (lit i32 0x09249249)) (lit i32 1)) (band i32 ?b (lit i32 0x09249249)))", "(lit i32 0)"),
    ("and_mask_fold", .andMaskFold, "(band ?t (band ?t ?a (lit ?t ?m1)) (lit ?t ?m2))", "(band ?t ?a (lit ?t (band ?m1 ?m2)))"),
    ("magic_div_const", .magicDivConst, "(div i32 (band i32 ?x (lit i32 ?mask)) (lit i32 ?d))", "(shr i32 (mul i32 (band i32 ?x (lit i32 ?mask)) (lit i32 ?m)) (lit i32 ?s))"),
    ("const_fold_binop", .constFoldBinop, "(binop ?t ?op (lit ?t ?a) (lit ?t ?b))", "(lit ?t (eval ?t ?op ?a ?b))"),
    ("const_fold_lane", .constFoldLane, "(lane ?op (lit v128 ?a) (lit v128 ?b))", "(lit v128 (evalLane ?op ?a ?b))"),
    ("const_fold_cast", .constFoldCast, "(cast ?t (lit ?s ?a))", "(lit ?t (castVal ?t ?s ?a))") ]

/-- Canonical `(name, rule, lhs_pattern, rhs_pattern)` catalog of all 17
    executable Tier 2 structural RVSDG rewrite rules exported to `crates/wrela-tune`. -/
def tier2RuleCatalog : List (String × Tier2Rule × String × String) :=
  [ ("seq_noop_l", .seqNoopL, "(seq noop ?b)", "?b"),
    ("seq_noop_r", .seqNoopR, "(seq ?a noop)", "?a"),
    ("seq_assoc_r", .seqAssocR, "(seq (seq ?a ?b) ?c)", "(seq ?a (seq ?b ?c))"),
    ("seq_assoc_l", .seqAssocL, "(seq ?a (seq ?b ?c))", "(seq (seq ?a ?b) ?c)"),
    ("gamma_const_true", .gammaConstTrue, "(gamma (lit ?t ?nz) ?tbr ?ebr)", "?tbr"),
    ("gamma_const_false", .gammaConstFalse, "(gamma (lit ?t 0) ?tbr ?ebr)", "?ebr"),
    ("gamma_same_branch", .gammaSameBranch, "(gamma ?c ?b ?b)", "?b"),
    ("theta_const_false", .thetaConstFalse, "(theta (lit ?t 0) ?b)", "noop"),
    ("dead_seq_after_ret", .deadSeqAfterRet, "(seq (ret ?e) ?b)", "(ret ?e)"),
    ("dead_seq_after_brk", .deadSeqAfterBrk, "(seq brk ?b)", "brk"),
    ("catch_break_noop", .catchBreakNoop, "(catchBreak noop ?ob)", "noop"),
    ("catch_break_brk", .catchBreakBrk, "(catchBreak brk ?ob)", "?ob"),
    ("catch_break_ret", .catchBreakRet, "(catchBreak (ret ?e) ?ob)", "(ret ?e)"),
    ("catch_break_no_break", .catchBreakNoBreak, "(catchBreak ?b ?ob)", "?b"),
    ("unrolled_flag_elim", .unrolledFlagElim, "(seq (assign ?flag (lit i64 ?v)) ?rest)", "(seq (assign ?flag (lit i64 ?v)) (elimFlag ?flag ?v ?rest))"),
    ("switch_const_fold", .switchConstFold, "(switch (lit ?t ?k) ?arms ?d)", "(arm ?arms ?k ?d)"),
    ("commute_indep_assign_store", .commuteIndepAssignStore, "(seq (assign ?x ?e) (store ?sl ?i ?t ?v))", "(seq (store ?sl ?i ?t ?v) (assign ?x ?e))"),
    ("commute_indep_store_assign", .commuteIndepStoreAssign, "(seq (store ?sl ?i ?t ?v) (assign ?x ?e))", "(seq (assign ?x ?e) (store ?sl ?i ?t ?v))"),
    ("commute_indep_stores", .commuteIndepStores, "(seq (store ?s1 ?i1 ?t1 ?v1) (store ?s2 ?i2 ?t2 ?v2))", "(seq (store ?s2 ?i2 ?t2 ?v2) (store ?s1 ?i1 ?t1 ?v1))"),
    ("speculative_fast_path", .speculativeFastPath, "(assign ?dst ?exact)", "(gamma (eq ?syndrome 0) (assign ?dst ?fast) (assign ?dst ?exact))") ]

def tier1RuleOfName (name : String) : Option Tier1Rule :=
  (tier1RuleCatalog.find? (fun e => e.1 == name)).map (fun e => e.2.1)

def tier1RuleName (r : Tier1Rule) : String :=
  match tier1RuleCatalog.find? (fun e => e.2.1 == r) with
  | some e => e.1
  | none => "unknown"

def tier2RuleOfName (name : String) : Option Tier2Rule :=
  (tier2RuleCatalog.find? (fun e => e.1 == name)).map (fun e => e.2.1)

def tier2RuleName (r : Tier2Rule) : String :=
  match tier2RuleCatalog.find? (fun e => e.2.1 == r) with
  | some e => e.1
  | none => "unknown"

/-- Render an `ExprPathStep` / `RegionPathStep` as a compact ASCII token. -/
def renderExprPathStep : ExprPathStep → String
  | .binL => "binL" | .binR => "binR" | .unA => "unA" | .loadIdx => "loadIdx"
  | .laneL => "laneL" | .laneR => "laneR" | .castA => "castA" | .enumP => "enumP"

def parseExprPathStep : String → Option ExprPathStep
  | "binL" => some .binL | "binR" => some .binR | "unA" => some .unA
  | "loadIdx" => some .loadIdx | "laneL" => some .laneL | "laneR" => some .laneR
  | "castA" => some .castA | "enumP" => some .enumP | _ => none

def renderRegionPathStep : RegionPathStep → String
  | .seqL => "seqL" | .seqR => "seqR" | .gammaT => "gammaT" | .gammaE => "gammaE"
  | .thetaB => "thetaB" | .switchDef => "switchDef" | .catchB => "catchB" | .catchO => "catchO"

def parseRegionPathStep : String → Option RegionPathStep
  | "seqL" => some .seqL | "seqR" => some .seqR | "gammaT" => some .gammaT
  | "gammaE" => some .gammaE | "thetaB" => some .thetaB | "switchDef" => some .switchDef
  | "catchB" => some .catchB | "catchO" => some .catchO | _ => none

private def parsePath {α : Type} (f : String → Option α) (s : String) : Option (List α) :=
  if s == "" || s == "-" then some []
  else (s.splitOn "/").mapM f

private def renderPath {α : Type} (f : α → String) (xs : List α) : String :=
  if xs.isEmpty then "-" else String.intercalate "/" (xs.map f)

private def parseNatSimple (s : String) : Option Nat :=
  if s.isEmpty then none
  else s.toList.foldlM (fun acc c =>
    if '0' ≤ c ∧ c ≤ '9' then some (acc * 10 + (c.toNat - '0'.toNat)) else none) 0

/-- Render a `RewriteStep` as one line:
    `t1:<fnIdx>:<rPath>:<slot>:<ePath>:<rule>` or `t2:<fnIdx>:<rPath>:<rule>`. -/
def renderRewriteStep : RewriteStep → String
  | .tier1 fnIdx rPath slot ePath rule =>
      "t1:" ++ toString fnIdx ++ ":" ++ renderPath renderRegionPathStep rPath ++ ":" ++
      toString slot ++ ":" ++ renderPath renderExprPathStep ePath ++ ":" ++ tier1RuleName rule
  | .tier2 fnIdx rPath rule =>
      "t2:" ++ toString fnIdx ++ ":" ++ renderPath renderRegionPathStep rPath ++ ":" ++
      tier2RuleName rule

/-- Parse one rendered `RewriteStep` line. -/
def parseRewriteStep (line : String) : Option RewriteStep :=
  match line.splitOn ":" with
  | ["t1", fnS, rpS, slotS, epS, ruleS] =>
      match parseNatSimple fnS, parsePath parseRegionPathStep rpS,
            parseNatSimple slotS, parsePath parseExprPathStep epS, tier1RuleOfName ruleS with
      | some fnIdx, some rp, some slot, some ep, some rule =>
          some (.tier1 fnIdx rp slot ep rule)
      | _, _, _, _, _ => none
  | ["t2", fnS, rpS, ruleS] =>
      match parseNatSimple fnS, parsePath parseRegionPathStep rpS, tier2RuleOfName ruleS with
      | some fnIdx, some rp, some rule => some (.tier2 fnIdx rp rule)
      | _, _, _ => none
  | _ => none

/-- Render a `RewriteTrace` as semicolon-separated steps (single-line wire format). -/
def renderRewriteTrace (tr : RewriteTrace) : String :=
  String.intercalate ";" (tr.map renderRewriteStep)

/-- Parse a semicolon-separated `RewriteTrace`. Empty string yields `some []`. -/
def parseRewriteTrace (s : String) : Option RewriteTrace :=
  let trimmed := s.trimAscii.toString
  if trimmed.isEmpty then some []
  else (trimmed.splitOn ";").mapM parseRewriteStep

/-- Side-condition metadata for each Tier 1 rule (exact match to `applyTier1`). -/
def tier1RuleGuard : Tier1Rule → String
  | .xorSelf | .andZeroR | .andZeroL | .laneShl8Zero | .laneShr8Zero
  | .laneShl16Zero | .laneShr16Zero | .laneShrS8Zero | .laneShrS16Zero
  | .subSelf | .fix16MulZeroR | .andMaskFold => "isScalarTy ?t"
  | .addI32ZeroR | .addI32ZeroL | .subI32ZeroR | .mulI32OneR | .mulI32OneL
  | .xorI32ZeroR | .orI32ZeroR | .shlI32Zero | .xorI32CancelR => "isMaskedI32Expr"
  | .xorAssocR | .xorAssocL => "ty == ty2"
  | .magicDivConst => "synthMagicDivI32 ?mask ?d = some (?m, ?s)"
  | .constFoldBinop => "ty == ty1 && ty == ty2 && isScalarTy ty && Val.maskToWidth ty.scalarWidth r == r"
  | .constFoldLane => "v128 constant operands"
  | .constFoldCast => "isScalarTy ?t && isScalarTy ?s"
  | _ => "none"

/-- Side-condition metadata for each Tier 2 rule (exact match to `applyTier2`). -/
def tier2RuleGuard : Tier2Rule → String
  | .gammaConstTrue => "isScalarTy ?t && maskToWidth ?nz != 0"
  | .gammaConstFalse | .thetaConstFalse => "isScalarTy ?t && maskToWidth 0 == 0"
  | .catchBreakNoBreak => "!containsOuterBreak ?b"
  | .unrolledFlagElim => "elimUnrolledFlag ?flag ?v ?rest != ?rest"
  | .switchConstFold => "isScalarTy ?t"
  | .commuteIndepAssignStore | .commuteIndepStoreAssign | .commuteIndepStores => "regionsIndependent"
  | .speculativeFastPath => "checkSpecSyndromeCert"
  | _ => "none"

/-- Export the complete certified Tier 1 and Tier 2 rule catalog with
    exact side-condition guards as deterministic JSON for `crates/wrela-tune`. -/
def exportRewriteCatalogJson : String :=
  let mkEntry (tier : Nat) (name lhs rhs guard : String) : String :=
    "{\"tier\":" ++ toString tier ++
    ",\"name\":\"" ++ name ++
    "\",\"lhs\":\"" ++ lhs ++
    "\",\"rhs\":\"" ++ rhs ++
    "\",\"guard\":\"" ++ guard ++ "\"}"
  let t1 := tier1RuleCatalog.map (fun e => mkEntry 1 e.1 e.2.2.1 e.2.2.2 (tier1RuleGuard e.2.1))
  let t2 := tier2RuleCatalog.map (fun e => mkEntry 2 e.1 e.2.2.1 e.2.2.2 (tier2RuleGuard e.2.1))
  "{\"tier1_count\":" ++ toString tier1RuleCatalog.length ++
  ",\"tier2_count\":" ++ toString tier2RuleCatalog.length ++
  ",\"rules\":[" ++ String.intercalate "," (t1 ++ t2) ++ "]}"

/-! ### Syntax-blind RVSDG JSON exporter (for Phase 5 `crates/wrela-tune`) -/

private def jsonStr (s : String) : String :=
  let esc := s.toList.foldl (fun acc c =>
    if c == '"' then acc ++ "\\\""
    else if c == '\\' then acc ++ "\\\\"
    else acc.push c) ""
  "\"" ++ esc ++ "\""

private def tyTag : Ty → String
  | .i8 => "i8" | .i16 => "i16" | .u8 => "u8" | .u16 => "u16"
  | .i32 => "i32" | .i64 => "i64" | .fix16 => "fix16" | .q15 => "q15"
  | .q12 => "q12" | .bam16 => "bam16" | .v128 => "v128" | .void => "void"
  | .structTy _ => "struct" | .enumTy _ _ => "enum" | .sliceTy _ _ => "slice"

private def segTag : Segment → String
  | .state => "state" | .input => "input" | .table => "table"
  | .output => "output" | .evalSeg => "eval" | .scratch => "scratch"

private def binopTag : BinOp → String
  | .add => "add" | .sub => "sub" | .mul => "mul" | .div => "div" | .rem => "rem"
  | .band => "band" | .bor => "bor" | .bxor => "bxor" | .shl => "shl" | .shr => "shr"
  | .eq => "eq" | .ne => "ne" | .lt => "lt" | .gt => "gt" | .le => "le" | .ge => "ge"

private def unopTag : UnOp → String
  | .neg => "neg" | .bnot => "bnot" | .lnot => "lnot"

private def laneOpTag : LaneOp → String
  | .satAdd8 => "satAdd8" | .satSub8 => "satSub8" | .satUAdd8 => "satUAdd8"
  | .satUSub8 => "satUSub8" | .satAdd16 => "satAdd16" | .satSub16 => "satSub16"
  | .satUAdd16 => "satUAdd16" | .satUSub16 => "satUSub16" | .swizzle => "swizzle"
  | .dotI16 => "dotI16" | .popcnt8 => "popcnt8" | .shl8 => "shl8" | .shr8 => "shr8"
  | .shrS8 => "shrS8" | .shl16 => "shl16" | .shr16 => "shr16" | .shrS16 => "shrS16"
  | .splat8 => "splat8" | .splat16 => "splat16"
  | .extract8 i => "extract8_" ++ toString i
  | .extract16 i => "extract16_" ++ toString i
  | .insert8 i => "insert8_" ++ toString i
  | .insert16 i => "insert16_" ++ toString i

private def tyListToJson : TyList → String
  | .nil => ""
  | .cons t .nil => jsonStr (tyTag t)
  | .cons t ts => jsonStr (tyTag t) ++ "," ++ tyListToJson ts

mutual
def rvsdgExprToJson : RvsdgExpr → String
  | .lit ty v => "{\"k\":\"lit\",\"ty\":" ++ jsonStr (tyTag ty) ++ ",\"v\":" ++ jsonStr (toString v.toNat) ++ "}"
  | .var nm => "{\"k\":\"var\",\"n\":" ++ jsonStr nm ++ "}"
  | .binop ty op a b =>
      "{\"k\":\"binop\",\"ty\":" ++ jsonStr (tyTag ty) ++ ",\"op\":" ++ jsonStr (binopTag op) ++
      ",\"a\":" ++ rvsdgExprToJson a ++ ",\"b\":" ++ rvsdgExprToJson b ++ "}"
  | .unop ty op a =>
      "{\"k\":\"unop\",\"ty\":" ++ jsonStr (tyTag ty) ++ ",\"op\":" ++ jsonStr (unopTag op) ++
      ",\"a\":" ++ rvsdgExprToJson a ++ "}"
  | .loadE seg idx ty =>
      "{\"k\":\"load\",\"seg\":" ++ jsonStr (segTag seg) ++ ",\"ty\":" ++ jsonStr (tyTag ty) ++
      ",\"idx\":" ++ rvsdgExprToJson idx ++ "}"
  | .sizeOfE ty => "{\"k\":\"sizeOf\",\"ty\":" ++ jsonStr (tyTag ty) ++ "}"
  | .alignOfE ty => "{\"k\":\"alignOf\",\"ty\":" ++ jsonStr (tyTag ty) ++ "}"
  | .offsetOfE fs i =>
      "{\"k\":\"offsetOf\",\"fields\":[" ++ tyListToJson fs ++ "],\"i\":" ++ toString i ++ "}"
  | .laneE op a b =>
      "{\"k\":\"lane\",\"op\":" ++ jsonStr (laneOpTag op) ++
      ",\"a\":" ++ rvsdgExprToJson a ++ ",\"b\":" ++ rvsdgExprToJson b ++ "}"
  | .castE ty a =>
      "{\"k\":\"cast\",\"ty\":" ++ jsonStr (tyTag ty) ++ ",\"a\":" ++ rvsdgExprToJson a ++ "}"
  | .enumMk ty tag p =>
      "{\"k\":\"enumMk\",\"ty\":" ++ jsonStr (tyTag ty) ++ ",\"tag\":" ++ toString tag ++
      ",\"p\":" ++ rvsdgExprToJson p ++ "}"
  | .structMk ty fs =>
      "{\"k\":\"structMk\",\"ty\":" ++ jsonStr (tyTag ty) ++ ",\"fs\":[" ++
      rvsdgExprListToJson fs ++ "]}"

def rvsdgExprListToJson : RvsdgExprList → String
  | .nil => ""
  | .cons hd .nil => rvsdgExprToJson hd
  | .cons hd tl => rvsdgExprToJson hd ++ "," ++ rvsdgExprListToJson tl
end

private def sliceToJson (sl : SliceRef) : String :=
  "{\"seg\":" ++ jsonStr (segTag sl.seg) ++
  ",\"off\":" ++ toString sl.off ++
  ",\"len\":" ++ toString sl.len ++
  ",\"isMut\":" ++ (if sl.isMut then "true" else "false") ++ "}"

private def fnKindTag : FnKind → String
  | .pure => "pure" | .step => "step" | .observe => "observe"
  | .evalFn => "eval" | .init => "init"

private def bytesToHex (bs : List UInt8) : String :=
  let hd (n : Nat) : Char :=
    if n < 10 then Char.ofNat (48 + n) else Char.ofNat (87 + n)
  String.ofList (bs.flatMap (fun b => [hd (b.toNat / 16), hd (b.toNat % 16)]))

mutual
def rvsdgRegionToJson : RvsdgRegion → String
  | .noop => "{\"k\":\"noop\"}"
  | .seq a b => "{\"k\":\"seq\",\"a\":" ++ rvsdgRegionToJson a ++ ",\"b\":" ++ rvsdgRegionToJson b ++ "}"
  | .assign nm e => "{\"k\":\"assign\",\"n\":" ++ jsonStr nm ++ ",\"e\":" ++ rvsdgExprToJson e ++ "}"
  | .store sl idx ty e =>
      "{\"k\":\"store\",\"slice\":" ++ sliceToJson sl ++ ",\"ty\":" ++ jsonStr (tyTag ty) ++
      ",\"idx\":" ++ rvsdgExprToJson idx ++ ",\"e\":" ++ rvsdgExprToJson e ++ "}"
  | .call fn args res =>
      "{\"k\":\"call\",\"fn\":" ++ jsonStr fn ++ ",\"res\":" ++ jsonStr res ++
      ",\"args\":[" ++ rvsdgExprListToJson args ++ "]}"
  | .assignComptime nm fn args =>
      "{\"k\":\"assignComptime\",\"n\":" ++ jsonStr nm ++ ",\"fn\":" ++ jsonStr fn ++
      ",\"args\":[" ++ rvsdgExprListToJson args ++ "]}"
  | .comptimeFor v lo hi b =>
      "{\"k\":\"comptimeFor\",\"v\":" ++ jsonStr v ++ ",\"lo\":" ++ toString lo ++
      ",\"hi\":" ++ toString hi ++ ",\"b\":" ++ rvsdgRegionToJson b ++ "}"
  | .bakeLut off vs =>
      "{\"k\":\"bakeLut\",\"off\":" ++ toString off ++ ",\"vs\":[" ++ rvsdgExprListToJson vs ++ "]}"
  | .gamma c t e =>
      "{\"k\":\"gamma\",\"c\":" ++ rvsdgExprToJson c ++
      ",\"t\":" ++ rvsdgRegionToJson t ++ ",\"e\":" ++ rvsdgRegionToJson e ++ "}"
  | .theta c b =>
      "{\"k\":\"theta\",\"c\":" ++ rvsdgExprToJson c ++ ",\"b\":" ++ rvsdgRegionToJson b ++ "}"
  | .brk => "{\"k\":\"brk\"}"
  | .switch sc arms d =>
      "{\"k\":\"switch\",\"sc\":" ++ rvsdgExprToJson sc ++
      ",\"arms\":[" ++ rvsdgArmListToJson arms ++ "],\"d\":" ++ rvsdgRegionToJson d ++ "}"
  | .catchBreak b ob =>
      "{\"k\":\"catchBreak\",\"b\":" ++ rvsdgRegionToJson b ++ ",\"ob\":" ++ rvsdgRegionToJson ob ++ "}"
  | .ret e => "{\"k\":\"ret\",\"e\":" ++ rvsdgExprToJson e ++ "}"

def rvsdgArmListToJson : RvsdgArmList → String
  | .nil => ""
  | .cons t b .nil => "{\"tag\":" ++ toString t ++ ",\"b\":" ++ rvsdgRegionToJson b ++ "}"
  | .cons t b rest => "{\"tag\":" ++ toString t ++ ",\"b\":" ++ rvsdgRegionToJson b ++ "}," ++ rvsdgArmListToJson rest
end

/-- Export a lowered `RvsdgProg` as lossless deterministic JSON (including
    function kind, params, locals, slices with `off`/`len`/`isMut`, and
    `tableBytesHex`) so Rust (`wrela-tune`) can run `egg` e-graph saturation
    without parsing `.Wrela` syntax. -/
def exportRvsdgJson (p : RvsdgProg) : String :=
  let bindingToJson (b : String × Ty) : String :=
    "{\"name\":" ++ jsonStr b.1 ++ ",\"ty\":" ++ jsonStr (tyTag b.2) ++ "}"
  let fnsJ := p.fns.map (fun f =>
    "{\"name\":" ++ jsonStr f.name ++
    ",\"export\":" ++ jsonStr (sanitizeExportName f.name) ++
    ",\"kind\":" ++ jsonStr (fnKindTag f.kind) ++
    ",\"isComptime\":" ++ (if f.isComptime then "true" else "false") ++
    ",\"params\":[" ++ String.intercalate "," (f.params.map bindingToJson) ++ "]" ++
    ",\"locals\":[" ++ String.intercalate "," (f.locals.map bindingToJson) ++ "]" ++
    ",\"slices\":[" ++ String.intercalate "," (f.slices.map sliceToJson) ++ "]" ++
    ",\"retTy\":" ++ jsonStr (tyTag f.retTy) ++
    ",\"body\":" ++ rvsdgRegionToJson f.body ++ "}")
  "{\"tableBytesHex\":" ++ jsonStr (bytesToHex (byteList p.tableBytes)) ++
  ",\"fns\":[" ++ String.intercalate "," fnsJ ++ "]}"

end WrelaSpec
