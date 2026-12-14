/-
  WrelaSpec.DeclPipeline — Phase 25 Certified Dual-Backend Declarative Pipeline
  (`AuditWasm` + `AuditWGSL`), Halide-Style `tune` Separation Proof
  (`tune_semantics_invariant`), and Imperative-Gate Closure.

  Trusted guarantees (zero `sorry`, zero axioms beyond `{propext, Quot.sound, Classical.choice}`):
  1. `stripTuneItems` / `replaceTuneItems` leave `buildDeclEnv`, `checkDeclProg`,
     `noReservedTempNames`, `layoutOfDecl`, `checkProgLowerable`, `buildLoweredCoreProg`,
     `buildLowerTags`, `lowerDecl`, `evalDeclStep`, and `extractDeclWgslTaskPhases`
     100% syntactically and semantically invariant.
  2. `compileDeclProd`: compiles a checked declarative `.Wrela 2.0` `DeclProg`
     with an optional certified `RewriteTrace` and `--strict-prod` enforcement into
     BOTH certified `AuditWasm` (`compileProdFromTraceLayout`) AND certified
     `AuditWGSL` (`compileWgslLayout`), carrying `LowerTags` and `TuneDecl` metadata
     for automatic `crates/wrela-tune` dispatch.
  3. `compileDeclSource`: parses strictly declarative `.Wrela 2.0` bytes (`declLex` →
     `declParse` → `compileDeclProd`), rejecting raw imperative `CoreAST` syntax by
     construction unless `--internal-core-ir` is explicitly selected in `Cli.lean`.
  4. `declPipeline_both_targets_sound`: proves every `compileDeclProd` output passes
     `passesBinaryAudit` AND `wgslZeroFloatAudit`, preserves `evalStep` bit-for-bit
     across both `AuditWasm` and `AuditWGSL`, and matches `evalDeclStep` on `"step_world"`.
  5. `tune_semantics_invariant`: proves removing or replacing any `tune` block — even
     when different `tune` schedules drive different certified RVSDG `RewriteTrace`s —
     never alters `stateHash`, `output`, or return values on `evalDeclStep`, `AuditWasm`,
     or `AuditWGSL`.
  6. `phase25_anti_vacuity_witnesses`: concrete positive (`stripTuneItems`,
     `replaceTuneItems`, genuine `--strict-prod` `.optimized` transform with
     `outOpt.core ≠ outBase.core`) and negative (raw imperative CoreAST rejected by
     `compileDeclSource`, empty/tampered trace rejected by `--strict-prod`) witnesses.
-/
import WrelaSpec.DeclParse
import WrelaSpec.DeclRender
import WrelaSpec.DeclLower
import WrelaSpec.CompileProd

namespace WrelaSpec

/-! ## 1. `tune` Strip / Replace & Universal List-Combinator Invariance -/

/-- Identify declarative `tune` schedule items (Halide-style optimization hints). -/
def isTuneItem : WorldItem → Bool
  | .tuneDecl _ => true
  | _ => false

/-- Remove all `.tuneDecl` items from a `List WorldItem`. -/
def tuneFiltered (items : List WorldItem) : List WorldItem :=
  items.filter (fun it => !isTuneItem it)

/-- Remove all `tune` blocks from a declarative `DeclProg`. -/
def stripTuneItems (p : DeclProg) : DeclProg :=
  { p with items := tuneFiltered p.items }

/-- Replace all `tune` blocks in `p` with `newTunes` (taking `newTunes = []` removes them). -/
def replaceTuneItems (p : DeclProg) (newTunes : List TuneDecl) : DeclProg :=
  { p with items := tuneFiltered p.items ++ newTunes.map WorldItem.tuneDecl }

/-- Extract all declared `tune` blocks for `crates/wrela-tune` schedule hints. -/
def extractTuneDecls (p : DeclProg) : List TuneDecl :=
  p.items.filterMap fun
    | .tuneDecl td => some td
    | _ => none

private theorem tuneFiltered_cons_tune (td : TuneDecl) (xs : List WorldItem) :
    tuneFiltered (.tuneDecl td :: xs) = tuneFiltered xs := rfl

private theorem tuneFiltered_cons_nonTune (x : WorldItem) (hx : isTuneItem x = false) (xs : List WorldItem) :
    tuneFiltered (x :: xs) = x :: tuneFiltered xs := by
  simp [tuneFiltered, hx]

private theorem tuneFiltered_filter_idemp : ∀ (xs : List WorldItem),
    tuneFiltered (tuneFiltered xs) = tuneFiltered xs
  | [] => rfl
  | x :: xs => by
      cases x with
      | tuneDecl td =>
          rw [tuneFiltered_cons_tune]; exact tuneFiltered_filter_idemp xs
      | _ =>
          rw [tuneFiltered_cons_nonTune _ rfl, tuneFiltered_cons_nonTune _ rfl, tuneFiltered_filter_idemp xs]

private theorem tuneFiltered_map_tuneDecl : ∀ (ts : List TuneDecl),
    tuneFiltered (ts.map WorldItem.tuneDecl) = []
  | [] => rfl
  | t :: ts => by
      simp only [List.map_cons, tuneFiltered_cons_tune, tuneFiltered_map_tuneDecl ts]

private theorem tuneFiltered_replace (xs : List WorldItem) (ts : List TuneDecl) :
    tuneFiltered (tuneFiltered xs ++ ts.map WorldItem.tuneDecl) = tuneFiltered xs := by
  have h1 : (tuneFiltered xs).filter (fun it => !isTuneItem it) = tuneFiltered xs :=
    tuneFiltered_filter_idemp xs
  have h2 : (ts.map WorldItem.tuneDecl).filter (fun it => !isTuneItem it) = [] :=
    tuneFiltered_map_tuneDecl ts
  change (tuneFiltered xs ++ ts.map WorldItem.tuneDecl).filter (fun it => !isTuneItem it) = tuneFiltered xs
  rw [List.filter_append, h1, h2, List.append_nil]

private theorem list_all_tuneFiltered (f : WorldItem → Bool)
    (ht : ∀ td, f (.tuneDecl td) = true) :
    ∀ (xs : List WorldItem), xs.all f = (tuneFiltered xs).all f
  | [] => rfl
  | x :: xs => by
      cases x with
      | tuneDecl td =>
          rw [tuneFiltered_cons_tune]; simp only [List.all_cons, ht td, Bool.true_and]
          exact list_all_tuneFiltered f ht xs
      | _ =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [List.all_cons, list_all_tuneFiltered f ht xs]

private theorem list_any_tuneFiltered (f : WorldItem → Bool)
    (ht : ∀ td, f (.tuneDecl td) = false) :
    ∀ (xs : List WorldItem), xs.any f = (tuneFiltered xs).any f
  | [] => rfl
  | x :: xs => by
      cases x with
      | tuneDecl td =>
          rw [tuneFiltered_cons_tune]; simp only [List.any_cons, ht td, Bool.false_or]
          exact list_any_tuneFiltered f ht xs
      | _ =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [List.any_cons, list_any_tuneFiltered f ht xs]

private theorem list_foldl_tuneFiltered {α : Type} (f : α → WorldItem → α)
    (ht : ∀ acc td, f acc (.tuneDecl td) = acc) :
    ∀ (xs : List WorldItem) (init : α), xs.foldl f init = (tuneFiltered xs).foldl f init
  | [], _ => rfl
  | x :: xs, init => by
      cases x with
      | tuneDecl td =>
          rw [tuneFiltered_cons_tune]; simp only [List.foldl_cons, ht init td]
          exact list_foldl_tuneFiltered f ht xs init
      | _ =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [List.foldl_cons]
          exact list_foldl_tuneFiltered f ht xs (f init _)

private theorem list_filterMap_tuneFiltered {α : Type} (f : WorldItem → Option α)
    (ht : ∀ td, f (.tuneDecl td) = none) :
    ∀ (xs : List WorldItem), xs.filterMap f = (tuneFiltered xs).filterMap f
  | [] => rfl
  | x :: xs => by
      cases x with
      | tuneDecl td =>
          rw [tuneFiltered_cons_tune]; simp only [List.filterMap_cons, ht td]
          exact list_filterMap_tuneFiltered f ht xs
      | _ =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [List.filterMap_cons]
          cases f _ <;> simp only [list_filterMap_tuneFiltered f ht xs]

private theorem list_flatMap_tuneFiltered {α : Type} (f : WorldItem → List α)
    (ht : ∀ td, f (.tuneDecl td) = []) :
    ∀ (xs : List WorldItem), xs.flatMap f = (tuneFiltered xs).flatMap f
  | [] => rfl
  | x :: xs => by
      cases x with
      | tuneDecl td =>
          rw [tuneFiltered_cons_tune]; simp only [List.flatMap_cons, ht td, List.nil_append]
          exact list_flatMap_tuneFiltered f ht xs
      | _ =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [List.flatMap_cons, list_flatMap_tuneFiltered f ht xs]

private theorem list_findSome?_tuneFiltered {α : Type} (f : WorldItem → Option α)
    (ht : ∀ td, f (.tuneDecl td) = none) :
    ∀ (xs : List WorldItem), xs.findSome? f = (tuneFiltered xs).findSome? f
  | [] => rfl
  | x :: xs => by
      cases x with
      | tuneDecl td =>
          rw [tuneFiltered_cons_tune]; simp only [List.findSome?, ht td]
          exact list_findSome?_tuneFiltered f ht xs
      | _ =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [List.findSome?]
          cases f _ with
          | some v => rfl
          | none => exact list_findSome?_tuneFiltered f ht xs

private theorem lowerWorldItems_tuneFiltered (L : MemoryLayout) (sm : DeclSlotMap) :
    ∀ (xs : List WorldItem), lowerWorldItems L sm xs = lowerWorldItems L sm (tuneFiltered xs)
  | [] => rfl
  | x :: xs => by
      cases x with
      | tuneDecl td =>
          rw [tuneFiltered_cons_tune]; simp only [lowerWorldItems]
          exact lowerWorldItems_tuneFiltered L sm xs
      | dynamicsDecl d =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [lowerWorldItems]
          rw [lowerWorldItems_tuneFiltered L sm xs]
      | _ =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [lowerWorldItems]
          exact lowerWorldItems_tuneFiltered L sm xs

private theorem buildDeclEnv_go_tuneFiltered :
    ∀ (xs : List WorldItem) (env : DeclEnv),
      buildDeclEnv.go env xs = buildDeclEnv.go env (tuneFiltered xs)
  | [], _ => rfl
  | x :: xs, env => by
      cases x with
      | tuneDecl td =>
          rw [tuneFiltered_cons_tune]; simp only [buildDeclEnv.go]
          exact buildDeclEnv_go_tuneFiltered xs env
      | typeDecl d =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [buildDeclEnv.go]
          split
          · rfl
          · cases d.body with
            | enumT vs =>
                dsimp only; split
                · rfl
                · exact buildDeclEnv_go_tuneFiltered xs _
            | recordT fs =>
                dsimp only; split
                · rfl
                · exact buildDeclEnv_go_tuneFiltered xs _
      | indexDecl d =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [buildDeclEnv.go]
          split
          · rfl
          · cases d.kind <;> dsimp only
            · split
              · rfl
              · exact buildDeclEnv_go_tuneFiltered xs _
            · split
              · rfl
              · exact buildDeclEnv_go_tuneFiltered xs _
            · split
              · rfl
              · split
                · rfl
                · exact buildDeclEnv_go_tuneFiltered xs _
      | poolDecl d =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [buildDeclEnv.go]
          split
          · rfl
          · exact buildDeclEnv_go_tuneFiltered xs _
      | clockDecl d =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [buildDeclEnv.go]
          split
          · rfl
          · cases d.rate <;> (dsimp only; try (split; · rfl); exact buildDeclEnv_go_tuneFiltered xs _)
      | fieldDecl d =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [buildDeclEnv.go]
          split
          · rfl
          · exact buildDeclEnv_go_tuneFiltered xs _
      | channelDecl d =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [buildDeclEnv.go]
          split
          · rfl
          · exact buildDeclEnv_go_tuneFiltered xs _
      | entityDecl d =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [buildDeclEnv.go]
          split
          · rfl
          · exact buildDeclEnv_go_tuneFiltered xs _
      | shapeDecl d =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [buildDeclEnv.go]
          split
          · rfl
          · exact buildDeclEnv_go_tuneFiltered xs _
      | cortexDecl d =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [buildDeclEnv.go]
          exact buildDeclEnv_go_tuneFiltered xs _
      | stepDecl d =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [buildDeclEnv.go]
          split
          · rfl
          · exact buildDeclEnv_go_tuneFiltered xs _
      | dynamicsDecl _ | lawDecl _ | probeDecl _ | bundleDecl _ | testDecl _ =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [buildDeclEnv.go]
          exact buildDeclEnv_go_tuneFiltered xs env

theorem buildDeclEnv_stripTuneItems (p : DeclProg) :
    buildDeclEnv (stripTuneItems p) = buildDeclEnv p := by
  unfold buildDeclEnv stripTuneItems
  exact (buildDeclEnv_go_tuneFiltered p.items {}).symm

theorem buildDeclEnv_replaceTuneItems (p : DeclProg) (ts : List TuneDecl) :
    buildDeclEnv (replaceTuneItems p ts) = buildDeclEnv p := by
  unfold buildDeclEnv replaceTuneItems
  rw [buildDeclEnv_go_tuneFiltered, tuneFiltered_replace, ← buildDeclEnv_go_tuneFiltered]

private theorem checkDeclProgWithEnv_eq_of_tuneFiltered (env : DeclEnv) (p1 p2 : DeclProg)
    (heq : tuneFiltered p1.items = tuneFiltered p2.items) :
    checkDeclProgWithEnv env p1 = checkDeclProgWithEnv env p2 := by
  have hAll : ∀ (f : WorldItem → Bool), (∀ td, f (.tuneDecl td) = true) →
      p1.items.all f = p2.items.all f := by
    intro f ht; rw [list_all_tuneFiltered f ht, heq, ← list_all_tuneFiltered f ht]
  have hFlat : ∀ {α : Type} (f : WorldItem → List α), (∀ td, f (.tuneDecl td) = []) →
      p1.items.flatMap f = p2.items.flatMap f := by
    intro α f ht; rw [list_flatMap_tuneFiltered f ht, heq, ← list_flatMap_tuneFiltered f ht]
  have hFold : ∀ {α : Type} (f : α → WorldItem → α) (init : α), (∀ a td, f a (.tuneDecl td) = a) →
      p1.items.foldl f init = p2.items.foldl f init := by
    intro α f init ht; rw [list_foldl_tuneFiltered f ht, heq, ← list_foldl_tuneFiltered f ht]
  have hIdx : checkIndexBounds env p1 = checkIndexBounds env p2 := hAll _ (fun _ => rfl)
  have hPure : checkStepPurity env p1 = checkStepPurity env p2 := hAll _ (fun _ => rfl)
  have hClkCtx : buildClockCtx p1 = buildClockCtx p2 := by
    unfold buildClockCtx; exact hFlat _ (fun _ => rfl)
  have hClk : checkClocks env p1 = checkClocks env p2 := by
    unfold checkClocks; rw [hClkCtx, hPure]; dsimp only; rw [hAll _ (fun _ => rfl)]
  have hSh : checkAllShears env p1 = checkAllShears env p2 := by
    unfold checkAllShears; rw [hPure, hAll _ (fun _ => rfl)]
  have hFl : checkAllFluxes env p1 = checkAllFluxes env p2 := by
    unfold checkAllFluxes; rw [hPure, hAll _ (fun _ => rfl)]
  have hSoac : checkSoacDeterministic p1 = checkSoacDeterministic p2 := hAll _ (fun _ => rfl)
  have hPc : checkPoolAndChannelBounds env p1 = checkPoolAndChannelBounds env p2 := by
    unfold checkPoolAndChannelBounds; rw [hAll _ (fun _ => rfl)]
  have hPl : checkPlasticityBounds env p1 = checkPlasticityBounds env p2 := by
    unfold checkPlasticityBounds; exact hAll _ (fun _ => rfl)
  have hLoc : checkLocalityRadius env p1 = checkLocalityRadius env p2 := hAll _ (fun _ => rfl)
  have hLocR : inferProgLocalityRadius env p1 = inferProgLocalityRadius env p2 := hFold _ 0 (fun _ _ => rfl)
  unfold checkDeclProgWithEnv
  rw [hIdx, hPure, hClk, hSh, hFl, hSoac, hPc, hPl, hLoc, hLocR]

private theorem lowerDecl_eq_of_tuneFiltered (p1 p2 : DeclProg)
    (hname : p1.name = p2.name)
    (heq : tuneFiltered p1.items = tuneFiltered p2.items) :
    lowerDecl p1 = lowerDecl p2 := by
  have hEnv : buildDeclEnv p1 = buildDeclEnv p2 := by
    unfold buildDeclEnv
    rw [buildDeclEnv_go_tuneFiltered, heq, ← buildDeclEnv_go_tuneFiltered]
  have hChk : checkDeclProg p1 = checkDeclProg p2 := by
    unfold checkDeclProg checkDeclProgReport
    rw [hEnv]
    cases buildDeclEnv p2 with
    | none => rfl
    | some env => dsimp only; rw [checkDeclProgWithEnv_eq_of_tuneFiltered env p1 p2 heq]
  have hNoRes : noReservedTempNames p1 = noReservedTempNames p2 := by
    unfold noReservedTempNames
    rw [hname, list_all_tuneFiltered _ (fun _ => rfl), heq, ← list_all_tuneFiltered _ (fun _ => rfl)]
  have hSm : ∀ env, buildSlotMap env p1 = buildSlotMap env p2 := by
    intro env; unfold buildSlotMap
    rw [list_foldl_tuneFiltered _ (fun _ _ => rfl), heq, ← list_foldl_tuneFiltered _ (fun _ _ => rfl)]
  have hLay : layoutOfDecl p1 = layoutOfDecl p2 := by
    unfold layoutOfDecl; rw [hEnv]
    cases buildDeclEnv p2 with
    | none => rfl
    | some env => dsimp only; rw [hSm env]
  have hPl : ∀ sm, checkProgLowerable sm p1 = checkProgLowerable sm p2 := by
    intro sm; unfold checkProgLowerable
    rw [list_all_tuneFiltered _ (fun _ => rfl), heq, ← list_all_tuneFiltered _ (fun _ => rfl)]
  have hCore : ∀ L sm, buildLoweredCoreProg L sm p1 = buildLoweredCoreProg L sm p2 := by
    intro L sm
    unfold buildLoweredCoreProg lowerDynamics lowerLaws
    have h1 : ∀ {α : Type} (f : WorldItem → Option α), (∀ td, f (.tuneDecl td) = none) →
        p1.items.filterMap f = p2.items.filterMap f := by
      intro α f ht; rw [list_filterMap_tuneFiltered f ht, heq, ← list_filterMap_tuneFiltered f ht]
    have h2 : ∀ {α : Type} (f : WorldItem → List α), (∀ td, f (.tuneDecl td) = []) →
        p1.items.flatMap f = p2.items.flatMap f := by
      intro α f ht; rw [list_flatMap_tuneFiltered f ht, heq, ← list_flatMap_tuneFiltered f ht]
    have hWi : lowerWorldItems L sm p1.items = lowerWorldItems L sm p2.items := by
      rw [lowerWorldItems_tuneFiltered L sm p1.items, heq, ← lowerWorldItems_tuneFiltered L sm p2.items]
    have hShape := h1 (fun it => match it with | .shapeDecl d => some (lowerShape L d).1 | _ => none) (fun _ => rfl)
    have hStep := h1 (fun it => match it with | .stepDecl d => some (lowerStep L sm d) | _ => none) (fun _ => rfl)
    have hCortex := h1 (fun it => match it with | .cortexDecl d => some (lowerCortex L sm d).1 | _ => none) (fun _ => rfl)
    have hLaw := h1 (fun it => match it with
      | .lawDecl d =>
          let off := match sm.laws.find? (fun l => l.name == d.name && !l.isProbe) with | some ls => ls.evalOff | none => 0
          let body := CoreStmt.seq (lowerExprWithCalls sm false "__law_res" 0 d.expr)
            (CoreStmt.seq (CoreStmt.store (evalSliceOf L) (CoreExpr.lit .i32 (BitVec.ofNat 128 off)) .i32 (CoreExpr.var "__law_res"))
              (CoreStmt.returnStmt (CoreExpr.var "__law_res")))
          some ({ name := "law_" ++ d.name, kind := .evalFn, isComptime := false, params := [],
                  locals := localsForStmt [] body, slices := evalLawSlicesOf L, body := body, retTy := .i32 } : CoreFn)
      | .probeDecl d =>
          let body := CoreStmt.seq (lowerExprWithCalls sm false "__probe_res" 0 d.expr)
            (CoreStmt.returnStmt (CoreExpr.var "__probe_res"))
          some ({ name := "probe_" ++ d.name, kind := .observe, isComptime := false, params := [],
                  locals := localsForStmt [] body, slices := observeProbeSlicesOf L, body := body, retTy := .i32 } : CoreFn)
      | _ => none) (fun _ => rfl)
    have hTbl := h2 (fun it => match it with
      | .shapeDecl d => (lowerShape L d).2
      | .cortexDecl d => (lowerCortex L sm d).2
      | _ => []) (fun _ => rfl)
    rw [CoreProg.mk.injEq]
    constructor
    · have hApp : ∀ {α : Type} {a1 a2 b1 b2 : List α}, a1 = a2 → b1 = b2 → a1 ++ b1 = a2 ++ b2 := by
        intro α a1 a2 b1 b2 ha hb; rw [ha, hb]
      exact hApp (hApp (hApp (hApp hShape hStep) (by rw [hWi])) hCortex) hLaw
    · exact congrArg ofBytesList hTbl
  have hTags : ∀ env, buildLowerTags env p1 = buildLowerTags env p2 := by
    intro env; unfold buildLowerTags
    have h1 : ∀ {α : Type} (f : WorldItem → Option α), (∀ td, f (.tuneDecl td) = none) →
        p1.items.filterMap f = p2.items.filterMap f := by
      intro α f ht; rw [list_filterMap_tuneFiltered f ht, heq, ← list_filterMap_tuneFiltered f ht]
    have hLocR : inferProgLocalityRadius env p1 = inferProgLocalityRadius env p2 := by
      unfold inferProgLocalityRadius
      rw [list_foldl_tuneFiltered _ (fun _ _ => rfl), heq, ← list_foldl_tuneFiltered _ (fun _ _ => rfl)]
    have hLand : p1.items.any (fun it => match it with | .dynamicsDecl d => d.rewind == .landauer | _ => false) =
        p2.items.any (fun it => match it with | .dynamicsDecl d => d.rewind == .landauer | _ => false) := by
      rw [list_any_tuneFiltered _ (fun _ => rfl), heq, ← list_any_tuneFiltered _ (fun _ => rfl)]
    have hSoac : checkSoacDeterministic p1 = checkSoacDeterministic p2 := by
      unfold checkSoacDeterministic
      rw [list_all_tuneFiltered _ (fun _ => rfl), heq, ← list_all_tuneFiltered _ (fun _ => rfl)]
    have hS := h1 (fun it => match it with | .shapeDecl d => some d.name | _ => none) (fun _ => rfl)
    have hC := h1 (fun it => match it with | .cortexDecl d => some d.name | _ => none) (fun _ => rfl)
    have hD := h1 (fun it => match it with | .dynamicsDecl d => some d.name | _ => none) (fun _ => rfl)
    have hL := h1 (fun it => match it with | .lawDecl d => some d.name | _ => none) (fun _ => rfl)
    have hP := h1 (fun it => match it with | .probeDecl d => some d.name | _ => none) (fun _ => rfl)
    have hSt := h1 (fun it => match it with | .stepDecl d => some d.name | _ => none) (fun _ => rfl)
    rw [LowerTags.mk.injEq]
    exact ⟨hname, hS, hC, hD, hL, hP, hSt, hLocR, hLand, hSoac⟩
  unfold lowerDecl
  rw [hChk, hNoRes, hEnv, hLay]
  cases buildDeclEnv p2 with
  | none => simp
  | some env =>
      cases layoutOfDecl p2 with
      | none => simp
      | some pr =>
          rcases pr with ⟨L, sm⟩
          simp only [hPl sm, hCore L sm, hTags env]

private theorem lookupDeclShape_eq_of_tuneFiltered (p1 p2 : DeclProg)
    (heq : tuneFiltered p1.items = tuneFiltered p2.items) (fn : String) :
    lookupDeclShape p1 fn = lookupDeclShape p2 fn := by
  unfold lookupDeclShape
  rw [list_findSome?_tuneFiltered _ (fun _ => rfl) p1.items, heq, ← list_findSome?_tuneFiltered _ (fun _ => rfl) p2.items]

private theorem lookupDeclStep_eq_of_tuneFiltered (p1 p2 : DeclProg)
    (heq : tuneFiltered p1.items = tuneFiltered p2.items) (fn : String) :
    lookupDeclStep p1 fn = lookupDeclStep p2 fn := by
  unfold lookupDeclStep
  rw [list_findSome?_tuneFiltered _ (fun _ => rfl) p1.items, heq, ← list_findSome?_tuneFiltered _ (fun _ => rfl) p2.items]

private theorem evalDeclExprFull_eq_of_tuneFiltered (p1 p2 : DeclProg)
    (heq : tuneFiltered p1.items = tuneFiltered p2.items) (sm : DeclSlotMap) :
    ∀ (fuel : Nat) (inPrev : Bool) (vars : Env) (mem : Mem) (e : DeclExpr),
      evalDeclExprFull p1 sm fuel inPrev vars mem e = evalDeclExprFull p2 sm fuel inPrev vars mem e
  | 0, _, _, _, _ => rfl
  | fuel + 1, inPrev, vars, mem, e => by
      have ih := evalDeclExprFull_eq_of_tuneFiltered p1 p2 heq sm fuel
      have ihList : ∀ inP v m (es : List DeclExpr),
          evalDeclExprListAux (evalDeclExprFull p1 sm fuel inP v m) es =
          evalDeclExprListAux (evalDeclExprFull p2 sm fuel inP v m) es := by
        intro inP v m es; induction es with
        | nil => rfl
        | cons a rest ihr => simp only [evalDeclExprListAux, ih, ihr]
      unfold evalDeclExprFull
      by_cases hp : declExprIsPureCore sm e = true
      · simp only [hp, ↓reduceIte]
      · simp only [hp, Bool.false_eq_true, ↓reduceIte]
        cases e with
        | letE x rhs body => simp only [ih]
        | ifE c t f => simp only [ih]
        | matchE scrut arms => simp only [ih]
        | repeatE k acc init body => simp only [ih]
        | foldE v dom acc init body => simp only [ih]
        | forExpr v dom body | soacMap v dom body => simp only [ih]
        | soacReduce op init src | soacScan op init src =>
            cases src <;> simp only [ih]
        | binop op a b => simp only [ih]
        | unop op a => cases op <;> simp only [ih]
        | vec3Lit x y z => simp only [ih]
        | call fn args =>
            simp only [lookupDeclShape_eq_of_tuneFiltered p1 p2 heq fn,
              lookupDeclStep_eq_of_tuneFiltered p1 p2 heq fn, ihList]
            split
            · rfl
            · split
              · cases args with | nil => rfl | cons a rest => cases rest with | nil => simp only [ih] | cons _ _ => rfl
              · split
                · cases args with | nil => rfl | cons a rest => cases rest with | nil => rfl | cons b rest2 => cases rest2 with | nil => simp only [ih] | cons _ _ => rfl
                · split
                  · cases args with | nil => rfl | cons a rest => cases rest with | nil => rfl | cons b rest2 => cases rest2 with | nil => simp only [ih] | cons _ _ => rfl
                  · cases lookupDeclShape p2 fn with
                    | some sd =>
                        cases args with | nil => rfl | cons a0 rest => cases rest with | nil => simp only [ih] | cons _ _ => rfl
                    | none =>
                        cases lookupDeclStep p2 fn with
                        | none => rfl
                        | some st =>
                            dsimp only
                            split
                            · rfl
                            · cases evalDeclExprListAux (evalDeclExprFull p2 sm fuel inPrev vars mem) args with
                              | none => rfl
                              | some vals => exact ih false _ mem st.body
        | _ => rfl

mutual
private theorem evalDeclDynStmt_eq_of_tuneFiltered (p1 p2 : DeclProg)
    (heq : tuneFiltered p1.items = tuneFiltered p2.items) (sm : DeclSlotMap) (fuel : Nat) :
    ∀ (s : DynStmt) (env : Env) (mem : Mem),
      evalDeclDynStmt p1 sm fuel env mem s = evalDeclDynStmt p2 sm fuel env mem s
  | .letS x e, env, mem => by
      simp only [evalDeclDynStmt, evalDeclExprFull_eq_of_tuneFiltered p1 p2 heq sm]
  | .shear tgt op rhs, env, mem => by
      cases tgt <;> simp only [evalDeclDynStmt, evalDeclExprFull_eq_of_tuneFiltered p1 p2 heq sm]
  | .flux f u v q, env, mem => by
      simp only [evalDeclDynStmt, evalDeclExprFull_eq_of_tuneFiltered p1 p2 heq sm]
  | .forEach v dom body, env, mem => by
      simp only [evalDeclDynStmt]
      cases sm.domainCard dom with
      | none => rfl
      | some card =>
          have hloop : ∀ (f1 f2 : Nat → Env → Mem → Option (Env × Mem)),
              (∀ i e m, f1 i e m = f2 i e m) → ∀ rem cur e m,
              evalDeclCountLoop f1 v rem cur e m = evalDeclCountLoop f2 v rem cur e m := by
            intro f1 f2 hf rem; induction rem with
            | zero => intro _ _ _; rfl
            | succ r' ihr => intro cur e m; simp only [evalDeclCountLoop, hf]; cases f2 cur e m with | none => rfl | some _ => exact ihr _ _ _
          exact hloop _ _ (fun _ e m => evalDeclDynStmts_eq_of_tuneFiltered p1 p2 heq sm fuel body e m) card 0 _ mem
  | .forEdge u v dom body, env, mem => by
      simp only [evalDeclDynStmt]
      cases sm.neighborBaseOf dom with
      | none => rfl
      | some pr =>
          rcases pr with ⟨base, rad⟩
          dsimp only
          cases sm.domainCard base with
          | none => rfl
          | some card =>
              have hloop : ∀ (f1 f2 : Nat → Env → Mem → Option (Env × Mem)),
                  (∀ i e m, f1 i e m = f2 i e m) → ∀ rem cur e m,
                  evalDeclCountLoop f1 u rem cur e m = evalDeclCountLoop f2 u rem cur e m := by
                intro f1 f2 hf rem; induction rem with
                | zero => intro _ _ _; rfl
                | succ r' ihr => intro cur e m; simp only [evalDeclCountLoop, hf]; cases f2 cur e m with | none => rfl | some _ => exact ihr _ _ _
              exact hloop _ _ (fun _ e m => evalDeclDynStmts_eq_of_tuneFiltered p1 p2 heq sm fuel body _ m) card 0 _ mem
  | .spawn nm init, env, mem => by
      simp only [evalDeclDynStmt, evalDeclExprFull_eq_of_tuneFiltered p1 p2 heq sm]
  | .retire _ _, _, _ => rfl
  | .pushChan ch v, env, mem => by
      simp only [evalDeclDynStmt, evalDeclExprFull_eq_of_tuneFiltered p1 p2 heq sm]
  | .popChan _ _, _, _ => rfl

private theorem evalDeclDynStmts_eq_of_tuneFiltered (p1 p2 : DeclProg)
    (heq : tuneFiltered p1.items = tuneFiltered p2.items) (sm : DeclSlotMap) (fuel : Nat) :
    ∀ (ss : List DynStmt) (env : Env) (mem : Mem),
      evalDeclDynStmts p1 sm fuel env mem ss = evalDeclDynStmts p2 sm fuel env mem ss
  | [], _, _ => rfl
  | s :: rest, env, mem => by
      simp only [evalDeclDynStmts, evalDeclDynStmt_eq_of_tuneFiltered p1 p2 heq sm fuel s env mem]
      cases evalDeclDynStmt p2 sm fuel env mem s with
      | none => rfl
      | some pr => exact evalDeclDynStmts_eq_of_tuneFiltered p1 p2 heq sm fuel rest pr.1 pr.2
end

private theorem evalDeclWorldItems_tuneFiltered (p1 p2 : DeclProg)
    (heq : tuneFiltered p1.items = tuneFiltered p2.items)
    (sm : DeclSlotMap) (fuel : Nat) (tick : BitVec 128) :
    ∀ (xs : List WorldItem) (env : Env) (mem : Mem),
      evalDeclWorldItems p1 sm fuel tick env mem xs =
      evalDeclWorldItems p2 sm fuel tick env mem (tuneFiltered xs)
  | [], _, _ => rfl
  | x :: rest, env, mem => by
      cases x with
      | tuneDecl _ =>
          rw [tuneFiltered_cons_tune]; simp only [evalDeclWorldItems]
          exact evalDeclWorldItems_tuneFiltered p1 p2 heq sm fuel tick rest env mem
      | dynamicsDecl d =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [evalDeclWorldItems]
          cases evalDeclClockCond sm tick mem d.clk with
          | none => rfl
          | some c =>
              dsimp only
              split
              · exact evalDeclWorldItems_tuneFiltered p1 p2 heq sm fuel tick rest env mem
              · cases (if dynStmtsNeedsSnapshot d.body then evalDeclCopyStateToScratch (sm.usedStateBytes / 4) 0 mem else some mem) with
                | none => rfl
                | some mSnap =>
                    dsimp only
                    rw [evalDeclDynStmts_eq_of_tuneFiltered p1 p2 heq sm fuel d.body env mSnap]
                    cases evalDeclDynStmts p2 sm fuel env mSnap d.body with
                    | none => rfl
                    | some pr => exact evalDeclWorldItems_tuneFiltered p1 p2 heq sm fuel tick rest pr.1 pr.2
      | _ =>
          rw [tuneFiltered_cons_nonTune _ rfl]; simp only [evalDeclWorldItems]
          exact evalDeclWorldItems_tuneFiltered p1 p2 heq sm fuel tick rest env mem

theorem lowerDecl_stripTuneItems (p : DeclProg) :
    lowerDecl (stripTuneItems p) = lowerDecl p :=
  lowerDecl_eq_of_tuneFiltered (stripTuneItems p) p rfl (tuneFiltered_filter_idemp p.items)

theorem lowerDecl_replaceTuneItems (p : DeclProg) (ts : List TuneDecl) :
    lowerDecl (replaceTuneItems p ts) = lowerDecl p :=
  lowerDecl_eq_of_tuneFiltered (replaceTuneItems p ts) p rfl (tuneFiltered_replace p.items ts)

theorem extractDeclWgslTaskPhases_stripTuneItems (sm : DeclSlotMap) (p : DeclProg) :
    extractDeclWgslTaskPhases sm (stripTuneItems p) = extractDeclWgslTaskPhases sm p := by
  unfold extractDeclWgslTaskPhases stripTuneItems
  exact (list_flatMap_tuneFiltered _ (fun _ => rfl) p.items).symm

theorem extractDeclWgslTaskPhases_replaceTuneItems (sm : DeclSlotMap) (p : DeclProg) (ts : List TuneDecl) :
    extractDeclWgslTaskPhases sm (replaceTuneItems p ts) = extractDeclWgslTaskPhases sm p := by
  unfold extractDeclWgslTaskPhases replaceTuneItems
  rw [list_flatMap_tuneFiltered _ (fun _ => rfl), tuneFiltered_replace, ← list_flatMap_tuneFiltered _ (fun _ => rfl)]

theorem evalDeclStep_stripTuneItems (p : DeclProg) (mem : Mem) :
    evalDeclStep (stripTuneItems p) mem = evalDeclStep p mem := by
  have heq : tuneFiltered (stripTuneItems p).items = tuneFiltered p.items :=
    tuneFiltered_filter_idemp p.items
  have hEnv : buildDeclEnv (stripTuneItems p) = buildDeclEnv p := buildDeclEnv_stripTuneItems p
  have hLay : layoutOfDecl (stripTuneItems p) = layoutOfDecl p := by
    unfold layoutOfDecl; rw [hEnv]
    cases buildDeclEnv p with
    | none => rfl
    | some env =>
        dsimp only
        have hSm : buildSlotMap env (stripTuneItems p) = buildSlotMap env p := by
          unfold buildSlotMap
          rw [list_foldl_tuneFiltered _ (fun _ _ => rfl), heq, ← list_foldl_tuneFiltered _ (fun _ _ => rfl)]
        rw [hSm]
  unfold evalDeclStep; rw [hLay]
  cases layoutOfDecl p with
  | none => rfl
  | some pr =>
      rcases pr with ⟨L, sm⟩
      cases declReadI32 mem .state 0 with
      | none => rfl
      | some tick =>
          have hwi : evalDeclWorldItems (stripTuneItems p) sm defaultDeclExprFuel tick [] mem (stripTuneItems p).items =
              evalDeclWorldItems p sm defaultDeclExprFuel tick [] mem p.items := by
            rw [evalDeclWorldItems_tuneFiltered (stripTuneItems p) p heq sm defaultDeclExprFuel tick (stripTuneItems p).items [] mem,
              heq, ← evalDeclWorldItems_tuneFiltered p p rfl sm defaultDeclExprFuel tick p.items [] mem]
          dsimp only; rw [hwi]

theorem evalDeclStep_replaceTuneItems (p : DeclProg) (ts : List TuneDecl) (mem : Mem) :
    evalDeclStep (replaceTuneItems p ts) mem = evalDeclStep p mem := by
  have heq : tuneFiltered (replaceTuneItems p ts).items = tuneFiltered p.items :=
    tuneFiltered_replace p.items ts
  have hEnv : buildDeclEnv (replaceTuneItems p ts) = buildDeclEnv p := buildDeclEnv_replaceTuneItems p ts
  have hLay : layoutOfDecl (replaceTuneItems p ts) = layoutOfDecl p := by
    unfold layoutOfDecl; rw [hEnv]
    cases buildDeclEnv p with
    | none => rfl
    | some env =>
        dsimp only
        have hSm : buildSlotMap env (replaceTuneItems p ts) = buildSlotMap env p := by
          unfold buildSlotMap
          rw [list_foldl_tuneFiltered _ (fun _ _ => rfl), heq, ← list_foldl_tuneFiltered _ (fun _ _ => rfl)]
        rw [hSm]
  unfold evalDeclStep; rw [hLay]
  cases layoutOfDecl p with
  | none => rfl
  | some pr =>
      rcases pr with ⟨L, sm⟩
      cases declReadI32 mem .state 0 with
      | none => rfl
      | some tick =>
          have hwi : evalDeclWorldItems (replaceTuneItems p ts) sm defaultDeclExprFuel tick [] mem (replaceTuneItems p ts).items =
              evalDeclWorldItems p sm defaultDeclExprFuel tick [] mem p.items := by
            rw [evalDeclWorldItems_tuneFiltered (replaceTuneItems p ts) p heq sm defaultDeclExprFuel tick (replaceTuneItems p ts).items [] mem,
              heq, ← evalDeclWorldItems_tuneFiltered p p rfl sm defaultDeclExprFuel tick p.items [] mem]
          dsimp only; rw [hwi]

/-! ## 2. Certified Dual-Backend Declarative Compilation Pipeline -/

/-- Build target selector for `wrela build --target wasm|wgsl|both`. -/
inductive DeclBuildTarget where
  | wasm
  | wgsl
  | both
  deriving DecidableEq, Repr, BEq

/-- Complete certified dual-backend compilation output from a declarative `.Wrela 2.0` world. -/
structure DeclPipelineOutput where
  worldName : String
  mode : ProdMode
  layout : MemoryLayout
  slotMap : DeclSlotMap
  origCore : CoreProg
  core : CoreProg
  wasm : ByteArray
  wgsl : WgslShader
  wgslSource : String
  tags : LowerTags
  tunes : List TuneDecl

/-- Certified Phase 25 compilation pipeline for a declarative `DeclProg`:
    1. Certifies and lowers `p` via `lowerDecl p` (`DeclCheck` + `layoutOfDecl` + `DeclLower`).
    2. Replays and certifies `trace` via `compileProdFromTraceLayout` (`--strict-prod` enforced),
       emitting certified `AuditWasm` (`optI32 = true` on `.optimized`).
    3. Compiles the same certified `prodOut.core` via `compileWgslLayout` to certified
       pure-integer `AuditWGSL`.
    4. Carries `LowerTags` and extracted `TuneDecl` hints for `crates/wrela-tune`. -/
def compileDeclProd (p : DeclProg) (trace : RewriteTrace) (strictProd : Bool)
    (hotKernels : List String := []) : Option DeclPipelineOutput :=
  match lowerDecl p with
  | none => none
  | some res =>
      match compileProdFromTraceLayout res.layout res.core trace strictProd hotKernels with
      | none => none
      | some prodOut =>
          match compileWgslLayout res.layout prodOut.core with
          | none => none
          | some wgslOut =>
              some
                { worldName := p.name
                  mode := prodOut.mode
                  layout := res.layout
                  slotMap := res.slotMap
                  origCore := res.core
                  core := prodOut.core
                  wasm := prodOut.wasm
                  wgsl := wgslOut
                  wgslSource := emitWgslText wgslOut "step_world"
                  tags := res.tags
                  tunes := extractTuneDecls p }

/-- Declarative-by-default source-byte pipeline (`declLex → declParse → compileDeclProd`).
    Raw imperative `CoreAST` syntax (`fn`, `while`, `load`, `store`) is strictly rejected
    (`= none`) by construction unless `--internal-core-ir` is explicitly passed in `Cli.lean`. -/
def compileDeclSource (src : ByteArray) (trace : RewriteTrace) (strictProd : Bool)
    (hotKernels : List String := []) : Option DeclPipelineOutput :=
  match declLex src with
  | none => none
  | some toks =>
      match declParse toks with
      | none => none
      | some (p, _) => compileDeclProd p trace strictProd hotKernels

private theorem compileProdFromTraceLayout_strict_no_fallback (L : MemoryLayout) (orig : CoreProg)
    (trace : RewriteTrace) (hotKernels : List String) (out : ProdOutput)
    (h : compileProdFromTraceLayout L orig trace true hotKernels = some out) :
    out.mode = .optimized := by
  unfold compileProdFromTraceLayout at h
  by_cases h1 : (!L.valid || !runtimeProgOkBoolLayout L orig) = true
  · simp [h1] at h
  · simp only [h1, Bool.false_eq_true, ↓reduceIte] at h
    by_cases h2 : (!trace.isEmpty && allHotKernelsOptimized orig trace hotKernels) = true
    · simp only [h2, ↓reduceIte] at h
      cases hrep : replayRewrites (lowerProg orig) trace with
      | none => simp [hrep] at h
      | some r' =>
          simp only [hrep] at h
          by_cases hc : runtimeProgOkBoolLayout L (liftProg r') = true
          · simp only [hc, ↓reduceIte, Option.some.injEq] at h
            subst h; rfl
          · simp [hc] at h
    · simp [h2] at h

/-- `--strict-prod` NEVER silently falls back to `Dev` in `compileDeclProd`. -/
theorem compileDeclProd_strict_no_fallback (p : DeclProg) (trace : RewriteTrace)
    (hotKernels : List String := []) (out : DeclPipelineOutput)
    (h : compileDeclProd p trace true hotKernels = some out) :
    out.mode = .optimized := by
  unfold compileDeclProd at h
  cases hlow : lowerDecl p with
  | none => simp [hlow] at h
  | some res =>
      simp only [hlow] at h
      cases hprod : compileProdFromTraceLayout res.layout res.core trace true hotKernels with
      | none => simp [hprod] at h
      | some prodOut =>
          simp only [hprod] at h
          cases hwg : compileWgslLayout res.layout prodOut.core with
          | none => simp [hwg] at h
          | some wgslOut =>
              simp only [hwg, Option.some.injEq] at h
              subst h
              exact compileProdFromTraceLayout_strict_no_fallback res.layout res.core trace hotKernels prodOut hprod

/-! ## 3. Dual-Backend Soundness (`declPipeline_both_targets_sound`) -/

private theorem compileDeclProd_parts (p : DeclProg) (trace : RewriteTrace) (strictProd : Bool)
    (hotKernels : List String) (out : DeclPipelineOutput)
    (h : compileDeclProd p trace strictProd hotKernels = some out) :
    ∃ res prodOut,
      lowerDecl p = some res ∧
      compileProdFromTraceLayout res.layout res.core trace strictProd hotKernels = some prodOut ∧
      compileWgslLayout res.layout prodOut.core = some out.wgsl ∧
      out.layout = res.layout ∧
      out.slotMap = res.slotMap ∧
      out.origCore = res.core ∧
      out.core = prodOut.core ∧
      out.wasm = prodOut.wasm ∧
      out.mode = prodOut.mode ∧
      out.tags = res.tags := by
  unfold compileDeclProd at h
  cases hlow : lowerDecl p with
  | none => simp [hlow] at h
  | some res =>
      simp only [hlow] at h
      cases hprod : compileProdFromTraceLayout res.layout res.core trace strictProd hotKernels with
      | none => simp [hprod] at h
      | some prodOut =>
          simp only [hprod] at h
          cases hwg : compileWgslLayout res.layout prodOut.core with
          | none => simp [hwg] at h
          | some wgslOut =>
              simp only [hwg, Option.some.injEq] at h
              subst h
              exact ⟨res, prodOut, rfl, hprod, hwg, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

private theorem lowerDecl_layoutOfDecl_some (p : DeclProg) (res : DeclLowerResult)
    (hlow : lowerDecl p = some res) :
    layoutOfDecl p = some (res.layout, res.slotMap) := by
  unfold lowerDecl at hlow
  by_cases h1 : (!checkDeclProg p || !noReservedTempNames p) = true
  · simp [h1] at hlow
  · simp only [h1, Bool.false_eq_true, ↓reduceIte] at hlow
    cases hEnv : buildDeclEnv p with
    | none => simp [hEnv] at hlow
    | some env =>
        simp only [hEnv] at hlow
        cases hLay : layoutOfDecl p with
        | none => simp [hLay] at hlow
        | some pr =>
            rcases pr with ⟨L, sm⟩
            simp only [hLay] at hlow
            by_cases hPl : checkProgLowerable sm p = true
            · simp only [hPl, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hlow
              cases hWg : compileWgslLayout L (buildLoweredCoreProg L sm p) with
              | none => simp [hWg] at hlow
              | some wg =>
                  simp only [hWg, Option.some.injEq] at hlow
                  subst hlow; rfl
            · simp [hPl] at hlow

/-- **Phase 25 Theorem 1 (`declPipeline_both_targets_sound`)**:
    Compiling any declarative `.Wrela 2.0` program with `compileDeclProd` (supporting
    `--target both` with optional certified RVSDG `RewriteTrace` and `--strict-prod`)
    simultaneously certifies:
    1. Valid 64-byte-aligned disjoint `MemoryLayout` (`out.layout.valid`, `out.slotMap.validIn out.layout`),
    2. `ProgRefines out.origCore out.core` and `RuntimeProgOkLayout out.layout out.core`,
    3. Both `passesBinaryAudit out.wasm = true` AND `wgslZeroFloatAudit out.wgsl = true`,
    4. Bit-exact `AuditWasm == AuditWGSL == evalStep` parity on every function, `stateHash`,
       `output`, and return value,
    5. Direct 4-way semantic chain from `evalDeclStep p mem` to BOTH `out.wasm` and `out.wgsl`
       for every direct-lowerable declarative world. -/
theorem declPipeline_both_targets_sound (p : DeclProg) (trace : RewriteTrace)
    (strictProd : Bool) (hotKernels : List String := []) (out : DeclPipelineOutput)
    (h : compileDeclProd p trace strictProd hotKernels = some out) :
    out.layout.valid = true ∧
    out.slotMap.validIn out.layout ∧
    out.layout.scratchBytes = out.layout.stateBytes ∧
    ProgRefines out.origCore out.core ∧
    RuntimeProgOkLayout out.layout out.core ∧
    passesBinaryAudit out.wasm = true ∧
    wgslZeroFloatAudit out.wgsl = true ∧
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
  obtain ⟨res, prodOut, hlow, hprod, hwg, hLayEq, hSmEq, hOrigEq, hCoreEq, hWasmEq, _, _⟩ :=
    compileDeclProd_parts p trace strictProd hotKernels out h
  have hLay := lowerDecl_layoutOfDecl_some p res hlow
  obtain ⟨hLv, hScr, hSmVal, _, _, _⟩ := layoutOfDecl_valid p res.layout res.slotMap hLay
  obtain ⟨_, href, hokOut, haudit, hsimWasm⟩ :=
    compileProdFromTrace_sound_layout res.layout res.core trace strictProd prodOut hotKernels hprod
  have hzf : wgslZeroFloatAudit out.wgsl = true :=
    compileWgsl_zero_float res.layout prodOut.core out.wgsl hwg
  have hFnSim :
      ∀ (fnName : String) (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val),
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
        (∃ wfuel, evalWgslStep out.wgsl fnName mem wfuel = some (m2, v)) := by
    intro fnName mem fuel m2 cov v hwf hev
    rw [hLayEq] at hwf
    rw [hOrigEq] at hev
    obtain ⟨mod, f, wfuel, hlu, hwfM, hdec, hcall, hwf2, hhash⟩ := hsimWasm fnName mem fuel m2 cov v hwf hev
    obtain ⟨fuel2, cov2, hev2⟩ := href.2 fnName mem fuel m2 cov v hev
    have hwgEq := compileWgsl_equiv_wasm res.layout false prodOut.core out.wgsl fnName mem fuel2 m2 cov2 v hwg hwf hev2
    obtain ⟨_, _, _, _, _, _, _, _, _, houtSlice⟩ := hwgEq.2.2
    refine ⟨⟨mod, f, wfuel, ?_, hwfM, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
    · rw [hCoreEq]; exact hlu
    · rw [hWasmEq]; exact hdec
    · rw [hLayEq]; exact hcall
    · rw [hLayEq]; exact hwf2
    · rw [hLayEq]; exact hhash
    · rw [hLayEq]; exact houtSlice
    · exact ⟨fuel2, hwgEq.2.1⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, hzf, hFnSim, ?_⟩
  · rw [hLayEq]; exact hLv
  · rw [hSmEq, hLayEq]; exact hSmVal
  · rw [hLayEq]; exact hScr
  · rw [hOrigEq, hCoreEq]; exact href
  · rw [hLayEq, hCoreEq]; exact hokOut
  · rw [hWasmEq]; exact haudit
  · intro hdir mem m2 ret hwf hevD
    rw [hSmEq] at hdir
    rw [hLayEq] at hwf
    obtain ⟨fuel, cov, hevC, _⟩ := declLower_preserves_semantics p res hlow hdir mem m2 ret hwf hevD
    have hSim := hFnSim "step_world" mem fuel m2 cov (.scalar ret) (by rw [hLayEq]; exact hwf) (by rw [hOrigEq]; exact hevC)
    obtain ⟨⟨mod, f, wfuel, hlu, hwfM, hdec, hcall, hwf2, hhash, _⟩, ⟨wfG, hwgStep⟩⟩ := hSim
    exact ⟨⟨mod, f, wfuel, hlu, hwfM, hdec, hcall, hwf2, hhash⟩, ⟨wfG, hwgStep⟩⟩

private theorem updateFnAt_preserves_meta : ∀ (fns fns' : List RvsdgFn) (idx : Nat)
    (g : RvsdgFn → Option RvsdgFn),
    (∀ f f', g f = some f' → f'.name = f.name ∧ f'.params = f.params ∧ f'.retTy = f.retTy) →
    updateFnAt fns idx g = some fns' →
    fns'.map (fun f => (f.name, f.params, f.retTy)) = fns.map (fun f => (f.name, f.params, f.retTy))
  | [], _, _, _, _, h => by simp [updateFnAt] at h
  | f :: rest, fns', 0, g, hg, h => by
      simp only [updateFnAt] at h
      cases hgf : g f with
      | none => simp [hgf] at h
      | some f' =>
          simp only [hgf, Option.map_some, Option.some.injEq] at h
          subst h
          obtain ⟨hn, hp, hr⟩ := hg f f' hgf
          simp [hn, hp, hr]
  | f :: rest, fns', idx + 1, g, hg, h => by
      simp only [updateFnAt] at h
      cases hu : updateFnAt rest idx g with
      | none => simp [hu] at h
      | some rest' =>
          simp only [hu, Option.map_some, Option.some.injEq] at h
          subst h
          simp [updateFnAt_preserves_meta rest rest' idx g hg hu]

private theorem applyStep_preserves_meta (p p' : RvsdgProg) (st : RewriteStep)
    (h : applyStep p st = some p') :
    p'.fns.map (fun f => (f.name, f.params, f.retTy)) = p.fns.map (fun f => (f.name, f.params, f.retTy)) := by
  cases st with
  | tier1 fnIdx rPath slot ePath rule =>
      simp only [applyStep] at h
      rcases Option.map_eq_some_iff.mp h with ⟨fns', hu, hEq⟩
      subst hEq
      exact updateFnAt_preserves_meta p.fns fns' fnIdx _ (fun f f' hg => by
        cases h1 : getRegionAt f.body rPath with
        | none => simp [h1] at hg
        | some subR =>
            simp only [h1] at hg
            cases h2 : getRegionExprSlot subR slot with
            | none => simp [h2] at hg
            | some slotE =>
                simp only [h2] at hg
                cases h3 : getExprAt slotE ePath with
                | none => simp [h3] at hg
                | some subE =>
                    simp only [h3] at hg
                    cases h4 : applyTier1 rule subE with
                    | none => simp [h4] at hg
                    | some subE' =>
                        simp only [h4] at hg
                        cases h5 : setExprAt slotE ePath subE' with
                        | none => simp [h5] at hg
                        | some slotE' =>
                            simp only [h5] at hg
                            cases h6 : setRegionExprSlot subR slot slotE' with
                            | none => simp [h6] at hg
                            | some subR' =>
                                simp only [h6] at hg
                                cases h7 : setRegionAt f.body rPath subR' with
                                | none => simp [h7] at hg
                                | some body' =>
                                    simp only [h7, Option.some.injEq] at hg
                                    subst hg; exact ⟨rfl, rfl, rfl⟩) hu
  | tier2 fnIdx rPath rule =>
      simp only [applyStep] at h
      rcases Option.map_eq_some_iff.mp h with ⟨fns', hu, hEq⟩
      subst hEq
      exact updateFnAt_preserves_meta p.fns fns' fnIdx _ (fun f f' hg => by
        cases h1 : getRegionAt f.body rPath with
        | none => simp [h1] at hg
        | some subR =>
            simp only [h1] at hg
            cases h2 : applyTier2 rule subR with
            | none => simp [h2] at hg
            | some subR' =>
                simp only [h2] at hg
                cases h3 : setRegionAt f.body rPath subR' with
                | none => simp [h3] at hg
                | some body' =>
                    simp only [h3, Option.some.injEq] at hg
                    subst hg; exact ⟨rfl, rfl, rfl⟩) hu

private theorem replayRewrites_preserves_meta : ∀ (tr : RewriteTrace) (p p' : RvsdgProg),
    replayRewrites p tr = some p' →
    p'.fns.map (fun f => (f.name, f.params, f.retTy)) = p.fns.map (fun f => (f.name, f.params, f.retTy))
  | [], p, p', h => by simp [replayRewrites] at h; subst h; rfl
  | st :: rest, p, p', h => by
      simp only [replayRewrites] at h
      cases hs : applyStep p st with
      | none => simp [hs] at h
      | some pMid =>
          simp only [hs] at h
          rw [replayRewrites_preserves_meta rest pMid p' h, applyStep_preserves_meta p pMid st hs]

private theorem lookupFn_sig_of_same_meta : ∀ (fns1 fns2 : List CoreFn) (nm : String) (f1 f2 : CoreFn),
    fns1.map (fun f => (f.name, f.params, f.retTy)) = fns2.map (fun f => (f.name, f.params, f.retTy)) →
    fns1.find? (fun f => f.name == nm) = some f1 →
    fns2.find? (fun f => f.name == nm) = some f2 →
    f2.params = f1.params ∧ f2.retTy = f1.retTy
  | [], [], _, _, _, _, h1, _ => by simp at h1
  | _ :: _, [], _, _, _, hm, _, _ => by simp at hm
  | [], _ :: _, _, _, _, hm, _, _ => by simp at hm
  | a :: as, b :: bs, nm, f1, f2, hm, h1, h2 => by
      simp only [List.map_cons, List.cons.injEq, Prod.mk.injEq] at hm
      obtain ⟨⟨hnm, hpr, hrt⟩, hrest⟩ := hm
      simp only [List.find?] at h1 h2
      rw [hnm] at h1
      by_cases hb : (b.name == nm) = true
      · simp only [hb, Option.some.injEq] at h1 h2
        subst h1; subst h2; exact ⟨hpr.symm, hrt.symm⟩
      · have hbf := Bool.eq_false_iff.mpr hb
        simp only [hbf] at h1 h2
        exact lookupFn_sig_of_same_meta as bs nm f1 f2 hrest h1 h2

private theorem compileProdFromTraceLayout_preserves_meta (L : MemoryLayout) (orig : CoreProg)
    (trace : RewriteTrace) (strictProd : Bool) (hk : List String) (out : ProdOutput)
    (h : compileProdFromTraceLayout L orig trace strictProd hk = some out) :
    out.core.fns.map (fun f => (f.name, f.params, f.retTy)) = orig.fns.map (fun f => (f.name, f.params, f.retTy)) := by
  unfold compileProdFromTraceLayout at h
  by_cases h1 : (!L.valid || !runtimeProgOkBoolLayout L orig) = true
  · simp [h1] at h
  · simp only [h1, Bool.false_eq_true, ↓reduceIte] at h
    by_cases h2 : (!trace.isEmpty && allHotKernelsOptimized orig trace hk) = true
    · simp only [h2, ↓reduceIte] at h
      cases hrep : replayRewrites (lowerProg orig) trace with
      | none =>
          simp only [hrep] at h
          cases strictProd <;> simp at h
          subst h; rfl
      | some r' =>
          simp only [hrep] at h
          by_cases hc : runtimeProgOkBoolLayout L (liftProg r') = true
          · simp only [hc, ↓reduceIte, Option.some.injEq] at h
            subst h
            have hm := replayRewrites_preserves_meta trace (lowerProg orig) r' hrep
            simpa [liftProg, lowerProg, liftFn, lowerFn, List.map_map, Function.comp_def] using hm
          · simp only [hc, Bool.false_eq_true, ↓reduceIte] at h
            cases strictProd <;> simp at h
            subst h; rfl
    · simp only [h2, Bool.false_eq_true, ↓reduceIte] at h
      cases strictProd <;> simp at h
      subst h; rfl

/-- **Phase 25 Theorem 2 (`tune_semantics_invariant`)**:
    Removing (`newTunes = []`) or replacing (`newTunes` arbitrary) any `tune` block in a
    declarative `.Wrela 2.0` world — even when the two schedules produce two DIFFERENT
    certified RVSDG `RewriteTrace`s (`trace1` vs `trace2`) and different `strictProd`/
    `hotKernels` settings — NEVER alters:
    1. Layout, slot map, lowered baseline `origCore`, or `LowerTags`,
    2. Direct declarative operational semantics `evalDeclStep`,
    3. `AuditWasm` return value, linear memory (`wasmMemOfLayout`), `stateHash`, or `output`,
    4. `AuditWGSL` return value, memory, `stateHash`, or `output`! -/
theorem tune_semantics_invariant (p : DeclProg) (newTunes : List TuneDecl)
    (trace1 trace2 : RewriteTrace) (strict1 strict2 : Bool)
    (hk1 hk2 : List String := []) (out1 out2 : DeclPipelineOutput)
    (h1 : compileDeclProd p trace1 strict1 hk1 = some out1)
    (h2 : compileDeclProd (replaceTuneItems p newTunes) trace2 strict2 hk2 = some out2) :
    out2.layout = out1.layout ∧
    out2.slotMap = out1.slotMap ∧
    out2.origCore = out1.origCore ∧
    out2.tags = out1.tags ∧
    (∀ mem, evalDeclStep (replaceTuneItems p newTunes) mem = evalDeclStep p mem ∧
            evalDeclStep (stripTuneItems p) mem = evalDeclStep p mem) ∧
    (∀ (fnName : String) (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val),
       mem.WFLayout out1.layout →
       evalStep out1.origCore fnName mem fuel = some (m2, cov, v) →
       (∃ (mod1 mod2 : AuditModule) (f1 f2 : CoreFn) (wf1 wf2 : Nat),
          lookupFn out1.core fnName = some f1 ∧
          lookupFn out2.core fnName = some f2 ∧
          f2.params = f1.params ∧
          f2.retTy = f1.retTy ∧
          passesBinaryAudit out1.wasm = true ∧
          passesBinaryAudit out2.wasm = true ∧
          decodeAuditWasm out1.wasm = some mod1 ∧
          decodeAuditWasm out2.wasm = some mod2 ∧
          evalWasmCallMem mod1 (sanitizeExportName fnName)
            (f1.params.map (fun pr => WVal.zeroOf (tyToWTy pr.2)))
            (wasmMemOfLayout out1.layout mem) wf1 =
            some ([wasmValOfTy f1.retTy v], wasmMemOfLayout out1.layout m2) ∧
          evalWasmCallMem mod2 (sanitizeExportName fnName)
            (f1.params.map (fun pr => WVal.zeroOf (tyToWTy pr.2)))
            (wasmMemOfLayout out1.layout mem) wf2 =
            some ([wasmValOfTy f1.retTy v], wasmMemOfLayout out1.layout m2) ∧
          stateHashBytes (ofBytesList ((wasmMemOfLayout out1.layout m2).take out1.layout.stateBytes)) = stateHash m2 ∧
          ((wasmMemOfLayout out1.layout m2).drop (segBaseOf out1.layout .output)).take out1.layout.outputBytes =
            byteList m2.output) ∧
       (∃ wg1 wg2,
          wgslZeroFloatAudit out1.wgsl = true ∧
          wgslZeroFloatAudit out2.wgsl = true ∧
          evalWgslStep out1.wgsl fnName mem wg1 = some (m2, v) ∧
          evalWgslStep out2.wgsl fnName mem wg2 = some (m2, v))) := by
  obtain ⟨res1, _, hlow1, _, _, hL1, hS1, hO1, _, _, _, hT1⟩ :=
    compileDeclProd_parts p trace1 strict1 hk1 out1 h1
  obtain ⟨res2, _, hlow2, _, _, hL2, hS2, hO2, _, _, _, hT2⟩ :=
    compileDeclProd_parts (replaceTuneItems p newTunes) trace2 strict2 hk2 out2 h2
  rw [lowerDecl_replaceTuneItems p newTunes] at hlow2
  rw [hlow1] at hlow2
  injection hlow2 with hresEq
  subst hresEq
  have hLayEq : out2.layout = out1.layout := by rw [hL2, hL1]
  have hSmEq : out2.slotMap = out1.slotMap := by rw [hS2, hS1]
  have hOrigEq : out2.origCore = out1.origCore := by rw [hO2, hO1]
  have hTagsEq : out2.tags = out1.tags := by rw [hT2, hT1]
  have hSnd1 := declPipeline_both_targets_sound p trace1 strict1 hk1 out1 h1
  have hSnd2 := declPipeline_both_targets_sound (replaceTuneItems p newTunes) trace2 strict2 hk2 out2 h2
  refine ⟨hLayEq, hSmEq, hOrigEq, hTagsEq,
    fun mem => ⟨evalDeclStep_replaceTuneItems p newTunes mem, evalDeclStep_stripTuneItems p mem⟩, ?_⟩
  intro fnName mem fuel m2 cov v hwf hev
  have hSim1 := hSnd1.2.2.2.2.2.2.2.1 fnName mem fuel m2 cov v hwf hev
  have hSim2 := hSnd2.2.2.2.2.2.2.2.1 fnName mem fuel m2 cov v (by rw [hLayEq]; exact hwf) (by rw [hOrigEq]; exact hev)
  obtain ⟨⟨mod1, f1, wf1, hlu1, _, hdec1, hcall1, _, hhash1, hout1⟩, ⟨wg1, hwg1⟩⟩ := hSim1
  obtain ⟨⟨mod2, f2, wf2, hlu2, _, hdec2, hcall2, _, _, _⟩, ⟨wg2, hwg2⟩⟩ := hSim2
  have hfSig : f2.params = f1.params ∧ f2.retTy = f1.retTy := by
    obtain ⟨_, prod1, _, hprod1, _, _, _, hO1', hC1', _, _, _⟩ :=
      compileDeclProd_parts p trace1 strict1 hk1 out1 h1
    obtain ⟨_, prod2, _, hprod2, _, _, _, hO2', hC2', _, _, _⟩ :=
      compileDeclProd_parts (replaceTuneItems p newTunes) trace2 strict2 hk2 out2 h2
    have hm1 := compileProdFromTraceLayout_preserves_meta _ _ _ _ _ _ hprod1
    have hm2 := compileProdFromTraceLayout_preserves_meta _ _ _ _ _ _ hprod2
    rw [← hC1', ← hO1'] at hm1
    rw [← hC2', ← hO2', hOrigEq] at hm2
    exact lookupFn_sig_of_same_meta out1.core.fns out2.core.fns fnName f1 f2 (by rw [hm1, hm2]) hlu1 hlu2
  rw [hLayEq, hfSig.1, hfSig.2] at hcall2
  exact ⟨⟨mod1, mod2, f1, f2, wf1, wf2, hlu1, hlu2, hfSig.1, hfSig.2,
      hSnd1.2.2.2.2.2.1, hSnd2.2.2.2.2.2.1, hdec1, hdec2, hcall1, hcall2, hhash1, hout1⟩,
    ⟨wg1, wg2, hSnd1.2.2.2.2.2.2.1, hSnd2.2.2.2.2.2.2.1, hwg1, hwg2⟩⟩

/-! ## 5. Concrete Positive & Negative Anti-Vacuity Witnesses -/

/-- Positive witness declarative world with a `tune` block AND an optimizable `step` (`x + 0`)
    so `--strict-prod` genuinely transforms `core` (`outOpt.core ≠ outBase.core`) while
    preserving bit-exact semantics across `stripTuneItems` and `replaceTuneItems`! -/
def phase25TunedWorld : DeclProg :=
  { name := "Phase25Tuned"
    items :=
      [ .indexDecl { name := "Cell", kind := .fin 2 }
      , .clockDecl { name := "tick", rate := .rate1x }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 5 }
      , .stepDecl
          { name := "bump", params := [("x", .i32)], retTy := .i32
            body := .binop .add (.binop .bitAnd (.var "x") (.lit 255)) (.lit 0) }
      , .dynamicsDecl
          { name := "step_heat", clk := "tick", locality := 0, rewind := .landauer
            body :=
              [ .forEach "c" "Cell"
                  [ .letS "d" (.call "bump" [.indexGet "heat" (.var "c")])
                  , .shear (.fieldT "heat" "c") .addEq (.lit 1) ] ] }
      , .tuneDecl
          { name := "default_sched"
            entries :=
              [ { target := "step_heat", passes := [{ name := "lightcone", arg := some 0 }, { name := "stoke", arg := some 64 }] } ] }
      ] }

/-- Alternate `tune` schedule block used to verify `replaceTuneItems` invariance. -/
def phase25AltTune : TuneDecl :=
  { name := "alt_gpu_sched"
    entries :=
      [ { target := "step_heat", passes := [{ name := "wgsl_par", arg := some 256 }, { name := "defect_cascade", arg := none }] } ] }

/-- Real certified RVSDG Tier-1 optimization step targeting `step_bump`'s `x + 0 -> x`
    (fnIdx = 0 because `step_bump` is lowered first before `step_world` and `init_world`,
    body is `.seq (.assign "__ret" (binop .i32 .add (.var "x") (.lit .i32 0))) (.returnStmt (.var "__ret"))`). -/
def phase25CertifiedOptTrace : RewriteTrace :=
  [ .tier1 0 [.seqL] 0 [] .addI32ZeroR ]

/-- Tampered invalid rewrite step (attempts `xorZeroR` on an `add` node -> rejected!). -/
def phase25TamperedTrace : RewriteTrace :=
  [ .tier1 0 [.seqL] 0 [] .xorZeroR ]

/-- Raw imperative `CoreAST` source string that MUST be rejected by `compileDeclSource`
    (imperative gate closure without `--internal-core-ir`). -/
def phase25ImperativeRawSource : ByteArray :=
  "fn step() -> i32 { var x: i32 = 0; while (x < 4) { x = x + 1; } return x; }".toUTF8

private def phase25L0 : MemoryLayout :=
  { stateBytes := 64, inputBytes := 64, tableBytes := 64,
    outputBytes := 64, evalBytes := 64, scratchBytes := 64, maxAstNodes := 16384 }

private def phase25Sm0 : DeclSlotMap :=
  { fields := [{ name := "heat", indexSet := "Cell", card := 2, off := 4, bytes := 8, initVal := 5 }]
    entityFields := [], pools := [], channels := [], cortices := [], shapes := []
    steps := [{ name := "bump", arity := 1 }]
    enums := [], laws := []
    domains := [("Cell", 2)], neighbors := []
    clocks := [{ name := "tick", rate := .rate1x }]
    usedStateBytes := 12, usedInputBytes := 0, usedTableBytes := 0,
    usedOutputBytes := 0, usedEvalBytes := 0 }

private theorem phase25_tuned_lower_staged :
    ∃ env0,
      lowerDecl phase25TunedWorld = some
        { layout := phase25L0
          slotMap := phase25Sm0
          core := buildLoweredCoreProg phase25L0 phase25Sm0 phase25TunedWorld
          wgsl := compileWgslRaw phase25L0 (buildLoweredCoreProg phase25L0 phase25Sm0 phase25TunedWorld)
          tags := buildLowerTags env0 phase25TunedWorld } ∧
      phase25L0.valid = true ∧
      runtimeProgOkBoolLayout phase25L0 (buildLoweredCoreProg phase25L0 phase25Sm0 phase25TunedWorld) = true := by
  let env0 : DeclEnv :=
    { typeNames := []
      indices := [{ name := "Cell", card := 2, diameter := 2, neighborBase := none, neighborRadius := 0 }]
      pools := []
      clocks := [{ name := "tick", rate := .rate1x }]
      fields := [{ name := "heat", indexSet := "Cell", ty := .i32, clk := none }]
      channels := [], entities := [], shapes := [], steps := ["bump"], cortices := [] }
  have hEnv : buildDeclEnv phase25TunedWorld = some env0 := by decide
  have hChk : checkDeclProg phase25TunedWorld = true := by
    unfold checkDeclProg checkDeclProgReport; rw [hEnv]; decide
  have hLay : layoutOfDecl phase25TunedWorld = some (phase25L0, phase25Sm0) := by
    unfold layoutOfDecl; rw [hEnv]; decide
  have hNoRes : noReservedTempNames phase25TunedWorld = true := by decide
  have hPl : checkProgLowerable phase25Sm0 phase25TunedWorld = true := by decide
  have hLv : phase25L0.valid = true := by decide
  have hOk : runtimeProgOkBoolLayout phase25L0 (buildLoweredCoreProg phase25L0 phase25Sm0 phase25TunedWorld) = true := by decide
  have hWg : compileWgslLayout phase25L0 (buildLoweredCoreProg phase25L0 phase25Sm0 phase25TunedWorld) =
      some (compileWgslRaw phase25L0 (buildLoweredCoreProg phase25L0 phase25Sm0 phase25TunedWorld)) := by
    unfold compileWgslLayout; simp [hLv, hOk]
  refine ⟨env0, ?_, hLv, hOk⟩
  unfold lowerDecl; simp [hChk, hNoRes, hEnv, hLay, hPl, hWg]

/-- **Phase 25 Concrete Anti-Vacuity Witness Theorem**:
    1. Positive witness: `phase25TunedWorld` compiles cleanly in fallback (`Dev`) AND
       `--strict-prod` (`.optimized`) modes, with `stripTuneItems` and `replaceTuneItems`
       producing identical layout/origCore/tags AND a genuine non-trivial AST optimization
       (`outOpt.core.fns ≠ outBase.core.fns`, `passesBinaryAudit outOpt.wasm = true`,
       `wgslZeroFloatAudit outOpt.wgsl = true`).
    2. Negative witness 1 (Imperative Gate): raw imperative `CoreAST` source is REJECTED
       (`compileDeclSource phase25ImperativeRawSource [] false = none`).
    3. Negative witness 2 (`--strict-prod` gate): empty trace and tampered invalid rewrite
       step are BOTH REJECTED under `strictProd = true` (`= none`). -/
private def firstAssignTopBinOp : CoreStmt → Option BinOp
  | .seq (.assign _ (.binop _ op _ _)) _ => some op
  | _ => none

/-- Round-trip bridge: compiling rendered declarative `.Wrela 2.0` source bytes
    through `compileDeclSource` agrees identically with `compileDeclProd`. -/
theorem compileDeclSource_declRenderBytes (p : DeclProg) (seed : Nat) (h : DeclProgWF p)
    (trace : RewriteTrace) (strictProd : Bool) (hotKernels : List String := []) :
    compileDeclSource (declRenderBytes p seed) trace strictProd hotKernels =
      compileDeclProd p trace strictProd hotKernels := by
  obtain ⟨mask, hrt⟩ := decl_roundtrip_sound p seed h
  unfold compileDeclSource
  unfold declLexAndParse at hrt
  cases hlx : declLex (declRenderBytes p seed) with
  | none => simp [hlx] at hrt
  | some toks =>
      simp only [hlx, Option.bind_some] at hrt ⊢
      rw [hrt]

theorem phase25_anti_vacuity_witnesses :
    (∃ outBase outStrip outOpt,
       compileDeclProd phase25TunedWorld [] false = some outBase ∧
       compileDeclSource (declRenderBytes phase25TunedWorld 0) [] false = some outBase ∧
       compileDeclProd (stripTuneItems phase25TunedWorld) [] false = some outStrip ∧
       compileDeclProd (replaceTuneItems phase25TunedWorld [phase25AltTune]) phase25CertifiedOptTrace true = some outOpt ∧
       outBase.mode = .fallbackDev ∧
       outOpt.mode = .optimized ∧
       outStrip.layout = outBase.layout ∧
       outStrip.origCore = outBase.origCore ∧
       outOpt.layout = outBase.layout ∧
       outOpt.origCore = outBase.origCore ∧
       outOpt.core.fns ≠ outBase.core.fns ∧
       passesBinaryAudit outOpt.wasm = true ∧
       wgslZeroFloatAudit outOpt.wgsl = true) ∧
    compileDeclSource phase25ImperativeRawSource [] false = none ∧
    compileDeclProd phase25TunedWorld [] true = none ∧
    compileDeclProd phase25TunedWorld phase25TamperedTrace true = none := by
  obtain ⟨env0, hlow, hL0v, hOrigOk0⟩ := phase25_tuned_lower_staged
  let orig := buildLoweredCoreProg phase25L0 phase25Sm0 phase25TunedWorld
  have hOrigOk : runtimeProgOkBoolLayout phase25L0 orig = true := hOrigOk0
  have hWgOrig : compileWgslLayout phase25L0 orig = some (compileWgslRaw phase25L0 orig) := by
    unfold compileWgslLayout; simp only [hL0v, hOrigOk, Bool.and_self, ↓reduceIte]
  have hProdBase : compileProdFromTraceLayout phase25L0 orig [] false [] =
      some { mode := .fallbackDev, core := orig, wasm := compileDevLayoutBytes phase25L0 false orig } := by
    unfold compileProdFromTraceLayout
    simp only [hL0v, hOrigOk, Bool.not_true, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
      List.isEmpty_nil, Bool.false_and]
  have hBase : compileDeclProd phase25TunedWorld [] false =
      some { worldName := phase25TunedWorld.name, mode := .fallbackDev, layout := phase25L0,
             slotMap := phase25Sm0, origCore := orig, core := orig,
             wasm := compileDevLayoutBytes phase25L0 false orig,
             wgsl := compileWgslRaw phase25L0 orig, wgslSource := emitWgslText (compileWgslRaw phase25L0 orig) "step_world",
             tags := buildLowerTags env0 phase25TunedWorld, tunes := extractTuneDecls phase25TunedWorld } := by
    unfold compileDeclProd; simp [hlow, hProdBase, hWgOrig, orig]
  have hStrip : compileDeclProd (stripTuneItems phase25TunedWorld) [] false =
      some { worldName := phase25TunedWorld.name, mode := .fallbackDev, layout := phase25L0,
             slotMap := phase25Sm0, origCore := orig, core := orig,
             wasm := compileDevLayoutBytes phase25L0 false orig,
             wgsl := compileWgslRaw phase25L0 orig, wgslSource := emitWgslText (compileWgslRaw phase25L0 orig) "step_world",
             tags := buildLowerTags env0 phase25TunedWorld, tunes := extractTuneDecls (stripTuneItems phase25TunedWorld) } := by
    unfold compileDeclProd; rw [lowerDecl_stripTuneItems]; simp [hlow, hProdBase, hWgOrig, orig, stripTuneItems]
  have hRepCheck : (replayRewrites (lowerProg orig) phase25CertifiedOptTrace).isSome = true := by decide
  cases hRep : replayRewrites (lowerProg orig) phase25CertifiedOptTrace with
  | none => simp [hRep] at hRepCheck
  | some rOpt =>
      have hCandOk : runtimeProgOkBoolLayout phase25L0 (liftProg rOpt) = true := by
        have hCheck : ((replayRewrites (lowerProg orig) phase25CertifiedOptTrace).map
            (fun r => runtimeProgOkBoolLayout phase25L0 (liftProg r))) = some true := by decide
        rw [hRep] at hCheck; simp only [Option.map_some, Option.some.injEq] at hCheck; exact hCheck
      have hNeq : (liftProg rOpt).fns ≠ orig.fns := by
        intro hEq
        have hOpEq : (liftProg rOpt).fns.map (fun f => firstAssignTopBinOp f.body) =
            orig.fns.map (fun f => firstAssignTopBinOp f.body) := by rw [hEq]
        have hOpNeq : ((replayRewrites (lowerProg orig) phase25CertifiedOptTrace).map
            (fun r => (liftProg r).fns.map (fun f => firstAssignTopBinOp f.body) !=
              orig.fns.map (fun f => firstAssignTopBinOp f.body))) = some true := by decide
        rw [hRep] at hOpNeq
        simp only [Option.map_some, Option.some.injEq, bne_iff_ne] at hOpNeq
        exact hOpNeq hOpEq
      have hNonEmpty : phase25CertifiedOptTrace.isEmpty = false := rfl
      have hHot : allHotKernelsOptimized orig phase25CertifiedOptTrace [] = true := rfl
      have hProdOpt : compileProdFromTraceLayout phase25L0 orig phase25CertifiedOptTrace true [] =
          some { mode := .optimized, core := liftProg rOpt, wasm := compileDevLayoutBytes phase25L0 true (liftProg rOpt) } := by
        unfold compileProdFromTraceLayout
        simp only [hL0v, hOrigOk, Bool.not_true, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
          hNonEmpty, Bool.not_false, hHot, Bool.and_self]
        rw [hRep]; dsimp only
        simp only [hCandOk, ↓reduceIte]
      have hWgOpt : compileWgslLayout phase25L0 (liftProg rOpt) = some (compileWgslRaw phase25L0 (liftProg rOpt)) := by
        unfold compileWgslLayout; simp only [hL0v, hCandOk, Bool.and_self, ↓reduceIte]
      let outOpt : DeclPipelineOutput :=
        { worldName := phase25TunedWorld.name, mode := .optimized, layout := phase25L0,
          slotMap := phase25Sm0, origCore := orig, core := liftProg rOpt,
          wasm := compileDevLayoutBytes phase25L0 true (liftProg rOpt),
          wgsl := compileWgslRaw phase25L0 (liftProg rOpt),
          wgslSource := emitWgslText (compileWgslRaw phase25L0 (liftProg rOpt)) "step_world",
          tags := buildLowerTags env0 phase25TunedWorld,
          tunes := extractTuneDecls (replaceTuneItems phase25TunedWorld [phase25AltTune]) }
      have hOpt : compileDeclProd (replaceTuneItems phase25TunedWorld [phase25AltTune]) phase25CertifiedOptTrace true =
          some outOpt := by
        unfold compileDeclProd; rw [lowerDecl_replaceTuneItems]; simp [hlow, hProdOpt, hWgOpt, orig, outOpt, replaceTuneItems]
      have hOptSnd := declPipeline_both_targets_sound (replaceTuneItems phase25TunedWorld [phase25AltTune])
        phase25CertifiedOptTrace true [] outOpt hOpt
      have hNegImp : compileDeclSource phase25ImperativeRawSource [] false = none := by
        unfold compileDeclSource phase25ImperativeRawSource; decide
      have hNegEmpty : compileDeclProd phase25TunedWorld [] true = none := by
        unfold compileDeclProd; rw [hlow]; dsimp only
        have hP : compileProdFromTraceLayout phase25L0 orig [] true [] = none := by
          unfold compileProdFromTraceLayout
          simp only [hL0v, hOrigOk, Bool.not_true, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
            List.isEmpty_nil, Bool.false_and]
        rw [hP]
      have hNegTamp : compileDeclProd phase25TunedWorld phase25TamperedTrace true = none := by
        unfold compileDeclProd; rw [hlow]; dsimp only
        have hRepNone : replayRewrites (lowerProg orig) phase25TamperedTrace = none := by decide
        have hNonEmptyT : phase25TamperedTrace.isEmpty = false := rfl
        have hHotT : allHotKernelsOptimized orig phase25TamperedTrace [] = true := rfl
        have hP : compileProdFromTraceLayout phase25L0 orig phase25TamperedTrace true [] = none := by
          unfold compileProdFromTraceLayout
          simp only [hL0v, hOrigOk, Bool.not_true, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
            hNonEmptyT, Bool.not_false, hHotT, Bool.and_self]
          rw [hRepNone]
        rw [hP]
      have hWf : DeclProgWF phase25TunedWorld := by
        refine ⟨by decide, ?_⟩
        intro it hit
        simp only [phase25TunedWorld, List.mem_cons, List.not_mem_nil, or_false] at hit
        rcases hit with rfl | rfl | rfl | rfl | rfl | rfl
        · exact ⟨by decide, trivial⟩
        · exact ⟨by decide, trivial⟩
        · exact ⟨by decide, by decide, trivial⟩
        · refine ⟨by decide, ?_, trivial, ?_⟩
          · intro pr hpr; simp at hpr; rcases hpr with rfl; exact ⟨by decide, trivial⟩
          · exact ⟨⟨by unfold declExprWF; decide, trivial⟩, trivial⟩
        · refine ⟨by decide, by decide, ?_⟩
          exact ⟨⟨by decide, by decide, ⟨⟨by decide, by decide, ⟨⟨by decide, by unfold declExprWF; decide⟩, trivial⟩⟩, ⟨⟨⟨by decide, by decide⟩, trivial⟩, trivial⟩⟩⟩, trivial⟩
        · refine ⟨by decide, ?_⟩
          intro e he; simp at he; rcases he with rfl
          refine ⟨by decide, by decide, ?_⟩
          intro p hp; simp at hp; rcases hp with rfl | rfl <;> decide
      have hSrcBase : compileDeclSource (declRenderBytes phase25TunedWorld 0) [] false =
          some { worldName := phase25TunedWorld.name, mode := .fallbackDev, layout := phase25L0,
                 slotMap := phase25Sm0, origCore := orig, core := orig,
                 wasm := compileDevLayoutBytes phase25L0 false orig,
                 wgsl := compileWgslRaw phase25L0 orig, wgslSource := emitWgslText (compileWgslRaw phase25L0 orig) "step_world",
                 tags := buildLowerTags env0 phase25TunedWorld, tunes := extractTuneDecls phase25TunedWorld } := by
        rw [compileDeclSource_declRenderBytes phase25TunedWorld 0 hWf [] false []]
        exact hBase
      exact ⟨⟨_, _, outOpt, hBase, hSrcBase, hStrip, hOpt, rfl, rfl, rfl, rfl, rfl, rfl, hNeq,
        hOptSnd.2.2.2.2.2.1, hOptSnd.2.2.2.2.2.2.1⟩, hNegImp, hNegEmpty, hNegTamp⟩

end WrelaSpec
