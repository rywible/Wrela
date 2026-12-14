/-
  WrelaSpec.DeclGodel — Phase 26 Declarative Browser `SeedBundle` Lowering
  (`lowerBundle`) with Compile-Time `< 2 MB` Budget Verification, AND
  Declarative Proof-Carrying Gödel Machine (`declGodelSwitchCheck` /
  `declGodelSwitch_sound`) validating live mutations on `step`, `cortex`, and
  `tune` nodes while preserving `law` invariants, `MemoryLayout`/`DeclSlotMap`
  ABI compatibility, and Layer-A constitutional supremacy.

  Strictly follows §1.7 Option B naming hygiene (`bundle`, `SeedBundle`,
  `lowerBundle`, `lineage_proof`) and zero-TCB-growth invariants.
-/
import WrelaSpec.DeclPipeline
import WrelaSpec.LandauerGodel

namespace WrelaSpec

/-! ## 1. Declarative Browser `SeedBundle` Lowering (`lowerBundle`) -/

/-- Strict hard cap for a gzipped browser `SeedBundle` (`2 MB = 2,097,152 bytes`). -/
def maxSeedBundleBudgetBytes : Nat := 2 * 1024 * 1024

/-- Mobile Safari safe-mode active RAM cap (`128 MB`). -/
def safariSafeModeRamCapBytes : Nat := 128 * 1024 * 1024

/-- OPFS persistent stream descriptor emitted by `lowerBundle` for `crates/wrela-web`. -/
structure OpfsStreamDesc where
  name : String
  maxBytes : Nat
  persistent : Bool
  deriving Repr, DecidableEq, BEq

/-- Build manifest & OPFS storage descriptor lowered from a declarative `bundle` block. -/
structure BundleManifest where
  bundleName : String
  worldName : String
  budgetBytes : Nat
  bundleBytes : Nat
  growSecs : Nat
  growClock : String
  primerPath : String
  lineageEvery : Nat
  seedUrlFormat : String
  wasmBytes : Nat
  wgslBytes : Nat
  opfsStreams : List OpfsStreamDesc
  safariRamCapBytes : Nat
  deriving Repr, DecidableEq, BEq

/-- Extract all declarative `bundle` blocks from a `DeclProg`. -/
def extractBundleDecls (p : DeclProg) : List BundleDecl :=
  p.items.filterMap fun
    | .bundleDecl d => some d
    | _ => none

/-- Compile-time `SeedBundle` budget check: declared budget must be positive and
    `<= 2 MB`, and the measured gzipped archive size `gzipPayloadBytes` must fit
    within `b.budgetBytes`. -/
def checkBundleBudget (b : BundleDecl) (gzipPayloadBytes : Nat) : Bool :=
  decide (0 < b.budgetBytes) &&
  decide (b.budgetBytes ≤ maxSeedBundleBudgetBytes) &&
  decide (gzipPayloadBytes ≤ b.budgetBytes)

/-- Synthesize OPFS storage stream descriptors from the lowered world layout & tags. -/
def synthesizeOpfsStreams (out : DeclPipelineOutput) : List OpfsStreamDesc :=
  let base : List OpfsStreamDesc :=
    [ { name := "state.bin", maxBytes := out.layout.stateBytes, persistent := true }
    , { name := "table.bin", maxBytes := out.layout.tableBytes, persistent := true }
    , { name := "lineage.ivc", maxBytes := 65536, persistent := true } ]
  if out.tags.cortices.isEmpty then base
  else base ++ [{ name := "cold_slab.bin", maxBytes := 4 * 1024 * 1024, persistent := true }]

/-- **Phase 26 Browser `SeedBundle` Lowering (`lowerBundle`)**:
    Compiles a declarative `.Wrela 2.0` world containing a `bundle` declaration
    through `compileDeclProd` (emitting BOTH certified `AuditWasm` and zero-float
    `AuditWGSL`) AND enforces compile-time gzipped budget verification.
    Returns `none` if no `bundle` block is declared, if `gzipPayloadBytes` exceeds
    the declared `budget` (or `2 MB`), or if compilation fails. -/
def lowerBundle (p : DeclProg) (trace : RewriteTrace) (strictProd : Bool)
    (gzipPayloadBytes : Nat) (hotKernels : List String := []) :
    Option (DeclPipelineOutput × BundleManifest) :=
  match (extractBundleDecls p).head? with
  | none => none
  | some b =>
      if !checkBundleBudget b gzipPayloadBytes then none
      else
        match compileDeclProd p trace strictProd hotKernels with
        | none => none
        | some out =>
            let manifest : BundleManifest :=
              { bundleName := b.name
                worldName := out.worldName
                budgetBytes := b.budgetBytes
                bundleBytes := gzipPayloadBytes
                growSecs := b.growSecs
                growClock := b.growClock
                primerPath := b.primerPath
                lineageEvery := b.lineageEvery
                seedUrlFormat := b.seedUrlFormat
                wasmBytes := (byteList out.wasm).length
                wgslBytes := out.wgslSource.utf8ByteSize
                opfsStreams := synthesizeOpfsStreams out
                safariRamCapBytes := safariSafeModeRamCapBytes }
            some (out, manifest)

/-- Source-byte wrapper for `lowerBundle` (used by `wrela-oracle lower-bundle`). -/
def lowerBundleSource (src : ByteArray) (trace : RewriteTrace) (strictProd : Bool)
    (gzipPayloadBytes : Nat) (hotKernels : List String := []) :
    Option (DeclPipelineOutput × BundleManifest) :=
  match declLex src with
  | none => none
  | some toks =>
      match declParse toks with
      | none => none
      | some (p, _) => lowerBundle p trace strictProd gzipPayloadBytes hotKernels

/-- **Phase 26 Theorem 1 (`lowerBundle_budget_sound`)**:
    Every `SeedBundle` accepted by `lowerBundle` strictly satisfies its declared
    compile-time byte budget (`<= 2 MB`), Safari safe-mode RAM cap (`<= 128 MB`),
    valid memory layout, `AuditWasm` binary audit, and `AuditWGSL` zero-float audit. -/
theorem lowerBundle_budget_sound (p : DeclProg) (trace : RewriteTrace) (strictProd : Bool)
    (gzipPayloadBytes : Nat) (hotKernels : List String)
    (out : DeclPipelineOutput) (manifest : BundleManifest)
    (h : lowerBundle p trace strictProd gzipPayloadBytes hotKernels = some (out, manifest)) :
    manifest.bundleBytes = gzipPayloadBytes ∧
    0 < manifest.budgetBytes ∧
    manifest.bundleBytes ≤ manifest.budgetBytes ∧
    manifest.budgetBytes ≤ maxSeedBundleBudgetBytes ∧
    manifest.safariRamCapBytes ≤ safariSafeModeRamCapBytes ∧
    out.layout.valid = true ∧
    passesBinaryAudit out.wasm = true ∧
    wgslZeroFloatAudit out.wgsl = true ∧
    (strictProd = true → out.mode = .optimized) := by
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
            obtain ⟨hout, hman⟩ := h
            subst hout; subst hman
            unfold checkBundleBudget at hchk
            simp only [Bool.and_eq_true, decide_eq_true_eq] at hchk
            have hSnd := declPipeline_both_targets_sound p trace strictProd hotKernels out0 hc
            refine ⟨rfl, hchk.1.1, hchk.2, hchk.1.2, Nat.le_refl _,
              hSnd.1, hSnd.2.2.2.2.2.1, hSnd.2.2.2.2.2.2.1, ?_⟩
            intro hst; subst hst
            exact compileDeclProd_strict_no_fallback p trace hotKernels out0 hc
      · have hf := Bool.eq_false_iff.mpr hchk
        simp [hf] at h

/-- **Phase 26 Oversized-Bundle Rejection (`lowerBundle_rejects_oversized`)**:
    Whenever the gzipped `SeedBundle` exceeds the declared `bundle` budget (or `2 MB`),
    `lowerBundle` deterministically rejects the build (`= none`). -/
theorem lowerBundle_rejects_oversized (p : DeclProg) (trace : RewriteTrace) (strictProd : Bool)
    (gzipPayloadBytes : Nat) (hotKernels : List String) (b : BundleDecl)
    (hb : (extractBundleDecls p).head? = some b)
    (hover : b.budgetBytes < gzipPayloadBytes ∨ maxSeedBundleBudgetBytes < b.budgetBytes) :
    lowerBundle p trace strictProd gzipPayloadBytes hotKernels = none := by
  unfold lowerBundle
  rw [hb]
  have hfalse : checkBundleBudget b gzipPayloadBytes = false := by
    unfold checkBundleBudget
    rcases hover with h1 | h2
    · have : decide (gzipPayloadBytes ≤ b.budgetBytes) = false :=
        decide_eq_false (Nat.not_le_of_gt h1)
      simp [this]
    · have : decide (b.budgetBytes ≤ maxSeedBundleBudgetBytes) = false :=
        decide_eq_false (Nat.not_le_of_gt h2)
      simp [this]
  simp [hfalse]

/-! ## 2. Declarative Proof-Carrying Gödel Machine (`DeclGodel`) -/

/-- Only `step`, `cortex`, and `tune` declarations may be mutated by a live
    declarative `GodelSwitch`; all `law`, `index`, `pool`, `clock`, `field`,
    `channel`, `entity`, `shape`, `dynamics`, `probe`, `bundle`, and `test`
    declarations form the immutable Layer-A world constitution. -/
def isMutableGodelItem : WorldItem → Bool
  | .stepDecl _ | .cortexDecl _ | .tuneDecl _ => true
  | _ => false

/-- Extract the immutable constitutional items (every non-mutable item, including
    every `lawDecl`, `dynamicsDecl`, `fieldDecl`, `entityDecl`, `indexDecl`, etc.). -/
def constitutionItems (p : DeclProg) : List WorldItem :=
  p.items.filter (fun it => !isMutableGodelItem it)

/-- Extract all declared `law` blocks in declaration order. -/
def extractLawDecls (p : DeclProg) : List LawDecl :=
  p.items.filterMap fun
    | .lawDecl d => some d
    | _ => none

-- Structurally recursive equality on `DeclExpr` (avoids WF-recursion in `deriving BEq`
-- so `decide` reduces `declConstitutionPreserved` cleanly in the kernel).
mutual
def declExprEq : DeclExpr → DeclExpr → Bool
  | .lit n1, .lit n2 => n1 == n2
  | .boolLit b1, .boolLit b2 => b1 == b2
  | .strLit s1, .strLit s2 => s1 == s2
  | .var x1, .var x2 => x1 == x2
  | .vec3Lit x1 y1 z1, .vec3Lit x2 y2 z2 =>
      declExprEq x1 x2 && declExprEq y1 y2 && declExprEq z1 z2
  | .binop o1 l1 r1, .binop o2 l2 r2 =>
      decide (o1 = o2) && declExprEq l1 l2 && declExprEq r1 r2
  | .unop o1 a1, .unop o2 a2 => decide (o1 = o2) && declExprEq a1 a2
  | .call f1 as1, .call f2 as2 => (f1 == f2) && declExprListEq as1 as2
  | .indexGet b1 i1, .indexGet b2 i2 => (b1 == b2) && declExprEq i1 i2
  | .entityField b1 i1 f1, .entityField b2 i2 f2 =>
      (b1 == b2) && (f1 == f2) && declExprEq i1 i2
  | .fieldGet b1 f1, .fieldGet b2 f2 => (f1 == f2) && declExprEq b1 b2
  | .sliceAll b1 f1, .sliceAll b2 f2 => (b1 == b2) && (f1 == f2)
  | .letE n1 v1 b1, .letE n2 v2 b2 => (n1 == n2) && declExprEq v1 v2 && declExprEq b1 b2
  | .ifE c1 t1 e1, .ifE c2 t2 e2 =>
      declExprEq c1 c2 && declExprEq t1 t2 && declExprEq e1 e2
  | .matchE s1 a1, .matchE s2 a2 => declExprEq s1 s2 && declArmsEq a1 a2
  | .repeatE m1 a1 i1 b1, .repeatE m2 a2 i2 b2 =>
      (m1 == m2) && (a1 == a2) && declExprEq i1 i2 && declExprEq b1 b2
  | .foldE iv1 is1 an1 i1 b1, .foldE iv2 is2 an2 i2 b2 =>
      (iv1 == iv2) && (is1 == is2) && (an1 == an2) && declExprEq i1 i2 && declExprEq b1 b2
  | .forExpr iv1 is1 b1, .forExpr iv2 is2 b2 =>
      (iv1 == iv2) && (is1 == is2) && declExprEq b1 b2
  | .soacMap iv1 is1 b1, .soacMap iv2 is2 b2 =>
      (iv1 == iv2) && (is1 == is2) && declExprEq b1 b2
  | .soacReduce o1 i1 s1, .soacReduce o2 i2 s2 =>
      decide (o1 = o2) && declExprEq i1 i2 && declExprEq s1 s2
  | .soacScan o1 i1 s1, .soacScan o2 i2 s2 =>
      decide (o1 = o2) && declExprEq i1 i2 && declExprEq s1 s2
  | .soacScatter o1 d1 i1 s1, .soacScatter o2 d2 i2 s2 =>
      decide (o1 = o2) && (d1 == d2) && declExprEq i1 i2 && declExprEq s1 s2
  | _, _ => false

def declExprListEq : List DeclExpr → List DeclExpr → Bool
  | [], [] => true
  | a :: as, b :: bs => declExprEq a b && declExprListEq as bs
  | _, _ => false

def declArmsEq : List (DeclPat × DeclExpr) → List (DeclPat × DeclExpr) → Bool
  | [], [] => true
  | (p1, e1) :: as, (p2, e2) :: bs => decide (p1 = p2) && declExprEq e1 e2 && declArmsEq as bs
  | _, _ => false
end

mutual
def dynStmtEq : DynStmt → DynStmt → Bool
  | .letS n1 v1, .letS n2 v2 => (n1 == n2) && declExprEq v1 v2
  | .shear t1 o1 r1, .shear t2 o2 r2 => decide (t1 = t2) && decide (o1 = o2) && declExprEq r1 r2
  | .flux f1 u1 v1 a1, .flux f2 u2 v2 a2 =>
      (f1 == f2) && (u1 == u2) && (v1 == v2) && declExprEq a1 a2
  | .forEach i1 d1 b1, .forEach i2 d2 b2 => (i1 == i2) && (d1 == d2) && dynStmtListEq b1 b2
  | .forEdge u1 v1 d1 b1, .forEdge u2 v2 d2 b2 =>
      (u1 == u2) && (v1 == v2) && (d1 == d2) && dynStmtListEq b1 b2
  | .spawn p1 i1, .spawn p2 i2 => (p1 == p2) && declExprEq i1 i2
  | .retire p1 i1, .retire p2 i2 => (p1 == p2) && (i1 == i2)
  | .pushChan c1 v1, .pushChan c2 v2 => (c1 == c2) && declExprEq v1 v2
  | .popChan b1 c1, .popChan b2 c2 => (b1 == b2) && (c1 == c2)
  | _, _ => false

def dynStmtListEq : List DynStmt → List DynStmt → Bool
  | [], [] => true
  | a :: as, b :: bs => dynStmtEq a b && dynStmtListEq as bs
  | _, _ => false
end

def worldItemEq : WorldItem → WorldItem → Bool
  | .typeDecl a, .typeDecl b => decide (a = b)
  | .indexDecl a, .indexDecl b => decide (a = b)
  | .poolDecl a, .poolDecl b => decide (a = b)
  | .clockDecl a, .clockDecl b => decide (a = b)
  | .fieldDecl a, .fieldDecl b => decide (a = b)
  | .channelDecl a, .channelDecl b => decide (a = b)
  | .entityDecl a, .entityDecl b => decide (a = b)
  | .shapeDecl a, .shapeDecl b => decide (a = b)
  | .cortexDecl a, .cortexDecl b => decide (a = b)
  | .stepDecl a, .stepDecl b =>
      (a.name == b.name) && decide (a.params = b.params) && decide (a.retTy = b.retTy) && declExprEq a.body b.body
  | .dynamicsDecl a, .dynamicsDecl b =>
      (a.name == b.name) && (a.clk == b.clk) && (a.locality == b.locality) &&
      decide (a.rewind = b.rewind) && dynStmtListEq a.body b.body
  | .lawDecl a, .lawDecl b =>
      (a.name == b.name) && decide (a.clk = b.clk) && declExprEq a.expr b.expr
  | .probeDecl a, .probeDecl b =>
      (a.name == b.name) && decide (a.clk = b.clk) && declExprEq a.expr b.expr
  | .tuneDecl a, .tuneDecl b => decide (a = b)
  | .bundleDecl a, .bundleDecl b => decide (a = b)
  | .testDecl a, .testDecl b =>
      (a.name == b.name) && (a.seeds == b.seeds) && (a.ticks == b.ticks) &&
      declExprListEq a.assertions b.assertions
  | _, _ => false

def worldItemListEq : List WorldItem → List WorldItem → Bool
  | [], [] => true
  | a :: as, b :: bs => worldItemEq a b && worldItemListEq as bs
  | _, _ => false

-- Exact soundness of the structurally recursive AST equality checkers:
-- `worldItemListEq a b = true → a = b` (so `declConstitutionPreserved` entails
-- exact propositional equality of all constitutional items and every `lawDecl`!).
mutual
theorem declExprEq_sound (a b : DeclExpr) (h : declExprEq a b = true) : a = b := by
  cases a <;> cases b <;> simp only [declExprEq, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  all_goals try exact False.elim (Bool.false_ne_true h)
  · rw [h]
  · rw [h]
  · rw [h]
  · rw [h]
  · rw [declExprEq_sound _ _ h.1.1, declExprEq_sound _ _ h.1.2, declExprEq_sound _ _ h.2]
  · rw [h.1.1, declExprEq_sound _ _ h.1.2, declExprEq_sound _ _ h.2]
  · rw [h.1, declExprEq_sound _ _ h.2]
  · rw [h.1, declExprListEq_sound _ _ h.2]
  · rw [h.1, declExprEq_sound _ _ h.2]
  · rw [h.1.1, h.1.2, declExprEq_sound _ _ h.2]
  · rw [h.1, declExprEq_sound _ _ h.2]
  · rw [h.1, h.2]
  · rw [h.1.1, declExprEq_sound _ _ h.1.2, declExprEq_sound _ _ h.2]
  · rw [declExprEq_sound _ _ h.1.1, declExprEq_sound _ _ h.1.2, declExprEq_sound _ _ h.2]
  · rw [declExprEq_sound _ _ h.1, declArmsEq_sound _ _ h.2]
  · rw [h.1.1.1, h.1.1.2, declExprEq_sound _ _ h.1.2, declExprEq_sound _ _ h.2]
  · rw [h.1.1.1.1, h.1.1.1.2, h.1.1.2, declExprEq_sound _ _ h.1.2, declExprEq_sound _ _ h.2]
  · rw [h.1.1, h.1.2, declExprEq_sound _ _ h.2]
  · rw [h.1.1, h.1.2, declExprEq_sound _ _ h.2]
  · rw [h.1.1, declExprEq_sound _ _ h.1.2, declExprEq_sound _ _ h.2]
  · rw [h.1.1, declExprEq_sound _ _ h.1.2, declExprEq_sound _ _ h.2]
  · rw [h.1.1.1, h.1.1.2, declExprEq_sound _ _ h.1.2, declExprEq_sound _ _ h.2]

theorem declExprListEq_sound : ∀ (as bs : List DeclExpr), declExprListEq as bs = true → as = bs
  | [], [], _ => rfl
  | a :: as, b :: bs, h => by
      simp only [declExprListEq, Bool.and_eq_true] at h
      rw [declExprEq_sound a b h.1, declExprListEq_sound as bs h.2]
  | [], _ :: _, h | _ :: _, [], h => by cases h

theorem declArmsEq_sound : ∀ (as bs : List (DeclPat × DeclExpr)), declArmsEq as bs = true → as = bs
  | [], [], _ => rfl
  | (p1, e1) :: as, (p2, e2) :: bs, h => by
      simp only [declArmsEq, Bool.and_eq_true, decide_eq_true_eq] at h
      rw [h.1.1, declExprEq_sound e1 e2 h.1.2, declArmsEq_sound as bs h.2]
  | [], _ :: _, h | _ :: _, [], h => by cases h
end

mutual
theorem dynStmtEq_sound (a b : DynStmt) (h : dynStmtEq a b = true) : a = b := by
  cases a <;> cases b <;> simp only [dynStmtEq, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  all_goals try exact False.elim (Bool.false_ne_true h)
  · rw [h.1, declExprEq_sound _ _ h.2]
  · rw [h.1.1, h.1.2, declExprEq_sound _ _ h.2]
  · rw [h.1.1.1, h.1.1.2, h.1.2, declExprEq_sound _ _ h.2]
  · rw [h.1.1, h.1.2, dynStmtListEq_sound _ _ h.2]
  · rw [h.1.1.1, h.1.1.2, h.1.2, dynStmtListEq_sound _ _ h.2]
  · rw [h.1, declExprEq_sound _ _ h.2]
  · rw [h.1, h.2]
  · rw [h.1, declExprEq_sound _ _ h.2]
  · rw [h.1, h.2]

theorem dynStmtListEq_sound : ∀ (as bs : List DynStmt), dynStmtListEq as bs = true → as = bs
  | [], [], _ => rfl
  | a :: as, b :: bs, h => by
      simp only [dynStmtListEq, Bool.and_eq_true] at h
      rw [dynStmtEq_sound a b h.1, dynStmtListEq_sound as bs h.2]
  | [], _ :: _, h | _ :: _, [], h => by cases h
end

theorem worldItemEq_sound (a b : WorldItem) (h : worldItemEq a b = true) : a = b := by
  cases a <;> cases b <;> simp only [worldItemEq, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  all_goals try exact False.elim (Bool.false_ne_true h)
  · rw [h]
  · rw [h]
  · rw [h]
  · rw [h]
  · rw [h]
  · rw [h]
  · rw [h]
  · rw [h]
  · rw [h]
  · rename_i s1 s2; cases s1; cases s2; dsimp only at h
    rw [h.1.1.1, h.1.1.2, h.1.2, declExprEq_sound _ _ h.2]
  · rename_i d1 d2; cases d1; cases d2; dsimp only at h
    rw [h.1.1.1.1, h.1.1.1.2, h.1.1.2, h.1.2, dynStmtListEq_sound _ _ h.2]
  · rename_i l1 l2; cases l1; cases l2; dsimp only at h
    rw [h.1.1, h.1.2, declExprEq_sound _ _ h.2]
  · rename_i p1 p2; cases p1; cases p2; dsimp only at h
    rw [h.1.1, h.1.2, declExprEq_sound _ _ h.2]
  · rw [h]
  · rw [h]
  · rename_i t1 t2; cases t1; cases t2; dsimp only at h
    rw [h.1.1.1, h.1.1.2, h.1.2, declExprListEq_sound _ _ h.2]

theorem worldItemListEq_sound : ∀ (as bs : List WorldItem), worldItemListEq as bs = true → as = bs
  | [], [], _ => rfl
  | a :: as, b :: bs, h => by
      simp only [worldItemListEq, Bool.and_eq_true] at h
      rw [worldItemEq_sound a b h.1, worldItemListEq_sound as bs h.2]
  | [], _ :: _, h | _ :: _, [], h => by cases h

-- Structurally recursive equality on `CoreExpr`/`CoreStmt`/`CoreFn` with exact
-- propositional soundness (`coreFnEq a b = true → a = b`) so `declGodelSwitchCheck`
-- enforces exact `CoreFn` immutability for Layer-A guards and all transitive `law` callees.
mutual
def coreExprEq : CoreExpr → CoreExpr → Bool
  | .lit t1 v1, .lit t2 v2 => decide (t1 = t2) && (v1 == v2)
  | .var x1, .var x2 => x1 == x2
  | .binop t1 o1 a1 b1, .binop t2 o2 a2 b2 =>
      decide (t1 = t2) && decide (o1 = o2) && coreExprEq a1 a2 && coreExprEq b1 b2
  | .unop t1 o1 a1, .unop t2 o2 a2 =>
      decide (t1 = t2) && decide (o1 = o2) && coreExprEq a1 a2
  | .loadE s1 i1 t1, .loadE s2 i2 t2 =>
      decide (s1 = s2) && decide (t1 = t2) && coreExprEq i1 i2
  | .sizeOfE t1, .sizeOfE t2 => decide (t1 = t2)
  | .alignOfE t1, .alignOfE t2 => decide (t1 = t2)
  | .offsetOfE fs1 i1, .offsetOfE fs2 i2 => decide (fs1 = fs2) && (i1 == i2)
  | .laneE o1 a1 b1, .laneE o2 a2 b2 =>
      decide (o1 = o2) && coreExprEq a1 a2 && coreExprEq b1 b2
  | .castE t1 a1, .castE t2 a2 => decide (t1 = t2) && coreExprEq a1 a2
  | .enumMk t1 g1 p1, .enumMk t2 g2 p2 =>
      decide (t1 = t2) && (g1 == g2) && coreExprEq p1 p2
  | .structMk t1 fs1, .structMk t2 fs2 => decide (t1 = t2) && coreExprListEq fs1 fs2
  | _, _ => false

def coreExprListEq : ExprList → ExprList → Bool
  | .nil, .nil => true
  | .cons a as, .cons b bs => coreExprEq a b && coreExprListEq as bs
  | _, _ => false
end

mutual
def coreStmtEq : CoreStmt → CoreStmt → Bool
  | .skip, .skip => true
  | .seq a1 b1, .seq a2 b2 => coreStmtEq a1 a2 && coreStmtEq b1 b2
  | .assign n1 e1, .assign n2 e2 => (n1 == n2) && coreExprEq e1 e2
  | .store s1 i1 t1 e1, .store s2 i2 t2 e2 =>
      decide (s1 = s2) && decide (t1 = t2) && coreExprEq i1 i2 && coreExprEq e1 e2
  | .callStmt f1 as1 r1, .callStmt f2 as2 r2 =>
      (f1 == f2) && (r1 == r2) && coreExprListEq as1 as2
  | .assignComptime n1 f1 as1, .assignComptime n2 f2 as2 =>
      (n1 == n2) && (f1 == f2) && coreExprListEq as1 as2
  | .comptimeFor v1 l1 h1 b1, .comptimeFor v2 l2 h2 b2 =>
      (v1 == v2) && (l1 == l2) && (h1 == h2) && coreStmtEq b1 b2
  | .bakeLut o1 vs1, .bakeLut o2 vs2 => (o1 == o2) && coreExprListEq vs1 vs2
  | .ifStmt c1 t1 e1, .ifStmt c2 t2 e2 =>
      coreExprEq c1 c2 && coreStmtEq t1 t2 && coreStmtEq e1 e2
  | .whileStmt c1 b1, .whileStmt c2 b2 => coreExprEq c1 c2 && coreStmtEq b1 b2
  | .matchStmt s1 as1 d1, .matchStmt s2 as2 d2 =>
      coreExprEq s1 s2 && coreArmListEq as1 as2 && coreStmtEq d1 d2
  | .breakStmt, .breakStmt => true
  | .catchBreak b1 o1, .catchBreak b2 o2 => coreStmtEq b1 b2 && coreStmtEq o1 o2
  | .returnStmt e1, .returnStmt e2 => coreExprEq e1 e2
  | _, _ => false

def coreArmListEq : ArmList → ArmList → Bool
  | .nil, .nil => true
  | .cons t1 b1 r1, .cons t2 b2 r2 => (t1 == t2) && coreStmtEq b1 b2 && coreArmListEq r1 r2
  | _, _ => false
end

def coreFnEq (a b : CoreFn) : Bool :=
  (a.name == b.name) && decide (a.kind = b.kind) && (a.isComptime == b.isComptime) &&
  decide (a.params = b.params) && decide (a.locals = b.locals) &&
  decide (a.slices = b.slices) && coreStmtEq a.body b.body && decide (a.retTy = b.retTy)

def optCoreFnEq : Option CoreFn → Option CoreFn → Bool
  | none, none => true
  | some a, some b => coreFnEq a b
  | _, _ => false

mutual
theorem coreExprEq_sound (a b : CoreExpr) (h : coreExprEq a b = true) : a = b := by
  cases a <;> cases b <;> simp only [coreExprEq, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  all_goals try exact False.elim (Bool.false_ne_true h)
  · rw [h.1, h.2]
  · rw [h]
  · rw [h.1.1.1, h.1.1.2, coreExprEq_sound _ _ h.1.2, coreExprEq_sound _ _ h.2]
  · rw [h.1.1, h.1.2, coreExprEq_sound _ _ h.2]
  · rw [h.1.1, h.1.2, coreExprEq_sound _ _ h.2]
  · rw [h]
  · rw [h]
  · rw [h.1, h.2]
  · rw [h.1.1, coreExprEq_sound _ _ h.1.2, coreExprEq_sound _ _ h.2]
  · rw [h.1, coreExprEq_sound _ _ h.2]
  · rw [h.1.1, h.1.2, coreExprEq_sound _ _ h.2]
  · rw [h.1, coreExprListEq_sound _ _ h.2]

theorem coreExprListEq_sound : ∀ (as bs : ExprList), coreExprListEq as bs = true → as = bs
  | .nil, .nil, _ => rfl
  | .cons a as, .cons b bs, h => by
      simp only [coreExprListEq, Bool.and_eq_true] at h
      rw [coreExprEq_sound a b h.1, coreExprListEq_sound as bs h.2]
  | .nil, .cons _ _, h | .cons _ _, .nil, h => by cases h
end

mutual
theorem coreStmtEq_sound (a b : CoreStmt) (h : coreStmtEq a b = true) : a = b := by
  cases a <;> cases b <;> simp only [coreStmtEq, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  all_goals try exact False.elim (Bool.false_ne_true h)
  · rfl
  · rw [coreStmtEq_sound _ _ h.1, coreStmtEq_sound _ _ h.2]
  · rw [h.1, coreExprEq_sound _ _ h.2]
  · rw [h.1.1.1, h.1.1.2, coreExprEq_sound _ _ h.1.2, coreExprEq_sound _ _ h.2]
  · rw [h.1.1, h.1.2, coreExprListEq_sound _ _ h.2]
  · rw [h.1.1, h.1.2, coreExprListEq_sound _ _ h.2]
  · rw [h.1.1.1, h.1.1.2, h.1.2, coreStmtEq_sound _ _ h.2]
  · rw [h.1, coreExprListEq_sound _ _ h.2]
  · rw [coreExprEq_sound _ _ h.1.1, coreStmtEq_sound _ _ h.1.2, coreStmtEq_sound _ _ h.2]
  · rw [coreExprEq_sound _ _ h.1, coreStmtEq_sound _ _ h.2]
  · rw [coreExprEq_sound _ _ h.1.1, coreArmListEq_sound _ _ h.1.2, coreStmtEq_sound _ _ h.2]
  · rfl
  · rw [coreStmtEq_sound _ _ h.1, coreStmtEq_sound _ _ h.2]
  · rw [coreExprEq_sound _ _ h]

theorem coreArmListEq_sound : ∀ (as bs : ArmList), coreArmListEq as bs = true → as = bs
  | .nil, .nil, _ => rfl
  | .cons t1 b1 r1, .cons t2 b2 r2, h => by
      simp only [coreArmListEq, Bool.and_eq_true, beq_iff_eq] at h
      rw [h.1.1, coreStmtEq_sound b1 b2 h.1.2, coreArmListEq_sound r1 r2 h.2]
  | .nil, .cons _ _ _, h | .cons _ _ _, .nil, h => by cases h
end

theorem coreFnEq_sound (a b : CoreFn) (h : coreFnEq a b = true) : a = b := by
  cases a; cases b
  unfold coreFnEq at h; dsimp only at h
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  rw [h.1.1.1.1.1.1.1, h.1.1.1.1.1.1.2, h.1.1.1.1.1.2, h.1.1.1.1.2, h.1.1.1.2, h.1.1.2,
      coreStmtEq_sound _ _ h.1.2, h.2]

theorem optCoreFnEq_sound (a b : Option CoreFn) (h : optCoreFnEq a b = true) : a = b := by
  cases a <;> cases b
  · rfl
  · cases h
  · cases h
  · exact congrArg some (coreFnEq_sound _ _ h)

-- Transitive call-graph closure of `step` helpers referenced by `law` blocks
-- and Layer-A constitutional guard functions (`floorGuardFn`, `energyConservedFn`).
mutual
def collectDeclExprCalls : DeclExpr → List String
  | .lit _ | .boolLit _ | .strLit _ | .var _ | .sliceAll _ _ => []
  | .vec3Lit x y z => collectDeclExprCalls x ++ collectDeclExprCalls y ++ collectDeclExprCalls z
  | .binop _ l r => collectDeclExprCalls l ++ collectDeclExprCalls r
  | .unop _ a => collectDeclExprCalls a
  | .call fn args => fn :: collectDeclExprListCalls args
  | .indexGet _ i => collectDeclExprCalls i
  | .entityField _ i _ => collectDeclExprCalls i
  | .fieldGet b _ => collectDeclExprCalls b
  | .letE _ v b => collectDeclExprCalls v ++ collectDeclExprCalls b
  | .ifE c t e => collectDeclExprCalls c ++ collectDeclExprCalls t ++ collectDeclExprCalls e
  | .matchE s arms => collectDeclExprCalls s ++ collectDeclArmsCalls arms
  | .repeatE _ _ i b => collectDeclExprCalls i ++ collectDeclExprCalls b
  | .foldE _ _ _ i b => collectDeclExprCalls i ++ collectDeclExprCalls b
  | .forExpr _ _ b => collectDeclExprCalls b
  | .soacMap _ _ b => collectDeclExprCalls b
  | .soacReduce _ i s => collectDeclExprCalls i ++ collectDeclExprCalls s
  | .soacScan _ i s => collectDeclExprCalls i ++ collectDeclExprCalls s
  | .soacScatter _ _ i s => collectDeclExprCalls i ++ collectDeclExprCalls s

def collectDeclExprListCalls : List DeclExpr → List String
  | [] => []
  | e :: es => collectDeclExprCalls e ++ collectDeclExprListCalls es

def collectDeclArmsCalls : List (DeclPat × DeclExpr) → List String
  | [] => []
  | (_, e) :: as => collectDeclExprCalls e ++ collectDeclArmsCalls as
end

def stripStepPrefix (fnName : String) : String :=
  match fnName.toList with
  | 's' :: 't' :: 'e' :: 'p' :: '_' :: rest => String.ofList rest
  | _ => fnName

def lookupStepDecl (p : DeclProg) (name : String) : Option StepDecl :=
  p.items.findSome? fun
    | .stepDecl d => if d.name == name then some d else none
    | _ => none

def optStepDeclEq : Option StepDecl → Option StepDecl → Bool
  | none, none => true
  | some a, some b => worldItemEq (.stepDecl a) (.stepDecl b)
  | _, _ => false

theorem optStepDeclEq_sound (a b : Option StepDecl) (h : optStepDeclEq a b = true) : a = b := by
  cases a <;> cases b
  · rfl
  · cases h
  · cases h
  · simp only [optStepDeclEq] at h
    have hw := worldItemEq_sound _ _ h
    injection hw with hEq
    exact congrArg some hEq

def dedupStepNames : List String → List String
  | [] => []
  | s :: rest =>
      let r := dedupStepNames rest
      if r.contains s then r else s :: r

/-- Initial seed `step` names referenced directly by any `law` or Layer-A guard. -/
def lawAndGuardSeedSteps (p : DeclProg) (c : LayerAConstraint) : List String :=
  let lawCalls := (extractLawDecls p).flatMap (fun ld => collectDeclExprCalls ld.expr)
  let fgSeeds :=
    if c.floorGuardFn == "" then []
    else [c.floorGuardFn, stripStepPrefix c.floorGuardFn]
  let egSeeds :=
    if c.energyConservedFn == "" then []
    else [c.energyConservedFn, stripStepPrefix c.energyConservedFn]
  dedupStepNames (lawCalls ++ fgSeeds ++ egSeeds)

/-- Bounded-fuel transitive closure of all `step` helpers reachable from `seeds` in `p`. -/
def stepCallClosureAux (p : DeclProg) : Nat → List String → List String
  | 0, acc => acc
  | fuel + 1, acc =>
      let nextCalls := acc.flatMap fun nm =>
        match lookupStepDecl p nm with
        | some d => collectDeclExprCalls d.body
        | none => []
      let expanded := dedupStepNames (acc ++ nextCalls)
      if expanded.length == acc.length then acc
      else stepCallClosureAux p fuel expanded

/-- Complete transitive set of immutable `step` helpers reachable from every `law`
    and Layer-A guard (`c.floorGuardFn`, `c.energyConservedFn`). -/
def protectedStepClosure (p : DeclProg) (c : LayerAConstraint) : List String :=
  stepCallClosureAux p (p.items.length + 1) (lawAndGuardSeedSteps p c)

/-- Source-level check that every `step` in `protectedStepClosure pCur c` has an
    identical `StepDecl` between `pCur` and `pCand` (fast early gate before lowering). -/
def protectedStepDeclsPreserved (pCur pCand : DeclProg) (c : LayerAConstraint) : Bool :=
  (protectedStepClosure pCur c).all fun s =>
    optStepDeclEq (lookupStepDecl pCur s) (lookupStepDecl pCand s)

/-- Every `step` in `protectedStepClosure pCur c` must have an identical `StepDecl`
    in `pCand` AND identical lowered `CoreFn` (`step_<name>`) between `curOut.core`
    and `candOut.core`. -/
def protectedStepsPreserved (pCur pCand : DeclProg) (curCore candCore : CoreProg)
    (c : LayerAConstraint) : Bool :=
  (protectedStepClosure pCur c).all fun s =>
    optStepDeclEq (lookupStepDecl pCur s) (lookupStepDecl pCand s) &&
    optCoreFnEq (lookupFn curCore ("step_" ++ s)) (lookupFn candCore ("step_" ++ s))

/-- Layer-A constitutional guard functions (`floorGuardFn`, `energyConservedFn`,
    when non-empty) must be strictly identical (`CoreFn`-equal) between `curCore`
    and `candCore`, closing source-level guard-weakening bypasses! -/
def layerAGuardsIdentical (curCore candCore : CoreProg) (c : LayerAConstraint) : Bool :=
  (if c.floorGuardFn == "" then true
   else optCoreFnEq (lookupFn curCore c.floorGuardFn) (lookupFn candCore c.floorGuardFn)) &&
  (if c.energyConservedFn == "" then true
   else optCoreFnEq (lookupFn curCore c.energyConservedFn) (lookupFn candCore c.energyConservedFn))

/-- Decidable check that `pCand` preserves the world name and EVERY constitutional
    declaration (including every `law`) of `pCur`. -/
def declConstitutionPreserved (pCur pCand : DeclProg) : Bool :=
  (pCur.name == pCand.name) && worldItemListEq (constitutionItems pCur) (constitutionItems pCand)

/-- Structured live declarative self-modification operations restricted exclusively
    to `step`, `cortex`, and `tune` nodes. -/
inductive DeclMutation where
  | replaceStep (d : StepDecl)
  | replaceCortex (d : CortexDecl)
  | replaceTunes (ts : List TuneDecl)
  deriving Repr, BEq

/-- Apply one structured mutation on `step`, `cortex`, or `tune` nodes. -/
def applyDeclMutation (p : DeclProg) : DeclMutation → DeclProg
  | .replaceStep d =>
      { p with
        items := p.items.map fun it =>
          match it with
          | .stepDecl cur => if cur.name == d.name then .stepDecl d else it
          | _ => it }
  | .replaceCortex d =>
      { p with
        items := p.items.map fun it =>
          match it with
          | .cortexDecl cur => if cur.name == d.name then .cortexDecl d else it
          | _ => it }
  | .replaceTunes ts => replaceTuneItems p ts

/-- Apply a list of structured live declarative mutations in sequence. -/
def applyDeclMutations (p : DeclProg) (ms : List DeclMutation) : DeclProg :=
  ms.foldl applyDeclMutation p

private theorem filter_nonMutable_map_preserve (f : WorldItem → WorldItem)
    (hmut : ∀ x, isMutableGodelItem x = true → isMutableGodelItem (f x) = true)
    (hconst : ∀ x, isMutableGodelItem x = false → f x = x) :
    ∀ (xs : List WorldItem),
      (xs.map f).filter (fun it => !isMutableGodelItem it) =
      xs.filter (fun it => !isMutableGodelItem it)
  | [] => rfl
  | x :: xs => by
      simp only [List.map_cons, List.filter_cons]
      cases hx : isMutableGodelItem x with
      | true =>
          have hf := hmut x hx
          simp only [hf, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
          exact filter_nonMutable_map_preserve f hmut hconst xs
      | false =>
          have hf := hconst x hx
          simp only [hf, hx, Bool.not_false, ↓reduceIte]
          exact congrArg (x :: ·) (filter_nonMutable_map_preserve f hmut hconst xs)

private theorem filter_nonMutable_map_step (d : StepDecl) (xs : List WorldItem) :
    (xs.map fun it => match it with | .stepDecl cur => if cur.name == d.name then .stepDecl d else it | _ => it).filter
      (fun it => !isMutableGodelItem it) =
    xs.filter (fun it => !isMutableGodelItem it) :=
  filter_nonMutable_map_preserve _
    (fun x hx => by
      cases x with
      | stepDecl cur => dsimp only; split <;> rfl
      | cortexDecl _ | tuneDecl _ => exact hx
      | _ => cases hx)
    (fun x hx => by
      cases x with
      | stepDecl _ | cortexDecl _ | tuneDecl _ => cases hx
      | _ => rfl)
    xs

private theorem filter_nonMutable_map_cortex (d : CortexDecl) (xs : List WorldItem) :
    (xs.map fun it => match it with | .cortexDecl cur => if cur.name == d.name then .cortexDecl d else it | _ => it).filter
      (fun it => !isMutableGodelItem it) =
    xs.filter (fun it => !isMutableGodelItem it) :=
  filter_nonMutable_map_preserve _
    (fun x hx => by
      cases x with
      | cortexDecl cur => dsimp only; split <;> rfl
      | stepDecl _ | tuneDecl _ => exact hx
      | _ => cases hx)
    (fun x hx => by
      cases x with
      | stepDecl _ | cortexDecl _ | tuneDecl _ => cases hx
      | _ => rfl)
    xs

private theorem filter_nonMutable_replaceTunes (xs : List WorldItem) (ts : List TuneDecl) :
    (tuneFiltered xs ++ ts.map WorldItem.tuneDecl).filter
      (fun it => !isMutableGodelItem it) =
    xs.filter (fun it => !isMutableGodelItem it) := by
  rw [List.filter_append]
  have hts : (ts.map WorldItem.tuneDecl).filter (fun it => !isMutableGodelItem it) = [] := by
    induction ts with
    | nil => rfl
    | cons t rest ih =>
        rw [List.map_cons, List.filter_cons]
        have hmt : (!isMutableGodelItem (WorldItem.tuneDecl t)) = false := rfl
        rw [hmt]; exact ih
  rw [hts, List.append_nil]
  unfold tuneFiltered
  rw [List.filter_filter]
  exact List.filter_congr (fun a _ => by cases a <;> rfl)

private theorem extractLawDecls_of_constitution (xs : List WorldItem) :
    xs.filterMap (fun | .lawDecl d => some d | _ => none) =
    (xs.filter (fun it => !isMutableGodelItem it)).filterMap (fun | .lawDecl d => some d | _ => none) := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
      cases x <;> simp [isMutableGodelItem, ih]

/-- Any single `DeclMutation` leaves the world name, EVERY constitutional item,
    and EVERY `law` declaration strictly identical (exact propositional equality!). -/
theorem applyDeclMutation_preserves_constitution (p : DeclProg) (m : DeclMutation) :
    (applyDeclMutation p m).name = p.name ∧
    constitutionItems (applyDeclMutation p m) = constitutionItems p ∧
    extractLawDecls (applyDeclMutation p m) = extractLawDecls p := by
  have hConst : (applyDeclMutation p m).name = p.name ∧
      constitutionItems (applyDeclMutation p m) = constitutionItems p := by
    cases m with
    | replaceStep d =>
        exact ⟨rfl, filter_nonMutable_map_step d p.items⟩
    | replaceCortex d =>
        exact ⟨rfl, filter_nonMutable_map_cortex d p.items⟩
    | replaceTunes ts =>
        exact ⟨rfl, filter_nonMutable_replaceTunes p.items ts⟩
  refine ⟨hConst.1, hConst.2, ?_⟩
  unfold extractLawDecls
  rw [extractLawDecls_of_constitution (applyDeclMutation p m).items,
      extractLawDecls_of_constitution p.items]
  exact congrArg (List.filterMap _) hConst.2

/-- **Phase 26 Theorem 2 (`declGodelMutations_preserve_laws`)**:
    Any sequence of live declarative `step`/`cortex`/`tune` mutations leaves the
    world's entire Layer-A constitution and EVERY `law` declaration untouched. -/
theorem declGodelMutations_preserve_laws (p : DeclProg) (ms : List DeclMutation) :
    (applyDeclMutations p ms).name = p.name ∧
    constitutionItems (applyDeclMutations p ms) = constitutionItems p ∧
    extractLawDecls (applyDeclMutations p ms) = extractLawDecls p := by
  induction ms generalizing p with
  | nil => exact ⟨rfl, rfl, rfl⟩
  | cons m rest ih =>
      simp only [applyDeclMutations, List.foldl_cons]
      have h1 := applyDeclMutation_preserves_constitution p m
      have h2 := ih (applyDeclMutation p m)
      exact ⟨h2.1.trans h1.1, h2.2.1.trans h1.2.1, h2.2.2.trans h1.2.2⟩

/-- Certified output of a live declarative `GodelSwitch` self-modification. -/
structure DeclGodelOutput where
  curOut : DeclPipelineOutput
  candOut : DeclPipelineOutput
  layoutPreserved : Bool
  lawsPreserved : Bool
  tuneOnlyMutation : Bool

/-- **Executable Declarative Gödel Machine Gate (`declGodelSwitchCheck`)**:
    Validates a candidate self-modified declarative world `pCand` (plus optional
    certified RVSDG `trace`, `strictProd`, and `LayerAConstraint` `c`) against the
    currently running declarative world `pCur`:
    1. Constitutional & `law` preservation (`declConstitutionPreserved pCur pCand = true`),
    2. Both `pCur` and `pCand` compile cleanly via `compileDeclProd`,
    3. Exact `MemoryLayout` AND `DeclSlotMap` preservation (`candOut.layout == curOut.layout`
       and `candOut.slotMap == curOut.slotMap`) so live linear memory can be hot-swapped
       in place without corrupting any field/entity/pool/channel/cortex address,
    4. Layer-A constitutional invariants hold on `candOut.core` (`checkLayerAInvariants`),
       AND `c.floorGuardFn` / `c.energyConservedFn` (when non-empty) are strictly `CoreFn`-identical
       between `curOut.core` and `candOut.core` (closing source-level guard-weakening bypasses!),
    5. Every `step` in the transitive call closure of all `law` blocks and Layer-A guards
       (`protectedStepClosure pCur c`) has an identical `StepDecl` in `pCur`/`pCand`, identical
       lowered `CoreFn` (`step_<s>`) in `curOut.core`/`candOut.core`, and is untouched by `trace`,
    6. No rewrite step in `trace` mutates any `law_*` function, `c.floorGuardFn`, or
       `c.energyConservedFn`. -/
def declGodelSwitchCheck (pCur pCand : DeclProg) (trace : RewriteTrace) (strictProd : Bool)
    (c : LayerAConstraint) (hotKernels : List String := []) : Option DeclGodelOutput :=
  if !(declConstitutionPreserved pCur pCand && protectedStepDeclsPreserved pCur pCand c) then none
  else
    match compileDeclProd pCur [] false [],
          compileDeclProd pCand trace strictProd hotKernels with
    | some curOut, some candOut =>
        let layoutOk := (candOut.layout == curOut.layout) && (candOut.slotMap == curOut.slotMap)
        let layerAOk := checkLayerAInvariants candOut.core c
        let guardsIdentOk := layerAGuardsIdentical curOut.core candOut.core c
        let protStepsOk := protectedStepsPreserved pCur pCand curOut.core candOut.core c
        let lawsProtected :=
          candOut.tags.laws.all (fun ln => traceProtectsFn candOut.origCore trace ("law_" ++ ln))
        let protTraceOk :=
          (protectedStepClosure pCur c).all (fun s => traceProtectsFn candOut.origCore trace ("step_" ++ s))
        let guardsProtected :=
          traceProtectsFn candOut.origCore trace c.floorGuardFn &&
          traceProtectsFn candOut.origCore trace c.energyConservedFn
        if layoutOk && layerAOk && guardsIdentOk && protStepsOk &&
           lawsProtected && protTraceOk && guardsProtected then
          some { curOut := curOut
                 candOut := candOut
                 layoutPreserved := true
                 lawsPreserved := true
                 tuneOnlyMutation := (pCur.name == pCand.name) && worldItemListEq (stripTuneItems pCur).items (stripTuneItems pCand).items }
        else none
    | _, _ => none

/-- Structured-mutation entry point: apply `ms` (only `step`/`cortex`/`tune`) and
    verify via `declGodelSwitchCheck`. -/
def declGodelApplyMutations (pCur : DeclProg) (ms : List DeclMutation)
    (trace : RewriteTrace) (strictProd : Bool) (c : LayerAConstraint)
    (hotKernels : List String := []) : Option DeclGodelOutput :=
  declGodelSwitchCheck pCur (applyDeclMutations pCur ms) trace strictProd c hotKernels

/-- Source-byte wrapper for `wrela-oracle decl-godel-check`. -/
def declGodelSwitchSource (curSrc candSrc : ByteArray) (trace : RewriteTrace) (strictProd : Bool)
    (c : LayerAConstraint) (hotKernels : List String := []) : Option DeclGodelOutput :=
  match declLex curSrc, declLex candSrc with
  | some tCur, some tCand =>
      match declParse tCur, declParse tCand with
      | some (pCur, _), some (pCand, _) =>
          declGodelSwitchCheck pCur pCand trace strictProd c hotKernels
      | _, _ => none
  | _, _ => none

private theorem lowerDecl_of_compileDeclProd (p : DeclProg) (trace : RewriteTrace)
    (strictProd : Bool) (hk : List String) (out : DeclPipelineOutput)
    (h : compileDeclProd p trace strictProd hk = some out) :
    ∃ res, lowerDecl p = some res ∧ res.layout = out.layout ∧ res.slotMap = out.slotMap ∧
      res.core = out.origCore := by
  unfold compileDeclProd at h
  cases hlow : lowerDecl p with
  | none => simp [hlow] at h
  | some res =>
      simp only [hlow] at h
      cases hp : compileProdFromTraceLayout res.layout res.core trace strictProd hk with
      | none => simp [hp] at h
      | some prodOut =>
          simp only [hp] at h
          cases hw : compileWgslLayout res.layout prodOut.core with
          | none => simp [hw] at h
          | some wgslOut =>
              simp only [hw, Option.some.injEq] at h
              subst h
              exact ⟨res, rfl, rfl, rfl, rfl⟩

/-- **Phase 26 Theorem 3 (`declGodelSwitch_sound`)**:
    Every live self-modification accepted by `declGodelSwitchCheck` guarantees:
    1. Exact live linear-memory compatibility (`candOut.layout = curOut.layout` AND
       `candOut.slotMap = curOut.slotMap`),
    2. Constitutional & `law` preservation (`declConstitutionPreserved pCur pCand = true`),
    3. Layer-A constitutional supremacy (`checkLayerAInvariants candOut.core c = true`),
    4. Strict `--strict-prod` no-fallback guarantee (`strictProd = true → candOut.mode = .optimized`),
    5. Certified dual-backend outputs (`passesBinaryAudit candOut.wasm = true` AND
       `wgslZeroFloatAudit candOut.wgsl = true`),
    6. Every `law` in `pCand` is strictly non-interfering on `candOut.origCore` (zero
       mutation to `stateHash` or `output`),
    7. Bit-exact `AuditWasm == AuditWGSL` equivalence on every function of `candOut`,
    8. Whenever `pCand` is produced by `applyDeclMutations pCur ms`, exact propositional
       equality `extractLawDecls pCand = extractLawDecls pCur` holds! -/
theorem declGodelSwitch_sound (pCur pCand : DeclProg) (trace : RewriteTrace)
    (strictProd : Bool) (c : LayerAConstraint) (hotKernels : List String)
    (gout : DeclGodelOutput)
    (h : declGodelSwitchCheck pCur pCand trace strictProd c hotKernels = some gout) :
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
    (∀ (f : CoreFn) (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val),
       f ∈ gout.candOut.origCore.fns →
       (f.kind = .evalFn ∨ f.kind = .observe) →
       evalStep gout.candOut.origCore f.name mem fuel = some (m2, cov, v) →
       m2.state = mem.state ∧ m2.table = mem.table ∧ m2.input = mem.input ∧
       (f.kind = .evalFn → m2.output = mem.output) ∧
       stateHash m2 = stateHash mem) ∧
    (∀ (fnName : String) (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val),
       mem.WFLayout gout.candOut.layout →
       evalStep gout.candOut.origCore fnName mem fuel = some (m2, cov, v) →
       (∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat),
          lookupFn gout.candOut.core fnName = some f ∧
          wellFormedAudit mod = true ∧
          decodeAuditWasm gout.candOut.wasm = some mod ∧
          evalWasmCallMem mod (sanitizeExportName fnName)
            (f.params.map (fun pr => WVal.zeroOf (tyToWTy pr.2)))
            (wasmMemOfLayout gout.candOut.layout mem) wfuel =
            some ([wasmValOfTy f.retTy v], wasmMemOfLayout gout.candOut.layout m2) ∧
          m2.WFLayout gout.candOut.layout ∧
          stateHashBytes (ofBytesList ((wasmMemOfLayout gout.candOut.layout m2).take gout.candOut.layout.stateBytes)) = stateHash m2 ∧
          ((wasmMemOfLayout gout.candOut.layout m2).drop (segBaseOf gout.candOut.layout .output)).take gout.candOut.layout.outputBytes =
            byteList m2.output) ∧
       (∃ wfuel, evalWgslStep gout.candOut.wgsl fnName mem wfuel = some (m2, v))) := by
  unfold declGodelSwitchCheck at h
  by_cases hcp : (declConstitutionPreserved pCur pCand && protectedStepDeclsPreserved pCur pCand c) = true
  · simp only [hcp, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
    simp only [Bool.and_eq_true] at hcp
    have hcp1 := hcp.1
    unfold declConstitutionPreserved at hcp1
    simp only [Bool.and_eq_true, beq_iff_eq] at hcp1
    have hNameEq : pCand.name = pCur.name := hcp1.1.symm
    have hConstEq : constitutionItems pCand = constitutionItems pCur :=
      (worldItemListEq_sound _ _ hcp1.2).symm
    have hLawsEq : extractLawDecls pCand = extractLawDecls pCur := by
      unfold extractLawDecls
      rw [extractLawDecls_of_constitution pCand.items, extractLawDecls_of_constitution pCur.items]
      exact congrArg (List.filterMap _) hConstEq
    cases hc1 : compileDeclProd pCur [] false [] with
    | none => simp [hc1] at h
    | some curOut =>
        cases hc2 : compileDeclProd pCand trace strictProd hotKernels with
        | none => simp [hc1, hc2] at h
        | some candOut =>
            simp only [hc1, hc2] at h
            split at h
            · rename_i hok
              simp only [Option.some.injEq] at h
              subst h
              simp only [Bool.and_eq_true, beq_iff_eq] at hok
              have hLayEq : candOut.layout = curOut.layout := hok.1.1.1.1.1.1.1
              have hSmEq : candOut.slotMap = curOut.slotMap := hok.1.1.1.1.1.1.2
              have hLayerA : checkLayerAInvariants candOut.core c = true := hok.1.1.1.1.1.2
              have hGuardsId : layerAGuardsIdentical curOut.core candOut.core c = true := hok.1.1.1.1.2
              have hProtSteps : protectedStepsPreserved pCur pCand curOut.core candOut.core c = true := hok.1.1.1.2
              unfold layerAGuardsIdentical at hGuardsId
              simp only [Bool.and_eq_true] at hGuardsId
              have hFloorEq : c.floorGuardFn ≠ "" →
                  lookupFn candOut.core c.floorGuardFn = lookupFn curOut.core c.floorGuardFn := by
                intro hne
                have h1 := hGuardsId.1
                have hbf : (c.floorGuardFn == "") = false := beq_false_of_ne hne
                simp only [hbf, Bool.false_eq_true, ↓reduceIte] at h1
                exact (optCoreFnEq_sound _ _ h1).symm
              have hEnergyEq : c.energyConservedFn ≠ "" →
                  lookupFn candOut.core c.energyConservedFn = lookupFn curOut.core c.energyConservedFn := by
                intro hne
                have h2 := hGuardsId.2
                have hbf : (c.energyConservedFn == "") = false := beq_false_of_ne hne
                simp only [hbf, Bool.false_eq_true, ↓reduceIte] at h2
                exact (optCoreFnEq_sound _ _ h2).symm
              have hProtEq : ∀ s ∈ protectedStepClosure pCur c,
                  lookupStepDecl pCand s = lookupStepDecl pCur s ∧
                  lookupFn candOut.core ("step_" ++ s) = lookupFn curOut.core ("step_" ++ s) := by
                intro s hs
                unfold protectedStepsPreserved at hProtSteps
                have hAll := (List.all_eq_true.mp hProtSteps) s hs
                simp only [Bool.and_eq_true] at hAll
                exact ⟨(optStepDeclEq_sound _ _ hAll.1).symm, (optCoreFnEq_sound _ _ hAll.2).symm⟩
              have hSnd := declPipeline_both_targets_sound pCand trace strictProd hotKernels candOut hc2
              obtain ⟨resCand, hlowCand, _, _, hResC⟩ :=
                lowerDecl_of_compileDeclProd pCand trace strictProd hotKernels candOut hc2
              have hLawNI : ∀ (f : CoreFn) (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val),
                  f ∈ candOut.origCore.fns →
                  (f.kind = .evalFn ∨ f.kind = .observe) →
                  evalStep candOut.origCore f.name mem fuel = some (m2, cov, v) →
                  m2.state = mem.state ∧ m2.table = mem.table ∧ m2.input = mem.input ∧
                  (f.kind = .evalFn → m2.output = mem.output) ∧
                  stateHash m2 = stateHash mem := by
                intro f mem fuel m2 cov v hf hkind hev
                rw [← hResC] at hf hev
                have hni := declLower_laws_noninterfering pCand resCand hlowCand f hf hkind fuel mem m2 cov v hev
                exact ⟨hni.1, hni.2.1, hni.2.2.1, hni.2.2.2.1, hni.2.2.2.2.2⟩
              refine ⟨hNameEq, hConstEq, hLawsEq, hLayEq, hSmEq, hLayerA, hFloorEq, hEnergyEq, hProtEq,
                ?_, hSnd.2.2.2.2.2.1, hSnd.2.2.2.2.2.2.1, hLawNI, hSnd.2.2.2.2.2.2.2.1⟩
              intro hst; subst hst
              exact compileDeclProd_strict_no_fallback pCand trace hotKernels candOut hc2
            · simp at h
  · have hf := Bool.eq_false_iff.mpr hcp
    simp [hf] at h

/-! ## 3. Concrete Positive & Negative Anti-Vacuity Witnesses -/

/-- Base declarative world with a `law` (calling `step law_helper`), a Layer-A
    constitutional `step floor_guard` called before `@output`, an unrelated mutable
    `step bump`, a `tune`, and a `bundle` block (`budget: 2 MB`). -/
def phase26BaseWorld : DeclProg :=
  { name := "Phase26Godel"
    items :=
      [ .indexDecl { name := "Cell", kind := .fin 2 }
      , .clockDecl { name := "tick", rate := .rate1x }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 5 }
      , .fieldDecl { name := "acc", indexSet := "Cell", ty := .i32, initVal := 0 }
      , .channelDecl { name := "obs", cap := 4, ty := .i32, dir := .output }
      , .stepDecl
          { name := "bump", params := [("x", .i32)], retTy := .i32
            body := .binop .add (.binop .bitAnd (.var "x") (.lit 255)) (.lit 0) }
      , .stepDecl
          { name := "floor_guard", params := [("v", .i32)], retTy := .i32
            body := .binop .bitAnd (.var "v") (.lit 255) }
      , .stepDecl
          { name := "law_helper", params := [("x", .i32)], retTy := .i32
            body := .binop .bitAnd (.var "x") (.lit 255) }
      , .dynamicsDecl
          { name := "step_heat", clk := "tick", locality := 0, rewind := .landauer
            body :=
              [ .letS "g" (.call "floor_guard" [.lit 1])
              , .pushChan "obs" (.var "g")
              , .forEach "c" "Cell"
                  [ .letS "d" (.call "bump" [.indexGet "heat" (.var "c")])
                  , .shear (.fieldT "acc" "c") .addEq (.var "d") ] ] }
      , .lawDecl
          { name := "heat_const", clk := none
            expr := .binop .eq
              (.foldE "c" "Cell" "sum" (.lit 0)
                (.binop .add (.var "sum") (.call "law_helper" [.indexGet "heat" (.var "c")])))
              (.lit 10) }
      , .tuneDecl
          { name := "sched0"
            entries := [{ target := "step_heat", passes := [{ name := "stoke", arg := some 16 }] }] }
      , .bundleDecl
          { name := "sim_seed"
            budgetBytes := 2 * 1024 * 1024
            growSecs := 60
            growClock := "tick"
            primerPath := "primers/base.bin"
            lineageEvery := 100
            seedUrlFormat := "hex16" }
      ] }

/-- Valid live self-modification: mutates unrelated `step bump` and replaces `tune` while
    leaving `law heat_const`, `step floor_guard`, `step law_helper`, and all state fields untouched. -/
def phase26ValidMutations : List DeclMutation :=
  [ .replaceStep
      { name := "bump", params := [("x", .i32)], retTy := .i32
        body := .binop .add (.binop .bitAnd (.var "x") (.lit 127)) (.lit 0) }
  , .replaceTunes
      [{ name := "sched1"
         entries := [{ target := "step_heat", passes := [{ name := "stoke", arg := some 64 }] }] }]
  ]

/-- Hostile self-modification 1: attempts to weaken `law heat_const` directly. -/
def phase26HostileLawMutWorld : DeclProg :=
  { phase26BaseWorld with
    items := phase26BaseWorld.items.map fun it =>
      match it with
      | .lawDecl d => .lawDecl { d with expr := .lit 1 }
      | _ => it }

/-- Hostile self-modification 2: attempts to gut Layer-A `step floor_guard` at source level. -/
def phase26HostileFloorGuardWorld : DeclProg :=
  applyDeclMutation phase26BaseWorld
    (.replaceStep { name := "floor_guard", params := [("v", .i32)], retTy := .i32, body := .lit 999999 })

/-- Hostile self-modification 3: attempts transitive `law` subversion by mutating `step law_helper`. -/
def phase26HostileLawHelperWorld : DeclProg :=
  applyDeclMutation phase26BaseWorld
    (.replaceStep { name := "law_helper", params := [("x", .i32)], retTy := .i32, body := .lit 5 })

/-- Non-empty Layer-A constitutional constraint enforcing `step_floor_guard` before `@output`. -/
def phase26LayerA : LayerAConstraint :=
  { floorGuardFn := "step_floor_guard"
    entryFn := "step_world"
    requireFloorBeforeOutput := true
    energyConservedFn := ""
    maxErasedBits := 0
    requiredTablePrefix := [] }

def phase26OptTrace : RewriteTrace :=
  [ .tier1 0 [.seqL] 0 [] .addI32ZeroR ]

private def phase26FirstBinOp : CoreStmt → Option BinOp
  | .seq (.assign _ (.binop _ op _ _)) _ => some op
  | _ => none

private theorem phase26_lower_staged (p : DeclProg)
    (env0 : DeclEnv) (L0 : MemoryLayout) (sm0 : DeclSlotMap)
    (hEnv : buildDeclEnv p = some env0)
    (hChk : checkDeclProg p = true)
    (hNoRes : noReservedTempNames p = true)
    (hLay : layoutOfDecl p = some (L0, sm0))
    (hPl : checkProgLowerable sm0 p = true)
    (hLv : L0.valid = true)
    (hOk : runtimeProgOkBoolLayout L0 (buildLoweredCoreProg L0 sm0 p) = true) :
    lowerDecl p = some
      { layout := L0
        slotMap := sm0
        core := buildLoweredCoreProg L0 sm0 p
        wgsl := compileWgslRaw L0 (buildLoweredCoreProg L0 sm0 p)
        tags := buildLowerTags env0 p } := by
  have hWg : compileWgslLayout L0 (buildLoweredCoreProg L0 sm0 p) =
      some (compileWgslRaw L0 (buildLoweredCoreProg L0 sm0 p)) := by
    unfold compileWgslLayout; simp [hLv, hOk]
  unfold lowerDecl; simp [hChk, hNoRes, hEnv, hLay, hPl, hWg]

/-- **Phase 26 Concrete Anti-Vacuity Witness Theorem**:
    1. Positive witness 1 (Declarative `GodelSwitch` under non-empty Layer-A):
       `declGodelApplyMutations` accepts a live `step bump` + `tune` mutation with
       `--strict-prod` (`.optimized`) under non-empty `phase26LayerA`, preserving `layout`,
       `slotMap`, `extractLawDecls`, `step_floor_guard`, and `step_law_helper`, while
       genuinely transforming `core.fns` and passing both `AuditWasm` and `AuditWGSL`.
    2. Positive witness 2 (Browser `SeedBundle` `< 2 MB`): `lowerBundle` accepts
       `phase26BaseWorld` at `4096` gzipped bytes with `manifest.bundleBytes ≤ 2 MB`.
    3. Negative witness 1 (Direct `law` mutation): REJECTED (`= none`).
    4. Negative witness 2 (Source-level Layer-A `step floor_guard` mutation): REJECTED (`= none`).
    5. Negative witness 3 (Transitive `law` callee `step law_helper` mutation): REJECTED (`= none`).
    6. Negative witness 4 (Oversized `SeedBundle` `2 MB + 1` bytes): REJECTED (`= none`). -/
theorem phase26_anti_vacuity_witnesses :
    (∃ gout,
       declGodelApplyMutations phase26BaseWorld phase26ValidMutations phase26OptTrace true phase26LayerA [] = some gout ∧
       gout.candOut.mode = .optimized ∧
       gout.candOut.layout = gout.curOut.layout ∧
       gout.candOut.slotMap = gout.curOut.slotMap ∧
       extractLawDecls (applyDeclMutations phase26BaseWorld phase26ValidMutations) = extractLawDecls phase26BaseWorld ∧
       lookupFn gout.candOut.core "step_floor_guard" = lookupFn gout.curOut.core "step_floor_guard" ∧
       lookupFn gout.candOut.core "step_law_helper" = lookupFn gout.curOut.core "step_law_helper" ∧
       gout.candOut.core.fns ≠ gout.curOut.core.fns ∧
       passesBinaryAudit gout.candOut.wasm = true ∧
       wgslZeroFloatAudit gout.candOut.wgsl = true) ∧
    (∃ outB man,
       lowerBundle phase26BaseWorld [] false 4096 [] = some (outB, man) ∧
       man.bundleBytes = 4096 ∧
       man.budgetBytes = 2 * 1024 * 1024 ∧
       man.bundleBytes ≤ man.budgetBytes) ∧
    declGodelSwitchCheck phase26BaseWorld phase26HostileLawMutWorld [] false phase26LayerA [] = none ∧
    declGodelSwitchCheck phase26BaseWorld phase26HostileFloorGuardWorld [] false phase26LayerA [] = none ∧
    declGodelSwitchCheck phase26BaseWorld phase26HostileLawHelperWorld [] false phase26LayerA [] = none ∧
    lowerBundle phase26BaseWorld [] false (2 * 1024 * 1024 + 1) [] = none := by
  let pCand := applyDeclMutations phase26BaseWorld phase26ValidMutations
  let env0 : DeclEnv :=
    { typeNames := []
      indices := [{ name := "Cell", card := 2, diameter := 2, neighborBase := none, neighborRadius := 0 }]
      pools := []
      clocks := [{ name := "tick", rate := .rate1x }]
      fields :=
        [ { name := "heat", indexSet := "Cell", ty := .i32, clk := none }
        , { name := "acc", indexSet := "Cell", ty := .i32, clk := none } ]
      channels := [{ name := "obs", cap := 4, ty := .i32, dir := .output }]
      entities := [], shapes := []
      steps := ["bump", "floor_guard", "law_helper"], cortices := [] }
  let sm0 : DeclSlotMap :=
    { fields :=
        [ { name := "heat", indexSet := "Cell", card := 2, off := 4, bytes := 8, initVal := 5 }
        , { name := "acc", indexSet := "Cell", card := 2, off := 12, bytes := 8, initVal := 0 } ]
      entityFields := [], pools := []
      channels := [{ name := "obs", seg := .output, headOff := 0, dataOff := 4, cap := 4, totalBytes := 20, dir := .output }]
      cortices := [], shapes := []
      steps := [{ name := "bump", arity := 1 }, { name := "floor_guard", arity := 1 }, { name := "law_helper", arity := 1 }]
      enums := []
      laws := [{ name := "heat_const", evalOff := 0, isProbe := false }]
      domains := [("Cell", 2)], neighbors := []
      clocks := [{ name := "tick", rate := .rate1x }]
      usedStateBytes := 20, usedInputBytes := 0, usedTableBytes := 0, usedOutputBytes := 20, usedEvalBytes := 4 }
  let L0 : MemoryLayout :=
    { stateBytes := 64, inputBytes := 64, tableBytes := 64, outputBytes := 64,
      evalBytes := 64, scratchBytes := 64, maxAstNodes := 16384 }
  have hLv : L0.valid = true := by decide
  have hEnv1 : buildDeclEnv phase26BaseWorld = some env0 := by decide
  have hChk1 : checkDeclProg phase26BaseWorld = true := by
    unfold checkDeclProg checkDeclProgReport; rw [hEnv1]; decide
  have hNoRes1 : noReservedTempNames phase26BaseWorld = true := by decide
  have hLay1 : layoutOfDecl phase26BaseWorld = some (L0, sm0) := by
    unfold layoutOfDecl; rw [hEnv1]; decide
  have hPl1 : checkProgLowerable sm0 phase26BaseWorld = true := by decide
  let orig1 := buildLoweredCoreProg L0 sm0 phase26BaseWorld
  have hOk1 : runtimeProgOkBoolLayout L0 orig1 = true := by decide
  have hLow1 := phase26_lower_staged phase26BaseWorld env0 L0 sm0 hEnv1 hChk1 hNoRes1 hLay1 hPl1 hLv hOk1
  have hEnv2 : buildDeclEnv pCand = some env0 := by decide
  have hChk2 : checkDeclProg pCand = true := by
    unfold checkDeclProg checkDeclProgReport; rw [hEnv2]; decide
  have hNoRes2 : noReservedTempNames pCand = true := by decide
  have hLay2 : layoutOfDecl pCand = some (L0, sm0) := by
    unfold layoutOfDecl; rw [hEnv2]; decide
  have hPl2 : checkProgLowerable sm0 pCand = true := by decide
  let orig2 := buildLoweredCoreProg L0 sm0 pCand
  have hOk2 : runtimeProgOkBoolLayout L0 orig2 = true := by decide
  have hLow2 := phase26_lower_staged pCand env0 L0 sm0 hEnv2 hChk2 hNoRes2 hLay2 hPl2 hLv hOk2
  have hWg1 : compileWgslLayout L0 orig1 = some (compileWgslRaw L0 orig1) := by
    unfold compileWgslLayout; simp only [hLv, hOk1, Bool.and_self, ↓reduceIte]
  have hProd1 : compileProdFromTraceLayout L0 orig1 [] false [] =
      some { mode := .fallbackDev, core := orig1, wasm := compileDevLayoutBytes L0 false orig1 } := by
    unfold compileProdFromTraceLayout
    simp only [hLv, hOk1, Bool.not_true, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
      List.isEmpty_nil, Bool.false_and]
  have hComp1 : compileDeclProd phase26BaseWorld [] false [] =
      some { worldName := phase26BaseWorld.name, mode := .fallbackDev, layout := L0, slotMap := sm0,
             origCore := orig1, core := orig1, wasm := compileDevLayoutBytes L0 false orig1,
             wgsl := compileWgslRaw L0 orig1, wgslSource := emitWgslText (compileWgslRaw L0 orig1) "step_world",
             tags := buildLowerTags env0 phase26BaseWorld, tunes := extractTuneDecls phase26BaseWorld } := by
    unfold compileDeclProd; simp [hLow1, hProd1, hWg1, orig1]
  have hRepCheck : (replayRewrites (lowerProg orig2) phase26OptTrace).isSome = true := by decide
  cases hRep : replayRewrites (lowerProg orig2) phase26OptTrace with
  | none => simp [hRep] at hRepCheck
  | some rOpt =>
      have hCandOk : runtimeProgOkBoolLayout L0 (liftProg rOpt) = true := by
        have hC : ((replayRewrites (lowerProg orig2) phase26OptTrace).map
            (fun r => runtimeProgOkBoolLayout L0 (liftProg r))) = some true := by decide
        rw [hRep] at hC; simp only [Option.map_some, Option.some.injEq] at hC; exact hC
      have hLayerA : checkLayerAInvariants (liftProg rOpt) phase26LayerA = true := by
        have hC : ((replayRewrites (lowerProg orig2) phase26OptTrace).map
            (fun r => checkLayerAInvariants (liftProg r) phase26LayerA)) = some true := by decide
        rw [hRep] at hC; simp only [Option.map_some, Option.some.injEq] at hC; exact hC
      have hGuardsId : layerAGuardsIdentical orig1 (liftProg rOpt) phase26LayerA = true := by
        have hC : ((replayRewrites (lowerProg orig2) phase26OptTrace).map
            (fun r => layerAGuardsIdentical orig1 (liftProg r) phase26LayerA)) = some true := by decide
        rw [hRep] at hC; simp only [Option.map_some, Option.some.injEq] at hC; exact hC
      have hProtSteps : protectedStepsPreserved phase26BaseWorld pCand orig1 (liftProg rOpt) phase26LayerA = true := by
        have hC : ((replayRewrites (lowerProg orig2) phase26OptTrace).map
            (fun r => protectedStepsPreserved phase26BaseWorld pCand orig1 (liftProg r) phase26LayerA)) = some true := by decide
        rw [hRep] at hC; simp only [Option.map_some, Option.some.injEq] at hC; exact hC
      have hNeq : (liftProg rOpt).fns ≠ orig1.fns := by
        intro hEq
        have hOpEq : (liftProg rOpt).fns.map (fun f => phase26FirstBinOp f.body) =
            orig1.fns.map (fun f => phase26FirstBinOp f.body) := by rw [hEq]
        have hOpNeq : ((replayRewrites (lowerProg orig2) phase26OptTrace).map
            (fun r => (liftProg r).fns.map (fun f => phase26FirstBinOp f.body) !=
              orig1.fns.map (fun f => phase26FirstBinOp f.body))) = some true := by decide
        rw [hRep] at hOpNeq
        simp only [Option.map_some, Option.some.injEq, bne_iff_ne] at hOpNeq
        exact hOpNeq hOpEq
      have hNonEmpty : phase26OptTrace.isEmpty = false := rfl
      have hHot : allHotKernelsOptimized orig2 phase26OptTrace [] = true := rfl
      have hProd2 : compileProdFromTraceLayout L0 orig2 phase26OptTrace true [] =
          some { mode := .optimized, core := liftProg rOpt, wasm := compileDevLayoutBytes L0 true (liftProg rOpt) } := by
        unfold compileProdFromTraceLayout
        simp only [hLv, hOk2, Bool.not_true, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
          hNonEmpty, Bool.not_false, hHot, Bool.and_self]
        rw [hRep]; dsimp only
        simp only [hCandOk, ↓reduceIte]
      have hWg2 : compileWgslLayout L0 (liftProg rOpt) = some (compileWgslRaw L0 (liftProg rOpt)) := by
        unfold compileWgslLayout; simp only [hLv, hCandOk, Bool.and_self, ↓reduceIte]
      let out2 : DeclPipelineOutput :=
        { worldName := pCand.name, mode := .optimized, layout := L0, slotMap := sm0,
          origCore := orig2, core := liftProg rOpt,
          wasm := compileDevLayoutBytes L0 true (liftProg rOpt),
          wgsl := compileWgslRaw L0 (liftProg rOpt),
          wgslSource := emitWgslText (compileWgslRaw L0 (liftProg rOpt)) "step_world",
          tags := buildLowerTags env0 pCand, tunes := extractTuneDecls pCand }
      have hComp2 : compileDeclProd pCand phase26OptTrace true [] = some out2 := by
        unfold compileDeclProd; simp [hLow2, hProd2, hWg2, orig2, out2]
      have hConstPres : (declConstitutionPreserved phase26BaseWorld pCand &&
          protectedStepDeclsPreserved phase26BaseWorld pCand phase26LayerA) = true := by decide
      have hLawsProt : (buildLowerTags env0 pCand).laws.all
          (fun ln => traceProtectsFn orig2 phase26OptTrace ("law_" ++ ln)) = true := by decide
      have hProtTrace : (protectedStepClosure phase26BaseWorld phase26LayerA).all
          (fun s => traceProtectsFn orig2 phase26OptTrace ("step_" ++ s)) = true := by decide
      have hGodel : declGodelApplyMutations phase26BaseWorld phase26ValidMutations phase26OptTrace true phase26LayerA [] =
          some { curOut := { worldName := phase26BaseWorld.name, mode := .fallbackDev, layout := L0, slotMap := sm0,
                             origCore := orig1, core := orig1, wasm := compileDevLayoutBytes L0 false orig1,
                             wgsl := compileWgslRaw L0 orig1, wgslSource := emitWgslText (compileWgslRaw L0 orig1) "step_world",
                             tags := buildLowerTags env0 phase26BaseWorld, tunes := extractTuneDecls phase26BaseWorld }
                 candOut := out2, layoutPreserved := true, lawsPreserved := true,
                 tuneOnlyMutation := (phase26BaseWorld.name == pCand.name) &&
                   worldItemListEq (stripTuneItems phase26BaseWorld).items (stripTuneItems pCand).items } := by
        change declGodelSwitchCheck phase26BaseWorld pCand phase26OptTrace true phase26LayerA [] = _
        unfold declGodelSwitchCheck
        simp only [hConstPres, Bool.not_true, Bool.false_eq_true, ↓reduceIte, hComp1, hComp2]
        have hG1 : traceProtectsFn orig2 phase26OptTrace phase26LayerA.floorGuardFn = true := by decide
        have hG2 : traceProtectsFn orig2 phase26OptTrace phase26LayerA.energyConservedFn = true := rfl
        simp only [out2, beq_self_eq_true, hLayerA, hGuardsId, hProtSteps, hLawsProt, hProtTrace, hG1, hG2,
          Bool.and_self, ↓reduceIte]
      have hGodelSnd := declGodelSwitch_sound phase26BaseWorld pCand phase26OptTrace true phase26LayerA [] _ hGodel
      have hFloorPres : lookupFn out2.core "step_floor_guard" = lookupFn orig1 "step_floor_guard" :=
        hGodelSnd.2.2.2.2.2.2.1 (by decide)
      have hHelperIn : "law_helper" ∈ protectedStepClosure phase26BaseWorld phase26LayerA := by decide
      have hHelperPres : lookupFn out2.core "step_law_helper" = lookupFn orig1 "step_law_helper" :=
        (hGodelSnd.2.2.2.2.2.2.2.2.1 "law_helper" hHelperIn).2
      have hBundleOk : ∃ outB man,
          lowerBundle phase26BaseWorld [] false 4096 [] = some (outB, man) ∧
          man.bundleBytes = 4096 ∧ man.budgetBytes = 2 * 1024 * 1024 ∧ man.bundleBytes ≤ man.budgetBytes := by
        let outB0 : DeclPipelineOutput :=
          { worldName := phase26BaseWorld.name, mode := .fallbackDev, layout := L0, slotMap := sm0,
            origCore := orig1, core := orig1, wasm := compileDevLayoutBytes L0 false orig1,
            wgsl := compileWgslRaw L0 orig1, wgslSource := emitWgslText (compileWgslRaw L0 orig1) "step_world",
            tags := buildLowerTags env0 phase26BaseWorld, tunes := extractTuneDecls phase26BaseWorld }
        let man0 : BundleManifest :=
          { bundleName := "sim_seed"
            worldName := phase26BaseWorld.name
            budgetBytes := 2 * 1024 * 1024
            bundleBytes := 4096
            growSecs := 60
            growClock := "tick"
            primerPath := "primers/base.bin"
            lineageEvery := 100
            seedUrlFormat := "hex16"
            wasmBytes := (byteList outB0.wasm).length
            wgslBytes := outB0.wgslSource.utf8ByteSize
            opfsStreams := synthesizeOpfsStreams outB0
            safariRamCapBytes := safariSafeModeRamCapBytes }
        refine ⟨outB0, man0, ?_, rfl, rfl, by decide⟩
        unfold lowerBundle
        have hEx : (extractBundleDecls phase26BaseWorld).head? =
            some { name := "sim_seed", budgetBytes := 2 * 1024 * 1024, growSecs := 60, growClock := "tick",
                   primerPath := "primers/base.bin", lineageEvery := 100, seedUrlFormat := "hex16" } := rfl
        have hChkB : checkBundleBudget
            { name := "sim_seed", budgetBytes := 2 * 1024 * 1024, growSecs := 60, growClock := "tick",
              primerPath := "primers/base.bin", lineageEvery := 100, seedUrlFormat := "hex16" } 4096 = true := by decide
        rw [hEx]
        simp only [hChkB, Bool.not_true, Bool.false_eq_true, ↓reduceIte, hComp1]
        rfl
      have hNegLaw : declGodelSwitchCheck phase26BaseWorld phase26HostileLawMutWorld [] false phase26LayerA [] = none := by
        unfold declGodelSwitchCheck
        have hf : (declConstitutionPreserved phase26BaseWorld phase26HostileLawMutWorld &&
            protectedStepDeclsPreserved phase26BaseWorld phase26HostileLawMutWorld phase26LayerA) = false := by decide
        simp [hf]
      have hNegGuard : declGodelSwitchCheck phase26BaseWorld phase26HostileFloorGuardWorld [] false phase26LayerA [] = none := by
        unfold declGodelSwitchCheck
        have hf : (declConstitutionPreserved phase26BaseWorld phase26HostileFloorGuardWorld &&
            protectedStepDeclsPreserved phase26BaseWorld phase26HostileFloorGuardWorld phase26LayerA) = false := by decide
        simp [hf]
      have hNegHelper : declGodelSwitchCheck phase26BaseWorld phase26HostileLawHelperWorld [] false phase26LayerA [] = none := by
        unfold declGodelSwitchCheck
        have hf : (declConstitutionPreserved phase26BaseWorld phase26HostileLawHelperWorld &&
            protectedStepDeclsPreserved phase26BaseWorld phase26HostileLawHelperWorld phase26LayerA) = false := by decide
        simp [hf]
      have hNegOver : lowerBundle phase26BaseWorld [] false (2 * 1024 * 1024 + 1) [] = none :=
        lowerBundle_rejects_oversized phase26BaseWorld [] false (2 * 1024 * 1024 + 1) []
          { name := "sim_seed", budgetBytes := 2 * 1024 * 1024, growSecs := 60, growClock := "tick",
            primerPath := "primers/base.bin", lineageEvery := 100, seedUrlFormat := "hex16" }
          rfl (Or.inl (by decide))
      exact ⟨⟨_, hGodel, rfl, rfl, rfl, (declGodelMutations_preserve_laws phase26BaseWorld phase26ValidMutations).2.2,
        hFloorPres, hHelperPres, hNeq, hGodelSnd.2.2.2.2.2.2.2.2.2.2.1, hGodelSnd.2.2.2.2.2.2.2.2.2.2.2.1⟩,
        hBundleOk, hNegLaw, hNegGuard, hNegHelper, hNegOver⟩

end WrelaSpec
