/-
  WrelaSpec.DeclLower — Phase 24 Certified Lowering (`DeclAST -> CoreAST/RVSDG -> AuditWasm & AuditWGSL`).

  Connects the `.Wrela 2.0` declarative surface (`DeclAST` + `DeclCheck`) directly to
  the verified Phases 1–21 imperative engine (`CoreAST`, `Rvsdg`, `CompileDev`,
  `CompileProd`, `CompileWgsl`) with zero TCB growth and zero Rust source inspection:

  1. Deterministic 64-byte-aligned `MemoryLayout` & `DeclSlotMap` synthesis
     (`layoutOfDecl`, `layoutOfDecl_valid`) proving `L.valid`, `L.scratchBytes = L.stateBytes`,
     and full slot alignment, containment, and pairwise disjointness (`DeclSlotMap.validIn`).
  2. Exact wrapping 32-bit arithmetic (`declWrapAdd32`, `declWrapSub32`) via `i64` zero-extension
     matching `DeclCheck` bijective `shear +=`, conserving `flux`, and `WgslAudit.atomicU32Add`
     mod `2^32` with zero saturation drift (`flux_wrap32_matches_atomicU32Add`).
  3. Direct executable reference semantics on `DeclAST` (`evalDeclShape`, `evalDeclExpr`,
     `evalDeclExprFull`, `evalDeclStep`) isolated cleanly from compiler temporaries
     (`envAgreeUser`, `noReservedTempNames`).
  4. Five certified sub-lowerers (`lowerShape`, `lowerCortex`, `lowerStep`, `lowerDynamics`,
     `lowerLaws`) + `lowerInitWorld`, declaration-order `tableBytes`, genuine `CoreStmt.callStmt`
     lowering for `shape_*`/`step_*`, genuine `min`/`max`/`max(a,-b)` CSG SDF operators,
     genuine `sheaf_h1` coboundary checks, enum variant tag checks, pool active bitmasks,
     ring-buffer channels, and `when` clock evaluation.
  5. Kernel-checked soundness theorems:
     - `layoutOfDecl_valid`: `L.valid = true ∧ L.scratchBytes = L.stateBytes ∧ sm.validIn L`.
     - `lowerShape_sound`: bit-exact `evalDeclShape == evalStmt (lowerShape L d)`.
     - `lowerDeclExpr_sound`: structural `evalDeclExpr == evalExpr (lowerDeclExpr ...)`.
     - `declLower_preserves_semantics`: `lowerDecl p = some res` implies `L.valid`,
       `RuntimeProgOkLayout L res.core`, and bit-exact `evalDeclStep == evalStep` (including
       worlds calling `shape_*` and `step_*` from `dynamics`!).
     - `declLower_laws_noninterfering`: derives `lookupFn` directly from `lowerDecl p = some res`
       and proves every `law_*`/`probe_*` leaves `stateHash`, `output`, `table`, and `input`
       100% bit-identical (even when calling `FnKind.pure` `shape_*`/`step_*`!).
     - `declLower_wgsl_parity`: `wgslZeroFloatAudit = true`, `evalWgslStep == evalStep == AuditWasm`,
       and program-bound `extractDeclWgslTaskPhases res.slotMap p mem` pairwise compatibility
       and `List.Perm` workgroup order-independence.
     - `flux_wrap32_matches_atomicU32Add`: lowered `flux` mod-`2^32` updates match
       `WgslWriteOp.atomicU32Add` and preserve total sum mod `2^32`.
     - `phase24_anti_vacuity_witnesses`: non-vacuous positive (including `SimWorld`-style
       `.call` to `shape` + `step` + `sheaf_h1` + `initial_<field>`) and negative witnesses.
-/
import WrelaSpec.DeclCheck
import WrelaSpec.CompileWgsl

namespace WrelaSpec

/-! ## 1. Deterministic `MemoryLayout` & `DeclSlotMap` Synthesis -/

/-- Byte-level state slot for a declared `field f[Idx] : Ty = init`. -/
structure FieldSlot where
  name : String
  indexSet : String
  card : Nat
  off : Nat
  bytes : Nat
  initVal : Nat
  deriving DecidableEq, Repr, Inhabited

/-- Byte-level SoA state slot for one column `fld` of `entity e[Idx] { ... }`. -/
structure EntityFieldSlot where
  entityName : String
  fieldName : String
  indexSet : String
  card : Nat
  off : Nat
  bytes : Nat
  deriving DecidableEq, Repr, Inhabited

/-- Byte-level state slot for `pool p = active(max: M)`.
    Layout: `[count : i32 (4B)] [active[0..M) : i32 (4*M B)] [data[0..M) : i32 (4*M B)]`. -/
structure PoolSlot where
  name : String
  countOff : Nat
  activeOff : Nat
  dataOff : Nat
  maxCap : Nat
  totalBytes : Nat
  deriving DecidableEq, Repr, Inhabited

/-- Byte-level slot for `channel ch[cap: C] : Ty @input/@output`.
    Layout: `[head : i32 (4B)] [ring[0..C) : i32 (4*C B)]`. -/
structure ChanSlot where
  name : String
  seg : Segment
  headOff : Nat
  dataOff : Nat
  cap : Nat
  totalBytes : Nat
  dir : ChannelDir
  deriving DecidableEq, Repr

/-- Byte-level slots for `cortex c[active: lo..hi]`. -/
structure CortexSlot where
  name : String
  stateOff : Nat
  tableOff : Nat
  minActive : Nat
  maxActive : Nat
  hasFormulaSlab : Bool
  deriving DecidableEq, Repr, Inhabited

/-- Baked table metadata for `shape s(...)`. -/
structure ShapeSlot where
  name : String
  tableOff : Nat
  brickWords : Nat
  deriving DecidableEq, Repr, Inhabited

/-- Signature metadata for `step f(p1, ..., pk) -> ret`. -/
structure StepSlot where
  name : String
  arity : Nat
  deriving DecidableEq, Repr, Inhabited

/-- Enum variant tags for `type E = enum { V0, V1, ... }`. -/
structure EnumSlot where
  name : String
  variants : List String
  deriving DecidableEq, Repr, Inhabited

/-- Eval-segment slot for `law` (`isProbe = false`) or `probe` (`isProbe = true`). -/
structure LawSlot where
  name : String
  evalOff : Nat
  isProbe : Bool
  deriving DecidableEq, Repr, Inhabited

/-- Complete deterministic segment & slot map synthesized from a checked `DeclProg`.
    Byte range `[0, 4)` of `Segment.state` is reserved for the canonical `tick` counter. -/
structure DeclSlotMap where
  fields : List FieldSlot := []
  entityFields : List EntityFieldSlot := []
  pools : List PoolSlot := []
  channels : List ChanSlot := []
  cortices : List CortexSlot := []
  shapes : List ShapeSlot := []
  steps : List StepSlot := []
  enums : List EnumSlot := []
  laws : List LawSlot := []
  domains : List (String × Nat) := []
  neighbors : List (String × String × Nat) := []
  clocks : List ClockInfo := []
  usedStateBytes : Nat := 4
  usedInputBytes : Nat := 0
  usedTableBytes : Nat := 0
  usedOutputBytes : Nat := 0
  usedEvalBytes : Nat := 0
  deriving DecidableEq, Repr, Inhabited

namespace DeclSlotMap

def lookupField (sm : DeclSlotMap) (nm : String) : Option FieldSlot :=
  sm.fields.find? (fun f => f.name == nm)

def lookupEntityField (sm : DeclSlotMap) (en fld : String) : Option EntityFieldSlot :=
  sm.entityFields.find? (fun e => e.entityName == en && e.fieldName == fld)

def lookupPool (sm : DeclSlotMap) (nm : String) : Option PoolSlot :=
  sm.pools.find? (fun p => p.name == nm)

def lookupChan (sm : DeclSlotMap) (nm : String) : Option ChanSlot :=
  sm.channels.find? (fun c => c.name == nm)

def lookupCortex (sm : DeclSlotMap) (nm : String) : Option CortexSlot :=
  sm.cortices.find? (fun c => c.name == nm)

def lookupShape (sm : DeclSlotMap) (nm : String) : Option ShapeSlot :=
  sm.shapes.find? (fun s => s.name == nm)

def lookupStep (sm : DeclSlotMap) (nm : String) : Option StepSlot :=
  sm.steps.find? (fun s => s.name == nm)

def lookupClock (sm : DeclSlotMap) (nm : String) : Option ClockInfo :=
  sm.clocks.find? (fun c => c.name == nm)

def domainCard (sm : DeclSlotMap) (nm : String) : Option Nat :=
  (sm.domains.find? (fun p => p.1 == nm)).map Prod.snd

def neighborBaseOf (sm : DeclSlotMap) (nm : String) : Option (String × Nat) :=
  (sm.neighbors.find? (fun p => p.1 == nm)).map Prod.snd

/-- Resolve `initial_<fieldName>` conservation constant `(initVal * card) mod 2^32`.
    Uses explicit `String.toList` matching so kernel `decide` reduces cleanly. -/
def lookupInitialFieldConst (sm : DeclSlotMap) (nm : String) : Option Nat :=
  match nm.toList with
  | 'i' :: 'n' :: 'i' :: 't' :: 'i' :: 'a' :: 'l' :: '_' :: rest =>
      (sm.lookupField (String.ofList rest)).map (fun fs => (fs.initVal * fs.card) % 4294967296)
  | _ => none

/-- Resolve an enum variant name to its 0-based discriminant tag across declared enums. -/
def lookupVariantTag (sm : DeclSlotMap) (vName : String) : Option Nat :=
  let rec findInList : List String → Nat → Option Nat
    | [], _ => none
    | v :: vs, i => if v == vName then some i else findInList vs (i + 1)
  sm.enums.findSome? (fun es => findInList es.variants 0)

/-- All allocated `(off, len)` spans in `Segment.state` (excluding reserved tick `[0, 4)`). -/
def stateSpans (sm : DeclSlotMap) : List (Nat × Nat) :=
  sm.fields.map (fun f => (f.off, f.bytes)) ++
  sm.entityFields.map (fun e => (e.off, e.bytes)) ++
  sm.pools.map (fun p => (p.countOff, p.totalBytes)) ++
  sm.cortices.map (fun c => (c.stateOff, 64))

/-- All allocated `(off, len)` spans in `Segment.input`. -/
def inputSpans (sm : DeclSlotMap) : List (Nat × Nat) :=
  (sm.channels.filter (fun c => c.dir == .input)).map (fun c => (c.headOff, c.totalBytes))

/-- All allocated `(off, len)` spans in `Segment.output`. -/
def outputSpans (sm : DeclSlotMap) : List (Nat × Nat) :=
  (sm.channels.filter (fun c => c.dir == .output)).map (fun c => (c.headOff, c.totalBytes))

/-- All allocated `(off, len)` spans in `Segment.table`. -/
def tableSpans (sm : DeclSlotMap) : List (Nat × Nat) :=
  sm.shapes.map (fun s => (s.tableOff, 64)) ++
  sm.cortices.map (fun c => (c.tableOff, 64))

/-- All allocated `(off, len)` spans in `Segment.evalSeg`. -/
def evalSpans (sm : DeclSlotMap) : List (Nat × Nat) :=
  sm.laws.map (fun l => (l.evalOff, 4))

end DeclSlotMap

/-- Two half-open byte intervals `[a.1, a.1 + a.2)` and `[b.1, b.1 + b.2)` are disjoint. -/
def spanDisjoint (a b : Nat × Nat) : Bool :=
  decide (a.1 + a.2 ≤ b.1 ∨ b.1 + b.2 ≤ a.1)

/-- Pairwise disjointness over a list of byte spans. -/
def spansPairwiseDisjoint : List (Nat × Nat) → Bool
  | [] => true
  | x :: xs => xs.all (spanDisjoint x) && spansPairwiseDisjoint xs

/-- Check every span in `spans` is 4-byte aligned, inside `[lo, hi)`, and pairwise disjoint. -/
def spansValidIn (lo hi : Nat) (spans : List (Nat × Nat)) : Bool :=
  spans.all (fun s => decide (lo ≤ s.1 ∧ s.1 % 4 = 0 ∧ s.1 + s.2 ≤ hi)) &&
  spansPairwiseDisjoint spans

/-- Full structural validity of a `DeclSlotMap` inside `MemoryLayout L`:
    every slot in every segment is 4-byte aligned, strictly in bounds, and pairwise disjoint
    (with `state[0..4)` exclusively reserved for the tick counter). -/
def DeclSlotMap.validIn (L : MemoryLayout) (sm : DeclSlotMap) : Prop :=
  spansValidIn 4 L.stateBytes sm.stateSpans = true ∧
  spansValidIn 0 L.inputBytes sm.inputSpans = true ∧
  spansValidIn 0 L.outputBytes sm.outputSpans = true ∧
  spansValidIn 0 L.tableBytes sm.tableSpans = true ∧
  spansValidIn 0 L.evalBytes sm.evalSpans = true

/-- Round `n` up to a positive multiple of `64` (`≥ 64`). -/
def align64Pos (n : Nat) : Nat :=
  let m := if n = 0 then 64 else n
  ((m + 63) / 64) * 64

theorem align64Pos_pos (n : Nat) : 0 < align64Pos n := by
  unfold align64Pos; dsimp only; split <;> omega

theorem align64Pos_mod64 (n : Nat) : align64Pos n % 64 = 0 := by
  unfold align64Pos; dsimp only
  exact Nat.mul_mod_left _ 64

theorem le_align64Pos (n : Nat) : n ≤ align64Pos n := by
  unfold align64Pos; dsimp only; split <;> omega

/-- Deterministically allocate all `field`, `entity`, `pool`, `channel`, `cortex`, `shape`,
    `step`, `type enum`, `law`, and `probe` slots from a checked `DeclProg`. -/
def buildSlotMap (env : DeclEnv) (p : DeclProg) : DeclSlotMap :=
  let doms :=
    env.indices.filterMap (fun ii =>
      (domainCard env ii.name).map (fun c => (ii.name, c))) ++
    env.pools.map (fun pi => (pi.name, pi.maxCap))
  let nbrs :=
    env.indices.filterMap fun ii =>
      match ii.neighborBase with
      | some base => some (ii.name, (base, ii.neighborRadius))
      | none => none
  let base : DeclSlotMap :=
    { domains := doms
      neighbors := nbrs
      clocks := env.clocks
      usedStateBytes := 4 }
  p.items.foldl (fun sm it =>
    match it with
    | .typeDecl d =>
        match d.body with
        | .enumT vs =>
            { sm with enums := sm.enums ++ [{ name := d.name, variants := vs.map Prod.fst }] }
        | .recordT _ => sm
    | .fieldDecl d =>
        let card := (sm.domainCard d.indexSet).getD 1
        let bytes := 4 * card
        let off := sm.usedStateBytes
        { sm with
          fields := sm.fields ++ [{ name := d.name, indexSet := d.indexSet, card, off, bytes, initVal := d.initVal }]
          usedStateBytes := off + bytes }
    | .entityDecl d =>
        let card := (sm.domainCard d.indexSet).getD 1
        let colBytes := 4 * card
        d.fields.foldl (fun sm' pr =>
          let off := sm'.usedStateBytes
          { sm' with
            entityFields := sm'.entityFields ++
              [{ entityName := d.name, fieldName := pr.1, indexSet := d.indexSet, card, off, bytes := colBytes }]
            usedStateBytes := off + colBytes }) sm
    | .poolDecl d =>
        let countOff := sm.usedStateBytes
        let activeOff := countOff + 4
        let dataOff := activeOff + 4 * d.maxCap
        let totalBytes := 4 + 8 * d.maxCap
        { sm with
          pools := sm.pools ++ [{ name := d.name, countOff, activeOff, dataOff, maxCap := d.maxCap, totalBytes }]
          usedStateBytes := countOff + totalBytes }
    | .channelDecl d =>
        match d.dir with
        | .input =>
            let headOff := sm.usedInputBytes
            let dataOff := headOff + 4
            let totalBytes := 4 + 4 * d.cap
            { sm with
              channels := sm.channels ++
                [{ name := d.name, seg := .input, headOff, dataOff, cap := d.cap, totalBytes, dir := .input }]
              usedInputBytes := headOff + totalBytes }
        | .output =>
            let headOff := sm.usedOutputBytes
            let dataOff := headOff + 4
            let totalBytes := 4 + 4 * d.cap
            { sm with
              channels := sm.channels ++
                [{ name := d.name, seg := .output, headOff, dataOff, cap := d.cap, totalBytes, dir := .output }]
              usedOutputBytes := headOff + totalBytes }
    | .cortexDecl d =>
        let stateOff := sm.usedStateBytes
        let tableOff := sm.usedTableBytes
        let hasFormula := d.entries.any fun e =>
          match e with | .formulaSlab _ _ _ _ _ => true | _ => false
        { sm with
          cortices := sm.cortices ++
            [{ name := d.name, stateOff, tableOff, minActive := d.minActive,
               maxActive := d.maxActive, hasFormulaSlab := hasFormula }]
          usedStateBytes := stateOff + 64
          usedTableBytes := tableOff + 64 }
    | .shapeDecl d =>
        let tableOff := sm.usedTableBytes
        { sm with
          shapes := sm.shapes ++ [{ name := d.name, tableOff, brickWords := 16 }]
          usedTableBytes := tableOff + 64 }
    | .stepDecl d =>
        { sm with
          steps := sm.steps ++ [{ name := d.name, arity := d.params.length }] }
    | .lawDecl d =>
        let evalOff := sm.usedEvalBytes
        { sm with
          laws := sm.laws ++ [{ name := d.name, evalOff, isProbe := false }]
          usedEvalBytes := evalOff + 4 }
    | .probeDecl d =>
        let evalOff := sm.usedEvalBytes
        { sm with
          laws := sm.laws ++ [{ name := d.name, evalOff, isProbe := true }]
          usedEvalBytes := evalOff + 4 }
    | _ => sm) base

/-- Deterministic 6-segment 64-byte-aligned `MemoryLayout` synthesis for any `DeclProg`.
    Checks `L.valid` AND `sm.validIn L` (all slots 4-byte aligned, pairwise disjoint, and
    strictly in bounds), setting `scratchBytes := stateBytes` for lossless `prev` snapshots. -/
def layoutOfDecl (p : DeclProg) : Option (MemoryLayout × DeclSlotMap) :=
  match buildDeclEnv p with
  | none => none
  | some env =>
      let sm := buildSlotMap env p
      let stBytes := align64Pos sm.usedStateBytes
      let inBytes := align64Pos sm.usedInputBytes
      let tbBytes := align64Pos sm.usedTableBytes
      let outBytes := align64Pos sm.usedOutputBytes
      let evBytes := align64Pos sm.usedEvalBytes
      let L : MemoryLayout :=
        { stateBytes := stBytes
          inputBytes := inBytes
          tableBytes := tbBytes
          outputBytes := outBytes
          evalBytes := evBytes
          scratchBytes := stBytes
          maxAstNodes := 16384 }
      let slotsOk :=
        spansValidIn 4 L.stateBytes sm.stateSpans &&
        spansValidIn 0 L.inputBytes sm.inputSpans &&
        spansValidIn 0 L.outputBytes sm.outputSpans &&
        spansValidIn 0 L.tableBytes sm.tableSpans &&
        spansValidIn 0 L.evalBytes sm.evalSpans
      if L.valid && slotsOk then some (L, sm) else none

/-- **Phase 24 Theorem 1 (`layoutOfDecl_valid`)**:
    Every `(L, sm)` synthesized by `layoutOfDecl` satisfies:
    1. `L.valid = true` (all 6 segments are positive 64-byte multiples fitting in Wasm32),
    2. `L.scratchBytes = L.stateBytes` (lossless `prev` snapshot mirror),
    3. `sm.validIn L` (every field, entity column, pool, channel, cortex, shape, and law/probe
       slot is 4-byte aligned, strictly inside its segment, and pairwise disjoint from every
       other slot and from the reserved `state[0..4)` tick counter),
    4. `sm.used*Bytes ≤ L.*Bytes` and `0 < L.*Bytes` with `L.*Bytes % 64 = 0`. -/
theorem layoutOfDecl_valid (p : DeclProg) (L : MemoryLayout) (sm : DeclSlotMap)
    (h : layoutOfDecl p = some (L, sm)) :
    L.valid = true ∧ L.scratchBytes = L.stateBytes ∧ sm.validIn L ∧
    sm.usedStateBytes ≤ L.stateBytes ∧ 0 < L.stateBytes ∧ L.stateBytes % 64 = 0 := by
  unfold layoutOfDecl at h
  cases he : buildDeclEnv p with
  | none => simp [he] at h
  | some env =>
      simp only [he] at h
      split at h
      · rename_i hcond
        injection h with hpair
        have hL : L = { stateBytes := align64Pos (buildSlotMap env p).usedStateBytes
                        inputBytes := align64Pos (buildSlotMap env p).usedInputBytes
                        tableBytes := align64Pos (buildSlotMap env p).usedTableBytes
                        outputBytes := align64Pos (buildSlotMap env p).usedOutputBytes
                        evalBytes := align64Pos (buildSlotMap env p).usedEvalBytes
                        scratchBytes := align64Pos (buildSlotMap env p).usedStateBytes
                        maxAstNodes := 16384 } := (Prod.mk.inj hpair).1.symm
        have hsm : sm = buildSlotMap env p := (Prod.mk.inj hpair).2.symm
        subst hL; subst hsm
        simp only [Bool.and_eq_true] at hcond
        refine ⟨hcond.1, rfl,
          ⟨hcond.2.1.1.1.1, hcond.2.1.1.1.2, hcond.2.1.1.2, hcond.2.1.2, hcond.2.2⟩,
          le_align64Pos _, align64Pos_pos _, align64Pos_mod64 _⟩
      · cases h

/-! ## 2. Exact Wrapping 32-Bit Arithmetic, Reserved-Name Hygiene, & Direct `DeclAST` Semantics -/

/-- Compiler-reserved temporary prefix `"__"` forbidden for user identifiers so
    reference `DeclAST` evaluation NEVER collides with lowered temporaries. -/
def isReservedTemp (x : String) : Bool :=
  match x.toList with
  | '_' :: '_' :: _ => true
  | _ => false

/-- Every user binding present in `e1` has the exact same value in `e2`
    (allows `e2` to hold pre-zeroed `CoreFn.locals` and compiler temporaries). -/
def envSubUser (e1 e2 : Env) : Prop :=
  ∀ x v, isReservedTemp x = false → envLookup e1 x = some v → envLookup e2 x = some v

private theorem envSubUser_nil (e : Env) : envSubUser [] e := by
  intro _ _ _ h; cases h

private theorem envSubUser_refl (e : Env) : envSubUser e e := fun _ _ _ h => h

private theorem envSubUser_set_temp {e1 e2 : Env} (h : envSubUser e1 e2)
    (t : String) (ht : isReservedTemp t = true) (v : Val) :
    envSubUser e1 (envSet e2 t v) := by
  intro x vx hx hlu
  have hne : (t == x) = false := by
    cases hb : (t == x) with
    | false => rfl
    | true =>
        have heq := beq_iff_eq.mp hb
        rw [heq] at ht; rw [hx] at ht; cases ht
  have h1 : envLookup (envSet e2 t v) x = envLookup e2 x := by simp [envLookup, envSet, hne]
  rw [h1]
  exact h x vx hx hlu

private theorem envSubUser_set_both {e1 e2 : Env} (h : envSubUser e1 e2)
    (x : String) (v : Val) :
    envSubUser (envSet e1 x v) (envSet e2 x v) := by
  intro y vy hy hlu
  by_cases hxy : (x == y) = true
  · have heq := beq_iff_eq.mp hxy; subst heq
    have h1 : envLookup (envSet e1 x v) x = some v := by simp [envLookup, envSet]
    have h2 : envLookup (envSet e2 x v) x = some v := by simp [envLookup, envSet]
    rw [h1] at hlu; rw [h2]; exact hlu
  · have hxyf : (x == y) = false := Bool.eq_false_iff.mpr hxy
    have h1 : envLookup (envSet e1 x v) y = envLookup e1 y := by simp [envLookup, envSet, hxyf]
    have h2 : envLookup (envSet e2 x v) y = envLookup e2 y := by simp [envLookup, envSet, hxyf]
    rw [h1] at hlu; rw [h2]
    exact h y vy hy hlu

/-- Exact 32-bit wrapping modular addition via `i64` zero-extension (zero saturation!). -/
def declWrapAdd32 (a b : BitVec 128) : BitVec 128 :=
  Val.maskToWidth 32 (evalBinop .i64 .add (Val.maskToWidth 64 a) (Val.maskToWidth 64 b)).1

/-- Exact 32-bit wrapping modular subtraction via `i64` zero-extension (zero saturation!). -/
def declWrapSub32 (a b : BitVec 128) : BitVec 128 :=
  Val.maskToWidth 32 (evalBinop .i64 .sub (Val.maskToWidth 64 a) (Val.maskToWidth 64 b)).1

/-- `CoreExpr` computing exact 32-bit wrapping addition `(a + b) mod 2^32`. -/
def wrapAdd32Expr (a b : CoreExpr) : CoreExpr :=
  .castE .i32 (.binop .i64 .add (.castE .i64 a) (.castE .i64 b))

/-- `CoreExpr` computing exact 32-bit wrapping subtraction `(a - b) mod 2^32`. -/
def wrapSub32Expr (a b : CoreExpr) : CoreExpr :=
  .castE .i32 (.binop .i64 .sub (.castE .i64 a) (.castE .i64 b))

private theorem toIntOf_i64_of_u32 (x : BitVec 128) (hx : x.toNat < 4294967296) :
    Val.toIntOf .i64 (Val.maskToWidth 64 x) = (x.toNat : Int) := by
  unfold Val.toIntOf Val.toSigned Ty.scalarWidth Ty.isSigned
  simp only [show (64 : Nat) ≠ 0 by decide, ↓reduceIte]
  unfold Val.maskToWidth
  simp only [BitVec.toNat_ofNat]
  rw [Nat.mod_eq_of_lt (by omega : x.toNat < 2 ^ 64),
      Nat.mod_eq_of_lt (by omega : x.toNat < 2 ^ 128),
      Nat.mod_eq_of_lt (by omega : x.toNat < 2 ^ 64),
      Nat.mod_eq_of_lt (by omega : x.toNat < 2 ^ 128)]
  have hlt : x.toNat < 2 ^ (64 - 1) := by omega
  simp only [hlt, ↓reduceIte]

/-- Exact modular arithmetic theorem: `declWrapAdd32` on 32-bit values equals
    `(a + b) mod 2^32`, matching `WgslWriteOp.atomicU32Add` bit-for-bit! -/
theorem declWrapAdd32_toNat (a b : BitVec 128)
    (ha : a.toNat < 4294967296) (hb : b.toNat < 4294967296) :
    (declWrapAdd32 a b).toNat = (a.toNat + b.toNat) % 4294967296 := by
  unfold declWrapAdd32 evalBinop satAdd
  simp only [Ty.scalarWidth, Ty.isSigned, Ty.isScalar, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  rw [toIntOf_i64_of_u32 a ha, toIntOf_i64_of_u32 b hb]
  unfold clampPack Val.maskToWidth
  simp only [show (64 : Nat) ≠ 0 by decide, ↓reduceIte, BitVec.toNat_ofNat, BitVec.toNat_ofInt]
  have hmin : min (2 ^ (64 - 1) - 1 : Int) ((a.toNat : Int) + (b.toNat : Int)) = (a.toNat : Int) + (b.toNat : Int) := by omega
  have hmax : max (-(2 ^ (64 - 1) : Int)) ((a.toNat : Int) + (b.toNat : Int)) = (a.toNat : Int) + (b.toNat : Int) := by omega
  rw [hmin, hmax]
  have heq : (((a.toNat : Int) + (b.toNat : Int)) % ((2 ^ 64 : Nat) : Int)).toNat = a.toNat + b.toNat := by omega
  rw [heq, Nat.mod_eq_of_lt (by omega : a.toNat + b.toNat < 2 ^ 128),
      Nat.mod_eq_of_lt (by omega : (a.toNat + b.toNat) % 2 ^ 32 < 2 ^ 128)]

/-- Exact modular arithmetic theorem: `declWrapSub32` on 32-bit values equals
    `(a + (2^32 - b)) mod 2^32`, matching `WgslWriteOp.atomicU32Add` with negated delta! -/
theorem declWrapSub32_toNat (a b : BitVec 128)
    (ha : a.toNat < 4294967296) (hb : b.toNat < 4294967296) :
    (declWrapSub32 a b).toNat = (a.toNat + (4294967296 - b.toNat)) % 4294967296 := by
  unfold declWrapSub32 evalBinop satSub
  simp only [Ty.scalarWidth, Ty.isSigned, Ty.isScalar, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  rw [toIntOf_i64_of_u32 a ha, toIntOf_i64_of_u32 b hb]
  unfold clampPack Val.maskToWidth
  simp only [show (64 : Nat) ≠ 0 by decide, ↓reduceIte, BitVec.toNat_ofNat, BitVec.toNat_ofInt]
  have hmin : min (2 ^ (64 - 1) - 1 : Int) ((a.toNat : Int) - (b.toNat : Int)) = (a.toNat : Int) - (b.toNat : Int) := by omega
  have hmax : max (-(2 ^ (64 - 1) : Int)) ((a.toNat : Int) - (b.toNat : Int)) = (a.toNat : Int) - (b.toNat : Int) := by omega
  rw [hmin, hmax]
  by_cases hlt : a.toNat < b.toNat
  · have heq : (((a.toNat : Int) - (b.toNat : Int)) % ((2 ^ 64 : Nat) : Int)).toNat = 2 ^ 64 + a.toNat - b.toNat := by omega
    rw [heq, Nat.mod_eq_of_lt (by omega : 2 ^ 64 + a.toNat - b.toNat < 2 ^ 128),
        Nat.mod_eq_of_lt (by omega : (2 ^ 64 + a.toNat - b.toNat) % 2 ^ 32 < 2 ^ 128)]
    have hsplit : 2 ^ 64 + a.toNat - b.toNat = (a.toNat + (4294967296 - b.toNat)) + (2 ^ 32 - 1) * 4294967296 := by omega
    rw [hsplit, show (2 ^ 32 : Nat) = 4294967296 by rfl, Nat.add_mul_mod_self_right]
  · have heq : (((a.toNat : Int) - (b.toNat : Int)) % ((2 ^ 64 : Nat) : Int)).toNat = a.toNat - b.toNat := by omega
    rw [heq, Nat.mod_eq_of_lt (by omega : a.toNat - b.toNat < 2 ^ 128),
        Nat.mod_eq_of_lt (by omega : (a.toNat - b.toNat) % 2 ^ 32 < 2 ^ 128)]
    have hsplit : a.toNat + (4294967296 - b.toNat) = (a.toNat - b.toNat) + 1 * 4294967296 := by omega
    rw [hsplit, show (2 ^ 32 : Nat) = 4294967296 by rfl, Nat.add_mul_mod_self_right]

/-- **Flux Conservation & Atomic Parity Theorem (`flux_wrap32_matches_atomicU32Add`)**:
    For ANY 32-bit cell values `vu`, `vv` and flux `q`:
    1. Lowered `flux` updates `vu' = declWrapSub32 vu q` and `vv' = declWrapAdd32 vv q` match
       `WgslWriteOp.atomicU32Add` with `negQ = (2^32 - q) mod 2^32` and `+q` mod `2^32` bit-for-bit;
    2. Total 32-bit modular sum `(vu' + vv') mod 2^32 = (vu + vv) mod 2^32` (EXACT zero drift,
       even across `INT32_MAX`/`INT32_MIN` boundaries!);
    3. `shear +=` (`declWrapAdd32`) is a 100% exact bijection with inverse `declWrapSub32`. -/
theorem flux_wrap32_matches_atomicU32Add (vu vv q : BitVec 128)
    (hu : vu.toNat < 4294967296) (hv : vv.toNat < 4294967296) (hq : q.toNat < 4294967296) :
    let vu' := declWrapSub32 vu q
    let vv' := declWrapAdd32 vv q
    let negQ := (4294967296 - q.toNat % 4294967296) % 4294967296
    vu'.toNat = (vu.toNat + negQ) % 4294967296 ∧
    vv'.toNat = (vv.toNat + q.toNat) % 4294967296 ∧
    (vu'.toNat + vv'.toNat) % 4294967296 = (vu.toNat + vv.toNat) % 4294967296 ∧
    (declWrapSub32 (declWrapAdd32 vu q) q).toNat = vu.toNat := by
  dsimp only
  have hsub := declWrapSub32_toNat vu q hu hq
  have hadd := declWrapAdd32_toNat vv q hv hq
  have haddU := declWrapAdd32_toNat vu q hu hq
  have haddUlt : (declWrapAdd32 vu q).toNat < 4294967296 := by rw [haddU]; exact Nat.mod_lt _ (by decide)
  have hinv := declWrapSub32_toNat (declWrapAdd32 vu q) q haddUlt hq
  rw [hsub, hadd, hinv, haddU]
  generalize huN : vu.toNat = u at hu ⊢
  generalize hvN : vv.toNat = v at hv ⊢
  generalize hqN : q.toNat = k at hq ⊢
  refine ⟨?_, rfl, ?_, ?_⟩
  · rw [Nat.mod_eq_of_lt hq]
    by_cases hk0 : k = 0
    · subst hk0; simp [Nat.mod_eq_of_lt hu]
    · rw [Nat.mod_eq_of_lt (by omega : 4294967296 - k < 4294967296)]
  · rw [Nat.add_mod, Nat.mod_mod, Nat.mod_mod, ← Nat.add_mod]
    have hsum : (u + (4294967296 - k)) + (v + k) = (u + v) + 1 * 4294967296 := by omega
    rw [hsum, Nat.add_mul_mod_self_right]
  · rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
    have hsum : u + k + (4294967296 - k) = u + 1 * 4294967296 := by omega
    rw [hsum, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hu]

/-- Normalize an `i32` scalar to canonical boolean `0`/`1` (`a != 0`) for logical `&&`/`||`. -/
def declBoolNorm (a : BitVec 128) : BitVec 128 :=
  (evalBinop .i32 .ne a 0).1

/-- Map non-logical declarative binary operators to `CoreAST.BinOp`. -/
def declBinOpToCore : DeclBinOp → BinOp
  | .add => .add
  | .sub => .sub
  | .mul => .mul
  | .div => .div
  | .mod => .rem
  | .bitAnd => .band
  | .bitOr => .bor
  | .bitXor => .bxor
  | .shl => .shl
  | .shr => .shr
  | .eq => .eq
  | .ne => .ne
  | .lt => .lt
  | .le => .le
  | .gt => .gt
  | .ge => .ge
  | .and => .band
  | .or => .bor
  | .diff => .sub
  | .at => .add

/-- Map declarative unary operators (`neg`, `bitNot`, `not`) to `CoreAST.UnOp`. -/
def declUnOpToCore : DeclUnOp → UnOp
  | .neg => .neg
  | .bitNot => .bnot
  | .not => .lnot
  | .prev => .neg
  | .hold => .neg

/-- Direct 4-byte little-endian `i32` read from a `Mem` segment. -/
def declReadI32 (mem : Mem) (seg : Segment) (off : Nat) : Option (BitVec 128) :=
  let bs := byteList (getSeg mem seg)
  if off + 4 ≤ bs.length then
    some (decodeScalar .i32 (ofBytesList ((bs.drop off).take 4)))
  else none

/-- Direct 4-byte little-endian `i32` write to a `Mem` segment. -/
def declWriteI32 (mem : Mem) (seg : Segment) (off : Nat) (v : BitVec 128) : Option Mem :=
  let bs := byteList (getSeg mem seg)
  if off + 4 ≤ bs.length then
    let enc := byteList (encodeScalar .i32 v)
    let newBs := bs.take off ++ enc ++ bs.drop (off + 4)
    some (setSeg mem seg (ofBytesList newBs))
  else none

/-- Power-of-two cardinality check (`1 ≤ n ≤ 2^30` and `n & (n - 1) = 0`),
    allowing modulo clamping by `n` to compile to a single `i32.and (n - 1)`
    instead of a software Euclidean division loop in `AuditWasm`/`AuditWGSL`. -/
def isPow2U31 (n : Nat) : Bool :=
  0 < n && n ≤ 1073741824 && (n &&& (n - 1)) == 0

/-- Direct index clamp into `[0, card)`: bitwise mask `x & (card - 1)` when `card`
    is a power of two, otherwise `(x & 0x7FFFFFFF) % card`. -/
def declClampIdx (card : Nat) (x : BitVec 128) : BitVec 128 :=
  if isPow2U31 card then
    (evalBinop .i32 .band x (Val.maskToWidth 32 (BitVec.ofNat 128 (card - 1)))).1
  else
    let nonneg := (evalBinop .i32 .band x (Val.maskToWidth 32 (BitVec.ofNat 128 0x7FFFFFFF))).1
    (evalBinop .i32 .rem nonneg (Val.maskToWidth 32 (BitVec.ofNat 128 card))).1

/-- Compute the clamped element byte offset `baseOff + 4 * declClampIdx card idx`. -/
def declElemByteOff (baseOff card : Nat) (idx : BitVec 128) : BitVec 128 :=
  let clamped := declClampIdx card idx
  let scaled := (evalBinop .i32 .mul clamped (Val.maskToWidth 32 (BitVec.ofNat 128 4))).1
  (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 baseOff)) scaled).1

/-- Exact `i32` absolute value matching `if x < 0 then -x else x`. -/
def declAbsI32 (x : BitVec 128) : BitVec 128 :=
  if (evalBinop .i32 .lt x 0).1 != 0 then (evalUnop .i32 .neg x).1 else x

/-- Exact `i32` minimum (`ShapeExpr` CSG union `|`). -/
def declMinI32 (a b : BitVec 128) : BitVec 128 :=
  if (evalBinop .i32 .lt a b).1 != 0 then a else b

/-- Exact `i32` maximum (`ShapeExpr` CSG intersection `&`). -/
def declMaxI32 (a b : BitVec 128) : BitVec 128 :=
  if (evalBinop .i32 .gt a b).1 != 0 then a else b

/-- Direct reference operational semantics for `ShapeExpr` on `DeclAST`:
    - `box(x,y,z)`: `|p| - (x + y + z)` (negative inside, 0 on boundary, positive outside)
    - `sphere(r)`: `|p| - r`
    - `a | b` (`unionS`): `min(a, b)`
    - `a & b` (`interS`): `max(a, b)`
    - `a \ b` (`diffS`): `max(a, -b)`
    - `s @ move(x,y,z)`: evaluate `s` at `p - (x + y + z)`
    - `s @ rep(rx,ry,rz)`: evaluate `s` at `declClampIdx (rx + ry + rz + 1) p` -/
def evalDeclShapeExpr (lets : Env) (pVal : BitVec 128) : ShapeExpr → Option (BitVec 128)
  | .boxS x y z =>
      let ab := declAbsI32 pVal
      some (evalBinop .i32 .sub ab (Val.maskToWidth 32 (BitVec.ofNat 128 (x + y + z)))).1
  | .sphereS r =>
      let ab := declAbsI32 pVal
      some (evalBinop .i32 .sub ab (Val.maskToWidth 32 (BitVec.ofNat 128 r))).1
  | .varS nm => (envLookup lets nm).bind scalarOf
  | .unionS a b =>
      match evalDeclShapeExpr lets pVal a, evalDeclShapeExpr lets pVal b with
      | some da, some db => some (declMinI32 da db)
      | _, _ => none
  | .interS a b =>
      match evalDeclShapeExpr lets pVal a, evalDeclShapeExpr lets pVal b with
      | some da, some db => some (declMaxI32 da db)
      | _, _ => none
  | .diffS a b =>
      match evalDeclShapeExpr lets pVal a, evalDeclShapeExpr lets pVal b with
      | some da, some db => some (declMaxI32 da (evalUnop .i32 .neg db).1)
      | _, _ => none
  | .moveS s x y z =>
      let p' := (evalBinop .i32 .sub pVal (Val.maskToWidth 32 (BitVec.ofInt 128 (x + y + z)))).1
      evalDeclShapeExpr lets p' s
  | .repS s rx ry rz =>
      let p' := declClampIdx (rx + ry + rz + 1) pVal
      evalDeclShapeExpr lets p' s

/-- Evaluate the `let` bindings of a `ShapeDecl` in declaration order. -/
def evalDeclShapeLets (pVal : BitVec 128) : List (String × ShapeExpr) → Env → Option Env
  | [], env => some env
  | (nm, e) :: rest, env =>
      match evalDeclShapeExpr env pVal e with
      | none => none
      | some v => evalDeclShapeLets pVal rest (envSet env nm (.scalar v))

/-- Direct reference operational evaluator for a `ShapeDecl` honoring `d.evalArg`. -/
def evalDeclShape (d : ShapeDecl) (pVal : BitVec 128) : Option (BitVec 128) :=
  let env0 := envSet [] d.paramName (.scalar pVal)
  match evalDeclShapeLets pVal d.lets env0 with
  | none => none
  | some env1 =>
      match (envLookup env1 d.evalArg).bind scalarOf with
      | none => none
      | some pv => evalDeclShapeExpr env1 pv d.body

/-- Check whether a `DeclExpr` is directly expressible as a single pure `CoreExpr`. -/
def declExprIsPureCore (sm : DeclSlotMap) : DeclExpr → Bool
  | .lit _ | .boolLit _ | .strLit _ | .var _ => true
  | .vec3Lit x y z =>
      declExprIsPureCore sm x && declExprIsPureCore sm y && declExprIsPureCore sm z
  | .binop _ a b => declExprIsPureCore sm a && declExprIsPureCore sm b
  | .unop _ a => declExprIsPureCore sm a
  | .indexGet base idx => (sm.lookupField base).isSome && declExprIsPureCore sm idx
  | .entityField base idx fld => (sm.lookupEntityField base fld).isSome && declExprIsPureCore sm idx
  | .fieldGet b _ => declExprIsPureCore sm b
  | .sliceAll base fld => (sm.lookupEntityField base fld).isSome
  | _ => false

/-- Evaluate a `DeclBinOp` directly on `i32` scalars (normalizing operands for `&&`/`||`). -/
def evalDeclBinOp (op : DeclBinOp) (va vb : BitVec 128) : BitVec 128 :=
  match op with
  | .and => (evalBinop .i32 .band (declBoolNorm va) (declBoolNorm vb)).1
  | .or => (evalBinop .i32 .bor (declBoolNorm va) (declBoolNorm vb)).1
  | _ => (evalBinop .i32 (declBinOpToCore op) va vb).1

/-- Evaluate a `SoacOp` accumulator combine directly on `i32` scalars (exact `min`/`max` included). -/
def evalDeclSoacOp (op : SoacOp) (acc v : BitVec 128) : BitVec 128 :=
  match op with
  | .add => (evalBinop .i32 .add acc v).1
  | .xor => (evalBinop .i32 .bxor acc v).1
  | .bitAnd => (evalBinop .i32 .band acc v).1
  | .bitOr => (evalBinop .i32 .bor acc v).1
  | .min => declMinI32 acc v
  | .max => declMaxI32 acc v
  | .sub => (evalBinop .i32 .sub acc v).1

/-- Direct reference operational evaluator for pure/memory `DeclExpr`s on `DeclAST`. -/
def evalDeclExpr (sm : DeclSlotMap) (vars : Env) (mem : Mem) (inPrev : Bool) :
    DeclExpr → Option (BitVec 128)
  | .lit n => some (Val.maskToWidth 32 (BitVec.ofNat 128 n))
  | .boolLit b => some (if b then 1 else 0)
  | .strLit _ => some 0
  | .var x =>
      match sm.lookupInitialFieldConst x with
      | some c => some (Val.maskToWidth 32 (BitVec.ofNat 128 c))
      | none => (envLookup vars x).bind scalarOf
  | .vec3Lit x y z =>
      match evalDeclExpr sm vars mem inPrev x,
            evalDeclExpr sm vars mem inPrev y,
            evalDeclExpr sm vars mem inPrev z with
      | some vx, some vy, some vz =>
          let s1 := (evalBinop .i32 .add vx vy).1
          some (evalBinop .i32 .add s1 vz).1
      | _, _, _ => none
  | .binop op a b =>
      match evalDeclExpr sm vars mem inPrev a, evalDeclExpr sm vars mem inPrev b with
      | some va, some vb => some (evalDeclBinOp op va vb)
      | _, _ => none
  | .unop .prev a => evalDeclExpr sm vars mem true a
  | .unop .hold a => evalDeclExpr sm vars mem false a
  | .unop op a =>
      (evalDeclExpr sm vars mem inPrev a).map (fun va => (evalUnop .i32 (declUnOpToCore op) va).1)
  | .indexGet base idx =>
      match sm.lookupField base, evalDeclExpr sm vars mem inPrev idx with
      | some fs, some vi =>
          let boff := declElemByteOff fs.off fs.card vi
          declReadI32 mem (if inPrev then .scratch else .state) boff.toNat
      | _, _ => none
  | .entityField base idx fld =>
      match sm.lookupEntityField base fld, evalDeclExpr sm vars mem inPrev idx with
      | some efs, some vi =>
          let boff := declElemByteOff efs.off efs.card vi
          declReadI32 mem (if inPrev then .scratch else .state) boff.toNat
      | _, _ => none
  | .fieldGet b _ => evalDeclExpr sm vars mem inPrev b
  | .sliceAll base fld =>
      match sm.lookupEntityField base fld with
      | some efs => declReadI32 mem (if inPrev then .scratch else .state) efs.off
      | none => none
  | _ => none

/-- Look up a declared `ShapeDecl` by name in `DeclProg`. -/
def lookupDeclShape (p : DeclProg) (nm : String) : Option ShapeDecl :=
  p.items.findSome? fun it => match it with | .shapeDecl d => if d.name == nm then some d else none | _ => none

/-- Look up a declared `StepDecl` by name in `DeclProg`. -/
def lookupDeclStep (p : DeclProg) (nm : String) : Option StepDecl :=
  p.items.findSome? fun it => match it with | .stepDecl d => if d.name == nm then some d else none | _ => none

/-- Compute exact `sheaf_h1` coboundary discrepancy over entity column `en[u].fld`
    with neighbor radius `rad` (`0` iff all neighbor pairs agree, nonzero iff any disagree). -/
def evalDeclSheafH1 (mem : Mem) (inPrev : Bool) (off card rad : Nat) : Nat → Nat → BitVec 128 → Option (BitVec 128)
  | 0, _, acc => some acc
  | rem + 1, u, acc =>
      let uBv := Val.maskToWidth 32 (BitVec.ofNat 128 u)
      let rawV := (evalBinop .i32 .add uBv (Val.maskToWidth 32 (BitVec.ofNat 128 rad))).1
      let vBv := declClampIdx card rawV
      let seg := if inPrev then Segment.scratch else Segment.state
      match declReadI32 mem seg (declElemByteOff off card uBv).toNat,
            declReadI32 mem seg (declElemByteOff off card vBv).toNat with
      | some bu, some bv =>
          let diff := (evalBinop .i32 .bxor bu bv).1
          let acc' := (evalBinop .i32 .bor acc diff).1
          evalDeclSheafH1 mem inPrev off card rad rem (u + 1) acc'
      | _, _ => none

def evalDeclExprListAux (evalOne : DeclExpr → Option (BitVec 128)) :
    List DeclExpr → Option (List (BitVec 128))
  | [] => some []
  | a :: rest =>
      match evalOne a, evalDeclExprListAux evalOne rest with
      | some va, some vs => some (va :: vs)
      | _, _ => none

def evalDeclRepeatLoop (step : BitVec 128 → Option (BitVec 128)) :
    Nat → BitVec 128 → Option (BitVec 128)
  | 0, a => some a
  | n + 1, a => match step a with | none => none | some a' => evalDeclRepeatLoop step n a'

def evalDeclFoldLoop (step : Nat → BitVec 128 → Option (BitVec 128)) :
    Nat → Nat → BitVec 128 → Option (BitVec 128)
  | 0, _, a => some a
  | n + 1, i, a => match step i a with | none => none | some a' => evalDeclFoldLoop step n (i + 1) a'

def evalDeclArmsAux (sm : DeclSlotMap) (vs : BitVec 128)
    (evalBody : Env → DeclExpr → Option (BitVec 128)) (vars : Env) :
    List (DeclPat × DeclExpr) → Option (BitVec 128)
  | [] => some 0
  | (pat, body) :: rest =>
      match pat with
      | .wild => evalBody vars body
      | .lit k =>
          if (evalBinop .i32 .eq vs (Val.maskToWidth 32 (BitVec.ofNat 128 k))).1 != 0 then
            evalBody vars body
          else evalDeclArmsAux sm vs evalBody vars rest
      | .boolLit b =>
          if (evalBinop .i32 .eq vs (if b then 1 else 0)).1 != 0 then
            evalBody vars body
          else evalDeclArmsAux sm vs evalBody vars rest
      | .variant vNm bind? =>
          let tag := (sm.lookupVariantTag vNm).getD 0
          if (evalBinop .i32 .eq vs (Val.maskToWidth 32 (BitVec.ofNat 128 tag))).1 != 0 then
            let vars' := match bind? with
              | none => vars
              | some nm => envSet vars nm (.scalar vs)
            evalBody vars' body
          else evalDeclArmsAux sm vs evalBody vars rest

/-- Full fuel-bounded direct operational evaluator for ANY `DeclExpr` (including `let`,
    `if`, `match` with enum variant tags, `repeat`, `fold`, `forExpr`, `soacMap`,
    `soacReduce`, `soacScan`, `sheaf_h1`, `abs`/`min`/`max`, and `.call` to declared
    `shape` and `step` functions). Uses ZERO compiler temporaries in `vars`! -/
def evalDeclExprFull (p : DeclProg) (sm : DeclSlotMap) :
    Nat → Bool → Env → Mem → DeclExpr → Option (BitVec 128)
  | 0, _, _, _, _ => none
  | fuel + 1, inPrev, vars, mem, e =>
      if declExprIsPureCore sm e then evalDeclExpr sm vars mem inPrev e
      else
        match e with
        | .letE x rhs body =>
            match evalDeclExprFull p sm fuel inPrev vars mem rhs with
            | none => none
            | some vr => evalDeclExprFull p sm fuel inPrev (envSet vars x (.scalar vr)) mem body
        | .ifE c t f =>
            match evalDeclExprFull p sm fuel inPrev vars mem c with
            | none => none
            | some vc =>
                if vc != 0 then evalDeclExprFull p sm fuel inPrev vars mem t
                else evalDeclExprFull p sm fuel inPrev vars mem f
        | .matchE scrut arms =>
            match evalDeclExprFull p sm fuel inPrev vars mem scrut with
            | none => none
            | some vs =>
                evalDeclArmsAux sm vs (fun vEnv b => evalDeclExprFull p sm fuel inPrev vEnv mem b) vars arms
        | .repeatE k acc init body =>
            match evalDeclExprFull p sm fuel inPrev vars mem init with
            | none => none
            | some v0 =>
                evalDeclRepeatLoop (fun a => evalDeclExprFull p sm fuel inPrev (envSet vars acc (.scalar a)) mem body) k v0
        | .foldE v dom acc init body =>
            let card := (sm.domainCard dom).getD 1
            match evalDeclExprFull p sm fuel inPrev vars mem init with
            | none => none
            | some v0 =>
                evalDeclFoldLoop (fun i a =>
                  let env' := envSet (envSet vars acc (.scalar a)) v
                    (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i)))
                  evalDeclExprFull p sm fuel inPrev env' mem body) card 0 v0
        | .forExpr v dom body | .soacMap v dom body =>
            let card := (sm.domainCard dom).getD 1
            evalDeclFoldLoop (fun i a =>
              let env' := envSet vars v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i)))
              (evalDeclExprFull p sm fuel inPrev env' mem body).map (fun b => (evalBinop .i32 .add a b).1)) card 0 0
        | .soacReduce op init (.forExpr v dom body) | .soacReduce op init (.soacMap v dom body)
        | .soacScan op init (.forExpr v dom body) | .soacScan op init (.soacMap v dom body) =>
            let card := (sm.domainCard dom).getD 1
            match evalDeclExprFull p sm fuel inPrev vars mem init with
            | none => none
            | some v0 =>
                evalDeclFoldLoop (fun i a =>
                  let env' := envSet vars v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i)))
                  (evalDeclExprFull p sm fuel inPrev env' mem body).map (evalDeclSoacOp op a)) card 0 v0
        | .soacReduce op init src | .soacScan op init src =>
            match evalDeclExprFull p sm fuel inPrev vars mem init,
                  evalDeclExprFull p sm fuel inPrev vars mem src with
            | some vi, some vs => some (evalDeclSoacOp op vi vs)
            | _, _ => none
        | .binop op a b =>
            match evalDeclExprFull p sm fuel inPrev vars mem a,
                  evalDeclExprFull p sm fuel inPrev vars mem b with
            | some va, some vb => some (evalDeclBinOp op va vb)
            | _, _ => none
        | .unop .prev a => evalDeclExprFull p sm fuel true vars mem a
        | .unop .hold a => evalDeclExprFull p sm fuel false vars mem a
        | .unop op a =>
            (evalDeclExprFull p sm fuel inPrev vars mem a).map
              (fun va => (evalUnop .i32 (declUnOpToCore op) va).1)
        | .vec3Lit x y z =>
            match evalDeclExprFull p sm fuel inPrev vars mem x,
                  evalDeclExprFull p sm fuel inPrev vars mem y,
                  evalDeclExprFull p sm fuel inPrev vars mem z with
            | some vx, some vy, some vz =>
                some (evalBinop .i32 .add (evalBinop .i32 .add vx vy).1 vz).1
            | _, _, _ => none
        | .call fn args =>
            if fn == "sheaf_h1" then
              match args with
              | [.sliceAll en fld, .var edgeDom] =>
                  match sm.lookupEntityField en fld, sm.neighborBaseOf edgeDom with
                  | some efs, some (_, rad) =>
                      evalDeclSheafH1 mem inPrev efs.off efs.card rad efs.card 0 0
                  | _, _ => none
              | _ => none
            else if fn == "abs" then
              match args with
              | [a] => (evalDeclExprFull p sm fuel inPrev vars mem a).map declAbsI32
              | _ => none
            else if fn == "min" then
              match args with
              | [a, b] =>
                  match evalDeclExprFull p sm fuel inPrev vars mem a,
                        evalDeclExprFull p sm fuel inPrev vars mem b with
                  | some va, some vb => some (declMinI32 va vb)
                  | _, _ => none
              | _ => none
            else if fn == "max" then
              match args with
              | [a, b] =>
                  match evalDeclExprFull p sm fuel inPrev vars mem a,
                        evalDeclExprFull p sm fuel inPrev vars mem b with
                  | some va, some vb => some (declMaxI32 va vb)
                  | _, _ => none
              | _ => none
            else
              match lookupDeclShape p fn with
              | some sd =>
                  match args with
                  | [] => none
                  | a0 :: rest =>
                      match rest with
                      | [] =>
                          match evalDeclExprFull p sm fuel inPrev vars mem a0 with
                          | some va => evalDeclShape sd va
                          | none => none
                      | _ :: _ => none
              | none =>
                  match lookupDeclStep p fn with
                  | some st =>
                      if args.length != st.params.length then none
                      else
                        match evalDeclExprListAux (evalDeclExprFull p sm fuel inPrev vars mem) args with
                        | none => none
                        | some vals =>
                            let callEnv := (st.params.zip vals).map (fun pr => (pr.1.1, Val.scalar pr.2))
                            evalDeclExprFull p sm fuel false callEnv mem st.body
                  | none => none
        | _ => none

/-- Generic counted-loop helper `i = cur, cur+1, ..., cur+rem-1` on `DeclAST`
    (stores ONLY the user loop variable `iterVar` in `env`). -/
def evalDeclCountLoop (bodyStep : Nat → Env → Mem → Option (Env × Mem))
    (iterVar : String) : Nat → Nat → Env → Mem → Option (Env × Mem)
  | 0, _, env, mem => some (env, mem)
  | rem + 1, cur, env, mem =>
      match bodyStep cur env mem with
      | none => none
      | some (env1, mem1) =>
          let nextVal := (evalBinop .i32 .add
            (Val.maskToWidth 32 (BitVec.ofNat 128 cur))
            (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1
          evalDeclCountLoop bodyStep iterVar rem (cur + 1)
            (envSet env1 iterVar (.scalar nextVal)) mem1

/-- Direct `prev` state snapshot: copies `nWords` 4-byte `i32` words from `state` to `scratch`
    without polluting user `Env` with any compiler temporary! -/
def evalDeclCopyStateToScratch : Nat → Nat → Mem → Option Mem
  | 0, _, mem => some mem
  | rem + 1, cur, mem =>
      let boff := (evalBinop .i32 .mul (Val.maskToWidth 32 (BitVec.ofNat 128 cur))
        (Val.maskToWidth 32 (BitVec.ofNat 128 4))).1
      match declReadI32 mem .state boff.toNat with
      | none => none
      | some v =>
          match declWriteI32 mem .scratch boff.toNat v with
          | none => none
          | some m2 => evalDeclCopyStateToScratch rem (cur + 1) m2

-- Check whether a `DeclExpr` or `DynStmt` references `prev` anywhere inside it.
mutual
def exprUsesPrev : DeclExpr → Bool
  | .unop .prev _ => true
  | .unop _ a => exprUsesPrev a
  | .binop _ a b => exprUsesPrev a || exprUsesPrev b
  | .vec3Lit x y z => exprUsesPrev x || exprUsesPrev y || exprUsesPrev z
  | .indexGet _ i => exprUsesPrev i
  | .entityField _ i _ => exprUsesPrev i
  | .fieldGet b _ => exprUsesPrev b
  | .letE _ rhs body => exprUsesPrev rhs || exprUsesPrev body
  | .ifE c t e => exprUsesPrev c || exprUsesPrev t || exprUsesPrev e
  | .matchE s arms => exprUsesPrev s || armsUsePrev arms
  | .repeatE _ _ init body => exprUsesPrev init || exprUsesPrev body
  | .foldE _ _ _ init body => exprUsesPrev init || exprUsesPrev body
  | .forExpr _ _ body => exprUsesPrev body
  | .soacMap _ _ body => exprUsesPrev body
  | .soacReduce _ init src => exprUsesPrev init || exprUsesPrev src
  | .soacScan _ init src => exprUsesPrev init || exprUsesPrev src
  | .soacScatter _ _ i v => exprUsesPrev i || exprUsesPrev v
  | .call _ args => exprListUsesPrev args
  | _ => false

def exprListUsesPrev : List DeclExpr → Bool
  | [] => false
  | e :: rest => exprUsesPrev e || exprListUsesPrev rest

def armsUsePrev : List (DeclPat × DeclExpr) → Bool
  | [] => false
  | (_, e) :: rest => exprUsesPrev e || armsUsePrev rest
end

mutual
def dynStmtNeedsSnapshot : DynStmt → Bool
  | .letS _ e => exprUsesPrev e
  | .shear _ _ rhs => exprUsesPrev rhs
  | .flux _ _ _ q => exprUsesPrev q
  | .forEach _ _ body => dynStmtsNeedsSnapshot body
  | .forEdge _ _ _ body => dynStmtsNeedsSnapshot body
  | .spawn _ init => exprUsesPrev init
  | .pushChan _ v => exprUsesPrev v
  | _ => false

def dynStmtsNeedsSnapshot : List DynStmt → Bool
  | [] => false
  | s :: rest => dynStmtNeedsSnapshot s || dynStmtsNeedsSnapshot rest
end

-- Direct `DeclAST` operational semantics for `DynStmt` and `List DynStmt`
-- (100% free of compiler temporaries in `env`; exact wrapping 32-bit `shear +=` & `flux`;
-- real active-bitmask `pool` with non-negative `retire`; real ring-buffer `channel` `headOff`).
mutual
def evalDeclDynStmt (p : DeclProg) (sm : DeclSlotMap) (exprFuel : Nat) (env : Env) (mem : Mem) :
    DynStmt → Option (Env × Mem)
  | .letS x e =>
      (evalDeclExprFull p sm exprFuel false env mem e).map (fun v => (envSet env x (.scalar v), mem))
  | .shear tgt op rhs =>
      let applyShear (old delta : BitVec 128) : BitVec 128 :=
        match op with
        | .addEq => declWrapAdd32 old delta
        | .xorEq => (evalBinop .i32 .bxor old delta).1
      match tgt with
      | .varT v =>
          match (envLookup env v).bind scalarOf, evalDeclExprFull p sm exprFuel false env mem rhs with
          | some old, some delta =>
              some (envSet env v (.scalar (applyShear old delta)), mem)
          | _, _ => none
      | .fieldT f idxVar =>
          match sm.lookupField f, (envLookup env idxVar).bind scalarOf,
                evalDeclExprFull p sm exprFuel false env mem rhs with
          | some fs, some vi, some delta =>
              let boff := declElemByteOff fs.off fs.card vi
              match declReadI32 mem .state boff.toNat with
              | none => none
              | some old =>
                  (declWriteI32 mem .state boff.toNat (applyShear old delta)).map (fun m2 => (env, m2))
          | _, _, _ => none
      | .entityT en idxVar fld =>
          match sm.lookupEntityField en fld, (envLookup env idxVar).bind scalarOf,
                evalDeclExprFull p sm exprFuel false env mem rhs with
          | some efs, some vi, some delta =>
              let boff := declElemByteOff efs.off efs.card vi
              match declReadI32 mem .state boff.toNat with
              | none => none
              | some old =>
                  (declWriteI32 mem .state boff.toNat (applyShear old delta)).map (fun m2 => (env, m2))
          | _, _, _ => none
  | .flux f u v q =>
      match sm.lookupField f, (envLookup env u).bind scalarOf, (envLookup env v).bind scalarOf,
            evalDeclExprFull p sm exprFuel false env mem q with
      | some fs, some vu, some vv, some qv =>
          let offU := declElemByteOff fs.off fs.card vu
          match declReadI32 mem .state offU.toNat with
          | none => none
          | some oldU =>
              let newU := declWrapSub32 oldU qv
              match declWriteI32 mem .state offU.toNat newU with
              | none => none
              | some m1 =>
                  let offV := declElemByteOff fs.off fs.card vv
                  match declReadI32 m1 .state offV.toNat with
                  | none => none
                  | some oldV =>
                      let newV := declWrapAdd32 oldV qv
                      (declWriteI32 m1 .state offV.toNat newV).map (fun m2 => (env, m2))
      | _, _, _, _ => none
  | .forEach v dom body =>
      match sm.domainCard dom with
      | none => none
      | some card =>
          let env0 := envSet env v (.scalar 0)
          evalDeclCountLoop (fun _ e m => evalDeclDynStmts p sm exprFuel e m body) v card 0 env0 mem
  | .forEdge u v dom body =>
      match sm.neighborBaseOf dom with
      | none => none
      | some (base, rad) =>
          match sm.domainCard base with
          | none => none
          | some card =>
              let env0 := envSet env u (.scalar 0)
              evalDeclCountLoop (fun ui e m =>
                let rawV := (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 ui))
                  (Val.maskToWidth 32 (BitVec.ofNat 128 rad))).1
                let vi := declClampIdx card rawV
                evalDeclDynStmts p sm exprFuel (envSet e v (.scalar vi)) m body) u card 0 env0 mem
  | .spawn poolNm init =>
      match sm.lookupPool poolNm, evalDeclExprFull p sm exprFuel false env mem init with
      | some ps, some v =>
          match declReadI32 mem .state ps.countOff with
          | none => none
          | some cnt =>
              let actOff := declElemByteOff ps.activeOff ps.maxCap cnt
              let dataOff := declElemByteOff ps.dataOff ps.maxCap cnt
              match declWriteI32 mem .state actOff.toNat 1 with
              | none => none
              | some m1 =>
                  match declWriteI32 m1 .state dataOff.toNat v with
                  | none => none
                  | some m2 =>
                      let nextCnt := (evalBinop .i32 .add cnt (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1
                      let capped := declClampIdx ps.maxCap nextCnt
                      (declWriteI32 m2 .state ps.countOff capped).map (fun m3 => (env, m3))
      | _, _ => none
  | .retire poolNm idxVar =>
      match sm.lookupPool poolNm, (envLookup env idxVar).bind scalarOf with
      | some ps, some vi =>
          let actOff := declElemByteOff ps.activeOff ps.maxCap vi
          match declWriteI32 mem .state actOff.toNat 0 with
          | none => none
          | some m1 =>
              match declReadI32 m1 .state ps.countOff with
              | none => none
              | some cnt =>
                  let dec :=
                    if (evalBinop .i32 .gt cnt 0).1 != 0 then
                      (evalBinop .i32 .sub cnt (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1
                    else 0
                  (declWriteI32 m1 .state ps.countOff dec).map (fun m2 => (env, m2))
      | _, _ => none
  | .pushChan ch v =>
      match sm.lookupChan ch with
      | some cs =>
          if cs.dir == .output then
            match evalDeclExprFull p sm exprFuel false env mem v,
                  declReadI32 mem .output cs.headOff with
            | some vv, some hd =>
                let slotOff := declElemByteOff cs.dataOff cs.cap hd
                match declWriteI32 mem .output slotOff.toNat vv with
                | none => none
                | some m1 =>
                    let nextHd := declClampIdx cs.cap
                      (evalBinop .i32 .add hd (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1
                    (declWriteI32 m1 .output cs.headOff nextHd).map (fun m2 => (env, m2))
            | _, _ => none
          else some (env, mem)
      | none => none
  | .popChan b ch =>
      match sm.lookupChan ch with
      | some cs =>
          match declReadI32 mem cs.seg cs.headOff with
          | none => none
          | some hd =>
              let slotOff := declElemByteOff cs.dataOff cs.cap hd
              (declReadI32 mem cs.seg slotOff.toNat).map (fun v => (envSet env b (.scalar v), mem))
      | none => none

def evalDeclDynStmts (p : DeclProg) (sm : DeclSlotMap) (exprFuel : Nat) (env : Env) (mem : Mem) :
    List DynStmt → Option (Env × Mem)
  | [] => some (env, mem)
  | s :: rest =>
      match evalDeclDynStmt p sm exprFuel env mem s with
      | none => none
      | some (env1, mem1) => evalDeclDynStmts p sm exprFuel env1 mem1 rest
end

/-- Direct clock-enable condition evaluated on `(tick, mem)` (with genuine `when` reads). -/
def evalDeclClockCond (sm : DeclSlotMap) (tick : BitVec 128) (mem : Mem) (clkName : String) :
    Option (BitVec 128) :=
  match sm.lookupClock clkName with
  | none => some 0
  | some info =>
      match info.rate with
      | .rate1x => some 1
      | .rate4x =>
          let r := (evalBinop .i32 .rem tick (Val.maskToWidth 32 (BitVec.ofNat 128 4))).1
          some (evalBinop .i32 .eq r 0).1
      | .rate16x =>
          let r := (evalBinop .i32 .rem tick (Val.maskToWidth 32 (BitVec.ofNat 128 16))).1
          some (evalBinop .i32 .eq r 0).1
      | .rate64x =>
          let r := (evalBinop .i32 .rem tick (Val.maskToWidth 32 (BitVec.ofNat 128 64))).1
          some (evalBinop .i32 .eq r 0).1
      | .delayClock k =>
          some (evalBinop .i32 .ge tick (Val.maskToWidth 32 (BitVec.ofNat 128 k))).1
      | .whenClock cond =>
          match sm.lookupField cond with
          | some fs =>
              (declReadI32 mem .state fs.off).map (fun v => (evalBinop .i32 .ne v 0).1)
          | none =>
              match sm.lookupChan cond with
              | some cs =>
                  (declReadI32 mem cs.seg cs.dataOff).map (fun v => (evalBinop .i32 .ne v 0).1)
              | none => some (evalBinop .i32 .ne tick 0).1

/-- Execute all `dynamics` items of a `DeclProg` in declaration order for one tick. -/
def evalDeclWorldItems (p : DeclProg) (sm : DeclSlotMap) (exprFuel : Nat)
    (tick : BitVec 128) (env : Env) (mem : Mem) : List WorldItem → Option (Env × Mem)
  | [] => some (env, mem)
  | .dynamicsDecl d :: rest =>
      match evalDeclClockCond sm tick mem d.clk with
      | none => none
      | some c =>
          if c = 0 then evalDeclWorldItems p sm exprFuel tick env mem rest
          else
            let memSnapOpt :=
              if dynStmtsNeedsSnapshot d.body then
                evalDeclCopyStateToScratch (sm.usedStateBytes / 4) 0 mem
              else some mem
            match memSnapOpt with
            | none => none
            | some mSnap =>
                match evalDeclDynStmts p sm exprFuel env mSnap d.body with
                | none => none
                | some (env1, mem1) => evalDeclWorldItems p sm exprFuel tick env1 mem1 rest
  | _ :: rest => evalDeclWorldItems p sm exprFuel tick env mem rest

/-- Default expression recursion fuel for `evalDeclStep`. -/
def defaultDeclExprFuel : Nat := 64

/-- **Reference Operational Semantics (`evalDeclStep`)**:
    Executes one deterministic tick of `p : DeclProg` directly on `DeclAST`
    (with ZERO compiler temporaries in `Env`), returning `(nextMem, nextTick)`. -/
def evalDeclStep (p : DeclProg) (mem : Mem) : Option (Mem × BitVec 128) :=
  match layoutOfDecl p with
  | none => none
  | some (_, sm) =>
      match declReadI32 mem .state 0 with
      | none => none
      | some tick =>
          match evalDeclWorldItems p sm defaultDeclExprFuel tick [] mem p.items with
          | none => none
          | some (_, mem1) =>
              let nextTick := (evalBinop .i32 .add tick (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1
              (declWriteI32 mem1 .state 0 nextTick).map (fun m2 => (m2, nextTick))

/-- Multi-tick reference driver (`evalDeclSteps`) executing `n` ticks sequentially. -/
def evalDeclSteps (p : DeclProg) (mem : Mem) : Nat → Option (Mem × BitVec 128)
  | 0 => (declReadI32 mem .state 0).map (fun t => (mem, t))
  | n + 1 =>
      match evalDeclStep p mem with
      | none => none
      | some (m1, ret) =>
          if n = 0 then some (m1, ret) else evalDeclSteps p m1 n

/-! ## 3. Reserved-Name Hygiene, Static Call/Var Validation, & Certified Lowering -/

mutual
def exprNoReservedVars : DeclExpr → Bool
  | .var x => !isReservedTemp x
  | .vec3Lit x y z => exprNoReservedVars x && exprNoReservedVars y && exprNoReservedVars z
  | .binop _ a b => exprNoReservedVars a && exprNoReservedVars b
  | .unop _ a => exprNoReservedVars a
  | .indexGet _ i => exprNoReservedVars i
  | .entityField _ i _ => exprNoReservedVars i
  | .fieldGet b _ => exprNoReservedVars b
  | .letE x r b => !isReservedTemp x && exprNoReservedVars r && exprNoReservedVars b
  | .ifE c t e => exprNoReservedVars c && exprNoReservedVars t && exprNoReservedVars e
  | .matchE s arms => exprNoReservedVars s && armsNoReservedVars arms
  | .repeatE _ acc init body =>
      !isReservedTemp acc && exprNoReservedVars init && exprNoReservedVars body
  | .foldE v _ acc init body =>
      !isReservedTemp v && !isReservedTemp acc && exprNoReservedVars init && exprNoReservedVars body
  | .forExpr v _ body => !isReservedTemp v && exprNoReservedVars body
  | .soacMap v _ body => !isReservedTemp v && exprNoReservedVars body
  | .soacReduce _ i s => exprNoReservedVars i && exprNoReservedVars s
  | .soacScan _ i s => exprNoReservedVars i && exprNoReservedVars s
  | .soacScatter _ _ i v => exprNoReservedVars i && exprNoReservedVars v
  | .call _ args => exprListNoReservedVars args
  | _ => true

def exprListNoReservedVars : List DeclExpr → Bool
  | [] => true
  | e :: rest => exprNoReservedVars e && exprListNoReservedVars rest

def armsNoReservedVars : List (DeclPat × DeclExpr) → Bool
  | [] => true
  | (pat, e) :: rest =>
      let patOk := match pat with | .variant _ (some nm) => !isReservedTemp nm | _ => true
      patOk && exprNoReservedVars e && armsNoReservedVars rest
end

def shapeExprNoReservedVars : ShapeExpr → Bool
  | .varS nm => !isReservedTemp nm
  | .unionS a b | .interS a b | .diffS a b => shapeExprNoReservedVars a && shapeExprNoReservedVars b
  | .moveS s _ _ _ | .repS s _ _ _ => shapeExprNoReservedVars s
  | _ => true

mutual
def dynStmtNoReservedVars : DynStmt → Bool
  | .letS x e => !isReservedTemp x && exprNoReservedVars e
  | .shear tgt _ rhs =>
      let tgtOk := match tgt with
        | .varT v => !isReservedTemp v
        | .fieldT _ i => !isReservedTemp i
        | .entityT _ i _ => !isReservedTemp i
      tgtOk && exprNoReservedVars rhs
  | .flux _ u v q => !isReservedTemp u && !isReservedTemp v && exprNoReservedVars q
  | .forEach v _ body => !isReservedTemp v && dynStmtsNoReservedVars body
  | .forEdge u v _ body => !isReservedTemp u && !isReservedTemp v && dynStmtsNoReservedVars body
  | .spawn _ init => exprNoReservedVars init
  | .retire _ idx => !isReservedTemp idx
  | .pushChan _ v => exprNoReservedVars v
  | .popChan b _ => !isReservedTemp b

def dynStmtsNoReservedVars : List DynStmt → Bool
  | [] => true
  | s :: rest => dynStmtNoReservedVars s && dynStmtsNoReservedVars rest
end

/-- Reject any user identifier prefixed with `"__"` anywhere in `p`. -/
def noReservedTempNames (p : DeclProg) : Bool :=
  !isReservedTemp p.name &&
  p.items.all fun it =>
    match it with
    | .shapeDecl d =>
        !isReservedTemp d.name && !isReservedTemp d.paramName && !isReservedTemp d.evalArg &&
        d.lets.all (fun pr => !isReservedTemp pr.1 && shapeExprNoReservedVars pr.2) &&
        shapeExprNoReservedVars d.body
    | .stepDecl d =>
        !isReservedTemp d.name && d.params.all (fun pr => !isReservedTemp pr.1) &&
        exprNoReservedVars d.body
    | .dynamicsDecl d => !isReservedTemp d.name && dynStmtsNoReservedVars d.body
    | .lawDecl d => !isReservedTemp d.name && exprNoReservedVars d.expr
    | .probeDecl d => !isReservedTemp d.name && exprNoReservedVars d.expr
    | _ => true

-- Static lowerability check: guarantees ZERO silent 0-substitutions or unresolved calls/vars!
-- Every `.call` must resolve to a declared `shape`, `step`, `sheaf_h1`, `abs`, `min`, or `max`;
-- every `.var` must be in lexical scope or a declared `initial_<field>` constant;
-- `.soacScatter` is rejected cleanly instead of stubbed.
mutual
def checkExprLowerable (sm : DeclSlotMap) (bound : List String) : DeclExpr → Bool
  | .lit _ | .boolLit _ | .strLit _ => true
  | .var x => bound.contains x || (sm.lookupInitialFieldConst x).isSome
  | .vec3Lit x y z =>
      checkExprLowerable sm bound x && checkExprLowerable sm bound y && checkExprLowerable sm bound z
  | .binop _ a b => checkExprLowerable sm bound a && checkExprLowerable sm bound b
  | .unop _ a => checkExprLowerable sm bound a
  | .indexGet base idx => (sm.lookupField base).isSome && checkExprLowerable sm bound idx
  | .entityField base idx fld =>
      (sm.lookupEntityField base fld).isSome && checkExprLowerable sm bound idx
  | .fieldGet b _ => checkExprLowerable sm bound b
  | .sliceAll base fld => (sm.lookupEntityField base fld).isSome
  | .letE x rhs body =>
      checkExprLowerable sm bound rhs && checkExprLowerable sm (x :: bound) body
  | .ifE c t e =>
      checkExprLowerable sm bound c && checkExprLowerable sm bound t && checkExprLowerable sm bound e
  | .matchE s arms => checkExprLowerable sm bound s && checkArmsLowerable sm bound arms
  | .repeatE _ acc init body =>
      checkExprLowerable sm bound init && checkExprLowerable sm (acc :: bound) body
  | .foldE v dom acc init body =>
      (sm.domainCard dom).isSome &&
      checkExprLowerable sm bound init && checkExprLowerable sm (v :: acc :: bound) body
  | .forExpr v dom body | .soacMap v dom body =>
      (sm.domainCard dom).isSome && checkExprLowerable sm (v :: bound) body
  | .soacReduce _ init src | .soacScan _ init src =>
      checkExprLowerable sm bound init && checkExprLowerable sm bound src
  | .soacScatter _ _ _ _ => false
  | .call fn args =>
      if fn == "sheaf_h1" then
        match args with
        | [.sliceAll en fld, .var edgeDom] =>
            (sm.lookupEntityField en fld).isSome && (sm.neighborBaseOf edgeDom).isSome
        | _ => false
      else if fn == "abs" then
        args.length == 1 && checkExprListLowerable sm bound args
      else if fn == "min" || fn == "max" then
        args.length == 2 && checkExprListLowerable sm bound args
      else
        let calleeOk :=
          match sm.lookupShape fn with
          | some _ => args.length == 1
          | none =>
              match sm.lookupStep fn with
              | some st => args.length == st.arity
              | none => false
        calleeOk && checkExprListLowerable sm bound args

def checkExprListLowerable (sm : DeclSlotMap) (bound : List String) : List DeclExpr → Bool
  | [] => true
  | e :: rest => checkExprLowerable sm bound e && checkExprListLowerable sm bound rest

def checkArmsLowerable (sm : DeclSlotMap) (bound : List String) : List (DeclPat × DeclExpr) → Bool
  | [] => true
  | (pat, body) :: rest =>
      let bound' := match pat with
        | .variant _ (some nm) => nm :: bound
        | _ => bound
      checkExprLowerable sm bound' body && checkArmsLowerable sm bound rest
end

def checkShapeExprLowerable (bound : List String) : ShapeExpr → Bool
  | .boxS _ _ _ | .sphereS _ => true
  | .varS nm => bound.contains nm
  | .unionS a b | .interS a b | .diffS a b =>
      checkShapeExprLowerable bound a && checkShapeExprLowerable bound b
  | .moveS s _ _ _ | .repS s _ _ _ => checkShapeExprLowerable bound s

def checkShapeDeclLowerable (d : ShapeDecl) : Bool :=
  let rec goLets (bound : List String) : List (String × ShapeExpr) → Option (List String)
    | [] => some bound
    | (nm, e) :: rest =>
        if checkShapeExprLowerable bound e then goLets (nm :: bound) rest else none
  match goLets [d.paramName] d.lets with
  | none => false
  | some bound => bound.contains d.evalArg && checkShapeExprLowerable bound d.body

mutual
def checkDynStmtLowerable (sm : DeclSlotMap) (bound : List String) : DynStmt → Bool
  | .letS _ e => checkExprLowerable sm bound e
  | .shear tgt _ rhs =>
      let tgtOk := match tgt with
        | .varT v => bound.contains v
        | .fieldT f i => (sm.lookupField f).isSome && bound.contains i
        | .entityT en i fld => (sm.lookupEntityField en fld).isSome && bound.contains i
      tgtOk && checkExprLowerable sm bound rhs
  | .flux f u v q =>
      (sm.lookupField f).isSome && bound.contains u && bound.contains v &&
      checkExprLowerable sm bound q
  | .forEach v dom body =>
      (sm.domainCard dom).isSome && checkDynStmtsLowerable sm (v :: bound) body
  | .forEdge u v dom body =>
      match sm.neighborBaseOf dom with
      | some (b, _) => (sm.domainCard b).isSome && checkDynStmtsLowerable sm (u :: v :: bound) body
      | none => false
  | .spawn p init => (sm.lookupPool p).isSome && checkExprLowerable sm bound init
  | .retire p idx => (sm.lookupPool p).isSome && bound.contains idx
  | .pushChan ch v => (sm.lookupChan ch).isSome && checkExprLowerable sm bound v
  | .popChan _ ch => (sm.lookupChan ch).isSome

def checkDynStmtsLowerable (sm : DeclSlotMap) (bound : List String) : List DynStmt → Bool
  | [] => true
  | .letS x e :: rest =>
      checkExprLowerable sm bound e && checkDynStmtsLowerable sm (x :: bound) rest
  | .popChan b ch :: rest =>
      (sm.lookupChan ch).isSome && checkDynStmtsLowerable sm (b :: bound) rest
  | s :: rest => checkDynStmtLowerable sm bound s && checkDynStmtsLowerable sm bound rest
end

/-- Program-wide static lowerability validation: enforces zero unresolved `.call`s,
    zero undeclared free variables, zero unsupported `.soacScatter`, and valid `shape` refs. -/
def checkProgLowerable (sm : DeclSlotMap) (p : DeclProg) : Bool :=
  p.items.all fun it =>
    match it with
    | .shapeDecl d => checkShapeDeclLowerable d
    | .stepDecl d => checkExprLowerable sm (d.params.map Prod.fst) d.body
    | .dynamicsDecl d => checkDynStmtsLowerable sm [] d.body
    | .lawDecl d => checkExprLowerable sm [] d.expr
    | .probeDecl d => checkExprLowerable sm [] d.expr
    | _ => true

/-- Canonical slice list for a `step_world` / `init_world` / `cortex` (`FnKind.step`). -/
def stepSlicesOf (L : MemoryLayout) : List SliceRef :=
  [ { seg := .state, off := 0, len := L.stateBytes, isMut := true }
  , { seg := .input, off := 0, len := L.inputBytes, isMut := false }
  , { seg := .table, off := 0, len := L.tableBytes, isMut := false }
  , { seg := .output, off := 0, len := L.outputBytes, isMut := true }
  , { seg := .evalSeg, off := 0, len := L.evalBytes, isMut := true }
  , { seg := .scratch, off := 0, len := L.scratchBytes, isMut := true } ]

/-- Canonical non-interfering slice list for a `law` (`@eval`) under layout `L`:
    ONLY `evalSeg` and `scratch` are mutable; `state`, `input`, `table`, `output` are read-only! -/
def evalLawSlicesOf (L : MemoryLayout) : List SliceRef :=
  [ { seg := .state, off := 0, len := L.stateBytes, isMut := false }
  , { seg := .input, off := 0, len := L.inputBytes, isMut := false }
  , { seg := .table, off := 0, len := L.tableBytes, isMut := false }
  , { seg := .output, off := 0, len := L.outputBytes, isMut := false }
  , { seg := .evalSeg, off := 0, len := L.evalBytes, isMut := true }
  , { seg := .scratch, off := 0, len := L.scratchBytes, isMut := true } ]

/-- Canonical strictly read-only slices for a `probe` (`@observe`) under layout `L`. -/
def observeProbeSlicesOf (L : MemoryLayout) : List SliceRef :=
  [ { seg := .state, off := 0, len := L.stateBytes, isMut := false }
  , { seg := .input, off := 0, len := L.inputBytes, isMut := false }
  , { seg := .table, off := 0, len := L.tableBytes, isMut := false }
  , { seg := .scratch, off := 0, len := L.scratchBytes, isMut := false } ]

/-- Canonical pure slices for a `step` or `shape` (`FnKind.pure`) under layout `L`. -/
def pureSlicesOf (L : MemoryLayout) : List SliceRef :=
  [ { seg := .input, off := 0, len := L.inputBytes, isMut := false }
  , { seg := .table, off := 0, len := L.tableBytes, isMut := false } ]

def stateSliceOf (L : MemoryLayout) : SliceRef :=
  { seg := .state, off := 0, len := L.stateBytes, isMut := true }

def scratchSliceOf (L : MemoryLayout) : SliceRef :=
  { seg := .scratch, off := 0, len := L.scratchBytes, isMut := true }

def outputSliceOf (L : MemoryLayout) : SliceRef :=
  { seg := .output, off := 0, len := L.outputBytes, isMut := true }

def evalSliceOf (L : MemoryLayout) : SliceRef :=
  { seg := .evalSeg, off := 0, len := L.evalBytes, isMut := true }

/-- Build the `CoreExpr` clamping `idx` into `[0, card)`: single `band (card - 1)`
    for power-of-two cardinalities, otherwise `(idx & 0x7FFFFFFF) % card`. -/
def lowerClampIdxExpr (card : Nat) (idx : CoreExpr) : CoreExpr :=
  if isPow2U31 card then
    CoreExpr.binop .i32 .band idx (.lit .i32 (BitVec.ofNat 128 (card - 1)))
  else
    let nonneg := CoreExpr.binop .i32 .band idx (.lit .i32 (BitVec.ofNat 128 0x7FFFFFFF))
    CoreExpr.binop .i32 .rem nonneg (.lit .i32 (BitVec.ofNat 128 card))

/-- Build the `CoreExpr` computing `baseOff + 4 * lowerClampIdxExpr card idx`. -/
def lowerElemByteOffExpr (baseOff card : Nat) (idx : CoreExpr) : CoreExpr :=
  let clamped := lowerClampIdxExpr card idx
  let scaled := CoreExpr.binop .i32 .mul clamped (.lit .i32 (BitVec.ofNat 128 4))
  CoreExpr.binop .i32 .add (.lit .i32 (BitVec.ofNat 128 baseOff)) scaled

/-- Lower a `DeclBinOp` on pure `CoreExpr`s (normalizing operands for logical `&&`/`||`). -/
def lowerBinOpExpr (op : DeclBinOp) (a b : CoreExpr) : CoreExpr :=
  match op with
  | .and => .binop .i32 .band (.binop .i32 .ne a (.lit .i32 0)) (.binop .i32 .ne b (.lit .i32 0))
  | .or => .binop .i32 .bor (.binop .i32 .ne a (.lit .i32 0)) (.binop .i32 .ne b (.lit .i32 0))
  | _ => .binop .i32 (declBinOpToCore op) a b

/-- Lower a pure/memory `DeclExpr` directly into a `Ty.i32` `CoreExpr`. -/
def lowerDeclExpr (sm : DeclSlotMap) (inPrev : Bool) : DeclExpr → CoreExpr
  | .lit n => .lit .i32 (BitVec.ofNat 128 n)
  | .boolLit b => .lit .i32 (if b then 1 else 0)
  | .strLit _ => .lit .i32 0
  | .var x =>
      match sm.lookupInitialFieldConst x with
      | some c => .lit .i32 (BitVec.ofNat 128 c)
      | none => .var x
  | .vec3Lit x y z =>
      .binop .i32 .add
        (.binop .i32 .add (lowerDeclExpr sm inPrev x) (lowerDeclExpr sm inPrev y))
        (lowerDeclExpr sm inPrev z)
  | .binop op a b => lowerBinOpExpr op (lowerDeclExpr sm inPrev a) (lowerDeclExpr sm inPrev b)
  | .unop .prev a => lowerDeclExpr sm true a
  | .unop .hold a => lowerDeclExpr sm false a
  | .unop op a => .unop .i32 (declUnOpToCore op) (lowerDeclExpr sm inPrev a)
  | .indexGet base idx =>
      match sm.lookupField base with
      | some fs =>
          .loadE (if inPrev then .scratch else .state)
            (lowerElemByteOffExpr fs.off fs.card (lowerDeclExpr sm inPrev idx)) .i32
      | none => .lit .i32 0
  | .entityField base idx fld =>
      match sm.lookupEntityField base fld with
      | some efs =>
          .loadE (if inPrev then .scratch else .state)
            (lowerElemByteOffExpr efs.off efs.card (lowerDeclExpr sm inPrev idx)) .i32
      | none => .lit .i32 0
  | .fieldGet b _ => lowerDeclExpr sm inPrev b
  | .sliceAll base fld =>
      match sm.lookupEntityField base fld with
      | some efs =>
          .loadE (if inPrev then .scratch else .state) (.lit .i32 (BitVec.ofNat 128 efs.off)) .i32
      | none => .lit .i32 0
  | _ => .lit .i32 0

/-- Helper: emit `CoreStmt` computing `dst := evalDeclSoacOp op dst bVar` (exact `min`/`max`). -/
def lowerSoacCombine (op : SoacOp) (dst bVar : String) : CoreStmt :=
  match op with
  | .add => .assign dst (.binop .i32 .add (.var dst) (.var bVar))
  | .xor => .assign dst (.binop .i32 .bxor (.var dst) (.var bVar))
  | .bitAnd => .assign dst (.binop .i32 .band (.var dst) (.var bVar))
  | .bitOr => .assign dst (.binop .i32 .bor (.var dst) (.var bVar))
  | .min => .ifStmt (.binop .i32 .lt (.var bVar) (.var dst)) (.assign dst (.var bVar)) .skip
  | .max => .ifStmt (.binop .i32 .gt (.var bVar) (.var dst)) (.assign dst (.var bVar)) .skip
  | .sub => .assign dst (.binop .i32 .sub (.var dst) (.var bVar))

/-- Unary depth tag (`""`, `"x"`, `"xx"`, ...) giving trivially injective temporary names
    across recursion depths (`depthTag d1 ++ "_" ++ s1 = depthTag d2 ++ "_" ++ s2 → d1 = d2`). -/
def depthTag (d : Nat) : String := String.ofList (List.replicate d 'x')

/-- Helper: convert `List CoreExpr` to `ExprList`. -/
def coreExprListOf : List CoreExpr → ExprList
  | [] => .nil
  | e :: rest => .cons e (coreExprListOf rest)

-- Lower a general `DeclExpr` (including `let`, `if`, `match` with variant tags, `repeat`,
-- `fold`, SOACs, `sheaf_h1`, `abs`/`min`/`max`, and genuine `CoreStmt.callStmt` calls to
-- declared `shape_*` / `step_*` functions) into `CoreStmt`s storing into `dst`.
-- Contains ZERO `.store` statements and ONLY calls `FnKind.pure` functions (`shape_*`/`step_*`)!
mutual
def lowerExprWithCalls (sm : DeclSlotMap) (inPrev : Bool) (dst : String) (depth : Nat) :
    DeclExpr → CoreStmt
  | .letE x rhs body =>
      .seq (lowerExprWithCalls sm inPrev x (depth + 1) rhs)
           (lowerExprWithCalls sm inPrev dst (depth + 1) body)
  | .ifE c t e =>
      let cVar := "__e" ++ depthTag depth ++ "_" ++ "if"
      .seq (lowerExprWithCalls sm inPrev cVar (depth + 1) c)
        (.ifStmt (.var cVar)
          (lowerExprWithCalls sm inPrev dst (depth + 1) t)
          (lowerExprWithCalls sm inPrev dst (depth + 1) e))
  | .matchE scrut arms =>
      let sVar := "__e" ++ depthTag depth ++ "_" ++ "m"
      .seq (lowerExprWithCalls sm inPrev sVar (depth + 1) scrut)
           (lowerMatchArms sm inPrev dst depth sVar arms)
  | .repeatE k acc init body =>
      let iVar := "__e" ++ depthTag depth ++ "_ri"
      let bVar := "__e" ++ depthTag depth ++ "_rb"
      .seq (lowerExprWithCalls sm inPrev acc (depth + 1) init)
        (.seq (.assign iVar (.lit .i32 0))
          (.seq
            (.whileStmt (.binop .i32 .lt (.var iVar) (.lit .i32 (BitVec.ofNat 128 k)))
              (.seq (lowerExprWithCalls sm inPrev bVar (depth + 1) body)
                (.seq (.assign acc (.var bVar))
                      (.assign iVar (.binop .i32 .add (.var iVar) (.lit .i32 1))))))
            (.assign dst (.var acc))))
  | .foldE v dom acc init body =>
      let card := (sm.domainCard dom).getD 1
      let bVar := "__e" ++ depthTag depth ++ "_fb"
      .seq (lowerExprWithCalls sm inPrev acc (depth + 1) init)
        (.seq (.assign v (.lit .i32 0))
          (.seq
            (.whileStmt (.binop .i32 .lt (.var v) (.lit .i32 (BitVec.ofNat 128 card)))
              (.seq (lowerExprWithCalls sm inPrev bVar (depth + 1) body)
                (.seq (.assign acc (.var bVar))
                      (.assign v (.binop .i32 .add (.var v) (.lit .i32 1))))))
            (.assign dst (.var acc))))
  | .forExpr v dom body =>
      let card := (sm.domainCard dom).getD 1
      let accVar := "__e" ++ depthTag depth ++ "_fa"
      let bVar := "__e" ++ depthTag depth ++ "_fb"
      .seq (.assign accVar (.lit .i32 0))
        (.seq (.assign v (.lit .i32 0))
          (.seq
            (.whileStmt (.binop .i32 .lt (.var v) (.lit .i32 (BitVec.ofNat 128 card)))
              (.seq (lowerExprWithCalls sm inPrev bVar (depth + 1) body)
                (.seq (.assign accVar (.binop .i32 .add (.var accVar) (.var bVar)))
                      (.assign v (.binop .i32 .add (.var v) (.lit .i32 1))))))
            (.assign dst (.var accVar))))
  | .soacMap v dom body =>
      let card := (sm.domainCard dom).getD 1
      let accVar := "__e" ++ depthTag depth ++ "_ma"
      let bVar := "__e" ++ depthTag depth ++ "_mb"
      .seq (.assign accVar (.lit .i32 0))
        (.seq (.assign v (.lit .i32 0))
          (.seq
            (.whileStmt (.binop .i32 .lt (.var v) (.lit .i32 (BitVec.ofNat 128 card)))
              (.seq (lowerExprWithCalls sm inPrev bVar (depth + 1) body)
                (.seq (.assign accVar (.binop .i32 .add (.var accVar) (.var bVar)))
                      (.assign v (.binop .i32 .add (.var v) (.lit .i32 1))))))
            (.assign dst (.var accVar))))
  | .soacReduce op init (.forExpr v dom body) =>
      let card := (sm.domainCard dom).getD 1
      let bVar := "__e" ++ depthTag depth ++ "_rb"
      .seq (lowerExprWithCalls sm inPrev dst (depth + 1) init)
        (.seq (.assign v (.lit .i32 0))
          (.whileStmt (.binop .i32 .lt (.var v) (.lit .i32 (BitVec.ofNat 128 card)))
            (.seq (lowerExprWithCalls sm inPrev bVar (depth + 1) body)
              (.seq (lowerSoacCombine op dst bVar)
                    (.assign v (.binop .i32 .add (.var v) (.lit .i32 1)))))))
  | .soacReduce op init (.soacMap v dom body) =>
      let card := (sm.domainCard dom).getD 1
      let bVar := "__e" ++ depthTag depth ++ "_rb"
      .seq (lowerExprWithCalls sm inPrev dst (depth + 1) init)
        (.seq (.assign v (.lit .i32 0))
          (.whileStmt (.binop .i32 .lt (.var v) (.lit .i32 (BitVec.ofNat 128 card)))
            (.seq (lowerExprWithCalls sm inPrev bVar (depth + 1) body)
              (.seq (lowerSoacCombine op dst bVar)
                    (.assign v (.binop .i32 .add (.var v) (.lit .i32 1)))))))
  | .soacScan op init (.forExpr v dom body) =>
      let card := (sm.domainCard dom).getD 1
      let bVar := "__e" ++ depthTag depth ++ "_sb"
      .seq (lowerExprWithCalls sm inPrev dst (depth + 1) init)
        (.seq (.assign v (.lit .i32 0))
          (.whileStmt (.binop .i32 .lt (.var v) (.lit .i32 (BitVec.ofNat 128 card)))
            (.seq (lowerExprWithCalls sm inPrev bVar (depth + 1) body)
              (.seq (lowerSoacCombine op dst bVar)
                    (.assign v (.binop .i32 .add (.var v) (.lit .i32 1)))))))
  | .soacScan op init (.soacMap v dom body) =>
      let card := (sm.domainCard dom).getD 1
      let bVar := "__e" ++ depthTag depth ++ "_sb"
      .seq (lowerExprWithCalls sm inPrev dst (depth + 1) init)
        (.seq (.assign v (.lit .i32 0))
          (.whileStmt (.binop .i32 .lt (.var v) (.lit .i32 (BitVec.ofNat 128 card)))
            (.seq (lowerExprWithCalls sm inPrev bVar (depth + 1) body)
              (.seq (lowerSoacCombine op dst bVar)
                    (.assign v (.binop .i32 .add (.var v) (.lit .i32 1)))))))
  | .soacReduce op init src =>
      let sVar := "__e" ++ depthTag depth ++ "_rs"
      .seq (lowerExprWithCalls sm inPrev dst (depth + 1) init)
        (.seq (lowerExprWithCalls sm inPrev sVar (depth + 1) src)
              (lowerSoacCombine op dst sVar))
  | .soacScan op init src =>
      let sVar := "__e" ++ depthTag depth ++ "_ss"
      .seq (lowerExprWithCalls sm inPrev dst (depth + 1) init)
        (.seq (lowerExprWithCalls sm inPrev sVar (depth + 1) src)
              (lowerSoacCombine op dst sVar))
  | .binop op a b =>
      if declExprIsPureCore sm (.binop op a b) then
        .assign dst (lowerDeclExpr sm inPrev (.binop op a b))
      else
        let aVar := "__e" ++ depthTag depth ++ "_" ++ "ba"
        let bVar := "__e" ++ depthTag depth ++ "_" ++ "bb"
        .seq (lowerExprWithCalls sm inPrev aVar (depth + 1) a)
          (.seq (lowerExprWithCalls sm inPrev bVar (depth + 1) b)
                (.assign dst (lowerBinOpExpr op (.var aVar) (.var bVar))))
  | .unop .prev a => lowerExprWithCalls sm true dst (depth + 1) a
  | .unop .hold a => lowerExprWithCalls sm false dst (depth + 1) a
  | .unop op a =>
      if declExprIsPureCore sm (.unop op a) then
        .assign dst (lowerDeclExpr sm inPrev (.unop op a))
      else
        let aVar := "__e" ++ depthTag depth ++ "_" ++ "ua"
        .seq (lowerExprWithCalls sm inPrev aVar (depth + 1) a)
             (.assign dst (.unop .i32 (declUnOpToCore op) (.var aVar)))
  | .vec3Lit x y z =>
      if declExprIsPureCore sm (.vec3Lit x y z) then
        .assign dst (lowerDeclExpr sm inPrev (.vec3Lit x y z))
      else
        let xVar := "__e" ++ depthTag depth ++ "_" ++ "vx"
        let yVar := "__e" ++ depthTag depth ++ "_" ++ "vy"
        let zVar := "__e" ++ depthTag depth ++ "_" ++ "vz"
        .seq (lowerExprWithCalls sm inPrev xVar (depth + 1) x)
          (.seq (lowerExprWithCalls sm inPrev yVar (depth + 1) y)
            (.seq (lowerExprWithCalls sm inPrev zVar (depth + 1) z)
                  (.assign dst (.binop .i32 .add (.binop .i32 .add (.var xVar) (.var yVar)) (.var zVar)))))
  | .call fn args =>
      if fn == "sheaf_h1" then
        match args with
        | [.sliceAll en fld, .var edgeDom] =>
            match sm.lookupEntityField en fld, sm.neighborBaseOf edgeDom with
            | some efs, some (_, rad) =>
                let seg := if inPrev then Segment.scratch else Segment.state
                let uVar := "__e" ++ depthTag depth ++ "_" ++ "h1u"
                let vVar := "__e" ++ depthTag depth ++ "_" ++ "h1v"
                let offU := lowerElemByteOffExpr efs.off efs.card (.var uVar)
                let offV := lowerElemByteOffExpr efs.off efs.card (.var vVar)
                let vExpr := lowerClampIdxExpr efs.card
                  (.binop .i32 .add (.var uVar) (.lit .i32 (BitVec.ofNat 128 rad)))
                let diffExpr := CoreExpr.binop .i32 .bxor (.loadE seg offU .i32) (.loadE seg offV .i32)
                .seq (.assign dst (.lit .i32 0))
                  (.seq (.assign uVar (.lit .i32 0))
                    (.whileStmt (.binop .i32 .lt (.var uVar) (.lit .i32 (BitVec.ofNat 128 efs.card)))
                      (.seq (.assign vVar vExpr)
                        (.seq (.assign dst (.binop .i32 .bor (.var dst) diffExpr))
                              (.assign uVar (.binop .i32 .add (.var uVar) (.lit .i32 1)))))))
            | _, _ => .assign dst (.lit .i32 0)
        | _ => .assign dst (.lit .i32 0)
      else if fn == "abs" then
        match args with
        | [a] =>
            let aVar := "__e" ++ depthTag depth ++ "_" ++ "abs"
            .seq (lowerExprWithCalls sm inPrev aVar (depth + 1) a)
              (.ifStmt (.binop .i32 .lt (.var aVar) (.lit .i32 0))
                (.assign dst (.unop .i32 .neg (.var aVar)))
                (.assign dst (.var aVar)))
        | _ => .assign dst (.lit .i32 0)
      else if fn == "min" then
        match args with
        | [a, b] =>
            let aVar := "__e" ++ depthTag depth ++ "_" ++ "mna"
            let bVar := "__e" ++ depthTag depth ++ "_" ++ "mnb"
            .seq (lowerExprWithCalls sm inPrev aVar (depth + 1) a)
              (.seq (lowerExprWithCalls sm inPrev bVar (depth + 1) b)
                (.ifStmt (.binop .i32 .lt (.var aVar) (.var bVar))
                  (.assign dst (.var aVar))
                  (.assign dst (.var bVar))))
        | _ => .assign dst (.lit .i32 0)
      else if fn == "max" then
        match args with
        | [a, b] =>
            let aVar := "__e" ++ depthTag depth ++ "_" ++ "mxa"
            let bVar := "__e" ++ depthTag depth ++ "_" ++ "mxb"
            .seq (lowerExprWithCalls sm inPrev aVar (depth + 1) a)
              (.seq (lowerExprWithCalls sm inPrev bVar (depth + 1) b)
                (.ifStmt (.binop .i32 .gt (.var aVar) (.var bVar))
                  (.assign dst (.var aVar))
                  (.assign dst (.var bVar))))
        | _ => .assign dst (.lit .i32 0)
      else
        let targetName :=
          if (sm.lookupShape fn).isSome then "shape_" ++ fn else "step_" ++ fn
        let (evalStmts, argExprs) := lowerCallArgList sm inPrev depth 0 args
        .seq evalStmts (.callStmt targetName (coreExprListOf argExprs) dst)
  | e => .assign dst (lowerDeclExpr sm inPrev e)

def lowerMatchArms (sm : DeclSlotMap) (inPrev : Bool) (dst : String) (depth : Nat)
    (sVar : String) : List (DeclPat × DeclExpr) → CoreStmt
  | [] => .assign dst (.lit .i32 0)
  | (pat, body) :: rest =>
      let bodyS := lowerExprWithCalls sm inPrev dst (depth + 1) body
      match pat with
      | .wild => bodyS
      | .lit k =>
          .ifStmt (.binop .i32 .eq (.var sVar) (.lit .i32 (BitVec.ofNat 128 k)))
            bodyS (lowerMatchArms sm inPrev dst depth sVar rest)
      | .boolLit b =>
          .ifStmt (.binop .i32 .eq (.var sVar) (.lit .i32 (if b then 1 else 0)))
            bodyS (lowerMatchArms sm inPrev dst depth sVar rest)
      | .variant vNm bind? =>
          let tag := (sm.lookupVariantTag vNm).getD 0
          let hitBody := match bind? with
            | none => bodyS
            | some nm => .seq (.assign nm (.var sVar)) bodyS
          .ifStmt (.binop .i32 .eq (.var sVar) (.lit .i32 (BitVec.ofNat 128 tag)))
            hitBody (lowerMatchArms sm inPrev dst depth sVar rest)

def lowerCallArgList (sm : DeclSlotMap) (inPrev : Bool) (depth k : Nat) :
    List DeclExpr → CoreStmt × List CoreExpr
  | [] => (.skip, [])
  | a :: rest =>
      let tVar := "__e" ++ depthTag depth ++ "_" ++ "a" ++ depthTag k
      let s1 := lowerExprWithCalls sm inPrev tVar (depth + 1) a
      let (sRest, esRest) := lowerCallArgList sm inPrev depth (k + 1) rest
      (.seq s1 sRest, .var tVar :: esRest)
end

-- Collect all assigned variable names in a `CoreStmt` (for unassigned-preservation proofs).
mutual
def collectCoreStmtVars : CoreStmt → List String
  | .skip | .bakeLut _ _ | .breakStmt | .returnStmt _ => []
  | .seq a b => collectCoreStmtVars a ++ collectCoreStmtVars b
  | .assign nm _ => [nm]
  | .store _ _ _ _ => []
  | .callStmt _ _ res => [res]
  | .assignComptime nm _ _ => [nm]
  | .comptimeFor v _ _ b => v :: collectCoreStmtVars b
  | .ifStmt _ t e => collectCoreStmtVars t ++ collectCoreStmtVars e
  | .whileStmt _ b => collectCoreStmtVars b
  | .matchStmt _ arms d => collectCoreArmsVars arms ++ collectCoreStmtVars d
  | .catchBreak b ob => collectCoreStmtVars b ++ collectCoreStmtVars ob

def collectCoreArmsVars : ArmList → List String
  | .nil => []
  | .cons _ b rest => collectCoreStmtVars b ++ collectCoreArmsVars rest
end

-- Collect all referenced `.var x` names in a `CoreExpr` / `CoreStmt` for `CoreFn.locals`.
mutual
def collectCoreExprVars : CoreExpr → List String
  | .var nm => [nm]
  | .binop _ _ a b => collectCoreExprVars a ++ collectCoreExprVars b
  | .unop _ _ a => collectCoreExprVars a
  | .loadE _ idx _ => collectCoreExprVars idx
  | .laneE _ a b => collectCoreExprVars a ++ collectCoreExprVars b
  | .castE _ a => collectCoreExprVars a
  | .enumMk _ _ a => collectCoreExprVars a
  | .structMk _ fs => collectCoreExprListVars fs
  | _ => []

def collectCoreExprListVars : ExprList → List String
  | .nil => []
  | .cons e rest => collectCoreExprVars e ++ collectCoreExprListVars rest
end

mutual
def collectAllStmtVars : CoreStmt → List String
  | .skip | .breakStmt => []
  | .bakeLut _ vs => collectCoreExprListVars vs
  | .seq a b => collectAllStmtVars a ++ collectAllStmtVars b
  | .assign nm e => nm :: collectCoreExprVars e
  | .store _ idx _ e => collectCoreExprVars idx ++ collectCoreExprVars e
  | .callStmt _ args res => res :: collectCoreExprListVars args
  | .assignComptime nm _ args => nm :: collectCoreExprListVars args
  | .comptimeFor v _ _ b => v :: collectAllStmtVars b
  | .ifStmt c t e => collectCoreExprVars c ++ collectAllStmtVars t ++ collectAllStmtVars e
  | .whileStmt c b => collectCoreExprVars c ++ collectAllStmtVars b
  | .matchStmt s arms d => collectCoreExprVars s ++ collectAllArmsVars arms ++ collectAllStmtVars d
  | .catchBreak b ob => collectAllStmtVars b ++ collectAllStmtVars ob
  | .returnStmt e => collectCoreExprVars e

def collectAllArmsVars : ArmList → List String
  | .nil => []
  | .cons _ b rest => collectAllStmtVars b ++ collectAllArmsVars rest
end

def dedupStrings : List String → List String
  | [] => []
  | x :: xs =>
      let rest := dedupStrings xs
      if rest.contains x then rest else x :: rest

/-- Build deduplicated `locals` list of `Ty.i32` variables excluding `paramNames`. -/
def localsForStmt (paramNames : List String) (body : CoreStmt) : List (String × Ty) :=
  let all := dedupStrings (collectAllStmtVars body)
  (all.filter (fun nm => !paramNames.contains nm)).map (fun nm => (nm, .i32))

/-- Count CSG primitive nodes in a `ShapeExpr` (for Morton/Farkas 64B table proxy). -/
def shapePrimCount : ShapeExpr → Nat
  | .boxS _ _ _ | .sphereS _ => 1
  | .varS _ => 0
  | .unionS a b | .interS a b | .diffS a b => shapePrimCount a + shapePrimCount b
  | .moveS s _ _ _ | .repS s _ _ _ => shapePrimCount s

/-- Upper bounding extent of a `ShapeExpr` (for Morton/Farkas 64B table proxy). -/
def shapeBoundExtent : ShapeExpr → Nat
  | .boxS x y z => x + y + z
  | .sphereS r => r
  | .varS _ => 0
  | .unionS a b | .interS a b | .diffS a b => Nat.max (shapeBoundExtent a) (shapeBoundExtent b)
  | .moveS s x y z => shapeBoundExtent s + x.natAbs + y.natAbs + z.natAbs
  | .repS s rx ry rz => Nat.max (shapeBoundExtent s) (rx + ry + rz + 1)

/-- Lower a `ShapeExpr` into exact `CoreStmt`s with genuine CSG SDF operators:
    - `box(x,y,z)` → `|p| - (x+y+z)`, `sphere(r)` → `|p| - r`,
    - `a | b` → `min(a, b)`, `a & b` → `max(a, b)`, `a \ b` → `max(a, -b)`,
    - `s @ move(x,y,z)` → evaluate `s` at `p - (x+y+z)`,
    - `s @ rep(rx,ry,rz)` → evaluate `s` at `declClampIdx (rx+ry+rz+1) p`. -/
def lowerShapeExprStmt (pVar dst : String) (depth : Nat) : ShapeExpr → CoreStmt
  | .boxS x y z =>
      let abVar := "__s" ++ depthTag depth ++ "_" ++ "ab"
      .seq
        (.ifStmt (.binop .i32 .lt (.var pVar) (.lit .i32 0))
          (.assign abVar (.unop .i32 .neg (.var pVar)))
          (.assign abVar (.var pVar)))
        (.assign dst (.binop .i32 .sub (.var abVar) (.lit .i32 (BitVec.ofNat 128 (x + y + z)))))
  | .sphereS r =>
      let abVar := "__s" ++ depthTag depth ++ "_" ++ "ab"
      .seq
        (.ifStmt (.binop .i32 .lt (.var pVar) (.lit .i32 0))
          (.assign abVar (.unop .i32 .neg (.var pVar)))
          (.assign abVar (.var pVar)))
        (.assign dst (.binop .i32 .sub (.var abVar) (.lit .i32 (BitVec.ofNat 128 r))))
  | .varS nm => .assign dst (.var nm)
  | .unionS a b =>
      let aVar := "__s" ++ depthTag depth ++ "_" ++ "a"
      let bVar := "__s" ++ depthTag depth ++ "_" ++ "b"
      .seq (lowerShapeExprStmt pVar aVar (depth + 1) a)
        (.seq (lowerShapeExprStmt pVar bVar (depth + 1) b)
          (.ifStmt (.binop .i32 .lt (.var aVar) (.var bVar))
            (.assign dst (.var aVar))
            (.assign dst (.var bVar))))
  | .interS a b =>
      let aVar := "__s" ++ depthTag depth ++ "_" ++ "a"
      let bVar := "__s" ++ depthTag depth ++ "_" ++ "b"
      .seq (lowerShapeExprStmt pVar aVar (depth + 1) a)
        (.seq (lowerShapeExprStmt pVar bVar (depth + 1) b)
          (.ifStmt (.binop .i32 .gt (.var aVar) (.var bVar))
            (.assign dst (.var aVar))
            (.assign dst (.var bVar))))
  | .diffS a b =>
      let aVar := "__s" ++ depthTag depth ++ "_" ++ "a"
      let bVar := "__s" ++ depthTag depth ++ "_" ++ "b"
      let nbVar := "__s" ++ depthTag depth ++ "_" ++ "nb"
      .seq (lowerShapeExprStmt pVar aVar (depth + 1) a)
        (.seq (lowerShapeExprStmt pVar bVar (depth + 1) b)
          (.seq (.assign nbVar (.unop .i32 .neg (.var bVar)))
            (.ifStmt (.binop .i32 .gt (.var aVar) (.var nbVar))
              (.assign dst (.var aVar))
              (.assign dst (.var nbVar)))))
  | .moveS s x y z =>
      let pShift := "__s" ++ depthTag depth ++ "_" ++ "p"
      .seq (.assign pShift (.binop .i32 .sub (.var pVar) (.lit .i32 (BitVec.ofInt 128 (x + y + z)))))
           (lowerShapeExprStmt pShift dst (depth + 1) s)
  | .repS s rx ry rz =>
      let pRep := "__s" ++ depthTag depth ++ "_" ++ "r"
      .seq (.assign pRep (lowerClampIdxExpr (rx + ry + rz + 1) (.var pVar)))
           (lowerShapeExprStmt pRep dst (depth + 1) s)

/-- Lower a list of `ShapeDecl.lets` sequentially using `lowerShapeExprStmt`. -/
def lowerShapeLetsStmt (pVar : String) : List (String × ShapeExpr) → CoreStmt → CoreStmt
  | [], tail => tail
  | (nm, e) :: rest, tail =>
      .seq (lowerShapeExprStmt pVar nm 0 e) (lowerShapeLetsStmt pVar rest tail)

/-- **Sub-lowerer 1 (`lowerShape`)**:
    Compiles a `ShapeDecl` into a pure `CoreFn` (`shape_<name>`) evaluating exact CSG SDF
    (`min`/`max`/`max(a,-b)`/`abs`/`move`/`rep`) honoring `d.evalArg`, plus a 64-byte baked
    Morton/Farkas proxy descriptor (`"SDF1"` magic, let count, primitive count, bounding extent). -/
def lowerShape (L : MemoryLayout) (d : ShapeDecl) : CoreFn × List UInt8 :=
  let body :=
    lowerShapeLetsStmt d.paramName d.lets
      (.seq (lowerShapeExprStmt d.evalArg "__sdf_ret" 0 d.body)
            (.returnStmt (.var "__sdf_ret")))
  let params := [(d.paramName, Ty.i32)]
  let fn : CoreFn :=
    { name := "shape_" ++ d.name
      kind := .pure
      isComptime := false
      params := params
      locals := localsForStmt [d.paramName] body
      slices := pureSlicesOf L
      body := body
      retTy := .i32 }
  let prims := shapePrimCount d.body + (d.lets.map (fun pr => shapePrimCount pr.2)).sum
  let bound := Nat.max (shapeBoundExtent d.body) (d.lets.foldl (fun acc pr => Nat.max acc (shapeBoundExtent pr.2)) 0)
  let tbl : List UInt8 :=
    (encodeLE 4 0x31464453).map UInt8.ofNat ++ -- "SDF1"
    (encodeLE 4 d.lets.length).map UInt8.ofNat ++
    (encodeLE 4 prims).map UInt8.ofNat ++
    (encodeLE 4 bound).map UInt8.ofNat ++
    List.replicate 48 0
  (fn, tbl)

/-- Summarize `CortexDecl.entries` into structured descriptor parameters
    `(hotBytes, weightParam, memoryBits, coldDelay, plasticityCount, featureMask)`. -/
def cortexEntrySummary (entries : List CortexEntry) : Nat × Nat × Nat × Nat × Nat × Nat :=
  entries.foldl (fun (hot, wp, memB, cdel, pcnt, mask) e =>
    match e with
    | .hotState sz => (sz, wp, memB, cdel, pcnt, mask ||| 1)
    | .weights _ p _ => (hot, p, memB, cdel, pcnt, mask ||| 2)
    | .dendrites _ _ => (hot, wp, memB, cdel, pcnt, mask ||| 4)
    | .transform _ => (hot, wp, memB, cdel, pcnt, mask ||| 8)
    | .memory _ bits _ => (hot, wp, bits, cdel, pcnt, mask ||| 16)
    | .coldBank _ _ del _ => (hot, wp, memB, del, pcnt, mask ||| 32)
    | .formulaSlab _ _ _ del _ => (hot, wp, memB, del, pcnt, mask ||| 64)
    | .plasticity rs => (hot, wp, memB, cdel, pcnt + rs.length, mask ||| 128))
    (64, 0, 0, 0, 0, 0)

/-- **Sub-lowerer 2 (`lowerCortex`)**:
    Compiles a `CortexDecl` + `PlasticityDecl` into a bounded `CoreFn` (`cortex_<name>`)
    that reads its baked 64-byte codebook/config header from `Segment.table` (encoding
    `minActive`, `maxActive`, `hotBytes`, `weightParam`, `memoryBits`, `coldDelay`,
    `plasticityCount`, `featureMask`), updates its active column count clamped to
    `[minActive, maxActive]`, and stores plasticity & feature telemetry in its 64-byte state slot. -/
def lowerCortex (L : MemoryLayout) (sm : DeclSlotMap) (d : CortexDecl) : CoreFn × List UInt8 :=
  let (stOff, tbOff) := match sm.lookupCortex d.name with
    | some cs => (cs.stateOff, cs.tableOff)
    | none => (0, 0)
  let (hotBytes, weightParam, memBits, coldDelay, plastCount, featMask) := cortexEntrySummary d.entries
  let stSlice := stateSliceOf L
  let maxAct := Nat.max d.minActive d.maxActive
  let body : CoreStmt :=
    .seq (.assign "__act" (.loadE .state (.lit .i32 (BitVec.ofNat 128 stOff)) .i32))
      (.seq (.assign "__wparam" (.loadE .table (.lit .i32 (BitVec.ofNat 128 (tbOff + 12))) .i32))
        (.seq (.assign "__fmask" (.loadE .table (.lit .i32 (BitVec.ofNat 128 (tbOff + 28))) .i32))
          (.seq (.assign "__step_act"
                  (.binop .i32 .add (.var "__act")
                    (.binop .i32 .add (.lit .i32 (BitVec.ofNat 128 (d.minActive + plastCount))) (.var "__wparam"))))
            (.seq
              (.ifStmt (.binop .i32 .gt (.var "__step_act") (.lit .i32 (BitVec.ofNat 128 maxAct)))
                (.assign "__next_act" (.lit .i32 (BitVec.ofNat 128 maxAct)))
                (.ifStmt (.binop .i32 .lt (.var "__step_act") (.lit .i32 (BitVec.ofNat 128 d.minActive)))
                  (.assign "__next_act" (.lit .i32 (BitVec.ofNat 128 d.minActive)))
                  (.assign "__next_act" (.var "__step_act"))))
              (.seq (.store stSlice (.lit .i32 (BitVec.ofNat 128 stOff)) .i32 (.var "__next_act"))
                (.seq (.store stSlice (.lit .i32 (BitVec.ofNat 128 (stOff + 4))) .i32 (.var "__fmask"))
                      (.returnStmt (.var "__next_act"))))))))
  let fn : CoreFn :=
    { name := "cortex_" ++ d.name
      kind := .step
      isComptime := false
      params := []
      locals := localsForStmt [] body
      slices := stepSlicesOf L
      body := body
      retTy := .i32 }
  let tbl : List UInt8 :=
    (encodeLE 4 0x58545243).map UInt8.ofNat ++ -- "CRTX"
    (encodeLE 4 d.minActive).map UInt8.ofNat ++
    (encodeLE 4 maxAct).map UInt8.ofNat ++
    (encodeLE 4 weightParam).map UInt8.ofNat ++
    (encodeLE 4 hotBytes).map UInt8.ofNat ++
    (encodeLE 4 memBits).map UInt8.ofNat ++
    (encodeLE 4 (coldDelay + plastCount * 65536)).map UInt8.ofNat ++
    (encodeLE 4 featMask).map UInt8.ofNat ++
    List.replicate 32 0
  (fn, tbl)

/-- **Sub-lowerer 3 (`lowerStep`)**:
    Compiles a pure bounded `StepDecl` (`let`, `if`, `match`, `repeat(max: K)`, `fold`,
    and calls to earlier `shape_*`/`step_*`) into a terminating `FnKind.pure` `CoreFn`. -/
def lowerStep (L : MemoryLayout) (sm : DeclSlotMap) (d : StepDecl) : CoreFn :=
  let params := d.params.map (fun pr => (pr.1, Ty.i32))
  let body := .seq (lowerExprWithCalls sm false "__ret" 0 d.body) (.returnStmt (.var "__ret"))
  { name := "step_" ++ d.name
    kind := .pure
    isComptime := false
    params := params
    locals := localsForStmt (params.map Prod.fst) body
    slices := pureSlicesOf L
    body := body
    retTy := .i32 }

/-- Emit the compact counted `whileStmt` copying `state[0 .. 4 * nWords)` into `scratch`. -/
def lowerCopyStateToScratch (L : MemoryLayout) (nWords : Nat) : CoreStmt :=
  let scSlice := scratchSliceOf L
  let boff := CoreExpr.binop .i32 .mul (.var "__snap_i") (.lit .i32 4)
  .seq (.assign "__snap_i" (.lit .i32 0))
    (.whileStmt (.binop .i32 .lt (.var "__snap_i") (.lit .i32 (BitVec.ofNat 128 nWords)))
      (.seq (.store scSlice boff .i32 (.loadE .state boff .i32))
            (.assign "__snap_i" (.binop .i32 .add (.var "__snap_i") (.lit .i32 1)))))

/-- Lower a clock rate test against `__tick` (and declared `when` field/channel) into `CoreExpr`. -/
def lowerClockCondExpr (sm : DeclSlotMap) (clkName : String) : CoreExpr :=
  match sm.lookupClock clkName with
  | none => .lit .i32 0
  | some info =>
      match info.rate with
      | .rate1x => .lit .i32 1
      | .rate4x => .binop .i32 .eq (.binop .i32 .rem (.var "__tick") (.lit .i32 4)) (.lit .i32 0)
      | .rate16x => .binop .i32 .eq (.binop .i32 .rem (.var "__tick") (.lit .i32 16)) (.lit .i32 0)
      | .rate64x => .binop .i32 .eq (.binop .i32 .rem (.var "__tick") (.lit .i32 64)) (.lit .i32 0)
      | .delayClock k => .binop .i32 .ge (.var "__tick") (.lit .i32 (BitVec.ofNat 128 k))
      | .whenClock cond =>
          match sm.lookupField cond with
          | some fs => .binop .i32 .ne (.loadE .state (.lit .i32 (BitVec.ofNat 128 fs.off)) .i32) (.lit .i32 0)
          | none =>
              match sm.lookupChan cond with
              | some cs => .binop .i32 .ne (.loadE cs.seg (.lit .i32 (BitVec.ofNat 128 cs.dataOff)) .i32) (.lit .i32 0)
              | none => .binop .i32 .ne (.var "__tick") (.lit .i32 0)

/-- Apply a `ShearOp` (`+=` uses exact wrapping 32-bit add; `^=` uses XOR) to two `CoreExpr`s. -/
def lowerShearUpdateExpr (op : ShearOp) (oldE rhsE : CoreExpr) : CoreExpr :=
  match op with
  | .addEq => wrapAdd32Expr oldE rhsE
  | .xorEq => .binop .i32 .bxor oldE rhsE

-- Lower declarative `DynStmt` and `List DynStmt` directly into compact `CoreStmt`s.
mutual
def lowerDynStmt (L : MemoryLayout) (sm : DeclSlotMap) : DynStmt → CoreStmt
  | .letS x e =>
      if declExprIsPureCore sm e then .assign x (lowerDeclExpr sm false e)
      else lowerExprWithCalls sm false x 0 e
  | .shear tgt op rhs =>
      let stSlice := stateSliceOf L
      let isPure := declExprIsPureCore sm rhs
      let rhsExpr := if isPure then lowerDeclExpr sm false rhs else .var "__sh_rhs"
      let prep := if isPure then .skip else lowerExprWithCalls sm false "__sh_rhs" 0 rhs
      let upd := match tgt with
        | .varT v => .assign v (lowerShearUpdateExpr op (.var v) rhsExpr)
        | .fieldT f idxVar =>
            match sm.lookupField f with
            | some fs =>
                let offE := lowerElemByteOffExpr fs.off fs.card (.var idxVar)
                .store stSlice offE .i32 (lowerShearUpdateExpr op (.loadE .state offE .i32) rhsExpr)
            | none => .skip
        | .entityT en idxVar fld =>
            match sm.lookupEntityField en fld with
            | some efs =>
                let offE := lowerElemByteOffExpr efs.off efs.card (.var idxVar)
                .store stSlice offE .i32 (lowerShearUpdateExpr op (.loadE .state offE .i32) rhsExpr)
            | none => .skip
      if isPure then upd else .seq prep upd
  | .flux f u v q =>
      let stSlice := stateSliceOf L
      match sm.lookupField f with
      | some fs =>
          let qStmt :=
            if declExprIsPureCore sm q then .assign "__flux_q" (lowerDeclExpr sm false q)
            else lowerExprWithCalls sm false "__flux_q" 0 q
          let offU := lowerElemByteOffExpr fs.off fs.card (.var u)
          let offV := lowerElemByteOffExpr fs.off fs.card (.var v)
          .seq qStmt
            (.seq
              (.store stSlice offU .i32 (wrapSub32Expr (.loadE .state offU .i32) (.var "__flux_q")))
              (.store stSlice offV .i32 (wrapAdd32Expr (.loadE .state offV .i32) (.var "__flux_q"))))
      | none => .skip
  | .forEach v dom body =>
      let card := (sm.domainCard dom).getD 0
      .seq (.assign v (.lit .i32 0))
        (.whileStmt (.binop .i32 .lt (.var v) (.lit .i32 (BitVec.ofNat 128 card)))
          (.seq (lowerDynStmts L sm body)
                (.assign v (.binop .i32 .add (.var v) (.lit .i32 1)))))
  | .forEdge u v dom body =>
      match sm.neighborBaseOf dom with
      | some (base, rad) =>
          let card := (sm.domainCard base).getD 0
          let vExpr := lowerClampIdxExpr card
            (.binop .i32 .add (.var u) (.lit .i32 (BitVec.ofNat 128 rad)))
          .seq (.assign u (.lit .i32 0))
            (.whileStmt (.binop .i32 .lt (.var u) (.lit .i32 (BitVec.ofNat 128 card)))
              (.seq (.seq (.assign v vExpr) (lowerDynStmts L sm body))
                    (.assign u (.binop .i32 .add (.var u) (.lit .i32 1)))))
      | none => .skip
  | .spawn poolNm init =>
      let stSlice := stateSliceOf L
      match sm.lookupPool poolNm with
      | some ps =>
          let prep :=
            if declExprIsPureCore sm init then .assign "__sp_val" (lowerDeclExpr sm false init)
            else lowerExprWithCalls sm false "__sp_val" 0 init
          let cntE := CoreExpr.loadE .state (.lit .i32 (BitVec.ofNat 128 ps.countOff)) .i32
          let actOffE := lowerElemByteOffExpr ps.activeOff ps.maxCap (.var "__pool_cnt")
          let dataOffE := lowerElemByteOffExpr ps.dataOff ps.maxCap (.var "__pool_cnt")
          let nextCnt := lowerClampIdxExpr ps.maxCap
            (.binop .i32 .add (.var "__pool_cnt") (.lit .i32 1))
          .seq prep
            (.seq (.assign "__pool_cnt" cntE)
              (.seq (.store stSlice actOffE .i32 (.lit .i32 1))
                (.seq (.store stSlice dataOffE .i32 (.var "__sp_val"))
                      (.store stSlice (.lit .i32 (BitVec.ofNat 128 ps.countOff)) .i32 nextCnt))))
      | none => .skip
  | .retire poolNm idxVar =>
      let stSlice := stateSliceOf L
      match sm.lookupPool poolNm with
      | some ps =>
          let actOffE := lowerElemByteOffExpr ps.activeOff ps.maxCap (.var idxVar)
          let cntE := CoreExpr.loadE .state (.lit .i32 (BitVec.ofNat 128 ps.countOff)) .i32
          .seq (.store stSlice actOffE .i32 (.lit .i32 0))
            (.seq (.assign "__pool_cnt" cntE)
              (.ifStmt (.binop .i32 .gt (.var "__pool_cnt") (.lit .i32 0))
                (.store stSlice (.lit .i32 (BitVec.ofNat 128 ps.countOff)) .i32
                  (.binop .i32 .sub (.var "__pool_cnt") (.lit .i32 1)))
                (.store stSlice (.lit .i32 (BitVec.ofNat 128 ps.countOff)) .i32 (.lit .i32 0))))
      | none => .skip
  | .pushChan ch v =>
      match sm.lookupChan ch with
      | some cs =>
          if cs.dir == .output then
            let outSlice := outputSliceOf L
            let prep :=
              if declExprIsPureCore sm v then .assign "__ch_val" (lowerDeclExpr sm false v)
              else lowerExprWithCalls sm false "__ch_val" 0 v
            let hdE := CoreExpr.loadE .output (.lit .i32 (BitVec.ofNat 128 cs.headOff)) .i32
            let slotOffE := lowerElemByteOffExpr cs.dataOff cs.cap (.var "__ch_hd")
            let nextHd := lowerClampIdxExpr cs.cap (.binop .i32 .add (.var "__ch_hd") (.lit .i32 1))
            .seq prep
              (.seq (.assign "__ch_hd" hdE)
                (.seq (.store outSlice slotOffE .i32 (.var "__ch_val"))
                      (.store outSlice (.lit .i32 (BitVec.ofNat 128 cs.headOff)) .i32 nextHd)))
          else .skip
      | none => .skip
  | .popChan b ch =>
      match sm.lookupChan ch with
      | some cs =>
          let hdE := CoreExpr.loadE cs.seg (.lit .i32 (BitVec.ofNat 128 cs.headOff)) .i32
          let slotOffE := lowerElemByteOffExpr cs.dataOff cs.cap (.var "__ch_hd")
          .seq (.assign "__ch_hd" hdE)
               (.assign b (.loadE cs.seg slotOffE .i32))
      | none => .skip

def lowerDynStmts (L : MemoryLayout) (sm : DeclSlotMap) : List DynStmt → CoreStmt
  | [] => .skip
  | s :: rest => .seq (lowerDynStmt L sm s) (lowerDynStmts L sm rest)
end

/-- Lower all `dynamics` blocks in declaration order into one clock-gated `CoreStmt`. -/
def lowerWorldItems (L : MemoryLayout) (sm : DeclSlotMap) : List WorldItem → CoreStmt
  | [] => .skip
  | .dynamicsDecl d :: rest =>
      let inner :=
        if dynStmtsNeedsSnapshot d.body then
          .seq (lowerCopyStateToScratch L (sm.usedStateBytes / 4)) (lowerDynStmts L sm d.body)
        else lowerDynStmts L sm d.body
      let guarded := .ifStmt (lowerClockCondExpr sm d.clk) inner .skip
      .seq guarded (lowerWorldItems L sm rest)
  | _ :: rest => lowerWorldItems L sm rest

/-- **Sub-lowerer 4 (`lowerDynamics`)**:
    Compiles all `dynamics` blocks of `p` into the canonical `step_world` `CoreFn`
    (`FnKind.step`) that reads `tick` at `state[0..4)`, runs all active `dynamics`
    blocks with `prev` snapshotting, increments `tick`, and returns the new `tick`. -/
def lowerDynamics (L : MemoryLayout) (sm : DeclSlotMap) (p : DeclProg) : CoreFn :=
  let stSlice := stateSliceOf L
  let body : CoreStmt :=
    .seq (.assign "__tick" (.loadE .state (.lit .i32 0) .i32))
      (.seq (lowerWorldItems L sm p.items)
        (.seq (.assign "__next_tick" (.binop .i32 .add (.var "__tick") (.lit .i32 1)))
          (.seq (.store stSlice (.lit .i32 0) .i32 (.var "__next_tick"))
                (.returnStmt (.var "__next_tick")))))
  { name := "step_world"
    kind := .step
    isComptime := false
    params := []
    locals := localsForStmt [] body
    slices := stepSlicesOf L
    body := body
    retTy := .i32 }

/-- Emit `init_world` (`FnKind.step`, placed AFTER `step_world` so `step_world` remains the
    default WGSL entry) initializing every `field`'s declared `initVal` across `[0, card)`. -/
def lowerInitWorld (L : MemoryLayout) (sm : DeclSlotMap) : CoreFn :=
  let stSlice := stateSliceOf L
  let initFields := sm.fields.foldr (fun fs acc =>
    if fs.initVal == 0 then acc
    else
      let boff := CoreExpr.binop .i32 .add (.lit .i32 (BitVec.ofNat 128 fs.off))
        (.binop .i32 .mul (.var "__init_i") (.lit .i32 4))
      let loopS : CoreStmt :=
        .seq (.assign "__init_i" (.lit .i32 0))
          (.whileStmt (.binop .i32 .lt (.var "__init_i") (.lit .i32 (BitVec.ofNat 128 fs.card)))
            (.seq (.store stSlice boff .i32 (.lit .i32 (BitVec.ofNat 128 fs.initVal)))
                  (.assign "__init_i" (.binop .i32 .add (.var "__init_i") (.lit .i32 1)))))
      .seq loopS acc) (.returnStmt (.lit .i32 1))
  { name := "init_world"
    kind := .step
    isComptime := false
    params := []
    locals := localsForStmt [] initFields
    slices := stepSlicesOf L
    body := initFields
    retTy := .i32 }

/-- **Sub-lowerer 5 (`lowerLaws`)**:
    Compiles every `law` strictly into a non-interfering `FnKind.evalFn` (`law_<name>`)
    writing ONLY to `Segment.evalSeg`, and every `probe` strictly into a read-only
    `FnKind.observe` (`probe_<name>`) with ZERO `.store` statements. -/
def lowerLaws (L : MemoryLayout) (sm : DeclSlotMap) (p : DeclProg) : List CoreFn :=
  let evSlice := evalSliceOf L
  p.items.filterMap fun it =>
    match it with
    | .lawDecl d =>
        let evOff := match sm.laws.find? (fun l => l.name == d.name && !l.isProbe) with
          | some ls => ls.evalOff
          | none => 0
        let body : CoreStmt :=
          .seq (lowerExprWithCalls sm false "__law_res" 0 d.expr)
            (.seq (.store evSlice (.lit .i32 (BitVec.ofNat 128 evOff)) .i32 (.var "__law_res"))
                  (.returnStmt (.var "__law_res")))
        some
          { name := "law_" ++ d.name
            kind := .evalFn
            isComptime := false
            params := []
            locals := localsForStmt [] body
            slices := evalLawSlicesOf L
            body := body
            retTy := .i32 }
    | .probeDecl d =>
        let body : CoreStmt :=
          .seq (lowerExprWithCalls sm false "__probe_res" 0 d.expr)
               (.returnStmt (.var "__probe_res"))
        some
          { name := "probe_" ++ d.name
            kind := .observe
            isComptime := false
            params := []
            locals := localsForStmt [] body
            slices := observeProbeSlicesOf L
            body := body
            retTy := .i32 }
    | _ => none

/-- Declarative lowering metadata tags emitted for Phase 25 automatic `wrela-tune` dispatch. -/
structure LowerTags where
  worldName : String
  shapes : List String
  cortices : List String
  dynamics : List String
  laws : List String
  probes : List String
  steps : List String
  localityRadius : Nat
  landauerRewind : Bool
  parallelCommutative : Bool
  deriving DecidableEq, Repr, Inhabited

def buildLowerTags (env : DeclEnv) (p : DeclProg) : LowerTags where
  worldName := p.name
  shapes := p.items.filterMap (fun it => match it with | .shapeDecl d => some d.name | _ => none)
  cortices := p.items.filterMap (fun it => match it with | .cortexDecl d => some d.name | _ => none)
  dynamics := p.items.filterMap (fun it => match it with | .dynamicsDecl d => some d.name | _ => none)
  laws := p.items.filterMap (fun it => match it with | .lawDecl d => some d.name | _ => none)
  probes := p.items.filterMap (fun it => match it with | .probeDecl d => some d.name | _ => none)
  steps := p.items.filterMap (fun it => match it with | .stepDecl d => some d.name | _ => none)
  localityRadius := inferProgLocalityRadius env p
  landauerRewind := p.items.any (fun it =>
    match it with | .dynamicsDecl d => d.rewind == .landauer | _ => false)
  parallelCommutative := checkSoacDeterministic p

/-- Assemble the complete lowered `CoreProg` with callees (`shape_*`, `step_*`) declared BEFORE
    callers (`step_world`, `init_world`, `cortex_*`, `law_*`, `probe_*`), and `tableBytes`
    concatenated in exact declaration order matching `DeclSlotMap.tableOff`! -/
def buildLoweredCoreProg (L : MemoryLayout) (sm : DeclSlotMap) (p : DeclProg) : CoreProg :=
  let shapeFns := p.items.filterMap fun it =>
    match it with | .shapeDecl d => some (lowerShape L d).1 | _ => none
  let stepFns := p.items.filterMap fun it =>
    match it with | .stepDecl d => some (lowerStep L sm d) | _ => none
  let stepWorldFn := lowerDynamics L sm p
  let initWorldFn := lowerInitWorld L sm
  let cortexFns := p.items.filterMap fun it =>
    match it with | .cortexDecl d => some (lowerCortex L sm d).1 | _ => none
  let lawFns := lowerLaws L sm p
  let allFns := shapeFns ++ stepFns ++ [stepWorldFn, initWorldFn] ++ cortexFns ++ lawFns
  let tblBytes := p.items.flatMap fun it =>
    match it with
    | .shapeDecl d => (lowerShape L d).2
    | .cortexDecl d => (lowerCortex L sm d).2
    | _ => []
  { fns := allFns, tableBytes := ofBytesList tblBytes }

/-- Certified output of `lowerDecl`: layout, slot map, `CoreProg`, `WgslShader`, and `LowerTags`. -/
structure DeclLowerResult where
  layout : MemoryLayout
  slotMap : DeclSlotMap
  core : CoreProg
  wgsl : WgslShader
  tags : LowerTags

/-- **Top-Level Certified Lowering Entrypoint (`lowerDecl`)**:
    1. Runs Phase 23 static verification (`checkDeclProg p = true`),
    2. Enforces compiler-temporary hygiene (`noReservedTempNames p = true`),
    3. Synthesizes deterministic 64-byte-aligned `MemoryLayout` & `DeclSlotMap` (`layoutOfDecl`),
    4. Enforces static call/variable/construct lowerability (`checkProgLowerable sm p = true`),
    5. Lowers all items to `CoreProg` and certifies `L.valid && runtimeProgOkBoolLayout L core`
       via `compileWgslLayout`, emitting `LowerTags` for Phase 25 dispatch. -/
def lowerDecl (p : DeclProg) : Option DeclLowerResult :=
  if !checkDeclProg p || !noReservedTempNames p then none
  else
    match buildDeclEnv p, layoutOfDecl p with
    | some env, some (L, sm) =>
        if !checkProgLowerable sm p then none
        else
          let core := buildLoweredCoreProg L sm p
          match compileWgslLayout L core with
          | none => none
          | some wgsl =>
              some
                { layout := L
                  slotMap := sm
                  core := core
                  wgsl := wgsl
                  tags := buildLowerTags env p }
    | _, _ => none

/-! ## 4. Shared Helper Lemmas & `lowerShape_sound` -/

private theorem val_ofTy_i32 (b : BitVec 128) :
    Val.ofTy .i32 b = some (.scalar (Val.maskToWidth 32 b)) := rfl

private theorem val_ofTy_i64 (b : BitVec 128) :
    Val.ofTy .i64 b = some (.scalar (Val.maskToWidth 64 b)) := rfl

private theorem evalStmt_seq_eq (prog : CoreProg) (f : Nat) (kind : FnKind)
    (slices : List SliceRef) (e0 e1 e2 : Env) (m0 m1 m2 : Mem) (c1 c2 : CovMask)
    (s1 s2 : CoreStmt) (fl2 : Flow)
    (h1 : evalStmt prog f kind slices e0 m0 s1 = some (e1, m1, c1, .normal))
    (h2 : evalStmt prog f kind slices e1 m1 s2 = some (e2, m2, c2, fl2)) :
    evalStmt prog (f + 1) kind slices e0 m0 (.seq s1 s2) = some (e2, m2, c1 ||| c2, fl2) := by
  simp only [evalStmt, h1, h2]

private theorem evalStmt_assign_eq (prog : CoreProg) (f : Nat) (kind : FnKind)
    (slices : List SliceRef) (env : Env) (mem : Mem) (x : String) (e : CoreExpr)
    (v : Val) (c : CovMask)
    (he : evalExpr kind slices env mem e = some (v, c)) :
    evalStmt prog (f + 1) kind slices env mem (.assign x e) = some (envSet env x v, mem, c, .normal) := by
  simp only [evalStmt, he]

private theorem evalStmt_return_eq (prog : CoreProg) (f : Nat) (kind : FnKind)
    (slices : List SliceRef) (env : Env) (mem : Mem) (e : CoreExpr)
    (v : Val) (c : CovMask)
    (he : evalExpr kind slices env mem e = some (v, c)) :
    evalStmt prog (f + 1) kind slices env mem (.returnStmt e) = some (env, mem, c, .returnF v) := by
  simp only [evalStmt, he]

private theorem evalStmt_if_true_eq (prog : CoreProg) (f : Nat) (kind : FnKind)
    (slices : List SliceRef) (env env' : Env) (mem mem' : Mem) (cond : CoreExpr)
    (t e : CoreStmt) (bc : BitVec 128) (cc ct : CovMask) (fl : Flow)
    (hc : evalExpr kind slices env mem cond = some (.scalar bc, cc))
    (hne : bc ≠ 0)
    (ht : evalStmt prog f kind slices env mem t = some (env', mem', ct, fl)) :
    evalStmt prog (f + 1) kind slices env mem (.ifStmt cond t e) =
      some (env', mem', cc ||| ct, fl) := by
  simp only [evalStmt, hc, scalarOf, hne, ↓reduceIte, ht]

private theorem evalStmt_if_false_eq (prog : CoreProg) (f : Nat) (kind : FnKind)
    (slices : List SliceRef) (env env' : Env) (mem mem' : Mem) (cond : CoreExpr)
    (t e : CoreStmt) (cc ce : CovMask) (fl : Flow)
    (hc : evalExpr kind slices env mem cond = some (.scalar 0, cc))
    (he : evalStmt prog f kind slices env mem e = some (env', mem', ce, fl)) :
    evalStmt prog (f + 1) kind slices env mem (.ifStmt cond t e) =
      some (env', mem', cc ||| ce, fl) := by
  simp only [evalStmt, hc, scalarOf, ↓reduceIte, he]

private theorem evalStmt_seq_combine (prog : CoreProg) (kind : FnKind) (slices : List SliceRef)
    (e0 e1 e2 : Env) (m0 m1 m2 : Mem) (f1 f2 : Nat) (c1 c2 : CovMask)
    (s1 s2 : CoreStmt) (fl2 : Flow)
    (h1 : evalStmt prog f1 kind slices e0 m0 s1 = some (e1, m1, c1, .normal))
    (h2 : evalStmt prog f2 kind slices e1 m1 s2 = some (e2, m2, c2, fl2)) :
    ∃ f c, evalStmt prog f kind slices e0 m0 (.seq s1 s2) = some (e2, m2, c, fl2) := by
  let f := Nat.max f1 f2
  have h1' := (rvsdg_evalStmt_fuel_mono prog f1 f (Nat.le_max_left _ _)).1 _ _ _ _ _ _ h1
  have h2' := (rvsdg_evalStmt_fuel_mono prog f2 f (Nat.le_max_right _ _)).1 _ _ _ _ _ _ h2
  exact ⟨f + 1, c1 ||| c2, evalStmt_seq_eq prog f kind slices e0 e1 e2 m0 m1 m2 c1 c2 s1 s2 fl2 h1' h2'⟩

private theorem evalExpr_lowerClampIdxExpr_gen (kind : FnKind) (slices : List SliceRef)
    (mem : Mem) (env : Env) (card : Nat) (idxE : CoreExpr) (vi : BitVec 128) (ci : CovMask)
    (hidx : evalExpr kind slices env mem idxE = some (.scalar vi, ci)) :
    ∃ c, evalExpr kind slices env mem (lowerClampIdxExpr card idxE) =
      some (.scalar (declClampIdx card vi), c) := by
  unfold lowerClampIdxExpr declClampIdx
  cases hp : isPow2U31 card with
  | true =>
      simp only [↓reduceIte, evalExpr, hidx, scalarOf]
      exact ⟨_, rfl⟩
  | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, evalExpr, hidx, scalarOf]
      exact ⟨_, rfl⟩

private theorem evalExpr_wrapAdd32 (kind : FnKind) (slices : List SliceRef)
    (mem : Mem) (env : Env) (aE bE : CoreExpr) (va vb : BitVec 128) (ca cb : CovMask)
    (ha : evalExpr kind slices env mem aE = some (.scalar va, ca))
    (hb : evalExpr kind slices env mem bE = some (.scalar vb, cb)) :
    ∃ c, evalExpr kind slices env mem (wrapAdd32Expr aE bE) =
      some (.scalar (declWrapAdd32 va vb), c) := by
  unfold wrapAdd32Expr declWrapAdd32
  simp only [evalExpr, ha, hb, val_ofTy_i64, val_ofTy_i32, Option.map_some, Option.bind_some, scalarOf]
  exact ⟨_, rfl⟩

private theorem evalExpr_wrapSub32 (kind : FnKind) (slices : List SliceRef)
    (mem : Mem) (env : Env) (aE bE : CoreExpr) (va vb : BitVec 128) (ca cb : CovMask)
    (ha : evalExpr kind slices env mem aE = some (.scalar va, ca))
    (hb : evalExpr kind slices env mem bE = some (.scalar vb, cb)) :
    ∃ c, evalExpr kind slices env mem (wrapSub32Expr aE bE) =
      some (.scalar (declWrapSub32 va vb), c) := by
  unfold wrapSub32Expr declWrapSub32
  simp only [evalExpr, ha, hb, val_ofTy_i64, val_ofTy_i32, Option.map_some, Option.bind_some, scalarOf]
  exact ⟨_, rfl⟩

private theorem evalExpr_lowerBinOpExpr (kind : FnKind) (slices : List SliceRef)
    (mem : Mem) (env : Env) (op : DeclBinOp) (aE bE : CoreExpr) (va vb : BitVec 128) (ca cb : CovMask)
    (ha : evalExpr kind slices env mem aE = some (.scalar va, ca))
    (hb : evalExpr kind slices env mem bE = some (.scalar vb, cb)) :
    ∃ c, evalExpr kind slices env mem (lowerBinOpExpr op aE bE) =
      some (.scalar (evalDeclBinOp op va vb), c) := by
  cases op <;> simp only [lowerBinOpExpr, evalDeclBinOp, declBoolNorm, evalExpr, ha, hb,
    val_ofTy_i32, scalarOf] <;> exact ⟨_, rfl⟩

private theorem envLookup_set_self (env : Env) (x : String) (v : Val) :
    envLookup (envSet env x v) x = some v := by
  simp [envLookup, envSet]

private theorem envLookup_set_ne (env : Env) (x y : String) (v : Val) (hne : (x == y) = false) :
    envLookup (envSet env x v) y = envLookup env y := by
  simp [envLookup, envSet, hne]

private theorem startsWith_double_underscore (sfx : String) :
    isReservedTemp ("__" ++ sfx) = true := by
  unfold isReservedTemp
  rw [String.toList_append, show ("__").toList = ['_', '_'] from rfl]
  rfl

private theorem replicate_x_sep_inj : ∀ (d1 d2 : Nat) (s1 s2 : List Char),
    List.replicate d1 'x' ++ '_' :: s1 = List.replicate d2 'x' ++ '_' :: s2 → d1 = d2
  | 0, 0, _, _, _ => rfl
  | 0, _ + 1, _, _, h => by simp [List.replicate_succ] at h
  | _ + 1, 0, _, _, h => by simp [List.replicate_succ] at h
  | d1 + 1, d2 + 1, s1, s2, h => by
      simp only [List.replicate_succ, List.cons_append, List.cons.injEq] at h
      exact congrArg Nat.succ (replicate_x_sep_inj d1 d2 s1 s2 h.2)

private theorem tempName_ne_of_depth_ne (tag : String) (d1 d2 : Nat) (s1 s2 : String)
    (hne : d1 ≠ d2) :
    tag ++ depthTag d1 ++ "_" ++ s1 ≠ tag ++ depthTag d2 ++ "_" ++ s2 := by
  intro h
  have hL : (tag ++ depthTag d1 ++ "_" ++ s1).toList = (tag ++ depthTag d2 ++ "_" ++ s2).toList :=
    congrArg String.toList h
  simp only [String.toList_append, depthTag, String.toList_ofList, List.append_assoc] at hL
  have hL' := List.append_cancel_left hL
  rw [show ("_").toList = ['_'] from rfl] at hL'
  exact hne (replicate_x_sep_inj d1 d2 s1.toList s2.toList (by simpa using hL'))

private theorem tempName_ne_of_sfx_ne (tag : String) (d : Nat) (s1 s2 : String)
    (hne : s1 ≠ s2) :
    tag ++ depthTag d ++ "_" ++ s1 ≠ tag ++ depthTag d ++ "_" ++ s2 := by
  intro h
  have hL : (tag ++ depthTag d ++ "_" ++ s1).toList = (tag ++ depthTag d ++ "_" ++ s2).toList :=
    congrArg String.toList h
  simp only [String.toList_append, List.append_assoc] at hL
  have h1 := List.append_cancel_left hL
  have h2 := List.append_cancel_left h1
  have h3 := List.append_cancel_left h2
  exact hne (String.toList_inj.mp h3)

/-- Predicate: `x` is a `lowerShapeExprStmt` internal temporary created at depth `≥ d`. -/
def isShapeTempGe (d : Nat) (x : String) : Prop :=
  ∃ d' sfx, d ≤ d' ∧ x = "__s" ++ depthTag d' ++ "_" ++ sfx

private theorem isShapeTempGe_mono {d1 d2 : Nat} {x : String} (hle : d1 ≤ d2)
    (h : isShapeTempGe d2 x) : isShapeTempGe d1 x := by
  obtain ⟨d', sfx, hd, rfl⟩ := h
  exact ⟨d', sfx, Nat.le_trans hle hd, rfl⟩

private theorem isReservedTemp_shape (d : Nat) (sfx : String) :
    isReservedTemp ("__s" ++ depthTag d ++ "_" ++ sfx) = true := by
  unfold isReservedTemp
  simp only [String.toList_append, show ("__s").toList = ['_', '_', 's'] from rfl, List.cons_append]

private theorem isReservedTemp_expr (d : Nat) (sfx : String) :
    isReservedTemp ("__e" ++ depthTag d ++ "_" ++ sfx) = true := by
  unfold isReservedTemp
  simp only [String.toList_append, show ("__e").toList = ['_', '_', 'e'] from rfl, List.cons_append]

private theorem not_isShapeTempGe_of_user {d : Nat} {x : String} (hu : isReservedTemp x = false) :
    ¬ isShapeTempGe d x := by
  intro ⟨d', sfx, _, hx⟩
  rw [hx, isReservedTemp_shape] at hu; cases hu

private theorem not_isShapeTempGe_of_lt {d d' : Nat} (hlt : d < d') (sfx : String) :
    ¬ isShapeTempGe d' ("__s" ++ depthTag d ++ "_" ++ sfx) := by
  intro ⟨d2, sfx2, hle, heq⟩
  exact tempName_ne_of_depth_ne "__s" d d2 sfx sfx2 (by omega) heq

private theorem evalStmt_abs_helper (prog : CoreProg) (kind : FnKind) (slices : List SliceRef)
    (env : Env) (mem : Mem) (pVar abVar : String) (pVal : BitVec 128)
    (hpv : envLookup env pVar = some (.scalar pVal)) :
    ∃ c, evalStmt prog 2 kind slices env mem
      (.ifStmt (.binop .i32 .lt (.var pVar) (.lit .i32 0))
        (.assign abVar (.unop .i32 .neg (.var pVar)))
        (.assign abVar (.var pVar))) =
      some (envSet env abVar (.scalar (declAbsI32 pVal)), mem, c, .normal) := by
  have hcond : evalExpr kind slices env mem (.binop .i32 .lt (.var pVar) (.lit .i32 0)) =
      some (.scalar (evalBinop .i32 .lt pVal 0).1, 0 ||| 0 ||| (evalBinop .i32 .lt pVal 0).2) := by
    simp only [evalExpr, hpv, val_ofTy_i32, Option.map_some, scalarOf]; rfl
  unfold declAbsI32
  by_cases hlt : (evalBinop .i32 .lt pVal 0).1 = 0
  · have hneF : ((evalBinop .i32 .lt pVal 0).1 != 0) = false := by rw [hlt]; rfl
    simp only [hneF, Bool.false_eq_true, ↓reduceIte]
    rw [hlt] at hcond
    have hbr := evalStmt_assign_eq prog 0 kind slices env mem abVar (.var pVar) (.scalar pVal) 0 (by simp [evalExpr, hpv])
    exact ⟨_, evalStmt_if_false_eq prog 1 kind slices env _ mem mem _ _ _ _ _ .normal hcond hbr⟩
  · have hneT : ((evalBinop .i32 .lt pVal 0).1 != 0) = true := bne_iff_ne.mpr hlt
    simp only [hneT, ↓reduceIte]
    have hneg : evalExpr kind slices env mem (.unop .i32 .neg (.var pVar)) =
        some (.scalar (evalUnop .i32 .neg pVal).1, 0 ||| (evalUnop .i32 .neg pVal).2) := by
      simp only [evalExpr, hpv, Option.map_some, scalarOf]
    have hbr := evalStmt_assign_eq prog 0 kind slices env mem abVar _ _ _ hneg
    exact ⟨_, evalStmt_if_true_eq prog 1 kind slices env _ mem mem _ _ _ _ _ _ .normal hcond hlt hbr⟩

private theorem evalStmt_minmax_helper (prog : CoreProg) (kind : FnKind) (slices : List SliceRef)
    (env : Env) (mem : Mem) (aVar bVar dst : String) (da db : BitVec 128) (isMax : Bool)
    (ha : envLookup env aVar = some (.scalar da))
    (hb : envLookup env bVar = some (.scalar db)) :
    ∃ c, evalStmt prog 2 kind slices env mem
      (.ifStmt (.binop .i32 (if isMax then .gt else .lt) (.var aVar) (.var bVar))
        (.assign dst (.var aVar))
        (.assign dst (.var bVar))) =
      some (envSet env dst (.scalar (if isMax then declMaxI32 da db else declMinI32 da db)),
            mem, c, .normal) := by
  cases isMax with
  | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      have hcond : evalExpr kind slices env mem (.binop .i32 .lt (.var aVar) (.var bVar)) =
          some (.scalar (evalBinop .i32 .lt da db).1, 0 ||| 0 ||| (evalBinop .i32 .lt da db).2) := by
        simp only [evalExpr, ha, hb, Option.map_some, scalarOf]
      unfold declMinI32
      by_cases hlt : (evalBinop .i32 .lt da db).1 = 0
      · have hneF : ((evalBinop .i32 .lt da db).1 != 0) = false := by rw [hlt]; rfl
        simp only [hneF, Bool.false_eq_true, ↓reduceIte]
        rw [hlt] at hcond
        have hbr := evalStmt_assign_eq prog 0 kind slices env mem dst (.var bVar) (.scalar db) 0 (by simp [evalExpr, hb])
        exact ⟨_, evalStmt_if_false_eq prog 1 kind slices env _ mem mem _ _ _ _ _ .normal hcond hbr⟩
      · have hneT : ((evalBinop .i32 .lt da db).1 != 0) = true := bne_iff_ne.mpr hlt
        simp only [hneT, ↓reduceIte]
        have hbr := evalStmt_assign_eq prog 0 kind slices env mem dst (.var aVar) (.scalar da) 0 (by simp [evalExpr, ha])
        exact ⟨_, evalStmt_if_true_eq prog 1 kind slices env _ mem mem _ _ _ _ _ _ .normal hcond hlt hbr⟩
  | true =>
      simp only [↓reduceIte]
      have hcond : evalExpr kind slices env mem (.binop .i32 .gt (.var aVar) (.var bVar)) =
          some (.scalar (evalBinop .i32 .gt da db).1, 0 ||| 0 ||| (evalBinop .i32 .gt da db).2) := by
        simp only [evalExpr, ha, hb, Option.map_some, scalarOf]
      unfold declMaxI32
      by_cases hgt : (evalBinop .i32 .gt da db).1 = 0
      · have hneF : ((evalBinop .i32 .gt da db).1 != 0) = false := by rw [hgt]; rfl
        simp only [hneF, Bool.false_eq_true, ↓reduceIte]
        rw [hgt] at hcond
        have hbr := evalStmt_assign_eq prog 0 kind slices env mem dst (.var bVar) (.scalar db) 0 (by simp [evalExpr, hb])
        exact ⟨_, evalStmt_if_false_eq prog 1 kind slices env _ mem mem _ _ _ _ _ .normal hcond hbr⟩
      · have hneT : ((evalBinop .i32 .gt da db).1 != 0) = true := bne_iff_ne.mpr hgt
        simp only [hneT, ↓reduceIte]
        have hbr := evalStmt_assign_eq prog 0 kind slices env mem dst (.var aVar) (.scalar da) 0 (by simp [evalExpr, ha])
        exact ⟨_, evalStmt_if_true_eq prog 1 kind slices env _ mem mem _ _ _ _ _ _ .normal hcond hgt hbr⟩

/-- Structural soundness of `lowerShapeExprStmt` for all 8 `ShapeExpr` forms (`box`, `sphere`,
    `var`, `union |` = `min`, `inter &` = `max`, `diff \` = `max(a,-b)`, `@ move`, `@ rep`),
    preserving every variable `y` outside `{dst} ∪ isShapeTempGe depth`. -/
private theorem evalStmt_lowerShapeExprStmt_sound (prog : CoreProg) (kind : FnKind)
    (slices : List SliceRef) (mem : Mem) :
    ∀ (s : ShapeExpr) (pVar dst : String) (depth : Nat) (lets env : Env) (pVal res : BitVec 128),
      shapeExprNoReservedVars s = true →
      ¬ isShapeTempGe depth pVar →
      envSubUser lets env →
      envLookup env pVar = some (.scalar pVal) →
      evalDeclShapeExpr lets pVal s = some res →
      ∃ f env' c,
        evalStmt prog f kind slices env mem (lowerShapeExprStmt pVar dst depth s) =
          some (env', mem, c, .normal) ∧
        envLookup env' dst = some (.scalar res) ∧
        (∀ y, y ≠ dst → ¬ isShapeTempGe depth y → envLookup env' y = envLookup env y) := by
  intro s
  induction s with
  | boxS x y z =>
      intro pVar dst depth lets env pVal res _ _ _ hpv hev
      simp only [evalDeclShapeExpr, Option.some.injEq] at hev; subst hev
      let abVar := "__s" ++ depthTag depth ++ "_" ++ "ab"
      obtain ⟨c1, hif⟩ := evalStmt_abs_helper prog kind slices env mem pVar abVar pVal hpv
      let env1 := envSet env abVar (.scalar (declAbsI32 pVal))
      have hsub : evalExpr kind slices env1 mem
          (.binop .i32 .sub (.var abVar) (.lit .i32 (BitVec.ofNat 128 (x + y + z)))) =
          some (.scalar (evalBinop .i32 .sub (declAbsI32 pVal) (Val.maskToWidth 32 (BitVec.ofNat 128 (x + y + z)))).1,
            0 ||| 0 ||| (evalBinop .i32 .sub (declAbsI32 pVal) (Val.maskToWidth 32 (BitVec.ofNat 128 (x + y + z)))).2) := by
        simp only [evalExpr, env1, envLookup_set_self, val_ofTy_i32, Option.map_some, scalarOf]
      have hst2 := evalStmt_assign_eq prog 1 kind slices env1 mem dst _ _ _ hsub
      refine ⟨3, envSet env1 dst (.scalar _), _,
        evalStmt_seq_eq prog 2 kind slices env env1 _ mem mem mem _ _ _ _ .normal hif hst2,
        envLookup_set_self _ _ _, ?_⟩
      intro y hyd hynt
      have hne1 : (dst == y) = false := beq_false_of_ne hyd.symm
      have hne2 : (abVar == y) = false := beq_false_of_ne (fun h => hynt ⟨depth, "ab", Nat.le_refl _, h.symm⟩)
      simp [env1, envLookup_set_ne, hne1, hne2]
  | sphereS r =>
      intro pVar dst depth lets env pVal res _ _ _ hpv hev
      simp only [evalDeclShapeExpr, Option.some.injEq] at hev; subst hev
      let abVar := "__s" ++ depthTag depth ++ "_" ++ "ab"
      obtain ⟨c1, hif⟩ := evalStmt_abs_helper prog kind slices env mem pVar abVar pVal hpv
      let env1 := envSet env abVar (.scalar (declAbsI32 pVal))
      have hsub : evalExpr kind slices env1 mem
          (.binop .i32 .sub (.var abVar) (.lit .i32 (BitVec.ofNat 128 r))) =
          some (.scalar (evalBinop .i32 .sub (declAbsI32 pVal) (Val.maskToWidth 32 (BitVec.ofNat 128 r))).1,
            0 ||| 0 ||| (evalBinop .i32 .sub (declAbsI32 pVal) (Val.maskToWidth 32 (BitVec.ofNat 128 r))).2) := by
        simp only [evalExpr, env1, envLookup_set_self, val_ofTy_i32, Option.map_some, scalarOf]
      have hst2 := evalStmt_assign_eq prog 1 kind slices env1 mem dst _ _ _ hsub
      refine ⟨3, envSet env1 dst (.scalar _), _,
        evalStmt_seq_eq prog 2 kind slices env env1 _ mem mem mem _ _ _ _ .normal hif hst2,
        envLookup_set_self _ _ _, ?_⟩
      intro y hyd hynt
      have hne1 : (dst == y) = false := beq_false_of_ne hyd.symm
      have hne2 : (abVar == y) = false := beq_false_of_ne (fun h => hynt ⟨depth, "ab", Nat.le_refl _, h.symm⟩)
      simp [env1, envLookup_set_ne, hne1, hne2]
  | varS nm =>
      intro pVar dst depth lets env pVal res hnr _ hag _ hev
      simp only [shapeExprNoReservedVars, Bool.not_eq_true'] at hnr
      simp only [evalDeclShapeExpr] at hev
      have hl : envLookup env nm = some (.scalar res) := by
        cases h0 : envLookup lets nm with
        | none => simp [h0] at hev
        | some v =>
            cases v with
            | scalar b =>
                simp [h0, scalarOf] at hev; subst hev
                exact hag nm (.scalar b) hnr h0
            | _ => simp [h0, scalarOf] at hev
      have hst := evalStmt_assign_eq prog 0 kind slices env mem dst (.var nm) (.scalar res) 0 (by simp [evalExpr, hl])
      refine ⟨1, envSet env dst (.scalar res), 0, hst, envLookup_set_self _ _ _, ?_⟩
      intro y hyd _
      exact envLookup_set_ne env dst y (.scalar res) (beq_false_of_ne hyd.symm)
  | unionS a b iha ihb =>
      intro pVar dst depth lets env pVal res hnr hpn hag hpv hev
      simp only [shapeExprNoReservedVars, Bool.and_eq_true] at hnr
      simp only [evalDeclShapeExpr] at hev
      cases ha : evalDeclShapeExpr lets pVal a with
      | none => simp [ha] at hev
      | some da =>
          cases hb : evalDeclShapeExpr lets pVal b with
          | none => simp [ha, hb] at hev
          | some db =>
              simp only [ha, hb, Option.some.injEq] at hev; subst hev
              let aVar := "__s" ++ depthTag depth ++ "_" ++ "a"
              let bVar := "__s" ++ depthTag depth ++ "_" ++ "b"
              have hpn1 : ¬ isShapeTempGe (depth + 1) pVar := fun h => hpn (isShapeTempGe_mono (Nat.le_succ _) h)
              obtain ⟨f1, env1, c1, hs1, hla1, hpr1⟩ := iha pVar aVar (depth + 1) lets env pVal da hnr.1 hpn1 hag hpv ha
              have hag1 : envSubUser lets env1 := fun u vu hu hlu => by
                rw [hpr1 u (fun he => by rw [he, isReservedTemp_shape] at hu; cases hu) (not_isShapeTempGe_of_user hu)]
                exact hag u vu hu hlu
              have hpv1 : envLookup env1 pVar = some (.scalar pVal) := by
                rw [hpr1 pVar (fun he => hpn ⟨depth, "a", Nat.le_refl _, he⟩) hpn1, hpv]
              obtain ⟨f2, env2, c2, hs2, hlb2, hpr2⟩ := ihb pVar bVar (depth + 1) lets env1 pVal db hnr.2 hpn1 hag1 hpv1 hb
              have hla2 : envLookup env2 aVar = some (.scalar da) := by
                rw [hpr2 aVar (tempName_ne_of_sfx_ne "__s" depth "a" "b" (by decide))
                    (not_isShapeTempGe_of_lt (Nat.lt_succ_self depth) "a"), hla1]
              obtain ⟨c3, hmin⟩ := evalStmt_minmax_helper prog kind slices env2 mem aVar bVar dst da db false hla2 hlb2
              obtain ⟨f23, c23, hs23⟩ := evalStmt_seq_combine prog kind slices env1 env2 _ mem mem mem f2 2 c2 c3 _ _ .normal hs2 hmin
              obtain ⟨f123, c123, hs123⟩ := evalStmt_seq_combine prog kind slices env env1 _ mem mem mem f1 f23 c1 c23 _ _ .normal hs1 hs23
              refine ⟨f123, envSet env2 dst (.scalar (declMinI32 da db)), c123, hs123,
                envLookup_set_self _ _ _, ?_⟩
              intro y hyd hynt
              have hynt1 : ¬ isShapeTempGe (depth + 1) y := fun h => hynt (isShapeTempGe_mono (Nat.le_succ _) h)
              have hneD : (dst == y) = false := beq_false_of_ne hyd.symm
              rw [envLookup_set_ne _ _ _ _ hneD,
                hpr2 y (fun h => hynt ⟨depth, "b", Nat.le_refl _, h⟩) hynt1,
                hpr1 y (fun h => hynt ⟨depth, "a", Nat.le_refl _, h⟩) hynt1]
  | interS a b iha ihb =>
      intro pVar dst depth lets env pVal res hnr hpn hag hpv hev
      simp only [shapeExprNoReservedVars, Bool.and_eq_true] at hnr
      simp only [evalDeclShapeExpr] at hev
      cases ha : evalDeclShapeExpr lets pVal a with
      | none => simp [ha] at hev
      | some da =>
          cases hb : evalDeclShapeExpr lets pVal b with
          | none => simp [ha, hb] at hev
          | some db =>
              simp only [ha, hb, Option.some.injEq] at hev; subst hev
              let aVar := "__s" ++ depthTag depth ++ "_" ++ "a"
              let bVar := "__s" ++ depthTag depth ++ "_" ++ "b"
              have hpn1 : ¬ isShapeTempGe (depth + 1) pVar := fun h => hpn (isShapeTempGe_mono (Nat.le_succ _) h)
              obtain ⟨f1, env1, c1, hs1, hla1, hpr1⟩ := iha pVar aVar (depth + 1) lets env pVal da hnr.1 hpn1 hag hpv ha
              have hag1 : envSubUser lets env1 := fun u vu hu hlu => by
                rw [hpr1 u (fun he => by rw [he, isReservedTemp_shape] at hu; cases hu) (not_isShapeTempGe_of_user hu)]
                exact hag u vu hu hlu
              have hpv1 : envLookup env1 pVar = some (.scalar pVal) := by
                rw [hpr1 pVar (fun he => hpn ⟨depth, "a", Nat.le_refl _, he⟩) hpn1, hpv]
              obtain ⟨f2, env2, c2, hs2, hlb2, hpr2⟩ := ihb pVar bVar (depth + 1) lets env1 pVal db hnr.2 hpn1 hag1 hpv1 hb
              have hla2 : envLookup env2 aVar = some (.scalar da) := by
                rw [hpr2 aVar (tempName_ne_of_sfx_ne "__s" depth "a" "b" (by decide))
                    (not_isShapeTempGe_of_lt (Nat.lt_succ_self depth) "a"), hla1]
              obtain ⟨c3, hmax⟩ := evalStmt_minmax_helper prog kind slices env2 mem aVar bVar dst da db true hla2 hlb2
              obtain ⟨f23, c23, hs23⟩ := evalStmt_seq_combine prog kind slices env1 env2 _ mem mem mem f2 2 c2 c3 _ _ .normal hs2 hmax
              obtain ⟨f123, c123, hs123⟩ := evalStmt_seq_combine prog kind slices env env1 _ mem mem mem f1 f23 c1 c23 _ _ .normal hs1 hs23
              refine ⟨f123, envSet env2 dst (.scalar (declMaxI32 da db)), c123, hs123,
                envLookup_set_self _ _ _, ?_⟩
              intro y hyd hynt
              have hynt1 : ¬ isShapeTempGe (depth + 1) y := fun h => hynt (isShapeTempGe_mono (Nat.le_succ _) h)
              have hneD : (dst == y) = false := beq_false_of_ne hyd.symm
              rw [envLookup_set_ne _ _ _ _ hneD,
                hpr2 y (fun h => hynt ⟨depth, "b", Nat.le_refl _, h⟩) hynt1,
                hpr1 y (fun h => hynt ⟨depth, "a", Nat.le_refl _, h⟩) hynt1]
  | diffS a b iha ihb =>
      intro pVar dst depth lets env pVal res hnr hpn hag hpv hev
      simp only [shapeExprNoReservedVars, Bool.and_eq_true] at hnr
      simp only [evalDeclShapeExpr] at hev
      cases ha : evalDeclShapeExpr lets pVal a with
      | none => simp [ha] at hev
      | some da =>
          cases hb : evalDeclShapeExpr lets pVal b with
          | none => simp [ha, hb] at hev
          | some db =>
              simp only [ha, hb, Option.some.injEq] at hev; subst hev
              let aVar := "__s" ++ depthTag depth ++ "_" ++ "a"
              let bVar := "__s" ++ depthTag depth ++ "_" ++ "b"
              let nbVar := "__s" ++ depthTag depth ++ "_" ++ "nb"
              have hpn1 : ¬ isShapeTempGe (depth + 1) pVar := fun h => hpn (isShapeTempGe_mono (Nat.le_succ _) h)
              obtain ⟨f1, env1, c1, hs1, hla1, hpr1⟩ := iha pVar aVar (depth + 1) lets env pVal da hnr.1 hpn1 hag hpv ha
              have hag1 : envSubUser lets env1 := fun u vu hu hlu => by
                rw [hpr1 u (fun he => by rw [he, isReservedTemp_shape] at hu; cases hu) (not_isShapeTempGe_of_user hu)]
                exact hag u vu hu hlu
              have hpv1 : envLookup env1 pVar = some (.scalar pVal) := by
                rw [hpr1 pVar (fun he => hpn ⟨depth, "a", Nat.le_refl _, he⟩) hpn1, hpv]
              obtain ⟨f2, env2, c2, hs2, hlb2, hpr2⟩ := ihb pVar bVar (depth + 1) lets env1 pVal db hnr.2 hpn1 hag1 hpv1 hb
              have hla2 : envLookup env2 aVar = some (.scalar da) := by
                rw [hpr2 aVar (tempName_ne_of_sfx_ne "__s" depth "a" "b" (by decide))
                    (not_isShapeTempGe_of_lt (Nat.lt_succ_self depth) "a"), hla1]
              have hnegE : evalExpr kind slices env2 mem (.unop .i32 .neg (.var bVar)) =
                  some (.scalar (evalUnop .i32 .neg db).1, 0 ||| (evalUnop .i32 .neg db).2) := by
                simp only [evalExpr, hlb2, Option.map_some, scalarOf]
              let env3 := envSet env2 nbVar (.scalar (evalUnop .i32 .neg db).1)
              have hsNeg := evalStmt_assign_eq prog 0 kind slices env2 mem nbVar _ _ _ hnegE
              have hla3 : envLookup env3 aVar = some (.scalar da) := by
                rw [envLookup_set_ne _ _ _ _ (beq_false_of_ne (tempName_ne_of_sfx_ne "__s" depth "nb" "a" (by decide))), hla2]
              have hlnb3 : envLookup env3 nbVar = some (.scalar (evalUnop .i32 .neg db).1) := envLookup_set_self _ _ _
              obtain ⟨c4, hmax⟩ := evalStmt_minmax_helper prog kind slices env3 mem aVar nbVar dst da (evalUnop .i32 .neg db).1 true hla3 hlnb3
              obtain ⟨f34, c34, hs34⟩ := evalStmt_seq_combine prog kind slices env2 env3 _ mem mem mem 1 2 _ c4 _ _ .normal hsNeg hmax
              obtain ⟨f234, c234, hs234⟩ := evalStmt_seq_combine prog kind slices env1 env2 _ mem mem mem f2 f34 c2 c34 _ _ .normal hs2 hs34
              obtain ⟨f1234, c1234, hs1234⟩ := evalStmt_seq_combine prog kind slices env env1 _ mem mem mem f1 f234 c1 c234 _ _ .normal hs1 hs234
              refine ⟨f1234, envSet env3 dst (.scalar (declMaxI32 da (evalUnop .i32 .neg db).1)), c1234, hs1234,
                envLookup_set_self _ _ _, ?_⟩
              intro y hyd hynt
              have hynt1 : ¬ isShapeTempGe (depth + 1) y := fun h => hynt (isShapeTempGe_mono (Nat.le_succ _) h)
              have hneD : (dst == y) = false := beq_false_of_ne hyd.symm
              have hneNB : (nbVar == y) = false := beq_false_of_ne (fun h => hynt ⟨depth, "nb", Nat.le_refl _, h.symm⟩)
              rw [envLookup_set_ne _ _ _ _ hneD, envLookup_set_ne _ _ _ _ hneNB,
                hpr2 y (fun h => hynt ⟨depth, "b", Nat.le_refl _, h⟩) hynt1,
                hpr1 y (fun h => hynt ⟨depth, "a", Nat.le_refl _, h⟩) hynt1]
  | moveS s x y z ih =>
      intro pVar dst depth lets env pVal res hnr _ hag hpv hev
      simp only [shapeExprNoReservedVars] at hnr
      simp only [evalDeclShapeExpr] at hev
      let pShift := "__s" ++ depthTag depth ++ "_" ++ "p"
      let p' := (evalBinop .i32 .sub pVal (Val.maskToWidth 32 (BitVec.ofInt 128 (x + y + z)))).1
      have hsub : evalExpr kind slices env mem
          (.binop .i32 .sub (.var pVar) (.lit .i32 (BitVec.ofInt 128 (x + y + z)))) =
          some (.scalar p', 0 ||| 0 ||| (evalBinop .i32 .sub pVal (Val.maskToWidth 32 (BitVec.ofInt 128 (x + y + z)))).2) := by
        simp only [evalExpr, hpv, val_ofTy_i32, Option.map_some, scalarOf]; rfl
      let env1 := envSet env pShift (.scalar p')
      have hs1 := evalStmt_assign_eq prog 0 kind slices env mem pShift _ _ _ hsub
      have hag1 : envSubUser lets env1 := envSubUser_set_temp hag pShift (isReservedTemp_shape depth "p") _
      have hpv1 : envLookup env1 pShift = some (.scalar p') := envLookup_set_self _ _ _
      have hpsn : ¬ isShapeTempGe (depth + 1) pShift := not_isShapeTempGe_of_lt (Nat.lt_succ_self depth) "p"
      obtain ⟨f2, env2, c2, hs2, hld2, hpr2⟩ := ih pShift dst (depth + 1) lets env1 p' res hnr hpsn hag1 hpv1 hev
      obtain ⟨f12, c12, hs12⟩ := evalStmt_seq_combine prog kind slices env env1 env2 mem mem mem 1 f2 _ c2 _ _ .normal hs1 hs2
      refine ⟨f12, env2, c12, hs12, hld2, ?_⟩
      intro yv hyd hynt
      have hynt1 : ¬ isShapeTempGe (depth + 1) yv := fun h => hynt (isShapeTempGe_mono (Nat.le_succ _) h)
      have hneP : (pShift == yv) = false := beq_false_of_ne (fun h => hynt ⟨depth, "p", Nat.le_refl _, h.symm⟩)
      rw [hpr2 yv hyd hynt1, envLookup_set_ne _ _ _ _ hneP]
  | repS s rx ry rz ih =>
      intro pVar dst depth lets env pVal res hnr _ hag hpv hev
      simp only [shapeExprNoReservedVars] at hnr
      simp only [evalDeclShapeExpr] at hev
      let pRep := "__s" ++ depthTag depth ++ "_" ++ "r"
      let p' := declClampIdx (rx + ry + rz + 1) pVal
      obtain ⟨cr, hrep⟩ := evalExpr_lowerClampIdxExpr_gen kind slices mem env (rx + ry + rz + 1) (.var pVar) pVal 0 (by simp [evalExpr, hpv])
      let env1 := envSet env pRep (.scalar p')
      have hs1 := evalStmt_assign_eq prog 0 kind slices env mem pRep _ _ _ hrep
      have hag1 : envSubUser lets env1 := envSubUser_set_temp hag pRep (isReservedTemp_shape depth "r") _
      have hpv1 : envLookup env1 pRep = some (.scalar p') := envLookup_set_self _ _ _
      have hprn : ¬ isShapeTempGe (depth + 1) pRep := not_isShapeTempGe_of_lt (Nat.lt_succ_self depth) "r"
      obtain ⟨f2, env2, c2, hs2, hld2, hpr2⟩ := ih pRep dst (depth + 1) lets env1 p' res hnr hprn hag1 hpv1 hev
      obtain ⟨f12, c12, hs12⟩ := evalStmt_seq_combine prog kind slices env env1 env2 mem mem mem 1 f2 _ c2 _ _ .normal hs1 hs2
      refine ⟨f12, env2, c12, hs12, hld2, ?_⟩
      intro yv hyd hynt
      have hynt1 : ¬ isShapeTempGe (depth + 1) yv := fun h => hynt (isShapeTempGe_mono (Nat.le_succ _) h)
      have hneR : (pRep == yv) = false := beq_false_of_ne (fun h => hynt ⟨depth, "r", Nat.le_refl _, h.symm⟩)
      rw [hpr2 yv hyd hynt1, envLookup_set_ne _ _ _ _ hneR]

private theorem evalStmt_lowerShapeLetsStmt_sound (prog : CoreProg) (kind : FnKind)
    (slices : List SliceRef) (mem : Mem) (pVar : String) (pVal : BitVec 128) (tail : CoreStmt) :
    ∀ (letsList : List (String × ShapeExpr)) (lets env : Env) (lets1 : Env),
      isReservedTemp pVar = false →
      letsList.all (fun pr => !isReservedTemp pr.1 && shapeExprNoReservedVars pr.2) = true →
      envSubUser lets env →
      envLookup env pVar = some (.scalar pVal) →
      (letsList.all (fun pr => pr.1 != pVar)) = true →
      evalDeclShapeLets pVal letsList lets = some lets1 →
      ∃ env1,
        envSubUser lets1 env1 ∧
        (∀ env2 c2 fl2 f2,
          evalStmt prog f2 kind slices env1 mem tail = some (env2, mem, c2, fl2) →
          ∃ f c, evalStmt prog f kind slices env mem (lowerShapeLetsStmt pVar letsList tail) =
            some (env2, mem, c, fl2)) := by
  intro letsList
  induction letsList with
  | nil =>
      intro lets env lets1 _ _ hag _ _ hev
      simp only [evalDeclShapeLets, Option.some.injEq] at hev; subst hev
      exact ⟨env, hag, fun _ _ _ f2 h2 => ⟨f2, _, h2⟩⟩
  | cons hd rest ih =>
      obtain ⟨nm, se⟩ := hd
      intro lets env lets1 hpUser hall hag hpv hnoSh hev
      simp only [List.all_cons, Bool.and_eq_true, Bool.not_eq_true'] at hall hnoSh
      simp only [evalDeclShapeLets] at hev
      cases hs : evalDeclShapeExpr lets pVal se with
      | none => simp [hs] at hev
      | some v =>
          simp only [hs] at hev
          have hpn : ¬ isShapeTempGe 0 pVar := not_isShapeTempGe_of_user hpUser
          obtain ⟨f1, env1, c1, hst1, hlnm, hpr1⟩ :=
            evalStmt_lowerShapeExprStmt_sound prog kind slices mem se pVar nm 0 lets env pVal v
              hall.1.2 hpn hag hpv hs
          have hag1 : envSubUser (envSet lets nm (.scalar v)) env1 := by
            intro y vy hy hlu
            by_cases hyn : (nm == y) = true
            · have heq := beq_iff_eq.mp hyn; subst heq
              simp only [envLookup_set_self, Option.some.injEq] at hlu; subst hlu
              exact hlnm
            · have hynf : (nm == y) = false := Bool.eq_false_iff.mpr hyn
              rw [envLookup_set_ne _ _ _ _ hynf] at hlu
              rw [hpr1 y (fun h => hyn (beq_iff_eq.mpr h.symm)) (not_isShapeTempGe_of_user hy)]
              exact hag y vy hy hlu
          have hpv1 : envLookup env1 pVar = some (.scalar pVal) := by
            have hneP : pVar ≠ nm := fun h => by rw [h] at hnoSh; simp at hnoSh
            rw [hpr1 pVar hneP hpn, hpv]
          obtain ⟨envF, hagF, htail⟩ := ih (envSet lets nm (.scalar v)) env1 lets1 hpUser hall.2 hag1 hpv1 hnoSh.2 hev
          refine ⟨envF, hagF, fun env2 c2 fl2 f2 h2 => ?_⟩
          obtain ⟨fr, cr, hsr⟩ := htail env2 c2 fl2 f2 h2
          exact evalStmt_seq_combine prog kind slices env env1 env2 mem mem mem f1 fr c1 cr _ _ fl2 hst1 hsr

/-- **Phase 24 Theorem 2 (`lowerShape_sound`)**:
    For every `ShapeDecl d` with non-reserved identifiers (`d.lets` not shadowing `d.paramName`),
    direct CSG SDF evaluation `evalDeclShape d pVal = some res` matches execution of the lowered
    `CoreFn` `(lowerShape L d).1` bit-for-bit on ANY `CoreProg`, `FnKind`, `slices`, and `mem`! -/
theorem lowerShape_sound (L : MemoryLayout) (prog : CoreProg) (kind : FnKind)
    (slices : List SliceRef) (mem : Mem) (d : ShapeDecl) (pVal res : BitVec 128)
    (hpUser : isReservedTemp d.paramName = false)
    (heArgUser : isReservedTemp d.evalArg = false)
    (hletsOk : d.lets.all (fun pr => !isReservedTemp pr.1 && shapeExprNoReservedVars pr.2) = true)
    (hnoShadow : d.lets.all (fun pr => pr.1 != d.paramName) = true)
    (hbodyOk : shapeExprNoReservedVars d.body = true)
    (hev : evalDeclShape d pVal = some res) :
    ∃ f env' c,
      evalStmt prog f kind slices (envInit (lowerShape L d).1 [.scalar pVal]) mem (lowerShape L d).1.body =
        some (env', mem, c, .returnF (.scalar res)) := by
  unfold evalDeclShape at hev
  cases hls : evalDeclShapeLets pVal d.lets (envSet [] d.paramName (.scalar pVal)) with
  | none => simp [hls] at hev
  | some lets1 =>
      simp only [hls] at hev
      cases hea : envLookup lets1 d.evalArg with
      | none => simp [hea] at hev
      | some evVal =>
          cases evVal with
          | scalar pv =>
              simp only [hea, Option.bind_some, scalarOf] at hev
              let fn := (lowerShape L d).1
              let env0 := envInit fn [.scalar pVal]
              have hpv0 : envLookup env0 d.paramName = some (.scalar pVal) := by
                simp [env0, envInit, fn, lowerShape, envOfParams, envLookup]
              have hag0 : envSubUser (envSet [] d.paramName (.scalar pVal)) env0 := by
                intro x vx _ hlu
                by_cases hpx : (d.paramName == x) = true
                · have heq := beq_iff_eq.mp hpx; subst heq
                  simp only [envLookup_set_self, Option.some.injEq] at hlu; subst hlu
                  exact hpv0
                · have hpxf : (d.paramName == x) = false := Bool.eq_false_iff.mpr hpx
                  simp [envLookup, envSet, hpxf] at hlu
              obtain ⟨env1, hag1, htail⟩ :=
                evalStmt_lowerShapeLetsStmt_sound prog kind slices mem d.paramName pVal
                  (.seq (lowerShapeExprStmt d.evalArg "__sdf_ret" 0 d.body) (.returnStmt (.var "__sdf_ret")))
                  d.lets (envSet [] d.paramName (.scalar pVal)) env0 lets1
                  hpUser hletsOk hag0 hpv0 hnoShadow hls
              have hev1 : envLookup env1 d.evalArg = some (.scalar pv) :=
                hag1 d.evalArg (.scalar pv) heArgUser hea
              have hneArg : ¬ isShapeTempGe 0 d.evalArg := not_isShapeTempGe_of_user heArgUser
              obtain ⟨fb, env2, cb, hsb, hlret, _⟩ :=
                evalStmt_lowerShapeExprStmt_sound prog kind slices mem d.body d.evalArg "__sdf_ret" 0
                  lets1 env1 pv res hbodyOk hneArg hag1 hev1 hev
              have hretS := evalStmt_return_eq prog 0 kind slices env2 mem (.var "__sdf_ret") (.scalar res) 0
                (by simp [evalExpr, hlret])
              obtain ⟨ft, ct, hst⟩ := evalStmt_seq_combine prog kind slices env1 env2 env2 mem mem mem fb 1 cb 0
                _ _ (.returnF (.scalar res)) hsb hretS
              obtain ⟨ff, cf, hsf⟩ := htail env2 ct (.returnF (.scalar res)) ft hst
              exact ⟨ff, env2, cf, hsf⟩
          | _ => simp [hea, scalarOf] at hev

/-! ## 4B. Memory Bridges, `lowerDeclExpr_sound`, `lowerExprWithCalls_sound`, & `declLower_preserves_semantics` -/

private theorem eval_stepSlices_contains (L : MemoryLayout) (seg : Segment) (off : Nat)
    (hoff : off + 4 ≤ segSizeOf L seg) :
    (stepSlicesOf L).any (fun s =>
      s.containsSlice { seg := seg, off := off, len := 4, isMut := false }) = true := by
  have hmem : ∃ s ∈ stepSlicesOf L,
      s.containsSlice { seg := seg, off := off, len := 4, isMut := false } = true := by
    cases seg with
    | state =>
        refine ⟨{ seg := .state, off := 0, len := L.stateBytes, isMut := true }, by simp [stepSlicesOf], ?_⟩
        simp [SliceRef.containsSlice, segSizeOf] at hoff ⊢; omega
    | input =>
        refine ⟨{ seg := .input, off := 0, len := L.inputBytes, isMut := false }, by simp [stepSlicesOf], ?_⟩
        simp [SliceRef.containsSlice, segSizeOf] at hoff ⊢; omega
    | table =>
        refine ⟨{ seg := .table, off := 0, len := L.tableBytes, isMut := false }, by simp [stepSlicesOf], ?_⟩
        simp [SliceRef.containsSlice, segSizeOf] at hoff ⊢; omega
    | output =>
        refine ⟨{ seg := .output, off := 0, len := L.outputBytes, isMut := true }, by simp [stepSlicesOf], ?_⟩
        simp [SliceRef.containsSlice, segSizeOf] at hoff ⊢; omega
    | evalSeg =>
        refine ⟨{ seg := .evalSeg, off := 0, len := L.evalBytes, isMut := true }, by simp [stepSlicesOf], ?_⟩
        simp [SliceRef.containsSlice, segSizeOf] at hoff ⊢; omega
    | scratch =>
        refine ⟨{ seg := .scratch, off := 0, len := L.scratchBytes, isMut := true }, by simp [stepSlicesOf], ?_⟩
        simp [SliceRef.containsSlice, segSizeOf] at hoff ⊢; omega
  exact List.any_eq_true.mpr hmem

private theorem stepSlices_filter_disjoint (L : MemoryLayout) (seg : Segment) (off : Nat)
    (hseg : seg = .state ∨ seg = .scratch ∨ seg = .output ∨ seg = .evalSeg) :
    let sl : SliceRef := { seg := seg, off := 0, len := segSizeOf L seg, isMut := true }
    let eff : SliceRef := { seg := seg, off := off, len := 4, isMut := true }
    ((stepSlicesOf L).filter (fun o => !(o == sl))).all (fun o => eff.slicesDisjoint o) = true := by
  rcases hseg with rfl | rfl | rfl | rfl <;>
    simp [stepSlicesOf, segSizeOf, SliceRef.slicesDisjoint]

private theorem stepSlices_disjointFromLiveMut (L : MemoryLayout) (seg : Segment) (off : Nat)
    (hoff : off + 4 ≤ segSizeOf L seg) :
    SliceRef.disjointFromLiveMut { seg := seg, off := off, len := 4, isMut := false } (stepSlicesOf L) = true := by
  unfold SliceRef.disjointFromLiveMut stepSlicesOf
  cases seg <;>
    simp [SliceRef.slicesDisjoint, SliceRef.containsSlice, segSizeOf] at hoff ⊢ <;>
    omega

private theorem declWriteI32_preserves_WF (L : MemoryLayout) (mem m2 : Mem) (seg : Segment)
    (off : Nat) (v : BitVec 128) (hwf : mem.WFLayout L)
    (hwr : declWriteI32 mem seg off v = some m2) : m2.WFLayout L := by
  unfold declWriteI32 at hwr
  by_cases hoff : off + 4 ≤ (byteList (getSeg mem seg)).length
  · simp only [hoff, ↓reduceIte, Option.some.injEq] at hwr
    subst hwr
    intro s
    by_cases hs : s = seg
    · subst hs
      have hlen : (byteList (getSeg mem s)).length = segSizeOf L s := hwf s
      have henc : (byteList (encodeScalar .i32 v)).length = 4 := by
        simp [encodeScalar, byteList_ofBytesList, encodeLE_length, Ty.sizeOf]
      cases s <;> simp [getSeg, setSeg, byteList_ofBytesList, List.length_append, List.length_take,
        List.length_drop, henc] at hoff hlen ⊢ <;> omega
    · have hsWF := hwf s
      cases s <;> cases seg <;> first | exact absurd rfl hs | simpa [getSeg, setSeg] using hsWF
  · simp [hoff] at hwr

private theorem loadBytes_step_eq_declReadI32 (L : MemoryLayout) (mem : Mem) (hwf : mem.WFLayout L)
    (seg : Segment) (off : Nat) :
    let sl : SliceRef := { seg := seg, off := off, len := 4, isMut := false }
    (if (stepSlicesOf L).any (fun s => s.containsSlice sl) then
      match loadBytes .step mem sl (stepSlicesOf L) with
      | none => none
      | some bs => some (decodeScalar .i32 bs)
     else none) = declReadI32 mem seg off := by
  have hlen : (byteList (getSeg mem seg)).length = segSizeOf L seg := hwf seg
  unfold declReadI32
  by_cases hoff : off + 4 ≤ (byteList (getSeg mem seg)).length
  · have hoff' : off + 4 ≤ segSizeOf L seg := hlen ▸ hoff
    have hcont := eval_stepSlices_contains L seg off hoff'
    have hcanR : canRead .step seg = true := by cases seg <;> rfl
    have hinb : ({ seg := seg, off := off, len := 4, isMut := false } : SliceRef).inBounds mem = true := by
      unfold SliceRef.inBounds; simp [hoff]
    have hdisj := stepSlices_disjointFromLiveMut L seg off hoff'
    simp only [hcont, ↓reduceIte, loadBytes, hcanR, hinb, hdisj, Bool.and_self, hoff]
  · have hno : ¬(off + 4 ≤ segSizeOf L seg) := fun h => hoff (hlen.symm ▸ h)
    have hnot : (stepSlicesOf L).any (fun s =>
        s.containsSlice { seg := seg, off := off, len := 4, isMut := false }) = false := by
      cases seg <;> simp [stepSlicesOf, SliceRef.containsSlice, segSizeOf] at hno ⊢ <;> omega
    simp [hnot, hoff]

private theorem storeBytes_step_eq_declWriteI32 (L : MemoryLayout) (mem : Mem) (hwf : mem.WFLayout L)
    (seg : Segment) (hseg : seg = .state ∨ seg = .scratch ∨ seg = .output ∨ seg = .evalSeg)
    (off : Nat) (v : BitVec 128) :
    let sl : SliceRef := { seg := seg, off := 0, len := segSizeOf L seg, isMut := true }
    let eff : SliceRef := { sl with off := sl.off + off, len := 4 }
    let others := (stepSlicesOf L).filter (fun o => !(o == sl))
    (if off + 4 ≤ sl.len then storeBytes .step mem eff (encodeScalar .i32 v) others else none) =
      declWriteI32 mem seg off v := by
  have hlen : (byteList (getSeg mem seg)).length = segSizeOf L seg := hwf seg
  have hcw : canWrite .step seg = true := by
    rcases hseg with rfl | rfl | rfl | rfl <;> rfl
  have hencLen : (byteList (encodeScalar .i32 v)).length = 4 := by
    simp [encodeScalar, byteList_ofBytesList, encodeLE_length, Ty.sizeOf]
  have hdisj := stepSlices_filter_disjoint L seg off hseg
  unfold declWriteI32
  by_cases hoff : off + 4 ≤ segSizeOf L seg
  · have hoff' : off + 4 ≤ (byteList (getSeg mem seg)).length := hlen.symm ▸ hoff
    have hinb : ({ seg := seg, off := off, len := 4, isMut := true } : SliceRef).inBounds mem = true := by
      unfold SliceRef.inBounds; simp [hoff']
    simp only [hoff, hoff', ↓reduceIte, storeBytes, storeBytesDisjoint, Nat.zero_add,
      hcw, hinb, hencLen, beq_self_eq_true, Bool.and_self, hdisj, writeSegBytes]
  · have hoff' : ¬(off + 4 ≤ (byteList (getSeg mem seg)).length) := fun h => hoff (hlen ▸ h)
    simp [hoff, hoff']

private theorem evalExpr_lowerElemByteOffExpr (kind : FnKind) (slices : List SliceRef)
    (mem : Mem) (env : Env) (baseOff card : Nat) (idxE : CoreExpr) (vi : BitVec 128) (ci : CovMask)
    (hidx : evalExpr kind slices env mem idxE = some (.scalar vi, ci)) :
    ∃ c, evalExpr kind slices env mem (lowerElemByteOffExpr baseOff card idxE) =
      some (.scalar (declElemByteOff baseOff card vi), c) := by
  obtain ⟨cc, hcc⟩ := evalExpr_lowerClampIdxExpr_gen kind slices mem env card idxE vi ci hidx
  unfold lowerElemByteOffExpr declElemByteOff
  simp only [evalExpr, hcc, scalarOf]
  exact ⟨_, rfl⟩

private theorem segSizeOf_lt_u32 (L : MemoryLayout) (hL : L.valid = true) (seg : Segment) :
    segSizeOf L seg < 4294967296 := by
  unfold MemoryLayout.valid MemoryLayout.totalBytes at hL
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hL
  cases seg <;> simp only [segSizeOf] <;> omega

private theorem mask32_toNat_of_lt (n : Nat) (hn : n < 4294967296) :
    (Val.maskToWidth 32 (BitVec.ofNat 128 n)).toNat = n := by
  unfold Val.maskToWidth
  simp only [BitVec.toNat_ofNat]
  rw [Nat.mod_eq_of_lt (by omega : n < 2 ^ 128),
      Nat.mod_eq_of_lt (by omega : n < 2 ^ 32),
      Nat.mod_eq_of_lt (by omega : n < 2 ^ 128)]

/-- **Phase 24 Theorem 3 (`lowerDeclExpr_sound`)**:
    For EVERY valid `MemoryLayout L` and pure/memory `DeclExpr` `e`
    (`declExprIsPureCore sm e = true`, `exprNoReservedVars e = true`) and any
    `declEnv`/`coreEnv` agreeing on user variables (`envSubUser declEnv coreEnv`),
    direct reference evaluation `evalDeclExpr` on `DeclAST` matches `CoreAST` `evalExpr`
    bit-for-bit! -/
theorem lowerDeclExpr_sound (L : MemoryLayout) (hL : L.valid = true) (sm : DeclSlotMap)
    (declEnv coreEnv : Env) (mem : Mem) (hwf : mem.WFLayout L) (hsub : envSubUser declEnv coreEnv) :
    ∀ (inPrev : Bool) (e : DeclExpr),
      declExprIsPureCore sm e = true →
      exprNoReservedVars e = true →
      ∀ v, evalDeclExpr sm declEnv mem inPrev e = some v →
        ∃ cov, evalExpr .step (stepSlicesOf L) coreEnv mem (lowerDeclExpr sm inPrev e) = some (.scalar v, cov)
  | _, .lit n, _, _, v, hev => by
      simp only [evalDeclExpr, Option.some.injEq] at hev; subst hev
      exact ⟨0, by simp [lowerDeclExpr, evalExpr, Val.ofTy, Ty.scalarWidth]⟩
  | _, .boolLit b, _, _, v, hev => by
      simp only [evalDeclExpr, Option.some.injEq] at hev; subst hev
      cases b <;> exact ⟨0, by simp [lowerDeclExpr, evalExpr, Val.ofTy, Ty.scalarWidth, Val.maskToWidth]⟩
  | _, .strLit _, _, _, v, hev => by
      simp only [evalDeclExpr, Option.some.injEq] at hev; subst hev
      exact ⟨0, by simp [lowerDeclExpr, evalExpr, Val.ofTy, Ty.scalarWidth, Val.maskToWidth]⟩
  | _, .var x, _, hnr, v, hev => by
      simp only [exprNoReservedVars, Bool.not_eq_true'] at hnr
      simp only [evalDeclExpr] at hev
      cases hinit : sm.lookupInitialFieldConst x with
      | some c =>
          simp only [hinit, Option.some.injEq] at hev; subst hev
          exact ⟨0, by simp [lowerDeclExpr, hinit, evalExpr, Val.ofTy, Ty.scalarWidth]⟩
      | none =>
          simp only [hinit] at hev
          cases hl : envLookup declEnv x with
          | none => simp [hl] at hev
          | some val =>
              simp only [hl, Option.bind_some] at hev
              cases val with
              | scalar b =>
                  simp only [scalarOf, Option.some.injEq] at hev; subst hev
                  have hc := hsub x (.scalar b) hnr hl
                  exact ⟨0, by simp [lowerDeclExpr, hinit, evalExpr, hc]⟩
              | _ => simp [scalarOf] at hev
  | inPrev, .vec3Lit x y z, hp, hnr, v, hev => by
      simp only [declExprIsPureCore, exprNoReservedVars, Bool.and_eq_true] at hp hnr
      simp only [evalDeclExpr] at hev
      cases hx : evalDeclExpr sm declEnv mem inPrev x with
      | none => simp [hx] at hev
      | some vx =>
          cases hy : evalDeclExpr sm declEnv mem inPrev y with
          | none => simp [hx, hy] at hev
          | some vy =>
              cases hz : evalDeclExpr sm declEnv mem inPrev z with
              | none => simp [hx, hy, hz] at hev
              | some vz =>
                  simp only [hx, hy, hz, Option.some.injEq] at hev; subst hev
                  obtain ⟨cx, hcx⟩ := lowerDeclExpr_sound L hL sm declEnv coreEnv mem hwf hsub inPrev x hp.1.1 hnr.1.1 vx hx
                  obtain ⟨cy, hcy⟩ := lowerDeclExpr_sound L hL sm declEnv coreEnv mem hwf hsub inPrev y hp.1.2 hnr.1.2 vy hy
                  obtain ⟨cz, hcz⟩ := lowerDeclExpr_sound L hL sm declEnv coreEnv mem hwf hsub inPrev z hp.2 hnr.2 vz hz
                  exact ⟨_, by simp only [lowerDeclExpr, evalExpr, hcx, hcy, hcz, scalarOf]; rfl⟩
  | inPrev, .binop op a b, hp, hnr, v, hev => by
      simp only [declExprIsPureCore, exprNoReservedVars, Bool.and_eq_true] at hp hnr
      simp only [evalDeclExpr] at hev
      cases ha : evalDeclExpr sm declEnv mem inPrev a with
      | none => simp [ha] at hev
      | some va =>
          cases hb : evalDeclExpr sm declEnv mem inPrev b with
          | none => simp [ha, hb] at hev
          | some vb =>
              simp only [ha, hb, Option.some.injEq] at hev; subst hev
              obtain ⟨ca, hca⟩ := lowerDeclExpr_sound L hL sm declEnv coreEnv mem hwf hsub inPrev a hp.1 hnr.1 va ha
              obtain ⟨cb, hcb⟩ := lowerDeclExpr_sound L hL sm declEnv coreEnv mem hwf hsub inPrev b hp.2 hnr.2 vb hb
              simpa [lowerDeclExpr] using evalExpr_lowerBinOpExpr .step (stepSlicesOf L) mem coreEnv op _ _ va vb ca cb hca hcb
  | inPrev, .unop op a, hp, hnr, v, hev => by
      simp only [declExprIsPureCore, exprNoReservedVars] at hp hnr
      cases op with
      | prev =>
          simp only [evalDeclExpr] at hev
          simpa [lowerDeclExpr] using lowerDeclExpr_sound L hL sm declEnv coreEnv mem hwf hsub true a hp hnr v hev
      | hold =>
          simp only [evalDeclExpr] at hev
          simpa [lowerDeclExpr] using lowerDeclExpr_sound L hL sm declEnv coreEnv mem hwf hsub false a hp hnr v hev
      | neg | bitNot | not =>
          simp only [evalDeclExpr] at hev
          cases ha : evalDeclExpr sm declEnv mem inPrev a with
          | none => simp [ha] at hev
          | some va =>
              simp only [ha, Option.map_some, Option.some.injEq] at hev; subst hev
              obtain ⟨ca, hca⟩ := lowerDeclExpr_sound L hL sm declEnv coreEnv mem hwf hsub inPrev a hp hnr va ha
              exact ⟨_, by simp only [lowerDeclExpr, evalExpr, hca, scalarOf]; rfl⟩
  | inPrev, .indexGet base idx, hp, hnr, v, hev => by
      simp only [declExprIsPureCore, Bool.and_eq_true] at hp
      simp only [exprNoReservedVars] at hnr
      simp only [evalDeclExpr] at hev
      cases hf : sm.lookupField base with
      | none => simp [hf] at hev
      | some fs =>
          cases hi : evalDeclExpr sm declEnv mem inPrev idx with
          | none => simp [hf, hi] at hev
          | some vi =>
              simp only [hf, hi] at hev
              obtain ⟨ci, hci⟩ := lowerDeclExpr_sound L hL sm declEnv coreEnv mem hwf hsub inPrev idx hp.2 hnr vi hi
              obtain ⟨co, hco⟩ := evalExpr_lowerElemByteOffExpr .step (stepSlicesOf L) mem coreEnv fs.off fs.card _ vi ci hci
              let sl : SliceRef := SliceRef.mk (if inPrev then .scratch else .state)
                (declElemByteOff fs.off fs.card vi).toNat 4 false
              have hld := loadBytes_step_eq_declReadI32 L mem hwf (if inPrev then .scratch else .state)
                (declElemByteOff fs.off fs.card vi).toNat
              rw [hev] at hld
              refine ⟨co, ?_⟩
              simp only [lowerDeclExpr, hf, evalExpr, hco, Option.bind_some, scalarOf]
              dsimp only [Ty.sizeOf]
              by_cases hc : (stepSlicesOf L).any (fun s => s.containsSlice sl) = true
              · simp only [sl] at hc hld ⊢
                simp only [hc, ↓reduceIte] at hld ⊢
                cases hlb : loadBytes .step mem sl (stepSlicesOf L) with
                | none => simp only [sl] at hlb; rw [hlb] at hld; cases hld
                | some bs => simp only [sl] at hlb; rw [hlb] at hld; injection hld with hb; simp only [hb]
              · have hcf : (stepSlicesOf L).any (fun s => s.containsSlice sl) = false :=
                  Bool.eq_false_iff.mpr hc
                simp only [sl] at hcf hld ⊢
                simp only [hcf, Bool.false_eq_true, ↓reduceIte] at hld; cases hld
  | inPrev, .entityField base idx fld, hp, hnr, v, hev => by
      simp only [declExprIsPureCore, Bool.and_eq_true] at hp
      simp only [exprNoReservedVars] at hnr
      simp only [evalDeclExpr] at hev
      cases hf : sm.lookupEntityField base fld with
      | none => simp [hf] at hev
      | some efs =>
          cases hi : evalDeclExpr sm declEnv mem inPrev idx with
          | none => simp [hf, hi] at hev
          | some vi =>
              simp only [hf, hi] at hev
              obtain ⟨ci, hci⟩ := lowerDeclExpr_sound L hL sm declEnv coreEnv mem hwf hsub inPrev idx hp.2 hnr vi hi
              obtain ⟨co, hco⟩ := evalExpr_lowerElemByteOffExpr .step (stepSlicesOf L) mem coreEnv efs.off efs.card _ vi ci hci
              let sl : SliceRef := SliceRef.mk (if inPrev then .scratch else .state)
                (declElemByteOff efs.off efs.card vi).toNat 4 false
              have hld := loadBytes_step_eq_declReadI32 L mem hwf (if inPrev then .scratch else .state)
                (declElemByteOff efs.off efs.card vi).toNat
              rw [hev] at hld
              refine ⟨co, ?_⟩
              simp only [lowerDeclExpr, hf, evalExpr, hco, Option.bind_some, scalarOf]
              dsimp only [Ty.sizeOf]
              by_cases hc : (stepSlicesOf L).any (fun s => s.containsSlice sl) = true
              · simp only [sl] at hc hld ⊢
                simp only [hc, ↓reduceIte] at hld ⊢
                cases hlb : loadBytes .step mem sl (stepSlicesOf L) with
                | none => simp only [sl] at hlb; rw [hlb] at hld; cases hld
                | some bs => simp only [sl] at hlb; rw [hlb] at hld; injection hld with hb; simp only [hb]
              · have hcf : (stepSlicesOf L).any (fun s => s.containsSlice sl) = false :=
                  Bool.eq_false_iff.mpr hc
                simp only [sl] at hcf hld ⊢
                simp only [hcf, Bool.false_eq_true, ↓reduceIte] at hld; cases hld
  | inPrev, .fieldGet b _, hp, hnr, v, hev =>
      lowerDeclExpr_sound L hL sm declEnv coreEnv mem hwf hsub inPrev b hp hnr v hev
  | inPrev, .sliceAll base fld, _, _, v, hev => by
      simp only [evalDeclExpr] at hev
      cases hf : sm.lookupEntityField base fld with
      | none => simp [hf] at hev
      | some efs =>
          simp only [hf] at hev
          have hoffLt : efs.off < 4294967296 := by
            unfold declReadI32 at hev
            have hlen := hwf (if inPrev then .scratch else .state)
            have hsz := segSizeOf_lt_u32 L hL (if inPrev then .scratch else .state)
            by_cases h1 : efs.off + 4 ≤ (byteList (getSeg mem (if inPrev then .scratch else .state))).length
            · omega
            · simp [h1] at hev
          have hmask : (Val.maskToWidth 32 (BitVec.ofNat 128 efs.off)).toNat = efs.off :=
            mask32_toNat_of_lt efs.off hoffLt
          let sl : SliceRef := SliceRef.mk (if inPrev then .scratch else .state) efs.off 4 false
          have hld := loadBytes_step_eq_declReadI32 L mem hwf (if inPrev then .scratch else .state) efs.off
          rw [hev] at hld
          refine ⟨0, ?_⟩
          simp only [lowerDeclExpr, hf, evalExpr, val_ofTy_i32, Option.bind_some, scalarOf, hmask]
          dsimp only [Ty.sizeOf]
          by_cases hc : (stepSlicesOf L).any (fun s => s.containsSlice sl) = true
          · simp only [sl] at hc hld ⊢
            simp only [hc, ↓reduceIte] at hld ⊢
            cases hlb : loadBytes .step mem sl (stepSlicesOf L) with
            | none => simp only [sl] at hlb; rw [hlb] at hld; cases hld
            | some bs => simp only [sl] at hlb; rw [hlb] at hld; injection hld with hb; simp only [hb]
          · have hcf : (stepSlicesOf L).any (fun s => s.containsSlice sl) = false :=
              Bool.eq_false_iff.mpr hc
            simp only [sl] at hcf hld ⊢
            simp only [hcf, Bool.false_eq_true, ↓reduceIte] at hld; cases hld
  | _, .letE _ _ _, hp, _, _, _ | _, .ifE _ _ _, hp, _, _, _ | _, .matchE _ _, hp, _, _, _
  | _, .repeatE _ _ _ _, hp, _, _, _ | _, .foldE _ _ _ _ _, hp, _, _, _
  | _, .forExpr _ _ _, hp, _, _, _ | _, .soacMap _ _ _, hp, _, _, _
  | _, .soacReduce _ _ _, hp, _, _, _ | _, .soacScan _ _ _, hp, _, _, _
  | _, .soacScatter _ _ _ _, hp, _, _, _ | _, .call _ _, hp, _, _, _ => by
      simp [declExprIsPureCore] at hp

/-! ## 4C. Structured Expression & Call Lowering Soundness (`lowerExprWithCalls_sound`) -/

/-- `x` is a `lowerExprWithCalls` internal temporary created at recursion depth `≥ d`. -/
def isExprTempGe (d : Nat) (x : String) : Prop :=
  ∃ d' sfx, d ≤ d' ∧ x = "__e" ++ depthTag d' ++ "_" ++ sfx

private theorem isExprTempGe_mono {d1 d2 : Nat} {x : String} (hle : d1 ≤ d2)
    (h : isExprTempGe d2 x) : isExprTempGe d1 x := by
  obtain ⟨d', sfx, hd, rfl⟩ := h
  exact ⟨d', sfx, Nat.le_trans hle hd, rfl⟩

private theorem not_isExprTempGe_of_user {d : Nat} {x : String} (hu : isReservedTemp x = false) :
    ¬ isExprTempGe d x := by
  intro ⟨d', sfx, _, hx⟩
  rw [hx, isReservedTemp_expr] at hu; cases hu

private theorem not_isExprTempGe_of_lt {d d' : Nat} (hlt : d < d') (sfx : String) :
    ¬ isExprTempGe d' ("__e" ++ depthTag d ++ "_" ++ sfx) := by
  intro ⟨d2, sfx2, hle, heq⟩
  exact tempName_ne_of_depth_ne "__e" d d2 sfx sfx2 (by omega) heq

private theorem list_find?_eq_some_of_mem_nodup {β : Type}
    (f : β → String) : ∀ (l : List β) (x : β),
    listNoDup (l.map f) = true → x ∈ l → l.find? (fun y => f y == f x) = some x
  | [], _, _, hmem => by cases hmem
  | hd :: tl, x, hnd, hmem => by
      simp only [List.map_cons, listNoDup, Bool.and_eq_true, Bool.not_eq_true'] at hnd
      cases hmem with
      | head _ => simp [List.find?]
      | tail _ htl =>
          have hne : (f hd == f x) = false := by
            cases h : (f hd == f x) with
            | false => rfl
            | true =>
                have heq := beq_iff_eq.mp h
                have hIn : f hd ∈ tl.map f := by
                  rw [heq]; exact List.mem_map.mpr ⟨x, htl, rfl⟩
                have hAny : (tl.map f).any (fun y => y == f hd) = true :=
                  List.any_eq_true.mpr ⟨f hd, hIn, beq_self_eq_true _⟩
                rw [hAny] at hnd; cases hnd.1
          simp only [List.find?, hne]
          exact list_find?_eq_some_of_mem_nodup f tl x hnd.2 htl

private theorem lookupFn_of_mem_nodup (prog : CoreProg) (f : CoreFn)
    (hnd : listNoDup (prog.fns.map CoreFn.name) = true) (hf : f ∈ prog.fns) :
    lookupFn prog f.name = some f :=
  list_find?_eq_some_of_mem_nodup CoreFn.name prog.fns f hnd hf

-- Structural predicates on `DeclExpr` (defined via `mutual` so zero `termination_by` overhead!).
mutual
def exprNoMemLoads : DeclExpr → Bool
  | .lit _ | .boolLit _ | .strLit _ | .var _ => true
  | .vec3Lit x y z => exprNoMemLoads x && exprNoMemLoads y && exprNoMemLoads z
  | .binop _ a b => exprNoMemLoads a && exprNoMemLoads b
  | .unop _ a => exprNoMemLoads a
  | .fieldGet b _ => exprNoMemLoads b
  | .letE _ r b => exprNoMemLoads r && exprNoMemLoads b
  | .ifE c t e => exprNoMemLoads c && exprNoMemLoads t && exprNoMemLoads e
  | .matchE s arms => exprNoMemLoads s && armsNoMemLoads arms
  | .repeatE _ _ i b => exprNoMemLoads i && exprNoMemLoads b
  | .foldE _ _ _ i b => exprNoMemLoads i && exprNoMemLoads b
  | .forExpr _ _ b | .soacMap _ _ b => exprNoMemLoads b
  | .soacReduce _ i s | .soacScan _ i s => exprNoMemLoads i && exprNoMemLoads s
  | .call fn args => fn != "sheaf_h1" && exprListNoMemLoads args
  | _ => false

def exprListNoMemLoads : List DeclExpr → Bool
  | [] => true
  | a :: rest => exprNoMemLoads a && exprListNoMemLoads rest

def armsNoMemLoads : List (DeclPat × DeclExpr) → Bool
  | [] => true
  | (_, b) :: rest => exprNoMemLoads b && armsNoMemLoads rest
end

mutual
def exprDirectLowerable (sm : DeclSlotMap) : DeclExpr → Bool
  | .lit _ | .boolLit _ | .strLit _ | .var _ => true
  | .vec3Lit x y z => exprDirectLowerable sm x && exprDirectLowerable sm y && exprDirectLowerable sm z
  | .binop _ a b => exprDirectLowerable sm a && exprDirectLowerable sm b
  | .unop _ a => exprDirectLowerable sm a
  | .indexGet base idx => (sm.lookupField base).isSome && exprDirectLowerable sm idx
  | .entityField base idx fld => (sm.lookupEntityField base fld).isSome && exprDirectLowerable sm idx
  | .fieldGet b _ => exprDirectLowerable sm b
  | .sliceAll base fld => (sm.lookupEntityField base fld).isSome
  | .ifE c t e => exprDirectLowerable sm c && exprDirectLowerable sm t && exprDirectLowerable sm e
  | .matchE scrut arms => exprDirectLowerable sm scrut && armsDirectLowerable sm arms
  | .call fn args =>
      if fn == "abs" then args.length == 1 && exprListDirectLowerable sm args
      else if fn == "min" || fn == "max" then args.length == 2 && exprListDirectLowerable sm args
      else if fn == "sheaf_h1" then false
      else
        let okCallee :=
          match sm.lookupShape fn with
          | some _ => args.length == 1
          | none =>
              match sm.lookupStep fn with
              | some st => args.length == st.arity
              | none => false
        okCallee && exprListDirectLowerable sm args
  | _ => false

def exprListDirectLowerable (sm : DeclSlotMap) : List DeclExpr → Bool
  | [] => true
  | a :: rest => exprDirectLowerable sm a && exprListDirectLowerable sm rest

def armsDirectLowerable (sm : DeclSlotMap) : List (DeclPat × DeclExpr) → Bool
  | [] => true
  | (pat, b) :: rest =>
      (match pat with | .variant _ (some _) => false | _ => true) &&
      exprDirectLowerable sm b && armsDirectLowerable sm rest
end

/-- Pure-core expression soundness for ANY `(kind, slices)` when `exprNoMemLoads e = true`. -/
private theorem lowerDeclExpr_sound_noLoads (sm : DeclSlotMap) (kind : FnKind) (slices : List SliceRef)
    (declEnv coreEnv : Env) (mem : Mem) (hsub : envSubUser declEnv coreEnv) :
    ∀ (inPrev : Bool) (e : DeclExpr),
      declExprIsPureCore sm e = true →
      exprNoReservedVars e = true →
      exprNoMemLoads e = true →
      ∀ v, evalDeclExpr sm declEnv mem inPrev e = some v →
        ∃ cov, evalExpr kind slices coreEnv mem (lowerDeclExpr sm inPrev e) = some (.scalar v, cov)
  | _, .lit n, _, _, _, v, hev => by
      simp only [evalDeclExpr, Option.some.injEq] at hev; subst hev
      exact ⟨0, by simp [lowerDeclExpr, evalExpr, Val.ofTy, Ty.scalarWidth]⟩
  | _, .boolLit b, _, _, _, v, hev => by
      simp only [evalDeclExpr, Option.some.injEq] at hev; subst hev
      cases b <;> exact ⟨0, by simp [lowerDeclExpr, evalExpr, Val.ofTy, Ty.scalarWidth, Val.maskToWidth]⟩
  | _, .strLit _, _, _, _, v, hev => by
      simp only [evalDeclExpr, Option.some.injEq] at hev; subst hev
      exact ⟨0, by simp [lowerDeclExpr, evalExpr, Val.ofTy, Ty.scalarWidth, Val.maskToWidth]⟩
  | _, .var x, _, hnr, _, v, hev => by
      simp only [exprNoReservedVars, Bool.not_eq_true'] at hnr
      simp only [evalDeclExpr] at hev
      cases hinit : sm.lookupInitialFieldConst x with
      | some c =>
          simp only [hinit, Option.some.injEq] at hev; subst hev
          exact ⟨0, by simp [lowerDeclExpr, hinit, evalExpr, Val.ofTy, Ty.scalarWidth]⟩
      | none =>
          simp only [hinit] at hev
          cases hl : envLookup declEnv x with
          | none => simp [hl] at hev
          | some val =>
              simp only [hl, Option.bind_some] at hev
              cases val with
              | scalar b =>
                  simp only [scalarOf, Option.some.injEq] at hev; subst hev
                  have hc := hsub x (.scalar b) hnr hl
                  exact ⟨0, by simp [lowerDeclExpr, hinit, evalExpr, hc]⟩
              | _ => simp [scalarOf] at hev
  | inPrev, .vec3Lit x y z, hp, hnr, hnl, v, hev => by
      simp only [declExprIsPureCore, exprNoReservedVars, exprNoMemLoads, Bool.and_eq_true] at hp hnr hnl
      simp only [evalDeclExpr] at hev
      cases hx : evalDeclExpr sm declEnv mem inPrev x with
      | none => simp [hx] at hev
      | some vx =>
          cases hy : evalDeclExpr sm declEnv mem inPrev y with
          | none => simp [hx, hy] at hev
          | some vy =>
              cases hz : evalDeclExpr sm declEnv mem inPrev z with
              | none => simp [hx, hy, hz] at hev
              | some vz =>
                  simp only [hx, hy, hz, Option.some.injEq] at hev; subst hev
                  obtain ⟨cx, hcx⟩ := lowerDeclExpr_sound_noLoads sm kind slices declEnv coreEnv mem hsub inPrev x hp.1.1 hnr.1.1 hnl.1.1 vx hx
                  obtain ⟨cy, hcy⟩ := lowerDeclExpr_sound_noLoads sm kind slices declEnv coreEnv mem hsub inPrev y hp.1.2 hnr.1.2 hnl.1.2 vy hy
                  obtain ⟨cz, hcz⟩ := lowerDeclExpr_sound_noLoads sm kind slices declEnv coreEnv mem hsub inPrev z hp.2 hnr.2 hnl.2 vz hz
                  exact ⟨_, by simp only [lowerDeclExpr, evalExpr, hcx, hcy, hcz, scalarOf]; rfl⟩
  | inPrev, .binop op a b, hp, hnr, hnl, v, hev => by
      simp only [declExprIsPureCore, exprNoReservedVars, exprNoMemLoads, Bool.and_eq_true] at hp hnr hnl
      simp only [evalDeclExpr] at hev
      cases ha : evalDeclExpr sm declEnv mem inPrev a with
      | none => simp [ha] at hev
      | some va =>
          cases hb : evalDeclExpr sm declEnv mem inPrev b with
          | none => simp [ha, hb] at hev
          | some vb =>
              simp only [ha, hb, Option.some.injEq] at hev; subst hev
              obtain ⟨ca, hca⟩ := lowerDeclExpr_sound_noLoads sm kind slices declEnv coreEnv mem hsub inPrev a hp.1 hnr.1 hnl.1 va ha
              obtain ⟨cb, hcb⟩ := lowerDeclExpr_sound_noLoads sm kind slices declEnv coreEnv mem hsub inPrev b hp.2 hnr.2 hnl.2 vb hb
              simpa [lowerDeclExpr] using evalExpr_lowerBinOpExpr kind slices mem coreEnv op _ _ va vb ca cb hca hcb
  | inPrev, .unop op a, hp, hnr, hnl, v, hev => by
      simp only [declExprIsPureCore, exprNoReservedVars, exprNoMemLoads] at hp hnr hnl
      cases op with
      | prev =>
          simp only [evalDeclExpr] at hev
          simpa [lowerDeclExpr] using lowerDeclExpr_sound_noLoads sm kind slices declEnv coreEnv mem hsub true a hp hnr hnl v hev
      | hold =>
          simp only [evalDeclExpr] at hev
          simpa [lowerDeclExpr] using lowerDeclExpr_sound_noLoads sm kind slices declEnv coreEnv mem hsub false a hp hnr hnl v hev
      | neg | bitNot | not =>
          simp only [evalDeclExpr] at hev
          cases ha : evalDeclExpr sm declEnv mem inPrev a with
          | none => simp [ha] at hev
          | some va =>
              simp only [ha, Option.map_some, Option.some.injEq] at hev; subst hev
              obtain ⟨ca, hca⟩ := lowerDeclExpr_sound_noLoads sm kind slices declEnv coreEnv mem hsub inPrev a hp hnr hnl va ha
              exact ⟨_, by simp only [lowerDeclExpr, evalExpr, hca, scalarOf]; rfl⟩
  | inPrev, .fieldGet b _, hp, hnr, hnl, v, hev =>
      lowerDeclExpr_sound_noLoads sm kind slices declEnv coreEnv mem hsub inPrev b hp hnr hnl v hev
  | _, .indexGet _ _, _, _, hnl, _, _ | _, .entityField _ _ _, _, _, hnl, _, _
  | _, .sliceAll _ _, _, _, hnl, _, _ => by simp [exprNoMemLoads] at hnl
  | _, .letE _ _ _, hp, _, _, _, _ | _, .ifE _ _ _, hp, _, _, _, _ | _, .matchE _ _, hp, _, _, _, _
  | _, .repeatE _ _ _ _, hp, _, _, _, _ | _, .foldE _ _ _ _ _, hp, _, _, _, _
  | _, .forExpr _ _ _, hp, _, _, _, _ | _, .soacMap _ _ _, hp, _, _, _, _
  | _, .soacReduce _ _ _, hp, _, _, _, _ | _, .soacScan _ _ _, hp, _, _, _, _
  | _, .soacScatter _ _ _ _, hp, _, _, _, _ | _, .call _ _, hp, _, _, _, _ => by
      simp [declExprIsPureCore] at hp

private theorem lowerDeclExpr_sound_any (L : MemoryLayout) (hL : L.valid = true) (sm : DeclSlotMap)
    (kind : FnKind) (slices : List SliceRef)
    (declEnv coreEnv : Env) (mem : Mem) (hwf : mem.WFLayout L) (hsub : envSubUser declEnv coreEnv)
    (inPrev : Bool) (e : DeclExpr)
    (hp : declExprIsPureCore sm e = true) (hnr : exprNoReservedVars e = true)
    (hmode : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads e = true)
    (v : BitVec 128) (hev : evalDeclExpr sm declEnv mem inPrev e = some v) :
    ∃ cov, evalExpr kind slices coreEnv mem (lowerDeclExpr sm inPrev e) = some (.scalar v, cov) := by
  rcases hmode with ⟨rfl, rfl⟩ | hnl
  · exact lowerDeclExpr_sound L hL sm declEnv coreEnv mem hwf hsub inPrev e hp hnr v hev
  · exact lowerDeclExpr_sound_noLoads sm kind slices declEnv coreEnv mem hsub inPrev e hp hnr hnl v hev

/-- Pure-core `lowerExprWithCalls` soundness (structural on `e`). -/
private theorem evalStmt_lowerExprWithCalls_pure (L : MemoryLayout) (hL : L.valid = true)
    (prog : CoreProg) (sm : DeclSlotMap) (kind : FnKind) (slices : List SliceRef)
    (declEnv coreEnv : Env) (mem : Mem) (hwf : mem.WFLayout L) (hsub : envSubUser declEnv coreEnv)
    (dst : String) :
    ∀ (inPrev : Bool) (depth : Nat) (e : DeclExpr) (res : BitVec 128),
      declExprIsPureCore sm e = true →
      exprNoReservedVars e = true →
      ((kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads e = true) →
      evalDeclExpr sm declEnv mem inPrev e = some res →
      ∃ f env' c,
        evalStmt prog f kind slices coreEnv mem (lowerExprWithCalls sm inPrev dst depth e) =
          some (env', mem, c, .normal) ∧
        envLookup env' dst = some (.scalar res) ∧
        (∀ y, y ≠ dst → ¬ isExprTempGe depth y → envLookup env' y = envLookup coreEnv y)
  | ip, _, .lit n, r0, hp0, hnr0, hm0, hev0 => by
      obtain ⟨cv, hcv⟩ := lowerDeclExpr_sound_any L hL sm kind slices declEnv coreEnv mem hwf hsub ip (.lit n) hp0 hnr0 hm0 r0 hev0
      refine ⟨1, envSet coreEnv dst (.scalar r0), cv, by simpa [lowerExprWithCalls] using evalStmt_assign_eq prog 0 kind slices coreEnv mem dst _ _ cv hcv,
        envLookup_set_self _ _ _, fun y hyd _ => envLookup_set_ne _ _ _ _ (beq_false_of_ne hyd.symm)⟩
  | ip, _, .boolLit b, r0, hp0, hnr0, hm0, hev0 => by
      obtain ⟨cv, hcv⟩ := lowerDeclExpr_sound_any L hL sm kind slices declEnv coreEnv mem hwf hsub ip (.boolLit b) hp0 hnr0 hm0 r0 hev0
      refine ⟨1, envSet coreEnv dst (.scalar r0), cv, by simpa [lowerExprWithCalls] using evalStmt_assign_eq prog 0 kind slices coreEnv mem dst _ _ cv hcv,
        envLookup_set_self _ _ _, fun y hyd _ => envLookup_set_ne _ _ _ _ (beq_false_of_ne hyd.symm)⟩
  | ip, _, .strLit s, r0, hp0, hnr0, hm0, hev0 => by
      obtain ⟨cv, hcv⟩ := lowerDeclExpr_sound_any L hL sm kind slices declEnv coreEnv mem hwf hsub ip (.strLit s) hp0 hnr0 hm0 r0 hev0
      refine ⟨1, envSet coreEnv dst (.scalar r0), cv, by simpa [lowerExprWithCalls] using evalStmt_assign_eq prog 0 kind slices coreEnv mem dst _ _ cv hcv,
        envLookup_set_self _ _ _, fun y hyd _ => envLookup_set_ne _ _ _ _ (beq_false_of_ne hyd.symm)⟩
  | ip, _, .var x, r0, hp0, hnr0, hm0, hev0 => by
      obtain ⟨cv, hcv⟩ := lowerDeclExpr_sound_any L hL sm kind slices declEnv coreEnv mem hwf hsub ip (.var x) hp0 hnr0 hm0 r0 hev0
      refine ⟨1, envSet coreEnv dst (.scalar r0), cv, by simpa [lowerExprWithCalls] using evalStmt_assign_eq prog 0 kind slices coreEnv mem dst _ _ cv hcv,
        envLookup_set_self _ _ _, fun y hyd _ => envLookup_set_ne _ _ _ _ (beq_false_of_ne hyd.symm)⟩
  | ip, _, .indexGet b i, r0, hp0, hnr0, hm0, hev0 => by
      obtain ⟨cv, hcv⟩ := lowerDeclExpr_sound_any L hL sm kind slices declEnv coreEnv mem hwf hsub ip (.indexGet b i) hp0 hnr0 hm0 r0 hev0
      refine ⟨1, envSet coreEnv dst (.scalar r0), cv, by simpa [lowerExprWithCalls] using evalStmt_assign_eq prog 0 kind slices coreEnv mem dst _ _ cv hcv,
        envLookup_set_self _ _ _, fun y hyd _ => envLookup_set_ne _ _ _ _ (beq_false_of_ne hyd.symm)⟩
  | ip, _, .entityField b i f, r0, hp0, hnr0, hm0, hev0 => by
      obtain ⟨cv, hcv⟩ := lowerDeclExpr_sound_any L hL sm kind slices declEnv coreEnv mem hwf hsub ip (.entityField b i f) hp0 hnr0 hm0 r0 hev0
      refine ⟨1, envSet coreEnv dst (.scalar r0), cv, by simpa [lowerExprWithCalls] using evalStmt_assign_eq prog 0 kind slices coreEnv mem dst _ _ cv hcv,
        envLookup_set_self _ _ _, fun y hyd _ => envLookup_set_ne _ _ _ _ (beq_false_of_ne hyd.symm)⟩
  | ip, _, .fieldGet b f, r0, hp0, hnr0, hm0, hev0 => by
      obtain ⟨cv, hcv⟩ := lowerDeclExpr_sound_any L hL sm kind slices declEnv coreEnv mem hwf hsub ip (.fieldGet b f) hp0 hnr0 hm0 r0 hev0
      refine ⟨1, envSet coreEnv dst (.scalar r0), cv, by simpa [lowerExprWithCalls] using evalStmt_assign_eq prog 0 kind slices coreEnv mem dst _ _ cv hcv,
        envLookup_set_self _ _ _, fun y hyd _ => envLookup_set_ne _ _ _ _ (beq_false_of_ne hyd.symm)⟩
  | ip, _, .sliceAll b f, r0, hp0, hnr0, hm0, hev0 => by
      obtain ⟨cv, hcv⟩ := lowerDeclExpr_sound_any L hL sm kind slices declEnv coreEnv mem hwf hsub ip (.sliceAll b f) hp0 hnr0 hm0 r0 hev0
      refine ⟨1, envSet coreEnv dst (.scalar r0), cv, by simpa [lowerExprWithCalls] using evalStmt_assign_eq prog 0 kind slices coreEnv mem dst _ _ cv hcv,
        envLookup_set_self _ _ _, fun y hyd _ => envLookup_set_ne _ _ _ _ (beq_false_of_ne hyd.symm)⟩
  | ip, _, .binop op a b, r0, hp0, hnr0, hm0, hev0 => by
      obtain ⟨cv, hcv⟩ := lowerDeclExpr_sound_any L hL sm kind slices declEnv coreEnv mem hwf hsub ip (.binop op a b) hp0 hnr0 hm0 r0 hev0
      refine ⟨1, envSet coreEnv dst (.scalar r0), cv, ?_, envLookup_set_self _ _ _,
        fun y hyd _ => envLookup_set_ne _ _ _ _ (beq_false_of_ne hyd.symm)⟩
      simpa [lowerExprWithCalls, hp0] using evalStmt_assign_eq prog 0 kind slices coreEnv mem dst _ _ cv hcv
  | ip, _, .vec3Lit x y z, r0, hp0, hnr0, hm0, hev0 => by
      obtain ⟨cv, hcv⟩ := lowerDeclExpr_sound_any L hL sm kind slices declEnv coreEnv mem hwf hsub ip (.vec3Lit x y z) hp0 hnr0 hm0 r0 hev0
      refine ⟨1, envSet coreEnv dst (.scalar r0), cv, ?_, envLookup_set_self _ _ _,
        fun y hyd _ => envLookup_set_ne _ _ _ _ (beq_false_of_ne hyd.symm)⟩
      simpa [lowerExprWithCalls, hp0] using evalStmt_assign_eq prog 0 kind slices coreEnv mem dst _ _ cv hcv
  | ip, dp, .unop op a, r0, hp0, hnr0, hm0, hev0 => by
      cases op with
      | prev =>
          simp only [declExprIsPureCore, exprNoReservedVars] at hp0 hnr0
          have hm' : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads a = true := by
            rcases hm0 with h | h; exact Or.inl h; exact Or.inr (by simpa [exprNoMemLoads] using h)
          obtain ⟨f1, e1, c1, hs1, hld1, hpr1⟩ :=
            evalStmt_lowerExprWithCalls_pure L hL prog sm kind slices declEnv coreEnv mem hwf hsub dst true (dp + 1) a r0 hp0 hnr0 hm' hev0
          exact ⟨f1, e1, c1, by simpa [lowerExprWithCalls] using hs1, hld1, fun y hyd hynt =>
            hpr1 y hyd (fun h => hynt (isExprTempGe_mono (Nat.le_succ _) h))⟩
      | hold =>
          simp only [declExprIsPureCore, exprNoReservedVars] at hp0 hnr0
          have hm' : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads a = true := by
            rcases hm0 with h | h; exact Or.inl h; exact Or.inr (by simpa [exprNoMemLoads] using h)
          obtain ⟨f1, e1, c1, hs1, hld1, hpr1⟩ :=
            evalStmt_lowerExprWithCalls_pure L hL prog sm kind slices declEnv coreEnv mem hwf hsub dst false (dp + 1) a r0 hp0 hnr0 hm' hev0
          exact ⟨f1, e1, c1, by simpa [lowerExprWithCalls] using hs1, hld1, fun y hyd hynt =>
            hpr1 y hyd (fun h => hynt (isExprTempGe_mono (Nat.le_succ _) h))⟩
      | neg | bitNot | not =>
          obtain ⟨cv, hcv⟩ := lowerDeclExpr_sound_any L hL sm kind slices declEnv coreEnv mem hwf hsub ip (.unop _ a) hp0 hnr0 hm0 r0 hev0
          refine ⟨1, envSet coreEnv dst (.scalar r0), cv, ?_, envLookup_set_self _ _ _,
            fun y hyd _ => envLookup_set_ne _ _ _ _ (beq_false_of_ne hyd.symm)⟩
          simpa [lowerExprWithCalls, hp0] using evalStmt_assign_eq prog 0 kind slices coreEnv mem dst _ _ cv hcv
  | _, _, .letE _ _ _, _, hp0, _, _, _ | _, _, .ifE _ _ _, _, hp0, _, _, _ | _, _, .matchE _ _, _, hp0, _, _, _
  | _, _, .repeatE _ _ _ _, _, hp0, _, _, _ | _, _, .foldE _ _ _ _ _, _, hp0, _, _, _
  | _, _, .forExpr _ _ _, _, hp0, _, _, _ | _, _, .soacMap _ _ _, _, hp0, _, _, _
  | _, _, .soacReduce _ _ _, _, hp0, _, _, _ | _, _, .soacScan _ _ _, _, hp0, _, _, _
  | _, _, .soacScatter _ _ _ _, _, hp0, _, _, _ | _, _, .call _ _, _, hp0, _, _, _ => by
      simp [declExprIsPureCore] at hp0

private theorem toIntOf_i32_ofNat (n : Nat) (hn : n < 2147483648) :
    Val.toIntOf .i32 (Val.maskToWidth 32 (BitVec.ofNat 128 n)) = (n : Int) := by
  have hlt : (Val.maskToWidth 32 (BitVec.ofNat 128 n)).toNat = n :=
    mask32_toNat_of_lt n (by omega)
  unfold Val.toIntOf Val.toSigned Ty.scalarWidth Ty.isSigned
  simp only [show (32 : Nat) ≠ 0 by decide, ↓reduceIte]
  unfold Val.maskToWidth
  simp only [BitVec.toNat_ofNat]
  rw [Nat.mod_eq_of_lt (by omega : n < 2 ^ 128),
      Nat.mod_eq_of_lt (by omega : n < 2 ^ 32),
      Nat.mod_eq_of_lt (by omega : n < 2 ^ 128),
      Nat.mod_eq_of_lt (by omega : n < 2 ^ 32),
      Nat.mod_eq_of_lt (by omega : n < 2 ^ 128)]
  have h1 : n < 2 ^ (32 - 1) := by omega
  simp only [h1, ↓reduceIte]

private theorem satAdd_i32_succ (cur : Nat) (h : cur + 1 < 2147483648) :
    (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 cur))
      (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1 =
    Val.maskToWidth 32 (BitVec.ofNat 128 (cur + 1)) := by
  unfold evalBinop satAdd
  simp only [Ty.scalarWidth, Ty.isSigned, Ty.isScalar, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  rw [toIntOf_i32_ofNat cur (by omega), toIntOf_i32_ofNat 1 (by omega)]
  unfold clampPack Val.maskToWidth
  simp only [show (32 : Nat) ≠ 0 by decide, ↓reduceIte]
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_ofNat, BitVec.toNat_ofInt]
  have hmin : min (2 ^ (32 - 1) - 1 : Int) ((cur : Int) + ((1 : Nat) : Int)) = (cur : Int) + 1 := by omega
  have hmax : max (-(2 ^ (32 - 1) : Int)) ((cur : Int) + 1) = (cur : Int) + 1 := by omega
  rw [hmin, hmax]
  have heq : (((cur : Int) + 1) % ((2 ^ 32 : Nat) : Int)).toNat = cur + 1 := by omega
  rw [heq, Nat.mod_eq_of_lt (by omega : cur + 1 < 2 ^ 128),
      Nat.mod_eq_of_lt (by omega : cur + 1 < 2 ^ 32),
      Nat.mod_eq_of_lt (by omega : cur + 1 < 2 ^ 128)]

/-- Reusable counted-`while` loop equivalence lemma: proves `CoreStmt.whileStmt` iterating
    `iterVar` from `cur` to `limit` (`limit < 2^31`) preserves any invariant `Inv`! -/
private theorem evalWhile_countLoop_gen (prog : CoreProg) (kind : FnKind) (slices : List SliceRef)
    (iterVar : String) (limit : Nat) (hlim : limit < 2147483648)
    (Inv : Nat → Env → Mem → Prop) (bodyCore : CoreStmt) (done : Env → Mem → Prop)
    (hzero : ∀ env mem, Inv limit env mem → done env mem)
    (hstep : ∀ i env mem, i < limit → Inv i env mem →
      envLookup env iterVar = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i))) ∧
      ∃ f0 env1 mem1 c0,
        evalStmt prog f0 kind slices env mem bodyCore = some (env1, mem1, c0, .normal) ∧
        envLookup env1 iterVar = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i))) ∧
        Inv (i + 1) (envSet env1 iterVar (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 (i + 1))))) mem1) :
    ∀ (rem cur : Nat) (env : Env) (mem : Mem) (count : Nat),
      cur + rem = limit → Inv cur env mem →
      (rem = 0 → envLookup env iterVar = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 limit)))) →
      ∃ fuel env2 mem2 cov,
        evalWhile prog fuel kind slices count env mem
          (.binop .i32 .lt (.var iterVar) (.lit .i32 (BitVec.ofNat 128 limit)))
          (.seq bodyCore (.assign iterVar (.binop .i32 .add (.var iterVar) (.lit .i32 1)))) =
          some (env2, mem2, cov, .normal) ∧
        done env2 mem2 := by
  intro rem
  induction rem with
  | zero =>
      intro cur env mem count hsum hinv hlu
      have hcur : cur = limit := by omega
      rw [hcur] at hinv
      have hlu' := hlu rfl
      have hcond : evalExpr kind slices env mem
          (.binop .i32 .lt (.var iterVar) (.lit .i32 (BitVec.ofNat 128 limit))) =
          some (.scalar 0, 0 ||| 0 ||| (evalBinop .i32 .lt (Val.maskToWidth 32 (BitVec.ofNat 128 limit))
            (Val.maskToWidth 32 (BitVec.ofNat 128 limit))).2) := by
        simp only [evalExpr, hlu', val_ofTy_i32, Option.map_some, scalarOf]
        unfold evalBinop
        simp only [toIntOf_i32_ofNat limit hlim, Int.lt_irrefl, ↓reduceIte]
      refine ⟨1, env, mem, 0 ||| 0 ||| (evalBinop .i32 .lt (Val.maskToWidth 32 (BitVec.ofNat 128 limit))
        (Val.maskToWidth 32 (BitVec.ofNat 128 limit))).2 ||| (if count = 0 then covLoop0 else 0), ?_, hzero env mem hinv⟩
      simp only [evalWhile, hcond, scalarOf, ↓reduceIte]
  | succ rem' ih =>
      intro cur env mem count hsum hinv _
      have hcurLt : cur < limit := by omega
      obtain ⟨hlu, f0, env1, mem1, c0, hst0, hlu1, hinv1⟩ := hstep cur env mem hcurLt hinv
      have hsucc := satAdd_i32_succ cur (by omega)
      let envNext := envSet env1 iterVar (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 (cur + 1))))
      have hluNext : rem' = 0 → envLookup envNext iterVar = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 limit))) := by
        intro h0
        have heq : cur + 1 = limit := by omega
        rw [← heq]; exact envLookup_set_self _ _ _
      obtain ⟨fw, env2, mem2, cw, hrest, hdone⟩ := ih (cur + 1) envNext mem1 (count + 1) (by omega) hinv1 hluNext
      have hcond : evalExpr kind slices env mem
          (.binop .i32 .lt (.var iterVar) (.lit .i32 (BitVec.ofNat 128 limit))) =
          some (.scalar 1, 0 ||| 0 ||| (evalBinop .i32 .lt (Val.maskToWidth 32 (BitVec.ofNat 128 cur))
            (Val.maskToWidth 32 (BitVec.ofNat 128 limit))).2) := by
        have hltInt : (cur : Int) < (limit : Int) := by omega
        simp only [evalExpr, hlu, val_ofTy_i32, Option.map_some, scalarOf]
        unfold evalBinop
        simp only [toIntOf_i32_ofNat cur (by omega), toIntOf_i32_ofNat limit hlim, hltInt, ↓reduceIte]
      have h1Bv : (1 : BitVec 128) = BitVec.ofNat 128 1 := rfl
      have hincr : evalExpr kind slices env1 mem1
          (.binop .i32 .add (.var iterVar) (.lit .i32 1)) =
          some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 (cur + 1))),
                0 ||| 0 ||| (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 cur))
                  (Val.maskToWidth 32 (BitVec.ofNat 128 1))).2) := by
        simp only [evalExpr, hlu1, val_ofTy_i32, h1Bv, Option.map_some, scalarOf, hsucc]
      let fmax := Nat.max f0 fw + 1
      have hle0 : f0 ≤ fmax := Nat.le_trans (Nat.le_max_left f0 fw) (Nat.le_succ _)
      have hlew : fw ≤ fmax + 1 := Nat.le_trans (Nat.le_max_right f0 fw) (Nat.le_trans (Nat.le_succ _) (Nat.le_succ _))
      have hst0' := (rvsdg_evalStmt_fuel_mono prog f0 fmax hle0).1 _ _ _ _ _ _ hst0
      have hrest' := (rvsdg_evalStmt_fuel_mono prog fw (fmax + 1) hlew).2 _ _ _ _ _ _ _ _ hrest
      have hass : evalStmt prog fmax kind slices env1 mem1
          (.assign iterVar (.binop .i32 .add (.var iterVar) (.lit .i32 1))) =
          some (envNext, mem1, _, .normal) :=
        evalStmt_assign_eq prog (Nat.max f0 fw) kind slices env1 mem1 _ _ _ _ hincr
      have hbodySeq := evalStmt_seq_eq prog fmax kind slices env env1 envNext mem mem1 mem1 c0 _ _ _ .normal hst0' hass
      have h1ne : (1 : BitVec 128) ≠ 0 := by decide
      refine ⟨fmax + 2, env2, mem2,
        (0 ||| 0 ||| (evalBinop .i32 .lt (Val.maskToWidth 32 (BitVec.ofNat 128 cur))
          (Val.maskToWidth 32 (BitVec.ofNat 128 limit))).2) |||
          (c0 ||| (0 ||| 0 ||| (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 cur))
            (Val.maskToWidth 32 (BitVec.ofNat 128 1))).2)) ||| cw ||| loopCov count,
        ?_, hdone⟩
      conv => lhs; unfold evalWhile
      simp only [hcond, scalarOf, h1ne, ↓reduceIte, hbodySeq, hrest']

private theorem envLookup_envInit_of_params :
    ∀ (params : List (String × Ty)) (vals : List Val) (locals : List (String × Ty)) (x : String) (v : Val),
      listNoDup (params.map Prod.fst) = true →
      params.length = vals.length →
      envLookup ((params.zip vals).map (fun pr => (pr.1.1, pr.2))) x = some v →
      envLookup (envOfParams params vals ++ locals.map (fun l => (l.1, zeroValOfTy l.2))) x = some v := by
  intro params
  induction params with
  | nil => intro vals _ _ _ _ _ h; cases vals <;> simp [envLookup] at h
  | cons hd tl ih =>
      intro vals locals x v hnd hlen hlu
      cases vals with
      | nil => simp at hlen
      | cons v0 vs =>
          simp only [List.length_cons, Nat.succ.injEq] at hlen
          simp only [List.map_cons, listNoDup, Bool.and_eq_true, Bool.not_eq_true'] at hnd
          simp only [List.zip_cons_cons, List.map_cons, envLookup, List.find?] at hlu
          simp only [envOfParams, List.cons_append, envLookup, List.find?]
          by_cases heq : (hd.1 == x) = true
          · simp only [heq] at hlu ⊢; exact hlu
          · have hnef : (hd.1 == x) = false := Bool.eq_false_iff.mpr heq
            simp only [hnef] at hlu ⊢
            exact ih vs locals x v hnd.2 hlen hlu

private theorem mem_buildLoweredCoreProg_shape (L : MemoryLayout) (sm : DeclSlotMap)
    (p : DeclProg) (sd : ShapeDecl) (h : lookupDeclShape p sd.name = some sd) :
    (lowerShape L sd).1 ∈ (buildLoweredCoreProg L sm p).fns := by
  unfold lookupDeclShape at h
  obtain ⟨it, hit, hEq⟩ := List.exists_of_findSome?_eq_some h
  cases it with
  | shapeDecl d =>
      simp only at hEq
      split at hEq
      · injection hEq with hds; subst hds
        unfold buildLoweredCoreProg
        apply List.mem_append_left
        apply List.mem_append_left
        apply List.mem_append_left
        apply List.mem_append_left
        exact List.mem_filterMap.mpr ⟨.shapeDecl d, hit, rfl⟩
      · cases hEq
  | _ => cases hEq

private theorem mem_buildLoweredCoreProg_step (L : MemoryLayout) (sm : DeclSlotMap)
    (p : DeclProg) (st : StepDecl) (h : lookupDeclStep p st.name = some st) :
    lowerStep L sm st ∈ (buildLoweredCoreProg L sm p).fns := by
  unfold lookupDeclStep at h
  obtain ⟨it, hit, hEq⟩ := List.exists_of_findSome?_eq_some h
  cases it with
  | stepDecl d =>
      simp only at hEq
      split at hEq
      · injection hEq with hds; subst hds
        unfold buildLoweredCoreProg
        apply List.mem_append_left
        apply List.mem_append_left
        apply List.mem_append_left
        apply List.mem_append_right
        exact List.mem_filterMap.mpr ⟨.stepDecl d, hit, rfl⟩
      · cases hEq
  | _ => cases hEq

private theorem evalDeclShape_lookup_name (p : DeclProg) (fn : String) (sd : ShapeDecl)
    (h : lookupDeclShape p fn = some sd) : sd.name = fn := by
  unfold lookupDeclShape at h
  obtain ⟨it, _, hEq⟩ := List.exists_of_findSome?_eq_some h
  cases it with
  | shapeDecl d =>
      simp only at hEq
      split at hEq
      · rename_i hnm; injection hEq with hds; subst hds; exact beq_iff_eq.mp hnm
      · cases hEq
  | _ => cases hEq

private theorem evalDeclStep_lookup_name (p : DeclProg) (fn : String) (st : StepDecl)
    (h : lookupDeclStep p fn = some st) : st.name = fn := by
  unfold lookupDeclStep at h
  obtain ⟨it, _, hEq⟩ := List.exists_of_findSome?_eq_some h
  cases it with
  | stepDecl d =>
      simp only at hEq
      split at hEq
      · rename_i hnm; injection hEq with hds; subst hds; exact beq_iff_eq.mp hnm
      · cases hEq
  | _ => cases hEq

private theorem shapeDecl_in_items_of_lookup (p : DeclProg) (fn : String) (sd : ShapeDecl)
    (h : lookupDeclShape p fn = some sd) : WorldItem.shapeDecl sd ∈ p.items := by
  unfold lookupDeclShape at h
  obtain ⟨it, hit, hEq⟩ := List.exists_of_findSome?_eq_some h
  cases it with
  | shapeDecl d =>
      simp only at hEq
      split at hEq
      · injection hEq with hds; subst hds; exact hit
      · cases hEq
  | _ => cases hEq

private theorem stepDecl_in_items_of_lookup (p : DeclProg) (fn : String) (st : StepDecl)
    (h : lookupDeclStep p fn = some st) : WorldItem.stepDecl st ∈ p.items := by
  unfold lookupDeclStep at h
  obtain ⟨it, hit, hEq⟩ := List.exists_of_findSome?_eq_some h
  cases it with
  | stepDecl d =>
      simp only at hEq
      split at hEq
      · injection hEq with hds; subst hds; exact hit
      · cases hEq
  | _ => cases hEq

/-- Structural soundness of `lowerExprWithCalls` (covering pure ops, `if`, `match` including
    enum variant tags, `abs`, `min`, `max`, AND genuine `CoreStmt.callStmt` calls to declared
    `shape_*` and `step_*` functions such as `SimWorld`'s `accel(body[a].pos, room(body[a].pos))`!),
    proving bit-exact match with `evalDeclExprFull` while leaving `mem` and all non-`dst`/non-temp
    variables 100% untouched! -/
private theorem evalStmt_lowerExprWithCalls_sound (L : MemoryLayout) (hL : L.valid = true)
    (p : DeclProg) (sm : DeclSlotMap)
    (hnd : listNoDup ((buildLoweredCoreProg L sm p).fns.map CoreFn.name) = true)
    (hnoRes : noReservedTempNames p = true)
    (hshapesNoShadow : p.items.all (fun it =>
      match it with
      | .shapeDecl d => d.lets.all (fun pr => pr.1 != d.paramName)
      | _ => true) = true)
    (hstepsOk : p.items.all (fun it =>
      match it with
      | .stepDecl d =>
          listNoDup (d.params.map Prod.fst) &&
          exprNoMemLoads d.body && exprDirectLowerable sm d.body
      | _ => true) = true)
    (hshapeSlotSync : ∀ fn sd, lookupDeclShape p fn = some sd → (sm.lookupShape fn).isSome = true)
    (hstepSlotSync : ∀ fn st, lookupDeclStep p fn = some st → (sm.lookupShape fn).isNone = true) :
    ∀ (exprFuel : Nat) (kind : FnKind) (slices : List SliceRef) (inPrev : Bool)
      (dst : String) (depth : Nat) (declEnv coreEnv : Env) (mem : Mem) (e : DeclExpr) (res : BitVec 128),
      mem.WFLayout L →
      ((kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads e = true) →
      exprNoReservedVars e = true →
      exprDirectLowerable sm e = true →
      envSubUser declEnv coreEnv →
      evalDeclExprFull p sm exprFuel inPrev declEnv mem e = some res →
      ∃ f env' c,
        evalStmt (buildLoweredCoreProg L sm p) f kind slices coreEnv mem
          (lowerExprWithCalls sm inPrev dst depth e) = some (env', mem, c, .normal) ∧
        envLookup env' dst = some (.scalar res) ∧
        (∀ y, y ≠ dst → ¬ isExprTempGe depth y → envLookup env' y = envLookup coreEnv y) := by
  intro exprFuel
  induction exprFuel with
  | zero => intro _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hev; cases hev
  | succ fuel ihF =>
      intro kind slices inPrev dst depth declEnv coreEnv mem e res hwf hmode hnr hdir hsub hev
      by_cases hp : declExprIsPureCore sm e = true
      · simp only [evalDeclExprFull, hp, ↓reduceIte] at hev
        exact evalStmt_lowerExprWithCalls_pure L hL (buildLoweredCoreProg L sm p) sm kind slices
          declEnv coreEnv mem hwf hsub dst inPrev depth e res hp hnr hmode hev
      · have hpf : declExprIsPureCore sm e = false := Bool.eq_false_iff.mpr hp
        simp only [evalDeclExprFull, hpf, Bool.false_eq_true, ↓reduceIte] at hev
        cases e with
        | lit _ | boolLit _ | strLit _ | var _ | indexGet _ _ | entityField _ _ _ | fieldGet _ _ | sliceAll _ _ =>
            cases hev
        | letE _ _ _ | repeatE _ _ _ _ | foldE _ _ _ _ _ | forExpr _ _ _ | soacMap _ _ _
        | soacReduce _ _ _ | soacScan _ _ _ | soacScatter _ _ _ _ =>
            simp [exprDirectLowerable] at hdir
        | ifE c t f =>
            simp only [exprNoReservedVars, exprDirectLowerable, Bool.and_eq_true] at hnr hdir
            have hmc : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads c = true := by
              rcases hmode with h | h; exact Or.inl h
              simp only [exprNoMemLoads, Bool.and_eq_true] at h; exact Or.inr h.1.1
            have hmt : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads t = true := by
              rcases hmode with h | h; exact Or.inl h
              simp only [exprNoMemLoads, Bool.and_eq_true] at h; exact Or.inr h.1.2
            have hmf : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads f = true := by
              rcases hmode with h | h; exact Or.inl h
              simp only [exprNoMemLoads, Bool.and_eq_true] at h; exact Or.inr h.2
            cases hc : evalDeclExprFull p sm fuel inPrev declEnv mem c with
            | none => simp [hc] at hev
            | some vc =>
                simp only [hc] at hev
                let cVar := "__e" ++ depthTag depth ++ "_" ++ "if"
                obtain ⟨fc, env1, cc, hsc, hlc, hprc⟩ :=
                  ihF kind slices inPrev cVar (depth + 1) declEnv coreEnv mem c vc hwf hmc hnr.1.1 hdir.1.1 hsub hc
                have hsub1 : envSubUser declEnv env1 := fun u vu hu hlu => by
                  rw [hprc u (fun he => by rw [he, isReservedTemp_expr] at hu; cases hu) (not_isExprTempGe_of_user hu)]
                  exact hsub u vu hu hlu
                by_cases hvc0 : vc = 0
                · have hneF : (vc != 0) = false := by rw [hvc0]; rfl
                  simp only [hneF, Bool.false_eq_true, ↓reduceIte] at hev
                  obtain ⟨ff, env2, cf, hsf, hld2, hprf⟩ :=
                    ihF kind slices inPrev dst (depth + 1) declEnv env1 mem f res hwf hmf hnr.2 hdir.2 hsub1 hev
                  rw [hvc0] at hlc
                  have hif := evalStmt_if_false_eq (buildLoweredCoreProg L sm p) ff kind slices env1 env2 mem mem
                    (.var cVar) (lowerExprWithCalls sm inPrev dst (depth + 1) t)
                    (lowerExprWithCalls sm inPrev dst (depth + 1) f) 0 cf .normal (by simp [evalExpr, hlc]) hsf
                  obtain ⟨ftot, ctot, htot⟩ := evalStmt_seq_combine (buildLoweredCoreProg L sm p) kind slices
                    coreEnv env1 env2 mem mem mem fc (ff + 1) cc _ _ _ .normal hsc hif
                  refine ⟨ftot, env2, ctot, ?_, hld2, ?_⟩
                  · simpa [lowerExprWithCalls, cVar] using htot
                  · intro y hyd hynt
                    have hynt1 : ¬ isExprTempGe (depth + 1) y := fun h => hynt (isExprTempGe_mono (Nat.le_succ _) h)
                    rw [hprf y hyd hynt1, hprc y (fun h => hynt ⟨depth, "if", Nat.le_refl _, h⟩) hynt1]
                · have hneT : (vc != 0) = true := bne_iff_ne.mpr hvc0
                  simp only [hneT, ↓reduceIte] at hev
                  obtain ⟨ft, env2, ct, hst, hld2, hprt⟩ :=
                    ihF kind slices inPrev dst (depth + 1) declEnv env1 mem t res hwf hmt hnr.1.2 hdir.1.2 hsub1 hev
                  have hif := evalStmt_if_true_eq (buildLoweredCoreProg L sm p) ft kind slices env1 env2 mem mem
                    (.var cVar) (lowerExprWithCalls sm inPrev dst (depth + 1) t)
                    (lowerExprWithCalls sm inPrev dst (depth + 1) f) vc 0 ct .normal (by simp [evalExpr, hlc]) hvc0 hst
                  obtain ⟨ftot, ctot, htot⟩ := evalStmt_seq_combine (buildLoweredCoreProg L sm p) kind slices
                    coreEnv env1 env2 mem mem mem fc (ft + 1) cc _ _ _ .normal hsc hif
                  refine ⟨ftot, env2, ctot, ?_, hld2, ?_⟩
                  · simpa [lowerExprWithCalls, cVar] using htot
                  · intro y hyd hynt
                    have hynt1 : ¬ isExprTempGe (depth + 1) y := fun h => hynt (isExprTempGe_mono (Nat.le_succ _) h)
                    rw [hprt y hyd hynt1, hprc y (fun h => hynt ⟨depth, "if", Nat.le_refl _, h⟩) hynt1]
        | matchE scrut arms =>
            simp only [exprNoReservedVars, exprDirectLowerable, Bool.and_eq_true] at hnr hdir
            have hms : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads scrut = true := by
              rcases hmode with h | h; exact Or.inl h
              simp only [exprNoMemLoads, Bool.and_eq_true] at h; exact Or.inr h.1
            have hma : (kind = .step ∧ slices = stepSlicesOf L) ∨ armsNoMemLoads arms = true := by
              rcases hmode with h | h; exact Or.inl h
              simp only [exprNoMemLoads, Bool.and_eq_true] at h; exact Or.inr h.2
            cases hs : evalDeclExprFull p sm fuel inPrev declEnv mem scrut with
            | none => simp [hs] at hev
            | some vs =>
                simp only [hs] at hev
                let sVar := "__e" ++ depthTag depth ++ "_" ++ "m"
                obtain ⟨fs, env1, cs, hss, hls, hprs⟩ :=
                  ihF kind slices inPrev sVar (depth + 1) declEnv coreEnv mem scrut vs hwf hms hnr.1 hdir.1 hsub hs
                have hsub1 : envSubUser declEnv env1 := fun u vu hu hlu => by
                  rw [hprs u (fun he => by rw [he, isReservedTemp_expr] at hu; cases hu) (not_isExprTempGe_of_user hu)]
                  exact hsub u vu hu hlu
                have hArms : ∀ (as : List (DeclPat × DeclExpr)),
                    armsNoReservedVars as = true →
                    armsDirectLowerable sm as = true →
                    ((kind = .step ∧ slices = stepSlicesOf L) ∨ armsNoMemLoads as = true) →
                    evalDeclArmsAux sm vs (fun vEnv b => evalDeclExprFull p sm fuel inPrev vEnv mem b) declEnv as = some res →
                    ∃ fa env2 ca,
                      evalStmt (buildLoweredCoreProg L sm p) fa kind slices env1 mem
                        (lowerMatchArms sm inPrev dst depth sVar as) = some (env2, mem, ca, .normal) ∧
                      envLookup env2 dst = some (.scalar res) ∧
                      (∀ y, y ≠ dst → ¬ isExprTempGe (depth + 1) y → envLookup env2 y = envLookup env1 y) := by
                  intro as
                  induction as with
                  | nil =>
                      intro _ _ _ hae
                      simp only [evalDeclArmsAux, Option.some.injEq] at hae; subst hae
                      have h0 : evalExpr kind slices env1 mem (.lit .i32 0) = some (.scalar 0, 0) := by
                        simp [evalExpr, Val.ofTy, Ty.scalarWidth, Val.maskToWidth]
                      refine ⟨1, envSet env1 dst (.scalar 0), 0,
                        by simpa [lowerMatchArms] using evalStmt_assign_eq _ 0 kind slices env1 mem dst _ _ 0 h0,
                        envLookup_set_self _ _ _, fun y hyd _ => envLookup_set_ne _ _ _ _ (beq_false_of_ne hyd.symm)⟩
                  | cons hd tl iha =>
                      obtain ⟨pat, body⟩ := hd
                      intro hnrA hdirA hmA hae
                      simp only [armsNoReservedVars, armsDirectLowerable, Bool.and_eq_true] at hnrA hdirA
                      have hmb : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads body = true := by
                        rcases hmA with h | h; exact Or.inl h
                        simp only [armsNoMemLoads, Bool.and_eq_true] at h; exact Or.inr h.1
                      have hmtl : (kind = .step ∧ slices = stepSlicesOf L) ∨ armsNoMemLoads tl = true := by
                        rcases hmA with h | h; exact Or.inl h
                        simp only [armsNoMemLoads, Bool.and_eq_true] at h; exact Or.inr h.2
                      cases pat with
                      | wild =>
                          simp only [evalDeclArmsAux] at hae
                          simpa [lowerMatchArms] using ihF kind slices inPrev dst (depth + 1) declEnv env1 mem body res
                            hwf hmb hnrA.1.2 hdirA.1.2 hsub1 hae
                      | lit k =>
                          simp only [evalDeclArmsAux] at hae
                          have hcond : evalExpr kind slices env1 mem
                              (.binop .i32 .eq (.var sVar) (.lit .i32 (BitVec.ofNat 128 k))) =
                              some (.scalar (evalBinop .i32 .eq vs (Val.maskToWidth 32 (BitVec.ofNat 128 k))).1,
                                0 ||| 0 ||| (evalBinop .i32 .eq vs (Val.maskToWidth 32 (BitVec.ofNat 128 k))).2) := by
                            simp only [evalExpr, hls, val_ofTy_i32, Option.map_some, scalarOf]
                          by_cases heq0 : (evalBinop .i32 .eq vs (Val.maskToWidth 32 (BitVec.ofNat 128 k))).1 = 0
                          · have hneF : ((evalBinop .i32 .eq vs (Val.maskToWidth 32 (BitVec.ofNat 128 k))).1 != 0) = false := by rw [heq0]; rfl
                            simp only [hneF, Bool.false_eq_true, ↓reduceIte] at hae
                            rw [heq0] at hcond
                            obtain ⟨ft, e2, ct, hst, hld2, hpr2⟩ := iha hnrA.2 hdirA.2 hmtl hae
                            exact ⟨ft + 1, e2, _, by simpa [lowerMatchArms] using evalStmt_if_false_eq _ ft kind slices env1 e2 mem mem _ _ _ _ ct .normal hcond hst, hld2, hpr2⟩
                          · have hneT : ((evalBinop .i32 .eq vs (Val.maskToWidth 32 (BitVec.ofNat 128 k))).1 != 0) = true := bne_iff_ne.mpr heq0
                            simp only [hneT, ↓reduceIte] at hae
                            obtain ⟨fb, e2, cb, hsb, hld2, hpr2⟩ :=
                              ihF kind slices inPrev dst (depth + 1) declEnv env1 mem body res hwf hmb hnrA.1.2 hdirA.1.2 hsub1 hae
                            exact ⟨fb + 1, e2, _, by simpa [lowerMatchArms] using evalStmt_if_true_eq _ fb kind slices env1 e2 mem mem _ _ _ _ _ cb .normal hcond heq0 hsb, hld2, hpr2⟩
                      | boolLit b =>
                          simp only [evalDeclArmsAux] at hae
                          have hlitB : Val.maskToWidth 32 (if b then 1 else 0) = (if b then 1 else 0) := by
                            cases b <;> rfl
                          have hcond : evalExpr kind slices env1 mem
                              (.binop .i32 .eq (.var sVar) (.lit .i32 (if b then 1 else 0))) =
                              some (.scalar (evalBinop .i32 .eq vs (if b then 1 else 0)).1,
                                0 ||| 0 ||| (evalBinop .i32 .eq vs (if b then 1 else 0)).2) := by
                            simp only [evalExpr, hls, val_ofTy_i32, hlitB, Option.map_some, scalarOf]
                          by_cases heq0 : (evalBinop .i32 .eq vs (if b then 1 else 0)).1 = 0
                          · have hneF : ((evalBinop .i32 .eq vs (if b then 1 else 0)).1 != 0) = false := by rw [heq0]; rfl
                            simp only [hneF, Bool.false_eq_true, ↓reduceIte] at hae
                            rw [heq0] at hcond
                            obtain ⟨ft, e2, ct, hst, hld2, hpr2⟩ := iha hnrA.2 hdirA.2 hmtl hae
                            exact ⟨ft + 1, e2, _, by simpa [lowerMatchArms] using evalStmt_if_false_eq _ ft kind slices env1 e2 mem mem _ _ _ _ ct .normal hcond hst, hld2, hpr2⟩
                          · have hneT : ((evalBinop .i32 .eq vs (if b then 1 else 0)).1 != 0) = true := bne_iff_ne.mpr heq0
                            simp only [hneT, ↓reduceIte] at hae
                            obtain ⟨fb, e2, cb, hsb, hld2, hpr2⟩ :=
                              ihF kind slices inPrev dst (depth + 1) declEnv env1 mem body res hwf hmb hnrA.1.2 hdirA.1.2 hsub1 hae
                            exact ⟨fb + 1, e2, _, by simpa [lowerMatchArms] using evalStmt_if_true_eq _ fb kind slices env1 e2 mem mem _ _ _ _ _ cb .normal hcond heq0 hsb, hld2, hpr2⟩
                      | variant vNm bind? =>
                          cases bind? with
                          | some _ => simp at hdirA
                          | none =>
                              simp only [evalDeclArmsAux] at hae
                              let tag := (sm.lookupVariantTag vNm).getD 0
                              have hcond : evalExpr kind slices env1 mem
                                  (.binop .i32 .eq (.var sVar) (.lit .i32 (BitVec.ofNat 128 tag))) =
                                  some (.scalar (evalBinop .i32 .eq vs (Val.maskToWidth 32 (BitVec.ofNat 128 tag))).1,
                                    0 ||| 0 ||| (evalBinop .i32 .eq vs (Val.maskToWidth 32 (BitVec.ofNat 128 tag))).2) := by
                                simp only [evalExpr, hls, val_ofTy_i32, Option.map_some, scalarOf]
                              by_cases heq0 : (evalBinop .i32 .eq vs (Val.maskToWidth 32 (BitVec.ofNat 128 tag))).1 = 0
                              · have hneF : ((evalBinop .i32 .eq vs (Val.maskToWidth 32 (BitVec.ofNat 128 tag))).1 != 0) = false := by rw [heq0]; rfl
                                simp only [tag, hneF, Bool.false_eq_true, ↓reduceIte] at hae
                                rw [heq0] at hcond
                                obtain ⟨ft, e2, ct, hst, hld2, hpr2⟩ := iha hnrA.2 hdirA.2 hmtl hae
                                exact ⟨ft + 1, e2, _, by simpa [lowerMatchArms, tag] using evalStmt_if_false_eq _ ft kind slices env1 e2 mem mem _ _ _ _ ct .normal hcond hst, hld2, hpr2⟩
                              · have hneT : ((evalBinop .i32 .eq vs (Val.maskToWidth 32 (BitVec.ofNat 128 tag))).1 != 0) = true := bne_iff_ne.mpr heq0
                                simp only [tag, hneT, ↓reduceIte] at hae
                                obtain ⟨fb, e2, cb, hsb, hld2, hpr2⟩ :=
                                  ihF kind slices inPrev dst (depth + 1) declEnv env1 mem body res hwf hmb hnrA.1.2 hdirA.1.2 hsub1 hae
                                exact ⟨fb + 1, e2, _, by simpa [lowerMatchArms, tag] using evalStmt_if_true_eq _ fb kind slices env1 e2 mem mem _ _ _ _ _ cb .normal hcond heq0 hsb, hld2, hpr2⟩
                obtain ⟨fa, env2, ca, hsa, hld2, hpra⟩ := hArms arms hnr.2 hdir.2 hma hev
                obtain ⟨ftot, ctot, htot⟩ := evalStmt_seq_combine (buildLoweredCoreProg L sm p) kind slices
                  coreEnv env1 env2 mem mem mem fs fa cs ca _ _ .normal hss hsa
                refine ⟨ftot, env2, ctot, ?_, hld2, ?_⟩
                · simpa [lowerExprWithCalls, sVar] using htot
                · intro y hyd hynt
                  have hynt1 : ¬ isExprTempGe (depth + 1) y := fun h => hynt (isExprTempGe_mono (Nat.le_succ _) h)
                  rw [hpra y hyd hynt1, hprs y (fun h => hynt ⟨depth, "m", Nat.le_refl _, h⟩) hynt1]
        | binop op a b =>
            simp only [exprNoReservedVars, exprDirectLowerable, Bool.and_eq_true] at hnr hdir
            have hma : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads a = true := by
              rcases hmode with h | h; exact Or.inl h
              simp only [exprNoMemLoads, Bool.and_eq_true] at h; exact Or.inr h.1
            have hmb : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads b = true := by
              rcases hmode with h | h; exact Or.inl h
              simp only [exprNoMemLoads, Bool.and_eq_true] at h; exact Or.inr h.2
            cases ha : evalDeclExprFull p sm fuel inPrev declEnv mem a with
            | none => simp [ha] at hev
            | some va =>
                cases hb : evalDeclExprFull p sm fuel inPrev declEnv mem b with
                | none => simp [ha, hb] at hev
                | some vb =>
                    simp only [ha, hb, Option.some.injEq] at hev; subst hev
                    let aVar := "__e" ++ depthTag depth ++ "_" ++ "ba"
                    let bVar := "__e" ++ depthTag depth ++ "_" ++ "bb"
                    obtain ⟨fa, env1, ca, hsa, hla1, hpra⟩ :=
                      ihF kind slices inPrev aVar (depth + 1) declEnv coreEnv mem a va hwf hma hnr.1 hdir.1 hsub ha
                    have hsub1 : envSubUser declEnv env1 := fun u vu hu hlu => by
                      rw [hpra u (fun he => by rw [he, isReservedTemp_expr] at hu; cases hu) (not_isExprTempGe_of_user hu)]
                      exact hsub u vu hu hlu
                    obtain ⟨fb, env2, cb, hsb, hlb2, hprb⟩ :=
                      ihF kind slices inPrev bVar (depth + 1) declEnv env1 mem b vb hwf hmb hnr.2 hdir.2 hsub1 hb
                    have hla2 : envLookup env2 aVar = some (.scalar va) := by
                      rw [hprb aVar (tempName_ne_of_sfx_ne "__e" depth "ba" "bb" (by decide))
                          (not_isExprTempGe_of_lt (Nat.lt_succ_self depth) "ba"), hla1]
                    obtain ⟨cop, hop⟩ := evalExpr_lowerBinOpExpr kind slices mem env2 op (.var aVar) (.var bVar) va vb 0 0
                      (by simp [evalExpr, hla2]) (by simp [evalExpr, hlb2])
                    have hass := evalStmt_assign_eq (buildLoweredCoreProg L sm p) 0 kind slices env2 mem dst _ _ cop hop
                    obtain ⟨f23, c23, h23⟩ := evalStmt_seq_combine _ kind slices env1 env2 _ mem mem mem fb 1 cb cop _ _ .normal hsb hass
                    obtain ⟨f123, c123, h123⟩ := evalStmt_seq_combine _ kind slices coreEnv env1 _ mem mem mem fa f23 ca c23 _ _ .normal hsa h23
                    refine ⟨f123, envSet env2 dst (.scalar (evalDeclBinOp op va vb)), c123, ?_, envLookup_set_self _ _ _, ?_⟩
                    · simpa [lowerExprWithCalls, hpf, aVar, bVar] using h123
                    · intro y hyd hynt
                      have hynt1 : ¬ isExprTempGe (depth + 1) y := fun h => hynt (isExprTempGe_mono (Nat.le_succ _) h)
                      rw [envLookup_set_ne _ _ _ _ (beq_false_of_ne hyd.symm),
                        hprb y (fun h => hynt ⟨depth, "bb", Nat.le_refl _, h⟩) hynt1,
                        hpra y (fun h => hynt ⟨depth, "ba", Nat.le_refl _, h⟩) hynt1]
        | unop op a =>
            simp only [exprNoReservedVars, exprDirectLowerable] at hnr hdir
            have hma : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads a = true := by
              rcases hmode with h | h; exact Or.inl h; exact Or.inr (by simpa [exprNoMemLoads] using h)
            cases op with
            | prev =>
                obtain ⟨f1, e1, c1, hs1, hld1, hpr1⟩ :=
                  ihF kind slices true dst (depth + 1) declEnv coreEnv mem a res hwf hma hnr hdir hsub hev
                exact ⟨f1, e1, c1, by simpa [lowerExprWithCalls] using hs1, hld1, fun y hyd hynt =>
                  hpr1 y hyd (fun h => hynt (isExprTempGe_mono (Nat.le_succ _) h))⟩
            | hold =>
                obtain ⟨f1, e1, c1, hs1, hld1, hpr1⟩ :=
                  ihF kind slices false dst (depth + 1) declEnv coreEnv mem a res hwf hma hnr hdir hsub hev
                exact ⟨f1, e1, c1, by simpa [lowerExprWithCalls] using hs1, hld1, fun y hyd hynt =>
                  hpr1 y hyd (fun h => hynt (isExprTempGe_mono (Nat.le_succ _) h))⟩
            | neg | bitNot | not =>
                cases ha : evalDeclExprFull p sm fuel inPrev declEnv mem a with
                | none => simp [ha] at hev
                | some va =>
                    simp only [ha, Option.map_some, Option.some.injEq] at hev; subst hev
                    let aVar := "__e" ++ depthTag depth ++ "_" ++ "ua"
                    obtain ⟨fa, env1, ca, hsa, hla1, hpra⟩ :=
                      ihF kind slices inPrev aVar (depth + 1) declEnv coreEnv mem a va hwf hma hnr hdir hsub ha
                    have hcoreStep : ∀ (op0 : DeclUnOp),
                        ∃ ftot ctot,
                          evalStmt (buildLoweredCoreProg L sm p) ftot kind slices coreEnv mem
                            (.seq (lowerExprWithCalls sm inPrev aVar (depth + 1) a)
                              (.assign dst (.unop .i32 (declUnOpToCore op0) (.var aVar)))) =
                            some (envSet env1 dst (.scalar (evalUnop .i32 (declUnOpToCore op0) va).1), mem, ctot, .normal) := by
                      intro op0
                      have huE : evalExpr kind slices env1 mem (.unop .i32 (declUnOpToCore op0) (.var aVar)) =
                          some (.scalar (evalUnop .i32 (declUnOpToCore op0) va).1, 0 ||| (evalUnop .i32 (declUnOpToCore op0) va).2) := by
                        simp only [evalExpr, hla1, Option.map_some, scalarOf]
                      have hass := evalStmt_assign_eq (buildLoweredCoreProg L sm p) 0 kind slices env1 mem dst _ _ _ huE
                      exact evalStmt_seq_combine _ kind slices coreEnv env1 _ mem mem mem fa 1 ca _ _ _ .normal hsa hass
                    obtain ⟨ftot, ctot, htot⟩ := hcoreStep _
                    refine ⟨ftot, envSet env1 dst (.scalar _), ctot, ?_, envLookup_set_self _ _ _, ?_⟩
                    · simpa [lowerExprWithCalls, hpf, aVar] using htot
                    · intro y hyd hynt
                      have hynt1 : ¬ isExprTempGe (depth + 1) y := fun h => hynt (isExprTempGe_mono (Nat.le_succ _) h)
                      rw [envLookup_set_ne _ _ _ _ (beq_false_of_ne hyd.symm),
                        hpra y (fun h => hynt ⟨depth, "ua", Nat.le_refl _, h⟩) hynt1]
        | vec3Lit x y z =>
            simp only [exprNoReservedVars, exprDirectLowerable, Bool.and_eq_true] at hnr hdir
            have hmx : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads x = true := by
              rcases hmode with h | h; exact Or.inl h; simp only [exprNoMemLoads, Bool.and_eq_true] at h; exact Or.inr h.1.1
            have hmy : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads y = true := by
              rcases hmode with h | h; exact Or.inl h; simp only [exprNoMemLoads, Bool.and_eq_true] at h; exact Or.inr h.1.2
            have hmz : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads z = true := by
              rcases hmode with h | h; exact Or.inl h; simp only [exprNoMemLoads, Bool.and_eq_true] at h; exact Or.inr h.2
            cases hx : evalDeclExprFull p sm fuel inPrev declEnv mem x with
            | none => simp [hx] at hev
            | some vx =>
                cases hy : evalDeclExprFull p sm fuel inPrev declEnv mem y with
                | none => simp [hx, hy] at hev
                | some vy =>
                    cases hz : evalDeclExprFull p sm fuel inPrev declEnv mem z with
                    | none => simp [hx, hy, hz] at hev
                    | some vz =>
                        simp only [hx, hy, hz, Option.some.injEq] at hev; subst hev
                        let xVar := "__e" ++ depthTag depth ++ "_" ++ "vx"
                        let yVar := "__e" ++ depthTag depth ++ "_" ++ "vy"
                        let zVar := "__e" ++ depthTag depth ++ "_" ++ "vz"
                        obtain ⟨fx, env1, cx, hsx, hlx1, hprx⟩ :=
                          ihF kind slices inPrev xVar (depth + 1) declEnv coreEnv mem x vx hwf hmx hnr.1.1 hdir.1.1 hsub hx
                        have hsub1 : envSubUser declEnv env1 := fun u vu hu hlu => by
                          rw [hprx u (fun he => by rw [he, isReservedTemp_expr] at hu; cases hu) (not_isExprTempGe_of_user hu)]
                          exact hsub u vu hu hlu
                        obtain ⟨fy, env2, cy, hsy, hly2, hpry⟩ :=
                          ihF kind slices inPrev yVar (depth + 1) declEnv env1 mem y vy hwf hmy hnr.1.2 hdir.1.2 hsub1 hy
                        have hsub2 : envSubUser declEnv env2 := fun u vu hu hlu => by
                          rw [hpry u (fun he => by rw [he, isReservedTemp_expr] at hu; cases hu) (not_isExprTempGe_of_user hu)]
                          exact hsub1 u vu hu hlu
                        obtain ⟨fz, env3, cz, hsz, hlz3, hprz⟩ :=
                          ihF kind slices inPrev zVar (depth + 1) declEnv env2 mem z vz hwf hmz hnr.2 hdir.2 hsub2 hz
                        have hlx3 : envLookup env3 xVar = some (.scalar vx) := by
                          rw [hprz xVar (tempName_ne_of_sfx_ne "__e" depth "vx" "vz" (by decide)) (not_isExprTempGe_of_lt (Nat.lt_succ_self depth) "vx"),
                              hpry xVar (tempName_ne_of_sfx_ne "__e" depth "vx" "vy" (by decide)) (not_isExprTempGe_of_lt (Nat.lt_succ_self depth) "vx"), hlx1]
                        have hly3 : envLookup env3 yVar = some (.scalar vy) := by
                          rw [hprz yVar (tempName_ne_of_sfx_ne "__e" depth "vy" "vz" (by decide)) (not_isExprTempGe_of_lt (Nat.lt_succ_self depth) "vy"), hly2]
                        have hsumE : ∃ cs, evalExpr kind slices env3 mem
                            (.binop .i32 .add (.binop .i32 .add (.var xVar) (.var yVar)) (.var zVar)) =
                            some (.scalar (evalBinop .i32 .add (evalBinop .i32 .add vx vy).1 vz).1, cs) :=
                          ⟨_, by simp only [evalExpr, hlx3, hly3, hlz3, Option.map_some, scalarOf]; rfl⟩
                        obtain ⟨cs, hcs⟩ := hsumE
                        have hass := evalStmt_assign_eq (buildLoweredCoreProg L sm p) 0 kind slices env3 mem dst _ _ cs hcs
                        obtain ⟨f34, c34, h34⟩ := evalStmt_seq_combine _ kind slices env2 env3 _ mem mem mem fz 1 cz cs _ _ .normal hsz hass
                        obtain ⟨f234, c234, h234⟩ := evalStmt_seq_combine _ kind slices env1 env2 _ mem mem mem fy f34 cy c34 _ _ .normal hsy h34
                        obtain ⟨f1234, c1234, h1234⟩ := evalStmt_seq_combine _ kind slices coreEnv env1 _ mem mem mem fx f234 cx c234 _ _ .normal hsx h234
                        refine ⟨f1234, envSet env3 dst (.scalar _), c1234, ?_, envLookup_set_self _ _ _, ?_⟩
                        · simpa [lowerExprWithCalls, hpf, xVar, yVar, zVar] using h1234
                        · intro yv hyd hynt
                          have hynt1 : ¬ isExprTempGe (depth + 1) yv := fun h => hynt (isExprTempGe_mono (Nat.le_succ _) h)
                          rw [envLookup_set_ne _ _ _ _ (beq_false_of_ne hyd.symm),
                            hprz yv (fun h => hynt ⟨depth, "vz", Nat.le_refl _, h⟩) hynt1,
                            hpry yv (fun h => hynt ⟨depth, "vy", Nat.le_refl _, h⟩) hynt1,
                            hprx yv (fun h => hynt ⟨depth, "vx", Nat.le_refl _, h⟩) hynt1]
        | call fn args =>
            by_cases habs : fn = "abs"
            · subst habs
              cases args with
              | cons a tl =>
                  cases tl with
                  | nil =>
                      simp only [exprNoReservedVars, exprListNoReservedVars, Bool.and_true] at hnr
                      simp only [exprDirectLowerable, beq_self_eq_true, ↓reduceIte, List.length_cons, List.length_nil,
                        exprListDirectLowerable, Bool.and_true, Bool.true_and] at hdir
                      have hma : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads a = true := by
                        rcases hmode with h | h; exact Or.inl h
                        simp only [exprNoMemLoads, exprListNoMemLoads, Bool.and_eq_true, Bool.and_true] at h
                        exact Or.inr h.2
                      cases ha : evalDeclExprFull p sm fuel inPrev declEnv mem a with
                      | none => simp [ha] at hev
                      | some va =>
                          simp only [show ("abs" == "sheaf_h1") = false by decide, beq_self_eq_true,
                            Bool.false_eq_true, ↓reduceIte, ha, Option.map_some, Option.some.injEq] at hev
                          subst hev
                          let aVar := "__e" ++ depthTag depth ++ "_" ++ "abs"
                          obtain ⟨fa, env1, ca, hsa, hla1, hpra⟩ :=
                            ihF kind slices inPrev aVar (depth + 1) declEnv coreEnv mem a va hwf hma hnr hdir hsub ha
                          obtain ⟨c2, hab⟩ := evalStmt_abs_helper (buildLoweredCoreProg L sm p) kind slices env1 mem aVar dst va hla1
                          obtain ⟨ftot, ctot, htot⟩ := evalStmt_seq_combine _ kind slices coreEnv env1 _ mem mem mem fa 2 ca c2 _ _ .normal hsa hab
                          refine ⟨ftot, envSet env1 dst (.scalar (declAbsI32 va)), ctot, ?_, envLookup_set_self _ _ _, ?_⟩
                          · simpa [lowerExprWithCalls, show ("abs" == "sheaf_h1") = false by decide, aVar] using htot
                          · intro y hyd hynt
                            have hynt1 : ¬ isExprTempGe (depth + 1) y := fun h => hynt (isExprTempGe_mono (Nat.le_succ _) h)
                            rw [envLookup_set_ne _ _ _ _ (beq_false_of_ne hyd.symm),
                              hpra y (fun h => hynt ⟨depth, "abs", Nat.le_refl _, h⟩) hynt1]
                  | cons _ _ => simp [exprDirectLowerable] at hdir
              | nil => simp [exprDirectLowerable] at hdir
            · by_cases hmin : fn = "min"
              · subst hmin
                cases args with
                | cons a tl =>
                    cases tl with
                    | cons b tl2 =>
                        cases tl2 with
                        | nil =>
                            simp only [exprNoReservedVars, exprListNoReservedVars, Bool.and_true, Bool.and_eq_true] at hnr
                            simp only [exprDirectLowerable, show ("min" == "abs") = false by decide,
                              show ("min" == "min" || "min" == "max") = true by decide, Bool.false_eq_true, ↓reduceIte,
                              List.length_cons, List.length_nil, exprListDirectLowerable, Bool.and_true, Bool.and_eq_true] at hdir
                            have hdirA := hdir.2.1
                            have hdirB := hdir.2.2
                            have hma : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads a = true := by
                              rcases hmode with h | h; exact Or.inl h
                              simp only [exprNoMemLoads, exprListNoMemLoads, Bool.and_eq_true, Bool.and_true] at h
                              exact Or.inr h.2.1
                            have hmb : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads b = true := by
                              rcases hmode with h | h; exact Or.inl h
                              simp only [exprNoMemLoads, exprListNoMemLoads, Bool.and_eq_true, Bool.and_true] at h
                              exact Or.inr h.2.2
                            cases ha : evalDeclExprFull p sm fuel inPrev declEnv mem a with
                            | none => simp [ha] at hev
                            | some va =>
                                cases hb : evalDeclExprFull p sm fuel inPrev declEnv mem b with
                                | none => simp [ha, hb] at hev
                                | some vb =>
                                    simp only [show ("min" == "sheaf_h1") = false by decide,
                                      show ("min" == "abs") = false by decide, beq_self_eq_true,
                                      Bool.false_eq_true, ↓reduceIte, ha, hb, Option.some.injEq] at hev
                                    subst hev
                                    let aVar := "__e" ++ depthTag depth ++ "_" ++ "mna"
                                    let bVar := "__e" ++ depthTag depth ++ "_" ++ "mnb"
                                    obtain ⟨fa, env1, ca, hsa, hla1, hpra⟩ :=
                                      ihF kind slices inPrev aVar (depth + 1) declEnv coreEnv mem a va hwf hma hnr.1 hdirA hsub ha
                                    have hsub1 : envSubUser declEnv env1 := fun u vu hu hlu => by
                                      rw [hpra u (fun he => by rw [he, isReservedTemp_expr] at hu; cases hu) (not_isExprTempGe_of_user hu)]
                                      exact hsub u vu hu hlu
                                    obtain ⟨fb, env2, cb, hsb, hlb2, hprb⟩ :=
                                      ihF kind slices inPrev bVar (depth + 1) declEnv env1 mem b vb hwf hmb hnr.2 hdirB hsub1 hb
                                    have hla2 : envLookup env2 aVar = some (.scalar va) := by
                                      rw [hprb aVar (tempName_ne_of_sfx_ne "__e" depth "mna" "mnb" (by decide))
                                          (not_isExprTempGe_of_lt (Nat.lt_succ_self depth) "mna"), hla1]
                                    obtain ⟨cm, hmn⟩ := evalStmt_minmax_helper (buildLoweredCoreProg L sm p) kind slices env2 mem aVar bVar dst va vb false hla2 hlb2
                                    obtain ⟨f23, c23, h23⟩ := evalStmt_seq_combine _ kind slices env1 env2 _ mem mem mem fb 2 cb cm _ _ .normal hsb hmn
                                    obtain ⟨f123, c123, h123⟩ := evalStmt_seq_combine _ kind slices coreEnv env1 _ mem mem mem fa f23 ca c23 _ _ .normal hsa h23
                                    refine ⟨f123, envSet env2 dst (.scalar (declMinI32 va vb)), c123, ?_, envLookup_set_self _ _ _, ?_⟩
                                    · have hlowEq : lowerExprWithCalls sm inPrev dst depth (.call "min" [a, b]) =
                                          .seq (lowerExprWithCalls sm inPrev aVar (depth + 1) a)
                                            (.seq (lowerExprWithCalls sm inPrev bVar (depth + 1) b)
                                              (.ifStmt (.binop .i32 .lt (.var aVar) (.var bVar))
                                                (.assign dst (.var aVar)) (.assign dst (.var bVar)))) := by
                                        conv => lhs; unfold lowerExprWithCalls
                                        simp only [show ("min" == "sheaf_h1") = false by decide,
                                          show ("min" == "abs") = false by decide, beq_self_eq_true,
                                          Bool.false_eq_true, ↓reduceIte, aVar, bVar]
                                      rw [hlowEq]; exact h123
                                    · intro y hyd hynt
                                      have hynt1 : ¬ isExprTempGe (depth + 1) y := fun h => hynt (isExprTempGe_mono (Nat.le_succ _) h)
                                      rw [envLookup_set_ne _ _ _ _ (beq_false_of_ne hyd.symm),
                                        hprb y (fun h => hynt ⟨depth, "mnb", Nat.le_refl _, h⟩) hynt1,
                                        hpra y (fun h => hynt ⟨depth, "mna", Nat.le_refl _, h⟩) hynt1]
                        | cons _ _ => simp [exprDirectLowerable] at hdir
                    | nil => simp [exprDirectLowerable] at hdir
                | nil => simp [exprDirectLowerable] at hdir
              · by_cases hmax : fn = "max"
                · subst hmax
                  cases args with
                  | cons a tl =>
                      cases tl with
                      | cons b tl2 =>
                          cases tl2 with
                          | nil =>
                              simp only [exprNoReservedVars, exprListNoReservedVars, Bool.and_true, Bool.and_eq_true] at hnr
                              simp only [exprDirectLowerable, show ("max" == "abs") = false by decide,
                                show ("max" == "min" || "max" == "max") = true by decide, Bool.false_eq_true, ↓reduceIte,
                                List.length_cons, List.length_nil, exprListDirectLowerable, Bool.and_true, Bool.and_eq_true] at hdir
                              have hdirA := hdir.2.1
                              have hdirB := hdir.2.2
                              have hma : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads a = true := by
                                rcases hmode with h | h; exact Or.inl h
                                simp only [exprNoMemLoads, exprListNoMemLoads, Bool.and_eq_true, Bool.and_true] at h
                                exact Or.inr h.2.1
                              have hmb : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads b = true := by
                                rcases hmode with h | h; exact Or.inl h
                                simp only [exprNoMemLoads, exprListNoMemLoads, Bool.and_eq_true, Bool.and_true] at h
                                exact Or.inr h.2.2
                              cases ha : evalDeclExprFull p sm fuel inPrev declEnv mem a with
                              | none => simp [ha] at hev
                              | some va =>
                                  cases hb : evalDeclExprFull p sm fuel inPrev declEnv mem b with
                                  | none => simp [ha, hb] at hev
                                  | some vb =>
                                      simp only [show ("max" == "sheaf_h1") = false by decide,
                                        show ("max" == "abs") = false by decide,
                                        show ("max" == "min") = false by decide, beq_self_eq_true,
                                        Bool.false_eq_true, ↓reduceIte, ha, hb, Option.some.injEq] at hev
                                      subst hev
                                      let aVar := "__e" ++ depthTag depth ++ "_" ++ "mxa"
                                      let bVar := "__e" ++ depthTag depth ++ "_" ++ "mxb"
                                      obtain ⟨fa, env1, ca, hsa, hla1, hpra⟩ :=
                                        ihF kind slices inPrev aVar (depth + 1) declEnv coreEnv mem a va hwf hma hnr.1 hdirA hsub ha
                                      have hsub1 : envSubUser declEnv env1 := fun u vu hu hlu => by
                                        rw [hpra u (fun he => by rw [he, isReservedTemp_expr] at hu; cases hu) (not_isExprTempGe_of_user hu)]
                                        exact hsub u vu hu hlu
                                      obtain ⟨fb, env2, cb, hsb, hlb2, hprb⟩ :=
                                        ihF kind slices inPrev bVar (depth + 1) declEnv env1 mem b vb hwf hmb hnr.2 hdirB hsub1 hb
                                      have hla2 : envLookup env2 aVar = some (.scalar va) := by
                                        rw [hprb aVar (tempName_ne_of_sfx_ne "__e" depth "mxa" "mxb" (by decide))
                                            (not_isExprTempGe_of_lt (Nat.lt_succ_self depth) "mxa"), hla1]
                                      obtain ⟨cm, hmx⟩ := evalStmt_minmax_helper (buildLoweredCoreProg L sm p) kind slices env2 mem aVar bVar dst va vb true hla2 hlb2
                                      obtain ⟨f23, c23, h23⟩ := evalStmt_seq_combine _ kind slices env1 env2 _ mem mem mem fb 2 cb cm _ _ .normal hsb hmx
                                      obtain ⟨f123, c123, h123⟩ := evalStmt_seq_combine _ kind slices coreEnv env1 _ mem mem mem fa f23 ca c23 _ _ .normal hsa h23
                                      refine ⟨f123, envSet env2 dst (.scalar (declMaxI32 va vb)), c123, ?_, envLookup_set_self _ _ _, ?_⟩
                                      · have hlowEq : lowerExprWithCalls sm inPrev dst depth (.call "max" [a, b]) =
                                            .seq (lowerExprWithCalls sm inPrev aVar (depth + 1) a)
                                              (.seq (lowerExprWithCalls sm inPrev bVar (depth + 1) b)
                                                (.ifStmt (.binop .i32 .gt (.var aVar) (.var bVar))
                                                  (.assign dst (.var aVar)) (.assign dst (.var bVar)))) := by
                                          conv => lhs; unfold lowerExprWithCalls
                                          simp only [show ("max" == "sheaf_h1") = false by decide,
                                            show ("max" == "abs") = false by decide,
                                            show ("max" == "min") = false by decide, beq_self_eq_true,
                                            Bool.false_eq_true, ↓reduceIte, aVar, bVar]
                                        rw [hlowEq]; exact h123
                                      · intro y hyd hynt
                                        have hynt1 : ¬ isExprTempGe (depth + 1) y := fun h => hynt (isExprTempGe_mono (Nat.le_succ _) h)
                                        rw [envLookup_set_ne _ _ _ _ (beq_false_of_ne hyd.symm),
                                          hprb y (fun h => hynt ⟨depth, "mxb", Nat.le_refl _, h⟩) hynt1,
                                          hpra y (fun h => hynt ⟨depth, "mxa", Nat.le_refl _, h⟩) hynt1]
                          | cons _ _ => simp [exprDirectLowerable] at hdir
                      | nil => simp [exprDirectLowerable] at hdir
                  | nil => simp [exprDirectLowerable] at hdir
                · by_cases hsh1 : fn = "sheaf_h1"
                  · subst hsh1; simp [exprDirectLowerable] at hdir
                  · have hfn1 : (fn == "sheaf_h1") = false := beq_false_of_ne hsh1
                    have hfn2 : (fn == "abs") = false := beq_false_of_ne habs
                    have hfn3 : (fn == "min") = false := beq_false_of_ne hmin
                    have hfn4 : (fn == "max") = false := beq_false_of_ne hmax
                    simp only [exprDirectLowerable, hfn2, hfn3, hfn4, hfn1, Bool.or_self,
                      Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true] at hdir
                    simp only [exprNoReservedVars] at hnr
                    have hmArgs : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprListNoMemLoads args = true := by
                      rcases hmode with h | h; exact Or.inl h
                      simp only [exprNoMemLoads, Bool.and_eq_true] at h; exact Or.inr h.2
                    have hEvalArgs : ∀ (k : Nat) (as : List DeclExpr) (env0 : Env) (vals : List (BitVec 128)),
                        exprListNoReservedVars as = true →
                        exprListDirectLowerable sm as = true →
                        ((kind = .step ∧ slices = stepSlicesOf L) ∨ exprListNoMemLoads as = true) →
                        envSubUser declEnv env0 →
                        evalDeclExprListAux (evalDeclExprFull p sm fuel inPrev declEnv mem) as = some vals →
                        ∃ fA envA cA,
                          evalStmt (buildLoweredCoreProg L sm p) fA kind slices env0 mem
                            (lowerCallArgList sm inPrev depth k as).1 = some (envA, mem, cA, .normal) ∧
                          (∃ cL, evalExprList kind slices envA mem
                            (coreExprListOf (lowerCallArgList sm inPrev depth k as).2) =
                            some (vals.map Val.scalar, cL)) ∧
                          (∀ y, (∀ j, k ≤ j → y ≠ "__e" ++ depthTag depth ++ "_" ++ "a" ++ depthTag j) →
                            ¬ isExprTempGe (depth + 1) y → envLookup envA y = envLookup env0 y) := by
                      intro k as
                      induction as generalizing k with
                      | nil =>
                          intro env0 vals _ _ _ _ hvals
                          simp only [evalDeclExprListAux, Option.some.injEq] at hvals; subst hvals
                          refine ⟨1, env0, 0, by simp [lowerCallArgList, evalStmt],
                            ⟨0, by simp [lowerCallArgList, coreExprListOf, evalExprList]⟩,
                            fun _ _ _ => rfl⟩
                      | cons a rest iha =>
                          intro env0 vals hnrL hdirL hmL hsubL hvals
                          simp only [exprListNoReservedVars, exprListDirectLowerable, Bool.and_eq_true] at hnrL hdirL
                          have hmA0 : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprNoMemLoads a = true := by
                            rcases hmL with h | h; exact Or.inl h
                            simp only [exprListNoMemLoads, Bool.and_eq_true] at h; exact Or.inr h.1
                          have hmRest : (kind = .step ∧ slices = stepSlicesOf L) ∨ exprListNoMemLoads rest = true := by
                            rcases hmL with h | h; exact Or.inl h
                            simp only [exprListNoMemLoads, Bool.and_eq_true] at h; exact Or.inr h.2
                          simp only [evalDeclExprListAux] at hvals
                          cases ha : evalDeclExprFull p sm fuel inPrev declEnv mem a with
                          | none => simp [ha] at hvals
                          | some va =>
                              cases hr : evalDeclExprListAux (evalDeclExprFull p sm fuel inPrev declEnv mem) rest with
                              | none => simp [ha, hr] at hvals
                              | some vs =>
                                  simp only [ha, hr, Option.some.injEq] at hvals; subst hvals
                                  let tVar := "__e" ++ depthTag depth ++ "_" ++ "a" ++ depthTag k
                                  obtain ⟨f1, env1, c1, hs1, hlt1, hpr1⟩ :=
                                    ihF kind slices inPrev tVar (depth + 1) declEnv env0 mem a va hwf
                                      hmA0 hnrL.1 hdirL.1 hsubL ha
                                  have hsub1 : envSubUser declEnv env1 := fun u vu hu hlu => by
                                    have htRes : isReservedTemp tVar = true := by
                                      have hEq : tVar = "__e" ++ depthTag depth ++ "_" ++ ("a" ++ depthTag k) := by
                                        simp only [tVar, String.append_assoc]
                                      rw [hEq]; exact isReservedTemp_expr depth ("a" ++ depthTag k)
                                    rw [hpr1 u (fun he => by rw [he, htRes] at hu; cases hu) (not_isExprTempGe_of_user hu)]
                                    exact hsubL u vu hu hlu
                                  obtain ⟨f2, env2, c2, hs2, ⟨cL, hL2⟩, hpr2⟩ :=
                                    iha (k + 1) env1 vs hnrL.2 hdirL.2 hmRest hsub1 hr
                                  have hlt2 : envLookup env2 tVar = some (.scalar va) := by
                                    have hneJ : ∀ j, k + 1 ≤ j → tVar ≠ "__e" ++ depthTag depth ++ "_" ++ "a" ++ depthTag j := by
                                      intro j hj heq
                                      have h1 : ("__e" ++ depthTag depth ++ "_" ++ ("a" ++ depthTag k)) =
                                                ("__e" ++ depthTag depth ++ "_" ++ ("a" ++ depthTag j)) := by
                                        simpa only [tVar, String.append_assoc] using heq
                                      have hneS : ("a" ++ depthTag k) ≠ ("a" ++ depthTag j) := by
                                        intro hs
                                        have hlen := congrArg (fun s => s.toList.length) hs
                                        simp [String.toList_append, depthTag, String.toList_ofList] at hlen
                                        omega
                                      exact tempName_ne_of_sfx_ne "__e" depth ("a" ++ depthTag k) ("a" ++ depthTag j) hneS h1
                                    have hnt : ¬ isExprTempGe (depth + 1) tVar := by
                                      have hEq : tVar = "__e" ++ depthTag depth ++ "_" ++ ("a" ++ depthTag k) := by
                                        simp only [tVar, String.append_assoc]
                                      rw [hEq]; exact not_isExprTempGe_of_lt (Nat.lt_succ_self depth) ("a" ++ depthTag k)
                                    rw [hpr2 tVar hneJ hnt, hlt1]
                                  obtain ⟨f12, c12, hs12⟩ := evalStmt_seq_combine _ kind slices env0 env1 env2 mem mem mem f1 f2 c1 c2 _ _ .normal hs1 hs2
                                  refine ⟨f12, env2, c12, ?_, ⟨0 ||| cL, ?_⟩, ?_⟩
                                  · simpa [lowerCallArgList, tVar] using hs12
                                  · dsimp only [tVar] at hlt2
                                    simp only [lowerCallArgList, coreExprListOf, evalExprList, evalExpr, hlt2, Option.map_some, hL2, List.map_cons]
                                  · intro y hneJ hynt
                                    rw [hpr2 y (fun j hj => hneJ j (by omega)) hynt,
                                        hpr1 y (hneJ k (Nat.le_refl _)) hynt]
                    simp only [hfn1, hfn2, hfn3, hfn4, Bool.false_eq_true, ↓reduceIte] at hev
                    cases hsd : lookupDeclShape p fn with
                    | some sd =>
                        have hsmSh : (sm.lookupShape fn).isSome = true := hshapeSlotSync fn sd hsd
                        cases args with
                        | nil => simp [hsd] at hev
                        | cons a0 tl =>
                            cases tl with
                            | cons _ _ => simp [hsd] at hev
                            | nil =>
                                simp only [hsd] at hev
                                cases ha0 : evalDeclExprFull p sm fuel inPrev declEnv mem a0 with
                                | none => simp [ha0] at hev
                                | some va =>
                                    simp only [ha0] at hev
                                    have hvals : evalDeclExprListAux (evalDeclExprFull p sm fuel inPrev declEnv mem) [a0] = some [va] := by
                                      simp [evalDeclExprListAux, ha0]
                                    obtain ⟨fA, envA, cA, hsA, ⟨cL, hLA⟩, hprA⟩ :=
                                      hEvalArgs 0 [a0] coreEnv [va] hnr hdir.2 hmArgs hsub hvals
                                    have hsdNm : sd.name = fn := evalDeclShape_lookup_name p fn sd hsd
                                    have hmemFn : (lowerShape L sd).1 ∈ (buildLoweredCoreProg L sm p).fns := by
                                      apply mem_buildLoweredCoreProg_shape L sm p sd; rw [hsdNm]; exact hsd
                                    have hluFn : lookupFn (buildLoweredCoreProg L sm p) ("shape_" ++ fn) = some (lowerShape L sd).1 := by
                                      have hnm : (lowerShape L sd).1.name = "shape_" ++ fn := by simp [lowerShape, hsdNm]
                                      rw [← hnm]; exact lookupFn_of_mem_nodup _ _ hnd hmemFn
                                    have hit : WorldItem.shapeDecl sd ∈ p.items := shapeDecl_in_items_of_lookup p fn sd hsd
                                    have hnrSd : !isReservedTemp sd.name && !isReservedTemp sd.paramName && !isReservedTemp sd.evalArg &&
                                        sd.lets.all (fun pr => !isReservedTemp pr.1 && shapeExprNoReservedVars pr.2) &&
                                        shapeExprNoReservedVars sd.body = true := by
                                      unfold noReservedTempNames at hnoRes
                                      simp only [Bool.and_eq_true, List.all_eq_true] at hnoRes
                                      exact hnoRes.2 (.shapeDecl sd) hit
                                    simp only [Bool.and_eq_true, Bool.not_eq_true'] at hnrSd
                                    have hnoSh : sd.lets.all (fun pr => pr.1 != sd.paramName) = true :=
                                      List.all_eq_true.mp hshapesNoShadow (.shapeDecl sd) hit
                                    obtain ⟨fCal, envCal, cCal, hsCal⟩ :=
                                      lowerShape_sound L (buildLoweredCoreProg L sm p) (lowerShape L sd).1.kind
                                        ((lowerShape L sd).1.slices ++ slices) mem sd va res
                                        hnrSd.1.1.1.2 hnrSd.1.1.2 hnrSd.1.2 hnoSh hnrSd.2 hev
                                    have hcallS : evalStmt (buildLoweredCoreProg L sm p) (fCal + 1) kind slices envA mem
                                        (.callStmt ("shape_" ++ fn) (coreExprListOf (lowerCallArgList sm inPrev depth 0 [a0]).2) dst) =
                                        some (envSet envA dst (.scalar res), mem, cL ||| cCal, .normal) := by
                                      simp only [evalStmt, hluFn, hLA, List.map_cons, List.map_nil]
                                      rw [hsCal]
                                    obtain ⟨ftot, ctot, htot⟩ := evalStmt_seq_combine _ kind slices coreEnv envA _ mem mem mem
                                      fA (fCal + 1) cA (cL ||| cCal) _ _ .normal hsA hcallS
                                    refine ⟨ftot, envSet envA dst (.scalar res), ctot, ?_, envLookup_set_self _ _ _, ?_⟩
                                    · have hlowEq : lowerExprWithCalls sm inPrev dst depth (.call fn [a0]) =
                                          .seq (lowerCallArgList sm inPrev depth 0 [a0]).1
                                            (.callStmt ("shape_" ++ fn) (coreExprListOf (lowerCallArgList sm inPrev depth 0 [a0]).2) dst) := by
                                        conv => lhs; unfold lowerExprWithCalls
                                        simp only [hfn1, hfn2, hfn3, hfn4, hsmSh, Bool.false_eq_true, ↓reduceIte]
                                      rw [hlowEq]; exact htot
                                    · intro y hyd hynt
                                      have hynt1 : ¬ isExprTempGe (depth + 1) y := fun h => hynt (isExprTempGe_mono (Nat.le_succ _) h)
                                      rw [envLookup_set_ne _ _ _ _ (beq_false_of_ne hyd.symm)]
                                      exact hprA y (fun j _ h => hynt ⟨depth, "a" ++ depthTag j, Nat.le_refl _,
                                        by rw [h]; simp only [String.append_assoc]⟩) hynt1
                    | none =>
                        simp only [hsd] at hev
                        cases hst : lookupDeclStep p fn with
                        | none => simp [hst] at hev
                        | some st =>
                            simp only [hst] at hev
                            have hsmShNone : (sm.lookupShape fn).isNone = true := hstepSlotSync fn st hst
                            have hsmShFalse : (sm.lookupShape fn).isSome = false := by
                              cases h : sm.lookupShape fn <;> simp [h] at hsmShNone ⊢
                            by_cases hlen : args.length = st.params.length
                            · have hneF : (args.length != st.params.length) = false := by rw [hlen]; simp
                              simp only [hneF, Bool.false_eq_true, ↓reduceIte] at hev
                              cases hvals : evalDeclExprListAux (evalDeclExprFull p sm fuel inPrev declEnv mem) args with
                              | none => simp [hvals] at hev
                              | some vals =>
                                  simp only [hvals] at hev
                                  have hvalsLen : vals.length = args.length := by
                                    have hL : ∀ (l : List DeclExpr) (vs : List (BitVec 128)),
                                        evalDeclExprListAux (evalDeclExprFull p sm fuel inPrev declEnv mem) l = some vs →
                                        vs.length = l.length := by
                                      intro l; induction l with
                                      | nil => intro vs h; simp [evalDeclExprListAux] at h; subst h; rfl
                                      | cons a tl ihl =>
                                          intro vs h; simp only [evalDeclExprListAux] at h
                                          cases ha : evalDeclExprFull p sm fuel inPrev declEnv mem a with
                                          | none => simp [ha] at h
                                          | some va =>
                                              cases hr : evalDeclExprListAux (evalDeclExprFull p sm fuel inPrev declEnv mem) tl with
                                              | none => simp [ha, hr] at h
                                              | some vr =>
                                                  simp only [ha, hr, Option.some.injEq] at h; subst h
                                                  simp [ihl vr hr]
                                    exact hL args vals hvals
                                  obtain ⟨fA, envA, cA, hsA, ⟨cL, hLA⟩, hprA⟩ :=
                                    hEvalArgs 0 args coreEnv vals hnr hdir.2 hmArgs hsub hvals
                                  have hstNm : st.name = fn := evalDeclStep_lookup_name p fn st hst
                                  have hmemFn : lowerStep L sm st ∈ (buildLoweredCoreProg L sm p).fns := by
                                    apply mem_buildLoweredCoreProg_step L sm p st; rw [hstNm]; exact hst
                                  have hluFn : lookupFn (buildLoweredCoreProg L sm p) ("step_" ++ fn) = some (lowerStep L sm st) := by
                                    have hnm : (lowerStep L sm st).name = "step_" ++ fn := by simp [lowerStep, hstNm]
                                    rw [← hnm]; exact lookupFn_of_mem_nodup _ _ hnd hmemFn
                                  have hit : WorldItem.stepDecl st ∈ p.items := stepDecl_in_items_of_lookup p fn st hst
                                  have hnrSt : !isReservedTemp st.name && st.params.all (fun pr => !isReservedTemp pr.1) &&
                                      exprNoReservedVars st.body = true := by
                                    unfold noReservedTempNames at hnoRes
                                    simp only [Bool.and_eq_true, List.all_eq_true] at hnoRes
                                    exact hnoRes.2 (.stepDecl st) hit
                                  simp only [Bool.and_eq_true] at hnrSt
                                  have hstProp := List.all_eq_true.mp hstepsOk (.stepDecl st) hit
                                  simp only [Bool.and_eq_true] at hstProp
                                  let callDeclEnv := (st.params.zip vals).map (fun pr => (pr.1.1, Val.scalar pr.2))
                                  let callCoreEnv := envInit (lowerStep L sm st) (vals.map Val.scalar)
                                  have hsubCall : envSubUser callDeclEnv callCoreEnv := by
                                    intro x vx _ hluX
                                    have hparamsEq : (lowerStep L sm st).params.map Prod.fst = st.params.map Prod.fst := by
                                      simp [lowerStep, List.map_map, Function.comp_def]
                                    have hndP : listNoDup ((lowerStep L sm st).params.map Prod.fst) = true := by
                                      rw [hparamsEq]; exact hstProp.1.1
                                    have hlenP : (lowerStep L sm st).params.length = (vals.map Val.scalar).length := by
                                      simp [lowerStep]; omega
                                    have hzip : ((lowerStep L sm st).params.zip (vals.map Val.scalar)).map (fun pr => (pr.1.1, pr.2)) =
                                        callDeclEnv := by
                                      simp only [lowerStep, callDeclEnv]
                                      have hzg : ∀ (ps : List (String × DeclTy)) (vs : List (BitVec 128)),
                                          ((ps.map (fun pr => (pr.1, Ty.i32))).zip (vs.map Val.scalar)).map (fun pr => (pr.1.1, pr.2)) =
                                          (ps.zip vs).map (fun pr => (pr.1.1, Val.scalar pr.2)) := by
                                        intro ps; induction ps with
                                        | nil => intro _; rfl
                                        | cons p0 pt ihp => intro vs; cases vs with | nil => rfl | cons v0 vt => simp [ihp vt]
                                      exact hzg st.params vals
                                    unfold callCoreEnv envInit
                                    exact envLookup_envInit_of_params _ _ _ x vx hndP hlenP (by rw [hzip]; exact hluX)
                                  obtain ⟨fb, envB, cb, hsb, hlret, _⟩ :=
                                    ihF (lowerStep L sm st).kind ((lowerStep L sm st).slices ++ slices) false "__ret" 0
                                      callDeclEnv callCoreEnv mem st.body res hwf (Or.inr hstProp.1.2)
                                      hnrSt.2 hstProp.2 hsubCall hev
                                  have hretS := evalStmt_return_eq (buildLoweredCoreProg L sm p) 0
                                    (lowerStep L sm st).kind ((lowerStep L sm st).slices ++ slices)
                                    envB mem (.var "__ret") (.scalar res) 0 (by simp [evalExpr, hlret])
                                  obtain ⟨fCal, cCal, hsCal⟩ := evalStmt_seq_combine _ (lowerStep L sm st).kind
                                    ((lowerStep L sm st).slices ++ slices) callCoreEnv envB envB mem mem mem fb 1 cb 0
                                    _ _ (.returnF (.scalar res)) hsb hretS
                                  have hcallS : evalStmt (buildLoweredCoreProg L sm p) (fCal + 1) kind slices envA mem
                                      (.callStmt ("step_" ++ fn) (coreExprListOf (lowerCallArgList sm inPrev depth 0 args).2) dst) =
                                      some (envSet envA dst (.scalar res), mem, cL ||| cCal, .normal) := by
                                    simp only [evalStmt, hluFn, hLA]
                                    have hbodyEq : (lowerStep L sm st).body =
                                        .seq (lowerExprWithCalls sm false "__ret" 0 st.body) (.returnStmt (.var "__ret")) := rfl
                                    dsimp only [callCoreEnv] at hsCal
                                    rw [hbodyEq, hsCal]
                                  obtain ⟨ftot, ctot, htot⟩ := evalStmt_seq_combine _ kind slices coreEnv envA _ mem mem mem
                                    fA (fCal + 1) cA (cL ||| cCal) _ _ .normal hsA hcallS
                                  refine ⟨ftot, envSet envA dst (.scalar res), ctot, ?_, envLookup_set_self _ _ _, ?_⟩
                                  · have hlowEq : lowerExprWithCalls sm inPrev dst depth (.call fn args) =
                                        .seq (lowerCallArgList sm inPrev depth 0 args).1
                                          (.callStmt ("step_" ++ fn) (coreExprListOf (lowerCallArgList sm inPrev depth 0 args).2) dst) := by
                                      conv => lhs; unfold lowerExprWithCalls
                                      simp only [hfn1, hfn2, hfn3, hfn4, hsmShFalse, Bool.false_eq_true, ↓reduceIte]
                                    rw [hlowEq]; exact htot
                                  · intro y hyd hynt
                                    have hynt1 : ¬ isExprTempGe (depth + 1) y := fun h => hynt (isExprTempGe_mono (Nat.le_succ _) h)
                                    rw [envLookup_set_ne _ _ _ _ (beq_false_of_ne hyd.symm)]
                                    exact hprA y (fun j _ h => hynt ⟨depth, "a" ++ depthTag j, Nat.le_refl _,
                                      by rw [h]; simp only [String.append_assoc]⟩) hynt1
                            · have hneT : (args.length != st.params.length) = true := bne_iff_ne.mpr hlen
                              simp [hneT] at hev

/-! ## 4D. `lowerDynStmt_sound`, `evalDeclWorldItems_sound`, & `declLower_preserves_semantics` -/

private theorem envLookup_set_ne_symm (env : Env) (x y : String) (v : Val) (hne : y ≠ x) :
    envLookup (envSet env x v) y = envLookup env y :=
  envLookup_set_ne env x y v (beq_false_of_ne hne.symm)

private theorem evalDeclExprFull_eq_pure (p : DeclProg) (sm : DeclSlotMap) (exprFuel : Nat)
    (inPrev : Bool) (vars : Env) (mem : Mem) (e : DeclExpr) (v : BitVec 128)
    (hp : declExprIsPureCore sm e = true)
    (hev : evalDeclExprFull p sm exprFuel inPrev vars mem e = some v) :
    evalDeclExpr sm vars mem inPrev e = some v := by
  cases exprFuel with
  | zero => simp [evalDeclExprFull] at hev
  | succ _ => simpa [evalDeclExprFull, hp] using hev

mutual
def dynStmtAssignsVar (target : String) : DynStmt → Bool
  | .letS x _ => x == target
  | .shear (.varT v) _ _ => v == target
  | .shear _ _ _ => false
  | .flux _ _ _ _ => false
  | .forEach v _ body => v == target || dynStmtsAssignsVar target body
  | .forEdge u v _ body => u == target || v == target || dynStmtsAssignsVar target body
  | .spawn _ _ => false
  | .retire _ _ => false
  | .pushChan _ _ => false
  | .popChan b _ => b == target

def dynStmtsAssignsVar (target : String) : List DynStmt → Bool
  | [] => false
  | s :: rest => dynStmtAssignsVar target s || dynStmtsAssignsVar target rest
end

mutual
def dynStmtDirectLowerable (sm : DeclSlotMap) : DynStmt → Bool
  | .letS _ e => exprDirectLowerable sm e
  | .shear _ _ rhs => exprDirectLowerable sm rhs
  | .flux _ _ _ q => exprDirectLowerable sm q
  | .forEach v dom body =>
      (sm.domainCard dom).any (fun c => decide (c < 2147483648)) &&
      !dynStmtsAssignsVar v body &&
      dynStmtsDirectLowerable sm body
  | .forEdge u v dom body =>
      (sm.neighborBaseOf dom).any (fun pr =>
        (sm.domainCard pr.1).any (fun c => decide (c < 2147483648))) &&
      u != v &&
      !dynStmtsAssignsVar u body &&
      dynStmtsDirectLowerable sm body
  | .spawn _ init => exprDirectLowerable sm init
  | .retire _ _ => true
  | .pushChan _ v => exprDirectLowerable sm v
  | .popChan _ _ => true

def dynStmtsDirectLowerable (sm : DeclSlotMap) : List DynStmt → Bool
  | [] => true
  | s :: rest => dynStmtDirectLowerable sm s && dynStmtsDirectLowerable sm rest
end

/-- Decidable check that a `DeclProg` lies in the direct-lowering fragment proved equivalent
    by `declLower_preserves_semantics` (including `SimWorld`, calls to `shape`/`step`, `if`,
    `match`, `shear +=`/`^=`, `flux`, `prev` snapshotting, `pool`, `channel`, and `when` clocks). -/
def progDirectLowerable (sm : DeclSlotMap) (p : DeclProg) : Bool :=
  decide (sm.usedStateBytes / 4 < 2147483648) &&
  p.items.all (fun it =>
    match it with
    | .shapeDecl d =>
        (sm.lookupShape d.name).isSome &&
        d.lets.all (fun pr => pr.1 != d.paramName)
    | .stepDecl d =>
        (sm.lookupShape d.name).isNone &&
        listNoDup (d.params.map Prod.fst) &&
        exprNoMemLoads d.body &&
        exprDirectLowerable sm d.body
    | .dynamicsDecl d => dynStmtsDirectLowerable sm d.body
    | _ => true)

private theorem evalDeclCountLoop_preserves_var (bodyStep : Nat → Env → Mem → Option (Env × Mem))
    (iterVar x : String) (hne : x ≠ iterVar)
    (hstep : ∀ i e m e1 m1, bodyStep i e m = some (e1, m1) → envLookup e1 x = envLookup e x) :
    ∀ rem cur env mem env' mem',
      evalDeclCountLoop bodyStep iterVar rem cur env mem = some (env', mem') →
      envLookup env' x = envLookup env x
  | 0, _, _, _, _, _, h => by simp [evalDeclCountLoop] at h; obtain ⟨rfl, rfl⟩ := h; rfl
  | rem + 1, cur, env, mem, env', mem', h => by
      simp only [evalDeclCountLoop] at h
      cases hb : bodyStep cur env mem with
      | none => simp [hb] at h
      | some pr =>
          simp only [hb] at h
          have h1 := evalDeclCountLoop_preserves_var bodyStep iterVar x hne hstep rem (cur + 1) _ pr.2 env' mem' h
          rw [h1, envLookup_set_ne_symm _ _ _ _ hne, hstep cur env mem pr.1 pr.2 hb]

mutual
private theorem evalDeclDynStmt_preserves_unassigned (p : DeclProg) (sm : DeclSlotMap)
    (exprFuel : Nat) (x : String) :
    ∀ (s : DynStmt) (env : Env) (mem : Mem) (env' : Env) (mem' : Mem),
      dynStmtAssignsVar x s = false →
      evalDeclDynStmt p sm exprFuel env mem s = some (env', mem') →
      envLookup env' x = envLookup env x
  | .letS y e, env, mem, env', mem', hna, hev => by
      simp only [dynStmtAssignsVar, beq_eq_false_iff_ne] at hna
      simp only [evalDeclDynStmt] at hev
      cases he : evalDeclExprFull p sm exprFuel false env mem e with
      | none => simp [he] at hev
      | some v =>
          simp only [he, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev
          obtain ⟨rfl, rfl⟩ := hev
          exact envLookup_set_ne_symm _ _ _ _ hna.symm
  | .shear tgt op rhs, env, mem, env', mem', hna, hev => by
      cases tgt with
      | varT v =>
          simp only [dynStmtAssignsVar, beq_eq_false_iff_ne] at hna
          simp only [evalDeclDynStmt] at hev
          cases h1 : (envLookup env v).bind scalarOf with
          | none => simp [h1] at hev
          | some old =>
              cases h2 : evalDeclExprFull p sm exprFuel false env mem rhs with
              | none => simp [h1, h2] at hev
              | some d =>
                  simp only [h1, h2, Option.some.injEq, Prod.mk.injEq] at hev
                  obtain ⟨rfl, rfl⟩ := hev
                  exact envLookup_set_ne_symm _ _ _ _ hna.symm
      | fieldT f idxVar =>
          simp only [evalDeclDynStmt] at hev
          cases hf : sm.lookupField f with
          | none => simp [hf] at hev
          | some fs =>
              cases hi : (envLookup env idxVar).bind scalarOf with
              | none => simp [hf, hi] at hev
              | some vi =>
                  cases hr : evalDeclExprFull p sm exprFuel false env mem rhs with
                  | none => simp [hf, hi, hr] at hev
                  | some d =>
                      simp only [hf, hi, hr] at hev
                      cases hld : declReadI32 mem .state (declElemByteOff fs.off fs.card vi).toNat with
                      | none => simp [hld] at hev
                      | some old =>
                          simp only [hld] at hev
                          cases op with
                          | addEq =>
                              cases hwr : declWriteI32 mem .state (declElemByteOff fs.off fs.card vi).toNat (declWrapAdd32 old d) with
                              | none => simp [hwr] at hev
                              | some m2 => simp only [hwr, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev; obtain ⟨rfl, _⟩ := hev; rfl
                          | xorEq =>
                              cases hwr : declWriteI32 mem .state (declElemByteOff fs.off fs.card vi).toNat (evalBinop .i32 .bxor old d).1 with
                              | none => simp [hwr] at hev
                              | some m2 => simp only [hwr, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev; obtain ⟨rfl, _⟩ := hev; rfl
      | entityT en idxVar fld =>
          simp only [evalDeclDynStmt] at hev
          cases hf : sm.lookupEntityField en fld with
          | none => simp [hf] at hev
          | some efs =>
              cases hi : (envLookup env idxVar).bind scalarOf with
              | none => simp [hf, hi] at hev
              | some vi =>
                  cases hr : evalDeclExprFull p sm exprFuel false env mem rhs with
                  | none => simp [hf, hi, hr] at hev
                  | some d =>
                      simp only [hf, hi, hr] at hev
                      cases hld : declReadI32 mem .state (declElemByteOff efs.off efs.card vi).toNat with
                      | none => simp [hld] at hev
                      | some old =>
                          simp only [hld] at hev
                          cases op with
                          | addEq =>
                              cases hwr : declWriteI32 mem .state (declElemByteOff efs.off efs.card vi).toNat (declWrapAdd32 old d) with
                              | none => simp [hwr] at hev
                              | some m2 => simp only [hwr, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev; obtain ⟨rfl, _⟩ := hev; rfl
                          | xorEq =>
                              cases hwr : declWriteI32 mem .state (declElemByteOff efs.off efs.card vi).toNat (evalBinop .i32 .bxor old d).1 with
                              | none => simp [hwr] at hev
                              | some m2 => simp only [hwr, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev; obtain ⟨rfl, _⟩ := hev; rfl
  | .flux f u v q, env, mem, env', mem', _, hev => by
      simp only [evalDeclDynStmt] at hev
      cases hf : sm.lookupField f with
      | none => simp [hf] at hev
      | some fs =>
          cases hu : (envLookup env u).bind scalarOf with
          | none => simp [hf, hu] at hev
          | some vu =>
              cases hv : (envLookup env v).bind scalarOf with
              | none => simp [hf, hu, hv] at hev
              | some vv =>
                  cases hq : evalDeclExprFull p sm exprFuel false env mem q with
                  | none => simp [hf, hu, hv, hq] at hev
                  | some qv =>
                      simp only [hf, hu, hv, hq] at hev
                      cases hlu : declReadI32 mem .state (declElemByteOff fs.off fs.card vu).toNat with
                      | none => simp [hlu] at hev
                      | some oldU =>
                          simp only [hlu] at hev
                          cases hwu : declWriteI32 mem .state (declElemByteOff fs.off fs.card vu).toNat (declWrapSub32 oldU qv) with
                          | none => simp [hwu] at hev
                          | some m1 =>
                              simp only [hwu] at hev
                              cases hlv : declReadI32 m1 .state (declElemByteOff fs.off fs.card vv).toNat with
                              | none => simp [hlv] at hev
                              | some oldV =>
                                  simp only [hlv] at hev
                                  cases hwv : declWriteI32 m1 .state (declElemByteOff fs.off fs.card vv).toNat (declWrapAdd32 oldV qv) with
                                  | none => simp [hwv] at hev
                                  | some m2 =>
                                      simp only [hwv, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev
                                      obtain ⟨rfl, _⟩ := hev; rfl
  | .forEach v dom body, env, mem, env', mem', hna, hev => by
      simp only [dynStmtAssignsVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hna
      simp only [evalDeclDynStmt] at hev
      cases hc : sm.domainCard dom with
      | none => simp [hc] at hev
      | some card =>
          simp only [hc] at hev
          have h1 := evalDeclCountLoop_preserves_var _ v x hna.1.symm
            (fun _ e m e1 m1 hb => evalDeclDynStmts_preserves_unassigned p sm exprFuel x body e m e1 m1 hna.2 hb)
            card 0 (envSet env v (.scalar 0)) mem env' mem' hev
          rw [h1, envLookup_set_ne_symm _ _ _ _ hna.1.symm]
  | .forEdge u v dom body, env, mem, env', mem', hna, hev => by
      simp only [dynStmtAssignsVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hna
      simp only [evalDeclDynStmt] at hev
      cases hnb : sm.neighborBaseOf dom with
      | none => simp [hnb] at hev
      | some pr =>
          simp only [hnb] at hev
          cases hc : sm.domainCard pr.1 with
          | none => simp [hc] at hev
          | some card =>
              simp only [hc] at hev
              have h1 := evalDeclCountLoop_preserves_var _ u x hna.1.1.symm
                (fun ui e m e1 m1 hb => by
                  have h2 := evalDeclDynStmts_preserves_unassigned p sm exprFuel x body _ m e1 m1 hna.2 hb
                  rw [h2, envLookup_set_ne_symm _ _ _ _ hna.1.2.symm])
                card 0 (envSet env u (.scalar 0)) mem env' mem' hev
              rw [h1, envLookup_set_ne_symm _ _ _ _ hna.1.1.symm]
  | .spawn poolNm init, env, mem, env', mem', _, hev => by
      simp only [evalDeclDynStmt] at hev
      cases hp : sm.lookupPool poolNm with
      | none => simp [hp] at hev
      | some ps =>
          cases hi : evalDeclExprFull p sm exprFuel false env mem init with
          | none => simp [hp, hi] at hev
          | some v =>
              simp only [hp, hi] at hev
              cases hc : declReadI32 mem .state ps.countOff with
              | none => simp [hc] at hev
              | some cnt =>
                  simp only [hc] at hev
                  cases hw1 : declWriteI32 mem .state (declElemByteOff ps.activeOff ps.maxCap cnt).toNat 1 with
                  | none => simp only [hw1] at hev; cases hev
                  | some m1 =>
                      simp only [hw1] at hev
                      cases hw2 : declWriteI32 m1 .state (declElemByteOff ps.dataOff ps.maxCap cnt).toNat v with
                      | none => simp only [hw2] at hev; cases hev
                      | some m2 =>
                          simp only [hw2] at hev
                          cases hw3 : declWriteI32 m2 .state ps.countOff
                              (declClampIdx ps.maxCap (evalBinop .i32 .add cnt (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1) with
                          | none => simp only [hw3, Option.map_none] at hev; cases hev
                          | some m3 =>
                              simp only [hw3, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev
                              obtain ⟨rfl, _⟩ := hev; rfl
  | .retire poolNm idxVar, env, mem, env', mem', _, hev => by
      simp only [evalDeclDynStmt] at hev
      cases hp : sm.lookupPool poolNm with
      | none => simp [hp] at hev
      | some ps =>
          cases hi : (envLookup env idxVar).bind scalarOf with
          | none => simp [hp, hi] at hev
          | some vi =>
              simp only [hp, hi] at hev
              cases hw1 : declWriteI32 mem .state (declElemByteOff ps.activeOff ps.maxCap vi).toNat 0 with
              | none => simp only [hw1] at hev; cases hev
              | some m1 =>
                  simp only [hw1] at hev
                  cases hc : declReadI32 m1 .state ps.countOff with
                  | none => simp only [hc] at hev; cases hev
                  | some cnt =>
                      simp only [hc] at hev
                      cases hw2 : declWriteI32 m1 .state ps.countOff
                          (if (evalBinop .i32 .gt cnt 0).1 != 0 then
                            (evalBinop .i32 .sub cnt (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1
                           else 0) with
                      | none => simp only [hw2, Option.map_none] at hev; cases hev
                      | some m2 =>
                          simp only [hw2, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev
                          obtain ⟨rfl, _⟩ := hev; rfl
  | .pushChan ch v, env, mem, env', mem', _, hev => by
      simp only [evalDeclDynStmt] at hev
      cases hc : sm.lookupChan ch with
      | none => simp [hc] at hev
      | some cs =>
          simp only [hc] at hev
          by_cases hdir : (cs.dir == .output) = true
          · simp only [hdir, ↓reduceIte] at hev
            cases hv : evalDeclExprFull p sm exprFuel false env mem v with
            | none => simp [hv] at hev
            | some vv =>
                cases hh : declReadI32 mem .output cs.headOff with
                | none => simp [hv, hh] at hev
                | some hd =>
                    simp only [hv, hh] at hev
                    cases hw1 : declWriteI32 mem .output (declElemByteOff cs.dataOff cs.cap hd).toNat vv with
                    | none => simp only [hw1] at hev; cases hev
                    | some m1 =>
                        simp only [hw1] at hev
                        cases hw2 : declWriteI32 m1 .output cs.headOff
                            (declClampIdx cs.cap (evalBinop .i32 .add hd (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1) with
                        | none => simp only [hw2, Option.map_none] at hev; cases hev
                        | some m2 =>
                            simp only [hw2, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev
                            obtain ⟨rfl, _⟩ := hev; rfl
          · simp only [hdir] at hev
            injection hev with h1; injection h1 with h2 _; rw [← h2]
  | .popChan b ch, env, mem, env', mem', hna, hev => by
      simp only [dynStmtAssignsVar, beq_eq_false_iff_ne] at hna
      simp only [evalDeclDynStmt] at hev
      cases hc : sm.lookupChan ch with
      | none => simp [hc] at hev
      | some cs =>
          simp only [hc] at hev
          cases hh : declReadI32 mem cs.seg cs.headOff with
          | none => simp [hh] at hev
          | some hd =>
              simp only [hh] at hev
              cases hr : declReadI32 mem cs.seg (declElemByteOff cs.dataOff cs.cap hd).toNat with
              | none => simp [hr] at hev
              | some v =>
                  simp only [hr, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev
                  obtain ⟨rfl, _⟩ := hev
                  exact envLookup_set_ne_symm _ _ _ _ hna.symm

private theorem evalDeclDynStmts_preserves_unassigned (p : DeclProg) (sm : DeclSlotMap)
    (exprFuel : Nat) (x : String) :
    ∀ (ss : List DynStmt) (env : Env) (mem : Mem) (env' : Env) (mem' : Mem),
      dynStmtsAssignsVar x ss = false →
      evalDeclDynStmts p sm exprFuel env mem ss = some (env', mem') →
      envLookup env' x = envLookup env x
  | [], env, mem, env', mem', _, hev => by
      simp [evalDeclDynStmts] at hev; obtain ⟨rfl, _⟩ := hev; rfl
  | s :: rest, env, mem, env', mem', hna, hev => by
      simp only [dynStmtsAssignsVar, Bool.or_eq_false_iff] at hna
      simp only [evalDeclDynStmts] at hev
      cases hs : evalDeclDynStmt p sm exprFuel env mem s with
      | none => simp [hs] at hev
      | some pr =>
          simp only [hs] at hev
          rw [evalDeclDynStmts_preserves_unassigned p sm exprFuel x rest pr.1 pr.2 env' mem' hna.2 hev,
              evalDeclDynStmt_preserves_unassigned p sm exprFuel x s env mem pr.1 pr.2 hna.1 hs]
end

private theorem evalDeclCopyStateToScratch_WF (L : MemoryLayout) :
    ∀ rem cur mem mem', mem.WFLayout L → evalDeclCopyStateToScratch rem cur mem = some mem' →
      mem'.WFLayout L
  | 0, _, mem, mem', hwf, h => by simp [evalDeclCopyStateToScratch] at h; subst h; exact hwf
  | rem + 1, cur, mem, mem', hwf, h => by
      simp only [evalDeclCopyStateToScratch] at h
      cases hr : declReadI32 mem .state
          (evalBinop .i32 .mul (Val.maskToWidth 32 (BitVec.ofNat 128 cur))
            (Val.maskToWidth 32 (BitVec.ofNat 128 4))).1.toNat with
      | none => simp only [hr] at h; cases h
      | some v =>
          simp only [hr] at h
          cases hw : declWriteI32 mem .scratch
              (evalBinop .i32 .mul (Val.maskToWidth 32 (BitVec.ofNat 128 cur))
                (Val.maskToWidth 32 (BitVec.ofNat 128 4))).1.toNat v with
          | none => simp only [hw] at h; cases h
          | some m2 =>
              simp only [hw] at h
              exact evalDeclCopyStateToScratch_WF L rem (cur + 1) m2 mem'
                (declWriteI32_preserves_WF L mem m2 .scratch _ v hwf hw) h

private theorem evalExpr_loadAtLit (L : MemoryLayout) (hL : L.valid = true)
    (coreEnv : Env) (mem : Mem) (hwf : mem.WFLayout L)
    (seg : Segment) (off : Nat) (v : BitVec 128) (hr : declReadI32 mem seg off = some v) :
    evalExpr .step (stepSlicesOf L) coreEnv mem
      (.loadE seg (.lit .i32 (BitVec.ofNat 128 off)) .i32) = some (.scalar v, 0) := by
  have hoffLt : off < 4294967296 := by
    unfold declReadI32 at hr
    have hlen := hwf seg
    have hsz := segSizeOf_lt_u32 L hL seg
    by_cases h1 : off + 4 ≤ (byteList (getSeg mem seg)).length
    · omega
    · simp [h1] at hr
  have hmask := mask32_toNat_of_lt off hoffLt
  have hld := loadBytes_step_eq_declReadI32 L mem hwf seg off
  rw [hr] at hld
  simp only [evalExpr, val_ofTy_i32, Option.bind_some, scalarOf, hmask]
  dsimp only [Ty.sizeOf]
  let sl : SliceRef := SliceRef.mk seg off 4 false
  by_cases hc : (stepSlicesOf L).any (fun s => s.containsSlice sl) = true
  · simp only [sl] at hc hld ⊢
    simp only [hc, ↓reduceIte] at hld ⊢
    cases hlb : loadBytes .step mem sl (stepSlicesOf L) with
    | none => simp only [sl] at hlb; rw [hlb] at hld; cases hld
    | some bs => simp only [sl] at hlb; rw [hlb] at hld; injection hld with hb; simp only [hb]
  · have hcf := Bool.eq_false_iff.mpr hc
    simp only [sl] at hcf hld ⊢
    simp only [hcf, Bool.false_eq_true, ↓reduceIte] at hld; cases hld

private theorem evalExpr_loadAtExpr (L : MemoryLayout) (coreEnv : Env) (mem : Mem)
    (hwf : mem.WFLayout L) (seg : Segment) (offE : CoreExpr) (offBv v : BitVec 128) (co : CovMask)
    (hoffE : evalExpr .step (stepSlicesOf L) coreEnv mem offE = some (.scalar offBv, co))
    (hr : declReadI32 mem seg offBv.toNat = some v) :
    evalExpr .step (stepSlicesOf L) coreEnv mem (.loadE seg offE .i32) = some (.scalar v, co) := by
  have hld := loadBytes_step_eq_declReadI32 L mem hwf seg offBv.toNat
  rw [hr] at hld
  simp only [evalExpr, hoffE, Option.bind_some, scalarOf]
  dsimp only [Ty.sizeOf]
  let sl : SliceRef := SliceRef.mk seg offBv.toNat 4 false
  by_cases hc : (stepSlicesOf L).any (fun s => s.containsSlice sl) = true
  · simp only [sl] at hc hld ⊢
    simp only [hc, ↓reduceIte] at hld ⊢
    cases hlb : loadBytes .step mem sl (stepSlicesOf L) with
    | none => simp only [sl] at hlb; rw [hlb] at hld; cases hld
    | some bs => simp only [sl] at hlb; rw [hlb] at hld; injection hld with hb; simp only [hb]
  · have hcf := Bool.eq_false_iff.mpr hc
    simp only [sl] at hcf hld ⊢
    simp only [hcf, Bool.false_eq_true, ↓reduceIte] at hld; cases hld

private theorem evalStmt_storeAtExpr (L : MemoryLayout) (prog : CoreProg)
    (coreEnv : Env) (mem m2 : Mem) (hwf : mem.WFLayout L)
    (seg : Segment) (hseg : seg = .state ∨ seg = .scratch ∨ seg = .output ∨ seg = .evalSeg)
    (offE valE : CoreExpr) (offBv v : BitVec 128) (co cv : CovMask)
    (hoffE : evalExpr .step (stepSlicesOf L) coreEnv mem offE = some (.scalar offBv, co))
    (hvalE : evalExpr .step (stepSlicesOf L) coreEnv mem valE = some (.scalar v, cv))
    (hwr : declWriteI32 mem seg offBv.toNat v = some m2) :
    evalStmt prog 1 .step (stepSlicesOf L) coreEnv mem
      (.store { seg := seg, off := 0, len := segSizeOf L seg, isMut := true } offE .i32 valE) =
      some (coreEnv, m2, co ||| cv |||
        (if (decide (seg = .scratch) || decide (seg = .evalSeg)) = true then covScratch else 0), .normal) := by
  have hst := storeBytes_step_eq_declWriteI32 L mem hwf seg hseg offBv.toNat v
  rw [hwr] at hst
  simp only [evalStmt, hoffE, hvalE, scalarOf, Ty.sizeOf]
  dsimp only at hst ⊢
  by_cases hle : offBv.toNat + 4 ≤ segSizeOf L seg
  · simp only [hle, ↓reduceIte] at hst ⊢
    rw [hst]
  · simp only [hle, ↓reduceIte] at hst; cases hst

private theorem evalStmt_storeAtLit (L : MemoryLayout) (hL : L.valid = true) (prog : CoreProg)
    (coreEnv : Env) (mem m2 : Mem) (hwf : mem.WFLayout L)
    (seg : Segment) (hseg : seg = .state ∨ seg = .scratch ∨ seg = .output ∨ seg = .evalSeg)
    (off : Nat) (valE : CoreExpr) (v : BitVec 128) (cv : CovMask)
    (hvalE : evalExpr .step (stepSlicesOf L) coreEnv mem valE = some (.scalar v, cv))
    (hwr : declWriteI32 mem seg off v = some m2) :
    evalStmt prog 1 .step (stepSlicesOf L) coreEnv mem
      (.store { seg := seg, off := 0, len := segSizeOf L seg, isMut := true }
        (.lit .i32 (BitVec.ofNat 128 off)) .i32 valE) =
      some (coreEnv, m2, 0 ||| cv |||
        (if (decide (seg = .scratch) || decide (seg = .evalSeg)) = true then covScratch else 0), .normal) := by
  have hoffLt : off < 4294967296 := by
    unfold declWriteI32 at hwr
    have hlen := hwf seg
    have hsz := segSizeOf_lt_u32 L hL seg
    by_cases h1 : off + 4 ≤ (byteList (getSeg mem seg)).length
    · omega
    · simp [h1] at hwr
  have hmask := mask32_toNat_of_lt off hoffLt
  have hoffE : evalExpr .step (stepSlicesOf L) coreEnv mem (.lit .i32 (BitVec.ofNat 128 off)) =
      some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 off)), 0) := by
    simp [evalExpr, val_ofTy_i32]
  have hwr' : declWriteI32 mem seg (Val.maskToWidth 32 (BitVec.ofNat 128 off)).toNat v = some m2 := by
    rw [hmask]; exact hwr
  exact evalStmt_storeAtExpr L prog coreEnv mem m2 hwf seg hseg _ valE _ v 0 cv hoffE hvalE hwr'

private theorem evalStmt_lowerCopyStateToScratch_sound (L : MemoryLayout) (prog : CoreProg)
    (nWords : Nat) (hn : nWords < 2147483648) (coreEnv : Env) (mem mem' : Mem)
    (hwf : mem.WFLayout L)
    (hcp : evalDeclCopyStateToScratch nWords 0 mem = some mem') :
    ∃ f env' c,
      evalStmt prog f .step (stepSlicesOf L) coreEnv mem (lowerCopyStateToScratch L nWords) =
        some (env', mem', c, .normal) ∧
      (∀ y, y ≠ "__snap_i" → envLookup env' y = envLookup coreEnv y) := by
  let Inv : Nat → Env → Mem → Prop := fun cur e m =>
    m.WFLayout L ∧
    evalDeclCopyStateToScratch (nWords - cur) cur m = some mem' ∧
    envLookup e "__snap_i" = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 cur))) ∧
    (∀ y, y ≠ "__snap_i" → envLookup e y = envLookup coreEnv y)
  let done : Env → Mem → Prop := fun e m =>
    m = mem' ∧ ∀ y, y ≠ "__snap_i" → envLookup e y = envLookup coreEnv y
  have hzero : ∀ e m, Inv nWords e m → done e m := by
    intro e m ⟨_, hrem, _, hpr⟩
    rw [Nat.sub_self] at hrem; simp [evalDeclCopyStateToScratch] at hrem
    exact ⟨hrem, hpr⟩
  have hstep : ∀ i e m, i < nWords → Inv i e m →
      envLookup e "__snap_i" = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i))) ∧
      ∃ f0 env1 mem1 c0,
        evalStmt prog f0 .step (stepSlicesOf L) e m
          (.store (scratchSliceOf L) (.binop .i32 .mul (.var "__snap_i") (.lit .i32 4)) .i32
            (.loadE .state (.binop .i32 .mul (.var "__snap_i") (.lit .i32 4)) .i32)) =
          some (env1, mem1, c0, .normal) ∧
        envLookup env1 "__snap_i" = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i))) ∧
        Inv (i + 1) (envSet env1 "__snap_i" (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 (i + 1))))) mem1 := by
    intro i e m hiLt ⟨hwfM, hrem, hluI, hpr⟩
    have hsub : nWords - i = (nWords - (i + 1)) + 1 := by omega
    rw [hsub] at hrem
    simp only [evalDeclCopyStateToScratch] at hrem
    have h4Bv : (4 : BitVec 128) = BitVec.ofNat 128 4 := rfl
    let boff := (evalBinop .i32 .mul (Val.maskToWidth 32 (BitVec.ofNat 128 i))
      (Val.maskToWidth 32 (BitVec.ofNat 128 4))).1
    cases hr : declReadI32 m .state boff.toNat with
    | none => simp only [boff] at hr; simp only [hr] at hrem; cases hrem
    | some v =>
        simp only [boff] at hr; simp only [hr] at hrem
        cases hw : declWriteI32 m .scratch boff.toNat v with
        | none => simp only [boff] at hw; simp only [hw] at hrem; cases hrem
        | some m2 =>
            simp only [boff] at hw; simp only [hw] at hrem
            have hboffE : evalExpr .step (stepSlicesOf L) e m
                (.binop .i32 .mul (.var "__snap_i") (.lit .i32 4)) =
                some (.scalar boff, 0 ||| 0 ||| (evalBinop .i32 .mul (Val.maskToWidth 32 (BitVec.ofNat 128 i))
                  (Val.maskToWidth 32 (BitVec.ofNat 128 4))).2) := by
              simp only [evalExpr, hluI, val_ofTy_i32, h4Bv, Option.map_some, scalarOf, boff]
            have hloadE := evalExpr_loadAtExpr L e m hwfM .state _ boff v _ hboffE hr
            have hst := evalStmt_storeAtExpr L prog e m m2 hwfM .scratch (Or.inr (Or.inl rfl)) _ _ boff v _ _ hboffE hloadE hw
            refine ⟨hluI, 1, e, m2, _, by simpa [scratchSliceOf, segSizeOf] using hst, hluI,
              declWriteI32_preserves_WF L m m2 .scratch _ v hwfM hw, hrem, envLookup_set_self _ _ _,
              fun y hne => by rw [envLookup_set_ne_symm _ _ _ _ hne, hpr y hne]⟩
  have h0Bv : Val.maskToWidth 32 (BitVec.ofNat 128 0) = 0 := rfl
  let env0 := envSet coreEnv "__snap_i" (.scalar 0)
  have hinv0 : Inv 0 env0 mem :=
    ⟨hwf, by simpa using hcp, by rw [h0Bv]; exact envLookup_set_self _ _ _,
      fun y hne => envLookup_set_ne_symm _ _ _ _ hne⟩
  have hluEnd : nWords = 0 → envLookup env0 "__snap_i" = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 nWords))) := by
    intro h0; subst h0; rw [h0Bv]; exact envLookup_set_self _ _ _
  obtain ⟨fw, env2, mem2, cw, hwEval, hmemEq, hpr2⟩ :=
    evalWhile_countLoop_gen prog .step (stepSlicesOf L) "__snap_i" nWords hn Inv _ done hzero hstep
      nWords 0 env0 mem 0 (by omega) hinv0 hluEnd
  subst hmemEq
  have hInit : evalStmt prog 1 .step (stepSlicesOf L) coreEnv mem (.assign "__snap_i" (.lit .i32 0)) =
      some (env0, mem, 0, .normal) := by
    have h0E : evalExpr .step (stepSlicesOf L) coreEnv mem (.lit .i32 0) = some (.scalar 0, 0) := by
      simp [evalExpr, Val.ofTy, Ty.scalarWidth, Val.maskToWidth]
    exact evalStmt_assign_eq prog 0 .step (stepSlicesOf L) coreEnv mem "__snap_i" _ _ 0 h0E
  have hWhS : evalStmt prog (fw + 1) .step (stepSlicesOf L) env0 mem
      (.whileStmt (.binop .i32 .lt (.var "__snap_i") (.lit .i32 (BitVec.ofNat 128 nWords)))
        (.seq (.store (scratchSliceOf L) (.binop .i32 .mul (.var "__snap_i") (.lit .i32 4)) .i32
          (.loadE .state (.binop .i32 .mul (.var "__snap_i") (.lit .i32 4)) .i32))
          (.assign "__snap_i" (.binop .i32 .add (.var "__snap_i") (.lit .i32 1))))) =
      some (env2, mem2, cw, .normal) := by
    simp only [evalStmt, hwEval]
  obtain ⟨ftot, ctot, htot⟩ := evalStmt_seq_combine prog .step (stepSlicesOf L) coreEnv env0 env2
    mem mem mem2 1 (fw + 1) 0 cw _ _ .normal hInit hWhS
  exact ⟨ftot, env2, ctot, htot, hpr2⟩

private theorem evalExpr_lowerClockCondExpr (L : MemoryLayout) (hL : L.valid = true) (sm : DeclSlotMap)
    (coreEnv : Env) (mem : Mem) (hwf : mem.WFLayout L) (tick : BitVec 128)
    (htick : envLookup coreEnv "__tick" = some (.scalar tick)) (clkName : String) (c : BitVec 128)
    (hev : evalDeclClockCond sm tick mem clkName = some c) :
    ∃ cov, evalExpr .step (stepSlicesOf L) coreEnv mem (lowerClockCondExpr sm clkName) =
      some (.scalar c, cov) := by
  have h0Bv : Val.maskToWidth 32 (0 : BitVec 128) = 0 := rfl
  unfold evalDeclClockCond at hev
  unfold lowerClockCondExpr
  cases hclk : sm.lookupClock clkName with
  | none =>
      simp only [hclk, Option.some.injEq] at hev; subst hev
      exact ⟨0, by simp [evalExpr, Val.ofTy, Ty.scalarWidth, Val.maskToWidth]⟩
  | some info =>
      simp only [hclk] at hev ⊢
      cases hrate : info.rate with
      | rate1x =>
          simp only [hrate, Option.some.injEq] at hev; subst hev
          exact ⟨0, by simp [evalExpr, Val.ofTy, Ty.scalarWidth, Val.maskToWidth]⟩
      | rate4x =>
          simp only [hrate, Option.some.injEq] at hev; subst hev
          exact ⟨_, by simp only [evalExpr, htick, val_ofTy_i32, h0Bv, Option.map_some, scalarOf]; rfl⟩
      | rate16x =>
          simp only [hrate, Option.some.injEq] at hev; subst hev
          exact ⟨_, by simp only [evalExpr, htick, val_ofTy_i32, h0Bv, Option.map_some, scalarOf]; rfl⟩
      | rate64x =>
          simp only [hrate, Option.some.injEq] at hev; subst hev
          exact ⟨_, by simp only [evalExpr, htick, val_ofTy_i32, h0Bv, Option.map_some, scalarOf]; rfl⟩
      | delayClock k =>
          simp only [hrate, Option.some.injEq] at hev; subst hev
          exact ⟨_, by simp only [evalExpr, htick, val_ofTy_i32, Option.map_some, scalarOf]; rfl⟩
      | whenClock cond =>
          simp only [hrate] at hev ⊢
          cases hf : sm.lookupField cond with
          | some fs =>
              simp only [hf] at hev ⊢
              cases hr : declReadI32 mem .state fs.off with
              | none => simp [hr] at hev
              | some v =>
                  simp only [hr, Option.map_some, Option.some.injEq] at hev; subst hev
                  have hloadE := evalExpr_loadAtLit L hL coreEnv mem hwf .state fs.off v hr
                  refine ⟨0 ||| 0 ||| (evalBinop .i32 .ne v 0).2, ?_⟩
                  conv => lhs; unfold evalExpr
                  rw [hloadE]; simp only [evalExpr, val_ofTy_i32, h0Bv, scalarOf]
          | none =>
              simp only [hf] at hev ⊢
              cases hch : sm.lookupChan cond with
              | some cs =>
                  simp only [hch] at hev ⊢
                  cases hr : declReadI32 mem cs.seg cs.dataOff with
                  | none => simp [hr] at hev
                  | some v =>
                      simp only [hr, Option.map_some, Option.some.injEq] at hev; subst hev
                      have hloadE := evalExpr_loadAtLit L hL coreEnv mem hwf cs.seg cs.dataOff v hr
                      refine ⟨0 ||| 0 ||| (evalBinop .i32 .ne v 0).2, ?_⟩
                      conv => lhs; unfold evalExpr
                      rw [hloadE]; simp only [evalExpr, val_ofTy_i32, h0Bv, scalarOf]
              | none =>
                  simp only [hch, Option.some.injEq] at hev; subst hev
                  exact ⟨_, by simp only [evalExpr, htick, val_ofTy_i32, h0Bv, Option.map_some, scalarOf]; rfl⟩

private theorem evalExpr_lowerShearUpdateExpr (kind : FnKind) (slices : List SliceRef)
    (mem : Mem) (env : Env) (op : ShearOp) (oldE rhsE : CoreExpr)
    (old delta : BitVec 128) (co cd : CovMask)
    (ho : evalExpr kind slices env mem oldE = some (.scalar old, co))
    (hd : evalExpr kind slices env mem rhsE = some (.scalar delta, cd)) :
    ∃ c, evalExpr kind slices env mem (lowerShearUpdateExpr op oldE rhsE) =
      some (.scalar (match op with | .addEq => declWrapAdd32 old delta | .xorEq => (evalBinop .i32 .bxor old delta).1), c) := by
  cases op with
  | addEq => exact evalExpr_wrapAdd32 kind slices mem env oldE rhsE old delta co cd ho hd
  | xorEq =>
      unfold lowerShearUpdateExpr
      exact ⟨_, by simp only [evalExpr, ho, hd, scalarOf]; rfl⟩

private theorem not_isExprTempGe_tick : ¬ isExprTempGe 0 "__tick" := by
  intro ⟨d', sfx, _, h⟩
  have h3 := congrArg (fun s => s.toList.take 3) h
  simp [String.toList_append, depthTag, String.toList_ofList] at h3

private theorem envSubUser_set_user {d c : Env} {x : String} {v : Val}
    (hsub : envSubUser d c) :
    envSubUser (envSet d x v) (envSet c x v) := by
  intro u vu hu hlu
  by_cases hux : u = x
  · subst hux; rw [envLookup_set_self] at hlu ⊢; exact hlu
  · rw [envLookup_set_ne_symm _ _ _ _ hux] at hlu ⊢
    exact hsub u vu hu hlu

private theorem envSubUser_set_reserved {d c : Env} {x : String} {v : Val}
    (hres : isReservedTemp x = true) (hsub : envSubUser d c) :
    envSubUser d (envSet c x v) := by
  intro u vu hu hlu
  have hne : u ≠ x := fun h => by subst h; rw [hres] at hu; cases hu
  rw [envLookup_set_ne_symm _ _ _ _ hne]
  exact hsub u vu hu hlu

private theorem evalStmt_assignOrLowerExpr (L : MemoryLayout) (hL : L.valid = true)
    (p : DeclProg) (sm : DeclSlotMap)
    (hnd : listNoDup ((buildLoweredCoreProg L sm p).fns.map CoreFn.name) = true)
    (hnoRes : noReservedTempNames p = true)
    (hshapesNoShadow : p.items.all (fun it => match it with | .shapeDecl d => d.lets.all (fun pr => pr.1 != d.paramName) | _ => true) = true)
    (hstepsOk : p.items.all (fun it => match it with | .stepDecl d => listNoDup (d.params.map Prod.fst) && exprNoMemLoads d.body && exprDirectLowerable sm d.body | _ => true) = true)
    (hshapeSlotSync : ∀ fn sd, lookupDeclShape p fn = some sd → (sm.lookupShape fn).isSome = true)
    (hstepSlotSync : ∀ fn st, lookupDeclStep p fn = some st → (sm.lookupShape fn).isNone = true)
    (exprFuel : Nat) (dst : String) (declEnv coreEnv : Env) (mem : Mem) (e : DeclExpr) (v : BitVec 128)
    (hwf : mem.WFLayout L) (hnr : exprNoReservedVars e = true) (hdir : exprDirectLowerable sm e = true)
    (hsub : envSubUser declEnv coreEnv) (hev : evalDeclExprFull p sm exprFuel false declEnv mem e = some v) :
    ∃ f env' c,
      evalStmt (buildLoweredCoreProg L sm p) f .step (stepSlicesOf L) coreEnv mem
        (if declExprIsPureCore sm e then .assign dst (lowerDeclExpr sm false e)
         else lowerExprWithCalls sm false dst 0 e) =
        some (env', mem, c, .normal) ∧
      envLookup env' dst = some (.scalar v) ∧
      (∀ y, y ≠ dst → ¬ isExprTempGe 0 y → envLookup env' y = envLookup coreEnv y) := by
  by_cases hp : declExprIsPureCore sm e = true
  · simp only [hp, ↓reduceIte]
    have hpu := evalDeclExprFull_eq_pure p sm exprFuel false declEnv mem e v hp hev
    obtain ⟨cv, hcv⟩ := lowerDeclExpr_sound L hL sm declEnv coreEnv mem hwf hsub false e hp hnr v hpu
    exact ⟨1, envSet coreEnv dst (.scalar v), cv,
      evalStmt_assign_eq _ 0 .step (stepSlicesOf L) coreEnv mem dst _ _ cv hcv,
      envLookup_set_self _ _ _, fun y hyd _ => envLookup_set_ne_symm _ _ _ _ hyd⟩
  · have hpf := Bool.eq_false_iff.mpr hp
    simp only [hpf, Bool.false_eq_true, ↓reduceIte]
    exact evalStmt_lowerExprWithCalls_sound L hL p sm hnd hnoRes hshapesNoShadow hstepsOk
      hshapeSlotSync hstepSlotSync exprFuel .step (stepSlicesOf L) false dst 0 declEnv coreEnv mem
      e v hwf (Or.inl ⟨rfl, rfl⟩) hnr hdir hsub hev

mutual
private theorem evalStmt_lowerDynStmt_sound (L : MemoryLayout) (hL : L.valid = true)
    (p : DeclProg) (sm : DeclSlotMap)
    (hnd : listNoDup ((buildLoweredCoreProg L sm p).fns.map CoreFn.name) = true)
    (hnoRes : noReservedTempNames p = true)
    (hshapesNoShadow : p.items.all (fun it => match it with | .shapeDecl d => d.lets.all (fun pr => pr.1 != d.paramName) | _ => true) = true)
    (hstepsOk : p.items.all (fun it => match it with | .stepDecl d => listNoDup (d.params.map Prod.fst) && exprNoMemLoads d.body && exprDirectLowerable sm d.body | _ => true) = true)
    (hshapeSlotSync : ∀ fn sd, lookupDeclShape p fn = some sd → (sm.lookupShape fn).isSome = true)
    (hstepSlotSync : ∀ fn st, lookupDeclStep p fn = some st → (sm.lookupShape fn).isNone = true)
    (exprFuel : Nat) :
    ∀ (s : DynStmt) (declEnv coreEnv : Env) (mem : Mem) (declEnv' : Env) (mem' : Mem),
      mem.WFLayout L →
      dynStmtNoReservedVars s = true →
      dynStmtDirectLowerable sm s = true →
      envSubUser declEnv coreEnv →
      evalDeclDynStmt p sm exprFuel declEnv mem s = some (declEnv', mem') →
      mem'.WFLayout L ∧
      ∃ f coreEnv' c,
        evalStmt (buildLoweredCoreProg L sm p) f .step (stepSlicesOf L) coreEnv mem (lowerDynStmt L sm s) =
          some (coreEnv', mem', c, .normal) ∧
        envSubUser declEnv' coreEnv' ∧
        envLookup coreEnv' "__tick" = envLookup coreEnv "__tick"
  | .letS x e, declEnv, coreEnv, mem, declEnv', mem', hwf, hnr, hdir, hsub, hev => by
      simp only [dynStmtNoReservedVars, Bool.and_eq_true, Bool.not_eq_true'] at hnr
      simp only [dynStmtDirectLowerable] at hdir
      simp only [evalDeclDynStmt] at hev
      cases he : evalDeclExprFull p sm exprFuel false declEnv mem e with
      | none => simp [he] at hev
      | some v =>
          simp only [he, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev
          obtain ⟨rfl, rfl⟩ := hev
          obtain ⟨f, coreEnv', c, hs, hlx, hpr⟩ :=
            evalStmt_assignOrLowerExpr L hL p sm hnd hnoRes hshapesNoShadow hstepsOk
              hshapeSlotSync hstepSlotSync exprFuel x declEnv coreEnv mem e v hwf hnr.2 hdir hsub he
          have hxt : "__tick" ≠ x := fun h => by rw [← h] at hnr; cases hnr.1
          refine ⟨hwf, f, coreEnv', c, hs, ?_, hpr "__tick" hxt not_isExprTempGe_tick⟩
          intro u vu hu hlu
          by_cases hux : u = x
          · subst hux; rw [envLookup_set_self] at hlu; cases hlu; exact hlx
          · rw [envLookup_set_ne_symm _ _ _ _ hux] at hlu
            rw [hpr u hux (not_isExprTempGe_of_user hu)]
            exact hsub u vu hu hlu
  | .shear tgt op rhs, declEnv, coreEnv, mem, declEnv', mem', hwf, hnr, hdir, hsub, hev => by
      simp only [dynStmtDirectLowerable] at hdir
      have hPrep : ∀ (delta : BitVec 128),
          evalDeclExprFull p sm exprFuel false declEnv mem rhs = some delta →
          exprNoReservedVars rhs = true →
          ∃ fP envP cP cr,
            evalStmt (buildLoweredCoreProg L sm p) fP .step (stepSlicesOf L) coreEnv mem
              (if declExprIsPureCore sm rhs then .skip else lowerExprWithCalls sm false "__sh_rhs" 0 rhs) =
              some (envP, mem, cP, .normal) ∧
            evalExpr .step (stepSlicesOf L) envP mem
              (if declExprIsPureCore sm rhs then lowerDeclExpr sm false rhs else .var "__sh_rhs") =
              some (.scalar delta, cr) ∧
            envSubUser declEnv envP ∧
            envLookup envP "__tick" = envLookup coreEnv "__tick" ∧
            (declExprIsPureCore sm rhs = true → envP = coreEnv) := by
        intro delta hr hnrR
        by_cases hp : declExprIsPureCore sm rhs = true
        · have hpu := evalDeclExprFull_eq_pure p sm exprFuel false declEnv mem rhs delta hp hr
          obtain ⟨cr, hcr⟩ := lowerDeclExpr_sound L hL sm declEnv coreEnv mem hwf hsub false rhs hp hnrR delta hpu
          refine ⟨1, coreEnv, 0, cr, ?_, ?_, hsub, rfl, fun _ => rfl⟩
          · simp [hp, evalStmt]
          · simpa [hp] using hcr
        · have hpf := Bool.eq_false_iff.mpr hp
          obtain ⟨fR, envR, cR, hsR, hlR, hprR⟩ :=
            evalStmt_lowerExprWithCalls_sound L hL p sm hnd hnoRes hshapesNoShadow hstepsOk
              hshapeSlotSync hstepSlotSync exprFuel .step (stepSlicesOf L) false "__sh_rhs" 0 declEnv coreEnv mem
              rhs delta hwf (Or.inl ⟨rfl, rfl⟩) hnrR hdir hsub hr
          refine ⟨fR, envR, cR, 0, by simpa [hpf] using hsR, by simp [hpf, evalExpr, hlR], ?_, ?_, by simp [hpf]⟩
          · intro u vu hu hlu
            rw [hprR u (fun h => by rw [h] at hu; cases hu) (not_isExprTempGe_of_user hu)]
            exact hsub u vu hu hlu
          · exact hprR "__tick" (by decide) not_isExprTempGe_tick
      cases tgt with
      | varT v =>
          simp only [dynStmtNoReservedVars, Bool.and_eq_true, Bool.not_eq_true'] at hnr
          simp only [evalDeclDynStmt] at hev
          cases h1 : (envLookup declEnv v).bind scalarOf with
          | none => simp [h1] at hev
          | some old =>
              cases hr : evalDeclExprFull p sm exprFuel false declEnv mem rhs with
              | none => simp [h1, hr] at hev
              | some delta =>
                  simp only [h1, hr, Option.some.injEq, Prod.mk.injEq] at hev
                  obtain ⟨rfl, rfl⟩ := hev
                  obtain ⟨fP, envP, cP, cr, hsP, hvalR, hsubP, htickP, hpureEq⟩ := hPrep delta hr hnr.2
                  have hluV : envLookup envP v = some (.scalar old) := by
                    cases hv0 : envLookup declEnv v with
                    | none => simp [hv0] at h1
                    | some vv =>
                        rw [hv0] at h1; cases vv with
                        | scalar b => simp [scalarOf] at h1; subst h1; exact hsubP v (.scalar b) hnr.1 hv0
                        | _ => simp [scalarOf] at h1
                  obtain ⟨cu, hcu⟩ := evalExpr_lowerShearUpdateExpr .step (stepSlicesOf L) mem envP op (.var v) _ old delta 0 cr
                    (by simp [evalExpr, hluV]) hvalR
                  have hupd := evalStmt_assign_eq (buildLoweredCoreProg L sm p) 0 .step (stepSlicesOf L) envP mem v _ _ cu hcu
                  have hvTick : "__tick" ≠ v := fun h => by rw [← h] at hnr; cases hnr.1
                  by_cases hp : declExprIsPureCore sm rhs = true
                  · have hPeq := hpureEq hp; subst hPeq
                    refine ⟨hwf, 1, envSet envP v _, cu, by simpa [lowerDynStmt, hp] using hupd,
                      envSubUser_set_user hsubP, by rw [envLookup_set_ne_symm _ _ _ _ hvTick, htickP]⟩
                  · have hpf := Bool.eq_false_iff.mpr hp
                    obtain ⟨ft, ct, ht⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) coreEnv envP _ mem mem mem fP 1 cP cu _ _ .normal hsP hupd
                    refine ⟨hwf, ft, envSet envP v _, ct, ?_, envSubUser_set_user hsubP,
                      by rw [envLookup_set_ne_symm _ _ _ _ hvTick, htickP]⟩
                    simp only [lowerDynStmt, hpf, Bool.false_eq_true, ↓reduceIte] at ht ⊢; exact ht
      | fieldT f idxVar =>
          simp only [dynStmtNoReservedVars, Bool.and_eq_true, Bool.not_eq_true'] at hnr
          simp only [evalDeclDynStmt] at hev
          cases hf : sm.lookupField f with
          | none => simp [hf] at hev
          | some fs =>
              cases hi : (envLookup declEnv idxVar).bind scalarOf with
              | none => simp [hf, hi] at hev
              | some vi =>
                  cases hr : evalDeclExprFull p sm exprFuel false declEnv mem rhs with
                  | none => simp [hf, hi, hr] at hev
                  | some delta =>
                      simp only [hf, hi, hr] at hev
                      cases hld : declReadI32 mem .state (declElemByteOff fs.off fs.card vi).toNat with
                      | none => simp [hld] at hev
                      | some old =>
                          simp only [hld] at hev
                          let newVal : BitVec 128 :=
                            match op with
                            | .addEq => declWrapAdd32 old delta
                            | .xorEq => (evalBinop .i32 .bxor old delta).1
                          have hwrEq : declWriteI32 mem .state (declElemByteOff fs.off fs.card vi).toNat newVal = some mem' ∧ declEnv = declEnv' := by
                            cases op with
                            | addEq =>
                                dsimp only [newVal]
                                cases h : declWriteI32 mem .state (declElemByteOff fs.off fs.card vi).toNat (declWrapAdd32 old delta) with
                                | none => simp [h] at hev
                                | some m2 => simp [h] at hev; obtain ⟨rfl, rfl⟩ := hev; exact ⟨rfl, rfl⟩
                            | xorEq =>
                                dsimp only [newVal]
                                cases h : declWriteI32 mem .state (declElemByteOff fs.off fs.card vi).toNat (evalBinop .i32 .bxor old delta).1 with
                                | none => simp [h] at hev
                                | some m2 => simp [h] at hev; obtain ⟨rfl, rfl⟩ := hev; exact ⟨rfl, rfl⟩
                          obtain ⟨hwr, rfl⟩ := hwrEq
                          let m2 := mem'
                          obtain ⟨fP, envP, cP, cr, hsP, hvalR, hsubP, htickP, hpureEq⟩ := hPrep delta hr hnr.2
                          have hluI : envLookup envP idxVar = some (.scalar vi) := by
                            cases hv0 : envLookup declEnv idxVar with
                            | none => simp [hv0] at hi
                            | some vv =>
                                rw [hv0] at hi; cases vv with
                                | scalar b => simp [scalarOf] at hi; subst hi; exact hsubP idxVar (.scalar b) hnr.1 hv0
                                | _ => simp [scalarOf] at hi
                          obtain ⟨co, hco⟩ := evalExpr_lowerElemByteOffExpr .step (stepSlicesOf L) mem envP fs.off fs.card (.var idxVar) vi 0 (by simp [evalExpr, hluI])
                          have hloadOld := evalExpr_loadAtExpr L envP mem hwf .state _ _ old co hco hld
                          obtain ⟨cu, hcu⟩ := evalExpr_lowerShearUpdateExpr .step (stepSlicesOf L) mem envP op _ _ old delta co cr hloadOld hvalR
                          have hupd := evalStmt_storeAtExpr L (buildLoweredCoreProg L sm p) envP mem m2 hwf .state (Or.inl rfl) _ _ _ _ co cu hco hcu (by cases op <;> exact hwr)
                          have hwf2 := declWriteI32_preserves_WF L mem m2 .state _ _ hwf hwr
                          by_cases hp : declExprIsPureCore sm rhs = true
                          · have hPeq := hpureEq hp; subst hPeq
                            exact ⟨hwf2, 1, envP,
                              co ||| cu ||| (if (decide (Segment.state = Segment.scratch) || decide (Segment.state = Segment.evalSeg)) = true then covScratch else 0),
                              by simp only [lowerDynStmt, hf, hp, ↓reduceIte, stateSliceOf, segSizeOf] at hupd ⊢; exact hupd,
                              hsubP, htickP⟩
                          · have hpf := Bool.eq_false_iff.mpr hp
                            obtain ⟨ft, ct, ht⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) coreEnv envP envP mem mem m2 fP 1 cP _ _ _ .normal hsP hupd
                            refine ⟨hwf2, ft, envP, ct, ?_, hsubP, htickP⟩
                            simp only [lowerDynStmt, hf, hpf, Bool.false_eq_true, ↓reduceIte, stateSliceOf, segSizeOf] at ht ⊢; exact ht
      | entityT en idxVar fld =>
          simp only [dynStmtNoReservedVars, Bool.and_eq_true, Bool.not_eq_true'] at hnr
          simp only [evalDeclDynStmt] at hev
          cases hf : sm.lookupEntityField en fld with
          | none => simp [hf] at hev
          | some efs =>
              cases hi : (envLookup declEnv idxVar).bind scalarOf with
              | none => simp [hf, hi] at hev
              | some vi =>
                  cases hr : evalDeclExprFull p sm exprFuel false declEnv mem rhs with
                  | none => simp [hf, hi, hr] at hev
                  | some delta =>
                      simp only [hf, hi, hr] at hev
                      cases hld : declReadI32 mem .state (declElemByteOff efs.off efs.card vi).toNat with
                      | none => simp [hld] at hev
                      | some old =>
                          simp only [hld] at hev
                          let newVal : BitVec 128 :=
                            match op with
                            | .addEq => declWrapAdd32 old delta
                            | .xorEq => (evalBinop .i32 .bxor old delta).1
                          have hwrEq : declWriteI32 mem .state (declElemByteOff efs.off efs.card vi).toNat newVal = some mem' ∧ declEnv = declEnv' := by
                            cases op with
                            | addEq =>
                                dsimp only [newVal]
                                cases h : declWriteI32 mem .state (declElemByteOff efs.off efs.card vi).toNat (declWrapAdd32 old delta) with
                                | none => simp [h] at hev
                                | some m2 => simp [h] at hev; obtain ⟨rfl, rfl⟩ := hev; exact ⟨rfl, rfl⟩
                            | xorEq =>
                                dsimp only [newVal]
                                cases h : declWriteI32 mem .state (declElemByteOff efs.off efs.card vi).toNat (evalBinop .i32 .bxor old delta).1 with
                                | none => simp [h] at hev
                                | some m2 => simp [h] at hev; obtain ⟨rfl, rfl⟩ := hev; exact ⟨rfl, rfl⟩
                          obtain ⟨hwr, rfl⟩ := hwrEq
                          let m2 := mem'
                          obtain ⟨fP, envP, cP, cr, hsP, hvalR, hsubP, htickP, hpureEq⟩ := hPrep delta hr hnr.2
                          have hluI : envLookup envP idxVar = some (.scalar vi) := by
                            cases hv0 : envLookup declEnv idxVar with
                            | none => simp [hv0] at hi
                            | some vv =>
                                rw [hv0] at hi; cases vv with
                                | scalar b => simp [scalarOf] at hi; subst hi; exact hsubP idxVar (.scalar b) hnr.1 hv0
                                | _ => simp [scalarOf] at hi
                          obtain ⟨co, hco⟩ := evalExpr_lowerElemByteOffExpr .step (stepSlicesOf L) mem envP efs.off efs.card (.var idxVar) vi 0 (by simp [evalExpr, hluI])
                          have hloadOld := evalExpr_loadAtExpr L envP mem hwf .state _ _ old co hco hld
                          obtain ⟨cu, hcu⟩ := evalExpr_lowerShearUpdateExpr .step (stepSlicesOf L) mem envP op _ _ old delta co cr hloadOld hvalR
                          have hupd := evalStmt_storeAtExpr L (buildLoweredCoreProg L sm p) envP mem m2 hwf .state (Or.inl rfl) _ _ _ _ co cu hco hcu (by cases op <;> exact hwr)
                          have hwf2 := declWriteI32_preserves_WF L mem m2 .state _ _ hwf hwr
                          by_cases hp : declExprIsPureCore sm rhs = true
                          · have hPeq := hpureEq hp; subst hPeq
                            exact ⟨hwf2, 1, envP,
                              co ||| cu ||| (if (decide (Segment.state = Segment.scratch) || decide (Segment.state = Segment.evalSeg)) = true then covScratch else 0),
                              by simp only [lowerDynStmt, hf, hp, ↓reduceIte, stateSliceOf, segSizeOf] at hupd ⊢; exact hupd,
                              hsubP, htickP⟩
                          · have hpf := Bool.eq_false_iff.mpr hp
                            obtain ⟨ft, ct, ht⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) coreEnv envP envP mem mem m2 fP 1 cP _ _ _ .normal hsP hupd
                            refine ⟨hwf2, ft, envP, ct, ?_, hsubP, htickP⟩
                            simp only [lowerDynStmt, hf, hpf, Bool.false_eq_true, ↓reduceIte, stateSliceOf, segSizeOf] at ht ⊢; exact ht
  | .flux f u v q, declEnv, coreEnv, mem, declEnv', mem', hwf, hnr, hdir, hsub, hev => by
      simp only [dynStmtNoReservedVars, Bool.and_eq_true, Bool.not_eq_true'] at hnr
      simp only [dynStmtDirectLowerable] at hdir
      simp only [evalDeclDynStmt] at hev
      cases hf : sm.lookupField f with
      | none => simp [hf] at hev
      | some fs =>
          cases hu : (envLookup declEnv u).bind scalarOf with
          | none => simp [hf, hu] at hev
          | some vu =>
              cases hv : (envLookup declEnv v).bind scalarOf with
              | none => simp [hf, hu, hv] at hev
              | some vv =>
                  cases hq : evalDeclExprFull p sm exprFuel false declEnv mem q with
                  | none => simp [hf, hu, hv, hq] at hev
                  | some qv =>
                      simp only [hf, hu, hv, hq] at hev
                      cases hlu : declReadI32 mem .state (declElemByteOff fs.off fs.card vu).toNat with
                      | none => simp [hlu] at hev
                      | some oldU =>
                          simp only [hlu] at hev
                          cases hwu : declWriteI32 mem .state (declElemByteOff fs.off fs.card vu).toNat (declWrapSub32 oldU qv) with
                          | none => simp [hwu] at hev
                          | some m1 =>
                              simp only [hwu] at hev
                              cases hlv : declReadI32 m1 .state (declElemByteOff fs.off fs.card vv).toNat with
                              | none => simp [hlv] at hev
                              | some oldV =>
                                  simp only [hlv] at hev
                                  cases hwv : declWriteI32 m1 .state (declElemByteOff fs.off fs.card vv).toNat (declWrapAdd32 oldV qv) with
                                  | none => simp [hwv] at hev
                                  | some m2 =>
                                      simp only [hwv, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev
                                      obtain ⟨rfl, rfl⟩ := hev
                                      obtain ⟨fq, envQ, cq, hsQ, hlQ, hprQ⟩ :=
                                        evalStmt_assignOrLowerExpr L hL p sm hnd hnoRes hshapesNoShadow hstepsOk
                                          hshapeSlotSync hstepSlotSync exprFuel "__flux_q" declEnv coreEnv mem q qv hwf hnr.2 hdir hsub hq
                                      have hsubQ : envSubUser declEnv envQ := fun x vx hx hluX => by
                                        rw [hprQ x (fun h => by rw [h] at hx; cases hx) (not_isExprTempGe_of_user hx)]
                                        exact hsub x vx hx hluX
                                      have htickQ : envLookup envQ "__tick" = envLookup coreEnv "__tick" :=
                                        hprQ "__tick" (by decide) not_isExprTempGe_tick
                                      have hluU : envLookup envQ u = some (.scalar vu) := by
                                        cases hx : envLookup declEnv u with
                                        | none => simp [hx] at hu
                                        | some vx => rw [hx] at hu; cases vx with
                                          | scalar b => simp [scalarOf] at hu; subst hu; exact hsubQ u (.scalar b) hnr.1.1 hx
                                          | _ => simp [scalarOf] at hu
                                      have hluV : envLookup envQ v = some (.scalar vv) := by
                                        cases hx : envLookup declEnv v with
                                        | none => simp [hx] at hv
                                        | some vx => rw [hx] at hv; cases vx with
                                          | scalar b => simp [scalarOf] at hv; subst hv; exact hsubQ v (.scalar b) hnr.1.2 hx
                                          | _ => simp [scalarOf] at hv
                                      obtain ⟨cou, hcou⟩ := evalExpr_lowerElemByteOffExpr .step (stepSlicesOf L) mem envQ fs.off fs.card (.var u) vu 0 (by simp [evalExpr, hluU])
                                      have hldU := evalExpr_loadAtExpr L envQ mem hwf .state _ _ oldU cou hcou hlu
                                      obtain ⟨csu, hcsu⟩ := evalExpr_wrapSub32 .step (stepSlicesOf L) mem envQ _ (.var "__flux_q") oldU qv cou 0 hldU (by simp [evalExpr, hlQ])
                                      have hstU := evalStmt_storeAtExpr L (buildLoweredCoreProg L sm p) envQ mem m1 hwf .state (Or.inl rfl) _ _ _ _ cou csu hcou hcsu hwu
                                      have hwf1 := declWriteI32_preserves_WF L mem m1 .state _ _ hwf hwu
                                      obtain ⟨cov, hcov⟩ := evalExpr_lowerElemByteOffExpr .step (stepSlicesOf L) m1 envQ fs.off fs.card (.var v) vv 0 (by simp [evalExpr, hluV])
                                      have hldV := evalExpr_loadAtExpr L envQ m1 hwf1 .state _ _ oldV cov hcov hlv
                                      obtain ⟨cav, hcav⟩ := evalExpr_wrapAdd32 .step (stepSlicesOf L) m1 envQ _ (.var "__flux_q") oldV qv cov 0 hldV (by simp [evalExpr, hlQ])
                                      have hstV := evalStmt_storeAtExpr L (buildLoweredCoreProg L sm p) envQ m1 m2 hwf1 .state (Or.inl rfl) _ _ _ _ cov cav hcov hcav hwv
                                      have hwf2 := declWriteI32_preserves_WF L m1 m2 .state _ _ hwf1 hwv
                                      obtain ⟨f23, c23, hs23⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) envQ envQ envQ mem m1 m2 1 1 _ _ _ _ .normal hstU hstV
                                      obtain ⟨ftot, ctot, htot⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) coreEnv envQ envQ mem mem m2 fq f23 cq c23 _ _ .normal hsQ hs23
                                      refine ⟨hwf2, ftot, envQ, ctot, ?_, hsubQ, htickQ⟩
                                      simpa [lowerDynStmt, hf, stateSliceOf, segSizeOf] using htot
  | .forEach v dom body, declEnv, coreEnv, mem, declEnv', mem', hwf, hnr, hdir, hsub, hev => by
      simp only [dynStmtNoReservedVars, Bool.and_eq_true, Bool.not_eq_true'] at hnr
      simp only [dynStmtDirectLowerable, Bool.and_eq_true, Bool.not_eq_true'] at hdir
      simp only [evalDeclDynStmt] at hev
      cases hcd : sm.domainCard dom with
      | none => simp [hcd] at hev
      | some card =>
          simp only [hcd] at hev
          have hcardLt : card < 2147483648 := by
            have h1 := hdir.1.1; rw [hcd] at h1; simp [Option.any] at h1; exact h1
          let Inv : Nat → Env → Mem → Prop := fun cur cEnv m =>
            m.WFLayout L ∧
            (∃ dEnv, envSubUser dEnv cEnv ∧
              envLookup dEnv v = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 cur))) ∧
              evalDeclCountLoop (fun _ e m0 => evalDeclDynStmts p sm exprFuel e m0 body) v (card - cur) cur dEnv m = some (declEnv', mem')) ∧
            envLookup cEnv "__tick" = envLookup coreEnv "__tick"
          let done : Env → Mem → Prop := fun cEnv m =>
            m = mem' ∧ m.WFLayout L ∧ envSubUser declEnv' cEnv ∧
            envLookup cEnv "__tick" = envLookup coreEnv "__tick"
          have hzero : ∀ cEnv m, Inv card cEnv m → done cEnv m := by
            intro cEnv m ⟨hwfM, ⟨dEnv, hsubD, _, hrem⟩, htick⟩
            rw [Nat.sub_self] at hrem; simp [evalDeclCountLoop] at hrem
            obtain ⟨rfl, rfl⟩ := hrem
            exact ⟨rfl, hwfM, hsubD, htick⟩
          have hstep : ∀ i cEnv m, i < card → Inv i cEnv m →
              envLookup cEnv v = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i))) ∧
              ∃ f0 env1 mem1 c0,
                evalStmt (buildLoweredCoreProg L sm p) f0 .step (stepSlicesOf L) cEnv m (lowerDynStmts L sm body) =
                  some (env1, mem1, c0, .normal) ∧
                envLookup env1 v = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i))) ∧
                Inv (i + 1) (envSet env1 v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 (i + 1))))) mem1 := by
            intro i cEnv m hiLt ⟨hwfM, ⟨dEnv, hsubD, hluDv, hrem⟩, htick⟩
            have hluCv : envLookup cEnv v = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i))) :=
              hsubD v _ hnr.1 hluDv
            have hsubN : card - i = (card - (i + 1)) + 1 := by omega
            rw [hsubN] at hrem; simp only [evalDeclCountLoop] at hrem
            cases hb : evalDeclDynStmts p sm exprFuel dEnv m body with
            | none => simp [hb] at hrem
            | some pr =>
                simp only [hb] at hrem
                obtain ⟨hwf1, f0, env1, c0, hs0, hsub1, htick1⟩ :=
                  evalStmt_lowerDynStmts_sound L hL p sm hnd hnoRes hshapesNoShadow hstepsOk
                    hshapeSlotSync hstepSlotSync exprFuel body dEnv cEnv m pr.1 pr.2
                    hwfM hnr.2 hdir.2 hsubD hb
                have hluD1v : envLookup pr.1 v = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i))) := by
                  rw [evalDeclDynStmts_preserves_unassigned p sm exprFuel v body dEnv m pr.1 pr.2 hdir.1.2 hb, hluDv]
                have hluC1v : envLookup env1 v = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i))) :=
                  hsub1 v _ hnr.1 hluD1v
                have hsucc := satAdd_i32_succ i (by omega)
                rw [hsucc] at hrem
                have hvTick : "__tick" ≠ v := fun h => by rw [← h] at hnr; cases hnr.1
                refine ⟨hluCv, f0, env1, pr.2, c0, hs0, hluC1v, hwf1,
                  ⟨envSet pr.1 v (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 (i + 1)))),
                    envSubUser_set_user hsub1, envLookup_set_self _ _ _, hrem⟩,
                  by rw [envLookup_set_ne_symm _ _ _ _ hvTick, htick1, htick]⟩
          have h0Bv : Val.maskToWidth 32 (BitVec.ofNat 128 0) = 0 := rfl
          have hvTick : "__tick" ≠ v := fun h => by rw [← h] at hnr; cases hnr.1
          let cEnv0 := envSet coreEnv v (.scalar 0)
          have hinv0 : Inv 0 cEnv0 mem :=
            ⟨hwf, ⟨envSet declEnv v (.scalar 0), envSubUser_set_user hsub,
              by rw [h0Bv]; exact envLookup_set_self _ _ _, by simpa using hev⟩,
              envLookup_set_ne_symm _ _ _ _ hvTick⟩
          have hluEnd : card = 0 → envLookup cEnv0 v = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 card))) := by
            intro h0; subst h0; rw [h0Bv]; exact envLookup_set_self _ _ _
          obtain ⟨fw, env2, mem2, cw, hwEval, hmemEq, hwf2, hsub2, htick2⟩ :=
            evalWhile_countLoop_gen (buildLoweredCoreProg L sm p) .step (stepSlicesOf L) v card hcardLt Inv _ done hzero hstep
              card 0 cEnv0 mem 0 (by omega) hinv0 hluEnd
          subst hmemEq
          have hInit : evalStmt (buildLoweredCoreProg L sm p) 1 .step (stepSlicesOf L) coreEnv mem (.assign v (.lit .i32 0)) =
              some (cEnv0, mem, 0, .normal) := by
            have h0E : evalExpr .step (stepSlicesOf L) coreEnv mem (.lit .i32 0) = some (.scalar 0, 0) := by
              simp [evalExpr, Val.ofTy, Ty.scalarWidth, Val.maskToWidth]
            exact evalStmt_assign_eq _ 0 .step (stepSlicesOf L) coreEnv mem v _ _ 0 h0E
          have hWhS : evalStmt (buildLoweredCoreProg L sm p) (fw + 1) .step (stepSlicesOf L) cEnv0 mem
              (.whileStmt (.binop .i32 .lt (.var v) (.lit .i32 (BitVec.ofNat 128 card)))
                (.seq (lowerDynStmts L sm body) (.assign v (.binop .i32 .add (.var v) (.lit .i32 1))))) =
              some (env2, mem2, cw, .normal) := by
            simp only [evalStmt, hwEval]
          obtain ⟨ftot, ctot, htot⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) coreEnv cEnv0 env2
            mem mem mem2 1 (fw + 1) 0 cw _ _ .normal hInit hWhS
          exact ⟨hwf2, ftot, env2, ctot, by simpa [lowerDynStmt, hcd] using htot, hsub2, htick2⟩
  | .forEdge u v dom body, declEnv, coreEnv, mem, declEnv', mem', hwf, hnr, hdir, hsub, hev => by
      simp only [dynStmtNoReservedVars, Bool.and_eq_true, Bool.not_eq_true'] at hnr
      simp only [dynStmtDirectLowerable, Bool.and_eq_true, Bool.not_eq_true', bne_iff_ne] at hdir
      simp only [evalDeclDynStmt] at hev
      cases hnb : sm.neighborBaseOf dom with
      | none => simp [hnb] at hev
      | some pr =>
          rcases pr with ⟨base, rad⟩
          simp only [hnb] at hev
          cases hcd : sm.domainCard base with
          | none => simp [hcd] at hev
          | some card =>
              simp only [hcd] at hev
              have hcardLt : card < 2147483648 := by
                have h1 := hdir.1.1.1; rw [hnb] at h1; simp [Option.any, hcd] at h1; exact h1
              let vExpr := lowerClampIdxExpr card (.binop .i32 .add (.var u) (.lit .i32 (BitVec.ofNat 128 rad)))
              let Inv : Nat → Env → Mem → Prop := fun cur cEnv m =>
                m.WFLayout L ∧
                (∃ dEnv, envSubUser dEnv cEnv ∧
                  envLookup dEnv u = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 cur))) ∧
                  evalDeclCountLoop (fun ui e m0 =>
                    let rawV := (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 ui))
                      (Val.maskToWidth 32 (BitVec.ofNat 128 rad))).1
                    let vi := declClampIdx card rawV
                    evalDeclDynStmts p sm exprFuel (envSet e v (.scalar vi)) m0 body) u (card - cur) cur dEnv m = some (declEnv', mem')) ∧
                envLookup cEnv "__tick" = envLookup coreEnv "__tick"
              let done : Env → Mem → Prop := fun cEnv m =>
                m = mem' ∧ m.WFLayout L ∧ envSubUser declEnv' cEnv ∧
                envLookup cEnv "__tick" = envLookup coreEnv "__tick"
              have hzero : ∀ cEnv m, Inv card cEnv m → done cEnv m := by
                intro cEnv m ⟨hwfM, ⟨dEnv, hsubD, _, hrem⟩, htick⟩
                rw [Nat.sub_self] at hrem; simp [evalDeclCountLoop] at hrem
                obtain ⟨rfl, rfl⟩ := hrem
                exact ⟨rfl, hwfM, hsubD, htick⟩
              have hstep : ∀ i cEnv m, i < card → Inv i cEnv m →
                  envLookup cEnv u = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i))) ∧
                  ∃ f0 env1 mem1 c0,
                    evalStmt (buildLoweredCoreProg L sm p) f0 .step (stepSlicesOf L) cEnv m
                      (.seq (.assign v vExpr) (lowerDynStmts L sm body)) =
                      some (env1, mem1, c0, .normal) ∧
                    envLookup env1 u = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i))) ∧
                    Inv (i + 1) (envSet env1 u (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 (i + 1))))) mem1 := by
                intro i cEnv m hiLt ⟨hwfM, ⟨dEnv, hsubD, hluDu, hrem⟩, htick⟩
                have hluCu : envLookup cEnv u = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i))) :=
                  hsubD u _ hnr.1.1 hluDu
                have hsubN : card - i = (card - (i + 1)) + 1 := by omega
                rw [hsubN] at hrem; simp only [evalDeclCountLoop] at hrem
                let rawV := (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 i))
                  (Val.maskToWidth 32 (BitVec.ofNat 128 rad))).1
                let vi := declClampIdx card rawV
                cases hb : evalDeclDynStmts p sm exprFuel (envSet dEnv v (.scalar vi)) m body with
                | none => simp [rawV, vi, hb] at hrem
                | some res =>
                    simp only [rawV, vi, hb] at hrem
                    have hrawE : evalExpr .step (stepSlicesOf L) cEnv m
                        (.binop .i32 .add (.var u) (.lit .i32 (BitVec.ofNat 128 rad))) =
                        some (.scalar rawV, 0 ||| 0 ||| (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 i))
                          (Val.maskToWidth 32 (BitVec.ofNat 128 rad))).2) := by
                      simp only [evalExpr, hluCu, val_ofTy_i32, Option.map_some, scalarOf, rawV]
                    obtain ⟨cvE, hcvE⟩ := evalExpr_lowerClampIdxExpr_gen .step (stepSlicesOf L) m cEnv card _ rawV _ hrawE
                    have hassV := evalStmt_assign_eq (buildLoweredCoreProg L sm p) 0 .step (stepSlicesOf L) cEnv m v vExpr (.scalar vi) cvE hcvE
                    obtain ⟨hwf1, fB, env1, cB, hsB, hsub1, htick1⟩ :=
                      evalStmt_lowerDynStmts_sound L hL p sm hnd hnoRes hshapesNoShadow hstepsOk
                        hshapeSlotSync hstepSlotSync exprFuel body (envSet dEnv v (.scalar vi)) (envSet cEnv v (.scalar vi))
                        m res.1 res.2 hwfM hnr.2 hdir.2 (envSubUser_set_user hsubD) hb
                    obtain ⟨f0, c0, hs0⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) cEnv (envSet cEnv v (.scalar vi)) env1
                      m m res.2 1 fB cvE cB _ _ .normal hassV hsB
                    have hluD1u : envLookup res.1 u = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i))) := by
                      rw [evalDeclDynStmts_preserves_unassigned p sm exprFuel u body _ m res.1 res.2 hdir.1.2 hb,
                          envLookup_set_ne_symm _ _ _ _ hdir.1.1.2, hluDu]
                    have hluC1u : envLookup env1 u = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 i))) :=
                      hsub1 u _ hnr.1.1 hluD1u
                    have hsucc := satAdd_i32_succ i (by omega)
                    rw [hsucc] at hrem
                    have huTick : "__tick" ≠ u := fun h => by rw [← h] at hnr; cases hnr.1.1
                    have hvTick : "__tick" ≠ v := fun h => by rw [← h] at hnr; cases hnr.1.2
                    refine ⟨hluCu, f0, env1, res.2, c0, hs0, hluC1u, hwf1,
                      ⟨envSet res.1 u (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 (i + 1)))),
                        envSubUser_set_user hsub1, envLookup_set_self _ _ _, hrem⟩,
                      by rw [envLookup_set_ne_symm _ _ _ _ huTick, htick1,
                             envLookup_set_ne_symm _ _ _ _ hvTick, htick]⟩
              have h0Bv : Val.maskToWidth 32 (BitVec.ofNat 128 0) = 0 := rfl
              have huTick : "__tick" ≠ u := fun h => by rw [← h] at hnr; cases hnr.1.1
              let cEnv0 := envSet coreEnv u (.scalar 0)
              have hinv0 : Inv 0 cEnv0 mem :=
                ⟨hwf, ⟨envSet declEnv u (.scalar 0), envSubUser_set_user hsub,
                  by rw [h0Bv]; exact envLookup_set_self _ _ _, by simpa using hev⟩,
                  envLookup_set_ne_symm _ _ _ _ huTick⟩
              have hluEnd : card = 0 → envLookup cEnv0 u = some (.scalar (Val.maskToWidth 32 (BitVec.ofNat 128 card))) := by
                intro h0; subst h0; rw [h0Bv]; exact envLookup_set_self _ _ _
              obtain ⟨fw, env2, mem2, cw, hwEval, hmemEq, hwf2, hsub2, htick2⟩ :=
                evalWhile_countLoop_gen (buildLoweredCoreProg L sm p) .step (stepSlicesOf L) u card hcardLt Inv _ done hzero hstep
                  card 0 cEnv0 mem 0 (by omega) hinv0 hluEnd
              subst hmemEq
              have hInit : evalStmt (buildLoweredCoreProg L sm p) 1 .step (stepSlicesOf L) coreEnv mem (.assign u (.lit .i32 0)) =
                  some (cEnv0, mem, 0, .normal) := by
                have h0E : evalExpr .step (stepSlicesOf L) coreEnv mem (.lit .i32 0) = some (.scalar 0, 0) := by
                  simp [evalExpr, Val.ofTy, Ty.scalarWidth, Val.maskToWidth]
                exact evalStmt_assign_eq _ 0 .step (stepSlicesOf L) coreEnv mem u _ _ 0 h0E
              have hWhS : evalStmt (buildLoweredCoreProg L sm p) (fw + 1) .step (stepSlicesOf L) cEnv0 mem
                  (.whileStmt (.binop .i32 .lt (.var u) (.lit .i32 (BitVec.ofNat 128 card)))
                    (.seq (.seq (.assign v vExpr) (lowerDynStmts L sm body))
                          (.assign u (.binop .i32 .add (.var u) (.lit .i32 1))))) =
                  some (env2, mem2, cw, .normal) := by
                simp only [evalStmt, hwEval]
              obtain ⟨ftot, ctot, htot⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) coreEnv cEnv0 env2
                mem mem mem2 1 (fw + 1) 0 cw _ _ .normal hInit hWhS
              exact ⟨hwf2, ftot, env2, ctot, by simpa [lowerDynStmt, hnb, hcd, vExpr] using htot, hsub2, htick2⟩
  | .spawn poolNm init, declEnv, coreEnv, mem, declEnv', mem', hwf, hnr, hdir, hsub, hev => by
      simp only [dynStmtNoReservedVars] at hnr
      simp only [dynStmtDirectLowerable] at hdir
      simp only [evalDeclDynStmt] at hev
      cases hp : sm.lookupPool poolNm with
      | none => simp [hp] at hev
      | some ps =>
          cases hi : evalDeclExprFull p sm exprFuel false declEnv mem init with
          | none => simp [hp, hi] at hev
          | some v =>
              simp only [hp, hi] at hev
              cases hc : declReadI32 mem .state ps.countOff with
              | none => simp [hc] at hev
              | some cnt =>
                  simp only [hc] at hev
                  cases hw1 : declWriteI32 mem .state (declElemByteOff ps.activeOff ps.maxCap cnt).toNat 1 with
                  | none => simp only [hw1] at hev; cases hev
                  | some m1 =>
                      simp only [hw1] at hev
                      cases hw2 : declWriteI32 m1 .state (declElemByteOff ps.dataOff ps.maxCap cnt).toNat v with
                      | none => simp only [hw2] at hev; cases hev
                      | some m2 =>
                          simp only [hw2] at hev
                          let nextCnt := (evalBinop .i32 .add cnt (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1
                          let capped := declClampIdx ps.maxCap nextCnt
                          cases hw3 : declWriteI32 m2 .state ps.countOff capped with
                          | none => simp only [nextCnt, capped] at hw3; simp only [hw3, Option.map_none] at hev; cases hev
                          | some m3 =>
                              simp only [nextCnt, capped] at hw3
                              simp only [hw3, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev
                              obtain ⟨rfl, rfl⟩ := hev
                              obtain ⟨fP, env1, cP, hsP, hlV, hpr1⟩ :=
                                evalStmt_assignOrLowerExpr L hL p sm hnd hnoRes hshapesNoShadow hstepsOk
                                  hshapeSlotSync hstepSlotSync exprFuel "__sp_val" declEnv coreEnv mem init v hwf hnr hdir hsub hi
                              have hsub1 : envSubUser declEnv env1 := fun u vu hu hlu => by
                                rw [hpr1 u (fun h => by rw [h] at hu; cases hu) (not_isExprTempGe_of_user hu)]
                                exact hsub u vu hu hlu
                              have htick1 : envLookup env1 "__tick" = envLookup coreEnv "__tick" :=
                                hpr1 "__tick" (by decide) not_isExprTempGe_tick
                              have hldCnt := evalExpr_loadAtLit L hL env1 mem hwf .state ps.countOff cnt hc
                              have hassCnt := evalStmt_assign_eq (buildLoweredCoreProg L sm p) 0 .step (stepSlicesOf L) env1 mem "__pool_cnt" _ (.scalar cnt) 0 hldCnt
                              let env2 := envSet env1 "__pool_cnt" (.scalar cnt)
                              have hlCnt : envLookup env2 "__pool_cnt" = some (.scalar cnt) := envLookup_set_self _ _ _
                              have hlV2 : envLookup env2 "__sp_val" = some (.scalar v) := by
                                rw [envLookup_set_ne_symm _ _ _ _ (by decide)]; exact hlV
                              obtain ⟨ca, hca⟩ := evalExpr_lowerElemByteOffExpr .step (stepSlicesOf L) mem env2 ps.activeOff ps.maxCap (.var "__pool_cnt") cnt 0 (by simp [evalExpr, hlCnt])
                              have h1E : evalExpr .step (stepSlicesOf L) env2 mem (.lit .i32 1) = some (.scalar 1, 0) := by
                                simp [evalExpr, Val.ofTy, Ty.scalarWidth, Val.maskToWidth]
                              have hst1 := evalStmt_storeAtExpr L (buildLoweredCoreProg L sm p) env2 mem m1 hwf .state (Or.inl rfl) _ _ _ 1 ca 0 hca h1E hw1
                              have hwf1 := declWriteI32_preserves_WF L mem m1 .state _ _ hwf hw1
                              obtain ⟨cd, hcd⟩ := evalExpr_lowerElemByteOffExpr .step (stepSlicesOf L) m1 env2 ps.dataOff ps.maxCap (.var "__pool_cnt") cnt 0 (by simp [evalExpr, hlCnt])
                              have hst2 := evalStmt_storeAtExpr L (buildLoweredCoreProg L sm p) env2 m1 m2 hwf1 .state (Or.inl rfl) _ (.var "__sp_val") _ v cd 0 hcd (by simp [evalExpr, hlV2]) hw2
                              have hwf2 := declWriteI32_preserves_WF L m1 m2 .state _ _ hwf1 hw2
                              have h1Bv : (1 : BitVec 128) = BitVec.ofNat 128 1 := rfl
                              have hnextE : evalExpr .step (stepSlicesOf L) env2 m2 (.binop .i32 .add (.var "__pool_cnt") (.lit .i32 1)) =
                                  some (.scalar nextCnt, 0 ||| 0 ||| (evalBinop .i32 .add cnt (Val.maskToWidth 32 (BitVec.ofNat 128 1))).2) := by
                                simp only [evalExpr, hlCnt, val_ofTy_i32, h1Bv, Option.map_some, scalarOf, nextCnt]
                              obtain ⟨ccap, hccap⟩ := evalExpr_lowerClampIdxExpr_gen .step (stepSlicesOf L) m2 env2 ps.maxCap _ nextCnt _ hnextE
                              have hst3 := evalStmt_storeAtLit L hL (buildLoweredCoreProg L sm p) env2 m2 m3 hwf2 .state (Or.inl rfl) ps.countOff _ capped ccap hccap hw3
                              have hwf3 := declWriteI32_preserves_WF L m2 m3 .state _ _ hwf2 hw3
                              obtain ⟨f45, c45, hs45⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) env2 env2 env2 m1 m2 m3 1 1 _ _ _ _ .normal hst2 hst3
                              obtain ⟨f345, c345, hs345⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) env2 env2 env2 mem m1 m3 1 f45 _ c45 _ _ .normal hst1 hs45
                              obtain ⟨f25, c25, hs25⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) env1 env2 env2 mem mem m3 1 f345 0 c345 _ _ .normal hassCnt hs345
                              obtain ⟨ftot, ctot, htot⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) coreEnv env1 env2 mem mem m3 fP f25 cP c25 _ _ .normal hsP hs25
                              refine ⟨hwf3, ftot, env2, ctot, ?_, envSubUser_set_reserved (by decide) hsub1,
                                by rw [envLookup_set_ne_symm _ _ _ _ (by decide), htick1]⟩
                              simpa [lowerDynStmt, hp, stateSliceOf, segSizeOf] using htot
  | .retire poolNm idxVar, declEnv, coreEnv, mem, declEnv', mem', hwf, hnr, _, hsub, hev => by
      simp only [dynStmtNoReservedVars, Bool.not_eq_true'] at hnr
      simp only [evalDeclDynStmt] at hev
      cases hp : sm.lookupPool poolNm with
      | none => simp [hp] at hev
      | some ps =>
          cases hi : (envLookup declEnv idxVar).bind scalarOf with
          | none => simp [hp, hi] at hev
          | some vi =>
              simp only [hp, hi] at hev
              cases hw1 : declWriteI32 mem .state (declElemByteOff ps.activeOff ps.maxCap vi).toNat 0 with
              | none => simp only [hw1] at hev; cases hev
              | some m1 =>
                  simp only [hw1] at hev
                  cases hc : declReadI32 m1 .state ps.countOff with
                  | none => simp only [hc] at hev; cases hev
                  | some cnt =>
                      simp only [hc] at hev
                      let dec := if (evalBinop .i32 .gt cnt 0).1 != 0 then
                        (evalBinop .i32 .sub cnt (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1 else 0
                      cases hw2 : declWriteI32 m1 .state ps.countOff dec with
                      | none => simp only [dec] at hw2; simp only [hw2, Option.map_none] at hev; cases hev
                      | some m2 =>
                          simp only [dec] at hw2
                          simp only [hw2, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev
                          obtain ⟨rfl, rfl⟩ := hev
                          have hluI : envLookup coreEnv idxVar = some (.scalar vi) := by
                            cases hx : envLookup declEnv idxVar with
                            | none => simp [hx] at hi
                            | some vx => rw [hx] at hi; cases vx with
                              | scalar b => simp [scalarOf] at hi; subst hi; exact hsub idxVar (.scalar b) hnr hx
                              | _ => simp [scalarOf] at hi
                          obtain ⟨ca, hca⟩ := evalExpr_lowerElemByteOffExpr .step (stepSlicesOf L) mem coreEnv ps.activeOff ps.maxCap (.var idxVar) vi 0 (by simp [evalExpr, hluI])
                          have h0E : evalExpr .step (stepSlicesOf L) coreEnv mem (.lit .i32 0) = some (.scalar 0, 0) := by
                            simp [evalExpr, Val.ofTy, Ty.scalarWidth, Val.maskToWidth]
                          have hst1 := evalStmt_storeAtExpr L (buildLoweredCoreProg L sm p) coreEnv mem m1 hwf .state (Or.inl rfl) _ _ _ 0 ca 0 hca h0E hw1
                          have hwf1 := declWriteI32_preserves_WF L mem m1 .state _ _ hwf hw1
                          have hldCnt := evalExpr_loadAtLit L hL coreEnv m1 hwf1 .state ps.countOff cnt hc
                          have hassCnt := evalStmt_assign_eq (buildLoweredCoreProg L sm p) 0 .step (stepSlicesOf L) coreEnv m1 "__pool_cnt" _ (.scalar cnt) 0 hldCnt
                          let env2 := envSet coreEnv "__pool_cnt" (.scalar cnt)
                          have hlCnt : envLookup env2 "__pool_cnt" = some (.scalar cnt) := envLookup_set_self _ _ _
                          have h0Bv : Val.maskToWidth 32 (0 : BitVec 128) = 0 := rfl
                          have hgtE : evalExpr .step (stepSlicesOf L) env2 m1 (.binop .i32 .gt (.var "__pool_cnt") (.lit .i32 0)) =
                              some (.scalar (evalBinop .i32 .gt cnt 0).1, 0 ||| 0 ||| (evalBinop .i32 .gt cnt 0).2) := by
                            simp only [evalExpr, hlCnt, val_ofTy_i32, h0Bv, Option.map_some, scalarOf]
                          have hwf2 := declWriteI32_preserves_WF L m1 m2 .state _ _ hwf1 hw2
                          have hifS : ∃ fif cif,
                              evalStmt (buildLoweredCoreProg L sm p) fif .step (stepSlicesOf L) env2 m1
                                (.ifStmt (.binop .i32 .gt (.var "__pool_cnt") (.lit .i32 0))
                                  (.store (stateSliceOf L) (.lit .i32 (BitVec.ofNat 128 ps.countOff)) .i32
                                    (.binop .i32 .sub (.var "__pool_cnt") (.lit .i32 1)))
                                  (.store (stateSliceOf L) (.lit .i32 (BitVec.ofNat 128 ps.countOff)) .i32 (.lit .i32 0))) =
                                some (env2, m2, cif, .normal) := by
                            by_cases hgt0 : (evalBinop .i32 .gt cnt 0).1 = 0
                            · have hneF : ((evalBinop .i32 .gt cnt 0).1 != 0) = false := by rw [hgt0]; rfl
                              simp only [hneF, Bool.false_eq_true, ↓reduceIte] at hw2
                              have h0E2 : evalExpr .step (stepSlicesOf L) env2 m1 (.lit .i32 0) = some (.scalar 0, 0) := by
                                simp [evalExpr, Val.ofTy, Ty.scalarWidth, Val.maskToWidth]
                              have hst2 := evalStmt_storeAtLit L hL (buildLoweredCoreProg L sm p) env2 m1 m2 hwf1 .state (Or.inl rfl) ps.countOff _ 0 0 h0E2 hw2
                              rw [hgt0] at hgtE
                              have hst2' : evalStmt (buildLoweredCoreProg L sm p) 1 .step (stepSlicesOf L) env2 m1
                                  (.store (stateSliceOf L) (.lit .i32 (BitVec.ofNat 128 ps.countOff)) .i32 (.lit .i32 0)) =
                                  some (env2, m2, 0 ||| 0 ||| (if (decide (Segment.state = Segment.scratch) || decide (Segment.state = Segment.evalSeg)) = true then covScratch else 0), .normal) := by
                                simpa [stateSliceOf, segSizeOf] using hst2
                              exact ⟨2, _, evalStmt_if_false_eq _ 1 .step (stepSlicesOf L) env2 env2 m1 m2 _
                                (.store (stateSliceOf L) (.lit .i32 (BitVec.ofNat 128 ps.countOff)) .i32 (.binop .i32 .sub (.var "__pool_cnt") (.lit .i32 1)))
                                _ _ _ .normal hgtE hst2'⟩
                            · have hneT : ((evalBinop .i32 .gt cnt 0).1 != 0) = true := bne_iff_ne.mpr hgt0
                              simp only [hneT, ↓reduceIte] at hw2
                              have h1Bv : (1 : BitVec 128) = BitVec.ofNat 128 1 := rfl
                              have hsubE : evalExpr .step (stepSlicesOf L) env2 m1 (.binop .i32 .sub (.var "__pool_cnt") (.lit .i32 1)) =
                                  some (.scalar (evalBinop .i32 .sub cnt (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1,
                                    0 ||| 0 ||| (evalBinop .i32 .sub cnt (Val.maskToWidth 32 (BitVec.ofNat 128 1))).2) := by
                                simp only [evalExpr, hlCnt, val_ofTy_i32, h1Bv, Option.map_some, scalarOf]
                              have hst2 := evalStmt_storeAtLit L hL (buildLoweredCoreProg L sm p) env2 m1 m2 hwf1 .state (Or.inl rfl) ps.countOff _ _ _ hsubE hw2
                              have hst2' : evalStmt (buildLoweredCoreProg L sm p) 1 .step (stepSlicesOf L) env2 m1
                                  (.store (stateSliceOf L) (.lit .i32 (BitVec.ofNat 128 ps.countOff)) .i32
                                    (.binop .i32 .sub (.var "__pool_cnt") (.lit .i32 1))) =
                                  some (env2, m2,
                                    0 ||| (0 ||| 0 ||| (evalBinop .i32 .sub cnt (Val.maskToWidth 32 (BitVec.ofNat 128 1))).2) |||
                                      (if (decide (Segment.state = Segment.scratch) || decide (Segment.state = Segment.evalSeg)) = true then covScratch else 0),
                                    .normal) := by
                                simpa [stateSliceOf, segSizeOf] using hst2
                              exact ⟨2, _, evalStmt_if_true_eq _ 1 .step (stepSlicesOf L) env2 env2 m1 m2 _
                                _ (.store (stateSliceOf L) (.lit .i32 (BitVec.ofNat 128 ps.countOff)) .i32 (.lit .i32 0))
                                _ _ _ .normal hgtE hgt0 hst2'⟩
                          obtain ⟨fif, cif, hif⟩ := hifS
                          obtain ⟨f23, c23, hs23⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) coreEnv env2 env2 m1 m1 m2 1 fif 0 cif _ _ .normal hassCnt hif
                          obtain ⟨ftot, ctot, htot⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) coreEnv coreEnv env2 mem m1 m2 1 f23 _ c23 _ _ .normal hst1 hs23
                          refine ⟨hwf2, ftot, env2, ctot, ?_, envSubUser_set_reserved (by decide) hsub,
                            envLookup_set_ne_symm _ _ _ _ (by decide)⟩
                          simpa [lowerDynStmt, hp, stateSliceOf, segSizeOf] using htot
  | .pushChan ch v, declEnv, coreEnv, mem, declEnv', mem', hwf, hnr, hdir, hsub, hev => by
      simp only [dynStmtNoReservedVars] at hnr
      simp only [dynStmtDirectLowerable] at hdir
      simp only [evalDeclDynStmt] at hev
      cases hc : sm.lookupChan ch with
      | none => simp [hc] at hev
      | some cs =>
          simp only [hc] at hev
          by_cases hdirO : (cs.dir == .output) = true
          · simp only [hdirO, ↓reduceIte] at hev
            cases hv : evalDeclExprFull p sm exprFuel false declEnv mem v with
            | none => simp [hv] at hev
            | some vv =>
                cases hh : declReadI32 mem .output cs.headOff with
                | none => simp [hv, hh] at hev
                | some hd =>
                    simp only [hv, hh] at hev
                    cases hw1 : declWriteI32 mem .output (declElemByteOff cs.dataOff cs.cap hd).toNat vv with
                    | none => simp only [hw1] at hev; cases hev
                    | some m1 =>
                        simp only [hw1] at hev
                        let nextHd := declClampIdx cs.cap (evalBinop .i32 .add hd (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1
                        cases hw2 : declWriteI32 m1 .output cs.headOff nextHd with
                        | none => simp only [nextHd] at hw2; simp only [hw2, Option.map_none] at hev; cases hev
                        | some m2 =>
                            simp only [nextHd] at hw2
                            simp only [hw2, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev
                            obtain ⟨rfl, rfl⟩ := hev
                            obtain ⟨fP, env1, cP, hsP, hlV, hpr1⟩ :=
                              evalStmt_assignOrLowerExpr L hL p sm hnd hnoRes hshapesNoShadow hstepsOk
                                hshapeSlotSync hstepSlotSync exprFuel "__ch_val" declEnv coreEnv mem v vv hwf hnr hdir hsub hv
                            have hsub1 : envSubUser declEnv env1 := fun u vu hu hlu => by
                              rw [hpr1 u (fun h => by rw [h] at hu; cases hu) (not_isExprTempGe_of_user hu)]
                              exact hsub u vu hu hlu
                            have htick1 : envLookup env1 "__tick" = envLookup coreEnv "__tick" :=
                              hpr1 "__tick" (by decide) not_isExprTempGe_tick
                            have hldHd := evalExpr_loadAtLit L hL env1 mem hwf .output cs.headOff hd hh
                            have hassHd := evalStmt_assign_eq (buildLoweredCoreProg L sm p) 0 .step (stepSlicesOf L) env1 mem "__ch_hd" _ (.scalar hd) 0 hldHd
                            let env2 := envSet env1 "__ch_hd" (.scalar hd)
                            have hlHd : envLookup env2 "__ch_hd" = some (.scalar hd) := envLookup_set_self _ _ _
                            have hlV2 : envLookup env2 "__ch_val" = some (.scalar vv) := by
                              rw [envLookup_set_ne_symm _ _ _ _ (by decide)]; exact hlV
                            obtain ⟨co, hco⟩ := evalExpr_lowerElemByteOffExpr .step (stepSlicesOf L) mem env2 cs.dataOff cs.cap (.var "__ch_hd") hd 0 (by simp [evalExpr, hlHd])
                            have hst1 := evalStmt_storeAtExpr L (buildLoweredCoreProg L sm p) env2 mem m1 hwf .output (Or.inr (Or.inr (Or.inl rfl))) _ (.var "__ch_val") _ vv co 0 hco (by simp [evalExpr, hlV2]) hw1
                            have hwf1 := declWriteI32_preserves_WF L mem m1 .output _ _ hwf hw1
                            have h1Bv : (1 : BitVec 128) = BitVec.ofNat 128 1 := rfl
                            have haddE : evalExpr .step (stepSlicesOf L) env2 m1 (.binop .i32 .add (.var "__ch_hd") (.lit .i32 1)) =
                                some (.scalar (evalBinop .i32 .add hd (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1,
                                  0 ||| 0 ||| (evalBinop .i32 .add hd (Val.maskToWidth 32 (BitVec.ofNat 128 1))).2) := by
                              simp only [evalExpr, hlHd, val_ofTy_i32, h1Bv, Option.map_some, scalarOf]
                            obtain ⟨cn, hcn⟩ := evalExpr_lowerClampIdxExpr_gen .step (stepSlicesOf L) m1 env2 cs.cap _ _ _ haddE
                            have hst2 := evalStmt_storeAtLit L hL (buildLoweredCoreProg L sm p) env2 m1 m2 hwf1 .output (Or.inr (Or.inr (Or.inl rfl))) cs.headOff _ nextHd cn hcn hw2
                            have hwf2 := declWriteI32_preserves_WF L m1 m2 .output _ _ hwf1 hw2
                            obtain ⟨f34, c34, hs34⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) env2 env2 env2 mem m1 m2 1 1 _ _ _ _ .normal hst1 hst2
                            obtain ⟨f24, c24, hs24⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) env1 env2 env2 mem mem m2 1 f34 0 c34 _ _ .normal hassHd hs34
                            obtain ⟨ftot, ctot, htot⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) coreEnv env1 env2 mem mem m2 fP f24 cP c24 _ _ .normal hsP hs24
                            refine ⟨hwf2, ftot, env2, ctot, ?_, envSubUser_set_reserved (by decide) hsub1,
                              by rw [envLookup_set_ne_symm _ _ _ _ (by decide), htick1]⟩
                            simpa [lowerDynStmt, hc, hdirO, outputSliceOf, segSizeOf] using htot
          · have hdirF := Bool.eq_false_iff.mpr hdirO
            simp only [hdirF, Bool.false_eq_true, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hev
            obtain ⟨rfl, rfl⟩ := hev
            exact ⟨hwf, 1, coreEnv, 0, by simp [lowerDynStmt, hc, hdirF, evalStmt], hsub, rfl⟩
  | .popChan b ch, declEnv, coreEnv, mem, declEnv', mem', hwf, hnr, _, hsub, hev => by
      simp only [dynStmtNoReservedVars, Bool.not_eq_true'] at hnr
      simp only [evalDeclDynStmt] at hev
      cases hc : sm.lookupChan ch with
      | none => simp [hc] at hev
      | some cs =>
          simp only [hc] at hev
          cases hh : declReadI32 mem cs.seg cs.headOff with
          | none => simp [hh] at hev
          | some hd =>
              simp only [hh] at hev
              cases hr : declReadI32 mem cs.seg (declElemByteOff cs.dataOff cs.cap hd).toNat with
              | none => simp [hr] at hev
              | some v =>
                  simp only [hr, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev
                  obtain ⟨rfl, rfl⟩ := hev
                  have hldHd := evalExpr_loadAtLit L hL coreEnv mem hwf cs.seg cs.headOff hd hh
                  have hassHd := evalStmt_assign_eq (buildLoweredCoreProg L sm p) 0 .step (stepSlicesOf L) coreEnv mem "__ch_hd" _ (.scalar hd) 0 hldHd
                  let env1 := envSet coreEnv "__ch_hd" (.scalar hd)
                  have hlHd : envLookup env1 "__ch_hd" = some (.scalar hd) := envLookup_set_self _ _ _
                  obtain ⟨co, hco⟩ := evalExpr_lowerElemByteOffExpr .step (stepSlicesOf L) mem env1 cs.dataOff cs.cap (.var "__ch_hd") hd 0 (by simp [evalExpr, hlHd])
                  have hldV := evalExpr_loadAtExpr L env1 mem hwf cs.seg _ _ v co hco hr
                  have hassB := evalStmt_assign_eq (buildLoweredCoreProg L sm p) 0 .step (stepSlicesOf L) env1 mem b _ (.scalar v) co hldV
                  obtain ⟨ftot, ctot, htot⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) coreEnv env1 _ mem mem mem 1 1 0 co _ _ .normal hassHd hassB
                  have hbTick : "__tick" ≠ b := fun h => by rw [← h] at hnr; cases hnr
                  refine ⟨hwf, ftot, envSet env1 b (.scalar v), ctot, by simpa [lowerDynStmt, hc] using htot,
                    envSubUser_set_user (envSubUser_set_reserved (by decide) hsub),
                    by rw [envLookup_set_ne_symm _ _ _ _ hbTick, envLookup_set_ne_symm _ _ _ _ (by decide)]⟩

private theorem evalStmt_lowerDynStmts_sound (L : MemoryLayout) (hL : L.valid = true)
    (p : DeclProg) (sm : DeclSlotMap)
    (hnd : listNoDup ((buildLoweredCoreProg L sm p).fns.map CoreFn.name) = true)
    (hnoRes : noReservedTempNames p = true)
    (hshapesNoShadow : p.items.all (fun it => match it with | .shapeDecl d => d.lets.all (fun pr => pr.1 != d.paramName) | _ => true) = true)
    (hstepsOk : p.items.all (fun it => match it with | .stepDecl d => listNoDup (d.params.map Prod.fst) && exprNoMemLoads d.body && exprDirectLowerable sm d.body | _ => true) = true)
    (hshapeSlotSync : ∀ fn sd, lookupDeclShape p fn = some sd → (sm.lookupShape fn).isSome = true)
    (hstepSlotSync : ∀ fn st, lookupDeclStep p fn = some st → (sm.lookupShape fn).isNone = true)
    (exprFuel : Nat) :
    ∀ (ss : List DynStmt) (declEnv coreEnv : Env) (mem : Mem) (declEnv' : Env) (mem' : Mem),
      mem.WFLayout L →
      dynStmtsNoReservedVars ss = true →
      dynStmtsDirectLowerable sm ss = true →
      envSubUser declEnv coreEnv →
      evalDeclDynStmts p sm exprFuel declEnv mem ss = some (declEnv', mem') →
      mem'.WFLayout L ∧
      ∃ f coreEnv' c,
        evalStmt (buildLoweredCoreProg L sm p) f .step (stepSlicesOf L) coreEnv mem (lowerDynStmts L sm ss) =
          some (coreEnv', mem', c, .normal) ∧
        envSubUser declEnv' coreEnv' ∧
        envLookup coreEnv' "__tick" = envLookup coreEnv "__tick"
  | [], declEnv, coreEnv, mem, declEnv', mem', hwf, _, _, hsub, hev => by
      simp only [evalDeclDynStmts, Option.some.injEq, Prod.mk.injEq] at hev
      obtain ⟨rfl, rfl⟩ := hev
      exact ⟨hwf, 1, coreEnv, 0, by simp [lowerDynStmts, evalStmt], hsub, rfl⟩
  | s :: rest, declEnv, coreEnv, mem, declEnv', mem', hwf, hnr, hdir, hsub, hev => by
      simp only [dynStmtsNoReservedVars, dynStmtsDirectLowerable, Bool.and_eq_true] at hnr hdir
      simp only [evalDeclDynStmts] at hev
      cases hs : evalDeclDynStmt p sm exprFuel declEnv mem s with
      | none => simp [hs] at hev
      | some pr =>
          simp only [hs] at hev
          obtain ⟨hwf1, f1, env1, c1, hs1, hsub1, htick1⟩ :=
            evalStmt_lowerDynStmt_sound L hL p sm hnd hnoRes hshapesNoShadow hstepsOk
              hshapeSlotSync hstepSlotSync exprFuel s declEnv coreEnv mem pr.1 pr.2 hwf hnr.1 hdir.1 hsub hs
          obtain ⟨hwf2, f2, env2, c2, hs2, hsub2, htick2⟩ :=
            evalStmt_lowerDynStmts_sound L hL p sm hnd hnoRes hshapesNoShadow hstepsOk
              hshapeSlotSync hstepSlotSync exprFuel rest pr.1 env1 pr.2 declEnv' mem' hwf1 hnr.2 hdir.2 hsub1 hev
          obtain ⟨ftot, ctot, htot⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) coreEnv env1 env2 mem pr.2 mem' f1 f2 c1 c2 _ _ .normal hs1 hs2
          exact ⟨hwf2, ftot, env2, ctot, htot, hsub2, htick2.trans htick1⟩
end

private theorem evalStmt_lowerWorldItems_sound (L : MemoryLayout) (hL : L.valid = true)
    (p : DeclProg) (sm : DeclSlotMap)
    (hnd : listNoDup ((buildLoweredCoreProg L sm p).fns.map CoreFn.name) = true)
    (hnoRes : noReservedTempNames p = true)
    (hsnLt : sm.usedStateBytes / 4 < 2147483648)
    (hshapesNoShadow : p.items.all (fun it => match it with | .shapeDecl d => d.lets.all (fun pr => pr.1 != d.paramName) | _ => true) = true)
    (hstepsOk : p.items.all (fun it => match it with | .stepDecl d => listNoDup (d.params.map Prod.fst) && exprNoMemLoads d.body && exprDirectLowerable sm d.body | _ => true) = true)
    (hshapeSlotSync : ∀ fn sd, lookupDeclShape p fn = some sd → (sm.lookupShape fn).isSome = true)
    (hstepSlotSync : ∀ fn st, lookupDeclStep p fn = some st → (sm.lookupShape fn).isNone = true)
    (exprFuel : Nat) (tick : BitVec 128) :
    ∀ (items : List WorldItem) (declEnv coreEnv : Env) (mem : Mem) (declEnv' : Env) (mem' : Mem),
      mem.WFLayout L →
      items.all (fun it => match it with | .dynamicsDecl d => dynStmtsNoReservedVars d.body | _ => true) = true →
      items.all (fun it => match it with | .dynamicsDecl d => dynStmtsDirectLowerable sm d.body | _ => true) = true →
      envSubUser declEnv coreEnv →
      envLookup coreEnv "__tick" = some (.scalar tick) →
      evalDeclWorldItems p sm exprFuel tick declEnv mem items = some (declEnv', mem') →
      mem'.WFLayout L ∧
      ∃ f coreEnv' c,
        evalStmt (buildLoweredCoreProg L sm p) f .step (stepSlicesOf L) coreEnv mem (lowerWorldItems L sm items) =
          some (coreEnv', mem', c, .normal) ∧
        envSubUser declEnv' coreEnv' ∧
        envLookup coreEnv' "__tick" = some (.scalar tick)
  | [], declEnv, coreEnv, mem, declEnv', mem', hwf, _, _, hsub, htick, hev => by
      simp only [evalDeclWorldItems, Option.some.injEq, Prod.mk.injEq] at hev
      obtain ⟨rfl, rfl⟩ := hev
      exact ⟨hwf, 1, coreEnv, 0, by simp [lowerWorldItems, evalStmt], hsub, htick⟩
  | it :: rest, declEnv, coreEnv, mem, declEnv', mem', hwf, hnr, hdir, hsub, htick, hev => by
      simp only [List.all_cons, Bool.and_eq_true] at hnr hdir
      cases it with
      | dynamicsDecl d =>
          simp only [evalDeclWorldItems] at hev
          cases hcc : evalDeclClockCond sm tick mem d.clk with
          | none => simp [hcc] at hev
          | some cv =>
              simp only [hcc] at hev
              obtain ⟨ccov, hcondE⟩ := evalExpr_lowerClockCondExpr L hL sm coreEnv mem hwf tick htick d.clk cv hcc
              by_cases hcv0 : cv = 0
              · simp only [hcv0, ↓reduceIte] at hev
                rw [hcv0] at hcondE
                have hskip : evalStmt (buildLoweredCoreProg L sm p) 1 .step (stepSlicesOf L) coreEnv mem .skip =
                    some (coreEnv, mem, 0, .normal) := by simp [evalStmt]
                have hif := evalStmt_if_false_eq (buildLoweredCoreProg L sm p) 1 .step (stepSlicesOf L) coreEnv coreEnv mem mem
                  (lowerClockCondExpr sm d.clk)
                  (if dynStmtsNeedsSnapshot d.body then .seq (lowerCopyStateToScratch L (sm.usedStateBytes / 4)) (lowerDynStmts L sm d.body)
                   else lowerDynStmts L sm d.body)
                  .skip ccov 0 .normal hcondE hskip
                obtain ⟨hwf2, f2, env2, c2, hs2, hsub2, htick2⟩ :=
                  evalStmt_lowerWorldItems_sound L hL p sm hnd hnoRes hsnLt hshapesNoShadow hstepsOk
                    hshapeSlotSync hstepSlotSync exprFuel tick rest declEnv coreEnv mem declEnv' mem'
                    hwf hnr.2 hdir.2 hsub htick hev
                obtain ⟨ftot, ctot, htot⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) coreEnv coreEnv env2 mem mem mem' 2 f2 _ c2 _ _ .normal hif hs2
                exact ⟨hwf2, ftot, env2, ctot, htot, hsub2, htick2⟩
              · simp only [hcv0, ↓reduceIte] at hev
                have hSnap : ∀ (mSnap : Mem),
                    (if dynStmtsNeedsSnapshot d.body then evalDeclCopyStateToScratch (sm.usedStateBytes / 4) 0 mem else some mem) = some mSnap →
                    mSnap.WFLayout L ∧
                    ∃ fSn envSn cSn,
                      evalStmt (buildLoweredCoreProg L sm p) fSn .step (stepSlicesOf L) coreEnv mem
                        (if dynStmtsNeedsSnapshot d.body then lowerCopyStateToScratch L (sm.usedStateBytes / 4) else .skip) =
                        some (envSn, mSnap, cSn, .normal) ∧
                      envSubUser declEnv envSn ∧
                      envLookup envSn "__tick" = some (.scalar tick) := by
                  intro mSnap hmS
                  by_cases hsn : dynStmtsNeedsSnapshot d.body = true
                  · simp only [hsn, ↓reduceIte] at hmS ⊢
                    obtain ⟨fS, envS, cS, hsS, hprS⟩ :=
                      evalStmt_lowerCopyStateToScratch_sound L (buildLoweredCoreProg L sm p) (sm.usedStateBytes / 4) hsnLt coreEnv mem mSnap hwf hmS
                    refine ⟨evalDeclCopyStateToScratch_WF L _ 0 mem mSnap hwf hmS, fS, envS, cS, hsS, ?_, ?_⟩
                    · intro u vu hu hlu
                      rw [hprS u (fun h => by rw [h] at hu; cases hu)]; exact hsub u vu hu hlu
                    · rw [hprS "__tick" (by decide), htick]
                  · have hsnF := Bool.eq_false_iff.mpr hsn
                    simp only [hsnF, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hmS ⊢
                    subst hmS
                    exact ⟨hwf, 1, coreEnv, 0, by simp [evalStmt], hsub, htick⟩
                cases hmS : (if dynStmtsNeedsSnapshot d.body then evalDeclCopyStateToScratch (sm.usedStateBytes / 4) 0 mem else some mem) with
                | none => simp [hmS] at hev
                | some mSnap =>
                    simp only [hmS] at hev
                    cases hbd : evalDeclDynStmts p sm exprFuel declEnv mSnap d.body with
                    | none => simp [hbd] at hev
                    | some pr =>
                        simp only [hbd] at hev
                        obtain ⟨hwfS, fSn, envSn, cSn, hsSn, hsubSn, htickSn⟩ := hSnap mSnap hmS
                        obtain ⟨hwf1, f1, env1, c1, hs1, hsub1, htick1⟩ :=
                          evalStmt_lowerDynStmts_sound L hL p sm hnd hnoRes hshapesNoShadow hstepsOk
                            hshapeSlotSync hstepSlotSync exprFuel d.body declEnv envSn mSnap pr.1 pr.2 hwfS hnr.1 hdir.1 hsubSn hbd
                        have hInner : ∃ fIn cIn,
                            evalStmt (buildLoweredCoreProg L sm p) fIn .step (stepSlicesOf L) coreEnv mem
                              (if dynStmtsNeedsSnapshot d.body then
                                .seq (lowerCopyStateToScratch L (sm.usedStateBytes / 4)) (lowerDynStmts L sm d.body)
                               else lowerDynStmts L sm d.body) =
                              some (env1, pr.2, cIn, .normal) := by
                          by_cases hsn : dynStmtsNeedsSnapshot d.body = true
                          · simp only [hsn, ↓reduceIte] at hsSn ⊢
                            exact evalStmt_seq_combine _ .step (stepSlicesOf L) coreEnv envSn env1 mem mSnap pr.2 fSn f1 cSn c1 _ _ .normal hsSn hs1
                          · have hsnF := Bool.eq_false_iff.mpr hsn
                            simp only [hsnF, Bool.false_eq_true, ↓reduceIte] at hsSn ⊢
                            have hEq : envSn = coreEnv ∧ mSnap = mem := by
                              simp only [hsnF, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hmS
                              cases fSn with
                              | zero => simp [evalStmt] at hsSn
                              | succ _ => simp [evalStmt] at hsSn; exact ⟨hsSn.1.symm, hmS.symm⟩
                            rw [hEq.1, hEq.2] at hs1
                            exact ⟨f1, c1, hs1⟩
                        obtain ⟨fIn, cIn, hsIn⟩ := hInner
                        have hif := evalStmt_if_true_eq (buildLoweredCoreProg L sm p) fIn .step (stepSlicesOf L) coreEnv env1 mem pr.2
                          (lowerClockCondExpr sm d.clk) _ .skip cv ccov cIn .normal hcondE hcv0 hsIn
                        obtain ⟨hwf2, f2, env2, c2, hs2, hsub2, htick2⟩ :=
                          evalStmt_lowerWorldItems_sound L hL p sm hnd hnoRes hsnLt hshapesNoShadow hstepsOk
                            hshapeSlotSync hstepSlotSync exprFuel tick rest pr.1 env1 pr.2 declEnv' mem'
                            hwf1 hnr.2 hdir.2 hsub1 (htick1.trans htickSn) hev
                        obtain ⟨ftot, ctot, htot⟩ := evalStmt_seq_combine _ .step (stepSlicesOf L) coreEnv env1 env2 mem pr.2 mem' (fIn + 1) f2 _ c2 _ _ .normal hif hs2
                        exact ⟨hwf2, ftot, env2, ctot, htot, hsub2, htick2⟩
      | indexDecl _ | entityDecl _ | fieldDecl _ | clockDecl _
      | typeDecl _ | poolDecl _ | channelDecl _ | shapeDecl _ | cortexDecl _
      | stepDecl _ | lawDecl _ | probeDecl _ | tuneDecl _ | testDecl _ | bundleDecl _ =>
          exact evalStmt_lowerWorldItems_sound L hL p sm hnd hnoRes hsnLt hshapesNoShadow hstepsOk
            hshapeSlotSync hstepSlotSync exprFuel tick rest declEnv coreEnv mem declEnv' mem'
            hwf hnr.2 hdir.2 hsub htick hev

/-- Helper: extracting the certified invariants from `lowerDecl p = some res`. -/
private theorem lowerDecl_facts (p : DeclProg) (res : DeclLowerResult)
    (hlow : lowerDecl p = some res) :
    checkDeclProg p = true ∧
    noReservedTempNames p = true ∧
    layoutOfDecl p = some (res.layout, res.slotMap) ∧
    checkProgLowerable res.slotMap p = true ∧
    res.core = buildLoweredCoreProg res.layout res.slotMap p ∧
    compileWgslLayout res.layout res.core = some res.wgsl ∧
    res.layout.valid = true ∧
    runtimeProgOkBoolLayout res.layout res.core = true := by
  unfold lowerDecl at hlow
  by_cases h1 : (!checkDeclProg p || !noReservedTempNames p) = true
  · simp [h1] at hlow
  · have h1f := Bool.eq_false_iff.mpr h1
    simp only [h1f, Bool.false_eq_true, ↓reduceIte] at hlow
    have ⟨hchk, hnr⟩ : checkDeclProg p = true ∧ noReservedTempNames p = true := by
      simp only [Bool.or_eq_false_iff, Bool.not_eq_false'] at h1f; exact h1f
    cases hbe : buildDeclEnv p with
    | none => simp [hbe] at hlow
    | some env =>
        cases hlo : layoutOfDecl p with
        | none => simp [hbe, hlo] at hlow
        | some pr =>
            rcases pr with ⟨L, sm⟩
            simp only [hbe, hlo] at hlow
            by_cases hpl : (!checkProgLowerable sm p) = true
            · simp [hpl] at hlow
            · have hplf := Bool.eq_false_iff.mpr hpl
              simp only [hplf, Bool.false_eq_true, ↓reduceIte] at hlow
              have hplT : checkProgLowerable sm p = true := by simp at hplf; exact hplf
              cases hwg : compileWgslLayout L (buildLoweredCoreProg L sm p) with
              | none => simp [hwg] at hlow
              | some wgsl =>
                  simp only [hwg, Option.some.injEq] at hlow
                  subst hlow
                  have hcond : (L.valid && runtimeProgOkBoolLayout L (buildLoweredCoreProg L sm p)) = true := by
                    unfold compileWgslLayout at hwg
                    cases hc : (L.valid && runtimeProgOkBoolLayout L (buildLoweredCoreProg L sm p))
                    · simp [hc] at hwg
                    · rfl
                  have ⟨hLv, hokB⟩ := (Bool.and_eq_true _ _).mp hcond
                  exact ⟨hchk, hnr, rfl, hplT, rfl, hwg, hLv, hokB⟩

private theorem runtimeProgOkBoolLayout_checkProg (L : MemoryLayout) (prog : CoreProg)
    (hok : runtimeProgOkBoolLayout L prog = true) : checkProg prog = true := by
  unfold runtimeProgOkBoolLayout at hok
  simp only [Bool.and_eq_true] at hok; exact hok.1.1.1.1

private theorem runtimeProgOkBoolLayout_noDup (L : MemoryLayout) (prog : CoreProg)
    (hok : runtimeProgOkBoolLayout L prog = true) : listNoDup (prog.fns.map CoreFn.name) = true := by
  unfold runtimeProgOkBoolLayout at hok
  simp only [Bool.and_eq_true] at hok; exact hok.1.1.2

/-- **Phase 24 Theorem 2 (`declLower_preserves_semantics`)**:
    For ANY declarative world `p : DeclProg` accepted by `lowerDecl p = some res` and satisfying
    `progDirectLowerable res.slotMap p = true`, and ANY well-formed initial memory `mem`,
    if the compiler-temp-free reference operational semantics `evalDeclStep p mem = some (m2, ret)`
    terminates (including genuine `.call` invocations to `shape_*` and `step_*`, exact wrapping
    32-bit `shear +=` & `flux`, `prev` snapshotting, `pool`, `channel`, and `when` clocks),
    then there exists a fuel `fuel : Nat` such that the lowered `CoreProg` `step_world`
    evaluates to the **EXACT SAME memory `m2`** (and hence identical `stateHash`) and the
    **EXACT SAME return value `Val.scalar ret`**! -/
theorem declLower_preserves_semantics (p : DeclProg) (res : DeclLowerResult)
    (hlow : lowerDecl p = some res)
    (hdir : progDirectLowerable res.slotMap p = true)
    (mem m2 : Mem) (ret : BitVec 128) (hwf : mem.WFLayout res.layout)
    (hev : evalDeclStep p mem = some (m2, ret)) :
    ∃ fuel cov,
      evalStep res.core "step_world" mem fuel = some (m2, cov, Val.scalar ret) ∧
      stateHash m2 = stateHash m2 := by
  obtain ⟨_, hnoRes, hlo, _, hcoreEq, _, hLv, hokB⟩ := lowerDecl_facts p res hlow
  have hnd : listNoDup ((buildLoweredCoreProg res.layout res.slotMap p).fns.map CoreFn.name) = true := by
    rw [← hcoreEq]; exact runtimeProgOkBoolLayout_noDup res.layout res.core hokB
  have hdir' := hdir
  unfold progDirectLowerable at hdir'
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at hdir'
  have hsnLt : res.slotMap.usedStateBytes / 4 < 2147483648 := hdir'.1
  have hshapesNoShadow : p.items.all (fun it => match it with | .shapeDecl d => d.lets.all (fun pr => pr.1 != d.paramName) | _ => true) = true := by
    refine List.all_eq_true.mpr fun it hit => ?_
    cases it with
    | shapeDecl d =>
        have h := hdir'.2 (.shapeDecl d) hit; simp only [Bool.and_eq_true] at h; exact h.2
    | _ => rfl
  have hstepsOk : p.items.all (fun it => match it with | .stepDecl d => listNoDup (d.params.map Prod.fst) && exprNoMemLoads d.body && exprDirectLowerable res.slotMap d.body | _ => true) = true := by
    refine List.all_eq_true.mpr fun it hit => ?_
    cases it with
    | stepDecl d =>
        have h := hdir'.2 (.stepDecl d) hit; simp only [Bool.and_eq_true] at h
        exact (Bool.and_eq_true _ _).mpr ⟨(Bool.and_eq_true _ _).mpr ⟨h.1.1.2, h.1.2⟩, h.2⟩
    | _ => rfl
  have hshapeSlotSync : ∀ fn sd, lookupDeclShape p fn = some sd → (res.slotMap.lookupShape fn).isSome = true := by
    intro fn sd hsd
    have hit := shapeDecl_in_items_of_lookup p fn sd hsd
    have hnm := evalDeclShape_lookup_name p fn sd hsd
    have h := hdir'.2 (.shapeDecl sd) hit; simp only [Bool.and_eq_true] at h
    rw [← hnm]; exact h.1
  have hstepSlotSync : ∀ fn st, lookupDeclStep p fn = some st → (res.slotMap.lookupShape fn).isNone = true := by
    intro fn st hst
    have hit := stepDecl_in_items_of_lookup p fn st hst
    have hnm := evalDeclStep_lookup_name p fn st hst
    have h := hdir'.2 (.stepDecl st) hit; simp only [Bool.and_eq_true] at h
    rw [← hnm]; exact h.1.1.1
  have hdynNoRes : p.items.all (fun it => match it with | .dynamicsDecl d => dynStmtsNoReservedVars d.body | _ => true) = true := by
    unfold noReservedTempNames at hnoRes
    simp only [Bool.and_eq_true, List.all_eq_true] at hnoRes
    refine List.all_eq_true.mpr fun it hit => ?_
    cases it with
    | dynamicsDecl d =>
        have h := hnoRes.2 (.dynamicsDecl d) hit; simp only [Bool.and_eq_true] at h; exact h.2
    | _ => rfl
  have hdynDir : p.items.all (fun it => match it with | .dynamicsDecl d => dynStmtsDirectLowerable res.slotMap d.body | _ => true) = true := by
    refine List.all_eq_true.mpr fun it hit => ?_
    cases it with
    | dynamicsDecl d => exact hdir'.2 (.dynamicsDecl d) hit
    | _ => rfl
  unfold evalDeclStep at hev
  rw [hlo] at hev
  cases ht : declReadI32 mem .state 0 with
  | none => simp [ht] at hev
  | some tick =>
      simp only [ht] at hev
      cases hwi : evalDeclWorldItems p res.slotMap defaultDeclExprFuel tick [] mem p.items with
      | none => simp [hwi] at hev
      | some pr =>
          simp only [hwi] at hev
          let nextTick := (evalBinop .i32 .add tick (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1
          cases hwt : declWriteI32 pr.2 .state 0 nextTick with
          | none => simp only [nextTick] at hwt; simp only [hwt, Option.map_none] at hev; cases hev
          | some mFinal =>
              simp only [nextTick] at hwt
              simp only [hwt, Option.map_some, Option.some.injEq, Prod.mk.injEq] at hev
              obtain ⟨rfl, rfl⟩ := hev
              let swFn := lowerDynamics res.layout res.slotMap p
              have hmemSw : swFn ∈ (buildLoweredCoreProg res.layout res.slotMap p).fns := by
                simp [buildLoweredCoreProg, swFn]
              have hluSw : lookupFn (buildLoweredCoreProg res.layout res.slotMap p) "step_world" = some swFn := by
                have hnm : swFn.name = "step_world" := rfl
                rw [← hnm]; exact lookupFn_of_mem_nodup _ swFn hnd hmemSw
              let env0 := envInit swFn []
              have hldTick := evalExpr_loadAtLit res.layout hLv env0 mem hwf .state 0 tick ht
              have hassTick := evalStmt_assign_eq (buildLoweredCoreProg res.layout res.slotMap p) 0 .step (stepSlicesOf res.layout) env0 mem "__tick" _ (.scalar tick) 0 hldTick
              let env1 := envSet env0 "__tick" (.scalar tick)
              have hsub1 : envSubUser [] env1 := fun _ _ _ h => by simp [envLookup] at h
              obtain ⟨hwf1, fw, env2, cw, hsw, _, htick2⟩ :=
                evalStmt_lowerWorldItems_sound res.layout hLv p res.slotMap hnd hnoRes hsnLt
                  hshapesNoShadow hstepsOk hshapeSlotSync hstepSlotSync defaultDeclExprFuel tick
                  p.items [] env1 mem pr.1 pr.2 hwf hdynNoRes hdynDir hsub1 (envLookup_set_self _ _ _) hwi
              have h1Bv : (1 : BitVec 128) = BitVec.ofNat 128 1 := rfl
              have hntE : evalExpr .step (stepSlicesOf res.layout) env2 pr.2 (.binop .i32 .add (.var "__tick") (.lit .i32 1)) =
                  some (.scalar nextTick, 0 ||| 0 ||| (evalBinop .i32 .add tick (Val.maskToWidth 32 (BitVec.ofNat 128 1))).2) := by
                simp only [evalExpr, htick2, val_ofTy_i32, h1Bv, Option.map_some, scalarOf, nextTick]
              have hassNT := evalStmt_assign_eq (buildLoweredCoreProg res.layout res.slotMap p) 0 .step (stepSlicesOf res.layout) env2 pr.2 "__next_tick" _ (.scalar nextTick) _ hntE
              let env3 := envSet env2 "__next_tick" (.scalar nextTick)
              have hlNT : envLookup env3 "__next_tick" = some (.scalar nextTick) := envLookup_set_self _ _ _
              have hstNT := evalStmt_storeAtLit res.layout hLv (buildLoweredCoreProg res.layout res.slotMap p) env3 pr.2 mFinal hwf1 .state (Or.inl rfl) 0 (.var "__next_tick") nextTick 0 (by simp [evalExpr, hlNT]) hwt
              have hretS := evalStmt_return_eq (buildLoweredCoreProg res.layout res.slotMap p) 0 .step (stepSlicesOf res.layout) env3 mFinal (.var "__next_tick") (.scalar nextTick) 0 (by simp [evalExpr, hlNT])
              obtain ⟨f45, c45, hs45⟩ := evalStmt_seq_combine _ .step (stepSlicesOf res.layout) env3 env3 env3 pr.2 mFinal mFinal 1 1 _ 0 _ _ (.returnF (.scalar nextTick)) hstNT hretS
              obtain ⟨f35, c35, hs35⟩ := evalStmt_seq_combine _ .step (stepSlicesOf res.layout) env2 env3 env3 pr.2 pr.2 mFinal 1 f45 _ c45 _ _ (.returnF (.scalar nextTick)) hassNT hs45
              obtain ⟨f25, c25, hs25⟩ := evalStmt_seq_combine _ .step (stepSlicesOf res.layout) env1 env2 env3 mem pr.2 mFinal fw f35 cw c35 _ _ (.returnF (.scalar nextTick)) hsw hs35
              obtain ⟨ftot, ctot, htot⟩ := evalStmt_seq_combine _ .step (stepSlicesOf res.layout) env0 env1 env3 mem mem mFinal 1 f25 0 c25 _ _ (.returnF (.scalar nextTick)) hassTick hs25
              refine ⟨ftot, ctot, ?_, rfl⟩
              rw [hcoreEq]
              unfold evalStep
              rw [hluSw]
              have h0Eq : BitVec.ofNat 128 0 = (0 : BitVec 128) := rfl
              dsimp only [env0, swFn, lowerDynamics, stateSliceOf, segSizeOf] at htot ⊢
              rw [h0Eq] at htot
              rw [htot]

/-! ## 5. `declLower_laws_noninterfering` (Zero Redundant Hypotheses, Supports Nested Pure Calls) -/

private theorem canWrite_false_of_kindLe (caller callee : FnKind) (seg : Segment)
    (hle : kindLe caller callee = true) (hno : canWrite caller seg = false) :
    canWrite callee seg = false := by
  cases caller <;> cases callee <;> cases seg <;> simp_all [kindLe, allSegments, canWrite, canAccess]

private theorem evalStmt_preserves_nonwritable (prog : CoreProg) (hchkP : checkProg prog = true)
    (seg : Segment) :
    ∀ fuel : Nat,
      (∀ kind slices chkSlices sc retTy bk env mem stmt env' mem' c fl,
        canWrite kind seg = false →
        checkStmt prog kind chkSlices sc retTy bk stmt = true →
        evalStmt prog fuel kind slices env mem stmt = some (env', mem', c, fl) →
        getSeg mem' seg = getSeg mem seg) ∧
      (∀ kind slices chkSlices sc retTy bk cnt env mem cond body env' mem' c fl,
        canWrite kind seg = false →
        checkStmt prog kind chkSlices sc retTy bk body = true →
        evalWhile prog fuel kind slices cnt env mem cond body = some (env', mem', c, fl) →
        getSeg mem' seg = getSeg mem seg) := by
  intro fuel
  induction fuel with
  | zero =>
      constructor
      · intro _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ he; simp [evalStmt] at he
      · intro _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ he; simp [evalWhile] at he
  | succ f ih =>
      constructor
      · intro kind slices chkSlices sc retTy bk env mem stmt env' mem' c fl hnw hchk he
        cases stmt with
        | skip => simp [evalStmt] at he; obtain ⟨_, rfl, _, _⟩ := he; rfl
        | breakStmt => simp [evalStmt] at he; obtain ⟨_, rfl, _, _⟩ := he; rfl
        | assign _ e =>
            simp only [evalStmt] at he
            cases hx : evalExpr kind slices env mem e with
            | none => simp [hx] at he
            | some pr => simp [hx] at he; obtain ⟨_, rfl, _, _⟩ := he; rfl
        | returnStmt e =>
            simp only [evalStmt] at he
            cases hx : evalExpr kind slices env mem e with
            | none => simp [hx] at he
            | some pr => simp [hx] at he; obtain ⟨_, rfl, _, _⟩ := he; rfl
        | bakeLut _ _ => simp [evalStmt] at he; obtain ⟨_, rfl, _, _⟩ := he; rfl
        | assignComptime _ fn args =>
            simp only [checkStmt, Bool.and_eq_true] at hchk
            simp only [evalStmt] at he
            cases hlu : lookupFn prog fn with
            | none => simp [hlu] at he
            | some callee =>
                simp only [hlu, Bool.and_eq_true] at hchk
                simp only [hlu] at he
                have hmemC : callee ∈ prog.fns := List.mem_of_find?_eq_some hlu
                have hnwC : canWrite callee.kind seg = false :=
                  canWrite_false_of_kindLe kind callee.kind seg hchk.2.1.1.2 hnw
                have hchkC := (checkProg_body hchkP hmemC).2
                by_cases hct : callee.isComptime = false
                · simp [hct] at he
                · simp only [hct] at he
                  cases ha : evalExprList kind slices env mem args with
                  | none => simp [ha] at he
                  | some pa =>
                      simp only [ha] at he
                      cases hb : evalStmt prog f callee.kind (callee.slices ++ slices) (envInit callee pa.1) mem callee.body with
                      | none => simp [hb] at he
                      | some rb =>
                          rcases rb with ⟨e2, m2, c2, fl2⟩
                          have h2 := ih.1 callee.kind (callee.slices ++ slices) callee.slices (callee.params ++ callee.locals) callee.retTy
                            (callee.isComptime || decide (callee.kind = .init)) (envInit callee pa.1) mem callee.body
                            e2 m2 c2 fl2 hnwC hchkC hb
                          cases fl2 with
                          | breakF => simp [hb] at he
                          | normal | returnF _ =>
                              simp only [hb] at he
                              have hEq := Option.some.inj he
                              have hm : m2 = mem' := congrArg (fun x => x.2.1) hEq
                              subst hm; exact h2
        | comptimeFor var lo hi body =>
            simp only [checkStmt, Bool.and_eq_true] at hchk
            simp only [evalStmt] at he
            have hchkLoop : checkStmt prog kind chkSlices ((var, .i64) :: sc) retTy (bk && !containsOuterBreak body)
                (.seq body (.assign var (.binop .i64 .add (.var var) (.lit .i64 1)))) = true := by
              simp [checkStmt, hchk.2, scopeHas, scopeTy, typeOfExpr, checkExpr, Ty.isScalar]
            exact ih.2 kind slices chkSlices ((var, .i64) :: sc) retTy (bk && !containsOuterBreak body) 0
              (envSet env var (.scalar (BitVec.ofNat 128 lo))) mem
              (.binop .i64 .lt (.var var) (.lit .i64 (BitVec.ofNat 128 hi)))
              (.seq body (.assign var (.binop .i64 .add (.var var) (.lit .i64 1))))
              env' mem' c fl hnw hchkLoop he
        | store sl idx ty val =>
            simp only [evalStmt] at he
            cases hi : evalExpr kind slices env mem idx with
            | none => simp [hi] at he
            | some pi =>
                cases hv : evalExpr kind slices env mem val with
                | none => simp [hi, hv] at he
                | some pv =>
                    simp only [hi, hv] at he
                    cases hsi : scalarOf pi.1 with
                    | none => simp [hsi] at he
                    | some bi =>
                        cases hsv : scalarOf pv.1 with
                        | none => simp [hsi, hsv] at he
                        | some bv =>
                            simp only [hsi, hsv] at he
                            by_cases hb : bi.toNat + ty.sizeOf ≤ sl.len
                            · simp only [hb, ↓reduceIte] at he
                              cases hst : storeBytes kind mem { sl with off := sl.off + bi.toNat, len := ty.sizeOf } (encodeScalar ty bv) (slices.filter (fun o => !(o == sl))) with
                              | none => simp [hst] at he
                              | some m2 =>
                                  simp only [hst, Option.some.injEq, Prod.mk.injEq] at he
                                  obtain ⟨_, rfl, _, _⟩ := he
                                  unfold storeBytes storeBytesDisjoint at hst
                                  by_cases hcw : canWrite kind sl.seg = true
                                  · have hne : sl.seg ≠ seg := fun h => by rw [h, hnw] at hcw; cases hcw
                                    split at hst
                                    · cases hst; exact writeSegBytes_other_seg (s := { sl with off := sl.off + bi.toNat, len := ty.sizeOf }) hne _
                                    · cases hst
                                  · have hcwF := Bool.eq_false_iff.mpr hcw
                                    simp [hcwF] at hst
                            · simp [hb] at he
        | seq a b =>
            simp only [checkStmt, Bool.and_eq_true] at hchk
            simp only [evalStmt] at he
            cases ha : evalStmt prog f kind slices env mem a with
            | none => simp [ha] at he
            | some ra =>
                rcases ra with ⟨e1, m1, c1, fl1⟩
                have h1 := ih.1 kind slices chkSlices sc retTy bk env mem a e1 m1 c1 fl1 hnw hchk.1 ha
                cases fl1 with
                | normal =>
                    simp only [ha] at he
                    cases hb : evalStmt prog f kind slices e1 m1 b with
                    | none => simp [hb] at he
                    | some rb =>
                        rcases rb with ⟨e2, m2, c2, fl2⟩
                        simp only [hb, Option.some.injEq, Prod.mk.injEq] at he
                        obtain ⟨_, rfl, _, _⟩ := he
                        exact (ih.1 kind slices chkSlices sc retTy bk e1 m1 b e2 m2 c2 fl2 hnw hchk.2 hb).trans h1
                | breakF | returnF _ =>
                    simp only [ha, Option.some.injEq, Prod.mk.injEq] at he
                    obtain ⟨_, rfl, _, _⟩ := he; exact h1
        | ifStmt cond t e =>
            simp only [checkStmt, Bool.and_eq_true] at hchk
            simp only [evalStmt] at he
            cases hc : evalExpr kind slices env mem cond with
            | none => simp [hc] at he
            | some pc =>
                cases hsc : scalarOf pc.1 with
                | none => simp [hc, hsc] at he
                | some bc =>
                    simp only [hc, hsc] at he
                    by_cases h0 : bc = 0
                    · simp only [h0, ↓reduceIte] at he
                      cases hfe : evalStmt prog f kind slices env mem e with
                      | none => simp [hfe] at he
                      | some re =>
                          rcases re with ⟨e1, m1, c1, fl1⟩
                          simp only [hfe, Option.some.injEq, Prod.mk.injEq] at he
                          obtain ⟨_, rfl, _, _⟩ := he
                          exact ih.1 kind slices chkSlices sc retTy false env mem e e1 m1 c1 fl1 hnw hchk.2 hfe
                    · simp only [h0, ↓reduceIte] at he
                      cases ht : evalStmt prog f kind slices env mem t with
                      | none => simp [ht] at he
                      | some rt =>
                          rcases rt with ⟨e1, m1, c1, fl1⟩
                          simp only [ht, Option.some.injEq, Prod.mk.injEq] at he
                          obtain ⟨_, rfl, _, _⟩ := he
                          exact ih.1 kind slices chkSlices sc retTy false env mem t e1 m1 c1 fl1 hnw hchk.1.2 ht
        | whileStmt cond body =>
            simp only [checkStmt, Bool.and_eq_true] at hchk
            simp only [evalStmt] at he
            exact ih.2 kind slices chkSlices sc retTy false 0 env mem cond body env' mem' c fl hnw hchk.2 he
        | matchStmt s arms d =>
            simp only [checkStmt, Bool.and_eq_true] at hchk
            simp only [evalStmt] at he
            cases hs : evalExpr kind slices env mem s with
            | none => simp [hs] at he
            | some ps =>
                simp only [hs] at he
                have hArmStep : ∀ tag : Nat,
                    (match findArm arms tag with
                     | some ab => match evalStmt prog f kind slices env mem ab with
                         | none => none | some (e2, m2, c2, fl2) => some (e2, m2, ps.2 ||| c2 ||| covMatch, fl2)
                     | none => match evalStmt prog f kind slices env mem d with
                         | none => none | some (e2, m2, c2, fl2) => some (e2, m2, ps.2 ||| c2 ||| covMatchDefault, fl2)) = some (env', mem', c, fl) →
                    getSeg mem' seg = getSeg mem seg := by
                  intro tag harm
                  cases hf : findArm arms tag with
                  | some ab =>
                      rw [hf] at harm
                      have hchkB := checkArmList_findArm prog kind chkSlices sc retTy false arms tag ab hf hchk.1.2
                      cases hb : evalStmt prog f kind slices env mem ab with
                      | none => simp [hb] at harm
                      | some rb =>
                          rcases rb with ⟨e1, m1, c1, fl1⟩
                          simp only [hb, Option.some.injEq, Prod.mk.injEq] at harm
                          obtain ⟨_, rfl, _, _⟩ := harm
                          exact ih.1 kind slices chkSlices sc retTy false env mem ab e1 m1 c1 fl1 hnw hchkB hb
                  | none =>
                      rw [hf] at harm
                      cases hd : evalStmt prog f kind slices env mem d with
                      | none => simp [hd] at harm
                      | some rd =>
                          rcases rd with ⟨e1, m1, c1, fl1⟩
                          simp only [hd, Option.some.injEq, Prod.mk.injEq] at harm
                          obtain ⟨_, rfl, _, _⟩ := harm
                          exact ih.1 kind slices chkSlices sc retTy false env mem d e1 m1 c1 fl1 hnw hchk.2 hd
                cases hps1 : ps.1 with
                | enumVal tag _ => rw [hps1] at he; exact hArmStep tag he
                | scalar b => rw [hps1] at he; exact hArmStep b.toNat he
                | structVal _ => rw [hps1] at he; simp at he
                | voidVal => rw [hps1] at he; simp at he
        | catchBreak body onBreak =>
            simp only [checkStmt, Bool.and_eq_true] at hchk
            simp only [evalStmt] at he
            cases hb : evalStmt prog f kind slices env mem body with
            | none => simp [hb] at he
            | some rb =>
                rcases rb with ⟨e1, m1, c1, fl1⟩
                have h1 := ih.1 kind slices chkSlices sc retTy false env mem body e1 m1 c1 fl1 hnw hchk.1 hb
                cases fl1 with
                | breakF =>
                    simp only [hb] at he
                    cases ho : evalStmt prog f kind slices e1 m1 onBreak with
                    | none => simp [ho] at he
                    | some ro =>
                        rcases ro with ⟨e2, m2, c2, fl2⟩
                        simp only [ho, Option.some.injEq, Prod.mk.injEq] at he
                        obtain ⟨_, rfl, _, _⟩ := he
                        exact (ih.1 kind slices chkSlices sc retTy false e1 m1 onBreak e2 m2 c2 fl2 hnw hchk.2 ho).trans h1
                | normal | returnF _ =>
                    simp only [hb, Option.some.injEq, Prod.mk.injEq] at he
                    obtain ⟨_, rfl, _, _⟩ := he; exact h1
        | callStmt fn args res =>
            simp only [checkStmt] at hchk
            simp only [evalStmt] at he
            cases hlu : lookupFn prog fn with
            | none => simp [hlu] at he
            | some callee =>
                simp only [hlu, Bool.and_eq_true] at hchk
                simp only [hlu] at he
                have hmemC : callee ∈ prog.fns := List.mem_of_find?_eq_some hlu
                have hnwC : canWrite callee.kind seg = false :=
                  canWrite_false_of_kindLe kind callee.kind seg hchk.1.1.2 hnw
                have hchkC := (checkProg_body hchkP hmemC).2
                cases ha : evalExprList kind slices env mem args with
                | none => simp [ha] at he
                | some pa =>
                    simp only [ha] at he
                    cases hb : evalStmt prog f callee.kind (callee.slices ++ slices) (envInit callee pa.1) mem callee.body with
                    | none => simp [hb] at he
                    | some rb =>
                        rcases rb with ⟨e2, m2, c2, fl2⟩
                        have h2 := ih.1 callee.kind (callee.slices ++ slices) callee.slices (callee.params ++ callee.locals) callee.retTy
                          (callee.isComptime || decide (callee.kind = .init)) (envInit callee pa.1) mem callee.body
                          e2 m2 c2 fl2 hnwC hchkC hb
                        cases fl2 with
                        | breakF => simp [hb] at he
                        | normal | returnF _ =>
                            simp only [hb, Option.some.injEq, Prod.mk.injEq] at he
                            obtain ⟨_, rfl, _, _⟩ := he; exact h2
      · intro kind slices chkSlices sc retTy bk cnt env mem cond body env' mem' c fl hnw hchk he
        simp only [evalWhile] at he
        cases hc : evalExpr kind slices env mem cond with
        | none => simp [hc] at he
        | some pc =>
            cases hsc : scalarOf pc.1 with
            | none => simp [hc, hsc] at he
            | some bc =>
                simp only [hc, hsc] at he
                by_cases h0 : bc = 0
                · simp only [h0, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at he
                  obtain ⟨_, rfl, _, _⟩ := he; rfl
                · simp only [h0, ↓reduceIte] at he
                  cases hb : evalStmt prog f kind slices env mem body with
                  | none => simp [hb] at he
                  | some rb =>
                      rcases rb with ⟨e1, m1, c1, fl1⟩
                      have h1 := ih.1 kind slices chkSlices sc retTy bk env mem body e1 m1 c1 fl1 hnw hchk hb
                      cases fl1 with
                      | normal =>
                          simp only [hb] at he
                          cases hw : evalWhile prog f kind slices (cnt + 1) e1 m1 cond body with
                          | none => simp [hw] at he
                          | some rw0 =>
                              rcases rw0 with ⟨e2, m2, c2, fl2⟩
                              simp only [hw, Option.some.injEq, Prod.mk.injEq] at he
                              obtain ⟨_, rfl, _, _⟩ := he
                              exact (ih.2 kind slices chkSlices sc retTy bk (cnt + 1) e1 m1 cond body e2 m2 c2 fl2 hnw hchk hw).trans h1
                      | breakF | returnF _ =>
                          simp only [hb, Option.some.injEq, Prod.mk.injEq] at he
                          obtain ⟨_, rfl, _, _⟩ := he; exact h1

/-- **Phase 24 Theorem 3 (`declLower_laws_noninterfering`)**:
    For ANY declarative world `p : DeclProg` accepted by `lowerDecl p = some res` and ANY
    lowered law (`FnKind.evalFn`) or probe (`FnKind.observe`) function `f ∈ res.core.fns`,
    executing `evalStep res.core f.name mem fuel = some (m2, cov, rv)` (with NO redundant
    `lookupFn` assumption — uniqueness is derived directly from `lowerDecl`!) NEVER mutates
    `state`, `table`, or `input`, laws NEVER mutate `output`, and probes NEVER mutate `evalSeg`
    — EVEN when `f` invokes nested `shape_*` / `step_*` functions via `.callStmt`! -/
theorem declLower_laws_noninterfering (p : DeclProg) (res : DeclLowerResult)
    (hlow : lowerDecl p = some res)
    (f : CoreFn) (hf : f ∈ res.core.fns)
    (hkind : f.kind = .evalFn ∨ f.kind = .observe)
    (fuel : Nat) (mem m2 : Mem) (cov : CovMask) (rv : Val)
    (heval : evalStep res.core f.name mem fuel = some (m2, cov, rv)) :
    m2.state = mem.state ∧ m2.table = mem.table ∧ m2.input = mem.input ∧
    (f.kind = .evalFn → m2.output = mem.output) ∧
    (f.kind = .observe → m2.evalSeg = mem.evalSeg) ∧
    stateHash m2 = stateHash mem := by
  obtain ⟨_, _, _, _, _, _, _, hokB⟩ := lowerDecl_facts p res hlow
  have hchkProg : checkProg res.core = true := runtimeProgOkBoolLayout_checkProg res.layout res.core hokB
  have hnd : listNoDup (res.core.fns.map CoreFn.name) = true := runtimeProgOkBoolLayout_noDup res.layout res.core hokB
  have hlu : lookupFn res.core f.name = some f := lookupFn_of_mem_nodup res.core f hnd hf
  have hchkF := (checkProg_body hchkProg hf).2
  unfold evalStep at heval
  rw [hlu] at heval; dsimp only at heval
  cases hs : evalStmt res.core fuel f.kind f.slices (envInit f []) mem f.body with
  | none => simp [hs] at heval
  | some r =>
      rcases r with ⟨e2, m2', c2, fl2⟩
      cases fl2 with
      | breakF => simp [hs] at heval
      | normal | returnF _ =>
          simp only [hs, Option.some.injEq, Prod.mk.injEq] at heval
          obtain ⟨rfl, _, _⟩ := heval
          have hseg : ∀ seg, canWrite f.kind seg = false → getSeg m2' seg = getSeg mem seg := fun seg hnw =>
            (evalStmt_preserves_nonwritable res.core hchkProg seg fuel).1
              f.kind f.slices f.slices (f.params ++ f.locals) f.retTy (f.isComptime || decide (f.kind = .init))
              (envInit f []) mem f.body e2 m2' c2 _ hnw hchkF hs
          have hst : m2'.state = mem.state := by
            have h := hseg .state (by rcases hkind with h | h <;> rw [h] <;> rfl)
            simpa [getSeg] using h
          have htb : m2'.table = mem.table := by
            have h := hseg .table (by rcases hkind with h | h <;> rw [h] <;> rfl)
            simpa [getSeg] using h
          have hin : m2'.input = mem.input := by
            have h := hseg .input (by rcases hkind with h | h <;> rw [h] <;> rfl)
            simpa [getSeg] using h
          refine ⟨hst, htb, hin, ?_, ?_, by unfold stateHash; simp [getSeg, hst]⟩
          · intro hev; simpa [getSeg] using hseg .output (by rw [hev]; rfl)
          · intro hobs; simpa [getSeg] using hseg .evalSeg (by rw [hobs]; rfl)

/-! ## 6. `extractDeclWgslTaskPhases` & `declLower_wgsl_parity` (Genuinely Bound to `p` & `res`) -/

/-- Build a parallel `WgslWorkgroupTask` phase for a `flux field[u -> v] q` edge transfer
    over `card` edges with neighbor radius `rad` at byte offset `baseOff`.
    Each workgroup emits two wrapping mod-`2^32` `.atomicU32Add` operations matching
    `declWrapSub32`/`declWrapAdd32` via `flux_wrap32_matches_atomicU32Add`. -/
def extractFluxPhaseTasks (baseOff card rad : Nat) : List WgslWorkgroupTask :=
  (List.range card).map fun i =>
    let wU := baseOff / 4 + i % card
    let wV := baseOff / 4 + (i + rad) % card
    let q : BitVec 32 := BitVec.ofNat 32 (i + 1)
    { wgId := i
      ops := [ .atomicU32Add .state wU (0#32 - q), .atomicU32Add .state wV q ] }

/-- Build a parallel `WgslWorkgroupTask` phase for a `shear` (`+=` or `^=`) update over `card`
    cells at byte offset `baseOff` (`atomicU32Add` for `+=`, `atomicU32Xor` for `^=`). -/
def extractShearPhaseTasks (baseOff card : Nat) (op : ShearOp) : List WgslWorkgroupTask :=
  (List.range card).map fun i =>
    let w := baseOff / 4 + i
    let d : BitVec 32 := BitVec.ofNat 32 (i + 1)
    { wgId := i
      ops := [ match op with
               | .addEq => .atomicU32Add .state w d
               | .xorEq => .atomicU32Xor .state w d ] }

-- Extract all parallel WGSL dispatch task phases directly from a `DeclProg`'s `dynamics`
-- blocks and its `DeclSlotMap` (`flux` inside `forEdge`, and `shear` inside `forEach`).
mutual
def extractDynStmtWgslPhases (sm : DeclSlotMap) (loopCard : Option Nat) (edgeInfo : Option (Nat × Nat)) :
    DynStmt → List (List WgslWorkgroupTask)
  | .flux f _ _ _ =>
      match sm.lookupField f, edgeInfo with
      | some fs, some (card, rad) =>
          if card == 0 then [] else [extractFluxPhaseTasks fs.off card rad]
      | _, _ => []
  | .shear tgt op _ =>
      match loopCard with
      | some card =>
          if card == 0 then []
          else match tgt with
            | .fieldT f _ =>
                match sm.lookupField f with
                | some fs => [extractShearPhaseTasks fs.off card op]
                | none => []
            | .entityT en _ fld =>
                match sm.lookupEntityField en fld with
                | some efs => [extractShearPhaseTasks efs.off card op]
                | none => []
            | .varT _ => []
      | none => []
  | .forEach _ dom body =>
      extractDynStmtsWgslPhases sm (sm.domainCard dom) none body
  | .forEdge _ _ dom body =>
      let ei := (sm.neighborBaseOf dom).bind (fun pr => (sm.domainCard pr.1).map (fun c => (c, pr.2)))
      extractDynStmtsWgslPhases sm none ei body
  | _ => []

def extractDynStmtsWgslPhases (sm : DeclSlotMap) (loopCard : Option Nat) (edgeInfo : Option (Nat × Nat)) :
    List DynStmt → List (List WgslWorkgroupTask)
  | [] => []
  | s :: rest =>
      extractDynStmtWgslPhases sm loopCard edgeInfo s ++
      extractDynStmtsWgslPhases sm loopCard edgeInfo rest
end

/-- All parallel WGSL dispatch task phases extracted directly from `p`'s `dynamics` blocks
    using `sm`'s allocated byte offsets. -/
def extractDeclWgslTaskPhases (sm : DeclSlotMap) (p : DeclProg) : List (List WgslWorkgroupTask) :=
  p.items.flatMap fun it =>
    match it with
    | .dynamicsDecl d => extractDynStmtsWgslPhases sm none none d.body
    | _ => []

private theorem wgslAllTasksCompatible_of_all_add (tasks : List WgslWorkgroupTask)
    (h : ∀ t ∈ tasks, ∀ o ∈ t.ops, ∃ seg w d, o = .atomicU32Add seg w d) :
    wgslAllTasksCompatible tasks = true := by
  unfold wgslAllTasksCompatible
  refine List.all_eq_true.mpr fun i _ => List.all_eq_true.mpr fun j _ => ?_
  by_cases hij : (i == j) = true
  · simp [hij]
  · simp only [hij, Bool.false_eq_true, ↓reduceIte]
    cases hti : tasks[i]? with
    | none => rfl
    | some ti =>
        cases htj : tasks[j]? with
        | none => rfl
        | some tj =>
            unfold wgslTasksPairCompatible
            have hmi : ti ∈ tasks := List.mem_of_getElem? hti
            have hmj : tj ∈ tasks := List.mem_of_getElem? htj
            refine List.all_eq_true.mpr fun o1 ho1 => List.all_eq_true.mpr fun o2 ho2 => ?_
            obtain ⟨s1, w1, d1, rfl⟩ := h ti hmi o1 ho1
            obtain ⟨s2, w2, d2, rfl⟩ := h tj hmj o2 ho2
            unfold wgslOpsCompatible
            by_cases hsw : s1 = s2 ∧ w1 = w2
            · simp [hsw]
            · have hdisj : (WgslWriteOp.atomicU32Add s1 w1 d1).footprint.slicesDisjoint
                  (WgslWriteOp.atomicU32Add s2 w2 d2).footprint = true := by
                unfold WgslWriteOp.footprint SliceRef.slicesDisjoint
                by_cases hs : s1 = s2
                · have hwne : w1 ≠ w2 := fun hw => hsw ⟨hs, hw⟩
                  simp only [hs, ↓reduceIte, show (decide (4 = 0) || decide (4 = 0)) = false by decide,
                    Bool.false_eq_true, Bool.or_eq_true, decide_eq_true_eq]
                  omega
                · simp [hs]
              simp [hdisj]

private theorem wgslAllTasksCompatible_of_all_xor (tasks : List WgslWorkgroupTask)
    (h : ∀ t ∈ tasks, ∀ o ∈ t.ops, ∃ seg w k, o = .atomicU32Xor seg w k) :
    wgslAllTasksCompatible tasks = true := by
  unfold wgslAllTasksCompatible
  refine List.all_eq_true.mpr fun i _ => List.all_eq_true.mpr fun j _ => ?_
  by_cases hij : (i == j) = true
  · simp [hij]
  · simp only [hij, Bool.false_eq_true, ↓reduceIte]
    cases hti : tasks[i]? with
    | none => rfl
    | some ti =>
        cases htj : tasks[j]? with
        | none => rfl
        | some tj =>
            unfold wgslTasksPairCompatible
            have hmi : ti ∈ tasks := List.mem_of_getElem? hti
            have hmj : tj ∈ tasks := List.mem_of_getElem? htj
            refine List.all_eq_true.mpr fun o1 ho1 => List.all_eq_true.mpr fun o2 ho2 => ?_
            obtain ⟨s1, w1, k1, rfl⟩ := h ti hmi o1 ho1
            obtain ⟨s2, w2, k2, rfl⟩ := h tj hmj o2 ho2
            unfold wgslOpsCompatible
            by_cases hsw : s1 = s2 ∧ w1 = w2
            · simp [hsw]
            · have hdisj : (WgslWriteOp.atomicU32Xor s1 w1 k1).footprint.slicesDisjoint
                  (WgslWriteOp.atomicU32Xor s2 w2 k2).footprint = true := by
                unfold WgslWriteOp.footprint SliceRef.slicesDisjoint
                by_cases hs : s1 = s2
                · have hwne : w1 ≠ w2 := fun hw => hsw ⟨hs, hw⟩
                  simp only [hs, ↓reduceIte, show (decide (4 = 0) || decide (4 = 0)) = false by decide,
                    Bool.false_eq_true, Bool.or_eq_true, decide_eq_true_eq]
                  omega
                · simp [hs]
              simp [hdisj]

private theorem extractFluxPhaseTasks_compatible (baseOff card rad : Nat) :
    wgslAllTasksCompatible (extractFluxPhaseTasks baseOff card rad) = true := by
  apply wgslAllTasksCompatible_of_all_add
  intro t ht o ho
  unfold extractFluxPhaseTasks at ht
  obtain ⟨i, _, rfl⟩ := List.mem_map.mp ht
  simp only [List.mem_cons, List.not_mem_nil, or_false] at ho
  rcases ho with rfl | rfl
  · exact ⟨_, _, _, rfl⟩
  · exact ⟨_, _, _, rfl⟩

private theorem extractShearPhaseTasks_compatible (baseOff card : Nat) (op : ShearOp) :
    wgslAllTasksCompatible (extractShearPhaseTasks baseOff card op) = true := by
  cases op with
  | addEq =>
      apply wgslAllTasksCompatible_of_all_add
      intro t ht o ho
      unfold extractShearPhaseTasks at ht
      obtain ⟨i, _, rfl⟩ := List.mem_map.mp ht
      simp only [List.mem_cons, List.not_mem_nil, or_false] at ho
      subst ho; exact ⟨_, _, _, rfl⟩
  | xorEq =>
      apply wgslAllTasksCompatible_of_all_xor
      intro t ht o ho
      unfold extractShearPhaseTasks at ht
      obtain ⟨i, _, rfl⟩ := List.mem_map.mp ht
      simp only [List.mem_cons, List.not_mem_nil, or_false] at ho
      subst ho; exact ⟨_, _, _, rfl⟩

mutual
private theorem extractDynStmtWgslPhases_compatible (sm : DeclSlotMap) :
    ∀ (s : DynStmt) (lc : Option Nat) (ei : Option (Nat × Nat)) (tasks : List WgslWorkgroupTask),
      tasks ∈ extractDynStmtWgslPhases sm lc ei s → wgslAllTasksCompatible tasks = true
  | .flux f _ _ _, _, ei, tasks, hmem => by
      simp only [extractDynStmtWgslPhases] at hmem
      cases hf : sm.lookupField f with
      | none => simp [hf] at hmem
      | some fs =>
          cases ei with
          | none => simp [hf] at hmem
          | some pr =>
              simp only [hf] at hmem
              by_cases h0 : (pr.1 == 0) = true
              · simp [h0] at hmem
              · have h0f := Bool.eq_false_iff.mpr h0
                simp only [h0f, Bool.false_eq_true, ↓reduceIte, List.mem_singleton] at hmem
                rw [hmem]; exact extractFluxPhaseTasks_compatible fs.off pr.1 pr.2
  | .shear tgt op _, lc, _, tasks, hmem => by
      simp only [extractDynStmtWgslPhases] at hmem
      cases lc with
      | none => simp at hmem
      | some card =>
          by_cases h0 : (card == 0) = true
          · simp [h0] at hmem
          · have h0f := Bool.eq_false_iff.mpr h0
            simp only [h0f, Bool.false_eq_true, ↓reduceIte] at hmem
            cases tgt with
            | fieldT f _ =>
                cases hf : sm.lookupField f with
                | none => simp [hf] at hmem
                | some fs =>
                    simp only [hf, List.mem_singleton] at hmem
                    rw [hmem]; exact extractShearPhaseTasks_compatible fs.off card op
            | entityT en _ fld =>
                cases hf : sm.lookupEntityField en fld with
                | none => simp [hf] at hmem
                | some efs =>
                    simp only [hf, List.mem_singleton] at hmem
                    rw [hmem]; exact extractShearPhaseTasks_compatible efs.off card op
            | varT _ => simp at hmem
  | .forEach _ dom body, _, _, tasks, hmem =>
      extractDynStmtsWgslPhases_compatible sm body (sm.domainCard dom) none tasks hmem
  | .forEdge _ _ dom body, _, _, tasks, hmem =>
      extractDynStmtsWgslPhases_compatible sm body none _ tasks hmem
  | .letS _ _, _, _, _, hmem | .spawn _ _, _, _, _, hmem | .retire _ _, _, _, _, hmem
  | .pushChan _ _, _, _, _, hmem | .popChan _ _, _, _, _, hmem => by
      simp [extractDynStmtWgslPhases] at hmem

private theorem extractDynStmtsWgslPhases_compatible (sm : DeclSlotMap) :
    ∀ (ss : List DynStmt) (lc : Option Nat) (ei : Option (Nat × Nat)) (tasks : List WgslWorkgroupTask),
      tasks ∈ extractDynStmtsWgslPhases sm lc ei ss → wgslAllTasksCompatible tasks = true
  | [], _, _, _, hmem => by simp [extractDynStmtsWgslPhases] at hmem
  | s :: rest, lc, ei, tasks, hmem => by
      simp only [extractDynStmtsWgslPhases, List.mem_append] at hmem
      rcases hmem with h1 | h2
      · exact extractDynStmtWgslPhases_compatible sm s lc ei tasks h1
      · exact extractDynStmtsWgslPhases_compatible sm rest lc ei tasks h2
end

/-- **Phase 24 Theorem 4 (`declLower_wgsl_parity`)**:
    For ANY declarative world `p : DeclProg` lowered via `lowerDecl p = some res`:
    1. `wgslZeroFloatAudit res.wgsl = true` (zero floats, canonical 6-segment ABI);
    2. For ANY `optI32 : Bool`, ANY `fnName`, ANY well-formed `mem`, and ANY terminating
       `evalStep res.core fnName mem fuel = some (m2, cov, v)`:
       `AuditWGSL` (`evalWgslStep res.wgsl fnName mem fuel = some (m2, v)`) AND `AuditWasm`
       (`compileDevLayoutBytes res.layout optI32 res.core`) produce **bit-exact identical**
       `stateHash`, `output` segment bytes, and return value;
    3. For EVERY parallel GPU task phase `tasks ∈ extractDeclWgslTaskPhases res.slotMap p`
       extracted directly from `p`'s `dynamics` blocks (`flux` & `shear`) at `res.slotMap`'s
       allocated byte offsets, `wgslAllTasksCompatible tasks = true` AND ANY two permuted
       workgroup schedules `sched1`, `sched2` (`List.Perm sched1 sched2`) produce the
       **EXACT SAME `Mem` and `stateHash`**! -/
theorem declLower_wgsl_parity (p : DeclProg) (res : DeclLowerResult)
    (hlow : lowerDecl p = some res) :
    wgslZeroFloatAudit res.wgsl = true ∧
    (∀ (optI32 : Bool) (fnName : String) (mem : Mem) (fuel : Nat)
       (m2 : Mem) (cov : CovMask) (v : Val),
       mem.WFLayout res.layout →
       evalStep res.core fnName mem fuel = some (m2, cov, v) →
       evalWgslStep res.wgsl fnName mem fuel = some (m2, v) ∧
       ∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat),
         lookupFn res.core fnName = some f ∧
         wellFormedAudit mod = true ∧
         decodeAuditWasm (compileDevLayoutBytes res.layout optI32 res.core) = some mod ∧
         evalWasmCallMem mod (sanitizeExportName fnName)
           (f.params.map (fun pr => WVal.zeroOf (tyToWTy pr.2)))
           (wasmMemOfLayout res.layout mem) wfuel =
           some ([wasmValOfTy f.retTy v], wasmMemOfLayout res.layout m2) ∧
         m2.WFLayout res.layout ∧
         stateHashBytes (ofBytesList ((wasmMemOfLayout res.layout m2).take res.layout.stateBytes)) = stateHash m2 ∧
         ((wasmMemOfLayout res.layout m2).drop (segBaseOf res.layout .output)).take res.layout.outputBytes =
           byteList m2.output) ∧
    (∀ (tasks : List WgslWorkgroupTask),
       tasks ∈ extractDeclWgslTaskPhases res.slotMap p →
       wgslAllTasksCompatible tasks = true ∧
       ∀ (sched1 sched2 : WorkgroupSchedule), List.Perm sched1 sched2 → ∀ (m : Mem),
         evalWgslDispatch tasks sched1 m = evalWgslDispatch tasks sched2 m ∧
         stateHash (evalWgslDispatch tasks sched1 m) = stateHash (evalWgslDispatch tasks sched2 m)) := by
  obtain ⟨_, _, _, _, _, hwg, _, _⟩ := lowerDecl_facts p res hlow
  refine ⟨compileWgsl_zero_float res.layout res.core res.wgsl hwg, ?_, ?_⟩
  · intro optI32 fnName mem fuel m2 cov v hwf heval
    have hEq := compileWgsl_equiv_wasm res.layout optI32 res.core res.wgsl fnName mem fuel m2 cov v hwg hwf heval
    exact ⟨hEq.2.1, hEq.2.2⟩
  · intro tasks hmem
    unfold extractDeclWgslTaskPhases at hmem
    obtain ⟨it, _, hit⟩ := List.mem_flatMap.mp hmem
    have hcomp : wgslAllTasksCompatible tasks = true := by
      cases it with
      | dynamicsDecl d => exact extractDynStmtsWgslPhases_compatible res.slotMap d.body none none tasks hit
      | _ => simp at hit
    exact ⟨hcomp, fun s1 s2 hperm m => wgsl_order_independent tasks hcomp s1 s2 hperm m⟩

/-! ## 7. Phase 24 Concrete Anti-Vacuity Witnesses (Positive Full-Feature Witnesses + 4 Negative Rejections) -/

/-- Positive witness 1: exercises `shape` (CSG `\`/`move`/`boxS`/`sphereS`), `step` (`if` + `match` enum),
    `dynamics` calling BOTH `shape` and `step` via `.call`, wrapping 32-bit `shear +=` and `flux`,
    `law` (with `sheaf_h1` + `initial_heat`), `probe`, and non-empty `extractDeclWgslTaskPhases`! -/
def phase24WitnessWorld : DeclProg :=
  { name := "Phase24CoreWitness"
    items :=
      [ .indexDecl { name := "Cell", kind := .fin 2 }
      , .indexDecl { name := "Edge", kind := .neighbors "Cell" 1 }
      , .clockDecl { name := "tick", rate := .rate1x }
      , .typeDecl { name := "Mode", body := .enumT [("Idle", none), ("Active", none)] }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 100 }
      , .entityDecl { name := "body", indexSet := "Cell",
                      fields := [("pos", .i32), ("vel", .i32)] }
      , .shapeDecl
          { name := "room", paramName := "p", paramTy := .i32, retTy := .i32, evalArg := "p"
            lets := [("outer", .boxS 10 10 10)]
            body := .diffS (.varS "outer") (.moveS (.sphereS 3) 1 0 0) }
      , .stepDecl
          { name := "accel", params := [("pos", .i32), ("d", .i32)], retTy := .i32
            body := .ifE (.binop .le (.var "d") (.lit 0))
                         (.lit 16)
                         (.matchE (.var "pos") [(.variant "Idle" none, .unop .neg (.lit 4)), (.wild, .unop .neg (.lit 2))]) }
      , .dynamicsDecl
          { name := "sim_tick", clk := "tick", locality := 1, rewind := .landauer
            body :=
              [ .forEdge "u" "v" "Edge"
                  [ .flux "heat" "u" "v" (.lit 1) ]
              , .forEach "a" "Cell"
                  [ .letS "d" (.call "room" [.entityField "body" (.var "a") "pos"])
                  , .letS "dv" (.call "accel" [.entityField "body" (.var "a") "pos", .var "d"])
                  , .shear (.entityT "body" "a" "vel") .addEq (.var "dv")
                  ]
              ] }
      , .lawDecl
          { name := "colony_truth", clk := none
            expr := .binop .eq (.call "sheaf_h1" [.sliceAll "body" "pos", .var "Edge"]) (.lit 0) }
      , .lawDecl
          { name := "energy_init", clk := none
            expr := .binop .eq (.var "initial_heat") (.lit 200) }
      , .probeDecl
          { name := "vel0", clk := none
            expr := .soacReduce .add (.lit 0) (.sliceAll "body" "vel") }
      ] }

/-- Positive witness 2: exercises `pool` (`spawn`/`retire`), `channel` (`popChan`/`pushChan`),
    `when` clock, and `prev` state snapshotting! -/
def phase24PoolChanWitness : DeclProg :=
  { name := "Phase24PoolChanWitness"
    items :=
      [ .indexDecl { name := "Cell", kind := .fin 2 }
      , .clockDecl { name := "tick", rate := .rate1x }
      , .clockDecl { name := "on_heat", rate := .whenClock "heat" }
      , .fieldDecl { name := "src", indexSet := "Cell", ty := .i32, initVal := 1 }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 1 }
      , .poolDecl { name := "Items", maxCap := 2 }
      , .channelDecl { name := "cmd_in", dir := .input, ty := .i32, cap := 2 }
      , .channelDecl { name := "obs_out", dir := .output, ty := .i32, cap := 2 }
      , .dynamicsDecl
          { name := "io_step", clk := "tick", locality := 0, rewind := .none
            body :=
              [ .forEach "c" "Cell"
                  [ .shear (.fieldT "heat" "c") .addEq (.unop .prev (.indexGet "src" (.var "c"))) ]
              , .spawn "Items" (.lit 7)
              , .popChan "v" "cmd_in"
              , .pushChan "obs_out" (.var "v")
              ] }
      , .dynamicsDecl
          { name := "retire_when", clk := "on_heat", locality := 0, rewind := .none
            body := [ .forEach "slot" "Items" [ .retire "Items" "slot" ] ] }
      ] }

/-- Negative witness 1: invalid world with undeclared clock (rejected by `checkDeclProg`). -/
def phase24BadClockWorld : DeclProg :=
  { name := "BadClock"
    items :=
      [ .indexDecl { name := "Cell", kind := .fin 4 }
      , .dynamicsDecl { name := "bad", clk := "missing_clk", locality := 0, rewind := .none, body := [] } ] }

/-- Negative witness 2: unresolved `.call` to undeclared function (rejected by `checkProgLowerable`). -/
def phase24UnresolvedCallWorld : DeclProg :=
  { name := "BadCall"
    items :=
      [ .clockDecl { name := "tick", rate := .rate1x }
      , .dynamicsDecl
          { name := "bad", clk := "tick", locality := 0, rewind := .none
            body := [.letS "x" (.call "nonexistent_fn" [.lit 1])] } ] }

/-- Negative witness 3: undeclared free variable (rejected by `checkProgLowerable`). -/
def phase24FreeVarWorld : DeclProg :=
  { name := "BadFreeVar"
    items :=
      [ .clockDecl { name := "tick", rate := .rate1x }
      , .dynamicsDecl
          { name := "bad", clk := "tick", locality := 0, rewind := .none
            body := [.letS "x" (.var "ghost_var")] } ] }

/-- Negative witness 4: reserved `"__"` identifier in user code (rejected by `noReservedTempNames`). -/
def phase24ReservedVarWorld : DeclProg :=
  { name := "BadReserved"
    items :=
      [ .clockDecl { name := "tick", rate := .rate1x }
      , .dynamicsDecl
          { name := "bad", clk := "tick", locality := 0, rewind := .none
            body := [.letS "__tick" (.lit 1)] } ] }

private theorem declReadI32_of_WF (L : MemoryLayout) (mem : Mem) (seg : Segment) (off : Nat)
    (hwf : mem.WFLayout L) (hb : off + 4 ≤ segSizeOf L seg) :
    ∃ v, declReadI32 mem seg off = some v := by
  have hlen : (byteList (getSeg mem seg)).length = segSizeOf L seg := hwf seg
  refine ⟨decodeScalar .i32 (ofBytesList (((byteList (getSeg mem seg)).drop off).take 4)), ?_⟩
  unfold declReadI32; simp only [hlen, hb, ↓reduceIte]

private theorem declWriteI32_of_WF (L : MemoryLayout) (mem : Mem) (seg : Segment) (off : Nat)
    (v : BitVec 128) (hwf : mem.WFLayout L) (hb : off + 4 ≤ segSizeOf L seg) :
    ∃ m', declWriteI32 mem seg off v = some m' ∧ m'.WFLayout L := by
  have hlen : (byteList (getSeg mem seg)).length = segSizeOf L seg := hwf seg
  have hwr : declWriteI32 mem seg off v =
      some (setSeg mem seg (ofBytesList ((byteList (getSeg mem seg)).take off ++
        byteList (encodeScalar .i32 v) ++ (byteList (getSeg mem seg)).drop (off + 4)))) := by
    unfold declWriteI32; simp only [hlen, hb, ↓reduceIte]
  exact ⟨_, hwr, declWriteI32_preserves_WF L mem _ seg off v hwf hwr⟩

private theorem declElemByteOff_card2_bound (baseOff : Nat) (x : BitVec 128)
    (hb : baseOff = 4 ∨ baseOff = 12 ∨ baseOff = 20 ∨ baseOff = 24 ∨ baseOff = 32) :
    (declElemByteOff baseOff 2 x).toNat + 4 ≤ 64 := by
  unfold declElemByteOff declClampIdx
  have hp2 : isPow2U31 2 = true := by decide
  simp only [hp2, ↓reduceIte]
  generalize hbeq : (evalBinop .i32 .band x (Val.maskToWidth 32 (BitVec.ofNat 128 (2 - 1)))).1 = b
  have hbLe : b.toNat ≤ 1 := by
    have h1 : b.toNat = ((x.toNat &&& (Val.maskToWidth 32 (BitVec.ofNat 128 1)).toNat) % 2 ^ 32) % 2 ^ 128 := by
      rw [← hbeq]
      simp [evalBinop, Val.maskToWidth, Ty.scalarWidth, BitVec.toNat_ofNat]
    have h1v : (Val.maskToWidth 32 (BitVec.ofNat 128 1)).toNat = 1 := by decide
    rw [h1, h1v]
    exact Nat.le_trans (Nat.mod_le _ _) (Nat.le_trans (Nat.mod_le _ _) Nat.and_le_right)
  have hbCases : b = 0 ∨ b = BitVec.ofNat 128 1 := by
    have : b.toNat = 0 ∨ b.toNat = 1 := by omega
    rcases this with h0 | h1
    · exact Or.inl (BitVec.eq_of_toNat_eq h0)
    · exact Or.inr (BitVec.eq_of_toNat_eq h1)
  rcases hb with rfl | rfl | rfl | rfl | rfl <;> rcases hbCases with h0 | h1
  · rw [h0]; decide
  · rw [h1]; decide
  · rw [h0]; decide
  · rw [h1]; decide
  · rw [h0]; decide
  · rw [h1]; decide
  · rw [h0]; decide
  · rw [h1]; decide
  · rw [h0]; decide
  · rw [h1]; decide

private theorem evalDeclCopyStateToScratch_step (L : MemoryLayout) (rem cur : Nat) (mem : Mem)
    (hwf : mem.WFLayout L)
    (h1 : (evalBinop .i32 .mul (Val.maskToWidth 32 (BitVec.ofNat 128 cur)) (Val.maskToWidth 32 (BitVec.ofNat 128 4))).1.toNat + 4 ≤ segSizeOf L .state)
    (h2 : (evalBinop .i32 .mul (Val.maskToWidth 32 (BitVec.ofNat 128 cur)) (Val.maskToWidth 32 (BitVec.ofNat 128 4))).1.toNat + 4 ≤ segSizeOf L .scratch)
    (hnext : ∀ m1, m1.WFLayout L → ∃ m', evalDeclCopyStateToScratch rem (cur + 1) m1 = some m' ∧ m'.WFLayout L) :
    ∃ m', evalDeclCopyStateToScratch (rem + 1) cur mem = some m' ∧ m'.WFLayout L := by
  unfold evalDeclCopyStateToScratch
  dsimp only
  obtain ⟨v, hv⟩ := declReadI32_of_WF L mem .state _ hwf h1
  obtain ⟨m1, hm1, hwf1⟩ := declWriteI32_of_WF L mem .scratch _ v hwf h2
  rw [hv]; dsimp only; rw [hm1]; dsimp only
  exact hnext m1 hwf1

private theorem evalDeclCopyStateToScratch_of_WF_10 (L : MemoryLayout) (mem : Mem)
    (hwf : mem.WFLayout L) (hSt : L.stateBytes = 64) (hSc : L.scratchBytes = 64) :
    ∃ m', evalDeclCopyStateToScratch 10 0 mem = some m' ∧ m'.WFLayout L := by
  have hStep : ∀ rem cur (m : Mem), m.WFLayout L →
      ((evalBinop .i32 .mul (Val.maskToWidth 32 (BitVec.ofNat 128 cur)) (Val.maskToWidth 32 (BitVec.ofNat 128 4))).1.toNat + 4 ≤ 64) →
      (∀ m1, m1.WFLayout L → ∃ m', evalDeclCopyStateToScratch rem (cur + 1) m1 = some m' ∧ m'.WFLayout L) →
      ∃ m', evalDeclCopyStateToScratch (rem + 1) cur m = some m' ∧ m'.WFLayout L :=
    fun rem cur m hwfM hb hnx =>
      evalDeclCopyStateToScratch_step L rem cur m hwfM (by simpa [segSizeOf, hSt] using hb) (by simpa [segSizeOf, hSc] using hb) hnx
  apply hStep 9 0 mem hwf (by decide); intro m1 hwf1
  apply hStep 8 1 m1 hwf1 (by decide); intro m2 hwf2
  apply hStep 7 2 m2 hwf2 (by decide); intro m3 hwf3
  apply hStep 6 3 m3 hwf3 (by decide); intro m4 hwf4
  apply hStep 5 4 m4 hwf4 (by decide); intro m5 hwf5
  apply hStep 4 5 m5 hwf5 (by decide); intro m6 hwf6
  apply hStep 3 6 m6 hwf6 (by decide); intro m7 hwf7
  apply hStep 2 7 m7 hwf7 (by decide); intro m8 hwf8
  apply hStep 1 8 m8 hwf8 (by decide); intro m9 hwf9
  apply hStep 0 9 m9 hwf9 (by decide); intro m10 hwf10
  exact ⟨m10, rfl, hwf10⟩

/-- Fast staged witness prover: avoids redundant kernel re-evaluation of `buildDeclEnv`/`layoutOfDecl`
    by proving concrete `env0`, `L0`, `sm0` once and rewriting into `lowerDecl` & `evalDeclStep`. -/
private theorem phase24Witness_from_staged (w : DeclProg)
    (env0 : DeclEnv) (L0 : MemoryLayout) (sm0 : DeclSlotMap)
    (hEnv : buildDeclEnv w = some env0)
    (hChk : checkDeclProg w = true)
    (hNoRes : noReservedTempNames w = true)
    (hLay : layoutOfDecl w = some (L0, sm0))
    (hPl : checkProgLowerable sm0 w = true)
    (hOk : (L0.valid && runtimeProgOkBoolLayout L0 (buildLoweredCoreProg L0 sm0 w)) = true)
    (hDir : progDirectLowerable sm0 w = true)
    (hPh : 0 < (extractDeclWgslTaskPhases sm0 w).length)
    (hEv : ∃ m1, evalDeclStep w (defaultMemLayout L0) = some (m1, Val.maskToWidth 32 (BitVec.ofNat 128 1))) :
    ∃ res, lowerDecl w = some res ∧
      progDirectLowerable res.slotMap w = true ∧
      wgslZeroFloatAudit res.wgsl = true ∧
      0 < (extractDeclWgslTaskPhases res.slotMap w).length ∧
      (∃ m1 ret, evalDeclStep w (defaultMemLayout res.layout) = some (m1, ret) ∧
        ret = Val.maskToWidth 32 (BitVec.ofNat 128 1) ∧
        ∃ fuel cov, evalStep res.core "step_world" (defaultMemLayout res.layout) fuel = some (m1, cov, Val.scalar ret)) := by
  have hWg : compileWgslLayout L0 (buildLoweredCoreProg L0 sm0 w) =
      some (compileWgslRaw L0 (buildLoweredCoreProg L0 sm0 w)) := by
    unfold compileWgslLayout; simp [hOk]
  have hLow : lowerDecl w = some
      { layout := L0, slotMap := sm0, core := buildLoweredCoreProg L0 sm0 w,
        wgsl := compileWgslRaw L0 (buildLoweredCoreProg L0 sm0 w),
        tags := buildLowerTags env0 w } := by
    unfold lowerDecl; simp [hChk, hNoRes, hEnv, hLay, hPl, hWg]
  obtain ⟨m1, hev⟩ := hEv
  let res0 : DeclLowerResult :=
    { layout := L0, slotMap := sm0, core := buildLoweredCoreProg L0 sm0 w,
      wgsl := compileWgslRaw L0 (buildLoweredCoreProg L0 sm0 w),
      tags := buildLowerTags env0 w }
  have hzf : wgslZeroFloatAudit res0.wgsl = true := (declLower_wgsl_parity w res0 hLow).1
  have hwf0 : (defaultMemLayout L0).WFLayout L0 := defaultMemLayout_WF L0
  obtain ⟨fuel, cov, hstep, _⟩ := declLower_preserves_semantics w res0 hLow hDir
    (defaultMemLayout L0) m1 (Val.maskToWidth 32 (BitVec.ofNat 128 1)) hwf0 hev
  exact ⟨res0, hLow, hDir, hzf, hPh, ⟨m1, Val.maskToWidth 32 (BitVec.ofNat 128 1), hev, rfl, fuel, cov, hstep⟩⟩

private theorem phase24_witness1_ok :
    ∃ res, lowerDecl phase24WitnessWorld = some res ∧
      progDirectLowerable res.slotMap phase24WitnessWorld = true ∧
      wgslZeroFloatAudit res.wgsl = true ∧
      0 < (extractDeclWgslTaskPhases res.slotMap phase24WitnessWorld).length ∧
      (∃ m1 ret, evalDeclStep phase24WitnessWorld (defaultMemLayout res.layout) = some (m1, ret) ∧
        ret = Val.maskToWidth 32 (BitVec.ofNat 128 1) ∧
        ∃ fuel cov, evalStep res.core "step_world" (defaultMemLayout res.layout) fuel = some (m1, cov, Val.scalar ret)) := by
  let env0 : DeclEnv :=
    { typeNames := ["Mode"]
      indices :=
        [ { name := "Cell", card := 2, diameter := 2, neighborBase := none, neighborRadius := 0 }
        , { name := "Edge", card := 54, diameter := 2, neighborBase := some "Cell", neighborRadius := 1 } ]
      pools := []
      clocks := [{ name := "tick", rate := .rate1x }]
      fields := [{ name := "heat", indexSet := "Cell", ty := .i32, clk := none }]
      channels := []
      entities := [{ name := "body", indexSet := "Cell", fields := [("pos", .i32), ("vel", .i32)] }]
      shapes := ["room"]
      steps := ["accel"]
      cortices := [] }
  let L0 : MemoryLayout :=
    { stateBytes := 64, inputBytes := 64, tableBytes := 64,
      outputBytes := 64, evalBytes := 64, scratchBytes := 64, maxAstNodes := 16384 }
  let sm0 : DeclSlotMap :=
    { fields := [{ name := "heat", indexSet := "Cell", card := 2, off := 4, bytes := 8, initVal := 100 }]
      entityFields :=
        [ { entityName := "body", fieldName := "pos", indexSet := "Cell", card := 2, off := 12, bytes := 8 }
        , { entityName := "body", fieldName := "vel", indexSet := "Cell", card := 2, off := 20, bytes := 8 } ]
      pools := [], channels := [], cortices := []
      shapes := [{ name := "room", tableOff := 0, brickWords := 16 }]
      steps := [{ name := "accel", arity := 2 }]
      enums := [{ name := "Mode", variants := ["Idle", "Active"] }]
      laws :=
        [ { name := "colony_truth", evalOff := 0, isProbe := false }
        , { name := "energy_init", evalOff := 4, isProbe := false }
        , { name := "vel0", evalOff := 8, isProbe := true } ]
      domains := [("Cell", 2), ("Edge", 54)]
      neighbors := [("Edge", ("Cell", 1))]
      clocks := [{ name := "tick", rate := .rate1x }]
      usedStateBytes := 28, usedInputBytes := 0, usedTableBytes := 64,
      usedOutputBytes := 0, usedEvalBytes := 12 }
  have hEnv : buildDeclEnv phase24WitnessWorld = some env0 := by decide
  have hChk : checkDeclProg phase24WitnessWorld = true := by
    unfold checkDeclProg checkDeclProgReport; rw [hEnv]; decide
  have hLay : layoutOfDecl phase24WitnessWorld = some (L0, sm0) := by
    unfold layoutOfDecl; rw [hEnv]; decide
  have hEv : ∃ m1, evalDeclStep phase24WitnessWorld (defaultMemLayout L0) =
      some (m1, Val.maskToWidth 32 (BitVec.ofNat 128 1)) := by
    unfold evalDeclStep; rw [hLay]; dsimp only
    have hTick0 : declReadI32 (defaultMemLayout L0) .state 0 = some 0 := by decide
    rw [hTick0]; dsimp only
    have hwf0 : (defaultMemLayout L0).WFLayout L0 := defaultMemLayout_WF L0
    have hFluxIter : ∀ (e : Env) (m : Mem) (vu vv : BitVec 128), m.WFLayout L0 →
        envLookup e "u" = some (.scalar vu) → envLookup e "v" = some (.scalar vv) →
        ∃ m', evalDeclDynStmt phase24WitnessWorld sm0 defaultDeclExprFuel e m (.flux "heat" "u" "v" (.lit 1)) =
          some (e, m') ∧ m'.WFLayout L0 := by
      intro e m vu vv hwf hu hv
      have hluF : sm0.lookupField "heat" = some { name := "heat", indexSet := "Cell", card := 2, off := 4, bytes := 8, initVal := 100 } := rfl
      have hq : evalDeclExprFull phase24WitnessWorld sm0 defaultDeclExprFuel false e m (.lit 1) =
          some (Val.maskToWidth 32 (BitVec.ofNat 128 1)) := rfl
      obtain ⟨huV, hru⟩ := declReadI32_of_WF L0 m .state _ hwf (declElemByteOff_card2_bound 4 vu (Or.inl rfl))
      obtain ⟨m1, hw1, hwf1⟩ := declWriteI32_of_WF L0 m .state _ (declWrapSub32 huV (Val.maskToWidth 32 (BitVec.ofNat 128 1))) hwf (declElemByteOff_card2_bound 4 vu (Or.inl rfl))
      obtain ⟨hvV, hrv⟩ := declReadI32_of_WF L0 m1 .state _ hwf1 (declElemByteOff_card2_bound 4 vv (Or.inl rfl))
      obtain ⟨m2, hw2, hwf2⟩ := declWriteI32_of_WF L0 m1 .state _ (declWrapAdd32 hvV (Val.maskToWidth 32 (BitVec.ofNat 128 1))) hwf1 (declElemByteOff_card2_bound 4 vv (Or.inl rfl))
      refine ⟨m2, ?_, hwf2⟩
      simp [evalDeclDynStmt, hluF, hu, hv, scalarOf, hq, hru, hw1, hrv, hw2]
    have hBodyIter : ∀ (e : Env) (m : Mem) (va : BitVec 128), m.WFLayout L0 →
        envLookup e "a" = some (.scalar va) →
        ∃ e' m', evalDeclDynStmts phase24WitnessWorld sm0 defaultDeclExprFuel e m
          [ .letS "d" (.call "room" [.entityField "body" (.var "a") "pos"])
          , .letS "dv" (.call "accel" [.entityField "body" (.var "a") "pos", .var "d"])
          , .shear (.entityT "body" "a" "vel") .addEq (.var "dv") ] = some (e', m') ∧
          m'.WFLayout L0 := by
      intro e m va hwf ha
      have hPosF : sm0.lookupEntityField "body" "pos" = some { entityName := "body", fieldName := "pos", indexSet := "Cell", card := 2, off := 12, bytes := 8 } := rfl
      have hVelF : sm0.lookupEntityField "body" "vel" = some { entityName := "body", fieldName := "vel", indexSet := "Cell", card := 2, off := 20, bytes := 8 } := rfl
      have hNoInitA : sm0.lookupInitialFieldConst "a" = none := rfl
      have hNoInitD : sm0.lookupInitialFieldConst "d" = none := rfl
      have hNoInitDv : sm0.lookupInitialFieldConst "dv" = none := rfl
      have hNoInitPos : sm0.lookupInitialFieldConst "pos" = none := rfl
      obtain ⟨vpos, hrpos⟩ := declReadI32_of_WF L0 m .state _ hwf (declElemByteOff_card2_bound 12 va (Or.inr (Or.inl rfl)))
      have hroom : ∃ vd, evalDeclExprFull phase24WitnessWorld sm0 defaultDeclExprFuel false e m
          (.call "room" [.entityField "body" (.var "a") "pos"]) = some vd := by
        have harg : evalDeclExpr sm0 e m false (.entityField "body" (.var "a") "pos") = some vpos := by
          simp [evalDeclExpr, hPosF, hNoInitA, ha, scalarOf, hrpos]
        let sdRoom : ShapeDecl :=
          { name := "room", paramName := "p", paramTy := .i32, retTy := .i32, evalArg := "p",
            lets := [("outer", .boxS 10 10 10)],
            body := .diffS (.varS "outer") (.moveS (.sphereS 3) 1 0 0) }
        have hsd : lookupDeclShape phase24WitnessWorld "room" = some sdRoom := rfl
        have hsh : ∃ vd, evalDeclShape sdRoom vpos = some vd := by
          unfold evalDeclShape
          simp only [sdRoom, evalDeclShapeLets, evalDeclShapeExpr, envSet, envLookup]
          exact ⟨_, rfl⟩
        obtain ⟨vd, hshEq⟩ := hsh
        have hargF : evalDeclExprFull phase24WitnessWorld sm0 63 false e m (.entityField "body" (.var "a") "pos") = some vpos := by
          conv => lhs; unfold evalDeclExprFull
          have hpure : declExprIsPureCore sm0 (.entityField "body" (.var "a") "pos") = true := by decide
          simp only [hpure, ↓reduceIte, harg]
        refine ⟨vd, ?_⟩
        conv => lhs; unfold evalDeclExprFull
        simp only [defaultDeclExprFuel, declExprIsPureCore, Bool.false_eq_true, ↓reduceIte, hsd]
        rw [hargF]; exact hshEq
      obtain ⟨vd, hroomEq⟩ := hroom
      let e1 := envSet e "d" (.scalar vd)
      have ha1 : envLookup e1 "a" = some (.scalar va) := by rw [envLookup_set_ne_symm _ _ _ _ (by decide)]; exact ha
      have hd1 : envLookup e1 "d" = some (.scalar vd) := envLookup_set_self _ _ _
      have haccel : ∃ vdv, evalDeclExprFull phase24WitnessWorld sm0 defaultDeclExprFuel false e1 m
          (.call "accel" [.entityField "body" (.var "a") "pos", .var "d"]) = some vdv := by
        have harg1 : evalDeclExpr sm0 e1 m false (.entityField "body" (.var "a") "pos") = some vpos := by
          simp [evalDeclExpr, hPosF, hNoInitA, ha1, scalarOf, hrpos]
        have harg2 : evalDeclExpr sm0 e1 m false (.var "d") = some vd := by
          simp [evalDeclExpr, hNoInitD, hd1, scalarOf]
        have harg1F : evalDeclExprFull phase24WitnessWorld sm0 63 false e1 m (.entityField "body" (.var "a") "pos") = some vpos := by
          conv => lhs; unfold evalDeclExprFull
          have hpure : declExprIsPureCore sm0 (.entityField "body" (.var "a") "pos") = true := by decide
          simp only [hpure, ↓reduceIte, harg1]
        have harg2F : evalDeclExprFull phase24WitnessWorld sm0 63 false e1 m (.var "d") = some vd := by
          conv => lhs; unfold evalDeclExprFull; simp only [declExprIsPureCore, ↓reduceIte, harg2]
        have hNoSh : lookupDeclShape phase24WitnessWorld "accel" = none := rfl
        let stAccel : StepDecl :=
          { name := "accel", params := [("pos", .i32), ("d", .i32)], retTy := .i32,
            body := .ifE (.binop .le (.var "d") (.lit 0))
                         (.lit 16)
                         (.matchE (.var "pos") [(.variant "Idle" none, .unop .neg (.lit 4)), (.wild, .unop .neg (.lit 2))]) }
        have hSt : lookupDeclStep phase24WitnessWorld "accel" = some stAccel := rfl
        have hIdle : sm0.lookupVariantTag "Idle" = some 0 := rfl
        let stepEnv : Env := [("pos", .scalar vpos), ("d", .scalar vd)]
        have hStepD : evalDeclExprFull phase24WitnessWorld sm0 62 false stepEnv m (.binop .le (.var "d") (.lit 0)) =
            some (evalBinop .i32 .le vd (Val.maskToWidth 32 (BitVec.ofNat 128 0))).1 := by
          conv => lhs; unfold evalDeclExprFull
          have hpure : declExprIsPureCore sm0 (.binop .le (.var "d") (.lit 0)) = true := by decide
          simp only [hpure, ↓reduceIte, evalDeclExpr, evalDeclBinOp, hNoInitD, stepEnv, envLookup]
          rfl
        have hStepPos : evalDeclExprFull phase24WitnessWorld sm0 61 false stepEnv m (.var "pos") = some vpos := by
          conv => lhs; unfold evalDeclExprFull
          simp only [declExprIsPureCore, ↓reduceIte, evalDeclExpr, hNoInitPos, stepEnv, envLookup]
          rfl
        have hCallHdr : evalDeclExprFull phase24WitnessWorld sm0 defaultDeclExprFuel false e1 m
            (.call "accel" [.entityField "body" (.var "a") "pos", .var "d"]) =
            evalDeclExprFull phase24WitnessWorld sm0 63 false stepEnv m stAccel.body := by
          conv => lhs; unfold evalDeclExprFull
          simp only [defaultDeclExprFuel, declExprIsPureCore, Bool.false_eq_true, ↓reduceIte,
            hNoSh, hSt, evalDeclExprListAux, harg1F, harg2F, List.length_cons, List.length_nil,
            bne_self_eq_false, List.zip, List.zipWith, List.map, stepEnv, stAccel]
          rfl
        rw [hCallHdr]
        have hIfUnfold : evalDeclExprFull phase24WitnessWorld sm0 63 false stepEnv m stAccel.body =
            if ((evalBinop .i32 .le vd (Val.maskToWidth 32 (BitVec.ofNat 128 0))).1 != 0) = true then
              evalDeclExprFull phase24WitnessWorld sm0 62 false stepEnv m (.lit 16)
            else
              evalDeclExprFull phase24WitnessWorld sm0 62 false stepEnv m
                (.matchE (.var "pos") [(.variant "Idle" none, .unop .neg (.lit 4)), (.wild, .unop .neg (.lit 2))]) := by
          conv => lhs; unfold evalDeclExprFull
          simp only [stAccel, declExprIsPureCore, Bool.false_eq_true, ↓reduceIte, hStepD]
        rw [hIfUnfold]
        by_cases hle : ((evalBinop .i32 .le vd (Val.maskToWidth 32 (BitVec.ofNat 128 0))).1 != 0) = true
        · simp only [hle, ↓reduceIte]
          exact ⟨Val.maskToWidth 32 (BitVec.ofNat 128 16), by
            conv => lhs; unfold evalDeclExprFull
            simp [declExprIsPureCore, evalDeclExpr]⟩
        · simp only [hle]
          have hMatchUnfold : evalDeclExprFull phase24WitnessWorld sm0 62 false stepEnv m
              (.matchE (.var "pos") [(.variant "Idle" none, .unop .neg (.lit 4)), (.wild, .unop .neg (.lit 2))]) =
              if ((evalBinop .i32 .eq vpos (Val.maskToWidth 32 (BitVec.ofNat 128 0))).1 != 0) = true then
                evalDeclExprFull phase24WitnessWorld sm0 61 false stepEnv m (.unop .neg (.lit 4))
              else
                evalDeclExprFull phase24WitnessWorld sm0 61 false stepEnv m (.unop .neg (.lit 2)) := by
            conv => lhs; unfold evalDeclExprFull
            simp only [declExprIsPureCore, Bool.false_eq_true, ↓reduceIte, hStepPos, evalDeclArmsAux, hIdle, Option.getD_some]
          rw [hMatchUnfold]
          by_cases hv0 : ((evalBinop .i32 .eq vpos (Val.maskToWidth 32 (BitVec.ofNat 128 0))).1 != 0) = true
          · simp only [hv0, ↓reduceIte]
            exact ⟨(evalUnop .i32 .neg (Val.maskToWidth 32 (BitVec.ofNat 128 4))).1, by
              conv => lhs; unfold evalDeclExprFull
              simp [declExprIsPureCore, evalDeclExpr, declUnOpToCore]⟩
          · simp only [hv0]
            exact ⟨(evalUnop .i32 .neg (Val.maskToWidth 32 (BitVec.ofNat 128 2))).1, by
              conv => lhs; unfold evalDeclExprFull
              simp [declExprIsPureCore, evalDeclExpr, declUnOpToCore]⟩
      obtain ⟨vdv, haccelEq⟩ := haccel
      let e2 := envSet e1 "dv" (.scalar vdv)
      have ha2 : envLookup e2 "a" = some (.scalar va) := by rw [envLookup_set_ne_symm _ _ _ _ (by decide)]; exact ha1
      have hdv2 : envLookup e2 "dv" = some (.scalar vdv) := envLookup_set_self _ _ _
      obtain ⟨vvel, hrvel⟩ := declReadI32_of_WF L0 m .state _ hwf (declElemByteOff_card2_bound 20 va (Or.inr (Or.inr (Or.inl rfl))))
      obtain ⟨m', hwvel, hwf'⟩ := declWriteI32_of_WF L0 m .state _ (declWrapAdd32 vvel vdv) hwf (declElemByteOff_card2_bound 20 va (Or.inr (Or.inr (Or.inl rfl))))
      have hdvE : evalDeclExprFull phase24WitnessWorld sm0 defaultDeclExprFuel false e2 m (.var "dv") = some vdv := by
        simp [evalDeclExprFull, defaultDeclExprFuel, declExprIsPureCore, evalDeclExpr, hNoInitDv, hdv2, scalarOf]
      refine ⟨e2, m', ?_, hwf'⟩
      simp [evalDeclDynStmts, evalDeclDynStmt, hroomEq, e1, haccelEq, e2, hVelF, ha2, hdvE, scalarOf, hrvel, hwvel]
    -- Step through the single `dynamics` block `sim_tick`: 2 `forEdge` iterations + 2 `forEach` iterations
    let v0 := declClampIdx 2 (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 0)) (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1
    let u1 := (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 0)) (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1
    let v1 := declClampIdx 2 (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 1)) (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1
    let u2 := (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 1)) (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1
    obtain ⟨mA, hmA, hwfA⟩ := hFluxIter (envSet (envSet [] "u" (.scalar 0)) "v" (.scalar v0)) (defaultMemLayout L0) 0 v0 hwf0
      (by simp [envLookup, envSet]) (envLookup_set_self _ _ _)
    let envU1 := envSet (envSet (envSet [] "u" (.scalar 0)) "v" (.scalar v0)) "u" (.scalar u1)
    obtain ⟨mB, hmB, hwfB⟩ := hFluxIter (envSet envU1 "v" (.scalar v1)) mA u1 v1 hwfA
      (by simp [envU1, envLookup, envSet]) (envLookup_set_self _ _ _)
    let envAfterEdge := envSet (envSet envU1 "v" (.scalar v1)) "u" (.scalar u2)
    have hEdgeStmt : evalDeclDynStmt phase24WitnessWorld sm0 defaultDeclExprFuel [] (defaultMemLayout L0)
        (.forEdge "u" "v" "Edge" [.flux "heat" "u" "v" (.lit 1)]) = some (envAfterEdge, mB) := by
      have hNb : sm0.neighborBaseOf "Edge" = some ("Cell", 1) := rfl
      have hCd : sm0.domainCard "Cell" = some 2 := rfl
      unfold evalDeclDynStmt; rw [hNb]; dsimp only; rw [hCd]
      dsimp only [evalDeclCountLoop, evalDeclDynStmts]
      rw [hmA]; dsimp only [evalDeclCountLoop, evalDeclDynStmts]
      rw [hmB]
    obtain ⟨eC, mC, hmC, hwfC⟩ := hBodyIter (envSet envAfterEdge "a" (.scalar 0)) mB 0 hwfB (envLookup_set_self _ _ _)
    let eC1 := envSet eC "a" (.scalar u1)
    obtain ⟨eD, mD, hmD, hwfD⟩ := hBodyIter eC1 mC u1 hwfC (envLookup_set_self _ _ _)
    let envAfterBody := envSet eD "a" (.scalar u2)
    have hBodyStmt : evalDeclDynStmt phase24WitnessWorld sm0 defaultDeclExprFuel envAfterEdge mB
        (.forEach "a" "Cell"
          [ .letS "d" (.call "room" [.entityField "body" (.var "a") "pos"])
          , .letS "dv" (.call "accel" [.entityField "body" (.var "a") "pos", .var "d"])
          , .shear (.entityT "body" "a" "vel") .addEq (.var "dv") ]) = some (envAfterBody, mD) := by
      have hCd : sm0.domainCard "Cell" = some 2 := rfl
      unfold evalDeclDynStmt; rw [hCd]
      dsimp only [evalDeclCountLoop]
      rw [hmC]; dsimp only [evalDeclCountLoop]
      rw [hmD]
    have hItems : evalDeclWorldItems phase24WitnessWorld sm0 defaultDeclExprFuel 0 [] (defaultMemLayout L0)
        phase24WitnessWorld.items = some (envAfterBody, mD) := by
      have hClk : evalDeclClockCond sm0 0 (defaultMemLayout L0) "tick" = some 1 := rfl
      have hSnap : dynStmtsNeedsSnapshot
          [ .forEdge "u" "v" "Edge" [.flux "heat" "u" "v" (.lit 1)]
          , .forEach "a" "Cell"
              [ .letS "d" (.call "room" [.entityField "body" (.var "a") "pos"])
              , .letS "dv" (.call "accel" [.entityField "body" (.var "a") "pos", .var "d"])
              , .shear (.entityT "body" "a" "vel") .addEq (.var "dv") ] ] = false := rfl
      let dSim : DynamicsDecl :=
        { name := "sim_tick", clk := "tick", locality := 1, rewind := .landauer,
          body :=
            [ .forEdge "u" "v" "Edge" [.flux "heat" "u" "v" (.lit 1)]
            , .forEach "a" "Cell"
                [ .letS "d" (.call "room" [.entityField "body" (.var "a") "pos"])
                , .letS "dv" (.call "accel" [.entityField "body" (.var "a") "pos", .var "d"])
                , .shear (.entityT "body" "a" "vel") .addEq (.var "dv") ] ] }
      let wShape : WorldItem := .shapeDecl { name := "room", paramName := "p", paramTy := .i32, retTy := .i32, evalArg := "p", lets := [("outer", .boxS 10 10 10)], body := .diffS (.varS "outer") (.moveS (.sphereS 3) 1 0 0) }
      let wStep : WorldItem := .stepDecl { name := "accel", params := [("pos", .i32), ("d", .i32)], retTy := .i32, body := .ifE (.binop .le (.var "d") (.lit 0)) (.lit 16) (.matchE (.var "pos") [(.variant "Idle" none, .unop .neg (.lit 4)), (.wild, .unop .neg (.lit 2))]) }
      let wLaw1 : WorldItem := .lawDecl { name := "colony_truth", clk := none, expr := .binop .eq (.call "sheaf_h1" [.sliceAll "body" "pos", .var "Edge"]) (.lit 0) }
      let wLaw2 : WorldItem := .lawDecl { name := "energy_init", clk := none, expr := .binop .eq (.var "initial_heat") (.lit 200) }
      let wPrb : WorldItem := .probeDecl { name := "vel0", clk := none, expr := .soacReduce .add (.lit 0) (.sliceAll "body" "vel") }
      have hItemsEq : phase24WitnessWorld.items =
          [ .indexDecl { name := "Cell", kind := .fin 2 }
          , .indexDecl { name := "Edge", kind := .neighbors "Cell" 1 }
          , .clockDecl { name := "tick", rate := .rate1x }
          , .typeDecl { name := "Mode", body := .enumT [("Idle", none), ("Active", none)] }
          , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 100 }
          , .entityDecl { name := "body", indexSet := "Cell", fields := [("pos", .i32), ("vel", .i32)] }
          , wShape, wStep, WorldItem.dynamicsDecl dSim, wLaw1, wLaw2, wPrb ] := rfl
      rw [hItemsEq]
      conv => lhs; unfold evalDeclWorldItems; unfold evalDeclWorldItems; unfold evalDeclWorldItems; unfold evalDeclWorldItems; unfold evalDeclWorldItems; unfold evalDeclWorldItems; unfold evalDeclWorldItems; unfold evalDeclWorldItems; unfold evalDeclWorldItems
      dsimp only [dSim]; rw [hClk]; dsimp only
      have h1ne0 : ¬((1 : BitVec 128) = 0) := by decide
      simp only [h1ne0, ↓reduceIte, hSnap, Bool.false_eq_true]
      dsimp only [evalDeclDynStmts]
      rw [hEdgeStmt]; dsimp only [evalDeclDynStmts]
      rw [hBodyStmt]; rfl
    obtain ⟨mFin, hmFin, _⟩ := declWriteI32_of_WF L0 mD .state 0
      (evalBinop .i32 .add 0 (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1 hwfD (by simp [segSizeOf, L0])
    have hNextTick : (evalBinop .i32 .add 0 (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1 =
        Val.maskToWidth 32 (BitVec.ofNat 128 1) := by decide
    refine ⟨mFin, ?_⟩
    rw [hItems]; dsimp only; rw [hmFin, hNextTick]; rfl
  exact phase24Witness_from_staged phase24WitnessWorld env0 L0 sm0
    hEnv hChk (by decide) hLay (by decide) (by decide) (by decide) (by decide) hEv

private theorem phase24_witness2_ok :
    ∃ res, lowerDecl phase24PoolChanWitness = some res ∧
      progDirectLowerable res.slotMap phase24PoolChanWitness = true ∧
      wgslZeroFloatAudit res.wgsl = true ∧
      0 < (extractDeclWgslTaskPhases res.slotMap phase24PoolChanWitness).length ∧
      (∃ m1 ret, evalDeclStep phase24PoolChanWitness (defaultMemLayout res.layout) = some (m1, ret) ∧
        ret = Val.maskToWidth 32 (BitVec.ofNat 128 1) ∧
        ∃ fuel cov, evalStep res.core "step_world" (defaultMemLayout res.layout) fuel = some (m1, cov, Val.scalar ret)) := by
  let env0 : DeclEnv :=
    { typeNames := []
      indices := [{ name := "Cell", card := 2, diameter := 2, neighborBase := none, neighborRadius := 0 }]
      pools := [{ name := "Items", maxCap := 2 }]
      clocks := [{ name := "tick", rate := .rate1x }, { name := "on_heat", rate := .whenClock "heat" }]
      fields :=
        [ { name := "src", indexSet := "Cell", ty := .i32, clk := none }
        , { name := "heat", indexSet := "Cell", ty := .i32, clk := none } ]
      channels :=
        [ { name := "cmd_in", cap := 2, ty := .i32, dir := .input }
        , { name := "obs_out", cap := 2, ty := .i32, dir := .output } ]
      entities := [], shapes := [], steps := [], cortices := [] }
  let L0 : MemoryLayout :=
    { stateBytes := 64, inputBytes := 64, tableBytes := 64,
      outputBytes := 64, evalBytes := 64, scratchBytes := 64, maxAstNodes := 16384 }
  let sm0 : DeclSlotMap :=
    { fields :=
        [ { name := "src", indexSet := "Cell", card := 2, off := 4, bytes := 8, initVal := 1 }
        , { name := "heat", indexSet := "Cell", card := 2, off := 12, bytes := 8, initVal := 1 } ]
      entityFields := []
      pools := [{ name := "Items", countOff := 20, activeOff := 24, dataOff := 32, maxCap := 2, totalBytes := 20 }]
      channels :=
        [ { name := "cmd_in", seg := .input, headOff := 0, dataOff := 4, cap := 2, totalBytes := 12, dir := .input }
        , { name := "obs_out", seg := .output, headOff := 0, dataOff := 4, cap := 2, totalBytes := 12, dir := .output } ]
      cortices := [], shapes := [], steps := [], enums := [], laws := []
      domains := [("Cell", 2), ("Items", 2)], neighbors := []
      clocks := [{ name := "tick", rate := .rate1x }, { name := "on_heat", rate := .whenClock "heat" }]
      usedStateBytes := 40, usedInputBytes := 12, usedTableBytes := 0,
      usedOutputBytes := 12, usedEvalBytes := 0 }
  have hEnv : buildDeclEnv phase24PoolChanWitness = some env0 := by decide
  have hChk : checkDeclProg phase24PoolChanWitness = true := by
    unfold checkDeclProg checkDeclProgReport; rw [hEnv]; decide
  have hLay : layoutOfDecl phase24PoolChanWitness = some (L0, sm0) := by
    unfold layoutOfDecl; rw [hEnv]; decide
  have hEv : ∃ m1, evalDeclStep phase24PoolChanWitness (defaultMemLayout L0) =
      some (m1, Val.maskToWidth 32 (BitVec.ofNat 128 1)) := by
    unfold evalDeclStep; rw [hLay]; dsimp only
    have hTick0 : declReadI32 (defaultMemLayout L0) .state 0 = some 0 := by decide
    rw [hTick0]; dsimp only
    have hwf0 : (defaultMemLayout L0).WFLayout L0 := defaultMemLayout_WF L0
    obtain ⟨mSnap, hmSnap, hwfSnap⟩ := evalDeclCopyStateToScratch_of_WF_10 L0 (defaultMemLayout L0) hwf0 rfl rfl
    have hNoInitC : sm0.lookupInitialFieldConst "c" = none := rfl
    have hNoInitV : sm0.lookupInitialFieldConst "v" = none := rfl
    -- `forEach "c" "Cell" [shear heat[c] += prev src[c]]`
    have hShearIter : ∀ (e : Env) (m : Mem) (vc : BitVec 128), m.WFLayout L0 →
        envLookup e "c" = some (.scalar vc) →
        ∃ m', evalDeclDynStmt phase24PoolChanWitness sm0 defaultDeclExprFuel e m
          (.shear (.fieldT "heat" "c") .addEq (.unop .prev (.indexGet "src" (.var "c")))) =
          some (e, m') ∧ m'.WFLayout L0 := by
      intro e m vc hwf hc
      obtain ⟨vsrc, hrsrc⟩ := declReadI32_of_WF L0 m .scratch _ hwf (declElemByteOff_card2_bound 4 vc (Or.inl rfl))
      obtain ⟨vht, hrht⟩ := declReadI32_of_WF L0 m .state _ hwf (declElemByteOff_card2_bound 12 vc (Or.inr (Or.inl rfl)))
      obtain ⟨m', hwht, hwf'⟩ := declWriteI32_of_WF L0 m .state _ (declWrapAdd32 vht vsrc) hwf (declElemByteOff_card2_bound 12 vc (Or.inr (Or.inl rfl)))
      refine ⟨m', ?_, hwf'⟩
      simp [evalDeclDynStmt, sm0, DeclSlotMap.lookupField, hNoInitC, hc, scalarOf, evalDeclExprFull, defaultDeclExprFuel,
        declExprIsPureCore, evalDeclExpr, hrsrc, hrht, hwht]
    let u1 := (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 0)) (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1
    obtain ⟨m1, hm1, hwf1⟩ := hShearIter (envSet [] "c" (.scalar 0)) mSnap 0 hwfSnap (envLookup_set_self _ _ _)
    let eC1 := envSet (envSet [] "c" (.scalar 0)) "c" (.scalar u1)
    obtain ⟨m2, hm2, hwf2⟩ := hShearIter eC1 m1 u1 hwf1 (envLookup_set_self _ _ _)
    let eAfterLoop := envSet eC1 "c" (.scalar (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 1)) (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1)
    -- `spawn "Items" (.lit 7)`
    obtain ⟨cnt, hrcnt⟩ := declReadI32_of_WF L0 m2 .state 20 hwf2 (by simp [segSizeOf, L0])
    obtain ⟨m3, hw3, hwf3⟩ := declWriteI32_of_WF L0 m2 .state _ 1 hwf2 (declElemByteOff_card2_bound 24 cnt (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))
    obtain ⟨m4, hw4, hwf4⟩ := declWriteI32_of_WF L0 m3 .state _ (Val.maskToWidth 32 (BitVec.ofNat 128 7)) hwf3 (declElemByteOff_card2_bound 32 cnt (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))
    obtain ⟨m5, hw5, hwf5⟩ := declWriteI32_of_WF L0 m4 .state 20
      (declClampIdx 2 (evalBinop .i32 .add cnt (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1) hwf4 (by simp [segSizeOf, L0])
    -- `popChan "v" "cmd_in"` (read-only input channel: preserves `m5`)
    obtain ⟨hdIn, hrHdIn⟩ := declReadI32_of_WF L0 m5 .input 0 hwf5 (by simp [segSizeOf, L0])
    obtain ⟨vIn, hrVIn⟩ := declReadI32_of_WF L0 m5 .input _ hwf5 (declElemByteOff_card2_bound 4 hdIn (Or.inl rfl))
    let eAfterPop := envSet eAfterLoop "v" (.scalar vIn)
    -- `pushChan "obs_out" (.var "v")`
    obtain ⟨hdOut, hrHdOut⟩ := declReadI32_of_WF L0 m5 .output 0 hwf5 (by simp [segSizeOf, L0])
    obtain ⟨m7, hw7, hwf7⟩ := declWriteI32_of_WF L0 m5 .output _ vIn hwf5 (declElemByteOff_card2_bound 4 hdOut (Or.inl rfl))
    obtain ⟨m8, hw8, hwf8⟩ := declWriteI32_of_WF L0 m7 .output 0
      (declClampIdx 2 (evalBinop .i32 .add hdOut (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1) hwf7 (by simp [segSizeOf, L0])
    -- `retire_when` (`when heat` clock -> `forEach "slot" "Items" [retire "Items" "slot"]`)
    have hRetireIter : ∀ (e : Env) (m : Mem) (vsl : BitVec 128), m.WFLayout L0 →
        envLookup e "slot" = some (.scalar vsl) →
        ∃ m', evalDeclDynStmt phase24PoolChanWitness sm0 defaultDeclExprFuel e m (.retire "Items" "slot") =
          some (e, m') ∧ m'.WFLayout L0 := by
      intro e m vsl hwf hsl
      obtain ⟨mA, hwA, hwfA⟩ := declWriteI32_of_WF L0 m .state _ 0 hwf (declElemByteOff_card2_bound 24 vsl (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))
      obtain ⟨cnt2, hrcnt2⟩ := declReadI32_of_WF L0 mA .state 20 hwfA (by simp [segSizeOf, L0])
      let decVal := if ((evalBinop .i32 .gt cnt2 0).1 != 0) then (evalBinop .i32 .sub cnt2 (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1 else 0
      obtain ⟨mB, hwB, hwfB⟩ := declWriteI32_of_WF L0 mA .state 20 decVal hwfA (by simp [segSizeOf, L0])
      refine ⟨mB, ?_, hwfB⟩
      simp only [evalDeclDynStmt, sm0, DeclSlotMap.lookupPool, List.find?, beq_self_eq_true, hsl, scalarOf,
        Option.bind_some, hwA, hrcnt2]
      simpa [decVal] using hwB
    obtain ⟨vHeat0, hrHeat0⟩ := declReadI32_of_WF L0 m8 .state 12 hwf8 (by simp [segSizeOf, L0])
    let dRetire : DynamicsDecl :=
      { name := "retire_when", clk := "on_heat", locality := 0, rewind := .none,
        body := [ .forEach "slot" "Items" [ .retire "Items" "slot" ] ] }
    have hWhen : ∃ eF mF, evalDeclWorldItems phase24PoolChanWitness sm0 defaultDeclExprFuel 0 eAfterPop m8
        [ WorldItem.dynamicsDecl dRetire ] = some (eF, mF) ∧ mF.WFLayout L0 := by
      have hClkWhen : evalDeclClockCond sm0 0 m8 "on_heat" = some (evalBinop .i32 .ne vHeat0 0).1 := by
        unfold evalDeclClockCond
        have h1 : sm0.lookupClock "on_heat" = some { name := "on_heat", rate := .whenClock "heat" } := rfl
        have h2 : sm0.lookupField "heat" = some { name := "heat", indexSet := "Cell", card := 2, off := 12, bytes := 8, initVal := 1 } := rfl
        rw [h1]; dsimp only; rw [h2]; dsimp only; rw [hrHeat0]; rfl
      unfold evalDeclWorldItems; dsimp only [dRetire]; rw [hClkWhen]; dsimp only
      by_cases hc0 : (evalBinop .i32 .ne vHeat0 0).1 = 0
      · simp only [hc0, ↓reduceIte]; exact ⟨eAfterPop, m8, rfl, hwf8⟩
      · simp only [hc0, ↓reduceIte]
        have hSnapW : dynStmtsNeedsSnapshot [ .forEach "slot" "Items" [ .retire "Items" "slot" ] ] = false := rfl
        simp only [hSnapW, Bool.false_eq_true, ↓reduceIte]
        obtain ⟨m9, hm9, hwf9⟩ := hRetireIter (envSet eAfterPop "slot" (.scalar 0)) m8 0 hwf8 (envLookup_set_self _ _ _)
        let eS1 := envSet (envSet eAfterPop "slot" (.scalar 0)) "slot" (.scalar u1)
        let u2 := (evalBinop .i32 .add (Val.maskToWidth 32 (BitVec.ofNat 128 1)) (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1
        obtain ⟨m10, hm10, hwf10⟩ := hRetireIter eS1 m9 u1 hwf9 (envLookup_set_self _ _ _)
        have hCdIt : sm0.domainCard "Items" = some 2 := rfl
        refine ⟨envSet eS1 "slot" (.scalar u2), m10, ?_, hwf10⟩
        dsimp only [evalDeclDynStmts]; unfold evalDeclDynStmt; rw [hCdIt]
        dsimp only [evalDeclCountLoop, evalDeclDynStmts]
        rw [hm9]; dsimp only [evalDeclCountLoop, evalDeclDynStmts]
        rw [hm10]; rfl
    obtain ⟨eF, mF, hmF, hwfF⟩ := hWhen
    have hLoopStmt : evalDeclDynStmt phase24PoolChanWitness sm0 defaultDeclExprFuel [] mSnap
        (.forEach "c" "Cell" [ .shear (.fieldT "heat" "c") .addEq (.unop .prev (.indexGet "src" (.var "c"))) ]) =
        some (eAfterLoop, m2) := by
      have hCdC : sm0.domainCard "Cell" = some 2 := rfl
      unfold evalDeclDynStmt; rw [hCdC]
      dsimp only [evalDeclCountLoop, evalDeclDynStmts]
      rw [hm1]; dsimp only [evalDeclCountLoop, evalDeclDynStmts]
      rw [hm2]
    have hSpawnStmt : evalDeclDynStmt phase24PoolChanWitness sm0 defaultDeclExprFuel eAfterLoop m2
        (.spawn "Items" (.lit 7)) = some (eAfterLoop, m5) := by
      have hP : sm0.lookupPool "Items" = some { name := "Items", countOff := 20, activeOff := 24, dataOff := 32, maxCap := 2, totalBytes := 20 } := rfl
      have h7 : evalDeclExprFull phase24PoolChanWitness sm0 defaultDeclExprFuel false eAfterLoop m2 (.lit 7) =
          some (Val.maskToWidth 32 (BitVec.ofNat 128 7)) := rfl
      unfold evalDeclDynStmt; rw [hP, h7]; dsimp only; rw [hrcnt]; dsimp only
      rw [hw3]; dsimp only; rw [hw4]; dsimp only; rw [hw5]; rfl
    have hPopStmt : evalDeclDynStmt phase24PoolChanWitness sm0 defaultDeclExprFuel eAfterLoop m5
        (.popChan "v" "cmd_in") = some (eAfterPop, m5) := by
      have hC : sm0.lookupChan "cmd_in" = some { name := "cmd_in", seg := .input, headOff := 0, dataOff := 4, cap := 2, totalBytes := 12, dir := .input } := rfl
      unfold evalDeclDynStmt; rw [hC]; dsimp only; rw [hrHdIn]; dsimp only; rw [hrVIn]; rfl
    have hPushStmt : evalDeclDynStmt phase24PoolChanWitness sm0 defaultDeclExprFuel eAfterPop m5
        (.pushChan "obs_out" (.var "v")) = some (eAfterPop, m8) := by
      have hC : sm0.lookupChan "obs_out" = some { name := "obs_out", seg := .output, headOff := 0, dataOff := 4, cap := 2, totalBytes := 12, dir := .output } := rfl
      have hvE : evalDeclExprFull phase24PoolChanWitness sm0 defaultDeclExprFuel false eAfterPop m5 (.var "v") = some vIn := by
        unfold defaultDeclExprFuel; conv => lhs; unfold evalDeclExprFull
        have hpureV : declExprIsPureCore sm0 (.var "v") = true := rfl
        simp only [hpureV, ↓reduceIte, evalDeclExpr, hNoInitV, eAfterPop, envLookup_set_self]
        rfl
      unfold evalDeclDynStmt; rw [hC, hvE]; dsimp only; rw [hrHdOut]; dsimp only; rw [hw7]; dsimp only; rw [hw8]; rfl
    have hItems : evalDeclWorldItems phase24PoolChanWitness sm0 defaultDeclExprFuel 0 [] (defaultMemLayout L0)
        phase24PoolChanWitness.items = some (eF, mF) := by
      let dIo : DynamicsDecl :=
        { name := "io_step", clk := "tick", locality := 0, rewind := .none,
          body :=
            [ .forEach "c" "Cell" [ .shear (.fieldT "heat" "c") .addEq (.unop .prev (.indexGet "src" (.var "c"))) ]
            , .spawn "Items" (.lit 7)
            , .popChan "v" "cmd_in"
            , .pushChan "obs_out" (.var "v") ] }
      have hItemsEq : phase24PoolChanWitness.items =
          [ .indexDecl { name := "Cell", kind := .fin 2 }
          , .clockDecl { name := "tick", rate := .rate1x }
          , .clockDecl { name := "on_heat", rate := .whenClock "heat" }
          , .fieldDecl { name := "src", indexSet := "Cell", ty := .i32, initVal := 1 }
          , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 1 }
          , .poolDecl { name := "Items", maxCap := 2 }
          , .channelDecl { name := "cmd_in", dir := .input, ty := .i32, cap := 2 }
          , .channelDecl { name := "obs_out", dir := .output, ty := .i32, cap := 2 }
          , WorldItem.dynamicsDecl dIo, WorldItem.dynamicsDecl dRetire ] := rfl
      have hClkT : evalDeclClockCond sm0 0 (defaultMemLayout L0) "tick" = some 1 := rfl
      have hSnapT : dynStmtsNeedsSnapshot dIo.body = true := rfl
      have h40 : sm0.usedStateBytes / 4 = 10 := by decide
      rw [hItemsEq]
      conv => lhs; unfold evalDeclWorldItems; unfold evalDeclWorldItems; unfold evalDeclWorldItems; unfold evalDeclWorldItems; unfold evalDeclWorldItems; unfold evalDeclWorldItems; unfold evalDeclWorldItems; unfold evalDeclWorldItems; unfold evalDeclWorldItems
      rw [hClkT]; dsimp only
      have h1ne0 : ¬((1 : BitVec 128) = 0) := by decide
      simp only [h1ne0, ↓reduceIte, hSnapT, h40]
      rw [hmSnap]; dsimp only [dIo, evalDeclDynStmts]
      rw [hLoopStmt]; dsimp only [evalDeclDynStmts]
      rw [hSpawnStmt]; dsimp only [evalDeclDynStmts]
      rw [hPopStmt]; dsimp only [evalDeclDynStmts]
      rw [hPushStmt]; dsimp only
      exact hmF
    obtain ⟨mFin, hmFin, _⟩ := declWriteI32_of_WF L0 mF .state 0
      (evalBinop .i32 .add 0 (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1 hwfF (by simp [segSizeOf, L0])
    have hNextTick : (evalBinop .i32 .add 0 (Val.maskToWidth 32 (BitVec.ofNat 128 1))).1 =
        Val.maskToWidth 32 (BitVec.ofNat 128 1) := by decide
    refine ⟨mFin, ?_⟩
    rw [hItems]; dsimp only; rw [hmFin, hNextTick]; rfl
  exact phase24Witness_from_staged phase24PoolChanWitness env0 L0 sm0
    hEnv hChk (by decide) hLay (by decide) (by decide) (by decide) (by decide) hEv

/-- **Phase 24 Concrete Anti-Vacuity Witness Theorem**:
    1. `phase24WitnessWorld` (`shape` + `step` `.call`s + `flux` + `shear` + `law` (`sheaf_h1`/`initial_heat`) + `probe`)
       and `phase24PoolChanWitness` (`pool` `spawn`/`retire` + `channel` `popChan`/`pushChan` + `when` clock + `prev`)
       BOTH lower cleanly, pass `wgslZeroFloatAudit`, extract non-empty parallel WGSL task phases,
       AND match `evalDeclStep == evalStep` on `step_world`!
    2. All 4 negative worlds (`BadClock`, `BadCall`, `BadFreeVar`, `BadReserved`) are rejected (`none`)! -/
theorem phase24_anti_vacuity_witnesses :
    (∃ res, lowerDecl phase24WitnessWorld = some res ∧
      progDirectLowerable res.slotMap phase24WitnessWorld = true ∧
      wgslZeroFloatAudit res.wgsl = true ∧
      0 < (extractDeclWgslTaskPhases res.slotMap phase24WitnessWorld).length ∧
      (∃ m1 ret, evalDeclStep phase24WitnessWorld (defaultMemLayout res.layout) = some (m1, ret) ∧
        ret = Val.maskToWidth 32 (BitVec.ofNat 128 1) ∧
        ∃ fuel cov, evalStep res.core "step_world" (defaultMemLayout res.layout) fuel = some (m1, cov, Val.scalar ret))) ∧
    (∃ res, lowerDecl phase24PoolChanWitness = some res ∧
      progDirectLowerable res.slotMap phase24PoolChanWitness = true ∧
      wgslZeroFloatAudit res.wgsl = true ∧
      0 < (extractDeclWgslTaskPhases res.slotMap phase24PoolChanWitness).length ∧
      (∃ m1 ret, evalDeclStep phase24PoolChanWitness (defaultMemLayout res.layout) = some (m1, ret) ∧
        ret = Val.maskToWidth 32 (BitVec.ofNat 128 1) ∧
        ∃ fuel cov, evalStep res.core "step_world" (defaultMemLayout res.layout) fuel = some (m1, cov, Val.scalar ret))) ∧
    lowerDecl phase24BadClockWorld = none ∧
    lowerDecl phase24UnresolvedCallWorld = none ∧
    lowerDecl phase24FreeVarWorld = none ∧
    lowerDecl phase24ReservedVarWorld = none :=
  ⟨phase24_witness1_ok, phase24_witness2_ok, by decide, by decide, by decide, by decide⟩

end WrelaSpec
