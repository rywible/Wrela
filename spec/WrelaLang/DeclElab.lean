/-
  WrelaLang.DeclElab — Bidirectional Type, Index, Clock, Blanket, Shear, Flux, SOAC &
  Locality Elaborator for `.Wrela 2.0` (Phase 34).

  Replaces the permissive legacy pass with a strict bidirectional elaborator returning
  a fully typed AST (`TypedDeclProg`) or exact spanned `WrelaCore.Diag` codes:
  - `E3001`: Type mismatch (operands, calls, `vec3`, `if`/`match`, `step` return, `law`/`test` bool).
  - `E3002`: Unknown identifier (var, step, shape, builtin, domain, pool, clock, field, entity, channel, htable, type).
  - `E3003`: Duplicate declaration or unknown entity/record field.
  - `E3004`: Index domain mismatch, non-pow2 `morton2d`/`morton3d`, zero-size domain/pool/channel/htable, or invalid `idx<Dom>`.
  - `E3005`: Blanket isolation violation (`blanket(a)` accessing raw `@world`, `@actuator` reads, `@sensorium` writes,
             shadowing `a`, cross-agent `b ≠ a`, state/mutation inside pure `step`, or mutation in `law`/`probe`/`test`).
  - `E3006`: Lustre clock mismatch without `hold`, write from mismatched clock, or `prev` on non-state-backed expression.
  - `E3007`: Non-exhaustive `match` or invalid variant/payload pattern.
  - `E3008`: Non-bijective `shear` (direct or transitive `let`-aliased target appears in RHS) or incompatible `+=`/`^=` type.
  - `E3009`: Non-conserving `flux` (outside matching `for (u, v) : Edge`, duplicate/shadowed endpoints, or domain/type mismatch).
  - `E3010`: Non-associative/non-commutative SOAC operator (`sub` rejected in `reduce`/`scan`/`scatter`).
  - `E3011`: Locality radius exceeded, recursive `step` call cycle, invalid `shape` `rep(0,...)`, invalid `delay(0)`, or zero capacity/seeds/ticks.

  Proves `elabDeclProg_sound`: every accepted `TypedDeclProg` satisfies `TypedProgSound`
  (topologies well-formed, shapes well-formed, `step` call graph acyclic & pure, every
  expression well-typed and clock-consistent, every `match` exhaustive, every `shear`
  bijective even across `let`-aliases, every `flux` conserving with live edge binders,
  every `blanket(a)` isolated without shadowing, SOACs associative, and locality bounded).

  Strict 3-axiom TCB hygiene: zero `sorry`, `admit`, `axiom`, `native_decide`, `Float`,
  `unsafe`, `partial`, `opaque`, `extern`.
-/
import WrelaCore
import WrelaLang.Topology
import WrelaLang.DeclAST
import WrelaLang.SceneAccess
import WrelaLang.DeclSpanLex

namespace WrelaLang

open WrelaCore

/-! ## 1. Clocks, Blanket Scopes, State Dependencies & Typed AST -/

inductive ClockId where
  | always
  | clk (name : String)
  deriving Repr, DecidableEq, BEq, Inhabited

def ClockId.compat (a b : ClockId) : Bool :=
  match a, b with
  | .always, _ => true
  | _, .always => true
  | .clk x, .clk y => x == y

def ClockId.join (a b : ClockId) : Option ClockId :=
  match a, b with
  | .always, c => some c
  | c, .always => some c
  | .clk x, .clk y => if x == y then some (.clk x) else none

inductive BlanketScope where
  | world
  | agent (agentVar : String)
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Resolve effective blanket role: any explicit tag (`@world`, `@sensorium`, `@mind`, `@actuator`)
    is respected verbatim; only `.implicit` (no tag written) falls back to the naming convention. -/
def effectiveBlanket (name : String) (explicit : BlanketKind) : BlanketKind :=
  match explicit with
  | .implicit =>
      if name.startsWith "sensorium" then .sensorium
      else if name.startsWith "mind" then .mind
      else if name.startsWith "actuator" then .actuator
      else .world
  | bk => bk

/-- State dependency atom tracked transitively through `let` bindings for shear bijectivity (`E3008`). -/
inductive StateDep where
  | varDep (name : String)
  | fieldDep (name : String)
  | entityDep (ent : String) (fld : String)
  deriving Repr, DecidableEq, BEq, ReflBEq, LawfulBEq

/-- Dependency paths are not evidence of distinct reads. Collapse aliases
    at every binding boundary, before later references can duplicate them.
    Shear and scatter admission test membership, never path multiplicity. -/
def compactStateDeps (xs : List StateDep) : List StateDep := xs.eraseDups

theorem compactStateDeps_contains (xs : List StateDep) (d : StateDep) :
    (compactStateDeps xs).contains d = xs.contains d := by
  simp [compactStateDeps]

theorem compactStateDeps_shear (xs extra : List StateDep) (d : StateDep) :
    (compactStateDeps (xs ++ extra)).contains d = (xs.contains d || extra.contains d) := by
  rw [compactStateDeps_contains, List.contains_append]

def shearTargetDep : ShearTarget → StateDep
  | .varT v => .varDep v
  | .fieldT f _ | .field2T f _ _ => .fieldDep f
  | .entityT e _ fld | .entity2T e _ _ fld => .entityDep e fld

/-- Fully typed `.Wrela 2.0` expression carrying its inferred/checked type, clock, blanket scope, and span. -/
inductive TypedExpr where
  | lit (span : Span) (ty : DeclTy) (clk : ClockId) (scope : BlanketScope) (n : Nat)
  | boolLit (span : Span) (clk : ClockId) (scope : BlanketScope) (b : Bool)
  | strLit (span : Span) (clk : ClockId) (scope : BlanketScope) (s : String)
  | var (span : Span) (ty : DeclTy) (clk : ClockId) (scope : BlanketScope) (name : String)
  | vec3Lit (span : Span) (elemTy : DeclTy) (clk : ClockId) (scope : BlanketScope)
      (x y z : TypedExpr)
  | binop (span : Span) (ty : DeclTy) (clk : ClockId) (scope : BlanketScope)
      (op : DeclBinOp) (a b : TypedExpr)
  | unop (span : Span) (ty : DeclTy) (clk : ClockId) (scope : BlanketScope)
      (op : DeclUnOp) (a : TypedExpr)
  | call (span : Span) (ty : DeclTy) (clk : ClockId) (scope : BlanketScope)
      (fn : String) (args : List TypedExpr)
  | indexGet (span : Span) (ty : DeclTy) (clk : ClockId) (scope : BlanketScope)
      (base : String) (dom : String) (idx : TypedExpr)
  | indexGet2 (span : Span) (ty : DeclTy) (clk : ClockId) (scope : BlanketScope)
      (base : String) (dom1 dom2 : String) (i1 i2 : TypedExpr)
  | entityField (span : Span) (ty : DeclTy) (clk : ClockId) (scope : BlanketScope)
      (ent : String) (dom : String) (idx : TypedExpr) (fld : String)
  | entityField2 (span : Span) (ty : DeclTy) (clk : ClockId) (scope : BlanketScope)
      (ent : String) (dom1 dom2 : String) (i1 i2 : TypedExpr) (fld : String)
  | fieldGet (span : Span) (ty : DeclTy) (clk : ClockId) (scope : BlanketScope)
      (base : TypedExpr) (fld : String)
  | sliceAll (span : Span) (elemTy : DeclTy) (clk : ClockId) (scope : BlanketScope)
      (ent : String) (dom : String) (fld : String)
  | letE (span : Span) (ty : DeclTy) (clk : ClockId) (scope : BlanketScope)
      (name : String) (val body : TypedExpr)
  | ifE (span : Span) (ty : DeclTy) (clk : ClockId) (scope : BlanketScope)
      (cond thn els : TypedExpr)
  | matchE (span : Span) (ty : DeclTy) (clk : ClockId) (scope : BlanketScope)
      (scrut : TypedExpr) (arms : List (DeclPat × TypedExpr))
  | repeatE (span : Span) (ty : DeclTy) (clk : ClockId) (scope : BlanketScope)
      (maxSteps : Nat) (accVar : String) (init body : TypedExpr)
  | foldE (span : Span) (ty : DeclTy) (clk : ClockId) (scope : BlanketScope)
      (idxVar dom accVar : String) (init body : TypedExpr)
  | forExpr (span : Span) (elemTy : DeclTy) (clk : ClockId) (scope : BlanketScope)
      (idxVar dom : String) (body : TypedExpr)
  | soacMap (span : Span) (elemTy : DeclTy) (clk : ClockId) (scope : BlanketScope)
      (idxVar dom : String) (body : TypedExpr)
  | soacReduce (span : Span) (ty : DeclTy) (clk : ClockId) (scope : BlanketScope)
      (op : SoacOp) (init src : TypedExpr)
  | soacScan (span : Span) (ty : DeclTy) (clk : ClockId) (scope : BlanketScope)
      (op : SoacOp) (init src : TypedExpr)
  | soacScatter (span : Span) (ty : DeclTy) (clk : ClockId) (scope : BlanketScope)
      (op : SoacOp) (dst : String) (idx src : TypedExpr)
  deriving Repr, BEq

def TypedExpr.ty : TypedExpr → DeclTy
  | .lit _ t _ _ _ | .var _ t _ _ _ | .binop _ t _ _ _ _ _ | .unop _ t _ _ _ _
  | .call _ t _ _ _ _ | .indexGet _ t _ _ _ _ _ | .indexGet2 _ t _ _ _ _ _ _ _
  | .entityField _ t _ _ _ _ _ _ | .entityField2 _ t _ _ _ _ _ _ _ _
  | .fieldGet _ t _ _ _ _ | .letE _ t _ _ _ _ _ | .ifE _ t _ _ _ _ _
  | .matchE _ t _ _ _ _ | .repeatE _ t _ _ _ _ _ _ | .foldE _ t _ _ _ _ _ _ _
  | .soacReduce _ t _ _ _ _ _ | .soacScan _ t _ _ _ _ _ | .soacScatter _ t _ _ _ _ _ _ => t
  | .boolLit _ _ _ _ => .bool
  | .strLit _ _ _ _ => .named "__str"
  | .vec3Lit _ et _ _ _ _ _ => .vec3 et
  | .sliceAll _ et _ _ _ _ _ => et
  | .forExpr _ et _ _ _ _ _ => et
  | .soacMap _ et _ _ _ _ _ => et

def TypedExpr.clk : TypedExpr → ClockId
  | .lit _ _ c _ _ | .boolLit _ c _ _ | .strLit _ c _ _ | .var _ _ c _ _
  | .vec3Lit _ _ c _ _ _ _ | .binop _ _ c _ _ _ _ | .unop _ _ c _ _ _
  | .call _ _ c _ _ _ | .indexGet _ _ c _ _ _ _ | .indexGet2 _ _ c _ _ _ _ _ _
  | .entityField _ _ c _ _ _ _ _ | .entityField2 _ _ c _ _ _ _ _ _ _
  | .fieldGet _ _ c _ _ _ | .sliceAll _ _ c _ _ _ _ | .letE _ _ c _ _ _ _
  | .ifE _ _ c _ _ _ _ | .matchE _ _ c _ _ _ | .repeatE _ _ c _ _ _ _ _
  | .foldE _ _ c _ _ _ _ _ _ | .forExpr _ _ c _ _ _ _ | .soacMap _ _ c _ _ _ _
  | .soacReduce _ _ c _ _ _ _ | .soacScan _ _ c _ _ _ _ | .soacScatter _ _ c _ _ _ _ _ => c

def TypedExpr.scope : TypedExpr → BlanketScope
  | .lit _ _ _ s _ | .boolLit _ _ s _ | .strLit _ _ s _ | .var _ _ _ s _
  | .vec3Lit _ _ _ s _ _ _ | .binop _ _ _ s _ _ _ | .unop _ _ _ s _ _
  | .call _ _ _ s _ _ | .indexGet _ _ _ s _ _ _ | .indexGet2 _ _ _ s _ _ _ _ _
  | .entityField _ _ _ s _ _ _ _ | .entityField2 _ _ _ s _ _ _ _ _ _
  | .fieldGet _ _ _ s _ _ | .sliceAll _ _ _ s _ _ _ | .letE _ _ _ s _ _ _
  | .ifE _ _ _ s _ _ _ | .matchE _ _ _ s _ _ | .repeatE _ _ _ s _ _ _ _
  | .foldE _ _ _ s _ _ _ _ _ | .forExpr _ _ _ s _ _ _ | .soacMap _ _ _ s _ _ _
  | .soacReduce _ _ _ s _ _ _ | .soacScan _ _ _ s _ _ _ | .soacScatter _ _ _ s _ _ _ _ => s

def TypedExpr.span : TypedExpr → Span
  | .lit s _ _ _ _ | .boolLit s _ _ _ | .strLit s _ _ _ | .var s _ _ _ _
  | .vec3Lit s _ _ _ _ _ _ | .binop s _ _ _ _ _ _ | .unop s _ _ _ _ _
  | .call s _ _ _ _ _ | .indexGet s _ _ _ _ _ _ | .indexGet2 s _ _ _ _ _ _ _ _
  | .entityField s _ _ _ _ _ _ _ | .entityField2 s _ _ _ _ _ _ _ _ _
  | .fieldGet s _ _ _ _ _ | .sliceAll s _ _ _ _ _ _ | .letE s _ _ _ _ _ _
  | .ifE s _ _ _ _ _ _ | .matchE s _ _ _ _ _ | .repeatE s _ _ _ _ _ _ _
  | .foldE s _ _ _ _ _ _ _ _ | .forExpr s _ _ _ _ _ _ | .soacMap s _ _ _ _ _ _
  | .soacReduce s _ _ _ _ _ _ | .soacScan s _ _ _ _ _ _ | .soacScatter s _ _ _ _ _ _ _ => s

/-- Typed dynamics statement. -/
inductive TypedDynStmt where
  | letS (span : Span) (clk : ClockId) (scope : BlanketScope) (name : String) (val : TypedExpr)
  | store (span : Span) (clk : ClockId) (scope : BlanketScope) (fieldName idxVar : String)
      (tgtTy : DeclTy) (rhs : TypedExpr)
  | shear (span : Span) (clk : ClockId) (scope : BlanketScope) (tgt : ShearTarget)
      (tgtTy : DeclTy) (op : ShearOp) (rhs : TypedExpr)
  | flux (span : Span) (clk : ClockId) (scope : BlanketScope) (fieldName uVar vVar baseDom : String)
      (fieldTy : DeclTy) (qty : TypedExpr)
  | forEach (span : Span) (clk : ClockId) (scope : BlanketScope) (varName dom : String)
      (body : List TypedDynStmt)
  | forEdge (span : Span) (clk : ClockId) (scope : BlanketScope) (uVar vVar edgeDom baseDom : String)
      (radius : Nat) (body : List TypedDynStmt)
  | spawn (span : Span) (clk : ClockId) (scope : BlanketScope) (poolName : String) (init : TypedExpr)
  | retire (span : Span) (clk : ClockId) (scope : BlanketScope) (poolName idxVar : String)
  | pushChan (span : Span) (clk : ClockId) (scope : BlanketScope) (chanName : String) (val : TypedExpr)
  | popChan (span : Span) (clk : ClockId) (scope : BlanketScope) (bindName chanName : String)
      (valTy : DeclTy)
  deriving Repr, BEq

/-! ## 2. Static Elaboration Environment (`ElabEnv`) -/

structure FieldInfo where
  name : String
  dom : String
  ty : DeclTy
  clk : ClockId
  blanket : BlanketKind
  deriving Repr, BEq

structure EntityInfo where
  name : String
  dom : String
  fields : List (String × DeclTy)
  clk : ClockId
  blanket : BlanketKind
  deriving Repr, BEq

structure HTableInfo where
  name : String
  cap : Nat
  probe : Nat
  keyTy : DeclTy
  valTy : DeclTy
  clk : ClockId
  blanket : BlanketKind
  deriving Repr, BEq

structure ChannelInfo where
  name : String
  cap : Nat
  ty : DeclTy
  dir : ChannelDir
  deriving Repr, BEq

structure EdgeDomInfo where
  name : String
  baseDom : String
  radius : Nat
  boundary : BoundaryMode
  deriving Repr, BEq

structure ElabEnv where
  types : List (String × TypeBody) := []
  variants : List (String × String × Option DeclTy) := []
  topologies : List (String × Topology) := []
  prodDoms : List (String × String × String) := []
  edgeDoms : List EdgeDomInfo := []
  pools : List (String × Nat) := []
  clocks : List (String × ClockRate) := []
  defaultClk : ClockId := .always
  hasRate1x : Bool := false
  fields : List FieldInfo := []
  entities : List EntityInfo := []
  htables : List HTableInfo := []
  channels : List ChannelInfo := []
  shapes : List (String × DeclTy × DeclTy) := []
  steps : List (String × List DeclTy × DeclTy) := []
  snapshotSteps : List String := []
  cortices : List String := []
  dynamicsNames : List String := []
  laws : List String := []
  declNames : List String := []
  deriving Repr, BEq

def ElabEnv.findType (env : ElabEnv) (nm : String) : Option TypeBody :=
  (env.types.find? (fun p => p.1 == nm)).map Prod.snd

def ElabEnv.findVariant (env : ElabEnv) (nm : String) : Option (String × Option DeclTy) :=
  (env.variants.find? (fun p => p.1 == nm)).map Prod.snd

def ElabEnv.findTopo (env : ElabEnv) (nm : String) : Option Topology :=
  (env.topologies.find? (fun p => p.1 == nm)).map Prod.snd

def ElabEnv.findEdgeDom (env : ElabEnv) (nm : String) : Option EdgeDomInfo :=
  env.edgeDoms.find? (fun e => e.name == nm)

def ElabEnv.findPool (env : ElabEnv) (nm : String) : Option Nat :=
  (env.pools.find? (fun p => p.1 == nm)).map Prod.snd

def ElabEnv.hasDom (env : ElabEnv) (nm : String) : Bool :=
  (env.findTopo nm).isSome || (env.findPool nm).isSome

def ElabEnv.domCard? (env : ElabEnv) (nm : String) : Option Nat :=
  match env.findTopo nm with
  | some t => some t.space.card
  | none => env.findPool nm

def ElabEnv.findProdDom (env : ElabEnv) (nm : String) : Option (String × String) :=
  (env.prodDoms.find? (fun p => p.1 == nm)).map Prod.snd

def ElabEnv.findClock (env : ElabEnv) (nm : String) : Option ClockRate :=
  (env.clocks.find? (fun p => p.1 == nm)).map Prod.snd

def ElabEnv.findField (env : ElabEnv) (nm : String) : Option FieldInfo :=
  env.fields.find? (fun f => f.name == nm)

def ElabEnv.findEntity (env : ElabEnv) (nm : String) : Option EntityInfo :=
  env.entities.find? (fun e => e.name == nm)

def ElabEnv.findHTable (env : ElabEnv) (nm : String) : Option HTableInfo :=
  env.htables.find? (fun h => h.name == nm)

def ElabEnv.findChannel (env : ElabEnv) (nm : String) : Option ChannelInfo :=
  env.channels.find? (fun c => c.name == nm)

def ElabEnv.findShape (env : ElabEnv) (nm : String) : Option (DeclTy × DeclTy) :=
  (env.shapes.find? (fun p => p.1 == nm)).map Prod.snd

def ElabEnv.findStep (env : ElabEnv) (nm : String) : Option (List DeclTy × DeclTy) :=
  (env.steps.find? (fun p => p.1 == nm)).map Prod.snd

/-- Monomorphic intrinsics share step argument checking, collection
    restrictions and clock joins. A lane address is a literal, so it
    cannot silently wrap into a different channel. -/
def fixedSignature : String → Option (List DeclTy × DeclTy)
  | "lo16" => some ([.i32], .i16)
  | "q15_raw" => some ([.i32], .q15)
  | "phasor_re" | "phasor_im" => some (List.replicate 4 .q15, .q15)
  | "pack24" => some (List.replicate 24 .i16, .leech24)
  | "ht8_status" | "ht8_get" => some ([.htable8, .i32], .i32)
  | "ht8_put" => some ([.htable8, .i32, .i32], .htable8)
  | "pack8_i32" => some (List.replicate 8 .i32, .fiber8 .i32)
  | "topk8" => some ([.fiber8 .i32,.i32], .fiber8 .i32)
  | "fwht8" => some (List.replicate 8 .i32, .fiber8 .i32)
  | "lane8_i32" => some ([.fiber8 .i32,.i32], .i32)
  | "walsh8" => some ([.fiber8 .i16], .fiber8 .i16)
  | "lane8" => some ([.fiber8 .i16,.i32], .i32)
  | "lane24" => some ([.leech24,.i32], .i32)
  | "bvh_trace" => some (List.replicate 8 .i32, .fiber8 .i32)
  | "bvh_occluded" => some (List.replicate 8 .i32, .i32)
  | "bvh_trace_ext" => some (List.replicate 8 .i32, .fiber8 .i32)
  | "bvh_occluded_ext" => some (List.replicate 8 .i32, .i32)
  | "tex_bilerp_rgba" => some ([.i32, .i32, .i32, .i32], .i32)
  | "asset_tex_load" => some ([.i32], .i32)
  | "gbuf_load" => some ([.i32, .i32], .fiber8 .i32)
  | _ => none

def ElabEnv.signature (env : ElabEnv) (nm : String) :=
  (fixedSignature nm).orElse (fun _ => env.findStep nm)

def validProjection (fn : String) (args : List TypedExpr) : Bool :=
  if fn == "topk8" then
    match args with
    | [_,.lit _ .i32 _ _ k] => 0 < k && k ≤ 8
    | _ => false
  else if fn == "lane24" || fn == "lane8" || fn == "lane8_i32" then
    match args with
    | [_,.lit _ .i32 _ _ i] => i < (if fn == "lane24" then 24 else 8)
    | _ => false
  else true

def ElabEnv.hasDecl (env : ElabEnv) (nm : String) : Bool :=
  env.declNames.contains nm

/-- Validate that a `DeclTy` references only declared types and index domains. -/
def checkDeclTyValid (env : ElabEnv) (sp : Span) : DeclTy → CheckM Unit
  | .vec3 inner =>
      if inner.isNumeric then .ok ()
      else CheckM.fail "E3001" sp s!"`vec3<T>` requires a numeric scalar element type, got `{repr inner}`"
  | .fiber8 inner =>
      if inner.isNumeric then .ok ()
      else CheckM.fail "E3001" sp s!"`fiber8<T>` requires a numeric scalar element type, got `{repr inner}`"
  | .leech24 | .htable8 => .ok ()
  | .idx dom =>
      if env.hasDom dom then .ok ()
      else CheckM.fail "E3004" sp s!"unknown index domain `{dom}` in `idx<{dom}>`"
  | .named nm =>
      if (env.findType nm).isSome then .ok ()
      else CheckM.fail "E3002" sp s!"unknown type `{nm}`"
  | _ => .ok ()

/-- Typed top-level declarations and elaborated world program. -/
structure TypedStepDecl where
  name : String
  snapshot : Bool := false
  params : List (String × DeclTy)
  retTy : DeclTy
  body : TypedExpr
  span : Span
  deriving Repr, BEq

structure TypedDynamicsDecl where
  name : String
  clk : String
  locality : Nat
  rewind : RewindMode
  scope : BlanketScope
  body : List TypedDynStmt
  span : Span
  deriving Repr, BEq

structure TypedLawDecl where
  name : String
  clk : ClockId
  expr : TypedExpr
  span : Span
  deriving Repr, BEq

structure TypedProbeDecl where
  name : String
  clk : ClockId
  expr : TypedExpr
  span : Span
  deriving Repr, BEq

structure TypedTestDecl where
  name : String
  seeds : Nat
  ticks : Nat
  assertions : List TypedExpr
  span : Span
  deriving Repr, BEq

structure TypedDeclProg where
  name : String
  env : ElabEnv
  raw : DeclProg
  steps : List TypedStepDecl
  dynamics : List TypedDynamicsDecl
  laws : List TypedLawDecl
  probes : List TypedProbeDecl
  tests : List TypedTestDecl
  span : Span
  deriving Repr, BEq

/-! ## 3. Local Context, Transitive Alias Tracking, & Static Helpers -/

structure LocalVar where
  name : String
  ty : DeclTy
  clk : ClockId
  stateBacked : Bool
  deps : List StateDep := []
  bindDepth : Nat := 0
  boundInBlanket : Bool := false
  isCollection : Bool := false
  isLoopVar : Bool := false
  isExprLocal : Bool := false
  deriving Repr, BEq

structure LocalCtx where
  locals : List LocalVar := []
  edgeBindings : List (String × String × String) := [] -- (u, v, baseDom)
  curClk : ClockId := .always
  curScope : BlanketScope := .world
  curLocality : Nat := 0
  loopDepth : Nat := 0
  rewind : RewindMode := .none
  blanketBound : Bool := false
  pureOnly : Bool := false
  snapshot : Bool := false
  allowMutate : Bool := false
  allowLaws : Bool := false
  deriving Repr, BEq

def LocalCtx.findLocal (ctx : LocalCtx) (nm : String) : Option LocalVar :=
  ctx.locals.find? (fun v => v.name == nm)

/-- Push a local variable, invalidating any `edgeBindings` shadowed by `nm` (prevents `flux` bypass). -/
def LocalCtx.pushLocal (ctx : LocalCtx) (nm : String) (ty : DeclTy)
    (clk : ClockId := .always) (stateBacked : Bool := false)
    (deps : List StateDep := []) (isCollection : Bool := false)
    (isLoopVar : Bool := false) (isExprLocal : Bool := false) : LocalCtx :=
  { ctx with
    locals := {
      name := nm, ty := ty, clk := clk, stateBacked := stateBacked, deps := compactStateDeps deps,
      bindDepth := ctx.loopDepth, boundInBlanket := ctx.blanketBound,
      isCollection := isCollection, isLoopVar := isLoopVar, isExprLocal := isExprLocal } :: ctx.locals,
    edgeBindings := ctx.edgeBindings.filter (fun (eu, ev, _) => eu != nm && ev != nm) }

/-- Push a local variable for `forEach`, incrementing `loopDepth` and marking `blanketBound := true`
    when binding the blanket agent `a`. -/
def LocalCtx.pushLocalForEach (ctx : LocalCtx) (nm : String) (ty : DeclTy) : LocalCtx :=
  let bb := match ctx.curScope with
    | .agent a => ctx.blanketBound || (nm == a)
    | .world => ctx.blanketBound
  let ctx1 := { ctx with loopDepth := ctx.loopDepth + 1, blanketBound := bb }
  ctx1.pushLocal nm ty .always false [] false true

/-- Push a `for (u, v) : Edge` pair, incrementing `loopDepth` and replacing any shadowed edges. -/
def LocalCtx.pushEdgePair (ctx : LocalCtx) (u v baseDom : String) : LocalCtx :=
  let ctx0 := { ctx with loopDepth := ctx.loopDepth + 1 }
  let c1 := (ctx0.pushLocal u (.idx baseDom) .always false [] false true).pushLocal v (.idx baseDom) .always false [] false true
  { c1 with edgeBindings := (u, v, baseDom) :: c1.edgeBindings }

/-- Update transitive state dependencies, clock, and `stateBacked := false` of an existing mutable local variable after `shear varT`. -/
def updateVarAfterShear : List LocalVar → String → ClockId → List StateDep → List LocalVar
  | [], _, _, _ => []
  | lv :: rest, v, rhsClk, extra =>
      if lv.name == v then
        let newClk := match ClockId.join lv.clk rhsClk with | some c => c | none => lv.clk
        { lv with deps := compactStateDeps (lv.deps ++ extra), stateBacked := false, clk := newClk } :: rest
      else lv :: updateVarAfterShear rest v rhsClk extra

def LocalCtx.onShearVar (ctx : LocalCtx) (v : String) (rhsClk : ClockId) (extra : List StateDep) : LocalCtx :=
  { ctx with locals := updateVarAfterShear ctx.locals v rhsClk extra }

/-- Bind a variable while enforcing blanket anti-shadowing (`E3005`): inside `blanket(a)`,
    `a` may be bound at most once by an enclosing `for a : Dom` and NEVER shadowed by any
    other binder (`let`, inner `for`, `forEdge`, `match`, `fold`, `repeat`, `map`, `pop`). -/
def bindLocalChecked (ctx : LocalCtx) (sp : Span) (nm : String) (ty : DeclTy)
    (clk : ClockId := .always) (stateBacked : Bool := false)
    (deps : List StateDep := []) (isForEach : Bool := false)
    (isCollection : Bool := false) : CheckM LocalCtx :=
  match ctx.curScope with
  | .world =>
      if isForEach then .ok (ctx.pushLocalForEach nm ty)
      else .ok (ctx.pushLocal nm ty clk stateBacked deps isCollection false)
  | .agent a =>
      if nm == a then
        if isForEach && !ctx.blanketBound then
          .ok (ctx.pushLocalForEach nm ty)
        else
          CheckM.fail "E3005" sp
            s!"blanket isolation violation: cannot shadow blanket agent variable `{a}` inside `blanket({a})`"
      else
        if isForEach then .ok (ctx.pushLocalForEach nm ty)
        else .ok (ctx.pushLocal nm ty clk stateBacked deps isCollection false)

/-- True iff `te` denotes a collection/stream (`sliceAll`, `forExpr`, `soacMap`, `soacScan`, `letE` returning one, or a local bound to one). -/
def typedExprIsCollection (ctx : LocalCtx) : TypedExpr → Bool
  | .sliceAll _ _ _ _ _ _ _ | .forExpr _ _ _ _ _ _ _
  | .soacMap _ _ _ _ _ _ _ | .soacScan _ _ _ _ _ _ _ => true
  | .letE _ _ _ _ x v b =>
      let ctx' := ctx.pushLocal x v.ty v.clk false [] (typedExprIsCollection ctx v) false
      typedExprIsCollection ctx' b
  | .var _ _ _ _ x =>
      match ctx.findLocal x with
      | some lv => lv.isCollection
      | none => false
  | _ => false

def requireScalar (ctx : LocalCtx) (te : TypedExpr) : CheckM Unit :=
  if typedExprIsCollection ctx te then
    CheckM.fail "E3001" te.span "collection/stream expression cannot be used as a scalar value"
  else .ok ()

def requireCollection (ctx : LocalCtx) (te : TypedExpr) (where_ : String) : CheckM Unit :=
  if !typedExprIsCollection ctx te then
    CheckM.fail "E3001" te.span s!"`{where_}` requires a collection/stream (`map`, `for`, `scan`, or `[*]`) argument"
  else .ok ()

def LocalCtx.hasEdgePair (ctx : LocalCtx) (u v baseDom : String) : Bool :=
  ctx.edgeBindings.any fun (eu, ev, ed) =>
    ed == baseDom && ((eu == u && ev == v) || (eu == v && ev == u))

/-- True iff `e` is syntactically a state-backed read (or a local bound to a state read). -/
def isStateBackedExpr (ctx : LocalCtx) : DeclExpr → Bool
  | .indexGet _ _ _ | .indexGet2 _ _ _ _ | .entityField _ _ _ _ | .entityField2 _ _ _ _ _ => true
  | .fieldGet _ base _ => isStateBackedExpr ctx base
  | .var _ x =>
      match ctx.findLocal x with
      | some lv => lv.stateBacked
      | none => false
  | _ => false

/-- Same predicate over `TypedExpr` (agrees with `isStateBackedExpr` for `nextCtxAfterStmt`). -/
def isStateBackedTypedExpr (ctx : LocalCtx) : TypedExpr → Bool
  | .indexGet _ _ _ _ _ _ _ | .indexGet2 _ _ _ _ _ _ _ _ _
  | .entityField _ _ _ _ _ _ _ _ | .entityField2 _ _ _ _ _ _ _ _ _ _ => true
  | .fieldGet _ _ _ _ base _ => isStateBackedTypedExpr ctx base
  | .var _ _ _ _ x =>
      match ctx.findLocal x with
      | some lv => lv.stateBacked
      | none => false
  | _ => false

/- Transitive state-dependency collector over `TypedExpr`: expands local aliases via `ctx.findLocal`
    so `let alias = x[c]; shear x[c] += alias;` is caught as non-bijective (`E3008`).
    Expression-local binders (`isExprLocal = true`) emit only their own `deps` (never `.varDep x`)
    so shadowing an outer variable name never strips outer `.varDep` entries carried by aliases. -/
mutual
def exprStateDeps (ctx : LocalCtx) : TypedExpr → List StateDep
  | .lit _ _ _ _ _ | .boolLit _ _ _ _ | .strLit _ _ _ _ => []
  | .var _ _ _ _ x =>
      match ctx.findLocal x with
      | some lv => if lv.isExprLocal then lv.deps else .varDep x :: lv.deps
      | none => [.varDep x]
  | .vec3Lit _ _ _ _ x y z =>
      exprStateDeps ctx x ++ exprStateDeps ctx y ++ exprStateDeps ctx z
  | .binop _ _ _ _ _ a b => exprStateDeps ctx a ++ exprStateDeps ctx b
  | .unop _ _ _ _ _ a => exprStateDeps ctx a
  | .call _ _ _ _ _ args => exprListStateDeps ctx args
  | .indexGet _ _ _ _ base _ i => .fieldDep base :: exprStateDeps ctx i
  | .indexGet2 _ _ _ _ base _ _ i1 i2 =>
      .fieldDep base :: (exprStateDeps ctx i1 ++ exprStateDeps ctx i2)
  | .entityField _ _ _ _ ent _ i fld => .entityDep ent fld :: exprStateDeps ctx i
  | .entityField2 _ _ _ _ ent _ _ i1 i2 fld =>
      .entityDep ent fld :: (exprStateDeps ctx i1 ++ exprStateDeps ctx i2)
  | .fieldGet _ _ _ _ base _ => exprStateDeps ctx base
  | .sliceAll _ _ _ _ ent _ fld => [.entityDep ent fld]
  | .letE _ _ _ _ x v b =>
      let vDeps := exprStateDeps ctx v
      let ctx' := ctx.pushLocal x v.ty v.clk false vDeps false false true
      vDeps ++ exprStateDeps ctx' b
  | .ifE _ _ _ _ c t e =>
      exprStateDeps ctx c ++ exprStateDeps ctx t ++ exprStateDeps ctx e
  | .matchE _ _ _ _ s arms =>
      let sDeps := exprStateDeps ctx s
      sDeps ++ armListStateDeps ctx sDeps arms
  | .repeatE _ _ _ _ _ acc i b =>
      let iDeps := exprStateDeps ctx i
      let ctx' := ctx.pushLocal acc i.ty i.clk false iDeps false false true
      iDeps ++ exprStateDeps ctx' b
  | .foldE _ _ _ _ v dom acc i b =>
      let iDeps := exprStateDeps ctx i
      let ctx' := (ctx.pushLocal v (.idx dom) .always false [] false false true).pushLocal acc i.ty i.clk false iDeps false false true
      iDeps ++ exprStateDeps ctx' b
  | .forExpr _ _ _ _ v dom b =>
      let ctx' := ctx.pushLocal v (.idx dom) .always false [] false false true
      exprStateDeps ctx' b
  | .soacMap _ _ _ _ v dom b =>
      let ctx' := ctx.pushLocal v (.idx dom) .always false [] false false true
      exprStateDeps ctx' b
  | .soacReduce _ _ _ _ _ i s => exprStateDeps ctx i ++ exprStateDeps ctx s
  | .soacScan _ _ _ _ _ i s => exprStateDeps ctx i ++ exprStateDeps ctx s
  | .soacScatter _ _ _ _ _ dst i s =>
      .fieldDep dst :: (exprStateDeps ctx i ++ exprStateDeps ctx s)

def exprListStateDeps (ctx : LocalCtx) : List TypedExpr → List StateDep
  | [] => []
  | e :: es => exprStateDeps ctx e ++ exprListStateDeps ctx es

def armListStateDeps (ctx : LocalCtx) (scrutDeps : List StateDep) : List (DeclPat × TypedExpr) → List StateDep
  | [] => []
  | (p, e) :: rest =>
      let armDeps := match p with
        | .variant _ (some x) =>
            let ctx' := ctx.pushLocal x .i32 .always false scrutDeps false false true
            exprStateDeps ctx' e
        | _ => exprStateDeps ctx e
      armDeps ++ armListStateDeps ctx scrutDeps rest
end

/- Direct syntactic target mention check (kept alongside transitive `exprStateDeps` for belt-and-suspenders clarity). -/
mutual
def typedExprMentionsTarget (tgt : ShearTarget) : TypedExpr → Bool
  | .lit _ _ _ _ _ | .boolLit _ _ _ _ | .strLit _ _ _ _ => false
  | .var _ _ _ _ x =>
      match tgt with
      | .varT v => x == v
      | _ => false
  | .vec3Lit _ _ _ _ x y z =>
      typedExprMentionsTarget tgt x || typedExprMentionsTarget tgt y || typedExprMentionsTarget tgt z
  | .binop _ _ _ _ _ a b => typedExprMentionsTarget tgt a || typedExprMentionsTarget tgt b
  | .unop _ _ _ _ _ a => typedExprMentionsTarget tgt a
  | .call _ _ _ _ _ args => typedExprListMentionsTarget tgt args
  | .indexGet _ _ _ _ base _ i =>
      (match tgt with | .fieldT f _ | .field2T f _ _ => base == f | _ => false) ||
      typedExprMentionsTarget tgt i
  | .indexGet2 _ _ _ _ base _ _ i1 i2 =>
      (match tgt with | .fieldT f _ | .field2T f _ _ => base == f | _ => false) ||
      typedExprMentionsTarget tgt i1 || typedExprMentionsTarget tgt i2
  | .entityField _ _ _ _ ent _ i fld =>
      (match tgt with | .entityT e _ f | .entity2T e _ _ f => ent == e && fld == f | _ => false) ||
      typedExprMentionsTarget tgt i
  | .entityField2 _ _ _ _ ent _ _ i1 i2 fld =>
      (match tgt with | .entityT e _ f | .entity2T e _ _ f => ent == e && fld == f | _ => false) ||
      typedExprMentionsTarget tgt i1 || typedExprMentionsTarget tgt i2
  | .fieldGet _ _ _ _ base _ => typedExprMentionsTarget tgt base
  | .sliceAll _ _ _ _ ent _ fld =>
      match tgt with | .entityT e _ f | .entity2T e _ _ f => ent == e && fld == f | _ => false
  | .letE _ _ _ _ x v b =>
      typedExprMentionsTarget tgt v ||
      (match tgt with | .varT vx => if x == vx then false else typedExprMentionsTarget tgt b
                      | _ => typedExprMentionsTarget tgt b)
  | .ifE _ _ _ _ c t e =>
      typedExprMentionsTarget tgt c || typedExprMentionsTarget tgt t || typedExprMentionsTarget tgt e
  | .matchE _ _ _ _ s arms =>
      typedExprMentionsTarget tgt s || typedArmListMentionsTarget tgt arms
  | .repeatE _ _ _ _ _ acc i b =>
      typedExprMentionsTarget tgt i ||
      (match tgt with | .varT vx => if acc == vx then false else typedExprMentionsTarget tgt b
                      | _ => typedExprMentionsTarget tgt b)
  | .foldE _ _ _ _ v _ acc i b =>
      typedExprMentionsTarget tgt i ||
      (match tgt with | .varT vx => if v == vx || acc == vx then false else typedExprMentionsTarget tgt b
                      | _ => typedExprMentionsTarget tgt b)
  | .forExpr _ _ _ _ v _ b =>
      match tgt with | .varT vx => if v == vx then false else typedExprMentionsTarget tgt b
                     | _ => typedExprMentionsTarget tgt b
  | .soacMap _ _ _ _ v _ b =>
      match tgt with | .varT vx => if v == vx then false else typedExprMentionsTarget tgt b
                     | _ => typedExprMentionsTarget tgt b
  | .soacReduce _ _ _ _ _ i s => typedExprMentionsTarget tgt i || typedExprMentionsTarget tgt s
  | .soacScan _ _ _ _ _ i s => typedExprMentionsTarget tgt i || typedExprMentionsTarget tgt s
  | .soacScatter _ _ _ _ _ dst i s =>
      (match tgt with | .fieldT f _ | .field2T f _ _ => dst == f | _ => false) ||
      typedExprMentionsTarget tgt i || typedExprMentionsTarget tgt s

def typedExprListMentionsTarget (tgt : ShearTarget) : List TypedExpr → Bool
  | [] => false
  | e :: es => typedExprMentionsTarget tgt e || typedExprListMentionsTarget tgt es

def typedArmListMentionsTarget (tgt : ShearTarget) : List (DeclPat × TypedExpr) → Bool
  | [] => false
  | (p, e) :: rest =>
      let shadowed := match tgt, p with
        | .varT vx, .variant _ (some x) => x == vx
        | _, _ => false
      (if shadowed then false else typedExprMentionsTarget tgt e) ||
      typedArmListMentionsTarget tgt rest
end

/-- Check blanket read isolation (`E3005`): inside `BlanketScope.agent a`, only `@sensorium`
    and `@mind` state indexed by `a` may be read. -/
def blanketReadOk (scope : BlanketScope) (bk : BlanketKind) (agentIdx : TypedExpr) : Bool :=
  match scope with
  | .world => true
  | .agent a =>
      match bk with
      | .sensorium | .mind =>
          match agentIdx with
          | .var _ _ _ _ v => v == a
          | _ => false
      | .implicit | .world | .actuator => false

/-- Check blanket write isolation (`E3005`): inside `BlanketScope.agent a`, only `@mind`
    and `@actuator` state indexed by `a` may be written. -/
def blanketWriteOk (scope : BlanketScope) (bk : BlanketKind) (agentIdxVar : String) : Bool :=
  match scope with
  | .world => true
  | .agent a =>
      match bk with
      | .mind | .actuator => agentIdxVar == a
      | .implicit | .world | .sensorium => false

/-- Expression-indexed blanket write isolation (used for `soacScatter`). -/
def blanketWriteOkExpr (scope : BlanketScope) (bk : BlanketKind) (agentIdx : TypedExpr) : Bool :=
  match scope with
  | .world => true
  | .agent a =>
      match bk with
      | .mind | .actuator =>
          match agentIdx with
          | .var _ _ _ _ v => v == a
          | _ => false
      | .implicit | .world | .sensorium => false

/-- HTable blanket read isolation (`E3005`): inside `blanket(a)`, only `@sensorium` / `@mind`
    tables keyed directly by agent `a` may be read (prevents cross-agent shared-key leaks). -/
def blanketHTableReadOk (scope : BlanketScope) (bk : BlanketKind) (keyExpr : TypedExpr) : Bool :=
  match scope with
  | .world => true
  | .agent a =>
      match bk with
      | .sensorium | .mind =>
          match keyExpr with
          | .var _ _ _ _ v => v == a
          | _ => false
      | .implicit | .world | .actuator => false

/-- HTable blanket write isolation (`E3005`): inside `blanket(a)`, only `@mind` / `@actuator`
    tables keyed directly by agent `a` may be written (prevents cross-agent shared-key leaks). -/
def blanketHTableWriteOk (scope : BlanketScope) (bk : BlanketKind) (keyExpr : TypedExpr) : Bool :=
  match scope with
  | .world => true
  | .agent a =>
      match bk with
      | .mind | .actuator =>
          match keyExpr with
          | .var _ _ _ _ v => v == a
          | _ => false
      | .implicit | .world | .sensorium => false

/-- Check whether `match` patterns are exhaustive for scrutinee type `scrutTy`. -/
def patsExhaustive (env : ElabEnv) (scrutTy : DeclTy) (pats : List DeclPat) : Bool :=
  if pats.any (fun p => match p with | .wild => true | _ => false) then true
  else match scrutTy with
  | .bool =>
      pats.any (fun p => match p with | .boolLit true => true | _ => false) &&
      pats.any (fun p => match p with | .boolLit false => true | _ => false)
  | .named nm =>
      match env.findType nm with
      | some (.enumT vs) =>
          vs.all fun (vnm, _) =>
            pats.any fun p => match p with | .variant pn _ => pn == vnm | _ => false
      | _ => false
  | _ => false

/-- True iff `op` is a shift operator (`<<` or `>>`), whose RHS shift count may be any numeric scalar. -/
def DeclBinOp.isShift : DeclBinOp → Bool
  | .shl | .shr => true
  | _ => false

/-- True iff `op` preserves its operand type as its result type (`T op T -> T`), enabling bidirectional checking. -/
def DeclBinOp.preservesTy : DeclBinOp → Bool
  | .add | .sub | .addSat | .subSat | .mulSat | .mul | .div | .mod
  | .bitOr | .bitXor | .bitAnd => true
  | _ => false

/-- Check whether `op` is a valid binary operator on operands of type `ty`, returning result type. -/
def binopResultTy (op : DeclBinOp) (ty : DeclTy) : Option DeclTy :=
  match op with
  | .or | .and => if ty == .bool then some .bool else none
  | .eq | .ne =>
      if ty.isNumeric || ty == .bool || ty == .hv4k || ty == .leech24 ||
         (match ty with | .idx _ | .named _ => true | .vec3 inner | .fiber8 inner => inner.isNumeric | _ => false)
      then some .bool else none
  | .lt | .le | .gt | .ge =>
      if ty.isNumeric || (match ty with | .idx _ => true | _ => false) then some .bool else none
  | .add | .sub =>
      if ty.isNumeric || ty == .leech24 then some ty
      else match ty with
      | .vec3 inner => if inner.isNumeric then some (.vec3 inner) else none
      | .fiber8 inner => if inner.isNumeric then some (.fiber8 inner) else none
      | _ => none
  | .addSat | .subSat | .mulSat =>
      if ty.isNumeric || ty == .leech24 then some ty
      else match ty with
      | .fiber8 inner => if inner.isNumeric then some (.fiber8 inner) else none
      | _ => none
  | .mul | .div | .mod =>
      if ty.isNumeric then some ty else none
  | .bitOr | .bitXor | .bitAnd =>
      if ty.isBitwiseInt || ty == .hv4k || ty == .leech24 then some ty
      else match ty with
      | .fiber8 inner => if inner.isBitwiseInt then some (.fiber8 inner) else none
      | _ => none
  | .shl | .shr =>
      if ty.isBitwiseInt then some ty
      else match ty with
      | .fiber8 inner => if inner.isBitwiseInt then some (.fiber8 inner) else none
      | _ => none
  | .diff | .at => none

def negValidForTy : DeclTy → Bool
  | .vec3 inner | .fiber8 inner => inner.isNumeric
  | .leech24 => true
  | t => t.isNumeric

def bitNotValidForTy : DeclTy → Bool
  | .fiber8 inner => inner.isBitwiseInt
  | .hv4k | .leech24 => true
  | t => t.isBitwiseInt

/-- Check whether a `ShearOp` is legal for target type `ty`. -/
def shearOpValidForTy (op : ShearOp) (ty : DeclTy) : Bool :=
  match op with
  | .addEq =>
      ty.isNumeric || ty == .leech24 ||
      match ty with
      | .vec3 inner | .fiber8 inner => inner.isNumeric
      | _ => false
  | .xorEq =>
      ty.isBitwiseInt || ty == .hv4k || ty == .leech24 ||
      match ty with
      | .fiber8 inner => inner.isBitwiseInt
      | _ => false

/-- Check whether a `SoacOp` is associative/commutative and valid for element type `ty`. -/
def soacOpValidForTy (op : SoacOp) (ty : DeclTy) : Bool :=
  match op with
  | .sub => false
  | .add =>
      ty.isNumeric || ty == .leech24 ||
      match ty with
      | .vec3 inner | .fiber8 inner => inner.isNumeric
      | _ => false
  | .xor | .bitAnd | .bitOr =>
      ty.isBitwiseInt || ty == .hv4k || ty == .leech24 ||
      match ty with
      | .fiber8 inner => inner.isBitwiseInt
      | _ => false
  | .min | .max => ty.isNumeric

/-! ## 4. Writer-Clock Inference, Shape Validation, & Step Call-Graph Acyclicity -/

private def addUniqueStr (xs : List String) (s : String) : List String :=
  if xs.contains s then xs else s :: xs

private def recordWriterClk (m : List (String × List String)) (tgt clk : String) :
    List (String × List String) :=
  match m with
  | [] => [(tgt, [clk])]
  | (k, cs) :: rest =>
      if k == tgt then (k, addUniqueStr cs clk) :: rest
      else (k, cs) :: recordWriterClk rest tgt clk

private def lookupWriterClks (m : List (String × List String)) (tgt : String) : List String :=
  match m.find? (fun p => p.1 == tgt) with
  | some (_, cs) => cs
  | none => []

mutual
private def collectExprScatterTargets : DeclExpr → List String
  | .lit _ _ | .boolLit _ _ | .strLit _ _ | .var _ _ | .sliceAll _ _ _ => []
  | .vec3Lit _ x y z =>
      collectExprScatterTargets x ++ collectExprScatterTargets y ++ collectExprScatterTargets z
  | .binop _ _ a b => collectExprScatterTargets a ++ collectExprScatterTargets b
  | .unop _ _ a => collectExprScatterTargets a
  | .call _ fn args =>
      (match fn, args with
       | "ht_put", .var _ tNm :: _ => [tNm]
       | _, _ => []) ++ collectExprListScatterTargets args
  | .indexGet _ _ i => collectExprScatterTargets i
  | .indexGet2 _ _ i1 i2 => collectExprScatterTargets i1 ++ collectExprScatterTargets i2
  | .entityField _ _ i _ => collectExprScatterTargets i
  | .entityField2 _ _ i1 i2 _ => collectExprScatterTargets i1 ++ collectExprScatterTargets i2
  | .fieldGet _ b _ => collectExprScatterTargets b
  | .letE _ _ v b => collectExprScatterTargets v ++ collectExprScatterTargets b
  | .ifE _ c t e => collectExprScatterTargets c ++ collectExprScatterTargets t ++ collectExprScatterTargets e
  | .matchE _ s arms => collectExprScatterTargets s ++ collectArmListScatterTargets arms
  | .repeatE _ _ _ i b => collectExprScatterTargets i ++ collectExprScatterTargets b
  | .foldE _ _ _ _ i b => collectExprScatterTargets i ++ collectExprScatterTargets b
  | .forExpr _ _ _ b => collectExprScatterTargets b
  | .soacMap _ _ _ b => collectExprScatterTargets b
  | .soacReduce _ _ i s => collectExprScatterTargets i ++ collectExprScatterTargets s
  | .soacScan _ _ i s => collectExprScatterTargets i ++ collectExprScatterTargets s
  | .soacScatter _ _ dst i s => dst :: (collectExprScatterTargets i ++ collectExprScatterTargets s)

private def collectExprListScatterTargets : List DeclExpr → List String
  | [] => []
  | e :: es => collectExprScatterTargets e ++ collectExprListScatterTargets es

private def collectArmListScatterTargets : List (DeclPat × DeclExpr) → List String
  | [] => []
  | (_, e) :: rest => collectExprScatterTargets e ++ collectArmListScatterTargets rest
end

mutual
private def collectStmtWriteTargets : DynStmt → List String
  | .letS _ _ e => collectExprScatterTargets e
  | .shear _ tgt _ rhs =>
      let t := match tgt with
        | .varT _ => []
        | .fieldT f _ | .field2T f _ _ => [f]
        | .entityT e _ _ | .entity2T e _ _ _ => [e]
      t ++ collectExprScatterTargets rhs
  | .store _ f _ q | .flux _ f _ _ q => f :: collectExprScatterTargets q
  | .forEach _ _ _ body => collectStmtListWriteTargets body
  | .forEdge _ _ _ _ body => collectStmtListWriteTargets body
  | .spawn _ _ init => collectExprScatterTargets init
  | .retire _ _ _ => []
  | .pushChan _ _ v => collectExprScatterTargets v
  | .popChan _ _ _ => []

private def collectStmtListWriteTargets : List DynStmt → List String
  | [] => []
  | s :: ss => collectStmtWriteTargets s ++ collectStmtListWriteTargets ss
end

/-- Collect, for every field/entity written in any `dynamics`, the distinct dynamics clocks writing it.
    Allows unannotated (`clk = none`) state declarations to infer their single writer's Lustre clock,
    while still rejecting cross-clock writes and explicit `@clk` mismatches (`E3006`). -/
def collectWriterClocks (items : List WorldItem) : List (String × List String) :=
  items.foldl (fun acc it =>
    match it with
    | .dynamicsDecl d =>
        (collectStmtListWriteTargets d.body).foldl (fun m tgt => recordWriterClk m tgt d.clk) acc
    | _ => acc) []

/-- Validate a `ShapeExpr` body: every variable must be bound by an earlier `let`,
    and every `rep(rx, ry, rz)` must have strictly positive repetition periods (`E3011`). -/
def checkShapeExpr (bound : List String) : ShapeExpr → CheckM Unit
  | .boxS _ _ _ _ | .sphereS _ _ => .ok ()
  | .varS sp nm =>
      if bound.contains nm then .ok ()
      else CheckM.fail "E3002" sp s!"unbound shape variable `{nm}`"
  | .unionS _ a b | .interS _ a b | .diffS _ a b => do
      checkShapeExpr bound a
      checkShapeExpr bound b
  | .moveS _ a _ _ _ | .rotorS _ a _ _ _ _ => checkShapeExpr bound a
  | .repS sp a rx ry rz =>
      if rx == 0 || ry == 0 || rz == 0 then
        CheckM.fail "E3011" sp s!"`rep({rx}, {ry}, {rz})` requires strictly positive repetition periods"
      else checkShapeExpr bound a

def checkShapeLets (paramName : String) (sp : Span) (bound : List String) :
    List (String × ShapeExpr) → CheckM (List String)
  | [] => .ok bound
  | (nm, s) :: rest =>
      if nm == paramName || bound.contains nm then
        CheckM.fail "E3003" sp s!"duplicate or shadowing shape let binding `{nm}`"
      else do
        checkShapeExpr bound s
        checkShapeLets paramName sp (nm :: bound) rest

/-- Semantic well-formedness predicate for a `ShapeExpr`. -/
def ShapeExprWF (bound : List String) : ShapeExpr → Prop
  | .boxS _ _ _ _ | .sphereS _ _ => True
  | .varS _ nm => bound.contains nm = true
  | .unionS _ a b | .interS _ a b | .diffS _ a b => ShapeExprWF bound a ∧ ShapeExprWF bound b
  | .moveS _ a _ _ _ | .rotorS _ a _ _ _ _ => ShapeExprWF bound a
  | .repS _ a rx ry rz => 0 < rx ∧ 0 < ry ∧ 0 < rz ∧ ShapeExprWF bound a

def ShapeLetsWF (paramName : String) (bound : List String) : List (String × ShapeExpr) → Prop
  | [] => True
  | (nm, s) :: rest =>
      nm ≠ paramName ∧ bound.contains nm = false ∧ ShapeExprWF bound s ∧
      ShapeLetsWF paramName (nm :: bound) rest

def ShapeDeclSound (d : ShapeDecl) : Prop :=
  (∃ inner, d.paramTy = .vec3 inner ∧ inner.isNumeric = true) ∧
  d.retTy.isNumeric = true ∧
  d.evalArg = d.paramName ∧
  ShapeLetsWF d.paramName [] d.lets ∧
  ShapeExprWF (d.lets.foldl (fun b p => p.1 :: b) []) d.body

def elabShapeDecl (d : ShapeDecl) : CheckM Unit := do
  match d.paramTy with
  | .vec3 inner =>
      if !inner.isNumeric then
        CheckM.fail "E3001" d.span s!"shape `{d.name}` parameter must be `vec3<numeric>`, got `{repr d.paramTy}`"
      else if !d.retTy.isNumeric then
        CheckM.fail "E3001" d.span s!"shape `{d.name}` return type must be numeric, got `{repr d.retTy}`"
      else if d.evalArg != d.paramName then
        CheckM.fail "E3002" d.span s!"shape `{d.name}` `eval(..., {d.evalArg})` must evaluate at parameter `{d.paramName}`"
      else do
        let bound ← checkShapeLets d.paramName d.span [] d.lets
        checkShapeExpr bound d.body
  | other =>
      CheckM.fail "E3001" d.span s!"shape `{d.name}` parameter must be `vec3<numeric>`, got `{repr other}`"

mutual
def checkStepNodeAcyclicF : Nat → List (String × Span × List String) → List String → String → Span → CheckM Unit
  | 0, _, _, nm, sp => CheckM.fail "E3011" sp s!"recursive or excessively deep `step` call chain involving `{nm}`"
  | fuel + 1, graph, visiting, nm, sp =>
      if visiting.contains nm then
        CheckM.fail "E3011" sp s!"recursive `step` call cycle detected involving `{nm}`"
      else
        match graph.find? (fun e => e.1 == nm) with
        | none => .ok ()
        | some (_, _, callees) => checkStepCallListF fuel graph (nm :: visiting) sp callees

def checkStepCallListF : Nat → List (String × Span × List String) → List String → Span → List String → CheckM Unit
  | _, _, _, _, [] => .ok ()
  | fuel, graph, visiting, sp, c :: rest => do
      checkStepNodeAcyclicF fuel graph visiting c sp
      checkStepCallListF fuel graph visiting sp rest
end

def checkAllStepsAcyclic (graph : List (String × Span × List String)) :
    List (String × Span × List String) → CheckM Unit
  | [] => .ok ()
  | (nm, sp, _) :: rest => do
      checkStepNodeAcyclicF (graph.length + 1) graph [] nm sp
      checkAllStepsAcyclic graph rest

def checkStepGraphAcyclic (items : List WorldItem) : CheckM Unit :=
  let g := stepGraphFromItems items
  checkAllStepsAcyclic g g

def StepGraphAcyclic (items : List WorldItem) : Prop :=
  let g := stepGraphFromItems items
  ∀ nm sp cs, (nm, sp, cs) ∈ g → ¬ StepCallPath g nm nm

/-! ### Type-Definition Acyclicity (`E3011` for mutually recursive `record`/`enum` types) -/

def collectDeclTyRefs : DeclTy → List String
  | .vec3 inner | .fiber8 inner => collectDeclTyRefs inner
  | .named nm => [nm]
  | _ => []

def typeGraphFromItems (items : List WorldItem) : List (String × Span × List String) :=
  items.filterMap fun it =>
    match it with
    | .typeDecl d =>
        let refs := match d.body with
          | .recordT fs => fs.flatMap (fun p => collectDeclTyRefs p.2)
          | .enumT vs => vs.flatMap (fun p => match p.2 with | some t => collectDeclTyRefs t | none => [])
        some (d.name, d.span, refs)
    | _ => none

def checkTypeGraphAcyclic (items : List WorldItem) : CheckM Unit :=
  let g := typeGraphFromItems items
  checkAllStepsAcyclic g g

def TypeGraphAcyclic (items : List WorldItem) : Prop :=
  let g := typeGraphFromItems items
  ∀ nm sp cs, (nm, sp, cs) ∈ g → ¬ StepCallPath g nm nm

/-! ### Clock `when(...)` Acyclicity (`E3011` for self-referential or cyclic `when` clocks) -/

def clockGraphFromItems (items : List WorldItem) : List (String × Span × List String) :=
  items.filterMap fun it =>
    match it with
    | .clockDecl d =>
        let refs := match d.rate with
          | .whenClock condVar => [condVar]
          | _ => []
        some (d.name, d.span, refs)
    | _ => none

def checkClockGraphAcyclic (items : List WorldItem) : CheckM Unit :=
  let g := clockGraphFromItems items
  checkAllStepsAcyclic g g

def ClockGraphAcyclic (items : List WorldItem) : Prop :=
  let g := clockGraphFromItems items
  ∀ nm sp cs, (nm, sp, cs) ∈ g → ¬ StepCallPath g nm nm

/-! ## 5. Pass 1: Build Static `ElabEnv` & Validate Declarations -/

def addDeclName (env : ElabEnv) (nm : String) (sp : Span) : CheckM ElabEnv :=
  if env.hasDecl nm || (fixedSignature nm).isSome then
    CheckM.fail "E3003" sp s!"duplicate declaration `{nm}`"
  else
    .ok { env with declNames := nm :: env.declNames }

def checkUniqueNames (names : List String) (sp : Span) (what : String) : CheckM Unit :=
  let rec go (seen : List String) : List String → CheckM Unit
    | [] => .ok ()
    | n :: rest =>
        if seen.contains n then
          CheckM.fail "E3003" sp s!"duplicate {what} `{n}`"
        else go (n :: seen) rest
  go [] names

/-- Resolve an `IndexDecl` into a real `WrelaLang.Topology` (or edge domain) and validate `SpaceKind.wf`. -/
def registerIndexDecl (env : ElabEnv) (d : IndexDecl) : CheckM ElabEnv := do
  let env ← addDeclName env d.name d.span
  match d.kind with
  | .fin n =>
      if n == 0 then
        CheckM.fail "E3004" d.span s!"index `{d.name} = fin(0)` must have positive cardinality"
      else
        let topo : Topology := { name := d.name, space := .fin n }
        .ok { env with topologies := (d.name, topo) :: env.topologies }
  | .morton2d n =>
      if n == 0 || !isPow2 n then
        CheckM.fail "E3004" d.span s!"`morton2d({n})` requires a positive power-of-two side length"
      else
        let topo : Topology := { name := d.name, space := .morton2d n }
        .ok { env with topologies := (d.name, topo) :: env.topologies }
  | .grid2d nx ny =>
      if nx == 0 || ny == 0 then
        CheckM.fail "E3004" d.span s!"`grid2d({nx}, {ny})` requires strictly positive dimensions"
      else
        let topo : Topology := { name := d.name, space := .grid2d nx ny }
        .ok { env with topologies := (d.name, topo) :: env.topologies }
  | .morton3d n =>
      if n == 0 || !isPow2 n then
        CheckM.fail "E3004" d.span s!"`morton3d({n})` requires a positive power-of-two side length"
      else
        let topo : Topology := { name := d.name, space := .morton3d n }
        .ok { env with topologies := (d.name, topo) :: env.topologies }
  | .grid3d nx ny nz =>
      if nx == 0 || ny == 0 || nz == 0 then
        CheckM.fail "E3004" d.span s!"`grid3d({nx}, {ny}, {nz})` requires strictly positive dimensions"
      else
        let topo : Topology := { name := d.name, space := .grid3d nx ny nz }
        .ok { env with topologies := (d.name, topo) :: env.topologies }
  | .prod l r =>
      let spaceOf (dom : String) : Option SpaceKind :=
        match env.findTopo dom with
        | some t => some t.space
        | none => (env.findPool dom).map SpaceKind.fin
      match spaceOf l, spaceOf r with
      | some spL, some spR =>
          let topo : Topology := { name := d.name, space := .prod spL spR }
          .ok { env with
            topologies := (d.name, topo) :: env.topologies,
            prodDoms := (d.name, l, r) :: env.prodDoms }
      | none, _ => CheckM.fail "E3002" d.span s!"unknown left index domain `{l}` in `{d.name} = {l} * {r}`"
      | _, none => CheckM.fail "E3002" d.span s!"unknown right index domain `{r}` in `{d.name} = {l} * {r}`"
  | .neighbors base rad bm =>
      if !env.hasDom base then
        CheckM.fail "E3002" d.span s!"unknown base domain `{base}` in `neighbors({base}, ...)`"
      else
        let info : EdgeDomInfo := { name := d.name, baseDom := base, radius := rad, boundary := bm }
        .ok { env with edgeDoms := info :: env.edgeDoms }

/-- Register enum variant constructors without modifying `env.topologies`. -/
def registerEnumVariants (enumNm : String) (sp : Span) :
    List (String × Option DeclTy) → ElabEnv → CheckM ElabEnv
  | [], env => .ok env
  | (vnm, mty) :: rest, env =>
      if (env.findVariant vnm).isSome then
        CheckM.fail "E3003" sp s!"duplicate enum variant constructor `{vnm}`"
      else
        registerEnumVariants enumNm sp rest { env with variants := (vnm, enumNm, mty) :: env.variants }

/-- Single-item step of Pass 1a declaration collection. -/
def collectDeclPass1Step (env : ElabEnv) (it : WorldItem) : CheckM ElabEnv :=
  match it with
  | .importDecl d =>
      CheckM.fail "E2001" d.span s!"unmonomorphized `import` `{d.path}` reached elaborator"
  | .typeDecl d => do
      let env ← addDeclName env d.name d.span
      match d.body with
      | .enumT vs => do
          checkUniqueNames (vs.map Prod.fst) d.span "enum variant"
          registerEnumVariants d.name d.span vs { env with types := (d.name, d.body) :: env.types }
      | .recordT fs => do
          checkUniqueNames (fs.map Prod.fst) d.span "record field"
          .ok { env with types := (d.name, d.body) :: env.types }
  | .indexDecl d => registerIndexDecl env d
  | .poolDecl d => do
      let env ← addDeclName env d.name d.span
      if d.maxCap == 0 then
        CheckM.fail "E3004" d.span s!"pool `{d.name}` must have positive `max` capacity"
      else
        let topo : Topology := { name := d.name, space := .fin d.maxCap }
        .ok { env with
          pools := (d.name, d.maxCap) :: env.pools,
          topologies := (d.name, topo) :: env.topologies }
  | .clockDecl d => do
      let env ← addDeclName env d.name d.span
      let (defClk, has1x) := match d.rate with
        | .rate1x =>
            if !env.hasRate1x then (ClockId.clk d.name, true)
            else (env.defaultClk, true)
        | _ =>
            match env.defaultClk with
            | .always => (ClockId.clk d.name, env.hasRate1x)
            | c => (c, env.hasRate1x)
      .ok { env with clocks := (d.name, d.rate) :: env.clocks, defaultClk := defClk, hasRate1x := has1x }
  | .shapeDecl d => do
      let env ← addDeclName env d.name d.span
      .ok { env with shapes := (d.name, d.paramTy, d.retTy) :: env.shapes }
  | .stepDecl d => do
      let env ← addDeclName env d.name d.span
      checkUniqueNames (d.params.map Prod.fst) d.span "step parameter"
      .ok { env with
        snapshotSteps := if d.snapshot then d.name :: env.snapshotSteps else env.snapshotSteps
        steps := (d.name, d.params.map Prod.snd, d.retTy) :: env.steps }
  | .cortexDecl d => do
      let env ← addDeclName env d.name d.span
      if d.maxActive == 0 || d.minActive > d.maxActive then
        CheckM.fail "E3011" d.span s!"cortex `{d.name}` active range `{d.minActive}..{d.maxActive}` is invalid"
      else
        .ok { env with cortices := d.name :: env.cortices }
  | .dynamicsDecl d => do
      let env ← addDeclName env d.name d.span
      .ok { env with dynamicsNames := d.name :: env.dynamicsNames }
  | .lawDecl d => do
      let env ← addDeclName env d.name d.span
      .ok { env with laws := d.name :: env.laws }
  | .probeDecl d => addDeclName env d.name d.span
  | .tuneDecl d => addDeclName env d.name d.span
  | .bundleDecl d => addDeclName env d.name d.span
  | .testDecl d => addDeclName env d.name d.span
  | _ => .ok env

def collectDeclsPass1Aux (acc : ElabEnv) : List WorldItem → CheckM ElabEnv
  | [] => .ok acc
  | it :: rest => do
      let acc' ← collectDeclPass1Step acc it
      collectDeclsPass1Aux acc' rest

def collectDeclsPass1 (items : List WorldItem) : CheckM ElabEnv :=
  collectDeclsPass1Aux {} items

/-- Resolve state clock: explicit `@clk` is checked against `env.clocks`;
    unannotated state inherits its unique writer dynamics clock if there is exactly one,
    rejects multi-clock unannotated writes with `E3006`, and falls back to `env.defaultClk`
    only when there are zero writers. -/
def resolveStateClk (env : ElabEnv) (writerClks : List (String × List String))
    (stateName : String) (clkOpt : Option String) (sp : Span) : CheckM ClockId :=
  match clkOpt with
  | some c =>
      if (env.findClock c).isSome then .ok (.clk c)
      else CheckM.fail "E3002" sp s!"unknown clock `{c}`"
  | none =>
      match lookupWriterClks writerClks stateName with
      | [] => .ok env.defaultClk
      | [c] =>
          if (env.findClock c).isSome then .ok (.clk c) else .ok env.defaultClk
      | c1 :: c2 :: _ =>
          CheckM.fail "E3006" sp
            s!"state `{stateName}` is written under multiple clocks (`{c1}`, `{c2}`) without an explicit `@clk` annotation"

def checkFieldInitVal (env : ElabEnv) (ty : DeclTy) (initVal : Nat) (sp : Span) : CheckM Unit :=
  match ty with
  | .htable8 =>
      if initVal == 0 then .ok ()
      else CheckM.fail "E3001" sp "An htable8 starts empty. Use initializer 0 and update it with ht8_put."
  | .idx colDom =>
      match env.domCard? colDom with
      | some card =>
          if initVal < card then .ok ()
          else CheckM.fail "E3004" sp s!"initial value {initVal} out of bounds for `idx<{colDom}>` (cardinality {card})"
      | none => CheckM.fail "E3004" sp s!"unknown index domain `{colDom}`"
  | .bool =>
      if initVal ≤ 1 then .ok ()
      else CheckM.fail "E3001" sp s!"boolean field initializer must be `0` or `1`, got `{initVal}`"
  | _ => .ok ()

/-- Decode in source order. No host parsing, path lookup or implicit
    channel permutation. Every two ASCII digits denote exactly one byte. -/
def packedWords? (text : String) (count : Nat) : Option ByteArray := do
  let src := text.toUTF8
  guard (src.size == count*8)
  let mut bytes := ByteArray.emptyWithCapacity (4*count)
  for i in [:4*count] do
    let a ← hexValB src[2*i]!
    let b ← hexValB src[2*i+1]!
    bytes := bytes.push (UInt8.ofNat (a*16+b))
  return bytes

def checkFieldInit (env : ElabEnv) (d : FieldDecl) : CheckM Unit := do
  checkFieldInitVal env d.ty d.initVal d.span
  if let some i := d.initAt then
    let n := (env.domCard? d.indexSet).getD 0
    unless i < n do
      CheckM.fail "E3004" d.span
        s!"initial cell {i} outside `{d.name}[{d.indexSet}]` (cardinality {n})"
  if let some hex := d.initHex then
    let n := (env.domCard? d.indexSet).getD 0
    unless n > 0 && d.initAt.isNone && d.initVal == 0 &&
        (d.ty == .i32 || d.ty == .u32) && (env.findPool d.indexSet).isNone &&
        (packedWords? hex n).isSome do
      CheckM.fail "E3004" d.span s!"packed field `{d.name}` requires {4*n} hex-encoded bytes in a dense i32 or u32 domain"

theorem initial_cell_bounded (env : ElabEnv) (d : FieldDecl) (i : Nat)
    (atCell : d.initAt = some i) (ok : checkFieldInit env d = .ok ()) :
    i < (env.domCard? d.indexSet).getD 0 := by
  simp only [checkFieldInit,atCell,Bind.bind,Except.bind] at ok
  split at ok <;> try contradiction
  split at ok
  · assumption
  · cases ok

def checkOptTysValid (env : ElabEnv) (sp : Span) : List (String × Option DeclTy) → CheckM Unit
  | [] => .ok ()
  | (_, none) :: rest => checkOptTysValid env sp rest
  | (_, some ty) :: rest => do checkDeclTyValid env sp ty; checkOptTysValid env sp rest

def checkNamedTysValid (env : ElabEnv) (sp : Span) : List (String × DeclTy) → CheckM Unit
  | [] => .ok ()
  | (_, ty) :: rest => do checkDeclTyValid env sp ty; checkNamedTysValid env sp rest

def checkTuneEntriesValid (env : ElabEnv) (sp : Span) : List TuneEntry → CheckM Unit
  | [] => .ok ()
  | e :: rest =>
      if !env.hasDecl e.target then
        CheckM.fail "E3002" sp s!"unknown tune target `{e.target}`"
      else checkTuneEntriesValid env sp rest

def cortexEntrySectionName : CortexEntry → Option String
  | .hotState _ => some "hot_state"
  | .weights _ _ _ => some "weights"
  | .dendrites _ _ => some "dendrites"
  | .transform _ => some "transform"
  | .memory _ _ _ => some "memory"
  | .coldBank _ _ _ _ => some "cold_bank"
  | .formulaSlab _ _ _ _ _ => some "cold_bank"
  | .plasticity _ => none

def checkPlasticityRules (env : ElabEnv) (sections : List String) (sp : Span) : List PlasticityRule → CheckM Unit
  | [] => .ok ()
  | r :: rest => do
      match r with
      | .hebbian rate clk =>
          if rate == 0 then CheckM.fail "E3011" sp "`hebbian(rate: 0)` requires positive learning rate"
          else if (env.findClock clk).isNone then CheckM.fail "E3002" sp s!"unknown clock `{clk}` in plasticity rule"
          else .ok ()
      | .homeostasis bps clk =>
          if bps == 0 || bps > 10000 then
            CheckM.fail "E3011" sp s!"`homeostasis(target_bps: {bps})` must be in `1..10000`"
          else if (env.findClock clk).isNone then CheckM.fail "E3002" sp s!"unknown clock `{clk}` in plasticity rule"
          else .ok ()
      | .neurogenesis trig _ clk =>
          if (env.findClock clk).isNone then CheckM.fail "E3002" sp s!"unknown clock `{clk}` in plasticity rule"
          else if trig != "surprise" && (env.findField trig).isNone && (env.findEntity trig).isNone then
            CheckM.fail "E3002" sp s!"unknown neurogenesis trigger `{trig}`"
          else .ok ()
      | .bundleHv tgt clk =>
          if (env.findClock clk).isNone then CheckM.fail "E3002" sp s!"unknown clock `{clk}` in plasticity rule"
          else if !sections.contains tgt && !env.hasDecl tgt then
            CheckM.fail "E3002" sp s!"unknown `bundle_hv` target `{tgt}`"
          else .ok ()
      | .consolidate tgt clk =>
          if (env.findClock clk).isNone then CheckM.fail "E3002" sp s!"unknown clock `{clk}` in plasticity rule"
          else if !sections.contains tgt && !env.hasDecl tgt then
            CheckM.fail "E3002" sp s!"unknown `consolidate` target `{tgt}`"
          else .ok ()
      checkPlasticityRules env sections sp rest

def checkCortexEntries (env : ElabEnv) (sections : List String) (sp : Span) : List CortexEntry → CheckM Unit
  | [] => .ok ()
  | e :: rest => do
      match e with
      | .hotState sz =>
          if sz == 0 then CheckM.fail "E3011" sp "`hot_state` must be positive" else .ok ()
      | .weights _ _ clk | .dendrites _ clk =>
          if (env.findClock clk).isNone then CheckM.fail "E3002" sp s!"unknown clock `{clk}` in cortex" else .ok ()
      | .transform _ => .ok ()
      | .memory _ bits clk =>
          if bits == 0 then CheckM.fail "E3011" sp "`memory` bit width must be positive"
          else if (env.findClock clk).isNone then CheckM.fail "E3002" sp s!"unknown clock `{clk}` in cortex memory"
          else .ok ()
      | .coldBank slab lru _ clk =>
          if slab == 0 || lru == 0 then CheckM.fail "E3011" sp "`cold_bank` slab and lru sizes must be positive"
          else if (env.findClock clk).isNone then CheckM.fail "E3002" sp s!"unknown clock `{clk}` in cortex cold_bank"
          else .ok ()
      | .formulaSlab _ _ lru _ clk =>
          if lru == 0 then CheckM.fail "E3011" sp "`formula_slab` lru size must be positive"
          else if (env.findClock clk).isNone then CheckM.fail "E3002" sp s!"unknown clock `{clk}` in cortex formula_slab"
          else .ok ()
      | .plasticity rules => checkPlasticityRules env sections sp rules
      checkCortexEntries env sections sp rest

/-- Single-item step of Pass 1b state registration & type/init/cortex validation. -/
def collectDeclPass2Step (writerClks : List (String × List String)) (env : ElabEnv) (it : WorldItem) :
    CheckM ElabEnv :=
  match it with
  | .typeDecl d =>
      match d.body with
      | .enumT vs => do checkOptTysValid env d.span vs; .ok env
      | .recordT fs => do checkNamedTysValid env d.span fs; .ok env
  | .fieldDecl d => do
      let env ← addDeclName env d.name d.span
      if !env.hasDom d.indexSet then
        CheckM.fail "E3002" d.span s!"unknown index domain `{d.indexSet}` for field `{d.name}`"
      else do
        checkDeclTyValid env d.span d.ty
        checkFieldInit env d
        let clk ← resolveStateClk env writerClks d.name d.clk d.span
        let info : FieldInfo := {
          name := d.name, dom := d.indexSet, ty := d.ty,
          clk := clk, blanket := effectiveBlanket d.name d.blanket }
        .ok { env with fields := info :: env.fields }
  | .entityDecl d => do
      let env ← addDeclName env d.name d.span
      if !env.hasDom d.indexSet then
        CheckM.fail "E3002" d.span s!"unknown index domain `{d.indexSet}` for entity `{d.name}`"
      else do
        checkUniqueNames (d.fields.map Prod.fst) d.span "entity field"
        checkNamedTysValid env d.span d.fields
        let clk ← resolveStateClk env writerClks d.name d.clk d.span
        let info : EntityInfo := {
          name := d.name, dom := d.indexSet, fields := d.fields,
          clk := clk, blanket := effectiveBlanket d.name d.blanket }
        .ok { env with entities := info :: env.entities }
  | .htableDecl d => do
      let env ← addDeclName env d.name d.span
      if d.cap == 0 || d.probe == 0 || d.probe > d.cap then
        CheckM.fail "E3004" d.span s!"htable `{d.name}` requires `0 < probe <= cap`"
      else do
        checkDeclTyValid env d.span d.keyTy
        checkDeclTyValid env d.span d.valTy
        let clk ← resolveStateClk env writerClks d.name d.clk d.span
        let info : HTableInfo := {
          name := d.name, cap := d.cap, probe := d.probe,
          keyTy := d.keyTy, valTy := d.valTy,
          clk := clk, blanket := effectiveBlanket d.name d.blanket }
        .ok { env with htables := info :: env.htables }
  | .channelDecl d => do
      let env ← addDeclName env d.name d.span
      if d.cap == 0 then
        CheckM.fail "E3004" d.span s!"channel `{d.name}` must have positive capacity"
      else do
        checkDeclTyValid env d.span d.ty
        let info : ChannelInfo := { name := d.name, cap := d.cap, ty := d.ty, dir := d.dir }
        .ok { env with channels := info :: env.channels }
  | .shapeDecl d => do
      checkDeclTyValid env d.span d.paramTy
      checkDeclTyValid env d.span d.retTy
      .ok env
  | .stepDecl d => do
      checkNamedTysValid env d.span d.params
      checkDeclTyValid env d.span d.retTy
      .ok env
  | .cortexDecl _ => .ok env
  | .bundleDecl d =>
      if d.budgetBytes == 0 || d.lineageEvery == 0 then
        CheckM.fail "E3011" d.span s!"bundle `{d.name}` requires positive `budget` and `lineage_proof` interval"
      else if (env.findClock d.growClock).isNone then
        CheckM.fail "E3002" d.span s!"unknown clock `{d.growClock}` in bundle `{d.name}`"
      else .ok env
  | .tuneDecl d => do
      checkTuneEntriesValid env d.span d.entries
      .ok env
  | _ => .ok env

def collectDeclsPass2 (writerClks : List (String × List String)) (env : ElabEnv) :
    List WorldItem → CheckM ElabEnv
  | [] => .ok env
  | it :: rest => do
      let env' ← collectDeclPass2Step writerClks env it
      collectDeclsPass2 writerClks env' rest

/-- Pass 1c: validate `clock when(...)` triggers (after fields/entities/channels are registered),
    `clock delay(k)` positive ticks (`k > 0`), and `cortex` entries/plasticity targets. -/
def validateClocksPass (env : ElabEnv) : List WorldItem → CheckM Unit
  | [] => .ok ()
  | .clockDecl d :: rest =>
      match d.rate with
      | .delayClock k =>
          if k == 0 then
            CheckM.fail "E3011" d.span s!"clock `{d.name} = delay(0)` requires positive tick delay"
          else validateClocksPass env rest
      | .whenClock condVar =>
          if condVar == d.name then
            CheckM.fail "E3011" d.span s!"self-referential clock `clock {d.name} = when({condVar})`"
          else if (env.findField condVar).isSome || (env.findEntity condVar).isSome ||
             (env.findChannel condVar).isSome || (env.findClock condVar).isSome then
            validateClocksPass env rest
          else
            CheckM.fail "E3002" d.span s!"unknown condition trigger `{condVar}` in `clock {d.name} = when({condVar})`"
      | _ => validateClocksPass env rest
  | .cortexDecl d :: rest => do
      let sections := d.entries.filterMap cortexEntrySectionName
      checkCortexEntries env sections d.span d.entries
      validateClocksPass env rest
  | _ :: rest => validateClocksPass env rest

/-! ## 6. Bidirectional Expression Elaboration (`checkExpr` / `inferExpr`) -/

def checkClockCompat (curClk exprClk : ClockId) (sp : Span) : CheckM ClockId :=
  match ClockId.join curClk exprClk with
  | some c => .ok c
  | none =>
      CheckM.fail "E3006" sp
        s!"clock mismatch between `{repr curClk}` and `{repr exprClk}`; wrap cross-clock state read in `hold(...)`"

def checkIndexArg (_env : ElabEnv) (expectedDom : String) (idx : TypedExpr) (sp : Span) : CheckM Unit :=
  match idx.ty with
  | .idx d =>
      if d == expectedDom then .ok ()
      else CheckM.fail "E3004" sp s!"index domain mismatch: expected `idx<{expectedDom}>`, got `idx<{d}>`"
  | other =>
      CheckM.fail "E3004" sp s!"index expression must have type `idx<{expectedDom}>`, got `{repr other}`"

def bindMatchPat (env : ElabEnv) (ctx : LocalCtx) (scrutTy : DeclTy) (scrutClk : ClockId)
    (scrutDeps : List StateDep) (sp : Span) (pat : DeclPat) : CheckM LocalCtx :=
  match pat with
  | .wild => .ok ctx
  | .lit _ =>
      if scrutTy.isNumeric then .ok ctx
      else CheckM.fail "E3007" sp s!"integer pattern is invalid for scrutinee type `{repr scrutTy}`"
  | .boolLit _ =>
      if scrutTy == .bool then .ok ctx
      else CheckM.fail "E3007" sp s!"boolean pattern is invalid for scrutinee type `{repr scrutTy}`"
  | .variant vnm mb =>
      match scrutTy with
      | .named enm =>
          match env.findVariant vnm with
          | some (vEnum, mPayload) =>
              if vEnum != enm then
                CheckM.fail "E3007" sp s!"variant `{vnm}` belongs to enum `{vEnum}`, not `{enm}`"
              else match mPayload, mb with
              | none, none => .ok ctx
              | some pty, some b => bindLocalChecked ctx sp b pty scrutClk false scrutDeps false
              | some _, none => CheckM.fail "E3007" sp s!"variant `{vnm}` requires a payload binding"
              | none, some _ => CheckM.fail "E3007" sp s!"nullary variant `{vnm}` does not carry a payload"
          | none => CheckM.fail "E3007" sp s!"unknown enum variant `{vnm}`"
      | _ => CheckM.fail "E3007" sp s!"variant pattern `{vnm}` is invalid for non-enum type `{repr scrutTy}`"

/- Bidirectional checking & inference: `checkExpr` propagates `expectedTy` through literals,
   `vec3`, `if`, `let`, `match`, `repeat`, `fold`, unary `-`/`~`/`hold`, and type-preserving binary ops. -/
mutual
def checkExpr (env : ElabEnv) (ctx : LocalCtx) (expectedTy : DeclTy) (e : DeclExpr) : CheckM TypedExpr :=
  match e with
  | .lit sp n =>
      if expectedTy.isNumeric then
        .ok (.lit sp expectedTy .always ctx.curScope n)
      else
        CheckM.fail "E3001" sp s!"type mismatch: expected `{repr expectedTy}`, got integer literal `{n}`"
  | .vec3Lit sp x y z =>
      match expectedTy with
      | .vec3 inner =>
          if inner.isNumeric then do
            let tx ← checkExpr env ctx inner x
            requireScalar ctx tx
            let ty' ← checkExpr env ctx inner y
            requireScalar ctx ty'
            let tz ← checkExpr env ctx inner z
            requireScalar ctx tz
            let c1 ← checkClockCompat tx.clk ty'.clk sp
            let c2 ← checkClockCompat c1 tz.clk sp
            let _ ← checkClockCompat ctx.curClk c2 sp
            .ok (.vec3Lit sp inner c2 ctx.curScope tx ty' tz)
          else CheckM.fail "E3001" sp s!"`vec3` element type `{repr inner}` must be numeric"
      | _ => CheckM.fail "E3001" sp s!"type mismatch: expected `{repr expectedTy}`, got `vec3(...)`"
  | .ifE sp cond thn els => do
      let tc ← checkExpr env ctx .bool cond
      requireScalar ctx tc
      let tt ← checkExpr env ctx expectedTy thn
      requireScalar ctx tt
      let te ← checkExpr env ctx expectedTy els
      requireScalar ctx te
      let c1 ← checkClockCompat tc.clk tt.clk sp
      let c2 ← checkClockCompat c1 te.clk sp
      let _ ← checkClockCompat ctx.curClk c2 sp
      .ok (.ifE sp expectedTy c2 ctx.curScope tc tt te)
  | .letE sp x v b => do
      let tv ← inferExpr env ctx v
      let ctx' ← bindLocalChecked ctx sp x tv.ty tv.clk (isStateBackedTypedExpr ctx tv) (exprStateDeps ctx tv) false (typedExprIsCollection ctx tv)
      let tb ← checkExpr env ctx' expectedTy b
      let c ← checkClockCompat tv.clk tb.clk sp
      let _ ← checkClockCompat ctx.curClk c sp
      .ok (.letE sp expectedTy c ctx.curScope x tv tb)
  | .matchE sp scrut arms =>
      match arms with
      | [] => CheckM.fail "E3007" sp "empty `match` expression is not exhaustive"
      | a0 :: arest => do
          let ts ← inferExpr env ctx scrut
          requireScalar ctx ts
          let sDeps := exprStateDeps ctx ts
          let (tarms, armsClk) ← checkMatchArmsRest env ctx ts.ty ts.clk sDeps sp expectedTy (a0 :: arest)
          if !patsExhaustive env ts.ty (tarms.map Prod.fst) then
            CheckM.fail "E3007" sp s!"non-exhaustive `match` on type `{repr ts.ty}`"
          else do
            let c ← checkClockCompat ts.clk armsClk sp
            let _ ← checkClockCompat ctx.curClk c sp
            .ok (.matchE sp expectedTy c ctx.curScope ts tarms)
  | .repeatE sp k acc init body =>
      if k == 0 then
        CheckM.fail "E3011" sp "`repeat` requires `max >= 1`"
      else do
        let ti ← checkExpr env ctx expectedTy init
        requireScalar ctx ti
        let ctx' ← bindLocalChecked ctx sp acc expectedTy ti.clk false (exprStateDeps ctx ti) false false
        let tb ← checkExpr env ctx' expectedTy body
        requireScalar ctx' tb
        let c ← checkClockCompat ti.clk tb.clk sp
        let _ ← checkClockCompat ctx.curClk c sp
        .ok (.repeatE sp expectedTy c ctx.curScope k acc ti tb)
  | .foldE sp v dom acc init body =>
      if !env.hasDom dom then
        CheckM.fail "E3002" sp s!"unknown index domain `{dom}` in `fold`"
      else do
        let ti ← checkExpr env ctx expectedTy init
        requireScalar ctx ti
        let ctx1 ← bindLocalChecked ctx sp v (.idx dom) .always false [] false false
        let ctx' ← bindLocalChecked ctx1 sp acc expectedTy ti.clk false (exprStateDeps ctx ti) false false
        let tb ← checkExpr env ctx' expectedTy body
        requireScalar ctx' tb
        let c ← checkClockCompat ti.clk tb.clk sp
        let _ ← checkClockCompat ctx.curClk c sp
        .ok (.foldE sp expectedTy c ctx.curScope v dom acc ti tb)
  | .unop sp op a =>
      match op with
      | .neg =>
          if negValidForTy expectedTy then do
            let ta ← checkExpr env ctx expectedTy a
            requireScalar ctx ta
            let _ ← checkClockCompat ctx.curClk ta.clk sp
            .ok (.unop sp expectedTy ta.clk ctx.curScope .neg ta)
          else CheckM.fail "E3001" sp s!"unary `-` is not valid for expected type `{repr expectedTy}`"
      | .bitNot =>
          if bitNotValidForTy expectedTy then do
            let ta ← checkExpr env ctx expectedTy a
            requireScalar ctx ta
            let _ ← checkClockCompat ctx.curClk ta.clk sp
            .ok (.unop sp expectedTy ta.clk ctx.curScope .bitNot ta)
          else CheckM.fail "E3001" sp s!"bitwise `~` is not valid for expected type `{repr expectedTy}`"
      | .hold =>
          if ctx.pureOnly then
            CheckM.fail "E3006" sp "`hold` is forbidden inside pure `step`"
          else do
            let ta ← checkExpr env { ctx with curClk := .always, allowMutate := false } expectedTy a
            requireScalar ctx ta
            .ok (.unop sp expectedTy .always ctx.curScope .hold ta)
      | .not => do
          if expectedTy != .bool then
            CheckM.fail "E3001" sp s!"type mismatch: expected `{repr expectedTy}`, got `bool` from `!`"
          else do
            let ta ← checkExpr env ctx .bool a
            requireScalar ctx ta
            let _ ← checkClockCompat ctx.curClk ta.clk sp
            .ok (.unop sp .bool ta.clk ctx.curScope .not ta)
      | .prev =>
          if ctx.pureOnly then
            CheckM.fail "E3006" sp "`prev` is forbidden inside pure `step`"
          else do
            let ta ← checkExpr env { ctx with allowMutate := false } expectedTy a
            if !isStateBackedTypedExpr ctx ta then
              CheckM.fail "E3006" sp "`prev` may only be applied to state-backed field/entity reads"
            else do
              requireScalar ctx ta
              let _ ← checkClockCompat ctx.curClk ta.clk sp
              .ok (.unop sp expectedTy ta.clk ctx.curScope .prev ta)
  | .binop sp op a b =>
      if op.preservesTy && binopResultTy op expectedTy == some expectedTy then do
        let ta ← checkExpr env ctx expectedTy a
        requireScalar ctx ta
        let tb ← checkExpr env ctx expectedTy b
        requireScalar ctx tb
        let c ← checkClockCompat ta.clk tb.clk sp
        let _ ← checkClockCompat ctx.curClk c sp
        .ok (.binop sp expectedTy c ctx.curScope op ta tb)
      else if op.isShift && binopResultTy op expectedTy == some expectedTy then do
        let ta ← checkExpr env ctx expectedTy a
        requireScalar ctx ta
        let tb ← inferExpr env ctx b
        requireScalar ctx tb
        if !tb.ty.isNumeric then
          CheckM.fail "E3001" b.span s!"shift count must be numeric, got `{repr tb.ty}`"
        else do
          let c ← checkClockCompat ta.clk tb.clk sp
          let _ ← checkClockCompat ctx.curClk c sp
          .ok (.binop sp expectedTy c ctx.curScope op ta tb)
      else do
        let te ← inferExpr env ctx (.binop sp op a b)
        if te.ty == expectedTy then .ok te
        else CheckM.fail "E3001" sp s!"type mismatch: expected `{repr expectedTy}`, got `{repr te.ty}`"
  | other => do
      let te ← inferExpr env ctx other
      if te.ty == expectedTy then .ok te
      else CheckM.fail "E3001" other.span s!"type mismatch: expected `{repr expectedTy}`, got `{repr te.ty}`"
termination_by sizeOf e * 4 + 3

def inferExpr (env : ElabEnv) (ctx : LocalCtx) (e : DeclExpr) : CheckM TypedExpr :=
  match e with
  | .lit sp n => .ok (.lit sp .i32 .always ctx.curScope n)
  | .boolLit sp b => .ok (.boolLit sp .always ctx.curScope b)
  | .strLit sp s => .ok (.strLit sp .always ctx.curScope s)
  | .var sp x =>
      match ctx.findLocal x with
      | some lv => do
          let _ ← checkClockCompat ctx.curClk lv.clk sp
          .ok (.var sp lv.ty lv.clk ctx.curScope x)
      | none =>
          match env.findVariant x with
          | some (enumNm, none) => .ok (.var sp (.named enumNm) .always ctx.curScope x)
          | some (_, some _) =>
              CheckM.fail "E3001" sp s!"enum variant `{x}` requires a payload argument"
          | none =>
              if ctx.allowLaws && env.laws.contains x then
                .ok (.var sp .bool .always ctx.curScope x)
              else
                CheckM.fail "E3002" sp s!"unknown identifier `{x}`"
  | .vec3Lit sp x y z => do
      let tx ← inferExpr env ctx x
      requireScalar ctx tx
      let elemTy := tx.ty
      if !elemTy.isNumeric then
        CheckM.fail "E3001" sp s!"`vec3` components must be numeric, got `{repr elemTy}`"
      else do
        let ty' ← checkExpr env ctx elemTy y
        requireScalar ctx ty'
        let tz ← checkExpr env ctx elemTy z
        requireScalar ctx tz
        let c1 ← checkClockCompat tx.clk ty'.clk sp
        let c2 ← checkClockCompat c1 tz.clk sp
        let _ ← checkClockCompat ctx.curClk c2 sp
        .ok (.vec3Lit sp elemTy c2 ctx.curScope tx ty' tz)
  | .unop sp op a =>
      match op with
      | .hold =>
          if ctx.pureOnly then
            CheckM.fail "E3006" sp "`hold` is forbidden inside pure `step`"
          else do
            let ta ← inferExpr env { ctx with curClk := .always, allowMutate := false } a
            requireScalar ctx ta
            .ok (.unop sp ta.ty .always ctx.curScope .hold ta)
      | .prev =>
          if ctx.pureOnly then
            CheckM.fail "E3006" sp "`prev` is forbidden inside pure `step`"
          else do
            let ta ← inferExpr env { ctx with allowMutate := false } a
            if !isStateBackedTypedExpr ctx ta then
              CheckM.fail "E3006" sp "`prev` may only be applied to state-backed field/entity reads"
            else do
              requireScalar ctx ta
              let _ ← checkClockCompat ctx.curClk ta.clk sp
              .ok (.unop sp ta.ty ta.clk ctx.curScope .prev ta)
      | .not => do
          let ta ← checkExpr env ctx .bool a
          requireScalar ctx ta
          let _ ← checkClockCompat ctx.curClk ta.clk sp
          .ok (.unop sp .bool ta.clk ctx.curScope .not ta)
      | .neg => do
          let ta ← inferExpr env ctx a
          requireScalar ctx ta
          if negValidForTy ta.ty then do
            let _ ← checkClockCompat ctx.curClk ta.clk sp
            .ok (.unop sp ta.ty ta.clk ctx.curScope .neg ta)
          else
            CheckM.fail "E3001" sp s!"unary `-` requires numeric, `vec3`, `fiber8`, or `leech24` operand, got `{repr ta.ty}`"
      | .bitNot => do
          let ta ← inferExpr env ctx a
          requireScalar ctx ta
          if bitNotValidForTy ta.ty then do
            let _ ← checkClockCompat ctx.curClk ta.clk sp
            .ok (.unop sp ta.ty ta.clk ctx.curScope .bitNot ta)
          else
            CheckM.fail "E3001" sp s!"bitwise `~` requires integer, `hv4k`, `fiber8`, or `leech24` operand, got `{repr ta.ty}`"
  | .binop sp op a b =>
      if op.isShift then do
        let ta ← inferExpr env ctx a
        requireScalar ctx ta
        let tb ← inferExpr env ctx b
        requireScalar ctx tb
        if !tb.ty.isNumeric then
          CheckM.fail "E3001" b.span s!"shift count must be numeric, got `{repr tb.ty}`"
        else do
          let c ← checkClockCompat ta.clk tb.clk sp
          let _ ← checkClockCompat ctx.curClk c sp
          match binopResultTy op ta.ty with
          | some resTy => .ok (.binop sp resTy c ctx.curScope op ta tb)
          | none => CheckM.fail "E3001" sp s!"shift `{repr op}` is not valid for type `{repr ta.ty}`"
      else do
        let (ta, tb) ← inferLitPair env ctx a b
        requireScalar ctx ta
        requireScalar ctx tb
        let c ← checkClockCompat ta.clk tb.clk sp
        let _ ← checkClockCompat ctx.curClk c sp
        match binopResultTy op ta.ty with
        | some resTy => .ok (.binop sp resTy c ctx.curScope op ta tb)
        | none =>
            CheckM.fail "E3001" sp s!"operator `{repr op}` is not valid for type `{repr ta.ty}`"
  | .fieldGet sp base fld => do
      let tb ← inferExpr env ctx base
      requireScalar ctx tb
      let _ ← checkClockCompat ctx.curClk tb.clk sp
      match tb.ty with
      | .vec3 inner =>
          if fld == "x" || fld == "y" || fld == "z" then
            .ok (.fieldGet sp inner tb.clk ctx.curScope tb fld)
          else
            CheckM.fail "E3003" sp s!"`vec3` has only fields `x`, `y`, `z`; got `.{fld}`"
      | .named rnm =>
          match env.findType rnm with
          | some (.recordT fs) =>
              match fs.find? (fun p => p.1 == fld) with
              | some (_, fty) => .ok (.fieldGet sp fty tb.clk ctx.curScope tb fld)
              | none => CheckM.fail "E3003" sp s!"record `{rnm}` has no field `.{fld}`"
          | _ => CheckM.fail "E3001" sp s!"cannot project field `.{fld}` from non-record type `{rnm}`"
      | other =>
          CheckM.fail "E3001" sp s!"cannot project field `.{fld}` from type `{repr other}`"
  | .indexGet sp arr idx =>
      if ctx.pureOnly then
        CheckM.fail "E3005" sp s!"state read `{arr}[...]` is forbidden inside pure `step`"
      else match env.findField arr with
      | none => CheckM.fail "E3002" sp s!"unknown field `{arr}`"
      | some fi =>
          if (env.findProdDom fi.dom).isSome then
            CheckM.fail "E3004" sp s!"field `{arr}` is indexed by product domain `{fi.dom}`; use 2D syntax `{arr}[i, j]`"
          else do
            let ti ← inferExpr env ctx idx
            requireScalar ctx ti
            checkIndexArg env fi.dom ti idx.span
            if !blanketReadOk ctx.curScope fi.blanket ti || (ctx.snapshot && fi.blanket != .world) then
              CheckM.fail "E3005" sp s!"blanket isolation violation: cannot read field `{arr}` in `{repr ctx.curScope}`"
            else do
              let c ← checkClockCompat fi.clk ti.clk sp
              let _ ← checkClockCompat ctx.curClk c sp
              .ok (.indexGet sp fi.ty c ctx.curScope arr fi.dom ti)
  | .indexGet2 sp arr i1 i2 =>
      if ctx.pureOnly then
        CheckM.fail "E3005" sp s!"state read `{arr}[..., ...]` is forbidden inside pure `step`"
      else match env.findField arr with
      | none => CheckM.fail "E3002" sp s!"unknown field `{arr}`"
      | some fi =>
          match env.findProdDom fi.dom with
          | none =>
              CheckM.fail "E3004" sp s!"field `{arr}` domain `{fi.dom}` is not a product domain `A * B`"
          | some (d1, d2) => do
              let t1 ← inferExpr env ctx i1
              requireScalar ctx t1
              let t2 ← inferExpr env ctx i2
              requireScalar ctx t2
              checkIndexArg env d1 t1 i1.span
              checkIndexArg env d2 t2 i2.span
              if !blanketReadOk ctx.curScope fi.blanket t1 then
                CheckM.fail "E3005" sp s!"blanket isolation violation: cannot read field `{arr}` in `{repr ctx.curScope}`"
              else do
                let c1 ← checkClockCompat fi.clk t1.clk sp
                let c2 ← checkClockCompat c1 t2.clk sp
                let _ ← checkClockCompat ctx.curClk c2 sp
                .ok (.indexGet2 sp fi.ty c2 ctx.curScope arr d1 d2 t1 t2)
  | .entityField sp ent idx fld =>
      if ctx.pureOnly then
        CheckM.fail "E3005" sp s!"state read `{ent}[...].{fld}` is forbidden inside pure `step`"
      else match env.findEntity ent with
      | none => CheckM.fail "E3002" sp s!"unknown entity `{ent}`"
      | some ei =>
          if (env.findProdDom ei.dom).isSome then
            CheckM.fail "E3004" sp s!"entity `{ent}` is indexed by product domain `{ei.dom}`; use 2D syntax `{ent}[i, j].{fld}`"
          else
            match ei.fields.find? (fun p => p.1 == fld) with
            | none => CheckM.fail "E3003" sp s!"entity `{ent}` has no field `.{fld}`"
            | some (_, fty) => do
                let ti ← inferExpr env ctx idx
                requireScalar ctx ti
                checkIndexArg env ei.dom ti idx.span
                if !blanketReadOk ctx.curScope ei.blanket ti then
                  CheckM.fail "E3005" sp s!"blanket isolation violation: cannot read `{ent}[...].{fld}` in `{repr ctx.curScope}`"
                else do
                  let c ← checkClockCompat ei.clk ti.clk sp
                  let _ ← checkClockCompat ctx.curClk c sp
                  .ok (.entityField sp fty c ctx.curScope ent ei.dom ti fld)
  | .entityField2 sp ent i1 i2 fld =>
      if ctx.pureOnly then
        CheckM.fail "E3005" sp s!"state read `{ent}[..., ...].{fld}` is forbidden inside pure `step`"
      else match env.findEntity ent with
      | none => CheckM.fail "E3002" sp s!"unknown entity `{ent}`"
      | some ei =>
          match env.findProdDom ei.dom with
          | none => CheckM.fail "E3004" sp s!"entity `{ent}` domain `{ei.dom}` is not a product domain `A * B`"
          | some (d1, d2) =>
              match ei.fields.find? (fun p => p.1 == fld) with
              | none => CheckM.fail "E3003" sp s!"entity `{ent}` has no field `.{fld}`"
              | some (_, fty) => do
                  let t1 ← inferExpr env ctx i1
                  requireScalar ctx t1
                  let t2 ← inferExpr env ctx i2
                  requireScalar ctx t2
                  checkIndexArg env d1 t1 i1.span
                  checkIndexArg env d2 t2 i2.span
                  if !blanketReadOk ctx.curScope ei.blanket t1 then
                    CheckM.fail "E3005" sp s!"blanket isolation violation: cannot read `{ent}[..., ...].{fld}` in `{repr ctx.curScope}`"
                  else do
                    let c1 ← checkClockCompat ei.clk t1.clk sp
                    let c2 ← checkClockCompat c1 t2.clk sp
                    let _ ← checkClockCompat ctx.curClk c2 sp
                    .ok (.entityField2 sp fty c2 ctx.curScope ent d1 d2 t1 t2 fld)
  | .sliceAll sp ent fld =>
      if ctx.pureOnly then
        CheckM.fail "E3005" sp s!"state slice `{ent}[*].{fld}` is forbidden inside pure `step`"
      else match env.findEntity ent with
      | none => CheckM.fail "E3002" sp s!"unknown entity `{ent}` in slice `{ent}[*].{fld}`"
      | some ei =>
          match ei.fields.find? (fun p => p.1 == fld) with
          | none => CheckM.fail "E3003" sp s!"entity `{ent}` has no field `.{fld}`"
          | some (_, fty) =>
              match ctx.curScope with
              | .agent _ => CheckM.fail "E3005" sp s!"blanket isolation violation: whole-entity slice `{ent}[*].{fld}` forbidden inside `blanket`"
              | .world => do
                  let _ ← checkClockCompat ctx.curClk ei.clk sp
                  .ok (.sliceAll sp fty ei.clk ctx.curScope ent ei.dom fld)
  | .letE sp x v b => do
      let tv ← inferExpr env ctx v
      let ctx' ← bindLocalChecked ctx sp x tv.ty tv.clk (isStateBackedTypedExpr ctx tv) (exprStateDeps ctx tv) false (typedExprIsCollection ctx tv)
      let tb ← inferExpr env ctx' b
      let c ← checkClockCompat tv.clk tb.clk sp
      let _ ← checkClockCompat ctx.curClk c sp
      .ok (.letE sp tb.ty c ctx.curScope x tv tb)
  | .ifE sp cond thn els => do
      let tc ← checkExpr env ctx .bool cond
      requireScalar ctx tc
      let (tt, te) ← inferLitPair env ctx thn els
      requireScalar ctx tt
      requireScalar ctx te
      let c1 ← checkClockCompat tc.clk tt.clk sp
      let c2 ← checkClockCompat c1 te.clk sp
      let _ ← checkClockCompat ctx.curClk c2 sp
      .ok (.ifE sp tt.ty c2 ctx.curScope tc tt te)
  | .matchE sp scrut arms =>
      match arms with
      | [] => CheckM.fail "E3007" sp "empty `match` expression is not exhaustive"
      | a0 :: arest => do
          let ts ← inferExpr env ctx scrut
          requireScalar ctx ts
          let sDeps := exprStateDeps ctx ts
          let (tarms, resTy, armsClk) ← inferMatchArms env ctx ts.ty ts.clk sDeps sp (a0 :: arest)
          if !patsExhaustive env ts.ty (tarms.map Prod.fst) then
            CheckM.fail "E3007" sp s!"non-exhaustive `match` on type `{repr ts.ty}`"
          else do
            let c ← checkClockCompat ts.clk armsClk sp
            let _ ← checkClockCompat ctx.curClk c sp
            .ok (.matchE sp resTy c ctx.curScope ts tarms)
  | .repeatE sp k acc init body =>
      if k == 0 then
        CheckM.fail "E3011" sp "`repeat` requires `max >= 1`"
      else do
        let ti ← inferExpr env ctx init
        requireScalar ctx ti
        let ctx' ← bindLocalChecked ctx sp acc ti.ty ti.clk false (exprStateDeps ctx ti) false false
        let tb ← checkExpr env ctx' ti.ty body
        requireScalar ctx' tb
        let c ← checkClockCompat ti.clk tb.clk sp
        let _ ← checkClockCompat ctx.curClk c sp
        .ok (.repeatE sp ti.ty c ctx.curScope k acc ti tb)
  | .foldE sp v dom acc init body =>
      if !env.hasDom dom then
        CheckM.fail "E3002" sp s!"unknown index domain `{dom}` in `fold`"
      else do
        let ti ← inferExpr env ctx init
        requireScalar ctx ti
        let ctx1 ← bindLocalChecked ctx sp v (.idx dom) .always false [] false false
        let ctx' ← bindLocalChecked ctx1 sp acc ti.ty ti.clk false (exprStateDeps ctx ti) false false
        let tb ← checkExpr env ctx' ti.ty body
        requireScalar ctx' tb
        let c ← checkClockCompat ti.clk tb.clk sp
        let _ ← checkClockCompat ctx.curClk c sp
        .ok (.foldE sp ti.ty c ctx.curScope v dom acc ti tb)
  | .forExpr sp v dom body =>
      if !env.hasDom dom then
        CheckM.fail "E3002" sp s!"unknown index domain `{dom}` in `for` comprehension"
      else do
        let ctx' ← bindLocalChecked ctx sp v (.idx dom) .always false [] false false
        let tb ← inferExpr env ctx' body
        requireScalar ctx' tb
        let _ ← checkClockCompat ctx.curClk tb.clk sp
        .ok (.forExpr sp tb.ty tb.clk ctx.curScope v dom tb)
  | .soacMap sp v dom body =>
      if !env.hasDom dom then
        CheckM.fail "E3002" sp s!"unknown index domain `{dom}` in `map`"
      else do
        let ctx' ← bindLocalChecked ctx sp v (.idx dom) .always false [] false false
        let tb ← inferExpr env ctx' body
        requireScalar ctx' tb
        let _ ← checkClockCompat ctx.curClk tb.clk sp
        .ok (.soacMap sp tb.ty tb.clk ctx.curScope v dom tb)
  | .soacReduce sp op init src =>
      if op == .sub then
        CheckM.fail "E3010" sp "non-associative operator `-` is forbidden in `reduce`"
      else do
        let ts ← inferExpr env ctx src
        requireCollection ctx ts "reduce"
        if !soacOpValidForTy op ts.ty then
          CheckM.fail "E3001" sp s!"SOAC operator `{repr op}` is invalid for element type `{repr ts.ty}`"
        else do
          let ti ← checkExpr env ctx ts.ty init
          requireScalar ctx ti
          let c ← checkClockCompat ti.clk ts.clk sp
          let _ ← checkClockCompat ctx.curClk c sp
          .ok (.soacReduce sp ts.ty c ctx.curScope op ti ts)
  | .soacScan sp op init src =>
      if op == .sub then
        CheckM.fail "E3010" sp "non-associative operator `-` is forbidden in `scan`"
      else do
        let ts ← inferExpr env ctx src
        requireCollection ctx ts "scan"
        if !soacOpValidForTy op ts.ty then
          CheckM.fail "E3001" sp s!"SOAC operator `{repr op}` is invalid for element type `{repr ts.ty}`"
        else do
          let ti ← checkExpr env ctx ts.ty init
          requireScalar ctx ti
          let c ← checkClockCompat ti.clk ts.clk sp
          let _ ← checkClockCompat ctx.curClk c sp
          .ok (.soacScan sp ts.ty c ctx.curScope op ti ts)
  | .soacScatter sp op dst idx src =>
      if ctx.pureOnly || !ctx.allowMutate then
        CheckM.fail "E3005" sp "`scatter` state mutation is only allowed inside `dynamics`"
      else if op == .sub then
        CheckM.fail "E3010" sp "non-associative operator `-` is forbidden in `scatter`"
      else match env.findField dst with
      | none => CheckM.fail "E3002" sp s!"unknown scatter destination field `{dst}`"
      | some fi =>
          if (env.findProdDom fi.dom).isSome then
            CheckM.fail "E3004" sp s!"`scatter` destination `{dst}` has product domain `{fi.dom}`; 1D scatter is invalid"
          else if !soacOpValidForTy op fi.ty then
            CheckM.fail "E3001" sp s!"SOAC operator `{repr op}` is invalid for field type `{repr fi.ty}`"
          else if ctx.rewind == .landauer && op != .add && op != .xor then
            CheckM.fail "E3008" sp s!"non-bijective `scatter` operator `{repr op}` is forbidden in `rewind: landauer`"
          else do
            let ti ← inferExpr env ctx idx
            requireScalar ctx ti
            checkIndexArg env fi.dom ti idx.span
            if !blanketWriteOkExpr ctx.curScope fi.blanket ti then
              CheckM.fail "E3005" sp s!"blanket isolation violation: cannot `scatter` into field `{dst}` in `{repr ctx.curScope}`"
            else do
              let ts ← checkExpr env ctx fi.ty src
              requireScalar ctx ts
              if ctx.rewind == .landauer &&
                 (typedExprMentionsTarget (.fieldT dst "") ti || typedExprMentionsTarget (.fieldT dst "") ts ||
                  (exprStateDeps ctx ti).contains (.fieldDep dst) || (exprStateDeps ctx ts).contains (.fieldDep dst)) then
                CheckM.fail "E3008" sp s!"non-bijective `scatter` in `rewind: landauer`: destination `{dst}` appears in index or value"
              else do
                let c1 ← checkClockCompat ti.clk ts.clk sp
                let c2 ← checkClockCompat c1 fi.clk sp
                let _ ← checkClockCompat ctx.curClk fi.clk sp
                let _ ← checkClockCompat ctx.curClk c2 sp
                .ok (.soacScatter sp fi.ty c2 ctx.curScope op dst ti ts)
  | .call sp fn args => inferCallExpr env ctx sp fn args
termination_by sizeOf e * 4 + 2

def inferLitPair (env : ElabEnv) (ctx : LocalCtx) (a b : DeclExpr) : CheckM (TypedExpr × TypedExpr) :=
  match a with
  | .lit spa na =>
      match b with
      | .lit spb nb =>
          .ok (.lit spa .i32 .always ctx.curScope na, .lit spb .i32 .always ctx.curScope nb)
      | b' => do
          let tb ← inferExpr env ctx b'
          let ta ← checkExpr env ctx tb.ty (.lit spa na)
          .ok (ta, tb)
  | a' => do
      let ta ← inferExpr env ctx a'
      let tb ← checkExpr env ctx ta.ty b
      .ok (ta, tb)
termination_by (sizeOf a + sizeOf b) * 4 + 4

def checkArgList (env : ElabEnv) (ctx : LocalCtx) (sp : Span) (fn : String)
    (tys : List DeclTy) (es : List DeclExpr) : CheckM (List TypedExpr × ClockId) :=
  match tys, es with
  | [], [] => .ok ([], .always)
  | ty :: tys, e :: es => do
      let te ← checkExpr env ctx ty e
      requireScalar ctx te
      let (rest, crest) ← checkArgList env ctx sp fn tys es
      let c ← checkClockCompat te.clk crest sp
      .ok (te :: rest, c)
  | _, _ => CheckM.fail "E3001" sp s!"argument count mismatch in call to `{fn}`"
termination_by sizeOf es * 4

def inferCallExpr (env : ElabEnv) (ctx : LocalCtx) (sp : Span) (fn : String)
    (args : List DeclExpr) : CheckM TypedExpr :=
  -- 1. Monomorphic intrinsic or user-defined step.
  match env.signature fn with
  | some (paramTys, retTy) => do
      let (targs, c) ← checkArgList env ctx sp fn paramTys args
      let _ ← checkClockCompat ctx.curClk c sp
      if validProjection fn targs && (ctx.snapshot || !env.snapshotSteps.contains fn) then
        .ok (.call sp retTy c ctx.curScope fn targs)
      else if env.snapshotSteps.contains fn then
        CheckM.fail "E3005" sp "Only an observer snapshot may call a snapshot function"
      else CheckM.fail "E3004" sp (if fn == "topk8" then "`topk8` expects a literal count in 1..8"
        else s!"`{fn}` expects a literal lane in 0..{if fn == "lane24" then 23 else 7}")
  | none =>
      -- 2. User-defined `shape` (pure SDF)
      match env.findShape fn with
      | some (paramTy, retTy) =>
          match args with
          | [a0] => do
              let ta ← checkExpr env ctx paramTy a0
              requireScalar ctx ta
              let _ ← checkClockCompat ctx.curClk ta.clk sp
              .ok (.call sp retTy ta.clk ctx.curScope fn [ta])
          | _ => CheckM.fail "E3001" sp s!"shape `{fn}` expects 1 argument, got {args.length}"
      | none =>
          -- 3. Enum variant constructor
          match env.findVariant fn with
          | some (enumNm, some payloadTy) =>
              match args with
              | [a0] => do
                  let ta ← checkExpr env ctx payloadTy a0
                  requireScalar ctx ta
                  let _ ← checkClockCompat ctx.curClk ta.clk sp
                  .ok (.call sp (.named enumNm) ta.clk ctx.curScope fn [ta])
              | _ => CheckM.fail "E3001" sp s!"enum variant `{fn}` expects 1 payload argument"
          | some (enumNm, none) =>
              match args with
              | [] => .ok (.call sp (.named enumNm) .always ctx.curScope fn [])
              | _ => CheckM.fail "E3001" sp s!"nullary enum variant `{fn}` takes no arguments"
          | none =>
              -- 4. Built-in functions
              inferBuiltinCall env ctx sp fn args
termination_by sizeOf args * 4 + 1

def inferBuiltinCall (env : ElabEnv) (ctx : LocalCtx) (sp : Span) (fn : String)
    (args : List DeclExpr) : CheckM TypedExpr :=
  match fn, args with
  | "sheaf_h1", [sliceE, .var domSp edgeNm] =>
      if ctx.pureOnly then
        CheckM.fail "E3005" sp "`sheaf_h1` is forbidden inside pure `step`"
      else if ctx.curScope != .world then
        CheckM.fail "E3005" sp "blanket isolation violation: `sheaf_h1` is forbidden inside `blanket`"
      else if (env.findEdgeDom edgeNm).isNone && !env.hasDom edgeNm then
        CheckM.fail "E3002" domSp s!"unknown edge domain `{edgeNm}` in `sheaf_h1`"
      else do
        let ts ← inferExpr env ctx sliceE
        requireCollection ctx ts "sheaf_h1"
        let _ ← checkClockCompat ctx.curClk ts.clk sp
        let tDom : TypedExpr := .var domSp (.idx edgeNm) .always ctx.curScope edgeNm
        .ok (.call sp .i32 ts.clk ctx.curScope fn [ts, tDom])
  | "abs", [a] | "isqrt", [a] => do
      let ta ← inferExpr env ctx a
      requireScalar ctx ta
      if ta.ty.isNumeric then do
        let _ ← checkClockCompat ctx.curClk ta.clk sp
        .ok (.call sp ta.ty ta.clk ctx.curScope fn [ta])
      else CheckM.fail "E3001" sp s!"`{fn}` requires a numeric argument, got `{repr ta.ty}`"
  | "min", [a, b] | "max", [a, b] => do
      let ta ← inferExpr env ctx a
      requireScalar ctx ta
      if !ta.ty.isNumeric then
        CheckM.fail "E3001" sp s!"`{fn}` requires numeric arguments, got `{repr ta.ty}`"
      else do
        let tb ← checkExpr env ctx ta.ty b
        requireScalar ctx tb
        let c ← checkClockCompat ta.clk tb.clk sp
        let _ ← checkClockCompat ctx.curClk c sp
        .ok (.call sp ta.ty c ctx.curScope fn [ta, tb])
  | "clamp", [x, lo, hi] => do
      let tx ← inferExpr env ctx x
      requireScalar ctx tx
      if !tx.ty.isNumeric then
        CheckM.fail "E3001" sp s!"`clamp` requires numeric arguments, got `{repr tx.ty}`"
      else do
        let tlo ← checkExpr env ctx tx.ty lo
        requireScalar ctx tlo
        let thi ← checkExpr env ctx tx.ty hi
        requireScalar ctx thi
        let c1 ← checkClockCompat tx.clk tlo.clk sp
        let c2 ← checkClockCompat c1 thi.clk sp
        let _ ← checkClockCompat ctx.curClk c2 sp
        .ok (.call sp tx.ty c2 ctx.curScope fn [tx, tlo, thi])
  | "xor_bind", [a, b] => do
      let ta ← checkExpr env ctx .hv4k a
      requireScalar ctx ta
      let tb ← checkExpr env ctx .hv4k b
      requireScalar ctx tb
      let c ← checkClockCompat ta.clk tb.clk sp
      let _ ← checkClockCompat ctx.curClk c sp
      .ok (.call sp .hv4k c ctx.curScope fn [ta, tb])
  | "permute", [a, k] => do
      let ta ← checkExpr env ctx .hv4k a
      requireScalar ctx ta
      let tk ← inferExpr env ctx k
      requireScalar ctx tk
      if !tk.ty.isNumeric then
        CheckM.fail "E3001" sp "`permute` shift amount must be numeric"
      else do
        let c ← checkClockCompat ta.clk tk.clk sp
        let _ ← checkClockCompat ctx.curClk c sp
        .ok (.call sp .hv4k c ctx.curScope fn [ta, tk])
  | "bundle_maj", [a, b, c] => do
      let ta ← checkExpr env ctx .hv4k a
      requireScalar ctx ta
      let tb ← checkExpr env ctx .hv4k b
      requireScalar ctx tb
      let tc ← checkExpr env ctx .hv4k c
      requireScalar ctx tc
      let c1 ← checkClockCompat ta.clk tb.clk sp
      let c2 ← checkClockCompat c1 tc.clk sp
      let _ ← checkClockCompat ctx.curClk c2 sp
      .ok (.call sp .hv4k c2 ctx.curScope fn [ta, tb, tc])
  | "popcnt", [a] => do
      let ta ← inferExpr env ctx a
      requireScalar ctx ta
      if ta.ty == .hv4k || ta.ty.isBitwiseInt then do
        let _ ← checkClockCompat ctx.curClk ta.clk sp
        .ok (.call sp .u32 ta.clk ctx.curScope fn [ta])
      else CheckM.fail "E3001" sp s!"`popcnt` requires `hv4k` or integer, got `{repr ta.ty}`"
  | "hamming", [a, b] => do
      let ta ← checkExpr env ctx .hv4k a
      requireScalar ctx ta
      let tb ← checkExpr env ctx .hv4k b
      requireScalar ctx tb
      let c ← checkClockCompat ta.clk tb.clk sp
      let _ ← checkClockCompat ctx.curClk c sp
      .ok (.call sp .u32 c ctx.curScope fn [ta, tb])
  | "to_fix16", [a] => do
      let ta ← inferExpr env ctx a
      requireScalar ctx ta
      if ta.ty.isNumeric || (match ta.ty with | .idx _ => true | _ => false) then do
        let _ ← checkClockCompat ctx.curClk ta.clk sp
        .ok (.call sp .fix16 ta.clk ctx.curScope fn [ta])
      else CheckM.fail "E3001" sp s!"`to_fix16` requires numeric or `idx` argument, got `{repr ta.ty}`"
  | "to_i32", [a] => do
      let ta ← inferExpr env ctx a
      requireScalar ctx ta
      if ta.ty.isNumeric || (match ta.ty with | .idx _ => true | _ => false) then do
        let _ ← checkClockCompat ctx.curClk ta.clk sp
        .ok (.call sp .i32 ta.clk ctx.curScope fn [ta])
      else CheckM.fail "E3001" sp s!"`to_i32` requires numeric or `idx` argument, got `{repr ta.ty}`"
  | "to_u32", [a] => do
      let ta ← inferExpr env ctx a
      requireScalar ctx ta
      if ta.ty.isNumeric || (match ta.ty with | .idx _ => true | _ => false) then do
        let _ ← checkClockCompat ctx.curClk ta.clk sp
        .ok (.call sp .u32 ta.clk ctx.curScope fn [ta])
      else CheckM.fail "E3001" sp s!"`to_u32` requires numeric or `idx` argument, got `{repr ta.ty}`"
  | "ht_get", [.var tSp tNm, keyE] =>
      if ctx.pureOnly then
        CheckM.fail "E3005" sp s!"`ht_get({tNm}, ...)` is forbidden inside pure `step`"
      else match env.findHTable tNm with
      | none => CheckM.fail "E3002" tSp s!"unknown htable `{tNm}`"
      | some ht => do
          let tk ← checkExpr env ctx ht.keyTy keyE
          requireScalar ctx tk
          if !blanketHTableReadOk ctx.curScope ht.blanket tk then
            CheckM.fail "E3005" sp s!"blanket isolation violation: cannot `ht_get` table `{tNm}` with non-agent key in `{repr ctx.curScope}`"
          else do
            let c ← checkClockCompat ht.clk tk.clk sp
            let _ ← checkClockCompat ctx.curClk ht.clk sp
            let _ ← checkClockCompat ctx.curClk c sp
            let tTbl : TypedExpr := .var tSp (.named tNm) .always ctx.curScope tNm
            .ok (.call sp ht.valTy c ctx.curScope fn [tTbl, tk])
  | "ht_put", [.var tSp tNm, keyE, valE] =>
      if ctx.pureOnly || !ctx.allowMutate then
        CheckM.fail "E3005" sp s!"`ht_put({tNm}, ...)` mutation is only allowed inside `dynamics`"
      else if ctx.rewind == .landauer then
        CheckM.fail "E3008" sp s!"`ht_put({tNm}, ...)` is irreversible and forbidden in `rewind: landauer`"
      else match env.findHTable tNm with
      | none => CheckM.fail "E3002" tSp s!"unknown htable `{tNm}`"
      | some ht => do
          let tk ← checkExpr env ctx ht.keyTy keyE
          requireScalar ctx tk
          if !blanketHTableWriteOk ctx.curScope ht.blanket tk then
            CheckM.fail "E3005" sp s!"blanket isolation violation: cannot `ht_put` table `{tNm}` with non-agent key in `{repr ctx.curScope}`"
          else do
            let tv ← checkExpr env ctx ht.valTy valE
            requireScalar ctx tv
            let c1 ← checkClockCompat tk.clk tv.clk sp
            let c2 ← checkClockCompat c1 ht.clk sp
            let _ ← checkClockCompat ctx.curClk ht.clk sp
            let _ ← checkClockCompat ctx.curClk c2 sp
            let tTbl : TypedExpr := .var tSp (.named tNm) .always ctx.curScope tNm
            .ok (.call sp .bool c2 ctx.curScope fn [tTbl, tk, tv])
  | "sdf_raymarch", [.var sSp sNm, origE, dirE, stepsE] =>
      match env.findShape sNm with
      | none => CheckM.fail "E3002" sSp s!"unknown shape `{sNm}` in `sdf_raymarch`"
      | some (pTy, rTy) => do
          let to ← checkExpr env ctx pTy origE
          requireScalar ctx to
          let td ← checkExpr env ctx pTy dirE
          requireScalar ctx td
          let ts ← inferExpr env ctx stepsE
          requireScalar ctx ts
          if !ts.ty.isNumeric then
            CheckM.fail "E3001" stepsE.span "`sdf_raymarch` max steps must be numeric"
          else do
            let c1 ← checkClockCompat to.clk td.clk sp
            let c2 ← checkClockCompat c1 ts.clk sp
            let _ ← checkClockCompat ctx.curClk c2 sp
            let tShp : TypedExpr := .var sSp (.named sNm) .always ctx.curScope sNm
            .ok (.call sp rTy c2 ctx.curScope fn [tShp, to, td, ts])
  | "sdf_luma8", [.var sSp sNm, origE, lensE, blockE] =>
      if ctx.pureOnly = false ∧ ctx.curScope = .world ∧
          env.findShape sNm = some (.vec3 .fix16, .fix16) then do
        let to ← checkExpr env ctx (.vec3 .fix16) origE
        requireScalar ctx to
        let tl ← checkExpr env ctx (.vec3 .fix16) lensE
        requireScalar ctx tl
        let tb ← checkExpr env ctx .i32 blockE
        requireScalar ctx tb
        let c1 ← checkClockCompat to.clk tl.clk sp
        let c2 ← checkClockCompat c1 tb.clk sp
        let _ ← checkClockCompat ctx.curClk c2 sp
        let tShp : TypedExpr := .var sSp (.named sNm) .always ctx.curScope sNm
        .ok (.call sp (.fiber8 .i16) c2 ctx.curScope fn [tShp, to, tl, tb])
      else CheckM.fail "E3005" sp "`sdf_luma8` requires a fix16 shape in world dynamics outside blanket"
  | "index_at", [sample,position] => do
      let anchor ← inferExpr env ctx sample
      requireScalar ctx anchor
      match anchor.ty with
      | .idx dom => do
        let card := (env.domCard? dom).getD 0
        if (env.findPool dom).isNone ∧ 0 < card ∧ card ≤ 2147483648 then do
          let pos ← checkExpr env ctx .i32 position
          requireScalar ctx pos
          let clk ← checkClockCompat anchor.clk pos.clk sp
          let _ ← checkClockCompat ctx.curClk clk sp
          let hi := TypedExpr.lit sp .i32 .always ctx.curScope (card-1)
          .ok (.call sp (.idx dom) clk ctx.curScope "$index_at" [anchor,pos,hi])
        else CheckM.fail "E3004" sp "index_at needs a dense domain of at most 2^31 positions"
      | _ => CheckM.fail "E3004" sample.span "index_at needs an idx<Domain> as its first argument"
  -- Lift an explicitly held comprehension to the consumer's index.
  -- Both expressions are elaborated by the existing clock and scope rules.
  | "held_at", [source,position] => do
      let bank ← inferExpr env ctx source
      match bank with
      | .forExpr _ t _ _ _ dom (.unop _ _ _ _ .hold _) => do
        let card := (env.domCard? dom).getD 0
        if (env.findPool dom).isNone ∧ 0 < card ∧ card ≤ 2147483648 then do
          let pos ← checkExpr env ctx (.idx dom) position
          requireScalar ctx pos
          let clk ← checkClockCompat bank.clk pos.clk sp
          let _ ← checkClockCompat ctx.curClk clk sp
          .ok (.call sp t clk ctx.curScope "$held_at" [bank,pos])
        else CheckM.fail "E3004" sp "held_at needs a dense non-pool domain"
      | _ => CheckM.fail "E3006" sp "held_at needs an explicit for i: Domain => hold(expression)"
  | _, _ => CheckM.fail "E3002" sp s!"unknown function `{fn}`"
termination_by sizeOf args * 4

def inferMatchArm (env : ElabEnv) (ctx : LocalCtx) (scrutTy : DeclTy) (scrutClk : ClockId)
    (scrutDeps : List StateDep) (sp : Span) (expectedTy : Option DeclTy) (arm : DeclPat × DeclExpr) :
    CheckM ((DeclPat × TypedExpr) × DeclTy × ClockId) := do
  let (pat, body) := arm
  let ctx' ← bindMatchPat env ctx scrutTy scrutClk scrutDeps sp pat
  let tbody ← match expectedTy with
    | none => inferExpr env ctx' body
    | some ty => checkExpr env ctx' ty body
  requireScalar ctx' tbody
  .ok ((pat, tbody), tbody.ty, tbody.clk)
termination_by sizeOf arm * 4

def inferMatchArms (env : ElabEnv) (ctx : LocalCtx) (scrutTy : DeclTy) (scrutClk : ClockId)
    (scrutDeps : List StateDep) (sp : Span) (arms : List (DeclPat × DeclExpr)) :
    CheckM (List (DeclPat × TypedExpr) × DeclTy × ClockId) :=
  match arms with
  | [] => CheckM.fail "E3007" sp "empty `match`"
  | [arm] => do
      let (ta, ty, c) ← inferMatchArm env ctx scrutTy scrutClk scrutDeps sp none arm
      .ok ([ta], ty, c)
  | arm :: rest => do
      let (ta, ty, c1) ← inferMatchArm env ctx scrutTy scrutClk scrutDeps sp none arm
      let (more, c2) ← checkMatchArmsRest env ctx scrutTy scrutClk scrutDeps sp ty rest
      let c ← checkClockCompat c1 c2 sp
      .ok (ta :: more, ty, c)
termination_by sizeOf arms * 4 + 1

def checkMatchArmsRest (env : ElabEnv) (ctx : LocalCtx) (scrutTy : DeclTy) (scrutClk : ClockId)
    (scrutDeps : List StateDep) (sp : Span) (expectedTy : DeclTy) (arms : List (DeclPat × DeclExpr)) :
    CheckM (List (DeclPat × TypedExpr) × ClockId) :=
  match arms with
  | [] => .ok ([], .always)
  | arm :: rest => do
      let (ta, _, c1) ← inferMatchArm env ctx scrutTy scrutClk scrutDeps sp (some expectedTy) arm
      let (more, c2) ← checkMatchArmsRest env ctx scrutTy scrutClk scrutDeps sp expectedTy rest
      let c ← checkClockCompat c1 c2 sp
      .ok (ta :: more, c)
termination_by sizeOf arms * 4 + 1
end

/-! ## 7. Dynamics Statement Elaboration (`elabDynStmt`) -/

/-- Resolve and validate a `ShearTarget`: checks existence, index domains, target clock (`E3006`),
    and blanket write isolation (`E3005`). -/
def checkShearTarget (env : ElabEnv) (ctx : LocalCtx) (sp : Span) :
    ShearTarget → CheckM DeclTy
  | .varT v =>
      match ctx.findLocal v with
      | some lv =>
          if lv.isLoopVar then
            CheckM.fail "E3008" sp s!"cannot `shear` loop index variable `{v}`"
          else if lv.isCollection then
            CheckM.fail "E3001" sp s!"cannot `shear` collection variable `{v}`"
          else if lv.bindDepth != ctx.loopDepth || lv.boundInBlanket != ctx.blanketBound then
            CheckM.fail "E3005" sp s!"isolation violation: cannot `shear` outer local variable `{v}` from inner loop/blanket scope"
          else do
            let _ ← checkClockCompat ctx.curClk lv.clk sp
            .ok lv.ty
      | none => CheckM.fail "E3002" sp s!"unknown shear target variable `{v}`"
  | .fieldT f i =>
      match env.findField f with
      | none => CheckM.fail "E3002" sp s!"unknown field `{f}` in write"
      | some fi =>
          if (env.findProdDom fi.dom).isSome then
            CheckM.fail "E3004" sp s!"field `{f}` has product domain `{fi.dom}`; use 2D target `{f}[i, j]`"
          else match ctx.findLocal i with
          | none => CheckM.fail "E3002" sp s!"unknown index variable `{i}` in write to `{f}[{i}]`"
          | some lv =>
              if lv.ty != .idx fi.dom then
                CheckM.fail "E3004" sp s!"index variable `{i}` has type `{repr lv.ty}`, expected `idx<{fi.dom}>`"
              else if !blanketWriteOk ctx.curScope fi.blanket i then
                CheckM.fail "E3005" sp s!"blanket isolation violation: cannot write field `{f}[{i}]` in `{repr ctx.curScope}`"
              else do
                let _ ← checkClockCompat ctx.curClk fi.clk sp
                .ok fi.ty
  | .field2T f i j =>
      match env.findField f with
      | none => CheckM.fail "E3002" sp s!"unknown field `{f}` in write"
      | some fi =>
          match env.findProdDom fi.dom with
          | none => CheckM.fail "E3004" sp s!"field `{f}` domain `{fi.dom}` is not a product domain `A * B`"
          | some (d1, d2) =>
              match ctx.findLocal i, ctx.findLocal j with
              | none, _ => CheckM.fail "E3002" sp s!"unknown index variable `{i}`"
              | _, none => CheckM.fail "E3002" sp s!"unknown index variable `{j}`"
              | some li, some lj =>
                  if li.ty != .idx d1 then
                    CheckM.fail "E3004" sp s!"first index `{i}` has type `{repr li.ty}`, expected `idx<{d1}>`"
                  else if lj.ty != .idx d2 then
                    CheckM.fail "E3004" sp s!"second index `{j}` has type `{repr lj.ty}`, expected `idx<{d2}>`"
                  else if !blanketWriteOk ctx.curScope fi.blanket i then
                    CheckM.fail "E3005" sp s!"blanket isolation violation: cannot write `{f}[{i}, {j}]` in `{repr ctx.curScope}`"
                  else do
                    let _ ← checkClockCompat ctx.curClk fi.clk sp
                    .ok fi.ty
  | .entityT e i fld =>
      match env.findEntity e with
      | none => CheckM.fail "E3002" sp s!"unknown entity `{e}` in `shear`"
      | some ei =>
          if (env.findProdDom ei.dom).isSome then
            CheckM.fail "E3004" sp s!"entity `{e}` has product domain `{ei.dom}`; use 2D target `{e}[i, j].{fld}`"
          else match ei.fields.find? (fun p => p.1 == fld) with
          | none => CheckM.fail "E3003" sp s!"entity `{e}` has no field `.{fld}`"
          | some (_, fty) =>
              match ctx.findLocal i with
              | none => CheckM.fail "E3002" sp s!"unknown index variable `{i}`"
              | some li =>
                  if li.ty != .idx ei.dom then
                    CheckM.fail "E3004" sp s!"index variable `{i}` has type `{repr li.ty}`, expected `idx<{ei.dom}>`"
                  else if !blanketWriteOk ctx.curScope ei.blanket i then
                    CheckM.fail "E3005" sp s!"blanket isolation violation: cannot write `{e}[{i}].{fld}` in `{repr ctx.curScope}`"
                  else do
                    let _ ← checkClockCompat ctx.curClk ei.clk sp
                    .ok fty
  | .entity2T e i j fld =>
      match env.findEntity e with
      | none => CheckM.fail "E3002" sp s!"unknown entity `{e}` in `shear`"
      | some ei =>
          match env.findProdDom ei.dom with
          | none => CheckM.fail "E3004" sp s!"entity `{e}` domain `{ei.dom}` is not a product domain"
          | some (d1, d2) =>
              match ei.fields.find? (fun p => p.1 == fld) with
              | none => CheckM.fail "E3003" sp s!"entity `{e}` has no field `.{fld}`"
              | some (_, fty) =>
                  match ctx.findLocal i, ctx.findLocal j with
                  | none, _ => CheckM.fail "E3002" sp s!"unknown index variable `{i}`"
                  | _, none => CheckM.fail "E3002" sp s!"unknown index variable `{j}`"
                  | some li, some lj =>
                      if li.ty != .idx d1 then
                        CheckM.fail "E3004" sp s!"first index `{i}` has type `{repr li.ty}`, expected `idx<{d1}>`"
                      else if lj.ty != .idx d2 then
                        CheckM.fail "E3004" sp s!"second index `{j}` has type `{repr lj.ty}`, expected `idx<{d2}>`"
                      else if !blanketWriteOk ctx.curScope ei.blanket i then
                        CheckM.fail "E3005" sp s!"blanket isolation violation: cannot write `{e}[{i}, {j}].{fld}` in `{repr ctx.curScope}`"
                      else do
                        let _ ← checkClockCompat ctx.curClk ei.clk sp
                        .ok fty

/-- Deterministic context transition after executing a `TypedDynStmt` (used by both `elabDynStmt` and `StmtListSound`). -/
def nextCtxAfterStmt (ctx : LocalCtx) : TypedDynStmt → LocalCtx
  | .letS _ _ _ x v =>
      ctx.pushLocal x v.ty v.clk (isStateBackedTypedExpr ctx v) (exprStateDeps ctx v) (typedExprIsCollection ctx v) false
  | .shear _ _ _ (.varT v) _ _ rhs =>
      ctx.onShearVar v rhs.clk (exprStateDeps ctx rhs)
  | .popChan _ c _ b _ valTy =>
      ctx.pushLocal b valTy c false [] false false
  | _ => ctx

mutual
def elabDynStmt (env : ElabEnv) (ctx : LocalCtx) : DynStmt → CheckM (TypedDynStmt × LocalCtx)
  | .letS sp x e => do
      let te ← inferExpr env ctx e
      let _ ← checkClockCompat ctx.curClk te.clk sp
      let ctx' ← bindLocalChecked ctx sp x te.ty te.clk (isStateBackedTypedExpr ctx te) (exprStateDeps ctx te) false (typedExprIsCollection ctx te)
      .ok (.letS sp ctx.curClk ctx.curScope x te, ctx')
  | .store sp f i rhs => do
      if ctx.rewind == .landauer then
        CheckM.fail "E3008" sp "`store` overwrites its destination and requires `rewind: none`"
      else do
        let ty ← checkShearTarget env ctx sp (.fieldT f i)
        let value ← checkExpr env ctx ty rhs
        requireScalar ctx value
        let _ ← checkClockCompat ctx.curClk value.clk sp
        .ok (.store sp ctx.curClk ctx.curScope f i ty value, ctx)
  | .shear sp tgt op rhs => do
      let tgtTy ← checkShearTarget env ctx sp tgt
      if !shearOpValidForTy op tgtTy then
        CheckM.fail "E3008" sp s!"shear operator `{repr op}` is not valid for target type `{repr tgtTy}`"
      else do
        let trhs ← checkExpr env ctx tgtTy rhs
        requireScalar ctx trhs
        let _ ← checkClockCompat ctx.curClk trhs.clk sp
        if typedExprMentionsTarget tgt trhs || (exprStateDeps ctx trhs).contains (shearTargetDep tgt) then
          CheckM.fail "E3008" sp s!"non-bijective `shear`: target `{repr tgt}` (or an alias of it) appears on RHS"
        else
          let st := TypedDynStmt.shear sp ctx.curClk ctx.curScope tgt tgtTy op trhs
          .ok (st, nextCtxAfterStmt ctx st)
  | .flux sp fn u v q =>
      match env.findField fn with
      | none => CheckM.fail "E3002" sp s!"unknown field `{fn}` in `flux`"
      | some fi =>
          if !fi.ty.isNumeric then
            CheckM.fail "E3009" sp s!"`flux` field `{fn}` must have a numeric type, got `{repr fi.ty}`"
          else if !ctx.hasEdgePair u v fi.dom then
            CheckM.fail "E3009" sp s!"`flux {fn}[{u} -> {v}]` must occur inside active `for ({u}, {v}) : Edge` over `{fi.dom}`"
          else match ctx.findLocal u, ctx.findLocal v with
          | some lu, some lv =>
              if lu.ty != .idx fi.dom || lv.ty != .idx fi.dom then
                CheckM.fail "E3009" sp s!"`flux {fn}[{u} -> {v}]` endpoint variables must have type `idx<{fi.dom}>`"
              else if !blanketWriteOk ctx.curScope fi.blanket u || !blanketWriteOk ctx.curScope fi.blanket v then
                CheckM.fail "E3005" sp s!"blanket isolation violation: cannot apply `flux` to `{fn}` in `{repr ctx.curScope}`"
              else do
                let _ ← checkClockCompat ctx.curClk fi.clk sp
                let tq ← checkExpr env ctx fi.ty q
                requireScalar ctx tq
                let _ ← checkClockCompat ctx.curClk tq.clk sp
                .ok (.flux sp ctx.curClk ctx.curScope fn u v fi.dom fi.ty tq, ctx)
          | _, _ => CheckM.fail "E3009" sp s!"`flux {fn}[{u} -> {v}]` references unbound endpoint variable"
  | .forEach sp v dom body =>
      if !env.hasDom dom then
        CheckM.fail "E3002" sp s!"unknown index domain `{dom}` in `for {v}: {dom}`"
      else do
        let ctx' ← bindLocalChecked ctx sp v (.idx dom) .always false [] true false
        let tbody ← elabDynStmtList env ctx' body
        .ok (.forEach sp ctx.curClk ctx.curScope v dom tbody, ctx)
  | .forEdge sp u v edgeDom body =>
      if u == v then
        CheckM.fail "E3009" sp s!"`for ({u}, {v})` requires distinct endpoint variable names"
      else match env.findEdgeDom edgeDom with
      | none => CheckM.fail "E3002" sp s!"unknown neighbor edge domain `{edgeDom}` in `for ({u}, {v}): {edgeDom}`"
      | some edi =>
          if edi.radius > ctx.curLocality then
            CheckM.fail "E3011" sp
              s!"edge domain `{edgeDom}` has radius {edi.radius} exceeding dynamics locality bound {ctx.curLocality}"
          else if (match ctx.curScope with | .agent a => u == a || v == a | .world => false) then
            CheckM.fail "E3005" sp s!"blanket isolation violation: `for ({u}, {v})` cannot shadow blanket agent"
          else do
            let ctx' := ctx.pushEdgePair u v edi.baseDom
            let tbody ← elabDynStmtList env ctx' body
            .ok (.forEdge sp ctx.curClk ctx.curScope u v edgeDom edi.baseDom edi.radius tbody, ctx)
  | .spawn sp p init =>
      match ctx.curScope with
      | .agent _ => CheckM.fail "E3005" sp s!"blanket isolation violation: `spawn {p}` forbidden inside `blanket`"
      | .world =>
          match env.findPool p with
          | none => CheckM.fail "E3002" sp s!"unknown pool `{p}` in `spawn`"
          | some _ => do
              let ti ← inferExpr env ctx init
              requireScalar ctx ti
              let _ ← checkClockCompat ctx.curClk ti.clk sp
              .ok (.spawn sp ctx.curClk ctx.curScope p ti, ctx)
  | .retire sp p idx =>
      match ctx.curScope with
      | .agent _ => CheckM.fail "E3005" sp s!"blanket isolation violation: `retire {p}` forbidden inside `blanket`"
      | .world =>
          match env.findPool p with
          | none => CheckM.fail "E3002" sp s!"unknown pool `{p}` in `retire`"
          | some _ =>
              match ctx.findLocal idx with
              | none => CheckM.fail "E3002" sp s!"unknown index variable `{idx}` in `retire {p}({idx})`"
              | some li =>
                  if li.ty != .idx p then
                    CheckM.fail "E3004" sp s!"`retire {p}({idx})` expects `idx<{p}>`, got `{repr li.ty}`"
                  else .ok (.retire sp ctx.curClk ctx.curScope p idx, ctx)
  | .pushChan sp ch val =>
      match ctx.curScope with
      | .agent _ => CheckM.fail "E3005" sp s!"blanket isolation violation: `push {ch}` forbidden inside `blanket`"
      | .world =>
          match env.findChannel ch with
          | none => CheckM.fail "E3002" sp s!"unknown channel `{ch}` in `push`"
          | some ci =>
              if ci.dir != .output then
                CheckM.fail "E3001" sp s!"cannot `push` to `@input` channel `{ch}`"
              else do
                let tv ← checkExpr env ctx ci.ty val
                requireScalar ctx tv
                let _ ← checkClockCompat ctx.curClk tv.clk sp
                .ok (.pushChan sp ctx.curClk ctx.curScope ch tv, ctx)
  | .popChan sp b ch =>
      match ctx.curScope with
      | .agent _ => CheckM.fail "E3005" sp s!"blanket isolation violation: `pop {b} <- {ch}` forbidden inside `blanket`"
      | .world =>
          match env.findChannel ch with
          | none => CheckM.fail "E3002" sp s!"unknown channel `{ch}` in `pop`"
          | some ci =>
              if ci.dir != .input then
                CheckM.fail "E3001" sp s!"cannot `pop` from `@output` channel `{ch}`"
              else do
                let ctx' ← bindLocalChecked ctx sp b ci.ty ctx.curClk false [] false false
                .ok (.popChan sp ctx.curClk ctx.curScope b ch ci.ty, ctx')

def elabDynStmtList (env : ElabEnv) (ctx : LocalCtx) : List DynStmt → CheckM (List TypedDynStmt)
  | [] => .ok []
  | s :: rest => do
      let (ts, ctx') ← elabDynStmt env ctx s
      let more ← elabDynStmtList env ctx' rest
      .ok (ts :: more)
end

/-! ## 8. Top-Level Program Elaborator (`elabDeclProg`) -/

def stepInitCtx (params : List (String × DeclTy)) (snapshot : Bool) : LocalCtx :=
  params.foldl (fun c (pn, pty) => c.pushLocal pn pty .always false [] false false)
    { curClk := .always, curScope := .world, curLocality := 0, pureOnly := !snapshot, snapshot, allowMutate := false }

def elabStepDecl (env : ElabEnv) (d : StepDecl) : CheckM TypedStepDecl := do
  let ctx0 := stepInitCtx d.params d.snapshot
  let tbody ← checkExpr env ctx0 d.retTy d.body
  requireScalar ctx0 tbody
  .ok { name := d.name, snapshot := d.snapshot, params := d.params, retTy := d.retTy, body := tbody, span := d.span }

def elabDynamicsDecl (env : ElabEnv) (d : DynamicsDecl) : CheckM TypedDynamicsDecl := do
  if (env.findClock d.clk).isNone then
    CheckM.fail "E3002" d.span s!"unknown clock `{d.clk}` on dynamics `{d.name}`"
  else do
    let scope := match d.blanket with
      | none => BlanketScope.world
      | some a => BlanketScope.agent a
    let ctx0 : LocalCtx := {
      curClk := .clk d.clk,
      curScope := scope,
      curLocality := d.locality,
      loopDepth := 0,
      rewind := d.rewind,
      blanketBound := false,
      pureOnly := false,
      allowMutate := true }
    let tbody ← elabDynStmtList env ctx0 d.body
    .ok { name := d.name, clk := d.clk, locality := d.locality, rewind := d.rewind,
          scope := scope, body := tbody, span := d.span }

def elabLawDecl (env : ElabEnv) (d : LawDecl) : CheckM TypedLawDecl := do
  let clk ← match d.clk with
    | none => .ok .always
    | some c =>
        if (env.findClock c).isSome then .ok (.clk c)
        else CheckM.fail "E3002" d.span s!"unknown clock `{c}` on law `{d.name}`"
  let ctx0 : LocalCtx := { curClk := clk, curScope := .world, pureOnly := false, allowMutate := false }
  let texpr ← checkExpr env ctx0 .bool d.expr
  requireScalar ctx0 texpr
  .ok { name := d.name, clk := clk, expr := texpr, span := d.span }

def elabProbeDecl (env : ElabEnv) (d : ProbeDecl) : CheckM TypedProbeDecl := do
  let clk ← match d.clk with
    | none => .ok .always
    | some c =>
        if (env.findClock c).isSome then .ok (.clk c)
        else CheckM.fail "E3002" d.span s!"unknown clock `{c}` on probe `{d.name}`"
  let ctx0 : LocalCtx := { curClk := clk, curScope := .world, pureOnly := false, allowMutate := false }
  let texpr ← inferExpr env ctx0 d.expr
  requireScalar ctx0 texpr
  .ok { name := d.name, clk := clk, expr := texpr, span := d.span }

def elabTestDecl (env : ElabEnv) (d : TestDecl) : CheckM TypedTestDecl := do
  if d.seeds == 0 || d.ticks == 0 then
    CheckM.fail "E3011" d.span s!"test `{d.name}` requires strictly positive `seeds` and `ticks`"
  else do
    let ctx0 : LocalCtx := { curClk := .always, curScope := .world, pureOnly := false, allowMutate := false, allowLaws := true }
    let tasserts ← d.assertions.mapM (fun e => do let te ← checkExpr env ctx0 .bool e; requireScalar ctx0 te; .ok te)
    .ok { name := d.name, seeds := d.seeds, ticks := d.ticks, assertions := tasserts, span := d.span }

structure ElabItemsAcc where
  steps : List TypedStepDecl := []
  dynamics : List TypedDynamicsDecl := []
  laws : List TypedLawDecl := []
  probes : List TypedProbeDecl := []
  tests : List TypedTestDecl := []

def elabWorldItems (env : ElabEnv) (acc : ElabItemsAcc) : List WorldItem → CheckM ElabItemsAcc
  | [] => .ok acc
  | it :: rest => do
      let acc' ← match it with
        | .shapeDecl d => do
            elabShapeDecl d
            .ok acc
        | .stepDecl d => do
            let ts ← elabStepDecl env d
            .ok { acc with steps := acc.steps ++ [ts] }
        | .dynamicsDecl d => do
            let td ← elabDynamicsDecl env d
            .ok { acc with dynamics := acc.dynamics ++ [td] }
        | .lawDecl d => do
            let tl ← elabLawDecl env d
            .ok { acc with laws := acc.laws ++ [tl] }
        | .probeDecl d => do
            let tp ← elabProbeDecl env d
            .ok { acc with probes := acc.probes ++ [tp] }
        | .testDecl d => do
            let tt ← elabTestDecl env d
            .ok { acc with tests := acc.tests ++ [tt] }
        | _ => .ok acc
      elabWorldItems env acc' rest

/-- Elaborate a closed (monomorphized) `DeclProg` into a fully checked `TypedDeclProg`. -/
def elabDeclProg (p : DeclProg) : CheckM TypedDeclProg := do
  let env1 ← collectDeclsPass1 p.items
  let writerClks := collectWriterClocks p.items
  let env ← collectDeclsPass2 writerClks env1 p.items
  validateClocksPass env p.items
  checkTypeGraphAcyclic p.items
  checkClockGraphAcyclic p.items
  checkStepGraphAcyclic p.items
  SceneAccess.check p.items
  let acc ← elabWorldItems env {} p.items
  .ok {
    name := p.name, env := env, raw := p,
    steps := acc.steps, dynamics := acc.dynamics, laws := acc.laws,
    probes := acc.probes, tests := acc.tests, span := p.span }

/-! ## 9. Non-Vacuous Semantic Soundness Invariants & `elabDeclProg_sound` -/

/-- Every resolved topology in `env` satisfies `SpaceKind.wf = true` (strictly positive cardinality & pow2 Morton). -/
def TopologiesWF (env : ElabEnv) : Prop :=
  ∀ entry ∈ env.topologies, entry.2.space.wf = true

/- Full semantic soundness invariant on elaborated `TypedExpr` trees, threaded with `LocalCtx`:
   proves variable binding & typing, clock compatibility (all 3 `vec3` lanes, 2D index clocks,
   `htable` clocks), purity & mutation discipline (`allowMutate = false` under `hold` & `prev`),
   `prev` state-backedness, `idx<Dom>` domain safety, blanket read/write isolation & anti-shadowing
   on every binder, `rewind: landauer` bijectivity on `scatter`/`ht_put`, collection-rank safety,
   `match` exhaustiveness, and SOAC associativity. -/
/-- Non-recursive target/type/blanket/clock soundness for a `TypedExpr.call` node. -/
def CallSound (env : ElabEnv) (ctx : LocalCtx) (fn : String) (args : List TypedExpr) (resTy : DeclTy) : Prop :=
  (∃ ptys, env.signature fn = some (ptys, resTy) ∧ (validProjection fn args && (ctx.snapshot || !env.snapshotSteps.contains fn)) = true ∧
    args.map TypedExpr.ty = ptys ∧
    (∀ a ∈ args, typedExprIsCollection ctx a = false)) ∨
  (∃ pty a, env.findShape fn = some (pty, resTy) ∧ args = [a] ∧ a.ty = pty ∧
    typedExprIsCollection ctx a = false) ∨
  (∃ enm mpty, env.findVariant fn = some (enm, mpty) ∧ resTy = .named enm ∧
    match mpty with
    | none => args = []
    | some pty => ∃ a, args = [a] ∧ a.ty = pty ∧ typedExprIsCollection ctx a = false) ∨
  (fn = "sheaf_h1" ∧ ctx.pureOnly = false ∧ ctx.curScope = .world ∧ resTy = .i32 ∧
    ∃ ts spD edgeNm, args = [ts, .var spD (.idx edgeNm) .always .world edgeNm] ∧
      typedExprIsCollection ctx ts = true) ∨
  ((fn = "abs" ∨ fn = "isqrt") ∧ ∃ a, args = [a] ∧ a.ty.isNumeric = true ∧ resTy = a.ty ∧
    typedExprIsCollection ctx a = false) ∨
  ((fn = "min" ∨ fn = "max") ∧ ∃ a b, args = [a, b] ∧ a.ty.isNumeric = true ∧ b.ty = a.ty ∧ resTy = a.ty ∧
    typedExprIsCollection ctx a = false ∧ typedExprIsCollection ctx b = false) ∨
  (fn = "clamp" ∧ ∃ x lo hi, args = [x, lo, hi] ∧ x.ty.isNumeric = true ∧ lo.ty = x.ty ∧ hi.ty = x.ty ∧ resTy = x.ty ∧
    typedExprIsCollection ctx x = false ∧ typedExprIsCollection ctx lo = false ∧ typedExprIsCollection ctx hi = false) ∨
  (fn = "xor_bind" ∧ ∃ a b, args = [a, b] ∧ a.ty = .hv4k ∧ b.ty = .hv4k ∧ resTy = .hv4k ∧
    typedExprIsCollection ctx a = false ∧ typedExprIsCollection ctx b = false) ∨
  (fn = "permute" ∧ ∃ a k, args = [a, k] ∧ a.ty = .hv4k ∧ k.ty.isNumeric = true ∧ resTy = .hv4k ∧
    typedExprIsCollection ctx a = false ∧ typedExprIsCollection ctx k = false) ∨
  (fn = "bundle_maj" ∧ ∃ a b c, args = [a, b, c] ∧ a.ty = .hv4k ∧ b.ty = .hv4k ∧ c.ty = .hv4k ∧ resTy = .hv4k ∧
    typedExprIsCollection ctx a = false ∧ typedExprIsCollection ctx b = false ∧ typedExprIsCollection ctx c = false) ∨
  (fn = "popcnt" ∧ ∃ a, args = [a] ∧ (a.ty = .hv4k ∨ a.ty.isBitwiseInt = true) ∧ resTy = .u32 ∧
    typedExprIsCollection ctx a = false) ∨
  (fn = "hamming" ∧ ∃ a b, args = [a, b] ∧ a.ty = .hv4k ∧ b.ty = .hv4k ∧ resTy = .u32 ∧
    typedExprIsCollection ctx a = false ∧ typedExprIsCollection ctx b = false) ∨
  (((fn = "to_fix16" ∧ resTy = .fix16) ∨ (fn = "to_i32" ∧ resTy = .i32) ∨ (fn = "to_u32" ∧ resTy = .u32)) ∧
    ∃ a, args = [a] ∧
    (a.ty.isNumeric = true ∨ ∃ d, a.ty = .idx d) ∧
    typedExprIsCollection ctx a = false) ∨
  (fn = "ht_get" ∧ ctx.pureOnly = false ∧
    ∃ spT tNm tk ht, args = [.var spT (.named tNm) .always ctx.curScope tNm, tk] ∧
      env.findHTable tNm = some ht ∧ tk.ty = ht.keyTy ∧ resTy = ht.valTy ∧
      typedExprIsCollection ctx tk = false ∧
      blanketHTableReadOk ctx.curScope ht.blanket tk = true ∧
      ClockId.compat ctx.curClk ht.clk = true ∧ ClockId.compat ht.clk tk.clk = true) ∨
  (fn = "ht_put" ∧ ctx.pureOnly = false ∧ ctx.allowMutate = true ∧ ctx.rewind ≠ .landauer ∧
    ∃ spT tNm tk tv ht, args = [.var spT (.named tNm) .always ctx.curScope tNm, tk, tv] ∧
      env.findHTable tNm = some ht ∧ tk.ty = ht.keyTy ∧ tv.ty = ht.valTy ∧ resTy = .bool ∧
      typedExprIsCollection ctx tk = false ∧ typedExprIsCollection ctx tv = false ∧
      blanketHTableWriteOk ctx.curScope ht.blanket tk = true ∧
      ClockId.compat ctx.curClk ht.clk = true ∧ ClockId.compat tk.clk tv.clk = true ∧
      ClockId.compat tk.clk ht.clk = true ∧ ClockId.compat tv.clk ht.clk = true) ∨
  (fn = "sdf_raymarch" ∧
    ∃ spS sNm to td ts pTy, args = [.var spS (.named sNm) .always ctx.curScope sNm, to, td, ts] ∧
      env.findShape sNm = some (pTy, resTy) ∧ to.ty = pTy ∧ td.ty = pTy ∧ ts.ty.isNumeric = true ∧
      typedExprIsCollection ctx to = false ∧ typedExprIsCollection ctx td = false ∧ typedExprIsCollection ctx ts = false) ∨
  (fn = "sdf_luma8" ∧ resTy = .fiber8 .i16 ∧ ctx.pureOnly = false ∧ ctx.curScope = .world ∧
    ∃ spS sNm to tl tb, args = [.var spS (.named sNm) .always ctx.curScope sNm, to, tl, tb] ∧
      env.findShape sNm = some (.vec3 .fix16, .fix16) ∧ to.ty = .vec3 .fix16 ∧ tl.ty = .vec3 .fix16 ∧
      tb.ty = .i32 ∧ typedExprIsCollection ctx to = false ∧ typedExprIsCollection ctx tl = false ∧
      typedExprIsCollection ctx tb = false) ∨
  (fn = "$index_at" ∧ ∃ (dom : String) (a pos : TypedExpr) (sp : Span),
    let card := (env.domCard? dom).getD 0
    resTy = .idx dom ∧ a.ty = .idx dom ∧ pos.ty = .i32 ∧
      args = [a,pos,.lit sp .i32 .always ctx.curScope (card-1)] ∧
      ((env.findPool dom).isNone ∧ 0 < card ∧ card ≤ 2147483648) ∧
      typedExprIsCollection ctx a = false ∧ typedExprIsCollection ctx pos = false) ∨
  (fn = "$held_at" ∧ ∃ sp clk sc v dom s ty c b e pos,
    let card := (env.domCard? dom).getD 0
    args = [.forExpr sp resTy clk sc v dom (.unop s ty c b .hold e),pos] ∧
      ((env.findPool dom).isNone ∧ 0 < card ∧ card ≤ 2147483648) ∧
      pos.ty = .idx dom ∧ typedExprIsCollection ctx pos = false ∧ ClockId.compat clk pos.clk = true)

mutual
def ExprSound (env : ElabEnv) (ctx : LocalCtx) : TypedExpr → Prop
  | .lit _ t c sc _ => t.isNumeric = true ∧ c = .always ∧ sc = ctx.curScope
  | .boolLit _ c sc _ | .strLit _ c sc _ => c = .always ∧ sc = ctx.curScope
  | .var _ t c sc x =>
      ClockId.compat ctx.curClk c = true ∧ sc = ctx.curScope ∧
      ((∃ lv, ctx.findLocal x = some lv ∧ lv.ty = t ∧ lv.clk = c) ∨
       (∃ enm, env.findVariant x = some (enm, none) ∧ t = .named enm ∧ c = .always) ∨
       (ctx.allowLaws = true ∧ env.laws.contains x = true ∧ t = .bool ∧ c = .always))
  | .vec3Lit _ et c sc x y z =>
      et.isNumeric = true ∧ x.ty = et ∧ y.ty = et ∧ z.ty = et ∧
      sc = ctx.curScope ∧ ClockId.compat ctx.curClk c = true ∧
      ClockId.compat x.clk y.clk = true ∧ ClockId.compat x.clk z.clk = true ∧ ClockId.compat y.clk z.clk = true ∧
      typedExprIsCollection ctx x = false ∧ typedExprIsCollection ctx y = false ∧ typedExprIsCollection ctx z = false ∧
      ExprSound env ctx x ∧ ExprSound env ctx y ∧ ExprSound env ctx z
  | .binop _ t c sc op a b =>
      sc = ctx.curScope ∧ ClockId.compat ctx.curClk c = true ∧ ClockId.compat a.clk b.clk = true ∧
      binopResultTy op a.ty = some t ∧
      (if op.isShift then b.ty.isNumeric = true else a.ty = b.ty) ∧
      typedExprIsCollection ctx a = false ∧ typedExprIsCollection ctx b = false ∧
      ExprSound env ctx a ∧ ExprSound env ctx b
  | .unop _ t c sc op a =>
      sc = ctx.curScope ∧ ClockId.compat ctx.curClk c = true ∧
      typedExprIsCollection ctx a = false ∧
      match op with
      | .hold =>
          ctx.pureOnly = false ∧ c = .always ∧ t = a.ty ∧
          ExprSound env { ctx with curClk := .always, allowMutate := false } a
      | .prev =>
          ctx.pureOnly = false ∧ t = a.ty ∧
          isStateBackedTypedExpr ctx a = true ∧
          ExprSound env { ctx with allowMutate := false } a
      | .not =>
          a.ty = .bool ∧ t = .bool ∧ ExprSound env ctx a
      | .neg =>
          t = a.ty ∧ negValidForTy a.ty = true ∧ ExprSound env ctx a
      | .bitNot =>
          t = a.ty ∧ bitNotValidForTy a.ty = true ∧ ExprSound env ctx a
  | .call _ t c sc fn args =>
      sc = ctx.curScope ∧ ClockId.compat ctx.curClk c = true ∧
      CallSound env ctx fn args t ∧
      CallArgsSound env ctx fn args
  | .indexGet _ t c sc arr dom i =>
      ctx.pureOnly = false ∧ sc = ctx.curScope ∧ ClockId.compat ctx.curClk c = true ∧
      typedExprIsCollection ctx i = false ∧ ExprSound env ctx i ∧ i.ty = .idx dom ∧
      ∃ fi, env.findField arr = some fi ∧ env.findProdDom fi.dom = none ∧ fi.dom = dom ∧ fi.ty = t ∧
        ClockId.compat fi.clk i.clk = true ∧ blanketReadOk ctx.curScope fi.blanket i = true
  | .indexGet2 _ t c sc arr d1 d2 i1 i2 =>
      ctx.pureOnly = false ∧ sc = ctx.curScope ∧ ClockId.compat ctx.curClk c = true ∧
      typedExprIsCollection ctx i1 = false ∧ typedExprIsCollection ctx i2 = false ∧
      ExprSound env ctx i1 ∧ ExprSound env ctx i2 ∧
      i1.ty = .idx d1 ∧ i2.ty = .idx d2 ∧
      ∃ fi, env.findField arr = some fi ∧ env.findProdDom fi.dom = some (d1, d2) ∧ fi.ty = t ∧
        ClockId.compat fi.clk i1.clk = true ∧ ClockId.compat fi.clk i2.clk = true ∧
        blanketReadOk ctx.curScope fi.blanket i1 = true
  | .entityField _ t c sc ent dom i fld =>
      ctx.pureOnly = false ∧ sc = ctx.curScope ∧ ClockId.compat ctx.curClk c = true ∧
      typedExprIsCollection ctx i = false ∧ ExprSound env ctx i ∧ i.ty = .idx dom ∧
      ∃ ei p, env.findEntity ent = some ei ∧ env.findProdDom ei.dom = none ∧ ei.dom = dom ∧
        ei.fields.find? (fun q => q.1 == fld) = some p ∧ p.2 = t ∧
        ClockId.compat ei.clk i.clk = true ∧ blanketReadOk ctx.curScope ei.blanket i = true
  | .entityField2 _ t c sc ent d1 d2 i1 i2 fld =>
      ctx.pureOnly = false ∧ sc = ctx.curScope ∧ ClockId.compat ctx.curClk c = true ∧
      typedExprIsCollection ctx i1 = false ∧ typedExprIsCollection ctx i2 = false ∧
      ExprSound env ctx i1 ∧ ExprSound env ctx i2 ∧
      i1.ty = .idx d1 ∧ i2.ty = .idx d2 ∧
      ∃ ei p, env.findEntity ent = some ei ∧ env.findProdDom ei.dom = some (d1, d2) ∧
        ei.fields.find? (fun q => q.1 == fld) = some p ∧ p.2 = t ∧
        ClockId.compat ei.clk i1.clk = true ∧ ClockId.compat ei.clk i2.clk = true ∧
        blanketReadOk ctx.curScope ei.blanket i1 = true
  | .fieldGet _ t c sc b fld =>
      sc = ctx.curScope ∧ ClockId.compat ctx.curClk c = true ∧
      typedExprIsCollection ctx b = false ∧ ExprSound env ctx b ∧
      ((∃ inner, b.ty = .vec3 inner ∧ (fld = "x" ∨ fld = "y" ∨ fld = "z") ∧ t = inner) ∨
       (∃ rnm fs p, b.ty = .named rnm ∧ env.findType rnm = some (.recordT fs) ∧
         fs.find? (fun q => q.1 == fld) = some p ∧ p.2 = t))
  | .sliceAll _ t c sc ent dom fld =>
      ctx.pureOnly = false ∧ sc = .world ∧ ctx.curScope = .world ∧ ClockId.compat ctx.curClk c = true ∧
      ∃ ei p, env.findEntity ent = some ei ∧ ei.dom = dom ∧ ei.clk = c ∧
        ei.fields.find? (fun q => q.1 == fld) = some p ∧ p.2 = t
  | .letE _ t c sc x v b =>
      sc = ctx.curScope ∧ ClockId.compat ctx.curClk c = true ∧ b.ty = t ∧
      (∀ a, ctx.curScope = .agent a → x ≠ a) ∧
      ExprSound env ctx v ∧
      ExprSound env (ctx.pushLocal x v.ty v.clk (isStateBackedTypedExpr ctx v) (exprStateDeps ctx v) (typedExprIsCollection ctx v) false) b
  | .ifE _ t c sc cond th el =>
      sc = ctx.curScope ∧ ClockId.compat ctx.curClk c = true ∧
      cond.ty = .bool ∧ th.ty = t ∧ el.ty = t ∧
      typedExprIsCollection ctx cond = false ∧ typedExprIsCollection ctx th = false ∧ typedExprIsCollection ctx el = false ∧
      ExprSound env ctx cond ∧ ExprSound env ctx th ∧ ExprSound env ctx el
  | .matchE _ t c sc s arms =>
      sc = ctx.curScope ∧ ClockId.compat ctx.curClk c = true ∧
      typedExprIsCollection ctx s = false ∧ ExprSound env ctx s ∧
      patsExhaustive env s.ty (arms.map Prod.fst) = true ∧
      ArmListSound env ctx s.ty s.clk (exprStateDeps ctx s) t arms
  | .repeatE _ t c sc k acc i b =>
      sc = ctx.curScope ∧ ClockId.compat ctx.curClk c = true ∧
      0 < k ∧ i.ty = t ∧ b.ty = t ∧
      (∀ a, ctx.curScope = .agent a → acc ≠ a) ∧
      typedExprIsCollection ctx i = false ∧
      ExprSound env ctx i ∧
      let ctx' := ctx.pushLocal acc t i.clk false (exprStateDeps ctx i) false false
      typedExprIsCollection ctx' b = false ∧ ExprSound env ctx' b
  | .foldE _ t c sc v dom acc i b =>
      sc = ctx.curScope ∧ ClockId.compat ctx.curClk c = true ∧
      env.hasDom dom = true ∧ i.ty = t ∧ b.ty = t ∧
      (∀ a, ctx.curScope = .agent a → v ≠ a ∧ acc ≠ a) ∧
      typedExprIsCollection ctx i = false ∧
      ExprSound env ctx i ∧
      let ctx' := (ctx.pushLocal v (.idx dom) .always false [] false false).pushLocal acc t i.clk false (exprStateDeps ctx i) false false
      typedExprIsCollection ctx' b = false ∧ ExprSound env ctx' b
  | .forExpr _ et c sc v dom b =>
      sc = ctx.curScope ∧ ClockId.compat ctx.curClk c = true ∧
      env.hasDom dom = true ∧ b.ty = et ∧
      (∀ a, ctx.curScope = .agent a → v ≠ a) ∧
      let ctx' := ctx.pushLocal v (.idx dom) .always false [] false false
      typedExprIsCollection ctx' b = false ∧ ExprSound env ctx' b
  | .soacMap _ et c sc v dom b =>
      sc = ctx.curScope ∧ ClockId.compat ctx.curClk c = true ∧
      env.hasDom dom = true ∧ b.ty = et ∧
      (∀ a, ctx.curScope = .agent a → v ≠ a) ∧
      let ctx' := ctx.pushLocal v (.idx dom) .always false [] false false
      typedExprIsCollection ctx' b = false ∧ ExprSound env ctx' b
  | .soacReduce _ t c sc op i s =>
      sc = ctx.curScope ∧ ClockId.compat ctx.curClk c = true ∧
      op ≠ .sub ∧ soacOpValidForTy op t = true ∧ i.ty = t ∧ s.ty = t ∧
      typedExprIsCollection ctx s = true ∧ typedExprIsCollection ctx i = false ∧
      ExprSound env ctx i ∧ ExprSound env ctx s
  | .soacScan _ t c sc op i s =>
      sc = ctx.curScope ∧ ClockId.compat ctx.curClk c = true ∧
      op ≠ .sub ∧ soacOpValidForTy op t = true ∧ i.ty = t ∧ s.ty = t ∧
      typedExprIsCollection ctx s = true ∧ typedExprIsCollection ctx i = false ∧
      ExprSound env ctx i ∧ ExprSound env ctx s
  | .soacScatter _ t c sc op dst i s =>
      ctx.pureOnly = false ∧ ctx.allowMutate = true ∧ sc = ctx.curScope ∧ ClockId.compat ctx.curClk c = true ∧
      op ≠ .sub ∧ soacOpValidForTy op t = true ∧ s.ty = t ∧
      typedExprIsCollection ctx i = false ∧ typedExprIsCollection ctx s = false ∧
      ExprSound env ctx i ∧ ExprSound env ctx s ∧
      (ctx.rewind = .landauer →
        (op = .add ∨ op = .xor) ∧
        typedExprMentionsTarget (.fieldT dst "") i = false ∧
        typedExprMentionsTarget (.fieldT dst "") s = false ∧
        (exprStateDeps ctx i).contains (.fieldDep dst) = false ∧
        (exprStateDeps ctx s).contains (.fieldDep dst) = false) ∧
      ∃ fi, env.findField dst = some fi ∧ env.findProdDom fi.dom = none ∧ fi.ty = t ∧ i.ty = .idx fi.dom ∧
        ClockId.compat ctx.curClk fi.clk = true ∧ blanketWriteOkExpr ctx.curScope fi.blanket i = true

def ExprListSound (env : ElabEnv) (ctx : LocalCtx) : List TypedExpr → Prop
  | [] => True
  | e :: es => ExprSound env ctx e ∧ ExprListSound env ctx es

def CallArgsSound (env : ElabEnv) (ctx : LocalCtx) (fn : String) : List TypedExpr → Prop
  | [] => True
  | a :: rest =>
      if fn == "ht_get" || fn == "ht_put" || fn == "sdf_raymarch" || fn == "sdf_luma8" then
        ExprListSound env ctx rest
      else if fn == "sheaf_h1" then
        ExprSound env ctx a
      else
        ExprSound env ctx a ∧ ExprListSound env ctx rest

def ArmListSound (env : ElabEnv) (ctx : LocalCtx) (scrutTy : DeclTy) (scrutClk : ClockId)
    (scrutDeps : List StateDep) (resTy : DeclTy) : List (DeclPat × TypedExpr) → Prop
  | [] => True
  | (pat, e) :: rest =>
      e.ty = resTy ∧
      (∀ vnm b a, pat = .variant vnm (some b) → ctx.curScope = .agent a → b ≠ a) ∧
      (∃ sp ctx', bindMatchPat env ctx scrutTy scrutClk scrutDeps sp pat = .ok ctx' ∧
        typedExprIsCollection ctx' e = false ∧ ExprSound env ctx' e) ∧
      ArmListSound env ctx scrutTy scrutClk scrutDeps resTy rest
end

/-- Explicit target validity for `shear` (existence, `idx<Dom>`, target clock, blanket write isolation,
    and loop-depth/blanket-scope containment for mutable `varT`). -/
def ShearTargetSound (env : ElabEnv) (ctx : LocalCtx) : ShearTarget → DeclTy → Prop
  | .varT v, t =>
      ∃ lv, ctx.findLocal v = some lv ∧ lv.ty = t ∧ lv.isLoopVar = false ∧ lv.isCollection = false ∧
        lv.bindDepth = ctx.loopDepth ∧ lv.boundInBlanket = ctx.blanketBound ∧
        ClockId.compat ctx.curClk lv.clk = true
  | .fieldT f i, t =>
      ∃ fi li, env.findField f = some fi ∧ env.findProdDom fi.dom = none ∧
        ctx.findLocal i = some li ∧ li.ty = .idx fi.dom ∧ fi.ty = t ∧
        ClockId.compat ctx.curClk fi.clk = true ∧ blanketWriteOk ctx.curScope fi.blanket i = true
  | .field2T f i j, t =>
      ∃ fi d1 d2 li lj, env.findField f = some fi ∧ env.findProdDom fi.dom = some (d1, d2) ∧
        ctx.findLocal i = some li ∧ ctx.findLocal j = some lj ∧
        li.ty = .idx d1 ∧ lj.ty = .idx d2 ∧ fi.ty = t ∧
        ClockId.compat ctx.curClk fi.clk = true ∧ blanketWriteOk ctx.curScope fi.blanket i = true
  | .entityT e i fld, t =>
      ∃ ei p li, env.findEntity e = some ei ∧ env.findProdDom ei.dom = none ∧
        ei.fields.find? (fun q => q.1 == fld) = some p ∧ p.2 = t ∧
        ctx.findLocal i = some li ∧ li.ty = .idx ei.dom ∧
        ClockId.compat ctx.curClk ei.clk = true ∧ blanketWriteOk ctx.curScope ei.blanket i = true
  | .entity2T e i j fld, t =>
      ∃ ei d1 d2 p li lj, env.findEntity e = some ei ∧ env.findProdDom ei.dom = some (d1, d2) ∧
        ei.fields.find? (fun q => q.1 == fld) = some p ∧ p.2 = t ∧
        ctx.findLocal i = some li ∧ ctx.findLocal j = some lj ∧
        li.ty = .idx d1 ∧ lj.ty = .idx d2 ∧
        ClockId.compat ctx.curClk ei.clk = true ∧ blanketWriteOk ctx.curScope ei.blanket i = true

/- Full semantic soundness invariant on elaborated `TypedDynStmt` trees (threading `LocalCtx`
   through `nextCtxAfterStmt` including `shear varT` alias dependency propagation). -/
mutual
def StmtSound (env : ElabEnv) (ctx : LocalCtx) : TypedDynStmt → Prop
  | .letS _ c s x v =>
      c = ctx.curClk ∧ s = ctx.curScope ∧ ClockId.compat ctx.curClk v.clk = true ∧
      ExprSound env ctx v ∧
      (∀ a, ctx.curScope = .agent a → x ≠ a)
  | .store _ c s f i ty rhs =>
      c = ctx.curClk ∧ s = ctx.curScope ∧ ctx.rewind = .none ∧
      ClockId.compat ctx.curClk rhs.clk = true ∧
      ShearTargetSound env ctx (.fieldT f i) ty ∧ rhs.ty = ty ∧
      typedExprIsCollection ctx rhs = false ∧ ExprSound env ctx rhs
  | .shear _ c s tgt tgtTy op rhs =>
      c = ctx.curClk ∧ s = ctx.curScope ∧ ClockId.compat ctx.curClk rhs.clk = true ∧
      ShearTargetSound env ctx tgt tgtTy ∧
      shearOpValidForTy op tgtTy = true ∧ rhs.ty = tgtTy ∧
      typedExprIsCollection ctx rhs = false ∧
      typedExprMentionsTarget tgt rhs = false ∧
      (exprStateDeps ctx rhs).contains (shearTargetDep tgt) = false ∧
      ExprSound env ctx rhs
  | .flux _ c s fn u v baseDom fTy q =>
      c = ctx.curClk ∧ s = ctx.curScope ∧ ClockId.compat ctx.curClk q.clk = true ∧
      q.ty = fTy ∧ typedExprIsCollection ctx q = false ∧ ExprSound env ctx q ∧
      ∃ fi lu lv, env.findField fn = some fi ∧ fi.dom = baseDom ∧ fi.ty = fTy ∧
        fi.ty.isNumeric = true ∧ ClockId.compat ctx.curClk fi.clk = true ∧
        ctx.hasEdgePair u v baseDom = true ∧
        ctx.findLocal u = some lu ∧ lu.ty = .idx baseDom ∧
        ctx.findLocal v = some lv ∧ lv.ty = .idx baseDom ∧
        blanketWriteOk ctx.curScope fi.blanket u = true ∧
        blanketWriteOk ctx.curScope fi.blanket v = true
  | .forEach _ c s v dom body =>
      c = ctx.curClk ∧ s = ctx.curScope ∧ env.hasDom dom = true ∧
      (∀ a, ctx.curScope = .agent a → v = a → ctx.blanketBound = false) ∧
      StmtListSound env (ctx.pushLocalForEach v (.idx dom)) body
  | .forEdge _ c s u v edgeDom baseDom rad body =>
      c = ctx.curClk ∧ s = ctx.curScope ∧ u ≠ v ∧ rad ≤ ctx.curLocality ∧
      (∀ a, ctx.curScope = .agent a → u ≠ a ∧ v ≠ a) ∧
      (∃ edi, env.findEdgeDom edgeDom = some edi ∧ edi.baseDom = baseDom ∧ edi.radius = rad) ∧
      StmtListSound env (ctx.pushEdgePair u v baseDom) body
  | .spawn _ c s p init =>
      c = ctx.curClk ∧ s = ctx.curScope ∧ ctx.curScope = .world ∧
      ClockId.compat ctx.curClk init.clk = true ∧
      (env.findPool p).isSome ∧
      typedExprIsCollection ctx init = false ∧ ExprSound env ctx init
  | .retire _ c s p idx =>
      c = ctx.curClk ∧ s = ctx.curScope ∧ ctx.curScope = .world ∧
      (env.findPool p).isSome ∧
      ∃ li, ctx.findLocal idx = some li ∧ li.ty = .idx p
  | .pushChan _ c s ch val =>
      c = ctx.curClk ∧ s = ctx.curScope ∧ ctx.curScope = .world ∧
      ClockId.compat ctx.curClk val.clk = true ∧
      typedExprIsCollection ctx val = false ∧ ExprSound env ctx val ∧
      ∃ ci, env.findChannel ch = some ci ∧ ci.dir = .output ∧ val.ty = ci.ty
  | .popChan _ c s _ ch valTy =>
      c = ctx.curClk ∧ s = ctx.curScope ∧ ctx.curScope = .world ∧
      ∃ ci, env.findChannel ch = some ci ∧ ci.dir = .input ∧ valTy = ci.ty

def StmtListSound (env : ElabEnv) (ctx : LocalCtx) : List TypedDynStmt → Prop
  | [] => True
  | st :: rest => StmtSound env ctx st ∧ StmtListSound env (nextCtxAfterStmt ctx st) rest
end

def dynInitCtx (d : TypedDynamicsDecl) : LocalCtx :=
  { curClk := .clk d.clk, curScope := d.scope, curLocality := d.locality,
    loopDepth := 0, rewind := d.rewind,
    blanketBound := false, pureOnly := false, allowMutate := true }

/-- End-to-end semantic soundness predicate for an elaborated `.Wrela 2.0` world program. -/
def TypedProgSound (tp : TypedDeclProg) : Prop :=
  TopologiesWF tp.env ∧
  (∀ d, .shapeDecl d ∈ tp.raw.items → ShapeDeclSound d) ∧
  TypeGraphAcyclic tp.raw.items ∧
  ClockGraphAcyclic tp.raw.items ∧
  StepGraphAcyclic tp.raw.items ∧
  SceneAccess.Safe tp.raw.items ∧
  (∀ st ∈ tp.steps,
    let ctx0 := stepInitCtx st.params st.snapshot
    ExprSound tp.env ctx0 st.body ∧ typedExprIsCollection ctx0 st.body = false ∧ st.body.ty = st.retTy) ∧
  (∀ d ∈ tp.dynamics, (tp.env.findClock d.clk).isSome ∧
    StmtListSound tp.env (dynInitCtx d) d.body) ∧
  (∀ l ∈ tp.laws,
    let ctx0 : LocalCtx := { curClk := l.clk, curScope := .world, pureOnly := false, allowMutate := false }
    ExprSound tp.env ctx0 l.expr ∧ typedExprIsCollection ctx0 l.expr = false ∧ l.expr.ty = .bool) ∧
  (∀ pr ∈ tp.probes,
    let ctx0 : LocalCtx := { curClk := pr.clk, curScope := .world, pureOnly := false, allowMutate := false }
    ExprSound tp.env ctx0 pr.expr ∧ typedExprIsCollection ctx0 pr.expr = false) ∧
  (∀ t ∈ tp.tests, 0 < t.seeds ∧ 0 < t.ticks ∧
    let ctx0 : LocalCtx := { curClk := .always, curScope := .world, pureOnly := false, allowMutate := false, allowLaws := true }
    ∀ a ∈ t.assertions, ExprSound tp.env ctx0 a ∧ typedExprIsCollection ctx0 a = false ∧ a.ty = .bool)

/-! ### Soundness Proof Helpers -/

private theorem bind_ok {α β : Type} {m : CheckM α} {f : α → CheckM β} {y : β}
    (h : (m >>= f) = .ok y) : ∃ x, m = .ok x ∧ f x = .ok y := by
  cases hm : m with
  | error e => simp [Bind.bind, Except.bind, hm] at h
  | ok x => exact ⟨x, rfl, by simpa [Bind.bind, Except.bind, hm] using h⟩

private theorem requireScalar_eq {ctx : LocalCtx} {te : TypedExpr}
    (h : requireScalar ctx te = .ok ()) : typedExprIsCollection ctx te = false := by
  unfold requireScalar at h
  cases hc : typedExprIsCollection ctx te with
  | false => rfl
  | true => rw [hc] at h; simp [CheckM.fail] at h

private theorem requireCollection_eq {ctx : LocalCtx} {te : TypedExpr} {w : String}
    (h : requireCollection ctx te w = .ok ()) : typedExprIsCollection ctx te = true := by
  unfold requireCollection at h
  cases hc : typedExprIsCollection ctx te with
  | true => rfl
  | false => rw [hc] at h; simp [CheckM.fail] at h

private theorem checkClockCompat_compat {c1 c2 c : ClockId} {sp : Span}
    (h : checkClockCompat c1 c2 sp = .ok c) : ClockId.compat c1 c2 = true := by
  unfold checkClockCompat at h
  cases hj : ClockId.join c1 c2 with
  | none => rw [hj] at h; simp [CheckM.fail] at h
  | some cj =>
      cases c1 <;> cases c2 <;> simp [ClockId.join, ClockId.compat] at hj ⊢
      exact hj.1

private theorem checkClockCompat_join3 {a b c1 d c2 : ClockId} {sp1 sp2 : Span}
    (h1 : checkClockCompat a b sp1 = .ok c1) (h2 : checkClockCompat c1 d sp2 = .ok c2) :
    ClockId.compat a b = true ∧ ClockId.compat a d = true ∧ ClockId.compat b d = true := by
  unfold checkClockCompat at h1 h2
  cases a with
  | always =>
      cases b with
      | always =>
          simp [ClockId.join, ClockId.compat] at h1 h2 ⊢
      | clk sb =>
          simp [ClockId.join] at h1; subst h1
          cases d with
          | always => simp [ClockId.compat]
          | clk sd =>
              simp only [ClockId.join] at h2
              cases heq : (sb == sd) with
              | true => exact ⟨rfl, rfl, heq⟩
              | false => simp [heq, CheckM.fail] at h2
  | clk sa =>
      cases b with
      | always =>
          simp [ClockId.join] at h1; subst h1
          cases d with
          | always => simp [ClockId.compat]
          | clk sd =>
              simp only [ClockId.join] at h2
              cases heq : (sa == sd) with
              | true => exact ⟨rfl, heq, rfl⟩
              | false => simp [heq, CheckM.fail] at h2
      | clk sb =>
          simp only [ClockId.join] at h1
          cases hab : (sa == sb) with
          | false => simp [hab, CheckM.fail] at h1
          | true =>
              simp only [hab, ↓reduceIte] at h1
              injection h1 with h1'; subst h1'
              have hEq : sa = sb := beq_iff_eq.mp hab
              subst hEq
              cases d with
              | always => exact ⟨hab, rfl, rfl⟩
              | clk sd =>
                  simp only [ClockId.join] at h2
                  cases had : (sa == sd) with
                  | true => exact ⟨hab, had, had⟩
                  | false => simp [had, CheckM.fail] at h2

private theorem checkIndexArg_eq {env : ElabEnv} {dom : String} {idx : TypedExpr} {sp : Span}
    (h : checkIndexArg env dom idx sp = .ok ()) : idx.ty = .idx dom := by
  unfold checkIndexArg at h
  cases ht : idx.ty with
  | idx d =>
      rw [ht] at h; dsimp only at h
      cases heq : (d == dom) with
      | false => rw [heq] at h; simp [CheckM.fail] at h
      | true => rw [beq_iff_eq.mp heq]
  | _ => rw [ht] at h; simp [CheckM.fail] at h

private theorem declTy_beq_eq : ∀ {a b : DeclTy}, (a == b) = true → a = b
  | .vec3 a, .vec3 b, h => by have h' : (a == b) = true := h; rw [declTy_beq_eq h']
  | .fiber8 a, .fiber8 b, h => by have h' : (a == b) = true := h; rw [declTy_beq_eq h']
  | .idx a, .idx b, h => by have h' : (a == b) = true := h; rw [beq_iff_eq.mp h']
  | .named a, .named b, h => by have h' : (a == b) = true := h; rw [beq_iff_eq.mp h']
  | .i8, .i8, _ | .i16, .i16, _ | .i32, .i32, _ | .i64, .i64, _
  | .u8, .u8, _ | .u16, .u16, _ | .u32, .u32, _ | .u64, .u64, _
  | .sat8, .sat8, _ | .sat16, .sat16, _ | .sat32, .sat32, _ | .sat64, .sat64, _
  | .fix16, .fix16, _ | .q15, .q15, _ | .q12, .q12, _ | .bam16, .bam16, _
  | .bool, .bool, _ | .hv4k, .hv4k, _ | .leech24, .leech24, _ | .htable8, .htable8, _ => rfl

private theorem option_declTy_beq_eq {a b : Option DeclTy} (h : (a == b) = true) : a = b := by
  cases a <;> cases b
  · rfl
  · simp at h
  · simp at h
  · rename_i x y
    have h' : (x == y) = true := h
    rw [declTy_beq_eq h']

private theorem bindLocalChecked_preserves {ctx ctx' : LocalCtx} {sp : Span} {nm : String}
    {ty : DeclTy} {clk : ClockId} {sb : Bool} {deps : List StateDep} {isFE isCol : Bool}
    (h : bindLocalChecked ctx sp nm ty clk sb deps isFE isCol = .ok ctx') :
    ctx'.curClk = ctx.curClk ∧ ctx'.curScope = ctx.curScope ∧
    ctx'.curLocality = ctx.curLocality ∧ ctx'.pureOnly = ctx.pureOnly ∧
    ctx'.allowMutate = ctx.allowMutate ∧
    (isFE = false → ctx' = ctx.pushLocal nm ty clk sb deps isCol false ∧ (∀ a, ctx.curScope = .agent a → nm ≠ a)) ∧
    (isFE = true →
      ctx' = ctx.pushLocalForEach nm ty ∧ (∀ a, ctx.curScope = .agent a → nm = a → ctx.blanketBound = false)) := by
  unfold bindLocalChecked at h
  cases hsc : ctx.curScope with
  | world =>
      rw [hsc] at h; dsimp only at h
      cases isFE with
      | false =>
          simp only [Bool.false_eq_true, ↓reduceIte] at h; injection h with hEq; subst hEq
          refine ⟨rfl, hsc, rfl, rfl, rfl, ?_, fun hf => by cases hf⟩
          intro _; exact ⟨rfl, fun _ h2 => by cases h2⟩
      | true =>
          simp only [↓reduceIte] at h; injection h with hEq; subst hEq
          refine ⟨rfl, hsc, rfl, rfl, rfl, (fun hf => by cases hf), ?_⟩
          intro _; exact ⟨rfl, fun _ h2 _ => by cases h2⟩
  | agent a =>
      rw [hsc] at h; dsimp only at h
      cases hnm : (nm == a) with
      | false =>
          rw [hnm] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
          have hne : nm ≠ a := fun heq => by rw [heq] at hnm; simp at hnm
          cases isFE with
          | false =>
              simp only [Bool.false_eq_true, ↓reduceIte] at h; injection h with hEq; subst hEq
              refine ⟨rfl, hsc, rfl, rfl, rfl, ?_, (fun hf => by cases hf)⟩
              intro _; exact ⟨rfl, fun a' ha => by injection ha with ha'; subst ha'; exact hne⟩
          | true =>
              simp only [↓reduceIte] at h; injection h with hEq; subst hEq
              refine ⟨rfl, hsc, rfl, rfl, rfl, (fun hf => by cases hf), ?_⟩
              intro _; exact ⟨rfl, fun a' ha hEq => by injection ha with ha'; subst ha'; exact absurd hEq hne⟩
      | true =>
          rw [hnm] at h; simp only [↓reduceIte] at h
          cases isFE with
          | false => simp [CheckM.fail] at h
          | true =>
              cases hbb : ctx.blanketBound with
              | true => rw [hbb] at h; simp [CheckM.fail] at h
              | false =>
                  rw [hbb] at h; simp only [Bool.true_and, Bool.not_false, ↓reduceIte] at h
                  injection h with hEq; subst hEq
                  refine ⟨rfl, hsc, rfl, rfl, rfl, (fun hf => by cases hf), ?_⟩
                  intro _; exact ⟨rfl, fun _ _ _ => rfl⟩

private theorem bindMatchPat_preserves {env : ElabEnv} {ctx ctx' : LocalCtx} {scrutTy : DeclTy}
    {scrutClk : ClockId} {scrutDeps : List StateDep} {sp : Span} {pat : DeclPat}
    (h : bindMatchPat env ctx scrutTy scrutClk scrutDeps sp pat = .ok ctx') :
    ctx'.curClk = ctx.curClk ∧ ctx'.curScope = ctx.curScope ∧
    ctx'.pureOnly = ctx.pureOnly ∧ ctx'.allowMutate = ctx.allowMutate ∧
    (∀ vnm b a, pat = .variant vnm (some b) → ctx.curScope = .agent a → b ≠ a) := by
  unfold bindMatchPat at h
  cases pat with
  | wild => injection h with hEq; subst hEq; exact ⟨rfl, rfl, rfl, rfl, fun _ _ _ h1 => by cases h1⟩
  | lit _ | boolLit _ =>
      dsimp only at h; split at h
      · injection h with hEq; subst hEq; exact ⟨rfl, rfl, rfl, rfl, fun _ _ _ h1 => by cases h1⟩
      · simp [CheckM.fail] at h
  | variant vnm mb =>
      cases scrutTy with
      | named enm =>
          dsimp only at h
          cases hv : env.findVariant vnm with
          | none => rw [hv] at h; simp [CheckM.fail] at h
          | some pr =>
              rcases pr with ⟨vEnum, mPayload⟩
              rw [hv] at h; dsimp only at h
              split at h
              · simp [CheckM.fail] at h
              · cases mPayload <;> cases mb
                · injection h with hEq; subst hEq; exact ⟨rfl, rfl, rfl, rfl, fun _ _ _ h1 => by cases h1⟩
                · simp [CheckM.fail] at h
                · simp [CheckM.fail] at h
                · have hp := bindLocalChecked_preserves h
                  refine ⟨hp.1, hp.2.1, hp.2.2.2.1, hp.2.2.2.2.1, ?_⟩
                  intro _ b a hEq hsc
                  injection hEq with _ hb; injection hb with hb'; subst hb'
                  exact (hp.2.2.2.2.2.1 rfl).2 a hsc
      | _ => simp [CheckM.fail] at h

private theorem checkShapeExpr_sound (bound : List String) (s : ShapeExpr)
    (h : checkShapeExpr bound s = .ok ()) : ShapeExprWF bound s := by
  induction s with
  | boxS _ _ _ _ | sphereS _ _ => trivial
  | varS sp nm =>
      unfold checkShapeExpr at h; split at h
      · assumption
      · simp [CheckM.fail] at h
  | unionS _ a b iha ihb | interS _ a b iha ihb | diffS _ a b iha ihb =>
      unfold checkShapeExpr at h; simp only [Bind.bind, Except.bind] at h
      cases ha : checkShapeExpr bound a with
      | error _ => rw [ha] at h; simp at h
      | ok _ => rw [ha] at h; exact ⟨iha ha, ihb h⟩
  | moveS _ a _ _ _ iha | rotorS _ a _ _ _ _ iha =>
      unfold checkShapeExpr at h; exact iha h
  | repS sp a rx ry rz iha =>
      unfold checkShapeExpr at h; split at h
      · simp [CheckM.fail] at h
      · rename_i hcond
        simp only [Bool.or_eq_true, beq_iff_eq] at hcond
        have h1 : rx ≠ 0 := fun h0 => hcond (Or.inl (Or.inl h0))
        have h2 : ry ≠ 0 := fun h0 => hcond (Or.inl (Or.inr h0))
        have h3 : rz ≠ 0 := fun h0 => hcond (Or.inr h0)
        exact ⟨by omega, by omega, by omega, iha h⟩

private theorem checkShapeLets_sound (paramName : String) (sp : Span)
    (lets : List (String × ShapeExpr)) (bound bound' : List String)
    (h : checkShapeLets paramName sp bound lets = .ok bound') :
    ShapeLetsWF paramName bound lets ∧ bound' = lets.foldl (fun b p => p.1 :: b) bound := by
  induction lets generalizing bound with
  | nil =>
      unfold checkShapeLets at h; injection h with hEq; subst hEq
      exact ⟨trivial, rfl⟩
  | cons p rest ih =>
      rcases p with ⟨nm, s⟩
      unfold checkShapeLets at h
      split at h
      · simp [CheckM.fail] at h
      · rename_i hcond
        simp only [Bool.or_eq_true, beq_iff_eq] at hcond
        have hne : nm ≠ paramName := fun h0 => hcond (Or.inl h0)
        have hnc : bound.contains nm = false := by
          cases hc : bound.contains nm with
          | false => rfl
          | true => exact absurd (Or.inr hc) hcond
        simp only [Bind.bind, Except.bind] at h
        cases hs : checkShapeExpr bound s with
        | error _ => rw [hs] at h; simp at h
        | ok _ =>
            rw [hs] at h
            have ⟨hrest, hfold⟩ := ih (nm :: bound) h
            exact ⟨⟨hne, hnc, checkShapeExpr_sound bound s hs, hrest⟩, hfold⟩

private theorem elabShapeDecl_sound (d : ShapeDecl) (h : elabShapeDecl d = .ok ()) :
    ShapeDeclSound d := by
  unfold elabShapeDecl at h
  cases hp : d.paramTy with
  | vec3 inner =>
      rw [hp] at h; dsimp only at h
      cases hnum : inner.isNumeric with
      | false => rw [hnum] at h; simp [CheckM.fail] at h
      | true =>
          rw [hnum] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
          cases hret : d.retTy.isNumeric with
          | false => rw [hret] at h; simp [CheckM.fail] at h
          | true =>
              rw [hret] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
              cases hev : (d.evalArg != d.paramName) with
              | true => rw [hev] at h; simp [CheckM.fail] at h
              | false =>
                  rw [hev] at h; simp only [Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind] at h
                  have hevEq : d.evalArg = d.paramName := by
                    cases hb : (d.evalArg == d.paramName) with
                    | true => exact beq_iff_eq.mp hb
                    | false => simp [bne, hb] at hev
                  cases hl : checkShapeLets d.paramName d.span [] d.lets with
                  | error _ => rw [hl] at h; simp at h
                  | ok bound =>
                      rw [hl] at h
                      have ⟨hlwf, hbeq⟩ := checkShapeLets_sound d.paramName d.span d.lets [] bound hl
                      subst hbeq
                      exact ⟨⟨inner, hp, hnum⟩, hret, hevEq, hlwf, checkShapeExpr_sound _ d.body h⟩
  | _ => rw [hp] at h; simp [CheckM.fail] at h

-- Step call-graph acyclicity proof (same DFS invariant as DeclModule.expandImportF_no_path_to_visiting)
mutual
private theorem checkStepNodeAcyclicF_no_path :
    ∀ (fuel : Nat) (g : List (String × Span × List String)) (visiting : List String)
      (nm : String) (sp : Span),
      checkStepNodeAcyclicF fuel g visiting nm sp = .ok () →
      nm ∉ visiting ∧ (∀ v, StepCallPath g nm v → v ∉ (nm :: visiting))
  | 0, _, _, _, _, h => by simp [checkStepNodeAcyclicF, CheckM.fail] at h
  | fuel + 1, g, visiting, nm, sp, h => by
      rw [checkStepNodeAcyclicF] at h
      cases hmem : visiting.contains nm with
      | true => rw [hmem] at h; simp [CheckM.fail] at h
      | false =>
          rw [hmem] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
          have hnotIn : nm ∉ visiting := by
            intro hm; have := List.contains_iff_mem.mpr hm; rw [this] at hmem; cases hmem
          cases hfind : g.find? (fun e => e.1 == nm) with
          | none =>
              refine ⟨hnotIn, ?_⟩
              intro v hpath
              cases hpath with
              | single hedge | step hedge _ =>
                  obtain ⟨_, _, hfg, _⟩ := hedge
                  rw [hfind] at hfg; cases hfg
          | some entry =>
              rcases entry with ⟨nm', sp', callees⟩
              rw [hfind] at h; dsimp only at h
              refine ⟨hnotIn, ?_⟩
              intro v hpath
              cases hpath with
              | single hedge =>
                  obtain ⟨sp0, cs0, hfg, hcal0⟩ := hedge
                  rw [hfind] at hfg; injection hfg with hEq
                  injection hEq with _ hEq2; injection hEq2 with _ hcsEq; subst hcsEq
                  exact (checkStepCallListF_no_path fuel g (nm :: visiting) sp callees h v hcal0).1
              | step hedge hrest =>
                  obtain ⟨sp0, cs0, hfg, hcal0⟩ := hedge
                  rw [hfind] at hfg; injection hfg with hEq
                  injection hEq with _ hEq2; injection hEq2 with _ hcsEq; subst hcsEq
                  have hsub := (checkStepCallListF_no_path fuel g (nm :: visiting) sp callees h _ hcal0).2 v hrest
                  intro hv; exact hsub (List.mem_cons_of_mem _ hv)

private theorem checkStepCallListF_no_path :
    ∀ (fuel : Nat) (g : List (String × Span × List String)) (visiting : List String)
      (sp : Span) (callees : List String),
      checkStepCallListF fuel g visiting sp callees = .ok () →
      ∀ c ∈ callees, c ∉ visiting ∧ (∀ v, StepCallPath g c v → v ∉ (c :: visiting))
  | _, _, _, _, [], _ => by intro _ hm; cases hm
  | fuel, g, visiting, sp, c :: rest, h => by
      simp only [checkStepCallListF, Bind.bind, Except.bind] at h
      cases h1 : checkStepNodeAcyclicF fuel g visiting c sp with
      | error _ => rw [h1] at h; simp at h
      | ok _ =>
          rw [h1] at h
          have p1 := checkStepNodeAcyclicF_no_path fuel g visiting c sp h1
          have p2 := checkStepCallListF_no_path fuel g visiting sp rest h
          intro x hm; rcases List.mem_cons.mp hm with rfl | hr
          · exact p1
          · exact p2 x hr
end

private theorem checkAllStepsAcyclic_sound (g : List (String × Span × List String))
    (nodes : List (String × Span × List String))
    (h : checkAllStepsAcyclic g nodes = .ok ()) :
    ∀ nm sp cs, (nm, sp, cs) ∈ nodes → ¬ StepCallPath g nm nm := by
  induction nodes with
  | nil => intro _ _ _ hm; cases hm
  | cons nd rest ih =>
      rcases nd with ⟨nm0, sp0, cs0⟩
      unfold checkAllStepsAcyclic at h; simp only [Bind.bind, Except.bind] at h
      cases h1 : checkStepNodeAcyclicF (g.length + 1) g [] nm0 sp0 with
      | error _ => rw [h1] at h; simp at h
      | ok _ =>
          rw [h1] at h
          intro nm sp cs hm
          rcases List.mem_cons.mp hm with hEq | hr
          · injection hEq with hnm _; subst hnm
            intro hcyc
            exact (checkStepNodeAcyclicF_no_path (g.length + 1) g [] nm sp0 h1).2 nm hcyc List.mem_cons_self
          · exact ih h nm sp cs hr

private theorem checkStepGraphAcyclic_sound (items : List WorldItem)
    (h : checkStepGraphAcyclic items = .ok ()) : StepGraphAcyclic items :=
  checkAllStepsAcyclic_sound (stepGraphFromItems items) (stepGraphFromItems items) h

/-! ### Pass 1 / Pass 2 Topology Preservation -/

private theorem addDeclName_topologies {env env' : ElabEnv} {nm : String} {sp : Span}
    (h : addDeclName env nm sp = .ok env') : env'.topologies = env.topologies := by
  unfold addDeclName at h; split at h
  · simp [CheckM.fail] at h
  · injection h with hEq; subst hEq; rfl

private theorem registerEnumVariants_topologies (enumNm : String) (sp : Span)
    (vs : List (String × Option DeclTy)) (env env' : ElabEnv)
    (h : registerEnumVariants enumNm sp vs env = .ok env') :
    env'.topologies = env.topologies := by
  induction vs generalizing env with
  | nil => unfold registerEnumVariants at h; injection h with hEq; subst hEq; rfl
  | cons x rest ih =>
      rcases x with ⟨vnm, mty⟩
      unfold registerEnumVariants at h; split at h
      · simp [CheckM.fail] at h
      · exact ih { env with variants := (vnm, enumNm, mty) :: env.variants } h

private theorem findTopo_wf {env : ElabEnv} {dom : String} {t : Topology}
    (hwf : TopologiesWF env) (h : env.findTopo dom = some t) : t.space.wf = true := by
  unfold ElabEnv.findTopo at h
  cases hf : env.topologies.find? (fun p => p.1 == dom) with
  | none => rw [hf] at h; cases h
  | some entry =>
      rw [hf] at h; simp only [Option.map_some, Option.some.injEq] at h; subst h
      exact hwf entry (List.mem_of_find?_eq_some hf)

def PoolsPos (env : ElabEnv) : Prop :=
  ∀ p ∈ env.pools, 0 < p.2

private theorem findPool_pos {env : ElabEnv} {dom : String} {cap : Nat}
    (hpos : PoolsPos env) (h : env.findPool dom = some cap) : 0 < cap := by
  unfold ElabEnv.findPool at h
  cases hf : env.pools.find? (fun p => p.1 == dom) with
  | none => rw [hf] at h; cases h
  | some entry =>
      rw [hf] at h; simp only [Option.map_some, Option.some.injEq] at h; subst h
      exact hpos entry (List.mem_of_find?_eq_some hf)

private theorem registerIndexDecl_wf {env env' : ElabEnv} {d : IndexDecl}
    (hwf : TopologiesWF env) (hpos : PoolsPos env)
    (h : registerIndexDecl env d = .ok env') :
    TopologiesWF env' ∧ PoolsPos env' := by
  unfold registerIndexDecl at h; simp only [Bind.bind, Except.bind] at h
  cases ha : addDeclName env d.name d.span with
  | error e => rw [ha] at h; simp at h
  | ok env1 =>
      rw [ha] at h; dsimp only at h
      have htop1 : env1.topologies = env.topologies := addDeclName_topologies ha
      have hpool1 : env1.pools = env.pools := by
        unfold addDeclName at ha; split at ha
        · simp [CheckM.fail] at ha
        · injection ha with hEq; subst hEq; rfl
      have hwf1 : TopologiesWF env1 := by intro entry hm; rw [htop1] at hm; exact hwf entry hm
      have hpos1 : PoolsPos env1 := by intro entry hm; rw [hpool1] at hm; exact hpos entry hm
      cases hk : d.kind with
      | fin n =>
          rw [hk] at h; dsimp only at h
          cases hz : (n == 0) with
          | true => rw [hz] at h; simp [CheckM.fail] at h
          | false =>
              rw [hz] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
              injection h with hEq; subst hEq
              refine ⟨?_, hpos1⟩
              intro entry hmem
              rcases List.mem_cons.mp hmem with rfl | hrest
              · simp only [SpaceKind.wf, decide_eq_true_eq]
                have hne : n ≠ 0 := by intro h0; subst h0; simp at hz
                omega
              · exact hwf1 entry hrest
      | morton2d n =>
          rw [hk] at h; dsimp only at h; split at h
          · simp [CheckM.fail] at h
          · rename_i hcond; injection h with hEq; subst hEq
            refine ⟨?_, hpos1⟩; intro entry hmem
            rcases List.mem_cons.mp hmem with rfl | hrest
            · simp only [Bool.or_eq_true, beq_iff_eq, Bool.not_eq_true'] at hcond
              have hp2 : isPow2 n = true := by
                cases hp : isPow2 n with | true => rfl | false => exact absurd (Or.inr hp) hcond
              simp [SpaceKind.wf, hp2]
            · exact hwf1 entry hrest
      | grid2d nx ny =>
          rw [hk] at h; dsimp only at h; split at h
          · simp [CheckM.fail] at h
          · rename_i hcond; injection h with hEq; subst hEq
            refine ⟨?_, hpos1⟩; intro entry hmem
            rcases List.mem_cons.mp hmem with rfl | hrest
            · simp only [Bool.or_eq_true, beq_iff_eq] at hcond
              have h1 : nx ≠ 0 := fun h0 => hcond (Or.inl h0)
              have h2 : ny ≠ 0 := fun h0 => hcond (Or.inr h0)
              simp only [SpaceKind.wf, Bool.and_eq_true, decide_eq_true_eq]; omega
            · exact hwf1 entry hrest
      | morton3d n =>
          rw [hk] at h; dsimp only at h; split at h
          · simp [CheckM.fail] at h
          · rename_i hcond; injection h with hEq; subst hEq
            refine ⟨?_, hpos1⟩; intro entry hmem
            rcases List.mem_cons.mp hmem with rfl | hrest
            · simp only [Bool.or_eq_true, beq_iff_eq, Bool.not_eq_true'] at hcond
              have hp2 : isPow2 n = true := by
                cases hp : isPow2 n with | true => rfl | false => exact absurd (Or.inr hp) hcond
              simp [SpaceKind.wf, hp2]
            · exact hwf1 entry hrest
      | grid3d nx ny nz =>
          rw [hk] at h; dsimp only at h; split at h
          · simp [CheckM.fail] at h
          · rename_i hcond; injection h with hEq; subst hEq
            refine ⟨?_, hpos1⟩; intro entry hmem
            rcases List.mem_cons.mp hmem with rfl | hrest
            · simp only [Bool.or_eq_true, beq_iff_eq] at hcond
              have h1 : nx ≠ 0 := fun h0 => hcond (Or.inl (Or.inl h0))
              have h2 : ny ≠ 0 := fun h0 => hcond (Or.inl (Or.inr h0))
              have h3 : nz ≠ 0 := fun h0 => hcond (Or.inr h0)
              simp only [SpaceKind.wf, Bool.and_eq_true, decide_eq_true_eq]; omega
            · exact hwf1 entry hrest
      | prod l r =>
          rw [hk] at h; dsimp only at h
          have hSpaceWF : ∀ dom sp,
              (match env1.findTopo dom with
               | some t => some t.space
               | none => (env1.findPool dom).map SpaceKind.fin) = some sp → sp.wf = true := by
            intro dom sp hs
            cases ht : env1.findTopo dom with
            | some t => rw [ht] at hs; injection hs with hEq; subst hEq; exact findTopo_wf hwf1 ht
            | none =>
                rw [ht] at hs
                cases hp : env1.findPool dom with
                | none => rw [hp] at hs; cases hs
                | some cap =>
                    rw [hp] at hs; simp only [Option.map_some, Option.some.injEq] at hs; subst hs
                    have hcap := findPool_pos hpos1 hp
                    simp only [SpaceKind.wf, decide_eq_true_eq]; omega
          cases hl : (match env1.findTopo l with
            | some t => some t.space
            | none => (env1.findPool l).map SpaceKind.fin) with
          | none => rw [hl] at h; simp [CheckM.fail] at h
          | some spL =>
              rw [hl] at h
              cases hr : (match env1.findTopo r with
                | some t => some t.space
                | none => (env1.findPool r).map SpaceKind.fin) with
              | none => rw [hr] at h; simp [CheckM.fail] at h
              | some spR =>
                  rw [hr] at h; dsimp only at h; injection h with hEq; subst hEq
                  refine ⟨?_, hpos1⟩; intro entry hmem
                  rcases List.mem_cons.mp hmem with rfl | hrest
                  · simp only [SpaceKind.wf, Bool.and_eq_true]
                    exact ⟨hSpaceWF l spL hl, hSpaceWF r spR hr⟩
                  · exact hwf1 entry hrest
      | neighbors b rad bm =>
          rw [hk] at h; dsimp only at h; split at h
          · simp [CheckM.fail] at h
          · injection h with hEq; subst hEq; exact ⟨hwf1, hpos1⟩

private theorem collectDeclPass1Step_wf {env env' : ElabEnv} {it : WorldItem}
    (hwf : TopologiesWF env) (hpos : PoolsPos env)
    (h : collectDeclPass1Step env it = .ok env') :
    TopologiesWF env' ∧ PoolsPos env' := by
  have addPreserve : ∀ {e1 e2 : ElabEnv} {nm sp},
      addDeclName e1 nm sp = .ok e2 → e2.topologies = e1.topologies ∧ e2.pools = e1.pools := by
    intro e1 e2 nm sp ha; unfold addDeclName at ha; split at ha
    · simp [CheckM.fail] at ha
    · injection ha with hEq; subst hEq; exact ⟨rfl, rfl⟩
  unfold collectDeclPass1Step at h
  cases it with
  | importDecl d => simp [CheckM.fail] at h
  | indexDecl d => exact registerIndexDecl_wf hwf hpos h
  | poolDecl d =>
      simp only [Bind.bind, Except.bind] at h
      cases ha : addDeclName env d.name d.span with
      | error e => rw [ha] at h; simp at h
      | ok env1 =>
          rw [ha] at h; dsimp only at h; have ⟨ht1, hp1⟩ := addPreserve ha
          cases hz : (d.maxCap == 0) with
          | true => rw [hz] at h; simp [CheckM.fail] at h
          | false =>
              rw [hz] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
              injection h with hEq; subst hEq
              have hne : d.maxCap ≠ 0 := by intro h0; rw [h0] at hz; simp at hz
              constructor
              · intro entry hm; rcases List.mem_cons.mp hm with rfl | hrest
                · simp only [SpaceKind.wf, decide_eq_true_eq]; omega
                · rw [ht1] at hrest; exact hwf entry hrest
              · intro entry hm; rcases List.mem_cons.mp hm with rfl | hrest
                · omega
                · rw [hp1] at hrest; exact hpos entry hrest
  | typeDecl d =>
      simp only [Bind.bind, Except.bind] at h
      cases ha : addDeclName env d.name d.span with
      | error e => rw [ha] at h; simp at h
      | ok env1 =>
          rw [ha] at h; dsimp only at h; have ⟨ht1, hp1⟩ := addPreserve ha
          have hwf1 : TopologiesWF env1 := fun e hm => hwf e (ht1 ▸ hm)
          have hpos1 : PoolsPos env1 := fun e hm => hpos e (hp1 ▸ hm)
          cases hb : d.body with
          | recordT fs =>
              rw [hb] at h; dsimp only at h
              cases hu : checkUniqueNames (fs.map Prod.fst) d.span "record field" with
              | error e => rw [hu] at h; simp at h
              | ok _ => rw [hu] at h; injection h with hEq; subst hEq; exact ⟨hwf1, hpos1⟩
          | enumT vs =>
              rw [hb] at h; dsimp only at h
              cases hu : checkUniqueNames (vs.map Prod.fst) d.span "enum variant" with
              | error e => rw [hu] at h; simp at h
              | ok _ =>
                  rw [hu] at h; dsimp only at h
                  have htopEq := registerEnumVariants_topologies d.name d.span vs _ env' h
                  have hpoolEq : ∀ (l : List (String × Option DeclTy)) (a b : ElabEnv),
                      registerEnumVariants d.name d.span l a = .ok b → b.pools = a.pools := by
                    intro l; induction l with
                    | nil => intro a b hr; unfold registerEnumVariants at hr; injection hr with hEq; subst hEq; rfl
                    | cons x xs ih =>
                        intro a b hr; rcases x with ⟨vnm, mty⟩
                        unfold registerEnumVariants at hr; split at hr
                        · simp [CheckM.fail] at hr
                        · exact ih { a with variants := (vnm, d.name, mty) :: a.variants } b hr
                  exact ⟨fun e hm => hwf1 e (htopEq ▸ hm), fun e hm => hpos1 e (hpoolEq vs _ env' h ▸ hm)⟩
  | clockDecl d | shapeDecl d | dynamicsDecl d | lawDecl d =>
      simp only [Bind.bind, Except.bind] at h
      cases ha : addDeclName env d.name d.span with
      | error e => rw [ha] at h; simp at h
      | ok env1 =>
          rw [ha] at h; dsimp only at h; injection h with hEq; subst hEq
          have ⟨ht1, hp1⟩ := addPreserve ha
          exact ⟨fun e hm => hwf e (ht1 ▸ hm), fun e hm => hpos e (hp1 ▸ hm)⟩
  | stepDecl d =>
      simp only [Bind.bind, Except.bind] at h
      cases ha : addDeclName env d.name d.span with
      | error e => rw [ha] at h; simp at h
      | ok env1 =>
          rw [ha] at h; dsimp only at h
          cases hu : checkUniqueNames (d.params.map Prod.fst) d.span "step parameter" with
          | error e => rw [hu] at h; simp at h
          | ok _ =>
              rw [hu] at h; dsimp only at h; injection h with hEq; subst hEq
              have ⟨ht1, hp1⟩ := addPreserve ha
              exact ⟨fun e hm => hwf e (ht1 ▸ hm), fun e hm => hpos e (hp1 ▸ hm)⟩
  | cortexDecl d =>
      simp only [Bind.bind, Except.bind] at h
      cases ha : addDeclName env d.name d.span with
      | error e => rw [ha] at h; simp at h
      | ok env1 =>
          rw [ha] at h; dsimp only at h; split at h
          · simp [CheckM.fail] at h
          · injection h with hEq; subst hEq
            have ⟨ht1, hp1⟩ := addPreserve ha
            exact ⟨fun e hm => hwf e (ht1 ▸ hm), fun e hm => hpos e (hp1 ▸ hm)⟩
  | probeDecl d | tuneDecl d | bundleDecl d | testDecl d =>
      have ⟨ht1, hp1⟩ := addPreserve h
      exact ⟨fun e hm => hwf e (ht1 ▸ hm), fun e hm => hpos e (hp1 ▸ hm)⟩
  | fieldDecl _ | channelDecl _ | entityDecl _ | htableDecl _ =>
      injection h with hEq; subst hEq; exact ⟨hwf, hpos⟩

private theorem collectDeclsPass1Aux_wf (items : List WorldItem) (acc env : ElabEnv)
    (hwf : TopologiesWF acc) (hpos : PoolsPos acc)
    (h : collectDeclsPass1Aux acc items = .ok env) : TopologiesWF env := by
  induction items generalizing acc with
  | nil => unfold collectDeclsPass1Aux at h; injection h with hEq; subst hEq; exact hwf
  | cons it rest ih =>
      unfold collectDeclsPass1Aux at h; simp only [Bind.bind, Except.bind] at h
      cases hs : collectDeclPass1Step acc it with
      | error e => rw [hs] at h; simp at h
      | ok acc' =>
          rw [hs] at h; dsimp only at h
          have ⟨hwf', hpos'⟩ := collectDeclPass1Step_wf hwf hpos hs
          exact ih acc' hwf' hpos' h

private theorem collectDeclsPass1_wf (items : List WorldItem) (env : ElabEnv)
    (h : collectDeclsPass1 items = .ok env) : TopologiesWF env :=
  collectDeclsPass1Aux_wf items {} env (fun _ hm => by cases hm) (fun _ hm => by cases hm) h

private theorem collectDeclPass2Step_preserves_topologies (wc : List (String × List String))
    (env env' : ElabEnv) (it : WorldItem)
    (h : collectDeclPass2Step wc env it = .ok env') : env'.topologies = env.topologies := by
  unfold collectDeclPass2Step at h
  cases it with
  | typeDecl d =>
      dsimp only at h
      cases hb : d.body with
      | enumT vs =>
          rw [hb] at h; simp only [Bind.bind, Except.bind] at h
          cases hc : checkOptTysValid env d.span vs with
          | error e => rw [hc] at h; simp at h
          | ok _ => rw [hc] at h; injection h with hEq; subst hEq; rfl
      | recordT fs =>
          rw [hb] at h; simp only [Bind.bind, Except.bind] at h
          cases hc : checkNamedTysValid env d.span fs with
          | error e => rw [hc] at h; simp at h
          | ok _ => rw [hc] at h; injection h with hEq; subst hEq; rfl
  | fieldDecl d =>
      dsimp only at h; simp only [Bind.bind, Except.bind] at h
      cases ha : addDeclName env d.name d.span with
      | error e => rw [ha] at h; simp at h
      | ok env1 =>
          rw [ha] at h; dsimp only at h; split at h
          · simp [CheckM.fail] at h
          · cases ht : checkDeclTyValid env1 d.span d.ty with
            | error e => rw [ht] at h; simp at h
            | ok _ =>
                rw [ht] at h; dsimp only at h
                cases hi : checkFieldInit env1 d with
                | error e => rw [hi] at h; simp at h
                | ok _ =>
                    rw [hi] at h; dsimp only at h
                    cases hc : resolveStateClk env1 wc d.name d.clk d.span with
                    | error e => rw [hc] at h; simp at h
                    | ok _ => rw [hc] at h; injection h with hEq; subst hEq; dsimp only; exact addDeclName_topologies ha
  | entityDecl d =>
      dsimp only at h; simp only [Bind.bind, Except.bind] at h
      cases ha : addDeclName env d.name d.span with
      | error e => rw [ha] at h; simp at h
      | ok env1 =>
          rw [ha] at h; dsimp only at h; split at h
          · simp [CheckM.fail] at h
          · cases hu : checkUniqueNames (d.fields.map Prod.fst) d.span "entity field" with
            | error e => rw [hu] at h; simp at h
            | ok _ =>
                rw [hu] at h; dsimp only at h
                cases hfs : checkNamedTysValid env1 d.span d.fields with
                | error e => rw [hfs] at h; simp at h
                | ok _ =>
                    rw [hfs] at h; dsimp only at h
                    cases hc : resolveStateClk env1 wc d.name d.clk d.span with
                    | error e => rw [hc] at h; simp at h
                    | ok _ => rw [hc] at h; injection h with hEq; subst hEq; dsimp only; exact addDeclName_topologies ha
  | htableDecl d =>
      dsimp only at h; simp only [Bind.bind, Except.bind] at h
      cases ha : addDeclName env d.name d.span with
      | error e => rw [ha] at h; simp at h
      | ok env1 =>
          rw [ha] at h; dsimp only at h; split at h
          · simp [CheckM.fail] at h
          · cases hk : checkDeclTyValid env1 d.span d.keyTy with
            | error e => rw [hk] at h; simp at h
            | ok _ =>
                rw [hk] at h; dsimp only at h
                cases hv : checkDeclTyValid env1 d.span d.valTy with
                | error e => rw [hv] at h; simp at h
                | ok _ =>
                    rw [hv] at h; dsimp only at h
                    cases hc : resolveStateClk env1 wc d.name d.clk d.span with
                    | error e => rw [hc] at h; simp at h
                    | ok _ => rw [hc] at h; injection h with hEq; subst hEq; dsimp only; exact addDeclName_topologies ha
  | channelDecl d =>
      dsimp only at h; simp only [Bind.bind, Except.bind] at h
      cases ha : addDeclName env d.name d.span with
      | error e => rw [ha] at h; simp at h
      | ok env1 =>
          rw [ha] at h; dsimp only at h; split at h
          · simp [CheckM.fail] at h
          · cases ht : checkDeclTyValid env1 d.span d.ty with
            | error e => rw [ht] at h; simp at h
            | ok _ => rw [ht] at h; injection h with hEq; subst hEq; dsimp only; exact addDeclName_topologies ha
  | shapeDecl d =>
      dsimp only at h; simp only [Bind.bind, Except.bind] at h
      cases h1 : checkDeclTyValid env d.span d.paramTy with
      | error e => rw [h1] at h; simp at h
      | ok _ =>
          rw [h1] at h; dsimp only at h
          cases h2 : checkDeclTyValid env d.span d.retTy with
          | error e => rw [h2] at h; simp at h
          | ok _ => rw [h2] at h; injection h with hEq; subst hEq; rfl
  | stepDecl d =>
      dsimp only at h; simp only [Bind.bind, Except.bind] at h
      cases h1 : checkNamedTysValid env d.span d.params with
      | error e => rw [h1] at h; simp at h
      | ok _ =>
          rw [h1] at h; dsimp only at h
          cases h2 : checkDeclTyValid env d.span d.retTy with
          | error e => rw [h2] at h; simp at h
          | ok _ => rw [h2] at h; injection h with hEq; subst hEq; rfl
  | cortexDecl _ =>
      dsimp only at h; injection h with hEq; subst hEq; rfl
  | bundleDecl d =>
      dsimp only at h; split at h
      · simp [CheckM.fail] at h
      · split at h
        · simp [CheckM.fail] at h
        · injection h with hEq; subst hEq; rfl
  | tuneDecl d =>
      dsimp only at h; simp only [Bind.bind, Except.bind] at h
      cases h1 : checkTuneEntriesValid env d.span d.entries with
      | error e => rw [h1] at h; simp at h
      | ok _ => rw [h1] at h; injection h with hEq; subst hEq; rfl
  | _ => dsimp only at h; injection h with hEq; subst hEq; rfl

private theorem collectDeclsPass2_preserves_topologies (wc : List (String × List String))
    (env0 : ElabEnv) (items : List WorldItem) (env : ElabEnv)
    (h : collectDeclsPass2 wc env0 items = .ok env) :
    env.topologies = env0.topologies := by
  induction items generalizing env0 with
  | nil => unfold collectDeclsPass2 at h; injection h with hEq; subst hEq; rfl
  | cons it rest ih =>
      unfold collectDeclsPass2 at h; simp only [Bind.bind, Except.bind] at h
      cases hs : collectDeclPass2Step wc env0 it with
      | error e => rw [hs] at h; simp at h
      | ok env1 =>
          rw [hs] at h; dsimp only at h
          rw [ih env1 h, collectDeclPass2Step_preserves_topologies wc env0 env1 it hs]

/-! ### Expression Elaboration Soundness (Zero Sorry, Full Strength) -/

private theorem checkTypeGraphAcyclic_sound (items : List WorldItem)
    (h : checkTypeGraphAcyclic items = .ok ()) : TypeGraphAcyclic items :=
  checkAllStepsAcyclic_sound (typeGraphFromItems items) (typeGraphFromItems items) h

private theorem checkClockGraphAcyclic_sound (items : List WorldItem)
    (h : checkClockGraphAcyclic items = .ok ()) : ClockGraphAcyclic items :=
  checkAllStepsAcyclic_sound (clockGraphFromItems items) (clockGraphFromItems items) h

private theorem clock_compat_always (c : ClockId) : ClockId.compat c .always = true := by
  cases c <;> rfl

set_option maxHeartbeats 1600000 in
mutual
private theorem checkExpr_sound (env : ElabEnv) (ctx : LocalCtx) (expectedTy : DeclTy)
    (e : DeclExpr) (te : TypedExpr)
    (h : checkExpr env ctx expectedTy e = .ok te) :
    ExprSound env ctx te ∧ te.ty = expectedTy ∧ te.scope = ctx.curScope ∧
    ClockId.compat ctx.curClk te.clk = true := by
  unfold checkExpr at h
  cases e with
  | lit sp n =>
      dsimp only at h
      cases hnum : expectedTy.isNumeric with
      | false => rw [hnum] at h; simp [CheckM.fail] at h
      | true =>
          rw [hnum] at h; simp only [↓reduceIte] at h
          injection h with hEq; subst hEq
          exact ⟨⟨hnum, rfl, rfl⟩, rfl, rfl, clock_compat_always _⟩
  | vec3Lit sp x y z =>
      dsimp only at h
      cases expectedTy with
      | vec3 inner =>
          dsimp only at h
          cases hnum : inner.isNumeric with
          | false => rw [hnum] at h; simp [CheckM.fail] at h
          | true =>
              rw [hnum] at h; simp only [↓reduceIte] at h
              obtain ⟨tx, hx, h⟩ := bind_ok h
              obtain ⟨_, hrx, h⟩ := bind_ok h
              obtain ⟨ty', hy, h⟩ := bind_ok h
              obtain ⟨_, hry, h⟩ := bind_ok h
              obtain ⟨tz, hz, h⟩ := bind_ok h
              obtain ⟨_, hrz, h⟩ := bind_ok h
              obtain ⟨c1, hc1, h⟩ := bind_ok h
              obtain ⟨c2, hc2, h⟩ := bind_ok h
              obtain ⟨_, hc3, h⟩ := bind_ok h
              injection h with hEq; subst hEq
              have ⟨sx, txEq, _, _⟩ := checkExpr_sound env ctx inner x tx hx
              have ⟨sy, tyEq, _, _⟩ := checkExpr_sound env ctx inner y ty' hy
              have ⟨sz, tzEq, _, _⟩ := checkExpr_sound env ctx inner z tz hz
              have ⟨hxy, hxz, hyz⟩ := checkClockCompat_join3 hc1 hc2
              exact ⟨⟨hnum, txEq, tyEq, tzEq, rfl, checkClockCompat_compat hc3,
                      hxy, hxz, hyz, requireScalar_eq hrx, requireScalar_eq hry, requireScalar_eq hrz,
                      sx, sy, sz⟩, rfl, rfl, checkClockCompat_compat hc3⟩
      | _ => simp [CheckM.fail] at h
  | ifE sp cond thn els =>
      dsimp only at h
      obtain ⟨tc, hc0, h⟩ := bind_ok h
      obtain ⟨_, hrc, h⟩ := bind_ok h
      obtain ⟨tt, ht, h⟩ := bind_ok h
      obtain ⟨_, hrt, h⟩ := bind_ok h
      obtain ⟨te', he, h⟩ := bind_ok h
      obtain ⟨_, hre, h⟩ := bind_ok h
      obtain ⟨c1, hc1, h⟩ := bind_ok h
      obtain ⟨c2, hc2, h⟩ := bind_ok h
      obtain ⟨_, hc3, h⟩ := bind_ok h
      injection h with hEq; subst hEq
      have ⟨sc, hct, _, _⟩ := checkExpr_sound env ctx .bool cond tc hc0
      have ⟨st, htt, _, _⟩ := checkExpr_sound env ctx expectedTy thn tt ht
      have ⟨se, het, _, _⟩ := checkExpr_sound env ctx expectedTy els te' he
      exact ⟨⟨rfl, checkClockCompat_compat hc3, hct, htt, het,
              requireScalar_eq hrc, requireScalar_eq hrt, requireScalar_eq hre, sc, st, se⟩,
             rfl, rfl, checkClockCompat_compat hc3⟩
  | letE sp x v b =>
      dsimp only at h
      obtain ⟨tv, hv, h⟩ := bind_ok h
      obtain ⟨ctx', hbd, h⟩ := bind_ok h
      obtain ⟨tb, hb, h⟩ := bind_ok h
      obtain ⟨c, hc1, h⟩ := bind_ok h
      obtain ⟨_, hc2, h⟩ := bind_ok h
      injection h with hEq; subst hEq
      have ⟨sv, _, _⟩ := inferExpr_sound env ctx v tv hv
      have ⟨sb, hbt, _, _⟩ := checkExpr_sound env ctx' expectedTy b tb hb
      have ⟨hctxEq, hne⟩ := (bindLocalChecked_preserves hbd).2.2.2.2.2.1 rfl
      rw [hctxEq] at sb
      exact ⟨⟨rfl, checkClockCompat_compat hc2, hbt, hne, sv, sb⟩,
             rfl, rfl, checkClockCompat_compat hc2⟩
  | matchE sp scrut arms =>
      dsimp only at h
      cases arms with
      | nil => simp [CheckM.fail] at h
      | cons a0 arest =>
          obtain ⟨ts, hs, h⟩ := bind_ok h
          obtain ⟨_, hrs, h⟩ := bind_ok h
          obtain ⟨⟨tarms, armsClk⟩, ha, h⟩ := bind_ok h
          cases hexh : patsExhaustive env ts.ty (tarms.map Prod.fst) with
          | false => rw [hexh] at h; simp [CheckM.fail] at h
          | true =>
              rw [hexh] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
              obtain ⟨c, hc1, h⟩ := bind_ok h
              obtain ⟨_, hc2, h⟩ := bind_ok h
              injection h with hEq; subst hEq
              have ⟨ss, _, _⟩ := inferExpr_sound env ctx scrut ts hs
              have har := checkMatchArmsRest_sound env ctx ts.ty ts.clk (exprStateDeps ctx ts) sp expectedTy (a0 :: arest) tarms armsClk ha
              exact ⟨⟨rfl, checkClockCompat_compat hc2, requireScalar_eq hrs, ss, hexh, har⟩,
                     rfl, rfl, checkClockCompat_compat hc2⟩
  | repeatE sp k acc init body =>
      dsimp only at h
      cases hk : (k == 0) with
      | true => rw [hk] at h; simp [CheckM.fail] at h
      | false =>
          rw [hk] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
          have hkPos : 0 < k := by
            have : k ≠ 0 := fun h0 => by rw [h0] at hk; simp at hk
            omega
          obtain ⟨ti, hi, h⟩ := bind_ok h
          obtain ⟨_, hri, h⟩ := bind_ok h
          obtain ⟨ctx', hbd, h⟩ := bind_ok h
          obtain ⟨tb, hb, h⟩ := bind_ok h
          obtain ⟨_, hrb, h⟩ := bind_ok h
          obtain ⟨c, hc1, h⟩ := bind_ok h
          obtain ⟨_, hc2, h⟩ := bind_ok h
          injection h with hEq; subst hEq
          have ⟨si, hti, _, _⟩ := checkExpr_sound env ctx expectedTy init ti hi
          have ⟨sb, htb, _, _⟩ := checkExpr_sound env ctx' expectedTy body tb hb
          have ⟨hctxEq, hne⟩ := (bindLocalChecked_preserves hbd).2.2.2.2.2.1 rfl
          have hrb' := requireScalar_eq hrb
          rw [hctxEq] at sb hrb'
          exact ⟨⟨rfl, checkClockCompat_compat hc2, hkPos, hti, htb, hne,
                  requireScalar_eq hri, si, hrb', sb⟩, rfl, rfl, checkClockCompat_compat hc2⟩
  | foldE sp v dom acc init body =>
      dsimp only at h
      cases hd : env.hasDom dom with
      | false => rw [hd] at h; simp [CheckM.fail] at h
      | true =>
          rw [hd] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
          obtain ⟨ti, hi, h⟩ := bind_ok h
          obtain ⟨_, hri, h⟩ := bind_ok h
          obtain ⟨ctx1, hbd1, h⟩ := bind_ok h
          obtain ⟨ctx', hbd2, h⟩ := bind_ok h
          obtain ⟨tb, hb, h⟩ := bind_ok h
          obtain ⟨_, hrb, h⟩ := bind_ok h
          obtain ⟨c, hc1, h⟩ := bind_ok h
          obtain ⟨_, hc2, h⟩ := bind_ok h
          injection h with hEq; subst hEq
          have ⟨si, hti, _, _⟩ := checkExpr_sound env ctx expectedTy init ti hi
          have ⟨sb, htb, _, _⟩ := checkExpr_sound env ctx' expectedTy body tb hb
          have hp1 := bindLocalChecked_preserves hbd1
          have ⟨hctx1, hnev⟩ := hp1.2.2.2.2.2.1 rfl
          have ⟨hctx2, hnea⟩ := (bindLocalChecked_preserves hbd2).2.2.2.2.2.1 rfl
          have hrb' := requireScalar_eq hrb
          rw [hctx2, hctx1] at sb hrb'
          have hneBoth : ∀ a, ctx.curScope = .agent a → v ≠ a ∧ acc ≠ a := by
            intro a hsc
            exact ⟨hnev a hsc, hnea a (by rw [hp1.2.1, hsc])⟩
          exact ⟨⟨rfl, checkClockCompat_compat hc2, hd, hti, htb, hneBoth,
                  requireScalar_eq hri, si, hrb', sb⟩, rfl, rfl, checkClockCompat_compat hc2⟩
  | unop sp op a =>
      dsimp only at h
      cases op with
      | neg =>
          dsimp only at h
          cases hcond : negValidForTy expectedTy with
          | false => rw [hcond] at h; simp [CheckM.fail] at h
          | true =>
              rw [hcond] at h; simp only [↓reduceIte] at h
              obtain ⟨ta, ha, h⟩ := bind_ok h
              obtain ⟨_, hra, h⟩ := bind_ok h
              obtain ⟨_, hc, h⟩ := bind_ok h
              injection h with hEq; subst hEq
              have ⟨sa, hta, _, _⟩ := checkExpr_sound env ctx expectedTy a ta ha
              exact ⟨⟨rfl, checkClockCompat_compat hc, requireScalar_eq hra, hta.symm, hta ▸ hcond, sa⟩,
                     rfl, rfl, checkClockCompat_compat hc⟩
      | bitNot =>
          dsimp only at h
          cases hcond : bitNotValidForTy expectedTy with
          | false => rw [hcond] at h; simp [CheckM.fail] at h
          | true =>
              rw [hcond] at h; simp only [↓reduceIte] at h
              obtain ⟨ta, ha, h⟩ := bind_ok h
              obtain ⟨_, hra, h⟩ := bind_ok h
              obtain ⟨_, hc, h⟩ := bind_ok h
              injection h with hEq; subst hEq
              have ⟨sa, hta, _, _⟩ := checkExpr_sound env ctx expectedTy a ta ha
              exact ⟨⟨rfl, checkClockCompat_compat hc, requireScalar_eq hra, hta.symm, hta ▸ hcond, sa⟩,
                     rfl, rfl, checkClockCompat_compat hc⟩
      | hold =>
          dsimp only at h
          split at h
          · simp [CheckM.fail] at h
          · rename_i hnp
            have hpure : ctx.pureOnly = false := by cases hb : ctx.pureOnly <;> simp [hb] at hnp ⊢
            obtain ⟨ta, ha, h⟩ := bind_ok h
            obtain ⟨_, hra, h⟩ := bind_ok h
            injection h with hEq; subst hEq
            have ⟨sa, hta, _, _⟩ := checkExpr_sound env { ctx with curClk := .always, allowMutate := false } expectedTy a ta ha
            exact ⟨⟨rfl, clock_compat_always _, requireScalar_eq hra, hpure, rfl, hta.symm, sa⟩,
                   rfl, rfl, clock_compat_always _⟩
      | not =>
          dsimp only at h
          cases hne : (expectedTy != .bool) with
          | true => rw [hne] at h; simp [CheckM.fail] at h
          | false =>
              rw [hne] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
              have htyBool : expectedTy = .bool := by
                cases hb : (expectedTy == .bool) with
                | true => exact declTy_beq_eq hb
                | false => simp [bne, hb] at hne
              obtain ⟨ta, ha, h⟩ := bind_ok h
              obtain ⟨_, hra, h⟩ := bind_ok h
              obtain ⟨_, hc, h⟩ := bind_ok h
              injection h with hEq; subst hEq
              have ⟨sa, hta, _, _⟩ := checkExpr_sound env ctx .bool a ta ha
              exact ⟨⟨rfl, checkClockCompat_compat hc, requireScalar_eq hra, hta, rfl, sa⟩,
                     htyBool.symm, rfl, checkClockCompat_compat hc⟩
      | prev =>
          dsimp only at h
          split at h
          · simp [CheckM.fail] at h
          · rename_i hnp
            have hpure : ctx.pureOnly = false := by cases hb : ctx.pureOnly <;> simp [hb] at hnp ⊢
            obtain ⟨ta, ha, h⟩ := bind_ok h
            cases hsb : isStateBackedTypedExpr ctx ta with
            | false => rw [hsb] at h; simp [CheckM.fail] at h
            | true =>
                rw [hsb] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                obtain ⟨_, hra, h⟩ := bind_ok h
                obtain ⟨_, hc, h⟩ := bind_ok h
                injection h with hEq; subst hEq
                have ⟨sa, hta, _, _⟩ := checkExpr_sound env { ctx with allowMutate := false } expectedTy a ta ha
                exact ⟨⟨rfl, checkClockCompat_compat hc, requireScalar_eq hra, hpure, hta.symm, hsb, sa⟩,
                       rfl, rfl, checkClockCompat_compat hc⟩
  | binop sp op a b =>
      dsimp only at h
      cases hpres : (op.preservesTy && (binopResultTy op expectedTy == some expectedTy)) with
      | true =>
          rw [hpres] at h; simp only [↓reduceIte] at h
          have hbr : binopResultTy op expectedTy = some expectedTy :=
            option_declTy_beq_eq (Bool.and_eq_true _ _ |>.mp hpres).2
          have hnotSh : op.isShift = false := by
            have hp := (Bool.and_eq_true _ _ |>.mp hpres).1
            cases op <;> simp [DeclBinOp.preservesTy, DeclBinOp.isShift] at hp ⊢
          obtain ⟨ta, ha, h⟩ := bind_ok h
          obtain ⟨_, hra, h⟩ := bind_ok h
          obtain ⟨tb, hb, h⟩ := bind_ok h
          obtain ⟨_, hrb, h⟩ := bind_ok h
          obtain ⟨c, hc1, h⟩ := bind_ok h
          obtain ⟨_, hc2, h⟩ := bind_ok h
          injection h with hEq; subst hEq
          have ⟨sa, hta, _, _⟩ := checkExpr_sound env ctx expectedTy a ta ha
          have ⟨sb, htb, _, _⟩ := checkExpr_sound env ctx expectedTy b tb hb
          exact ⟨⟨rfl, checkClockCompat_compat hc2, checkClockCompat_compat hc1,
                  hta.symm ▸ hbr, by simp [hnotSh, hta, htb],
                  requireScalar_eq hra, requireScalar_eq hrb, sa, sb⟩,
                 rfl, rfl, checkClockCompat_compat hc2⟩
      | false =>
          rw [hpres] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
          cases hsh : (op.isShift && (binopResultTy op expectedTy == some expectedTy)) with
          | true =>
              rw [hsh] at h; simp only [↓reduceIte] at h
              have hbr : binopResultTy op expectedTy = some expectedTy :=
                option_declTy_beq_eq (Bool.and_eq_true _ _ |>.mp hsh).2
              have hisSh : op.isShift = true := (Bool.and_eq_true _ _ |>.mp hsh).1
              obtain ⟨ta, ha, h⟩ := bind_ok h
              obtain ⟨_, hra, h⟩ := bind_ok h
              obtain ⟨tb, hb, h⟩ := bind_ok h
              obtain ⟨_, hrb, h⟩ := bind_ok h
              cases hnum : tb.ty.isNumeric with
              | false => rw [hnum] at h; simp [CheckM.fail] at h
              | true =>
                  rw [hnum] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                  obtain ⟨c, hc1, h⟩ := bind_ok h
                  obtain ⟨_, hc2, h⟩ := bind_ok h
                  injection h with hEq; subst hEq
                  have ⟨sa, hta, _, _⟩ := checkExpr_sound env ctx expectedTy a ta ha
                  have ⟨sb, _, _⟩ := inferExpr_sound env ctx b tb hb
                  exact ⟨⟨rfl, checkClockCompat_compat hc2, checkClockCompat_compat hc1,
                          hta.symm ▸ hbr, by simp [hisSh, hnum],
                          requireScalar_eq hra, requireScalar_eq hrb, sa, sb⟩,
                         rfl, rfl, checkClockCompat_compat hc2⟩
          | false =>
              rw [hsh] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
              obtain ⟨te', hinf, h⟩ := bind_ok h
              cases hty : (te'.ty == expectedTy) with
              | false => rw [hty] at h; simp [CheckM.fail] at h
              | true =>
                  rw [hty] at h; simp only [↓reduceIte] at h
                  injection h with hEq; subst hEq
                  have ⟨s, hsc, hck⟩ := inferExpr_sound env ctx (.binop sp op a b) te' hinf
                  exact ⟨s, declTy_beq_eq hty, hsc, hck⟩
  | boolLit _ _ | strLit _ _ | var _ _ | fieldGet _ _ _ | indexGet _ _ _ | indexGet2 _ _ _ _
  | entityField _ _ _ _ | entityField2 _ _ _ _ _ | sliceAll _ _ _ | forExpr _ _ _ _
  | soacMap _ _ _ _ | soacReduce _ _ _ _ | soacScan _ _ _ _ | soacScatter _ _ _ _ _ | call _ _ _ =>
      dsimp only at h
      obtain ⟨te', hinf, h⟩ := bind_ok h
      cases hty : (te'.ty == expectedTy) with
      | false => rw [hty] at h; simp [CheckM.fail] at h
      | true =>
          rw [hty] at h; simp only [↓reduceIte] at h
          injection h with hEq; subst hEq
          have ⟨s, hsc, hck⟩ := inferExpr_sound env ctx _ te' hinf
          exact ⟨s, declTy_beq_eq hty, hsc, hck⟩
termination_by sizeOf e * 4 + 3

private theorem inferExpr_sound (env : ElabEnv) (ctx : LocalCtx) (e : DeclExpr) (te : TypedExpr)
    (h : inferExpr env ctx e = .ok te) :
    ExprSound env ctx te ∧ te.scope = ctx.curScope ∧ ClockId.compat ctx.curClk te.clk = true := by
  unfold inferExpr at h
  cases e with
  | lit sp n =>
      injection h with hEq; subst hEq
      exact ⟨⟨rfl, rfl, rfl⟩, rfl, clock_compat_always _⟩
  | boolLit sp b =>
      injection h with hEq; subst hEq
      exact ⟨⟨rfl, rfl⟩, rfl, clock_compat_always _⟩
  | strLit sp s =>
      injection h with hEq; subst hEq
      exact ⟨⟨rfl, rfl⟩, rfl, clock_compat_always _⟩
  | var sp x =>
      dsimp only at h
      cases hloc : ctx.findLocal x with
      | some lv =>
          rw [hloc] at h; dsimp only at h
          obtain ⟨_, hc, h⟩ := bind_ok h
          injection h with hEq; subst hEq
          exact ⟨⟨checkClockCompat_compat hc, rfl, Or.inl ⟨lv, hloc, rfl, rfl⟩⟩,
                 rfl, checkClockCompat_compat hc⟩
      | none =>
          rw [hloc] at h; dsimp only at h
          cases hv : env.findVariant x with
          | some pr =>
              rcases pr with ⟨enm, mp⟩; rw [hv] at h
              cases mp with
              | none =>
                  injection h with hEq; subst hEq
                  exact ⟨⟨clock_compat_always _, rfl, Or.inr (Or.inl ⟨enm, hv, rfl, rfl⟩)⟩,
                         rfl, clock_compat_always _⟩
              | some _ => simp [CheckM.fail] at h
          | none =>
              rw [hv] at h; dsimp only at h
              cases hal : (ctx.allowLaws && env.laws.contains x) with
              | false => rw [hal] at h; simp [CheckM.fail] at h
              | true =>
                  rw [hal] at h; simp only [↓reduceIte] at h
                  injection h with hEq; subst hEq
                  have ⟨h1, h2⟩ := Bool.and_eq_true _ _ |>.mp hal
                  exact ⟨⟨clock_compat_always _, rfl, Or.inr (Or.inr ⟨h1, h2, rfl, rfl⟩)⟩,
                         rfl, clock_compat_always _⟩
  | vec3Lit sp x y z =>
      dsimp only at h
      obtain ⟨tx, hx, h⟩ := bind_ok h
      obtain ⟨_, hrx, h⟩ := bind_ok h
      cases hnum : tx.ty.isNumeric with
      | false => rw [hnum] at h; simp [CheckM.fail] at h
      | true =>
          rw [hnum] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
          obtain ⟨ty', hy, h⟩ := bind_ok h
          obtain ⟨_, hry, h⟩ := bind_ok h
          obtain ⟨tz, hz, h⟩ := bind_ok h
          obtain ⟨_, hrz, h⟩ := bind_ok h
          obtain ⟨c1, hc1, h⟩ := bind_ok h
          obtain ⟨c2, hc2, h⟩ := bind_ok h
          obtain ⟨_, hc3, h⟩ := bind_ok h
          injection h with hEq; subst hEq
          have ⟨sx, _, _⟩ := inferExpr_sound env ctx x tx hx
          have ⟨sy, tyEq, _, _⟩ := checkExpr_sound env ctx tx.ty y ty' hy
          have ⟨sz, tzEq, _, _⟩ := checkExpr_sound env ctx tx.ty z tz hz
          have ⟨hxy, hxz, hyz⟩ := checkClockCompat_join3 hc1 hc2
          exact ⟨⟨hnum, rfl, tyEq, tzEq, rfl, checkClockCompat_compat hc3,
                  hxy, hxz, hyz, requireScalar_eq hrx, requireScalar_eq hry, requireScalar_eq hrz,
                  sx, sy, sz⟩, rfl, checkClockCompat_compat hc3⟩
  | unop sp op a =>
      dsimp only at h
      cases op with
      | hold =>
          dsimp only at h
          split at h
          · simp [CheckM.fail] at h
          · rename_i hnp
            have hpure : ctx.pureOnly = false := by cases hb : ctx.pureOnly <;> simp [hb] at hnp ⊢
            obtain ⟨ta, ha, h⟩ := bind_ok h
            obtain ⟨_, hra, h⟩ := bind_ok h
            injection h with hEq; subst hEq
            have ⟨sa, _, _⟩ := inferExpr_sound env { ctx with curClk := .always, allowMutate := false } a ta ha
            exact ⟨⟨rfl, clock_compat_always _, requireScalar_eq hra, hpure, rfl, rfl, sa⟩,
                   rfl, clock_compat_always _⟩
      | prev =>
          dsimp only at h
          split at h
          · simp [CheckM.fail] at h
          · rename_i hnp
            have hpure : ctx.pureOnly = false := by cases hb : ctx.pureOnly <;> simp [hb] at hnp ⊢
            obtain ⟨ta, ha, h⟩ := bind_ok h
            cases hsb : isStateBackedTypedExpr ctx ta with
            | false => rw [hsb] at h; simp [CheckM.fail] at h
            | true =>
                rw [hsb] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                obtain ⟨_, hra, h⟩ := bind_ok h
                obtain ⟨_, hc, h⟩ := bind_ok h
                injection h with hEq; subst hEq
                have ⟨sa, _, _⟩ := inferExpr_sound env { ctx with allowMutate := false } a ta ha
                exact ⟨⟨rfl, checkClockCompat_compat hc, requireScalar_eq hra, hpure, rfl, hsb, sa⟩,
                       rfl, checkClockCompat_compat hc⟩
      | not =>
          dsimp only at h
          obtain ⟨ta, ha, h⟩ := bind_ok h
          obtain ⟨_, hra, h⟩ := bind_ok h
          obtain ⟨_, hc, h⟩ := bind_ok h
          injection h with hEq; subst hEq
          have ⟨sa, hta, _, _⟩ := checkExpr_sound env ctx .bool a ta ha
          exact ⟨⟨rfl, checkClockCompat_compat hc, requireScalar_eq hra, hta, rfl, sa⟩,
                 rfl, checkClockCompat_compat hc⟩
      | neg =>
          dsimp only at h
          obtain ⟨ta, ha, h⟩ := bind_ok h
          obtain ⟨_, hra, h⟩ := bind_ok h
          cases hcond : negValidForTy ta.ty with
          | false => rw [hcond] at h; simp [CheckM.fail] at h
          | true =>
              rw [hcond] at h; simp only [↓reduceIte] at h
              obtain ⟨_, hc, h⟩ := bind_ok h
              injection h with hEq; subst hEq
              have ⟨sa, _, _⟩ := inferExpr_sound env ctx a ta ha
              exact ⟨⟨rfl, checkClockCompat_compat hc, requireScalar_eq hra, rfl, hcond, sa⟩,
                     rfl, checkClockCompat_compat hc⟩
      | bitNot =>
          dsimp only at h
          obtain ⟨ta, ha, h⟩ := bind_ok h
          obtain ⟨_, hra, h⟩ := bind_ok h
          cases hcond : bitNotValidForTy ta.ty with
          | false => rw [hcond] at h; simp [CheckM.fail] at h
          | true =>
              rw [hcond] at h; simp only [↓reduceIte] at h
              obtain ⟨_, hc, h⟩ := bind_ok h
              injection h with hEq; subst hEq
              have ⟨sa, _, _⟩ := inferExpr_sound env ctx a ta ha
              exact ⟨⟨rfl, checkClockCompat_compat hc, requireScalar_eq hra, rfl, hcond, sa⟩,
                     rfl, checkClockCompat_compat hc⟩
  | binop sp op a b =>
      dsimp only at h
      cases hsh : op.isShift with
      | true =>
          rw [hsh] at h; simp only [↓reduceIte] at h
          obtain ⟨ta, ha, h⟩ := bind_ok h
          obtain ⟨_, hra, h⟩ := bind_ok h
          obtain ⟨tb, hb, h⟩ := bind_ok h
          obtain ⟨_, hrb, h⟩ := bind_ok h
          cases hnum : tb.ty.isNumeric with
          | false => rw [hnum] at h; simp [CheckM.fail] at h
          | true =>
              rw [hnum] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
              obtain ⟨c, hc1, h⟩ := bind_ok h
              obtain ⟨_, hc2, h⟩ := bind_ok h
              cases hbr : binopResultTy op ta.ty with
              | none => rw [hbr] at h; simp [CheckM.fail] at h
              | some resTy =>
                  rw [hbr] at h; injection h with hEq; subst hEq
                  have ⟨sa, _, _⟩ := inferExpr_sound env ctx a ta ha
                  have ⟨sb, _, _⟩ := inferExpr_sound env ctx b tb hb
                  exact ⟨⟨rfl, checkClockCompat_compat hc2, checkClockCompat_compat hc1,
                          hbr, by simp [hsh, hnum],
                          requireScalar_eq hra, requireScalar_eq hrb, sa, sb⟩,
                         rfl, checkClockCompat_compat hc2⟩
      | false =>
          rw [hsh] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
          obtain ⟨⟨ta, tb⟩, hp, h⟩ := bind_ok h
          obtain ⟨_, hra, h⟩ := bind_ok h
          obtain ⟨_, hrb, h⟩ := bind_ok h
          obtain ⟨c, hc1, h⟩ := bind_ok h
          obtain ⟨_, hc2, h⟩ := bind_ok h
          cases hbr : binopResultTy op ta.ty with
          | none => rw [hbr] at h; simp [CheckM.fail] at h
          | some resTy =>
              rw [hbr] at h; injection h with hEq; subst hEq
              have ⟨sa, sb, htyEq⟩ := inferLitPair_sound env ctx a b ta tb hp
              exact ⟨⟨rfl, checkClockCompat_compat hc2, checkClockCompat_compat hc1,
                      hbr, by simp [hsh, htyEq],
                      requireScalar_eq hra, requireScalar_eq hrb, sa, sb⟩,
                     rfl, checkClockCompat_compat hc2⟩
  | fieldGet sp base fld =>
      dsimp only at h
      obtain ⟨tb, hb, h⟩ := bind_ok h
      obtain ⟨_, hrb, h⟩ := bind_ok h
      obtain ⟨_, hc, h⟩ := bind_ok h
      have ⟨sb, _, _⟩ := inferExpr_sound env ctx base tb hb
      cases hty : tb.ty with
      | vec3 inner =>
          rw [hty] at h; dsimp only at h
          cases hfl : (fld == "x" || fld == "y" || fld == "z") with
          | false => rw [hfl] at h; simp [CheckM.fail] at h
          | true =>
              rw [hfl] at h; simp only [↓reduceIte] at h
              injection h with hEq; subst hEq
              have hfld : fld = "x" ∨ fld = "y" ∨ fld = "z" := by
                simp only [Bool.or_eq_true, beq_iff_eq] at hfl
                rcases hfl with (h1 | h2) | h3
                · exact Or.inl h1
                · exact Or.inr (Or.inl h2)
                · exact Or.inr (Or.inr h3)
              exact ⟨⟨rfl, checkClockCompat_compat hc, requireScalar_eq hrb, sb,
                      Or.inl ⟨inner, hty, hfld, rfl⟩⟩, rfl, checkClockCompat_compat hc⟩
      | named rnm =>
          rw [hty] at h; dsimp only at h
          cases hft : env.findType rnm with
          | none => rw [hft] at h; simp [CheckM.fail] at h
          | some tbd =>
              rw [hft] at h
              cases tbd with
              | enumT _ => simp [CheckM.fail] at h
              | recordT fs =>
                  dsimp only at h
                  cases hff : fs.find? (fun p => p.1 == fld) with
                  | none => rw [hff] at h; simp [CheckM.fail] at h
                  | some pr =>
                      rcases pr with ⟨fnm, fty⟩
                      rw [hff] at h; injection h with hEq; subst hEq
                      exact ⟨⟨rfl, checkClockCompat_compat hc, requireScalar_eq hrb, sb,
                              Or.inr ⟨rnm, fs, (fnm, fty), hty, hft, hff, rfl⟩⟩,
                             rfl, checkClockCompat_compat hc⟩
      | _ => rw [hty] at h; simp [CheckM.fail] at h
  | indexGet sp arr idx =>
      dsimp only at h
      cases hpure : ctx.pureOnly with
      | true => rw [hpure] at h; simp [CheckM.fail] at h
      | false =>
          rw [hpure] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
          cases hf : env.findField arr with
          | none => rw [hf] at h; simp [CheckM.fail] at h
          | some fi =>
              rw [hf] at h; dsimp only at h
              cases hpd : env.findProdDom fi.dom with
              | some _ => rw [hpd] at h; simp [CheckM.fail] at h
              | none =>
                  rw [hpd] at h; simp only [Option.isSome_none, Bool.false_eq_true, ↓reduceIte] at h
                  obtain ⟨ti, hi, h⟩ := bind_ok h
                  obtain ⟨_, hri, h⟩ := bind_ok h
                  obtain ⟨_, hidx, h⟩ := bind_ok h
                  cases hbk : blanketReadOk ctx.curScope fi.blanket ti with
                  | false => rw [hbk] at h; simp [CheckM.fail] at h
                  | true =>
                      rw [hbk] at h; simp only [Bool.not_true, Bool.false_or] at h
                      split at h
                      · simp [CheckM.fail] at h
                      obtain ⟨c, hc1, h⟩ := bind_ok h
                      obtain ⟨_, hc2, h⟩ := bind_ok h
                      injection h with hEq; subst hEq
                      have ⟨si, _, _⟩ := inferExpr_sound env ctx idx ti hi
                      exact ⟨⟨hpure, rfl, checkClockCompat_compat hc2, requireScalar_eq hri, si,
                              checkIndexArg_eq hidx,
                              ⟨fi, hf, hpd, rfl, rfl, checkClockCompat_compat hc1, hbk⟩⟩,
                             rfl, checkClockCompat_compat hc2⟩
  | indexGet2 sp arr i1 i2 =>
      dsimp only at h
      cases hpure : ctx.pureOnly with
      | true => rw [hpure] at h; simp [CheckM.fail] at h
      | false =>
          rw [hpure] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
          cases hf : env.findField arr with
          | none => rw [hf] at h; simp [CheckM.fail] at h
          | some fi =>
              rw [hf] at h; dsimp only at h
              cases hpd : env.findProdDom fi.dom with
              | none => rw [hpd] at h; simp [CheckM.fail] at h
              | some pr =>
                  rcases pr with ⟨d1, d2⟩; rw [hpd] at h; dsimp only at h
                  obtain ⟨t1, h1, h⟩ := bind_ok h
                  obtain ⟨_, hr1, h⟩ := bind_ok h
                  obtain ⟨t2, h2, h⟩ := bind_ok h
                  obtain ⟨_, hr2, h⟩ := bind_ok h
                  obtain ⟨_, hi1, h⟩ := bind_ok h
                  obtain ⟨_, hi2, h⟩ := bind_ok h
                  cases hbk : blanketReadOk ctx.curScope fi.blanket t1 with
                  | false => rw [hbk] at h; simp [CheckM.fail] at h
                  | true =>
                      rw [hbk] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                      obtain ⟨c1, hc1, h⟩ := bind_ok h
                      obtain ⟨c2, hc2, h⟩ := bind_ok h
                      obtain ⟨_, hc3, h⟩ := bind_ok h
                      injection h with hEq; subst hEq
                      have ⟨s1, _, _⟩ := inferExpr_sound env ctx i1 t1 h1
                      have ⟨s2, _, _⟩ := inferExpr_sound env ctx i2 t2 h2
                      have ⟨hfi1, hfi2, _⟩ := checkClockCompat_join3 hc1 hc2
                      exact ⟨⟨hpure, rfl, checkClockCompat_compat hc3,
                              requireScalar_eq hr1, requireScalar_eq hr2, s1, s2,
                              checkIndexArg_eq hi1, checkIndexArg_eq hi2,
                              ⟨fi, hf, hpd, rfl, hfi1, hfi2, hbk⟩⟩,
                             rfl, checkClockCompat_compat hc3⟩
  | entityField sp ent idx fld =>
      dsimp only at h
      cases hpure : ctx.pureOnly with
      | true => rw [hpure] at h; simp [CheckM.fail] at h
      | false =>
          rw [hpure] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
          cases he : env.findEntity ent with
          | none => rw [he] at h; simp [CheckM.fail] at h
          | some ei =>
              rw [he] at h; dsimp only at h
              cases hpd : env.findProdDom ei.dom with
              | some _ => rw [hpd] at h; simp [CheckM.fail] at h
              | none =>
                  rw [hpd] at h; simp only [Option.isSome_none, Bool.false_eq_true, ↓reduceIte] at h
                  cases hff : ei.fields.find? (fun p => p.1 == fld) with
                  | none => rw [hff] at h; simp [CheckM.fail] at h
                  | some pr =>
                      rcases pr with ⟨fnm, fty⟩; rw [hff] at h; dsimp only at h
                      obtain ⟨ti, hi, h⟩ := bind_ok h
                      obtain ⟨_, hri, h⟩ := bind_ok h
                      obtain ⟨_, hidx, h⟩ := bind_ok h
                      cases hbk : blanketReadOk ctx.curScope ei.blanket ti with
                      | false => rw [hbk] at h; simp [CheckM.fail] at h
                      | true =>
                          rw [hbk] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                          obtain ⟨c, hc1, h⟩ := bind_ok h
                          obtain ⟨_, hc2, h⟩ := bind_ok h
                          injection h with hEq; subst hEq
                          have ⟨si, _, _⟩ := inferExpr_sound env ctx idx ti hi
                          exact ⟨⟨hpure, rfl, checkClockCompat_compat hc2, requireScalar_eq hri, si,
                                  checkIndexArg_eq hidx,
                                  ⟨ei, (fnm, fty), he, hpd, rfl, hff, rfl, checkClockCompat_compat hc1, hbk⟩⟩,
                                 rfl, checkClockCompat_compat hc2⟩
  | entityField2 sp ent i1 i2 fld =>
      dsimp only at h
      cases hpure : ctx.pureOnly with
      | true => rw [hpure] at h; simp [CheckM.fail] at h
      | false =>
          rw [hpure] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
          cases he : env.findEntity ent with
          | none => rw [he] at h; simp [CheckM.fail] at h
          | some ei =>
              rw [he] at h; dsimp only at h
              cases hpd : env.findProdDom ei.dom with
              | none => rw [hpd] at h; simp [CheckM.fail] at h
              | some pr =>
                  rcases pr with ⟨d1, d2⟩; rw [hpd] at h; dsimp only at h
                  cases hff : ei.fields.find? (fun p => p.1 == fld) with
                  | none => rw [hff] at h; simp [CheckM.fail] at h
                  | some pr2 =>
                      rcases pr2 with ⟨fnm, fty⟩; rw [hff] at h; dsimp only at h
                      obtain ⟨t1, h1, h⟩ := bind_ok h
                      obtain ⟨_, hr1, h⟩ := bind_ok h
                      obtain ⟨t2, h2, h⟩ := bind_ok h
                      obtain ⟨_, hr2, h⟩ := bind_ok h
                      obtain ⟨_, hi1, h⟩ := bind_ok h
                      obtain ⟨_, hi2, h⟩ := bind_ok h
                      cases hbk : blanketReadOk ctx.curScope ei.blanket t1 with
                      | false => rw [hbk] at h; simp [CheckM.fail] at h
                      | true =>
                          rw [hbk] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                          obtain ⟨c1, hc1, h⟩ := bind_ok h
                          obtain ⟨c2, hc2, h⟩ := bind_ok h
                          obtain ⟨_, hc3, h⟩ := bind_ok h
                          injection h with hEq; subst hEq
                          have ⟨s1, _, _⟩ := inferExpr_sound env ctx i1 t1 h1
                          have ⟨s2, _, _⟩ := inferExpr_sound env ctx i2 t2 h2
                          have ⟨hei1, hei2, _⟩ := checkClockCompat_join3 hc1 hc2
                          exact ⟨⟨hpure, rfl, checkClockCompat_compat hc3,
                                  requireScalar_eq hr1, requireScalar_eq hr2, s1, s2,
                                  checkIndexArg_eq hi1, checkIndexArg_eq hi2,
                                  ⟨ei, (fnm, fty), he, hpd, hff, rfl, hei1, hei2, hbk⟩⟩,
                                 rfl, checkClockCompat_compat hc3⟩
  | sliceAll sp ent fld =>
      dsimp only at h
      cases hpure : ctx.pureOnly with
      | true => rw [hpure] at h; simp [CheckM.fail] at h
      | false =>
          rw [hpure] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
          cases he : env.findEntity ent with
          | none => rw [he] at h; simp [CheckM.fail] at h
          | some ei =>
              rw [he] at h; dsimp only at h
              cases hff : ei.fields.find? (fun p => p.1 == fld) with
              | none => rw [hff] at h; simp [CheckM.fail] at h
              | some pr =>
                  rcases pr with ⟨fnm, fty⟩; rw [hff] at h; dsimp only at h
                  cases hsc : ctx.curScope with
                  | agent _ => rw [hsc] at h; simp [CheckM.fail] at h
                  | world =>
                      rw [hsc] at h; dsimp only at h
                      obtain ⟨_, hc, h⟩ := bind_ok h
                      injection h with hEq; subst hEq
                      exact ⟨⟨hpure, rfl, hsc, checkClockCompat_compat hc,
                              ⟨ei, (fnm, fty), he, rfl, rfl, hff, rfl⟩⟩,
                             rfl, checkClockCompat_compat hc⟩
  | letE sp x v b =>
      dsimp only at h
      obtain ⟨tv, hv, h⟩ := bind_ok h
      obtain ⟨ctx', hbd, h⟩ := bind_ok h
      obtain ⟨tb, hb, h⟩ := bind_ok h
      obtain ⟨c, hc1, h⟩ := bind_ok h
      obtain ⟨_, hc2, h⟩ := bind_ok h
      injection h with hEq; subst hEq
      have ⟨sv, _, _⟩ := inferExpr_sound env ctx v tv hv
      have ⟨sb, _, _⟩ := inferExpr_sound env ctx' b tb hb
      have ⟨hctxEq, hne⟩ := (bindLocalChecked_preserves hbd).2.2.2.2.2.1 rfl
      rw [hctxEq] at sb
      exact ⟨⟨rfl, checkClockCompat_compat hc2, rfl, hne, sv, sb⟩,
             rfl, checkClockCompat_compat hc2⟩
  | ifE sp cond thn els =>
      dsimp only at h
      obtain ⟨tc, hc0, h⟩ := bind_ok h
      obtain ⟨_, hrc, h⟩ := bind_ok h
      obtain ⟨⟨tt, te'⟩, hp, h⟩ := bind_ok h
      obtain ⟨_, hrt, h⟩ := bind_ok h
      obtain ⟨_, hre, h⟩ := bind_ok h
      obtain ⟨c1, hc1, h⟩ := bind_ok h
      obtain ⟨c2, hc2, h⟩ := bind_ok h
      obtain ⟨_, hc3, h⟩ := bind_ok h
      injection h with hEq; subst hEq
      have ⟨sc, hct, _, _⟩ := checkExpr_sound env ctx .bool cond tc hc0
      have ⟨st, se, htyEq⟩ := inferLitPair_sound env ctx thn els tt te' hp
      exact ⟨⟨rfl, checkClockCompat_compat hc3, hct, rfl, htyEq.symm,
              requireScalar_eq hrc, requireScalar_eq hrt, requireScalar_eq hre, sc, st, se⟩,
             rfl, checkClockCompat_compat hc3⟩
  | matchE sp scrut arms =>
      dsimp only at h
      cases arms with
      | nil => simp [CheckM.fail] at h
      | cons a0 arest =>
          obtain ⟨ts, hs, h⟩ := bind_ok h
          obtain ⟨_, hrs, h⟩ := bind_ok h
          obtain ⟨⟨tarms, resTy, armsClk⟩, ha, h⟩ := bind_ok h
          cases hexh : patsExhaustive env ts.ty (tarms.map Prod.fst) with
          | false => rw [hexh] at h; simp [CheckM.fail] at h
          | true =>
              rw [hexh] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
              obtain ⟨c, hc1, h⟩ := bind_ok h
              obtain ⟨_, hc2, h⟩ := bind_ok h
              injection h with hEq; subst hEq
              have ⟨ss, _, _⟩ := inferExpr_sound env ctx scrut ts hs
              have har := inferMatchArms_sound env ctx ts.ty ts.clk (exprStateDeps ctx ts) sp (a0 :: arest) tarms resTy armsClk ha
              exact ⟨⟨rfl, checkClockCompat_compat hc2, requireScalar_eq hrs, ss, hexh, har⟩,
                     rfl, checkClockCompat_compat hc2⟩
  | repeatE sp k acc init body =>
      dsimp only at h
      cases hk : (k == 0) with
      | true => rw [hk] at h; simp [CheckM.fail] at h
      | false =>
          rw [hk] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
          have hkPos : 0 < k := by
            have : k ≠ 0 := fun h0 => by rw [h0] at hk; simp at hk
            omega
          obtain ⟨ti, hi, h⟩ := bind_ok h
          obtain ⟨_, hri, h⟩ := bind_ok h
          obtain ⟨ctx', hbd, h⟩ := bind_ok h
          obtain ⟨tb, hb, h⟩ := bind_ok h
          obtain ⟨_, hrb, h⟩ := bind_ok h
          obtain ⟨c, hc1, h⟩ := bind_ok h
          obtain ⟨_, hc2, h⟩ := bind_ok h
          injection h with hEq; subst hEq
          have ⟨si, _, _⟩ := inferExpr_sound env ctx init ti hi
          have ⟨sb, htb, _, _⟩ := checkExpr_sound env ctx' ti.ty body tb hb
          have ⟨hctxEq, hne⟩ := (bindLocalChecked_preserves hbd).2.2.2.2.2.1 rfl
          have hrb' := requireScalar_eq hrb
          rw [hctxEq] at sb hrb'
          exact ⟨⟨rfl, checkClockCompat_compat hc2, hkPos, rfl, htb, hne,
                  requireScalar_eq hri, si, hrb', sb⟩, rfl, checkClockCompat_compat hc2⟩
  | foldE sp v dom acc init body =>
      dsimp only at h
      cases hd : env.hasDom dom with
      | false => rw [hd] at h; simp [CheckM.fail] at h
      | true =>
          rw [hd] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
          obtain ⟨ti, hi, h⟩ := bind_ok h
          obtain ⟨_, hri, h⟩ := bind_ok h
          obtain ⟨ctx1, hbd1, h⟩ := bind_ok h
          obtain ⟨ctx', hbd2, h⟩ := bind_ok h
          obtain ⟨tb, hb, h⟩ := bind_ok h
          obtain ⟨_, hrb, h⟩ := bind_ok h
          obtain ⟨c, hc1, h⟩ := bind_ok h
          obtain ⟨_, hc2, h⟩ := bind_ok h
          injection h with hEq; subst hEq
          have ⟨si, _, _⟩ := inferExpr_sound env ctx init ti hi
          have ⟨sb, htb, _, _⟩ := checkExpr_sound env ctx' ti.ty body tb hb
          have hp1 := bindLocalChecked_preserves hbd1
          have ⟨hctx1, hnev⟩ := hp1.2.2.2.2.2.1 rfl
          have ⟨hctx2, hnea⟩ := (bindLocalChecked_preserves hbd2).2.2.2.2.2.1 rfl
          have hrb' := requireScalar_eq hrb
          rw [hctx2, hctx1] at sb hrb'
          have hneBoth : ∀ a, ctx.curScope = .agent a → v ≠ a ∧ acc ≠ a := by
            intro a hsc
            exact ⟨hnev a hsc, hnea a (by rw [hp1.2.1, hsc])⟩
          exact ⟨⟨rfl, checkClockCompat_compat hc2, hd, rfl, htb, hneBoth,
                  requireScalar_eq hri, si, hrb', sb⟩, rfl, checkClockCompat_compat hc2⟩
  | forExpr sp v dom body =>
      dsimp only at h
      cases hd : env.hasDom dom with
      | false => rw [hd] at h; simp [CheckM.fail] at h
      | true =>
          rw [hd] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
          obtain ⟨ctx', hbd, h⟩ := bind_ok h
          obtain ⟨tb, hb, h⟩ := bind_ok h
          obtain ⟨_, hrb, h⟩ := bind_ok h
          obtain ⟨_, hc, h⟩ := bind_ok h
          injection h with hEq; subst hEq
          have ⟨sb, _, _⟩ := inferExpr_sound env ctx' body tb hb
          have ⟨hctxEq, hne⟩ := (bindLocalChecked_preserves hbd).2.2.2.2.2.1 rfl
          have hrb' := requireScalar_eq hrb
          rw [hctxEq] at sb hrb'
          exact ⟨⟨rfl, checkClockCompat_compat hc, hd, rfl, hne, hrb', sb⟩,
                 rfl, checkClockCompat_compat hc⟩
  | soacMap sp v dom body =>
      dsimp only at h
      cases hd : env.hasDom dom with
      | false => rw [hd] at h; simp [CheckM.fail] at h
      | true =>
          rw [hd] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
          obtain ⟨ctx', hbd, h⟩ := bind_ok h
          obtain ⟨tb, hb, h⟩ := bind_ok h
          obtain ⟨_, hrb, h⟩ := bind_ok h
          obtain ⟨_, hc, h⟩ := bind_ok h
          injection h with hEq; subst hEq
          have ⟨sb, _, _⟩ := inferExpr_sound env ctx' body tb hb
          have ⟨hctxEq, hne⟩ := (bindLocalChecked_preserves hbd).2.2.2.2.2.1 rfl
          have hrb' := requireScalar_eq hrb
          rw [hctxEq] at sb hrb'
          exact ⟨⟨rfl, checkClockCompat_compat hc, hd, rfl, hne, hrb', sb⟩,
                 rfl, checkClockCompat_compat hc⟩
  | soacReduce sp op init src =>
      dsimp only at h
      cases hsub : (op == .sub) with
      | true => rw [hsub] at h; simp [CheckM.fail] at h
      | false =>
          rw [hsub] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
          have hne : op ≠ .sub := fun heq => by subst heq; cases hsub
          obtain ⟨ts, hs, h⟩ := bind_ok h
          obtain ⟨_, hcol, h⟩ := bind_ok h
          cases hv : soacOpValidForTy op ts.ty with
          | false => rw [hv] at h; simp [CheckM.fail] at h
          | true =>
              rw [hv] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
              obtain ⟨ti, hi, h⟩ := bind_ok h
              obtain ⟨_, hri, h⟩ := bind_ok h
              obtain ⟨c, hc1, h⟩ := bind_ok h
              obtain ⟨_, hc2, h⟩ := bind_ok h
              injection h with hEq; subst hEq
              have ⟨ss, _, _⟩ := inferExpr_sound env ctx src ts hs
              have ⟨si, hti, _, _⟩ := checkExpr_sound env ctx ts.ty init ti hi
              exact ⟨⟨rfl, checkClockCompat_compat hc2, hne, hv, hti, rfl,
                      requireCollection_eq hcol, requireScalar_eq hri, si, ss⟩,
                     rfl, checkClockCompat_compat hc2⟩
  | soacScan sp op init src =>
      dsimp only at h
      cases hsub : (op == .sub) with
      | true => rw [hsub] at h; simp [CheckM.fail] at h
      | false =>
          rw [hsub] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
          have hne : op ≠ .sub := fun heq => by subst heq; cases hsub
          obtain ⟨ts, hs, h⟩ := bind_ok h
          obtain ⟨_, hcol, h⟩ := bind_ok h
          cases hv : soacOpValidForTy op ts.ty with
          | false => rw [hv] at h; simp [CheckM.fail] at h
          | true =>
              rw [hv] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
              obtain ⟨ti, hi, h⟩ := bind_ok h
              obtain ⟨_, hri, h⟩ := bind_ok h
              obtain ⟨c, hc1, h⟩ := bind_ok h
              obtain ⟨_, hc2, h⟩ := bind_ok h
              injection h with hEq; subst hEq
              have ⟨ss, _, _⟩ := inferExpr_sound env ctx src ts hs
              have ⟨si, hti, _, _⟩ := checkExpr_sound env ctx ts.ty init ti hi
              exact ⟨⟨rfl, checkClockCompat_compat hc2, hne, hv, hti, rfl,
                      requireCollection_eq hcol, requireScalar_eq hri, si, ss⟩,
                     rfl, checkClockCompat_compat hc2⟩
  | soacScatter sp op dst idx src =>
      dsimp only at h
      cases hpure : ctx.pureOnly with
      | true => rw [hpure] at h; simp [CheckM.fail] at h
      | false =>
          cases ham : ctx.allowMutate with
          | false => rw [hpure, ham] at h; simp [CheckM.fail] at h
          | true =>
              rw [hpure, ham] at h; simp only [Bool.not_true, Bool.or_self, Bool.false_eq_true, ↓reduceIte] at h
              cases hsub : (op == .sub) with
              | true => rw [hsub] at h; simp [CheckM.fail] at h
              | false =>
                  rw [hsub] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
                  have hne : op ≠ .sub := fun heq => by subst heq; cases hsub
                  cases hf : env.findField dst with
                  | none => rw [hf] at h; simp [CheckM.fail] at h
                  | some fi =>
                      rw [hf] at h; dsimp only at h
                      cases hpd : env.findProdDom fi.dom with
                      | some _ => rw [hpd] at h; simp [CheckM.fail] at h
                      | none =>
                          rw [hpd] at h; simp only [Option.isSome_none, Bool.false_eq_true, ↓reduceIte] at h
                          cases hv : soacOpValidForTy op fi.ty with
                          | false => rw [hv] at h; simp [CheckM.fail] at h
                          | true =>
                              rw [hv] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                              cases hlandOp : (ctx.rewind == .landauer && op != .add && op != .xor) with
                              | true => rw [hlandOp] at h; simp [CheckM.fail] at h
                              | false =>
                                  rw [hlandOp] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
                                  obtain ⟨ti, hi, h⟩ := bind_ok h
                                  obtain ⟨_, hri, h⟩ := bind_ok h
                                  obtain ⟨_, hidx, h⟩ := bind_ok h
                                  cases hbk : blanketWriteOkExpr ctx.curScope fi.blanket ti with
                                  | false => rw [hbk] at h; simp [CheckM.fail] at h
                                  | true =>
                                      rw [hbk] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                                      obtain ⟨ts, hs, h⟩ := bind_ok h
                                      obtain ⟨_, hrs, h⟩ := bind_ok h
                                      cases hlandDep : (ctx.rewind == .landauer &&
                                          (typedExprMentionsTarget (.fieldT dst "") ti || typedExprMentionsTarget (.fieldT dst "") ts ||
                                           (exprStateDeps ctx ti).contains (.fieldDep dst) || (exprStateDeps ctx ts).contains (.fieldDep dst))) with
                                      | true => rw [hlandDep] at h; simp [CheckM.fail] at h
                                      | false =>
                                          rw [hlandDep] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
                                          obtain ⟨c1, hc1, h⟩ := bind_ok h
                                          obtain ⟨c2, hc2, h⟩ := bind_ok h
                                          obtain ⟨_, hc3, h⟩ := bind_ok h
                                          obtain ⟨_, hc4, h⟩ := bind_ok h
                                          injection h with hEq; subst hEq
                                          have ⟨si, _, _⟩ := inferExpr_sound env ctx idx ti hi
                                          have ⟨ss, hts, _, _⟩ := checkExpr_sound env ctx fi.ty src ts hs
                                          have hland : ctx.rewind = .landauer →
                                              (op = .add ∨ op = .xor) ∧
                                              typedExprMentionsTarget (.fieldT dst "") ti = false ∧
                                              typedExprMentionsTarget (.fieldT dst "") ts = false ∧
                                              (exprStateDeps ctx ti).contains (.fieldDep dst) = false ∧
                                              (exprStateDeps ctx ts).contains (.fieldDep dst) = false := by
                                            intro hlr
                                            rw [hlr] at hlandOp hlandDep
                                            have hop : op = .add ∨ op = .xor := by
                                              cases op <;> first | exact Or.inl rfl | exact Or.inr rfl | cases hlandOp
                                            have hdep' : (typedExprMentionsTarget (.fieldT dst "") ti || typedExprMentionsTarget (.fieldT dst "") ts ||
                                                (exprStateDeps ctx ti).contains (.fieldDep dst) || (exprStateDeps ctx ts).contains (.fieldDep dst)) = false := by
                                              have hrw : (RewindMode.landauer == RewindMode.landauer) = true := rfl
                                              rw [hrw, Bool.true_and] at hlandDep; exact hlandDep
                                            simp only [Bool.or_eq_false_iff] at hdep'
                                            exact ⟨hop, hdep'.1.1.1, hdep'.1.1.2, hdep'.1.2, hdep'.2⟩
                                          exact ⟨⟨hpure, ham, rfl, checkClockCompat_compat hc4, hne, hv, hts,
                                                  requireScalar_eq hri, requireScalar_eq hrs, si, ss, hland,
                                                  ⟨fi, hf, hpd, rfl, checkIndexArg_eq hidx, checkClockCompat_compat hc3, hbk⟩⟩,
                                                 rfl, checkClockCompat_compat hc4⟩
  | call sp fn args => exact inferCallExpr_sound env ctx sp fn args te h
termination_by sizeOf e * 4 + 2

private theorem inferLitPair_sound (env : ElabEnv) (ctx : LocalCtx)
    (a b : DeclExpr) (ta tb : TypedExpr)
    (h : inferLitPair env ctx a b = .ok (ta, tb)) :
    ExprSound env ctx ta ∧ ExprSound env ctx tb ∧ ta.ty = tb.ty := by
  unfold inferLitPair at h
  cases a with
  | lit spa na =>
      cases b with
      | lit spb nb =>
          injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
          exact ⟨⟨rfl, rfl, rfl⟩, ⟨rfl, rfl, rfl⟩, rfl⟩
      | _ =>
          dsimp only at h
          obtain ⟨tb', hb, h⟩ := bind_ok h
          obtain ⟨ta', ha, h⟩ := bind_ok h
          injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
          have ⟨sb, _, _⟩ := inferExpr_sound env ctx _ tb' hb
          have ⟨sa, hta, _, _⟩ := checkExpr_sound env ctx tb'.ty (.lit spa na) ta' ha
          exact ⟨sa, sb, hta⟩
  | _ =>
      dsimp only at h
      obtain ⟨ta', ha, h⟩ := bind_ok h
      obtain ⟨tb', hb, h⟩ := bind_ok h
      injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
      have ⟨sa, _, _⟩ := inferExpr_sound env ctx _ ta' ha
      have ⟨sb, htb, _, _⟩ := checkExpr_sound env ctx ta'.ty b tb' hb
      exact ⟨sa, sb, htb.symm⟩
termination_by (sizeOf a + sizeOf b) * 4 + 4

private theorem checkArgList_sound (env : ElabEnv) (ctx : LocalCtx) (sp : Span) (fn : String)
    (tys : List DeclTy) (es : List DeclExpr) (tes : List TypedExpr) (c : ClockId)
    (h : checkArgList env ctx sp fn tys es = .ok (tes, c)) :
    ExprListSound env ctx tes ∧ tes.map TypedExpr.ty = tys ∧
    (∀ a ∈ tes, typedExprIsCollection ctx a = false) := by
  unfold checkArgList at h
  cases tys with
  | nil =>
      cases es with
      | nil =>
          injection h with hEq; injection hEq with h1 _; subst h1
          exact ⟨trivial, rfl, fun _ hm => by cases hm⟩
      | cons _ _ => simp [CheckM.fail] at h
  | cons ty tys' =>
      cases es with
      | nil => simp [CheckM.fail] at h
      | cons e es' =>
          dsimp only at h
          obtain ⟨te, he, h⟩ := bind_ok h
          obtain ⟨_, hre, h⟩ := bind_ok h
          obtain ⟨⟨rest, crest⟩, hrest, h⟩ := bind_ok h
          obtain ⟨_, _, h⟩ := bind_ok h
          injection h with hEq; injection hEq with h1 _; subst h1
          have ⟨se, hte, _, _⟩ := checkExpr_sound env ctx ty e te he
          have ⟨sr, hmap, hsc⟩ := checkArgList_sound env ctx sp fn tys' es' rest crest hrest
          refine ⟨⟨se, sr⟩, by simp [hte, hmap], ?_⟩
          intro a ha
          rcases List.mem_cons.mp ha with rfl | hm
          · exact requireScalar_eq hre
          · exact hsc a hm
termination_by sizeOf es * 4

private theorem inferCallExpr_sound (env : ElabEnv) (ctx : LocalCtx) (sp : Span) (fn : String)
    (args : List DeclExpr) (te : TypedExpr)
    (h : inferCallExpr env ctx sp fn args = .ok te) :
    ExprSound env ctx te ∧ te.scope = ctx.curScope ∧ ClockId.compat ctx.curClk te.clk = true := by
  unfold inferCallExpr at h
  cases hs : env.signature fn with
  | some pr =>
      rcases pr with ⟨ptys, retTy⟩; rw [hs] at h; dsimp only at h
      obtain ⟨⟨targs, c⟩, ha, h⟩ := bind_ok h
      obtain ⟨_, hc, h⟩ := bind_ok h
      split at h
      case isFalse => split at h <;> contradiction
      rename_i hok
      injection h with hEq; subst hEq
      have ⟨sl, hmap, hsc⟩ := checkArgList_sound env ctx sp fn ptys args targs c ha
      have hsub : CallArgsSound env ctx fn targs := by
        cases targs with
        | nil => trivial
        | cons a rest =>
            unfold CallArgsSound
            split
            · exact sl.2
            · split
              · exact sl.1
              · exact sl
      exact ⟨⟨rfl, checkClockCompat_compat hc, Or.inl ⟨ptys, hs, hok, hmap, hsc⟩, hsub⟩,
             rfl, checkClockCompat_compat hc⟩
  | none =>
      rw [hs] at h; dsimp only at h
      cases hsh : env.findShape fn with
      | some pr =>
          rcases pr with ⟨pty, retTy⟩; rw [hsh] at h; dsimp only at h
          cases args with
          | cons a0 tl =>
              cases tl with
              | nil =>
                  obtain ⟨ta, ha, h⟩ := bind_ok h
                  obtain ⟨_, hra, h⟩ := bind_ok h
                  obtain ⟨_, hc, h⟩ := bind_ok h
                  injection h with hEq; subst hEq
                  have ⟨sa, hta, _, _⟩ := checkExpr_sound env ctx pty a0 ta ha
                  have hsub : CallArgsSound env ctx fn [ta] := by
                    unfold CallArgsSound; split
                    · trivial
                    · split
                      · exact sa
                      · exact ⟨sa, trivial⟩
                  exact ⟨⟨rfl, checkClockCompat_compat hc,
                          Or.inr (Or.inl ⟨pty, ta, hsh, rfl, hta, requireScalar_eq hra⟩), hsub⟩,
                         rfl, checkClockCompat_compat hc⟩
              | cons _ _ => simp [CheckM.fail] at h
          | nil => simp [CheckM.fail] at h
      | none =>
          rw [hsh] at h; dsimp only at h
          cases hv : env.findVariant fn with
          | some pr =>
              rcases pr with ⟨enm, mpty⟩; rw [hv] at h
              cases mpty with
              | some pty =>
                  cases args with
                  | cons a0 tl =>
                      cases tl with
                      | nil =>
                          obtain ⟨ta, ha, h⟩ := bind_ok h
                          obtain ⟨_, hra, h⟩ := bind_ok h
                          obtain ⟨_, hc, h⟩ := bind_ok h
                          injection h with hEq; subst hEq
                          have ⟨sa, hta, _, _⟩ := checkExpr_sound env ctx pty a0 ta ha
                          have hsub : CallArgsSound env ctx fn [ta] := by
                            unfold CallArgsSound; split
                            · trivial
                            · split
                              · exact sa
                              · exact ⟨sa, trivial⟩
                          exact ⟨⟨rfl, checkClockCompat_compat hc,
                                  Or.inr (Or.inr (Or.inl ⟨enm, some pty, hv, rfl, ⟨ta, rfl, hta, requireScalar_eq hra⟩⟩)), hsub⟩,
                                 rfl, checkClockCompat_compat hc⟩
                      | cons _ _ => simp [CheckM.fail] at h
                  | nil => simp [CheckM.fail] at h
              | none =>
                  cases args with
                  | nil =>
                      injection h with hEq; subst hEq
                      exact ⟨⟨rfl, clock_compat_always _,
                              Or.inr (Or.inr (Or.inl ⟨enm, none, hv, rfl, rfl⟩)), trivial⟩,
                             rfl, clock_compat_always _⟩
                  | cons _ _ => simp [CheckM.fail] at h
          | none =>
              rw [hv] at h; dsimp only at h
              exact inferBuiltinCall_sound env ctx sp fn args te h
termination_by sizeOf args * 4 + 1

private theorem inferBuiltinCall_sound (env : ElabEnv) (ctx : LocalCtx) (sp : Span) (fn : String)
    (args : List DeclExpr) (te : TypedExpr)
    (h : inferBuiltinCall env ctx sp fn args = .ok te) :
    ExprSound env ctx te ∧ te.scope = ctx.curScope ∧ ClockId.compat ctx.curClk te.clk = true := by
  unfold inferBuiltinCall at h
  split at h
  next sliceE domSp edgeNm =>
      cases hpure : ctx.pureOnly with
      | true => rw [hpure] at h; simp [CheckM.fail] at h
      | false =>
          rw [hpure] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
          cases hsc : ctx.curScope with
          | agent a =>
              rw [hsc] at h
              have hne : (BlanketScope.agent a != BlanketScope.world) = true := rfl
              simp [hne, CheckM.fail] at h
          | world =>
              rw [hsc] at h
              have heq : (BlanketScope.world != BlanketScope.world) = false := rfl
              simp only [heq, Bool.false_eq_true, ↓reduceIte] at h
              split at h
              · simp [CheckM.fail] at h
              · obtain ⟨ts, hs, h⟩ := bind_ok h
                obtain ⟨_, hcol, h⟩ := bind_ok h
                obtain ⟨_, hc, h⟩ := bind_ok h
                injection h with hEq; subst hEq
                have ⟨ss, _, _⟩ := inferExpr_sound env ctx sliceE ts hs
                refine ⟨⟨hsc.symm, checkClockCompat_compat hc, ?_, ss⟩, rfl, checkClockCompat_compat hc⟩
                unfold CallSound
                exact Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, hpure, hsc, rfl, ⟨ts, domSp, edgeNm, by simp [hsc], requireCollection_eq hcol⟩⟩)))
  next a =>
      obtain ⟨ta, ha, h⟩ := bind_ok h
      obtain ⟨_, hra, h⟩ := bind_ok h
      cases hnum : ta.ty.isNumeric with
      | false => rw [hnum] at h; simp [CheckM.fail] at h
      | true =>
          rw [hnum] at h; simp only [↓reduceIte] at h
          obtain ⟨_, hc, h⟩ := bind_ok h
          injection h with hEq; subst hEq
          have ⟨sa, _, _⟩ := inferExpr_sound env ctx a ta ha
          refine ⟨⟨rfl, checkClockCompat_compat hc, ?_, ⟨sa, trivial⟩⟩, rfl, checkClockCompat_compat hc⟩
          unfold CallSound
          exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨Or.inl rfl, ta, rfl, hnum, rfl, requireScalar_eq hra⟩))))
  next a =>
      obtain ⟨ta, ha, h⟩ := bind_ok h
      obtain ⟨_, hra, h⟩ := bind_ok h
      cases hnum : ta.ty.isNumeric with
      | false => rw [hnum] at h; simp [CheckM.fail] at h
      | true =>
          rw [hnum] at h; simp only [↓reduceIte] at h
          obtain ⟨_, hc, h⟩ := bind_ok h
          injection h with hEq; subst hEq
          have ⟨sa, _, _⟩ := inferExpr_sound env ctx a ta ha
          refine ⟨⟨rfl, checkClockCompat_compat hc, ?_, ⟨sa, trivial⟩⟩, rfl, checkClockCompat_compat hc⟩
          unfold CallSound
          exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨Or.inr rfl, ta, rfl, hnum, rfl, requireScalar_eq hra⟩))))
  next a b =>
      obtain ⟨ta, ha, h⟩ := bind_ok h
      obtain ⟨_, hra, h⟩ := bind_ok h
      cases hnum : ta.ty.isNumeric with
      | false => rw [hnum] at h; simp [CheckM.fail] at h
      | true =>
          rw [hnum] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
          obtain ⟨tb, hb, h⟩ := bind_ok h
          obtain ⟨_, hrb, h⟩ := bind_ok h
          obtain ⟨c, hc1, h⟩ := bind_ok h
          obtain ⟨_, hc2, h⟩ := bind_ok h
          injection h with hEq; subst hEq
          have ⟨sa, _, _⟩ := inferExpr_sound env ctx a ta ha
          have ⟨sb, htb, _, _⟩ := checkExpr_sound env ctx ta.ty b tb hb
          refine ⟨⟨rfl, checkClockCompat_compat hc2, ?_, ⟨sa, sb, trivial⟩⟩, rfl, checkClockCompat_compat hc2⟩
          unfold CallSound
          exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨Or.inl rfl, ta, tb, rfl, hnum, htb, rfl, requireScalar_eq hra, requireScalar_eq hrb⟩)))))
  next a b =>
      obtain ⟨ta, ha, h⟩ := bind_ok h
      obtain ⟨_, hra, h⟩ := bind_ok h
      cases hnum : ta.ty.isNumeric with
      | false => rw [hnum] at h; simp [CheckM.fail] at h
      | true =>
          rw [hnum] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
          obtain ⟨tb, hb, h⟩ := bind_ok h
          obtain ⟨_, hrb, h⟩ := bind_ok h
          obtain ⟨c, hc1, h⟩ := bind_ok h
          obtain ⟨_, hc2, h⟩ := bind_ok h
          injection h with hEq; subst hEq
          have ⟨sa, _, _⟩ := inferExpr_sound env ctx a ta ha
          have ⟨sb, htb, _, _⟩ := checkExpr_sound env ctx ta.ty b tb hb
          refine ⟨⟨rfl, checkClockCompat_compat hc2, ?_, ⟨sa, sb, trivial⟩⟩, rfl, checkClockCompat_compat hc2⟩
          unfold CallSound
          exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨Or.inr rfl, ta, tb, rfl, hnum, htb, rfl, requireScalar_eq hra, requireScalar_eq hrb⟩)))))
  next x lo hi =>
      obtain ⟨tx, hx, h⟩ := bind_ok h
      obtain ⟨_, hrx, h⟩ := bind_ok h
      cases hnum : tx.ty.isNumeric with
      | false => rw [hnum] at h; simp [CheckM.fail] at h
      | true =>
          rw [hnum] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
          obtain ⟨tlo, hlo, h⟩ := bind_ok h
          obtain ⟨_, hrlo, h⟩ := bind_ok h
          obtain ⟨thi, hhi, h⟩ := bind_ok h
          obtain ⟨_, hrhi, h⟩ := bind_ok h
          obtain ⟨c1, hc1, h⟩ := bind_ok h
          obtain ⟨c2, hc2, h⟩ := bind_ok h
          obtain ⟨_, hc3, h⟩ := bind_ok h
          injection h with hEq; subst hEq
          have ⟨sx, _, _⟩ := inferExpr_sound env ctx x tx hx
          have ⟨slo, htlo, _, _⟩ := checkExpr_sound env ctx tx.ty lo tlo hlo
          have ⟨shi, hthi, _, _⟩ := checkExpr_sound env ctx tx.ty hi thi hhi
          refine ⟨⟨rfl, checkClockCompat_compat hc3, ?_, ⟨sx, slo, shi, trivial⟩⟩, rfl, checkClockCompat_compat hc3⟩
          unfold CallSound
          exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, tx, tlo, thi, rfl, hnum, htlo, hthi, rfl, requireScalar_eq hrx, requireScalar_eq hrlo, requireScalar_eq hrhi⟩))))))
  next a b =>
      obtain ⟨ta, ha, h⟩ := bind_ok h
      obtain ⟨_, hra, h⟩ := bind_ok h
      obtain ⟨tb, hb, h⟩ := bind_ok h
      obtain ⟨_, hrb, h⟩ := bind_ok h
      obtain ⟨c, hc1, h⟩ := bind_ok h
      obtain ⟨_, hc2, h⟩ := bind_ok h
      injection h with hEq; subst hEq
      have ⟨sa, hta, _, _⟩ := checkExpr_sound env ctx .hv4k a ta ha
      have ⟨sb, htb, _, _⟩ := checkExpr_sound env ctx .hv4k b tb hb
      refine ⟨⟨rfl, checkClockCompat_compat hc2, ?_, ⟨sa, sb, trivial⟩⟩, rfl, checkClockCompat_compat hc2⟩
      unfold CallSound
      exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, ta, tb, rfl, hta, htb, rfl, requireScalar_eq hra, requireScalar_eq hrb⟩)))))))
  next a k =>
      obtain ⟨ta, ha, h⟩ := bind_ok h
      obtain ⟨_, hra, h⟩ := bind_ok h
      obtain ⟨tk, hk, h⟩ := bind_ok h
      obtain ⟨_, hrk, h⟩ := bind_ok h
      cases hnum : tk.ty.isNumeric with
      | false => rw [hnum] at h; simp [CheckM.fail] at h
      | true =>
          rw [hnum] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
          obtain ⟨c, hc1, h⟩ := bind_ok h
          obtain ⟨_, hc2, h⟩ := bind_ok h
          injection h with hEq; subst hEq
          have ⟨sa, hta, _, _⟩ := checkExpr_sound env ctx .hv4k a ta ha
          have ⟨sk, _, _⟩ := inferExpr_sound env ctx k tk hk
          refine ⟨⟨rfl, checkClockCompat_compat hc2, ?_, ⟨sa, sk, trivial⟩⟩, rfl, checkClockCompat_compat hc2⟩
          unfold CallSound
          exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, ta, tk, rfl, hta, hnum, rfl, requireScalar_eq hra, requireScalar_eq hrk⟩))))))))
  next a b c0 =>
      obtain ⟨ta, ha, h⟩ := bind_ok h
      obtain ⟨_, hra, h⟩ := bind_ok h
      obtain ⟨tb, hb, h⟩ := bind_ok h
      obtain ⟨_, hrb, h⟩ := bind_ok h
      obtain ⟨tc, hc0, h⟩ := bind_ok h
      obtain ⟨_, hrc, h⟩ := bind_ok h
      obtain ⟨c1, hc1, h⟩ := bind_ok h
      obtain ⟨c2, hc2, h⟩ := bind_ok h
      obtain ⟨_, hc3, h⟩ := bind_ok h
      injection h with hEq; subst hEq
      have ⟨sa, hta, _, _⟩ := checkExpr_sound env ctx .hv4k a ta ha
      have ⟨sb, htb, _, _⟩ := checkExpr_sound env ctx .hv4k b tb hb
      have ⟨sc, htc, _, _⟩ := checkExpr_sound env ctx .hv4k c0 tc hc0
      refine ⟨⟨rfl, checkClockCompat_compat hc3, ?_, ⟨sa, sb, sc, trivial⟩⟩, rfl, checkClockCompat_compat hc3⟩
      unfold CallSound
      exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, ta, tb, tc, rfl, hta, htb, htc, rfl, requireScalar_eq hra, requireScalar_eq hrb, requireScalar_eq hrc⟩)))))))))
  next a =>
      obtain ⟨ta, ha, h⟩ := bind_ok h
      obtain ⟨_, hra, h⟩ := bind_ok h
      cases hcond : (ta.ty == .hv4k || ta.ty.isBitwiseInt) with
      | false => rw [hcond] at h; simp [CheckM.fail] at h
      | true =>
          rw [hcond] at h; simp only [↓reduceIte] at h
          obtain ⟨_, hc, h⟩ := bind_ok h
          injection h with hEq; subst hEq
          have ⟨sa, _, _⟩ := inferExpr_sound env ctx a ta ha
          have hok : ta.ty = .hv4k ∨ ta.ty.isBitwiseInt = true := by
            rcases Bool.or_eq_true _ _ |>.mp hcond with h1 | h2
            · exact Or.inl (declTy_beq_eq h1)
            · exact Or.inr h2
          refine ⟨⟨rfl, checkClockCompat_compat hc, ?_, ⟨sa, trivial⟩⟩, rfl, checkClockCompat_compat hc⟩
          unfold CallSound
          exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, ta, rfl, hok, rfl, requireScalar_eq hra⟩))))))))))
  next a b =>
      obtain ⟨ta, ha, h⟩ := bind_ok h
      obtain ⟨_, hra, h⟩ := bind_ok h
      obtain ⟨tb, hb, h⟩ := bind_ok h
      obtain ⟨_, hrb, h⟩ := bind_ok h
      obtain ⟨c, hc1, h⟩ := bind_ok h
      obtain ⟨_, hc2, h⟩ := bind_ok h
      injection h with hEq; subst hEq
      have ⟨sa, hta, _, _⟩ := checkExpr_sound env ctx .hv4k a ta ha
      have ⟨sb, htb, _, _⟩ := checkExpr_sound env ctx .hv4k b tb hb
      refine ⟨⟨rfl, checkClockCompat_compat hc2, ?_, ⟨sa, sb, trivial⟩⟩, rfl, checkClockCompat_compat hc2⟩
      unfold CallSound
      exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨rfl, ta, tb, rfl, hta, htb, rfl, requireScalar_eq hra, requireScalar_eq hrb⟩)))))))))))
  next a =>
      obtain ⟨ta, ha, h⟩ := bind_ok h
      obtain ⟨_, hra, h⟩ := bind_ok h
      cases hcond : (ta.ty.isNumeric || (match ta.ty with | .idx _ => true | _ => false)) with
      | false => rw [hcond] at h; simp [CheckM.fail] at h
      | true =>
          rw [hcond] at h; simp only [↓reduceIte] at h
          obtain ⟨_, hc, h⟩ := bind_ok h
          injection h with hEq; subst hEq
          have ⟨sa, _, _⟩ := inferExpr_sound env ctx a ta ha
          have hok : ta.ty.isNumeric = true ∨ ∃ d, ta.ty = .idx d := by
            rcases Bool.or_eq_true _ _ |>.mp hcond with h1 | h2
            · exact Or.inl h1
            · cases ht : ta.ty with
              | idx d => exact Or.inr ⟨d, rfl⟩
              | _ => rw [ht] at h2; cases h2
          refine ⟨⟨rfl, checkClockCompat_compat hc, ?_, ⟨sa, trivial⟩⟩, rfl, checkClockCompat_compat hc⟩
          unfold CallSound
          exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨Or.inl ⟨rfl, rfl⟩, ta, rfl, hok, requireScalar_eq hra⟩))))))))))))
  next a =>
      obtain ⟨ta, ha, h⟩ := bind_ok h
      obtain ⟨_, hra, h⟩ := bind_ok h
      cases hcond : (ta.ty.isNumeric || (match ta.ty with | .idx _ => true | _ => false)) with
      | false => rw [hcond] at h; simp [CheckM.fail] at h
      | true =>
          rw [hcond] at h; simp only [↓reduceIte] at h
          obtain ⟨_, hc, h⟩ := bind_ok h
          injection h with hEq; subst hEq
          have ⟨sa, _, _⟩ := inferExpr_sound env ctx a ta ha
          have hok : ta.ty.isNumeric = true ∨ ∃ d, ta.ty = .idx d := by
            rcases Bool.or_eq_true _ _ |>.mp hcond with h1 | h2
            · exact Or.inl h1
            · cases ht : ta.ty with
              | idx d => exact Or.inr ⟨d, rfl⟩
              | _ => rw [ht] at h2; cases h2
          refine ⟨⟨rfl, checkClockCompat_compat hc, ?_, ⟨sa, trivial⟩⟩, rfl, checkClockCompat_compat hc⟩
          unfold CallSound
          exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨Or.inr (Or.inl ⟨rfl, rfl⟩), ta, rfl, hok, requireScalar_eq hra⟩))))))))))))
  next a =>
      obtain ⟨ta, ha, h⟩ := bind_ok h
      obtain ⟨_, hra, h⟩ := bind_ok h
      cases hcond : (ta.ty.isNumeric || (match ta.ty with | .idx _ => true | _ => false)) with
      | false => rw [hcond] at h; simp [CheckM.fail] at h
      | true =>
          rw [hcond] at h; simp only [↓reduceIte] at h
          obtain ⟨_, hc, h⟩ := bind_ok h
          injection h with hEq; subst hEq
          have ⟨sa, _, _⟩ := inferExpr_sound env ctx a ta ha
          have hok : ta.ty.isNumeric = true ∨ ∃ d, ta.ty = .idx d := by
            rcases Bool.or_eq_true _ _ |>.mp hcond with h1 | h2
            · exact Or.inl h1
            · cases ht : ta.ty with
              | idx d => exact Or.inr ⟨d, rfl⟩
              | _ => rw [ht] at h2; cases h2
          refine ⟨⟨rfl, checkClockCompat_compat hc, ?_, ⟨sa, trivial⟩⟩, rfl, checkClockCompat_compat hc⟩
          unfold CallSound
          exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨Or.inr (Or.inr ⟨rfl, rfl⟩), ta, rfl, hok, requireScalar_eq hra⟩))))))))))))
  next tSp tNm keyE =>
      cases hpure : ctx.pureOnly with
      | true => rw [hpure] at h; simp [CheckM.fail] at h
      | false =>
          rw [hpure] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
          cases hht : env.findHTable tNm with
          | none => rw [hht] at h; simp [CheckM.fail] at h
          | some ht =>
              rw [hht] at h; dsimp only at h
              obtain ⟨tk, hk, h⟩ := bind_ok h
              obtain ⟨_, hrk, h⟩ := bind_ok h
              cases hbk : blanketHTableReadOk ctx.curScope ht.blanket tk with
              | false => rw [hbk] at h; simp [CheckM.fail] at h
              | true =>
                  rw [hbk] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                  obtain ⟨c, hc1, h⟩ := bind_ok h
                  obtain ⟨_, hc2, h⟩ := bind_ok h
                  obtain ⟨_, hc3, h⟩ := bind_ok h
                  injection h with hEq; subst hEq
                  have ⟨sk, htk, _, _⟩ := checkExpr_sound env ctx ht.keyTy keyE tk hk
                  refine ⟨⟨rfl, checkClockCompat_compat hc3, ?_, ⟨sk, trivial⟩⟩, rfl, checkClockCompat_compat hc3⟩
                  unfold CallSound
                  exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl
                    ⟨rfl, hpure, tSp, tNm, tk, ht, rfl, hht, htk, rfl, requireScalar_eq hrk, hbk,
                     checkClockCompat_compat hc2, checkClockCompat_compat hc1⟩)))))))))))))
  next tSp tNm keyE valE =>
      cases hpure : ctx.pureOnly with
      | true => rw [hpure] at h; simp [CheckM.fail] at h
      | false =>
          cases ham : ctx.allowMutate with
          | false => rw [hpure, ham] at h; simp [CheckM.fail] at h
          | true =>
              rw [hpure, ham] at h; simp only [Bool.not_true, Bool.or_self, Bool.false_eq_true, ↓reduceIte] at h
              cases hrew : (ctx.rewind == .landauer) with
              | true => rw [hrew] at h; simp [CheckM.fail] at h
              | false =>
                  rw [hrew] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
                  have hneLand : ctx.rewind ≠ .landauer := fun hl => by rw [hl] at hrew; cases hrew
                  cases hht : env.findHTable tNm with
                  | none => rw [hht] at h; simp [CheckM.fail] at h
                  | some ht =>
                      rw [hht] at h; dsimp only at h
                      obtain ⟨tk, hk, h⟩ := bind_ok h
                      obtain ⟨_, hrk, h⟩ := bind_ok h
                      cases hbk : blanketHTableWriteOk ctx.curScope ht.blanket tk with
                      | false => rw [hbk] at h; simp [CheckM.fail] at h
                      | true =>
                          rw [hbk] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                          obtain ⟨tv, hv, h⟩ := bind_ok h
                          obtain ⟨_, hrv, h⟩ := bind_ok h
                          obtain ⟨c1, hc1, h⟩ := bind_ok h
                          obtain ⟨c2, hc2, h⟩ := bind_ok h
                          obtain ⟨_, hc3, h⟩ := bind_ok h
                          obtain ⟨_, hc4, h⟩ := bind_ok h
                          injection h with hEq; subst hEq
                          have ⟨sk, htk, _, _⟩ := checkExpr_sound env ctx ht.keyTy keyE tk hk
                          have ⟨sv, htv, _, _⟩ := checkExpr_sound env ctx ht.valTy valE tv hv
                          have ⟨hkv, hkh, hvh⟩ := checkClockCompat_join3 hc1 hc2
                          refine ⟨⟨rfl, checkClockCompat_compat hc4, ?_, ⟨sk, sv, trivial⟩⟩, rfl, checkClockCompat_compat hc4⟩
                          unfold CallSound
                          exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl
                            ⟨rfl, hpure, ham, hneLand, tSp, tNm, tk, tv, ht, rfl, hht, htk, htv, rfl,
                             requireScalar_eq hrk, requireScalar_eq hrv, hbk,
                             checkClockCompat_compat hc3, hkv, hkh, hvh⟩))))))))))))))
  next sSp sNm origE dirE stepsE =>
      cases hsh : env.findShape sNm with
      | none => rw [hsh] at h; simp [CheckM.fail] at h
      | some pr =>
          rcases pr with ⟨pTy, rTy⟩; rw [hsh] at h; dsimp only at h
          obtain ⟨to, ho, h⟩ := bind_ok h
          obtain ⟨_, hro, h⟩ := bind_ok h
          obtain ⟨td, hd, h⟩ := bind_ok h
          obtain ⟨_, hrd, h⟩ := bind_ok h
          obtain ⟨ts, hs, h⟩ := bind_ok h
          obtain ⟨_, hrs, h⟩ := bind_ok h
          cases hnum : ts.ty.isNumeric with
          | false => rw [hnum] at h; simp [CheckM.fail] at h
          | true =>
              rw [hnum] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
              obtain ⟨c1, hc1, h⟩ := bind_ok h
              obtain ⟨c2, hc2, h⟩ := bind_ok h
              obtain ⟨_, hc3, h⟩ := bind_ok h
              injection h with hEq; subst hEq
              have ⟨so, hto, _, _⟩ := checkExpr_sound env ctx pTy origE to ho
              have ⟨sd, htd, _, _⟩ := checkExpr_sound env ctx pTy dirE td hd
              have ⟨ss, _, _⟩ := inferExpr_sound env ctx stepsE ts hs
              refine ⟨⟨rfl, checkClockCompat_compat hc3, ?_, ⟨so, sd, ss, trivial⟩⟩, rfl, checkClockCompat_compat hc3⟩
              unfold CallSound
              exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr
                (Or.inl ⟨rfl, sSp, sNm, to, td, ts, pTy, rfl, hsh, hto, htd, hnum,
                 requireScalar_eq hro, requireScalar_eq hrd, requireScalar_eq hrs⟩)))))))))))))))
  next sSp sNm origE lensE blockE =>
      split at h
      · rename_i ok
        obtain ⟨to, ho, h⟩ := bind_ok h
        obtain ⟨_, hro, h⟩ := bind_ok h
        obtain ⟨tl, hl, h⟩ := bind_ok h
        obtain ⟨_, hrl, h⟩ := bind_ok h
        obtain ⟨tb, hb, h⟩ := bind_ok h
        obtain ⟨_, hrb, h⟩ := bind_ok h
        obtain ⟨_, _, h⟩ := bind_ok h
        obtain ⟨_, _, h⟩ := bind_ok h
        obtain ⟨_, hc3, h⟩ := bind_ok h
        injection h with hEq; subst hEq
        have ⟨so, hto, _, _⟩ := checkExpr_sound env ctx (.vec3 .fix16) origE to ho
        have ⟨sl, htl, _, _⟩ := checkExpr_sound env ctx (.vec3 .fix16) lensE tl hl
        have ⟨sb, htb, _, _⟩ := checkExpr_sound env ctx .i32 blockE tb hb
        refine ⟨⟨rfl, checkClockCompat_compat hc3, ?_, ⟨so, sl, sb, trivial⟩⟩, rfl, checkClockCompat_compat hc3⟩
        unfold CallSound
        iterate 16 apply Or.inr
        apply Or.inl
        exact ⟨rfl, rfl, ok.1, ok.2.1, sSp, sNm, to, tl, tb, rfl, ok.2.2, hto, htl, htb,
               requireScalar_eq hro, requireScalar_eq hrl, requireScalar_eq hrb⟩
      · simp [CheckM.fail] at h
  next sample position =>
      obtain ⟨anchor, ha, h⟩ := bind_ok h
      obtain ⟨_, hra, h⟩ := bind_ok h
      split at h
      · rename_i dom hdom
        try dsimp only at h
        split at h
        · rename_i ok
          obtain ⟨pos, hp, h⟩ := bind_ok h
          obtain ⟨_, hrp, h⟩ := bind_ok h
          obtain ⟨_, _, h⟩ := bind_ok h
          obtain ⟨_, hc, h⟩ := bind_ok h
          injection h with eq
          subst eq
          have ⟨sa, _, _⟩ := inferExpr_sound env ctx sample anchor ha
          have ⟨sv, hv, _, _⟩ := checkExpr_sound env ctx .i32 position pos hp
          refine ⟨⟨rfl,checkClockCompat_compat hc,?_,⟨sa,sv,⟨rfl,rfl,rfl⟩,trivial⟩⟩,
            rfl,checkClockCompat_compat hc⟩
          unfold CallSound
          iterate 17 apply Or.inr
          apply Or.inl
          exact ⟨rfl,dom,anchor,pos,sp,rfl,hdom,hv,rfl,ok,requireScalar_eq hra,requireScalar_eq hrp⟩
        · simp [CheckM.fail] at h
      · simp [CheckM.fail] at h
  next source position =>
      obtain ⟨bank, ha, h⟩ := bind_ok h
      split at h
      · rename_i s₁ t clk sc v dom s₂ ty c b e
        try dsimp only at h
        split at h
        · rename_i ok
          obtain ⟨pos, hp, h⟩ := bind_ok h
          obtain ⟨_, hrp, h⟩ := bind_ok h
          obtain ⟨_, hj, h⟩ := bind_ok h
          obtain ⟨_, hc, h⟩ := bind_ok h
          injection h with eq
          subst eq
          have ⟨sa, _, _⟩ := inferExpr_sound env ctx source _ ha
          have ⟨sv, hv, _, _⟩ := checkExpr_sound env ctx (.idx dom) position pos hp
          refine ⟨⟨rfl,checkClockCompat_compat hc,?_,⟨sa,sv,trivial⟩⟩, rfl,checkClockCompat_compat hc⟩
          unfold CallSound
          repeat apply Or.inr
          exact ⟨rfl,s₁,clk,sc,v,dom,s₂,ty,c,b,e,pos,rfl,ok,hv,requireScalar_eq hrp,checkClockCompat_compat hj⟩
        · simp [CheckM.fail] at h
      · simp [CheckM.fail] at h
  next => simp [CheckM.fail] at h
termination_by sizeOf args * 4

private theorem inferMatchArm_sound (env : ElabEnv) (ctx : LocalCtx) (scrutTy : DeclTy)
    (scrutClk : ClockId) (scrutDeps : List StateDep) (sp : Span) (expectedTy : Option DeclTy)
    (arm : DeclPat × DeclExpr) (tarm : DeclPat × TypedExpr) (ty : DeclTy) (c : ClockId)
    (h : inferMatchArm env ctx scrutTy scrutClk scrutDeps sp expectedTy arm = .ok (tarm, ty, c)) :
    tarm.2.ty = ty ∧ (∀ et, expectedTy = some et → ty = et) ∧
    (∀ vnm b a, tarm.1 = .variant vnm (some b) → ctx.curScope = .agent a → b ≠ a) ∧
    (∃ ctx', bindMatchPat env ctx scrutTy scrutClk scrutDeps sp tarm.1 = .ok ctx' ∧
      typedExprIsCollection ctx' tarm.2 = false ∧ ExprSound env ctx' tarm.2) := by
  cases arm with
  | mk pat body =>
      unfold inferMatchArm at h
      obtain ⟨ctx', hbd, h⟩ := bind_ok h
      have hne := (bindMatchPat_preserves hbd).2.2.2.2
      cases expectedTy with
      | none =>
          dsimp only at h
          obtain ⟨tbody, hb, h⟩ := bind_ok h
          obtain ⟨_, hrb, h⟩ := bind_ok h
          injection h with hEq; injection hEq with h1 h2; injection h2 with hty _
          subst h1; subst hty
          have ⟨sb, _, _⟩ := inferExpr_sound env ctx' body tbody hb
          exact ⟨rfl, (fun _ hnone => by cases hnone), hne, ⟨ctx', hbd, requireScalar_eq hrb, sb⟩⟩
      | some et =>
          dsimp only at h
          obtain ⟨tbody, hb, h⟩ := bind_ok h
          obtain ⟨_, hrb, h⟩ := bind_ok h
          injection h with hEq; injection hEq with h1 h2; injection h2 with hty _
          subst h1; subst hty
          have ⟨sb, htb, _, _⟩ := checkExpr_sound env ctx' et body tbody hb
          exact ⟨rfl, fun et' heq => by injection heq with heq'; subst heq'; exact htb, hne, ⟨ctx', hbd, requireScalar_eq hrb, sb⟩⟩
termination_by sizeOf arm * 4

private theorem inferMatchArms_sound (env : ElabEnv) (ctx : LocalCtx) (scrutTy : DeclTy)
    (scrutClk : ClockId) (scrutDeps : List StateDep) (sp : Span)
    (arms : List (DeclPat × DeclExpr)) (tarms : List (DeclPat × TypedExpr))
    (resTy : DeclTy) (c : ClockId)
    (h : inferMatchArms env ctx scrutTy scrutClk scrutDeps sp arms = .ok (tarms, resTy, c)) :
    ArmListSound env ctx scrutTy scrutClk scrutDeps resTy tarms := by
  unfold inferMatchArms at h
  cases arms with
  | nil => simp [CheckM.fail] at h
  | cons arm rest =>
      cases rest with
      | nil =>
          dsimp only at h
          obtain ⟨⟨ta, ty, c0⟩, ha, h⟩ := bind_ok h
          injection h with hEq; injection hEq with h1 h2; injection h2 with hty _
          subst h1; subst hty
          have ⟨ht, _, hne, hctx⟩ := inferMatchArm_sound env ctx scrutTy scrutClk scrutDeps sp none arm ta ty c0 ha
          exact ⟨ht, hne, ⟨sp, hctx⟩, trivial⟩
      | cons arm2 rest2 =>
          dsimp only at h
          obtain ⟨⟨ta, ty, c1⟩, ha, h⟩ := bind_ok h
          obtain ⟨⟨more, c2⟩, hm, h⟩ := bind_ok h
          obtain ⟨_, _, h⟩ := bind_ok h
          injection h with hEq; injection hEq with h1 h2; injection h2 with hty _
          subst h1; subst hty
          have ⟨ht, _, hne, hctx⟩ := inferMatchArm_sound env ctx scrutTy scrutClk scrutDeps sp none arm ta ty c1 ha
          have hmore := checkMatchArmsRest_sound env ctx scrutTy scrutClk scrutDeps sp ty (arm2 :: rest2) more c2 hm
          exact ⟨ht, hne, ⟨sp, hctx⟩, hmore⟩
termination_by sizeOf arms * 4 + 1

private theorem checkMatchArmsRest_sound (env : ElabEnv) (ctx : LocalCtx) (scrutTy : DeclTy)
    (scrutClk : ClockId) (scrutDeps : List StateDep) (sp : Span) (expectedTy : DeclTy)
    (arms : List (DeclPat × DeclExpr)) (tarms : List (DeclPat × TypedExpr)) (c : ClockId)
    (h : checkMatchArmsRest env ctx scrutTy scrutClk scrutDeps sp expectedTy arms = .ok (tarms, c)) :
    ArmListSound env ctx scrutTy scrutClk scrutDeps expectedTy tarms := by
  unfold checkMatchArmsRest at h
  cases arms with
  | nil =>
      injection h with hEq; injection hEq with h1 _; subst h1; trivial
  | cons arm rest =>
      dsimp only at h
      obtain ⟨⟨ta, ty, c1⟩, ha, h⟩ := bind_ok h
      obtain ⟨⟨more, c2⟩, hm, h⟩ := bind_ok h
      obtain ⟨_, _, h⟩ := bind_ok h
      injection h with hEq; injection hEq with h1 _; subst h1
      have ⟨ht, het, hne, hctx⟩ := inferMatchArm_sound env ctx scrutTy scrutClk scrutDeps sp (some expectedTy) arm ta ty c1 ha
      have hmore := checkMatchArmsRest_sound env ctx scrutTy scrutClk scrutDeps sp expectedTy rest more c2 hm
      exact ⟨ht.trans (het expectedTy rfl), hne, ⟨sp, hctx⟩, hmore⟩
termination_by sizeOf arms * 4 + 1
end

/-! ### Statement & Program Elaboration Soundness -/

private theorem checkShearTarget_sound (env : ElabEnv) (ctx : LocalCtx) (sp : Span)
    (tgt : ShearTarget) (ty : DeclTy)
    (h : checkShearTarget env ctx sp tgt = .ok ty) :
    ShearTargetSound env ctx tgt ty := by
  cases tgt with
  | varT v =>
      simp only [checkShearTarget] at h
      cases hl : ctx.findLocal v with
      | none => rw [hl] at h; simp [CheckM.fail] at h
      | some lv =>
          rw [hl] at h; dsimp only at h
          cases hlp : lv.isLoopVar with
          | true => rw [hlp] at h; simp [CheckM.fail] at h
          | false =>
              rw [hlp] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
              cases hcol : lv.isCollection with
              | true => rw [hcol] at h; simp [CheckM.fail] at h
              | false =>
                  rw [hcol] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
                  cases hdep : (lv.bindDepth != ctx.loopDepth || lv.boundInBlanket != ctx.blanketBound) with
                  | true => rw [hdep] at h; simp [CheckM.fail] at h
                  | false =>
                      rw [hdep] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
                      obtain ⟨_, hc, h⟩ := bind_ok h
                      injection h with hEq; subst hEq
                      simp only [Bool.or_eq_false_iff, bne_eq_false_iff_eq] at hdep
                      exact ⟨lv, hl, rfl, hlp, hcol, hdep.1, hdep.2, checkClockCompat_compat hc⟩
  | fieldT f i =>
      simp only [checkShearTarget] at h
      cases hf : env.findField f with
      | none => rw [hf] at h; simp [CheckM.fail] at h
      | some fi =>
          rw [hf] at h; dsimp only at h
          cases hpd : env.findProdDom fi.dom with
          | some _ => rw [hpd] at h; simp [CheckM.fail] at h
          | none =>
              rw [hpd] at h; simp only [Option.isSome_none, Bool.false_eq_true, ↓reduceIte] at h
              cases hl : ctx.findLocal i with
              | none => rw [hl] at h; simp [CheckM.fail] at h
              | some li =>
                  rw [hl] at h; dsimp only at h
                  cases hty : (li.ty != .idx fi.dom) with
                  | true => rw [hty] at h; simp [CheckM.fail] at h
                  | false =>
                      rw [hty] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
                      have hli : li.ty = .idx fi.dom := by
                        cases heq : (li.ty == .idx fi.dom) with
                        | true => exact declTy_beq_eq heq
                        | false => simp [bne, heq] at hty
                      cases hbk : blanketWriteOk ctx.curScope fi.blanket i with
                      | false => rw [hbk] at h; simp [CheckM.fail] at h
                      | true =>
                          rw [hbk] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                          obtain ⟨_, hc, h⟩ := bind_ok h
                          injection h with hEq; subst hEq
                          exact ⟨fi, li, hf, hpd, hl, hli, rfl, checkClockCompat_compat hc, hbk⟩
  | field2T f i j =>
      simp only [checkShearTarget] at h
      cases hf : env.findField f with
      | none => rw [hf] at h; simp [CheckM.fail] at h
      | some fi =>
          rw [hf] at h; dsimp only at h
          cases hpd : env.findProdDom fi.dom with
          | none => rw [hpd] at h; simp [CheckM.fail] at h
          | some pr =>
              rcases pr with ⟨d1, d2⟩; rw [hpd] at h; dsimp only at h
              cases hli : ctx.findLocal i with
              | none => rw [hli] at h; simp [CheckM.fail] at h
              | some li =>
                  cases hlj : ctx.findLocal j with
                  | none => rw [hli, hlj] at h; simp [CheckM.fail] at h
                  | some lj =>
                      rw [hli, hlj] at h; dsimp only at h
                      cases ht1 : (li.ty != .idx d1) with
                      | true => rw [ht1] at h; simp [CheckM.fail] at h
                      | false =>
                          rw [ht1] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
                          have hl1 : li.ty = .idx d1 := by
                            cases heq : (li.ty == .idx d1) with
                            | true => exact declTy_beq_eq heq
                            | false => simp [bne, heq] at ht1
                          cases ht2 : (lj.ty != .idx d2) with
                          | true => rw [ht2] at h; simp [CheckM.fail] at h
                          | false =>
                              rw [ht2] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
                              have hl2 : lj.ty = .idx d2 := by
                                cases heq : (lj.ty == .idx d2) with
                                | true => exact declTy_beq_eq heq
                                | false => simp [bne, heq] at ht2
                              cases hbk : blanketWriteOk ctx.curScope fi.blanket i with
                              | false => rw [hbk] at h; simp [CheckM.fail] at h
                              | true =>
                                  rw [hbk] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                                  obtain ⟨_, hc, h⟩ := bind_ok h
                                  injection h with hEq; subst hEq
                                  exact ⟨fi, d1, d2, li, lj, hf, hpd, hli, hlj, hl1, hl2, rfl, checkClockCompat_compat hc, hbk⟩
  | entityT e i fld =>
      simp only [checkShearTarget] at h
      cases he : env.findEntity e with
      | none => rw [he] at h; simp [CheckM.fail] at h
      | some ei =>
          rw [he] at h; dsimp only at h
          cases hpd : env.findProdDom ei.dom with
          | some _ => rw [hpd] at h; simp [CheckM.fail] at h
          | none =>
              rw [hpd] at h; simp only [Option.isSome_none, Bool.false_eq_true, ↓reduceIte] at h
              cases hff : ei.fields.find? (fun p => p.1 == fld) with
              | none => rw [hff] at h; simp [CheckM.fail] at h
              | some pr =>
                  rcases pr with ⟨fnm, fty⟩; rw [hff] at h; dsimp only at h
                  cases hl : ctx.findLocal i with
                  | none => rw [hl] at h; simp [CheckM.fail] at h
                  | some li =>
                      rw [hl] at h; dsimp only at h
                      cases hty : (li.ty != .idx ei.dom) with
                      | true => rw [hty] at h; simp [CheckM.fail] at h
                      | false =>
                          rw [hty] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
                          have hli : li.ty = .idx ei.dom := by
                            cases heq : (li.ty == .idx ei.dom) with
                            | true => exact declTy_beq_eq heq
                            | false => simp [bne, heq] at hty
                          cases hbk : blanketWriteOk ctx.curScope ei.blanket i with
                          | false => rw [hbk] at h; simp [CheckM.fail] at h
                          | true =>
                              rw [hbk] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                              obtain ⟨_, hc, h⟩ := bind_ok h
                              injection h with hEq; subst hEq
                              exact ⟨ei, (fnm, fty), li, he, hpd, hff, rfl, hl, hli, checkClockCompat_compat hc, hbk⟩
  | entity2T e i j fld =>
      simp only [checkShearTarget] at h
      cases he : env.findEntity e with
      | none => rw [he] at h; simp [CheckM.fail] at h
      | some ei =>
          rw [he] at h; dsimp only at h
          cases hpd : env.findProdDom ei.dom with
          | none => rw [hpd] at h; simp [CheckM.fail] at h
          | some pr =>
              rcases pr with ⟨d1, d2⟩; rw [hpd] at h; dsimp only at h
              cases hff : ei.fields.find? (fun p => p.1 == fld) with
              | none => rw [hff] at h; simp [CheckM.fail] at h
              | some pr2 =>
                  rcases pr2 with ⟨fnm, fty⟩; rw [hff] at h; dsimp only at h
                  cases hli : ctx.findLocal i with
                  | none => rw [hli] at h; simp [CheckM.fail] at h
                  | some li =>
                      cases hlj : ctx.findLocal j with
                      | none => rw [hli, hlj] at h; simp [CheckM.fail] at h
                      | some lj =>
                          rw [hli, hlj] at h; dsimp only at h
                          cases ht1 : (li.ty != .idx d1) with
                          | true => rw [ht1] at h; simp [CheckM.fail] at h
                          | false =>
                              rw [ht1] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
                              have hl1 : li.ty = .idx d1 := by
                                cases heq : (li.ty == .idx d1) with
                                | true => exact declTy_beq_eq heq
                                | false => simp [bne, heq] at ht1
                              cases ht2 : (lj.ty != .idx d2) with
                              | true => rw [ht2] at h; simp [CheckM.fail] at h
                              | false =>
                                  rw [ht2] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
                                  have hl2 : lj.ty = .idx d2 := by
                                    cases heq : (lj.ty == .idx d2) with
                                    | true => exact declTy_beq_eq heq
                                    | false => simp [bne, heq] at ht2
                                  cases hbk : blanketWriteOk ctx.curScope ei.blanket i with
                                  | false => rw [hbk] at h; simp [CheckM.fail] at h
                                  | true =>
                                      rw [hbk] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                                      obtain ⟨_, hc, h⟩ := bind_ok h
                                      injection h with hEq; subst hEq
                                      exact ⟨ei, d1, d2, (fnm, fty), li, lj, he, hpd, hff, rfl, hli, hlj, hl1, hl2, checkClockCompat_compat hc, hbk⟩

mutual
private theorem elabDynStmt_sound (env : ElabEnv) (ctx : LocalCtx) (s : DynStmt)
    (ts : TypedDynStmt) (ctx' : LocalCtx)
    (h : elabDynStmt env ctx s = .ok (ts, ctx')) :
    StmtSound env ctx ts ∧ ctx' = nextCtxAfterStmt ctx ts := by
  unfold elabDynStmt at h
  cases s with
  | letS sp x e =>
      dsimp only at h
      obtain ⟨te, he, h⟩ := bind_ok h
      obtain ⟨_, hc, h⟩ := bind_ok h
      obtain ⟨ctx1, hbd, h⟩ := bind_ok h
      injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
      have ⟨se, _, _⟩ := inferExpr_sound env ctx e te he
      have ⟨hctxEq, hne⟩ := (bindLocalChecked_preserves hbd).2.2.2.2.2.1 rfl
      exact ⟨⟨rfl, rfl, checkClockCompat_compat hc, se, hne⟩, hctxEq⟩
  | store sp f i rhs =>
      dsimp only at h
      cases hw : ctx.rewind with
      | landauer =>
          have yes : (RewindMode.landauer == RewindMode.landauer) = true := rfl
          simp [hw,yes,CheckM.fail] at h
      | none =>
          rw [hw] at h
          have no : (RewindMode.none == RewindMode.landauer) = false := rfl
          simp only [no, Bool.false_eq_true, ↓reduceIte] at h
          obtain ⟨ty, ht, h⟩ := bind_ok h
          obtain ⟨v, hv, h⟩ := bind_ok h
          obtain ⟨_, hs, h⟩ := bind_ok h
          obtain ⟨_, hc, h⟩ := bind_ok h
          injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
          have ⟨sr, hty, _, _⟩ := checkExpr_sound env ctx ty rhs v hv
          exact ⟨⟨rfl,rfl,hw,checkClockCompat_compat hc,
            checkShearTarget_sound env ctx sp (.fieldT f i) ty ht,hty,requireScalar_eq hs,sr⟩, rfl⟩
  | shear sp tgt op rhs =>
      dsimp only at h
      obtain ⟨tgtTy, htgt, h⟩ := bind_ok h
      cases hop : shearOpValidForTy op tgtTy with
      | false => rw [hop] at h; simp [CheckM.fail] at h
      | true =>
          rw [hop] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
          obtain ⟨trhs, hr, h⟩ := bind_ok h
          obtain ⟨_, hrr, h⟩ := bind_ok h
          obtain ⟨_, hc, h⟩ := bind_ok h
          cases hm : (typedExprMentionsTarget tgt trhs || (exprStateDeps ctx trhs).contains (shearTargetDep tgt)) with
          | true => rw [hm] at h; simp [CheckM.fail] at h
          | false =>
              rw [hm] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
              injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
              have ⟨hm1, hm2⟩ := Bool.or_eq_false_iff.mp hm
              have ⟨sr, hty, _, _⟩ := checkExpr_sound env ctx tgtTy rhs trhs hr
              exact ⟨⟨rfl, rfl, checkClockCompat_compat hc, checkShearTarget_sound env ctx sp tgt tgtTy htgt,
                      hop, hty, requireScalar_eq hrr, hm1, hm2, sr⟩, rfl⟩
  | flux sp fn u v q =>
      dsimp only at h
      cases hf : env.findField fn with
      | none => rw [hf] at h; simp [CheckM.fail] at h
      | some fi =>
          rw [hf] at h; dsimp only at h
          cases hnum : fi.ty.isNumeric with
          | false => rw [hnum] at h; simp [CheckM.fail] at h
          | true =>
              rw [hnum] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
              cases hed : ctx.hasEdgePair u v fi.dom with
              | false => rw [hed] at h; simp [CheckM.fail] at h
              | true =>
                  rw [hed] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                  cases hlu : ctx.findLocal u with
                  | none => rw [hlu] at h; simp [CheckM.fail] at h
                  | some lu =>
                      cases hlv : ctx.findLocal v with
                      | none => rw [hlu, hlv] at h; simp [CheckM.fail] at h
                      | some lv =>
                          rw [hlu, hlv] at h; dsimp only at h
                          cases hty : (lu.ty != .idx fi.dom || lv.ty != .idx fi.dom) with
                          | true => rw [hty] at h; simp [CheckM.fail] at h
                          | false =>
                              rw [hty] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
                              have ⟨h1, h2⟩ := Bool.or_eq_false_iff.mp hty
                              have hluTy : lu.ty = .idx fi.dom := by
                                cases heq : (lu.ty == .idx fi.dom) with
                                | true => exact declTy_beq_eq heq
                                | false => simp [bne, heq] at h1
                              have hlvTy : lv.ty = .idx fi.dom := by
                                cases heq : (lv.ty == .idx fi.dom) with
                                | true => exact declTy_beq_eq heq
                                | false => simp [bne, heq] at h2
                              cases hbk : (!blanketWriteOk ctx.curScope fi.blanket u || !blanketWriteOk ctx.curScope fi.blanket v) with
                              | true => rw [hbk] at h; simp [CheckM.fail] at h
                              | false =>
                                  rw [hbk] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
                                  have ⟨hbu, hbv⟩ := Bool.or_eq_false_iff.mp hbk
                                  simp only [Bool.not_eq_false'] at hbu hbv
                                  obtain ⟨_, hc1, h⟩ := bind_ok h
                                  obtain ⟨tq, hq, h⟩ := bind_ok h
                                  obtain ⟨_, hrq, h⟩ := bind_ok h
                                  obtain ⟨_, hc2, h⟩ := bind_ok h
                                  injection h with hEq; injection hEq with h1' h2'; subst h1'; subst h2'
                                  have ⟨sq, htq, _, _⟩ := checkExpr_sound env ctx fi.ty q tq hq
                                  exact ⟨⟨rfl, rfl, checkClockCompat_compat hc2, htq, requireScalar_eq hrq, sq,
                                          ⟨fi, lu, lv, hf, rfl, rfl, hnum, checkClockCompat_compat hc1,
                                           hed, hlu, hluTy, hlv, hlvTy, hbu, hbv⟩⟩, rfl⟩
  | forEach sp v dom body =>
      dsimp only at h
      cases hd : env.hasDom dom with
      | false => rw [hd] at h; simp [CheckM.fail] at h
      | true =>
          rw [hd] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
          obtain ⟨ctx1, hbd, h⟩ := bind_ok h
          obtain ⟨tbody, hb, h⟩ := bind_ok h
          injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
          have ⟨hctxEq, hbb⟩ := (bindLocalChecked_preserves hbd).2.2.2.2.2.2 rfl
          have sb := elabDynStmtList_sound env ctx1 body tbody hb
          rw [hctxEq] at sb
          exact ⟨⟨rfl, rfl, hd, hbb, sb⟩, rfl⟩
  | forEdge sp u v edgeDom body =>
      dsimp only at h
      cases heq : (u == v) with
      | true => rw [heq] at h; simp [CheckM.fail] at h
      | false =>
          rw [heq] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
          have huv : u ≠ v := fun he => by rw [he] at heq; simp at heq
          cases hed : env.findEdgeDom edgeDom with
          | none => rw [hed] at h; simp [CheckM.fail] at h
          | some edi =>
              rw [hed] at h; dsimp only at h
              split at h
              · simp [CheckM.fail] at h
              · rename_i hrad
                have hle : edi.radius ≤ ctx.curLocality := Nat.not_lt.mp hrad
                cases hsh : (match ctx.curScope with | .agent a => u == a || v == a | .world => false) with
                | true => rw [hsh] at h; simp [CheckM.fail] at h
                | false =>
                    rw [hsh] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
                    obtain ⟨tbody, hb, h⟩ := bind_ok h
                    injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
                    have hne : ∀ a, ctx.curScope = .agent a → u ≠ a ∧ v ≠ a := by
                      intro a hsc
                      rw [hsc] at hsh
                      simp only [Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hsh
                      exact hsh
                    exact ⟨⟨rfl, rfl, huv, hle, hne, ⟨edi, hed, rfl, rfl⟩,
                            elabDynStmtList_sound env (ctx.pushEdgePair u v edi.baseDom) body tbody hb⟩, rfl⟩
  | spawn sp p init =>
      dsimp only at h
      cases hsc : ctx.curScope with
      | agent _ => rw [hsc] at h; simp [CheckM.fail] at h
      | world =>
          rw [hsc] at h; dsimp only at h
          cases hp : env.findPool p with
          | none => rw [hp] at h; simp [CheckM.fail] at h
          | some n =>
              rw [hp] at h; dsimp only at h
              obtain ⟨ti, hi, h⟩ := bind_ok h
              obtain ⟨_, hri, h⟩ := bind_ok h
              obtain ⟨_, hc, h⟩ := bind_ok h
              injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
              have ⟨si, _, _⟩ := inferExpr_sound env ctx init ti hi
              exact ⟨⟨rfl, hsc.symm, hsc, checkClockCompat_compat hc, by simp [hp], requireScalar_eq hri, si⟩, rfl⟩
  | retire sp p idx =>
      dsimp only at h
      cases hsc : ctx.curScope with
      | agent _ => rw [hsc] at h; simp [CheckM.fail] at h
      | world =>
          rw [hsc] at h; dsimp only at h
          cases hp : env.findPool p with
          | none => rw [hp] at h; simp [CheckM.fail] at h
          | some n =>
              rw [hp] at h; dsimp only at h
              cases hl : ctx.findLocal idx with
              | none => rw [hl] at h; simp [CheckM.fail] at h
              | some li =>
                  rw [hl] at h; dsimp only at h
                  cases hty : (li.ty != .idx p) with
                  | true => rw [hty] at h; simp [CheckM.fail] at h
                  | false =>
                      rw [hty] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
                      injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
                      have hli : li.ty = .idx p := by
                        cases heq : (li.ty == .idx p) with
                        | true => exact declTy_beq_eq heq
                        | false => simp [bne, heq] at hty
                      exact ⟨⟨rfl, hsc.symm, hsc, by simp [hp], ⟨li, hl, hli⟩⟩, rfl⟩
  | pushChan sp ch val =>
      dsimp only at h
      cases hsc : ctx.curScope with
      | agent _ => rw [hsc] at h; simp [CheckM.fail] at h
      | world =>
          rw [hsc] at h; dsimp only at h
          cases hch : env.findChannel ch with
          | none => rw [hch] at h; simp [CheckM.fail] at h
          | some ci =>
              rw [hch] at h; dsimp only at h
              cases hdir : (ci.dir != .output) with
              | true => rw [hdir] at h; simp [CheckM.fail] at h
              | false =>
                  rw [hdir] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
                  have hciDir : ci.dir = .output := by
                    cases hd : ci.dir with
                    | output => rfl
                    | input => rw [hd] at hdir; cases hdir
                  obtain ⟨tv, hv, h⟩ := bind_ok h
                  obtain ⟨_, hrv, h⟩ := bind_ok h
                  obtain ⟨_, hc, h⟩ := bind_ok h
                  injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
                  have ⟨sv, htv, _, _⟩ := checkExpr_sound env ctx ci.ty val tv hv
                  exact ⟨⟨rfl, hsc.symm, hsc, checkClockCompat_compat hc, requireScalar_eq hrv, sv,
                          ⟨ci, hch, hciDir, htv⟩⟩, rfl⟩
  | popChan sp b ch =>
      dsimp only at h
      cases hsc : ctx.curScope with
      | agent _ => rw [hsc] at h; simp [CheckM.fail] at h
      | world =>
          rw [hsc] at h; dsimp only at h
          cases hch : env.findChannel ch with
          | none => rw [hch] at h; simp [CheckM.fail] at h
          | some ci =>
              rw [hch] at h; dsimp only at h
              cases hdir : (ci.dir != .input) with
              | true => rw [hdir] at h; simp [CheckM.fail] at h
              | false =>
                  rw [hdir] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
                  have hciDir : ci.dir = .input := by
                    cases hd : ci.dir with
                    | input => rfl
                    | output => rw [hd] at hdir; cases hdir
                  obtain ⟨ctx1, hbd, h⟩ := bind_ok h
                  injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
                  have ⟨hctxEq, _⟩ := (bindLocalChecked_preserves hbd).2.2.2.2.2.1 rfl
                  exact ⟨⟨rfl, hsc.symm, hsc, ⟨ci, hch, hciDir, rfl⟩⟩, hctxEq⟩
termination_by sizeOf s

private theorem elabDynStmtList_sound (env : ElabEnv) (ctx : LocalCtx)
    (ss : List DynStmt) (tss : List TypedDynStmt)
    (h : elabDynStmtList env ctx ss = .ok tss) :
    StmtListSound env ctx tss := by
  cases ss with
  | nil => unfold elabDynStmtList at h; injection h with hEq; subst hEq; trivial
  | cons s rest =>
      unfold elabDynStmtList at h
      obtain ⟨⟨ts, ctx'⟩, hs, h⟩ := bind_ok h
      obtain ⟨more, hm, h⟩ := bind_ok h
      injection h with hEq; subst hEq
      have ⟨hst, hctxEq⟩ := elabDynStmt_sound env ctx s ts ctx' hs
      rw [hctxEq] at hm
      exact ⟨hst, elabDynStmtList_sound env (nextCtxAfterStmt ctx ts) rest more hm⟩
termination_by sizeOf ss
end

private theorem mapM_checkTestAssert_sound (env : ElabEnv) (ctx : LocalCtx)
    (es : List DeclExpr) (tes : List TypedExpr)
    (h : es.mapM (fun e => do let te ← checkExpr env ctx .bool e; requireScalar ctx te; .ok te) = .ok tes) :
    ∀ a ∈ tes, ExprSound env ctx a ∧ typedExprIsCollection ctx a = false ∧ a.ty = .bool := by
  induction es generalizing tes with
  | nil =>
      simp only [List.mapM, List.mapM.loop, pure, Except.pure, List.reverse_nil] at h
      injection h with hEq; subst hEq; intro _ hm; cases hm
  | cons e rest ih =>
      simp only [List.mapM_cons] at h
      obtain ⟨te, he, h⟩ := bind_ok h
      obtain ⟨trest, hr, h⟩ := bind_ok h
      injection h with hEq; subst hEq
      obtain ⟨te', hce, h⟩ := bind_ok he
      obtain ⟨_, hre, h⟩ := bind_ok h
      injection h with hteEq; subst hteEq
      intro a ha
      rcases List.mem_cons.mp ha with rfl | hm
      · have ⟨se, hty, _, _⟩ := checkExpr_sound env ctx .bool e a hce
        exact ⟨se, requireScalar_eq hre, hty⟩
      · exact ih trest hr a hm

private theorem elabWorldItems_sound (env : ElabEnv) (its : List WorldItem)
    (acc acc' : ElabItemsAcc)
    (hStep0 : ∀ st ∈ acc.steps,
      let ctx0 := stepInitCtx st.params st.snapshot
      ExprSound env ctx0 st.body ∧ typedExprIsCollection ctx0 st.body = false ∧ st.body.ty = st.retTy)
    (hDyn0 : ∀ d ∈ acc.dynamics, (env.findClock d.clk).isSome ∧ StmtListSound env (dynInitCtx d) d.body)
    (hLaw0 : ∀ l ∈ acc.laws,
      let ctx0 : LocalCtx := { curClk := l.clk, curScope := .world, pureOnly := false, allowMutate := false }
      ExprSound env ctx0 l.expr ∧ typedExprIsCollection ctx0 l.expr = false ∧ l.expr.ty = .bool)
    (hPrb0 : ∀ pr ∈ acc.probes,
      let ctx0 : LocalCtx := { curClk := pr.clk, curScope := .world, pureOnly := false, allowMutate := false }
      ExprSound env ctx0 pr.expr ∧ typedExprIsCollection ctx0 pr.expr = false)
    (hTst0 : ∀ t ∈ acc.tests, 0 < t.seeds ∧ 0 < t.ticks ∧
      let ctx0 : LocalCtx := { curClk := .always, curScope := .world, pureOnly := false, allowMutate := false, allowLaws := true }
      ∀ a ∈ t.assertions, ExprSound env ctx0 a ∧ typedExprIsCollection ctx0 a = false ∧ a.ty = .bool)
    (h : elabWorldItems env acc its = .ok acc') :
    (∀ d, .shapeDecl d ∈ its → ShapeDeclSound d) ∧
    (∀ st ∈ acc'.steps,
      let ctx0 := stepInitCtx st.params st.snapshot
      ExprSound env ctx0 st.body ∧ typedExprIsCollection ctx0 st.body = false ∧ st.body.ty = st.retTy) ∧
    (∀ d ∈ acc'.dynamics, (env.findClock d.clk).isSome ∧ StmtListSound env (dynInitCtx d) d.body) ∧
    (∀ l ∈ acc'.laws,
      let ctx0 : LocalCtx := { curClk := l.clk, curScope := .world, pureOnly := false, allowMutate := false }
      ExprSound env ctx0 l.expr ∧ typedExprIsCollection ctx0 l.expr = false ∧ l.expr.ty = .bool) ∧
    (∀ pr ∈ acc'.probes,
      let ctx0 : LocalCtx := { curClk := pr.clk, curScope := .world, pureOnly := false, allowMutate := false }
      ExprSound env ctx0 pr.expr ∧ typedExprIsCollection ctx0 pr.expr = false) ∧
    (∀ t ∈ acc'.tests, 0 < t.seeds ∧ 0 < t.ticks ∧
      let ctx0 : LocalCtx := { curClk := .always, curScope := .world, pureOnly := false, allowMutate := false, allowLaws := true }
      ∀ a ∈ t.assertions, ExprSound env ctx0 a ∧ typedExprIsCollection ctx0 a = false ∧ a.ty = .bool) := by
  induction its generalizing acc with
  | nil =>
      unfold elabWorldItems at h; injection h with hEq; subst hEq
      exact ⟨(fun _ hm => by cases hm), hStep0, hDyn0, hLaw0, hPrb0, hTst0⟩
  | cons it rest ih =>
      unfold elabWorldItems at h
      cases it with
      | shapeDecl d =>
          dsimp only at h
          obtain ⟨_, hsh, h⟩ := bind_ok h
          obtain ⟨acc1, hEq', hrest⟩ := bind_ok h
          injection hEq' with hEq; subst hEq
          have ⟨hrSh, hr1, hr2, hr3, hr4, hr5⟩ := ih acc hStep0 hDyn0 hLaw0 hPrb0 hTst0 hrest
          refine ⟨?_, hr1, hr2, hr3, hr4, hr5⟩
          intro d' hd'
          rcases List.mem_cons.mp hd' with h0 | hm
          · injection h0 with hdEq; subst hdEq; exact elabShapeDecl_sound d' hsh
          · exact hrSh d' hm
      | stepDecl d =>
          dsimp only at h
          obtain ⟨ts, hts, h⟩ := bind_ok h
          obtain ⟨acc1, hEq', hrest⟩ := bind_ok h
          injection hEq' with hEq; subst hEq
          unfold elabStepDecl at hts
          obtain ⟨tb, htb, hts⟩ := bind_ok hts
          obtain ⟨_, hrb, hts⟩ := bind_ok hts
          injection hts with htsEq; subst htsEq
          have ⟨sb, hty, _, _⟩ := checkExpr_sound env (stepInitCtx d.params d.snapshot) d.retTy d.body tb htb
          have hStep1 : ∀ st ∈ acc.steps ++ [{ name := d.name, snapshot := d.snapshot, params := d.params, retTy := d.retTy, body := tb, span := d.span }],
              let ctx0 := stepInitCtx st.params st.snapshot
              ExprSound env ctx0 st.body ∧ typedExprIsCollection ctx0 st.body = false ∧ st.body.ty = st.retTy := by
            intro st hst
            rcases List.mem_append.mp hst with hm | hm
            · exact hStep0 st hm
            · simp only [List.mem_singleton] at hm; subst hm
              exact ⟨sb, requireScalar_eq hrb, hty⟩
          have ⟨hrSh, hr1, hr2, hr3, hr4, hr5⟩ := ih { acc with steps := acc.steps ++ [{ name := d.name, snapshot := d.snapshot, params := d.params, retTy := d.retTy, body := tb, span := d.span }] } hStep1 hDyn0 hLaw0 hPrb0 hTst0 hrest
          exact ⟨(fun d' hd' => hrSh d' (by rcases List.mem_cons.mp hd' with h0 | hm; cases h0; exact hm)), hr1, hr2, hr3, hr4, hr5⟩
      | dynamicsDecl d =>
          dsimp only at h
          obtain ⟨td, htd, h⟩ := bind_ok h
          obtain ⟨acc1, hEq', hrest⟩ := bind_ok h
          injection hEq' with hEq; subst hEq
          unfold elabDynamicsDecl at htd
          cases hck : env.findClock d.clk with
          | none => rw [hck] at htd; simp [CheckM.fail] at htd
          | some _ =>
              rw [hck] at htd; simp only [Option.isNone_some, Bool.false_eq_true, ↓reduceIte] at htd
              obtain ⟨tbody, hb, htd⟩ := bind_ok htd
              injection htd with htdEq; subst htdEq
              have sb := elabDynStmtList_sound env _ d.body tbody hb
              let tdVal : TypedDynamicsDecl :=
                { name := d.name, clk := d.clk, locality := d.locality, rewind := d.rewind,
                  scope := match d.blanket with | none => .world | some a => .agent a,
                  body := tbody, span := d.span }
              have hDyn1 : ∀ x ∈ acc.dynamics ++ [tdVal],
                  (env.findClock x.clk).isSome ∧ StmtListSound env (dynInitCtx x) x.body := by
                intro x hx
                rcases List.mem_append.mp hx with hm | hm
                · exact hDyn0 x hm
                · simp only [List.mem_singleton] at hm; subst hm
                  exact ⟨by simp [tdVal, hck], sb⟩
              have ⟨hrSh, hr1, hr2, hr3, hr4, hr5⟩ := ih { acc with dynamics := acc.dynamics ++ [tdVal] } hStep0 hDyn1 hLaw0 hPrb0 hTst0 hrest
              exact ⟨(fun d' hd' => hrSh d' (by rcases List.mem_cons.mp hd' with h0 | hm; cases h0; exact hm)), hr1, hr2, hr3, hr4, hr5⟩
      | lawDecl d =>
          dsimp only at h
          obtain ⟨tl, htl, h⟩ := bind_ok h
          obtain ⟨acc1, hEq', hrest⟩ := bind_ok h
          injection hEq' with hEq; subst hEq
          unfold elabLawDecl at htl
          have hlawBody : ∀ clk,
              (do let texpr ← checkExpr env { curClk := clk, curScope := .world, pureOnly := false, allowMutate := false } .bool d.expr
                  requireScalar { curClk := clk, curScope := .world, pureOnly := false, allowMutate := false } texpr
                  .ok ({ name := d.name, clk := clk, expr := texpr, span := d.span } : TypedLawDecl)) = .ok tl →
              let ctx0 : LocalCtx := { curClk := tl.clk, curScope := .world, pureOnly := false, allowMutate := false }
              ExprSound env ctx0 tl.expr ∧ typedExprIsCollection ctx0 tl.expr = false ∧ tl.expr.ty = .bool := by
            intro clk hbody
            obtain ⟨te, hte, hbody⟩ := bind_ok hbody
            obtain ⟨_, hre, hbody⟩ := bind_ok hbody
            injection hbody with htlEq; subst htlEq
            have ⟨se, hty, _, _⟩ := checkExpr_sound env { curClk := clk, curScope := .world, pureOnly := false, allowMutate := false } .bool d.expr te hte
            exact ⟨se, requireScalar_eq hre, hty⟩
          have htlSound :
              let ctx0 : LocalCtx := { curClk := tl.clk, curScope := .world, pureOnly := false, allowMutate := false }
              ExprSound env ctx0 tl.expr ∧ typedExprIsCollection ctx0 tl.expr = false ∧ tl.expr.ty = .bool := by
            cases hc : d.clk with
            | none =>
                rw [hc] at htl; dsimp only at htl
                obtain ⟨clk, hck, hbody⟩ := bind_ok htl
                injection hck with hckEq; subst hckEq
                exact hlawBody .always hbody
            | some c =>
                rw [hc] at htl; dsimp only at htl
                split at htl
                · obtain ⟨clk, hck, hbody⟩ := bind_ok htl
                  injection hck with hckEq; subst hckEq
                  exact hlawBody (.clk c) hbody
                · simp [Bind.bind, Except.bind, CheckM.fail] at htl
          have hLaw1 : ∀ l ∈ acc.laws ++ [tl],
              let ctx0 : LocalCtx := { curClk := l.clk, curScope := .world, pureOnly := false, allowMutate := false }
              ExprSound env ctx0 l.expr ∧ typedExprIsCollection ctx0 l.expr = false ∧ l.expr.ty = .bool := by
            intro l hl
            rcases List.mem_append.mp hl with hm | hm
            · exact hLaw0 l hm
            · simp only [List.mem_singleton] at hm; subst hm; exact htlSound
          have ⟨hrSh, hr1, hr2, hr3, hr4, hr5⟩ := ih { acc with laws := acc.laws ++ [tl] } hStep0 hDyn0 hLaw1 hPrb0 hTst0 hrest
          exact ⟨(fun d' hd' => hrSh d' (by rcases List.mem_cons.mp hd' with h0 | hm; cases h0; exact hm)), hr1, hr2, hr3, hr4, hr5⟩
      | probeDecl d =>
          dsimp only at h
          obtain ⟨tp, htp, h⟩ := bind_ok h
          obtain ⟨acc1, hEq', hrest⟩ := bind_ok h
          injection hEq' with hEq; subst hEq
          unfold elabProbeDecl at htp
          have hprbBody : ∀ clk,
              (do let texpr ← inferExpr env { curClk := clk, curScope := .world, pureOnly := false, allowMutate := false } d.expr
                  requireScalar { curClk := clk, curScope := .world, pureOnly := false, allowMutate := false } texpr
                  .ok ({ name := d.name, clk := clk, expr := texpr, span := d.span } : TypedProbeDecl)) = .ok tp →
              let ctx0 : LocalCtx := { curClk := tp.clk, curScope := .world, pureOnly := false, allowMutate := false }
              ExprSound env ctx0 tp.expr ∧ typedExprIsCollection ctx0 tp.expr = false := by
            intro clk hbody
            obtain ⟨te, hte, hbody⟩ := bind_ok hbody
            obtain ⟨_, hre, hbody⟩ := bind_ok hbody
            injection hbody with htpEq; subst htpEq
            have ⟨se, _, _⟩ := inferExpr_sound env { curClk := clk, curScope := .world, pureOnly := false, allowMutate := false } d.expr te hte
            exact ⟨se, requireScalar_eq hre⟩
          have htpSound :
              let ctx0 : LocalCtx := { curClk := tp.clk, curScope := .world, pureOnly := false, allowMutate := false }
              ExprSound env ctx0 tp.expr ∧ typedExprIsCollection ctx0 tp.expr = false := by
            cases hc : d.clk with
            | none =>
                rw [hc] at htp; dsimp only at htp
                obtain ⟨clk, hck, hbody⟩ := bind_ok htp
                injection hck with hckEq; subst hckEq
                exact hprbBody .always hbody
            | some c =>
                rw [hc] at htp; dsimp only at htp
                split at htp
                · obtain ⟨clk, hck, hbody⟩ := bind_ok htp
                  injection hck with hckEq; subst hckEq
                  exact hprbBody (.clk c) hbody
                · simp [Bind.bind, Except.bind, CheckM.fail] at htp
          have hPrb1 : ∀ pr ∈ acc.probes ++ [tp],
              let ctx0 : LocalCtx := { curClk := pr.clk, curScope := .world, pureOnly := false, allowMutate := false }
              ExprSound env ctx0 pr.expr ∧ typedExprIsCollection ctx0 pr.expr = false := by
            intro pr hpr
            rcases List.mem_append.mp hpr with hm | hm
            · exact hPrb0 pr hm
            · simp only [List.mem_singleton] at hm; subst hm; exact htpSound
          have ⟨hrSh, hr1, hr2, hr3, hr4, hr5⟩ := ih { acc with probes := acc.probes ++ [tp] } hStep0 hDyn0 hLaw0 hPrb1 hTst0 hrest
          exact ⟨(fun d' hd' => hrSh d' (by rcases List.mem_cons.mp hd' with h0 | hm; cases h0; exact hm)), hr1, hr2, hr3, hr4, hr5⟩
      | testDecl d =>
          dsimp only at h
          obtain ⟨tt, htt, h⟩ := bind_ok h
          obtain ⟨acc1, hEq', hrest⟩ := bind_ok h
          injection hEq' with hEq; subst hEq
          unfold elabTestDecl at htt
          cases hpos : (d.seeds == 0 || d.ticks == 0) with
          | true => rw [hpos] at htt; simp [CheckM.fail] at htt
          | false =>
              rw [hpos] at htt; simp only [Bool.false_eq_true, ↓reduceIte] at htt
              have ⟨hs0, ht0⟩ := Bool.or_eq_false_iff.mp hpos
              have hsPos : 0 < d.seeds := by
                have hne : d.seeds ≠ 0 := fun h0 => by rw [h0] at hs0; simp at hs0
                omega
              have htPos : 0 < d.ticks := by
                have hne : d.ticks ≠ 0 := fun h0 => by rw [h0] at ht0; simp at ht0
                omega
              obtain ⟨tas, htas, htt⟩ := bind_ok htt
              injection htt with httEq; subst httEq
              have hasSound := mapM_checkTestAssert_sound env { curClk := .always, curScope := .world, pureOnly := false, allowMutate := false, allowLaws := true } d.assertions tas htas
              have hTst1 : ∀ t ∈ acc.tests ++ [{ name := d.name, seeds := d.seeds, ticks := d.ticks, assertions := tas, span := d.span }],
                  0 < t.seeds ∧ 0 < t.ticks ∧
                  let ctx0 : LocalCtx := { curClk := .always, curScope := .world, pureOnly := false, allowMutate := false, allowLaws := true }
                  ∀ a ∈ t.assertions, ExprSound env ctx0 a ∧ typedExprIsCollection ctx0 a = false ∧ a.ty = .bool := by
                intro t ht
                rcases List.mem_append.mp ht with hm | hm
                · exact hTst0 t hm
                · simp only [List.mem_singleton] at hm; subst hm
                  exact ⟨hsPos, htPos, hasSound⟩
              have ⟨hrSh, hr1, hr2, hr3, hr4, hr5⟩ := ih { acc with tests := acc.tests ++ [_] } hStep0 hDyn0 hLaw0 hPrb0 hTst1 hrest
              exact ⟨(fun d' hd' => hrSh d' (by rcases List.mem_cons.mp hd' with h0 | hm; cases h0; exact hm)), hr1, hr2, hr3, hr4, hr5⟩
      | importDecl _ | typeDecl _ | indexDecl _ | poolDecl _ | clockDecl _ | fieldDecl _
      | channelDecl _ | entityDecl _ | htableDecl _ | cortexDecl _ | tuneDecl _ | bundleDecl _ =>
          dsimp only at h
          obtain ⟨acc1, hEq', hrest⟩ := bind_ok h
          injection hEq' with hEq; subst hEq
          have ⟨hrSh, hr1, hr2, hr3, hr4, hr5⟩ := ih acc hStep0 hDyn0 hLaw0 hPrb0 hTst0 hrest
          exact ⟨(fun d' hd' => hrSh d' (by rcases List.mem_cons.mp hd' with h0 | hm; cases h0; exact hm)), hr1, hr2, hr3, hr4, hr5⟩

/-- **Theorem (`elabDeclProg_sound`)**:
    Every program accepted by `elabDeclProg` satisfies `TypedProgSound`:
    - `TopologiesWF` (`SpaceKind.wf = true` for every index/product/pool domain)
    - `ShapeDeclSound` (`vec3<numeric>` param, numeric return, unique lets, positive `rep` periods)
    - `TypeGraphAcyclic`, `ClockGraphAcyclic`, and `StepGraphAcyclic`
    - Full bidirectional type, collection-rank, variable-binding, purity/mutation, `prev`
      state-backedness, `idx<Dom>`, `blanket(a)` read/write/htable/anti-shadowing, Lustre clock,
      `shear`/`rewind: landauer` bijectivity, `flux` conservation, and `locality` soundness across
      every `step`, `dynamics`, `law`, `probe`, and `test`. -/
theorem elabDeclProg_sound (p : DeclProg) (tp : TypedDeclProg)
    (h : elabDeclProg p = .ok tp) : TypedProgSound tp := by
  unfold elabDeclProg at h
  obtain ⟨env1, hp1, h⟩ := bind_ok h
  obtain ⟨env, hp2, h⟩ := bind_ok h
  obtain ⟨_, _, h⟩ := bind_ok h
  obtain ⟨_, hta, h⟩ := bind_ok h
  obtain ⟨_, hca, h⟩ := bind_ok h
  obtain ⟨_, hsa, h⟩ := bind_ok h
  obtain ⟨_, hscene, h⟩ := bind_ok h
  obtain ⟨acc, hacc, h⟩ := bind_ok h
  injection h with hEq; subst hEq
  have hwf1 := collectDeclsPass1_wf p.items env1 hp1
  have htopEq := collectDeclsPass2_preserves_topologies (collectWriterClocks p.items) env1 p.items env hp2
  have htopWF : TopologiesWF env := fun e hm => hwf1 e (htopEq ▸ hm)
  have ⟨hsh, h1, h2, h3, h4, h5⟩ := elabWorldItems_sound env p.items {} acc
    (fun _ hm => by cases hm) (fun _ hm => by cases hm) (fun _ hm => by cases hm)
    (fun _ hm => by cases hm) (fun _ hm => by cases hm) hacc
  exact ⟨htopWF, hsh, checkTypeGraphAcyclic_sound p.items hta,
         checkClockGraphAcyclic_sound p.items hca, checkStepGraphAcyclic_sound p.items hsa, SceneAccess.check_sound hscene,
         h1, h2, h3, h4, h5⟩

end WrelaLang
