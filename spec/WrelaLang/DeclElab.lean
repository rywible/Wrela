/-
  WrelaLang.DeclElab — Bidirectional Type, Index, Clock, Blanket, Shear, Flux, SOAC &
  Locality Elaborator for `.Wrela 2.0` (Phase 34).

  Replaces the permissive legacy pass with a strict bidirectional elaborator returning
  a fully typed AST (`TypedDeclProg`) or exact spanned `WrelaCore.Diag` codes:
  - `E3001`: Type mismatch (operands, calls, `vec3`, `if`/`match`, `step` return, `law`/`test` bool).
  - `E3002`: Unknown identifier (var, step, shape, builtin, domain, pool, clock, field, entity, channel, htable, type).
  - `E3003`: Duplicate declaration or unknown entity/record field.
  - `E3004`: Index domain mismatch, non-pow2 `morton3d`, zero-size domain/pool/channel/htable, or invalid `idx<Dom>`.
  - `E3005`: Blanket isolation violation (`blanket(a)` accessing raw `@world`, `@actuator` reads, `@sensorium` writes, or cross-agent `b ≠ a`).
  - `E3006`: Lustre clock mismatch without `hold`, or `prev` on non-state-backed expression.
  - `E3007`: Non-exhaustive `match` or invalid variant/payload pattern.
  - `E3008`: Non-bijective `shear` (target appears in RHS) or incompatible `+=`/`^=` type.
  - `E3009`: Non-conserving `flux` (outside matching `for (u, v) : Edge` or domain/type mismatch).
  - `E3010`: Non-associative/non-commutative SOAC operator (`sub` rejected in `reduce`/`scan`/`scatter`).
  - `E3011`: Locality radius exceeded (`forEdge` radius `> dynamics.locality`) or invalid capacity/bound.

  Proves `elabDeclProg_sound`: every accepted `TypedDeclProg` satisfies `TypedProgSound`
  (topologies well-formed, every expression well-typed, every `match` exhaustive, every
  `shear` bijective, every `flux` conserving, every `blanket(a)` isolated, clocks
  consistent, SOACs associative, and locality bounded).

  Strict 3-axiom TCB hygiene: zero `sorry`, `admit`, `axiom`, `native_decide`, `Float`,
  `unsafe`, `partial`, `opaque`, `extern`.
-/
import WrelaCore
import WrelaLang.Topology
import WrelaLang.DeclAST

namespace WrelaLang

open WrelaCore

/-! ## 1. Clocks, Blanket Scopes & Typed AST -/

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

/-- Resolve effective blanket role: explicit `@sensorium`/`@mind`/`@actuator` takes precedence;
    otherwise naming convention (`sensorium*`, `mind*`, `actuator*`) is recognized. -/
def effectiveBlanket (name : String) (explicit : BlanketKind) : BlanketKind :=
  match explicit with
  | .world =>
      if name.startsWith "sensorium" then .sensorium
      else if name.startsWith "mind" then .mind
      else if name.startsWith "actuator" then .actuator
      else .world
  | bk => bk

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
  fields : List FieldInfo := []
  entities : List EntityInfo := []
  htables : List HTableInfo := []
  channels : List ChannelInfo := []
  shapes : List (String × DeclTy × DeclTy) := []
  steps : List (String × List DeclTy × DeclTy) := []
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

def ElabEnv.hasDecl (env : ElabEnv) (nm : String) : Bool :=
  env.declNames.contains nm

/-- Validate that a `DeclTy` references only declared types and index domains. -/
def checkDeclTyValid (env : ElabEnv) (sp : Span) : DeclTy → CheckM Unit
  | .vec3 inner => checkDeclTyValid env sp inner
  | .fiber8 inner =>
      if inner.isNumeric then .ok ()
      else CheckM.fail "E3001" sp s!"`fiber8<T>` requires a numeric scalar element type, got `{repr inner}`"
  | .leech24 => .ok ()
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

/-! ## 3. Local Context & Static Helpers -/

structure LocalVar where
  name : String
  ty : DeclTy
  clk : ClockId
  stateBacked : Bool
  deriving Repr, BEq

structure LocalCtx where
  locals : List LocalVar := []
  edgeBindings : List (String × String × String) := [] -- (u, v, baseDom)
  curClk : ClockId := .always
  curScope : BlanketScope := .world
  curLocality : Nat := 0
  allowLaws : Bool := false
  deriving Repr, BEq

def LocalCtx.findLocal (ctx : LocalCtx) (nm : String) : Option LocalVar :=
  ctx.locals.find? (fun v => v.name == nm)

def LocalCtx.pushLocal (ctx : LocalCtx) (nm : String) (ty : DeclTy)
    (clk : ClockId := .always) (stateBacked : Bool := false) : LocalCtx :=
  { ctx with locals := { name := nm, ty := ty, clk := clk, stateBacked := stateBacked } :: ctx.locals }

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

/-- Check whether a `ShearTarget` name appears free in a `TypedExpr` (for shear bijectivity `E3008`). -/
def shearTargetName : ShearTarget → String
  | .varT v => v
  | .fieldT f _ => f
  | .field2T f _ _ => f
  | .entityT e _ _ => e
  | .entity2T e _ _ _ => e

mutual
def typedExprMentionsName (nm : String) : TypedExpr → Bool
  | .lit _ _ _ _ _ | .boolLit _ _ _ _ | .strLit _ _ _ _ => false
  | .var _ _ _ _ x => x == nm
  | .vec3Lit _ _ _ _ x y z =>
      typedExprMentionsName nm x || typedExprMentionsName nm y || typedExprMentionsName nm z
  | .binop _ _ _ _ _ a b => typedExprMentionsName nm a || typedExprMentionsName nm b
  | .unop _ _ _ _ _ a => typedExprMentionsName nm a
  | .call _ _ _ _ _ args => typedExprListMentionsName nm args
  | .indexGet _ _ _ _ base _ i => base == nm || typedExprMentionsName nm i
  | .indexGet2 _ _ _ _ base _ _ i1 i2 =>
      base == nm || typedExprMentionsName nm i1 || typedExprMentionsName nm i2
  | .entityField _ _ _ _ ent _ i _ => ent == nm || typedExprMentionsName nm i
  | .entityField2 _ _ _ _ ent _ _ i1 i2 _ =>
      ent == nm || typedExprMentionsName nm i1 || typedExprMentionsName nm i2
  | .fieldGet _ _ _ _ base _ => typedExprMentionsName nm base
  | .sliceAll _ _ _ _ ent _ _ => ent == nm
  | .letE _ _ _ _ x v b =>
      typedExprMentionsName nm v || (if x == nm then false else typedExprMentionsName nm b)
  | .ifE _ _ _ _ c t e =>
      typedExprMentionsName nm c || typedExprMentionsName nm t || typedExprMentionsName nm e
  | .matchE _ _ _ _ s arms =>
      typedExprMentionsName nm s || typedArmListMentionsName nm arms
  | .repeatE _ _ _ _ _ acc i b =>
      typedExprMentionsName nm i || (if acc == nm then false else typedExprMentionsName nm b)
  | .foldE _ _ _ _ v _ acc i b =>
      typedExprMentionsName nm i || (if v == nm || acc == nm then false else typedExprMentionsName nm b)
  | .forExpr _ _ _ _ v _ b => if v == nm then false else typedExprMentionsName nm b
  | .soacMap _ _ _ _ v _ b => if v == nm then false else typedExprMentionsName nm b
  | .soacReduce _ _ _ _ _ i s => typedExprMentionsName nm i || typedExprMentionsName nm s
  | .soacScan _ _ _ _ _ i s => typedExprMentionsName nm i || typedExprMentionsName nm s
  | .soacScatter _ _ _ _ _ dst i s =>
      dst == nm || typedExprMentionsName nm i || typedExprMentionsName nm s

def typedExprListMentionsName (nm : String) : List TypedExpr → Bool
  | [] => false
  | e :: es => typedExprMentionsName nm e || typedExprListMentionsName nm es

def typedArmListMentionsName (nm : String) : List (DeclPat × TypedExpr) → Bool
  | [] => false
  | (p, e) :: rest =>
      let shadowed := match p with | .variant _ (some x) => x == nm | _ => false
      (if shadowed then false else typedExprMentionsName nm e) || typedArmListMentionsName nm rest
end

/- More precise shear self-dependence check for entity fields:
    `shear body[a].pos += body[a].vel` is bijective because `.pos` and `.vel` are disjoint
    SoA columns! Only accessing the SAME `(ent, fld)` (or same field/var name) violates bijectivity. -/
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
      | .world | .actuator => false

/-- Check blanket write isolation (`E3005`): inside `BlanketScope.agent a`, only `@mind`
    and `@actuator` state indexed by `a` may be written. -/
def blanketWriteOk (scope : BlanketScope) (bk : BlanketKind) (agentIdxVar : String) : Bool :=
  match scope with
  | .world => true
  | .agent a =>
      match bk with
      | .mind | .actuator => agentIdxVar == a
      | .world | .sensorium => false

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

/-- Check whether `op` is a valid binary operator on operands of type `ty`, returning result type. -/
def binopResultTy (op : DeclBinOp) (ty : DeclTy) : Option DeclTy :=
  match op with
  | .or | .and => if ty == .bool then some .bool else none
  | .eq | .ne =>
      if ty.isNumeric || ty == .bool || ty == .hv4k || (match ty with | .idx _ | .named _ => true | _ => false)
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
  | .bitOr | .bitXor | .bitAnd | .shl | .shr =>
      if ty.isBitwiseInt || ty == .hv4k || ty == .leech24 then some ty
      else match ty with
      | .fiber8 inner => if inner.isBitwiseInt then some (.fiber8 inner) else none
      | _ => none
  | .diff | .at =>
      if ty.isNumeric then some ty else none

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

/-! ## 4. Pass 1: Build Static `ElabEnv` & Validate Declarations -/

def addDeclName (env : ElabEnv) (nm : String) (sp : Span) : CheckM ElabEnv :=
  if env.hasDecl nm then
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
      let defClk := match env.defaultClk, d.rate with
        | .always, .rate1x => ClockId.clk d.name
        | c, _ => c
      .ok { env with clocks := (d.name, d.rate) :: env.clocks, defaultClk := defClk }
  | .shapeDecl d => do
      let env ← addDeclName env d.name d.span
      .ok { env with shapes := (d.name, d.paramTy, d.retTy) :: env.shapes }
  | .stepDecl d => do
      let env ← addDeclName env d.name d.span
      checkUniqueNames (d.params.map Prod.fst) d.span "step parameter"
      .ok { env with steps := (d.name, d.params.map Prod.snd, d.retTy) :: env.steps }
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

/-- Pass 1a: collect types, domains, pools, clocks, shapes, steps, and cortices. -/
def collectDeclsPass1Aux (acc : ElabEnv) : List WorldItem → CheckM ElabEnv
  | [] => .ok acc
  | it :: rest => do
      let acc' ← collectDeclPass1Step acc it
      collectDeclsPass1Aux acc' rest

def collectDeclsPass1 (items : List WorldItem) : CheckM ElabEnv :=
  collectDeclsPass1Aux {} items

/-- Resolve an optional state clock annotation against `env.clocks`. -/
def resolveStateClk (env : ElabEnv) (clkOpt : Option String) (sp : Span) : CheckM ClockId :=
  match clkOpt with
  | none => .ok env.defaultClk
  | some c =>
      if (env.findClock c).isSome then .ok (.clk c)
      else CheckM.fail "E3002" sp s!"unknown clock `{c}`"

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

/-- Single-item step of Pass 1b state registration & type validation. -/
def collectDeclPass2Step (env : ElabEnv) (it : WorldItem) : CheckM ElabEnv :=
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
        let clk ← resolveStateClk env d.clk d.span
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
        let clk ← resolveStateClk env d.clk d.span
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
        let info : HTableInfo := {
          name := d.name, cap := d.cap, probe := d.probe,
          keyTy := d.keyTy, valTy := d.valTy,
          blanket := effectiveBlanket d.name d.blanket }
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

/-- Pass 1b: validate and register state declarations (`field`, `entity`, `htable`, `channel`)
    and validate all type references in `type`, `shape`, `step`, `tune`, `bundle`. -/
def collectDeclsPass2 (env : ElabEnv) : List WorldItem → CheckM ElabEnv
  | [] => .ok env
  | it :: rest => do
      let env' ← collectDeclPass2Step env it
      collectDeclsPass2 env' rest

/-! ## 5. Bidirectional Expression Elaboration (`inferExpr` / `checkExpr`) -/

def checkClockCompat (curClk exprClk : ClockId) (sp : Span) : CheckM ClockId :=
  match ClockId.join curClk exprClk with
  | some c => .ok c
  | none =>
      CheckM.fail "E3006" sp
        s!"clock mismatch between `{repr curClk}` and `{repr exprClk}`; wrap slower/faster state read in `hold(...)`"

def checkIndexArg (_env : ElabEnv) (expectedDom : String) (idx : TypedExpr) (sp : Span) : CheckM Unit :=
  match idx.ty with
  | .idx d =>
      if d == expectedDom then .ok ()
      else CheckM.fail "E3004" sp s!"index domain mismatch: expected `idx<{expectedDom}>`, got `idx<{d}>`"
  | other =>
      CheckM.fail "E3004" sp s!"index expression must have type `idx<{expectedDom}>`, got `{repr other}`"

def bindMatchPat (env : ElabEnv) (ctx : LocalCtx) (scrutTy : DeclTy) (scrutClk : ClockId)
    (sp : Span) (pat : DeclPat) : CheckM LocalCtx :=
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
              | some pty, some b => .ok (ctx.pushLocal b pty scrutClk false)
              | some _, none => CheckM.fail "E3007" sp s!"variant `{vnm}` requires a payload binding"
              | none, some _ => CheckM.fail "E3007" sp s!"nullary variant `{vnm}` does not carry a payload"
          | none => CheckM.fail "E3007" sp s!"unknown enum variant `{vnm}`"
      | _ => CheckM.fail "E3007" sp s!"variant pattern `{vnm}` is invalid for non-enum type `{repr scrutTy}`"

/- Check that `e` matches `expectedTy`, allowing integer literals (`.lit`) to adopt any numeric scalar type. -/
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
            let ty' ← checkExpr env ctx inner y
            let tz ← checkExpr env ctx inner z
            let c1 ← checkClockCompat tx.clk ty'.clk sp
            let c2 ← checkClockCompat c1 tz.clk sp
            let _ ← checkClockCompat ctx.curClk c2 sp
            .ok (.vec3Lit sp inner c2 ctx.curScope tx ty' tz)
          else CheckM.fail "E3001" sp s!"`vec3` element type `{repr inner}` must be numeric"
      | _ => CheckM.fail "E3001" sp s!"type mismatch: expected `{repr expectedTy}`, got `vec3(...)`"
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
          -- Nullary enum variant constructor?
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
      let elemTy := tx.ty
      if !elemTy.isNumeric then
        CheckM.fail "E3001" sp s!"`vec3` components must be numeric, got `{repr elemTy}`"
      else do
        let ty' ← checkExpr env ctx elemTy y
        let tz ← checkExpr env ctx elemTy z
        let c1 ← checkClockCompat tx.clk ty'.clk sp
        let c2 ← checkClockCompat c1 tz.clk sp
        let _ ← checkClockCompat ctx.curClk c2 sp
        .ok (.vec3Lit sp elemTy c2 ctx.curScope tx ty' tz)
  | .unop sp op a =>
      match op with
      | .hold => do
          -- `hold(e)` samples a cross-clock expression and produces `.always` clock.
          let ta ← inferExpr env { ctx with curClk := .always } a
          .ok (.unop sp ta.ty .always ctx.curScope .hold ta)
      | .prev =>
          if !isStateBackedExpr ctx a then
            CheckM.fail "E3006" sp "`prev` may only be applied to state-backed field/entity reads"
          else do
            let ta ← inferExpr env ctx a
            .ok (.unop sp ta.ty ta.clk ctx.curScope .prev ta)
      | .not => do
          let ta ← checkExpr env ctx .bool a
          .ok (.unop sp .bool ta.clk ctx.curScope .not ta)
      | .neg => do
          let ta ← inferExpr env ctx a
          if ta.ty.isNumeric || (match ta.ty with | .vec3 inner => inner.isNumeric | _ => false) then
            .ok (.unop sp ta.ty ta.clk ctx.curScope .neg ta)
          else
            CheckM.fail "E3001" sp s!"unary `-` requires numeric or `vec3` operand, got `{repr ta.ty}`"
      | .bitNot => do
          let ta ← inferExpr env ctx a
          if ta.ty.isBitwiseInt || ta.ty == .hv4k then
            .ok (.unop sp ta.ty ta.clk ctx.curScope .bitNot ta)
          else
            CheckM.fail "E3001" sp s!"bitwise `~` requires integer or `hv4k` operand, got `{repr ta.ty}`"
  | .binop sp op a b => do
      let (ta, tb) ← inferLitPair env ctx a b
      let c ← checkClockCompat ta.clk tb.clk sp
      let _ ← checkClockCompat ctx.curClk c sp
      match binopResultTy op ta.ty with
      | some resTy => .ok (.binop sp resTy c ctx.curScope op ta tb)
      | none =>
          CheckM.fail "E3001" sp s!"operator `{repr op}` is not valid for type `{repr ta.ty}`"
  | .fieldGet sp base fld => do
      let tb ← inferExpr env ctx base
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
      match env.findField arr with
      | none => CheckM.fail "E3002" sp s!"unknown field `{arr}`"
      | some fi =>
          if (env.findProdDom fi.dom).isSome then
            CheckM.fail "E3004" sp s!"field `{arr}` is indexed by product domain `{fi.dom}`; use 2D syntax `{arr}[i, j]`"
          else do
            let ti ← inferExpr env ctx idx
            checkIndexArg env fi.dom ti idx.span
            if !blanketReadOk ctx.curScope fi.blanket ti then
              CheckM.fail "E3005" sp s!"blanket isolation violation: cannot read field `{arr}` in `{repr ctx.curScope}`"
            else do
              let c ← checkClockCompat fi.clk ti.clk sp
              let _ ← checkClockCompat ctx.curClk c sp
              .ok (.indexGet sp fi.ty c ctx.curScope arr fi.dom ti)
  | .indexGet2 sp arr i1 i2 =>
      match env.findField arr with
      | none => CheckM.fail "E3002" sp s!"unknown field `{arr}`"
      | some fi =>
          match env.findProdDom fi.dom with
          | none =>
              CheckM.fail "E3004" sp s!"field `{arr}` domain `{fi.dom}` is not a product domain `A * B`"
          | some (d1, d2) => do
              let t1 ← inferExpr env ctx i1
              let t2 ← inferExpr env ctx i2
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
      match env.findEntity ent with
      | none => CheckM.fail "E3002" sp s!"unknown entity `{ent}`"
      | some ei =>
          if (env.findProdDom ei.dom).isSome then
            CheckM.fail "E3004" sp s!"entity `{ent}` is indexed by product domain `{ei.dom}`; use 2D syntax `{ent}[i, j].{fld}`"
          else
            match ei.fields.find? (fun p => p.1 == fld) with
            | none => CheckM.fail "E3003" sp s!"entity `{ent}` has no field `.{fld}`"
            | some (_, fty) => do
                let ti ← inferExpr env ctx idx
                checkIndexArg env ei.dom ti idx.span
                if !blanketReadOk ctx.curScope ei.blanket ti then
                  CheckM.fail "E3005" sp s!"blanket isolation violation: cannot read `{ent}[...].{fld}` in `{repr ctx.curScope}`"
                else do
                  let c ← checkClockCompat ei.clk ti.clk sp
                  let _ ← checkClockCompat ctx.curClk c sp
                  .ok (.entityField sp fty c ctx.curScope ent ei.dom ti fld)
  | .entityField2 sp ent i1 i2 fld =>
      match env.findEntity ent with
      | none => CheckM.fail "E3002" sp s!"unknown entity `{ent}`"
      | some ei =>
          match env.findProdDom ei.dom with
          | none => CheckM.fail "E3004" sp s!"entity `{ent}` domain `{ei.dom}` is not a product domain `A * B`"
          | some (d1, d2) =>
              match ei.fields.find? (fun p => p.1 == fld) with
              | none => CheckM.fail "E3003" sp s!"entity `{ent}` has no field `.{fld}`"
              | some (_, fty) => do
                  let t1 ← inferExpr env ctx i1
                  let t2 ← inferExpr env ctx i2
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
      match env.findEntity ent with
      | none => CheckM.fail "E3002" sp s!"unknown entity `{ent}` in slice `{ent}[*].{fld}`"
      | some ei =>
          match ei.fields.find? (fun p => p.1 == fld) with
          | none => CheckM.fail "E3003" sp s!"entity `{ent}` has no field `.{fld}`"
          | some (_, fty) =>
              match ctx.curScope with
              | .agent _ => CheckM.fail "E3005" sp s!"blanket isolation violation: whole-entity slice `{ent}[*].{fld}` forbidden inside `blanket`"
              | .world => .ok (.sliceAll sp fty ei.clk ctx.curScope ent ei.dom fld)
  | .letE sp x v b => do
      let tv ← inferExpr env ctx v
      let ctx' := ctx.pushLocal x tv.ty tv.clk (isStateBackedExpr ctx v)
      let tb ← inferExpr env ctx' b
      let c ← checkClockCompat tv.clk tb.clk sp
      .ok (.letE sp tb.ty c ctx.curScope x tv tb)
  | .ifE sp cond thn els => do
      let tc ← checkExpr env ctx .bool cond
      let (tt, te) ← inferLitPair env ctx thn els
      let c1 ← checkClockCompat tc.clk tt.clk sp
      let c2 ← checkClockCompat c1 te.clk sp
      let _ ← checkClockCompat ctx.curClk c2 sp
      .ok (.ifE sp tt.ty c2 ctx.curScope tc tt te)
  | .matchE sp scrut arms =>
      match arms with
      | [] => CheckM.fail "E3007" sp "empty `match` expression is not exhaustive"
      | a0 :: arest => do
          let ts ← inferExpr env ctx scrut
          let (tarms, resTy, armsClk) ← inferMatchArms env ctx ts.ty ts.clk sp (a0 :: arest)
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
        let ctx' := ctx.pushLocal acc ti.ty ti.clk false
        let tb ← checkExpr env ctx' ti.ty body
        let c ← checkClockCompat ti.clk tb.clk sp
        .ok (.repeatE sp ti.ty c ctx.curScope k acc ti tb)
  | .foldE sp v dom acc init body =>
      if !env.hasDom dom then
        CheckM.fail "E3002" sp s!"unknown index domain `{dom}` in `fold`"
      else do
        let ti ← inferExpr env ctx init
        let ctx' := (ctx.pushLocal v (.idx dom) .always false).pushLocal acc ti.ty ti.clk false
        let tb ← checkExpr env ctx' ti.ty body
        let c ← checkClockCompat ti.clk tb.clk sp
        .ok (.foldE sp ti.ty c ctx.curScope v dom acc ti tb)
  | .forExpr sp v dom body =>
      if !env.hasDom dom then
        CheckM.fail "E3002" sp s!"unknown index domain `{dom}` in `for` comprehension"
      else do
        let ctx' := ctx.pushLocal v (.idx dom) .always false
        let tb ← inferExpr env ctx' body
        .ok (.forExpr sp tb.ty tb.clk ctx.curScope v dom tb)
  | .soacMap sp v dom body =>
      if !env.hasDom dom then
        CheckM.fail "E3002" sp s!"unknown index domain `{dom}` in `map`"
      else do
        let ctx' := ctx.pushLocal v (.idx dom) .always false
        let tb ← inferExpr env ctx' body
        .ok (.soacMap sp tb.ty tb.clk ctx.curScope v dom tb)
  | .soacReduce sp op init src =>
      if op == .sub then
        CheckM.fail "E3010" sp "non-associative operator `-` is forbidden in `reduce`"
      else do
        let ts ← inferExpr env ctx src
        if !soacOpValidForTy op ts.ty then
          CheckM.fail "E3001" sp s!"SOAC operator `{repr op}` is invalid for element type `{repr ts.ty}`"
        else do
          let ti ← checkExpr env ctx ts.ty init
          let c ← checkClockCompat ti.clk ts.clk sp
          let _ ← checkClockCompat ctx.curClk c sp
          .ok (.soacReduce sp ts.ty c ctx.curScope op ti ts)
  | .soacScan sp op init src =>
      if op == .sub then
        CheckM.fail "E3010" sp "non-associative operator `-` is forbidden in `scan`"
      else do
        let ts ← inferExpr env ctx src
        if !soacOpValidForTy op ts.ty then
          CheckM.fail "E3001" sp s!"SOAC operator `{repr op}` is invalid for element type `{repr ts.ty}`"
        else do
          let ti ← checkExpr env ctx ts.ty init
          let c ← checkClockCompat ti.clk ts.clk sp
          let _ ← checkClockCompat ctx.curClk c sp
          .ok (.soacScan sp ts.ty c ctx.curScope op ti ts)
  | .soacScatter sp op dst idx src =>
      if op == .sub then
        CheckM.fail "E3010" sp "non-associative operator `-` is forbidden in `scatter`"
      else match env.findField dst with
      | none => CheckM.fail "E3002" sp s!"unknown scatter destination field `{dst}`"
      | some fi =>
          if !soacOpValidForTy op fi.ty then
            CheckM.fail "E3001" sp s!"SOAC operator `{repr op}` is invalid for field type `{repr fi.ty}`"
          else do
            let ti ← inferExpr env ctx idx
            checkIndexArg env fi.dom ti idx.span
            let ts ← checkExpr env ctx fi.ty src
            let c1 ← checkClockCompat ti.clk ts.clk sp
            let c2 ← checkClockCompat c1 fi.clk sp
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
      let (rest, crest) ← checkArgList env ctx sp fn tys es
      let c ← checkClockCompat te.clk crest sp
      .ok (te :: rest, c)
  | _, _ => CheckM.fail "E3001" sp s!"argument count mismatch in call to `{fn}`"
termination_by sizeOf es * 4

def inferCallExpr (env : ElabEnv) (ctx : LocalCtx) (sp : Span) (fn : String)
    (args : List DeclExpr) : CheckM TypedExpr :=
  -- 1. User-defined `step`
  match env.findStep fn with
  | some (paramTys, retTy) => do
      let (targs, c) ← checkArgList env ctx sp fn paramTys args
      let _ ← checkClockCompat ctx.curClk c sp
      .ok (.call sp retTy c ctx.curScope fn targs)
  | none =>
      -- 2. User-defined `shape`
      match env.findShape fn with
      | some (paramTy, retTy) =>
          match args with
          | [a0] => do
              let ta ← checkExpr env ctx paramTy a0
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
                  let _ ← checkClockCompat ctx.curClk ta.clk sp
                  .ok (.call sp (.named enumNm) ta.clk ctx.curScope fn [ta])
              | _ => CheckM.fail "E3001" sp s!"enum variant `{fn}` expects 1 payload argument"
          | some (enumNm, none) =>
              match args with
              | [] => .ok (.call sp (.named enumNm) .always ctx.curScope fn [])
              | _ => CheckM.fail "E3001" sp s!"nullary enum variant `{fn}` takes no arguments"
          | none =>
              -- 4. Built-in pure functions
              inferBuiltinCall env ctx sp fn args
termination_by sizeOf args * 4 + 1

def inferBuiltinCall (env : ElabEnv) (ctx : LocalCtx) (sp : Span) (fn : String)
    (args : List DeclExpr) : CheckM TypedExpr :=
  match fn, args with
  | "sheaf_h1", [sliceE, .var domSp edgeNm] =>
      if (env.findEdgeDom edgeNm).isNone && !env.hasDom edgeNm then
        CheckM.fail "E3002" domSp s!"unknown edge domain `{edgeNm}` in `sheaf_h1`"
      else do
        let ts ← inferExpr env ctx sliceE
        let tDom : TypedExpr := .var domSp (.idx edgeNm) .always ctx.curScope edgeNm
        .ok (.call sp .i32 ts.clk ctx.curScope fn [ts, tDom])
  | "abs", [a] | "isqrt", [a] => do
      let ta ← inferExpr env ctx a
      if ta.ty.isNumeric then .ok (.call sp ta.ty ta.clk ctx.curScope fn [ta])
      else CheckM.fail "E3001" sp s!"`{fn}` requires a numeric argument, got `{repr ta.ty}`"
  | "min", [a, b] | "max", [a, b] => do
      let ta ← inferExpr env ctx a
      if !ta.ty.isNumeric then
        CheckM.fail "E3001" sp s!"`{fn}` requires numeric arguments, got `{repr ta.ty}`"
      else do
        let tb ← checkExpr env ctx ta.ty b
        let c ← checkClockCompat ta.clk tb.clk sp
        .ok (.call sp ta.ty c ctx.curScope fn [ta, tb])
  | "clamp", [x, lo, hi] => do
      let tx ← inferExpr env ctx x
      if !tx.ty.isNumeric then
        CheckM.fail "E3001" sp s!"`clamp` requires numeric arguments, got `{repr tx.ty}`"
      else do
        let tlo ← checkExpr env ctx tx.ty lo
        let thi ← checkExpr env ctx tx.ty hi
        let c1 ← checkClockCompat tx.clk tlo.clk sp
        let c2 ← checkClockCompat c1 thi.clk sp
        .ok (.call sp tx.ty c2 ctx.curScope fn [tx, tlo, thi])
  | "xor_bind", [a, b] => do
      let ta ← checkExpr env ctx .hv4k a
      let tb ← checkExpr env ctx .hv4k b
      let c ← checkClockCompat ta.clk tb.clk sp
      .ok (.call sp .hv4k c ctx.curScope fn [ta, tb])
  | "permute", [a, k] => do
      let ta ← checkExpr env ctx .hv4k a
      let tk ← inferExpr env ctx k
      if !tk.ty.isNumeric then
        CheckM.fail "E3001" sp "`permute` shift amount must be numeric"
      else do
        let c ← checkClockCompat ta.clk tk.clk sp
        .ok (.call sp .hv4k c ctx.curScope fn [ta, tk])
  | "bundle_maj", [a, b, c] => do
      let ta ← checkExpr env ctx .hv4k a
      let tb ← checkExpr env ctx .hv4k b
      let tc ← checkExpr env ctx .hv4k c
      let c1 ← checkClockCompat ta.clk tb.clk sp
      let c2 ← checkClockCompat c1 tc.clk sp
      .ok (.call sp .hv4k c2 ctx.curScope fn [ta, tb, tc])
  | "popcnt", [a] => do
      let ta ← inferExpr env ctx a
      if ta.ty == .hv4k || ta.ty.isBitwiseInt then
        .ok (.call sp .u32 ta.clk ctx.curScope fn [ta])
      else CheckM.fail "E3001" sp s!"`popcnt` requires `hv4k` or integer, got `{repr ta.ty}`"
  | "hamming", [a, b] => do
      let ta ← checkExpr env ctx .hv4k a
      let tb ← checkExpr env ctx .hv4k b
      let c ← checkClockCompat ta.clk tb.clk sp
      .ok (.call sp .u32 c ctx.curScope fn [ta, tb])
  | "to_fix16", [a] => do
      let ta ← inferExpr env ctx a
      if ta.ty.isNumeric || (match ta.ty with | .idx _ => true | _ => false) then
        .ok (.call sp .fix16 ta.clk ctx.curScope fn [ta])
      else CheckM.fail "E3001" sp s!"`to_fix16` requires numeric or `idx` argument, got `{repr ta.ty}`"
  | "to_i32", [a] => do
      let ta ← inferExpr env ctx a
      if ta.ty.isNumeric || (match ta.ty with | .idx _ => true | _ => false) then
        .ok (.call sp .i32 ta.clk ctx.curScope fn [ta])
      else CheckM.fail "E3001" sp s!"`to_i32` requires numeric or `idx` argument, got `{repr ta.ty}`"
  | "to_u32", [a] => do
      let ta ← inferExpr env ctx a
      if ta.ty.isNumeric || (match ta.ty with | .idx _ => true | _ => false) then
        .ok (.call sp .u32 ta.clk ctx.curScope fn [ta])
      else CheckM.fail "E3001" sp s!"`to_u32` requires numeric or `idx` argument, got `{repr ta.ty}`"
  | "ht_get", [.var tSp tNm, keyE] =>
      match env.findHTable tNm with
      | none => CheckM.fail "E3002" tSp s!"unknown htable `{tNm}`"
      | some ht => do
          let tk ← checkExpr env ctx ht.keyTy keyE
          let tTbl : TypedExpr := .var tSp (.named tNm) .always ctx.curScope tNm
          .ok (.call sp ht.valTy tk.clk ctx.curScope fn [tTbl, tk])
  | "ht_put", [.var tSp tNm, keyE, valE] =>
      match env.findHTable tNm with
      | none => CheckM.fail "E3002" tSp s!"unknown htable `{tNm}`"
      | some ht => do
          let tk ← checkExpr env ctx ht.keyTy keyE
          let tv ← checkExpr env ctx ht.valTy valE
          let c ← checkClockCompat tk.clk tv.clk sp
          let tTbl : TypedExpr := .var tSp (.named tNm) .always ctx.curScope tNm
          .ok (.call sp .bool c ctx.curScope fn [tTbl, tk, tv])
  | "sdf_raymarch", [.var sSp sNm, origE, dirE, stepsE] =>
      match env.findShape sNm with
      | none => CheckM.fail "E3002" sSp s!"unknown shape `{sNm}` in `sdf_raymarch`"
      | some (pTy, rTy) => do
          let to ← checkExpr env ctx pTy origE
          let td ← checkExpr env ctx pTy dirE
          let ts ← inferExpr env ctx stepsE
          if !ts.ty.isNumeric then
            CheckM.fail "E3001" stepsE.span "`sdf_raymarch` max steps must be numeric"
          else do
            let c1 ← checkClockCompat to.clk td.clk sp
            let c2 ← checkClockCompat c1 ts.clk sp
            let tShp : TypedExpr := .var sSp (.named sNm) .always ctx.curScope sNm
            .ok (.call sp rTy c2 ctx.curScope fn [tShp, to, td, ts])
  | _, _ => CheckM.fail "E3002" sp s!"unknown function `{fn}`"
termination_by sizeOf args * 4

def inferMatchArm (env : ElabEnv) (ctx : LocalCtx) (scrutTy : DeclTy) (scrutClk : ClockId)
    (sp : Span) (expectedTy : Option DeclTy) (arm : DeclPat × DeclExpr) :
    CheckM ((DeclPat × TypedExpr) × DeclTy × ClockId) := do
  let (pat, body) := arm
  let ctx' ← bindMatchPat env ctx scrutTy scrutClk sp pat
  let tbody ← match expectedTy with
    | none => inferExpr env ctx' body
    | some ty => checkExpr env ctx' ty body
  .ok ((pat, tbody), tbody.ty, tbody.clk)
termination_by sizeOf arm * 4

def inferMatchArms (env : ElabEnv) (ctx : LocalCtx) (scrutTy : DeclTy) (scrutClk : ClockId)
    (sp : Span) (arms : List (DeclPat × DeclExpr)) :
    CheckM (List (DeclPat × TypedExpr) × DeclTy × ClockId) :=
  match arms with
  | [] => CheckM.fail "E3007" sp "empty `match`"
  | [arm] => do
      let (ta, ty, c) ← inferMatchArm env ctx scrutTy scrutClk sp none arm
      .ok ([ta], ty, c)
  | arm :: rest => do
      let (ta, ty, c1) ← inferMatchArm env ctx scrutTy scrutClk sp none arm
      let (more, c2) ← checkMatchArmsRest env ctx scrutTy scrutClk sp ty rest
      let c ← checkClockCompat c1 c2 sp
      .ok (ta :: more, ty, c)
termination_by sizeOf arms * 4 + 1

def checkMatchArmsRest (env : ElabEnv) (ctx : LocalCtx) (scrutTy : DeclTy) (scrutClk : ClockId)
    (sp : Span) (expectedTy : DeclTy) (arms : List (DeclPat × DeclExpr)) :
    CheckM (List (DeclPat × TypedExpr) × ClockId) :=
  match arms with
  | [] => .ok ([], .always)
  | arm :: rest => do
      let (ta, _, c1) ← inferMatchArm env ctx scrutTy scrutClk sp (some expectedTy) arm
      let (more, c2) ← checkMatchArmsRest env ctx scrutTy scrutClk sp expectedTy rest
      let c ← checkClockCompat c1 c2 sp
      .ok (ta :: more, c)
termination_by sizeOf arms * 4 + 1
end

/-! ## 6. Dynamics Statement Elaboration (`elabDynStmt`) -/

/-- Resolve and validate a `ShearTarget`: checks existence, index domains, clock, and blanket write isolation. -/
def checkShearTarget (env : ElabEnv) (ctx : LocalCtx) (sp : Span) :
    ShearTarget → CheckM DeclTy
  | .varT v =>
      match ctx.findLocal v with
      | some lv => .ok lv.ty
      | none => CheckM.fail "E3002" sp s!"unknown shear target variable `{v}`"
  | .fieldT f i =>
      match env.findField f with
      | none => CheckM.fail "E3002" sp s!"unknown field `{f}` in `shear`"
      | some fi =>
          if (env.findProdDom fi.dom).isSome then
            CheckM.fail "E3004" sp s!"field `{f}` has product domain `{fi.dom}`; use 2D target `{f}[i, j]`"
          else match ctx.findLocal i with
          | none => CheckM.fail "E3002" sp s!"unknown index variable `{i}` in `shear {f}[{i}]`"
          | some lv =>
              if lv.ty != .idx fi.dom then
                CheckM.fail "E3004" sp s!"index variable `{i}` has type `{repr lv.ty}`, expected `idx<{fi.dom}>`"
              else if !blanketWriteOk ctx.curScope fi.blanket i then
                CheckM.fail "E3005" sp s!"blanket isolation violation: cannot write field `{f}[{i}]` in `{repr ctx.curScope}`"
              else .ok fi.ty
  | .field2T f i j =>
      match env.findField f with
      | none => CheckM.fail "E3002" sp s!"unknown field `{f}` in `shear`"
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
                  else .ok fi.ty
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
                  else .ok fty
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
                      else .ok fty

mutual
def elabDynStmt (env : ElabEnv) (ctx : LocalCtx) : DynStmt → CheckM (TypedDynStmt × LocalCtx)
  | .letS sp x e => do
      let te ← inferExpr env ctx e
      let _ ← checkClockCompat ctx.curClk te.clk sp
      let ctx' := ctx.pushLocal x te.ty te.clk (isStateBackedExpr ctx e)
      .ok (.letS sp ctx.curClk ctx.curScope x te, ctx')
  | .shear sp tgt op rhs => do
      let tgtTy ← checkShearTarget env ctx sp tgt
      if !shearOpValidForTy op tgtTy then
        CheckM.fail "E3008" sp s!"shear operator `{repr op}` is not valid for target type `{repr tgtTy}`"
      else do
        let trhs ← checkExpr env ctx tgtTy rhs
        let _ ← checkClockCompat ctx.curClk trhs.clk sp
        if typedExprMentionsTarget tgt trhs then
          CheckM.fail "E3008" sp s!"non-bijective `shear`: target `{repr tgt}` appears on RHS"
        else
          .ok (.shear sp ctx.curClk ctx.curScope tgt tgtTy op trhs, ctx)
  | .flux sp fn u v q =>
      match env.findField fn with
      | none => CheckM.fail "E3002" sp s!"unknown field `{fn}` in `flux`"
      | some fi =>
          if !fi.ty.isNumeric then
            CheckM.fail "E3009" sp s!"`flux` field `{fn}` must have a numeric type, got `{repr fi.ty}`"
          else if !ctx.hasEdgePair u v fi.dom then
            CheckM.fail "E3009" sp s!"`flux {fn}[{u} -> {v}]` must occur inside `for ({u}, {v}) : Edge` over `{fi.dom}`"
          else if !blanketWriteOk ctx.curScope fi.blanket u || !blanketWriteOk ctx.curScope fi.blanket v then
            CheckM.fail "E3005" sp s!"blanket isolation violation: cannot apply `flux` to `{fn}` in `{repr ctx.curScope}`"
          else do
            let tq ← checkExpr env ctx fi.ty q
            let _ ← checkClockCompat ctx.curClk tq.clk sp
            .ok (.flux sp ctx.curClk ctx.curScope fn u v fi.dom fi.ty tq, ctx)
  | .forEach sp v dom body =>
      if !env.hasDom dom then
        CheckM.fail "E3002" sp s!"unknown index domain `{dom}` in `for {v}: {dom}`"
      else do
        let ctx' := ctx.pushLocal v (.idx dom) .always false
        let tbody ← elabDynStmtList env ctx' body
        .ok (.forEach sp ctx.curClk ctx.curScope v dom tbody, ctx)
  | .forEdge sp u v edgeDom body =>
      match env.findEdgeDom edgeDom with
      | none => CheckM.fail "E3002" sp s!"unknown neighbor edge domain `{edgeDom}` in `for ({u}, {v}): {edgeDom}`"
      | some edi =>
          if edi.radius > ctx.curLocality then
            CheckM.fail "E3011" sp
              s!"edge domain `{edgeDom}` has radius {edi.radius} exceeding dynamics locality bound {ctx.curLocality}"
          else do
            let ctx' := {
              (ctx.pushLocal u (.idx edi.baseDom) .always false).pushLocal v (.idx edi.baseDom) .always false with
              edgeBindings := (u, v, edi.baseDom) :: ctx.edgeBindings }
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
              else
                let ctx' := ctx.pushLocal b ci.ty ctx.curClk false
                .ok (.popChan sp ctx.curClk ctx.curScope b ch ci.ty, ctx')

def elabDynStmtList (env : ElabEnv) (ctx : LocalCtx) : List DynStmt → CheckM (List TypedDynStmt)
  | [] => .ok []
  | s :: rest => do
      let (ts, ctx') ← elabDynStmt env ctx s
      let more ← elabDynStmtList env ctx' rest
      .ok (ts :: more)
end

/-! ## 7. Top-Level Program Elaborator (`elabDeclProg`) -/

def elabStepDecl (env : ElabEnv) (d : StepDecl) : CheckM TypedStepDecl := do
  let ctx0 : LocalCtx := d.params.foldl (fun c (pn, pty) => c.pushLocal pn pty .always false)
    { curClk := .always, curScope := .world, curLocality := 0 }
  let tbody ← checkExpr env ctx0 d.retTy d.body
  .ok { name := d.name, params := d.params, retTy := d.retTy, body := tbody, span := d.span }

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
      curLocality := d.locality }
    let tbody ← elabDynStmtList env ctx0 d.body
    .ok { name := d.name, clk := d.clk, locality := d.locality, rewind := d.rewind,
          scope := scope, body := tbody, span := d.span }

def elabLawDecl (env : ElabEnv) (d : LawDecl) : CheckM TypedLawDecl := do
  let clk ← match d.clk with
    | none => .ok .always
    | some c =>
        if (env.findClock c).isSome then .ok (.clk c)
        else CheckM.fail "E3002" d.span s!"unknown clock `{c}` on law `{d.name}`"
  let ctx0 : LocalCtx := { curClk := .always, curScope := .world }
  let texpr ← checkExpr env ctx0 .bool d.expr
  .ok { name := d.name, clk := clk, expr := texpr, span := d.span }

def elabProbeDecl (env : ElabEnv) (d : ProbeDecl) : CheckM TypedProbeDecl := do
  let clk ← match d.clk with
    | none => .ok .always
    | some c =>
        if (env.findClock c).isSome then .ok (.clk c)
        else CheckM.fail "E3002" d.span s!"unknown clock `{c}` on probe `{d.name}`"
  let ctx0 : LocalCtx := { curClk := .always, curScope := .world }
  let texpr ← inferExpr env ctx0 d.expr
  .ok { name := d.name, clk := clk, expr := texpr, span := d.span }

def elabTestDecl (env : ElabEnv) (d : TestDecl) : CheckM TypedTestDecl := do
  let ctx0 : LocalCtx := { curClk := .always, curScope := .world, allowLaws := true }
  let tasserts ← d.assertions.mapM (checkExpr env ctx0 .bool)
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
  let env ← collectDeclsPass2 env1 p.items
  let acc ← elabWorldItems env {} p.items
  .ok {
    name := p.name, env := env, raw := p,
    steps := acc.steps, dynamics := acc.dynamics, laws := acc.laws,
    probes := acc.probes, tests := acc.tests, span := p.span }

/-! ## 8. Non-Vacuous Semantic Soundness Invariants & `elabDeclProg_sound` -/

/-- Every resolved topology in `env` satisfies `SpaceKind.wf = true` (strictly positive cardinality & pow2 Morton). -/
def TopologiesWF (env : ElabEnv) : Prop :=
  ∀ entry ∈ env.topologies, entry.2.space.wf = true

/- Independent semantic invariant on elaborated `TypedExpr` trees:
    checks type soundness, `idx<Dom>` domain safety, blanket read isolation, `match` exhaustiveness,
    and SOAC associativity (`op ≠ .sub`). -/
mutual
def ExprSound (env : ElabEnv) : TypedExpr → Prop
  | .lit _ t _ _ _ => t.isNumeric = true
  | .boolLit _ _ _ _ | .strLit _ _ _ _ | .var _ _ _ _ _ => True
  | .vec3Lit _ et _ _ x y z =>
      et.isNumeric = true ∧ x.ty = et ∧ y.ty = et ∧ z.ty = et ∧
      ExprSound env x ∧ ExprSound env y ∧ ExprSound env z
  | .binop _ t _ _ op a b =>
      a.ty = b.ty ∧ binopResultTy op a.ty = some t ∧ ExprSound env a ∧ ExprSound env b
  | .unop _ t _ _ op a =>
      ExprSound env a ∧
      match op with
      | .hold | .prev => t = a.ty
      | .not => a.ty = .bool ∧ t = .bool
      | .neg => t = a.ty
      | .bitNot => t = a.ty
  | .call _ _ _ _ _ args => ExprListSound env args
  | .indexGet _ t _ sc arr dom i =>
      ExprSound env i ∧ i.ty = .idx dom ∧
      ∃ fi, env.findField arr = some fi ∧ fi.dom = dom ∧ fi.ty = t ∧
        blanketReadOk sc fi.blanket i = true
  | .indexGet2 _ t _ sc arr d1 d2 i1 i2 =>
      ExprSound env i1 ∧ ExprSound env i2 ∧ i1.ty = .idx d1 ∧ i2.ty = .idx d2 ∧
      ∃ fi, env.findField arr = some fi ∧ env.findProdDom fi.dom = some (d1, d2) ∧ fi.ty = t ∧
        blanketReadOk sc fi.blanket i1 = true
  | .entityField _ t _ sc ent dom i fld =>
      ExprSound env i ∧ i.ty = .idx dom ∧
      ∃ ei, env.findEntity ent = some ei ∧ ei.dom = dom ∧
        (ei.fields.find? (fun p => p.1 == fld) = some (fld, t) ∨
         ∃ p, ei.fields.find? (fun p => p.1 == fld) = some p ∧ p.2 = t) ∧
        blanketReadOk sc ei.blanket i = true
  | .entityField2 _ t _ sc ent d1 d2 i1 i2 fld =>
      ExprSound env i1 ∧ ExprSound env i2 ∧ i1.ty = .idx d1 ∧ i2.ty = .idx d2 ∧
      ∃ ei, env.findEntity ent = some ei ∧ env.findProdDom ei.dom = some (d1, d2) ∧
        (∃ p, ei.fields.find? (fun p => p.1 == fld) = some p ∧ p.2 = t) ∧
        blanketReadOk sc ei.blanket i1 = true
  | .fieldGet _ _ _ _ b _ => ExprSound env b
  | .sliceAll _ _ _ sc _ _ _ => sc = .world
  | .letE _ t _ _ _ v b => b.ty = t ∧ ExprSound env v ∧ ExprSound env b
  | .ifE _ t _ _ c th el =>
      c.ty = .bool ∧ th.ty = t ∧ el.ty = t ∧
      ExprSound env c ∧ ExprSound env th ∧ ExprSound env el
  | .matchE _ t _ _ s arms =>
      ExprSound env s ∧ patsExhaustive env s.ty (arms.map Prod.fst) = true ∧
      ArmListSound env t arms
  | .repeatE _ t _ _ k _ i b =>
      0 < k ∧ i.ty = t ∧ b.ty = t ∧ ExprSound env i ∧ ExprSound env b
  | .foldE _ t _ _ _ dom _ i b =>
      env.hasDom dom = true ∧ i.ty = t ∧ b.ty = t ∧ ExprSound env i ∧ ExprSound env b
  | .forExpr _ et _ _ _ dom b =>
      env.hasDom dom = true ∧ b.ty = et ∧ ExprSound env b
  | .soacMap _ et _ _ _ dom b =>
      env.hasDom dom = true ∧ b.ty = et ∧ ExprSound env b
  | .soacReduce _ t _ _ op i s =>
      op ≠ .sub ∧ soacOpValidForTy op t = true ∧ i.ty = t ∧ s.ty = t ∧
      ExprSound env i ∧ ExprSound env s
  | .soacScan _ t _ _ op i s =>
      op ≠ .sub ∧ soacOpValidForTy op t = true ∧ i.ty = t ∧ s.ty = t ∧
      ExprSound env i ∧ ExprSound env s
  | .soacScatter _ t _ _ op dst i s =>
      op ≠ .sub ∧ soacOpValidForTy op t = true ∧ s.ty = t ∧
      ExprSound env i ∧ ExprSound env s ∧
      ∃ fi, env.findField dst = some fi ∧ fi.ty = t ∧ i.ty = .idx fi.dom

def ExprListSound (env : ElabEnv) : List TypedExpr → Prop
  | [] => True
  | e :: es => ExprSound env e ∧ ExprListSound env es

def ArmListSound (env : ElabEnv) (resTy : DeclTy) : List (DeclPat × TypedExpr) → Prop
  | [] => True
  | (_, e) :: rest => e.ty = resTy ∧ ExprSound env e ∧ ArmListSound env resTy rest
end

/- Independent semantic invariant on elaborated `TypedDynStmt` trees:
    verifies `ExprSound`, shear bijectivity (`typedExprMentionsTarget = false`),
    flux conservation (`edgeDom` + numeric field), blanket write isolation,
    clock compatibility, and locality radius bounds (`radius ≤ loc`). -/
mutual
def StmtSound (env : ElabEnv) (clk : ClockId) (scope : BlanketScope) (loc : Nat) :
    TypedDynStmt → Prop
  | .letS _ c s _ v =>
      c = clk ∧ s = scope ∧ ClockId.compat clk v.clk = true ∧ ExprSound env v
  | .shear _ c s tgt tgtTy op rhs =>
      c = clk ∧ s = scope ∧ ClockId.compat clk rhs.clk = true ∧
      shearOpValidForTy op tgtTy = true ∧ rhs.ty = tgtTy ∧
      typedExprMentionsTarget tgt rhs = false ∧ ExprSound env rhs
  | .flux _ c s fn u v baseDom fTy q =>
      c = clk ∧ s = scope ∧ ClockId.compat clk q.clk = true ∧
      q.ty = fTy ∧ ExprSound env q ∧
      ∃ fi, env.findField fn = some fi ∧ fi.dom = baseDom ∧ fi.ty = fTy ∧
        fi.ty.isNumeric = true ∧
        blanketWriteOk scope fi.blanket u = true ∧ blanketWriteOk scope fi.blanket v = true
  | .forEach _ c s _ dom body =>
      c = clk ∧ s = scope ∧ env.hasDom dom = true ∧ StmtListSound env clk scope loc body
  | .forEdge _ c s _ _ edgeDom baseDom rad body =>
      c = clk ∧ s = scope ∧ rad ≤ loc ∧
      (∃ edi, env.findEdgeDom edgeDom = some edi ∧ edi.baseDom = baseDom ∧ edi.radius = rad) ∧
      StmtListSound env clk scope loc body
  | .spawn _ c s p init =>
      c = clk ∧ s = scope ∧ scope = .world ∧ ClockId.compat clk init.clk = true ∧
      (env.findPool p).isSome ∧ ExprSound env init
  | .retire _ c s p _ =>
      c = clk ∧ s = scope ∧ scope = .world ∧ (env.findPool p).isSome
  | .pushChan _ c s ch val =>
      c = clk ∧ s = scope ∧ scope = .world ∧ ClockId.compat clk val.clk = true ∧
      ExprSound env val ∧
      ∃ ci, env.findChannel ch = some ci ∧ ci.dir = .output ∧ val.ty = ci.ty
  | .popChan _ c s _ ch valTy =>
      c = clk ∧ s = scope ∧ scope = .world ∧
      ∃ ci, env.findChannel ch = some ci ∧ ci.dir = .input ∧ valTy = ci.ty

def StmtListSound (env : ElabEnv) (clk : ClockId) (scope : BlanketScope) (loc : Nat) :
    List TypedDynStmt → Prop
  | [] => True
  | st :: rest => StmtSound env clk scope loc st ∧ StmtListSound env clk scope loc rest
end

/-- End-to-end semantic soundness predicate for an elaborated `.Wrela 2.0` world program. -/
def TypedProgSound (tp : TypedDeclProg) : Prop :=
  TopologiesWF tp.env ∧
  (∀ st ∈ tp.steps, ExprSound tp.env st.body ∧ st.body.ty = st.retTy) ∧
  (∀ d ∈ tp.dynamics, StmtListSound tp.env (.clk d.clk) d.scope d.locality d.body) ∧
  (∀ l ∈ tp.laws, ExprSound tp.env l.expr ∧ l.expr.ty = .bool) ∧
  (∀ pr ∈ tp.probes, ExprSound tp.env pr.expr) ∧
  (∀ t ∈ tp.tests, ∀ a ∈ t.assertions, ExprSound tp.env a ∧ a.ty = .bool)

/-! ### Soundness Proof Helpers -/

private theorem checkClockCompat_compat {c1 c2 c : ClockId} {sp : Span}
    (h : checkClockCompat c1 c2 sp = .ok c) : ClockId.compat c1 c2 = true := by
  unfold checkClockCompat at h
  cases hj : ClockId.join c1 c2 with
  | none => rw [hj] at h; simp [CheckM.fail] at h
  | some cj =>
      cases c1 <;> cases c2 <;> simp [ClockId.join, ClockId.compat] at hj ⊢
      exact hj.1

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

private theorem addDeclName_topologies {env env' : ElabEnv} {nm : String} {sp : Span}
    (h : addDeclName env nm sp = .ok env') : env'.topologies = env.topologies := by
  unfold addDeclName at h
  split at h
  · simp [CheckM.fail] at h
  · injection h with hEq; subst hEq; rfl

private theorem registerEnumVariants_topologies (enumNm : String) (sp : Span)
    (vs : List (String × Option DeclTy)) (env env' : ElabEnv)
    (h : registerEnumVariants enumNm sp vs env = .ok env') :
    env'.topologies = env.topologies := by
  induction vs generalizing env with
  | nil =>
      unfold registerEnumVariants at h
      injection h with hEq; subst hEq; rfl
  | cons x rest ih =>
      rcases x with ⟨vnm, mty⟩
      unfold registerEnumVariants at h
      split at h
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

/-- Every pool in `env.pools` has a corresponding `.fin cap` topology with `0 < cap`. -/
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
  unfold registerIndexDecl at h
  simp only [Bind.bind, Except.bind] at h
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
          rw [hk] at h; dsimp only at h
          split at h
          · simp [CheckM.fail] at h
          · rename_i hcond
            injection h with hEq; subst hEq
            refine ⟨?_, hpos1⟩
            intro entry hmem
            rcases List.mem_cons.mp hmem with rfl | hrest
            · simp only [Bool.or_eq_true, beq_iff_eq, Bool.not_eq_true'] at hcond
              have hp2 : isPow2 n = true := by
                cases hp : isPow2 n with
                | true => rfl
                | false => exact absurd (Or.inr hp) hcond
              simp [SpaceKind.wf, hp2]
            · exact hwf1 entry hrest
      | grid2d nx ny =>
          rw [hk] at h; dsimp only at h
          split at h
          · simp [CheckM.fail] at h
          · rename_i hcond
            injection h with hEq; subst hEq
            refine ⟨?_, hpos1⟩
            intro entry hmem
            rcases List.mem_cons.mp hmem with rfl | hrest
            · simp only [Bool.or_eq_true, beq_iff_eq] at hcond
              have h1 : nx ≠ 0 := fun h0 => hcond (Or.inl h0)
              have h2 : ny ≠ 0 := fun h0 => hcond (Or.inr h0)
              simp only [SpaceKind.wf, Bool.and_eq_true, decide_eq_true_eq]
              omega
            · exact hwf1 entry hrest
      | morton3d n =>
          rw [hk] at h; dsimp only at h
          split at h
          · simp [CheckM.fail] at h
          · rename_i hcond
            injection h with hEq; subst hEq
            refine ⟨?_, hpos1⟩
            intro entry hmem
            rcases List.mem_cons.mp hmem with rfl | hrest
            · simp only [Bool.or_eq_true, beq_iff_eq, Bool.not_eq_true'] at hcond
              have hne : n ≠ 0 := fun h0 => hcond (Or.inl h0)
              have hp2 : isPow2 n = true := by
                cases hp : isPow2 n with
                | true => rfl
                | false => exact absurd (Or.inr hp) hcond
              simp [SpaceKind.wf, hp2]
            · exact hwf1 entry hrest
      | grid3d nx ny nz =>
          rw [hk] at h; dsimp only at h
          split at h
          · simp [CheckM.fail] at h
          · rename_i hcond
            injection h with hEq; subst hEq
            refine ⟨?_, hpos1⟩
            intro entry hmem
            rcases List.mem_cons.mp hmem with rfl | hrest
            · simp only [Bool.or_eq_true, beq_iff_eq] at hcond
              have h1 : nx ≠ 0 := fun h0 => hcond (Or.inl (Or.inl h0))
              have h2 : ny ≠ 0 := fun h0 => hcond (Or.inl (Or.inr h0))
              have h3 : nz ≠ 0 := fun h0 => hcond (Or.inr h0)
              simp only [SpaceKind.wf, Bool.and_eq_true, decide_eq_true_eq]
              omega
            · exact hwf1 entry hrest
      | prod l r =>
          rw [hk] at h; dsimp only at h
          have hSpaceWF : ∀ dom sp,
              (match env1.findTopo dom with
               | some t => some t.space
               | none => (env1.findPool dom).map SpaceKind.fin) = some sp → sp.wf = true := by
            intro dom sp hs
            cases ht : env1.findTopo dom with
            | some t =>
                rw [ht] at hs; injection hs with hEq; subst hEq
                exact findTopo_wf hwf1 ht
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
                  rw [hr] at h; dsimp only at h
                  injection h with hEq; subst hEq
                  refine ⟨?_, hpos1⟩
                  intro entry hmem
                  rcases List.mem_cons.mp hmem with rfl | hrest
                  · simp only [SpaceKind.wf, Bool.and_eq_true]
                    exact ⟨hSpaceWF l spL hl, hSpaceWF r spR hr⟩
                  · exact hwf1 entry hrest
      | neighbors b rad bm =>
          rw [hk] at h; dsimp only at h
          split at h
          · simp [CheckM.fail] at h
          · injection h with hEq; subst hEq; exact ⟨hwf1, hpos1⟩

private theorem collectDeclPass1Step_wf {env env' : ElabEnv} {it : WorldItem}
    (hwf : TopologiesWF env) (hpos : PoolsPos env)
    (h : collectDeclPass1Step env it = .ok env') :
    TopologiesWF env' ∧ PoolsPos env' := by
  have addPreserve : ∀ {e1 e2 : ElabEnv} {nm sp},
      addDeclName e1 nm sp = .ok e2 → e2.topologies = e1.topologies ∧ e2.pools = e1.pools := by
    intro e1 e2 nm sp ha
    unfold addDeclName at ha; split at ha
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
          rw [ha] at h; dsimp only at h
          have ⟨ht1, hp1⟩ := addPreserve ha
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
          rw [ha] at h; dsimp only at h
          have ⟨ht1, hp1⟩ := addPreserve ha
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
                  have hpEq := hpoolEq vs _ env' h
                  exact ⟨fun e hm => hwf1 e (htopEq ▸ hm), fun e hm => hpos1 e (hpEq ▸ hm)⟩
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
          rw [ha] at h; dsimp only at h
          split at h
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
  | nil =>
      unfold collectDeclsPass1Aux at h; injection h with hEq; subst hEq; exact hwf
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

private theorem collectDeclPass2Step_preserves_topologies (env env' : ElabEnv) (it : WorldItem)
    (h : collectDeclPass2Step env it = .ok env') : env'.topologies = env.topologies := by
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
          rw [ha] at h; dsimp only at h
          split at h
          · simp [CheckM.fail] at h
          · cases ht : checkDeclTyValid env1 d.span d.ty with
            | error e => rw [ht] at h; simp at h
            | ok _ =>
                rw [ht] at h; dsimp only at h
                cases hc : resolveStateClk env1 d.clk d.span with
                | error e => rw [hc] at h; simp at h
                | ok _ => rw [hc] at h; injection h with hEq; subst hEq; dsimp only; exact addDeclName_topologies ha
  | entityDecl d =>
      dsimp only at h; simp only [Bind.bind, Except.bind] at h
      cases ha : addDeclName env d.name d.span with
      | error e => rw [ha] at h; simp at h
      | ok env1 =>
          rw [ha] at h; dsimp only at h
          split at h
          · simp [CheckM.fail] at h
          · cases hu : checkUniqueNames (d.fields.map Prod.fst) d.span "entity field" with
            | error e => rw [hu] at h; simp at h
            | ok _ =>
                rw [hu] at h; dsimp only at h
                cases hfs : checkNamedTysValid env1 d.span d.fields with
                | error e => rw [hfs] at h; simp at h
                | ok _ =>
                    rw [hfs] at h; dsimp only at h
                    cases hc : resolveStateClk env1 d.clk d.span with
                    | error e => rw [hc] at h; simp at h
                    | ok _ => rw [hc] at h; injection h with hEq; subst hEq; dsimp only; exact addDeclName_topologies ha
  | htableDecl d =>
      dsimp only at h; simp only [Bind.bind, Except.bind] at h
      cases ha : addDeclName env d.name d.span with
      | error e => rw [ha] at h; simp at h
      | ok env1 =>
          rw [ha] at h; dsimp only at h
          split at h
          · simp [CheckM.fail] at h
          · cases hk : checkDeclTyValid env1 d.span d.keyTy with
            | error e => rw [hk] at h; simp at h
            | ok _ =>
                rw [hk] at h; dsimp only at h
                cases hv : checkDeclTyValid env1 d.span d.valTy with
                | error e => rw [hv] at h; simp at h
                | ok _ => rw [hv] at h; injection h with hEq; subst hEq; dsimp only; exact addDeclName_topologies ha
  | channelDecl d =>
      dsimp only at h; simp only [Bind.bind, Except.bind] at h
      cases ha : addDeclName env d.name d.span with
      | error e => rw [ha] at h; simp at h
      | ok env1 =>
          rw [ha] at h; dsimp only at h
          split at h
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
  | bundleDecl d =>
      dsimp only at h
      split at h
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

private theorem collectDeclsPass2_preserves_topologies (env0 : ElabEnv) (items : List WorldItem)
    (env : ElabEnv) (h : collectDeclsPass2 env0 items = .ok env) :
    env.topologies = env0.topologies := by
  induction items generalizing env0 with
  | nil =>
      unfold collectDeclsPass2 at h; injection h with hEq; subst hEq; rfl
  | cons it rest ih =>
      unfold collectDeclsPass2 at h; simp only [Bind.bind, Except.bind] at h
      cases hs : collectDeclPass2Step env0 it with
      | error e => rw [hs] at h; simp at h
      | ok env1 =>
          rw [hs] at h; dsimp only at h
          rw [ih env1 h, collectDeclPass2Step_preserves_topologies env0 env1 it hs]

private theorem declTy_beq_eq : ∀ {a b : DeclTy}, (a == b) = true → a = b
  | .vec3 a, .vec3 b, h => by
      have h' : (a == b) = true := h
      rw [declTy_beq_eq h']
  | .fiber8 a, .fiber8 b, h => by
      have h' : (a == b) = true := h
      rw [declTy_beq_eq h']
  | .idx a, .idx b, h => by
      have h' : (a == b) = true := h
      rw [beq_iff_eq.mp h']
  | .named a, .named b, h => by
      have h' : (a == b) = true := h
      rw [beq_iff_eq.mp h']
  | .i8, .i8, _ | .i16, .i16, _ | .i32, .i32, _ | .i64, .i64, _
  | .u8, .u8, _ | .u16, .u16, _ | .u32, .u32, _ | .u64, .u64, _
  | .sat8, .sat8, _ | .sat16, .sat16, _ | .sat32, .sat32, _ | .sat64, .sat64, _
  | .fix16, .fix16, _ | .q15, .q15, _ | .q12, .q12, _ | .bam16, .bam16, _
  | .bool, .bool, _ | .hv4k, .hv4k, _ | .leech24, .leech24, _ => rfl

/- Expression elaboration soundness (mutual over checkExpr / inferExpr / calls / match arms). -/
set_option maxHeartbeats 800000 in
mutual
private theorem checkExpr_sound (env : ElabEnv) (ctx : LocalCtx) (expectedTy : DeclTy)
    (e : DeclExpr) (te : TypedExpr)
    (h : checkExpr env ctx expectedTy e = .ok te) :
    ExprSound env te ∧ te.ty = expectedTy ∧ te.scope = ctx.curScope := by
  unfold checkExpr at h
  cases e with
  | lit sp n =>
      dsimp only at h
      cases hnum : expectedTy.isNumeric with
      | false => rw [hnum] at h; simp [CheckM.fail] at h
      | true =>
          rw [hnum] at h; simp only [↓reduceIte] at h
          injection h with hEq; subst hEq
          exact ⟨hnum, rfl, rfl⟩
  | vec3Lit sp x y z =>
      dsimp only at h
      cases expectedTy with
      | vec3 inner =>
          dsimp only at h
          cases hnum : inner.isNumeric with
          | false => rw [hnum] at h; simp [CheckM.fail] at h
          | true =>
              rw [hnum] at h; simp only [↓reduceIte, Bind.bind, Except.bind] at h
              cases hx : checkExpr env ctx inner x with
              | error _ => rw [hx] at h; simp at h
              | ok tx =>
                  rw [hx] at h; dsimp only at h
                  cases hy : checkExpr env ctx inner y with
                  | error _ => rw [hy] at h; simp at h
                  | ok ty' =>
                      rw [hy] at h; dsimp only at h
                      cases hz : checkExpr env ctx inner z with
                      | error _ => rw [hz] at h; simp at h
                      | ok tz =>
                          rw [hz] at h; dsimp only at h
                          cases hc1 : checkClockCompat tx.clk ty'.clk sp with
                          | error _ => rw [hc1] at h; simp at h
                          | ok c1 =>
                              rw [hc1] at h; dsimp only at h
                              cases hc2 : checkClockCompat c1 tz.clk sp with
                              | error _ => rw [hc2] at h; simp at h
                              | ok c2 =>
                                  rw [hc2] at h; dsimp only at h
                                  cases hc3 : checkClockCompat ctx.curClk c2 sp with
                                  | error _ => rw [hc3] at h; simp at h
                                  | ok _ =>
                                      rw [hc3] at h; dsimp only at h
                                      injection h with hEq; subst hEq
                                      have ⟨sx, txEq, _⟩ := checkExpr_sound env ctx inner x tx hx
                                      have ⟨sy, tyEq, _⟩ := checkExpr_sound env ctx inner y ty' hy
                                      have ⟨sz, tzEq, _⟩ := checkExpr_sound env ctx inner z tz hz
                                      exact ⟨⟨hnum, txEq, tyEq, tzEq, sx, sy, sz⟩, rfl, rfl⟩
      | _ => simp [CheckM.fail] at h
  | _ =>
      simp only [Bind.bind, Except.bind] at h
      cases hi : inferExpr env ctx _ with
      | error _ => rw [hi] at h; simp at h
      | ok te' =>
          rw [hi] at h; dsimp only at h
          cases heq : (te'.ty == expectedTy) with
          | false => rw [heq] at h; simp [CheckM.fail] at h
          | true =>
              rw [heq] at h; simp only [↓reduceIte] at h
              injection h with hEq; subst hEq
              have ⟨hs, hsc⟩ := inferExpr_sound env ctx _ te' hi
              exact ⟨hs, declTy_beq_eq heq, hsc⟩
termination_by sizeOf e * 4 + 3

private theorem inferExpr_sound (env : ElabEnv) (ctx : LocalCtx)
    (e : DeclExpr) (te : TypedExpr)
    (h : inferExpr env ctx e = .ok te) :
    ExprSound env te ∧ te.scope = ctx.curScope := by
  cases e with
  | lit sp n =>
      unfold inferExpr at h; injection h with hEq; subst hEq; exact ⟨rfl, rfl⟩
  | boolLit sp b =>
      unfold inferExpr at h; injection h with hEq; subst hEq; exact ⟨trivial, rfl⟩
  | strLit sp s =>
      unfold inferExpr at h; injection h with hEq; subst hEq; exact ⟨trivial, rfl⟩
  | var sp x =>
      unfold inferExpr at h
      cases hl : ctx.findLocal x with
      | some lv =>
          rw [hl] at h; simp only [Bind.bind, Except.bind] at h
          cases hc : checkClockCompat ctx.curClk lv.clk sp with
          | error _ => rw [hc] at h; simp at h
          | ok _ => rw [hc] at h; injection h with hEq; subst hEq; exact ⟨trivial, rfl⟩
      | none =>
          rw [hl] at h; dsimp only at h
          cases hv : env.findVariant x with
          | some p =>
              rw [hv] at h; rcases p with ⟨enm, mp⟩; cases mp with
              | none => injection h with hEq; subst hEq; exact ⟨trivial, rfl⟩
              | some _ => simp [CheckM.fail] at h
          | none =>
              rw [hv] at h; dsimp only at h
              split at h
              · injection h with hEq; subst hEq; exact ⟨trivial, rfl⟩
              · simp [CheckM.fail] at h
  | vec3Lit sp x y z =>
      unfold inferExpr at h; simp only [Bind.bind, Except.bind] at h
      cases hx : inferExpr env ctx x with
      | error _ => rw [hx] at h; simp at h
      | ok tx =>
          rw [hx] at h; dsimp only at h
          cases hnum : tx.ty.isNumeric with
          | false => rw [hnum] at h; simp [CheckM.fail] at h
          | true =>
              rw [hnum] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
              cases hy : checkExpr env ctx tx.ty y with
              | error _ => rw [hy] at h; simp at h
              | ok ty' =>
                  rw [hy] at h; dsimp only at h
                  cases hz : checkExpr env ctx tx.ty z with
                  | error _ => rw [hz] at h; simp at h
                  | ok tz =>
                      rw [hz] at h; dsimp only at h
                      cases hc1 : checkClockCompat tx.clk ty'.clk sp with
                      | error _ => rw [hc1] at h; simp at h
                      | ok c1 =>
                          rw [hc1] at h; dsimp only at h
                          cases hc2 : checkClockCompat c1 tz.clk sp with
                          | error _ => rw [hc2] at h; simp at h
                          | ok c2 =>
                              rw [hc2] at h; dsimp only at h
                              cases hc3 : checkClockCompat ctx.curClk c2 sp with
                              | error _ => rw [hc3] at h; simp at h
                              | ok _ =>
                                  rw [hc3] at h; injection h with hEq; subst hEq
                                  have ⟨sx, _⟩ := inferExpr_sound env ctx x tx hx
                                  have ⟨sy, tyEq, _⟩ := checkExpr_sound env ctx tx.ty y ty' hy
                                  have ⟨sz, tzEq, _⟩ := checkExpr_sound env ctx tx.ty z tz hz
                                  exact ⟨⟨hnum, rfl, tyEq, tzEq, sx, sy, sz⟩, rfl⟩
  | unop sp op a =>
      unfold inferExpr at h; simp only [Bind.bind, Except.bind] at h
      cases op with
      | hold =>
          cases ha : inferExpr env { ctx with curClk := .always } a with
          | error _ => rw [ha] at h; simp at h
          | ok ta =>
              rw [ha] at h; injection h with hEq; subst hEq
              have ⟨sa, _⟩ := inferExpr_sound env { ctx with curClk := .always } a ta ha
              exact ⟨⟨sa, rfl⟩, rfl⟩
      | prev =>
          cases hsb : isStateBackedExpr ctx a with
          | false => rw [hsb] at h; simp [CheckM.fail] at h
          | true =>
              rw [hsb] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
              cases ha : inferExpr env ctx a with
              | error _ => rw [ha] at h; simp at h
              | ok ta =>
                  rw [ha] at h; injection h with hEq; subst hEq
                  have ⟨sa, _⟩ := inferExpr_sound env ctx a ta ha
                  exact ⟨⟨sa, rfl⟩, rfl⟩
      | not =>
          cases ha : checkExpr env ctx .bool a with
          | error _ => rw [ha] at h; simp at h
          | ok ta =>
              rw [ha] at h; injection h with hEq; subst hEq
              have ⟨sa, hty, _⟩ := checkExpr_sound env ctx .bool a ta ha
              exact ⟨⟨sa, hty, rfl⟩, rfl⟩
      | neg =>
          cases ha : inferExpr env ctx a with
          | error _ => rw [ha] at h; simp at h
          | ok ta =>
              rw [ha] at h; dsimp only at h
              cases hcond : (ta.ty.isNumeric || (match ta.ty with | .vec3 inner => inner.isNumeric | _ => false)) with
              | false => rw [hcond] at h; simp [CheckM.fail] at h
              | true =>
                  rw [hcond] at h; simp only [↓reduceIte] at h
                  injection h with hEq; subst hEq
                  have ⟨sa, _⟩ := inferExpr_sound env ctx a ta ha
                  exact ⟨⟨sa, rfl⟩, rfl⟩
      | bitNot =>
          cases ha : inferExpr env ctx a with
          | error _ => rw [ha] at h; simp at h
          | ok ta =>
              rw [ha] at h; dsimp only at h
              cases hcond : (ta.ty.isBitwiseInt || ta.ty == .hv4k) with
              | false => rw [hcond] at h; simp [CheckM.fail] at h
              | true =>
                  rw [hcond] at h; simp only [↓reduceIte] at h
                  injection h with hEq; subst hEq
                  have ⟨sa, _⟩ := inferExpr_sound env ctx a ta ha
                  exact ⟨⟨sa, rfl⟩, rfl⟩
  | binop sp op a b =>
      unfold inferExpr at h; simp only [Bind.bind, Except.bind] at h
      cases hp : inferLitPair env ctx a b with
      | error _ => rw [hp] at h; simp at h
      | ok p =>
          rw [hp] at h; dsimp only at h
          have ⟨htyEq, sa, sb⟩ := inferLitPair_sound env ctx a b p hp
          cases hc1 : checkClockCompat p.1.clk p.2.clk sp with
          | error _ => rw [hc1] at h; simp at h
          | ok c =>
              rw [hc1] at h; dsimp only at h
              cases hc2 : checkClockCompat ctx.curClk c sp with
              | error _ => rw [hc2] at h; simp at h
              | ok _ =>
                  rw [hc2] at h; dsimp only at h
                  cases hres : binopResultTy op p.1.ty with
                  | none => rw [hres] at h; simp [CheckM.fail] at h
                  | some resTy =>
                      rw [hres] at h; injection h with hEq; subst hEq
                      exact ⟨⟨htyEq, hres, sa, sb⟩, rfl⟩
  | fieldGet sp b fld =>
      unfold inferExpr at h; simp only [Bind.bind, Except.bind] at h
      cases hb : inferExpr env ctx b with
      | error _ => rw [hb] at h; simp at h
      | ok tb =>
          rw [hb] at h; dsimp only at h
          have ⟨sb, _⟩ := inferExpr_sound env ctx b tb hb
          cases ht : tb.ty with
          | vec3 inner =>
              rw [ht] at h; dsimp only at h
              cases hxyz : (fld == "x" || fld == "y" || fld == "z") with
              | true => rw [hxyz] at h; simp only [↓reduceIte] at h; injection h with hEq; subst hEq; exact ⟨sb, rfl⟩
              | false => rw [hxyz] at h; simp [CheckM.fail] at h
          | named rnm =>
              rw [ht] at h; dsimp only at h
              cases hty : env.findType rnm with
              | some tbody =>
                  rw [hty] at h
                  cases tbody with
                  | recordT fs =>
                      dsimp only at h
                      cases hfl : fs.find? (fun p => p.1 == fld) with
                      | some pr => rw [hfl] at h; injection h with hEq; subst hEq; exact ⟨sb, rfl⟩
                      | none => rw [hfl] at h; simp [CheckM.fail] at h
                  | enumT _ => simp [CheckM.fail] at h
              | none => rw [hty] at h; simp [CheckM.fail] at h
          | _ => rw [ht] at h; simp [CheckM.fail] at h
  | indexGet sp arr idx =>
      unfold inferExpr at h
      cases hf : env.findField arr with
      | none => rw [hf] at h; simp [CheckM.fail] at h
      | some fi =>
          rw [hf] at h; dsimp only at h
          split at h
          · simp [CheckM.fail] at h
          · simp only [Bind.bind, Except.bind] at h
            cases hi : inferExpr env ctx idx with
            | error _ => rw [hi] at h; simp at h
            | ok ti =>
                rw [hi] at h; dsimp only at h
                cases hidx : checkIndexArg env fi.dom ti idx.span with
                | error _ => rw [hidx] at h; simp at h
                | ok _ =>
                    rw [hidx] at h; dsimp only at h
                    cases hbk : blanketReadOk ctx.curScope fi.blanket ti with
                    | false => rw [hbk] at h; simp [CheckM.fail] at h
                    | true =>
                        rw [hbk] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                        cases hc1 : checkClockCompat fi.clk ti.clk sp with
                        | error _ => rw [hc1] at h; simp at h
                        | ok c =>
                            rw [hc1] at h; dsimp only at h
                            cases hc2 : checkClockCompat ctx.curClk c sp with
                            | error _ => rw [hc2] at h; simp at h
                            | ok _ =>
                                rw [hc2] at h; injection h with hEq; subst hEq
                                have ⟨si, _⟩ := inferExpr_sound env ctx idx ti hi
                                exact ⟨⟨si, checkIndexArg_eq hidx, fi, hf, rfl, rfl, hbk⟩, rfl⟩
  | indexGet2 sp arr i1 i2 =>
      unfold inferExpr at h
      cases hf : env.findField arr with
      | none => rw [hf] at h; simp [CheckM.fail] at h
      | some fi =>
          rw [hf] at h; dsimp only at h
          cases hp : env.findProdDom fi.dom with
          | none => rw [hp] at h; simp [CheckM.fail] at h
          | some pr =>
              rcases pr with ⟨d1, d2⟩
              rw [hp] at h; simp only [Bind.bind, Except.bind] at h
              cases hi1 : inferExpr env ctx i1 with
              | error _ => rw [hi1] at h; simp at h
              | ok t1 =>
                  rw [hi1] at h; dsimp only at h
                  cases hi2 : inferExpr env ctx i2 with
                  | error _ => rw [hi2] at h; simp at h
                  | ok t2 =>
                      rw [hi2] at h; dsimp only at h
                      cases h1 : checkIndexArg env d1 t1 i1.span with
                      | error _ => rw [h1] at h; simp at h
                      | ok _ =>
                          rw [h1] at h; dsimp only at h
                          cases h2 : checkIndexArg env d2 t2 i2.span with
                          | error _ => rw [h2] at h; simp at h
                          | ok _ =>
                              rw [h2] at h; dsimp only at h
                              cases hbk : blanketReadOk ctx.curScope fi.blanket t1 with
                              | false => rw [hbk] at h; simp [CheckM.fail] at h
                              | true =>
                                  rw [hbk] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                                  cases hc1 : checkClockCompat fi.clk t1.clk sp with
                                  | error _ => rw [hc1] at h; simp at h
                                  | ok c1 =>
                                      rw [hc1] at h; dsimp only at h
                                      cases hc2 : checkClockCompat c1 t2.clk sp with
                                      | error _ => rw [hc2] at h; simp at h
                                      | ok c2 =>
                                          rw [hc2] at h; dsimp only at h
                                          cases hc3 : checkClockCompat ctx.curClk c2 sp with
                                          | error _ => rw [hc3] at h; simp at h
                                          | ok _ =>
                                              rw [hc3] at h; injection h with hEq; subst hEq
                                              have ⟨s1, _⟩ := inferExpr_sound env ctx i1 t1 hi1
                                              have ⟨s2, _⟩ := inferExpr_sound env ctx i2 t2 hi2
                                              exact ⟨⟨s1, s2, checkIndexArg_eq h1, checkIndexArg_eq h2, fi, hf, hp, rfl, hbk⟩, rfl⟩
  | entityField sp ent idx fld =>
      unfold inferExpr at h
      cases he : env.findEntity ent with
      | none => rw [he] at h; simp [CheckM.fail] at h
      | some ei =>
          rw [he] at h; dsimp only at h
          split at h
          · simp [CheckM.fail] at h
          · cases hfl : ei.fields.find? (fun p => p.1 == fld) with
            | none => rw [hfl] at h; simp [CheckM.fail] at h
            | some pr =>
                rw [hfl] at h; simp only [Bind.bind, Except.bind] at h
                cases hi : inferExpr env ctx idx with
                | error _ => rw [hi] at h; simp at h
                | ok ti =>
                    rw [hi] at h; dsimp only at h
                    cases hidx : checkIndexArg env ei.dom ti idx.span with
                    | error _ => rw [hidx] at h; simp at h
                    | ok _ =>
                        rw [hidx] at h; dsimp only at h
                        cases hbk : blanketReadOk ctx.curScope ei.blanket ti with
                        | false => rw [hbk] at h; simp [CheckM.fail] at h
                        | true =>
                            rw [hbk] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                            cases hc1 : checkClockCompat ei.clk ti.clk sp with
                            | error _ => rw [hc1] at h; simp at h
                            | ok c =>
                                rw [hc1] at h; dsimp only at h
                                cases hc2 : checkClockCompat ctx.curClk c sp with
                                | error _ => rw [hc2] at h; simp at h
                                | ok _ =>
                                    rw [hc2] at h; injection h with hEq; subst hEq
                                    have ⟨si, _⟩ := inferExpr_sound env ctx idx ti hi
                                    exact ⟨⟨si, checkIndexArg_eq hidx, ei, he, rfl, Or.inr ⟨pr, hfl, rfl⟩, hbk⟩, rfl⟩
  | entityField2 sp ent i1 i2 fld =>
      unfold inferExpr at h
      cases he : env.findEntity ent with
      | none => rw [he] at h; simp [CheckM.fail] at h
      | some ei =>
          rw [he] at h; dsimp only at h
          cases hp : env.findProdDom ei.dom with
          | none => rw [hp] at h; simp [CheckM.fail] at h
          | some pd =>
              rcases pd with ⟨d1, d2⟩
              rw [hp] at h; dsimp only at h
              cases hfl : ei.fields.find? (fun p => p.1 == fld) with
              | none => rw [hfl] at h; simp [CheckM.fail] at h
              | some pr =>
                  rw [hfl] at h; simp only [Bind.bind, Except.bind] at h
                  cases hi1 : inferExpr env ctx i1 with
                  | error _ => rw [hi1] at h; simp at h
                  | ok t1 =>
                      rw [hi1] at h; dsimp only at h
                      cases hi2 : inferExpr env ctx i2 with
                      | error _ => rw [hi2] at h; simp at h
                      | ok t2 =>
                          rw [hi2] at h; dsimp only at h
                          cases h1 : checkIndexArg env d1 t1 i1.span with
                          | error _ => rw [h1] at h; simp at h
                          | ok _ =>
                              rw [h1] at h; dsimp only at h
                              cases h2 : checkIndexArg env d2 t2 i2.span with
                              | error _ => rw [h2] at h; simp at h
                              | ok _ =>
                                  rw [h2] at h; dsimp only at h
                                  cases hbk : blanketReadOk ctx.curScope ei.blanket t1 with
                                  | false => rw [hbk] at h; simp [CheckM.fail] at h
                                  | true =>
                                      rw [hbk] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                                      cases hc1 : checkClockCompat ei.clk t1.clk sp with
                                      | error _ => rw [hc1] at h; simp at h
                                      | ok c1 =>
                                          rw [hc1] at h; dsimp only at h
                                          cases hc2 : checkClockCompat c1 t2.clk sp with
                                          | error _ => rw [hc2] at h; simp at h
                                          | ok c2 =>
                                              rw [hc2] at h; dsimp only at h
                                              cases hc3 : checkClockCompat ctx.curClk c2 sp with
                                              | error _ => rw [hc3] at h; simp at h
                                              | ok _ =>
                                                  rw [hc3] at h; injection h with hEq; subst hEq
                                                  have ⟨s1, _⟩ := inferExpr_sound env ctx i1 t1 hi1
                                                  have ⟨s2, _⟩ := inferExpr_sound env ctx i2 t2 hi2
                                                  exact ⟨⟨s1, s2, checkIndexArg_eq h1, checkIndexArg_eq h2, ei, he, hp, ⟨pr, hfl, rfl⟩, hbk⟩, rfl⟩
  | sliceAll sp ent fld =>
      unfold inferExpr at h
      cases he : env.findEntity ent with
      | none => rw [he] at h; simp [CheckM.fail] at h
      | some ei =>
          rw [he] at h; dsimp only at h
          cases hfl : ei.fields.find? (fun p => p.1 == fld) with
          | none => rw [hfl] at h; simp [CheckM.fail] at h
          | some pr =>
              rw [hfl] at h; dsimp only at h
              cases hsc : ctx.curScope with
              | agent _ => rw [hsc] at h; simp [CheckM.fail] at h
              | world =>
                  rw [hsc] at h; injection h with hEq; subst hEq
                  exact ⟨rfl, rfl⟩
  | letE sp x v b =>
      unfold inferExpr at h; simp only [Bind.bind, Except.bind] at h
      cases hv : inferExpr env ctx v with
      | error _ => rw [hv] at h; simp at h
      | ok tv =>
          rw [hv] at h; dsimp only at h
          cases hb : inferExpr env (ctx.pushLocal x tv.ty tv.clk (isStateBackedExpr ctx v)) b with
          | error _ => rw [hb] at h; simp at h
          | ok tb =>
              rw [hb] at h; dsimp only at h
              cases hc : checkClockCompat tv.clk tb.clk sp with
              | error _ => rw [hc] at h; simp at h
              | ok c =>
                  rw [hc] at h; injection h with hEq; subst hEq
                  have ⟨sv, _⟩ := inferExpr_sound env ctx v tv hv
                  have ⟨sb, _⟩ := inferExpr_sound env _ b tb hb
                  exact ⟨⟨rfl, sv, sb⟩, rfl⟩
  | ifE sp cond thn els =>
      unfold inferExpr at h; simp only [Bind.bind, Except.bind] at h
      cases hc0 : checkExpr env ctx .bool cond with
      | error _ => rw [hc0] at h; simp at h
      | ok tc =>
          rw [hc0] at h; dsimp only at h
          have ⟨sc, hcty, _⟩ := checkExpr_sound env ctx .bool cond tc hc0
          cases hp : inferLitPair env ctx thn els with
          | error _ => rw [hp] at h; simp at h
          | ok p =>
              rw [hp] at h; dsimp only at h
              have ⟨hteq, st, se⟩ := inferLitPair_sound env ctx thn els p hp
              cases hc1 : checkClockCompat tc.clk p.1.clk sp with
              | error _ => rw [hc1] at h; simp at h
              | ok c1 =>
                  rw [hc1] at h; dsimp only at h
                  cases hc2 : checkClockCompat c1 p.2.clk sp with
                  | error _ => rw [hc2] at h; simp at h
                  | ok c2 =>
                      rw [hc2] at h; dsimp only at h
                      cases hc3 : checkClockCompat ctx.curClk c2 sp with
                      | error _ => rw [hc3] at h; simp at h
                      | ok _ =>
                          rw [hc3] at h; injection h with hEq; subst hEq
                          exact ⟨⟨hcty, rfl, hteq.symm, sc, st, se⟩, rfl⟩
  | matchE sp scrut arms =>
      unfold inferExpr at h
      cases arms with
      | nil => simp [CheckM.fail] at h
      | cons a0 arest =>
          simp only [Bind.bind, Except.bind] at h
          cases hs : inferExpr env ctx scrut with
          | error _ => rw [hs] at h; simp at h
          | ok ts =>
              rw [hs] at h; dsimp only at h
              cases ha : inferMatchArms env ctx ts.ty ts.clk sp (a0 :: arest) with
              | error _ => rw [ha] at h; simp at h
              | ok res =>
                  rcases res with ⟨tarms, resTy, armsClk⟩
                  rw [ha] at h; dsimp only at h
                  cases hexh : patsExhaustive env ts.ty (tarms.map Prod.fst) with
                  | false => rw [hexh] at h; simp [CheckM.fail] at h
                  | true =>
                      rw [hexh] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                      cases hc1 : checkClockCompat ts.clk armsClk sp with
                      | error _ => rw [hc1] at h; simp at h
                      | ok c =>
                          rw [hc1] at h; dsimp only at h
                          cases hc2 : checkClockCompat ctx.curClk c sp with
                          | error _ => rw [hc2] at h; simp at h
                          | ok _ =>
                              rw [hc2] at h; injection h with hEq; subst hEq
                              have ⟨ss, _⟩ := inferExpr_sound env ctx scrut ts hs
                              have har := inferMatchArms_sound env ctx ts.ty ts.clk sp (a0 :: arest) tarms resTy armsClk ha
                              exact ⟨⟨ss, hexh, har⟩, rfl⟩
  | repeatE sp k acc init body =>
      unfold inferExpr at h
      cases hk : (k == 0) with
      | true => rw [hk] at h; simp [CheckM.fail] at h
      | false =>
          rw [hk] at h; simp only [Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind] at h
          cases hi : inferExpr env ctx init with
          | error _ => rw [hi] at h; simp at h
          | ok ti =>
              rw [hi] at h; dsimp only at h
              cases hb : checkExpr env (ctx.pushLocal acc ti.ty ti.clk false) ti.ty body with
              | error _ => rw [hb] at h; simp at h
              | ok tb =>
                  rw [hb] at h; dsimp only at h
                  cases hc : checkClockCompat ti.clk tb.clk sp with
                  | error _ => rw [hc] at h; simp at h
                  | ok c =>
                      rw [hc] at h; injection h with hEq; subst hEq
                      have ⟨si, _⟩ := inferExpr_sound env ctx init ti hi
                      have ⟨sb, hbt, _⟩ := checkExpr_sound env _ ti.ty body tb hb
                      have hpos : 0 < k := by
                        have hne : k ≠ 0 := fun h0 => by rw [h0] at hk; simp at hk
                        omega
                      exact ⟨⟨hpos, rfl, hbt, si, sb⟩, rfl⟩
  | foldE sp v dom acc init body =>
      unfold inferExpr at h
      cases hd : env.hasDom dom with
      | false => rw [hd] at h; simp [CheckM.fail] at h
      | true =>
          rw [hd] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind] at h
          cases hi : inferExpr env ctx init with
          | error _ => rw [hi] at h; simp at h
          | ok ti =>
              rw [hi] at h; dsimp only at h
              cases hb : checkExpr env ((ctx.pushLocal v (.idx dom) .always false).pushLocal acc ti.ty ti.clk false) ti.ty body with
              | error _ => rw [hb] at h; simp at h
              | ok tb =>
                  rw [hb] at h; dsimp only at h
                  cases hc : checkClockCompat ti.clk tb.clk sp with
                  | error _ => rw [hc] at h; simp at h
                  | ok c =>
                      rw [hc] at h; injection h with hEq; subst hEq
                      have ⟨si, _⟩ := inferExpr_sound env ctx init ti hi
                      have ⟨sb, hbt, _⟩ := checkExpr_sound env _ ti.ty body tb hb
                      exact ⟨⟨hd, rfl, hbt, si, sb⟩, rfl⟩
  | forExpr sp v dom body =>
      unfold inferExpr at h
      cases hd : env.hasDom dom with
      | false => rw [hd] at h; simp [CheckM.fail] at h
      | true =>
          rw [hd] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind] at h
          cases hb : inferExpr env (ctx.pushLocal v (.idx dom) .always false) body with
          | error _ => rw [hb] at h; simp at h
          | ok tb =>
              rw [hb] at h; injection h with hEq; subst hEq
              have ⟨sb, _⟩ := inferExpr_sound env _ body tb hb
              exact ⟨⟨hd, rfl, sb⟩, rfl⟩
  | soacMap sp v dom body =>
      unfold inferExpr at h
      cases hd : env.hasDom dom with
      | false => rw [hd] at h; simp [CheckM.fail] at h
      | true =>
          rw [hd] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind] at h
          cases hb : inferExpr env (ctx.pushLocal v (.idx dom) .always false) body with
          | error _ => rw [hb] at h; simp at h
          | ok tb =>
              rw [hb] at h; injection h with hEq; subst hEq
              have ⟨sb, _⟩ := inferExpr_sound env _ body tb hb
              exact ⟨⟨hd, rfl, sb⟩, rfl⟩
  | soacReduce sp op init src =>
      unfold inferExpr at h
      cases hsub : (op == .sub) with
      | true => rw [hsub] at h; simp [CheckM.fail] at h
      | false =>
          rw [hsub] at h; simp only [Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind] at h
          have hneSub : op ≠ .sub := by intro h0; subst h0; cases hsub
          cases hs : inferExpr env ctx src with
          | error _ => rw [hs] at h; simp at h
          | ok ts =>
              rw [hs] at h; dsimp only at h
              cases hop : soacOpValidForTy op ts.ty with
              | false => rw [hop] at h; simp [CheckM.fail] at h
              | true =>
                  rw [hop] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                  cases hi : checkExpr env ctx ts.ty init with
                  | error _ => rw [hi] at h; simp at h
                  | ok ti =>
                      rw [hi] at h; dsimp only at h
                      cases hc1 : checkClockCompat ti.clk ts.clk sp with
                      | error _ => rw [hc1] at h; simp at h
                      | ok c =>
                          rw [hc1] at h; dsimp only at h
                          cases hc2 : checkClockCompat ctx.curClk c sp with
                          | error _ => rw [hc2] at h; simp at h
                          | ok _ =>
                              rw [hc2] at h; injection h with hEq; subst hEq
                              have ⟨ss, _⟩ := inferExpr_sound env ctx src ts hs
                              have ⟨si, hit, _⟩ := checkExpr_sound env ctx ts.ty init ti hi
                              exact ⟨⟨hneSub, hop, hit, rfl, si, ss⟩, rfl⟩
  | soacScan sp op init src =>
      unfold inferExpr at h
      cases hsub : (op == .sub) with
      | true => rw [hsub] at h; simp [CheckM.fail] at h
      | false =>
          rw [hsub] at h; simp only [Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind] at h
          have hneSub : op ≠ .sub := by intro h0; subst h0; cases hsub
          cases hs : inferExpr env ctx src with
          | error _ => rw [hs] at h; simp at h
          | ok ts =>
              rw [hs] at h; dsimp only at h
              cases hop : soacOpValidForTy op ts.ty with
              | false => rw [hop] at h; simp [CheckM.fail] at h
              | true =>
                  rw [hop] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                  cases hi : checkExpr env ctx ts.ty init with
                  | error _ => rw [hi] at h; simp at h
                  | ok ti =>
                      rw [hi] at h; dsimp only at h
                      cases hc1 : checkClockCompat ti.clk ts.clk sp with
                      | error _ => rw [hc1] at h; simp at h
                      | ok c =>
                          rw [hc1] at h; dsimp only at h
                          cases hc2 : checkClockCompat ctx.curClk c sp with
                          | error _ => rw [hc2] at h; simp at h
                          | ok _ =>
                              rw [hc2] at h; injection h with hEq; subst hEq
                              have ⟨ss, _⟩ := inferExpr_sound env ctx src ts hs
                              have ⟨si, hit, _⟩ := checkExpr_sound env ctx ts.ty init ti hi
                              exact ⟨⟨hneSub, hop, hit, rfl, si, ss⟩, rfl⟩
  | soacScatter sp op dst idx src =>
      unfold inferExpr at h
      cases hsub : (op == .sub) with
      | true => rw [hsub] at h; simp [CheckM.fail] at h
      | false =>
          rw [hsub] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
          have hneSub : op ≠ .sub := by intro h0; subst h0; cases hsub
          cases hf : env.findField dst with
          | none => rw [hf] at h; simp [CheckM.fail] at h
          | some fi =>
              rw [hf] at h; dsimp only at h
              cases hop : soacOpValidForTy op fi.ty with
              | false => rw [hop] at h; simp [CheckM.fail] at h
              | true =>
                  rw [hop] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind] at h
                  cases hi : inferExpr env ctx idx with
                  | error _ => rw [hi] at h; simp at h
                  | ok ti =>
                      rw [hi] at h; dsimp only at h
                      cases hidx : checkIndexArg env fi.dom ti idx.span with
                      | error _ => rw [hidx] at h; simp at h
                      | ok _ =>
                          rw [hidx] at h; dsimp only at h
                          cases hs : checkExpr env ctx fi.ty src with
                          | error _ => rw [hs] at h; simp at h
                          | ok ts =>
                              rw [hs] at h; dsimp only at h
                              cases hc1 : checkClockCompat ti.clk ts.clk sp with
                              | error _ => rw [hc1] at h; simp at h
                              | ok c1 =>
                                  rw [hc1] at h; dsimp only at h
                                  cases hc2 : checkClockCompat c1 fi.clk sp with
                                  | error _ => rw [hc2] at h; simp at h
                                  | ok c2 =>
                                      rw [hc2] at h; dsimp only at h
                                      cases hc3 : checkClockCompat ctx.curClk c2 sp with
                                      | error _ => rw [hc3] at h; simp at h
                                      | ok _ =>
                                          rw [hc3] at h; injection h with hEq; subst hEq
                                          have ⟨si, _⟩ := inferExpr_sound env ctx idx ti hi
                                          have ⟨ss, hst, _⟩ := checkExpr_sound env ctx fi.ty src ts hs
                                          exact ⟨⟨hneSub, hop, hst, si, ss, fi, hf, rfl, checkIndexArg_eq hidx⟩, rfl⟩
  | call sp fn args =>
      unfold inferExpr at h
      exact inferCallExpr_sound env ctx sp fn args te h
termination_by sizeOf e * 4 + 2

private theorem inferLitPair_sound (env : ElabEnv) (ctx : LocalCtx)
    (a b : DeclExpr) (p : TypedExpr × TypedExpr)
    (h : inferLitPair env ctx a b = .ok p) :
    p.1.ty = p.2.ty ∧ ExprSound env p.1 ∧ ExprSound env p.2 := by
  unfold inferLitPair at h
  cases a with
  | lit spa na =>
      cases b with
      | lit spb nb =>
          dsimp only at h; injection h with hEq; subst hEq; exact ⟨rfl, rfl, rfl⟩
      | _ =>
          simp only [Bind.bind, Except.bind] at h
          cases h1 : inferExpr env ctx _ with
          | error _ => rw [h1] at h; simp at h
          | ok tb =>
              rw [h1] at h; dsimp only at h
              cases h2 : checkExpr env ctx tb.ty (.lit spa na) with
              | error _ => rw [h2] at h; simp at h
              | ok ta =>
                  rw [h2] at h; injection h with hEq; subst hEq
                  have ⟨sb, _⟩ := inferExpr_sound env ctx _ tb h1
                  have ⟨sa, hta, _⟩ := checkExpr_sound env ctx tb.ty (.lit spa na) ta h2
                  exact ⟨hta, sa, sb⟩
  | _ =>
      simp only [Bind.bind, Except.bind] at h
      cases h1 : inferExpr env ctx _ with
      | error _ => rw [h1] at h; simp at h
      | ok ta =>
          rw [h1] at h; dsimp only at h
          cases h2 : checkExpr env ctx ta.ty b with
          | error _ => rw [h2] at h; simp at h
          | ok tb =>
              rw [h2] at h; injection h with hEq; subst hEq
              have ⟨sa, _⟩ := inferExpr_sound env ctx _ ta h1
              have ⟨sb, htb, _⟩ := checkExpr_sound env ctx ta.ty b tb h2
              exact ⟨htb.symm, sa, sb⟩
termination_by (sizeOf a + sizeOf b) * 4 + 4

private theorem checkArgList_sound (env : ElabEnv) (ctx : LocalCtx) (sp : Span) (fn : String)
    (tys : List DeclTy) (es : List DeclExpr) (tes : List TypedExpr) (c : ClockId)
    (h : checkArgList env ctx sp fn tys es = .ok (tes, c)) :
    ExprListSound env tes := by
  cases tys with
  | nil =>
      cases es with
      | nil => unfold checkArgList at h; injection h with hEq; injection hEq with h1 _; subst h1; trivial
      | cons _ _ => unfold checkArgList at h; simp [CheckM.fail] at h
  | cons ty restT =>
      cases es with
      | nil => unfold checkArgList at h; simp [CheckM.fail] at h
      | cons e restE =>
          unfold checkArgList at h; simp only [Bind.bind, Except.bind] at h
          cases he : checkExpr env ctx ty e with
          | error _ => rw [he] at h; simp at h
          | ok te =>
              rw [he] at h; dsimp only at h
              cases hr : checkArgList env ctx sp fn restT restE with
              | error _ => rw [hr] at h; simp at h
              | ok res =>
                  rcases res with ⟨restTes, crest⟩
                  rw [hr] at h; dsimp only at h
                  cases hc : checkClockCompat te.clk crest sp with
                  | error _ => rw [hc] at h; simp at h
                  | ok _ =>
                      rw [hc] at h; injection h with hEq; injection hEq with h1 _; subst h1
                      exact ⟨(checkExpr_sound env ctx ty e te he).1, checkArgList_sound env ctx sp fn restT restE restTes crest hr⟩
termination_by sizeOf es * 4 + 1

private theorem inferCallExpr_sound (env : ElabEnv) (ctx : LocalCtx) (sp : Span) (fn : String)
    (args : List DeclExpr) (te : TypedExpr)
    (h : inferCallExpr env ctx sp fn args = .ok te) :
    ExprSound env te ∧ te.scope = ctx.curScope := by
  unfold inferCallExpr at h
  cases hs : env.findStep fn with
  | some p =>
      rcases p with ⟨ptys, rty⟩
      rw [hs] at h; simp only [Bind.bind, Except.bind] at h
      cases ha : checkArgList env ctx sp fn ptys args with
      | error _ => rw [ha] at h; simp at h
      | ok res =>
          rcases res with ⟨targs, c⟩
          rw [ha] at h; dsimp only at h
          cases hc : checkClockCompat ctx.curClk c sp with
          | error _ => rw [hc] at h; simp at h
          | ok _ =>
              rw [hc] at h; injection h with hEq; subst hEq
              exact ⟨checkArgList_sound env ctx sp fn ptys args targs c ha, rfl⟩
  | none =>
      rw [hs] at h; dsimp only at h
      cases hsh : env.findShape fn with
      | some p =>
          rcases p with ⟨pty, rty⟩
          rw [hsh] at h; dsimp only at h
          cases args with
          | cons a0 rest =>
              cases rest with
              | nil =>
                  simp only [Bind.bind, Except.bind] at h
                  cases ha : checkExpr env ctx pty a0 with
                  | error _ => rw [ha] at h; simp at h
                  | ok ta =>
                      rw [ha] at h; dsimp only at h
                      cases hc : checkClockCompat ctx.curClk ta.clk sp with
                      | error _ => rw [hc] at h; simp at h
                      | ok _ =>
                          rw [hc] at h; injection h with hEq; subst hEq
                          exact ⟨⟨(checkExpr_sound env ctx pty a0 ta ha).1, trivial⟩, rfl⟩
              | cons _ _ => simp [CheckM.fail] at h
          | nil => simp [CheckM.fail] at h
      | none =>
          rw [hsh] at h; dsimp only at h
          cases hv : env.findVariant fn with
          | some p =>
              rcases p with ⟨enm, mp⟩
              rw [hv] at h
              cases mp with
              | none =>
                  cases args with
                  | nil => injection h with hEq; subst hEq; exact ⟨trivial, rfl⟩
                  | cons _ _ => simp [CheckM.fail] at h
              | some pty =>
                  cases args with
                  | cons a0 rest =>
                      cases rest with
                      | nil =>
                          simp only [Bind.bind, Except.bind] at h
                          cases ha : checkExpr env ctx pty a0 with
                          | error _ => rw [ha] at h; simp at h
                          | ok ta =>
                              rw [ha] at h; dsimp only at h
                              cases hc : checkClockCompat ctx.curClk ta.clk sp with
                              | error _ => rw [hc] at h; simp at h
                              | ok _ =>
                                  rw [hc] at h; injection h with hEq; subst hEq
                                  exact ⟨⟨(checkExpr_sound env ctx pty a0 ta ha).1, trivial⟩, rfl⟩
                      | cons _ _ => simp [CheckM.fail] at h
                  | nil => simp [CheckM.fail] at h
          | none =>
              rw [hv] at h; dsimp only at h
              exact inferBuiltinCall_sound env ctx sp fn args te h
termination_by sizeOf args * 4 + 3

private theorem inferBuiltinCall_sound (env : ElabEnv) (ctx : LocalCtx) (sp : Span) (fn : String)
    (args : List DeclExpr) (te : TypedExpr)
    (h : inferBuiltinCall env ctx sp fn args = .ok te) :
    ExprSound env te ∧ te.scope = ctx.curScope := by
  unfold inferBuiltinCall at h
  split at h
  · -- sheaf_h1
    rename_i sliceE domSp edgeNm
    split at h
    · simp [CheckM.fail] at h
    · simp only [Bind.bind, Except.bind] at h
      cases hs : inferExpr env ctx sliceE with
      | error _ => rw [hs] at h; simp at h
      | ok ts =>
          rw [hs] at h; injection h with hEq; subst hEq
          exact ⟨⟨(inferExpr_sound env ctx sliceE ts hs).1, trivial, trivial⟩, rfl⟩
  · -- abs
    rename_i a
    simp only [Bind.bind, Except.bind] at h
    cases ha : inferExpr env ctx a with
    | error _ => rw [ha] at h; simp at h
    | ok ta =>
        rw [ha] at h; dsimp only at h; split at h
        · injection h with hEq; subst hEq
          exact ⟨⟨(inferExpr_sound env ctx a ta ha).1, trivial⟩, rfl⟩
        · simp [CheckM.fail] at h
  · -- isqrt
    rename_i a
    simp only [Bind.bind, Except.bind] at h
    cases ha : inferExpr env ctx a with
    | error _ => rw [ha] at h; simp at h
    | ok ta =>
        rw [ha] at h; dsimp only at h; split at h
        · injection h with hEq; subst hEq
          exact ⟨⟨(inferExpr_sound env ctx a ta ha).1, trivial⟩, rfl⟩
        · simp [CheckM.fail] at h
  · -- min
    rename_i a b
    simp only [Bind.bind, Except.bind] at h
    cases ha : inferExpr env ctx a with
    | error _ => rw [ha] at h; simp at h
    | ok ta =>
        rw [ha] at h; dsimp only at h; split at h
        · simp [CheckM.fail] at h
        · cases hb : checkExpr env ctx ta.ty b with
          | error _ => rw [hb] at h; simp at h
          | ok tb =>
              rw [hb] at h; dsimp only at h
              cases hc : checkClockCompat ta.clk tb.clk sp with
              | error _ => rw [hc] at h; simp at h
              | ok _ =>
                  rw [hc] at h; injection h with hEq; subst hEq
                  exact ⟨⟨(inferExpr_sound env ctx a ta ha).1, (checkExpr_sound env ctx ta.ty b tb hb).1, trivial⟩, rfl⟩
  · -- max
    rename_i a b
    simp only [Bind.bind, Except.bind] at h
    cases ha : inferExpr env ctx a with
    | error _ => rw [ha] at h; simp at h
    | ok ta =>
        rw [ha] at h; dsimp only at h; split at h
        · simp [CheckM.fail] at h
        · cases hb : checkExpr env ctx ta.ty b with
          | error _ => rw [hb] at h; simp at h
          | ok tb =>
              rw [hb] at h; dsimp only at h
              cases hc : checkClockCompat ta.clk tb.clk sp with
              | error _ => rw [hc] at h; simp at h
              | ok _ =>
                  rw [hc] at h; injection h with hEq; subst hEq
                  exact ⟨⟨(inferExpr_sound env ctx a ta ha).1, (checkExpr_sound env ctx ta.ty b tb hb).1, trivial⟩, rfl⟩
  · -- clamp
    rename_i x lo hi
    simp only [Bind.bind, Except.bind] at h
    cases hx : inferExpr env ctx x with
    | error _ => rw [hx] at h; simp at h
    | ok tx =>
        rw [hx] at h; dsimp only at h; split at h
        · simp [CheckM.fail] at h
        · cases hlo : checkExpr env ctx tx.ty lo with
          | error _ => rw [hlo] at h; simp at h
          | ok tlo =>
              rw [hlo] at h; dsimp only at h
              cases hhi : checkExpr env ctx tx.ty hi with
              | error _ => rw [hhi] at h; simp at h
              | ok thi =>
                  rw [hhi] at h; dsimp only at h
                  cases hc1 : checkClockCompat tx.clk tlo.clk sp with
                  | error _ => rw [hc1] at h; simp at h
                  | ok c1 =>
                      rw [hc1] at h; dsimp only at h
                      cases hc2 : checkClockCompat c1 thi.clk sp with
                      | error _ => rw [hc2] at h; simp at h
                      | ok _ =>
                          rw [hc2] at h; injection h with hEq; subst hEq
                          exact ⟨⟨(inferExpr_sound env ctx x tx hx).1, (checkExpr_sound env ctx tx.ty lo tlo hlo).1, (checkExpr_sound env ctx tx.ty hi thi hhi).1, trivial⟩, rfl⟩
  · -- xor_bind
    rename_i a b
    simp only [Bind.bind, Except.bind] at h
    cases ha : checkExpr env ctx .hv4k a with
    | error _ => rw [ha] at h; simp at h
    | ok ta =>
        rw [ha] at h; dsimp only at h
        cases hb : checkExpr env ctx .hv4k b with
        | error _ => rw [hb] at h; simp at h
        | ok tb =>
            rw [hb] at h; dsimp only at h
            cases hc : checkClockCompat ta.clk tb.clk sp with
            | error _ => rw [hc] at h; simp at h
            | ok _ =>
                rw [hc] at h; injection h with hEq; subst hEq
                exact ⟨⟨(checkExpr_sound env ctx .hv4k a ta ha).1, (checkExpr_sound env ctx .hv4k b tb hb).1, trivial⟩, rfl⟩
  · -- permute
    rename_i a k
    simp only [Bind.bind, Except.bind] at h
    cases ha : checkExpr env ctx .hv4k a with
    | error _ => rw [ha] at h; simp at h
    | ok ta =>
        rw [ha] at h; dsimp only at h
        cases hk : inferExpr env ctx k with
        | error _ => rw [hk] at h; simp at h
        | ok tk =>
            rw [hk] at h; dsimp only at h; split at h
            · simp [CheckM.fail] at h
            · cases hc : checkClockCompat ta.clk tk.clk sp with
              | error _ => rw [hc] at h; simp at h
              | ok _ =>
                  rw [hc] at h; injection h with hEq; subst hEq
                  exact ⟨⟨(checkExpr_sound env ctx .hv4k a ta ha).1, (inferExpr_sound env ctx k tk hk).1, trivial⟩, rfl⟩
  · -- bundle_maj
    rename_i a b c
    simp only [Bind.bind, Except.bind] at h
    cases ha : checkExpr env ctx .hv4k a with
    | error _ => rw [ha] at h; simp at h
    | ok ta =>
        rw [ha] at h; dsimp only at h
        cases hb : checkExpr env ctx .hv4k b with
        | error _ => rw [hb] at h; simp at h
        | ok tb =>
            rw [hb] at h; dsimp only at h
            cases hc0 : checkExpr env ctx .hv4k c with
            | error _ => rw [hc0] at h; simp at h
            | ok tc =>
                rw [hc0] at h; dsimp only at h
                cases hc1 : checkClockCompat ta.clk tb.clk sp with
                | error _ => rw [hc1] at h; simp at h
                | ok c1 =>
                    rw [hc1] at h; dsimp only at h
                    cases hc2 : checkClockCompat c1 tc.clk sp with
                    | error _ => rw [hc2] at h; simp at h
                    | ok _ =>
                        rw [hc2] at h; injection h with hEq; subst hEq
                        exact ⟨⟨(checkExpr_sound env ctx .hv4k a ta ha).1, (checkExpr_sound env ctx .hv4k b tb hb).1, (checkExpr_sound env ctx .hv4k c tc hc0).1, trivial⟩, rfl⟩
  · -- popcnt
    rename_i a
    simp only [Bind.bind, Except.bind] at h
    cases ha : inferExpr env ctx a with
    | error _ => rw [ha] at h; simp at h
    | ok ta =>
        rw [ha] at h; dsimp only at h; split at h
        · injection h with hEq; subst hEq
          exact ⟨⟨(inferExpr_sound env ctx a ta ha).1, trivial⟩, rfl⟩
        · simp [CheckM.fail] at h
  · -- hamming
    rename_i a b
    simp only [Bind.bind, Except.bind] at h
    cases ha : checkExpr env ctx .hv4k a with
    | error _ => rw [ha] at h; simp at h
    | ok ta =>
        rw [ha] at h; dsimp only at h
        cases hb : checkExpr env ctx .hv4k b with
        | error _ => rw [hb] at h; simp at h
        | ok tb =>
            rw [hb] at h; dsimp only at h
            cases hc : checkClockCompat ta.clk tb.clk sp with
            | error _ => rw [hc] at h; simp at h
            | ok _ =>
                rw [hc] at h; injection h with hEq; subst hEq
                exact ⟨⟨(checkExpr_sound env ctx .hv4k a ta ha).1, (checkExpr_sound env ctx .hv4k b tb hb).1, trivial⟩, rfl⟩
  · -- to_fix16
    rename_i a
    simp only [Bind.bind, Except.bind] at h
    cases ha : inferExpr env ctx a with
    | error _ => rw [ha] at h; simp at h
    | ok ta =>
        rw [ha] at h; dsimp only at h
        cases hcond : (ta.ty.isNumeric || (match ta.ty with | .idx _ => true | _ => false)) with
        | false => rw [hcond] at h; simp [CheckM.fail] at h
        | true =>
            rw [hcond] at h; simp only [↓reduceIte] at h
            injection h with hEq; subst hEq
            exact ⟨⟨(inferExpr_sound env ctx a ta ha).1, trivial⟩, rfl⟩
  · -- to_i32
    rename_i a
    simp only [Bind.bind, Except.bind] at h
    cases ha : inferExpr env ctx a with
    | error _ => rw [ha] at h; simp at h
    | ok ta =>
        rw [ha] at h; dsimp only at h
        cases hcond : (ta.ty.isNumeric || (match ta.ty with | .idx _ => true | _ => false)) with
        | false => rw [hcond] at h; simp [CheckM.fail] at h
        | true =>
            rw [hcond] at h; simp only [↓reduceIte] at h
            injection h with hEq; subst hEq
            exact ⟨⟨(inferExpr_sound env ctx a ta ha).1, trivial⟩, rfl⟩
  · -- to_u32
    rename_i a
    simp only [Bind.bind, Except.bind] at h
    cases ha : inferExpr env ctx a with
    | error _ => rw [ha] at h; simp at h
    | ok ta =>
        rw [ha] at h; dsimp only at h
        cases hcond : (ta.ty.isNumeric || (match ta.ty with | .idx _ => true | _ => false)) with
        | false => rw [hcond] at h; simp [CheckM.fail] at h
        | true =>
            rw [hcond] at h; simp only [↓reduceIte] at h
            injection h with hEq; subst hEq
            exact ⟨⟨(inferExpr_sound env ctx a ta ha).1, trivial⟩, rfl⟩
  · -- ht_get
    rename_i tSp tNm keyE
    cases hht : env.findHTable tNm with
    | none => rw [hht] at h; simp [CheckM.fail] at h
    | some ht =>
        rw [hht] at h; simp only [Bind.bind, Except.bind] at h
        cases hk : checkExpr env ctx ht.keyTy keyE with
        | error _ => rw [hk] at h; simp at h
        | ok tk =>
            rw [hk] at h; injection h with hEq; subst hEq
            exact ⟨⟨trivial, (checkExpr_sound env ctx ht.keyTy keyE tk hk).1, trivial⟩, rfl⟩
  · -- ht_put
    rename_i tSp tNm keyE valE
    cases hht : env.findHTable tNm with
    | none => rw [hht] at h; simp [CheckM.fail] at h
    | some ht =>
        rw [hht] at h; simp only [Bind.bind, Except.bind] at h
        cases hk : checkExpr env ctx ht.keyTy keyE with
        | error _ => rw [hk] at h; simp at h
        | ok tk =>
            rw [hk] at h; dsimp only at h
            cases hv : checkExpr env ctx ht.valTy valE with
            | error _ => rw [hv] at h; simp at h
            | ok tv =>
                rw [hv] at h; dsimp only at h
                cases hc : checkClockCompat tk.clk tv.clk sp with
                | error _ => rw [hc] at h; simp at h
                | ok _ =>
                    rw [hc] at h; injection h with hEq; subst hEq
                    exact ⟨⟨trivial, (checkExpr_sound env ctx ht.keyTy keyE tk hk).1, (checkExpr_sound env ctx ht.valTy valE tv hv).1, trivial⟩, rfl⟩
  · -- sdf_raymarch
    rename_i sSp sNm origE dirE stepsE
    cases hsh : env.findShape sNm with
    | none => rw [hsh] at h; simp [CheckM.fail] at h
    | some p =>
        rcases p with ⟨pTy, rTy⟩
        rw [hsh] at h; simp only [Bind.bind, Except.bind] at h
        cases ho : checkExpr env ctx pTy origE with
        | error _ => rw [ho] at h; simp at h
        | ok to =>
            rw [ho] at h; dsimp only at h
            cases hd : checkExpr env ctx pTy dirE with
            | error _ => rw [hd] at h; simp at h
            | ok td =>
                rw [hd] at h; dsimp only at h
                cases hs : inferExpr env ctx stepsE with
                | error _ => rw [hs] at h; simp at h
                | ok ts =>
                    rw [hs] at h; dsimp only at h; split at h
                    · simp [CheckM.fail] at h
                    · cases hc1 : checkClockCompat to.clk td.clk sp with
                      | error _ => rw [hc1] at h; simp at h
                      | ok c1 =>
                          rw [hc1] at h; dsimp only at h
                          cases hc2 : checkClockCompat c1 ts.clk sp with
                          | error _ => rw [hc2] at h; simp at h
                          | ok _ =>
                              rw [hc2] at h; injection h with hEq; subst hEq
                              exact ⟨⟨trivial, (checkExpr_sound env ctx pTy origE to ho).1, (checkExpr_sound env ctx pTy dirE td hd).1, (inferExpr_sound env ctx stepsE ts hs).1, trivial⟩, rfl⟩
  · simp [CheckM.fail] at h
termination_by sizeOf args * 4 + 2

private theorem inferMatchArm_sound (env : ElabEnv) (ctx : LocalCtx) (scrutTy : DeclTy)
    (scrutClk : ClockId) (sp : Span) (expectedTy : Option DeclTy) :
    (arm : DeclPat × DeclExpr) → (ta : DeclPat × TypedExpr) → (ty : DeclTy) → (c : ClockId) →
    inferMatchArm env ctx scrutTy scrutClk sp expectedTy arm = .ok (ta, ty, c) →
    ta.2.ty = ty ∧ (match expectedTy with | none => True | some et => ty = et) ∧ ExprSound env ta.2
  | (pat, body), ta, ty, c, h => by
      unfold inferMatchArm at h; simp only [Bind.bind, Except.bind] at h
      cases hctx : bindMatchPat env ctx scrutTy scrutClk sp pat with
      | error _ => rw [hctx] at h; simp at h
      | ok ctx' =>
          rw [hctx] at h; dsimp only at h
          cases expectedTy with
          | none =>
              dsimp only at h
              cases hb : inferExpr env ctx' body with
              | error _ => rw [hb] at h; simp at h
              | ok tb =>
                  rw [hb] at h; injection h with hEq; injection hEq with h1 h2; injection h2 with h2 _; subst h1; subst h2
                  exact ⟨rfl, trivial, (inferExpr_sound env ctx' body tb hb).1⟩
          | some et =>
              dsimp only at h
              cases hb : checkExpr env ctx' et body with
              | error _ => rw [hb] at h; simp at h
              | ok tb =>
                  rw [hb] at h; injection h with hEq; injection hEq with h1 h2; injection h2 with h2 _; subst h1; subst h2
                  have ⟨sb, hty, _⟩ := checkExpr_sound env ctx' et body tb hb
                  exact ⟨rfl, hty, sb⟩
termination_by arm => sizeOf arm * 4 + 1

private theorem inferMatchArms_sound (env : ElabEnv) (ctx : LocalCtx) (scrutTy : DeclTy)
    (scrutClk : ClockId) (sp : Span) (arms : List (DeclPat × DeclExpr))
    (tarms : List (DeclPat × TypedExpr)) (ty : DeclTy) (c : ClockId)
    (h : inferMatchArms env ctx scrutTy scrutClk sp arms = .ok (tarms, ty, c)) :
    ArmListSound env ty tarms := by
  cases arms with
  | nil => unfold inferMatchArms at h; simp [CheckM.fail] at h
  | cons a0 rest =>
      cases rest with
      | nil =>
          unfold inferMatchArms at h; simp only [Bind.bind, Except.bind] at h
          cases h1 : inferMatchArm env ctx scrutTy scrutClk sp none a0 with
          | error _ => rw [h1] at h; simp at h
          | ok res =>
              rcases res with ⟨ta, t1, c1⟩
              rw [h1] at h; injection h with hEq; injection hEq with h1' h2'; injection h2' with h2' _
              subst h1'; subst h2'
              have ⟨hty, _, sa⟩ := inferMatchArm_sound env ctx scrutTy scrutClk sp none a0 ta t1 c1 h1
              exact ⟨hty, sa, trivial⟩
      | cons a1 rest' =>
          unfold inferMatchArms at h; simp only [Bind.bind, Except.bind] at h
          cases h1 : inferMatchArm env ctx scrutTy scrutClk sp none a0 with
          | error _ => rw [h1] at h; simp at h
          | ok res =>
              rcases res with ⟨ta, t1, c1⟩
              rw [h1] at h; dsimp only at h
              cases hr : checkMatchArmsRest env ctx scrutTy scrutClk sp t1 (a1 :: rest') with
              | error _ => rw [hr] at h; simp at h
              | ok res2 =>
                  rcases res2 with ⟨more, c2⟩
                  rw [hr] at h; dsimp only at h
                  cases hc : checkClockCompat c1 c2 sp with
                  | error _ => rw [hc] at h; simp at h
                  | ok _ =>
                      rw [hc] at h; injection h with hEq; injection hEq with h1' h2'; injection h2' with h2' _
                      subst h1'; subst h2'
                      have ⟨hty, _, sa⟩ := inferMatchArm_sound env ctx scrutTy scrutClk sp none a0 ta t1 c1 h1
                      have hmr := checkMatchArmsRest_sound env ctx scrutTy scrutClk sp t1 (a1 :: rest') more c2 hr
                      exact ⟨hty, sa, hmr⟩
termination_by sizeOf arms * 4 + 3

private theorem checkMatchArmsRest_sound (env : ElabEnv) (ctx : LocalCtx) (scrutTy : DeclTy)
    (scrutClk : ClockId) (sp : Span) (expectedTy : DeclTy) (arms : List (DeclPat × DeclExpr))
    (tarms : List (DeclPat × TypedExpr)) (c : ClockId)
    (h : checkMatchArmsRest env ctx scrutTy scrutClk sp expectedTy arms = .ok (tarms, c)) :
    ArmListSound env expectedTy tarms := by
  cases arms with
  | nil =>
      unfold checkMatchArmsRest at h; injection h with hEq; injection hEq with h1 _; subst h1; trivial
  | cons a0 rest =>
      unfold checkMatchArmsRest at h; simp only [Bind.bind, Except.bind] at h
      cases h1 : inferMatchArm env ctx scrutTy scrutClk sp (some expectedTy) a0 with
      | error _ => rw [h1] at h; simp at h
      | ok res =>
          rcases res with ⟨ta, t1, c1⟩
          rw [h1] at h; dsimp only at h
          cases hr : checkMatchArmsRest env ctx scrutTy scrutClk sp expectedTy rest with
          | error _ => rw [hr] at h; simp at h
          | ok res2 =>
              rcases res2 with ⟨more, c2⟩
              rw [hr] at h; dsimp only at h
              cases hc : checkClockCompat c1 c2 sp with
              | error _ => rw [hc] at h; simp at h
              | ok _ =>
                  rw [hc] at h; injection h with hEq; injection hEq with h1' _; subst h1'
                  have ⟨hty, het, sa⟩ := inferMatchArm_sound env ctx scrutTy scrutClk sp (some expectedTy) a0 ta t1 c1 h1
                  have hmr := checkMatchArmsRest_sound env ctx scrutTy scrutClk sp expectedTy rest more c2 hr
                  exact ⟨by rw [hty, het], sa, hmr⟩
termination_by sizeOf arms * 4 + 2
end

/- Statement elaboration soundness (mutual over elabDynStmt / elabDynStmtList). -/
mutual
private theorem elabDynStmt_sound (env : ElabEnv) (ctx : LocalCtx) (s : DynStmt)
    (ts : TypedDynStmt) (ctx' : LocalCtx)
    (h : elabDynStmt env ctx s = .ok (ts, ctx')) :
    StmtSound env ctx.curClk ctx.curScope ctx.curLocality ts ∧
    ctx'.curClk = ctx.curClk ∧ ctx'.curScope = ctx.curScope ∧ ctx'.curLocality = ctx.curLocality := by
  cases s with
  | letS sp x e =>
      unfold elabDynStmt at h; simp only [Bind.bind, Except.bind] at h
      cases he : inferExpr env ctx e with
      | error _ => rw [he] at h; simp at h
      | ok te =>
          rw [he] at h; dsimp only at h
          cases hc : checkClockCompat ctx.curClk te.clk sp with
          | error _ => rw [hc] at h; simp at h
          | ok _ =>
              rw [hc] at h; injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
              exact ⟨⟨rfl, rfl, checkClockCompat_compat hc, (inferExpr_sound env ctx e te he).1⟩, rfl, rfl, rfl⟩
  | shear sp tgt op rhs =>
      unfold elabDynStmt at h; simp only [Bind.bind, Except.bind] at h
      cases ht : checkShearTarget env ctx sp tgt with
      | error _ => rw [ht] at h; simp at h
      | ok tgtTy =>
          rw [ht] at h; dsimp only at h
          cases hop : shearOpValidForTy op tgtTy with
          | false => rw [hop] at h; simp [CheckM.fail] at h
          | true =>
              rw [hop] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
              cases hr : checkExpr env ctx tgtTy rhs with
              | error _ => rw [hr] at h; simp at h
              | ok trhs =>
                  rw [hr] at h; dsimp only at h
                  cases hc : checkClockCompat ctx.curClk trhs.clk sp with
                  | error _ => rw [hc] at h; simp at h
                  | ok _ =>
                      rw [hc] at h; dsimp only at h
                      cases hdep : typedExprMentionsTarget tgt trhs with
                      | true => rw [hdep] at h; simp [CheckM.fail] at h
                      | false =>
                          rw [hdep] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
                          injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
                          have ⟨sr, hty, _⟩ := checkExpr_sound env ctx tgtTy rhs trhs hr
                          exact ⟨⟨rfl, rfl, checkClockCompat_compat hc, hop, hty, hdep, sr⟩, rfl, rfl, rfl⟩
  | flux sp fn u v q =>
      unfold elabDynStmt at h
      cases hf : env.findField fn with
      | none => rw [hf] at h; simp [CheckM.fail] at h
      | some fi =>
          rw [hf] at h; dsimp only at h
          cases hnum : fi.ty.isNumeric with
          | false => rw [hnum] at h; simp [CheckM.fail] at h
          | true =>
              rw [hnum] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
              split at h
              · simp [CheckM.fail] at h
              · cases hbu : blanketWriteOk ctx.curScope fi.blanket u with
                | false => rw [hbu] at h; simp [CheckM.fail] at h
                | true =>
                    cases hbv : blanketWriteOk ctx.curScope fi.blanket v with
                    | false => rw [hbu, hbv] at h; simp [CheckM.fail] at h
                    | true =>
                        rw [hbu, hbv] at h; simp only [Bool.not_true, Bool.or_self, Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind] at h
                        cases hq : checkExpr env ctx fi.ty q with
                        | error _ => rw [hq] at h; simp at h
                        | ok tq =>
                            rw [hq] at h; dsimp only at h
                            cases hc : checkClockCompat ctx.curClk tq.clk sp with
                            | error _ => rw [hc] at h; simp at h
                            | ok _ =>
                                rw [hc] at h; injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
                                have ⟨sq, hqty, _⟩ := checkExpr_sound env ctx fi.ty q tq hq
                                exact ⟨⟨rfl, rfl, checkClockCompat_compat hc, hqty, sq, fi, hf, rfl, rfl, hnum, hbu, hbv⟩, rfl, rfl, rfl⟩
  | forEach sp v dom body =>
      unfold elabDynStmt at h
      cases hd : env.hasDom dom with
      | false => rw [hd] at h; simp [CheckM.fail] at h
      | true =>
          rw [hd] at h; simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind] at h
          cases hb : elabDynStmtList env (ctx.pushLocal v (.idx dom) .always false) body with
          | error _ => rw [hb] at h; simp at h
          | ok tbody =>
              rw [hb] at h; injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
              have hsb := elabDynStmtList_sound env (ctx.pushLocal v (.idx dom) .always false) body tbody hb
              exact ⟨⟨rfl, rfl, hd, hsb⟩, rfl, rfl, rfl⟩
  | forEdge sp u v edgeDom body =>
      unfold elabDynStmt at h
      cases hed : env.findEdgeDom edgeDom with
      | none => rw [hed] at h; simp [CheckM.fail] at h
      | some edi =>
          rw [hed] at h; dsimp only at h
          split at h
          · simp [CheckM.fail] at h
          · rename_i hrad
            simp only [Bind.bind, Except.bind] at h
            cases hb : elabDynStmtList env _ body with
            | error _ => rw [hb] at h; simp at h
            | ok tbody =>
                rw [hb] at h; injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
                have hsb := elabDynStmtList_sound env _ body tbody hb
                exact ⟨⟨rfl, rfl, by omega, ⟨edi, hed, rfl, rfl⟩, hsb⟩, rfl, rfl, rfl⟩
  | spawn sp p init =>
      unfold elabDynStmt at h
      cases hsc : ctx.curScope with
      | agent _ => rw [hsc] at h; simp [CheckM.fail] at h
      | world =>
          rw [hsc] at h; dsimp only at h
          cases hp : env.findPool p with
          | none => rw [hp] at h; simp [CheckM.fail] at h
          | some cap =>
              rw [hp] at h; simp only [Bind.bind, Except.bind] at h
              cases hi : inferExpr env ctx init with
              | error _ => rw [hi] at h; simp at h
              | ok ti =>
                  rw [hi] at h; dsimp only at h
                  cases hc : checkClockCompat ctx.curClk ti.clk sp with
                  | error _ => rw [hc] at h; simp at h
                  | ok _ =>
                      rw [hc] at h; injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
                      exact ⟨⟨rfl, rfl, rfl, checkClockCompat_compat hc, by simp [hp], (inferExpr_sound env ctx init ti hi).1⟩, rfl, hsc, rfl⟩
  | retire sp p idx =>
      unfold elabDynStmt at h
      cases hsc : ctx.curScope with
      | agent _ => rw [hsc] at h; simp [CheckM.fail] at h
      | world =>
          rw [hsc] at h; dsimp only at h
          cases hp : env.findPool p with
          | none => rw [hp] at h; simp [CheckM.fail] at h
          | some cap =>
              rw [hp] at h; dsimp only at h
              cases hl : ctx.findLocal idx with
              | none => rw [hl] at h; simp [CheckM.fail] at h
              | some li =>
                  rw [hl] at h; dsimp only at h; split at h
                  · simp [CheckM.fail] at h
                  · injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
                    exact ⟨⟨rfl, rfl, rfl, by simp [hp]⟩, rfl, hsc, rfl⟩
  | pushChan sp ch val =>
      unfold elabDynStmt at h
      cases hsc : ctx.curScope with
      | agent _ => rw [hsc] at h; simp [CheckM.fail] at h
      | world =>
          rw [hsc] at h; dsimp only at h
          cases hch : env.findChannel ch with
          | none => rw [hch] at h; simp [CheckM.fail] at h
          | some ci =>
              rw [hch] at h; dsimp only at h
              cases hdir : ci.dir with
              | input =>
                  rw [hdir] at h
                  have hne : (ChannelDir.input != ChannelDir.output) = true := by decide
                  rw [hne] at h; simp [CheckM.fail] at h
              | output =>
                  rw [hdir] at h
                  have hne : (ChannelDir.output != ChannelDir.output) = false := by decide
                  rw [hne] at h; simp only [Bool.false_eq_true, ↓reduceIte, Bind.bind, Except.bind] at h
                  cases hv : checkExpr env ctx ci.ty val with
                  | error _ => rw [hv] at h; simp at h
                  | ok tv =>
                      rw [hv] at h; dsimp only at h
                      cases hc : checkClockCompat ctx.curClk tv.clk sp with
                      | error _ => rw [hc] at h; simp at h
                      | ok _ =>
                          rw [hc] at h; injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
                          have ⟨sv, hvty, _⟩ := checkExpr_sound env ctx ci.ty val tv hv
                          exact ⟨⟨rfl, rfl, rfl, checkClockCompat_compat hc, sv, ci, hch, hdir, hvty⟩, rfl, hsc, rfl⟩
  | popChan sp b ch =>
      unfold elabDynStmt at h
      cases hsc : ctx.curScope with
      | agent _ => rw [hsc] at h; simp [CheckM.fail] at h
      | world =>
          rw [hsc] at h; dsimp only at h
          cases hch : env.findChannel ch with
          | none => rw [hch] at h; simp [CheckM.fail] at h
          | some ci =>
              rw [hch] at h; dsimp only at h
              cases hdir : ci.dir with
              | output =>
                  rw [hdir] at h
                  have hne : (ChannelDir.output != ChannelDir.input) = true := by decide
                  rw [hne] at h; simp [CheckM.fail] at h
              | input =>
                  rw [hdir] at h
                  have hne : (ChannelDir.input != ChannelDir.input) = false := by decide
                  rw [hne] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
                  injection h with hEq; injection hEq with h1 h2; subst h1; subst h2
                  exact ⟨⟨rfl, rfl, rfl, ci, hch, hdir, rfl⟩, rfl, hsc, rfl⟩
termination_by sizeOf s * 2

private theorem elabDynStmtList_sound (env : ElabEnv) (ctx : LocalCtx)
    (ss : List DynStmt) (tss : List TypedDynStmt)
    (h : elabDynStmtList env ctx ss = .ok tss) :
    StmtListSound env ctx.curClk ctx.curScope ctx.curLocality tss := by
  cases ss with
  | nil => unfold elabDynStmtList at h; injection h with hEq; subst hEq; trivial
  | cons s rest =>
      unfold elabDynStmtList at h; simp only [Bind.bind, Except.bind] at h
      cases hs : elabDynStmt env ctx s with
      | error _ => rw [hs] at h; simp at h
      | ok res =>
          rcases res with ⟨ts, ctx'⟩
          rw [hs] at h; dsimp only at h
          cases hr : elabDynStmtList env ctx' rest with
          | error _ => rw [hr] at h; simp at h
          | ok more =>
              rw [hr] at h; injection h with hEq; subst hEq
              have ⟨hs1, hcEq, hscEq, hlocEq⟩ := elabDynStmt_sound env ctx s ts ctx' hs
              have hsr := elabDynStmtList_sound env ctx' rest more hr
              rw [hcEq, hscEq, hlocEq] at hsr
              exact ⟨hs1, hsr⟩
termination_by sizeOf ss * 2 + 1
end

private theorem mapM_checkExpr_sound (env : ElabEnv) (ctx : LocalCtx) (ty : DeclTy)
    (es : List DeclExpr) (tes : List TypedExpr)
    (h : es.mapM (checkExpr env ctx ty) = .ok tes) :
    ∀ a ∈ tes, ExprSound env a ∧ a.ty = ty := by
  induction es generalizing tes with
  | nil =>
      simp only [List.mapM_nil, Pure.pure, Except.pure] at h
      injection h with hEq; subst hEq; intro _ hm; cases hm
  | cons e rest ih =>
      simp only [List.mapM_cons, Bind.bind, Except.bind] at h
      cases h1 : checkExpr env ctx ty e with
      | error _ => rw [h1] at h; simp at h
      | ok te =>
          rw [h1] at h; dsimp only at h
          cases h2 : rest.mapM (checkExpr env ctx ty) with
          | error _ => rw [h2] at h; simp at h
          | ok more =>
              rw [h2] at h; simp only [Pure.pure, Except.pure] at h
              injection h with hEq; subst hEq
              intro a hm
              rcases List.mem_cons.mp hm with rfl | hrest
              · have ⟨sa, hty, _⟩ := checkExpr_sound env ctx ty e a h1
                exact ⟨sa, hty⟩
              · exact ih more h2 a hrest

private theorem elabWorldItems_sound (env : ElabEnv) (its : List WorldItem)
    (acc acc' : ElabItemsAcc)
    (h1 : ∀ s ∈ acc.steps, ExprSound env s.body ∧ s.body.ty = s.retTy)
    (h2 : ∀ d ∈ acc.dynamics, StmtListSound env (.clk d.clk) d.scope d.locality d.body)
    (h3 : ∀ l ∈ acc.laws, ExprSound env l.expr ∧ l.expr.ty = .bool)
    (h4 : ∀ pr ∈ acc.probes, ExprSound env pr.expr)
    (h5 : ∀ t ∈ acc.tests, ∀ a ∈ t.assertions, ExprSound env a ∧ a.ty = .bool)
    (h : elabWorldItems env acc its = .ok acc') :
    (∀ s ∈ acc'.steps, ExprSound env s.body ∧ s.body.ty = s.retTy) ∧
    (∀ d ∈ acc'.dynamics, StmtListSound env (.clk d.clk) d.scope d.locality d.body) ∧
    (∀ l ∈ acc'.laws, ExprSound env l.expr ∧ l.expr.ty = .bool) ∧
    (∀ pr ∈ acc'.probes, ExprSound env pr.expr) ∧
    (∀ t ∈ acc'.tests, ∀ a ∈ t.assertions, ExprSound env a ∧ a.ty = .bool) := by
  induction its generalizing acc with
  | nil =>
      unfold elabWorldItems at h; injection h with hEq; subst hEq
      exact ⟨h1, h2, h3, h4, h5⟩
  | cons it rest ih =>
      unfold elabWorldItems at h; simp only [Bind.bind, Except.bind] at h
      cases it with
      | stepDecl d =>
          dsimp only at h
          cases hs : elabStepDecl env d with
          | error _ => rw [hs] at h; simp at h
          | ok ts =>
              rw [hs] at h; dsimp only at h
              have hts : ExprSound env ts.body ∧ ts.body.ty = ts.retTy := by
                unfold elabStepDecl at hs; simp only [Bind.bind, Except.bind] at hs
                cases hb : checkExpr env _ d.retTy d.body with
                | error _ => rw [hb] at hs; simp at hs
                | ok tb =>
                    rw [hb] at hs; injection hs with hEq; subst hEq
                    have ⟨sb, hty, _⟩ := checkExpr_sound env _ d.retTy d.body tb hb
                    exact ⟨sb, hty⟩
              refine ih { acc with steps := acc.steps ++ [ts] } ?_ h2 h3 h4 h5 h
              intro s hm; rcases List.mem_append.mp hm with ha | hb
              · exact h1 s ha
              · simp only [List.mem_singleton] at hb; subst hb; exact hts
      | dynamicsDecl d =>
          dsimp only at h
          cases hd : elabDynamicsDecl env d with
          | error _ => rw [hd] at h; simp at h
          | ok td =>
              rw [hd] at h; dsimp only at h
              have htd : StmtListSound env (.clk td.clk) td.scope td.locality td.body := by
                unfold elabDynamicsDecl at hd
                split at hd
                · simp [CheckM.fail] at hd
                · simp only [Bind.bind, Except.bind] at hd
                  cases hb : elabDynStmtList env _ d.body with
                  | error _ => rw [hb] at hd; simp at hd
                  | ok tbody =>
                      rw [hb] at hd; injection hd with hEq; subst hEq
                      exact elabDynStmtList_sound env _ d.body tbody hb
              refine ih { acc with dynamics := acc.dynamics ++ [td] } h1 ?_ h3 h4 h5 h
              intro x hm; rcases List.mem_append.mp hm with ha | hb
              · exact h2 x ha
              · simp only [List.mem_singleton] at hb; subst hb; exact htd
      | lawDecl d =>
          dsimp only at h
          cases hl : elabLawDecl env d with
          | error _ => rw [hl] at h; simp at h
          | ok tl =>
              rw [hl] at h; dsimp only at h
              have htl : ExprSound env tl.expr ∧ tl.expr.ty = .bool := by
                unfold elabLawDecl at hl; simp only [Bind.bind, Except.bind] at hl
                cases hc : d.clk with
                | none =>
                    rw [hc] at hl; dsimp only at hl
                    cases hb : checkExpr env _ .bool d.expr with
                    | error _ => rw [hb] at hl; simp at hl
                    | ok tb =>
                        rw [hb] at hl; injection hl with hEq; subst hEq
                        have ⟨sb, hty, _⟩ := checkExpr_sound env _ .bool d.expr tb hb
                        exact ⟨sb, hty⟩
                | some cnm =>
                    rw [hc] at hl; dsimp only at hl
                    split at hl
                    · cases hb : checkExpr env _ .bool d.expr with
                      | error _ => rw [hb] at hl; simp at hl
                      | ok tb =>
                          rw [hb] at hl; injection hl with hEq; subst hEq
                          have ⟨sb, hty, _⟩ := checkExpr_sound env _ .bool d.expr tb hb
                          exact ⟨sb, hty⟩
                    · simp [CheckM.fail] at hl
              refine ih { acc with laws := acc.laws ++ [tl] } h1 h2 ?_ h4 h5 h
              intro x hm; rcases List.mem_append.mp hm with ha | hb
              · exact h3 x ha
              · simp only [List.mem_singleton] at hb; subst hb; exact htl
      | probeDecl d =>
          dsimp only at h
          cases hpr : elabProbeDecl env d with
          | error _ => rw [hpr] at h; simp at h
          | ok tpr =>
              rw [hpr] at h; dsimp only at h
              have htpr : ExprSound env tpr.expr := by
                unfold elabProbeDecl at hpr; simp only [Bind.bind, Except.bind] at hpr
                cases hc : d.clk with
                | none =>
                    rw [hc] at hpr; dsimp only at hpr
                    cases hb : inferExpr env _ d.expr with
                    | error _ => rw [hb] at hpr; simp at hpr
                    | ok tb =>
                        rw [hb] at hpr; injection hpr with hEq; subst hEq
                        exact (inferExpr_sound env _ d.expr tb hb).1
                | some cnm =>
                    rw [hc] at hpr; dsimp only at hpr
                    split at hpr
                    · cases hb : inferExpr env _ d.expr with
                      | error _ => rw [hb] at hpr; simp at hpr
                      | ok tb =>
                          rw [hb] at hpr; injection hpr with hEq; subst hEq
                          exact (inferExpr_sound env _ d.expr tb hb).1
                    · simp [CheckM.fail] at hpr
              refine ih { acc with probes := acc.probes ++ [tpr] } h1 h2 h3 ?_ h5 h
              intro x hm; rcases List.mem_append.mp hm with ha | hb
              · exact h4 x ha
              · simp only [List.mem_singleton] at hb; subst hb; exact htpr
      | testDecl d =>
          dsimp only at h
          cases ht : elabTestDecl env d with
          | error _ => rw [ht] at h; simp at h
          | ok tt =>
              rw [ht] at h; dsimp only at h
              have htt : ∀ a ∈ tt.assertions, ExprSound env a ∧ a.ty = .bool := by
                unfold elabTestDecl at ht; simp only [Bind.bind, Except.bind] at ht
                cases hm : d.assertions.mapM (checkExpr env _ .bool) with
                | error _ => rw [hm] at ht; simp at ht
                | ok tas =>
                    rw [hm] at ht; injection ht with hEq; subst hEq
                    exact mapM_checkExpr_sound env _ .bool d.assertions tas hm
              refine ih { acc with tests := acc.tests ++ [tt] } h1 h2 h3 h4 ?_ h
              intro x hm; rcases List.mem_append.mp hm with ha | hb
              · exact h5 x ha
              · simp only [List.mem_singleton] at hb; subst hb; exact htt
      | _ => dsimp only at h; exact ih acc h1 h2 h3 h4 h5 h

/-- **Main Phase 34 Elaboration Soundness Theorem (`elabDeclProg_sound`):**
    Every `.Wrela 2.0` program accepted by `elabDeclProg` satisfies `TypedProgSound`:
    1. Every resolved `Topology` satisfies `SpaceKind.wf` (positive cardinality & power-of-two Morton),
    2. Every `step` body is well-typed with exact return type,
    3. Every `dynamics` statement satisfies type soundness, shear bijectivity, flux conservation,
       Markov-blanket read/write isolation, clock compatibility, and locality radius bounds,
    4. Every `law` expression is well-typed of type `bool`,
    5. Every `probe` expression is well-typed, and
    6. Every `test` assertion is well-typed of type `bool`. -/
theorem elabDeclProg_sound (p : DeclProg) (tp : TypedDeclProg)
    (h : elabDeclProg p = .ok tp) :
    TypedProgSound tp := by
  unfold elabDeclProg at h
  simp only [Bind.bind, Except.bind] at h
  cases hp1 : collectDeclsPass1 p.items with
  | error _ => rw [hp1] at h; simp at h
  | ok env1 =>
      rw [hp1] at h; dsimp only at h
      cases hp2 : collectDeclsPass2 env1 p.items with
      | error _ => rw [hp2] at h; simp at h
      | ok env =>
          rw [hp2] at h; dsimp only at h
          have htopWF : TopologiesWF env := by
            have h1 := collectDeclsPass1_wf p.items env1 hp1
            have h2 := collectDeclsPass2_preserves_topologies env1 p.items env hp2
            intro entry hm; rw [h2] at hm; exact h1 entry hm
          cases hres : elabWorldItems env {} p.items with
          | error _ => rw [hres] at h; simp at h
          | ok acc =>
              rw [hres] at h; dsimp only at h
              injection h with hEq; subst hEq
              have ⟨h1, h2, h3, h4, h5⟩ := elabWorldItems_sound env p.items {} acc
                (fun _ hm => by cases hm) (fun _ hm => by cases hm) (fun _ hm => by cases hm)
                (fun _ hm => by cases hm) (fun _ hm => by cases hm) hres
              exact ⟨htopWF, h1, h2, h3, h4, h5⟩

end WrelaLang
