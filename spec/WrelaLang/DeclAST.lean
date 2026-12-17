/-
  WrelaLang.DeclAST — Spanned Surface AST for `.Wrela 2.0` (Phase 34).

  Extends the `.Wrela 2.0` declarative AST with:
  - `WrelaCore.Span` on every token (`Spanned α`), expression, statement, shape, and item
  - Explicit saturating types (`sat8`, `sat16`, `sat32`, `sat64`) & ops (`+|`, `-|`, `*|`)
  - Explicit fixed-point types (`fix16`, `q15`, `q12`, `bam16`)
  - Typed in-bounds index values (`idx<Dom>`) and product indexing (`base[a, j]`)
  - Unified spatial & product index kinds (`fin`, `morton3d`, `grid3d`, `prod`, `neighbors`)
  - Bounded open-addressed `htable` declarations (`htable H[cap: N, probe: P] : K -> V`)
  - Compile-time Markov-blanket annotations (`@sensorium`, `@mind`, `@actuator`, `blanket(a)`)
  - Parametric `module Name<params> { ... }`, `import "path" as Alias;`, and `use Alias<args>;`

  Strict 3-axiom TCB hygiene: zero `sorry`, `admit`, `axiom`, `native_decide`,
  `Float`, `unsafe`, `partial`, `opaque`, `extern`.
-/
import WrelaCore
import WrelaLang.Topology

namespace WrelaLang

open WrelaCore

/-- A value annotated with its exact source byte span `[byteStart, byteEnd)`. -/
structure Spanned (α : Type) where
  val : α
  span : Span
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Declarative surface types (pure integer, fixed-point, saturating, vector, HV, index). -/
inductive DeclTy where
  | i8
  | i16
  | i32
  | i64
  | u8
  | u16
  | u32
  | u64
  | sat8
  | sat16
  | sat32
  | sat64
  | fix16
  | q15
  | q12
  | bam16
  | bool
  | hv4k
  | vec3 (elem : DeclTy)
  | fiber8 (elem : DeclTy)
  | leech24
  | htable8
  | idx (dom : String)
  | named (name : String)
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Arithmetic semantic category of a scalar `DeclTy` (reuses `WrelaCore.ArithMode`). -/
def DeclTy.arithMode : DeclTy → ArithMode
  | .i8 | .u8 => .wrap 8
  | .i16 | .u16 | .bam16 => .wrap 16
  | .i32 | .u32 => .wrap 32
  | .i64 | .u64 => .wrap 64
  | .sat8 => .sat 8 true
  | .sat16 => .sat 16 true
  | .sat32 => .sat 32 true
  | .sat64 => .sat 64 true
  | .fix16 => .fix 16 8
  | .q15 => .fix 16 15
  | .q12 => .fix 16 12
  | _ => .wrap 32

/-- True iff `ty` is a wrapping signed/unsigned integer scalar. -/
def DeclTy.isWrapInt : DeclTy → Bool
  | .i8 | .i16 | .i32 | .i64 | .u8 | .u16 | .u32 | .u64 | .bam16 => true
  | _ => false

/-- True iff `ty` is an explicit saturating integer scalar. -/
def DeclTy.isSatInt : DeclTy → Bool
  | .sat8 | .sat16 | .sat32 | .sat64 => true
  | _ => false

/-- True iff `ty` is a fixed-point scalar (`fix16`, `q15`, `q12`). -/
def DeclTy.isFixedPoint : DeclTy → Bool
  | .fix16 | .q15 | .q12 => true
  | _ => false

/-- True iff `ty` is any scalar numeric type (wrapping, saturating, or fixed-point). -/
def DeclTy.isNumeric : DeclTy → Bool
  | .i8 | .i16 | .i32 | .i64 | .u8 | .u16 | .u32 | .u64
  | .sat8 | .sat16 | .sat32 | .sat64
  | .fix16 | .q15 | .q12 | .bam16 => true
  | _ => false

/-- True iff `ty` supports integer/bitwise operations (`&`, `|`, `^`, `<<`, `>>`, `^=`). -/
def DeclTy.isBitwiseInt : DeclTy → Bool
  | .i8 | .i16 | .i32 | .i64 | .u8 | .u16 | .u32 | .u64
  | .sat8 | .sat16 | .sat32 | .sat64 | .fix16 | .q15 | .q12 | .bam16 => true
  | _ => false

/-- Binary operators spanning Pratt precedence levels 1 through 9. -/
inductive DeclBinOp where
  | or      -- level 1: `||`
  | and     -- level 2: `&&`
  | eq      -- level 3: `==` (non-assoc)
  | ne      -- level 3: `!=` (non-assoc)
  | lt      -- level 3: `<`  (non-assoc)
  | le      -- level 3: `<=` (non-assoc)
  | gt      -- level 3: `>`  (non-assoc)
  | ge      -- level 3: `>=` (non-assoc)
  | bitOr   -- level 4: `|`
  | bitXor  -- level 5: `^`
  | bitAnd  -- level 6: `&`
  | diff    -- level 6: `\`
  | shl     -- level 7: `<<`
  | shr     -- level 7: `>>`
  | add     -- level 8: `+`
  | sub     -- level 8: `-`
  | addSat  -- level 8: `+|` (explicit saturating add)
  | subSat  -- level 8: `-|` (explicit saturating sub)
  | mul     -- level 9: `*`
  | mulSat  -- level 9: `*|` (explicit saturating mul)
  | div     -- level 9: `/`
  | mod     -- level 9: `%`
  | at      -- level 9: `@`
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Pratt binding power (1..9) for each binary operator. -/
def DeclBinOp.prec : DeclBinOp → Nat
  | .or => 1
  | .and => 2
  | .eq | .ne | .lt | .le | .gt | .ge => 3
  | .bitOr => 4
  | .bitXor => 5
  | .bitAnd | .diff => 6
  | .shl | .shr => 7
  | .add | .sub | .addSat | .subSat => 8
  | .mul | .mulSat | .div | .mod | .at => 9

/-- Comparisons at precedence 3 are strictly non-associative. -/
def DeclBinOp.isNonAssoc : DeclBinOp → Bool
  | .eq | .ne | .lt | .le | .gt | .ge => true
  | _ => false

/-- Prefix unary operators at Pratt precedence level 10. -/
inductive DeclUnOp where
  | not     -- `!`
  | bitNot  -- `~`
  | neg     -- `-`
  | prev    -- `prev` (Lustre previous tick value)
  | hold    -- `hold` (Lustre clock hold / upsample)
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Prefix unary operators have binding power 10. -/
def declPrefixPrec : Nat := 10

/-- SOAC reduction / scan / scatter operators (`sub` kept in AST so elaborator rejects it). -/
inductive SoacOp where
  | add
  | xor
  | bitAnd
  | bitOr
  | min
  | max
  | sub
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Pattern in a `match` arm. -/
inductive DeclPat where
  | lit (n : Nat)
  | boolLit (b : Bool)
  | wild
  | variant (name : String) (bind : Option String)
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Spanned pure declarative expression (`span` carried on every node). -/
inductive DeclExpr where
  | lit (span : Span) (n : Nat)
  | boolLit (span : Span) (b : Bool)
  | strLit (span : Span) (s : String)
  | var (span : Span) (name : String)
  | vec3Lit (span : Span) (x y z : DeclExpr)
  | binop (span : Span) (op : DeclBinOp) (lhs rhs : DeclExpr)
  | unop (span : Span) (op : DeclUnOp) (arg : DeclExpr)
  | call (span : Span) (fn : String) (args : List DeclExpr)
  | indexGet (span : Span) (base : String) (idx : DeclExpr)
  | indexGet2 (span : Span) (base : String) (idx1 idx2 : DeclExpr)
  | entityField (span : Span) (base : String) (idx : DeclExpr) (fld : String)
  | entityField2 (span : Span) (base : String) (idx1 idx2 : DeclExpr) (fld : String)
  | fieldGet (span : Span) (base : DeclExpr) (fld : String)
  | sliceAll (span : Span) (base : String) (fld : String)
  | letE (span : Span) (name : String) (val body : DeclExpr)
  | ifE (span : Span) (cond thn els : DeclExpr)
  | matchE (span : Span) (scrut : DeclExpr) (arms : List (DeclPat × DeclExpr))
  | repeatE (span : Span) (maxIter : Nat) (accName : String) (init body : DeclExpr)
  | foldE (span : Span) (idxVar idxSet accName : String) (init body : DeclExpr)
  | forExpr (span : Span) (idxVar idxSet : String) (body : DeclExpr)
  | soacMap (span : Span) (idxVar idxSet : String) (body : DeclExpr)
  | soacReduce (span : Span) (op : SoacOp) (init src : DeclExpr)
  | soacScan (span : Span) (op : SoacOp) (init src : DeclExpr)
  | soacScatter (span : Span) (op : SoacOp) (dst : String) (idxVal src : DeclExpr)
  deriving Repr, BEq

/-- Extract the exact source byte span from any `DeclExpr`. -/
def DeclExpr.span : DeclExpr → Span
  | .lit s _ | .boolLit s _ | .strLit s _ | .var s _
  | .vec3Lit s _ _ _ | .binop s _ _ _ | .unop s _ _ | .call s _ _
  | .indexGet s _ _ | .indexGet2 s _ _ _
  | .entityField s _ _ _ | .entityField2 s _ _ _ _
  | .fieldGet s _ _ | .sliceAll s _ _
  | .letE s _ _ _ | .ifE s _ _ _ | .matchE s _ _
  | .repeatE s _ _ _ _ | .foldE s _ _ _ _ _ | .forExpr s _ _ _
  | .soacMap s _ _ _ | .soacReduce s _ _ _ | .soacScan s _ _ _
  | .soacScatter s _ _ _ _ => s

/-- Spanned pure 3D signed-distance algebra. -/
inductive ShapeExpr where
  | boxS (span : Span) (w h d : Nat)
  | sphereS (span : Span) (r : Nat)
  | varS (span : Span) (name : String)
  | unionS (span : Span) (a b : ShapeExpr)
  | interS (span : Span) (a b : ShapeExpr)
  | diffS (span : Span) (a b : ShapeExpr)
  | moveS (span : Span) (s : ShapeExpr) (dx dy dz : Int)
  | rotorS (span : Span) (s : ShapeExpr) (rx ry rz rw : Int)
  | repS (span : Span) (s : ShapeExpr) (rx ry rz : Nat)
  deriving Repr, DecidableEq, BEq

def ShapeExpr.span : ShapeExpr → Span
  | .boxS s _ _ _ | .sphereS s _ | .varS s _
  | .unionS s _ _ | .interS s _ _ | .diffS s _ _
  | .moveS s _ _ _ _ | .rotorS s _ _ _ _ _ | .repS s _ _ _ _ => s

/-- Markov-blanket ownership classification for state declarations.
    `.implicit` means no explicit `@world`/`@sensorium`/`@mind`/`@actuator` tag was written
    in source (allowing name-based defaults in `DeclElab`), whereas `.world` is an explicit `@world`. -/
inductive BlanketKind where
  | implicit
  | world
  | sensorium
  | mind
  | actuator
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Algebraic type definition body (`enum` or `record`). -/
inductive TypeBody where
  | enumT (variants : List (String × Option DeclTy))
  | recordT (fields : List (String × DeclTy))
  deriving Repr, DecidableEq, BEq

structure TypeDecl where
  name : String
  body : TypeBody
  span : Span := Span.empty
  deriving Repr, DecidableEq, BEq

/-- Typed index set domain (Dex + unified spatial/product topology). -/
inductive IndexKind where
  | fin (n : Nat)
  | morton2d (side : Nat)
  | grid2d (nx ny : Nat)
  | morton3d (side : Nat)
  | grid3d (nx ny nz : Nat)
  | prod (lhs rhs : String)
  | neighbors (base : String) (radius : Nat) (boundary : BoundaryMode := .clamp)
  deriving Repr, DecidableEq, BEq

structure IndexDecl where
  name : String
  kind : IndexKind
  span : Span := Span.empty
  deriving Repr, DecidableEq, BEq

structure PoolDecl where
  name : String
  maxCap : Nat
  span : Span := Span.empty
  deriving Repr, DecidableEq, BEq

/-- Static synchronous clock rate (Lustre model). -/
inductive ClockRate where
  | rate1x
  | rate4x
  | rate16x
  | rate64x
  | whenClock (condVar : String)
  | delayClock (ticks : Nat)
  deriving Repr, DecidableEq, BEq

structure ClockDecl where
  name : String
  rate : ClockRate
  span : Span := Span.empty
  deriving Repr, DecidableEq, BEq

structure FieldDecl where
  name : String
  indexSet : String
  ty : DeclTy
  initVal : Nat
  /-- `at(i, value)` writes just lane i in the zero-initialized column. -/
  initAt : Option Nat := none
  /-- Dense word initializer as an exact sequence of hexadecimal bytes in ABI order. -/
  initHex : Option String := none
  clk : Option String := none
  blanket : BlanketKind := .implicit
  span : Span := Span.empty
  deriving Repr, DecidableEq, BEq

inductive ChannelDir where
  | input
  | output
  deriving Repr, DecidableEq, BEq

structure ChannelDecl where
  name : String
  cap : Nat
  ty : DeclTy
  dir : ChannelDir
  span : Span := Span.empty
  deriving Repr, DecidableEq, BEq

structure EntityDecl where
  name : String
  indexSet : String
  fields : List (String × DeclTy)
  clk : Option String := none
  blanket : BlanketKind := .implicit
  span : Span := Span.empty
  deriving Repr, DecidableEq, BEq

/-- Bounded open-addressed SoA hash table (`htable H[cap: N, probe: P] : K -> V;`). -/
structure HTableDecl where
  name : String
  cap : Nat
  probe : Nat
  keyTy : DeclTy
  valTy : DeclTy
  clk : Option String := none
  blanket : BlanketKind := .implicit
  span : Span := Span.empty
  deriving Repr, DecidableEq, BEq

structure ShapeDecl where
  name : String
  paramName : String
  paramTy : DeclTy
  retTy : DeclTy
  lets : List (String × ShapeExpr)
  body : ShapeExpr
  evalArg : String
  span : Span := Span.empty
  deriving Repr, DecidableEq, BEq

/-- Online integer plasticity rule inside a `cortex` block. -/
inductive PlasticityRule where
  | hebbian (rate : Nat) (clk : String)
  | homeostasis (targetBps : Nat) (clk : String)
  | neurogenesis (triggerVar : String) (threshold : Nat) (clk : String)
  | bundleHv (target : String) (clk : String)
  | consolidate (target : String) (clk : String)
  deriving Repr, DecidableEq, BEq

/-- Declarative entry inside a `cortex` bank. -/
inductive CortexEntry where
  | hotState (bytes : Nat)
  | weights (kind : String) (param : Nat) (clk : String)
  | dendrites (kind : String) (clk : String)
  | transform (kind : String)
  | memory (kind : String) (bits : Nat) (clk : String)
  | coldBank (slabBytes : Nat) (lruBytes : Nat) (delay : Nat) (clk : String)
  | formulaSlab (basis : String) (metaKind : String) (lruBytes : Nat) (delay : Nat) (clk : String)
  | plasticity (rules : List PlasticityRule)
  deriving Repr, DecidableEq, BEq

structure CortexDecl where
  name : String
  minActive : Nat
  maxActive : Nat
  entries : List CortexEntry
  span : Span := Span.empty
  deriving Repr, DecidableEq, BEq

structure StepDecl where
  name : String
  snapshot : Bool := false
  params : List (String × DeclTy)
  retTy : DeclTy
  body : DeclExpr
  span : Span := Span.empty
  deriving Repr, BEq

inductive RewindMode where
  | none
  | landauer
  deriving Repr, DecidableEq, BEq

inductive ShearTarget where
  | varT (name : String)
  | fieldT (fieldName : String) (idxVar : String)
  | field2T (fieldName : String) (idxVar1 idxVar2 : String)
  | entityT (entName : String) (idxVar : String) (fld : String)
  | entity2T (entName : String) (idxVar1 idxVar2 : String) (fld : String)
  deriving Repr, DecidableEq, BEq

inductive ShearOp where
  | addEq
  | xorEq
  deriving Repr, DecidableEq, BEq

/-- Spanned dynamics statement. -/
inductive DynStmt where
  | letS (span : Span) (name : String) (val : DeclExpr)
  | store (span : Span) (fieldName idxVar : String) (rhs : DeclExpr)
  | shear (span : Span) (target : ShearTarget) (op : ShearOp) (rhs : DeclExpr)
  | flux (span : Span) (fieldName : String) (uVar vVar : String) (amount : DeclExpr)
  | forEach (span : Span) (idxVar domain : String) (body : List DynStmt)
  | forEdge (span : Span) (uVar vVar domain : String) (body : List DynStmt)
  | spawn (span : Span) (poolName : String) (init : DeclExpr)
  | retire (span : Span) (poolName : String) (idxVar : String)
  | pushChan (span : Span) (chanName : String) (val : DeclExpr)
  | popChan (span : Span) (bindName chanName : String)
  deriving Repr, BEq

def DynStmt.span : DynStmt → Span
  | .letS s _ _ | .store s _ _ _ | .shear s _ _ _ | .flux s _ _ _ _
  | .forEach s _ _ _ | .forEdge s _ _ _ _
  | .spawn s _ _ | .retire s _ _ | .pushChan s _ _ | .popChan s _ _ => s

structure DynamicsDecl where
  name : String
  clk : String
  locality : Nat
  rewind : RewindMode
  blanket : Option String := none
  body : List DynStmt
  span : Span := Span.empty
  deriving Repr, BEq

structure LawDecl where
  name : String
  clk : Option String
  expr : DeclExpr
  span : Span := Span.empty
  deriving Repr, BEq

structure ProbeDecl where
  name : String
  clk : Option String
  expr : DeclExpr
  span : Span := Span.empty
  deriving Repr, BEq

structure TunePass where
  name : String
  arg : Option Nat
  deriving Repr, DecidableEq, BEq

structure TuneEntry where
  target : String
  passes : List TunePass
  deriving Repr, DecidableEq, BEq

structure TuneDecl where
  name : String
  entries : List TuneEntry
  span : Span := Span.empty
  deriving Repr, DecidableEq, BEq

/-- Option B non-vitalist browser SeedBundle + IVC execution-receipt declaration (`bundle`). -/
structure BundleDecl where
  name : String
  budgetBytes : Nat
  growSecs : Nat
  growClock : String
  primerPath : String
  lineageEvery : Nat
  seedUrlFormat : String
  span : Span := Span.empty
  deriving Repr, DecidableEq, BEq

structure TestDecl where
  name : String
  seeds : Nat
  ticks : Nat
  assertions : List DeclExpr
  span : Span := Span.empty
  deriving Repr, BEq

/-! ## Parametric Modules and Imports -/

inductive ModuleParamKind where
  | typeParam
  | indexParam
  | constParam
  deriving Repr, DecidableEq, BEq

structure ModuleParam where
  kind : ModuleParamKind
  name : String
  span : Span := Span.empty
  defaultNat : Option Nat := none
  deriving Repr, DecidableEq, BEq

inductive ModuleArg where
  | tyArg (ty : DeclTy)
  | identArg (name : String)
  | natArg (n : Nat)
  deriving Repr, DecidableEq, BEq

structure ImportDecl where
  path : String
  alias : String
  args : List ModuleArg := []
  span : Span := Span.empty
  deriving Repr, DecidableEq, BEq

/-- Top-level declaration inside a `world Name { ... }` or `module Name<...> { ... }`. -/
inductive WorldItem where
  | importDecl (d : ImportDecl)
  | typeDecl (d : TypeDecl)
  | indexDecl (d : IndexDecl)
  | poolDecl (d : PoolDecl)
  | clockDecl (d : ClockDecl)
  | fieldDecl (d : FieldDecl)
  | channelDecl (d : ChannelDecl)
  | entityDecl (d : EntityDecl)
  | htableDecl (d : HTableDecl)
  | shapeDecl (d : ShapeDecl)
  | cortexDecl (d : CortexDecl)
  | stepDecl (d : StepDecl)
  | dynamicsDecl (d : DynamicsDecl)
  | lawDecl (d : LawDecl)
  | probeDecl (d : ProbeDecl)
  | tuneDecl (d : TuneDecl)
  | bundleDecl (d : BundleDecl)
  | testDecl (d : TestDecl)
  deriving Repr, BEq

def WorldItem.span : WorldItem → Span
  | .importDecl d => d.span
  | .typeDecl d => d.span
  | .indexDecl d => d.span
  | .poolDecl d => d.span
  | .clockDecl d => d.span
  | .fieldDecl d => d.span
  | .channelDecl d => d.span
  | .entityDecl d => d.span
  | .htableDecl d => d.span
  | .shapeDecl d => d.span
  | .cortexDecl d => d.span
  | .stepDecl d => d.span
  | .dynamicsDecl d => d.span
  | .lawDecl d => d.span
  | .probeDecl d => d.span
  | .tuneDecl d => d.span
  | .bundleDecl d => d.span
  | .testDecl d => d.span

/-- Complete `.Wrela 2.0` declarative world program. -/
structure DeclProg where
  name : String
  items : List WorldItem
  span : Span := Span.empty
  deriving Repr, BEq

/-- Reusable parametric `.Wrela 2.0` module (`module Name<params> { ... }`). -/
structure ModuleDecl where
  name : String
  params : List ModuleParam := []
  items : List WorldItem
  span : Span := Span.empty
  deriving Repr, BEq

/-- A parsed `.Wrela 2.0` source file (top-level imports, modules, and optional world). -/
structure SourceUnit where
  path : String := ""
  imports : List ImportDecl := []
  modules : List ModuleDecl := []
  world : Option DeclProg := none
  deriving Repr, BEq

/-! ## Span Erasure (Structural Equality Modulo Source Offsets) -/

def ShapeExpr.eraseSpans : ShapeExpr → ShapeExpr
  | .boxS _ w h d => .boxS Span.empty w h d
  | .sphereS _ r => .sphereS Span.empty r
  | .varS _ nm => .varS Span.empty nm
  | .unionS _ a b => .unionS Span.empty a.eraseSpans b.eraseSpans
  | .interS _ a b => .interS Span.empty a.eraseSpans b.eraseSpans
  | .diffS _ a b => .diffS Span.empty a.eraseSpans b.eraseSpans
  | .moveS _ s dx dy dz => .moveS Span.empty s.eraseSpans dx dy dz
  | .rotorS _ s rx ry rz rw => .rotorS Span.empty s.eraseSpans rx ry rz rw
  | .repS _ s rx ry rz => .repS Span.empty s.eraseSpans rx ry rz

mutual
def DeclExpr.eraseSpans : DeclExpr → DeclExpr
  | .lit _ n => .lit Span.empty n
  | .boolLit _ b => .boolLit Span.empty b
  | .strLit _ s => .strLit Span.empty s
  | .var _ x => .var Span.empty x
  | .vec3Lit _ x y z => .vec3Lit Span.empty x.eraseSpans y.eraseSpans z.eraseSpans
  | .binop _ op a b => .binop Span.empty op a.eraseSpans b.eraseSpans
  | .unop _ op a => .unop Span.empty op a.eraseSpans
  | .call _ fn args => .call Span.empty fn (eraseExprList args)
  | .indexGet _ b i => .indexGet Span.empty b i.eraseSpans
  | .indexGet2 _ b i j => .indexGet2 Span.empty b i.eraseSpans j.eraseSpans
  | .entityField _ b i f => .entityField Span.empty b i.eraseSpans f
  | .entityField2 _ b i j f => .entityField2 Span.empty b i.eraseSpans j.eraseSpans f
  | .fieldGet _ b f => .fieldGet Span.empty b.eraseSpans f
  | .sliceAll _ b f => .sliceAll Span.empty b f
  | .letE _ x v b => .letE Span.empty x v.eraseSpans b.eraseSpans
  | .ifE _ c t e => .ifE Span.empty c.eraseSpans t.eraseSpans e.eraseSpans
  | .matchE _ s arms => .matchE Span.empty s.eraseSpans (eraseArmList arms)
  | .repeatE _ k acc i b => .repeatE Span.empty k acc i.eraseSpans b.eraseSpans
  | .foldE _ v d acc i b => .foldE Span.empty v d acc i.eraseSpans b.eraseSpans
  | .forExpr _ v d b => .forExpr Span.empty v d b.eraseSpans
  | .soacMap _ v d b => .soacMap Span.empty v d b.eraseSpans
  | .soacReduce _ op i s => .soacReduce Span.empty op i.eraseSpans s.eraseSpans
  | .soacScan _ op i s => .soacScan Span.empty op i.eraseSpans s.eraseSpans
  | .soacScatter _ op dst i s => .soacScatter Span.empty op dst i.eraseSpans s.eraseSpans

def eraseExprList : List DeclExpr → List DeclExpr
  | [] => []
  | e :: es => e.eraseSpans :: eraseExprList es

def eraseArmList : List (DeclPat × DeclExpr) → List (DeclPat × DeclExpr)
  | [] => []
  | (p, e) :: rest => (p, e.eraseSpans) :: eraseArmList rest
end

mutual
def DynStmt.eraseSpans : DynStmt → DynStmt
  | .letS _ x v => .letS Span.empty x v.eraseSpans
  | .store _ f i r => .store Span.empty f i r.eraseSpans
  | .shear _ t op r => .shear Span.empty t op r.eraseSpans
  | .flux _ f u v q => .flux Span.empty f u v q.eraseSpans
  | .forEach _ v d b => .forEach Span.empty v d (eraseStmtList b)
  | .forEdge _ u v d b => .forEdge Span.empty u v d (eraseStmtList b)
  | .spawn _ p i => .spawn Span.empty p i.eraseSpans
  | .retire _ p i => .retire Span.empty p i
  | .pushChan _ ch v => .pushChan Span.empty ch v.eraseSpans
  | .popChan _ b ch => .popChan Span.empty b ch

def eraseStmtList : List DynStmt → List DynStmt
  | [] => []
  | s :: ss => s.eraseSpans :: eraseStmtList ss
end

def WorldItem.eraseSpans : WorldItem → WorldItem
  | .importDecl d => .importDecl { d with span := Span.empty }
  | .typeDecl d => .typeDecl { d with span := Span.empty }
  | .indexDecl d => .indexDecl { d with span := Span.empty }
  | .poolDecl d => .poolDecl { d with span := Span.empty }
  | .clockDecl d => .clockDecl { d with span := Span.empty }
  | .fieldDecl d => .fieldDecl { d with span := Span.empty }
  | .channelDecl d => .channelDecl { d with span := Span.empty }
  | .entityDecl d => .entityDecl { d with span := Span.empty }
  | .htableDecl d => .htableDecl { d with span := Span.empty }
  | .shapeDecl d => .shapeDecl { d with
      lets := d.lets.map (fun (k, s) => (k, s.eraseSpans)),
      body := d.body.eraseSpans,
      span := Span.empty }
  | .cortexDecl d => .cortexDecl { d with span := Span.empty }
  | .stepDecl d => .stepDecl { d with body := d.body.eraseSpans, span := Span.empty }
  | .dynamicsDecl d => .dynamicsDecl { d with body := eraseStmtList d.body, span := Span.empty }
  | .lawDecl d => .lawDecl { d with expr := d.expr.eraseSpans, span := Span.empty }
  | .probeDecl d => .probeDecl { d with expr := d.expr.eraseSpans, span := Span.empty }
  | .tuneDecl d => .tuneDecl { d with span := Span.empty }
  | .bundleDecl d => .bundleDecl { d with span := Span.empty }
  | .testDecl d => .testDecl { d with assertions := eraseExprList d.assertions, span := Span.empty }

def DeclProg.eraseSpans (p : DeclProg) : DeclProg :=
  { name := p.name, items := p.items.map WorldItem.eraseSpans, span := Span.empty }

end WrelaLang
