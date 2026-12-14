/-
  WrelaSpec.DeclAST — Formal AST for the `.Wrela 2.0` declarative surface language (Phase 22).

  Covers all 16 declarative world items (`type`, `index`, `pool`, `clock`, `field`,
  `channel`, `entity`, `shape`, `cortex`, `step`, `dynamics`, `law`, `probe`,
  `tune`, `bundle`, `test`), 10-level Pratt expression operators, Futhark SOACs,
  pure 3D SDF `ShapeExpr`, online `PlasticityRule`, and Option B non-vitalist
  `BundleDecl` (`bundle` / `lineage_proof`).
-/
namespace WrelaSpec

/-- Declarative surface types (no raw pointers, no floats). -/
inductive DeclTy where
  | i8
  | i16
  | i32
  | i64
  | u8
  | u16
  | u32
  | u64
  | fix16
  | bool
  | hv4k
  | vec3 (elem : DeclTy)
  | named (name : String)
  deriving Repr, DecidableEq, BEq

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
  | mul     -- level 9: `*`
  | div     -- level 9: `/`
  | mod     -- level 9: `%`
  | at      -- level 9: `@`
  deriving Repr, DecidableEq, BEq

/-- Prefix unary operators at Pratt precedence level 10. -/
inductive DeclUnOp where
  | not     -- `!`
  | bitNot  -- `~`
  | neg     -- `-`
  | prev    -- `prev` (Lustre previous tick value)
  | hold    -- `hold` (Lustre clock hold / upsample)
  deriving Repr, DecidableEq, BEq

/-- SOAC reduction / scan / scatter operators (`sub` included in AST so Phase 23 can reject it). -/
inductive SoacOp where
  | add
  | xor
  | bitAnd
  | bitOr
  | min
  | max
  | sub
  deriving Repr, DecidableEq, BEq

/-- Pattern in a `match` arm. -/
inductive DeclPat where
  | lit (n : Nat)
  | boolLit (b : Bool)
  | wild
  | variant (name : String) (bind : Option String)
  deriving Repr, DecidableEq, BEq

/-- Pure declarative expression (used in `step`, `law`, `probe`, `dynamics`, `test`). -/
inductive DeclExpr where
  | lit (n : Nat)
  | boolLit (b : Bool)
  | strLit (s : String)
  | var (name : String)
  | vec3Lit (x y z : DeclExpr)
  | binop (op : DeclBinOp) (lhs rhs : DeclExpr)
  | unop (op : DeclUnOp) (arg : DeclExpr)
  | call (fn : String) (args : List DeclExpr)
  | indexGet (base : String) (idx : DeclExpr)
  | entityField (base : String) (idx : DeclExpr) (fld : String)
  | fieldGet (base : DeclExpr) (fld : String)
  | sliceAll (base : String) (fld : String)
  | letE (name : String) (val body : DeclExpr)
  | ifE (cond thn els : DeclExpr)
  | matchE (scrut : DeclExpr) (arms : List (DeclPat × DeclExpr))
  | repeatE (maxIter : Nat) (accName : String) (init body : DeclExpr)
  | foldE (idxVar idxSet accName : String) (init body : DeclExpr)
  | forExpr (idxVar idxSet : String) (body : DeclExpr)
  | soacMap (idxVar idxSet : String) (body : DeclExpr)
  | soacReduce (op : SoacOp) (init src : DeclExpr)
  | soacScan (op : SoacOp) (init src : DeclExpr)
  | soacScatter (op : SoacOp) (dst : String) (idxVal src : DeclExpr)
  deriving Repr, BEq

/-- Pure 3D signed-distance algebra (auto Tropical Farkas + SOS + Pga16). -/
inductive ShapeExpr where
  | boxS (w h d : Nat)
  | sphereS (r : Nat)
  | varS (name : String)
  | unionS (a b : ShapeExpr)
  | interS (a b : ShapeExpr)
  | diffS (a b : ShapeExpr)
  | moveS (s : ShapeExpr) (dx dy dz : Int)
  | repS (s : ShapeExpr) (rx ry rz : Nat)
  deriving Repr, DecidableEq, BEq

/-- Algebraic type definition body (`enum` or `record`). -/
inductive TypeBody where
  | enumT (variants : List (String × Option DeclTy))
  | recordT (fields : List (String × DeclTy))
  deriving Repr, DecidableEq, BEq

structure TypeDecl where
  name : String
  body : TypeBody
  deriving Repr, DecidableEq, BEq

/-- Typed index set domain (Dex model). -/
inductive IndexKind where
  | fin (n : Nat)
  | morton3d (n : Nat)
  | neighbors (base : String) (radius : Nat)
  deriving Repr, DecidableEq, BEq

structure IndexDecl where
  name : String
  kind : IndexKind
  deriving Repr, DecidableEq, BEq

structure PoolDecl where
  name : String
  maxCap : Nat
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
  deriving Repr, DecidableEq, BEq

structure FieldDecl where
  name : String
  indexSet : String
  ty : DeclTy
  initVal : Nat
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
  deriving Repr, DecidableEq, BEq

structure EntityDecl where
  name : String
  indexSet : String
  fields : List (String × DeclTy)
  deriving Repr, DecidableEq, BEq

structure ShapeDecl where
  name : String
  paramName : String
  paramTy : DeclTy
  retTy : DeclTy
  lets : List (String × ShapeExpr)
  body : ShapeExpr
  evalArg : String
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
  deriving Repr, DecidableEq, BEq

structure StepDecl where
  name : String
  params : List (String × DeclTy)
  retTy : DeclTy
  body : DeclExpr
  deriving Repr, BEq

inductive RewindMode where
  | none
  | landauer
  deriving Repr, DecidableEq, BEq

inductive ShearTarget where
  | varT (name : String)
  | fieldT (fieldName : String) (idxVar : String)
  | entityT (entName : String) (idxVar : String) (fld : String)
  deriving Repr, DecidableEq, BEq

inductive ShearOp where
  | addEq
  | xorEq
  deriving Repr, DecidableEq, BEq

/-- Dynamics statement (reversibility, conservation, active pools, typed channels). -/
inductive DynStmt where
  | letS (name : String) (val : DeclExpr)
  | shear (target : ShearTarget) (op : ShearOp) (rhs : DeclExpr)
  | flux (fieldName : String) (uVar vVar : String) (amount : DeclExpr)
  | forEach (idxVar domain : String) (body : List DynStmt)
  | forEdge (uVar vVar domain : String) (body : List DynStmt)
  | spawn (poolName : String) (init : DeclExpr)
  | retire (poolName : String) (idxVar : String)
  | pushChan (chanName : String) (val : DeclExpr)
  | popChan (bindName chanName : String)
  deriving Repr, BEq

structure DynamicsDecl where
  name : String
  clk : String
  locality : Nat
  rewind : RewindMode
  body : List DynStmt
  deriving Repr, BEq

structure LawDecl where
  name : String
  clk : Option String
  expr : DeclExpr
  deriving Repr, BEq

structure ProbeDecl where
  name : String
  clk : Option String
  expr : DeclExpr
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
  deriving Repr, DecidableEq, BEq

structure TestDecl where
  name : String
  seeds : Nat
  ticks : Nat
  assertions : List DeclExpr
  deriving Repr, BEq

/-- Top-level declaration inside a `world Name { ... }` module. -/
inductive WorldItem where
  | typeDecl (d : TypeDecl)
  | indexDecl (d : IndexDecl)
  | poolDecl (d : PoolDecl)
  | clockDecl (d : ClockDecl)
  | fieldDecl (d : FieldDecl)
  | channelDecl (d : ChannelDecl)
  | entityDecl (d : EntityDecl)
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

/-- Complete `.Wrela 2.0` declarative program. -/
structure DeclProg where
  name : String
  items : List WorldItem
  deriving Repr, BEq

/-- Pratt binding power (1..9) for each binary operator. -/
def DeclBinOp.prec : DeclBinOp → Nat
  | .or => 1
  | .and => 2
  | .eq | .ne | .lt | .le | .gt | .ge => 3
  | .bitOr => 4
  | .bitXor => 5
  | .bitAnd | .diff => 6
  | .shl | .shr => 7
  | .add | .sub => 8
  | .mul | .div | .mod | .at => 9

/-- Comparisons at precedence 3 are non-associative. -/
def DeclBinOp.isNonAssoc : DeclBinOp → Bool
  | .eq | .ne | .lt | .le | .gt | .ge => true
  | _ => false

/-- Prefix unary operators have binding power 10. -/
def declPrefixPrec : Nat := 10

end WrelaSpec
