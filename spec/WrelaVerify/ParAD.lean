/- ParIR reverse plans. Closed lane-local integral programs have executable
   derivative regions. Descriptor-only clients must not infer an executable
   derivative from the presence of a transpose descriptor. -/
import WrelaCore.Diag
import WrelaIR.ParIR
import WrelaIR.WordAdjoint

namespace WrelaVerify

open WrelaCore
open WrelaLang
open WrelaIR

/-! ## 1. Explicit `ADMode`, `LinearOpAdjoint`, & Wired `LandauerTape` -/

/-- Explicit differentiation mode enforcing §1.6 `BlanketScope` discipline at compile time. -/
inductive ADMode where
  | agentInternal (agentDom : String) -- strictly inside `agentDom`'s Markov blanket; rejects `.world`!
  | offlineDistill                    -- offline `FormulaBank` distillation ONLY; forbidden in runtime `dynamics`!
  deriving DecidableEq, Repr

/-- Explicit adjoint operator classification for `ParStmt.parLinearOp` (only `.fwht` is self-adjoint!). -/
inductive LinearOpAdjoint where
  | selfAdjointFwht
  | transposeE8
  | transposeTT
  | transposeTurynLeech24
  | transposeOctSpin8
  deriving DecidableEq, Repr

def linearOpAdjointOf : LinearOpKind → LinearOpAdjoint
  | .fwht         => .selfAdjointFwht
  | .blockSparseE8 => .transposeE8
  | .ttContract   => .transposeTT
  | .turynLeech24 => .transposeTurynLeech24
  | .octSpin8     => .transposeOctSpin8

/-- Compact 1-bit sign/active mask tape for piecewise-linear `clamp`/ReLU adjoints
    (1 bit per active lane — zero full-tensor activation checkpointing!). -/
structure LandauerTape where
  bits : List Bool
  deriving DecidableEq, Repr, Inhabited

/-- Structured `ParAD` program: forward + reverse adjoint loops, explicit linear-op adjoint
    descriptors, wired `LandauerTape` bit budget, and horizon-parameterized auxiliary memory. -/
structure ParADProgram where
  sourceProg : ParProg
  probeName : String
  mode : ADMode
  isRuntimeDynamics : Bool
  horizonTicks : Nat
  adjointStmts : List ParStmt
  linearAdjoints : List (LinearOpAdjoint × String × String)
  reluOpCount : Nat
  tapeBitsPerStep : Nat
  auxColumns : List String
  executable : Option WordAdjoint.Plan := none
  deriving Repr

/-- Physical segment capacity for emitted programs, including replica
    gradients, scratch, control and word-aligned tape. Descriptor-only
    plans retain their logical storage estimate. -/
def adAuxMemoryBytes (ad : ParADProgram) : Nat :=
  match ad.executable with
  | some code => (WordAdjoint.memory code.storage).totalBytes
  | none => ad.auxColumns.length * 4 + (ad.horizonTicks * ad.tapeBitsPerStep + 7) / 8

/-! ## 2. Airtight Compile-Time `BlanketScope` Inspection (All 14 `ParStmt` + All `PureKernel` / `TypedExpr`) -/

/-- Check that a named column prefix belongs strictly to an agent-internal field or entity
    (NOT `.world`!) according to `env : ElabEnv`. Fails CLOSED on undeclared prefixes. -/
def colPrefixWithinAgentBlanket (env : ElabEnv) (pfx : String) : Bool :=
  match env.fields.find? (fun f => "field." ++ f.name == pfx) with
  | some f => effectiveBlanket f.name f.blanket != .world
  | none =>
      match env.entities.find? (fun e => pfx.startsWith ("entity." ++ e.name ++ ".")) with
      | some e => effectiveBlanket e.name e.blanket != .world
      | none => false

/-- Check that an elaborated `TypedExpr` stays strictly inside `agentDom`'s Markov blanket:
    no `.world`-scoped subexpression and no reads from `.world` fields or entities! -/
def typedExprWithinAgentBlanket (env : ElabEnv) (agentDom : String) : Nat → TypedExpr → Bool
  | 0, _ => false
  | f + 1, e =>
      let scopeOk := match e with
        | .lit .. | .boolLit .. | .strLit .. => true
        | _ => e.scope == .agent agentDom
      scopeOk &&
      match e with
      | .lit .. | .boolLit .. | .strLit .. | .var .. => true
      | .vec3Lit _ _ _ _ x y z =>
          typedExprWithinAgentBlanket env agentDom f x &&
          typedExprWithinAgentBlanket env agentDom f y &&
          typedExprWithinAgentBlanket env agentDom f z
      | .binop _ _ _ _ _ a b =>
          typedExprWithinAgentBlanket env agentDom f a &&
          typedExprWithinAgentBlanket env agentDom f b
      | .unop _ _ _ _ _ a =>
          typedExprWithinAgentBlanket env agentDom f a
      | .call _ _ _ _ _ args =>
          args.all (typedExprWithinAgentBlanket env agentDom f)
      | .indexGet _ _ _ _ base _ idx =>
          colPrefixWithinAgentBlanket env ("field." ++ base) &&
          typedExprWithinAgentBlanket env agentDom f idx
      | .indexGet2 _ _ _ _ base _ _ i1 i2 =>
          colPrefixWithinAgentBlanket env ("field." ++ base) &&
          typedExprWithinAgentBlanket env agentDom f i1 &&
          typedExprWithinAgentBlanket env agentDom f i2
      | .entityField _ _ _ _ ent _ idx fld =>
          colPrefixWithinAgentBlanket env ("entity." ++ ent ++ "." ++ fld) &&
          typedExprWithinAgentBlanket env agentDom f idx
      | .entityField2 _ _ _ _ ent _ _ i1 i2 fld =>
          colPrefixWithinAgentBlanket env ("entity." ++ ent ++ "." ++ fld) &&
          typedExprWithinAgentBlanket env agentDom f i1 &&
          typedExprWithinAgentBlanket env agentDom f i2
      | .fieldGet _ _ _ _ base _ =>
          typedExprWithinAgentBlanket env agentDom f base
      | .sliceAll _ _ _ _ ent _ fld =>
          colPrefixWithinAgentBlanket env ("entity." ++ ent ++ "." ++ fld)
      | .letE _ _ _ _ _ val body =>
          typedExprWithinAgentBlanket env agentDom f val &&
          typedExprWithinAgentBlanket env agentDom f body
      | .ifE _ _ _ _ c t el =>
          typedExprWithinAgentBlanket env agentDom f c &&
          typedExprWithinAgentBlanket env agentDom f t &&
          typedExprWithinAgentBlanket env agentDom f el
      | .matchE _ _ _ _ scrut arms =>
          typedExprWithinAgentBlanket env agentDom f scrut &&
          arms.all (fun (_, arm) => typedExprWithinAgentBlanket env agentDom f arm)
      | .repeatE _ _ _ _ _ _ init body =>
          typedExprWithinAgentBlanket env agentDom f init &&
          typedExprWithinAgentBlanket env agentDom f body
      | .foldE _ _ _ _ _ _ _ init body =>
          typedExprWithinAgentBlanket env agentDom f init &&
          typedExprWithinAgentBlanket env agentDom f body
      | .forExpr _ _ _ _ _ _ body =>
          typedExprWithinAgentBlanket env agentDom f body
      | .soacMap _ _ _ _ _ _ body =>
          typedExprWithinAgentBlanket env agentDom f body
      | .soacReduce _ _ _ _ _ init src =>
          typedExprWithinAgentBlanket env agentDom f init &&
          typedExprWithinAgentBlanket env agentDom f src
      | .soacScan _ _ _ _ _ init src =>
          typedExprWithinAgentBlanket env agentDom f init &&
          typedExprWithinAgentBlanket env agentDom f src
      | .soacScatter _ _ _ _ _ dst idx src =>
          colPrefixWithinAgentBlanket env ("field." ++ dst) &&
          typedExprWithinAgentBlanket env agentDom f idx &&
          typedExprWithinAgentBlanket env agentDom f src

/-- Check that a `PureKernel` reads ZERO external `.world` columns or expressions! -/
def pureKernelWithinAgentBlanket (env : ElabEnv) (agentDom : String) : PureKernel → Bool
  | .constInt _ | .addConst _ _ | .xorConst _ _ | .defectZero _ => true
  | .addCol pfx _ | .xorCol pfx _ | .reluClamp pfx _ _ _ =>
      colPrefixWithinAgentBlanket env pfx
  | .varExpr _ e _ | .edgeExpr _ _ e _ =>
      typedExprWithinAgentBlanket env agentDom 64 e
  | .observePixel _ => false
  | .negKernel inner =>
      pureKernelWithinAgentBlanket env agentDom inner

/-- Cross-check BOTH `ColRef.blanket` AND `ElabEnv` declaration so a forged `ColRef` claiming
    `.agent` on a `.world` column is rejected! -/
def colRefWithinAgentBlanket (env : ElabEnv) (agentDom : String) (c : ColRef) : Bool :=
  c.blanket == .agent agentDom && colPrefixWithinAgentBlanket env c.colPrefix

/-- Check that EVERY `ColRef`, EVERY `SoaColumn` target, AND EVERY `PureKernel` RHS (including
    `.coldSlabRead` `blockIdx`!) inside a `ParStmt` stays strictly inside `BlanketScope.agent agentDom`! -/
def parStmtWithinAgentBlanketFuel (env : ElabEnv) (agentDom : String) : Nat → ParStmt → Bool
  | 0, _ => false
  | _ + 1, .parMap _ _ ins outs body =>
      ins.all (colRefWithinAgentBlanket env agentDom) &&
      outs.all (colRefWithinAgentBlanket env agentDom) &&
      pureKernelWithinAgentBlanket env agentDom body
  | _ + 1, .parShear _ _ tgt _ rhs =>
      colRefWithinAgentBlanket env agentDom tgt &&
      pureKernelWithinAgentBlanket env agentDom rhs
  | _ + 1, .parEdgeFlux _ fld amt =>
      colRefWithinAgentBlanket env agentDom fld &&
      pureKernelWithinAgentBlanket env agentDom amt
  | _ + 1, .parStencil _ _ src dst _ _ =>
      colRefWithinAgentBlanket env agentDom src &&
      colRefWithinAgentBlanket env agentDom dst
  | _ + 1, .parReduce _ _ _ src dst =>
      pureKernelWithinAgentBlanket env agentDom src &&
      colPrefixWithinAgentBlanket env dst.colName
  | _ + 1, .parScan _ _ _ src dst =>
      pureKernelWithinAgentBlanket env agentDom src &&
      colRefWithinAgentBlanket env agentDom dst
  | _ + 1, .parScatter _ _ dst idxK valK =>
      colRefWithinAgentBlanket env agentDom dst &&
      pureKernelWithinAgentBlanket env agentDom idxK &&
      pureKernelWithinAgentBlanket env agentDom valK
  | _ + 1, .parTopK _ _ sc win =>
      colRefWithinAgentBlanket env agentDom sc &&
      colRefWithinAgentBlanket env agentDom win
  | _ + 1, .parLinearOp _ _ src dst =>
      colRefWithinAgentBlanket env agentDom src &&
      colRefWithinAgentBlanket env agentDom dst
  | _ + 1, .coldSlabRead _ blockIdx _ dst =>
      pureKernelWithinAgentBlanket env agentDom blockIdx &&
      colRefWithinAgentBlanket env agentDom dst
  | f + 1, .parSpeculate fst chk els _ =>
      parStmtWithinAgentBlanketFuel env agentDom f fst &&
      pureKernelWithinAgentBlanket env agentDom chk &&
      parStmtWithinAgentBlanketFuel env agentDom f els
  | _ + 1, .snapshot scs dcs =>
      scs.all (colRefWithinAgentBlanket env agentDom) &&
      dcs.all (colRefWithinAgentBlanket env agentDom)
  | f + 1, .clockGate _ body =>
      body.all (parStmtWithinAgentBlanketFuel env agentDom f)
  | _ + 1, .seqKernel _ => false

def parStmtWithinAgentBlanket (env : ElabEnv) (agentDom : String) (st : ParStmt) : Bool :=
  parStmtWithinAgentBlanketFuel env agentDom 64 st

/-! ## 3. True Reverse-Mode `ParIR` Transformation (`reverseParStmt`) & Wired `LandauerTape` -/

/-- Exact arithmetic negation of a `PureKernel` for inverting additive symplectic shears and edge fluxes:
    - `.addCol pfx ty` → `.negKernel (.addCol pfx ty)` (so coupled shear `q += p` reverses as `q += -p`!)
    - `.reluClamp pfx lo hi ty` → `.negKernel (.reluClamp pfx lo hi ty)` (exact `-clamp(x, lo, hi)`!) -/
def negatePureKernel : PureKernel → PureKernel
  | .constInt c => .constInt (-c)
  | .addConst c ty => .addConst (-c) ty
  | .xorConst c ty => .xorConst c ty
  | .addCol pfx ty => .negKernel (.addCol pfx ty)
  | .xorCol pfx ty => .xorCol pfx ty
  | .reluClamp pfx lo hi ty => .negKernel (.reluClamp pfx lo hi ty)
  | .varExpr v e p => .varExpr v (.unop e.span e.ty e.clk e.scope .neg e) p
  | .edgeExpr u v e p => .edgeExpr u v (.unop e.span e.ty e.clk e.scope .neg e) p
  | .defectZero eps => .defectZero eps
  | .observePixel job => .negKernel (.observePixel job)
  | .negKernel inner => inner

/-- **Theorem (`negatePureKernel_exact_neg`)**:
    For coupled column reads (`.addCol`) and piecewise-linear clamps (`.reluClamp`),
    `evalPureKernel` on `negatePureKernel k` produces the **EXACT arithmetic negation `-z`**! -/
theorem negatePureKernel_exact_neg (fuel : Nat) (p : ParProg) (mPrev m : Mem)
    (idx idx2 flatIdx : Nat) :
    (∀ pfx lo hi ty,
      evalPureKernel fuel p mPrev m idx idx2 flatIdx (negatePureKernel (.reluClamp pfx lo hi ty)) =
      .intV (-(evalPureKernel fuel p mPrev m idx idx2 flatIdx (.reluClamp pfx lo hi ty)).asInt)) ∧
    (∀ pfx ty z,
      evalPureKernel fuel p mPrev m idx idx2 flatIdx (.addCol pfx ty) = .intV z →
      evalPureKernel fuel p mPrev m idx idx2 flatIdx (negatePureKernel (.addCol pfx ty)) = .intV (-z)) := by
  refine ⟨fun pfx lo hi ty => rfl, fun pfx ty z h => ?_⟩
  simp only [negatePureKernel, evalPureKernel, evalPureKernelAux] at h ⊢
  rw [h]

/-- Build genuine loop-preserving reverse-mode adjoint `ParStmt`s for a `ParStmt` (zero index unrolling!):
    - `.parShear _ _ tgt .addEq rhs` → `.parShear _ _ tgt .addEq (negatePureKernel rhs)` (exact inverse!)
    - `.parShear _ _ tgt .xorEq rhs` → `.parShear _ _ tgt .xorEq rhs` (XOR is exact self-inverse!)
    - `.parEdgeFlux topo fld amt` → `.parEdgeFlux topo fld (negatePureKernel amt)` (exact reversed flux!)
    - `.parLinearOp .fwht tbl src dst` → `.parLinearOp .fwht tbl dst src` (exact self-adjoint FWHT!)
    - Non-self-adjoint `.parLinearOp` ops emit swapped endpoints AND record explicit `LinearOpAdjoint`! -/
def reverseParStmtFuel : Nat → ParStmt → List ParStmt
  | 0, s => [s]
  | _ + 1, .parShear dom pool? tgt .addEq rhs =>
      [.parShear dom pool? tgt .addEq (negatePureKernel rhs)]
  | _ + 1, .parShear dom pool? tgt .xorEq rhs =>
      [.parShear dom pool? tgt .xorEq rhs]
  | _ + 1, .parEdgeFlux topo fld amt =>
      [.parEdgeFlux topo fld (negatePureKernel amt)]
  | _ + 1, .parLinearOp op tbl src dst =>
      [.parLinearOp op tbl dst src]
  | f + 1, .clockGate clk body =>
      [.clockGate clk (body.reverse.flatMap (reverseParStmtFuel f))]
  | f + 1, .parSpeculate fst chk els eps =>
      [.parSpeculate (match reverseParStmtFuel f fst with | s :: _ => s | [] => fst)
        chk (match reverseParStmtFuel f els with | s :: _ => s | [] => els) eps]
  | _ + 1, s => [s]

def reverseParStmt (st : ParStmt) : List ParStmt :=
  reverseParStmtFuel 64 st

/-- Collect explicit `LinearOpAdjoint` descriptors for every `parLinearOp` in `stmts`. -/
def collectLinearAdjointsFuel : Nat → List ParStmt → List (LinearOpAdjoint × String × String)
  | 0, _ => []
  | _, [] => []
  | f + 1, .parLinearOp op _ src dst :: rest =>
      (linearOpAdjointOf op, src.colPrefix, dst.colPrefix) :: collectLinearAdjointsFuel f rest
  | f + 1, .clockGate _ body :: rest =>
      collectLinearAdjointsFuel f body ++ collectLinearAdjointsFuel f rest
  | f + 1, .parSpeculate fst _ els _ :: rest =>
      collectLinearAdjointsFuel f [fst, els] ++ collectLinearAdjointsFuel f rest
  | f + 1, _ :: rest => collectLinearAdjointsFuel f rest

def collectLinearAdjoints (stmts : List ParStmt) : List (LinearOpAdjoint × String × String) :=
  collectLinearAdjointsFuel 64 stmts

private def pureKernelIsRelu : PureKernel → Bool
  | .reluClamp .. => true
  | _ => false

/-- Count piecewise-linear `reluClamp` ops and their 1-bit `LandauerTape` bit requirement per tick. -/
def countReluTapeBitsFuel : Nat → List ParStmt → Nat × Nat
  | 0, _ => (0, 0)
  | _, [] => (0, 0)
  | f + 1, .parShear dom _ _ _ rhs :: rest =>
      let (c, b) := countReluTapeBitsFuel f rest
      if pureKernelIsRelu rhs then (c + 1, b + spaceCard dom) else (c, b)
  | f + 1, .parMap dom _ _ _ rhs :: rest =>
      let (c, b) := countReluTapeBitsFuel f rest
      if pureKernelIsRelu rhs then (c + 1, b + spaceCard dom) else (c, b)
  | f + 1, .clockGate _ body :: rest =>
      let (c1, b1) := countReluTapeBitsFuel f body
      let (c2, b2) := countReluTapeBitsFuel f rest
      (c1 + c2, b1 + b2)
  | f + 1, _ :: rest => countReluTapeBitsFuel f rest

def countReluTapeBits (stmts : List ParStmt) : Nat × Nat :=
  countReluTapeBitsFuel 64 stmts

/-- Auxiliary adjoint column names derived directly from `p.stmts` (constant in domain cardinality `N`
    and time horizon `T` because loops are never unrolled!). -/
def buildAuxColumns (stmts : List ParStmt) : List String :=
  if stmts.isEmpty then [] else ["ad.accum", "ad.tape_hdr"]

/-- Both tape accounting and linear-adjoint collection descend through
    lists with a finite budget. Reject truncation and unsupported nodes. -/
private def adBodySupported : Nat → List ParStmt → Bool
  | _, [] => true
  | 0, _ => false
  | f+1, st :: rest =>
    adBodySupported f rest &&
    match st with
    | .parShear _ none dst .addEq rhs =>
      (dst.ty == .i32 || dst.ty == .u32) &&
      match rhs with
      | .constInt _ | .addConst .. => true
      | .addCol name _ | .reluClamp name .. => name != dst.colPrefix
      | _ => false
    | .parLinearOp .. => true
    | .snapshot [] [] => true
    | .clockGate .always body => adBodySupported f body
    | _ => false

private def adEligible (p : ParProg) (name : String) (mode : ADMode) : Bool :=
  match p.prog.probes.filter (·.name == name) with
  | [probe] =>
    !p.stmts.isEmpty && !p.refreshHolds && adBodySupported 64 p.stmts &&
    probe.expr.ty.isNumeric &&
    match mode with
    | .offlineDistill => true
    | .agentInternal dom => typedExprWithinAgentBlanket p.prog.env dom 64 probe.expr
  | _ => false

/-- Resolve the scalar objective before accepting a direct integral program.
    Never reinterpret a sequential world kernel as a private model. The
    diagnostic path retains descriptor-only analysis of explicit ParIR. -/
private def selectAD (p : ParProg) (name : String) (mode : ADMode) :
    CheckM (Option WordAdjoint.Plan) := do
  if adEligible p name mode then return none
  if mode != .offlineDistill || p.prog.dynamics.isEmpty then
    CheckM.fail "E8003" p.prog.span "Unresolved or inaccessible scalar probe, or unsupported reverse operation"
  let [probe] := p.prog.probes | CheckM.fail "E9114" p.prog.span "Expected a single loss probe"
  unless probe.name == name do CheckM.fail "E8003" p.prog.span "Unknown loss probe"
  let rs ← WordRegion.lowerProgram p
  let some model := WordAD.model p rs |
    CheckM.fail "E9114" p.prog.span "Expected reversible per-lane shears and a sum objective"
  return some (← WordAdjoint.compile model)

/-- Resolve the mode before constructing the reverse graph. Executable
    schedules keep one physical mask word per replicated sample. -/
def adTransformParIR (p : ParProg) (probeName : String) (mode : ADMode)
    (isRuntimeDynamics : Bool := true) (horizonTicks : Nat := 1) : Except Diag ParADProgram :=
  let buildProg (rt : Bool) (code : Option WordAdjoint.Plan) : ParADProgram :=
    let adj := p.stmts.reverse.flatMap reverseParStmt
    let linAdjs := collectLinearAdjoints p.stmts
    let (reluCnt, tapeBits) := countReluTapeBits p.stmts
    { sourceProg := p, probeName := probeName, mode := mode,
      isRuntimeDynamics := rt, horizonTicks := horizonTicks,
      adjointStmts := adj, linearAdjoints := linAdjs,
      reluOpCount := code.elim reluCnt (·.tapeBits),
      tapeBitsPerStep := code.elim tapeBits (fun c => c.storage.samples*c.tapeBits),
      executable := code,
      auxColumns := buildAuxColumns p.stmts }
  let checked := fun rt =>
    match selectAD p probeName mode with
    | .ok code => Except.ok (buildProg rt code)
    | .error d => Except.error d
  match mode with
  | .offlineDistill =>
      if isRuntimeDynamics then
        .error {
          code := "E8002"
          span := Span.empty
          message := "ADMode.offlineDistill is strictly forbidden inside runtime dynamics"
          hint := some "use ADMode.agentInternal for online blanket-safe predictive coding, or run distillation offline"
        }
      else
        checked false
  | .agentInternal agentDom =>
      if p.stmts.all (parStmtWithinAgentBlanket p.prog.env agentDom) then
        checked isRuntimeDynamics
      else
        .error {
          code := "E8001"
          span := Span.empty
          message := s!"BlanketScope violation: ADMode.agentInternal({agentDom}) cannot differentiate through external world physics"
          hint := some "restrict all differentiated targets AND RHS expressions strictly to agent-internal state inside BlanketScope"
        }

/-! ## 4. Exact Symplectic State Reconstruction & Real `ParStmt` Reversible Semantics -/

/-- Coupled symplectic state pair `(q, p)` for nonlinear shear `q' = q + f(p), p' = p`. -/
structure SymplecticState where
  q : Int
  p : Int
  deriving DecidableEq, Repr

/-- Forward nonlinear symplectic shear `q' = q + f(p)`. -/
def sympShearFwd (f : Int → Int) (s : SymplecticState) : SymplecticState :=
  { q := s.q + f s.p, p := s.p }

/-- Exact zero-checkpoint reverse state reconstruction `q = q' - f(p')`. -/
def sympShearRev (f : Int → Int) (s : SymplecticState) : SymplecticState :=
  { q := s.q - f s.p, p := s.p }

/-- Exact reverse-mode adjoint (VJP) for nonlinear symplectic shear `q' = q + f(p)`:
    `(q̄, p̄) ↦ (q̄, p̄ + df(p) * q̄)`. -/
def sympShearVjp (df : Int → Int) (p : Int) (adj : SymplecticState) : SymplecticState :=
  { q := adj.q, p := adj.p + df p * adj.q }

/-- Forward-mode directional derivative (JVP) for nonlinear symplectic shear `q' = q + f(p)`:
    `(dq, dp) ↦ (dq + df(p) * dp, dp)`. -/
def sympShearJvp (df : Int → Int) (p : Int) (tan : SymplecticState) : SymplecticState :=
  { q := tan.q + df p * tan.p, p := tan.p }

/-- Piecewise-linear ReLU/clamp forward pass recording 1-bit `LandauerTape` active mask. -/
def reluClampFwd (lo hi x : Int) : Int × Bool :=
  let active := decide (lo < x) && decide (x < hi)
  (max lo (min hi x), active)

/-- Piecewise-linear ReLU/clamp reverse adjoint using ONLY the 1-bit `LandauerTape` mask. -/
def reluClampVjp (activeBit : Bool) (adjOut : Int) : Int :=
  if activeBit then adjOut else 0

/-- Piecewise-linear ReLU/clamp forward tangent (JVP) at `x` with active mask `activeBit`. -/
def reluClampJvp (activeBit : Bool) (tanIn : Int) : Int :=
  if activeBit then tanIn else 0

/-! ### Real `ParStmt` + `reverseParStmt` Lane-Level Reconstruction on Live `WrelaCore.Mem` -/

private theorem leaf_elemSpan_disjoint4 (c : SoaColumn) (h4 : c.elemBytes = 4) (i j : Nat) (hne : i ≠ j) :
    (c.elemSpan i).disjoint (c.elemSpan j) = true := by
  apply ByteSpan.disjoint_of_range
  unfold SoaColumn.elemSpan; dsimp only; rw [h4]; omega

private theorem readWrite_u32_addConst_step (p : ParProg) (c : SoaColumn)
    (col : ColRef) (k : Int) (m : Mem) (idx : Nat)
    (hty : col.ty = .u32) (hfind : p.layout.findCol col.colPrefix = some c)
    (h4 : c.elemBytes = 4) (hidx : idx < c.card)
    (hb : c.off + c.card * 4 ≤ (byteList (getSeg m c.seg)).length) :
    let vr := evalPureKernel 1022 p m m idx 0 idx (.addConst k .u32)
    let old := readSoaVal 16 p.types p.layout m col.colPrefix col.ty idx
    let m1 := writeSoaVal 16 p.types p.layout m col.colPrefix col.ty idx (evalShearOp .addEq col.ty old vr)
    c.off + c.card * 4 ≤ (byteList (getSeg m1 c.seg)).length ∧
    (∀ j, j ≠ idx → m1.readSpan (c.elemSpan j) = m.readSpan (c.elemSpan j)) ∧
    readSoaVal 16 p.types p.layout m1 col.colPrefix .u32 idx =
      .intV (Int.ofNat (((readSoaVal 16 p.types p.layout m col.colPrefix .u32 idx).asInt + k).emod 4294967296).toNat) := by
  rcases col with ⟨colPrefix, ty, dom, card, blanket⟩
  dsimp only at hty hfind ⊢
  subst hty
  have h232 : (2 ^ 32 : Nat) = 4294967296 := by decide
  have h232i : (2 ^ 32 : Int) = 4294967296 := by decide
  have h256 : (256 ^ 4 : Nat) = 4294967296 := by decide
  have hnatMod : ∀ n : Nat, ((n : Int).emod 4294967296).toNat = n % 4294967296 := fun _ => rfl
  have hfit : c.off + idx * 4 + 4 ≤ (byteList (getSeg m c.seg)).length := by
    have h1 : (idx + 1) * 4 ≤ c.card * 4 := Nat.mul_le_mul_right 4 hidx
    rw [Nat.add_mul, Nat.one_mul] at h1; omega
  have hvr : evalPureKernel 1022 p m m idx 0 idx (.addConst k .u32) = .intV (maskDeclInt .u32 k) := rfl
  have hread : ∃ w : Nat,
      readSoaVal 16 p.types p.layout m colPrefix .u32 idx = .intV (Int.ofNat w) ∧
      w < 4294967296 := by
    unfold readSoaVal; dsimp only; rw [hfind]; dsimp only
    cases hr : m.readSpan (c.elemSpan idx) with
    | none => exact ⟨0, rfl, by decide⟩
    | some bs =>
        unfold decodeLeafVal fromTwosComp; dsimp only; rw [h232]
        exact ⟨decodeLEBytes bs % 4294967296, rfl, Nat.mod_lt _ (by decide)⟩
  obtain ⟨w, hwEq, hwLt⟩ := hread
  rw [hvr, hwEq]
  have hshear : evalShearOp .addEq .u32 (.intV (Int.ofNat w)) (.intV (maskDeclInt .u32 k)) =
      .intV (maskDeclInt .u32 (Int.ofNat w + maskDeclInt .u32 k)) := rfl
  rw [hshear]
  have hwrite : writeSoaVal 16 p.types p.layout m colPrefix .u32 idx
        (.intV (maskDeclInt .u32 (Int.ofNat w + maskDeclInt .u32 k))) =
      (m.writeSpan (c.elemSpan idx)
        (encodeLEBytes 4 (((maskDeclInt .u32 (Int.ofNat w + maskDeclInt .u32 k)).emod 4294967296).toNat))).getD m := by
    unfold writeSoaVal; dsimp only; rw [hfind]; rfl
  rw [hwrite]
  let newWord := ((maskDeclInt .u32 (Int.ofNat w + maskDeclInt .u32 k)).emod 4294967296).toNat
  have hcond : ((encodeLEBytes 4 newWord).length == (c.elemSpan idx).len &&
      decide ((c.elemSpan idx).off + (c.elemSpan idx).len ≤ (byteList (getSeg m (c.elemSpan idx).seg)).length)) = true := by
    unfold SoaColumn.elemSpan; dsimp only; rw [h4]
    have hlen : (encodeLEBytes 4 newWord).length = 4 := rfl
    rw [hlen]; simp [hfit]
  let m1 := setSeg m c.seg (ofBytesList (spliceSlice (byteList (getSeg m c.seg)) (c.elemSpan idx).off (encodeLEBytes 4 newWord)))
  have hw1 : m.writeSpan (c.elemSpan idx) (encodeLEBytes 4 newWord) = some m1 := by
    unfold Mem.writeSpan; simp only [hcond, ↓reduceIte]; rfl
  rw [hw1, Option.getD_some]
  refine ⟨?_, ?_, ?_⟩
  · rw [writeSpan_preserves_seg_length hw1 c.seg]; exact hb
  · intro j hne
    exact readSpan_writeSpan_disjoint hw1 (leaf_elemSpan_disjoint4 c h4 idx j (Ne.symm hne))
  · unfold readSoaVal; dsimp only; rw [hfind]; dsimp only
    rw [readSpan_writeSpan_same hw1]; dsimp only
    unfold decodeLeafVal fromTwosComp; dsimp only; rw [h232, decodeLEBytes_encodeLEBytes, h256]
    congr 1
    -- Simplify `newWord % 4294967296 = ((Int.ofNat w + k).emod 4294967296).toNat`
    have hmask : ∀ z : Int, ((maskDeclInt .u32 z).emod 4294967296).toNat = (z.emod 4294967296).toNat := by
      intro z
      unfold maskDeclInt; dsimp only; rw [h232i, hnatMod]
      have hz0 : 0 ≤ z.emod 4294967296 := Int.emod_nonneg z (by decide)
      have hz1 : z.emod 4294967296 < 4294967296 := Int.emod_lt_of_pos z (by decide)
      exact Nat.mod_eq_of_lt (by omega)
    have hnw : newWord = (((Int.ofNat w + maskDeclInt .u32 k).emod 4294967296).toNat) :=
      hmask (Int.ofNat w + maskDeclInt .u32 k)
    have hmodEq : (Int.ofNat w + maskDeclInt .u32 k).emod 4294967296 = (Int.ofNat w + k).emod 4294967296 := by
      unfold maskDeclInt; dsimp only; rw [h232i]
      have hk0 : 0 ≤ k.emod 4294967296 := Int.emod_nonneg k (by decide)
      have hkEq : ((k.emod 4294967296).toNat : Int) = k.emod 4294967296 := Int.toNat_of_nonneg hk0
      rw [hkEq]
      change (Int.ofNat w + k % 4294967296) % 4294967296 = (Int.ofNat w + k) % 4294967296
      rw [Int.add_emod, Int.emod_emod, ← Int.add_emod]
    have hlt : (((Int.ofNat w + k).emod 4294967296).toNat) < 4294967296 := by
      have h0 : 0 ≤ (Int.ofNat w + k).emod 4294967296 := Int.emod_nonneg _ (by decide)
      have h1 : (Int.ofNat w + k).emod 4294967296 < 4294967296 := Int.emod_lt_of_pos _ (by decide)
      omega
    have hfin : newWord % 4294967296 = ((Int.ofNat w + k).emod 4294967296).toNat := by
      rw [hnw, hmodEq, Nat.mod_eq_of_lt hlt]
    rw [Nat.mod_mod]
    exact congrArg Int.ofNat hfin

/-- **Theorem (`parAD_reconstructs_parStmt_lanes`)**:
    Executing ANY reversible `.parShear sk none col .addEq (.addConst k .u32)` on live `WrelaCore.Mem`
    followed by its `reverseParStmt` (`.addConst (-k) .u32`) via the REAL `evalParStmt` interpreter
    reconstructs EVERY lane `idx < c.card` of column `c` **BIT-EXACTLY**! -/
theorem parAD_reconstructs_parStmt_lanes (p : ParProg) (sk : SpaceKind) (col : ColRef)
    (c : SoaColumn) (k : Int) (m : Mem) (tick : Nat)
    (hty : col.ty = .u32) (hfind : p.layout.findCol col.colPrefix = some c)
    (h4 : c.elemBytes = 4) (hcard : spaceCard sk = c.card)
    (hb : c.off + c.card * 4 ≤ (byteList (getSeg m c.seg)).length) :
    let fwd := ParStmt.parShear sk none col .addEq (.addConst k .u32)
    let rev := ParStmt.parShear sk none col .addEq (.addConst (-k) .u32)
    reverseParStmt fwd = [rev] ∧
    let m1 := (evalParStmt 2 p tick m m fwd).2
    let m2 := (evalParStmt 2 p tick m1 m1 rev).2
    ∀ idx < c.card,
      readSoaVal 16 p.types p.layout m2 col.colPrefix .u32 idx =
      readSoaVal 16 p.types p.layout m col.colPrefix .u32 idx := by
  refine ⟨rfl, ?_⟩
  have hfoldAdd : ∀ (ks : List Nat) (kVal : Int) (mem : Mem),
      ks.Nodup → (∀ j ∈ ks, j < c.card) →
      c.off + c.card * 4 ≤ (byteList (getSeg mem c.seg)).length →
      let mem' := ks.foldl (fun cm i =>
        let vr := evalPureKernel 1022 p mem cm i 0 i (.addConst kVal .u32)
        let old := readSoaVal 16 p.types p.layout cm col.colPrefix col.ty i
        writeSoaVal 16 p.types p.layout cm col.colPrefix col.ty i (evalShearOp .addEq col.ty old vr)) mem
      c.off + c.card * 4 ≤ (byteList (getSeg mem' c.seg)).length ∧
      (∀ idx < c.card,
        readSoaVal 16 p.types p.layout mem' col.colPrefix .u32 idx =
        if idx ∈ ks then
          .intV (Int.ofNat (((readSoaVal 16 p.types p.layout mem col.colPrefix .u32 idx).asInt + kVal).emod 4294967296).toNat)
        else
          readSoaVal 16 p.types p.layout mem col.colPrefix .u32 idx) := by
    intro ks kVal
    induction ks with
    | nil =>
        intro mem _ _ hbm
        refine ⟨hbm, fun idx _ => by simp⟩
    | cons x rest ih =>
        intro mem hnd hall hbm
        have hnd' := List.nodup_cons.mp hnd
        have hx : x < c.card := hall x (List.mem_cons_self ..)
        have hstep := readWrite_u32_addConst_step p c col kVal mem x hty hfind h4 hx hbm
        -- Notice `evalPureKernel 1022 p mem cm i 0 i (.addConst kVal .u32)` does not depend on `mem`!
        have hkIndep : ∀ (a b : Mem) (i : Nat),
            evalPureKernel 1022 p a b i 0 i (.addConst kVal .u32) =
            evalPureKernel 1022 p b b i 0 i (.addConst kVal .u32) := fun _ _ _ => rfl
        let mStep := writeSoaVal 16 p.types p.layout mem col.colPrefix col.ty x
          (evalShearOp .addEq col.ty (readSoaVal 16 p.types p.layout mem col.colPrefix col.ty x)
            (evalPureKernel 1022 p mem mem x 0 x (.addConst kVal .u32)))
        have hrec := ih mStep hnd'.2 (fun j hj => hall j (List.mem_cons_of_mem _ hj)) hstep.1
        have hfoldEq :
            (x :: rest).foldl (fun cm i =>
              let vr := evalPureKernel 1022 p mem cm i 0 i (.addConst kVal .u32)
              let old := readSoaVal 16 p.types p.layout cm col.colPrefix col.ty i
              writeSoaVal 16 p.types p.layout cm col.colPrefix col.ty i (evalShearOp .addEq col.ty old vr)) mem =
            rest.foldl (fun cm i =>
              let vr := evalPureKernel 1022 p mStep cm i 0 i (.addConst kVal .u32)
              let old := readSoaVal 16 p.types p.layout cm col.colPrefix col.ty i
              writeSoaVal 16 p.types p.layout cm col.colPrefix col.ty i (evalShearOp .addEq col.ty old vr)) mStep := rfl
        rw [hfoldEq]
        refine ⟨hrec.1, fun idx hidx => ?_⟩
        rw [hrec.2 idx hidx]
        by_cases hix : idx = x
        · subst hix
          simp only [hnd'.1, ↓reduceIte, List.mem_cons_self]
          exact hstep.2.2
        · have hothRead : readSoaVal 16 p.types p.layout mStep col.colPrefix .u32 idx =
              readSoaVal 16 p.types p.layout mem col.colPrefix .u32 idx := by
            unfold readSoaVal; dsimp only; rw [hfind]; dsimp only
            rw [hstep.2.1 idx hix]
          rw [hothRead]
          by_cases hir : idx ∈ rest
          · simp [hir, List.mem_cons_of_mem _ hir]
          · simp [hir, hix]
  have h1 := hfoldAdd (List.range (spaceCard sk)) k m List.nodup_range
    (fun j hj => hcard ▸ List.mem_range.mp hj) hb
  have hm1Eq : (evalParStmt 2 p tick m m (.parShear sk none col .addEq (.addConst k .u32))).2 =
      (List.range (spaceCard sk)).foldl (fun cm i =>
        let vr := evalPureKernel 1022 p m cm i 0 i (.addConst k .u32)
        let old := readSoaVal 16 p.types p.layout cm col.colPrefix col.ty i
        writeSoaVal 16 p.types p.layout cm col.colPrefix col.ty i (evalShearOp .addEq col.ty old vr)) m := rfl
  let m1 := (evalParStmt 2 p tick m m (.parShear sk none col .addEq (.addConst k .u32))).2
  have hb1 : c.off + c.card * 4 ≤ (byteList (getSeg m1 c.seg)).length := by
    dsimp only [m1]; rw [hm1Eq]; exact h1.1
  have h2 := hfoldAdd (List.range (spaceCard sk)) (-k) m1 List.nodup_range
    (fun j hj => hcard ▸ List.mem_range.mp hj) hb1
  have hm2Eq : (evalParStmt 2 p tick m1 m1 (.parShear sk none col .addEq (.addConst (-k) .u32))).2 =
      (List.range (spaceCard sk)).foldl (fun cm i =>
        let vr := evalPureKernel 1022 p m1 cm i 0 i (.addConst (-k) .u32)
        let old := readSoaVal 16 p.types p.layout cm col.colPrefix col.ty i
        writeSoaVal 16 p.types p.layout cm col.colPrefix col.ty i (evalShearOp .addEq col.ty old vr)) m1 := rfl
  dsimp only
  intro idx hidx
  have hmemR : idx ∈ List.range (spaceCard sk) := List.mem_range.mpr (hcard.symm ▸ hidx)
  have hr2 := h2.2 idx hidx
  have hr1 := h1.2 idx hidx
  simp only [hmemR, ↓reduceIte] at hr1 hr2
  change readSoaVal 16 p.types p.layout (evalParStmt 2 p tick m1 m1 (.parShear sk none col .addEq (.addConst (-k) .u32))).2 col.colPrefix .u32 idx =
    readSoaVal 16 p.types p.layout m col.colPrefix .u32 idx
  rw [hm2Eq, hr2]
  change readSoaVal 16 p.types p.layout m1 col.colPrefix .u32 idx = _ at hr1
  rw [hr1]
  have hreadOrig : ∃ w : Nat,
      readSoaVal 16 p.types p.layout m col.colPrefix .u32 idx = .intV (Int.ofNat w) ∧
      w < 4294967296 := by
    have h232 : (2 ^ 32 : Nat) = 4294967296 := by decide
    unfold readSoaVal; dsimp only; rw [hfind]; dsimp only
    cases hr : m.readSpan (c.elemSpan idx) with
    | none => exact ⟨0, rfl, by decide⟩
    | some bs =>
        unfold decodeLeafVal fromTwosComp; dsimp only; rw [h232]
        exact ⟨decodeLEBytes bs % 4294967296, rfl, Nat.mod_lt _ (by decide)⟩
  obtain ⟨w, hwEq, hwLt⟩ := hreadOrig
  rw [hwEq]
  dsimp only [DeclVal.asInt]
  congr 1
  have hnn : 0 ≤ (Int.ofNat w + k).emod 4294967296 := Int.emod_nonneg _ (by decide)
  have hcast : Int.ofNat (((Int.ofNat w + k).emod 4294967296).toNat) = (Int.ofNat w + k).emod 4294967296 :=
    Int.toNat_of_nonneg hnn
  rw [hcast]
  have hcancel : ((Int.ofNat w + k).emod 4294967296 + -k).emod 4294967296 = (Int.ofNat w).emod 4294967296 := by
    change ((Int.ofNat w + k) % 4294967296 + -k) % 4294967296 = (Int.ofNat w) % 4294967296
    rw [Int.add_emod, Int.emod_emod, ← Int.add_emod]
    congr 1; omega
  rw [hcancel]
  have hnatMod : ((Int.ofNat w).emod 4294967296).toNat = w % 4294967296 := rfl
  rw [hnatMod, Nat.mod_eq_of_lt hwLt]

/-! ## 5. Four Required Kernel-Checked Phase 36 AD Theorems -/

/-- **Theorem 1 (`parAD_reconstructs_state`)**:
    1. Every nonlinear symplectic shear `q' = q + f(p)` reconstructs the EXACT bit-identical
       initial state `sympShearRev f (sympShearFwd f s) = s` for ANY nonlinear integer `f : Int → Int`!
    2. Composing ANY sequence of nonlinear symplectic shears `fs` reconstructs the initial state
       in exact reverse order with ZERO activation checkpointing! -/
theorem parAD_reconstructs_state (fs : List (Int → Int)) (s : SymplecticState) :
    let fwd := fs.foldl (fun st f => sympShearFwd f st) s
    let rev := fs.reverse.foldl (fun st f => sympShearRev f st) fwd
    rev = s := by
  have hsingle : ∀ (f : Int → Int) (st : SymplecticState),
      sympShearRev f (sympShearFwd f st) = st := by
    intro f st
    cases st with
    | mk q p =>
        simp only [sympShearFwd, sympShearRev]
        congr 1; omega
  induction fs generalizing s with
  | nil => rfl
  | cons f rest ih =>
      simp only [List.foldl_cons, List.reverse_cons, List.foldl_append, List.foldl_nil]
      rw [ih (sympShearFwd f s), hsingle f s]

/-- **Theorem 2 (`parAD_exact_jacobian`)**:
    Adjoint consistency (`⟨adj, JVP(tan)⟩ = ⟨VJP(adj), tan⟩`) holds **EXACTLY** over `Int` for:
    1. Every nonlinear symplectic shear `(f, df)` at any state `p`;
    2. Every 1-bit `LandauerTape`-masked piecewise-linear `clamp`/ReLU op;
    3. Every 8D `parLinearOp .fwht` layer (exact self-adjointness via `fwht8_self_adjoint`)! -/
theorem parAD_exact_jacobian (df : Int → Int) (p : Int)
    (adj tan : SymplecticState) (activeBit : Bool) (adjR tanR : Int)
    (x0 x1 x2 x3 x4 x5 x6 x7 y0 y1 y2 y3 y4 y5 y6 y7 : Int) :
    let jvp := sympShearJvp df p tan
    let vjp := sympShearVjp df p adj
    (adj.q * jvp.q + adj.p * jvp.p = vjp.q * tan.q + vjp.p * tan.p) ∧
    (adjR * reluClampJvp activeBit tanR = reluClampVjp activeBit adjR * tanR) ∧
    ((List.zipWith (· * ·) (fwht8 [x0, x1, x2, x3, x4, x5, x6, x7])
       [y0, y1, y2, y3, y4, y5, y6, y7]).foldl (· + ·) 0 =
     (List.zipWith (· * ·) [x0, x1, x2, x3, x4, x5, x6, x7]
       (fwht8 [y0, y1, y2, y3, y4, y5, y6, y7])).foldl (· + ·) 0) := by
  refine ⟨?_, ?_, fwht8_self_adjoint x0 x1 x2 x3 x4 x5 x6 x7 y0 y1 y2 y3 y4 y5 y6 y7⟩
  · simp only [sympShearJvp, sympShearVjp]
    rw [Int.mul_add, Int.add_mul]
    have h1 : adj.q * (df p * tan.p) = df p * adj.q * tan.p := by
      rw [← Int.mul_assoc, Int.mul_comm adj.q (df p)]
    omega
  · cases activeBit <;> simp [reluClampJvp, reluClampVjp]

/-- **Theorem 3 (`parAD_blanket_safe`)**:
    1. Whenever `adTransformParIR p probe (.agentInternal agentDom) rt T = .ok adProg`, EVERY
       statement in `p.stmts` (targets AND ALL RHS `PureKernel` / `TypedExpr` subexpressions!)
       strictly obeys `parStmtWithinAgentBlanket p.prog.env agentDom st = true`!
    2. Whenever `isRuntimeDynamics = true`, `adTransformParIR p probe .offlineDistill true T`
       ALWAYS fails closed with diagnostic code `"E8002"`! -/
theorem parAD_blanket_safe (p : ParProg) (probe : String) (agentDom : String) (rt : Bool) (T : Nat) :
    (∀ adProg, adTransformParIR p probe (.agentInternal agentDom) rt T = .ok adProg →
      ∀ st ∈ p.stmts, parStmtWithinAgentBlanket p.prog.env agentDom st = true) ∧
    (∃ d, adTransformParIR p probe .offlineDistill true T = .error d ∧ d.code = "E8002") := by
  constructor
  · intro adProg hok st hmem
    unfold adTransformParIR at hok
    dsimp only at hok
    split at hok
    · rename_i hall
      simp only [List.all_eq_true] at hall
      exact hall st hmem
    · cases hok
  · exact ⟨_, rfl, rfl⟩

/-- The estimated descriptor and mask storage is independent of the
    horizon when the admitted body records no mask bits. -/
theorem parAD_memory_constant (p : ParProg) (probe : String) (mode : ADMode) (rt : Bool)
    (T1 T2 : Nat) (ad1 ad2 : ParADProgram)
    (hRev : (countReluTapeBits p.stmts).2 = 0)
    (hok1 : adTransformParIR p probe mode rt T1 = .ok ad1)
    (hok2 : adTransformParIR p probe mode rt T2 = .ok ad2) :
    adAuxMemoryBytes ad1 = adAuxMemoryBytes ad2 ∧
    ad1.adjointStmts.length = ad2.adjointStmts.length := by
  unfold adTransformParIR at hok1 hok2
  cases mode with
  | offlineDistill =>
      dsimp only at hok1 hok2
      split at hok1
      · cases hok1
      · rename_i hrt
        simp only [hrt] at hok2
        cases h : selectAD p probe .offlineDistill with
        | error err => simp only [h] at hok1; contradiction
        | ok code =>
          simp only [h] at hok1 hok2
          injection hok1 with h1; subst h1
          injection hok2 with h2; subst h2
          cases code <;> simp only [adAuxMemoryBytes,Option.elim,hRev,Nat.mul_zero, and_self]
  | agentInternal dom =>
      dsimp only at hok1 hok2
      split at hok1
      · rename_i hall
        simp only [hall, ↓reduceIte] at hok2
        cases h : selectAD p probe (.agentInternal dom) with
        | error err => simp only [h] at hok1; contradiction
        | ok code =>
          simp only [h] at hok1 hok2
          injection hok1 with h1; subst h1
          injection hok2 with h2; subst h2
          cases code <;> simp only [adAuxMemoryBytes,Option.elim,hRev,Nat.mul_zero, and_self]
      · cases hok1

/-- The actual offline schedule and physical segment charge are
    invariant under a change of horizon, even with active clamp masks.
    The diagnostic trace, if requested, is separate output. -/
theorem parAD_integral_memory {p : ParProg} {name : String} {n : Nat} {ad : ParADProgram}
    {code : WordAdjoint.Plan} (ok : adTransformParIR p name .offlineDistill false n = .ok ad)
    (run : ad.executable = some code) :
    adAuxMemoryBytes ad = (WordAdjoint.memory code.storage).totalBytes ∧
    ∀ m, adTransformParIR p name .offlineDistill false m = .ok {ad with horizonTicks := m} := by
  refine ⟨by simp only [adAuxMemoryBytes,run],?_⟩
  intro m
  cases h : selectAD p name .offlineDistill with
  | error d => simp [adTransformParIR,h] at ok
  | ok built =>
    simp only [adTransformParIR,h,Bool.false_eq_true,↓reduceIte] at ok ⊢
    injection ok with eq
    subst ad
    rfl

/-! ## 6. Anti-Vacuity Positive & Adversarial Negative Witnesses -/

private def witnessAdEnv : ElabEnv :=
  { fields :=
      [ { name := "mind_q",  dom := "Col65k", ty := .i32, clk := .always, blanket := .mind },
        { name := "mind_p",  dom := "Col65k", ty := .i32, clk := .always, blanket := .mind },
        { name := "world_x", dom := "Col65k", ty := .i32, clk := .always, blanket := .world } ] }

private def witnessAdRaw : TypedDeclProg :=
  { name := "ADTest", env := witnessAdEnv, raw := { name := "ADTest", items := [], span := Span.empty },
    steps := [], dynamics := [], laws := [],
    probes := ["loss", "distill_loss"].map fun name =>
      { name, clk := .always, span := Span.empty, expr :=
        .indexGet Span.empty .i32 .always (.agent "Agent") "mind_q" "Col65k"
          (.lit Span.empty (.idx "Col65k") .always (.agent "Agent") 0) },
    tests := [], span := Span.empty }

private def witnessAdLay : SoaLayout :=
  { worldName := "ADTest", columns := [], pools := [], channels := [], htables := [],
    coldBanks := [], holdSlots := [], usedStateBytes := 64, usedInputBytes := 0,
    usedTableBytes := 0, usedOutputBytes := 0, memLayout := MemoryLayout.defaultMicro }

private def witnessAdAgentCol : ColRef :=
  { colPrefix := "field.mind_q", ty := .i32, dom := "Col65k", card := 65536, blanket := .agent "Agent" }

private def witnessAdWorldCol : ColRef :=
  { colPrefix := "field.world_x", ty := .i32, dom := "Col65k", card := 65536, blanket := .world }

private def witnessAdMindP : ParProg :=
  { worldName := "ADTest", prog := witnessAdRaw, types := [], layout := witnessAdLay, refreshHolds := false,
    stmts := [.parShear (.fin 65536) none witnessAdAgentCol .addEq (.addConst 7 .i32),
              .parLinearOp .fwht { tableName := "w", byteSize := 0 } witnessAdAgentCol witnessAdAgentCol] }

/-- Adversarial sneaky program: agent-blanket target `field.mind_q`, BUT its RHS reads `.world`
    field `field.world_x`! MUST be rejected with `E8001`! -/
private def witnessAdSneakyWorldRhsP : ParProg :=
  { witnessAdMindP with
    stmts := [.parShear (.fin 65536) none witnessAdAgentCol .addEq (.addCol "field.world_x" .i32)] }

/-- Adversarial sneaky `parReduce` writing to `.world` column `field.world_x`! MUST be rejected with `E8001`! -/
private def witnessAdSneakyReduceP : ParProg :=
  let wSlot : ScalarSlot := { colName := "field.world_x", ty := .i32 }
  { witnessAdMindP with
    stmts := [.parReduce (.fin 65536) .add (.intV 0) (.constInt 1) wSlot] }

/-- Adversarial sneaky `coldSlabRead` whose `blockIdx` reads `.world` field `field.world_x`! MUST be rejected with `E8001`! -/
private def witnessAdSneakyColdSlabP : ParProg :=
  { witnessAdMindP with
    stmts := [.coldSlabRead { cortexName := "c", bankName := "b", slabBytes := 64, lruBytes := 64 } (.addCol "field.world_x" .i32) 1 witnessAdAgentCol] }

/-- Adversarial forged `ColRef` claiming `.agent "Agent"` on `.world` column `field.world_x`! MUST be rejected with `E8001`! -/
private def witnessAdForgedColRefP : ParProg :=
  let forged : ColRef := { colPrefix := "field.world_x", ty := .i32, dom := "Col65k", card := 65536, blanket := .agent "Agent" }
  { witnessAdMindP with stmts := [.parShear (.fin 65536) none forged .addEq (.addConst 1 .i32)] }

private def witnessAdWorldP : ParProg :=
  { witnessAdMindP with stmts := [.parShear (.fin 65536) none witnessAdWorldCol .addEq (.addConst 1 .i32)] }

private def checkRevStmtsNeg7 : List ParStmt → Bool
  | [.parLinearOp .fwht _ _ _, .parShear _ _ _ .addEq (.addConst c .i32)] => c == -7
  | _ => false

private def checkRevCoupledAddCol : List ParStmt → Bool
  | [.parShear _ _ _ .addEq (.negKernel (.addCol pfx .i32))] => pfx == "field.mind_p"
  | _ => false

/-- Anti-vacuity witness:
    1. Accepts 65,536-column agent-internal cortical model with negated reverse shear (`-7`),
       self-adjoint FWHT descriptor, and identical `adAuxMemoryBytes` at `T = 1` vs `T = 10000`!
    2. Reverses coupled shear `q += p` (`addCol "field.mind_p"`) to `q += negKernel (addCol "field.mind_p")`!
    3. REJECTS direct `.world` target (`E8001`), sneaky world-reading RHS (`E8001`),
       sneaky `.parReduce` (`E8001`), sneaky `.coldSlabRead` world `blockIdx` (`E8001`),
       AND forged `ColRef` claiming `.agent` on a `.world` field (`E8001`)!
    4. REJECTS `offlineDistill` in runtime `dynamics` (`E8002`)! -/
theorem witness_parAD_blanket_and_65k_constant_mem :
    (match adTransformParIR witnessAdMindP "loss" (.agentInternal "Agent") true 1,
           adTransformParIR witnessAdMindP "loss" (.agentInternal "Agent") true 10000 with
     | .ok ad1, .ok ad2 =>
         adAuxMemoryBytes ad1 == adAuxMemoryBytes ad2 &&
         ad1.adjointStmts.length == 2 &&
         ad1.linearAdjoints == [(.selfAdjointFwht, "field.mind_q", "field.mind_q")] &&
         checkRevStmtsNeg7 ad1.adjointStmts
     | _, _ => false) = true ∧
    (adTransformParIR witnessAdMindP "missing" .offlineDistill false 1).isOk = false ∧
    (adTransformParIR {witnessAdMindP with stmts := [.parTopK (.fin 2) 1 witnessAdAgentCol witnessAdAgentCol]}
      "loss" .offlineDistill false 1).isOk = false ∧
    checkRevCoupledAddCol (reverseParStmt (.parShear (.fin 65536) none witnessAdAgentCol .addEq (.addCol "field.mind_p" .i32))) = true ∧
    (match adTransformParIR witnessAdWorldP "loss" (.agentInternal "Agent") true 1 with
     | .error d => d.code == "E8001" | .ok _ => false) = true ∧
    (match adTransformParIR witnessAdSneakyWorldRhsP "loss" (.agentInternal "Agent") true 1 with
     | .error d => d.code == "E8001" | .ok _ => false) = true ∧
    (match adTransformParIR witnessAdSneakyReduceP "loss" (.agentInternal "Agent") true 1 with
     | .error d => d.code == "E8001" | .ok _ => false) = true ∧
    (match adTransformParIR witnessAdSneakyColdSlabP "loss" (.agentInternal "Agent") true 1 with
     | .error d => d.code == "E8001" | .ok _ => false) = true ∧
    (match adTransformParIR witnessAdForgedColRefP "loss" (.agentInternal "Agent") true 1 with
     | .error d => d.code == "E8001" | .ok _ => false) = true ∧
    (match adTransformParIR witnessAdMindP "loss" .offlineDistill true 1 with
     | .error d => d.code == "E8002" | .ok _ => false) = true ∧
    (match adTransformParIR witnessAdWorldP "distill_loss" .offlineDistill false 1 with
     | .ok ad => adAuxMemoryBytes ad == 8 | .error _ => false) = true := by decide

end WrelaVerify
