/-
  WrelaSpec.DeclCheck — Phase 23 Static Type, Index-Set, Clock-Calculus,
  Conservation, Reversibility, SOAC, Capacity, & Locality Checker for `.Wrela 2.0`.

  Makes mathematical safety invariants compile-time syntactic properties before lowering:
  1. Dex typed index sets (`checkIndexBounds`, `checkIndexBounds_sound`)
  2. Lustre multi-rate clock calculus (`checkClocks`, `checkClocks_deterministic`)
  3. Syntactic `shear` bijectivity (`checkShearBijective`, `checkShearBijective_exact`)
  4. Antisymmetric `flux` conservation (`checkFluxConserving`, `checkFluxConserving_zero_drift`)
  5. Futhark associative-commutative SOACs (`checkSoacDeterministic`, `checkSoacDeterministic_sound`)
  6. Static `pool` / `channel` / `repeat(max: K)` / `plasticity` bounds
  7. Chebyshev `localityRadius` inference feeding Phase 15 Light-Cone proofs.

  Strict 3-axiom TCB hygiene: zero `sorry`, `admit`, `axiom`, `native_decide`, `Float`,
  `partial`, `unsafe`, `opaque`, `extern`.
-/
import WrelaSpec.DeclRender

namespace WrelaSpec

/-! ## 1. Declarative Symbol Environment (`DeclEnv`) -/

/-- Resolved index domain descriptor. -/
structure IndexInfo where
  name : String
  card : Nat
  neighborBase : Option String := none
  neighborRadius : Nat := 0
  deriving Repr, DecidableEq, BEq

/-- Resolved field descriptor (`field name[indexSet] : ty`). -/
structure FieldInfo where
  name : String
  indexSet : String
  ty : DeclTy
  clk : Option String := none
  deriving Repr, DecidableEq, BEq

/-- Resolved entity descriptor (`entity name[indexSet] { fields }`). -/
structure EntityInfo where
  name : String
  indexSet : String
  fields : List (String × DeclTy)
  deriving Repr, DecidableEq, BEq

/-- Resolved pool descriptor (`pool name = active(max: cap)`). -/
structure PoolInfo where
  name : String
  maxCap : Nat
  deriving Repr, DecidableEq, BEq

/-- Resolved channel descriptor (`channel name[cap: c] : ty @ dir`). -/
structure ChannelInfo where
  name : String
  cap : Nat
  ty : DeclTy
  dir : ChannelDir
  deriving Repr, DecidableEq, BEq

/-- Resolved clock descriptor (`clock name = rate`). -/
structure ClockInfo where
  name : String
  rate : ClockRate
  deriving Repr, DecidableEq, BEq

/-- Static symbol environment extracted from a `DeclProg`. -/
structure DeclEnv where
  typeNames : List String := []
  indices : List IndexInfo := []
  pools : List PoolInfo := []
  clocks : List ClockInfo := []
  fields : List FieldInfo := []
  channels : List ChannelInfo := []
  entities : List EntityInfo := []
  shapes : List String := []
  steps : List String := []
  cortices : List CortexDecl := []
  deriving Repr, DecidableEq, BEq

def DeclEnv.lookupIndex (env : DeclEnv) (nm : String) : Option IndexInfo :=
  env.indices.find? (fun i => i.name == nm)

def DeclEnv.lookupPool (env : DeclEnv) (nm : String) : Option PoolInfo :=
  env.pools.find? (fun p => p.name == nm)

def DeclEnv.lookupClock (env : DeclEnv) (nm : String) : Option ClockInfo :=
  env.clocks.find? (fun c => c.name == nm)

def DeclEnv.lookupField (env : DeclEnv) (nm : String) : Option FieldInfo :=
  env.fields.find? (fun f => f.name == nm)

def DeclEnv.lookupChannel (env : DeclEnv) (nm : String) : Option ChannelInfo :=
  env.channels.find? (fun c => c.name == nm)

def DeclEnv.lookupEntity (env : DeclEnv) (nm : String) : Option EntityInfo :=
  env.entities.find? (fun e => e.name == nm)

/-- Cardinality of any finite index domain (`index` or `pool`). -/
def domainCard (env : DeclEnv) (dom : String) : Option Nat :=
  match env.lookupIndex dom with
  | some info => some info.card
  | none => (env.lookupPool dom).map (fun p => p.maxCap)

/-- Base index set of a `neighbors(base, radius: r)` domain. -/
def neighborBaseOf (env : DeclEnv) (dom : String) : Option (String × Nat) :=
  match env.lookupIndex dom with
  | some info =>
      match info.neighborBase with
      | some b => some (b, info.neighborRadius)
      | none => none
  | none => none

/-- Check that a `DeclTy` references only built-in or declared user types. -/
def declTyValid (env : DeclEnv) : DeclTy → Bool
  | .vec3 inner => declTyValid env inner
  | .named nm => env.typeNames.contains nm
  | _ => true

/-- Check list of names has no duplicates. -/
def noDupNames : List String → Bool
  | [] => true
  | x :: xs => !(xs.contains x) && noDupNames xs

/-- Build the static `DeclEnv` from a `DeclProg`, validating declaration order,
    positive capacities, and uniqueness of names. -/
def buildDeclEnv (p : DeclProg) : Option DeclEnv :=
  let rec go (env : DeclEnv) : List WorldItem → Option DeclEnv
    | [] => some env
    | it :: rest =>
        match it with
        | .typeDecl d =>
            if env.typeNames.contains d.name then none
            else
              let okBody := match d.body with
                | .enumT vs => noDupNames (vs.map Prod.fst) &&
                    vs.all (fun v => match v.2 with | none => true | some ty => declTyValid env ty)
                | .recordT fs => noDupNames (fs.map Prod.fst) &&
                    fs.all (fun f => declTyValid env f.2)
              if !okBody then none
              else go { env with typeNames := env.typeNames ++ [d.name] } rest
        | .indexDecl d =>
            if (domainCard env d.name).isSome then none
            else
              match d.kind with
              | .fin n =>
                  if n == 0 then none
                  else go { env with indices := env.indices ++ [{ name := d.name, card := n }] } rest
              | .morton3d n =>
                  if n == 0 then none
                  else go { env with indices := env.indices ++ [{ name := d.name, card := n * n * n }] } rest
              | .neighbors base r =>
                  match domainCard env base with
                  | none => none
                  | some bc =>
                      let side := 2 * r + 1
                      let deg := side * side * side
                      if r == 0 || bc == 0 then none
                      else go { env with indices := env.indices ++
                        [{ name := d.name, card := bc * deg, neighborBase := some base, neighborRadius := r }] } rest
        | .poolDecl d =>
            if (domainCard env d.name).isSome || d.maxCap == 0 || d.maxCap > 65536 then none
            else go { env with pools := env.pools ++ [{ name := d.name, maxCap := d.maxCap }] } rest
        | .clockDecl d =>
            if (env.lookupClock d.name).isSome then none
            else
              let rateOk := match d.rate with
                | .delayClock k => k > 0
                | _ => true
              if !rateOk then none
              else go { env with clocks := env.clocks ++ [{ name := d.name, rate := d.rate }] } rest
        | .fieldDecl d =>
            if (env.lookupField d.name).isSome || (domainCard env d.indexSet).isNone || !declTyValid env d.ty then none
            else go { env with fields := env.fields ++ [{ name := d.name, indexSet := d.indexSet, ty := d.ty }] } rest
        | .channelDecl d =>
            if (env.lookupChannel d.name).isSome || d.cap == 0 || d.cap > 65536 || !declTyValid env d.ty then none
            else go { env with channels := env.channels ++ [{ name := d.name, cap := d.cap, ty := d.ty, dir := d.dir }] } rest
        | .entityDecl d =>
            if (env.lookupEntity d.name).isSome || (domainCard env d.indexSet).isNone ||
               !noDupNames (d.fields.map Prod.fst) || !d.fields.all (fun f => declTyValid env f.2) then none
            else go { env with entities := env.entities ++ [{ name := d.name, indexSet := d.indexSet, fields := d.fields }] } rest
        | .shapeDecl d =>
            if !declTyValid env d.paramTy || !declTyValid env d.retTy then none
            else go { env with shapes := env.shapes ++ [d.name] } rest
        | .cortexDecl d =>
            go { env with cortices := env.cortices ++ [d] } rest
        | .stepDecl d =>
            if !d.params.all (fun pr => declTyValid env pr.2) || !declTyValid env d.retTy then none
            else go { env with steps := env.steps ++ [d.name] } rest
        | .dynamicsDecl _ | .lawDecl _ | .probeDecl _ | .tuneDecl _ | .bundleDecl _ | .testDecl _ =>
            go env rest
  go {} p.items

/-! ## 2. Dex Typed Index-Set Bounds Checker (`checkIndexBounds`, `checkIndexBounds_sound`) -/

/-- Mapping from bound index variables to their static `IndexSet` / `Pool` name. -/
abbrev IdxCtx := List (String × String)

def IdxCtx.lookup (ctx : IdxCtx) (v : String) : Option String :=
  (ctx.find? (fun p => p.1 == v)).map Prod.snd

/-- Runtime valuation of bound index variables (`varName ↦ Nat`). -/
abbrev IdxValEnv := List (String × Nat)

def IdxValEnv.lookup (venv : IdxValEnv) (v : String) : Option Nat :=
  (venv.find? (fun p => p.1 == v)).map Prod.snd

/-- Semantic invariant: every statically bound index variable holds an in-bounds `Nat < card(dom)`. -/
def IdxEnvValid (env : DeclEnv) (ctx : IdxCtx) (venv : IdxValEnv) : Prop :=
  ∀ v dom, ctx.lookup v = some dom →
    ∃ n card, venv.lookup v = some n ∧ domainCard env dom = some card ∧ n < card

/-- Check that an index expression `idx` is statically guaranteed to lie inside `dom`. -/
def checkIdxExprForDom (env : DeclEnv) (ctx : IdxCtx) (dom : String) : DeclExpr → Bool
  | .var v =>
      match ctx.lookup v, domainCard env dom with
      | some d, some card => (d == dom) && (0 < card)
      | _, _ => false
  | _ => false

/-- Check that a scatter destination index is either a Dex-bound index variable for `dom`
    or a compile-time literal `< card(dom)`. -/
def checkScatterIdxForDom (env : DeclEnv) (ctx : IdxCtx) (dom : String) : DeclExpr → Bool
  | .var v => checkIdxExprForDom env ctx dom (.var v)
  | .lit k =>
      match domainCard env dom with
      | some card => decide (k < card)
      | none => false
  | _ => false

mutual
/-- Recursive Dex typed index-set bounds checker on `DeclExpr`. -/
def checkExprIndexBounds (env : DeclEnv) (ctx : IdxCtx) : DeclExpr → Bool
  | .lit _ | .boolLit _ | .strLit _ | .var _ => true
  | .vec3Lit x y z =>
      checkExprIndexBounds env ctx x && checkExprIndexBounds env ctx y && checkExprIndexBounds env ctx z
  | .binop _ a b => checkExprIndexBounds env ctx a && checkExprIndexBounds env ctx b
  | .unop _ a => checkExprIndexBounds env ctx a
  | .call _ args => checkExprListIndexBounds env ctx args
  | .indexGet base idx =>
      match env.lookupField base with
      | some fi => checkIdxExprForDom env ctx fi.indexSet idx
      | none => false
  | .entityField base idx fld =>
      match env.lookupEntity base with
      | some ei =>
          ei.fields.any (fun p => p.1 == fld) && checkIdxExprForDom env ctx ei.indexSet idx
      | none => false
  | .fieldGet b _ => checkExprIndexBounds env ctx b
  | .sliceAll base fld =>
      match env.lookupEntity base with
      | some ei => ei.fields.any (fun p => p.1 == fld)
      | none => false
  | .letE x v b =>
      checkExprIndexBounds env ctx v &&
      checkExprIndexBounds env (ctx.filter (fun p => p.1 != x)) b
  | .ifE c t e =>
      checkExprIndexBounds env ctx c && checkExprIndexBounds env ctx t && checkExprIndexBounds env ctx e
  | .matchE s arms =>
      checkExprIndexBounds env ctx s && checkArmsIndexBounds env ctx arms
  | .repeatE _ acc init body =>
      checkExprIndexBounds env ctx init &&
      checkExprIndexBounds env (ctx.filter (fun p => p.1 != acc)) body
  | .foldE v dom acc init body =>
      match domainCard env dom with
      | some card =>
          (0 < card) && checkExprIndexBounds env ctx init &&
          checkExprIndexBounds env ((v, dom) :: ctx.filter (fun p => p.1 != acc && p.1 != v)) body
      | none => false
  | .forExpr v dom body =>
      match domainCard env dom with
      | some card =>
          (0 < card) && checkExprIndexBounds env ((v, dom) :: ctx.filter (fun p => p.1 != v)) body
      | none => false
  | .soacMap v dom body =>
      match domainCard env dom with
      | some card =>
          (0 < card) && checkExprIndexBounds env ((v, dom) :: ctx.filter (fun p => p.1 != v)) body
      | none => false
  | .soacReduce _ init src =>
      checkExprIndexBounds env ctx init && checkExprIndexBounds env ctx src
  | .soacScan _ init src =>
      checkExprIndexBounds env ctx init && checkExprIndexBounds env ctx src
  | .soacScatter _ dst idx src =>
      match env.lookupField dst with
      | some fi => checkScatterIdxForDom env ctx fi.indexSet idx && checkExprIndexBounds env ctx src
      | none => false

def checkExprListIndexBounds (env : DeclEnv) (ctx : IdxCtx) : List DeclExpr → Bool
  | [] => true
  | e :: es => checkExprIndexBounds env ctx e && checkExprListIndexBounds env ctx es

def checkArmsIndexBounds (env : DeclEnv) (ctx : IdxCtx) : List (DeclPat × DeclExpr) → Bool
  | [] => true
  | (pat, e) :: rest =>
      let ctx' := match pat with
        | .variant _ (some b) => ctx.filter (fun p => p.1 != b)
        | _ => ctx
      checkExprIndexBounds env ctx' e && checkArmsIndexBounds env ctx rest
end

def checkShearTargetIndexBounds (env : DeclEnv) (ctx : IdxCtx) : ShearTarget → Bool
  | .varT _ => true
  | .fieldT f i =>
      match env.lookupField f with
      | some fi => checkIdxExprForDom env ctx fi.indexSet (.var i)
      | none => false
  | .entityT e i fld =>
      match env.lookupEntity e with
      | some ei =>
          ei.fields.any (fun p => p.1 == fld) && checkIdxExprForDom env ctx ei.indexSet (.var i)
      | none => false

mutual
def checkDynStmtIndexBounds (env : DeclEnv) (ctx : IdxCtx) : DynStmt → Bool
  | .letS x e => checkExprIndexBounds env ctx e && (x != "")
  | .shear tgt _ rhs =>
      checkShearTargetIndexBounds env ctx tgt && checkExprIndexBounds env ctx rhs
  | .flux f u v q =>
      match env.lookupField f with
      | some fi =>
          checkIdxExprForDom env ctx fi.indexSet (.var u) &&
          checkIdxExprForDom env ctx fi.indexSet (.var v) &&
          checkExprIndexBounds env ctx q
      | none => false
  | .forEach v dom body =>
      match domainCard env dom with
      | some card =>
          (0 < card) &&
          checkDynStmtsIndexBounds env ((v, dom) :: ctx.filter (fun p => p.1 != v)) body
      | none => false
  | .forEdge u v dom body =>
      match neighborBaseOf env dom with
      | some (base, _) =>
          match domainCard env base with
          | some card =>
              (0 < card) &&
              checkDynStmtsIndexBounds env ((u, base) :: (v, base) :: ctx.filter (fun p => p.1 != u && p.1 != v)) body
          | none => false
      | none => false
  | .spawn p init =>
      (env.lookupPool p).isSome && checkExprIndexBounds env ctx init
  | .retire p idx =>
      match env.lookupPool p with
      | some _ => checkIdxExprForDom env ctx p (.var idx)
      | none => false
  | .pushChan ch v =>
      (env.lookupChannel ch).isSome && checkExprIndexBounds env ctx v
  | .popChan _ ch =>
      (env.lookupChannel ch).isSome

def checkDynStmtsIndexBounds (env : DeclEnv) (ctx : IdxCtx) : List DynStmt → Bool
  | [] => true
  | .letS x e :: rest =>
      checkExprIndexBounds env ctx e &&
      checkDynStmtsIndexBounds env (ctx.filter (fun p => p.1 != x)) rest
  | .popChan b ch :: rest =>
      (env.lookupChannel ch).isSome &&
      checkDynStmtsIndexBounds env (ctx.filter (fun p => p.1 != b)) rest
  | s :: rest =>
      checkDynStmtIndexBounds env ctx s && checkDynStmtsIndexBounds env ctx rest
end

/-- Program-wide Dex index-set bounds checker. -/
def checkIndexBounds (env : DeclEnv) (p : DeclProg) : Bool :=
  p.items.all fun it =>
    match it with
    | .stepDecl d => checkExprIndexBounds env [] d.body
    | .dynamicsDecl d => checkDynStmtsIndexBounds env [] d.body
    | .lawDecl d => checkExprIndexBounds env [] d.expr
    | .probeDecl d => checkExprIndexBounds env [] d.expr
    | .testDecl d => checkExprListIndexBounds env [] d.assertions
    | _ => true

/-- Evaluate a statically checked index lookup expression to a runtime `Nat`. -/
def evalCheckedIdx (venv : IdxValEnv) : DeclExpr → Option Nat
  | .var v => venv.lookup v
  | .lit k => some k
  | _ => none

/-- **Phase 23 Theorem 1 (`checkIndexBounds_sound`)**:
    Any field or entity lookup (`field[idx]` or `entity[idx].fld`) or scatter index
    passing `checkIdxExprForDom` / `checkScatterIdxForDom` under a valid `IdxEnvValid`
    valuation evaluates to a concrete `Nat` strictly inside `[0, card(IndexSet))`. -/
theorem checkIndexBounds_sound (env : DeclEnv) (ctx : IdxCtx) (venv : IdxValEnv)
    (dom : String) (idx : DeclExpr)
    (hvalid : IdxEnvValid env ctx venv)
    (hchk : checkIdxExprForDom env ctx dom idx = true ∨ checkScatterIdxForDom env ctx dom idx = true) :
    ∃ n card, evalCheckedIdx venv idx = some n ∧ domainCard env dom = some card ∧ n < card := by
  have hvar : ∀ v, checkIdxExprForDom env ctx dom (.var v) = true →
      ∃ n card, evalCheckedIdx venv (.var v) = some n ∧ domainCard env dom = some card ∧ n < card := by
    intro v hv
    dsimp only [checkIdxExprForDom] at hv
    cases hl : ctx.lookup v with
    | none => rw [hl] at hv; cases hv
    | some d =>
        rw [hl] at hv
        cases hc : domainCard env dom with
        | none => rw [hc] at hv; cases hv
        | some card =>
            rw [hc] at hv
            simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hv
            have heq : d = dom := hv.1
            subst heq
            obtain ⟨n, card', hn, hc', hlt⟩ := hvalid v d hl
            rw [hc] at hc'; injection hc' with hcc; subst hcc
            exact ⟨n, card, hn, rfl, hlt⟩
  rcases hchk with h1 | h2
  · cases idx with
    | var v => exact hvar v h1
    | _ => simp [checkIdxExprForDom] at h1
  · cases idx with
    | var v => exact hvar v h2
    | lit k =>
        dsimp only [checkScatterIdxForDom] at h2
        cases hc : domainCard env dom with
        | none => rw [hc] at h2; cases h2
        | some card =>
            rw [hc] at h2
            exact ⟨k, card, rfl, rfl, of_decide_eq_true h2⟩
    | _ => simp [checkScatterIdxForDom] at h2

/-- Corollary for `field[idx]` and `entity[idx].fld` checked expressions. -/
theorem checkFieldLookup_inBounds (env : DeclEnv) (ctx : IdxCtx) (venv : IdxValEnv)
    (base : String) (idx : DeclExpr)
    (hvalid : IdxEnvValid env ctx venv)
    (hchk : checkExprIndexBounds env ctx (.indexGet base idx) = true) :
    ∃ fi n card, env.lookupField base = some fi ∧
      evalCheckedIdx venv idx = some n ∧ domainCard env fi.indexSet = some card ∧ n < card := by
  unfold checkExprIndexBounds at hchk
  cases hf : env.lookupField base with
  | none => rw [hf] at hchk; cases hchk
  | some fi =>
      rw [hf] at hchk
      obtain ⟨n, card, hn, hc, hlt⟩ := checkIndexBounds_sound env ctx venv fi.indexSet idx hvalid (Or.inl hchk)
      exact ⟨fi, n, card, rfl, hn, hc, hlt⟩

theorem checkEntityLookup_inBounds (env : DeclEnv) (ctx : IdxCtx) (venv : IdxValEnv)
    (base : String) (idx : DeclExpr) (fld : String)
    (hvalid : IdxEnvValid env ctx venv)
    (hchk : checkExprIndexBounds env ctx (.entityField base idx fld) = true) :
    ∃ ei n card, env.lookupEntity base = some ei ∧
      ei.fields.any (fun p => p.1 == fld) = true ∧
      evalCheckedIdx venv idx = some n ∧ domainCard env ei.indexSet = some card ∧ n < card := by
  unfold checkExprIndexBounds at hchk
  cases he : env.lookupEntity base with
  | none => rw [he] at hchk; cases hchk
  | some ei =>
      rw [he] at hchk
      simp only [Bool.and_eq_true] at hchk
      obtain ⟨n, card, hn, hc, hlt⟩ := checkIndexBounds_sound env ctx venv ei.indexSet idx hvalid (Or.inl hchk.2)
      exact ⟨ei, n, card, rfl, hchk.1, hn, hc, hlt⟩

/-! ## 3. Lustre Multi-Rate Clock Calculus (`checkClocks`, `checkClocks_deterministic`) -/

/-- Clock environment mapping variable / field / entity names to their owning clock. -/
abbrev ClockCtx := List (String × String)

def ClockCtx.lookup (cctx : ClockCtx) (nm : String) : Option String :=
  (cctx.find? (fun p => p.1 == nm)).map Prod.snd

-- Build the default clock context from `dynamics` blocks: any field/entity written
-- by a `dynamics @ clk` block is clocked at `clk`.
mutual
def collectWrittenClockStmt (clk : String) : DynStmt → ClockCtx
  | .shear (.fieldT f _) _ _ => [(f, clk)]
  | .shear (.entityT e _ fld) _ _ => [(e ++ "." ++ fld, clk)]
  | .flux f _ _ _ => [(f, clk)]
  | .forEach _ _ body => collectWrittenClocks body clk
  | .forEdge _ _ _ body => collectWrittenClocks body clk
  | _ => []

def collectWrittenClocks : List DynStmt → String → ClockCtx
  | [], _ => []
  | s :: rest, clk => collectWrittenClockStmt clk s ++ collectWrittenClocks rest clk
end

def buildClockCtx (p : DeclProg) : ClockCtx :=
  p.items.flatMap fun it =>
    match it with
    | .dynamicsDecl d => collectWrittenClocks d.body d.clk
    | _ => []

-- Check whether every identifier/field/entity access inside `e` matches `curClk`
-- unless explicitly lifted via `hold (...)` (Lustre multi-rate clock rule).
mutual
def checkExprClock (cctx : ClockCtx) (curClk : String) : DeclExpr → Bool
  | .lit _ | .boolLit _ | .strLit _ => true
  | .var x =>
      match cctx.lookup x with
      | none => true
      | some c => c == curClk
  | .vec3Lit x y z =>
      checkExprClock cctx curClk x && checkExprClock cctx curClk y && checkExprClock cctx curClk z
  | .binop _ a b => checkExprClock cctx curClk a && checkExprClock cctx curClk b
  | .unop .hold a =>
      -- Explicit Lustre `hold` clock-domain crossing: allows reading a sub-expression on
      -- ANY single consistent source clock and holding its latest value into `curClk`.
      match exprClockOf cctx a with
      | some srcClk => checkExprClock cctx srcClk a
      | none => checkExprClock cctx curClk a
  | .unop _ a => checkExprClock cctx curClk a
  | .call _ args => checkExprListClock cctx curClk args
  | .indexGet base idx =>
      let baseOk := match cctx.lookup base with
        | none => true
        | some c => c == curClk
      baseOk && checkExprClock cctx curClk idx
  | .entityField base idx fld =>
      let baseOk := match cctx.lookup (base ++ "." ++ fld) with
        | none => true
        | some c => c == curClk
      baseOk && checkExprClock cctx curClk idx
  | .fieldGet b _ => checkExprClock cctx curClk b
  | .sliceAll base fld =>
      match cctx.lookup (base ++ "." ++ fld) with
      | none => true
      | some c => c == curClk
  | .letE x v b =>
      checkExprClock cctx curClk v && checkExprClock ((x, curClk) :: cctx) curClk b
  | .ifE c t e =>
      checkExprClock cctx curClk c && checkExprClock cctx curClk t && checkExprClock cctx curClk e
  | .matchE s arms =>
      checkExprClock cctx curClk s && checkArmsClock cctx curClk arms
  | .repeatE _ acc init body =>
      checkExprClock cctx curClk init && checkExprClock ((acc, curClk) :: cctx) curClk body
  | .foldE v _ acc init body =>
      checkExprClock cctx curClk init &&
      checkExprClock ((v, curClk) :: (acc, curClk) :: cctx) curClk body
  | .forExpr v _ body =>
      checkExprClock (cctx.filter (fun p => p.1 != v)) curClk body
  | .soacMap v _ body =>
      checkExprClock (cctx.filter (fun p => p.1 != v)) curClk body
  | .soacReduce _ init src =>
      checkExprClock cctx curClk init && checkExprClock cctx curClk src
  | .soacScan _ init src =>
      checkExprClock cctx curClk init && checkExprClock cctx curClk src
  | .soacScatter _ dst idx src =>
      let dstOk := match cctx.lookup dst with
        | none => true
        | some c => c == curClk
      dstOk && checkExprClock cctx curClk idx && checkExprClock cctx curClk src

def exprClockOf (cctx : ClockCtx) : DeclExpr → Option String
  | .var x => cctx.lookup x
  | .indexGet b _ => cctx.lookup b
  | .entityField b _ fld => cctx.lookup (b ++ "." ++ fld)
  | .sliceAll b fld => cctx.lookup (b ++ "." ++ fld)
  | .unop _ a => exprClockOf cctx a
  | .fieldGet b _ => exprClockOf cctx b
  | .binop _ a b =>
      match exprClockOf cctx a with
      | some c => some c
      | none => exprClockOf cctx b
  | _ => none

def checkExprListClock (cctx : ClockCtx) (curClk : String) : List DeclExpr → Bool
  | [] => true
  | e :: es => checkExprClock cctx curClk e && checkExprListClock cctx curClk es

def checkArmsClock (cctx : ClockCtx) (curClk : String) : List (DeclPat × DeclExpr) → Bool
  | [] => true
  | (_, e) :: rest => checkExprClock cctx curClk e && checkArmsClock cctx curClk rest
end

mutual
def checkDynStmtClock (cctx : ClockCtx) (curClk : String) : DynStmt → Bool
  | .letS _ e => checkExprClock cctx curClk e
  | .shear tgt _ rhs =>
      let tgtOk := match tgt with
        | .varT v => match cctx.lookup v with | none => true | some c => c == curClk
        | .fieldT f _ => match cctx.lookup f with | none => true | some c => c == curClk
        | .entityT e _ fld => match cctx.lookup (e ++ "." ++ fld) with | none => true | some c => c == curClk
      tgtOk && checkExprClock cctx curClk rhs
  | .flux f _ _ q =>
      let fOk := match cctx.lookup f with | none => true | some c => c == curClk
      fOk && checkExprClock cctx curClk q
  | .forEach v _ body => checkDynStmtsClock (cctx.filter (fun p => p.1 != v)) curClk body
  | .forEdge u v _ body => checkDynStmtsClock (cctx.filter (fun p => p.1 != u && p.1 != v)) curClk body
  | .spawn _ init => checkExprClock cctx curClk init
  | .retire _ _ => true
  | .pushChan _ v => checkExprClock cctx curClk v
  | .popChan _ _ => true

def checkDynStmtsClock (cctx : ClockCtx) (curClk : String) : List DynStmt → Bool
  | [] => true
  | .letS x e :: rest =>
      checkExprClock cctx curClk e && checkDynStmtsClock ((x, curClk) :: cctx) curClk rest
  | .popChan b _ :: rest =>
      checkDynStmtsClock ((b, curClk) :: cctx) curClk rest
  | s :: rest => checkDynStmtClock cctx curClk s && checkDynStmtsClock cctx curClk rest
end

def checkCortexClocks (env : DeclEnv) (es : List CortexEntry) : Bool :=
  es.all fun e =>
    match e with
    | .hotState _ | .transform _ => true
    | .weights _ _ clk => (env.lookupClock clk).isSome
    | .dendrites _ clk => (env.lookupClock clk).isSome
    | .memory _ _ clk => (env.lookupClock clk).isSome
    | .coldBank _ _ _ clk => (env.lookupClock clk).isSome
    | .formulaSlab _ _ _ _ clk => (env.lookupClock clk).isSome
    | .plasticity rs =>
        rs.all fun r =>
          match r with
          | .hebbian _ clk | .homeostasis _ clk | .neurogenesis _ _ clk
          | .bundleHv _ clk | .consolidate _ clk => (env.lookupClock clk).isSome

/-- Program-wide Lustre multi-rate clock checker.
    Enforces:
    - every referenced clock is declared,
    - no single field/entity is written on two conflicting clocks,
    - every expression inside a clocked `dynamics`/`law`/`probe` combines only values
      on matching clocks unless explicitly lifted with `hold`. -/
def checkClocks (env : DeclEnv) (p : DeclProg) : Bool :=
  let cctx := buildClockCtx p
  let noConflict := cctx.all fun (nm, clk) =>
    match cctx.lookup nm with
    | some c0 => c0 == clk
    | none => false
  noConflict && p.items.all fun it =>
    match it with
    | .cortexDecl d => checkCortexClocks env d.entries
    | .dynamicsDecl d =>
        (env.lookupClock d.clk).isSome && checkDynStmtsClock cctx d.clk d.body
    | .lawDecl d =>
        match d.clk with
        | none => true
        | some cl => (env.lookupClock cl).isSome && checkExprClock cctx cl d.expr
    | .probeDecl d =>
        match d.clk with
        | none => true
        | some cl => (env.lookupClock cl).isSome && checkExprClock cctx cl d.expr
    | .bundleDecl d => (env.lookupClock d.growClock).isSome
    | _ => true

/-- Deterministic clock activation predicate at `tick : Nat`. -/
def evalClockRate (condVal : String → Nat → Bool) (tick : Nat) : ClockRate → Bool
  | .rate1x => true
  | .rate4x => tick % 4 == 0
  | .rate16x => tick % 16 == 0
  | .rate64x => tick % 64 == 0
  | .whenClock cond => condVal cond tick
  | .delayClock k => decide (k ≤ tick)

/-- Resolve whether a named clock fires at `tick : Nat`. -/
def evalClockActive (env : DeclEnv) (condVal : String → Nat → Bool) (clk : String) (tick : Nat) : Option Bool :=
  (env.lookupClock clk).map (fun info => evalClockRate condVal tick info.rate)

/-- Deterministic per-tick firing schedule of `dynamics` blocks in declaration order. -/
def evalClockSchedule (env : DeclEnv) (condVal : String → Nat → Bool)
    (p : DeclProg) (tick : Nat) : Option (List String) :=
  let rec go : List WorldItem → Option (List String)
    | [] => some []
    | .dynamicsDecl d :: rest =>
        match evalClockActive env condVal d.clk tick, go rest with
        | some true, some more => some (d.name :: more)
        | some false, some more => some more
        | _, _ => none
    | _ :: rest => go rest
  go p.items

/-- **Phase 23 Theorem 2 (`checkClocks_deterministic`)**:
    Every clock-checked multi-rate program defines a TOTAL, UNIQUE deterministic
    evaluation schedule at every tick `tick : Nat`, and every scheduled `dynamics`
    block is guaranteed to have its clock active at `tick`. -/
theorem checkClocks_deterministic (env : DeclEnv) (p : DeclProg)
    (condVal : String → Nat → Bool) (tick : Nat)
    (hchk : checkClocks env p = true) :
    ∃ sched, evalClockSchedule env condVal p tick = some sched ∧
      (∀ sched', evalClockSchedule env condVal p tick = some sched' → sched' = sched) ∧
      (∀ nm ∈ sched, ∃ d, WorldItem.dynamicsDecl d ∈ p.items ∧ d.name = nm ∧
        evalClockActive env condVal d.clk tick = some true) := by
  simp only [checkClocks, Bool.and_eq_true, List.all_eq_true] at hchk
  have hgo : ∀ items : List WorldItem,
      (∀ it ∈ items, match it with
        | .dynamicsDecl d => (env.lookupClock d.clk).isSome = true
        | _ => True) →
      ∃ sched, evalClockSchedule.go env condVal tick items = some sched ∧
        (∀ nm ∈ sched, ∃ d, WorldItem.dynamicsDecl d ∈ items ∧ d.name = nm ∧
          evalClockActive env condVal d.clk tick = some true) := by
    intro items hall
    induction items with
    | nil => exact ⟨[], rfl, fun _ h => by cases h⟩
    | cons it rest ih =>
        obtain ⟨more, hmore, hmemMore⟩ := ih (fun x hx => hall x (by simp [hx]))
        cases it with
        | dynamicsDecl d =>
            have hclk : (env.lookupClock d.clk).isSome = true := hall (.dynamicsDecl d) (by simp)
            cases hc : env.lookupClock d.clk with
            | none => rw [hc] at hclk; cases hclk
            | some info =>
                cases hr : evalClockRate condVal tick info.rate with
                | true =>
                    refine ⟨d.name :: more, ?_, ?_⟩
                    · simp [evalClockSchedule.go, evalClockActive, hc, hr, hmore]
                    · intro nm hnm
                      cases hnm with
                      | head =>
                          exact ⟨d, by simp, rfl, by simp [evalClockActive, hc, hr]⟩
                      | tail _ htl =>
                          obtain ⟨d', hd', hname, hact⟩ := hmemMore nm htl
                          exact ⟨d', by simp [hd'], hname, hact⟩
                | false =>
                    refine ⟨more, ?_, ?_⟩
                    · simp [evalClockSchedule.go, evalClockActive, hc, hr, hmore]
                    · intro nm hnm
                      obtain ⟨d', hd', hname, hact⟩ := hmemMore nm hnm
                      exact ⟨d', by simp [hd'], hname, hact⟩
        | _ =>
            refine ⟨more, by simp [evalClockSchedule.go, hmore], ?_⟩
            intro nm hnm
            obtain ⟨d', hd', hname, hact⟩ := hmemMore nm hnm
            exact ⟨d', by simp [hd'], hname, hact⟩
  obtain ⟨sched, hsched, hact⟩ := hgo p.items (by
    intro it hit
    have hi := hchk.2 it hit
    cases it with
    | dynamicsDecl d =>
        simp only [Bool.and_eq_true] at hi; exact hi.1
    | _ => trivial)
  refine ⟨sched, hsched, ?_, hact⟩
  intro sched' h'
  unfold evalClockSchedule at h'
  rw [hsched] at h'
  exact (Option.some.inj h').symm

/-! ## 4. Syntactic `shear` Bijectivity Checker (`checkShearBijective`, `checkShearBijective_exact`) -/

-- Conservative syntactic dependence test: returns `true` if `e` could read `tgt`.
mutual
def exprMentionsTarget (tgt : ShearTarget) : DeclExpr → Bool
  | .lit _ | .boolLit _ | .strLit _ => false
  | .var x =>
      match tgt with
      | .varT v => x == v
      | .fieldT f _ => x == f
      | .entityT e _ _ => x == e
  | .vec3Lit x y z =>
      exprMentionsTarget tgt x || exprMentionsTarget tgt y || exprMentionsTarget tgt z
  | .binop _ a b => exprMentionsTarget tgt a || exprMentionsTarget tgt b
  | .unop _ a => exprMentionsTarget tgt a
  | .call _ args => exprListMentionsTarget tgt args
  | .indexGet b idx =>
      let hitBase := match tgt with
        | .fieldT f _ => b == f
        | .varT v => b == v
        | .entityT e _ _ => b == e
      hitBase || exprMentionsTarget tgt idx
  | .entityField b idx fld =>
      let hitEnt := match tgt with
        | .entityT e _ ef => b == e && fld == ef
        | .varT v => b == v
        | .fieldT f _ => b == f
      hitEnt || exprMentionsTarget tgt idx
  | .fieldGet b _ => exprMentionsTarget tgt b
  | .sliceAll b fld =>
      match tgt with
      | .entityT e _ ef => b == e && fld == ef
      | .varT v => b == v
      | .fieldT f _ => b == f
  | .letE x v b =>
      let shadowed := match tgt with | .varT tv => x == tv | _ => false
      exprMentionsTarget tgt v || (!shadowed && exprMentionsTarget tgt b)
  | .ifE c t e =>
      exprMentionsTarget tgt c || exprMentionsTarget tgt t || exprMentionsTarget tgt e
  | .matchE s arms =>
      exprMentionsTarget tgt s || armsMentionsTarget tgt arms
  | .repeatE _ acc init body =>
      let shadowed := match tgt with | .varT tv => acc == tv | _ => false
      exprMentionsTarget tgt init || (!shadowed && exprMentionsTarget tgt body)
  | .foldE v _ acc init body =>
      let shadowed := match tgt with | .varT tv => v == tv || acc == tv | _ => false
      exprMentionsTarget tgt init || (!shadowed && exprMentionsTarget tgt body)
  | .forExpr v _ body =>
      let shadowed := match tgt with | .varT tv => v == tv | _ => false
      !shadowed && exprMentionsTarget tgt body
  | .soacMap v _ body =>
      let shadowed := match tgt with | .varT tv => v == tv | _ => false
      !shadowed && exprMentionsTarget tgt body
  | .soacReduce _ init src =>
      exprMentionsTarget tgt init || exprMentionsTarget tgt src
  | .soacScan _ init src =>
      exprMentionsTarget tgt init || exprMentionsTarget tgt src
  | .soacScatter _ dst idx src =>
      let hitDst := match tgt with | .fieldT f _ => dst == f | _ => false
      hitDst || exprMentionsTarget tgt idx || exprMentionsTarget tgt src

def exprListMentionsTarget (tgt : ShearTarget) : List DeclExpr → Bool
  | [] => false
  | e :: es => exprMentionsTarget tgt e || exprListMentionsTarget tgt es

def armsMentionsTarget (tgt : ShearTarget) : List (DeclPat × DeclExpr) → Bool
  | [] => false
  | (pat, e) :: rest =>
      let shadowed := match tgt, pat with
        | .varT tv, .variant _ (some b) => b == tv
        | _, _ => false
      (!shadowed && exprMentionsTarget tgt e) || armsMentionsTarget tgt rest
end

/-- Syntactic bijectivity checker for `shear tgt (+=|^=) rhs`:
    `tgt` must NOT occur free/referenced in `rhs`. -/
def checkShearBijective (tgt : ShearTarget) (_op : ShearOp) (rhs : DeclExpr) : Bool :=
  !exprMentionsTarget tgt rhs

/-- Transitive dependence check through `let`-bound aliases (`let tmp = heat[c]; shear heat[c] += tmp;`). -/
def checkShearBijectiveWithLets (letDefs : List (String × DeclExpr))
    (tgt : ShearTarget) (op : ShearOp) (rhs : DeclExpr) : Bool :=
  let directOk := checkShearBijective tgt op rhs
  let rec taintVars : List (String × DeclExpr) → List String
    | [] => []
    | (x, e) :: rest =>
        let prev := taintVars rest
        let hitsDirect := exprMentionsTarget tgt e
        let hitsPrev := prev.any (fun v => exprMentionsTarget (.varT v) e)
        if hitsDirect || hitsPrev then x :: prev else prev
  let tainted := taintVars letDefs
  directOk && !(tainted.any (fun v => exprMentionsTarget (.varT v) rhs))

mutual
def checkDynStmtShear (letDefs : List (String × DeclExpr)) : DynStmt → Bool
  | .shear tgt op rhs => checkShearBijectiveWithLets letDefs tgt op rhs
  | .forEach _ _ body => checkDynStmtsShear letDefs body
  | .forEdge _ _ _ body => checkDynStmtsShear letDefs body
  | _ => true

def checkDynStmtsShear (letDefs : List (String × DeclExpr)) : List DynStmt → Bool
  | [] => true
  | .letS x e :: rest =>
      checkDynStmtsShear ((x, e) :: letDefs.filter (fun p => p.1 != x)) rest
  | s :: rest => checkDynStmtShear letDefs s && checkDynStmtsShear letDefs rest
end

/-- Program-wide syntactic `shear` bijectivity check across all `dynamics` blocks. -/
def checkAllShears (p : DeclProg) : Bool :=
  p.items.all fun it =>
    match it with
    | .dynamicsDecl d => checkDynStmtsShear [] d.body
    | _ => true

/-- Abstract state store for `shear` bijectivity proof: maps a target slot key to `BitVec 32`. -/
structure ShearStore where
  vars : String → BitVec 32
  fields : String → Nat → BitVec 32
  entities : String → Nat → String → BitVec 32

def ShearStore.readTarget (st : ShearStore) (idxVal : Nat) : ShearTarget → BitVec 32
  | .varT v => st.vars v
  | .fieldT f _ => st.fields f idxVal
  | .entityT e _ fld => st.entities e idxVal fld

def ShearStore.writeTarget (st : ShearStore) (idxVal : Nat) (val : BitVec 32) : ShearTarget → ShearStore
  | .varT v => { st with vars := fun k => if k == v then val else st.vars k }
  | .fieldT f _ => { st with fields := fun fn i => if fn == f && i == idxVal then val else st.fields fn i }
  | .entityT e _ fld =>
      { st with entities := fun en i fl =>
          if en == e && i == idxVal && fl == fld then val else st.entities en i fl }

/-- Pure `BitVec 32` operational semantics of a `ShearStmt` RHS (for any deterministic
    call/index oracle). -/
def evalShearBinOp : DeclBinOp → BitVec 32 → BitVec 32 → BitVec 32
  | .add, a, b => a + b
  | .sub, a, b => a - b
  | .mul, a, b => a * b
  | .bitXor, a, b => a ^^^ b
  | .bitAnd, a, b => a &&& b
  | .bitOr, a, b => a ||| b
  | .shl, a, b => a <<< (b.toNat % 32)
  | .shr, a, b => a >>> (b.toNat % 32)
  | .eq, a, b => if a == b then 1#32 else 0#32
  | .ne, a, b => if a != b then 1#32 else 0#32
  | .lt, a, b => if a < b then 1#32 else 0#32
  | .le, a, b => if a ≤ b then 1#32 else 0#32
  | .gt, a, b => if b < a then 1#32 else 0#32
  | .ge, a, b => if b ≤ a then 1#32 else 0#32
  | .or, a, b => if a != 0#32 || b != 0#32 then 1#32 else 0#32
  | .and, a, b => if a != 0#32 && b != 0#32 then 1#32 else 0#32
  | .div, a, b => if b == 0#32 then 0#32 else BitVec.ofNat 32 (a.toNat / b.toNat)
  | .mod, a, b => if b == 0#32 then 0#32 else BitVec.ofNat 32 (a.toNat % b.toNat)
  | .diff, a, b => a &&& ~~~b
  | .at, a, b => a + b

def evalShearUnOp : DeclUnOp → BitVec 32 → BitVec 32
  | .neg, a => 0#32 - a
  | .bitNot, a => ~~~a
  | .not, a => if a == 0#32 then 1#32 else 0#32
  | .prev, a => a
  | .hold, a => a

-- Evaluate an expression over `ShearStore` (parameterized by pure `fnOracle` for calls).
mutual
def evalShearExpr (fnOracle : String → List (BitVec 32) → BitVec 32) (st : ShearStore) : DeclExpr → BitVec 32
  | .lit n => BitVec.ofNat 32 n
  | .boolLit b => if b then 1#32 else 0#32
  | .strLit _ => 0#32
  | .var x => st.vars x
  | .vec3Lit x y z =>
      evalShearExpr fnOracle st x + evalShearExpr fnOracle st y + evalShearExpr fnOracle st z
  | .binop op a b => evalShearBinOp op (evalShearExpr fnOracle st a) (evalShearExpr fnOracle st b)
  | .unop op a => evalShearUnOp op (evalShearExpr fnOracle st a)
  | .call fn args => fnOracle fn (evalShearExprList fnOracle st args)
  | .indexGet b idx => st.fields b (evalShearExpr fnOracle st idx).toNat
  | .entityField b idx fld => st.entities b (evalShearExpr fnOracle st idx).toNat fld
  | .fieldGet b _ => evalShearExpr fnOracle st b
  | .sliceAll b fld => st.entities b 0 fld
  | .letE x v b =>
      let vv := evalShearExpr fnOracle st v
      evalShearExpr fnOracle { st with vars := fun k => if k == x then vv else st.vars k } b
  | .ifE c t e =>
      if evalShearExpr fnOracle st c != 0#32 then evalShearExpr fnOracle st t else evalShearExpr fnOracle st e
  | .matchE s _ => evalShearExpr fnOracle st s
  | .repeatE _ _ init _ => evalShearExpr fnOracle st init
  | .foldE _ _ _ init _ => evalShearExpr fnOracle st init
  | .forExpr _ _ _ => 0#32
  | .soacMap _ _ _ => 0#32
  | .soacReduce _ init _ => evalShearExpr fnOracle st init
  | .soacScan _ init _ => evalShearExpr fnOracle st init
  | .soacScatter _ _ _ src => evalShearExpr fnOracle st src

def evalShearExprList (fnOracle : String → List (BitVec 32) → BitVec 32) (st : ShearStore) :
    List DeclExpr → List (BitVec 32)
  | [] => []
  | e :: es => evalShearExpr fnOracle st e :: evalShearExprList fnOracle st es
end

/-- Forward shear execution (`lhs += rhs` or `lhs ^= rhs` in wrapping `BitVec 32`). -/
def execShear (fnOracle : String → List (BitVec 32) → BitVec 32)
    (tgt : ShearTarget) (op : ShearOp) (rhs : DeclExpr) (idxVal : Nat) (st : ShearStore) : ShearStore :=
  let old := st.readTarget idxVal tgt
  let delta := evalShearExpr fnOracle st rhs
  let next := match op with
    | .addEq => old + delta
    | .xorEq => old ^^^ delta
  st.writeTarget idxVal next tgt

/-- Closed-form inverse shear execution (`lhs -= rhs` or `lhs ^= rhs` in wrapping `BitVec 32`). -/
def execShearInv (fnOracle : String → List (BitVec 32) → BitVec 32)
    (tgt : ShearTarget) (op : ShearOp) (rhs : DeclExpr) (idxVal : Nat) (st : ShearStore) : ShearStore :=
  let cur := st.readTarget idxVal tgt
  let delta := evalShearExpr fnOracle st rhs
  let prev := match op with
    | .addEq => cur - delta
    | .xorEq => cur ^^^ delta
  st.writeTarget idxVal prev tgt

private theorem writeTarget_writeTarget (st : ShearStore) (idxVal : Nat) (v1 v2 : BitVec 32) (tgt : ShearTarget) :
    (st.writeTarget idxVal v1 tgt).writeTarget idxVal v2 tgt = st.writeTarget idxVal v2 tgt := by
  cases tgt with
  | varT v =>
      simp only [ShearStore.writeTarget]
      congr 1; funext k; by_cases h : k == v <;> simp [h]
  | fieldT f _ =>
      simp only [ShearStore.writeTarget]
      congr 1; funext fn i; by_cases h : (fn == f && i == idxVal) <;> simp [h]
  | entityT e _ fld =>
      simp only [ShearStore.writeTarget]
      congr 1; funext en i fl; by_cases h : (en == e && i == idxVal && fl == fld) <;> simp [h]

private theorem writeTarget_readTarget_self (st : ShearStore) (idxVal : Nat) (tgt : ShearTarget) :
    st.writeTarget idxVal (st.readTarget idxVal tgt) tgt = st := by
  cases st with
  | mk vs fs es =>
      cases tgt with
      | varT v =>
          simp only [ShearStore.writeTarget, ShearStore.readTarget]
          congr 1; funext k; by_cases h : k == v
          · simp [beq_iff_eq.mp h]
          · simp [h]
      | fieldT f _ =>
          simp only [ShearStore.writeTarget, ShearStore.readTarget]
          congr 1; funext fn i; by_cases h : (fn == f && i == idxVal)
          · simp only [Bool.and_eq_true, beq_iff_eq] at h
            simp [h.1, h.2]
          · simp [h]
      | entityT e _ fld =>
          simp only [ShearStore.writeTarget, ShearStore.readTarget]
          congr 1; funext en i fl; by_cases h : (en == e && i == idxVal && fl == fld)
          · simp only [Bool.and_eq_true, beq_iff_eq] at h
            simp [h.1.1, h.1.2, h.2]
          · simp [h]

private theorem readTarget_writeTarget (st : ShearStore) (idxVal : Nat) (v : BitVec 32) (tgt : ShearTarget) :
    (st.writeTarget idxVal v tgt).readTarget idxVal tgt = v := by
  cases tgt <;> simp [ShearStore.writeTarget, ShearStore.readTarget]

mutual
private theorem evalShearExpr_indep_writeTarget_aux
    (fnOracle : String → List (BitVec 32) → BitVec 32)
    (tgt : ShearTarget) (idxVal : Nat) (val : BitVec 32) :
    ∀ (e : DeclExpr) (st : ShearStore), exprMentionsTarget tgt e = false →
      evalShearExpr fnOracle (st.writeTarget idxVal val tgt) e = evalShearExpr fnOracle st e
  | .lit _, _, _ => rfl
  | .boolLit _, _, _ => rfl
  | .strLit _, _, _ => rfl
  | .var x, st, hm => by
      cases tgt with
      | varT v =>
          simp only [exprMentionsTarget] at hm
          simp only [evalShearExpr, ShearStore.writeTarget, hm, Bool.false_eq_true, ite_false]
      | fieldT _ _ => rfl
      | entityT _ _ _ => rfl
  | .vec3Lit x y z, st, hm => by
      simp only [exprMentionsTarget, Bool.or_eq_false_iff] at hm
      simp only [evalShearExpr,
        evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val x st hm.1.1,
        evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val y st hm.1.2,
        evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val z st hm.2]
  | .binop op a b, st, hm => by
      simp only [exprMentionsTarget, Bool.or_eq_false_iff] at hm
      simp only [evalShearExpr,
        evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val a st hm.1,
        evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val b st hm.2]
  | .unop op a, st, hm => by
      simp only [exprMentionsTarget] at hm
      simp only [evalShearExpr, evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val a st hm]
  | .call fn args, st, hm => by
      simp only [exprMentionsTarget] at hm
      simp only [evalShearExpr, evalShearExprList_indep_writeTarget_aux fnOracle tgt idxVal val args st hm]
  | .indexGet b idx, st, hm => by
      simp only [exprMentionsTarget, Bool.or_eq_false_iff] at hm
      have hidx := evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val idx st hm.2
      simp only [evalShearExpr, hidx]
      cases tgt with
      | varT _ => rfl
      | fieldT f _ =>
          have hne : (b == f) = false := hm.1
          simp only [ShearStore.writeTarget, hne, Bool.false_and, Bool.false_eq_true, ite_false]
      | entityT _ _ _ => rfl
  | .entityField b idx fld, st, hm => by
      simp only [exprMentionsTarget, Bool.or_eq_false_iff] at hm
      have hidx := evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val idx st hm.2
      simp only [evalShearExpr, hidx]
      cases tgt with
      | varT _ => rfl
      | fieldT _ _ => rfl
      | entityT e _ ef =>
          have hne : (b == e && fld == ef) = false := hm.1
          simp only [ShearStore.writeTarget]
          by_cases hbe : (b == e) = true
          · simp only [hbe, Bool.true_and] at hne
            simp only [hbe, Bool.true_and, hne, Bool.and_false, Bool.false_eq_true, ite_false]
          · have hbef : (b == e) = false := Bool.eq_false_iff.mpr hbe
            simp only [hbef, Bool.false_and, Bool.false_eq_true, ite_false]
  | .fieldGet b _, st, hm => by
      simp only [exprMentionsTarget] at hm
      simp only [evalShearExpr, evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val b st hm]
  | .sliceAll b fld, st, hm => by
      cases tgt with
      | varT _ => rfl
      | fieldT _ _ => rfl
      | entityT e _ ef =>
          simp only [exprMentionsTarget] at hm
          simp only [evalShearExpr, ShearStore.writeTarget]
          by_cases hbe : (b == e) = true
          · simp only [hbe, Bool.true_and] at hm
            simp only [hbe, Bool.true_and, hm, Bool.and_false, Bool.false_eq_true, ite_false]
          · have hbef : (b == e) = false := Bool.eq_false_iff.mpr hbe
            simp only [hbef, Bool.false_and, Bool.false_eq_true, ite_false]
  | .letE x v b, st, hm => by
      simp only [exprMentionsTarget, Bool.or_eq_false_iff] at hm
      have hv := evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val v st hm.1
      simp only [evalShearExpr, hv]
      let vv := evalShearExpr fnOracle st v
      cases tgt with
      | varT tv =>
          by_cases hxt : (x == tv) = true
          · have hst : { st.writeTarget idxVal val (.varT tv) with vars := fun k => if k == x then vv else (st.writeTarget idxVal val (.varT tv)).vars k } =
                { st with vars := fun k => if k == x then vv else st.vars k } := by
              simp only [ShearStore.writeTarget]
              congr 1; funext k
              by_cases hkx : (k == x) = true
              · simp only [hkx, ite_true]
              · have hkxf : (k == x) = false := Bool.eq_false_iff.mpr hkx
                have hkt : (k == tv) = false := by
                  cases h1 : (k == tv) with
                  | false => rfl
                  | true =>
                      have : k = tv := beq_iff_eq.mp h1
                      have : x = tv := beq_iff_eq.mp hxt
                      subst_vars; simp at hkx
                simp only [hkxf, hkt, Bool.false_eq_true, ite_false]
            rw [hst]
          · have hxtf : (x == tv) = false := Bool.eq_false_iff.mpr hxt
            simp only [hxtf, Bool.not_false, Bool.true_and] at hm
            have hcomm : { st.writeTarget idxVal val (.varT tv) with vars := fun k => if k == x then vv else (st.writeTarget idxVal val (.varT tv)).vars k } =
                ({ st with vars := fun k => if k == x then vv else st.vars k }).writeTarget idxVal val (.varT tv) := by
              simp only [ShearStore.writeTarget]
              congr 1; funext k
              by_cases hkx : (k == x) = true
              · have hkt : (k == tv) = false := by
                  cases h1 : (k == tv) with
                  | false => rfl
                  | true =>
                      have : k = x := beq_iff_eq.mp hkx
                      have : k = tv := beq_iff_eq.mp h1
                      subst_vars; simp at hxt
                simp only [hkx, hkt, Bool.false_eq_true, ite_true, ite_false]
              · have hkxf : (k == x) = false := Bool.eq_false_iff.mpr hkx
                simp only [hkxf, Bool.false_eq_true, ite_false]
            rw [hcomm]
            exact evalShearExpr_indep_writeTarget_aux fnOracle (.varT tv) idxVal val b _ hm.2
      | fieldT f fi =>
          simp only [Bool.not_false, Bool.true_and] at hm
          exact evalShearExpr_indep_writeTarget_aux fnOracle (.fieldT f fi) idxVal val b
            { st with vars := fun k => if k == x then vv else st.vars k } hm.2
      | entityT e ei ef =>
          simp only [Bool.not_false, Bool.true_and] at hm
          exact evalShearExpr_indep_writeTarget_aux fnOracle (.entityT e ei ef) idxVal val b
            { st with vars := fun k => if k == x then vv else st.vars k } hm.2
  | .ifE c t e, st, hm => by
      simp only [exprMentionsTarget, Bool.or_eq_false_iff] at hm
      simp only [evalShearExpr,
        evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val c st hm.1.1,
        evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val t st hm.1.2,
        evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val e st hm.2]
  | .matchE s _, st, hm => by
      simp only [exprMentionsTarget, Bool.or_eq_false_iff] at hm
      exact evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val s st hm.1
  | .repeatE _ _ init _, st, hm => by
      simp only [exprMentionsTarget, Bool.or_eq_false_iff] at hm
      exact evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val init st hm.1
  | .foldE _ _ _ init _, st, hm => by
      simp only [exprMentionsTarget, Bool.or_eq_false_iff] at hm
      exact evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val init st hm.1
  | .forExpr _ _ _, _, _ => rfl
  | .soacMap _ _ _, _, _ => rfl
  | .soacReduce _ init _, st, hm => by
      simp only [exprMentionsTarget, Bool.or_eq_false_iff] at hm
      exact evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val init st hm.1
  | .soacScan _ init _, st, hm => by
      simp only [exprMentionsTarget, Bool.or_eq_false_iff] at hm
      exact evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val init st hm.1
  | .soacScatter _ _ _ src, st, hm => by
      simp only [exprMentionsTarget, Bool.or_eq_false_iff] at hm
      exact evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val src st hm.2

private theorem evalShearExprList_indep_writeTarget_aux
    (fnOracle : String → List (BitVec 32) → BitVec 32)
    (tgt : ShearTarget) (idxVal : Nat) (val : BitVec 32) :
    ∀ (es : List DeclExpr) (st : ShearStore), exprListMentionsTarget tgt es = false →
      evalShearExprList fnOracle (st.writeTarget idxVal val tgt) es = evalShearExprList fnOracle st es
  | [], _, _ => rfl
  | e :: es, st, hm => by
      simp only [exprListMentionsTarget, Bool.or_eq_false_iff] at hm
      simp only [evalShearExprList,
        evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val e st hm.1,
        evalShearExprList_indep_writeTarget_aux fnOracle tgt idxVal val es st hm.2]
end

private theorem evalShearExpr_indep_writeTarget
    (fnOracle : String → List (BitVec 32) → BitVec 32)
    (tgt : ShearTarget) (idxVal : Nat) (val : BitVec 32)
    (e : DeclExpr) (st : ShearStore) (hm : exprMentionsTarget tgt e = false) :
    evalShearExpr fnOracle (st.writeTarget idxVal val tgt) e = evalShearExpr fnOracle st e :=
  evalShearExpr_indep_writeTarget_aux fnOracle tgt idxVal val e st hm

/-- **Phase 23 Theorem 3 (`checkShearBijective_exact`)**:
    Every syntactically checked `ShearStmt` (`checkShearBijective tgt op rhs = true`)
    is a 100% exact bijection on `ShearStore` with closed-form inverse `execShearInv`
    (`lhs -= rhs` for `+=`, `lhs ^= rhs` for `^=`) — proving BOTH left and right inverse! -/
theorem checkShearBijective_exact
    (fnOracle : String → List (BitVec 32) → BitVec 32)
    (tgt : ShearTarget) (op : ShearOp) (rhs : DeclExpr) (idxVal : Nat) (st : ShearStore)
    (hchk : checkShearBijective tgt op rhs = true) :
    execShearInv fnOracle tgt op rhs idxVal (execShear fnOracle tgt op rhs idxVal st) = st ∧
    execShear fnOracle tgt op rhs idxVal (execShearInv fnOracle tgt op rhs idxVal st) = st := by
  have hm : exprMentionsTarget tgt rhs = false := by
    unfold checkShearBijective at hchk
    simpa using hchk
  constructor
  · unfold execShearInv execShear
    rw [readTarget_writeTarget, evalShearExpr_indep_writeTarget fnOracle tgt idxVal _ rhs st hm,
        writeTarget_writeTarget]
    cases op with
    | addEq =>
        have hcancel : st.readTarget idxVal tgt + evalShearExpr fnOracle st rhs -
            evalShearExpr fnOracle st rhs = st.readTarget idxVal tgt := by
          rw [BitVec.sub_eq_add_neg, BitVec.add_assoc, ← BitVec.sub_eq_add_neg, BitVec.sub_self, BitVec.add_zero]
        rw [hcancel, writeTarget_readTarget_self]
    | xorEq =>
        have hcancel : (st.readTarget idxVal tgt ^^^ evalShearExpr fnOracle st rhs) ^^^
            evalShearExpr fnOracle st rhs = st.readTarget idxVal tgt := by
          rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
        rw [hcancel, writeTarget_readTarget_self]
  · unfold execShear execShearInv
    rw [readTarget_writeTarget, evalShearExpr_indep_writeTarget fnOracle tgt idxVal _ rhs st hm,
        writeTarget_writeTarget]
    cases op with
    | addEq =>
        have hcancel : st.readTarget idxVal tgt - evalShearExpr fnOracle st rhs +
            evalShearExpr fnOracle st rhs = st.readTarget idxVal tgt := by
          rw [BitVec.sub_add_cancel]
        rw [hcancel, writeTarget_readTarget_self]
    | xorEq =>
        have hcancel : (st.readTarget idxVal tgt ^^^ evalShearExpr fnOracle st rhs) ^^^
            evalShearExpr fnOracle st rhs = st.readTarget idxVal tgt := by
          rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
        rw [hcancel, writeTarget_readTarget_self]

/-! ## 5. Antisymmetric `flux` Conservation Checker (`checkFluxConserving`, `checkFluxConserving_zero_drift`) -/

-- Verify that every direct or `let`-aliased read of field `fieldNm` inside `e` is guarded under
-- `prev (...)`, preventing order-dependent live reads inside `for (u, v): Edge { flux ... }`.
mutual
def exprReadsFieldOnlyPrev (fieldNm : String) (liveVars : List (String × String)) (inPrev : Bool) : DeclExpr → Bool
  | .lit _ | .boolLit _ | .strLit _ => true
  | .var x =>
      inPrev || (x != fieldNm && !(liveVars.any (fun p => p.1 == x && p.2 == fieldNm)))
  | .vec3Lit x y z =>
      exprReadsFieldOnlyPrev fieldNm liveVars inPrev x &&
      exprReadsFieldOnlyPrev fieldNm liveVars inPrev y &&
      exprReadsFieldOnlyPrev fieldNm liveVars inPrev z
  | .binop _ a b =>
      exprReadsFieldOnlyPrev fieldNm liveVars inPrev a && exprReadsFieldOnlyPrev fieldNm liveVars inPrev b
  | .unop .prev a => exprReadsFieldOnlyPrev fieldNm liveVars true a
  | .unop _ a => exprReadsFieldOnlyPrev fieldNm liveVars inPrev a
  | .call _ args => exprListReadsFieldOnlyPrev fieldNm liveVars inPrev args
  | .indexGet b idx =>
      (inPrev || b != fieldNm) && exprReadsFieldOnlyPrev fieldNm liveVars inPrev idx
  | .entityField _ idx _ => exprReadsFieldOnlyPrev fieldNm liveVars inPrev idx
  | .fieldGet b _ => exprReadsFieldOnlyPrev fieldNm liveVars inPrev b
  | .sliceAll _ _ => true
  | .letE x v b =>
      let live' :=
        if !inPrev && !exprReadsFieldOnlyPrev fieldNm liveVars false v then
          (x, fieldNm) :: liveVars.filter (fun p => p.1 != x)
        else
          liveVars.filter (fun p => p.1 != x)
      exprReadsFieldOnlyPrev fieldNm liveVars inPrev v && exprReadsFieldOnlyPrev fieldNm live' inPrev b
  | .ifE c t e =>
      exprReadsFieldOnlyPrev fieldNm liveVars inPrev c &&
      exprReadsFieldOnlyPrev fieldNm liveVars inPrev t &&
      exprReadsFieldOnlyPrev fieldNm liveVars inPrev e
  | .matchE s arms =>
      exprReadsFieldOnlyPrev fieldNm liveVars inPrev s && armsReadsFieldOnlyPrev fieldNm liveVars inPrev arms
  | .repeatE _ _ init body =>
      exprReadsFieldOnlyPrev fieldNm liveVars inPrev init && exprReadsFieldOnlyPrev fieldNm liveVars inPrev body
  | .foldE _ _ _ init body =>
      exprReadsFieldOnlyPrev fieldNm liveVars inPrev init && exprReadsFieldOnlyPrev fieldNm liveVars inPrev body
  | .forExpr _ _ body => exprReadsFieldOnlyPrev fieldNm liveVars inPrev body
  | .soacMap _ _ body => exprReadsFieldOnlyPrev fieldNm liveVars inPrev body
  | .soacReduce _ init src =>
      exprReadsFieldOnlyPrev fieldNm liveVars inPrev init && exprReadsFieldOnlyPrev fieldNm liveVars inPrev src
  | .soacScan _ init src =>
      exprReadsFieldOnlyPrev fieldNm liveVars inPrev init && exprReadsFieldOnlyPrev fieldNm liveVars inPrev src
  | .soacScatter _ _ idx src =>
      exprReadsFieldOnlyPrev fieldNm liveVars inPrev idx && exprReadsFieldOnlyPrev fieldNm liveVars inPrev src

def exprListReadsFieldOnlyPrev (fieldNm : String) (liveVars : List (String × String)) (inPrev : Bool) : List DeclExpr → Bool
  | [] => true
  | e :: es => exprReadsFieldOnlyPrev fieldNm liveVars inPrev e && exprListReadsFieldOnlyPrev fieldNm liveVars inPrev es

def armsReadsFieldOnlyPrev (fieldNm : String) (liveVars : List (String × String)) (inPrev : Bool) : List (DeclPat × DeclExpr) → Bool
  | [] => true
  | (_, e) :: rest => exprReadsFieldOnlyPrev fieldNm liveVars inPrev e && armsReadsFieldOnlyPrev fieldNm liveVars inPrev rest
end

/-- Static boundedness check for a `flux` transfer expression `q` (prevents signed `i32`
    overflow on individual edge transfers: allows literals `≤ 65535`, right-shifted
    expressions `e >> k` with `k ≥ 1`, masked expressions `e & m` with `m ≤ 65535`,
    or variables bound by a preceding `let` whose RHS satisfies this bound). -/
def fluxExprBounded (boundedVars : List String) : DeclExpr → Bool
  | .lit n => decide (n ≤ 65535)
  | .var x => boundedVars.contains x
  | .unop .neg a => fluxExprBounded boundedVars a
  | .binop .shr _ (.lit k) => decide (1 ≤ k ∧ k < 31)
  | .binop .bitAnd _ (.lit m) => decide (m ≤ 65535)
  | .binop .bitAnd (.lit m) _ => decide (m ≤ 65535)
  | _ => false

/-- Syntactic conservation & non-overflow check for `flux f[u -> v] = q`:
    1. Distinct endpoint variables `u ≠ v`,
    2. `q` (and any transitive `let`-alias used in `q`) reads field `f` strictly through `prev`,
    3. `q` satisfies the static non-overflow transfer bound. -/
def checkFluxConserving (boundedVars : List String) (liveFieldVars : List (String × String))
    (f u v : String) (q : DeclExpr) : Bool :=
  (u != v) && exprReadsFieldOnlyPrev f liveFieldVars false q && fluxExprBounded boundedVars q

-- Environment-aware flux checker that resolves `let q = (prev heat[u] - prev heat[v]) >> 4;`
-- against every declared field in `env.fields` and rejects transitive non-`prev` `let` aliases.
mutual
def checkDynStmtFluxEnv (env : DeclEnv) (boundedVars : List String)
    (liveFieldVars : List (String × String)) : DynStmt → Bool
  | .flux f u v q => checkFluxConserving boundedVars liveFieldVars f u v q
  | .forEach _ _ body => checkDynStmtsFluxEnv env boundedVars liveFieldVars body
  | .forEdge _ _ _ body => checkDynStmtsFluxEnv env boundedVars liveFieldVars body
  | _ => true

def checkDynStmtsFluxEnv (env : DeclEnv) (boundedVars : List String)
    (liveFieldVars : List (String × String)) : List DynStmt → Bool
  | [] => true
  | .letS x e :: rest =>
      let b' := if fluxExprBounded boundedVars e then x :: boundedVars else boundedVars.filter (fun v => v != x)
      let addedLive := (env.fields.filter (fun fi => !exprReadsFieldOnlyPrev fi.name liveFieldVars false e)).map (fun fi => (x, fi.name))
      let l' := addedLive ++ liveFieldVars.filter (fun p => p.1 != x)
      checkDynStmtsFluxEnv env b' l' rest
  | s :: rest =>
      checkDynStmtFluxEnv env boundedVars liveFieldVars s &&
      checkDynStmtsFluxEnv env boundedVars liveFieldVars rest
end

def checkAllFluxes (env : DeclEnv) (p : DeclProg) : Bool :=
  p.items.all fun it =>
    match it with
    | .dynamicsDecl d => checkDynStmtsFluxEnv env [] [] d.body
    | _ => true

/-- Exact single-edge antisymmetric flux update on a field array `f : Nat → BitVec 32`
    (subtracts `q` from `u` and adds `q` to `v`). -/
def applyFluxEdgeBV (f : Nat → BitVec 32) (u v : Nat) (q : BitVec 32) : Nat → BitVec 32 :=
  fun i =>
    let base := f i
    let afterSub := if i == u then base - q else base
    if i == v then afterSub + q else afterSub

/-- Execute a `for (u, v): Edge { flux f[u -> v] = q(prev_f, u, v); }` batch reading
    strictly from frozen `prevF` and updating `curF` antisymmetrically. -/
def applyFluxEdgesBV (prevF : Nat → BitVec 32) (qFn : (Nat → BitVec 32) → Nat → Nat → BitVec 32) :
    List (Nat × Nat) → (Nat → BitVec 32) → (Nat → BitVec 32)
  | [], curF => curF
  | (u, v) :: rest, curF =>
      let q := qFn prevF u v
      applyFluxEdgesBV prevF qFn rest (applyFluxEdgeBV curF u v q)

/-- Exact total sum over all `n` cells of a `BitVec 32` field. -/
def fieldSumBV (f : Nat → BitVec 32) : Nat → BitVec 32
  | 0 => 0#32
  | n + 1 => fieldSumBV f n + f n

/-- Exact single-edge antisymmetric flux update in unbounded `Int`. -/
def applyFluxEdgeInt (f : Nat → Int) (u v : Nat) (q : Int) : Nat → Int :=
  fun i =>
    let base := f i
    let afterSub := if i == u then base - q else base
    if i == v then afterSub + q else afterSub

def applyFluxEdgesInt (prevF : Nat → Int) (qFn : (Nat → Int) → Nat → Nat → Int) :
    List (Nat × Nat) → (Nat → Int) → (Nat → Int)
  | [], curF => curF
  | (u, v) :: rest, curF =>
      let q := qFn prevF u v
      applyFluxEdgesInt prevF qFn rest (applyFluxEdgeInt curF u v q)

def fieldSumInt (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => fieldSumInt f n + f n

private theorem fieldSumBV_add_point (f : Nat → BitVec 32) (idx : Nat) (delta : BitVec 32) :
    ∀ n, fieldSumBV (fun i => if i == idx then f i + delta else f i) n =
      fieldSumBV f n + (if idx < n then delta else 0#32)
  | 0 => by simp [fieldSumBV]
  | n + 1 => by
      simp only [fieldSumBV, fieldSumBV_add_point f idx delta n]
      by_cases hlt : idx < n
      · have hne : (n == idx) = false := by
          cases h : (n == idx) with
          | false => rfl
          | true => have := beq_iff_eq.mp h; omega
        have hlt' : idx < n + 1 := by omega
        simp only [hlt, hlt', hne, Bool.false_eq_true, ite_true, ite_false]
        rw [BitVec.add_assoc, BitVec.add_comm delta (f n), ← BitVec.add_assoc]
      · by_cases heq : n = idx
        · subst heq
          have hlt' : n < n + 1 := by omega
          simp only [hlt, hlt', beq_self_eq_true, ite_true, ite_false]
          rw [BitVec.add_zero, BitVec.add_assoc]
        · have hne : (n == idx) = false := by
            cases h : (n == idx) with
            | false => rfl
            | true => exact absurd (beq_iff_eq.mp h) heq
          have hlt' : ¬(idx < n + 1) := by omega
          simp only [hlt, hlt', hne, Bool.false_eq_true, ite_false]
          rw [BitVec.add_zero, BitVec.add_zero]

private theorem fieldSumBV_applyFluxEdge (f : Nat → BitVec 32) (n u v : Nat) (q : BitVec 32)
    (hu : u < n) (hv : v < n) :
    fieldSumBV (applyFluxEdgeBV f u v q) n = fieldSumBV f n := by
  have hstep1 : applyFluxEdgeBV f u v q =
      (fun i => if i == v then (fun j => if j == u then f j + (-q) else f j) i + q
                else (fun j => if j == u then f j + (-q) else f j) i) := by
    funext i
    unfold applyFluxEdgeBV
    by_cases h1 : i == u <;> by_cases h2 : i == v <;> simp [h1, h2, BitVec.sub_eq_add_neg]
  rw [hstep1, fieldSumBV_add_point, fieldSumBV_add_point]
  simp only [hu, hv, ite_true]
  rw [BitVec.add_assoc, BitVec.add_comm (-q) q, ← BitVec.sub_eq_add_neg, BitVec.sub_self, BitVec.add_zero]

private theorem fieldSumInt_add_point (f : Nat → Int) (idx : Nat) (delta : Int) :
    ∀ n, fieldSumInt (fun i => if i == idx then f i + delta else f i) n =
      fieldSumInt f n + (if idx < n then delta else 0)
  | 0 => by simp [fieldSumInt]
  | n + 1 => by
      simp only [fieldSumInt, fieldSumInt_add_point f idx delta n]
      by_cases hlt : idx < n
      · have hne : (n == idx) = false := by
          cases h : (n == idx) with
          | false => rfl
          | true => have := beq_iff_eq.mp h; omega
        have hlt' : idx < n + 1 := by omega
        simp only [hlt, hlt', hne, Bool.false_eq_true, ite_true, ite_false]; omega
      · by_cases heq : n = idx
        · subst heq
          have hlt' : n < n + 1 := by omega
          simp only [hlt, hlt', beq_self_eq_true, ite_true, ite_false]; omega
        · have hne : (n == idx) = false := by
            cases h : (n == idx) with
            | false => rfl
            | true => exact absurd (beq_iff_eq.mp h) heq
          have hlt' : ¬(idx < n + 1) := by omega
          simp only [hlt, hlt', hne, Bool.false_eq_true, ite_false]; omega

private theorem fieldSumInt_applyFluxEdge (f : Nat → Int) (n u v : Nat) (q : Int)
    (hu : u < n) (hv : v < n) :
    fieldSumInt (applyFluxEdgeInt f u v q) n = fieldSumInt f n := by
  have hstep1 : applyFluxEdgeInt f u v q =
      (fun i => if i == v then (fun j => if j == u then f j + (-q) else f j) i + q
                else (fun j => if j == u then f j + (-q) else f j) i) := by
    funext i
    unfold applyFluxEdgeInt
    by_cases h1 : i == u <;> by_cases h2 : i == v <;> simp [h1, h2] <;> omega
  rw [hstep1, fieldSumInt_add_point, fieldSumInt_add_point]
  simp only [hu, hv, ite_true]; omega

/-- **Phase 23 Theorem 4 (`checkFluxConserving_zero_drift`)**:
    Executing ANY finite edge list `edges` (with all endpoints in `[0, card)`) of an
    antisymmetric `flux f[u -> v] = q(prev_f)` transfer preserves the exact total sum
    of field `f` bit-for-bit (`0` drift) in BOTH wrapping `BitVec 32` AND unbounded `Int`! -/
theorem checkFluxConserving_zero_drift (card : Nat)
    (edges : List (Nat × Nat))
    (hbounds : ∀ e ∈ edges, e.1 < card ∧ e.2 < card)
    (prevBV curBV : Nat → BitVec 32) (qBV : (Nat → BitVec 32) → Nat → Nat → BitVec 32)
    (prevInt curInt : Nat → Int) (qInt : (Nat → Int) → Nat → Nat → Int) :
    fieldSumBV (applyFluxEdgesBV prevBV qBV edges curBV) card = fieldSumBV curBV card ∧
    fieldSumInt (applyFluxEdgesInt prevInt qInt edges curInt) card = fieldSumInt curInt card := by
  induction edges generalizing curBV curInt with
  | nil => exact ⟨rfl, rfl⟩
  | cons e rest ih =>
      obtain ⟨hu, hv⟩ := hbounds e (by simp)
      obtain ⟨hbv, hint⟩ := ih (fun x hx => hbounds x (by simp [hx]))
        (applyFluxEdgeBV curBV e.1 e.2 (qBV prevBV e.1 e.2))
        (applyFluxEdgeInt curInt e.1 e.2 (qInt prevInt e.1 e.2))
      constructor
      · simp only [applyFluxEdgesBV, hbv]
        exact fieldSumBV_applyFluxEdge curBV card e.1 e.2 _ hu hv
      · simp only [applyFluxEdgesInt, hint]
        exact fieldSumInt_applyFluxEdge curInt card e.1 e.2 _ hu hv

/-! ## 6. Futhark Deterministic SOAC Checker (`checkSoacDeterministic`, `checkSoacDeterministic_sound`) -/

/-- Certified associative-commutative integer SOAC operators (`+`, `^`, `&`, `|`, `min`, `max`).
    Rejects non-associative/non-commutative `-` (`SoacOp.sub`). -/
def SoacOp.isAssocComm : SoacOp → Bool
  | .add | .xor | .bitAnd | .bitOr | .min | .max => true
  | .sub => false

/-- Exact `BitVec 32` evaluation of a SOAC binary operator. -/
def evalSoacOp : SoacOp → BitVec 32 → BitVec 32 → BitVec 32
  | .add, a, b => a + b
  | .xor, a, b => a ^^^ b
  | .bitAnd, a, b => a &&& b
  | .bitOr, a, b => a ||| b
  | .min, a, b => if a ≤ b then a else b
  | .max, a, b => if a ≤ b then b else a
  | .sub, a, b => a - b

/-- Left fold reduction of a list under `evalSoacOp`. -/
def soacFold (op : SoacOp) (init : BitVec 32) : List (BitVec 32) → BitVec 32
  | [] => init
  | x :: xs => soacFold op (evalSoacOp op init x) xs

mutual
def checkExprSoacDeterministic : DeclExpr → Bool
  | .lit _ | .boolLit _ | .strLit _ | .var _ | .sliceAll _ _ => true
  | .vec3Lit x y z =>
      checkExprSoacDeterministic x && checkExprSoacDeterministic y && checkExprSoacDeterministic z
  | .binop _ a b => checkExprSoacDeterministic a && checkExprSoacDeterministic b
  | .unop _ a => checkExprSoacDeterministic a
  | .call _ args => checkExprListSoacDeterministic args
  | .indexGet _ idx => checkExprSoacDeterministic idx
  | .entityField _ idx _ => checkExprSoacDeterministic idx
  | .fieldGet b _ => checkExprSoacDeterministic b
  | .letE _ v b => checkExprSoacDeterministic v && checkExprSoacDeterministic b
  | .ifE c t e =>
      checkExprSoacDeterministic c && checkExprSoacDeterministic t && checkExprSoacDeterministic e
  | .matchE s arms => checkExprSoacDeterministic s && checkArmsSoacDeterministic arms
  | .repeatE _ _ init body => checkExprSoacDeterministic init && checkExprSoacDeterministic body
  | .foldE _ _ _ init body => checkExprSoacDeterministic init && checkExprSoacDeterministic body
  | .forExpr _ _ body => checkExprSoacDeterministic body
  | .soacMap _ _ body => checkExprSoacDeterministic body
  | .soacReduce op init src =>
      op.isAssocComm && checkExprSoacDeterministic init && checkExprSoacDeterministic src
  | .soacScan op init src =>
      op.isAssocComm && checkExprSoacDeterministic init && checkExprSoacDeterministic src
  | .soacScatter op _ idx src =>
      op.isAssocComm && checkExprSoacDeterministic idx && checkExprSoacDeterministic src

def checkExprListSoacDeterministic : List DeclExpr → Bool
  | [] => true
  | e :: es => checkExprSoacDeterministic e && checkExprListSoacDeterministic es

def checkArmsSoacDeterministic : List (DeclPat × DeclExpr) → Bool
  | [] => true
  | (_, e) :: rest => checkExprSoacDeterministic e && checkArmsSoacDeterministic rest
end

mutual
def checkDynStmtSoacDeterministic : DynStmt → Bool
  | .letS _ e => checkExprSoacDeterministic e
  | .shear _ _ rhs => checkExprSoacDeterministic rhs
  | .flux _ _ _ q => checkExprSoacDeterministic q
  | .forEach _ _ body => checkDynStmtsSoacDeterministic body
  | .forEdge _ _ _ body => checkDynStmtsSoacDeterministic body
  | .spawn _ init => checkExprSoacDeterministic init
  | .retire _ _ => true
  | .pushChan _ v => checkExprSoacDeterministic v
  | .popChan _ _ => true

def checkDynStmtsSoacDeterministic : List DynStmt → Bool
  | [] => true
  | s :: rest => checkDynStmtSoacDeterministic s && checkDynStmtsSoacDeterministic rest
end

/-- Program-wide Futhark SOAC associativity-commutativity checker. -/
def checkSoacDeterministic (p : DeclProg) : Bool :=
  p.items.all fun it =>
    match it with
    | .stepDecl d => checkExprSoacDeterministic d.body
    | .dynamicsDecl d => checkDynStmtsSoacDeterministic d.body
    | .lawDecl d => checkExprSoacDeterministic d.expr
    | .probeDecl d => checkExprSoacDeterministic d.expr
    | .testDecl d => checkExprListSoacDeterministic d.assertions
    | _ => true

private theorem evalSoacOp_assoc (op : SoacOp) (h : op.isAssocComm = true) (a b c : BitVec 32) :
    evalSoacOp op (evalSoacOp op a b) c = evalSoacOp op a (evalSoacOp op b c) := by
  cases op with
  | sub => cases h
  | add => exact BitVec.add_assoc a b c
  | xor => exact BitVec.xor_assoc a b c
  | bitAnd => exact BitVec.and_assoc a b c
  | bitOr => exact BitVec.or_assoc a b c
  | min =>
      simp only [evalSoacOp]
      by_cases h1 : a ≤ b <;> by_cases h2 : b ≤ c <;> by_cases h3 : a ≤ c
      all_goals simp only [h1, h2, h3, ite_true, ite_false]
      all_goals try rfl
      all_goals (simp only [BitVec.le_def] at h1 h2 h3; apply BitVec.eq_of_toNat_eq; omega)
  | max =>
      simp only [evalSoacOp]
      by_cases h1 : a ≤ b <;> by_cases h2 : b ≤ c <;> by_cases h3 : a ≤ c
      all_goals simp only [h1, h2, h3, ite_true, ite_false]
      all_goals try rfl
      all_goals (simp only [BitVec.le_def] at h1 h2 h3; apply BitVec.eq_of_toNat_eq; omega)

private theorem evalSoacOp_comm (op : SoacOp) (h : op.isAssocComm = true) (a b : BitVec 32) :
    evalSoacOp op a b = evalSoacOp op b a := by
  cases op with
  | sub => cases h
  | add => exact BitVec.add_comm a b
  | xor => exact BitVec.xor_comm a b
  | bitAnd => exact BitVec.and_comm a b
  | bitOr => exact BitVec.or_comm a b
  | min =>
      simp only [evalSoacOp]
      by_cases h1 : a ≤ b <;> by_cases h2 : b ≤ a
      all_goals simp only [h1, h2, ite_true, ite_false]
      all_goals try rfl
      all_goals (simp only [BitVec.le_def] at h1 h2; apply BitVec.eq_of_toNat_eq; omega)
  | max =>
      simp only [evalSoacOp]
      by_cases h1 : a ≤ b <;> by_cases h2 : b ≤ a
      all_goals simp only [h1, h2, ite_true, ite_false]
      all_goals try rfl
      all_goals (simp only [BitVec.le_def] at h1 h2; apply BitVec.eq_of_toNat_eq; omega)

/-- **Phase 23 Theorem 5 (`checkSoacDeterministic_sound`)**:
    Every checked SOAC operator (`op.isAssocComm = true`) is BOTH associative AND
    commutative on `BitVec 32`, and therefore `soacFold op init xs` is invariant under
    EVERY permutation `List.Perm xs ys` (order-independent deterministic GPU execution)! -/
theorem checkSoacDeterministic_sound (op : SoacOp) (h : op.isAssocComm = true) :
    (∀ a b c, evalSoacOp op (evalSoacOp op a b) c = evalSoacOp op a (evalSoacOp op b c)) ∧
    (∀ a b, evalSoacOp op a b = evalSoacOp op b a) ∧
    (∀ init xs ys, List.Perm xs ys → soacFold op init xs = soacFold op init ys) := by
  refine ⟨evalSoacOp_assoc op h, evalSoacOp_comm op h, ?_⟩
  intro init xs ys hperm
  induction hperm generalizing init with
  | nil => rfl
  | cons x _ ih => exact ih (evalSoacOp op init x)
  | swap x y l =>
      simp only [soacFold]
      have hswap : evalSoacOp op (evalSoacOp op init y) x =
          evalSoacOp op (evalSoacOp op init x) y := by
        rw [evalSoacOp_assoc op h, evalSoacOp_comm op h y x, ← evalSoacOp_assoc op h]
      rw [hswap]
  | trans _ _ ih1 ih2 => exact Eq.trans (ih1 init) (ih2 init)

/-! ## 7. Static Pool/Channel/Repeat/Plasticity Capacity Bounds & Chebyshev Locality Radius -/

mutual
def checkExprRepeatBounds : DeclExpr → Bool
  | .lit _ | .boolLit _ | .strLit _ | .var _ | .sliceAll _ _ => true
  | .vec3Lit x y z => checkExprRepeatBounds x && checkExprRepeatBounds y && checkExprRepeatBounds z
  | .binop _ a b => checkExprRepeatBounds a && checkExprRepeatBounds b
  | .unop _ a => checkExprRepeatBounds a
  | .call _ args => checkExprListRepeatBounds args
  | .indexGet _ idx => checkExprRepeatBounds idx
  | .entityField _ idx _ => checkExprRepeatBounds idx
  | .fieldGet b _ => checkExprRepeatBounds b
  | .letE _ v b => checkExprRepeatBounds v && checkExprRepeatBounds b
  | .ifE c t e => checkExprRepeatBounds c && checkExprRepeatBounds t && checkExprRepeatBounds e
  | .matchE s arms => checkExprRepeatBounds s && checkArmsRepeatBounds arms
  | .repeatE k _ init body =>
      (0 < k) && (k ≤ 65536) && checkExprRepeatBounds init && checkExprRepeatBounds body
  | .foldE _ _ _ init body => checkExprRepeatBounds init && checkExprRepeatBounds body
  | .forExpr _ _ body => checkExprRepeatBounds body
  | .soacMap _ _ body => checkExprRepeatBounds body
  | .soacReduce _ init src => checkExprRepeatBounds init && checkExprRepeatBounds src
  | .soacScan _ init src => checkExprRepeatBounds init && checkExprRepeatBounds src
  | .soacScatter _ _ idx src => checkExprRepeatBounds idx && checkExprRepeatBounds src

def checkExprListRepeatBounds : List DeclExpr → Bool
  | [] => true
  | e :: es => checkExprRepeatBounds e && checkExprListRepeatBounds es

def checkArmsRepeatBounds : List (DeclPat × DeclExpr) → Bool
  | [] => true
  | (_, e) :: rest => checkExprRepeatBounds e && checkArmsRepeatBounds rest
end

mutual
def checkDynStmtRepeatBounds : DynStmt → Bool
  | .letS _ e => checkExprRepeatBounds e
  | .shear _ _ rhs => checkExprRepeatBounds rhs
  | .flux _ _ _ q => checkExprRepeatBounds q
  | .forEach _ _ body => checkDynStmtsRepeatBounds body
  | .forEdge _ _ _ body => checkDynStmtsRepeatBounds body
  | .spawn _ init => checkExprRepeatBounds init
  | .retire _ _ => true
  | .pushChan _ v => checkExprRepeatBounds v
  | .popChan _ _ => true

def checkDynStmtsRepeatBounds : List DynStmt → Bool
  | [] => true
  | s :: rest => checkDynStmtRepeatBounds s && checkDynStmtsRepeatBounds rest
end

/-- Static bounds checker for `pool`, `channel`, and `repeat(max: K)` capacities. -/
def checkPoolAndChannelBounds (env : DeclEnv) (p : DeclProg) : Bool :=
  env.pools.all (fun pl => 0 < pl.maxCap && pl.maxCap ≤ 65536) &&
  env.channels.all (fun ch => 0 < ch.cap && ch.cap ≤ 65536) &&
  p.items.all fun it =>
    match it with
    | .stepDecl d => checkExprRepeatBounds d.body
    | .dynamicsDecl d => checkDynStmtsRepeatBounds d.body
    | .lawDecl d => checkExprRepeatBounds d.expr
    | .probeDecl d => checkExprRepeatBounds d.expr
    | .testDecl d => checkExprListRepeatBounds d.assertions
    | _ => true

/-- Static bounds checker for `cortex` and online `plasticity` rules
    (ensures column capacities are positive & bounded and homeostatic/hebbian rates saturate safely). -/
def checkPlasticityBounds (env : DeclEnv) (p : DeclProg) : Bool :=
  p.items.all fun it =>
    match it with
    | .cortexDecl d =>
        (0 < d.minActive) && (d.minActive ≤ d.maxActive) &&
        d.entries.all fun e =>
          match e with
          | .hotState sz => 0 < sz
          | .weights _ bps clk => 0 < bps && bps ≤ 10000 && (env.lookupClock clk).isSome
          | .dendrites _ clk => (env.lookupClock clk).isSome
          | .transform _ => true
          | .memory _ bits clk => 0 < bits && (env.lookupClock clk).isSome
          | .coldBank slabSz lruSz del clk =>
              65536 ≤ slabSz && slabSz ≤ 262144 && slabSz ≤ lruSz && 0 < del && (env.lookupClock clk).isSome
          | .formulaSlab _ _ lruSz del clk =>
              65536 ≤ lruSz && 0 < del && (env.lookupClock clk).isSome
          | .plasticity rs =>
              rs.all fun r =>
                match r with
                | .hebbian rate clk => 0 < rate && rate ≤ 256 && (env.lookupClock clk).isSome
                | .homeostasis bps clk => 0 < bps && bps ≤ 10000 && (env.lookupClock clk).isSome
                | .neurogenesis _ thr clk => 0 < thr && thr ≤ d.maxActive && (env.lookupClock clk).isSome
                | .bundleHv tgt clk => validPlasticityTarget tgt && (env.lookupClock clk).isSome
                | .consolidate tgt clk => validPlasticityTarget tgt && (env.lookupClock clk).isSome
    | _ => true

-- Infer the exact Chebyshev locality radius required by `for (u, v): Edge` loops
-- inside a `dynamics` block (feeds Phase 15 Light-Cone horizon proofs).
mutual
def inferDynStmtLocality (env : DeclEnv) : DynStmt → Nat
  | .forEdge _ _ dom body =>
      let r := match neighborBaseOf env dom with
        | some (_, rad) => rad
        | none => 0
      Nat.max r (inferDynStmtsLocality env body)
  | .forEach _ _ body => inferDynStmtsLocality env body
  | _ => 0

def inferDynStmtsLocality (env : DeclEnv) : List DynStmt → Nat
  | [] => 0
  | s :: rest => Nat.max (inferDynStmtLocality env s) (inferDynStmtsLocality env rest)
end

/-- Maximum inferred Chebyshev locality radius across the entire `DeclProg`. -/
def inferProgLocalityRadius (env : DeclEnv) (p : DeclProg) : Nat :=
  p.items.foldl (fun acc it =>
    match it with
    | .dynamicsDecl d => Nat.max acc (inferDynStmtsLocality env d.body)
    | _ => acc) 0

/-- Verify every `dynamics` block's declared `locality` covers its inferred Chebyshev stencil radius. -/
def checkLocalityRadius (env : DeclEnv) (p : DeclProg) : Bool :=
  p.items.all fun it =>
    match it with
    | .dynamicsDecl d => decide (inferDynStmtsLocality env d.body ≤ d.locality)
    | _ => true

/-- **Phase 23 Theorem 6 (`inferLocalityRadius_le_declared`)**:
    Whenever `checkLocalityRadius env p = true`, every `dynamics` block `d` in `p`
    has inferred Chebyshev stencil radius `≤ d.locality` (safe for Phase 15 Light-Cone tiling). -/
theorem inferLocalityRadius_le_declared (env : DeclEnv) (p : DeclProg) (d : DynamicsDecl)
    (hchk : checkLocalityRadius env p = true)
    (hmem : WorldItem.dynamicsDecl d ∈ p.items) :
    inferDynStmtsLocality env d.body ≤ d.locality := by
  unfold checkLocalityRadius at hchk
  rw [List.all_eq_true] at hchk
  have hd := hchk (.dynamicsDecl d) hmem
  exact of_decide_eq_true hd

/-! ## 8. Unified Top-Level Static Checker (`checkDeclProg`) -/

/-- Detailed diagnostic report from Phase 23 static checking. -/
structure DeclCheckReport where
  ok : Bool
  envOk : Bool
  indexBoundsOk : Bool
  clocksOk : Bool
  shearOk : Bool
  fluxOk : Bool
  soacOk : Bool
  poolChannelOk : Bool
  plasticityOk : Bool
  localityOk : Bool
  inferredLocality : Nat
  firstFailure : String
  deriving Repr, DecidableEq, BEq

/-- Run all Phase 23 static checks given a pre-built `DeclEnv`. -/
def checkDeclProgWithEnv (env : DeclEnv) (p : DeclProg) : DeclCheckReport :=
  let idxOk := checkIndexBounds env p
  let clkOk := checkClocks env p
  let shOk := checkAllShears p
  let flOk := checkAllFluxes env p
  let soacOk := checkSoacDeterministic p
  let pcOk := checkPoolAndChannelBounds env p
  let plOk := checkPlasticityBounds env p
  let locOk := checkLocalityRadius env p
  let locR := inferProgLocalityRadius env p
  let allOk := idxOk && clkOk && shOk && flOk && soacOk && pcOk && plOk && locOk
  let fail :=
    if !idxOk then "index-bounds"
    else if !clkOk then "clocks"
    else if !shOk then "shear-bijective"
    else if !flOk then "flux-conserving"
    else if !soacOk then "soac-deterministic"
    else if !pcOk then "pool-channel-bounds"
    else if !plOk then "plasticity-bounds"
    else if !locOk then "locality-radius"
    else ""
  { ok := allOk, envOk := true, indexBoundsOk := idxOk, clocksOk := clkOk,
    shearOk := shOk, fluxOk := flOk, soacOk := soacOk, poolChannelOk := pcOk,
    plasticityOk := plOk, localityOk := locOk, inferredLocality := locR,
    firstFailure := fail }

/-- Run all Phase 23 static checks on a parsed `DeclProg`. -/
def checkDeclProgReport (p : DeclProg) : DeclCheckReport :=
  match buildDeclEnv p with
  | none =>
      { ok := false, envOk := false, indexBoundsOk := false, clocksOk := false,
        shearOk := false, fluxOk := false, soacOk := false, poolChannelOk := false,
        plasticityOk := false, localityOk := false, inferredLocality := 0,
        firstFailure := "env" }
  | some env => checkDeclProgWithEnv env p

/-- Boolean static checker gate for a `DeclProg`. -/
def checkDeclProg (p : DeclProg) : Bool :=
  (checkDeclProgReport p).ok

/-! ## 9. Phase 23 Anti-Vacuity Witnesses (Positive & Negative Rejection) -/

private def phase23GoodWorld : DeclProg :=
  { name := "GoodPhys"
    items :=
      [ .indexDecl { name := "Cell", kind := .morton3d 8 }
      , .indexDecl { name := "Edge", kind := .neighbors "Cell" 1 }
      , .poolDecl { name := "Agent", maxCap := 16 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .clockDecl { name := "slow", rate := .rate16x }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 100 }
      , .fieldDecl { name := "trace", indexSet := "Cell", ty := .i32, initVal := 0 }
      , .entityDecl { name := "body", indexSet := "Agent", fields := [("pos", .i32), ("vel", .i32)] }
      , .dynamicsDecl {
          name := "step_fast", clk := "fast", locality := 1, rewind := .landauer,
          body :=
            [ .forEach "a" "Agent"
                [ .shear (.entityT "body" "a" "pos") .addEq (.entityField "body" (.var "a") "vel") ]
            , .forEdge "u" "v" "Edge"
                [ .letS "q" (.binop .shr (.binop .sub (.unop .prev (.indexGet "heat" (.var "u")))
                                                       (.unop .prev (.indexGet "heat" (.var "v")))) (.lit 4))
                , .flux "heat" "u" "v" (.var "q")
                ]
            ]
        }
      , .dynamicsDecl {
          name := "step_slow", clk := "slow", locality := 0, rewind := .landauer,
          body :=
            [ .forEach "c" "Cell"
                [ .shear (.fieldT "trace" "c") .xorEq (.unop .hold (.indexGet "heat" (.var "c"))) ]
            ]
        }
      , .lawDecl {
          name := "energy_law", clk := none,
          expr := .binop .eq
            (.soacReduce .add (.lit 0) (.soacMap "c" "Cell" (.indexGet "heat" (.var "c"))))
            (.lit 51200)
        }
      ] }

private def phase23BadIndexWorld : DeclProg :=
  -- Out-of-set index: indexing `heat[Cell]` with `a : Agent`!
  { name := "BadIdx"
    items :=
      [ .indexDecl { name := "Cell", kind := .fin 8 }
      , .poolDecl { name := "Agent", maxCap := 16 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 0 }
      , .dynamicsDecl {
          name := "bad", clk := "fast", locality := 0, rewind := .landauer,
          body := [ .forEach "a" "Agent" [ .letS "x" (.indexGet "heat" (.var "a")) ] ]
        }
      ] }

private def phase23BadClockWorld : DeclProg :=
  -- Unlifted cross-clock read: `step_slow @ slow` reads `heat` (clocked at `fast`) WITHOUT `hold`!
  { name := "BadClk"
    items :=
      [ .indexDecl { name := "Cell", kind := .fin 8 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .clockDecl { name := "slow", rate := .rate16x }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 0 }
      , .fieldDecl { name := "trace", indexSet := "Cell", ty := .i32, initVal := 0 }
      , .dynamicsDecl {
          name := "d_fast", clk := "fast", locality := 0, rewind := .landauer,
          body := [ .forEach "c" "Cell" [ .shear (.fieldT "heat" "c") .addEq (.lit 1) ] ]
        }
      , .dynamicsDecl {
          name := "d_slow", clk := "slow", locality := 0, rewind := .landauer,
          body := [ .forEach "c" "Cell" [ .shear (.fieldT "trace" "c") .addEq (.indexGet "heat" (.var "c")) ] ]
        }
      ] }

private def phase23BadShearWorld : DeclProg :=
  -- Self-referential non-bijective `shear heat[c] += heat[c]` (doubles mod 2^32, loses MSB)!
  { name := "BadShear"
    items :=
      [ .indexDecl { name := "Cell", kind := .fin 8 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 1 }
      , .dynamicsDecl {
          name := "d", clk := "fast", locality := 0, rewind := .landauer,
          body := [ .forEach "c" "Cell" [ .shear (.fieldT "heat" "c") .addEq (.indexGet "heat" (.var "c")) ] ]
        }
      ] }

private def phase23BadFluxLiveReadWorld : DeclProg :=
  -- Live non-`prev` read inside `flux heat[u -> v] = heat[u] >> 4` -> REJECTED!
  { name := "BadFluxPrev"
    items :=
      [ .indexDecl { name := "Cell", kind := .morton3d 4 }
      , .indexDecl { name := "Edge", kind := .neighbors "Cell" 1 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 10 }
      , .dynamicsDecl {
          name := "d", clk := "fast", locality := 1, rewind := .landauer,
          body := [ .forEdge "u" "v" "Edge" [ .flux "heat" "u" "v" (.binop .shr (.indexGet "heat" (.var "u")) (.lit 4)) ] ]
        }
      ] }

private def phase23BadFluxOverflowWorld : DeclProg :=
  -- Unbounded overflowing literal `flux heat[u -> v] = 999999999` -> REJECTED!
  { name := "BadFluxOvf"
    items :=
      [ .indexDecl { name := "Cell", kind := .morton3d 4 }
      , .indexDecl { name := "Edge", kind := .neighbors "Cell" 1 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 10 }
      , .dynamicsDecl {
          name := "d", clk := "fast", locality := 1, rewind := .landauer,
          body := [ .forEdge "u" "v" "Edge" [ .flux "heat" "u" "v" (.lit 999999999) ] ]
        }
      ] }

private def phase23BadSoacWorld : DeclProg :=
  -- Non-associative `reduce(-, 0, ...)` -> REJECTED!
  { name := "BadSoac"
    items :=
      [ .indexDecl { name := "Cell", kind := .fin 8 }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 1 }
      , .lawDecl {
          name := "bad_reduce", clk := none,
          expr := .binop .eq (.soacReduce .sub (.lit 0) (.soacMap "c" "Cell" (.indexGet "heat" (.var "c")))) (.lit 0)
        }
      ] }

private def phase23BadLocalityWorld : DeclProg :=
  -- Under-declared `locality: 1` when `forEdge` iterates `neighbors(Cell, radius: 2)` -> REJECTED!
  { name := "BadLoc"
    items :=
      [ .indexDecl { name := "Cell", kind := .morton3d 4 }
      , .indexDecl { name := "Edge2", kind := .neighbors "Cell" 2 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 1 }
      , .dynamicsDecl {
          name := "d", clk := "fast", locality := 1, rewind := .landauer,
          body := [ .forEdge "u" "v" "Edge2" [ .flux "heat" "u" "v" (.lit 1) ] ]
        }
      ] }

private def phase23BadShearLetAliasWorld : DeclProg :=
  -- Transitive `let`-aliased non-bijective shear `let tmp = heat[c]; shear heat[c] += tmp;` -> REJECTED!
  { name := "BadShearLet"
    items :=
      [ .indexDecl { name := "Cell", kind := .fin 8 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 1 }
      , .dynamicsDecl {
          name := "d", clk := "fast", locality := 0, rewind := .landauer,
          body :=
            [ .forEach "c" "Cell"
                [ .letS "tmp" (.indexGet "heat" (.var "c"))
                , .shear (.fieldT "heat" "c") .addEq (.var "tmp") ] ]
        }
      ] }

private def phase23BadFluxLetAliasWorld : DeclProg :=
  -- Transitive `let`-aliased live non-`prev` flux `let live = heat[u]; let q = live >> 4; flux heat[u -> v] = q;` -> REJECTED!
  { name := "BadFluxLet"
    items :=
      [ .indexDecl { name := "Cell", kind := .morton3d 4 }
      , .indexDecl { name := "Edge", kind := .neighbors "Cell" 1 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 10 }
      , .dynamicsDecl {
          name := "d", clk := "fast", locality := 1, rewind := .landauer,
          body :=
            [ .forEdge "u" "v" "Edge"
                [ .letS "live" (.indexGet "heat" (.var "u"))
                , .letS "q" (.binop .shr (.var "live") (.lit 4))
                , .flux "heat" "u" "v" (.var "q") ] ]
        }
      ] }

private def phase23BadRepeatWorld : DeclProg :=
  -- Unbounded / zero-bound `repeat(max: 0, ...)` -> REJECTED at `"pool-channel-bounds"`!
  { name := "BadRepeat"
    items :=
      [ .stepDecl {
          name := "f", params := [("x", .i32)], retTy := .i32,
          body := .repeatE 0 "acc" (.var "x") (.var "acc")
        }
      ] }

private def phase23BadPlasticityWorld : DeclProg :=
  -- Out-of-range `homeostasis(target_bps: 20000)` (> 10000 bps) -> REJECTED at `"plasticity-bounds"`!
  { name := "BadPlast"
    items :=
      [ .clockDecl { name := "med", rate := .rate4x }
      , .cortexDecl {
          name := "mind", minActive := 64, maxActive := 256,
          entries := [ .plasticity [ .homeostasis 20000 "med" ] ]
        }
      ] }

private theorem checkDeclProgReport_of_env {p : DeclProg} {env : DeclEnv}
    (h : buildDeclEnv p = some env) :
    checkDeclProgReport p = checkDeclProgWithEnv env p := by
  simp only [checkDeclProgReport, h]

/-- **Phase 23 Anti-Vacuity Witnesses**:
    1. Positive witness: `phase23GoodWorld` passes EVERY Phase 23 static check
       (index bounds, multi-rate clocks with `hold`, bijective `shear`, conserving
       `prev`-guarded `flux`, AC `reduce(+)`, capacity bounds, and inferred `locality = 1`),
    2. Negative rejection witnesses covering ALL 8 failure stages + transitive `let` aliasing:
       - Out-of-set index `heat[a]` (`a : Agent` vs `Cell`) fails at `"index-bounds"`,
       - Unlifted cross-clock read fails at `"clocks"`,
       - Direct & `let`-aliased self-referential `shear` fail at `"shear-bijective"`,
       - Direct live, `let`-aliased live, and overflowing `flux` all fail at `"flux-conserving"`,
       - Non-associative `reduce(-)` fails at `"soac-deterministic"`,
       - Zero-bound `repeat(max: 0)` fails at `"pool-channel-bounds"`,
       - Out-of-range `homeostasis(target_bps: 20000)` fails at `"plasticity-bounds"`,
       - Under-declared `locality: 1 < radius: 2` fails at `"locality-radius"`. -/
theorem phase23_anti_vacuity_witnesses :
    (checkDeclProgReport phase23GoodWorld).ok = true ∧
    (checkDeclProgReport phase23GoodWorld).inferredLocality = 1 ∧
    (checkDeclProgReport phase23BadIndexWorld).ok = false ∧
    (checkDeclProgReport phase23BadIndexWorld).firstFailure = "index-bounds" ∧
    (checkDeclProgReport phase23BadClockWorld).ok = false ∧
    (checkDeclProgReport phase23BadClockWorld).firstFailure = "clocks" ∧
    (checkDeclProgReport phase23BadShearWorld).ok = false ∧
    (checkDeclProgReport phase23BadShearWorld).firstFailure = "shear-bijective" ∧
    (checkDeclProgReport phase23BadShearLetAliasWorld).ok = false ∧
    (checkDeclProgReport phase23BadShearLetAliasWorld).firstFailure = "shear-bijective" ∧
    (checkDeclProgReport phase23BadFluxLiveReadWorld).ok = false ∧
    (checkDeclProgReport phase23BadFluxLiveReadWorld).firstFailure = "flux-conserving" ∧
    (checkDeclProgReport phase23BadFluxLetAliasWorld).ok = false ∧
    (checkDeclProgReport phase23BadFluxLetAliasWorld).firstFailure = "flux-conserving" ∧
    (checkDeclProgReport phase23BadFluxOverflowWorld).ok = false ∧
    (checkDeclProgReport phase23BadFluxOverflowWorld).firstFailure = "flux-conserving" ∧
    (checkDeclProgReport phase23BadSoacWorld).ok = false ∧
    (checkDeclProgReport phase23BadSoacWorld).firstFailure = "soac-deterministic" ∧
    (checkDeclProgReport phase23BadRepeatWorld).ok = false ∧
    (checkDeclProgReport phase23BadRepeatWorld).firstFailure = "pool-channel-bounds" ∧
    (checkDeclProgReport phase23BadPlasticityWorld).ok = false ∧
    (checkDeclProgReport phase23BadPlasticityWorld).firstFailure = "plasticity-bounds" ∧
    (checkDeclProgReport phase23BadLocalityWorld).ok = false ∧
    (checkDeclProgReport phase23BadLocalityWorld).firstFailure = "locality-radius" := by
  have hGoodEnv : buildDeclEnv phase23GoodWorld = some
      { indices :=
          [ { name := "Cell", card := 512 }
          , { name := "Edge", card := 13824, neighborBase := some "Cell", neighborRadius := 1 } ]
        pools := [{ name := "Agent", maxCap := 16 }]
        clocks :=
          [ { name := "fast", rate := .rate1x }
          , { name := "slow", rate := .rate16x } ]
        fields :=
          [ { name := "heat", indexSet := "Cell", ty := .i32 }
          , { name := "trace", indexSet := "Cell", ty := .i32 } ]
        entities := [{ name := "body", indexSet := "Agent", fields := [("pos", .i32), ("vel", .i32)] }] } := by decide
  have hIdxEnv : buildDeclEnv phase23BadIndexWorld = some
      { indices := [{ name := "Cell", card := 8 }]
        pools := [{ name := "Agent", maxCap := 16 }]
        clocks := [{ name := "fast", rate := .rate1x }]
        fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  have hClkEnv : buildDeclEnv phase23BadClockWorld = some
      { indices := [{ name := "Cell", card := 8 }]
        clocks :=
          [ { name := "fast", rate := .rate1x }
          , { name := "slow", rate := .rate16x } ]
        fields :=
          [ { name := "heat", indexSet := "Cell", ty := .i32 }
          , { name := "trace", indexSet := "Cell", ty := .i32 } ] } := by decide
  have hShEnv : buildDeclEnv phase23BadShearWorld = some
      { indices := [{ name := "Cell", card := 8 }]
        clocks := [{ name := "fast", rate := .rate1x }]
        fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  have hShLetEnv : buildDeclEnv phase23BadShearLetAliasWorld = some
      { indices := [{ name := "Cell", card := 8 }]
        clocks := [{ name := "fast", rate := .rate1x }]
        fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  have hFlEnv : buildDeclEnv phase23BadFluxLiveReadWorld = some
      { indices :=
          [ { name := "Cell", card := 64 }
          , { name := "Edge", card := 1728, neighborBase := some "Cell", neighborRadius := 1 } ]
        clocks := [{ name := "fast", rate := .rate1x }]
        fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  have hFlLetEnv : buildDeclEnv phase23BadFluxLetAliasWorld = some
      { indices :=
          [ { name := "Cell", card := 64 }
          , { name := "Edge", card := 1728, neighborBase := some "Cell", neighborRadius := 1 } ]
        clocks := [{ name := "fast", rate := .rate1x }]
        fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  have hFoEnv : buildDeclEnv phase23BadFluxOverflowWorld = some
      { indices :=
          [ { name := "Cell", card := 64 }
          , { name := "Edge", card := 1728, neighborBase := some "Cell", neighborRadius := 1 } ]
        clocks := [{ name := "fast", rate := .rate1x }]
        fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  have hSoEnv : buildDeclEnv phase23BadSoacWorld = some
      { indices := [{ name := "Cell", card := 8 }]
        fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  have hRepEnv : buildDeclEnv phase23BadRepeatWorld = some
      { steps := ["f"] } := by decide
  have hPlEnv : buildDeclEnv phase23BadPlasticityWorld = some
      { clocks := [{ name := "med", rate := .rate4x }]
        cortices := [{ name := "mind", minActive := 64, maxActive := 256,
                       entries := [ .plasticity [ .homeostasis 20000 "med" ] ] }] } := by decide
  have hLoEnv : buildDeclEnv phase23BadLocalityWorld = some
      { indices :=
          [ { name := "Cell", card := 64 }
          , { name := "Edge2", card := 8000, neighborBase := some "Cell", neighborRadius := 2 } ]
        clocks := [{ name := "fast", rate := .rate1x }]
        fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  rw [checkDeclProgReport_of_env hGoodEnv,
      checkDeclProgReport_of_env hIdxEnv,
      checkDeclProgReport_of_env hClkEnv,
      checkDeclProgReport_of_env hShEnv,
      checkDeclProgReport_of_env hShLetEnv,
      checkDeclProgReport_of_env hFlEnv,
      checkDeclProgReport_of_env hFlLetEnv,
      checkDeclProgReport_of_env hFoEnv,
      checkDeclProgReport_of_env hSoEnv,
      checkDeclProgReport_of_env hRepEnv,
      checkDeclProgReport_of_env hPlEnv,
      checkDeclProgReport_of_env hLoEnv]
  decide

end WrelaSpec
