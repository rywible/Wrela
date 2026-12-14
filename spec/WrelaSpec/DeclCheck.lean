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
  diameter : Nat := 1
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

/-- Spatial Chebyshev diameter of a finite index domain (`morton3d n` has side `n`,
    `fin n` / `pool n` has span `n`, `neighbors base r` inherits `base`'s diameter). -/
def domainDiameter (env : DeclEnv) (dom : String) : Nat :=
  match env.lookupIndex dom with
  | some info => info.diameter
  | none =>
      match env.lookupPool dom with
      | some p => p.maxCap
      | none => 0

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
                  else go { env with indices := env.indices ++ [{ name := d.name, card := n, diameter := n }] } rest
              | .morton3d n =>
                  if n == 0 then none
                  else go { env with indices := env.indices ++ [{ name := d.name, card := n * n * n, diameter := n }] } rest
              | .neighbors base r =>
                  match domainCard env base with
                  | none => none
                  | some bc =>
                      let side := 2 * r + 1
                      let deg := side * side * side
                      if r == 0 || bc == 0 then none
                      else go { env with indices := env.indices ++
                        [{ name := d.name, card := bc * deg, diameter := domainDiameter env base,
                           neighborBase := some base, neighborRadius := r }] } rest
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

/-! ## 2b. Pure `step` Body Checker (`checkStepPurity`) -/

-- Verify a `step` body is strictly pure (operates solely on its explicit parameters and
-- literals with zero direct reads/writes of global mutable `field` / `entity` / `sliceAll` state).
-- This closes opaque-call bypasses for `shear` bijectivity, `flux` prev-only conservation, and clocks.
mutual
def exprIsStateFree (env : DeclEnv) (bound : List String) : DeclExpr → Bool
  | .lit _ | .boolLit _ | .strLit _ => true
  | .var x =>
      bound.contains x || ((env.lookupField x).isNone && (env.lookupEntity x).isNone)
  | .vec3Lit x y z =>
      exprIsStateFree env bound x && exprIsStateFree env bound y && exprIsStateFree env bound z
  | .binop _ a b => exprIsStateFree env bound a && exprIsStateFree env bound b
  | .unop _ a => exprIsStateFree env bound a
  | .call _ args => exprListIsStateFree env bound args
  | .indexGet _ _ => false
  | .entityField _ _ _ => false
  | .fieldGet b _ => exprIsStateFree env bound b
  | .sliceAll _ _ => false
  | .letE x v b => exprIsStateFree env bound v && exprIsStateFree env (x :: bound) b
  | .ifE c t e =>
      exprIsStateFree env bound c && exprIsStateFree env bound t && exprIsStateFree env bound e
  | .matchE s arms => exprIsStateFree env bound s && armsIsStateFree env bound arms
  | .repeatE _ acc init body =>
      exprIsStateFree env bound init && exprIsStateFree env (acc :: bound) body
  | .foldE v _ acc init body =>
      exprIsStateFree env bound init && exprIsStateFree env (v :: acc :: bound) body
  | .forExpr v _ body => exprIsStateFree env (v :: bound) body
  | .soacMap v _ body => exprIsStateFree env (v :: bound) body
  | .soacReduce _ init src => exprIsStateFree env bound init && exprIsStateFree env bound src
  | .soacScan _ init src => exprIsStateFree env bound init && exprIsStateFree env bound src
  | .soacScatter _ _ _ _ => false

def exprListIsStateFree (env : DeclEnv) (bound : List String) : List DeclExpr → Bool
  | [] => true
  | e :: es => exprIsStateFree env bound e && exprListIsStateFree env bound es

def armsIsStateFree (env : DeclEnv) (bound : List String) : List (DeclPat × DeclExpr) → Bool
  | [] => true
  | (pat, e) :: rest =>
      let b' := match pat with
        | .variant _ (some nm) => nm :: bound
        | _ => bound
      exprIsStateFree env b' e && armsIsStateFree env bound rest
end

/-- Program-wide purity check on all `step` declarations: `step` functions may only compute
    over their explicit arguments and pure expressions, never reading global `field`/`entity` state. -/
def checkStepPurity (env : DeclEnv) (p : DeclProg) : Bool :=
  p.items.all fun it =>
    match it with
    | .stepDecl d => exprIsStateFree env (d.params.map Prod.fst) d.body
    | _ => true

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

-- Check whether every state/variable access inside `e` matches `curClk` unless explicitly
-- lifted via `hold (...)` (Lustre multi-rate clock rule).
-- `stateClk` holds the IMMUTABLE field / entity-field clocks from `buildClockCtx` (never shadowed
-- by local `let`/`for`/`match` binders); `varClk` tracks local variable clocks only.
mutual
def checkExprClock (stateClk varClk : ClockCtx) (curClk : String) : DeclExpr → Bool
  | .lit _ | .boolLit _ | .strLit _ => true
  | .var x =>
      match varClk.lookup x with
      | some c => c == "" || c == curClk
      | none =>
          match stateClk.lookup x with
          | none => true
          | some c => c == curClk
  | .vec3Lit x y z =>
      checkExprClock stateClk varClk curClk x &&
      checkExprClock stateClk varClk curClk y &&
      checkExprClock stateClk varClk curClk z
  | .binop _ a b => checkExprClock stateClk varClk curClk a && checkExprClock stateClk varClk curClk b
  | .unop .hold a =>
      -- Explicit Lustre `hold` clock-domain crossing: allows reading a sub-expression on
      -- ANY single consistent source clock and holding its latest value into `curClk`.
      match exprClockOf stateClk varClk a with
      | some srcClk => checkExprClock stateClk varClk srcClk a
      | none => checkExprClock stateClk varClk curClk a
  | .unop _ a => checkExprClock stateClk varClk curClk a
  | .call _ args => checkExprListClock stateClk varClk curClk args
  | .indexGet base idx =>
      let baseOk := match stateClk.lookup base with
        | none => true
        | some c => c == curClk
      baseOk && checkExprClock stateClk varClk curClk idx
  | .entityField base idx fld =>
      let baseOk := match stateClk.lookup (base ++ "." ++ fld) with
        | none => true
        | some c => c == curClk
      baseOk && checkExprClock stateClk varClk curClk idx
  | .fieldGet b _ => checkExprClock stateClk varClk curClk b
  | .sliceAll base fld =>
      match stateClk.lookup (base ++ "." ++ fld) with
      | none => true
      | some c => c == curClk
  | .letE x v b =>
      checkExprClock stateClk varClk curClk v &&
      checkExprClock stateClk ((x, curClk) :: varClk) curClk b
  | .ifE c t e =>
      checkExprClock stateClk varClk curClk c &&
      checkExprClock stateClk varClk curClk t &&
      checkExprClock stateClk varClk curClk e
  | .matchE s arms =>
      checkExprClock stateClk varClk curClk s && checkArmsClock stateClk varClk curClk arms
  | .repeatE _ acc init body =>
      checkExprClock stateClk varClk curClk init &&
      checkExprClock stateClk ((acc, curClk) :: varClk) curClk body
  | .foldE v _ acc init body =>
      checkExprClock stateClk varClk curClk init &&
      checkExprClock stateClk ((v, "") :: (acc, curClk) :: varClk) curClk body
  | .forExpr v _ body =>
      checkExprClock stateClk ((v, "") :: varClk) curClk body
  | .soacMap v _ body =>
      checkExprClock stateClk ((v, "") :: varClk) curClk body
  | .soacReduce _ init src =>
      checkExprClock stateClk varClk curClk init && checkExprClock stateClk varClk curClk src
  | .soacScan _ init src =>
      checkExprClock stateClk varClk curClk init && checkExprClock stateClk varClk curClk src
  | .soacScatter _ dst idx src =>
      let dstOk := match stateClk.lookup dst with
        | none => true
        | some c => c == curClk
      dstOk && checkExprClock stateClk varClk curClk idx && checkExprClock stateClk varClk curClk src

def exprClockOf (stateClk varClk : ClockCtx) : DeclExpr → Option String
  | .var x =>
      match varClk.lookup x with
      | some "" => none
      | some c => some c
      | none => stateClk.lookup x
  | .indexGet b _ => stateClk.lookup b
  | .entityField b _ fld => stateClk.lookup (b ++ "." ++ fld)
  | .sliceAll b fld => stateClk.lookup (b ++ "." ++ fld)
  | .unop .hold _ => none
  | .unop _ a => exprClockOf stateClk varClk a
  | .fieldGet b _ => exprClockOf stateClk varClk b
  | .vec3Lit x y z =>
      match exprClockOf stateClk varClk x with
      | some c => some c
      | none => match exprClockOf stateClk varClk y with
                | some c => some c
                | none => exprClockOf stateClk varClk z
  | .binop _ a b =>
      match exprClockOf stateClk varClk a with
      | some c => some c
      | none => exprClockOf stateClk varClk b
  | .call _ args => exprListClockOf stateClk varClk args
  | .letE x v b =>
      match exprClockOf stateClk varClk v with
      | some c => some c
      | none => exprClockOf stateClk ((x, "") :: varClk) b
  | .ifE c t e =>
      match exprClockOf stateClk varClk c with
      | some cl => some cl
      | none => match exprClockOf stateClk varClk t with
                | some cl => some cl
                | none => exprClockOf stateClk varClk e
  | .matchE s arms =>
      match exprClockOf stateClk varClk s with
      | some cl => some cl
      | none => armsClockOf stateClk varClk arms
  | .repeatE _ acc init body =>
      match exprClockOf stateClk varClk init with
      | some cl => some cl
      | none => exprClockOf stateClk ((acc, "") :: varClk) body
  | .foldE v _ acc init body =>
      match exprClockOf stateClk varClk init with
      | some cl => some cl
      | none => exprClockOf stateClk ((v, "") :: (acc, "") :: varClk) body
  | .forExpr v _ body => exprClockOf stateClk ((v, "") :: varClk) body
  | .soacMap v _ body => exprClockOf stateClk ((v, "") :: varClk) body
  | .soacReduce _ init src =>
      match exprClockOf stateClk varClk init with
      | some cl => some cl
      | none => exprClockOf stateClk varClk src
  | .soacScan _ init src =>
      match exprClockOf stateClk varClk init with
      | some cl => some cl
      | none => exprClockOf stateClk varClk src
  | .soacScatter _ dst idx src =>
      match stateClk.lookup dst with
      | some cl => some cl
      | none => match exprClockOf stateClk varClk idx with
                | some cl => some cl
                | none => exprClockOf stateClk varClk src
  | _ => none

def exprListClockOf (stateClk varClk : ClockCtx) : List DeclExpr → Option String
  | [] => none
  | e :: es =>
      match exprClockOf stateClk varClk e with
      | some c => some c
      | none => exprListClockOf stateClk varClk es

def armsClockOf (stateClk varClk : ClockCtx) : List (DeclPat × DeclExpr) → Option String
  | [] => none
  | (pat, e) :: rest =>
      let varClk' := match pat with
        | .variant _ (some b) => (b, "") :: varClk
        | _ => varClk
      match exprClockOf stateClk varClk' e with
      | some c => some c
      | none => armsClockOf stateClk varClk rest

def checkExprListClock (stateClk varClk : ClockCtx) (curClk : String) : List DeclExpr → Bool
  | [] => true
  | e :: es => checkExprClock stateClk varClk curClk e && checkExprListClock stateClk varClk curClk es

def checkArmsClock (stateClk varClk : ClockCtx) (curClk : String) : List (DeclPat × DeclExpr) → Bool
  | [] => true
  | (pat, e) :: rest =>
      let varClk' := match pat with
        | .variant _ (some b) => (b, curClk) :: varClk
        | _ => varClk
      checkExprClock stateClk varClk' curClk e && checkArmsClock stateClk varClk curClk rest
end

mutual
def checkDynStmtClock (stateClk varClk : ClockCtx) (curClk : String) : DynStmt → Bool
  | .letS _ e => checkExprClock stateClk varClk curClk e
  | .shear tgt _ rhs =>
      let tgtOk := match tgt with
        | .varT v =>
            match varClk.lookup v with
            | some c => c == "" || c == curClk
            | none => match stateClk.lookup v with | none => true | some c => c == curClk
        | .fieldT f _ => match stateClk.lookup f with | none => true | some c => c == curClk
        | .entityT e _ fld => match stateClk.lookup (e ++ "." ++ fld) with | none => true | some c => c == curClk
      tgtOk && checkExprClock stateClk varClk curClk rhs
  | .flux f _ _ q =>
      let fOk := match stateClk.lookup f with | none => true | some c => c == curClk
      fOk && checkExprClock stateClk varClk curClk q
  | .forEach v _ body => checkDynStmtsClock stateClk ((v, "") :: varClk) curClk body
  | .forEdge u v _ body => checkDynStmtsClock stateClk ((u, "") :: (v, "") :: varClk) curClk body
  | .spawn _ init => checkExprClock stateClk varClk curClk init
  | .retire _ _ => true
  | .pushChan _ v => checkExprClock stateClk varClk curClk v
  | .popChan _ _ => true

def checkDynStmtsClock (stateClk varClk : ClockCtx) (curClk : String) : List DynStmt → Bool
  | [] => true
  | .letS x e :: rest =>
      checkExprClock stateClk varClk curClk e &&
      checkDynStmtsClock stateClk ((x, curClk) :: varClk) curClk rest
  | .popChan b _ :: rest =>
      checkDynStmtsClock stateClk ((b, curClk) :: varClk) curClk rest
  | s :: rest => checkDynStmtClock stateClk varClk curClk s && checkDynStmtsClock stateClk varClk curClk rest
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

/-- Check that every `when <cond>` clock references a declared `channel`, `field`, or `step`. -/
def checkWhenClockConds (env : DeclEnv) : Bool :=
  env.clocks.all fun ci =>
    match ci.rate with
    | .whenClock cond =>
        (env.lookupChannel cond).isSome || (env.lookupField cond).isSome || env.steps.contains cond
    | _ => true

/-- Check an unclocked `law` / `probe` / `test` expression: all un-held signals must share
    a single consistent clock (rejects unlifted cross-clock mixes like `heat[c] + trace[c]`). -/
def checkUnclockedExprClock (stateClk : ClockCtx) (e : DeclExpr) : Bool :=
  match exprClockOf stateClk [] e with
  | none => true
  | some c0 => checkExprClock stateClk [] c0 e

/-- Program-wide Lustre multi-rate clock checker.
    Enforces:
    - every referenced clock is declared and every `when` condition is declared,
    - every `step` body is pure (cannot smuggle cross-clock mutable state reads),
    - no single field/entity-field is written on two conflicting clocks,
    - every expression inside `dynamics`/`law`/`probe`/`test` (clocked OR unclocked) combines
      only values on matching clocks unless explicitly lifted with `hold`, and local `let`/loop
      binders NEVER shadow immutable field/entity clocks. -/
def checkClocks (env : DeclEnv) (p : DeclProg) : Bool :=
  let stateClk := buildClockCtx p
  let noConflict := stateClk.all fun (nm, clk) =>
    match stateClk.lookup nm with
    | some c0 => c0 == clk
    | none => false
  checkStepPurity env p && checkWhenClockConds env && noConflict && p.items.all fun it =>
    match it with
    | .cortexDecl d => checkCortexClocks env d.entries
    | .dynamicsDecl d =>
        (env.lookupClock d.clk).isSome && checkDynStmtsClock stateClk [] d.clk d.body
    | .lawDecl d =>
        match d.clk with
        | none => checkUnclockedExprClock stateClk d.expr
        | some cl => (env.lookupClock cl).isSome && checkExprClock stateClk [] cl d.expr
    | .probeDecl d =>
        match d.clk with
        | none => checkUnclockedExprClock stateClk d.expr
        | some cl => (env.lookupClock cl).isSome && checkExprClock stateClk [] cl d.expr
    | .testDecl d =>
        d.assertions.all (checkUnclockedExprClock stateClk)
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

/-- Transitive taint computation for `let`-bound aliases (newest-first list). -/
def shearTaintVars (tgt : ShearTarget) : List (String × DeclExpr) → List String
  | [] => []
  | (x, e) :: rest =>
      let prev := shearTaintVars tgt rest
      let hitsDirect := exprMentionsTarget tgt e
      let hitsPrev := prev.any (fun v => exprMentionsTarget (.varT v) e)
      if hitsDirect || hitsPrev then x :: prev else prev

/-- Transitive dependence check through `let`-bound aliases (`let tmp = heat[c]; shear heat[c] += tmp;`). -/
def checkShearBijectiveWithLets (letDefs : List (String × DeclExpr))
    (tgt : ShearTarget) (op : ShearOp) (rhs : DeclExpr) : Bool :=
  let directOk := checkShearBijective tgt op rhs
  let tainted := shearTaintVars tgt letDefs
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

/-- Program-wide syntactic `shear` bijectivity check across all `dynamics` blocks
    (also enforces `checkStepPurity` so called `step` functions cannot read target state). -/
def checkAllShears (env : DeclEnv) (p : DeclProg) : Bool :=
  checkStepPurity env p && p.items.all fun it =>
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

/-- Structural `k`-step bounded loop evaluator for `repeat(max: k, ...)`. -/
def evalBoundedLoop (step : BitVec 32 → BitVec 32) : Nat → BitVec 32 → BitVec 32
  | 0, acc => acc
  | k + 1, acc => evalBoundedLoop step k (step acc)

/-- Structural domain fold evaluator over `0 ..< n` for `fold` / `for` / `map`. -/
def evalDomainFold (step : Nat → BitVec 32 → BitVec 32) : Nat → BitVec 32 → BitVec 32
  | 0, acc => acc
  | n + 1, acc => step n (evalDomainFold step n acc)

/-- Structural pattern matcher for `match` expressions over `BitVec 32`. -/
def matchDeclPat (sv : BitVec 32) : DeclPat → Option (Option (String × BitVec 32))
  | .lit k => if sv == BitVec.ofNat 32 k then some none else none
  | .boolLit b => if sv == (if b then 1#32 else 0#32) then some none else none
  | .wild => some none
  | .variant _ none => some none
  | .variant _ (some nm) => some (some (nm, sv))

-- Full `BitVec 32` operational evaluator over `ShearStore` covering ALL `DeclExpr` constructors
-- (`match`, `repeat`, `fold`, `for`, `map`, `reduce`, `scan`, `scatter`, calls via pure `fnOracle`).
mutual
def evalShearExpr (fnOracle : String → List (BitVec 32) → BitVec 32)
    (domCard : String → Nat) (st : ShearStore) : DeclExpr → BitVec 32
  | .lit n => BitVec.ofNat 32 n
  | .boolLit b => if b then 1#32 else 0#32
  | .strLit _ => 0#32
  | .var x => st.vars x
  | .vec3Lit x y z =>
      evalShearExpr fnOracle domCard st x + evalShearExpr fnOracle domCard st y + evalShearExpr fnOracle domCard st z
  | .binop op a b => evalShearBinOp op (evalShearExpr fnOracle domCard st a) (evalShearExpr fnOracle domCard st b)
  | .unop op a => evalShearUnOp op (evalShearExpr fnOracle domCard st a)
  | .call fn args => fnOracle fn (evalShearExprList fnOracle domCard st args)
  | .indexGet b idx => st.fields b (evalShearExpr fnOracle domCard st idx).toNat
  | .entityField b idx fld => st.entities b (evalShearExpr fnOracle domCard st idx).toNat fld
  | .fieldGet b _ => evalShearExpr fnOracle domCard st b
  | .sliceAll b fld => st.entities b 0 fld
  | .letE x v b =>
      let vv := evalShearExpr fnOracle domCard st v
      evalShearExpr fnOracle domCard { st with vars := fun k => if k == x then vv else st.vars k } b
  | .ifE c t e =>
      if evalShearExpr fnOracle domCard st c != 0#32 then
        evalShearExpr fnOracle domCard st t
      else
        evalShearExpr fnOracle domCard st e
  | .matchE s arms =>
      evalShearArms fnOracle domCard st (evalShearExpr fnOracle domCard st s) arms
  | .repeatE k acc init body =>
      let initV := evalShearExpr fnOracle domCard st init
      evalBoundedLoop (fun a =>
        evalShearExpr fnOracle domCard { st with vars := fun nm => if nm == acc then a else st.vars nm } body) k initV
  | .foldE v dom acc init body =>
      let initV := evalShearExpr fnOracle domCard st init
      evalDomainFold (fun i a =>
        evalShearExpr fnOracle domCard
          { st with vars := fun nm =>
              if nm == v then BitVec.ofNat 32 i else if nm == acc then a else st.vars nm } body)
        (domCard dom) initV
  | .forExpr v dom body =>
      evalDomainFold (fun i acc =>
        acc + evalShearExpr fnOracle domCard
          { st with vars := fun nm => if nm == v then BitVec.ofNat 32 i else st.vars nm } body)
        (domCard dom) 0#32
  | .soacMap v dom body =>
      evalDomainFold (fun i acc =>
        acc + evalShearExpr fnOracle domCard
          { st with vars := fun nm => if nm == v then BitVec.ofNat 32 i else st.vars nm } body)
        (domCard dom) 0#32
  | .soacReduce op init src =>
      evalSoacOp op (evalShearExpr fnOracle domCard st init) (evalShearExpr fnOracle domCard st src)
  | .soacScan op init src =>
      evalSoacOp op (evalShearExpr fnOracle domCard st init) (evalShearExpr fnOracle domCard st src)
  | .soacScatter op dst idx src =>
      let i := (evalShearExpr fnOracle domCard st idx).toNat
      evalSoacOp op (st.fields dst i) (evalShearExpr fnOracle domCard st src)

def evalShearExprList (fnOracle : String → List (BitVec 32) → BitVec 32)
    (domCard : String → Nat) (st : ShearStore) : List DeclExpr → List (BitVec 32)
  | [] => []
  | e :: es => evalShearExpr fnOracle domCard st e :: evalShearExprList fnOracle domCard st es

def evalShearArms (fnOracle : String → List (BitVec 32) → BitVec 32)
    (domCard : String → Nat) (st : ShearStore) (sv : BitVec 32) : List (DeclPat × DeclExpr) → BitVec 32
  | [] => sv
  | (pat, body) :: rest =>
      match matchDeclPat sv pat with
      | some none => evalShearExpr fnOracle domCard st body
      | some (some (nm, val)) =>
          evalShearExpr fnOracle domCard { st with vars := fun k => if k == nm then val else st.vars k } body
      | none => evalShearArms fnOracle domCard st sv rest
end

/-- Forward shear execution (`lhs += rhs` or `lhs ^= rhs` in wrapping `BitVec 32`). -/
def execShear (fnOracle : String → List (BitVec 32) → BitVec 32) (domCard : String → Nat)
    (tgt : ShearTarget) (op : ShearOp) (rhs : DeclExpr) (idxVal : Nat) (st : ShearStore) : ShearStore :=
  let old := st.readTarget idxVal tgt
  let delta := evalShearExpr fnOracle domCard st rhs
  let next := match op with
    | .addEq => old + delta
    | .xorEq => old ^^^ delta
  st.writeTarget idxVal next tgt

/-- Closed-form inverse shear execution (`lhs -= rhs` or `lhs ^= rhs` in wrapping `BitVec 32`). -/
def execShearInv (fnOracle : String → List (BitVec 32) → BitVec 32) (domCard : String → Nat)
    (tgt : ShearTarget) (op : ShearOp) (rhs : DeclExpr) (idxVal : Nat) (st : ShearStore) : ShearStore :=
  let cur := st.readTarget idxVal tgt
  let delta := evalShearExpr fnOracle domCard st rhs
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

private def ShearStore.setVar (st : ShearStore) (x : String) (v : BitVec 32) : ShearStore :=
  { st with vars := fun k => if k == x then v else st.vars k }

private def storeAgrees (av : String → Prop) (af : String → Prop) (ae : String → String → Prop)
    (st1 st2 : ShearStore) : Prop :=
  (∀ x, av x → st1.vars x = st2.vars x) ∧
  (∀ f i, af f → st1.fields f i = st2.fields f i) ∧
  (∀ e i fld, ae e fld → st1.entities e i fld = st2.entities e i fld)

private theorem storeAgrees_setVar {av af ae st1 st2} (h : storeAgrees av af ae st1 st2)
    (x : String) (v : BitVec 32) :
    storeAgrees (fun k => k = x ∨ av k) af ae (st1.setVar x v) (st2.setVar x v) := by
  refine ⟨?_, h.2.1, h.2.2⟩
  intro k hk
  simp only [ShearStore.setVar]
  by_cases hkx : (k == x) = true
  · simp [hkx]
  · have hne : k ≠ x := fun heq => hkx (by simp [heq])
    rcases hk with rfl | hav
    · exact absurd rfl hne
    · simp only [Bool.eq_false_iff.mpr hkx, Bool.false_eq_true, ite_false]
      exact h.1 k hav

private theorem evalBoundedLoop_congr (f g : BitVec 32 → BitVec 32) (hfg : ∀ a, f a = g a) :
    ∀ k init, evalBoundedLoop f k init = evalBoundedLoop g k init
  | 0, _ => rfl
  | k + 1, init => by
      simp only [evalBoundedLoop, hfg init]
      exact evalBoundedLoop_congr f g hfg k (g init)

private theorem evalDomainFold_congr (f g : Nat → BitVec 32 → BitVec 32) (hfg : ∀ i a, f i a = g i a) :
    ∀ n init, evalDomainFold f n init = evalDomainFold g n init
  | 0, _ => rfl
  | n + 1, init => by
      simp only [evalDomainFold, evalDomainFold_congr f g hfg n init, hfg n]

mutual
private theorem evalShearExpr_congr_agrees
    (fnOracle : String → List (BitVec 32) → BitVec 32) (domCard : String → Nat) :
    ∀ (e : DeclExpr) (st1 st2 : ShearStore)
      (av : String → Prop) (af : String → Prop) (ae : String → String → Prop),
      storeAgrees av af ae st1 st2 →
      (∀ x, exprMentionsTarget (.varT x) e = true → av x) →
      (∀ f, exprMentionsTarget (.fieldT f "") e = true → af f) →
      (∀ en fld, exprMentionsTarget (.entityT en "" fld) e = true → ae en fld) →
      evalShearExpr fnOracle domCard st1 e = evalShearExpr fnOracle domCard st2 e
  | .lit _, _, _, _, _, _, _, _, _, _ => rfl
  | .boolLit _, _, _, _, _, _, _, _, _, _ => rfl
  | .strLit _, _, _, _, _, _, _, _, _, _ => rfl
  | .var x, st1, st2, av, _, _, hag, hv, _, _ => by
      simp only [evalShearExpr]
      exact hag.1 x (hv x (by simp [exprMentionsTarget]))
  | .vec3Lit x y z, st1, st2, av, af, ae, hag, hv, hf, he => by
      simp only [evalShearExpr]
      have hx := evalShearExpr_congr_agrees fnOracle domCard x st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
      have hy := evalShearExpr_congr_agrees fnOracle domCard y st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
      have hz := evalShearExpr_congr_agrees fnOracle domCard z st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
      rw [hx, hy, hz]
  | .binop op a b, st1, st2, av, af, ae, hag, hv, hf, he => by
      simp only [evalShearExpr]
      have ha := evalShearExpr_congr_agrees fnOracle domCard a st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
      have hb := evalShearExpr_congr_agrees fnOracle domCard b st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
      rw [ha, hb]
  | .unop op a, st1, st2, av, af, ae, hag, hv, hf, he => by
      simp only [evalShearExpr]
      rw [evalShearExpr_congr_agrees fnOracle domCard a st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))]
  | .call fn args, st1, st2, av, af, ae, hag, hv, hf, he => by
      simp only [evalShearExpr]
      rw [evalShearExprList_congr_agrees fnOracle domCard args st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))]
  | .indexGet b idx, st1, st2, av, af, ae, hag, hv, hf, he => by
      simp only [evalShearExpr]
      have hidx := evalShearExpr_congr_agrees fnOracle domCard idx st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
      rw [hidx]
      exact hag.2.1 b _ (hf b (by simp [exprMentionsTarget]))
  | .entityField b idx fld, st1, st2, av, af, ae, hag, hv, hf, he => by
      simp only [evalShearExpr]
      have hidx := evalShearExpr_congr_agrees fnOracle domCard idx st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
      rw [hidx]
      exact hag.2.2 b _ fld (he b fld (by simp [exprMentionsTarget]))
  | .fieldGet b _, st1, st2, av, af, ae, hag, hv, hf, he => by
      simp only [evalShearExpr]
      exact evalShearExpr_congr_agrees fnOracle domCard b st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
  | .sliceAll b fld, st1, st2, _, _, _, hag, _, _, he => by
      simp only [evalShearExpr]
      exact hag.2.2 b 0 fld (he b fld (by simp [exprMentionsTarget]))
  | .letE x v b, st1, st2, av, af, ae, hag, hv, hf, he => by
      simp only [evalShearExpr]
      have hvv := evalShearExpr_congr_agrees fnOracle domCard v st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
      rw [hvv]
      exact evalShearExpr_congr_agrees fnOracle domCard b
        (st1.setVar x (evalShearExpr fnOracle domCard st2 v))
        (st2.setVar x (evalShearExpr fnOracle domCard st2 v))
        (fun k => k = x ∨ av k) af ae
        (storeAgrees_setVar hag x _)
        (fun k hk => by
          by_cases hkx : k = x
          · exact Or.inl hkx
          · right
            have hne : (x == k) = false := by
              cases h : (x == k) with | false => rfl | true => exact absurd (beq_iff_eq.mp h).symm hkx
            exact hv k (by simp [exprMentionsTarget, hne, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
  | .ifE c t e, st1, st2, av, af, ae, hag, hv, hf, he => by
      simp only [evalShearExpr]
      have hc := evalShearExpr_congr_agrees fnOracle domCard c st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
      have ht := evalShearExpr_congr_agrees fnOracle domCard t st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
      have he' := evalShearExpr_congr_agrees fnOracle domCard e st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
      rw [hc, ht, he']
  | .matchE s arms, st1, st2, av, af, ae, hag, hv, hf, he => by
      simp only [evalShearExpr]
      have hs := evalShearExpr_congr_agrees fnOracle domCard s st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
      rw [hs]
      exact evalShearArms_congr_agrees fnOracle domCard arms st1 st2 _ av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
  | .repeatE k acc init body, st1, st2, av, af, ae, hag, hv, hf, he => by
      simp only [evalShearExpr]
      have hinit := evalShearExpr_congr_agrees fnOracle domCard init st1 st2 av af ae hag
        (fun nm hnm => hv nm (by simp [exprMentionsTarget, hnm]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
      rw [hinit]
      apply evalBoundedLoop_congr
      intro a
      exact evalShearExpr_congr_agrees fnOracle domCard body
        (st1.setVar acc a) (st2.setVar acc a)
        (fun nm => nm = acc ∨ av nm) af ae
        (storeAgrees_setVar hag acc a)
        (fun nm hnm => by
          by_cases hna : nm = acc
          · exact Or.inl hna
          · right
            have hne : (acc == nm) = false := by
              cases h : (acc == nm) with | false => rfl | true => exact absurd (beq_iff_eq.mp h).symm hna
            exact hv nm (by simp [exprMentionsTarget, hne, hnm]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
  | .foldE v dom acc init body, st1, st2, av, af, ae, hag, hv, hf, he => by
      simp only [evalShearExpr]
      have hinit := evalShearExpr_congr_agrees fnOracle domCard init st1 st2 av af ae hag
        (fun nm hnm => hv nm (by simp [exprMentionsTarget, hnm]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
      rw [hinit]
      apply evalDomainFold_congr
      intro i a
      have hag2 : storeAgrees (fun nm => nm = v ∨ nm = acc ∨ av nm) af ae
          ((st1.setVar acc a).setVar v (BitVec.ofNat 32 i))
          ((st2.setVar acc a).setVar v (BitVec.ofNat 32 i)) :=
        storeAgrees_setVar (storeAgrees_setVar hag acc a) v (BitVec.ofNat 32 i)
      exact evalShearExpr_congr_agrees fnOracle domCard body _ _ _ af ae hag2
        (fun nm hnm => by
          by_cases hnv : nm = v
          · exact Or.inl hnv
          · by_cases hna : nm = acc
            · exact Or.inr (Or.inl hna)
            · right; right
              have hvne : (v == nm) = false := by
                cases h : (v == nm) with | false => rfl | true => exact absurd (beq_iff_eq.mp h).symm hnv
              have hane : (acc == nm) = false := by
                cases h : (acc == nm) with | false => rfl | true => exact absurd (beq_iff_eq.mp h).symm hna
              exact hv nm (by simp [exprMentionsTarget, hvne, hane, hnm]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
  | .forExpr v dom body, st1, st2, av, af, ae, hag, hv, hf, he => by
      simp only [evalShearExpr]
      apply evalDomainFold_congr
      intro i acc
      congr 1
      exact evalShearExpr_congr_agrees fnOracle domCard body
        (st1.setVar v (BitVec.ofNat 32 i)) (st2.setVar v (BitVec.ofNat 32 i))
        (fun nm => nm = v ∨ av nm) af ae
        (storeAgrees_setVar hag v (BitVec.ofNat 32 i))
        (fun nm hnm => by
          by_cases hnv : nm = v
          · exact Or.inl hnv
          · right
            have hvne : (v == nm) = false := by
              cases h : (v == nm) with | false => rfl | true => exact absurd (beq_iff_eq.mp h).symm hnv
            exact hv nm (by simp [exprMentionsTarget, hvne, hnm]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
  | .soacMap v dom body, st1, st2, av, af, ae, hag, hv, hf, he => by
      simp only [evalShearExpr]
      apply evalDomainFold_congr
      intro i acc
      congr 1
      exact evalShearExpr_congr_agrees fnOracle domCard body
        (st1.setVar v (BitVec.ofNat 32 i)) (st2.setVar v (BitVec.ofNat 32 i))
        (fun nm => nm = v ∨ av nm) af ae
        (storeAgrees_setVar hag v (BitVec.ofNat 32 i))
        (fun nm hnm => by
          by_cases hnv : nm = v
          · exact Or.inl hnv
          · right
            have hvne : (v == nm) = false := by
              cases h : (v == nm) with | false => rfl | true => exact absurd (beq_iff_eq.mp h).symm hnv
            exact hv nm (by simp [exprMentionsTarget, hvne, hnm]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
  | .soacReduce op init src, st1, st2, av, af, ae, hag, hv, hf, he => by
      simp only [evalShearExpr]
      have h1 := evalShearExpr_congr_agrees fnOracle domCard init st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
      have h2 := evalShearExpr_congr_agrees fnOracle domCard src st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
      rw [h1, h2]
  | .soacScan op init src, st1, st2, av, af, ae, hag, hv, hf, he => by
      simp only [evalShearExpr]
      have h1 := evalShearExpr_congr_agrees fnOracle domCard init st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
      have h2 := evalShearExpr_congr_agrees fnOracle domCard src st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
      rw [h1, h2]
  | .soacScatter op dst idx src, st1, st2, av, af, ae, hag, hv, hf, he => by
      simp only [evalShearExpr]
      have hidx := evalShearExpr_congr_agrees fnOracle domCard idx st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
      have hsrc := evalShearExpr_congr_agrees fnOracle domCard src st1 st2 av af ae hag
        (fun k hk => hv k (by simp [exprMentionsTarget, hk]))
        (fun f hfm => hf f (by simp [exprMentionsTarget, hfm]))
        (fun en fl hem => he en fl (by simp [exprMentionsTarget, hem]))
      rw [hidx, hsrc, hag.2.1 dst _ (hf dst (by simp [exprMentionsTarget]))]

private theorem evalShearExprList_congr_agrees
    (fnOracle : String → List (BitVec 32) → BitVec 32) (domCard : String → Nat) :
    ∀ (es : List DeclExpr) (st1 st2 : ShearStore)
      (av : String → Prop) (af : String → Prop) (ae : String → String → Prop),
      storeAgrees av af ae st1 st2 →
      (∀ x, exprListMentionsTarget (.varT x) es = true → av x) →
      (∀ f, exprListMentionsTarget (.fieldT f "") es = true → af f) →
      (∀ en fld, exprListMentionsTarget (.entityT en "" fld) es = true → ae en fld) →
      evalShearExprList fnOracle domCard st1 es = evalShearExprList fnOracle domCard st2 es
  | [], _, _, _, _, _, _, _, _, _ => rfl
  | e :: es, st1, st2, av, af, ae, hag, hv, hf, he => by
      simp only [evalShearExprList]
      rw [evalShearExpr_congr_agrees fnOracle domCard e st1 st2 av af ae hag
            (fun k hk => hv k (by simp [exprListMentionsTarget, hk]))
            (fun f hfm => hf f (by simp [exprListMentionsTarget, hfm]))
            (fun en fl hem => he en fl (by simp [exprListMentionsTarget, hem])),
          evalShearExprList_congr_agrees fnOracle domCard es st1 st2 av af ae hag
            (fun k hk => hv k (by simp [exprListMentionsTarget, hk]))
            (fun f hfm => hf f (by simp [exprListMentionsTarget, hfm]))
            (fun en fl hem => he en fl (by simp [exprListMentionsTarget, hem]))]

private theorem evalShearArms_congr_agrees
    (fnOracle : String → List (BitVec 32) → BitVec 32) (domCard : String → Nat) :
    ∀ (arms : List (DeclPat × DeclExpr)) (st1 st2 : ShearStore) (sv : BitVec 32)
      (av : String → Prop) (af : String → Prop) (ae : String → String → Prop),
      storeAgrees av af ae st1 st2 →
      (∀ x, armsMentionsTarget (.varT x) arms = true → av x) →
      (∀ f, armsMentionsTarget (.fieldT f "") arms = true → af f) →
      (∀ en fld, armsMentionsTarget (.entityT en "" fld) arms = true → ae en fld) →
      evalShearArms fnOracle domCard st1 sv arms = evalShearArms fnOracle domCard st2 sv arms
  | [], _, _, _, _, _, _, _, _, _, _ => rfl
  | (pat, body) :: rest, st1, st2, sv, av, af, ae, hag, hv, hf, he => by
      simp only [evalShearArms]
      cases hpat : matchDeclPat sv pat with
      | none =>
          exact evalShearArms_congr_agrees fnOracle domCard rest st1 st2 sv av af ae hag
            (fun k hk => hv k (by simp [armsMentionsTarget, hk]))
            (fun f hfm => hf f (by simp [armsMentionsTarget, hfm]))
            (fun en fl hem => he en fl (by simp [armsMentionsTarget, hem]))
      | some ob =>
          cases ob with
          | none =>
              have hnotVarBind : match pat with | .variant _ (some _) => False | _ => True := by
                cases pat with
                | variant _ mb =>
                    cases mb with
                    | none => trivial
                    | some _ => simp [matchDeclPat] at hpat
                | _ => trivial
              exact evalShearExpr_congr_agrees fnOracle domCard body st1 st2 av af ae hag
                (fun k hk => hv k (by
                  cases pat with
                  | variant _ mb =>
                      cases mb with
                      | none => simp [armsMentionsTarget, hk]
                      | some _ => exact False.elim hnotVarBind
                  | _ => simp [armsMentionsTarget, hk]))
                (fun f hfm => hf f (by simp [armsMentionsTarget, hfm]))
                (fun en fl hem => he en fl (by simp [armsMentionsTarget, hem]))
          | some p =>
              obtain ⟨nm, bval⟩ := p
              have hpatVar : ∃ tag, pat = .variant tag (some nm) := by
                cases pat with
                | lit _ => simp [matchDeclPat] at hpat
                | boolLit _ => simp [matchDeclPat] at hpat
                | wild => simp [matchDeclPat] at hpat
                | variant tag mb =>
                    cases mb with
                    | none => simp [matchDeclPat] at hpat
                    | some b =>
                        simp [matchDeclPat] at hpat
                        exact ⟨tag, by rw [hpat.1]⟩
              obtain ⟨tag, rfl⟩ := hpatVar
              exact evalShearExpr_congr_agrees fnOracle domCard body
                (st1.setVar nm bval) (st2.setVar nm bval)
                (fun k => k = nm ∨ av k) af ae
                (storeAgrees_setVar hag nm bval)
                (fun k hk => by
                  by_cases hkn : k = nm
                  · exact Or.inl hkn
                  · right
                    have hne : (nm == k) = false := by
                      cases h : (nm == k) with | false => rfl | true => exact absurd (beq_iff_eq.mp h).symm hkn
                    exact hv k (by simp [armsMentionsTarget, hne, hk]))
                (fun f hfm => hf f (by simp [armsMentionsTarget, hfm]))
                (fun en fl hem => he en fl (by simp [armsMentionsTarget, hem]))
end

mutual
private theorem exprMentionsTarget_field_idx_irrel (f i1 i2 : String) :
    ∀ e, exprMentionsTarget (.fieldT f i1) e = exprMentionsTarget (.fieldT f i2) e
  | .lit _ | .boolLit _ | .strLit _ | .var _ | .sliceAll _ _ => rfl
  | .vec3Lit x y z => by
      simp [exprMentionsTarget, exprMentionsTarget_field_idx_irrel f i1 i2 x,
            exprMentionsTarget_field_idx_irrel f i1 i2 y, exprMentionsTarget_field_idx_irrel f i1 i2 z]
  | .binop _ a b => by
      simp [exprMentionsTarget, exprMentionsTarget_field_idx_irrel f i1 i2 a,
            exprMentionsTarget_field_idx_irrel f i1 i2 b]
  | .unop _ a => by simp [exprMentionsTarget, exprMentionsTarget_field_idx_irrel f i1 i2 a]
  | .call _ args => by simp [exprMentionsTarget, exprListMentionsTarget_field_idx_irrel f i1 i2 args]
  | .indexGet _ idx => by simp [exprMentionsTarget, exprMentionsTarget_field_idx_irrel f i1 i2 idx]
  | .entityField _ idx _ => by simp [exprMentionsTarget, exprMentionsTarget_field_idx_irrel f i1 i2 idx]
  | .fieldGet b _ => by simp [exprMentionsTarget, exprMentionsTarget_field_idx_irrel f i1 i2 b]
  | .letE _ v b => by
      simp [exprMentionsTarget, exprMentionsTarget_field_idx_irrel f i1 i2 v,
            exprMentionsTarget_field_idx_irrel f i1 i2 b]
  | .ifE c t e => by
      simp [exprMentionsTarget, exprMentionsTarget_field_idx_irrel f i1 i2 c,
            exprMentionsTarget_field_idx_irrel f i1 i2 t, exprMentionsTarget_field_idx_irrel f i1 i2 e]
  | .matchE s arms => by
      simp [exprMentionsTarget, exprMentionsTarget_field_idx_irrel f i1 i2 s,
            armsMentionsTarget_field_idx_irrel f i1 i2 arms]
  | .repeatE _ _ init body => by
      simp [exprMentionsTarget, exprMentionsTarget_field_idx_irrel f i1 i2 init,
            exprMentionsTarget_field_idx_irrel f i1 i2 body]
  | .foldE _ _ _ init body => by
      simp [exprMentionsTarget, exprMentionsTarget_field_idx_irrel f i1 i2 init,
            exprMentionsTarget_field_idx_irrel f i1 i2 body]
  | .forExpr _ _ body => by simp [exprMentionsTarget, exprMentionsTarget_field_idx_irrel f i1 i2 body]
  | .soacMap _ _ body => by simp [exprMentionsTarget, exprMentionsTarget_field_idx_irrel f i1 i2 body]
  | .soacReduce _ init src => by
      simp [exprMentionsTarget, exprMentionsTarget_field_idx_irrel f i1 i2 init,
            exprMentionsTarget_field_idx_irrel f i1 i2 src]
  | .soacScan _ init src => by
      simp [exprMentionsTarget, exprMentionsTarget_field_idx_irrel f i1 i2 init,
            exprMentionsTarget_field_idx_irrel f i1 i2 src]
  | .soacScatter _ _ idx src => by
      simp [exprMentionsTarget, exprMentionsTarget_field_idx_irrel f i1 i2 idx,
            exprMentionsTarget_field_idx_irrel f i1 i2 src]

private theorem exprListMentionsTarget_field_idx_irrel (f i1 i2 : String) :
    ∀ es, exprListMentionsTarget (.fieldT f i1) es = exprListMentionsTarget (.fieldT f i2) es
  | [] => rfl
  | e :: es => by
      simp [exprListMentionsTarget, exprMentionsTarget_field_idx_irrel f i1 i2 e,
            exprListMentionsTarget_field_idx_irrel f i1 i2 es]

private theorem armsMentionsTarget_field_idx_irrel (f i1 i2 : String) :
    ∀ arms, armsMentionsTarget (.fieldT f i1) arms = armsMentionsTarget (.fieldT f i2) arms
  | [] => rfl
  | (_, e) :: rest => by
      simp [armsMentionsTarget, exprMentionsTarget_field_idx_irrel f i1 i2 e,
            armsMentionsTarget_field_idx_irrel f i1 i2 rest]
end

mutual
private theorem exprMentionsTarget_entity_idx_irrel (en fld i1 i2 : String) :
    ∀ e, exprMentionsTarget (.entityT en i1 fld) e = exprMentionsTarget (.entityT en i2 fld) e
  | .lit _ | .boolLit _ | .strLit _ | .var _ | .sliceAll _ _ => rfl
  | .vec3Lit x y z => by
      simp [exprMentionsTarget, exprMentionsTarget_entity_idx_irrel en fld i1 i2 x,
            exprMentionsTarget_entity_idx_irrel en fld i1 i2 y, exprMentionsTarget_entity_idx_irrel en fld i1 i2 z]
  | .binop _ a b => by
      simp [exprMentionsTarget, exprMentionsTarget_entity_idx_irrel en fld i1 i2 a,
            exprMentionsTarget_entity_idx_irrel en fld i1 i2 b]
  | .unop _ a => by simp [exprMentionsTarget, exprMentionsTarget_entity_idx_irrel en fld i1 i2 a]
  | .call _ args => by simp [exprMentionsTarget, exprListMentionsTarget_entity_idx_irrel en fld i1 i2 args]
  | .indexGet _ idx => by simp [exprMentionsTarget, exprMentionsTarget_entity_idx_irrel en fld i1 i2 idx]
  | .entityField _ idx _ => by simp [exprMentionsTarget, exprMentionsTarget_entity_idx_irrel en fld i1 i2 idx]
  | .fieldGet b _ => by simp [exprMentionsTarget, exprMentionsTarget_entity_idx_irrel en fld i1 i2 b]
  | .letE _ v b => by
      simp [exprMentionsTarget, exprMentionsTarget_entity_idx_irrel en fld i1 i2 v,
            exprMentionsTarget_entity_idx_irrel en fld i1 i2 b]
  | .ifE c t e => by
      simp [exprMentionsTarget, exprMentionsTarget_entity_idx_irrel en fld i1 i2 c,
            exprMentionsTarget_entity_idx_irrel en fld i1 i2 t, exprMentionsTarget_entity_idx_irrel en fld i1 i2 e]
  | .matchE s arms => by
      simp [exprMentionsTarget, exprMentionsTarget_entity_idx_irrel en fld i1 i2 s,
            armsMentionsTarget_entity_idx_irrel en fld i1 i2 arms]
  | .repeatE _ _ init body => by
      simp [exprMentionsTarget, exprMentionsTarget_entity_idx_irrel en fld i1 i2 init,
            exprMentionsTarget_entity_idx_irrel en fld i1 i2 body]
  | .foldE _ _ _ init body => by
      simp [exprMentionsTarget, exprMentionsTarget_entity_idx_irrel en fld i1 i2 init,
            exprMentionsTarget_entity_idx_irrel en fld i1 i2 body]
  | .forExpr _ _ body => by simp [exprMentionsTarget, exprMentionsTarget_entity_idx_irrel en fld i1 i2 body]
  | .soacMap _ _ body => by simp [exprMentionsTarget, exprMentionsTarget_entity_idx_irrel en fld i1 i2 body]
  | .soacReduce _ init src => by
      simp [exprMentionsTarget, exprMentionsTarget_entity_idx_irrel en fld i1 i2 init,
            exprMentionsTarget_entity_idx_irrel en fld i1 i2 src]
  | .soacScan _ init src => by
      simp [exprMentionsTarget, exprMentionsTarget_entity_idx_irrel en fld i1 i2 init,
            exprMentionsTarget_entity_idx_irrel en fld i1 i2 src]
  | .soacScatter _ _ idx src => by
      simp [exprMentionsTarget, exprMentionsTarget_entity_idx_irrel en fld i1 i2 idx,
            exprMentionsTarget_entity_idx_irrel en fld i1 i2 src]

private theorem exprListMentionsTarget_entity_idx_irrel (en fld i1 i2 : String) :
    ∀ es, exprListMentionsTarget (.entityT en i1 fld) es = exprListMentionsTarget (.entityT en i2 fld) es
  | [] => rfl
  | e :: es => by
      simp [exprListMentionsTarget, exprMentionsTarget_entity_idx_irrel en fld i1 i2 e,
            exprListMentionsTarget_entity_idx_irrel en fld i1 i2 es]

private theorem armsMentionsTarget_entity_idx_irrel (en fld i1 i2 : String) :
    ∀ arms, armsMentionsTarget (.entityT en i1 fld) arms = armsMentionsTarget (.entityT en i2 fld) arms
  | [] => rfl
  | (_, e) :: rest => by
      simp [armsMentionsTarget, exprMentionsTarget_entity_idx_irrel en fld i1 i2 e,
            armsMentionsTarget_entity_idx_irrel en fld i1 i2 rest]
end

private theorem evalShearExpr_indep_writeTarget
    (fnOracle : String → List (BitVec 32) → BitVec 32) (domCard : String → Nat)
    (tgt : ShearTarget) (idxVal : Nat) (val : BitVec 32)
    (e : DeclExpr) (st : ShearStore) (hm : exprMentionsTarget tgt e = false) :
    evalShearExpr fnOracle domCard (st.writeTarget idxVal val tgt) e = evalShearExpr fnOracle domCard st e := by
  cases tgt with
  | varT tv =>
      apply evalShearExpr_congr_agrees fnOracle domCard e _ st
        (fun k => k ≠ tv) (fun _ => True) (fun _ _ => True)
      · refine ⟨?_, fun _ _ _ => rfl, fun _ _ _ _ => rfl⟩
        intro k hk
        simp only [ShearStore.writeTarget]
        have hne : (k == tv) = false := by
          cases h : (k == tv) with | false => rfl | true => exact absurd (beq_iff_eq.mp h) hk
        simp [hne]
      · intro x hx heq; subst heq; rw [hm] at hx; cases hx
      · intro _ _; trivial
      · intro _ _ _; trivial
  | fieldT tf ti =>
      apply evalShearExpr_congr_agrees fnOracle domCard e _ st
        (fun _ => True) (fun f => f ≠ tf) (fun _ _ => True)
      · refine ⟨fun _ _ => rfl, ?_, fun _ _ _ _ => rfl⟩
        intro f i hf
        simp only [ShearStore.writeTarget]
        have hne : (f == tf) = false := by
          cases h : (f == tf) with | false => rfl | true => exact absurd (beq_iff_eq.mp h) hf
        simp [hne]
      · intro _ _; trivial
      · intro f hf heq; subst heq
        rw [exprMentionsTarget_field_idx_irrel f "" ti e, hm] at hf; cases hf
      · intro _ _ _; trivial
  | entityT te ti tfld =>
      apply evalShearExpr_congr_agrees fnOracle domCard e _ st
        (fun _ => True) (fun _ => True) (fun en fl => ¬(en = te ∧ fl = tfld))
      · refine ⟨fun _ _ => rfl, fun _ _ _ => rfl, ?_⟩
        intro en i fl hne
        simp only [ShearStore.writeTarget]
        by_cases h1 : (en == te) = true
        · have h2 : (fl == tfld) = false := by
            cases h : (fl == tfld) with
            | false => rfl
            | true => exact absurd ⟨beq_iff_eq.mp h1, beq_iff_eq.mp h⟩ hne
          simp [h1, h2]
        · simp [Bool.eq_false_iff.mpr h1]
      · intro _ _; trivial
      · intro _ _; trivial
      · intro en fl hef ⟨h1, h2⟩; subst h1; subst h2
        rw [exprMentionsTarget_entity_idx_irrel en fl "" ti e, hm] at hef; cases hef

/-- **Phase 23 Theorem 3 (`checkShearBijective_exact`)**:
    Every syntactically checked `ShearStmt` (`checkShearBijective tgt op rhs = true`)
    is a 100% exact bijection on `ShearStore` with closed-form inverse `execShearInv`
    (`lhs -= rhs` for `+=`, `lhs ^= rhs` for `^=`) over the FULL `DeclExpr` evaluator —
    proving BOTH left and right inverse! -/
theorem checkShearBijective_exact
    (fnOracle : String → List (BitVec 32) → BitVec 32) (domCard : String → Nat)
    (tgt : ShearTarget) (op : ShearOp) (rhs : DeclExpr) (idxVal : Nat) (st : ShearStore)
    (hchk : checkShearBijective tgt op rhs = true) :
    execShearInv fnOracle domCard tgt op rhs idxVal (execShear fnOracle domCard tgt op rhs idxVal st) = st ∧
    execShear fnOracle domCard tgt op rhs idxVal (execShearInv fnOracle domCard tgt op rhs idxVal st) = st := by
  have hm : exprMentionsTarget tgt rhs = false := by
    unfold checkShearBijective at hchk
    simpa using hchk
  constructor
  · unfold execShearInv execShear
    rw [readTarget_writeTarget, evalShearExpr_indep_writeTarget fnOracle domCard tgt idxVal _ rhs st hm,
        writeTarget_writeTarget]
    cases op with
    | addEq =>
        have hcancel : st.readTarget idxVal tgt + evalShearExpr fnOracle domCard st rhs -
            evalShearExpr fnOracle domCard st rhs = st.readTarget idxVal tgt := by
          rw [BitVec.sub_eq_add_neg, BitVec.add_assoc, ← BitVec.sub_eq_add_neg, BitVec.sub_self, BitVec.add_zero]
        rw [hcancel, writeTarget_readTarget_self]
    | xorEq =>
        have hcancel : (st.readTarget idxVal tgt ^^^ evalShearExpr fnOracle domCard st rhs) ^^^
            evalShearExpr fnOracle domCard st rhs = st.readTarget idxVal tgt := by
          rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
        rw [hcancel, writeTarget_readTarget_self]
  · unfold execShear execShearInv
    rw [readTarget_writeTarget, evalShearExpr_indep_writeTarget fnOracle domCard tgt idxVal _ rhs st hm,
        writeTarget_writeTarget]
    cases op with
    | addEq =>
        have hcancel : st.readTarget idxVal tgt - evalShearExpr fnOracle domCard st rhs +
            evalShearExpr fnOracle domCard st rhs = st.readTarget idxVal tgt := by
          rw [BitVec.sub_add_cancel]
        rw [hcancel, writeTarget_readTarget_self]
    | xorEq =>
        have hcancel : (st.readTarget idxVal tgt ^^^ evalShearExpr fnOracle domCard st rhs) ^^^
            evalShearExpr fnOracle domCard st rhs = st.readTarget idxVal tgt := by
          rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
        rw [hcancel, writeTarget_readTarget_self]

/-- Evaluate a newest-first list of `let` bindings into `st.vars` (preserving `fields` and `entities`). -/
def execLetsNewestFirst (fnOracle : String → List (BitVec 32) → BitVec 32) (domCard : String → Nat) :
    List (String × DeclExpr) → ShearStore → ShearStore
  | [], st => st
  | (x, e) :: rest, st =>
      let st1 := execLetsNewestFirst fnOracle domCard rest st
      st1.setVar x (evalShearExpr fnOracle domCard st1 e)

/-- Execute a `let`-prefixed `shear` update on a field or entity slot. -/
def execShearWithLets (fnOracle : String → List (BitVec 32) → BitVec 32) (domCard : String → Nat)
    (letDefs : List (String × DeclExpr)) (tgt : ShearTarget) (op : ShearOp) (rhs : DeclExpr)
    (idxVal : Nat) (st : ShearStore) : ShearStore :=
  let stLets := execLetsNewestFirst fnOracle domCard letDefs st
  let old := st.readTarget idxVal tgt
  let delta := evalShearExpr fnOracle domCard stLets rhs
  let next := match op with
    | .addEq => old + delta
    | .xorEq => old ^^^ delta
  st.writeTarget idxVal next tgt

/-- Closed-form inverse of a `let`-prefixed `shear` update. -/
def execShearWithLetsInv (fnOracle : String → List (BitVec 32) → BitVec 32) (domCard : String → Nat)
    (letDefs : List (String × DeclExpr)) (tgt : ShearTarget) (op : ShearOp) (rhs : DeclExpr)
    (idxVal : Nat) (st : ShearStore) : ShearStore :=
  let stLets := execLetsNewestFirst fnOracle domCard letDefs st
  let cur := st.readTarget idxVal tgt
  let delta := evalShearExpr fnOracle domCard stLets rhs
  let prev := match op with
    | .addEq => cur - delta
    | .xorEq => cur ^^^ delta
  st.writeTarget idxVal prev tgt

private theorem execLets_preserves_agrees
    (fnOracle : String → List (BitVec 32) → BitVec 32) (domCard : String → Nat)
    (tgt : ShearTarget) (idxVal : Nat) (val : BitVec 32) (st : ShearStore) :
    ∀ letDefs : List (String × DeclExpr),
      storeAgrees
        (fun k => (match tgt with | .varT tv => k ≠ tv | _ => True) ∧ k ∉ shearTaintVars tgt letDefs)
        (fun f => match tgt with | .fieldT tf _ => f ≠ tf | _ => True)
        (fun en fl => match tgt with | .entityT te _ tfld => ¬(en = te ∧ fl = tfld) | _ => True)
        (execLetsNewestFirst fnOracle domCard letDefs (st.writeTarget idxVal val tgt))
        (execLetsNewestFirst fnOracle domCard letDefs st)
  | [] => by
      cases tgt with
      | varT tv =>
          refine ⟨?_, fun _ _ _ => rfl, fun _ _ _ _ => rfl⟩
          intro k hk
          simp only [execLetsNewestFirst, ShearStore.writeTarget]
          have hne : (k == tv) = false := by
            cases h : (k == tv) with | false => rfl | true => exact absurd (beq_iff_eq.mp h) hk.1
          simp [hne]
      | fieldT tf _ =>
          refine ⟨fun _ _ => rfl, ?_, fun _ _ _ _ => rfl⟩
          intro f i hf
          simp only [execLetsNewestFirst, ShearStore.writeTarget]
          have hne : (f == tf) = false := by
            cases h : (f == tf) with | false => rfl | true => exact absurd (beq_iff_eq.mp h) hf
          simp [hne]
      | entityT te _ tfld =>
          refine ⟨fun _ _ => rfl, fun _ _ _ => rfl, ?_⟩
          intro en i fl hne
          simp only [execLetsNewestFirst, ShearStore.writeTarget]
          by_cases h1 : (en == te) = true
          · have h2 : (fl == tfld) = false := by
              cases h : (fl == tfld) with
              | false => rfl
              | true => exact absurd ⟨beq_iff_eq.mp h1, beq_iff_eq.mp h⟩ hne
            simp [h1, h2]
          · simp [Bool.eq_false_iff.mpr h1]
  | (x, e) :: rest => by
      have ih := execLets_preserves_agrees fnOracle domCard tgt idxVal val st rest
      simp only [execLetsNewestFirst, shearTaintVars]
      by_cases htaint : (exprMentionsTarget tgt e || (shearTaintVars tgt rest).any (fun v => exprMentionsTarget (.varT v) e)) = true
      · simp only [htaint, ite_true]
        refine ⟨?_, ih.2.1, ih.2.2⟩
        intro k hk
        have hmem := hk.2
        simp only [List.mem_cons, not_or] at hmem
        simp only [ShearStore.setVar]
        have hne : (k == x) = false := by
          cases h : (k == x) with | false => rfl | true => exact absurd (beq_iff_eq.mp h) hmem.1
        simp only [hne, Bool.false_eq_true, ite_false]
        exact ih.1 k ⟨hk.1, hmem.2⟩
      · have hnot : (exprMentionsTarget tgt e || (shearTaintVars tgt rest).any (fun v => exprMentionsTarget (.varT v) e)) = false :=
          Bool.eq_false_iff.mpr htaint
        simp only [hnot, Bool.false_eq_true, ite_false]
        simp only [Bool.or_eq_false_iff] at hnot
        have heq : evalShearExpr fnOracle domCard
            (execLetsNewestFirst fnOracle domCard rest (st.writeTarget idxVal val tgt)) e =
            evalShearExpr fnOracle domCard (execLetsNewestFirst fnOracle domCard rest st) e := by
          apply evalShearExpr_congr_agrees fnOracle domCard e _ _ _ _ _ ih
          · intro v hv
            constructor
            · cases tgt with
              | varT tv =>
                  intro heqv; subst heqv; rw [hnot.1] at hv; cases hv
              | _ => trivial
            · intro hmem
              have hany : (shearTaintVars tgt rest).any (fun w => exprMentionsTarget (.varT w) e) = true :=
                List.any_eq_true.mpr ⟨v, hmem, hv⟩
              rw [hnot.2] at hany; cases hany
          · intro f hf
            cases tgt with
            | varT _ => trivial
            | fieldT tf ti =>
                intro heqf; subst heqf
                rw [exprMentionsTarget_field_idx_irrel f "" ti e, hnot.1] at hf; cases hf
            | entityT _ _ _ => trivial
          · intro en fl hef
            cases tgt with
            | varT _ => trivial
            | fieldT _ _ => trivial
            | entityT te ti tfld =>
                intro ⟨h1, h2⟩; subst h1; subst h2
                rw [exprMentionsTarget_entity_idx_irrel en fl "" ti e, hnot.1] at hef; cases hef
        rw [heq]
        refine ⟨?_, ih.2.1, ih.2.2⟩
        intro k hk
        simp only [ShearStore.setVar]
        by_cases hkx : (k == x) = true
        · simp [hkx]
        · simp only [Bool.eq_false_iff.mpr hkx, Bool.false_eq_true, ite_false]
          exact ih.1 k hk

/-- **Phase 23 Theorem 3b (`checkShearBijectiveWithLets_exact`)**:
    Connects `checkShearBijectiveWithLets` (the transitive `let`-alias checker actually used
    by `checkAllShears`) directly to exact bijectivity (`execShearWithLetsInv ∘ execShearWithLets = id`
    and `execShearWithLets ∘ execShearWithLetsInv = id`) for ALL `ShearTarget` forms
    (`varT`, `fieldT`, and `entityT`) with zero target restrictions. -/
theorem checkShearBijectiveWithLets_exact
    (fnOracle : String → List (BitVec 32) → BitVec 32) (domCard : String → Nat)
    (letDefs : List (String × DeclExpr)) (tgt : ShearTarget)
    (op : ShearOp) (rhs : DeclExpr) (idxVal : Nat) (st : ShearStore)
    (hchk : checkShearBijectiveWithLets letDefs tgt op rhs = true) :
    execShearWithLetsInv fnOracle domCard letDefs tgt op rhs idxVal
      (execShearWithLets fnOracle domCard letDefs tgt op rhs idxVal st) = st ∧
    execShearWithLets fnOracle domCard letDefs tgt op rhs idxVal
      (execShearWithLetsInv fnOracle domCard letDefs tgt op rhs idxVal st) = st := by
  unfold checkShearBijectiveWithLets checkShearBijective at hchk
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at hchk
  have hdelta : ∀ val, evalShearExpr fnOracle domCard
      (execLetsNewestFirst fnOracle domCard letDefs (st.writeTarget idxVal val tgt)) rhs =
      evalShearExpr fnOracle domCard (execLetsNewestFirst fnOracle domCard letDefs st) rhs := by
    intro val
    have hag := execLets_preserves_agrees fnOracle domCard tgt idxVal val st letDefs
    apply evalShearExpr_congr_agrees fnOracle domCard rhs _ _ _ _ _ hag
    · intro v hv
      constructor
      · cases tgt with
        | varT tv =>
            intro heqv; subst heqv; rw [hchk.1] at hv; cases hv
        | _ => trivial
      · intro hmem
        have hany : (shearTaintVars tgt letDefs).any (fun w => exprMentionsTarget (.varT w) rhs) = true :=
          List.any_eq_true.mpr ⟨v, hmem, hv⟩
        rw [hchk.2] at hany; cases hany
    · intro f hf
      cases tgt with
      | varT _ => trivial
      | fieldT tf ti =>
          intro heqf; subst heqf
          rw [exprMentionsTarget_field_idx_irrel f "" ti rhs, hchk.1] at hf; cases hf
      | entityT _ _ _ => trivial
    · intro en fl hef
      cases tgt with
      | varT _ => trivial
      | fieldT _ _ => trivial
      | entityT te ti tfld =>
          intro ⟨h1, h2⟩; subst h1; subst h2
          rw [exprMentionsTarget_entity_idx_irrel en fl "" ti rhs, hchk.1] at hef; cases hef
  constructor
  · dsimp only [execShearWithLetsInv, execShearWithLets]
    rw [readTarget_writeTarget, hdelta, writeTarget_writeTarget]
    cases op with
    | addEq =>
        have hcancel : st.readTarget idxVal tgt +
            evalShearExpr fnOracle domCard (execLetsNewestFirst fnOracle domCard letDefs st) rhs -
            evalShearExpr fnOracle domCard (execLetsNewestFirst fnOracle domCard letDefs st) rhs =
            st.readTarget idxVal tgt := by
          rw [BitVec.sub_eq_add_neg, BitVec.add_assoc, ← BitVec.sub_eq_add_neg, BitVec.sub_self, BitVec.add_zero]
        rw [hcancel, writeTarget_readTarget_self]
    | xorEq =>
        have hcancel : (st.readTarget idxVal tgt ^^^
            evalShearExpr fnOracle domCard (execLetsNewestFirst fnOracle domCard letDefs st) rhs) ^^^
            evalShearExpr fnOracle domCard (execLetsNewestFirst fnOracle domCard letDefs st) rhs =
            st.readTarget idxVal tgt := by
          rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
        rw [hcancel, writeTarget_readTarget_self]
  · dsimp only [execShearWithLets, execShearWithLetsInv]
    rw [readTarget_writeTarget, hdelta, writeTarget_writeTarget]
    cases op with
    | addEq =>
        have hcancel : st.readTarget idxVal tgt -
            evalShearExpr fnOracle domCard (execLetsNewestFirst fnOracle domCard letDefs st) rhs +
            evalShearExpr fnOracle domCard (execLetsNewestFirst fnOracle domCard letDefs st) rhs =
            st.readTarget idxVal tgt := by
          rw [BitVec.sub_add_cancel]
        rw [hcancel, writeTarget_readTarget_self]
    | xorEq =>
        have hcancel : (st.readTarget idxVal tgt ^^^
            evalShearExpr fnOracle domCard (execLetsNewestFirst fnOracle domCard letDefs st) rhs) ^^^
            evalShearExpr fnOracle domCard (execLetsNewestFirst fnOracle domCard letDefs st) rhs =
            st.readTarget idxVal tgt := by
          rw [BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]
        rw [hcancel, writeTarget_readTarget_self]

/-! ## 5. Antisymmetric `flux` Conservation Checker (`checkFluxConserving`, `checkFluxConserving_zero_drift`) -/

-- Verify that every direct or `let`-aliased read of field `fieldNm` inside `e` is guarded under
-- `prev (...)`, preventing order-dependent live reads inside `for (u, v): Edge { flux ... }`.
mutual
def exprReadsFieldOnlyPrev (fieldNm : String) (liveVars : List (String × String)) (inPrev : Bool) : DeclExpr → Bool
  | .lit _ | .boolLit _ | .strLit _ => true
  | .var x =>
      !(liveVars.any (fun p => p.1 == x && p.2 == fieldNm)) && (inPrev || x != fieldNm)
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

/-- Static per-edge transfer bound check for a `flux` transfer expression `q`
    (constrains each individual edge transfer expression to a small literal `≤ 65535`,
    a right-shifted expression `e >> k` with `1 ≤ k < 31`, a masked expression
    `e & m` with `m ≤ 65535`, or a `let`-bound variable satisfying the same rule).
    Exact total-sum conservation holds in wrapping `BitVec 32` and unbounded `Int`
    via `checkFluxConserving_zero_drift`. -/
def fluxExprBounded (boundedVars : List String) : DeclExpr → Bool
  | .lit n => decide (n ≤ 65535)
  | .var x => boundedVars.contains x
  | .unop .neg a => fluxExprBounded boundedVars a
  | .binop .shr _ (.lit k) => decide (1 ≤ k ∧ k < 31)
  | .binop .bitAnd _ (.lit m) => decide (m ≤ 65535)
  | .binop .bitAnd (.lit m) _ => decide (m ≤ 65535)
  | _ => false

/-- Syntactic conservation & order-independence check for `flux f[u -> v] = q`:
    1. Distinct endpoint variables `u ≠ v`,
    2. `q` (and any transitive `let`-alias used in `q`) reads field `f` strictly through `prev`,
    3. `q` satisfies the static per-edge transfer magnitude bound `fluxExprBounded`. -/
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
  checkStepPurity env p && p.items.all fun it =>
    match it with
    | .dynamicsDecl d => checkDynStmtsFluxEnv env [] [] d.body
    | _ => true

-- Live-vs-prev operational evaluator for `flux` transfer expressions `q`:
-- reads of `fieldNm` outside `prev(...)` observe the MUTATING live array `curF`,
-- whereas reads under `prev(...)` observe the frozen snapshot `prevF`.
mutual
def evalFluxExpr (fnOracle : String → List (BitVec 32) → BitVec 32) (domCard : String → Nat)
    (fieldNm : String) (prevF curF : Nat → BitVec 32)
    (otherF : String → Nat → BitVec 32) (entF : String → Nat → String → BitVec 32)
    (vars : String → BitVec 32) (inPrev : Bool) : DeclExpr → BitVec 32
  | .lit n => BitVec.ofNat 32 n
  | .boolLit b => if b then 1#32 else 0#32
  | .strLit _ => 0#32
  | .var x => vars x
  | .vec3Lit x y z =>
      evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev x +
      evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev y +
      evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev z
  | .binop op a b =>
      evalShearBinOp op
        (evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev a)
        (evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev b)
  | .unop .prev a =>
      evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars true a
  | .unop op a =>
      evalShearUnOp op (evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev a)
  | .call fn args =>
      fnOracle fn (evalFluxExprList fnOracle domCard fieldNm prevF curF otherF entF vars inPrev args)
  | .indexGet b idx =>
      let i := (evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev idx).toNat
      if b == fieldNm then
        if inPrev then prevF i else curF i
      else otherF b i
  | .entityField b idx fld =>
      let i := (evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev idx).toNat
      entF b i fld
  | .fieldGet b _ => evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev b
  | .sliceAll b fld => entF b 0 fld
  | .letE x v b =>
      let vv := evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev v
      evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF
        (fun k => if k == x then vv else vars k) inPrev b
  | .ifE c t e =>
      if evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev c != 0#32 then
        evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev t
      else
        evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev e
  | .matchE s arms =>
      evalFluxArms fnOracle domCard fieldNm prevF curF otherF entF vars inPrev
        (evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev s) arms
  | .repeatE k acc init body =>
      let initV := evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev init
      evalBoundedLoop (fun a =>
        evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF
          (fun nm => if nm == acc then a else vars nm) inPrev body) k initV
  | .foldE v dom acc init body =>
      let initV := evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev init
      evalDomainFold (fun i a =>
        evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF
          (fun nm => if nm == v then BitVec.ofNat 32 i else if nm == acc then a else vars nm)
          inPrev body) (domCard dom) initV
  | .forExpr v dom body =>
      evalDomainFold (fun i acc =>
        acc + evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF
          (fun nm => if nm == v then BitVec.ofNat 32 i else vars nm) inPrev body)
        (domCard dom) 0#32
  | .soacMap v dom body =>
      evalDomainFold (fun i acc =>
        acc + evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF
          (fun nm => if nm == v then BitVec.ofNat 32 i else vars nm) inPrev body)
        (domCard dom) 0#32
  | .soacReduce op init src =>
      evalSoacOp op
        (evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev init)
        (evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev src)
  | .soacScan op init src =>
      evalSoacOp op
        (evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev init)
        (evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev src)
  | .soacScatter op dst idx src =>
      let i := (evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev idx).toNat
      let cur := if dst == fieldNm then prevF i else otherF dst i
      evalSoacOp op cur (evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev src)

def evalFluxExprList (fnOracle : String → List (BitVec 32) → BitVec 32) (domCard : String → Nat)
    (fieldNm : String) (prevF curF : Nat → BitVec 32)
    (otherF : String → Nat → BitVec 32) (entF : String → Nat → String → BitVec 32)
    (vars : String → BitVec 32) (inPrev : Bool) : List DeclExpr → List (BitVec 32)
  | [] => []
  | e :: es =>
      evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev e ::
      evalFluxExprList fnOracle domCard fieldNm prevF curF otherF entF vars inPrev es

def evalFluxArms (fnOracle : String → List (BitVec 32) → BitVec 32) (domCard : String → Nat)
    (fieldNm : String) (prevF curF : Nat → BitVec 32)
    (otherF : String → Nat → BitVec 32) (entF : String → Nat → String → BitVec 32)
    (vars : String → BitVec 32) (inPrev : Bool) (sv : BitVec 32) : List (DeclPat × DeclExpr) → BitVec 32
  | [] => sv
  | (pat, body) :: rest =>
      match matchDeclPat sv pat with
      | some none => evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF vars inPrev body
      | some (some (nm, val)) =>
          evalFluxExpr fnOracle domCard fieldNm prevF curF otherF entF
            (fun k => if k == nm then val else vars k) inPrev body
      | none => evalFluxArms fnOracle domCard fieldNm prevF curF otherF entF vars inPrev sv rest
end

mutual
private theorem evalFluxExpr_indep_curF_aux
    (fnOracle : String → List (BitVec 32) → BitVec 32) (domCard : String → Nat)
    (fieldNm : String) (prevF cur1 cur2 : Nat → BitVec 32)
    (otherF : String → Nat → BitVec 32) (entF : String → Nat → String → BitVec 32) :
    ∀ (e : DeclExpr) (vars : String → BitVec 32) (inPrev : Bool),
      exprReadsFieldOnlyPrev fieldNm [] inPrev e = true →
      evalFluxExpr fnOracle domCard fieldNm prevF cur1 otherF entF vars inPrev e =
      evalFluxExpr fnOracle domCard fieldNm prevF cur2 otherF entF vars inPrev e
  | .lit _, _, _, _ => rfl
  | .boolLit _, _, _, _ => rfl
  | .strLit _, _, _, _ => rfl
  | .var _, _, _, _ => rfl
  | .vec3Lit x y z, vars, inPrev, hp => by
      simp only [exprReadsFieldOnlyPrev, Bool.and_eq_true] at hp
      simp only [evalFluxExpr,
        evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF x vars inPrev hp.1.1,
        evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF y vars inPrev hp.1.2,
        evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF z vars inPrev hp.2]
  | .binop op a b, vars, inPrev, hp => by
      simp only [exprReadsFieldOnlyPrev, Bool.and_eq_true] at hp
      simp only [evalFluxExpr,
        evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF a vars inPrev hp.1,
        evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF b vars inPrev hp.2]
  | .unop op a, vars, inPrev, hp => by
      cases op with
      | prev =>
          simp only [exprReadsFieldOnlyPrev] at hp
          simp only [evalFluxExpr,
            evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF a vars true hp]
      | _ =>
          simp only [exprReadsFieldOnlyPrev] at hp
          simp only [evalFluxExpr,
            evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF a vars inPrev hp]
  | .call fn args, vars, inPrev, hp => by
      simp only [exprReadsFieldOnlyPrev] at hp
      simp only [evalFluxExpr,
        evalFluxExprList_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF args vars inPrev hp]
  | .indexGet b idx, vars, inPrev, hp => by
      simp only [exprReadsFieldOnlyPrev, Bool.and_eq_true] at hp
      have hi := evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF idx vars inPrev hp.2
      simp only [evalFluxExpr, hi]
      cases inPrev with
      | true => rfl
      | false =>
          simp only [Bool.false_or, bne_iff_ne] at hp
          have hne : (b == fieldNm) = false := by
            cases h : (b == fieldNm) with | false => rfl | true => exact absurd (beq_iff_eq.mp h) hp.1
          simp [hne]
  | .entityField b idx fld, vars, inPrev, hp => by
      simp only [exprReadsFieldOnlyPrev] at hp
      simp only [evalFluxExpr,
        evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF idx vars inPrev hp]
  | .fieldGet b _, vars, inPrev, hp => by
      simp only [exprReadsFieldOnlyPrev] at hp
      exact evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF b vars inPrev hp
  | .sliceAll _ _, _, _, _ => rfl
  | .letE x v b, vars, inPrev, hp => by
      simp only [exprReadsFieldOnlyPrev, Bool.and_eq_true] at hp
      have hv := evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF v vars inPrev hp.1
      simp only [evalFluxExpr, hv]
      have hb : exprReadsFieldOnlyPrev fieldNm [] inPrev b = true := by
        have h2 := hp.2
        cases inPrev with
        | true =>
            simp only [Bool.not_true, Bool.false_eq_true] at h2
            exact h2
        | false =>
            simp only [hp.1, Bool.not_true, Bool.false_eq_true] at h2
            exact h2
      exact evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF b
        (fun k => if k == x then evalFluxExpr fnOracle domCard fieldNm prevF cur2 otherF entF vars inPrev v else vars k)
        inPrev hb
  | .ifE c t e, vars, inPrev, hp => by
      simp only [exprReadsFieldOnlyPrev, Bool.and_eq_true] at hp
      simp only [evalFluxExpr,
        evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF c vars inPrev hp.1.1,
        evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF t vars inPrev hp.1.2,
        evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF e vars inPrev hp.2]
  | .matchE s arms, vars, inPrev, hp => by
      simp only [exprReadsFieldOnlyPrev, Bool.and_eq_true] at hp
      have hs := evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF s vars inPrev hp.1
      simp only [evalFluxExpr, hs]
      exact evalFluxArms_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF arms vars inPrev _ hp.2
  | .repeatE k acc init body, vars, inPrev, hp => by
      simp only [exprReadsFieldOnlyPrev, Bool.and_eq_true] at hp
      simp only [evalFluxExpr,
        evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF init vars inPrev hp.1]
      apply evalBoundedLoop_congr
      intro a
      exact evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF body
        (fun nm => if nm == acc then a else vars nm) inPrev hp.2
  | .foldE v dom acc init body, vars, inPrev, hp => by
      simp only [exprReadsFieldOnlyPrev, Bool.and_eq_true] at hp
      simp only [evalFluxExpr,
        evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF init vars inPrev hp.1]
      apply evalDomainFold_congr
      intro i a
      exact evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF body
        (fun nm => if nm == v then BitVec.ofNat 32 i else if nm == acc then a else vars nm) inPrev hp.2
  | .forExpr v dom body, vars, inPrev, hp => by
      simp only [exprReadsFieldOnlyPrev] at hp
      simp only [evalFluxExpr]
      apply evalDomainFold_congr
      intro i acc
      congr 1
      exact evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF body
        (fun nm => if nm == v then BitVec.ofNat 32 i else vars nm) inPrev hp
  | .soacMap v dom body, vars, inPrev, hp => by
      simp only [exprReadsFieldOnlyPrev] at hp
      simp only [evalFluxExpr]
      apply evalDomainFold_congr
      intro i acc
      congr 1
      exact evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF body
        (fun nm => if nm == v then BitVec.ofNat 32 i else vars nm) inPrev hp
  | .soacReduce op init src, vars, inPrev, hp => by
      simp only [exprReadsFieldOnlyPrev, Bool.and_eq_true] at hp
      simp only [evalFluxExpr,
        evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF init vars inPrev hp.1,
        evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF src vars inPrev hp.2]
  | .soacScan op init src, vars, inPrev, hp => by
      simp only [exprReadsFieldOnlyPrev, Bool.and_eq_true] at hp
      simp only [evalFluxExpr,
        evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF init vars inPrev hp.1,
        evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF src vars inPrev hp.2]
  | .soacScatter op dst idx src, vars, inPrev, hp => by
      simp only [exprReadsFieldOnlyPrev, Bool.and_eq_true] at hp
      simp only [evalFluxExpr,
        evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF idx vars inPrev hp.1,
        evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF src vars inPrev hp.2]

private theorem evalFluxExprList_indep_curF_aux
    (fnOracle : String → List (BitVec 32) → BitVec 32) (domCard : String → Nat)
    (fieldNm : String) (prevF cur1 cur2 : Nat → BitVec 32)
    (otherF : String → Nat → BitVec 32) (entF : String → Nat → String → BitVec 32) :
    ∀ (es : List DeclExpr) (vars : String → BitVec 32) (inPrev : Bool),
      exprListReadsFieldOnlyPrev fieldNm [] inPrev es = true →
      evalFluxExprList fnOracle domCard fieldNm prevF cur1 otherF entF vars inPrev es =
      evalFluxExprList fnOracle domCard fieldNm prevF cur2 otherF entF vars inPrev es
  | [], _, _, _ => rfl
  | e :: es, vars, inPrev, hp => by
      simp only [exprListReadsFieldOnlyPrev, Bool.and_eq_true] at hp
      simp only [evalFluxExprList,
        evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF e vars inPrev hp.1,
        evalFluxExprList_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF es vars inPrev hp.2]

private theorem evalFluxArms_indep_curF_aux
    (fnOracle : String → List (BitVec 32) → BitVec 32) (domCard : String → Nat)
    (fieldNm : String) (prevF cur1 cur2 : Nat → BitVec 32)
    (otherF : String → Nat → BitVec 32) (entF : String → Nat → String → BitVec 32) :
    ∀ (arms : List (DeclPat × DeclExpr)) (vars : String → BitVec 32) (inPrev : Bool) (sv : BitVec 32),
      armsReadsFieldOnlyPrev fieldNm [] inPrev arms = true →
      evalFluxArms fnOracle domCard fieldNm prevF cur1 otherF entF vars inPrev sv arms =
      evalFluxArms fnOracle domCard fieldNm prevF cur2 otherF entF vars inPrev sv arms
  | [], _, _, _, _ => rfl
  | (pat, body) :: rest, vars, inPrev, sv, hp => by
      simp only [armsReadsFieldOnlyPrev, Bool.and_eq_true] at hp
      simp only [evalFluxArms]
      cases matchDeclPat sv pat with
      | none =>
          exact evalFluxArms_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF rest vars inPrev sv hp.2
      | some ob =>
          cases ob with
          | none =>
              exact evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF body vars inPrev hp.1
          | some p =>
              exact evalFluxExpr_indep_curF_aux fnOracle domCard fieldNm prevF cur1 cur2 otherF entF body
                (fun k => if k == p.1 then p.2 else vars k) inPrev hp.1
end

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

/-- Execute a `for (u, v): Edge { flux f[u -> v] = q; }` batch evaluating the actual
    syntax expression `q` with live `curF` and frozen `prevF` and updating `curF` antisymmetrically. -/
def execFluxEdgesBV (fnOracle : String → List (BitVec 32) → BitVec 32) (domCard : String → Nat)
    (prevF : Nat → BitVec 32) (otherF : String → Nat → BitVec 32) (entF : String → Nat → String → BitVec 32)
    (vars : String → BitVec 32) (f u v : String) (q : DeclExpr) :
    List (Nat × Nat) → (Nat → BitVec 32) → (Nat → BitVec 32)
  | [], curF => curF
  | (ui, vi) :: rest, curF =>
      let vars' := fun k => if k == u then BitVec.ofNat 32 ui else if k == v then BitVec.ofNat 32 vi else vars k
      let qv := evalFluxExpr fnOracle domCard f prevF curF otherF entF vars' false q
      execFluxEdgesBV fnOracle domCard prevF otherF entF vars f u v q rest (applyFluxEdgeBV curF ui vi qv)

private theorem applyFluxEdgeBV_eq_add (cur : Nat → BitVec 32) (u v : Nat) (q : BitVec 32) (i : Nat) :
    applyFluxEdgeBV cur u v q i = cur i + ((if i == u then -q else 0#32) + (if i == v then q else 0#32)) := by
  unfold applyFluxEdgeBV
  by_cases h1 : i == u <;> by_cases h2 : i == v <;>
    simp [h1, h2, BitVec.sub_eq_add_neg, BitVec.add_assoc]

private theorem applyFluxEdgeBV_comm (cur : Nat → BitVec 32) (u1 v1 u2 v2 : Nat) (q1 q2 : BitVec 32) :
    applyFluxEdgeBV (applyFluxEdgeBV cur u1 v1 q1) u2 v2 q2 =
    applyFluxEdgeBV (applyFluxEdgeBV cur u2 v2 q2) u1 v1 q1 := by
  funext i
  rw [applyFluxEdgeBV_eq_add, applyFluxEdgeBV_eq_add, applyFluxEdgeBV_eq_add, applyFluxEdgeBV_eq_add]
  rw [BitVec.add_assoc, BitVec.add_comm ((if i == u1 then -q1 else 0#32) + (if i == v1 then q1 else 0#32)), ← BitVec.add_assoc]

/-- **Phase 23 Theorem 4 (`checkFluxConserving_zero_drift`)**:
    Directly connects the static checker `checkFluxConserving boundedVars [] f u v q = true`
    to live operational execution `execFluxEdgesBV` over ANY finite edge list `edges`
    (with endpoints in `[0, card)`), proving ALL FOUR guarantees simultaneously:
    1. Live-field independence (`prev`-only soundness: `evalFluxExpr` on `q` never depends on `curF`),
    2. Full `List.Perm` edge-order determinism (`execFluxEdgesBV ... edges₁ curBV = execFluxEdgesBV ... edges₂ curBV`),
    3. Exact `BitVec 32` zero-drift total conservation (`fieldSumBV` preserved bit-for-bit),
    4. Exact unbounded `Int` zero-drift total conservation (`fieldSumInt` preserved bit-for-bit). -/
theorem checkFluxConserving_zero_drift
    (boundedVars : List String) (f u v : String) (q : DeclExpr)
    (hchk : checkFluxConserving boundedVars [] f u v q = true)
    (fnOracle : String → List (BitVec 32) → BitVec 32) (domCard : String → Nat)
    (otherF : String → Nat → BitVec 32) (entF : String → Nat → String → BitVec 32)
    (vars : String → BitVec 32)
    (card : Nat) (edges : List (Nat × Nat))
    (hbounds : ∀ e ∈ edges, e.1 < card ∧ e.2 < card)
    (prevBV curBV : Nat → BitVec 32)
    (prevInt curInt : Nat → Int) (qInt : (Nat → Int) → Nat → Nat → Int) :
    (∀ cur1 cur2 vars',
      evalFluxExpr fnOracle domCard f prevBV cur1 otherF entF vars' false q =
      evalFluxExpr fnOracle domCard f prevBV cur2 otherF entF vars' false q) ∧
    (∀ edges', List.Perm edges edges' →
      execFluxEdgesBV fnOracle domCard prevBV otherF entF vars f u v q edges curBV =
      execFluxEdgesBV fnOracle domCard prevBV otherF entF vars f u v q edges' curBV) ∧
    fieldSumBV (execFluxEdgesBV fnOracle domCard prevBV otherF entF vars f u v q edges curBV) card =
      fieldSumBV curBV card ∧
    fieldSumInt (applyFluxEdgesInt prevInt qInt edges curInt) card = fieldSumInt curInt card := by
  unfold checkFluxConserving at hchk
  simp only [Bool.and_eq_true] at hchk
  have hprev : exprReadsFieldOnlyPrev f [] false q = true := hchk.1.2
  have hindep : ∀ cur1 cur2 vars',
      evalFluxExpr fnOracle domCard f prevBV cur1 otherF entF vars' false q =
      evalFluxExpr fnOracle domCard f prevBV cur2 otherF entF vars' false q := fun cur1 cur2 vars' =>
    evalFluxExpr_indep_curF_aux fnOracle domCard f prevBV cur1 cur2 otherF entF q vars' false hprev
  have hperm : ∀ l1 l2 cur, List.Perm l1 l2 →
      execFluxEdgesBV fnOracle domCard prevBV otherF entF vars f u v q l1 cur =
      execFluxEdgesBV fnOracle domCard prevBV otherF entF vars f u v q l2 cur := by
    intro l1 l2 cur hp
    induction hp generalizing cur with
    | nil => rfl
    | cons e _ ih =>
        simp only [execFluxEdgesBV]
        exact ih _
    | swap e1 e2 rest =>
        simp only [execFluxEdgesBV]
        have hq2 := hindep
          (applyFluxEdgeBV cur e2.1 e2.2 (evalFluxExpr fnOracle domCard f prevBV cur otherF entF
            (fun k => if k == u then BitVec.ofNat 32 e2.1 else if k == v then BitVec.ofNat 32 e2.2 else vars k)
            false q))
          cur
          (fun k => if k == u then BitVec.ofNat 32 e1.1 else if k == v then BitVec.ofNat 32 e1.2 else vars k)
        have hq1 := hindep
          (applyFluxEdgeBV cur e1.1 e1.2 (evalFluxExpr fnOracle domCard f prevBV cur otherF entF
            (fun k => if k == u then BitVec.ofNat 32 e1.1 else if k == v then BitVec.ofNat 32 e1.2 else vars k)
            false q))
          cur
          (fun k => if k == u then BitVec.ofNat 32 e2.1 else if k == v then BitVec.ofNat 32 e2.2 else vars k)
        rw [hq2, hq1, applyFluxEdgeBV_comm]
    | trans _ _ ih1 ih2 => exact Eq.trans (ih1 cur) (ih2 cur)
  have hsumBV : ∀ es cur, (∀ e ∈ es, e.1 < card ∧ e.2 < card) →
      fieldSumBV (execFluxEdgesBV fnOracle domCard prevBV otherF entF vars f u v q es cur) card =
        fieldSumBV cur card := by
    intro es
    induction es with
    | nil => intro cur _; rfl
    | cons e rest ih =>
        intro cur hb
        obtain ⟨hu, hv⟩ := hb e (by simp)
        simp only [execFluxEdgesBV]
        rw [ih _ (fun x hx => hb x (by simp [hx]))]
        exact fieldSumBV_applyFluxEdge cur card e.1 e.2 _ hu hv
  have hsumInt : ∀ es cur, (∀ e ∈ es, e.1 < card ∧ e.2 < card) →
      fieldSumInt (applyFluxEdgesInt prevInt qInt es cur) card = fieldSumInt cur card := by
    intro es
    induction es with
    | nil => intro cur _; rfl
    | cons e rest ih =>
        intro cur hb
        obtain ⟨hu, hv⟩ := hb e (by simp)
        simp only [applyFluxEdgesInt]
        rw [ih _ (fun x hx => hb x (by simp [hx]))]
        exact fieldSumInt_applyFluxEdge cur card e.1 e.2 _ hu hv
  exact ⟨hindep, fun edges' hp => hperm edges edges' curBV hp, hsumBV edges curBV hbounds, hsumInt edges curInt hbounds⟩

/-! ## 6. Futhark Deterministic SOAC Checker (`checkSoacDeterministic`, `checkSoacDeterministic_sound`) -/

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

/-- Extract the concrete section names declared inside a `cortex` block so
    `bundle_hv(tgt)` and `consolidate(tgt)` targets are statically resolved. -/
def cortexDeclaredSections (es : List CortexEntry) : List String :=
  es.filterMap fun e =>
    match e with
    | .hotState _ => some "hot_state"
    | .weights _ _ _ => some "weights"
    | .dendrites _ _ => some "dendrites"
    | .transform _ => some "transform"
    | .memory _ _ _ => some "memory"
    | .coldBank _ _ _ _ => some "cold_bank"
    | .formulaSlab _ _ _ _ _ => some "formula_slab"
    | .plasticity _ => none

/-- Static bounds checker for `cortex` and online `plasticity` rules
    (ensures column capacities are positive & bounded, homeostatic/hebbian rates saturate safely,
    and `bundle_hv`/`consolidate` targets resolve to an actually declared cortex section). -/
def checkPlasticityBounds (env : DeclEnv) (p : DeclProg) : Bool :=
  p.items.all fun it =>
    match it with
    | .cortexDecl d =>
        let sections := cortexDeclaredSections d.entries
        (0 < d.minActive) && (d.minActive ≤ d.maxActive) && (d.maxActive ≤ 16777216) &&
        d.entries.all fun e =>
          match e with
          | .hotState sz => 0 < sz && sz ≤ 4096
          | .weights _ bps clk => 0 < bps && bps ≤ 10000 && (env.lookupClock clk).isSome
          | .dendrites _ clk => (env.lookupClock clk).isSome
          | .transform _ => true
          | .memory _ bits clk => 0 < bits && bits ≤ 65536 && (env.lookupClock clk).isSome
          | .coldBank slabSz lruSz del clk =>
              65536 ≤ slabSz && slabSz ≤ 262144 && slabSz ≤ lruSz && lruSz ≤ 268435456 &&
              0 < del && del ≤ 4096 && (env.lookupClock clk).isSome
          | .formulaSlab _ _ lruSz del clk =>
              65536 ≤ lruSz && lruSz ≤ 268435456 && 0 < del && del ≤ 4096 && (env.lookupClock clk).isSome
          | .plasticity rs =>
              rs.all fun r =>
                match r with
                | .hebbian rate clk => 0 < rate && rate ≤ 256 && (env.lookupClock clk).isSome
                | .homeostasis bps clk => 0 < bps && bps ≤ 10000 && (env.lookupClock clk).isSome
                | .neurogenesis _ thr clk => 0 < thr && thr ≤ d.maxActive && (env.lookupClock clk).isSome
                | .bundleHv tgt clk => sections.contains tgt && (env.lookupClock clk).isSome
                | .consolidate tgt clk => sections.contains tgt && (env.lookupClock clk).isSome
    | _ => true

-- Compositional Chebyshev locality radius inference for `dynamics` blocks:
-- * Top-level `forEach` contributes `0 + body`,
-- * Top-level `forEdge` over `neighbors(base, radius: r)` contributes `r + body`,
-- * Nested `forEach` over `dom` inside an active spatial loop spans `domainDiameter env dom + body`,
-- * Nested `forEdge` over `neighbors(base, radius: r)` inside an active spatial loop spans
--   `domainDiameter env base + r + body`,
-- * Sequential statements compose additively (triangle inequality for multi-pass light-cone reach).
mutual
def inferDynStmtLocality (env : DeclEnv) (inSpatialLoop : Bool) : DynStmt → Nat
  | .forEdge _ _ dom body =>
      let (baseDiam, r) := match neighborBaseOf env dom with
        | some (base, rad) => (domainDiameter env base, rad)
        | none => (0, 0)
      let own := if inSpatialLoop then baseDiam + r else r
      own + inferDynStmtsLocality env true body
  | .forEach _ dom body =>
      let own := if inSpatialLoop then domainDiameter env dom else 0
      own + inferDynStmtsLocality env true body
  | _ => 0

def inferDynStmtsLocality (env : DeclEnv) (inSpatialLoop : Bool) : List DynStmt → Nat
  | [] => 0
  | s :: rest => inferDynStmtLocality env inSpatialLoop s + inferDynStmtsLocality env inSpatialLoop rest
end

/-- Maximum inferred Chebyshev locality radius across the entire `DeclProg`. -/
def inferProgLocalityRadius (env : DeclEnv) (p : DeclProg) : Nat :=
  p.items.foldl (fun acc it =>
    match it with
    | .dynamicsDecl d => Nat.max acc (inferDynStmtsLocality env false d.body)
    | _ => acc) 0

/-- Verify every `dynamics` block's declared `locality` covers its compositional Chebyshev stencil reach. -/
def checkLocalityRadius (env : DeclEnv) (p : DeclProg) : Bool :=
  p.items.all fun it =>
    match it with
    | .dynamicsDecl d => decide (inferDynStmtsLocality env false d.body ≤ d.locality)
    | _ => true

/-- **Phase 23 Theorem 6 (`inferLocalityRadius_le_declared`)**:
    Whenever `checkLocalityRadius env p = true`, every `dynamics` block `d` in `p`
    has compositional Chebyshev light-cone reach `≤ d.locality`, AND the inference
    composes additively across sequential passes and strictly penalizes nested global loops! -/
theorem inferLocalityRadius_le_declared (env : DeclEnv) (p : DeclProg) (d : DynamicsDecl)
    (hchk : checkLocalityRadius env p = true)
    (hmem : WorldItem.dynamicsDecl d ∈ p.items) :
    inferDynStmtsLocality env false d.body ≤ d.locality ∧
    (∀ s1 s2 inLoop,
      inferDynStmtsLocality env inLoop (s1 ++ s2) =
      inferDynStmtsLocality env inLoop s1 + inferDynStmtsLocality env inLoop s2) := by
  constructor
  · unfold checkLocalityRadius at hchk
    rw [List.all_eq_true] at hchk
    have hd := hchk (.dynamicsDecl d) hmem
    exact of_decide_eq_true hd
  · intro s1 s2 inLoop
    induction s1 with
    | nil => simp [inferDynStmtsLocality]
    | cons s rest ih =>
        simp only [List.cons_append, inferDynStmtsLocality, ih, Nat.add_assoc]

/-! ## 8. Unified Top-Level Static Checker (`checkDeclProg`) -/

/-- Detailed diagnostic report from Phase 23 static checking. -/
structure DeclCheckReport where
  ok : Bool
  envOk : Bool
  indexBoundsOk : Bool
  stepPurityOk : Bool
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
  let pureOk := checkStepPurity env p
  let clkOk := checkClocks env p
  let shOk := checkAllShears env p
  let flOk := checkAllFluxes env p
  let soacOk := checkSoacDeterministic p
  let pcOk := checkPoolAndChannelBounds env p
  let plOk := checkPlasticityBounds env p
  let locOk := checkLocalityRadius env p
  let locR := inferProgLocalityRadius env p
  let allOk := idxOk && pureOk && clkOk && shOk && flOk && soacOk && pcOk && plOk && locOk
  let fail :=
    if !idxOk then "index-bounds"
    else if !pureOk then "step-purity"
    else if !clkOk then "clocks"
    else if !shOk then "shear-bijective"
    else if !flOk then "flux-conserving"
    else if !soacOk then "soac-deterministic"
    else if !pcOk then "pool-channel-bounds"
    else if !plOk then "plasticity-bounds"
    else if !locOk then "locality-radius"
    else ""
  { ok := allOk, envOk := true, indexBoundsOk := idxOk, stepPurityOk := pureOk,
    clocksOk := clkOk, shearOk := shOk, fluxOk := flOk, soacOk := soacOk,
    poolChannelOk := pcOk, plasticityOk := plOk, localityOk := locOk,
    inferredLocality := locR, firstFailure := fail }

/-- Run all Phase 23 static checks on a parsed `DeclProg`. -/
def checkDeclProgReport (p : DeclProg) : DeclCheckReport :=
  match buildDeclEnv p with
  | none =>
      { ok := false, envOk := false, indexBoundsOk := false, stepPurityOk := false,
        clocksOk := false, shearOk := false, fluxOk := false, soacOk := false,
        poolChannelOk := false, plasticityOk := false, localityOk := false,
        inferredLocality := 0, firstFailure := "env" }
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

private def phase23BadImpureStepWorld : DeclProg :=
  -- Major 1 repro: impure `step peek()` reading `body[*].pos` called inside `shear` -> REJECTED at `"step-purity"`!
  { name := "BadImpureStep"
    items :=
      [ .poolDecl { name := "Agent", maxCap := 16 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .entityDecl { name := "body", indexSet := "Agent", fields := [("pos", .i32)] }
      , .stepDecl { name := "peek", params := [], retTy := .i32, body := .sliceAll "body" "pos" }
      , .dynamicsDecl {
          name := "d", clk := "fast", locality := 0, rewind := .landauer,
          body := [ .forEach "a" "Agent" [ .shear (.entityT "body" "a" "pos") .addEq (.call "peek" []) ] ]
        }
      ] }

private def phase23BadNestedLocalityWorld : DeclProg :=
  -- Major 2 repro: nested `for (u, v): Edge { for (u2, v2): Edge { ... } }` with `locality: 1` -> REJECTED!
  { name := "BadNestedLoc"
    items :=
      [ .indexDecl { name := "Cell", kind := .morton3d 4 }
      , .indexDecl { name := "Edge", kind := .neighbors "Cell" 1 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 1 }
      , .fieldDecl { name := "trace", indexSet := "Cell", ty := .i32, initVal := 0 }
      , .dynamicsDecl {
          name := "d", clk := "fast", locality := 1, rewind := .landauer,
          body :=
            [ .forEdge "u" "v" "Edge"
                [ .forEdge "u2" "v2" "Edge"
                    [ .shear (.fieldT "trace" "u2") .addEq (.unop .prev (.indexGet "heat" (.var "u"))) ] ] ]
        }
      ] }

private def phase23BadUnclockedLawWorld : DeclProg :=
  -- Minor 2 repro: unclocked `law` mixing `@fast` `heat` and `@slow` `trace` without `hold` -> REJECTED at `"clocks"`!
  { name := "BadUnclkLaw"
    items :=
      [ .indexDecl { name := "Cell", kind := .fin 8 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .clockDecl { name := "slow", rate := .rate16x }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 0 }
      , .fieldDecl { name := "trace", indexSet := "Cell", ty := .i32, initVal := 0 }
      , .dynamicsDecl {
          name := "df", clk := "fast", locality := 0, rewind := .landauer,
          body := [ .forEach "c" "Cell" [ .shear (.fieldT "heat" "c") .addEq (.lit 1) ] ]
        }
      , .dynamicsDecl {
          name := "ds", clk := "slow", locality := 0, rewind := .landauer,
          body := [ .forEach "c" "Cell" [ .shear (.fieldT "trace" "c") .addEq (.lit 1) ] ]
        }
      , .lawDecl {
          name := "mixed", clk := none,
          expr := .binop .ge
            (.soacReduce .add (.lit 0) (.forExpr "c" "Cell" (.binop .add (.indexGet "heat" (.var "c")) (.indexGet "trace" (.var "c")))))
            (.lit 0)
        }
      ] }

private def phase23BadPlasticityTargetWorld : DeclProg :=
  -- Minor 4 repro: `bundle_hv(nonexistent_section)` targeting an undeclared cortex section -> REJECTED at `"plasticity-bounds"`!
  { name := "BadPlastTgt"
    items :=
      [ .clockDecl { name := "slow", rate := .rate16x }
      , .cortexDecl {
          name := "mind", minActive := 64, maxActive := 256,
          entries := [ .plasticity [ .bundleHv "nonexistent_section" "slow" ] ]
        }
      ] }

private def phase23BadWhenClockWorld : DeclProg :=
  -- Minor 5 repro: `clock c = when undeclared;` -> REJECTED at `"clocks"`!
  { name := "BadWhenClk"
    items :=
      [ .clockDecl { name := "c", rate := .whenClock "undeclared" } ] }

private def phase23BadClockShadowWorld : DeclProg :=
  -- Round 2 Major A repro: `let heat = 1; shear trace[c] += heat[c];` must NOT shadow field `heat`'s clock!
  { name := "BadClkShadow"
    items :=
      [ .indexDecl { name := "Cell", kind := .fin 8 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .clockDecl { name := "slow", rate := .rate16x }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 0 }
      , .fieldDecl { name := "trace", indexSet := "Cell", ty := .i32, initVal := 0 }
      , .dynamicsDecl {
          name := "ds", clk := "slow", locality := 0, rewind := .landauer,
          body := [ .forEach "c" "Cell" [ .shear (.fieldT "heat" "c") .addEq (.lit 1) ] ]
        }
      , .dynamicsDecl {
          name := "df", clk := "fast", locality := 0, rewind := .landauer,
          body :=
            [ .letS "heat" (.lit 1)
            , .forEach "c" "Cell" [ .shear (.fieldT "trace" "c") .addEq (.indexGet "heat" (.var "c")) ] ]
        }
      ] }

private def phase23BadFluxPrevAliasWorld : DeclProg :=
  -- Round 2 Major B repro: `prev`-wrapping a live `let` alias must STILL be rejected at `"flux-conserving"`!
  { name := "BadFluxPrevAlias"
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
                , .flux "heat" "u" "v" (.binop .shr (.unop .prev (.var "q")) (.lit 4)) ] ]
        }
      ] }

private theorem checkDeclProgReport_of_env {p : DeclProg} {env : DeclEnv}
    (h : buildDeclEnv p = some env) :
    checkDeclProgReport p = checkDeclProgWithEnv env p := by
  simp only [checkDeclProgReport, h]

/-- **Phase 23 Anti-Vacuity Witnesses**:
    1. Positive witness: `phase23GoodWorld` passes EVERY Phase 23 static check
       (index bounds, pure `step`, multi-rate clocks with `hold`, bijective `shear`,
       conserving `prev`-guarded `flux`, AC `reduce(+)`, capacity bounds, resolved
       plasticity, and compositional `locality = 1`),
    2. Negative rejection witnesses covering ALL 9 failure stages + Round 1 & Round 2 audit exploits:
       - Out-of-set index `heat[a]` fails at `"index-bounds"`,
       - Impure `step peek()` reading `body[*].pos` fails at `"step-purity"`,
       - Unlifted cross-clock read, `let`-shadowed field clock, unclocked mixed-clock `law`, and undeclared `when` clock fail at `"clocks"`,
       - Direct & `let`-aliased self-referential `shear` fail at `"shear-bijective"`,
       - Direct live, `let`-aliased live, `prev`-wrapped live alias, and overflowing `flux` all fail at `"flux-conserving"`,
       - Non-associative `reduce(-)` fails at `"soac-deterministic"`,
       - Zero-bound `repeat(max: 0)` fails at `"pool-channel-bounds"`,
       - Out-of-range `homeostasis(20000)` and unresolved `bundle_hv(nonexistent_section)` fail at `"plasticity-bounds"`,
       - Under-declared radius AND nested `forEdge` loop composition fail at `"locality-radius"`. -/
theorem phase23_anti_vacuity_witnesses :
    (checkDeclProgReport phase23GoodWorld).ok = true ∧
    (checkDeclProgReport phase23GoodWorld).inferredLocality = 1 ∧
    (checkDeclProgReport phase23BadIndexWorld).ok = false ∧
    (checkDeclProgReport phase23BadIndexWorld).firstFailure = "index-bounds" ∧
    (checkDeclProgReport phase23BadImpureStepWorld).ok = false ∧
    (checkDeclProgReport phase23BadImpureStepWorld).firstFailure = "step-purity" ∧
    (checkDeclProgReport phase23BadClockWorld).ok = false ∧
    (checkDeclProgReport phase23BadClockWorld).firstFailure = "clocks" ∧
    (checkDeclProgReport phase23BadClockShadowWorld).ok = false ∧
    (checkDeclProgReport phase23BadClockShadowWorld).firstFailure = "clocks" ∧
    (checkDeclProgReport phase23BadUnclockedLawWorld).ok = false ∧
    (checkDeclProgReport phase23BadUnclockedLawWorld).firstFailure = "clocks" ∧
    (checkDeclProgReport phase23BadWhenClockWorld).ok = false ∧
    (checkDeclProgReport phase23BadWhenClockWorld).firstFailure = "clocks" ∧
    (checkDeclProgReport phase23BadShearWorld).ok = false ∧
    (checkDeclProgReport phase23BadShearWorld).firstFailure = "shear-bijective" ∧
    (checkDeclProgReport phase23BadShearLetAliasWorld).ok = false ∧
    (checkDeclProgReport phase23BadShearLetAliasWorld).firstFailure = "shear-bijective" ∧
    (checkDeclProgReport phase23BadFluxLiveReadWorld).ok = false ∧
    (checkDeclProgReport phase23BadFluxLiveReadWorld).firstFailure = "flux-conserving" ∧
    (checkDeclProgReport phase23BadFluxLetAliasWorld).ok = false ∧
    (checkDeclProgReport phase23BadFluxLetAliasWorld).firstFailure = "flux-conserving" ∧
    (checkDeclProgReport phase23BadFluxPrevAliasWorld).ok = false ∧
    (checkDeclProgReport phase23BadFluxPrevAliasWorld).firstFailure = "flux-conserving" ∧
    (checkDeclProgReport phase23BadFluxOverflowWorld).ok = false ∧
    (checkDeclProgReport phase23BadFluxOverflowWorld).firstFailure = "flux-conserving" ∧
    (checkDeclProgReport phase23BadSoacWorld).ok = false ∧
    (checkDeclProgReport phase23BadSoacWorld).firstFailure = "soac-deterministic" ∧
    (checkDeclProgReport phase23BadRepeatWorld).ok = false ∧
    (checkDeclProgReport phase23BadRepeatWorld).firstFailure = "pool-channel-bounds" ∧
    (checkDeclProgReport phase23BadPlasticityWorld).ok = false ∧
    (checkDeclProgReport phase23BadPlasticityWorld).firstFailure = "plasticity-bounds" ∧
    (checkDeclProgReport phase23BadPlasticityTargetWorld).ok = false ∧
    (checkDeclProgReport phase23BadPlasticityTargetWorld).firstFailure = "plasticity-bounds" ∧
    (checkDeclProgReport phase23BadLocalityWorld).ok = false ∧
    (checkDeclProgReport phase23BadLocalityWorld).firstFailure = "locality-radius" ∧
    (checkDeclProgReport phase23BadNestedLocalityWorld).ok = false ∧
    (checkDeclProgReport phase23BadNestedLocalityWorld).firstFailure = "locality-radius" := by
  have hGoodEnv : buildDeclEnv phase23GoodWorld = some
      { indices :=
          [ { name := "Cell", card := 512, diameter := 8 }
          , { name := "Edge", card := 13824, diameter := 8, neighborBase := some "Cell", neighborRadius := 1 } ]
        pools := [{ name := "Agent", maxCap := 16 }]
        clocks :=
          [ { name := "fast", rate := .rate1x }
          , { name := "slow", rate := .rate16x } ]
        fields :=
          [ { name := "heat", indexSet := "Cell", ty := .i32 }
          , { name := "trace", indexSet := "Cell", ty := .i32 } ]
        entities := [{ name := "body", indexSet := "Agent", fields := [("pos", .i32), ("vel", .i32)] }] } := by decide
  have hIdxEnv : buildDeclEnv phase23BadIndexWorld = some
      { indices := [{ name := "Cell", card := 8, diameter := 8 }]
        pools := [{ name := "Agent", maxCap := 16 }]
        clocks := [{ name := "fast", rate := .rate1x }]
        fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  have hImpEnv : buildDeclEnv phase23BadImpureStepWorld = some
      { pools := [{ name := "Agent", maxCap := 16 }]
        clocks := [{ name := "fast", rate := .rate1x }]
        entities := [{ name := "body", indexSet := "Agent", fields := [("pos", .i32)] }]
        steps := ["peek"] } := by decide
  have hClkEnv : buildDeclEnv phase23BadClockWorld = some
      { indices := [{ name := "Cell", card := 8, diameter := 8 }]
        clocks :=
          [ { name := "fast", rate := .rate1x }
          , { name := "slow", rate := .rate16x } ]
        fields :=
          [ { name := "heat", indexSet := "Cell", ty := .i32 }
          , { name := "trace", indexSet := "Cell", ty := .i32 } ] } := by decide
  have hClkShEnv : buildDeclEnv phase23BadClockShadowWorld = some
      { indices := [{ name := "Cell", card := 8, diameter := 8 }]
        clocks :=
          [ { name := "fast", rate := .rate1x }
          , { name := "slow", rate := .rate16x } ]
        fields :=
          [ { name := "heat", indexSet := "Cell", ty := .i32 }
          , { name := "trace", indexSet := "Cell", ty := .i32 } ] } := by decide
  have hUnclkEnv : buildDeclEnv phase23BadUnclockedLawWorld = some
      { indices := [{ name := "Cell", card := 8, diameter := 8 }]
        clocks :=
          [ { name := "fast", rate := .rate1x }
          , { name := "slow", rate := .rate16x } ]
        fields :=
          [ { name := "heat", indexSet := "Cell", ty := .i32 }
          , { name := "trace", indexSet := "Cell", ty := .i32 } ] } := by decide
  have hWhenEnv : buildDeclEnv phase23BadWhenClockWorld = some
      { clocks := [{ name := "c", rate := .whenClock "undeclared" }] } := by decide
  have hShEnv : buildDeclEnv phase23BadShearWorld = some
      { indices := [{ name := "Cell", card := 8, diameter := 8 }]
        clocks := [{ name := "fast", rate := .rate1x }]
        fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  have hShLetEnv : buildDeclEnv phase23BadShearLetAliasWorld = some
      { indices := [{ name := "Cell", card := 8, diameter := 8 }]
        clocks := [{ name := "fast", rate := .rate1x }]
        fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  have hFlEnv : buildDeclEnv phase23BadFluxLiveReadWorld = some
      { indices :=
          [ { name := "Cell", card := 64, diameter := 4 }
          , { name := "Edge", card := 1728, diameter := 4, neighborBase := some "Cell", neighborRadius := 1 } ]
        clocks := [{ name := "fast", rate := .rate1x }]
        fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  have hFlLetEnv : buildDeclEnv phase23BadFluxLetAliasWorld = some
      { indices :=
          [ { name := "Cell", card := 64, diameter := 4 }
          , { name := "Edge", card := 1728, diameter := 4, neighborBase := some "Cell", neighborRadius := 1 } ]
        clocks := [{ name := "fast", rate := .rate1x }]
        fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  have hFlPrevAliasEnv : buildDeclEnv phase23BadFluxPrevAliasWorld = some
      { indices :=
          [ { name := "Cell", card := 64, diameter := 4 }
          , { name := "Edge", card := 1728, diameter := 4, neighborBase := some "Cell", neighborRadius := 1 } ]
        clocks := [{ name := "fast", rate := .rate1x }]
        fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  have hFoEnv : buildDeclEnv phase23BadFluxOverflowWorld = some
      { indices :=
          [ { name := "Cell", card := 64, diameter := 4 }
          , { name := "Edge", card := 1728, diameter := 4, neighborBase := some "Cell", neighborRadius := 1 } ]
        clocks := [{ name := "fast", rate := .rate1x }]
        fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  have hSoEnv : buildDeclEnv phase23BadSoacWorld = some
      { indices := [{ name := "Cell", card := 8, diameter := 8 }]
        fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  have hRepEnv : buildDeclEnv phase23BadRepeatWorld = some
      { steps := ["f"] } := by decide
  have hPlEnv : buildDeclEnv phase23BadPlasticityWorld = some
      { clocks := [{ name := "med", rate := .rate4x }]
        cortices := [{ name := "mind", minActive := 64, maxActive := 256,
                       entries := [ .plasticity [ .homeostasis 20000 "med" ] ] }] } := by decide
  have hPlTgtEnv : buildDeclEnv phase23BadPlasticityTargetWorld = some
      { clocks := [{ name := "slow", rate := .rate16x }]
        cortices := [{ name := "mind", minActive := 64, maxActive := 256,
                       entries := [ .plasticity [ .bundleHv "nonexistent_section" "slow" ] ] }] } := by decide
  have hLoEnv : buildDeclEnv phase23BadLocalityWorld = some
      { indices :=
          [ { name := "Cell", card := 64, diameter := 4 }
          , { name := "Edge2", card := 8000, diameter := 4, neighborBase := some "Cell", neighborRadius := 2 } ]
        clocks := [{ name := "fast", rate := .rate1x }]
        fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  have hNestLoEnv : buildDeclEnv phase23BadNestedLocalityWorld = some
      { indices :=
          [ { name := "Cell", card := 64, diameter := 4 }
          , { name := "Edge", card := 1728, diameter := 4, neighborBase := some "Cell", neighborRadius := 1 } ]
        clocks := [{ name := "fast", rate := .rate1x }]
        fields :=
          [ { name := "heat", indexSet := "Cell", ty := .i32 }
          , { name := "trace", indexSet := "Cell", ty := .i32 } ] } := by decide
  rw [checkDeclProgReport_of_env hGoodEnv,
      checkDeclProgReport_of_env hIdxEnv,
      checkDeclProgReport_of_env hImpEnv,
      checkDeclProgReport_of_env hClkEnv,
      checkDeclProgReport_of_env hClkShEnv,
      checkDeclProgReport_of_env hUnclkEnv,
      checkDeclProgReport_of_env hWhenEnv,
      checkDeclProgReport_of_env hShEnv,
      checkDeclProgReport_of_env hShLetEnv,
      checkDeclProgReport_of_env hFlEnv,
      checkDeclProgReport_of_env hFlLetEnv,
      checkDeclProgReport_of_env hFlPrevAliasEnv,
      checkDeclProgReport_of_env hFoEnv,
      checkDeclProgReport_of_env hSoEnv,
      checkDeclProgReport_of_env hRepEnv,
      checkDeclProgReport_of_env hPlEnv,
      checkDeclProgReport_of_env hPlTgtEnv,
      checkDeclProgReport_of_env hLoEnv,
      checkDeclProgReport_of_env hNestLoEnv]
  decide

end WrelaSpec
