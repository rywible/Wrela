/-
  WrelaLang.DeclModule — Acyclic Static Module Monomorphization for `.Wrela 2.0` (Phase 34).

  Turns a multi-file `ModuleGraph` (`entryPath` + parsed `SourceUnit`s) into a single
  closed, import-free `DeclProg` via:
  - Explicit DFS cycle detection (`E2002`) with bounded structural fuel.
  - Unresolved import path detection (`E2001`).
  - Static parameter arity & kind checking (`E2003`: `type`, `index`, `const`).
  - Capture-avoiding substitution of module parameters and deterministic alias
    prefixing (`Alias__name`) for imported declarations and internal references.

  Proved properties (strict 3-axiom TCB hygiene):
  - `monomorphizeWorld_no_remaining_imports`: no `.importDecl` survives monomorphization.
  - `monomorphizeWorld_acyclic`: if `monomorphizeWorld g = .ok prog`, there is no
    directed import cycle reachable from `g.entryPath`.
  - `monomorphizeWorld_self_cycle_err`: any self-importing entry unit fails with `E2002`.
  - `monomorphizeWorld_no_imports_preserves`: an import-free entry world is returned intact.
-/
import WrelaCore
import WrelaLang.DeclAST

namespace WrelaLang

open WrelaCore

/-- A closed graph of parsed `.Wrela 2.0` source units rooted at `entryPath`. -/
structure ModuleGraph where
  entryPath : String
  units : List SourceUnit
  deriving Repr, BEq

/-- Look up a `SourceUnit` by path in a `ModuleGraph`. -/
def ModuleGraph.findUnit (g : ModuleGraph) (path : String) : Option SourceUnit :=
  g.units.find? (fun u => u.path == path)

/-- Collect every `ImportDecl` declared in a `SourceUnit` (top-level, inside `world`, and inside `modules`). -/
def SourceUnit.allImports (u : SourceUnit) : List ImportDecl :=
  let fromItems (its : List WorldItem) : List ImportDecl :=
    its.filterMap (fun it => match it with | .importDecl d => some d | _ => none)
  let worldImps := match u.world with | some w => fromItems w.items | none => []
  let modImps := u.modules.flatMap (fun m => fromItems m.items)
  u.imports ++ worldImps ++ modImps

/-- Collect the top-level declared identifier name of a `WorldItem` (if any). -/
def WorldItem.declName? : WorldItem → Option String
  | .importDecl _ => none
  | .typeDecl d => some d.name
  | .indexDecl d => some d.name
  | .poolDecl d => some d.name
  | .clockDecl d => some d.name
  | .fieldDecl d => some d.name
  | .channelDecl d => some d.name
  | .entityDecl d => some d.name
  | .htableDecl d => some d.name
  | .shapeDecl d => some d.name
  | .cortexDecl d => some d.name
  | .stepDecl d => some d.name
  | .dynamicsDecl d => some d.name
  | .lawDecl d => some d.name
  | .probeDecl d => some d.name
  | .tuneDecl d => some d.name
  | .bundleDecl d => some d.name
  | .testDecl d => some d.name

/-- All enum variant constructor names introduced by a list of `WorldItem`s. -/
def collectVariantNames (its : List WorldItem) : List String :=
  its.flatMap fun it =>
    match it with
    | .typeDecl d =>
        match d.body with
        | .enumT vs => vs.map Prod.fst
        | .recordT _ => []
    | _ => []

/-- Substitution & alias-prefixing environment for instantiating a `ModuleDecl`. -/
structure SubstEnv where
  tyMap : List (String × DeclTy) := []
  idxMap : List (String × String) := []
  constMap : List (String × Nat) := []
  prefixStr : String := ""
  localDecls : List String := []
  deriving Repr, BEq

def SubstEnv.lookupTy (env : SubstEnv) (nm : String) : Option DeclTy :=
  (env.tyMap.find? (fun p => p.1 == nm)).map Prod.snd

def SubstEnv.lookupIdx (env : SubstEnv) (nm : String) : Option String :=
  (env.idxMap.find? (fun p => p.1 == nm)).map Prod.snd

def SubstEnv.lookupConst (env : SubstEnv) (nm : String) : Option Nat :=
  (env.constMap.find? (fun p => p.1 == nm)).map Prod.snd

def SubstEnv.qualify (env : SubstEnv) (nm : String) : String :=
  if env.prefixStr == "" then nm else env.prefixStr ++ "__" ++ nm

def SubstEnv.renameRef (env : SubstEnv) (bound : List String) (nm : String) : String :=
  if bound.contains nm then nm
  else if env.localDecls.contains nm then env.qualify nm
  else nm

def SubstEnv.renameDom (env : SubstEnv) (nm : String) : String :=
  match env.lookupIdx nm with
  | some target => target
  | none => if env.localDecls.contains nm then env.qualify nm else nm

/-- Check and bind module parameters against concrete `import` arguments (`E2003`). -/
def bindModuleParams (params : List ModuleParam) (args : List ModuleArg) (sp : Span)
    (prefixStr : String) (localDecls : List String) : CheckM SubstEnv :=
  let args := if args.isEmpty && params.all (fun p => p.defaultNat.isSome) then
    params.filterMap (fun p => p.defaultNat.map ModuleArg.natArg)
  else args
  if params.length != args.length then
    CheckM.fail "E2003" sp
      s!"module argument count mismatch: expected {params.length}, got {args.length}"
  else
    let rec go (ps : List ModuleParam) (as' : List ModuleArg) (env : SubstEnv) : CheckM SubstEnv :=
      match ps, as' with
      | [], [] => .ok env
      | p :: ps', a :: as'' =>
          match p.kind, a with
          | .typeParam, .tyArg ty =>
              go ps' as'' { env with tyMap := (p.name, ty) :: env.tyMap }
          | .typeParam, .identArg nm =>
              go ps' as'' { env with tyMap := (p.name, .named nm) :: env.tyMap }
          | .indexParam, .identArg nm =>
              go ps' as'' { env with idxMap := (p.name, nm) :: env.idxMap }
          | .constParam, .natArg n =>
              go ps' as'' { env with constMap := (p.name, n) :: env.constMap }
          | .typeParam, .natArg _ =>
              CheckM.fail "E2003" sp s!"module parameter `{p.name}` expects a type, got integer literal"
          | .indexParam, .tyArg _ =>
              CheckM.fail "E2003" sp s!"module parameter `{p.name}` expects an index domain, got primitive type"
          | .indexParam, .natArg _ =>
              CheckM.fail "E2003" sp s!"module parameter `{p.name}` expects an index domain, got integer literal"
          | .constParam, .tyArg _ =>
              CheckM.fail "E2003" sp s!"module parameter `{p.name}` expects a const integer, got type"
          | .constParam, .identArg _ =>
              CheckM.fail "E2003" sp s!"module parameter `{p.name}` expects a const integer, got identifier"
      | _, _ => CheckM.fail "E2003" sp "module argument count mismatch"
    go params args { prefixStr := prefixStr, localDecls := localDecls }

/-! ## 1. Capture-Avoiding Substitution & Prefixing -/

def substDeclTy (env : SubstEnv) : DeclTy → DeclTy
  | .vec3 inner => .vec3 (substDeclTy env inner)
  | .fiber8 inner => .fiber8 (substDeclTy env inner)
  | .idx dom => .idx (env.renameDom dom)
  | .named nm =>
      match env.lookupTy nm with
      | some ty => ty
      | none => if env.localDecls.contains nm then .named (env.qualify nm) else .named nm
  | other => other

def substShapeExpr (env : SubstEnv) (bound : List String) : ShapeExpr → ShapeExpr
  | .boxS sp w h d => .boxS sp w h d
  | .sphereS sp r => .sphereS sp r
  | .varS sp nm => .varS sp (env.renameRef bound nm)
  | .unionS sp a b => .unionS sp (substShapeExpr env bound a) (substShapeExpr env bound b)
  | .interS sp a b => .interS sp (substShapeExpr env bound a) (substShapeExpr env bound b)
  | .diffS sp a b => .diffS sp (substShapeExpr env bound a) (substShapeExpr env bound b)
  | .moveS sp s dx dy dz => .moveS sp (substShapeExpr env bound s) dx dy dz
  | .rotorS sp s rx ry rz rw => .rotorS sp (substShapeExpr env bound s) rx ry rz rw
  | .repS sp s rx ry rz => .repS sp (substShapeExpr env bound s) rx ry rz

def substDeclPat (env : SubstEnv) : DeclPat → DeclPat
  | .variant nm b =>
      let nm' := if env.localDecls.contains nm then env.qualify nm else nm
      .variant nm' b
  | p => p

mutual
def substDeclExpr (env : SubstEnv) (bound : List String) : DeclExpr → DeclExpr
  | .lit sp n => .lit sp n
  | .boolLit sp b => .boolLit sp b
  | .strLit sp s => .strLit sp s
  | .var sp x =>
      if bound.contains x then .var sp x
      else match env.lookupConst x with
      | some n => .lit sp n
      | none =>
          match env.lookupIdx x with
          | some d => .var sp d
          | none => .var sp (env.renameRef bound x)
  | .vec3Lit sp x y z =>
      .vec3Lit sp (substDeclExpr env bound x) (substDeclExpr env bound y) (substDeclExpr env bound z)
  | .binop sp op a b =>
      .binop sp op (substDeclExpr env bound a) (substDeclExpr env bound b)
  | .unop sp op a =>
      .unop sp op (substDeclExpr env bound a)
  | .call sp fn args =>
      .call sp (env.renameRef [] fn) (substDeclExprList env bound args)
  | .indexGet sp arr idx =>
      .indexGet sp (env.renameRef bound arr) (substDeclExpr env bound idx)
  | .indexGet2 sp arr i1 i2 =>
      .indexGet2 sp (env.renameRef bound arr) (substDeclExpr env bound i1) (substDeclExpr env bound i2)
  | .entityField sp ent idx fld =>
      .entityField sp (env.renameRef bound ent) (substDeclExpr env bound idx) fld
  | .entityField2 sp ent i1 i2 fld =>
      .entityField2 sp (env.renameRef bound ent) (substDeclExpr env bound i1) (substDeclExpr env bound i2) fld
  | .fieldGet sp e fld =>
      .fieldGet sp (substDeclExpr env bound e) fld
  | .sliceAll sp ent fld =>
      .sliceAll sp (env.renameRef bound ent) fld
  | .letE sp x v b =>
      .letE sp x (substDeclExpr env bound v) (substDeclExpr env (x :: bound) b)
  | .ifE sp c t e =>
      .ifE sp (substDeclExpr env bound c) (substDeclExpr env bound t) (substDeclExpr env bound e)
  | .matchE sp s arms =>
      .matchE sp (substDeclExpr env bound s) (substDeclArmList env bound arms)
  | .repeatE sp k acc init body =>
      .repeatE sp k acc (substDeclExpr env bound init) (substDeclExpr env (acc :: bound) body)
  | .foldE sp v dom acc init body =>
      .foldE sp v (env.renameDom dom) acc (substDeclExpr env bound init)
        (substDeclExpr env (v :: acc :: bound) body)
  | .forExpr sp v dom body =>
      .forExpr sp v (env.renameDom dom) (substDeclExpr env (v :: bound) body)
  | .soacMap sp v dom body =>
      .soacMap sp v (env.renameDom dom) (substDeclExpr env (v :: bound) body)
  | .soacReduce sp op init src =>
      .soacReduce sp op (substDeclExpr env bound init) (substDeclExpr env bound src)
  | .soacScan sp op init src =>
      .soacScan sp op (substDeclExpr env bound init) (substDeclExpr env bound src)
  | .soacScatter sp op dst idx src =>
      .soacScatter sp op (env.renameRef bound dst)
        (substDeclExpr env bound idx) (substDeclExpr env bound src)

def substDeclExprList (env : SubstEnv) (bound : List String) : List DeclExpr → List DeclExpr
  | [] => []
  | e :: es => substDeclExpr env bound e :: substDeclExprList env bound es

def substDeclArmList (env : SubstEnv) (bound : List String) :
    List (DeclPat × DeclExpr) → List (DeclPat × DeclExpr)
  | [] => []
  | (p, e) :: rest =>
      let b' := match p with | .variant _ (some x) => x :: bound | _ => bound
      (substDeclPat env p, substDeclExpr env b' e) :: substDeclArmList env bound rest
end

def substShearTarget (env : SubstEnv) (bound : List String) : ShearTarget → ShearTarget
  | .varT v => .varT (env.renameRef bound v)
  | .fieldT f i => .fieldT (env.renameRef bound f) i
  | .field2T f i j => .field2T (env.renameRef bound f) i j
  | .entityT e i f => .entityT (env.renameRef bound e) i f
  | .entity2T e i j f => .entity2T (env.renameRef bound e) i j f

mutual
def substDynStmt (env : SubstEnv) (bound : List String) : DynStmt → DynStmt
  | .letS sp x e => .letS sp x (substDeclExpr env bound e)
  | .shear sp tgt op rhs => .shear sp (substShearTarget env bound tgt) op (substDeclExpr env bound rhs)
  | .store sp f i rhs => .store sp (env.renameRef bound f) i (substDeclExpr env bound rhs)
  | .flux sp f u v q => .flux sp (env.renameRef bound f) u v (substDeclExpr env bound q)
  | .forEach sp v dom body =>
      .forEach sp v (env.renameDom dom) (substDynStmtList env (v :: bound) body)
  | .forEdge sp u v dom body =>
      .forEdge sp u v (env.renameDom dom) (substDynStmtList env (u :: v :: bound) body)
  | .spawn sp p init => .spawn sp (env.renameRef bound p) (substDeclExpr env bound init)
  | .retire sp p idx => .retire sp (env.renameRef bound p) idx
  | .pushChan sp ch v => .pushChan sp (env.renameRef bound ch) (substDeclExpr env bound v)
  | .popChan sp b ch => .popChan sp b (env.renameRef bound ch)

def substDynStmtList (env : SubstEnv) (bound : List String) : List DynStmt → List DynStmt
  | [] => []
  | s :: ss =>
      let bound' := match s with
        | .letS _ x _ => x :: bound
        | .popChan _ b _ => b :: bound
        | _ => bound
      substDynStmt env bound s :: substDynStmtList env bound' ss
end

def substPlasticityRule (env : SubstEnv) : PlasticityRule → PlasticityRule
  | .hebbian r clk => .hebbian r (env.renameRef [] clk)
  | .homeostasis bps clk => .homeostasis bps (env.renameRef [] clk)
  | .neurogenesis tv th clk => .neurogenesis (env.renameRef [] tv) th (env.renameRef [] clk)
  | .bundleHv tgt clk => .bundleHv (env.renameRef [] tgt) (env.renameRef [] clk)
  | .consolidate tgt clk => .consolidate (env.renameRef [] tgt) (env.renameRef [] clk)

def substCortexEntry (env : SubstEnv) : CortexEntry → CortexEntry
  | .hotState b => .hotState b
  | .weights k p clk => .weights k p (env.renameRef [] clk)
  | .dendrites k clk => .dendrites k (env.renameRef [] clk)
  | .transform k => .transform k
  | .memory k b clk => .memory k b (env.renameRef [] clk)
  | .coldBank sb lb d clk => .coldBank sb lb d (env.renameRef [] clk)
  | .formulaSlab b mk lb d clk => .formulaSlab b mk lb d (env.renameRef [] clk)
  | .plasticity rs => .plasticity (rs.map (substPlasticityRule env))

/-- Substitute a parent module's `SubstEnv` into a child `import`'s `ModuleArg`s so
    `module Outer<type T, index D, const K> { import "leaf.Wrela" as L<K, T, D>; }` forwards cleanly. -/
def substModuleArg (env : SubstEnv) : ModuleArg → ModuleArg
  | .tyArg ty => .tyArg (substDeclTy env ty)
  | .natArg n => .natArg n
  | .identArg nm =>
      match env.lookupConst nm with
      | some n => .natArg n
      | none =>
          match env.lookupTy nm with
          | some ty => .tyArg ty
          | none => .identArg (env.renameDom nm)

def substImportDecl (env : SubstEnv) (d : ImportDecl) : ImportDecl :=
  { d with args := d.args.map (substModuleArg env) }

def substWorldItem (env : SubstEnv) : WorldItem → WorldItem
  | .importDecl d => .importDecl d
  | .typeDecl d =>
      let body' := match d.body with
        | .enumT vs => .enumT (vs.map fun (vn, mty) => (env.qualify vn, mty.map (substDeclTy env)))
        | .recordT fs => .recordT (fs.map fun (fn, ty) => (fn, substDeclTy env ty))
      .typeDecl { d with name := env.qualify d.name, body := body' }
  | .indexDecl d =>
      let kind' := match d.kind with
        | .fin n => .fin n
        | .morton2d n => .morton2d n
        | .grid2d nx ny => .grid2d nx ny
        | .morton3d n => .morton3d n
        | .grid3d nx ny nz => .grid3d nx ny nz
        | .prod l r => .prod (env.renameDom l) (env.renameDom r)
        | .neighbors b r bm => .neighbors (env.renameDom b) r bm
      .indexDecl { d with name := env.qualify d.name, kind := kind' }
  | .poolDecl d => .poolDecl { d with name := env.qualify d.name }
  | .clockDecl d =>
      let rate' := match d.rate with
        | .whenClock c => .whenClock (env.renameRef [] c)
        | other => other
      .clockDecl { d with name := env.qualify d.name, rate := rate' }
  | .fieldDecl d =>
      .fieldDecl { d with
        name := env.qualify d.name,
        indexSet := env.renameDom d.indexSet,
        ty := substDeclTy env d.ty,
        clk := d.clk.map (env.renameRef []) }
  | .channelDecl d =>
      .channelDecl { d with name := env.qualify d.name, ty := substDeclTy env d.ty }
  | .entityDecl d =>
      .entityDecl { d with
        name := env.qualify d.name,
        indexSet := env.renameDom d.indexSet,
        fields := d.fields.map fun (fn, ty) => (fn, substDeclTy env ty),
        clk := d.clk.map (env.renameRef []) }
  | .htableDecl d =>
      .htableDecl { d with
        name := env.qualify d.name,
        keyTy := substDeclTy env d.keyTy,
        valTy := substDeclTy env d.valTy,
        clk := d.clk.map (env.renameRef []) }
  | .shapeDecl d =>
      let lets' := d.lets.foldl (fun (acc, bnd) (ln, se) =>
        (acc ++ [(ln, substShapeExpr env bnd se)], ln :: bnd)) ([], [d.paramName])
      .shapeDecl { d with
        name := env.qualify d.name,
        paramTy := substDeclTy env d.paramTy,
        retTy := substDeclTy env d.retTy,
        lets := lets'.1,
        body := substShapeExpr env lets'.2 d.body }
  | .cortexDecl d =>
      .cortexDecl { d with
        name := env.qualify d.name,
        entries := d.entries.map (substCortexEntry env) }
  | .stepDecl d =>
      let pNames := d.params.map Prod.fst
      .stepDecl { d with
        name := env.qualify d.name,
        params := d.params.map fun (pn, ty) => (pn, substDeclTy env ty),
        retTy := substDeclTy env d.retTy,
        body := substDeclExpr env pNames d.body }
  | .dynamicsDecl d =>
      let bnd := match d.blanket with | some a => [a] | none => []
      .dynamicsDecl { d with
        name := env.qualify d.name,
        clk := env.renameRef [] d.clk,
        body := substDynStmtList env bnd d.body }
  | .lawDecl d =>
      .lawDecl { d with
        name := env.qualify d.name,
        clk := d.clk.map (env.renameRef []),
        expr := substDeclExpr env [] d.expr }
  | .probeDecl d =>
      .probeDecl { d with
        name := env.qualify d.name,
        clk := d.clk.map (env.renameRef []),
        expr := substDeclExpr env [] d.expr }
  | .tuneDecl d =>
      .tuneDecl { d with
        name := env.qualify d.name,
        entries := d.entries.map fun e => { e with target := env.renameRef [] e.target } }
  | .bundleDecl d =>
      .bundleDecl { d with
        name := env.qualify d.name,
        growClock := env.renameRef [] d.growClock }
  | .testDecl d =>
      .testDecl { d with
        name := env.qualify d.name,
        assertions := substDeclExprList env [] d.assertions }

/-- Use the normal parameter binder to produce an unqualified standalone
    view. The imported view retains its template and original source spans. -/
def standaloneDeclWorld (d : ModuleDecl) : CheckM DeclProg := do
  let env ← bindModuleParams d.params [] d.span "" []
  let items := d.items.map fun it => match it with
    | .importDecl imp => .importDecl (substImportDecl env imp)
    | other => substWorldItem env other
  return { name := d.name, span := d.span, items }

/-! ## 2. Acyclic DFS Module Monomorphizer (`monomorphizeWorld`) -/

def isImportItem : WorldItem → Bool
  | .importDecl _ => true
  | _ => false

/- Recursively expand a single `ImportDecl` using DFS cycle detection (`visiting`) and bounded fuel. -/
mutual
def expandImportF : Nat → ModuleGraph → List String → String → ImportDecl → CheckM (List WorldItem)
  | 0, _, _, _, imp =>
      CheckM.fail "E2002" imp.span s!"cyclic or overly deep import `{imp.path}`"
  | fuel + 1, g, visiting, outerPrefix, imp =>
      if visiting.contains imp.path then
        CheckM.fail "E2002" imp.span s!"cyclic import detected involving `{imp.path}`"
      else
        match g.findUnit imp.path with
        | none =>
            CheckM.fail "E2001" imp.span s!"unresolved import path `{imp.path}`"
        | some unit =>
            match unit.modules with
            | [] =>
                CheckM.fail "E2001" imp.span s!"imported file `{imp.path}` contains no `module` declaration"
            | [modDecl] => do
                let nestedPrefix :=
                  if outerPrefix == "" then imp.alias else outerPrefix ++ "__" ++ imp.alias
                let nonImpItems := modDecl.items.filter (fun it => !isImportItem it)
                let ownDecls := nonImpItems.filterMap WorldItem.declName? ++ collectVariantNames nonImpItems
                -- Bind parent parameters FIRST so child imports receive substituted type/index/const args
                let parentEnv ← bindModuleParams modDecl.params imp.args imp.span nestedPrefix ownDecls
                let rawChildImps := unit.imports ++
                  modDecl.items.filterMap (fun it => match it with | .importDecl d => some d | _ => none)
                let childImps := rawChildImps.map (substImportDecl parentEnv)
                let childItems ← expandImportListF fuel g (imp.path :: visiting) nestedPrefix childImps
                let childPfx := nestedPrefix ++ "__"
                let childLocalNames :=
                  (childItems.filterMap WorldItem.declName? ++ collectVariantNames childItems).filterMap fun nm =>
                    if nm.startsWith childPfx then some ((nm.drop childPfx.length).toString) else none
                let env : SubstEnv := { parentEnv with localDecls := ownDecls ++ childLocalNames }
                let instItems := nonImpItems.map (substWorldItem env)
                .ok (childItems ++ instItems)
            | _ :: _ :: _ =>
                CheckM.fail "E2003" imp.span s!"imported file `{imp.path}` defines multiple modules; expected exactly one"

def expandImportListF : Nat → ModuleGraph → List String → String → List ImportDecl → CheckM (List WorldItem)
  | _, _, _, _, [] => .ok []
  | fuel, g, visiting, outerPrefix, imp :: rest => do
      let xs ← expandImportF fuel g visiting outerPrefix imp
      let ys ← expandImportListF fuel g visiting outerPrefix rest
      .ok (xs ++ ys)
end

/-- Monomorphize a complete `ModuleGraph` into a single closed, import-free `DeclProg`. -/
def monomorphizeWorld (g : ModuleGraph) : CheckM DeclProg :=
  match g.findUnit g.entryPath with
  | none =>
      CheckM.fail "E2001" Span.empty s!"entry source unit `{g.entryPath}` not found in module graph"
  | some entryUnit =>
      match entryUnit.world with
      | none =>
          CheckM.fail "E2001" Span.empty s!"entry source unit `{g.entryPath}` defines no `world`"
      | some w => do
          let worldImps := w.items.filterMap (fun it => match it with | .importDecl d => some d | _ => none)
          let allEntryImps := entryUnit.imports ++ worldImps
          let fuel := g.units.length + 1
          let importedItems ← expandImportListF fuel g [g.entryPath] "" allEntryImps
          let ownItems := w.items.filter (fun it => !isImportItem it)
          .ok { w with items := importedItems ++ ownItems }

/-! ## 3. Non-Vacuous Correctness & Acyclicity Theorems -/

private theorem substImportDecl_path (env : SubstEnv) (imp : ImportDecl) :
    (substImportDecl env imp).path = imp.path := rfl

private theorem substWorldItem_not_import (env : SubstEnv) (it : WorldItem) (h : isImportItem it = false) :
    isImportItem (substWorldItem env it) = false := by
  cases it with
  | importDecl _ => simp [isImportItem] at h
  | _ => rfl

mutual
private theorem expandImportF_no_imports : ∀ (fuel : Nat) (g : ModuleGraph)
    (visiting : List String) (pfx : String) (imp : ImportDecl) (its : List WorldItem),
    expandImportF fuel g visiting pfx imp = .ok its →
    ∀ it ∈ its, isImportItem it = false
  | 0, _, _, _, _, _, h => by simp [expandImportF, CheckM.fail] at h
  | fuel + 1, g, visiting, pfx, imp, its, h => by
      rw [expandImportF] at h
      split at h
      · simp [CheckM.fail] at h
      · cases hfind : g.findUnit imp.path with
        | none => rw [hfind] at h; simp [CheckM.fail] at h
        | some unit =>
            rw [hfind] at h; dsimp only at h
            cases hmods : unit.modules with
            | nil => rw [hmods] at h; simp [CheckM.fail] at h
            | cons modDecl restMods =>
                cases restMods with
                | cons _ _ => rw [hmods] at h; simp [CheckM.fail] at h
                | nil =>
                    rw [hmods] at h; dsimp only at h
                    simp only [Bind.bind, Except.bind] at h
                    split at h
                    · simp at h
                    · rename_i parentEnv hbind
                      cases hch : expandImportListF fuel g (imp.path :: visiting)
                          (if pfx == "" then imp.alias else pfx ++ "__" ++ imp.alias)
                          ((unit.imports ++ modDecl.items.filterMap (fun it => match it with | .importDecl d => some d | _ => none)).map
                            (substImportDecl parentEnv)) with
                      | error e => rw [hch] at h; simp at h
                      | ok childItems =>
                          rw [hch] at h; dsimp only at h
                          injection h with hEq; subst hEq
                          intro it hmem
                          rcases List.mem_append.mp hmem with hm1 | hm2
                          · exact expandImportListF_no_imports fuel g _ _ _ childItems hch it hm1
                          · rcases List.mem_map.mp hm2 with ⟨orig, horig, rfl⟩
                            have hfilt := (List.mem_filter.mp horig).2
                            simp only [Bool.not_eq_true'] at hfilt
                            exact substWorldItem_not_import _ orig hfilt

private theorem expandImportListF_no_imports : ∀ (fuel : Nat) (g : ModuleGraph)
    (visiting : List String) (pfx : String) (imps : List ImportDecl) (its : List WorldItem),
    expandImportListF fuel g visiting pfx imps = .ok its →
    ∀ it ∈ its, isImportItem it = false
  | _, _, _, _, [], its, h => by
      simp only [expandImportListF] at h; injection h with hEq; subst hEq
      intro _ hmem; cases hmem
  | fuel, g, visiting, pfx, imp :: rest, its, h => by
      simp only [expandImportListF, Bind.bind, Except.bind] at h
      cases hx : expandImportF fuel g visiting pfx imp with
      | error e => rw [hx] at h; simp at h
      | ok xs =>
          rw [hx] at h
          cases hy : expandImportListF fuel g visiting pfx rest with
          | error e => rw [hy] at h; simp at h
          | ok ys =>
              rw [hy] at h
              injection h with hEq; subst hEq
              intro it hmem
              rcases List.mem_append.mp hmem with hm1 | hm2
              · exact expandImportF_no_imports fuel g visiting pfx imp xs hx it hm1
              · exact expandImportListF_no_imports fuel g visiting pfx rest ys hy it hm2
end

/-- **Complete Monomorphization Theorem:**
    Every `DeclProg` produced by `monomorphizeWorld` is completely closed — zero
    `.importDecl` items remain anywhere in `prog.items`. -/
theorem monomorphizeWorld_no_remaining_imports (g : ModuleGraph) (prog : DeclProg)
    (h : monomorphizeWorld g = .ok prog) :
    ∀ it ∈ prog.items, isImportItem it = false := by
  unfold monomorphizeWorld at h
  cases hfind : g.findUnit g.entryPath with
  | none => rw [hfind] at h; simp [CheckM.fail] at h
  | some entryUnit =>
      rw [hfind] at h; dsimp only at h
      cases hw : entryUnit.world with
      | none => rw [hw] at h; simp [CheckM.fail] at h
      | some w =>
          rw [hw] at h; dsimp only at h
          simp only [Bind.bind, Except.bind] at h
          cases himp : expandImportListF (g.units.length + 1) g [g.entryPath] ""
              (entryUnit.imports ++ w.items.filterMap (fun it => match it with | .importDecl d => some d | _ => none)) with
          | error e => rw [himp] at h; simp at h
          | ok importedItems =>
              rw [himp] at h; dsimp only at h
              injection h with hEq; subst hEq
              intro it hmem
              rcases List.mem_append.mp hmem with hm1 | hm2
              · exact expandImportListF_no_imports _ g [g.entryPath] "" _ importedItems himp it hm1
              · have hf := (List.mem_filter.mp hm2).2
                simp only [Bool.not_eq_true'] at hf
                exact hf

/-- Direct module import edge `u -> v` inside a `ModuleGraph`: unit `u` exists in `g`
    and either `u = g.entryPath` imports `v` (top-level or inside `world`), or `u` defines
    a single `module` that imports `v` (top-level or inside that module). -/
def ActiveImportEdge (g : ModuleGraph) (u v : String) : Prop :=
  ∃ unit, g.findUnit u = some unit ∧
    ((u = g.entryPath ∧
      ∃ w, unit.world = some w ∧
        ∃ imp ∈ unit.imports ++ w.items.filterMap (fun it => match it with | .importDecl d => some d | _ => none),
          imp.path = v) ∨
     (∃ modDecl, unit.modules = [modDecl] ∧
        ∃ imp ∈ unit.imports ++ modDecl.items.filterMap (fun it => match it with | .importDecl d => some d | _ => none),
          imp.path = v))

/-- Non-empty directed import path `u ->+ v` in `g`. -/
inductive ImportPath (g : ModuleGraph) : String → String → Prop where
  | single {u v} : ActiveImportEdge g u v → ImportPath g u v
  | step {u v w} : ActiveImportEdge g u v → ImportPath g v w → ImportPath g u w

/-- Reflexive-transitive import reachability `u ->* v` in `g`. -/
def ImportReachable (g : ModuleGraph) (u v : String) : Prop :=
  u = v ∨ ImportPath g u v

/-- A directed path strictly within module-import edges (targets of `expandImportF`). -/
def ModImportEdge (g : ModuleGraph) (u v : String) : Prop :=
  ∃ unit modDecl, g.findUnit u = some unit ∧ unit.modules = [modDecl] ∧
    ∃ imp ∈ unit.imports ++ modDecl.items.filterMap (fun it => match it with | .importDecl d => some d | _ => none),
      imp.path = v

inductive ModImportPath (g : ModuleGraph) : String → String → Prop where
  | single {u v} : ModImportEdge g u v → ModImportPath g u v
  | step {u v w} : ModImportEdge g u v → ModImportPath g v w → ModImportPath g u w

/- Strict depth bound: if `expandImportF fuel g visiting pfx imp = .ok _`, then
   no module path starting at `imp.path` can reach any node in `visiting` or exceed
   length `fuel` — in particular, no node reachable from `imp.path` lies on a cycle! -/
mutual
private theorem expandImportF_no_path_to_visiting :
    ∀ (fuel : Nat) (g : ModuleGraph) (visiting : List String) (pfx : String)
      (imp : ImportDecl) (its : List WorldItem),
      expandImportF fuel g visiting pfx imp = .ok its →
      imp.path ∉ visiting ∧
      (∀ v, ModImportPath g imp.path v → v ∉ (imp.path :: visiting))
  | 0, _, _, _, _, _, h => by simp [expandImportF, CheckM.fail] at h
  | fuel + 1, g, visiting, pfx, imp, its, h => by
      rw [expandImportF] at h
      cases hmem : visiting.contains imp.path with
      | true => rw [hmem] at h; simp [CheckM.fail] at h
      | false =>
          rw [hmem] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
          have hnotIn : imp.path ∉ visiting := by
            intro hm; have := List.contains_iff_mem.mpr hm; rw [this] at hmem; cases hmem
          cases hfind : g.findUnit imp.path with
          | none => rw [hfind] at h; simp [CheckM.fail] at h
          | some unit =>
              rw [hfind] at h; dsimp only at h
              cases hmods : unit.modules with
              | nil => rw [hmods] at h; simp [CheckM.fail] at h
              | cons modDecl restMods =>
                  cases restMods with
                  | cons _ _ => rw [hmods] at h; simp [CheckM.fail] at h
                  | nil =>
                      rw [hmods] at h; dsimp only at h
                      simp only [Bind.bind, Except.bind] at h
                      split at h
                      · simp at h
                      · rename_i parentEnv hbind
                        cases hch : expandImportListF fuel g (imp.path :: visiting)
                            (if pfx == "" then imp.alias else pfx ++ "__" ++ imp.alias)
                            ((unit.imports ++ modDecl.items.filterMap (fun it => match it with | .importDecl d => some d | _ => none)).map
                              (substImportDecl parentEnv)) with
                        | error e => rw [hch] at h; simp at h
                        | ok childItems =>
                            refine ⟨hnotIn, ?_⟩
                            intro v hpath
                            cases hpath with
                            | single hedge =>
                                obtain ⟨u', m', hfu', hmu', imp', himp', rfl⟩ := hedge
                                rw [hfind] at hfu'; injection hfu' with hu; subst hu
                                rw [hmods] at hmu'; injection hmu' with hm; subst hm
                                have hmemSub : substImportDecl parentEnv imp' ∈
                                    (unit.imports ++ modDecl.items.filterMap (fun it => match it with | .importDecl d => some d | _ => none)).map
                                      (substImportDecl parentEnv) := List.mem_map_of_mem himp'
                                have hres := (expandImportListF_no_path_to_visiting fuel g (imp.path :: visiting) _ _ childItems hch (substImportDecl parentEnv imp') hmemSub).1
                                rw [substImportDecl_path] at hres
                                exact hres
                            | step hedge hrest =>
                                obtain ⟨u', m', hfu', hmu', imp', himp', rfl⟩ := hedge
                                rw [hfind] at hfu'; injection hfu' with hu; subst hu
                                rw [hmods] at hmu'; injection hmu' with hm; subst hm
                                have hmemSub : substImportDecl parentEnv imp' ∈
                                    (unit.imports ++ modDecl.items.filterMap (fun it => match it with | .importDecl d => some d | _ => none)).map
                                      (substImportDecl parentEnv) := List.mem_map_of_mem himp'
                                have hsub := (expandImportListF_no_path_to_visiting fuel g (imp.path :: visiting) _ _ childItems hch (substImportDecl parentEnv imp') hmemSub).2 v
                                rw [substImportDecl_path] at hsub
                                intro hv
                                exact hsub hrest (List.mem_cons_of_mem _ hv)

private theorem expandImportListF_no_path_to_visiting :
    ∀ (fuel : Nat) (g : ModuleGraph) (visiting : List String) (pfx : String)
      (imps : List ImportDecl) (its : List WorldItem),
      expandImportListF fuel g visiting pfx imps = .ok its →
      ∀ imp ∈ imps, imp.path ∉ visiting ∧
        (∀ v, ModImportPath g imp.path v → v ∉ (imp.path :: visiting))
  | _, _, _, _, [], _, _ => by intro _ hmem; cases hmem
  | fuel, g, visiting, pfx, imp :: rest, its, h => by
      simp only [expandImportListF, Bind.bind, Except.bind] at h
      cases hx : expandImportF fuel g visiting pfx imp with
      | error e => rw [hx] at h; simp at h
      | ok xs =>
          rw [hx] at h
          cases hy : expandImportListF fuel g visiting pfx rest with
          | error e => rw [hy] at h; simp at h
          | ok ys =>
              have h1 := expandImportF_no_path_to_visiting fuel g visiting pfx imp xs hx
              have h2 := expandImportListF_no_path_to_visiting fuel g visiting pfx rest ys hy
              intro imp' hmem
              rcases List.mem_cons.mp hmem with rfl | hrest
              · exact h1
              · exact h2 imp' hrest
end

/- Stronger cycle-freeness: every module reachable from an accepted `expandImportF` call
   is itself cycle-free under `ModImportPath`. -/
mutual
private theorem expandImportF_subtree_acyclic :
    ∀ (fuel : Nat) (g : ModuleGraph) (visiting : List String) (pfx : String)
      (imp : ImportDecl) (its : List WorldItem),
      expandImportF fuel g visiting pfx imp = .ok its →
      ∀ u, (u = imp.path ∨ ModImportPath g imp.path u) → ¬ ModImportPath g u u
  | 0, _, _, _, _, _, h => by simp [expandImportF, CheckM.fail] at h
  | fuel + 1, g, visiting, pfx, imp, its, h => by
      have hnv := expandImportF_no_path_to_visiting (fuel + 1) g visiting pfx imp its h
      rw [expandImportF] at h
      cases hmem : visiting.contains imp.path with
      | true => rw [hmem] at h; simp [CheckM.fail] at h
      | false =>
          rw [hmem] at h; simp only [Bool.false_eq_true, ↓reduceIte] at h
          cases hfind : g.findUnit imp.path with
          | none => rw [hfind] at h; simp [CheckM.fail] at h
          | some unit =>
              rw [hfind] at h; dsimp only at h
              cases hmods : unit.modules with
              | nil => rw [hmods] at h; simp [CheckM.fail] at h
              | cons modDecl restMods =>
                  cases restMods with
                  | cons _ _ => rw [hmods] at h; simp [CheckM.fail] at h
                  | nil =>
                      rw [hmods] at h; dsimp only at h
                      simp only [Bind.bind, Except.bind] at h
                      split at h
                      · simp at h
                      · rename_i parentEnv hbind
                        cases hch : expandImportListF fuel g (imp.path :: visiting)
                            (if pfx == "" then imp.alias else pfx ++ "__" ++ imp.alias)
                            ((unit.imports ++ modDecl.items.filterMap (fun it => match it with | .importDecl d => some d | _ => none)).map
                              (substImportDecl parentEnv)) with
                        | error e => rw [hch] at h; simp at h
                        | ok childItems =>
                            intro u hu hcyc
                            rcases hu with rfl | hreach
                            · exact hnv.2 imp.path hcyc (List.mem_cons_self)
                            · cases hreach with
                              | single hedge =>
                                  obtain ⟨u', m', hfu', hmu', imp', himp', rfl⟩ := hedge
                                  rw [hfind] at hfu'; injection hfu' with hu'; subst hu'
                                  rw [hmods] at hmu'; injection hmu' with hm'; subst hm'
                                  have hmemSub : substImportDecl parentEnv imp' ∈
                                      (unit.imports ++ modDecl.items.filterMap (fun it => match it with | .importDecl d => some d | _ => none)).map
                                        (substImportDecl parentEnv) := List.mem_map_of_mem himp'
                                  have hsub := expandImportListF_subtree_acyclic fuel g (imp.path :: visiting) _ _ childItems hch (substImportDecl parentEnv imp') hmemSub imp'.path
                                  rw [substImportDecl_path] at hsub
                                  exact hsub (Or.inl rfl) hcyc
                              | step hedge hrest =>
                                  obtain ⟨u', m', hfu', hmu', imp', himp', rfl⟩ := hedge
                                  rw [hfind] at hfu'; injection hfu' with hu'; subst hu'
                                  rw [hmods] at hmu'; injection hmu' with hm'; subst hm'
                                  have hmemSub : substImportDecl parentEnv imp' ∈
                                      (unit.imports ++ modDecl.items.filterMap (fun it => match it with | .importDecl d => some d | _ => none)).map
                                        (substImportDecl parentEnv) := List.mem_map_of_mem himp'
                                  have hsub := expandImportListF_subtree_acyclic fuel g (imp.path :: visiting) _ _ childItems hch (substImportDecl parentEnv imp') hmemSub u
                                  rw [substImportDecl_path] at hsub
                                  exact hsub (Or.inr hrest) hcyc

private theorem expandImportListF_subtree_acyclic :
    ∀ (fuel : Nat) (g : ModuleGraph) (visiting : List String) (pfx : String)
      (imps : List ImportDecl) (its : List WorldItem),
      expandImportListF fuel g visiting pfx imps = .ok its →
      ∀ imp ∈ imps, ∀ u, (u = imp.path ∨ ModImportPath g imp.path u) → ¬ ModImportPath g u u
  | _, _, _, _, [], _, _ => by intro _ hmem; cases hmem
  | fuel, g, visiting, pfx, imp :: rest, its, h => by
      simp only [expandImportListF, Bind.bind, Except.bind] at h
      cases hx : expandImportF fuel g visiting pfx imp with
      | error e => rw [hx] at h; simp at h
      | ok xs =>
          rw [hx] at h
          cases hy : expandImportListF fuel g visiting pfx rest with
          | error e => rw [hy] at h; simp at h
          | ok ys =>
              have h1 := expandImportF_subtree_acyclic fuel g visiting pfx imp xs hx
              have h2 := expandImportListF_subtree_acyclic fuel g visiting pfx rest ys hy
              intro imp' hmem
              rcases List.mem_cons.mp hmem with rfl | hrest
              · exact h1
              · exact h2 imp' hrest
end

/-- **Module Acyclicity Theorem (`monomorphizeWorld_acyclic`):**
    If `monomorphizeWorld g = .ok prog`, then:
    1. No entry import directly or transitively imports `g.entryPath` back, AND
    2. No module reachable from any entry import lies on a directed `ModImportPath` cycle. -/
theorem monomorphizeWorld_acyclic (g : ModuleGraph) (prog : DeclProg)
    (h : monomorphizeWorld g = .ok prog) :
    ∃ entryUnit w, g.findUnit g.entryPath = some entryUnit ∧ entryUnit.world = some w ∧
      ∀ imp ∈ entryUnit.imports ++ w.items.filterMap (fun it => match it with | .importDecl d => some d | _ => none),
        imp.path ≠ g.entryPath ∧
        (∀ v, ModImportPath g imp.path v → v ≠ g.entryPath) ∧
        (∀ u, (u = imp.path ∨ ModImportPath g imp.path u) → ¬ ModImportPath g u u) := by
  unfold monomorphizeWorld at h
  cases hfind : g.findUnit g.entryPath with
  | none => rw [hfind] at h; simp [CheckM.fail] at h
  | some entryUnit =>
      rw [hfind] at h; dsimp only at h
      cases hw : entryUnit.world with
      | none => rw [hw] at h; simp [CheckM.fail] at h
      | some w =>
          rw [hw] at h; dsimp only at h
          simp only [Bind.bind, Except.bind] at h
          cases himp : expandImportListF (g.units.length + 1) g [g.entryPath] ""
              (entryUnit.imports ++ w.items.filterMap (fun it => match it with | .importDecl d => some d | _ => none)) with
          | error e => rw [himp] at h; simp at h
          | ok importedItems =>
              refine ⟨entryUnit, w, rfl, hw, ?_⟩
              intro imp hmem
              have hnv := expandImportListF_no_path_to_visiting _ g [g.entryPath] "" _ importedItems himp imp hmem
              have hacyc := expandImportListF_subtree_acyclic _ g [g.entryPath] "" _ importedItems himp imp hmem
              refine ⟨?_, ?_, hacyc⟩
              · intro heq; exact hnv.1 (by simp [heq])
              · intro v hv heq; exact hnv.2 v hv (by simp [heq])

/-- Any entry unit that directly imports itself fails with diagnostic code `"E2002"`. -/
theorem monomorphizeWorld_self_cycle_err (g : ModuleGraph) (u : SourceUnit) (w : DeclProg)
    (imp : ImportDecl) (rest : List ImportDecl)
    (hfind : g.findUnit g.entryPath = some u)
    (hw : u.world = some w)
    (himps : u.imports = imp :: rest)
    (hself : imp.path = g.entryPath) :
    ∃ d, monomorphizeWorld g = .error d ∧ d.code = "E2002" := by
  unfold monomorphizeWorld
  simp only [hfind, hw, himps, List.cons_append, expandImportListF, expandImportF, hself,
    List.contains_cons, beq_self_eq_true, Bool.true_or, ↓reduceIte,
    CheckM.fail, Bind.bind, Except.bind]
  exact ⟨_, rfl, rfl⟩

/-- An entry world with zero imports is returned completely intact. -/
theorem monomorphizeWorld_no_imports_preserves (g : ModuleGraph) (u : SourceUnit) (w : DeclProg)
    (hfind : g.findUnit g.entryPath = some u)
    (hw : u.world = some w)
    (hnoTop : u.imports = [])
    (hnoWorld : ∀ it ∈ w.items, isImportItem it = false) :
    monomorphizeWorld g = .ok w := by
  have hfmAux : ∀ l : List WorldItem, (∀ it ∈ l, isImportItem it = false) →
      l.filterMap (fun it => match it with | .importDecl d => some d | _ => none) = [] := by
    intro l; induction l with
    | nil => intro _; rfl
    | cons it rest ih =>
        intro hall
        have h0 := hall it List.mem_cons_self
        have hr := ih (fun x hx => hall x (List.mem_cons_of_mem _ hx))
        cases it with
        | importDecl _ => simp [isImportItem] at h0
        | _ => simp [hr]
  have hfltAux : ∀ l : List WorldItem, (∀ it ∈ l, isImportItem it = false) →
      l.filter (fun it => !isImportItem it) = l := by
    intro l; induction l with
    | nil => intro _; rfl
    | cons it rest ih =>
        intro hall
        have h0 := hall it List.mem_cons_self
        have hr := ih (fun x hx => hall x (List.mem_cons_of_mem _ hx))
        simp [h0, hr]
  have hfm := hfmAux w.items hnoWorld
  have hflt := hfltAux w.items hnoWorld
  unfold monomorphizeWorld
  simp only [hfind, hw, hnoTop, hfm, hflt, List.nil_append, expandImportListF, Bind.bind, Except.bind]

/-- **Termination & Determinism Theorem (`monomorphizeWorld_terminates_and_deterministic`):**
    Because `monomorphizeWorld` is a structurally terminating total function over fuel `g.units.length + 1`,
    every `ModuleGraph` yields a unique deterministic result (either `.ok prog` with zero remaining imports
    and an acyclic import DAG, or `.error diag`). -/
theorem monomorphizeWorld_terminates_and_deterministic (g : ModuleGraph) :
    ∃ r : CheckM DeclProg,
      monomorphizeWorld g = r ∧
      (∀ r', monomorphizeWorld g = r' → r' = r) ∧
      (∀ prog, r = .ok prog →
        (∀ it ∈ prog.items, isImportItem it = false) ∧
        (∃ entryUnit w, g.findUnit g.entryPath = some entryUnit ∧ entryUnit.world = some w ∧
          ∀ imp ∈ entryUnit.imports ++ w.items.filterMap (fun it => match it with | .importDecl d => some d | _ => none),
            imp.path ≠ g.entryPath ∧
            (∀ v, ModImportPath g imp.path v → v ≠ g.entryPath) ∧
            (∀ u, (u = imp.path ∨ ModImportPath g imp.path u) → ¬ ModImportPath g u u))) := by
  refine ⟨monomorphizeWorld g, rfl, ?_, ?_⟩
  · intro r' h'; exact h'.symm
  · intro prog hok
    exact ⟨monomorphizeWorld_no_remaining_imports g prog hok, monomorphizeWorld_acyclic g prog hok⟩

end WrelaLang
