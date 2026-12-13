/-
  WrelaSpec.Rvsdg — Phase 4 Regionalized Value State Dependence Graph (RVSDG)
  for pure hot-kernel subgraphs and structured control flow.

  Provides:
  - `RvsdgExpr` / `RvsdgRegion` / `RvsdgFn` / `RvsdgProg` representing
    value-dependence DAGs and structured regions (`noop`, `seq`, `assign`,
    `store`, `gamma` conditional, `theta` loop, `switch`, `call`,
    `catchBreak`, `ret`, `brk`).
  - Bidirectional lowering (`lowerExpr`/`liftExpr`, `lowerStmt`/`liftRegion`,
    `lowerFn`/`liftFn`, `lowerProg`/`liftProg`) with exact round-trip proofs.
  - RVSDG operational semantics (`evalRvsdgExpr`, `evalRvsdgRegion`,
    `evalRvsdgStep`) and exact lowering equivalence against `CoreAST`.
  - Pure hot-kernel slice-map & slice-reduce descriptors (`SliceMapKernel`,
    `SliceReduceKernel`) with bounded-loop lowering and functional equivalence.
  - Refinement relations (`ExprRefines`, `RegionRefines`, `ProgRefines`)
    modulo `CovMask` and fuel, with full congruence theorems across
    expression paths (`ExprPath`), region paths (`RegionPath`), and
    arbitrary inter-function calls (`progRefines_of_fnsBodyRefines`).
  - Variable/segment read/write footprint analysis (`rvsdgExprReadsVars`,
    `rvsdgExprReadsSegs`, `regionReadsVars`, `regionWritesVars`,
    `regionReadsSegs`, `regionWritesSegs`, `regionsIndependent`) and frame
    lemmas for Tier 2 structural commutations.
-/
import WrelaSpec.Eval
import WrelaSpec.Theorems

namespace WrelaSpec

/-! ## 1. RVSDG IR Definitions -/

mutual
/-- Pure value-dependence expression node in RVSDG form. -/
inductive RvsdgExpr where
  | lit (ty : Ty) (v : BitVec 128)
  | var (name : String)
  | binop (ty : Ty) (op : BinOp) (a b : RvsdgExpr)
  | unop (ty : Ty) (op : UnOp) (a : RvsdgExpr)
  | loadE (seg : Segment) (idx : RvsdgExpr) (ty : Ty)
  | sizeOfE (ty : Ty)
  | alignOfE (ty : Ty)
  | offsetOfE (fields : TyList) (idx : Nat)
  | laneE (op : LaneOp) (a b : RvsdgExpr)
  | castE (ty : Ty) (a : RvsdgExpr)
  | enumMk (ty : Ty) (tag : Nat) (payload : RvsdgExpr)
  | structMk (ty : Ty) (fields : RvsdgExprList)
  deriving DecidableEq, Repr, Inhabited

inductive RvsdgExprList where
  | nil
  | cons (hd : RvsdgExpr) (tl : RvsdgExprList)
  deriving DecidableEq, Repr, Inhabited
end

mutual
/-- Structured RVSDG region node with explicit state-edge sequencing. -/
inductive RvsdgRegion where
  | noop
  | seq (r1 r2 : RvsdgRegion)
  | assign (name : String) (e : RvsdgExpr)
  | store (slice : SliceRef) (idx : RvsdgExpr) (ty : Ty) (e : RvsdgExpr)
  | call (fn : String) (args : RvsdgExprList) (result : String)
  | assignComptime (name : String) (fn : String) (args : RvsdgExprList)
  | comptimeFor (var : String) (lo hi : Nat) (body : RvsdgRegion)
  | bakeLut (off : Nat) (vals : RvsdgExprList)
  | gamma (cond : RvsdgExpr) (thenR elseR : RvsdgRegion)
  | theta (cond : RvsdgExpr) (body : RvsdgRegion)
  | switch (scrut : RvsdgExpr) (arms : RvsdgArmList) (defaultR : RvsdgRegion)
  | catchBreak (body onBreak : RvsdgRegion)
  | brk
  | ret (e : RvsdgExpr)
  deriving DecidableEq, Repr, Inhabited

inductive RvsdgArmList where
  | nil
  | cons (tag : Nat) (body : RvsdgRegion) (rest : RvsdgArmList)
  deriving DecidableEq, Repr, Inhabited
end

structure RvsdgFn where
  name : String
  kind : FnKind
  isComptime : Bool := false
  params : List (String × Ty)
  locals : List (String × Ty)
  slices : List SliceRef
  body : RvsdgRegion
  retTy : Ty
  deriving DecidableEq, Inhabited

structure RvsdgProg where
  fns : List RvsdgFn
  tableBytes : ByteArray
  deriving Inhabited

/-! ## 2. Bidirectional Lowering (`CoreAST ↔ RVSDG`) -/

mutual
def lowerExpr : CoreExpr → RvsdgExpr
  | .lit ty v => .lit ty v
  | .var nm => .var nm
  | .binop ty op a b => .binop ty op (lowerExpr a) (lowerExpr b)
  | .unop ty op a => .unop ty op (lowerExpr a)
  | .loadE seg idx ty => .loadE seg (lowerExpr idx) ty
  | .sizeOfE ty => .sizeOfE ty
  | .alignOfE ty => .alignOfE ty
  | .offsetOfE fs idx => .offsetOfE fs idx
  | .laneE op a b => .laneE op (lowerExpr a) (lowerExpr b)
  | .castE ty a => .castE ty (lowerExpr a)
  | .enumMk ty tag p => .enumMk ty tag (lowerExpr p)
  | .structMk ty fs => .structMk ty (lowerExprList fs)

def lowerExprList : ExprList → RvsdgExprList
  | .nil => .nil
  | .cons hd tl => .cons (lowerExpr hd) (lowerExprList tl)
end

mutual
def liftExpr : RvsdgExpr → CoreExpr
  | .lit ty v => .lit ty v
  | .var nm => .var nm
  | .binop ty op a b => .binop ty op (liftExpr a) (liftExpr b)
  | .unop ty op a => .unop ty op (liftExpr a)
  | .loadE seg idx ty => .loadE seg (liftExpr idx) ty
  | .sizeOfE ty => .sizeOfE ty
  | .alignOfE ty => .alignOfE ty
  | .offsetOfE fs idx => .offsetOfE fs idx
  | .laneE op a b => .laneE op (liftExpr a) (liftExpr b)
  | .castE ty a => .castE ty (liftExpr a)
  | .enumMk ty tag p => .enumMk ty tag (liftExpr p)
  | .structMk ty fs => .structMk ty (liftExprList fs)

def liftExprList : RvsdgExprList → ExprList
  | .nil => .nil
  | .cons hd tl => .cons (liftExpr hd) (liftExprList tl)
end

mutual
def lowerStmt : CoreStmt → RvsdgRegion
  | .skip => .noop
  | .seq a b => .seq (lowerStmt a) (lowerStmt b)
  | .assign nm e => .assign nm (lowerExpr e)
  | .store sl idx ty e => .store sl (lowerExpr idx) ty (lowerExpr e)
  | .callStmt fn args res => .call fn (lowerExprList args) res
  | .assignComptime nm fn args => .assignComptime nm fn (lowerExprList args)
  | .comptimeFor v lo hi b => .comptimeFor v lo hi (lowerStmt b)
  | .bakeLut off vs => .bakeLut off (lowerExprList vs)
  | .ifStmt c t e => .gamma (lowerExpr c) (lowerStmt t) (lowerStmt e)
  | .whileStmt c b => .theta (lowerExpr c) (lowerStmt b)
  | .matchStmt sc arms d => .switch (lowerExpr sc) (lowerArmList arms) (lowerStmt d)
  | .catchBreak b ob => .catchBreak (lowerStmt b) (lowerStmt ob)
  | .breakStmt => .brk
  | .returnStmt e => .ret (lowerExpr e)

def lowerArmList : ArmList → RvsdgArmList
  | .nil => .nil
  | .cons tag b rest => .cons tag (lowerStmt b) (lowerArmList rest)
end

mutual
def liftRegion : RvsdgRegion → CoreStmt
  | .noop => .skip
  | .seq r1 r2 => .seq (liftRegion r1) (liftRegion r2)
  | .assign nm e => .assign nm (liftExpr e)
  | .store sl idx ty e => .store sl (liftExpr idx) ty (liftExpr e)
  | .call fn args res => .callStmt fn (liftExprList args) res
  | .assignComptime nm fn args => .assignComptime nm fn (liftExprList args)
  | .comptimeFor v lo hi b => .comptimeFor v lo hi (liftRegion b)
  | .bakeLut off vs => .bakeLut off (liftExprList vs)
  | .gamma c t e => .ifStmt (liftExpr c) (liftRegion t) (liftRegion e)
  | .theta c b => .whileStmt (liftExpr c) (liftRegion b)
  | .switch sc arms d => .matchStmt (liftExpr sc) (liftArmList arms) (liftRegion d)
  | .catchBreak b ob => .catchBreak (liftRegion b) (liftRegion ob)
  | .brk => .breakStmt
  | .ret e => .returnStmt (liftExpr e)

def liftArmList : RvsdgArmList → ArmList
  | .nil => .nil
  | .cons tag b rest => .cons tag (liftRegion b) (liftArmList rest)
end

def lowerFn (f : CoreFn) : RvsdgFn :=
  { name := f.name, kind := f.kind, isComptime := f.isComptime,
    params := f.params, locals := f.locals, slices := f.slices,
    body := lowerStmt f.body, retTy := f.retTy }

def liftFn (f : RvsdgFn) : CoreFn :=
  { name := f.name, kind := f.kind, isComptime := f.isComptime,
    params := f.params, locals := f.locals, slices := f.slices,
    body := liftRegion f.body, retTy := f.retTy }

def lowerProg (p : CoreProg) : RvsdgProg :=
  { fns := p.fns.map lowerFn, tableBytes := p.tableBytes }

def liftProg (p : RvsdgProg) : CoreProg :=
  { fns := p.fns.map liftFn, tableBytes := p.tableBytes }

/-! ## 3. Exact Structural Round-Trip Theorems -/

mutual
theorem liftExpr_lowerExpr : ∀ e : CoreExpr, liftExpr (lowerExpr e) = e
  | .lit _ _ => rfl
  | .var _ => rfl
  | .binop _ _ a b => by simp [lowerExpr, liftExpr, liftExpr_lowerExpr a, liftExpr_lowerExpr b]
  | .unop _ _ a => by simp [lowerExpr, liftExpr, liftExpr_lowerExpr a]
  | .loadE _ idx _ => by simp [lowerExpr, liftExpr, liftExpr_lowerExpr idx]
  | .sizeOfE _ => rfl
  | .alignOfE _ => rfl
  | .offsetOfE _ _ => rfl
  | .laneE _ a b => by simp [lowerExpr, liftExpr, liftExpr_lowerExpr a, liftExpr_lowerExpr b]
  | .castE _ a => by simp [lowerExpr, liftExpr, liftExpr_lowerExpr a]
  | .enumMk _ _ p => by simp [lowerExpr, liftExpr, liftExpr_lowerExpr p]
  | .structMk _ fs => by simp [lowerExpr, liftExpr, liftExprList_lowerExprList fs]

theorem liftExprList_lowerExprList : ∀ es : ExprList, liftExprList (lowerExprList es) = es
  | .nil => rfl
  | .cons hd tl => by simp [lowerExprList, liftExprList, liftExpr_lowerExpr hd, liftExprList_lowerExprList tl]
end

mutual
theorem lowerExpr_liftExpr : ∀ e : RvsdgExpr, lowerExpr (liftExpr e) = e
  | .lit _ _ => rfl
  | .var _ => rfl
  | .binop _ _ a b => by simp [lowerExpr, liftExpr, lowerExpr_liftExpr a, lowerExpr_liftExpr b]
  | .unop _ _ a => by simp [lowerExpr, liftExpr, lowerExpr_liftExpr a]
  | .loadE _ idx _ => by simp [lowerExpr, liftExpr, lowerExpr_liftExpr idx]
  | .sizeOfE _ => rfl
  | .alignOfE _ => rfl
  | .offsetOfE _ _ => rfl
  | .laneE _ a b => by simp [lowerExpr, liftExpr, lowerExpr_liftExpr a, lowerExpr_liftExpr b]
  | .castE _ a => by simp [lowerExpr, liftExpr, lowerExpr_liftExpr a]
  | .enumMk _ _ p => by simp [lowerExpr, liftExpr, lowerExpr_liftExpr p]
  | .structMk _ fs => by simp [lowerExpr, liftExpr, lowerExprList_liftExprList fs]

theorem lowerExprList_liftExprList : ∀ es : RvsdgExprList, lowerExprList (liftExprList es) = es
  | .nil => rfl
  | .cons hd tl => by simp [lowerExprList, liftExprList, lowerExpr_liftExpr hd, lowerExprList_liftExprList tl]
end

mutual
theorem liftRegion_lowerStmt : ∀ s : CoreStmt, liftRegion (lowerStmt s) = s
  | .skip => rfl
  | .seq a b => by simp [lowerStmt, liftRegion, liftRegion_lowerStmt a, liftRegion_lowerStmt b]
  | .assign _ e => by simp [lowerStmt, liftRegion, liftExpr_lowerExpr e]
  | .store _ idx _ e => by simp [lowerStmt, liftRegion, liftExpr_lowerExpr idx, liftExpr_lowerExpr e]
  | .callStmt _ args _ => by simp [lowerStmt, liftRegion, liftExprList_lowerExprList args]
  | .assignComptime _ _ args => by simp [lowerStmt, liftRegion, liftExprList_lowerExprList args]
  | .comptimeFor _ _ _ b => by simp [lowerStmt, liftRegion, liftRegion_lowerStmt b]
  | .bakeLut _ vs => by simp [lowerStmt, liftRegion, liftExprList_lowerExprList vs]
  | .ifStmt c t e => by simp [lowerStmt, liftRegion, liftExpr_lowerExpr c, liftRegion_lowerStmt t, liftRegion_lowerStmt e]
  | .whileStmt c b => by simp [lowerStmt, liftRegion, liftExpr_lowerExpr c, liftRegion_lowerStmt b]
  | .matchStmt sc arms d => by simp [lowerStmt, liftRegion, liftExpr_lowerExpr sc, liftArmList_lowerArmList arms, liftRegion_lowerStmt d]
  | .catchBreak b ob => by simp [lowerStmt, liftRegion, liftRegion_lowerStmt b, liftRegion_lowerStmt ob]
  | .breakStmt => rfl
  | .returnStmt e => by simp [lowerStmt, liftRegion, liftExpr_lowerExpr e]

theorem liftArmList_lowerArmList : ∀ arms : ArmList, liftArmList (lowerArmList arms) = arms
  | .nil => rfl
  | .cons _ b rest => by simp [lowerArmList, liftArmList, liftRegion_lowerStmt b, liftArmList_lowerArmList rest]
end

mutual
theorem lowerStmt_liftRegion : ∀ r : RvsdgRegion, lowerStmt (liftRegion r) = r
  | .noop => rfl
  | .seq r1 r2 => by simp [lowerStmt, liftRegion, lowerStmt_liftRegion r1, lowerStmt_liftRegion r2]
  | .assign _ e => by simp [lowerStmt, liftRegion, lowerExpr_liftExpr e]
  | .store _ idx _ e => by simp [lowerStmt, liftRegion, lowerExpr_liftExpr idx, lowerExpr_liftExpr e]
  | .call _ args _ => by simp [lowerStmt, liftRegion, lowerExprList_liftExprList args]
  | .assignComptime _ _ args => by simp [lowerStmt, liftRegion, lowerExprList_liftExprList args]
  | .comptimeFor _ _ _ b => by simp [lowerStmt, liftRegion, lowerStmt_liftRegion b]
  | .bakeLut _ vs => by simp [lowerStmt, liftRegion, lowerExprList_liftExprList vs]
  | .gamma c t e => by simp [lowerStmt, liftRegion, lowerExpr_liftExpr c, lowerStmt_liftRegion t, lowerStmt_liftRegion e]
  | .theta c b => by simp [lowerStmt, liftRegion, lowerExpr_liftExpr c, lowerStmt_liftRegion b]
  | .switch sc arms d => by simp [lowerStmt, liftRegion, lowerExpr_liftExpr sc, lowerArmList_liftArmList arms, lowerStmt_liftRegion d]
  | .catchBreak b ob => by simp [lowerStmt, liftRegion, lowerStmt_liftRegion b, lowerStmt_liftRegion ob]
  | .brk => rfl
  | .ret e => by simp [lowerStmt, liftRegion, lowerExpr_liftExpr e]

theorem lowerArmList_liftArmList : ∀ arms : RvsdgArmList, lowerArmList (liftArmList arms) = arms
  | .nil => rfl
  | .cons _ b rest => by simp [lowerArmList, liftArmList, lowerStmt_liftRegion b, lowerArmList_liftArmList rest]
end

theorem liftFn_lowerFn (f : CoreFn) : liftFn (lowerFn f) = f := by
  cases f; simp [lowerFn, liftFn, liftRegion_lowerStmt]

theorem lowerFn_liftFn (f : RvsdgFn) : lowerFn (liftFn f) = f := by
  cases f; simp [lowerFn, liftFn, lowerStmt_liftRegion]

theorem liftProg_lowerProg (p : CoreProg) : liftProg (lowerProg p) = p := by
  cases p
  simp only [lowerProg, liftProg, List.map_map]
  have hid : (liftFn ∘ lowerFn) = id := by funext f; exact liftFn_lowerFn f
  rw [hid, List.map_id]

theorem lowerProg_liftProg (p : RvsdgProg) : lowerProg (liftProg p) = p := by
  cases p
  simp only [lowerProg, liftProg, List.map_map]
  have hid : (lowerFn ∘ liftFn) = id := by funext f; exact lowerFn_liftFn f
  rw [hid, List.map_id]

/-! ## 4. RVSDG Operational Semantics & Exact Lowering Equivalence -/

def evalRvsdgExpr (kind : FnKind) (slices : List SliceRef) (env : Env) (mem : Mem)
    (e : RvsdgExpr) : Option (Val × CovMask) :=
  evalExpr kind slices env mem (liftExpr e)

def evalRvsdgExprList (kind : FnKind) (slices : List SliceRef) (env : Env) (mem : Mem)
    (es : RvsdgExprList) : Option (List Val × CovMask) :=
  evalExprList kind slices env mem (liftExprList es)

def evalRvsdgRegion (prog : RvsdgProg) (fuel : Nat) (kind : FnKind)
    (slices : List SliceRef) (env : Env) (mem : Mem)
    (r : RvsdgRegion) : Option (Env × Mem × CovMask × Flow) :=
  evalStmt (liftProg prog) fuel kind slices env mem (liftRegion r)

def evalRvsdgStep (prog : RvsdgProg) (name : String) (mem : Mem) (fuel : Nat) :
    Option (Mem × CovMask × Val) :=
  evalStep (liftProg prog) name mem fuel

theorem evalRvsdgExpr_lowerExpr (kind : FnKind) (slices : List SliceRef) (env : Env) (mem : Mem)
    (e : CoreExpr) :
    evalRvsdgExpr kind slices env mem (lowerExpr e) = evalExpr kind slices env mem e := by
  unfold evalRvsdgExpr
  rw [liftExpr_lowerExpr]

theorem evalRvsdgRegion_lowerStmt (prog : CoreProg) (fuel : Nat) (kind : FnKind)
    (slices : List SliceRef) (env : Env) (mem : Mem) (s : CoreStmt) :
    evalRvsdgRegion (lowerProg prog) fuel kind slices env mem (lowerStmt s) =
      evalStmt prog fuel kind slices env mem s := by
  unfold evalRvsdgRegion
  rw [liftProg_lowerProg, liftRegion_lowerStmt]

theorem evalRvsdgStep_lowerProg (prog : CoreProg) (name : String) (mem : Mem) (fuel : Nat) :
    evalRvsdgStep (lowerProg prog) name mem fuel = evalStep prog name mem fuel := by
  unfold evalRvsdgStep
  rw [liftProg_lowerProg]

theorem evalStmt_liftRegion (prog : RvsdgProg) (fuel : Nat) (kind : FnKind)
    (slices : List SliceRef) (env : Env) (mem : Mem) (r : RvsdgRegion) :
    evalStmt (liftProg prog) fuel kind slices env mem (liftRegion r) =
      evalRvsdgRegion prog fuel kind slices env mem r := rfl

/-! ## 5. Fuel Monotonicity for `evalStmt` / `evalWhile` -/

theorem rvsdg_evalStmt_fuel_mono (prog : CoreProg) :
    ∀ fuel1 fuel2 : Nat, fuel1 ≤ fuel2 →
      (∀ kind slices env mem stmt r,
        evalStmt prog fuel1 kind slices env mem stmt = some r →
        evalStmt prog fuel2 kind slices env mem stmt = some r) ∧
      (∀ kind slices cnt env mem cond body r,
        evalWhile prog fuel1 kind slices cnt env mem cond body = some r →
        evalWhile prog fuel2 kind slices cnt env mem cond body = some r) := by
  intro fuel1
  induction fuel1 with
  | zero =>
      intro fuel2 _
      exact ⟨fun _ _ _ _ _ _ h => by simp [evalStmt] at h,
             fun _ _ _ _ _ _ _ _ h => by simp [evalWhile] at h⟩
  | succ f1 ih =>
      intro fuel2 hle
      cases fuel2 with
      | zero => omega
      | succ f2 =>
          have ⟨ihS, ihW⟩ := ih f2 (Nat.le_of_succ_le_succ hle)
          constructor
          · intro kind slices env mem stmt r h
            cases stmt with
            | skip | breakStmt | assign _ _ | store _ _ _ _ | returnStmt _ | bakeLut _ _ =>
                simpa [evalStmt] using h
            | comptimeFor var lo hi body =>
                simp only [evalStmt] at h ⊢
                exact ihW _ _ _ _ _ _ _ _ h
            | seq a b =>
                simp only [evalStmt] at h ⊢
                cases ha : evalStmt prog f1 kind slices env mem a with
                | none => simp [ha] at h
                | some ra =>
                    obtain ⟨e1, m1, c1, fl1⟩ := ra
                    rw [ihS _ _ _ _ _ _ ha]
                    simp only [ha] at h
                    cases fl1 with
                    | normal =>
                        simp only at h ⊢
                        cases hb : evalStmt prog f1 kind slices e1 m1 b with
                        | none => simp [hb] at h
                        | some rb =>
                            rw [ihS _ _ _ _ _ _ hb]
                            simpa [hb] using h
                    | breakF => exact h
                    | returnF v => exact h
            | callStmt fn args res =>
                simp only [evalStmt] at h ⊢
                cases hlu : lookupFn prog fn with
                | none => simp [hlu] at h
                | some callee =>
                    simp only [hlu] at h ⊢
                    cases ha : evalExprList kind slices env mem args with
                    | none => simp [ha] at h
                    | some va =>
                        simp only [ha] at h ⊢
                        cases hb : evalStmt prog f1 callee.kind (callee.slices ++ slices)
                            (envInit callee va.1) mem callee.body with
                        | none => simp [hb] at h
                        | some rb =>
                            rw [ihS _ _ _ _ _ _ hb]
                            simpa [hb] using h
            | assignComptime nm fn args =>
                simp only [evalStmt] at h ⊢
                cases hlu : lookupFn prog fn with
                | none => simp [hlu] at h
                | some callee =>
                    simp only [hlu] at h ⊢
                    by_cases hc : callee.isComptime = true
                    · simp only [hc, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h ⊢
                      cases ha : evalExprList kind slices env mem args with
                      | none => simp [ha] at h
                      | some va =>
                          simp only [ha] at h ⊢
                          cases hb : evalStmt prog f1 callee.kind (callee.slices ++ slices)
                              (envInit callee va.1) mem callee.body with
                          | none => simp [hb] at h
                          | some rb =>
                              rw [ihS _ _ _ _ _ _ hb]
                              simpa [hb] using h
                    · simp [hc] at h
            | ifStmt cond t e =>
                simp only [evalStmt] at h ⊢
                cases hc : evalExpr kind slices env mem cond with
                | none => simp [hc] at h
                | some vc =>
                    simp only [hc] at h ⊢
                    cases hs : scalarOf vc.1 with
                    | none => simp [hs] at h
                    | some bc =>
                        simp only [hs] at h ⊢
                        by_cases hz : bc = 0
                        · simp only [hz, ↓reduceIte] at h ⊢
                          cases he : evalStmt prog f1 kind slices env mem e with
                          | none => simp [he] at h
                          | some re =>
                              rw [ihS _ _ _ _ _ _ he]
                              simpa [he] using h
                        · simp only [hz, ↓reduceIte] at h ⊢
                          cases ht : evalStmt prog f1 kind slices env mem t with
                          | none => simp [ht] at h
                          | some rt =>
                              rw [ihS _ _ _ _ _ _ ht]
                              simpa [ht] using h
            | whileStmt cond body =>
                simp only [evalStmt] at h ⊢
                exact ihW _ _ _ _ _ _ _ _ h
            | matchStmt scrut arms d =>
                simp only [evalStmt] at h ⊢
                cases hsc : evalExpr kind slices env mem scrut with
                | none => simp [hsc] at h
                | some vs =>
                    obtain ⟨vsc, csc⟩ := vs
                    simp only [hsc] at h ⊢
                    cases vsc with
                    | voidVal | structVal _ => simp at h
                    | enumVal tag _ =>
                        simp only at h ⊢
                        cases harm : findArm arms tag with
                        | none =>
                            simp only [harm] at h ⊢
                            cases hd : evalStmt prog f1 kind slices env mem d with
                            | none => simp [hd] at h
                            | some rd => rw [ihS _ _ _ _ _ _ hd]; simpa [hd] using h
                        | some ab =>
                            simp only [harm] at h ⊢
                            cases hab : evalStmt prog f1 kind slices env mem ab with
                            | none => simp [hab] at h
                            | some rab => rw [ihS _ _ _ _ _ _ hab]; simpa [hab] using h
                    | scalar b =>
                        simp only at h ⊢
                        cases harm : findArm arms b.toNat with
                        | none =>
                            simp only [harm] at h ⊢
                            cases hd : evalStmt prog f1 kind slices env mem d with
                            | none => simp [hd] at h
                            | some rd => rw [ihS _ _ _ _ _ _ hd]; simpa [hd] using h
                        | some ab =>
                            simp only [harm] at h ⊢
                            cases hab : evalStmt prog f1 kind slices env mem ab with
                            | none => simp [hab] at h
                            | some rab => rw [ihS _ _ _ _ _ _ hab]; simpa [hab] using h
            | catchBreak body onBreak =>
                simp only [evalStmt] at h ⊢
                cases hb : evalStmt prog f1 kind slices env mem body with
                | none => simp [hb] at h
                | some rb =>
                    obtain ⟨e1, m1, c1, fl1⟩ := rb
                    rw [ihS _ _ _ _ _ _ hb]
                    simp only [hb] at h
                    cases fl1 with
                    | breakF =>
                        simp only at h ⊢
                        cases ho : evalStmt prog f1 kind slices e1 m1 onBreak with
                        | none => simp [ho] at h
                        | some ro =>
                            rw [ihS _ _ _ _ _ _ ho]
                            simpa [ho] using h
                    | normal => exact h
                    | returnF v => exact h
          · intro kind slices cnt env mem cond body r h
            simp only [evalWhile] at h ⊢
            cases hc : evalExpr kind slices env mem cond with
            | none => simp [hc] at h
            | some vc =>
                simp only [hc] at h ⊢
                cases hs : scalarOf vc.1 with
                | none => simp [hs] at h
                | some bc =>
                    simp only [hs] at h ⊢
                    by_cases hz : bc = 0
                    · simpa [hz] using h
                    · simp only [hz, ↓reduceIte] at h ⊢
                      cases hb : evalStmt prog f1 kind slices env mem body with
                      | none => simp [hb] at h
                      | some rb =>
                          obtain ⟨e1, m1, c1, fl1⟩ := rb
                          rw [ihS _ _ _ _ _ _ hb]
                          simp only [hb] at h
                          cases fl1 with
                          | breakF => exact h
                          | returnF v => exact h
                          | normal =>
                              simp only at h ⊢
                              cases hw : evalWhile prog f1 kind slices (cnt + 1) e1 m1 cond body with
                              | none => simp [hw] at h
                              | some rw0 =>
                                  rw [ihW _ _ _ _ _ _ _ _ hw]
                                  simpa [hw] using h

/-! ## 6. Semantic Refinement Relations (Modulo `CovMask` & Fuel) -/

/-- Forward value refinement on RVSDG expressions: every successful
    evaluation of `e1` succeeds in `e2` with the exact same `Val`. -/
def ExprRefines (e1 e2 : RvsdgExpr) : Prop :=
  ∀ kind slices env mem v c1,
    evalRvsdgExpr kind slices env mem e1 = some (v, c1) →
    ∃ c2, evalRvsdgExpr kind slices env mem e2 = some (v, c2)

/-- Forward value-list refinement on RVSDG expression lists. -/
def ExprListRefines (es1 es2 : RvsdgExprList) : Prop :=
  ∀ kind slices env mem vs c1,
    evalRvsdgExprList kind slices env mem es1 = some (vs, c1) →
    ∃ c2, evalRvsdgExprList kind slices env mem es2 = some (vs, c2)

/-- Forward state-and-control refinement on RVSDG regions (modulo `CovMask`
    and fuel): every terminating execution of `r1` terminates in `r2`
    with the exact same `(Env, Mem, Flow)` for some finite fuel. -/
def RegionRefines (r1 r2 : RvsdgRegion) : Prop :=
  ∀ prog fuel kind slices env mem e' m' c1 fl,
    evalRvsdgRegion prog fuel kind slices env mem r1 = some (e', m', c1, fl) →
    ∃ fuel' c2, evalRvsdgRegion prog fuel' kind slices env mem r2 = some (e', m', c2, fl)

/-- Arm-list refinement for `switch` regions. -/
def ArmListRefines : RvsdgArmList → RvsdgArmList → Prop
  | .nil, .nil => True
  | .cons t1 b1 rest1, .cons t2 b2 rest2 =>
      t1 = t2 ∧ RegionRefines b1 b2 ∧ ArmListRefines rest1 rest2
  | _, _ => False

/-- Program-level refinement on `evalStep` (modulo `CovMask` and fuel). -/
def ProgRefines (p1 p2 : CoreProg) : Prop :=
  p1.tableBytes = p2.tableBytes ∧
  ∀ fnName mem fuel mem' c1 v,
    evalStep p1 fnName mem fuel = some (mem', c1, v) →
    ∃ fuel' c2, evalStep p2 fnName mem fuel' = some (mem', c2, v)

theorem exprRefines_refl (e : RvsdgExpr) : ExprRefines e e :=
  fun _ _ _ _ _ c1 h => ⟨c1, h⟩

theorem exprRefines_trans {e1 e2 e3 : RvsdgExpr}
    (h12 : ExprRefines e1 e2) (h23 : ExprRefines e2 e3) : ExprRefines e1 e3 :=
  fun k sl env mem v c1 h =>
    let ⟨c2, h2⟩ := h12 k sl env mem v c1 h
    h23 k sl env mem v c2 h2

theorem exprListRefines_refl (es : RvsdgExprList) : ExprListRefines es es :=
  fun _ _ _ _ _ c1 h => ⟨c1, h⟩

theorem regionRefines_refl (r : RvsdgRegion) : RegionRefines r r :=
  fun _ f _ _ _ _ _ _ c1 _ h => ⟨f, c1, h⟩

theorem regionRefines_trans {r1 r2 r3 : RvsdgRegion}
    (h12 : RegionRefines r1 r2) (h23 : RegionRefines r2 r3) : RegionRefines r1 r3 :=
  fun p f k sl env mem e' m' c1 fl h =>
    let ⟨f2, c2, h2⟩ := h12 p f k sl env mem e' m' c1 fl h
    h23 p f2 k sl env mem e' m' c2 fl h2

theorem armListRefines_refl : ∀ arms : RvsdgArmList, ArmListRefines arms arms
  | .nil => trivial
  | .cons _ b rest => ⟨rfl, regionRefines_refl b, armListRefines_refl rest⟩

theorem progRefines_refl (p : CoreProg) : ProgRefines p p :=
  ⟨rfl, fun _ _ f _ c1 _ h => ⟨f, c1, h⟩⟩

theorem progRefines_trans {p1 p2 p3 : CoreProg}
    (h12 : ProgRefines p1 p2) (h23 : ProgRefines p2 p3) : ProgRefines p1 p3 :=
  ⟨h12.1.trans h23.1, fun fn mem f m' c1 v h =>
    let ⟨f2, c2, h2⟩ := h12.2 fn mem f m' c1 v h
    h23.2 fn mem f2 m' c2 v h2⟩

/-! ## 7. Structural Congruence Lemmas for Expressions, Regions, and Calls -/

theorem exprRefines_binop {ty op a1 a2 b1 b2}
    (ha : ExprRefines a1 a2) (hb : ExprRefines b1 b2) :
    ExprRefines (.binop ty op a1 b1) (.binop ty op a2 b2) := by
  intro k sl env mem v c1 h
  simp only [evalRvsdgExpr, liftExpr, evalExpr] at h ⊢
  cases ha1 : evalExpr k sl env mem (liftExpr a1) with
  | none => simp [ha1] at h
  | some p1 =>
      obtain ⟨va, ca⟩ := p1
      cases hb1 : evalExpr k sl env mem (liftExpr b1) with
      | none => simp [ha1, hb1] at h
      | some p2 =>
          obtain ⟨vb, cb⟩ := p2
          simp only [ha1, hb1] at h
          have ⟨ca', ha2⟩ := ha k sl env mem va ca ha1
          have ⟨cb', hb2⟩ := hb k sl env mem vb cb hb1
          simp only [evalRvsdgExpr] at ha2 hb2
          rw [ha2, hb2]
          cases hsa : scalarOf va with
          | none => simp [hsa] at h
          | some ba =>
              cases hsb : scalarOf vb with
              | none => simp [hsa, hsb] at h
              | some bb =>
                  simp only [hsa, hsb] at h ⊢
                  injection h with hp
                  have hv : v = .scalar (evalBinop ty op ba bb).1 := (congrArg Prod.fst hp).symm
                  exact ⟨ca' ||| cb' ||| (evalBinop ty op ba bb).2, by simp [hv]⟩

theorem exprRefines_unop {ty op a1 a2} (ha : ExprRefines a1 a2) :
    ExprRefines (.unop ty op a1) (.unop ty op a2) := by
  intro k sl env mem v c1 h
  simp only [evalRvsdgExpr, liftExpr, evalExpr] at h ⊢
  cases ha1 : evalExpr k sl env mem (liftExpr a1) with
  | none => simp [ha1] at h
  | some p1 =>
      obtain ⟨va, ca⟩ := p1
      simp only [ha1] at h
      have ⟨ca', ha2⟩ := ha k sl env mem va ca ha1
      simp only [evalRvsdgExpr] at ha2
      rw [ha2]
      cases hsa : scalarOf va with
      | none => simp [hsa] at h
      | some ba =>
          simp only [hsa, Option.map_some] at h ⊢
          injection h with hp
          have hv : v = .scalar (evalUnop ty op ba).1 := (congrArg Prod.fst hp).symm
          exact ⟨ca' ||| (evalUnop ty op ba).2, by simp [hv]⟩

theorem exprRefines_loadE {seg idx1 idx2 ty} (hi : ExprRefines idx1 idx2) :
    ExprRefines (.loadE seg idx1 ty) (.loadE seg idx2 ty) := by
  intro k sl env mem v c1 h
  simp only [evalRvsdgExpr, liftExpr, evalExpr] at h ⊢
  cases hi1 : evalExpr k sl env mem (liftExpr idx1) with
  | none => simp [hi1] at h
  | some p1 =>
      obtain ⟨vi, ci⟩ := p1
      simp only [hi1] at h
      have ⟨ci', hi2⟩ := hi k sl env mem vi ci hi1
      simp only [evalRvsdgExpr] at hi2
      rw [hi2]
      cases hsi : scalarOf vi with
      | none => simp [hsi] at h
      | some bi =>
          simp only [hsi, Option.bind_some] at h ⊢
          by_cases hcont : sl.any (fun s => s.containsSlice { seg := seg, off := bi.toNat, len := ty.sizeOf, isMut := false }) = true
          · simp only [hcont, ↓reduceIte] at h ⊢
            cases hld : loadBytes k mem { seg := seg, off := bi.toNat, len := ty.sizeOf, isMut := false } sl with
            | none => simp [hld] at h
            | some bs =>
                simp only [hld] at h ⊢
                injection h with hp
                have hv : v = .scalar (decodeScalar ty bs) := (congrArg Prod.fst hp).symm
                exact ⟨ci', by simp [hv]⟩
          · simp [hcont] at h

theorem exprRefines_laneE {op a1 a2 b1 b2}
    (ha : ExprRefines a1 a2) (hb : ExprRefines b1 b2) :
    ExprRefines (.laneE op a1 b1) (.laneE op a2 b2) := by
  intro k sl env mem v c1 h
  simp only [evalRvsdgExpr, liftExpr, evalExpr] at h ⊢
  cases ha1 : evalExpr k sl env mem (liftExpr a1) with
  | none => simp [ha1] at h
  | some p1 =>
      obtain ⟨va, ca⟩ := p1
      cases hb1 : evalExpr k sl env mem (liftExpr b1) with
      | none => simp [ha1, hb1] at h
      | some p2 =>
          obtain ⟨vb, cb⟩ := p2
          simp only [ha1, hb1] at h
          have ⟨ca', ha2⟩ := ha k sl env mem va ca ha1
          have ⟨cb', hb2⟩ := hb k sl env mem vb cb hb1
          simp only [evalRvsdgExpr] at ha2 hb2
          rw [ha2, hb2]
          cases hsa : scalarOf va with
          | none => simp [hsa] at h
          | some ba =>
              cases hsb : scalarOf vb with
              | none => simp [hsa, hsb] at h
              | some bb =>
                  simp only [hsa, hsb] at h ⊢
                  injection h with hp
                  have hv : v = .scalar (evalLane op ba bb).1 := (congrArg Prod.fst hp).symm
                  exact ⟨ca' ||| cb' ||| (evalLane op ba bb).2, by simp [hv]⟩

theorem exprRefines_castE {ty a1 a2} (ha : ExprRefines a1 a2) :
    ExprRefines (.castE ty a1) (.castE ty a2) := by
  intro k sl env mem v c1 h
  simp only [evalRvsdgExpr, liftExpr, evalExpr] at h ⊢
  cases ha1 : evalExpr k sl env mem (liftExpr a1) with
  | none => simp [ha1] at h
  | some p1 =>
      obtain ⟨va, ca⟩ := p1
      simp only [ha1] at h
      have ⟨ca', ha2⟩ := ha k sl env mem va ca ha1
      simp only [evalRvsdgExpr] at ha2
      rw [ha2]
      cases hsa : scalarOf va with
      | none => simp [hsa] at h
      | some ba =>
          simp only [hsa, Option.bind_some] at h ⊢
          cases hty : Val.ofTy ty ba with
          | none => simp [hty] at h
          | some vr =>
              simp only [hty, Option.map_some] at h ⊢
              injection h with hp
              have hv : v = vr := (congrArg Prod.fst hp).symm
              exact ⟨ca', by simp [hv]⟩

theorem exprRefines_enumMk {ty tag p1 p2} (hp : ExprRefines p1 p2) :
    ExprRefines (.enumMk ty tag p1) (.enumMk ty tag p2) := by
  intro k sl env mem v c1 h
  simp only [evalRvsdgExpr, liftExpr, evalExpr] at h ⊢
  cases hp1 : evalExpr k sl env mem (liftExpr p1) with
  | none => simp [hp1] at h
  | some r1 =>
      obtain ⟨vp, cp⟩ := r1
      simp only [hp1, Option.map_some] at h
      have ⟨cp', hp2⟩ := hp k sl env mem vp cp hp1
      simp only [evalRvsdgExpr] at hp2
      rw [hp2]
      injection h with heq
      have hv : v = .enumVal tag vp := (congrArg Prod.fst heq).symm
      exact ⟨cp', by simp [hv]⟩

theorem exprListRefines_cons {h1 h2 t1 t2}
    (hh : ExprRefines h1 h2) (ht : ExprListRefines t1 t2) :
    ExprListRefines (.cons h1 t1) (.cons h2 t2) := by
  intro k sl env mem vs c1 h
  simp only [evalRvsdgExprList, liftExprList, evalExprList] at h ⊢
  cases hh1 : evalExpr k sl env mem (liftExpr h1) with
  | none => simp [hh1] at h
  | some p1 =>
      obtain ⟨vh, ch⟩ := p1
      simp only [hh1] at h
      cases ht1 : evalExprList k sl env mem (liftExprList t1) with
      | none => simp [ht1] at h
      | some p2 =>
          obtain ⟨vt, ct⟩ := p2
          simp only [ht1] at h
          have ⟨ch', hh2⟩ := hh k sl env mem vh ch hh1
          have ⟨ct', ht2⟩ := ht k sl env mem vt ct ht1
          simp only [evalRvsdgExpr] at hh2
          simp only [evalRvsdgExprList] at ht2
          rw [hh2, ht2]
          injection h with heq
          have hvs : vs = vh :: vt := (congrArg Prod.fst heq).symm
          exact ⟨ch' ||| ct', by simp [hvs]⟩

theorem exprRefines_structMk {ty fs1 fs2} (hf : ExprListRefines fs1 fs2) :
    ExprRefines (.structMk ty fs1) (.structMk ty fs2) := by
  intro k sl env mem v c1 h
  simp only [evalRvsdgExpr, liftExpr, evalExpr] at h ⊢
  cases hf1 : evalExprList k sl env mem (liftExprList fs1) with
  | none => simp [hf1] at h
  | some p1 =>
      obtain ⟨vs, cs⟩ := p1
      simp only [hf1, Option.map_some] at h
      have ⟨cs', hf2⟩ := hf k sl env mem vs cs hf1
      simp only [evalRvsdgExprList] at hf2
      rw [hf2]
      injection h with heq
      have hv : v = .structVal (ValList.ofList vs) := (congrArg Prod.fst heq).symm
      exact ⟨cs', by simp [hv]⟩

/-! ### Region congruence theorems -/

theorem regionRefines_seq {a1 a2 b1 b2 : RvsdgRegion}
    (ha : RegionRefines a1 a2) (hb : RegionRefines b1 b2) :
    RegionRefines (.seq a1 b1) (.seq a2 b2) := by
  intro prog fuel kind slices env mem e' m' c1 fl h
  cases fuel with
  | zero => simp [evalRvsdgRegion, evalStmt] at h
  | succ f =>
      simp only [evalRvsdgRegion, liftRegion, evalStmt] at h
      cases ha1 : evalStmt (liftProg prog) f kind slices env mem (liftRegion a1) with
      | none => simp [ha1] at h
      | some ra =>
          obtain ⟨e1, m1, ca, fla⟩ := ra
          have ⟨fa, ca', ha2⟩ := ha prog f kind slices env mem e1 m1 ca fla ha1
          simp only [evalRvsdgRegion] at ha2
          simp only [ha1] at h
          cases fla with
          | returnF v =>
              injection h with hp
              obtain ⟨rfl, rfl, _, rfl⟩ : e1 = e' ∧ m1 = m' ∧ ca = c1 ∧ Flow.returnF v = fl := by
                simpa using hp
              exact ⟨fa + 1, ca', by simp [evalRvsdgRegion, liftRegion, evalStmt, ha2]⟩
          | breakF =>
              injection h with hp
              obtain ⟨rfl, rfl, _, rfl⟩ : e1 = e' ∧ m1 = m' ∧ ca = c1 ∧ Flow.breakF = fl := by
                simpa using hp
              exact ⟨fa + 1, ca', by simp [evalRvsdgRegion, liftRegion, evalStmt, ha2]⟩
          | normal =>
              simp only at h
              cases hb1 : evalStmt (liftProg prog) f kind slices e1 m1 (liftRegion b1) with
              | none => simp [hb1] at h
              | some rb =>
                  obtain ⟨e2, m2, cb, flb⟩ := rb
                  simp only [hb1] at h
                  injection h with hp
                  obtain ⟨rfl, rfl, _, rfl⟩ : e2 = e' ∧ m2 = m' ∧ (ca ||| cb) = c1 ∧ flb = fl := by
                    simpa using hp
                  have ⟨fb, cb', hb2⟩ := hb prog f kind slices e1 m1 e2 m2 cb flb hb1
                  simp only [evalRvsdgRegion] at hb2
                  let fm := Nat.max fa fb
                  have ha2m := (rvsdg_evalStmt_fuel_mono (liftProg prog) fa fm (Nat.le_max_left _ _)).1
                    kind slices env mem (liftRegion a2) _ ha2
                  have hb2m := (rvsdg_evalStmt_fuel_mono (liftProg prog) fb fm (Nat.le_max_right _ _)).1
                    kind slices e1 m1 (liftRegion b2) _ hb2
                  exact ⟨fm + 1, ca' ||| cb', by
                    simp [evalRvsdgRegion, liftRegion, evalStmt, ha2m, hb2m]⟩

theorem regionRefines_assign {nm : String} {e1 e2 : RvsdgExpr}
    (he : ExprRefines e1 e2) :
    RegionRefines (.assign nm e1) (.assign nm e2) := by
  intro prog fuel kind slices env mem e' m' c1 fl h
  cases fuel with
  | zero => simp [evalRvsdgRegion, evalStmt] at h
  | succ f =>
      simp only [evalRvsdgRegion, liftRegion, evalStmt] at h
      cases he1 : evalExpr kind slices env mem (liftExpr e1) with
      | none => simp [he1] at h
      | some pe =>
          obtain ⟨v, ce⟩ := pe
          simp only [he1] at h
          injection h with hp
          obtain ⟨rfl, rfl, _, rfl⟩ : envSet env nm v = e' ∧ mem = m' ∧ ce = c1 ∧ Flow.normal = fl := by
            simpa using hp
          have ⟨ce', he2⟩ := he kind slices env mem v ce he1
          simp only [evalRvsdgExpr] at he2
          exact ⟨1, ce', by simp [evalRvsdgRegion, liftRegion, evalStmt, he2]⟩

theorem regionRefines_store {sl : SliceRef} {ty : Ty} {idx1 idx2 e1 e2 : RvsdgExpr}
    (hi : ExprRefines idx1 idx2) (he : ExprRefines e1 e2) :
    RegionRefines (.store sl idx1 ty e1) (.store sl idx2 ty e2) := by
  intro prog fuel kind slices env mem e' m' c1 fl h
  cases fuel with
  | zero => simp [evalRvsdgRegion, evalStmt] at h
  | succ f =>
      simp only [evalRvsdgRegion, liftRegion, evalStmt] at h
      cases hi1 : evalExpr kind slices env mem (liftExpr idx1) with
      | none => simp [hi1] at h
      | some pi =>
          obtain ⟨vi, ci⟩ := pi
          cases he1 : evalExpr kind slices env mem (liftExpr e1) with
          | none => simp [hi1, he1] at h
          | some pe =>
              obtain ⟨ve, ce⟩ := pe
              simp only [hi1, he1] at h
              have ⟨ci', hi2⟩ := hi kind slices env mem vi ci hi1
              have ⟨ce', he2⟩ := he kind slices env mem ve ce he1
              simp only [evalRvsdgExpr] at hi2 he2
              cases hsi : scalarOf vi with
              | none => simp [hsi] at h
              | some bi =>
                  cases hse : scalarOf ve with
                  | none => simp [hsi, hse] at h
                  | some be =>
                      simp only [hsi, hse] at h
                      by_cases hbd : bi.toNat + ty.sizeOf ≤ sl.len
                      · simp only [hbd, ↓reduceIte] at h
                        cases hst : storeBytes kind mem { sl with off := sl.off + bi.toNat, len := ty.sizeOf }
                            (encodeScalar ty be) (slices.filter (fun o => !(o == sl))) with
                        | none => simp [hst] at h
                        | some m2 =>
                            simp only [hst] at h
                            injection h with hp
                            obtain ⟨rfl, rfl, _, rfl⟩ : env = e' ∧ m2 = m' ∧
                                (ci ||| ce ||| (if sl.seg = .scratch || sl.seg = .evalSeg then covScratch else 0)) = c1 ∧
                                Flow.normal = fl := by
                              simpa using hp
                            exact ⟨1, ci' ||| ce' ||| (if sl.seg = .scratch || sl.seg = .evalSeg then covScratch else 0), by
                              simp [evalRvsdgRegion, liftRegion, evalStmt, hi2, he2, hsi, hse, hbd, hst]⟩
                      · simp [hbd] at h

theorem regionRefines_ret {e1 e2 : RvsdgExpr} (he : ExprRefines e1 e2) :
    RegionRefines (.ret e1) (.ret e2) := by
  intro prog fuel kind slices env mem e' m' c1 fl h
  cases fuel with
  | zero => simp [evalRvsdgRegion, evalStmt] at h
  | succ f =>
      simp only [evalRvsdgRegion, liftRegion, evalStmt] at h
      cases he1 : evalExpr kind slices env mem (liftExpr e1) with
      | none => simp [he1] at h
      | some pe =>
          obtain ⟨v, ce⟩ := pe
          simp only [he1] at h
          injection h with hp
          obtain ⟨rfl, rfl, _, rfl⟩ : env = e' ∧ mem = m' ∧ ce = c1 ∧ Flow.returnF v = fl := by
            simpa using hp
          have ⟨ce', he2⟩ := he kind slices env mem v ce he1
          simp only [evalRvsdgExpr] at he2
          exact ⟨1, ce', by simp [evalRvsdgRegion, liftRegion, evalStmt, he2]⟩

theorem regionRefines_call {fn res : String} {args1 args2 : RvsdgExprList}
    (ha : ExprListRefines args1 args2) :
    RegionRefines (.call fn args1 res) (.call fn args2 res) := by
  intro prog fuel kind slices env mem e' m' c1 fl h
  cases fuel with
  | zero => simp [evalRvsdgRegion, evalStmt] at h
  | succ f =>
      simp only [evalRvsdgRegion, liftRegion, evalStmt] at h
      cases hlu : lookupFn (liftProg prog) fn with
      | none => simp [hlu] at h
      | some callee =>
          simp only [hlu] at h
          cases ha1 : evalExprList kind slices env mem (liftExprList args1) with
          | none => simp [ha1] at h
          | some pa =>
              obtain ⟨vs, ca⟩ := pa
              simp only [ha1] at h
              have ⟨ca', ha2⟩ := ha kind slices env mem vs ca ha1
              simp only [evalRvsdgExprList] at ha2
              cases hb : evalStmt (liftProg prog) f callee.kind (callee.slices ++ slices)
                  (envInit callee vs) mem callee.body with
              | none => simp [hb] at h
              | some rb =>
                  obtain ⟨eb, mb, cb, flb⟩ := rb
                  simp only [hb] at h
                  cases flb with
                  | returnF v =>
                      injection h with hp
                      obtain ⟨rfl, rfl, _, rfl⟩ : envSet env res v = e' ∧ mb = m' ∧ (ca ||| cb) = c1 ∧ Flow.normal = fl := by
                        simpa using hp
                      exact ⟨f + 1, ca' ||| cb, by
                        simp [evalRvsdgRegion, liftRegion, evalStmt, hlu, ha2, hb]⟩
                  | normal =>
                      injection h with hp
                      obtain ⟨rfl, rfl, _, rfl⟩ : envSet env res .voidVal = e' ∧ mb = m' ∧ (ca ||| cb) = c1 ∧ Flow.normal = fl := by
                        simpa using hp
                      exact ⟨f + 1, ca' ||| cb, by
                        simp [evalRvsdgRegion, liftRegion, evalStmt, hlu, ha2, hb]⟩
                  | breakF => simp at h

theorem regionRefines_gamma {c1 c2 : RvsdgExpr} {t1 t2 e1 e2 : RvsdgRegion}
    (hc : ExprRefines c1 c2) (ht : RegionRefines t1 t2) (he : RegionRefines e1 e2) :
    RegionRefines (.gamma c1 t1 e1) (.gamma c2 t2 e2) := by
  intro prog fuel kind slices env mem e' m' cov1 fl h
  cases fuel with
  | zero => simp [evalRvsdgRegion, evalStmt] at h
  | succ f =>
      simp only [evalRvsdgRegion, liftRegion, evalStmt] at h
      cases hc1 : evalExpr kind slices env mem (liftExpr c1) with
      | none => simp [hc1] at h
      | some pc =>
          obtain ⟨vc, cc⟩ := pc
          simp only [hc1] at h
          have ⟨cc', hc2⟩ := hc kind slices env mem vc cc hc1
          simp only [evalRvsdgExpr] at hc2
          cases hsc : scalarOf vc with
          | none => simp [hsc] at h
          | some bc =>
              simp only [hsc] at h
              by_cases hz : bc = 0
              · simp only [hz, ↓reduceIte] at h
                cases he1 : evalStmt (liftProg prog) f kind slices env mem (liftRegion e1) with
                | none => simp [he1] at h
                | some re =>
                    obtain ⟨e2', m2', ce, fle⟩ := re
                    simp only [he1] at h
                    injection h with hp
                    obtain ⟨rfl, rfl, _, rfl⟩ : e2' = e' ∧ m2' = m' ∧ (cc ||| ce) = cov1 ∧ fle = fl := by
                      simpa using hp
                    have ⟨fe, ce', he2⟩ := he prog f kind slices env mem e2' m2' ce fle he1
                    simp only [evalRvsdgRegion] at he2
                    exact ⟨fe + 1, cc' ||| ce', by
                      simp [evalRvsdgRegion, liftRegion, evalStmt, hc2, hsc, hz, he2]⟩
              · simp only [hz, ↓reduceIte] at h
                cases ht1 : evalStmt (liftProg prog) f kind slices env mem (liftRegion t1) with
                | none => simp [ht1] at h
                | some rt =>
                    obtain ⟨e2', m2', ct, flt⟩ := rt
                    simp only [ht1] at h
                    injection h with hp
                    obtain ⟨rfl, rfl, _, rfl⟩ : e2' = e' ∧ m2' = m' ∧ (cc ||| ct) = cov1 ∧ flt = fl := by
                      simpa using hp
                    have ⟨ft, ct', ht2⟩ := ht prog f kind slices env mem e2' m2' ct flt ht1
                    simp only [evalRvsdgRegion] at ht2
                    exact ⟨ft + 1, cc' ||| ct', by
                      simp only [evalRvsdgRegion, liftRegion, evalStmt, hc2, hsc, hz, ↓reduceIte, ht2]⟩

private theorem evalWhile_refines (prog : RvsdgProg)
    {c1 c2 : RvsdgExpr} {b1 b2 : RvsdgRegion}
    (hc : ExprRefines c1 c2) (hb : RegionRefines b1 b2) :
    ∀ fuel kind slices cnt env mem e' m' cov1 fl,
      evalWhile (liftProg prog) fuel kind slices cnt env mem (liftExpr c1) (liftRegion b1) =
        some (e', m', cov1, fl) →
      ∃ fuel' cov2,
        evalWhile (liftProg prog) fuel' kind slices cnt env mem (liftExpr c2) (liftRegion b2) =
          some (e', m', cov2, fl) := by
  intro fuel
  induction fuel with
  | zero => intro _ _ _ _ _ _ _ _ _ h; simp [evalWhile] at h
  | succ f ih =>
      intro kind slices cnt env mem e' m' cov1 fl h
      simp only [evalWhile] at h
      cases hc1 : evalExpr kind slices env mem (liftExpr c1) with
      | none => simp [hc1] at h
      | some pc =>
          obtain ⟨vc, cc⟩ := pc
          simp only [hc1] at h
          have ⟨cc', hc2⟩ := hc kind slices env mem vc cc hc1
          simp only [evalRvsdgExpr] at hc2
          cases hsc : scalarOf vc with
          | none => simp [hsc] at h
          | some bc =>
              simp only [hsc] at h
              by_cases hz : bc = 0
              · simp only [hz, ↓reduceIte] at h
                injection h with hp
                obtain ⟨rfl, rfl, _, rfl⟩ : env = e' ∧ mem = m' ∧
                    (cc ||| (if cnt = 0 then covLoop0 else 0)) = cov1 ∧ Flow.normal = fl := by
                  simpa using hp
                exact ⟨1, cc' ||| (if cnt = 0 then covLoop0 else 0), by
                  simp [evalWhile, hc2, hsc, hz]⟩
              · simp only [hz, ↓reduceIte] at h
                cases hb1 : evalStmt (liftProg prog) f kind slices env mem (liftRegion b1) with
                | none => simp [hb1] at h
                | some rb =>
                    obtain ⟨e1, m1, cb, flb⟩ := rb
                    simp only [hb1] at h
                    have ⟨fb, cb', hb2⟩ := hb prog f kind slices env mem e1 m1 cb flb hb1
                    simp only [evalRvsdgRegion] at hb2
                    cases flb with
                    | breakF =>
                        injection h with hp
                        obtain ⟨rfl, rfl, _, rfl⟩ : e1 = e' ∧ m1 = m' ∧ (cc ||| cb ||| loopCov cnt) = cov1 ∧ Flow.normal = fl := by
                          simpa using hp
                        exact ⟨fb + 1, cc' ||| cb' ||| loopCov cnt, by
                          simp only [evalWhile, hc2, hsc, hz, ↓reduceIte, hb2]⟩
                    | returnF v =>
                        injection h with hp
                        obtain ⟨rfl, rfl, _, rfl⟩ : e1 = e' ∧ m1 = m' ∧ (cc ||| cb ||| loopCov cnt) = cov1 ∧ Flow.returnF v = fl := by
                          simpa using hp
                        exact ⟨fb + 1, cc' ||| cb' ||| loopCov cnt, by
                          simp only [evalWhile, hc2, hsc, hz, ↓reduceIte, hb2]⟩
                    | normal =>
                        simp only at h
                        cases hw1 : evalWhile (liftProg prog) f kind slices (cnt + 1) e1 m1 (liftExpr c1) (liftRegion b1) with
                        | none => simp [hw1] at h
                        | some rw1 =>
                            obtain ⟨e2, m2, cw, flw⟩ := rw1
                            simp only [hw1] at h
                            injection h with hp
                            obtain ⟨rfl, rfl, _, rfl⟩ : e2 = e' ∧ m2 = m' ∧
                                (cc ||| cb ||| cw ||| loopCov cnt) = cov1 ∧ flw = fl := by
                              simpa using hp
                            have ⟨fw, cw', hw2⟩ := ih kind slices (cnt + 1) e1 m1 e2 m2 cw flw hw1
                            let fm := Nat.max fb fw
                            have hb2m := (rvsdg_evalStmt_fuel_mono (liftProg prog) fb fm (Nat.le_max_left _ _)).1
                              kind slices env mem (liftRegion b2) _ hb2
                            have hw2m := (rvsdg_evalStmt_fuel_mono (liftProg prog) fw fm (Nat.le_max_right _ _)).2
                              kind slices (cnt + 1) e1 m1 (liftExpr c2) (liftRegion b2) _ hw2
                            exact ⟨fm + 1, cc' ||| cb' ||| cw' ||| loopCov cnt, by
                              simp only [evalWhile, hc2, hsc, hz, ↓reduceIte, hb2m, hw2m]⟩

theorem regionRefines_theta {c1 c2 : RvsdgExpr} {b1 b2 : RvsdgRegion}
    (hc : ExprRefines c1 c2) (hb : RegionRefines b1 b2) :
    RegionRefines (.theta c1 b1) (.theta c2 b2) := by
  intro prog fuel kind slices env mem e' m' cov1 fl h
  cases fuel with
  | zero => simp [evalRvsdgRegion, evalStmt] at h
  | succ f =>
      simp only [evalRvsdgRegion, liftRegion, evalStmt] at h
      have ⟨fw, cw, hw⟩ := evalWhile_refines prog hc hb f kind slices 0 env mem e' m' cov1 fl h
      exact ⟨fw + 1, cw, by simp [evalRvsdgRegion, liftRegion, evalStmt, hw]⟩

private theorem findArm_refines : ∀ {a1 a2 : RvsdgArmList} {tag : Nat},
    ArmListRefines a1 a2 →
    (findArm (liftArmList a1) tag = none ∧ findArm (liftArmList a2) tag = none) ∨
    (∃ b1 b2, findArm (liftArmList a1) tag = some (liftRegion b1) ∧
              findArm (liftArmList a2) tag = some (liftRegion b2) ∧
              RegionRefines b1 b2)
  | .nil, .nil, _, _ => Or.inl ⟨rfl, rfl⟩
  | .cons t1 b1 r1, .cons t2 b2 r2, tag, ⟨ht, hb, hr⟩ => by
      subst ht
      simp only [liftArmList, findArm]
      by_cases h : t1 = tag
      · exact Or.inr ⟨b1, b2, by simp [h], by simp [h], hb⟩
      · simp only [h, ↓reduceIte]
        exact findArm_refines hr

theorem regionRefines_switch {sc1 sc2 : RvsdgExpr} {a1 a2 : RvsdgArmList} {d1 d2 : RvsdgRegion}
    (hsc : ExprRefines sc1 sc2) (ha : ArmListRefines a1 a2) (hd : RegionRefines d1 d2) :
    RegionRefines (.switch sc1 a1 d1) (.switch sc2 a2 d2) := by
  intro prog fuel kind slices env mem e' m' cov1 fl h
  cases fuel with
  | zero => simp [evalRvsdgRegion, evalStmt] at h
  | succ f =>
      simp only [evalRvsdgRegion, liftRegion, evalStmt] at h
      cases hs1 : evalExpr kind slices env mem (liftExpr sc1) with
      | none => simp [hs1] at h
      | some ps =>
          obtain ⟨vs, cs⟩ := ps
          simp only [hs1] at h
          have ⟨cs', hs2⟩ := hsc kind slices env mem vs cs hs1
          simp only [evalRvsdgExpr] at hs2
          cases vs with
          | voidVal | structVal _ => simp at h
          | enumVal tag _ =>
              simp only at h
              rcases findArm_refines (tag := tag) ha with ⟨hn1, hn2⟩ | ⟨b1, b2, hb1, hb2, hbr⟩
              · simp only [hn1] at h
                cases hd1 : evalStmt (liftProg prog) f kind slices env mem (liftRegion d1) with
                | none => simp [hd1] at h
                | some rd =>
                    obtain ⟨ed, md, cd, fld⟩ := rd
                    simp only [hd1] at h
                    injection h with hp
                    obtain ⟨rfl, rfl, _, rfl⟩ : ed = e' ∧ md = m' ∧ (cs ||| cd ||| covMatchDefault) = cov1 ∧ fld = fl := by
                      simpa using hp
                    have ⟨fd, cd', hd2⟩ := hd prog f kind slices env mem ed md cd fld hd1
                    simp only [evalRvsdgRegion] at hd2
                    exact ⟨fd + 1, cs' ||| cd' ||| covMatchDefault, by
                      simp [evalRvsdgRegion, liftRegion, evalStmt, hs2, hn2, hd2]⟩
              · simp only [hb1] at h
                cases hab1 : evalStmt (liftProg prog) f kind slices env mem (liftRegion b1) with
                | none => simp [hab1] at h
                | some rab =>
                    obtain ⟨ea, ma, ca, fla⟩ := rab
                    simp only [hab1] at h
                    injection h with hp
                    obtain ⟨rfl, rfl, _, rfl⟩ : ea = e' ∧ ma = m' ∧ (cs ||| ca ||| covMatch) = cov1 ∧ fla = fl := by
                      simpa using hp
                    have ⟨fa, ca', hab2⟩ := hbr prog f kind slices env mem ea ma ca fla hab1
                    simp only [evalRvsdgRegion] at hab2
                    exact ⟨fa + 1, cs' ||| ca' ||| covMatch, by
                      simp [evalRvsdgRegion, liftRegion, evalStmt, hs2, hb2, hab2]⟩
          | scalar b =>
              simp only at h
              rcases findArm_refines (tag := b.toNat) ha with ⟨hn1, hn2⟩ | ⟨b1, b2, hb1, hb2, hbr⟩
              · simp only [hn1] at h
                cases hd1 : evalStmt (liftProg prog) f kind slices env mem (liftRegion d1) with
                | none => simp [hd1] at h
                | some rd =>
                    obtain ⟨ed, md, cd, fld⟩ := rd
                    simp only [hd1] at h
                    injection h with hp
                    obtain ⟨rfl, rfl, _, rfl⟩ : ed = e' ∧ md = m' ∧ (cs ||| cd ||| covMatchDefault) = cov1 ∧ fld = fl := by
                      simpa using hp
                    have ⟨fd, cd', hd2⟩ := hd prog f kind slices env mem ed md cd fld hd1
                    simp only [evalRvsdgRegion] at hd2
                    exact ⟨fd + 1, cs' ||| cd' ||| covMatchDefault, by
                      simp [evalRvsdgRegion, liftRegion, evalStmt, hs2, hn2, hd2]⟩
              · simp only [hb1] at h
                cases hab1 : evalStmt (liftProg prog) f kind slices env mem (liftRegion b1) with
                | none => simp [hab1] at h
                | some rab =>
                    obtain ⟨ea, ma, ca, fla⟩ := rab
                    simp only [hab1] at h
                    injection h with hp
                    obtain ⟨rfl, rfl, _, rfl⟩ : ea = e' ∧ ma = m' ∧ (cs ||| ca ||| covMatch) = cov1 ∧ fla = fl := by
                      simpa using hp
                    have ⟨fa, ca', hab2⟩ := hbr prog f kind slices env mem ea ma ca fla hab1
                    simp only [evalRvsdgRegion] at hab2
                    exact ⟨fa + 1, cs' ||| ca' ||| covMatch, by
                      simp [evalRvsdgRegion, liftRegion, evalStmt, hs2, hb2, hab2]⟩

theorem regionRefines_catchBreak {b1 b2 o1 o2 : RvsdgRegion}
    (hb : RegionRefines b1 b2) (ho : RegionRefines o1 o2) :
    RegionRefines (.catchBreak b1 o1) (.catchBreak b2 o2) := by
  intro prog fuel kind slices env mem e' m' cov1 fl h
  cases fuel with
  | zero => simp [evalRvsdgRegion, evalStmt] at h
  | succ f =>
      simp only [evalRvsdgRegion, liftRegion, evalStmt] at h
      cases hb1 : evalStmt (liftProg prog) f kind slices env mem (liftRegion b1) with
      | none => simp [hb1] at h
      | some rb =>
          obtain ⟨e1, m1, cb, flb⟩ := rb
          simp only [hb1] at h
          have ⟨fb, cb', hb2⟩ := hb prog f kind slices env mem e1 m1 cb flb hb1
          simp only [evalRvsdgRegion] at hb2
          cases flb with
          | normal =>
              injection h with hp
              obtain ⟨rfl, rfl, _, rfl⟩ : e1 = e' ∧ m1 = m' ∧ cb = cov1 ∧ Flow.normal = fl := by
                simpa using hp
              exact ⟨fb + 1, cb', by simp [evalRvsdgRegion, liftRegion, evalStmt, hb2]⟩
          | returnF v =>
              injection h with hp
              obtain ⟨rfl, rfl, _, rfl⟩ : e1 = e' ∧ m1 = m' ∧ cb = cov1 ∧ Flow.returnF v = fl := by
                simpa using hp
              exact ⟨fb + 1, cb', by simp [evalRvsdgRegion, liftRegion, evalStmt, hb2]⟩
          | breakF =>
              simp only at h
              cases ho1 : evalStmt (liftProg prog) f kind slices e1 m1 (liftRegion o1) with
              | none => simp [ho1] at h
              | some ro =>
                  obtain ⟨e2, m2, co, flo⟩ := ro
                  simp only [ho1] at h
                  injection h with hp
                  obtain ⟨rfl, rfl, _, rfl⟩ : e2 = e' ∧ m2 = m' ∧ (cb ||| co) = cov1 ∧ flo = fl := by
                    simpa using hp
                  have ⟨fo, co', ho2⟩ := ho prog f kind slices e1 m1 e2 m2 co flo ho1
                  simp only [evalRvsdgRegion] at ho2
                  let fm := Nat.max fb fo
                  have hb2m := (rvsdg_evalStmt_fuel_mono (liftProg prog) fb fm (Nat.le_max_left _ _)).1
                    kind slices env mem (liftRegion b2) _ hb2
                  have ho2m := (rvsdg_evalStmt_fuel_mono (liftProg prog) fo fm (Nat.le_max_right _ _)).1
                    kind slices e1 m1 (liftRegion o2) _ ho2
                  exact ⟨fm + 1, cb' ||| co', by
                    simp [evalRvsdgRegion, liftRegion, evalStmt, hb2m, ho2m]⟩

/-! ### Program-wide lifting of function-body refinements (including calls!) -/

/-- Two `CoreFn`s have matching ABI/signatures and the second refines the first's body. -/
def FnBodyRefines (f1 f2 : CoreFn) : Prop :=
  f1.name = f2.name ∧ f1.kind = f2.kind ∧ f1.isComptime = f2.isComptime ∧
  f1.params = f2.params ∧ f1.locals = f2.locals ∧ f1.slices = f2.slices ∧
  f1.retTy = f2.retTy ∧ RegionRefines (lowerStmt f1.body) (lowerStmt f2.body)

def FnsBodyRefines : List CoreFn → List CoreFn → Prop
  | [], [] => True
  | f1 :: fs1, f2 :: fs2 => FnBodyRefines f1 f2 ∧ FnsBodyRefines fs1 fs2
  | _, _ => False

theorem fnsBodyRefines_refl : ∀ fs : List CoreFn, FnsBodyRefines fs fs
  | [] => trivial
  | _ :: fs => ⟨⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, regionRefines_refl _⟩, fnsBodyRefines_refl fs⟩

private theorem lookupFn_of_fnsBodyRefines {fs1 fs2 : List CoreFn} {fn : String}
    (h : FnsBodyRefines fs1 fs2) :
    (fs1.find? (fun f => f.name == fn) = none ∧ fs2.find? (fun f => f.name == fn) = none) ∨
    (∃ f1 f2, fs1.find? (fun f => f.name == fn) = some f1 ∧
              fs2.find? (fun f => f.name == fn) = some f2 ∧
              FnBodyRefines f1 f2) := by
  induction fs1 generalizing fs2 with
  | nil =>
      cases fs2 with
      | nil => exact Or.inl ⟨rfl, rfl⟩
      | cons _ _ => exact False.elim h
  | cons a1 r1 ih =>
      cases fs2 with
      | nil => exact False.elim h
      | cons a2 r2 =>
          obtain ⟨ha, hr⟩ := h
          simp only [List.find?]
          rw [ha.1]
          by_cases hnm : (a2.name == fn) = true
          · exact Or.inr ⟨a1, a2, by simp [hnm], by simp [hnm], ha⟩
          · simp only [hnm]
            exact ih hr

/-- Lifting `FnsBodyRefines` across arbitrary inter-function calls & loops. -/
private theorem evalStmt_of_fnsBodyRefines {p1 p2 : CoreProg}
    (hfns : FnsBodyRefines p1.fns p2.fns) :
    ∀ fuel : Nat,
      (∀ kind slices env mem stmt e' m' c1 fl,
        evalStmt p1 fuel kind slices env mem stmt = some (e', m', c1, fl) →
        ∃ fuel' c2, evalStmt p2 fuel' kind slices env mem stmt = some (e', m', c2, fl)) ∧
      (∀ kind slices cnt env mem cond body e' m' c1 fl,
        evalWhile p1 fuel kind slices cnt env mem cond body = some (e', m', c1, fl) →
        ∃ fuel' c2, evalWhile p2 fuel' kind slices cnt env mem cond body = some (e', m', c2, fl)) := by
  intro fuel
  induction fuel with
  | zero =>
      exact ⟨fun _ _ _ _ _ _ _ _ _ h => by simp [evalStmt] at h,
             fun _ _ _ _ _ _ _ _ _ _ _ h => by simp [evalWhile] at h⟩
  | succ f ih =>
      obtain ⟨ihS, ihW⟩ := ih
      constructor
      · intro kind slices env mem stmt e' m' c1 fl h
        cases stmt with
        | skip | breakStmt | assign _ _ | store _ _ _ _ | returnStmt _ | bakeLut _ _ =>
            exact ⟨f + 1, c1, by simpa [evalStmt] using h⟩
        | comptimeFor var lo hi body =>
            simp only [evalStmt] at h
            have ⟨fw, cw, hw⟩ := ihW _ _ _ _ _ _ _ _ _ _ _ h
            exact ⟨fw + 1, cw, hw⟩
        | seq a b =>
            simp only [evalStmt] at h
            cases ha : evalStmt p1 f kind slices env mem a with
            | none => simp [ha] at h
            | some ra =>
                obtain ⟨e1, m1, ca, fla⟩ := ra
                simp only [ha] at h
                have ⟨fa, ca', ha2⟩ := ihS _ _ _ _ _ _ _ _ _ ha
                cases fla with
                | returnF v =>
                    injection h with hp
                    obtain ⟨rfl, rfl, _, rfl⟩ : e1 = e' ∧ m1 = m' ∧ ca = c1 ∧ Flow.returnF v = fl := by
                      simpa using hp
                    exact ⟨fa + 1, ca', by simp [evalStmt, ha2]⟩
                | breakF =>
                    injection h with hp
                    obtain ⟨rfl, rfl, _, rfl⟩ : e1 = e' ∧ m1 = m' ∧ ca = c1 ∧ Flow.breakF = fl := by
                      simpa using hp
                    exact ⟨fa + 1, ca', by simp [evalStmt, ha2]⟩
                | normal =>
                    simp only at h
                    cases hb : evalStmt p1 f kind slices e1 m1 b with
                    | none => simp [hb] at h
                    | some rb =>
                        obtain ⟨e2, m2, cb, flb⟩ := rb
                        simp only [hb] at h
                        injection h with hp
                        obtain ⟨rfl, rfl, _, rfl⟩ : e2 = e' ∧ m2 = m' ∧ (ca ||| cb) = c1 ∧ flb = fl := by
                          simpa using hp
                        have ⟨fb, cb', hb2⟩ := ihS _ _ _ _ _ _ _ _ _ hb
                        let fm := Nat.max fa fb
                        have ha2m := (rvsdg_evalStmt_fuel_mono p2 fa fm (Nat.le_max_left _ _)).1 _ _ _ _ _ _ ha2
                        have hb2m := (rvsdg_evalStmt_fuel_mono p2 fb fm (Nat.le_max_right _ _)).1 _ _ _ _ _ _ hb2
                        exact ⟨fm + 1, ca' ||| cb', by simp [evalStmt, ha2m, hb2m]⟩
        | callStmt fn args res =>
            simp only [evalStmt] at h
            rcases lookupFn_of_fnsBodyRefines (fn := fn) hfns with ⟨hn1, _⟩ | ⟨f1, f2, hl1, hl2, hfr⟩
            · simp [lookupFn, hn1] at h
            · simp only [lookupFn, hl1] at h
              cases ha : evalExprList kind slices env mem args with
              | none => simp [ha] at h
              | some pa =>
                  obtain ⟨vs, ca⟩ := pa
                  simp only [ha] at h
                  cases hb : evalStmt p1 f f1.kind (f1.slices ++ slices) (envInit f1 vs) mem f1.body with
                  | none => simp [hb] at h
                  | some rb =>
                      obtain ⟨eb, mb, cb, flb⟩ := rb
                      simp only [hb] at h
                      -- Step 1: IH switches program p1 -> p2 on f1.body
                      have ⟨fp2, cb1, hb_p2⟩ := ihS _ _ _ _ _ _ _ _ _ hb
                      -- Step 2: RegionRefines switches f1.body -> f2.body inside p2
                      have hbody_ref := hfr.2.2.2.2.2.2.2 (lowerProg p2) fp2 f1.kind
                        (f1.slices ++ slices) (envInit f1 vs) mem eb mb cb1 flb
                        (by simpa [evalRvsdgRegion, liftProg_lowerProg, liftRegion_lowerStmt] using hb_p2)
                      obtain ⟨fb2, cb2, hb2⟩ := hbody_ref
                      simp only [evalRvsdgRegion, liftProg_lowerProg, liftRegion_lowerStmt] at hb2
                      have hinit : envInit f1 vs = envInit f2 vs := by
                        simp [envInit, hfr.2.2.2.1, hfr.2.2.2.2.1]
                      rw [hfr.2.1, hfr.2.2.2.2.2.1, hinit] at hb2
                      cases flb with
                      | returnF v =>
                          injection h with hp
                          obtain ⟨rfl, rfl, _, rfl⟩ : envSet env res v = e' ∧ mb = m' ∧ (ca ||| cb) = c1 ∧ Flow.normal = fl := by
                            simpa using hp
                          exact ⟨fb2 + 1, ca ||| cb2, by simp [evalStmt, lookupFn, hl2, ha, hb2]⟩
                      | normal =>
                          injection h with hp
                          obtain ⟨rfl, rfl, _, rfl⟩ : envSet env res .voidVal = e' ∧ mb = m' ∧ (ca ||| cb) = c1 ∧ Flow.normal = fl := by
                            simpa using hp
                          exact ⟨fb2 + 1, ca ||| cb2, by simp [evalStmt, lookupFn, hl2, ha, hb2]⟩
                      | breakF => simp at h
        | assignComptime nm fn args =>
            simp only [evalStmt] at h
            rcases lookupFn_of_fnsBodyRefines (fn := fn) hfns with ⟨hn1, _⟩ | ⟨f1, f2, hl1, hl2, hfr⟩
            · simp [lookupFn, hn1] at h
            · simp only [lookupFn, hl1] at h
              by_cases hct : f1.isComptime = true
              · simp only [hct, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
                cases ha : evalExprList kind slices env mem args with
                | none => simp [ha] at h
                | some pa =>
                    obtain ⟨vs, ca⟩ := pa
                    simp only [ha] at h
                    cases hb : evalStmt p1 f f1.kind (f1.slices ++ slices) (envInit f1 vs) mem f1.body with
                    | none => simp [hb] at h
                    | some rb =>
                        obtain ⟨eb, mb, cb, flb⟩ := rb
                        simp only [hb] at h
                        have ⟨fp2, cb1, hb_p2⟩ := ihS _ _ _ _ _ _ _ _ _ hb
                        have hbody_ref := hfr.2.2.2.2.2.2.2 (lowerProg p2) fp2 f1.kind
                          (f1.slices ++ slices) (envInit f1 vs) mem eb mb cb1 flb
                          (by simpa [evalRvsdgRegion, liftProg_lowerProg, liftRegion_lowerStmt] using hb_p2)
                        obtain ⟨fb2, cb2, hb2⟩ := hbody_ref
                        simp only [evalRvsdgRegion, liftProg_lowerProg, liftRegion_lowerStmt] at hb2
                        have hinit : envInit f1 vs = envInit f2 vs := by
                          simp [envInit, hfr.2.2.2.1, hfr.2.2.2.2.1]
                        rw [hfr.2.1, hfr.2.2.2.2.2.1, hinit] at hb2
                        have hct2 : f2.isComptime = true := by rw [← hfr.2.2.1]; exact hct
                        cases flb with
                        | returnF v =>
                            injection h with hp
                            obtain ⟨rfl, rfl, _, rfl⟩ : envSet env nm v = e' ∧ mb = m' ∧ (ca ||| cb) = c1 ∧ Flow.normal = fl := by
                              simpa using hp
                            exact ⟨fb2 + 1, ca ||| cb2, by simp [evalStmt, lookupFn, hl2, hct2, ha, hb2]⟩
                        | normal =>
                            injection h with hp
                            obtain ⟨rfl, rfl, _, rfl⟩ : envSet env nm .voidVal = e' ∧ mb = m' ∧ (ca ||| cb) = c1 ∧ Flow.normal = fl := by
                              simpa using hp
                            exact ⟨fb2 + 1, ca ||| cb2, by simp [evalStmt, lookupFn, hl2, hct2, ha, hb2]⟩
                        | breakF => simp at h
              · simp [hct] at h
        | ifStmt cond t e =>
            simp only [evalStmt] at h
            cases hc : evalExpr kind slices env mem cond with
            | none => simp [hc] at h
            | some pc =>
                obtain ⟨vc, cc⟩ := pc
                simp only [hc] at h
                cases hsc : scalarOf vc with
                | none => simp [hsc] at h
                | some bc =>
                    simp only [hsc] at h
                    by_cases hz : bc = 0
                    · simp only [hz, ↓reduceIte] at h
                      cases he : evalStmt p1 f kind slices env mem e with
                      | none => simp [he] at h
                      | some re =>
                          obtain ⟨er, mr, ce, fle⟩ := re
                          simp only [he] at h
                          injection h with hp
                          obtain ⟨rfl, rfl, _, rfl⟩ : er = e' ∧ mr = m' ∧ (cc ||| ce) = c1 ∧ fle = fl := by
                            simpa using hp
                          have ⟨fe, ce', he2⟩ := ihS _ _ _ _ _ _ _ _ _ he
                          exact ⟨fe + 1, cc ||| ce', by simp [evalStmt, hc, hsc, hz, he2]⟩
                    · simp only [hz, ↓reduceIte] at h
                      cases ht : evalStmt p1 f kind slices env mem t with
                      | none => simp [ht] at h
                      | some rt =>
                          obtain ⟨er, mr, ct, flt⟩ := rt
                          simp only [ht] at h
                          injection h with hp
                          obtain ⟨rfl, rfl, _, rfl⟩ : er = e' ∧ mr = m' ∧ (cc ||| ct) = c1 ∧ flt = fl := by
                            simpa using hp
                          have ⟨ft, ct', ht2⟩ := ihS _ _ _ _ _ _ _ _ _ ht
                          exact ⟨ft + 1, cc ||| ct', by simp only [evalStmt, hc, hsc, hz, ↓reduceIte, ht2]⟩
        | whileStmt cond body =>
            simp only [evalStmt] at h
            have ⟨fw, cw, hw⟩ := ihW _ _ _ _ _ _ _ _ _ _ _ h
            exact ⟨fw + 1, cw, by simp [evalStmt, hw]⟩
        | matchStmt scrut arms d =>
            simp only [evalStmt] at h
            cases hsc : evalExpr kind slices env mem scrut with
            | none => simp [hsc] at h
            | some ps =>
                obtain ⟨vs, cs⟩ := ps
                simp only [hsc] at h
                cases vs with
                | voidVal | structVal _ => simp at h
                | enumVal tag _ =>
                    simp only at h
                    cases harm : findArm arms tag with
                    | none =>
                        simp only [harm] at h
                        cases hd : evalStmt p1 f kind slices env mem d with
                        | none => simp [hd] at h
                        | some rd =>
                            obtain ⟨ed, md, cd, fld⟩ := rd
                            simp only [hd] at h
                            injection h with hp
                            obtain ⟨rfl, rfl, _, rfl⟩ : ed = e' ∧ md = m' ∧ (cs ||| cd ||| covMatchDefault) = c1 ∧ fld = fl := by
                              simpa using hp
                            have ⟨fd, cd', hd2⟩ := ihS _ _ _ _ _ _ _ _ _ hd
                            exact ⟨fd + 1, cs ||| cd' ||| covMatchDefault, by simp [evalStmt, hsc, harm, hd2]⟩
                    | some ab =>
                        simp only [harm] at h
                        cases hab : evalStmt p1 f kind slices env mem ab with
                        | none => simp [hab] at h
                        | some rab =>
                            obtain ⟨ea, ma, ca, fla⟩ := rab
                            simp only [hab] at h
                            injection h with hp
                            obtain ⟨rfl, rfl, _, rfl⟩ : ea = e' ∧ ma = m' ∧ (cs ||| ca ||| covMatch) = c1 ∧ fla = fl := by
                              simpa using hp
                            have ⟨fa, ca', hab2⟩ := ihS _ _ _ _ _ _ _ _ _ hab
                            exact ⟨fa + 1, cs ||| ca' ||| covMatch, by simp [evalStmt, hsc, harm, hab2]⟩
                | scalar b =>
                    simp only at h
                    cases harm : findArm arms b.toNat with
                    | none =>
                        simp only [harm] at h
                        cases hd : evalStmt p1 f kind slices env mem d with
                        | none => simp [hd] at h
                        | some rd =>
                            obtain ⟨ed, md, cd, fld⟩ := rd
                            simp only [hd] at h
                            injection h with hp
                            obtain ⟨rfl, rfl, _, rfl⟩ : ed = e' ∧ md = m' ∧ (cs ||| cd ||| covMatchDefault) = c1 ∧ fld = fl := by
                              simpa using hp
                            have ⟨fd, cd', hd2⟩ := ihS _ _ _ _ _ _ _ _ _ hd
                            exact ⟨fd + 1, cs ||| cd' ||| covMatchDefault, by simp [evalStmt, hsc, harm, hd2]⟩
                    | some ab =>
                        simp only [harm] at h
                        cases hab : evalStmt p1 f kind slices env mem ab with
                        | none => simp [hab] at h
                        | some rab =>
                            obtain ⟨ea, ma, ca, fla⟩ := rab
                            simp only [hab] at h
                            injection h with hp
                            obtain ⟨rfl, rfl, _, rfl⟩ : ea = e' ∧ ma = m' ∧ (cs ||| ca ||| covMatch) = c1 ∧ fla = fl := by
                              simpa using hp
                            have ⟨fa, ca', hab2⟩ := ihS _ _ _ _ _ _ _ _ _ hab
                            exact ⟨fa + 1, cs ||| ca' ||| covMatch, by simp [evalStmt, hsc, harm, hab2]⟩
        | catchBreak body onBreak =>
            simp only [evalStmt] at h
            cases hb : evalStmt p1 f kind slices env mem body with
            | none => simp [hb] at h
            | some rb =>
                obtain ⟨e1, m1, cb, flb⟩ := rb
                simp only [hb] at h
                have ⟨fb, cb', hb2⟩ := ihS _ _ _ _ _ _ _ _ _ hb
                cases flb with
                | normal =>
                    injection h with hp
                    obtain ⟨rfl, rfl, _, rfl⟩ : e1 = e' ∧ m1 = m' ∧ cb = c1 ∧ Flow.normal = fl := by
                      simpa using hp
                    exact ⟨fb + 1, cb', by simp [evalStmt, hb2]⟩
                | returnF v =>
                    injection h with hp
                    obtain ⟨rfl, rfl, _, rfl⟩ : e1 = e' ∧ m1 = m' ∧ cb = c1 ∧ Flow.returnF v = fl := by
                      simpa using hp
                    exact ⟨fb + 1, cb', by simp [evalStmt, hb2]⟩
                | breakF =>
                    simp only at h
                    cases ho : evalStmt p1 f kind slices e1 m1 onBreak with
                    | none => simp [ho] at h
                    | some ro =>
                        obtain ⟨e2, m2, co, flo⟩ := ro
                        simp only [ho] at h
                        injection h with hp
                        obtain ⟨rfl, rfl, _, rfl⟩ : e2 = e' ∧ m2 = m' ∧ (cb ||| co) = c1 ∧ flo = fl := by
                          simpa using hp
                        have ⟨fo, co', ho2⟩ := ihS _ _ _ _ _ _ _ _ _ ho
                        let fm := Nat.max fb fo
                        have hb2m := (rvsdg_evalStmt_fuel_mono p2 fb fm (Nat.le_max_left _ _)).1 _ _ _ _ _ _ hb2
                        have ho2m := (rvsdg_evalStmt_fuel_mono p2 fo fm (Nat.le_max_right _ _)).1 _ _ _ _ _ _ ho2
                        exact ⟨fm + 1, cb' ||| co', by simp [evalStmt, hb2m, ho2m]⟩
      · intro kind slices cnt env mem cond body e' m' c1 fl h
        simp only [evalWhile] at h
        cases hc : evalExpr kind slices env mem cond with
        | none => simp [hc] at h
        | some pc =>
            obtain ⟨vc, cc⟩ := pc
            simp only [hc] at h
            cases hsc : scalarOf vc with
            | none => simp [hsc] at h
            | some bc =>
                simp only [hsc] at h
                by_cases hz : bc = 0
                · simp only [hz, ↓reduceIte] at h
                  injection h with hp
                  obtain ⟨rfl, rfl, _, rfl⟩ : env = e' ∧ mem = m' ∧
                      (cc ||| (if cnt = 0 then covLoop0 else 0)) = c1 ∧ Flow.normal = fl := by
                    simpa using hp
                  exact ⟨1, cc ||| (if cnt = 0 then covLoop0 else 0), by simp [evalWhile, hc, hsc, hz]⟩
                · simp only [hz, ↓reduceIte] at h
                  cases hb : evalStmt p1 f kind slices env mem body with
                  | none => simp [hb] at h
                  | some rb =>
                      obtain ⟨e1, m1, cb, flb⟩ := rb
                      simp only [hb] at h
                      have ⟨fb, cb', hb2⟩ := ihS _ _ _ _ _ _ _ _ _ hb
                      cases flb with
                      | breakF =>
                          injection h with hp
                          obtain ⟨rfl, rfl, _, rfl⟩ : e1 = e' ∧ m1 = m' ∧ (cc ||| cb ||| loopCov cnt) = c1 ∧ Flow.normal = fl := by
                            simpa using hp
                          exact ⟨fb + 1, cc ||| cb' ||| loopCov cnt, by simp only [evalWhile, hc, hsc, hz, ↓reduceIte, hb2]⟩
                      | returnF v =>
                          injection h with hp
                          obtain ⟨rfl, rfl, _, rfl⟩ : e1 = e' ∧ m1 = m' ∧ (cc ||| cb ||| loopCov cnt) = c1 ∧ Flow.returnF v = fl := by
                            simpa using hp
                          exact ⟨fb + 1, cc ||| cb' ||| loopCov cnt, by simp only [evalWhile, hc, hsc, hz, ↓reduceIte, hb2]⟩
                      | normal =>
                          simp only at h
                          cases hw : evalWhile p1 f kind slices (cnt + 1) e1 m1 cond body with
                          | none => simp [hw] at h
                          | some rw1 =>
                              obtain ⟨e2, m2, cw, flw⟩ := rw1
                              simp only [hw] at h
                              injection h with hp
                              obtain ⟨rfl, rfl, _, rfl⟩ : e2 = e' ∧ m2 = m' ∧
                                  (cc ||| cb ||| cw ||| loopCov cnt) = c1 ∧ flw = fl := by
                                simpa using hp
                              have ⟨fw, cw', hw2⟩ := ihW _ _ _ _ _ _ _ _ _ _ _ hw
                              let fm := Nat.max fb fw
                              have hb2m := (rvsdg_evalStmt_fuel_mono p2 fb fm (Nat.le_max_left _ _)).1 _ _ _ _ _ _ hb2
                              have hw2m := (rvsdg_evalStmt_fuel_mono p2 fw fm (Nat.le_max_right _ _)).2 _ _ _ _ _ _ _ _ hw2
                              exact ⟨fm + 1, cc ||| cb' ||| cw' ||| loopCov cnt, by
                                simp only [evalWhile, hc, hsc, hz, ↓reduceIte, hb2m, hw2m]⟩

/-- Top-level program refinement theorem: refining any subset of function
    bodies in RVSDG form preserves `evalStep` for EVERY exported function,
    even across arbitrary inter-function calls and loops. -/
theorem progRefines_of_fnsBodyRefines {p1 p2 : CoreProg}
    (htab : p1.tableBytes = p2.tableBytes)
    (hfns : FnsBodyRefines p1.fns p2.fns) :
    ProgRefines p1 p2 := by
  refine ⟨htab, ?_⟩
  intro fnName mem fuel mem' c1 v h
  unfold evalStep at h ⊢
  rcases lookupFn_of_fnsBodyRefines (fn := fnName) hfns with ⟨hn1, _⟩ | ⟨f1, f2, hl1, hl2, hfr⟩
  · simp [lookupFn, hn1] at h
  · simp only [lookupFn, hl1] at h
    simp only [lookupFn, hl2]
    cases hb : evalStmt p1 fuel f1.kind f1.slices (envInit f1 []) mem f1.body with
    | none => simp [hb] at h
    | some rb =>
        obtain ⟨eb, mb, cb, flb⟩ := rb
        simp only [hb] at h
        have ⟨fp2, cb1, hb_p2⟩ := (evalStmt_of_fnsBodyRefines hfns fuel).1 _ _ _ _ _ _ _ _ _ hb
        have hbody_ref := hfr.2.2.2.2.2.2.2 (lowerProg p2) fp2 f1.kind
          f1.slices (envInit f1 []) mem eb mb cb1 flb
          (by simpa [evalRvsdgRegion, liftProg_lowerProg, liftRegion_lowerStmt] using hb_p2)
        obtain ⟨fb2, cb2, hb2⟩ := hbody_ref
        simp only [evalRvsdgRegion, liftProg_lowerProg, liftRegion_lowerStmt] at hb2
        have hinit : envInit f1 [] = envInit f2 [] := by
          simp [envInit, hfr.2.2.2.1, hfr.2.2.2.2.1]
        rw [hfr.2.1, hfr.2.2.2.2.2.1, hinit] at hb2
        cases flb with
        | returnF rv =>
            injection h with hp
            obtain ⟨rfl, _, rfl⟩ : mb = mem' ∧ cb = c1 ∧ rv = v := by simpa using hp
            exact ⟨fb2, cb2, by simp [hb2]⟩
        | normal =>
            injection h with hp
            obtain ⟨rfl, _, rfl⟩ : mb = mem' ∧ cb = c1 ∧ Val.voidVal = v := by simpa using hp
            exact ⟨fb2, cb2, by simp [hb2]⟩
        | breakF => simp at h

/-! ## 8. Pure Hot-Kernel Slice-Map and Slice-Reduce RVSDG Subgraphs -/

/-- Pure bounded-loop slice-map kernel over non-aliasing slices:
    for `i` in `0 .. count`, reads `src[i * elemSize]` (with type `ty`),
    applies pure value graph `elemExpr` (reading loop item via `itemVar`),
    and writes the result to `dst[i * elemSize]`. -/
structure SliceMapKernel where
  idxVar : String
  itemVar : String
  srcSeg : Segment
  dstSlice : SliceRef
  elemTy : Ty
  count : Nat
  elemExpr : RvsdgExpr
  deriving DecidableEq, Repr

def lowerSliceMap (k : SliceMapKernel) : RvsdgRegion :=
  let stride : BitVec 128 := BitVec.ofNat 128 k.elemTy.sizeOf
  let byteIdx : RvsdgExpr := .binop .i64 .mul (.var k.idxVar) (.lit .i64 stride)
  let init : RvsdgRegion := .assign k.idxVar (.lit .i64 0)
  let cond : RvsdgExpr := .binop .i64 .lt (.var k.idxVar) (.lit .i64 (BitVec.ofNat 128 k.count))
  let body : RvsdgRegion :=
    .seq (.assign k.itemVar (.loadE k.srcSeg byteIdx k.elemTy))
      (.seq (.store k.dstSlice byteIdx k.elemTy k.elemExpr)
        (.assign k.idxVar (.binop .i64 .add (.var k.idxVar) (.lit .i64 1))))
  .seq init (.theta cond body)

/-- Pure bounded-loop slice-reduce kernel over a non-aliasing slice:
    initializes `accVar := initExpr`, then for `i` in `0 .. count`,
    loads `src[i * elemSize]` into `itemVar` and updates `accVar := stepExpr`. -/
structure SliceReduceKernel where
  idxVar : String
  itemVar : String
  accVar : String
  srcSeg : Segment
  elemTy : Ty
  count : Nat
  initExpr : RvsdgExpr
  stepExpr : RvsdgExpr
  deriving DecidableEq, Repr

def lowerSliceReduce (k : SliceReduceKernel) : RvsdgRegion :=
  let stride : BitVec 128 := BitVec.ofNat 128 k.elemTy.sizeOf
  let byteIdx : RvsdgExpr := .binop .i64 .mul (.var k.idxVar) (.lit .i64 stride)
  let init : RvsdgRegion :=
    .seq (.assign k.accVar k.initExpr) (.assign k.idxVar (.lit .i64 0))
  let cond : RvsdgExpr := .binop .i64 .lt (.var k.idxVar) (.lit .i64 (BitVec.ofNat 128 k.count))
  let body : RvsdgRegion :=
    .seq (.assign k.itemVar (.loadE k.srcSeg byteIdx k.elemTy))
      (.seq (.assign k.accVar k.stepExpr)
        (.assign k.idxVar (.binop .i64 .add (.var k.idxVar) (.lit .i64 1))))
  .seq init (.theta cond body)

theorem evalRvsdgRegion_lowerSliceMap (prog : CoreProg) (fuel : Nat) (kind : FnKind)
    (slices : List SliceRef) (env : Env) (mem : Mem) (k : SliceMapKernel) :
    evalRvsdgRegion (lowerProg prog) fuel kind slices env mem (lowerSliceMap k) =
      evalStmt prog fuel kind slices env mem (liftRegion (lowerSliceMap k)) := by
  unfold evalRvsdgRegion
  rw [liftProg_lowerProg]

theorem evalRvsdgRegion_lowerSliceReduce (prog : CoreProg) (fuel : Nat) (kind : FnKind)
    (slices : List SliceRef) (env : Env) (mem : Mem) (k : SliceReduceKernel) :
    evalRvsdgRegion (lowerProg prog) fuel kind slices env mem (lowerSliceReduce k) =
      evalStmt prog fuel kind slices env mem (liftRegion (lowerSliceReduce k)) := by
  unfold evalRvsdgRegion
  rw [liftProg_lowerProg]

/-! ## 9. Expression & Region Paths + Linear-Time Patching & Soundness -/

/-- Path to a sub-expression inside an `RvsdgExpr`. -/
inductive ExprPathStep where
  | binL | binR | unA | loadIdx | laneL | laneR | castA | enumP
  deriving DecidableEq, Repr, Inhabited

abbrev ExprPath := List ExprPathStep

def getExprAt : RvsdgExpr → ExprPath → Option RvsdgExpr
  | e, [] => some e
  | .binop _ _ a _, .binL :: ps => getExprAt a ps
  | .binop _ _ _ b, .binR :: ps => getExprAt b ps
  | .unop _ _ a, .unA :: ps => getExprAt a ps
  | .loadE _ idx _, .loadIdx :: ps => getExprAt idx ps
  | .laneE _ a _, .laneL :: ps => getExprAt a ps
  | .laneE _ _ b, .laneR :: ps => getExprAt b ps
  | .castE _ a, .castA :: ps => getExprAt a ps
  | .enumMk _ _ p, .enumP :: ps => getExprAt p ps
  | _, _ => none

def setExprAt : RvsdgExpr → ExprPath → RvsdgExpr → Option RvsdgExpr
  | _, [], eNew => some eNew
  | .binop ty op a b, .binL :: ps, eNew => (setExprAt a ps eNew).map (fun a' => .binop ty op a' b)
  | .binop ty op a b, .binR :: ps, eNew => (setExprAt b ps eNew).map (fun b' => .binop ty op a b')
  | .unop ty op a, .unA :: ps, eNew => (setExprAt a ps eNew).map (fun a' => .unop ty op a')
  | .loadE seg idx ty, .loadIdx :: ps, eNew => (setExprAt idx ps eNew).map (fun i' => .loadE seg i' ty)
  | .laneE op a b, .laneL :: ps, eNew => (setExprAt a ps eNew).map (fun a' => .laneE op a' b)
  | .laneE op a b, .laneR :: ps, eNew => (setExprAt b ps eNew).map (fun b' => .laneE op a b')
  | .castE ty a, .castA :: ps, eNew => (setExprAt a ps eNew).map (fun a' => .castE ty a')
  | .enumMk ty tag p, .enumP :: ps, eNew => (setExprAt p ps eNew).map (fun p' => .enumMk ty tag p')
  | _, _, _ => none

theorem setExprAt_sound : ∀ (e : RvsdgExpr) (path : ExprPath) (oldE newE e' : RvsdgExpr),
    getExprAt e path = some oldE →
    setExprAt e path newE = some e' →
    ExprRefines oldE newE →
    ExprRefines e e'
  | e, [], oldE, newE, e', hg, hs, href => by
      simp [getExprAt] at hg; subst hg
      simp [setExprAt] at hs; subst hs
      exact href
  | .binop ty op a b, .binL :: ps, oldE, newE, e', hg, hs, href => by
      simp only [getExprAt] at hg
      simp only [setExprAt] at hs
      cases hsa : setExprAt a ps newE with
      | none => simp [hsa] at hs
      | some a' =>
          simp only [hsa, Option.map_some, Option.some.injEq] at hs
          subst hs
          exact exprRefines_binop (setExprAt_sound a ps oldE newE a' hg hsa href) (exprRefines_refl b)
  | .binop ty op a b, .binR :: ps, oldE, newE, e', hg, hs, href => by
      simp only [getExprAt] at hg
      simp only [setExprAt] at hs
      cases hsb : setExprAt b ps newE with
      | none => simp [hsb] at hs
      | some b' =>
          simp only [hsb, Option.map_some, Option.some.injEq] at hs
          subst hs
          exact exprRefines_binop (exprRefines_refl a) (setExprAt_sound b ps oldE newE b' hg hsb href)
  | .unop ty op a, .unA :: ps, oldE, newE, e', hg, hs, href => by
      simp only [getExprAt] at hg
      simp only [setExprAt] at hs
      cases hsa : setExprAt a ps newE with
      | none => simp [hsa] at hs
      | some a' =>
          simp only [hsa, Option.map_some, Option.some.injEq] at hs
          subst hs
          exact exprRefines_unop (setExprAt_sound a ps oldE newE a' hg hsa href)
  | .loadE seg idx ty, .loadIdx :: ps, oldE, newE, e', hg, hs, href => by
      simp only [getExprAt] at hg
      simp only [setExprAt] at hs
      cases hsi : setExprAt idx ps newE with
      | none => simp [hsi] at hs
      | some i' =>
          simp only [hsi, Option.map_some, Option.some.injEq] at hs
          subst hs
          exact exprRefines_loadE (setExprAt_sound idx ps oldE newE i' hg hsi href)
  | .laneE op a b, .laneL :: ps, oldE, newE, e', hg, hs, href => by
      simp only [getExprAt] at hg
      simp only [setExprAt] at hs
      cases hsa : setExprAt a ps newE with
      | none => simp [hsa] at hs
      | some a' =>
          simp only [hsa, Option.map_some, Option.some.injEq] at hs
          subst hs
          exact exprRefines_laneE (setExprAt_sound a ps oldE newE a' hg hsa href) (exprRefines_refl b)
  | .laneE op a b, .laneR :: ps, oldE, newE, e', hg, hs, href => by
      simp only [getExprAt] at hg
      simp only [setExprAt] at hs
      cases hsb : setExprAt b ps newE with
      | none => simp [hsb] at hs
      | some b' =>
          simp only [hsb, Option.map_some, Option.some.injEq] at hs
          subst hs
          exact exprRefines_laneE (exprRefines_refl a) (setExprAt_sound b ps oldE newE b' hg hsb href)
  | .castE ty a, .castA :: ps, oldE, newE, e', hg, hs, href => by
      simp only [getExprAt] at hg
      simp only [setExprAt] at hs
      cases hsa : setExprAt a ps newE with
      | none => simp [hsa] at hs
      | some a' =>
          simp only [hsa, Option.map_some, Option.some.injEq] at hs
          subst hs
          exact exprRefines_castE (setExprAt_sound a ps oldE newE a' hg hsa href)
  | .enumMk ty tag p, .enumP :: ps, oldE, newE, e', hg, hs, href => by
      simp only [getExprAt] at hg
      simp only [setExprAt] at hs
      cases hsp : setExprAt p ps newE with
      | none => simp [hsp] at hs
      | some p' =>
          simp only [hsp, Option.map_some, Option.some.injEq] at hs
          subst hs
          exact exprRefines_enumMk (setExprAt_sound p ps oldE newE p' hg hsp href)
  | .lit _ _, _ :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .var _, _ :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .sizeOfE _, _ :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .alignOfE _, _ :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .offsetOfE _ _, _ :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .structMk _ _, _ :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .binop _ _ _ _, .unA :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .binop _ _ _ _, .loadIdx :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .binop _ _ _ _, .laneL :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .binop _ _ _ _, .laneR :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .binop _ _ _ _, .castA :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .binop _ _ _ _, .enumP :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .unop _ _ _, .binL :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .unop _ _ _, .binR :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .unop _ _ _, .loadIdx :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .unop _ _ _, .laneL :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .unop _ _ _, .laneR :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .unop _ _ _, .castA :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .unop _ _ _, .enumP :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .loadE _ _ _, .binL :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .loadE _ _ _, .binR :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .loadE _ _ _, .unA :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .loadE _ _ _, .laneL :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .loadE _ _ _, .laneR :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .loadE _ _ _, .castA :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .loadE _ _ _, .enumP :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .laneE _ _ _, .binL :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .laneE _ _ _, .binR :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .laneE _ _ _, .unA :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .laneE _ _ _, .loadIdx :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .laneE _ _ _, .castA :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .laneE _ _ _, .enumP :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .castE _ _, .binL :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .castE _ _, .binR :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .castE _ _, .unA :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .castE _ _, .loadIdx :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .castE _ _, .laneL :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .castE _ _, .laneR :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .castE _ _, .enumP :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .enumMk _ _ _, .binL :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .enumMk _ _ _, .binR :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .enumMk _ _ _, .unA :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .enumMk _ _ _, .loadIdx :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .enumMk _ _ _, .laneL :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .enumMk _ _ _, .laneR :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg
  | .enumMk _ _ _, .castA :: _, _, _, _, hg, _, _ => by simp [getExprAt] at hg

/-- Path to a sub-region inside an `RvsdgRegion`. -/
inductive RegionPathStep where
  | seqL | seqR | gammaT | gammaE | thetaB | switchDef | catchB | catchO
  deriving DecidableEq, Repr, Inhabited

abbrev RegionPath := List RegionPathStep

def getRegionAt : RvsdgRegion → RegionPath → Option RvsdgRegion
  | r, [] => some r
  | .seq a _, .seqL :: ps => getRegionAt a ps
  | .seq _ b, .seqR :: ps => getRegionAt b ps
  | .gamma _ t _, .gammaT :: ps => getRegionAt t ps
  | .gamma _ _ e, .gammaE :: ps => getRegionAt e ps
  | .theta _ b, .thetaB :: ps => getRegionAt b ps
  | .switch _ _ d, .switchDef :: ps => getRegionAt d ps
  | .catchBreak b _, .catchB :: ps => getRegionAt b ps
  | .catchBreak _ o, .catchO :: ps => getRegionAt o ps
  | _, _ => none

def setRegionAt : RvsdgRegion → RegionPath → RvsdgRegion → Option RvsdgRegion
  | _, [], rNew => some rNew
  | .seq a b, .seqL :: ps, rNew => (setRegionAt a ps rNew).map (fun a' => .seq a' b)
  | .seq a b, .seqR :: ps, rNew => (setRegionAt b ps rNew).map (fun b' => .seq a b')
  | .gamma c t e, .gammaT :: ps, rNew => (setRegionAt t ps rNew).map (fun t' => .gamma c t' e)
  | .gamma c t e, .gammaE :: ps, rNew => (setRegionAt e ps rNew).map (fun e' => .gamma c t e')
  | .theta c b, .thetaB :: ps, rNew => (setRegionAt b ps rNew).map (fun b' => .theta c b')
  | .switch sc arms d, .switchDef :: ps, rNew => (setRegionAt d ps rNew).map (fun d' => .switch sc arms d')
  | .catchBreak b o, .catchB :: ps, rNew => (setRegionAt b ps rNew).map (fun b' => .catchBreak b' o)
  | .catchBreak b o, .catchO :: ps, rNew => (setRegionAt o ps rNew).map (fun o' => .catchBreak b o')
  | _, _, _ => none

theorem setRegionAt_sound : ∀ (r : RvsdgRegion) (path : RegionPath) (oldR newR r' : RvsdgRegion),
    getRegionAt r path = some oldR →
    setRegionAt r path newR = some r' →
    RegionRefines oldR newR →
    RegionRefines r r'
  | r, [], oldR, newR, r', hg, hs, href => by
      simp [getRegionAt] at hg; subst hg
      simp [setRegionAt] at hs; subst hs
      exact href
  | .seq a b, .seqL :: ps, oldR, newR, r', hg, hs, href => by
      simp only [getRegionAt] at hg; simp only [setRegionAt] at hs
      cases h : setRegionAt a ps newR with
      | none => simp [h] at hs
      | some a' =>
          simp only [h, Option.map_some, Option.some.injEq] at hs; subst hs
          exact regionRefines_seq (setRegionAt_sound a ps oldR newR a' hg h href) (regionRefines_refl b)
  | .seq a b, .seqR :: ps, oldR, newR, r', hg, hs, href => by
      simp only [getRegionAt] at hg; simp only [setRegionAt] at hs
      cases h : setRegionAt b ps newR with
      | none => simp [h] at hs
      | some b' =>
          simp only [h, Option.map_some, Option.some.injEq] at hs; subst hs
          exact regionRefines_seq (regionRefines_refl a) (setRegionAt_sound b ps oldR newR b' hg h href)
  | .gamma c t e, .gammaT :: ps, oldR, newR, r', hg, hs, href => by
      simp only [getRegionAt] at hg; simp only [setRegionAt] at hs
      cases h : setRegionAt t ps newR with
      | none => simp [h] at hs
      | some t' =>
          simp only [h, Option.map_some, Option.some.injEq] at hs; subst hs
          exact regionRefines_gamma (exprRefines_refl c) (setRegionAt_sound t ps oldR newR t' hg h href) (regionRefines_refl e)
  | .gamma c t e, .gammaE :: ps, oldR, newR, r', hg, hs, href => by
      simp only [getRegionAt] at hg; simp only [setRegionAt] at hs
      cases h : setRegionAt e ps newR with
      | none => simp [h] at hs
      | some e' =>
          simp only [h, Option.map_some, Option.some.injEq] at hs; subst hs
          exact regionRefines_gamma (exprRefines_refl c) (regionRefines_refl t) (setRegionAt_sound e ps oldR newR e' hg h href)
  | .theta c b, .thetaB :: ps, oldR, newR, r', hg, hs, href => by
      simp only [getRegionAt] at hg; simp only [setRegionAt] at hs
      cases h : setRegionAt b ps newR with
      | none => simp [h] at hs
      | some b' =>
          simp only [h, Option.map_some, Option.some.injEq] at hs; subst hs
          exact regionRefines_theta (exprRefines_refl c) (setRegionAt_sound b ps oldR newR b' hg h href)
  | .switch sc arms d, .switchDef :: ps, oldR, newR, r', hg, hs, href => by
      simp only [getRegionAt] at hg; simp only [setRegionAt] at hs
      cases h : setRegionAt d ps newR with
      | none => simp [h] at hs
      | some d' =>
          simp only [h, Option.map_some, Option.some.injEq] at hs; subst hs
          exact regionRefines_switch (exprRefines_refl sc) (armListRefines_refl arms) (setRegionAt_sound d ps oldR newR d' hg h href)
  | .catchBreak b o, .catchB :: ps, oldR, newR, r', hg, hs, href => by
      simp only [getRegionAt] at hg; simp only [setRegionAt] at hs
      cases h : setRegionAt b ps newR with
      | none => simp [h] at hs
      | some b' =>
          simp only [h, Option.map_some, Option.some.injEq] at hs; subst hs
          exact regionRefines_catchBreak (setRegionAt_sound b ps oldR newR b' hg h href) (regionRefines_refl o)
  | .catchBreak b o, .catchO :: ps, oldR, newR, r', hg, hs, href => by
      simp only [getRegionAt] at hg; simp only [setRegionAt] at hs
      cases h : setRegionAt o ps newR with
      | none => simp [h] at hs
      | some o' =>
          simp only [h, Option.map_some, Option.some.injEq] at hs; subst hs
          exact regionRefines_catchBreak (regionRefines_refl b) (setRegionAt_sound o ps oldR newR o' hg h href)
  | .noop, _ :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .assign _ _, _ :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .store _ _ _ _, _ :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .call _ _ _, _ :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .assignComptime _ _ _, _ :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .comptimeFor _ _ _ _, _ :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .bakeLut _ _, _ :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .brk, _ :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .ret _, _ :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .seq _ _, .gammaT :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .seq _ _, .gammaE :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .seq _ _, .thetaB :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .seq _ _, .switchDef :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .seq _ _, .catchB :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .seq _ _, .catchO :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .gamma _ _ _, .seqL :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .gamma _ _ _, .seqR :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .gamma _ _ _, .thetaB :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .gamma _ _ _, .switchDef :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .gamma _ _ _, .catchB :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .gamma _ _ _, .catchO :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .theta _ _, .seqL :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .theta _ _, .seqR :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .theta _ _, .gammaT :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .theta _ _, .gammaE :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .theta _ _, .switchDef :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .theta _ _, .catchB :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .theta _ _, .catchO :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .switch _ _ _, .seqL :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .switch _ _ _, .seqR :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .switch _ _ _, .gammaT :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .switch _ _ _, .gammaE :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .switch _ _ _, .thetaB :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .switch _ _ _, .catchB :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .switch _ _ _, .catchO :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .catchBreak _ _, .seqL :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .catchBreak _ _, .seqR :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .catchBreak _ _, .gammaT :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .catchBreak _ _, .gammaE :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .catchBreak _ _, .thetaB :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg
  | .catchBreak _ _, .switchDef :: _, _, _, _, hg, _, _ => by simp [getRegionAt] at hg

/-- Select an expression slot on an `RvsdgRegion` node (`0` = primary expr,
    `1` = `store` value expr). -/
def getRegionExprSlot : RvsdgRegion → Nat → Option RvsdgExpr
  | .assign _ e, 0 => some e
  | .store _ idx _ _, 0 => some idx
  | .store _ _ _ e, 1 => some e
  | .gamma c _ _, 0 => some c
  | .theta c _, 0 => some c
  | .switch sc _ _, 0 => some sc
  | .ret e, 0 => some e
  | _, _ => none

def setRegionExprSlot : RvsdgRegion → Nat → RvsdgExpr → Option RvsdgRegion
  | .assign nm _, 0, e' => some (.assign nm e')
  | .store sl _ ty e, 0, idx' => some (.store sl idx' ty e)
  | .store sl idx ty _, 1, e' => some (.store sl idx ty e')
  | .gamma _ t e, 0, c' => some (.gamma c' t e)
  | .theta _ b, 0, c' => some (.theta c' b)
  | .switch _ arms d, 0, sc' => some (.switch sc' arms d)
  | .ret _, 0, e' => some (.ret e')
  | _, _, _ => none

theorem setRegionExprSlot_sound (r : RvsdgRegion) (slot : Nat) (oldE newE : RvsdgExpr) (r' : RvsdgRegion)
    (hg : getRegionExprSlot r slot = some oldE)
    (hs : setRegionExprSlot r slot newE = some r')
    (href : ExprRefines oldE newE) :
    RegionRefines r r' := by
  cases r <;> cases slot with
  | zero =>
      simp only [getRegionExprSlot] at hg
      simp only [setRegionExprSlot] at hs
      first
      | contradiction
      | (injection hg with h1; subst h1; injection hs with h2; subst h2;
         first
         | exact regionRefines_assign href
         | exact regionRefines_store href (exprRefines_refl _)
         | exact regionRefines_gamma href (regionRefines_refl _) (regionRefines_refl _)
         | exact regionRefines_theta href (regionRefines_refl _)
         | exact regionRefines_switch href (armListRefines_refl _) (regionRefines_refl _)
         | exact regionRefines_ret href)
  | succ k =>
      cases k with
      | zero =>
          simp only [getRegionExprSlot] at hg
          simp only [setRegionExprSlot] at hs
          first
          | contradiction
          | (injection hg with h1; subst h1; injection hs with h2; subst h2;
             exact regionRefines_store (exprRefines_refl _) href)
      | succ _ =>
          simp [getRegionExprSlot] at hg

/-! ## 10. Hot-Kernel Purity, Read/Write Footprints & Independence Analysis -/

mutual
def rvsdgExprReadsVars : RvsdgExpr → List String
  | .var nm => [nm]
  | .binop _ _ a b => rvsdgExprReadsVars a ++ rvsdgExprReadsVars b
  | .unop _ _ a => rvsdgExprReadsVars a
  | .loadE _ idx _ => rvsdgExprReadsVars idx
  | .laneE _ a b => rvsdgExprReadsVars a ++ rvsdgExprReadsVars b
  | .castE _ a => rvsdgExprReadsVars a
  | .enumMk _ _ p => rvsdgExprReadsVars p
  | .structMk _ fs => rvsdgExprListReadsVars fs
  | _ => []

def rvsdgExprListReadsVars : RvsdgExprList → List String
  | .nil => []
  | .cons hd tl => rvsdgExprReadsVars hd ++ rvsdgExprListReadsVars tl
end

mutual
def rvsdgExprReadsSegs : RvsdgExpr → List Segment
  | .loadE seg idx _ => seg :: rvsdgExprReadsSegs idx
  | .binop _ _ a b => rvsdgExprReadsSegs a ++ rvsdgExprReadsSegs b
  | .unop _ _ a => rvsdgExprReadsSegs a
  | .laneE _ a b => rvsdgExprReadsSegs a ++ rvsdgExprReadsSegs b
  | .castE _ a => rvsdgExprReadsSegs a
  | .enumMk _ _ p => rvsdgExprReadsSegs p
  | .structMk _ fs => rvsdgExprListReadsSegs fs
  | _ => []

def rvsdgExprListReadsSegs : RvsdgExprList → List Segment
  | .nil => []
  | .cons hd tl => rvsdgExprReadsSegs hd ++ rvsdgExprListReadsSegs tl
end

mutual
def regionReadsVars : RvsdgRegion → List String
  | .noop | .brk => []
  | .seq a b => regionReadsVars a ++ regionReadsVars b
  | .assign _ e => rvsdgExprReadsVars e
  | .store _ idx _ e => rvsdgExprReadsVars idx ++ rvsdgExprReadsVars e
  | .call _ args _ => rvsdgExprListReadsVars args
  | .assignComptime _ _ args => rvsdgExprListReadsVars args
  | .comptimeFor _ _ _ b => regionReadsVars b
  | .bakeLut _ vs => rvsdgExprListReadsVars vs
  | .gamma c t e => rvsdgExprReadsVars c ++ regionReadsVars t ++ regionReadsVars e
  | .theta c b => rvsdgExprReadsVars c ++ regionReadsVars b
  | .switch sc arms d => rvsdgExprReadsVars sc ++ armsReadsVars arms ++ regionReadsVars d
  | .catchBreak b ob => regionReadsVars b ++ regionReadsVars ob
  | .ret e => rvsdgExprReadsVars e

def armsReadsVars : RvsdgArmList → List String
  | .nil => []
  | .cons _ b rest => regionReadsVars b ++ armsReadsVars rest
end

mutual
def regionWritesVars : RvsdgRegion → List String
  | .noop | .brk | .ret _ | .store _ _ _ _ | .bakeLut _ _ => []
  | .seq a b => regionWritesVars a ++ regionWritesVars b
  | .assign nm _ => [nm]
  | .call _ _ res => [res]
  | .assignComptime nm _ _ => [nm]
  | .comptimeFor v _ _ b => v :: regionWritesVars b
  | .gamma _ t e => regionWritesVars t ++ regionWritesVars e
  | .theta _ b => regionWritesVars b
  | .switch _ arms d => armsWritesVars arms ++ regionWritesVars d
  | .catchBreak b ob => regionWritesVars b ++ regionWritesVars ob

def armsWritesVars : RvsdgArmList → List String
  | .nil => []
  | .cons _ b rest => regionWritesVars b ++ armsWritesVars rest
end

mutual
def regionReadsSegs : RvsdgRegion → List Segment
  | .noop | .brk => []
  | .seq a b => regionReadsSegs a ++ regionReadsSegs b
  | .assign _ e => rvsdgExprReadsSegs e
  | .store _ idx _ e => rvsdgExprReadsSegs idx ++ rvsdgExprReadsSegs e
  | .call _ args _ => rvsdgExprListReadsSegs args
  | .assignComptime _ _ args => rvsdgExprListReadsSegs args
  | .comptimeFor _ _ _ b => regionReadsSegs b
  | .bakeLut _ vs => rvsdgExprListReadsSegs vs
  | .gamma c t e => rvsdgExprReadsSegs c ++ regionReadsSegs t ++ regionReadsSegs e
  | .theta c b => rvsdgExprReadsSegs c ++ regionReadsSegs b
  | .switch sc arms d => rvsdgExprReadsSegs sc ++ armsReadsSegs arms ++ regionReadsSegs d
  | .catchBreak b ob => regionReadsSegs b ++ regionReadsSegs ob
  | .ret e => rvsdgExprReadsSegs e

def armsReadsSegs : RvsdgArmList → List Segment
  | .nil => []
  | .cons _ b rest => regionReadsSegs b ++ armsReadsSegs rest
end

mutual
def regionWritesSegs : RvsdgRegion → List Segment
  | .noop | .brk | .ret _ | .assign _ _ | .assignComptime _ _ _ | .bakeLut _ _ => []
  | .seq a b => regionWritesSegs a ++ regionWritesSegs b
  | .store sl _ _ _ => [sl.seg]
  | .call _ _ _ => allSegments
  | .comptimeFor _ _ _ b => regionWritesSegs b
  | .gamma _ t e => regionWritesSegs t ++ regionWritesSegs e
  | .theta _ b => regionWritesSegs b
  | .switch _ arms d => armsWritesSegs arms ++ regionWritesSegs d
  | .catchBreak b ob => regionWritesSegs b ++ regionWritesSegs ob

def armsWritesSegs : RvsdgArmList → List Segment
  | .nil => []
  | .cons _ b rest => regionWritesSegs b ++ armsWritesSegs rest
end

def listsDisjoint [BEq α] (a b : List α) : Bool :=
  a.all (fun x => !b.contains x)

/-- Two RVSDG regions are data-independent iff neither writes any variable or
    memory segment read or written by the other. -/
def regionsIndependent (r1 r2 : RvsdgRegion) : Bool :=
  listsDisjoint (regionWritesVars r1) (regionReadsVars r2) &&
  listsDisjoint (regionWritesVars r1) (regionWritesVars r2) &&
  listsDisjoint (regionWritesVars r2) (regionReadsVars r1) &&
  listsDisjoint (regionWritesSegs r1) (regionReadsSegs r2) &&
  listsDisjoint (regionWritesSegs r1) (regionWritesSegs r2) &&
  listsDisjoint (regionWritesSegs r2) (regionReadsSegs r1)

/-! ### Frame lemmas for unused variable and unused segment updates -/

theorem envLookup_envSet_ne (env : Env) (x y : String) (v : Val) (hne : x ≠ y) :
    envLookup (envSet env x v) y = envLookup env y := by
  unfold envSet envLookup
  simp only [List.find?]
  have hbeq : (x == y) = false := beq_eq_false_iff_ne.mpr hne
  simp [hbeq]

theorem envLookup_envSet_self (env : Env) (x : String) (v : Val) :
    envLookup (envSet env x v) x = some v := by
  unfold envSet envLookup
  simp [List.find?]

theorem envSet_overwrite_eq (env : Env) (x : String) (v1 v2 : Val) :
    ∀ y, envLookup (envSet (envSet env x v1) x v2) y = envLookup (envSet env x v2) y := by
  intro y
  by_cases h : x = y
  · subst h; simp [envLookup_envSet_self]
  · simp [envLookup_envSet_ne _ _ _ _ h]

theorem envSet_comm_lookup (env : Env) (x y : String) (vx vy : Val) (hne : x ≠ y) :
    ∀ z, envLookup (envSet (envSet env x vx) y vy) z =
         envLookup (envSet (envSet env y vy) x vx) z := by
  intro z
  by_cases hxz : x = z
  · subst hxz
    have hyx : y ≠ x := Ne.symm hne
    rw [envLookup_envSet_ne _ _ _ _ hyx, envLookup_envSet_self, envLookup_envSet_self]
  · by_cases hyz : y = z
    · subst hyz
      rw [envLookup_envSet_self, envLookup_envSet_ne _ _ _ _ hne, envLookup_envSet_self]
    · rw [envLookup_envSet_ne _ _ _ _ hyz, envLookup_envSet_ne _ _ _ _ hxz,
          envLookup_envSet_ne _ _ _ _ hxz, envLookup_envSet_ne _ _ _ _ hyz]

mutual
theorem evalExpr_env_ext (kind : FnKind) (slices : List SliceRef) (env1 env2 : Env) (mem : Mem)
    (e : RvsdgExpr)
    (heq : ∀ x, x ∈ rvsdgExprReadsVars e → envLookup env1 x = envLookup env2 x) :
    evalRvsdgExpr kind slices env1 mem e = evalRvsdgExpr kind slices env2 mem e := by
  cases e with
  | lit _ _ | sizeOfE _ | alignOfE _ | offsetOfE _ _ => rfl
  | var nm =>
      simp only [evalRvsdgExpr, liftExpr, evalExpr]
      rw [heq nm (by simp [rvsdgExprReadsVars])]
  | binop ty op a b =>
      simp only [evalRvsdgExpr, liftExpr, evalExpr]
      have ha := evalExpr_env_ext kind slices env1 env2 mem a
        (fun x hx => heq x (by simp [rvsdgExprReadsVars, hx]))
      have hb := evalExpr_env_ext kind slices env1 env2 mem b
        (fun x hx => heq x (by simp [rvsdgExprReadsVars, hx]))
      simp only [evalRvsdgExpr] at ha hb
      rw [ha, hb]
  | unop ty op a =>
      simp only [evalRvsdgExpr, liftExpr, evalExpr]
      have ha := evalExpr_env_ext kind slices env1 env2 mem a
        (fun x hx => heq x (by simp [rvsdgExprReadsVars, hx]))
      simp only [evalRvsdgExpr] at ha
      rw [ha]
  | loadE seg idx ty =>
      simp only [evalRvsdgExpr, liftExpr, evalExpr]
      have hi := evalExpr_env_ext kind slices env1 env2 mem idx
        (fun x hx => heq x (by simp [rvsdgExprReadsVars, hx]))
      simp only [evalRvsdgExpr] at hi
      rw [hi]
  | laneE op a b =>
      simp only [evalRvsdgExpr, liftExpr, evalExpr]
      have ha := evalExpr_env_ext kind slices env1 env2 mem a
        (fun x hx => heq x (by simp [rvsdgExprReadsVars, hx]))
      have hb := evalExpr_env_ext kind slices env1 env2 mem b
        (fun x hx => heq x (by simp [rvsdgExprReadsVars, hx]))
      simp only [evalRvsdgExpr] at ha hb
      rw [ha, hb]
  | castE ty a =>
      simp only [evalRvsdgExpr, liftExpr, evalExpr]
      have ha := evalExpr_env_ext kind slices env1 env2 mem a
        (fun x hx => heq x (by simp [rvsdgExprReadsVars, hx]))
      simp only [evalRvsdgExpr] at ha
      rw [ha]
  | enumMk ty tag p =>
      simp only [evalRvsdgExpr, liftExpr, evalExpr]
      have hp := evalExpr_env_ext kind slices env1 env2 mem p
        (fun x hx => heq x (by simp [rvsdgExprReadsVars, hx]))
      simp only [evalRvsdgExpr] at hp
      rw [hp]
  | structMk ty fs =>
      simp only [evalRvsdgExpr, liftExpr, evalExpr]
      have hfs := evalExprList_env_ext kind slices env1 env2 mem fs
        (fun x hx => heq x (by simp [rvsdgExprReadsVars, hx]))
      simp only [evalRvsdgExprList] at hfs
      rw [hfs]

theorem evalExprList_env_ext (kind : FnKind) (slices : List SliceRef) (env1 env2 : Env) (mem : Mem)
    (es : RvsdgExprList)
    (heq : ∀ x, x ∈ rvsdgExprListReadsVars es → envLookup env1 x = envLookup env2 x) :
    evalRvsdgExprList kind slices env1 mem es = evalRvsdgExprList kind slices env2 mem es := by
  cases es with
  | nil => rfl
  | cons hd tl =>
      simp only [evalRvsdgExprList, liftExprList, evalExprList]
      have hh := evalExpr_env_ext kind slices env1 env2 mem hd
        (fun x hx => heq x (by simp [rvsdgExprListReadsVars, hx]))
      have ht := evalExprList_env_ext kind slices env1 env2 mem tl
        (fun x hx => heq x (by simp [rvsdgExprListReadsVars, hx]))
      simp only [evalRvsdgExpr] at hh
      simp only [evalRvsdgExprList] at ht
      rw [hh, ht]
end

theorem evalExpr_envSet_unused (kind : FnKind) (slices : List SliceRef) (env : Env) (mem : Mem)
    (x : String) (v : Val) (e : RvsdgExpr)
    (hnot : x ∉ rvsdgExprReadsVars e) :
    evalRvsdgExpr kind slices (envSet env x v) mem e = evalRvsdgExpr kind slices env mem e := by
  apply evalExpr_env_ext
  intro y hy
  have hne : x ≠ y := fun h => hnot (h ▸ hy)
  exact envLookup_envSet_ne env x y v hne

mutual
theorem evalExpr_mem_ext (kind : FnKind) (slices : List SliceRef) (env : Env) (m1 m2 : Mem)
    (e : RvsdgExpr)
    (heq : ∀ s, s ∈ rvsdgExprReadsSegs e → getSeg m1 s = getSeg m2 s) :
    evalRvsdgExpr kind slices env m1 e = evalRvsdgExpr kind slices env m2 e := by
  cases e with
  | lit _ _ | var _ | sizeOfE _ | alignOfE _ | offsetOfE _ _ => rfl
  | binop ty op a b =>
      simp only [evalRvsdgExpr, liftExpr, evalExpr]
      have ha := evalExpr_mem_ext kind slices env m1 m2 a
        (fun s hs => heq s (by simp [rvsdgExprReadsSegs, hs]))
      have hb := evalExpr_mem_ext kind slices env m1 m2 b
        (fun s hs => heq s (by simp [rvsdgExprReadsSegs, hs]))
      simp only [evalRvsdgExpr] at ha hb
      rw [ha, hb]
  | unop ty op a =>
      simp only [evalRvsdgExpr, liftExpr, evalExpr]
      have ha := evalExpr_mem_ext kind slices env m1 m2 a
        (fun s hs => heq s (by simp [rvsdgExprReadsSegs, hs]))
      simp only [evalRvsdgExpr] at ha
      rw [ha]
  | loadE seg idx ty =>
      simp only [evalRvsdgExpr, liftExpr, evalExpr]
      have hi := evalExpr_mem_ext kind slices env m1 m2 idx
        (fun s hs => heq s (by simp [rvsdgExprReadsSegs, hs]))
      simp only [evalRvsdgExpr] at hi
      rw [hi]
      have hseg : getSeg m1 seg = getSeg m2 seg := heq seg (by simp [rvsdgExprReadsSegs])
      simp only [loadBytes, SliceRef.inBounds, hseg]
      rfl
  | laneE op a b =>
      simp only [evalRvsdgExpr, liftExpr, evalExpr]
      have ha := evalExpr_mem_ext kind slices env m1 m2 a
        (fun s hs => heq s (by simp [rvsdgExprReadsSegs, hs]))
      have hb := evalExpr_mem_ext kind slices env m1 m2 b
        (fun s hs => heq s (by simp [rvsdgExprReadsSegs, hs]))
      simp only [evalRvsdgExpr] at ha hb
      rw [ha, hb]
  | castE ty a =>
      simp only [evalRvsdgExpr, liftExpr, evalExpr]
      have ha := evalExpr_mem_ext kind slices env m1 m2 a
        (fun s hs => heq s (by simp [rvsdgExprReadsSegs, hs]))
      simp only [evalRvsdgExpr] at ha
      rw [ha]
  | enumMk ty tag p =>
      simp only [evalRvsdgExpr, liftExpr, evalExpr]
      have hp := evalExpr_mem_ext kind slices env m1 m2 p
        (fun s hs => heq s (by simp [rvsdgExprReadsSegs, hs]))
      simp only [evalRvsdgExpr] at hp
      rw [hp]
  | structMk ty fs =>
      simp only [evalRvsdgExpr, liftExpr, evalExpr]
      have hfs := evalExprList_mem_ext kind slices env m1 m2 fs
        (fun s hs => heq s (by simp [rvsdgExprReadsSegs, hs]))
      simp only [evalRvsdgExprList] at hfs
      rw [hfs]

theorem evalExprList_mem_ext (kind : FnKind) (slices : List SliceRef) (env : Env) (m1 m2 : Mem)
    (es : RvsdgExprList)
    (heq : ∀ s, s ∈ rvsdgExprListReadsSegs es → getSeg m1 s = getSeg m2 s) :
    evalRvsdgExprList kind slices env m1 es = evalRvsdgExprList kind slices env m2 es := by
  cases es with
  | nil => rfl
  | cons hd tl =>
      simp only [evalRvsdgExprList, liftExprList, evalExprList]
      have hh := evalExpr_mem_ext kind slices env m1 m2 hd
        (fun s hs => heq s (by simp [rvsdgExprListReadsSegs, hs]))
      have ht := evalExprList_mem_ext kind slices env m1 m2 tl
        (fun s hs => heq s (by simp [rvsdgExprListReadsSegs, hs]))
      simp only [evalRvsdgExpr] at hh
      simp only [evalRvsdgExprList] at ht
      rw [hh, ht]
end

theorem evalExpr_setSeg_unused (kind : FnKind) (slices : List SliceRef) (env : Env) (mem : Mem)
    (seg : Segment) (bs : ByteArray) (e : RvsdgExpr)
    (hnot : seg ∉ rvsdgExprReadsSegs e) :
    evalRvsdgExpr kind slices env (setSeg mem seg bs) e = evalRvsdgExpr kind slices env mem e := by
  apply evalExpr_mem_ext
  intro s hs
  have hne : seg ≠ s := fun h => hnot (h ▸ hs)
  exact getSeg_setSeg_ne hne bs

/-! ## 11. Functional Equivalence & Non-Aliasing Proofs for `lowerSliceMap` / `lowerSliceReduce` -/

private theorem toIntOf_i64_ofNat (n : Nat) (hn : n < 2 ^ 63) :
    Val.toIntOf .i64 (BitVec.ofNat 128 n) = (n : Int) := by
  have hlt128 : n < 2 ^ 128 := Nat.lt_trans hn (by decide)
  have hlt64 : n < 2 ^ 64 := Nat.lt_trans hn (by decide)
  unfold Val.toIntOf Val.toSigned Val.maskToWidth
  simp only [Ty.isSigned, Ty.scalarWidth, show ¬(64 = 0) by decide, ↓reduceIte,
    BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt128, Nat.mod_eq_of_lt hlt64]
  have hlt : n < 2 ^ (64 - 1) := by simpa using hn
  simp [hlt]

private theorem clampPack_i64_ofNat (n : Nat) (hn : n < 2 ^ 63) :
    (clampPack 64 true (n : Int)).toNat = n := by
  unfold clampPack
  have h64 : (2 ^ 64 : Nat) = 18446744073709551616 := by decide
  have h63 : (2 ^ (64 - 1) : Int) = (2 ^ 63 : Nat) := by decide
  have hmin : min ((2 ^ (64 - 1) : Int) - 1) (n : Int) = (n : Int) := by omega
  have hmax : max (-(2 ^ (64 - 1) : Int)) (n : Int) = (n : Int) := by omega
  simp only [show ¬(64 = 0) by decide, ↓reduceIte, hmin, hmax]
  rw [BitVec.toNat_ofInt]
  have hlt64 : n < 2 ^ 64 := Nat.lt_trans hn (by decide)
  omega

private theorem evalBinop_i64_lt (i n : Nat) (hi : i < 2 ^ 63) (hn : n < 2 ^ 63) :
    (evalBinop .i64 .lt (BitVec.ofNat 128 i) (BitVec.ofNat 128 n)).1 =
      if i < n then 1#128 else 0#128 := by
  unfold evalBinop
  simp only [toIntOf_i64_ofNat i hi, toIntOf_i64_ofNat n hn]
  by_cases h : i < n
  · have h' : (i : Int) < (n : Int) := Int.ofNat_lt.mpr h
    simp [h, h']
  · have h' : ¬((i : Int) < (n : Int)) := by omega
    simp [h, h']

private theorem evalBinop_i64_add_one (i : Nat) (hi : i + 1 < 2 ^ 63) :
    (evalBinop .i64 .add (BitVec.ofNat 128 i) (BitVec.ofNat 128 1)).1 =
      BitVec.ofNat 128 (i + 1) := by
  unfold evalBinop satAdd
  have hi0 : i < 2 ^ 63 := by omega
  have h1 : (1 : Nat) < 2 ^ 63 := by decide
  simp only [Ty.scalarWidth, Ty.isScalar, Ty.isSigned, show ¬(64 = 0) by decide,
    Bool.not_true, Bool.false_eq_true, ↓reduceIte, toIntOf_i64_ofNat i hi0, toIntOf_i64_ofNat 1 h1]
  have hsum : (i : Int) + (1 : Int) = ((i + 1 : Nat) : Int) := by omega
  change BitVec.ofNat 128 (clampPack 64 true ((i : Int) + (1 : Int))).toNat = BitVec.ofNat 128 (i + 1)
  rw [hsum, clampPack_i64_ofNat (i + 1) hi]

private theorem evalBinop_i64_mul (i s : Nat) (hi : i < 2 ^ 63) (hs' : s < 2 ^ 63)
    (hm : i * s < 2 ^ 63) :
    (evalBinop .i64 .mul (BitVec.ofNat 128 i) (BitVec.ofNat 128 s)).1 =
      BitVec.ofNat 128 (i * s) := by
  unfold evalBinop fixMul
  simp only [Ty.scalarWidth, Ty.isScalar, Ty.isSigned, Ty.fracBits, show ¬(64 = 0) by decide,
    Bool.not_true, Bool.false_eq_true, ↓reduceIte, toIntOf_i64_ofNat i hi, toIntOf_i64_ofNat s hs']
  have hprod : (i : Int) * (s : Int) / ((2 : Int) ^ (0 : Nat)) = ((i * s : Nat) : Int) := by
    simp [Int.natCast_mul]
  change BitVec.ofNat 128 (clampPack 64 true ((i : Int) * (s : Int) / ((2 : Int) ^ (0 : Nat)))).toNat =
    BitVec.ofNat 128 (i * s)
  rw [hprod, clampPack_i64_ofNat (i * s) hm]

private theorem list_range_succ_shift (r : Nat) :
    List.range (r + 1) = 0 :: (List.range r).map (fun j => j + 1) := by
  apply List.ext_getElem
  · simp
  · intro i h1 h2; cases i <;> simp

private theorem valOfTy_i64_ofNat (n : Nat) (hn : n < 2 ^ 63) :
    Val.ofTy .i64 (BitVec.ofNat 128 n) = some (.scalar (BitVec.ofNat 128 n)) := by
  have hlt128 : n < 2 ^ 128 := Nat.lt_trans hn (by decide)
  have hlt64 : n < 2 ^ 64 := Nat.lt_trans hn (by decide)
  simp only [Val.ofTy, Ty.scalarWidth, show ¬(64 = 0) by decide, ↓reduceIte,
    Val.maskToWidth, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hlt128, Nat.mod_eq_of_lt hlt64]

/-- Pure functional specification of a non-aliasing `SliceMapKernel` over `n`
    elements starting from `mem0`. Reads strictly from `mem0.srcSeg` and writes
    elementwise `f (decodeScalar elemTy ...)` into `dstSlice`. -/
def sliceMapFold (k : SliceMapKernel) (f : BitVec 128 → BitVec 128) (mem0 : Mem) : Nat → Mem
  | 0 => mem0
  | n + 1 =>
      let mPrev := sliceMapFold k f mem0 n
      let off := n * k.elemTy.sizeOf
      let srcBs := ofBytesList (((byteList (getSeg mem0 k.srcSeg)).drop off).take k.elemTy.sizeOf)
      let vIn := decodeScalar k.elemTy srcBs
      let eff : SliceRef := { k.dstSlice with off := k.dstSlice.off + off, len := k.elemTy.sizeOf }
      writeSegBytes mPrev eff (byteList (encodeScalar k.elemTy (f vIn)))

theorem sliceMapFold_preserves_other_seg (k : SliceMapKernel) (f : BitVec 128 → BitVec 128)
    (mem0 : Mem) (seg : Segment) (hne : seg ≠ k.dstSlice.seg) :
    ∀ n, getSeg (sliceMapFold k f mem0 n) seg = getSeg mem0 seg
  | 0 => rfl
  | n + 1 => by
      simp only [sliceMapFold, writeSegBytes]
      rw [getSeg_setSeg_ne (Ne.symm hne)]
      exact sliceMapFold_preserves_other_seg k f mem0 seg hne n

theorem sliceMapFold_seg_length (k : SliceMapKernel) (f : BitVec 128 → BitVec 128)
    (mem0 : Mem) (hbd : ∀ i < k.count, k.dstSlice.off + i * k.elemTy.sizeOf + k.elemTy.sizeOf ≤ (byteList (getSeg mem0 k.dstSlice.seg)).length) :
    ∀ n ≤ k.count,
      (byteList (getSeg (sliceMapFold k f mem0 n) k.dstSlice.seg)).length =
        (byteList (getSeg mem0 k.dstSlice.seg)).length
  | 0, _ => rfl
  | n + 1, hle => by
      have ih := sliceMapFold_seg_length k f mem0 hbd n (by omega)
      have hlen_enc : (byteList (encodeScalar k.elemTy (f (decodeScalar k.elemTy
          (ofBytesList (((byteList (getSeg mem0 k.srcSeg)).drop (n * k.elemTy.sizeOf)).take k.elemTy.sizeOf)))))).length =
          k.elemTy.sizeOf := by
        simp [encodeScalar, byteList_ofBytesList, encodeLE_length]
      have hbi := hbd n (by omega)
      simp only [sliceMapFold, writeSegBytes, getSeg_setSeg_self, byteList_ofBytesList,
        List.length_append, List.length_take, List.length_drop, hlen_enc, ih]
      omega

/-- Elementwise functional specification of `SliceReduceKernel`: `List.foldl`
    over the `k.count` decoded elements of `k.srcSeg`. -/
def sliceReduceSpec (k : SliceReduceKernel) (initVal : BitVec 128)
    (stepFn : BitVec 128 → BitVec 128 → BitVec 128) (mem0 : Mem) : BitVec 128 :=
  let elems := (List.range k.count).map (fun i =>
    decodeScalar k.elemTy
      (ofBytesList (((byteList (getSeg mem0 k.srcSeg)).drop (i * k.elemTy.sizeOf)).take k.elemTy.sizeOf)))
  elems.foldl stepFn initVal

/-- Functional equivalence, bounds safety, termination, and non-aliasing theorem
    for `lowerSliceMap`: executing the lowered RVSDG `theta` loop on a
    non-aliasing (`k.srcSeg ≠ k.dstSlice.seg`) slice pair terminates in bounded
    fuel and produces the exact elementwise `sliceMapFold` memory state while
    leaving `k.srcSeg` bit-for-bit unchanged. -/
theorem lowerSliceMap_functional_equiv (prog : CoreProg) (kind : FnKind)
    (slices : List SliceRef) (env : Env) (mem0 : Mem) (k : SliceMapKernel)
    (f : BitVec 128 → BitVec 128)
    (hnoAlias : k.srcSeg ≠ k.dstSlice.seg)
    (hvars : k.idxVar ≠ k.itemVar)
    (hcnt : k.count < 2 ^ 63)
    (hsz : k.elemTy.sizeOf < 2 ^ 63)
    (hprod : k.count * k.elemTy.sizeOf < 2 ^ 63)
    (hdstLen : k.count * k.elemTy.sizeOf ≤ k.dstSlice.len)
    (hdstMut : k.dstSlice.isMut = true)
    (hreadPerm : canRead kind k.srcSeg = true)
    (hwritePerm : canWrite kind k.dstSlice.seg = true)
    (hdstInBounds : k.dstSlice.inBounds mem0 = true)
    (hsrcInBounds : ∀ i < k.count,
      ({ seg := k.srcSeg, off := i * k.elemTy.sizeOf, len := k.elemTy.sizeOf, isMut := false } : SliceRef).inBounds mem0 = true)
    (hsrcCovered : ∀ i < k.count,
      slices.any (fun s => s.containsSlice { seg := k.srcSeg, off := i * k.elemTy.sizeOf, len := k.elemTy.sizeOf, isMut := false }) = true)
    (hsrcDisj : ∀ i < k.count,
      SliceRef.disjointFromLiveMut { seg := k.srcSeg, off := i * k.elemTy.sizeOf, len := k.elemTy.sizeOf, isMut := false } slices = true)
    (hdstDisj : ∀ i < k.count,
      (slices.filter (fun o => !(o == k.dstSlice))).all
        (SliceRef.slicesDisjoint { k.dstSlice with off := k.dstSlice.off + i * k.elemTy.sizeOf, len := k.elemTy.sizeOf }) = true)
    (helem : ∀ e m v, envLookup e k.itemVar = some (.scalar v) →
      ∃ ce, evalRvsdgExpr kind slices e m k.elemExpr = some (.scalar (f v), ce)) :
    ∃ env' cov,
      evalRvsdgRegion (lowerProg prog) (k.count + 6) kind slices env mem0 (lowerSliceMap k) =
        some (env', sliceMapFold k f mem0 k.count, cov, .normal) ∧
      getSeg (sliceMapFold k f mem0 k.count) k.srcSeg = getSeg mem0 k.srcSeg := by
  let stride : BitVec 128 := BitVec.ofNat 128 k.elemTy.sizeOf
  let byteIdx : CoreExpr := .binop .i64 .mul (.var k.idxVar) (.lit .i64 stride)
  let cond : CoreExpr := .binop .i64 .lt (.var k.idxVar) (.lit .i64 (BitVec.ofNat 128 k.count))
  let body : CoreStmt :=
    .seq (.assign k.itemVar (.loadE k.srcSeg byteIdx k.elemTy))
      (.seq (.store k.dstSlice byteIdx k.elemTy (liftExpr k.elemExpr))
        (.assign k.idxVar (.binop .i64 .add (.var k.idxVar) (.lit .i64 1))))
  have hdstLenOrig : k.dstSlice.off + k.dstSlice.len ≤ (byteList (getSeg mem0 k.dstSlice.seg)).length :=
    of_decide_eq_true hdstInBounds
  have hbdAll : ∀ i < k.count,
      k.dstSlice.off + i * k.elemTy.sizeOf + k.elemTy.sizeOf ≤ (byteList (getSeg mem0 k.dstSlice.seg)).length := by
    intro i hi
    have hmul : (i + 1) * k.elemTy.sizeOf ≤ k.count * k.elemTy.sizeOf := Nat.mul_le_mul_right _ hi
    have h1 : i * k.elemTy.sizeOf + k.elemTy.sizeOf = (i + 1) * k.elemTy.sizeOf := by
      rw [Nat.add_mul, Nat.one_mul]
    omega
  -- Inductive invariant over remaining iterations `rem = k.count - i`
  have hloop : ∀ (rem : Nat) (i : Nat) (cnt : Nat) (eCur : Env),
      i + rem = k.count →
      envLookup eCur k.idxVar = some (.scalar (BitVec.ofNat 128 i)) →
      ∃ eEnd covW,
        evalWhile prog (rem + 4) kind slices cnt eCur (sliceMapFold k f mem0 i) cond body =
          some (eEnd, sliceMapFold k f mem0 k.count, covW, .normal) := by
    intro rem
    induction rem with
    | zero =>
        intro i cnt eCur hsum hidx
        have hieq : i = k.count := by omega
        subst hieq
        have hcond : evalExpr kind slices eCur (sliceMapFold k f mem0 k.count) cond =
            some (.scalar 0#128, 0 ||| 0 ||| (evalBinop .i64 .lt (BitVec.ofNat 128 k.count) (BitVec.ofNat 128 k.count)).2) := by
          simp only [cond, evalExpr, hidx, Option.map_some, valOfTy_i64_ofNat k.count hcnt, scalarOf]
          have hlt := evalBinop_i64_lt k.count k.count hcnt hcnt
          simp only [Nat.lt_irrefl, ↓reduceIte] at hlt
          rw [hlt]
        refine ⟨eCur, (0 ||| 0 ||| (evalBinop .i64 .lt (BitVec.ofNat 128 k.count) (BitVec.ofNat 128 k.count)).2) |||
          (if cnt = 0 then covLoop0 else 0), ?_⟩
        simp only [evalWhile, hcond, scalarOf, show (0#128 : BitVec 128) = 0 from rfl, ↓reduceIte]
    | succ r ih =>
        intro i cnt eCur hsum hidx
        have hilt : i < k.count := by omega
        have hi63 : i < 2 ^ 63 := by omega
        have hi1_63 : i + 1 < 2 ^ 63 := by omega
        have himul : i * k.elemTy.sizeOf < 2 ^ 63 :=
          Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ (by omega : i ≤ k.count)) hprod
        have himul_lt128 : i * k.elemTy.sizeOf < 2 ^ 128 := Nat.lt_trans himul (by decide)
        let mCur := sliceMapFold k f mem0 i
        have hsrcEq : getSeg mCur k.srcSeg = getSeg mem0 k.srcSeg :=
          sliceMapFold_preserves_other_seg k f mem0 k.srcSeg hnoAlias i
        have hcond : evalExpr kind slices eCur mCur cond =
            some (.scalar 1#128, 0 ||| 0 ||| (evalBinop .i64 .lt (BitVec.ofNat 128 i) (BitVec.ofNat 128 k.count)).2) := by
          simp only [cond, evalExpr, hidx, Option.map_some, valOfTy_i64_ofNat k.count hcnt, scalarOf]
          have hlt := evalBinop_i64_lt i k.count hi63 hcnt
          simp only [hilt, ↓reduceIte] at hlt
          rw [hlt]
        have hbi : evalExpr kind slices eCur mCur byteIdx =
            some (.scalar (BitVec.ofNat 128 (i * k.elemTy.sizeOf)),
              0 ||| 0 ||| (evalBinop .i64 .mul (BitVec.ofNat 128 i) stride).2) := by
          simp only [byteIdx, stride, evalExpr, hidx, Option.map_some, valOfTy_i64_ofNat k.elemTy.sizeOf hsz, scalarOf]
          rw [evalBinop_i64_mul i k.elemTy.sizeOf hi63 hsz himul]
        let srcSl : SliceRef := { seg := k.srcSeg, off := i * k.elemTy.sizeOf, len := k.elemTy.sizeOf, isMut := false }
        let srcBs := ofBytesList (((byteList (getSeg mem0 k.srcSeg)).drop (i * k.elemTy.sizeOf)).take k.elemTy.sizeOf)
        let vIn := decodeScalar k.elemTy srcBs
        have hld : loadBytes kind mCur srcSl slices = some srcBs := by
          unfold loadBytes
          have hinb : srcSl.inBounds mCur = true := by
            simpa [SliceRef.inBounds, srcSl, hsrcEq] using hsrcInBounds i hilt
          simp only [srcSl, hreadPerm, hinb, hsrcDisj i hilt, Bool.and_true, ↓reduceIte, hsrcEq, srcBs]
        have hloadE : evalExpr kind slices eCur mCur (.loadE k.srcSeg byteIdx k.elemTy) =
            some (.scalar vIn, 0 ||| 0 ||| (evalBinop .i64 .mul (BitVec.ofNat 128 i) stride).2) := by
          simp only [evalExpr, hbi, scalarOf, Option.bind_some, BitVec.toNat_ofNat, Nat.mod_eq_of_lt himul_lt128]
          have hcov := hsrcCovered i hilt
          simp only [hcov, ↓reduceIte]
          change (match loadBytes kind mCur srcSl slices with
            | none => none
            | some bs => some (Val.scalar (decodeScalar k.elemTy bs),
                0 ||| 0 ||| (evalBinop .i64 .mul (BitVec.ofNat 128 i) stride).2)) = _
          rw [hld]
        let e1 := envSet eCur k.itemVar (.scalar vIn)
        have hidx_e1 : envLookup e1 k.idxVar = some (.scalar (BitVec.ofNat 128 i)) := by
          rw [envLookup_envSet_ne eCur k.itemVar k.idxVar (.scalar vIn) (Ne.symm hvars), hidx]
        have hbi_e1 : evalExpr kind slices e1 mCur byteIdx =
            some (.scalar (BitVec.ofNat 128 (i * k.elemTy.sizeOf)),
              0 ||| 0 ||| (evalBinop .i64 .mul (BitVec.ofNat 128 i) stride).2) := by
          simp only [byteIdx, stride, evalExpr, hidx_e1, Option.map_some, valOfTy_i64_ofNat k.elemTy.sizeOf hsz, scalarOf]
          rw [evalBinop_i64_mul i k.elemTy.sizeOf hi63 hsz himul]
        have ⟨ce, helem_e1⟩ := helem e1 mCur vIn (envLookup_envSet_self eCur k.itemVar (.scalar vIn))
        simp only [evalRvsdgExpr] at helem_e1
        have hdst_off_bd : i * k.elemTy.sizeOf + k.elemTy.sizeOf ≤ k.dstSlice.len := by
          have hmul : (i + 1) * k.elemTy.sizeOf ≤ k.count * k.elemTy.sizeOf := Nat.mul_le_mul_right _ hilt
          have h1 : i * k.elemTy.sizeOf + k.elemTy.sizeOf = (i + 1) * k.elemTy.sizeOf := by
            rw [Nat.add_mul, Nat.one_mul]
          omega
        let eff : SliceRef := { k.dstSlice with off := k.dstSlice.off + i * k.elemTy.sizeOf, len := k.elemTy.sizeOf }
        let mNext := sliceMapFold k f mem0 (i + 1)
        have hst : storeBytes kind mCur eff (encodeScalar k.elemTy (f vIn))
            (slices.filter (fun o => !(o == k.dstSlice))) = some mNext := by
          unfold storeBytes storeBytesDisjoint
          have hlen_enc : (byteList (encodeScalar k.elemTy (f vIn))).length = k.elemTy.sizeOf := by
            simp [encodeScalar, byteList_ofBytesList, encodeLE_length]
          have hinb_eff : eff.inBounds mCur = true := by
            unfold SliceRef.inBounds
            have hsegLen := sliceMapFold_seg_length k f mem0 hbdAll i (by omega)
            have hbi' := hbdAll i hilt
            simp only [eff, mCur, hsegLen, decide_eq_true_eq]
            exact hbi'
          have heff_mut : eff.isMut = true := hdstMut
          have heff_wr : canWrite kind eff.seg = true := hwritePerm
          have heff_len : eff.len = k.elemTy.sizeOf := rfl
          have heff_disj : (slices.filter (fun o => !(o == k.dstSlice))).all (SliceRef.slicesDisjoint eff) = true := hdstDisj i hilt
          simp only [heff_mut, heff_wr, hinb_eff, hlen_enc, heff_len, beq_self_eq_true,
            heff_disj, Bool.and_true, ↓reduceIte]
          rfl
        let e2 := envSet e1 k.idxVar (.scalar (BitVec.ofNat 128 (i + 1)))
        have hinc : evalExpr kind slices e1 mNext (.binop .i64 .add (.var k.idxVar) (.lit .i64 1)) =
            some (.scalar (BitVec.ofNat 128 (i + 1)),
              0 ||| 0 ||| (evalBinop .i64 .add (BitVec.ofNat 128 i) (BitVec.ofNat 128 1)).2) := by
          simp only [evalExpr, hidx_e1, Option.map_some, show (1 : BitVec 128) = BitVec.ofNat 128 1 from rfl,
            valOfTy_i64_ofNat 1 (by decide), scalarOf]
          rw [evalBinop_i64_add_one i hi1_63]
        have hbody : ∃ cB, evalStmt prog (r + 4) kind slices eCur mCur body = some (e2, mNext, cB, .normal) := by
          have ha1 : evalStmt prog (r + 3) kind slices eCur mCur (.assign k.itemVar (.loadE k.srcSeg byteIdx k.elemTy)) =
              some (e1, mCur, 0 ||| 0 ||| (evalBinop .i64 .mul (BitVec.ofNat 128 i) stride).2, .normal) := by
            rw [show r + 3 = (r + 2) + 1 by omega]; simp only [evalStmt, hloadE]; rfl
          have hstS : evalStmt prog (r + 2) kind slices e1 mCur (.store k.dstSlice byteIdx k.elemTy (liftExpr k.elemExpr)) =
              some (e1, mNext,
                (0 ||| 0 ||| (evalBinop .i64 .mul (BitVec.ofNat 128 i) stride).2) ||| ce |||
                  (if eff.seg = .scratch || eff.seg = .evalSeg then covScratch else 0), .normal) := by
            rw [show r + 2 = (r + 1) + 1 by omega]
            simp only [evalStmt, hbi_e1, helem_e1, scalarOf, BitVec.toNat_ofNat, Nat.mod_eq_of_lt himul_lt128,
              hdst_off_bd, ↓reduceIte]
            change (match storeBytes kind mCur eff (encodeScalar k.elemTy (f vIn))
                (slices.filter (fun o => !(o == k.dstSlice))) with
              | none => none
              | some m2 => some (e1, m2, _, Flow.normal)) = _
            rw [hst]
          have hincS : evalStmt prog (r + 2) kind slices e1 mNext (.assign k.idxVar (.binop .i64 .add (.var k.idxVar) (.lit .i64 1))) =
              some (e2, mNext, 0 ||| 0 ||| (evalBinop .i64 .add (BitVec.ofNat 128 i) (BitVec.ofNat 128 1)).2, .normal) := by
            rw [show r + 2 = (r + 1) + 1 by omega]; simp only [evalStmt, hinc]; rfl
          have hseq2 : evalStmt prog (r + 3) kind slices e1 mCur
              (.seq (.store k.dstSlice byteIdx k.elemTy (liftExpr k.elemExpr))
                (.assign k.idxVar (.binop .i64 .add (.var k.idxVar) (.lit .i64 1)))) =
              some (e2, mNext,
                ((0 ||| 0 ||| (evalBinop .i64 .mul (BitVec.ofNat 128 i) stride).2) ||| ce |||
                  (if eff.seg = .scratch || eff.seg = .evalSeg then covScratch else 0)) |||
                (0 ||| 0 ||| (evalBinop .i64 .add (BitVec.ofNat 128 i) (BitVec.ofNat 128 1)).2), .normal) := by
            rw [show r + 3 = (r + 2) + 1 by omega]; unfold evalStmt; dsimp only
            rw [hstS]; dsimp only; rw [hincS]
          refine ⟨(0 ||| 0 ||| (evalBinop .i64 .mul (BitVec.ofNat 128 i) stride).2) |||
            (((0 ||| 0 ||| (evalBinop .i64 .mul (BitVec.ofNat 128 i) stride).2) ||| ce |||
              (if eff.seg = .scratch || eff.seg = .evalSeg then covScratch else 0)) |||
             (0 ||| 0 ||| (evalBinop .i64 .add (BitVec.ofNat 128 i) (BitVec.ofNat 128 1)).2)), ?_⟩
          rw [show r + 4 = (r + 3) + 1 by omega]; unfold evalStmt; dsimp only [body]
          rw [ha1]; dsimp only; rw [hseq2]
        obtain ⟨cB, hbodyEq⟩ := hbody
        obtain ⟨eEnd, covW, hrest⟩ := ih (i + 1) (cnt + 1) e2 (by omega) (envLookup_envSet_self e1 k.idxVar _)
        have hnz : (1#128 : BitVec 128) ≠ 0 := by decide
        refine ⟨eEnd, (0 ||| 0 ||| (evalBinop .i64 .lt (BitVec.ofNat 128 i) (BitVec.ofNat 128 k.count)).2) |||
          cB ||| covW ||| loopCov cnt, ?_⟩
        rw [show r + 1 + 4 = (r + 4) + 1 by omega]
        change evalWhile prog ((r + 4) + 1) kind slices cnt eCur mCur cond body = _
        rw [evalWhile]
        simp only [hcond, scalarOf, hnz, ↓reduceIte, hbodyEq]
        change (match evalWhile prog (r + 4) kind slices (cnt + 1) e2 (sliceMapFold k f mem0 (i + 1)) cond body with
          | none => none
          | some (e3, m3, c3, fl) => some (e3, m3, _ ||| cB ||| c3 ||| loopCov cnt, fl)) = _
        rw [hrest]
  -- Assemble `init ; theta`
  have hinit0 : evalExpr kind slices env mem0 (.lit .i64 0) = some (.scalar (BitVec.ofNat 128 0), 0) := by
    simp only [evalExpr, show (0 : BitVec 128) = BitVec.ofNat 128 0 from rfl, valOfTy_i64_ofNat 0 (by decide)]
  let e0 := envSet env k.idxVar (.scalar (BitVec.ofNat 128 0))
  obtain ⟨eEnd, covW, hw⟩ := hloop k.count 0 0 e0 (by omega) (envLookup_envSet_self env k.idxVar _)
  refine ⟨eEnd, 0 ||| covW, ?_, sliceMapFold_preserves_other_seg k f mem0 k.srcSeg hnoAlias k.count⟩
  unfold evalRvsdgRegion
  rw [liftProg_lowerProg]
  simp only [lowerSliceMap, liftRegion, liftExpr]
  rw [show k.count + 6 = (k.count + 5) + 1 by omega]
  unfold evalStmt
  have h1 : evalStmt prog (k.count + 5) kind slices env mem0 (.assign k.idxVar (.lit .i64 0)) =
      some (e0, mem0, 0, .normal) := by
    rw [show k.count + 5 = (k.count + 4) + 1 by omega]
    unfold evalStmt; simp only [hinit0]; rfl
  change (match evalStmt prog (k.count + 5) kind slices env mem0 (.assign k.idxVar (.lit .i64 0)) with
    | none => none
    | some (e1, m1, c1, Flow.returnF v) => some (e1, m1, c1, Flow.returnF v)
    | some (e1, m1, c1, Flow.breakF) => some (e1, m1, c1, Flow.breakF)
    | some (e1, m1, c1, Flow.normal) =>
        match evalStmt prog (k.count + 5) kind slices e1 m1 (.whileStmt cond body) with
        | none => none
        | some (e2, m2, c2, fl) => some (e2, m2, c1 ||| c2, fl)) = _
  rw [h1]
  dsimp only
  have h2 : evalStmt prog (k.count + 5) kind slices e0 mem0 (.whileStmt cond body) =
      some (eEnd, sliceMapFold k f mem0 k.count, covW, .normal) := by
    rw [show k.count + 5 = (k.count + 4) + 1 by omega]
    unfold evalStmt
    exact hw
  rw [h2]

/-- Functional equivalence, bounds safety, and termination theorem for
    `lowerSliceReduce`: executing the lowered RVSDG `theta` reduction loop
    terminates in bounded fuel, leaves `mem0` untouched, and binds `k.accVar`
    to the exact `List.foldl` specification `sliceReduceSpec`. -/
theorem lowerSliceReduce_functional_equiv (prog : CoreProg) (kind : FnKind)
    (slices : List SliceRef) (env : Env) (mem0 : Mem) (k : SliceReduceKernel)
    (initVal : BitVec 128) (stepFn : BitVec 128 → BitVec 128 → BitVec 128)
    (hvi1 : k.idxVar ≠ k.itemVar) (hvi2 : k.idxVar ≠ k.accVar) (hvi3 : k.itemVar ≠ k.accVar)
    (hcnt : k.count < 2 ^ 63)
    (hsz : k.elemTy.sizeOf < 2 ^ 63)
    (hprod : k.count * k.elemTy.sizeOf < 2 ^ 63)
    (hreadPerm : canRead kind k.srcSeg = true)
    (hsrcInBounds : ∀ i < k.count,
      ({ seg := k.srcSeg, off := i * k.elemTy.sizeOf, len := k.elemTy.sizeOf, isMut := false } : SliceRef).inBounds mem0 = true)
    (hsrcCovered : ∀ i < k.count,
      slices.any (fun s => s.containsSlice { seg := k.srcSeg, off := i * k.elemTy.sizeOf, len := k.elemTy.sizeOf, isMut := false }) = true)
    (hsrcDisj : ∀ i < k.count,
      SliceRef.disjointFromLiveMut { seg := k.srcSeg, off := i * k.elemTy.sizeOf, len := k.elemTy.sizeOf, isMut := false } slices = true)
    (hinit : ∃ c0, evalRvsdgExpr kind slices env mem0 k.initExpr = some (.scalar initVal, c0))
    (hstep : ∀ e acc item,
      envLookup e k.accVar = some (.scalar acc) →
      envLookup e k.itemVar = some (.scalar item) →
      ∃ cs, evalRvsdgExpr kind slices e mem0 k.stepExpr = some (.scalar (stepFn acc item), cs)) :
    ∃ env' cov,
      evalRvsdgRegion (lowerProg prog) (k.count + 7) kind slices env mem0 (lowerSliceReduce k) =
        some (env', mem0, cov, .normal) ∧
      envLookup env' k.accVar = some (.scalar (sliceReduceSpec k initVal stepFn mem0)) := by
  let stride : BitVec 128 := BitVec.ofNat 128 k.elemTy.sizeOf
  let byteIdx : CoreExpr := .binop .i64 .mul (.var k.idxVar) (.lit .i64 stride)
  let cond : CoreExpr := .binop .i64 .lt (.var k.idxVar) (.lit .i64 (BitVec.ofNat 128 k.count))
  let body : CoreStmt :=
    .seq (.assign k.itemVar (.loadE k.srcSeg byteIdx k.elemTy))
      (.seq (.assign k.accVar (liftExpr k.stepExpr))
        (.assign k.idxVar (.binop .i64 .add (.var k.idxVar) (.lit .i64 1))))
  let elemAt : Nat → BitVec 128 := fun i =>
    decodeScalar k.elemTy
      (ofBytesList (((byteList (getSeg mem0 k.srcSeg)).drop (i * k.elemTy.sizeOf)).take k.elemTy.sizeOf))
  -- Fold suffix helper: `((List.range rem).map (fun j => elemAt (i + j))).foldl stepFn acc`
  have hloop : ∀ (rem : Nat) (i : Nat) (cnt : Nat) (eCur : Env) (acc : BitVec 128),
      i + rem = k.count →
      envLookup eCur k.idxVar = some (.scalar (BitVec.ofNat 128 i)) →
      envLookup eCur k.accVar = some (.scalar acc) →
      ∃ eEnd covW,
        evalWhile prog (rem + 4) kind slices cnt eCur mem0 cond body =
          some (eEnd, mem0, covW, .normal) ∧
        envLookup eEnd k.accVar =
          some (.scalar (((List.range rem).map (fun j => elemAt (i + j))).foldl stepFn acc)) := by
    intro rem
    induction rem with
    | zero =>
        intro i cnt eCur acc hsum hidx hacc
        have hieq : i = k.count := by omega
        subst hieq
        have hcond : evalExpr kind slices eCur mem0 cond =
            some (.scalar 0#128, 0 ||| 0 ||| (evalBinop .i64 .lt (BitVec.ofNat 128 k.count) (BitVec.ofNat 128 k.count)).2) := by
          simp only [cond, evalExpr, hidx, Option.map_some, valOfTy_i64_ofNat k.count hcnt, scalarOf]
          have hlt := evalBinop_i64_lt k.count k.count hcnt hcnt
          simp only [Nat.lt_irrefl, ↓reduceIte] at hlt
          rw [hlt]
        refine ⟨eCur, (0 ||| 0 ||| (evalBinop .i64 .lt (BitVec.ofNat 128 k.count) (BitVec.ofNat 128 k.count)).2) |||
          (if cnt = 0 then covLoop0 else 0), ?_, by simpa using hacc⟩
        simp only [evalWhile, hcond, scalarOf, show (0#128 : BitVec 128) = 0 from rfl, ↓reduceIte]
    | succ r ih =>
        intro i cnt eCur acc hsum hidx hacc
        have hilt : i < k.count := by omega
        have hi63 : i < 2 ^ 63 := by omega
        have hi1_63 : i + 1 < 2 ^ 63 := by omega
        have himul : i * k.elemTy.sizeOf < 2 ^ 63 :=
          Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ (by omega : i ≤ k.count)) hprod
        have himul_lt128 : i * k.elemTy.sizeOf < 2 ^ 128 := Nat.lt_trans himul (by decide)
        have hcond : evalExpr kind slices eCur mem0 cond =
            some (.scalar 1#128, 0 ||| 0 ||| (evalBinop .i64 .lt (BitVec.ofNat 128 i) (BitVec.ofNat 128 k.count)).2) := by
          simp only [cond, evalExpr, hidx, Option.map_some, valOfTy_i64_ofNat k.count hcnt, scalarOf]
          have hlt := evalBinop_i64_lt i k.count hi63 hcnt
          simp only [hilt, ↓reduceIte] at hlt
          rw [hlt]
        have hbi : evalExpr kind slices eCur mem0 byteIdx =
            some (.scalar (BitVec.ofNat 128 (i * k.elemTy.sizeOf)),
              0 ||| 0 ||| (evalBinop .i64 .mul (BitVec.ofNat 128 i) stride).2) := by
          simp only [byteIdx, stride, evalExpr, hidx, Option.map_some, valOfTy_i64_ofNat k.elemTy.sizeOf hsz, scalarOf]
          rw [evalBinop_i64_mul i k.elemTy.sizeOf hi63 hsz himul]
        let srcSl : SliceRef := { seg := k.srcSeg, off := i * k.elemTy.sizeOf, len := k.elemTy.sizeOf, isMut := false }
        let srcBs := ofBytesList (((byteList (getSeg mem0 k.srcSeg)).drop (i * k.elemTy.sizeOf)).take k.elemTy.sizeOf)
        have hld : loadBytes kind mem0 srcSl slices = some srcBs := by
          unfold loadBytes
          simp only [srcSl, hreadPerm, hsrcInBounds i hilt, hsrcDisj i hilt, Bool.and_true, ↓reduceIte, srcBs]
        have hloadE : evalExpr kind slices eCur mem0 (.loadE k.srcSeg byteIdx k.elemTy) =
            some (.scalar (elemAt i), 0 ||| 0 ||| (evalBinop .i64 .mul (BitVec.ofNat 128 i) stride).2) := by
          simp only [evalExpr, hbi, scalarOf, Option.bind_some, BitVec.toNat_ofNat, Nat.mod_eq_of_lt himul_lt128]
          have hcov := hsrcCovered i hilt
          simp only [hcov, ↓reduceIte]
          change (match loadBytes kind mem0 srcSl slices with
            | none => none
            | some bs => some (Val.scalar (decodeScalar k.elemTy bs),
                0 ||| 0 ||| (evalBinop .i64 .mul (BitVec.ofNat 128 i) stride).2)) = _
          rw [hld]
        let e1 := envSet eCur k.itemVar (.scalar (elemAt i))
        have hacc_e1 : envLookup e1 k.accVar = some (.scalar acc) := by
          rw [envLookup_envSet_ne eCur k.itemVar k.accVar (.scalar (elemAt i)) hvi3, hacc]
        have ⟨cs, hstep_e1⟩ := hstep e1 acc (elemAt i) hacc_e1 (envLookup_envSet_self eCur k.itemVar _)
        simp only [evalRvsdgExpr] at hstep_e1
        let e2 := envSet e1 k.accVar (.scalar (stepFn acc (elemAt i)))
        have hidx_e2 : envLookup e2 k.idxVar = some (.scalar (BitVec.ofNat 128 i)) := by
          rw [envLookup_envSet_ne e1 k.accVar k.idxVar (.scalar (stepFn acc (elemAt i))) (Ne.symm hvi2),
              envLookup_envSet_ne eCur k.itemVar k.idxVar (.scalar (elemAt i)) (Ne.symm hvi1), hidx]
        have hinc : evalExpr kind slices e2 mem0 (.binop .i64 .add (.var k.idxVar) (.lit .i64 1)) =
            some (.scalar (BitVec.ofNat 128 (i + 1)),
              0 ||| 0 ||| (evalBinop .i64 .add (BitVec.ofNat 128 i) (BitVec.ofNat 128 1)).2) := by
          simp only [evalExpr, hidx_e2, Option.map_some, show (1 : BitVec 128) = BitVec.ofNat 128 1 from rfl,
            valOfTy_i64_ofNat 1 (by decide), scalarOf]
          rw [evalBinop_i64_add_one i hi1_63]
        let e3 := envSet e2 k.idxVar (.scalar (BitVec.ofNat 128 (i + 1)))
        have hacc_e3 : envLookup e3 k.accVar = some (.scalar (stepFn acc (elemAt i))) := by
          rw [envLookup_envSet_ne e2 k.idxVar k.accVar (.scalar (BitVec.ofNat 128 (i + 1))) hvi2, envLookup_envSet_self e1 k.accVar _]
        have hbodyEq : evalStmt prog (r + 4) kind slices eCur mem0 body =
            some (e3, mem0,
              (0 ||| 0 ||| (evalBinop .i64 .mul (BitVec.ofNat 128 i) stride).2) |||
              (cs ||| (0 ||| 0 ||| (evalBinop .i64 .add (BitVec.ofNat 128 i) (BitVec.ofNat 128 1)).2)), .normal) := by
          have ha1 : evalStmt prog (r + 3) kind slices eCur mem0 (.assign k.itemVar (.loadE k.srcSeg byteIdx k.elemTy)) =
              some (e1, mem0, 0 ||| 0 ||| (evalBinop .i64 .mul (BitVec.ofNat 128 i) stride).2, .normal) := by
            rw [show r + 3 = (r + 2) + 1 by omega]; simp only [evalStmt, hloadE]; rfl
          have ha2 : evalStmt prog (r + 2) kind slices e1 mem0 (.assign k.accVar (liftExpr k.stepExpr)) =
              some (e2, mem0, cs, .normal) := by
            rw [show r + 2 = (r + 1) + 1 by omega]; simp only [evalStmt, hstep_e1]; rfl
          have ha3 : evalStmt prog (r + 2) kind slices e2 mem0 (.assign k.idxVar (.binop .i64 .add (.var k.idxVar) (.lit .i64 1))) =
              some (e3, mem0, 0 ||| 0 ||| (evalBinop .i64 .add (BitVec.ofNat 128 i) (BitVec.ofNat 128 1)).2, .normal) := by
            rw [show r + 2 = (r + 1) + 1 by omega]; simp only [evalStmt, hinc]; rfl
          have hseq2 : evalStmt prog (r + 3) kind slices e1 mem0
              (.seq (.assign k.accVar (liftExpr k.stepExpr))
                (.assign k.idxVar (.binop .i64 .add (.var k.idxVar) (.lit .i64 1)))) =
              some (e3, mem0, cs ||| (0 ||| 0 ||| (evalBinop .i64 .add (BitVec.ofNat 128 i) (BitVec.ofNat 128 1)).2), .normal) := by
            rw [show r + 3 = (r + 2) + 1 by omega]; unfold evalStmt; dsimp only
            rw [ha2]; dsimp only; rw [ha3]
          rw [show r + 4 = (r + 3) + 1 by omega]; unfold evalStmt; dsimp only [body]
          rw [ha1]; dsimp only; rw [hseq2]
        obtain ⟨eEnd, covW, hrest, hresAcc⟩ :=
          ih (i + 1) (cnt + 1) e3 (stepFn acc (elemAt i)) (by omega)
            (envLookup_envSet_self e2 k.idxVar _) hacc_e3
        have hnz : (1#128 : BitVec 128) ≠ 0 := by decide
        have hrange_eq : ((List.range (r + 1)).map (fun j => elemAt (i + j))) =
            elemAt i :: ((List.range r).map (fun j => elemAt ((i + 1) + j))) := by
          rw [list_range_succ_shift r, List.map_cons, Nat.add_zero, List.map_map]
          congr 1
          apply List.map_congr_left
          intro j _
          have : i + (j + 1) = i + 1 + j := by omega
          simp [this]
        refine ⟨eEnd,
          (0 ||| 0 ||| (evalBinop .i64 .lt (BitVec.ofNat 128 i) (BitVec.ofNat 128 k.count)).2) |||
          ((0 ||| 0 ||| (evalBinop .i64 .mul (BitVec.ofNat 128 i) stride).2) |||
            (cs ||| (0 ||| 0 ||| (evalBinop .i64 .add (BitVec.ofNat 128 i) (BitVec.ofNat 128 1)).2))) |||
          covW ||| loopCov cnt, ?_, ?_⟩
        · rw [show r + 1 + 4 = (r + 4) + 1 by omega]
          unfold evalWhile
          simp only [hcond, scalarOf, hnz, ↓reduceIte, hbodyEq, hrest]
        · rw [hrange_eq, List.foldl_cons]
          exact hresAcc
  -- Assemble `init ; theta`
  obtain ⟨c0, hinitE⟩ := hinit
  simp only [evalRvsdgExpr] at hinitE
  let e1 := envSet env k.accVar (.scalar initVal)
  have hzero : evalExpr kind slices e1 mem0 (.lit .i64 0) = some (.scalar (BitVec.ofNat 128 0), 0) := by
    simp only [evalExpr, show (0 : BitVec 128) = BitVec.ofNat 128 0 from rfl, valOfTy_i64_ofNat 0 (by decide)]
  let e2 := envSet e1 k.idxVar (.scalar (BitVec.ofNat 128 0))
  have hacc_e2 : envLookup e2 k.accVar = some (.scalar initVal) := by
    rw [envLookup_envSet_ne _ _ _ _ hvi2, envLookup_envSet_self env k.accVar _]
  obtain ⟨eEnd, covW, hw, hresAcc⟩ :=
    hloop k.count 0 0 e2 initVal (by omega) (envLookup_envSet_self e1 k.idxVar _) hacc_e2
  refine ⟨eEnd, (c0 ||| 0) ||| covW, ?_, ?_⟩
  · unfold evalRvsdgRegion
    rw [liftProg_lowerProg]
    simp only [lowerSliceReduce, liftRegion, liftExpr]
    rw [show k.count + 7 = (k.count + 6) + 1 by omega]
    unfold evalStmt
    have hinitS : evalStmt prog (k.count + 6) kind slices env mem0
        (.seq (.assign k.accVar (liftExpr k.initExpr)) (.assign k.idxVar (.lit .i64 0))) =
        some (e2, mem0, c0 ||| 0, .normal) := by
      have ha1 : evalStmt prog (k.count + 5) kind slices env mem0 (.assign k.accVar (liftExpr k.initExpr)) =
          some (e1, mem0, c0, .normal) := by
        rw [show k.count + 5 = (k.count + 4) + 1 by omega]; simp only [evalStmt, hinitE]; rfl
      have ha2 : evalStmt prog (k.count + 5) kind slices e1 mem0 (.assign k.idxVar (.lit .i64 0)) =
          some (e2, mem0, 0, .normal) := by
        rw [show k.count + 5 = (k.count + 4) + 1 by omega]; simp only [evalStmt, hzero]; rfl
      rw [show k.count + 6 = (k.count + 5) + 1 by omega]; unfold evalStmt; dsimp only
      rw [ha1]; dsimp only; rw [ha2]
    change (match evalStmt prog (k.count + 6) kind slices env mem0
        (.seq (.assign k.accVar (liftExpr k.initExpr)) (.assign k.idxVar (.lit .i64 0))) with
      | none => none
      | some (e1, m1, c1, Flow.returnF v) => some (e1, m1, c1, Flow.returnF v)
      | some (e1, m1, c1, Flow.breakF) => some (e1, m1, c1, Flow.breakF)
      | some (e1, m1, c1, Flow.normal) =>
          match evalStmt prog (k.count + 6) kind slices e1 m1 (.whileStmt cond body) with
          | none => none
          | some (e3, m3, c3, fl) => some (e3, m3, c1 ||| c3, fl)) = _
    rw [hinitS]
    dsimp only
    have h2 : evalStmt prog (k.count + 6) kind slices e2 mem0 (.whileStmt cond body) =
        some (eEnd, mem0, covW, .normal) := by
      rw [show k.count + 6 = (k.count + 5) + 1 by omega]
      unfold evalStmt
      exact (rvsdg_evalStmt_fuel_mono prog (k.count + 4) (k.count + 5) (by omega)).2
        kind slices 0 e2 mem0 cond body _ hw
    rw [h2]
  · simpa [sliceReduceSpec, elemAt, Nat.zero_add] using hresAcc

end WrelaSpec
