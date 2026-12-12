/-
  WrelaSpec.CoreAST — desugared core IR. No optimization attributes
  exist in this IR (they are surface no-ops dropped by the desugarer).
  Also hosts the syntactic well-formedness checker used by the
  safety theorems and the generator soundness proof.
-/
import WrelaSpec.Memory

namespace WrelaSpec

inductive BinOp where
  | add | sub | mul | div | rem
  | band | bor | bxor | shl | shr
  | eq | ne | lt | gt | le | ge
  deriving DecidableEq, Repr, Inhabited

inductive UnOp where
  | neg | bnot | lnot
  deriving DecidableEq, Repr, Inhabited

/-- v128 lane operations (operands are `v128` values except the
    scalar operand of splat/shift/insert forms). -/
inductive LaneOp where
  | satAdd8 | satSub8 | satAdd16 | satSub16
  | satUAdd8 | satUSub8 | satUAdd16 | satUSub16
  | swizzle | dotI16 | popcnt8
  | splat8 | splat16
  | shl8 | shr8 | shl16 | shr16 | shrS8 | shrS16
  | extract8 (i : Nat) | extract16 (i : Nat)
  | insert8 (i : Nat) | insert16 (i : Nat)
  deriving DecidableEq, Repr, Inhabited

mutual
inductive CoreExpr where
  | lit (ty : Ty) (v : BitVec 128)
  | var (name : String)
  | binop (ty : Ty) (op : BinOp) (a b : CoreExpr)
  | unop (ty : Ty) (op : UnOp) (a : CoreExpr)
  | loadE (seg : Segment) (idx : CoreExpr) (ty : Ty)
  | sizeOfE (ty : Ty)
  | alignOfE (ty : Ty)
  | offsetOfE (fs : TyList) (idx : Nat)
  | laneE (op : LaneOp) (a b : CoreExpr)
  | castE (ty : Ty) (a : CoreExpr)
  | enumMk (ty : Ty) (tag : Nat) (payload : CoreExpr)
  | structMk (ty : Ty) (fields : ExprList)
  deriving Repr, Inhabited

inductive ExprList where
  | nil
  | cons (hd : CoreExpr) (tl : ExprList)
  deriving Repr, Inhabited
end

def ExprList.length : ExprList → Nat
  | .nil => 0
  | .cons _ rest => rest.length + 1

mutual
inductive CoreStmt where
  | skip
  | seq (a b : CoreStmt)
  | assign (name : String) (e : CoreExpr)
  | store (slice : SliceRef) (idx : CoreExpr) (ty : Ty) (e : CoreExpr)
  | callStmt (fn : String) (args : ExprList) (result : String)
  | assignComptime (name : String) (fn : String) (args : ExprList)
  | comptimeFor (var : String) (lo hi : Nat) (body : CoreStmt)
  | bakeLut (off : Nat) (vals : ExprList)
  | ifStmt (cond : CoreExpr) (thenS elseS : CoreStmt)
  | whileStmt (cond : CoreExpr) (body : CoreStmt)
  | matchStmt (scrut : CoreExpr) (arms : ArmList) (defaultS : CoreStmt)
  | breakStmt
  | catchBreak (body onBreak : CoreStmt)
  | returnStmt (e : CoreExpr)
  deriving Repr, Inhabited

inductive ArmList where
  | nil
  | cons (tag : Nat) (body : CoreStmt) (rest : ArmList)
  deriving Repr, Inhabited
end

structure CoreFn where
  name : String
  kind : FnKind
  isComptime : Bool
  params : List (String × Ty)
  locals : List (String × Ty)
  /-- Declared buffer slices (with ownership) this function may touch.
      Pairwise disjoint (checked by `checkProg`). -/
  slices : List SliceRef
  body : CoreStmt
  retTy : Ty
  deriving Inhabited

structure CoreProg where
  fns : List CoreFn
  /-- Baked table bytes installed into the table segment at eval time. -/
  tableBytes : ByteArray
  deriving Inhabited

def lookupFn (prog : CoreProg) (name : String) : Option CoreFn :=
  prog.fns.find? (fun f => f.name == name)

/-- Fresh flag variable used by comptime unrolling (the desugarer
    must not allocate this name for user variables). -/
def cfFlag : String := "__comptime_flag"

/-- The unrolling flag for comptime-loop nesting depth `d`. -/
def cfFlagFor (d : Nat) : String := cfFlag ++ toString d

mutual
/-- Structural size measure for statements. -/
def stmtSize : CoreStmt → Nat
  | .seq a b => 1 + stmtSize a + stmtSize b
  | .ifStmt _ t e => 1 + stmtSize t + stmtSize e
  | .whileStmt _ b => 1 + stmtSize b
  | .matchStmt _ arms d => 1 + armsSize arms + stmtSize d
  | .catchBreak b ob => 1 + stmtSize b + stmtSize ob
  | .comptimeFor _ _ _ b => 1 + stmtSize b
  | _ => 1

def armsSize : ArmList → Nat
  | .nil => 1
  | .cons _ b rest => 1 + stmtSize b + armsSize rest
end


mutual
/-- Does `stmt` assign to `x` (respecting `comptimeFor` shadowing)? -/
def assignsVar (x : String) : CoreStmt → Bool
  | .assign name _ => name == x
  | .seq a b => assignsVar x a || assignsVar x b
  | .ifStmt _ t e => assignsVar x t || assignsVar x e
  | .whileStmt _ b => assignsVar x b
  | .matchStmt _ arms d => armAssignsVar x arms || assignsVar x d
  | .comptimeFor var _ _ b =>
      if var == x then false else assignsVar x b
  | .catchBreak b ob => assignsVar x b || assignsVar x ob
  | .callStmt _ _ res => res == x
  | .assignComptime name _ _ => name == x
  | _ => false

def armAssignsVar (x : String) : ArmList → Bool
  | .nil => false
  | .cons _ b rest => assignsVar x b || armAssignsVar x rest
end

mutual
/-- Does the statement assign any variable whose name starts with
    the comptime flag prefix? -/
def assignsFlag (pfx : String) : CoreStmt → Bool
  | .assign name _ => name.take pfx.length == pfx
  | .seq a b => assignsFlag pfx a || assignsFlag pfx b
  | .ifStmt _ t e => assignsFlag pfx t || assignsFlag pfx e
  | .whileStmt _ b => assignsFlag pfx b
  | .matchStmt _ arms d => armAssignsFlag pfx arms || assignsFlag pfx d
  | .comptimeFor var _ _ b =>
      if var.take pfx.length == pfx then true
      else assignsFlag pfx b
  | .catchBreak b ob => assignsFlag pfx b || assignsFlag pfx ob
  | .callStmt _ _ res => res.take pfx.length == pfx
  | .assignComptime name _ _ => name.take pfx.length == pfx
  | _ => false

def armAssignsFlag (pfx : String) : ArmList → Bool
  | .nil => false
  | .cons _ b rest => assignsFlag pfx b || armAssignsFlag pfx rest
end

mutual
/-- Does any expression in the statement load from a buffer segment? -/
def stmtContainsLoad : CoreStmt → Bool
  | .assign _ e => exprContainsLoad e
  | .seq a b => stmtContainsLoad a || stmtContainsLoad b
  | .store _ idx _ e => exprContainsLoad idx || exprContainsLoad e
  | .callStmt _ args _ => exprListContainsLoad args
  | .assignComptime _ _ args => exprListContainsLoad args
  | .comptimeFor _ _ _ b => stmtContainsLoad b
  | .bakeLut _ vals => exprListContainsLoad vals
  | .ifStmt c t e => exprContainsLoad c || stmtContainsLoad t ||
      stmtContainsLoad e
  | .whileStmt c b => exprContainsLoad c || stmtContainsLoad b
  | .matchStmt s arms d => exprContainsLoad s || armContainsLoad arms ||
      stmtContainsLoad d
  | .catchBreak b ob => stmtContainsLoad b || stmtContainsLoad ob
  | .returnStmt e => exprContainsLoad e
  | _ => false

def armContainsLoad : ArmList → Bool
  | .nil => false
  | .cons _ b rest => stmtContainsLoad b || armContainsLoad rest

def exprContainsLoad : CoreExpr → Bool
  | .loadE _ _ _ => true
  | .binop _ _ a b => exprContainsLoad a || exprContainsLoad b
  | .unop _ _ a => exprContainsLoad a
  | .laneE _ a b => exprContainsLoad a || exprContainsLoad b
  | .castE _ a => exprContainsLoad a
  | .enumMk _ _ p => exprContainsLoad p
  | .structMk _ fs => exprListContainsLoad fs
  | _ => false

def exprListContainsLoad : ExprList → Bool
  | .nil => false
  | .cons e rest => exprContainsLoad e || exprListContainsLoad rest
end

mutual
/-- Buffer loads reachable from `stmt` within `fuel` call layers
    (used to keep `@comptime` callees buffer-free transitively). -/
def loadsInCallGraph (prog : CoreProg) (fuel : Nat) (stmt : CoreStmt) :
    Bool :=
  match stmt with
  | .assign _ e => exprContainsLoad e
  | .seq a b => loadsInCallGraph prog fuel a ||
      loadsInCallGraph prog fuel b
  | .store _ idx _ e => exprContainsLoad idx || exprContainsLoad e
  | .callStmt fn args _ =>
      exprListContainsLoad args ||
        (match fuel with
         | 0 => false
         | fuel + 1 =>
             match lookupFn prog fn with
             | some f => loadsInCallGraph prog fuel f.body
             | none => false)
  | .assignComptime _ fn args =>
      exprListContainsLoad args ||
        (match fuel with
         | 0 => false
         | fuel + 1 =>
             match lookupFn prog fn with
             | some f => loadsInCallGraph prog fuel f.body
             | none => false)
  | .comptimeFor _ _ _ b => loadsInCallGraph prog fuel b
  | .bakeLut _ vals => exprListContainsLoad vals
  | .ifStmt c t e => exprContainsLoad c ||
      loadsInCallGraph prog fuel t || loadsInCallGraph prog fuel e
  | .whileStmt c b => exprContainsLoad c ||
      loadsInCallGraph prog fuel b
  | .matchStmt s arms d => exprContainsLoad s ||
      armLoadsInCallGraph prog fuel arms ||
      loadsInCallGraph prog fuel d
  | .catchBreak b ob => loadsInCallGraph prog fuel b ||
      loadsInCallGraph prog fuel ob
  | .returnStmt e => exprContainsLoad e
  | _ => false
termination_by (fuel, stmtSize stmt)
decreasing_by
  all_goals
    first
      | (apply Prod.Lex.left _; omega)
      | (exact Prod.Lex.right _ (by simp [stmtSize] <;> omega))

def armLoadsInCallGraph (prog : CoreProg) (fuel : Nat) (arms : ArmList) :
    Bool :=
  match arms with
  | .nil => false
  | .cons _ b rest =>
      loadsInCallGraph prog fuel b ||
        armLoadsInCallGraph prog fuel rest
termination_by (fuel, armsSize arms)
decreasing_by
  all_goals
    first
      | (apply Prod.Lex.left _; omega)
      | (exact Prod.Lex.right _ (by simp [armsSize] <;> omega))
end

mutual
/-- Does the statement contain a nested `comptimeFor` binding `x`? -/
def containsComptimeForVar (x : String) : CoreStmt → Bool
  | .comptimeFor var _ _ b => (var == x) || containsComptimeForVar x b
  | .seq a b => containsComptimeForVar x a || containsComptimeForVar x b
  | .ifStmt _ t e => containsComptimeForVar x t ||
      containsComptimeForVar x e
  | .whileStmt _ b => containsComptimeForVar x b
  | .matchStmt _ arms d => armContainsCFVar x arms ||
      containsComptimeForVar x d
  | .catchBreak b ob => containsComptimeForVar x b ||
      containsComptimeForVar x ob
  | _ => false

def armContainsCFVar (x : String) : ArmList → Bool
  | .nil => false
  | .cons _ b rest => containsComptimeForVar x b || armContainsCFVar x rest

/-- All `comptimeFor` binder names in a statement. -/
def comptimeForVars : CoreStmt → List String
  | .comptimeFor var _ _ b => var :: comptimeForVars b
  | .seq a b => comptimeForVars a ++ comptimeForVars b
  | .ifStmt _ t e => comptimeForVars t ++ comptimeForVars e
  | .whileStmt _ b => comptimeForVars b
  | .matchStmt _ arms d => armComptimeForVars arms ++ comptimeForVars d
  | .catchBreak b ob => comptimeForVars b ++ comptimeForVars ob
  | _ => []

def armComptimeForVars : ArmList → List String
  | .nil => []
  | .cons _ b rest => comptimeForVars b ++ armComptimeForVars rest

/-- Maximum `comptimeFor` nesting depth. -/
def comptimeDepth : CoreStmt → Nat
  | .comptimeFor _ _ _ b => comptimeDepth b + 1
  | .seq a b => Nat.max (comptimeDepth a) (comptimeDepth b)
  | .ifStmt _ t e => Nat.max (comptimeDepth t) (comptimeDepth e)
  | .whileStmt _ b => comptimeDepth b
  | .matchStmt _ arms d =>
      Nat.max (armComptimeDepth arms) (comptimeDepth d)
  | .catchBreak b ob => Nat.max (comptimeDepth b) (comptimeDepth ob)
  | _ => 0

def armComptimeDepth : ArmList → Nat
  | .nil => 0
  | .cons _ b rest => Nat.max (comptimeDepth b) (armComptimeDepth rest)
end

mutual
/-- Does execution of this statement break out of an enclosing
    loop (not counting breaks consumed by inner `while`/`catchBreak`)? -/
def containsOuterBreak : CoreStmt → Bool
  | .breakStmt => true
  | .seq a b => containsOuterBreak a || containsOuterBreak b
  | .ifStmt _ t e => containsOuterBreak t || containsOuterBreak e
  | .comptimeFor _ _ _ b => containsOuterBreak b
  | .matchStmt _ arms d => armContainsOuterBreak arms ||
      containsOuterBreak d
  | .catchBreak _ ob => containsOuterBreak ob
  | _ => false

def armContainsOuterBreak : ArmList → Bool
  | .nil => false
  | .cons _ b rest => containsOuterBreak b || armContainsOuterBreak rest
end

def allSegments : List Segment :=
  [.state, .input, .table, .output, .evalSeg, .scratch]

/-- Permission compatibility: every segment the callee may write is
    writable by the caller. `pure` callees are callable from anywhere. -/
def kindLe (caller callee : FnKind) : Bool :=
  allSegments.all (fun seg => !canWrite callee seg || canWrite caller seg)

def slicesSubset (sub sup : List SliceRef) : Bool :=
  sub.all (fun s => sup.contains s)

/-! Syntactic checker. Scope is params ++ locals (all locals are
    declared up front, so assignments never extend the scope). -/

abbrev Scope := List (String × Ty)

def scopeHas (scope : Scope) (name : String) : Bool :=
  scope.any (fun p => p.1 == name)

def scopeTy (scope : Scope) (name : String) : Option Ty :=
  (List.find? (fun p : String × Ty => p.1 == name) scope).map Prod.snd

/-- Result type inference for expressions over a scope. -/
def typeOfExpr (scope : Scope) : CoreExpr → Option Ty
  | .lit ty _ => some ty
  | .var name => scopeTy scope name
  | .binop ty _ _ _ => some ty
  | .unop ty _ _ => some ty
  | .loadE _ _ ty => some ty
  | .sizeOfE _ => some .i64
  | .alignOfE _ => some .i64
  | .offsetOfE _ _ => some .i64
  | .laneE (.extract8 _) _ _ => some .i8
  | .laneE (.extract16 _) _ _ => some .i16
  | .laneE _ _ _ => some .v128
  | .castE ty _ => some ty
  | .enumMk ty _ _ => some ty
  | .structMk ty _ => some ty


def slicesPairwiseDisjoint (slices : List SliceRef) : Bool :=
  slices.all (fun s => slices.all (fun o =>
    decide (o = s) || s.slicesDisjoint o))

def variantsOf : Ty → Nat
  | .enumTy n _ => n
  | _ => 0

def fieldsOf : Ty → TyList
  | .structTy fs => fs
  | _ => .nil

mutual
def checkExprList (kind : FnKind) (slices : List SliceRef)
    (scope : Scope) : ExprList → Bool
  | .nil => true
  | .cons e rest => checkExpr kind slices scope e &&
      checkExprList kind slices scope rest

def checkExpr (kind : FnKind) (slices : List SliceRef)
    (scope : Scope) : CoreExpr → Bool
  | .lit ty _ => ty.isScalar || decide (ty = .v128) || decide (ty = .void)
  | .var name => scopeHas scope name
  | .binop ty op a b =>
      ((ty.isScalar && decide (op = .add ∨ op = .sub ∨ op = .mul ∨
          op = .div ∨ op = .rem ∨ op = .band ∨ op = .bor ∨ op = .bxor ∨
          op = .shl ∨ op = .shr ∨ op = .eq ∨ op = .ne ∨ op = .lt ∨
          op = .gt ∨ op = .le ∨ op = .ge)) ||
        (decide (ty = .v128) &&
          decide (op = .band ∨ op = .bor ∨ op = .bxor))) &&
        decide (typeOfExpr scope a = some ty) &&
        decide (typeOfExpr scope b = some ty) &&
        checkExpr kind slices scope a && checkExpr kind slices scope b
  | .unop ty _ a =>
      ty.isScalar && checkExpr kind slices scope a
  | .loadE seg idx ty =>
      canRead kind seg &&
        slices.any (fun s => decide (s.seg = seg) &&
          decide (ty.sizeOf ≤ s.len)) &&
        checkExpr kind slices scope idx
  | .sizeOfE ty => ty.WF
  | .alignOfE ty => ty.WF
  | .offsetOfE fs idx => (fieldAt fs idx).isSome
  | .laneE _ a b => checkExpr kind slices scope a &&
      checkExpr kind slices scope b
  | .castE ty a =>
      (ty.isScalar || decide (ty = .v128)) &&
        checkExpr kind slices scope a
  | .enumMk ty tag p =>
      decide (tag < variantsOf ty) && checkExpr kind slices scope p
  | .structMk ty fields =>
      decide (ExprList.length fields == (fieldsOf ty).length) &&
        checkExprList kind slices scope fields
end

mutual
def checkArmList (prog : CoreProg) (kind : FnKind)
    (slices : List SliceRef) (scope : Scope) (retTy : Ty)
    (bakeOk : Bool) : ArmList → Bool
  | .nil => true
  | .cons _ body rest =>
      checkStmt prog kind slices scope retTy bakeOk body &&
        checkArmList prog kind slices scope retTy bakeOk rest

def checkStmt (prog : CoreProg) (kind : FnKind)
    (slices : List SliceRef) (scope : Scope) (retTy : Ty)
    (bakeOk : Bool) : CoreStmt → Bool
  | .skip => true
  | .seq a b => checkStmt prog kind slices scope retTy bakeOk a &&
      checkStmt prog kind slices scope retTy bakeOk b
  | .assign name e => scopeHas scope name &&
      decide (typeOfExpr scope e = scopeTy scope name) &&
      checkExpr kind slices scope e
  | .store slice idx ty e =>
      slice.isMut && canWrite kind slice.seg &&
        slices.contains slice &&
        -- The slice window may be larger than the stored element type
        -- (desugared stores use full-segment windows); safety is the
        -- offset+width bounds check in the evaluator, so the checker
        -- requires only that one element fits in the window.
        decide (ty.sizeOf ≤ slice.len) &&
        checkExpr kind slices scope idx &&
        checkExpr kind slices scope e
  | .callStmt fn args result =>
      (match lookupFn prog fn with
       | some f =>
           !f.isComptime && scopeHas scope result &&
             decide (ExprList.length args == f.params.length) &&
             kindLe kind f.kind && slicesSubset f.slices slices &&
             checkExprList kind slices scope args
       | none => false)
  | .assignComptime name fn args =>
      scopeHas scope name &&
        (match lookupFn prog fn with
         | some f =>
             f.isComptime && decide (f.kind = .pure) &&
               f.retTy.isScalar &&
               !loadsInCallGraph prog (prog.fns.length + 1) f.body &&
               decide (ExprList.length args == f.params.length) &&
               kindLe kind f.kind && slicesSubset f.slices slices &&
               checkExprList kind slices scope args
         | none => false)
  | .comptimeFor var lo hi body =>
      decide (lo < 2 ^ 63) && decide (hi < 2 ^ 63) &&
        !assignsVar var body && !assignsFlag cfFlag body &&
        !containsComptimeForVar var body &&
        checkStmt prog kind slices ((var, .i64) :: scope) retTy
          (bakeOk && !containsOuterBreak body) body
  | .bakeLut _ vals => bakeOk && !exprListContainsLoad vals &&
      checkExprList kind slices scope vals
  | .ifStmt cond t e => checkExpr kind slices scope cond &&
      checkStmt prog kind slices scope retTy false t &&
      checkStmt prog kind slices scope retTy false e
  | .whileStmt cond body => checkExpr kind slices scope cond &&
      checkStmt prog kind slices scope retTy false body
  | .matchStmt scrut arms d => checkExpr kind slices scope scrut &&
      checkArmList prog kind slices scope retTy false arms &&
      checkStmt prog kind slices scope retTy false d
  | .catchBreak b ob => checkStmt prog kind slices scope retTy false b &&
      checkStmt prog kind slices scope retTy false ob
  | .breakStmt => true
  | .returnStmt e => checkExpr kind slices scope e &&
      decide (typeOfExpr scope e = some retTy)
end

def checkProg (prog : CoreProg) : Bool :=
  prog.fns.all (fun f =>
    slicesPairwiseDisjoint f.slices &&
      checkStmt prog f.kind f.slices (f.params ++ f.locals) f.retTy
        (f.isComptime || decide (f.kind = .init)) f.body)

end WrelaSpec
