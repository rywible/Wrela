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
  | swizzle | dotI16 | popcnt8
  | splat8 | splat16
  | shl8 | shr8 | shl16 | shr16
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

/-! Syntactic checker. Scope is params ++ locals (all locals are
    declared up front, so assignments never extend the scope). -/

abbrev Scope := List (String × Ty)

def scopeHas (scope : Scope) (name : String) : Bool :=
  scope.any (fun p => p.1 == name)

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
  | .binop ty _ a b =>
      (ty.isScalar || decide (ty = .v128)) &&
        checkExpr kind slices scope a && checkExpr kind slices scope b
  | .unop ty _ a =>
      ty.isScalar && checkExpr kind slices scope a
  | .loadE seg idx ty =>
      canRead kind seg &&
        slices.any (fun s => decide (s.seg = seg) && !s.isMut &&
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
    (slices : List SliceRef) (scope : Scope) : ArmList → Bool
  | .nil => true
  | .cons _ body rest =>
      checkStmt prog kind slices scope body &&
        checkArmList prog kind slices scope rest

def checkStmt (prog : CoreProg) (kind : FnKind)
    (slices : List SliceRef) (scope : Scope) : CoreStmt → Bool
  | .skip => true
  | .seq a b => checkStmt prog kind slices scope a &&
      checkStmt prog kind slices scope b
  | .assign name e => scopeHas scope name &&
      checkExpr kind slices scope e
  | .store slice idx ty e =>
      slice.isMut && canWrite kind slice.seg &&
        slices.contains slice &&
        decide (slice.len == ty.sizeOf) &&
        checkExpr kind slices scope idx &&
        checkExpr kind slices scope e
  | .callStmt fn args result =>
      (lookupFn prog fn).isSome && scopeHas scope result &&
        checkExprList kind slices scope args
  | .assignComptime name fn args =>
      scopeHas scope name &&
        (match lookupFn prog fn with
         | some f => f.isComptime && checkExprList kind slices scope args
         | none => false)
  | .comptimeFor var _ _ body =>
      checkStmt prog kind slices ((var, .i64) :: scope) body
  | .bakeLut _ vals => checkExprList kind slices scope vals
  | .ifStmt cond t e => checkExpr kind slices scope cond &&
      checkStmt prog kind slices scope t &&
      checkStmt prog kind slices scope e
  | .whileStmt cond body => checkExpr kind slices scope cond &&
      checkStmt prog kind slices scope body
  | .matchStmt scrut arms d => checkExpr kind slices scope scrut &&
      checkArmList prog kind slices scope arms &&
      checkStmt prog kind slices scope d
  | .breakStmt => true
  | .returnStmt e => checkExpr kind slices scope e
end

def checkProg (prog : CoreProg) : Bool :=
  prog.fns.all (fun f =>
    slicesPairwiseDisjoint f.slices &&
      checkStmt prog f.kind f.slices (f.params ++ f.locals) f.body)

end WrelaSpec
