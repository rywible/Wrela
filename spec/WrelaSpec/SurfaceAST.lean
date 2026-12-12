/-
  WrelaSpec.SurfaceAST — surface syntax AST (with sugars and
  `@comptime` forms) before desugaring to the core IR.
-/
import WrelaSpec.CoreAST

namespace WrelaSpec

mutual
inductive SurfExpr where
  | lit (ty : Ty) (n : Nat)
  | var (name : String)
  | binop (op : BinOp) (a b : SurfExpr)
  | unop (op : UnOp) (a : SurfExpr)
  | load (seg : String) (idx : SurfExpr)
  | call (fn : String) (args : SurfExprList)
  | sizeQuery (isSize : Bool) (ty : Ty)
  | cast (ty : Ty) (e : SurfExpr)
  deriving Repr, Inhabited

inductive SurfExprList where
  | nil
  | cons (hd : SurfExpr) (tl : SurfExprList)
  deriving Repr, Inhabited
end

mutual
inductive SurfStmt where
  | skip
  | block (stmts : SurfStmtList)
  | decl (name : String) (ty : Ty) (init : Option SurfExpr)
  | assign (name : String) (e : SurfExpr)
  | store (seg : String) (idx : SurfExpr) (e : SurfExpr)
  | callStmt (fn : String) (args : SurfExprList)
  | assignComptime (name : String) (fn : String) (args : SurfExprList)
  | bakeLut (off : SurfExpr) (vals : SurfExprList)
  | ifStmt (cond : SurfExpr) (thenS elseS : SurfStmt)
  | whileStmt (cond : SurfExpr) (body : SurfStmt)
  | forLoop (var : String) (lo hi : SurfExpr) (body : SurfStmt)
  | comptimeFor (var : String) (lo hi : SurfExpr) (body : SurfStmt)
  | matchStmt (scrut : SurfExpr) (arms : SurfArmList)
      (defaultS : Option SurfStmt)
  | breakStmt
  | returnStmt (e : Option SurfExpr)
  deriving Repr, Inhabited

inductive SurfStmtList where
  | nil
  | cons (hd : SurfStmt) (tl : SurfStmtList)
  deriving Repr, Inhabited

inductive SurfArmList where
  | nil
  | cons (tag : Nat) (body : SurfStmt) (rest : SurfArmList)
  deriving Repr, Inhabited
end

structure SurfFn where
  name : String
  attrs : List String
  params : List (String × Ty)
  retTy : Option Ty
  body : SurfStmt
  deriving Inhabited

structure SurfProg where
  fns : List SurfFn
  deriving Inhabited

/-- Surface segment names to segments. -/
def segmentOfName : String → Option Segment
  | "state" => some .state
  | "input" => some .input
  | "table" => some .table
  | "output" => some .output
  | "eval" => some .evalSeg
  | "scratch" => some .scratch
  | _ => none

def segmentName : Segment → String
  | .state => "state"
  | .input => "input"
  | .table => "table"
  | .output => "output"
  | .evalSeg => "eval"
  | .scratch => "scratch"

end WrelaSpec
