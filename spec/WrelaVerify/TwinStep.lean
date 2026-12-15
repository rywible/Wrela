import WrelaVerify.TwinCall
import WrelaLang.ShapeLookup

namespace WrelaVerify.Twin
open WrelaLang WrelaCore Projection

/-- Do not treat an unknown callee as pure. Even a seemingly identical
    call may resolve to a different shape in the second world. -/
def target (p q : TypedDeclProg) (test : Pairing) (fn : String) : Bool :=
  match p.steps.find? (fun st => st.name == fn),q.steps.find? (fun st => st.name == fn) with
  | some x, some y => decide (x.params = y.params ∧ x.retTy = y.retTy) && test x.body y.body
  | none, none => (shapeNamed p fn).isNone && (shapeNamed q fn).isNone &&
    decide (p.env.findVariant fn = q.env.findVariant fn)
  | _,_ => false

def call (p q : TypedDeclProg) (test : Pairing) (fn : String) (a b : List TypedExpr) :=
  ordinary fn && decide (a.map TypedExpr.ty = b.map TypedExpr.ty) &&
    a.isEqv b test && target p q test fn

variable {p q : TypedDeclProg} {ev : ExprEvaluator} {test : Pairing} {fn : String}

theorem lookup (ctx : EvalCtx) (ty : DeclTy) (vs : List DeclVal)
    (l : shapeNamed p fn = none) (r : shapeNamed q fn = none)
    (variants : p.env.findVariant fn = q.env.findVariant fn) :
    evalShapeOrVariant (usingProg ctx p) ty fn vs = evalShapeOrVariant (usingProg ctx q) ty fn vs := by
  simp only [evalShapeOrVariant,usingProg,l,r,variants]

theorem step (h : Sound p q ev test) (ctx : EvalCtx) (ty : DeclTy) (vs : List DeclVal) (m : Mem)
    (ok : target p q test fn) :
    (match p.steps.find? (fun st => st.name == fn) with
     | some x => ev {usingProg ctx p with locals := List.zip (x.params.map Prod.fst) vs} m x.body
     | none => (evalShapeOrVariant (usingProg ctx p) ty fn vs,m)) =
    (match q.steps.find? (fun st => st.name == fn) with
     | some x => ev {usingProg ctx q with locals := List.zip (x.params.map Prod.fst) vs} m x.body
     | none => (evalShapeOrVariant (usingProg ctx q) ty fn vs,m)) := by
  unfold target at ok
  split at ok <;> try contradiction
  · rename_i x y left right
    simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
    rw [left,right]
    simp only [ok.1.1]
    exact h _ _ ok.2 {ctx with locals := List.zip (y.params.map Prod.fst) vs} m
  · rename_i left right
    simp only [Bool.and_eq_true,decide_eq_true_eq,Option.isNone_iff_eq_none] at ok
    rw [left,right]
    exact congrArg (·,m) (lookup ctx ty vs ok.1.1 ok.1.2 ok.2)

theorem called (h : Sound p q ev test) (ctx : EvalCtx) (m : Mem) (ty : DeclTy)
    {a b : List TypedExpr} (ok : call p q test fn a b) :
    evalCall ev (usingProg ctx p) m ty fn a = evalCall ev (usingProg ctx q) m ty fn b := by
  simp only [call,Bool.and_eq_true,decide_eq_true_eq] at ok
  obtain ⟨⟨⟨plain,types⟩,args⟩,dest⟩ := ok
  rw [ordinary_call _ _ _ _ _ _ plain,ordinary_call _ _ _ _ _ _ plain]
  unfold evalOrdinaryCall
  rw [arguments h args]
  dsimp only [usingProg]
  rw [intrinsic p q ty fn plain _ _ types]
  split
  · rfl
  · exact step h ctx ty _ _ dest

end WrelaVerify.Twin
