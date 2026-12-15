import WrelaVerify.PrivateHistory

/- Compare two different linked worlds. Spans may move with scene
   geometry. The checker follows actual step lookup and binding order. -/
namespace WrelaVerify.Twin
open WrelaLang WrelaCore Projection

def usingProg (ctx : EvalCtx) (p : TypedDeclProg) := {ctx with prog := p}

def Equivalent (p q : TypedDeclProg) (ev : ExprEvaluator) (a b : TypedExpr) : Prop :=
  ∀ ctx m, ev (usingProg ctx p) m a = ev (usingProg ctx q) m b

abbrev Pairing := TypedExpr → TypedExpr → Bool

def Sound (p q : TypedDeclProg) (ev : ExprEvaluator) (test : Pairing) : Prop :=
  ∀ a b, test a b → Equivalent p q ev a b

variable {p q : TypedDeclProg} {ev : ExprEvaluator} {test : Pairing}

theorem arguments (sound : Sound p q ev test) {xs ys : List TypedExpr}
    (args : xs.isEqv ys test) (ctx : EvalCtx) (m : Mem) :
    evalArgs ev (usingProg ctx p) m xs = evalArgs ev (usingProg ctx q) m ys := by
  let step := fun (prog : TypedDeclProg) (r : List DeclVal × Mem × Nat) (e : TypedExpr) =>
    let (v,n) := ev ((usingProg ctx prog).childHold ("arg" ++ toString r.2.2)) r.2.1 e
    (v::r.1,n,r.2.2+1)
  have equal : ∀ init, xs.foldl (step p) init = ys.foldl (step q) init := by
    induction xs generalizing ys with
    | nil => cases ys <;> first | exact fun _ => rfl | contradiction
    | cons x xs ih =>
      cases ys with
      | nil => contradiction
      | cons y ys =>
        obtain ⟨h,t⟩ := Bool.and_eq_true_iff.mp args
        intro init
        have head : step p init x = step q init y :=
          congrArg (fun r => (r.1 :: init.1,r.2,init.2.2+1))
            (sound x y h (ctx.childHold ("arg" ++ toString init.2.2)) init.2.1)
        rw [List.foldl_cons,List.foldl_cons,head]
        exact ih t _
  exact equal ([],m,0)

/-- Scalar popcount reads its argument type, even on equal argument
    values. Retain that constraint in the paired checker. -/
theorem intrinsic (p q : TypedDeclProg) (ty : DeclTy) (fn : String)
    (plain : ordinary fn) (xs ys : List TypedExpr) (types : xs.map TypedExpr.ty = ys.map TypedExpr.ty)
    (vs : List DeclVal) :
    evalIntrinsic p ty fn xs vs = evalIntrinsic q ty fn ys vs := by
  have no : (fn == "sdf_luma8") = false := by
    simp only [ordinary,Bool.and_eq_true,bne_iff_ne] at plain
    exact beq_eq_false_iff_ne.mpr plain.1.1.1.1.2
  unfold evalIntrinsic
  simp only [no,Bool.false_eq_true,ite_false,types]

end WrelaVerify.Twin
