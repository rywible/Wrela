import WrelaVerify.ScalarPattern

/- Argument evaluation at the actual call-site paths. The resulting
   array in the evaluator is built in reverse order. -/
namespace WrelaVerify.Decision
open WrelaCore WrelaLang ScalarPattern

theorem localArg_sound {ctx : EvalCtx} {name : String} {x : Int}
    (bound : ctx.findLocal name = some (.intV x))
    {e : TypedExpr} (ok : named name e = true) (fuel : Nat) (m : Mem) :
    evalTypedExpr (fuel+1) ctx m e = (.intV x,m) :=
  variable_value (env := ctx.locals) (x:=name) bound ctx m e _ (by omega) rfl ok

theorem args_two (ctx : EvalCtx) (m : Mem) (ev : ExprEvaluator) {a b : TypedExpr}
    {x y : Int}
    (ha : ev (ctx.childHold "arg0") m a = (.intV x,m))
    (hb : ev (ctx.childHold "arg1") m b = (.intV y,m)) :
    evalArgs ev ctx m [a,b] = ([.intV y,.intV x],m,2) := by
  have d0 : "arg" ++ toString (0 : Nat) = "arg0" := rfl
  have d1 : "arg" ++ toString (0+1 : Nat) = "arg1" := rfl
  simp only [evalArgs,List.foldl_cons,List.foldl_nil,d0,d1,ha,hb]

theorem args_three (ctx : EvalCtx) (m : Mem) (ev : ExprEvaluator) {a b c : TypedExpr}
    {x y z : Int}
    (ha : ev (ctx.childHold "arg0") m a = (.intV x,m))
    (hb : ev (ctx.childHold "arg1") m b = (.intV y,m))
    (hc : ev (ctx.childHold "arg2") m c = (.intV z,m)) :
    evalArgs ev ctx m [a,b,c] = ([.intV z,.intV y,.intV x],m,3) := by
  have d0 : "arg" ++ toString (0 : Nat) = "arg0" := rfl
  have d1 : "arg" ++ toString (0+1 : Nat) = "arg1" := rfl
  have d2 : "arg" ++ toString (0+1+1 : Nat) = "arg2" := rfl
  simp only [evalArgs,List.foldl_cons,List.foldl_nil,d0,d1,d2,ha,hb,hc]

end WrelaVerify.Decision
