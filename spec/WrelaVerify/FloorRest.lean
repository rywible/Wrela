import WrelaVerify.FloorPass

/- Rest is the only transfer back into charge. A non-rest action
   cannot acquire a refund through a redefinition of this step. -/
namespace WrelaVerify.Floor.Rest
open WrelaCore WrelaLang Decision ScalarPattern

def draw (cmd available stock : Int) : Int :=
  if (cmd == 0 && decide (available ≤ 60)) && decide (stock ≥ 4) then 4 else 0

def env (cmd available stock : Int) : Locals :=
  [("cmd",.intV cmd),("available",.intV available),("stock",.intV stock)]

def rule : Test :=
  branch (binary .and .bool
    (binary .and .bool
      (binary .eq .bool (named "cmd") (number 0))
      (binary .le .bool (named "available") (number 60)))
    (binary .ge .bool (named "stock") (number 4)))
    (number 4) (number 0)

theorem rule_value (c b r : Int) :
    Computes (env c b r) 5 rule (.intV (draw c b r)) := by
  let loc := env c b r
  have x : Computes loc 1 (named "cmd") (.intV c) := variable_value rfl
  have y : Computes loc 1 (named "available") (.intV b) := variable_value rfl
  have z : Computes loc 1 (named "stock") (.intV r) := variable_value rfl
  have lo := literal loc 0
  have hi := literal loc 4
  rw [draw,apply_ite DeclVal.intV]
  exact select (combine .and .bool
    (combine .and .bool (combine .eq .bool x lo) (combine .le .bool y (literal loc 60)))
    (combine .ge .bool z hi)) hi lo

theorem no_refund {c : Int} (act : c ≠ 0) (b r : Int) : draw c b r = 0 := by
  simp [draw,act]

def valid (st : TypedStepDecl) : Bool :=
  decide (st.params = [("cmd",.i32),("available",.i32),("stock",.i32)] ∧ st.retTy = .i32) &&
  rule st.body

def checked (p : TypedDeclProg) : Bool :=
  (p.steps.find? (fun s => s.name == "Body__rest")).any valid

theorem call (ctx : EvalCtx) (m : Mem) {a b c : TypedExpr} {cmd balance reserve : Int}
    (ok : checked ctx.prog) (fuel : Nat) (depth : 5 ≤ fuel)
    (ha : evalTypedExpr fuel (ctx.childHold "arg0") m a = (.intV cmd,m))
    (hb : evalTypedExpr fuel (ctx.childHold "arg1") m b = (.intV balance,m))
    (hc : evalTypedExpr fuel (ctx.childHold "arg2") m c = (.intV reserve,m)) :
    evalCall (evalTypedExpr fuel) ctx m .i32 "Body__rest" [a,b,c] =
      (.intV (draw cmd balance reserve),m) := by
  simp only [checked,Option.any_eq_true,valid,Bool.and_eq_true,decide_eq_true_eq] at ok
  obtain ⟨st,found,⟨params,_⟩,body⟩ := ok
  let sub := {ctx with locals := env cmd balance reserve}
  have eval := rule_value cmd balance reserve sub m st.body fuel depth rfl body
  let ev := evalTypedExpr fuel
  have args := args_three ctx m ev ha hb hc
  change evalOrdinaryCall ev ctx m .i32 "Body__rest" [a,b,c] = _
  unfold evalOrdinaryCall
  rw [args]
  have plain : evalIntrinsic ctx.prog .i32 "Body__rest" [a,b,c]
      [.intV cmd,.intV balance,.intV reserve] = none := by rfl
  dsimp only
  rw [show ([DeclVal.intV reserve,.intV balance,.intV cmd] : List DeclVal).reverse =
    [.intV cmd,.intV balance,.intV reserve] from rfl,plain,found]
  simp only [params]
  exact eval

end WrelaVerify.Floor.Rest
