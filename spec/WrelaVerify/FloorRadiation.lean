import WrelaVerify.FloorDebit

namespace WrelaVerify.Floor.Radiation
open WrelaCore WrelaLang Decision ScalarPattern

def sent (cmd : Int) : Int :=
  if cmd == 20 || cmd == 18 then 3 else if cmd == 11 then 1 else 0

def env (cmd : Int) : Locals := [("cmd",.intV cmd)]

def rule : Test :=
  branch (Tariff.codes 20 18) (number 3)
    (branch (Tariff.isCode 11) (number 1) (number 0))

theorem value (c : Int) : Computes (env c) 4 rule (.intV (sent c)) := by
  let loc := env c
  have x : Computes loc 1 (named "cmd") (.intV c) := variable_value rfl
  rw [sent,apply_ite DeclVal.intV,apply_ite DeclVal.intV]
  exact select (combine .or .bool
    (combine .eq .bool x (literal loc 20)) (combine .eq .bool x (literal loc 18)))
    (literal loc 3) (select (combine .eq .bool x (literal loc 11))
      (literal loc 1) (literal loc 0))

def valid (st : TypedStepDecl) : Bool :=
  decide (st.params = [("cmd",.i32)] ∧ st.retTy = .i32) && rule st.body

def checked (p : TypedDeclProg) : Bool :=
  (p.steps.find? (fun s => s.name == "Body__radiated")).any valid

theorem call (ctx : EvalCtx) (m : Mem) {a : TypedExpr} {cmd : Int}
    (ok : checked ctx.prog) (fuel : Nat) (depth : 4 ≤ fuel)
    (ha : evalTypedExpr fuel (ctx.childHold "arg0") m a = (.intV cmd,m)) :
    evalCall (evalTypedExpr fuel) ctx m .i32 "Body__radiated" [a] =
      (.intV (sent cmd),m) := by
  simp only [checked,Option.any_eq_true,valid,Bool.and_eq_true,decide_eq_true_eq] at ok
  obtain ⟨st,found,⟨params,_⟩,body⟩ := ok
  let sub := {ctx with locals := env cmd}
  have eval := value cmd sub m st.body fuel depth rfl body
  let ev := evalTypedExpr fuel
  have args : evalArgs ev ctx m [a] = ([.intV cmd],m,1) := by
    have d0 : "arg" ++ toString (0 : Nat) = "arg0" := rfl
    simp only [ev,evalArgs,List.foldl_cons,List.foldl_nil,d0,ha]
  change evalOrdinaryCall ev ctx m .i32 "Body__radiated" [a] = _
  unfold evalOrdinaryCall
  rw [args]
  have plain : evalIntrinsic ctx.prog .i32 "Body__radiated" [a] [.intV cmd] = none := by rfl
  dsimp only
  rw [show ([DeclVal.intV cmd] : List DeclVal).reverse = [.intV cmd] from rfl,plain,found]
  simp only [params]
  exact eval

def radiation (lane : String) : Test
  | .call _ .i32 _ _ "Body__radiated" [a] => Ledger.access lane "Body__action" a
  | _ => false

theorem read_sent {ctx : EvalCtx} {lane : String} {i : Nat} {ks : List Ledger.Key}
    (h : Ledger.Here ctx lane i) (v : Ledger.Valid ctx.lay ks)
    (action : ("Body__action",i) ∈ ks)
    (cert : checked ctx.prog) (m : Mem)
    (e : TypedExpr) (ok : radiation lane e) (f : Nat) (depth : 16 ≤ f) :
    evalTypedExpr (f+1) ctx m e =
      (.intV (sent (Billing.reading ctx.lay m i "Body__action")),m) := by
  unfold radiation at ok
  split at ok <;> try contradiction
  obtain ⟨n,rfl⟩ : ∃ n, f = n+2 := ⟨f-2,by omega⟩
  rw [evalTypedExpr]
  exact call ctx m cert (n+2) (by omega)
    (Ledger.access_read (ctx:=ctx.childHold "arg0") v action (h.child _) ok n m)

end WrelaVerify.Floor.Radiation
