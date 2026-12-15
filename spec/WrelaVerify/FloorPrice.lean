import WrelaVerify.DecisionPattern
import WrelaVerify.LedgerExpr

namespace WrelaVerify.Floor
open WrelaLang WrelaCore Decision ScalarPattern

def demand (force : Int) := max 1 (min 4 force)

/-- Independent price specification in mathematical integers. -/
def price (cmd force : Int) : Int :=
  if cmd == 0 then 1
  else if cmd ≤ 8 then 1 + demand force
  else if cmd == 9 || cmd == 10 then 2
  else if cmd == 11 then 2 + demand force
  else if cmd == 12 || cmd == 13 then 1
  else if cmd == 14 then 4
  else if cmd == 18 then 5
  else if cmd == 20 then 4 else 2

theorem demand_bounds (force : Int) : 1 ≤ demand force ∧ demand force ≤ 4 := by
  unfold demand
  omega

theorem price_bounds (cmd force : Int) : 1 ≤ price cmd force ∧ price cmd force ≤ 6 := by
  have h := demand_bounds force
  unfold price
  repeat' first | omega | split

namespace Tariff

def env (cmd force : Int) : Locals := [("cmd",.intV cmd),("force",.intV force)]

def scale : Test
  | .call _ .i32 _ _ "clamp" [v,.lit _ .i32 _ _ 1,.lit _ .i32 _ _ 4] => named "force" v
  | _ => false

theorem scale_value (cmd force : Int) :
    Computes (env cmd force) 2 scale (.intV (demand force)) := by
  intro ctx m e fuel depth l ok
  unfold scale at ok
  split at ok <;> try contradiction
  rename_i sp ck sc v low lk lsc high hk hsc
  obtain ⟨n,rfl⟩ : ∃ n, fuel = n+2 := ⟨fuel-2,by omega⟩
  let lo := TypedExpr.lit low .i32 lk lsc 1
  let hi := TypedExpr.lit high .i32 hk hsc 4
  let ev := evalTypedExpr (n+1)
  have bound : ctx.findLocal "force" = some (.intV force) := by
    simp only [EvalCtx.findLocal,l]
    rfl
  have read := localArg_sound (ctx:=ctx.childHold "arg0") bound ok n m
  have args := args_three ctx m ev read (b:=lo) (c:=hi) (y:=1) (z:=4) rfl rfl
  change evalOrdinaryCall ev ctx m .i32 "clamp" [v,lo,hi] = _
  unfold evalOrdinaryCall
  rw [args]
  rfl

def isCode (n : Nat) := binary .eq .bool (named "cmd") (number n)
def codes (a b : Nat) := binary .or .bool (isCode a) (isCode b)

def cost : Test :=
  branch (isCode 0) (number 1) <|
  branch (binary .le .bool (named "cmd") (number 8))
     (binary .add .i32 (number 1) scale) <|
  branch (codes 9 10) (number 2) <|
  branch (isCode 11) (binary .add .i32 (number 2) scale) <|
  branch (codes 12 13) (number 1) <|
  branch (isCode 14) (number 4) <|
  branch (isCode 18) (number 5) <|
  branch (isCode 20) (number 4) (number 2)

def costValue (cmd force : Int) : DeclVal :=
    if cmd == 0 then .intV 1
    else if decide (cmd ≤ 8) then .intV (maskDeclInt .i32 (1 + demand force))
    else if cmd == 9 || cmd == 10 then .intV 2
    else if cmd == 11 then .intV (maskDeclInt .i32 (2 + demand force))
    else if cmd == 12 || cmd == 13 then .intV 1
    else if cmd == 14 then .intV 4
    else if cmd == 18 then .intV 5
    else if cmd == 20 then .intV 4 else .intV 2

theorem cost_value (cmd force : Int) :
    costValue cmd force = .intV (price cmd force) := by
  have bound := demand_bounds force
  have a : maskDeclInt .i32 (1 + demand force) = 1 + demand force :=
    Ledger.mask_id (by omega) (by unfold Ledger.ceiling; omega)
  have b : maskDeclInt .i32 (2 + demand force) = 2 + demand force :=
    Ledger.mask_id (by omega) (by unfold Ledger.ceiling; omega)
  simp only [costValue,a,b,price,decide_eq_true_eq,apply_ite DeclVal.intV]

theorem exact_cost (cmd force : Int) :
    Computes (env cmd force) 10 cost (.intV (price cmd force)) := by
  let loc := env cmd force
  have x : Computes loc 1 (named "cmd") (.intV cmd) := variable_value rfl
  have one := literal loc 1
  have two := literal loc 2
  have four := literal loc 4
  have eq := fun i => combine .eq .bool x (literal loc i)
  have either := fun i j => combine .or .bool (eq i) (eq j)
  have scaled := scale_value cmd force
  rw [← cost_value]
  exact select (eq 0) one <|
    select (combine .le .bool x (literal loc 8)) (combine .add .i32 one scaled) <|
    select (either 9 10) two <|
    select (eq 11) (combine .add .i32 two scaled) <|
    select (either 12 13) one <|
    select (eq 14) four <|
    select (eq 18) (literal loc 5) <|
    select (eq 20) four two

def valid (st : TypedStepDecl) : Bool :=
  decide (st.params = [("cmd",.i32),("force",.i32)] ∧ st.retTy = .i32) &&
  cost st.body

def checked (p : TypedDeclProg) : Bool :=
  (p.steps.find? (fun s => s.name == "Body__tariff")).any valid

theorem call (ctx : EvalCtx) (m : Mem) {a b : TypedExpr} {cmd force : Int}
    (ok : checked ctx.prog) (fuel : Nat) (depth : 16 ≤ fuel)
    (ha : evalTypedExpr fuel (ctx.childHold "arg0") m a = (.intV cmd,m))
    (hb : evalTypedExpr fuel (ctx.childHold "arg1") m b = (.intV force,m)) :
    evalCall (evalTypedExpr fuel) ctx m .i32 "Body__tariff" [a,b] =
      (.intV (price cmd force),m) := by
  simp only [checked,Option.any_eq_true,valid,Bool.and_eq_true,decide_eq_true_eq] at ok
  obtain ⟨st,found,⟨params,_⟩,body⟩ := ok
  let sub := {ctx with locals := env cmd force}
  have eval := exact_cost cmd force sub m st.body fuel (by omega) rfl body
  let ev := evalTypedExpr fuel
  have args := args_two ctx m ev ha hb
  change evalOrdinaryCall ev ctx m .i32 "Body__tariff" [a,b] = _
  unfold evalOrdinaryCall
  rw [args]
  have plain : evalIntrinsic ctx.prog .i32 "Body__tariff" [a,b] [.intV cmd,.intV force] = none := by rfl
  dsimp only
  rw [show ([DeclVal.intV force,.intV cmd] : List DeclVal).reverse = [.intV cmd,.intV force] from rfl,
    plain,found]
  simp only [params]
  exact eval

end Tariff
end WrelaVerify.Floor
