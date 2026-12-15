import WrelaVerify.FloorPrice

/- A learned request is arbitrary, including an out-of-range value or a
   value the current physical balance cannot pay. -/
namespace WrelaVerify.Floor
open WrelaLang WrelaCore ScalarPattern Decision

def settle (request force balance : Int) : Int :=
  if 0 ≤ request ∧ request ≤ 20 ∧ price request force ≤ balance then request else 0

theorem bounded (r f b : Int) : 0 ≤ settle r f b ∧ settle r f b ≤ 20 := by
  unfold settle
  split <;> omega

theorem authorized {r f b : Int} (act : settle r f b ≠ 0) :
    settle r f b = r ∧ 1 ≤ r ∧ r ≤ 20 ∧ 1 ≤ price r f ∧ price r f ≤ b := by
  have cost := price_bounds r f
  unfold settle at act ⊢
  split at act <;> simp_all <;> omega

theorem denied {r f b : Int} (bad : r < 0 ∨ 20 < r ∨ b < price r f) :
    settle r f b = 0 := by
  unfold settle
  split <;> omega

namespace Guard

def env (r f b : Int) : Locals :=
  [("request",.intV r),("force",.intV f),("available",.intV b)]

def knowsPrice (p : TypedDeclProg) := Tariff.checked p = true

def fee : Test
  | .call _ .i32 _ _ "Body__tariff" [x,y] => named "request" x && named "force" y
  | _ => false

theorem fee_value (r f b : Int) :
    Under knowsPrice (env r f b) 17 fee (.intV (price r f)) := by
  intro ctx m e fuel knows depth l ok
  unfold fee at ok
  split at ok <;> try contradiction
  obtain ⟨req,force⟩ := Bool.and_eq_true_iff.mp ok
  have x : ctx.findLocal "request" = some (.intV r) := by
    simp only [EvalCtx.findLocal,l]
    rfl
  have y : ctx.findLocal "force" = some (.intV f) := by
    simp only [EvalCtx.findLocal,l]
    rfl
  obtain ⟨n,rfl⟩ : ∃ n, fuel = n+2 := ⟨fuel-2,by omega⟩
  have a := localArg_sound (ctx:=ctx.childHold "arg0") x req n m
  have c := localArg_sound (ctx:=ctx.childHold "arg1") y force n m
  exact Tariff.call ctx m knows (n+1) (by omega) a c

def decision : Test :=
  branch
    (binary .and .bool
      (binary .and .bool
        (binary .ge .bool (named "request") (number 0))
        (binary .le .bool (named "request") (number 20)))
      (binary .ge .bool (named "available") fee))
    (named "request") (number 0)

theorem exact_decision (r f b : Int) :
    Under knowsPrice (env r f b) 20 decision (.intV (settle r f b)) := by
  have request : Under knowsPrice (env r f b) 1 (named "request") (.intV r) :=
    Under.ofComputes (variable_value rfl)
  have balance : Under knowsPrice (env r f b) 1 (named "available") (.intV b) :=
    Under.ofComputes (variable_value rfl)
  have z : Under knowsPrice (env r f b) 1 (number 0) (.intV 0) :=
    Under.ofComputes (literal _ 0)
  have hi : Under knowsPrice (env r f b) 1 (number 20) (.intV 20) :=
    Under.ofComputes (literal _ 20)
  have eq : DeclVal.intV (settle r f b) =
      (if (decide (r ≥ 0) && decide (r ≤ 20)) && decide (b ≥ price r f)
        then .intV r else .intV 0) := by
    simp [settle,apply_ite DeclVal.intV,and_assoc]
  rw [eq]
  exact selectIn (combineIn .and .bool
    (combineIn .and .bool (combineIn .ge .bool request z) (combineIn .le .bool request hi))
    (combineIn .ge .bool balance (fee_value r f b))) request z

def valid (st : TypedStepDecl) : Bool :=
  decide (st.params = [("request",.i32),("force",.i32),("available",.i32)] ∧ st.retTy = .i32) &&
  decision st.body

def checked (p : TypedDeclProg) : Bool :=
  Tariff.checked p && (p.steps.find? (fun s => s.name == "Body__floor_guard")).any valid

theorem call (ctx : EvalCtx) (m : Mem) {a b c : TypedExpr} {req force available : Int}
    (ok : checked ctx.prog) (fuel : Nat) (depth : 20 ≤ fuel)
    (ha : evalTypedExpr fuel (ctx.childHold "arg0") m a = (.intV req,m))
    (hb : evalTypedExpr fuel (ctx.childHold "arg1") m b = (.intV force,m))
    (hc : evalTypedExpr fuel (ctx.childHold "arg2") m c = (.intV available,m)) :
    evalCall (evalTypedExpr fuel) ctx m .i32 "Body__floor_guard" [a,b,c] =
      (.intV (settle req force available),m) := by
  simp only [checked,Option.any_eq_true,valid,Bool.and_eq_true,decide_eq_true_eq] at ok
  obtain ⟨tariff,st,found,⟨params,_⟩,body⟩ := ok
  let sub := {ctx with locals := env req force available}
  have eval := exact_decision req force available sub m st.body fuel tariff depth rfl body
  let ev := evalTypedExpr fuel
  have args := args_three ctx m ev ha hb hc
  change evalOrdinaryCall ev ctx m .i32 "Body__floor_guard" [a,b,c] = _
  unfold evalOrdinaryCall
  rw [args]
  have plain : evalIntrinsic ctx.prog .i32 "Body__floor_guard"
      [a,b,c] [.intV req,.intV force,.intV available] = none := by rfl
  dsimp only
  rw [show ([DeclVal.intV available,.intV force,.intV req] : List DeclVal).reverse =
      [.intV req,.intV force,.intV available] from rfl,plain,found]
  simp only [params]
  exact eval

end Guard
end WrelaVerify.Floor
