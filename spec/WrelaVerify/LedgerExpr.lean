/- Read-only proposals are untrusted. The checked request bounds the
   actual integer amount by the current source balance. -/
import WrelaVerify.LedgerMemory

namespace WrelaVerify.Ledger
open WrelaCore WrelaLang FieldEffects ReadEffects

structure Here (ctx : EvalCtx) (lane : String) (i : Nat) : Prop where
  current : ctx.inPrev = false
  owner : ctx.findLocal lane = some (.intV i)
  pureSteps : stepsReadOnly ctx.prog = true

theorem Here.child {ctx : EvalCtx} {lane : String} {i : Nat} (h : Here ctx lane i) (s : String) :
    Here (ctx.childHold s) lane i := ⟨h.current,h.owner,h.pureSteps⟩

theorem Here.save {ctx : EvalCtx} {lane : String} {i : Nat} (h : Here ctx lane i)
    {name : String} (fresh : name ≠ lane) (q : Int) :
    Here (ctx.pushLocal name (.intV q)) lane i ∧
    (ctx.pushLocal name (.intV q)).findLocal name = some (.intV q) := by
  refine ⟨⟨h.current,?_,h.pureSteps⟩,?_⟩
  · have g := h.owner
    simp [EvalCtx.findLocal,EvalCtx.pushLocal,fresh] at g ⊢
    exact g
  · simp [EvalCtx.findLocal,EvalCtx.pushLocal]

def access (lane name : String) : TypedExpr → Bool
  | .indexGet _ .i32 _ _ x _ (.var _ _ _ _ y) => x == name && y == lane
  | _ => false

variable {ctx : EvalCtx} {i : Nat} {lane name varName : String}
  {ks : List Key} {m : Mem} {e : TypedExpr}

theorem access_read (v : Valid ctx.lay ks) (mem : (name,i) ∈ ks)
    (h : Here ctx lane i) (ok : access lane name e = true) (fuel : Nat) (m : Mem) :
    evalTypedExpr (fuel+2) ctx m e = (.intV (amount ctx.lay m (name,i)),m) := by
  unfold access at ok
  split at ok <;> try contradiction
  simp only [Bool.and_eq_true,beq_iff_eq] at ok
  obtain ⟨rfl,rfl⟩ := ok
  have localVar := h.owner
  simp only [EvalCtx.findLocal] at localVar
  simp only [evalTypedExpr,EvalCtx.childHold,EvalCtx.findLocal,localVar,h.current,
    Bool.false_eq_true,ite_false,DeclVal.asInt]
  exact Prod.ext (read_indexed_field v mem _ _ _ _) rfl

def request (lane name : String) : TypedExpr → Bool
  | .call _ .i32 _ _ "clamp" [expr,.lit _ .i32 _ _ 0,hi] =>
    readOnly 256 expr && access lane name hi
  | _ => false

theorem clamp_call (ctx : EvalCtx) (m : Mem) (ev : ExprEvaluator) (a b c : TypedExpr)
    (x y z : DeclVal)
    (ha : ev (ctx.childHold "arg0") m a = (x,m))
    (hb : ev (ctx.childHold "arg1") m b = (y,m))
    (hc : ev (ctx.childHold "arg2") m c = (z,m)) :
    evalCall ev ctx m .i32 "clamp" [a,b,c] =
      (.intV (max y.asInt (min z.asInt x.asInt)),m) := by
  have args : evalArgs ev ctx m [a,b,c] = ([z,y,x],m,3) := by
    have d0 : "arg" ++ toString (0 : Nat) = "arg0" := rfl
    have d1 : "arg" ++ toString (0+1 : Nat) = "arg1" := rfl
    have d2 : "arg" ++ toString (0+1+1 : Nat) = "arg2" := rfl
    simp only [evalArgs,List.foldl_cons,List.foldl_nil,d0,d1,d2,ha,hb,hc]
  change evalOrdinaryCall ev ctx m .i32 "clamp" [a,b,c] = _
  unfold evalOrdinaryCall
  rw [args]
  rfl

theorem request_sound (v : Valid ctx.lay ks) (mem : (name,i) ∈ ks)
    (s : Safe ctx.lay ks m) (h : Here ctx lane i)
    (ok : request lane name e = true) (fuel : Nat) :
    ∃ q, evalTypedExpr (fuel+3) ctx m e = (.intV q,m) ∧ 0 ≤ q ∧ q ≤ amount ctx.lay m (name,i) := by
  unfold request at ok
  split at ok <;> try contradiction
  rename_i sp clock scope expr zsp zck zsc hi
  obtain ⟨quiet,read⟩ := Bool.and_eq_true_iff.mp ok
  have upper := access_read (ctx := ctx.childHold "arg2") v mem (h.child "arg2") read fuel m
  let ev := evalTypedExpr (fuel+2)
  let result := ev (ctx.childHold "arg0") m expr
  have first : result = (result.1,m) := Prod.ext rfl
    (readOnly_sound (fuel+2) 256 (ctx.childHold "arg0") m expr h.pureSteps quiet)
  let q := max 0 (min (amount ctx.lay m (name,i)) result.1.asInt)
  refine ⟨q,?_,Int.le_max_left _ _,Int.max_le.mpr ⟨s.nonneg _ mem, Int.min_le_left _ _⟩⟩
  exact clamp_call ctx m ev expr (.lit zsp .i32 zck zsc 0) hi result.1 (.intV 0) _
    first rfl upper

end WrelaVerify.Ledger
