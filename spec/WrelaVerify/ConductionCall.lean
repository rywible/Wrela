/- The rate must be evaluated on these endpoints of this field in the
   very same previous state used by source execution. -/
import WrelaVerify.ConductionRate
import WrelaVerify.LocalExpr
import WrelaVerify.LedgerExpr

namespace WrelaVerify.Conduction
open WrelaCore WrelaLang Ledger Projection ScalarPattern

def rule (st : TypedStepDecl) : Bool :=
  match st.params, st.body with
  | [(u,.i32),(v,.i32)], .letE _ _ _ _ b _ _ =>
    u != v && b != u && b != v && rate u v b st.body
  | _,_ => false

theorem rule_exact {st : TypedStepDecl} (ok : rule st = true)
    {x y : Int} (hx : Signed x) (hy : Signed y) (m : Mem) (ctx : EvalCtx) (n : Nat) :
    evalTypedExpr (n+6) {ctx with locals := (st.params.map Prod.fst).zip [.intV x,.intV y]}
      m st.body = (.intV (hotFlow x y),m) := by
  unfold rule at ok
  split at ok <;> try contradiction
  rename_i u v _ _ _ _ b _ _ params _
  simp only [Bool.and_eq_true,bne_iff_ne] at ok
  obtain ⟨⟨⟨hu,hb⟩,hv⟩,r⟩ := ok
  rw [params]
  exact rate_exact hu hb hv hx hy _ m _ _ (by omega) rfl r

def previous (lane name : String) : Test
  | .unop _ .i32 _ _ .prev e => access lane name e
  | _ => false

variable {ks : List Key} {name u v : String} {i j : Nat} {ctx : EvalCtx}
  {e : TypedExpr}

theorem previous_exact (valid : Valid ctx.lay ks) (mem : (name,i) ∈ ks)
    (pos : ctx.findLocal u = some (.intV i)) (ok : previous u name e = true)
    (m : Mem) (n : Nat) :
    evalTypedExpr (n+3) ctx m e = (.intV (amount ctx.lay ctx.mPrev (name,i)),m) := by
  unfold previous at ok
  split at ok <;> try contradiction
  unfold access at ok
  split at ok <;> try contradiction
  simp only [Bool.and_eq_true,beq_iff_eq] at ok
  obtain ⟨rfl,rfl⟩ := ok
  simp only [EvalCtx.findLocal] at pos
  simp only [evalTypedExpr,EvalCtx.childHold,EvalCtx.findLocal,pos,ite_true,DeclVal.asInt]
  exact Prod.ext (read_indexed_field valid mem _ _ _ _) rfl

private theorem intrinsic_test (p : TypedDeclProg) (fn : String) (args : List TypedExpr)
    (x y : Int) :
    (evalIntrinsic p .i32 fn args [.intV x,.intV y]).isNone =
    (evalIntrinsic p .i32 fn args [.intV 0,.intV 0]).isNone := by
  unfold evalIntrinsic
  simp only [apply_ite Option.isNone,Option.isNone_some,List.length_cons]

def call (p : TypedDeclProg) (name u v : String) : Test
  | .call _ .i32 _ _ fn [x,y] =>
    ordinary fn && previous u name x && previous v name y &&
    (evalIntrinsic p .i32 fn [x,y] [.intV 0,.intV 0]).isNone &&
    (p.steps.find? (·.name == fn)).any rule
  | _ => false

structure Pair (ctx : EvalCtx) (ks : List Key) (name u v : String) (i j : Nat) : Prop where
  valid : Valid ctx.lay ks
  prior : Safe ctx.lay ks ctx.mPrev
  left : (name,i) ∈ ks
  right : (name,j) ∈ ks
  source : ctx.findLocal u = some (.intV i)
  target : ctx.findLocal v = some (.intV j)
  diff : i ≠ j

theorem Pair.child (h : Pair ctx ks name u v i j) (s : String) :
    Pair (ctx.childHold s) ks name u v i j :=
  ⟨h.valid,h.prior,h.left,h.right,h.source,h.target,h.diff⟩

theorem signed_amount {lay : SoaLayout} {m : Mem} {k : Key}
    (s : Safe lay ks m) (hk : k ∈ ks) : Signed (amount lay m k) := by
  exact ⟨Int.le_trans (by decide) (s.nonneg _ hk),Int.le_trans (s.bounded hk) s.cap⟩

private theorem dispatch (ev : ExprEvaluator) (ctx : EvalCtx) (m : Mem) (fn : String)
    (x y : TypedExpr) (a b : Int) (st : TypedStepDecl)
    (ord : ordinary fn = true)
    (miss : evalIntrinsic ctx.prog .i32 fn [x,y] [.intV a,.intV b] = none)
    (found : ctx.prog.steps.find? (·.name == fn) = some st)
    (px : ev (ctx.childHold "arg0") m x = (.intV a,m))
    (py : ev (ctx.childHold "arg1") m y = (.intV b,m)) :
    evalCall ev ctx m .i32 fn [x,y] =
      ev {ctx with locals := (st.params.map Prod.fst).zip [.intV a,.intV b]} m st.body := by
  have args : evalArgs ev ctx m [x,y] = ([.intV b,.intV a],m,2) := by
    have d0 : "arg" ++ toString (0 : Nat) = "arg0" := rfl
    have d1 : "arg" ++ toString (0+1 : Nat) = "arg1" := rfl
    simp only [evalArgs,List.foldl_cons,List.foldl_nil,d0,d1,px,py]
  rw [ordinary_call _ _ _ _ _ _ ord]
  unfold evalOrdinaryCall
  rw [args]
  dsimp only
  rw [show ([DeclVal.intV b,.intV a] : List DeclVal).reverse = [.intV a,.intV b] from rfl,
    miss,found]

theorem call_exact (h : Pair ctx ks name u v i j) (ok : call ctx.prog name u v e = true)
    (m : Mem) (n : Nat) :
    evalTypedExpr (n+7) ctx m e = (.intV (hotFlow
      (amount ctx.lay ctx.mPrev (name,i)) (amount ctx.lay ctx.mPrev (name,j))),m) := by
  unfold call at ok
  split at ok <;> try contradiction
  rename_i _ _ _ fn x y
  simp only [Bool.and_eq_true,Option.any_eq_true] at ok
  obtain ⟨⟨⟨⟨ord,hx⟩,hy⟩,none⟩,st,found,body⟩ := ok
  let a := amount ctx.lay ctx.mPrev (name,i)
  let b := amount ctx.lay ctx.mPrev (name,j)
  have miss := Option.isNone_iff_eq_none.mp
    ((intrinsic_test ctx.prog fn [x,y] a b).trans none)
  have px := previous_exact (ctx := ctx.childHold "arg0") h.valid h.left h.source hx m (n+3)
  have py := previous_exact (ctx := ctx.childHold "arg1") h.valid h.right h.target hy m (n+3)
  rw [evalTypedExpr]
  exact (dispatch (evalTypedExpr (n+6)) ctx m fn x y a b st ord miss found px py).trans
    (rule_exact body (signed_amount h.prior h.left) (signed_amount h.prior h.right) m ctx n)

/-- Additional right shifts can only decrease a nonnegative offer. -/
def proposal (p : TypedDeclProg) (name u v : String) (rhs : TypedExpr) : Bool :=
  call p name u v rhs ||
    match rhs with
    | .binop _ .i32 _ _ .shr f (.lit _ .i32 _ _ n) => n < 32 && call p name u v f
    | _ => false

theorem reduced {q : Int} {n : Nat} (hn : n < 32) (hq : 0 ≤ q) (hi : q ≤ ceiling) :
    evalBinOp .shr .i32 (.intV q) (.intV (maskDeclInt .i32 n)) =
      .intV (q / ((2^n : Nat) : Int)) := by
  rw [mask_id (by omega) (by unfold ceiling; omega)]
  change DeclVal.intV (maskDeclInt .i32 (q / ((2^((n : Int).natAbs % 32) : Nat) : Int))) = _
  rw [Int.natAbs_natCast,Nat.mod_eq_of_lt hn,mask_id (Int.ediv_nonneg hq (Int.natCast_nonneg _))
    (Int.le_trans (Int.ediv_le_self _ hq) hi)]

theorem proposal_sound (h : Pair ctx ks name u v i j)
    (ok : proposal ctx.prog name u v e = true) (m : Mem) (n : Nat) :
    ∃ q, evalTypedExpr (n+8) ctx m e = (.intV q,m) ∧ 0 ≤ q ∧
      q ≤ amount ctx.lay ctx.mPrev (name,i) / 32 ∧
      (0 < q → 32 * q ≤ amount ctx.lay ctx.mPrev (name,i) - amount ctx.lay ctx.mPrev (name,j)) := by
  let x := amount ctx.lay ctx.mPrev (name,i)
  let y := amount ctx.lay ctx.mPrev (name,j)
  have lo : 0 ≤ x := h.prior.nonneg _ h.left
  have hi : x ≤ ceiling := Int.le_trans (h.prior.bounded h.left) h.prior.cap
  obtain ⟨start,cap,strict⟩ := hotFlow_bound lo (h.prior.nonneg _ h.right)
  unfold proposal at ok
  rcases Bool.or_eq_true_iff.mp ok with direct | shifted
  · exact ⟨hotFlow x y,call_exact h direct m (n+1),start,cap,
      fun hp => (strict (Int.ne_of_gt hp)).1⟩
  split at shifted <;> try contradiction
  rename_i _ _ _ f sp ck sc k
  obtain ⟨hk,hf⟩ := Bool.and_eq_true_iff.mp shifted
  let z := hotFlow x y / ((2^k : Nat) : Int)
  have small : z ≤ hotFlow x y := Int.ediv_le_self _ start
  refine ⟨z,?_,Int.ediv_nonneg start (Int.natCast_nonneg _),Int.le_trans small cap,?_⟩
  · have calcF := call_exact (h.child "l") hf m n
    rw [evalTypedExpr]
    simp only [calcF]
    have val : evalTypedExpr (n+7) (ctx.childHold "r") m
        (.lit sp .i32 ck sc k) = (.intV (maskDeclInt .i32 k),m) := rfl
    rw [val]
    exact Prod.ext (reduced (of_decide_eq_true hk) start
      (Int.le_trans cap (Int.le_trans (Int.ediv_le_self _ lo) hi))) rfl
  · intro hp
    have bound : 32 * hotFlow x y ≤ x - y := (strict (Int.ne_of_gt (Int.lt_of_lt_of_le hp small))).1
    change 32 * z ≤ x-y
    omega

end WrelaVerify.Conduction
