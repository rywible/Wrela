import WrelaVerify.TwinExpr

namespace WrelaVerify.Twin
open WrelaLang WrelaCore Projection FieldEffects

def stmt (p q : TypedDeclProg) : TypedDynStmt → TypedDynStmt → Bool
  | .letS _ _ _ x a, .letS _ _ _ y b => x == y && expr p q 64 a b
  | .store _ _ _ f x t a, .store _ _ _ g y u b =>
    decide (f = g ∧ x = y ∧ t = u) && expr p q 64 a b
  | .shear _ _ _ (.fieldT f x) t op a, .shear _ _ _ (.fieldT g y) u op' b =>
    decide (f = g ∧ x = y ∧ t = u ∧ op = op') && expr p q 64 a b
  | _,_ => false

variable {p q : TypedDeclProg}

variable {k : Nat}

theorem stmt_sound (depth : 64 ≤ k) (ctx : EvalCtx) (m : Mem) {a b : TypedDynStmt} (ok : stmt p q a b) :
    ∃ c n, evalTypedStmt (k + 1) (usingProg ctx p) m a = (usingProg c p,n) ∧
      evalTypedStmt (k + 1) (usingProg ctx q) m b = (usingProg c q,n) := by
  have rhs {u v : TypedExpr} (ha : expr p q 64 u v) :
      evalTypedExpr k ((usingProg ctx p).childHold "rhs") m u =
      evalTypedExpr k ((usingProg ctx q).childHold "rhs") m v :=
    expr_sound depth _ _ ha (ctx.childHold "rhs") m
  unfold stmt at ok
  split at ok <;> try contradiction
  · simp only [Bool.and_eq_true,beq_iff_eq] at ok
    obtain ⟨rfl,test⟩ := ok
    simp only [evalTypedStmt,rhs test]
    exact ⟨ctx.pushLocal _ _,_,rfl,rfl⟩
  · simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
    obtain ⟨⟨rfl,rfl,rfl⟩,test⟩ := ok
    simp only [evalTypedStmt,rhs test]
    exact ⟨ctx,_,rfl,rfl⟩
  · simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
    obtain ⟨⟨rfl,rfl,rfl,rfl⟩,test⟩ := ok
    simp only [evalTypedStmt,rhs test]
    exact ⟨ctx,_,rfl,rfl⟩

theorem body_sound (depth : 64 ≤ k) (ctx : EvalCtx) (m : Mem) (i : Nat) {xs ys : List TypedDynStmt}
    (ok : xs.isEqv ys (stmt p q)) :
    runBody (k + 1) (usingProg ctx p) m i xs = runBody (k + 1) (usingProg ctx q) m i ys := by
  induction xs generalizing ctx m i ys with
  | nil => cases ys <;> first | rfl | contradiction
  | cons s ss ih =>
    cases ys with
    | nil => contradiction
    | cons t ts =>
      obtain ⟨head,rest⟩ := Bool.and_eq_true_iff.mp ok
      obtain ⟨c,n,left,right⟩ := stmt_sound depth (ctx.childHold ("s" ++ toString i)) m head
      simp only [runBody,List.foldl_cons,EvalCtx.childHold,usingProg] at left right ⊢
      have more := ih {c with holdPath := ctx.holdPath} n (i+1) rest
      simp only [runBody,usingProg] at more
      simp only [left,right]
      exact more


def loop (p q : TypedDeclProg) : TypedDynStmt → TypedDynStmt → Bool
  | .forEach _ _ _ x dom a, .forEach _ _ _ y dom' b =>
    decide (x = y ∧ dom = dom' ∧ domainCardOf p.env dom = domainCardOf q.env dom) &&
      a.isEqv b (stmt p q)
  | _,_ => false

theorem loop_sound (depth : 64 ≤ k) (ctx : EvalCtx) (m : Mem) {a b : TypedDynStmt}
    (ok : loop p q a b) :
    (evalTypedStmt (k+2) (usingProg ctx p) m a).2 =
      (evalTypedStmt (k+2) (usingProg ctx q) m b).2 := by
  unfold loop at ok
  split at ok <;> try contradiction
  rename_i _ _ _ x dom xs _ _ _ y dom' ys
  simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
  obtain ⟨⟨rfl,rfl,cards⟩,body⟩ := ok
  let step := fun (prog : TypedDeclProg) (ops : List TypedDynStmt) (mm : Mem) (i : Nat) =>
    runBody (k+1) (usingProg {ctx.pushLocal x (.intV i) with loopFlatIdx :=
      ctx.loopFlatIdx * (Nat.max 1 ((domainCardOf prog.env dom).getD 1)) + i} prog) mm 0 ops
  change (iterationList p ctx.lay m dom).foldl (step p xs) m =
    (iterationList q ctx.lay m dom).foldl (step q ys) m
  have it : iterationList p ctx.lay m dom = iterationList q ctx.lay m dom := by
    simp only [iterationList,cards]
  have st : step p xs = step q ys := by
    funext mm i
    simp only [step,cards]
    exact body_sound depth _ _ _ body
  rw [it,st]


def kernel (p q : TypedDeclProg) (d e : TypedDynamicsDecl) : Bool :=
  decide (d.name = e.name ∧ typesOf p = typesOf q) &&
    match d.body,e.body with
    | [x],[y] => loop p q x y
    | _,_ => false

theorem kernel_sound (lay : SoaLayout) (m : Mem) (i : Nat) {d e : TypedDynamicsDecl}
    (ok : kernel p q d e) :
    executeAt p lay d m i = executeAt q lay e m i := by
  simp only [kernel,Bool.and_eq_true,decide_eq_true_eq] at ok
  obtain ⟨⟨name,types⟩,body⟩ := ok
  split at body <;> try contradiction
  rename_i x y left right
  rw [executeAt,executeAt,left,right,single_body,single_body]
  let c := (root p lay m ("dyn:" ++ d.name ++ "#" ++ toString i)).childHold ("s" ++ toString 0)
  have ctx : (root q lay m ("dyn:" ++ e.name ++ "#" ++ toString i)).childHold ("s" ++ toString 0) =
      usingProg c q := by
    simp only [c,root,EvalCtx.childHold,usingProg,name,types]
  rw [ctx]
  exact loop_sound (k := 1022) (by decide) c m body

end WrelaVerify.Twin
