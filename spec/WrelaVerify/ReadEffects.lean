/- Structural read-effect checking on elaborated expressions, including
   calls into the same program. This certificate is independent of values,
   clock phases, register allocation and the hardware schedule. -/
import WrelaIR.ParLower

namespace WrelaVerify.ReadEffects
open WrelaCore WrelaLang WrelaIR

/-- The active sheaf primitive has special handling for the unmapped slice.
    Restrict this case to a named slice until mapped effects are proved. -/
def directSlice : List TypedExpr → Bool
  | [.sliceAll .., .var ..] => true
  | _ => false

/-- The structural budget is distinct from evaluation fuel. Exhaustion
    always rejects. A step body is checked once even when called many times. -/
def readOnly : Nat → TypedExpr → Bool
  | 0, _ => false
  | k+1, e =>
    match e with
    | .lit .. | .boolLit .. | .strLit .. | .var .. | .sliceAll .. => true
    | .unop _ _ _ _ _ x | .indexGet _ _ _ _ _ _ x | .entityField _ _ _ _ _ _ x _
    | .fieldGet _ _ _ _ x _ => readOnly k x
    | .binop _ _ _ _ _ x y | .indexGet2 _ _ _ _ _ _ _ x y
    | .entityField2 _ _ _ _ _ _ _ x y _ | .letE _ _ _ _ _ x y
    | .foldE _ _ _ _ _ _ _ x y | .repeatE _ _ _ _ _ _ x y => readOnly k x && readOnly k y
    | .vec3Lit _ _ _ _ x y z | .ifE _ _ _ _ x y z =>
      readOnly k x && readOnly k y && readOnly k z
    | .matchE _ _ _ _ x arms => readOnly k x && arms.all (fun pr => readOnly k pr.2)
    | .call _ _ _ _ fn args =>
      fn != "ht_put" && (fn != "sheaf_h1" || directSlice args) && args.all (readOnly k)
    | _ => false

def stepsReadOnly (p : TypedDeclProg) : Bool :=
  p.steps.all (fun st => readOnly 256 st.body)

def Preserves (ev : ExprEvaluator) : Prop :=
  ∀ (k : Nat) (ctx : EvalCtx) (m : Mem) (e : TypedExpr),
    stepsReadOnly ctx.prog = true → readOnly k e = true → (ev ctx m e).2 = m

private theorem allCons {α : Type} {p : α → Bool} {x : α} {xs : List α}
    (h : (x :: xs).all p = true) : p x = true ∧ xs.all p = true :=
  Bool.and_eq_true_iff.mp h

private theorem args_preserve (ev : ExprEvaluator) (ih : Preserves ev) (k : Nat)
    (ctx : EvalCtx) (m : Mem) (args : List TypedExpr)
    (hs : stepsReadOnly ctx.prog = true) (ha : args.all (readOnly k) = true) :
    (evalArgs ev ctx m args).2.1 = m := by
  let step := fun (acc : List DeclVal × Mem × Nat) (e : TypedExpr) =>
    let next := ev (ctx.childHold ("arg" ++ toString acc.2.2)) acc.2.1 e
    (next.1 :: acc.1, next.2, acc.2.2 + 1)
  have aux (start : List DeclVal × Mem × Nat) : (args.foldl step start).2.1 = start.2.1 := by
    induction args generalizing start with
    | nil => rfl
    | cons e es rec_ih =>
      obtain ⟨h,ht⟩ := allCons ha
      rw [List.foldl_cons, rec_ih ht]
      exact ih k _ _ e hs h
  exact aux ([],m,0)

private theorem ordinary_preserves (ev : ExprEvaluator) (ih : Preserves ev) (k : Nat)
    (ctx : EvalCtx) (m : Mem) (ty : DeclTy) (fn : String) (args : List TypedExpr)
    (hs : stepsReadOnly ctx.prog = true) (ha : args.all (readOnly k) = true) :
    (evalOrdinaryCall ev ctx m ty fn args).2 = m := by
  have h := args_preserve ev ih k ctx m args hs ha
  unfold evalOrdinaryCall
  dsimp only
  split
  · exact h
  · split
    · rename_i st hst
      have hb := List.all_eq_true.mp hs st (List.mem_of_find?_eq_some hst)
      exact (ih 256 {ctx with locals := (st.params.map Prod.fst).zip (evalArgs ev ctx m args).1.reverse} _ st.body hs hb).trans h
    · exact h

private theorem call_preserves (ev : ExprEvaluator) (ih : Preserves ev) (k : Nat)
    (ctx : EvalCtx) (m : Mem) (ty : DeclTy) (fn : String) (args : List TypedExpr)
    (hs : stepsReadOnly ctx.prog = true) (noPut : fn ≠ "ht_put")
    (sheaf : fn ≠ "sheaf_h1" ∨ directSlice args = true)
    (ha : args.all (readOnly k) = true) :
    (evalCall ev ctx m ty fn args).2 = m := by
  unfold evalCall
  dsimp only
  split
  · rename_i eq
    have h := sheaf.resolve_left (not_not_intro (beq_iff_eq.mp eq))
    unfold directSlice at h
    split at h <;> try contradiction
    dsimp only
    split
    · rfl
    · exact ih k _ _ _ hs (allCons ha).1
  · split
    · split
      · exact ih k _ _ _ hs (allCons (allCons ha).2).1
      · rfl
    · rw [ite_eq_right (fun h => noPut (beq_iff_eq.mp h))]
      split
      · split
        · simp only [List.all_cons, Bool.and_eq_true] at ha
          dsimp only
          rw [ih k (ctx.childHold "arg1") _ _ hs ha.2.1, ih k (ctx.childHold "arg2") _ _ hs ha.2.2.1,
            ih k (ctx.childHold "arg3") _ _ hs ha.2.2.2.1]
        · rfl
      · split
        · split
          · exact ih k _ _ _ hs (allCons (allCons ha).2).1
          · rfl
        · exact ordinary_preserves ev ih k ctx m ty fn args hs ha

private theorem select_preserves (ctx : EvalCtx) (v : DeclVal) (i k : Nat)
    (arms : List (DeclPat × TypedExpr)) (c : EvalCtx) (body : TypedExpr)
    (ha : arms.all (fun pr => readOnly k pr.2) = true)
    (h : selectArm ctx v i arms = some (c,body)) :
    c.prog = ctx.prog ∧ readOnly k body = true := by
  induction arms generalizing i with
  | nil => cases h
  | cons pair rest ih =>
    rcases pair with ⟨pat,e⟩
    obtain ⟨he,ht⟩ := allCons ha
    rw [selectArm.eq_def] at h
    dsimp only at h
    split at h
    · cases h; exact ⟨rfl,he⟩
    · split at h
      · cases h; exact ⟨rfl,he⟩
      · exact ih _ ht h
    · split at h
      · cases h; exact ⟨rfl,he⟩
      · exact ih _ ht h
    · rename_i vnm bind
      split at h
      · rename_i tag pay
        have branch {α : Type} {q : Prop} [Decidable q] {a b x : α} :
            (if q then a else b) = x → a = x ∨ b = x := by
          split
          · exact Or.inl
          · exact Or.inr
        rcases branch h with h | h
        · cases bind <;> cases pay <;> cases h <;> exact ⟨rfl,he⟩
        · exact ih _ ht h
      · exact ih _ ht h

private theorem repeat_preserves (ev : ExprEvaluator) (ih : Preserves ev) (k : Nat)
    (ctx : EvalCtx) (m : Mem) (x : DeclVal) (name : String) (body : TypedExpr)
    (hs : stepsReadOnly ctx.prog = true) (hb : readOnly k body = true) (ns : List Nat) :
    (ns.foldl (fun (v,cur) _ => ev (ctx.pushLocal name v) cur body) (x,m)).2 = m := by
  induction ns generalizing m x with
  | nil => rfl
  | cons n ns rec_ih =>
    rw [List.foldl_cons]
    dsimp only
    generalize h : ev _ _ body = out
    cases out with
    | mk y next =>
      have eq := ih k (ctx.pushLocal name x) m body hs hb
      rw [h] at eq
      exact (rec_ih next y).trans eq

private theorem fold_preserves (ev : ExprEvaluator) (ih : Preserves ev) (k : Nat)
    (ctx : EvalCtx) (m : Mem) (x : DeclVal) (indexVar name : String) (body : TypedExpr)
    (hs : stepsReadOnly ctx.prog = true) (hb : readOnly k body = true) (card : Nat) (ns : List Nat) :
    (ns.foldl (fun (v,cur) i =>
      ev { (ctx.pushLocal indexVar (.intV i)).pushLocal name v with
        loopFlatIdx := ctx.loopFlatIdx * card + i } cur body) (x,m)).2 = m := by
  induction ns generalizing m x with
  | nil => rfl
  | cons n ns rec_ih =>
    rw [List.foldl_cons]
    dsimp only
    generalize h : ev _ _ body = out
    cases out with
    | mk y next =>
      have eq := ih k { (ctx.pushLocal indexVar (.intV n)).pushLocal name x with
        loopFlatIdx := ctx.loopFlatIdx * card + n } m body hs hb
      rw [h] at eq
      exact (rec_ih next y).trans eq

set_option maxHeartbeats 1000000 in
/-- Every expression certified read-only returns the original memory,
    for all local environments, previous frames, types, slots and fuel. -/
theorem readOnly_sound (fuel : Nat) : Preserves (evalTypedExpr fuel) := by
  induction fuel with
  | zero => intro _ _ _ _ _ _; rfl
  | succ f ih =>
    intro k ctx m e hs h
    cases k with
    | zero => cases h
    | succ k =>
      cases e <;> simp only [readOnly, Bool.and_eq_true] at h
      case lit | boolLit | strLit | sliceAll => rfl
      case var => exact evalTypedExpr_pure_mem (f+1) ctx m _ rfl
      case vec3Lit x y z =>
        exact ((ih k (ctx.childHold "z") _ z hs h.2).trans
          (ih k (ctx.childHold "y") _ y hs h.1.2)).trans (ih k (ctx.childHold "x") m x hs h.1.1)
      case binop x y =>
        exact (ih k (ctx.childHold "r") _ y hs h.2).trans (ih k (ctx.childHold "l") m x hs h.1)
      case unop op x =>
        cases op with
        | prev => rfl
        | hold => rw [evalTypedExpr]; dsimp only; split <;> rfl
        | neg =>
          cases x with
          | lit => rfl
          | _ => exact ih k (ctx.childHold "a") m _ hs h
        | not | bitNot => exact ih k (ctx.childHold "a") m x hs h
      case indexGet x | entityField x _ | fieldGet x _ =>
        exact ih k (ctx.childHold "i") m x hs h
      case indexGet2 x y | entityField2 x y _ =>
        exact (ih k (ctx.childHold "i2") _ y hs h.2).trans (ih k (ctx.childHold "i1") m x hs h.1)
      case letE v x y =>
        exact (ih k ((ctx.childHold "b").pushLocal v _) _ y hs h.2).trans
          (ih k (ctx.childHold "v") m x hs h.1)
      case ifE x y z =>
        rw [evalTypedExpr]
        dsimp only
        split
        · exact (ih k (ctx.childHold "t") _ y hs h.1.2).trans (ih k (ctx.childHold "c") m x hs h.1.1)
        · exact (ih k (ctx.childHold "e") _ z hs h.2).trans (ih k (ctx.childHold "c") m x hs h.1.1)
      case matchE x arms =>
        rw [evalTypedExpr]
        dsimp only
        have hmem := ih k (ctx.childHold "s") m x hs h.1
        split
        · rename_i c body hb
          obtain ⟨hc,he⟩ := select_preserves _ _ _ _ _ c body h.2 hb
          exact (ih k c _ body (hc.symm ▸ hs) he).trans hmem
        · exact hmem
      case foldE v dom name x body =>
        rw [evalTypedExpr]
        dsimp only
        exact (fold_preserves _ ih k (ctx.childHold "b") _ _ v name body hs h.2
          (max 1 ((domainCardOf ctx.prog.env dom).getD 1)) _).trans
          (ih k (ctx.childHold "i") m x hs h.1)
      case repeatE n name x body =>
        exact (repeat_preserves _ ih k (ctx.childHold "b") _ _ name body hs h.2
          (List.range n)).trans (ih k (ctx.childHold "i") m x hs h.1)
      case call ty _ _ fn args =>
        simp only [bne_iff_ne, Bool.or_eq_true] at h
        exact call_preserves _ ih k ctx m ty fn args hs h.1.1 h.1.2 h.2
      all_goals contradiction

end WrelaVerify.ReadEffects
