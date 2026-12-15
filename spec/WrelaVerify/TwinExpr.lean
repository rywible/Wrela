import WrelaVerify.TwinStep

/- Relate the evaluator on the same memory under two typed programs.
   Coverage of owner-local memory is a separate theorem. Never compare
   source locations to decide semantic agreement. -/
namespace WrelaVerify.Twin
open WrelaCore WrelaLang Projection

def form (p q : TypedDeclProg) (sub : Pairing) : Pairing
  | .lit _ t _ _ n, .lit _ u _ _ m => decide (t = u ∧ n = m)
  | .boolLit _ _ _ a, .boolLit _ _ _ b => a == b
  | .var _ _ _ _ x, .var _ _ _ _ y =>
    decide (x = y ∧ p.env.findVariant x = q.env.findVariant x)
  | .unop _ t _ _ .neg (.lit _ _ _ _ n), .unop _ u _ _ .neg (.lit _ _ _ _ m) =>
    decide (t = u ∧ n = m)
  | .unop _ _ _ _ .not a, .unop _ _ _ _ .not b => sub a b
  | .unop _ t _ _ .bitNot a, .unop _ u _ _ .bitNot b => decide (t = u) && sub a b
  | .binop _ t _ _ op a b, .binop _ u _ _ op' c d =>
    decide (t = u ∧ op = op') && sub a c && sub b d
  | .letE _ _ _ _ x a b, .letE _ _ _ _ y c d => x == y && sub a c && sub b d
  | .ifE _ _ _ _ a b c, .ifE _ _ _ _ d e f => sub a d && sub b e && sub c f
  | .indexGet _ t _ _ f dom a, .indexGet _ u _ _ g dom' b =>
    decide (t = u ∧ f = g ∧ dom = dom' ∧ domainCardOf p.env dom = domainCardOf q.env dom) && sub a b
  | .foldE _ _ _ _ x dom acc a b, .foldE _ _ _ _ y dom' name c d =>
    decide (x = y ∧ dom = dom' ∧ acc = name ∧ domainCardOf p.env dom = domainCardOf q.env dom) &&
      sub a c && sub b d
  | .call _ t _ _ fn a, .call _ u _ _ gn b =>
    decide (t = u ∧ fn = gn) && call p q sub fn a b
  | _,_ => false

def expr (p q : TypedDeclProg) : Nat → Pairing
  | 0 => fun _ _ => false
  | k+1 => form p q (expr p q k)

variable {p q : TypedDeclProg} {k : Nat} {sub : Pairing}

theorem fold_value (h : Sound p q (evalTypedExpr k) sub) (ctx : EvalCtx) (x acc : String)
    (c : Nat) (xs : List Nat) (init : DeclVal × Mem) {a b : TypedExpr} (ok : sub a b) :
    xs.foldl (fun (v,m) i => evalTypedExpr k (foldCtx (usingProg ctx p) x acc c i v) m a) init =
      xs.foldl (fun (v,m) i => evalTypedExpr k (foldCtx (usingProg ctx q) x acc c i v) m b) init := by
  have body : (fun (r : DeclVal × Mem) (i : Nat) =>
      evalTypedExpr k (foldCtx (usingProg ctx p) x acc c i r.1) r.2 a) =
      (fun r i => evalTypedExpr k (foldCtx (usingProg ctx q) x acc c i r.1) r.2 b) := by
    funext r i
    exact h a b ok (foldCtx ctx x acc c i r.1) r.2
  exact congrArg (fun f => xs.foldl f init) body


theorem form_sound (h : Sound p q (evalTypedExpr k) sub) :
    Sound p q (evalTypedExpr (k+1)) (form p q sub) := by
  intro a b ok ctx m
  have child (name : String) {u v : TypedExpr} (ha : sub u v) (mem : Mem) :
      evalTypedExpr k ((usingProg ctx p).childHold name) mem u =
      evalTypedExpr k ((usingProg ctx q).childHold name) mem v :=
    h u v ha (ctx.childHold name) mem
  unfold form at ok
  split at ok <;> try contradiction
  · obtain ⟨rfl,rfl⟩ := of_decide_eq_true ok
    rfl
  · have eq := eq_of_beq ok
    subst_vars
    rfl
  · obtain ⟨rfl,same⟩ := of_decide_eq_true ok
    simp only [evalTypedExpr,usingProg,EvalCtx.findLocal,same]
  · obtain ⟨rfl,rfl⟩ := of_decide_eq_true ok
    rfl
  · simp only [evalTypedExpr,child "a" ok]
  · simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
    obtain ⟨rfl,subOk⟩ := ok
    simp only [evalTypedExpr,child "a" subOk]
  · simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
    obtain ⟨⟨⟨rfl,rfl⟩,left⟩,right⟩ := ok
    simp only [evalTypedExpr,child "l" left,child "r" right]
  · simp only [Bool.and_eq_true,beq_iff_eq] at ok
    obtain ⟨⟨rfl,val⟩,body⟩ := ok
    simp only [evalTypedExpr,child "v" val]
    exact h _ _ body ((ctx.childHold "b").pushLocal _ _) _
  · simp only [Bool.and_eq_true] at ok
    obtain ⟨⟨cond,yes⟩,no⟩ := ok
    simp only [evalTypedExpr,child "c" cond,child "t" yes,child "e" no]
  · simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
    obtain ⟨⟨rfl,rfl,rfl,same⟩,idx⟩ := ok
    simp only [evalTypedExpr,child "i" idx]
    simp only [readIndexed,usingProg,same]
    rfl
  · simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
    obtain ⟨⟨⟨rfl,rfl,rfl,same⟩,init⟩,body⟩ := ok
    simp only [evalTypedExpr,child "i" init]
    simp only [usingProg,same]
    exact fold_value h ctx _ _ _ _ _ body
  · simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
    obtain ⟨⟨rfl,rfl⟩,dest⟩ := ok
    rw [evalTypedExpr,evalTypedExpr]
    exact called h ctx m _ dest

theorem expr_sound {n fuel : Nat} (depth : n ≤ fuel) :
    Sound p q (evalTypedExpr fuel) (expr p q n) := by
  induction n generalizing fuel with
  | zero => intro a b ok; contradiction
  | succ n ih =>
    cases fuel with
    | zero => omega
    | succ f => exact form_sound (ih (Nat.le_of_succ_le_succ depth))

end WrelaVerify.Twin
