/- Compositional patterns on elaborated syntax. A pattern denotes a
   judgement on the source evaluator, with an explicit depth bound.
   Binops, masking, binding and branches use the source operations. -/
import WrelaLang.DeclEval

namespace WrelaVerify.ScalarPattern
open WrelaCore WrelaLang

abbrev Test := TypedExpr → Bool
abbrev Locals := List (String × DeclVal)

def Computes (env : Locals) (depth : Nat) (test : Test) (v : DeclVal) : Prop :=
  ∀ (ctx : EvalCtx) (m : Mem) (e : TypedExpr) (fuel : Nat),
    depth ≤ fuel → ctx.locals = env → test e = true → evalTypedExpr fuel ctx m e = (v,m)

def number (n : Nat) : Test
  | .lit _ .i32 _ _ i => i == n
  | _ => false

def named (x : String) : Test
  | .var _ _ _ _ y => y == x
  | _ => false

def binary (op : DeclBinOp) (ty : DeclTy) (a b : Test) : Test
  | .binop _ t _ _ o x y => decide (o = op ∧ t = ty) && a x && b y
  | _ => false

def branch (c a b : Test) : Test
  | .ifE _ _ _ _ x y z => c x && a y && b z
  | _ => false

def bind (name : String) (a b : Test) : Test
  | .letE _ _ _ _ x y z => x == name && a y && b z
  | _ => false

variable {env : Locals} {k n d : Nat} {x : String}
  {c a b : Test} {cond u v : DeclVal}

theorem literal (env : Locals) (i : Nat) :
    Computes env 1 (number i) (.intV (maskDeclInt .i32 i)) := by
  intro ctx m e fuel h _ ok
  unfold number at ok
  split at ok <;> try contradiction
  cases fuel with
  | zero => omega
  | succ f => rw [beq_iff_eq.mp ok]; rfl

theorem variable_value (h : (env.find? (fun p => p.1 == x)).map Prod.snd = some v) :
    Computes env 1 (named x) v := by
  intro ctx m e fuel depth l ok
  unfold named at ok
  split at ok <;> try contradiction
  cases fuel with
  | zero => omega
  | succ f =>
    rw [beq_iff_eq.mp ok,evalTypedExpr]
    simp only [EvalCtx.findLocal,l,h]

/-- A called decision can require an independently checked property of
    its enclosing program. No bound on memory or argument values is added. -/
def Under (assumes : TypedDeclProg → Prop) (env : Locals) (depth : Nat) (test : Test)
    (v : DeclVal) : Prop :=
  ∀ (ctx : EvalCtx) (m : Mem) (e : TypedExpr) (fuel : Nat),
    assumes ctx.prog → depth ≤ fuel → ctx.locals = env → test e = true →
      evalTypedExpr fuel ctx m e = (v,m)

variable {assumes : TypedDeclProg → Prop}

theorem Under.ofComputes (h : Computes env k a u) : Under assumes env k a u :=
  fun ctx m e f _ => h ctx m e f

theorem combineIn (op : DeclBinOp) (ty : DeclTy)
    (p : Under assumes env k a u) (q : Under assumes env n b v) :
    Under assumes env (max k n + 1) (binary op ty a b) (evalBinOp op ty u v) := by
  intro ctx m e fuel inside depth l ok
  unfold binary at ok
  split at ok <;> try contradiction
  rename_i _ _ _ _ _ left right
  simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
  obtain ⟨⟨⟨rfl,rfl⟩,hl⟩,hr⟩ := ok
  cases fuel with
  | zero => omega
  | succ f =>
    rw [evalTypedExpr]
    simp only [p (ctx.childHold "l") m left f inside (by omega) l hl,
      q (ctx.childHold "r") m right f inside (by omega) l hr]

theorem selectIn (r : Under assumes env d c cond) (p : Under assumes env k a u) (q : Under assumes env n b v) :
    Under assumes env (max d (max k n) + 1) (branch c a b) (if cond.asBool then u else v) := by
  intro ctx m e fuel inside depth l ok
  unfold branch at ok
  split at ok <;> try contradiction
  rename_i _ _ _ _ guard left right
  obtain ⟨⟨hg,hl⟩,hr⟩ := (by simpa only [Bool.and_eq_true] using ok :
    (c guard = true ∧ a left = true) ∧ b right = true)
  cases fuel with
  | zero => omega
  | succ f =>
    rw [evalTypedExpr]
    simp only [r (ctx.childHold "c") m guard f inside (by omega) l hg,
      p (ctx.childHold "t") m left f inside (by omega) l hl,
      q (ctx.childHold "e") m right f inside (by omega) l hr]
    split <;> rfl

theorem combine (op : DeclBinOp) (ty : DeclTy)
    (p : Computes env k a u) (q : Computes env n b v) :
    Computes env (max k n + 1) (binary op ty a b) (evalBinOp op ty u v) :=
  fun ctx m e f => combineIn (assumes:=fun _ => True) op ty
    (Under.ofComputes p) (Under.ofComputes q) ctx m e f True.intro

theorem select (r : Computes env d c cond) (p : Computes env k a u) (q : Computes env n b v) :
    Computes env (max d (max k n) + 1) (branch c a b) (if cond.asBool then u else v) :=
  fun ctx m e f => selectIn (assumes:=fun _ => True)
    (Under.ofComputes r) (Under.ofComputes p) (Under.ofComputes q) ctx m e f True.intro

theorem assign (p : Computes env k a u) (q : Computes ((x,u)::env) n b v) :
    Computes env (max k n + 1) (bind x a b) v := by
  intro ctx m e fuel depth l ok
  unfold bind at ok
  split at ok <;> try contradiction
  rename_i _ _ _ _ _ left right
  simp only [Bool.and_eq_true,beq_iff_eq] at ok
  obtain ⟨⟨rfl,hl⟩,hr⟩ := ok
  cases fuel with
  | zero => omega
  | succ f =>
    rw [evalTypedExpr]
    simp only [p (ctx.childHold "v") m left f (by omega) l hl]
    exact q _ m _ f (by omega) (by simp [EvalCtx.pushLocal,EvalCtx.childHold,l]) hr

end WrelaVerify.ScalarPattern
