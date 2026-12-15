/- Other statements in a dynamics block may update locals, channels
   and other fields before conduction. Frame the observed column and
   retain the actual snapshot at entry to this dynamics block. -/
import WrelaVerify.ConductionColumn

namespace WrelaVerify.Conduction
open WrelaCore WrelaLang Ledger Projection FieldEffects ReadEffects

theorem previous_unchanged (ctx : EvalCtx) (m : Mem) (s : TypedDynStmt) (f : Nat) :
    (evalTypedStmt f ctx m s).1.mPrev = ctx.mPrev := by
  cases f with
  | zero => rfl
  | succ fuel =>
    cases s <;> rw [evalTypedStmt] <;> (try dsimp only) <;> try rfl
    · split <;> rfl
    · split
      · split <;> rfl
      · rfl

def staged (p : TypedDeclProg) (lay : SoaLayout) (name : String) (n : Nat)
    (c : SoaColumn) : List TypedDynStmt → Bool
  | [] => false
  | op :: rest =>
    if rest.isEmpty then kernel p lay name n [op]
    else checkStmt ⟨p,lay,.bytes (region c)⟩ op && staged p lay name n c rest

theorem staged_sound {p : TypedDeclProg} {lay : SoaLayout} {name : String}
    {n : Nat} {c : SoaColumn} (ctx : EvalCtx) (prior m : Mem) (ops : List TypedDynStmt)
    (pc f : Nat) (depth : 9 ≤ f) (pos : 0 < n) (schema : Schema lay name n c)
    (quiet : stepsReadOnly p = true) (s : Safe lay (column name n) prior)
    (h : Bound ⟨p,lay,.bytes (region c)⟩ .outer ctx)
    (snapshot : ctx.mPrev = prior) (eq : Agrees [region c] prior m)
    (ok : staged p lay name n c ops = true) :
    Conserved lay (column name n) m (runBody (f+1) ctx m pc ops) := by
  induction ops generalizing ctx m pc with
  | nil => cases ok
  | cons op rest ih =>
    rw [staged] at ok
    split at ok
    · rename_i last
      have empty := List.isEmpty_iff.mp last
      subst rest
      have ap : ctx.prog = p := h.prog
      have al : ctx.lay = lay := h.layout
      rw [← ap] at quiet ok
      rw [← al] at schema s ok ⊢
      rw [← snapshot] at s eq
      exact kernel_sound ctx f depth _ m pc (ap.symm ▸ h.types) quiet schema.valid s
        (schema.expand pos s.fits eq) ok
    · obtain ⟨chk,tail⟩ := Bool.and_eq_true_iff.mp ok
      let g : Guard := ⟨p,lay,.bytes (region c)⟩
      let sub := atPC ctx pc
      let r := evalTypedStmt (f+1) sub m op
      have valid : g.Valid := ⟨quiet,True.intro,True.intro⟩
      obtain ⟨next,keep⟩ := checkStmt_sound g valid op (f+1) chk sub m (h.path _)
      have agree : Agrees [region c] m r.2 := by
        apply Agrees.symm
        apply frames_to_agrees (by simp)
        intro sp mem
        rw [List.mem_singleton.mp mem]
        exact keep
      have old : r.1.mPrev = prior := (previous_unchanged sub m op (f+1)).trans snapshot
      rw [run_cons]
      have a := frame s (schema.expand pos s.fits eq)
      exact (frame a.safe (schema.expand pos a.safe.fits agree)).trans
        (ih _ _ (pc+1) (next.path ctx.holdPath) old (eq.trans agree) tail)

end WrelaVerify.Conduction
