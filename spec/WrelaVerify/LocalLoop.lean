/- Two executions sharing just a view of memory. The active list is
   rebuilt at the same point as in the interpreter. A local binding is
   never allowed to shadow the index identifying a protected lane. -/
import WrelaVerify.LocalExpr

namespace WrelaVerify.Projection
open WrelaCore WrelaLang FieldEffects

def checkOp (v : View) (p : TypedDeclProg) (lay : SoaLayout) (l : Lane) :
    TypedDynStmt → Bool
  | .letS _ _ _ x e => FreshAt x l && checkExpr v p lay 64 l e
  | .spawn _ _ _ name e =>
    checkExpr v p lay 64 l e &&
    match lay.pools.find? (·.poolName == name) with
    | some pd => tracksPool v lay pd
    | none => false
  | .store _ _ _ f x ty e =>
    checkExpr v p lay 64 l e && localAccess v lay l ("field." ++ f) ty x
  | .shear _ _ _ tgt ty _ e =>
    checkExpr v p lay 64 l e &&
    match tgt with
    | .fieldT f x => localAccess v lay l ("field." ++ f) ty x
    | .entityT en x f => localAccess v lay l ("entity." ++ en ++ "." ++ f) ty x
    | _ => false
  | _ => false

structure Moves (v : View) (ctx : EvalCtx) (l : Lane) (prior : Mem)
    (ra rb : EvalCtx × Mem) : Prop where
  prog : ra.1.prog = ctx.prog
  lay : ra.1.lay = ctx.lay
  live : ra.1.inPrev = false
  bound : BoundAt ra.1 l
  right : rb.1 = {ra.1 with mPrev := prior}
  frame : Agrees v ra.2 rb.2

theorem checkOp_sound (v : View) (fuel : Nat) (ctx : EvalCtx) (prior a b : Mem)
    (l : Lane) (s : TypedDynStmt) (depth : 65 ≤ fuel) (h : Agrees v a b)
    (live : ctx.inPrev = false) (bound : BoundAt ctx l)
    (ok : checkOp v ctx.prog ctx.lay l s = true) :
    Moves v ctx l prior (evalTypedStmt fuel ctx a s)
      (evalTypedStmt fuel {ctx with mPrev := prior} b s) := by
  cases fuel with
  | zero => omega
  | succ k =>
    have rhs (e : TypedExpr) (he : checkExpr v ctx.prog ctx.lay 64 l e = true) :=
      checkExpr_sound v 64 k (ctx.childHold "rhs") prior a b l e (by omega) h
        live (bound.child _) he
    cases s with
    | letS _ _ _ x e =>
      obtain ⟨hx,he⟩ := Bool.and_eq_true_iff.mp ok
      obtain ⟨val,ea,eb⟩ := rhs e he
      simp only [EvalCtx.childHold] at ea eb
      simp only [evalTypedStmt,EvalCtx.childHold,ea,eb]
      exact ⟨rfl,rfl,live,bound.push x val hx,rfl,h⟩
    | spawn _ _ _ name e =>
      simp only [checkOp,Bool.and_eq_true] at ok
      obtain ⟨he,hp⟩ := ok
      split at hp <;> try contradiction
      rename_i pd found
      obtain ⟨val,ea,eb⟩ := rhs e he
      simp only [EvalCtx.childHold] at ea eb
      simp only [evalTypedStmt,EvalCtx.childHold,ea,eb,found]
      exact ⟨rfl,rfl,live,bound,rfl,h.spawn hp⟩
    | store _ _ _ f x ty e =>
      simp only [checkOp,Bool.and_eq_true] at ok
      obtain ⟨val,ea,eb⟩ := rhs e ok.1
      obtain ⟨i,hi,ht,hc⟩ := access_sound bound ok.2
      simp only [EvalCtx.childHold] at ea eb
      simp only [EvalCtx.findLocal] at hi
      simp only [evalTypedStmt,EvalCtx.childHold,ea,eb,EvalCtx.findLocal,hi,
        Option.getD_some,DeclVal.asInt,Int.natAbs_natCast]
      exact ⟨rfl,rfl,live,bound,rfl,h.write hc ctx.types ty ht 15 _⟩
    | shear _ _ _ tgt ty op e =>
      cases tgt <;> simp only [checkOp,Bool.and_eq_true] at ok <;> try contradiction
      case fieldT | entityT =>
        obtain ⟨val,ea,eb⟩ := rhs e ok.1
        obtain ⟨i,hi,ht,hc⟩ := access_sound bound ok.2
        have old := h.read hc ctx.types ty ht 15
        simp only [EvalCtx.childHold] at ea eb
        simp only [EvalCtx.findLocal] at hi
        simp only [evalTypedStmt,EvalCtx.childHold,ea,eb,EvalCtx.findLocal,hi,
          Option.getD_some,DeclVal.asInt,Int.natAbs_natCast,old]
        exact ⟨rfl,rfl,live,bound,rfl,h.write hc ctx.types ty ht 15 _⟩
      all_goals cases ok.2
    | _ => cases ok

def runBody (fuel : Nat) (ctx : EvalCtx) (m : Mem) (i : Nat) (body : List TypedDynStmt) : Mem :=
  (body.foldl (fun (c,mm,si) s =>
    let (c1,mm1) := evalTypedStmt fuel (c.childHold ("s" ++ toString si)) mm s
    ({c1 with holdPath := c.holdPath},mm1,si+1)) (ctx,m,i)).2.1

theorem body_agrees (v : View) (fuel : Nat) (ctx : EvalCtx) (prior a b : Mem)
    (l : Lane) (body : List TypedDynStmt) (i : Nat) (depth : 65 ≤ fuel) (h : Agrees v a b)
    (live : ctx.inPrev = false) (bound : BoundAt ctx l)
    (ok : body.all (checkOp v ctx.prog ctx.lay l) = true) :
    Agrees v (runBody fuel ctx a i body) (runBody fuel {ctx with mPrev := prior} b i body) := by
  induction body generalizing ctx a b i with
  | nil => exact h
  | cons s ss ih =>
    obtain ⟨hs,rest⟩ := Bool.and_eq_true_iff.mp ok
    let sub := ctx.childHold ("s" ++ toString i)
    have mv := checkOp_sound v fuel sub prior a b l s depth h live (bound.child _) hs
    let r := evalTypedStmt fuel sub a s
    let next := {r.1 with holdPath := ctx.holdPath}
    have valid : BoundAt next l := by
      have hh : BoundAt r.1 l := mv.bound
      cases l <;> exact hh
    have more : ss.all (checkOp v next.prog next.lay l) = true := by
      change ss.all (checkOp v r.1.prog r.1.lay l) = true
      rw [show r.1.prog = ctx.prog from mv.prog,show r.1.lay = ctx.lay from mv.lay]
      exact rest
    have aux := ih next r.2 _ (i+1) mv.frame mv.live valid more
    have eq := mv.right
    simp only [sub,EvalCtx.childHold] at eq
    simp only [runBody,List.foldl_cons,EvalCtx.childHold,eq]
    exact aux

def checkLoop (v : View) (p : TypedDeclProg) (lay : SoaLayout) :
    TypedDynStmt → Bool
  | .forEach _ _ _ x dom body =>
    let n := extent p lay dom
    n > 0 && (match lay.pools.find? (·.poolName == dom) with
      | some pd => tracksPool v lay pd
      | none => true) &&
      (List.range n).all fun i => body.all (checkOp v p lay (some (x,i)))
  | _ => false

theorem fold_agrees {α : Type} (v : View) (a b : Mem) (xs : List α)
    (left right : Mem → α → Mem) (h : Agrees v a b)
    (each : ∀ x ∈ xs, ∀ c d, Agrees v c d → Agrees v (left c x) (right d x)) :
    Agrees v (xs.foldl left a) (xs.foldl right b) := by
  induction xs generalizing a b with
  | nil => exact h
  | cons x xs ih =>
    exact ih _ _ (each x (by simp) a b h) fun z hz => each z (List.mem_cons_of_mem _ hz)

theorem checkLoop_sound (v : View) (fuel : Nat) (ctx : EvalCtx) (prior a b : Mem)
    (s : TypedDynStmt) (depth : 66 ≤ fuel) (h : Agrees v a b)
    (live : ctx.inPrev = false)
    (ok : checkLoop v ctx.prog ctx.lay s = true) :
    (evalTypedStmt fuel ctx a s).1 = ctx ∧
    Agrees v (evalTypedStmt fuel ctx a s).2
      (evalTypedStmt fuel {ctx with mPrev := prior} b s).2 := by
  cases fuel with
  | zero => omega
  | succ k =>
    cases s with
    | forEach _ _ _ x dom body =>
      simp only [checkLoop,Bool.and_eq_true] at ok
      obtain ⟨⟨_,pool⟩,lanes⟩ := ok
      have eq : iterationList ctx.prog ctx.lay a dom = iterationList ctx.prog ctx.lay b dom := by
        simp only [iterationList]
        split at pool <;> rename_i found <;> rw [found]
        · exact h.active pool
      let step := fun (c : EvalCtx) (mm : Mem) (i : Nat) =>
        runBody k {c.pushLocal x (.intV i) with loopFlatIdx :=
          c.loopFlatIdx * (Nat.max 1 ((domainCardOf c.prog.env dom).getD 1)) + i} mm 0 body
      refine ⟨rfl,?_⟩
      change Agrees v ((iterationList ctx.prog ctx.lay a dom).foldl (step ctx) a)
        ((iterationList ctx.prog ctx.lay b dom).foldl (step {ctx with mPrev := prior}) b)
      rw [eq]
      apply fold_agrees _ _ _ _ _ _ h
      intro i hi c d same
      have lt : i < extent ctx.prog ctx.lay dom := iteration_lt ctx.prog ctx.lay b dom i hi
      have check := List.all_eq_true.mp lanes i (List.mem_range.mpr lt)
      refine body_agrees v k {ctx.pushLocal x (.intV i) with loopFlatIdx :=
        ctx.loopFlatIdx * (Nat.max 1 ((domainCardOf ctx.prog.env dom).getD 1)) + i}
        prior c d (some (x,i)) body 0 (by omega) same live ?_ check
      simp [BoundAt,EvalCtx.pushLocal,EvalCtx.findLocal]
    | _ => cases ok

end WrelaVerify.Projection
