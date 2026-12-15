/- Writes by a different lane cannot change any span of the owner.
   In particular, equal owner inputs do not require equal peer inputs. -/
import WrelaVerify.ProjectedTick

namespace WrelaVerify.Projection
open WrelaCore WrelaLang FieldEffects

def apartViews (writer reader : View) : Bool :=
  writer.all fun s => reader.all fun t => s.disjoint t

def laneOp (v : View) (p : TypedDeclProg) (lay : SoaLayout) (l : Lane)
    (s : TypedDynStmt) : Bool :=
  checkOp v p lay l s && match s with
    | .letS .. | .store .. | .shear .. => true
    | _ => false

private theorem write_apart (v w : View) (sep : apartViews w v = true)
    (lay : SoaLayout) (name : String) (i : Nat) (hit : cell w lay name i = true)
    (types : List TypeDecl) (ty : DeclTy) (ht : leaf ty = true) (m : Mem) (val : DeclVal) :
    Agrees v (writeSoaVal 16 types lay m name ty i val) m := by
  obtain ⟨d,hd,mem,_⟩ := cell_sound hit
  have eq : writeSoaVal 16 types lay m name ty i val =
      (match lay.findCol name with
       | none => m
       | some c => (m.writeSpan (c.elemSpan i) (encodeLeafVal ty val)).getD m) := by
    cases ty <;> first | rfl | cases ht
  simp only [eq,hd]
  refine ⟨SameSize.write _ _ _,?_⟩
  intro t mt
  have disj := List.all_eq_true.mp (List.all_eq_true.mp sep _ mem) t mt
  cases h : m.writeSpan (d.elemSpan i) (encodeLeafVal ty val) with
  | none => rfl
  | some out => exact readSpan_writeSpan_disjoint h disj

private theorem op_apart (v w : View) (sep : apartViews w v = true)
    (fuel : Nat) (ctx : EvalCtx) (m : Mem) (l : Lane)
    (s : TypedDynStmt) (depth : 65 ≤ fuel)
    (live : ctx.inPrev = false) (bound : BoundAt ctx l)
    (ok : laneOp w ctx.prog ctx.lay l s = true) :
    Agrees v (evalTypedStmt fuel ctx m s).2 m := by
  cases fuel with
  | zero => omega
  | succ k =>
    have rhs (e : TypedExpr) (he : checkExpr w ctx.prog ctx.lay 64 l e = true) :=
      checkExpr_sound w 64 k (ctx.childHold "rhs") m m m l e (by omega) (.refl _ _)
        live (bound.child _) he
    cases s <;> simp only [laneOp,checkOp,Bool.and_eq_true] at ok <;> try contradiction
    case spawn => cases ok.2
    case letS x e =>
      obtain ⟨_,ea,_⟩ := rhs e ok.1.2
      simp only [evalTypedStmt,ea]
      exact .refl _ _
    case store f x ty e =>
      obtain ⟨_,ea,_⟩ := rhs e ok.1.1
      obtain ⟨i,hi,ht,hc⟩ := access_sound bound ok.1.2
      simp only [evalTypedStmt,ea,hi,Option.getD_some,DeclVal.asInt,Int.natAbs_natCast]
      exact write_apart _ _ sep _ _ _ hc _ _ ht _ _
    case shear tgt ty op e =>
      obtain ⟨_,ea,_⟩ := rhs e ok.1.1
      have target := ok.1.2
      cases tgt <;> try cases target
      all_goals
        obtain ⟨i,hi,ht,hc⟩ := access_sound bound target
        simp only [evalTypedStmt,ea,hi,Option.getD_some,DeclVal.asInt,Int.natAbs_natCast]
        exact write_apart _ _ sep _ _ _ hc _ _ ht _ _

theorem body_apart (v w : View) (sep : apartViews w v = true)
    (fuel : Nat) (ctx : EvalCtx) (m : Mem) (l : Lane) (body : List TypedDynStmt)
    (i : Nat) (depth : 65 ≤ fuel) (live : ctx.inPrev = false) (bound : BoundAt ctx l)
    (ok : body.all (laneOp w ctx.prog ctx.lay l) = true) :
    Agrees v (runBody fuel ctx m i body) m := by
  induction body generalizing ctx m i with
  | nil => exact .refl _ _
  | cons s ss ih =>
    obtain ⟨hs,rest⟩ := Bool.and_eq_true_iff.mp ok
    let sub := ctx.childHold ("s" ++ toString i)
    have mv := checkOp_sound w fuel sub m m m l s depth (.refl _ _) live (bound.child _)
      (Bool.and_eq_true_iff.mp hs).1
    have frame := op_apart v w sep fuel sub m l s depth live (bound.child _) hs
    let r := evalTypedStmt fuel sub m s
    let next := {r.1 with holdPath := ctx.holdPath}
    have valid : BoundAt next l := by
      have hh : BoundAt r.1 l := mv.bound
      cases l <;> exact hh
    have more : ss.all (laneOp w next.prog next.lay l) = true := by
      change ss.all (laneOp w r.1.prog r.1.lay l) = true
      rw [show r.1.prog = ctx.prog from mv.prog,show r.1.lay = ctx.lay from mv.lay]
      exact rest
    exact (ih next r.2 (i+1) mv.live valid more).trans frame

end WrelaVerify.Projection
