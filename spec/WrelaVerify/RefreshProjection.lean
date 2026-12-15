/- Split refresh at the final law. Earlier holds may write elsewhere.
   Later probe traversals must be shown to leave this result intact. -/
import WrelaVerify.SheafSample

namespace WrelaVerify.Projection
open WrelaCore WrelaLang FieldEffects

def passive : Nat → TypedExpr → Bool
  | 0, _ => false
  | k+1,e =>
    match e with
    | .lit .. | .boolLit .. | .strLit .. | .var .. | .sliceAll .. => true
    | .indexGet _ _ _ _ _ _ x | .entityField _ _ _ _ _ _ x _ | .fieldGet _ _ _ _ x _
    | .forExpr _ _ _ _ _ _ x | .soacMap _ _ _ _ _ _ x => passive k x
    | .soacReduce _ _ _ _ _ x y | .binop _ _ _ _ _ x y => passive k x && passive k y
    | .call _ _ _ _ _ args => args.all (passive k)
    | _ => false

theorem passive_eq (d fuel : Nat) (ctx : EvalCtx) (m : Mem) (tick : Nat)
    (e : TypedExpr) (ok : passive d e = true) :
    refreshHoldExpr fuel ctx tick false d m e = m := by
  induction d generalizing ctx m e with
  | zero => rfl
  | succ d ih =>
    cases e <;> simp only [passive,Bool.and_eq_true] at ok
    case lit | boolLit | strLit | var | sliceAll => rfl
    case indexGet x | entityField x _ | fieldGet x _ =>
      exact ih (ctx.childHold "i") m _ ok
    case binop x y =>
      rw [refreshHoldExpr]
      rw [ih _ _ x ok.1,ih _ _ y ok.2]
    case soacReduce x y =>
      rw [refreshHoldExpr]
      rw [ih _ _ x ok.1,ih _ _ y ok.2]
    case forExpr x | soacMap x =>
      rw [refreshHoldExpr]
      dsimp only
      generalize List.range _ = indices
      induction indices generalizing m with
      | nil => rfl
      | cons i is rest =>
        rw [List.foldl_cons,rest]
        exact ih _ m x ok
    case call args =>
      rw [refreshHoldExpr]
      dsimp only
      have aux (xs : List TypedExpr) (j : Nat) (valid : xs.all (passive d) = true) :
          (xs.foldl (fun (acc,i) a =>
            (refreshHoldExpr fuel (ctx.childHold ("arg" ++ toString i)) tick false d acc a,i+1))
              (m,j)).1 = m := by
        induction xs generalizing j with
        | nil => rfl
        | cons a as rest =>
          obtain ⟨ha,ht⟩ := Bool.and_eq_true_iff.mp valid
          simp only [List.foldl_cons,ih _ _ a ha]
          exact rest (j+1) ht
      exact aux args 0 ok
    all_goals contradiction

def probePass (p : TypedDeclProg) (lay : SoaLayout) (t : Nat) (m : Mem) : Mem :=
  (p.probes.foldl (fun (cm,i) pr =>
    let ctx := root p lay cm ("probe:" ++ pr.name ++ "#" ++ toString i)
    (refreshHoldExpr 1024 ctx t false 64 cm pr.expr,i+1)) (m,0)).1

theorem probePass_eq (p : TypedDeclProg) (lay : SoaLayout) (t : Nat) (m : Mem)
    (ok : p.probes.all (fun pr => passive 64 pr.expr) = true) :
    probePass p lay t m = m := by
  unfold probePass
  generalize p.probes = xs at *
  have aux (ys : List TypedProbeDecl) (i : Nat)
      (valid : ys.all (fun pr => passive 64 pr.expr) = true) :
      (ys.foldl (fun (cm,j) pr =>
        let ctx := root p lay cm ("probe:" ++ pr.name ++ "#" ++ toString j)
        (refreshHoldExpr 1024 ctx t false 64 cm pr.expr,j+1)) (m,i)).1 = m := by
    induction ys generalizing i with
    | nil => rfl
    | cons x xs ih =>
      obtain ⟨h,rest⟩ := Bool.and_eq_true_iff.mp valid
      simp only [List.foldl_cons,passive_eq _ _ _ _ _ _ h]
      exact ih _ rest
  exact aux xs 0 ok

def refreshDynamics (p : TypedDeclProg) (lay : SoaLayout) (t : Nat) (m : Mem) : Mem :=
  (p.dynamics.foldl (fun (cm,i) d =>
    let ctx := root p lay cm ("dyn:" ++ d.name ++ "#" ++ toString i)
    let (_,after,_) := d.body.foldl (fun (c,mm,j) s =>
      let (c1,m1) := refreshHoldStmt 1024 (c.childHold ("s" ++ toString j)) t false 32 mm s
      ({c1 with holdPath := c.holdPath},m1,j+1)) (ctx,cm,0)
    (after,i+1)) (m,0)).1

def lawStep (p : TypedDeclProg) (lay : SoaLayout) (t : Nat)
    (pair : Mem × Nat) (lw : TypedLawDecl) : Mem × Nat :=
  let ctx := root p lay pair.1 (lawKey lw pair.2)
  (refreshHoldExpr 1024 ctx t false 64 pair.1 lw.expr,pair.2+1)

def beforeLaw (p : TypedDeclProg) (lay : SoaLayout) (t : Nat) (m : Mem)
    (prior : List TypedLawDecl) : Mem :=
  (prior.foldl (lawStep p lay t) (refreshDynamics p lay t m,0)).1

theorem split_refresh (p : TypedDeclProg) (lay : SoaLayout) (t : Nat) (m : Mem)
    (prior : List TypedLawDecl) (lw : TypedLawDecl)
    (hl : p.laws = prior ++ [lw]) (hh : lay.holdSlots.isEmpty = false)
    (probes : p.probes.all (fun pr => passive 64 pr.expr) = true) :
    refreshHoldSlots 1024 p (typesOf p) lay m t false =
      let cm := beforeLaw p lay t m prior
      refreshHoldExpr 1024 (root p lay cm (lawKey lw prior.length)) t false 64 cm lw.expr := by
  have index (xs : List TypedLawDecl) (start : Mem × Nat) :
      (xs.foldl (lawStep p lay t) start).2 = start.2 + xs.length := by
    induction xs generalizing start with
    | nil => rfl
    | cons x xs ih =>
      rw [List.foldl_cons,ih]
      simp only [lawStep,List.length_cons]
      omega
  have defn : refreshHoldSlots 1024 p (typesOf p) lay m t false =
      probePass p lay t (p.laws.foldl (lawStep p lay t) (refreshDynamics p lay t m,0)).1 := by
    unfold refreshHoldSlots
    rw [hh]
    rfl
  rw [defn,probePass_eq _ _ _ _ probes,hl,List.foldl_append]
  simp only [List.foldl_cons,List.foldl_nil]
  change (lawStep p lay t _ lw).1 = _
  rw [lawStep]
  simp only [index,Nat.zero_add,beforeLaw]

theorem before_agrees (v : View) (p : TypedDeclProg) (lay : SoaLayout) (t : Nat)
    (m : Mem) (prior : List TypedLawDecl) (lw : TypedLawDecl)
    (hl : p.laws = prior ++ [lw]) (hh : lay.holdSlots.isEmpty = false)
    (ne : v ≠ []) (checks : ∀ sp ∈ v, checkRefresh ⟨p,lay,.bytes sp⟩ = true) :
    Agrees v (beforeLaw p lay t m prior) m := by
  apply frames_to_agrees ne
  intro sp mem
  have ok := checks sp mem
  simp only [checkRefresh,hh,Bool.false_or,Bool.and_eq_true,List.all_eq_true] at ok
  obtain ⟨⟨⟨slots,dyn⟩,laws⟩,_⟩ := ok
  apply Keeps.trans _ (fold_keeps (.bytes sp) (β := Mem × Nat)
    Prod.fst prior (lawStep p lay t) (refreshDynamics p lay t m,0) _)
  · apply fold_keeps (.bytes sp) (β := Mem × Nat) (start := (m,0)) Prod.fst p.dynamics
    rintro d hd ⟨mm,i⟩
    exact refreshBody_keeps (.bytes sp) 1024 t false 32 d.body
      (root p lay mm _) mm 0 slots
      fun st hs => holdStmt_keeps (.bytes sp) True.intro _ _ _ _ st (dyn d hd st hs)
  · rintro law h ⟨mm,i⟩
    dsimp only [lawStep]
    exact holdExpr_keeps (.bytes sp) True.intro 1024 t false 64
      (root p lay mm (lawKey law i)) mm law.expr slots
      (laws law (by rw [hl]; exact List.mem_append_left _ h))

end WrelaVerify.Projection
