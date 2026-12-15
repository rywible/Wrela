/- A finite, exact certificate for a held agreement query. The checker
   replays the selected kernel, never a patched world or a digest. The
   simulation proves why that replay suffices for every actual source tick. -/
import WrelaVerify.RefreshProjection

namespace WrelaVerify.Projection
open WrelaCore WrelaLang FieldEffects

def checkCohort (v : View) (p : TypedDeclProg) (lay : SoaLayout)
    (pd : PoolLayoutDesc) (d : TypedDynamicsDecl) (ds : List TypedDynamicsDecl)
    (lw : TypedLawDecl) (i : Nat) (arg : TypedExpr) (budget : Nat) : Bool :=
  let start := initDeclMem p lay
  checkSlice v p lay pd arg && checkSchedule v p lay d ds &&
    !lay.holdSlots.isEmpty && p.probes.all (fun pr => passive 64 pr.expr) &&
    evalLawAt p lay (typesOf p) start lw i &&
    closed v (project p lay d) (checkSample p lay pd (lawKey lw i) arg) budget start

theorem checkCohort_sound (v : View) (p : TypedDeclProg) (lay : SoaLayout)
    (pd : PoolLayoutDesc) (d : TypedDynamicsDecl) (ds : List TypedDynamicsDecl)
    (lw : TypedLawDecl) (prior : List TypedLawDecl) (arg : TypedExpr) (budget : Nat)
    (sched : p.dynamics = d :: ds) (laws : p.laws = prior ++ [lw])
    (goal : heldZero? lw.expr = some arg)
    (ok : checkCohort v p lay pd d ds lw prior.length arg budget = true)
    (t : Nat) :
    evalLawAt p lay (typesOf p) (evalDeclSteps p lay (initDeclMem p lay) t) lw prior.length = true := by
  simp only [checkCohort,Bool.and_eq_true] at ok
  obtain ⟨⟨⟨⟨⟨slice,valid⟩,hh⟩,probes⟩,init⟩,cycle⟩ := ok
  refine closed_sound v p lay (project p lay d) _
    (fun m => evalLawAt p lay (typesOf p) m lw prior.length) budget _ init ?_ cycle t
  intro a b h sample
  refine ⟨tick_agrees v p lay d ds a b sched valid h,?_⟩
  have dyn := dynamics_agree v p lay d ds (tickOf a) a b valid h
  have nonempty : lay.holdSlots.isEmpty = false := Bool.not_eq_true' _ |>.mp hh
  simp only [checkSchedule,checkTail,Bool.and_eq_true,List.all_eq_true,decide_eq_true_eq] at valid
  have before := before_agrees v p lay (tickOf a) (runDynamics p lay (tickOf a) (d::ds) a 0) prior lw laws nonempty valid.1.1.1
    (fun sp mem => (valid.2.2 sp mem).1.2)
  rw [split_tick,split_refresh p lay _ _ prior lw laws nonempty probes]
  rw [sched]
  exact held_observed p lay v pd (lawKey lw prior.length) lw.expr arg _ _ (tickOf a) 1021
    goal slice (before.trans dyn) sample

def certifySheaf (p : TypedDeclProg) (lay : SoaLayout) (name : String) (budget : Nat := 2) : Bool :=
  match p.laws.reverse, p.dynamics with
  | lw :: prev, d :: ds =>
    lw.name == name && (p.laws.filter (·.name == name)).length == 1 &&
    match heldZero? lw.expr with
    | some arg => lay.pools.any fun pd =>
      checkCohort (cohortView lay pd) p lay pd d ds lw prev.length arg budget
    | none => false
  | _, _ => false

theorem certifySheaf_observed (p : TypedDeclProg) (lay : SoaLayout) (name : String)
    (budget : Nat) (ok : certifySheaf p lay name budget = true) (t : Nat) :
    (name,true) ∈ evalLaws p lay (evalDeclSteps p lay (initDeclMem p lay) t) := by
  unfold certifySheaf at ok
  split at ok <;> try contradiction
  rename_i lw prev d ds rev sched
  simp only [Bool.and_eq_true,beq_iff_eq] at ok
  obtain ⟨⟨nm,_⟩,ck⟩ := ok
  split at ck <;> try contradiction
  rename_i arg goal
  obtain ⟨pd,_,cert⟩ := List.any_eq_true.mp ck
  have laws : p.laws = prev.reverse ++ [lw] := by
    simpa using congrArg List.reverse rev
  have hl : (lw,prev.reverse.length) ∈ p.laws.zipIdx := by
    rw [laws,List.zipIdx_append]
    simp
  rw [← List.length_reverse (as := prev)] at cert
  have obs := checkCohort_sound _ p lay pd d ds lw prev.reverse arg budget
    sched laws goal cert t
  exact List.mem_map.mpr ⟨(lw,prev.reverse.length),hl,Prod.ext nm obs⟩

end WrelaVerify.Projection
