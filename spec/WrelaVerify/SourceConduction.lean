/- Close an integer field law from actual initialization, ordered
   neighbor reservations, surrounding schedule and per-column layout. -/
import WrelaVerify.ConductionFrame

namespace WrelaVerify.Conduction
open WrelaCore WrelaLang Ledger Projection FieldEffects ReadEffects

def pass (p : TypedDeclProg) (lay : SoaLayout) (name : String) (n : Nat)
    (c : SoaColumn) (k : Nat) : Bool :=
  match p.dynamics.drop k with
  | d :: tail => staged p lay name n c d.body && surrounded [region c] p lay k d tail
  | _ => false

theorem pass_sound (p : TypedDeclProg) (lay : SoaLayout) (name : String) (n : Nat)
    (c : SoaColumn) (k : Nat) (m : Mem)
    (pos : 0 < n) (schema : Schema lay name n c) (quiet : stepsReadOnly p = true)
    (s : Safe lay (column name n) m) (ok : pass p lay name n c k = true) :
    Conserved lay (column name n) m (evalDeclStep p lay m).1 := by
  unfold pass at ok
  split at ok <;> try contradiction
  rename_i d tail schedule
  obtain ⟨inside,around⟩ := Bool.and_eq_true_iff.mp ok
  obtain ⟨first,last⟩ := surround_sound _ _ _ _ _ _ m schedule around
  have before := frame s (schema.expand pos s.fits first.symm)
  let ctx := root p lay (atEntry p lay k m)
    ("dyn:" ++ d.name ++ "#" ++ toString (p.dynamics.take k).length)
  have middle := staged_sound ctx _ _ d.body 0 1023 (by decide) pos schema quiet before.safe
    ⟨rfl,rfl,rfl,True.intro⟩ rfl (.refl _ _) inside
  have after := frame middle.safe (schema.expand pos middle.safe.fits last.symm)
  exact before.trans (middle.trans after)

def check (p : TypedDeclProg) (lay : SoaLayout) (name : String) (n expected : Nat) : Bool :=
  match lay.findCol ("field." ++ name) with
  | none => false
  | some c =>
    decide (c.elemTy = .i32 ∧ c.elemBytes = 4 ∧ c.card = n) &&
    (List.range p.dynamics.length).any (pass p lay name n c) &&
    stepsReadOnly p && initialized p lay (column name n) expected

theorem check_sound (p : TypedDeclProg) (lay : SoaLayout) (name : String) (n expected : Nat)
    (pos : 0 < n) (ok : check p lay name n expected = true) (t : Nat) :
    let ks := column name n
    let m := evalDeclSteps p lay (initDeclMem p lay) t
    Valid lay ks ∧ stepsReadOnly p = true ∧ Safe lay ks m ∧ total lay m ks = (expected : Int) := by
  unfold check at ok
  split at ok <;> try contradiction
  rename_i c found
  simp only [Bool.and_eq_true,decide_eq_true_eq,List.any_eq_true] at ok
  obtain ⟨⟨⟨⟨ty,width,num⟩,k,_,sched⟩,quiet⟩,start⟩ := ok
  have schema : Schema lay name n c := ⟨found,ty,width,num⟩
  induction t with
  | zero => exact ⟨schema.valid,quiet,initialized_sound p expected start⟩
  | succ t ih =>
    rw [last_step]
    have next := pass_sound p lay name n c k _ pos schema quiet ih.2.2.1 sched
    exact ⟨schema.valid,quiet,next.safe,next.value.trans ih.2.2.2⟩

end WrelaVerify.Conduction
