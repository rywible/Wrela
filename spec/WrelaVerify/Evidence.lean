/- A controlled intervention with two physical inputs and three settings of
   the candidate mediator. Only the natural setting uses the original step.
   The experiment author supplies the input, cuts, control and observations. -/
import WrelaVerify.Discrimination
import WrelaVerify.HistoryPrivate

namespace WrelaVerify.History.Evidence
open WrelaCore WrelaLang

variable {W D F R I U M Y Z : Type}

/-- The same initial cursor and input schedule are used for all settings.
    The intervention is either absent or fixes the mediator to one of
    its two natural values. All arms must pass the same admission policy. -/
structure Design (W D F R I U M Y Z : Type) where
  initial : W
  detector : D
  policy : Policy W D F R
  frame : Bool → I
  step : Option Bool → W → I → W
  fires : W → Bool
  upstream : W → U
  mediator : W → M
  outcome : W → Y
  shield : W → Z

abbrev Setting := Option Bool

variable (d : Design W D F R I U M Y Z)

def start : Cursor W D F R := ⟨⟨d.initial,d.detector,[]⟩,[],[]⟩

def world (setting : Setting) (input : Bool) :=
  d.step setting d.initial (d.frame input)

def response (setting : Setting) (input : Bool) :=
  d.outcome (world d setting input)

/-- The mediator and outcome follow the setting. The upstream cause
    follows only the physical input. The shield is fixed throughout. -/
def Arm (s : Setting) (i : Bool) : Prop :=
  let w := world d s i
  d.policy.check d.initial w = none ∧ d.fires w = true ∧
  d.upstream w = d.upstream (world d none i) ∧
  d.mediator w = d.mediator (world d none (s.getD i)) ∧
  d.outcome w = response d none (s.getD i) ∧
  d.shield w = d.shield (world d none false)

structure Supported : Prop where
  changed : d.frame false ≠ d.frame true
  upstream : d.upstream (world d none false) ≠ d.upstream (world d none true)
  mediator : d.mediator (world d none false) ≠ d.mediator (world d none true)
  effect : response d none false ≠ response d none true
  arms : ∀ s i, Arm d s i

def arms : List (Setting × Bool) :=
  [none,some false,some true].flatMap fun s => [(s,false),(s,true)]

theorem covered (s : Setting) (i : Bool) : (s,i) ∈ arms := by
  cases s with
  | none => cases i <;> decide
  | some b => cases b <;> cases i <;> decide

section
variable [DecidableEq I] [DecidableEq U] [DecidableEq M]
    [DecidableEq Y] [DecidableEq Z]

def verify : Bool :=
  decide (d.frame false ≠ d.frame true ∧
    d.upstream (world d none false) ≠ d.upstream (world d none true) ∧
    d.mediator (world d none false) ≠ d.mediator (world d none true) ∧
    response d none false ≠ response d none true) &&
  arms.all fun (s,i) => @decide (Arm d s i) (by unfold Arm; dsimp only; infer_instance)

theorem sound (ok : verify d = true) : Supported d := by
  simp only [verify,Bool.and_eq_true,decide_eq_true_eq,List.all_eq_true] at ok
  obtain ⟨⟨a,b,c,e⟩,h⟩ := ok
  exact ⟨a,b,c,e,fun s i => h (s,i) (covered s i)⟩

instance : CertGoal (Design W D F R I U M Y Z) where
  Valid := Supported

instance : CertChecker (Design W D F R I U M Y Z) Unit where
  check g _ := verify g
  sound g _ := sound g
end

/-- A witness in the committed state of each arm, never in a rejected attempt. -/
theorem reachable (ok : Supported d) (s : Setting) (i : Bool) :
    ∃ t, Segment d.policy (d.step s) (start d) [d.frame i] t ∧
      t.state.committedRev = [world d s i] ∧ d.fires (world d s i) = true := by
  obtain ⟨h,fired,_⟩ := ok.arms s i
  refine ⟨_,single d.policy (d.step s) (start d) (d.frame i) rfl h,?_,fired⟩
  simp only [FirstStop.push,accept,start]
  change d.policy.check d.initial (d.step s d.initial (d.frame i)) = none at h
  simp [h,world]

theorem intervention (ok : Supported d) (b : Bool) :
    response d (some b) false = response d (some b) true ∧
    response d (some b) (!b) ≠ response d none (!b) := by
  have eq (i : Bool) : response d (some b) i = response d none b :=
    (ok.arms (some b) i).2.2.2.2.1
  rw [eq,eq,eq]
  cases b
  · exact ⟨rfl,ok.effect⟩
  · exact ⟨rfl,Ne.symm ok.effect⟩

/-- On these six worlds the measured mediator exactly determines the
    response, and neither is inert. -/
theorem depends (ok : Supported d) :
    Discrimination.Adequate
      (fun a : Setting × Bool => d.mediator (world d a.1 a.2))
      (fun a => response d a.1 a.2) := by
  constructor
  · rintro ⟨s,i⟩ ⟨t,j⟩ same
    obtain ⟨ms,ys,_⟩ := (ok.arms s i).2.2.2
    obtain ⟨mt,yt,_⟩ := (ok.arms t j).2.2.2
    have eq := ms.symm.trans (same.trans mt)
    apply ys.trans
    apply Eq.trans _ yt.symm
    cases a : s.getD i <;> cases b : t.getD j <;> rw [a,b] at eq
    · exact False.elim (ok.mediator eq)
    · exact False.elim (ok.mediator eq.symm)
  · exact ⟨(none,false),(none,true),ok.effect⟩

/-- Instantiate History.policy at a genuinely changed, nonempty tape pair.
    The hypothesis about the agent's entire permitted view is checked. -/
def privateWitness (p : TypedDeclProg) (l : SoaLayout) (owner : Nat)
    (a b : Mem × List ByteArray) :=
  Projection.privateKernel p l (Projection.policySlot p) owner &&
  (Projection.owned p l owner).all (fun sp => decide (sp.seg = .state)) &&
  decide (owner < Projection.ownerCount p l ∧ a.1 = initDeclMem p l ∧ b.1 = a.1) &&
  decide (a.2 ≠ [] ∧ b.2 ≠ [] ∧ a.2 ≠ b.2) && decide (permitted p l owner a = permitted p l owner b)

theorem private_effect (p : TypedDeclProg) (l : SoaLayout) (owner : Nat)
    (a b : Mem × List ByteArray) (ok : privateWitness p l owner a b = true) :
    a.1 = initDeclMem p l ∧ b.1 = a.1 ∧ a.2 ≠ [] ∧ b.2 ≠ [] ∧ a.2 ≠ b.2 ∧
    ownedTrace p l owner a = ownedTrace p l owner b := by
  simp only [privateWitness,Bool.and_eq_true,List.all_eq_true,decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨kernel,state⟩,_,init,eq⟩,ha,hb,changed⟩,same⟩ := ok
  exact ⟨init,eq,ha,hb,changed,policy p l owner kernel state a b same⟩

end WrelaVerify.History.Evidence
