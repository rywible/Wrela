/- S4 and S9. X is the admissible domain, including versions and clock phase.
   Y must contain every effect the consumer needs, including failure. -/
import Std

namespace WrelaVerify.History

variable {X K Y Z V : Type}

def Sufficient (key : X → K) (effect : X → Y) : Prop :=
  ∀ a b, key a = key b → effect a = effect b

theorem Sufficient.trans {view : X → V} {key : X → K} {effect : X → Y}
    (limited : Sufficient view key) (enough : Sufficient key effect) :
    Sufficient view effect :=
  fun a b eq => enough a b (limited a b eq)

theorem Sufficient.map {key : X → K} {effect : X → Y}
    (h : Sufficient key effect) (f : Y → Z) : Sufficient key (f ∘ effect) :=
  fun a b eq => congrArg f (h a b eq)

theorem Sufficient.pair {key : X → K} {f : X → Y} {g : X → Z}
    (hf : Sufficient key f) (hg : Sufficient key g) :
    Sufficient key (fun a => (f a, g a)) :=
  fun a b eq => Prod.ext (hf a b eq) (hg a b eq)

theorem impossible {view : X → V} {effect : X → Y} (key : X → K)
    (limited : Sufficient view key) {a b : X} (same : view a = view b)
    (diff : effect a ≠ effect b) : ¬ Sufficient key effect :=
  fun enough => diff (limited.trans enough a b same)

/-- The saved patch comes from the earlier run. Its application and frame
    are both proved on the current base. No old world is restored on a hit. -/
structure Patch (key : X → K) (run : X → X) (keep : X → V) (Y : Type) where
  extract : X → Y
  apply : X → Y → X
  enough : Sufficient key extract
  correct : ∀ x, apply x (extract x) = run x
  frame : ∀ x, keep (run x) = keep x

variable {key : X → K} {run : X → X} {keep : X → V}

/-- A cache entry is bound to an insertion. The old base occurs only in
    the erased proof. A hit requires exact equality of the stored key. -/
structure Patch.Entry (p : Patch key run keep Y) where
  input : K
  effect : Y
  origin : ∃ x, input = key x ∧ effect = p.extract x

def Patch.save (p : Patch key run keep Y) (x : X) : p.Entry :=
  ⟨key x,p.extract x,x,rfl,rfl⟩

def Patch.replay [DecidableEq K] (p : Patch key run keep Y) (entry : p.Entry) (current : X) :=
  if entry.input = key current then p.apply current entry.effect else run current

theorem Patch.exact [DecidableEq K] (p : Patch key run keep Y) (entry : p.Entry) (current : X) :
    p.replay entry current = run current ∧ keep (p.replay entry current) = keep current := by
  have eq : p.replay entry current = run current := by
    unfold replay
    split
    · rename_i hit
      obtain ⟨old,h,e⟩ := entry.origin
      rw [e,p.enough old current (h.symm.trans hit),p.correct]
    · rfl
  exact ⟨eq,by rw [eq,p.frame]⟩

/-- Paired executions can use different worlds and different schedules.
    Each tick relates its actual observations at the designated cut. -/
theorem prefixes {A B : Type} (a : Nat → A) (b : Nat → B)
    (same : A → B → Prop) (input : Nat → Prop)
    (start : same (a 0) (b 0))
    (step : ∀ t, same (a t) (b t) → input t → same (a (t+1)) (b (t+1)))
    (n : Nat) (matched : ∀ t < n, input t) :
    ∀ t ≤ n, same (a t) (b t) := by
  intro t
  induction t with
  | zero => exact fun _ => start
  | succ t ih =>
    intro h
    exact step t (ih (by omega)) (matched t h)

end WrelaVerify.History
