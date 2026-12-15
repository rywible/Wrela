/- A change is allowed to broaden the input domain and strengthen the result.
   Separately provide an actual input and a way to tell success from failure. -/
import WrelaVerify.Discrimination
import WrelaVerify.Architecture

namespace WrelaVerify.Obligation
open History Architecture

structure Contract (X Y : Type) where
  requires : X → Prop
  ensures : X → Y → Prop

variable {X Y : Type} {old mid new : Contract X Y}

def Holds (c : Contract X Y) (f : X → Y) :=
  ∀ x, c.requires x → c.ensures x (f x)

structure Refines (next prev : Contract X Y) : Prop where
  domain : ∀ x, prev.requires x → next.requires x
  result : ∀ x y, prev.requires x → next.ensures x y → prev.ensures x y

theorem trans (later : Refines new mid) (earlier : Refines mid old) : Refines new old :=
  ⟨fun x h => later.domain x (earlier.domain x h),
   fun x y h r => earlier.result x y h (later.result x y (earlier.domain x h) r)⟩

theorem retains (refinement : Refines new old) {f : X → Y} (proof : Holds new f) :
    Holds old f :=
  fun x h => refinement.result x _ h (proof x (refinement.domain x h))

theorem narrowing (x : X) (before : old.requires x) (lost : ¬ new.requires x) :
    ¬ Refines new old :=
  fun ref => lost (ref.domain x before)

/-- A concrete counterexample to treating a proof under a stricter
    precondition as a drop-in replacement. -/
theorem restricted_example :
    let all : Contract Nat Nat := ⟨fun _ => True,fun x y => x = y⟩
    let small : Contract Nat Nat := ⟨fun x => x < 8,fun x y => x = y⟩
    Holds small id ∧ ¬ Refines small all :=
  ⟨fun _ _ => rfl,narrowing 8 trivial (by decide)⟩

/-- Consumer-selected evidence. Neither the retained list nor the observable
    predicate may be chosen by a replacement implementation. -/
structure Change (X Y K C : Type) where
  graph : Graph
  required : List (Contract X Y)
  replacement : Contract X Y
  run : X → Y
  view : X → K
  claim : X → C
  dirty : Vertex → Bool

variable {K C : Type} (d : Change X Y K C)

structure Supported : Prop where
  ordered : Checks d.graph = true
  closure : Closed d.graph d.dirty = true
  nonempty : d.required ≠ []
  refines : ∀ c ∈ d.required, Refines d.replacement c
  inhabited : ∀ c ∈ d.required, ∃ x, c.requires x
  correct : Holds d.replacement d.run
  distinguish : Discrimination.Adequate
    (fun x : { x // d.replacement.requires x } => d.view x.val)
    (fun x => d.claim x.val)
  integrated : Sufficient d.run d.claim

theorem preserves (ok : Supported d) :
    (∀ v, ¬ Path d.graph v v) ∧
    (∀ c ∈ d.required, Holds c d.run ∧ ∃ x, c.requires x) ∧
    ∃ x y, d.replacement.requires x ∧ d.replacement.requires y ∧
      d.view x ≠ d.view y ∧ d.run x ≠ d.run y ∧ d.claim x ≠ d.claim y := by
  obtain ⟨x,y,key,diff⟩ := Discrimination.contrast ok.distinguish
  exact ⟨acyclic ok.ordered,fun c h => ⟨retains (ok.refines c h) ok.correct,ok.inhabited c h⟩,
    x.val,y.val,x.property,y.property,key,fun eq => diff (ok.integrated _ _ eq),diff⟩

end WrelaVerify.Obligation
