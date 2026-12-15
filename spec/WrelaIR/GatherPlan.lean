/- Scope checking for loop-invariant code motion on snapshot gathers. -/
import WrelaIR.WordGraph

namespace WrelaIR.WordRegion

/-- Scope zero is the lane body. Scope d+1 is inside the loop for
    coordinate d. No arithmetic or rounding is changed by placement. -/
def minScope : WordOp → Option Nat
  | .axis d => some (d+1)
  | .lane | .literal .. | .load .. | .gather .. | .binary .. | .choose .. => some 0
  | .carry .. | .ordinal | .finish .. | .port .. => none

/-- Check each definition, including dead definitions. The traversal may
    reuse loads only from the immutable state, never the scratch reduction. -/
def checkScopes (axes : Nat) (ops : List WordOp) (scope : Array Nat) : Bool :=
  scope.size == ops.length && (List.range ops.length).all fun i =>
    match ops[i]? with
    | none => false
    | some op =>
      match minScope op with
      | none => false
      | some k =>
        let stage := scope[i]?.getD 0
        decide (k ≤ stage) && decide (stage ≤ axes) && (operands op).all fun j =>
          decide (j < i) && decide (scope[j]?.getD 0 ≤ stage)

def gatherScopes (r : WordRegion) : Option (Array Nat) := do
  guard (r.axes > 0 && !r.copyBack && r.effect.stores.isEmpty && r.effect.stream.isNone &&
    r.effect.guardReg.isNone && r.effect.ports.isEmpty)
  let mut scope := #[]
  for op in r.ops do
    let mut level ← minScope op
    for j in operands op do
      level := max level (← scope[j]?)
    scope := scope.push level
  guard (checkScopes r.axes r.ops scope)
  return scope

/-- Every use is dominated by its definition and by its coordinate loop. -/
theorem checkScopes_sound {axes : Nat} {ops : List WordOp} {scope : Array Nat}
    (ok : checkScopes axes ops scope = true) {i : Nat} {op : WordOp} (atOp : ops[i]? = some op) :
    ∃ k, minScope op = some k ∧ k ≤ scope[i]?.getD 0 ∧ scope[i]?.getD 0 ≤ axes ∧
      ∀ j ∈ operands op, j < i ∧ scope[j]?.getD 0 ≤ scope[i]?.getD 0 := by
  obtain ⟨hi,_⟩ := List.getElem?_eq_some_iff.mp atOp
  have h := List.all_eq_true.mp (Bool.and_eq_true_iff.mp ok).2 i (List.mem_range.mpr hi)
  rw [atOp] at h
  cases hk : minScope op with
  | none => simp [hk] at h
  | some k =>
    simp only [hk, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
    exact ⟨k, rfl, h.1.1, h.1.2, h.2⟩

-- Reject hoisting a gather past the axis used to compute its address.
#guard checkScopes 2 [.axis 1, .gather 64 0] #[2,2]
#guard !checkScopes 2 [.axis 1, .gather 64 0] #[2,1]
#guard !checkScopes 2 [.axis 1, .gather 64 0] #[1,1]
#guard !checkScopes 2 [.lane, .gather 64 1] #[0,0]
#guard !checkScopes 2 [.lane, .carry 0 8 false] #[0,0]

end WrelaIR.WordRegion
