/- Pack independent resident columns into one workgroup array. Offsets
   identify word zero of a state column. Scratch is a separate version. -/
namespace WrelaBackends.SharedWords

structure Slice where
  off : Nat
  base : Nat
  size : Nat

def pack (base : Nat) : List (Nat × Nat) → List Slice
  | [] => []
  | (off,n) :: more => ⟨off,base,n⟩ :: pack (base+n) more

def count (cols : List (Nat × Nat)) := (cols.map Prod.snd).sum

def find (cols : List Slice) (off : Nat) := cols.find? (fun col => col.off == off)

theorem packed_bounds {cols : List (Nat × Nat)} {base : Nat} {s : Slice}
    (h : s ∈ pack base cols) : base ≤ s.base ∧ s.base + s.size ≤ base + count cols := by
  induction cols generalizing base with
  | nil => cases h
  | cons col cols ih =>
    obtain ⟨off,n⟩ := col
    simp only [pack,List.mem_cons] at h
    simp only [count,List.map_cons,List.sum_cons]
    rcases h with rfl | h
    · dsimp only
      omega
    · have b := ih h
      unfold count at b
      omega

theorem packed_disjoint {cols : List (Nat × Nat)} {base : Nat} {a b : Slice}
    (ha : a ∈ pack base cols) (hb : b ∈ pack base cols) (ne : a.off ≠ b.off) :
    a.base + a.size ≤ b.base ∨ b.base + b.size ≤ a.base := by
  induction cols generalizing base with
  | nil => cases ha
  | cons col cols ih =>
    obtain ⟨off,n⟩ := col
    simp only [pack,List.mem_cons] at ha hb
    rcases ha with rfl | ha <;> rcases hb with rfl | hb
    · exact (ne rfl).elim
    · exact .inl (packed_bounds hb).1
    · exact .inr (packed_bounds ha).1
    · exact ih ha hb

theorem address_valid {cols : List (Nat × Nat)} {base off idx : Nat} {s : Slice}
    (h : find (pack base cols) off = some s) (lt : idx < s.size)
    (budget : base + count cols ≤ 4096) :
    s.off = off ∧ base ≤ s.base + idx ∧ s.base + idx < 4096 := by
  have hit := List.find?_some h
  have bounds := packed_bounds (List.mem_of_find?_eq_some h)
  exact ⟨beq_iff_eq.mp hit,by omega,by omega⟩
end WrelaBackends.SharedWords
