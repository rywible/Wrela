import WrelaVerify.LiveDeltaCredit

/-!
Read-only Delta query credit for the actual checked Q12 pre-write read.
An integer floor is not differentiable. These contracts say precisely
which finite directions commute with the runtime floor, bound the error
of other directions, and prove the transpose of the gated affine cell.
No K/V write pullback and no statement about learning convergence.
-/
namespace WrelaVerify.DeltaReadCredit
open LiveDeltaCredit

private def read (dot : Int) : Int := clip (-16384) 16384 dot

def readCredit (dot dy : Int) : Int :=
  let safe := clip (-2147483647) 2147483646 dot
  let mid := read safe
  if read (safe-1) == mid-1 && read (safe+1) == mid+1 then dy else 0

theorem adjacent_probe_gate_exact (dot dy : Int) :
    readCredit dot dy = if -16384 < dot ∧ dot < 16384 then dy else 0 := by
  unfold readCredit read clip
  by_cases h : -16384 < dot ∧ dot < 16384 <;> simp [h]
  · have k : max (-2147483647) (min 2147483646 dot) = dot := by omega
    rw [k]
    have m : max (-16384) (min 16384 dot) = dot := by omega
    have l : max (-16384) (min 16384 (dot-1)) = dot-1 := by omega
    have r : max (-16384) (min 16384 (dot+1)) = dot+1 := by omega
    simp [m,l,r]
  · intro hl hr
    exfalso
    omega

theorem live_dot_shift_lattice (base turns : Int) :
    (base + 4096*turns) / 4096 - base / 4096 = turns := by omega

/-- Both endpoints in the same unclipped affine cell; arbitrary signed
    coordinates, no trip through an interior rail. -/
theorem lattice_finite_difference (base turns : Int)
    (first : -16384 ≤ base/4096 ∧ base/4096 ≤ 16384)
    (last : -16384 ≤ (base+4096*turns)/4096 ∧ (base+4096*turns)/4096 ≤ 16384) :
    read ((base + 4096*turns)/4096) - read (base/4096) = turns := by
  unfold read clip
  have hb : max (-16384) (min 16384 (base / 4096)) = base / 4096 := by omega
  have he : max (-16384) (min 16384 ((base + 4096 * turns) / 4096)) =
    (base + 4096 * turns) / 4096 := by omega
  rw [he,hb]
  exact live_dot_shift_lattice base turns

/-- General off-rail finite displacement: the quotient difference times
    4096 differs from the raw dot displacement by strictly one Q12 LSB.
    At clipped endpoints use their actual forward observation instead. -/
theorem finite_difference_rounding_residual (base delta : Int) :
    -4096 < 4096*((base+delta)/4096 - base/4096) - delta ∧
    4096*((base+delta)/4096 - base/4096) - delta < 4096 := by omega

private theorem sum_map_add {T : Type} (xs : List T) (a b : T → Int) :
    (xs.map (fun x => a x + b x)).sum = (xs.map a).sum + (xs.map b).sum := by
  induction xs with
  | nil => rfl
  | cons h hs ih => simp [ih]; omega

private theorem sums_swap {R C : Type} (rows : List R) (cols : List C) (f : R → C → Int) :
    (rows.map fun r => (cols.map (f r)).sum).sum =
      (cols.map fun c => (rows.map (fun r => f r c)).sum).sum := by
  induction rows with
  | nil =>
    induction cols with
    | nil => rfl
    | cons c cs ih => simpa using ih
  | cons r rest ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih]
    exact (sum_map_add cols (f r) (fun c => (rest.map fun r => f r c).sum)).symm

private theorem sum_mul {T : Type} (xs : List T) (a : T → Int) (b : Int) :
    (xs.map fun x => a x * b).sum = (xs.map a).sum * b := by
  induction xs with
  | nil => simp
  | cons x tail ih => simp only [List.map_cons, List.sum_cons, ih, Int.add_mul]

/-- Widened integer pairing for the local active affine cell. Output gates
    act on rows, and the transpose acts on arbitrary signed directions.
    Fixed-point shifts happen outside the dot, so this is not a theorem
    about distributing floors or the differentiability of an integer map. -/
theorem gated_widened_query_pairing {R C : Type} (rows : List R) (cols : List C)
    (state : R → C → Int) (dot dy : R → Int) (direction : C → Int) :
    (rows.map fun r => (cols.map fun c => state r c * direction c).sum *
        readCredit (dot r) (dy r)).sum =
    (cols.map fun c => (rows.map fun r => state r c * readCredit (dot r) (dy r)).sum *
        direction c).sum := by
  calc
    _ = (rows.map fun r => (cols.map fun c =>
          state r c * direction c * readCredit (dot r) (dy r)).sum).sum := by
      apply congrArg List.sum
      apply List.map_congr_left
      intro r hr
      exact (sum_mul cols (fun c => state r c * direction c) _).symm
    _ = (cols.map fun c => (rows.map fun r =>
          state r c * direction c * readCredit (dot r) (dy r)).sum).sum := sums_swap _ _ _
    _ = _ := by
      apply congrArg List.sum
      apply List.map_congr_left
      intro c hc
      rw [← sum_mul]
      apply congrArg List.sum
      apply List.map_congr_left
      intro r hr
      ac_rfl

end WrelaVerify.DeltaReadCredit
