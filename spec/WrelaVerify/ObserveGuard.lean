/- Two exact decisions in the word lowering of observed surfaces. These
   prove the arithmetic and control models. They do not prove that Metal
   executes emitted shader tokens or establish scene-level ray coverage. -/
import WrelaVerify.OpticalRoot

namespace WrelaVerify.OpticalRange
open WrelaLang

theorem combined_mag (x y z : Nat) :
    x ||| (y ||| z) < 32768 ↔ x ≤ 32767 ∧ y ≤ 32767 ∧ z ≤ 32767 := by
  constructor
  · intro high
    have hx := Nat.lt_of_le_of_lt Nat.left_le_or high
    have hyz := Nat.lt_of_le_of_lt Nat.right_le_or high
    have hy := Nat.lt_of_le_of_lt Nat.left_le_or hyz
    have hz := Nat.lt_of_le_of_lt Nat.right_le_or hyz
    omega
  · rintro ⟨h,k,l⟩
    exact Nat.or_lt_two_pow (n:=15) (by omega)
      (Nat.or_lt_two_pow (by omega) (by omega))

def magnitudeLoop (x y z : Nat) : Nat :=
  if x ||| (y ||| z) < 32768 then
    greedy (fun q => q*q ≤ x*x+y*y+z*z) 16 0
  else greedy (wideTest x y z) 23 0

theorem magnitude_exact {x y z : Int} (range : Cube (x,y,z) 4194304) :
    magnitudeLoop x.natAbs y.natAbs z.natAbs = norm3D x y z := by
  rw [← root_loop_exact range]
  simp only [magnitudeLoop,rootLoop,combined_mag]

variable {A : Type} (alive : A → Bool) (step : Nat → A → A)

def guarded : Nat → Nat → A → A
  | 0, _, a => a
  | n+1, i, a => guarded n (i+1) (if alive a then step i a else a)

def short : Nat → Nat → A → A
  | 0, _, a => a
  | n+1, i, a => if alive a then short n (i+1) (step i a) else a

/-- An ordinal may influence every active step. Negative termination
    must be absorbing, even for the empty and the one-step cases. -/
theorem short_exact (n i : Nat) (a : A) :
    short alive step n i a = guarded alive step n i a := by
  induction n generalizing a i with
  | zero => rfl
  | succ n ih =>
    rw [guarded,short,← ih]
    split
    · rfl
    · rename_i stopped
      cases n with
      | zero => rfl
      | succ n => simp [short,stopped]

end WrelaVerify.OpticalRange
