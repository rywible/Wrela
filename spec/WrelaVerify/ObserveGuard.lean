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

/-! The checked observer uses a signed absorbing seed to skip entire ray
queries. The *predicate*, not the sign of the result, owns the final
selection: a legitimate miss can itself be a negative word. -/
def opticalProbe (take : Bool) (result : Int) :=
  short (fun a : Int => decide (0 ≤ a)) (fun _ _ => result)
    1 0 (if take then 0 else -1)

theorem optical_select_exact (closed : Bool) (wall sky : Int) :
    (if closed then opticalProbe closed wall else opticalProbe (!closed) sky) =
      (if closed then wall else sky) := by
  cases closed <;> rfl

theorem optical_coating_exact (weight mixed lit : Int) :
    (if weight > 0 then opticalProbe (decide (weight > 0)) mixed else lit) =
      (if weight > 0 then mixed else lit) := by
  by_cases h : weight > 0 <;> simp [h, opticalProbe, short]

/-! A low 24-bit key is the minimum candidate (depth, owner, shard).
The visit count occupies the high byte. We model the packed word as its
nonnegative integer value, prove the signed bound at **every** step,
and allow any key stream, including misses and ties. This is independent
of the geometric test that supplies each candidate. -/
theorem prism_key_layout (depth owner shard : Nat) (d : depth < 524288)
    (o : owner < 3) (s : shard < 8) :
    let k := depth*32 + owner*8 + shard
    k < 16777215 ∧ k / 32 = depth ∧ (k / 8) % 4 = owner ∧ k % 8 = shard := by
  dsimp
  omega

def prismAdvance (key : Nat → Nat) (_ : Nat) (a : Nat) : Nat :=
  let i := a / 16777216
  (i + 1) * 16777216 + min (a % 16777216) (key i)

def nearestPrismKey (key : Nat → Nat) : Nat → Nat → Nat → Nat
  | 0, _, best => best
  | n+1, i, best => nearestPrismKey key n (i+1) (min best (key i))

private theorem prism_prefix_exact (key : Nat → Nat) (n i best : Nat)
    (visits : n+i ≤ 8) (range : best < 16777216) :
    short (fun a : Nat => decide (a < 2147483648)) (prismAdvance key) n i
        (i*16777216 + best) =
      (i+n)*16777216 + nearestPrismKey key n i best ∧
    (i+n)*16777216 + nearestPrismKey key n i best < 2147483648 ∧
    nearestPrismKey key n i best < 16777216 := by
  induction n generalizing i best with
  | zero => simp only [short, nearestPrismKey, Nat.add_zero, true_and]; omega
  | succ n ih =>
    have count : (i*16777216 + best) / 16777216 = i := by omega
    have low : (i*16777216 + best) % 16777216 = best := by omega
    have ord : i+(n+1) = i+1+n := by omega
    have live : decide (i*16777216 + best < 2147483648) = true := decide_eq_true (by omega)
    simp only [short, live, ite_true, prismAdvance, count, low, nearestPrismKey, ord]
    exact ih (i+1) (min best (key i)) (by omega) (by omega)

/-- For an inactive broad-phase result, -1 is the unsigned word
    4294967295; the final select keeps the exact entering key. A live
    eight-prism scan instead returns the minimum of the entering key
    and all computed candidate keys. This covers signed rejection and
    the mask; it is not a soundness theorem for the geometric bounds. -/
theorem guarded_prisms_exact (candidate : Bool) (key : Nat → Nat) (best : Nat)
    (range : best < 16777216) :
    let hit := short (fun a : Nat => decide (a < 2147483648)) (prismAdvance key) 8 0
      (if candidate then best else 4294967295)
    (candidate = true → hit < 2147483648) ∧
    (if candidate then hit % 16777216 else best) =
      (if candidate then nearestPrismKey key 8 0 best else best) := by
  cases candidate with
  | false => simp [short]
  | true =>
    have h := prism_prefix_exact key 8 0 best (by decide) range
    simp only [ite_true, Nat.zero_mul, Nat.zero_add] at h ⊢
    rw [h.1]
    exact ⟨fun _ => h.2.1, by omega⟩

end WrelaVerify.OpticalRange
