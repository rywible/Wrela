/- Arithmetic contract for a local paid aperture; the world derives stock and
   sight from its physical state, not from this scalar predicate. -/
import WrelaCore.MemRegion

namespace WrelaVerify.LocalAperture

def norm (x : Int) : Int := if 0 ≤ x then x else -x

def bounded (x r : Int) : Int := max (-r) (min r x)

def openBody (x y z r : Int) : Prop :=
  (-r ≤ x ∧ x ≤ r) ∧ (-r ≤ y ∧ y ≤ r) ∧ (-r ≤ z ∧ z ≤ r) ∧
  norm (bounded x r) + norm (bounded y r) + norm (bounded z r) ≤ r

private theorem bounded_inside (x r : Int) (lo : -r ≤ x) (hi : x ≤ r) :
    bounded x r = x := by
  simp [bounded, Int.min_eq_right hi, Int.max_eq_right lo]

private theorem norm_nonneg (x : Int) : 0 ≤ norm x := by
  unfold norm
  split <;> omega

private theorem norm_le_implies (x r : Int) (h : norm x ≤ r) : -r ≤ x ∧ x ≤ r := by
  unfold norm at h
  split at h <;> omega

/-- The guards and clamping neither enlarge nor shrink the exact closed
    Manhattan ball, even on adversarial signed offsets. -/
theorem contact_range_exact (x y z r : Int) :
    openBody x y z r ↔ norm x + norm y + norm z ≤ r := by
  unfold openBody
  constructor
  · rintro ⟨⟨xl,xu⟩,⟨yl,yu⟩,⟨zl,zu⟩,h⟩
    rwa [bounded_inside x r xl xu, bounded_inside y r yl yu, bounded_inside z r zl zu] at h
  · intro h
    have nx := norm_nonneg x
    have ny := norm_nonneg y
    have nz := norm_nonneg z
    let xx := norm_le_implies x r (by omega)
    let yy := norm_le_implies y r (by omega)
    let zz := norm_le_implies z r (by omega)
    exact ⟨xx,yy,zz,by rwa [bounded_inside x r xx.1 xx.2, bounded_inside y r yy.1 yy.2,
          bounded_inside z r zz.1 zz.2]⟩

/-- Under the admitted physical radius, the clamped absolute-value sum cannot
    overflow signed 32-bit arithmetic, independently of malformed offsets. -/
theorem bounded_norm_word (x y z r : Int) (lo : 0 ≤ r) (hi : r ≤ 1000000) :
    0 ≤ norm (bounded x r) + norm (bounded y r) + norm (bounded z r) ∧
    norm (bounded x r) + norm (bounded y r) + norm (bounded z r) < 2147483648 := by
  have upper (u : Int) : bounded u r ≤ r := by
    unfold bounded
    exact Int.max_le.mpr ⟨by omega, Int.min_le_left ..⟩
  have lower (u : Int) : -r ≤ bounded u r := Int.le_max_left ..
  have nr (u : Int) : norm (bounded u r) ≤ r := by
    have hu := upper u
    have hl := lower u
    unfold norm
    split <;> omega
  have lx := norm_nonneg (bounded x r)
  have ly := norm_nonneg (bounded y r)
  have lz := norm_nonneg (bounded z r)
  have ux := nr x
  have uy := nr y
  have uz := nr z
  omega

end WrelaVerify.LocalAperture
