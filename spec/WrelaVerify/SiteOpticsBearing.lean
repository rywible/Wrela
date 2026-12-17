import Init.Omega

namespace WrelaVerify.SiteOpticsBearing

def cardinal (ex ez : Int) : Prop :=
   ((ex = 1 ∨ ex = -1) ∧ ez = 0) ∨ (ex = 0 ∧ (ez = 1 ∨ ez = -1))

def viewX (ex ez e n : Int) : Int := e * ex - n * ez
def viewZ (ex ez e n : Int) : Int := e * ez + n * ex

-- The horizon/up lane is copied by the checked source, not approximated
-- through angular rounding. This lemma checks the declined bearing cannot
-- affect horizontal directional products in the supported exact cases.
theorem xz_preserve_dot (ex ez e n de dn : Int) (h : cardinal ex ez) :
     viewX ex ez e n * viewX ex ez de dn + viewZ ex ez e n * viewZ ex ez de dn =
       e * de + n * dn := by
  rcases h with ⟨(h | h), h'⟩ | ⟨h, (h' | h')⟩ <;> subst ex <;> subst ez <;>
    simp [viewX, viewZ, Int.neg_mul, Int.mul_neg, Int.add_comm]

theorem xz_preserve_normSquared (ex ez e n : Int) (h : cardinal ex ez) :
    viewX ex ez e n * viewX ex ez e n + viewZ ex ez e n * viewZ ex ez e n = e*e+n*n :=
  xz_preserve_dot ex ez e n e n h

theorem cardinal_handedness (ex ez : Int) (h : cardinal ex ez) :
    ex * ex - (-ez) * ez = 1 := by
  rcases h with ⟨(h | h), h'⟩ | ⟨h, (h' | h')⟩ <;> subst ex <;> subst ez <;> decide

def incidence (exactUp : Int) : Int := max 0 (min 256 ((exactUp + 32768) / 65536))

theorem absent_beam_zero_incidence (up : Int) (h : up ≤ 0) : incidence up = 0 := by
  unfold incidence
  omega

-- Rounding the signed direction cannot replace the exact hemisphere
-- test: positive exact dot may still yield zero quantized incidence.
theorem dusk_precision_witness : incidence 1 = 0 ∧ (0 : Int) < 1 := by decide

end WrelaVerify.SiteOpticsBearing
