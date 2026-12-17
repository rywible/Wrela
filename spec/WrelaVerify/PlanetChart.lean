/- An oriented cubed-sphere chart contract. A direction is the normalized
   ray through the one physical edge/corner point, not a face-local vector.
   This proves the chart and integer envelopes, not global flux calibration. -/
import Std
import Init.Data.Nat.Sqrt.Lemmas

namespace WrelaVerify.PlanetChart

inductive Face where
  | px | pz | nx | nz | py | ny

abbrev Vec := Int × Int × Int

def cube : Face → Int → Int → Vec
  | .px,u,v => (128,v,u)
  | .pz,u,v => (-u,v,128)
  | .nx,u,v => (-128,v,-u)
  | .nz,u,v => (u,v,-128)
  | .py,u,v => (u,128,v)
  | .ny,u,v => (u,-128,-v)

/-- Reversal is explicit at the rotated polar joins. No center-to-center
    interpolation, latitude snap, or arithmetic modulo creates the edge. -/
theorem edges (t : Int) :
    cube .px 128 t = cube .pz (-128) t ∧
    cube .pz 128 t = cube .nx (-128) t ∧
    cube .nx 128 t = cube .nz (-128) t ∧
    cube .nz 128 t = cube .px (-128) t ∧
    cube .px t 128 = cube .py 128 t ∧
    cube .pz t 128 = cube .py (-t) 128 ∧
    cube .nx t 128 = cube .py (-128) (-t) ∧
    cube .nz t 128 = cube .py t (-128) ∧
    cube .px t (-128) = cube .ny 128 (-t) ∧
    cube .pz t (-128) = cube .ny (-t) (-128) ∧
    cube .nx t (-128) = cube .ny (-128) t ∧
    cube .nz t (-128) = cube .ny t 128 := by
  simp [cube]

def corners : List (Vec × Vec × Vec) := [
  (cube .px 128 128,cube .pz (-128) 128,cube .py 128 128),
  (cube .px (-128) 128,cube .nz 128 128,cube .py 128 (-128)),
  (cube .nx (-128) 128,cube .pz 128 128,cube .py (-128) 128),
  (cube .nx 128 128,cube .nz (-128) 128,cube .py (-128) (-128)),
  (cube .px 128 (-128),cube .pz (-128) (-128),cube .ny 128 (-128)),
  (cube .px (-128) (-128),cube .nz 128 (-128),cube .ny 128 128),
  (cube .nx (-128) (-128),cube .pz 128 (-128),cube .ny (-128) (-128)),
  (cube .nx 128 (-128),cube .nz (-128) (-128),cube .ny (-128) 128)]

theorem corners_agree : corners.all (fun (a,b,c) => a == b && b == c) = true := by decide

/-- All deterministic fixed-point operations fed the shared radial ray agree
    at an edge, including normal rounding and any fixed incident direction. -/
theorem shared_polar_incidence {α : Type} (project : Vec → α) (t : Int) :
    project (cube .pz t 128) = project (cube .py (-t) 128) ∧
    project (cube .px t (-128)) = project (cube .ny 128 (-t)) :=
  ⟨congrArg project (edges t).2.2.2.2.2.1,
   congrArg project (edges t).2.2.2.2.2.2.2.2.1⟩

/-- The gnomonic area density uses this squared radial denominator.
    Swapping or reversing a chart coordinate doesn't change the metric. -/
def areaDen (u v : Int) : Int := 128*128 + u*u + v*v

theorem area_density_orientation (u v : Int) :
    areaDen u v = areaDen (-v) u ∧
    areaDen u v = areaDen v (-u) ∧
    areaDen u v = areaDen (-u) (-v) := by
  refine ⟨?_,?_,?_⟩
  all_goals simp only [areaDen, Int.neg_mul, Int.mul_neg, Int.neg_neg] <;> ac_rfl

/-- Exact integer rescale doesn't move the physical ray; the caller
    chooses a scale so all products still fit the signed source word. -/
theorem scale_window {r : Nat} (pos : 0 < r) (bound : r ≤ 256) :
    128 ≤ r * (256/r) ∧ r * (256/r) ≤ 256 := by
  have decomp := Nat.mod_add_div 256 r
  have rem := Nat.mod_lt 256 pos
  constructor
  · by_cases lo : r ≤ 128
    · omega
    · have one : 0 < 256/r := Nat.div_pos bound pos
      have mono := Nat.mul_le_mul_left r (show 1 ≤ 256/r by omega)
      omega
  · omega

theorem word_envelope {x y z : Nat} (hx : x ≤ 256) (hy : y ≤ 256) (hz : z ≤ 256) :
    (x*x+y*y+z*z)*4096 ≤ 805306368 ∧
    x*262144+32767 ≤ 67141631 ∧
    805306368 < 2^30 ∧ 3*4096^2+32768 < 2^31 := by
  have a := Nat.mul_le_mul hx hx
  have b := Nat.mul_le_mul hy hy
  have c := Nat.mul_le_mul hz hz
  omega

/-- d is at least 64 times every input component because it is the integer
    root of the scaled sum of squares. Consequently rounding a component
    with its positive denominator cannot exceed one in Q12. -/
theorem rounded_component_bound {a d : Nat} (hd : 0 < d) (axis : 64*a ≤ d) :
    (a*262144+d/2)/d ≤ 4096 := by
  have h : a*262144+d/2 < 4097*d := by omega
  have hi := (Nat.div_lt_iff_lt_mul hd).2 h
  omega

theorem root_search_step {root acc bit : Nat}
    (start : acc ≤ root ∧ root < acc+2*bit) :
    let next := if acc+bit ≤ root then acc+bit else acc
    next ≤ root ∧ root < next+bit := by
  dsimp
  split <;> omega

/-- With d an integer-root lower endpoint and d+1 the upper endpoint,
    the result brackets every physical quotient in that interval to one
    Q12 unit. This is a rational certificate (no floating axioms). -/
theorem rational_normal_bracket {a d : Nat} (radius : 8192 ≤ d) (axis : 64*a ≤ d) :
    let n := a*262144
    let q := (n + d/2)/d
    q ≤ 4096 ∧ (q-1)*(d+1) ≤ n ∧ n < (q+1)*d := by
  dsimp
  let n := a*262144
  let q := (n+d/2)/d
  change q ≤ 4096 ∧ (q-1)*(d+1) ≤ n ∧ n < (q+1)*d
  have hd : 0 < d := by omega
  have qcap : q ≤ 4096 := rounded_component_bound hd axis
  have decomp := Nat.mod_add_div (n+d/2) d
  have rem := Nat.mod_lt (n+d/2) hd
  change (n+d/2)%d + d*q = n+d/2 at decomp
  have upper : n < (q+1)*d := by
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm q d]
    omega
  refine ⟨qcap,?_,upper⟩
  by_cases qzero : q = 0
  · simp [qzero]
  have expand : q = (q-1)+1 := (Nat.sub_add_cancel (Nat.pos_of_ne_zero qzero)).symm
  have middle : d*q = (q-1)*d + d := by
    calc
      d*q = q*d := Nat.mul_comm _ _
      _ = ((q-1)+1)*d := congrArg (·*d) expand
      _ = (q-1)*d + d := by simp only [Nat.add_mul, Nat.one_mul]
  rw [Nat.mul_add, Nat.mul_one]
  omega

/-- The bit-search's accumulator is a disjoint low 15-bit word. Its high
    component is the next power of two. Neither limb can wrap in i32. -/
theorem root_packed_lanes {bit acc : Nat} (hb : bit ≤ 32768) (ha : acc < 32768) :
    let w := bit*32768 + acc
    w/32768 = bit ∧ w%32768 = acc ∧ w < 2^31 := by
  dsimp
  omega

private theorem root_cmp {v n r : Nat} (spec : r*r ≤ n ∧ n < (r+1)*(r+1)) :
    v*v ≤ n ↔ v ≤ r := by
  constructor
  · intro h
    by_cases yes : v ≤ r
    · exact yes
    · have mono := Nat.mul_le_mul (show r+1 ≤ v by omega) (show r+1 ≤ v by omega)
      omega
  · intro h
    exact Nat.le_trans (Nat.mul_le_mul h h) spec.1

def rootRounds (n : Nat) : Nat → Nat → Nat
  | 0,acc => acc
  | k+1,acc =>
    let t := acc + 2^k
    rootRounds n k (if t ≤ 32767 && t*t ≤ n then t else acc)

private theorem root_rounds_eq {n r : Nat} (cap : r ≤ 32767)
    (spec : r*r ≤ n ∧ n < (r+1)*(r+1)) (k : Nat) (acc : Nat)
    (range : acc ≤ r ∧ r < acc+2^k) : rootRounds n k acc = r := by
  induction k generalizing acc with
  | zero =>
    have : acc = r := by simp only [Nat.pow_zero] at range; omega
    exact this
  | succ k ih =>
    have sz : 2^(k+1) = 2*2^k := by
      rw [Nat.pow_succ, Nat.mul_comm]
    have step := root_search_step (root := r) (acc := acc) (bit := 2^k)
      ⟨range.1,by simpa only [sz] using range.2⟩
    have check (v : Nat) : (v ≤ 32767 ∧ v*v ≤ n) ↔ v ≤ r := by
      rw [root_cmp spec]
      omega
    simp only [rootRounds, Bool.and_eq_true, decide_eq_true_eq, check]
    apply ih
    exact step

/-- The 16-round integer root, under the admitted bound, returns the
    unique integer that brackets the exact square root. -/
theorem integer_root_exact {n r : Nat} (cap : r ≤ 32767)
    (spec : r*r ≤ n ∧ n < (r+1)*(r+1)) : rootRounds n 16 0 = r := by
  have bound : r < 0+2^16 := by
    change r < 65536
    omega
  exact root_rounds_eq cap spec 16 0 ⟨by omega,bound⟩

/-- The production argument cap is sufficient to identify the bit search
    with the standard integer square root, not a new notion of distance. -/
theorem scaled_root_is_standard {n : Nat} (bound : n ≤ 805306368) :
    rootRounds n 16 0 = Nat.sqrt n := by
  have lo := Nat.sqrt_le n
  have hi := Nat.lt_succ_sqrt n
  have cap : Nat.sqrt n ≤ 32767 := by
    by_cases k : Nat.sqrt n ≤ 32767
    · exact k
    · have h : 32768 ≤ Nat.sqrt n := by omega
      have mono := Nat.mul_le_mul h h
      omega
  exact integer_root_exact cap ⟨lo,hi⟩

/-- Restore the sign only after unsigned nearest rounding. In particular
    negative division is not a floor or a separately rounded approximation. -/
def signedRound (axis : Int) (d : Nat) : Int :=
  let magnitude : Nat := (axis.natAbs*262144 + d/2)/d
  if axis<0 then -(Int.ofNat magnitude) else Int.ofNat magnitude

theorem signed_round_is_odd (axis : Int) {d : Nat} (pos : 0 < d) :
    signedRound (-axis) d = -(signedRound axis d) := by
  by_cases zero : axis=0
  · subst axis
    have half : d/2 < d := by omega
    simp [signedRound, Nat.div_eq_of_lt half]
  · unfold signedRound
    rw [Int.natAbs_neg]
    by_cases neg : axis<0
    · have opp : ¬ -axis<0 := by omega
      simp only [ite_eq_left neg, ite_eq_right opp, Int.neg_neg]
    · have opp : -axis<0 := by omega
      simp only [ite_eq_left opp, ite_eq_right neg]

end WrelaVerify.PlanetChart
