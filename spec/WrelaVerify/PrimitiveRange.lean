/- Integer intermediates for the checked shape and ray algorithms. -/
import WrelaVerify.RotorScale

namespace WrelaVerify.OpticalRange
open WrelaLang WrelaIR.WordRegion

/-- The center choice in a repeated cell cannot increase the distance
    from zero. This also handles the tie at an even cell boundary. -/
theorem fold_contracts (x r : Int) : (foldAxis x r).natAbs ≤ x.natAbs := by
  rw [foldAxis]
  split
  · exact Nat.le_refl _
  · rename_i hr
    have lo := Int.emod_nonneg (x+r/2) (by omega : r ≠ 0)
    have hi := Int.emod_lt_of_pos (x+r/2) (by omega : 0 < r)
    change ((x+r/2) % r - r/2).natAbs ≤ x.natAbs
    by_cases centered : 0 ≤ x+r/2 ∧ x+r/2 < r
    · rw [Int.emod_eq_of_lt centered.1 centered.2]
      omega
    omega

theorem fold_words {x r : Int} (a : x.natAbs ≤ 1048576)
    (b : 0 < r) (c : r ≤ 1048576) :
    let q := (x+r/2)/r
    (x+r/2).natAbs ≤ 1572864 ∧ (q*r).natAbs ≤ 2097152 ∧ x - q*r = foldAxis x r := by
  have h := fold_contracts x r
  have eq : x - (x+r/2)/r*r = foldAxis x r := by
    rw [foldAxis,ite_eq_right (by omega : ¬r ≤ 0)]
    change _ = (x+r/2)%r-r/2
    rw [Int.emod_def,Int.mul_comm r]
    omega
  exact ⟨by omega, by omega, eq⟩

def sumSquares (x y z : Int) := x.natAbs*x.natAbs + y.natAbs*y.natAbs + z.natAbs*z.natAbs

theorem square_bound {x y z : Int} {b : Nat} (c : Cube (x,y,z) b) :
    sumSquares x y z ≤ 3*(b*b) := by
  have a := Nat.mul_self_le_mul_self c.1
  have d := Nat.mul_self_le_mul_self c.2.1
  have e := Nat.mul_self_le_mul_self c.2.2
  dsimp only at a d e
  unfold sumSquares
  omega

theorem sqrt_le {n b : Nat} (h : n ≤ b*b) : isqrt n ≤ b := by
  apply Nat.le_of_not_lt
  intro hx
  have := Nat.mul_self_lt_mul_self hx
  have := (isqrt_spec n).1
  omega

theorem root_cube {x y z : Int} {b : Nat} (c : Cube (x,y,z) b) :
    norm3D x y z ≤ 2*b := by
  apply sqrt_le
  have squares := square_bound c
  change sumSquares x y z ≤ _
  rw [Nat.mul_mul_mul_comm]
  omega

theorem root_word {x y z : Int} (c : Cube (x,y,z) 4194304) :
    sumSquares x y z < 2^46 ∧ norm3D x y z < 2^23 := by
  have := square_bound c
  have lim : sumSquares x y z ≤ 8388607*8388607 := by omega
  have h : norm3D x y z ≤ 8388607 := sqrt_le lim
  omega

def conjugate (q : Pga16Motor) : Pga16Motor :=
  {q with b23 := -q.b23,b31 := -q.b31,b12 := -q.b12}

theorem conjugate_norm (q : Pga16Motor) : (conjugate q).rotNormSq = q.rotNormSq := by
  simp [conjugate,Pga16Motor.rotNormSq,Int.neg_mul,Int.mul_neg]

def PairFits (a b : Int) (n : Nat) :=
  (a*b).natAbs ≤ n ∧ (2*(a*b)).natAbs ≤ n

/-- Bounds the products formed before addition and subtraction. Every
    partial diagonal is a signed sum of a subset of the four squares.
    The off-diagonal entries and final rows have the sandwich bound. -/
def MatrixFits (q : Pga16Motor) : Prop :=
  let n := q.rotNormSq.toNat
  let s := q.s
  let x := q.b23
  let y := q.b31
  let z := q.b12
  let (a,b,c) := sandwichRows s x y z
  n ≤ 2147483647 ∧ Cube (x,y,z) 46340 ∧ s.natAbs ≤ 46340 ∧
  (s*s).natAbs + (x*x).natAbs + (y*y).natAbs + (z*z).natAbs = n ∧
  PairFits x y n ∧ PairFits s z n ∧ PairFits x z n ∧ PairFits s y n ∧
  PairFits y z n ∧ PairFits s x n ∧ Cube a n ∧ Cube b n ∧ Cube c n

private theorem component_bound {a : Int} (h : a*a ≤ 2147483647) : a.natAbs ≤ 46340 := by
  have e := Int.natAbs_mul_self (a:=a)
  apply Nat.le_of_not_lt
  intro large
  have := Nat.mul_self_le_mul_self (by omega : 46341 ≤ a.natAbs)
  omega

private theorem pair_bound {a b : Int} {n : Nat} (h : a*a+b*b ≤ n) : PairFits a b n := by
  have := double_product a b
  unfold PairFits
  omega

theorem matrix_fits (m : Pga16Motor) (h : m.rotNormSq.toNat ≤ 2147483647) :
    MatrixFits m := by
  have hs := square_nonnegative m.s
  have hx := square_nonnegative m.b23
  have hy := square_nonnegative m.b31
  have hz := square_nonnegative m.b12
  have ⟨a,b,c⟩ := sandwich_bound m.s m.b23 m.b31 m.b12
  simp only [MatrixFits,Cube,Pga16Motor.rotNormSq] at h ⊢
  refine ⟨h, ⟨component_bound ?_,component_bound ?_,component_bound ?_⟩,
    component_bound ?_, ?_, pair_bound ?_,pair_bound ?_,pair_bound ?_,
    pair_bound ?_,pair_bound ?_,pair_bound ?_,a,b,c⟩
  all_goals omega

theorem inverse_bounds (a b c d x y z : Int) {k : Nat}
    (xyz : Cube (x,y,z) k) (lim : 3 * max 1 (shapeRotor a b c d).rotNormSq.toNat * k ≤ 2147483647) :
    Cube ((sourceRotor a b c d).applyInvPoint x y z) (3*k) ∧
    DotPackFits (conjugate (shapeRotor a b c d)) x y z := by
  rw [shapeRotor_exact, Pga16Motor.applyInvPoint]
  simp only [shapeRotor,Int.sub_zero]
  constructor
  · exact rotate_bound _ xyz
  · apply rotate_fits _ xyz
    rw [conjugate_norm]
    have h := Nat.mul_le_mul_right k (Nat.mul_le_mul_left 3
      (Nat.le_max_right 1 (shapeRotor a b c d).rotNormSq.toNat))
    exact Nat.le_trans h lim

end WrelaVerify.OpticalRange
