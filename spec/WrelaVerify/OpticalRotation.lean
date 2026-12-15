import WrelaIR.ShapeRange

namespace WrelaVerify.OpticalRange
open WrelaLang WrelaIR.WordRegion

theorem square_nonnegative (x : Int) : 0 ≤ x*x := by
  simpa [Int.pow_succ] using Int.sq_nonneg x

theorem double_product (x y : Int) :
    -(x*x + y*y) ≤ 2*(x*y) ∧ 2*(x*y) ≤ x*x + y*y := by
  have a := square_nonnegative (x+y)
  have b := square_nonnegative (x-y)
  simp only [Int.add_mul,Int.mul_add,Int.sub_mul,Int.mul_sub,Int.mul_comm y x] at a b
  omega

def Cube (v : IntTriple) (b : Nat) :=
  v.1.natAbs ≤ b ∧ v.2.1.natAbs ≤ b ∧ v.2.2.natAbs ≤ b

def mass (s x y z : Int) := s*s + x*x + y*y + z*z

theorem mass_nonnegative (s x y z : Int) : 0 ≤ mass s x y z := by
  have := square_nonnegative s
  have := square_nonnegative x
  have := square_nonnegative y
  have := square_nonnegative z
  unfold mass
  omega

/-- Every matrix entry is at most the common denominator in magnitude.
    The same estimates bound the intermediate sums of products. -/
theorem sandwich_bound (s x y z : Int) :
    let rows := sandwichRows s x y z
    let n := (mass s x y z).toNat
    Cube rows.1 n ∧ Cube rows.2.1 n ∧ Cube rows.2.2 n := by
  have := square_nonnegative s
  have := square_nonnegative x
  have := square_nonnegative y
  have := square_nonnegative z
  have := double_product x y
  have := double_product s z
  have := double_product x z
  have := double_product s y
  have := double_product y z
  have := double_product s x
  simp only [Cube,sandwichRows,mass,Int.mul_add (2:Int),Int.mul_sub (2:Int)]
  repeat' apply And.intro
  all_goals omega

theorem product_bound {a x : Int} {n b : Nat}
    (aa : a.natAbs ≤ n) (xx : x.natAbs ≤ b) : (a*x).natAbs ≤ n*b := by
  rw [Int.natAbs_mul]
  exact Nat.mul_le_mul aa xx

/-- Include both partial sums. The WGSL and register backends associate
    the three-term addition in opposite orders. -/
def DotFits (r : IntTriple) (x y z : Int) : Prop :=
  (r.1*x).natAbs ≤ 2147483647 ∧ (r.2.1*y).natAbs ≤ 2147483647 ∧
  (r.2.2*z).natAbs ≤ 2147483647 ∧
  (r.1*x + r.2.1*y).natAbs ≤ 2147483647 ∧
  (r.2.1*y + r.2.2*z).natAbs ≤ 2147483647 ∧
  (rowDot r x y z).natAbs ≤ 2147483647

theorem dot_bound {r : IntTriple} {n b : Nat} {x y z : Int}
    (rc : Cube r n) (xc : Cube (x,y,z) b) :
    (rowDot r x y z).natAbs ≤ 3*n*b ∧ (3*n*b ≤ 2147483647 → DotFits r x y z) := by
  have hx := product_bound rc.1 xc.1
  have hy := product_bound rc.2.1 xc.2.1
  have hz := product_bound rc.2.2 xc.2.2
  dsimp only at hx hy hz
  rw [Nat.mul_assoc]
  simp only [DotFits,rowDot]
  constructor
  · omega
  · intro
    repeat' apply And.intro
    all_goals omega

theorem quotient_bound {q d : Int} {b : Nat}
    (pos : 0 < d) (within : q.natAbs ≤ b*d.toNat) : (q/d).natAbs ≤ b := by
  have upper : q ≤ (b:Int)*d := by
    have cast := Int.ofNat_le.mpr within
    rw [Int.natCast_mul, Int.toNat_of_nonneg (by omega : 0 ≤ d)] at cast
    omega
  have lower : (-(b:Int))*d ≤ q := by
    have cast := Int.ofNat_le.mpr within
    rw [Int.natCast_mul, Int.toNat_of_nonneg (by omega : 0 ≤ d)] at cast
    rw [Int.neg_mul]
    omega
  have hi := Int.ediv_le_of_le_mul pos upper
  have lo := (Int.le_ediv_iff_mul_le pos).mpr lower
  omega

theorem rotate_bound (m : Pga16Motor) {b : Nat} {x y z : Int}
    (xyz : Cube (x,y,z) b) :
    Cube (m.rotateDir x y z) (3*b) := by
  have ⟨a,c,d⟩ := sandwich_bound m.s m.b23 m.b31 m.b12
  rw [Pga16Motor.rotateDir]
  split
  · simp only [Cube] at *
    omega
  · rename_i hn
    have row (r : IntTriple) (rc : Cube r m.rotNormSq.toNat) :
        (rowDot r x y z / m.rotNormSq).natAbs ≤ 3*b := by
      apply quotient_bound (by omega)
      rw [Nat.mul_right_comm]
      exact (dot_bound rc xyz).1
    exact ⟨row _ a,row _ c,row _ d⟩

def DotPackFits (m : Pga16Motor) (x y z : Int) : Prop :=
  let (a,b,c) := sandwichRows m.s m.b23 m.b31 m.b12
  DotFits a x y z ∧ DotFits b x y z ∧ DotFits c x y z

theorem rotate_fits (m : Pga16Motor) {b : Nat} {x y z : Int}
    (xyz : Cube (x,y,z) b) (fits : 3*m.rotNormSq.toNat*b ≤ 2147483647) :
    DotPackFits m x y z := by
  have ⟨a,c,d⟩ := sandwich_bound m.s m.b23 m.b31 m.b12
  exact ⟨(dot_bound a xyz).2 fits,(dot_bound c xyz).2 fits,(dot_bound d xyz).2 fits⟩

end WrelaVerify.OpticalRange
