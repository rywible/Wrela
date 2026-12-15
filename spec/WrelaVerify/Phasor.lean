import WrelaIR.WordEval

/- Two products fit signed i32 individually. The sole nonrepresentable
   sum has exactly the 0x80000000 bit pattern. -/
namespace WrelaVerify.Phasor
open WrelaLang WrelaIR.WordRegion

def fits (x : Int) : Prop := -32768 ≤ x ∧ x ≤ 32767

theorem product {x y : Int} (hx : fits x) (hy : fits y) :
    -1073709056 ≤ x*y ∧ x*y ≤ 1073741824 := by
  unfold fits at hx hy
  by_cases nonneg : 0 ≤ x
  · have := Int.mul_le_mul_of_nonneg_left hy.1 nonneg
    have := Int.mul_le_mul_of_nonneg_left hy.2 nonneg
    omega
  · have nonpos : x ≤ 0 := by omega
    have := Int.mul_le_mul_of_nonpos_left nonpos hy.1
    have := Int.mul_le_mul_of_nonpos_left nonpos hy.2
    omega

abbrev Word := BitVec 32
abbrev bits (x : Int) := BitVec.ofInt 32 x

def shifted (w : Word) : Int :=
  let scaled := (evalBinary .shr true w 15).toInt
  max (-32768) (min 32767 scaled)

def imaginary (w : Word) : Int :=
  if w = 2147483648 then 32767 else shifted w

theorem normal {n : Int} (le : -2147483648 ≤ n) (lt : n < 2147483648) :
    shifted (bits n) = clampForSat .q15 (n / 32768) := by
  change max (-32768) (min 32767 ((bits n).sshiftRight 15).toInt) = _
  have eq : (bits n).toInt = n := BitVec.toInt_ofInt_eq_self (by decide) le lt
  rw [BitVec.toInt_sshiftRight,eq,Int.shiftRight_eq_div_pow]
  rfl

theorem overflow {n : Int} (lo : -2147483648 < n) (hi : n ≤ 2147483648) :
    imaginary (bits n) = clampForSat .q15 (n / 32768) := by
  by_cases h : n = 2147483648
  · subst n; decide
  have lt : n < 2147483648 := by omega
  have ne : bits n ≠ 2147483648 := by
    intro bad
    have eq : (bits n).toInt = n := BitVec.toInt_ofInt_eq_self (by decide) (by omega) lt
    rw [bad] at eq
    change -2147483648 = n at eq
    omega
  unfold imaginary
  rw [ite_eq_right_iff.mpr (fun h => (ne h).elim)]
  exact normal (by omega) lt

theorem complex {a b c d : Int} (ha : fits a) (hb : fits b) (hc : fits c) (hd : fits d) :
    (shifted (bits a * bits c - bits b * bits d),
     imaginary (bits a * bits d + bits b * bits c)) = q15ComplexMul a b c d := by
  have ac := product ha hc
  have bd := product hb hd
  have ad := product ha hd
  have bc := product hb hc
  simp only [bits,BitVec.sub_eq_add_neg,← BitVec.ofInt_mul,← BitVec.ofInt_neg,← BitVec.ofInt_add]
  exact Prod.ext (normal (by omega) (by omega)) (overflow (by omega) (by omega))

end WrelaVerify.Phasor
