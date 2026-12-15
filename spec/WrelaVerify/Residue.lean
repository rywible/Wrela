/- Range and modular meaning of the division-free word operations used in
   the integral adjoint. No wide accumulator is assumed inside the kernel. -/
import WrelaIR.Residue

namespace WrelaVerify.Residue
open WrelaIR.Residue

theorem basis_valid : Independent basis = true := by decide
set_option exponentiation.threshold 512 in
set_option maxRecDepth 4096 in
theorem capacity : 2 ^ 511 < modulus ∧ modulus < 2 ^ 512 ∧ modulus % 2 = 1 := by decide

theorem fold_mod {p : Nat} (hi : p < 65536) (z : Nat) :
    fold16 (65536-p) z % p = z % p := by
  have h : fold16 (65536-p) z + z / 65536 * p = z := by
    unfold fold16
    rw [Nat.mul_comm (z/65536),Nat.add_assoc,← Nat.add_mul,Nat.sub_add_cancel (by omega)]
    exact Nat.mod_add_div _ _
  exact (Nat.add_mul_mod_self_right _ (z/65536) p).symm.trans (congrArg (· % p) h)

theorem fold_bounds {p z : Nat} (lo : 65025 ≤ p) (h : z < 4294967296) :
    let f := fold16 (65536-p)
    f z ≤ 33553920 ∧ f (f z) ≤ 326656 ∧ f (f (f z)) < 2*p := by
  have b (x : Nat) : fold16 (65536-p) x ≤ 65535 + 511 * (x / 65536) := by
    unfold fold16
    exact Nat.add_le_add (by omega) (Nat.mul_le_mul_right _ (by omega))
  dsimp only
  have a := b z
  have c := b (fold16 (65536-p) z)
  have d := b (fold16 (65536-p) (fold16 (65536-p) z))
  omega

theorem narrow_eq {p x : Nat} (h : x < 2*p) : narrow p x = x % p := by
  unfold narrow
  split
  · rename_i ge
    rw [Nat.mod_eq_sub_mod ge,Nat.mod_eq_of_lt (by omega)]
  · exact (Nat.mod_eq_of_lt (by omega)).symm

theorem reduce_eq {p z : Nat} (lo : 65025 ≤ p) (hi : p < 65536)
    (h : z < 4294967296) : reduce p z = z % p := by
  unfold reduce
  dsimp only
  rw [narrow_eq (fold_bounds lo h).2.2,fold_mod hi,fold_mod hi,fold_mod hi]


theorem add_eq {p x y : Nat} (hx : x < p) (hy : y < p) :
    add p x y = (x+y)%p :=
  narrow_eq (by omega)

theorem sub_eq {p x y : Nat} (hx : x < p) (hy : y < p) :
    sub p x y = (x+p-y)%p := by
  unfold sub
  split
  · exact (Nat.mod_eq_of_lt (by omega)).symm
  · have h : x + p - y ≥ p := by omega
    rw [Nat.mod_eq_sub_mod h,Nat.mod_eq_of_lt (by omega)]
    omega

theorem mul_word {p x y : Nat} (hi : p < 65536) (hx : x < p) (hy : y < p) :
    x*y < 4294967296 :=
  Nat.lt_of_le_of_lt (Nat.mul_le_mul (show x ≤ 65535 by omega) (show y ≤ 65535 by omega)) (by decide)

theorem mul_eq {p x y : Nat} (lo : 65025 ≤ p) (hi : p < 65536) (hx : x < p) (hy : y < p) :
    mul p x y = (x*y)%p :=
  reduce_eq lo hi (mul_word hi hx hy)

theorem sign_shift {p : Nat} (hi : p < 65536) :
    (65536-p)*(65536-p)%p = 4294967296%p := by
  have h := Nat.sub_add_cancel (show p ≤ 65536 by omega)
  have left : (65536-p)%p = 65536%p := by
    simpa only [Nat.add_mod_right] using congrArg (· % p) h
  rw [Nat.mul_mod,left,← Nat.mul_mod]

theorem product_dvd {ps : List Nat} (ok : Independent ps = true) {z : Nat}
    (divides : ∀ p ∈ ps, p ∣ z) : ps.prod ∣ z := by
  induction ps with
  | nil => simp
  | cons p ps ih =>
    simp only [Independent,Bool.and_eq_true,beq_iff_eq] at ok
    rw [List.prod_cons]
    exact (Nat.coprime_iff_gcd_eq_one.mpr ok.1.2).mul_dvd_of_dvd_of_dvd
      (divides p (by simp)) (ih ok.2 fun q h => divides q (by simp [h]))

theorem independent_mem {ps : List Nat} (ok : Independent ps = true) {p : Nat} (mem : p ∈ ps) :
    65025 ≤ p ∧ p < 65536 := by
  induction ps with
  | nil => contradiction
  | cons q ps ih =>
    simp only [Independent,Bool.and_eq_true,decide_eq_true_eq] at ok
    rcases List.mem_cons.mp mem with eq | mem
    · exact eq.symm ▸ ok.1.1
    · exact ih ok.2 mem

theorem unique {x y : Int} (hx : Fits x) (hy : Fits y)
    (same : encode x = encode y) : x = y := by
  have h : modulus ∣ (x-y).natAbs := by
    apply product_dvd basis_valid
    intro p mem
    have hp : (p : Int) ≠ 0 := by have := independent_mem basis_valid mem; omega
    have e := List.map_inj_left.mp same p mem
    have he : x % (p : Int) = y % (p : Int) := by
      rw [← Int.toNat_of_nonneg (Int.emod_nonneg x hp),← Int.toNat_of_nonneg (Int.emod_nonneg y hp)]
      exact congrArg Int.ofNat e
    have d := Int.dvd_of_emod_eq_zero (Int.emod_eq_emod_iff_emod_sub_eq_zero.mp he)
    exact Int.natAbs_dvd_natAbs.mpr d
  apply Classical.byContradiction
  intro neq
  have h' := Nat.le_of_dvd (show 0 < (x-y).natAbs by omega) h
  unfold Fits at hx hy
  have := Int.natAbs_sub_le x y
  omega

theorem decode_checked {rs : List Nat} {x : Int}
    (ok : decode rs = some x) : Fits x ∧ encode x = rs := by
  have aux (z : Int) (he : (if 2 * z.natAbs < modulus && encode z == rs then some z else none) = some x) :
      Fits x ∧ encode x = rs := by
    split at he <;> try contradiction
    next h =>
      injection he with e
      subst x
      simpa only [Fits,Bool.and_eq_true,decide_eq_true_eq,beq_iff_eq] using h
  unfold decode at ok
  exact aux _ ok

theorem decode_sound {rs : List Nat} {x y : Int} (ok : decode rs = some x)
    (valid : Fits y) (expected : encode y = rs) : x = y :=
  unique (decode_checked ok).1 valid ((decode_checked ok).2.trans expected.symm)

/-- Addition, subtraction and multiplication commute with the signed
    integer lift when the operands are already encoded. -/
theorem ring_hom {p a b : Nat} {x y : Int} (lo : 65025 ≤ p) (hi : p < 65536)
    (ha : (a : Int) = x % (p : Int)) (hb : (b : Int) = y % (p : Int)) :
    (add p a b : Int) = (x+y) % (p : Int) ∧
    (sub p a b : Int) = (x-y) % (p : Int) ∧
    (mul p a b : Int) = (x*y) % (p : Int) := by
  have ha' := Int.emod_lt_of_pos x (show 0 < (p : Int) by omega)
  have hb' := Int.emod_lt_of_pos y (show 0 < (p : Int) by omega)
  have ax : a < p := by omega
  have by' : b < p := by omega
  rw [add_eq ax by',sub_eq ax by',mul_eq lo hi ax by']
  simp only [Int.natCast_emod,Int.natCast_sub (show b ≤ a+p by omega),Int.natCast_add,
    Int.natCast_mul,ha,hb]
  refine ⟨(Int.add_emod ..).symm,?_,(Int.mul_emod ..).symm⟩
  rw [show x % (p : Int) + p - y % (p : Int) = x % (p : Int) - y % (p : Int) + p by omega,
    Int.add_emod_right,← Int.sub_emod]

theorem signed_word {p : Nat} (lo : 65025 ≤ p) (hi : p < 65536) (x : BitVec 32) :
    (signed p x.toNat : Int) = x.toInt % (p : Int) := by
  have h : 65536-p ≤ 511 := by omega
  have h' : (65536-p)*(65536-p) < 4294967296 :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul h h) (by decide)
  unfold signed
  rw [BitVec.toInt_eq_toNat_cond]
  dsimp only
  rw [reduce_eq lo hi (show x.toNat < 4294967296 from x.isLt),reduce_eq lo hi h',sign_shift hi]
  split
  · rename_i ge
    rw [ite_eq_right (by omega)]
    exact (ring_hom (x := x.toNat) (y := (4294967296 : Nat)) lo hi
      (Int.natCast_emod _ _) (Int.natCast_emod _ _)).2.1
  · rename_i lt
    rw [ite_eq_left (by omega)]
    exact Int.natCast_emod _ _

end WrelaVerify.Residue
