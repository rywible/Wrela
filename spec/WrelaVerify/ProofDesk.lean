/- Exact arithmetic for accepted physical proof-desk claim fragments. -/
import WrelaCore.MemRegion

namespace WrelaVerify.ProofDesk

/-- Signed word addition with a directional overflow check. -/
def acceptsSum (a b claimed : BitVec 32) : Bool :=
  let sum := a + b
  sum == claimed && decide (if b.toInt > 0 then a.toInt ≤ sum.toInt else sum.toInt ≤ a.toInt)

/-- An accepted sum is an integer equality, not merely a word equality. -/
theorem sum_exact (a b claimed : BitVec 32) :
    acceptsSum a b claimed = true ↔ a.toInt + b.toInt = claimed.toInt := by
  have al := BitVec.le_toInt a
  have ah := BitVec.toInt_lt (x := a)
  have bl := BitVec.le_toInt b
  have bh := BitVec.toInt_lt (x := b)
  change -2147483648 ≤ a.toInt at al
  change a.toInt < 2147483648 at ah
  change -2147483648 ≤ b.toInt at bl
  change b.toInt < 2147483648 at bh
  have cl := BitVec.le_toInt claimed
  have ch := BitVec.toInt_lt (x := claimed)
  change -2147483648 ≤ claimed.toInt at cl
  change claimed.toInt < 2147483648 at ch
  have decomp := Int.emod_add_mul_ediv (a.toInt + b.toInt) 4294967296
  have remainderLo := Int.emod_nonneg (a.toInt + b.toInt) (by decide : (4294967296:Int) ≠ 0)
  have remainderHi := Int.emod_lt_of_pos (a.toInt + b.toInt) (by decide : (0:Int) < 4294967296)
  simp only [acceptsSum, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, ← BitVec.toInt_inj,
    BitVec.toInt_add, Int.bmod]
  change (let wrap := if (a.toInt + b.toInt) % 4294967296 < 2147483648
      then (a.toInt + b.toInt) % 4294967296 else (a.toInt + b.toInt) % 4294967296 - 4294967296
    wrap = claimed.toInt ∧ if 0 < b.toInt then a.toInt ≤ wrap else wrap ≤ a.toInt) ↔ _
  dsimp only
  by_cases half : (a.toInt + b.toInt) % 4294967296 < 2147483648 <;>
    by_cases positive : 0 < b.toInt <;> simp only [half, positive, ↓reduceIte] <;> omega

/-- Equal Euclidean remainders and the quotient relation test the full
    mathematical difference without forming an overflowing word product. -/
theorem multiple_exact (a r d q : Int) (hd : 0 < d) :
    (a % d = r % d ∧ r / d + q = a / d) ↔ a - r = q * d := by
  constructor
  · intro ⟨hr, hq⟩
    have lhs := Int.emod_add_mul_ediv a d
    have rhs := Int.emod_add_mul_ediv r d
    rw [hr, ← hq, Int.mul_add, Int.mul_comm d q] at lhs
    omega
  · intro h
    have ha : a = r + q * d := by omega
    rw [ha, Int.add_mul_emod_self_right, Int.add_mul_ediv_right _ _ (by omega : d ≠ 0)]
    exact ⟨rfl, rfl⟩

end WrelaVerify.ProofDesk
