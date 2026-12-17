/- Algebra of the bounded Horner residues in MindTrainer.boltzmann_draw8_q15.
   Exact modulo is not a claim of unbiased sampling or backend refinement. -/
import Std
namespace WrelaVerify.ByteDraw
def word (d : List Nat) (initial : Nat := 0) : Nat :=
  d.foldl (fun n b => n * 256 + b) initial

def residue (m : Nat) (d : List Nat) (initial : Nat := 0) : Nat :=
  d.foldl (fun n b => (n * 256 + b) % m) (initial % m)

private theorem byte_reduction (m n b : Nat) :
    ((n % m) * 256 + b) % m = (n * 256 + b) % m := by
  rw [Nat.add_mod (n % m * 256), Nat.add_mod (n * 256)]
  rw [Nat.mul_mod (n % m), Nat.mul_mod n, Nat.mod_mod]

private theorem residue_exact (m : Nat) (d : List Nat) (initial : Nat) :
    residue m d initial = word d initial % m := by
  induction d generalizing initial with
  | nil => rfl
  | cons b tail ih =>
    simp only [residue, word, List.foldl_cons]
    rw [byte_reduction]
    change residue m tail (initial * 256 + b) = (word tail (initial * 256 + b)) % m
    exact ih _

private theorem residue_bounded_step {m n b : Nat} (hm : m ≤ 262144) (hn : n < m) (hb : b < 256) :
    n * 256 + b < 67108864 := by omega
/-- Congruence with the unsigned raw-word policy and the signed I32
    multiply-add bound for eight nonnegative weights of at most 32768. -/
theorem draw_residue_contract (mass n byte : Nat) (digits : List Nat)
    (hMass : mass ≤ 262144) (hN : n < mass) (hByte : byte < 256) :
    residue mass digits n = word digits n % mass ∧
      n * 256 + byte < 67108864 :=
  ⟨residue_exact mass digits n, residue_bounded_step hMass hN hByte⟩

end WrelaVerify.ByteDraw
