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

/-- The display projection pads invisible lanes with signed MAX. This
    score is also the historical initial ceiling, never a strict win. -/
def minLoss8 (a b c d e f g h : Int) : Int :=
  (min (min (min a b) (min c d)) (min (min e f) (min g h)))

def firstLoss8 (a b c d e f g m : Int) : Int :=
  if m = 2147483647 then -1 else
  if a = m then 0 else
  if b = m then 1 else
  if c = m then 2 else
  if d = m then 3 else
  if e = m then 4 else
  if f = m then 5 else
  if g = m then 6 else 7

/-- Algebra of MindTrainer.draft_rank8 after masking, including the
    no-candidate case and the first-index tie rule. This theorem concerns
    ordering, not calibration or the quality of a draft. -/
theorem first_loss8_contract (a b c d e f g h : Int)
    (bounded : a ≤ 2147483647 ∧ b ≤ 2147483647 ∧ c ≤ 2147483647 ∧ d ≤ 2147483647 ∧ e ≤ 2147483647 ∧ f ≤ 2147483647 ∧ g ≤ 2147483647 ∧ h ≤ 2147483647) :
    let m := minLoss8 a b c d e f g h
    let i := firstLoss8 a b c d e f g m
    (i = -1 ∧ a = 2147483647 ∧ b = 2147483647 ∧ c = 2147483647 ∧ d = 2147483647 ∧ e = 2147483647 ∧ f = 2147483647 ∧ g = 2147483647 ∧ h = 2147483647) ∨
    (m < 2147483647 ∧ m ≤ a ∧ m ≤ b ∧ m ≤ c ∧ m ≤ d ∧ m ≤ e ∧ m ≤ f ∧ m ≤ g ∧ m ≤ h ∧
      ((i = 0 ∧ m = a) ∨
       (i = 1 ∧ m = b ∧ m < a) ∨
       (i = 2 ∧ m = c ∧ m < a ∧ m < b) ∨
       (i = 3 ∧ m = d ∧ m < a ∧ m < b ∧ m < c) ∨
       (i = 4 ∧ m = e ∧ m < a ∧ m < b ∧ m < c ∧ m < d) ∨
       (i = 5 ∧ m = f ∧ m < a ∧ m < b ∧ m < c ∧ m < d ∧ m < e) ∨
       (i = 6 ∧ m = g ∧ m < a ∧ m < b ∧ m < c ∧ m < d ∧ m < e ∧ m < f) ∨
       (i = 7 ∧ m = h ∧ m < a ∧ m < b ∧ m < c ∧ m < d ∧ m < e ∧ m < f ∧ m < g))) := by

  have least : minLoss8 a b c d e f g h ≤ minLoss8 a b c d e f g h := Int.le_refl _
  have present : ¬ (minLoss8 a b c d e f g h < minLoss8 a b c d e f g h) := Int.lt_irrefl _
  unfold minLoss8 at least present
  simp only [Int.le_min] at least
  simp only [Int.lt_min] at present
  simp only [minLoss8]
  generalize (min (min (min a b) (min c d)) (min (min e f) (min g h))) = z at *
  have finish : a ≠ z → b ≠ z → c ≠ z → d ≠ z → e ≠ z → f ≠ z → g ≠ z → z = h := by omega
  clear present
  unfold firstLoss8
  split
  · left; omega
  · right
    refine ⟨by omega, ?_⟩
    have le : z ≤ a ∧ z ≤ b ∧ z ≤ c ∧ z ≤ d ∧ z ≤ e ∧ z ≤ f ∧ z ≤ g ∧ z ≤ h := by omega
    refine ⟨le.1, le.2.1, le.2.2.1, le.2.2.2.1, le.2.2.2.2.1,
      le.2.2.2.2.2.1, le.2.2.2.2.2.2.1, le.2.2.2.2.2.2.2, ?_⟩
    split
    · left; omega
    split
    · right; left; omega
    split
    · right; right; left; omega
    split
    · right; right; right; left; omega
    split
    · right; right; right; right; left; omega
    split
    · right; right; right; right; right; left; omega
    split
    · right; right; right; right; right; right; left; omega
    right; right; right; right; right; right; right; omega
end WrelaVerify.ByteDraw
