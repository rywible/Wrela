/- S3 proof for the fraction comparisons in Matter.incoming.
   Products of the two capacities are mathematical integers, never
   multiplied by the temperature difference in the Wrela code. -/
import Std

namespace WrelaVerify.ConductionFace

def drop (g u v : Int) :=
  if g > 0 then g - (if u < v then 1 else 0)
  else if g < 0 then g + (if v < u then 1 else 0)
  else 0

def trunc (x d : Int) :=
  if 0 ≤ x then x/d else -((-x)/d)

theorem toward_zero (g u v d : Int) (pu : 0 ≤ u) (pv : 0 ≤ v)
    (hu : u < d) (hv : v < d) :
    drop g u v = trunc (g*d+u-v) d := by
  have pos : 0 < d := by omega
  have p (a : Int) (h : 0 < a) : d ≤ a*d := by
    have := Int.mul_le_mul_of_nonneg_right (show 1 ≤ a by omega) (Int.le_of_lt pos)
    simpa using this
  have n (a : Int) (h : a < 0) : a*d ≤ -d := by
    have := p (-a) (by omega)
    rw [Int.neg_mul] at this
    omega
  by_cases z : g = 0
  · subst g
    have flat (x : Int) (hh : 0 ≤ x) (hl : x < d) : x/d = 0 :=
      (Int.ediv_eq_iff_of_pos pos).mpr (by simp [hh,hl])
    simp [drop,trunc]
    split
    · rw [flat _ (by omega) (by omega)]
    · rw [flat _ (by omega) (by omega)]
      simp
  rcases Int.lt_or_gt_of_ne z with neg|posg
  · have := n g neg
    have sign : ¬ 0 ≤ g*d+u-v := by omega
    simp only [drop,trunc,ite_eq_right sign,ite_eq_right (Int.not_lt_of_ge (Int.le_of_lt neg)),
      ite_eq_left neg]
    apply Int.eq_neg_comm.mpr
    apply (Int.ediv_eq_iff_of_pos pos).mpr
    split <;> simp only [Int.neg_mul,Int.add_mul,Int.one_mul,Int.zero_mul] <;> omega
  · have := p g posg
    have sign : 0 ≤ g*d+u-v := by omega
    simp only [drop,trunc,ite_eq_left sign,ite_eq_left posg]
    symm
    apply (Int.ediv_eq_iff_of_pos pos).mpr
    split <;> simp only [Int.sub_mul,Int.one_mul,Int.zero_mul] <;> omega

structure Node where
  whole : Int
  r : Int
  c : Int
  spare : Int

def valid (a : Node) :=
  0 ≤ a.r ∧ a.r < a.c ∧ a.c ≤ 32768 ∧ 0 ≤ a.spare ∧
  0 ≤ a.whole ∧ a.whole < 2^30

def gap (a b : Node) := drop (b.whole-a.whole) (b.r*a.c) (a.r*b.c)
def clamp (q lo hi : Int) := min hi (max lo q)
def incoming (a b : Node) :=
  if 0 < b.whole-a.whole then
    clamp (b.whole-a.whole - if b.r*a.c < a.r*b.c then 1 else 0) 0 b.spare
  else if b.whole-a.whole < 0 then
    -(clamp (a.whole-b.whole - if a.r*b.c < b.r*a.c then 1 else 0) 0 a.spare)
  else 0

theorem exact_fraction (a b : Node) (ha : valid a) (hb : valid b) :
    gap a b = trunc ((b.whole-a.whole)*(a.c*b.c)+b.r*a.c-a.r*b.c) (a.c*b.c) ∧
    b.r*a.c < 2^31 ∧ a.r*b.c < 2^31 ∧
    -(2^30) ≤ b.whole-a.whole ∧ b.whole-a.whole < 2^30 := by
  unfold valid at ha hb
  have d := Int.mul_le_mul_of_nonneg_right (show a.c ≤ 32768 by omega)
    (show 0 ≤ b.c by omega)
  have u := Int.mul_lt_mul_of_pos_right (show b.r < b.c by omega) (show 0 < a.c by omega)
  rw [Int.mul_comm b.c a.c] at u
  have v := Int.mul_lt_mul_of_pos_right (show a.r < a.c by omega) (show 0 < b.c by omega)
  have pu := Int.mul_nonneg (show 0 ≤ b.r by omega) (show 0 ≤ a.c by omega)
  have pv := Int.mul_nonneg (show 0 ≤ a.r by omega) (show 0 ≤ b.c by omega)
  exact ⟨toward_zero _ _ _ _ pu pv u v,by omega,by omega,by omega,by omega⟩

theorem capped (a b : Node) (ha : valid a) (hb : valid b) :
    incoming a b = clamp (gap a b) (-a.spare) b.spare := by
  unfold valid at ha hb
  unfold incoming gap drop clamp
  split <;> split <;> repeat' first | omega | split

theorem opposite (a b : Node) :
    incoming a b + incoming b a = 0 := by
  unfold incoming
  split <;> split <;> first | omega | skip
  all_goals split <;> first | omega | skip
  all_goals split <;> omega

end WrelaVerify.ConductionFace
