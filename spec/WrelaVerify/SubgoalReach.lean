/- Exact one-row projection of the eight-row SubgoalPlan square.
   The algebra is independent of graph values and of the row product.
   WrelaSubgoalReachSmoke binds it to the two executable source forms. -/
import Std

namespace WrelaVerify.SubgoalReach

abbrev Rows := Fin 8 → BitVec 32

def clampIndex (i : Int) : Fin 8 :=
  ⟨(max 0 (min i 7)).toNat, by
    have h0 : 0 ≤ max 0 (min i 7) := by omega
    have h7 : max 0 (min i 7) ≤ 7 := by omega
    omega⟩

/-- The branch tree in `SubgoalPlan.row_at`. The caller clamps before it. -/
def rowAt (m : Rows) (i : Int) : BitVec 32 :=
  if i < 4 then
    if i < 2 then if i == 0 then m 0 else m 1
    else if i == 2 then m 2 else m 3
  else if i < 6 then if i == 4 then m 4 else m 5
  else if i == 6 then m 6 else m 7

private theorem rowAt_exact (m : Rows) (i : Fin 8) :
    rowAt m (Int.ofNat i.val) = m i := by
  unfold rowAt
  repeat' first | split | contradiction
  all_goals
    apply congrArg m
    apply Fin.ext
    simp_all <;> omega

def bitAt (w : BitVec 32) (i : Fin 8) : Bool :=
  ((w.sshiftRight i.val) &&& 1#32) == 1#32

def fullSquare (rowProduct : BitVec 32 → Rows → BitVec 32) (m : Rows) : Rows :=
  fun i => rowProduct (m i) m

def baseline (rowProduct : BitVec 32 → Rows → BitVec 32) (m : Rows) (src dst : Int) : Bool :=
  bitAt (rowAt (fullSquare rowProduct m) (Int.ofNat (clampIndex src).val)) (clampIndex dst)

def selected (rowProduct : BitVec 32 → Rows → BitVec 32) (m : Rows) (src dst : Int) : Bool :=
  bitAt (rowProduct (rowAt m (Int.ofNat (clampIndex src).val)) m) (clampIndex dst)

/-- Specialize a pure square to the one queried row without changing the
    result for any incoming matrix or signed query, including both clamps.
    There is no cache or assumption that a later query has the same graph. -/
theorem selected_exact (rowProduct : BitVec 32 → Rows → BitVec 32)
    (m : Rows) (src dst : Int) :
    selected rowProduct m src dst = baseline rowProduct m src dst := by
  simp only [selected,baseline,rowAt_exact m (clampIndex src),
    rowAt_exact (fullSquare rowProduct m) (clampIndex src),fullSquare]

end WrelaVerify.SubgoalReach
