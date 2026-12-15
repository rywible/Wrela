import WrelaVerify.SightFrame

namespace WrelaVerify.Sight
open WrelaLang WrelaIR

def gridSize (spacing : Int) := if spacing == 1 then 64 else 16
def offset (spacing : Int) := if spacing == 1 then 32 else 0

theorem page_range (s k : Int) : Film.ordinal s k < Film.pages s := by
  simp only [Film.ordinal,Film.pages,Film.columns]
  split <;> omega

theorem page_period (s k : Int) : Film.tile s (Film.ordinal s k) = Film.tile s k := by
  simp only [Film.tile,Film.ordinal,Film.pages,Film.columns]
  split <;> congr 1 <;> omega

/-- Every wide or narrow pixel has a physical page and lane.
    The crop on the 128² film is measured in camera coordinates. -/
theorem covered (s : Int) (x y : Nat) (hx : x < gridSize s) (hy : y < gridSize s) :
    ∃ page < Film.pages s, ∃ j < 8, (Film.tile s page).x + j = offset s + x ∧
      (Film.tile s page).y = offset s + y := by
  let k := Film.columns s
  let col := (x/8 + k/2) % k
  let r := (y + 4*k) % (8*k)
  refine ⟨r*k+col,?_,x%8,?_,?_,?_⟩
  all_goals
    simp only [col,r,k,Film.tile,Film.ordinal,Film.pages,Film.columns,gridSize,offset] at *
    by_cases narrow : s = 1 <;> simp [narrow] at * <;> omega

theorem unique (s : Int) (a b i j : Nat)
    (ha : a < Film.pages s) (hb : b < Film.pages s) (hi : i < 8) (hj : j < 8)
    (x : (Film.tile s a).x + i = (Film.tile s b).x + j)
    (y : (Film.tile s a).y = (Film.tile s b).y) : a = b ∧ i = j := by
  simp only [Film.tile,Film.ordinal,Film.pages,Film.columns] at *
  by_cases narrow : s = 1 <;> simp [narrow] at * <;> omega

end WrelaVerify.Sight
