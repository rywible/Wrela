/- Stable signed ranking shared by typed packets and ParIR columns. -/
namespace WrelaIR

def topKBetter (a b : Nat × Int) : Bool :=
  if a.2 != b.2 then a.2 > b.2 else a.1 < b.1

def topKInsert (k : Nat) (acc : List (Nat × Int)) (p : Nat × Int) : List (Nat × Int) :=
  let rec go : List (Nat × Int) → List (Nat × Int)
    | [] => [p]
    | h :: tl => if topKBetter p h then p :: h :: tl else h :: go tl
  (go acc).take k

/-- Deterministic tie-broken top-`k` selection over `(index, score)` pairs:
    higher score wins; exact tie broken strictly by **smaller index** (`i1 < i2`). -/
def selectTopK (k : Nat) (scores : List Int) : List Nat :=
  let indexed : List (Nat × Int) := (List.range scores.length).zip scores
  (indexed.foldl (topKInsert k) []).map Prod.fst

/-- **Theorem (`selectTopK_length_le`)**: `selectTopK k scores` always returns `≤ k` winner indices. -/
theorem selectTopK_length_le (k : Nat) (scores : List Int) :
    (selectTopK k scores).length ≤ k := by
  unfold selectTopK
  simp only [List.length_map]
  have hfold : ∀ (ps acc : List (Nat × Int)), acc.length ≤ k →
      (ps.foldl (topKInsert k) acc).length ≤ k := by
    intro ps
    induction ps with
    | nil => intro acc hacc; exact hacc
    | cons p rest ih =>
        intro acc _
        simp only [List.foldl_cons]
        apply ih
        unfold topKInsert
        exact List.length_take_le k _
  exact hfold _ [] (Nat.zero_le k)

/-- A top-k packet contains exactly the winning indices followed by -1.
    Padding cannot collide with an index, even when a score is negative. -/
def ranked8 (k : Nat) (scores : List Int) : List Int :=
  (selectTopK k scores).map Int.ofNat ++ List.replicate (8-k) (-1)

end WrelaIR
