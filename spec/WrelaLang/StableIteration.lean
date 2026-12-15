/- A bounded recurrence with no ordinal dependence. The equality test
   can decline a case. It cannot accept a false fixed point. -/
namespace WrelaLang

def iterateStable {α : Type} (n : Nat) (_same : α → α → Bool)
    (_sound : ∀ x y, _same x y = true → x = y) (f : α → α) (start : α) : α :=
  (List.range n).foldl (fun v _ => f v) start

def iterateFast {α : Type} (n : Nat) (same : α → α → Bool)
    (sound : ∀ x y, same x y = true → x = y) (f : α → α) (start : α) : α :=
  match n with
  | 0 => start
  | k+1 =>
    let next := f start
    if same start next then start else iterateFast k same sound f next

private theorem fixed_fold {α : Type} (f : α → α) (v : α) (h : v = f v) (is : List Nat) :
    is.foldl (fun x _ => f x) v = v := by
  induction is with
  | nil => rfl
  | cons i is ih => rw [List.foldl_cons, ← h, ih]

private theorem fast_fold {α : Type} (same : α → α → Bool)
    (sound : ∀ x y, same x y = true → x = y) (f : α → α) (v : α) (is : List Nat) :
    is.foldl (fun x _ => f x) v = iterateFast is.length same sound f v := by
  induction is generalizing v with
  | nil => rfl
  | cons i is ih =>
    rw [List.length_cons, iterateFast]
    split
    · exact fixed_fold f v (sound _ _ (by assumption)) _
    · rw [List.foldl_cons, ih]

@[csimp] theorem iterateStable_eq : @iterateStable = @iterateFast := by
  funext α n same sound f v
  simpa only [iterateStable, List.length_range] using fast_fold same sound f v (List.range n)

end WrelaLang
