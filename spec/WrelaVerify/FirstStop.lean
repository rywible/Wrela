/- Ordered first-stop inspection. A transition returns the complete canonical
   list of coincident causes from one observation. No compression premise is
   needed: an implementation may replay every input before commit. -/
import Std

namespace WrelaVerify.FirstStop

variable {State Sample Reason : Type}

structure Cursor (State Sample Reason : Type) where
  state : State
  seenRev : List Sample := []
  reasons : List Reason := []

abbrev Step (State Sample Reason : Type) := State → Sample → State × List Reason

variable (next : Step State Sample Reason)

def push (s : Cursor State Sample Reason) (x : Sample) : Cursor State Sample Reason :=
  let (after, reasons) := next s.state x
  ⟨after, x :: s.seenRev, reasons⟩

def inspect (s : Cursor State Sample Reason) : List Sample → Cursor State Sample Reason
  | [] => s
  | x :: xs => if s.reasons.isEmpty then inspect (push next s x) xs else s

theorem sealed (s : Cursor State Sample Reason) (hit : s.reasons ≠ [])
    (xs : List Sample) : inspect next s xs = s := by
  cases xs <;> simp [inspect, hit]

theorem append (s : Cursor State Sample Reason) (xs ys : List Sample) :
    inspect next s (xs ++ ys) = inspect next (inspect next s xs) ys := by
  induction xs generalizing s with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.cons_append, inspect]
    split
    · exact ih _
    · exact (sealed next _ (by simpa using ‹¬ s.reasons.isEmpty = true›) ys).symm

theorem hit_wins (s : Cursor State Sample Reason) (xs ys : List Sample)
    (hit : (inspect next s xs).reasons ≠ []) :
    inspect next s (xs ++ ys) = inspect next s xs := by
  rw [append, sealed next _ hit]

theorem clean_trace (s : Cursor State Sample Reason) (xs : List Sample)
    (clean : (inspect next s xs).reasons = []) :
    (inspect next s xs).seenRev = xs.reverse ++ s.seenRev := by
  induction xs generalizing s with
  | nil => rfl
  | cons x xs ih =>
    simp only [inspect] at clean ⊢
    split at clean
    · rename_i h
      rw [ite_eq_left h, ih _ clean]
      simp [push]
    · rename_i h
      simp [clean] at h

/-- A certificate with no earlier hit and a triggering sample determines
    the entire result, including the one-based offset and all simultaneous
    causes. No action in the suffix is evaluated by the recurrence. -/
theorem first (s : Cursor State Sample Reason) (xs : List Sample) (x : Sample) (ys : List Sample)
    (clean : (inspect next s xs).reasons = [])
    (hit : (next (inspect next s xs).state x).2 ≠ []) :
    let out := inspect next s (xs ++ (x :: ys))
    out = push next (inspect next s xs) x ∧
    out.seenRev.length = s.seenRev.length + xs.length + 1 ∧
    out.reasons = (next (inspect next s xs).state x).2 := by
  dsimp only
  rw [append, inspect, ite_eq_left (by simp [clean]), sealed next _ (by exact hit)]
  refine ⟨rfl, ?_, rfl⟩
  simp [push, clean_trace next _ _ clean, Nat.add_comm]

/-- Count up to the release threshold. A negative sample is the sole rearm. -/
def duration (limit : Nat) (prior : Nat) (positive : Bool) : Nat × List Unit :=
  if positive then
    let count := min (prior + 1) limit
    (count, if prior < limit ∧ count = limit then [()] else [])
  else (0, [])

theorem duration_clean (limit r n : Nat) (lt : r + n < limit) (past : List Bool) :
    inspect (duration limit) ⟨r, past, []⟩ (List.replicate n true) =
      ⟨r + n, List.replicate n true ++ past, []⟩ := by
  induction n generalizing r past with
  | zero => rfl
  | succ n ih =>
    have h : r + 1 < limit := by omega
    have step : duration limit r true = (r+1, []) := by
      simp [duration, Nat.min_eq_left (Nat.le_of_lt h), Nat.ne_of_lt h]
    rw [List.replicate_succ, inspect]
    simp only [List.isEmpty_nil, ite_true, push, step]
    rw [ih _ (by omega)]
    rw [← List.replicate_succ, List.replicate_succ']
    simp [Nat.add_comm, Nat.add_left_comm]

theorem duration_cross (limit r n : Nat) (atLimit : r + n + 1 = limit)
    (past tail : List Bool) :
    inspect (duration limit) ⟨r, past, []⟩ (List.replicate n true ++ (true :: tail)) =
      ⟨limit, true :: (List.replicate n true ++ past), [()]⟩ := by
  rw [append, duration_clean _ _ _ (by omega), inspect]
  have step : duration limit (r+n) true = (limit, [()]) := by
    have lt : r + n < limit := by omega
    simp [duration, atLimit, lt]
  simp only [List.isEmpty_nil, ite_true, push, step]
  exact sealed _ _ (by simp) _

theorem rearm (limit prior : Nat) : duration limit prior false = (0, []) := rfl

/-- Every newly observed stop admits the clean prefix and triggering input
    used by `first`. This also includes failure on the very first step. -/
theorem first_exists (s : Cursor State Sample Reason) (xs : List Sample)
    (start : s.reasons = []) (hit : (inspect next s xs).reasons ≠ []) :
    ∃ left x right, xs = left ++ x :: right ∧
      (inspect next s left).reasons = [] ∧
      (next (inspect next s left).state x).2 ≠ [] := by
  induction xs generalizing s with
  | nil => exact False.elim (hit start)
  | cons x xs ih =>
    by_cases h : (next s.state x).2 = []
    · simp only [inspect, start, List.isEmpty_nil, ite_true] at hit
      obtain ⟨ys, y, zs, eq, clean, why⟩ := ih _ h hit
      refine ⟨x :: ys, y, zs, by simp [eq], ?_⟩
      simpa only [inspect, start, List.isEmpty_nil, ite_true] using And.intro clean why
    · exact ⟨[],x,xs,rfl,start,h⟩

end WrelaVerify.FirstStop
