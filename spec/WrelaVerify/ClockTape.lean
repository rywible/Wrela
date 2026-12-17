/- Fixed-rate cursor contract for MindTrainer.clock_tape4_step. This
   event/partition model is not an end-to-end proof of backend refinement. -/
import Std

namespace WrelaVerify.ClockTape

structure Cursor where
  phase : Nat
  partialSum : Int
  held : Int
  ready : Bool
  deriving DecidableEq, Repr

structure Event where
  value : Int
  sample : Bool
  reset : Bool
  deriving DecidableEq, Repr

structure Receipt where
  visible : Option Int
  commit : Option Int
  deriving DecidableEq, Repr

def empty : Cursor := ⟨0, 0, 0, false⟩

def base (c : Cursor) (e : Event) : Cursor := if e.reset then empty else c

/-- Integer model for a valid restored cursor and an admissible scalar event. -/
def step (c : Cursor) (e : Event) : Cursor × Receipt :=
  let b := base c e
  if e.sample then
    let visible := if b.ready then some b.held else none
    let total := b.partialSum + e.value
    if b.phase == 3 then
      let held := Int.tdiv total 4
      (⟨0, 0, held, true⟩, ⟨visible, some held⟩)
    else
      (⟨b.phase + 1, total, b.held, b.ready⟩, ⟨visible, none⟩)
  else (b, ⟨none, none⟩)

/-- No block length or padding count participates in a transition. -/
def replay (c : Cursor) : List Event → Cursor × List Receipt
  | [] => (c, [])
  | e :: es =>
    let next := step c e
    let later := replay next.1 es
    (later.1, next.2 :: later.2)

private theorem replay_append (c : Cursor) (xs ys : List Event) :
    replay c (xs ++ ys) =
      let pre := replay c xs
      let suffix := replay pre.1 ys
      (suffix.1, pre.2 ++ suffix.2) := by
  induction xs generalizing c with
  | nil => rfl
  | cons e es ih => simp [replay, ih]

/-- At every cut the resumed tape emits the same receipts; a true reset forgets
    the starting cursor; padding is inert; a completed slot consumes exactly
    four samples; the visible value is the old hold, not the new commit. -/
theorem causal_cursor_contract (c other : Cursor) (xs ys : List Event) (e : Event)
    (phase_ok : c.phase < 4) :
    (replay c (xs ++ ys) =
       let pre := replay c xs
       let suffix := replay pre.1 ys
       (suffix.1, pre.2 ++ suffix.2)) ∧
    (e.reset = true → step c e = step other e) ∧
    (e.reset = false → e.sample = false → step c e = (c, ⟨none, none⟩)) ∧
    (base c e).phase + (if e.sample then 1 else 0) =
      (step c e).1.phase + (if (step c e).2.commit.isSome then 4 else 0) ∧
    (step c e).1.phase < 4 ∧
    (step c e).2.visible =
      (if e.sample && (base c e).ready then some (base c e).held else none) := by
  have base_ok : (base c e).phase < 4 := by
    unfold base
    split <;> simp_all [empty]
  refine ⟨replay_append c xs ys, ?_, ?_, ?_, ?_, ?_⟩
  · intro reset
    simp [step, base, reset]
  · intro unreset invalid
    simp [step, base, unreset, invalid]
  · by_cases hs : e.sample
    · by_cases hp : (base c e).phase == 3
      · have h3 : (base c e).phase = 3 := by simpa using hp
        simp [step, hs, h3]
      · simp [step, hs, hp]
    · simp [step, hs]
  · by_cases hs : e.sample
    · by_cases hp : (base c e).phase == 3
      · simp [step, hs, hp]
      · have hn : (base c e).phase ≠ 3 := by simpa using hp
        simp [step, hs, hp]
        omega
    · simpa [step, hs] using base_ok
  · by_cases hs : e.sample
    · by_cases hp : (base c e).phase == 3 <;> simp [step, hs, hp]
    · simp [step, hs]

end WrelaVerify.ClockTape
