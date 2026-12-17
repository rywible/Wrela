/- Fixed-rate cursor contract for MindTrainer.clock_tape4_step. This
   event/partition model is not an end-to-end proof of backend refinement. -/
import WrelaBackends.ParADTape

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

private theorem step_visible (c : Cursor) (e : Event) :
    (step c e).2.visible =
      (if e.sample && (base c e).ready then some (base c e).held else none) := by
  by_cases hs : e.sample
  · by_cases hp : (base c e).phase == 3 <;> simp [step, hs, hp]
  · simp [step, hs]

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
  · exact step_visible c e

/-- Proof-side stamps for completion events: the actual descriptor needs
    only the number of slots. Neither raw private values nor extra epoch
    fields are added to the emitted descriptor. -/
structure Completion where
  epoch : Nat
  tick : Nat
  deriving DecidableEq, Repr

structure RouteCursor where
  clock : Cursor
  epoch : Nat
  tick : Nat
  completed : List Completion

def routeEmpty : RouteCursor := ⟨empty, 0, 0, []⟩

/-- The same branch and index builders used by the two descriptor emitters. -/
def visibleSlot (visible : Bool) (count : Nat) : Option Nat :=
  if WrelaBackends.ParADTape.routeGuard (· && ·) id visible (decide (0 < count)) then
    some (WrelaBackends.ParADTape.routeIndex Nat.sub 1 count)
  else none

def routeStep (s : RouteCursor) (e : Event) : RouteCursor × Option Nat :=
  let next := step s.clock e
  let route := visibleSlot next.2.visible.isSome s.completed.length
  let epoch := s.epoch + (if e.reset then 1 else 0)
  let completed := if next.2.commit.isSome then s.completed ++ [⟨epoch,s.tick⟩] else s.completed
  (⟨next.1,epoch,s.tick+1,completed⟩, route)

def routeReplay (s : RouteCursor) : List Event → RouteCursor × List (Option Nat)
  | [] => (s, [])
  | e :: es =>
    let next := routeStep s e
    let tail := routeReplay next.1 es
    (tail.1, next.2 :: tail.2)

private theorem routeReplay_append (s : RouteCursor) (xs ys : List Event) :
    routeReplay s (xs ++ ys) =
      let pre := routeReplay s xs
      let later := routeReplay pre.1 ys
      (later.1, pre.2 ++ later.2) := by
  induction xs generalizing s with
  | nil => rfl
  | cons e es ih => simp [routeReplay, ih]

private theorem routeReplay_length (s : RouteCursor) (xs : List Event) :
    (routeReplay s xs).2.length = xs.length := by
  induction xs generalizing s with
  | nil => rfl
  | cons e es ih => simp [routeReplay, ih]

private theorem ready_without_commit (c : Cursor) (e : Event)
    (noCommit : (step c e).2.commit.isSome = false) :
    (step c e).1.ready = (base c e).ready := by
  by_cases hs : e.sample
  · by_cases hp : (base c e).phase == 3
    · simp [step, hs, hp] at noCommit
    · simp [step, hs, hp]
  · simp [step, hs]

private def validRoute (s : RouteCursor) : Prop :=
  s.clock.ready = true →
    ∃ stamp, s.completed.getLast? = some stamp ∧ stamp.epoch = s.epoch ∧ stamp.tick < s.tick

private theorem step_preserves (s : RouteCursor) (e : Event) (prior : validRoute s) :
    validRoute (routeStep s e).1 := by
  unfold validRoute
  dsimp only [routeStep]
  intro ready
  by_cases hp : (step s.clock e).2.commit.isSome = true
  · exact ⟨⟨s.epoch + (if e.reset then 1 else 0),s.tick⟩, by simp [hp], rfl, Nat.lt_succ_self _⟩
  · have noCommit : (step s.clock e).2.commit.isSome = false := by simpa using hp
    have priorReady := (ready_without_commit s.clock e noCommit).symm.trans ready
    by_cases reset : e.reset
    · simp [base, reset, empty] at priorReady
    · have h : s.clock.ready = true := by simpa [base,reset] using priorReady
      obtain ⟨last, found, same, earlier⟩ := prior h
      exact ⟨last, by simpa [noCommit] using found, by simpa [reset] using same, by omega⟩

private theorem replay_preserves (s : RouteCursor) (xs : List Event) (start : validRoute s) :
    validRoute (routeReplay s xs).1 := by
  induction xs generalizing s with
  | nil => exact start
  | cons e es ih => exact ih _ (step_preserves s e start)

/-- Causality for the compact delayed broadcast slot, under the event law.
    Source events are processed from the emitter's empty state.
    The indexed stamp comes from a completed group, strictly before its
    reader and in the same epoch; reset and inert events cannot observe
    a slot. Future events, padding capacity and horizon do not select any
    earlier route. This is not a backend-lowering or quantization theorem. -/
theorem delayed_broadcast_contract (xs ys : List Event) (e : Event) :
    let pre := routeReplay routeEmpty xs
    let state := pre.1
    let next := routeStep state e
    (routeReplay routeEmpty (xs ++ ys)).2.take xs.length = pre.2 ∧
    (∀ slot, next.2 = some slot → e.sample = true ∧ e.reset = false ∧
      ∃ stamp, state.completed[slot]? = some stamp ∧
        stamp.epoch = state.epoch ∧ stamp.tick < state.tick) ∧
    (e.reset = true → next.2 = none ∧ next.1.epoch = state.epoch+1) ∧
    (e.reset = false → e.sample = false → next.2 = none ∧ next.1.clock = state.clock ∧
      next.1.completed = state.completed ∧ next.1.epoch = state.epoch) := by
  dsimp only
  let s := (routeReplay routeEmpty xs).1
  have start : validRoute routeEmpty := by simp [validRoute,routeEmpty,empty]
  have lawful : validRoute s := replay_preserves routeEmpty xs start
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [routeReplay_append]
    dsimp only
    rw [List.take_append_of_le_length (by rw [routeReplay_length]; exact Nat.le_refl _)]
    rw [← routeReplay_length routeEmpty xs]
    simp
  · intro slot routed
    change visibleSlot (step s.clock e).2.visible.isSome s.completed.length = some slot at routed
    rw [step_visible] at routed
    by_cases hs : e.sample
    · by_cases reset : e.reset
      · simp [visibleSlot, WrelaBackends.ParADTape.routeGuard, hs, reset, base, empty] at routed
      · by_cases hr : s.clock.ready
        · obtain ⟨stamp, last, same, older⟩ := lawful hr
          have nonempty : s.completed ≠ [] := by
            intro eq
            simp [eq] at last
          have positive := List.length_pos_iff.mpr nonempty
          have idx : s.completed.length - 1 = slot := by
            simpa [visibleSlot, WrelaBackends.ParADTape.routeGuard, WrelaBackends.ParADTape.routeIndex,
              hs, reset, base, hr, positive] using routed
          refine ⟨hs, by simpa using reset, stamp, ?_, same, older⟩
          simpa [List.getLast?_eq_getElem?, idx] using last
        · simp [visibleSlot, WrelaBackends.ParADTape.routeGuard,hs,reset,base,hr] at routed
    · simp [visibleSlot, WrelaBackends.ParADTape.routeGuard,hs] at routed
  · intro reset
    simp [routeStep, step, base, reset, empty, visibleSlot, WrelaBackends.ParADTape.routeGuard]
    split <;> simp
  · intro reset inert
    simp [routeStep, step, base, reset, inert, visibleSlot, WrelaBackends.ParADTape.routeGuard]

#guard
  let sample : Event := ⟨1,true,false⟩
  let gap : Event := ⟨999,false,false⟩
  let reset : Event := ⟨999,false,true⟩
  let pre := List.replicate 4 sample ++ [gap,sample,reset]
  let (last,routes) := routeReplay routeEmpty (pre ++ List.replicate 5 sample)
  routes == [none,none,none,none,none,some 0,none,none,none,none,none,some 1] &&
  last.completed == [⟨0,3⟩,⟨1,10⟩]

end WrelaVerify.ClockTape
