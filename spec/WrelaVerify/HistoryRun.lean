/- Ordered publication over admitted inputs. The attempted trace belongs
   to the auditor. Only the entries in committedRev may be exposed. -/
import WrelaVerify.History
import WrelaVerify.FirstStop
import WrelaCore.Cert

namespace WrelaVerify.History
open WrelaCore

structure Head (W D : Type) where
  world : W
  detector : D
  committedRev : List W := []
  deriving DecidableEq

structure Policy (W D F R : Type) where
  check : W → W → Option F
  observe : D → W → W → D × List R

abbrev Cursor (W D F R : Type) := FirstStop.Cursor (Head W D) W (Sum F R)

variable {W D F R I : Type}
variable (p : Policy W D F R) (step : W → I → W)

/-- A failed invariant rejects the candidate before observation. A monitor
    stop publishes the triggering state and every reason in order. -/
def accept (s : Head W D) (w : W) : Head W D × List (Sum F R) :=
  match p.check s.world w with
  | some f => (s, [.inl f])
  | none =>
    let (d,rs) := p.observe s.detector s.world w
    (⟨w,d,w :: s.committedRev⟩, rs.map Sum.inr)

def advance (s : Cursor W D F R) : List I → Cursor W D F R
  | [] => s
  | i :: rest => if s.reasons.isEmpty then
      advance (FirstStop.push (accept p) s (step s.state.world i)) rest
    else s

theorem sealed (s : Cursor W D F R) (stop : s.reasons ≠ []) (xs : List I) :
    advance p step s xs = s := by
  cases xs <;> simp [advance,stop]

theorem append (s : Cursor W D F R) (xs ys : List I) :
    advance p step s (xs ++ ys) = advance p step (advance p step s xs) ys := by
  induction xs generalizing s with
  | nil => rfl
  | cons i xs ih =>
    simp only [List.cons_append,advance]
    split
    · exact ih _
    · exact (sealed p step _ (by simpa using ‹¬ s.reasons.isEmpty = true›) ys).symm

theorem reject (s : Cursor W D F R) (xs : List I) (i : I) (ys : List I)
    (ready : (advance p step s xs).reasons = []) (f : F)
    (bad : p.check (advance p step s xs).state.world
        (step (advance p step s xs).state.world i) = some f) :
    let prior := advance p step s xs
    advance p step s (xs ++ i :: ys) =
      ⟨prior.state,step prior.state.world i :: prior.seenRev,[.inl f]⟩ := by
  rw [append, advance, ite_eq_left (by simp [ready])]
  simp only [FirstStop.push, accept, bad]
  apply sealed
  simp

theorem trigger (s : Cursor W D F R) (xs : List I) (i : I) (ys : List I)
    (ready : (advance p step s xs).reasons = [])
    (good : p.check (advance p step s xs).state.world
        (step (advance p step s xs).state.world i) = none)
    (d : D) (rs : List R) (hit : rs ≠ [])
    (obs : p.observe (advance p step s xs).state.detector (advance p step s xs).state.world
        (step (advance p step s xs).state.world i) = (d,rs)) :
    let prior := advance p step s xs
    let w := step prior.state.world i
    advance p step s (xs ++ i :: ys) =
      ⟨⟨w,d,w :: prior.state.committedRev⟩, w :: prior.seenRev,rs.map Sum.inr⟩ := by
  rw [append,advance, ite_eq_left (by simp [ready])]
  simp only [FirstStop.push, accept, good, obs]
  apply sealed
  simp [hit]

/-- Invariants can be proved once for a single accepted candidate. -/
theorem preserve (inv : W → Prop)
    (localSafe : ∀ w i, inv w → p.check w (step w i) = none → inv (step w i))
    (s : Cursor W D F R) (start : inv s.state.world) (xs : List I) :
    inv (advance p step s xs).state.world := by
  induction xs generalizing s with
  | nil => exact start
  | cons i xs ih =>
    rw [advance]
    split
    · apply ih
      simp only [FirstStop.push,accept]
      split
      · exact start
      · exact localSafe _ _ start (by assumption)
    · exact start

theorem bound (s : Cursor W D F R) (xs : List I) :
    (advance p step s xs).state.committedRev.length ≤ s.state.committedRev.length + xs.length := by
  induction xs generalizing s with
  | nil => exact Nat.le_refl _
  | cons i xs ih =>
    rw [advance,List.length_cons]
    split
    · apply Nat.le_trans (ih _)
      simp only [FirstStop.push,accept]
      split <;> simp <;> omega
    · omega

/-- A whole interval earns credit only for committed ticks. The incoming
    cursor, including its detector, is supplied by the caller. -/
def Segment (s : Cursor W D F R) (xs : List I) (t : Cursor W D F R) : Prop :=
  advance p step s xs = t ∧
  t.state.committedRev.length = s.state.committedRev.length + xs.length

theorem identity (s : Cursor W D F R) : Segment p step s [] s := ⟨rfl,rfl⟩

theorem single (s : Cursor W D F R) (i : I) (ready : s.reasons = [])
    (good : p.check s.state.world (step s.state.world i) = none) :
    Segment p step s [i] (FirstStop.push (accept p) s (step s.state.world i)) := by
  simp [Segment,advance,ready,FirstStop.push,accept,good]

theorem compose {s u t : Cursor W D F R} {xs ys : List I}
    (a : Segment p step s xs u) (b : Segment p step u ys t) :
    Segment p step s (xs ++ ys) t := by
  exact ⟨by rw [append,a.1,b.1],by rw [b.2,a.2,List.length_append,Nat.add_assoc]⟩

/-- Any cut in an admitted interval yields a unique, complete checkpoint.
    Conversely, joining requires this very checkpoint on both sides. -/
theorem cut (s t : Cursor W D F R) (xs ys : List I) :
    Segment p step s (xs ++ ys) t ↔
      ∃ u, Segment p step s xs u ∧ Segment p step u ys t := by
  constructor
  · rintro ⟨eq,len⟩
    rw [append] at eq
    rw [List.length_append] at len
    have a := bound p step s xs
    have b := bound p step (advance p step s xs) ys
    rw [eq] at b
    exact ⟨_,⟨rfl,by omega⟩,eq,by omega⟩
  · rintro ⟨u,a,b⟩
    exact compose p step a b

theorem unique {s a b : Cursor W D F R} {xs : List I}
    (left : Segment p step s xs a) (right : Segment p step s xs b) : a = b :=
  left.1.symm.trans right.1

theorem no_earlier_stop {s t : Cursor W D F R} (xs : List I) (i : I) (ys : List I)
    (whole : Segment p step s (xs ++ i :: ys) t) :
    (advance p step s xs).reasons = [] := by
  apply Classical.byContradiction
  intro hit
  obtain ⟨eq,len⟩ := whole
  rw [append,sealed p step _ hit] at eq
  rw [← eq,List.length_append,List.length_cons] at len
  have := bound p step s xs
  omega

structure Request (W D F R I : Type) where
  policy : Policy W D F R
  transition : W → I → W
  start : Cursor W D F R
  tape : List I
  finish : Cursor W D F R

instance : CertGoal (Request W D F R I) where
  Valid q := Segment q.policy q.transition q.start q.tape q.finish

/-- Exact reference checker for small worlds. No digest or additional
    certificate is needed. Faster checkers must prove the same goal. -/
def check [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R]
    (q : Request W D F R I) : Bool :=
  let out := advance q.policy q.transition q.start q.tape
  decide (out.state = q.finish.state ∧ out.seenRev = q.finish.seenRev ∧
    out.reasons = q.finish.reasons ∧
    q.finish.state.committedRev.length = q.start.state.committedRev.length + q.tape.length)

theorem check_iff [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R]
    (q : Request W D F R I) :
    check q = true ↔ Segment q.policy q.transition q.start q.tape q.finish := by
  simp only [check,decide_eq_true_eq,Segment]
  generalize advance _ _ _ _ = out
  cases out
  cases q.finish
  simp [FirstStop.Cursor.mk.injEq, and_assoc]

instance [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R] :
    CertChecker (Request W D F R I) Unit where
  check q _ := check q
  sound q _ := (check_iff q).mp

end WrelaVerify.History
