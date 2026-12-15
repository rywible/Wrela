/- An untrusted choice of columns and path length can only suggest a
   witness. Acceptance requires exact recurrence, a checked observation
   on every edge and closure under the actual transition. -/
import WrelaVerify.ProjectedTick

namespace WrelaVerify.Projection
open WrelaCore WrelaLang FieldEffects

def cohortView (lay : SoaLayout) (pd : PoolLayoutDesc) : View :=
  let names := [pd.activeMaskCol,pd.countCol,pd.freeHeadCol,pd.freeNextCol,pd.genCol]
  lay.columns.flatMap fun col =>
    if col.elemTy == .hv4k || names.contains col.colName then
      (List.range col.card).map col.elemSpan
    else []

def path (next : Mem → Mem) : Nat → Mem → List Mem × Mem
  | 0, m => ([],m)
  | n+1, m =>
    let (rest,last) := path next n (next m)
    (m :: rest,last)

theorem path_next (next : Mem → Mem) (n : Nat) (start s : Mem)
    (mem : s ∈ (path next n start).1) :
    next s ∈ (path next n start).1 ∨ next s = (path next n start).2 := by
  induction n generalizing start with
  | zero => cases mem
  | succ n ih =>
    simp only [path,List.mem_cons] at mem ⊢
    rcases mem with rfl | rest
    · cases n with
      | zero => exact .inr rfl
      | succ k => exact .inl (.inr (List.mem_cons_self ..))
    · rcases ih _ rest with h | h
      · exact .inl (.inr h)
      · exact .inr h

def closed (v : View) (next : Mem → Mem) (safe : Mem → Bool) (n : Nat) (start : Mem) : Bool :=
  let (states,last) := path next (n+1) start
  states.any (equalOn v last) && states.all (fun s => safe (next s))

/-- The checked property concerns the full state and all steps, even when
    the full state never repeats and the projected loop has a transient. -/
theorem closed_sound (v : View) (p : TypedDeclProg) (lay : SoaLayout)
    (next : Mem → Mem) (safe query : Mem → Bool) (n : Nat) (m : Mem)
    (init : query m = true)
    (edge : ∀ a b, Agrees v a b → safe (next b) = true →
      Agrees v (evalDeclStep p lay a).1 (next b) ∧ query (evalDeclStep p lay a).1 = true)
    (ok : closed v next safe n m = true) (t : Nat) :
    query (evalDeclSteps p lay m t) = true := by
  let states := (path next (n+1) m).1
  obtain ⟨cycle,all⟩ := Bool.and_eq_true_iff.mp ok
  obtain ⟨first,mem,eq⟩ := List.any_eq_true.mp cycle
  have follow (a b : Mem) (valid : query a = true) (hb : b ∈ states) (h : Agrees v a b) :
      query (evalDeclSteps p lay a t) = true := by
    induction t generalizing a b with
    | zero => exact valid
    | succ t ih =>
      have guard := List.all_eq_true.mp all b hb
      obtain ⟨nextView,nextValid⟩ := edge _ _ h guard
      rw [evalDeclSteps]
      rcases path_next next (n+1) m b hb with again | last
      · exact ih _ _ nextValid again nextView
      · rw [last] at nextView
        exact ih _ _ nextValid mem (nextView.trans ((equalOn_iff ..).mp eq))
  exact follow m m init (List.mem_cons_self ..) (.refl _ _)

end WrelaVerify.Projection
