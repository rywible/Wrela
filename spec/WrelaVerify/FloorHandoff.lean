import WrelaVerify.FloorPosting

/- The account must be the very next dispatch. Read both contexts
   from the scheduled source semantics, including skipped clocks. -/
namespace WrelaVerify.Projection
open WrelaCore WrelaLang

theorem next_entry (v : View) (p : TypedDeclProg) (lay : SoaLayout) (k : Nat)
    (d : TypedDynamicsDecl) (tail : List TypedDynamicsDecl) (m : Mem)
    (sched : p.dynamics.drop k = d :: tail)
    (ok : surrounded v p lay k d tail = true) :
    atEntry p lay (k+1) m =
      executeAt p lay d (atEntry p lay k m) (p.dynamics.take k).length := by
  simp only [surrounded,Bool.and_eq_true] at ok
  unfold atEntry
  rw [List.take_add,sched,dynamics_append,List.take_one]
  change runDynamics p lay _ [d] _ _ = _
  rw [dynamics_cons,fires ok.1.1.2,Nat.zero_add]
  rfl

end WrelaVerify.Projection

namespace WrelaVerify.Floor.Billing
open WrelaCore WrelaLang Ledger Projection

variable {lay : SoaLayout} {n i : Nat} {a b : Mem}

theorem agreement {ks : List Key} {name : String} (agree : Agrees (view lay ks) a b)
    (h : (name,i) ∈ ks) : reading lay a i name = reading lay b i name := by
  unfold reading amount
  rw [agree.get _ (List.mem_map_of_mem h)]

theorem balances (agree : Agrees (view lay (accounts n)) a b) (hi : i < n) :
    books lay a i = books lay b i := by
  obtain ⟨c,r,h,t⟩ := money_keys hi
  unfold books
  rw [agreement agree c,agreement agree r,agreement agree h,agreement agree t]

theorem unchanged (v : Valid lay (keys n)) (hi : i < n)
    (xs : List Nat) (bound : ∀ j ∈ xs, j < n) (m : Mem) :
    let out := xs.foldl (commit lay) m
    reading lay out i "Mind__force" = reading lay m i "Mind__force" ∧
    reading lay out i "Body__charge" = reading lay m i "Body__charge" := by
  induction xs generalizing m with
  | nil => exact ⟨rfl,rfl⟩
  | cons j xs ih =>
    have action := (member (bound _ List.mem_cons_self)).2.2.2
    obtain ⟨_,f,c,_⟩ := member hi
    obtain ⟨fw,cw⟩ := ih (fun _ h => bound _ (List.mem_cons_of_mem _ h)) (commit lay m j)
    exact ⟨fw.trans (amount_else v action f (by simp) _ _),
      cw.trans (amount_else v action c (by simp) _ _)⟩

def entry (p : TypedDeclProg) (lay : SoaLayout) (m : Mem) :=
  atEntry p lay (slot p + 1) m

theorem handoff (p : TypedDeclProg) (lay : SoaLayout) (ok : Floor.certify p lay)
    (m : Mem) (hi : i < owners p) :
    let first := atEntry p lay (slot p) m
    let next := entry p lay m
    reading lay next i "Body__action" = reading lay (evalDeclStep p lay m).1 i "Body__action" ∧
    reading lay next i "Mind__force" = reading lay first i "Mind__force" ∧
    reading lay next i "Body__charge" = reading lay first i "Body__charge" := by
  simp only [Floor.certify,addresses,Bool.and_eq_true,Option.isNone_iff_eq_none] at ok
  obtain ⟨⟨⟨⟨_,guarded⟩,quiet⟩,⟨⟨dense,checked⟩,_⟩⟩,sched⟩ := ok
  have valid := checked_sound checked
  unfold schedule at sched
  split at sched <;> try contradiction
  rename_i d tail atSlot
  obtain ⟨inside,around⟩ := Bool.and_eq_true_iff.mp sched
  have last := (surround_sound _ _ _ _ _ _ m atSlot around).2
  let first := atEntry p lay (slot p) m
  let ctx := root p lay first ("dyn:" ++ d.name ++ "#" ++ toString (p.dynamics.take (slot p)).length)
  have dispatch : executeAt p lay d first (p.dynamics.take (slot p)).length =
      (List.range (owners p)).foldl (commit lay) first :=
    Floor.kernel ctx first rfl quiet dense guarded valid inside
  have hit : ("Body__action",i) ∈ actions (owners p) :=
    List.mem_map_of_mem (f:=("Body__action",·)) (List.mem_range.mpr hi)
  dsimp only [entry]
  rw [next_entry _ _ _ _ _ _ _ atSlot around]
  refine ⟨agreement last.symm hit,?_⟩
  rw [dispatch]
  exact unchanged valid hi _ (fun _ h => List.mem_range.mp h) first

end WrelaVerify.Floor.Billing
