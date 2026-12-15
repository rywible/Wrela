/- Lift a certificate through a dense source loop and the complete
   clocked schedule, including refreshes, unrelated passes and the tick. -/
import WrelaVerify.LedgerPass
import WrelaVerify.ScheduleCut

namespace WrelaVerify.Ledger
open WrelaCore WrelaLang FieldEffects Projection ReadEffects

variable {lay : SoaLayout} {ks : List Key} {a b c : Mem}

structure Conserved (lay : SoaLayout) (ks : List Key) (a b : Mem) : Prop where
  safe : Safe lay ks b
  value : total lay b ks = total lay a ks

theorem Conserved.trans (p : Conserved lay ks a b) (q : Conserved lay ks b c) :
    Conserved lay ks a c := ⟨q.safe,q.value.trans p.value⟩

theorem frame (s : Safe lay ks a) (eq : Agrees (view lay ks) a b) :
    Conserved lay ks a b := ⟨(s.congr eq).1,(s.congr eq).2⟩

theorem each {α : Type} (xs : List α) (step : Mem → α → Mem) (s : Safe lay ks a)
    (h : ∀ x ∈ xs, ∀ m, Safe lay ks m → Conserved lay ks m (step m x)) :
    Conserved lay ks a (xs.foldl step a) := by
  induction xs generalizing a with
  | nil => exact ⟨s,rfl⟩
  | cons x xs ih =>
    have first := h x List.mem_cons_self a s
    exact first.trans (ih first.safe fun y hy => h y (List.mem_cons_of_mem _ hy))

def kernel (p : TypedDeclProg) (lay : SoaLayout) (ks : List Key) : List TypedDynStmt → Bool
  | [.forEach _ _ _ lane dom body] =>
    !body.isEmpty && (List.range (extent p lay dom)).all fun i => checkPass ks lane i body
  | _ => false

theorem kernel_sound (ctx : EvalCtx) (body : List TypedDynStmt)
    (h : ctx.inPrev = false) (quiet : stepsReadOnly ctx.prog = true)
    (ok : kernel ctx.prog ctx.lay ks body = true)
    (valid : Valid ctx.lay ks) (s : Safe ctx.lay ks a) :
    Conserved ctx.lay ks a (runBody 1024 ctx a 0 body) := by
  unfold kernel at ok
  split at ok <;> try contradiction
  rename_i _ _ _ lane dom ops
  let inner := atPC ctx 0
  let atRow := fun i : Nat => {inner.pushLocal lane (.intV i) with loopFlatIdx :=
    inner.loopFlatIdx * (Nat.max 1 ((domainCardOf inner.prog.env dom).getD 1)) + i}
  let step := fun (mm : Mem) (i : Nat) => runBody 1023 (atRow i) mm 0 ops
  change Conserved ctx.lay ks a ((iterationList ctx.prog ctx.lay a dom).foldl step a)
  apply each _ _ s
  intro i mem m safe
  have check := List.all_eq_true.mp (Bool.and_eq_true_iff.mp ok).2 i
    (List.mem_range.mpr (iteration_lt ctx.prog ctx.lay a dom i mem))
  have here : Here (atRow i) lane i := by
    refine ⟨h,?_,quiet⟩
    simp [atRow,EvalCtx.pushLocal,EvalCtx.findLocal]
  have preserves := pass_sound ks lane i ops check (atRow i) 0 here valid m safe
  exact ⟨preserves.1,preserves.2⟩

def scheduled (p : TypedDeclProg) (lay : SoaLayout) (ks : List Key) (k : Nat) : Bool :=
  match p.dynamics.drop k with
  | d :: tail => kernel p lay ks d.body && surrounded (view lay ks) p lay k d tail
  | _ => false

theorem scheduled_sound (p : TypedDeclProg) (k : Nat) (quiet : stepsReadOnly p = true)
    (valid : Valid lay ks) (ok : scheduled p lay ks k = true)
    (m : Mem) (s : Safe lay ks m) :
    Conserved lay ks m (evalDeclStep p lay m).1 := by
  unfold scheduled at ok
  split at ok <;> try contradiction
  rename_i d tail schedule
  obtain ⟨inside,around⟩ := Bool.and_eq_true_iff.mp ok
  obtain ⟨first,last⟩ := surround_sound _ _ _ _ _ _ m schedule around
  have before := frame s first.symm
  let ctx := root p lay (atEntry p lay k m)
    ("dyn:" ++ d.name ++ "#" ++ toString (p.dynamics.take k).length)
  have during := kernel_sound ctx d.body rfl quiet inside valid before.safe
  exact before.trans (during.trans (frame during.safe last.symm))

def initialized (p : TypedDeclProg) (lay : SoaLayout) (ks : List Key) (expected : Nat) : Bool :=
  let start := initDeclMem p lay
  decide ((expected : Int) ≤ ceiling) && total lay start ks == (expected : Int) &&
    ks.all fun k => (location lay k).inBounds start && decide (0 ≤ amount lay start k)

def checkLedger (p : TypedDeclProg) (lay : SoaLayout) (ks : List Key) (expected : Nat) : Bool :=
  checked lay ks && initialized p lay ks expected && stepsReadOnly p &&
  (List.range p.dynamics.length).any (scheduled p lay ks)

theorem initialized_sound (p : TypedDeclProg) (n : Nat)
    (ok : initialized p lay ks n = true) :
    Safe lay ks (initDeclMem p lay) ∧ total lay (initDeclMem p lay) ks = (n : Int) := by
  simp only [initialized,Bool.and_eq_true,decide_eq_true_eq,beq_iff_eq,List.all_eq_true] at ok
  obtain ⟨⟨limit,sum⟩,each⟩ := ok
  exact ⟨⟨fun k h => (each k h).1, fun k h => (each k h).2, sum ▸ limit⟩,sum⟩

theorem ledger_sound (p : TypedDeclProg) (n : Nat) (ok : checkLedger p lay ks n = true)
    (t : Nat) :
    let m := evalDeclSteps p lay (initDeclMem p lay) t
    Safe lay ks m ∧ total lay m ks = (n : Int) := by
  simp only [checkLedger,Bool.and_eq_true,List.any_eq_true] at ok
  obtain ⟨⟨⟨schema,init⟩,quiet⟩,k,_,sched⟩ := ok
  induction t with
  | zero => exact initialized_sound p n init
  | succ t ih =>
    rw [last_step]
    have next := scheduled_sound p k quiet (checked_sound schema) sched _ ih.1
    exact ⟨next.safe,next.value.trans ih.2⟩

end WrelaVerify.Ledger
