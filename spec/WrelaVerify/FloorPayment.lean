import WrelaVerify.FloorHandoff

/- End-to-end source claim. A frame for the action alone leaves open
   whether the billed quantity agrees with its authorization. -/
namespace WrelaVerify.Floor.Billing
open WrelaCore WrelaLang Projection Ledger ReadEffects

def schema (p : TypedDeclProg) (lay : SoaLayout) : Bool :=
  let n := owners p
  field p "Body__reserve" .world && field p "Body__heat" .world &&
  field p "Body__acoustic" .world && checked lay (accounts n) && checked lay (watched n)

def startTotal (p : TypedDeclProg) (lay : SoaLayout) :=
  (total lay (initDeclMem p lay) (accounts (owners p))).toNat

def schedule (p : TypedDeclProg) (lay : SoaLayout) : Bool :=
  let k := slot p + 1
  match p.dynamics.drop k with
  | d :: tail => checkKernel d.body &&
    surrounded (view lay (accounts (owners p))) p lay k d tail
  | _ => false

def transfers (p : TypedDeclProg) (lay : SoaLayout) : Bool :=
  prices p && schema p lay && schedule p lay &&
    initialized p lay (accounts (owners p)) (startTotal p lay)

def certify (p : TypedDeclProg) (lay : SoaLayout) : Bool :=
  Floor.certify p lay && transfers p lay

theorem one_step (p : TypedDeclProg) (lay : SoaLayout) (ok : certify p lay)
    (m : Mem) (s : Safe lay (accounts (owners p)) m) :
    let out := (evalDeclStep p lay m).1
    Safe lay (accounts (owners p)) out ∧ ∀ i < owners p,
      books lay out i = (books lay m i).post
        (reading lay out i "Body__action")
        (reading lay (atEntry p lay (slot p) m) i "Mind__force") := by
  obtain ⟨guarded,cert⟩ := Bool.and_eq_true_iff.mp ok
  have h := guarded
  simp only [Floor.certify,addresses,Bool.and_eq_true,Option.isNone_iff_eq_none] at h
  obtain ⟨⟨⟨_,quiet⟩,⟨⟨dense,_⟩,_⟩⟩,_⟩ := h
  simp only [transfers,schema,Bool.and_eq_true] at cert
  obtain ⟨⟨⟨table,⟨⟨_,money⟩,all⟩⟩,sched⟩,_⟩ := cert
  have valid : Manifest lay (owners p) := ⟨checked_sound money,checked_sound all⟩
  simp only [schedule] at sched
  split at sched <;> try contradiction
  rename_i d tail atSlot
  obtain ⟨inside,around⟩ := Bool.and_eq_true_iff.mp sched
  obtain ⟨first,last⟩ := surround_sound _ _ _ _ _ _ m atSlot around
  let before := entry p lay m
  let ctx := root p lay before ("dyn:" ++ d.name ++ "#" ++ toString (p.dynamics.take (slot p+1)).length)
  obtain ⟨safe,done⟩ := kernel ctx before rfl quiet dense table valid inside (s.congr first.symm).1
  refine ⟨(safe.congr last.symm).1,fun i hi => ?_⟩
  obtain ⟨cmd,force,_⟩ := handoff p lay guarded m hi
  have bill : books lay (executeAt p lay d before (p.dynamics.take (slot p+1)).length) i =
      expected lay before i := done i hi
  exact (balances last hi).trans (bill.trans (by
    unfold expected
    dsimp only [before]
    rw [cmd,force]
    exact congrArg (fun u : Books => u.post _ _) (balances first hi)))

theorem safe_at (p : TypedDeclProg) (lay : SoaLayout) (ok : certify p lay) (t : Nat) :
    Safe lay (accounts (owners p)) (evalDeclSteps p lay (initDeclMem p lay) t) := by
  induction t with
  | zero =>
    have init := (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp ok).2).2
    exact (initialized_sound p _ init).1
  | succ t ih =>
    rw [last_step]
    exact (one_step p lay ok _ ih).1

/-- Every account at every committed successor boundary, including rest,
    zero credit, forced denial and exhausted recovery stock. -/
theorem statement (p : TypedDeclProg) (lay : SoaLayout) (ok : certify p lay)
    (t i : Nat) (hi : i < owners p) :
    let run := evalDeclSteps p lay (initDeclMem p lay)
    let action := reading lay (run (t+1)) i "Body__action"
    let force := reading lay (atEntry p lay (slot p) (run t)) i "Mind__force"
    books lay (run (t+1)) i = (books lay (run t) i).post action force := by
  dsimp only
  rw [last_step]
  exact (one_step p lay ok _ (safe_at p lay ok t)).2 i hi

theorem charge_at_guard (p : TypedDeclProg) (lay : SoaLayout) (ok : certify p lay)
    (m : Mem) (i : Nat) (hi : i < owners p) :
    reading lay (atEntry p lay (slot p) m) i "Body__charge" = (books lay m i).charge := by
  obtain ⟨guarded,h⟩ := Bool.and_eq_true_iff.mp ok
  have charge := (handoff p lay guarded m hi).2.2
  have sched := (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp h).1).2
  simp only [schedule] at sched
  split at sched <;> try contradiction
  rename_i d tail atSlot
  have first := (surround_sound _ _ _ _ _ _ m atSlot (Bool.and_eq_true_iff.mp sched).2).1
  exact charge.symm.trans (agreement first (money_keys hi).1)

/-- A non-rest command spends exactly its positive tariff, has no
    refund or cross-owner subsidy, and credits exactly that amount to
    the same owner's two sinks. The force is taken at authorization. -/
theorem paid_action (p : TypedDeclProg) (lay : SoaLayout) (ok : certify p lay)
    (t i : Nat) (hi : i < owners p) :
    let run := evalDeclSteps p lay (initDeclMem p lay)
    let start := books lay (run t) i
    let finish := books lay (run (t+1)) i
    let action := reading lay (run (t+1)) i "Body__action"
    let force := reading lay (atEntry p lay (slot p) (run t)) i "Mind__force"
    action ≠ 0 → 1 ≤ price action force ∧ price action force ≤ start.charge ∧
      finish.charge = start.charge - price action force ∧ finish.reserve = start.reserve ∧
      finish.heat + finish.acoustic = start.heat + start.acoustic + price action force := by
  intro run start finish action force live
  have guard := (Bool.and_eq_true_iff.mp ok).1
  obtain ⟨_,_,_,positive,funded⟩ := (admissible p lay guard t i hi).resolve_left live
  have enough : price action force ≤ start.charge :=
    Int.le_trans funded (Int.le_of_eq (charge_at_guard p lay ok _ i hi))
  refine ⟨positive,enough,?_⟩
  have done : finish = start.post action force := statement p lay ok t i hi
  rw [done]
  exact Books.paid start action force live enough

def Books.total (u : Books) : Int := u.charge + u.reserve + u.heat + u.acoustic

theorem Books.closed (u : Books) (cmd force : Int) :
    (u.post cmd force).total = u.total := by
  simp only [post,total]
  omega

/-- Conservation is per owner, even for rest, failed proposals and a
    completely exhausted account. No other owner can cover a deficit. -/
theorem owner_closed (p : TypedDeclProg) (lay : SoaLayout) (ok : certify p lay)
    (t i : Nat) (hi : i < owners p) :
    let start := initDeclMem p lay
    (books lay (evalDeclSteps p lay start t) i).total = (books lay start i).total := by
  induction t with
  | zero => rfl
  | succ t ih =>
    dsimp only
    rw [statement p lay ok t i hi,Books.closed]
    exact ih

end WrelaVerify.Floor.Billing
