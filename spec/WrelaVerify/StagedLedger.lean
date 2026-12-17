/- Exact posting from staged same-owner requests into existing accounts.
   A staging request is not itself an act or permission to spend. -/
import WrelaVerify.FloorDebit
import WrelaVerify.LedgerSchedule

namespace WrelaVerify.StagedLedger
open WrelaCore WrelaLang Ledger Projection FieldEffects ReadEffects

structure Transfer where
  debit : String
  into : String
  quote : String

structure Wiring where
  domain : String
  accounts : List String
  transfers : List Transfer

def money (w : Wiring) (n : Nat) : List Key :=
  (List.range n).flatMap fun i => w.accounts.map (·,i)

def watched (w : Wiring) (n : Nat) : List Key :=
  money w n ++ (List.range n).flatMap fun i => w.transfers.map (·.quote,i)

def members (w : Wiring) (t : Transfer) : Bool :=
  decide (t.debit ∈ w.accounts ∧ t.into ∈ w.accounts ∧ t.debit ≠ t.into)

def checkRow (w : Wiring) (lane : String) : List Transfer → List TypedDynStmt → Bool
  | [], body => body.isEmpty
  | t :: ts, body =>
    members w t &&
    ticket t.debit t.into lane (Floor.Billing.clipped lane t.debit (access lane t.quote))
      (body.take 3) &&
    checkRow w lane ts (body.drop 3)

def limit (available wanted : Int) := max 0 (min available wanted)

def post (lay : SoaLayout) (m : Mem) (i : Nat) (t : Transfer) : Mem :=
  move lay m (t.debit,i) (t.into,i)
    (limit (amount lay m (t.debit,i)) (amount lay m (t.quote,i)))

theorem money_mem {w : Wiring} {n i : Nat} {name : String}
    (owner : i < n) (field : name ∈ w.accounts) : (name,i) ∈ money w n := by
  exact List.mem_flatMap.mpr ⟨i,List.mem_range.mpr owner,List.mem_map_of_mem field⟩

theorem quote_mem {w : Wiring} {n i : Nat} {t : Transfer}
    (owner : i < n) (staged : t ∈ w.transfers) : (t.quote,i) ∈ watched w n := by
  exact List.mem_append_right _ (List.mem_flatMap.mpr
    ⟨i,List.mem_range.mpr owner,List.mem_map_of_mem staged⟩)

theorem kept {lay : SoaLayout} {w : Wiring} {n i : Nat} {t : Transfer} {key : Key}
    (v : Valid lay (watched w n)) (owner : i < n) (allowed : members w t)
    (visible : key ∈ watched w n) (apart : key.2 ≠ i) (m : Mem) :
    amount lay (post lay m i t) key = amount lay m key := by
  obtain ⟨src,dst,_⟩ := of_decide_eq_true (show decide (_ ∧ _ ∧ _) = true from allowed)
  exact move_keeps v
    (List.mem_append_left _ (money_mem owner src)) (List.mem_append_left _ (money_mem owner dst))
    visible (fun e => apart (congrArg Prod.snd e.symm))
    (fun e => apart (congrArg Prod.snd e.symm)) _ _

private theorem row {ctx : EvalCtx} {w : Wiring} {n i : Nat} {lane : String}
    (here : Here ctx lane i) (owner : i < n)
    (cash : Valid ctx.lay (money w n)) (v : Valid ctx.lay (watched w n))
    (m : Mem) (s : Safe ctx.lay (money w n) m) (pc : Nat)
    (specs : List Transfer) (sub : specs ⊆ w.transfers) (body : List TypedDynStmt)
    (ok : checkRow w lane specs body) :
    let after := specs.foldl (fun mm t => post ctx.lay mm i t) m
    runBody 1023 ctx m pc body = after ∧ Safe ctx.lay (money w n) after ∧
      ∀ key ∈ watched w n, key.2 ≠ i → amount ctx.lay after key = amount ctx.lay m key := by
  induction specs generalizing ctx m pc body with
  | nil =>
    have nil : body = [] := List.isEmpty_iff.mp ok
    subst body
    exact ⟨rfl,s,fun _ _ _ => rfl⟩
  | cons t ts ih =>
    simp only [checkRow,Bool.and_eq_true] at ok
    obtain ⟨⟨allowed,first⟩,rest⟩ := ok
    obtain ⟨sf,df,ne⟩ := of_decide_eq_true (show decide (_ ∧ _ ∧ _) = true from allowed)
    let src := money_mem (w:=w) owner sf
    let dst := money_mem (w:=w) owner df
    let q := limit (amount ctx.lay m (t.debit,i)) (amount ctx.lay m (t.quote,i))
    let site := (atPC ctx pc).childHold "rhs"
    have ref := quote_mem (w:=w) owner (sub List.mem_cons_self)
    have read (e : TypedExpr) (acc : access lane t.quote e) (f : Nat) (depth : 16 ≤ f) :
        evalTypedExpr (f+1) (site.childHold "arg0") m e = (.intV (amount ctx.lay m (t.quote,i)),m) := by
      obtain ⟨j,rfl⟩ := Nat.exists_eq_add_of_le' (show 1 ≤ f by omega)
      exact access_read (ctx:=site.childHold "arg0") v ref (((here.child _).child _).child _) acc j m
    have compute := Floor.Billing.read_clipped (ctx:=site) ((here.child _).child _)
      v (List.mem_append_left _ src) m (s.nonneg _ src) read
    obtain ⟨q',binder,qlo,qhi,same,fresh,run⟩ := ticket_exec here cash s src dst ne
      first pc (body.drop 3) (· = q) (fun e he => compute e he 1020 (by decide))
    subst q'
    rw [List.take_append_drop] at run
    have nextSafe := (move_exact cash s src dst (fun e => ne (congrArg Prod.fst e)) qlo qhi).1
    obtain ⟨ex,safe,other⟩ := ih (here.save fresh q).1 cash v _ nextSafe _
      (fun _ h => sub (List.mem_cons_of_mem _ h)) _ rest
    refine ⟨run.trans ex, safe, fun key hk hn => ?_⟩
    exact (other key hk hn).trans (kept v owner allowed hk hn m)

def owners (p : TypedDeclProg) (w : Wiring) := (domainCardOf p.env w.domain).getD 0

def checkKernel (w : Wiring) : List TypedDynStmt → Bool
  | [.forEach _ _ .world lane dom body] => dom == w.domain && checkRow w lane w.transfers body
  | _ => false

private theorem kernel {ctx : EvalCtx} {w : Wiring} {body : List TypedDynStmt}
    (live : ctx.inPrev = false) (quiet : stepsReadOnly ctx.prog)
    (dense : ctx.lay.pools.find? (·.poolName == w.domain) = none)
    (ok : checkKernel w body)
    (cash : Valid ctx.lay (money w (owners ctx.prog w)))
    (valid : Valid ctx.lay (watched w (owners ctx.prog w)))
    (m : Mem) (s : Safe ctx.lay (money w (owners ctx.prog w)) m) :
    let plan := fun mm i => w.transfers.foldl (fun s t => post ctx.lay s i t) mm
    let after := (List.range (owners ctx.prog w)).foldl plan m
    runBody 1024 ctx m 0 body = after ∧ Safe ctx.lay (money w (owners ctx.prog w)) after := by
  unfold checkKernel at ok
  split at ok <;> try contradiction
  rename_i sp clk lane dom ops
  obtain ⟨same, check⟩ := Bool.and_eq_true_iff.mp ok
  have eqDom := beq_iff_eq.mp same
  subst dom
  let inner := atPC ctx 0
  let atRow := fun i : Nat => {inner.pushLocal lane (.intV i) with loopFlatIdx :=
    inner.loopFlatIdx * (Nat.max 1 ((domainCardOf inner.prog.env w.domain).getD 1)) + i}
  let step := fun mm (i : Nat) => runBody 1023 (atRow i) mm 0 ops
  let plan := fun mm (i : Nat) => w.transfers.foldl (fun s t => post ctx.lay s i t) mm
  let n := owners ctx.prog w
  change let after := (List.range n).foldl plan m
    (iterationList ctx.prog ctx.lay m w.domain).foldl step m = after ∧ Safe ctx.lay (money w n) after
  have full : iterationList ctx.prog ctx.lay m w.domain = List.range n := by
    simp only [iterationList,dense,n,owners]
  rw [full]
  have walk : ∀ xs : List Nat, (∀ i ∈ xs, i < n) → ∀ initial,
      Safe ctx.lay (money w n) initial →
      xs.foldl step initial = xs.foldl plan initial ∧
        Safe ctx.lay (money w n) (xs.foldl plan initial) := by
    intro xs
    induction xs with
    | nil => exact fun _ m' safe => ⟨rfl,safe⟩
    | cons i is ih =>
      intro bound prior safe
      have here : Here (atRow i) lane i := by
        refine ⟨live,?_,quiet⟩
        simp [atRow,EvalCtx.pushLocal,EvalCtx.findLocal]
      obtain ⟨hit,after,_⟩ := row here (bound _ List.mem_cons_self) cash valid
        prior safe 0 w.transfers (fun _ h => h) _ check
      simp only [List.foldl_cons]
      change step prior i = plan prior i at hit
      rw [hit]
      exact ih (fun j h => bound _ (List.mem_cons_of_mem _ h)) _ after
  exact walk _ (fun _ h => List.mem_range.mp h) m s

def schedule (p : TypedDeclProg) (lay : SoaLayout) (w : Wiring) (k : Nat) : Bool :=
  match p.dynamics.drop k with
  | d :: tail => checkKernel w d.body && surrounded (view lay (money w (owners p w))) p lay k d tail
  | _ => false

def schema (p : TypedDeclProg) (w : Wiring) : Bool :=
  (w.accounts ++ w.transfers.map (·.quote)).all fun name =>
    (p.env.findField name).any fun f =>
      f.dom == w.domain && f.blanket == .world && f.ty == .i32

def certify (p : TypedDeclProg) (lay : SoaLayout) (w : Wiring) (k total : Nat) : Bool :=
  let n := owners p w
  n > 0 && !w.transfers.isEmpty && schema p w && stepsReadOnly p &&
    (lay.pools.find? (·.poolName == w.domain)).isNone &&
    checked lay (money w n) && checked lay (watched w n) &&
    initialized p lay (money w n) total && schedule p lay w k

theorem one_step (p : TypedDeclProg) (lay : SoaLayout) (w : Wiring) (k total : Nat)
    (ok : certify p lay w k total) (m : Mem) (s : Safe lay (money w (owners p w)) m) :
    let entry := atEntry p lay k m
    let expected := (List.range (owners p w)).foldl
      (fun mm i => w.transfers.foldl (fun ss t => post lay ss i t) mm) entry
    let next := (evalDeclStep p lay m).1
    Safe lay (money w (owners p w)) next ∧ Agrees (view lay (money w (owners p w))) next expected := by
  simp only [certify,Bool.and_eq_true,Option.isNone_iff_eq_none] at ok
  obtain ⟨⟨⟨⟨⟨basis,dense⟩,cash⟩,valid⟩,_⟩,sched⟩ := ok
  have quiet := basis.2
  unfold schedule at sched
  split at sched <;> try contradiction
  rename_i d tail chosen
  obtain ⟨shape,frameOk⟩ := Bool.and_eq_true_iff.mp sched
  obtain ⟨before,after⟩ := surround_sound _ _ _ _ _ _ m chosen frameOk
  let entry := atEntry p lay k m
  let ctx := root p lay entry ("dyn:" ++ d.name ++ "#" ++ toString (p.dynamics.take k).length)
  obtain ⟨e,safe⟩ := kernel (ctx:=ctx) rfl quiet dense shape (checked_sound cash) (checked_sound valid)
    entry (s.congr before.symm).1
  have posting : executeAt p lay d entry (p.dynamics.take k).length = _ := e
  rw [posting] at after
  exact ⟨(safe.congr after.symm).1,after⟩

/-- Every step at the real scheduled source boundary, from checked
    initialization. The quote is read at entry, not supplied by a receipt. -/
theorem reachable (p : TypedDeclProg) (lay : SoaLayout) (w : Wiring) (k total : Nat)
    (ok : certify p lay w k total) (t : Nat) :
    Safe lay (money w (owners p w)) (evalDeclSteps p lay (initDeclMem p lay) t) := by
  induction t with
  | zero => exact (initialized_sound p total (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp ok).1).2).1
  | succ t ih => rw [last_step]; exact (one_step p lay w k total ok _ ih).1

def northlight : Wiring := ⟨"Agent",
  ["res_energy_mj","res_reserve_mj","res_heat_mj","res_acoustic_mj"],
  [⟨"res_energy_mj","res_reserve_mj","pending_r_hold"⟩,
   ⟨"res_energy_mj","res_heat_mj","pending_r_spent"⟩,
   ⟨"res_heat_mj","res_acoustic_mj","pending_r_rad"⟩]⟩

def northlightSlot (p : TypedDeclProg) :=
  p.dynamics.findIdx (·.name == "account_resident_energy")

def certifyNorthlight (p : TypedDeclProg) (lay : SoaLayout) :=
  certify p lay northlight (northlightSlot p) 60000

end WrelaVerify.StagedLedger
