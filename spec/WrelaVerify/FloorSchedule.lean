import WrelaVerify.FloorPass

/- The protected location is the settled physical command, separate
   from the proposal. Run the real prefix, clocked dispatch, refresh and
   tick update. The tail must frame every settled action. -/
namespace WrelaVerify.Floor
open WrelaLang WrelaCore Projection ReadEffects

def owners (p : TypedDeclProg) := (domainCardOf p.env "Agent").getD 0

def checkKernel : List TypedDynStmt → Bool
  | [.forEach _ _ .world lane "Agent" body] => checkRow lane body
  | _ => false

private theorem fold_rows {n : Nat} {step final : Mem → Nat → Mem}
    (each : ∀ m i, i < n → step m i = final m i) (xs : List Nat)
    (inside : ∀ i ∈ xs, i < n) (m : Mem) :
    xs.foldl step m = xs.foldl final m := by
  induction xs generalizing m with
  | nil => rfl
  | cons i xs ih =>
    rw [List.foldl_cons,List.foldl_cons,each _ i (inside _ (by simp))]
    exact ih (fun j hj => inside _ (List.mem_cons_of_mem i hj)) _

theorem kernel (ctx : EvalCtx) (m : Mem) {body : List TypedDynStmt}
    (live : ctx.inPrev = false) (quiet : stepsReadOnly ctx.prog)
    (dense : ctx.lay.pools.find? (·.poolName == "Agent") = none)
    (guarded : Guard.checked ctx.prog)
    (valid : Ledger.Valid ctx.lay (keys (owners ctx.prog))) (ok : checkKernel body) :
    runBody 1024 ctx m 0 body = (List.range (owners ctx.prog)).foldl (commit ctx.lay) m := by
  unfold checkKernel at ok
  split at ok <;> try contradiction
  rename_i _ _ lane ops
  let inner := Ledger.atPC ctx 0
  let atRow := fun i : Nat => {inner.pushLocal lane (.intV i) with loopFlatIdx :=
    inner.loopFlatIdx * (Nat.max 1 ((domainCardOf inner.prog.env "Agent").getD 1)) + i}
  let step := fun (mm : Mem) (i : Nat) => runBody 1023 (atRow i) mm 0 ops
  change (FieldEffects.iterationList ctx.prog ctx.lay m "Agent").foldl step m = _
  have full : FieldEffects.iterationList ctx.prog ctx.lay m "Agent" =
      List.range (owners ctx.prog) := by simp only [FieldEffects.iterationList,dense,owners]
  rw [full]
  apply fold_rows (n:=owners ctx.prog) _ _ (fun _ h => List.mem_range.mp h)
  intro mm i hi
  have here : Ledger.Here (atRow i) lane i := by
    refine ⟨live,?_,quiet⟩
    simp [atRow,EvalCtx.pushLocal,EvalCtx.findLocal]
  exact row mm guarded valid hi here ok

def slot (p : TypedDeclProg) := p.dynamics.findIdx (·.name == "settle")

def field (p : TypedDeclProg) (name : String) (kind : BlanketKind) : Bool :=
  (p.env.findField name).any fun f => f.dom == "Agent" && f.ty == .i32 && f.blanket == kind

def ports (p : TypedDeclProg) : Bool :=
  field p "Mind__command" .actuator && field p "Mind__force" .actuator &&
  field p "Body__action" .world && field p "Body__charge" .world

def schedule (p : TypedDeclProg) (lay : SoaLayout) : Bool :=
  match p.dynamics.drop (slot p) with
  | d :: tail => checkKernel d.body &&
    surrounded (Ledger.view lay (actions (owners p))) p lay (slot p) d tail
  | _ => false

def addresses (p : TypedDeclProg) (lay : SoaLayout) : Bool :=
  let ks := keys (owners p)
  (lay.pools.find? (·.poolName == "Agent")).isNone && Ledger.checked lay ks &&
    (let start := initDeclMem p lay
     ks.all fun k => (Ledger.location lay k).inBounds start)

def certify (p : TypedDeclProg) (lay : SoaLayout) : Bool :=
  ports p && owners p > 0 && Guard.checked p && stepsReadOnly p &&
  addresses p lay && schedule p lay

theorem one_step (p : TypedDeclProg) (lay : SoaLayout) (ok : certify p lay)
    (m : Mem) (fit : Ledger.Fits lay (keys (owners p)) m) :
    let after := (evalDeclStep p lay m).1
    Ledger.Fits lay (keys (owners p)) after ∧
      ∀ i < owners p, Ledger.amount lay after ("Body__action",i) =
        result lay (atEntry p lay (slot p) m) i := by
  simp only [certify,addresses,Bool.and_eq_true,Option.isNone_iff_eq_none] at ok
  obtain ⟨⟨⟨⟨_,guarded⟩,quiet⟩,⟨⟨dense,checked⟩,_⟩⟩,sched⟩ := ok
  have valid := Ledger.checked_sound checked
  unfold schedule at sched
  split at sched <;> try contradiction
  rename_i d tail atSlot
  obtain ⟨inside,around⟩ := Bool.and_eq_true_iff.mp sched
  obtain ⟨first,last⟩ := surround_sound _ _ _ _ _ _ m atSlot around
  let before := atEntry p lay (slot p) m
  let ctx := root p lay before ("dyn:" ++ d.name ++ "#" ++ toString (p.dynamics.take (slot p)).length)
  have e := kernel ctx before rfl quiet dense guarded valid inside
  have dispatch : executeAt p lay d before (p.dynamics.take (slot p)).length =
      (List.range (owners p)).foldl (commit lay) before := e
  rw [dispatch] at last
  obtain ⟨size,done⟩ := all_rows valid (List.range (owners p)) (fun _ h => List.mem_range.mp h)
    before (fit.move first.size.symm)
  refine ⟨fit.move (last.size.trans (size.trans first.size)).symm,fun i hi => ?_⟩
  have hit : ("Body__action",i) ∈ actions (owners p) :=
    List.mem_map_of_mem (f:=("Body__action",·)) (List.mem_range.mpr hi)
  have final := last.get _ (List.mem_map_of_mem (f:=Ledger.location lay) hit)
  have sent := done i hi
  rw [ite_eq_left (List.mem_range.mpr hi)] at sent
  exact (congrArg (fun r => match r with
      | some bs => fromTwosComp .i32 (decodeLEBytes bs)
      | none => (0 : Int)) final).trans sent

theorem reachable (p : TypedDeclProg) (lay : SoaLayout) (ok : certify p lay)
    (t : Nat) : Ledger.Fits lay (keys (owners p)) (evalDeclSteps p lay (initDeclMem p lay) t) := by
  induction t with
  | zero =>
    have guards := (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp ok).1).2
    exact List.all_eq_true.mp (Bool.and_eq_true_iff.mp guards).2
  | succ t ih =>
    rw [last_step]
    exact (one_step p lay ok _ ih).1

/-- The command at every successor boundary is exactly the guarded
    proposal, for the force and balance actually read at settlement. -/
theorem settled_action (p : TypedDeclProg) (lay : SoaLayout) (ok : certify p lay)
    (t i : Nat) (own : i < owners p) :
    let run := evalDeclSteps p lay (initDeclMem p lay)
    let before := atEntry p lay (slot p) (run t)
    Ledger.amount lay (run (t+1)) ("Body__action",i) = result lay before i := by
  dsimp only
  rw [last_step]
  exact (one_step p lay ok _ (reachable p lay ok t)).2 i own

theorem admissible (p : TypedDeclProg) (lay : SoaLayout) (ok : certify p lay)
    (t i : Nat) (own : i < owners p) :
    let run := evalDeclSteps p lay (initDeclMem p lay)
    let before := atEntry p lay (slot p) (run t)
    let action := Ledger.amount lay (run (t+1)) ("Body__action",i)
    action = 0 ∨ (action = Ledger.amount lay before ("Mind__command",i) ∧
      1 ≤ action ∧ action ≤ 20 ∧
      1 ≤ price action (Ledger.amount lay before ("Mind__force",i)) ∧
      price action (Ledger.amount lay before ("Mind__force",i)) ≤
        Ledger.amount lay before ("Body__charge",i)) := by
  let run := evalDeclSteps p lay (initDeclMem p lay)
  let before := atEntry p lay (slot p) (run t)
  have eq := settled_action p lay ok t i own
  dsimp only at eq ⊢
  rw [eq]
  by_cases rest : result lay before i = 0
  · exact Or.inl rest
  · have h := authorized (r:=Ledger.amount lay before ("Mind__command",i))
      (f:=Ledger.amount lay before ("Mind__force",i))
      (b:=Ledger.amount lay before ("Body__charge",i)) rest
    right
    unfold result
    rw [h.1]
    exact ⟨rfl,h.2⟩

end WrelaVerify.Floor
