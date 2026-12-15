/- The sequential source loop visits every active index in order. Only
   after proving this simulation do we use cross-lane commutation. -/
import WrelaVerify.ColumnLane

namespace WrelaVerify.Columns
open WrelaLang WrelaCore WrelaIR WrelaBackends WrelaBackends.Direct Shader

theorem split_safe {l : Loop} (ok : l.unsplit.valid = true)
    (cap : spaceCard l.space ≤ 4096) (m : Heap) :
    (grid (spaceCard l.space)).foldl (lane l.writes) (some m) =
      l.writes.foldl sweep (some m) := by
  let n := spaceCard l.space
  have hn : n < 2^32 := Nat.lt_of_le_of_lt cap (by decide)
  change (grid n).foldl (lane l.unsplit.writes) (some m) = _
  rw [← issue_eq,issue_columns ok m (grid_unique (Nat.le_of_lt hn))]
  change l.writes.foldl (Shader.column (grid n)) (some m) = _
  suffices ∀ as : List Cell, ∀ s, (as.map (Cell.write n)).foldl (Shader.column (grid n)) s =
      (as.map (Cell.write n)).foldl sweep s from this l.cells _
  intro as
  induction as with
  | nil => intros; rfl
  | cons a as ih =>
    intro s
    have same : (a.write n).card.toNat = n := index32 hn
    rw [List.map_cons,List.foldl_cons,List.foldl_cons,full_grid (Nat.le_of_eq same) (Nat.le_of_lt hn),ih]

theorem dense_fold {l : Loop} (ok : l.unsplit.valid = true)
    (cap : spaceCard l.space ≤ 4096) {layout : MemoryLayout} {m : Mem}
    (wf : WFLayout layout m) (f : Mem → Nat → Mem)
    (step : ∀ h, WFLayout layout h → ∀ i, i < spaceCard l.space →
      Lane layout i h (f h i) l.writes) :
    Sim layout m ((List.range (spaceCard l.space)).foldl f m) l.writes := by
  have prefixRun : ∀ n ≤ spaceCard l.space, let out := (List.range n).foldl f m
        WFLayout layout out ∧ tickLens.read out = tickLens.read m ∧
        outside layout out = outside layout m ∧
        (grid n).foldl (lane l.writes) (some (view m)) = some (view out) := by
    intro n
    induction n with
    | zero => intro; exact ⟨wf,rfl,rfl,rfl⟩
    | succ n ih =>
      intro h
      obtain ⟨good,clock,rest,prev⟩ := ih (by omega)
      have one := step _ good n h
      simp only [List.range_succ,List.foldl_append,List.foldl_cons,List.foldl_nil]
      refine ⟨one.wf,one.clock.trans clock,one.rest.trans rest,?_⟩
      unfold grid at prev ⊢
      rw [List.range_succ,List.map_append,List.foldl_append,prev]
      exact one.shader
  obtain ⟨good,clock,rest,eq⟩ := prefixRun _ (Nat.le_refl _)
  rw [split_safe ok cap] at eq
  exact ⟨good,clock,rest,eq⟩


def runDyn (tp : TypedDeclProg) (lay : SoaLayout) (types : List TypeDecl) (tick fuel : Nat)
    (state : Mem × Nat) (d : TypedDynamicsDecl) : Mem × Nat :=
  let (m, di) := state
  if clockFiresAt tp.env types lay m tick (.clk d.clk) then
    let ctx : EvalCtx :=
      { prog := tp, types, lay, mPrev := m,
        holdPath := "dyn:" ++ d.name ++ "#" ++ toString di}
    let (_,next,_) := d.body.foldl (fun (c,mm,k) s =>
      let (c1,mm1) := evalTypedStmt fuel (c.childHold ("s" ++ toString k)) mm s
      ({c1 with holdPath := c.holdPath},mm1,k+1)) (ctx,m,0)
    (next,di+1)
  else (m,di+1)

theorem lower_matches {tp : TypedDeclProg} {lay : SoaLayout}
    {d : TypedDynamicsDecl} {l : Loop} (ok : lower tp lay d = .ok l)
    (types : List TypeDecl) (tick : Nat) {m : Mem} (wf : WFLayout lay.memLayout m)
    (di : Nat) {f : Nat} (depth : 3 ≤ f) :
    Sim lay.memLayout m (runDyn tp lay types tick (f+1) (m,di) d).1 l.writes := by
  unfold lower at ok
  split at ok <;> try contradiction
  rename_i clock
  split at ok <;> try contradiction
  rename_i loopEq
  split at ok <;> try contradiction
  rename_i space found
  dsimp only at ok
  split at ok <;> try contradiction
  rename_i accepted
  simp only [Bool.and_eq_true,decide_eq_true_eq,Option.isNone_iff_eq_none,beq_iff_eq] at accepted
  obtain ⟨⟨⟨⟨_,pool⟩,card⟩,_⟩,cap⟩ := accepted
  obtain ⟨cells,body,valid⟩ := bound_ok ok
  cases cells with
  | nil => contradiction
  | cons a as =>
    dsimp only at valid
    split at valid <;> try contradiction
    rename_i isolated
    cases valid
    unfold runDyn
    dsimp only
    rw [clockFiresAt,clockFiresAtFuel,clock]
    simp only [↓reduceIte, loopEq,List.foldl_cons,List.foldl_nil]
    rw [evalTypedStmt]
    dsimp only [EvalCtx.childHold]
    rw [pool,card]
    dsimp only
    apply dense_fold isolated cap wf
    intro h good i lt
    cases f with
    | zero => contradiction
    | succ f =>
      apply body_matches body _ _ _ good lt (by omega)
      exact ⟨rfl,rfl,by simp [EvalCtx.findLocal,EvalCtx.pushLocal]⟩

theorem dynamics_match {tp : TypedDeclProg} {lay : SoaLayout}
    {ds : List TypedDynamicsDecl} {ls : List Loop}
    (ok : ds.mapM (lower tp lay) = .ok ls)
    (types : List TypeDecl) (tick : Nat) {m : Mem} (wf : WFLayout lay.memLayout m)
    (di : Nat) {f : Nat} (depth : 3 ≤ f) :
    Sim lay.memLayout m ((ds.foldl (runDyn tp lay types tick (f+1)) (m,di)).1)
      (ls.flatMap Loop.writes) := by
  induction ds generalizing ls m di with
  | nil =>
    rw [List.mapM_nil] at ok
    cases ok
    exact Sim.skip wf
  | cons d ds ih =>
    rw [List.mapM_cons] at ok
    obtain ⟨l,first,h⟩ := bound_ok ok
    obtain ⟨rest,others,final⟩ := bound_ok h
    cases final
    have a := lower_matches first types tick wf di depth
    have b := ih others a.wf (runDyn tp lay types tick (f+1) (m,di) d).2
    exact a.join b

theorem set_clock {l : MemoryLayout} {m : Mem} (wf : WFLayout l m) (v : Word) :
    WFLayout l ((tickLens.write m v).getD m) := by
  cases h : tickLens.write m v with
  | none => exact wf
  | some n => exact tickLens.write_preserves_WFLayout wf h

theorem step_matches {tp : TypedDeclProg} {lay : SoaLayout} {ls : List Loop}
    (ok : tp.dynamics.mapM (lower tp lay) = .ok ls)
    (noHold : lay.holdSlots.isEmpty = true) (size : 4 ≤ lay.memLayout.stateBytes)
    {m : Mem} (wf : WFLayout lay.memLayout m) {f : Nat} (depth : 3 ≤ f) :
    WFLayout lay.memLayout (evalDeclStep tp lay m (f+1)).1 ∧
    outside lay.memLayout (evalDeclStep tp lay m (f+1)).1 = outside lay.memLayout m ∧
    ((ls.flatMap Loop.writes).foldl sweep (some (view m))).bind advance =
      some (view (evalDeclStep tp lay m (f+1)).1) := by
  let types : List TypeDecl := tp.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  let t := wasmMemReadU32 lay.memLayout m 0
  have start : tickLens.read m = some t := view_read wf (i := 0) (off := 0) rfl size
  have sim := dynamics_match ok types t.toNat wf 0 depth
  rw [sim.shader,evalDeclStep,start]
  simp only [refreshHoldSlots,noHold,↓reduceIte,Option.map_some,Option.getD_some,Option.bind_some]
  exact ⟨set_clock sim.wf _,(outside_tick sim.wf size _).trans sim.rest,
    advance_view sim.wf size (sim.clock.trans start)⟩

end WrelaVerify.Columns