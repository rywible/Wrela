/- Relate the reservation to forEdge itself, including the flattened
   edge index and the previous memory actually captured by this pass. -/
import WrelaVerify.ForwardFlux

namespace WrelaVerify.Conduction
open WrelaCore WrelaLang Ledger Projection FieldEffects ReadEffects

def column (name : String) (n : Nat) := entries [name] (List.range n)

theorem column_mem {name : String} {n i : Nat} : (name,i) ∈ column name n ↔ i < n := by
  simp [column,entries,row]

theorem all_edges {lay : SoaLayout} {ks : List Key} {prior : Mem}
    (es : Edges) (a : Mem × Nat) (step : Mem × Nat → Nat × Nat → Mem × Nat)
    (h : Reserved lay ks prior a.1 es)
    (f : ∀ edge ∈ es, ∀ tail t, Reserved lay ks prior t.1 (edge :: tail) →
      Reserved lay ks prior (step t edge).1 tail ∧ Conserved lay ks t.1 (step t edge).1) :
    Conserved lay ks a.1 (es.foldl step a).1 := by
  induction es generalizing a with
  | nil => exact ⟨h.safe,rfl⟩
  | cons edge es ih =>
    obtain ⟨next,closed⟩ := f edge List.mem_cons_self es a h
    exact closed.trans (ih _ next fun x mem => f x (List.mem_cons_of_mem _ mem))

/-- Reject unrelated loops before constructing a column witness. -/
def kernel (p : TypedDeclProg) (lay : SoaLayout) (name : String) (n : Nat) :
    List TypedDynStmt → Bool
  | [.forEdge _ _ _ u v edge base _ body] =>
    match topologyOfDom p.env edge with
    | none => false
    | some topo =>
      (forward body).any (active p name u v) && u != v && topo.space.wf && n == topo.space.card &&
        (lay.pools.find? (·.poolName == base)).isNone &&
        series p lay (column name n) name u v n true (forward body) && degree topo
  | _ => false

theorem kernel_sound {name : String} {n : Nat} (ctx : EvalCtx) (f : Nat) (depth : 9 ≤ f)
    (ops : List TypedDynStmt) (start : Mem) (pc : Nat) (types : ctx.types = typesOf ctx.prog)
    (steps : stepsReadOnly ctx.prog = true)
    (valid : Valid ctx.lay (column name n))
    (safe : Safe ctx.lay (column name n) ctx.mPrev)
    (eq : Agrees (view ctx.lay (column name n)) ctx.mPrev start)
    (ok : kernel ctx.prog ctx.lay name n ops = true) :
    Conserved ctx.lay (column name n) start (runBody (f+1) ctx start pc ops) := by
  unfold kernel at ok
  split at ok <;> try contradiction
  rename_i sp ck sc u v edge base radius body
  split at ok <;> try contradiction
  rename_i topo found
  simp only [Bool.and_eq_true,bne_iff_ne,beq_iff_eq,Option.isNone_iff_eq_none] at ok
  obtain ⟨⟨⟨⟨⟨⟨_,distinct⟩,wf⟩,rfl⟩,dense⟩,good⟩,limit⟩ := ok
  let c := atPC ctx pc
  have route : topologyOfDom c.prog.env edge = some topo := found
  have active : c.lay.pools.find? (·.poolName == base) = none := dense
  change Conserved ctx.lay _ start
    (evalTypedStmt (f+1) c start (.forEdge sp ck sc u v edge base radius body)).2
  rw [evalTypedStmt]
  simp only [route,active,ite_true]
  let es := edgeList topo.space topo.radius topo.boundary
  apply all_edges es (start,0) _ ((due_start topo limit safe).frame eq)
  rintro ⟨i,j⟩ mem tail ⟨m,idx⟩ reserved
  have bounds := edgeList_in_bounds _ _ _ wf i j mem
  let sub := { (c.pushLocal u (.intV i)).pushLocal v (.intV j)
    with loopFlatIdx := c.loopFlatIdx * (max 1 es.length) + idx }
  have here : AtEdge sub (column name topo.space.card) name u v i j topo.space.card := by
    refine ⟨⟨valid,safe,column_mem.mpr bounds.1,column_mem.mpr bounds.2,
      ?_,?_,edge_ne topo i j mem⟩,steps,types,bounds⟩
    · simp [sub,EvalCtx.findLocal,EvalCtx.pushLocal,Ne.symm distinct]
    · simp [sub,EvalCtx.findLocal,EvalCtx.pushLocal]
  have out := series_sound (es := tail) here (forward body) true 0 (f-9) reserved good
  rw [show f-9+9 = f by omega] at out
  have fw := forward_exact body sub m (f-2) 0
  rw [show f-2+2 = f by omega] at fw
  rw [← fw] at out
  exact out

end WrelaVerify.Conduction
