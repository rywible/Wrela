/- S4, producer noninterference and end-to-end causal closure.
   Certifies that producer dynamics before `policySlot` determine an
   owner's delivered sensor packets solely from a declared permitted
   dependency region `dep`, and composes with `History.policy` and
   `History.private_commits` via `History.Sufficient.trans`. -/
import WrelaVerify.HistoryCommit

namespace WrelaVerify.History
open WrelaCore WrelaLang FieldEffects Projection

/-- A producer loop over a dense domain where `owner`'s iteration reads
    and writes only inside `v`, and every peer iteration `j ≠ owner`
    writes only inside a view `otherView j` strictly disjoint from `v`.
    Works for both `.world` and `.agent` scopes. -/
def checkProducerLoop (v : View) (otherView : Nat → View) (p : TypedDeclProg)
    (lay : SoaLayout) (owner : Nat) : TypedDynStmt → Bool
  | .forEach _ _ _ x dom body =>
    !body.isEmpty &&
    (lay.pools.find? (·.poolName == dom)).isNone &&
    decide (owner < extent p lay dom) &&
    (List.range (extent p lay dom)).all fun j =>
      if j == owner then
        body.all (checkOp v p lay (some (x, j)))
      else
        apartViews (otherView j) v &&
        body.all (laneOp (otherView j) p lay (some (x, j)))
  | _ => false

theorem producerLoop_sound (v : View) (otherView : Nat → View) (owner : Nat)
    (ctx : EvalCtx) (prior a b : Mem) (s : TypedDynStmt)
    (live : ctx.inPrev = false)
    (ok : checkProducerLoop v otherView ctx.prog ctx.lay owner s = true)
    (h : Agrees v a b) :
    Agrees v (evalTypedStmt 1024 ctx a s).2
      (evalTypedStmt 1024 {ctx with mPrev := prior} b s).2 := by
  cases s with
  | forEach _ _ scope x dom body =>
    simp only [checkProducerLoop, Bool.and_eq_true, decide_eq_true_eq] at ok
    obtain ⟨⟨⟨_, pool⟩, _⟩, lanes⟩ := ok
    have noPool := Option.isNone_iff_eq_none.mp pool
    let step := fun (c : EvalCtx) (mm : Mem) (i : Nat) =>
      runBody 1023 {c.pushLocal x (.intV i) with loopFlatIdx :=
        c.loopFlatIdx * (Nat.max 1 ((domainCardOf c.prog.env dom).getD 1)) + i} mm 0 body
    change Agrees v ((iterationList ctx.prog ctx.lay a dom).foldl (step ctx) a)
      ((iterationList ctx.prog ctx.lay b dom).foldl (step {ctx with mPrev := prior}) b)
    have eq : iterationList ctx.prog ctx.lay a dom = iterationList ctx.prog ctx.lay b dom := by
      simp only [iterationList, noPool]
    rw [eq]
    apply fold_agrees v _ _ _ _ _ h
    intro j hj c d same
    have hlane := List.all_eq_true.mp lanes j (List.mem_range.mpr (iteration_lt _ _ _ _ _ hj))
    let here := {ctx.pushLocal x (.intV j) with loopFlatIdx :=
      ctx.loopFlatIdx * (Nat.max 1 ((domainCardOf ctx.prog.env dom).getD 1)) + j}
    have bound : BoundAt here (some (x, j)) := by
      simp [here, BoundAt, EvalCtx.pushLocal, EvalCtx.findLocal]
    by_cases equal : j = owner
    · subst equal
      simp only [beq_self_eq_true, ↓reduceIte] at hlane
      exact body_agrees v 1023 here prior c d (some (x, j)) body 0 (by decide) same live bound hlane
    · have neq : (j == owner) = false := beq_false_of_ne equal
      simp only [neq, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true] at hlane
      obtain ⟨disj, localOps⟩ := hlane
      have left := body_apart v (otherView j) disj 1023 here c (some (x, j))
        body 0 (by decide) live bound localOps
      have right := body_apart v (otherView j) disj 1023 {here with mPrev := prior} d (some (x, j))
        body 0 (by decide) live bound localOps
      exact left.trans (same.trans right.symm)
  | _ => cases ok

/-- A single dynamics pass preserves `Agrees v` if it either:
    1. Does not write any byte in `v` (frame pass, regardless of clock firing),
    2. Is an always-firing owner-isolated producer loop over `v`, or
    3. Is an always-firing closed-view loop over `v`. -/
def checkProducerPass (v : View) (otherView : Nat → View) (p : TypedDeclProg)
    (lay : SoaLayout) (owner : Nat) (d : TypedDynamicsDecl) : Bool :=
  (decide (v ≠ []) && checkTail v p lay [d]) ||
  (alwaysFires p (.clk d.clk) &&
    match d.body with
    | [s] => checkProducerLoop v otherView p lay owner s || checkLoop v p lay s
    | body => body.all (checkLoop v p lay))

private theorem root_mPrev (p : TypedDeclProg) (lay : SoaLayout) (a b : Mem) (path : String) :
    {root p lay a path with mPrev := b} = root p lay b path := rfl

private theorem childHold_mPrev (c : EvalCtx) (s : String) (m : Mem) :
    {c.childHold s with mPrev := m} = ({c with mPrev := m}).childHold s := rfl

theorem producerPass_sound (v : View) (otherView : Nat → View) (p : TypedDeclProg)
    (lay : SoaLayout) (owner : Nat) (d : TypedDynamicsDecl) (t1 t2 i : Nat) (a b : Mem)
    (ok : checkProducerPass v otherView p lay owner d = true) (h : Agrees v a b) :
    Agrees v (runDynamics p lay t1 [d] a i) (runDynamics p lay t2 [d] b i) := by
  unfold checkProducerPass at ok
  rcases Bool.or_eq_true_iff.mp ok with frame | active
  · obtain ⟨ne, tail⟩ := Bool.and_eq_true_iff.mp frame
    have ha := others_agree v p lay [d] t1 i a (of_decide_eq_true ne) tail
    have hb := others_agree v p lay [d] t2 i b (of_decide_eq_true ne) tail
    exact ha.trans (h.trans hb.symm)
  · obtain ⟨clk, bodyOk⟩ := Bool.and_eq_true_iff.mp active
    rw [dynamics_cons, dynamics_cons, fires clk, fires clk]
    simp only [↓reduceIte, runDynamics, List.foldl_nil]
    split at bodyOk
    · rename_i s hb
      rcases Bool.or_eq_true_iff.mp bodyOk with prod | closed
      · have each := producerLoop_sound v otherView owner
          ((root p lay a ("dyn:" ++ d.name ++ "#" ++ toString i)).childHold ("s" ++ toString 0))
          b a b s rfl prod h
        rw [childHold_mPrev, root_mPrev] at each
        simp only [executeAt, hb, single_body]
        exact each
      · have each := loops_agree v 1024 (by decide)
          (root p lay a ("dyn:" ++ d.name ++ "#" ++ toString i)) b a b [s] 0 h rfl
          (by simpa [root] using closed)
        rw [root_mPrev] at each
        simp only [executeAt, hb]
        exact each
    · rename_i body _
      have each := loops_agree v 1024 (by decide)
        (root p lay a ("dyn:" ++ d.name ++ "#" ++ toString i)) b a b d.body 0 h rfl
        bodyOk
      rw [root_mPrev] at each
      exact each

def checkProducerSeq (v : View) (otherView : Nat → View) (p : TypedDeclProg)
    (lay : SoaLayout) (owner : Nat) (ds : List TypedDynamicsDecl) : Bool :=
  ds.all (checkProducerPass v otherView p lay owner)

theorem producerSeq_sound (v : View) (otherView : Nat → View) (p : TypedDeclProg)
    (lay : SoaLayout) (owner : Nat) (ds : List TypedDynamicsDecl) (t1 t2 i : Nat) (a b : Mem)
    (ok : checkProducerSeq v otherView p lay owner ds = true) (h : Agrees v a b) :
    Agrees v (runDynamics p lay t1 ds a i) (runDynamics p lay t2 ds b i) := by
  induction ds generalizing a b i with
  | nil => exact h
  | cons d ds ih =>
    simp only [checkProducerSeq, List.all_cons, Bool.and_eq_true] at ok
    have step : Agrees v (runDynamics p lay t1 [d] a i) (runDynamics p lay t2 [d] b i) :=
      producerPass_sound v otherView p lay owner d t1 t2 i a b ok.1 h
    have split (t : Nat) (m : Mem) :
        runDynamics p lay t (d :: ds) m i =
        runDynamics p lay t ds (runDynamics p lay t [d] m i) (i + 1) := by
      have h1 : runDynamics p lay t [d] m i =
          if clockFiresAt p.env (typesOf p) lay m t (.clk d.clk)
          then executeAt p lay d m i else m := by
        rw [dynamics_cons]
        rfl
      rw [dynamics_cons, h1]
    rw [split t1 a, split t2 b]
    exact ih (i + 1) _ _ ok.2 step

/-- Split `xs.take n` at an earlier slot `k ≤ n`. -/
theorem take_split {α : Type} (xs : List α) {k n : Nat} (hle : k ≤ n) :
    xs.take n = xs.take k ++ (xs.drop k).take (n - k) := by
  induction xs generalizing k n with
  | nil => simp
  | cons x xs ih =>
    cases k with
    | zero => simp
    | succ k =>
      cases n with
      | zero => omega
      | succ n =>
        simp only [List.take_succ_cons, List.drop_succ_cons, List.cons_append, Nat.succ_sub_succ]
        exact congrArg (x :: ·) (ih (k := k) (n := n) (by omega))

/-- The producer passes between slot `k` and `policySlot p`. -/
def producerSlice (p : TypedDeclProg) (k : Nat) : List TypedDynamicsDecl :=
  (p.dynamics.drop k).take (policySlot p - k)

/-- Combined certificate that `k ≤ policySlot p`, `packets p lay owner` is
    contained in `cone`, and every pass between `k` and `policySlot p`
    preserves `Agrees cone`. -/
def producerCert (p : TypedDeclProg) (lay : SoaLayout) (k owner : Nat)
    (cone : View) (otherView : Nat → View) : Bool :=
  decide (k ≤ policySlot p) &&
  (packets p lay owner).all (fun sp => decide (sp ∈ cone)) &&
  checkProducerSeq cone otherView p lay owner (producerSlice p k)

theorem agreesSub {v w : View} {a b : Mem} (h : Agrees w a b)
    (sub : ∀ sp ∈ v, sp ∈ w) : Agrees v a b :=
  ⟨h.size, fun sp mem => h.get sp (sub sp mem)⟩

/-- Core S4 producer noninterference theorem (first implication):
    Any two worlds whose bytes agree on the declared dependency cone `cone`
    at producer entry `k` produce bit-identical delivered sensor packets
    at `policySlot p`, regardless of arbitrary hidden world state, other
    agents' private minds, or differing clocks. -/
theorem producer_packets_agree {p : TypedDeclProg} {lay : SoaLayout} {k owner : Nat}
    {cone : View} {otherView : Nat → View}
    (cert : producerCert p lay k owner cone otherView = true)
    (a b : Mem) (sameCone : Agrees cone (atEntry p lay k a) (atEntry p lay k b)) :
    Agrees (packets p lay owner)
      (atEntry p lay (policySlot p) a) (atEntry p lay (policySlot p) b) := by
  simp only [producerCert, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at cert
  obtain ⟨⟨hle, sub⟩, seqOk⟩ := cert
  have entryEq (m : Mem) :
      atEntry p lay (policySlot p) m =
      runDynamics p lay (tickOf m) (producerSlice p k) (atEntry p lay k m)
        (p.dynamics.take k).length := by
    unfold atEntry producerSlice
    rw [take_split p.dynamics hle, dynamics_append, Nat.zero_add]
  rw [entryEq a, entryEq b]
  exact agreesSub (producerSeq_sound cone otherView p lay owner (producerSlice p k)
    (tickOf a) (tickOf b) (p.dynamics.take k).length _ _ seqOk sameCone) sub

/-- Sequence of entering dependency-cone snapshots along a changing input tape. -/
def coneDeliveries (p : TypedDeclProg) (lay : SoaLayout) (k : Nat) (cone : View)
    (m : Mem) : List ByteArray → List Sample
  | [] => []
  | x :: xs =>
    let loaded := {m with input := x}
    let atK := atEntry p lay k loaded
    ((byteList x).length, snapshot cone atK) ::
      coneDeliveries p lay k cone (evalDeclStep p lay loaded).1 xs

/-- Permitted view for an owner defined in terms of its initial owned bytes
    and the physical dependency-cone sequence at producer entry `k`
    (no assumption of equal delivered packets!). -/
def conePermitted (p : TypedDeclProg) (lay : SoaLayout) (k owner : Nat) (cone : View)
    (r : Mem × List ByteArray) :=
  (snapshot (owned p lay owner) r.1, coneDeliveries p lay k cone r.1 r.2)

/-- First implication of S4 lifted to multi-tick changing tapes:
    `conePermitted` is causally sufficient for `permitted` (packet deliveries). -/
theorem producer_sufficient (p : TypedDeclProg) (lay : SoaLayout) (k owner : Nat)
    (cone : View) (otherView : Nat → View)
    (cert : producerCert p lay k owner cone otherView = true) :
    Sufficient (conePermitted p lay k owner cone) (permitted p lay owner) := by
  rintro ⟨a, xs⟩ ⟨b, ys⟩ eq
  simp only [conePermitted, permitted, Prod.mk.injEq] at eq ⊢
  obtain ⟨initEq, traceEq⟩ := eq
  refine ⟨initEq, ?_⟩
  clear initEq
  induction xs generalizing a b ys with
  | nil =>
    cases ys with
    | nil => rfl
    | cons => simp [coneDeliveries] at traceEq
  | cons x xs ih =>
    cases ys with
    | nil => simp [coneDeliveries] at traceEq
    | cons y ys =>
      simp only [coneDeliveries, deliveries, List.cons.injEq, Prod.mk.injEq,
        Twin.finish_entry] at traceEq ⊢
      obtain ⟨⟨lenEq, coneEq⟩, restEq⟩ := traceEq
      have coneAgrees : Agrees cone (atEntry p lay k {a with input := x})
          (atEntry p lay k {b with input := y}) :=
        (snapshot_eq cone _ _).mp coneEq
      have pktEq := (snapshot_eq (packets p lay owner) _ _).mpr
        (producer_packets_agree cert _ _ coneAgrees)
      exact ⟨⟨lenEq, pktEq⟩, ih _ _ _ restEq⟩

/-- End-to-end S4 Noninterference via `History.Sufficient.trans`:
    Composes producer noninterference (`conePermitted -> permitted`) with
    blanket policy noninterference (`permitted -> ownedTrace`).
    Eliminates the open packet-delivery equality assumption on `TypedDeclProg`. -/
theorem end_to_end_noninterference (p : TypedDeclProg) (lay : SoaLayout) (k owner : Nat)
    (cone : View) (otherView : Nat → View)
    (prodOk : producerCert p lay k owner cone otherView = true)
    (polOk : privateKernel p lay (policySlot p) owner = true)
    (state : ∀ sp ∈ owned p lay owner, sp.seg = .state) :
    Sufficient (conePermitted p lay k owner cone) (ownedTrace p lay owner) :=
  (producer_sufficient p lay k owner cone otherView prodOk).trans
    (policy p lay owner polOk state)

/-- End-to-end S4 Noninterference lifted to S6 `History.Segment` commits:
    Any two admitted `History.Segment` runs whose initial owned bytes and
    entering dependency-cone traces agree produce bit-identical committed
    private histories, including on a triggering final tick. -/
theorem end_to_end_commits {D F R : Type} (p : TypedDeclProg) (lay : SoaLayout)
    (k owner : Nat) (cone : View) (otherView : Nat → View)
    (prodOk : producerCert p lay k owner cone otherView = true)
    (polOk : privateKernel p lay (policySlot p) owner = true)
    (state : ∀ sp ∈ owned p lay owner, sp.seg = .state)
    (guard : Policy Mem D F R) {a b c d : Cursor Mem D F R} {xs ys : List ByteArray}
    (left : Segment guard (load (fun x => (evalDeclStep p lay x).1)) a xs c)
    (right : Segment guard (load (fun x => (evalDeclStep p lay x).1)) b ys d)
    (sameCone : conePermitted p lay k owner cone (a.state.world, xs) =
                conePermitted p lay k owner cone (b.state.world, ys)) :
    let read := snapshot (owned p lay owner)
    (c.state.committedRev.take xs.length).map read =
      (d.state.committedRev.take ys.length).map read :=
  private_commits p lay owner polOk state guard left right
    (producer_sufficient p lay k owner cone otherView prodOk _ _ sameCone)

/-- Helper to construct a lane-local view from a list of field names for
    a given agent index `j`. -/
def ownerFields (lay : SoaLayout) (names : List String) (j : Nat) : View :=
  names.filterMap fun name => (lay.findCol ("field." ++ name)).map (·.elemSpan j)

end WrelaVerify.History
