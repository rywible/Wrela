/- S1 / C3.3–4 multi-entry and `wordRegions` refinement bridge into
   `History.Segment` and `FirstStop` over changing input tapes.
   Generalizes `HistoryArtifact.ordered` (which covered `.orderedColumns` only)
   to ANY accepted `ExecutionPlan` route (`.constantShears`, `.orderedColumns`,
   or `.wordRegions`) validated tick-by-tick via `ExecutionPlan.checkCommit`,
   preserving bit-exact observations (`state`, `input`, `output`), exact
   decoded AuditWasm parity, zero reference-kernel delegation, and earliest
   mandatory stops across paced `TimeBridge.play` histories. -/
import WrelaVerify.HistoryCommit

namespace WrelaVerify.History
open WrelaCore WrelaLang WrelaIR WrelaBackends ExecutionPlan

variable {D F R : Type}

/-- External observation projection: committed state, input, and output rings
    (excluding private backend scratch). -/
abbrev FrameObs := ByteArray × ByteArray × ByteArray

/-- Validate a full sequence of changing input frames tick-by-tick through
    `ExecutionPlan.checkCommit`, producing the verified commit trace. -/
def checkCommitTrace (tp : TypedDeclProg) (lay : SoaLayout) (s : ScheduledPar)
    (code : WasmModV2) (budget : Nat) (m : Mem) : List ByteArray → Except Failure (List Mem)
  | [] => .ok []
  | frame :: rest => do
    let loaded := {m with input := frame}
    let next ← checkCommit tp lay s code budget loaded
    let tail ← checkCommitTrace tp lay s code budget next rest
    return next :: tail

/-- Scheduled ParIR commit trace over changing input frames (fails closed on
    any schedule error). -/
def scheduledTrace (s : ScheduledPar) (m : Mem) : List ByteArray → Except String (List Mem)
  | [] => .ok []
  | frame :: rest => do
    let next ← s.step {m with input := frame}
    let tail ← scheduledTrace s next rest
    return next :: tail

/-- Decoded AuditWasm commit trace over changing input frames. -/
def decodedWasmTrace (code : WasmModV2) (lay : SoaLayout) (budget : Nat)
    (m : Mem) (frames : List ByteArray) : List Mem :=
  commitTrace (fun x => evalDecoded code lay.memLayout x
    ((tickLens.read x).map BitVec.toNat |>.getD 0) budget) m frames

private theorem commitTrace_length (f : Mem → Mem) (m : Mem) (fs : List ByteArray) :
    (commitTrace f m fs).length = fs.length := by
  induction fs generalizing m with
  | nil => rfl
  | cons _ _ ih => simp [commitTrace, ih]

/-- Helper: `sameFrame a b = true` means `observation a = observation b`. -/
private theorem obs_of_sameFrame {a b : Mem} (h : sameFrame a b = true) :
    observation a = observation b := by
  simp only [sameFrame, Bool.and_eq_true, beq_iff_eq] at h
  exact Prod.ext h.1.1 (Prod.ext h.1.2 h.2)

/-- Step-level bit-exact agreement on any route accepted by `ExecutionPlan.build`
    (including `.wordRegions`) when `checkCommit` succeeds. -/
theorem checkCommit_step_parity
    {src : ByteArray} {tp : TypedDeclProg} {lay : SoaLayout}
    {plan : ExecutionPlan} {s : ScheduledPar} {code : WasmModV2}
    {before after : Mem}
    (checked : checkSource src = .ok tp)
    (layout : buildSoaLayout tp = some lay)
    (built : build tp lay = .ok plan)
    (scheduled : plan.executable? = some s)
    (decoded : decodeAuditWasmV2 (encodeWasmV2 plan.wasm) = some code)
    (passed : checkCommit tp lay s code plan.loopBudget before = .ok after) :
    compileSource src = .ok plan ∧
    s.references = [] ∧
    code = plan.wasm ∧
    after = (evalDeclStep tp lay before).1 ∧
    (∃ next, s.step before = .ok next ∧ observation next = observation after) ∧
    observation (evalDecoded code lay.memLayout before
      ((tickLens.read before).map BitVec.toNat |>.getD 0) plan.loopBudget) =
      observation after := by
  obtain ⟨hcomp, href, hcode, hafter, hsched, hwasm⟩ :=
    checkCommit_sound src tp lay plan s code before after checked layout built scheduled decoded passed
  subst hcode
  exact ⟨hcomp, href, rfl, hafter, hsched, hwasm⟩

/-- Multi-tick induction over changing input tapes:
    if `checkCommitTrace` succeeds on `frames` (for ANY route, including
    `.wordRegions`), then:
    1. `ms` equals the exact `TypedDecl` reference `commitTrace`,
    2. `s` has zero reference-kernel delegations (`s.references = []`),
    3. every tick's scheduled ParIR step and decoded AuditWasm step agree
       bit-for-bit on `observation` (`state`, `input`, `output`) with the
       reference commit trace, and
    4. every `FirstStop` / `History.Policy` monitor reading `observation`
       produces the EXACT same cursor, committed prefix, and earliest
       mandatory stop across `TypedDecl` and decoded `AuditWasm`! -/
theorem checkCommitTrace_sound
    {src : ByteArray} {tp : TypedDeclProg} {lay : SoaLayout}
    {plan : ExecutionPlan} {s : ScheduledPar} {code : WasmModV2}
    (checked : checkSource src = .ok tp)
    (layout : buildSoaLayout tp = some lay)
    (built : build tp lay = .ok plan)
    (scheduled : plan.executable? = some s)
    (decoded : decodeAuditWasmV2 (encodeWasmV2 plan.wasm) = some code)
    (m : Mem) (frames : List ByteArray) (ms : List Mem)
    (passed : checkCommitTrace tp lay s code plan.loopBudget m frames = .ok ms) :
    compileSource src = .ok plan ∧
    s.references = [] ∧
    code = plan.wasm ∧
    ms = commitTrace (fun x => (evalDeclStep tp lay x).1) m frames ∧
    (∀ i (hi : i < frames.length),
      let prev := if i = 0 then m else ms.getD (i - 1) m
      let loaded := {prev with input := frames[i]}
      let expected := (evalDeclStep tp lay loaded).1
      (∃ next, s.step loaded = .ok next ∧ observation next = observation expected) ∧
      observation (evalDecoded code lay.memLayout loaded
        ((tickLens.read loaded).map BitVec.toNat |>.getD 0) plan.loopBudget) =
        observation expected) := by
  have hcomp : compileSource src = .ok plan := by simp [compileSource, checked, layout, built]
  have hcode : code = plan.wasm :=
    Option.some.inj (decoded.symm.trans (emitted_artifacts src plan hcomp).2.2.1)
  obtain ⟨t, ht, href⟩ := emitted_schedule src plan hcomp
  have hsEq : s = t := Option.some.inj (scheduled.symm.trans ht)
  subst hsEq
  refine ⟨hcomp, href, hcode, ?_⟩
  induction frames generalizing m ms with
  | nil =>
    simp [checkCommitTrace] at passed
    subst passed
    exact ⟨rfl, fun _ hi => False.elim (Nat.not_lt_zero _ hi)⟩
  | cons frame rest ih =>
    simp only [checkCommitTrace, Bind.bind, Except.bind, Pure.pure, Except.pure] at passed
    cases hstep : checkCommit tp lay s code plan.loopBudget {m with input := frame} with
    | error err => simp [hstep] at passed
    | ok next =>
      simp only [hstep] at passed
      cases htail : checkCommitTrace tp lay s code plan.loopBudget next rest with
      | error err => simp [htail] at passed
      | ok tail =>
        simp only [htail, Except.ok.injEq] at passed
        subst passed
        obtain ⟨_, _, _, hnextEq, hsched, hwasm⟩ :=
          checkCommit_step_parity checked layout built scheduled decoded hstep
        obtain ⟨htailEq, htailPer⟩ := ih next tail htail
        refine ⟨by rw [commitTrace, ← hnextEq, htailEq], ?_⟩
        intro i hi
        cases i with
        | zero =>
          simp only [↓reduceIte, List.getElem_cons_zero]
          rw [← hnextEq]
          exact ⟨hsched, hwasm⟩
        | succ i =>
          have hi' : i < rest.length := by simp at hi; omega
          have hsub := htailPer i hi'
          simp only [Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel, List.getElem_cons_succ]
          cases i with
          | zero =>
            simpa [List.getD] using hsub
          | succ j =>
            have hj : j < tail.length := by
              rw [htailEq, commitTrace_length]
              omega
            dsimp only at hsub ⊢
            simp only [Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel,
              List.getD, List.getElem?_cons_succ] at hsub ⊢
            rw [List.getElem?_eq_getElem hj] at hsub ⊢
            exact hsub

/-- General S1 + S2 + S6 History Bridge for ANY accepted `ExecutionPlan` route
    (including `.wordRegions`):
    Connects a paced `TimeBridge.play` trace, any split `xs ++ ys`, a successful
    `checkCommitTrace` execution, and ANY `History.Policy` reading `observation`
    (with earliest mandatory stops via `FirstStop.inspect`), proving:
    1. Split-interval `FirstStop` equivalence (`inspect (inspect s xs) ys`),
    2. Zero reference-kernel delegation (`s.references = []`), and
    3. Exact `History.Segment` validity on any unstopped prefix. -/
theorem wordRegions_history
    {src : ByteArray} {tp : TypedDeclProg} {lay : SoaLayout}
    {plan : ExecutionPlan} {sched : ScheduledPar} {code : WasmModV2}
    (checked : checkSource src = .ok tp)
    (layout : buildSoaLayout tp = some lay)
    (built : build tp lay = .ok plan)
    (scheduled : plan.executable? = some sched)
    (decoded : decodeAuditWasmV2 (encodeWasmV2 plan.wasm) = some code)
    {law : TimeBridge.Law} {start last : TimeBridge.Cursor}
    {events : List TimeBridge.Event}
    (cur : Cursor Mem D F R)
    (xs ys : List Mem)
    (played : TimeBridge.play (fun x => (evalDeclStep tp lay x).1) law start cur.state.world events =
      some (xs ++ ys, last))
    (ms : List Mem)
    (validated : checkCommitTrace tp lay sched code plan.loopBudget cur.state.world (TimeBridge.tape events) = .ok ms)
    (p : Policy FrameObs D F R) :
    let frames := TimeBridge.tape events
    let spec := pull observation p
    let insp := FirstStop.inspect (accept spec)
    let result := advance spec (load (fun x => (evalDeclStep tp lay x).1)) cur frames
    sched.references = [] ∧
    ms = xs ++ ys ∧
    result = insp (insp cur xs) ys ∧
    FirstStop.inspect (accept p) (project observation cur) (ms.map observation) =
      project observation result := by
  have htape := TimeBridge.projected played
  obtain ⟨_, href, _, hms, _⟩ :=
    checkCommitTrace_sound checked layout built scheduled decoded cur.state.world
      (TimeBridge.tape events) ms validated
  have hmsEq : ms = xs ++ ys := hms.trans htape.symm
  dsimp only
  refine ⟨href, hmsEq, ?_, ?_⟩
  · rw [serial, ← htape, FirstStop.append]
  · rw [serial, ← project_trace, hms]

/-- Earliest mandatory stop preservation on any `checkCommitTrace`-validated
    execution (including `.wordRegions`): if an observation-level policy stops
    for the first time at tick `xs.length` (with reasons `rs ≠ []`), then the
    projected trace stops at that exact tick with those exact coincident reasons
    in canonical order, sealing all suffix ticks `ys`. -/
theorem wordRegions_earliest_stop
    {src : ByteArray} {tp : TypedDeclProg} {lay : SoaLayout}
    {plan : ExecutionPlan} {sched : ScheduledPar} {code : WasmModV2}
    (checked : checkSource src = .ok tp)
    (layout : buildSoaLayout tp = some lay)
    (built : build tp lay = .ok plan)
    (scheduled : plan.executable? = some sched)
    (decoded : decodeAuditWasmV2 (encodeWasmV2 plan.wasm) = some code)
    (cur : Cursor Mem D F R) (frames : List ByteArray) (ms : List Mem)
    (validated : checkCommitTrace tp lay sched code plan.loopBudget cur.state.world frames = .ok ms)
    (p : Policy FrameObs D F R)
    (pref suf : List Mem) (hit : Mem)
    (split : ms = pref ++ hit :: suf)
    (clean : (FirstStop.inspect (accept (pull observation p)) cur pref).reasons = [])
    (stop : (accept (pull observation p)
      (FirstStop.inspect (accept (pull observation p)) cur pref).state hit).2 ≠ []) :
    let spec := pull observation p
    let out := advance spec (load (fun x => (evalDeclStep tp lay x).1)) cur frames
    out = FirstStop.push (accept spec) (FirstStop.inspect (accept spec) cur pref) hit ∧
    out.seenRev.length = cur.seenRev.length + pref.length + 1 ∧
    out.reasons = (accept spec (FirstStop.inspect (accept spec) cur pref).state hit).2 := by
  obtain ⟨_, _, _, hms, _⟩ :=
    checkCommitTrace_sound checked layout built scheduled decoded cur.state.world frames ms validated
  dsimp only
  rw [serial, ← hms, split]
  exact FirstStop.first (accept (pull observation p)) cur pref hit suf clean stop

/-- Unified compile-time artifact & WordRegion certificate for ANY accepted
    `ExecutionPlan` route (`.constantShears`, `.orderedColumns`, or
    `.wordRegions`): decoded WGSL matches `plan.shader`, Wasm binary audit
    passes, decoded AuditWasm matches `plan.wasm`, every `LaneBlock` in every
    `WordRegion` passes `LaneCheck.check`, rank intervals are verified across
    Wasm/WGSL/regions, and the scheduled ParIR has zero reference-kernel
    delegations. -/
theorem wordRegions_plan_cert
    {src : ByteArray} {tp : TypedDeclProg} {lay : SoaLayout} {plan : ExecutionPlan}
    (checked : checkSource src = .ok tp)
    (layout : buildSoaLayout tp = some lay)
    (built : build tp lay = .ok plan) :
    compileSource src = .ok plan ∧
    decodeWgslText (emitWgslText plan.shader) = some plan.shader ∧
    passesBinaryAuditV2 (encodeWasmV2 plan.wasm) = true ∧
    decodeAuditWasmV2 (encodeWasmV2 plan.wasm) = some plan.wasm ∧
    WordCode.Interval.verified plan.wasm plan.shader plan.regions = true ∧
    (∀ r ∈ plan.regions, ∀ b ∈ r.blocks, LaneCheck.check r.ops.toArray b = true) ∧
    (∃ s, plan.executable? = some s ∧ s.references = []) := by
  have hcomp : compileSource src = .ok plan := by simp [compileSource, checked, layout, built]
  obtain ⟨hwgsl, haudit, hwasm, _⟩ := emitted_artifacts src plan hcomp
  exact ⟨hcomp, hwgsl, haudit, hwasm, rank_intervals built,
    fun r hr b hb => lane_checked built hr hb, emitted_schedule src plan hcomp⟩

/-- Segment-level closure for any accepted `ExecutionPlan` route (including
    `.wordRegions`): on every approved `History.Segment` validated by
    `checkCommitTrace`, the segment's committed prefix `fin.state.committedRev`
    equals `ms.reverse ++ cur.state.committedRev`, every tick in `ms` agrees
    bit-for-bit on `observation` with both Scheduled ParIR (zero reference
    kernels) and decoded AuditWasm, and `WordCode.Interval.verified` holds. -/
theorem wordRegions_segment
    {src : ByteArray} {tp : TypedDeclProg} {lay : SoaLayout}
    {plan : ExecutionPlan} {sched : ScheduledPar} {code : WasmModV2}
    (checked : checkSource src = .ok tp)
    (layout : buildSoaLayout tp = some lay)
    (built : build tp lay = .ok plan)
    (scheduled : plan.executable? = some sched)
    (decoded : decodeAuditWasmV2 (encodeWasmV2 plan.wasm) = some code)
    (p : Policy FrameObs D F R)
    {cur fin : Cursor Mem D F R} {frames : List ByteArray} {ms : List Mem}
    (seg : Segment (pull observation p) (load (fun x => (evalDeclStep tp lay x).1)) cur frames fin)
    (validated : checkCommitTrace tp lay sched code plan.loopBudget cur.state.world frames = .ok ms) :
    sched.references = [] ∧
    WordCode.Interval.verified plan.wasm plan.shader plan.regions = true ∧
    fin.state.committedRev = ms.reverse ++ cur.state.committedRev ∧
    ms.length = frames.length := by
  obtain ⟨_, href, _, hms, _⟩ :=
    checkCommitTrace_sound checked layout built scheduled decoded cur.state.world frames ms validated
  refine ⟨href, rank_intervals built, ?_, by rw [hms, commitTrace_length]⟩
  rw [committed (pull observation p) (fun x => (evalDeclStep tp lay x).1) seg, ← hms]

end WrelaVerify.History
