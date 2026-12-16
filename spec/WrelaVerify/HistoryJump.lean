/- S6 accelerator / archive / cache / halo-sliced jump refinement:
   1. Unified `Jump` specification and `CertGoal` refining `History.Segment` + `FirstStop`.
   2. Speculative chain checker (`SpeculativeLink`, `checkSpeculative`, `CertChecker` instance)
      rejecting post-stop overruns and forged midpoints.
   3. World receipt checker & contiguous concatenation (`WorldReceipt.concat?`,
      `receipt_concat_sound`, `receipt_chain_sound`) using 64-bit digest as a
      rejection filter only, backed by exact canonical cursor comparison.
   4. Memoized / cached jump checker (`MemoJump`, `memoJump_sound`) plus
      negative control proving constant-endpoint caches cannot preserve traces.
   5. Halo-sliced spatial jump refinement (`LineHalo.published` -> `History.Segment` + `FirstStop`).
   6. First-stop cross-seam run summary (`RunSummary`) with 600 + 401 trigger and reset witness.
   7. Concrete digest-collision rejection witness on `WrelaCore.Mem` + `WrelaCore.stateHash`
      (forged equal 64-bit FNV-1a digest with changed hidden bytes), plus positive
      contiguous concatenation witness on world receipts.

   ZERO forbidden TCB tokens. -/
import WrelaCore.MemRegion
import WrelaCore.Cert
import WrelaVerify.HistoryRun
import WrelaVerify.HistoryArtifact
import WrelaVerify.LineHalo

namespace WrelaVerify.HistoryJump
open WrelaCore WrelaVerify.History WrelaVerify.FirstStop

/-! ## 1. Unified S6 `Jump` Goal & Composition Algebra -/

structure Jump (W D F R I : Type) where
  policy : Policy W D F R
  transition : W → I → W
  start : History.Cursor W D F R
  inputSlice : List I
  duration : Nat
  finish : History.Cursor W D F R

namespace Jump

variable {W D F R I : Type}

def toRequest (j : Jump W D F R I) : Request W D F R I :=
  ⟨j.policy, j.transition, j.start, j.inputSlice, j.finish⟩

/-- S6 validity: exact slice length plus `History.Segment`. -/
def Valid (j : Jump W D F R I) : Prop :=
  j.inputSlice.length = j.duration ∧
  Segment j.policy j.transition j.start j.inputSlice j.finish

instance : CertGoal (Jump W D F R I) where
  Valid := Jump.Valid

/-- Every valid S6 `Jump` satisfies all S6 clauses: duration match, exact serial
    `advance`, committed length, no mandatory stop strictly before the end, and
    sealing on a terminal stop until authorized resume. -/
theorem valid_implies_S6 {j : Jump W D F R I} (hv : j.Valid) :
    j.inputSlice.length = j.duration ∧
    History.advance j.policy j.transition j.start j.inputSlice = j.finish ∧
    j.finish.state.committedRev.length = j.start.state.committedRev.length + j.duration ∧
    (∀ xs i ys, j.inputSlice = xs ++ i :: ys →
      (History.advance j.policy j.transition j.start xs).reasons = []) ∧
    (j.finish.reasons ≠ [] → ∀ zs, History.advance j.policy j.transition j.finish zs = j.finish) := by
  obtain ⟨hlen, hseg⟩ := hv
  refine ⟨hlen, hseg.1, by rw [hseg.2, hlen], ?_, ?_⟩
  · intro xs i ys hsplit
    rw [hsplit] at hseg
    exact History.no_earlier_stop j.policy j.transition xs i ys hseg
  · intro hstop zs
    exact History.sealed j.policy j.transition j.finish hstop zs

theorem nonempty_requires_unsealed {j : Jump W D F R I} (hv : j.Valid)
    (hne : j.inputSlice ≠ []) : j.start.reasons = [] := by
  cases hs : j.inputSlice with
  | nil => exact False.elim (hne hs)
  | cons i ys =>
    have h := (valid_implies_S6 hv).2.2.2.1 [] i ys (by simp [hs])
    exact h

theorem identity (p : Policy W D F R) (step : W → I → W) (s : History.Cursor W D F R) :
    Jump.Valid ⟨p, step, s, [], 0, s⟩ :=
  ⟨rfl, History.identity p step s⟩

theorem single (p : Policy W D F R) (step : W → I → W) (s : History.Cursor W D F R)
    (i : I) (ready : s.reasons = []) (good : p.check s.state.world (step s.state.world i) = none) :
    Jump.Valid ⟨p, step, s, [i], 1, FirstStop.push (accept p) s (step s.state.world i)⟩ :=
  ⟨rfl, History.single p step s i ready good⟩

theorem compose {p : Policy W D F R} {step : W → I → W}
    {s u t : History.Cursor W D F R} {xs ys : List I} {d1 d2 : Nat}
    (ha : Jump.Valid ⟨p, step, s, xs, d1, u⟩)
    (hb : Jump.Valid ⟨p, step, u, ys, d2, t⟩) :
    Jump.Valid ⟨p, step, s, xs ++ ys, d1 + d2, t⟩ :=
  ⟨by rw [List.length_append, ha.1, hb.1], History.compose p step ha.2 hb.2⟩

theorem cut {p : Policy W D F R} {step : W → I → W}
    {s t : History.Cursor W D F R} {xs ys : List I} :
    Jump.Valid ⟨p, step, s, xs ++ ys, xs.length + ys.length, t⟩ ↔
      ∃ u, Jump.Valid ⟨p, step, s, xs, xs.length, u⟩ ∧
           Jump.Valid ⟨p, step, u, ys, ys.length, t⟩ := by
  constructor
  · intro hv
    obtain ⟨u, ha, hb⟩ := (History.cut p step s t xs ys).mp hv.2
    exact ⟨u, ⟨rfl, ha⟩, ⟨rfl, hb⟩⟩
  · rintro ⟨u, ha, hb⟩
    exact compose ha hb

theorem unique {p : Policy W D F R} {step : W → I → W}
    {s a b : History.Cursor W D F R} {xs : List I} {d : Nat}
    (h1 : Jump.Valid ⟨p, step, s, xs, d, a⟩)
    (h2 : Jump.Valid ⟨p, step, s, xs, d, b⟩) : a = b :=
  History.unique p step h1.2 h2.2

end Jump

/-! ## 2. Speculative Chain Checker Refining `History.Segment` + `FirstStop` -/

/-- One untrusted speculative proposal link `(inputSlice, candidateFinish)`. -/
structure SpeculativeLink (W D F R I : Type) where
  inputSlice : List I
  finish : History.Cursor W D F R

section Speculative
variable {W D F R I : Type} [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R] [DecidableEq I]

/-- Verify a chain of speculative links from an exact incoming cursor `cur`.
    Each link is checked via `History.check` (full canonical state, detector,
    committed trace, attempted trace, and stop reasons). -/
def checkSpeculativeChain (p : Policy W D F R) (step : W → I → W)
    (cur : History.Cursor W D F R) :
    List (SpeculativeLink W D F R I) → Option (List I × History.Cursor W D F R)
  | [] => some ([], cur)
  | link :: rest =>
    if History.check ⟨p, step, cur, link.inputSlice, link.finish⟩ then
      (checkSpeculativeChain p step link.finish rest).map fun (tailInputs, finalCur) =>
        (link.inputSlice ++ tailInputs, finalCur)
    else none

private theorem cursor_ext {S X R : Type} {a b : FirstStop.Cursor S X R}
    (h1 : a.state = b.state) (h2 : a.seenRev = b.seenRev) (h3 : a.reasons = b.reasons) :
    a = b := by
  cases a; cases b
  simp only [FirstStop.Cursor.mk.injEq] at h1 h2 h3 ⊢
  exact ⟨h1, h2, h3⟩

omit [DecidableEq I] in
theorem checkSpeculativeChain_sound (p : Policy W D F R) (step : W → I → W)
    (cur : History.Cursor W D F R) (chain : List (SpeculativeLink W D F R I))
    (allInputs : List I) (finalCur : History.Cursor W D F R)
    (hok : checkSpeculativeChain p step cur chain = some (allInputs, finalCur)) :
    Segment p step cur allInputs finalCur := by
  induction chain generalizing cur allInputs with
  | nil =>
    simp [checkSpeculativeChain] at hok
    obtain ⟨rfl, rfl⟩ := hok
    exact History.identity p step cur
  | cons link rest ih =>
    unfold checkSpeculativeChain at hok
    split at hok
    · rename_i hlink
      cases hrest : checkSpeculativeChain p step link.finish rest with
      | none => simp [hrest] at hok
      | some res =>
        obtain ⟨tailInputs, endCur⟩ := res
        simp [hrest] at hok
        obtain ⟨rfl, rfl⟩ := hok
        have hseg1 := (History.check_iff ⟨p, step, cur, link.inputSlice, link.finish⟩).mp hlink
        have hseg2 := ih link.finish tailInputs hrest
        exact History.compose p step hseg1 hseg2
    · simp at hok

/-- Full S6 speculative jump checker: verifies the speculative chain and requires
    exact match of concatenated input slices, duration, and final cursor. -/
def checkSpeculative (j : Jump W D F R I)
    (chain : List (SpeculativeLink W D F R I)) : Bool :=
  match checkSpeculativeChain j.policy j.transition j.start chain with
  | some (inputs, finalCur) =>
    decide (inputs = j.inputSlice ∧ j.inputSlice.length = j.duration ∧
      finalCur.state = j.finish.state ∧
      finalCur.seenRev = j.finish.seenRev ∧
      finalCur.reasons = j.finish.reasons)
  | none => false

theorem speculative_sound (j : Jump W D F R I)
    (chain : List (SpeculativeLink W D F R I))
    (hok : checkSpeculative j chain = true) :
    j.Valid := by
  unfold checkSpeculative at hok
  cases hc : checkSpeculativeChain j.policy j.transition j.start chain with
  | none => simp [hc] at hok
  | some res =>
    obtain ⟨inputs, finalCur⟩ := res
    simp only [hc, decide_eq_true_eq] at hok
    obtain ⟨hins, hdur, hst, hseen, hreas⟩ := hok
    have hseg := checkSpeculativeChain_sound j.policy j.transition j.start chain inputs finalCur hc
    have hcurEq : finalCur = j.finish := cursor_ext hst hseen hreas
    rw [hins, hcurEq] at hseg
    exact ⟨hdur, hseg⟩

instance : CertChecker (Jump W D F R I) (List (SpeculativeLink W D F R I)) where
  check := checkSpeculative
  sound := speculative_sound

/-- Speculative execution past a stop is always rejected: if a chain tries to
    append a non-empty link after a stopped cursor, `checkSpeculative` fails. -/
theorem speculative_rejects_post_stop_overrun (j : Jump W D F R I)
    (chain : List (SpeculativeLink W D F R I))
    (hstop : j.start.reasons ≠ []) (hne : j.inputSlice ≠ []) :
    checkSpeculative j chain = false := by
  cases h : checkSpeculative j chain with
  | false => rfl
  | true =>
    have hv := speculative_sound j chain h
    have hready := Jump.nonempty_requires_unsealed hv hne
    exact False.elim (hstop hready)

end Speculative

/-! ## 3. Archive / World Receipts & Contiguous Concatenation -/

/-- A world receipt pairs an S6 `Jump` with contiguous tick endpoints and
    64-bit digests (rejection filters only — never sufficient alone for joins). -/
structure WorldReceipt (W D F R I : Type) where
  jump : Jump W D F R I
  startTick : Nat
  endTick : Nat
  startDigest : BitVec 64
  endDigest : BitVec 64

namespace WorldReceipt

variable {W D F R I : Type}

def Valid (digest : W → BitVec 64) (r : WorldReceipt W D F R I) : Prop :=
  r.jump.Valid ∧
  r.endTick = r.startTick + r.jump.duration ∧
  r.startDigest = digest r.jump.start.state.world ∧
  r.endDigest = digest r.jump.finish.state.world

def idReceipt (digest : W → BitVec 64) (p : Policy W D F R) (step : W → I → W)
    (tick : Nat) (s : History.Cursor W D F R) : WorldReceipt W D F R I where
  jump := ⟨p, step, s, [], 0, s⟩
  startTick := tick
  endTick := tick
  startDigest := digest s.state.world
  endDigest := digest s.state.world

theorem idReceipt_valid (digest : W → BitVec 64) (p : Policy W D F R) (step : W → I → W)
    (tick : Nat) (s : History.Cursor W D F R) :
    (idReceipt digest p step tick s).Valid digest :=
  ⟨Jump.identity p step s, rfl, rfl, rfl⟩

def singleReceipt (digest : W → BitVec 64) (p : Policy W D F R) (step : W → I → W)
    (tick : Nat) (s : History.Cursor W D F R) (i : I) : WorldReceipt W D F R I :=
  let finish := FirstStop.push (accept p) s (step s.state.world i)
  ⟨⟨p, step, s, [i], 1, finish⟩, tick, tick + 1, digest s.state.world, digest finish.state.world⟩

theorem singleReceipt_valid (digest : W → BitVec 64) (p : Policy W D F R) (step : W → I → W)
    (tick : Nat) (s : History.Cursor W D F R) (i : I)
    (ready : s.reasons = []) (good : p.check s.state.world (step s.state.world i) = none) :
    (singleReceipt digest p step tick s i).Valid digest :=
  ⟨Jump.single p step s i ready good, rfl, rfl, rfl⟩

/-- Contiguous receipt concatenation:
    1. Fast rejection filter on 64-bit digests (`a.endDigest == b.startDigest`).
    2. Contiguous tick boundary (`a.endTick == b.startTick`).
    3. Exact canonical cursor match (`a.jump.finish == b.jump.start`: world bytes,
       detector state, committed trace, attempted trace, stop reasons).
    4. Unsealed boundary check when `b` is nonempty. -/
def concat? [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R]
    (a b : WorldReceipt W D F R I) : Option (WorldReceipt W D F R I) :=
  if a.endDigest == b.startDigest &&
     a.endTick == b.startTick &&
     decide (a.jump.finish.state = b.jump.start.state ∧
             a.jump.finish.seenRev = b.jump.start.seenRev ∧
             a.jump.finish.reasons = b.jump.start.reasons) &&
     (b.jump.inputSlice.isEmpty || a.jump.finish.reasons.isEmpty) then
    some {
      jump := {
        policy := a.jump.policy
        transition := a.jump.transition
        start := a.jump.start
        inputSlice := a.jump.inputSlice ++ b.jump.inputSlice
        duration := a.jump.duration + b.jump.duration
        finish := b.jump.finish
      }
      startTick := a.startTick
      endTick := b.endTick
      startDigest := a.startDigest
      endDigest := b.endDigest
    }
  else none

theorem concat?_sound [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R]
    {digest : W → BitVec 64} {a b c : WorldReceipt W D F R I}
    (hsamePol : a.jump.policy = b.jump.policy)
    (hsameStep : a.jump.transition = b.jump.transition)
    (ha : a.Valid digest) (hb : b.Valid digest)
    (hcat : concat? a b = some c) :
    c.Valid digest := by
  unfold concat? at hcat
  split at hcat <;> try contradiction
  rename_i hcond
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hcond
  obtain ⟨⟨⟨_, htick⟩, ⟨hst, hseen, hreas⟩⟩, _⟩ := hcond
  simp only [Option.some.injEq] at hcat
  subst hcat
  have hcurEq : a.jump.finish = b.jump.start := cursor_ext hst hseen hreas
  have hb' : Jump.Valid ⟨a.jump.policy, a.jump.transition, a.jump.finish,
      b.jump.inputSlice, b.jump.duration, b.jump.finish⟩ := by
    rw [hsamePol, hsameStep, hcurEq]
    exact hb.1
  have hcomp := Jump.compose ha.1 hb'
  refine ⟨hcomp, ?_, ha.2.2.1, hb.2.2.2⟩
  dsimp only
  have h1 := ha.2.1
  have h2 := hb.2.1
  omega

/-- Inductive receipt-chain concatenation refining `History.Segment`. -/
def concatChain? [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R]
    (acc : WorldReceipt W D F R I) :
    List (WorldReceipt W D F R I) → Option (WorldReceipt W D F R I)
  | [] => some acc
  | r :: rs => (concat? acc r).bind (fun next => concatChain? next rs)

theorem concatChain?_sound [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R]
    {digest : W → BitVec 64} {acc out : WorldReceipt W D F R I}
    {rs : List (WorldReceipt W D F R I)}
    (hpol : ∀ r ∈ rs, acc.jump.policy = r.jump.policy ∧ acc.jump.transition = r.jump.transition)
    (hacc : acc.Valid digest)
    (hrs : ∀ r ∈ rs, r.Valid digest)
    (hok : concatChain? acc rs = some out) :
    out.Valid digest := by
  induction rs generalizing acc with
  | nil =>
    simp [concatChain?] at hok
    subst hok
    exact hacc
  | cons r rest ih =>
    unfold concatChain? at hok
    cases hcat : concat? acc r with
    | none => simp [hcat] at hok
    | some next =>
      simp only [hcat, Option.bind_some] at hok
      have hpr := hpol r (by simp)
      have hnextValid := concat?_sound hpr.1 hpr.2 hacc (hrs r (by simp)) hcat
      have hnextPol : next.jump.policy = acc.jump.policy ∧ next.jump.transition = acc.jump.transition := by
        unfold concat? at hcat
        split at hcat <;> try contradiction
        simp only [Option.some.injEq] at hcat
        subst hcat
        exact ⟨rfl, rfl⟩
      exact ih (fun x hx => ⟨hnextPol.1.trans (hpol x (by simp [hx])).1,
          hnextPol.2.trans (hpol x (by simp [hx])).2⟩)
        hnextValid (fun x hx => hrs x (by simp [hx])) hok

end WorldReceipt

/-! ## 4. Memoized / Cached Jump Checker & Constant-Endpoint Negative Control -/

/-- A cached jump entry whose transition was verified upon insertion. -/
structure MemoJump (W D F R I : Type) (p : Policy W D F R) (step : W → I → W) where
  start : History.Cursor W D F R
  inputSlice : List I
  duration : Nat
  finish : History.Cursor W D F R
  verified : Jump.Valid ⟨p, step, start, inputSlice, duration, finish⟩

def MemoJump.insert [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R]
    (p : Policy W D F R) (step : W → I → W)
    (start finish : History.Cursor W D F R) (xs : List I) :
    Option (MemoJump W D F R I p step) :=
  if h : History.check ⟨p, step, start, xs, finish⟩ = true then
    some ⟨start, xs, xs.length, finish, ⟨rfl, (History.check_iff _).mp h⟩⟩
  else none

def checkMemoJump [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R] [DecidableEq I]
    (p : Policy W D F R) (step : W → I → W)
    (entry : MemoJump W D F R I p step)
    (start finish : History.Cursor W D F R) (xs : List I) (dur : Nat) : Bool :=
  decide (start.state = entry.start.state ∧
          start.seenRev = entry.start.seenRev ∧
          start.reasons = entry.start.reasons ∧
          xs = entry.inputSlice ∧
          dur = entry.duration ∧
          finish.state = entry.finish.state ∧
          finish.seenRev = entry.finish.seenRev ∧
          finish.reasons = entry.finish.reasons)

theorem memoJump_sound [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R] [DecidableEq I]
    (p : Policy W D F R) (step : W → I → W)
    (entry : MemoJump W D F R I p step)
    (start finish : History.Cursor W D F R) (xs : List I) (dur : Nat)
    (hok : checkMemoJump p step entry start finish xs dur = true) :
    Jump.Valid ⟨p, step, start, xs, dur, finish⟩ := by
  unfold checkMemoJump at hok
  simp only [decide_eq_true_eq] at hok
  obtain ⟨hs1, hs2, hs3, hxs, hdur, hf1, hf2, hf3⟩ := hok
  have hsEq : start = entry.start := cursor_ext hs1 hs2 hs3
  have hfEq : finish = entry.finish := cursor_ext hf1 hf2 hf3
  rw [hsEq, hfEq, hxs, hdur]
  exact entry.verified

/-- S6 Negative Control: constant endpoint maps never imply equal traces or stop
    decisions! Two 2-step executions both start at `5` and end at `5` (via
    `5 -> 6 -> 5` vs `5 -> 1 -> 5`), yet only the first triggers a stop on `6`. -/
theorem endpoint_only_cache_insufficient :
    let step : Nat → Nat → Nat := fun w i => Nat.xor w i
    let pol : Policy Nat Nat Unit String :=
      ⟨fun _ _ => none, fun n _ w => (n + 1, if w == 6 then ["six"] else [])⟩
    let s0 : History.Cursor Nat Nat Unit String := ⟨⟨5, 0, []⟩, [], []⟩
    let traceA := [step 5 3, step (step 5 3) 3]
    let traceB := [step 5 4, step (step 5 4) 4]
    let curA := History.advance pol step s0 [3, 3]
    let curB := History.advance pol step s0 [4, 4]
    traceA.getLastD 0 = traceB.getLastD 0 ∧
    traceA.getLastD 0 = 5 ∧
    curA.reasons = [.inr "six"] ∧
    curB.reasons = [] ∧
    curA.state.committedRev.length ≠ curB.state.committedRev.length := by
  decide

/-- General impossibility via `History.impossible`: no deterministic key
    factoring through `(startWorld, endWorld)` alone can determine `FirstStop`
    reasons over arbitrary traces. -/
theorem no_endpoint_only_jump_key {K : Type}
    (key : List Nat → K)
    (limited : Sufficient (fun xs : List Nat => (xs.headD 0, xs.getLastD 0)) key) :
    let pol : Policy Nat Nat Unit String :=
      ⟨fun _ _ => none, fun n _ w => (n + 1, if w == 6 then ["six"] else [])⟩
    let s0 : History.Cursor Nat Nat Unit String := ⟨⟨5, 0, []⟩, [], []⟩
    ¬ Sufficient key (fun xs => (FirstStop.inspect (accept pol) s0 xs).reasons) := by
  apply History.impossible key limited (a := [5, 6, 5]) (b := [5, 1, 5])
  · rfl
  · decide

/-! ## 5. Halo-Sliced Spatial Jump Refinement (`LineHalo` -> `History.Segment` + `FirstStop`) -/

section HaloJump
open WrelaVerify.LineHalo

/-- Serial 2-step version list for a local stencil on `n` cells. -/
def serialTwoVersions {A B : Type} (n : Nat) (step : Row A → Row A)
    (observe : Nat → A → B) (x : Row A) : List (Version n A B) :=
  [version n step observe x, version n step observe (step x)]

/-- Halo-sliced 2-step version list computed by `LineHalo.published` with
    arbitrary stale shared-memory banks `stale` and `other`. -/
def haloTwoVersions {A B : Type} (n r : Nat) (step : Row A → Row A)
    (observe : Nat → A → B) (x : Row A) (stale other : Nat → Row A) : List (Version n A B) :=
  let (v1, v2) := published n r step observe x stale other
  [v1, v2]

/-- Halo-sliced 2-step execution produces the exact same `FirstStop` cursor as
    serial inspection, independent of stale halo bytes, and preserves earliest stops. -/
theorem halo_jump_refines_firstStop {A B D F R : Type}
    {n r : Nat} {step : Row A → Row A}
    (size : n < 2 ^ 28) (radius : r ≤ 3) (closed : Local n r step)
    (observe : Nat → A → B) (x : Row A) (stale other : Nat → Row A)
    (p : Policy (Version n A B) D F R)
    (s : History.Cursor (Version n A B) D F R) :
    FirstStop.inspect (accept p) s (haloTwoVersions n r step observe x stale other) =
      FirstStop.inspect (accept p) s (serialTwoVersions n step observe x) := by
  unfold haloTwoVersions serialTwoVersions
  rw [LineHalo.publish size radius closed observe x stale other]

/-- Lift a 2-step halo-sliced tile into an S6 `Jump.Valid` / `History.Segment`
    over a deterministic version step (including `LineHalo.gather`). -/
theorem halo_jump_refines_segment {A B D F R : Type}
    {n r : Nat} {step : Row A → Row A}
    (size : n < 2 ^ 28) (radius : r ≤ 3) (closed : Local n r step)
    (observe : Nat → A → B) (x : Row A) (stale other : Nat → Row A)
    (p : Policy (Version n A B) D F R)
    (s0 : History.Cursor (Version n A B) D F R)
    (hready : s0.reasons = [])
    (hchk1 : p.check s0.state.world (version n step observe x) = none)
    (hnoStop1 : (p.observe s0.state.detector s0.state.world (version n step observe x)).2 = [])
    (hchk2 : p.check (version n step observe x) (version n step observe (step x)) = none) :
    let (v1, v2) := published n r step observe x stale other
    let serialStep : Version n A B → Version n A B → Version n A B := fun _ v => v
    let finish := FirstStop.inspect (accept p) s0 [v1, v2]
    Jump.Valid ⟨p, serialStep, s0, [version n step observe x, version n step observe (step x)], 2, finish⟩ := by
  have hpub := LineHalo.publish size radius closed observe x stale other
  dsimp only
  rw [hpub]
  have hs1 := History.single p (fun _ v => v) s0 (version n step observe x) hready hchk1
  let s1 := FirstStop.push (accept p) s0 (version n step observe x)
  have hs1Ready : s1.reasons = [] := by
    simp [s1, FirstStop.push, accept, hchk1, hnoStop1]
  have hs1World : s1.state.world = version n step observe x := by
    simp [s1, FirstStop.push, accept, hchk1]
  have hchk2' : p.check s1.state.world (version n step observe (step x)) = none := by
    rw [hs1World]; exact hchk2
  have hs2 := History.single p (fun _ v => v) s1 (version n step observe (step x)) hs1Ready hchk2'
  have hcomp := History.compose p (fun _ v => v) hs1 hs2
  have hfin : FirstStop.push (accept p) s1 (version n step observe (step x)) =
      FirstStop.inspect (accept p) s0 [version n step observe x, version n step observe (step x)] := by
    simp [FirstStop.inspect, hready, s1, hs1Ready]
  rw [hfin] at hcomp
  exact ⟨rfl, hcomp⟩

end HaloJump

/-! ## 6. First-Stop Cross-Seam Screening Summary (`RunSummary`) -/

/-- Cheap screening summary for consecutive-positive duration monitors:
    retains `(len, pre, suf, best)` and combines across seams with `a.suf + b.pre`. -/
structure RunSummary where
  len : Nat
  pre : Nat
  suf : Nat
  best : Nat
  deriving Repr, DecidableEq, BEq

namespace RunSummary

def empty : RunSummary := ⟨0, 0, 0, 0⟩

def single (b : Bool) : RunSummary :=
  if b then ⟨1, 1, 1, 1⟩ else ⟨1, 0, 0, 0⟩

def combine (a b : RunSummary) : RunSummary where
  len := a.len + b.len
  pre := if a.pre == a.len then a.len + b.pre else a.pre
  suf := if b.suf == b.len then a.suf + b.len else b.suf
  best := max (max a.best b.best) (a.suf + b.pre)

def ofList : List Bool → RunSummary
  | [] => empty
  | b :: bs => combine (single b) (ofList bs)

theorem bounds (xs : List Bool) :
    let s := ofList xs
    s.len = xs.length ∧ s.pre ≤ s.len ∧ s.suf ≤ s.len ∧
    s.pre ≤ s.best ∧ s.suf ≤ s.best ∧ s.best ≤ s.len ∧
    (s.pre = s.len ↔ s.suf = s.len) := by
  induction xs with
  | nil => simp [ofList, empty]
  | cons b bs ih =>
    obtain ⟨hlen, hpre, hsuf, hpb, hsb, hbl, hfull⟩ := ih
    cases b with
    | false =>
      have h01 : ((0 : Nat) == 1) = false := rfl
      simp only [ofList, single, combine, Bool.false_eq_true, ↓reduceIte,
        h01, List.length_cons]
      by_cases h1 : (ofList bs).suf = (ofList bs).len
      · simp only [beq_iff_eq.mpr h1, ↓reduceIte]; omega
      · simp only [beq_false_of_ne h1, Bool.false_eq_true, ↓reduceIte]; omega
    | true =>
      simp only [ofList, single, combine, ↓reduceIte, beq_self_eq_true,
        List.length_cons]
      by_cases h1 : (ofList bs).suf = (ofList bs).len
      · have hp1 : (ofList bs).pre = (ofList bs).len := hfull.mpr h1
        simp only [beq_iff_eq.mpr h1, ↓reduceIte]
        exact ⟨by omega, by omega, by omega, by omega, by omega, by omega, by simp [hp1]⟩
      · have hp1 : (ofList bs).pre ≠ (ofList bs).len := fun e => h1 (hfull.mp e)
        simp only [beq_false_of_ne h1, Bool.false_eq_true, ↓reduceIte]
        exact ⟨by omega, by omega, by omega, by omega, by omega, by omega,
          by constructor <;> intro h <;> omega⟩

theorem combine_empty_left (a : RunSummary) (hpb : a.pre ≤ a.best) :
    combine empty a = a := by
  cases a with | mk len pre suf best =>
  simp only [combine, empty, Nat.zero_add, beq_self_eq_true, ↓reduceIte,
    RunSummary.mk.injEq] at hpb ⊢
  refine ⟨trivial, trivial, ?_, by omega⟩
  by_cases h : suf = len
  · simp [h]
  · simp [beq_false_of_ne h]

theorem combine_empty_right (a : RunSummary) (hpre : a.pre ≤ a.len) (hpb : a.pre ≤ a.best)
    (hsb : a.suf ≤ a.best) : combine a empty = a := by
  cases a with | mk len pre suf best =>
  simp only [combine, empty, Nat.add_zero, beq_self_eq_true, ↓reduceIte,
    RunSummary.mk.injEq] at hpre hpb hsb ⊢
  refine ⟨trivial, ?_, trivial, by omega⟩
  by_cases h : pre = len
  · simp [h]
  · simp [beq_false_of_ne h]

theorem combine_assoc (a b c : RunSummary)
    (ha : a.pre ≤ a.len ∧ a.suf ≤ a.len ∧ (a.pre = a.len ↔ a.suf = a.len))
    (hb : b.pre ≤ b.len ∧ b.suf ≤ b.len ∧ (b.pre = b.len ↔ b.suf = b.len))
    (hc : c.pre ≤ c.len ∧ c.suf ≤ c.len ∧ (c.pre = c.len ↔ c.suf = c.len)) :
    combine (combine a b) c = combine a (combine b c) := by
  cases a with | mk al ap as ab =>
  cases b with | mk bl bp bs bb =>
  cases c with | mk cl cp cs cb =>
  simp only at ha hb hc
  simp only [combine, RunSummary.mk.injEq]
  refine ⟨by omega, ?_, ?_, ?_⟩
  · by_cases ha1 : ap = al
    · by_cases hb1 : bp = bl
      · simp [ha1, hb1]; omega
      · have hne : al + bp ≠ al + bl := by omega
        simp [beq_iff_eq.mpr ha1, beq_false_of_ne hb1, beq_false_of_ne hne]
    · have hne : ap ≠ al + bl := by omega
      simp [beq_false_of_ne ha1, beq_false_of_ne hne]
  · by_cases hc2 : cs = cl
    · by_cases hb2 : bs = bl
      · simp [hc2, hb2]; omega
      · have hne : bs + cl ≠ bl + cl := by omega
        simp [beq_iff_eq.mpr hc2, beq_false_of_ne hb2, beq_false_of_ne hne]
    · have hne : cs ≠ bl + cl := by omega
      simp [beq_false_of_ne hc2, beq_false_of_ne hne]
  · by_cases hb1 : bp = bl
    · have hb2 : bs = bl := hb.2.2.mp hb1
      simp only [beq_iff_eq.mpr hb2, beq_iff_eq.mpr hb1, ↓reduceIte]
      omega
    · have hb2 : bs ≠ bl := fun e => hb1 (hb.2.2.mpr e)
      simp only [beq_false_of_ne hb2, beq_false_of_ne hb1, Bool.false_eq_true, ↓reduceIte]
      omega

theorem ofList_append (xs ys : List Bool) :
    ofList (xs ++ ys) = combine (ofList xs) (ofList ys) := by
  induction xs with
  | nil =>
    have hby := bounds ys
    simp [ofList, combine_empty_left _ hby.2.2.2.1]
  | cons b xs ih =>
    have hb := bounds xs
    have hby := bounds ys
    have hsb : (single b).pre ≤ (single b).len ∧ (single b).suf ≤ (single b).len ∧
        ((single b).pre = (single b).len ↔ (single b).suf = (single b).len) := by
      cases b <;> simp [single]
    simp only [List.cons_append, ofList, ih]
    exact (combine_assoc (single b) (ofList xs) (ofList ys) hsb
      ⟨hb.2.1, hb.2.2.1, hb.2.2.2.2.2.2⟩ ⟨hby.2.1, hby.2.2.1, hby.2.2.2.2.2.2⟩).symm

/-- Soundness of fast screening: if `prior + pre < limit` and `best < limit`,
    no stop occurs anywhere inside `xs`, and the outgoing consecutive count is
    exact (`prior + len` if all-true, else `suf`). -/
theorem clean_sound (limit prior : Nat) (past xs : List Bool)
    (hpre : prior + (ofList xs).pre < limit)
    (hbest : (ofList xs).best < limit) :
    let out := FirstStop.inspect (FirstStop.duration limit) ⟨prior, past, []⟩ xs
    out.reasons = [] ∧
    out.state = if (ofList xs).suf = (ofList xs).len then prior + (ofList xs).len else (ofList xs).suf := by
  induction xs generalizing prior past with
  | nil =>
    simp [ofList, empty, FirstStop.inspect]
  | cons b xs ih =>
    have hb := bounds xs
    cases b with
    | false =>
      simp only [ofList, single, combine, Bool.false_eq_true, ↓reduceIte] at hpre hbest ⊢
      have hsub := ih 0 (false :: past) (by omega) (by omega)
      simp only [FirstStop.inspect, List.isEmpty_nil, ↓reduceIte, FirstStop.push,
        FirstStop.duration, Bool.false_eq_true]
      refine ⟨hsub.1, ?_⟩
      rw [hsub.2]
      by_cases hs : (ofList xs).suf = (ofList xs).len
      · simp [hs, hb.1]
      · simp [hs]; omega
    | true =>
      simp only [ofList, single, combine, ↓reduceIte, beq_self_eq_true] at hpre hbest ⊢
      have hlt : prior + 1 < limit := by omega
      have hstep : FirstStop.duration limit prior true = (prior + 1, []) := by
        simp [FirstStop.duration, Nat.min_eq_left (Nat.le_of_lt hlt), Nat.ne_of_lt hlt]
      have hsub := ih (prior + 1) (true :: past) (by omega) (by omega)
      simp only [FirstStop.inspect, List.isEmpty_nil, ↓reduceIte, FirstStop.push, hstep]
      refine ⟨hsub.1, ?_⟩
      rw [hsub.2]
      by_cases hs : (ofList xs).suf = (ofList xs).len
      · simp [hs]; omega
      · simp [hs]; omega

private theorem ofList_replicate_true (n : Nat) :
    ofList (List.replicate n true) = ⟨n, n, n, n⟩ := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.replicate_succ, ofList, ih]
    simp only [single, combine, ↓reduceIte, beq_self_eq_true, RunSummary.mk.injEq, Nat.max_def]
    refine ⟨by omega, by omega, by omega, ?_⟩
    repeat' first | split | omega

private theorem replicate_append {α : Type} (m n : Nat) (x : α) :
    List.replicate m x ++ List.replicate n x = List.replicate (m + n) x := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [List.replicate_succ, List.cons_append, ih, Nat.succ_add, List.replicate_succ]

/-- S6 Cross-Seam 600 + 401 Witness:
    two locally clean blocks of `600` and `401` positives (`< 1001`) trigger
    together across the seam at offset `1001`, while a single intervening `false`
    resets the counter and stays clean. -/
theorem cross_seam_600_401_witness :
    let b1 := List.replicate 600 true
    let b2 := List.replicate 401 true
    let s1 := ofList b1
    let s2 := ofList b2
    let joined := combine s1 s2
    let reset := combine (combine s1 (single false)) s2
    s1.best = 600 ∧ s2.best = 401 ∧
    joined.best = 1001 ∧
    reset.best = 600 ∧
    (FirstStop.inspect (FirstStop.duration 1001) ⟨0, [], []⟩ (b1 ++ b2)).reasons = [()] ∧
    (FirstStop.inspect (FirstStop.duration 1001) ⟨0, [], []⟩ (b1 ++ b2)).seenRev.length = 1001 ∧
    (FirstStop.inspect (FirstStop.duration 1001) ⟨0, [], []⟩ (b1 ++ [false] ++ b2)).reasons = [] := by
  have hb1 := ofList_replicate_true 600
  have hb2 := ofList_replicate_true 401
  have hcross : FirstStop.inspect (FirstStop.duration 1001) ⟨0, [], []⟩
      (List.replicate 600 true ++ List.replicate 401 true) =
      ⟨1001, true :: List.replicate 1000 true, [()]⟩ := by
    have hrep : List.replicate 600 true ++ List.replicate 401 true =
        List.replicate 1000 true ++ (true :: []) := by
      rw [replicate_append]
      have h1 : 600 + 401 = 1000 + 1 := rfl
      rw [h1, ← replicate_append]
      rfl
    rw [hrep]
    have hc := FirstStop.duration_cross 1001 0 1000 (by decide) [] []
    rw [List.append_nil] at hc
    exact hc
  have hreset : (FirstStop.inspect (FirstStop.duration 1001) ⟨0, [], []⟩
      (List.replicate 600 true ++ [false] ++ List.replicate 401 true)).reasons = [] := by
    have hsum : ofList (List.replicate 600 true ++ [false] ++ List.replicate 401 true) =
        combine (combine ⟨600, 600, 600, 600⟩ (single false)) ⟨401, 401, 401, 401⟩ := by
      rw [ofList_append, ofList_append, hb1, hb2]
      have hfalse : ofList [false] = single false := rfl
      rw [hfalse]
    have hclean := clean_sound 1001 0 []
      (List.replicate 600 true ++ [false] ++ List.replicate 401 true)
      (by rw [hsum]; decide) (by rw [hsum]; decide)
    exact hclean.1
  dsimp only
  rw [hb1, hb2, hcross, hreset]
  refine ⟨rfl, rfl, by decide, by decide, rfl, ?_, rfl⟩
  rw [List.length_cons, List.length_replicate]

end RunSummary

/-! ## 7. Concrete Digest-Collision Rejection Witness & World Receipt Concatenation -/

/-- Buggy digest-only receipt joiner used as a negative control: trusts equal
    64-bit `stateHash` digests and contiguous ticks without checking full
    canonical state equality. -/
def buggyDigestOnlyConcat {W D F R I : Type}
    (a b : WorldReceipt W D F R I) : Bool :=
  a.endDigest == b.startDigest && a.endTick == b.startTick

/-- Compact 8-byte memory for fast kernel-decidable world-receipt witnesses. -/
def receiptMem (stateByte inputByte : UInt8) : Mem where
  state := ofBytesList [stateByte, 0, 0, 0, 0, 0, 0, 0]
  input := ofBytesList [inputByte, 0, 0, 0]
  table := zeroBytes 0
  output := zeroBytes 0
  evalSeg := zeroBytes 0
  scratch := zeroBytes 0

/-- Simple deterministic memory step that increments byte 0 of `.state` by the
    loaded `.input` byte 0 (so hidden `.input` bytes directly affect the future!). -/
def receiptStep (m : Mem) : Mem :=
  let s0 := (byteList m.state).headD 0
  let i0 := (byteList m.input).headD 0
  { m with state := ofBytesList ((s0 + i0) :: (byteList m.state).tail) }

/-- Concrete inhabited S6 digest-collision rejection witness + positive
    contiguous concatenation on world receipts using real `WrelaCore.Mem`
    and `WrelaCore.stateHash` (64-bit FNV-1a):
    1. `mReal` and `mForged` have IDENTICAL `WrelaCore.stateHash` (64-bit FNV-1a)
       yet DIFFER in hidden bytes (`.input`), so `mReal ≠ mForged`.
    2. `buggyDigestOnlyConcat` FALSELY accepts joining `r1` with `r2Forged`.
    3. `WorldReceipt.concat?` REJECTS joining `r1` with `r2Forged` (`= none`).
    4. `checkSpeculative` REJECTS the speculative chain forged through `mForged`.
    5. `WorldReceipt.concat?` ACCEPTS the honest contiguous pair `(r1, r2Real)`
       and yields a verified 2-tick `WorldReceipt` refining `History.Segment`. -/
theorem digest_collision_rejection_and_receipt_concat_witness :
    let m0 := receiptMem 10 0
    let inp1 := ofBytesList [1, 0, 0, 0]
    let inp2 := ofBytesList [2, 0, 0, 0]
    let pol : Policy Mem Nat Unit Unit := ⟨fun _ _ => none, fun n _ _ => (n + 1, [])⟩
    let step := History.load receiptStep
    let s0 : History.Cursor Mem Nat Unit Unit := ⟨⟨m0, 0, []⟩, [], []⟩
    let r1 := WorldReceipt.singleReceipt WrelaCore.stateHash pol step 100 s0 inp1
    let midReal := r1.jump.finish
    -- Forged midpoint: identical `.state` (hence identical 64-bit FNV-1a `stateHash`),
    -- but hidden `.input` byte tampered (`99` instead of `1`)!
    let mForged : Mem := { midReal.state.world with input := ofBytesList [99, 0, 0, 0] }
    let midForged : History.Cursor Mem Nat Unit Unit :=
      ⟨⟨mForged, midReal.state.detector, midReal.state.committedRev⟩,
       midReal.seenRev, midReal.reasons⟩
    let r2Real   := WorldReceipt.singleReceipt WrelaCore.stateHash pol step 101 midReal inp2
    let r2Forged := WorldReceipt.singleReceipt WrelaCore.stateHash pol step 101 midForged inp2
    let forgedJump : Jump Mem Nat Unit Unit ByteArray :=
      ⟨pol, step, s0, [inp1, inp2], 2, r2Forged.jump.finish⟩
    let honestJump : Jump Mem Nat Unit Unit ByteArray :=
      ⟨pol, step, s0, [inp1, inp2], 2, r2Real.jump.finish⟩
    WrelaCore.stateHash midReal.state.world = WrelaCore.stateHash mForged ∧
    midReal.state.world ≠ mForged ∧
    buggyDigestOnlyConcat r1 r2Forged = true ∧
    (WorldReceipt.concat? r1 r2Forged).isNone = true ∧
    checkSpeculative forgedJump [⟨[inp1], midForged⟩, ⟨[inp2], r2Forged.jump.finish⟩] = false ∧
    (WorldReceipt.concat? r1 r2Real).isSome = true ∧
    checkSpeculative honestJump [⟨[inp1], midReal⟩, ⟨[inp2], r2Real.jump.finish⟩] = true ∧
    History.check honestJump.toRequest = true ∧
    (byteList r2Real.jump.finish.state.world.state).headD 0 = 13 := by
  decide

end WrelaVerify.HistoryJump
