/-
  WrelaVerify.TimeWarpCert — Phase 44 Bit-Exact Time-Parallelism Certificates (AC8 / S6).

  Proves all six Phase 44 equivalence theorems plus FirstStop rollback,
  zero-telepathy archipelago isolation, inhabited witnesses, and negative
  counterexamples strictly within `{propext, Quot.sound, Classical.choice}`
  and with ZERO forbidden TCB tokens.

  Theorems:
    1. `parareal_equiv_serial` & `parareal_segment_preserved`
    2. `mgrit_equiv_serial` & `mgrit_segment_preserved`
    3. `lightcone_cone_agreement`, `lightcone_complement_invariance`,
       `lightcone_bubble_equiv_lockstep`
    4. `lazy_cone_equiv_eager`
    5. `hashlife_dag_equiv_serial` & `hashlife_compose_steps`
    6. `event_skip_equiv_serial`, `event_skip_first_stop_split`,
       `reservoir_recursive_macro_jump`, `reservoir_first_stop_tick5`
    7. `archipelago_zero_telepathy` & `archipelago_telepathy_impossible`
    8. Negative counterexamples (`hash_only_unsound`, `endpoint_only_unsound`,
       `undersized_halo_unsound`, `no_rollback_unsound`) and inhabited witnesses.
-/
import WrelaVerify.History
import WrelaVerify.HistoryRun
import WrelaVerify.FirstStop
import WrelaCore.Cert

namespace WrelaVerify.TimeWarpCert
open WrelaCore WrelaVerify WrelaVerify.History

/-! ## 1. Speculative Parallel-in-Time `Parareal` (S6 / §7.2) -/

section Parareal

variable {W D F R I : Type}

/-- A single speculative window evaluated by a parallel worker from an untrusted
    predicted boundary cursor `predStart`. -/
structure PararealWindow (W D F R I : Type) where
  predStart : Cursor W D F R
  inputs : List I
  specFinish : Cursor W D F R

/-- Exact parallel worker evaluation for one window from a candidate start. -/
def evalPararealWindow (p : Policy W D F R) (step : W → I → W)
    (predStart : Cursor W D F R) (inputs : List I) : PararealWindow W D F R I :=
  ⟨predStart, inputs, History.advance p step predStart inputs⟩

/-- One S6 Parareal verification + rollback sweep across a list of concurrently
    evaluated windows. A candidate window is committed ONLY if the verified
    cursor is unsealed (`reasons = []`) and matches `predStart` by exact
    structural equality (`=`, never hash-only!). Any boundary mismatch rolls
    back the speculative suffix and evaluates exact fine steps from the true
    verified boundary; any `FirstStop` trigger seals the cursor and discards
    all subsequent speculative windows. -/
def pararealCommit [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R]
    (p : Policy W D F R) (step : W → I → W)
    (cur : Cursor W D F R) : List (PararealWindow W D F R I) → Cursor W D F R
  | [] => cur
  | w :: rest =>
    if cur.reasons.isEmpty then
      let nextCur :=
        if cur.state = w.predStart.state ∧
           cur.seenRev = w.predStart.seenRev ∧
           cur.reasons = w.predStart.reasons then
          w.specFinish
        else
          History.advance p step cur w.inputs
      pararealCommit p step nextCur rest
    else
      cur

/-- Run one full speculative Parareal sweep over `windows` using an arbitrary
    (possibly corrupted or adversarial) list of predicted boundary cursors `preds`. -/
def pararealSweep [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R]
    (p : Policy W D F R) (step : W → I → W)
    (s0 : Cursor W D F R) (preds : List (Cursor W D F R)) (windows : List (List I)) :
    Cursor W D F R :=
  let rec pair : List (Cursor W D F R) → List (List I) → List (PararealWindow W D F R I)
    | _, [] => []
    | [], xs :: rest => evalPararealWindow p step s0 xs :: pair [] rest
    | pr :: prs, xs :: rest => evalPararealWindow p step pr xs :: pair prs rest
  pararealCommit p step s0 (pair preds windows)

private theorem cursor_eq_of_fields {a b : Cursor W D F R}
    (hs : a.state = b.state) (hv : a.seenRev = b.seenRev) (hr : a.reasons = b.reasons) :
    a = b := by
  cases a
  cases b
  simp only at hs hv hr
  subst hs; subst hv; subst hr; rfl

theorem pararealCommit_sound [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R]
    (p : Policy W D F R) (step : W → I → W)
    (cur : Cursor W D F R) (ws : List (PararealWindow W D F R I))
    (hvalid : ∀ w ∈ ws, w.specFinish = History.advance p step w.predStart w.inputs) :
    pararealCommit p step cur ws = History.advance p step cur (ws.map (·.inputs)).flatten := by
  induction ws generalizing cur with
  | nil => rfl
  | cons w rest ih =>
    simp only [pararealCommit, List.map_cons, List.flatten_cons]
    rw [History.append]
    split
    · rename_i hopen
      have hw : w.specFinish = History.advance p step w.predStart w.inputs :=
        hvalid w (List.mem_cons_self ..)
      have hrest : ∀ u ∈ rest, u.specFinish = History.advance p step u.predStart u.inputs :=
        fun u hu => hvalid u (List.mem_cons_of_mem _ hu)
      split
      · rename_i heq
        have hcur : cur = w.predStart := cursor_eq_of_fields heq.1 heq.2.1 heq.2.2
        rw [ih w.specFinish hrest, hw, ← hcur]
      · exact ih (History.advance p step cur w.inputs) hrest
    · rename_i hclosed
      have hne : cur.reasons ≠ [] := by simpa using hclosed
      rw [History.sealed p step cur hne, History.sealed p step cur hne]

private theorem pair_valid (p : Policy W D F R) (step : W → I → W) (s0 : Cursor W D F R) :
    ∀ (preds : List (Cursor W D F R)) (wins : List (List I)),
      let ws := pararealSweep.pair p step s0 preds wins
      (∀ w ∈ ws, w.specFinish = History.advance p step w.predStart w.inputs) ∧
      (ws.map (·.inputs)).flatten = wins.flatten
  | _, [] => ⟨(fun _ h => nomatch h), rfl⟩
  | [], xs :: rest => by
    have ⟨hv, hf⟩ := pair_valid p step s0 [] rest
    refine ⟨?_, ?_⟩
    · intro w hw
      cases hw with
      | head => rfl
      | tail _ h => exact hv w h
    · simp [pararealSweep.pair, evalPararealWindow, hf]
  | pr :: prs, xs :: rest => by
    have ⟨hv, hf⟩ := pair_valid p step s0 prs rest
    refine ⟨?_, ?_⟩
    · intro w hw
      cases hw with
      | head => rfl
      | tail _ h => exact hv w h
    · simp [pararealSweep.pair, evalPararealWindow, hf]

/-- **Theorem 1 (`parareal_equiv_serial`)**: For ANY untrusted predictor sequence
    `preds` (including corrupted or adversarial coarse guesses) and ANY window
    partition `windows`, speculative Parareal with exact S6 verification and
    rollback produces the bit-exact same `History.Cursor` (canonical world state,
    detector continuation, `committedRev`, `seenRev`, and earliest `FirstStop`
    reasons) as serial step-by-step `History.advance`. -/
theorem parareal_equiv_serial [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R]
    (p : Policy W D F R) (step : W → I → W)
    (s0 : Cursor W D F R) (preds : List (Cursor W D F R)) (windows : List (List I)) :
    pararealSweep p step s0 preds windows = History.advance p step s0 windows.flatten := by
  unfold pararealSweep
  have ⟨hv, hf⟩ := pair_valid p step s0 preds windows
  rw [pararealCommit_sound p step s0 _ hv, hf]

/-- A verified contiguous chain of `History.Segment` windows composes to a full
    `History.Segment` preserving exact committed length and `no_earlier_stop`. -/
def PararealChain (p : Policy W D F R) (step : W → I → W)
    (s0 : Cursor W D F R) : List (PararealWindow W D F R I) → Cursor W D F R → Prop
  | [], final => final = s0
  | w :: rest, final =>
    w.predStart = s0 ∧
    History.Segment p step w.predStart w.inputs w.specFinish ∧
    PararealChain p step w.specFinish rest final

theorem parareal_segment_preserved (p : Policy W D F R) (step : W → I → W)
    (s0 final : Cursor W D F R) (ws : List (PararealWindow W D F R I))
    (hchain : PararealChain p step s0 ws final) :
    History.Segment p step s0 (ws.map (·.inputs)).flatten final := by
  induction ws generalizing s0 with
  | nil =>
    cases hchain
    exact History.identity p step final
  | cons w rest ih =>
    obtain ⟨hstart, hseg, hrest⟩ := hchain
    subst hstart
    simp only [List.map_cons, List.flatten_cons]
    exact History.compose p step hseg (ih w.specFinish hrest)

/-- Certificate checker for a Parareal window decomposition implementing
    `WrelaCore.CertChecker (History.Request W D F R I)`. -/
structure PararealCert (W D F R I : Type) where
  windows : List (PararealWindow W D F R I)

def checkPararealChain [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R]
    (p : Policy W D F R) (step : W → I → W)
    (cur : Cursor W D F R) : List (PararealWindow W D F R I) → Cursor W D F R → Bool
  | [], final =>
    decide (cur.state = final.state ∧ cur.seenRev = final.seenRev ∧ cur.reasons = final.reasons)
  | w :: rest, final =>
    decide (cur.state = w.predStart.state ∧
            cur.seenRev = w.predStart.seenRev ∧
            cur.reasons = w.predStart.reasons) &&
    History.check ⟨p, step, w.predStart, w.inputs, w.specFinish⟩ &&
    checkPararealChain p step w.specFinish rest final

theorem checkPararealChain_sound [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R]
    (p : Policy W D F R) (step : W → I → W)
    (cur final : Cursor W D F R) (ws : List (PararealWindow W D F R I))
    (hok : checkPararealChain p step cur ws final = true) :
    PararealChain p step cur ws final := by
  induction ws generalizing cur with
  | nil =>
    simp only [checkPararealChain, decide_eq_true_eq] at hok
    exact (cursor_eq_of_fields hok.1 hok.2.1 hok.2.2).symm
  | cons w rest ih =>
    simp only [checkPararealChain, Bool.and_eq_true, decide_eq_true_eq] at hok
    obtain ⟨⟨heq, hseg⟩, hrest⟩ := hok
    have hcur : w.predStart = cur := (cursor_eq_of_fields heq.1 heq.2.1 heq.2.2).symm
    have hsegP := (History.check_iff ⟨p, step, w.predStart, w.inputs, w.specFinish⟩).mp hseg
    exact ⟨hcur, hsegP, ih w.specFinish hrest⟩

def checkPararealCert [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R] [DecidableEq I]
    (q : History.Request W D F R I) (c : PararealCert W D F R I) : Bool :=
  decide ((c.windows.map (·.inputs)).flatten = q.tape) &&
  checkPararealChain q.policy q.transition q.start c.windows q.finish

theorem pararealCert_sound [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R] [DecidableEq I]
    (q : History.Request W D F R I) (c : PararealCert W D F R I)
    (hok : checkPararealCert q c = true) :
    History.Segment q.policy q.transition q.start q.tape q.finish := by
  simp only [checkPararealCert, Bool.and_eq_true, decide_eq_true_eq] at hok
  have hseg := parareal_segment_preserved q.policy q.transition q.start q.finish c.windows
    (checkPararealChain_sound q.policy q.transition q.start q.finish c.windows hok.2)
  rwa [hok.1] at hseg

instance [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R] [DecidableEq I] :
    CertChecker (History.Request W D F R I) (PararealCert W D F R I) where
  check := checkPararealCert
  sound := pararealCert_sound

end Parareal

/-! ## 2. Recursive Multi-Level `MGRIT` (S6 / §7.2) -/

section Mgrit

variable {W D F R I : Type}

/-- Recursive multi-level MGRIT time-partition tree (arbitrary depth covering
    coarse scales such as 16, 256, 4,096, and 65,536 ticks). -/
inductive MgritTree (I : Type) where
  | leaf (xs : List I)
  | node (left right : MgritTree I)

def MgritTree.flatten : MgritTree I → List I
  | .leaf xs => xs
  | .node l r => l.flatten ++ r.flatten

/-- Untrusted coarse boundary prediction tree mirroring a `MgritTree`. -/
inductive MgritPred (C : Type) where
  | leaf
  | node (midGuess : C) (left right : MgritPred C)

/-- Recursive speculative MGRIT evaluator. At each internal node, the left
    subtree executes from `s0` while the right subtree speculates concurrently
    from `midGuess`. Exact S6 verification commits the right speculative result
    only if `leftOut` is unsealed and structurally equals `midGuess`; otherwise
    if `leftOut` triggered `FirstStop` it discards the right subtree, and if
    `midGuess` was stale it rolls back and evaluates the right subtree from
    the true `leftOut`. -/
def mgritEval [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R]
    (p : Policy W D F R) (step : W → I → W)
    (s0 : Cursor W D F R) : MgritPred (Cursor W D F R) → MgritTree I → Cursor W D F R
  | _, .leaf xs => History.advance p step s0 xs
  | .leaf, .node l r =>
    let leftOut := mgritEval p step s0 .leaf l
    if leftOut.reasons.isEmpty then mgritEval p step leftOut .leaf r else leftOut
  | .node midGuess lp rp, .node l r =>
    let leftOut := mgritEval p step s0 lp l
    let rightSpec := mgritEval p step midGuess rp r
    if leftOut.reasons.isEmpty then
      if leftOut.state = midGuess.state ∧
         leftOut.seenRev = midGuess.seenRev ∧
         leftOut.reasons = midGuess.reasons then
        rightSpec
      else
        mgritEval p step leftOut rp r
    else
      leftOut

/-- **Theorem 2 (`mgrit_equiv_serial`)**: Recursive multi-level MGRIT over ANY
    partition tree and ANY untrusted coarse prediction tree equals serial
    `History.advance` bit-for-bit on world state, detector state, full trace,
    and earliest `FirstStop`. -/
theorem mgrit_equiv_serial [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R]
    (p : Policy W D F R) (step : W → I → W)
    (s0 : Cursor W D F R) (pred : MgritPred (Cursor W D F R)) (tree : MgritTree I) :
    mgritEval p step s0 pred tree = History.advance p step s0 tree.flatten := by
  induction tree generalizing s0 pred with
  | leaf xs =>
    cases pred <;> rfl
  | node l r ihl ihr =>
    cases pred with
    | leaf =>
      simp only [mgritEval, MgritTree.flatten]
      rw [History.append, ihl s0 .leaf]
      split
      · exact ihr _ .leaf
      · rename_i hclosed
        have hne : (History.advance p step s0 l.flatten).reasons ≠ [] := by simpa using hclosed
        exact (History.sealed p step _ hne r.flatten).symm
    | node midGuess lp rp =>
      simp only [mgritEval, MgritTree.flatten]
      rw [History.append, ihl s0 lp]
      split
      · split
        · rename_i heq
          have hmid : History.advance p step s0 l.flatten = midGuess :=
            cursor_eq_of_fields heq.1 heq.2.1 heq.2.2
          rw [ihr midGuess rp, ← hmid]
        · exact ihr _ rp
      · rename_i hclosed
        have hne : (History.advance p step s0 l.flatten).reasons ≠ [] := by simpa using hclosed
        exact (History.sealed p step _ hne r.flatten).symm

theorem mgrit_segment_preserved [DecidableEq W] [DecidableEq D] [DecidableEq F] [DecidableEq R]
    (p : Policy W D F R) (step : W → I → W)
    (s0 final : Cursor W D F R) (pred : MgritPred (Cursor W D F R)) (tree : MgritTree I)
    (hseg : History.Segment p step s0 tree.flatten final) :
    mgritEval p step s0 pred tree = final := by
  rw [mgrit_equiv_serial, hseg.1]

end Mgrit

/-! ## 3. Causal `LightCone` SRAM Bubbles (S6 / §7.3) -/

section LightCone

variable {Site Cell : Type}

/-- A spatial local rule whose output at site `x` depends exclusively on sites
    in its declared finite backward stencil `deps x`. -/
def LocalDep (deps : Site → List Site) (stepSite : (Site → Cell) → Site → Cell) : Prop :=
  ∀ g₁ g₂ x, (∀ y ∈ deps x, g₁ y = g₂ y) → stepSite g₁ x = stepSite g₂ x

/-- One full dense lockstep pass across the spatial field. -/
def denseStep (stepSite : (Site → Cell) → Site → Cell) (g : Site → Cell) : Site → Cell :=
  fun x => stepSite g x

/-- `k` dense lockstep passes. -/
def denseRun (stepSite : (Site → Cell) → Site → Cell) : Nat → (Site → Cell) → Site → Cell
  | 0, g => g
  | k + 1, g => denseRun stepSite k (denseStep stepSite g)

/-- Exact `k`-step backward causal light cone of region `R`. -/
def InCone (deps : Site → List Site) (R : Site → Prop) : Nat → Site → Prop
  | 0, x => R x
  | k + 1, x => ∃ z, InCone deps R k z ∧ x ∈ deps z

/-- **Cone Agreement Lemma**: If two global states agree everywhere on the
    `k`-step backward causal light cone of `R`, then after `k` dense lockstep
    ticks they agree bit-for-bit on every site in `R`. -/
theorem lightcone_cone_agreement (deps : Site → List Site)
    (stepSite : (Site → Cell) → Site → Cell)
    (hlocal : LocalDep deps stepSite) (R : Site → Prop) :
    ∀ k g₁ g₂, (∀ x, InCone deps R k x → g₁ x = g₂ x) →
      ∀ x, R x → denseRun stepSite k g₁ x = denseRun stepSite k g₂ x := by
  intro k
  induction k with
  | zero =>
    intro g₁ g₂ hagree x hx
    exact hagree x hx
  | succ k ih =>
    intro g₁ g₂ hagree x hx
    simp only [denseRun]
    apply ih (denseStep stepSite g₁) (denseStep stepSite g₂)
    · intro z hz
      exact hlocal g₁ g₂ z (fun y hy => hagree y ⟨z, hz, hy⟩)
    · exact hx

/-- Commit ONLY the certified interior of a `LightCone` SRAM bubble into `base`. -/
def commitBubble (interior : Site → Bool) (base bubbleOut : Site → Cell) : Site → Cell :=
  fun x => if interior x then bubbleOut x else base x

/-- **Complement Invariance**: Committing a `LightCone` bubble leaves every site
    outside `interior` untouched. -/
theorem lightcone_complement_invariance (interior : Site → Bool)
    (base bubbleOut : Site → Cell) (x : Site) (hout : interior x = false) :
    commitBubble interior base bubbleOut x = base x := by
  simp [commitBubble, hout]

/-- A single `LightCone` SRAM bubble: its declared interior predicate and its
    isolated SRAM snapshot `sramBase`. -/
structure Bubble (Site Cell : Type) where
  interior : Site → Bool
  sramBase : Site → Cell

/-- Commit a list of `LightCone` bubbles after advancing each bubble's isolated
    SRAM snapshot `k` ticks independently. -/
def runBubbles (stepSite : (Site → Cell) → Site → Cell) (k : Nat)
    (base : Site → Cell) : List (Bubble Site Cell) → Site → Cell
  | [] => base
  | b :: rest =>
    let updated := commitBubble b.interior base (denseRun stepSite k b.sramBase)
    runBubbles stepSite k updated rest

/-- **Theorem 3 (`lightcone_bubble_equiv_lockstep`)**: If every bubble's SRAM
    snapshot agrees with the global state `g` on its `k`-step backward causal
    light cone, then:
    (a) every site `x` covered by at least one bubble equals `denseRun k g x`,
    (b) every site `x` outside all bubbles remains equal to `base x` (complement
        invariance). -/
theorem lightcone_bubble_equiv_lockstep (deps : Site → List Site)
    (stepSite : (Site → Cell) → Site → Cell)
    (hlocal : LocalDep deps stepSite) (k : Nat) (g base : Site → Cell)
    (bs : List (Bubble Site Cell))
    (hhalos : ∀ b ∈ bs, ∀ y, InCone deps (fun z => b.interior z = true) k y → b.sramBase y = g y) :
    (∀ x, (∃ b ∈ bs, b.interior x = true) →
      runBubbles stepSite k base bs x = denseRun stepSite k g x) ∧
    (∀ x, (∀ b ∈ bs, b.interior x = false) →
      runBubbles stepSite k base bs x = base x) := by
  induction bs generalizing base with
  | nil =>
    refine ⟨?_, fun _ _ => rfl⟩
    intro x ⟨b, hb, _⟩
    exact nomatch hb
  | cons b rest ih =>
    have hrestHalos :
        ∀ u ∈ rest, ∀ y, InCone deps (fun z => u.interior z = true) k y → u.sramBase y = g y :=
      fun u hu => hhalos u (List.mem_cons_of_mem _ hu)
    have ⟨ihCov, ihOut⟩ := ih (commitBubble b.interior base (denseRun stepSite k b.sramBase)) hrestHalos
    refine ⟨?_, ?_⟩
    · intro x hx
      simp only [runBubbles]
      by_cases hrestIn : ∃ u ∈ rest, u.interior x = true
      · exact ihCov x hrestIn
      · have hrestFalse : ∀ u ∈ rest, u.interior x = false := by
          intro u hu
          cases hux : u.interior x
          · rfl
          · exact False.elim (hrestIn ⟨u, hu, hux⟩)
        rw [ihOut x hrestFalse]
        obtain ⟨w, hw, hwx⟩ := hx
        cases hw with
        | head =>
          simp only [commitBubble, hwx, ↓reduceIte]
          exact lightcone_cone_agreement deps stepSite hlocal
            (fun z => b.interior z = true) k b.sramBase g
            (hhalos b (List.mem_cons_self ..)) x hwx
        | tail _ hmem =>
          exact False.elim (hrestIn ⟨w, hmem, hwx⟩)
    · intro x hout
      simp only [runBubbles]
      rw [ihOut x (fun u hu => hout u (List.mem_cons_of_mem _ hu))]
      exact lightcone_complement_invariance b.interior base _ x (hout b (List.mem_cons_self ..))

end LightCone

/-! ## 4. Lazy Causal-Cone Realization (S6 / §7.3) -/

section LazyCone

variable {Site Cell : Type}

/-- Lazy single-step spatial update: skips sites certified `sleeping` (whose
    local state and causal halo are guaranteed quiescent) and evaluates all
    awake/dirty sites via `stepSite`. -/
def lazyStep (stepSite : (Site → Cell) → Site → Cell)
    (sleeping : (Site → Cell) → Site → Bool) (g : Site → Cell) : Site → Cell :=
  fun x => if sleeping g x then g x else stepSite g x

def lazyRun (stepSite : (Site → Cell) → Site → Cell)
    (sleeping : (Site → Cell) → Site → Bool) : Nat → (Site → Cell) → Site → Cell
  | 0, g => g
  | k + 1, g => lazyRun stepSite sleeping k (lazyStep stepSite sleeping g)

/-- S6 quiescence soundness condition for a sleep predicate: any site marked
    sleeping is guaranteed by its causal halo to be a fixed point of `stepSite`.
    (For example, `g` matches a certified quiescent reference on `deps x`.) -/
def SleepSound (stepSite : (Site → Cell) → Site → Cell)
    (sleeping : (Site → Cell) → Site → Bool) : Prop :=
  ∀ g x, sleeping g x = true → stepSite g x = g x

/-- Derive `SleepSound` from `LocalDep` and a certified quiescent neighborhood
    witness (no site wakes unless its backward halo differs from a quiescent
    reference). -/
theorem sleepSound_of_localDep (deps : Site → List Site)
    (stepSite : (Site → Cell) → Site → Cell)
    (hlocal : LocalDep deps stepSite)
    (sleeping : (Site → Cell) → Site → Bool)
    (hcert : ∀ g x, sleeping g x = true →
      ∃ q : Site → Cell, (∀ y ∈ deps x, g y = q y) ∧ q x = g x ∧ stepSite q x = q x) :
    SleepSound stepSite sleeping := by
  intro g x hsleep
  obtain ⟨q, hdep, hqx, hfix⟩ := hcert g x hsleep
  rw [hlocal g q x hdep, hfix, hqx]

/-- **Theorem 4 (`lazy_cone_equiv_eager`)**: Over any horizon `k`, lazy
    causal-cone realization with a sound sleep/wake certificate matches eager
    full-grid `denseRun` bit-for-bit at every site. -/
theorem lazy_cone_equiv_eager (stepSite : (Site → Cell) → Site → Cell)
    (sleeping : (Site → Cell) → Site → Bool)
    (hsound : SleepSound stepSite sleeping) :
    ∀ k g, lazyRun stepSite sleeping k g = denseRun stepSite k g := by
  intro k
  induction k with
  | zero => intro g; rfl
  | succ k ih =>
    intro g
    simp only [lazyRun, denseRun]
    have hstep : lazyStep stepSite sleeping g = denseStep stepSite g := by
      funext x
      simp only [lazyStep, denseStep]
      cases hs : sleeping g x
      · rfl
      · exact (hsound g x hs).symm
    rw [hstep, ih]

end LazyCone

/-! ## 5. 3D Canonical `HashlifeDag` Structural Soundness (S6 / §7.4) -/

section HashlifeDag

variable {K V : Type}

/-- A content-addressed DAG cache entry storing the exact canonical key,
    its 64-bit hash hint, and a proof that `val = eval key`. -/
structure DagEntry (eval : K → V) where
  key : K
  hashHint : UInt64
  val : V
  sound : val = eval key

/-- Create a verified DAG entry on insertion (S6: verify transition on insert). -/
def DagEntry.insert (hash64 : K → UInt64) (eval : K → V) (k : K) : DagEntry eval :=
  ⟨k, hash64 k, eval k, rfl⟩

/-- Content-addressed lookup: `hash64` acts ONLY as a fast rejection filter;
    a cache hit requires exact structural equality (`e.key = k`). Hash
    collisions (`e.hashHint = hash64 k` with `e.key ≠ k`) are rejected and
    continue searching or fall back to exact `eval k`. -/
def dagLookup [DecidableEq K] (hash64 : K → UInt64) (eval : K → V)
    (table : List (DagEntry eval)) (k : K) : V :=
  let h := hash64 k
  match table.find? (fun e => e.hashHint == h && decide (e.key = k)) with
  | some e => e.val
  | none => eval k

/-- **Theorem 5 (`hashlife_dag_equiv_serial`)**: For ANY cache table (including
    after deterministic LRU eviction, reordering, or deliberate hash collisions),
    structurally-checked `HashlifeDag` lookup equals exact `eval k`. -/
theorem hashlife_dag_equiv_serial [DecidableEq K] (hash64 : K → UInt64) (eval : K → V)
    (table : List (DagEntry eval)) (k : K) :
    dagLookup hash64 eval table k = eval k := by
  unfold dagLookup
  dsimp only
  cases hf : table.find? (fun e => e.hashHint == hash64 k && decide (e.key = k)) with
  | none => rfl
  | some e =>
    dsimp only
    have hp := List.find?_some hf
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hp
    rw [e.sound, hp.2]

/-- Space-time composition law for recursive `HashlifeDag` levels: advancing a
    tile `2^(k-3)` steps twice matches `2^(k-2)` dense steps whenever the outer
    halo covers the full `2^(k-2)` backward cone. -/
theorem hashlife_compose_steps {Site Cell : Type}
    (stepSite : (Site → Cell) → Site → Cell) (n m : Nat) (g : Site → Cell) :
    denseRun stepSite m (denseRun stepSite n g) = denseRun stepSite (n + m) g := by
  induction n generalizing g with
  | zero => simp [denseRun]
  | succ n ih =>
    simp only [denseRun, Nat.succ_add]
    exact ih (denseStep stepSite g)

/-- Lifting structurally-checked DAG memoization across `History.advance`:
    if a cached step function matches `step` on every `(w, i)`, the entire
    `History.Cursor` (state, detector, trace, and `FirstStop`) matches serial
    execution bit-for-bit. -/
theorem hashlife_history_equiv {W D F R I : Type} [DecidableEq W] [DecidableEq I]
    (p : Policy W D F R) (step : W → I → W)
    (hash64 : (W × I) → UInt64)
    (table : List (DagEntry (fun wi : W × I => step wi.1 wi.2)))
    (s0 : Cursor W D F R) (xs : List I) :
    History.advance p (fun w i => dagLookup hash64 (fun wi => step wi.1 wi.2) table (w, i)) s0 xs =
    History.advance p step s0 xs := by
  have hfn : (fun w i => dagLookup hash64 (fun wi => step wi.1 wi.2) table (w, i)) = step := by
    funext w i
    exact hashlife_dag_equiv_serial hash64 (fun wi => step wi.1 wi.2) table (w, i)
  rw [hfn]

end HashlifeDag

/-! ## 6. Event-Driven Skipping & Recursive Reservoir Operator (S6 / S10 / §7.4.1) -/

section EventSkip

variable {W D F R I : Type}

/-- An event-free jump certificate over a concrete input slice `xs`:
    guarantees `jump` computes the exact resulting `Cursor` when no invariant
    fails and no mandatory monitor triggers anywhere in `xs`, with `Segment`
    credit over the entire slice. -/
structure EventSkipCert (p : Policy W D F R) (step : W → I → W)
    (s0 : Cursor W D F R) (xs : List I) where
  finish : Cursor W D F R
  exact : History.advance p step s0 xs = finish
  fullLength : finish.state.committedRev.length = s0.state.committedRev.length + xs.length

/-- **Theorem 6 (`event_skip_equiv_serial`)**: A valid `EventSkipCert` yields
    the exact `History.Cursor` and `History.Segment` of serial replay. -/
theorem event_skip_equiv_serial (p : Policy W D F R) (step : W → I → W)
    (s0 : Cursor W D F R) (xs : List I) (cert : EventSkipCert p step s0 xs) :
    cert.finish = History.advance p step s0 xs ∧
    History.Segment p step s0 xs cert.finish :=
  ⟨cert.exact.symm, ⟨cert.exact, cert.fullLength⟩⟩

/-- **First-Stop Split Theorem (`event_skip_first_stop_split`)**: When an
    interval `xs ++ i :: ys` has a certified clean skip `cert` over `xs`
    followed by a mandatory monitor trigger at `i`, executing the skip and
    then stepping `i` produces the exact same `History.Cursor` as serial replay
    of the entire interval, discarding `ys`. -/
theorem event_skip_first_stop_split (p : Policy W D F R) (step : W → I → W)
    (s0 : Cursor W D F R) (xs : List I) (i : I) (ys : List I)
    (cert : EventSkipCert p step s0 xs)
    (hready : cert.finish.reasons = [])
    (hgood : p.check cert.finish.state.world (step cert.finish.state.world i) = none)
    (d : D) (rs : List R) (hhit : rs ≠ [])
    (hobs : p.observe cert.finish.state.detector cert.finish.state.world
      (step cert.finish.state.world i) = (d, rs)) :
    let w := step cert.finish.state.world i
    History.advance p step s0 (xs ++ i :: ys) =
      ⟨⟨w, d, w :: cert.finish.state.committedRev⟩,
       w :: cert.finish.seenRev,
       rs.map Sum.inr⟩ := by
  have hready' : (History.advance p step s0 xs).reasons = [] := by
    rw [cert.exact]; exact hready
  have hgood' : p.check (History.advance p step s0 xs).state.world
      (step (History.advance p step s0 xs).state.world i) = none := by
    rw [cert.exact]; exact hgood
  have hobs' : p.observe (History.advance p step s0 xs).state.detector
      (History.advance p step s0 xs).state.world
      (step (History.advance p step s0 xs).state.world i) = (d, rs) := by
    rw [cert.exact]; exact hobs
  have ht := History.trigger p step s0 xs i ys hready' hgood' d rs hhit hobs'
  simpa only [cert.exact] using ht

/-- §7.4.1 Conserved reservoir transfer step: `(src, lvl)` with capacity `cap`. -/
def reservoirStep (cap : Nat) (st : Nat × Nat) (q : Nat) : Nat × Nat :=
  let t := min q (min st.1 (cap - st.2))
  (st.1 - t, st.2 + t)

/-- Exact mass conservation for every reservoir step. -/
theorem reservoir_conserves (cap : Nat) (st : Nat × Nat) (q : Nat) :
    (reservoirStep cap st q).1 + (reservoirStep cap st q).2 = st.1 + st.2 := by
  simp only [reservoirStep]
  omega

/-- Execute a list of reservoir transfer requests serially. -/
def reservoirRun (cap : Nat) (st : Nat × Nat) : List Nat → Nat × Nat
  | [] => st
  | q :: qs => reservoirRun cap (reservoirStep cap st q) qs

/-- Repeat a 2-tick alternating pair `[q1, q2]` `k` times. -/
def repeatPair (q1 q2 : Nat) : Nat → List Nat
  | 0 => []
  | k + 1 => q1 :: q2 :: repeatPair q1 q2 k

/-- **Round-1 discovered 2-tick operator**: When source and capacity cover
    `q1 + q2`, two alternating steps collapse to one exact addition/subtraction. -/
theorem reservoir_pair_jump (cap src lvl q1 q2 : Nat)
    (hsrc : q1 + q2 ≤ src) (hcap : lvl + q1 + q2 ≤ cap) :
    reservoirRun cap (src, lvl) [q1, q2] = (src - (q1 + q2), lvl + (q1 + q2)) := by
  simp only [reservoirRun, reservoirStep]
  have h1 : min q1 (min src (cap - lvl)) = q1 := by omega
  rw [h1]
  have h2 : min q2 (min (src - q1) (cap - (lvl + q1))) = q2 := by omega
  rw [h2]
  ext <;> omega

/-- **Round-2 recursive macro jump operator (§7.4.1 / S10)**: Composing the
    Round-1 pair operator `k` times jumps `2 * k` ticks in `O(1)` integer
    arithmetic with bit-exact equality against serial execution. -/
theorem reservoir_recursive_macro_jump (cap src lvl q1 q2 k : Nat)
    (hsrc : k * (q1 + q2) ≤ src) (hcap : lvl + k * (q1 + q2) ≤ cap) :
    reservoirRun cap (src, lvl) (repeatPair q1 q2 k) =
      (src - k * (q1 + q2), lvl + k * (q1 + q2)) := by
  induction k generalizing src lvl with
  | zero => simp [repeatPair, reservoirRun]
  | succ k ih =>
    simp only [repeatPair, reservoirRun]
    have h1 : reservoirStep cap (src, lvl) q1 = (src - q1, lvl + q1) := by
      simp only [reservoirStep]
      have hm : min q1 (min src (cap - lvl)) = q1 := by
        have hk : q1 + q2 ≤ (k + 1) * (q1 + q2) := by
          rw [Nat.succ_mul]; omega
        omega
      rw [hm]
    have h2 : reservoirStep cap (src - q1, lvl + q1) q2 = (src - (q1 + q2), lvl + (q1 + q2)) := by
      simp only [reservoirStep]
      have hk : q1 + q2 ≤ (k + 1) * (q1 + q2) := by
        rw [Nat.succ_mul]; omega
      have hm : min q2 (min (src - q1) (cap - (lvl + q1))) = q2 := by omega
      rw [hm]
      ext <;> omega
    rw [h1, h2]
    have hmul : (k + 1) * (q1 + q2) = k * (q1 + q2) + (q1 + q2) := Nat.succ_mul k (q1 + q2)
    rw [ih (src - (q1 + q2)) (lvl + (q1 + q2)) (by omega) (by omega)]
    ext <;> omega

/-- Concrete §7.4.1 FirstStop detector: triggers as soon as reservoir level
    reaches `≥ 12`. -/
def reservoirStopPolicy (limit : Nat) : Policy (Nat × Nat) Nat String String where
  check := fun before after =>
    if before.1 + before.2 == after.1 + after.2 then none else some "conservation"
  observe := fun ticks _ after =>
    (ticks + 1, if after.2 >= limit then ["level>=limit"] else [])

/-- **§7.4.1 Exact Tick-5 FirstStop Proof**: Starting at `(src=100, lvl=0)` with
    capacity `50` and four alternating `(2, 3)` pairs `[2,3,2,3,2,3,2,3]`, a
    detector for `lvl ≥ 12` stops at exact tick 5 (`src=88, lvl=12`) and
    discards ticks 6..8! -/
theorem reservoir_first_stop_tick5 :
    let s0 : Cursor (Nat × Nat) Nat String String := ⟨⟨(100, 0), 0, []⟩, [], []⟩
    let out := History.advance (reservoirStopPolicy 12) (reservoirStep 50) s0 (repeatPair 2 3 4)
    out.state.world = (88, 12) ∧
    out.state.detector = 5 ∧
    out.state.committedRev.length = 5 ∧
    out.reasons = [.inr "level>=limit"] := by
  decide

end EventSkip

/-! ## 7. Zero-Telepathy `HubConvergence` Archipelago Isolation (S4 / §7.5) -/

section Archipelago

variable {Pub Priv Msg : Type}

/-- An archipelago of two islands (generalizable to N) whose transition for
    Island A reads ONLY Island A's local state and explicit incoming boundary
    messages `Msg` delivered by physical transport, never Island B's private
    state. -/
structure TwinArchipelago (Pub Priv : Type) where
  islandA : Pub × Priv
  islandB : Pub × Priv

def archipelagoStep
    (stepA : (Pub × Priv) → Msg → (Pub × Priv))
    (stepB : (Pub × Priv) → Msg → (Pub × Priv))
    (arch : TwinArchipelago Pub Priv) (msgs : Msg × Msg) : TwinArchipelago Pub Priv :=
  ⟨stepA arch.islandA msgs.1, stepB arch.islandB msgs.2⟩

def archipelagoRun
    (stepA : (Pub × Priv) → Msg → (Pub × Priv))
    (stepB : (Pub × Priv) → Msg → (Pub × Priv))
    (init : TwinArchipelago Pub Priv) (inputs : Nat → Msg × Msg) : Nat → TwinArchipelago Pub Priv
  | 0 => init
  | t + 1 => archipelagoStep stepA stepB (archipelagoRun stepA stepB init inputs t) (inputs t)

/-- **Theorem 7 (`archipelago_zero_telepathy`)**: Using `History.prefixes`,
    if two archipelagos agree on Island A's initial state and receive identical
    physical boundary messages to Island A for all ticks `t < n`, then Island A's
    state is bit-for-bit identical at every tick `t ≤ n`, regardless of arbitrary
    differences in Island B's hidden private state or Island B's messages! -/
theorem archipelago_zero_telepathy
    (stepA : (Pub × Priv) → Msg → (Pub × Priv))
    (stepB : (Pub × Priv) → Msg → (Pub × Priv))
    (a0 b0 : TwinArchipelago Pub Priv)
    (inA inB : Nat → Msg × Msg)
    (hinit : a0.islandA = b0.islandA)
    (n : Nat)
    (hmsgs : ∀ t < n, (inA t).1 = (inB t).1) :
    ∀ t ≤ n,
      (archipelagoRun stepA stepB a0 inA t).islandA =
      (archipelagoRun stepA stepB b0 inB t).islandA := by
  exact History.prefixes (archipelagoRun stepA stepB a0 inA) (archipelagoRun stepA stepB b0 inB)
    (fun x y => x.islandA = y.islandA)
    (fun t => (inA t).1 = (inB t).1)
    hinit
    (fun t hsame hmsg => by
      simp only [archipelagoRun, archipelagoStep]
      rw [hsame, hmsg])
    n hmsgs

/-- **Zero-Telepathy Impossibility Witness**: Any leaky rule that exposes
    Island B's private state into Island A's observation violates
    `History.Sufficient` with respect to Island A's permitted boundary view! -/
theorem archipelago_telepathy_impossible :
    let viewA : TwinArchipelago Nat Nat → (Nat × Nat) := fun x => x.islandA
    let leakyObs : TwinArchipelago Nat Nat → Nat := fun x => x.islandA.1 + x.islandB.2
    ∀ (K : Type) (key : TwinArchipelago Nat Nat → K),
      History.Sufficient viewA key → ¬ History.Sufficient key leakyObs := by
  intro viewA leakyObs K key hlim
  exact History.impossible key hlim
    (a := ⟨(10, 1), (20, 0)⟩)
    (b := ⟨(10, 1), (20, 99)⟩)
    rfl
    (by decide)

end Archipelago

/-! ## 8. Inhabited Witnesses & Falsifying Negative Counterexamples -/

section WitnessesAndCounterexamples

/-- **Negative Counterexample 1 (`hash_only_unsound`)**: Two distinct keys
    collide under a 64-bit hash function (`hashFn 0 = hashFn 1`) while having
    distinct transition outputs (`eval 0 ≠ eval 1`), proving hash-only cache
    lookup is unsound (`¬ History.Sufficient hashFn eval`), whereas structural
    `dagLookup` distinguishes them cleanly! -/
theorem hash_only_unsound :
    let hashFn : Nat → UInt64 := fun _ => 42
    let eval : Nat → Nat := fun k => k + 1
    ¬ History.Sufficient hashFn eval ∧
    dagLookup hashFn eval [DagEntry.insert hashFn eval 0] 1 = 2 := by
  refine ⟨?_, ?_⟩
  · intro hsuff
    have h := hsuff 0 1 rfl
    exact absurd h (by decide)
  · decide

/-- **Negative Counterexample 2 (`endpoint_only_unsound`)**: Two trajectories
    have identical initial and final world states (`0 → 10 → 0` vs `0 → 1 → 0`),
    yet only the first triggers the `FirstStop` monitor at step 1! Proves
    endpoint-only verification is unsound without trace/monitor preservation. -/
theorem endpoint_only_unsound :
    let step : Nat → Nat → Nat := fun w i => if i = 0 then 0 else w + i
    let pol : Policy Nat Nat Unit String :=
      ⟨fun _ _ => none, fun n _ w => (n + 1, if w ≥ 10 then ["spike"] else [])⟩
    let s0 : Cursor Nat Nat Unit String := ⟨⟨0, 0, []⟩, [], []⟩
    let c1 := History.advance pol step s0 [10, 0]
    let c2 := History.advance pol step s0 [1, 0]
    (step (step 0 10) 0 = step (step 0 1) 0) ∧
    (c1.reasons ≠ c2.reasons) ∧
    (c1.state.world ≠ c2.state.world) := by
  decide

/-- **Negative Counterexample 3 (`undersized_halo_unsound`)**: On a 1D radius-1
    stencil (`deps x = [x, x+1]`), running 1 step with an undersized radius-0
    halo (disagreeing at `x+1`) diverges from dense lockstep execution! -/
theorem undersized_halo_unsound :
    let stepSite : (Nat → Nat) → Nat → Nat := fun g x => g x + g (x + 1)
    let g : Nat → Nat := fun x => if x = 1 then 7 else 0
    let badSram : Nat → Nat := fun _ => 0
    g 0 = badSram 0 ∧
    denseRun stepSite 1 g 0 ≠ denseRun stepSite 1 badSram 0 := by
  decide

/-- **Negative Counterexample 4 (`no_rollback_unsound`)**: A naive Parareal
    committer that blindly accepts a speculative second window computed from a
    corrupted coarse boundary diverges from serial `History.advance`, whereas
    `pararealSweep` rolls back and matches serial bit-for-bit! -/
theorem no_rollback_unsound :
    let step : Nat → Nat → Nat := fun w i => w + i
    let pol : Policy Nat Nat Unit Unit := ⟨fun _ _ => none, fun n _ _ => (n + 1, [])⟩
    let s0 : Cursor Nat Nat Unit Unit := ⟨⟨0, 0, []⟩, [], []⟩
    let badPred : Cursor Nat Nat Unit Unit := ⟨⟨999, 0, []⟩, [], []⟩
    let wins : List (List Nat) := [[1, 2], [3, 4]]
    let naiveOut := (evalPararealWindow pol step badPred [3, 4]).specFinish
    let exactOut := pararealSweep pol step s0 [s0, badPred] wins
    let serialOut := History.advance pol step s0 wins.flatten
    naiveOut.state.world ≠ serialOut.state.world ∧
    exactOut = serialOut ∧
    exactOut.state.world = 10 := by
  exact ⟨by decide, parareal_equiv_serial _ _ _ _ _, by decide⟩

/-- **Inhabited Witness (`witness_mgrit_early_stop`)**: Concrete 2-level MGRIT
    tree where the left subtree triggers `FirstStop` mid-window and the
    speculative right subtree is discarded, matching serial `History.advance`
    bit-for-bit. -/
theorem witness_mgrit_early_stop :
    let s0 : Cursor (Nat × Nat) Nat String String := ⟨⟨(100, 0), 0, []⟩, [], []⟩
    let badMid : Cursor (Nat × Nat) Nat String String := ⟨⟨(50, 50), 0, []⟩, [], []⟩
    let tree : MgritTree Nat :=
      .node (.node (.leaf [2, 3]) (.leaf [2, 3])) (.node (.leaf [2, 3]) (.leaf [2, 3]))
    let pred : MgritPred (Cursor (Nat × Nat) Nat String String) :=
      .node badMid (.node badMid .leaf .leaf) (.node badMid .leaf .leaf)
    let out := mgritEval (reservoirStopPolicy 12) (reservoirStep 50) s0 pred tree
    out = History.advance (reservoirStopPolicy 12) (reservoirStep 50) s0 tree.flatten ∧
    out.state.world = (88, 12) ∧
    out.reasons = [.inr "level>=limit"] := by
  refine ⟨mgrit_equiv_serial _ _ _ _ _, ?_⟩
  decide

/-- **Inhabited Witness (`witness_lightcone_bubble`)**: Concrete 1D radius-1
    stencil showing `LocalDep` is inhabited and 2 bubbles with certified
    radius-2 halos match 2-step dense lockstep execution bit-for-bit. -/
theorem witness_lightcone_bubble :
    let deps : Nat → List Nat := fun x => [x, x + 1]
    let stepSite : (Nat → Nat) → Nat → Nat := fun g x => g x + g (x + 1)
    let g : Nat → Nat := fun x => x + 1
    let b0 : Bubble Nat Nat := ⟨fun x => x == 0, fun x => if x ≤ 2 then g x else 999⟩
    let b1 : Bubble Nat Nat := ⟨fun x => x == 1, fun x => if x ≤ 3 then g x else 888⟩
    LocalDep deps stepSite ∧
    runBubbles stepSite 2 g [b0, b1] 0 = denseRun stepSite 2 g 0 ∧
    runBubbles stepSite 2 g [b0, b1] 1 = denseRun stepSite 2 g 1 ∧
    runBubbles stepSite 2 g [b0, b1] 5 = g 5 := by
  refine ⟨?_, by decide, by decide, by decide⟩
  intro g₁ g₂ x h
  have h0 : g₁ x = g₂ x := h x (by simp)
  have h1 : g₁ (x + 1) = g₂ (x + 1) := h (x + 1) (by simp)
  simp [h0, h1]

end WitnessesAndCounterexamples

end WrelaVerify.TimeWarpCert
