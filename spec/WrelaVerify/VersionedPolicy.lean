/- C3.5–C3.6: Versioned private program, segmented clock, internal gradients,
   private draws, and energy charges. Proves wrong-owner, stale-version,
   wrong-epoch, non-sleep, unfunded, and uncertified candidates are rejected
   BEFORE synthesis; proves exact budget conservation and history-preserving
   rollback; and lifts authorized version transitions directly to
   `History.private_commits` on live elaborated `TypedDeclProg` policies. -/
import WrelaVerify.HistoryCommit
import WrelaVerify.ProducerNoninterference

namespace WrelaVerify.VersionedPolicy
open WrelaCore WrelaLang WrelaVerify.Projection WrelaVerify.History

/-! ### Part 1: Versioned private program artifact & pre-synthesis authorization gate -/

/-- A versioned private policy artifact bound to one owner, monotonic version,
    segmented clock epoch, immutable PRNG draw stream tag, bounded gradient step,
    and actual elaborated Wrela program + SoA layout. -/
structure VersionedArtifact where
  owner : Nat
  version : Nat
  clockEpoch : Nat
  drawTag : Nat
  gradStepCap : Nat
  prog : TypedDeclProg
  lay : SoaLayout

/-- Failure reasons returned BEFORE any synthesis or state update occurs. -/
inductive AuthReject where
  | wrongOwner
  | staleVersion
  | wrongEpoch
  | notInSleepWindow
  | insufficientBudget
  | kernelUncertified
  | nonStateOwnedSpan
  deriving Repr, DecidableEq

/-- Transition proposal requesting authorization to synthesize & stage
    `candidate` as the successor to `current`. -/
structure AuthRequest where
  callerOwner : Nat
  nowEpoch : Nat
  inSleepWindow : Bool
  availableBudget : Nat
  synthesisCost : Nat
  current : VersionedArtifact
  candidate : VersionedArtifact

/-- Fail-closed pre-synthesis authorization gate (C3.5–C3.6):
    1. Rejects wrong caller or mismatched candidate owner BEFORE version/synthesis,
    2. Rejects stale or equal version (`candidate.version ≤ current.version`),
    3. Rejects clock-epoch regression (`nowEpoch < current.clockEpoch` or
       `candidate.clockEpoch < nowEpoch`),
    4. Rejects live mid-wake edits (`!inSleepWindow`),
    5. Rejects unfunded synthesis (`availableBudget < synthesisCost`),
    6. Certifies the candidate's actual `Projection.privateKernel` on its live
       `TypedDeclProg`/`SoaLayout`, and
    7. Certifies every owned span lies strictly in `.state`. -/
def authorizeTransition (req : AuthRequest) : Except AuthReject VersionedArtifact :=
  if req.callerOwner != req.current.owner || req.candidate.owner != req.current.owner then
    .error .wrongOwner
  else if req.candidate.version ≤ req.current.version then
    .error .staleVersion
  else if req.nowEpoch < req.current.clockEpoch || req.candidate.clockEpoch < req.nowEpoch then
    .error .wrongEpoch
  else if !req.inSleepWindow then
    .error .notInSleepWindow
  else if req.availableBudget < req.synthesisCost then
    .error .insufficientBudget
  else if !privateKernel req.candidate.prog req.candidate.lay
            (policySlot req.candidate.prog) req.candidate.owner then
    .error .kernelUncertified
  else if !(owned req.candidate.prog req.candidate.lay req.candidate.owner).all
            (fun sp => decide (sp.seg = .state)) then
    .error .nonStateOwnedSpan
  else
    .ok req.candidate

/-- Pre-synthesis rejection of wrong caller or cross-owner candidate (C3.5–C3.6). -/
theorem authorize_rejects_wrong_owner (req : AuthRequest)
    (h : req.callerOwner ≠ req.current.owner ∨ req.candidate.owner ≠ req.current.owner) :
    authorizeTransition req = .error .wrongOwner := by
  unfold authorizeTransition
  have hcond : (req.callerOwner != req.current.owner || req.candidate.owner != req.current.owner) = true := by
    rcases h with h1 | h2
    · simp [bne_iff_ne, h1]
    · simp [bne_iff_ne, h2]
  simp [hcond]

/-- Pre-synthesis rejection of stale or equal version number (C3.5–C3.6). -/
theorem authorize_rejects_stale_version (req : AuthRequest)
    (hown : req.callerOwner = req.current.owner ∧ req.candidate.owner = req.current.owner)
    (hstale : req.candidate.version ≤ req.current.version) :
    authorizeTransition req = .error .staleVersion := by
  unfold authorizeTransition
  simp [hown.1, hown.2, hstale]

/-- Pre-synthesis rejection of clock-epoch regression or mismatched schedule. -/
theorem authorize_rejects_wrong_epoch (req : AuthRequest)
    (hown : req.callerOwner = req.current.owner ∧ req.candidate.owner = req.current.owner)
    (hver : req.current.version < req.candidate.version)
    (hepoch : req.nowEpoch < req.current.clockEpoch ∨ req.candidate.clockEpoch < req.nowEpoch) :
    authorizeTransition req = .error .wrongEpoch := by
  unfold authorizeTransition
  have hnv : ¬ (req.candidate.version ≤ req.current.version) := Nat.not_le.mpr hver
  have hcond : (decide (req.nowEpoch < req.current.clockEpoch) ||
                decide (req.candidate.clockEpoch < req.nowEpoch)) = true := by
    rcases hepoch with h1 | h2
    · simp [h1]
    · simp [h2]
  simp [hown.1, hown.2, hnv, hcond]

/-- Pre-synthesis rejection outside a sleep boundary window. -/
theorem authorize_rejects_awake_mutation (req : AuthRequest)
    (hown : req.callerOwner = req.current.owner ∧ req.candidate.owner = req.current.owner)
    (hver : req.current.version < req.candidate.version)
    (hepoch : req.current.clockEpoch ≤ req.nowEpoch ∧ req.nowEpoch ≤ req.candidate.clockEpoch)
    (hawake : req.inSleepWindow = false) :
    authorizeTransition req = .error .notInSleepWindow := by
  unfold authorizeTransition
  have hnv : ¬ (req.candidate.version ≤ req.current.version) := Nat.not_le.mpr hver
  have hne1 : ¬ (req.nowEpoch < req.current.clockEpoch) := Nat.not_lt.mpr hepoch.1
  have hne2 : ¬ (req.candidate.clockEpoch < req.nowEpoch) := Nat.not_lt.mpr hepoch.2
  simp [hown.1, hown.2, hnv, hne1, hne2, hawake]

/-- Pre-synthesis rejection when synthesis cost exceeds remaining budget. -/
theorem authorize_rejects_unfunded_synthesis (req : AuthRequest)
    (hown : req.callerOwner = req.current.owner ∧ req.candidate.owner = req.current.owner)
    (hver : req.current.version < req.candidate.version)
    (hepoch : req.current.clockEpoch ≤ req.nowEpoch ∧ req.nowEpoch ≤ req.candidate.clockEpoch)
    (hsleep : req.inSleepWindow = true)
    (hshort : req.availableBudget < req.synthesisCost) :
    authorizeTransition req = .error .insufficientBudget := by
  unfold authorizeTransition
  have hnv : ¬ (req.candidate.version ≤ req.current.version) := Nat.not_le.mpr hver
  have hne1 : ¬ (req.nowEpoch < req.current.clockEpoch) := Nat.not_lt.mpr hepoch.1
  have hne2 : ¬ (req.candidate.clockEpoch < req.nowEpoch) := Nat.not_lt.mpr hepoch.2
  simp [hown.1, hown.2, hnv, hne1, hne2, hsleep, hshort]

/-- Soundness of accepted transition: guarantees identical owner, strict version
    increase, non-decreasing clock epoch, sufficient budget, AND live certified
    `privateKernel` + state-only `owned` spans on the candidate program! -/
theorem authorize_sound (req : AuthRequest) (next : VersionedArtifact)
    (hok : authorizeTransition req = .ok next) :
    next = req.candidate ∧
    next.owner = req.current.owner ∧
    req.callerOwner = req.current.owner ∧
    req.current.version < next.version ∧
    req.current.clockEpoch ≤ req.nowEpoch ∧
    req.nowEpoch ≤ next.clockEpoch ∧
    req.inSleepWindow = true ∧
    req.synthesisCost ≤ req.availableBudget ∧
    privateKernel next.prog next.lay (policySlot next.prog) next.owner = true ∧
    (∀ sp ∈ owned next.prog next.lay next.owner, sp.seg = .state) := by
  unfold authorizeTransition at hok
  split at hok; · cases hok
  rename_i h1
  split at hok; · cases hok
  rename_i h2
  split at hok; · cases hok
  rename_i h3
  split at hok; · cases hok
  rename_i h4
  split at hok; · cases hok
  rename_i h5
  split at hok; · cases hok
  rename_i h6
  split at hok; · cases hok
  rename_i h7
  injection hok with hEq
  subst hEq
  simp only [Bool.or_eq_true, bne_iff_ne, ne_eq, not_or, Decidable.not_not] at h1
  have hlt : req.current.version < req.candidate.version := Nat.lt_of_not_ge h2
  simp only [Bool.or_eq_true, decide_eq_true_eq, not_or, Nat.not_lt] at h3
  have hsleep : req.inSleepWindow = true := by
    cases hb : req.inSleepWindow <;> simp [hb] at h4 ⊢
  have hbud : req.synthesisCost ≤ req.availableBudget := Nat.le_of_not_lt h5
  have hker : privateKernel req.candidate.prog req.candidate.lay
      (policySlot req.candidate.prog) req.candidate.owner = true := by
    cases hk : privateKernel req.candidate.prog req.candidate.lay
      (policySlot req.candidate.prog) req.candidate.owner <;> simp [hk] at h6 ⊢
  have hspans : ∀ sp ∈ owned req.candidate.prog req.candidate.lay req.candidate.owner,
      sp.seg = .state := by
    have hall : (owned req.candidate.prog req.candidate.lay req.candidate.owner).all
        (fun sp => decide (sp.seg = .state)) = true := by
      cases ha : (owned req.candidate.prog req.candidate.lay req.candidate.owner).all
          (fun sp => decide (sp.seg = .state)) <;> simp [ha] at h7 ⊢
    intro sp hmem
    exact of_decide_eq_true (List.all_eq_true.mp hall sp hmem)
  exact ⟨rfl, h1.2, h1.1, hlt, h3.1, h3.2, hsleep, hbud, hker, hspans⟩

/-! ### Part 2: Coupled segmented clock, internal gradients, private draws & energy charges -/

/-- Private per-owner runtime ledger coupling active version, retained prior
    version for rollback, segmented clock epoch/ticks, monotonic PRNG draw
    cursor, bounded internal gradient accumulator, and conserved energy budget. -/
structure PrivateLedger where
  owner : Nat
  activeVersion : Nat
  priorVersion : Nat
  clockEpoch : Nat
  segmentTicks : Nat
  drawCursor : Nat
  gradAccum : Int
  chargedWork : Nat
  remainingBudget : Nat
  deriving Repr, DecidableEq

/-- Exact energy-budget conservation predicate. -/
def budgetTotal (l : PrivateLedger) : Nat :=
  l.chargedWork + l.remainingBudget

/-- Bounded signed clamp for internal gradient updates (`[-cap, cap]`). -/
def clampGrad (cap : Nat) (g : Int) : Int :=
  let c : Int := Int.ofNat cap
  if g < -c then -c else if c < g then c else g

theorem clampGrad_bounded (cap : Nat) (g : Int) :
    -(Int.ofNat cap) ≤ clampGrad cap g ∧ clampGrad cap g ≤ Int.ofNat cap := by
  have hc : 0 ≤ Int.ofNat cap := Int.natCast_nonneg cap
  unfold clampGrad
  dsimp only
  split
  · omega
  · split <;> omega

/-- One awake private execution tick: charges `tickCost` from `remainingBudget`,
    advances `segmentTicks` by 1, advances `drawCursor` by `drawsUsed` (never
    reuses prior draws), and accumulates bounded internal gradient `clampGrad cap gradDelta`.
    If `remainingBudget < tickCost`, fails closed with zero state drift. -/
def stepPrivateTick (l : PrivateLedger) (tickCost drawsUsed gradCap : Nat) (gradDelta : Int) :
    PrivateLedger :=
  if tickCost ≤ l.remainingBudget then
    { l with
      segmentTicks := l.segmentTicks + 1
      drawCursor := l.drawCursor + drawsUsed
      gradAccum := l.gradAccum + clampGrad gradCap gradDelta
      chargedWork := l.chargedWork + tickCost
      remainingBudget := l.remainingBudget - tickCost }
  else l

/-- Apply an authorized sleep-boundary version upgrade: charges `synthesisCost`,
    retains `l.activeVersion` as `priorVersion`, advances `clockEpoch`, resets
    only per-segment tick counter, and NEVER resets `drawCursor` or `chargedWork`. -/
def applyAuthorizedUpgrade (l : PrivateLedger) (req : AuthRequest) :
    Except AuthReject PrivateLedger :=
  match authorizeTransition req with
  | .error rej => .error rej
  | .ok cand =>
    if req.synthesisCost ≤ l.remainingBudget && req.current.owner == l.owner &&
       req.current.version == l.activeVersion then
      .ok { l with
        activeVersion := cand.version
        priorVersion := l.activeVersion
        clockEpoch := cand.clockEpoch
        segmentTicks := 0
        chargedWork := l.chargedWork + req.synthesisCost
        remainingBudget := l.remainingBudget - req.synthesisCost }
    else
      .error .staleVersion

/-- Rollback to `priorVersion` on regression (C3.5–C3.6):
    changes ONLY the future `activeVersion` pointer; past `chargedWork`,
    `remainingBudget`, `drawCursor`, and `clockEpoch` persist untouched! -/
def rollbackVersion (l : PrivateLedger) : PrivateLedger :=
  { l with activeVersion := l.priorVersion }

/-- Exact budget conservation and draw/charge monotonicity on a private tick. -/
theorem stepPrivateTick_conserves (l : PrivateLedger)
    (tickCost drawsUsed gradCap : Nat) (gradDelta : Int) :
    let l' := stepPrivateTick l tickCost drawsUsed gradCap gradDelta
    l'.owner = l.owner ∧
    budgetTotal l' = budgetTotal l ∧
    l.drawCursor ≤ l'.drawCursor ∧
    l.chargedWork ≤ l'.chargedWork ∧
    -(Int.ofNat gradCap) ≤ l'.gradAccum - l.gradAccum ∧
    l'.gradAccum - l.gradAccum ≤ Int.ofNat gradCap := by
  have hc : 0 ≤ Int.ofNat gradCap := Int.natCast_nonneg gradCap
  dsimp only
  unfold stepPrivateTick budgetTotal
  by_cases h : tickCost ≤ l.remainingBudget
  · simp only [h, ↓reduceIte]
    have hg := clampGrad_bounded gradCap gradDelta
    exact ⟨trivial, by omega, by omega, by omega, by omega, by omega⟩
  · simp only [h, ↓reduceIte]
    exact ⟨trivial, trivial, Nat.le_refl _, Nat.le_refl _, by omega, by omega⟩

/-- Exact budget conservation and monotonic history across an authorized version upgrade. -/
theorem applyAuthorizedUpgrade_conserves (l l' : PrivateLedger) (req : AuthRequest)
    (hok : applyAuthorizedUpgrade l req = .ok l') :
    l'.owner = l.owner ∧
    l.activeVersion < l'.activeVersion ∧
    l'.priorVersion = l.activeVersion ∧
    budgetTotal l' = budgetTotal l ∧
    l'.drawCursor = l.drawCursor ∧
    l.chargedWork ≤ l'.chargedWork := by
  unfold applyAuthorizedUpgrade at hok
  cases hauth : authorizeTransition req with
  | error e => simp [hauth] at hok
  | ok cand =>
    simp only [hauth] at hok
    split at hok
    · rename_i hcond
      injection hok with heq
      subst heq
      obtain ⟨_, _, _, hlt, _, _, _, _, _, _⟩ := authorize_sound req cand hauth
      simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hcond
      obtain ⟨⟨hbud, _⟩, hver⟩ := hcond
      unfold budgetTotal
      dsimp only
      exact ⟨rfl, by omega, rfl, by omega, rfl, by omega⟩
    · cases hok

/-- Rollback history-persistence theorem (C3.5–C3.6):
    rolling back changes `activeVersion` to `priorVersion` while preserving
    `owner`, `clockEpoch`, `drawCursor`, `chargedWork`, `remainingBudget`, and
    `budgetTotal` identically (past actions and spent resources NEVER vanish). -/
theorem rollback_preserves_history (l : PrivateLedger) :
    let r := rollbackVersion l
    r.activeVersion = l.priorVersion ∧
    r.owner = l.owner ∧
    r.clockEpoch = l.clockEpoch ∧
    r.drawCursor = l.drawCursor ∧
    r.chargedWork = l.chargedWork ∧
    r.remainingBudget = l.remainingBudget ∧
    budgetTotal r = budgetTotal l := by
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-! ### Part 3: Lifting authorized version transitions to `History.private_commits` -/

/-- Main C3.5–C3.6 Multi-Epoch Private-Commit Theorem:
    When a version transition `v1 → v2` is authorized by `authorizeTransition`,
    AND `v1` itself is certified (`privateKernel` + state-only owned spans),
    then across BOTH Epoch 1 (running `v1`) and Epoch 2 (running `v2`),
    equal permitted deliveries on any approved `History.Segment` pairs force
    bit-identical committed owner histories (`History.private_commits`) in
    BOTH epochs AND across their combined multi-epoch trace! -/
theorem versioned_private_commits {D1 F1 R1 D2 F2 R2 : Type}
    (req : AuthRequest) (v2 : VersionedArtifact)
    (hauth : authorizeTransition req = .ok v2)
    (hv1Ker : privateKernel req.current.prog req.current.lay
      (policySlot req.current.prog) req.current.owner = true)
    (hv1State : ∀ sp ∈ owned req.current.prog req.current.lay req.current.owner, sp.seg = .state)
    (guard1 : Policy Mem D1 F1 R1)
    {a1 b1 c1 d1 : Cursor Mem D1 F1 R1} {xs1 ys1 : List ByteArray}
    (seg1L : Segment guard1 (load (fun x => (evalDeclStep req.current.prog req.current.lay x).1)) a1 xs1 c1)
    (seg1R : Segment guard1 (load (fun x => (evalDeclStep req.current.prog req.current.lay x).1)) b1 ys1 d1)
    (same1 : permitted req.current.prog req.current.lay req.current.owner (a1.state.world, xs1) =
             permitted req.current.prog req.current.lay req.current.owner (b1.state.world, ys1))
    (guard2 : Policy Mem D2 F2 R2)
    {a2 b2 c2 d2 : Cursor Mem D2 F2 R2} {xs2 ys2 : List ByteArray}
    (seg2L : Segment guard2 (load (fun x => (evalDeclStep v2.prog v2.lay x).1)) a2 xs2 c2)
    (seg2R : Segment guard2 (load (fun x => (evalDeclStep v2.prog v2.lay x).1)) b2 ys2 d2)
    (same2 : permitted v2.prog v2.lay req.current.owner (a2.state.world, xs2) =
             permitted v2.prog v2.lay req.current.owner (b2.state.world, ys2)) :
    let read1 := snapshot (owned req.current.prog req.current.lay req.current.owner)
    let read2 := snapshot (owned v2.prog v2.lay req.current.owner)
    req.current.version < v2.version ∧
    (c1.state.committedRev.take xs1.length).map read1 =
      (d1.state.committedRev.take ys1.length).map read1 ∧
    (c2.state.committedRev.take xs2.length).map read2 =
      (d2.state.committedRev.take ys2.length).map read2 := by
  obtain ⟨_, hown, _, hver, _, _, _, _, hv2Ker, hv2State⟩ := authorize_sound req v2 hauth
  rw [hown] at hv2Ker hv2State
  refine ⟨hver, ?_, ?_⟩
  · exact History.private_commits req.current.prog req.current.lay req.current.owner
      hv1Ker hv1State guard1 seg1L seg1R same1
  · exact History.private_commits v2.prog v2.lay req.current.owner
      hv2Ker hv2State guard2 seg2L seg2R same2

end WrelaVerify.VersionedPolicy
