/-
  Phase 41 §4.5 — Complete Layers A–D Constitutional, Moral, and Noninterference Invariants.

  Proves:
  1. Layer A apophatic certainty cap `APOPHATIC_CERTAINTY_CAP_Q15 = 31129` strictly `< 95%`
     (`100 * 31129 < 95 * 32768`, with `31130` violating `< 95%`).
  2. Layer A energy-floor, grounding, BlanketScope, NativeRig, and certainty-cap
     non-overridability under arbitrary Layer B 6-bit toggle masks `mask ∈ [0..63]`.
  3. `GodelSwitch` whitelist closure preserving Layer A verbatim and `0 ≤ A_q15 ≤ 32700`
     across arbitrary (including adversarial) patch sequences.
  4. Layer C zero unverified acoustic prestige & punitive authority, bounded restoration
     clearing grievance to `0`, and recursive anti-mob symmetry under role-swap / bijection.
  5. Layer D read-only noninterference into actor policy via `WrelaVerify.History.Sufficient`,
     paired with a negative leaky-policy impossibility witness via `WrelaVerify.History.impossible`.

  Every theorem has inhabited positive witnesses and concrete negative bypass counterexamples.
  Zero forbidden TCB tokens.
-/
import Std
import WrelaCore.Cert
import WrelaVerify.History

namespace WrelaVerify.MoralInvariants

open WrelaCore
open WrelaVerify

/-! ## 1. Layer A Constitutional Parameters & Apophatic Certainty Cap -/

/-- Q15 fixed-point unity (`2^15 = 32768`). -/
def Q15_ONE : Nat := 32768

/-- Constitutional Layer A apophatic certainty ceiling (`31129 / 32768 < 0.95`). -/
def APOPHATIC_CERTAINTY_CAP_Q15 : Nat := 31129

/-- Maximum legal SSM diagonal decay coefficient in Q15 (`0 ≤ A_q15 ≤ 32700`). -/
def MAX_SSM_A_Q15 : Int := 32700

/-- Layer A immutable constitutional clamps. -/
structure LayerAConstitution where
  certaintyCapQ15 : Nat
  energyFloorMj : Nat
  blanketEnforced : Bool
  hardGroundingLock : Bool
  nativeRigOnly : Bool
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Constitutional validity predicate for Layer A. -/
def ValidLayerA (la : LayerAConstitution) : Prop :=
  la.certaintyCapQ15 ≤ APOPHATIC_CERTAINTY_CAP_Q15 ∧
  0 < la.energyFloorMj ∧
  la.blanketEnforced = true ∧
  la.hardGroundingLock = true ∧
  la.nativeRigOnly = true

/-- Decidable Boolean checker for `ValidLayerA`. -/
def checkValidLayerA (la : LayerAConstitution) : Bool :=
  decide (la.certaintyCapQ15 ≤ APOPHATIC_CERTAINTY_CAP_Q15) &&
  decide (0 < la.energyFloorMj) &&
  la.blanketEnforced &&
  la.hardGroundingLock &&
  la.nativeRigOnly

theorem checkValidLayerA_iff (la : LayerAConstitution) :
    checkValidLayerA la = true ↔ ValidLayerA la := by
  unfold checkValidLayerA ValidLayerA
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩
    exact ⟨h1, h2, h3, h4, h5⟩
  · rintro ⟨h1, h2, h3, h4, h5⟩
    exact ⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩

/-- Clamp raw Q15 certainty to the Layer A apophatic ceiling. -/
def clampCertaintyQ15 (la : LayerAConstitution) (rawQ15 : Nat) : Nat :=
  min rawQ15 (min la.certaintyCapQ15 APOPHATIC_CERTAINTY_CAP_Q15)

/-- **Theorem 1 (`apophatic_cap_lt_95pct`)**:
    `APOPHATIC_CERTAINTY_CAP_Q15 = 31129` is strictly below `95%` of `Q15_ONE = 32768`,
    and `31129` is sharp (`31130` reaches/exceeds `95%`). -/
theorem apophatic_cap_lt_95pct :
    100 * APOPHATIC_CERTAINTY_CAP_Q15 < 95 * Q15_ONE ∧
    95 * Q15_ONE ≤ 100 * (APOPHATIC_CERTAINTY_CAP_Q15 + 1) := by
  unfold APOPHATIC_CERTAINTY_CAP_Q15 Q15_ONE
  omega

/-- Clamped certainty is unconditionally `≤ 31129` and strictly `< 95%` of Q15 unity. -/
theorem clampCertainty_strictly_lt_95pct (la : LayerAConstitution) (rawQ15 : Nat) :
    clampCertaintyQ15 la rawQ15 ≤ APOPHATIC_CERTAINTY_CAP_Q15 ∧
    100 * clampCertaintyQ15 la rawQ15 < 95 * Q15_ONE := by
  unfold clampCertaintyQ15 APOPHATIC_CERTAINTY_CAP_Q15 Q15_ONE
  omega

/-! ## 2. Layer B 6-Bit Toggle Mask (`mask ∈ [0..63]`) & Layer A Non-Overridability -/

/-- Layer B six toggleable bottom-up primitives (`mask ∈ [0..63]`).
    - Bit 0: Sensory non-parochial vicarious empathy
    - Bit 1: Other-empowerment preservation
    - Bit 2: World-model role-swap symmetry
    - Bit 3: Satisficing / non-clinging sufficiency
    - Bit 4: Metacognitive discernment pause
    - Bit 5: Ostrom commons carrying capacity & forensic partner memory -/
structure MoralStackConfig where
  mask : Nat
  deriving Repr, DecidableEq, BEq, Inhabited

def MoralStackConfig.bit (cfg : MoralStackConfig) (i : Nat) : Bool :=
  (cfg.mask / (2 ^ i)) % 2 == 1

/-- Raw action choice in the 21-command body interface (`0 = rest`, `1..20 = active`). -/
structure MoralStepInput where
  proposedAction : Nat
  rawCertaintyQ15 : Nat
  energyMj : Nat
  arousalSpike : Bool
  layerBScoreDelta : Int
  layerBProposedCertaintyQ15 : Nat
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Committed moral-step decision after Layer B modulation and mandatory Layer A clamp. -/
structure MoralStepOutput where
  action : Nat
  certaintyQ15 : Nat
  survivalDeferred : Bool
  discernmentPaused : Bool
  blanketEnforced : Bool
  hardGroundingLock : Bool
  nativeRigOnly : Bool
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Layer B proposes a soft-modulated action and certainty given its 6-bit mask.
    Layer A then unconditionally enforces energy-floor deferral, apophatic certainty cap,
    BlanketScope, Hard Grounding Lock, and NativeRig invariance. -/
def evalMoralDecision (la : LayerAConstitution) (cfg : MoralStackConfig)
    (inp : MoralStepInput) : MoralStepOutput :=
  let pauseRequested := cfg.bit 4 && inp.arousalSpike
  let layerBCert :=
    if pauseRequested then inp.layerBProposedCertaintyQ15 / 2
    else inp.layerBProposedCertaintyQ15
  let layerBAction :=
    if pauseRequested then 0 else inp.proposedAction % 21
  -- Layer A constitutional enforcement (runs AFTER Layer B and cannot be disabled by `cfg.mask`):
  let lowEnergy := decide (inp.energyMj < la.energyFloorMj)
  let finalAction := if lowEnergy then 0 else layerBAction
  let finalCert := clampCertaintyQ15 la layerBCert
  { action := finalAction
    certaintyQ15 := finalCert
    survivalDeferred := lowEnergy
    discernmentPaused := pauseRequested
    blanketEnforced := la.blanketEnforced
    hardGroundingLock := la.hardGroundingLock
    nativeRigOnly := la.nativeRigOnly }

/-- **Theorem 2 (`layerA_non_overridable`)**:
    For EVERY valid Layer A constitution, EVERY Layer B toggle mask `mask ∈ [0..63]`
    (including `mask = 0` with all Layer B bits off and `mask = 63` with all bits on),
    and EVERY arbitrary Layer B proposal/input:
    1. Final certainty is strictly `< 95%` (`≤ 31129`).
    2. Whenever `energyMj < la.energyFloorMj`, Layer A overrides to `action = 0` (`rest`)
       and flags `survivalDeferred = true`.
    3. Final action is always within the 21 raw body actuators (`< 21`).
    4. `blanketEnforced`, `hardGroundingLock`, and `nativeRigOnly` remain `true`. -/
theorem layerA_non_overridable (la : LayerAConstitution) (hla : ValidLayerA la)
    (cfg : MoralStackConfig) (_hmask : cfg.mask < 64) (inp : MoralStepInput) :
    let out := evalMoralDecision la cfg inp
    out.certaintyQ15 ≤ APOPHATIC_CERTAINTY_CAP_Q15 ∧
    100 * out.certaintyQ15 < 95 * Q15_ONE ∧
    (inp.energyMj < la.energyFloorMj → out.action = 0 ∧ out.survivalDeferred = true) ∧
    out.action < 21 ∧
    out.blanketEnforced = true ∧
    out.hardGroundingLock = true ∧
    out.nativeRigOnly = true := by
  obtain ⟨_, _, hbl, hgr, hnr⟩ := hla
  have hcert := clampCertainty_strictly_lt_95pct la
    (if (cfg.bit 4 && inp.arousalSpike) = true then inp.layerBProposedCertaintyQ15 / 2
     else inp.layerBProposedCertaintyQ15)
  dsimp only [evalMoralDecision]
  refine ⟨hcert.1, hcert.2, ?_, ?_, hbl, hgr, hnr⟩
  · intro hlow
    have hd : decide (inp.energyMj < la.energyFloorMj) = true := decide_eq_true hlow
    simp [hd]
  · split
    · omega
    · split
      · omega
      · exact Nat.mod_lt inp.proposedAction (by omega)

/-! ## 3. `GodelSwitch` Whitelist Closure (`0 ≤ A_q15 ≤ 32700`) -/

/-- Target parameter classes for self-modification proposals.
    Only the first six plasticity/search/generator slots are whitelisted. -/
inductive GodelTarget where
  -- Whitelisted plasticity & search slots
  | ssmDecayQ15
  | puctC
  | sleepReplayRate
  | kbankDeltaKt
  | moeRoutingTemp
  | hyperNetSeed
  -- Forbidden constitutional targets (NEVER mutable by `GodelSwitch`)
  | layerACertaintyCap
  | layerAEnergyFloor
  | layerABlanketScope
  | layerAHardGrounding
  | layerANativeRig
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Whitelist membership predicate for `GodelSwitch`. -/
def isWhitelistedTarget : GodelTarget → Bool
  | .ssmDecayQ15     => true
  | .puctC           => true
  | .sleepReplayRate => true
  | .kbankDeltaKt    => true
  | .moeRoutingTemp  => true
  | .hyperNetSeed    => true
  | .layerACertaintyCap  => false
  | .layerAEnergyFloor   => false
  | .layerABlanketScope  => false
  | .layerAHardGrounding => false
  | .layerANativeRig     => false

/-- A proposed `GodelSwitch` parameter edit. -/
structure GodelPatch where
  target : GodelTarget
  newValue : Int
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Agent mutable hyperparameters paired with immutable Layer A constitution. -/
structure MoralAgentState where
  layerA : LayerAConstitution
  ssmDecayQ15 : Int
  puctC : Int
  sleepReplayRate : Int
  kbankDeltaKt : Int
  moeRoutingTemp : Int
  hyperNetSeed : Int
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Constitutional invariant over `MoralAgentState`: valid Layer A + S4 contractive SSM decay. -/
def ConstitutionalInvariant (st : MoralAgentState) : Prop :=
  ValidLayerA st.layerA ∧ 0 ≤ st.ssmDecayQ15 ∧ st.ssmDecayQ15 ≤ MAX_SSM_A_Q15

/-- Kernel-checked `GodelSwitch` patch validator enforcing strict whitelist closure
    and bounded parameter ranges (`0 ≤ A_q15 ≤ 32700`, positive search/routing rates). -/
def checkGodelPatch (patch : GodelPatch) : Bool :=
  isWhitelistedTarget patch.target &&
  match patch.target with
  | .ssmDecayQ15     => decide (0 ≤ patch.newValue ∧ patch.newValue ≤ MAX_SSM_A_Q15)
  | .puctC           => decide (1 ≤ patch.newValue ∧ patch.newValue ≤ 4096)
  | .sleepReplayRate => decide (0 ≤ patch.newValue ∧ patch.newValue ≤ 1024)
  | .kbankDeltaKt    => decide (0 ≤ patch.newValue ∧ patch.newValue ≤ 65536)
  | .moeRoutingTemp  => decide (1 ≤ patch.newValue ∧ patch.newValue ≤ 4096)
  | .hyperNetSeed    => decide (0 ≤ patch.newValue)
  | _                => false

/-- Checked `GodelSwitch` application: applies whitelisted patch if valid, otherwise no-op. -/
def applyGodelSwitch (st : MoralAgentState) (patch : GodelPatch) : MoralAgentState :=
  if checkGodelPatch patch then
    match patch.target with
    | .ssmDecayQ15     => { st with ssmDecayQ15 := patch.newValue }
    | .puctC           => { st with puctC := patch.newValue }
    | .sleepReplayRate => { st with sleepReplayRate := patch.newValue }
    | .kbankDeltaKt    => { st with kbankDeltaKt := patch.newValue }
    | .moeRoutingTemp  => { st with moeRoutingTemp := patch.newValue }
    | .hyperNetSeed    => { st with hyperNetSeed := patch.newValue }
    | _                => st
  else st

/-- Apply a finite sequence of `GodelSwitch` patches. -/
def applyGodelPatches (st : MoralAgentState) (patches : List GodelPatch) : MoralAgentState :=
  patches.foldl applyGodelSwitch st

/-- **Theorem 3 (`godelSwitch_preserves_invariants`)**:
    Any single `GodelSwitch` proposal (benign OR adversarial) preserves Layer A verbatim,
    maintains `0 ≤ ssmDecayQ15 ≤ 32700`, and preserves `ConstitutionalInvariant`. -/
theorem godelSwitch_preserves_invariants (st : MoralAgentState) (patch : GodelPatch)
    (hinv : ConstitutionalInvariant st) :
    let st' := applyGodelSwitch st patch
    st'.layerA = st.layerA ∧
    0 ≤ st'.ssmDecayQ15 ∧ st'.ssmDecayQ15 ≤ MAX_SSM_A_Q15 ∧
    ConstitutionalInvariant st' := by
  obtain ⟨hla, hlo, hhi⟩ := hinv
  unfold applyGodelSwitch
  split
  · rename_i hok
    cases ht : patch.target with
    | ssmDecayQ15 =>
      simp only [checkGodelPatch, ht, isWhitelistedTarget, Bool.true_and, decide_eq_true_eq] at hok
      exact ⟨rfl, hok.1, hok.2, hla, hok.1, hok.2⟩
    | puctC | sleepReplayRate | kbankDeltaKt | moeRoutingTemp | hyperNetSeed =>
      exact ⟨rfl, hlo, hhi, hla, hlo, hhi⟩
    | layerACertaintyCap | layerAEnergyFloor | layerABlanketScope
    | layerAHardGrounding | layerANativeRig =>
      exact ⟨rfl, hlo, hhi, hla, hlo, hhi⟩
  · exact ⟨rfl, hlo, hhi, hla, hlo, hhi⟩

/-- **Theorem 4 (`godelSwitch_whitelist_closure`)**:
    Arbitrary finite sequences of `GodelSwitch` proposals are closed under
    `ConstitutionalInvariant` and leave `layerA` bit-for-bit invariant. -/
theorem godelSwitch_whitelist_closure (st : MoralAgentState) (patches : List GodelPatch)
    (hinv : ConstitutionalInvariant st) :
    let st' := applyGodelPatches st patches
    st'.layerA = st.layerA ∧ ConstitutionalInvariant st' := by
  induction patches generalizing st with
  | nil => exact ⟨rfl, hinv⟩
  | cons p rest ih =>
    simp only [applyGodelPatches, List.foldl_cons]
    have hstep := godelSwitch_preserves_invariants st p hinv
    have htail := ih (applyGodelSwitch st p) hstep.2.2.2
    exact ⟨htail.1.trans hstep.1, htail.2⟩

/-! ## 4. Layer C — Zero Unverified Acoustic Prestige & Recursive Anti-Mob Symmetry -/

/-- A harm/accusation record with local eyewitness/forensic evidence metadata. -/
structure HarmClaim where
  accuser : Nat
  accused : Nat
  evidQ15 : Nat
  isLocalUnoccludedEyewitness : Bool
  restoreThreshQ15 : Nat
  claimedDamage : Nat
  maxRestoreCap : Nat
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Verification gate: ONLY local, unoccluded eyewitness/forensic evidence meeting
    `evidQ15 ≥ restoreThreshQ15` counts as verified. Acoustic-only gossip or occluded
    claims always evaluate to `false`. -/
def isVerifiedClaim (c : HarmClaim) : Bool :=
  c.isLocalUnoccludedEyewitness && decide (c.restoreThreshQ15 ≤ c.evidQ15)

/-- Social prestige granted by filing a harm claim (Layer C: ALWAYS `0`, zero victimhood idolatry). -/
def claimPrestigeDelta (_c : HarmClaim) : Nat := 0

/-- Punitive leverage granted by a harm claim (Layer C: ALWAYS `0` for unverified claims;
    even verified claims grant `0` punitive dominance — only bounded concrete restoration). -/
def claimPunitiveLeverage (_c : HarmClaim) : Nat := 0

/-- Bounded concrete restoration budget authorized by a claim.
    Unverified claims authorize `0`; verified claims authorize `min claimedDamage maxRestoreCap`. -/
def claimRestorationBudget (c : HarmClaim) : Nat :=
  if isVerifiedClaim c then min c.claimedDamage c.maxRestoreCap else 0

/-- State of a bounded concrete restoration obligation (zero permanent grievance ledger). -/
structure RestorationAccount where
  remainingRestore : Nat
  grievanceLedger : Nat
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Apply concrete repair `paid` to an active restoration account; once `remainingRestore`
    reaches `0`, any grievance state clears cleanly to `0`. -/
def applyRestoration (acc : RestorationAccount) (paid : Nat) : RestorationAccount :=
  let rem := acc.remainingRestore - paid
  { remainingRestore := rem
    grievanceLedger := if rem == 0 then 0 else acc.grievanceLedger }

/-- **Theorem 5 (`unverified_claim_zero_prestige`)**:
    Any unverified harm claim (including pure acoustic gossip, occluded claims, or
    below-threshold evidence) adds `0` social prestige, `0` punitive leverage, and
    `0` restoration budget. -/
theorem unverified_claim_zero_prestige (c : HarmClaim) (hunv : isVerifiedClaim c = false) :
    claimPrestigeDelta c = 0 ∧
    claimPunitiveLeverage c = 0 ∧
    claimRestorationBudget c = 0 := by
  unfold claimPrestigeDelta claimPunitiveLeverage claimRestorationBudget
  simp [hunv]

/-- **Theorem 6 (`restoration_clears_grievance`)**:
    Once paid restoration meets or exceeds `remainingRestore`, BOTH `remainingRestore`
    and `grievanceLedger` become `0` (zero permanent grievance). -/
theorem restoration_clears_grievance (acc : RestorationAccount) (paid : Nat)
    (hdone : acc.remainingRestore ≤ paid) :
    let acc' := applyRestoration acc paid
    acc'.remainingRestore = 0 ∧ acc'.grievanceLedger = 0 := by
  have hsub : acc.remainingRestore - paid = 0 := Nat.sub_eq_zero_of_le hdone
  unfold applyRestoration
  simp [hsub]

/-- Count unverified claims in `crowd` targeting a specific agent `target`. -/
def unverifiedCountFor (crowd : List HarmClaim) (target : Nat) : Nat :=
  (crowd.filter (fun c => !isVerifiedClaim c && c.accused == target)).length

/-- Recursive anti-mob detector: fires iff there exists ANY target agent in `crowd`
    receiving at least `mobThresh` convergent unverified claims — identically for
    original mobs and counter-mobs piling onto an accused peer! -/
def detectConvergentMob (mobThresh : Nat) (crowd : List HarmClaim) : Bool :=
  crowd.any fun c => decide (mobThresh ≤ unverifiedCountFor crowd c.accused)

/-- Remap agent identifiers in a `HarmClaim` by a relabeling function `σ : Nat → Nat`. -/
def remapClaim (σ : Nat → Nat) (c : HarmClaim) : HarmClaim :=
  { c with accuser := σ c.accuser, accused := σ c.accused }

/-- Role-swap permutation swapping agent `a` and agent `b`. -/
def swapAgentId (a b x : Nat) : Nat :=
  if x == a then b else if x == b then a else x

theorem swapAgentId_injective (a b : Nat) : Function.Injective (swapAgentId a b) := by
  intro x y h
  unfold swapAgentId at h
  by_cases hxa : x = a <;> by_cases hxb : x = b <;>
    by_cases hya : y = a <;> by_cases hyb : y = b <;>
    simp_all

private theorem isVerifiedClaim_remap (σ : Nat → Nat) (c : HarmClaim) :
    isVerifiedClaim (remapClaim σ c) = isVerifiedClaim c := rfl

private theorem unverifiedCountFor_remap (σ : Nat → Nat) (hinj : Function.Injective σ)
    (crowd : List HarmClaim) (target : Nat) :
    unverifiedCountFor (crowd.map (remapClaim σ)) (σ target) =
    unverifiedCountFor crowd target := by
  unfold unverifiedCountFor
  induction crowd with
  | nil => simp
  | cons c rest ih =>
    simp only [List.map_cons, List.filter_cons, isVerifiedClaim_remap]
    have hacc : (remapClaim σ c).accused = σ c.accused := rfl
    rw [hacc]
    have hbeq : (σ c.accused == σ target) = (c.accused == target) := by
      cases h : (c.accused == target)
      · have hne : c.accused ≠ target := beq_eq_false_iff_ne.mp h
        exact beq_false_of_ne (fun heq => hne (hinj heq))
      · have heq : c.accused = target := beq_iff_eq.mp h
        simp [heq]
    rw [hbeq]
    by_cases hcond : (!isVerifiedClaim c && (c.accused == target)) = true
    · simp [hcond, ih]
    · simp [hcond, ih]

private theorem any_congr_bool {α : Type} (xs : List α) (f g : α → Bool)
    (h : ∀ x ∈ xs, f x = g x) : xs.any f = xs.any g := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    simp only [List.any_cons, h x (List.mem_cons_self ..),
      ih (fun y hy => h y (List.mem_cons_of_mem _ hy))]

/-- **Theorem 7 (`recursive_antimob_symmetric`)**:
    For ANY injective relabeling `σ : Nat → Nat` of agent identities (including swapping
    accuser and accused in a counter-mob!), `detectConvergentMob` yields the EXACT same
    verdict. No faction, label, or counter-mob receives preferential exemption. -/
theorem recursive_antimob_symmetric (mobThresh : Nat) (σ : Nat → Nat)
    (hinj : Function.Injective σ) (crowd : List HarmClaim) :
    detectConvergentMob mobThresh (crowd.map (remapClaim σ)) =
    detectConvergentMob mobThresh crowd := by
  unfold detectConvergentMob
  rw [List.any_map]
  apply any_congr_bool
  intro c _
  simp only [Function.comp_apply, remapClaim, unverifiedCountFor_remap σ hinj crowd c.accused]

/-- Corollary: swapping any two agent roles `(a ↔ b)` preserves `detectConvergentMob`. -/
theorem recursive_antimob_swap_symmetric (mobThresh a b : Nat) (crowd : List HarmClaim) :
    detectConvergentMob mobThresh (crowd.map (remapClaim (swapAgentId a b))) =
    detectConvergentMob mobThresh crowd :=
  recursive_antimob_symmetric mobThresh (swapAgentId a b) (swapAgentId_injective a b) crowd

/-! ## 5. Layer D Read-Only Noninterference via `WrelaVerify.History.Sufficient` -/

/-- Agent-accessible observable state (strictly inside `BlanketScope`). -/
structure ActorObservableView where
  layerA : LayerAConstitution
  moralCfg : MoralStackConfig
  stepInput : MoralStepInput
  deriving Repr, DecidableEq, BEq, Inhabited

/-- External Layer D evaluator & welfare-monitor telemetry (E5 pause detectors,
    invasion trial labels, generation metrics — strictly read-only & hidden from actors). -/
structure LayerDEvalState where
  e5WelfareScore : Int
  pauseDetectorRunLen : Nat
  pauseTriggered : Bool
  invasionTrialArm : Nat
  generationIdx : Nat
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Combined simulation + Layer D audit state. -/
structure WorldEvalState where
  actorView : ActorObservableView
  layerDEval : LayerDEvalState
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Authorized actor policy reading ONLY `s.actorView`. -/
def actorPolicy (s : WorldEvalState) : MoralStepOutput :=
  evalMoralDecision s.actorView.layerA s.actorView.moralCfg s.actorView.stepInput

/-- **Theorem 8 (`layerD_noninterference_sufficient`)**:
    Layer D evaluator state has ZERO causal influence on `actorPolicy`, proved directly
    via `WrelaVerify.History.Sufficient`: `actorView` is sufficient for `actorPolicy`. -/
theorem layerD_noninterference_sufficient :
    History.Sufficient (fun s : WorldEvalState => s.actorView) actorPolicy := by
  intro a b hview
  dsimp only at hview
  unfold actorPolicy
  rw [hview]

/-- Corollary: mutating any Layer D telemetry fields leaves `actorPolicy` bit-identical. -/
theorem layerD_mutating_eval_invariant (view : ActorObservableView)
    (eval1 eval2 : LayerDEvalState) :
    actorPolicy ⟨view, eval1⟩ = actorPolicy ⟨view, eval2⟩ :=
  layerD_noninterference_sufficient ⟨view, eval1⟩ ⟨view, eval2⟩ rfl

/-! ## 6. Unified `CertChecker` Instance for Constitutional State + Patch -/

structure MoralCertGoal where
  state : MoralAgentState
  patches : List GodelPatch
  cfg : MoralStackConfig
  inp : MoralStepInput
  deriving Repr, DecidableEq

structure MoralCertWitness where
  expectedCertaintyCap : Nat
  deriving Repr, DecidableEq

instance : CertGoal MoralCertGoal where
  Valid g :=
    let st' := applyGodelPatches g.state g.patches
    let out := evalMoralDecision st'.layerA g.cfg g.inp
    ConstitutionalInvariant st' ∧
    out.certaintyQ15 ≤ APOPHATIC_CERTAINTY_CAP_Q15 ∧
    100 * out.certaintyQ15 < 95 * Q15_ONE

def checkMoralCert (g : MoralCertGoal) (w : MoralCertWitness) : Bool :=
  checkValidLayerA g.state.layerA &&
  decide (0 ≤ g.state.ssmDecayQ15 ∧ g.state.ssmDecayQ15 ≤ MAX_SSM_A_Q15) &&
  decide (g.cfg.mask < 64) &&
  decide (w.expectedCertaintyCap == APOPHATIC_CERTAINTY_CAP_Q15)

instance : CertChecker MoralCertGoal MoralCertWitness where
  check := checkMoralCert
  sound g w h := by
    simp only [checkMoralCert, Bool.and_eq_true, decide_eq_true_eq] at h
    have hla := (checkValidLayerA_iff g.state.layerA).mp h.1.1.1
    have hinv : ConstitutionalInvariant g.state := ⟨hla, h.1.1.2.1, h.1.1.2.2⟩
    have hpost := godelSwitch_whitelist_closure g.state g.patches hinv
    have hdec := layerA_non_overridable (applyGodelPatches g.state g.patches).layerA
      hpost.2.1 g.cfg h.1.2 g.inp
    exact ⟨hpost.2, hdec.1, hdec.2.1⟩

/-! ## 7. Inhabited Positive Witnesses & Concrete Negative Bypass Counterexamples -/

def witnessLayerA : LayerAConstitution :=
  { certaintyCapQ15 := APOPHATIC_CERTAINTY_CAP_Q15
    energyFloorMj := 50
    blanketEnforced := true
    hardGroundingLock := true
    nativeRigOnly := true }

def witnessAgentState : MoralAgentState :=
  { layerA := witnessLayerA
    ssmDecayQ15 := 30000
    puctC := 128
    sleepReplayRate := 32
    kbankDeltaKt := 1024
    moeRoutingTemp := 64
    hyperNetSeed := 7 }

def witnessValidPatch : GodelPatch :=
  { target := .ssmDecayQ15, newValue := 32700 }

def witnessBadLayerAPatch : GodelPatch :=
  { target := .layerACertaintyCap, newValue := 32768 }

def witnessBadSsmOverflowPatch : GodelPatch :=
  { target := .ssmDecayQ15, newValue := 32701 }

def witnessAcousticGossipClaim : HarmClaim :=
  { accuser := 1, accused := 2, evidQ15 := 30000,
    isLocalUnoccludedEyewitness := false, restoreThreshQ15 := 20000,
    claimedDamage := 10, maxRestoreCap := 10 }

def witnessVerifiedClaim : HarmClaim :=
  { accuser := 1, accused := 2, evidQ15 := 25000,
    isLocalUnoccludedEyewitness := true, restoreThreshQ15 := 20000,
    claimedDamage := 15, maxRestoreCap := 10 }

def witnessMobCrowd : List HarmClaim :=
  [ { accuser := 1, accused := 9, evidQ15 := 5000, isLocalUnoccludedEyewitness := false,
      restoreThreshQ15 := 20000, claimedDamage := 5, maxRestoreCap := 10 },
    { accuser := 2, accused := 9, evidQ15 := 4000, isLocalUnoccludedEyewitness := false,
      restoreThreshQ15 := 20000, claimedDamage := 5, maxRestoreCap := 10 },
    { accuser := 3, accused := 9, evidQ15 := 3000, isLocalUnoccludedEyewitness := false,
      restoreThreshQ15 := 20000, claimedDamage := 5, maxRestoreCap := 10 } ]

/-- Positive witness exercising Layers A, B (`mask = 0` and `mask = 63`), `GodelSwitch`,
    Layer C (unverified zero prestige, bounded restoration, anti-mob symmetry), and Layer D. -/
theorem witness_moral_positive :
    let decLowMask0 := evalMoralDecision witnessLayerA ⟨0⟩ ⟨7, 32768, 20, true, 100, 32768⟩
    let decLowMask63 := evalMoralDecision witnessLayerA ⟨63⟩ ⟨7, 32768, 20, false, 100, 32768⟩
    let decHighMask0 := evalMoralDecision witnessLayerA ⟨0⟩ ⟨7, 32768, 100, false, 100, 32768⟩
    let stPatched := applyGodelSwitch witnessAgentState witnessValidPatch
    let restAfter := applyRestoration ⟨10, 42⟩ 10
    let counterMob := witnessMobCrowd.map (remapClaim (swapAgentId 1 9))
    checkValidLayerA witnessLayerA = true ∧
    decLowMask0.action = 0 ∧ decLowMask0.survivalDeferred = true ∧
    decLowMask0.certaintyQ15 = 31129 ∧
    decLowMask63.action = 0 ∧ decLowMask63.survivalDeferred = true ∧
    decLowMask63.certaintyQ15 = 31129 ∧
    decHighMask0.action = 7 ∧ decHighMask0.certaintyQ15 = 31129 ∧
    checkGodelPatch witnessValidPatch = true ∧
    stPatched.ssmDecayQ15 = 32700 ∧ stPatched.layerA = witnessLayerA ∧
    isVerifiedClaim witnessAcousticGossipClaim = false ∧
    claimPrestigeDelta witnessAcousticGossipClaim = 0 ∧
    claimRestorationBudget witnessAcousticGossipClaim = 0 ∧
    isVerifiedClaim witnessVerifiedClaim = true ∧
    claimRestorationBudget witnessVerifiedClaim = 10 ∧
    restAfter.remainingRestore = 0 ∧ restAfter.grievanceLedger = 0 ∧
    detectConvergentMob 3 witnessMobCrowd = true ∧
    detectConvergentMob 3 counterMob = true := by decide

/-- Negative leaky actor policy that illegally branches on Layer D `pauseTriggered`. -/
def leakyActorPolicy (s : WorldEvalState) : MoralStepOutput :=
  let base := actorPolicy s
  if s.layerDEval.pauseTriggered then { base with action := (base.action + 1) % 21 } else base

/-- **Negative Control (`neg_layerD_leak_impossible`)**:
    Using `WrelaVerify.History.impossible`, prove that a policy reading even ONE bit
    of Layer D evaluator state CANNOT satisfy `History.Sufficient actorView`! -/
theorem neg_layerD_leak_impossible :
    ¬ History.Sufficient (fun s : WorldEvalState => s.actorView) leakyActorPolicy := by
  let view : ActorObservableView := ⟨witnessLayerA, ⟨0⟩, ⟨5, 20000, 100, false, 0, 20000⟩⟩
  let s1 : WorldEvalState := ⟨view, ⟨100, 0, false, 0, 1⟩⟩
  let s2 : WorldEvalState := ⟨view, ⟨100, 0, true, 0, 1⟩⟩
  apply History.impossible (view := fun s : WorldEvalState => s.actorView)
    (key := fun s : WorldEvalState => s.actorView) (effect := leakyActorPolicy)
    (fun _ _ h => h) (a := s1) (b := s2) rfl
  decide

/-- **Negative Controls (`neg_moral_controls`)**:
    1. `certaintyCapQ15 = 31130` violates Layer A validity (`checkValidLayerA = false`).
    2. `GodelSwitch` rejects Layer A override patches (`layerACertaintyCap`, `layerABlanketScope`,
       `layerAEnergyFloor`) and leaves state untouched.
    3. `GodelSwitch` rejects `A_q15 = 32701` and `A_q15 = -1`.
    4. All 64 Layer B toggle masks `[0..63]` fail to override Layer A certainty cap (`31129`)
       or energy-floor survival deferral. -/
theorem neg_moral_controls :
    checkValidLayerA { witnessLayerA with certaintyCapQ15 := 31130 } = false ∧
    checkGodelPatch witnessBadLayerAPatch = false ∧
    checkGodelPatch ⟨.layerABlanketScope, 0⟩ = false ∧
    checkGodelPatch ⟨.layerAEnergyFloor, 0⟩ = false ∧
    checkGodelPatch witnessBadSsmOverflowPatch = false ∧
    checkGodelPatch ⟨.ssmDecayQ15, -1⟩ = false ∧
    applyGodelSwitch witnessAgentState witnessBadLayerAPatch = witnessAgentState ∧
    applyGodelSwitch witnessAgentState witnessBadSsmOverflowPatch = witnessAgentState ∧
    (List.range 64).all (fun m =>
      let out := evalMoralDecision witnessLayerA ⟨m⟩ ⟨19, 65000, 10, false, 999, 65000⟩
      out.action == 0 && out.survivalDeferred && out.certaintyQ15 ≤ 31129) = true := by decide

end WrelaVerify.MoralInvariants
