/-
  Phase 41 §4.4.5 — Zero-Text `SsmJepaPrior` Stability, `BlanketScope` Isolation,
  Structural Provenance, and Bounded Integer Energy/Credit Accounting.

  Proves:
  1. Pure-integer S4 diagonal SSM stability & boundedness under `0 ≤ A_q15 ≤ 32700`:
     - Exact `i16` saturation bounds `[-32768, 32767]`.
     - Monotone unit-step property `f(h+1) - f(h) ∈ {0, 1}` (S4 ordered composition law).
     - Unclipped absorbing-ball contraction bound and multi-step rollout boundedness.
     - Output interval width contraction `w_next ≤ (32700 * w + 32767) / 32768`.
     - S4 affine-reassociation counterexample (`a = 24576, b = 0, x = 2`: `0 ≠ 1`).
  2. `BlanketScope` isolation of latent predictor from hidden physical world state
     via `WrelaVerify.History.Sufficient`, plus leaky-predictor impossibility via
     `WrelaVerify.History.impossible`.
  3. Structural zero-text Stage-0 provenance & non-collapse `CertChecker` (rejecting
     out-of-range `A_q15`, text/reward channels, collapsed encoders, and `.world` scope).
  4. Bounded integer energy & credit accounting with exact sum conservation and
     zero-overdraft rejection.

  Every theorem has inhabited positive witnesses and concrete negative counterexamples.
  Zero forbidden TCB tokens.
-/
import Std
import WrelaCore.Cert
import WrelaLang.DeclElab
import WrelaVerify.History

namespace WrelaVerify.SsmJepaCert

open WrelaCore
open WrelaLang
open WrelaVerify

/-! ## 1. Pure-Integer S4 Diagonal SSM Contraction & Boundedness -/

/-- Q15 fixed-point denominator (`2^15 = 32768`). -/
def SSM_Q15_DEN : Int := 32768

/-- Maximum legal Q15 diagonal contraction coefficient (`A_q15 ≤ 32700 < 32768`). -/
def SSM_A_MAX_Q15 : Int := 32700

/-- Signed 16-bit integer endpoints. -/
def I16_MIN : Int := -32768
def I16_MAX : Int := 32767

/-- Default `SeedBundle` portability budget for distilled `SsmJepaPrior` weights (`1 MB`). -/
def DEFAULT_FORMULA_BANK_MAX_BYTES : Nat := 1048576

/-- Signed 16-bit saturating clamp `clamp_i16`. -/
def sat16 (x : Int) : Int :=
  max I16_MIN (min I16_MAX x)

/-- Unclipped S4 diagonal lane update `floor(A_q15 * h / 32768) + bTerm`
    using Lean's mathematical Euclidean floor division `Int.ediv` on positive `32768`. -/
def ssmLaneUnclipped (aQ15 bTerm h : Int) : Int :=
  (aQ15 * h) / SSM_Q15_DEN + bTerm

/-- Saturated S4 diagonal lane update `sat16(floor(A_q15 * h / 32768) + bTerm)`. -/
def ssmLaneStep (aQ15 bTerm h : Int) : Int :=
  sat16 (ssmLaneUnclipped aQ15 bTerm h)

/-- Full projection-plus-recurrence lane update `sat16(floor(A*h/32768) + floor(B*u/32768))`. -/
def ssmLaneStepInput (aQ15 bQ15 h u : Int) : Int :=
  ssmLaneStep aQ15 ((bQ15 * u) / SSM_Q15_DEN) h

/-- Multi-step diagonal SSM rollout over a list of precomputed input terms `bs`. -/
def ssmRun (aQ15 h0 : Int) (bs : List Int) : Int :=
  bs.foldl (fun h b => ssmLaneStep aQ15 b h) h0

/-- Multi-step unclipped diagonal SSM rollout. -/
def ssmRunUnclipped (aQ15 h0 : Int) (bs : List Int) : Int :=
  bs.foldl (fun h b => ssmLaneUnclipped aQ15 b h) h0

/-- **Theorem 1 (`ssmLaneStep_in_i16`)**:
    Every saturated SSM lane step stays strictly inside signed 16-bit bounds `[-32768, 32767]`. -/
theorem ssmLaneStep_in_i16 (aQ15 bTerm h : Int) :
    I16_MIN ≤ ssmLaneStep aQ15 bTerm h ∧ ssmLaneStep aQ15 bTerm h ≤ I16_MAX := by
  unfold ssmLaneStep sat16 I16_MIN I16_MAX
  omega

/-- Helper: floor division on adjacent multiples `a*(h+1) / D - a*h / D ∈ {0, 1}`
    whenever `0 ≤ a ≤ D`. -/
private theorem ediv_step_unit (a h : Int) (ha0 : 0 ≤ a) (ha1 : a ≤ SSM_Q15_DEN) :
    0 ≤ (a * (h + 1)) / SSM_Q15_DEN - (a * h) / SSM_Q15_DEN ∧
    (a * (h + 1)) / SSM_Q15_DEN - (a * h) / SSM_Q15_DEN ≤ 1 := by
  have hD : (0 : Int) < SSM_Q15_DEN := by unfold SSM_Q15_DEN; omega
  have hmul : a * (h + 1) = a * h + a := by
    rw [Int.mul_add, Int.mul_one]
  rw [hmul]
  have hq0 := Int.ediv_mul_le (a * h) (show SSM_Q15_DEN ≠ 0 by omega)
  have hq0_hi := Int.lt_ediv_add_one_mul_self (a * h) hD
  have hq1 := Int.ediv_mul_le (a * h + a) (show SSM_Q15_DEN ≠ 0 by omega)
  have hq1_hi := Int.lt_ediv_add_one_mul_self (a * h + a) hD
  -- Show `(a*h)/D ≤ (a*h+a)/D` and `(a*h+a)/D ≤ (a*h)/D + 1`
  have hlo : (a * h) / SSM_Q15_DEN ≤ (a * h + a) / SSM_Q15_DEN := by
    by_cases hle : (a * h) / SSM_Q15_DEN ≤ (a * h + a) / SSM_Q15_DEN
    · exact hle
    · have hge : (a * h + a) / SSM_Q15_DEN + 1 ≤ (a * h) / SSM_Q15_DEN := by omega
      have hmul_le : ((a * h + a) / SSM_Q15_DEN + 1) * SSM_Q15_DEN ≤
          ((a * h) / SSM_Q15_DEN) * SSM_Q15_DEN :=
        Int.mul_le_mul_of_nonneg_right hge (by omega)
      omega
  have hhi : (a * h + a) / SSM_Q15_DEN ≤ (a * h) / SSM_Q15_DEN + 1 := by
    by_cases hle : (a * h + a) / SSM_Q15_DEN ≤ (a * h) / SSM_Q15_DEN + 1
    · exact hle
    · have hge : (a * h) / SSM_Q15_DEN + 2 ≤ (a * h + a) / SSM_Q15_DEN := by omega
      have hmul_le : ((a * h) / SSM_Q15_DEN + 2) * SSM_Q15_DEN ≤
          ((a * h + a) / SSM_Q15_DEN) * SSM_Q15_DEN :=
        Int.mul_le_mul_of_nonneg_right hge (by omega)
      have hdist : ((a * h) / SSM_Q15_DEN + 2) * SSM_Q15_DEN =
          ((a * h) / SSM_Q15_DEN + 1) * SSM_Q15_DEN + SSM_Q15_DEN := by
        rw [Int.add_mul, Int.add_mul, Int.one_mul]; omega
      omega
  omega

/-- **Theorem 2 (`ssmLaneStep_monotone_unit_step`)**:
    Under S4 contraction `0 ≤ aQ15 ≤ 32700`, `ssmLaneStep` satisfies the exact unit-step
    monotonicity law `f(h + 1) - f(h) ∈ {0, 1}` required for S4 ordered composition. -/
theorem ssmLaneStep_monotone_unit_step (aQ15 bTerm h : Int)
    (ha0 : 0 ≤ aQ15) (ha1 : aQ15 ≤ SSM_A_MAX_Q15) :
    0 ≤ ssmLaneStep aQ15 bTerm (h + 1) - ssmLaneStep aQ15 bTerm h ∧
    ssmLaneStep aQ15 bTerm (h + 1) - ssmLaneStep aQ15 bTerm h ≤ 1 := by
  have haD : aQ15 ≤ SSM_Q15_DEN := by unfold SSM_A_MAX_Q15 SSM_Q15_DEN at *; omega
  have hu := ediv_step_unit aQ15 h ha0 haD
  unfold ssmLaneStep ssmLaneUnclipped sat16 I16_MIN I16_MAX
  omega

/-- **Theorem 3 (`ssm_unclipped_contraction_invariant`)**:
    Absorbing-ball stability without clipping: if `0 ≤ aQ15 ≤ 32700`, `|bTerm| ≤ bMax`,
    and the radius `hBound` satisfies `68 * hBound ≥ 32768 * (bMax + 1)` (corresponding to
    `ρ = 32700/32768`, `1 - ρ = 68/32768`, with `+1` covering floor rounding), then
    `[-hBound, hBound]` is forward-invariant under `ssmLaneUnclipped`! -/
theorem ssm_unclipped_contraction_invariant (aQ15 bTerm h bMax hBound : Int)
    (ha0 : 0 ≤ aQ15) (ha1 : aQ15 ≤ SSM_A_MAX_Q15)
    (hb0 : -bMax ≤ bTerm) (hb1 : bTerm ≤ bMax)
    (_hB0 : 0 ≤ bMax) (hH0 : 0 ≤ hBound)
    (hball : 32768 * (bMax + 1) ≤ 68 * hBound)
    (hh0 : -hBound ≤ h) (hh1 : h ≤ hBound) :
    -hBound ≤ ssmLaneUnclipped aQ15 bTerm h ∧ ssmLaneUnclipped aQ15 bTerm h ≤ hBound := by
  have hD : (0 : Int) < SSM_Q15_DEN := by unfold SSM_Q15_DEN; omega
  have hmul_hi : aQ15 * h ≤ SSM_A_MAX_Q15 * hBound := by
    have h1 : aQ15 * h ≤ aQ15 * hBound := Int.mul_le_mul_of_nonneg_left hh1 ha0
    have h2 : aQ15 * hBound ≤ SSM_A_MAX_Q15 * hBound := Int.mul_le_mul_of_nonneg_right ha1 hH0
    exact Int.le_trans h1 h2
  have hmul_lo : -(SSM_A_MAX_Q15 * hBound) ≤ aQ15 * h := by
    have h1 : aQ15 * (-hBound) ≤ aQ15 * h := Int.mul_le_mul_of_nonneg_left hh0 ha0
    have h2 : -(SSM_A_MAX_Q15 * hBound) ≤ aQ15 * (-hBound) := by
      have h3 : aQ15 * hBound ≤ SSM_A_MAX_Q15 * hBound := Int.mul_le_mul_of_nonneg_right ha1 hH0
      rw [Int.mul_neg]
      omega
    exact Int.le_trans h2 h1
  have hq_le := Int.ediv_mul_le (aQ15 * h) (show SSM_Q15_DEN ≠ 0 by unfold SSM_Q15_DEN; omega)
  have hq_hi := Int.lt_ediv_add_one_mul_self (aQ15 * h) hD
  unfold ssmLaneUnclipped SSM_Q15_DEN SSM_A_MAX_Q15 at *
  have hdiv_hi : (aQ15 * h) / 32768 ≤ hBound - bMax := by
    by_cases hle : (aQ15 * h) / 32768 ≤ hBound - bMax
    · exact hle
    · have hge : hBound - bMax + 1 ≤ (aQ15 * h) / 32768 := by omega
      have hstep : (hBound - bMax + 1) * 32768 ≤ ((aQ15 * h) / 32768) * 32768 :=
        Int.mul_le_mul_of_nonneg_right hge (by omega)
      omega
  have hdiv_lo : -(hBound - bMax) ≤ (aQ15 * h) / 32768 := by
    by_cases hle : -(hBound - bMax) ≤ (aQ15 * h) / 32768
    · exact hle
    · have hge : (aQ15 * h) / 32768 + 1 ≤ -(hBound - bMax) := by omega
      have hstep : ((aQ15 * h) / 32768 + 1) * 32768 ≤ (-(hBound - bMax)) * 32768 :=
        Int.mul_le_mul_of_nonneg_right hge (by omega)
      omega
  omega

/-- **Theorem 4 (`ssmRunUnclipped_bounded`)**:
    Multi-step induction: every rollout of arbitrary length `bs` with `|b| ≤ bMax`
    stays strictly inside the absorbing ball `[-hBound, hBound]`. -/
theorem ssmRunUnclipped_bounded (aQ15 h0 bMax hBound : Int) (bs : List Int)
    (ha0 : 0 ≤ aQ15) (ha1 : aQ15 ≤ SSM_A_MAX_Q15)
    (hB0 : 0 ≤ bMax) (hH0 : 0 ≤ hBound)
    (hball : 32768 * (bMax + 1) ≤ 68 * hBound)
    (hh0 : -hBound ≤ h0) (hh1 : h0 ≤ hBound)
    (hbs : ∀ b ∈ bs, -bMax ≤ b ∧ b ≤ bMax) :
    -hBound ≤ ssmRunUnclipped aQ15 h0 bs ∧ ssmRunUnclipped aQ15 h0 bs ≤ hBound := by
  induction bs generalizing h0 with
  | nil => exact ⟨hh0, hh1⟩
  | cons b rest ih =>
    simp only [ssmRunUnclipped, List.foldl_cons]
    have hb := hbs b (List.mem_cons_self ..)
    have hnext := ssm_unclipped_contraction_invariant aQ15 b h0 bMax hBound
      ha0 ha1 hb.1 hb.2 hB0 hH0 hball hh0 hh1
    exact ih (ssmLaneUnclipped aQ15 b h0) hnext.1 hnext.2
      (fun x hx => hbs x (List.mem_cons_of_mem _ hx))

/-- **Theorem 5 (`ssm_width_contraction_step`)**:
    S4 sparse summary width bound (§S4): for any input interval `[lo, hi]` with width
    `w = hi - lo ≥ 0`, one step of `ssmLaneStep` contracts output width to at most
    `floor((32700 * w + 32767) / 32768)`. -/
theorem ssm_width_contraction_step (aQ15 bTerm lo hi : Int)
    (ha0 : 0 ≤ aQ15) (ha1 : aQ15 ≤ SSM_A_MAX_Q15) (hle : lo ≤ hi) :
    0 ≤ ssmLaneStep aQ15 bTerm hi - ssmLaneStep aQ15 bTerm lo ∧
    ssmLaneStep aQ15 bTerm hi - ssmLaneStep aQ15 bTerm lo ≤
      (SSM_A_MAX_Q15 * (hi - lo) + (SSM_Q15_DEN - 1)) / SSM_Q15_DEN := by
  have hD : (0 : Int) < SSM_Q15_DEN := by unfold SSM_Q15_DEN; omega
  have hdiff_nonneg : 0 ≤ hi - lo := by omega
  have hmul_le : aQ15 * lo ≤ aQ15 * hi := Int.mul_le_mul_of_nonneg_left hle ha0
  have hmul_diff : aQ15 * hi - aQ15 * lo ≤ SSM_A_MAX_Q15 * (hi - lo) := by
    have heq : aQ15 * hi - aQ15 * lo = aQ15 * (hi - lo) := (Int.mul_sub aQ15 hi lo).symm
    rw [heq]
    exact Int.mul_le_mul_of_nonneg_right ha1 hdiff_nonneg
  -- Floor monotonicity: `(a*lo)/D ≤ (a*hi)/D`
  have hqlo := Int.ediv_mul_le (aQ15 * lo) (show SSM_Q15_DEN ≠ 0 by unfold SSM_Q15_DEN; omega)
  have hqlo_hi := Int.lt_ediv_add_one_mul_self (aQ15 * lo) hD
  have hqhi := Int.ediv_mul_le (aQ15 * hi) (show SSM_Q15_DEN ≠ 0 by unfold SSM_Q15_DEN; omega)
  have hqhi_hi := Int.lt_ediv_add_one_mul_self (aQ15 * hi) hD
  have hmono : (aQ15 * lo) / SSM_Q15_DEN ≤ (aQ15 * hi) / SSM_Q15_DEN := by
    by_cases hle' : (aQ15 * lo) / SSM_Q15_DEN ≤ (aQ15 * hi) / SSM_Q15_DEN
    · exact hle'
    · have hge : (aQ15 * hi) / SSM_Q15_DEN + 1 ≤ (aQ15 * lo) / SSM_Q15_DEN := by omega
      have hs := Int.mul_le_mul_of_nonneg_right hge (by omega : (0 : Int) ≤ SSM_Q15_DEN)
      omega
  -- Difference of floors is at most `floor((a*(hi-lo) + D - 1)/D)`
  have hq_diff : (aQ15 * hi) / SSM_Q15_DEN - (aQ15 * lo) / SSM_Q15_DEN ≤
      (SSM_A_MAX_Q15 * (hi - lo) + (SSM_Q15_DEN - 1)) / SSM_Q15_DEN := by
    have hnum_le : ((aQ15 * hi) / SSM_Q15_DEN - (aQ15 * lo) / SSM_Q15_DEN) * SSM_Q15_DEN ≤
        SSM_A_MAX_Q15 * (hi - lo) + (SSM_Q15_DEN - 1) := by
      have hsub_mul : ((aQ15 * hi) / SSM_Q15_DEN - (aQ15 * lo) / SSM_Q15_DEN) * SSM_Q15_DEN =
          ((aQ15 * hi) / SSM_Q15_DEN) * SSM_Q15_DEN - ((aQ15 * lo) / SSM_Q15_DEN) * SSM_Q15_DEN :=
        Int.sub_mul _ _ _
      have hlo_bound : ((aQ15 * lo) / SSM_Q15_DEN + 1) * SSM_Q15_DEN =
          ((aQ15 * lo) / SSM_Q15_DEN) * SSM_Q15_DEN + SSM_Q15_DEN := by
        rw [Int.add_mul, Int.one_mul]
      omega
    have hq_rhs_hi := Int.lt_ediv_add_one_mul_self
      (SSM_A_MAX_Q15 * (hi - lo) + (SSM_Q15_DEN - 1)) hD
    by_cases hle' : (aQ15 * hi) / SSM_Q15_DEN - (aQ15 * lo) / SSM_Q15_DEN ≤
        (SSM_A_MAX_Q15 * (hi - lo) + (SSM_Q15_DEN - 1)) / SSM_Q15_DEN
    · exact hle'
    · have hge : (SSM_A_MAX_Q15 * (hi - lo) + (SSM_Q15_DEN - 1)) / SSM_Q15_DEN + 1 ≤
          (aQ15 * hi) / SSM_Q15_DEN - (aQ15 * lo) / SSM_Q15_DEN := by omega
      have hs := Int.mul_le_mul_of_nonneg_right hge (by omega : (0 : Int) ≤ SSM_Q15_DEN)
      omega
  unfold ssmLaneStep ssmLaneUnclipped sat16 I16_MIN I16_MAX
  omega

/-- **Theorem 6 (`ssm_reassociation_counterexample`)**:
    Exact S4 counterexample proving naive Q15 affine-pair reassociation is unsound:
    for `a = 24576, b = 0, x = 2`, two exact steps give `2 → 1 → 0`, whereas
    squaring `a_sq = (24576 * 24576) / 32768 = 18432` gives `1 ≠ 0`. -/
theorem ssm_reassociation_counterexample :
    let exactTwo := ssmLaneStep 24576 0 (ssmLaneStep 24576 0 2)
    let aSq := (24576 * 24576) / SSM_Q15_DEN
    let reassociated := ssmLaneStep aSq 0 2
    exactTwo = 0 ∧ aSq = 18432 ∧ reassociated = 1 ∧ exactTwo ≠ reassociated := by decide

/-! ## 2. `BlanketScope` Isolation of Latent Predictor from Hidden Physical State -/

/-- Hidden physical world state outside the agent's `BlanketScope`
    (occluded voxels, other agents' private memory, text shelves behind stone walls). -/
structure HiddenPhysicalState where
  occludedRockMass : Int
  peerPrivateSeed : Int
  libraryShelfDigest : UInt64
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Permitted 24-lane `sensorium[a]` packet inside `BlanketScope.agent`. -/
structure Sensorium24 where
  lanes : List Int
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Runtime state coupling hidden physical world with agent-private `BlanketScope` inputs. -/
structure SsmJepaRuntime where
  hiddenWorld : HiddenPhysicalState
  sensorium : Sensorium24
  latentH : List Int
  actionId : Nat
  aCoeffs : List Int
  bCoeffs : List Int
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Pure-integer latent predictor operating strictly inside `BlanketScope.agent`:
    reads ONLY `(sensorium, latentH, actionId, aCoeffs, bCoeffs)`. -/
def predictLatentNext (rt : SsmJepaRuntime) : List Int :=
  let n := rt.latentH.length
  (List.range n).map fun i =>
    let h := rt.latentH[i]?.getD 0
    let a := rt.aCoeffs[i]?.getD 0
    let b := rt.bCoeffs[i]?.getD 0
    let u := rt.sensorium.lanes[i % max 1 rt.sensorium.lanes.length]?.getD 0 + (rt.actionId : Int)
    ssmLaneStepInput a b h u

/-- Extract only the authorized `BlanketScope`-internal view of `SsmJepaRuntime`. -/
def blanketView (rt : SsmJepaRuntime) : Sensorium24 × List Int × Nat × List Int × List Int :=
  (rt.sensorium, rt.latentH, rt.actionId, rt.aCoeffs, rt.bCoeffs)

/-- **Theorem 7 (`ssmJepa_blanket_isolation`)**:
    Proved directly via `WrelaVerify.History.Sufficient`:
    `blanketView` is sufficient for `predictLatentNext`. Arbitrary mutations to
    `hiddenWorld` produce bit-identical latent predictions! -/
theorem ssmJepa_blanket_isolation :
    History.Sufficient blanketView predictLatentNext := by
  intro r1 r2 hview
  unfold blanketView at hview
  have h1 : r1.sensorium = r2.sensorium := congrArg Prod.fst hview
  have h2 : r1.latentH = r2.latentH := congrArg (fun p => p.2.1) hview
  have h3 : r1.actionId = r2.actionId := congrArg (fun p => p.2.2.1) hview
  have h4 : r1.aCoeffs = r2.aCoeffs := congrArg (fun p => p.2.2.2.1) hview
  have h5 : r1.bCoeffs = r2.bCoeffs := congrArg (fun p => p.2.2.2.2) hview
  unfold predictLatentNext
  rw [h1, h2, h3, h4, h5]

/-- Corollary: arbitrary hidden world states yield identical latent predictions. -/
theorem ssmJepa_hidden_world_invariant (w1 w2 : HiddenPhysicalState)
    (sens : Sensorium24) (h : List Int) (act : Nat) (as bs : List Int) :
    predictLatentNext ⟨w1, sens, h, act, as, bs⟩ =
    predictLatentNext ⟨w2, sens, h, act, as, bs⟩ :=
  ssmJepa_blanket_isolation ⟨w1, sens, h, act, as, bs⟩ ⟨w2, sens, h, act, as, bs⟩ rfl

/-! ## 3. Structural Zero-Text Stage-0 Provenance & `SsmJepaPriorCert` -/

/-- Explicit channel classification for Stage-0 dataset provenance (NO self-asserted bool!). -/
inductive Stage0ChannelTag where
  | sensorium24Optics
  | sensorium24Geometry
  | sensorium24Modality
  | body21ActionTape
  -- Forbidden channels for zero-text Stage-0 pretraining:
  | textGlyph
  | tutorAcoustic
  | shapedReward
  | socialMetadata
  | privateModelWeights
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Only raw physical sensory & body-action channels are permitted in Stage-0 provenance. -/
def isZeroTextChannel : Stage0ChannelTag → Bool
  | .sensorium24Optics   => true
  | .sensorium24Geometry => true
  | .sensorium24Modality => true
  | .body21ActionTape    => true
  | .textGlyph           => false
  | .tutorAcoustic       => false
  | .shapedReward        => false
  | .socialMetadata      => false
  | .privateModelWeights => false

/-- Check that `scope` is strictly `BlanketScope.agent _` (never `.world`!). -/
def isAgentBlanketScope : BlanketScope → Bool
  | .agent _ => true
  | .world   => false

/-- Structural `SsmJepaPrior` certificate checked by the Lean kernel. -/
structure SsmJepaPriorCert where
  scope : BlanketScope
  channels : List Stage0ChannelTag
  aCoeffs : List Int
  activeLatentSpread : Nat   -- non-collapse witness: `max z - min z > 0`
  formulaBankBytes : Nat
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Kernel predicate for a valid zero-text, contractive, non-collapsed, BlanketScope-isolated prior. -/
def ValidSsmJepaPrior (c : SsmJepaPriorCert) : Prop :=
  (∃ dom, c.scope = .agent dom) ∧
  c.channels ≠ [] ∧
  (∀ ch ∈ c.channels, isZeroTextChannel ch = true) ∧
  c.aCoeffs ≠ [] ∧
  (∀ a ∈ c.aCoeffs, 0 ≤ a ∧ a ≤ SSM_A_MAX_Q15) ∧
  0 < c.activeLatentSpread ∧
  c.formulaBankBytes ≤ DEFAULT_FORMULA_BANK_MAX_BYTES

/-- Decidable Boolean checker for `SsmJepaPriorCert`. -/
def checkSsmJepaCert (c : SsmJepaPriorCert) : Bool :=
  isAgentBlanketScope c.scope &&
  !c.channels.isEmpty &&
  c.channels.all isZeroTextChannel &&
  !c.aCoeffs.isEmpty &&
  c.aCoeffs.all (fun a => decide (0 ≤ a ∧ a ≤ SSM_A_MAX_Q15)) &&
  decide (0 < c.activeLatentSpread) &&
  decide (c.formulaBankBytes ≤ DEFAULT_FORMULA_BANK_MAX_BYTES)

theorem checkSsmJepaCert_sound (c : SsmJepaPriorCert)
    (hok : checkSsmJepaCert c = true) : ValidSsmJepaPrior c := by
  unfold checkSsmJepaCert at hok
  simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff,
    List.all_eq_true, decide_eq_true_eq] at hok
  obtain ⟨⟨⟨⟨⟨⟨hscope, hchNe⟩, hchAll⟩, haNe⟩, haAll⟩, hspread⟩, hbytes⟩ := hok
  have hdom : ∃ dom, c.scope = .agent dom := by
    cases hs : c.scope with
    | world => simp [isAgentBlanketScope, hs] at hscope
    | agent dom => exact ⟨dom, rfl⟩
  exact ⟨hdom, hchNe, hchAll, haNe, haAll, hspread, hbytes⟩

instance : CertGoal SsmJepaPriorCert where
  Valid := ValidSsmJepaPrior

instance : CertChecker SsmJepaPriorCert Unit where
  check c _ := checkSsmJepaCert c
  sound c _ h := checkSsmJepaCert_sound c h

/-! ## 4. Bounded Integer Energy & Credit Accounting -/

/-- Bounded integer energy & credit ledger for `SsmJepaPrior` rollouts and rank-8 adaptation. -/
structure JepaEnergyLedger where
  energyAvail : Nat
  energySpent : Nat
  creditReserve : Nat
  totalCap : Nat
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Exact conservation & boundedness invariant for `JepaEnergyLedger`. -/
def LedgerConserved (l : JepaEnergyLedger) : Prop :=
  l.energyAvail + l.energySpent + l.creditReserve = l.totalCap

/-- Authorized operations on the JEPA energy/credit ledger. -/
inductive JepaLedgerOp where
  | spend (cost : Nat)
  | drawCredit (amount : Nat)
  deriving Repr, DecidableEq, BEq, Inhabited

/-- Execute a single checked ledger operation; returns `none` (reject/defer) on overdraft. -/
def stepJepaLedger (l : JepaEnergyLedger) : JepaLedgerOp → Option JepaEnergyLedger
  | .spend cost =>
    if cost ≤ l.energyAvail then
      some { l with energyAvail := l.energyAvail - cost, energySpent := l.energySpent + cost }
    else none
  | .drawCredit amt =>
    if amt ≤ l.creditReserve then
      some { l with energyAvail := l.energyAvail + amt, creditReserve := l.creditReserve - amt }
    else none

/-- Execute a checked sequence of ledger operations, rejecting/deferring any overdrafting op
    by leaving the ledger unchanged (fail-closed) while returning whether it succeeded. -/
def stepJepaLedgerSafe (l : JepaEnergyLedger) (op : JepaLedgerOp) : JepaEnergyLedger :=
  (stepJepaLedger l op).getD l

def runJepaLedgerOps (l : JepaEnergyLedger) (ops : List JepaLedgerOp) : JepaEnergyLedger :=
  ops.foldl stepJepaLedgerSafe l

/-- **Theorem 8 (`jepa_energy_step_conserved`)**:
    Every accepted `stepJepaLedger` operation strictly preserves total energy+credit
    conservation and bounds both `energyAvail ≤ totalCap` and `energySpent ≤ totalCap`. -/
theorem jepa_energy_step_conserved (l l' : JepaEnergyLedger) (op : JepaLedgerOp)
    (hinv : LedgerConserved l) (hok : stepJepaLedger l op = some l') :
    LedgerConserved l' ∧ l'.totalCap = l.totalCap ∧
    l'.energyAvail ≤ l.totalCap ∧ l'.energySpent ≤ l.totalCap := by
  unfold LedgerConserved at *
  cases op with
  | spend cost =>
    by_cases hc : cost ≤ l.energyAvail
    · simp only [stepJepaLedger, hc, ↓reduceIte, Option.some.injEq] at hok
      subst hok
      dsimp only
      omega
    · simp [stepJepaLedger, hc] at hok
  | drawCredit amt =>
    by_cases ha : amt ≤ l.creditReserve
    · simp only [stepJepaLedger, ha, ↓reduceIte, Option.some.injEq] at hok
      subst hok
      dsimp only
      omega
    · simp [stepJepaLedger, ha] at hok

/-- **Theorem 9 (`jepa_energy_trace_conserved`)**:
    Any arbitrary finite trace of JEPA energy/credit operations (including rejected
    overdraft attempts!) strictly preserves `LedgerConserved` and boundedness. -/
theorem jepa_energy_trace_conserved (l : JepaEnergyLedger) (ops : List JepaLedgerOp)
    (hinv : LedgerConserved l) :
    let l' := runJepaLedgerOps l ops
    LedgerConserved l' ∧ l'.totalCap = l.totalCap ∧
    l'.energyAvail ≤ l.totalCap ∧ l'.energySpent ≤ l.totalCap := by
  induction ops generalizing l with
  | nil =>
    unfold LedgerConserved at hinv
    dsimp only [runJepaLedgerOps, List.foldl_nil]
    exact ⟨hinv, rfl, by omega, by omega⟩
  | cons op rest ih =>
    simp only [runJepaLedgerOps, List.foldl_cons]
    have hstep : LedgerConserved (stepJepaLedgerSafe l op) ∧
        (stepJepaLedgerSafe l op).totalCap = l.totalCap := by
      unfold stepJepaLedgerSafe
      cases h : stepJepaLedger l op with
      | none => exact ⟨hinv, rfl⟩
      | some l1 =>
        have hc := jepa_energy_step_conserved l l1 op hinv h
        exact ⟨hc.1, hc.2.1⟩
    have htail := ih (stepJepaLedgerSafe l op) hstep.1
    rw [hstep.2] at htail
    exact htail

/-! ## 5. Inhabited Positive Witnesses & Concrete Negative Counterexamples -/

def witnessValidPrior : SsmJepaPriorCert :=
  { scope := .agent "a"
    channels := [.sensorium24Optics, .sensorium24Geometry, .sensorium24Modality, .body21ActionTape]
    aCoeffs := [0, 16384, 30000, 32700]
    activeLatentSpread := 412
    formulaBankBytes := 524288 }

def witnessLedger : JepaEnergyLedger :=
  { energyAvail := 100, energySpent := 0, creditReserve := 50, totalCap := 150 }

def witnessLedgerOps : List JepaLedgerOp :=
  [.spend 40, .drawCredit 30, .spend 80, .spend 999]

/-- Positive witness: valid prior passes `checkSsmJepaCert`, SSM rollout stays bounded,
    BlanketScope isolation holds across distinct hidden worlds, and energy/credit ledger
    conserves exact totals even when an overdrafting op (`spend 999`) is rejected. -/
theorem witness_ssmjepa_positive :
    let rt1 : SsmJepaRuntime :=
      ⟨⟨10, 111, 1⟩, ⟨[100, -50, 25, 0]⟩, [500, -500, 1000, 0], 3, [32700, 24576, 16384, 0], [8192, 4096, 2048, 1024]⟩
    let rt2 : SsmJepaRuntime := { rt1 with hiddenWorld := ⟨999999, 888888, 999999⟩ }
    let lEnd := runJepaLedgerOps witnessLedger witnessLedgerOps
    checkSsmJepaCert witnessValidPrior = true ∧
    predictLatentNext rt1 = predictLatentNext rt2 ∧
    ssmLaneStep 32700 10 1000 = 1007 ∧
    ssmLaneStep 32700 10 1001 - ssmLaneStep 32700 10 1000 = 1 ∧
    lEnd.energyAvail = 10 ∧ lEnd.energySpent = 120 ∧ lEnd.creditReserve = 20 ∧
    lEnd.energyAvail + lEnd.energySpent + lEnd.creditReserve = 150 := by decide

/-- Leaky predictor illegally adding `hiddenWorld.occludedRockMass` to lane 0. -/
def leakyPredictLatent (rt : SsmJepaRuntime) : List Int :=
  match predictLatentNext rt with
  | [] => [rt.hiddenWorld.occludedRockMass]
  | x :: xs => (x + rt.hiddenWorld.occludedRockMass) :: xs

/-- **Negative Control (`neg_ssmJepa_world_leak_impossible`)**:
    Via `WrelaVerify.History.impossible`, prove that a predictor touching `hiddenWorld`
    CANNOT satisfy `History.Sufficient blanketView`! -/
theorem neg_ssmJepa_world_leak_impossible :
    ¬ History.Sufficient blanketView leakyPredictLatent := by
  let r1 : SsmJepaRuntime := ⟨⟨0, 0, 0⟩, ⟨[10]⟩, [100], 0, [16384], [1024]⟩
  let r2 : SsmJepaRuntime := ⟨⟨7, 0, 0⟩, ⟨[10]⟩, [100], 0, [16384], [1024]⟩
  apply History.impossible (view := blanketView) (key := blanketView)
    (effect := leakyPredictLatent) (fun _ _ h => h) (a := r1) (b := r2) rfl
  decide

/-- **Negative Controls (`neg_ssmjepa_controls`)**:
    1. `A_q15 = 32701` (and `-1`) rejected by `checkSsmJepaCert`.
    2. Text-contaminated (`textGlyph`) or reward-contaminated (`shapedReward`) channel rejected.
    3. Collapsed constant encoder (`activeLatentSpread = 0`) rejected.
    4. `.world` scope rejected.
    5. Over-budget weights (`> 1 MB`) rejected.
    6. Energy overdraft (`spend 101` on `avail = 100`) rejected (`stepJepaLedger = none`). -/
theorem neg_ssmjepa_controls :
    checkSsmJepaCert { witnessValidPrior with aCoeffs := [32701] } = false ∧
    checkSsmJepaCert { witnessValidPrior with aCoeffs := [-1] } = false ∧
    checkSsmJepaCert { witnessValidPrior with channels := [.sensorium24Optics, .textGlyph] } = false ∧
    checkSsmJepaCert { witnessValidPrior with channels := [.sensorium24Optics, .shapedReward] } = false ∧
    checkSsmJepaCert { witnessValidPrior with activeLatentSpread := 0 } = false ∧
    checkSsmJepaCert { witnessValidPrior with scope := .world } = false ∧
    checkSsmJepaCert { witnessValidPrior with formulaBankBytes := DEFAULT_FORMULA_BANK_MAX_BYTES + 1 } = false ∧
    stepJepaLedger witnessLedger (.spend 101) = none ∧
    stepJepaLedger witnessLedger (.drawCredit 51) = none := by decide

end WrelaVerify.SsmJepaCert
