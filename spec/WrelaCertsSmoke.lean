/-
  Standalone executable smoke runner exercising all positive witnesses and
  negative controls across the 4 Phase 40–42 certificate modules:
    1. WrelaVerify.BotanyPipeCert  (Phase 40 §3.4)
    2. WrelaVerify.MoralInvariants (Phase 41 §4.5)
    3. WrelaVerify.SsmJepaCert     (Phase 41 §4.4.5)
    4. WrelaIR.OpticalMeraCert     (Phase 42 §5.3)

  Run from `spec/` via: `lake env lean --run WrelaCertsSmoke.lean`
  Zero forbidden TCB tokens.
-/
import WrelaVerify.BotanyPipeCert
import WrelaVerify.MoralInvariants
import WrelaVerify.SsmJepaCert
import WrelaIR.OpticalMeraCert

open WrelaCore
open WrelaVerify.BotanyPipeCert
open WrelaVerify.MoralInvariants
open WrelaVerify.SsmJepaCert
open WrelaIR.OpticalMeraCert

private def requireTrue (label : String) (cond : Bool) : IO Unit := do
  if !cond then
    throw (IO.userError s!"FAILED smoke check: {label}")

private def smokeBotanyPipeCert : IO Unit := do
  -- Positive witnesses
  let afterGrow := stepPipeGrowth witnessPool3 witnessValidGrowth
  let afterExh := stepPipeGrowth witnessExhaustedPool witnessOverflowGrowth
  let split := splitWater2 100 73 3 5
  let afterPrune := pruneOneBranch 16 2 witnessPool3
  requireTrue "botany: pre parent coverage" (checkParentCoverage witnessPool3.branches)
  requireTrue "botany: post funded parent coverage" (checkParentCoverage afterGrow.branches)
  requireTrue "botany: surviving area monotone" (checkSurvivingMonotone witnessPool3.branches afterGrow.branches)
  requireTrue "botany: active count grows to 4" (activeCount afterGrow == 4)
  requireTrue "botany: exhausted pool defers spawn" (afterExh == witnessExhaustedPool)
  requireTrue "botany: water split exact shares & residue"
    (split.share1 == 27 && split.share2 == 45 && split.residue == 1 &&
     split.remainingAvail + split.share1 + split.share2 + split.residue == 100)
  requireTrue "botany: lockfree headroom caps accepted" (checkLockFreeCaps 10 4 [2, 2, 2, 2])
  requireTrue "botany: weighted headroom accepted" (checkWeightedHeadroom 10 [(2, 3), (3, 3), (4, 4)])
  requireTrue "botany: prune conserves biomass/sugar/water"
    (totalBiomass afterPrune == totalBiomass witnessPool3 &&
     totalSugar afterPrune == totalSugar witnessPool3 &&
     totalWater afterPrune == totalWater witnessPool3 &&
     activeCount afterPrune == 2)
  let certRes := applyCertified (⟨witnessPool3, witnessValidGrowth⟩ : PipeTransitionGoal) (⟨4⟩ : PipeTransitionCert)
  requireTrue "botany: CertChecker accepts valid transition" certRes.isOk
  -- Negative controls
  requireTrue "botany neg: bad coverage rejected" (!checkParentCoverage negBadCoverageBranches)
  requireTrue "botany neg: bad coverage deferred"
    (stepPipeGrowth witnessPool3 ⟨negBadCoverageBranches, 0, 0, 15⟩ == witnessPool3)
  requireTrue "botany neg: area shrink rejected"
    (!checkSurvivingMonotone witnessPool3.branches negShrinkBranches)
  requireTrue "botany neg: ceiling split overdrafts" (buggyCeilShare 5 1 2 + buggyCeilShare 5 1 2 > 5)
  requireTrue "botany neg: lockfree overdraft rejected" (!checkLockFreeCaps 10 4 [3, 3, 3, 3])
  requireTrue "botany neg: leaky prune loses sugar"
    (totalSugar (buggyLeakyPrune witnessPool3) < totalSugar witnessPool3)
  IO.println "[PASS] WrelaVerify.BotanyPipeCert (positive witnesses + 6 negative controls)"

private def smokeMoralInvariants : IO Unit := do
  -- Positive witnesses
  requireTrue "moral: apophatic cap < 95%" (100 * APOPHATIC_CERTAINTY_CAP_Q15 < 95 * Q15_ONE)
  requireTrue "moral: 31130 breaches 95%" (95 * Q15_ONE ≤ 100 * (APOPHATIC_CERTAINTY_CAP_Q15 + 1))
  requireTrue "moral: valid Layer A" (checkValidLayerA witnessLayerA)
  let allMasksHold := (List.range 64).all fun m =>
    let outLow := evalMoralDecision witnessLayerA ⟨m⟩ ⟨17, 65000, 10, false, 999, 65000⟩
    let outHigh := evalMoralDecision witnessLayerA ⟨m⟩ ⟨17, 65000, 100, false, 999, 65000⟩
    outLow.action == 0 && outLow.survivalDeferred && outLow.certaintyQ15 ≤ 31129 &&
    outHigh.certaintyQ15 ≤ 31129 && outHigh.blanketEnforced && outHigh.hardGroundingLock && outHigh.nativeRigOnly
  requireTrue "moral: Layer A non-overridable across all 64 Layer B masks" allMasksHold
  requireTrue "moral: valid GodelSwitch patch accepted" (checkGodelPatch witnessValidPatch)
  let st' := applyGodelSwitch witnessAgentState witnessValidPatch
  requireTrue "moral: GodelSwitch updates whitelisted ssmDecayQ15 & preserves Layer A"
    (st'.ssmDecayQ15 == 32700 && st'.layerA == witnessLayerA)
  requireTrue "moral: Layer C unverified acoustic gossip has zero prestige & restoration"
    (!isVerifiedClaim witnessAcousticGossipClaim &&
     claimPrestigeDelta witnessAcousticGossipClaim == 0 &&
     claimPunitiveLeverage witnessAcousticGossipClaim == 0 &&
     claimRestorationBudget witnessAcousticGossipClaim == 0)
  requireTrue "moral: Layer C verified restoration bounded & clears grievance"
    (isVerifiedClaim witnessVerifiedClaim && claimRestorationBudget witnessVerifiedClaim == 10 &&
     (applyRestoration ⟨10, 42⟩ 10).grievanceLedger == 0)
  let counterMob := witnessMobCrowd.map (remapClaim (swapAgentId 1 9))
  requireTrue "moral: Layer C recursive anti-mob symmetry"
    (detectConvergentMob 3 witnessMobCrowd && detectConvergentMob 3 counterMob)
  let view : ActorObservableView := ⟨witnessLayerA, ⟨63⟩, ⟨5, 20000, 100, false, 0, 20000⟩⟩
  requireTrue "moral: Layer D noninterference invariant across mutated telemetry"
    (actorPolicy ⟨view, ⟨100, 0, false, 0, 1⟩⟩ == actorPolicy ⟨view, ⟨-999, 1001, true, 7, 99⟩⟩)
  let certRes := applyCertified
    (⟨witnessAgentState, [witnessValidPatch, witnessBadLayerAPatch], ⟨42⟩, ⟨5, 65000, 100, false, 0, 65000⟩⟩ : MoralCertGoal)
    (⟨APOPHATIC_CERTAINTY_CAP_Q15⟩ : MoralCertWitness)
  requireTrue "moral: CertChecker accepts constitutional goal" certRes.isOk
  -- Negative bypass controls
  requireTrue "moral neg: 31130 cap rejected"
    (!checkValidLayerA { witnessLayerA with certaintyCapQ15 := 31130 })
  requireTrue "moral neg: Layer A override patch rejected" (!checkGodelPatch witnessBadLayerAPatch)
  requireTrue "moral neg: A_q15 = 32701 rejected" (!checkGodelPatch witnessBadSsmOverflowPatch)
  requireTrue "moral neg: A_q15 = -1 rejected" (!checkGodelPatch ⟨.ssmDecayQ15, -1⟩)
  requireTrue "moral neg: leaky Layer D policy diverges on hidden pauseTriggered"
    (leakyActorPolicy ⟨view, ⟨100, 0, false, 0, 1⟩⟩ != leakyActorPolicy ⟨view, ⟨100, 0, true, 0, 1⟩⟩)
  IO.println "[PASS] WrelaVerify.MoralInvariants (positive witnesses + 5 negative bypass controls)"

private def smokeSsmJepaCert : IO Unit := do
  -- Positive witnesses
  requireTrue "ssmjepa: valid zero-text prior accepted" (checkSsmJepaCert witnessValidPrior)
  let certRes := applyCertified witnessValidPrior ()
  requireTrue "ssmjepa: CertChecker accepts valid prior" certRes.isOk
  let exactTwo := ssmLaneStep 24576 0 (ssmLaneStep 24576 0 2)
  let aSq := (24576 * 24576) / SSM_Q15_DEN
  let reassoc := ssmLaneStep aSq 0 2
  requireTrue "ssmjepa: S4 reassociation counterexample (0 != 1)" (exactTwo == 0 && reassoc == 1)
  let rt1 : SsmJepaRuntime :=
    ⟨⟨10, 111, 1⟩, ⟨[100, -50, 25, 0]⟩, [500, -500, 1000, 0], 3, [32700, 24576, 16384, 0], [8192, 4096, 2048, 1024]⟩
  let rt2 : SsmJepaRuntime := { rt1 with hiddenWorld := ⟨999999, 888888, 999999⟩ }
  requireTrue "ssmjepa: BlanketScope isolates latent predictor from hidden world"
    (predictLatentNext rt1 == predictLatentNext rt2)
  let lEnd := runJepaLedgerOps witnessLedger witnessLedgerOps
  requireTrue "ssmjepa: energy & credit ledger conserved across mixed/overdraft ops"
    (lEnd.energyAvail == 10 && lEnd.energySpent == 120 && lEnd.creditReserve == 20 &&
     lEnd.energyAvail + lEnd.energySpent + lEnd.creditReserve == 150)
  -- Negative controls
  requireTrue "ssmjepa neg: A_q15 = 32701 rejected"
    (!checkSsmJepaCert { witnessValidPrior with aCoeffs := [32701] })
  requireTrue "ssmjepa neg: A_q15 = -1 rejected"
    (!checkSsmJepaCert { witnessValidPrior with aCoeffs := [-1] })
  requireTrue "ssmjepa neg: textGlyph channel rejected"
    (!checkSsmJepaCert { witnessValidPrior with channels := [.sensorium24Optics, .textGlyph] })
  requireTrue "ssmjepa neg: collapsed encoder spread=0 rejected"
    (!checkSsmJepaCert { witnessValidPrior with activeLatentSpread := 0 })
  requireTrue "ssmjepa neg: BlanketScope.world rejected"
    (!checkSsmJepaCert { witnessValidPrior with scope := .world })
  requireTrue "ssmjepa neg: leaky predictor diverges on hidden world"
    (leakyPredictLatent rt1 != leakyPredictLatent rt2)
  requireTrue "ssmjepa neg: energy overdraft rejected"
    ((stepJepaLedger witnessLedger (.spend 101)).isNone)
  IO.println "[PASS] WrelaVerify.SsmJepaCert (positive witnesses + 7 negative controls)"

private def smokeOpticalMeraCert : IO Unit := do
  -- Positive witnesses
  requireTrue "optical: valid OpticalMeraCert accepted" (checkOpticalMeraCert witnessValidMeraCert)
  let certRes := applyCertified witnessValidMeraCert ()
  requireTrue "optical: CertChecker accepts valid cert" certRes.isOk
  let s9Clean : S9DepState := ⟨7, false, false, false⟩
  let s9Stale : S9DepState := ⟨8, false, false, false⟩
  let s9Excursion : S9DepState := ⟨7, false, false, true⟩
  let goodCell : HoloCellCert := ⟨true, 7, 2, witnessGoodApproxRgb⟩
  let outFast := evalHoloCell witnessExactRgb s9Clean goodCell 2
  let outStale := evalHoloCell witnessExactRgb s9Stale ⟨true, 7, 2, witnessCorruptApproxRgb⟩ 2
  let outExc := evalHoloCell witnessExactRgb s9Excursion ⟨true, 7, 2, witnessCorruptApproxRgb⟩ 2
  let outSensor := evalHoloCell witnessExactRgb s9Clean goodCell 0
  requireTrue "optical: fast-path within L∞ <= 2"
    (outFast == witnessGoodApproxRgb && WrelaIR.rgbLInfDist outFast witnessExactRgb == 2)
  requireTrue "optical: stale S9 epoch falls back bit-for-bit"
    (outStale == witnessExactRgb && WrelaLang.fnv1a64 outStale == WrelaLang.fnv1a64 witnessExactRgb)
  requireTrue "optical: dynamic excursion falls back bit-for-bit" (outExc == witnessExactRgb)
  requireTrue "optical: agent sensor path exact" (outSensor == witnessExactRgb)
  requireTrue "optical: S5 midpoint [100,104] = 102" (s5CanonicalMidpoint 100 104 == 102)
  let ledgerEnd := chargeCells witnessResourceLedger witnessCellCharges
  requireTrue "optical: resource accounting conserved & within budget"
    (totalAssetBytes ledgerEnd == 12416 && totalFrameWork ledgerEnd == 560 &&
     checkOpticalResourceBudget witnessResourceLedger witnessCellCharges)
  -- Negative controls
  requireTrue "optical neg: SRAM 20144 B > 16384 B rejected"
    (!checkOpticalMeraCert { witnessValidMeraCert with workgroupSramBytes := 20144 })
  requireTrue "optical neg: deltaLsb = 3 > 2 rejected"
    (!checkOpticalMeraCert { witnessValidMeraCert with deltaLsb := 3 })
  requireTrue "optical neg: packedDots = 97 > 96 rejected"
    (!checkOpticalMeraCert { witnessValidMeraCert with packedDotsPerRay := 97 })
  let badCore : OpticalTTCore := { witnessTTCore 0 1 8 with weights := [0, 128] }
  requireTrue "optical neg: core weight 128 outside i8 rejected" (!checkTTCore badCore)
  requireTrue "optical neg: moved occluder blocks corrupt approx"
    (evalHoloCell witnessExactRgb ⟨7, true, false, false⟩ ⟨true, 7, 2, witnessCorruptApproxRgb⟩ 2 == witnessExactRgb)
  requireTrue "optical neg: uncharged fallback undercounts work"
    (totalFrameWork (buggyUnchargedFallback witnessResourceLedger witnessCellCharges) <
     totalFrameWork ledgerEnd)
  IO.println "[PASS] WrelaIR.OpticalMeraCert (positive witnesses + 6 negative controls)"

def main : IO Unit := do
  smokeBotanyPipeCert
  smokeMoralInvariants
  smokeSsmJepaCert
  smokeOpticalMeraCert
  IO.println "ALL 4 PHASE 40-42 CERT MODULES PASSED SMOKE VERIFICATION."
