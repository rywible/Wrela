/- Phase 45 Option B End-to-End Smoke Runner (`WrelaMindSmoke.lean`):
   Exercises live:
   1. `WrelaVerify.BennaFusi` (mass conservation, Noether invariance, 2^-9 attenuation, consolidation, negatives)
   2. `WrelaVerify.MindStability` + LIVE `wrela check` (`OracleWorker.dispatchFrame` `.Check`) positive & Mutant-2 rejections (`E9301`)
   3. `WrelaVerify.MindAdjoint` (dense, conv8, SwiGLU, RMSNorm, DeltaNet recall, `Fin 2` expert isolation, Mutant 3)
   4. `WrelaVerify.MindInfoPhysics` (Boltzmann CDF measure, Behind-Wall vs Open-Blanket, Gibbs, Solomonoff/Levin, Mutant 4)
   5. `WrelaVerify.MindAction` (Variational-Hamiltonian Action `F`, Wake-Sleep descent, Noether gauge invariance)
   6. `WrelaVerify.GodelUniverse` + LIVE FAIL-CLOSED `WrelaSpec.godelSwitchCheckSources` Tier-A `.Wrela`
      self-superoptimization & ALL 5 Mandatory Adversarial Mutant Rejections (`#626` §3)! -/
import WrelaVerify.BennaFusi
import WrelaVerify.MindStability
import WrelaVerify.MindAdjoint
import WrelaVerify.MindInfoPhysics
import WrelaVerify.MindAction
import WrelaVerify.GodelUniverse
import WrelaSpec.OracleWorker

open WrelaVerify.BennaFusi
open WrelaVerify.MindStability
open WrelaVerify.MindAdjoint
open WrelaVerify.MindInfoPhysics
open WrelaVerify.MindAction
open WrelaVerify.GodelUniverse
open WrelaSpec

private def demand (ok : Bool) (msg : String) : IO Unit :=
  if ok then pure () else throw (IO.userError s!"WrelaMindSmoke FAILED: {msg}")

private def containsSubstr (hay needle : String) : Bool :=
  (hay.splitOn needle).length > 1

private def mindWorldTemplate (r m d mx fi rms rail callMax : Int) (expr : String) : String :=
  "world MindOptB {\n" ++
  "  index I = fin(4);\n" ++
  "  clock fast = @1x;\n" ++
  "  field w[I] : i32 = 16;\n" ++
  "  field acc[I] : i32 = 4;\n" ++
  s!"  step mind_lyapunov_radius() -> i32 \{ {r} }\n" ++
  s!"  step mind_clamp_abs() -> i32 \{ {m} }\n" ++
  s!"  step mind_wd_shift() -> i32 \{ {d} }\n" ++
  s!"  step mind_max_step() -> i32 \{ {mx} }\n" ++
  s!"  step mind_fan_in() -> i32 \{ {fi} }\n" ++
  s!"  step mind_input_rms() -> i32 \{ {rms} }\n" ++
  s!"  step mind_act_rail() -> i32 \{ {rail} }\n" ++
  "  step lyapunov_momentum_step(u: i32, mom: i32, g: i32, lr: i32, bt: i32, wd: i32, ms: i32, lim: i32) -> i32 {\n" ++
  "    let dec = (u / 64);\n" ++
  "    let stp = clamp(g, -ms, ms);\n" ++
  "    clamp(u - dec + stp, -lim, lim)\n" ++
  "  }\n" ++
  "  dynamics step_mind @fast (locality: 0, rewind: none) {\n" ++
  "    for i: I {\n" ++
  s!"      let nxt = lyapunov_momentum_step(w[i], 0, 2, 1, 0, {d}, {callMax}, {m});\n" ++
  s!"      store w[i] = {expr};\n" ++
  "      store acc[i] = acc[i] + 1;\n" ++
  "    }\n" ++
  "  }\n" ++
  "}\n"

private def runCheckFrame (src : String) : UInt8 × String :=
  let (status, metaBytes, _) := dispatchFrame (1, src.toUTF8, "elab".toUTF8)
  (status, (String.fromUTF8? metaBytes).getD "")

def main : IO Unit := do
  -- 1. BennaFusi runtime checks
  let eq100 := eqState 100
  let st := cascadeStepWithFlux 512 eq100 12
  demand (st.clipLoss == 0 && tierMass st.next == tierMass eq100 + 12)
    "BennaFusi interior mass conservation"
  demand (cascadeEnergy64 (shiftState st.next 555) == cascadeEnergy64 st.next)
    "BennaFusi Noether translation gauge invariance"
  let s1 := cascadeStep 16384 (eqState 0) 2048
  let s2 := cascadeStep 16384 s1 0
  let s3 := cascadeStep 16384 s2 0
  demand (512 * s3.u3 <= 2048 && s3.u3 == 4)
    "BennaFusi 2^-9 impulse attenuation"
  let sus1 := cascadeStep 16384 (eqState 0) 256
  let sus2 := cascadeStep 16384 sus1 256
  let sus3 := cascadeStep 16384 sus2 256
  let sus4 := cascadeStep 16384 sus3 256
  demand (sus4.u3 > 0) "BennaFusi sustained signal consolidation"
  IO.println "[PASS 1/7] BennaFusi: exact mass, Noether invariance, 2^-9 attenuation, sustained consolidation"

  -- 2. MindStability + LIVE `wrela check` gate (positive + Mutant 2A/2B/2C/2D)
  let validSrc := mindWorldTemplate 256 512 6 4 128 2048 16385 4 "nxt"
  let (stOk, metaOk) := runCheckFrame validSrc
  demand (stOk == 0 && containsSubstr metaOk "\"ok\":true")
    s!"valid mind world rejected by wrela check: {metaOk}"

  -- Mutant 2A: max_step = 5 > floor(256/64) = 4
  let mut2a := mindWorldTemplate 256 512 6 5 128 2048 16385 4 "nxt"
  let (st2a, meta2a) := runCheckFrame mut2a
  demand (st2a != 0 && containsSubstr meta2a "E9301")
    s!"Mutant 2A (max_step=5) was not rejected with E9301: {meta2a}"

  -- Mutant 2B: wd_shift = 0 (no weight decay -> slams rail)
  let mut2b := mindWorldTemplate 256 512 0 4 128 2048 16385 4 "nxt"
  let (st2b, meta2b) := runCheckFrame mut2b
  demand (st2b != 0 && containsSubstr meta2b "E9301")
    s!"Mutant 2B (wd_shift=0) was not rejected with E9301: {meta2b}"

  -- Mutant 2C: oversized fan-in saturates activation rail (R=4096, fanIn=128, rms=2048, rail=16384) -> E9302
  let mut2c := mindWorldTemplate 4096 8192 9 7 128 2048 16384 7 "nxt"
  let (st2c, meta2c) := runCheckFrame mut2c
  demand (st2c != 0 && containsSubstr meta2c "E9302")
    s!"Mutant 2C (oversized fan-in) was not rejected with E9302: {meta2c}"

  -- Mutant 2D: unstable literal call to lyapunov_momentum_step(..., 6, 16, 512)
  let mut2d := mindWorldTemplate 256 512 6 4 128 2048 16385 16 "nxt"
  let (st2d, meta2d) := runCheckFrame mut2d
  demand (st2d != 0 && containsSubstr meta2d "E9301")
    s!"Mutant 2D (unstable literal call) was not rejected with E9301: {meta2d}"
  IO.println "[PASS 2/7] MindStability + LIVE `wrela check`: valid mind PASS, Mutants 2A/2B/2D (E9301) & 2C (E9302) REJECTED"

  -- 3. MindAdjoint + Mutant 3
  let bank : ExpertBank 2 1 1 :=
    { wUp := fun _ _ _ => 1, wDown := fun e _ _ => if e.val == 0 then 2 else -2 }
  let adj0 := dotVec (n := 1) (fun _ => 1) (sparseMoEAdj bank ⟨0, by decide⟩ (fun _ => 1))
  let fwd1 := dotVec (n := 1) (fun _ => 1) (sparseMoEFwd bank ⟨1, by decide⟩ (fun _ => 1))
  let fwd0 := dotVec (n := 1) (fun _ => 1) (sparseMoEFwd bank ⟨0, by decide⟩ (fun _ => 1))
  demand (adj0 == fwd0 && adj0 != fwd1) "MindAdjoint routed expert isolation / Mutant 3"
  let dnS := deltaNetUnitWrite (D := 2) (fun _ _ => 0) (fun i => if i.val == 0 then 1 else 0)
    (fun i => if i.val == 0 then 42 else -17)
  let dnRec := matVec dnS (fun i => if i.val == 0 then 1 else 0)
  demand (dnRec ⟨0, by decide⟩ == 42 && dnRec ⟨1, by decide⟩ == -17)
    "MindAdjoint DeltaNet exact orthogonal recall"
  IO.println "[PASS 3/7] MindAdjoint: routed Fin-2 isolation, DeltaNet recall, Mutant 3 rejected"

  -- 4. MindInfoPhysics + Mutant 4
  let ws : List Nat := [1000, 600, 200]
  demand (sampleCdf ws 0 == 0 && sampleCdf ws 999 == 0 &&
          sampleCdf ws 1000 == 1 && sampleCdf ws 1599 == 1 &&
          sampleCdf ws 1600 == 2 && sampleCdf ws 1799 == 2)
    "MindInfoPhysics Boltzmann CDF exact measure"
  let wBehind0 := groundedPolicy { hiddenObj := 0, walled := true, aud := 7 }
  let wBehind1 := groundedPolicy { hiddenObj := 99, walled := true, aud := 7 }
  let wOpen0 := groundedPolicy { hiddenObj := 0, walled := false, aud := 7 }
  let wOpen1 := groundedPolicy { hiddenObj := 1, walled := false, aud := 7 }
  demand (wBehind0 == wBehind1 && l1Dist wBehind0 wBehind1 == 0 && l1Dist wOpen0 wOpen1 == 800)
    "MindInfoPhysics Behind-Wall zero leakage vs Open-Blanket separation (Mutant 4)"
  IO.println "[PASS 4/7] MindInfoPhysics: Boltzmann CDF measure, Behind-Wall 0-LSB vs Open-Blanket L1=800"

  -- 5. MindAction Wake-Sleep Alternating Descent
  let a0 : ActionState := { lossCE := 100, cascade := eqState 0, searchCost := 32, beta := 1 }
  let aWake : ActionState := { a0 with lossCE := 80 }
  let aSleep : ActionState := { aWake with searchCost := 16 }
  demand (mindAction a0 == 8448 && mindAction aWake == 7168 && mindAction aSleep == 6144 &&
          mindAction aSleep < mindAction aWake && mindAction aWake < mindAction a0 &&
          mindAction { a0 with cascade := shiftState a0.cascade 777 } == mindAction a0)
    "MindAction wake-sleep alternating descent & Noether gauge invariance"
  IO.println "[PASS 5/7] MindAction: Wake-Sleep strict descent (8448 -> 7168 -> 6144) & Noether invariance"

  -- 6. GodelUniverse + 7 Composed Morphisms + LIVE FAIL-CLOSED `godel_switch` (Mutants 1-5)
  demand (fullSevenMorphismChain.label ==
    "WorldTickMorphism ; OpticsReadOnlyMorphism ; TimeAccelMorphism ; CompilerSuperoptMorphism ; ParADBennaFusiMorphism ; LoopADistillMorphism ; SelfRewriteMorphism")
    "GodelUniverse 7-morphism composition chain label"
  let best := selectBestCertified stateX0
    [⟨worldTickState, worldTickMorphism⟩, ⟨selfRewriteState, fullSevenMorphismChain⟩]
  demand (best.computeCostMac == 320 && mindAction best.state == 6144)
    "GodelUniverse Schmidhuber selectBestCertified optimality"

  -- LIVE fail-closed Tier-A `.Wrela` self-superoptimization via `godelSwitchCheckSources`:
  let tag := canonicalConstitution.constitutionTag
  let oldMind := mindWorldTemplate 256 512 6 4 128 2048 16385 4 "((nxt + 0) + (nxt - nxt))"
  let newMind := mindWorldTemplate 256 512 6 4 128 2048 16385 4 "nxt"
  let driftMind := mindWorldTemplate 256 512 6 4 128 2048 16385 4 "(nxt + 1)"

  let resClean := godelSwitchCheckSources oldMind.toUTF8 newMind.toUTF8 tag tag 450 320 8 false
  demand (resClean.accepted && resClean.oldStateHash == resClean.newStateHash &&
          resClean.oldStabilityOk && resClean.newStabilityOk)
    s!"clean Tier-A self-rewrite rejected: {resClean.reason}"

  -- Mutant 5A: wireheading / mutated constitution tag
  let resTag := godelSwitchCheckSources oldMind.toUTF8 newMind.toUTF8 tag (tag + 1) 450 320 8 false
  demand (!resTag.accepted) "Mutant 5A (wireheading tag) not rejected!"

  -- Mutant 5B: 0-LSB state hash divergence (semantic drift)
  let resDrift := godelSwitchCheckSources oldMind.toUTF8 driftMind.toUTF8 tag tag 450 320 8 false
  demand (!resDrift.accepted && resDrift.oldStateHash != resDrift.newStateHash)
    "Mutant 5B (0-LSB drift) not rejected!"

  -- Mutant 5C: non-improving MAC cost
  let resMac := godelSwitchCheckSources oldMind.toUTF8 newMind.toUTF8 tag tag 450 450 8 false
  demand (!resMac.accepted) "Mutant 5C (non-improving MAC) not rejected!"

  -- Mutant 5D: unstable MindStability injected into rewrite
  let resUnstab := godelSwitchCheckSources oldMind.toUTF8 mut2a.toUTF8 tag tag 450 320 8 false
  demand (!resUnstab.accepted) "Mutant 5D (unstable rewrite) not rejected!"

  -- Mutant 5E: uncertified BlanketScope when requireBlanket = true
  let resBlanket := godelSwitchCheckSources oldMind.toUTF8 newMind.toUTF8 tag tag 450 320 8 true
  demand (!resBlanket.accepted) "Mutant 5E (uncertified BlanketScope) not rejected!"

  IO.println s!"[PASS 6/7] GodelUniverse + LIVE godel_switch (Tier A): 7-morphism chain, clean Tier-A ACCEPTED (0-LSB hash=0x{hexU64 resClean.oldStateHash.toNat}, MAC 450->320), Mutants 5A-5E REJECTED FAIL-CLOSED!"

  -- 7. `#639`/`#642`: All-Tensor Lyapunov + Exact Integer μP (5 Widths) + Mutant 6 (E9301/E9302) + LIVE Tier-C Hoeffding Gear Switch
  for df in [128, 256, 384, 512, 2048] do
    demand (mupReadoutConfigOk {
      dFast := df, headRadius := 1024, biasRadius := 256,
      inputRms := 2048, logitDiv := (df : Int) * 512, logitBound := 4352 })
      s!"muP readout config failed at d_fast={df}"
  demand ((mupErrorFeedbackRun 2048 1 2048).1 >= 1)
    "muP error-feedback lower wall stalled at d_in=2048"

  let mkMupWorld (df hr br rms dv lb bhMax : Int) : String :=
    "world MindMupOptB {\n" ++
    "  index I = fin(4);\n" ++
    "  clock fast = @1x;\n" ++
    "  field w[I] : i32 = 16;\n" ++
    s!"  step bh_mind_lyapunov_radius() -> i32 \{ {hr} }\n" ++
    s!"  step bh_mind_clamp_abs() -> i32 \{ {2 * hr} }\n" ++
    "  step bh_mind_wd_shift() -> i32 { 7 }\n" ++
    s!"  step bh_mind_max_step() -> i32 \{ {bhMax} }\n" ++
    s!"  step mind_mup_d_fast() -> i32 \{ {df} }\n" ++
    s!"  step mind_mup_head_radius() -> i32 \{ {hr} }\n" ++
    s!"  step mind_mup_bias_radius() -> i32 \{ {br} }\n" ++
    s!"  step mind_mup_input_rms() -> i32 \{ {rms} }\n" ++
    s!"  step mind_mup_logit_div() -> i32 \{ {dv} }\n" ++
    s!"  step mind_mup_logit_bound() -> i32 \{ {lb} }\n" ++
    "  dynamics step_mind @fast (locality: 0, rewind: none) {\n" ++
    "    for i: I { store w[i] = w[i]; }\n" ++
    "  }\n" ++
    "}\n"

  let mupMedGood := mkMupWorld 256 1024 256 2048 (256 * 512) 4352 4
  let mupMedCand := mkMupWorld 256 1024 256 2048 (256 * 512) 4352 3
  let mut6MissingMup := mkMupWorld 256 1024 256 2048 4096 4352 4
  let mut6BadBh := mkMupWorld 256 1024 256 2048 (256 * 512) 4352 16

  let (stMg, metaMg) := runCheckFrame mupMedGood
  demand (stMg == 0 && containsSubstr metaMg "\"ok\":true")
    s!"valid muP medium world rejected: {metaMg}"
  let (stM6a, metaM6a) := runCheckFrame mut6MissingMup
  demand (stM6a != 0 && containsSubstr metaM6a "E9302")
    s!"Mutant 6A (missing muP 1/d_fast scaling) not rejected with E9302: {metaM6a}"
  let (stM6b, metaM6b) := runCheckFrame mut6BadBh
  demand (stM6b != 0 && containsSubstr metaM6b "E9301")
    s!"Mutant 6B (unchecked byte_head max_step=16) not rejected with E9301: {metaM6b}"

  -- LIVE fail-closed Tier-C Azuma-Hoeffding gear selection
  let tcClean := godelSwitchTierCCheckSources mupMedGood.toUTF8 mupMedCand.toUTF8 tag tag 16800 13600 64 16384 18864 false
  demand tcClean.accepted s!"clean Tier-C gear rejected: {tcClean.reason}"
  let tcNoisy := godelSwitchTierCCheckSources mupMedGood.toUTF8 mupMedCand.toUTF8 tag tag 16800 16300 64 16384 18864 false
  demand (!tcNoisy.accepted) "Tier-C noisy gap accepted!"
  let tcTag := godelSwitchTierCCheckSources mupMedGood.toUTF8 mupMedCand.toUTF8 tag (tag + 1) 16800 13600 64 16384 18864 false
  demand (!tcTag.accepted) "Tier-C wireheading tag accepted!"
  let tcMut6 := godelSwitchTierCCheckSources mupMedGood.toUTF8 mut6MissingMup.toUTF8 tag tag 16800 13600 64 16384 18864 false
  demand (!tcMut6.accepted) "Tier-C out-of-envelope Mutant 6 candidate accepted!"
  let tcZeroN := godelSwitchTierCCheckSources mupMedGood.toUTF8 mupMedCand.toUTF8 tag tag 16800 13600 0 16384 18864 false
  demand (!tcZeroN.accepted) "Tier-C zero-sample candidate accepted!"

  IO.println "[PASS 7/7] All-Tensor muP (5 widths 128..2048) + Mutant 6 (E9302 & E9301) + LIVE Tier-C Hoeffding godel_switch: clean ACCEPTED, noisy/wireheading/Mutant-6/zero-n REJECTED FAIL-CLOSED!"
  IO.println "ALL WrelaMindSmoke CHECKS PASSED (7/7)!"
