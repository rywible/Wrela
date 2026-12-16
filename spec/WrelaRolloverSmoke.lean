/- Standalone executable smoke runner for Phase 39.5 S2 (TimeBridgeRollover)
   and S6 (HistoryJump): exercises 64-bit split-word rollover, century ticks,
   delayed queues across rollover, negative 32-bit wrap controls, exact palette
   conversion, archive/suspended-interval split refinement, speculative jump
   checking, 600+401 cross-seam first-stop screening, contiguous world-receipt
   concatenation, and concrete 64-bit FNV-1a digest-collision rejection.

   Run from spec/: `lake env lean --run WrelaRolloverSmoke.lean`
   ZERO forbidden TCB tokens. -/
import WrelaVerify.TimeBridgeRollover
import WrelaVerify.HistoryJump

open WrelaCore WrelaVerify WrelaVerify.TimeBridge WrelaVerify.TimeBridgeRollover
open WrelaVerify.History WrelaVerify.HistoryJump WrelaVerify.FirstStop

private def demand (ok : Bool) (msg : String) : IO Unit :=
  unless ok do throw (IO.userError msg)

private def checkS2 : IO Unit := do
  -- 1. 64-bit rollover boundary 2^32 - 1 -> 2^32 and century tick 63,072,000,000
  let tPre : SplitTick := ⟨0#32, BitVec.ofNat 32 (2 ^ 32 - 1)⟩
  let tWrap : SplitTick := ⟨1#32, 0#32⟩
  let tDue : SplitTick := ⟨1#32, 1#32⟩
  let tCentury := SplitTick.ofNat 63072000000
  demand (tPre.value == 2 ^ 32 - 1 && tPre.succ? == some tWrap && tWrap.value == 2 ^ 32)
    "64-bit rollover boundary"
  demand (tCentury == ⟨14#32, 2942457856#32⟩ && tCentury.value == 63072000000)
    "century split-word encoding"
  demand ((⟨BitVec.allOnes 32, BitVec.allOnes 32⟩ : SplitTick).succ?.isNone)
    "64-bit overflow stop"

  -- 2. Disjoint header-slot MemLens round-trip
  let roundtrip := (writeSplitTick 4 smallMem tCentury).bind (readSplitTick 4)
  demand (roundtrip == some tCentury) "header-slot roundtrip"

  -- 3. Periodic-clock low-word invariance across rollover
  for p in [1, 4, 16, 64] do
    demand ((tPre.value % p == 0) == (tPre.lo.toNat % p == 0) &&
            (tWrap.value % p == 0) == (tWrap.lo.toNat % p == 0) &&
            (tCentury.value % p == 0) == (tCentury.lo.toNat % p == 0))
      s!"periodic low-word invariance p={p}"

  -- 4. Full-word delayed queue across rollover + negative 32-bit wrap controls
  let item : DelayedItem Nat := ⟨tDue, 42⟩
  demand (tPre.addDelay? 2 == some tDue &&
          drainQueue tPre [item] == ([], [item]) &&
          drainQueue tWrap [item] == ([], [item]) &&
          drainQueue tDue [item] == ([item], []))
    "queued delay across rollover"
  demand (buggyLowWordLe tDue tPre == true && tDue.le tPre == false)
    "negative control: low-word early fire not exposed"
  demand (buggyLowWordLe tPre tWrap == false && tPre.le tWrap == true)
    "negative control: low-word stalled overdue item not exposed"

  -- 5. Exact palette conversion, six-tick regression, and abrupt-ramp overflow
  demand (convertCredit 7 1 21 == some 3 && convertCredit 7 1 3 == none)
    "palette conversion positive/negative"
  let rates := [3 * one, one, 3 * one, one, 3 * one, one]
  demand (stepBatchList ⟨0, 1⟩ rates == ([16666, 50000, 16667, 50000, 16667, 50000], ⟨0, 1⟩) &&
          runCredit 3 0 rates == (200000, 0))
    "six-tick alternating rate regression"
  let abrupt : TimeBridge.Cursor := ⟨1000, 0, 1, 500, 100 * one, false⟩
  demand (derivative abrupt one / (C : Int) == -12976128000 &&
          derivative abrupt one / (C : Int) < -(2 ^ 31 : Int))
    "abrupt ramp i32 overflow negative control"

  -- 6. Archive / suspended-interval split refinement across rollover
  let m0 : Mem := (writeSplitTick 4 smallMem tPre).getD smallMem
  let s1 := TimeBridge.advance rolloverLaw rolloverStartCursor rolloverFrame1
  let some sRes := TimeBridge.resume rolloverLaw s1 50000 rolloverGapFrame
    | throw (IO.userError "rollover resume failed")
  let s2 := TimeBridge.advance rolloverLaw sRes rolloverFrame2
  let events : List TimeBridge.Event :=
    [.step ⟨rolloverFrame1, s1, false⟩ m0.input,
     .gap 50000 rolloverGapFrame,
     .step ⟨rolloverFrame2, s2, false⟩ m0.input]
  let some (ms, last) := play rolloverStep rolloverLaw rolloverStartCursor m0 events
    | throw (IO.userError "rollover paced play failed")
  let pol : Policy Mem Nat Unit Unit := ⟨fun _ _ => none, fun n _ _ => (n + 1, [])⟩
  let h0 : History.Cursor Mem Nat Unit Unit := ⟨⟨m0, 0, []⟩, [], []⟩
  let hMid := History.advance pol (load rolloverStep) h0 [m0.input]
  let hEnd := History.advance pol (load rolloverStep) hMid [m0.input]
  demand (ms.length == 2 && last.ticks == 2 ^ 32 + 1 &&
          History.check ⟨pol, load rolloverStep, h0, tape events, hEnd⟩ &&
          readSplitTick 4 hMid.state.world == some tWrap &&
          readSplitTick 4 hEnd.state.world == some tDue)
    "archive split across rollover + pause"
  IO.println "S2 TimeBridgeRollover smoke passed (rollover, century, queues, palettes, archive split)."

private def checkS6 : IO Unit := do
  -- 1. Concrete 64-bit FNV-1a digest-collision rejection + world receipt concatenation
  let m0 := receiptMem 10 0
  let inp1 := ofBytesList [1, 0, 0, 0]
  let inp2 := ofBytesList [2, 0, 0, 0]
  let pol : Policy Mem Nat Unit Unit := ⟨fun _ _ => none, fun n _ _ => (n + 1, [])⟩
  let step := History.load receiptStep
  let s0 : History.Cursor Mem Nat Unit Unit := ⟨⟨m0, 0, []⟩, [], []⟩
  let r1 := WorldReceipt.singleReceipt WrelaCore.stateHash pol step 100 s0 inp1
  let midReal := r1.jump.finish
  let mForged : Mem := { midReal.state.world with input := ofBytesList [99, 0, 0, 0] }
  let midForged : History.Cursor Mem Nat Unit Unit :=
    ⟨⟨mForged, midReal.state.detector, midReal.state.committedRev⟩,
     midReal.seenRev, midReal.reasons⟩
  let r2Real := WorldReceipt.singleReceipt WrelaCore.stateHash pol step 101 midReal inp2
  let r2Forged := WorldReceipt.singleReceipt WrelaCore.stateHash pol step 101 midForged inp2
  demand (WrelaCore.stateHash midReal.state.world == WrelaCore.stateHash mForged &&
          decide (midReal.state.world ≠ mForged))
    "forged equal digest with changed hidden bytes"
  demand (buggyDigestOnlyConcat r1 r2Forged == true)
    "negative control: digest-only joiner should be fooled"
  demand ((WorldReceipt.concat? r1 r2Forged).isNone)
    "WorldReceipt.concat? must reject digest-collision forgery"
  let some composed := WorldReceipt.concat? r1 r2Real
    | throw (IO.userError "honest contiguous receipt concat failed")
  demand (composed.startTick == 100 && composed.endTick == 102 &&
          composed.jump.duration == 2 &&
          (byteList composed.jump.finish.state.world.state).headD 0 == 13)
    "contiguous receipt concat values"

  -- 2. Speculative jump checker + CertChecker / applyCertified
  let honestJump : Jump Mem Nat Unit Unit ByteArray :=
    ⟨pol, step, s0, [inp1, inp2], 2, r2Real.jump.finish⟩
  let forgedJump : Jump Mem Nat Unit Unit ByteArray :=
    ⟨pol, step, s0, [inp1, inp2], 2, r2Forged.jump.finish⟩
  let honestChain : List (SpeculativeLink Mem Nat Unit Unit ByteArray) :=
    [⟨[inp1], midReal⟩, ⟨[inp2], r2Real.jump.finish⟩]
  let forgedChain : List (SpeculativeLink Mem Nat Unit Unit ByteArray) :=
    [⟨[inp1], midForged⟩, ⟨[inp2], r2Forged.jump.finish⟩]
  demand ((applyCertified honestJump honestChain).toOption.isSome)
    "applyCertified honest speculative chain"
  demand ((applyCertified forgedJump forgedChain).toOption.isNone)
    "applyCertified forged speculative chain rejected"

  -- 3. Constant-endpoint trap & 600+401 cross-seam trigger + reset
  let b1 := List.replicate 600 true
  let b2 := List.replicate 401 true
  let s1 := RunSummary.ofList b1
  let s2 := RunSummary.ofList b2
  demand (s1.best == 600 && s2.best == 401 &&
          (RunSummary.combine s1 s2).best == 1001 &&
          (RunSummary.combine (RunSummary.combine s1 (RunSummary.single false)) s2).best == 600 &&
          (FirstStop.inspect (FirstStop.duration 1001) ⟨0, [], []⟩ (b1 ++ b2)).reasons == [()] &&
          (FirstStop.inspect (FirstStop.duration 1001) ⟨0, [], []⟩ (b1 ++ [false] ++ b2)).reasons == [])
    "600+401 cross-seam trigger and reset"
  IO.println "S6 HistoryJump smoke passed (digest-collision rejection, receipt concat, speculative cert, 600+401 seam)."

def main : IO Unit := do
  checkS2
  checkS6
