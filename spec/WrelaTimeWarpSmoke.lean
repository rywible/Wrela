/-
  WrelaTimeWarpSmoke — Standalone axiom check & executable smoke witness
  for Phase 44 `WrelaVerify.TimeWarpCert` + `std/time_warp.Wrela` +
  `std/hub_convergence.Wrela`.

  ZERO forbidden TCB tokens. Run from `spec/` on `wrela-gcp-1`:
    lake build -j 6 WrelaVerify.TimeWarpCert
    lake env lean WrelaTimeWarpSmoke.lean
    lake env lean --run WrelaTimeWarpSmoke.lean
-/
import WrelaVerify.TimeWarpCert
import WrelaLang.DeclSpanParse
import WrelaLang.DeclModule

open WrelaCore WrelaLang WrelaVerify WrelaVerify.History WrelaVerify.TimeWarpCert

#print axioms WrelaVerify.TimeWarpCert.parareal_equiv_serial
#print axioms WrelaVerify.TimeWarpCert.parareal_segment_preserved
#print axioms WrelaVerify.TimeWarpCert.pararealCert_sound
#print axioms WrelaVerify.TimeWarpCert.mgrit_equiv_serial
#print axioms WrelaVerify.TimeWarpCert.mgrit_segment_preserved
#print axioms WrelaVerify.TimeWarpCert.lightcone_cone_agreement
#print axioms WrelaVerify.TimeWarpCert.lightcone_complement_invariance
#print axioms WrelaVerify.TimeWarpCert.lightcone_bubble_equiv_lockstep
#print axioms WrelaVerify.TimeWarpCert.sleepSound_of_localDep
#print axioms WrelaVerify.TimeWarpCert.lazy_cone_equiv_eager
#print axioms WrelaVerify.TimeWarpCert.hashlife_dag_equiv_serial
#print axioms WrelaVerify.TimeWarpCert.hashlife_compose_steps
#print axioms WrelaVerify.TimeWarpCert.hashlife_history_equiv
#print axioms WrelaVerify.TimeWarpCert.event_skip_equiv_serial
#print axioms WrelaVerify.TimeWarpCert.event_skip_first_stop_split
#print axioms WrelaVerify.TimeWarpCert.reservoir_conserves
#print axioms WrelaVerify.TimeWarpCert.reservoir_pair_jump
#print axioms WrelaVerify.TimeWarpCert.reservoir_recursive_macro_jump
#print axioms WrelaVerify.TimeWarpCert.reservoir_first_stop_tick5
#print axioms WrelaVerify.TimeWarpCert.archipelago_zero_telepathy
#print axioms WrelaVerify.TimeWarpCert.archipelago_telepathy_impossible
#print axioms WrelaVerify.TimeWarpCert.hash_only_unsound
#print axioms WrelaVerify.TimeWarpCert.endpoint_only_unsound
#print axioms WrelaVerify.TimeWarpCert.undersized_halo_unsound
#print axioms WrelaVerify.TimeWarpCert.no_rollback_unsound
#print axioms WrelaVerify.TimeWarpCert.witness_mgrit_early_stop
#print axioms WrelaVerify.TimeWarpCert.witness_lightcone_bubble

private def demand (ok : Bool) (msg : String) : IO Unit :=
  unless ok do throw (IO.userError msg)

private def checkPararealCertSmoke : IO Unit := do
  let step : Nat → Nat → Nat := fun w i => w + i
  let pol : Policy Nat Nat Unit String :=
    ⟨fun _ _ => none, fun n _ w => (n + 1, if w >= 100 then ["cap"] else [])⟩
  let s0 : Cursor Nat Nat Unit String := ⟨⟨0, 0, []⟩, [], []⟩
  let w0 := evalPararealWindow pol step s0 [1, 2, 3]
  let w1 := evalPararealWindow pol step w0.specFinish [4, 5, 6]
  let req : History.Request Nat Nat Unit String Nat :=
    ⟨pol, step, s0, [1, 2, 3, 4, 5, 6], w1.specFinish⟩
  let goodCert : PararealCert Nat Nat Unit String Nat := ⟨[w0, w1]⟩
  demand ((applyCertified req goodCert).toOption.isSome) "valid PararealCert rejected"
  -- Negative control: tampered intermediate boundary must be rejected!
  let badW1 := evalPararealWindow pol step ⟨⟨99, 0, []⟩, [], []⟩ [4, 5, 6]
  let badCert : PararealCert Nat Nat Unit String Nat := ⟨[w0, badW1]⟩
  demand ((applyCertified req badCert).toOption.isNone) "tampered PararealCert accepted"
  -- Corrupted predictor still converges bit-exact via pararealSweep:
  let sweep := pararealSweep pol step s0 [s0, ⟨⟨999, 0, []⟩, [], []⟩] [[1, 2, 3], [4, 5, 6]]
  demand (decide (sweep.state = w1.specFinish.state ∧
                  sweep.seenRev = w1.specFinish.seenRev ∧
                  sweep.reasons = w1.specFinish.reasons)) "pararealSweep diverged from serial"
  IO.println "PararealCert positive + negative controls passed."

private def checkCartridgesParse : IO Unit := do
  for rel in ["std/time_warp.Wrela", "std/hub_convergence.Wrela"] do
    let path := "../cartridges/" ++ rel
    if ← System.FilePath.pathExists path then
      let bytes ← IO.FS.readBinFile path
      match declSpanParseUnit rel bytes with
      | .ok _ => IO.println s!"Parsed {rel} cleanly with WrelaLang.declSpanParseUnit."
      | .error diag => throw (IO.userError s!"parse failed {rel}: {diag.message}")

def main : IO Unit := do
  checkPararealCertSmoke
  checkCartridgesParse
  IO.println "WrelaTimeWarpSmoke: ALL CHECKS PASSED."
