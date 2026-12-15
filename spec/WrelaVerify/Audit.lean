/- Frontier's audit register. Every entry is also checked against the
   project-wide kernel allowlist by check-axioms.sh. -/
import WrelaVerify.ClockWire

namespace WrelaVerify.Audit

def clockNames : List Lean.Name := [
  ``WrelaVerify.TimeBridge.reduce_exact,
  ``WrelaVerify.TimeBridge.batch_exact,
  ``WrelaVerify.TimeBridge.entry_exact,
  ``WrelaVerify.TimeBridge.ideal,
  ``WrelaVerify.TimeBridge.integral,
  ``WrelaVerify.TimeBridge.interval_error,
  ``WrelaVerify.TimeBridge.uniform_prefix,
  ``WrelaVerify.TimeBridge.tick_width,
  ``WrelaVerify.TimeBridge.exact_palette_tick,
  ``WrelaVerify.TimeBridge.batch_width,
  ``WrelaVerify.TimeBridge.Law.bounds,
  ``WrelaVerify.TimeBridge.realtime_slip_detected,
  ``WrelaVerify.TimeBridge.clockMapCert_sound,
  ``WrelaVerify.TimeBridge.resume_exact,
  ``WrelaVerify.TimeBridge.projected,
  ``WrelaVerify.TimeBridge.proper_time_reparam_invariant,
  ``WrelaVerify.TimeBridge.interactive_replay_deterministic,
  ``WrelaVerify.TimeBridge.pause_zero_tick_invariant,
  ``WrelaVerify.TimeBridge.controls_preserve_cursor,
  ``WrelaVerify.TimeBridge.counted,
  ``WrelaVerify.TimeBridge.Wire.verify_sound,
  ``WrelaVerify.TimeBridge.Wire.check_sound]

end WrelaVerify.Audit
