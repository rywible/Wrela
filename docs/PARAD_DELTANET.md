# Live ParAD DeltaNet: forward law and open credit path

The four-clock trainer and generator share one compiled 32×32 DeltaNet state per
sequence. The episode compiler visits each owner and chronological row
independently. At a reset it clears the old state **before both query and
prediction**. It reads the old state at the current query, then writes using the
current key and value. Neither the writer's own read nor a later epoch can see
that write.

The checked scalar law is in `cartridges/std/mind_trainer.Wrela` under
`deltanet_episode_*`. ParAD's Lean emitters handle the loop, addressing and
exact signed-widened dot and product. The two word-shift scales are typed source
constants, not emitter defaults. Each emitter saturates the shifted wide result
into an i32 before applying the source-owned smaller rails; narrower clipping
is unchanged by this earlier full-i32 saturation. Missing or invalid source
steps are rejected when compiling the live trainer. The Wasm export names,
WGSL bindings, model dimensions and checkpoint format are unchanged. The
scalar diagnostic in `byte_latent_mind.Wrela` is not this live recurrence.

For one row of memory, with floor shifts and the source rails understood:

```text
y_t = clip_read(floor(S_t · q_t / 4096))
p_t = clip_pred(floor(S_t · k_t / 4096))
e_t = clip_err(v_t - p_t)
S_{t+1,c} = clip_state(floor(32400 S_{t,c} / 32768)
                   + clip_write(floor(e_t k_{t,c} / 16384)))
```

Run `cargo test -p wrela-cli --test parad_clock_tape` with a freshly built
`wrela-oracle`. The DeltaNet control changes only the checked write scale and decay
and requires the delayed output, but not the write's own read, to change. It
also checks reset isolation, negative floor behavior and refusal when the named
source step is missing. Set `WRELA_DELTANET_WGSL=1` to require real execution
of both emitted shader variants on the detected adapter. A software adapter
tests emitted semantics; it does not qualify hardware speed.

## Current local proof and fresh source bridge

`WrelaVerify.LiveDeltaCredit` checks pre-write read ordering, reset isolation
in both directions, signed accumulator bounds, and the checked scalar rails.
It also verifies the exact signed smooth-surrogate norm test, with a strict
expanding key direction above the threshold when no rail cuts the row.
Its separate interior floor-error result concerns a single cell with
prediction, error and next-state rails inactive, not a derivative of
the integer execution or an error bound for an entire episode.

`WrelaDeltaCreditSmoke.lean`, run by `scripts/check-v2.sh`, reads the current
standard source even if the proof object is cached. It structurally compares
the six checked declarations to the same Lean model constants, ignoring
spans and formatting. The smoke rejects same-name ByteLatentMind overrides
and mutations to the shift, reset bit and decay, while a comment-only change
passes. This is a source-drift check for the standard trainer, not a proof
refining every backend instruction to the model.

## Open: associative input credit and checked sleep cost

This source-authority change does **not** add a DeltaNet backward pass or make
the Q/K/V/O slabs trainable. They are currently stored as fixed projections.
The training graph still bypasses the associative branch when sending
cotangents back to the pre-memory residual stream. This omission is observable
with nonzero checkpoints: a value change in an earlier row changes a later
read with nonzero CE cotangent, but it cannot alter that same row's read or
leak past a reset. The isolated orthogonal-recall theorems express a distinct
unrounded law and do not prove this live implementation.

The smallest next candidate leaves the forward law and projections fixed. It
records or deterministically recomputes pre-write states and explicit
read/prediction/error/write/state rail masks. Reverse each real epoch in order,
then combine the direct residual cotangent with the four fixed projection/RMS
transposes. Prove the source/consumer relation first: a key/value writer at
`s` can only affect a read at `t` if `s < t` and there is no reset in
`(s,t]`. A reset-before-row cuts its incoming state cotangent, not its own
write cotangent from later reads in the new epoch. The query reads only its
own row and never changes the state. Compare the declared rounded surrogate
with a separate widened smooth-interior dot-product transpose, and explicitly
exercise each rail and negative-rounding boundary. Do not claim a classical
derivative of the discontinuous integer execution.

A bounded activation does not prove a bounded adjoint. Ignoring clipping
and rounding, the per-row state Jacobian has key-direction factor
`32400/32768 - ||k/4096||²/4`. Nonexpansion in that direction needs
`sum(k_i²) ≤ 133464064`. The nominal target RMS of 2048 at width 32 yields
`134217728`; the actual rounded keys and rail masks must be measured. Use
checked wide accumulation, explicit credit bounds with real counterexamples,
and rollback on budget exhaustion. Do not label a truncated credit window
as the complete reverse walk.

The forward path still visits two 32×32 dot-product grids, one 32×32 write
product and one 32×32 decay product per sample: 4096 logical scalar
multiplications, excluding projections, clamps, transport and dispatch.
That count is neither instruction time nor an energy tariff. A full 32×32
i32 state tape adds `4096 × B × T` bytes before masks, scratch or readback
(528384 bytes for one 129-position dialogue frame). A production backward pass
would need checked preflight over actual episodes, explicit allocation and
dispatch bounds, and an auditable settlement against the world ledger. The
current host's finite per-request sleep batch limit is not that ledger.
