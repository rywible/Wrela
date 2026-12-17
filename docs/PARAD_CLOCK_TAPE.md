# Fixed ParAD event tape

The old pool and top-down broadcast inferred stride from full tensor length.
Identical prefixes on physically trained checkpoints changed old logits when
one future byte was appended. Changing only future contents at a fixed shape
did not cause that effect. A reset inside an old ratio-sized pool could also
mix old-epoch bytes into a new hold. Masking only the broadcast did not fix
the mixed pool or the higher recurrence.

## One chronological witness

The existing checked MindTrainer clock-tape step defines phase, clear,
completion and delayed visibility. Three levels of the same rate-four
operator commit after 4, 16 and 64 real fast samples. A clear comes before
the event: drop partials and old holds, mark the first complete parent event
as reset, and expose none of the older epoch in the meantime. A newly
completed slot is never visible on the tick that produced it. A capacity
boundary never commits a tail. NUL is an ordinary byte. Token metadata bit
8 is reset; bit 9 means no sample. Word 0x200 is inert storage and 0x300
clears without observing. The S4 kernels carry state and cotangent across
inert storage, cut at a clear, and write no value or input cotangent there.

Each lower event records the previous visible slot or -1. Each complete
upper slot records its four ordered real children and up to four hold
consumers. The compiler writes each forward edge and corresponding inverse
edge in the same transition through the same guard. A batch-local row
never reads another batch's slots. The same descriptor feeds both targets
and every primal/adjoint transfer; the pool calls the checked MindTrainer
mean on exactly four named rail-bounded inputs. A bad word or bad transition
neutrals the entire rejected row, including provisional earlier work (all
indices -1, metadata 512 and count -1). Other rows remain independent.

## Internal ParAD ABI

Wasm parad_clock_tape4_{plan,pool,broadcast,pullback,pool_pullback}
correspond to WGSL clock_tape4_..._main. Existing config word 0 is feature
width D (ignored by plan), 1 is upper tensor capacity U (ignored by plan),
2 is B, 3 is lower rectangular capacity T and 11 is output shift. The
planner uses one invocation per batch and a bounded positive B×T ≤65,536.
Batch records occupy 1+10T signed words:

| Offset | Value |
|---|---|
| 0 | Actual complete count, or -1 for an invalid row |
| 1 | T previous hold IDs, or -1 for no edge |
| 1+T | T upper metadata marks, 512 past the count |
| 1+2T | 4T child input indices in groups of four |
| 1+6T | 4T inverse hold consumers in groups of four, -1 absent |

The caller sizes upper arrays and learned normalizers from actual counts
and transports the emitted metadata. The rectangle is storage, not time.
Zero actual events do not authorize a dummy semantic slot, dense result or
optimizer update. Inactive tensor rows have zero gradient. The host rejects
malformed descriptor/shape/status before use; arbitrary config and raw pointer
access are not an independent public entry-point contract.

Transfers consume values in the input plane and the same descriptor in the
auxiliary plane. Pool and broadcast pullback return upper B×U×D; broadcast
and pool pullback return lower B×T×D. Pool averages four words using
truncating signed division and then shifts. Its straight-through transpose
uses quarter cotangent and the same division/shift convention on the
recorded children. Broadcast reads the last eligible previous hold.
Its transpose adds recorded consumers in original order, widens to i64,
and shifts/clamps once. The unclipped, unrounded incidence has an exact
transpose; these nonlinear integer conventions are not a proof of the
full model's gradients, recurrence or optimizer.

## Verification

    cargo test -p wrela-cli --test parad_clock_tape
    WRELA_CLOCK_TAPE_GPU=1 cargo test -p wrela-cli --test parad_clock_tape

The first test runs actual linked oracle-emitted Wasm and checks the freshly
emitted WGSL structurally; the second also requires a physical adapter and
compares device results. An artifact passing Naga does not count as device
execution. The tests cover variable and ragged horizons, opposing reset
epochs, stale/provisional route denial, one-step signed outputs and inverse
consumers. The tape does not recover tokens discarded by a sliding-window
crop. Full fast Conv8/DeltaNet semantics across arbitrary interior masked
samples, durable replay cursors, nonlinear model differentiation, and
comparative paid held-out learning remain separate evidence obligations.

## Live route

The compiled forward path now transports the same descriptor through
pooling, delayed feedback and broadcast transpose. The observed leading
feedback rows in the unbroken, zero-based hierarchy are 4, 20 and 84;
a completion is not itself a consumer. Training normalizes each upper
optimizer by the sum of actual completed events, not rectangular storage.
No complete event means no step for that band. With a complete event,
the existing optimizer can apply decay even without a later causal
consumer. A tensor difference count is therefore not a learning metric.

Padding is a storage contract, not an invented byte. The active fast
path supports real tokens and reset-before-token, with terminal storage
only in inference. Invalid word bits, interior padding and any padding
in training are rejected. This does not establish arbitrary compaction
for Conv8, DeltaNet or a general masked loss. No promise is made across
a discarded context or independently restarted evaluation windows.
Rebuild both host and matching Oracle. Legacy ratio operators remain
explicit calibration controls, not the live dispatch route.

The audited delayed-broadcast theorem covers the chronological event law
and the shared route guard/index. It is not a theorem that both emitters
refine every part of the trainer. The two CPU trajectory regressions use
synthetic, physically received development checkpoints and the emitted
module from the same checkout. Choose a **new** fixture directory:

```sh
WRELA_PAID_REPLAY_EXPORT_DIR="$PWD/paid-clock-fixture" cargo test -p wrela-cli \
  --test northlight_paid_replay northlight_paid_opposite_mapping_control -- --ignored
export WRELA_PARAD_TEST_WASM="$PWD/paid-clock-fixture/parad.wasm"
export WRELA_PARAD_TRAJECTORY_WMIND_A="$PWD/paid-clock-fixture/natural.wmind"
export WRELA_PARAD_TRAJECTORY_WMIND_B="$PWD/paid-clock-fixture/shifted.wmind"
cargo test -p wrela-gpu --lib causal_trajectory_tests -- --ignored
```

Two further opt-in controls use the same test-only fixture. First, re-use the
three fixture variables above and run:

```sh
cargo test -p wrela-gpu --lib guarded_mature_clock_feedback_and_storage_are_causal -- --ignored
```

This isolates each downward edge on a diagnostic clone, requires genuine
influence at fast rows 4, 20 and 84 (not just a completed deepest slot),
checks exact selected readout, and confirms a nonexistent coarse band
does not update its weights or momentum. It does not pin a learned score.

For explicit device execution, keep those same three variables set and add
the exact WGSL emitted alongside the Wasm:

```sh
WRELA_PARAD_TEST_WGSL="$PWD/paid-clock-fixture/parad.wgsl" \
  cargo test -p wrela-gpu --lib guarded_mature_ragged_projection_matches_webgpu \
    -- --ignored --nocapture
```

The device test prints adapter name, backend and type. Missing WGSL or an
unavailable adapter fails this opt-in; there is no Wasmtime fallback or
silent skip. llvmpipe can count as actual software WGSL
execution and exact parity, not as hardware throughput or M4 qualification.
Both tests use only generated synthetic paid episodes; no user save,
private transcript or official evaluation corpus is required.

## Credit across bands

The upward scan sees the unconditioned state at each level. The downward
projection sees that state plus any feedback from above. Save both views
when they differ. Reverse the feedback edges from fast to deep, then the
ascent from deep to fast. At each normalized state, combine the direct
and higher cotangents **before** the emitted RMS, episode-aware S4, dense
and four-child pool pullbacks. The two uses of the fast projection share
one widened outer reduction, one shift and one optimizer update.

This fixes a concrete failure of the previous direct shortcut. In a
two-event example the second pooled row is zero, yet its state retains
the first row through time. A late error times the current input alone
gave zero credit. The composed path gives a nonzero first-row update;
introducing a real reset between the rows cuts that credit to zero.
The paired diagnostic also checks that two individually sub-LSB
contributions round together rather than disappearing independently.

Run with the emitted WRELA_PARAD_TEST_WASM fixture described above:

```sh
cargo test -p wrela-gpu --lib coarse_credit_tests -- --ignored
```

These checks cover the existing fixed-point surrogate with its current
rounding and clamp conventions, not derivatives of every discrete
operation. They do not supply the missing DeltaNet reverse path, certify
learning on a new task, or bill training compute to the world ledger.
