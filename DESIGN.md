# DESIGN.md — `wrela-next-next` Architecture & Milestone Plan

## Overview

`wrela-next-next` is a pure-Rust + `.Wrela` compiler project.
It focuses on the `wrelac` compiler, the locked spec oracle and the DST test toolchain.
Earlier embodied-simulation and trainer work is archived at tag `pre-compiler-focus`
(see [HISTORICAL_RESULTS.md](HISTORICAL_RESULTS.md)).

### Core Architecture

```
+-------------------------------------------------------------------+
|  wrela-cli (`wrelac` CLI: compile / audit / layout / verify)      |
+-------------------------------------------------------------------+
|  wrela-runtime (Wasmtime host: fuel sandbox, state snapshots,     |
|                 -O0/-O2 verifier, DST hypervisor)                 |
+-------------------------------------------------------------------+
|  wrelac (pure-Rust .Wrela -> freestanding audited .wasm compiler) |
+-------------------------------------------------------------------+
```

### Hard Determinism Contract (`.Wrela` Cartridges)

Every `.Wrela` module compiled by `wrelac` is mechanically audited (`crates/wrelac/src/audit.rs`) for:
- **0 IEEE-754 floating-point instructions** (scalar or SIMD)
- **0 hardware division/remainder instructions** (`div_s/u`, `rem_s/u`)
- **0 external imports** (hermetic linear-memory execution)

### Memory Lifecycle Segments

Cartridges declare buffers with explicit lifecycle segments, packed contiguously in linear memory:
1. `state buffer` — persistent simulation state (`[state_ptr, state_ptr + state_len)`), with
   auto-exported `state_ptr()`, `state_len()`, and `state_hash()` for O(1) snapshot/rollback and
   bit-exact determinism verification.
2. `input buffer` — host-written observations/actions; **compile-time read-only** inside `.Wrela`.
3. `table buffer` — read-only lookup tables; writable only inside `@init fn` functions, **compile-time
   read-only** everywhere else.
4. `output buffer` — rendered pixels, raycast returns, telemetry, and rollout outputs.
5. `scratch buffer` (and bare `buffer`) — ephemeral working memory excluded from state snapshots.

### Nested Inner Computer & "Pulling Back the Curtain"

- **Outer world (`world3d.Wrela`):** Irreversible deterministic 3D physics room (fixed-point balls,
  ramps, barriers, gravity, bounce restitution, wind/friction, occluders, real raycast/pixel eye
  renderer, and an in-room 3D computer terminal).
- **Inner sandbox (in-process `wrelac` + `wrela-runtime`):** The agent edits/calibrates `.Wrela`
  simulation source in memory (`compile_in_memory`), audits it, and runs cheap, resettable,
  fuel-metered rollouts before committing to irreversible outer actions.
- **Curtain (metacognition):** Optional read-only mapping of outer host telemetry onto the inner
  screen (external third-person mirror view, live fuel/tick budget, outer `state` slice, and
  sim-vs-reality prediction error traces) tested under causal ablations (ON vs. OFF vs. scrambled)
  on self-perturbation tasks (motor bias, camera offset, altered outer physics, tick-budget crunch).

## Project History

Milestones 1 to 12 and Phases 2A to 3C covered an embodied 3D simulation and a trainer.
That work is archived at tag `pre-compiler-focus`.
The results are in [HISTORICAL_RESULTS.md](HISTORICAL_RESULTS.md).
The current focus is the compiler, the spec oracle and the DST toolchain
(see [DST_TEST_TOOLCHAIN_PLAN.md](DST_TEST_TOOLCHAIN_PLAN.md)).
