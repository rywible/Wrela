# Wrela deep architecture verification report

## Frontier retest on December 15, 2026

**Phase 39 is open.** The [Frontier record](WRELA_FRONTIER_WORLD_REPORT.md) tracks the source snapshots, exact commands, proof domains, failed attempts and pending experiments. The older tables below remain for comparison.

The [16:26 UTC snapshot](evidence/frontier-20261215-c8.sha256) passed the [three-repetition matrix](evidence/frontier-20261215-c8-matrix.json). Typed source evaluation, scheduled ParIR, AuditWasm, Wasmtime with executed SIMD, ordinary M4 Metal and two-step SRAM agreed at the checked boundaries on the twelve mandatory inputs. The raw unfused plan still had reference kernels on seven. These are median **whole verification invocations** in milliseconds for four ticks. Paired verification includes ordinary verification. Dividing these numbers would not measure device speedup.

| Program | Ordinary verification | Paired verification |
|---|---:|---:|
| SimWorld | 923.04 | 1,141.51 |
| EmbodiedWorld | 437.06 | 607.11 |
| Hypervectors | 248.39 | 279.18 |
| Particles | 143.66 | 162.30 |
| CSG | 312.36 | 342.82 |
| Original scalar fit control | 105.64 | 120.06 |
| Additional nonlinear fit | 112.75 | 131.19 |
| 64³ stencil | 103,488.10 | 104,957.49 |

The [earlier matrix](evidence/frontier-20261215-c5-matrix.json) predates changes to register allocation, resident kernels and the controller. The 16:26 UTC matrix includes the new controller. The settlement proof comes later.

The additional [nonlinear](evidence/frontier-20261215-c5-ad-scalar.jsonl) and [spectral](evidence/frontier-20261215-c5-ad-spectral.jsonl) derivative checks span 1,000 transitions. The pinned runs took 34.00 s and 95.94 s respectively. The matrix covers only the four-tick primal comparison. The gated claim concerns the tested integer losses. Exact operation coverage and proved refinement for all generated programs still need work.

The [15:50 UTC run](WRELA_FRONTIER_WORLD_REPORT.md#integrated-reproduction-at-1550-utc) passed the offline workspace suite, browser checks and both 500-world runs in a clean copy. The full integration command took 930.85 s. The newer local compiler passed the five-library hygiene check across 251 Lean files and audited 1,056 declarations within `{propext, Quot.sound, Classical.choice}`. [Private competition](WRELA_FRONTIER_WORLD_REPORT.md#private-competition-and-retained-regressions-2026-12-15) and [immutable shader operands](WRELA_FRONTIER_WORLD_REPORT.md#c5--arithmetic-edits-on-the-m4) include the additional guarantees and their limits. An incremental `lake build wrela-oracle WrelaVerify` after a local register proof repair took 9.96 s including downstream targets. Checking the changed proof module alone took under a second. Across 30 distinct [measured arithmetic edits](evidence/frontier-20261215-fresh-after.jsonl), ordinary and paired hardware comparisons reached 342 and 476 ms p95 respectively. Compilation changes with wider invalidation and a previously unseen pipeline can exceed these numbers.

**Welfare and honesty check.** These tests concern mechanical signals, isolation, prediction errors, physical resource balances and integer execution. They cannot establish a welfare state, an emergent capability, or subjective experience. Independent phase review, sustained speedups, complete production proofs, both finished showcases and retirement of obsolete routes remain pending.

## Historical baseline

See [V2 compiler verification](V2_VERIFICATION.md) for the subsequent M4 retest of the showcases, the strict matrix and the edit loop. The results below describe the earlier build.

Measured on December 14, 2026 on an Apple M4 with macOS arm64, Metal, Wasmtime and Lean 4.36.0.

**Status — partial.** The typed runtime can run the two showcase worlds and the five new benchmarks.
The direct V2 compiler accepts a narrower set of worlds.
The hardware results below identify the program and execution path for each comparison.

The final serial Rust run passed all 214 tests across 51 targets with zero failures, skips or filters.
Lake completed all 338 jobs. The axiom audit passed all 551 checks.

## Reproduce the checks

From the repository root, run the following commands.

```sh
(cd spec && lake build && ./check-axioms.sh)
cargo test --offline --no-fail-fast -- --test-threads=1
cargo test --offline --test phase38_e2e -- --nocapture
cargo test --offline --test phase30_e2e phase30_polyhedral -- --nocapture
cargo test --offline --test phase32_e2e phase32_cold_compile -- --nocapture
```

Run the oracle build before the Rust tests. Lake temporarily removes the executable during linking.
Measure the timing tests separately from other builds.

```sh
target/debug/wrela check cartridges/showcase/SimWorld.Wrela
target/debug/wrela inspect cartridges/showcase/SimWorld.Wrela --stage abi
target/debug/wrela run cartridges/showcase/SimWorld.Wrela --ticks 2 --verify par
target/debug/wrela inspect cartridges/showcase/EmbodiedWorld.Wrela --stage observe --shape terrain --width 3840 --height 2160 --out /tmp/terrain.wgsl
```

For a direct V2 build, save this small example as `/tmp/demo.Wrela`.

```
world Demo {
  index I = fin(35);
  clock fast = @1x;
  field x[I] : i32 = 1;
  dynamics update @fast (locality: 0, rewind: landauer) {
    for i: I { shear x[i] += 3; }
  }
}
```

```sh
target/debug/wrela run /tmp/demo.Wrela --ticks 3 --verify hardware
target/debug/wrela build /tmp/demo.Wrela --target v2 --out /tmp/world.wasm
```

The build also writes `world.wgsl`, `world.state` and `world.manifest.json`.
Use the initial state before the first tick.
The Rust and JavaScript loaders check the artifact and manifest fingerprints against the oracle metadata.
These checks detect mismatched files. They assume trusted metadata.

## Size and proof checks

| Measurement | Phase 32, f6dc0fa | Starting commit, d5b338d | Working tree |
|---|---:|---:|---:|
| Lean source files | 68 | 97 | 112 |
| Physical lines | 126,397 | 156,038 | 165,685 |
| Theorem and lemma declarations | 2,819 | 3,359 | 3,568 |
| Curated axiom checks | 374 | 534 | 551 |
| DeclAD and DeclVerify lines | 14,504 | 13,475 | 13,475 |
| Cli.lean lines | 3,175 | 3,581 | 57 |

The counts include files under `spec/Wrela*.lean` and `spec/Wrela*/`, including comments and blank lines.
The declaration count uses line starts with optional attributes and visibility modifiers.
The starting column counts committed files. The working tree includes the four in-progress Lean sources present at handoff.

The CLI now delegates to separate command, protocol and worker modules.
Moving code reduced the entry point size. It did not shrink the whole project.
The two verification files lost 1,029 lines since Phase 32, or 7.1%. These counts are historical measurements. Source length has no acceptance threshold.
The total Lean source grew by 39,288 lines since Phase 32.

The hygiene scan passed across 111 library files.
All 551 audited results depend on a subset of `propext`, `Quot.sound` and `Classical.choice`.
The final incremental Lake build took 0.37 seconds. The Phase 32 report gives no comparable incremental build time.

## Latency

The [Phase 32 report](PHASES_30_32_REPORT.md) recorded 0.442 ms for the in-process Wasm compiler and 3.27 ms for the subprocess.
The old dual-target figures were 0.440 ms and 4.73 ms. Those figures came from a different build.

| Current measurement | Sample | Elapsed |
|---|---|---:|
| Warm worker check | Mean of 200 requests, 35 cells with a probe | 55.1 µs |
| Warm certificate verification | Mean of 200 valid flux certificate requests, Phase 27 fixture | 377.4 µs |
| Cold oracle check | Median of 20 process launches, demo | 19.36 ms |
| Cold CLI check | Median of 20 process launches, demo | 23.57 ms |
| Cold CLI V2 build | Median of 20 process launches, demo | 29.14 ms |

In the Phase 32 harness, the persistent worker averaged 0.520 ms for Wasm and 0.605 ms for both artifacts.
Separate subprocesses averaged 20.34 ms and 37.81 ms respectively.
That harness uses the original benchmark set and the pre-module showcase fixture.

Cold times include process startup after the test suite finished.
The serial warm measurements met the 0.5 ms gate.
A concurrent run took 1.062 ms per certificate. The cold check missed the 5 ms goal.
The reference runtime also switched to a proved array implementation of the state hash.
The 1,000-tick forward benchmark fell from 36.50 s to 0.26 s across two development runs with the same state hash.
The runs had different system loads and included other memory optimizations.

## Phase coverage

| Phase | Verified scope | Open gate |
|---|---|---|
| 33 | Five Lean libraries, frame laws, proved byte-array reads, writes and hashing | Older tests required migration |
| 34 | Exact diagnostic spans, blanket checks, module instantiation and typed world elaboration | Standalone module checks parse the module. Type checking uses a linked entry world. |
| 35 | Multiword columns, manifest round-trip, seven standard modules, Morton topology, queues, pools and hold slots | Runtime state snapshots must fit the worker frame |
| 36 | Parallel step equivalence, SIMD loops and separate scheduler, AD and law tests | General verification and AD migration |
| 37 | SSA passes, Wasm and WGSL codecs, conditional end-to-end theorem | Complete optimizer and GPU text semantics |
| 38 | Persistent framed worker, CLI, browser loader, typed Rust APIs and scene rendering | Cold latency, remaining subprocesses and the older temporal renderer |
| 39 | Workload runs, showcase modules and hardware comparisons | Full showcase, six-way parity and end-to-end proof coverage |

The worker uses a four-byte little-endian size, a tagged payload and a 16 MiB frame limit.
The protocol rejects oversized frames and uses 0xffffffff for shutdown.
The generated catalog matched the checked-in file byte for byte.
The wire operations still have separate Rust and Lean definitions.

## Proof boundary

* The spanned parser and module resolver run in Lean. Linking produces closed world source before direct compilation.
* `lowerToParIR_steps_sound` covers typed steps, including sequential kernels.
* `wrela_v2_end_to_end_sound` starts with successful compilation of closed source. It requires well-formed memory and valid workgroup orders.
* The theorem relates typed evaluation, ParIR, the Wasm instruction model and the GPU pass model over arbitrary tick counts.
* The theorem also covers Wasm decoding and binary audit, WGSL text round-trip and zero-float audit, SSA well-formedness and schedule independence.
* The GPU pass model does not interpret raw WGSL. Actual shader execution has differential tests.
* The law result is conditional on certificate acceptance. A structural conservation certificate alone cannot establish an arbitrary user predicate.
* The V2 law display reports runtime checks. The older certificate tests use their own source fixtures.
* The optimizer includes proofs for CSE, dead stores, intervals and strength reduction. LICM has an invariant lemma and a measured witness.
* The generated catalog provides the Lean rules to Rust. The optimizer still contains handwritten application code.
* The direct compiler requires supported contiguous 32-bit loops with literal operands and at most 4,096 cells per loop.
  Dynamic masks, hold refreshes and general sequential bodies remain outside the proof.
* The scanout generator uses an identity camera and a checked exact-mode scanout request.
  Its integer arithmetic requires representable intermediates. The renderer lacks a kernel proof of shader equivalence for all shapes and poses.

## Execution evidence

The V2 differential test ran three ticks for each of 500 deterministic random worlds and five directed boundary cases.
The random cases cover 1 to 96 cells and addition or XOR. The directed cases cover 1, 4, 35, 257 and 515 cells.
The test compared complete state and output bytes across five paths.

| Execution path | Evidence |
|---|---|
| TypedDecl | Reference state, output and named probe |
| ParIR | Lean comparison before returning the reference buffers |
| AuditWasm | Lean execution after decoding the actual emitted bytes |
| Wasmtime | Real Wasm execution with scalar tails and SIMD loops |
| Metal | Real WGSL compute passes plus a tick dispatch |
| K-step SRAM | Separate stencil measurements only |

A second set of 500 worlds covers up to 4,096 cells.
It compares worker and one-shot metadata and artifacts for the ABI, Wasm and WGSL stages.
The same comparison runs on closed benchmark and showcase sources.
An unavailable lowering produces matching metadata and no artifact. That case provides no evidence of hardware parity.

The Node test checks the V2 browser loader, named fields, bounds, mismatched files and the full state hash.
The Rust tests cover typed fields, bounded input rings, named probes and preservation of queued output across calls.
The shared ABI distinguishes signed, unsigned, saturating and fixed-point values.
It also decodes vectors, fibers, index values, Leech24 and hv4k fields.
The Rust probe API evaluates a snapshot with the Lean worker.
The hardware CLI test also checks signed minimum, negative increments and unsigned maximum values in a SIMD block and its scalar tail.

### ObservePipe

The Metal scanout uses 8 × 8 workgroups and packs RGBA8 rows on 256-byte boundaries.
Each small case matched every reference RGB byte and the FNV-1a frame hash.

| Scene | Resolution | Frame hash | Comparison |
|---|---:|---|---|
| Raymarch benchmark | 35 × 23 | `41569f2936f370f0` | Lean and Metal |
| SimWorld room | 16 × 16 | `7e9bb2b7805e79a5` | Lean and Metal |
| EmbodiedWorld terrain | 64 × 64 | `b8640371c625530e` | Lean and Metal |
| EmbodiedWorld terrain | 3840 × 2160 | `7768e443761fabba` | Metal only |

The GPU runtime supports raw buffer-to-texture copies.
The older temporal upscaler also uses this copy path and retains its own shader.
The new shader computes exact-mode color directly. It does not implement the complete WHT sensor and prediction pipeline.

### Stencil timings

The Phase 30 harness compares the same stencil on each Metal path.
These programs use separate benchmark inputs from the typed V2 cartridge.

| Grid | Ticks | K | SRAM | Untiled 256 | Tiled | State hash |
|---|---:|---:|---:|---:|---:|---|
| 64³ | 12 | 2 | 13,824 B | 1,465 µs | 2,632 µs | `ef8580b1d4df229c` |
| 4M cells | 16 | 8 | 2,048 B | 6,567 µs | 2,585 µs | `88f28045395010a3` |

The 1D specialization ran 2.54 times as fast as the untiled kernel in the serial workspace run.
The 3D tiled kernel took 1.80 times as long as the untiled kernel.
The single-thread 3D kernel took 583,318 µs.

The harness isolates competing GPU tests and takes the median of 11 samples for the 4M-cell case.
It completes the input transfer before starting each compute timer.
Earlier runs included the queued upload and showed substantial variation, including misses below 1.05×.
An earlier CPU scaling test also missed its threshold when another suite ran concurrently.

### Typed workloads

| World | Ticks | State hash in decimal | Observation |
|---|---:|---:|---|
| SimWorld | 2 | 17115427945889301392 | Both runtime laws held |
| EmbodiedWorld | 2 | 3070796855260512315 | All four transport laws held |
| Hv4kBundle | 2 | 6169446102744389727 | XOR binding, majority and bounded lookup |
| ParticlesSoa | 2 | 3289293354829915345 | Spawn, integration and retirement |
| SdfRaymarch3D | 2 | 12702381728987423324 | Repetition, rotor, CSG and raymarch |
| RevAdFit | 1,000 | 16880853123825017820 | Forward loss 2,304 |
| Stencil3D64 | 1 | 12063481964845114852 | Balanced forcing, total heat 0, nonzero variation |

The first six workloads also matched ParIR at the listed tick counts.
The 64³ typed stencil took 383.35 seconds for one tick. Its sum of squares wraps in i32.
A profile still showed repeated byte-array copies during edge flux updates.
The typed stencil uses a radius-one Morton neighborhood. It differs from the Phase 30 six-face stencil.

The reversible benchmark measures forward execution. The independent Phase 31 tests exercise adjoints and rewind.
The typed workload table does not establish six-way parity.

## Remaining work

1. Extend direct code generation to the general typed kernels. The showcase and five new benchmarks require the typed runtime.
2. Prove the complete optimized SSA pipeline, concrete WGSL execution, law binding and scanout composition.
3. Unify the remaining imperative and declarative compiler routes. The imperative parser, CoreAST, RVSDG and some subprocess commands remain in use.
4. Finish the full 21-command showcase, foveated vision, prediction rendering, planning, learning and blind-control experiments.
5. Measure six-way parity for the same inputs and meet the outstanding latency targets.

The migration removed the C bridge and its build script.
Several earlier tests now use a frozen pre-module fixture. The new tests exercise the current showcase separately.
The bootstrap test requires a strict improvement over generation zero. It allows a fixed point after generation one.
The old second-generation improvement depended on planted identity operations, which the cleaned cartridge no longer contains.

**Welfare & Honesty Check** — These tests measure execution and arithmetic. They provide no evidence of subjective experience, cognition or welfare.
