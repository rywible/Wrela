# Frontier compiler readiness and handoff

[Implementation plan](WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md) · [Semantic contracts](WRELA_FRONTIER_SEMANTIC_CONTRACTS.md) · [Experiment protocols](WRELA_FRONTIER_EXPERIMENT_PROTOCOLS.md) · [Resources](WRELA_FRONTIER_RESOURCE_MODEL.md) · [Grand challenge](WRELA_FRONTIER_GRAND_CHALLENGE.md) · [Browser](WRELA_FRONTIER_BROWSER_PLAYTESTS.md) · [World scale](WRELA_FRONTIER_WORLD_SCALE.md) · [Planetary physics](WRELA_FRONTIER_PLANETARY_PHYSICS.md)

**Continue Phase 39 closure alongside 39.5 and 40.** Follow [overlapping implementation and sequential acceptance](WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md#14-mandatory-phase-review-gate). For each new world operation, bind a changing case and a rejected mutation to the [verification backlog](WRELA_FRONTIER_VERIFICATION_BACKLOG.md). Use the [current decision and next experiment](WRELA_FRONTIER_WORLD_REPORT.md#current-decision) and [latest compiler results](V2_VERIFICATION.md) to choose work. Keep the [M4 development loop](#c5-the-local-m4-development-loop) fast. Reproduce C1 and C5 as regression controls. Measure time from edit to actionable result.

The dated results below describe earlier binaries. They supply counterexamples for regression tests. Rerun each one before assigning a current status. The remaining compiler obligations belong to the first phase of Frontier.

**Decision on 2026-12-14. Keep the architecture. Leave Phase 39 open.** The typed reference, five-library proof boundary, 14-node parallel IR, layout manifest, persistent worker and real Wasmtime/Metal comparisons are a useful foundation. The executable subset is too narrow for even the current showcases. Fix exact scanout and require a separate semantic eligibility check for each backend **before** broadening acceptance. Then get one changing, observed world through every path.

This is a review of a moving checkout based on `d5b338d1b07d7c9f67f15d695ba07a2598ad04cd`, including uncommitted work. Measurements use copies of the existing debug CLI and Lean worker on Apple M4 Metal. Their SHA-256 values were `f347ebe8dc801f9938d50076f6f4450e7930b09b79002939c408bb10d4ded1bd` and `93106c2facc2c0e1cb4b63b9e2cc65817054ec373d415b0cd3b9898662a35278` respectively. Source observations refer to the files inspected alongside those binaries. Rebuild and rerun on the compiler owner's pinned revision. No claim that a concurrent edit has or has not fixed a finding. See the [deep architecture report](WRELA_DEEP_ARCHITECTURE_REPORT.md) for the earlier suite, measured latency and remaining size targets.

## Retest during the compiler session

**Word-region Wasm size shadow.** Run `wrela inspect cartridges/showcase/NorthlightLiving.Wrela --stage wasm-size-shadow` with the matching CLI and Oracle. This compares the selected compiler output with the existing scalar emitter on the same checked word regions. The objective is exact encoded AuditWasm bytes. A strictly smaller alternative must round-trip through the binary audit, pass interval checking, and match the incumbent byte for byte in all six memory segments at each of four source-initialized, no-input steps. Both decoded executions must agree with the checked source and scheduled ParIR on state, input and output. The fourth step is the end of this qualification, not a proof for external inputs, later clocks, another initial state, or every history.

This compares the bounded decoded AuditWasm evaluator at the reported loop budget, not an independently executed native module. Matching the prefix does not prove loop termination or future behavior. The live inspection uses Lean’s `GodelSearch.selectBytes_contract` selector: exact minimum bytes over the selected artifact and its one candidate if the actual audit/replay admits it. Equal size retains the incumbent without running the trial. This is a choice among two emitted artifacts, not a mind-utility or all-histories theorem.

If the scalar binary is not smaller, cannot be checked, or diverges, the selected plan stays exactly as before. Speculation is also skipped above 64 regions, 20,000 word operations, 2 million estimated expanded word visits per step, or 4 MiB of declared memory. The receipt reports these structural costs and at most eight decoded replay evaluations, not actual planner time, Wasmtime speed, driver performance, or simulated work. A segment-only diagnostic neither hashes the world trace nor reveals bytes. The stage never emits a binary, accepts a snapshot or tape, reads running state, authorizes a switch, or activates a candidate. Use the same acceptance gates and separate representative measurements for a later deployment decision.

**Latest paired retest.** With CLI `c3032659eb7b0690b2934a51586372a2bc160b77ddda555f983c85f4f298719f` and worker `84a40ddcd9442b3f487015c606bff8ef639d3e53639136f4fefd0bd7601ee42b` (SHA-256), all twelve checks and the eleven small ParIR comparisons passed again. **Three of twelve direct builds passed**, including the column read. All three passed hardware verification. The separate ordered case passed too. C1 still failed on both translations using the same Rust harness. These deliberately chosen probes locate boundaries. Their pass fraction is not a measure of overall language coverage.

[The updated hardware verifier](../crates/wrela-cli/src/inspect.rs) checks state, input and output after each step, accumulates the law monitor and rejects zero-length verification. On the two-tick C2 test it returned `ok=false` and exit code 1 with `firstFailedStep=1` even though the final law was true. This closes the CLI reporting issue. It still evaluates through the requested endpoint. S6 requires mandatory stop handling before committing later effects, including across calls and restores. Test a changing external tape independently of fixed-buffer comparison.

### Previous worker retest

A second snapshot of the worker, SHA-256 `dd1073b073da33b2d739167933f8f45371e927d66474f46bc4e7a792239460fa`, with the same CLI changed two results. Keep the original C2 numbers as a baseline.

- The 35-cell read now builds and passes all five hardware comparison paths. This brings direct coverage to **3 of 12** on that matrix. Slow clock, 4,097 cells, both showcases and all five benchmarks still fail direct build. The new `--stage ssa` output reports blocked spans and reasons. `SimWorld` hits hold refresh. `EmbodiedWorld` first hits the compound transport loop.
- An additional ordered case, outside the twelve, passed three hardware-verified ticks. Replace the 35-cell body with `shear x[i] += y[i]; shear y[i] += x[i];`. From `(1,3)` each lane goes to `(4,7)`, `(11,18)` and `(29,47)`. An added sum probe reported `35 × 47 = 1,645`. [ExecutionPlan](../spec/WrelaVerify/ExecutionPlan.lean) exposes `orderedColumns` separately. Inspection reported two dispatches, `wasmModelProof=false`, `wgslExecutionProof=false` and `usedForEmission=false` for the extracted SSA. Preserve those distinctions when extending the universal theorem.
- The C2 transient test now reports `checkedSteps=2`, two samples, `firstFailedStep=1` and `lawViolation=true` despite the true final law. This closes the missed-sample example. Check propagation to a caller that must stop, across calls, jumps and archive restore. [The sum-law checker](../spec/WrelaVerify/ParLawVerify.lean) now checks a restricted typed predicate. Retain S3 integer range, energy and general law obligations.
- C1 still fails at both offending translations on this worker. Keep it first in the repair queue. The paired observations use the same Rust scanout harness.

Use `--stage ssa` and the route metadata for readiness decisions. The original read rejection and endpoint-only observation are historical.

## C1. Reproduce the exact-mode pixel error first

**Observed on hardware.** Add this world to the existing [scanout differential test](../crates/wrela-cli/tests/phase38_e2e.rs) using its worker, reference path, `Scanout::new`, `render(None)` and `read_rgb`. Use `ball`, width 1, height 1 and identity pose.

```text
world Pixel {
  index I = fin(1);
  clock fast = @1x;
  field x[I] : i32 = 1;
  shape ball(p: vec3<fix16>) -> fix16 {
    eval(sphere(128) @ move(65536, 0, -1024), p);
  }
}
```

| Raw translation x | Accepted with zero tolerance | Reference RGB | Metal RGB |
|---|---|---|---|
| 0 | Yes | 42, 42, 66 | 42, 42, 66 |
| 256, 32,768, 65,535, 65,537, 65,538 | Yes | 24, 36, 64 | 24, 36, 64 |
| 65,536 and 131,072 | Yes | 24, 36, 64 | 116, 134, 121 |

At the first sample the center ray is at `(0,0,−1024)`. After translation, `65536² = 2³²` becomes zero in [the shader's unsigned squared norm](../spec/WrelaBackends/Scanout.lean). A distant sphere registers a hit. The exact-mode request returns `scanoutCert=true` and `deltaLsb=0`. This is outside the arithmetic range needed by the algorithm, yet the emitter accepts it. No conclusion about all scenes follows from the small matching cases.

**Closure.** Prove a complete admissible range or widen operations. Include sums of squares, root bit width, signed minima, all nested transforms, normal samples at ±4, rotation products, ray steps and lighting. Return a diagnostic before emission if any range is unproved. Avoid clamping into an invented hit. Require either explicit rejection of an unsupported scene or exact RGB and hash parity. Keep a reachable positive control, a negative translation, a multi-axis overflow with each component individually small and an ordinary scene with a changed camera. Large world coordinates must rebase losslessly before projection. A certificate for the reference pipe cannot by itself bound the emitted shader.

## C2. Separate checking, execution and deployment

**Shadow schedule inspection.** Run `wrela inspect cartridges/bench_v2/phase31_rev_physics.Wrela --stage schedule-shadow` on a matching CLI and oracle. This checks one adjacent join at a time on the live ordered WGSL plan and reports the first legal reduction in dispatch count (including the tick dispatch). It emits metadata only. It does not run hardware, install a candidate, change the selected plan, inspect world memory, or change simulated work. `--out`, `--verify`, snapshots, and tick or viewport flags are rejected. `retainIncumbent`, `unsupportedRoute`, and `speculationBound` are non-winning observations, not failures to launch a backend. The Lean proof covers projected integer commit words with valid inputs and grids. It does not certify wall-clock gains; measure those separately on admitted hardware.

**Latest paired retest.** All twelve sources passed `check`. Eleven ran two ticks under `--verify par`. For the large stencil we attempted the build and inspected lowering without running a tick. Three direct builds succeeded and ran three ticks with hardware verification. Nine builds returned a direct-lowering diagnostic. Each row used its own clean output paths. The first snapshot admitted only the two literal cases.

| Input | Typed versus ParIR | Direct V2 build | Hardware result or source inspection |
|---|---|---|---|
| 35 cells, literal 3 | Pass | Pass | Five paths, final state hash `11211633484904182047` |
| 4,096 cells, literal 3 | Pass | Pass | Five paths, final state hash `15772627113216090918` |
| 4,097 cells, literal 3 | Pass | Rejected | Boundary case above direct limit |
| 35 cells, read `y[i]` | Pass | Pass | `orderedColumns` route, previously rejected. Same two-tick state as the first row |
| 35 cells, literal 3 at `@16x` | Pass | Rejected | Nontrivial gate. Test a full period when supported |
| `SimWorld` | Pass | Rejected | One shear and one sequential kernel |
| `EmbodiedWorld` | Pass | Rejected | Transport, sense, policy and body each lower to `seqKernel` |
| `hv4k_bundle`, `sdf_raymarch3d`, `rev_ad_fit` | Pass | Rejected | One sequential kernel each. Forward runs do not test gradients |
| `particles_soa` | Pass | Rejected | Two sequential kernels |
| `stencil3d_64` | Untimed, not run | Rejected | Two sequential kernels. Separate tiled benchmarks use different rules |

Reproduce from the repository root with the following Python block. Use the built CLI and oracle from one revision. This records results for comparison across revisions. Promote required cases to hard assertions in CI, including accepted artifacts, declared paths and byte equality. Inspect `--stage par` and `--stage ssa` for each failure. Do not run timing gates concurrently with compilation.

```python
from pathlib import Path
import os, subprocess as sp, tempfile
cli = Path(os.environ.get("WRELA_CLI","target/debug/wrela")).resolve()
oracle = Path(os.environ.get("WRELA_ORACLE","spec/.lake/build/bin/wrela-oracle")).resolve()
inputs = [Path('cartridges/showcase')/(n+'.Wrela') for n in ['SimWorld','EmbodiedWorld']]
inputs += [Path('cartridges/bench_v2')/(n+'.Wrela') for n in
           ['hv4k_bundle','particles_soa','sdf_raymarch3d','rev_ad_fit','stencil3d_64']]
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    cases = [('Constant35',35,'3','@1x'),('Boundary4096',4096,'3','@1x'),
             ('Boundary4097',4097,'3','@1x'),('Read35',35,'y[i]','@1x'),
             ('Slow35',35,'3','@16x')]
    probes = []
    for name,n,rhs,rate in cases:
        path = d/(name+'.Wrela')
        path.write_text(f"""world {name} {{
 index I = fin({n});
 clock c = {rate};
 field x[I] : i32 = 1;
 field y[I] : i32 = 3;
 dynamics update @c (locality: 0, rewind: landauer) {{
  for i: I {{ shear x[i] += {rhs}; }}
 }}
}}""")
        probes.append(path)
    for src in probes+inputs:
        dest = d/(src.stem+'.wasm')
        for args in [['check',src],['build',src,'--target','v2','--out',dest],
                     ['run',src,'--ticks','2','--verify','par'],
                     ['run',src,'--ticks','3','--verify','hardware']]:
            if args[0]=='run' and src.stem=='stencil3d_64':continue
            if args[-1]=='hardware' and not dest.is_file():continue
            p = sp.run([cli,*args,'--oracle',oracle],capture_output=True,text=True,timeout=60)
            if args[0]=='build' and not p.returncode:
                for ext in ['.wasm','.wgsl','.state','.manifest.json']:
                    assert dest.with_suffix(ext).stat().st_size > 0
            print(src.stem,args[0] if len(args)==2 or args[0]=='build' else args[-1],
                  p.returncode,(p.stderr or p.stdout).strip()[:160],flush=True)
```

**Endpoint limitation in the first snapshot, since improved.** The first CLI accepted the 1-cell world below at 0, 1 and 2 ticks with `--verify hardware`. All five paths agreed. `ok` was true at every length. The law results were true, false, true. On the latest pair use one and two ticks for the regression and require the law failure in both. Use the initial state separately for step zero.

```text
world Transient {
 index I = fin(1);
 clock c = @1x;
 field x[I] : i32 = 1;
 dynamics stepper @c (locality: 0, rewind: landauer) { for i: I { shear x[i] ^= 1; } }
 law alive { reduce(+, 0, for i: I => x[i]) == 1; }
}
```

The original [worker](../spec/WrelaSpec/OracleWorker.lean) evaluated laws only at the returned state. The original CLI compared final CPU and GPU state and output. These are useful parity results. A two-tick success cannot establish a law at tick one. Label endpoint checks separately. For a required per-tick law, preserve its earliest failure and all coincident reasons under S1/S6 even when the endpoint recovers. Fail the invariant gate independently of dispatch success.

## Standards

These findings track [the deep architecture requirements](WRELA_DEEP_ARCHITECTURE_PLAN.md) and are separate from the compiler semantics below.

1. **High, §§5.6.4 and 5.7.4.** [Phase 38 tests](../crates/wrela-cli/tests/phase38_e2e.rs) conditionally compare artifacts with `if !r.artifact.is_empty()`. Both interfaces can agree on unsupported lowering. Keep this protocol test. Add a separate gate that requires nonempty artifacts, actual dispatch and six-way results per required cartridge.
2. **High, §5.7.2.** [EmbodiedWorld](../cartridges/showcase/EmbodiedWorld.Wrela) accumulates a clamped command and maps `if action < 10` to just two velocity updates. Even rest applies thrust. Require effect and cost tests for all 21 commands plus a stationary rest fixture. This is showcase work alongside compiler work.
3. **High, §5.6.2.** [The temporal renderer](../crates/wrela-gpu/src/sdf_observe.rs) still dispatches `PERCEPTUAL_4K_SDF_WGSL`. [The worker](../spec/WrelaSpec/OracleWorker.lean) constructs an identity pose and reference frame using `defaultMem`. Require changing pose and live state, matching sensor and display outputs, occlusion controls and read-only state evidence.
4. **Medium, §6.** [Rust operation tags](../crates/wrela-tune/src/oracle.rs) and numeric worker dispatch are separate. [Code generation](../spec/WrelaCodegen.lean) emits rewrite rules. Generate the wire schema and codecs with cross-language fixtures.
5. **Design judgment.** [World probes](../crates/wrela-tune/src/world.rs) rebuild state, input and output payloads. [Worker frames](../spec/WrelaCore/OracleFrame.lean) are limited to 16 MiB. Add versioned resident snapshots, bounded page transfers and batched probes before scaling.

## Spec

1. **Exact observation.** Phase 37 §5.5.2 requires agreement within the certified error. C1 is a counterexample for the accepted zero-error path.
2. **Lowering coverage.** Phase 37 requires bit-identical behavior. [The joint gate](../spec/WrelaVerify/EndToEndV2.lean) uses [a narrow Wasm fragment](../spec/WrelaBackends/WasmCodec.lean) and [GPU workgroup and storage checks](../spec/WrelaBackends/ParToWgsl.lean). The inspected [WGSL emitter](../spec/WrelaBackends/WgslCodec.lean) has center-only stencil arithmetic, consecutive edges for flux, an unconditional clock body and a barrier default. [ParIR](../spec/WrelaIR/ParIR.lean) uses actual topology, snapshot and evolving memory, masks and ordered effects. Both inspected direct routes exclude these broader cases. These are risks of expanding the gate, separate from the observed pixel failure. Require independent semantic eligibility and rejection of every unsupported subexpression before widening coverage.
3. **Batch verification.** S1 requires audit observations at the required ticks. The original C2 test exposed an endpoint-only check. The paired retest now reports the first failure. Require committed-prefix evidence for mandatory stops.
4. **Optimizer connection.** Phase 37 §5.5.3 calls for `ParIR → ScalarIR → AuditWasm`. The worker inspects optimized [SSA](../spec/WrelaIR/ScalarIR.lean) while [the end-to-end theorem](../spec/WrelaVerify/EndToEndV2.lean) derives artifacts directly from ParIR and shows original SSA well-formedness. `EmbodiedWorld` returned zero bindings, zero SIMD loops, `wellFormed=true` and `exactLowering=false`. Require whole-body refinement and evidence that the measured artifact consumed the optimized form.
5. **Hardware evidence.** Phase 39 requires six-way parity. Current positive checks cover TypedDecl, ParIR, AuditWasm, Wasmtime and Metal. Add the same-workload K-step SRAM result. A tiled kernel from a different fixture cannot fill that column. No unrelated scope expansion identified.

Standards review found four open requirements and one design concern, led by missing positive artifact coverage. Spec review found five gaps, led by the accepted zero-tolerance pixel mismatch.

## C3. Compiler work in dependency order

Keep the five-library import direction and the existing 14 constructors. No general-purpose compiler inside each agent. The following slices describe ownership and suggested order. Rows C3.1–C3.4 help close existing compiler obligations. C3.5–C3.7 are frontier extensions. Do not make Phase 39 depend on the new research results.

| Slice | Owner and change | Evidence before retiring the old path |
|---|---|---|
| C3.1 Eligibility and diagnostics | `WrelaBackends` and `WrelaVerify`. Make each backend return an artifact plus checked support evidence or the first unsupported source span, node, kernel, type, mode and reason. Keep full diagnostic coverage in inspection. | Reject a nested unsupported operation, insufficient fuel, an uncovered WGSL expression and C1 out-of-range input. Emit no successful empty kernel. Keep separate status for checking, lowering, proof, artifact, adapter, actual dispatch and parity. |
| C3.2 Common executable subset | [ParLower](../spec/WrelaIR/ParLower.lean), ScalarIR, Wasm and WGSL. Lower column reads with typed loads first. Add scalar operations, masks, ordered lets, structured conditionals, snapshots, actual clocks and hold refresh. Split compound loops only with an alias and dependence proof. | Retain the direct read case from the retest. Move the slow case to direct execution. Change `y` during a run. Compare `prev` against a read after a write. Test clock crossings, inactive elements, SIMD tails and fixed-point ties. Prove equivalence through the chosen optimized body. Retain the difference between differential coverage and the universal result for each route. |
| C3.3 World operations | `WrelaIR` and both emitters. Supply actual neighborhood iteration, source and destination reservations, reductions, collisions, active pools, bounded tables, queues, multiword vectors and ray queries. Support a correct bounded sequential lowering first when parallelization is unproved. | Pass the full C2 matrix, including the exact Morton stencil, sparse churn, a collision and a moved occluder. Compare the same declared loss, paid gradients, rewind and replay separately. A CPU fallback never qualifies a GPU path. |
| C3.4 Integration | `WrelaVerify`, worker, CLI, GPU and web. Bind laws to the actual typed predicate, serialize the actual schedule and tie decoded artifacts to it. Exercise changing frames, outputs, commands, sensors, clocks, first failures and read-only poses. | Meet [Phase 39](WRELA_DEEP_ARCHITECTURE_PLAN.md) on current sources including 500 random worlds, all required workloads, six paths, blind controls and measured performance gates. Report old fixtures separately. Keep the emitted-shader proof distinct from hardware tests. |
| C3.5 Scale and replay | `WrelaCore`, `WrelaLang`, manifest, host and web. Migrate the [32-bit clock](../spec/WrelaLang/SoaLayout.lean) to S2. Add typed segmented views, immutable snapshot IDs, bounded transfers, event ordering and transactional restore. | Cross `2^32` with a delayed input. Exercise a multi-page world larger than a worker frame, a partial last page and rebinding during migration. Prove R2 assembly and W3 ownership. The 16 MiB transport limit, 4,096-cell loop cutoff and Wasm state bound are independent. |
| C3.6 Learner | `WrelaIR`, [ParAD](../spec/WrelaVerify/ParAD.lean) and `WrelaVerify`. Preserve owner, read support, memory version, charges, draw identity, gradients, continuation and termination across lowering. Emit S9 dependencies and run the S11 bounded program evaluator as ordinary cartridge code. | Train one small private model over a changing sensor tape. Restore inside an unfinished search. Change a peer page, routing tie, gradient cut and branch budget independently. Compare blind twins, model revision, cost and subsequent action. |
| C3.7 Exact reuse | `WrelaVerify` plus untrusted scheduling in Rust. Check the effect summary, patch application, temporal certificate and earliest event against one reference. | Pass S6 and S9–S10 over a changing watershed and a sleeping learner. Log work rejected, replayed and saved. Demonstrate replay after an intermediate interruption. |

### First integration fixture

Start with 35 cells, two private agents, one delayed gate and a single editable object. Deliver alternating inputs. Move one conserved unit along a nonconsecutive edge. Read the pre-step and post-transfer amounts. Have the owner observe the object, update one private counter and issue one raw actuator command. Hide it from the second observer. Change pose without a world input. Pause before delivery, restore with a cold page and compare the ordered trace. Introduce a transient violation and require first-failure reporting.

Build this incrementally, retaining the first failing slice. Repeat with 4,097 cells partitioned across a seam. Record the linked source and dependency set, lowering path per source operation, backend predicate decisions, schedule, actual workgroups, memory high-water marks, input and output bytes, first divergent tick and first differing field. A hand-written equivalent shader, silent serialization on the host or a matching endpoint hash is insufficient.

## C4. What belongs outside the compiler

- The compiler supplies bounded data, typed arithmetic, checked effects, memory isolation, reproducible execution and evidence. Keep puzzle rules, proof tactics, goal hypotheses, material recipes, species behavior and learned concepts out of its opcodes.
- Implement private languages as data and bounded interpreters under S11. Specialize hot programs only after equivalence checking. A new learned definition cannot create a privileged host call, a new action, or a new trusted lemma.
- Keep the arbitrary research proof checker separate from the compiler's own proof base. Verify submissions in an isolated, pinned environment. No agent-supplied declarations enter the trusted modules or the simulation certificate.
- Report a production gate as passed only when the shipped workload used that path. Keep optional accelerators replaceable. Preserve user edits to the live compiler and repeat this audit after the other session finishes.

## C5. The local M4 development loop

Implement this alongside the current compiler repairs. Carry the same loop into the frontier phases. The first result must answer a question about the edit. An acknowledgement, cached success for the previous source or a green type check on a changed physical law cannot count as a behavioral verdict.

### Run a small check today

Use the current build of the CLI and oracle from the same revision. After changing compiler source, rebuild affected targets before accepting results. The following commands use the real [five-cell transfer example](../cartridges/examples/Transfer.Wrela). Run from the repository root. Stop on the first unexpected result.

```sh
(
set -eu
sample=cartridges/examples/Transfer.Wrela
target/debug/wrela check "$sample"
target/debug/wrela run "$sample" --ticks 2 --verify par
target/debug/wrela run "$sample" --ticks 2 --verify hardware
)
```

Expect two checked steps, two samples each of `closed` and `dye_closed`, no failed step and `variation=2008`. The heat values are 18, 20, 20, 20 and 22. A no-op conserves total heat but would give 2,000. Require `hardwareExecuted=true` and the actual adapter on the hardware path. Inspect `--stage ssa` on a route change. Preserve the distinction between measured dispatch and the proof flags.

On a disposable copy replace `shear age` with `shear typo` and require `E3002` at that write. In a fresh copy change `== 100;` to `== 99;` and verify two ticks under `par`. Require a nonzero exit, `firstFailedStep=1` for `closed` and no failure for `dye_closed`. A parse error, launch failure or skipped device never satisfies a semantic negative. Restore the original and require a fresh pass. Keep these cases in the local regression set.

### M4 measurements and targets

Observed on 2026-12-14 with local debug binaries copied during compiler development. These timings describe this fixture only. Worker timings include the framed request and decoded response. CLI timings include process startup through exit with output captured. Neither measures saving a file in an editor. Discard five warmups per row. Use sequential samples and nearest-rank percentiles. The operating system's file cache may be warm.

| Operation | Samples | p50 | p95 |
|---|---:|---:|---:|
| Persistent worker, identical source check | 500 | 0.053 ms | 0.062 ms |
| Persistent worker, change age initializer each time | 500 | 0.272 ms | 0.606 ms |
| Persistent worker, unknown field | 500 | 0.266 ms | 0.287 ms |
| Persistent worker, two ticks and incorrect conservation law | 300 | 4.18 ms | 4.49 ms |
| Fresh CLI, unknown field | 30 | 23.2 ms | 24.0 ms |
| Fresh CLI, successful check | 30 | 23.0 ms | 24.0 ms |
| Fresh CLI, incorrect law under ParIR | 30 | 46.3 ms | 47.1 ms |
| Fresh CLI, successful ParIR comparison | 30 | 46.6 ms | 47.4 ms |
| Fresh CLI, hardware comparison including Apple M4 | 30 | 143 ms | 150 ms |

For the worker use `Operation::Check` and `CheckParV2` on the closed example. Vary a trailing comment on the two failure cases to invalidate exact-source reuse. Start each simulation from its initial state. Check the response on every trial. The measured `wordRegions` route executed on Metal with both universal proof flags false. This is additional coverage beyond C2. It does not rerun the C2 matrix. Snapshot SHA-256 prefixes for CLI, oracle and sample were `63e70fbd26bb`, `bc01e567bdda` and `4c0c00442b7f`.

| Proposed p95 from save to visible result | First decisive result |
|---|---|
| ≤50 ms | Source, type, ownership, shape or unsupported-operation diagnostic for a small cartridge edit. |
| ≤100 ms | Changed two-tick behavior, expected law failure or small reference mismatch. |
| ≤500 ms | Focused warm Wasmtime and M4 Metal comparison, including actual readback. |
| ≤1 s | First corrected interactive frame on the already open browser route. Record input latency separately under R4. |
| ≤5 s | Affected Lean module or Rust crate checked and the smallest failing regression rerun after a leaf implementation edit. |
| ≤30 s | Local integration sample with separated agents, seam transfer, observer, first stop and restore. |

These are design targets for the indicated fixtures. Report foundation edits with wide invalidation, cold startup and clean rebuilds separately. Track save, file detection, queuing, invalidation, build, worker, device, readback and presentation. Measure passing and failing edits separately. Report p50/p95, worst wait, stale results and timeouts. Include a scripted burst of edits followed by a quiet period. Require a result for the final edit and count superseded work. Do not trim a slow tail by discarding timeouts.

### What runs on save

Run affected checks in dependency order. Start independent checks concurrently only if the first result stays within budget. For a cartridge change, check the edited source and immediately replay the shortest affected behavior. For a backend edit, rebuild the affected target and compare the changed route with the reference. For a visual edit, reload the [B1 route](WRELA_FRONTIER_BROWSER_PLAYTESTS.md#b1-start-with-a-playable-browser-build). For a proof edit, check the changed declaration and a rejected mutation. On an unknown dependency, widen the check and show what is still pending.

Use a single queue for the newest revision of each fixture. Cancel obsolete work at safe boundaries and keep long jobs from blocking a new diagnostic. Preserve failures with their original revision. After a quiet interval run the integrated sample. Before promotion, repeat from a clean build with caches disabled and compare the results. Fail the loop on even one stale verdict.

### Implementation order

1. Exercise the existing `wrela watch` path with `python3 scripts/v2_watch_test.py --samples 30`. Complete missing behavior in that path. Reuse one Metal device, loaded artifacts and the open browser fixture. Route on the changed dependency. Make no network request. Show generation, artifact revision, selected comparisons and the pending checks. Preserve the one-shot controls.
2. Invalidate by linked modules, assets, compiler and worker versions, schema, layout, schedule, adapter and evidence dependencies. Replace a rebuilt worker atomically. Reject stale answers by generation. Test import-only changes, a changed toolchain, a stale asset, deliberate digest collisions and rapid undo. Force a cold replay on uncertainty.
3. Pair every optimized path with the smallest unequal case, then reduce failures by input prefix, active cells and statements while retaining the same path and fault. Save a reproducer containing source, compiler identity, seed, tape prefix, route, expected result and first difference. Check that replay from a clean process still fails before accepting the reproducer.
4. Feed local counterexamples into the full suite. Before integration require a clean rebuild comparison, all affected tests and real adapter evidence. At release run the complete §2.2 suite and §1.4 review. Measure isolated performance without competing builds. A development cache is never a substitute for the independent run.

## C6. Language, tooling and code quality

Apply [§1.1.2](WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md#112-improve-wrela-in-every-phase) from Phase 39 onward. When a real workload exposes a design problem, keep the smallest example and the desired behavior together. Choose the intervention that fixes it across the affected callers.

| Evidence from the work | Change to try | How to check it |
|---|---|---|
| Cartridges repeat a subtle convention, such as testing a signed ray depth before treating it as a hit | Give the concept a precise name and a library operation. Use a type or checked language rule when misuse can be ruled out statically. | Convert the real callers. Test a miss, a surface hit and both sides of the contact threshold. Show where an invalid use fails. |
| A valid program needs a host workaround or loses its meaning during lowering | Define the source rule, its effects and its costs. Lower through the existing verified operations. | Compare a changing witness with the reference on each supported route. Reject unsupported routes at the source span. Extend the affected proofs and mutation tests. |
| Finding a divergence takes manual buffer inspection or a long rerun | Preserve source locations through lowering. Add a focused trace, replay or profiler view to the existing tools. | Inject a known fault. Recover its first tick, agent, field, expected and actual values from a clean process. Measure diagnosis time and overhead with tracing disabled. |
| A small feature forces unrelated edits or inconsistent fixes | Put the rule in one owning module. Derive bindings, layouts and diagnostics from its checked definition where practical. | Repeat the triggering change and identify which sites still need human edits. Keep independent test oracles capable of disagreeing with production. |

**Design for the next reader.** Name domain concepts, units, ownership and failure modes explicitly. Make illegal combinations unrepresentable where practical. Keep public interfaces small and typed. Separate deterministic rules from device, file and UI effects. Document the invariant and why an unusual implementation is necessary. Delete superseded paths once current callers use the replacement and the required behaviors pass. Keep the executable reference and regression cases.

**Evolve the language deliberately.** For a public change, include a runnable example, an invalid case with actionable diagnostics, and updated documentation and affected tools. Breaking changes are allowed throughout development. Update current examples, callers and tests in the same change. Invalidate stale builds and caches. Reject unsupported artifacts and saves before changing state. No old readers, shims or migration tools are required. Verify replay, branching and cold restore using the current format.

**Change exercise for every phase review.** Have the reviewer make one representative follow-up change on a disposable copy using the documented interface. Run the focused test, introduce a plausible error, diagnose it and restore a clean pass. Record the command, unexpected dependencies, feedback time and any remaining workaround in the [execution record](WRELA_FRONTIER_WORLD_REPORT.md). For performance claims, compare the same workload under C5. For clarity claims, show the old and new call sites and explain which mistake became harder to make. Fix exposed design defects before promotion. A phase can pass without adding a language feature.
