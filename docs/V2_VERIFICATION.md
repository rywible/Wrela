# V2 compiler verification on Apple M4

**Both showcase worlds now build and run on Metal and Wasmtime. Phase 39 is open.**
The [twelve C2 inputs](WRELA_FRONTIER_COMPILER_READINESS.md#c2-separate-checking-execution-and-deployment)
measure particular language boundaries. They do not estimate acceptance of arbitrary Wrela programs.
This report updates the [earlier snapshot](WRELA_DEEP_ARCHITECTURE_REPORT.md).
Measurements use a local debug CLI on macOS arm64 with Apple M4 integrated graphics,
Metal and a shared working tree based on `d5b338d`. See the evidence for binary
hashes. The commit alone cannot identify these uncommitted sources.

The [source manifest](evidence/v2-sources.sha256) covers the Rust, Lean, script
and cartridge trees and both Cargo files, including untracked implementation
files. Documentation and build products are outside the source digest. Check
the manifest against the checkout before comparing runs.

```sh
shasum -a 256 -c docs/evidence/v2-sources.sha256
shasum -a 256 docs/evidence/v2-sources.sha256 target/debug/wrela spec/.lake/build/bin/wrela-oracle
```

<!-- handoff -->

## Current Frontier checks

The handoff manifest and the measurements below describe an earlier snapshot.
See the [execution record](WRELA_FRONTIER_WORLD_REPORT.md) for later changes,
counterexamples and pending qualification. For a focused edit run one of these
from the repository root after building the worker and CLI.

```sh
python3 -B scripts/v2_leaf_test.py
python3 -B scripts/v2_watch_test.py --case conduction --samples 1
target/debug/wrela watch cartridges/examples/Conduction.Wrela --verify proof --require-integer closed
target/debug/wrela prove cartridges/showcase/SimWorld.Wrela --require-integer energy_closed
target/debug/wrela prove cartridges/showcase/EmbodiedWorld.Wrela \
  --require-integer heat_closed --require-integer light_closed \
  --require-integer sound_closed --require-integer scent_closed \
  --require-integer body_energy_closed
```

`--require-integer LAW` is repeatable. On `prove` it implies `--v2 --require-all`.
The named laws must also pass the [integer checker](../spec/WrelaVerify/SourceLedger.lean).
It checks nonnegative inventories, representable intermediate balances and an
exact sum through every committed source tick. The checker recognizes ordered
matched transfers and [diffusion](../spec/WrelaVerify/SourceConduction.lean)
with checked previous-state reads, arithmetic and source reservations.
Change both shifts in `diffuse_3d` from five to four in a test copy. A modular
sum can still be proved even when the first step overdraws the interior site.
The watcher reports `missingIntegerProofs` and fails that generation. The
Python check makes and restores this edit in a temporary linked world.
Device comparisons and thermal stability have separate obligations.

### Delayed input, first stop and cold replay

Run the short continuation check with the worker and CLI built from the same tree.
The [smallest seam](../crates/wrela-cli/tests/fixtures/regions/Interval.Wrela)
has 257 cells. The [integration world](../cartridges/examples/Seam.Wrela)
also observes an editable object, issues paid gaze commands and relays an input.
The scripts use temporary files. Select one size for a local check.

```sh
target/debug/wrela run crates/wrela-cli/tests/fixtures/regions/Interval.Wrela --ticks 2 --verify tiled
python3 -B scripts/v2_seam.py --cells 35
python3 -B scripts/v2_seam_faults.py --cells 35
python3 -B scripts/v2_seam_watch.py --cells 4097 --samples 1
cargo test --offline --locked -p wrela-cli --lib inspect::replicas -- --test-threads=1
```

The [driver](../scripts/v2_seam.py) generates ordinary and paired tapes, the stop
configuration and a cold restart. For your own tape, use the same linked world
and the same complete list of messages on both invocations.

```sh
world=cartridges/examples/Seam.Wrela
target/debug/wrela advance "$world" --verify hardware --tape events.json \
  --until 1 --archive first.pages --trace-out prefix.bin
target/debug/wrela advance "$world" --verify hardware --tape events.json \
  --at 1 --from first.pages --trace-out suffix.bin
```

Each event has a zero-based `at`, channel name and payload bytes. `--until`
and `--at` count attempted transitions. The trace includes the shared boundary.
`--stops` takes a JSON array such as
`[{"probe":"sink","min":30,"run":2}]`. Crossing the threshold for the requested
number of consecutive commits seals the run with all coincident reasons. To
resume a detector stop use `--acknowledge` with its exact one-based event ID.
For later restores give `--controls` the JSON array of already consumed IDs.
A false law rejects the candidate, retains the prior state and cannot be
acknowledged. Diagnostic `run` can continue beyond that boundary.

`advance` checks each candidate on TypedDecl, ParIR, AuditWasm, Wasmtime and the
ordinary GPU shader before advancing. Restore reconstructs the prefix from zero
on the first three paths, compares the archive byte for byte, then initializes
fresh hardware replicas. Cost grows with history. Paired GPU comparisons use
`run --verify tiled` separately. Queue both messages before each pair. A new
input between the two substeps is rejected. The seam checks compare each input
ring against its own queue schedule, including the extra unread message.

Use `wrela watch WORLD --verify advance --events --at 1 --tape events.json`
for the save, reload and suffix comparison. A warm worker may reuse exact
artifacts on the same device. Each edit starts with fresh mutable storage.
`--record DIR` on the seam driver with an explicit size saves the linked
sources, compiler decisions, observations, traces and exact page image.

## Reproduce

Use the repository root, pinned Lean toolchain, locked offline Cargo dependencies,
Python 3, Node and a real GPU. The Chrome test accepts a `CHROME` executable path.
Run timings serially. Replacing a binary invalidates a matrix run.

```sh
scripts/check-v2.sh
scripts/check-v2.sh all
target/debug/wrela prove cartridges/showcase/SimWorld.Wrela --v2 --require-all
target/debug/wrela prove cartridges/showcase/EmbodiedWorld.Wrela --v2 --require-all
python3 -B scripts/v2_browser.py
python3 -B scripts/v2_differential.py --seed 93005 --cases 100
python3 -B scripts/v2_differential.py --seed 9111 --cases 500 --vectors
python3 -B scripts/v2_ad.py
python3 -B scripts/v2_watch_test.py --samples 30
target/debug/wrela run cartridges/showcase/SimWorld.Wrela --verify hardware --ticks 65
target/debug/wrela run cartridges/bench_v2/stencil3d_64.Wrela --verify tiled --ticks 4 --out /tmp/tiled.state
target/debug/wrela run cartridges/bench_v2/stencil3d_64.Wrela --verify par --ticks 4 --out /tmp/raw.state
cmp /tmp/tiled.state /tmp/raw.state
cargo run --offline --locked -p wrela-cli --example v2_throughput
python3 -B scripts/v2_matrix.py --repeats 3 > /tmp/v2-matrix.json
```

The default check builds Lean, audits the named declarations, exercises the CLI,
verifies both Transfer laws, tests watch invalidation and requires eleven named
contract tests. The full check adds the serial workspace, generated programs,
the real showcases, ray contacts, multiword effects, the large stencil and offline AD. A filtered
suite that ran no relevant tests fails. Browser, latency distributions, warm
throughput and the twelve-row gate are separate commands.

## Execution coverage

[Matrix data](evidence/v2-m4.json) includes source and artifact SHA-256 hashes,
the cartridge tree digest, adapter, timings, emitted vector loops, end state,
measured boundaries and failure reasons. Each row uses fresh CLI processes.
Check and build are single wall times. Verification columns are medians of three
in milliseconds including compilation, setup and readback at every commit.
The paired column includes the entire ordinary comparison again.

<!-- matrix -->

### What counts as a comparison

The [worker](../spec/WrelaSpec/OracleWorker.lean) evaluates TypedDecl, the selected
ParIR schedule and decoded AuditWasm on the same entering frame. The
[host](../crates/wrela-cli/src/inspect.rs) advances Wasmtime and ordinary Metal
independently. Tiled mode also dispatches two ticks together, preserving a
checkable midpoint. Every transition compares state, input and output bytes.
The two-tick path requires no external frame replacement between its steps.
Operational mismatch reports retain the backend, boundary, segment, first
differing byte offset and any public ABI location label. They reject the
same mismatches without emitting either byte's value, including input and
output ring payloads. Explicit local trace/export files are unchanged and
can contain private state; keep them on an authorized debugging machine.

The original fourteen ParIR constructors remain intact. A
[scheduled program](../spec/WrelaIR/WordEval.lean) is either a gate program
carrying evidence that no kernel delegates to the source statement evaluator,
or a nonempty register program. The latter interpreter gets the operations
and memory alone. It has no source fallback. The compiler checks each raw
kernel against the elaborated dynamics before lowering it. A direct run
requires a schedule, including when the raw plan contains sequential statements.

`run --verify par` still exercises the original gate interpreter. Its
`referenceKernels` lists shared sites. In direct mode these original sites appear
under `rawReferenceKernels`, while `referenceKernels` describes the schedule that
ran. The matrix requires the latter to be empty, a positive full
`scheduledParSteps` count, audited artifacts, emitted SIMD stores inside loops,
six distinct paths, complete paired dispatches and no observed law failure.
It additionally reruns the raw comparison and checks the same endpoint.
The matrix checks the names of laws and probes against the ABI, requires a
positive sample count per law and compares the monitors and probe values across
runs. These implementations share the language definition, layout and primitives.

The [vector test](../scripts/v2_vector.mjs) walks the emitted Wasm instructions
and executes each binary with V8. For each loop it suppresses vector stores,
then separately substitutes a different same-width vector arithmetic or bitwise
instruction. A live loop must change a committed state byte under both mutations.
The baseline must match the raw ParIR state. The report includes the instruction
offset, first affected step and byte. This exposed a copy-only stencil commit.
The vector backend now gathers deltas, then adds them to the entering state on
commit. A checked gather/commit pair binds the period, lane count, columns and
register indices. The tail applies the same addition. Lean proves that deferring
the initial word preserves modular addition. A live loop does not establish
vectorization of every operation or a speedup.

### Showcases and unfamiliar inputs

* The [showcase test](../crates/wrela-cli/tests/phase38_e2e.rs) drives ten
  changing SimWorld messages through an eight-slot ring and checks the exact
  output including the full-ring case. It checks four EmbodiedWorld steps
  including predicted depth 1,078 after step two. Node executes both artifacts
  with the same frame tape. [Headless Chrome](evidence/v2-browser-m4.jsonl)
  separately instantiates the repository loader with each emitted manifest,
  compares the state after two ticks to tiled validation and rejects a one-byte
  Wasm mutation. This tests the loader and WebAssembly, separate from WebGPU.
* The [65-step run](evidence/v2-sim65-m4.json) covers the SimWorld clocks
  with five samples of `colony_truth` and 65 of `energy_closed`. It compares
  five paths and has no tiled dispatch. The four-step matrix run independently
  checks both tiled pairs.
* [EmbodiedWorld](../cartridges/showcase/EmbodiedWorld.Wrela) used to count a
  ray miss as contact. All paths could agree on the wrong result. The guard
  now requires the current hit to lie in [0, 64). With half-depth 24, boxes at
  z = −128, 24, 56, 87 and 88 give first hits −1, 0, 32, 63 and 64. The test
  checks cumulative depth and contacts on two successive steps, including the
  64 → 63 entry into contact. Two misses give depth −2 and zero contacts on
  step one. A zero-depth hit on each step adds two contacts per agent.
* The [small fixtures](../crates/wrela-cli/tests/fixtures/regions) isolate
  clocked refresh, entering versus current reads, queue transforms, packed
  motion and reversible updates. Two loops over 35 lanes give 1,400 after two
  steps and 1,610 after replacing the entering read with a current one.
  The compiler can fuse pure same-domain loops with fresh lexical bindings
  and retained storage versions. Ordered effects and indexed stores block
  that optimization.
* Snapshot flux lowers to a runtime gather and separate commit. The gather
  accounts for both directed contributions, including arithmetic right shifts
  of negative amounts. Radius-one Morton grids use interleaved coordinate
  masks. Linear and rectangular grids use strides and signed floor division
  for radii one through three. The tests exercise 850, 212, 198 and 510
  directed edges, including duplicate wrapped offsets. A current read that
  needs ordering fails closed outside the small ordered path. Static expansion
  remains bounded to 128 directed edges.
* The [64³ stencil test](../crates/wrela-cli/tests/phase38_e2e.rs) visits each
  undirected Cartesian edge once in Rust and computes both directed amounts.
  It checks all 262,144 cells and the complete state buffer over four commits
  against Wasmtime, ordinary Metal and paired Metal including both midpoints.
  Every step has nonzero activity and zero signed 64-bit total. The halo pass
  retains the entering buffer and owns a 4³ core inside an 8³ tile. This test
  does not substitute for TypedDecl, scheduled ParIR or decoded AuditWasm.

### Warm throughput and storage

The [benchmark](../crates/wrela-cli/examples/v2_throughput.rs) uses the same
source for all four paths. The scalar and vector Wasm binaries must differ.
After one warmup per path, it rotates execution order for twelve samples.
Each sample advances a persistent world. After each round it checks the clock
and all three segments against scalar Wasmtime. Timings include host calls,
GPU submission, completion and paired midpoint instrumentation. Setup, mapping,
readback and validation are outside the timed interval. Storage is allocated
linear memory or bound GPU buffer bytes. It excludes driver allocations, peak RSS
and workgroup storage. [Raw samples](evidence/v2-throughput-m4.json) include
setup time, shared bytes, batch sizes and artifact identifiers.

| World | Scalar µs/tick | SIMD µs/tick | Metal µs/tick | Paired µs/tick | KiB Wasm / Metal / paired |
|---|---:|---:|---:|---:|---:|
| SimWorld | 19.841 | 18.405 | 3,406.688 | 3,190.342 | 7936 / 7872 / 8000 |
| EmbodiedWorld | 17.047 | 15.492 | 441.818 | 345.720 | 384 / 320 / 320 |
| particles_soa | 1.662 | 2.129 | 210.502 | 143.828 | 384 / 256 / 320 |
| hv4k_bundle | 26.617 | 25.855 | 1,274.927 | 1,399.744 | 384 / 256 / 320 |
| rev_ad_fit | 1.136 | 1.035 | 90.153 | 65.115 | 384 / 256 / 320 |
| sdf_raymarch3d | 242.294 | 242.675 | 516.505 | 502.266 | 384 / 256 / 320 |
| stencil3d_64 | 13,504.448 | 13,486.011 | 1,347.354 | 3,048.870 | 2432 / 2368 / 3456 |

Ordinary Metal won only the large stencil in this run, at about 10.0× scalar
Wasmtime. Its paired variant was about 4.4× scalar and took 2.26× the time of
ordinary Metal. For particles the vector binary was slower than scalar. The
scalar reference uses the same compiler. These data do not establish a win
against a tuned native implementation. Small worlds remain sensitive to launch
and synchronization costs. Wasmtime caches the typed export and no longer
hashes all memory for a step that only returns fuel use.

### Performance isolation

The older Phase 30 four-million-cell bandwidth benchmark measured 0.74×
with competing generated GPU jobs, below its 1.05× threshold. It measured
2.52× when run alone, with the same state hash. Both measurements concern
a separate one-dimensional stencil fixture. Neither result is credited to
the V2 three-dimensional stencil. The script runs workspace tests serially
and waits for completion before starting the generated expression checks.

## What the proofs cover

* [Certificates](../spec/WrelaCore/Cert.lean) separate the goal proposition
  from the certificate representation. An accepted certificate must prove that proposition.
  This design still needs a review of the proposition and a reachable example.
* [Sum laws](../spec/WrelaVerify/ParLawVerify.lean) bind the named typed predicate,
  reduction, column, initial value and transitions. The [source theorem](../spec/WrelaVerify/ExecutionPlan.lean)
  carries the result to the reported law on every prefix from initialization.
  It proves modular i32 conservation. A standalone arithmetic witness cannot
  certify an unrelated declaration. Strict proof mode rejects an empty set.
* [Transfer components](../spec/WrelaVerify/ParLawVerify.lean) bind the typed
  column, initial sum, declared flux and a changing unit transfer. The theorem
  proves the actual law over ordered transfer traces with arbitrary amounts
  and interleaved disjoint writes. The unit transfer witnesses the projected
  relation. It need not occur in the initial world. The checker finds this
  component for SimWorld energy and all four EmbodiedWorld sums. Proving
  that every concrete dynamics and refresh stays within the relation remains
  open. Full proofs remain **0/2 and 0/4**. Transfer is **2/2**. A modular
  invariant alone cannot rule out negative physical quantities or overflow.
* [Migration](../spec/WrelaIR/ParSchedules.lean) distinguishes layout and law
  compatibility from live admission. The live theorem needs an inhabited invariant,
  successor existence, preservation and truth of the actual laws. A compatible
  manifest does not synthesize these obligations.
* [Decoded execution](../spec/WrelaVerify/EndToEndV2.lean) covers the supported
  constant-shear fragment and full committed memory traces over admissible input tapes.
  Only the first two matrix rows carry this Wasm model proof. This does not verify
  Wasmtime, a graphics driver, the emitted WGSL or the new compiler routes.
* [Value numbering](../spec/WrelaVerify/WordRegion.lean) preserves existing pure
  register values and returns the requested value. The schedule proof preserves
  ParIR evaluation across eligible dispatch fusion. Tests inspect the emitted
  vector instructions and pass counts, mutate a shader and recompute its
  fingerprint. A well-formed artifact can still produce the wrong state.
* [Artifact and schedule acceptance](../spec/WrelaVerify/ExecutionPlan.lean)
  ties compilation of closed source to the selected schedule, round trips
  the emitted modules and preserves decoded Wasm evaluation. The
  [instruction proofs](../spec/WrelaVerify/WordRegion.lean) relate actual
  scalar binary, selection and six SIMD binary instruction sequences to
  register values, including all four lanes. Other lemmas cover periodic
  clock masks, paired flux arithmetic and masked halfword packing. These
  are component proofs. Complete loop, address, scheduling and source
  equivalence for general regions remains open. The WGSL codec theorem
  does not verify shader execution. Hardware results assume the runtime,
  driver and device.
* [Commit validation](../spec/WrelaVerify/ExecutionPlan.lean) connects accepted
  source, the selected schedule and decoded emitted bytes to equality of all
  three observable segments **when the actual worker check succeeds**. This is
  conditional on the particular entering frame and successful check. It cannot
  establish success for arbitrary future inputs. The
  [array-local evaluator](../spec/WrelaBackends/WasmRegs.lean) refines the list
  model for arbitrary code, fuel, nesting, stack and locals, including underflow
  and out-of-range accesses. The scheduled interpreter also proves native word
  arithmetic equal to its bit-vector model. The Lean compiler uses both equalities
  during code generation. Check the calls to `WasmRegs_run` and `WordRegion_fastBinary`
  in the generated C under `spec/.lake/build/ir`.
* [Observation](../spec/WrelaIR/ParObserve.lean) proves that unpacking the RGBA
  buffer yields the RGB used for the display hash while the WHT sensor transform
  is invariant under display tolerance. In the 3×3 sphere regression, tolerance
  two changes RGB by exactly two levels. The old buffer still contained the exact
  frame. The check fixes both hashes and compares actual pixel bytes. This
  separates the Lean sensor obligation from GPU scanout comparisons.
* [Scanout](../spec/WrelaBackends/Scanout.lean) computes wide squared norms as
  two words. Previously 65,536 squared wrapped to zero. The accepted 1×1 sphere
  at `move(65536,0,-1024)` produced RGB `[116,134,121]`. It now gives
  `[24,36,64]` on both Lean and Metal. Moving the camera by 65,536 restores
  the hit at `[42,42,66]`. The regression checks eleven translations, two poses,
  RGB and frame hashes, plus four explicit E9101 rejections. Lean checks limb
  arithmetic, trial comparisons and numeric bounds. The recursive scene range
  analysis and emitted shader still need an end-to-end proof. Poses support
  translation with identity orientation and dimensions up to 8,192 per axis.

### Preventing empty successes

Use the [contract tests](../crates/wrela-cli/tests/phase38_e2e.rs) when extending
a backend or adding a law. Each new claim needs all four checks.

1. Produce a reachable witness that changes the result. Assert an independently
   computed value as well as agreement between implementations.
2. Change one relevant premise. Demand the intended rejection, first differing
   byte or first failed step. Test a run that recovers before its endpoint.
3. Require nonempty artifacts, the selected route and actual execution. Compare
   every observable commit. Keep proof, eligibility, dispatch and performance separate.
4. Add a named gate. An empty filtered suite, a missing critical theorem, a
   skipped adapter or a run of zero transitions cannot discharge that claim.

For example, the five-cell Transfer conserves two totals. Its heat variation
changes from 2,000 to 2,008 after two steps. A four-cell Morton grid with 12
directed edges gives 1,620 after one step. A chain traversal gives 1,602.
A separate driven 3D test checks every cell against a coordinate stencil,
including signed extremes. EmbodiedWorld now transfers heat, light, sound and
scent from hotter to colder neighbors using divisors 32, 64, 128 and 256.
This changes dynamics away from a uniform state. The uniform initial state
alone cannot validate transport.

The hardware test runs 500 generated constant shears and five directed sizes for
four ticks. This exercises two operators and multiple tails. Tiny worlds below
four lanes have no SIMD loop. A different set of 500 worlds compares worker and
one-shot artifacts. Protocol agreement on unavailable artifacts earns no
hardware credit.

<!-- generated -->

The [offline AD check](evidence/v2-ad-m4.jsonl) runs a rational tangent and
reverse pass through executed branches with straight-through rounding and word
wrap. The five-lane Orbit case has loss 9,245 and gradient sums 8,170, 2,150 and
8,170 for position, velocity and gain. An entering-read mutation introduces a
cycle and must typecheck but fail inverse construction with E9114. On
`rev_ad_fit`, an independent Python recurrence checks loss and gain sensitivity
over 1,000 steps. The inverse checks 16,000 lane steps. The primal runs on all
six paths, with every paired midpoint checked. The gradients run in Lean,
outside the hardware comparison. This leaves emitted forward and reverse kernels,
FWHT and Landauer tape training obligations open.

## Edit loop

```sh
target/debug/wrela watch cartridges/examples/Transfer.Wrela
target/debug/wrela watch cartridges/examples/Transfer.Wrela --verify hardware
```

The default is two ParIR ticks. One JSON line identifies the generation, linked
source fingerprint, dependencies, mode, elapsed time and verdict. The watcher
compares actual file contents and resolved paths, including absent local overrides.
A changed source starts again at tick zero. It retains the worker and GPU device
and rebuilds executable sessions on changes. It checks the inputs again before
publishing, discards superseded results and replaces a changed worker based on
executable metadata. Restart after rebuilding the CLI. Polling can coalesce edits.
There is no browser hot reload, automatic compiler rebuild, or guarantee against
a change racing the final check. A broken worker or missing executable may require a restart.

[Thirty samples per cell](evidence/v2-watch-m4.jsonl) after five warmups.
Wall time starts before writing a temporary file and atomically replacing the
source, and ends when the client receives the JSON verdict. The CLI's own timer
starts after detection. These measurements exclude editor and display latency.

| Edit | ParIR p50 / p95 / max ms | Hardware p50 / p95 / max ms |
|---|---:|---:|
| Unknown field E3002 | 20.8 / 22.1 / 22.3 | 22.3 / 23.0 / 23.2 |
| Wrong heat law at step one | 42.7 / 49.0 / 69.2 | 115.4 / 118.8 / 120.5 |
| Passing two-tick transfer | 42.7 / 43.0 / 43.8 | 115.5 / 117.4 / 118.5 |

All three p95 budgets passed on this small edit fixture. The test also recovered
a missing dependency, observed import-only changes and checked the last revision
of a burst. A separate synchronized run replaced the live worker atomically,
observed a new process, edited the world during the next hardware verification,
discarded the stale generation and reported the new law failure. The watcher
suppresses the stale verdict. It does not interrupt a dispatched GPU command.

## Remaining architecture work

* Validate effect footprints and dependencies beyond the current lane, pool,
  table, channel and gather cases. Cross-loop conflicts that cannot retain
  the entering version must remain blocked. Product spaces, larger Morton
  radii, arbitrary masked neighborhoods and general queue transactions
  require more lowering work.
* Retain the worker on edits and the GPU buffers on repeated steps. Reusing
  live state across edits still requires migration and dependency proofs.
  Wide logical time, paged memory, device residency across source changes
  and exact incremental replay remain with the frontier work.
* Legacy removal still requires verified replacements for tested workloads.
  Source line count is no longer an acceptance criterion. The 14-constructor ParIR, a named axiom
  audit and nonempty mutation tests reduce the risk of vacuous acceptance.
  They cannot certify the adequacy of an arbitrary proposition.
* The checked-in showcases do not implement the entire planned cognitive
  architecture. Neither general learner training nor all blind controls are
  established by executing their current code.

**Welfare & Honesty Check** — No welfare inference, zero-energy conclusion,
blind-control equivalence or general hardware speedup follows from these runs.

### Compiled readouts

Use `target/debug/wrela inspect cartridges/bench_v2/phase40_watershed.Wrela --stage readout --out /tmp/measurement.wasm` to emit a diagnostic observer. The result names the clock period, state length, law targets, probe names, signed 64-bit output offsets and hashes. Copy a committed state into the beginning of the observer's own memory. At a firing boundary call `measure` with the entering tick and require a zero return code. Each row occupies eight bytes in little-endian order beginning after the aligned state. The observer has no reference to transition memory.

For instance, `probe total_water @deep { reduce(+, 0, for c: Cell => water[c]); }` is a valid sum over a public dense i32 column. The affine path accepts addition, subtraction and bounded nonnegative literal coefficients on the left. It widens before multiplication and accumulation. A second path counts lanes with a local Wrela predicate returning zero or one. The declared Wrela law is still checked separately during native execution. The additional wide monitor can detect a discrepancy of exactly 2³². It does not prove the transition or bound every intermediate expression in the source.

Changing a public field to `@mind`, multiplying two fields inside an affine sum or indexing a neighbor in a predicate rejects observer emission with E9116. Run `cargo test --offline --locked -p wrela-cli --test phase40_regions compiled_readout` for the positive and negative boundary cases. Use `python3 -B scripts/v2_watershed_test.py --verify` to exercise the observer on an isolated headless browser with an actual cartridge, including integer overflow and negative-state controls.
