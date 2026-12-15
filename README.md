# Wrela

Wrela programs describe worlds, clocked state transitions, observations and laws.
Lean checks and lowers the program. Rust runs its artifacts on Wasmtime and WebGPU.

## Run a world

Use the Lean toolchain in `spec/lean-toolchain` and the workspace lockfile.
The offline commands assume Cargo has already cached the dependencies.

```sh
(cd spec && lake build)
cargo build --locked --offline -p wrela-cli

target/debug/wrela check cartridges/examples/Transfer.Wrela
target/debug/wrela prove cartridges/examples/Transfer.Wrela --v2 --require-all
target/debug/wrela run cartridges/examples/Transfer.Wrela --ticks 3 --verify wasm
target/debug/wrela inspect cartridges/bench_v2/rev_ad_fit.Wrela --stage ad --ticks 1000 --verify hardware
target/debug/wrela watch cartridges/bench_v2/rev_ad_fit.Wrela --ticks 2 --verify ad
target/debug/wrela run cartridges/showcase/EmbodiedWorld.Wrela --ticks 2 --verify tiled
target/debug/wrela run cartridges/bench_v2/rev_ad_fit.Wrela --ticks 4 --verify tiled
```

[Transfer](cartridges/examples/Transfer.Wrela) moves two quantities in opposite directions and increments a counter.
The heat sum stays at 100. Its sum of squares goes from 2,000 to 2,002 on the first tick.
That second observation distinguishes transport from doing nothing.

## Pick the evidence you need

For Frontier contributions, see the [engineering directive](docs/WRELA_FRONTIER_ENGINEERING_DIRECTIVE.md) and [architecture checks, witness experiments and independent review](docs/WRELA_ARCHITECTURE.md).

| Command | What a successful result establishes |
| --- | --- |
| `check` | A world elaborated. A standalone module is parsed and checked on instantiation. |
| `inspect --stage isolation` | Lists the actual sensor, private and intent fields. Read each proof flag separately. |
| `inspect --stage sight` | Checks two fixed-view scanout schedules and the sensor aperture in Lean. Use `--owner I --ticks N` to require equal private histories from initialization through N matching deliveries. |
| `inspect --stage par` | The direct schedule, any raw ParIR delegations and the first direct blocker if any. |
| [`inspect --stage readout`](docs/V2_VERIFICATION.md#compiled-readouts) | Compile public, same-clock integer laws and probes into a separate, read-only Wasm observer. The audit covers the codec. Execution and arithmetic behavior are tested separately. |
| `inspect --stage ssa` | Candidate loops and bindings in the extraction pass. Check `usedForEmission` before attributing emitted work to that pass. |
| `inspect --stage wasm`, `wgsl` or `sram` | Artifact metadata. Use `wasm-scalar` for the word-region scalar baseline. Pass `--out FILE` to require actual bytes. A successful metadata query can describe a blocked target. |
| `inspect --stage ad --ticks N` | Offline i32 shear reconstruction and comparison of rational forward and reverse sensitivities of a sum probe. Rounding and wrap use straight-through derivatives. |
| `inspect --stage ad --ticks N --verify hardware` | For integral shears and passive clamp bounds, compare scalar Wasmtime, optimized Wasmtime and GPU through every reverse step. Check every reconstructed sample and signed coefficient against the rational reference. The forward hardware comparison is separate. `--trace-out FILE` streams the terminal state and all N reverse frames for debugging. |
| `watch --verify ad` | Keep the compiler and device warm across two-tick reversible edits. Start with fresh state on every change. |
| `prove --v2 --require-all` | At least one law exists and every law has a checked proof. Without the flag, the command prints a report including unproved laws. |
| `prove --require-integer LAW` | Requires a nonnegative, unwrapped inventory proof for that named law. |
| `prove --require-settlement --require-payment` | Checks the accepted body schema, action guard and exact payment for every owner at all successor ticks. |
| `run --verify par` | Typed execution and the original gate interpreter agreed on every committed frame. `referenceKernels` identifies shared sequential evaluation. |
| `run --verify wasm` | Compares typed execution with decoded Wasm and the compiled ParIR schedule at every commit. Require `scheduledParSteps` and empty `referenceKernels`. The original gates remain visible in `rawReferenceKernels`. Eligible column plans also run inverse replay. Check `rewindChecked`. |
| `run --verify hardware` | Adds Wasmtime and the GPU adapter named in the report. |
| `run --verify tiled` | Adds an instrumented two-step GPU dispatch for eligible dense, resident and halo tiles. Requires even, positive ticks. The comparison includes state and both channel segments at both boundaries. |

`run` samples a scheduled law on the committed successor if its clock fired on entry.
Tick zero is the first entering tick. `lawMonitor` gives the sample count and the first
failed step in this request, starting at one. Rust continuations also expose
`lawHistory` for cumulative samples and the first failure since loading.
`lawViolation` stays true after a failed step, even across zero-step reads. `laws` is a separate endpoint query.
An observed violation exits with code 1 even if later steps recover. The diagnostic
run completes the requested interval. It does not implement a transactional stop.
A zero-tick run can inspect a snapshot. Verification requires a transition.

## Watch behavior while editing

```sh
target/debug/wrela watch cartridges/examples/Transfer.Wrela
target/debug/wrela watch cartridges/examples/Transfer.Wrela --verify hardware
```

Each save or linked module change starts a fresh world. Watch prints one JSON
line per observed revision and keeps the Lean worker and GPU device alive.
It defaults to two ParIR ticks. A failed law reports its first failing step.
A superseded revision has no verdict. Stop with Ctrl-C.

### Compare two worlds

Run `python3 -B scripts/v2_history.py --small` for a moving-body fixture that accepts the shielded agent and rejects an exposed one and a changed learning rule. With your own two linked worlds, use the following pattern.

```sh
target/debug/wrela inspect Near.Wrela --stage sight --against Far.Wrela \
  --shape terrain --camera 257,0,1025 --gaze 0,0,2 --witness 128,0,56 \
  --owner 1 --ticks 2
```

The camera translates the default eye at (0,0,−1024). Gaze takes signed yaw and pitch followed by spacing 2 for wide or 1 for narrow. The witness must be a point where the two distance fields differ. The camera has no effect on the simulated body. `opticsProved` concerns that camera. `history.matched` counts actual equal deliveries before the first different packet. Ticks start at one and owner indices start at zero. A controller rejection can indicate a changed helper or initial value. For continuous checking replace `inspect Near.Wrela --stage sight` with `watch Near.Wrela --verify sight --events`. The watcher follows imports of both worlds and replaces the worker after interrupting an obsolete long comparison.

## Change the compiler

[Use the history proofs](docs/WRELA_HISTORY.md) to connect an execution route to an observer, join checked intervals, or verify a cache entry. The guide includes the exact hypotheses and counterexamples. [Check for blind observations](docs/WRELA_DISCRIMINATION.md) with a focused mutation experiment or the hardware gate.

* [WrelaCore](spec/WrelaCore/Cert.lean) separates the proposition fixed by a goal from evidence supplied by a checker.
* [WrelaLang](spec/WrelaLang/DeclEval.lean) owns the reference transition and law evaluation.
* [WrelaIR](spec/WrelaIR/WordRegion.lean) resolves earlier writes, block-entry reads and immutable lane inputs. [WordGraph](spec/WrelaIR/WordGraph.lean) checks register scope. [WordEval](spec/WrelaIR/WordEval.lean) executes the schedule independently of the source evaluator. [ParSchedules](spec/WrelaIR/ParSchedules.lean) proves dispatch fusion preserves the parallel evaluator.
* [WrelaBackends](spec/WrelaBackends/WordRegion.lean) emits Wasm and WGSL from the same word operations. Unknown source operations fail before emission.
* [WrelaVerify](spec/WrelaVerify/ExecutionPlan.lean) selects the executable route and states its proof boundary. [The worker](spec/WrelaSpec/OracleWorker.lean) reuses the last checked closed source across requests. [The CLI](crates/wrela-cli/src/inspect.rs) runs the actual adapters.

Keep the structured compiler and all its consumers on the same build. Finish Lake linking before starting Rust tests.
The hardware tests require an available WebGPU adapter and the browser bootstrap test uses Node.

```sh
scripts/check-v2.sh          # Lean, axiom audit, CLI smoke tests and focused regressions
scripts/check-v2.sh all      # full serial workspace suite and generated word programs
scripts/check-v2.sh matrix   # strict twelve-input readiness test
python3 -B scripts/v2_browser.py   # local Chrome, set CHROME to override the macOS path
cargo run --offline --locked -p wrela-cli --example v2_throughput
```

The matrix exits nonzero while any required workload lacks six paths, an
emitted SIMD loop, or a ParIR path free of sequential reference kernels. Its JSON records
binary hashes, target decisions, artifact hashes and wall times. See [coverage and limits](docs/V2_VERIFICATION.md).
