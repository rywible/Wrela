# Code Audit Report: wrela-next-next

| Item | Value |
|---|---|
| Date | 11 December 2026 |
| Revision | `9cc868a` plus 16 uncommitted modifications in the working tree |
| Scope | All Rust crates, the `.Wrela` standard library, the worlds, the documentation, the examples and the configuration |
| Method | Five parallel read-only auditors and independent spot checks |
| Report style | Simplified Technical English (ASD-STE100) |

---

## 1. Purpose

This report gives the results of a full audit of this repository.
The audit looked for four classes of problem:

- **Vacuity**: code or text that looks complete but does nothing.
- **Grandiosity**: a claim that is larger than the evidence.
- **Bugs**: behavior that is incorrect or unsafe.
- **Architectural smells**: design weaknesses that make maintenance difficult.

## 2. Scope

The audit covered these areas:

1. `crates/wrelac`: the bootstrap compiler, optimizer and auditor.
2. `crates/wrela-train`: the training, quantization and benchmark code.
3. `crates/wrela-runtime` and `crates/wrela-cli`: the hypervisor, the 3D host and the command line.
4. `std/` and `worlds/`: the self-hosted compiler, the spec oracle, the libraries and the world code.
5. Documentation and claims: `README.md`, `DESIGN.md`, `RESULTS.md`, `AGENTS.md`, `docs/`, `examples/`, `colab/` and `viewer/`.

## 3. Method and limits

Five auditors read the code in parallel.
Each auditor had one area and the same four categories.
Each finding gives a file and a line so that the reader can check it.
I verified the most serious findings again with independent commands.
The verified items are marked **(verified)**.

This audit is static.
The auditors did not run the test suite and did not change any file.
A finding about a runtime effect is therefore a prediction from the code, not a measured result.

The working tree has uncommitted changes.
All line numbers refer to the tree at the time of the audit.

## 4. Terms

- **Oracle**: ground-truth state that an agent must not see.
- **Oracle leak**: a path that gives ground-truth state to an agent.
- **ABI**: the memory layout that the host and a compiled module agree on.
- **DST**: differential, stochastic testing.
- **STE**: Simplified Technical English.

---

## 5. Summary

### 5.1 Most important findings

| ID | Severity | Finding | Location |
|---|---|---|---|
| D-1 | High | `RESULTS.md` gives a seed list that the suite does not use. | `RESULTS.md:18` |
| D-2 | High | The "generic 5-opcode hypervisor" is a 1,483-line Rust orchestrator. | `dst_bridge.rs` |
| C-1 | High | The IR verifier does not check operand types. | `ir.rs:1003-1013` |
| C-2 | High | The interpreter silently returns zero for `I64x2GeS`. | `ir.rs:2430-2594` |
| R-1 | High | The "type-level oracle barrier" is not a type constraint. | `env3d.rs:1361-1363` |
| R-2 | High | A Stage-0 ABI drives the Stage-2 module. Only total memory size is compared. | `dst_bridge.rs:722-786` |
| S-2 | High | The "small locked oracle" is a partial subset of the language. | `main.Wrela:25-44` |
| S-3 | High | `s2_dev_seed.wasm` is missing from the hash lock. | `std/wrela_spec/SPEC.sha256` |
| S-4 | High | The spec oracle and the compiler checker disagree on type rules. | `sema.Wrela`, `main.Wrela` |
| T-1 | Medium | "Adaptive compute" is an eval-time threshold with no training signal. | `models.rs:320-366` |
| T-2 | Medium | Benchmark columns reuse one regime's measurements in every row. | `benchmarks.rs:855-899` |
| D-6 | Medium | "Strictly beat FP32 at EVERY scale tier" is false against the same table. | `RESULTS.md:802` |

### 5.2 Cross-cutting themes

Five themes occur in many areas.

1. **The claims are larger than the code.**
   Normative documents give sizes and behavior that the code does not have.
   Examples: the hypervisor size (D-2), the oracle size (D-3), and the seed list (D-1).

2. **Some verification gates can pass without work.**
   Examples: shared coverage IDs (S-1), host-written invariant coverage (R-6), and tautological tests (R-4, C-1).

3. **The same logic has many copies, and the copies diverge.**
   Examples: type inference (S-5), SIMD semantics (C-15), and the numeric core of the training code (T-13).
   Divergence is already visible in the hard-tanh derivative and in `I64x2GeS`.

4. **Documented controls do nothing.**
   Examples: `compute_rollout_budget` (R-3), `tick_budget_override` (R-4), `MirrorSpec.normal_axis` (R-5) and the `use` statement (S-7).

5. **Guest or untrusted input reaches panics.**
   Examples: unchecked slices in `dst_bridge.rs` (R-10) and the parser recursion limit (C-3).

### 5.3 What is good

The audit also found real strengths.
This list is part of the result.

- The opcode auditor enforces 0 imports, 0 globals, 0 floating-point ops and 0 divide/remainder ops.
- The two hashes in `SPEC.sha256` match the files that are present **(verified)**.
- The Q16 export has bit-exact parity tests against a Rust reference.
- The `--remediated` suite makes a real attempt at de-confounded, multi-seed, paired-statistics benchmarking.
- The repository has 92 test functions outside `src/` **(verified by count)**.
  `wrelac` has 31, `wrela-train` has 23, and `wrela-runtime` has 38.
- `RESULTS.md` reports some negative findings, for example that Ternary trails FP32 on some metrics.

---

## 6. Findings: compiler (`crates/wrelac`)

### 6.1 Critical findings

#### C-1. The verifier does not check operand types (verified)

**Severity:** High
**Location:** `crates/wrelac/src/ir.rs:1003-1013`

**Observation:**
For `Unary` and `Binary`, the verifier reads the result type from the value table.
It then passes that same type to `define_val` as the expected type.
The comparison therefore always succeeds.
Operand types are checked for existence only.
The module comment at `ir.rs:8` claims checks of "exact operand types".

**Effect:**
`Binary(d, I32x4Add, a, b)` with `a: I32` passes verification.
The emitter then writes `i32x4.add` with `i32` operands.
The result is a wasm module that fails validation.
The auditor checks opcodes only, so nothing downstream catches this.

**Direction:**
Put the operand and result types of each opcode in one signature table.
Check the table in `verify_block`.
Reject `Call { dst: None }` for a callee that returns a value.
Reject `Return(None)` in a function that returns a value.

#### C-2. The interpreter silently returns zero for unhandled SIMD ops (verified)

**Severity:** High
**Location:** `crates/wrelac/src/ir.rs:2430-2594`, fallback at `:2590`

**Observation:**
The final match arm in `eval_binary` leaves the output buffer zeroed.
`I64x2GeS` has no arm.
A grep finds the opcode in the enum (`ir.rs:181`), in lowering (`lower_ir.rs:846`) and in the emitter (`emit_wasm.rs:809`), but not in the interpreter **(verified)**.

**Effect:**
The compiled wasm is correct and the reference interpreter is wrong.
The interpreter is the documented three-way oracle.
Every comptime evaluation and test that uses it can disagree with wasm.

**Direction:**
Add the missing arm.
Make the fallback return an error or use `unreachable!`.

#### C-3. The parser has no recursion limit

**Severity:** Medium
**Location:** `crates/wrelac/src/parser.rs:352-356`, `1174-1190`, `1348-1355`, `405-454`

**Observation:**
`parse_expr`, `parse_atom` and `parse_type` recurse without a depth counter.

**Effect:**
Deeply nested input can overflow the stack and abort the host.
The compiler is designed for embedding and accepts untrusted source (`lib.rs:417-427`).

**Direction:**
Add a depth field with a hard cap.
Return a clean error at the cap.

### 6.2 Important findings

**C-4 (Medium) `@bounds_fn` loop leaves the induction variable stale.** `diff.rs:681-706`.
Each unrolled iteration writes `slot_iv[iv]`, but the loop exit does not update it.
A read after the loop can see a value that the real function never has.
The result can be an unsound interval. Set the final value, or set `TOP`.

**C-5 (Medium) COI slicing can delete trapping memory operations.** `slice.rs:247-280`.
`Load` and `Store` are protected only by liveness.
`Trap` is protected when bounds checks are on, but memory ops are not.
A sliced function can run where the original function traps. Keep dead loads and stores in bounds-checked mode.

**C-6 (Medium) `SimdLane` operand presence is not verified.** `ir.rs:1056-1058`, `2605-2619`, `emit_wasm.rs:450-467`.
The verifier accepts `val: None` for a Replace op.
The interpreter then calls `unwrap()`.
The emitter can produce a stack-imbalanced function. Check that `val` is present exactly for Replace ops.

**C-7 (Medium) `Call` with no destination to a value-returning callee is accepted.** `emit_wasm.rs:567-575`, `ir.rs:1108-1110`.
The emitter writes the call and discards nothing.
A value stays on the wasm stack and corrupts the later stack state. Require `dst` to agree with the callee return type.

**C-8 (Medium) "Exact conservative upper bound" on erased bits is not an upper bound.** `reversible.rs:413-415`, `827`, `837`.
A non-constant `For` loop counts as one iteration.
A `While` loop is multiplied by a fixed 64.
`@max_erased_bits` can under-report. Return unbounded when the iteration count is unknown.

**C-9 (Medium) Comptime layout is a second layout implementation and disagrees with codegen.** `comptime.rs:88-170` against `layout.rs:213-261`.
Comptime models a struct-of-arrays as a packed record.
Codegen gives each field its own aligned buffer.
`@size_of` and `@offset_of` can therefore describe memory that the program does not use. Compute the metadata from `MemoryLayout`.

**C-10 (Medium) `O0` still removes functions.** `lib.rs:46-50`, `ir_opt.rs:2820-2828`.
The documentation says that `O0` skips the optimizer.
`dce_funcs` still runs.
The `-O0` against `-O2` comparison is therefore not a clean experiment. Document the remaining passes or remove them.

**C-11 (Medium) The auditor accepts unknown SIMD sub-opcodes.** `audit.rs:387-409`, `236-238`.
An unknown sub-opcode is printed as `simd_<n>` and the stream continues.
With immediates, the decoder can also lose position.
Use an explicit allowlist and fail on other values.

**C-12 (Medium) Loop unrolling can overflow near `i32::MAX`.** `ir_opt.rs:357-437`.
`iv += step*k` can wrap.
The unrolled loop then wraps at a different point than the original loop.
`-O0` and `-O2` can disagree. Add a guard on the end value.

**C-13 (Medium) Nanosecond performance numbers have no benchmark.** `micro.rs:9`, `775`, `859`, `895`.
The crate has no benchmark target.
Remove the numbers or add a measured benchmark.

**C-14 (Medium) The lowering pipeline is duplicated.** `lib.rs:184-221` and `350-373`.
The same sequence of passes occurs twice, and the copies already differ.
Call one shared function.

**C-15 (Medium) SIMD semantics are written three or four times.** `ir.rs::eval_binary`, `emit_wasm.rs::emit_binary`, `egraph.rs`, and the FWHT encoder at `emit_wasm.rs:475-537`.
The copies have already diverged (C-2).
Use one table with the wasm instruction, the reference closure and the rewrite rule.

**C-16 (Medium) `desugar.rs` is a 3,703-line god module (verified).**
It contains ownership tracking, borrow checking, layout, inline expansion, match lowering and more.
Split it by phase.

**C-17 (Medium) `ir.rs` contains five subsystems.**
It has the data structures, the verifier, the WCET estimate, the abstract domain and the interpreter.
The missing `I64x2GeS` arm is harder to see for this reason. Split the file.

**C-18 (Medium) The auditor is a hand-maintained opcode table.** `audit.rs:139-173`, `241-369`.
The table has no generated source and no test that cross-checks the wasm specification.
Each wasm-encoder upgrade adds a silent gap. Generate the table and add a round-trip test.

### 6.3 Minor findings

- **C-L1 (Low)** `@diff` on a missing function succeeds silently. `diff.rs:19-26`. Return an error.
- **C-L2 (Low)** The IR-only entry point skips comptime assert verification. `lib.rs:232-238`. Document this.
- **C-L3 (Low)** Module comments cite files that no longer exist. `emit_wasm.rs:3-4`, `ir_opt.rs:3`. Remove the comparisons.
- **C-L4 (Low)** "Formally verified" describes a published proof, not this code. `ir.rs:1309`. Say "standard `tnum` domain".
- **C-L5 (Low)** "Exact worst-case" is an op-count heuristic. `ir.rs:10`, `1186-1187`, `1272`. Rename it.
- **C-L6 (Low)** The auditor skips the memory and table sections. `audit.rs:788`. Check limits and reject shared memory.
- **C-L7 (Low)** `@bake_lut4` is wrong for out-of-range input. `comptime.rs:549-554`. Enforce `0 <= x < 16`.
- **C-L8 (Low)** A public function panics on failure. `ir_opt.rs:82-85`. Return `Result`.
- **C-L9 (Low)** Duplicate top-level function names shadow each other. `desugar.rs:3423-3429`. Return an error.

---

## 7. Findings: training (`crates/wrela-train`)

### 7.1 Important findings

**T-1 (Medium) Adaptive compute is never trained.** `models.rs:320-325`, `366`.
Inference can stop early.
`train_batch` always unrolls `max_ticks`.
`min_ticks` and `stop_delta_thresh` have no role in the backward pass.
The "adaptive ticks ON against OFF" ablation therefore compares a fixed-tick model with a post-hoc threshold.
Train the halting decision, or label the ablation as a threshold rule.

**T-2 (Medium) Per-regime metrics are one regime's measurements.** `benchmarks.rs:855-856`, `877-899`.
Compile time and fuel are measured for the calibrated simulator only.
The values are then copied into the uncalibrated and custom-calibrator rows.
Measure each regime, or print no value.

**T-3 (Medium) "Budget compliance" is measured against a hidden budget.** `benchmarks.rs:1034`.
The model runs without the budget.
The check compares its tick count with a budget that it never sees.
The percentage is a coincidence statistic. Feed the budget to the model, or rename the column.

**T-4 (Medium) `mean_signed_bias_m` is not signed.** `benchmarks.rs:1229`, `1272`, `main.rs:1080-1085`.
The code adds absolute errors.
The report calls it "WindEst".
Rename it, or add the signed error.

**T-5 (Medium) The copy-on-write overlay persists across test episodes.** `benchmarks.rs:726-727`, `823`, `849`.
Episode *i* depends on episodes *0..i-1*.
The result depends on the test order.
The same pattern occurs in `remediated_suite.rs:890-917`.
Reset the overlay for each episode, or state that the protocol is sequential.

**T-6 (Medium) "AMX Accelerated" is not true in the default build.** `unified_net.rs:1`, `moe_net.rs:4`, `Cargo.toml:12`, `accel_gemm.rs:100-129`.
The default feature set is empty.
Without `--features accelerate`, the code runs a pure-Rust GEMM.
Qualify the documentation.

**T-7 (Medium) The W(F4) codebook comment overstates the construction.** `quant.rs:559-561` against `610-652`.
The first 512 entries come from F4 tiles.
The second 512 come from a PRNG and clamping.
The comment says "exact L2 norm" and "positive".
Correct the comment, or use a documented construction.

**T-8 (Medium) `QuantizedMatrix.codes` has a different meaning per mode.** `quant.rs:806`, `export_wrela.rs::emit_ternary_row_sum`.
For E8 modes the codes are in the Hadamard domain.
The exporter reads them as spatial weights.
Export of an E8 model would be silently wrong. Document the field, or store spatial codes.

**T-9 (Medium) The default suite prints confounded baselines.** `benchmarks.rs:469-525`, `1283-1297`, `scaling_bench.rs:154-197`.
The FP32 baseline uses `tanh` and no VecSD.
The custom arms use `hard_tanh`, VecSD and fewer ticks.
The de-confounded suite exists but is not the default. Make it the default, or mark the old tables.

**T-10 (Medium) Serialized-size accounting is inconsistent.** `remediated_suite.rs:1170-1198` against `unified_net.rs:426-465`.
The remediated code multiplies all parameters, including FP32 embeddings and norms, by the quantized rate.
`size_stats` separates the FP32 parameters correctly.
The remediated number understates size. Reuse `size_stats`.

**T-11 (Medium) The VecSD gain gradient ignores the forward clamp.** `models.rs:310`, `420`, `489`, `moe_net.rs:1175`.
The forward pass clamps `g_sd`.
The backward pass adds the gradient unconditionally.
`unified_net.rs:933` does the check correctly.
Gate the gradient on the unclamped range.

**T-12 (Medium) The primary optimizers have no non-finite guard.** `models.rs:69-83`, `moe_net.rs:144-176`.
NaN and infinity propagate into the weights.
`unified_net.rs:1025-1028` has the guard.
Add the same guard and a NaN loss check.

**T-13 (Medium) The numeric core is duplicated across four model stacks.** `models.rs:42`, `conv_encoder.rs:112`, `moe_net.rs:109`, `unified_net.rs:104`.
Adam, RMSNorm, ternary packing and `hard_tanh` each exist in two to four copies.
The copies have already diverged. Make one shared module.

**T-14 (Medium) VecSD has two different definitions.** `unified_net.rs:589-591` clamps `sd` and `g`, `moe_net.rs:749` does not.
The same name gives different math. Use one definition.

### 7.2 Minor findings

- **T-L1 (Low)** `ForwardOutput.final_delta` is written and never read. `models.rs:347`.
- **T-L2 (Low)** E8S and E8P are supported but never benchmarked as model arms. `milestone12_bench.rs:80-86`.
- **T-L3 (Low)** The U3 brute-force baseline is near-tautological. `remediated_suite.rs:1460-1477`.
- **T-L4 (Low)** "Golden-ratio Weyl" names a low-discrepancy dither. `models.rs:99-117`.
- **T-L5 (Low)** Nominal bit rates ignore scales and packing. `quant.rs:29-30`, `958`.
- **T-L6 (Low)** `hard_tanh` has two derivatives, `0.0` and `0.05`. `models.rs:197-199`, `conv_encoder.rs:221-224`.
- **T-L7 (Low)** Export parity uses a different tick budget than the Stage 4 table. `benchmarks.rs:1032`, `1106-1107`.
- **T-L8 (Low)** The "oracle" shot labels use a fixed restitution that differs from the world. `benchmarks.rs:596`, `159`.
- **T-L9 (Low)** The Student-t table silently returns 1.960 above 30 degrees of freedom. `stats.rs:17-19`.
- **T-L10 (Low)** `main.rs` is a 1,128-line dispatch over about 30 benchmarks.

---

## 8. Findings: runtime and CLI

### 8.1 Critical findings

#### R-1. The "type-level oracle barrier" is not a type constraint

**Severity:** High
**Location:** `env3d.rs:1361-1363`, `1843`, `2067`, `1719`, `1727`, `1777`; `wrelaverse.rs:2493`, `2694`, `2713`

**Observation:**
The documentation says that ground-truth fields are private and reachable only through `eval_only()`.
The same type has public methods that return ground truth:
`host_world_state_for_rendering`, `host_eval_metrics`, `host_read_diffusion_grids`, `host_read_m11_bodies`, `read_whiteboard`, `read_entities_for_eval` and `eval_metrics`.
The barrier is a naming convention.

**Effect:**
Nothing in the type system stops a policy from receiving ground truth.
The central anti-cheat rule of `AGENTS.md` depends on discipline, not on types.

**Direction:**
Move the eval readers behind a sealed token type that a policy cannot construct.
Or state clearly that the barrier is a convention.

#### R-2. A Stage-0 ABI drives the Stage-2 module

**Severity:** High
**Location:** `dst_bridge.rs:722-734`, `737-769`, `776-786`, `1298`

**Observation:**
The ABI is taken from the Stage-0 layout.
The module is compiled by Stage 2 and runs with that ABI.
The only cross-check compares total memory size.
The same pattern applies to `s2_src_in_base`, `s2_meta_base` and `s2_wasm_out_base` from `s1.layout` (`668-675`, `745-751`).

**Effect:**
Equal total size does not imply equal buffer offsets.
If Stage 2 changes the layout, the DST drives the wrong addresses.
A test can then pass or fail for the wrong reason.
This weakens the central fixed-point claim.

**Direction:**
Compare every buffer by name, base and size between the stages.
Or obtain the ABI from the Stage-2 module.

### 8.2 Important findings

**R-3 (Medium) `compute_rollout_budget` is never used (verified).** `env3d.rs:175-176`, `207`.
It has a default of 72.
The inner computer uses a hardcoded `5_000_000` (`1890`).
An ablation over this field is a no-op. Wire it up, or delete it.

**R-4 (Medium) `tick_budget_override` is never applied, and its test is tautological.** `env3d.rs:554-555`, `1489`, `1600`; `env3d_tests.rs:1516-1518`.
The reset paths write zero.
The test asserts values that are zero by construction.
Implement the feature, or remove the claim.

**R-5 (Medium) `MirrorSpec.normal_axis` has no effect (verified).** `wrelaverse.rs:252-253`, `2133-2166`.
The optics always use a Z-plane.
A "side wall mirror" renders as a back-wall mirror or nothing. Implement the X-plane case, or delete the field.

**R-6 (Medium) INV-11 and INV-12 coverage is written by the host.** `dst_bridge.rs:1456-1457`, `dst_gate.rs:57-62`.
The test asserts that the engine ran the invariants.
The host sets the counters just before the check.
The test cannot detect an engine that skipped them. Assert only engine-reported coverage.

**R-7 (Medium) "Solvability" is a shallow structural check.** `wrelaverse.rs:2455-2472`, `wrelaverse_tests.rs:260`.
The check looks at the goal height and one actuator.
A blocked or unsatisfiable world can pass. Rename it, or add a reachability search.

**R-8 (Medium) The merged gate is skipped below 64 seeds.** `dst_bridge.rs:1377`, `main.rs:74-81`.
`wrelac dst --mode ci --seeds 10` prints `[DST PASS]` without the INV-10 to INV-12 gate.
Require the gate, or report its state.

**R-9 (Medium) The hypervisor loop has no global limit and no fuel cap.** `dst_bridge.rs:253-266`, `333-349`, `1313-1314`.
Slot 0 gets 200 million fuel on each iteration.
The guest supplies the fuel budget.
Workers are joined without a timeout.
A bad program can hang CI. Cap the commands and the fuel, and add a timeout.

**R-10 (Medium) Guest-controlled lengths reach unchecked slices.** `dst_bridge.rs:454-459`, `704-708`, `764-768`, `959-963`, `1000`, `1038-1041`, `1107-1112`.
The code slices with `st + len` and no bounds check.
Other memory accesses in the same file use `checked_add`.
A malformed DST output panics the host. Use checked slicing and real buffer capacities.

**R-11 (Medium) The photocell ignores solid walls.** `wrelaverse.rs:1597-1621`.
Only curtains block light.
Room partitions and solid materials do not.
The sensor circuit can trigger through a wall. Include partitions and opaque entities.

**R-12 (Medium) The snapshot omits most host state.** `env3d.rs:1961-1971`.
It does not save `drone_mode`, `sensory_cfg`, `curtain_mode`, `episode`, `perturb` or the fuel data.
Bit-identical replay is therefore only partial.
The test compares `state_hash` only. Save the full state, or limit the claim.

**R-13 (Medium) The genome decoder is described as bijective and guaranteed solvable.** `wrelaverse.rs:372-373`, `380-401`.
Tokens are folded with `% 4`, `% 5`, `% 8` and `% 16`, so the mapping is not injective.
"Solvable" is the shallow check of R-7. Say "deterministic" and "structurally well-formed".

**R-14 (Medium) The runtime's public API exposes compiler internals.** `lib.rs:12-14`, `397-404`.
`VerifyConfig` exposes `Profile` and `OptFlags`.
A compiler-internal change breaks the runtime API. Define runtime types and translate at the boundary.

**R-15 (Medium) DST policy and memory offsets are hardcoded in Rust.** `dst_bridge.rs:1093-1096` and the constants 4096 and 65536.
The harness knows where `case_args` and `case_mem` are.
The target architecture puts this policy in `.Wrela`. Expose named ABI entries and move the policy.

**R-16 (Medium) There are three god modules (verified for their sizes).**
`wrelaverse.rs` (2,728 lines), `env3d.rs` (2,460) and `dst_bridge.rs` (1,483).
Each mixes many responsibilities. Split them by seam.

**R-17 (Medium) Reset and snapshot logic is duplicated.** `env3d.rs:1446-1551` and `1556-1670` repeat about 120 lines.
Snapshots exist in three formats: `lib.rs:199-216`, `env3d.rs:1947-2044` and `wrelaverse.rs:2538-2587`.
Use one helper and one snapshot type.

**R-18 (Medium) The ABI is reached through 30 `unwrap()` calls.** `dst_bridge.rs:668-675`, `722-733`, `853-882`.
A renamed buffer panics the host. Use one typed ABI with `Result` lookups.

### 8.3 Minor findings

- **R-L1 (Low)** `seed-ratchet` is advertised and unimplemented. `main.rs:14`, `272-275`.
- **R-L2 (Low)** A no-op assignment block survives in generated code. `wrelaverse.rs:1669-1674`.
- **R-L3 (Low)** The differential verifier skips functions it cannot feed or compare. `lib.rs:626-628`, `439-440`.
- **R-L4 (Low)** The fuel gate disables itself when the input is zero. `dst_bridge.rs:1398`.
- **R-L5 (Low)** The drone proprioception comment lists data that the struct does not have. `env3d.rs:592-603`.
- **R-L6 (Low)** The integer sine error bound is asserted, not measured. `wrelaverse.rs:1494`.
- **R-L7 (Low)** The scrambled telemetry is not distribution-matched. `env3d.rs:39-40`, `2293-2295`.
- **R-L8 (Low)** "Deterministic SIMD128" is stronger than the configuration. `lib.rs:20`, `27-30`.
- **R-L9 (Low)** `set_fuel` failure is discarded. `dst_bridge.rs:349`.
- **R-L10 (Low)** `CMD_LOAD` hides the audit failure reason. `dst_bridge.rs:289-292`.
- **R-L11 (Low)** Opacity is continuous in the data and binary in the raycaster. `wrelaverse.rs:2212`, `1834`.
- **R-L12 (Low)** A host helper asserts instead of returning an error. `env3d.rs:1790`.
- **R-L13 (Low)** The key encoder cannot express the law that the parser accepts. `env3d.rs:685-700`, `749-768`.
- **R-L14 (Low)** Fixed-size copies rely on the layout. `env3d.rs:2099`, `2105`, `2139`; `wrelaverse.rs:2657`.
- **R-L15 (Low)** A byte count is truncated to `u32`. `lib.rs:370`.
- **R-L16 (Low)** Init-function traps are ignored in differential verification. `lib.rs:614-615`.
- **R-L17 (Low)** Ray depth is a parametric `t`, not a distance. `wrelaverse.rs:2259`, `2279-2281`.
- **R-L18 (Low)** `--audit` prints a pass message without a check. `main.rs:441-451`.

---

## 9. Findings: `.Wrela` standard library and worlds

### 9.1 Critical findings

#### S-1. The coverage ledger can pass without executing some branches

**Severity:** High
**Location:** `std/wrela_spec/main.Wrela:18`, `641`, `656`, `1843`, `1856`, `2160`, `1944-2023`, `2042-2231`; `std/wrela_dst/invariants.Wrela:147-164`

**Observation:**
Several branches share one coverage ID.
For example, `NK_SELECT` and `NK_IF_EXPR` both call `cov(4)`.
Seven statement kinds have no probe at all, including `NK_BLOCK`, `NK_LET`, `NK_RETURN` and `NK_BREAK`.
The gate requires each ID to be non-zero only.

**Effect:**
The comment at `main.Wrela:1751` claims proof of real execution.
Hitting one SIMD select satisfies the select probe while `if` expressions can be untested.

**Direction:**
Use one ID for each (node kind, context) pair.
Add the missing statement probes.

#### S-2. The locked oracle is a partial subset of the language

**Severity:** High
**Location:** `std/wrela_spec/main.Wrela:1`, `25-31`, `34-44`, `277`, `288`, `1446`

**Observation:**
The file is 2,298 lines **(verified)**.
It limits the program to 32 structs, 32 functions, 32 locals and 8,192 nodes.
Structs have one to four fields and enums have two to four variants.
The type list has no `v128`.

**Effect:**
SIMD programs are unrepresentable.
Differential verification against the spec covers small scalar programs only.
The size claim in `AGENTS.md` (600 to 800 lines) does not hold (see D-3).

**Direction:**
Document the exact subset in the header.
Add `v128`.
Split the checker and the evaluator.

#### S-3. `s2_dev_seed.wasm` is missing from the hash lock (verified)

**Severity:** High
**Location:** `std/wrela_spec/SPEC.sha256`

**Observation:**
`SPEC.sha256` has two entries: `main.Wrela` and `spec_oracle.wasm`.
Both hashes match the files that are present.
`s2_dev_seed.wasm` is absent from the directory.
`AGENTS.md` requires it in the lock.

**Effect:**
The post-cutover bootstrap seed has no hash protection.
A change to the seed would not be detected.

**Direction:**
Restore the seed.
Add its digest to `SPEC.sha256`.
Make CI fail if any of the three entries is missing or mismatched.

#### S-4. The spec oracle and the compiler checker disagree on type rules

**Severity:** High
**Location:** `std/wrelac/sema.Wrela:55-68`, `77`, `2083-2089`; `std/wrela_spec/main.Wrela:405-422`, `424-433`, `561`, `1023-1024`

**Observation:**
There are three disagreements:
1. A reference local: `sema` rejects it only for a non-Copy target. The spec rejects every reference and slice local.
2. Integer literals: `sema` widens a literal. The spec has no literal case and rejects mixed `i32` and `i64`.
3. Branch joins: `sema` joins `i64` and tagged types. The spec joins modifiers only.

**Effect:**
`if c { fix16_val } else { 0 }` is accepted by `sema` and rejected by the spec.
Differential verification runs against a non-equivalent oracle.

**Direction:**
Generate both checkers from one rule table.
Add these cases to the differential corpus.

#### S-5. Type inference is implemented four or more times, and the copies disagree

**Severity:** High
**Location:** `std/wrelac/sema.Wrela`, `codegen.Wrela:553-806`, `opt_lattice.Wrela`, `opt_egraph.Wrela`; `std/wrela_spec/main.Wrela:512-969`

**Observation:**
Each copy has its own rules.

**Effect:**
S-4 is the direct cost.
A fix in one copy does not propagate.

**Direction:**
Write one shared inference routine.
Make the spec use the same rules.

#### S-6. God files and god functions

**Severity:** Medium
**Location:** `std/wrelac/codegen.Wrela` (3,505 lines), `opt_lattice.Wrela` (3,700), `sema.Wrela` (2,448), `synth.Wrela` (2,415); `worlds/world3d.Wrela:1231-1781`, `1922-2548`

**Observation:**
`step_physics` is about 550 lines.
`trace_ray_single` is about 626 lines.

**Effect:**
Review and change are slow and error-prone.

**Direction:**
Split by phase.
Extract the physics sub-steps.

### 9.2 Important findings

**S-7 (Medium) `use` is parsed and discarded.** `parser.Wrela:758-761` **(verified)**; `worlds/world3d.Wrela:9` uses `../std/math.Wrela`.
A wrong path compiles silently.
Implement module loading, or validate the path in the driver.

**S-8 (Medium) Field and variant bitmask checks stop at 64.** `sema.Wrela:1627`, `1640`, `1978`, `2049`; limits at `arenas.Wrela:41`, `43`.
A struct with 65 fields can omit or duplicate a field.
An enum with 65 variants can have a non-exhaustive match.
Use multiword bitsets, or reject more than 64.

**S-9 (Medium) Synthesized functions bypass the semantic checker.** `sema.Wrela:2409-2410`.
A synthesis bug can reach codegen. Check synthesized bodies like parsed bodies.

**S-10 (Medium) The spectral coefficients are presented as a standard derivation.** `spectral8.Wrela:13-15`, `102`.
The matrix is hand-tuned and has no cited source.
Cite the matrix, or call the weights approximate.

**S-11 (Medium) The parser claims "100% of .Wrela Syntax".** `parser.Wrela:1`.
`use` is discarded (S-7).
There is no slice or range expression.
Match arms require `Enum::Variant`.
State the supported grammar.

**S-12 (Medium) The spec layout cannot reproduce `@align` buffers.** `main.Wrela:351`; `layout.Wrela:836-840`.
The spec uses 16-byte alignment for every buffer.
The compiler computes alignment from the type and `@align`.
In-tree users request 64-byte alignment (`math.Wrela:4`, `spectral8.Wrela:19`, `lifting53.Wrela:11`, `14`).
The spec reads and writes the wrong addresses. Serialize alignment in the AST ABI.

**S-13 (Medium) A non-exhaustive match executes the last arm.** `codegen.Wrela:1417`, `1470-1477`; `sema.Wrela:2049`.
The last arm has no tag test.
With S-8, a missing variant runs the last arm. Emit `unreachable` unless exhaustiveness is proven.

**S-14 (Medium) The auditor is an allowlist, not a validator.** `emit_ops.Wrela:625-628`, `495-499`, `690-691`.
Local indices and branch depths are read and not checked.
The import, global, FP and DIV checks are real.
Add a typed abstract stack pass, or document the limit.

**S-15 (Medium) The spec struct-literal checker ignores field names.** `main.Wrela:838-851`.
`S { a: 1, a: 2 }` can pass.
Read the field symbol and resolve it.

**S-16 (Medium) `layout.Wrela` is a grab-bag.** `layout.Wrela:58-179`, `626-680`, `713-902`, `1020-1600`.
It contains layout, magic division, Morton checks, aliasing and reversible synthesis.
Split it.

**S-17 (Medium) The string interner is duplicated.** `arenas.Wrela:502-561` and `563-623`.
The branch-merge code is also duplicated in the spec (`main.Wrela:663-698` and `1136-1199`).
Factor the shared parts.

**S-18 (Medium) Magic numbers are widespread.** `codegen.Wrela:1756`, `1785`; `opt_geom.Wrela:17-19`; `world3d.Wrela:1318`.
Use named constants.

**S-19 (Medium) Bitfield packing has no capacity assertion.** `parser.Wrela:366`, `626`; `arenas.Wrela:36`, `367`.
A larger `NODE_CAP` would silently corrupt the packed body.
Add a compile-time assertion.

### 9.3 Minor findings

- **S-L1 (Low)** `init_math_tables` writes overflowing entries. `math.Wrela:134-143`.
- **S-L2 (Low)** `world_state[27]` is written and never read. `world3d.Wrela:279`, `1247`.
- **S-L3 (Low)** Fixed-point comments disagree with the scale and the byte order. `math.Wrela:7-9`, `56`, `77`.
- **S-L4 (Low)** `microc` advertises "Audited WASM" but has no auditor. `microc.Wrela:2`, `6`.
- **S-L5 (Low)** "100% PHYSICAL / ZERO SHORTCUTS" is stronger than the collision code. `world3d.Wrela:1366`, `1394`, `1310-1325`.
- **S-L6 (Low)** 32-bit literals in (2^31, 2^32) wrap silently. `sema.Wrela:1408`.
- **S-L7 (Low)** String escapes are not decoded. `lexer.Wrela:152-172`.
- **S-L8 (Low)** The e-graph purity check ignores reads through reference locals. `opt_egraph.Wrela:1141`.
- **S-L9 (Low)** `zero_mean_jitter` is not zero-mean. `world3d.Wrela:236-243`.
- **S-L10 (Low)** The keyword token table is only partly populated. `arenas.Wrela:849-973`.
- **S-L11 (Low)** Compiler state is a 64-slot untyped array. `arenas.Wrela:57-97`.
- **S-L12 (Low)** Comments cite line numbers and ticket IDs that will drift. `opt_geom.Wrela:2431`, `main.Wrela:407`, `1552`.

---

## 10. Findings: documentation and claims

### 10.1 Critical findings

#### D-1. `RESULTS.md` gives the wrong seed list (verified)

**Severity:** High
**Location:** `RESULTS.md:18`; `crates/wrela-train/src/remediated_suite.rs:129`

**Observation:**
`RESULTS.md` says the seeds are `[101, 138, 175, 212, 249]`.
The code uses `const SEEDS_5: [u64; 5] = [101, 202, 303, 404, 505];`.
`SEEDS_5` drives R3-1 (`:500`), R3-2 (`:769`) and R3-3 (`:1138`).

**Effect:**
The validated numbers are not reproducible from the documented protocol.

**Direction:**
Print the seeds from the suite and state them from the output.

#### D-2. The hypervisor claim does not match the file (verified)

**Severity:** High
**Location:** `AGENTS.md:66-68`; `docs/DST_TEST_TOOLCHAIN_PLAN.md:33`, `167`; `dst_bridge.rs`

**Observation:**
`AGENTS.md` says 60 to 80 lines and "zero DST/compiler logic".
The plan says 60 to 80 lines in one place and 120 to 180 in another.
The file is 1,483 lines **(verified)**.
It contains artifact preparation, a 5-way differential harness, a coverage gate and a threaded runner.

**Effect:**
The central architectural claim of the cutover plan is not true.

**Direction:**
Move the policy into `std/wrela_dst/`, or describe the real split.

### 10.2 Important findings

**D-3 (Medium) The oracle size claim does not match the file (verified).** `AGENTS.md:60-62`; `docs/DST_TEST_TOOLCHAIN_PLAN.md:27`, `99`; `std/wrela_spec/main.Wrela`.
The documents say 600 to 800 lines, or 800 to 1,200.
The file is 2,298 lines.
Update the budget and the rationale.

**D-4 (Medium) The seed-ratchet and CI guard are promised but do not exist.** `AGENTS.md:77-79`; `main.rs:273`.
The command prints `UNIMPLEMENTED`.
There is no CI configuration and no seed file.
Mark the guard as planned, or implement it.

**D-5 (Medium) `DESIGN.md` stops at Milestone 4.** `DESIGN.md:55-71`; `RESULTS.md:301-880`.
The repository is at Milestone 12 and Phase 3.
Extend the document, or mark it as historical.

**D-6 (Medium) "Strictly beat FP32 at EVERY scale tier" is false (verified).** `RESULTS.md:802`, table at `794-799`.
At Large, `W(F4)` has Greedy Hit 58.3% against FP32 62.5%.
At Large, Ternary has SV16 Exact 29.2% against FP32 33.3%.
Scope the claim and state the losses.

**D-7 (Medium) "Across every single metric" is false (verified).** `RESULTS.md:803`.
The same table shows a lower Greedy Hit for Large `W(F4)`.
Say "on 5 of 6 metrics".

**D-8 (Medium) "Monotonically upward" describes a non-monotonic sequence.** `RESULTS.md:737`.
The `W(F4)` sequence goes 52.1%, 50.7%, 54.6%.
The sentence contradicts its own parenthetical.

**D-9 (Medium) "Gallup mirror self-recognition" is biology branding.** `RESULTS.md:502`, `523-535`.
The task is regression of a stylus bend and a ball position from mirror pixels.
Call it mirror-based pose estimation.

**D-10 (Medium) `README.md` points at `src/opt.rs`, which does not exist (verified).** `README.md:57`.
The optimizer is `crates/wrelac/src/ir_opt.rs`.

**D-11 (Medium) The "zero Python, zero C" rule is contradicted by checked-in artifacts.** `AGENTS.md:33`; `colab/train_100m_moe.py`; `accel_gemm.rs:22-24`; `llvm_bench.rs:56`.
State the scope of the rule.

**D-12 (Medium) `AGENTS.md` says M1 to M6 are pending while their artifacts exist.** `AGENTS.md:52`.
Update the status line.

**D-13 (Medium) The cutover numbers are duplicated across documents and disagree.**
Use one normative document and link to it.

**D-14 (Medium) `RESULTS.md` mixes validated and invalidated numbers.** `RESULTS.md:11`, `94-96`, `98-880`.
The invalidated part is about 790 lines in the same style as the validated part.
Split the file, or add a banner to each section.

**D-15 (Medium) Three architectures report identical aggregates.** `RESULTS.md:623-625`.
The harness does train three models (`milestone11_bench.rs:727-759`).
Exact equality across five seeds is surprising.
Report per-seed values and explain the saturation.

**D-16 (Medium) The core documents disagree about the product.** `README.md:1-5`; `AGENTS.md:3-4`; `DESIGN.md:5-7`.
One describes a compiler, one a simulation platform, and one an ML training platform.
Make `README.md` the front door for all three layers.

**D-17 (Medium) `README.md` and `DESIGN.md` give the wrong path for the auditor (verified).** `README.md:9`; `DESIGN.md:25`.
The file is `crates/wrelac/src/audit.rs`.

### 10.3 Minor findings

- **D-L1 (Low)** The README does not mention `RESULTS.md`, `viewer/`, `colab/`, `worlds/` or `std/`. `README.md:19-25`.
- **D-L2 (Low)** `colab/` depends on data files that are not in the repository. `colab/train_100m_moe.py:453-455`.
- **D-L3 (Low)** The DST gate is documented as under 40 lines and is 200 lines. `docs/DST_TEST_TOOLCHAIN_PLAN.md:35`.
- **D-L4 (Low)** The "information-theoretic ceiling" is an empirical plateau. `RESULTS.md:784`.
- **D-L5 (Low)** "Brain" and "mind" branding recurs in results headings. `RESULTS.md:690`, `720`, `805`.
- **D-L6 (Low)** "Vanishes completely" holds for one metric only. `RESULTS.md:276`, `259-264`.
- **D-L7 (Low)** A code reference in a plan is stale. `docs/CIRCUIT_COMPILER_PLAN.md:127`.
- **D-L8 (Low)** `compile` is listed as a CLI subcommand and is not one. `README.md:23`; `DESIGN.md:12`; `main.rs:14`.

---

## 11. Repair priority

### Priority 1: claims and hash coverage

Correct the documents first.
These changes are cheap and they protect trust.

1. Regenerate the seed line in `RESULTS.md` from the code (D-1).
2. Restore `s2_dev_seed.wasm` and add it to `SPEC.sha256` (S-3).
3. Correct the hypervisor and oracle size claims (D-2, D-3).
4. Correct the universal claims in `RESULTS.md` (D-6, D-7, D-8).
5. Mark the seed-ratchet and CI guard as planned (D-4).

### Priority 2: correctness of the verification tools

6. Add the verifier type table (C-1).
7. Fix the interpreter fallback and add `I64x2GeS` (C-2).
8. Compare the full ABI between Stage 0 and Stage 2 (R-2).
9. Use one type-rule table for `sema` and the spec (S-4, S-5).
10. Give each coverage probe a unique ID (S-1).

### Priority 3: trust boundary and robustness

11. Seal the eval readers (R-1).
12. Add bounds checks for guest lengths (R-10).
13. Add limits and a timeout to the hypervisor (R-9).
14. Add a parser depth limit (C-3).

### Priority 4: metric honesty in the training code

15. Measure each regime separately (T-2).
16. Train or relabel adaptive compute (T-1).
17. Reset the copy-on-write overlay for each episode (T-5).
18. Rename `mean_signed_bias_m` (T-4).
19. Add the non-finite guard (T-12).

### Priority 5: structure

20. Make one shared numeric core for training (T-13).
21. Split the god modules (R-16, S-6, C-16).
22. Split `layout.Wrela` and deduplicate the interner (S-16, S-17).

---

## Appendix A: Verified measurements

| Item | Value | Command |
|---|---|---|
| `dst_bridge.rs` | 1,483 lines | `wc -l` |
| `env3d.rs` | 2,460 lines | `wc -l` |
| `wrelaverse.rs` | 2,728 lines | `wc -l` |
| `main.Wrela` (spec) | 2,298 lines | `wc -l` |
| `desugar.rs` | 3,703 lines | `wc -l` |
| `remediated_suite.rs` | 1,803 lines | `wc -l` |
| Seed list in code | `[101, 202, 303, 404, 505]` | `grep SEEDS_5` |
| Seed list in `RESULTS.md` | `[101, 138, 175, 212, 249]` | `sed -n '18p'` |
| Entries in `SPEC.sha256` | 2 (`main.Wrela`, `spec_oracle.wasm`) | `cat` |
| `s2_dev_seed.wasm` | absent | `ls std/wrela_spec` |
| Hash match | both present entries match | `shasum -a 256` |
| `I64x2GeS` in the interpreter | no arm | `grep` in `ir.rs` |
| Test functions outside `src/` | 92 | `grep '#[test]'` |
| `TODO`, `FIXME`, `unimplemented!` in source | 0 | `grep` |
| `panic!`, `unwrap`, `expect` sites | 165 | `grep` |

## Appendix B: Severity counts

| Severity | Count |
|---|---|
| High | 11 |
| Medium | 75 |
| Low | 57 |
| **Total** | **143** |

The counts include every entry in this report.
Some findings are grouped, so the count of locations is larger than the count of entries.
