# Implementation Plan: `.Wrela`-Native Locked Oracle and DST Test Toolchain

**Standard:** ASD-STE100 (Simplified Technical English)
**Scope:** Replace separate compiler test suites with one `.Wrela`-native deterministic simulation test (DST) toolchain and a small locked oracle.

---

## 1. Purpose and Controlled Terms

This document gives the build plan for two `.Wrela` programs (`std/wrela_spec/` and `std/wrela_dst/`) and one generic Rust `hypervisor`. All oracle logic, program generation, byte-shuttling control, mutation, invariant math, coverage tracking, and shrinking run in `.Wrela`. The Rust `hypervisor` only runs five low-level `Wasmtime` commands and reads deterministic `fuel` counts.

### Approved Technical Names (TN) and Technical Verbs (TV)

| Category | Approved Terms |
|---|---|
| **Technical Names (TN)** | `ABI`, `arena`, `AST`, `buffer`, `choice stream`, `command ring`, `corpus`, `dirty session`, `DST`, `EMI`, `fixed point`, `fuel`, `hash`, `hypervisor`, `invariant`, `linear memory`, `locked oracle`, `meta`, `opt_stats`, `opt_stats2`, `pinned seed`, `PRNG`, `seed`, `slot`, `Stage 0`, `Stage 2`, `swarm profile`, `tape`, `WASM`, `Wasmtime`, `.Wrela` |
| **Technical Verbs (TV)** | `audit`, `compile`, `compute`, `fail`, `mutate`, `parse`, `reject`, `replay`, `shrink` |

---

## 2. Architecture and Repository Layout

Keep all test and byte-shuttling logic in `.Wrela` under `std/`. Keep the Rust `hypervisor` to 60 to 80 lines of generic `Wasmtime` code with zero DST knowledge.

| Path | Language | Role | Size Limit |
|---|---|---|---|
| `std/wrela_spec/main.Wrela` | `.Wrela` | Locked Core `.Wrela` AST interpreter and static rule checker | 800 to 1,200 lines |
| `std/wrela_spec/SPEC.sha256` | Text | SHA-256 `hash` lock for source, `s2_dev_seed.wasm` (post-M7), and `spec_oracle.wasm` | 2 to 3 hashes |
| `std/wrela_spec/s2_dev_seed.wasm` | `WASM` | Frozen previous-release `Stage 2` Dev seed compiler (post-M7) | Audited binary |
| `std/wrela_spec/spec_oracle.wasm` | `WASM` | Frozen oracle compiled once with `Stage 0` `-O0` (post-M7: `s2_dev_seed.wasm`) | Audited binary |
| `std/wrela_dst/*.Wrela` | `.Wrela` | Typed AST builder, `command ring` driver, `choice stream`, `EMI`, `invariants`, shrinker | Pure `.Wrela` |
| `std/wrela_dst/pinned_seeds.txt` | Text | Permanent list of failing `u64` seeds | Grows on bugs |
| `crates/wrela-runtime/src/dst_bridge.rs` | Rust | Generic 5-opcode `Wasmtime` `hypervisor`, `audit`, and `fuel` reader (zero DST logic) | ~120 to 180 lines |
| `crates/wrela-cli/src/main.rs` | Rust | Adds `wrelac dst`, `wrelac oracle-rebuild`, and `wrelac seed-ratchet` | Thin CLI glue |
| `crates/wrela-runtime/tests/dst_gate.rs` | Rust | Thin `cargo test` entry point for `wrelac dst --mode ci` | Under 40 lines |
| `archive/wrelac-stage0/` | Rust | Archived `Stage 0` Rust compiler (Phase 8 / M7 — held until after declarative layer) | Read-only archive |

### Mechanical Enforcement Against Circular Oracle Bugs

Do not use manual rules to stop circular oracle builds. Make violations fail mechanically at startup and in CI:

1. **Startup Re-Derivation Proof (~2 ms):** At every `wrelac dst` startup, load `std/wrela_spec/s2_dev_seed.wasm` (or `Stage 0` `-O0` pre-cutover) after a SHA-256 check against `SPEC.sha256`. Compile `std/wrela_spec/main.Wrela` in memory with `compile_with_mode(0)`, make sure `opt_stats[0] == 0`, and make sure emitted bytes match `std/wrela_spec/spec_oracle.wasm` bit-for-bit. Fail startup immediately on any mismatch.
2. **No Unsafe Build Path:** Do not add any flag or code path that compiles `std/wrela_spec/main.Wrela` with live `Stage 2`. Only `wrelac oracle-rebuild` writes `spec_oracle.wasm` and `SPEC.sha256`, and it hardcodes `s2_dev_seed.wasm` (or `Stage 0` `-O0` pre-cutover) with `mode = 0`.
3. **Mechanical Seed-Ratchet Gate:** Only `wrelac seed-ratchet` changes `std/wrela_spec/s2_dev_seed.wasm`. Before it writes the new file, it runs a 100,000-seed Diverse Double-Compile soak between the old seed and the candidate seed and fails on any mismatch.
4. **Commit-Split CI Guard:** Fail CI if one commit changes both `std/wrelac/` and `std/wrela_spec/s2_dev_seed.wasm`.

---

## 3. Flat `.Wrela` Buffer ABI and 5-Opcode `Command Ring`

Every `.Wrela` module has zero imports, zero floating-point operations, zero hardware division, and zero mutable globals. The `dst.wasm` module controls all byte copies, module loads, calls, and hashes through a 5-opcode `command ring`.

### 3.1 `std/wrela_spec` Buffers

| Buffer | Segment | Element Type | Purpose |
|---|---|---|---|
| `ast_in[65536]` | `input` | `i32` | Flat encoded `CoreProgram` `AST` from `dst.wasm` |
| `args_in[16]` | `input` | `i32` | Entry function arguments and input buffer bytes |
| `mem_in[65536]` | `input` | `u8` | Initial `input` and `state` segment bytes |
| `spec_meta[8]` | `output` | `i32` | `[0]=status (0=ok, <0=rule_err, >0=trap), [1]=ret_lo, [2]=ret_hi, [3]=steps, [4]=mem_len` |
| `mem_out[65536]` | `output` | `u8` | Final `state` and `output` bytes after evaluation |

### 3.2 `std/wrela_dst` Buffers and `Command Ring`

| Buffer | Segment | Element Type | Purpose |
|---|---|---|---|
| `seed_in[4]` | `input` | `i32` | `[0..1]=u64 seed, [2]=mode, [3]=seed_count` |
| `cmd_res[16]` | `input` | `i32` | Host reply: `[0]=status, [1]=ret_lo, [2]=ret_hi, [3]=fuel_lo, [4]=fuel_hi, [5..12]=sha256` |
| `cmd_out[12]` | `output` | `i32` | Next host opcode: `[0]=op, [1..11]=slot, offsets, len, export_name_off/len, fuel, arg0..arg2` |
| `ast_out[65536]` | `output` | `i32` | Flat encoded `CoreProgram` `AST` for `spec_oracle.wasm` |
| `src_out[262144]` | `output` | `u8` | Printed `.Wrela` source bytes for `Stage 0` and `Stage 2` |
| `corpus_in[4194304]` | `input` | `u8` | Preloaded read-only bundled corpus sources, `spec_oracle.wasm`, `SPEC.sha256`, and `pinned_seeds` |
| `work_mem[4194304]` | `state` | `u8` | Mutable byte staging area for `WASM` outputs, `s2`/`s3` artifacts, and target memory dumps |
| `dst_meta[16]` | `output` | `i32` | `[0]=src_len, [1]=ast_len, [2]=is_fault, [3]=expect_err, [4]=swarm_mask, [5]=fail_inv_id, [6]=seeds_done, [7]=fail_seed_lo, [8]=fail_seed_hi` |
| `cov_ledger[512]` | `state` | `i32` | Persistent hit counts for `AST` nodes, errors, and `opt_stats` passes |

### 3.3 The Five Generic `Hypervisor` Opcodes

`std/wrela_dst/driver.Wrela` writes one command to `cmd_out[0..12]` and returns. The Rust `hypervisor` runs that exact opcode, writes `cmd_res[0..16]`, and calls `dst_step()` again.

| Opcode | Name | Arguments in `cmd_out[1..11]` | Host Action |
|---|---|---|---|
| `1` | `CMD_LOAD` | `slot, src_slot, off, len` | Read bytes from `src_slot[off..off+len]`, run `Wasmtime` validation and `audit_wasm`, and load into `slot`. |
| `2` | `CMD_COPY` | `dst_slot, dst_off, src_slot, src_off, len` | Copy `len` raw bytes from `src_slot` linear memory to `dst_slot` linear memory. |
| `3` | `CMD_CALL` | `slot, name_off, name_len, fuel_lo, fuel_hi, argc, arg0, arg1, arg2` | Set deterministic `fuel`, resolve export name from `slot 0` memory `[name_off..name_off+name_len]`, call with `argc` `i32` args (`0..=3`), and write status, return words, and used `fuel` to `cmd_res`. |
| `4` | `CMD_SHA256` | `slot, off, len` | Compute SHA-256 of `slot[off..off+len]` and write 8 `i32` words to `cmd_res[5..12]`. |
| `5` | `CMD_DONE` | `exit_code` | Stop the `hypervisor` loop and return `exit_code` to the CLI. |

---

## 4. Phase 1: Build and Lock `std/wrela_spec/`

The `std/wrela_spec/` program is the locked executable specification of `.Wrela`. Keep it simple, small, and free of optimizations.

### Procedure

1. Make the directory `std/wrela_spec/`.
2. Define a flat `CoreProgram` `AST` encoding in `std/wrela_spec/main.Wrela` with fixed static `scratch` arenas.
3. Include all Core `.Wrela` semantics directly in `std/wrela_spec/main.Wrela` (~800 to 1,200 lines) so the oracle stays small, bug-free, and auditable:
   - Primitive types: `i32`, `i64`, `u8`, `u16`, `Fix16`, `Q15`, `Q12`, `Bam16`, `Void` (plus deterministic integer/wrapping arithmetic, shifts, comparisons, bitwise, `select`, `min`/`max`, `abs`, `clamp`, saturating ops, Q16 multiply, bit-counting).
   - Aggregates and memory: typed `state`, `input`, `table`, `output`, `eval`, `scratch` buffers (1D/2D), `struct` fields, `enum` tags/payloads, `&T`/`&mut T` references, and slices.
   - Control flow: `if`, `if` expression, `match`, `for`, `par_for` (sequential reference semantics), `while`, `break`, `return`, local `let`/`let mut`, function calls.
   - Static rules: type checking, segment read/write permissions (`eval` forbidden in `@step`/`@observe`, writes forbidden in `@pure`/`@comb`/`@linear`/`@tropical`/`@lut4`), grades, `&mut` prefix alias checks, `Linear` single-use checks, shift bounds (`0..31` / `0..63`), and `match` exhaustiveness.
   - Synthesis transforms (`@morton`, `@unroll`, `@diff`, `@adjoint`, `@bounds_fn`, `@fuse_ticks`, `@slice`, `@reversible`, `@reversible_step`, `@bitslice`, `@incremental`, `v128` SIMD): do **not** duplicate compiler synthesis passes inside `spec_oracle`; verify them axiomatically through the metamorphic laws `INV-6` through `INV-9` against Core semantics and multi-compiler parity (`INV-1`).
4. Write `export fn spec_check_rules() -> i32` to examine types, segments, grades, borrow aliasing, linearity, shift bounds, and match exhaustiveness.
5. Write `export fn spec_eval() -> i32` as a direct big-step interpreter over `ast_in`.
6. Use exact wrapping two's-complement math for all `i32` and `i64` ops.
7. Do an explicit bounds check on every buffer load and store in `mem_out`.
8. Increment a deterministic step counter on every statement and return a trap code when the counter reaches the step limit.
9. Compile `std/wrela_spec/main.Wrela` with `Stage 0` `-O0` (`wrelac`) to produce `std/wrela_spec/spec_oracle.wasm`.
10. Audit `spec_oracle.wasm` with `crates/wrelac/src/audit.rs` to make sure it has 0 FP, 0 DIV/REM, and 0 imports.
11. Do a line-by-line human review of `std/wrela_spec/main.Wrela` and reach 100 percent branch coverage on it.
12. Compute SHA-256 hashes for `std/wrela_spec/main.Wrela` and `std/wrela_spec/spec_oracle.wasm` and store them in `std/wrela_spec/SPEC.sha256`.
13. Run the startup re-derivation proof in `dst.wasm` and fail startup if `s2_dev_seed(main.Wrela)` differs from `spec_oracle.wasm` or `SPEC.sha256`.

**Spec-database updates (INV-13..INV-17, `std/spec_db.txt` / `docs/SPEC_DB.md`):** the declarative registry now pins every invariant, fault class, law kernel, Core production (PROD), and full-language anchor (FULL) mechanically via `crates/wrelac/src/spec_db.rs`. `NK_SELECT`/`NK_CLAMP` were retired from CoreProgram (DST desugars `select`→if-expr, `clamp`→`OP_MIN(OP_MAX(...))`); their exact semantics are pinned by INV-17 golden tests plus Stage0/Stage2 parity instead of oracle branches. SIMD (`v128`), comptime layout queries, `@bake_lut4`, and `comptime_for` — previously only covered by ad-hoc compiler tests — now have named invariants INV-13..INV-16 anchored in `crates/wrelac/tests/spec_invariants.rs` (scalar-reference, layout-equation, exhaustive-bake, and expansion-equivalence checks at `-O0` and `-O2`).

---

## 5. Phase 2: Build the `.Wrela` DST Engine (`std/wrela_dst/`)

Write the entire DST engine in pure `.Wrela` inside `std/wrela_dst/`. Every module uses static arenas with zero heap allocation.

### File Structure

| File | Responsibility |
|---|---|
| `std/wrela_dst/arenas.Wrela` | Flat static buffers, `AST` node arrays, scope tables, `tape`, and `cov_ledger` |
| `std/wrela_dst/choice.Wrela` | SplitMix64 `PRNG`, `choice stream` tape recorder, and tape replay mode |
| `std/wrela_dst/swarm.Wrela` | Sparse feature-mask selector (`SwarmProfile`) for each `seed` |
| `std/wrela_dst/gen.Wrela` | Typed `CoreProgram` builder with live scope, type, segment, and ownership tracking |
| `std/wrela_dst/fault.Wrela` | Single-rule fault injector for negative soundness tests |
| `std/wrela_dst/print.Wrela` | Deterministic pretty-printer from `CoreProgram` to `.Wrela` bytes in `src_out` |
| `std/wrela_dst/emi.Wrela` | Dead-branch profiler and `EMI` dead-code mutator |
| `std/wrela_dst/invariants.Wrela` | Exact return, memory, trap, metamorphic, and `fuel` invariant checks |
| `std/wrela_dst/shrink.Wrela` | `Choice stream` binary-search shrinker and `AST` node reducer |
| `std/wrela_dst/driver.Wrela` | State machine that owns byte-shuttling, `dirty session` sequencing, oracle proof, and `cmd_out` emission |
| `std/wrela_dst/main.Wrela` | Exported `dst_step()` entry point for the 5-opcode `command ring` |

### Procedure

1. Write `arenas.Wrela` with fixed capacities and one reset helper `dst_reset_case()` that clears all per-seed scratch arrays.
2. Write `choice.Wrela` so every random decision calls `choose_u32(bound)` and appends the drawn value to `tape[0..tape_len]`.
3. Add a replay switch in `choice.Wrela` so `gen.Wrela` can rebuild a program from a shrunk `tape` instead of the `PRNG`.
4. Write `swarm.Wrela` to turn on 3 to 7 random feature groups per seed so pass interactions collide often.
5. Write `gen.Wrela` to construct only rule-valid `CoreProgram` trees when fault mode is off.
6. Emit corner values (`i32::MIN`, `-1`, `0`, `1`, `i32::MAX`, `i64::MIN`, `i64::MAX`) at high frequency.
7. Add targeted generator patterns for every Prod optimizer counter in [std/wrelac/arenas.Wrela](/Users/ryanwible/projects/wrela-next-next/std/wrelac/arenas.Wrela#L16-L24):
   - `opt_stats[1..15]`: `egraph_rewrites`, `inlined_calls`, `tnum_folds`, `poly_fused_loops`, `simd_vec_loops`, `licm_hoists`, `lut4_fusions`, `morton_bufs`, `bitslice_kernels`, `incremental_kernels`, `wasm_peepholes`, `comb_selects`, `rev_cancels`.
   - `opt_stats2[0..8]`: `reg_forwards`, `dead_scratch_elims`, `tick_state_promos`, `narrow_simd_loops`, `four_russians_dots`, `while_licm_hoists`, `bce_elided_checks`, `spectral_wavelet_ops`, `dead_locals_compacted`.
8. Write `fault.Wrela` to mutate a valid `CoreProgram` with one exact rule break:
   - Read `eval` inside `@step` or `@observe` (oracle leak).
   - Write `state` or `output` inside `@pure`, `@comb`, `@linear`, `@tropical`, or `@lut4`.
   - Pass overlapping `&mut` prefix places or use a `Linear` variable twice.
   - Omit a `match` arm, use an out-of-range shift, or write a non-bijective `@reversible` op.
   - Corrupt raw UTF-8 or truncate `src_out` bytes to stress [lexer.Wrela](/Users/ryanwible/projects/wrela-next-next/std/wrelac/lexer.Wrela) and [parser.Wrela](/Users/ryanwible/projects/wrela-next-next/std/wrelac/parser.Wrela).
9. Write `print.Wrela` to serialize `ast_out` into exact `.Wrela` text in `src_out`.
10. Keep `print.Wrela` separate from `std/wrelac/parser.Wrela` so `spec_oracle.wasm` evaluates `ast_out` directly while `Stage 0` and `Stage 2` parse `src_out`.
11. *(Optional)* Add `std/wrela_dst/wasm_vm.Wrela` (~400 lines) to run emitted `WASM` directly inside `.Wrela` for host-free runs.

---

## 6. Phase 3: Build the Generic 5-Opcode Rust `Wasmtime` `Hypervisor`

The Rust `hypervisor` holds zero DST logic, zero invariant math, and zero knowledge of compilers or oracles. All byte-shuttling schedules, `dirty session` sequences, and shrink loops live in `std/wrela_dst/driver.Wrela`.

### Procedure

1. Add `crates/wrela-runtime/src/dst_bridge.rs` (~120 to 180 lines, strictly 5 generic opcodes, zero DST/compiler logic).
2. Allocate a fixed table of 16 `Wasmtime` instance slots (`slots[0..16]`) sharing one `Wasmtime` `Engine` with deterministic `fuel` and SIMD128 enabled.
3. Put `dst.wasm` in `slot 0` and preload static bundled inputs (`std/wrela_spec/main.Wrela`, `spec_oracle.wasm`, `SPEC.sha256`, `pinned_seeds.txt`, and pre-bundled `corpus` files) into `corpus_in` of `slot 0` with a flat table-of-contents header.
4. Run one generic dispatch loop:
   - Call `dst_step()` on `slot 0`.
   - Read `cmd_out[0..12]` from `slot 0`.
   - Match on `cmd_out[0]` (`CMD_LOAD`, `CMD_COPY`, `CMD_CALL`, `CMD_SHA256`, or `CMD_DONE`).
   - Run the single requested `Wasmtime` or `audit_wasm` action and write the result to `cmd_res[0..16]` of `slot 0`.
   - Stop when `cmd_out[0] == CMD_DONE` and return `cmd_out[1]`.
5. Drive every phase from `std/wrela_dst/driver.Wrela` through `cmd_out`:
   - Re-derive `spec_oracle.wasm` from `s2_dev_seed.wasm` and `std/wrela_spec/main.Wrela` with `CMD_LOAD`, `CMD_CALL`, and `CMD_SHA256`.
   - Run `dirty session` sequences of 16 to 64 compiles on persistent `Stage 2` slots, plus fresh-slot checks every 8th seed with `CMD_LOAD` and `CMD_SHA256`.
   - Copy `ast_out` to the `spec_oracle` slot and `src_out` to compiler slots with `CMD_COPY`.
   - Load and call each emitted `WASM` module with `CMD_LOAD` and `CMD_CALL`, read back `cmd_res` (`fuel` and return words), and copy output memory with `CMD_COPY`.
   - On any invariant failure, enter the shrink loop inside `driver.Wrela` until minimal reproducer bytes sit in `src_out`, then emit `CMD_DONE(1)`.
6. Add three CLI subcommands in [crates/wrela-cli/src/main.rs](/Users/ryanwible/projects/wrela-next-next/crates/wrela-cli/src/main.rs):
   - `wrelac dst` (`--mode ci`, `--mode soak`, `--seed <hex>`, `--seeds <N>`).
   - `wrelac oracle-rebuild` (hardcodes `s2_dev_seed.wasm` or `Stage 0` `-O0` pre-cutover with `mode = 0`, audits output, writes `spec_oracle.wasm` and `SPEC.sha256`).
   - `wrelac seed-ratchet` (runs a 100,000-seed Diverse Double-Compile soak before updating `s2_dev_seed.wasm`).

---

## 7. Phase 4: Build All 12 Invariants Inside `std/wrela_dst/invariants.Wrela`

Every seed passes only when all active invariants return `0`.

| ID | Invariant Name | Exact Pass Condition |
|---|---|---|
| `INV-1` | **Checked & Unchecked Parity** | **Checked mode (all Core seeds, including OOB trap seeds):** `spec_oracle`, `Stage 2 compile_checked(0)`, `Stage 2 compile_checked(1)`, and `Stage 0 --checked` return exact equal values, exact equal `state`/`output` bytes, and exact equal trap status. **Unchecked mode (in-bounds seeds):** `Stage 2 compile_with_mode(0)`, `Stage 2 compile_with_mode(1)`, `Stage 0 -O0`, `Stage 0 -O2` (on seeded slice in CI), and `spec_oracle` match bit-for-bit. |
| `INV-2` | **Binary Audit Compliance** | Every emitted `WASM` passes `Wasmtime` validation, `Stage 2` `audit_emitted_wasm()`, and Rust `audit_wasm()` (0 FP, 0 DIV/REM, 0 imports, 0 `memory.grow`, 0 mutable globals). |
| `INV-3` | **Fail-Closed Rejection** | Every fault seed fails `spec_check_rules()` and causes `Stage 0` and `Stage 2` to return a clean error code with zero traps and zero emitted `WASM`. |
| `INV-4` | **Dirty-Arena Determinism** | `Stage 2` emits bit-identical `WASM` bytes after 16 to 64 mixed valid, invalid, Dev, and Prod compiles as it emits in a fresh instance. |
| `INV-5` | **EMI Equivalence** | Dead-branch mutations on profiled inputs produce bit-identical results and memory bytes in `Stage 2 Prod`. |
| `INV-6` | **Reversibility Law** | For every `@reversible` or `@reversible_step` function `f`, `inv_f(f(S))` equals `S` bit-for-bit across all `state` bytes. |
| `INV-7` | **Adjoint and Diff Laws** | For `@adjoint`, linear kernels satisfy the exact Q16/Q32 inner-product identity `<Jv, u> == <v, J^T u>` (exact bit parity matching Wrela fixed-point scaling). For `@diff`, linear kernels match exact finite differences. |
| `INV-8` | **Bounds Soundness** | For every sampled input `x`, `@bounds_min(f) <= f(x) <= @bounds_max(f)`. |
| `INV-9` | **Transform Invariance** | `@fuse_ticks(K)` equals `K` calls to `step()`. `@slice(t)` matches `t` bytes of the full program. Toggling `@morton`, `@unroll`, `par_for`, `inline`, or `@comb` changes 0 output bits. |
| `INV-10` | **Self-Hosting Fixed Point** | `s2_dev == s3_dev` and `s2_prod == s3_prod` bit-for-bit on [std/wrelac/main.Wrela](/Users/ryanwible/projects/wrela-next-next/std/wrelac/main.Wrela) and `std/wrela_dst/main.Wrela`, including after dirty sessions. |
| `INV-11` | **Deterministic Fuel Bounds** | `Stage 2 Prod` total dynamic `fuel` is lower than `Stage 2 Dev` across the batch and never exceeds `2.0x` on one seed (exempting trivial `< 4`-op `@bitslice` scalar-transpose micro-kernels). `Stage 2` compile `fuel` stays under `C0 + C1 * src_len`. |
| `INV-12` | **Coverage Ledger Gate** | Across a CI batch, every `CoreProgram` node kind, every `opt_stats[1..15]` and `opt_stats2[0..8]` counter, and every error class records at least 1 hit in `cov_ledger`. |

---

## 8. Phase 5: Real Corpus and `EMI` Inside DST

Run real `.Wrela` programs through the exact same `wrelac dst` loop.

### Procedure

1. Pass five real corpus byte blobs into `slot 0` (`work_mem`) at startup so `driver.Wrela` runs them through the `command ring`:
   - [std/wrelac/main.Wrela](/Users/ryanwible/projects/wrela-next-next/std/wrelac/main.Wrela) (self-hosting compiler).
   - `std/wrela_dst/main.Wrela` (dogfooding the DST engine itself).
   - [worlds/world3d.Wrela](/Users/ryanwible/projects/wrela-next-next/worlds/world3d.Wrela) (3D physics, diffusion, and raycaster).
   - [std/microc.Wrela](/Users/ryanwible/projects/wrela-next-next/std/microc.Wrela) (3-level compiler tower).
   - All `.Wrela` files in `examples/`.
2. For each corpus target, feed seeded random `input` bytes and tick counts and run `INV-1`, `INV-2`, `INV-4`, `INV-10`, and `INV-11`.
3. Write `std/wrela_dst/emi.Wrela` to record branch execution counts on a seeded input vector.
4. Insert dead assignments or dead arithmetic inside blocks with execution count `0`.
5. Recompile the mutated source in `Stage 2 Prod` and run the `INV-5` check against the original output.

---

## 9. Phase 6: Hybrid Auto-Shrinker in `std/wrela_dst/shrink.Wrela`

Turn every failing seed into a small, readable `.Wrela` file before reporting failure.

### Procedure

1. Build **Engine A (Choice-Stream Shrinker)** in `std/wrela_dst/shrink.Wrela` for synthetic seeds:
   - Delete contiguous spans from `tape[0..tape_len]` with binary search.
   - Replace non-zero `tape` entries with `0` or smaller integers.
   - Rebuild the `CoreProgram` from the edited `tape` and keep the edit only when the exact same invariant ID fails.
2. Build **Engine B (Perses-Style AST Reducer)** in `std/wrela_dst/shrink.Wrela` for corpus and `EMI` failures:
   - Delete unused functions, buffers, and statements first.
   - Replace subexpressions with `0` or `1` and replace `if` blocks with one branch.
   - Stop when no single valid reduction keeps the failure.
3. Print four items on failure:
   - Exact `SEED=0x...` and `SwarmProfile` mask.
   - Failing invariant ID and exact mismatch details.
   - Shrunk `.Wrela` source from `src_out`.
   - Exact replay command: `cargo run --release -p wrela-cli -- dst --seed 0x...`.

---

## 10. Phase 7: Single-Toolchain Cutover

Make `wrelac dst` the single compiler test toolchain.

### Run Modes

| Mode | Command | Target Time | Workload |
|---|---|---|---|
| **CI Gate** | `wrelac dst --mode ci` | 10 to 20 seconds | Parallel worker threads across all `pinned_seeds.txt` + full corpus (`INV-10`) + 1,000 swarm seeds (`Stage 0 -O2` differential on a deterministic 10% slice, `Stage 2 Dev/Prod + spec_oracle` on 100%) + `INV-12` gate |
| **Replay** | `wrelac dst --seed 0x...` | Under 1 second | Replays one exact seed and runs the shrinker on failure |
| **Soak** | `wrelac dst --mode soak --seeds 1000000` | Multi-hour | Parallel worker threads across disjoint seed ranges (`base + worker * stride + step`) |

### Cutover Steps

1. Add `crates/wrela-runtime/tests/dst_gate.rs` so `cargo test --workspace --release` runs `wrelac dst --mode ci`.
2. Port every historical bug pattern from [soundness_and_fuzz_tests.rs](/Users/ryanwible/projects/wrela-next-next/crates/wrela-runtime/tests/soundness_and_fuzz_tests.rs) and [bootstrap_tests.rs](/Users/ryanwible/projects/wrela-next-next/crates/wrela-runtime/tests/bootstrap_tests.rs) into `std/wrela_dst/gen.Wrela` or `std/wrela_dst/pinned_seeds.txt`.
3. Make sure that `INV-12` hits 100 percent of all `CoreProgram` nodes, error classes, and `opt_stats`/`opt_stats2` counters before you remove duplicate compiler tests.
4. Keep non-compiler tests (`env3d_tests`, `train_tests`, `wrelaverse_tests`) active until you add dedicated DST profiles for them.
5. Follow one strict rule for every new language feature: add its semantics to `std/wrela_spec/main.Wrela`, update `SPEC.sha256`, and add its generator rule to `std/wrela_dst/gen.Wrela`.

---

## 11. Phase 8: Archive `Stage 0` Rust Compiler and Switch to `s2_dev_seed.wasm` (Held Until Post-Declarative Layer)

> **Status:** Deliberately **held** until after the next-phase declarative optimization layers are implemented and proven. Keeping `Stage 0` active during M1–M6 and declarative-layer development provides free differential parity while `wrelac dst` serves as the single compiler test toolchain.

After the declarative layer stabilizes, remove the Rust compiler from the active build while keeping it in-repo as an archive for reference and emergency bootstrap fixes.

### Procedure

1. Run `wrelac seed-ratchet` to run a Diverse Double-Compile check on `std/wrela_spec/main.Wrela`:
   - Compile `std/wrela_spec/main.Wrela` with `Stage 0` `-O0` to produce `oracle_s0.wasm`.
   - Compile `std/wrela_spec/main.Wrela` with `s2_dev.wasm` to produce `oracle_s2.wasm`.
   - Run a 100,000-seed `wrelac dst` soak and make sure `oracle_s0.wasm` and `oracle_s2.wasm` match on 100 percent of seeds.
2. Let `wrelac seed-ratchet` write the audited `s2_dev.wasm` binary to `std/wrela_spec/s2_dev_seed.wasm` and write `oracle_s2.wasm` to `std/wrela_spec/spec_oracle.wasm`.
3. Update `std/wrela_spec/SPEC.sha256` with the SHA-256 hashes of `main.Wrela`, `s2_dev_seed.wasm`, and `spec_oracle.wasm`.
4. Add the CI `git diff` guard that fails if one commit touches both `std/wrelac/` and `std/wrela_spec/s2_dev_seed.wasm`.
5. Move the standalone `WASM` opcode auditor (`audit.rs`) and `bundle_program_source` into `crates/wrela-runtime/`, and switch `crates/wrela-cli` to invoke the Stage 2 `.wasm` compiler through `wrela-runtime` (dropping the `wrelac` crate dependency from `wrela-cli` and `wrela-runtime`).
6. Move `crates/wrelac/` to `archive/wrelac-stage0/` and remove it from the `[workspace]` member list in [Cargo.toml](/Users/ryanwible/projects/wrela-next-next/Cargo.toml).
7. Keep `archive/wrelac-stage0/` intact in the repository for reference and emergency bootstrap recovery; do not add new language features to it.
8. Switch `INV-1` from 5-way parity (`Stage 0` + `Stage 2`) to 3-way parity (`spec_oracle.wasm` == `Stage 2 Dev` == `Stage 2 Prod`) plus optional archive-replay mode when you debug a bootstrap failure.
9. Update [AGENTS.md](/Users/ryanwible/projects/wrela-next-next/AGENTS.md) to mark the cutover state as active.

---

## 12. Milestones and Pass Criteria

Complete milestones in strict order. Do not start the next milestone until the current pass criterion holds.

| Milestone | Deliverable | Pass Criterion |
|---|---|---|
| **M1** | `std/wrela_spec/main.Wrela`, `spec_oracle.wasm`, `SPEC.sha256` | 800 to 1,200 lines Core `.Wrela` oracle, 0 FP/DIV/imports, full branch coverage across all Core constructs and static rules, hashes locked. |
| **M2** | `std/wrela_dst/` (`arenas`, `choice`, `swarm`, `gen`, `fault`, `print`) | Compiles cleanly with `Stage 2` Dev and Prod; hits 100 percent of `CoreProgram` nodes and all fault classes. |
| **M3** | Generic 5-opcode `dst_bridge.rs` `hypervisor` + `driver.Wrela` + `INV-1` to `INV-4` | Runs 1,000 seeds across checked/unchecked targets in dirty sessions with startup oracle re-derivation proof, 0 mismatches, and 0 audit failures. |
| **M4** | `INV-5` to `INV-12` + corpus + `emi.Wrela` | Self-host fixed points (`std/wrelac` and `std/wrela_dst`), `world3d`, `microc`, `examples/`, `EMI`, `fuel` ceilings, and 100 percent `opt_stats`/`opt_stats2` coverage pass. |
| **M5** | `std/wrela_dst/shrink.Wrela` | Reduces an injected optimizer bug from 100+ lines to under 12 lines automatically. |
| **M6** | `dst_gate.rs` + `wrelac dst`/`oracle-rebuild` CLI + cutover | `cargo test --workspace --release` passes with 0 warnings using `wrelac dst --mode ci` as the compiler gate. |
| **M7** *(Held)* | `s2_dev_seed.wasm` + `archive/wrelac-stage0/` + `AGENTS.md` | Held until after declarative layer; 100,000-seed Diverse Double-Compile soak passes; workspace builds cleanly with `archive/wrelac-stage0/` outside `[workspace]`. |
