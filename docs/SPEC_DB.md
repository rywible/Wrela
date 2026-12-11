# Spec Database (`std/spec_db.txt`)

`std/spec_db.txt` is the single declarative registry for the compiler's
specification surface. It is machine-checked by
`crates/wrelac/src/spec_db.rs`: every row's anchor token must exist in the
named file, fault error codes must match the locked oracle, PROD rows must
exactly cover `std/wrela_spec/grammar.ebnf`, and every invariant below must
be mentioned in this document. Adding a language feature without a database
row + anchor breaks CI mechanically.

## Architecture in one paragraph

The locked oracle (`std/wrela_spec/main.Wrela`) is the *absolute anchor* only:
a generic rule checker plus a minimal evaluator for the CoreProgram subset in
`grammar.ebnf`. Everything outside that subset — SIMD, comptime, synthesis
transforms, optimizer passes — is specified by invariant rows and anchored by
metamorphic law kernels, scalar reference programs, or golden execution tests
(the FULL rows), never by growing the oracle evaluator. The DST
(`std/wrela_dst/`) is the untrusted generator/checker driver; the oracle and
the Stage 0 Rust compiler are the independent anchors it is checked against.

## Invariants

| ID | Name | Anchor |
|---|---|---|
| INV-1 | PARITY | `inv1_check_exec_match` in `std/wrela_dst/invariants.Wrela` |
| INV-2 | AUDIT | `INV_2_AUDIT` in `std/wrela_dst/driver.Wrela` (driver-enforced wasm audit) |
| INV-3 | FAILCLOSED | `gen_fault_case` in `std/wrela_dst/fault.Wrela` (18 fault classes) |
| INV-4 | DETERMINISM | `INV_4_DIRTY` in `std/wrela_dst/driver.Wrela` (dirty-arena repeated compiles) |
| INV-5 | EMI | `emi_mutate_core_program` in `std/wrela_dst/emi.Wrela` |
| INV-6 | REVERSIBLE | `gen_law_kernel` kind 0 in `std/wrela_dst/print.Wrela` |
| INV-7 | ADJOINT | `gen_law_kernel` kind 1 in `std/wrela_dst/print.Wrela` |
| INV-8 | BOUNDS | `gen_law_kernel` kind 2 in `std/wrela_dst/print.Wrela` |
| INV-9 | TRANSFORM | `gen_law_kernel` kinds 3-5 in `std/wrela_dst/print.Wrela` |
| INV-10 | FIXEDPOINT | `INV_10_FIXEDPT` in `std/wrela_dst/driver.Wrela` (`s2 == s3`) |
| INV-11 | FUEL | `inv11_check_compile_fuel` in `std/wrela_dst/invariants.Wrela` |
| INV-12 | COVERAGE | `inv12_check_coverage_gate` in `std/wrela_dst/invariants.Wrela` |
| INV-13 | SIMD_SCALAR_REF | `inv13_simd_scalar_reference` in `crates/wrelac/tests/spec_invariants.rs` |
| INV-14 | COMPTIME_LAYOUT | `inv14_comptime_layout_equations` in `crates/wrelac/tests/spec_invariants.rs` |
| INV-15 | BAKE_LUT4_EXHAUSTIVE | `inv15_bake_lut4_exhaustive` in `crates/wrelac/tests/spec_invariants.rs` |
| INV-16 | COMPTIME_FOR_EXPANSION | `inv16_comptime_for_expansion` in `crates/wrelac/tests/spec_invariants.rs` |
| INV-17 | CLAMP_SELECT_DESUGAR | `inv17_clamp_select_semantics` in `crates/wrelac/tests/spec_invariants.rs` |

## Stage 2 `@comptime fn` runtime calls (INV-15 finding)

Adversarial Family F exposed a Stage 0/Stage 2 semantic divergence: Stage 2
rejected runtime calls to `@comptime fn`s with non-constant arguments
(`sema.Wrela` err -118) and never emitted comptime fn bodies, while Stage 0
executes them as ordinary pure calls. Stage 2 now emits `@comptime fn` bodies
as runtime functions, folds only all-constant-arg calls at compile time, and
allows dynamic-arg calls — regression test
`stage2_comptime_runtime_calls_and_bake_lut4` in
`crates/wrela-runtime/src/dst_bridge.rs` (Dev/Prod execution parity).

## Retired CoreProgram kinds (INV-17)

`NK_SELECT` (5) and `NK_CLAMP` (6) were removed from the CoreProgram format
and the locked oracle: the DST desugars `clamp(x,lo,hi)` to
`OP_MIN(OP_MAX(x,lo),hi)` and `select` to `NK_IF_EXPR` during generation.
Their exact full-language semantics (including inverted clamp bounds and
strict both-arms evaluation of `select`) are pinned by INV-17 golden tests
and the Stage 0/Stage 2 parity matrix, instead of by oracle branches.
Spec-coverage probes 5 and 56 retired with them; the INV-12 gate and the
host DST gate expect 30 static / 9 runtime live probes.

## Database sections

- `FAULT` — fault class id to oracle `ERR_*` code (INV-3 classes 0..17).
- `LAW` — metamorphic law kernel kinds 0..9 to their primary anchor token.
- `ADV` — adversarial generator families 0..5 (A–F; E = explicit SIMD
  scalar-reference, F = comptime bake/layout) to their INV-12 ledger slots
  176..181, gated in both INV-12 implementations.
- `PROD` — Core grammar productions covered by the locked oracle.
- `FULL` — full-language productions outside the oracle, with coverage class
  (LAW / PARITY / GOLDEN) and anchor file+token.
- `OPT` / `OPT2` — compiler optimizer counters watched by INV-12.
- `OBLIG` — boundary obligations (BCE off-by-one traps, shift bounds, corner
  values, spec-driven non-leaf generation) the DST generator must hit.
