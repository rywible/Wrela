# AGENTS.md — Engineering & Scientific Integrity Rules

This repository (`wrela-next-next`) is an honest, pure-Rust + `.Wrela` compiler project.
It focuses on the `wrelac` compiler, the locked spec oracle and the DST test toolchain.
Earlier embodied-simulation and trainer work is archived at tag `pre-compiler-focus`.
Every agent working in this repository must strictly obey the rules below.

## 1. Non-Negotiable Scientific Integrity & Anti-Cheat Rules

Rules 1 to 4 apply to the archived simulation and trainer work, and to any future redo.
Rule 5 applies to all current work.

1. **Zero oracle leaks:**
   - Embodied agents and policies receive *only* rendered pixels/raycast observations plus honest
     proprioception (and, when explicitly enabled in Stage 4, the causal read-only meta-telemetry
     curtain).
   - Never pass hidden ground-truth object coordinates, teacher threshold booleans, secret goal
     flags, or gated clean-array cheats into any agent input.
2. **Zero hidden classical solvers credited to neural nets:**
   - Do not wrap pre-written BFS/A* planners, hardcoded physics inversions, or fixed template
     slot-printers and claim them as neural reasoning or program synthesis.
   - When an agent uses its in-world `.Wrela` computer, it edits real physical parameters,
     equations, or composable `.Wrela` code, compiles it via `wrelac` in-process, and runs it
     under strict fuel bounds.
3. **Mandatory baselines on every experiment:**
   - Every custom model experiment (`W(F4)` / ternary quantization, weight-tied recurrent ticks,
     bounded `VecSD`, adaptive compute ticks, CoW online fast weights) must be benchmarked
     head-to-head against a **clean standard FP32 neural baseline** of matched capacity on
     identical seeds (plus a simple deterministic baseline where applicable).
   - Report losses honestly when the custom model trails or ties the FP32 baseline.
4. **Causal ablations for every capability claim:**
   - Inner simulator **ON vs. OFF** on 1-shot irreversible 3D tasks.
   - Sim-to-real calibration **ON vs. fixed miscalibrated sim**.
   - Curtain / meta-telemetry **ON vs. OFF vs. scrambled** on self-perturbation tasks.
   - Adaptive compute ticks **ON vs. fixed ticks**.
5. **Plain CS/ML terminology & mechanical verification only:**
   - Pure Rust + `.Wrela` only (zero Lean, zero Python, zero C/LLVM/Binaryen).
   - Use standard CS, compiler, physics, and ML terminology — never invent physics/quantum/biology
     branding for ordinary algorithms.
   - Every compiled `.Wrela` module must pass `wrelac`'s binary opcode auditor (**0 FP, 0 DIV/REM,
     0 external imports**) and `-O0` vs. `-O2` differential verification (`wrelac verify`).

## 2. Code & Verification Hygiene

- Run `cargo test --workspace` after every change and keep builds warning-free.
- Never claim runtime results, benchmarks, or visual quality that were not directly executed and
  verified on the current commit.
- Keep `crates/wrelac` (the compiler library) free of runtime/ML dependencies so it compiles fast
  and can be embedded cleanly in both the host runner and nested inner sandboxes.

## 3. Compiler Split, Locked Oracle & Stage 0 Cutover Policy

The compiler and test architecture follows the cutover plan in `docs/DST_TEST_TOOLCHAIN_PLAN.md`.
Every agent must respect the exact component split below:

1. **Current status (`pre-cutover`, Milestones M1–M6 pending):**
   - `std/wrelac/` is the self-hosted `.Wrela` compiler (`Dev` and `Prod` modes, `s2 == s3` bit-exact
     fixed point).
   - `crates/wrelac/` remains active in the workspace as the Stage 0 Rust bootstrap compiler and
     differential reference until M1–M7 complete.
2. **Target architecture (`post-cutover`, Milestone M7 onward):**
   - **Active compiler (`std/wrelac/`):** Pure `.Wrela` self-hosted compiler (`Dev` and `Prod`),
     bootstrapped from the frozen seed `std/wrela_spec/s2_dev_seed.wasm`.
   - **Locked spec oracle (`std/wrela_spec/`):** Small (~600–800 LOC) `.Wrela` AST interpreter and
     static rule checker, hash-locked in `std/wrela_spec/SPEC.sha256` together with its frozen
     `spec_oracle.wasm` and `s2_dev_seed.wasm`.
   - **Single compiler test toolchain (`std/wrela_dst/` + generic 5-opcode Rust hypervisor):** All
     typed AST generation, byte-shuttling control (`driver.Wrela`), choice-stream/Perses shrinking,
     fault injection, EMI mutation, coverage gating, and invariant checks live in `.Wrela`
     (`std/wrela_dst/`). Rust (`crates/wrela-runtime/src/dst_bridge.rs`, 60–80 LOC) is a generic
     5-opcode Wasmtime hypervisor (`CMD_LOAD`, `CMD_COPY`, `CMD_CALL`, `CMD_SHA256`, `CMD_DONE`)
     with zero DST/compiler logic.
   - **Archived Stage 0 Rust compiler (`archive/wrelac-stage0/`):** After M7, `crates/wrelac/` moves
     to `archive/wrelac-stage0/` (excluded from `[workspace]` in `Cargo.toml`) and stays in-repo
     strictly for reference and emergency bootstrap recovery.
3. **Mechanically enforced oracle & archive rules:**
   - **Never compile the locked oracle with the live compiler under test (mechanically enforced):**
     `std/wrela_spec/main.Wrela` may only be built via `wrelac oracle-rebuild` using audited
     Stage 0 `-O0` (pre-cutover) or frozen `std/wrela_spec/s2_dev_seed.wasm` with `mode = 0`
     (post-cutover). Startup re-derives `spec_oracle.wasm` in memory (~2 ms) and fails immediately
     on any bit mismatch; `s2_dev_seed.wasm` updates only through `wrelac seed-ratchet` (100k-seed
     Diverse Double-Compile soak), and CI rejects commits touching both `std/wrelac/` and
     `s2_dev_seed.wasm`.
   - **Never edit `std/wrela_spec/` casually:** Touch it only for deliberate language-spec changes,
     and refresh `SPEC.sha256` explicitly. Every new language feature must add both its semantics in
     `std/wrela_spec/` and its generator production in `std/wrela_dst/gen.Wrela`.
   - **Never delete `archive/wrelac-stage0/` and never develop new features in it:** Keep it intact
     as a read-only reference and emergency bootstrap fallback.
