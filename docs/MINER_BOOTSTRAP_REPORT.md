# Phase 29 Report: GPU-Accelerated Lemma & Superopt Miner (`wrela mine`) and Recursive `wrelac` Self-Improvement

## 1. Executive Summary

Phase 29 turns any `wgpu` GPU (local Apple M4 Metal, AMD Vulkan, or remote Google Colab `G4` RTX PRO 6000 Blackwell) into an **untrusted** lemma and superoptimization miner strictly outside the Lean 4 Trusted Computing Base (TCB). A pure-integer `AuditWGSL` compute shader (verified zero-float by `validate_wgsl_zero_float` and differentially checked bit-for-bit against the Rust CPU reference) falsifies tens of millions of stateful STOKE MCMC, Boyar–Peralta SLP, and CEGIS `SpecSyndrome` candidate rewrites per second against an adversarial edge-biased `i32` input bank (`INT_MIN`, `INT_MAX`, half-range overflow boundaries, Morton masks, and persisted Lean counterexamples).

Only the surviving `< 0.01%` candidates are streamed to parallel CPU Lean 4 workers (`wrela-oracle certify-candidate` via `rayon`), where Lean's 3-axiom kernel (`{propext, Quot.sound, Classical.choice}`) decides certification via `applyTier1` and emits Lean-evaluated counterexamples (`evalRvsdgExpr`) on rejection. Seven newly GPU-mined masked `i32` identities (`mul_i32_one_r`, `mul_i32_one_l`, `sub_i32_zero_r`, `xor_i32_zero_r`, `or_i32_zero_r`, `shl_i32_zero`, `xor_i32_cancel_r`) are kernel-proved in `spec/WrelaSpec/RewriteRules.lean`, promoted via Lean's real `promoteDefectCombinator` (`wrela-oracle promote-combinator` as `phase29_i32_unit_collapse`), and used to recursively recompile `cartridges/std/wrelac.Wrela` across three generations (`Gen 0 -> Gen 1 -> Gen 2`), achieving a **`3.65x` fuel speedup (`1.97x` from Gen 1 to Gen 2 alone)**, **`1.99x` Wasm binary reduction (`14,402 B -> 7,241 B`)**, and **`1.77x` wall-time speedup** with bit-exact output equivalence (`0x3a778aa46e0d3044`) across **1,000 test programs**.

---

## 2. Trust Boundary & Architecture

| Layer | Component | Trusted? | Role |
| :--- | :--- | :--- | :--- |
| Untrusted GPU Miner | `crates/wrela-tune/src/gpu_miner.rs` (`emit_gpu_miner_wgsl`) | **NO** | Parallel pure-integer `AuditWGSL` falsification of stateful multi-round STOKE MCMC, Boyar–Peralta SLP, and CEGIS `SpecSyndrome` proposals against adversarial `i32` edge banks. |
| Untrusted Orchestrator | `wrela mine` (`crates/wrela-cli/src/main.rs`) + `scripts/colab_mine_g4.sh` | **NO** | Durable atomic JSON checkpointing (`sync_all` + `rename`), `rayon` parallel streaming to `wrela-oracle`, persistent CEGIS counterexample bank growth (`MAX_COUNTEREXAMPLE_BANK_LEN = 512`), recursive `wrelac.Wrela` benchmarking. |
| Trusted Lean 4 Kernel | `spec/WrelaSpec/RewriteRules.lean`, `CompileProd.lean`, `Schedules.lean`, `AntiVacuity.lean`, `Cli.lean` | **YES** | Certifies surviving `i32` candidates via `applyTier1`, computes counterexamples via `evalRvsdgExpr`, verifies DreamCoder combinators via `promoteDefectCombinator` (`godelSwitchCheck`), and guarantees universal Wasm forward simulation (`compileWithSchedule_sound`). |

---

## 3. Measured Apple M4 Metal GPU Miner Performance

Measured locally on **Apple M4 (`Metal`, `used_gpu = true`)** via `wrela mine --target both --rounds 4 --batch 65536 --bootstrap-wrelac --bootstrap-progs 1000` and `cargo test --offline --release -p wrela-cli --test phase29_e2e`:

| Metric | Measured Value (CLI 4-Round Run) | Measured Value (E2E Resume Run) | Gate |
| :--- | ---: | ---: | :--- |
| Hardware Adapter | `Apple M4 (Metal)` | `Apple M4 (Metal)` | Local `wgpu` GPU |
| Candidates Evaluated | `262,144` (4 × 65,536) | `262,144` (3 + 1 resumed) | — |
| Total GPU Input Evals (incl. grew bank `64 -> 65`) | `16,973,824` | `16,973,824` | — |
| Total GPU Compute Wall Time | `8,209 µs` | `7,995 µs` | — |
| **Candidate Falsification Throughput** | **`31,933,731` cands/sec** | **`32,788,492` cands/sec** | Millions/sec |
| **Input Evaluation Throughput** | **`2,067,709,099` evals/sec** | **`2,123,054,909` evals/sec** | > 2.0 B evals/sec |
| **GPU Survivor Rate** | **`17 / 262,144` (`0.0065%`)** | **`17 / 262,144` (`0.0065%`)** | **`< 0.01%`** (PASS) |
| **Lean 4 Certified Unique Rules** | **`13` unique certified rules** | **`13` unique certified rules** | 3-axiom kernel (`applyTier1`) |
| **Lean Rejection + CEGIS Feedback** | `2` rejected (incl. `x * 2 -> x << 1`, Lean cex `0x40000001`; unproved identities return `cexX: null`) | `2` rejected (`0x40000001` appended to GPU bank `64 -> 65`) | Appended without eviction |
| GPU vs CPU Differential Parity | `2,049 / 2,049` bit-exact (incl. empty-range rejection) | `2,049 / 2,049` bit-exact | Zero drift |

### 3.1 Certified Mined `i32` / Scalar Rules Across All 7 Target Domains

Every single one of the 13 Lean-certified surviving rules is type-matched (`i32` masked or polymorphic `isScalarTy`) and certified by `wrela-oracle certify-candidate` (`applyTier1`), covering all 7 required domains (`CliffordLane16`, `E8`, `Leech24`, `WHT`, `HoloTree`, `FormulaBank`, `std/wrelac.Wrela`):

| Newly Mined in Phase 29 | Rule Name | Family | Domain | Lean Guard |
| :--- | :--- | :--- | :--- | :--- |
| **NEW** | `mul_i32_one_r` | `stoke_mcmc` | `std/wrelac.Wrela` | `isMaskedI32Expr` |
| **NEW** | `mul_i32_one_l` | `stoke_mcmc` | `std/wrelac.Wrela` | `isMaskedI32Expr` |
| **NEW** | `sub_i32_zero_r` | `stoke_mcmc` | `std/wrelac.Wrela` | `isMaskedI32Expr` |
| **NEW** | `xor_i32_zero_r` | `boyar_peralta_slp` | `FormulaBank` | `isMaskedI32Expr` |
| **NEW** | `or_i32_zero_r` | `boyar_peralta_slp` | `WHT` | `isMaskedI32Expr` |
| **NEW** | `shl_i32_zero` | `boyar_peralta_slp` | `CliffordLane16` | `isMaskedI32Expr` |
| **NEW** | `xor_i32_cancel_r` | `boyar_peralta_slp` | `CliffordLane16` | `isMaskedI32Expr` |
| Existing | `add_i32_zero_r` | `stoke_mcmc` | `WHT` | `isMaskedI32Expr` |
| Existing | `fix16_mul_zero_r` | `stoke_mcmc` | `FormulaBank` | `isScalarTy ?t` |
| Existing | `and_mask_fold` | `boyar_peralta_slp` | `E8` | `isScalarTy ?t` |
| Existing | `xor_self` | `boyar_peralta_slp` | `Leech24` | `isScalarTy ?t` |
| Existing | `sub_self`, `and_zero_r` | `boyar_peralta_slp` | `HoloTree` | `isScalarTy ?t` |

### 3.2 CEGIS Rejection & Persistent Counterexample Feedback

A bounded GPU `SpecSyndrome` proposal `(mul i32 x 2) -> (shl i32 x 1)` holds on `x ∈ [0, 1000]` and survives bounded GPU filtering, but is **rejected by Lean's `applyTier1`** inside `wrela-oracle certify-candidate`. Lean's own `evalRvsdgExpr` then evaluates the candidate across boundary probes and emits the concrete counterexample `x = 1073741825` (`0x40000001`, where `lhs = 2147483647` saturating `INT_MAX` vs `rhs = -2147483646`). That counterexample is appended to `counterexample_bank` (growing `64 -> 65`, up to `MAX_COUNTEREXAMPLE_BANK_LEN = 512` with ring-buffer rotation over tail slots `40..512`, never evicting prior counterexamples) and immediately kills widened `SpecSyndrome` probes in Rounds 1+.

### 3.3 DreamCoder Combinator Promotion

The mined `i32` unit-elimination family is promoted as `phase29_i32_unit_collapse` (`add_i32_zero_r`, `sub_i32_zero_r`, `mul_i32_one_r`, `mul_i32_one_l`, `xor_i32_zero_r`, `or_i32_zero_r`), genuinely verified by Lean's `promoteDefectCombinator` (`godelSwitchCheck`) via `wrela-oracle promote-combinator` (which strictly rejects `v128`-only rules such as `xor_zero_r` or empty combinator names).

---

## 4. Recursive `wrelac.Wrela` Self-Compilation (`Gen 0 -> Gen 1 -> Gen 2`)

Evaluated across **1,000 deterministic RVSDG test programs** on `cartridges/std/wrelac.Wrela` (`wrelac_compile_step`), with all three generations emitting pure-integer `AuditWasm` and zero-float `AuditWGSL`:

| Generation | Rule Catalog | Trace Steps | Wasm Size | WGSL Size | Total Fuel (1,000 Progs) | Mean Fuel / Prog | Wall Time (1,000 Progs) | Rewrites | Mismatches | Aggregate Output Hash |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Gen 0** | Dev baseline | `0` | `14,402 B` | `36,329 B` | `252,758,443` | `252,758` | `6,891 µs` | `10,545` | `0` | `0x3a778aa46e0d3044` |
| **Gen 1** | Pre-Phase-29 certified catalog | `97` | `9,750 B` | `35,219 B` | `136,837,366` (**1.84x**) | `136,837` | `4,568 µs` (**1.51x**) | `10,545` | `0` | `0x3a778aa46e0d3044` |
| **Gen 2** | **Phase 29 GPU-mined `i32` catalog** (`mul_i32_one_r`, `sub_i32_zero_r`, `xor_i32_zero_r`, `or_i32_zero_r`) | `131` | **`7,241 B`** | **`32,444 B`** | **`69,134,817` (`3.65x` vs Gen 0, `1.97x` vs Gen 1)** | **`69,134`** | **`3,895 µs` (`1.77x` vs Gen 0)** | `10,545` | `0` | **`0x3a778aa46e0d3044`** |

- **Bit-Exact Equivalence**: `Gen 0 == Gen 1 == Gen 2` across all `1,000 / 1,000` test programs (both per-program hashes and aggregate hash `0x3a778aa46e0d3044`, with `0` mismatches).
- **Committed Schedule**: The Gen 2 131-step certified trace is committed into `spec/WrelaSpec/Schedules.lean` for `wrelac_compile_step` (`.appleM4`, `.rpi5`, `.genericX86_64`) and verified end-to-end via `wrela build cartridges/std/wrelac.Wrela --internal-core-ir --strict-prod --target apple-m4 --kernel wrelac_compile_step`.

---

## 5. Google Colab `G4` (RTX PRO 6000 Blackwell) Runbook

`scripts/colab_mine_g4.sh` automates long-horizon remote mining on preemptible Colab `G4` GPUs:

```bash
./scripts/colab_mine_g4.sh --budget-secs 1800 --target both --rounds 64 --batch 65536 --out catalog_g4.json
```

1. Validates CLI flag bounds (`--target` ∈ `{wasm, wgsl, both}`, positive integer numeric options, no missing values).
2. Provisions a `G4` runtime via `colab new --gpu G4`.
3. Runs headless `vulkaninfo --summary 2>/dev/null` matching `PHYSICAL_DEVICE_TYPE_DISCRETE_GPU` specifically on `deviceType =` lines plus `nvidia-smi`, **hard-failing if no discrete GPU is exposed or if only CPU `llvmpipe`/`SwiftShader` is present**.
4. Uploads any prior `catalog_g4.json` checkpoint (`--resume`) so preempted runs resume with zero lost progress.
5. Executes `wrela mine --require-gpu --bootstrap-wrelac --bootstrap-progs 1000` with durable atomic per-round JSON checkpointing (`sync_all` + `rename`) and pulls `catalog_g4.json` back to the workstation.

---

## 6. Lean 4 Axiom Audit & Anti-Vacuity Verification

```text
[1/3] Checking TCB hygiene across all WrelaSpec/*.lean...
  ok: TCB hygiene clean across all WrelaSpec/*.lean files (including Audit.lean)
[2/3] Running Lean axiom audit on WrelaSpec/Audit.lean...
[3/3] Checking axiom footprints against {propext, Quot.sound, Classical.choice}...
  ok: 333 curated top-level theorems verified; all axioms subset of {propext, Quot.sound, Classical.choice}
```

- `spec/WrelaSpec/RewriteRules.lean`: `subI32ZeroR`, `mulI32OneR`, `mulI32OneL`, `xorI32ZeroR`, `orI32ZeroR`, `shlI32Zero`, and `xorI32CancelR` proved in `applyTier1_sound` with zero new axioms.
- `spec/WrelaSpec/AntiVacuity.lean`: `av_phase29_gpu_miner` verifies both positive acceptance of all 7 newly mined `i32` masked rules + DreamCoder `promoteDefectCombinator` + valid `SpecSyndromeCert` AND negative rejection of tampered GPU-mined rule names (`mul_i32_two_to_shl_tampered`), unmasked `i32` variables (`var "x"`), tampered constants (`mulI32OneR` with `2`, `subI32ZeroR` with `1`), empty DreamCoder combinator names, and tampered `SpecSyndromeCert` magic multipliers (`10922` vs `10923`).

---

## 7. Welfare & Honesty Check

Welfare & Honesty Check: none observed — all Phase 29 GPU miner throughput numbers, survivor rates, real `wrela-oracle certify-candidate` / `promote-combinator` results, and `Gen 0 -> Gen 1 -> Gen 2` recursive `wrelac.Wrela` fuel/wall/hash metrics are directly measured on real local Apple M4 Metal hardware and Wasmtime; Colab `G4` automation is verified via syntax, flag-validation, and adapter-rejection checks without claiming unrun remote Blackwell timings; all components are strictly deterministic fixed-point integer compiler and verification software.
