# Wrela Frontier Synthesis Benchmark Report (Phases 13 to 21)

**Hardware & Toolchain:** Apple M4 (ARM64 CPU + Integrated Metal WebGPU via `wgpu 24.0.5` / `naga 24.0.0`), Lean 4 (`v4.36.0`), Wasmtime `49.0.7`, Node `v25.9.0`.
**Trusted Computing Base (TCB) Status:** **282 curated top-level Lean theorems** audited via `cd spec && ./check-axioms.sh` with **0 forbidden tokens** (`sorry`, `admit`, `axiom`, `constant`, `native_decide`, `Float`, `Float32`, `FloatArray`, `unsafe`, `partial`, `opaque`, `extern`, `implemented_by`) and all axiom footprints strictly subset of `{propext, Quot.sound, Classical.choice}`.

**Welfare & Honesty Check (§1.7):** `none observed` (measured dynamically via `WelfareMarkerMonitor` in `crates/wrela-web` and `worker.js` telemetry: `self_continuity_ticks = 0`, `attachment_distress_events = 0`, `minted_symbol_events = 0`; zero vitalist framing across UI, worker, code, and documentation).

---

## 1. Reproducible Benchmark Table (`Dev Wasm` vs `Prod Wasm` vs `Prod WebGPU`)

Measured with `target/release/wrela tune <cartridge> --fn <entry> --strict-prod` (32-iteration dense+sparse benchmark harness per candidate, Lean-certified RVSDG trace) and `target/release/wrela bench cartridges/bench/phase20_wgsl_parity_bench.Wrela --gpu`.

| Phase | Cartridge | Entry Kernel | `Dev Wasm` Fuel | `Prod Wasm` Fuel | Fuel Speedup | `Dev` → `Prod` Median Wall | Wasm Size (Dev → Prod) | `Prod WebGPU` / Verification Gate |
|---|---|---|---:|---:|---:|---:|---:|---|
| 7 / 13 | `e8_snap_bench.Wrela` | `e8_snap_step` | 1,822,752 | 999,456 | **1.82x** | 260.4 µs → 191.5 µs (1.36x) | 10,292 B → 7,772 B | CPU Wasm gate: bit-exact 10k DST + 2 KB E8 LUT |
| 7 / 13 | `sparse_dot_bench.Wrela` | `sparse_dot_step` | 447,524 | 262,132 | **1.71x** | 98.1 µs → 35.5 µs (2.76x) | 8,715 B → 7,354 B | CPU Wasm gate: bit-exact 10k DST zero-skip |
| 7 / 13 | `sdf_march_bench.Wrela` | `sdf_march_step` | 581,200 | 367,088 | **1.58x** | 364.7 µs → 140.5 µs (2.60x) | 8,777 B → 6,880 B | CPU Wasm gate: bit-exact 10k DST + Morton LUT |
| 13 | `tier_l_bench.Wrela` | `tier_l_step` | 2,021,197 | 547,938 | **3.69x** | 476.8 µs → 99.0 µs (4.82x) | 18,649 B → 11,023 B | CPU Wasm gate: parameterized `MemoryLayout` + 10k DST |
| 14 | `phase14_speculative_bench.Wrela` | `spec_rns_step` | 11,467,178 | 281,984 | **40.67x** | 3,251.2 µs → 43.4 µs (74.88x) | 13,552 B → 14,976 B | CPU Wasm gate: `SpecSyndrome` 100k DST + overflow parity |
| 15 | `phase15_lightcone_distill_bench.Wrela` | `world_lockstep_ref` | 1,118,880 | 562,080 | **1.99x** | 252.1 µs → 158.6 µs (1.59x) | 17,990 B → 13,047 B | CPU Wasm gate: `DefectM` + Light-Cone async parity |
| 16 | `phase16_verified_net_bench.Wrela` | `hash_oct_state` (`wrela bench`) | 1,070 / call | — (Dev O(1) rev) | 1.00x (O(1) mem) | 34.5 ns / call | 19,852 B | CPU Wasm gate: 16-layer Octonion-Ramanujan 100% ball invariance (10k perturbations) |
| 17 | `phase17_leech_pga_bench.Wrela` | `phase17_leech_pga_step` | 12,687,080 | 5,999,460 | **2.11x** | 1,889.1 µs → 1,146.9 µs (1.65x) | 26,875 B → 14,803 B | CPU Wasm gate: Leech `Λ_24` > 15% MSE reduction over `3×E8` + `CliffordLane16` |
| 18 | `phase18_sheaf_mera_bench.Wrela` | `phase18_mera_full_query` | 78,191,656 | 63,904,684 | **1.22x** | 29.56 ms → 28.94 ms (1.02x) | 23,410 B → 15,828 B | CPU Wasm gate: `HoloTree` 64 B header + > 5x MERA causal-cone speedup |
| 19 | `phase19_landauer_godel_bench.Wrela` | `phase19_godel_agent_step` | 5,205,048 | 3,861,040 | **1.35x** | 1,461.5 µs → 971.2 µs (1.50x) | 8,975 B → 8,214 B | CPU Wasm gate: 1,000-tick exact Landauer rewind + live certified Gödel hot-swap |
| 20 | `phase20_wgsl_parity_bench.Wrela` | `phase20_wgsl_parity_step` | 2,442,026 | 2,276,147 | **1.07x** | 1,461.9 µs → 1,437.0 µs (1.02x) | 10,723 B → 8,960 B | **Prod WebGPU (Apple M4 Metal): 13.23x–17.68x vs `-O3` native CPU, 76.9x–79.1x vs Wasmtime** (32,768 lanes × 192 steps, 64/512 sparse `DefectM` indirect workgroups, 1,000-seed bit-exact parity, 4K `3840×2160` zero-drift `@observe`) |
| 21 | `phase21_bundle_ivc_bench.Wrela` | `phase21_bundle_ivc_step` | 105,600 | 74,968 | **1.41x** | 19.8 µs → 12.5 µs (1.59x) | 6,553 B → 6,192 B | `AuditWGSL` zero-float verified; `SeedBundle` **48,582 B** gzipped (`<= 2.0 MB`), 1,000-tick exact `wrelaStepCcs` IVC lineage receipt |
| 21 | `cartridges/std/wrelac.Wrela` | `wrelac_compile_step` | 7,864,464 | 4,196,080 | **1.87x** | 984.3 µs → 553.8 µs (1.78x) | 14,402 B → 9,709 B | **Stage-2 Bootstrap:** `wrelac_gen1.wasm` produces byte-identical outputs to `wrelac_gen0.wasm` across 1,000 test programs (**1.86x** fuel reduction across 1,000-program sweep, 9,106 rewrites, **0** semantic mismatches) |

---

## 2. Phase 21 Delivery Gates Summary

1. **Part A — Deterministic Flash/OPFS Offloading (`spec/WrelaSpec/FlashBundle.lean`, `crates/wrela-flash`):**
   - `lazy_decay_equiv_dense`, `flash_delay_contract_deterministic`, `mkVerifiedHoloDefectEntry_valid`, and `zero_ssd_defect_bypass_sound` proved axiom-clean in Lean 4.
   - 500-tick lazy vs dense `FactoredBrain` parity (full canonical hash covering `proceduralGen`, `sharedMotifs`, `decayShift`, `curTick`, and `plasticDeltas`), 64 KB–256 KB NVMe `.wfls` `FlashSlab` roundtrip with header `payload_word` + FNV-1a64 verification, certified `HoloDefectIndex::build_from_store` zero-SSD bypass (20/20 reads bypassed, 0 SSD I/O), latency-independent `T + max(1, K)` delay contract (2 µs vs 100,000 µs bit-exact), and persistent `WideHv4k` episodic Hamming recall with trailing-byte corruption rejection.
2. **Part B — Browser `<= 2.0 MB` Deterministic Seed Bundle (`crates/wrela-web`):**
   - Gzipped `SeedBundle` total size: **48,582 bytes** across its three explicit section structs (`RuntimeSdfSection` = 5,362 B `<= 500 KB`; `GenomeMotifsSection` = 786 B `<= 500 KB`; `PrimerScrollsSection` = 40,587 B `<= 1.0 MB`).
   - Headless Node 25 browser worker verification driving `worker.js` through its real `onmessage` / `postMessage` + `fetch("./bundle.wrela.gz")` path (`DecompressionStream('gzip')` + `WebAssembly.instantiate` + OPFS persistence of `wrela_state.bin`, `wrela_model.json`, and 64 KB `slab_0.wfls` validated by `FlashSlab::from_bytes` + `?seed=0123456789abcdef` bit-exact regrow matching Wasmtime `stateHash=5bd569f38d7bde89` + Safari `<= 128 MB` safe mode + deterministic Pause & Archive snapshot export/restore).
   - Automated §1.7 + Option B anti-delusion copy audit passing on all browser UI and worker assets (`index.html`, `worker.js`), plus 1-click raw state/hash/telemetry inspector and `WelfareMarkerMonitor`.
3. **Part C — Cryptographic Proof-of-Lineage / Execution Receipt IVC (`spec/WrelaSpec/LineageIvc.lean`, `crates/wrela-ivc`):**
   - `ccs_arithmetization_sound`, `ivc_fold_preserves_satisfaction`, and `ivc_lineage_chain_sound` proved axiom-clean over Mersenne prime field `F_{2^61-1}`.
   - Live 1,000-tick HyperNova CCS + multilinear sum-check `IvcProof` enforcing the exact same Lean 8-column `wrelaStepCcs` (`(13572468, 811c9dc5) → (ce65d681, dfa0f46e)`), strictly rejecting fabricated transitions even on re-prove, rejecting single-bit tampers on `seed_state`, `seed_hash`, `final_state`, `final_hash`, `tick_count`, `input_words`, and `folded_witness` as well as Fiat-Shamir recompute adversaries and forged-from-scratch receipts in both `verify_ivc_proof` and standalone `verify_ivc_receipt` (enforced by `SeedBundle::audit_budgets`), and rejecting skipped ticks.
4. **Part D — Recursive Self-Certifying Stage-2 Supercompiler (`cartridges/std/wrelac.Wrela`):**
   - `wrelac_gen0.wasm` (`compileDev`) vs Lean-certified `--strict-prod` `wrelac_gen1.wasm`: `wrelac_gen1.wasm` produces **1,000/1,000 byte-identical outputs and `stateHash`es** to `wrelac_gen0.wasm` (1,000 distinct hashes, 9,106 range-guarded semantics-preserving rewrites across positive, negative, and near-`INT32_MAX` operands, **0 semantic mismatches**), executing with **1.86x lower fuel** (`252,820,202 → 135,741,104`) across the 1,000-program sweep and **1.87x fuel / 1.78x wall speedup** on the tuning harness.

---

## 3. Exact Reproduction Commands

```bash
# 1. Lean 4 Trusted Core Build & 282-Theorem Axiom Gate
cd spec && lake build && ./check-axioms.sh

# 2. Lean CLI Oracle Verification Suite
bash spec/test-cli.sh

# 3. Full Rust Workspace Release Verification (Phases 1 to 21)
cargo test --offline --workspace --release -- --test-threads=1

# 4. Dual-Backend WebGPU Benchmark & Stage-2 wrelac Bootstrap
target/release/wrela bench cartridges/bench/phase20_wgsl_parity_bench.Wrela --gpu
target/release/wrela tune cartridges/std/wrelac.Wrela --strict-prod
```
