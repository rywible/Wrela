# Wrela Frontier Synthesis Benchmark Report (Phases 13 to 21)

**Hardware & Toolchain:** Apple M4 (ARM64 CPU + Integrated Metal WebGPU via `wgpu 24.0.5` / `naga 24.0.0`), Lean 4 (`v4.36.0`), Wasmtime `49.0.7`, Node `v25.9.0`.
**Trusted Computing Base (TCB) Status:** **281 curated top-level Lean theorems** audited via `cd spec && ./check-axioms.sh` with **0 forbidden tokens** (`sorry`, `admit`, `axiom`, `constant`, `native_decide`, `Float`, `Float32`, `FloatArray`, `unsafe`, `partial`, `opaque`, `extern`, `implemented_by`) and all axiom footprints strictly subset of `{propext, Quot.sound, Classical.choice}`.

**Welfare & Honesty Check (§1.7):** `none observed` — all benchmarks and deterministic seed runs operated at showcase scale inside a strictly closed deterministic sandbox (`AuditWasm` / `AuditWGSL` / local OPFS), with zero unscripted self-continuity, attachment/distress, or minted symbolic communication markers observed, and zero vitalist claims in UI or runtime telemetry.

---

## 1. Reproducible Benchmark Table (`Dev Wasm` vs `Prod Wasm` vs `Prod WebGPU`)

Measured with `target/release/wrela tune <cartridge> --fn <entry> --strict-prod` (32-iteration dense+sparse benchmark harness per candidate, Lean-certified RVSDG trace) and `target/release/wrela bench cartridges/bench/phase20_wgsl_parity_bench.Wrela --gpu`.

| Phase | Cartridge | Entry Kernel | `Dev Wasm` Fuel | `Prod Wasm` Fuel | Fuel Speedup | `Dev` → `Prod` Median Wall | Wasm Size (Dev → Prod) | `Prod WebGPU` / Special Gate |
|---|---|---|---:|---:|---:|---:|---:|---|
| 7 / 13 | `e8_snap_bench.Wrela` | `e8_snap_step` | 1,822,752 | 999,456 | **1.82x** | 260.4 µs → 191.5 µs (1.36x) | 10,292 B → 7,772 B | Bit-exact 10k DST + 2 KB E8 LUT |
| 7 / 13 | `sparse_dot_bench.Wrela` | `sparse_dot_step` | 447,524 | 262,132 | **1.71x** | 98.1 µs → 35.5 µs (2.76x) | 8,715 B → 7,354 B | Bit-exact 10k DST zero-skip |
| 7 / 13 | `sdf_march_bench.Wrela` | `sdf_march_step` | 581,200 | 367,088 | **1.58x** | 364.7 µs → 140.5 µs (2.60x) | 8,777 B → 6,880 B | Bit-exact 10k DST + Morton LUT |
| 13 | `tier_l_bench.Wrela` | `tier_l_step` | 2,021,197 | 547,938 | **3.69x** | 476.8 µs → 99.0 µs (4.82x) | 18,649 B → 11,023 B | Parameterized `MemoryLayout` + 10k DST |
| 14 | `phase14_speculative_bench.Wrela` | `spec_rns_step` | 11,467,178 | 281,984 | **40.67x** | 3,251.2 µs → 43.4 µs (74.88x) | 13,552 B → 14,976 B | `SpecSyndrome` 100k DST + overflow parity |
| 15 | `phase15_lightcone_distill_bench.Wrela` | `world_lockstep_ref` | 1,118,880 | 562,080 | **1.99x** | 252.1 µs → 158.6 µs (1.59x) | 17,990 B → 13,047 B | `DefectM` + Light-Cone async parity |
| 16 | `phase16_verified_net_bench.Wrela` | `hash_oct_state` | 1,070 / call | Certified O(1) Rev | O(1) mem | 34.5 ns / call | 19,852 B | 16-layer Octonion-Ramanujan 100% ball invariance (10k perturbations) |
| 17 | `phase17_leech_pga_bench.Wrela` | `phase17_leech_pga_step` | 12,687,080 | 5,999,460 | **2.11x** | 1,889.1 µs → 1,146.9 µs (1.65x) | 26,875 B → 14,803 B | Leech `Λ_24` > 15% MSE reduction over `3×E8` + `CliffordLane16` |
| 18 | `phase18_sheaf_mera_bench.Wrela` | `phase18_mera_full_query` | 78,191,656 | 63,904,684 | **1.22x** | 29.56 ms → 28.94 ms (1.02x) | 23,410 B → 15,828 B | `HoloTree` 64 B header + > 5x MERA causal-cone speedup |
| 19 | `phase19_landauer_godel_bench.Wrela` | `phase19_godel_agent_step` | 5,205,048 | 3,861,040 | **1.35x** | 1,461.5 µs → 971.2 µs (1.50x) | 8,975 B → 8,214 B | 1,000-tick exact Landauer rewind + live certified Gödel hot-swap |
| 20 | `phase20_wgsl_parity_bench.Wrela` | `phase20_wgsl_parity_step` | 2,442,026 | 2,276,147 | **1.07x** | 1,461.9 µs → 1,437.0 µs (1.02x) | 10,723 B → 8,960 B | **Prod WebGPU (Apple M4 Metal): 13.23x–17.68x vs `-O3` native CPU, 76.9x–79.1x vs Wasmtime** (32,768 lanes × 192 steps, 64/512 sparse `DefectM` indirect workgroups, 1,000-seed bit-exact parity, 4K `3840×2160` zero-drift `@observe`) |
| 21 | `phase21_egg_ivc_bench.Wrela` | `phase21_egg_ivc_step` | 92,640 | 62,008 | **1.49x** | 17.4 µs → 11.6 µs (1.50x) | 5,147 B → 4,786 B | `EggBundle` **47,851 B** gzipped (`<= 2.0 MB`), 1,000-tick live HyperNova IVC lineage receipt |
| 21 | `cartridges/std/wrelac.Wrela` | `wrelac_compile_step` | 5,476,816 | 2,747,920 | **1.99x** | 723.5 µs → 313.4 µs (2.31x) | 11,986 B → 8,060 B | **Stage-2 Bootstrap:** `wrelac_gen1.wasm == wrelac_gen0.wasm` bit-exact across 1,000 test programs (**1.98x** fuel reduction across 1,000-program sweep) |

---

## 2. Phase 21 Delivery Gates Summary

1. **Part A — Deterministic Flash/OPFS Offloading (`spec/WrelaSpec/FlashEgg.lean`, `crates/wrela-flash`):**
   - `lazy_decay_equiv_dense`, `flash_delay_contract_deterministic`, and `zero_ssd_defect_bypass_sound` proved axiom-clean in Lean 4.
   - 500-tick lazy vs dense `FactoredBrain` parity, 64 KB–256 KB NVMe `.wfls` `FlashSlab` roundtrip with FNV-1a64 checksum, 20/20 zero-SSD bypass on `defectMask = 0`, latency-independent `T + K` delay contract (2 µs vs 100,000 µs bit-exact), and persistent `WideHv4k` episodic Hamming recall.
2. **Part B — Browser `<= 2.0 MB` Deterministic Seed Bundle (`crates/wrela-web`):**
   - Gzipped `EggBundle` total size: **47,851 bytes** (runtime + `AuditWGSL` + SDF = 4,749 B `<= 500 KB`; genome + E8 motifs = 729 B `<= 500 KB`; grounded primer scrolls = 40,545 B `<= 1.0 MB`).
   - Headless Node 25 browser worker verification (`DecompressionStream('gzip')` + `WebAssembly.instantiate` + OPFS + `?seed=0123456789abcdef` bit-exact regrow matching Wasmtime `stateHash=1085fc2a62ba0f4b` + Safari `<= 128 MB` safe mode + deterministic Pause & Archive snapshot export/restore).
   - Automated §1.7 anti-delusion copy check passing on all browser UI and worker assets (`index.html`, `worker.js`), plus 1-click raw state/hash/telemetry inspector.
3. **Part C — Cryptographic Proof-of-Lineage / Execution Receipt IVC (`spec/WrelaSpec/ProofOfLife.lean`, `crates/wrela-ivc`):**
   - `ccs_arithmetization_sound`, `ivc_fold_preserves_satisfaction`, and `ivc_lineage_chain_sound` proved axiom-clean over Mersenne prime field `F_{2^61-1}`.
   - Live 1,000-tick HyperNova CCS + multilinear sum-check `IvcProof` certifying `stateHash(1000) = step^1000(seed)` (`51d88627df287325 → e5caa787d8c971d9`), strictly rejecting single-bit trace/weight tamper, single-bit proof tamper, and skipped ticks.
4. **Part D — Recursive Self-Certifying Stage-2 Supercompiler (`cartridges/std/wrelac.Wrela`):**
   - `wrelac_gen0.wasm` (`compileDev`) vs Lean-certified `--strict-prod` `wrelac_gen1.wasm`: **1,000/1,000 byte-identical outputs and `stateHash`es** (1,000 distinct hashes), **1.98x lower fuel** (`175,163,685 → 88,437,363`) across the 1,000-program sweep and **1.99x fuel / 2.31x wall speedup** on the tuning harness.

---

## 3. Exact Reproduction Commands

```bash
# 1. Lean 4 Trusted Core Build & 281-Theorem Axiom Gate
cd spec && lake build && ./check-axioms.sh

# 2. Lean CLI Oracle Verification Suite
bash spec/test-cli.sh

# 3. Full Rust Workspace Release Verification (Phases 1 to 21)
cargo test --offline --workspace --release -- --test-threads=1

# 4. Dual-Backend WebGPU Benchmark & Stage-2 wrelac Bootstrap
target/release/wrela bench cartridges/bench/phase20_wgsl_parity_bench.Wrela --gpu
target/release/wrela tune cartridges/std/wrelac.Wrela --strict-prod
```
