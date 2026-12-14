# Wrela 2.0 Phases 30–32 Verification & Benchmark Report

**Hardware / Toolchain Environment:** Apple M4 (macOS arm64, Metal WebGPU), Lean 4 `v4.36.0`, Rust (`cargo --offline --release`), Wasmtime JIT (`wrela-host`), `naga` + `wgpu` (`wrela-gpu`).

---

## 1. Formal Verification & TCB Summary (`spec/WrelaSpec/Audit.lean`)

Every audited theorem in `spec/WrelaSpec/Audit.lean` is checked automatically by `cd spec && lake build && ./check-axioms.sh`:

| Roadmap Stage | Audited Theorems | Key Lean Modules Added / Extended | Axiom Footprint |
|---|---:|---|---|
| Phases 1–29 (Baseline) | 332 | CoreAST, RVSDG, AuditWasm, AuditWGSL, DeclAST–DeclAudit, FormulaBank, AntiVacuity | `⊆ {propext, Quot.sound, Classical.choice}` |
| Phase 30 | 21 | `DeclAbi.lean`, `DeclWgslPar.lean`, `DeclPolyTile.lean`, `DeclSimd.lean` | `⊆ {propext, Quot.sound, Classical.choice}` |
| Phase 31 | 19 | `DeclVerify.lean`, `DeclAD.lean` | `⊆ {propext, Quot.sound, Classical.choice}` |
| Phase 32 | 2 | `EndToEndSound.lean` (`wrela_end_to_end_sound`, `phase32_end_to_end_witness`) | `⊆ {propext, Quot.sound, Classical.choice}` |
| **Total Audited Theorems** | **374** | **All `spec/WrelaSpec/*.lean` modules** | **`⊆ {propext, Quot.sound, Classical.choice}`** |

**TCB Hygiene Verification (`./check-axioms.sh`):**
- Zero `sorry`, `admit`, `axiom`, `constant`, `native_decide`, `Float`, `Float32`, `FloatArray`, `unsafe`, `partial`, `opaque`, `extern`, or `implemented_by` anywhere in `spec/WrelaSpec/*.lean` (including `Audit.lean`).
- Phase 32 C-FFI bindings (`@[export]`) live strictly **outside** `spec/WrelaSpec/` in `spec/WrelaFfi.lean` + `spec/ffi/wrela_ffi_shim.c`.
- Rust (`crates/wrela-tune`, `crates/wrela-cli`, `crates/wrela-host`, `crates/wrela-gpu`) remains 100% syntax-blind and semantics-blind on `.Wrela` source.

---

## 2. Phase 30: Rich-Type SoA ABI, Parallel `@workgroup_size(256)` WGSL, Polyhedral SRAM Tiling, & `v128` SIMD

### 2.1 Multi-Word Rich-Type SoA ABI (`DeclAbi.lean`)
- Verified 64-byte alignment, segment bounds (`state`, `input`, `output`), pairwise disjointness, and lossless round-trips for `vec3<fix16>` (3 contiguous 2-byte lanes), `record`, compound `enum` (tag + exact max-payload column), and `hv4k` (512-byte slice) across `SimWorld.Wrela`, all 11 `cartridges/bench_v2/` worlds, and **250 random rich-type worlds**.

### 2.2 Parallel `@workgroup_size(256)` Multi-Dispatch & `K`-Step Polyhedral `var<workgroup>` GPU Speedups (Apple M4 Metal)

| Benchmark Workload (Apple M4 Metal) | Configuration | Baseline Time | Parallel / Tiled Time | Speedup | Parity (`stateHash`) |
|---|---|---:|---:|---:|---|
| 2048-edge conserving `forEdgeFlux` + two-level on-GPU `treeReduce` (`init=100`) | `@workgroup_size(256)`, `card=10/256/300` (`add`/`xor`/`min`) | — | 2,188 µs | — | Bit-exact (`conservedSum+100=33997547`) |
| 64×64×64 (`262,144`-cell) 3D stencil, 12 ticks | 1-thread `@workgroup_size(1)` vs `8×8×8` `K=2` `var<workgroup>` (`13,824 B ≤ 16 KB` SRAM, `wgs=(8,8,8)`) | 571,701 µs (`1t`) / 1,607 µs (`untiled256`) | **1,540 µs** (`polyTiled`) | **371.2×** vs 1-thread (1.04× vs untiled256) | Bit-exact (`0xef8580b1d4df229c`) |
| 4M-cell (32 MB DRAM) 1D stencil, 16 ticks | Untiled `@workgroup_size(256)` vs `1024×1×1` `K=8` `var<workgroup>` (`8,320 B ≤ 16 KB` SRAM) | 7,664 µs (`untiled256`) | **4,546 µs** (`polyTiled`) | **1.69×** VRAM-BW speedup | Bit-exact (`0x88f28045395010a3`) |

- Negative rejections verified: under-sized halo (`halo < K * r`), overlapping output tiles, `> 16 KB` SRAM footprint, `> 8` storage buffers, non-associative `.sub` reduction, shift `>= 32`, and mismatched `--source` program grid.

### 2.3 Certified `v128` SIMD Auto-Vectorization (`DeclSimd.lean`, Wasmtime Fuel Reduction)

| Lane Width | Operation | Cardinality `N` | Scalar Fuel | `v128` SIMD Fuel | Fuel Speedup | Parity (`stateHash`) |
|---|---|---:|---:|---:|---:|---|
| `i32x4` | `add-const` | 13 (unaligned) | 255 | 88 | **2.90×** | Bit-exact (`0x466be1c29e976064`) |
| `i32x4` | `add-src` | 1,027 (unaligned) | 22,602 | 5,710 | **3.96×** | Bit-exact (`0xa40947e67d0beea9`) |
| `i32x4` | `xor-const` | 4,096 | 77,832 | 19,468 | **4.00×** | Bit-exact (`0xefb4395402ba2499`) |
| `i16x8` | `add-const` | 13 (unaligned) | 255 | 126 | **2.02×** | Bit-exact (`0x3ed4d6a16a11f98e`) |
| `i16x8` | `add-src` | 1,027 (unaligned) | 22,602 | 2,894 | **7.81×** | Bit-exact (`0x3c7ee63fdd93cc47`) |
| `i16x8` | `xor-const` | 4,096 | 77,832 | 9,740 | **7.99×** | Bit-exact (`0xb113683d3e6335ef`) |
| `i8x16` | `add-src` | 1,027 (unaligned) | 22,602 | 1,486 | **15.21×** | Bit-exact (`0xddebad8b2d4daf78`) |
| `i8x16` | `xor-src` | 4,096 | 90,120 | 5,644 | **15.97×** | Bit-exact (`0xb291f8203923a7cc`) |

- Negative rejection verified: overlapping `dstOff = 68, srcOff = 64` strictly rejected by `emitSimdAuditPair`.

---

## 3. Phase 31: Compile-Time Inductive `law` Proofs (`DeclVerify.lean`) & $O(1)$-Memory Reversible AD (`DeclAD.lean`)

### 3.1 Statically Discharged `law` Proofs (`wrela prove`)

| Cartridge | Total Laws | Statically Discharged (`PROVED ∀ t ∈ ℕ`) | Certificate Families Verified by Lean Kernel |
|---|---:|---:|---|
| `cartridges/showcase/SimWorld.Wrela` | 2 | **1 / 2** (`energy_closed`; `colony_truth` remains `RUNTIME-DST`) | `flux_conservation` (`heat == 6400`) |
| `cartridges/bench_v2/phase31_rotor_invariants.Wrela` | 2 | **2 / 2** (`sum_bound`, `energy_bound`) | `farkas` (linear inductive invariant) + `sos` ($LDL^T$ quadratic Lyapunov bound) |

- Negative sabotage rejections verified: wrong `expectedSum`, negative Farkas weights, non-PSD $LDL^T$ diagonal, non-inductive law claims, and trailing-comma / malformed certificate JSON all strictly rejected by `checkInductiveLawCert`.

### 3.2 $O(1)$-Memory Reversible Reverse-Mode AD (`wrela grad`, Wasmtime + Apple M4 Metal)

Verified on `cartridges/bench_v2/phase31_rev_physics.Wrela` (`wasmBytes = 7,140 B`, `wgslBytes = 27,417 B`, `stateBytes = 64 B`, constant `scratchBytes = 64 B` independent of horizon $T$):

| Rollout Horizon `T` | Loss `L(x_T)` | Forward Finite-Diff `ΔL` == Adjoint `⟨θ̄, v⟩` | Constant Scratch Memory | Rewind `stateHash` (Tick 0 == Post-Rewind) | Wasmtime == Apple M4 Metal |
|---:|---:|---:|---:|---|---|
| 1 | 488 | `15 == 15` | **64 B** ($O(1)$) | `0x600bcdb9f079565d` (exact) | **Bit-exact** |
| 10 | 2,045 | `564 == 564` | **64 B** ($O(1)$) | `0x600bcdb9f079565d` (exact) | **Bit-exact** |
| 100 | 137,900 | `55,059 == 55,059` | **64 B** ($O(1)$) | `0x600bcdb9f079565d` (exact) | **Bit-exact** |
| 1,000 | 13,524,950 | `5,500,509 == 5,500,509` | **64 B** ($O(1)$) | `0x600bcdb9f079565d` (exact) | **Bit-exact** |

**Exact Gradient-Descent Optimization Curve (`phase31_gradient_descent_optimization_curve`, 12 $O(1)$-AD steps):**
- Squared error across steps 0–11: `[12,789,000, 1,323,000, 132,300, 0, 0, 0, 0, 0, 0, 0, 0, 0]`
- Converged exact target parameters in 3 updates: `theta = [7, -4, 12, -9]`.

---

## 4. Phase 32: Zero-Gap End-to-End Theorem & Zero-Subprocess In-Process Compiler

### 4.1 Single CompCert-Style Top-Level Theorem (`spec/WrelaSpec/EndToEndSound.lean`)
- **`wrela_end_to_end_sound`**: closes the complete chain from raw ASCII bytes (`asciiBytes : ByteArray`) through `declLex` → `declParse` → `checkDeclProg` → `layoutOfDecl` → `applyProvedLawCerts` → `compileDeclProd` (`lowerDecl` → `compileProdFromTraceLayout` → `AuditWasm` & `AuditWGSL`) + optional `@workgroup_size(256)` parallel WGSL, `K`-step polyhedral SRAM tiling (`<= 16 KB`), and `v128` SIMD loop vectorization, proving:
  1. `passesBinaryAudit` + `decodeAuditWasm` + `wellFormedAudit` + `--strict-prod` no-fallback,
  2. `wgslZeroFloatAudit` + valid 64-byte-aligned disjoint `MemoryLayout`,
  3. Bit-identical multi-tick (`T ≥ 1`) execution across `evalDeclSteps` (source & law-elided), decoded `AuditWasm`, and `AuditWGSL`,
  4. Permutation invariance (`List.Perm`) for both `@workgroup_size(256)` parallel WGSL and `K`-step polyhedral SRAM tiling, plus `v128` SIMD equivalence,
  5. `law`/`probe` non-interference, unconditional `∀ t ∈ ℕ` holding of every statically proved `law`, and `tune_semantics_invariant`.
- **`phase32_end_to_end_witness`**: concrete raw-ASCII positive witnesses (conserving diffusion world with statically proved `FluxConservationCert` AND parallel + `PolyTileCert` + `v128` SIMD world) plus 4 negative rejections (raw imperative CoreAST, tampered `FluxConservationCert`, `> 16 KB` `PolyTileCert`, and `--strict-prod` with empty `RewriteTrace`).

### 4.2 Zero-Subprocess In-Process Compiler (`libwrela_oracle_ffi.dylib`) Latency & Bit-Identical Parity

Built via `bash spec/build-ffi.sh` (`spec/WrelaFfi.lean` + `spec/ffi/wrela_ffi_shim.c`) and loaded dynamically in `crates/wrela-tune/src/inprocess.rs` (default path for `wrela build`, `wrela test`, `wrela bench`, `wrela prove`, and `wrela grad`; `wrela-oracle` standalone CLI preserved and verified as fallback):

| Cartridge | Target `wasm` (In-Process vs Subprocess) | Speedup (`wasm`) | Target `both` Wasm+WGSL (In-Process vs Subprocess) | Speedup (`both`) |
|---|---:|---:|---:|---:|
| `phase31_rev_physics.Wrela` | **299.6 µs** vs 3,035.6 µs | **10.1×** | **303.2 µs** vs 4,424.7 µs | **14.6×** |
| `sparse_dot_v2.Wrela` | **343.2 µs** vs 3,135.6 µs | **9.1×** | **340.9 µs** vs 4,528.6 µs | **13.3×** |
| `e8_snap_v2.Wrela` | **478.5 µs** vs 3,307.5 µs | **6.9×** | **470.2 µs** vs 4,805.5 µs | **10.2×** |
| `tier_l_v2.Wrela` | **624.2 µs** vs 3,540.0 µs | **5.7×** | **618.2 µs** vs 5,125.0 µs | **8.3×** |
| `phase31_rotor_invariants.Wrela` | **466.8 µs** vs 3,315.2 µs | **7.1×** | **469.9 µs** vs 4,747.4 µs | **10.1×** |
| **Typical World Mean (5 worlds)** | **0.442 ms** vs 3.27 ms | **7.4×** | **0.440 ms** vs 4.73 ms | **10.7×** |
| `SimWorld.Wrela` (3.6 KB showcase) | **1.171 ms** vs 4.35 ms | **3.7×** | **1.164 ms** vs 6.04 ms | **5.2×** |

**Bit-Identical Parity & 5-Way Hardware Verification (`crates/wrela-cli/tests/phase32_e2e.rs`):**
- **520/520 worlds 100% bit-identical** (`.wasm` bytes AND `.wgsl` text between in-process `InProcessCompiler` and standalone `wrela-oracle` subprocess):
  - `cartridges/std/`: **8 / 8 files** (5 declarative `.Wrela 2.0` + 3 `--internal-core-ir`),
  - `cartridges/bench_v2/`: **11 / 11 files**,
  - `cartridges/showcase/SimWorld.Wrela`: **1 / 1** (including `compileWrelaEndToEnd` and negative rejections),
  - Deterministic random `.Wrela 2.0` worlds (covering `fin`, `morton3d`, `neighbors`, `shear`, `flux`, `law`, `probe`, `tune`, `vec3<fix16>`, `record`, `enum`, `hv4k`, `entity`, `pool`, `channel`): **500 / 500** in 2.41 s.
- **Full 5-way hardware parity verified bit-exact on Apple M4**:
  - Lean `DeclAST` (`evalDeclStep`) == Lean `AuditWasm` (`evalWasmCallMem`) == Wasmtime JIT (`wrela-host`) == `naga`-audited `AuditWGSL` on Apple M4 Metal (`WrelaGpuHost`) == parallel `@workgroup_size(256)` Apple M4 Metal multi-dispatch (`execute_par_schedule`, `hash = 0xb008dc24969d4b97`).

---

## 5. Welfare & Honesty Check

Welfare & Honesty Check: none observed — Phases 30–32 operate purely on deterministic integer compiler pipelines, static mathematical proof certificates, reverse-mode discrete differentiation, and WebAssembly/WebGPU execution benchmarks with zero autonomous agency, zero persistent self-modifying goals, and strictly measured hardware numbers with no fabricated or extrapolated results.
