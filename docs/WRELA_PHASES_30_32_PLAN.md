# Wrela 2.0 Deepening & Frontier Verification Extension Plan (Phases 30 to 32)

> **Status:** User-approved autonomous continuation immediately following Phase 29.
> **Surface Freeze Guarantee:** Phases 30 to 32 preserve the frozen `.Wrela 2.0` surface grammar 100% (`DeclAST.lean` / `DeclLex.lean` / `DeclParse.lean` remain strictly backward-compatible). Every existing `.Wrela 2.0` application, standard library module, benchmark, and showcase world compiles unchanged with bit-identical `stateHash` and `output`.
> **Non-Negotiable TCB & Ethics Rules (Unchanged):**
> - Zero `sorry`, `admit`, `axiom`, `constant`, `native_decide`, `Float`, `Float32`, `FloatArray`, `unsafe`, `partial`, `opaque`, `extern`, `implemented_by` in `spec/WrelaSpec/*.lean`.
> - Every audited theorem in `spec/WrelaSpec/Audit.lean` strictly `⊆ {propext, Quot.sound, Classical.choice}` (`cd spec && lake build && ./check-axioms.sh` must pass at every commit).
> - Rust stays 100% syntax-blind and semantics-blind on `.Wrela` source (untrusted solvers/searchers emit compact mathematical certificates checked in $O(n)$ by Lean).
> - Strict §1.7 / Option B naming hygiene (zero vitalist/biological framing).
> - Mandatory independent fresh-context `antigravity/gemini-4-neon` (`thought_level: "high"`) review gate after every phase (up to 4 rounds per phase) before proceeding.

---

## 1. Acyclic Module Map (Phases 30 to 32)

| Phase | New / Extended Lean Modules (`spec/WrelaSpec/`) | Rust / CLI Updates | Exit Artifacts |
|---|---|---|---|
| 30 | `DeclAbi.lean`, `DeclWgslPar.lean`, `DeclPolyTile.lean`, `DeclSimd.lean` (extend `DeclLower.lean`, `CompileWgsl.lean`) | `crates/wrela-gpu`, `crates/wrela-host`, `crates/wrela-tune/src/poly_tile.rs`, `crates/wrela-cli` | Multi-word SoA ABI, `@workgroup_size(256)` parallel `AuditWGSL`, certified polyhedral time-skewed `var<workgroup>` stencil tiling, certified `v128` SIMD loop vectorizer |
| 31 | `DeclVerify.lean`, `DeclAD.lean` | `crates/wrela-tune/src/invariant_solver.rs`, `crates/wrela-cli` (`wrela prove`, `wrela grad`) | Compile-time Farkas/SOS/$k$-induction `law` proofs + $O(1)$-memory reversible exact discrete AD |
| 32 | `EndToEndSound.lean` (register in `Audit.lean`), `FFI`/in-process compiler driver | `crates/wrela-cli`, `crates/wrela-host`, `cartridges/std/wrelac.Wrela` | Single zero-gap `wrela_end_to_end_sound` theorem + zero-subprocess in-process compiler + `docs/PHASES_30_32_REPORT.md` |

---

## 2. Phase 30: Rich-Type SoA ABI, Parallel `@workgroup_size(256)` `AuditWGSL`, Certified Polyhedral Time-Skewed GPU Stencil Tiling, & `v128` Auto-Vectorization

### 2.1 Objective
Eliminate all remaining scalar-flattening ABI compromises, single-thread GPU bottlenecks, and VRAM-bandwidth stencil stalls so real `.Wrela 2.0` applications run at full multi-word SoA fidelity, full `@workgroup_size(256)` WebGPU parallelism, multi-tick on-chip `var<workgroup>` SRAM time-skewed tiling, and 4×–16× Wasm `v128` SIMD CPU throughput — with machine-checked bit-exact equivalence to `evalDeclStep`.

### 2.2 Lean 4 Specification

1. **`spec/WrelaSpec/DeclAbi.lean` — Full Multi-Word Rich-Type SoA Layout:**
   - Replace 4-byte scalar approximations with exact typed SoA multi-lane layout for every `DeclTy`:
     - `vec3<fix16>` → 3 contiguous 64-byte-aligned SoA arrays (`x`, `y`, `z`) of `i32`/`fix16` lanes (preserving true componentwise `.x`/`.y`/`.z` access and `vec3Lit` / `Pga16` motor operations without summing components).
     - `record { f1: T1; ... }` → flat SoA column per field with exact typed sizes (`u8`/`i8`, `i16`/`u16`/`fix16`/`q15`/`q12`/`bam16`, `i32`/`u32`, `i64`/`u64`).
     - `enum { V0(T0), ... }` → contiguous tag lane + payload lane(s) with exact discriminant checking in `match`.
     - `hv4k` → contiguous 512-byte (128 × `u32` / 32 × `v128`) hypervector slice per element with exact XOR-bind and popcount/bundle operations.
   - Prove `declAbi_slots_disjoint_and_inbounds`: every synthesized SoA lane array is properly aligned, pairwise disjoint across all fields/entities/pools/channels/cortices, and strictly inside `MemoryLayout` segment bounds.
   - Prove `declAbi_roundtrip_exact`: writing and reading any structured `DeclVal` through the multi-word SoA layout is an exact lossless round-trip.

2. **`spec/WrelaSpec/DeclWgslPar.lean` — General Parallel Multi-Dispatch `@workgroup_size(256)` `AuditWGSL`:**
   - Extend `CompileWgsl.lean` so arbitrary checked `dynamics` loops compile to real multi-pass parallel WebGPU compute shaders (`@workgroup_size(256, 1, 1)`):
     - `for x: Dom { ... }` (disjoint per-element `shear` updates) → 1 GPU invocation per element `gid = global_invocation_id.x` with `if (gid < card)` guard.
     - `for (u, v): Edge { flux f[u -> v] = q; }` → 1 GPU invocation per edge reading frozen `seg_scratch` (`prev`) and applying wrapping `atomicAdd(&seg_state[u], neg_q)` + `atomicAdd(&seg_state[v], q)` (with explicit phase barrier / separate command-encoder compute pass per statement group so no read-after-write race exists!).
     - `reduce(op, init, for c: Dom => e)` → two-level `@workgroup_size(256)` shared-memory (`var<workgroup>`) tree reduction using only associative-commutative pure-integer ops (`+`, `^`, `&`, `|`, `min`, `max`), zero floats, `<= 16 KB` workgroup memory.
   - Prove `declWgslPar_zero_float`: every generated multi-dispatch WGSL module passes `wgslZeroFloatAudit = true`.
   - Prove `declWgslPar_matches_sequential`: for every checked parallel `forEach` / `forEdge` / `reduce` pass and ANY permutation (`List.Perm`) of workgroup/invocation scheduling orders, the parallel GPU dispatch produces a bit-identical final `Mem` and `stateHash` to sequential `evalDeclStep`.

3. **`spec/WrelaSpec/DeclPolyTile.lean` — Certified Polyhedral Time-Skewed Shared-Memory (`var<workgroup>`) GPU Stencil Tiling:**
   - Define compact affine/polyhedral tiling certificate `PolyTileCert` specifying:
     - 1D/2D/3D tile dimensions `(tx, ty, tz)`, stencil halo radius `r` (inferred from Phase 23 `localityRadius`), temporal unroll depth `K ≥ 2` (number of consecutive ticks executed inside on-chip `var<workgroup>` SRAM before writing back to global VRAM), and double-buffered shared-memory tile footprint `2 * (tx + 2*K*r) * ... * 4 ≤ 16,384` bytes (`<= 16 KB` W3C WebGPU portable limit!).
     - Affine dependence & halo-coverage invariants verifying every cell updated at local substep `s ∈ [0, K)` reads exclusively from in-bounds, freshly barrier-synchronized (`workgroupBarrier()`) shared-memory coordinates valid for substep `s`, with zero cross-workgroup data races and strictly disjoint output tiles written back to global storage.
   - Define total $O(n)$ Lean kernel checker `checkPolyTileCert (p : DeclProg) (cert : PolyTileCert) : Bool` and certified WGSL emitter `emitPolyTiledWgsl` generating pure-integer (`wgslZeroFloatAudit = true`) time-skewed `var<workgroup>` stencil kernels with explicit `workgroupBarrier()` synchronization between local substeps.
   - Prove **`polyTileCert_sram_budget`**: every accepted `PolyTileCert` uses strictly `<= 16,384` bytes of `var<workgroup>` shared memory and `<= 8` storage buffers.
   - Prove **`polyTile_matches_sequential`**: executing one `K`-step polyhedral time-skewed shared-memory GPU dispatch across all tiled workgroups (under ANY `List.Perm` workgroup order) produces a bit-identical final `Mem` and `stateHash` to `K` sequential ticks of `evalDeclStep`!
   - Add negative anti-vacuity witnesses proving under-sized halos (`halo < K * r`), overlapping output tiles, or `> 16 KB` shared-memory certificates are strictly rejected by `checkPolyTileCert`.

4. **`spec/WrelaSpec/DeclSimd.lean` — Certified `v128` Auto-Vectorization of SoA Loops:**
   - Detect contiguous unit-stride `for a: Dom { shear ... }` loops over SoA `i32`/`i16`/`i8` lanes where loop iterations are independent (guaranteed by Phase 23 `DeclCheck`).
   - Emit a 4-wide (`i32x4`), 8-wide (`i16x8`), or 16-wide (`i8x16`) `AuditWasm` `v128` vector main loop plus scalar tail loop.
   - Prove `declSimd_vectorize_exact`: the vectorized `v128` main loop + scalar tail produces bit-identical `Mem` and `stateHash` to the scalar `CoreStmt` loop for every cardinality `N ≥ 0` (including non-multiples of 4/8/16).

### 2.3 Rust & E2E Exit Gate
- **`crates/wrela-tune/src/poly_tile.rs`**: untrusted offline Rust polyhedral tile-shape & temporal-depth (`K`) searcher finding optimal `<= 16 KB` `var<workgroup>` tile schedules for `morton3d` / `neighbors(..., radius: r)` stencils and emitting `PolyTileCert` verified by Lean.
- Update `crates/wrela-gpu` to execute multi-pass `@workgroup_size(256)` compute schedules and `K`-step time-skewed shared-memory stencil dispatches in one command encoder with automatic pass barriers and 8-byte `stateHash` readback.
- `phase30_e2e.rs`:
  - Verify bit-exact 6-way parity (`evalDeclStep == CoreAST == AuditWasm scalar == AuditWasm v128 SIMD == multi-dispatch @workgroup_size(256) Metal WebGPU == K-step time-skewed var<workgroup> Metal WebGPU`) across `SimWorld.Wrela` (with real 3D `vec3<fix16>` pos/vel + `hv4k` belief + `enum Msg`), all `bench_v2/` worlds, a 3D stencil/wave/diffusion world, and 250 random rich-type worlds.
  - Verify negative rejection of invalid `PolyTileCert`s (insufficient halo, overlapping output tiles, `> 16 KB` SRAM).
  - Benchmark real Apple M4 Metal speedup of `@workgroup_size(256)` + `K`-step time-skewed `var<workgroup>` tiling vs `@workgroup_size(1)` and untiled `@workgroup_size(256)` on a 64×64×64 (`262,144`-cell) 3D heat-flux/wave stencil (`>= 10×` over 1-thread GPU, measurable VRAM-bandwidth speedup over untiled GPU) and `v128` SIMD vs scalar Wasmtime (`>= 2×` fuel reduction).
- All new theorems registered in `Audit.lean`, passing `./check-axioms.sh`.

---

## 3. Phase 31: Compile-Time Inductive `law` Proofs (`DeclVerify.lean`) & Certified $O(1)$-Memory Reversible AD (`DeclAD.lean`)

### 3.1 Objective
Turn `.Wrela 2.0`'s two deepest static invariants — `law` observers and bijective/reversible `dynamics` — into zero-cost compile-time safety proofs and exact $O(1)$-memory reverse-mode automatic differentiation through arbitrary-horizon simulations.

### 3.2 Lean 4 Specification

1. **`spec/WrelaSpec/DeclVerify.lean` — Compile-Time Inductive `law` Proof Checker:**
   - Define compact, checkable inductive invariant certificates `InductiveLawCert`:
     - **Linear / Affine Farkas Certificate** (reusing `FrontierGeometry.lean`): non-negative rational/integer Farkas multipliers proving `Init(s) => I(s)`, `I(s) ∧ Step(s, s') => I(s')`, and `I(s) => Law(s)` for all integer states (e.g., sum conservation, non-negativity, bounded energy, affine invariants).
     - **Polynomial Positivstellensatz SOS ($LDL^T$) Certificate** (reusing `FrontierGeometry.lean`): integer $LDL^T$ certificate proving quadratic/polynomial Lyapunov or energy bounds hold inductively across ticks.
     - **$k$-Induction / Algebraic Conservation Certificate**: direct structural discharge for conserving `flux` laws (`reduce(+, 0, for c: Cell => f[c]) == C`) and interval-bounded `shear` invariants across all ticks $t \in \mathbb{N}$.
   - Define total $O(n)$ Lean kernel checker `checkInductiveLawCert (p : DeclProg) (lawName : String) (cert : InductiveLawCert) : Bool`.
   - Prove **`inductiveLawCert_sound`**:
     $$\text{checkInductiveLawCert } p\;\ell\;\text{cert} = \text{true} \implies \forall t \in \mathbb{N},\; \forall s_0,\; \text{Init}(s_0) \implies \text{evalDeclLaw } p\;\ell\;(\text{evalDeclStep}^t(s_0)) = \text{true}.$$
   - Prove **`staticallyProvedLaw_elision_sound`**: when a `law` carries a verified `InductiveLawCert`, eliding its runtime `@eval` check preserves 100% identical observable state/output while statically certifying zero possible violations on any seed.
   - Add negative anti-vacuity witnesses proving that invalid/overclaimed Farkas multipliers, non-PSD $LDL^T$ matrices, or non-inductive `law`s are strictly rejected by `checkInductiveLawCert`.

2. **`spec/WrelaSpec/DeclAD.lean` — Certified $O(1)$-Memory Reversible Reverse-Mode AD:**
   - Define exact integer / `fix16` discrete forward-mode tangent semantics `evalDeclForwardAD` and reverse-mode adjoint semantics `evalDeclReverseAD` over reversible `dynamics` blocks (`shear +=`, `shear ^=`, `flux`, linear/piecewise-affine `step`, and `LandauerTape`-recorded non-bijective steps).
   - Implement `lowerReversibleAdjoint (L : MemoryLayout) (sm : DeclSlotMap) (p : DeclProg) : Option CoreProg`:
     - Runs the forward simulation for $T$ ticks in-place (`O(1)` state memory, zero $O(T)$ state trajectory tape!).
     - Runs the certified exact inverse step (`shear -=` / `LandauerTape` pop) backward from $t = T$ down to $t = 0$ in-place while accumulating exact adjoint gradients $\bar{x} = \partial L / \partial x$ in a single `O(1)` adjoint buffer!
   - Prove **`reversibleAD_reconstructs_initial_state`**: forward $T$ ticks followed by backward adjoint rewind restores `state` bit-for-bit to $s_0$ (`stateHash` identical, zero drift!).
   - Prove **`reversibleAD_exact_jacobian`**: for every differentiable linear / fixed-point `dynamics` block and horizon $T$, the $O(1)$-memory reverse-mode adjoint $\bar{\theta}$ equals the exact forward-mode discrete directional derivative / discrete Jacobian transpose $\langle \bar{y}, J_T v \rangle = \langle \bar{\theta}, v \rangle$ bit-for-bit!
   - Prove **`reversibleAD_memory_constant`**: total scratch/adjoint memory allocated by `lowerReversibleAdjoint` is strictly independent of rollout horizon $T$ ($O(1)$ in $T$).

### 3.3 Rust & E2E Exit Gate
- **`crates/wrela-tune/src/invariant_solver.rs`**: untrusted offline Rust solver searching for Farkas multipliers, $LDL^T$ SOS certificates, and conservation proofs for every `law` in a `.Wrela 2.0` world, emitting compact JSON certificates checked by `wrela-oracle check-law-cert`.
- **`crates/wrela-cli`**:
  - `wrela prove <world.Wrela>`: automatically synthesizes and Lean-certifies inductive `law` proofs (`PROVED ∀ t ∈ ℕ` vs `RUNTIME-DST`), and rejects tampered certificates.
  - `wrela grad <world.Wrela> --ticks T --loss <probe>`: compiles and executes the certified $O(1)$-memory reversible adjoint cartridge on Wasmtime and Metal WebGPU.
- `phase31_e2e.rs`:
  - Statically proves `energy_closed` and affine/quadratic energy laws across `SimWorld.Wrela` and test worlds (`∀ t ∈ ℕ`), verifies sabotaged laws/certificates fail cleanly.
  - Verifies exact bit-for-bit agreement between $O(1)$-memory reverse-mode AD and forward-mode discrete finite differences across $T = 1, 10, 100, 1000$ ticks with constant memory footprint and exact `stateHash` restoration to tick 0; demonstrates gradient-based parameter optimization on a real reversible physics/diffusion `.Wrela 2.0` world.
- All new theorems registered in `Audit.lean`, passing `./check-axioms.sh`.

---

## 4. Phase 32: Single Zero-Gap End-to-End Compiler Correctness Theorem & In-Process Compilation

### 4.1 Objective
Close every remaining inter-stage seam in the Lean 4 formal proof chain into **one single CompCert-style top-level correctness theorem** from raw ASCII bytes to Wasm/WGSL execution, and eliminate the `wrela-oracle` subprocess bottleneck so `.Wrela 2.0` compiles in-process in microseconds.

### 4.2 Lean 4 Specification (`spec/WrelaSpec/EndToEndSound.lean`)

1. **Unified Top-Level Compiler Pipeline (`compileWrelaEndToEnd`):**
   - Compose the complete certified pipeline in one pure total Lean function:
     `asciiBytes` → `declLex` → `declParse` → `checkDeclProg` → `lowerDecl` (with Phase 30 rich ABI + SIMD + parallel WGSL + optional `PolyTileCert` time-skewed shared-memory tiling) → `compileProdLayout` (RVSDG + certified schedule) → `compileDevLayout` + `encodeWasm` (`AuditWasm`) AND `compileWgslParLayout` / `emitPolyTiledWgsl` (`AuditWGSL`) + optional Phase 31 `InductiveLawCert`.
2. **Single Zero-Gap Top-Level Theorem (`wrela_end_to_end_sound`):**
   - Prove in Lean 4 (strictly `⊆ {propext, Quot.sound, Classical.choice}`, zero `sorry`, zero seam assumptions):
     If `compileWrelaEndToEnd asciiBytes sched = some (wasmBytes, wgslShader, layout)`, then:
     1. `decodeAuditWasm wasmBytes` succeeds and `passesBinaryAudit wasmBytes = true` (zero floats, zero nondeterminism, memory bounds valid).
     2. `wgslZeroFloatAudit wgslShader = true` (zero `f16`/`f32`/`f64`).
     3. For every well-formed initial memory `m0` matching `layout` and tick horizon `T`:
        - Executing decoded `wasmBytes` in Lean's Wasm semantics (`evalWasmStep`),
        - Executing `wgslShader` under ANY parallel workgroup permutation (`evalWgslParDispatch`),
        - Executing the source `DeclProg` directly (`evalDeclStep`),
        all produce **bit-identical** final `state`, `output`, `stateHash`, and return value!
     4. Every `law` and `probe` is strictly non-interfering (`stateHash` and `output` bit-identical), and every statically discharged `law` holds unconditionally for all `t : Nat`.
     5. Any alternative `tune` block yields bit-identical execution (`tune_semantics_invariant`).
3. **Anti-Vacuity End-to-End Witness (`phase32_end_to_end_witness`):**
   - Construct concrete non-trivial `.Wrela 2.0` ASCII source strings proving `compileWrelaEndToEnd` returns `some (...)` on real programs (non-vacuous!) and returns `none` on syntactically/statically invalid or tampered inputs.

### 4.3 Zero-Subprocess In-Process Compilation (`crates/wrela-cli` + `cartridges/std/wrelac.Wrela`)
1. **Direct In-Process Compiler Path:**
   - Wire either:
     - (A) Direct Lean 4 static C-FFI library (`libwrela_oracle_ffi.a`) linked into `crates/wrela-cli` exposing zero-copy `wrela_compile_decl_bytes` / `wrela_verify_cert_bytes` in-process, AND/OR
     - (B) Expanded self-hosted `cartridges/std/wrelac.Wrela` running inside `wrela-host` Wasmtime for zero-subprocess in-process compilation (including browser compatibility via `wrela-web`!).
   - Keep `wrela-oracle` CLI binary working for standalone scripts/CI, while defaulting `wrela build` / `wrela test` / `wrela prove` / `wrela grad` to the fast in-process path (`< 1 ms` per typical world, `>= 5×` faster cold compile latency than spawning a subprocess).

### 4.4 Exit Gate & Final Report
- `wrela_end_to_end_sound` and `phase32_end_to_end_witness` registered in `Audit.lean`, passing `cd spec && lake build && ./check-axioms.sh` with zero forbidden TCB tokens.
- `phase32_e2e.rs`:
  - Verifies zero-subprocess in-process compilation produces bit-identical `.wasm` and `.wgsl` bytes to `wrela-oracle` across all `cartridges/std/`, `cartridges/bench_v2/`, `cartridges/showcase/SimWorld.Wrela`, and 500 random `.Wrela 2.0` worlds.
  - Verifies cold-compile latency benchmark (`in-process` vs `subprocess`) and full 5-way hardware parity (Lean `DeclAST` == Lean `AuditWasm` == Wasmtime == `naga` + parallel `@workgroup_size(256)` Metal WebGPU).
- Author `docs/PHASES_30_32_REPORT.md` documenting all theorem counts, parallel `@workgroup_size(256)` + `K`-step polyhedral time-skewed `var<workgroup>` GPU speedups, SIMD speedups, statically discharged `law` counts, $O(1)$-memory reversible AD gradient verification & optimization curves, in-process compile latency, and a plain **Welfare & Honesty Check** line.
