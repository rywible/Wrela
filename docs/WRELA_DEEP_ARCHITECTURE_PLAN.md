# Wrela Deep Architecture Implementation Plan (Phases 33 to 39)

## 1. Purpose and Governance

### 1.1 Document Purpose

This plan defines Phases 33 to 39 of the Wrela compiler and toolchain.
[Frontier begins with Phase 39](WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md#12-phase-39-build-and-verify-the-foundation). Complete outstanding compiler work there and record the [independent audit](WRELA_FRONTIER_WORLD_REPORT.md#foundation-audit) before Phase 39.5.
Breaking changes are permitted. Update current callers and tests directly. No backward compatibility or migration tooling is required. Source length and reductions in line count are descriptive only. Preserve the proof, performance and resource requirements.
The plan replaces disconnected sidecar modules with five deep, unified abstractions.
Each phase keeps the build green and keeps the axiom audit green at every commit.
For the unified dimensional, `ObservePipe`, and Phase 40+ holographic operator design, see `docs/WRELA_UNIFIED_DIMENSIONAL_ARCHITECTURE.md`.

This document follows the ASD-STE100 writing rules:
- Use active voice.
- Keep procedural sentences to 20 words or fewer.
- Keep descriptive sentences to 25 words or fewer.
- Give one instruction in each procedural sentence.
- Keep articles (`a`, `an`, `the`) in every sentence.
- Use each Technical Name and Technical Verb with one exact meaning.

### 1.2 Non-Negotiable TCB and Governance Rules

All work in Phases 33 to 39 obeys five mandatory rules:

1. **Lean TCB Hygiene:** Keep zero forbidden TCB tokens in all proof libraries. The forbidden list is `sorry`, `admit`, `axiom`, `constant`, `native_decide`, `Float`, `Float32`, `FloatArray`, `unsafe`, `partial`, `opaque`, `extern`, and `implemented_by`.
2. **Three-Axiom Ceiling:** Keep every audited theorem in `Audit.lean` strictly within `{propext, Quot.sound, Classical.choice}`.
3. **Syntax-Blind Rust:** Keep all Rust crates free of `.Wrela` source parsing and semantic lowering. Untrusted Rust searchers emit compact certificates that Lean checks in deterministic linear time.
4. **Non-Vitalist Naming (Option B):** Keep all code, comments, UI text, and reports free of vitalist or biological words. Use `bundle`, `lineage_proof`, `SeedBundle`, and `SimWorld.Wrela`.
5. **Honest Benchmarks:** Remove all planted dead arithmetic (such as `(x + 0) * 1 ^ 0`) from every `.Wrela` file. Measure only real workloads.

### 1.3 Controlled Technical Glossary

| Technical Name | Exact Meaning |
|---|---|
| `WrelaCore` | Base Lean library that provides `MemRegion`, `WordRing`, `Diag`, `Codec`, and `CertChecker`. |
| `MemRegion` | Typed byte-interval lens into one `Segment` with proved read-write frame laws. |
| `WordRing` | Algebraic interface for wrapping, saturating, and fixed-point `BitVec` math. |
| `Diag` | Structured compiler error record with source byte span, error code, and message. |
| `Codec` | Bidirectional binary wire encoder and decoder with a proved round-trip theorem. |
| `CertChecker` | Generic Lean typeclass that pairs a linear-time boolean checker with a soundness proof. |
| `TypedDeclProg` | Elaborated `.Wrela 2.0` AST with resolved names, types, clocks, and `Topology` metadata. |
| `Topology` | Finite index space with a proved bijection to `Fin N` and exact neighbor rules. |
| `SoaLayout` | 64-byte-aligned multi-word Structure-of-Arrays byte layout for every `DeclTy`. |
| `ParIR` | High-level structured data-parallel IR for typed SoA maps, reductions, stencils, fluxes, and shears. |
| `ScalarIR` | Low-level structured SSA IR with explicit value IDs, memory tokens, and regions. |
| `WgslIR` | Pure-integer WebGPU compute IR with a proved text encoder and parser round-trip. |
| `CartridgeManifest` | Lean-emitted ABI schema that names every field, channel, probe, law, and byte offset. |
| `OracleFrame` | Length-prefixed binary `Codec` request or response frame on the `wrela-oracle` worker pipe. |
| `BlanketScope` | Compile-time Markov-blanket capability scope that restricts agent dynamics to `sensorium[a]` and `mind[a, *]`. |
| `IdxVal` | Typed in-bounds index value (`idx<Dom>`) that enables bounds-free indirect gather and scatter. |
| `HTable` | Deterministic fixed-capacity open-addressed SoA hash table with bounded probe length `P`. |
| `ObservePipe` | Read-only resolution-polymorphic `ParIR` observer that compiles to both agent `sensorium[a]` WHT tiles and human `RGBA8` scanout buffers. |
| `ScanoutCert` | Compact `CertChecker` certificate that verifies resolution pyramid tiling, `DefectM` RGB bounds, and LOS occlusion invariance. |

| Technical Verb | Exact Meaning |
|---|---|
| `elaborate` | Resolve names, infer and check types, check clocks, and build `TypedDeclProg`. |
| `lower` | Translate one IR to a lower IR while preserving exact bit-level semantics. |
| `certify` | Check an untrusted certificate in Lean and apply the proved transform. |
| `discharge` | Prove a `law` for all ticks `t : Nat` at compile time. |
| `monomorphize` | Instantiate a parametric `module` with concrete index sizes and constants. |

---

## 2. Research Basis (Codebase Findings and External Literature)

### 2.1 Verified Codebase Deficits

Direct code inspection identifies six root architectural defects across 164,011 lines of Lean, Rust, and `.Wrela`:

| Deficit | Exact Evidence in Codebase | Architectural Impact |
|---|---|---|
| Flat monolithic Lean package | `spec/lakefile.lean` builds one 62-module `WrelaSpec` library; `DeclVerify.lean` is 9,122 LOC; `CompileDevSound.lean` is 8,544 LOC; `DeclLower.lean` is 7,753 LOC. | Slow incremental builds and repeated local proof boilerplate. |
| Repeated low-level proofs | `DeclAD.lean:110-220`, `DeclVerify.lean:62-250`, `DeclVerify.lean:1177-1258`, `CompileDevCore.lean:156-376`, and `DeclAbi.lean:713-718` re-prove `BitVec 32`, `List.getD`, `encodeLE`, and byte-slice frame lemmas. | Proof size grows linearly with each new pass. |
| Missing expression type checker and 4B erasure | `DeclCheck.lean:2946-2986` omits value typing; `DeclLower.lean:284-300` allocates 4B `i32` for every field; `SimWorld.Wrela:86` passes `i32` to `shape room(p: vec3<fix16>)`. | Rich types in `DeclAbi.lean` remain unused in real lowering. |
| Stubbed domain semantics | `DeclLower.lean:1136-1141` lowers `forEdge` to 1D `(u + rad) % card`; `:1750-1760` lowers `vec3Lit` to `x + y + z`; `:1943-2092` lowers `shape` to 1D `abs(p) - sum` and `cortex` to a 12-line counter; `:1142-1201` skips pool active masks and channel head updates. | `.Wrela 2.0` programs do not execute true 3D geometry, 3D stencils, or typed pools. |
| Sidecar backends and synthetic dispatch | `EndToEndSound.lean:111-150` emits detached `parWgsl?`, `polyTile?`, and `simdLoops` beside scalar `wasmBytes`; `crates/wrela-tune/src/decl_dispatch.rs:157-360` runs solvers on hardcoded toy matrices and discards results; `crates/wrela-gpu/src/sdf_observe.rs:74-483` embeds a hand-written WGSL string outside Lean proofs. | Theorems do not connect parallel GPU, tiling, SIMD, or multi-resolution RGB scanout code to `evalDeclStep`. |
| Fake RVSDG, unproved WGSL text, and slow CLI loop | `Rvsdg.lean:34-78` mirrors `CoreAST` 1-to-1; `CompileWgsl.lean:35-94` renames `CoreAST` without proving `emitWgslText`; `Cli.lean` (3,175 LOC) uses string JSON over subprocesses; `DeclParse.lean:1006` returns `Option` with zero spans. | E-graph rules only strip planted `+ 0` noise (`wrelac.Wrela:20-230`), and `.Wrela` debugging lacks diagnostics. |

### 2.2 External Research Foundations

Each target abstraction follows proven formal-methods and compiler literature:

1. **CompCert Block-and-Offset Separation Model:** Leroy and Blazy (JAR 2008) and Appel and Blazy (TPHOLs 2007) prove memory transforms with block disjointness and frame theorems. `WrelaCore.MemRegion` applies that pattern to Wrela's six fixed linear segments.
2. **Dex Typed Index Sets and Accumulation Effects:** Paszke et al. (2021) model arrays as functions over finite index sets (`Fin N`) and isolate parallel writes through associative accumulation effects. `Topology` and `ParIR` adopt that exact discipline.
3. **Futhark Deterministic SOACs:** Henriksen et al. (PLDI 2017) compile pure `map`, `reduce`, `scan`, and `scatter` combinators into fused, race-free GPU kernels. `ParIR` uses those combinators as the single source for CPU SIMD and GPU WebGPU codegen.
4. **Lustre Synchronous Clocks:** Halbwachs et al. (Proc. IEEE 1991) formalize multi-rate synchronous streams with static clock types (`@1x`, `@4x`, `when`, `prev`, `hold`). `DeclElab` checks clock compatibility before lowering.
5. **Halide Algorithm-Schedule Separation:** Ragan-Kelley et al. (PLDI 2013) separate pure algorithm definitions from schedules (tiling, vectorization, fusion). `tune` blocks compile to certified `ParIR → ParIR` schedule transforms.
6. **True RVSDG Dataflow IR:** Reissmann et al. (ACM TACO 2020) remove control-flow graphs in favor of pure value-dependence DAGs, explicit state tokens, and structured `gamma`/`theta` regions. `ScalarIR` adopts real SSA value edges so CSE, LICM, and `egg` saturation optimize real code.
7. **Equality Saturation with Proof Extraction:** Willsey et al. (POPL 2021, `egg`) extract minimal rewrite proofs (`FlatExplanation`) from e-graphs. Lean generates the `egg` rule table from `ScalarIR` rewrite rules so Rust and Lean share one schema.
8. **Length-Prefixed Binary Worker Protocol:** Cold `wrela-oracle` startup already takes 3.7 ms on Apple Silicon. A persistent framed `Codec` pipe (matching `crates/wrela-exec/src/main.rs`) achieves `< 0.1 ms` warm calls with zero `unsafe` FFI or C++ linker coupling.

---

## 3. Target Five-Layer Architecture

```text
  .Wrela 2.0 Source Bytes (+ module imports)
        │
        ▼  [WrelaLang: DeclLex -> DeclParse -> DeclModule -> DeclElab]
  TypedDeclProg  (spanned Diag; types, clocks, Topology.prod, IdxVal, BlanketScope, SoaLayout)
        │
        ▼  [WrelaIR: lowerToParIR]
      ParIR      (SoA maps, reduces, scans, 3D stencils, fluxes, shears, k-WTA, WHT/E8/TT, DefectM)
       ╱ │ ╲
      ╱  │  ╲──▶ [WrelaVerify]  Inductive laws + Blanket-safe O(1) Nonlinear AD + DeclGodel Layer-A
     ╱   │
    │    ▼  [Certified ParIR -> ParIR schedules: tune, PolyTileCert, LightCone, ScanoutCert, fusion]
    │    │
    │    ├──▶ [WrelaBackends.Wgsl]  ParIR -> WgslIR -> emitWgslText  (decode_emit round-trip!)
    │    │                          ├─ Simulation: @workgroup_size(256) + K-step var<workgroup> SRAM
    │    │                          └─ ObservePipe (read-only seg_state):
    │    │                               ├─ Agent sensorium[a] (foveated LOS + WHT pyramid in SRAM)
    │    │                               └─ Human scanout (multi-res SRAM upscale -> packed u32 RGBA8 -> copyBufferToTexture)
    │    ▼
    │  ScalarIR  (true SSA RVSDG: value IDs, memory token, v128 vector loops, egg rewrite trace)
    │    │
    │    ▼  [WrelaBackends.Wasm]    ScalarIR -> AuditWasm -> encodeWasm (decode_encode round-trip!)
    │
    └──▶ CartridgeManifest (ABI JSON/binary schema for wrela-host, wrela-gpu, wrela-web, wrela inspect)
```

---

## 4. Acyclic Module and Crate Plan (Phases 33 to 39)

| Phase | New / Refactored Lean Libraries (`spec/`) | Rust / Cartridge Updates | Primary Exit Gate |
|---|---|---|---|
| 33 | `WrelaCore` (`MemRegion`, `WordRing`, `Diag`, `Codec`, `Cert`); split `lakefile.lean` into 5 libraries | Update affected CLI callers | All 374+ theorems pass; duplicate low-level lemmas removed from `DeclAD`/`DeclVerify` |
| 34 | `WrelaLang` (`DeclSpanLex`, `DeclSpanParse`, `Topology`, `DeclModule`, `DeclElab`) | Update `SimWorld.Wrela` and `cartridges/std/*.Wrela` to pass strict typing | Bidirectional type + clock + `Topology.prod` + `IdxVal` + `BlanketScope` soundness |
| 35 | `WrelaLang.SoaLayout` (promote `DeclAbi`), `HTable`, `WrelaLang.DeclEval`, `CartridgeManifest` | Rewrite `cartridges/std/` as real importable modules (`geometry`, `cortex`, `htable`, `vsa`, `observe`) | True SoA, `HTable`, `hv4k` VSA, `q15` phasors, 3D SDF LOS, `ObservePipe` reference frame spec, `sheaf_h1`, pools, ring channels |
| 36 | `WrelaIR.ParIR`, `ParLower`, `ParSchedule`; rebase `DeclWgslPar`, `DeclPolyTile`, `DeclSimd`, `DeclVerify`, `DeclAD`, `DeclGodel`, `LightCone`, `ScanoutCert` | Delete synthetic solvers in `decl_dispatch.rs`; wire `PolyTileCert`, `ScanoutCert`, `parTopK`, `parLinearOp`, and `parSpeculate` | Zero sidecars: GPU, tiling, multi-res `ObservePipe`, SIMD, `FormulaBank`, `DefectM`, laws, nonlinear AD, and `GodelSwitch` unify on `ParIR` |
| 37 | `WrelaIR.ScalarIR`, `WrelaIR.ScalarRewrites`, `WrelaBackends.Wasm`, `WrelaBackends.WgslCodec`, `WrelaVerify.EndToEndV2` | Generate Rust `egg` rule table from Lean; update `crates/wrela-tune/src/egraph.rs` | Single zero-gap `wrela_v2_end_to_end_sound` theorem covering Wasm bytes, WGSL text, and multi-res `ObservePipe` scanout/occlusion |
| 38 | Thin `Cli.lean` binary-framed `OracleFrame` worker over `WrelaCore.Codec` | Persistent `OracleWorker` client; manifest-driven `wrela-host`/`wrela-gpu`/`wrela-web`; replace hand-written `sdf_observe.rs` WGSL with compiled `ObservePipe` | `< 0.1 ms` warm pipe latency; zero hardcoded segment offsets; zero-float `copyBufferToTexture` scanout |
| 39 | Prune retired 1.0 surface-only code paths; update `Audit.lean` and `check-axioms.sh` | Remove all planted dead math; add 5 core benchmarks + `EmbodiedWorld.Wrela` / `AgentMindV2.Wrela` unified on `std/observe.Wrela` | 6-way hardware parity; bit-exact `frameHash` parity; compile-time blind-control proofs; report in `docs/WRELA_DEEP_ARCHITECTURE_REPORT.md` |

---

## 5. Detailed Phase Specifications

---

### 5.1 Phase 33: Multi-Library Lake Split and `WrelaCore` Proof Kernel

#### 5.1.1 Objective

Split the monolithic `WrelaSpec` library into five acyclic Lake libraries and centralize all foundational proofs in `WrelaCore`.
This change cuts incremental rebuild time and stops low-level lemma duplication across all later phases.

#### 5.1.2 Lake Package Topology (`spec/lakefile.lean`)

Define five Lean libraries in strict acyclic order:

1. `WrelaCore`: `MemRegion`, `WordRing`, `Diag`, `Codec`, `Cert`.
2. `WrelaLang`: Surface AST, spanned lexers/parsers, `Topology`, `DeclModule`, `DeclElab`, `SoaLayout`, `CartridgeManifest`.
3. `WrelaIR`: `ParIR`, `ScalarIR`, rewrite rules, schedules.
4. `WrelaBackends`: `WasmAudit`, `WasmEncode`, `CompileWasm`, `WgslAudit`, `WgslCodec`, `CompileWgsl`.
5. `WrelaVerify`: `DeclVerify`, `DeclAD`, `EndToEndV2`, `AntiVacuity`, `Audit`, plus the thin `wrela-oracle` executable.

Update `spec/check-axioms.sh` to scan all five libraries (`WrelaCore` through `WrelaVerify`) for forbidden TCB tokens.

#### 5.1.3 `WrelaCore` Modules and Required Theorems

1. **`WrelaCore/MemRegion.lean` (CompCert-Style Frame Algebra):**
   - Define `ByteSpan := { seg : Segment, off : Nat, len : Nat }`.
   - Define `ByteSpan.disjoint (a b : ByteSpan) : Bool` (different segments, zero length, or non-overlapping intervals).
   - Define `Mem.readSpan (m : Mem) (sp : ByteSpan) : Option (List UInt8)` and `Mem.writeSpan (m : Mem) (sp : ByteSpan) (bs : List UInt8) : Option Mem`.
   - Define typed `MemLens (α : Type)` with `span : ByteSpan`, `encode : α → List UInt8`, `decode : List UInt8 → Option α`, and `len_ok : ∀ a, (encode a).length = span.len`.
   - Prove and mark `@[simp]` four universal frame theorems:
     - `readSpan_writeSpan_same`: writing `bs` at `sp` and reading `sp` returns `some bs`.
     - `readSpan_writeSpan_disjoint`: writing at `sp1` leaves `readSpan m sp2` unchanged when `sp1.disjoint sp2 = true`.
     - `writeSpan_commute_disjoint`: writes to disjoint spans `sp1` and `sp2` commute identically on `Mem` and `stateHash`.
     - `writeSpan_preserves_WFLayout`: every in-bounds write preserves `Mem.WFLayout L`.
2. **`WrelaCore/WordRing.lean` (Unified Integer and Fixed-Point Algebra):**
   - Define `inductive ArithMode | wrap (bits : Nat) | sat (bits : Nat) (signed : Bool) | fix (bits frac : Nat)`.
   - Centralize `encodeLE`/`decodeLE` round-trip, length, and byte-indexing lemmas once.
   - Centralize `BitVec 32` and `BitVec 64` commutative ring rearrangement lemmas, `sshiftRight` sign lemmas, and `foldl` sum commutativity lemmas once.
3. **`WrelaCore/Diag.lean` (Spanned Diagnostics with Zero Proof Overhead):**
   - Define `structure Span where byteStart : Nat; byteEnd : Nat`.
   - Define `structure Diag where code : String; span : Span; message : String; hint : Option String`.
   - Define `abbrev CheckM (α : Type) := Except Diag α` and helper `CheckM.toOption`.
   - Prove `CheckM.ok_iff`: soundness theorems match `.ok v` without reasoning about diagnostic strings.
4. **`WrelaCore/Codec.lean` (Verified Binary Wire Codec):**
   - Define `structure Codec (α : Type)` with `encode : α → ByteArray`, `decode : ByteArray → Nat → Option (α × Nat)`, and `roundtrip : ∀ a, decode (encode a) 0 = some (a, (encode a).size)`.
   - Provide combinators for `Nat` (LEB128), `Int` (ZigZag), `UInt32`, `UInt64`, `String` (UTF-8), `List α`, `Option α`, and products.
5. **`WrelaCore/Cert.lean` (Unified Proof-Carrying Certificate Interface):**
   - Define:
     ```lean
     class CertChecker (Goal Cert : Type) where
       check : Goal → Cert → Bool
       Valid : Goal → Prop
       sound : ∀ g c, check g c = true → Valid g
     ```
   - Define `applyCertified [CertChecker Goal Cert] (g : Goal) (c : Cert) : Except Diag (PLift (CertChecker.Valid g))`.

#### 5.1.4 Procedural Steps for Phase 33

1. Create the five library directories under `spec/` and update `spec/lakefile.lean`.
2. Implement `WrelaCore/MemRegion.lean`, `WordRing.lean`, `Diag.lean`, `Codec.lean`, and `Cert.lean`.
3. Replace duplicate private `bv32_*`, `list_getD_*`, `encodeLE_*`, and `declReadI32_writeI32_*` lemmas in `DeclAD.lean`, `DeclVerify.lean`, and `DeclAbi.lean` with `WrelaCore` imports.
4. Register all new `WrelaCore` theorems in `Audit.lean`.
5. Run `cd spec && lake build && ./check-axioms.sh`.
6. Run `cargo test --offline` to confirm zero regressions.

#### 5.1.5 Phase 33 Exit Gate

- `cd spec && lake build && ./check-axioms.sh` passes with zero forbidden tokens.
- Share low-level lemmas in `WrelaCore` across `DeclAD.lean` and `DeclVerify.lean`. Recheck both clients against their original theorem statements.
- Every existing Rust E2E test passes unchanged.

---

### 5.2 Phase 34: Spanned Parser, Bidirectional `DeclElab`, Real `Topology`, and `DeclModule`

#### 5.2.1 Objective

Give `.Wrela 2.0` a real static type system, real 3D index topologies, real multi-file module imports, and Rust-grade spanned diagnostics.
Stop all silent type erasure before lowering.

#### 5.2.2 Lean Specifications (`WrelaLang`)

1. **`WrelaLang/DeclSpanLex.lean` & `DeclSpanParse.lean`:**
   - Attach `Span` to every token (`Spanned DeclToken`) and every AST node.
   - Return `CheckM (List (Spanned DeclToken))` and `CheckM (DeclProg × BitVec 64)` with exact error codes (`E1001` unexpected byte, `E1002` unexpected token, `E1003` unclosed delimiter).
   - Keep `decl_roundtrip_sound` proved over `CheckM.toOption`.
   - Extend surface grammar with two additive keywords (`module`, `import`) and explicit arithmetic operators:
     - Standard `+`, `-`, `*` on `i8..i64`/`u8..u64` use exact wrapping two's-complement math.
     - Explicit saturating types (`sat8`, `sat16`, `sat32`, `sat64`) or operators (`+|`, `-|`, `*|`) use saturating math.
     - Fixed-point types (`fix16`, `q15`, `q12`, `bam16`) use explicit fixed-point shift rules.
2. **`WrelaLang/Topology.lean` (Unified Spatial and Product Index Abstraction):**
   - Define `inductive BoundaryMode | clamp | wrap | zero`.
   - Define `inductive SpaceKind | fin (n : Nat) | morton2d (side : Nat) | grid2d (nx ny : Nat) | morton3d (side : Nat) | grid3d (nx ny nz : Nat) | prod (a b : SpaceKind)`.
   - Support product domains (`index AgentCol = Agent * Col;`) with a proved bijection `Fin (card a) × Fin (card b) ↔ Fin (card a * card b)`.
   - Implement exact 2D and 3D Morton encode/decode (`morton2dEncode`/`morton2dDecode` and `morton3dEncode`/`morton3dDecode`) for power-of-two `side` with proved bijection theorems (`morton2d_decode_encode`, `morton2d_encode_decode`, `morton3d_decode_encode`, `morton3d_encode_decode`).
   - Implement `neighborList (sp : SpaceKind) (r : Nat) (b : BoundaryMode) (u : Nat) : List Nat` and `edgeList (sp : SpaceKind) (r : Nat) (b : BoundaryMode) : List (Nat × Nat)`.
   - Prove `edgeList_in_bounds`: every `(u, v) ∈ edgeList sp r b` satisfies `u < card sp ∧ v < card sp`.
   - Prove `edgeList_chebyshev_bound`: for `morton2d`/`grid2d`/`morton3d`/`grid3d`, every `(u, v) ∈ edgeList sp r b` has Chebyshev distance `≤ r`.
3. **`WrelaLang/DeclModule.lean` (Parametric Modules and Imports):**
   - Support `module Name<type/index/const params> { ... }` and `import "std/geometry.Wrela" as Geom;`.
   - Implement deterministic acyclic `monomorphizeWorld : ModuleGraph → CheckM DeclProg` that expands imports and checks cycle freedom.
   - Prove `monomorphizeWorld_terminates_and_deterministic`.
4. **`WrelaLang/DeclElab.lean` (Bidirectional Type, Effect, Clock, Index, and Blanket Elaborator):**
   - Define `TypedExpr`, `TypedDynStmt`, and `TypedDeclProg` where every expression node carries its verified `DeclTy`, `ClockId`, and `BlanketScope`.
   - Add typed in-bounds index values `idx<Dom>` (`IdxVal`) so sparse gathers (`readout[a, win_col[a, j]]`) stay bounds-free without dynamic checks.
   - Enforce compile-time `BlanketScope` (`blanket(a)`): agent-side `dynamics` can read only `sensorium[a]` and `mind[a, *]`. Reject cross-agent mind reads (`mind[b, *]`) and raw unoccluded world reads at compile time (`§1.4–§1.6`).
   - Check every `call` argument type against parameter types (`shape`, `step`, built-ins).
   - Check `vec3(x, y, z)` requires matching scalar element types and yields `vec3<T>`.
   - Check `match` exhaustiveness and exact variant payload binding types for `enum`.
   - Check `entityField` and `fieldGet` field existence and types for `entity` and `record`.
   - Check `shear` bijectivity (target absent from RHS) and matching operand types (`addEq` on integer/vec3 types; `xorEq` on integer/`hv4k` types).
   - Check `flux f[u -> v] = q` requires `u, v` bound by a `forEdge` over `neighbors(base, ...)` where `f` is indexed by `base` and `q` matches `f`'s integer type.
   - Check Lustre clock compatibility: reject mixed-clock expressions without explicit `hold` (upsample) or `when` (downsample), and check `prev` reads only state-backed fields/entities.
   - Prove `elabDeclProg_sound`: every accepted `TypedDeclProg` satisfies `WellTyped`, `IndexSafe`, `BlanketIsolated`, `ClockConsistent`, `ShearBijective`, `FluxConserving`, and `LocalityBounded`.

#### 5.2.3 Procedural Steps for Phase 34

1. Implement `WrelaLang/Topology.lean` and prove the 3D Morton bijection and Chebyshev neighbor bounds.
2. Add `Span` tracking to `DeclSpanLex.lean` and `DeclSpanParse.lean`.
3. Implement `WrelaLang/DeclModule.lean` for acyclic `module`/`import` monomorphization.
4. Implement `WrelaLang/DeclElab.lean` with full bidirectional type, clock, index, shear, flux, and locality checking.
5. Update `cartridges/showcase/SimWorld.Wrela` so `body.pos` and `body.vel` use `vec3<fix16>`, `body.belief` uses `hv4k`, and `threshold_in`/`telemetry` use `Msg`.
6. Add negative test fixtures for every diagnostic code. Cover type mismatches, blanket breaches, bad indices, clock crossings, and cyclic imports.
7. Run `cd spec && lake build && ./check-axioms.sh`.

#### 5.2.4 Phase 34 Exit Gate

- `DeclElab` rejects passing `i32` to `shape(p: vec3<fix16>)` and rejects cross-agent `mind[b, *]` reads inside `blanket(a)` with exact byte-spanned `Diag` errors.
- Every `cartridges/std/*.Wrela`, `cartridges/bench_v2/*.Wrela`, and `cartridges/showcase/SimWorld.Wrela` elaborates cleanly into `TypedDeclProg`.
- All new theorems register in `Audit.lean` within the three core axioms.

---

### 5.3 Phase 35: Unified Multi-Word SoA Layout and True Domain Semantics

#### 5.3.1 Objective

Make `SoaLayout` (promoted from `DeclAbi.lean`) the single memory layout engine for `.Wrela 2.0`.
Replace every stubbed 1D/counter lowering in `DeclLower` with true 3D, multi-word, active-pool, ring-channel, and manifest-backed semantics.

#### 5.3.2 Lean Specifications (`WrelaLang`)

1. **`WrelaLang/SoaLayout.lean` (Single Authoritative Layout Engine):**
   - Allocate every `field`, `entity` column, `pool`, `channel`, and baked `table` directly via `flattenDeclTyCols` from `DeclAbi.lean`:
     - `vec3<T>` allocates three 64-byte-aligned SoA columns (`.x`, `.y`, `.z`) of exact `T` width.
     - `fiber8<T>` allocates a contiguous 8-lane vector per element (`fiber8<i16>` = 16 B = `1 × v128`; `fiber8<i32>` = 32 B = `2 × vec4<u32>`) for register-native `WHT-8`, `Octonion`, and `E8` operations.
     - `leech24` allocates three contiguous `fiber8<i16>` blocks (`48 B`) for Turyn/Golay `3 × 8D` storage and multi-modal sensory fibers.
     - `record { f1: T1; ... }` allocates one 64-byte-aligned column per leaf field.
     - `enum` allocates `.tag` (`u32`) plus exact-sized `.payload` byte column.
     - `hv4k` allocates 512-byte (32 × `v128`) contiguous slices per index.
     - `pool P = active(max: M)` allocates `[count: u32, freeHead: u32, activeMask: bitset(M), freeNext[M]: u32, gen[M]: u32]` with deterministic `O(1)` free-list `spawn` and `retire`.
     - `channel C[cap: K] : T @input/@output` allocates `[head: u32, tail: u32, count: u32]` plus SoA leaf columns of length `K` in `Segment.input` or `Segment.output`.
     - `htable H[cap: N, probe: P] : K -> V` allocates 64-byte-aligned SoA `[keys[N], occupied: bitset(N)]` plus SoA leaf value columns. It supports `65k` lexicons, `131k` propositions, and `262k` Hebbian edges with $O(P)$ termination.
   - Reuse `WrelaCore.MemRegion` lenses for every allocated column.
   - Prove `soaLayout_all_lenses_disjoint_and_inbounds` in one short structural proof.
2. **`WrelaLang/DeclEval.lean` (Honest Reference Operational Semantics on `TypedDeclProg`):**
   - Evaluate `vec3<T>` componentwise (`(x, y, z)` triple), never as `x + y + z`.
   - Evaluate 3D `shape` CSG primitives on real 3D coordinates `(px, py, pz)` in `fix16` Q8.8:
     - `box(hx, hy, hz)`: exact 3D Chebyshev/Manhattan or integer-approximated Euclidean box SDF `max(|px|-hx, |py|-hy, |pz|-hz)` (documented and frozen in spec).
     - `sphere(r)`: exact integer-sqrt (`isqrt`) 3D distance `isqrt(px^2 + py^2 + pz^2) - r` with proved `isqrt` monotonicity and 1-Lipschitz safety (`sdf_step_safe_3d`).
     - `move(dx, dy, dz)` and `rotor(pga16)`: exact `Pga16` rigid coordinate transform on `(px, py, pz)`.
     - `rep(rx, ry, rz)`: per-axis periodic folding on `px, py, pz`.
     - `a | b` = `min`, `a & b` = `max`, `a \ b` = `max(a, -b)`.
     - `sdf_raymarch(shape, origin, dir, max_steps)`: bounded pure raymarcher for exact physical LOS occlusion (vision, sonar, acoustic hearing, and pointed referents).
   - Evaluate `hv4k` VSA intrinsics (`xor_bind`, `permute(k)`, `popcnt`, `hamming`, `bundle_maj`) over exact 512-byte bitvectors (`32 × v128`).
   - Evaluate `q15` complex phasor ops (`chi = 32` branches) and real local `sheaf_h1` over witnessed `Topology` edges.
   - Evaluate `HTable` `ht_get` and `ht_put` with bounded linear/Robin-Hood probing (`≤ P` steps, deterministic overflow handling).
   - Evaluate `forEdge (u, v) : Edge` over exact `Topology.edgeList` (true 3D Morton neighbors).
   - Evaluate `for a : Pool` strictly over elements with `activeMask[a] = 1`.
   - Evaluate `pushChan` (bounded drop-on-full or saturated count) and `popChan` (advancing `head` and returning `Option<T>`).
   - Evaluate `soacMap` (produces typed array), `soacReduce` (folds associative-commutative op), `soacScan` (exclusive/inclusive prefix array), and `soacScatter` (associative-commutative indexed accumulation).
   - Evaluate `hold(e)` by reading the last cached tick value from a dedicated clock-crossing shadow slot in `Segment.state`.
   - Replace hardcoded `cortex` stub with importable stdlib modules (`std/cortex.Wrela`, `std/e8.Wrela`, `std/wht.Wrela`, `std/htable.Wrela`, `std/vsa.Wrela`, `std/observe.Wrela`) built from typed fields, `HTable`, `hv4k`, `idx<Dom>`, and multi-rate `dynamics`.
   - Define a pure-integer reference pixel evaluator `evalExactFrame (p : TypedDeclProg) (m : Mem) (pose : Pga16Motor) (w h : Nat)` over 3D `sdf_raymarch` and `shape` shading, yielding deterministic `RGB8` bytes and a canonical `frameHash`.
3. **`WrelaLang/CartridgeManifest.lean`:**
   - Emit a deterministic `CartridgeManifest` through `WrelaCore.Codec` and JSON.
   - Include `MemoryLayout`, each named `SoaColumn`, each `channel`, each `probe`, each `cold_bank` (`formula_slab`) descriptor, each `ObservePipe` resolution descriptor (packed `RGBA8` and WHT pyramid buffers), each `law` status, and a 64-bit `abiHash`.

#### 5.3.3 Procedural Steps for Phase 35

1. Promote `DeclAbi.lean` into `WrelaLang/SoaLayout.lean` using `WrelaCore.MemRegion` lenses.
2. Implement `WrelaLang/DeclEval.lean` for true 3D `vec3`, 3D `shape`, `evalExactFrame`, 3D `Topology`, active pools, ring channels, SOACs, and `hold`.
3. Implement `WrelaLang/CartridgeManifest.lean` with `Codec` round-trip proof.
4. Rewrite `cartridges/std/` (`geometry`, `lattice`, `physics`, `cortex`, `htable`, `vsa`, `observe`) as real importable `module` files.
5. Verify anti-vacuity witnesses for 3D SDF LOS, `HTable` probes, active pools, ring channels, `q15` phasors, and 512-byte `hv4k` VSA ops.
6. Run `cd spec && lake build && ./check-axioms.sh`.

#### 5.3.4 Phase 35 Exit Gate

- Zero fields or entities collapse to 4-byte `i32` approximations.
- `vec3(1, 2, 3).y` evaluates to `2`, not `6`.
- `forEdge` on `morton3d(4)` visits all real 3D neighbors within Chebyshev radius `r`.
- `CartridgeManifest` round-trips identically through `WrelaCore.Codec`.

---

### 5.4 Phase 36: `ParIR` — Single Data-Parallel, Optimization, Verification, and AD Bridge

#### 5.4.1 Objective

Eliminate all five sidecar islands (`DeclWgslPar`, `DeclPolyTile`, `DeclSimd`, `DeclVerify`, `DeclAD`) by routing every compilation, schedule, verification, and differentiation pass through ONE high-level IR: `ParIR`.

#### 5.4.2 `ParIR` Design (`WrelaIR/ParIR.lean`)

Define `ParIR` as a small, strictly typed sequence of barrier-separated parallel phases over `SoaLayout` columns:

```lean
inductive ParStmt where
  | parMap       (dom : SpaceKind) (activePool? : Option PoolSlot) (inputs : List ColRef) (outputs : List ColRef) (kernel : PureKernel)
  | parShear     (dom : SpaceKind) (activePool? : Option PoolSlot) (target : ColRef) (op : ShearOp) (rhs : PureKernel)
  | parEdgeFlux  (topo : Topology) (field : ColRef) (amount : PureKernel)
  | parStencil   (topo : Topology) (radius : Nat) (src dst : ColRef) (kernel : StencilKernel) (tileCert? : Option PolyTileCert := none)
  | parReduce    (dom : SpaceKind) (op : ACBinOp) (init : Val) (src : PureKernel) (dst : ScalarSlot)
  | parScan      (dom : SpaceKind) (op : ACBinOp) (init : Val) (src : PureKernel) (dst : ColRef)
  | parScatter   (dom : SpaceKind) (op : ACBinOp) (dst : ColRef) (idxKernel valKernel : PureKernel)
  | parTopK      (dom : SpaceKind) (k : Nat) (scores : ColRef) (winners : ColRef)
  | parLinearOp  (op : LinearOpKind) (table : TableRef) (src dst : ColRef)  -- fwht | blockSparseE8 | ttContract | turynLeech24 | octSpin8
  | coldSlabRead (bank : SlabBank) (blockIdx : PureKernel) (delayTicks : Nat) (dst : ColRef)
  | parSpeculate (fast : ParStmt) (syndrome : PureKernel) (exact : ParStmt) (eps : Nat)
  | snapshot     (srcCols : List ColRef) (scratchCols : List ColRef)
  | clockGate    (clk : ClockCond) (body : List ParStmt)
  | seqKernel    (body : SeqKernel)   -- bounded channels, HTable probes, pool spawn/retire, repeat(max: K)
```

Define exact deterministic operational semantics `evalParIR : ParProg → Mem → Option (Mem × BitVec 128)`.
Prove `lowerToParIR_sound`: for every elaborated `TypedDeclProg`, `evalParIR (lowerToParIR p) m = evalDeclStep p m` bit-for-bit!

#### 5.4.3 Rebasing All Sidecars and Cognitive Primitives onto `ParIR`

1. **Parallel `@workgroup_size(256)` WebGPU (`WrelaBackends/ParToWgsl.lean`):**
   - Lower every `ParStmt` directly to barrier-separated `@workgroup_size(256)` `WgslIR` passes.
   - Lower `parTopK` to deterministic tie-broken `var<workgroup>` top-`k` selection (homeostatic `k`-WTA).
   - Lower `parLinearOp` to `var<workgroup>` butterfly FWHT (`O(N log N)`), factored Tensor-Train, and E8 swizzle-LUT shaders (`FormulaBank`).
   - Lower `parSpeculate` using workgroup/subgroup `atomicOr` ballots (`DefectM` fast-path and zero-SSD cold-slab bypass).
   - Prove `parToWgsl_matches_evalParIR`: under ANY `List.Perm` thread and workgroup schedule, `evalWgslPar` equals `evalParIR` (and therefore equals `evalDeclStep`!).
2. **Certified Polyhedral Time-Skewed SRAM Tiling (`WrelaIR/ParPolyTile.lean`):**
   - Instantiate `CertChecker (ParProg × Nat) PolyTileCert` directly on a `parStencil` (or `parEdgeFlux` on a `grid3d`/`morton3d` stencil) node inside `ParProg`!
   - Verify that `cert.grid*`, `cert.haloRadius`, and stencil weights match the actual `ParStmt` in `p` (closing the Phase 30 gap where `PolyTileCert` ignored `p`).
   - Attach the verified `PolyTileCert` (`tileCert? := some cert`) onto the `parStencil` node to execute `K` ticks in `≤ 16,384` B `var<workgroup>` SRAM while keeping `ParStmt` frozen at 14 constructors.
   - Prove `parPolyTile_sound`: one `K`-step tiled dispatch equals `K` sequential `evalParIR` ticks!
3. **Certified `v128` SIMD Vectorization (`WrelaIR/ParToScalar.lean`):**
   - Lower contiguous `parMap`, `parShear`, `parReduce`, `parLinearOp`, and `hv4k` nodes into vectorized `v128` main loops (`i8x16`, `i16x8`, `i32x4`).
   - Emit the matching scalar tail loop inside the same `ScalarIR` function. Remove all detached micro-modules.
   - Prove `parToScalar_simd_exact`: the vectorized `ScalarIR` equals `evalParIR` for every cardinality `N ≥ 0`.
4. **Inductive Law Verification (`WrelaVerify/ParLawVerify.lean`):**
   - Check `FarkasInductiveCert`, `SosLyapunovCert`, and `FluxConservationCert` directly against `ParProg` nodes (`parEdgeFlux` proves conservation by structural inspection of `ParStmt`).
   - Prove `parLawCert_sound`: every discharged `law` holds for all `t : Nat` under `evalParIR` and `evalDeclStep`.
5. **Certified $O(1)$-Memory Nonlinear & Blanket-Safe Reversible AD (`WrelaVerify/ParAD.lean`):**
   - Implement `adTransformParIR : ParProg → ProbeName → CheckM ParProg` over nonlinear symplectic shears (`q += f(p)`), `parEdgeFlux`, and `parLinearOp` (self-adjoint `fwht`, `ttContract`, `blockSparseE8`).
   - Support piecewise-linear `clamp`/ReLU adjoints by recording 1-bit sign masks onto `LandauerTape`.
   - Enforce `BlanketScope` via explicit `ADMode`: `ADMode.agentInternal` accepts ONLY agent-internal models and rejects differentiation through external world physics (`§1.6`); `ADMode.offlineDistill` is strictly forbidden inside runtime `dynamics` and reserved for offline `FormulaBank` operator distillation.
   - Preserve loop structure instead of unrolling scalar indices so `65,536+`-column cortical models keep `O(1)` state memory.
   - Prove `parAD_reconstructs_state`, `parAD_exact_jacobian`, `parAD_blanket_safe`, and `parAD_memory_constant`.
6. **Rebasing `DeclGodel` (`GodelSwitch`), `LightCone`, and Real `tune` Schedules:**
   - Rebase `DeclGodel` onto `ParIR` + `CartridgeManifest.abiHash` so live self-modification preserves `SoaLayout` ABI, Layer-A `floor_guard`, and transitive `law`s.
   - Rebase `LightCone` async region ticking (`dist(A, B) > 2 * r_step * k`) as a certified `ParIR → ParIR` schedule over `Topology`.
   - Compile `tune` directives (`poly_tile`, `light_cone`, `simd_width`, `wgsl_workgroup`, `fuse`) into certified `ParIR → ParIR` passes.
   - Delete synthetic toy solvers in `crates/wrela-tune/src/decl_dispatch.rs:157-360` and replace them with real `ParIR` certificate searchers.
7. **Unified Multi-Resolution `ObservePipe` and `ScanoutCert` (`WrelaIR/ParObserve.lean`):**
   - Express `ObservePipe` strictly through the frozen 14 `ParStmt` nodes (`parMap`, `parSpeculate`, `parLinearOp(fwht)`, `parTiledStencil`) with zero new IR primitives and zero sidecars.
   - Instantiate `CertChecker (ParProg × ObserveTarget) ScanoutCert` to verify four guarantees:
     1. **Read-Only Non-Interference:** `ObservePipe` binds `seg_state` strictly read-only and leaves `stateHash` bit-identical.
     2. **Spatial-Resolution SRAM Fusion:** Coarse-to-fine tiling, `dot4I8Packed` upscaling, and integer sRGB LUT packing execute inside `≤ 16,384 B` `var<workgroup>` SRAM without intermediate 4K VRAM round-trips.
     3. **Multi-Resolution `DefectM` Soundness:** Exact cone/interval tile collapse proves `ε = 0` bit-identical RGB bytes, while perceptual upscaling proves `L∞ ≤ δ` RGB LSBs against `evalExactFrame` whenever `delta == 0#32`, falling back to native resolution where `delta != 0#32`.
     4. **Observational and Blanket Occlusion Equivalence (`State / ~_obs`):** Perturbing any object outside the raymarch LOS causal cone leaves `ObservePipe` output bit-identical. Combined with `BlanketScope`, this certifies blind controls (*Stone-Wall Occluded*, *Out-of-Range*) at compile time.
   - Unify agent vision and human scanout through one resolution-polymorphic pipeline:
     - **Agent `sensorium[a]`** runs foveated multi-resolution LOS and 2D WHT tiles (`parLinearOp fwht`) directly into `TierLCortexLive` SRAM without RGB materialization.
     - **Human scanout** runs the same `ObservePipe` at display resolution (`720p/1080p → 4K`), decoding WHT tiles into a packed `u32` `RGBA8` storage buffer for float-free `copyBufferToTexture` presentation.
     - **Multi-rate predictive coding and inspection:** `AgentMindV2` aligns `@slow` coarse WHT predictions and `@fast` residual defect predictions with internal `ParAD`, and human scanout renders `mind[a].predicted_sensorium` through the same verified WHT-to-RGB decoder.

#### 5.4.4 Procedural Steps for Phase 36

1. Implement `WrelaIR/ParIR.lean` and `WrelaIR/ParLower.lean` with `lowerToParIR_sound`.
2. Rebase `DeclWgslPar`, `DeclPolyTile`, and `DeclSimd` onto `ParIR` as real passes.
3. Implement `WrelaIR/ParObserve.lean` and `ScanoutCert` over the frozen 14 `ParStmt` nodes.
4. Rebase `DeclVerify` and `DeclAD` onto `ParIR` using `WrelaCore.Cert` and `WrelaCore.MemRegion`.
5. Replace synthetic pass logic in `crates/wrela-tune/src/decl_dispatch.rs` with real `ParIR` certificate dispatch.
6. Run `cd spec && lake build && ./check-axioms.sh && cargo test --offline`.

#### 5.4.5 Phase 36 Exit Gate

- `EndToEndArtifact` contains ZERO detached sidecar fields (`simdLoops`, unlinked `parWgsl?`, unlinked `polyTile?`).
- Compiled `wasmBytes` contains real `v128` SIMD instructions for eligible SoA loops, proved bit-exact against `evalDeclStep`.
- `PolyTileCert` rejects any certificate whose grid, radius, or weights differ from the source `.Wrela` stencil.
- Verify laws and AD on the same `ParIR` semantics for the larger worlds. Retain previously verified cases.

---

### 5.5 Phase 37: True SSA `ScalarIR`, Real `egg` Optimization, and Certified WGSL Text Closure

#### 5.5.1 Objective

Replace the redundant `CoreAST` + isomorphic `Rvsdg` pair with one true SSA/dataflow `ScalarIR` (Reissmann et al. 2020).
Close the WGSL text round-trip gap so the top-level theorem covers raw `.wasm` bytes AND raw `.wgsl` text with zero seams.

#### 5.5.2 Lean Specifications (`WrelaIR` & `WrelaBackends`)

1. **`WrelaIR/ScalarIR.lean` (True SSA RVSDG):**
   - Represent each function body as a list of SSA bindings `let v_i : Ty := op(args...)` plus explicit memory state token `σ` threading side-effecting `load`/`store` operations.
   - Model structured regions with explicit input/output value lists:
     - `gamma (cond : ValId) (thenRegion elseRegion : Region) (outs : List Ty)`
     - `theta (initArgs : List ValId) (body : Region) (condOut : ValId) (nextArgs : List ValId)`
   - Include native `v128` vector loads, stores, and lane ops as first-class SSA ops.
   - Prove SSA well-formedness (`ScalarIR.WF`: every `ValId` is defined strictly before use) and deterministic evaluation `evalScalarIR`.
2. **`WrelaIR/ScalarRewrites.lean` (Real Optimizing Passes, Zero Toy Rewrites):**
   - Implement and prove soundness for real compiler passes on `ScalarIR`:
     1. Pure value-graph CSE / GVN (trivial in SSA without dominance frontiers).
     2. Loop-invariant code motion (`theta` invariant hoisting).
     3. Dead-node and dead-store elimination (using `WrelaCore.MemRegion` disjointness).
     4. Interval range and demanded-bits narrowing (migrating `IntervalOpt.lean` and `FrontierAlgebra.lean` onto `ScalarIR` to eliminate redundant masks, clamps, and widenings).
     5. Strength reduction (magic division, power-of-two shifts, multiply-add/sub canonicalization, `v128` swizzle/XOR fusion).
   - Export the complete certified rule catalog and wire schema directly from Lean (`wrela-codegen`) to generate `crates/wrela-tune/src/generated_rules.rs` (eliminating manual drift with 3,333-line `egraph.rs`).
3. **`WrelaBackends/WgslCodec.lean` (Closing the WGSL Text Gap):**
   - Replace the 1-to-1 `CoreAST` rename in `CompileWgsl.lean` with a concrete `WgslIR` representing actual pure-integer W3C WGSL: multi-entry `@compute` modules, 3D `@workgroup_size(wx, wy, wz)`, `@group(0) @binding(i) var<storage, read|read_write>`, `var<workgroup>`, `workgroupBarrier()`, `atomicAdd`/`atomicOr`, `countLeadingZeros`, `countOneBits`, `select`, and `u32`/`i32`/`vec4<u32>`.
   - Implement `emitWgslText : WgslIR → String` and `decodeWgslText : String → Option WgslIR`.
   - Prove **`decode_emit_wgsl`**: `wellFormedWgsl sh = true → decodeWgslText (emitWgslText sh) = some sh`!
   - Prove **`wgsl_text_zero_float`**: `wellFormedWgsl sh = true → wgslTextZeroFloatAudit (emitWgslText sh) = true`!
4. **`WrelaVerify/EndToEndV2.lean` (Single True Zero-Gap Theorem):**
   - Compose `compileWrelaV2 : ByteArray → ScheduleBundle → CheckM CompiledCartridge`.
   - Prove **`wrela_v2_end_to_end_sound`**: if `compileWrelaV2 src sched = .ok cart`, then for every well-formed initial memory `m0` matching `cart.manifest.layout` and every tick horizon `T ≥ 1`:
     1. `decodeAuditWasm cart.wasmBytes = some wmod` and `passesBinaryAudit cart.wasmBytes = true`.
     2. `decodeWgslText cart.wgslText = some gmod` and `wgslTextZeroFloatAudit cart.wgslText = true`.
     3. `evalDeclSteps cart.typedProg m0 T`, `evalParIRSteps cart.parProg m0 T`, `evalWasmStepTicks wmod ... T`, and `evalWgslParTicks gmod ... T` (under ANY `List.Perm` GPU workgroup schedule) produce **bit-identical** `state`, `output`, `stateHash`, and return values.
     4. Every `law` and `probe` is strictly non-interfering, and every discharged `law` holds unconditionally for all `t : Nat`.
     5. Replacing `tune` blocks leaves all observable semantics bit-identical.
     6. For every certified `ObservePipe` target `(pose, W, H, ScanoutCert)` and every `List.Perm` GPU workgroup schedule, executing the compiled observe WGSL leaves `stateHash` unchanged, matches `evalExactFrame` within its certified `DefectM` bound (`ε = 0` or `L∞ ≤ δ` RGB LSBs), yields bit-identical `frameHash` across Wasm and WebGPU, and preserves `BlanketScope` occlusion invariance (perturbations outside the LOS causal cone leave `sensorium[a]` and `AgentMindV2` bit-identical).

#### 5.5.3 Procedural Steps for Phase 37

1. Implement `WrelaIR/ScalarIR.lean` and lower `ParIR → ScalarIR → AuditWasm`.
2. Implement SSA CSE, LICM, DSE, interval/demanded-bits, and strength-reduction passes in `WrelaIR/ScalarRewrites.lean`.
3. Add a Lean-to-Rust rule-schema generator and update `crates/wrela-tune/src/egraph.rs` to consume the generated table.
4. Implement `WrelaBackends/WgslCodec.lean` and prove `decode_emit_wgsl` and `wgsl_text_zero_float`.
5. Implement `WrelaVerify/EndToEndV2.lean` and register `wrela_v2_end_to_end_sound` in `Audit.lean`.
6. Run `cd spec && lake build && ./check-axioms.sh && cargo test --offline`.

#### 5.5.4 Phase 37 Exit Gate

- Both `.wasm` binary bytes AND `.wgsl` shader text have kernel-checked encode/decode round-trip proofs.
- `wrela_v2_end_to_end_sound` closes the entire chain from raw ASCII bytes to Wasm bytes and WGSL text with zero sidecars and zero extra axioms.
- Real `.Wrela 2.0` kernels (with zero planted `+ 0` noise) show measurable fuel reduction from SSA CSE, LICM, interval narrowing, and `v128` vectorization.

---

### 5.6 Phase 38: Binary-Framed `wrela-oracle` Worker, Manifest-Driven Runtime, `wrela check`, and `wrela inspect`

#### 5.6.1 Objective

Replace hand-concatenated JSON subprocess calls with a single binary-framed `wrela-oracle` worker protocol (`OracleFrame`).
Remove hardcoded segment offsets in Rust runtimes, and ship fast `wrela check` and `wrela inspect` devloop commands.

#### 5.6.2 Architecture

1. **Binary-Framed Persistent `wrela-oracle` Worker (`spec/WrelaSpec/Cli.lean` + `crates/wrela-tune/src/oracle.rs`):**
   - Define one tagged binary `OracleFrame` protocol over `WrelaCore.Codec` (`check`, `inspect`, `compile`, `prove`, `lower_adjoint`, `verify_cert`).
   - Frame every message on `stdin`/`stdout` with a 4-byte little-endian length prefix and explicit `0xFFFF_FFFF` shutdown sentinel (matching `crates/wrela-exec/src/main.rs`).
   - Reject oversized frames before allocation. Eliminate all hand-escaped JSON string concatenation in `Cli.lean`.
   - Reuse one persistent `OracleWorker` across `wrela-tune`, `wrela mine`, and multi-step `wrela-cli` flows (`< 0.1 ms` warm round-trip, zero `unsafe` C-FFI, zero C++ linker coupling).
   - Keep direct CLI subcommands on `wrela-oracle` as thin one-shot wrappers over the same dispatch function (~3.7 ms cold).
2. **Manifest-Driven Runtime (`wrela-host`, `wrela-gpu`, `wrela-web`):**
   - Load `CartridgeManifest` alongside `.wasm` and `.wgsl` bytes.
   - Expose typed named accessors on `WrelaInstance` and `WrelaGpuSession`:
     - `instance.read_field::<Vec3Fix16>("body.pos", idx)`
     - `instance.push_channel("threshold_in", &msg_bytes)`
     - `instance.read_probe("total_pos")`
   - Verify `manifest.abi_hash` against the compiled module before execution.
   - Replace the hand-written `PERCEPTUAL_4K_SDF_WGSL` string in `crates/wrela-gpu/src/sdf_observe.rs` with the Lean-compiled `ObservePipe` WGSL artifact. Present the packed `u32` `RGBA8` output buffer to the swapchain via raw `copyBufferToTexture` so zero float shaders run anywhere in the pipeline.
3. **Interactive Devloop (`wrela check` and `wrela inspect`):**
   - `wrela check <file.Wrela>`: print ANSI spanned diagnostics with source lines, carets, error codes, and fix hints in `< 5 ms`.
   - `wrela inspect <file.Wrela> --stage <elab|abi|par|observe|ssa|wasm|wgsl|laws>`: print the `SoaLayout` table, `ParIR` passes, `ObservePipe` resolution pyramids and `DefectM` bounds, `v128` vectorization status, `var<workgroup>` SRAM bytes, and `PROVED ∀t` vs `RUNTIME-DST` badges.

#### 5.6.3 Procedural Steps for Phase 38

1. Define `OracleFrame` request and response types with `WrelaCore.Codec` round-trip proofs in Lean.
2. Refactor `spec/WrelaSpec/Cli.lean` into a thin framed binary worker plus one-shot CLI wrapper.
3. Update `crates/wrela-tune/src/oracle.rs` to decode `OracleFrame` directly and pool persistent `OracleWorker` sessions.
4. Remove hand-rolled JSON parsing and ad-hoc subprocess spawns from `crates/wrela-cli` and `crates/wrela-tune`.
5. Add `CartridgeManifest` typed accessors to `wrela-host`, `wrela-gpu`, and `wrela-web`.
6. Replace the hand-written WGSL string in `crates/wrela-gpu/src/sdf_observe.rs` with the compiled `ObservePipe` artifact and `copyBufferToTexture` scanout path.
7. Implement `wrela check` and `wrela inspect` in `crates/wrela-cli`.
8. Add E2E tests for `OracleFrame` round-trips, worker-vs-oneshot bit parity, `ObservePipe` `frameHash` parity, manifest accessors, and spanned diagnostic formatting.

#### 5.6.4 Phase 38 Exit Gate

- Persistent `OracleWorker` executes warm `check` and `verify_cert` calls in `< 0.5 ms` with zero `unsafe` FFI code.
- Worker mode and one-shot mode emit bit-identical `.wasm`, `.wgsl`, and `CartridgeManifest` bytes across all cartridges and 500 random worlds.
- The framed worker and one-shot CLI in `spec/WrelaSpec/Cli.lean` share command semantics and return consistent diagnostics.
- `wrela-host`, `wrela-gpu`, and `wrela-web` pass tests using named manifest lookups with zero hardcoded field byte offsets.

---

### 5.7 Phase 39: Honest Benchmarks, Legacy Pruning, and Final Verification Closure

#### 5.7.1 Objective

Remove every planted toy artifact and dead legacy path.
Upgrade `SimWorld.Wrela` and the benchmark suite to real multi-word 3D workloads.
Publish an honest hardware-verified report.

#### 5.7.2 Deliverables

1. **Honest `cartridges/showcase/SimWorld.Wrela`:**
   - Import `std/geometry.Wrela`, `std/physics.Wrela`, and `std/cortex.Wrela`.
   - Use real `vec3<fix16>` `pos`/`vel`, real 3D CSG `shape room`, real `enum Msg` channels, and real `hv4k` belief vectors.
   - Use real `morton3d` 3D heat diffusion, active-filtered `pool Agent`, and statically discharged `law energy_closed`. Keep zero planted dead math.
2. **Honest Benchmark Suite (`cartridges/bench_v2/`):**
   - `stencil3d_64.Wrela`: 64×64×64 (`262,144`-cell) 3D heat/wave stencil benchmarking `K`-step time-skewed `var<workgroup>` SRAM vs untiled `@workgroup_size(256)` vs Wasmtime `v128` SIMD vs scalar Wasmtime.
   - `sdf_raymarch3d.Wrela`: true 3D `vec3<fix16>` CSG raymarching with `isqrt` spheres, boxes, `Pga16` rotors, and `rep`.
   - `particles_soa.Wrela`: active `pool` `spawn`/`retire` + symplectic `vec3<fix16>` shear dynamics (`v128` SIMD + `@workgroup_size(256)` GPU).
   - `hv4k_bundle.Wrela`: 4096-bit hypervector XOR-bind, popcount bundling (`32 × v128`), and `HTable` sparse lookup.
   - `rev_ad_fit.Wrela`: 1,000-tick $O(1)$-memory nonlinear reversible AD over symplectic `parShear` + `fwht` + `LandauerTape` clamps.
3. **Clean-Slate Cognitive Showcase (`cartridges/showcase/EmbodiedWorld.Wrela` + `AgentMindV2.Wrela`):**
   - Build a continuous 3D SDF multi-biome world with conserved `morton3d` light, heat, acoustic, and scent fields plus raymarched LOS occlusion.
   - Port unified `AgentMind v2` using only `21` raw body+sense commands and compile-time `BlanketScope` isolation.
   - Unify agent foveated vision (`16×16 → 64×64` WHT/LOS into `sensorium[a]`) and human 4K scanout (`1080p → 4K` packed `RGBA8`) on `std/observe.Wrela` (`ObservePipe`). Support rendering `mind[a].predicted_sensorium` through the same verified WHT-to-RGB decoder.
   - Wire `TierLCortexLive` (`parTopK` + `parLinearOp` consuming WHT tiles directly in SRAM), `DirectColReadout` (`idx<Col>`), `EmbodiedNeuroSymbolicCore` (`HTable` + `hv4k` + `q15` phasors), `WorkingMemorySubgoalStack`, internal `ParAD`, `MoralMindState`, and Layer-A `floor_guard`.
   - Verify all blind controls (Empty Room, Stone-Wall Occluded, Out-of-Range) on one unified CPU+GPU engine with `0 mJ` compile-time proofs (`wrela prove` + `ScanoutCert` LOS observational equivalence) and bit-exact `frameHash` parity across Wasmtime and Apple M4 Metal.
4. **Legacy Pruning & Hygiene:**
   - Remove deprecated 1.0 imperative surface parser and renderer bloat. Port useful regression cases to the current language and remove dependencies on obsolete interfaces.
   - Remove synthetic `wrelac.Wrela` `+ 0 * 1 ^ 0` loops and replace them with a real `.Wrela 2.0` SSA peephole pass cartridge.
5. **Final Verification Report (`docs/WRELA_DEEP_ARCHITECTURE_REPORT.md`):**
   - Record incremental `lake build` times, warm/cold compile latency, theorem counts, and axiom footprints.
   - Record 6-way hardware parity (`TypedDecl`, `ParIR`, `AuditWasm`, Wasmtime `v128`, Metal `@workgroup_size(256)`, and `K`-step SRAM), real speedups, and a plain **Welfare & Honesty Check** line.

#### 5.7.3 Procedural Steps for Phase 39

1. Remove all planted dead arithmetic from `cartridges/`.
2. Update `SimWorld.Wrela` and add the five honest benchmark cartridges.
3. Prune obsolete sidecar modules and update `Audit.lean` and `check-axioms.sh`.
4. Run the full 6-way hardware parity and benchmark suite on Apple Silicon Metal and Wasmtime.
5. Write `docs/WRELA_DEEP_ARCHITECTURE_REPORT.md`.

#### 5.7.4 Phase 39 Exit Gate

- Zero occurrences of planted `((... + 0) * 1) ^ 0` patterns in `cartridges/`.
- `cd spec && lake build && ./check-axioms.sh` passes with zero forbidden tokens and strict 3-axiom compliance.
- `cargo test --offline` passes 100% of unit and E2E tests, including 6-way bit-exact parity across `SimWorld.Wrela`, all five honest benchmarks, and 500 random worlds.
- Prove strictly stronger end-to-end properties than the Phase 32 baseline. Identify the additional guarantees, their accepted inputs and reachable witnesses. Preserve prior coverage.

---

## 6. Risk Controls and Migration Discipline

| Risk | Mitigation |
|---|---|
| Binary `OracleFrame` protocol drift between Lean and Rust | Generate the Rust `OracleFrame` codec types directly from Lean (`wrela-codegen`) and test round-trips in CI. |
| Large proof regressions while swapping `DeclLower` to `SoaLayout` and `ParIR` | Port Phase 32 regression cases to current interfaces during Phases 34–36; switch the default pipeline only when `ParIR` passes 100% of E2E tests. |
| WGSL text parser (`decodeWgslText`) complexity | Restrict `emitWgslText` to one canonical, deterministic, parenthesis-explicit grammar so `decodeWgslText` stays LL(1). |
| `ParIR` explosion from too many ad-hoc combinators | Freeze `ParStmt` to the 14 orthogonal nodes in Section 5.4.2; express domain libraries (`cortex`, `e8`, `wht`, `vsa`, `htable`, `physics`, `observe`) as `.Wrela` `module`s instead of new compiler primitives. |
| Interval over-approximation in deep SDF raymarching loops | Use `HoloTree` Lipschitz cone bounds and tile-level `DefectM` fallback in `ScanoutCert` instead of pushing raw `[lo, hi]` interval arithmetic through unbounded `while` loops. |

---

## 7. References

1. X. Leroy and S. Blazy, *Formal Verification of a C-like Memory Model and Its Uses for Verifying Program Transformations*, Journal of Automated Reasoning, 41(1):1–31, 2008.
2. A. W. Appel and S. Blazy, *Separation Logic for Small-step Cminor*, TPHOLs, 2007.
3. A. Paszke, D. Johnson, D. Duvenaud, D. Vytiniotis, A. Radul, M. Johnson, J. Ragan-Kelley, and D. Maclaurin, *Getting to the Point: Index Sets and Parallelism-Preserving Autodiff for Pointful Array Programming*, arXiv:2104.05372, 2021.
4. T. Henriksen, N. G. W. Serup, M. Elsman, F. Henglein, and C. E. Oancea, *Futhark: Purely Functional GPU-Programming with Nested Parallelism and In-Place Array Updates*, PLDI, 2017.
5. N. Halbwachs, P. Caspi, P. Raymond, and D. Pilaud, *The Synchronous Data Flow Programming Language LUSTRE*, Proceedings of the IEEE, 79(9):1305–1320, 1991.
6. J. Ragan-Kelley, C. Barnes, A. Adams, S. Paris, F. Durand, and S. Amarasinghe, *Halide: A Language and Compiler for Optimizing Parallelism, Locality, and Recomputation in Image Processing Pipelines*, PLDI, 2013.
7. N. Reissmann, J. C. Meyer, H. Bahmann, and M. Själander, *RVSDG: An Intermediate Representation for Optimizing Compilers*, ACM TACO, 17(1):1–28, 2020.
8. M. Willsey, C. Nandi, Y. R. Wang, O. Flatt, Z. Tatlock, and P. Panchekha, *egg: Fast and Extensible Equality Saturation*, POPL, 2021.
9. ASD-STE100, *Simplified Technical English*, Aerospace, Security and Defence Industries Association of Europe, Issue 8/9.
