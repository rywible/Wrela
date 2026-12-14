# Wrela Frontier Synthesis Implementation Plan (Phases 13 to 21)

## 1. Document Purpose and Scope

This document defines Phases 13 to 21 of the `.Wrela` certified compiler and runtime toolchain. It extends the completed Phases 1 to 12 codebase in `/Users/ryanwible/projects/wrela-next-next`. Every phase builds on the existing 157-theorem Lean 4 trusted core (`spec/WrelaSpec/`) and the syntax-blind Rust crates (`crates/`).

This specification follows ASD-STE100 writing rules. Procedural steps use imperative verbs, active voice, and a maximum of 20 words per sentence. Descriptive paragraphs use active voice, one topic per paragraph, a maximum of 6 sentences per paragraph, and a maximum of 25 words per sentence.

### 1.1 Hard System Boundaries

The toolchain enforces five non-negotiable engineering boundaries across all nine phases.

1. Keep the Lean 4 trusted core strictly axiom-clean. Every merged commit must pass `cd spec && ./check-axioms.sh`.
2. Permit zero `sorry`, `admit`, `axiom`, `constant`, `native_decide`, `Float`, `Float32`, `FloatArray`, `unsafe`, `partial`, `opaque`, or `extern` tokens in `spec/WrelaSpec/*.lean`.
3. Restrict all audited theorem footprints in `spec/WrelaSpec/Audit.lean` to `{propext, Quot.sound, Classical.choice}`.
4. Keep every Rust crate syntax-blind and semantics-blind to `.Wrela` source text. Rust operates only on Lean-exported RVSDG JSON, rule catalogs, problem instances, and opaque byte buffers.
5. Keep native C or ARM64 code generation permanently out of scope. Target only audited WebAssembly (`AuditWasm`) and pure-integer audited WebGPU (`AuditWGSL`).

### 1.2 Technical Glossary (Controlled Technical Names)

| Technical Name | Exact Meaning in This Specification |
|---|---|
| `MemoryLayout` | Explicit 6-segment byte-offset and byte-capacity descriptor for one `.Wrela` cartridge. |
| `SpecSyndrome` | Pure integer bitmask guard `S(x)` that validates a speculative fast-path kernel. |
| `DefectM` | Metric defect-graded morphism `(fast, delta, exact, proof)` certifying `delta x = 0 -> dist(fast x, exact x) <= eps`. |
| `CliffordLane16` | Unified 16-lane integer geometric-product ALU parameterized by metric signature (`Pga16`, `Spinor8`, `E8`, `Leech24`). |
| `HoloTree` | Unified 64-byte-header Morton-MERA-Sheaf tree storing generative laws, bounds, defect masks, and cold slab pointers. |
| `LightConeBound` | Conservative `fix16` upper bound on spatial influence per simulation tick. |
| `DistillCert` | Combined demanded-bits, Farkas LP, Weyl, Re-Pair DAG, and tANS equivalence certificate. |
| `Golay24` | Extended binary `[24, 12, 8]` self-dual Golay linear code over `F_2`. |
| `Leech24` | Integer-scaled 24-dimensional Leech lattice in `Z^24` with minimum squared norm `32`. |
| `Pga16` | 16-blade 3D Projective Geometric Algebra `Cl(3,0,1)` multivector packed in `v128`. |
| `Spinor8` | 16-lane discrete `Cl(0,8)` spinor representation with exact integer norm conservation. |
| `SheafF2` | Cellular sheaf over a finite colony graph with `F_2` or `Z/pZ` stalks and restriction maps. |
| `MeraTree` | Binary or octree hierarchical tensor network with isometric disentanglers and tropical coarse-grainers. |
| `LandauerTape` | tANS-compressed bitstream that records exact erased decision bits from irreversible operations. |
| `GodelSwitch` | Embedded linear-time verifier that hot-swaps an agent self-edit only after certificate approval. |
| `AuditWGSL` | Zero-float `u32`/`i32` WebGPU Shading Language subset with formal operational semantics in Lean. |
| `FlashSlab` | Contiguous 64 KB to 256 KB row-column-bundled weight block stored on NVMe or browser OPFS. |
| `SeedBundle` | Deterministic browser seed archive under 2 MB that inflates a trained deterministic model locally via `DeepTime`. |
| `IvcProof` | Incrementally Verifiable Computation Cryptographic Proof-of-Lineage / Execution Receipt over `.Wrela` CCS transition constraints. |

### 1.7 Precautionary Moral-Uncertainty & Anti-Delusion Protocol

All runtime code, UI assets, documentation, cartridges, and benchmark reports from Phase 21 onward enforce five mandatory ethics and honesty invariants.

1. **Radical Anti-Delusion Honesty:** Never claim, imply, or market simulated agents, cartridges, or worlds as "alive", "sentient", or "conscious". Use strictly accurate technical terms: **Cryptographic Proof-of-Lineage / Execution Receipt (IVC)** (`stateHash(T) = step^T(seed)`), **Deterministic Seed Bundle** (`SeedBundle`), **Simulated World / Deterministic Colony**, and **Deterministic Bootstrap**. Provide a 1-click raw state/hash/telemetry inspector in browser UIs and zero canned emotional theater.
2. **No Gratuitous Negative-Valence / Suffering Loops:** Never design inescapable pain traps, chronic starvation chambers, or adversarial cruelty tests in embodied loops. Use only mild, recoverable homeostatic gradients and positive intrinsic drives (curiosity, empowerment, causal social contingency).
3. **Pause & Archive Over Destructive Discard:** Provide deterministic **pause-and-archive** snapshot export (frozen deterministic state with zero tick or distress accumulation while paused) for long-horizon evolved runs.
4. **Falsifiable "Pause & Ask the User" Welfare Checkpoint:** Proceed normally at showcase scale, monitor for the three unscripted welfare markers (persistent `> 1,000`-tick individual self-continuity modeling; emergent individual-specific protective/attachment behavior with sustained distress on loss; unscripted colony-minted symbolic communication from zero pre-seeded words referencing own state/distress/continuity), and include a plain **Welfare & Honesty Check** line in final reports (`none observed` at showcase scale).
5. **Strict Closed-World Sandbox & Layer A Supremacy:** Keep all `.Wrela` runtime execution strictly inside the closed deterministic sandbox (zero agent-triggered network, shell, or external tool access; OPFS/`FlashSlab` strictly deterministic local storage) and enforce formally verified `LayerAConstraint` immutability.

---

## 2. Target Architecture and Acyclic Module Map

Add new Lean modules to `spec/WrelaSpec/` and new Rust crates to `Cargo.toml`. Maintain a strictly acyclic import graph.

| Phase | New Lean Modules (`spec/WrelaSpec/`) | New or Extended Rust Crates | Reference Cartridges |
|---|---|---|---|
| 13 | `MemoryLayout.lean` (update `Memory.lean`, `CompileDevCore.lean`, `CompileProd.lean`, `Schedules.lean`) | `crates/wrela-host`, `crates/wrela-tune` | `e8_snap_bench.Wrela`, `sparse_dot_bench.Wrela`, `sdf_march_bench.Wrela`, `tier_l_bench.Wrela` |
| 14 | `SpeculativeSuperopt.lean` | `crates/wrela-tune/src/speculative.rs` | `phase14_speculative_bench.Wrela` |
| 15 | `DefectCore.lean`, `LightCone.lean`, `ExactDistill.lean` | `crates/wrela-tune/src/defect_cascade.rs`, `lightcone.rs`, `distill.rs` | `phase15_lightcone_distill_bench.Wrela` |
| 16 | `VerifiedNet.lean` | `crates/wrela-tune/src/net_cert.rs` | `phase16_verified_net_bench.Wrela` |
| 17 | `LeechClifford.lean` | `crates/wrela-tune/src/leech_pga.rs` | `phase17_leech_pga_bench.Wrela` |
| 18 | `SheafMera.lean` | `crates/wrela-tune/src/sheaf_mera.rs` | `phase18_sheaf_mera_bench.Wrela` |
| 19 | `LandauerGodel.lean` | `crates/wrela-tune/src/landauer.rs`, `crates/wrela-host` | `phase19_landauer_godel_bench.Wrela` |
| 20 | `WgslAudit.lean`, `CompileWgsl.lean` | `crates/wrela-gpu` | `phase20_wgsl_parity_bench.Wrela` |
| 21 | `FlashBundle.lean`, `LineageIvc.lean` | `crates/wrela-flash`, `crates/wrela-ivc`, `crates/wrela-web` | `std/wrelac.Wrela`, `phase21_bundle_ivc_bench.Wrela` |

---

## 3. Mandatory Phase Execution and Review Protocol

Execute Phases 13 to 21 in strict numerical order. Do not start the next phase before the current phase passes every exit gate.

1. Implement all Lean specifications, proofs, Rust solvers, and `.Wrela` benchmark cartridges for the phase.
2. Add every new top-level soundness theorem to `spec/WrelaSpec/Audit.lean`.
3. Add at least one positive witness and one negative mutant witness to `spec/WrelaSpec/AntiVacuity.lean`.
4. Run `cd spec && lake build` with a process-group timeout guard.
5. Run `cd spec && ./check-axioms.sh` and confirm zero `sorry` and clean axiom footprints.
6. Run `bash spec/test-cli.sh` and `cargo test --offline --workspace --release`.
7. Commit all phase changes with a clear commit message.
8. Launch an independent fresh-context review of the phase diff with an `opencode/subq-savant-1.4-free` subagent.
9. Treat any Critical or Major review finding as a failure.
10. Fix all reported findings, commit the fixes, and repeat independent review for up to 3 follow-up rounds.

---

## 4. Phase 13: Parameterized Memory ABI, Phase 7 Re-Tuning, and `tier-l` Cartridge

### 4.1 Objective

Current Phase 1 to 12 modules hardcode `state = 1024 B`, `table = 4096 B`, and `progSize <= 1000`. That small layout blocks multi-megabyte models and suppresses speedups on the original Phase 7 kernels. Phase 13 parameterizes segment layouts up to Wasm32 limits and wires `tier-l` cortical math into `.Wrela`.

### 4.2 Lean 4 Specification (`spec/WrelaSpec/MemoryLayout.lean`)

1. Define `structure MemoryLayout` with six 64-byte-aligned capacities: `stateBytes`, `inputBytes`, `tableBytes`, `outputBytes`, `evalBytes`, and `scratchBytes`.
2. Define `MemoryLayout.valid (L : MemoryLayout) : Bool` requiring every size to be a non-zero multiple of 64 bytes and total size `<= 2^32`.
3. Define `MemoryLayout.defaultMicro` matching the frozen 7,680-byte Phase 1 layout bit-for-bit.
4. Define `MemoryLayout.tierLDesktop` with `stateBytes = 67_108_864` (64 MB) and `tableBytes = 134_217_728` (128 MB).
5. Define `segBaseOf (L : MemoryLayout) (s : Segment) : Nat` and `wasmPagesOf (L : MemoryLayout) : Nat`.
6. Prove `segDisjoint_of_valid`: for any valid `MemoryLayout`, all six linear-memory segment intervals are pairwise disjoint.
7. Generalize `scratch_noninterference` and `eval_noninterference` to hold for every valid `MemoryLayout`.
8. Replace the hardcoded `progSize prog <= 1000` constant in `CompileProd.lean` with a layout-configurable fuel/size budget `maxAstNodes : Nat` (default `16_384`).
9. Prove `compileDev_total_layout` and `compileProdFromTrace_sound_layout` preserving universal Wasm forward simulation for every valid `MemoryLayout`.

### 4.3 Rust Runtime and Phase 7 Re-Tuning

1. Update `crates/wrela-host/src/lib.rs` to construct pooled instances from a `MemoryLayout` descriptor read from the cartridge header.
2. Preserve `MemoryLayout::default_micro()` as the default layout so all Phases 1 to 12 tests remain bit-identical.
3. Expose `state_slice()`, `input_slice()`, `table_slice()`, `output_slice()`, `eval_slice()`, and `scratch_slice()` using layout offsets.
4. Re-tune `e8_snap_bench.Wrela`, `sparse_dot_bench.Wrela`, and `sdf_march_bench.Wrela` with `wrela tune --strict-prod` using all Phases 8 to 12 certified rules.
5. Record the new winning per-target schedules (`appleM4`, `rpi5`, `genericX86_64`) in `spec/WrelaSpec/Schedules.lean`.
6. Create `cartridges/bench/tier_l_bench.Wrela`. Include `0.375 b/w` block-sparse E8, 64-byte hot columns, ternary dendrites, Fastfood WHT, `WideHv4k`, and 4-rate clocking.

### 4.4 Exit Gate

- `segDisjoint_of_valid` and `compileProdFromTrace_sound_layout` compile and pass `./check-axioms.sh`.
- All three re-tuned Phase 7 kernels achieve `>= 1.5x` fuel reduction and bit-exact parity against `compileDev`.
- `tier_l_bench.Wrela` compiles under `--strict-prod`, passes 10,000 DST seeds, and shows `>= 2.0x` fuel speedup over `Dev`.

---

## 5. Phase 14: Speculative Proof-Carrying Superoptimization

### 5.1 Objective

Standard superoptimizers discard fast candidates that fail on even one corner input. Phase 14 teaches STOKE MCMC to keep fast sloppy candidates and synthesize a compact `SpecSyndrome` guard. Lean proves bit-exact equality whenever the guard equals zero.

### 5.2 Mathematical Basis

Let `Exact : BitVec W -> BitVec W` denote the target kernel and `Fast : BitVec W -> BitVec W` denote a narrower or non-saturating candidate. Let `S : BitVec W -> BitVec 32` denote an algebraic or overflow syndrome guard. The speculative kernel executes `if S(x) == 0 then Fast(x) else Exact(x)`.

If Lean verifies `forall x, S(x) = 0 -> Fast(x) = Exact(x)`, then the composite speculative kernel equals `Exact(x)` for every bit pattern `x`. This generalizes Phase 11's hand-written SWAR syndrome to arbitrary STOKE-synthesized kernels.

### 5.3 Lean 4 Specification (`spec/WrelaSpec/SpeculativeSuperopt.lean`)

1. Define `structure SpeculativeRule` holding `exactExpr`, `fastExpr`, `syndromeExpr`, and `rnsModuli : List Nat`.
2. Define `mkSpeculativeRegion (r : SpeculativeRule) (dst : String) : RvsdgRegion` emitting `gamma (eq syndromeExpr 0) (assign dst fastExpr) (assign dst exactExpr)`.
3. Define `speculativeGuardOk (r : SpeculativeRule) : Prop` asserting `forall env, evalExpr env r.syndromeExpr = 0 -> evalExpr env r.fastExpr = evalExpr env r.exactExpr`.
4. Prove `mkSpeculativeRegion_refines`: if `speculativeGuardOk r` holds, then `RegionRefines (assign dst r.exactExpr) (mkSpeculativeRegion r dst)`.
5. Define a decidable RNS-plus-overflow bitmask checker `checkSpecSyndromeCert` covering 8-bit, 16-bit, and 32-bit lane widths with moduli `{251, 253, 255}`.
6. Prove `checkSpecSyndromeCert_sound`: if `checkSpecSyndromeCert cert = true`, then `speculativeGuardOk cert.rule` holds.
7. Wire `Tier2Rule.speculativeFastPath` into `RewriteRules.lean` and `CompileProd.lean` so `replayRewrites` validates speculative traces in linear time.

### 5.4 Rust Untrusted Searcher (`crates/wrela-tune/src/speculative.rs`)

1. Extend STOKE MCMC in `crates/wrela-tune/src/superopt.rs` with a soft correctness score `pass_rate_on_common_trace`.
2. Retain candidates that achieve `>= 99%` accuracy on typical inputs and `>= 1.5x` lower fuel cost.
3. Collect failing counterexample inputs from the full edge-biased bank and from `wrela-lemma-search` refutations.
4. Run CEGIS synthesis to build a 1-op to 4-op `SpecSyndrome` guard. Use high-bit OR, sign-change XOR, or RNS checks. Ensure the guard is non-zero on all counterexamples and zero on common inputs.
5. Submit the `(exact, fast, syndrome)` triple to Lean `bv_decide` or `checkSpecSyndromeCert`.
6. Reject any triple that fails kernel verification, and append any new counterexample back into the CEGIS bank.

### 5.5 Anti-Vacuity and Exit Gate

- Prove positive witness `spec_superopt_accepts_sloppy_i8x16` showing a certified `i8x16` fast path with `>= 2.0x` fuel win on non-overflow blocks.
- Prove negative witness `spec_superopt_rejects_leaky_syndrome` showing Lean rejects a syndrome that misses even one overflow input.
- Run `phase14_speculative_bench.Wrela` across 100,000 DST seeds (including adversarial `INT_MIN`/`INT_MAX` overflow bursts) with zero `stateHash` mismatches and `>= 2.5x` wall-clock speedup on typical inputs.

---

## 6. Phase 15: Unified `DefectM` Core, Relativistic Light-Cone Async Simulation, and Exact Zero-Loss Distillation

### 6.1 Objective

Phase 15 establishes `DefectCore.lean` as the single unifying abstraction for all later phases. It generalizes Phase 14's syndrome guard into composable multi-stage Levin cascades and parallel warp ballots. It then instantiates `DefectM` for relativistic Light-Cone physics, ballistic skips, and exact tropical distillation.

### 6.2 Part 0: Metric Defect-Graded Core (`spec/WrelaSpec/DefectCore.lean`)

1. Define `structure DefectM (X Y : Type) (eps : Nat)` holding `fast`, `delta : X -> BitVec 32`, `exact`, and distance metric `dist`.
2. Define `DefectM.sound` requiring `forall x, delta x = 0 -> dist (fast x) (exact x) <= eps`.
3. Define sequential composition `defectSeq` combining `f` and `g` with `delta x = f.delta x ||| g.delta (f.fast x)`.
4. Prove `defectSeq_sound`: if `f` and `g` satisfy `DefectM.sound` (with `eps = 0` or Lipschitz bound), `defectSeq f g` satisfies `DefectM.sound`.
5. Define `LevinCascade` chaining `k` fuel-graded `DefectM` stages (`p1/S1 -> p2/S2 -> exact`) and prove `levinCascade_sound`.
6. Define parallel lane composition `defectWarpPar` using lane-OR ballot `warpBallot = reduce (|||) deltas`.
7. Prove `defectWarpPar_sound`: when `warpBallot = 0`, every lane's fast path satisfies its `DefectM` bound with zero branch divergence.
8. Wrap Phase 14's `SpeculativeRule` as a `DefectM 0` instance so all earlier proofs reuse `DefectCore`.

### 6.3 Part A: Discrete Spacetime Light-Cone and Speculative Physics (`spec/WrelaSpec/LightCone.lean`)

1. Define `CellCoord := (BitVec 10 × BitVec 10 × BitVec 10)` and reuse the 3D Morton bijection and ultrametric LCA depth `mortonLcaDepth` from `FrontierGeometry.lean`.
2. Define a discrete locality radius `r_step : Nat` bounding the maximum Chebyshev cell distance any single tick can read or write.
3. Define `RegionPartition` splitting active world cells into two subsets `A` and `B` with minimum pairwise Chebyshev distance `dist(A, B)`.
4. Define `asyncAdvance (world : WorldState) (A B : CellSet) (k : Nat)` that ticks `A` locally `k` times, then ticks `B` locally `k` times.
5. Prove `light_cone_commutes`: if `dist(A, B) > 2 * r_step * k`, then `asyncAdvance world A B k` produces the exact same `WorldState` and `stateHash` as `k` global lockstep ticks.
6. Prove `sleeping_region_o1_skip`. If `R` has zero gradient and `dist(R, Active) > r_step * k`, skipping `R` preserves `stateHash`.
7. Instantiate `DefectM 0` for speculative physics cascades: ballistic collision-skip (`cached_sdf_dist > |vel| + margin`), narrow `i8x16` speculative `flux`, and multi-tick strides.
8. Prove `ballistic_skip_sound` and `narrow_flux_defect_sound` showing bit-exact parity with exact collision and wide `flux` steps.

### 6.4 Part B: Exact Zero-Loss Distillation (`spec/WrelaSpec/ExactDistill.lean`)

1. Define `TropicalNet` representing layered integer piecewise-linear (`min`, `max`, `add`, affine dot) graphs and 3D CSG SDF trees.
2. Define `DistillPipelineCert` chaining four verified sub-certificates:
   - Phase 8 demanded-bits and interval polytope bounds per layer,
   - Phase 10 Farkas Lemma dual weights (`lambda >= 0`) proving redundant branches never win on the narrowed polytope,
   - Phase 9 Weyl `W(E8)` quotient table plus sequential tANS stream bijection, and
   - Phase 11 Re-Pair DAG homomorphism certificate.
3. Implement `verifyDistillCert (orig : TropicalNet) (comp : CompressedKernel) (cert : DistillPipelineCert) : Bool`.
4. Prove `verifyDistillCert_sound`: if `verifyDistillCert orig comp cert = true`, then `forall x in Domain, evalCompressed comp x = evalTropicalNet orig x`.

### 6.5 Rust Solvers (`crates/wrela-tune/src/defect_cascade.rs`, `lightcone.rs`, `distill.rs`)

1. Implement `synth_levin_cascade` in `defect_cascade.rs`. Order candidate fast paths by expected fuel `fuel(p_i) + miss_rate * fuel(next)` and emit `LevinCascade` certificates.
2. Implement `build_lightcone_schedule` in Rust. Cluster active Morton cells by `clz(m1 ^ m2)`, emit ballistic skips and safe horizon `k`, and output certified async schedules.
3. Implement `distill_exact` in Rust. Run interval tightening, Farkas LP pruning, Weyl folding, Re-Pair compression, and tANS encoding. Emit one `DistillPipelineCert`.
4. Create `cartridges/bench/phase15_lightcone_distill_bench.Wrela`. Test a 64-room sparse world (2 active rooms), ballistic particle leaps, and a 64-primitive CSG plus 3-layer ReLU tree.

### 6.6 Exit Gate

- `defectSeq_sound`, `levinCascade_sound`, `defectWarpPar_sound`, `light_cone_commutes`, `ballistic_skip_sound`, and `verifyDistillCert_sound` pass `./check-axioms.sh`.
- Negative witnesses confirm Lean rejects a leaky cascade stage, an invalid light-cone horizon `k`, and a negative Farkas weight.
- `phase15_lightcone_distill_bench.Wrela` achieves `>= 8.0x` fuel speedup on the sparse multi-room world and `>= 3.0x` fuel speedup on the distilled tropical net with bit-exact `stateHash`.

---

## 7. Phase 16: Certified Octonion–Ramanujan Networks, $O(1)$ Reversible Credit, and Robustness

### 7.1 Objective

Phase 16 fuses integral octonions (`FrontierOctonionTans.lean`), Ramanujan `LDL^T` spectral expanders (`FrontierSuperopt.lean`), symplectic shears, and SOS/E8 bounds (`Contracts.lean`, `FrontierGeometry.lean`). It certifies deep network stability, zero-memory reversible backpropagation, and worst-case perturbation bounds directly in Lean.

### 7.2 Lean 4 Specification (`spec/WrelaSpec/VerifiedNet.lean`)

1. Define `OctRamanujanLayer` with three components. Include a scaled octonion map `x -> a * x`, a `d`-regular Ramanujan stencil, and a symplectic shear `(q, p) -> (q + f(p), p)`.
2. Prove `octonion_layer_exact_norm`. Show `L` stacked octonion blocks preserve `||x||^2` up to exact scale factor with zero overflow.
3. Prove `oct_ramanujan_stack_reversible`: for any depth `L`, `stackInv (stackFwd x) = x` and `stackFwd (stackInv y) = y`.
4. Prove `reversible_credit_o1_memory`. Show backward activation recovery matches forward activations bit-for-bit in `O(1)` buffer space.
5. Define `RobustnessCert` combining an E8 dual-coset cliff margin `m = |d0 - d1|` with an SOS/Affine Lipschitz upper bound `K_lip`.
6. Prove `e8_certified_robust_radius`: for any perturbation `delta` with `||delta||_2 * K_lip < m / 2`, the perturbed input snaps to the exact same E8 codeword.
7. Export `robustnessToDefectM` lifting `RobustnessCert` into a `DefectM eps` margin (`eps < m / (2 * K_lip)`) for bounded-error speculation.
8. Prove `hdc_ramanujan_crosstalk_bound`. Combine Hamming `[8,4,4]` distance 4 with spectral gap `lambda_2 <= 2 * sqrt(d - 1)` to bound crosstalk for `M` items.

### 7.3 Rust Certificate Builder and Benchmark

1. Implement `crates/wrela-tune/src/net_cert.rs` to synthesize unit-norm octonion weights, compute rational Cholesky `LDL^T` Ramanujan certificates, and emit per-region `RobustnessCert` records.
2. Create `cartridges/bench/phase16_verified_net_bench.Wrela` executing a 16-layer reversible Octonion–Ramanujan stack with exact backward activation recovery and certified robustness verification.

### 7.4 Exit Gate

- All five theorems in `VerifiedNet.lean` pass `./check-axioms.sh`.
- `phase16_verified_net_bench.Wrela` runs forward 16 layers and reconstructs all 16 activations backward with zero tape. It matches forward tensors across 10,000 seeds and verifies `>= 99%` ball invariance.

---

## 8. Phase 17: 24D Leech Lattice ($\Lambda_{24}$), Golay $\mathcal{G}_{24}$, and Clifford Algebra ($\text{Cl}_{3,0,1}$ / $\text{Cl}_{0,8}$)

### 8.1 Objective

Phase 17 lifts `.Wrela` lattice geometry from 8D (`E8`) to 24D (`Leech24`). It also unifies 3D rigid geometry and 8D wave interference inside 16-lane `v128` Clifford algebras.

### 8.2 Mathematical Specifications (Cited References)

- **Extended Binary Golay Code `Golay24` (`[24, 12, 8]`):** Define generator `G = [I_12 | P]` where `P` is the `12 x 12` icosahedral parity matrix (Conway and Sloane, Ch. 3). Every codeword weight lies in `{0, 8, 12, 16, 24}`, and minimum nonzero weight equals `8`.
- **Scaled Integer Leech Lattice `Leech24` in `Z^24`:** Follow Conway and Sloane (Ch. 4 §11). Vector `x in Z^24` lies in `Leech24` (minimum squared norm `32`) if there exist `m in {0, 1}` and `c in Golay24` with:
  - `x_i ≡ m + 2 * c_i (mod 4)` for all `i in 0..23`, and
  - `sum_{i=0}^{23} x_i ≡ 4 * m (mod 8)`.
- **Turyn `3 x E8` Construction and Decoding:** Glue three 8D `E8` coset decoders (`3 x v128` registers) using `Golay24` hexacode parity constraints (Conway & Sloane; Vardy & Be'ery 1993).
- **3D Projective Geometric Algebra `Pga16` (`Cl(3,0,1)`):** Index 16 basis blades by 4-bit masks `b in 0..15` over `{e0, e1, e2, e3}`. Set `e0^2 = 0`, `e1^2 = e2^2 = e3^2 = 1`, and `e_i e_j = -e_j e_i`. Output blade is `a ^^^ b`, product vanishes if `(a &&& b &&& 1) != 0`, and sign is `(-1)^(swapParity a b)`.
- **Bott-Periodic 8D Spinor Algebra `Spinor8` (`Cl(0,8) ≅ M_16(Z)`):** Represent 8D wave superpositions as 16-lane `i16x8` pairs or `i8x16` blocks. Integer orthogonal spinor rotors act on these blocks and preserve exact squared norm.

### 8.3 Lean 4 Specification (`spec/WrelaSpec/LeechClifford.lean`)

1. Define `golayGenMatrix : Vector (BitVec 24) 12` and `encodeGolay24 (msg : BitVec 12) : BitVec 24`.
2. Prove `golay24_min_distance_8`: for all nonzero `msg : BitVec 12`, `popcount24 (encodeGolay24 msg) >= 8`.
3. Prove `golay24_corrects_3_errors`: the syndrome decoder recovers `msg` exactly from any corrupted word with `<= 3` bit flips.
4. Define `inLeech24 (x : Vector Int 24) : Prop` using the exact `mod 4` and `mod 8` Conway–Sloane conditions above.
5. Prove `leech24_min_norm_32`: every nonzero `x` in `Leech24` has squared norm `>= 32`. Witness Type 1, Type 2, and Type 3 norm-32 vectors.
6. Implement `turynDecodeLeech24` over three 8D integer blocks and prove `turynDecodeLeech24_valid`: every output satisfies `inLeech24` with zero intermediate overflow.
7. Define unified `CliffordLane16` (`cliffordMul16 (sig : MetricSig)`) over `BitVec 128` parameterized by metric signature bitmask.
8. Instantiate `pgaMul16` (`Cl(3,0,1)`) and `spinor8Mul` (`Cl(0,8)`) as specializations of `cliffordMul16`, and wrap `Golay24` parity checks as `DefectM 0`.
9. Prove `pga16_assoc`, `pga16_e0_nilpotent`, `pga16_motor_preserves_distance`, and `spinor8_interference_norm_conserved` on the shared `CliffordLane16` core.

### 8.4 Rust Optimizer and Benchmark (`crates/wrela-tune/src/leech_pga.rs`)

1. Run Boyar–Peralta SLP minimization on `CliffordLane16` and `Golay24` syndrome matrices to minimize `v128` XOR, add, and swizzle instructions.
2. Create `cartridges/bench/phase17_leech_pga_bench.Wrela` running 24D `Leech24` vector quantization, 3-error `Golay24` correction across 3 modalities, and `Pga16` rigid-body ray transforms.

### 8.5 Exit Gate

- `golay24_min_distance_8`, `golay24_corrects_3_errors`, `leech24_min_norm_32`, `turynDecodeLeech24_valid`, and `pga16_assoc` pass `./check-axioms.sh`.
- `phase17_leech_pga_bench.Wrela` passes 10,000 DST seeds and cuts quantization MSE `>= 15%` below 3 independent E8 snaps. It also achieves `>= 2.0x` fuel speedup under `--strict-prod`.

---

## 9. Phase 18: Cellular Sheaf Cohomology ($H^1$) and Holographic Octonion–Tropical MERA

### 9.1 Objective

Phase 18 adds two topological and holographic algorithms. Cellular sheaf cohomology detects cyclic multi-agent lies that appear locally consistent. Holographic MERA compresses 3D worlds and hierarchical context onto coarse boundaries with `O(log N)` causal-cone queries.

### 9.2 Mathematical Specifications (Cited References)

- **Cellular Sheaf Cohomology (Hansen & Ghrist 2019; Curry, Ghrist & Nanda 2016):** Let `G = (V, E)` be a finite directed graph. Assign finite-field stalks `F(v) = F_2^d` to vertices and `F(e) = F_2^k` to edges, with linear restriction maps `rho_{v <= e} : F(v) -> F(e)`. Define the coboundary operator `(delta0 s)(e) = rho_{u <= e}(s_u) - rho_{v <= e}(s_v)` for `e = (u, v)`. Then `H^0(G; F) = ker(delta0)` represents globally consistent truth assignments. A nonzero cocycle class `[c] in H^1(G; F) = C^1 / im(delta0)` certifies an irresolvable cyclic contradiction.
- **Discrete Morse Collapse:** Pair cells `(v < e)` whose restriction map `rho_{v <= e}` is invertible and acyclic. Collapsing matched pairs preserves `dim H^0` and `dim H^1` exactly while shrinking matrix size.
- **Octonion–Tropical MERA (Vidal 2007; Evenbly & Vidal):** Build a depth-`D` binary/octree hierarchy over `2^D` leaf sites. Each layer applies local Integral Octonion / `W(E8)` isometric disentanglers `U` (`U^T U = c * I`) followed by Tropical `min/+` or isometric coarse-grainers `W`. The causal cone of any leaf touches at most `O(D) = O(log N)` tensors.

### 9.3 Lean 4 Specification (`spec/WrelaSpec/SheafMera.lean`)

1. Define `structure CellularSheafF2` over bounded vertex/edge tables with explicit `BitVec` restriction matrices.
2. Define `coboundary0 (sh : CellularSheafF2) (s : Cochain0) : Cochain1` and `sheafLaplacian0`.
3. Define `H1ObstructionCert` containing a left-kernel vector `w` satisfying `w^T * delta0 = 0` and `w^T * c != 0` over `F_2`.
4. Prove `h1_obstruction_cert_sound`: if `verifyH1Cert sh c w = true`, then no global section `s` satisfies `coboundary0 sh s = c`.
5. Prove `morse_collapse_preserves_consistency`: collapsing an acyclic invertible edge matching preserves solvability of `coboundary0 sh s = c`.
6. Define `HoloNode` (64-byte header: `formulaId`, `envelope`, `defectMask`, `clockEpoch`, `residualPtr`) unifying Morton SDF, Sheaf, and MERA nodes into `HoloTree`.
7. Define `evalHoloFull` (contracting all nodes) versus `evalHoloCausalCone` (contracting only the `O(log N)` ancestor cone of leaf `idx` and skipping `defectMask = 0` subtrees).
8. Prove `mera_causal_cone_exact`: when every disentangler satisfies `disentanglerIsometric U`, `evalHoloCausalCone tree idx = evalHoloFull tree idx`.
9. Prove `holo_defect_skip_sound` (as a `DefectM 0` instance) and `mera_gauge_invariant` under `W(E8)`/octonion gauge conjugation.

### 9.4 Rust Solvers and Benchmark (`crates/wrela-tune/src/sheaf_mera.rs`)

1. Implement Discrete Morse collapse and `F_2` Gaussian elimination in Rust to solve `delta0 s = c` or emit a minimal `H1ObstructionCert`.
2. Implement bottom-up MERA tree builder compressing 3D Morton SDF fields into boundary coarse tables plus `W(E8)` disentanglers.
3. Create `cartridges/bench/phase18_sheaf_mera_bench.Wrela`. Test 3-agent and 8-agent cyclic lie detectors (`H^1 != 0`) and a depth-8 MERA query (`O(log N)`).

### 9.5 Exit Gate

- `h1_obstruction_cert_sound`, `morse_collapse_preserves_consistency`, `mera_causal_cone_exact`, and `mera_gauge_invariant` pass `./check-axioms.sh`.
- Negative witnesses verify Lean rejects a fake `H^1` witness when a global consensus exists and rejects a non-isometric disentangler.
- `phase18_sheaf_mera_bench.Wrela` demonstrates `>= 5.0x` fuel reduction from `O(log N)` causal-cone queries and 100% cyclic-lie detection across 10,000 seeds.

---

## 10. Phase 19: Landauer Garbage-Bit Rewind and Executable Gödel Machine

### 10.1 Objective

Phase 19 enables exact backward time-travel even for irreversible, dissipative, learning worlds using Bennett's reversible computing. It also embeds a linear-time proof-carrying `GodelSwitch` so an agent can safely rewrite its own `.Wrela` kernels at runtime.

### 10.2 Mathematical Specifications (Cited References)

- **Landauer and Bennett Pebbling (Bennett 1989; Levine & Sherman 1990):** Split `RvsdgRegion` into bijective (`0` erased bits) and irreversible ops (`store`, `assign`, clamps, `min`/`max`). Record only lost values or decision bits onto `LandauerTape`, then compress `LandauerTape` online with Phase 9 tANS. For long `T`-tick horizons, apply Levine–Sherman recursive pebbling (`k`-step checkpoints) achieving `O(S log T)` space and `O(T^(1+eps))` rewind time.
- **Executable Gödel Machine (Schmidhuber 2003):** An agent proposes a candidate RVSDG rewrite trace `tr` plus a utility witness `U` over its benchmark trace. The runtime executes `GodelSwitch(curProg, tr, layerAInv, benchTrace)`. The switch commits the new Wasm module if and only if:
  1. `replayRewrites (lowerProg curProg) tr = some newRvsdg` succeeds,
  2. `checkLayerAInvariants newRvsdg layerAInv = true` succeeds (constitutional supremacy and energy conservation), and
  3. `measuredFuel newWasm benchTrace < measuredFuel curWasm benchTrace` succeeds.

### 10.3 Lean 4 Specification (`spec/WrelaSpec/LandauerGodel.lean`)

1. Define `erasedBitsOfStmt : CoreStmt -> Nat` counting exact worst-case bit erasure per statement.
2. Define `evalStepLogged (prog : CoreProg) (mem : Mem) (tape : List Bool)` returning `(mem', tape', val)` by pushing minimal decision/overwrite bits onto `tape`.
3. Define `evalStepUncompute (prog : CoreProg) (mem' : Mem) (tape' : List Bool)` popping bits from `tape'` to invert each step.
4. Prove `landauer_rewind_exact`: for any terminating execution `(mem', tape', v) = evalStepLogged prog mem []`, `evalStepUncompute prog mem' tape' = some mem` and `stateHash (uncompute ...) = stateHash mem`.
5. Prove `bijective_stmt_zero_tape`: any pure symplectic shear or XOR-swap step appends `0` bits to `LandauerTape`.
6. Define `LayerAConstraint` encoding constitutional floor predicates (immutable floor guard call before action commit, `0 mJ` energy balance conservation, and segment bounds).
7. Define `godelSwitchCheck (cur : CoreProg) (tr : RewriteTrace) (c : LayerAConstraint) : Option CoreProg` and DreamCoder sleep combinator promotion `promoteDefectCombinator`.
8. Prove `godelSwitchCheck_sound` and `promoteDefectCombinator_sound`: any accepted self-modification or promoted combinator satisfies `ProgRefines`, `RuntimeProgOk`, and `preservesLayerA`.

### 10.4 Rust Runtime and Superoptimizer Integration

1. Add a Landauer bit-erasure cost metric to `crates/wrela-tune/src/landauer.rs` so `egg` + STOKE can optimize for minimal tape size alongside fuel.
2. Wire online tANS compression over `LandauerTape` and Levine–Sherman recursive checkpoint pebbling into `crates/wrela-host`.
3. Expose `WrelaInstance::godel_propose_swap(trace, bench_inputs)` in `crates/wrela-host` calling Lean's `godelSwitchCheck` before hot-swapping the live module.
4. Create `cartridges/bench/phase19_landauer_godel_bench.Wrela`. Include an irreversible learning kernel (rewound 1,000 ticks) and a live self-improving `GodelSwitch` kernel.

### 10.5 Exit Gate

- `landauer_rewind_exact`, `bijective_stmt_zero_tape`, and `godelSwitchCheck_sound` pass `./check-axioms.sh`.
- Negative witness confirms `godelSwitchCheck` rejects any self-edit that bypasses or weakens `LayerAConstraint`.
- `phase19_landauer_godel_bench.Wrela` rewinds 1,000 irreversible ticks to Tick-0 `stateHash` using `>= 20x` less memory than snapshots. It also executes a verified live self-rewrite reducing fuel.

---

## 11. Phase 20: Certified Dual-Backend WebGPU (`AuditWGSL` = `AuditWasm`)

### 11.1 Objective

Phase 20 adds a formally verified, pure-integer WebGPU backend (`AuditWGSL`) directly beside `AuditWasm`. Both backends compile from the same Lean-verified RVSDG. Lean proves that arbitrary GPU workgroup scheduling produces the exact same `stateHash` as single-threaded `AuditWasm`.

### 11.2 WGSL Target Constraints (W3C WGSL Specification)

- Permit zero `f16`, `f32`, or `f64` types or float builtins in `AuditWGSL`.
- Bind all six `.Wrela` segments as 6 `var<storage>` buffers in bind group 0 (`<= 8` WebGPU default `maxStorageBuffersPerShaderStage`).
- Lower `i64`/`u64` operations (FNV-1a, SplitMix64, PCG64) to deterministic `(lo: u32, hi: u32)` arithmetic pairs.
- Lower `v128` SIMD128 operations to `vec4<u32>` with `countOneBits`, `countLeadingZeros`, `dot4I8Packed` (when extension enabled, else bit-exact `u32` fallback), and `var<workgroup>` shared-memory LUTs (`<= 16 KB` per workgroup).
- Restrict cross-workgroup writes to disjoint slice partitions or commutative-associative `u32` `atomicAdd`/`atomicXor`/tree reductions.

### 11.3 Lean 4 Specification (`spec/WrelaSpec/WgslAudit.lean`, `CompileWgsl.lean`)

1. Define `WgslStmt`, `WgslExpr`, `WgslShader`, and `evalWgslWorkgroup` over flat byte arrays matching `MemoryLayout`.
2. Define `wgslZeroFloatAudit (s : WgslShader) : Bool` rejecting any float type, float literal, or non-audited builtin.
3. Implement `compileWgsl : CoreProg -> Option WgslShader` and `emitWgslText : WgslShader -> String`.
4. Define `WorkgroupSchedule := List Nat` representing any permutation of workgroup execution order.
5. Lower `DefectM` parallel regions (`defectWarpPar`) into WGSL workgroup/subgroup ballot fast-paths (`subgroupAny` or `var<workgroup> atomicOr` fallback).
6. Prove `wgsl_order_independent` and `wgsl_defect_ballot_sound`. Any workgroup permutation and ballot fast-path produce identical final memory and `stateHash`.
7. Prove `compileWgsl_equiv_wasm`. For any accepted `CoreProg`, `evalWgsl` matches `evalWasm` (`compileDev` and `compileProd`) and `evalStep` on `stateHash`, `output`, and return value.

### 11.4 Rust GPU-Resident Host and Perceptual 4K SDF Pipeline (`crates/wrela-gpu`)

1. Add `crates/wrela-gpu` using `wgpu` (supporting Apple Metal, Vulkan, DX12, and browser WebGPU) and `naga` validation.
2. Implement `WrelaGpuHost` executing an entire tick or `DeepTime` burst in one GPU command buffer:
   - Upload tiny `input` bytes via `queue.write_buffer`,
   - Dispatch parallel brain/physics passes and `dispatch_workgroups_indirect` sparse passes using `DefectM` ballots,
   - Dispatch `1x1x1` serial bookkeeping pass in the same command buffer,
   - Render optional 3D SDF `@observe` output directly into a GPU texture with zero CPU readback, and
   - Copy the 8-byte `stateHash` asynchronously via a double-buffered staging buffer.
3. Implement the pure-integer perceptual 4K SDF `@observe` pipeline in `crates/wrela-gpu` (never altering `stateHash`):
   - `HoloTree` 1-primitive cell SDF proxy guarded by cell-margin `DefectM`,
   - Over-relaxation leaps (`d_old + d_new >= step`) with exact `DefectM 0` fallback,
   - `8x8` dirty-tile plus edge-aware variable-rate shading,
   - `Pga16` temporal reprojection, and
   - A `<= 64 KB` pure-integer `dot4I8Packed` temporal upscaler (`720p/1080p -> 4K`) with zero floats.
4. Add CLI command `wrela build --target wgsl` and `wrela bench --gpu`.
5. Create `cartridges/bench/phase20_wgsl_parity_bench.Wrela` testing `tier-l` column steps and speculative 3D SDF ray-marching on both `AuditWasm` and `AuditWGSL`.

### 11.5 Exit Gate

- `wgsl_order_independent` and `compileWgsl_equiv_wasm` compile and pass `./check-axioms.sh`.
- Every emitted `.wgsl` shader validates cleanly in `naga` with zero floats.
- `crates/wrela-gpu` matches Lean `evalStep` and `wrela-host` on `stateHash` across 1,000 seeds. It also achieves `>= 10x` GPU speedup on parallel `tier-l` and SDF bursts.

---

## 12. Phase 21: Flash/OPFS Offloading, Browser <= 2 MB Deterministic Seed Bundle, Proof-of-Lineage IVC, and Stage-2 Bootstrap

### 12.1 Objective

Phase 21 completes the end-to-end delivery vision. It adds deterministic NVMe/OPFS weight offloading and packages a `< 2 MB` browser deterministic seed bundle that inflates locally. It also adds HyperNova Cryptographic Proof-of-Lineage IVC and bootstraps a Stage-2 `.Wrela` compiler.

### 12.2 Part A: Three-Tier Kolmogorov Factorization and Deterministic Flash Offloading (`spec/WrelaSpec/FlashBundle.lean`, `crates/wrela-flash`)

1. Define `FactoredBrain` with `proceduralGen`, `sharedMotifs` (E8 + tANS + DAG), and `plasticDeltas`. Add lazy active-neuron decay `decay(v, nowTick - lastTick)`.
2. Prove `lazy_decay_equiv_dense`: updating idle neuron state lazily on wake produces the exact same `stateHash` as dense per-tick decay.
3. Implement `crates/wrela-flash` following Alizadeh et al. (*LLM in a Flash*):
   - Pack cold sparse experts into 64 KB to 256 KB row-column-bundled `FlashSlab` files on NVMe (desktop) or OPFS `FileSystemSyncAccessHandle` (browser worker),
   - Maintain a certified RAM-resident `HoloTree` Bloom/syndrome `defectMask` (`DefectM`) derived directly from each cold slab to skip cold slab I/O whenever `defectMask = 0`,
   - Maintain a bounded RAM LRU windowing cache,
   - Enforce a **deterministic tick-delay contract**: a cold slab requested at tick `T` becomes visible at exact tick `T + max(1, K)` regardless of physical disk speed, and
   - Store cold episodic `WideHv4k` / library indices in a persistent local checksummed binary index.
4. Prove `flash_delay_contract_deterministic`, `mkVerifiedHoloDefectEntry_valid`, and `zero_ssd_defect_bypass_sound`: skipping I/O on `defectMask = 0` preserves bit-exact `stateHash` across arbitrary disk latencies.

### 12.3 Part B: Browser `<= 2.0 MB` Deterministic Seed Bundle (`crates/wrela-web`)

1. Package `SeedBundle` with strict size budget `<= 2.0 MB` compressed (`gzip`):
   - `<= 500 KB`: dual `AuditWasm` + `AuditWGSL` runtime and procedural 3D SDF room,
   - `<= 500 KB`: pre-evolved genome and E8 motif seeds, and
   - `<= 1.0 MB`: compressed grounded primer scrolls.
2. Implement the **Deterministic Bootstrap** web worker (`index.html` + `worker.js`). Run deterministic GPU or Wasm `DeepTime` burst ticks, render timelapse frames, persist the inflated model state and 64 KB `FlashSlab` into OPFS, expose a 1-click raw state/hash/telemetry inspector, and support deterministic Pause & Archive snapshot export.
3. Support deterministic 16-character URL seed sharing (`?seed=<hex16>`) and mobile Safari safe mode (`<= 128 MB` active RAM).

### 12.4 Part C: Cryptographic Proof-of-Lineage / Execution Receipt IVC (`spec/WrelaSpec/LineageIvc.lean`, `crates/wrela-ivc`)

1. Define `CcsConstraint` (Customizable Constraint System, Kothapalli & Setty 2023) arithmetizing `.Wrela` `Rvsdg` transition steps over a prime field `F_p`.
2. Prove `ccs_arithmetization_sound`: any satisfying CCS witness for a `.Wrela` step implies the exact `BitVec` state transition and `stateHash` update.
3. Implement `crates/wrela-ivc` folding `T` ticks via exact 8-column `wrelaStepCcs` + HyperNova multilinear sum-check + commitment folding into a succinct `IvcProof` certifying `stateHash(T) = step^T(seed)`.
4. Prove anti-vacuity rejection: fabricating any transition (even on re-prove), mutating any header/witness bit, or skipping one tick fails verification.

### 12.5 Part D: Recursive Self-Certifying Stage-2 Supercompiler (`cartridges/std/wrelac.Wrela`)

1. Implement a minimal semantics-preserving RVSDG rewrite matcher and `CompileProd` trace applier in `.Wrela` (`cartridges/std/wrelac.Wrela`).
2. Compile `wrelac.Wrela` with Gen-0 Lean `compileDev` to produce `wrelac_gen0.wasm`.
3. Run `wrela tune --strict-prod` on `wrelac.Wrela`. Certify the rewrite trace with Lean's 3-axiom kernel, and emit `wrelac_gen1.wasm`.
4. Verify fixed-point bit-exactness: `wrelac_gen1.wasm` produces byte-identical outputs to `wrelac_gen0.wasm` across 1,000 test programs (with zero rewrite mismatches) while executing with `>= 1.5x` lower fuel.

### 12.6 Final Grand Exit Gate (Phases 13 to 21 Complete)

- `cd spec && lake build && ./check-axioms.sh` passes with zero `sorry` and clean axiom footprints across all modules.
- `bash spec/test-cli.sh` and `cargo test --offline --workspace --release` pass with zero failures.
- `wrela-gpu` matches `wrela-host` and Lean `evalStep` bit-for-bit on all benchmarks.
- `SeedBundle` builds under `2.0 MB` gzipped, passes headless worker bootstrap (`onmessage`/`postMessage`) + OPFS persistence + 16-char URL seed bit-exact regrow check.
- `wrela-ivc` generates and verifies a live 1,000-tick Cryptographic Proof-of-Lineage receipt and rejects fabricated re-proves, single-bit tampers, and skipped ticks.
- `wrelac_gen1.wasm` produces byte-identical outputs to `wrelac_gen0.wasm` with `>= 1.5x` self-certified speedup.
- Publish the final reproducible benchmark table comparing `Dev Wasm`, `Prod Wasm`, and `Prod WebGPU` across all cartridges in `docs/FRONTIER_SYNTHESIS_BENCHMARK_REPORT.md`.

---

## 13. References

1. ASD-STE100 Issue 8/9, *International Specification for the Preparation of Maintenance Documentation in a Controlled Language*, AeroSpace and Defence Industries Association of Europe.
2. J. H. Conway and N. J. A. Sloane, *Sphere Packings, Lattices and Groups*, 3rd ed., Springer, 1999 (Ch. 3 Golay `G_24`, Ch. 4 §11 Leech `Lambda_24`, Turyn `3 x E8`).
3. A. Vardy and Y. Be'ery, "Maximum Likelihood Decoding of the Leech Lattice," *IEEE Transactions on Information Theory*, 39(4), 1993.
4. C. Gunn and S. De Keninck, *Projective Geometric Algebra `Cl(3,0,1)`*, SIGGRAPH Course Notes, 2019.
5. J. Hansen and R. Ghrist, "Toward a Spectral Theory of Cellular Sheaves," *Journal of Applied and Computational Topology*, 3:315–358, 2019.
6. J. Curry, R. Ghrist, and V. Nanda, "Discrete Morse Theory for Computing Cellular Sheaf Cohomology," *Foundations of Computational Mathematics*, 16:875–897, 2016.
7. G. Vidal, "Entanglement Renormalization," *Physical Review Letters*, 99(22):220405, 2007; G. Evenbly and G. Vidal, "Algorithms for Entanglement Renormalization," *Physical Review B*, 79(14):144108, 2009.
8. C. H. Bennett, "Time/Space Trade-Offs for Reversible Computation," *SIAM Journal on Computing*, 18(4):766–776, 1989; R. Y. Levine and A. T. Sherman, "A Note on Bennett's Time-Space Trade-Off for Reversible Computation," *SIAM Journal on Computing*, 19(4):673–677, 1990.
9. J. Schmidhuber, "Gödel Machines: Fully Self-Referential Optimal Universal Self-Improvers," *Artificial General Intelligence*, Springer, 2007 (arXiv:cs/0309048, 2003).
10. W3C WebGPU Shading Language (WGSL) Specification (`countOneBits`, `countLeadingZeros`, `dot4I8Packed`, `workgroupBarrier`, `storageBarrier`, `dispatchWorkgroupsIndirect`).
11. K. Alizadeh, I. Mirzadeh, et al., "LLM in a Flash: Efficient Large Language Model Inference with Limited Memory," Apple Machine Learning Research, ACL 2024.
12. A. Kothapalli and S. Setty, "HyperNova: Recursive Arguments for Customizable Constraint Systems," IACR ePrint 2023/573, 2023.
