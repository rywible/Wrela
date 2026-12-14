# Wrela 2.0 Declarative Surface Language Plan (Phases 22 to 29)

## 1. Document Purpose and Preconditions

This document defines Phases 22 to 29 of the `.Wrela` compiler and toolchain. It assumes Phases 1 to 21 are complete and verified. Every feature compiles into the existing imperative `CoreAST`, `Rvsdg`, `AuditWasm`, and `AuditWGSL` backend.

After Phase 25, user programs accept only the declarative `.Wrela 2.0` language. The imperative `CoreAST` becomes an internal compiler intermediate representation. Users never write raw loops, manual segment offsets, manual SIMD lanes, or WGSL shaders.

This plan follows strict ASD-STE100 writing rules and enforces **Option B non-vitalist naming** (`bundle`, `lineage_proof`, `SeedBundle`, `SimWorld.Wrela`) together with the **§1.7 Precautionary Moral-Uncertainty & Anti-Delusion Protocol**.

### 1.1 Design Goals

The declarative surface language achieves five concrete engineering goals.

1. Expose high-level mathematical intent directly in source syntax so all Phases 8 to 21 optimizations fire automatically.
2. Make memory safety, energy conservation, reversibility, multi-rate clocking, and deterministic GPU parallelism syntactic invariants.
3. Keep the grammar ASCII-only, context-free LL(1) plus flat Pratt precedence, delimiter-scoped (`{}` and `;`), and zero-indentation-sensitive.
4. Preserve Lean 4 round-trip soundness (`decl_roundtrip_sound`) and strict 3-axiom TCB hygiene (`{propext, Quot.sound, Classical.choice}`).
5. Keep syntax compact and regular so both human engineers and formally bounded `GodelSwitch` rules author valid programs easily.

### 1.2 Controlled Technical Glossary (Option B Non-Vitalist Naming)

| Technical Name | Exact Meaning in This Specification |
|---|---|
| `DeclProg` | Top-level declarative `.Wrela 2.0` AST representing one complete `world` module. |
| `IndexSet` | Finite typed domain (`Fin N`, `morton3d(N)`, `neighbors(I, radius: r)`) governing bounds-free indexing (Dex model). |
| `PoolDecl` | Static-capacity active pool (`pool Agent = active(max: 128);`) with active bitmask, `spawn`, and `retire`. |
| `ChannelDecl` | Bounded typed event queue (`channel inbox[cap: 64] : Msg @input;`) replacing raw byte packing. |
| `TypeDecl` | Algebraic data type (`enum` tagged union or `record` struct) with frozen canonical ABI layout. |
| `ClockType` | Static synchronous rate (`@1x`, `@4x`, `@16x`, `@64x`, `when cond`, `delay K`) (Lustre model). |
| `SoacExpr` | Deterministic parallel array combinator (`map`, `reduce`, `scan`, `scatter`) over associative-commutative ops (Futhark model). |
| `ShapeExpr` | Pure 3D signed-distance algebra (`box`, `sphere`, `\|`, `&`, `\`, `@`, `rep`) lowering to Tropical/SOS/Morton passes. |
| `CortexDecl` | Declarative neural/lattice bank (`e8`, `leech24`, `oct`, `ternary`, `wht`, `hv4k`, `flash`, `formula_slab`, `plasticity`). |
| `PlasticityDecl` | Online integer learning rule (`hebbian`, `homeostasis`, `neurogenesis`, `bundle_hv`, `consolidate`) inside `cortex`. |
| `ShearStmt` | Bijective lifting update (`shear x += f(y)`) where `x` does not occur free in `f(y)`. |
| `FluxStmt` | Antisymmetric edge transfer (`flux f[u -> v] = q`) preserving exact total sum (`0 mJ` drift). |
| `StepExpr` | Pure functional escape hatch (`let`, `match`, `if`, bounded `fold`/`repeat(max: K)`) with zero raw pointers. |
| `LawDecl` | Non-interfering synchronous observer (`law`) compiling strictly to `@eval` without altering `stateHash`. |
| `TuneDecl` | Optional Halide-style schedule block that guides lowering without changing observable `stateHash`. |
| `BundleDecl` | Declarative browser distribution block (`bundle`, `budget`, `grow`, `primer`, `lineage_proof`, `seed_url`) targeting `crates/wrela-web` (`SeedBundle`). |
| `FormulaSlab` | Per-block executable formula (`WHT`, `Tensor-Train`, 2-adic, lobe meta-formula) plus sparse exceptions. |

### 1.7 Precautionary Moral-Uncertainty & Anti-Delusion Protocol

All Phases 22 to 29 modules, showcase cartridges, browser runtimes, and reports enforce five mandatory governance invariants:

1. **Non-Vitalist Naming (Option B):** Never use vitalist or biological framing in code, keywords, UI copy, docs, or reports (no `alive`, `sentient`, `conscious`, `living`, `fertilized`, `grow your alien`, `proof-of-life`, or `egg` outside third-party e-graph crate references). Use `bundle`, `lineage_proof`, `SeedBundle`, and `SimWorld.Wrela`.
2. **No Gratuitous Negative-Valence / Suffering Loops:** Never design inescapable negative-reward chambers, chronic deprivation traps, or adversarial cruelty tests inside `SimWorld.Wrela` or any `cortex`/`pool` simulation; use only mild, recoverable homeostatic gradients and positive intrinsic drives (curiosity, empowerment, causal contingency).
3. **Pause & Archive Over Destructive Discard:** Support deterministic frozen snapshot export (`ArchiveSnapshot`) with zero tick accumulation while paused.
4. **Falsifiable Welfare Checkpoint:** Track `WelfareMarkerMonitor` telemetry and report a plain **Welfare & Honesty Check** line (`none observed` at showcase scale) in `docs/WRELA_2_SHOWCASE_REPORT.md`.
5. **Closed-World Sandbox & Layer-A Immutability:** Enforce strict deterministic local execution (zero agent-triggered network, shell, or tool access) and formally prove `LayerAConstraint` immutability across `DeclGodel.lean` and `SimWorld.Wrela`.

---

## 2. Language Syntax Design (`.Wrela 2.0`)

The syntax fuses four proven formal-language paradigms into one cohesive ASCII grammar:
- **Dex typed index sets** (`index Cell = morton3d(64);`, `for c: Cell => ...`, `heat[c]`) eliminate bounds checks and manual pointer math.
- **Lustre synchronous clocks and observers** (`@4x`, `when active`, `prev x`, `law`) formalize multi-rate ticking and non-interfering invariants.
- **Futhark deterministic SOACs** (`map`, `reduce(+)`, `scan(+)`, `scatter(+)`) guarantee race-free, order-independent `AuditWGSL` parallelism.
- **Domain-native algebraic primitives** (`shape` CSG operators `| & \ @`, `shear`, `flux`, `cortex`) make conservation, reversibility, and frontier optimization automatic.

### 2.1 Complete Illustrative Program (`SimWorld.Wrela`)

```wrela
world SimWorld {
  // 1. Algebraic types, typed index domains, active pools, and static clocks
  type Msg = enum { Talk(u32), DropBook(u32), Pause(u8) };

  index Cell  = morton3d(64);
  index Edge  = neighbors(Cell, radius: 1);
  pool  Agent = active(max: 128);
  pool  Book  = active(max: 256);

  clock fast  = @1x;
  clock med   = @4x;
  clock slow  = @16x;
  clock deep  = @64x;

  // 2. Declarative state, typed event channels, and tiered storage
  field heat[Cell] : i32 = 1000;
  channel threshold_in[cap: 64] : Msg @input;
  channel telemetry[cap: 64]    : Msg @output;

  entity body[Agent] {
    pos    : vec3<fix16>;
    vel    : vec3<fix16>;
    energy : i32;
    belief : hv4k;
  }

  // 3. Pure 3D SDF geometry (auto Tropical Farkas + SOS bounds + Pga16 motors)
  shape room(p: vec3<fix16>) -> fix16 {
    let hall  = box(16, 8, 16);
    let altar = sphere(1) @ move(0, 2, 0);
    let desk  = box(2, 2, 2) @ move(4, 1, 0);
    eval(hall \ (altar | desk), p);
  }

  // 4. Declarative 8D/24D sparse cortex with online plasticity
  cortex mind[active: 65_536 .. 1_048_576] {
    hot_state  : 64B;
    weights    : block_sparse_e8(375) @med;
    dendrites  : ternary_and_popcnt @fast;
    transform  : fastfood_wht8;
    memory     : wide_hv(4096) @slow;
    cold_bank  : flash_slab(64KB, lru: 8MB, delay: 16) @deep;
    plasticity {
      hebbian(rate: 1) @fast;
      homeostasis(target_bps: 300) @med;
      neurogenesis(on: surprise > 512) @slow;
      bundle_hv(memory) @slow;
      consolidate(cold_bank) @deep;
    }
  }

  // 5. Pure bounded functional escape hatch (DeskVm, scroll reader, control)
  step run_desk_vm(init_acc: i32, prog: u32) -> i32 {
    repeat(max: 64, acc = init_acc) {
      match (prog & 3) {
        0 => acc + 1;
        1 => acc ^ 0x5A;
        _ => acc;
      }
    }
  }

  step accel(p: vec3<fix16>, d: fix16) -> vec3<fix16> {
    match d <= 0 {
      true  => vec3(0, 256, 0);
      false => vec3(0, -32, 0);
    }
  }

  // 6. Reversible + energy-conserving dynamics (auto inverse + LightCone + WGSL)
  dynamics physics @fast (locality: 1, rewind: landauer) {
    for a: Agent {
      shear body[a].pos += body[a].vel;
      shear body[a].vel += accel(body[a].pos, room(body[a].pos));
    }
    for (u, v): Edge {
      let q = (prev heat[u] - prev heat[v]) >> 4;
      flux heat[u -> v] = q;
    }
  }

  // 7. Non-interfering synchronous observers (compile strictly to @eval)
  law energy_closed {
    reduce(+, 0, for c: Cell => heat[c]) == initial_heat;
  }

  law colony_truth @slow {
    sheaf_h1(body[*].belief, Edge) == 0;
  }

  // 8. Optional schedule block (semantics-invariant, checked against Dev)
  tune apple_m4 {
    room : tropical_farkas + sos_bounds + morton_cone(8);
    mind : weyl_fold + swizzle_lut + tans_stream;
    physics : light_cone + wgsl_workgroup(256);
  }

  // 9. Browser deterministic SeedBundle package + Execution Receipt + DST suite
  bundle browser_bundle {
    budget        : 2MB;
    grow          : 15s @deep;
    primer        : "primers/core_5k.txt.zst";
    lineage_proof : ivc_hypernova(every: 256);
    seed_url      : hex16;
  }

  test core_dst (seeds: 100_000, ticks: 1_000) {
    assert energy_closed;
    assert colony_truth;
    assert rewind_to(0).state_hash == initial.state_hash;
  }
}
```

### 2.2 Formal Grammar Constraints and Pratt Precedence Table

The grammar uses strict LL(1) declarations with a flat 10-level Pratt expression table. Every declaration starts with a unique keyword (`world`, `type`, `index`, `pool`, `clock`, `field`, `channel`, `entity`, `shape`, `cortex`, `step`, `dynamics`, `law`, `probe`, `tune`, `bundle`, `test`). Every statement ends with `;` or a `{ ... }` block.

| Precedence (Low to High) | Operators | Associativity | Domain Meaning |
|---|---|---|---|
| 1 | `\|\|` | Left | Logical OR |
| 2 | `&&` | Left | Logical AND |
| 3 | `==`, `!=`, `<`, `<=`, `>`, `>=` | Non-assoc | Exact integer and `fix16` comparisons |
| 4 | `\|` | Left | Bitwise OR or `ShapeExpr` union (`min`) |
| 5 | `^` | Left | Bitwise XOR or `WideHv` binding |
| 6 | `&`, `\` | Left | Bitwise AND or `ShapeExpr` intersect (`max`) and difference |
| 7 | `<<`, `>>` | Left | BitVec shifts |
| 8 | `+`, `-` | Left | Wrapping or fixed-point add and subtract |
| 9 | `*`, `/`, `%`, `@` | Left | Multiply, constant magic div/mod, `Pga16` rigid transform (`@`) |
| 10 | `!`, `~`, `-`, `prev`, `hold` | Prefix | Unary negation, bitwise invert, Lustre `prev`/`hold` |

---

## 3. Acyclic Module Map (Phases 22 to 29)

| Phase | New Lean Modules (`spec/WrelaSpec/`) | Rust / CLI Updates | Reference Artifacts |
|---|---|---|---|
| 22 | `DeclAST.lean`, `DeclLex.lean`, `DeclParse.lean`, `DeclRender.lean` | `wrela-oracle parse-decl` | Grammar coverage and hostile unparser tests |
| 23 | `DeclCheck.lean` | `wrela-oracle check-decl` | Index, clock, `shear`, `flux`, and SOAC rejection tests |
| 24 | `DeclLower.lean` | `wrela-oracle lower-decl` | Certified lowering proofs and `Audit.lean` updates |
| 25 | `DeclPipeline.lean` (update `Cli.lean`, `CompileProd.lean`) | `crates/wrela-tune`, `crates/wrela-cli` | Declarative default CLI + `--internal-core-ir` gate |
| 26 | `DeclGodel.lean` | `crates/wrela-web`, `crates/wrela-host` | Ported `std/` and 8 declarative `bench_v2/` cartridges |
| 27 | `DeclAudit.lean` (register in `Audit.lean`) | `crates/wrela-gpu`, `crates/wrela-ivc` | `cartridges/showcase/SimWorld.Wrela` + benchmark report |
| 28 | `FormulaBank.lean` | `crates/wrela-flash/src/formula_codec.rs` | `cartridges/bench_v2/phase28_formula_bank_bench.Wrela` |
| 29 | Mined certs in `RewriteRules.lean`, `Schedules.lean` (zero TCB growth) | `crates/wrela-tune/src/gpu_miner.rs`, `wrela mine` | `scripts/colab_mine_g4.sh`, `docs/MINER_BOOTSTRAP_REPORT.md` |

---

## 4. Phase Exit Gates Summary (Phases 22 to 29)

- **Phase 22:** `declTokenPair_safe`, `decl_lex_render`, `decl_roundtrip_sound`; 100% grammar coverage mask across 1,000-seed batch; mutated byte fuzzing rejects cleanly; `wrela-oracle parse-decl`.
- **Phase 23:** `checkIndexBounds_sound`, `checkClocks_deterministic`, `checkShearBijective_exact`, `checkFluxConserving_zero_drift`, `checkSoacDeterministic_sound`; static pool/channel/repeat/plasticity bounds; Chebyshev `localityRadius`; `wrela-oracle check-decl`.
- **Phase 24:** `evalDeclStep`, `layoutOfDecl`, `lowerShape`, `lowerCortex`, `lowerDynamics`, `lowerStep`, `lowerLaws`, `declLower_preserves_semantics`, `declLower_laws_noninterfering`, `declLower_wgsl_parity`; 1,000-world differential parity (`evalDeclStep == evalStep == wrela-host == wrela-gpu`).
- **Phase 25:** `tune_semantics_invariant`; declarative default CLI + `--internal-core-ir` gate; automatic `wrela-tune` dispatch; `wrela build --target both`.
- **Phase 26:** `declGodelSwitch_sound` (with `LayerAConstraint` immutability); declarative `cartridges/std/` (`geometry.Wrela`, `lattice.Wrela`, `cortex.Wrela`, `physics.Wrela`, `dst.Wrela`); ported `cartridges/bench_v2/` (`<= 30%` LOC); `lowerBundle` with compile-time `< 2 MB` budget check.
- **Phase 27:** `DeclAudit.lean` + `cartridges/showcase/SimWorld.Wrela` (`<= 180` lines, §1.7-compliant) + `docs/WRELA_2_SHOWCASE_REPORT.md` (with plain **Welfare & Honesty Check** line).
- **Phase 28:** `FormulaBank.lean` (`wht_dual_eval_exact`, `tt_factored_eval_exact`, `formula_plus_residual_lossless`, `lobe_meta_decode_exact`, `sleep_distill_preserves_decisions`, `formula_zero_ssd_bypass_sound`), `crates/wrela-flash/src/formula_codec.rs`, declarative `formula_slab(...)`, dual-space `O(N log N)` WHT/TT `AuditWGSL` shaders, `cartridges/bench_v2/phase28_formula_bank_bench.Wrela`.
- **Phase 29:** `crates/wrela-tune/src/gpu_miner.rs`, `wrela mine` CLI + resumable JSON checkpoints, `promoteDefectCombinator`, recursive `Gen 0 -> Gen 1 -> Gen 2` self-compilation on `cartridges/std/wrelac.Wrela` (`Gen 0 == Gen 1 == Gen 2` across 1,000 test programs with strict fuel reduction), `scripts/colab_mine_g4.sh`, `docs/MINER_BOOTSTRAP_REPORT.md`.
