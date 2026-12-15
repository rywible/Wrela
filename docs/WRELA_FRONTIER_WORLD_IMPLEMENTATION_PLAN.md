# Wrela Frontier World Implementation Plan (Phases 40 to 44)

## 1. Purpose, Prerequisites, and Governance

### 1.1 Document Purpose

This plan defines Phases 40 to 44 of the Wrela toolchain in `/Users/ryanwible/projects/wrela-next-next`.
The plan builds directly on top of Phases 33 to 39 in `docs/WRELA_DEEP_ARCHITECTURE_PLAN.md`.
The plan synthesizes the unified dimensional architecture in `docs/WRELA_UNIFIED_DIMENSIONAL_ARCHITECTURE.md` with empirical lessons from the retired Wrela v1 experiments.
An autonomous coding agent can follow every phase in order without guessing types, formulas, memory budgets, or exit gates.

This document obeys the ASD-STE100 writing rules:
- Use active voice.
- Keep procedural sentences to 20 words or fewer.
- Keep descriptive sentences to 25 words or fewer.
- Give one instruction in each procedural sentence.
- Keep articles (`a`, `an`, `the`) in every sentence.
- Use each Technical Name and Technical Verb with one exact meaning.

### 1.2 Prerequisite Gate

Do not start Phase 40 until Phase 39 of `docs/WRELA_DEEP_ARCHITECTURE_PLAN.md` passes every exit gate.
Verify these five foundations before you write Phase 40 code:
1. `WrelaCore` (`MemRegion`, `WordRing`, `Diag`, `Codec`, `Cert`) builds cleanly with zero forbidden tokens.
2. `WrelaLang` provides `SpaceKind` (`morton2d`, `grid2d`, `morton3d`, `grid3d`, `prod`), `DeclTy` (`fiber8`, `leech24`, `hv4k`, `idx`), `BlanketScope`, and `SoaLayout`.
3. `WrelaIR` freezes `ParStmt` to 14 orthogonal nodes with `ObservePipe`, `ScanoutCert`, `ADMode`, and `PolyTileCert`.
4. `WrelaBackends` proves `decode_emit_wgsl` and `wgsl_text_zero_float` for multi-entry 3D `@workgroup_size` modules.
5. `WrelaVerify` proves `wrela_v2_end_to_end_sound` covering `AuditWasm`, `AuditWGSL`, and `ObservePipe` `frameHash` parity.

### 1.3 Non-Negotiable Governance and Anti-Cheat Rules

Every commit in Phases 40 to 44 obeys six mandatory rules:

1. **Lean TCB Hygiene:** Keep zero forbidden tokens in `spec/WrelaCore`, `spec/WrelaLang`, `spec/WrelaIR`, `spec/WrelaBackends`, and `spec/WrelaVerify`. The forbidden list is `sorry`, `admit`, `axiom`, `constant`, `native_decide`, `Float`, `Float32`, `FloatArray`, `unsafe`, `partial`, `opaque`, `extern`, and `implemented_by`.
2. **Three-Axiom Ceiling:** Keep every audited theorem in `Audit.lean` strictly within `{propext, Quot.sound, Classical.choice}`.
3. **Syntax-Blind Rust:** Keep all Rust crates free of `.Wrela` source parsing and semantic lowering. Untrusted Rust miners emit compact certificates that Lean checks in deterministic linear time.
4. **Strict Body-and-Senses-Only (§1.5):** Restrict every agent to the 21 raw body and sense actuators. Forbid all domain macros (`MineRock`, `SmeltSteel`, `Forage`, `AgentGoal`) through an automated CI guard.
5. **Zero Soft-Cheating and Zero Memory Injection (§1.4, §1.6):** Forbid flat action-ID rewards, remote telepathy, offline LLM pretraining, hardcoded English reply templates, and direct vocabulary injection. Any optional Stage-0 `SsmJepaPrior` arm must train strictly on zero-text, zero-reward Phase 40 physics rollouts and run paired against a tabula-rasa control. Pair every experiment with blind negative controls (`Empty-Room`, `Stone-Wall Occluded`, `Out-of-Range`, `Occluded Referent LOS`).
6. **Precautionary Moral-Uncertainty and Anti-Psychosis Protocol (§1.7):** Use strictly technical, non-vitalist terms (Option B). Render agents strictly as non-anthropomorphic geometric `NativeRig` forms (forbid `GuestGenome`, faces, and humanoid skins). Forbid RLHF sycophancy, friendship meters, guilt hooks, and inescapable pain traps. Show explicit `PAUSED (Δτ = 0)` status on archived runs and report the three unscripted welfare markers plainly.

### 1.4 Mandatory Phase Review Gate

Complete each phase in strict numerical order (`40 -> 41 -> 42 -> 43 -> 44`).
After each phase passes all local tests and `./check-axioms.sh`, commit the diff and run an independent fresh-context review.
Fix every blocking `HIGH` or `MEDIUM` defect and re-review (up to 4 rounds) before you begin the next phase.

### 1.5 Controlled Technical Glossary

| Technical Name | Exact Meaning |
|---|---|
| `TimeFrame` | Audited `@input` record `(hwTick, humanDtMs, gammaQ16, gammaDotQ16, mode, pauseGapMs)` that bridges wall time to proper time. |
| `ClockMapCert` | `CertChecker` certificate that proves monotonicity, pause invariance, and zero-drift Bresenham integral correlation across ticks. |
| `ProperTick` | Fixed SI physical simulation quantum `Δτ = 1 / 20 s` (`50,000 µs`; `1,200,000` ticks at `24 MHz`). |
| `MatterFiber` | `fiber8<i16>` or `leech24` mesoscale state storing conserved elemental masses, enthalpy, and derived mechanical properties. |
| `GeoChunk` | Sparse `morton3d` terrain volume stored cold in `cold_bank : formula_slab` until an agent wakes it. |
| `BotanySkeleton` | Active `pool Branch` tree graph updated on `@deep` via phototropism, auxin flux, and the Pipe Model. |
| `WaveScroll` | Unpowered physical text or diagram prop (`E_comp == 0`) readable strictly via unoccluded optical fovea scans. |
| `WaveCanvas` | Unpowered flat 2D picture, abstract art, playing card, or drawable slate (`~2–4 KB` sparse 2D `WHT` slab, `E_comp == 0`). |
| `AgentMindV2` | Single unified pure-integer neuro-symbolic agent module compiled through `ParIR` inside `BlanketScope`. |
| `BackwardChainer` | Domain-agnostic planner combining `TT` $T^{2^k}$ causal closure with `mJ`-metered Latent PUCT-MCTS and `DreamCoder` library abstractions. |
| `PredLangStack` | Unified `E8` (`0.375–1.0 b/w`) `parScan` Sparse MoE (`NUM_EXPERTS = 4..256`) fusing vision, language, and reasoning via awake e-prop + sleep `ParAD` BPTT. |
| `GodelSwitch` | Meta-learning tuner evolving plasticity/search rules and `K-HyperNet` weight-generator combinators, mathematically fenced under Layer A and `BlanketScope`. |
| `KBank` | Disk-backed (`cold_bank`) hash-consed Levin-MDL combinator DAG (`~32 B/node`, `hv4k`-indexed, `mJ`-fuel-bounded) for skills, rules, and `K-HyperNet` experts. |
| `SsmJepaPrior` | Optional zero-text, zero-reward pure-integer `parScan` SSM + JEPA sensory world-model prior tested in paired A/B arms. |
| `SsmJepaPriorCert` | `CertChecker` certificate proving zero-text dataset provenance, contractive Q15 SSM stability (`0 <= A_q15 <= 32_700`), and `BlanketScope` input safety. |
| `MoralMindState` | Toggleable Layer B and Layer C pure-integer moral, contemplative, and anti-scapegoating module. |
| `OpticalTT` | Six-core quantized `i8` Tensor-Train (`~10.5 KB`) mapping a 4D `Pga16` Plücker ray and light state to an 8D fiber. |
| `OpticalMera` | Three-scale isometric MERA hierarchy composing whole-object, articulated-part, and micro-cluster `OpticalTT` operators. |
| `DeltaFluxGI` | Persistent inter-object radiance equilibrium updated solely by differential photon flux `ΔΦ` along `LightCone` wavefronts. |
| `ObservePipe` | Read-only resolution-polymorphic `ParIR` observer compiling to both agent `sensorium[a]` WHT tiles and human `RGBA8` scanout. |
| `ScanoutCert` | `CertChecker` certificate verifying read-only `stateHash` safety, `≤ 16 KB` SRAM fusion, `DefectM` bounds, and LOS occlusion. |
| `PararealCert` | `CertChecker` certificate proving bit-exact boundary gluing (`DefectM 0`) across parallel speculative time windows. |
| `MgritCert` | Recursive multi-level `Parareal` certificate proving `DefectM 0` gluing across `O(log T)` time hierarchies. |
| `LightConeBubble` | Causally isolated `morton3d` tile cluster executing `K` local `ProperTick` steps in SRAM without global VRAM barriers. |
| `HashlifeDag` | Hash-consed canonical `morton3d` space-time DAG memoizing exact `2^(k-2)`-tick integer transitions in `O(1)` lookup time. |
| `EventSkipCert` | `CertChecker` certificate proving exact analytical skip equivalence across sleep or uncontested steady-state habit intervals. |
| `HubConvergence` | Zero-telepathy archipelago folding via physical `WaveScroll`/tool caravans, embodied Elder Emissaries, and Sheaf `H⁰/H¹` library curation. |
| `SparseCircuitCert` | `CertChecker` certificate proving bit-exact equivalence between sparse `ParIR` circuit execution and full `morton2d` `parEdgeFlux` conduction. |

| Technical Verb | Exact Meaning |
|---|---|
| `certify` | Check an untrusted certificate in Lean and return a kernel-checked proof witness. |
| `discharge` | Prove a `law` for all ticks `t : Nat` at compile time through `wrela prove`. |
| `distill` | Fit an offline physical dataset into a quantized `OpticalTT` or `FormulaBank` operator plus sparse `DefectM` residual. |
| `contract` | Multiply the six `r × r` integer matrices of an `OpticalTT` in GPU SRAM. |
| `pace` | Release one `ProperTick` on the host according to `TimeBridge` and `CNTVCT_EL0`. |
| `ablate` | Run a paired control with one named mechanism disabled under identical seeds and world laws. |

---

## 2. Acyclic Module, Crate, and Cartridge Map (Phases 40 to 44)

Keep the five-library Lean import order strictly acyclic (`WrelaCore -> WrelaLang -> WrelaIR -> WrelaBackends -> WrelaVerify`).
Keep `ParStmt` frozen at its 14 orthogonal constructors from Phase 36.

| Phase | New Lean Modules (`spec/`) | New `.Wrela` Modules & Cartridges (`cartridges/`) | Rust Crate Updates (`crates/`) |
|---|---|---|---|
| **40** | `WrelaVerify/TimeBridge.lean`, `WrelaVerify/ConservationLaws.lean` | `std/time_bridge.Wrela`, `std/geology.Wrela`, `std/botany.Wrela`, `std/matter.Wrela`, `std/knowledge.Wrela`, `std/library_3d.Wrela`, `std/museum_3d.Wrela`, `std/gallery_2d.Wrela`, `std/games_3d.Wrela`, `bench_v2/phase40_simulacrum.Wrela` | `wrela-host/src/time_bridge.rs`, `wrela-flash/src/chunk_pager.rs`, `wrela-flash/src/gutenberg_pack.rs`, `wrela-cli` (`wrela pace`) |
| **41** | `WrelaVerify/MoralInvariants.lean`, `WrelaVerify/SsmJepaCert.lean` | `std/body_21.Wrela`, `std/sensorium_24d.Wrela`, `std/ssm_jepa.Wrela`, `std/subgoal_plan.Wrela`, `std/pred_lang.Wrela`, `std/socratic_tutor.Wrela`, `std/moral_v2.Wrela`, `std/agent_mind_v2.Wrela`, `showcase/EmbodiedFrontier.Wrela` | `scripts/check_live_wiring.py`, `wrela-tune/src/ssm_jepa_miner.rs`, `wrela-flash/src/shared_culture.rs`, `wrela-cli/tests/phase41_cognition.rs` |
| **42** | `WrelaIR/OpticalMeraCert.lean`, extend `WrelaIR/ParObserve.lean` | `std/observe_holo.Wrela`, `bench_v2/phase42_holo_forest.Wrela` | `wrela-tune/src/optical_miner.rs`, `wrela-tune/src/photogrammetry_ingest.rs`, `wrela-gpu/src/holo_scanout.rs`, `wrela-cli/tests/phase42_scanout.rs` |
| **43** | Register Phase 40–42 witnesses in `WrelaVerify/Audit.lean` & `AntiVacuity.lean` | `showcase/FrontierWorld.Wrela` | `wrela-web` (`NativeRig` + `predicted_sensorium` lens + `TimeBridge` UI), `wrela-cli/tests/phase43_long_horizon.rs`, `docs/WRELA_FRONTIER_WORLD_REPORT.md` |
| **44** | `WrelaVerify/TimeWarpCert.lean` (register in `Audit.lean` & `AntiVacuity.lean`) | `std/time_warp.Wrela`, `std/hub_convergence.Wrela`, `bench_v2/phase44_century_burst.Wrela` | `wrela-host/src/parareal_sched.rs`, `wrela-host/src/lightcone_sched.rs`, `wrela-host/src/hashlife_dag.rs`, `wrela-host/src/archipelago.rs`, `wrela-cli/tests/phase44_time_warp.rs` |
| **46** *(Opt.)* | `WrelaVerify/SparseCircuitCert.lean` (optional Solid-State expansion; Phase 45 is Pi 5 OS in `WRELA_PI5_OS_ARCHITECTURE.md`) | `std/solid_state.Wrela`, `bench_v2/phase46_solid_state.Wrela` | `wrela-cli/tests/phase46_solid_state.rs` |

---

## 3. Phase 40: `TimeBridge`, Simulated Geology, Botanical Growth, and Conserved Matter

### 3.1 Objective

Establish an SI-calibrated physical world with exact proper-time invariance, correlated time acceleration, simulated geology, simulated botany, and emergent metallurgy.
Prove elemental mass, water, energy (`0 mJ`), Pipe Model, and proper-time conservation at compile time.

### 3.2 `WrelaVerify/TimeBridge.lean` and `crates/wrela-host/src/time_bridge.rs`

#### 3.2.1 Mathematical Specification (Bresenham Rational Accumulator & Proper-Time Invariance)

Fix one `ProperTick` to `Δτ = 1 / 20 s` (`50,000 µs`).
This rate matches human sensory fusion while cutting one simulated year to `630.7M` ticks (`~420M` waking ticks).
Align the four awake Lustre clocks plus the offline `@epoch` macro-clock:
- `@fast` (`@1x`): `20 Hz` (`50 ms`) for canonical 3D physics and cortical updates.
- `@med` (`@4x`): `5 Hz` (`200 ms`) for reaction-time cadence, syllables, and active thermal tiles.
- `@slow` (`@16x`): `1.25 Hz` (`800 ms`) for clauses and deliberative subgoal updates.
- `@deep` (`@64x`): `0.3125 Hz` (`3.2 s`) for live botanical growth and hydrology.
- `@epoch` (`bootstrap / inter-generation only`): `1 tick = 1 season` plus `T^{2^k}` operator squaring to evolve geology and forests across `1,000` years in `< 2 s` without distorting awake agent time.

Define the audited `@input` record in Lean (`WrelaVerify/TimeBridge.lean`):

```lean
inductive ClockMode where
  | realtime
  | burst
  | pausedResume
  deriving Repr, DecidableEq, BEq, Inhabited

structure TimeFrame where
  hwTick      : UInt64   -- Monotonic hardware crystal reading (CNTVCT_EL0 or CLOCK_MONOTONIC_RAW)
  humanDtUs   : UInt32   -- Quantized elapsed human microseconds for this tick
  gammaQ16    : UInt32   -- Fixed-point Q16 rate ratio dτ / dt_human (65536 == 1.0x)
  gammaDotQ16 : Int32    -- Bounded Q16 rate acceleration Δγ / Δt
  mode        : ClockMode
  pauseGapMs  : UInt64   -- Nonzero ONLY on the single tick following a pause-and-archive resume
  deriving Repr, DecidableEq, BEq, Inhabited
```

Use an exact integer Bresenham remainder-carried accumulator (Bresenham 1965 [1]) to compute `humanDtUs` with zero cumulative drift:
- Let `DT_US : Nat := 50_000` (exact integer microseconds for `1 / 20 s`).
- Maintain `rem : Nat` with `0 ≤ rem < gammaQ16`.
- At tick `k` with `gammaQ16 > 0`:
  - `num := rem + 50_000 * 65_536`
  - `humanDtUs := num / gammaQ16`
  - `remNext := num % gammaQ16`
- Over any horizon `[τ₀, τ₁)` with constant or varying `gammaQ16[k]`, prove exact integral conservation within `1 µs` of `∑ Δτ / γ(k)`.

#### 3.2.2 Required Lean Theorems (`WrelaVerify/TimeBridge.lean`)

1. `proper_time_reparam_invariant`: Internal `ParProg` dynamics must ignore `TimeFrame` wall fields (`hwTick`, `humanDtUs`, `gammaQ16`, `gammaDotQ16`). Any two wall-clock schedules (`1×`, `100×`, variable ramp) then produce bit-identical `stateHash(τ)` and cortical state.
2. `clockMapCert_sound`: Instantiate `CertChecker (List TimeFrame) ClockMapCert` proving monotonicity (`hwTick[k] ≤ hwTick[k+1]`), bounded acceleration (`|gammaDotQ16| ≤ MAX_ACCEL_Q16`), exact Bresenham remainder bounds, and zero rounding drift.
3. `pause_zero_tick_invariant`: Archiving at tick `τ` and resuming after any `pauseGapMs` executes `0` simulation ticks (`Δτ = 0`) and preserves `stateHash(τ)` bit-for-bit.
4. `realtime_slip_detected`: In `.realtime` mode (`gammaQ16 = 65536`), if `|hwTick[τ] - (hwTick[0] + τ * crystalPerTick)| > jitterBound`, the slip syndrome returns nonzero (`slipDefect ≠ 0#32`).

#### 3.2.3 Host Pacer (`crates/wrela-host/src/time_bridge.rs`)

- Read `CNTVCT_EL0` and `CNTFRQ_EL0` via safe platform clock APIs (`mach_continuous_time` / `mach_timebase_info` on macOS, `CLOCK_MONOTONIC_RAW` on Linux).
- Compute `crystalPerTick = freq / 20` (`1,200,000` ticks at `24 MHz`).
- In headless `Burst` mode, encode `N = 64..1,024` fixed-`Δτ` ticks per zero-sync GPU command buffer with `0 Hz` human scanout.
- In interactive `Realtime` or slow-motion mode, keep `ProperTick` fixed at `20 Hz` and drive `ObservePipe` at arbitrary display refresh (`60 / 120 / 240 Hz`) via exact integer `Pga16` interpolation.
- If real GPU tick time exceeds the budget for the requested `gammaQ16`, emit a nonzero `slipDefect` flag instead of stretching `Δτ`.

### 3.3 Simulated Geology (`cartridges/std/geology.Wrela` & `crates/wrela-flash/src/chunk_pager.rs`)

#### 3.3.1 Tricky Math: Pure-Integer Virtual-Pipe Hydraulic Erosion (Mei et al. 2007 [2])

Naive floating-point erosion loses water mass or creates negative water heights.
Implement conserved integer virtual-pipe erosion on `grid2d(64, 64)` heightfields during `grow_geology @deep` using `fix16` (Q8.8) heights:
1. Each cell stores `rockH`, `soilH`, `waterH`, `sediment`, and four non-negative outflow pipe fluxes `(fL, fR, fT, fB) : u32`.
2. Update each pipe flux from total height difference `ΔH = (rockH + soilH + waterH)[u] - (rockH + soilH + waterH)[v]`:
   `f_dir' = max(0, f_dir + ((ΔH * GRAV_Q8) >> 8))`.
3. Compute total outflow `fSum = fL' + fR' + fT' + fB'`.
4. **Exact Mass-Conservation Scaling:** If `fSum > waterH[u]`, scale every outflow integer down by `f_dir'' = (f_dir' * waterH[u]) / fSum` (with integer floor guaranteeing `fL'' + fR'' + fT'' + fB'' ≤ waterH[u]`!).
5. Apply conserved `parEdgeFlux`: `flux waterH[u -> v] = f_uv''`. Water height never becomes negative, and total water mass is bit-exact conserved across all ticks!
6. Compute sediment capacity from local integer flow speed `|fL - fR| + |fT - fB|` and slope `max(|ΔH|, MIN_SLOPE_Q8)`. Transfer exact integer mass between `soilH` and `sediment` via `shear` so total `rockH + soilH + sediment` is bit-exact conserved.

#### 3.3.2 Stratified Crust, Ore Veins, and Cold Chunk Paging

- Deposit stratified `morton3d(16)` chunks (`4,096` voxels per chunk) from an 8-byte seed: `Bedrock`, `Limestone`, `Flint`, `Clay`, `Coal`, and hydrothermal `IronOxide` veins along deterministic fault planes.
- Compress sleeping chunks into `cold_bank : formula_slab` via `crates/wrela-flash/src/chunk_pager.rs` (cold chunks consume `0 µs/tick`).
- Wake only chunks inside an agent's active `LightCone` radius.
- When mining removes a solid voxel, run a bounded 4-iteration integer load-transfer check on adjacent voxels (`stress > supportCap`). Unsupported ceilings then collapse physically and spawn fragments into `pool Item`.

### 3.4 Simulated Botanical Growth (`cartridges/std/botany.Wrela`)

#### 3.4.1 Tricky Math: Self-Organizing Trees & Pipe Model (Palubicki et al. 2009 [3]; Shinozaki et al. 1964 [4])

Represent each tree skeleton in `pool Branch = active(max: 2048)`:
- Columns: `parent : idx<Branch>`, `pos : vec3<fix16>`, `dir : vec3<q12>`, `area : u32`, `auxin : i32`, `water : i32`, `sugar : i32`, `budState : u32`, `age : u16`.
- Execute growth strictly on the `@deep` clock:
  1. **Light Harvesting:** Sample local `morton3d` sunlight at each terminal bud; cast integer shadow attenuation downward into the `morton3d` light column.
  2. **Basipetal Auxin & Acropetal Water (`parEdgeFlux`):** Terminal buds inject auxin proportional to light. `parEdgeFlux` transports auxin down to roots (suppressing side buds when `auxin > APICAL_THRESH`) and carries water up from soil moisture.
  3. **Phototropic Growth (`spawn`):** Unsuppressed buds with `sugar > SPAWN_COST` spawn a child branch segment rotated toward the local `morton3d` light gradient via a small-angle `Pga16` Q12 rotor.
  4. **Shinozaki Pipe Model (`law pipe_monotonic`):** Accumulate leaf-bud demand bottom-up (`demand[p] = sum(demand[c])`). Update `area[p] = max(area[p], demand[p])` so trunks thicken additively and never shrink after self-pruning (Shinozaki et al. 1964 [4]).
  5. **Self-Pruning (`retire`):** Retire interior shaded branches when `sugar` stays negative for `PRUNE_TICKS`, spawning fallen wood items into `pool Item`.
- At `@fast` (`20 Hz`), each terminal bud cluster exports `(pos, dir, age, leaf_density, hydration, season)`. These parameters drive `Pga16` wind sway and Phase 42 `OpticalTT` foliage clusters.

### 3.5 Conserved Mesoscale Matter, Thermodynamics, Metallurgy, and Modal Acoustics (`cartridges/std/matter.Wrela`)

#### 3.5.1 Tricky Math: Enthalpy-Form Stefan Phase Change & Stoichiometric Conservation

Never store raw temperature `T` as the conserved state variable, because latent heat of melting breaks energy conservation.
Store **conserved thermal enthalpy `H_mJ : i32`** plus **8 conserved species masses** (`fiber8<u16>` = `16 B` = `1 × v128`!):
- Lane 0: `Stone/Flint`
- Lane 1: `IronOxide` (ore)
- Lane 2: `Iron` (metal)
- Lane 3: `Carbon` (wood / charcoal / steel carbon)
- Lane 4: `Clay/Ceramic`
- Lane 5: `Water`
- Lane 6: `Air/O2`
- Lane 7: `Biomass/Fuel` (edible biological energy)

Derive Kelvin temperature `T_K` via a monotone pure-integer piecewise-linear LUT `enthalpy_to_kelvin(H_mJ, totalMass, species)` with flat latent-heat plateaus at `273 K` (water freeze/melt) and `1811 K` (iron melt).
Gate all thermal and chemical passes on a **1-bit active-tile mask** (`T_K != T_AMBIENT || reacting != 0`) so `99.9%` of cold rock runs in `0 µs` on `@med`:

1. **Thermal Conduction (`parEdgeFlux` on `@med`):** `q = ((T_K[u] - T_K[v]) * k_cond) >> 8`; `flux H_mJ[u -> v] = q` (exact `0 mJ` drift!).
2. **Combustion (`T_K ≥ 573 K`):** `Wood(1) + O2(1) -> Gas + ΔH_comb` (conserved chemical enthalpy moves into `H_mJ`).
3. **Pyrolysis / Charcoal (`T_K ≥ 623 K` & `O2 < O2_LOW`):** `Wood(2) -> Charcoal(1) + Gas + ΔH_pyr` (higher energy density fuel).
4. **Bloomery Smelting (`T_K ≥ 1450 K`):** `IronOxide(2) + Charcoal(3) -> Iron(2) + CarbonInSteel(c) + CO2` (trapping heat inside a clay/stone enclosure with airflow raises `T_K` above `1450 K`).
5. **Forging, Quenching, and Physical Fracture:**
   - Malleability rises monotonically for `T_K > 1100 K`.
   - Hammer impact deforms an item's `edgeRadiusQ8` proportionally to `impactImpulse * malleability(T_K)`.
   - Rapid cooling into `Water` (`ΔT_K > QUENCH_RATE` in `1` `@med` tick) increments integer `hardnessQ8` (martensitic quenching).
   - Mining or chopping evaluates pure physical contact stress: `stress = (impactImpulse << 8) / max(1, edgeRadiusQ8)`. Fracture succeeds strictly when `stress > target.fractureToughness` (zero hardcoded tool IDs!).
6. **Conserved Physical Modal Acoustics (Zero Hardcoded Instruments):**
   - Derive fundamental pitch `f0_q8` and sustain `modalQ8` from `(hardnessQ8, density, span, cavity)` via an integer square-root LUT.
   - On `[11] contact/strike` or `[20] vocal_chord_8d` cavity excitation, convert an exact integer fraction of kinetic `mJ` into an `8D AcousticWave` (`0 mJ` drift).
   - Shaping, hollowing, or quenching wood, clay, stone, and steel organically shifts pitch and sustain with zero music macros or music rewards.
7. **Precision Tool-Bootstrapping Laws (Joints, Sub-Millimeter Workpieces, and Conserved Relays):**
   - **Geometric Contact Joints (`Pga16`):** Pin-in-hole forms a 1-DOF revolute axle, bar-in-groove forms a 1-DOF linear slide/vise, and hot hammer-welding (`T_K > 1300 K`) or kiln-fired clay fuses parts into one compound rigid body.
   - **Local `0.25 mm` Workpiece Precision:** Keep terrain on coarse `morton3d` voxels while `pool Item` workpieces hold local `fix16` tolerances (`toleranceQ8`). Clamping parts into physical vises, jigs, or waterwheel lathes refines fit and cuts joint friction.
   - **Conserved Electrical and Magnetic Relay Coupling (`parEdgeFlux`):** An iron/carbon + mineral-water galvanic cell converts chemical enthalpy into integer voltage `V_mV`. Charge flows along conductive metals with exact Joule heating (`I²R -> H_mJ`, `0 mJ` drift), and current near iron pulls adjacent hinged iron switches (zero hardcoded logic blocks).

### 3.6 Physical Knowledge Artifacts, 3D Gutenberg Library, Artifact Museum, 2D Gallery, and 3D Games (`std/knowledge.Wrela`, `library_3d.Wrela`, `museum_3d.Wrela`, `gallery_2d.Wrela`, `games_3d.Wrela`)

- Define unpowered `WaveScroll` and `ShelfBrick` props (`E_comp == 0` persistence across power loss).
- Emit `8D WHT8+E8` harmonic glyphs strictly when an agent executes `optical_zoom ∈ {1, 2}` within `cheb <= 4` and `!is_occluded`.
- Pre-allocate `37` conserved material/physics demo props (melting, buoyancy, optics, magnetism, acoustics, quenching) at `tick == 0` (`0` runtime spawns, `0 mJ` drift).
- Build a massive 3D physical Project Gutenberg library (`std/library_3d.Wrela` + `crates/wrela-flash/src/gutenberg_pack.rs`) stocked with `1,000+` verified copyright-open volumes (scaling to `10,000+` volumes).
- Pack cold book pages into `cold_bank : formula_slab` on NVMe/OPFS so the entire 3D library streams lazily within `<= 128 MB` active RAM.
- Reserve a sealed held-out evaluation wing (Zone 15) with verified `0.0000%` 8-gram overlap against all training shelves.
- **3D Human Artifact Museum (`std/museum_3d.Wrela`):** Stock a museum wing with `CC0` Smithsonian 3D and Poly Haven human artifacts (tools, fossils, vessels, musical instruments, scientific devices). Bind each artifact to a compact integer `shape` SDF, real `MatterFiber` density/acoustics, an `OpticalTT` slot, and a physical `WaveScroll` plaque for ostensive English grounding.
- **2D Picture, Abstract Art, and Drawable `WaveCanvas` Gallery (`std/gallery_2d.Wrela`):** Mount flat `~2–4 KB` sparse 2D `WHT` slabs (`E_comp == 0`) inside `cold_bank`. Include `CC0` photographs matched to 3D Museum artifacts, distant-world photographs (polar bears, oceans, galaxies), abstract or impossible-geometry artworks (`H¹ != 0`), and blank drawable slates. Let multi-modal `sensorium[a]` (flat depth + flat contact vs. rich 2D optics) ground `Witnessed` vs. `DepictedIn` vs. `Imagined` Theory of Mind naturally.
- **Physical 3D Tabletop Games and 2D Puzzle Slates (`std/games_3d.Wrela`):** Place conserved 3D Chess, Go, Scrabble, Mancala, Dice, and single-sided `WaveCanvas` Playing Cards on courtyard tables beside `WaveScroll` rulebooks. Forbid hardcoded move-legality engines. Tile and card privacy emerge purely from 3D `BlanketScope` LOS occlusion. Fair play and Scrabble word challenges rely on voluntary norms, Layer C eyewitness checks, and dictionary `VoluntaryShelfLookup`. Add procedural zero-instruction 2D rule-discovery `WaveCanvas` puzzle slates (Sokoban, Lights Out, cellular automata, peer-authored puzzles). Enforce strict `0%` overlap against sealed ARC-AGI-3 evaluation tasks.
- **Physical Lab, Proof-Checker, Symbolic Verifier, and Open Problems Shelf:** Equip the study wing with conserved instruments (abacus, scale, ruler, compass, pendulum, thermoscope, prism, monochord, inclined planes). Stock classical math and engineering treatises (Euclid, Agricola, Vitruvius). Place `mJ`-powered mechanical Proof-Checker and Symbolic/Circuit Verifier desks in the Library Wing (`VALID` chime vs. `MISMATCH` thud, zero answer hints). Add an offline Open Problems Shelf holding formal math conjectures and circuit optimization `WaveScroll`s checked strictly on those desks.

### 3.7 Procedural Steps for Phase 40

1. Implement `spec/WrelaVerify/TimeBridge.lean` with `TimeFrame`, `ClockMapCert`, and the four required theorems.
2. Register all `TimeBridge` theorems in `spec/WrelaVerify/Audit.lean`.
3. Implement `crates/wrela-host/src/time_bridge.rs` with `CNTVCT_EL0` pacing and the integer Bresenham accumulator.
4. Implement `crates/wrela-flash/src/chunk_pager.rs` for cold geological chunks and `gutenberg_pack.rs` for 3D library slabs.
5. Implement `cartridges/std/geology.Wrela`, `botany.Wrela`, `matter.Wrela`, `time_bridge.Wrela`, `knowledge.Wrela`, `library_3d.Wrela`, `museum_3d.Wrela`, `gallery_2d.Wrela`, and `games_3d.Wrela`.
6. Implement `spec/WrelaVerify/ConservationLaws.lean` to discharge water, mass, enthalpy (`0 mJ`), and Pipe Model laws.
7. Build `cartridges/bench_v2/phase40_simulacrum.Wrela` testing geology, botany, and the full physical smelting/forging chain.
8. Add negative anti-vacuity tests for backward `hwTick`, `dt` stretching, water mass leak, enthalpy leak, and invalid `ClockMapCert`.
9. Run `cd spec && lake build && ./check-axioms.sh` and `cargo test --offline`.
10. Commit Phase 40 and pass independent fresh-context review before starting Phase 41.

### 3.8 Phase 40 Exit Gate

- `wrela prove` discharges water conservation, elemental mass conservation, `0 mJ` thermal+chemical energy conservation, Pipe Model monotonicity, and `proper_time_reparam_invariant`.
- Running `phase40_simulacrum.Wrela` at `1×` realtime, `100×` burst, and `1× -> 50× -> Pause -> 1×` produces bit-identical `stateHash(τ)` at tick `τ = 2,400`.
- The physical chain `mine ore -> make charcoal -> smelt iron/steel in clay kiln -> quench blade -> chop wood` executes with zero hardcoded crafting recipes and `0 mJ` drift.
- All negative tests fail closed cleanly.

---

## 4. Phase 41: Unified `AgentMindV2`, Two Frontier Loops, and Full Layers A–D Moral Stack

### 4.1 Objective

Port every empirically validated cognitive, linguistic, and moral mechanism from Wrela v1 onto the single `ParIR` GPU engine.
Close the two frontier cognitive loops (Symbolic → Motor backward-chaining and online `ParAD` predictive-coding language) while eliminating v1's two-engine split and legacy duplicate structs.

### 4.2 Strict 21 Raw Body+Senses Actuators and CI Anti-Cheat Guard

Freeze the agent actuator interface in `cartridges/std/body_21.Wrela` to the exact 21 raw commands validated in Wrela v1:
- `[0]` `rest` (low-power metabolic recovery)
- `[1..8]` 8-direction thrust (transformed through each agent's unknown per-body `BodySchema` matrix)
- `[9..11]` `grasp`, `release`, `contact/strike`
- `[12..15]` `gaze +`, `gaze -`, `optical_zoom d=1` (fovea), `optical_zoom d=2` (wide-field)
- `[16..19]` `electroreception`, `thermal_scan`, `sonar_ping` (pays real heat + sound mJ), `scent_sample`
- `[20]` `vocal_chord_8d` (strict `>= 4 mJ` fee = `1 mJ` heat + `3 mJ` sound, `SPEECH_HEARING_RANGE = 4`, eye-level LOS occlusion on speaker and pointed referent)

Port `scripts/check_live_wiring.py` into this repository as an automated CI guard. The script fails CI if any cartridge or crate adds domain macros (`MineRock`, `SmeltSteel`, `Forage`, `AgentGoal`, `SK_IDX_*`), flat action-ID rewards, or telepathy loops.

### 4.3 Unified `24D` (`leech24 = 3 × fiber8<i16>`) `sensorium[a]` Inside `BlanketScope`

Define `cartridges/std/sensorium_24d.Wrela` using compile-time `BlanketScope` (`blanket(a)`) and `ObservePipe`:
- **Block 1 (`fiber8<i16>`):** Foveated `ObservePipe` `WHT-8` optical radiance and `WaveScroll` harmonic glyphs (`cheb <= 4`, `!is_occluded`).
- **Block 2 (`fiber8<i16>`):** Exact LOS raymarch range, local surface normal gradient, and `Pga16` egocentric optical flow.
- **Block 3 (`fiber8<i16>`):** Carries the 4 occluded non-human senses (electroreception, thermal/stress, 3D sonar echo, forensic scent) and `8D AcousticWave`. It also packs metabolic/injury state (`E_met`, limb HP) and the `TimeBridge` dual-clock transducer.

### 4.4 Clean-Slate `AgentMindV2` (`cartridges/std/agent_mind_v2.Wrela`)

Remove v1's duplicated legacy `PropositionGraph`/`LanguageCortex` fields.
Unify the entire mind into four clean layers compiled via `ParIR` to GPU:

#### 4.4.1 Layer 1: Multi-Rate Sparse Cortical Backbone (`TierLCortexLive` + Benna-Fusi Cascade)
- Run 4 Lustre clocks (`@fast 1x`, `@med 4x`, `@slow 16x`, `@deep 64x`) over packed E8 columns (`0.375 bits/weight`). Apply homeostatic `k`-WTA (`k = 256`) to stop bully-column collapse and keep `100%` utilization.
- Implement **4-tier bidirectional integer Benna-Fusi cascade synapses** (Benna & Fusi 2016 [5]). Each active synapse holds four `i16` tiers `(u0, u1, u2, u3)` exchanging flux `q_i = (u_i - u_{i+1}) >> shift_i` (`shift = [1, 3, 5]`) for linear memory lifetime.
- Include ternary inhibitory planes (`{-1, 0, +1}`), astrocyte metabolic throttling under low `E_met`, and surprise-driven structural neurogenesis.

#### 4.4.2 Layer 2: Embodied Motor, Habits, and Sleep Consolidation
- Wire `DirectColReadout` (`idx<Col>` over `65,536..1,048,576` sparse slots × `21` actions + `1` value), 8-step cortical TD(λ), 128-step episodic forward model, online `BodySchema` calibration, and `PeripheralGanglia` reflexes.
- Implement 3-tier recursive `MotorChunk`s (chunks-of-chunks, span `≤ 36`), awarding metabolic energy discounts strictly after circadian sleep habitualization (`executions >= 4 ∧ avg_reward_q8 >= 48`).
- Enable top-surprise **Sleep Episodic Replay** and **`CombinatorLibrary`** positive-MDL motif mining during circadian sleep cycles.
- Gate affordance empowerment smoothly by homeostatic sufficiency so exploration never erodes established habits (fixing v1 Phase S's `-69%` habit-energy trade-off).
- Unify storage-layer `SharedCultureStore` E8 tile deduplication (`crates/wrela-flash/src/shared_culture.rs`, zero runtime telepathy) with `FormulaBank`.

#### 4.4.3 Breakthrough Loop A: Latent PUCT-MCTS, `DreamCoder` Abstraction, Goldilocks Self-Play, and Test-Time Scaling (`cartridges/std/subgoal_plan.Wrela`)

To cross v1's L5 engineering cliff and scale to full-rule tabletop games, multi-step proofs, and deep engineering without domain macros:
1. Store grounded causal observations strictly in `HTable` (`131,072` slots) as typed tuples `(subj, rel, obj, evidQ15, tick)` including `Causes(precondHash, actionTag, effectHash)` mined solely from lived transitions.
2. **Operator-Squaring (`T^{2^k}`), Latent PUCT-MCTS, and Neural-Guided Levin Search ($Kt_\theta$):** Compress the `Causes` graph into a low-rank `FormulaBank` `TT` (`k = 8..16` squarings). Run `mJ`-metered Latent PUCT-MCTS (`15–40` steps deep, `N_dream = 64..1,024`) guided by prior $P_\theta$ over `KBank` combinators (Levin 1973 [37]). Order search by $Kt_\theta(p) = -\log_2 P_\theta(p) + \log_2 \text{time}(p)$, collapse plans via `Sheaf H⁰`, and flag contradictions (`H¹ != 0`).
3. **SSD-Backed `KBank` and `DefectM == 0` Rule Synthesis (Ellis et al. 2021 [36]):** Move `CombinatorLibrary` into an append-only hash-consed `cold_bank` DAG (`~32 B/node`, `10⁶–10⁸` nodes). Index nodes by `hv4k` for `< 0.5 ms` retrieval. Restrict base primitives to `~20` domain-agnostic mathematical/spatial combinators (`id, compose, pair, cond, add/sub/shift, grid_get/set, fold_fuel, hv4k_match`). Admit new skills, lemmas, meta-combinators, or world rules strictly on positive MDL gain (`ΔKt > 0` across `>= 2` traces). Lock exact `DefectM == 0` rules into PUCT-MCTS and physical `WaveScroll`s.
4. **Goldilocks Self-Play and `Sheaf H¹` Experiments:** Target intrinsic curiosity toward learnable challenges (`~50%` predicted success) verified by real physics or the Proof-Checker Desk. Peers pose progressively harder lemmas, blueprints, and self-play board positions while designing active `Sheaf H¹` experiments to falsify `Disputed Scrolls`.
5. **Test-Time Deliberation Scaling:** Allow Layer B Metacognitive Pause to hold `[0] rest` across `10–200` `ProperTick`s (`0.5–10 s`) on hard proofs, games, or prototypes. Spend real `mJ` running thousands of PUCT-MCTS and physical `WaveScroll` scratchpad steps before committing an action.

#### 4.4.4 Breakthrough Loop B: Unified Full-E8 Sparse MoE `parScan` Backbone (`NUM_EXPERTS = 4..256`) and Sleep `ParAD` BPTT (`cartridges/std/pred_lang.Wrela`)

Unify vision, language, `WaveCanvas` diagrams, and causal reasoning into one full-`E8` (`0.375–1.0 b/w`) sparse Mixture-of-Experts hierarchy with zero offline LLM pretraining and zero live weight sharing between living agents:
1. **Scalable Full-E8 Sparse MoE and `K-HyperNet` Synthesis ([38]):** Build a 12-to-16-layer pure-integer `WHT-8` + `parScan` selective SSM / RWKV MoE (`top-2` routing; [6], [7], [8]). Start at `NUM_EXPERTS = 4` (`~16M` total / `~4M` active) on M4 dev. Scale via surprise-driven neurogenesis to `NUM_EXPERTS = 128..256` (`2B–4B` explicit `E8` = `~188–500 MB`) on GCP G4. Add `K-HyperNet` (`32–256 B` `KBank` generators unfolding into structured `E8`/`TT` experts + sparse `DefectM` residuals). Span `100B–1T` effective structured parameters while holding active compute at `~64M` ops/tick. Refactor learned sleep weights back into shorter `KBank` generators (`ΔKt > 0`), keeping `{-1, 0, +1}` ternary strictly on lateral inhibitory planes.
2. **Online `CombinatorLibrary` Morpheme Discovery and Graduated Library Wings:** Let `CombinatorLibrary` mine subword morphemes (`forge`, `-ed`, `-ing`) from live optical reads to cut sequence length `3×`. Organize the 10,000-book Gutenberg Library in graduated wings (primers/fables → natural history/craft/museum plaques → dialogues, essays, philosophy, and the Open Problems Shelf).
3. **Awake Local Updates + Circadian Sleep `ParAD` Chunked BPTT (Blelloch 1990 [22]):**
   - While awake, buffer strictly what the agent's own quartz shards physically read (`WaveScroll`) or heard (`AcousticWave`) into its private episodic `cold_bank` journal. Run fast `K = 4` local e-prop updates (`>> 3` trace decay) on live ticks.
   - During circadian sleep, run exact pure-integer chunked BPTT via `parScan` (`O(log N)` stages, `ADMode.agentInternal`). Apply `sat16`-clamped Integer-Muon updates (3-step Q15 Newton-Schulz orthogonalization over `8 × 8` `fiber8` blocks). Replay strictly the agent's own lived journal interleaved with older chapters (zero cross-agent live gradient sharing).
   - **Hierarchical `MERA` Lifetime Memory (`O(log T)`):** Compress each day into one `hv4k` Day Node, 30 days into one Month Node, and 12 months into one Year Node in `cold_bank`. Query multi-decade memories in `~16` `hv4k` hops (`< 50 µs`) during Test-Time Deliberation.
4. **Inner-Editor Counterfactual Rehearsal and Hard Grounding Lock:** Before voicing on actuator `[20]` or writing onto a `WaveScroll`, evaluate `4–16` parallel `mJ`-metered internal drafts through the unified MoE. Verify every asserted proposition against `HTable` and `PhasorState`, and score listener clarity via `MoralMindState` role-swap. Emit only learned uncertainty or Socratic questions if evidence is missing (`0` hallucinations).
5. **Spatial 5-Guild Division of Labor (`256B` Collective E8):** Place five workshops (`200–500 m` apart: Foundry, Optics, Math/Proof, Library, Acoustics) linked by physical `WaveScroll` peer-review mailboxes. Surprise-driven `E8` neurogenesis specializes the 64 agents across distinct domains while keeping per-agent active compute at `~64M`.

#### 4.4.5 Optional A/B Arm: Zero-Text `SsmJepaPrior` Evolutionary Sensory World Model (`cartridges/std/ssm_jepa.Wrela`, `WrelaVerify/SsmJepaCert.lean`, `wrela-tune/src/ssm_jepa_miner.rs`)

Test whether a pre-wired mammalian-style spatial physics prior accelerates embodied discovery without adding language bias or breaking tabula-rasa culture.
Run every evaluation as a paired A/B test (`arm_ssm_jepa` vs. `arm_tabula_rasa`) under identical seeds, world laws, and blind controls:

1. **Zero-Text Stage-0 Dataset Provenance:** Record unlabeled `24D` `sensorium[a]` trajectories and raw `body_21` actions from blind random-walk physics rollouts in Phase 40 terrain. Set `WaveScroll` count, Gutenberg text, task rewards, and social labels to `0`.
2. **Pure-Integer Encoder and Contractive `parScan` SSM Backbone (Gu & Dao 2023 [24]; Smith et al. 2023 [25]):**
   - Encode `sensorium[a]` (`leech24`) through two `WHT-8` + `E8`-quantized integer layers into latent `z_t : array<fiber8<i16>, 8>` (`64D`, `128 B`).
   - Maintain a fixed `O(1)` recurrent state `h_t : array<fiber8<i16>, 16>` (`128D`, `256 B`) updated by `h_t = ((A_q15 ⊙ h_{t-1}) >> 15) + ((B_q15 ⊙ u_t) >> 15)`.
   - Bound every diagonal decay entry to `0 <= A_q15 <= 32_700` to guarantee BIBO stability and zero multi-year state overflow.
   - Train and replay buffered trajectories in `O(log N)` parallel depth using `parScan` over associative pairs `(A_q15, b_t)`.
3. **Collapse-Free JEPA Latent Objective (`ADMode.offlineDistill` — LeCun 2022 [26]; Assran et al. 2023 [27]; Bardes et al. 2024 [28]):**
   - Predict multi-horizon future latents `ẑ_{t+k} = P_φ(h_t, a_{t..t+k-1})` for `k ∈ {1, 4, 16}` (`@fast`, `@med`, `@slow`) without predicting raw pixels or words.
   - Update target encoder `E_ξ` by pure-integer EMA `ξ' = ξ + ((θ - ξ) >> 8)` with stop-gradient on target `z_{t+k}`.
   - Minimize integer Huber latent error `|ẑ_{t+k} - z_{t+k}|` plus an integer VICReg variance floor (`var_q12 >= V_MIN`) to prevent constant-vector collapse.
   - Pack distilled weights into `FormulaBank` (`<= 1 MB` default for `SeedBundle` portability; scalable to `2–6 MB` in `cold_bank`).
4. **Kernel-Checked `SsmJepaPriorCert` (`WrelaVerify/SsmJepaCert.lean`):**
   - Certify `zeroTextCorpus == true`, `contractiveA_q15` (`0 <= A_q15 <= 32_700`), `blanketInputOnly`, and `sramFootprint <= 16_384 B` before any cartridge loads the prior.
5. **Online Runtime Coupling Inside `BlanketScope`:**
   - Feed `z_t` into `TierLCortexLive`, route latent surprise `|ẑ_t - z_t|` into curiosity and `Sleep Episodic Replay`, and run counterfactual rollouts over `P_φ`.
   - Adapt a rank-8 integer residual adapter online via `ADMode.agentInternal` so agents master novel crafted tools.
   - Keep `PredLangStack`, `HTable` propositions, and `MoralMindState` `100%` tabula rasa in both arms.

### 4.5 Complete Layers A–D Moral, Contemplative, and Constitutional Stack (`cartridges/std/moral_v2.Wrela` & `WrelaVerify/MoralInvariants.lean`)

Implement every validated v1 mechanism in pure integer arithmetic with zero religious labels and zero hardcoded scripts. Enforce zero telepathy (`cheb <= 4 && !is_occluded`) at compile time through `BlanketScope`.

1. **Layer A Constitutional Floor and `GodelSwitch` Anti-Wireheading (`WrelaVerify/MoralInvariants.lean`):**
   - Prove `layerA_non_overridable` and `godelSwitch_preserves_invariants`: `GodelSwitch` evolves only plasticity/search parameters and `K-HyperNet` weight generators (`parScan` decay, PUCT `c_puct`, sleep replay, `KBank` `ΔKt`, MoE routing). No learned weight or `GodelSwitch` edit can alter Layer A clamps, `BlanketScope`, Hard Grounding Lock, `< 95%` apophatic cap, or homeostatic energy laws.
2. **Layer B — Six Toggleable Bottom-Up Primitives (`MoralStackConfig` bitmask `u8`):**
   - **Bit 0 — Sensory Non-Parochial Vicarious Empathy:** Attenuated Q12 echo of physically sensed nearby peer distress/relief (`cheb <= 4`, `!is_occluded`), uniform across all lineages.
   - **Bit 1 — Other-Empowerment Preservation (Klyubin et al. 2005 [9]; Turner et al. 2020 [10]):** Penalize candidate rollouts that shrink nearby peers' reachable action/option count relative to a counterfactual `rest` baseline.
   - **Bit 2 — World-Model Role-Swap Symmetry:** Evaluate any rollout that affects a nearby peer (`cheb <= 4`) under swapped `(self <-> peer)` indices. Use the agent's learned forward model to penalize asymmetric exploitation.
   - **Bit 3 — Satisficing / Non-Clinging Sufficiency:** Apply diminishing marginal utility (`>> 2` above `E_COMFORT_LO`, `0` above `E_COMFORT_HI`). Add gentle value decay to stop compulsive hoarding and Ostrom commons collapse.
   - **Bit 4 — Metacognitive Discernment Pause & Apophatic Certainty Ceiling:** Dampen fast-action precision on arousal spikes so `@slow`/`@deep` layers weigh in. Enforce `APOPHATIC_CERTAINTY_CAP_Q15 = 31_129` (`< 95%`, proved in `MoralInvariants.lean`).
   - **Bit 5 — Ostrom Commons Carrying Capacity & Forensic Partner Memory (Ostrom 1990 [11]):** Bind finite zone regeneration rates on geology, forest, and fuel resources. Fold forensic scent and visual peer signatures into `hv4k` SDRs.
3. **Layer C — Girardian Anti-Scapegoating, Anti-Victimhood-Idolatry, and Franklian Forward Agency:**
   - **Zero Prestige / Zero Punitive Authority from Unverified Claims:** Verify in `MoralInvariants.lean` (`unverified_claim_zero_prestige`) that unverified harm claims add `0` social prestige and `0` punitive leverage.
   - **Evidence-Gated Bounded Restoration:** Only local occluded eyewitness/forensic evidence (`evidQ15 >= RESTORE_THRESH`) triggers bounded concrete repair, which zeroes out cleanly upon completion (zero permanent grievance ledger).
   - **Recursive Anti-Mob Symmetry:** Apply the convergent low-evidence blame detector identically to *every* crowd, including counter-mobs piling onto an accused peer (`recursive_antimob_symmetric`).
   - **Franklian Forward Agency & Universal Dignity Floor:** Clear injury states into forward empowerment commitments once the agent recovers. Keep empathy, Other-Empowerment, and the `< 95%` cap active even for offending peers.
   - **Permanent Non-Anthropomorphic 8-Shard `NativeRig` Only (Zero `GuestGenome`):** Render every agent strictly as an austere 8-shard basalt-and-quartz constellation orbiting an empty center. Pair 4 frosted-quartz sensory shards with 4 matte-basalt actuation/acoustic shards (zero eyes, zero bilateral arms). Expose raw integer state (`stateHash`, `E_met`, active columns) in one click.

### 4.6 Ostensive English Grounding, Voluntary Shelf Lookup, and Unscripted Socratic Teaching (`cartridges/std/socratic_tutor.Wrela`)

Carry forward v1's exact pure-embodied language and Socratic pedagogy with zero memory injection and zero mind peeking:
1. **Ostensive In-World English Tutor (`T1–T2`):** An embodied Slow-One tutor physically points at concrete entities, materials, actions, and peers (`stone, iron, wood, fire, charcoal, water, wall, scroll, warm, cold, me, you, them, give, take, hit, heat, quench, true, false`). The tutor emits 1-tick `8D` acoustic waves (`cheb <= 4`, `!is_occluded`), and agents suppress CV-CV pidgin under English immersion (`0` pidgin).
2. **Voluntary Threshold-to-Shelf Lookup (`U1b`):** Verify all four autonomous reading outcomes with zero forced fetch macros. Cover `ConfidentRecall`, `VoluntaryShelfLookup` (walking via raw actuators to `cheb <= 1` of a `ShelfBrick`), `DeferredSurvival` (deferring under Layer A when fuel is low), and `HonestUncertaintyNoExit`.
3. **Unscripted Physics-Driven Socratic Teacher (`U1c`):** Read strictly public unoccluded speech, physical world outcomes (geology, fire, smelting, quenching, 37 demos), and physical Project Gutenberg scrolls. Falsify wrong peer claims with physical counterexamples and pull literary/scientific questions directly from physical shelf scrolls.
4. **Emergent Elder-as-Socratic-Peer (`U1d`):** When an unoccluded peer contradicts an Elder's witnessed fact, the Elder's `PhasorState` contradiction spikes. The Elder then emits a grounded question using only learned interrogative words, while a `Stone-Wall Occluded` Elder stays at `0` contradiction.

### 4.7 Procedural Steps for Phase 41

1. Port `scripts/check_live_wiring.py` to enforce zero domain macros, zero telepathy, and zero flat action-ID bonuses.
2. Implement `spec/WrelaVerify/MoralInvariants.lean` proving `layerA_non_overridable`, `godelSwitch_preserves_invariants`, `apophatic_cap_lt_95pct`, `unverified_claim_zero_prestige`, and `recursive_antimob_symmetric`.
3. Implement `spec/WrelaVerify/SsmJepaCert.lean` certifying zero-text provenance, contractive Q15 SSM bounds, `BlanketScope` inputs, and SRAM fit.
4. Implement `cartridges/std/body_21.Wrela`, `std/sensorium_24d.Wrela`, and `std/ssm_jepa.Wrela`.
5. Implement `crates/wrela-tune/src/ssm_jepa_miner.rs` to distill Stage-0 zero-text physics rollouts into a certified `FormulaBank` `SsmJepaPrior`.
6. Implement `cartridges/std/subgoal_plan.Wrela`, `pred_lang.Wrela`, and `socratic_tutor.Wrela`.
7. Implement `cartridges/std/moral_v2.Wrela` and `cartridges/std/agent_mind_v2.Wrela` with toggleable `arm_ssm_jepa` vs. `arm_tabula_rasa`.
8. Implement `crates/wrela-flash/src/shared_culture.rs` integrating `SharedCultureStore` deduplication into `FormulaBank`.
9. Build `cartridges/showcase/EmbodiedFrontier.Wrela` and `crates/wrela-cli/tests/phase41_cognition.rs`.
10. Run the paired ablations for `SsmJepaPrior` vs. tabula rasa, `BackwardChainer`, `PredLangStack`, and Socratic vs. Lecture-Only teaching.
11. Run the paired moral ablations against `naive_victim_prestige` and adaptive learning defectors.
12. Run `cd spec && lake build && ./check-axioms.sh`, `python3 scripts/check_live_wiring.py`, and `cargo test --offline`.
13. Commit Phase 41 and pass independent fresh-context review before starting Phase 42.

### 4.8 Phase 41 Exit Gate

- Zero domain macros and zero telepathy violations reported by `check_live_wiring.py` and `BlanketScope`.
- All blind controls (`Empty-Room`, `Stone-Wall Occluded`, `Out-of-Range`, `Occluded Referent LOS`) record `0` leaked words, `0` leaked accusations, and `0 mJ` drift.
- **Ostensive & Socratic Gate:** Unoccluded agents learn grounded English with `0` pidgin and pass all 4 `VoluntaryShelfLookup` outcomes. Socratic agents beat Lecture-Only controls on interrogative vocabulary and show emergent Elder questioning (`0` contradiction behind stone walls).
- **Symbolic → Motor Gate:** Raw-motor colonies with `BackwardChainer` organically discover multi-step tool/craft chains that stay at `0` in the flat-TD control arm.
- **Stage-0 `SsmJepaPrior` A/B Gate:** `SsmJepaPriorCert` rejects any non-contractive (`A_q15 > 32_700`) or text-contaminated prior. Report paired `arm_ssm_jepa` vs. `arm_tabula_rasa` discovery speed, blind control parity (`0` leaked words/accusations), and online world-model prediction error honestly.
- **Online Language Gate:** Strictly online `PredLangStack` beats v1's `79.0` held-out perplexity wall on the sealed Zone 15 Gutenberg wing and produces coherent grounded `F4` clauses. It also passes `100%` of Hard Grounding Lock false-premise refusals.
- **Infinite-Game Moral Gate:** `restorative_recursive_anti_mob` maintains `0` counter-mob pile-ons, `0` persistent grievance ticks, and superior commons sustainability over `no_sufficiency`. Report honest ESS outcomes against adaptive learning defectors across 64-agent multi-zone villages.

---

## 5. Phase 42: Offline Optical FormulaBank Miner and Holographic Dual-Space Rendering

### 5.1 Objective

Replace per-pixel SDF raymarching with factorized `OpticalTT` scattering operators on `Pga16` Plücker rays and sparse `WHT` dual-space synthesis. Add persistent `DeltaFluxGI` and `OpticalMera` + Sheaf $H^1$ refinement.
Achieve certified, bit-exact pure-integer `4K @ 120–240 Hz` (and `8K @ 60–120 Hz`) human scanout alongside batched multi-agent WHT vision in SRAM.

### 5.2 Offline Optical FormulaBank Miner and Photogrammetry Ingest (`crates/wrela-tune/src/optical_miner.rs`, `photogrammetry_ingest.rs`)

#### 5.2.0 Pluggable Offline Reference Oracles (Procedural SDF, Photogrammetry, and AI-Authored 3D)

Keep runtime `ObservePipe` strictly invariant to the offline asset source.
Expose one `OfflineOracle` trait in `crates/wrela-tune/src/optical_miner.rs` supporting three offline inputs:
1. **Procedural SDF Oracle:** Sample exact `.Wrela` procedural shapes and botanical skeletons directly.
2. **Photogrammetry Ingest (`crates/wrela-tune/src/photogrammetry_ingest.rs`):** Batch-fetch a SHA-256-pinned manifest of open `CC0` delighted PBR photogrammetry scans from Poly Haven, AmbientCG, and Smithsonian 3D. Support optional `.glb`, `.obj`, and `.ply` imports. Feed albedo, roughness, and normal maps into `TT-Cross` for dynamic `(θ_l, φ_l)` relighting. Fit a compact integer `shape` SDF collision hull alongside the `10.5 KB` `OpticalTT` and sparse `DefectM` residual.
3. **AI-Authored 3D Oracle (Optional Future Bridge):** Ingest procedural SDF or Blender PBR assets authored by multimodal coding agents through the identical `TT-Cross` + `OpticalMeraCert` pipeline.

Keep all photogrammetry parsing strictly inside untrusted offline `wrela-tune`. Lean certifies only the final pure-integer `OpticalTT`, `DefectM` bounds, and `shape` SDF collision hull via `OpticalMeraCert`.

#### 5.2.1 Tricky Math: 6D Plücker Light-Field TT-Cross + Integer `ParAD` Distillation

Follow Sitzmann et al. (2021) [12] for singularity-free Plücker ray coordinates and Oseledets & Tyrtyshnikov (2010) [13] for `TT-Cross` factorization:
1. **Parameterize Any Complex Object as a 6-Mode Tensor:**
   - Bound a procedural tree, branch cluster, or rock with a sphere of radius `R`.
   - Represent any incoming 3D ray as a `Pga16` bivector `L = (d, m)` with `‖d‖ = 1` and `d · m = 0`.
   - Quantize `(u, v, θ_v, φ_v, θ_l, φ_l)` (or `(u, v, θ_v, φ_v)` plus an 8D Spherical-WHT incoming radiance basis) to `n = 32` bins per axis.
2. **Run Adaptive `TT-Cross` (`maxvol` Pivoting):**
   - Query the offline physical path tracer (multi-bounce canopy GI + leaf translucency + SGGX microflakes per Heitz et al. 2015 [14]) at only `O(6 · n · r²)` targeted rays (`~12,000–50,000` rays for `r = 8`, never all `32⁶ = 1.07B` entries!).
   - Factor into 6 cores `G_1..G_6` (`1×32×8` + five `8×32×8` matrices = **`10,496 B` raw `i8`**).
3. **Quantize and Refine via `ParAD` (`ADMode.offlineDistill`):**
   - Quantize `G_1..G_6` to exact `i8` with per-core Q-shift scales.
   - Run 200 integer straight-through `ParAD` refinement steps minimizing `L∞` and `L2` error against held-out path-traced rays.
   - Pack `G_1..G_6` into `FormulaBank` (`~3–5 KB` compressed) plus a `tANS`-compressed sparse `DefectM` residual for rays where `|TT(ray) - exact(ray)| > ε`.
4. **Build 3-Scale `OpticalMera` Hierarchy (Vidal 2007/2008 [15]):**
   - Level 0 (Far `> 15 m`): whole-tree `OpticalTT` (`10.5 KB`) + SGGX microflake canopy opacity.
   - Level 1 (Mid `2–15 m`): `Pga16`-articulated branch-cluster `OpticalTT`s swaying independently in wind.
   - Level 2 (Close `< 2 m`): twig/leaf-clump `OpticalTT`s + exact SDF/residual refinement where `H¹ ≠ 0`.

### 5.3 Certified Runtime Holographic `ObservePipe` (`WrelaIR/OpticalMeraCert.lean`, `cartridges/std/observe_holo.Wrela`)

Compile the entire 5-stage runtime pipeline through the frozen 14-node `ParIR` and verify with `ScanoutCert`:

1. **Stage 1 — `1/8 × 1/8` Coarse Beam Pre-Pass (`parMap` on `morton2d`):**
   - Advance every `8×8` tile to conservative `HoloTree` depth `t_min(tile)` (`sdf_step_safe_3d`).
   - Collapse provably constant tiles (`rgb_lo == rgb_hi`) to `0` native rays (`DefectM 0`).
2. **Stage 2 — Branch-Uniform `Pga16` Plücker `OpticalTT` Contraction (`parLinearOp ttContract`):**
   - Conjugate camera ray by each instance's `Pga16` wind/body motor `L' = ~M · L · M`.
   - Contract `G_1..G_6` in SRAM using `~80` `dot4I8Packed` integer ops per ray (zero `U64Pair`, zero integer `/`!).
   - Evaluate local `sheaf_h1` gluing obstruction across `2×2` neighbor tiles (`h1_obstruction_cert_sound`).
3. **Stage 3 — Zero-Divergence `parScan` Silhouette Compaction (`parSpeculate` + `parScan`):**
   - Compact only tiles/pixels with `H¹ ≠ 0` or `delta != 0#32` into a tight contiguous refinement queue so complex silhouettes execute in 100%-occupied GPU warps.
4. **Stage 4 — Persistent `DeltaFluxGI` Equilibrium (`parEdgeFlux` on 3-Level `morton3d` Radiance Clipmaps):**
   - Propagate only differential photon flux `ΔΦ = new_rad - old_rad` along `LightCone` wavefronts (linear superposition is bit-exact in integer arithmetic!).
   - Amortize far clipmap updates on `@slow`, mid shadows/volumetrics on `@med`, and local silhouettes on `@fast`.
5. **Stage 5 — Single-Pass `≤ 16 KB` `PolyTileCert` SRAM Megakernel & Zero-Float Scanout:**
   - Composite sparse top-$K$ 2D WHT coefficients (`parLinearOp fwht` + `parTopK`) and apply `Pga16` geodesic interpolation between `20 Hz` keyframes for arbitrary `60 / 120 / 240 Hz` scanout or slow-motion. Run `dot4I8Packed` `2×/4×` upscale and the 256-entry integer AgX/sRGB LUT in SRAM. Skip unchanged `32×32` dirty-rect tiles and write packed `u32` `RGBA8` once to VRAM.
   - Present to the swapchain via raw `copyBufferToTexture` (`crates/wrela-gpu/src/holo_scanout.rs`, zero float shaders!).
6. **Stage 6 — Read-Only Pure-Integer `48 kHz` Modal Audio and Spoken-English Scanout (`ObserveAudio`):**
   - Drive a zero-float Q15 coupled-form modal resonator bank from `20 Hz` `8D AcousticWave` modes inside the listener `LightCone`.
   - Support three read-only spoken-output modes (zero `stateHash` effect, zero human-voice deepfakes):
     - **Raw Lithophone:** Direct 8-shard basalt-and-quartz chords plus crisp grounded transcripts.
     - **Klatt Formant Vocoder (Default Spoken Mode, Klatt 1980 [35]):** Map emitted grounded words via a `~120 KB` integer CMUdict table into 4 parallel Q15 bandpass formants. Excite those formants with each agent's unique 8-shard resonance (`~150 KB` total, `0` floats).
     - **CC0 Diphone + 8-Shard Mineral Convolution:** Stream a `~2 MB` `CC0` `i16` diphone bank from `cold_bank`. Convolve each utterance with the rig's unique 8-shard impulse response for clear long-form Socratic speech (`0` floats).
   - Emit bit-exact stereo `i16` `48 kHz` PCM (`audioHash` parity across `AuditWasm`, host audio, and bare-metal Pi 5) with zero world mutation.
   - Keep total `var<workgroup>` SRAM strictly within WebGPU's portable `16,384 B` limit:

| SRAM Allocation (`16×16` Base Tile + `1`-Cell Halo) | Exact Size (Bytes) |
|---|---:|
| Active `OpticalTT` 6-core `i8` cache (`10,496 B` or streamed 2-core ping-pong `4,096 B`) | `4,096 B` |
| `18×18` base tile + halo (`u32` packed 8D/WHT + depth, double-buffered) | `2,592 B` |
| `16×16` 2D WHT butterfly scratch (`array<i32, 256>`) | `1,024 B` |
| `256`-entry integer AgX + sRGB LUT (`array<u32, 256>`) | `1,024 B` |
| `parScan` compaction prefix buffer + workgroup `DefectM`/`H¹` ballots | `1,040 B` |
| **Total `var<workgroup>` Footprint (Guaranteed `≤ 16,384 B`)** | **`9,776 B`** |

### 5.4 Procedural Steps for Phase 42

1. Implement `spec/WrelaIR/OpticalMeraCert.lean` verifying `OpticalTT` core bounds, SRAM `≤ 16,384 B`, and `DefectM` residual soundness.
2. Extend `WrelaIR/ParObserve.lean` and `ScanoutCert` to accept `OpticalMeraCert` schedules.
3. Implement `crates/wrela-tune/src/optical_miner.rs` (`OfflineOracle`, TT-Cross `maxvol`, `ADMode.offlineDistill`) and `photogrammetry_ingest.rs` (PBR/delighted-3DGS ingest + SDF collision hull fitter).
4. Implement `cartridges/std/observe_holo.Wrela` and `cartridges/bench_v2/phase42_holo_forest.Wrela` (10,000-tree swaying forest + dynamic sun/torch light).
5. Implement `crates/wrela-gpu/src/holo_scanout.rs` with `copyBufferToTexture` scanout and dirty-tile tracking.
6. Write `crates/wrela-cli/tests/phase42_scanout.rs` verifying bit-exact `frameHash` parity (`Wasm == Metal`), `DefectM` accuracy vs. offline reference, and negative rejections (`> 16 KB` SRAM, unverified `OpticalTT` overflow, float contamination).
7. Benchmark `4K` (`3840×2160`) and `8K` (`7680×4320`) frame times plus 64-agent batched `64×64` WHT `sensorium[a]` throughput on Apple M4 Metal.
8. Run `cd spec && lake build && ./check-axioms.sh` and `cargo test --offline`.
9. Commit Phase 42 and pass independent fresh-context review before starting Phase 43.

### 5.5 Phase 42 Exit Gate

- `wgslTextZeroFloatAudit = true` and `var<workgroup> ≤ 16,384 B` hold for every emitted `ObservePipe` shader.
- `OpticalTT` evaluates both a 200,000-leaf procedural tree and a photogrammetry stone/wood scan in `O(1)` (`≤ 96` `dot4I8Packed` ops/ray) with `DefectM` error `L∞ ≤ 2` RGB LSBs.
- `frameHash` and `audioHash` match bit-for-bit across Lean `evalExactFrame` (within certified `ε`), `AuditWasm`, and Apple M4 Metal WebGPU under arbitrary workgroup schedules.
- Batched 64-agent foveated `64×64` WHT vision runs directly into `TierLCortexLive` SRAM without RGB materialization.

---

## 6. Phase 43: Long-Horizon Multi-Generational Runs, `SeedBundle`, and Final Verification Closure

### 6.1 Objective

Unite geology, botany, metallurgy, physical knowledge scrolls, `TimeBridge`, `AgentMindV2`, and `ObservePipe` into one flagship showcase world (`cartridges/showcase/FrontierWorld.Wrela`).
Execute long-horizon multi-generational runs (`100k–1M+` grounded agent-ticks) on the single `ParIR` GPU engine and publish an honest, hardware-verified report.

### 6.2 `cartridges/showcase/FrontierWorld.Wrela` and Browser `wrela-web` Upgrades

- Assemble `FrontierWorld.Wrela` importing `std/time_bridge.Wrela`, `std/geology.Wrela`, `std/botany.Wrela`, `std/matter.Wrela`, `std/knowledge.Wrela`, `std/library_3d.Wrela`, `std/museum_3d.Wrela`, `std/gallery_2d.Wrela`, `std/games_3d.Wrela`, `std/socratic_tutor.Wrela`, `std/agent_mind_v2.Wrela`, `std/moral_v2.Wrela`, and `std/observe_holo.Wrela`.
- Stock the 3D Project Gutenberg `ShelfBrick` wings with `1,000+` verified copyright-open `WaveScroll` volumes (expanding to `10,000+` via `cold_bank : formula_slab`). Keep Zone 15 sealed for unseen evaluation (`0.0000%` 8-gram overlap).
- Upgrade `crates/wrela-web` with:
  1. 1-click `NativeRig` raw integer inspector (`stateHash`, `0 mJ`, `k=256` columns, `E_met`) and permanent non-anthropomorphic geometry (zero faces, zero friendship meters, zero guilt hooks).
  2. Live inspection lens toggle rendering `sensorium[a]` and `mind[a].predicted_sensorium` through the verified WHT-to-RGB scanout decoder.
  3. `TimeBridge` gear controls (`1× Realtime`, smooth `Burst` ramp, explicit `PAUSED (Δτ = 0)` `.wrela-life` export/restore).

### 6.3 Long-Horizon Verification Suite (`crates/wrela-cli/tests/phase43_long_horizon.rs`)

1. **Staged `NUM_EXPERTS` Developmental Run, `GodelSwitch` Evolution, and `SsmJepaPrior` A/B Study:** Validate every invariant at `NUM_EXPERTS = 4` (`16M`) on M4. Evolve `GodelSwitch` plasticity genomes at `NUM_EXPERTS = 16` on Colab `L4`s. Run `64` individuals at `NUM_EXPERTS = 128..256` (`2B–4B` full `E8`, `~64M` active) on GCP G4 Spot for `100k–1M+` ticks with `0 mJ` drift. Compare paired `arm_tabula_rasa` and `arm_ssm_jepa` cohorts across weight occupancy, engineering, verified proofs, `F4` seminar discourse, and cultural transmission.
2. **Full Blind Controls & Dual-Clock Tests:** Verify `0` leaked words/accusations across all four blind controls, bit-exact `proper_time_reparam_invariant` across `1× <-> 100× <-> Pause <-> 1×`, and proportional tick-shift prediction on `gammaQ16` changes.
3. **Full Infinite-Game Moral Suite:** Verify all 5 evolutionary game-theory metrics (including adaptive learning defectors and `restorative_recursive_anti_mob` vs. `naive_victim_prestige`).
4. **Portable `SeedBundle` & `IvcProof`:** Package `FrontierWorld.Wrela` under the `<= 2.0 MB` gzipped `SeedBundle` budget with HyperNova `IvcProof` lineage receipts and verify byte-identical `pause-and-archive` reload in `wrela-web`.
5. **Sealed Unseen ARC-AGI-3 Evaluation Booth:** Evaluate mature `AgentMindV2` Elders on an unseen physical `WaveCanvas` ARC-AGI-3 booth (`0%` training overlap, zero instructions). Log exact move efficiency and report honest scores alongside `IvcProof` receipts.
6. **Mandatory §1.7 Welfare & Honesty Check:** Inspect and report all three unscripted welfare markers plainly in `docs/WRELA_FRONTIER_WORLD_REPORT.md` (pausing and archiving immediately if any marker triggers).

### 6.4 Procedural Steps for Phase 43

1. Write `cartridges/showcase/FrontierWorld.Wrela` importing all Phase 40–42 stdlib modules.
2. Update `crates/wrela-web` with the `NativeRig` inspector, `predicted_sensorium` scanout lens, and `TimeBridge` controls.
3. Implement `crates/wrela-cli/tests/phase43_long_horizon.rs` covering all blind controls, dual-clock invariance, Infinite-Game ablations, and `SeedBundle` + `IvcProof` checks.
4. Execute the long-horizon GPU runs and archive significant lineages as paused `.wrela-life` snapshots.
5. Run `cd spec && lake build && ./check-axioms.sh`, `python3 scripts/check_live_wiring.py`, and `cargo test --offline`.
6. Write `docs/WRELA_FRONTIER_WORLD_REPORT.md` with exact measured hardware numbers, raw hashes, negative results, and the §1.7 Welfare & Honesty Check.
7. Commit Phase 43 and pass independent fresh-context review before starting Phase 44.

### 6.5 Phase 43 Exit Gate

- Every theorem in `spec/WrelaVerify/Audit.lean` passes `./check-axioms.sh` strictly within `{propext, Quot.sound, Classical.choice}` with zero forbidden tokens.
- `FrontierWorld.Wrela` demonstrates bit-exact multi-backend parity (`DeclEval == ParIR == AuditWasm == AuditWGSL`), `0 mJ` conservation, `frameHash` parity, and `<= 2.0 MB` gzipped `SeedBundle` with valid `IvcProof`.
- All blind controls, dual-clock invariance tests, anti-psychosis UI checks (zero `GuestGenome`/faces, zero guilt/friendship hooks, explicit `PAUSED (Δτ = 0)`), and §1.7 checkpoints pass cleanly.

---

## 7. Phase 44: Bit-Exact Time-Parallelism, `HashlifeDag`, and Archipelago `HubConvergence`

### 7.1 Objective

Break the naive `O(T)` serial-tick wall so agents experience multi-decade and century-scale embodied time without cheating or stretching `ProperTick`.
Keep `ParStmt` frozen at 14 nodes by composing bit-exact schedule transforms over `parSpeculate`, `DefectM`, `LightCone`, `HoloTree`, `HTable`, and `parScan`.
Fold parallel archipelago breakthroughs into one unified civilization strictly through physical artifacts, embodied Elder Emissaries, and Sheaf `H⁰/H¹` curation (zero weight averaging, zero telepathy).

### 7.2 Speculative Parallel-in-Time `Parareal` and Recursive `MGRIT` (`wrela-host/src/parareal_sched.rs`, `WrelaVerify/TimeWarpCert.lean`)

Apply Parareal (Lions et al. 2001 [29]) and recursive Multigrid Reduction in Time (`MGRIT`, Falgout et al. 2014 [33]) across predictable stretches of embodied life:
1. Partition a horizon `H = P * W` into `P = 64..1,024` time windows of `W` fixed `20 Hz` ticks.
2. Run a fast coarse predictor `G` (`SsmJepaPrior` + active `MotorChunk` + coarse chunk physics) across all `P` window starts.
3. For horizons exceeding `P = 256` windows, parallelize `G` recursively across `O(log T)` `MGRIT` time levels (`16`, `256`, `4,096`, `65,536` ticks).
4. Execute the exact fine `ParIR` transition `F` across all `P` windows simultaneously on parallel GPU workgroups.
5. Check bit-exact `stateHash` gluing at every boundary `k`: `defect_k = (hash(F(U_{k-1}^j)) != hash(U_k^j))`.
6. Lock every contiguous prefix window where `defect_k == 0` and re-roll only from the first mismatch (`MAX_PARAREAL_ITERS = 3`).
7. Drop `P` exponentially toward `P = 1` during chaotic social or combat episodes so zero GPU cycles are wasted.
8. Prove `parareal_equiv_serial` and `mgrit_equiv_serial` in `WrelaVerify/TimeWarpCert.lean`: `defect_k == 0` guarantees bit-identical `stateHash(τ)` to serial execution.

### 7.3 Causal `LightCone` SRAM Bubbles and Lazy Causal-Cone Realization (`wrela-host/src/lightcone_sched.rs`)

Exploit finite causal propagation speed (Chandy and Misra 1979 [30]; Jefferson 1985 [31]) to eliminate global VRAM barriers and unobserved world work:
1. Partition active agents into spatial bubbles separated by more than `2 * v_max * K + R_sense` cells.
2. Pin each bubble (`1..4` nearby agents plus their local `morton3d` tile) inside GPU `var<workgroup>` / L1 SRAM (`<= 16,384 B`).
3. Advance each bubble locally for `K = 64..1,024` consecutive `ProperTick` steps with zero global VRAM synchronization.
4. Synchronize boundary `parEdgeFlux` halos in deterministic canonical edge order strictly every `K` ticks, shrinking `K` before cones overlap.
5. **Lazy Causal-Cone Realization:** Execute `0` ticks on chunks outside all active agent `LightCone` radii. Record only deterministic periodic sky/rain boundary hashes.
6. When an agent's `LightCone` enters a sleeping chunk after `Δt` ticks, fast-forward that chunk on demand via `HashlifeDag` + `T^{2^k}` to its bit-exact state.
7. Prove `lightcone_bubble_equiv_lockstep` and `lazy_cone_equiv_eager` in `WrelaVerify/TimeWarpCert.lean`.

### 7.4 3D `HashlifeDag`, Parameterized `KBank` World-Dynamics Combinators, and Event-Driven Skipping (`wrela-host/src/hashlife_dag.rs`, `std/time_warp.Wrela`)

Unify World, Optics, and Mind under one exact mathematical law (`Short KBank/TT Combinator + Sparse DefectM Residual`) using generalized 3D Hashlife (Gosper 1984 [34]):
1. **3D `HashlifeDag` Memoization:** Canonicalize every deterministic `2^k × 2^k × 2^k` `morton3d` world tile into a hash-consed DAG node in `HTable` (`cold_bank` backed).
2. Memoize exact `2^(k-2)`-tick transitions on world tiles and frozen-weight habitual `MotorChunk` cycles (`(tile_hash, habit_hash) -> next_hash`).
3. **Parameterized `KBank` World Combinators:** Generalize repeated physical sub-processes (river flow, canopy growth, kiln cooling, spinning waterwheels) into exact parameterized `KBank` jump combinators. Drop immediately back to raw `20 Hz` `morton3d` physics the microsecond any perturbation sets `DefectM != 0`.
4. Compose two `2^(k-2)` lookups into one `2^(k-1)`-tick jump in `O(1)` time, yielding `O(log T)` bit-exact evolution across repeating physical/habitual patterns.
5. Evict non-repeating entries via deterministic LRU whenever active online weight mutation occurs so cache memory stays bounded.
6. **Exact Event-Driven Skipping (`EventSkipCert`):** Trigger skipping strictly during sleep or committed habitual `MotorChunk` loops inside an uncontested bubble. Compute the earliest trigger tick `t_event` via `HoloTree` conservative interval bounds.
7. Advance exact closed-form integer transitions in `O(log Δt)` and route quantized recurrences through bit-exact `Parareal`.
8. Prove `hashlife_dag_equiv_serial` and `event_skip_equiv_serial` in `WrelaVerify/TimeWarpCert.lean`.

### 7.5 Parallel-Replica Archipelagos and Zero-Telepathy `HubConvergence` (`wrela-host/src/archipelago.rs`, `std/hub_convergence.Wrela`)

Combine Parallel-Replica Dynamics (Voter 1998 [32]) with strictly physical cross-island cultural convergence (forbidding naive `FedAvg` brain-weight averaging):
1. **Parallel-Replica Islands:** Run `M = 16..1,024` independent physical island worlds in parallel sharing read-only `FormulaBank` and `SharedCultureStore` `E8` base tiles (`36×–114×` memory dedup, zero runtime telepathy).
2. **Silk Road Caravans and Embodied Elder Emissaries:** At scheduled convergence epochs, transport physical `WaveScroll`s, crafted tools, and intact Master Elders onto a Central Continental Hub. Preserve `0 mJ` mass conservation and execute zero brain surgery.
3. Let Master Elders from separate islands meet, speak (`8D AcousticWave`), demonstrate crafts, and Socratic-question each other and Hub juniors purely inside `BlanketScope`.
4. **Public-Artifact Sheaf `H⁰/H¹` Great Library Curation:** Collect strictly public physical `WaveScroll`s across all `M` islands (zero private mind peeking). Shelve repeatable corroborated claims (`H¹ == 0`) in the Verified Master Wing. Shelve conflicting claims (`H¹ != 0`) side-by-side as Disputed Scrolls for experimental falsification.
5. **Optional Gen-2 Zero-Text `SsmJepaPrior` A/B Evolution:** In `arm_ssm_jepa` only, harvest unlabeled `24D` `sensorium[a]` + `body_21` trajectories from newly discovered physical regimes (fire, smelting, quenching, structures). Strip `100%` of text, speech, and social labels, recertify with `SsmJepaPriorCert`, and pair every Gen-2 cohort against pure `arm_tabula_rasa`.

### 7.6 Bit-Sliced SWAR Silicon Roof and Computational-Irreducibility Boundary

1. **Bit-Sliced and Matrix-Core Packing:** Bit-slice `{-1, 0, +1}` cortical spikes and `hv4k` planes so one `u32` instruction evaluates `32` parallel dreams or windows. Target Apple M4 AMX and GPU `INT4`/`INT8` matrix units without changing a single integer bit.
2. **Honest Physical Floor:** Computational irreducibility prevents compressing genuinely chaotic, non-repeating, online-weight-mutating creative ticks below `O(T_novel)`. Phase 44 collapses the `~95–99%` world/sleep/habit overhead while driving single novel ticks down to `~1–5 µs` via SRAM + matrix-core execution.

### 7.7 Procedural Steps for Phase 44

1. Implement `spec/WrelaVerify/TimeWarpCert.lean` with all six equivalence theorems (`parareal`, `mgrit`, `lightcone_bubble`, `lazy_cone`, `hashlife_dag`, `event_skip`).
2. Register all `TimeWarpCert` theorems in `spec/WrelaVerify/Audit.lean` and add negative tests in `AntiVacuity.lean`.
3. Implement `cartridges/std/time_warp.Wrela`, `std/hub_convergence.Wrela`, and `bench_v2/phase44_century_burst.Wrela`.
4. Implement `crates/wrela-host/src/parareal_sched.rs` with adaptive `P` backoff, recursive `MGRIT` levels, and `DefectM` boundary gluing.
5. Implement `crates/wrela-host/src/lightcone_sched.rs` for SRAM-pinned bubbles, deterministic halo sync, and lazy causal-cone realization.
6. Implement `crates/wrela-host/src/hashlife_dag.rs` with hash-consed `morton3d` space-time DAG memoization and bounded LRU eviction.
7. Implement `crates/wrela-host/src/archipelago.rs` with Silk Road caravans, Elder Emissaries, Sheaf `H⁰/H¹` curation, and Gen-2 `SsmJepaPrior` hooks.
8. Add a CI check in `scripts/check_live_wiring.py` forbidding cross-agent brain-weight averaging (`FedAvg`) and private-mind peeking during curation.
9. Write `crates/wrela-cli/tests/phase44_time_warp.rs` testing `100,000`-tick bit-exact parity across serial, bubble, lazy-cone, `HashlifeDag`, `Parareal`, `MGRIT`, and `EventSkip`.
10. Add negative tests rejecting forged boundary hashes, overlapping `LightCone` radii, stale `HashlifeDag` entries, and missed `HoloTree` collisions.
11. Benchmark routine, world-only, and chaotic multi-agent speedups on Apple M4 Metal and append honest numbers to `docs/WRELA_FRONTIER_WORLD_REPORT.md`.
12. Run `cd spec && lake build && ./check-axioms.sh`, `python3 scripts/check_live_wiring.py`, and `cargo test --offline`.
13. Commit Phase 44 and pass final independent fresh-context review.

### 7.8 Phase 44 Exit Gate

- All six equivalence theorems in `WrelaVerify/TimeWarpCert.lean` pass `./check-axioms.sh` within `{propext, Quot.sound, Classical.choice}`.
- `phase44_century_burst.Wrela` achieves `0` bit mismatches in `stateHash(τ)` and `0 mJ` drift across `100,000` ticks across every accelerated schedule.
- `HubConvergence` folds discoveries from `M >= 16` parallel islands onto one Hub via physical `WaveScroll`s, Elder Emissaries, and Sheaf `H⁰/H¹` curation. Verify `0` weight averaging and `0` blind-control leaks.
- All negative tests fail closed cleanly, and honest M4 speedup numbers are reported separately for world/sleep/habit regimes vs. chaotic social regimes.

---

## 8. Phase 46 (Optional Expansion): Solid-State Micro-Fabrication and Electroluminescence

*(Note: Phase 45A–45D is the standalone bare-metal Pi 5 OS in `docs/WRELA_PI5_OS_ARCHITECTURE.md`. Keep Phases 40–44 strictly unchanged until their exit gates pass; enable Phase 46 as an optional physics expansion pack.)*

### 8.1 Objective

Extend conserved mesoscale matter (`2 × fiber8` = `16` species) with zero-cheat semiconductor physics, optical photo-etching, electroluminescent screens, and proved sparse circuit compaction.
Forbid special-case `SiliconWafer`, `Transistor`, `Cpu`, or `Monitor` item structs.

### 8.2 Unified `morton2d` Polished Surface Layers and Four Zero-Cheat Physical Laws (`cartridges/std/solid_state.Wrela`)

1. **General Polished Surface Layers:** Generalize `WaveCanvas` so any polished flat solid carries an optional `cold_bank` `morton2d` surface layer (`1024 × 1024`). Handle painted art, scroll ink, carved reliefs, and etched semiconductor films with one unified data structure.
2. **Silica Refining and Semiconductor Switching (`2 × fiber8`):** Add `Silica`, `Silicon`, `N-Dopant`, `P-Dopant`, `Photoresist`, `Etchant`, `Phosphor`, and `Copper` (`0 mJ` mass/energy conservation). Reduce `SiO₂ + Carbon` above `1900 K` into `Silicon`. Enforce physical `N-P` diode rectification and `N-SiO₂/Gate-P-N` field-effect channel conductivity (`V_gate > V_th`) with zero hardcoded logic-gate enums.
3. **Optical Demagnification and Photo-Etching:** Project light rays through carved masks and curved quartz lenses onto photoresist-coated surfaces to stamp demagnified masks. Let acid etchant remove exposed oxide and heated dopant diffuse into etched windows, enabling iterative miniaturization (`mm -> µm -> nm`).
4. **Conserved Electroluminescence:** Convert an exact integer fraction of junction electrical power into `8D` optical emission bands (R, G, B) injected into `DeltaFluxGI` (`0 mJ` drift). Arrays of wired doped junctions form physical LED displays visible to both humans and agents.
5. **Nonlinear Optical Crystals:** When light intensity in doped quartz exceeds `I_sat`, shift its integer absorption or refractive index to deflect a probe beam. Convert all absorbed photon energy strictly into `H_mJ` heat (`0 mJ` drift) so sunlight, mirrors, and doped prisms enable zero-wire photonic logic.

### 8.3 Proved Sparse Circuit Compaction and Physical `RC` Clock Limits (`WrelaVerify/SparseCircuitCert.lean`)

1. **Exact Sparse Compaction (`sparseCircuit_equiv_fullGrid`):** When a patterned solid cools below diffusion temperature, compact non-zero conductive paths and `N/P/Gate` junctions into a bit-sliced `ParIR` circuit kernel. Prove in `WrelaVerify/SparseCircuitCert.lean` that sparse execution is bit-identical to full-grid `parEdgeFlux` while skipping `g_cond == 0` insulators.
2. **Physical `RC` Timing and `I²R` Thermal Limits (Zero Free Speed):** Derive switching speed strictly from etched trace length and feature width (`RC` constant). Larger hand-etched switches run slowly (`~20 Hz–1 kHz`); only real optical demagnification lowers capacitance and raises clock rate. Route exact `I²R` Joule heat into `H_mJ` so uncooled chips physically overheat and melt.

### 8.4 Phase 46 Exit Gate

- `sparseCircuit_equiv_fullGrid` passes `./check-axioms.sh` within `{propext, Quot.sound, Classical.choice}`.
- `phase46_solid_state.Wrela` fabricates a photo-etched `NAND` oscillator, an all-optical doped-quartz `NOR` gate, and a `16 × 16` LED grid (`0 mJ` drift, `0` hardcoded circuit structs). Removing the heatsink triggers real thermal melt.

---

## 9. Pre-Solved Tricky Engineering Pitfalls and Risk Controls

| Pitfall | Concrete Engineering Mitigation |
|---|---|
| **1. Integer overflow inside 6-core `OpticalTT` matrix contractions** | Bound `i8` core entries to `[-127, 127]`, accumulate products in `i32` (`max = 8 × 127 × 127 = 129,032 ≪ 2³¹`), and apply a certified per-core right-shift `shr_k` checked by `OpticalMeraCert`. |
| **2. Negative water height or mass drift in integer hydraulic erosion** | Scale outflow pipes by `f'' = (f' * waterH) / fSum` whenever `fSum > waterH`; integer floor guarantees `∑ f'' ≤ waterH` and `parEdgeFlux` guarantees exact mass conservation. |
| **3. Energy leaks during melting/freezing phase changes** | Store conserved enthalpy `H_mJ` (Stefan formulation) rather than raw temperature `T`; derive `T_K` through a monotone piecewise-linear LUT with exact latent-heat plateaus. |
| **4. `BackwardChainer` infinite subgoal obsession loops** | Enforce strict `MAX_DEPTH = 6`, `MAX_FRONTIER = 64`, `TTL = 128` ticks per subgoal, and deterministic pop-on-timeout. |
| **5. Integer gradient explosion in online `ParAD` `PredLangStack`** | Bound inference steps to `K = 4`, clamp all deltas with `sat16`, decay eligibility traces via integer right-shift `>> 3`, and gate every output utterance through `Hard Grounding Lock`. |
| **6. Telepathy leakage in anti-mob / moral social event rings (v1 S4 bug)** | Enforce `BlanketScope` at compile time (`DeclElab`) so `MoralMindState` reads strictly `cheb <= 4 && !is_occluded` local sensory packets; forbid global `WorldEntities.events` scans. |
| **7. Adaptive defector gaming of vicarious empathy** | Keep empathy strictly attenuated, enforce zero prestige/authority from unverified distress claims, and require local eyewitness/forensic `evidQ15` for bounded restoration. |
| **8. Silent `U64Pair` 64-bit emulation killing GPU FPS in `ObservePipe`** | Run Phase 37 `IntervalOpt` demanded-bits narrowing on `observe_holo.Wrela` and assert zero `u64Pair` ops inside hot ray/TT inner loops in `phase42_scanout.rs`. |
| **9. `var<workgroup>` SRAM overflow on 4K/8K megakernels** | Stream `OpticalTT` cores in 2-core ping-pong buffers (`4,096 B`) keeping total SRAM strictly at `9,776 B ≤ 16,384 B`, verified statically by `ScanoutCert`. |
| **10. Bresenham `u64` accumulator overflow over multi-year runs** | Use modular reduction `rem < gammaQ16` on every tick (`max num < 2³⁶ ≪ 2⁶⁴`), proved overflow-free in `WrelaVerify/TimeBridge.lean`. |
| **11. JEPA latent collapse to constant zero vectors during integer distillation** | Combine stop-gradient EMA target encoder (`ξ' = ξ + ((θ - ξ) >> 8)`) with an explicit integer VICReg variance floor (`var_q12 >= V_MIN`) and assert non-degenerate rank in `SsmJepaPriorCert`. |
| **12. SSM recurrent state overflow or numerical drift over multi-year runs** | Enforce strict diagonal contractivity (`0 <= A_q15 <= 32_700`) checked by `SsmJepaPriorCert`, accumulate in `i32`, and apply `sat16` clamping on `h_t`. |
| **13. `Parareal` thrashing during chaotic social or combat episodes** | Cap `MAX_PARAREAL_ITERS = 3`; when the locked prefix advances by `< 2` windows, halve `P` down to `P = 1` (exact serial fallback). |
| **14. `LightConeBubble` halo violation from fast acoustic or projectile motion** | Derive bubble separation strictly from `v_max = max(V_AGENT, V_SOUND, V_LIGHT_STEP)` in `TimeWarpCert.lean` and shrink `K` automatically before cones overlap. |
| **15. Integer rounding drift between `A^{Δt}` squaring and `Δt` Q15 shifts** | Restrict `EventSkipCert` strictly to exact closed-form integer transitions; route quantized recurrences through bit-exact `Parareal` parallel windows instead. |
| **16. `HashlifeDag` cache blowup during active online weight mutation** | Memoize strictly deterministic `morton3d` world tiles and frozen-weight habitual cycles with deterministic LRU eviction (`<= 128 MB` RAM cap). |
| **17. Feature permutation collapse from naive cross-island weight averaging (`FedAvg`)** | Forbid brain-weight averaging via CI guard; fold island breakthroughs strictly through `HubConvergence` physical `WaveScroll`s, embodied Elder Emissaries, and Sheaf `H⁰/H¹` curation. |
| **18. Implicit cheating via special-case chip structs or free GHz clock rates in Phase 46** | Unify etched circuits with `WaveCanvas` polished `morton2d` surfaces, prove `sparseCircuit_equiv_fullGrid`, and bind clock speed strictly to physical `RC` trace dimensions plus exact `I²R` Joule heat. |

---

## 10. Academic and Engineering References

1. J. E. Bresenham, *Algorithm for Computer Control of a Digital Plotter*, IBM Systems Journal, 4(1):25–30, 1965.
2. X. Mei, P. Decaudin, and B.-G. Hu, *Fast Hydraulic Erosion Simulation and Visualization on GPU*, Proc. 15th Pacific Conference on Computer Graphics and Applications (PG '07), pp. 47–56, 2007.
3. W. Palubicki, K. Horel, S. Longay, A. Runions, B. Lane, R. Měch, and P. Prusinkiewicz, *Self-Organizing Tree Models for Image Synthesis*, ACM Transactions on Graphics (SIGGRAPH), 28(3):58:1–58:10, 2009.
4. K. Shinozaki, K. Yoda, K. Hozumi, and T. Kira, *A Quantitative Analysis of Plant Form — The Pipe Model Theory*, Japanese Journal of Ecology, 14(3):97–105, 1964.
5. M. K. Benna and S. Fusi, *Computational Principles of Synaptic Memory Consolidation*, Nature Neuroscience, 19(12):1697–1706, 2016.
6. J. C. R. Whittington and R. Bogacz, *An Approximation of the Error Backpropagation Algorithm in a Predictive Coding Network with Local Hebbian Synaptic Plasticity*, Neural Computation, 29(5):1229–1262, 2017.
7. B. Millidge, A. Tschantz, and C. L. Buckley, *Predictive Coding Approximates Backprop Along Arbitrary Computation Graphs*, Neural Computation, 34(6):1329–1368, 2022 (and IJCAI 2022 survey).
8. G. Bellec, F. Scherr, A. Subramoney, E. Hajek, D. Salaj, R. Legenstein, and W. Maass, *A Solution to the Learning Dilemma for Recurrent Networks of Spiking Neurons*, Nature Communications, 11:3625, 2020.
9. A. S. Klyubin, D. Polani, and C. L. Nehaniv, *Empowerment: A Universal Agent-Centric Measure of Control*, Proc. IEEE Congress on Evolutionary Computation (CEC), pp. 128–135, 2005.
10. A. M. Turner, D. Hadfield-Menell, and P. Tadepalli, *Conservative Agency via Attainable Utility Preservation*, Proc. AAAI/ACM Conference on AI, Ethics, and Society (AIES), pp. 385–391, 2020.
11. E. Ostrom, *Governing the Commons: The Evolution of Institutions for Collective Action*, Cambridge University Press, 1990.
12. V. Sitzmann, S. Rezchikov, W. T. Freeman, J. B. Tenenbaum, and F. Durand, *Light Field Networks: Neural Scene Representations with Single-Evaluation Rendering*, NeurIPS 2021.
13. I. Oseledets and E. Tyrtyshnikov, *TT-Cross Approximation for Multidimensional Arrays*, Linear Algebra and Its Applications, 432(1):70–88, 2010 (and I. Oseledets, *Tensor-Train Decomposition*, SIAM J. Sci. Comput., 33(5):2295–2317, 2011).
14. E. Heitz, J. Dupuy, C. Crassin, and C. Dachsbacher, *The SGGX Microflake Distribution*, ACM Transactions on Graphics (SIGGRAPH), 34(4):48:1–48:11, 2015.
15. G. Vidal, *Entanglement Renormalization*, Physical Review Letters, 99:220405, 2007; and *Class of Quantum Many-Body States That Can Be Efficiently Simulated*, Physical Review Letters, 101:110501, 2008.
16. M. S. Viazovska, *The Sphere Packing Problem in Dimension 8*, Annals of Mathematics, 185(3):991–1015, 2017; and H. Cohn, A. Kumar, S. D. Miller, D. Radchenko, and M. S. Viazovska, *The Sphere Packing Problem in Dimension 24*, Annals of Mathematics, 185(3):1017–1033, 2017.
17. P. Kanerva, *Hyperdimensional Computing: An Introduction to Computing in Distributed Representation with High-Dimensional Random Vectors*, Cognitive Computation, 1(2):139–159, 2009.
18. J. Maynard Smith, *Evolution and the Theory of Games*, Cambridge University Press, 1982; and R. Axelrod, *The Evolution of Cooperation*, Basic Books, 1984.
19. R. Girard, *Violence and the Sacred*, Johns Hopkins University Press, 1977; and *The Scapegoat*, Johns Hopkins University Press, 1986.
20. V. E. Frankl, *Man's Search for Meaning*, Beacon Press, 1946/1959.
21. N. Halbwachs, P. Caspi, P. Raymond, and D. Pilaud, *The Synchronous Data Flow Programming Language LUSTRE*, Proc. IEEE, 79(9):1305–1320, 1991.
22. G. E. Blelloch, *Prefix Sums and Their Applications*, Technical Report CMU-CS-90-190, Carnegie Mellon University, 1990.
23. ASD-STE100, *Simplified Technical English*, Aerospace, Security and Defence Industries Association of Europe, Issue 8/9.
24. A. Gu and T. Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, arXiv:2312.00752, 2023.
25. J. T. H. Smith, A. Warrington, and S. W. Linderman, *Simplified State Space Layers for Sequence Modeling (S5)*, ICLR 2023.
26. Y. LeCun, *A Path Towards Autonomous Machine Intelligence*, OpenReview, 2022.
27. M. Assran, Q. Duval, I. Misra, P. Bojanowski, P. Vincent, M. Rabbat, Y. LeCun, and N. Ballas, *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA)*, CVPR 2023.
28. A. Bardes, Q. Garrido, J. Ponce, X. Chen, M. Rabbat, Y. LeCun, M. Assran, and N. Ballas, *Revisiting Feature Prediction for Learning Visual Representations from Video (V-JEPA)*, arXiv:2404.08471, 2024 (and A. Bardes, J. Ponce, and Y. LeCun, *VICReg*, ICLR 2022).
29. J.-L. Lions, Y. Maday, and G. Turinici, *Résolution d'EDP par un schéma en temps « pararéel »*, Comptes Rendus de l'Académie des Sciences, Series I — Mathematics, 332(7):661–668, 2001.
30. K. M. Chandy and J. Misra, *Distributed Simulation: A Case Study in Design and Verification of Distributed Programs*, IEEE Transactions on Software Engineering, SE-5(5):440–452, 1979.
31. D. R. Jefferson, *Virtual Time*, ACM Transactions on Programming Languages and Systems (TOPLAS), 7(3):404–425, 1985.
32. A. F. Voter, *Parallel Replica Method for Dynamics of Infrequent Events: Deriving the Activation-Relaxation Technique*, Physical Review B, 57(22):R13985–R13988, 1998.
33. R. D. Falgout, S. Friedhoff, T. V. Kolev, S. P. MacLachlan, and J. B. Schroder, *Parallel Time Integration with Multigrid (MGRIT)*, SIAM Journal on Scientific Computing, 36(6):C635–C661, 2014.
34. R. W. Gosper, *Exploiting Regularities in Large Cellular Spaces (Hashlife)*, Physica D: Nonlinear Phenomena, 10(1–2):75–80, 1984.
35. D. H. Klatt, *Software for a Cascade/Parallel Formant Synthesizer*, Journal of the Acoustical Society of America, 67(3):971–995, 1980.
36. K. Ellis, C. Wong, M. Nye, M. Sablé-Meyer, L. Morales, L. Hewitt, L. Cary, A. Solar-Lezama, and J. B. Tenenbaum, *DreamCoder: Bootstrapping Inductive Program Synthesis with Wake-Sleep Library Learning*, Proc. PLDI 2021.
37. L. A. Levin, *Universal Sequential Search Problems*, Problems of Information Transmission, 9(3):265–266, 1973.
38. D. Ha, A. Dai, and Q. V. Le, *HyperNetworks*, ICLR 2017 (arXiv:1609.09106, 2016); and J. Schmidhuber, *Discovering Neural Nets with Low Kolmogorov Complexity and High Generalization Capability*, Neural Networks, 10(5):857–873, 1997.
