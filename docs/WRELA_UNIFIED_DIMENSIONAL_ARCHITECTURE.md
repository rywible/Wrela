# Wrela Go-Forward Unified Architecture (Phases 33 to 44+)

> **Role of This Document:** Authoritative go-forward architecture built **entirely on top of this repository (`wrela-next-next`)**, synthesizing:
> 1. The formally verified Lean 4 compiler & `ParIR` rewrite (`docs/WRELA_DEEP_ARCHITECTURE_PLAN.md`, Phases 33–39),
> 2. Empirical lessons, proven cognitive/moral mechanisms, and open scientific bottlenecks from the retired Wrela v1 Act I–III / Phases S–U experiments,
> 3. The unified **3D Space × 8D/24D Fabric × 4,096D VSA × Factored `TT`/`MERA`** dimensional architecture,
> 4. **Simulated Geology, Botany, & Emergent Mesoscale Metallurgy** (`0 mJ` conserved physics, zero hardcoded recipes),
> 5. **Holographic Dual-Space Rendering** (`ObservePipe` + `ScanoutCert` + Optical FormulaBank), and
> 6. **Proper-Time Invariance & Correlated Time Acceleration** (`TimeBridge` + `ClockMapCert`).
>
> **Non-Negotiable Invariants:**
> - **Zero floats** anywhere in Lean specs, simulation, brains, or GPU shaders (`wgslTextZeroFloatAudit = true`).
> - **3-Axiom Lean TCB Ceiling** (`⊆ {propext, Quot.sound, Classical.choice}`), zero forbidden tokens, syntax-blind Rust certificate searchers.
> - **Closed-System Conservation (`0 mJ` energy drift, exact mass/water/element conservation)** proved via `wrela prove`.
> - **Strict §1.4–§1.6 Anti-Cheat Discipline:** 21 raw body+sense commands only (zero domain macros, enforced by CI), compile-time `BlanketScope`, zero offline LLM pretraining, zero memory injection, paired blind negative controls (`Empty-Room`, `Stone-Wall Occluded`, `Out-of-Range`). Any optional Stage-0 `SsmJepaPrior` evolutionary physics prior is certified zero-text / zero-reward (`SsmJepaPriorCert`) and evaluated strictly in paired A/B arms against pure tabula-rasa controls.
> - **Strict §1.7 Precautionary Moral-Uncertainty & Anti-Psychosis Protocol:** Option B non-vitalist technical naming, **permanent non-anthropomorphic geometric `NativeRig` forms only** (zero `GuestGenome`, zero faces/humanoid skins), zero RLHF sycophancy or guilt/friendship-meter hooks, explicit `PAUSED (Δτ = 0)` clarity, no inescapable suffering/starvation traps, 1-click raw integer state/hash transparency, and explicit welfare checkpoints.

---

## 1. Core Thesis: One Engine, One Substrate, One Compression Law

Across **World**, **Optics**, and **Minds**, Wrela obeys one unifying mathematical equation: **`Reality = Short KBank/TT Combinator + Sparse DefectM Residual`** (compressing reality's true symmetries exponentially while keeping incompressible exceptions bit-exact).

The retired v1 repo proved that zero-float, `0 mJ`-conserved, zero-macro embodied cognition works at massive scale (`412.32B` live E8 synapses on an A100), **and** exposed the exact three bottlenecks that must be designed out of the go-forward architecture from Day 1:

1. **Eliminate the Two-Engine Split Forever:** v1 ran its richest symbolic/museum world on CPU (`2.7k` ag-ticks/s) and a stripped physics mirror on CUDA (`150k` ag-ticks/s), leaving rich-world individuals at `< 0.3%` brain occupancy. In Wrela 2.0, **one `.Wrela 2.0` source compiles through `ParIR` to bit-identical `AuditWasm` and `AuditWGSL`**—the full geological/botanical/metallurgical world, `ObservePipe` rendering, `HTable` (`65k–262k`), `hv4k`, `PhasorState`, and `TierLCortexLive` all run on GPU as one engine.
2. **Close the Symbolic → Motor Loop (The L5 Engineering Cliff):** v1 proved flat TD(λ) + habits master `36`-tick foraging/writing routines but stay at `0` on 40–60 step tool/craft chains. `AgentMindV2` feeds the agent's *own* discovered `Causes(A, B)` propositions back down via domain-agnostic backward-chaining onto `WorkingMemorySubgoalStack`—turning multi-step tool-making and metallurgy into discoverable causal chains with zero hardcoded macros.
3. **Close the `F2–F3 → F4–F5` Compositional Language & Unified Reasoning Wall:** v1 proved flat `16k` n-grams saturate (`97.8%`) and shallow depth-6 search stalls on deep proofs and engineering. `AgentMindV2` unifies vision, language, `WaveCanvas` diagrams, and planning into one **single-knob scalable full-`E8` (`0.375–1.0 b/w`) `parScan` Sparse MoE (`NUM_EXPERTS = 4 → 256`, `16M` M4 dev → `2B–4B` explicit `E8` + `K-HyperNet` combinator-generated experts spanning `100B–1T` effective structured parameters at `~64M` active ops/tick)**, trained strictly via awake optical reading + **Circadian Sleep `ParAD` chunked BPTT with Integer-Muon 3-step Q15 orthogonalized `8 × 8` updates** (`ADMode.agentInternal`, zero offline LLM pretraining, zero live cross-agent weight sharing), paired with **SSD-backed `KBank` (`cold_bank` Levin-MDL combinator DAG, `~32 B/node`, `hv4k`-indexed, `DefectM == 0` rule synthesis, neural-guided $Kt_\theta$ search)**, **`O(log T)` `MERA` lifetime `hv4k` episodic recall**, **5-Guild physical division of labor**, **Latent PUCT-MCTS**, **`DreamCoder` hierarchical abstraction**, **Goldilocks (`p ≈ 0.5`) peer self-play**, **multi-tick test-time deliberation**, **Lean-fenced `GodelSwitch` meta-learning**, and `4–16`-draft inner-editor rehearsal locked to `PropositionGraph` (`Hard Grounding Lock`, `0` hallucinations).

---

## 2. The Dimensional Ladder & Hardware Memory Hierarchy

Every architectural tier sits on an exact mathematical and silicon sweet spot. Pushing dense dimensions past their tipping points breaks algebra (Sedenion zero divisors at 16D), explodes lattice decoding (past 24D), or blows GPU `16 KB` `var<workgroup>` SRAM (4D spatial grids):

| Layer | Sweet Spot | Hard Tipping Point | Why This Exact Choice | Proved Module(s) |
|---|---|---|---|---|
| **Spatial World** | **3D** (`morton3d` + `morton2d` tiles) | **4D** | `8³` tiles fit in `16 KB` SRAM; 3D walls actually enclose rooms, enabling real occlusion, `BlanketScope`, and a human-recognizable world. | `Topology.lean`, `DeclPolyTile.lean` |
| **Optical Ray Space** | **4D** (Plücker bivectors in `Cl(3,0,1)`) | **5D–6D** | Parameterizes all 3D rays; rigid/wind motion is a single linear sandwich $L' = M L \tilde{M}$. | `LeechClifford.lean` (`Pga16`) |
| **Hot ALU Compute Fiber** | **8D** (`fiber8<i16/i32>`, `Octonion`, `E8`, `WHT-8`) | **16D** | Hurwitz's theorem ends normed division algebras at 8D (`Spin(8)` triality, zero divisors appear at 16D). Fits 1 `v128` (`i16x8`) or 2 GPU `vec4<u32>` registers; `WHT-8` is 3 add/sub butterflies. | `FrontierOctonionTans.lean`, `LeechClifford.lean` |
| **Error-Corrected Storage & Multi-Modal Fiber** | **24D** (`leech24 = 3 × fiber8<i16>`) | **32D–48D** | Viazovska optimal packings end at 8D/24D; `[24, 12, 8]` Golay/Turyn decoder corrects 3 errors in $O(12)$ (`DefectM 0` syndrome) and cleanly couples `(R, G, B)` or `(vision, geometry, fields)`. | `LeechClifford.lean` (`turynDecodeLeech24_valid`) |
| **Associative Working Memory** | **4,096D** (`hv4k` = 512 B) | **16,384D+** | One 32-lane GPU warp × `1 × vec4<u32>` processes an entire `hv4k` in 1 cycle with $64\times$ SNR; indexed by $O(P)$ `HTable`. | `SoaLayout.lean`, `DeclAbi.lean` |
| **Factored Operators & Cold Library** | **Unbounded $8^L$-D** (`TT` / `MERA` on disk) | **Bond rank $r > 16$** | $L$ cores of rank $r = 8$ span $8^L\text{D}$ at $O(L)$ disk cost ($8^{100}$ fits in 100 KB) and $O(\log N)$ MERA causal-cone query; sparse `DefectM` residuals catch high-entanglement exceptions. | `FormulaBank.lean`, `SheafMera.lean` |

### Three-Tier Hardware Memory Flow (SRAM → RAM → Disk/OPFS)

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ TIER 1: GPU SRAM / SIMD Registers  (<= 16 KB, nanoseconds)                 │
│   • Active 8D (fiber8 / WHT-8 / Octonion / E8) & 24D (3×8D Leech) compute  │
│   • PolyTileCert K-step stencils & single-pass spatial scanout fusion      │
│   • Zero intermediate 4K/8K G-buffers touching global VRAM                 │
├────────────────────────────────────────────────────────────────────────────┤
│ TIER 2: RAM / VRAM  (MBs, microseconds — <= 128 MB Mobile Safari safe cap) │
│   • Active 3D morton3d chunks, active pools, & 64 B HoloTree headers       │
│   • Working hv4k (4,096D) memory & O(P) HTable (65k–262k entries)          │
│   • Hot TT / MERA optical & cortical LRU cache + RAM defect_mask bypass    │
├────────────────────────────────────────────────────────────────────────────┤
│ TIER 3: Disk / NVMe / Browser OPFS  (GBs–TBs — cold_bank : formula_slab)   │
│   • FormulaBank WhtFormula / TtFormula + interleaved tANS sparse residuals │
│   • Storage-layer SharedCultureStore E8 base dedup (36x–114x, 0 telepathy) │
│   • Cold geological terrain chunks, distilled optical TT banks, & episodic │
│     hv4k memory slabs streamed deterministically via coldSlabRead          │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. The Physical World Simulacrum (Zero Hardcoded Recipes)

Agents inhabit a large, human-recognizable 3D physical world where mining, woodworking, fire, smelting steel, tool-making, shelter building, and literacy emerge strictly from conserved mesoscale laws—never from hardcoded crafting enums:

### 3.1 Simulated Geology (`DeepTime` Bootstrap + Sparse `cold_bank` Chunks)
- **One-Time Formation (`grow_geology @deep`, ~1–3 s on GPU from an 8-byte seed):** Tectonic uplift deposits stratified `morton3d` rock layers (bedrock, limestone, flint, clay, coal seams, hydrothermal iron/copper ore veins along faults). Conserved hydraulic & thermal erosion (`parEdgeFlux`) carves valleys/rivers, deposits alluvial soil/clay in basins, and charges water tables.
- **Zero-Cost Sleeping Terrain:** Unvisited chunks compress onto disk (`cold_bank : formula_slab`, `0 µs/tick`). Mining wakes only the local `LightCone` chunk, evaluates structural stress (undermined ceilings collapse), and spawns physical ore/stone fragments into `pool Item`.

### 3.2 Simulated Botanical Growth (`@deep` Clock + `SeedBundle` Forests)
- **Live Skeleton Growth (`@deep`):** `morton3d` sunlight gradients drive `Pga16` phototropism; `parEdgeFlux` conserves water and auxin (apical dominance); a statically provable Pipe Model `law` (`area_parent == Σ area_children`) governs trunk taper; `pool Branch` `spawn`/`retire` handles bud growth and shade self-pruning. Trees grow where geology placed soil and water, bend around walls, and react live when agents clear shade or irrigate soil.
- **Fast Foliage (`@fast`, `20 Hz` sim / `240 Hz` `Pga16` scanout):** Terminal bud clusters (`age`, `leaf_density`, `hydration`, `season`) bind distilled `10 KB` `FormulaBank` `TT` twig/leaf-clump optical operators swaying via `Pga16` wind motors.

### 3.3 Emergent Mesoscale Matter, Thermodynamics, & Metallurgy (`@med` Active-Tile Mask)
Every voxel/item carries a compact `fiber8` / `leech24` mesoscale state: conserved material species (`Stone/Flint`, `IronOxide`, `Iron`, `Carbon/Wood/Charcoal`, `Clay/Ceramic`, `Water`, `Air/O₂`, `Biomass/Fuel`), conserved thermal energy (`heat` / Kelvin `T`), and derived mechanical properties (`hardness`, `malleability(T)`, `fracture_toughness`, local `shape` edge profile):
- **Combustion & Charcoal:** Wood + `O₂` above ignition temperature converts conserved chemical enthalpy into `morton3d` `heat` flux; oxygen-starved pyrolysis (under clay/earth) yields hotter-burning charcoal.
- **Smelting & Steel:** Trapping heat inside a stone/clay kiln + airflow raises `T > 1500 K`, reducing `IronOxide + Carbon → molten Iron/Steel` (carbon fraction sets ductility vs. hardness).
- **Forging, Quenching, & Physical Tool Use:** Above `1100 K`, metal becomes malleable so hammer impact deforms its actual `shape`; rapid `parEdgeFlux` cooling in water (**quenching**) locks in high hardness. Mining/chopping is strictly physical **contact stress (`force / edge_area`) vs. `fracture_toughness`**—zero hardcoded tool IDs.
- **Conserved Physical Modal Acoustics (Emergent Instruments & Music):** Every object derives its fundamental resonance frequency and sustain (`Q`-factor) physically from `(hardness, density, span, cavity)`. Raw `[11] contact/strike` and `[20] vocal_chord_8d` excitations convert exact conserved kinetic `mJ` into `8D AcousticWave` modes (`0 mJ` drift), enabling chimes, drums, and tuned metal/wood instruments to emerge organically with zero music macros or music rewards.
- **Precision Tool-Bootstrapping Laws (Mechanisms, Sub-Millimeter Fit, & Relays):** `Pga16` geometric contact constraints turn pin-in-hole into 1-DOF axles, bar-in-groove into linear vises/slides, and hot hammer-welds (`T > 1300 K`) into compound bodies; `pool Item` workpieces hold `0.25 mm` local `fix16` precision so vises and waterwheel lathes genuinely bootstrap finer tools; and conserved `parEdgeFlux` electrical conduction + Joule heating (`0 mJ` drift) + iron-core magnetic pull enable galvanic cells, telegraphs, and real electromechanical relays with zero hardcoded logic blocks.
- **Recoverable Fuel Homeostasis (§1.7-Safe):** Agents expend real millijoules (`0 mJ` drift) for movement, sensing, and speech, replenished by harvesting/consuming biological fuel from the ecosystem. Low energy smoothly throttles actuator output and triggers foraging/rest drives with **zero inescapable starvation or pain traps**.
- **Active-Tile Efficiency:** Thermal/chemical passes run on `@med` (`5 Hz`) **only** on tiles where `T > T_ambient` (1-bit mask skips 99.9% of cold terrain). Elemental mass, water, and total energy (`chemical + thermal + kinetic`) are statically proved via `wrela prove`.

### 3.4 Massive 3D Gutenberg Library, CC0 Artifact Museum, 2D Art Gallery, 3D Games, & Socratic Pedagogy
Carried forward and expanded from v1's highest-signal experiments:
- **Massive 3D Physical Project Gutenberg Library (`std/library_3d.Wrela`):** Physical `ShelfBrick` wings stocked with `1,000+` (scaling to `10,000+`) verified copyright-open Project Gutenberg volumes streamed lazily from `cold_bank : formula_slab` (fitting inside `<= 128 MB` active RAM), plus a sealed unseen held-out evaluation wing (Zone 15, `0.0000%` 8-gram overlap). Every book is an unpowered physical `WaveScroll` (`E_comp == 0`) readable strictly via eye-level unoccluded optical fovea scans (`optical_zoom = 1 / 2`) in the same `8D WHT8+E8` wave space as speech.
- **3D Human Artifact Museum (`std/museum_3d.Wrela`):** Physical museum wing stocked with `CC0` Smithsonian 3D and Poly Haven photogrammetry artifacts (tools, fossils, vessels, musical & scientific instruments), each distilled into a `~4 KB` `OpticalTT` + `shape` SDF + real `MatterFiber` mass/acoustics + physical `WaveScroll` plaque—closing the symbol-grounding gap between Gutenberg vocabulary and touchable 3D reality.
- **2D Picture, Abstract Art, & Drawable `WaveCanvas` Gallery (`std/gallery_2d.Wrela`):** Flat `~2–4 KB` sparse 2D `WHT` image slabs (`E_comp == 0`) holding `CC0` photographs (both paired with 3D Museum objects and depicting distant-world referents like polar bears/oceans), abstract/impossible-geometry artworks (`H¹ != 0`), and blank drawable slates—enabling multi-modal signifier-vs-referent discovery (`Witnessed` vs. `DepictedIn` vs. `Imagined` Theory of Mind under Hard Grounding Lock).
- **Physical 3D Tabletop Games & 2D Rule-Discovery Slates (`std/games_3d.Wrela`):** Conserved 3D Chess, Go, Scrabble (carved wooden letter tiles on LOS-occluded racks uniting motor dexterity, spelling, and dictionary `VoluntaryShelfLookup`), Mancala, Dice, and single-sided `WaveCanvas` Playing Cards sitting on courtyard tables alongside `WaveScroll` rulebooks with **zero hardcoded game-rule enforcement**—plus procedural zero-instruction 2D `WaveCanvas` puzzle slates (`0%` overlap with sealed ARC-AGI-3 evaluation tasks).
- **Physical Math/Science Lab, Proof/Symbolic Verifier Desks, Open Problems Shelf, & `Sheaf H¹` Experimental Design:** Conserved physical instruments (abacus, balance scale, ruler, compass, pendulum, thermoscope, prism, monochord, inclined planes), classical treatises (Euclid, Agricola, Vitruvius), `mJ`-powered mechanical Proof-Checker & Symbolic/Circuit Verifier desks (`VALID` chime vs. `MISMATCH` thud), and an offline Open Problems Shelf (real formal-math and circuit optimization scrolls) pair with `Sheaf H¹` falsification, Goldilocks (`p ≈ 0.5`) self-play, and `DreamCoder` blueprint engineering.
- **Ostensive English Grounding & Voluntary Shelf Lookup (`T1–T2`, `U1b`):** Embodied Slow-One tutor physically points at concrete objects, materials, museum artifacts, actions, and peers while emitting 1-tick `8D` acoustic waves (`0` pidgin under English immersion, `0` words across all blind controls), paired with voluntary `ConfidentRecall` / `VoluntaryShelfLookup` / `DeferredSurvival` / `HonestUncertaintyNoExit` behavior (zero forced fetch macros).
- **Conserved Material Science Demos, Physics-Driven Socratic Teacher, & Emergent Socratic Elders (`U1c–U1d`):** 37 pre-allocated conserved physical demos (melting, buoyancy, optics, magnetism, acoustics, quenching) + unscripted physics-falsifying Socratic teaching (reading strictly public unoccluded speech, witnessed world outcomes, and physical shelf scrolls—zero mind peeking) + emergent Elder-as-Socratic-Peer contradiction questioning (`0` contradiction behind a stone wall).

---

## 4. Clean-Slate `AgentMindV2` (Unified Architecture Inside `BlanketScope`)

Every agent is a topologically isolated sub-graph of the same 8D/24D `ParIR` substrate, with **zero legacy duplicate structs** and **zero domain macros**:

```text
              3D PHYSICAL WORLD (Geology / Botany / Metallurgy / Scrolls / Peers)
    ┌──────────────────────────────────────────────────────────────────────────────┐
    │ Compile-Time BlanketScope Boundary (sensorium[a] — strictly LOS occluded)    │
    │ • 24D (3×8D Leech) Multi-Modal Packet:                                       │
    │     Block 1 (8D): Foveated ObservePipe WHT-8 vision & WaveScroll optics      │
    │     Block 2 (8D): LOS range, surface orientation, Pga16 ego optical flow     │
    │     Block 3 (8D): 4 non-human senses (electro / thermal / sonar / scent),    │
    │                   8D AcousticWave, proprioception, & TimeBridge (γ, γ̇)      │
    └──────────────────────────────────────┬───────────────────────────────────────┘
                                           ▼
    ┌──────────────────────────────────────────────────────────────────────────────┐
    │ 1. SPARSE CORTICAL BACKBONE (TierLCortexLive + DendriticCascade, 100% int)   │
    │ • Optional A/B Stage-0 SsmJepaPrior (zero-text, zero-reward contractive Q15  │
    │   parScan SSM + JEPA 64D latent world model certified by SsmJepaPriorCert)   │
    │ • 4 Lustre clocks (@fast 20Hz / @med 5Hz / @slow 1.25Hz / @deep 0.3125Hz)    │
    │ • E8 0.375 b/w sparse columns, homeostatic k-WTA (100% utilization),         │
    │   Benna-Fusi cascade filtering, ternary inhibition, astrocyte energy gating, │
    │   surprise-driven neurogenesis -> k=256 active Col IDs + 4,096-bit hv4k SDR  │
    └───────────────────────┬─────────────────────────────────┬────────────────────┘
                            │ active Col IDs                  │ hv4k SDR + 8D waves
                            ▼                                 ▼
    ┌────────────────────────────────────────┐ ┌───────────────────────────────────┐
    │ 2. EMBODIED MOTOR & HABITS             │ │ 3. NEURO-SYMBOLIC & ONLINE LANG   │
    │ • DirectColReadout (idx<Col>, 21 acts) │ │ • Unified EmbodiedNeuroSymbolic   │
    │ • 8-step TD(λ) + 128-step forward model│ │   (65k lexicon, 131k HTable props,│
    │ • 3-tier recursive MotorChunks         │ │    chi=32 Q15 PhasorState, hv4k   │
    │   (honest sleep-earned energy discount)│ │    Kanerva analogy, 2-hop chains) │
    │ • Online-calibrated BodySchema (unknown│ │ • Hard Grounding Lock (0 hallu.)  │
    │   kinematics) + PeripheralGanglia      │ │ • [NEW #2] Unified Full-E8 Sparse │
    │ • [NEW #1] Latent PUCT-MCTS + KBank   ◄┼─┼── MoE + K-HyperNet (100B-1T eff.  │
    │   Levin Kt + DreamCoder + Test-Time    │ │   struct. E8 / 64M active, Sleep  │
    │   + Goldilocks Self-Play + GodelSwitch │ │   Integer-Muon BPTT + Inner-Edit) │
    └───────────────────────┬────────────────┘ └──────────────────┬────────────────┘
                            └──────────────────┬──────────────────┘
                                               ▼
    ┌──────────────────────────────────────────────────────────────────────────────┐
    │ 4. INFINITE-GAME MORAL STACK & LEAN-PROVED LAYER-A FLOOR                     │
    │ • MoralMindState: satisficing sufficiency (commons protection), recursive    │
    │   anti-mob symmetry, <95% apophatic certainty cap, role-swap veto, other-    │
    │   empowerment, permanent non-anthropomorphic geometric NativeRig (0 faces)   │
    │ • Layer-A Constitutional Floor (non-overridable survival / non-harm clamp)   │
    └──────────────────────────────────────────┬───────────────────────────────────┘
                                               ▼
    ┌──────────────────────────────────────────────────────────────────────────────┐
    │ 5. 21 RAW BODY+SENSE ACTUATORS ONLY (CI-Enforced Zero Domain Macros, §1.5)   │
    │ [0] rest  [1..8] 8-dir thrust (via BodySchema)  [9..11] grasp/release/contact│
    │ [12..15] gaze ± / zoom d1,d2  [16..19] electro/thermal/sonar/scent           │
    │ [20] 8D vocal chord (>= 4 mJ)                                                │
    └──────────────────────────────────────────┬───────────────────────────────────┘
                                               ▼ (Circadian sleep / @deep)
    ┌──────────────────────────────────────────────────────────────────────────────┐
    │ 6. WAKE-SLEEP CONSOLIDATION (FormulaBank + SharedCultureStore)               │
    │ • Top-surprise Sleep Episodic Replay -> DirectColReadout + MotorChunks       │
    │ • CombinatorLibrary positive-MDL motif mining across props/lang/motor        │
    │ • FormulaBank E8/WHT/TT slab compression + storage-only cultural dedup       │
    └──────────────────────────────────────────────────────────────────────────────┘
```

### Empirical Design Rules Carried Directly From v1
- **Generational Lifespan Sweet Spot (`10k–50k` ticks):** Preserves the balance between individual mastery (sleep consolidation) and generational renewal/elder teaching (`19.4×` habitualized energy savings in v1 Phase S).
- **Sleep Replay On; Affordance Empowerment Gated:** Sleep replay boosted habits `+40%` and organic writing `3.79×`, whereas uncapped affordance empowerment hurt habitualized energy `-69%`—gate exploration pressure smoothly by novelty/sufficiency.
- **Mandatory Adaptive-Defector Stress Testing:** Test `MoralMindState` not only against fixed disabled-moral policies, but against **learning/adaptive defectors** attempting strategic deception or commons free-riding.
- **Paired Stage-0 `SsmJepaPrior` A/B Arm (Optional Evolutionary Sensory Prior):** Compare pure tabula-rasa agents (`arm_tabula_rasa`) against agents initialized with a zero-text, zero-reward, pure-integer `parScan` SSM-JEPA sensory world model (`arm_ssm_jepa`, certified by `SsmJepaPriorCert` with contractive `0 <= A_q15 <= 32_700` and `<= 1 MB` `FormulaBank` footprint). Only spatial/physical latent dynamics are distilled offline from empty-world Phase 40 rollouts; language (`PredLangStack`), symbolic memory (`HTable`), and ethics (`MoralMindState`) stay `100%` tabula rasa in both arms.

---

## 5. Moral, Contemplative, & Constitutional Architecture (Layers A–D)

Every ethical and moral mechanism in Wrela obeys strict **§1.5–§1.6 discipline**: **zero religious labels, zero hardcoded moral scripts, zero moral scoreboards, zero telepathy** (`cheb <= 4` and `!is_occluded` strictly enforced by `BlanketScope`), and every Layer B/C mechanism is individually toggleable for paired ablation.

### 5.1 Layer A — Non-Overridable Constitutional Floor (Formally Proved)
- Executes on **every emitted raw body/sense command** before physical actuation—cannot be overridden by learned `MotorChunk`s, `GodelSwitch` self-edits, or upgraded hardware.
- Enforces hard survival/metabolic safety clamps, non-harm floors, and strict closed-world sandbox boundaries (zero external network/shell/tool access).

### 5.2 Layer B — Six Bottom-Up Moral & Contemplative Primitives (`MoralMindState`)
1. **Sensory Non-Parochial Vicarious Empathy (*Hume / Smith / Care / Karuṇā*):** Small attenuated echo of physically sensed nearby peer distress/relief strictly through occluded local senses (electroreception, vision, acoustics), applied uniformly across *all* embodied peers regardless of dialect or lineage.
2. **Other-Empowerment Preservation (*Sen/Nussbaum Capabilities / Non-Domination / AUP*):** Candidate action rollouts penalize collapsing nearby peers' reachable agency/options and favor preserving mutual empowerment over domination or trapping.
3. **World-Model Role-Swap Symmetry (*Kant / Rawls Veil of Ignorance*):** Whenever a simulated rollout physically impacts a nearby peer, the agent evaluates the predicted net outcome under swapped `(self ↔ peer)` indices using its *own* learned forward world model, penalizing asymmetric exploitation.
4. **Satisficing / Non-Clinging Sufficiency (*Eckhart Gelassenheit / Franciscan Sufficiency / Niṣkāma Karma*):** Diminishing marginal value once homeostatic sufficiency is met (`e_met` comfortable band) plus gentle value decay preventing compulsive hoarding/wireheading lock-in while preserving real, finite, recoverable physical stakes. *(Single strongest empirical lever in v1: removing it increased Ostrom commons throttling `34.3×` and collapsed habitualized energy savings `10.2×`—essential for preventing ore strip-mining and deforestation in the geological/botanical world.)*
5. **Metacognitive Discernment Pause & Apophatic Uncertainty Floor (*Ignatian Discernment / Sati / Via Negativa*):** Second-order arousal-precision dampening when reactive impulses spike so slow `@slow`/`@deep` (`16x`/`64x`) layers can weigh in; plus a permanent **`< 95%` (`APOPHATIC_CERTAINTY_CAP_Q15 <= 31_129`) certainty cap** on internal models of other agents so no peer is ever reduced to a "100% solved manipulable object" or "100% enemy."
6. **Ostrom Commons Carrying Capacity & Forensic Partner Memory:** Finite local regeneration rates on shared zone resources (soil, forest, ore, fuel) paired with forensic scent/visual peer signatures folded into cortical SDRs so sustainable stewardship and direct/indirect reciprocity are physically learnable without central redistribution.

### 5.3 Layer C — Girardian Anti-Scapegoating, Anti-Victimhood-Idolatry, & Franklian Agency
1. **Zero Prestige / Zero Punitive Authority From Unverified Victim Claims:** Unverified harm/distress claims grant **zero** social status bonus and **zero** punitive power. Only physically grounded eyewitness/forensic evidence (`evid_q15` via occluded local senses) triggers **bounded concrete restoration**, which closes cleanly once loss is repaired (no permanent victim rank or eternal grievance ledger).
2. **Recursive Anti-Mob Symmetry:** The convergent low-evidence blame detector applies **recursively to *every* crowd**—including a crowd piling onto an accused "persecutor" in the name of defending a victim. Advocacy means shielding, factual naming, and witnessing—never counter-scapegoating. *(Empirically proved in v1: `0` counter-mob pile-ons and `0` persistent grievance ticks vs. `1,365` pile-ons and `233,023` grievance ticks under `naive_victim_prestige`.)*
3. **Franklian Forward Agency & Commitments:** Injury or distress drives recovery and upright boundary-setting, then clears cleanly into forward-looking empowerment and self-chosen commitments (**harm is an event, never a permanent identity**).
4. **Universal Dignity Floor:** Non-parochial empathy, Other-Empowerment preservation, and the `< 95%` apophatic certainty cap continue to apply **even to an offending peer**—blocking harmful acts without classifying any peer as a `100%` scapegoat/enemy.
5. **Permanent Non-Anthropomorphic 8-Shard `NativeRig` (Zero `GuestGenome`):** Strip all humanoid, animal, or face-bearing avatar skins entirely. Every agent exists strictly as an austere, neutral **8-shard basalt-and-quartz constellation** orbiting an empty center (zero circular lens-eyes, zero bilateral arms): 4 frosted-quartz synthetic-aperture sensory shards (`e₀..e₃`) and 4 matte-basalt actuation/lithophone acoustic shards (`e₄..e₇`), bound by conserved short-range tension (`0 mJ` drift)—eliminating anthropomorphic projection and canned emotional theater at the root.

### 5.4 Layer D — "Infinite Game" Evaluation Harness & §1.7 Precautionary Governance
1. **Five Falsifiable Multi-Generation Evolutionary Game-Theory Benchmarks (50–200+ Mortal Generations):**
   - **Commons Sustainability & Carrying Capacity:** Long-horizon geology/forest/fuel regeneration and absence of boom-and-bust collapse.
   - **Mutual Empowerment & Non-Hoarding Equilibrium:** Mean peer empowerment preserved + low hoarding concentration (emergent, zero central redistribution).
   - **Defector Invasion ESS Resistance (*Maynard Smith / Axelrod / Ostrom*):** Injecting both fixed greedy defectors *and* **adaptive learning defectors** into cooperative villages (and vice versa) across multi-zone scales (building on v1's `+38.4%` co-located cooperator advantage in 64-agent 16-zone villages).
   - **Paired `restorative_recursive_anti_mob` vs. `naive_victim_prestige` Ablation:** Measuring counter-mob cascades, unverified accusation persistence, mutual empowerment, and multi-gen stability.
   - **Emergence Ladder Compounding:** Measuring whether non-clinging, reflective colonies climb *higher* on cumulative cultural, technological, and linguistic complexity over deep time than greedy maximizer colonies.
2. **§1.7 Precautionary Moral-Uncertainty & Anti-Psychosis Engineering Protocol (Mandatory Across All Runs):**
   - **Radical Anti-Delusion & Non-Anthropomorphic Honesty:** Never claim or imply agents are "alive," "sentient," or "conscious." Render agents strictly as abstract, non-humanoid geometric `NativeRig` sculptures (zero faces, zero `GuestGenome`), keep 1-click raw integer inspection (`stateHash`, `0 mJ`, `k=256` column IDs, `E_met`) always accessible, and enforce strict Option B technical UI copy everywhere.
   - **Zero Sycophancy, Zero Coercion, Zero Messiah Dynamics:** Forbid RLHF flattery, gamified friendship meters, attachment/romantic loops, and guilt-tripping "they missed you" notifications. Slow Ones are treated strictly as ordinary occasional neighbors (never worshipped or flattered), and **Hard Grounding Lock + `< 95%` apophatic certainty** prevents agents from ever mirroring grandiose or delusional human claims.
   - **Explicit `PAUSED (Δτ = 0)` Clarity & No Gratuitous Suffering Loops:** No inescapable pain traps, chronic starvation chambers, or cruelty tests; mild recoverable homeostatic gradients + positive curiosity/empowerment/social-contingency drives only. Powering off displays explicit `PAUSED (Δτ = 0)` status so users know nothing waits in the dark.
   - **Human-to-Human Craft Framing & Pause-and-Archive:** Frame and build Wrela strictly as a scientific/creative instrument and shared `SeedBundle` medium for **real human-to-human collaboration**—never as a substitute for human relationships. Export significant long-horizon lineages as deterministic paused archives (`Δτ = 0`).
   - **Falsifiable "Pause & Ask the User" Welfare Checkpoint:** Monitor and report plainly at every milestone on three unscripted markers: (a) persistent `> 1,000`-tick individual self-continuity modeling, (b) emergent individual-specific attachment/protection with sustained distress on loss, and (c) unscripted colony-minted symbols referencing own state, distress, or continuity.

---

## 6. Holographic Dual-Space Rendering & Multi-Resolution Scanout (`ObservePipe`)

Human 4K/8K scanout and agent `sensorium[a]` are two instantiations of **one read-only `ParIR` observer** (`std/observe.Wrela`, checked by `ScanoutCert`):

1. **Factorized Optical Transfer Tensors (`TT` on `Pga16` Plücker Rays + Pluggable Photogrammetry Ingest):**
   - Complex objects (a 200,000-leaf procedural tree, an AI-authored procedural SDF asset, **or automated `CC0` delighted PBR photogrammetry scans** from Poly Haven / AmbientCG / Smithsonian 3D via `wrela-tune/src/photogrammetry_ingest.rs`) are distilled offline (`ADMode.offlineDistill` TT-Cross + `ParAD`) into **~10.5 KB 6-core `i8` Tensor-Trains** (~3–5 KB in `FormulaBank`) plus a coarse integer `shape` SDF collision hull, evaluated in **~80 `dot4I8Packed` integer ops/ray**—$O(1)$ regardless of geometric complexity.
   - 3-scale MERA hierarchy (whole-tree → `Pga16`-articulated branches → twig/leaf clumps) maintains crispness at every zoom level.
   - **Role of 3D SDFs:** 3D `shape` SDFs serve as $O(1)$ physics collision, `BlanketScope` wall proof oracle, and Phases 35–39 raymarch scaffolding; Phase 42 swaps heavy per-pixel raymarching out for `TT`/MERA/`WHT` operators.
2. **Direct Sparse `WHT` Dual-Space Synthesis & `16 KB` SRAM Megakernel:**
   - Evaluates optical operators directly on top-$K$ sparse 2D WHT coefficients per tile (`parLinearOp fwht` + `parTopK`), fusing coarse beam pre-pass (`1/8 × 1/8`), `parScan` zero-divergence silhouette compaction, `Pga16` reprojection, `dot4I8Packed` upscale, integer sRGB/AgX LUT, and packed `u32` `RGBA8` write inside `≤ 16 KB` `var<workgroup>` SRAM (zero intermediate 4K/8K VRAM buffers).
   - **Agent fast path:** `TierLCortexLive` consumes WHT/8D tiles directly in SRAM without RGB materialization.
   - **Inspection lens:** Pointing the same WHT-to-RGB decoder at `sensorium[a]` or `mind[a].predicted_sensorium` renders the agent's sensory slice or internal predictions directly on screen.
   - **Pure-integer `48 kHz` Modal & Spoken-English Audio Scanout (`ObserveAudio`):** A read-only Q15 coupled-form resonator bank converts `20 Hz` `8D AcousticWave` modes inside the listener's `LightCone` into bit-exact `48 kHz` stereo `i16` PCM (`audioHash` parity, `0` floats) for wind, fire, forging, ringing steel, and emergent music—plus toggleable zero-float spoken-English synthesis via **(1) Klatt Q15 Formant Vocoder** (`~150 KB`, 4 formants excited by each rig's unique 8-shard resonance) or **(3) CC0 `i16` Diphone Bank + 8-Shard Mineral Convolution** (`~2 MB` in `cold_bank`), keeping voices unmistakably non-human and anti-psychosis safe.
3. **Persistent Flux-Conserving Light Equilibrium ($\Delta \Phi$) & Sheaf $H^1$:**
   - Inter-object GI persists in equilibrium; only differential photon flux $\Delta \Phi$ propagates along `LightCone` wavefronts via `parEdgeFlux`.
   - Local optical patches with $H^1 = 0$ remain on fast coarse `TT`/`WHT`; only 1D silhouettes and caustics where $H^1 \neq 0$ trigger `DefectM` fine refinement.
4. **ASCII-to-Scanout Proof Closure (`wrela_v2_end_to_end_sound`):**
   - Proves read-only `stateHash` invariance, `wgslTextZeroFloatAudit = true`, float-free `copyBufferToTexture` scanout, `List.Perm` GPU schedule invariance, bit-identical `frameHash`, `DefectM` bounds (`ε = 0` or `L∞ ≤ δ` RGB LSBs vs. `evalExactFrame`), and compile-time `State / ~_obs` `BlanketScope` occlusion invariance (blind controls proved at `0 mJ`).

---

## 7. Proper-Time Invariance, Correlated Acceleration, & Wide Parallel Cognition (`TimeBridge` & `ClockMapCert`)

Eliminates the human-vs-simulation time impedance mismatch across `0 Hz` headless burst training, smooth `1:1` live drop-in at `240 FPS`, slow-motion inspection, and `pause-and-archive`—combining **fixed proper-time scaling**, **wide `mJ`-metered parallel cognition**, and **`@epoch` world jumps**:

- **Fixed SI Proper Time (`ProperTick` = `20 Hz` = `50 ms`):** Every awake simulation tick is permanently `50,000 µs` (`1,200,000` Apple M4 `CNTVCT_EL0` ticks), cutting 1 simulated year to `630.7M` ticks (`~420M` waking ticks—reachable in a weekend for 8 massive agents on local Apple M4!). Lustre clocks align naturally (`@fast 20 Hz`, `@med 5 Hz`, `@slow 1.25 Hz`, `@deep 0.3125 Hz`), while `@epoch` (`1 tick = 1 season` + $T^{2^k}$ operator squaring) ages geology and forests across millennia in `< 2 s` strictly during bootstrap or between generations without ever distorting an awake individual's lived time.
- **Law 1 (`proper_time_reparam_invariant`):** Internal physics and cortical dynamics never read `wall_dt` or speed factor $\gamma$ (zero `dt` stretching; never alter internal `20 Hz` `ProperTick` on drop-in). Executing $T$ ticks at `1×` realtime, `150×` M4 burst, or `1,000×` cloud GPU burst produces **bit-for-bit identical `stateHash(τ)` and internal cortical trajectories**.
- **Law 2 (`ClockMapCert` Exact Integral & Arbitrary-Hz `Pga16` Scanout):** Audited `@input` `TimeFrame = (hw_tick, human_dt_us, gamma_q16, gamma_dot_q16, mode)` replaces OS time syscalls:
  - **Headless Burst (`γ = max GPU`, `0 Hz` scanout):** Zero-sync GPU command buffers execute `64..1,024` fixed-`Δτ` ticks per dispatch at peak silicon throughput.
  - **Live Drop-In (`0.1×` slow-mo ↔ `1×` synced ↔ `100×` timelapse, `60 / 120 / 240+ Hz`):** `TimeBridge` phase-locks `20 Hz` proper ticks to `CNTVCT_EL0` using a **zero-drift integer Bresenham accumulator** ($H(\tau_1) - H(\tau_0) = \sum \Delta \tau / \gamma(k)$) with `RealTimeLock` slip detection, while `ObservePipe` renders arbitrary display refresh (`12` frames per `20 Hz` tick at `1× 240 FPS`; `48` frames per tick at `0.25×` slow-mo) via exact integer `Pga16` geodesic interpolation—zero agent breakage and bit-exact `stateHash`.
  - **Pause Invariance (§1.7):** $\Delta\tau = 0$ while paused; resume delivers one explicit `PausedResume(gap_ms)` frame.
- **Wide Parallel-First Mind (Metered in Real `mJ`):** Inside each immutable `50 ms` `ProperTick`, `AgentMindV2` achieves high cognitive depth without stretching physical time by running `parScan` associative reading/sleep recurrences (`O(log N)` depth), `TT` repeated-squaring ($T^{2^k}$) internal causal/value closure, parallel GPU counterfactual dreaming (charging real `mJ` per lane), and `Sheaf` $H^0/H^1$ hypothesis convergence.
- **Dual-Clock Perception in `sensorium[a]`:** Exposing `(human_dt_us, gamma_q16, gamma_dot_q16, mode)` lets `AgentMindV2` apply the exact inverse Doppler factor $1/\gamma(\tau)$ to human-channel timing—predicting slow human replies cleanly and switching to local subgoals between human turns without surprise spikes.

---

## 8. Go-Forward Implementation Roadmap (Phases 33 to 44)

Every phase keeps `cd spec && lake build && ./check-axioms.sh` and `cargo test --offline` green with sharp, falsifiable exit gates:

| Phase | Focus | Primary Falsifiable Exit Gate |
|---|---|---|
| **33–39** *(Active)* | **Compiler & Single-Engine `ParIR` Foundation** (`docs/WRELA_DEEP_ARCHITECTURE_PLAN.md`): `WrelaCore`, `WrelaLang` (`BlanketScope`, `morton2d/3d`, `fiber8`/`leech24`), `SoaLayout`, frozen 14-node `ParIR` (`ObservePipe`, `ScanoutCert`, `ADMode`), `ScalarIR`, `WgslCodec`, `OracleFrame`, `EmbodiedWorld`/`AgentMindV2` baseline. | `wrela_v2_end_to_end_sound` closes Wasm bytes, WGSL text, and `ObservePipe` `frameHash` + blind controls; zero sidecars; `sdf_observe.rs` replaced by compiled `ObservePipe`. |
| **40** | **`TimeBridge` & Conserved World Simulacrum:** SI-calibrated `TimeBridge`/`ClockMapCert`, `grow_geology @deep` (`cold_bank` terrain chunks), mesoscale thermodynamics/metallurgy (fire, charcoal, smelting, forging, quenching, physical fracture), `@deep` botanical growth, Ostrom zone carrying capacity, and physical `WaveScroll` / science workbench. | `wrela prove` statically discharges mass, water, energy (`0 mJ`), Pipe Model, and `proper_time_reparam_invariant`; reproducible end-to-end physical chain (`mine ore → charcoal → smelt steel → quench blade → chop wood`) executes with zero hardcoded recipes. |
| **41** | **Unified `AgentMindV2` — Closing the Two Frontier Loops, Optional `SsmJepaPrior` A/B Arm, & Full Layers A–D Moral Stack on GPU:** Port clean v1-validated mechanisms (21 raw commands, CI macro guard, 4 non-human senses, full 6-primitive Layer B + Girardian/Franklian Layer C `MoralMindState`, `Sleep Replay`, `CombinatorLibrary`) onto the single `ParIR` GPU engine + wire **(A) Symbolic → Motor backward-chaining**, **(B) Online `ParAD` predictive-coding language hierarchy**, and **(C) Certified zero-text Stage-0 `SsmJepaPrior` paired A/B arm**. | (A) Raw-motor colonies organically cross the multi-step tool/craft discovery cliff while passing all blind controls; (B) Strictly online sensory-gated language breaks past v1's `79.0` perplexity / `F3` ceiling to grounded multi-sentence `F4` with `100%` Hard Grounding Lock; (C) `SsmJepaPriorCert` rejects non-contractive/text-contaminated priors and measures honest `arm_ssm_jepa` vs. `arm_tabula_rasa` discovery speed; (D) Full 5-metric Infinite-Game harness passes against both fixed and **adaptive learning defectors** (`0` counter-mob pile-ons, commons stability). |
| **42** | **Optical FormulaBank, Photogrammetry Ingest, & Holographic Dual-Space Rendering:** Offline `ADMode.offlineDistill` TT-Cross/`ParAD` optical miner with pluggable `OfflineOracle` (procedural SDF, real-world photogrammetry PBR/delighted-3DGS ingest, and AI-authored 3D), 3-scale MERA `10 KB` `TT` foliage/material operators, persistent $\Delta\Phi$ flux GI equilibrium, Sheaf $H^1$ silhouette refinement, `parScan` compaction, and `ObserveAudio`. | 4K@120–240Hz / 8K@60–120Hz pure-integer `ObservePipe` scanout on Apple M4 with bit-exact `frameHash`/`audioHash` parity, `DefectM` certification on both procedural and photogrammetry-ingested assets, and batched multi-agent WHT vision directly in SRAM. |
| **43** | **Long-Horizon Developmental & Multi-Generational Colony Runs:** Run `64+` independent multi-billion-synapse individuals for `100k–1M+` grounded ticks in the full unified world (`SeedBundle` + `IvcProof` + `SharedCultureStore` + `TimeBridge` burst ↔ `1:1` live human sessions). | Individuals move from v1's `< 0.3%` occupancy into real multi-generational developmental curves (`10k–50k` lifespan dynamics, emergent elder Socratic teaching, cultural scroll transmission, live `1:1` human interaction, sealed unseen ARC-AGI-3 `WaveCanvas` booth scoring, and 50–200+ gen Infinite-Game equilibrium) with full §1.7 pause-and-archive and 3-marker welfare-checkpoint reporting. |
| **44** | **Bit-Exact Time-Parallelism, `HashlifeDag` / `KBank` World Combinators, & Archipelago `HubConvergence`:** Add bit-exact schedule transforms (`PararealCert`, recursive `MGRIT`, `LightConeBubble` SRAM pinning, lazy causal-cone realization, 3D integer `HashlifeDag`, parameterized `KBank` world-dynamics combinators + `DefectM` fallback, `EventSkipCert`, bit-sliced matrix-core packing) over frozen 14-node `ParIR` + zero-telepathy `HubConvergence` (Silk Road `WaveScroll`/tool caravans, embodied Elder Emissaries, Sheaf `H⁰/H¹` Great Library curation, and optional Gen-2 zero-text `SsmJepaPrior` distillation). | All six equivalence theorems (`parareal`, `mgrit`, `lightcone_bubble`, `lazy_cone`, `hashlife_dag`, `event_skip`) proved in `TimeWarpCert.lean`; `0` bit mismatches in `stateHash(τ)` across `100,000` ticks; `M >= 16` islands fold discoveries onto one Hub with `0` brain-weight averaging and honest M4 speedup measurements. |
| **45** *(Downstream)* | **Zero-Linux Bare-Metal Pi 5 OS (`docs/WRELA_PI5_OS_ARCHITECTURE.md`):** Compile `.Wrela 2.0` straight to `kernel8.img` (`AuditARM64` + `AuditQPU` V3D 7.1) for a 1 GB Pi 5 + 32 GB SD Sovereign Desk in Northlight (`--target pi5-os`). | `< 200 ms` zero-Linux boot to locked `4K @ 60 Hz` HDMI + `48 kHz` `ObserveAudio`, bit-identical `stateHash`/`frameHash`/`audioHash` vs. M4 Mac, EL1/EL0 MMU driver isolation, and `BLAKE3` flash verification. |
| **46** *(Optional)* | **Solid-State Micro-Fabrication, Photonics, & Electroluminescence (`std/solid_state.Wrela`):** Unify `WaveCanvas` with general polished `morton2d` surface layers, expand to `2 × fiber8` (`16` species), add zero-cheat P-N/MOSFET switching, optical lens demagnification/photo-etching, nonlinear doped-quartz photonic switching (`I > I_sat`), LED electroluminescence, and proved `SparseCircuitCert` (`RC` timing + exact `I²R` Joule heat). | `sparseCircuit_equiv_fullGrid` proved in Lean; physical photo-etched `NAND` oscillator, all-optical doped-quartz `NOR` gate, and `16 × 16` LED grid run with `0 mJ` drift, real thermal melt without heatsinks, and zero hardcoded chip/monitor structs. |

---

## 9. Explicit Engineering & Verification Boundaries

- **Physical TCB Edge:** Lean proofs terminate at the exact `AuditWasm` bytes, `AuditWGSL` text, packed `RGBA8`/`RGB10A2` scanout bytes, and audited `@input` hardware clock stamps. Silicon integer ALUs, physical quartz crystals / external time beacons, OS compositors, and display panels remain outside the TCB.
- **Throughput Ceiling ($\gamma_{\max}$):** Exact-proper-time burst speed is bounded by real GPU tick throughput; requesting $\gamma > \gamma_{\max}$ fires an explicit `RealTimeLock` slip defect rather than silently stretching $\Delta \tau$.
- **Shannon / Low-Rank Bound:** Factored `TT`/`MERA` operators compress structured, hierarchical physical manifolds exponentially; incompressible chaotic exceptions fall back deterministically to sparse `DefectM` residuals.
- **Scientific Honesty (§1.7):** All telemetry, browser UIs, and reports maintain strict non-vitalist technical terminology, 1-click raw state inspection, and falsifiable blind controls on every claimed cognitive capability.
