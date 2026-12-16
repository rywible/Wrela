# Wrela

**A Lean 4–verified pure-integer world language, WebAssembly/WebGPU compiler, and deterministic physical simulation engine for embodied intelligence.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Lean 4](https://img.shields.io/badge/Lean-v4.36.0-purple.svg)](spec/lean-toolchain)
[![Rust Workspace](https://img.shields.io/badge/Rust-9%20crates-orange.svg)](Cargo.toml)
[![Arithmetic](https://img.shields.io/badge/Arithmetic-100%25%20Pure%20Integer%20(0--LSB)-emerald.svg)](docs/V2_VERIFICATION.md)

<p align="center">
  <img src="docs/images/northlight_desk.jpg" alt="Northlight Study overlooking Fold Valley, rendered by Wrela's pure-integer path tracer" width="100%" />
</p>
<p align="center">
  <sub>
    <b>Northlight Study &amp; Fold Valley</b> — rendered directly by a checked <code>.Wrela</code> program (<a href="cartridges/bench_v2/northlight_pt_slice.Wrela"><code>northlight_pt_slice.Wrela</code></a>) using 100% integer arithmetic (zero floats), explicit integer BVH micro-geometry, and <code>0-LSB</code> bit-exact parity across CPU, Wasmtime, Apple Metal, and Vulkan.
  </sub>
</p>

---

## What Is Wrela?

Wrela is an open-source research language, formally verified compiler, and spatial runtime built around a single unifying question:

> **Can one formally verified, float-free, physically coupled world host initially untrained embodied minds that perceive, learn, converse, play, and make genuine scientific discoveries — while rendering its own reality from first-principles optics at interactive speed?**

Instead of stitching together an unverified game engine, floating-point physics approximations, external LLM wrappers, and ad-hoc training scripts, Wrela compiles **every layer from one authored `.Wrela` source**:

- **Physics & Ecology** — conserved hydrology, soil, botany, thermodynamics, metallurgy, and 3D study artifacts.
- **Observations & Rendering** — checked, read-only, non-perturbing optical and acoustic observation passes.
- **Embodied Cognition & Learning** — strict sensory-isolated agents (`BlanketScope`) and reversible integer automatic differentiation (`ParAD`) lowered directly to Wasm SIMD and WebGPU.
- **Formal Proofs** — Lean 4 proofs of conservation laws, nonnegative inventories, sensory isolation, and compiler lowering equivalence checked before execution.

---

## Four Architectural Bets

| Pillar | What Wrela Does Differently | Why It Matters |
| :--- | :--- | :--- |
| **1. Zero-Float, `0-LSB` Reality** | Every physics kernel, renderer, and learning update uses pure integer / fixed-point arithmetic. Emitted WGSL is statically audited by `naga` for zero floating-point instructions. | Bit-exact determinism across Lean's reference semantics, Wasmtime CPU, Apple Metal, and NVIDIA/AMD Vulkan — enabling exact replay, branching histories, and formal equivalence proofs. |
| **2. Lean 4 Verified Compiler & Laws** | [352 Lean 4 modules](spec/) elaborate `.Wrela` worlds, check conservation laws and nonnegative bounds, prove `BlanketScope` agent isolation, and lower one IR to both Wasm SIMD and WGSL. | Invariants like mass/energy conservation and *"an occluded agent cannot observe hidden state"* are machine-checked properties of the world, not hopeful unit tests. |
| **3. Embodied, Isolated Minds (`BlanketScope` + `ParAD`)** | Residents have strict private state boundaries proved in Lean and learn through lived physical perception (vision, acoustics, manipulation) using integer reverse-mode sensitivities verified across CPU and GPU. | Eliminates telepathy, privileged evaluator leaks, and offline shortcutting; forces intelligence to emerge inside the same physical laws as the rest of the world. |
| **4. History & Discrimination Proofs** | Every optimization, cache, and observation boundary is governed by two formal obligations: sufficient history (`O(x) = O(y) => E(x) = E(y)`) and faithful discrimination (`C(x) != C(y) => O(x) != O(y)`). | Prevents vacuous proofs, blind tests, and silent approximations — see [History](docs/WRELA_HISTORY.md) and [Discrimination](docs/WRELA_DISCRIMINATION.md). |

---

## What a `.Wrela` Program Looks Like

Worlds declare typed index domains, state fields, multi-rate clocks, locality-bounded dynamics, conservation laws, and read-only probes. Here is the complete [`cartridges/examples/Transfer.Wrela`](cartridges/examples/Transfer.Wrela):

```rust
// Directed edges visit each neighboring pair twice. Move one unit to the
// right and two units of dye to the left. The clock counter is independent.
world Transfer {
  index Cell = fin(5);
  index Edge = neighbors(Cell, radius: 1);
  field heat[Cell] : i32 = 20;
  field dye[Cell] : i32 = 10;
  field age[Cell] : i32 = 0;
  clock fast = @1x;

  dynamics flow @fast (locality: 1, rewind: landauer) {
    for (u, v): Edge { flux heat[u -> v] = if u < v { 1 } else { 0 }; }
  }
  dynamics counterflow @fast (locality: 1, rewind: landauer) {
    for (u, v): Edge { flux dye[u -> v] = if v < u { 2 } else { 0 }; }
  }
  dynamics count @fast (locality: 0, rewind: landauer) {
    for c: Cell { shear age[c] += 1; }
  }

  law closed { reduce(+, 0, for c: Cell => heat[c]) == 100; }
  law dye_closed { reduce(+, 0, for c: Cell => dye[c]) == 50; }
  probe variation { reduce(+, 0, for c: Cell => heat[c] * heat[c]); }
}
```

On this cartridge:
- `wrela prove --v2 --require-all` discharges both `closed` and `dye_closed` statically in Lean 4.
- `wrela run --ticks 3 --verify hardware` executes the world across Lean's reference evaluator, compiled `ParIR`, decoded Wasm, Wasmtime, and WebGPU, verifying `0-LSB` equality at every committed tick while confirming `variation` moves from `2,000` to `2,002` (distinguishing real transport from a no-op).

The same language scales up to [`cartridges/showcase/NorthlightLiving.Wrela`](cartridges/showcase/NorthlightLiving.Wrela), which fuses a 3D study (32-piece physical chess with zero hardcoded move engine, 3D library shelves, stone acoustic alcove) with an 8×8 outdoor Fold Valley watershed, 16 conserved metallurgy/craft/kiln sites, and 3 `Body21` embodied residents under `BlanketScope` — with **10/10 statically proved nonnegative integer conservation laws** (`water`, `soil`, `carbon`, `iron`, `ceramic_si`, `kiln_thermal`, `chess_pieces`, and `energy`) in `10,044 B` of GPU SRAM.

---

## First-Principles Pure-Integer Optics

Every displayed frame in Wrela comes from a checked, read-only, non-perturbing `.Wrela` observation pass — no Unity, Unreal, or floating-point shader hacks.

<p align="center">
  <img src="docs/images/northlight_terrace.jpg" alt="Fold Valley river and old-growth forest viewed from Northlight terrace, rendered in pure integer arithmetic" width="100%" />
</p>
<p align="center">
  <sub>
    <b>Fold Valley Terrace View</b> — pure-integer <code>WBVH2</code> micro-geometry, <code>512×512</code> <code>WPBR1</code> material maps, soft-penumbra shadows, multi-bounce global illumination, and refractive water over submerged cobbles — bit-exact (<code>0-LSB</code>) across backends.
  </sub>
</p>

---

## Architecture

```mermaid
flowchart LR
    SRC[".Wrela World Source\n(physics, laws, agents, optics)"]
    subgraph LEAN["Lean 4 Verified Compiler & Oracle (spec/)"]
        ELAB["WrelaLang\nElaboration & Reference Eval"]
        IR["WrelaIR\nWordRegion · ParIR · ParAD"]
        PROOF["WrelaVerify\nLaws · BlanketScope · History"]
        BACK["WrelaBackends\nWasm SIMD · WGSL · SRAM"]
        ELAB --> IR --> PROOF
        IR --> BACK
    end
    subgraph RUST["Rust Host & Verification Runtime (crates/)"]
        WASM["wrela-host\nWasmtime CPU"]
        GPU["wrela-gpu\nwgpu Metal / Vulkan + naga 0-float audit"]
        WEB["wrela-web\nBrowser WebGPU / Wasm Loader"]
        CLI["wrela-cli\nrun · prove · watch · inspect · dialogue"]
    end
    SRC --> ELAB
    BACK --> WASM
    BACK --> GPU
    BACK --> WEB
    WASM --> CLI
    GPU --> CLI
    PROOF --> CLI
```

### Repository Layout

| Directory | Contents | Scale |
| :--- | :--- | :--- |
| [`spec/`](spec/) | Lean 4.36 verified compiler, IR (`WordRegion`, `ParIR`, `ScalarIR`), Wasm/WGSL codegen, conservation & `BlanketScope` isolation proofs, and axiom audit (`check-axioms.sh`). | 352 `.lean` files |
| [`crates/`](crates/) | 9-crate Rust workspace: [`wrela-cli`](crates/wrela-cli), [`wrela-host`](crates/wrela-host) (Wasmtime), [`wrela-gpu`](crates/wrela-gpu) (WebGPU + zero-float `naga` audit), [`wrela-abi`](crates/wrela-abi), [`wrela-exec`](crates/wrela-exec), [`wrela-tune`](crates/wrela-tune) (`egg` e-graph auto-tuner), [`wrela-flash`](crates/wrela-flash), [`wrela-ivc`](crates/wrela-ivc), [`wrela-web`](crates/wrela-web). | 223 `.rs` files |
| [`cartridges/`](cartridges/) | `.Wrela` worlds, standard library modules (`std/`), benchmarks (`bench_v2/`), minimal examples (`examples/`), witnesses (`witness/`), and showcases (`showcase/`). | 152 `.Wrela` files |
| [`docs/`](docs/) | Frontier implementation plan, semantic contracts, resource model, architecture checks, execution record, and verification backlog. | 28 spec & report docs |
| [`scripts/`](scripts/) | Verification matrix (`check-v2.sh`), watch-latency tests, browser WebGPU runners (`v2_northlight.py`), and architecture checks. | Automation & gates |

---

## Quick Start

### Prerequisites

- **Lean 4** matching [`spec/lean-toolchain`](spec/lean-toolchain) (`leanprover/lean4:v4.36.0`, installed via [`elan`](https://github.com/leanprover/elan))
- **Rust** (stable toolchain with Cargo)
- **Optional:** a WebGPU-capable GPU (Apple Metal, Vulkan, or DX12) for `--verify hardware` / `--verify tiled` checks, and Python 3 for verification scripts

### Build the Compiler & CLI

```sh
# 1. Build the Lean 4 verified compiler & proof oracle
(cd spec && lake build)

# 2. Build the Rust host & CLI
cargo build --locked -p wrela-cli
```

*(If Cargo dependencies are already cached locally, you can pass `--offline`.)*

### Verify & Run Your First World

```sh
# Type-check and elaborate a world
target/debug/wrela check cartridges/examples/Transfer.Wrela

# Statically prove all conservation laws in Lean 4
target/debug/wrela prove cartridges/examples/Transfer.Wrela --v2 --require-all

# Run 3 ticks and verify 0-LSB parity across Lean reference, ParIR, and Wasm
target/debug/wrela run cartridges/examples/Transfer.Wrela --ticks 3 --verify wasm

# Verify bit-exact parity on real CPU (Wasmtime) + GPU (Metal / Vulkan)
target/debug/wrela run cartridges/examples/Transfer.Wrela --ticks 3 --verify hardware

# Verify reversible integer automatic differentiation across Wasmtime and GPU
target/debug/wrela inspect cartridges/bench_v2/rev_ad_fit.Wrela --stage ad --ticks 1000 --verify hardware

# Inspect BlanketScope sensory isolation proofs on an embodied multi-agent world
target/debug/wrela inspect cartridges/showcase/EmbodiedWorld.Wrela --stage isolation

# Prove all 10 conservation laws on the unified NorthlightLiving world
target/debug/wrela prove cartridges/showcase/NorthlightLiving.Wrela --v2 --require-all --require-integer
```

### Live Edit-Verify Loop & Browser Preview

```sh
# Keep the Lean oracle and GPU warm; re-verify on every save
target/debug/wrela watch cartridges/examples/Transfer.Wrela --verify hardware

# Launch the interactive Northlight & Fold Valley WebGPU browser preview (http://127.0.0.1:8041/)
python3 -B scripts/v2_northlight.py --width 1024 --height 576
```

### Full Verification Suites

```sh
scripts/check-v2.sh          # Lean build, axiom audit, CLI smoke tests, focused regressions
scripts/check-v2.sh all      # Full serial workspace suite and generated word programs
scripts/check-v2.sh matrix   # Strict 12-workload 6-path hardware readiness matrix
```

<details>
<summary><b>CLI Subcommand &amp; Evidence Reference</b></summary>

| Command | What a Passing Result Establishes |
| :--- | :--- |
| `wrela check <world.Wrela>` | World elaborated cleanly in Lean 4. |
| `wrela prove --v2 --require-all` | At least one law exists and every declared law has a machine-checked proof in Lean 4. |
| `wrela prove --require-integer` | Nonnegative, unwrapped integer inventory proof for conservation laws. |
| `wrela inspect --stage isolation` | Lists sensor, private, and intent spans and checks `BlanketScope` private-history isolation proofs. |
| `wrela inspect --stage sight --against <other>` | Checks scanout schedules, optical aperture, and equal private histories under hidden-geometry controls. |
| `wrela inspect --stage ad --ticks N --verify hardware` | Compares scalar Wasmtime, optimized Wasmtime, and GPU reverse-mode integer sensitivities against the rational reference. |
| `wrela inspect --stage wasm \| wgsl \| sram` | Reports emitted backend metadata and SRAM footprint (pass `--out FILE` to write artifacts). |
| `wrela run --verify par \| wasm \| hardware \| tiled` | Bit-exact (`0-LSB`) execution parity across Lean reference, ParIR, decoded Wasm, Wasmtime, WebGPU, and 2-step SRAM tiled GPU dispatch. |
| `wrela watch <world.Wrela> [--verify ...]` | Streams one JSON verdict per save with warm Lean oracle and GPU pipeline reuse. |

</details>

---

## Development Branches & Honest Status

### Branching

- **`main`** — curated snapshots synced periodically for clean checkout, inspection, and reproduction.
- **`gemini-moonshot`** — our long-running active frontier development branch where daily compiler, optics, embodied-mind, and unified-world work lands continuously before being synced back to `main`.

### Epistemic Status (What Works Today vs. Open Frontier Milestones)

Wrela enforces strict scientific accounting: **completion is the conjunction of AC1–AC10**, and no local benchmark or visual milestone is ever presented as full acceptance.

| Area | Current Status | Details & Primary Evidence |
| :--- | :--- | :--- |
| **Pure-Integer Verified Compiler (`Lean 4` → `Wasm` + `WGSL`)** | **Working & Actively Audited** | Compiles `.Wrela` worlds to bit-exact (`0-LSB`) Wasm SIMD, WGSL, and 2-step SRAM shaders with zero-float `naga` audit, static conservation/integer proofs, and `check-axioms.sh`. |
| **Sensory Isolation (`BlanketScope`) & Reversible Integer `ParAD`** | **Working & Tested** | Lean-proved private-history non-interference on accepted subsets (`EmbodiedWorld`, `NorthlightLiving`) and hardware-verified integer reverse-mode sensitivities (`rev_ad_fit`). |
| **First-Principles Pure-Integer Optics (`Northlight`)** | **Working & Iterating** | `1920×1080` `0-LSB` pure-integer path tracing over explicit `WBVH2` + `512×512` `WPBR1` materials with interactive WebGPU browser walk (`v2_northlight.py`). |
| **Unified World (`NorthlightLiving.Wrela`)** | **Working Prototype** | 10/10 statically proved conservation laws fusing Study chess/library, Fold Valley watershed, metallurgy/kiln craft sites, and 3 `Body21` residents in `10,044 B` SRAM. |
| **Embodied Fluency, Full Planetary Scale, Century-in-a-Minute & AC1–AC10** | **Open Research Frontier** | Active work on 4-clock GPU circadian sleep, lifelong 4-tier Benna-Fusi cascade synapses, multi-draft listener clarity, Earth-scale coupled physics, official ARC-AGI-3 embodiment, and independent validation. |

See [`docs/WRELA_FRONTIER_WORLD_REPORT.md`](docs/WRELA_FRONTIER_WORLD_REPORT.md) and [`docs/WRELA_FRONTIER_VERIFICATION_BACKLOG.md`](docs/WRELA_FRONTIER_VERIFICATION_BACKLOG.md) for the live, unvarnished ledger of passing checks, negative controls, and open obligations.

---

## Further Reading

- [**Foundational Philosophy & Agent Charter**](AGENTS.md) — Wrela's first-principles design ethos and anti-shortcut rules.
- [**Frontier World Implementation Plan**](docs/WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md) — Full AC1–AC10 specification and phase architecture.
- [**History Proofs**](docs/WRELA_HISTORY.md) & [**Discrimination**](docs/WRELA_DISCRIMINATION.md) — Formal methodology for connecting execution routes to observers and catching blind tests.
- [**Architecture & Change Checks**](docs/WRELA_ARCHITECTURE.md) & [**V2 Verification Coverage**](docs/V2_VERIFICATION.md) — Compiler architecture, proof boundaries, and known limits.
- [**Frontier Resource Model**](docs/WRELA_FRONTIER_RESOURCE_MODEL.md) — Memory, compute, Shannon/R2 accounting, and century-in-a-minute targets.

---

## License

Licensed under the [MIT License](LICENSE).
