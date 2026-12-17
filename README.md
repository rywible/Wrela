# Wrela

**A Lean 4–verified, pure-integer world language, WebAssembly/WebGPU compiler, and deterministic simulation engine for embodied intelligence.**

[MIT License](LICENSE) · [Lean `v4.36.0`](spec/lean-toolchain) · [Rust (`9` crates)](Cargo.toml) · [Verification Coverage](docs/V2_VERIFICATION.md)

<p align="center">
  <img src="docs/images/northlight_desk.jpg" alt="Northlight Study overlooking Fold Valley, rendered by Wrela's pure-integer path tracer" width="100%" />
</p>
<p align="center">
  <sub>
    <b>Northlight Study &amp; Fold Valley</b> — rendered by a checked <code>.Wrela</code> path-tracing program (<a href="cartridges/bench_v2/northlight_pt_slice.Wrela"><code>northlight_pt_slice.Wrela</code></a>) using pure integer arithmetic (zero floats in the emitted shader, audited by <code>naga</code>) and baked CC0 geometry/material packs. Verified bit-for-bit identical (<code>0-LSB</code>) between Apple M4 Metal and Wasmtime CPU.
  </sub>
</p>

---

## What Is Wrela?

Wrela is an open-source research language, formally checked compiler, and deterministic runtime built around one hard question:

> **Can one formally verified, float-free, physically coupled world host initially untrained embodied agents that perceive, learn, converse, play, and make discoveries through their own senses — while rendering its own reality from first-principles optics?**

Most simulation and AI stacks glue together separate, unverified pieces: a floating-point game engine, approximate physics, external LLM APIs, and offline training scripts. Wrela takes a different approach. Its architecture is designed so that **physics, rendering, and embodied learning are authored in one declarative language (`.Wrela`), checked by Lean 4, and compiled to bit-exact WebAssembly and WebGPU**:

- **Conserved physics & ecology** — hydrology, soil, botany, thermodynamics, metallurgy, and physical 3D study artifacts written as clocked integer dynamics with explicit conservation laws.
- **Read-only optics & acoustics** — checked observation passes that render images and deliver sensory packets without mutating the underlying world state.
- **Sensory-isolated agents & integer learning** — agents separated from hidden world state by Lean-checked boundaries (`BlanketScope`) and trained via reversible integer automatic differentiation (`ParAD`).
- **Machine-checked invariants** — Lean 4 proves conservation laws, nonnegative integer inventories, and private-state isolation on accepted source programs before execution.

> **Proof boundary & TCB-only Rust lock:** Lean 4 proves source-level laws, stability, and isolation on accepted subsets (`0` `sorry`, `0` custom axioms); emitted Wasm/WGSL are differentially verified `0-LSB` across backends; end-to-end emitted-bytecode refinement is open. All simulation, optics, and embodied minds live in checked `.Wrela`; `crates/` is locked to the irreducible host TCB via a file-level allowlist enforced by [`scripts/v2_architecture.py`](scripts/v2_architecture.py).

---

## Four Core Ideas

### 1. Pure-Integer, Bit-Exact Execution (Zero Floats)
Floating-point arithmetic varies subtly across compilers, SIMD units, and GPU drivers, making exact replay and formal proofs brittle. Every `.Wrela` world uses fixed-point integer arithmetic instead, and every emitted WebGPU (WGSL) shader is statically audited by `naga` to reject any floating-point type or instruction. The goal is **bit-for-bit identical (`0-LSB`) execution** across Lean's reference interpreter, Wasmtime CPU, Apple Metal, and Vulkan.

### 2. Machine-Checked Laws & Sensory Isolation in Lean 4
Before a world runs, the Lean 4 compiler (`spec/`, 352 `.lean` files) checks typed domains, clocks, and laws:
- **Conservation & nonnegativity**: proves that quantities like heat, water, carbon, iron, or energy stay conserved and nonnegative across every tick and intermediate transfer.
- **Sensory isolation (`BlanketScope`)**: proves on accepted source subsets that an agent's private memory depends *only* on its declared sensory inputs — preventing hidden world state from leaking into an occluded agent.
- **Honest proof boundary**: Lean currently proves source laws, isolation properties, IR/schedule transformations, and observer theorems (`check-axioms.sh` audits the proof tree against standard Lean axioms). Full end-to-end equivalence proofs for emitted Wasm/WGSL shaders remain an open obligation and are backed today by multi-backend bit-exact execution checks and mutation tests.

### 3. Reversible Integer Differentiation (`ParAD`)
To support learning directly inside deterministic integer worlds, Wrela implements reversible integer shear reconstruction and reverse-mode automatic differentiation (`ParAD`). On supported worlds (such as [`rev_ad_fit.Wrela`](cartridges/bench_v2/rev_ad_fit.Wrela)), scalar Wasmtime, optimized Wasmtime, and GPU reverse passes are verified against a rational reference at every step.

### 4. History & Discrimination (Anti-Vacuity Testing)
It is easy to write formal proofs or benchmarks that pass vacuously (for example, a conservation law that passes because nothing ever moved). Wrela pairs every optimization and observation boundary with two checks documented in [History](docs/WRELA_HISTORY.md) and [Discrimination](docs/WRELA_DISCRIMINATION.md):
- **Sufficiency**: two states that look identical to an observer must behave identically where required (`O(x) = O(y) => E(x) = E(y)`).
- **Discrimination**: if a real fault or hidden change is injected, the verifier must actually detect it (`C(x) != C(y) => O(x) != O(y)`).

---

## What a `.Wrela` Program Looks Like

A `.Wrela` file declares finite index domains, typed integer fields, clocks, locality-bounded transitions, conservation laws, and read-only probes. Here is the complete [`cartridges/examples/Transfer.Wrela`](cartridges/examples/Transfer.Wrela):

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

When you check and run this 24-line world:
- `wrela prove --v2 --require-all` statically proves in Lean 4 that `closed` (`sum(heat) == 100`) and `dye_closed` (`sum(dye) == 50`) hold on every tick from initialization.
- `wrela run --ticks 3 --verify hardware` executes the world across five independent paths — Lean's typed evaluator, compiled parallel IR (`ParIR`), decoded Wasm, Wasmtime CPU, and your GPU — confirming bit-exact agreement at every tick while `variation` changes from `2,000` (tick 0) → `2,002` (tick 1) → `2,018` (tick 3), proving real transport occurred.

The same language also expresses much larger connected worlds. [`cartridges/showcase/NorthlightLiving.Wrela`](cartridges/showcase/NorthlightLiving.Wrela) combines a 3D study (a 32-piece physical chess board with no hardcoded move engine, 3D library shelves, and a stone acoustic alcove), an 8×8 outdoor Fold Valley watershed, 16 conserved metallurgy/kiln/craft sites, and 3 embodied residents under `BlanketScope`. Lean statically proves all **10/10 nonnegative integer conservation laws** (`water_closed`, `sheet_moisture_closed`, `soil_closed`, `carbon_closed`, `iron_closed`, `ceramic_si_closed`, `kiln_thermal_closed`, `chess_pieces_closed`, `human_energy_closed`, and `residents_energy_closed`), compiling to a 2-step tiled GPU shader using `10,044 B` of workgroup SRAM.

---

## Pure-Integer Optics

Wrela renders views through read-only `.Wrela` observation passes rather than an external game engine.

<p align="center">
  <img src="docs/images/northlight_terrace.jpg" alt="Fold Valley river and old-growth forest viewed from Northlight terrace, rendered in pure integer arithmetic" width="100%" />
</p>
<p align="center">
  <sub>
    <b>Fold Valley Terrace View</b> — rendered by <a href="cartridges/bench_v2/northlight_pt_slice.Wrela"><code>northlight_pt_slice.Wrela</code></a> using integer BVH micro-geometry (<code>WBVH2</code>), <code>512×512</code> integer material maps (<code>WPBR1</code>), soft-penumbra shadows, multi-bounce indirect lighting, and refractive water over submerged stones. Bit-exact (<code>0-LSB</code>) between Apple M4 Metal and Wasmtime CPU.
  </sub>
</p>

> **Reproducibility note:** The interactive WebGPU browser watershed preview (`scripts/v2_northlight.py`, `1024×576`) runs directly from this repository with no extra downloads. The higher-detail `1920×1080` path-traced stills above additionally use optional locally baked binary asset packs (`.wrela-assets/northlight_v10.{wbvh2,wpbr1}`, derived from CC0 Poly Haven scans/textures and gitignored to keep repository size small). That `1920×1080` path tracer currently runs in a few seconds per frame on Apple M4; real-time 60 FPS optimization and cross-architecture Vulkan parity for the latest `v10b` revision are still in progress.

---

## Architecture

```mermaid
flowchart LR
    SRC[".Wrela Source\n(physics, laws, agents, optics)"]
    subgraph LEAN["Lean 4 Compiler & Proof Checker (spec/)"]
        ELAB["WrelaLang\nType-checking & Reference Semantics"]
        IR["WrelaIR\nWordRegion · ParIR · ParAD"]
        PROOF["WrelaVerify\nLaws · BlanketScope · History"]
        BACK["WrelaBackends\nWasm SIMD · WGSL · Tiled SRAM"]
        ELAB --> IR --> PROOF
        IR --> BACK
    end
    subgraph RUST["Rust Runtime & Verification CLI (crates/)"]
        WASM["wrela-host\nWasmtime CPU"]
        GPU["wrela-gpu\nwgpu Metal / Vulkan + naga 0-float audit"]
        WEB["wrela-web\nBrowser WebGPU / Wasm Loader"]
        CLI["wrela-cli\ncheck · prove · run · watch · inspect"]
    end
    SRC --> ELAB
    BACK --> WASM
    BACK --> GPU
    BACK --> WEB
    WASM --> CLI
    GPU --> CLI
    PROOF --> CLI
```

### Repository Map

| Path | What Lives Here | Size |
| :--- | :--- | :--- |
| [`spec/`](spec/) | Lean 4.36 compiler, intermediate representations (`WordRegion`, `ParIR`, `ScalarIR`), Wasm & WGSL code generators, conservation/`BlanketScope`/history proofs, and axiom audit script (`check-axioms.sh`). | 352 `.lean` files |
| [`crates/`](crates/) | 9-crate Rust workspace: [`wrela-cli`](crates/wrela-cli) (CLI & test suites), [`wrela-host`](crates/wrela-host) (Wasmtime runtime), [`wrela-gpu`](crates/wrela-gpu) (WebGPU host & zero-float `naga` auditor), [`wrela-abi`](crates/wrela-abi), [`wrela-exec`](crates/wrela-exec), [`wrela-tune`](crates/wrela-tune) (`egg` e-graph auto-tuner), [`wrela-flash`](crates/wrela-flash), [`wrela-ivc`](crates/wrela-ivc), [`wrela-web`](crates/wrela-web). | 223 `.rs` files |
| [`cartridges/`](cartridges/) | Authored `.Wrela` worlds, reusable standard library modules (`std/`), minimal examples (`examples/`), benchmarks (`bench_v2/`), witnesses (`witness/`), and showcases (`showcase/`). | 152 `.Wrela` files |
| [`docs/`](docs/) | Frontier implementation plan, semantic contracts, resource model, verification coverage, execution record, and verification backlog. | 28 Markdown docs |
| [`scripts/`](scripts/) | Verification matrix (`check-v2.sh`), edit-latency benchmarks, browser WebGPU preview (`v2_northlight.py`), and architecture/mutation checks. | Automation & checks |

---

## Quick Start

### Prerequisites

- **Lean 4** matching [`spec/lean-toolchain`](spec/lean-toolchain) (`leanprover/lean4:v4.36.0`, managed via [`elan`](https://github.com/leanprover/elan))
- **Rust** (stable toolchain with Cargo)
- **Optional:** a WebGPU-capable GPU (Apple Metal, Vulkan, or DX12) for `--verify hardware` / `--verify tiled`, plus Python 3 for helper scripts

### 1. Build the Lean Compiler and Rust CLI

```sh
# Build the Lean 4 compiler & proof oracle
(cd spec && lake build)

# Build the Rust CLI (add --offline if Cargo deps are already cached)
cargo build --locked -p wrela-cli
```

#### Try the local Northlight session (CPU)

From the same checkout, start a local visitor with three initially untrained residents:

```sh
target/debug/wrela dialogue --world northlight-living --bind 127.0.0.1:8787 \
  --oracle spec/.lake/build/bin/wrela-oracle --alcove-observer --repl
```

Type `/say` followed by your own words. The terminal reports what you spent
and what reached you. Use `/frame desk.bmp` to save a new image at your
actual position, or `/quit` to leave. See the [Alcove controls](docs/NORTHLIGHT_ALCOVE_LOCAL.md)
for movement, private replay and peer speech. Silence or repetitive bytes
are normal at cold start. This is a bounded, live acoustic and optical test,
not the separate Fold Valley browser preview or evidence of fluent language.

### 2. Check, Prove, and Run Worlds

```sh
# Elaborate and type-check a world
target/debug/wrela check cartridges/examples/Transfer.Wrela

# Statically prove all declared conservation laws in Lean 4
target/debug/wrela prove cartridges/examples/Transfer.Wrela --v2 --require-all

# Run 3 ticks and verify bit-exact parity across Lean reference, ParIR, and decoded Wasm
target/debug/wrela run cartridges/examples/Transfer.Wrela --ticks 3 --verify wasm

# Also execute on Wasmtime CPU + your GPU (Metal / Vulkan) and verify 0-LSB equality
target/debug/wrela run cartridges/examples/Transfer.Wrela --ticks 3 --verify hardware

# Verify reversible integer automatic differentiation across Wasmtime and GPU
target/debug/wrela inspect cartridges/bench_v2/rev_ad_fit.Wrela --stage ad --ticks 100 --verify hardware

# Inspect BlanketScope sensory isolation proofs on an embodied multi-agent world
target/debug/wrela inspect cartridges/showcase/EmbodiedWorld.Wrela --stage isolation

# Prove all 10 nonnegative integer conservation laws on NorthlightLiving
target/debug/wrela prove cartridges/showcase/NorthlightLiving.Wrela --v2 --require-all
# (Or enforce an explicit integer ledger proof on a specific named law:)
target/debug/wrela prove cartridges/showcase/NorthlightLiving.Wrela --require-integer water_closed
```

### 3. Live Edit-Verify Loop & Browser Preview

```sh
# Keep the Lean oracle and GPU pipeline warm; re-verify on every save
target/debug/wrela watch cartridges/examples/Transfer.Wrela --verify hardware

# Launch the interactive Northlight & Fold Valley WebGPU preview (http://127.0.0.1:8041/)
python3 -B scripts/v2_northlight.py --width 1024 --height 576
```

### 4. Verification Suites

```sh
scripts/check-v2.sh          # Lean build, axiom audit, CLI smoke tests, focused regressions
scripts/check-v2.sh all      # Full serial workspace suite and generated word programs
scripts/check-v2.sh matrix   # Strict 12-workload multi-path hardware readiness matrix
```

<details>
<summary><b>CLI Subcommand Reference</b></summary>

| Command | What a Passing Result Establishes |
| :--- | :--- |
| `wrela check <world.Wrela>` | World parsed and elaborated cleanly in Lean 4. |
| `wrela prove --v2 --require-all` | At least one law exists and every declared law has a Lean-checked proof. |
| `wrela prove --require-integer <LAW>` | Requires a nonnegative, unwrapped integer inventory proof for `<LAW>` (implies `--v2 --require-all`). |
| `wrela inspect --stage isolation` | Reports sensor, private, and intent fields and checks `BlanketScope` private-history isolation. |
| `wrela inspect --stage sight --against <OTHER>` | Checks fixed-view scanout schedules, optical aperture, and equal private histories under hidden-geometry controls. |
| `wrela inspect --stage ad --ticks N --verify hardware` | Compares scalar Wasmtime, optimized Wasmtime, and GPU reverse-mode integer sensitivities against the rational reference. |
| `wrela inspect --stage wasm \| wgsl \| sram` | Reports emitted backend metadata and workgroup SRAM footprint (pass `--out FILE` to emit bytes). |
| `wrela run --verify par \| wasm \| hardware \| tiled` | Verifies bit-exact (`0-LSB`) execution across Lean reference, ParIR, decoded Wasm, Wasmtime, WebGPU, and 2-step tiled SRAM GPU dispatch. |
| `wrela watch <world.Wrela> [--verify ...]` | Streams one JSON verdict per file save while keeping the Lean worker and GPU device warm. |

</details>

---

## Branches & Honest Project Status

### Branching

- **`main`** — curated snapshots synced periodically for clean checkout, inspection, and reproduction.
- **`gemini-moonshot`** — our long-running active frontier development branch where ongoing compiler, optics, embodied-mind, and unified-world work lands before being synced to `main`.

### What Works Today vs. What Is Still Open

Wrela treats its long-term goal as a strict conjunction of ten acceptance criteria (**AC1–AC10** in the [implementation plan](docs/WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md)): no local demo or passing subset counts as completion.

| Area | Status Today | What Is Actually Demonstrated & What Remains Open |
| :--- | :--- | :--- |
| **Pure-Integer Compiler (`Lean 4` → `Wasm` + `WGSL`)** | **Working; proof closure ongoing** | Compiles `.Wrela` worlds to Wasm SIMD, WGSL, and 2-step tiled SRAM shaders with `naga` zero-float auditing, Lean conservation/nonnegativity proofs, and axiom auditing (`check-axioms.sh`). Cross-arch `0-LSB` parity (Metal, Vulkan, Wasmtime) is demonstrated on core suites. **Open:** full formal refinement proofs for emitted Wasm/WGSL shaders and final frozen-pin independent audit. |
| **Sensory Isolation (`BlanketScope`) & Integer `ParAD`** | **Working on accepted subsets** | Lean proves private-history isolation on accepted source subsets (`EmbodiedWorld`, `NorthlightLiving`) with leak-injection negative controls; integer reverse-mode `ParAD` matches rational references across Wasmtime and GPU (`rev_ad_fit`, plus cross-arch GPU trainer tests). **Open:** emitted shader noninterference proofs and full neural-mind graduation into `.Wrela`. |
| **Pure-Integer Optics (`Northlight`)** | **Working vertical slice** | Interactive WebGPU browser watershed preview (`scripts/v2_northlight.py`) plus `1920×1080` pure-integer path-traced stills (`northlight_pt_slice.Wrela`, `0-LSB` Apple M4 Metal == Wasmtime with optional CC0 asset packs). **Open:** real-time 60 FPS path tracing, Vulkan re-verification of `v10b`, and broader planetary scenes. |
| **Unified Living World (`NorthlightLiving.Wrela`)** | **Working prototype** | Fuses 3D study chess/library, 8×8 Fold Valley watershed, 16 conserved craft/metallurgy sites, and 3 `Body21` residents with 10/10 statically proved nonnegative conservation laws in `10,044 B` GPU SRAM (`0-LSB` Wasmtime == Vulkan). **Open:** scaling to larger basins and live interactive visual/mind coupling. |
| **Fluent Embodied Minds, Planetary Scale, Speed & AC1–AC10** | **Open research frontier** | Active work on 4-clock GPU circadian sleep, lifelong 4-tier integer cascade synapses, multi-draft listener clarity, Earth-scale coupled physics, official ARC-AGI-3 embodiment, century-in-a-minute acceleration, retiring remaining Rust scaffolds, and independent external validation. |

For the complete, unvarnished engineering record — including counterexamples, failed runs, binary hashes, and open obligations — see [`docs/WRELA_FRONTIER_WORLD_REPORT.md`](docs/WRELA_FRONTIER_WORLD_REPORT.md) and [`docs/WRELA_FRONTIER_VERIFICATION_BACKLOG.md`](docs/WRELA_FRONTIER_VERIFICATION_BACKLOG.md).

---

## Further Reading

- [**Foundational Philosophy & Agent Charter**](AGENTS.md) — First-principles design charter and anti-shortcut engineering rules.
- [**Frontier World Implementation Plan**](docs/WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md) — Full AC1–AC10 specification and phase roadmap.
- [**History Proofs**](docs/WRELA_HISTORY.md) & [**Discrimination**](docs/WRELA_DISCRIMINATION.md) — How Wrela proves observation sufficiency and catches blind tests.
- [**Architecture & Change Checks**](docs/WRELA_ARCHITECTURE.md) & [**V2 Verification Coverage**](docs/V2_VERIFICATION.md) — Compiler pipeline, proof boundaries, and known limits.
- [**Frontier Resource Model**](docs/WRELA_FRONTIER_RESOURCE_MODEL.md) — Memory, compute, Shannon/R2 accounting, and century-in-a-minute targets.

---

## License

Licensed under the [MIT License](LICENSE).
