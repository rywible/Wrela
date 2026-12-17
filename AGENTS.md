# Wrela — Foundational Philosophy & Agent Charter

## What Wrela Is Trying to Be

Wrela is not a game demo, a chatbot wrapper, or a benchmark harness. It is **one verified, living, Earth-sized planet and spatial operating system** where you can live, work, play, and make real discoveries alongside initially untrained embodied minds that have lives, memories, and projects of their own.

At the center stands **Northlight** — a modern glass-walled study in Fold Valley that opens straight onto a physically coupled planet with real Solar System geometry, weather, oceans, erosion, and ecology. From your desk, you should be able to watch a storm cross the river, invite an alien resident inside, disagree about a book, lose a game of chess, work on a real scientific problem together, and follow them home to see an instrument or discovery they built that teaches humanity something new.

The animating scientific question is simple and unforgiving: **Can an initially untrained population discover and teach physical and mathematical principles through their own senses, pass them on through artifacts across generations, and build something new to humanity — inside one unified world fast enough to run a century in under a minute?** Completion is the **strict conjunction of AC1–AC10** (Trustworthy Foundation, General Intelligence in One Body / official 100% ARC-AGI-3, A Planet That Feels Real, Peers Worth Knowing, A Discovery New to Humanity, A Civilization That Advances, A New Operating System, A Century in a Minute, One Connected Experience, and Independent Validation). No impressive demo or single benchmark win ever buys out another requirement — and every phase authorizes improving Wrela itself whenever the world exposes a limit.

---

## Core Engineering Principles

### 1. Always Do Things "the Wrela Way" — Think From First Principles, Not Conventional Habits
Every time you hit a hard wall in Wrela, your default engineering reflexes — trained on standard LLMs, PyTorch loops, and traditional game engines — will whisper a familiar shortcut. **Treat that reflex as a warning sign.** Pause, trace the problem back to its physical or mathematical root, ask what Wrela's own architecture makes possible, and improve Wrela itself when the world exposes a real limit.

> **The 3-Question Wrela Litmus Test (run this before designing any fix):**
> 1. *Am I fixing the underlying physical/mathematical cause and representation, or painting over a symptom?*
> 2. *Does this work natively inside checked `.Wrela` + `BlanketScope` + lifelong timescales, or am I borrowing a disembodied/finite-horizon ML or game-engine crutch?*
> 3. *What is the dumbest rival baseline that could fake this result, and what actual pixels or unscripted alien outputs will I inspect to try to falsify myself?*

**A few real examples of this instinct in action** *(these are just illustrations from past mistakes, not an exhaustive list — you will hit brand-new versions of this trap in every subsystem)*:

- **Blurry close-up trees through `32×32` `OpticalTT` and `64×64` textures:** We kept trying to polish shaders on top of a low-rank tensor (~18 cm bins) and tiny textures, and everything stayed muddy. Switching to explicit pure-integer `WBVH2` micro-geometry + `512×512` `WPBR1` + 24-stop path tracing up close (and keeping `OpticalTT` for far-field canopies) broke the ceiling immediately.
  *Teachable moment:* Whenever tuning stops helping, step back and ask whether the representation itself can even hold the detail you're asking of it — in rendering, compression, or cognition.
- **Script-scattered trees and puddle-masking hacks:** Scattering 236 identical vertical trees gave a forest with no ecological history, and subtracting shallow water depth to hide a puddle accidentally drained the river into a dry slab. Simulating centuries of Palubicki competition, mortality, nurse logs, duff, and exact lake-at-rest hydrology fixed the root cause instead.
  *Teachable moment:* Fake surface patches fix one camera angle and break three others. Look one layer deeper for the real physical process that produces the appearance or behavior naturally.
- **Drifting into offline text training, fixed BPE tokenizers, cosine LR schedules, and repetition penalties:** When live language learning was slow and oscillatory (`5.3 → 7.6 bpb` with `"heststst"` loops), the familiar ML reflex was offline corpus pretraining, a static BPE tokenizer, an end-of-life cosine LR schedule, and an ad-hoc repetition penalty. The Wrela solution was zero offline text injection, raw tokenizer-free `0..255` byte streams with surprise-gated chunking, all 4 cortical clocks' sleep `ParAD` compiled onto GPU, lifelong 4-tier Benna-Fusi cascade synapses, and `4–16` paid drafts judged by local listener role-swap clarity.
  *Teachable moment:* Don't smuggle disembodied or finite-run ML conveniences into a lifelong embodied mind. Ask how a mind meant to live for centuries solves that problem intrinsically, and accelerate the living world on GPU instead of bypassing life.
- **Task-specific sidecar modules and narrow primitives:** Bolting Rust mini-worlds, a separate `72-D` search policy head, and grid-flavored ops (`ScalarClampMax(2)`) beside `AgentMindV2` made benchmarks look better until a 1-counter `CooldownTimer(16)` rival beat our model on Split H. Unifying Loop A and Loop B directly inside `AgentMindV2` over ~20 domain-agnostic `CoreOp`s closed the gap honestly.
  *Teachable moment:* If a capability only works because of a special-purpose primitive or sidecar hack, *you* solved the task — the alien didn't. Always ask whether the same mechanism transfers untouched to an unrelated domain.

You will encounter completely different versions of these traps in planetary weather, audio, compilers, multi-agent society, and fabrication. Don't look for your exact problem in the list above — **use the same habit of mind**: question the conventional shortcut, find the deeper cause, and build the clean Wrela-native solution.

### 2. One Verified Pure-Integer Reality — Zero Floats, Zero Sidecars, Permanent TCB-Only Rust Lock
Every physical law, biological process, optical observation, neural architecture, forward pass, backward/adjoint pass, optimizer/Benna-Fusi update, sampling/role-swap decoder, cognitive search (`KBank`/`MCTS`/`Loop A`/`Loop B`), dialogue/world simulation, and prop placement must be authored **solely in checked `.Wrela`**, backed by Lean 4 proofs, and lowered to bit-exact `0-LSB` pure-integer Wasm32/WGSL across Apple Metal, AMD/NVIDIA Vulkan, and CPU. Never reach for floats, PyTorch/CUDA trainers, external LLMs, hardcoded chess/game engines, or hardcoded dialogue templates.

**Permanent TCB-Only Rust Lock (enforced in CI by `scripts/v2_architecture.py`):** Adding ANY non-TCB Rust code anywhere in `crates/` is strictly forbidden. The ONLY Rust permitted in `crates/` is the irreducible host TCB on the CI allowlist: (1) generic `Wasmtime` + generic `wgpu` compute/viewport runner executing `.wasm`/`.wgsl` emitted 1:1 by `wrela-oracle` / `ParADCode.lean` (zero model-specific, mind-specific, or shader-specific math), and (2) `wrela-oracle` IPC, CLI parsing, pure binary file/checkpoint I/O (`WMIND04`, `WBVH2`, `WPBR1`, PNG), HTTP/WebSocket viewport serving, and build-time offline data/asset binary packing (`wrela mine` / corpus slab / universal asset catalog packing). Any `.rs` file outside the TCB allowlist or any hand-written neural/physics/world/WGSL code in `crates/` MUST fail CI immediately.

### 3. Embodied First-Principles Minds — Zero Offline Text Injection, Zero Telepathy, Zero Anthropomorphism
Residents are born tabula rasa (at most a zero-text physics `SsmJepaPrior`) inside strict `BlanketScope` isolation: zero telepathy, zero mind-peeking, zero offline text injection, zero hardcoded dialogue scripts. Every word, chess rule, book page, and concept enters strictly through lived physical perception (inverse-square acoustics, dual-LOS pointing, walking to physical `ShelfBrick`s, physical experiments, and peer Socratic contradictions).

**Canonical Resident Morphology (`NativeRig`, strictly non-anthropomorphic):** Residents are NEVER bipedal humanoids, stick people, faces, circular cyclops eyes, or bilateral robot arms. Every resident is rendered strictly as the canonical **8-shard `NativeRig`** hovering around an **empty center**: **4 translucent frosted-quartz sensory plates** (shifting relative spacing with `optical_zoom` and orienting with `gaze`/`pitch`) and **4 dark chiseled matte-basalt manipulator/lithophone shards** (hovering cleanly above ground/water, converging physically onto craft targets such as forged steel on an anvil or an open `WaveScroll`, and subtly vibrating with `vocal_chord_8d`).

### 4. Physical Beauty from Simulated History & First-Principles Optics — Zero Dioramas, Zero Renderer Silos
Every displayed pixel must come from a checked, read-only, non-perturbing Wrela observation pass (`0-LSB` across backends), decoupled from the canonical `20 Hz` world tick via `TimeBridge` and `Pga16` interpolation for `60–240 Hz` responsiveness. Never settle for flat CG, uniform props, blurry textures, or uninspected shaders — inspect every render with your own eyes.

**Strict Anti-Diorama & Single-Observer Rules:**
- **No single-angle diorama tuning:** NEVER hardcode prop/craft coordinates to match a hero camera composition, NEVER add `"face camera"` yaw overrides, and NEVER carve camera-lane foliage cutouts (e.g., `clears_v8b_cameras_xz`). Every craft structure, resident, felled tree, weir, and biome prop must be instantiated dynamically from committed `@snapshot` world state (`NorthlightLiving.Wrela` / planetary chunk ecology) using a world-wide reusable `WBVH2` + `WPBR1` asset catalog so walking anywhere in the valley or building on any ridge renders with identical fidelity.
- **No renderer silos:** Keep the live interactive walkable viewport (`browser_walk.Wrela`) and path-traced stills unified on ONE shared checked-`.Wrela` `WBVH2` + `WPBR1` + `CinemaFilm` observation kernel so every physical/material upgrade improves the entire walkable world automatically.
- **Adversarial multi-angle gates:** Every visual milestone must inspect unseen angles alongside hero views — reverse hillside looking back at Northlight, deep forest interior away from the river, rear/side close-up of a dynamically placed craft site, and an arbitrary second valley location.

### 5. Adversarial Scientific Honesty & Disciplined Compute
Never celebrate a metric until you have tried to break it. Always run blind/occluded controls (`Stone-Wall`, `Empty-Room`, `Untrained`, `0%` echo), simpler rival baselines, and strict Shannon/R2 accounting (never conflate virtual generated positions with independently learned degrees of freedom). Inspect actual rendered images and actual unscripted alien outputs honestly: if a still looks wrong or an alien babbles, say so bluntly and fix the root cause. Keep all official held-out evaluations (`Zone 15`, `ARC-AGI-3`, blind `W6`) hermetically sealed. Protect local RAM with build gates, verify `0-LSB` parity and monotonic learning locally *before* provisioning cloud GPUs, checkpoint continuously on Spot hardware, and delete cloud VMs immediately when bursts end so zero budget burns idle.

---

## Canonical References & Acceptance Bar

Read and reference these Frontier documents as your primary learning tool, architectural specification, and acceptance bar:

- [`docs/WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md`](docs/WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md) — full AC1–AC10 specification, phase architecture, and first-principles engineering bar.
- [`docs/WRELA_FRONTIER_RESOURCE_MODEL.md`](docs/WRELA_FRONTIER_RESOURCE_MODEL.md) — strict Shannon/R2 accounting, compute/memory budgets, and R9 century-in-a-minute targets.
- [`docs/WRELA_FRONTIER_WORLD_REPORT.md`](docs/WRELA_FRONTIER_WORLD_REPORT.md) & [`docs/WRELA_FRONTIER_VERIFICATION_BACKLOG.md`](docs/WRELA_FRONTIER_VERIFICATION_BACKLOG.md) — live verified state, honest open boundaries, and quarantine/graduation ledger.
