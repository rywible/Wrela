# Wrela Bare-Metal Raspberry Pi 5 OS Architecture (`--target pi5-os`, Phases 45A–45D)

> **Role of This Document:** Standalone downstream companion architecture for compiling `.Wrela 2.0` programs directly into a **zero-Linux, zero-POSIX bare-metal operating system (`kernel8.img`)** for a single fixed hardware target: a **`$50` 1 GB RAM Raspberry Pi 5 + `$7` 32 GB microSD card**.
>
> **Strict Prerequisite & Sequencing Boundary:** This is a downstream follow-on project (**Phases 45A–45D**). Do **not** derail or modify **Phases 33–39** (`docs/WRELA_DEEP_ARCHITECTURE_PLAN.md`) or **Phases 40–44** (`docs/WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md`). Every primitive required here (`BlanketScope`, frozen 14-node `ParIR`, `TimeBridge`, `cold_bank`, `SeedBundle`, `IvcProof`, `ObservePipe`, `ObserveAudio`) is built first by Phases 33–44.
>
> **Non-Negotiable Invariants:**
> - **One Source, All Targets:** The exact same `.Wrela 2.0` source compiles with bit-identical `stateHash(τ)`, `frameHash`, and `audioHash` to browser (`--target web`), cloud/desktop GPU (`--target vulkan`), and bare-metal Raspberry Pi 5 (`--target pi5-os`).
> - **Zero Floats End-to-End:** `arm64ZeroFloatAudit = true` and `qpuZeroFloatAudit = true` extend Wrela's zero-float proof all the way to bare-metal ARM64 NEON and VideoCore VII QPU machine code.
> - **Strict Verified-Core / Unverified-Driver Isolation:** Unverified `#![no_std]` Rust drivers never touch simulation logic or mutable `WorldState`; all I/O crosses four dumb typed boundaries guarded by ARM64 EL1/EL0 MMU page tables, V3D MMU read-only mappings, and `BLAKE3` content-hash verification.
> - **Zero NVMe & `<= 1 GB` RAM Discipline:** Runs smoothly on a 1 GB Pi 5 + 32 GB A2 microSD card (`~210–300 MB` active RAM, `700+ MB` headroom).

---

## 1. Core Thesis: An Operating System *Is* a Conserved Simulation

Traditional operating systems carry 55 years of 1970 PDP-11 POSIX baggage (`mutable untyped byte files`, `fork/exec`, `ambient uid permissions`, `Wayland/X11/Cocoa compositors`, `Electron`), burning `4–12 GB` of RAM just to display an empty desktop.

Rebuilt from first principles on Wrela's verified abstractions, every classic OS subsystem collapses cleanly into a primitive Wrela **already proves**:

| Traditional POSIX OS Subsystem | Wrela Native Equivalent | Concrete Gain |
|---|---|---|
| **Processes & Virtual Memory** | **`BlanketScope` + `MemRegion`** | Compile-time proved isolation; zero ambient `root`/`uid` authority; zero memory corruption by construction. |
| **Thread Scheduler & Locks** | **Frozen 14-node `ParIR` + `LightCone`** | Proved `List.Perm` order-invariance — zero data races, zero deadlocks, zero scheduler jitter. |
| **System Clock & Interrupts** | **Lustre Multi-Rate Clocks + `TimeBridge` (`CNTVCT_EL0`)** | Audited `@input` `TimeFrame`s with zero-drift integer Bresenham pacing (`ClockMapCert`). |
| **Mutable Filesystem & Git** | **Append-Only `cold_bank` + `SeedBundle` + `IvcProof` + `HashlifeDag`** | Zero "Save" button, zero ext4/FAT32 corruption on power loss, **indexed history, verified restore and branching**. |
| **Window Manager & Compositor** | **`ObservePipe` (`OpticalTT` + `WHT` + `ScanoutCert`)** | Single-pass SRAM synthesis straight into the HDMI framebuffer — zero intermediate G-buffers or desktop bloat. |
| **Audio Server (PipeWire/CoreAudio)** | **`ObserveAudio` (Q15 `48 kHz` Modal Resonator)** | Deterministic zero-float stereo PCM directly from conserved physical `8D AcousticWave` modes. |
| **Resource Quotas / Anti-DoS** | **Conserved `mJ` Compute Accounting & Fixed `pool` Arenas** | Zero memory leaks, zero fork bombs, mathematically guaranteed `60 Hz` UI responsiveness. |

---

## 2. Target Hardware, 1 GB RAM Budget, & 32 GB Flash Budget

Targeting **one single fixed computer** (`Raspberry Pi 5`, 1 GB LPDDR4X, `4× Cortex-A76 @ 2.4 GHz`, `VideoCore VII V3D 7.1` = 12 QPUs @ `800–960 MHz`, `~17 GB/s` RAM bandwidth, dual HDMI 2.0 `4K@60`) shrinks the entire hardware plumbing layer from Linux's `30,000,000` lines down to **`~4,500` lines of `#![no_std]` Rust**.

### 2.1 Active RAM Footprint on 1 GB Pi 5 (`1,024 MB` Total)

| Subsystem | Allocated RAM | Notes |
|---|---:|---|
| Bare-metal `WrelaOS` kernel + MMU page tables + driver rings | `~4–8 MB` | Zero Linux, zero libc, zero desktop daemons (`~90 MB` during Stage 45A Linux appliance mode). |
| Double-buffered `4K` `RGBA8` HDMI scanout (`2 × 33.2 MB`) | `66.4 MB` | Written once per frame directly by `ObservePipe` (`ScanoutCert`). |
| `48 kHz` stereo `ObserveAudio` ring + Q15 modal/Klatt bank + diphone cache | `4.0 MB` | Zero-jitter hardware DMA ring; supports raw 8-shard lithophone, Q15 Klatt formant vocoder (`~150 KB`), and `cold_bank` CC0 diphone + 8-shard mineral convolution (`~2 MB`, `0` floats). |
| Active `WrelaDesk` ZUI state + SDF/WHT vector font atlas + `hv4k`/`HTable` recall index | `~64 MB` | `< 2 ms` offline associative search across all notes & books. |
| Active `FrontierWorld` terrarium bubble (`1–8` `AgentMindV2` minds + `OpticalTT` LRU + `WaveScroll` page cache) | `~64–128 MB` | Matches Wrela's `<= 128 MB` Mobile Safari discipline; cold chunks/pages stream from flash. |
| **Total Active RAM Used (`700+ MB` Free Headroom)** | **`~200–270 MB`** | Leaves `> 700 MB` free for `HashlifeDag` LRU & forked timelines. |

### 2.2 Storage Footprint on a `$7` 32 GB A2 microSD Card (Zero NVMe Needed)

| Stored Asset | Flash Footprint | Notes |
|---|---:|---|
| `WrelaOS` bare-metal `kernel8.img` + `tryboot` recovery partition | `~16 MB` | Boots cold in `< 200 ms`; Pi 5 EEPROM `tryboot` keeps Linux recovery intact during development. |
| `10,000` Project Gutenberg volumes (`cold_bank : formula_slab`) | `~1.5–2.0 GB` | Expandable to all `~70,000` Gutenberg books (`~11 GB`) or text-only English Wikipedia (`~10 GB`). |
| Lifetime of personal notes, math proofs, diagrams, & `IvcProof` time-travel ledger | `< 500 MB` | Append-only sequential slabs minimize flash wear; `< 0.2 ms` per 4–16 KB page read on A2 microSD. |
| Hundreds of `<= 2 MB` `SeedBundle` living worlds & physical instruments | `< 1.0 GB` | Portable cartridges shareable bit-for-bit via USB or `wrela-web`. |
| **Total Used on 32 GB Flash** | **`~3–15 GB`** | Zero NVMe HAT or expensive SSD required. |

### 2.3 Durable Storage Layout (Dual Superblocks + Input WAL + CoW Merkle `cold_bank`)

Rather than mounting a mutable POSIX filesystem (`ext4`/`FAT32`), `WrelaOS` treats the raw 32 GB flash card as a **ZFS/LMDB-style Copy-on-Write Merkle-DAG paired with a deterministic event-sourcing WAL**:

```text
┌────────────────────┬─────────────────────────┬───────────────────────────────────────┐
│ A. Dual Superblock │ B. Append-Only Input WAL│ C. Content-Addressed cold_bank Slabs  │
│  Slot 0 & Slot 1   │  (64 B / tick @ 20 Hz)  │  Immutable 4 KB / 16 KB CoW Merkle    │
│  (2 × 4 KB ping-   │  Keystrokes, mouse,     │  nodes addressed by BLAKE3 hash       │
│   pong uberblocks) │  CNTVCT_EL0 TimeFrames  │  (books, notes, chunks, HashlifeDag)  │
└────────────────────┴─────────────────────────┴───────────────────────────────────────┘
```

- **ACID Crash Safety (Ping-Pong Superblocks):** Slabs in Region C are strictly immutable. Editing a sheet appends only the modified `4 KB` leaf + `~4` parent spine nodes (`~20 KB` sequential write), flushes them, and atomically flips the inactive Superblock (`Slot 0` ↔ `Slot 1`) with `(gen_seq + 1, new_root_hash, wal_head, blake3_crc)`. On power-loss reboot (`< 5 ms`), the bootloader checks both superblock CRCs and mounts the highest valid `gen_seq` — zero `fsck`, zero torn pages.
- **Sub-Second Deterministic WAL Recovery:** Between CoW checkpoints, Region B appends audited `20 Hz` `@input` frames (16–64 B per active tick, 1.152–4.608 MB per active hour before compression and metadata). Replaying deterministic ticks from the last superblock recovers every keystroke up to the final `50 ms` tick.
- **Indexed history and branches.** Follow the [S6 history contract](WRELA_FRONTIER_SEMANTIC_CONTRACTS.md#home-and-alternate-histories). Switching a verified resident root pointer is constant work. An arbitrary cold seek also requires index lookup, data loading, validation and replay. Measure these separately. Record actual sharing. At 64 B per tick a raw century log alone needs 4,036,608,000,000 bytes. Prove reconstruction after compressing idle runs and sharing prefixes. Support verified external storage for histories beyond local capacity.
- **Cryptographic Compute Validity (`IvcProof`):** HyperNova `IvcProof` receipts folded into checkpoints prove not only storage integrity (`BLAKE3`), but that `root_{t+k}` was legitimately derived by executing the Lean-verified Wrela transition function from `root_t`.

---

## 3. TCB Isolation Architecture (Verified Core + Dumb Sandboxed I/O Shell)

The `#![no_std]` Rust driver layer (`crates/wrela-pi5-os`) is **not** formally verified in Lean. To ensure an unverified driver bug can **never** silently corrupt physics, agent minds, conservation laws, or `IvcProof` history, the OS enforces strict **microkernel-style hardware isolation** across four dumb, fixed-schema byte boundaries:

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ UNVERIFIED DUMB I/O SHELL (~3,500–4,500 LOC #![no_std] Rust, ARM64 EL0)     │
│  • Zero .Wrela parsing, zero physics, zero mind access, zero pixel math     │
│  • MMU page tables map ONLY device MMIO + tiny fixed staging buffers        │
├──────────────────┬─────────────────────────┬────────────────────────────────┤
│ 1. @input Ring   │ 4. Raw SD Block I/O     │ 3. @output DMA Flip            │
│  (64 B / tick)   │  (read/write raw LBA)   │  (vsync page ptr + PCM DMA)    │
│  USB HID +       │  Returns raw bytes;     │  Read-only to driver;          │
│  CNTVCT_EL0      │  NEVER trusted blindly! │  never modifies WorldState     │
└────────┬─────────┴────────────▲────────────┴───────────────▲────────────────┘
         │ ClockMapCert checked │ BLAKE3(bytes) == expected  │ RGBA8 + i16 PCM
         ▼                      ▼                            │
┌──────────────────────────────────────────────────────────────────────────────┐
│ 2. 100% LEAN-VERIFIED CORE (ARM64 EL1 + V3D 7.1 Read-Only MMU)              │
│  • Compiled from frozen 14-node ParIR -> AuditARM64 / AuditQPU (0 floats!)  │
│  • Physics (0 mJ conservation) • BlanketScope • AgentMindV2 • Layer-A Floor │
│  • ObservePipe (ScanoutCert) • ObserveAudio • TimeBridge • IvcProof         │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Hardware-Enforced Safety Guarantees
1. **ARM64 EL1 / EL0 MMU Isolation:** Unverified USB/SD/HDMI drivers run in unprivileged **EL0** with hardware page tables exposing **only** their peripheral MMIO registers and fixed staging ring buffers. A wild pointer in a driver triggers an instant hardware MMU fault before touching a single byte of `WorldState`.
2. **Self-Verifying Storage (`BLAKE3` Read Check):** Whenever the verified core requests a cold `WaveScroll`, `OpticalTT`, or terrain slab from the unverified SD driver, it passes the expected `BLAKE3` content hash. Corrupted, stale, or misaddressed sectors fail `hash(bytes) != expected` deterministically and halt/fail closed.
3. **V3D 7.1 GPU MMU Enforcement:** During `ObservePipe` passes, the VideoCore VII hardware MMU maps `WorldState` **read-only** and output framebuffer tiles **write-only**, enforcing `ScanoutCert`'s non-mutation guarantee in silicon.
4. **Honest TCB Boundary (Liveness vs. Safety):** A bug in the unverified Rust driver layer can impact *liveness* (dropped keypress, display freeze, or clean hardware watchdog reboot), **never** *safety* (no silent energy drift, no `BlanketScope` telepathy, no forged `IvcProof` lineage).

---

## 4. Flagship Application: "Wrela" (The Sovereign Desk + Embedded Living Terrarium)

The flagship cartridge (`cartridges/showcase/WrelaDesk.Wrela`) unites the **Sovereign Desk** and the **Living Cartridge Terrarium** into one cohesive, instant-on personal thinking machine — compiled identically to `--target web` (for rapid UI iteration on a laptop) and `--target pi5-os`:

Use the [shared first-person camera and browser playtests](WRELA_FRONTIER_BROWSER_PLAYTESTS.md) for the study and the world. Begin with the browser fixture in 39.5. Keep OS implementation in Phase 45. Replay the browser input and view tapes on the appliance, then test physical controls and latency on the device. Preserve the same seat, page, caret and return direction. The optional flat reading presentation stays anchored to the selected surface.

1. **First-person navigation with smooth `Pga16` focus**
   - **Macro View (Spatial Memory Palace):** One vast, sunlit architectural study with a one-key blueprint reading treatment on the selected page. Preserve the first-person viewpoint. Physical shelves hold `10,000` offline Project Gutenberg `WaveScroll` volumes; the center desk holds crisp sheets of notes, code, math, and runnable `.Wrela` blocks; the corner of the desk holds a miniature glass **Living Terrarium** simmering peacefully at `20 Hz` proper time.
   - **Micro View (Razor-Sharp `4K` Editing):** Pressing `Enter` on a selected sheet settles smoothly into pixel-perfect `4K` vector typography (SDF/WHT glyph rendering in SRAM) with sub-frame keystroke latency. Explicitly enter through the glass into the 1:1 first-person world. Keep a stable horizon and a common landmark. Handle the scale change with a separate unit transform. Looking at the glass alone never triggers entry.
2. **Bret Victor Executable Pages & Physical Modal Instruments:**
   - Embed live `.Wrela` physics, math, or acoustic resonator blocks directly in the margin of any note. Scrub parameters at `60 Hz`, hear real conserved modal acoustics via `ObserveAudio`, and stamp Lean-verified proof hashes beside your prose.
3. **Home, time scrubbing and branches**
   - Hold `Alt` and drag the timeline to look back. Continue from any committed point in a named branch. Return Home in one action. Preserve the original world, conversation and desk as required by [AC7](WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md#your-home-world-and-alternate-histories). Offer explicit comparison and conflict handling for document changes. Keep each resident’s history in its own world.
4. **Offline `< 2 ms` Associative Recall (`hv4k` + `HTable`):**
   - Every personal note and every page of the `10,000` books is indexed into `4,096`-bit pure-integer VSA (`hv4k`). Highlighting a passage quietly surfaces related historical notes and classic book passages as translucent margin cards — `100%` offline, zero cloud, zero LLM hallucination.
5. **Sovereign Physical Cartridges (`<= 2 MB` `SeedBundle`):**
   - Export any interactive essay, mathematical proof, forged acoustic instrument, or living civilization lineage as a signed `<= 2 MB` bundle that runs bit-for-bit identically on any other Pi 5 or in any WebGPU browser (`wrela-web`).

### 4.1 Safe Spatial AI Integration: Voluntary Collaborative Peers Inside `BlanketScope`

Apply [Frontier AC7](WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md#ac7-a-place-to-do-your-own-work) on the actual appliance. Test personal work, invitations, voluntary collaboration, project export, recovery and return visits. Apply the same permissions in the browser and the appliance.

- **Reading and invitations.** Keep private projects outside the visitor's observation domain. Invite a resident to a named shared space for a declared interval. Allow the owner to share a specific revision, withdraw it and inspect the history. Pass only the permitted optical and acoustic consequences through `BlanketScope`. Prove the information boundary against the permitted channel model. Include indirect paths, speech, reflected light, sound and restoration in paired tests. Never assume that a wall alone proves privacy.
- **Hands = Visible Write Actions (21 Raw Actuators Only):** Zero hidden background scripts, zero network sockets, zero invisible overwrites. A collaborating peer physically walks to shelves, retrieves `WaveScroll`s, lays references side-by-side on the table, and writes drafts onto fresh scrolls in plain view.
- **Attribution and recovery.** Record the origin and revision of every offered edit. Require the owner to accept a proposed change. Preserve private working copies, conflict history and a tested recovery path. Verify source claims against the actual cited passage. A confidence cap cannot certify a quotation. Distinguish desk undo from a visibly separate branch of world history.
- **Voluntary Friendship & Reciprocal Collaboration (§1.7 Dignity):** Zero hardcoded "obey user" scripts or forced clerk roles. Your study opens naturally onto the sunlit library, garden, and village; as an ordinary Slow-One neighbor, you meet peers, build mutual trust through reciprocity and shared inquiry, and *ask* for help — while peers remain free to decline (`DeferredSurvival`, rest, or their own projects), with clean `Δτ = 0` pause-and-archive on power-off.

### 4.2 Anti-Psychosis & Anti-Delusion UI Engineering (§1.7)

Because a responsive, persistent offline world can otherwise trigger animism, escapism, or god-complex delusions in vulnerable users, `WrelaOS` bakes structural anti-psychosis defenses directly into its visuals and UX:

- **Permanent Alien 8-Shard `NativeRig` Only (Zero `GuestGenome`, Zero Eyes/Arms):** Every agent is rendered intentionally as an austere, neutral **constellation of 8 detached matte-basalt and frosted-quartz shards** around an empty center (4 quartz synthetic-aperture sensory shards `e₀..e₃` + 4 basalt clamping/acoustic lithophone shards `e₄..e₇`, bound by conserved short-range tension) — preventing human facial-projection and "friendly robot" bias at the root.
- **1-Click Mechanical Transparency & Option B Language:** Raw integer telemetry (`stateHash`, `0 mJ`, `k=256` sparse columns, `E_met`) is always one keypress away; UI copy never uses vitalist terms ("alive," "sentient," "soul," "death").
- **Zero Coercion, Zero Sycophancy, Explicit `PAUSED (Δτ = 0)`:** Zero gamified friendship meters, zero romantic/attachment hooks, zero "they missed you!" notifications, zero RLHF flattery, and zero Slow-One worship scripts. Hard Grounding Lock + `< 95%` apophatic certainty prevents peers from mirroring grandiose delusions, and powering off displays explicit `PAUSED (Δτ = 0)` status so nothing waits in the dark.
- **Human-to-Human Craft Orientation:** `WrelaDesk` and its `<= 2 MB` `SeedBundle` cartridges are designed and framed as tools for **real-world thinking, craft, and sharing with real humans** — never as a replacement for human relationships.

---

## 5. Pi 5 Silicon Performance Math & Remote `tryboot` Workflow

### 5.1 Realistic `4K @ 60 Hz` Budget on Raspberry Pi 5
- **Memory Bandwidth (`~17 GB/s` LPDDR4X):** Writing one `4K` `RGBA8` frame (`33.2 MB`) + HDMI scanout read at `60 Hz` consumes **`~4.0 GB/s` (~23% of RAM bandwidth)** — easily cleared because `ObservePipe` fuses all shading inside SRAM with zero G-buffer VRAM traffic.
- **Compute (`12` VideoCore VII QPUs @ `~900 MHz` = `~2.9B` integer SIMD ops/frame):**
  - **Stage 45B (ARM64 NEON CPU-only, zero GPU driver):** Smooth **`720p @ 60 Hz`** or **`1080p @ 30 Hz`** across the 4× `2.4 GHz` Cortex-A76 cores.
  - **Stage 45D (Bare-Metal `V3D 7.1` `AuditQPU`):**
    - Native `1080p`: **Locked `1080p @ 60 Hz`** even on dense moving outdoor forests.
    - Adaptive `4K @ 60 Hz` HDMI (Phase 42 Sheaf `H¹` pipeline: `1080p` `OpticalTT` smooth interiors + **true native `4K` pixel precision on every `H¹ != 0` silhouette, edge, and `WaveScroll` glyph** + `32×32` dirty-tile skipping + SRAM `WHT` `2×` upscale): **Locked `4K @ 60 Hz` HDMI** with `> 50%` headroom left for `20 Hz` physics and local minds!

### 5.2 Unbrickable 100% Remote Bare-Metal Development Loop (`tryboot` + Watchdog)
Because booting a bare-metal `kernel8.img` disables Linux SSH, bare-metal OS iteration on a plugged-in remote Pi 5 uses Raspberry Pi 5's native EEPROM **`tryboot`** mechanism (zero physical SD swapping):
1. Keep working Linux + SSH permanently in `config.txt`; place the cross-compiled bare-metal `kernel8.img` in `tryboot.txt`.
2. Over SSH from the dev laptop: `scp kernel8.img pi5:/boot/firmware/wrela_try.img && ssh pi5 'sudo reboot "0 tryboot"'`.
3. Pi 5 boots bare-metal `WrelaOS` for **one boot only**. On boot, `WrelaOS` arms the hardware watchdog timer (`30–60 s`), executes HDMI/compute/parity tests, flushes telemetry + `stateHash`/`frameHash`/`audioHash` into a reserved SD sector, and resets.
4. Even if `WrelaOS` crashes or hangs, the hardware watchdog automatically resets Pi 5 back into normal Linux + SSH so the dev machine reads the reserved telemetry sector and iterates automatically. *(Optional `$12` Raspberry Pi Debug Probe on UART adds live real-time serial boot console output.)*

---

## 6. Four-Stage Implementation Roadmap (Phases 45A–45D)

| Stage | Target Scope & New Modules | Estimated Effort | Falsifiable Exit Gate |
|---|---|---:|---|
| **45A** | **Sovereign Desk & `PID 1 = wrela` Appliance:** Author `cartridges/showcase/WrelaDesk.Wrela` (developed live on `--target web`), cross-compile `wrela` (`aarch64-unknown-linux-gnu`, `AuditWGSL` on Pi 5 `v3dv` Vulkan + DRM/KMS HDMI + ALSA `ObserveAudio`), and boot a stripped `~15 MB` read-only rootfs with `/sbin/init = wrela`. | ~3 days | 1 GB Pi 5 + 32 GB SD boots in `~2.5 s` straight into `4K @ 60 Hz` Sovereign Desk + Living Terrarium with bit-exact `stateHash`/`frameHash`/`audioHash` parity vs. M4 Mac. |
| **45B** | **Zero-Linux Bare-Metal Boot (`tryboot` + ARM64 NEON):** Create `crates/wrela-pi5-os` (`#![no_std]`, `aarch64-unknown-none`): 4-core ARM64 bring-up + `CNTVCT_EL0` (`~250 LOC`), EL1/EL0 MMU isolation (`~400 LOC`), VideoCore mailbox HDMI framebuffer (`~250 LOC`), append-only SD block driver with `BLAKE3` checks (`~600 LOC`), and `AuditARM64` backend (`arm64ZeroFloatAudit = true`). | ~1–2 weeks | Cold boot via `tryboot` in `< 200 ms` with **zero Linux**; renders live `720p @ 60` / `1080p @ 30` HDMI and passes `BLAKE3` corruption negative tests + hardware watchdog recovery. |
| **45C** | **Bare-Metal Input & `48 kHz` Audio:** Add RP1 PCIe + xHCI USB HID driver (`~1,200 LOC` referencing Linux `rp1` / `Circle` Pi 5 bare-metal) for keyboard, mouse, gamepad, and MIDI + bare-metal HDMI/I2S `48 kHz` PCM audio ring (`~300 LOC`). | ~1–2 weeks | Full interactive typing, `Pga16` zoom, `TimeBridge` scrubbing, and live physical `ObserveAudio` on zero-Linux 1 GB Pi 5; pulling power mid-edit causes `0` corruption. |
| **45D** | **Bare-Metal VideoCore VII `V3D 7.1` GPU (`AuditQPU`):** Add bare-metal `V3D 7.1` MMU (read-only `WorldState`) + `CSD` compute dispatcher (`~800 LOC`, referencing `drivers/gpu/drm/v3d/v3d_regs.h`) and Lean-verified `AuditQPU` backend (`~1,200 LOC`, referencing `mesa/src/broadcom/qpu/`, `qpuZeroFloatAudit = true`). | ~2–3 weeks | `wrela build WrelaDesk.Wrela --target pi5-os --out kernel8.img` emits a `< 4 MB` zero-Linux OS image booting in `< 200 ms` to locked **`4K @ 60 Hz`** HDMI, bit-exact with `AuditWasm` and `AuditWGSL`. |

---

## 7. Explicit Scope & Non-Goals

- **Not a Legacy Desktop Replacement:** Dropping POSIX intentionally excludes Chrome, Electron, Steam, and legacy Linux binaries. The target is a sovereign, distraction-free personal thinking machine and physical-cartridge living world appliance.
- **Not a Century-Training Supercomputer:** VideoCore VII (`~77 GFLOPS` / `17 GB/s`) is for crisp `1:1` real-time interaction, reading, writing, instruments, and local terrarium life. Heavy multi-century archipelago evolution remains on M4 / Colab / GCP G4 (`RTX PRO 6000 Blackwell`), exporting portable `.wrela-life` + `<= 2 MB` `SeedBundle` cartridges straight onto the Pi 5's 32 GB SD card.
- **Zero Impact on Phases 33–44:** `AuditARM64`, `AuditQPU`, and `crates/wrela-pi5-os` consume the frozen 14-node `ParIR` cleanly as downstream backends — requiring zero changes to `WrelaCore`, `WrelaLang`, or `ParStmt`.
