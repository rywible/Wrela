# Frontier resource model

[Implementation plan](WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md) · [Semantics](WRELA_FRONTIER_SEMANTIC_CONTRACTS.md) · [Experiments](WRELA_FRONTIER_EXPERIMENT_PROTOCOLS.md) · [Grand challenge](WRELA_FRONTIER_GRAND_CHALLENGE.md) · [Browser playtests](WRELA_FRONTIER_BROWSER_PLAYTESTS.md) · [World scale](WRELA_FRONTIER_WORLD_SCALE.md) · [Compiler handoff](WRELA_FRONTIER_COMPILER_READINESS.md) · [Planetary physics](WRELA_FRONTIER_PLANETARY_PHYSICS.md)

Use this document for capacity calculations, benchmark design and acceptance. The numbers below are derived requirements or targets. Hardware qualification needs traces from the stated device. Use decimal MB and GB for product budgets, binary KiB and MiB for allocations. Report exact bytes.

Start with [R9](#r9-one-century-in-under-one-hour) for the joint target and the local feasibility test. Use R1–R8 to audit the assumptions.

## R1. Measure the workload before choosing a schedule

One committed **world tick** advances the world by 50 ms. A slower clock updates its processes by the interval since their preceding activation under the declared initialization rule. For example, `@deep` is due every 64 ticks, or 3.2 s. Do not apply a 50 ms coefficient once every 3.2 s without conversion. Count one **agent-tick** for each present agent across that tick. Report awake updates, sleeping updates, rendered frames, generation transitions and simultaneous islands separately. A rejected speculative step counts only as work. Never convert aggregate island throughput to the age of one world.

| Horizon, using 365-day years | World ticks | Elapsed at 1 µs/tick | Elapsed at 5 µs/tick |
|---|---:|---:|---:|
| Regression | 100,000 | 0.1 s | 0.5 s |
| Developmental baseline | 1,000,000 | 1 s | 5 s |
| Day | 1,728,000 | 1.728 s | 8.64 s |
| Year | 630,720,000 | 10.512 min | 52.56 min |
| Decade | 6,307,200,000 | 1.752 h | 8.76 h |
| Century | 63,072,000,000 | 17.52 h | 87.6 h |

The elapsed columns assume that rate for **every complete tick**, including validation. They are projections. The 100,000 and 1,000,000 tick runs represent 1 h 23 min 20 s and 13 h 53 min 20 s respectively. A million aggregate agent-ticks at 64 continuously present agents represents only 15,625 world ticks.

Let `N` be the active population, `a` the operations per agent update and `r` the requested pace. For one update per tick, required agent arithmetic is `20r N a` operations/s. Count a scalar add and a scalar multiply separately. Report packed instructions, scalar equivalents and bytes moved separately. Specify how a lookup, quantized decode, activation and routing operation are charged.

| Assumption | Consequence |
|---|---:|
| 64 agents × 64,000,000 operations | 4.096 billion operations/world tick |
| Same at 1× and 100× | 81.92 billion and 8.192 trillion operations/s |
| Same at 5 µs and 1 µs per world tick | 819.2 trillion and 4.096 quadrillion operations/s |
| Same at every tick for a century | 2.58342912 × 10²⁰ operations |

Add physics, memory traffic, search, learning, replay, display and verification. A 64M active-weight count need not mean 64M operations. Count token frequency, layer widths, top-2 dispatch, recurrent work, drafts and dreams from traces. Four equal experts with top-2 routing touch half the expert weights per token. A 16M all-expert model would touch 8M. Demonstrate the 4M target through additional sparsity or a different layout.

### Cost the evidence, too

Use the [E1 sample calculation](WRELA_FRONTIER_EXPERIMENT_PROTOCOLS.md) to plan confirmatory work. In the example with 2,685 independent pairs, one million ticks in each of two arms requires 5.37 billion committed ticks before replication, controls and pilots. At 5 µs per complete tick that is 26,850 device-seconds on a serial single-device schedule. Charge the actual population and model separately for each stage. A short matched probe can test a local mechanism. It cannot substitute for the registered horizon of a long-term claim.

Track logical and executed work independently. If only one in sixteen ticks activates an expensive pass, measure that pass's actual frequency, width, work, resident bytes and synchronization cost. Report both amortized time and the peak on a tick where all clocks coincide. Include detector, trace and receipt costs even during skips.

## R2. Price mutable state

Emit a resource record from the checked layout and schedule. Compare with allocator and device high-water marks. Track host, device, shared physical pages, workgroup storage and disk separately. Count a physically shared page once and report both its physical and logical sizes.

```text
resident = unique immutable pages + mutable private pages + residuals
         + eligibility, optimizer and replay state + activation and AD tape
         + hot world and presentation data + indices, allocator and alignment
         + halo buffers + uncommitted copies + checker and I/O buffers
peak     = max over time of simultaneously resident allocations
```

| Storage, excluding format overhead | One agent | 64 independent agents |
|---|---:|---:|
| 2B weights × 0.375 bits | 93.75 MB | 6 GB |
| 4B weights × 0.375 bits | 187.5 MB | 12 GB |
| 4B weights × 1 bit | 500 MB | 32 GB |
| Four i16 tiers × 64M mutable synapses | 512 MB | 32.768 GB |
| Four i16 tiers × 4B mutable synapses | 32 GB | 2.048 TB |

Use `ceil(P × bits/8)` only as a payload estimate. For example, three bits per eight-weight block permit only eight independent block choices with the decoder and side information fixed. Count the side information needed to represent more. A 128-byte generator can select at most `2^1024` outputs under a fixed deterministic decoder and fixed inputs. Compare usable held-out capacity per stored bit. Include codebooks, scale tables, generator programs, residuals and routing. Give the represented alphabet, quantization error and actual lossless codec size for each advertised bit rate. Count generated coefficient positions separately from independently learned degrees of freedom. Qualify the 100B–1T generated target with a deterministic expansion and measured transfer at equal work. The 256B guild target is an aggregate across agents.

Test sparse mutable overlays backed by immutable generators. Freeze each base page by version. Record exact private changes with copy-on-write. Merge a patch only after proving decoded state equality, or declare the change as a paid learning update. Report occupancy, churn, write amplification, deduplication before and after learning, and the dense crossover. A shared cache must preserve logical access latency.

- `KBank` at 10⁶–10⁸ nodes × 32 B needs 32 MB–3.2 GB **before** indexing. A full 4,096-bit vector per node adds 512 MB–51.2 GB. Benchmark compressed candidate indices plus exact second-stage verification. Include cold reads. Target p95 below 0.5 ms for the pinned retrieval workload.
- Daily, monthly and yearly summaries retained forever require linear storage. A binary merge hierarchy keeps at most one active summary per power-of-two span. Charge the full retained journal separately. Benchmark the 16-hop, 50 µs recall target against retrieval quality, including forgotten or conflicting evidence.
- Cap the library hot set and the memoization cache separately at 128 MB each. Measure the combined peak. Include paging metadata, queues, late reads and compulsory misses.
- A 16³ chunk with one 16-byte inventory and one 4-byte heat store per voxel already needs 81,920 bytes. A second inventory increases this to 147,456 bytes. Use a checked field subset, rolling slices, sparse tiles or smaller subdomains. Include all faces, scratch, masks and double buffers. No complete agent or dense chunk can be assumed resident in one 16 KiB workgroup.

Check the S1 per-address-space limit before building artifacts. If the accepted state must be strictly smaller than 2³⁰ bytes, even 12 GB of fully materialized private weight payload in mutable state would need at least 12 such partitions before other fields. Static assets and cold storage have distinct limits. Report which stores are actually addressable and how reads and writes are certified.

For physically identical pages shared by `M` equal-size replicas, suppose fraction `p` of each replica is common and the rest is private. Ignoring metadata, logical-to-physical ratio is `M / (p + M(1−p))`. Sharing across 16 replicas alone cannot deliver 36×. At 128 replicas, 114× requires at least `(1−1/114)/(1−1/128) ≈ 99.90%` common bytes. Report compression, within-world deduplication and cross-world sharing separately.

## R3. Workgroup and optical budgets

Use 16,384 bytes as the portable workgroup cap. Compute the maximum live overlap, respecting actual layout, alignment and synchronization. Credit reuse only with a lifetime proof. Check emitted bindings, spills, lane count and dispatch barriers on each adapter.

For a radius-`r` stencil in `d` dimensions with an output side `b`, `K` local ticks need a dependency margin `K r` on each side in the full-box schedule. Two full ping-pong arrays of `w` bytes per cell cost `2w(b+2Kr)^d`. For `b=8, K=2, r=1, d=3, w=4` this equals 13,824 bytes before scratch. Test streaming and temporal tiling against the [measured stencil baseline](PHASES_30_32_REPORT.md). The earlier 3D result was about 1.04× over the untiled parallel kernel. Require comparable optimized baselines.

A six-mode tensor train with 32 bins per mode, rank 8 and eight outputs stores `1×32×8 + 5×8×32×8 = 10,496` raw signed bytes. A selected head vector followed by five 8×8 vector products uses `5×8×2 = 80` packed four-lane dot instructions **if** both operands are signed bytes and the device lowers each dot accordingly. Keep the ≤96 contraction target. Include unpacking, reconstruction, interpolation, hierarchy traversal, fallback and output as separate and end-to-end measurements.

For input bound `B` and core bound 127, one output is bounded by `8 × B × 127` before bias. At `B = 127` this is 129,032. Certify each subsequent scale, rounding, bias and range. Without a new bound the estimate cannot be reused. Count residual decode and error propagation after requantization.

| Candidate live allocation | Bytes |
|---|---:|
| Two full 8×32×8 core buffers | 4,096 |
| Two 18×18 planes at one u32 per sample | 2,592 |
| 256 i32 WHT scratch values | 1,024 |
| 256 u32 display table values | 1,024 |
| Prefix and ballot scratch | 1,040 |
| Subtotal | 9,776 |
| Unallocated before additional fields and alignment | 6,608 |

One word per sample cannot carry eight arbitrary i16 values and depth losslessly. Two such 18×18 planes with 16 bytes of coefficients and 4 bytes of depth per sample cost 12,960 bytes alone. The full total becomes 20,144 bytes. Stream coefficient groups, stage depth separately or split the pass. Count rank tables for exact SSM maps too. Two full 8,194-byte maps already exceed the cap by four bytes. S4 bounds a plain long-block list by 964 payload bytes per lane, or 123,392 bytes across 128 lanes. The packed alternative needs 548 bytes per lane including base and count, or 70,144 bytes across 128 lanes. Three packed maps for nine lanes use 14,796 bytes, leaving 1,588 bytes before scratch and alignment. Ten lanes require 16,440 bytes. Prove the live range of inputs, output, prefix buffers and select indices. Short blocks may need a denser encoding.

Compare the serial recurrence, bitset, plain list, packed list and a recompute-on-demand strategy. Report changes per lane, select latency, bytes moved, construction, validation, replay, packing and branch divergence. For one-time build cost `B`, serial cost per use `S` and validated lookup cost `Q`, reuse pays only if `Q < S` and `uses > B/(S−Q)` under additive costs. Apply the same comparison to a cached optical result or spatial jump. Include invalidations and partial prefixes.

#### Price a shadow comparison before claiming a saving

A shadow observation executes the incumbent live. Its extra work is a cost, not an achieved optimization. For the opt-in native selected-reach Scout, use the finished report's `totalScoutGuestFuelCharge` as previously incurred debt for a separate payback projection. It is `nativeColdPreflight.totalGuestFuelCharge` (both cold arms, including any billed reserve) plus `totalProbingGuestFuelCharge` (metered candidates and the full reservation on a trapped attempt). Do not sum those components again. Only `matchedIncumbentGuestFuel` and `matchedCandidateGuestFuel` compare actual qualified live pairs; a divergent or trapped probe may add debt but cannot contribute savings. A refused or incomplete report supplies no paired payback claim.

For a **separate future interval**, compare baseline guest fuel with qualifying substitutions plus fallback and all new probes, including rejects. Let `D` be prior debt plus an upper bound for that interval's additional observation fuel, and let `g > 0` be an independently established lower fuel saving for *each* exact-equivalent substitution in that interval. `WrelaVerify.ResourceEnvelope.scout_payback_of_floor` proves strict payback in this metric when the interval has at least `floor(D / g) + 1` such substitutions. The floor condition does not follow from past sample averages, historical minima, or a cheaper cold pair. Continuing probes can grow `D`; no guaranteed eligible count or positive floor means no guaranteed payback. When all actual costs are available, compare full-arm sums rather than truncating the loss from each slower pair.

In the earlier three-frame native Frontier control, before the paid workshop response, the matched arms were 1,231,342 and 1,220,254 Wasmtime guest fuel. The observed difference was 11,088; Scout charged another 2,998,694 including cold preflight. Even hypothetically crediting all three matched savings once, the difference would be a 2,987,606 guest-fuel loss against never scouting. The actual incumbent run credited **zero** savings. Keep captured/restored bytes, host setup/probe time and device timings separate; none are covered by the guest-fuel theorem. Scout conveys no deployment or execution authority. On the revised `74a7880` source, the [same early control and an additional real workshop-response control](S8_SELECTED_REACH_ROW.md#recheck-with-paid-workshop-feedback) both preserved exact paired state. Their inclusive Scout charges were 3,009,838 and 2,960,886; each measured matched difference was only 11,088 guest fuel, still with zero actual credited savings.


| Human output | Frame deadline | Pixel rate | One full RGBA8 write |
|---|---:|---:|---:|
| 3840×2160 at 120 Hz | 8.333… ms | 0.995328 G/s | 3.981312 GB/s |
| 3840×2160 at 240 Hz | 4.166… ms | 1.990656 G/s | 7.962624 GB/s |
| 7680×4320 at 60 Hz | 16.666… ms | 1.990656 G/s | 7.962624 GB/s |
| 7680×4320 at 120 Hz | 8.333… ms | 3.981312 G/s | 15.925248 GB/s |

These writes exclude reads, copies, sample refinement and scanout. Measure fully dirty native frames and representative coherent views separately. Label source resolution, upscale factor, interpolation, repeated frames, perceptual error, dirty fraction and offscreen present. Include 64 simultaneous 64×64 sensor views at 20 Hz, or 5,242,880 samples/s, and 48 kHz audio in the integrated benchmark. A full 48-byte packet per sample would move 251,658,240 bytes/s before any additional pages. Measure actual tile and packet traffic after fusion. At 20 Hz produce exactly 2,400 stereo sample frames per tick at 1×. Audio production follows the tick or sample clock independently of display callbacks. Repeated observations of one tick must not generate duplicate PCM.

## R4. Throughput, scheduling and release evidence

For each candidate, measure serial work saved against proposal, launch, synchronization, memory, failed work, certification and recovery. Estimate time from the maximum of work divided by calibrated throughput, bytes per tier divided by calibrated bandwidth, and critical-path time. Measurements are forecasts for a new workload. A rigorous time lower bound needs necessary work and transfer lower bounds, valid throughput **upper** bounds and a lower bound on serial latency. Distinguish overlapped from sequential stages. Publish wall time for the whole run.

For serial time share `f` eligible for acceleration, local factor `s` and extra overhead `h` relative to baseline, estimated speedup is `1 / ((1−f) + f/s + h)`. Even infinite local speedup gives at most 20× at 95% eligibility and 100× at 99% with zero overhead. Measure **time share** from the workload. Classify baseline time into disjoint sets. Overlapping optimizations cannot claim the same saved time twice. For disjoint shares use `1 / (Σ_i f_i/s_i + h)` including untouched work at `s_i = 1` and `Σ_i f_i = 1`. Measure the combined schedule directly when overlap changes. Count actual committed ticks, including all failed attempts in elapsed time. Report simulated mJ and measured device joules in separate columns. Divide measured device joules by committed world ticks and multiply by 1,728,000 for joules per simulated day.

Train or tune a host-only selector over measured cost by workload and verification regime. Estimate net savings for a block as serial cost minus expected total candidate cost, including replay on failure. Select only sound strategies. Prefer serial on uncertain savings. Use held-out traces to evaluate the selector against serial, the best fixed policy and an offline best-per-block comparison. Policy changes must leave simulation inputs, charged work and results identical.

For a speculative batch costing `B` before recovery, let `p` be the probability of full acceptance. If failure forces complete replay costing `S` and serial execution also costs `S`, the break-even test is `B < pS`. For partial success measure the joint distribution of committed prefix, verification and replay cost. Estimate total wall time divided by total committed ticks. Averaging per-window speedups biases the result. Include windows with zero progress. Rebuild cache and scheduler state for every comparison. An offline choice per block is a valid ideal comparator only when its choices have compatible incoming state and cost histories.

| Qualification | Required record |
|---|---|
| 39.5 | Versioned hardware, model, content and arithmetic manifests. Predicted peak, work, bytes and dependency depth. |
| 40 | Closed-world pacing and slip distribution, 1,000-year seasonal initialization under 2 s, cold/warm paging, ledger cost. |
| 41 | M4 four-expert, L4 sixteen-expert and G4 128–256-expert profiles by stage. Qualify the four-expert baseline in 41 and scaled runs in 43. Report private state, learning work and useful held-out capability per cost. |
| 42 | M4 Metal. Qualify all four display rates above, exact and bounded modes separately, plus the integrated sensor and audio workload. |
| 43 | Run 64 individuals at the full declared scale. Record sustained throughput, peak allocation, occupancy, restore time, hardware energy and cost per simulated day. |
| 44 | Measure all six schedules on world-only, sleep, habit, newly learning and chaotic social traces. Qualify the 1–5 µs novel-tick range on complete declared workloads. Separate single-world latency from archipelago throughput. |

Use the same seed, tape, hardware, power mode, compiler options and quality profile across comparisons. Record warmup and cold start separately. Publish p50/p95/p99, deadline misses, raw traces and total committed work. Compare whole-run elapsed time, amortized throughput and the latency of one dependency-bound step separately. A batch across independent worlds can improve only the throughput claim unless latency is measured too. For display qualification use three 10-minute steady runs per scene, mode and rate. Check actual presentation timestamps against a pinned rational cadence and declared jitter tolerance. Require p99 processing time within the frame budget, sustained requested output count and no dropped or duplicated scheduled frames. Count unique frame IDs, not pixel changes. Report queue depth and input-to-display latency to expose buffering. Time offscreen rendering separately if the screen cannot present the requested rate. Unavailable hardware or a missed target leaves that claim open.

### First-person latency budget

Run the [B2–B6 browser route](WRELA_FRONTIER_BROWSER_PLAYTESTS.md) in addition to the fixed rendering workload. Record the browser and version, actual refresh, input device, device pixel ratio, resolution, queue depth, cold asset traffic and any adaptive reductions. Label exact, perceptual and fallback paths. Retain the full R3–R4 qualification targets.

Measure four paths separately.

- **Look and local caret.** Target visible response on the next available refresh. As an initial software gate, require p95 event-to-first-changed-frame submission within two display periods, or 33.33 ms at 60 Hz and 16.67 ms at 120 Hz. Use exact periods for comparisons. Submission is a proxy. Report actual motion-to-photon latency separately where instrumented.
- **Physical motion and object use.** Trace event, accepted tick, action consequence and first displayed confirmation. At 1×, reaching the next tick boundary alone can take almost 50 ms. Measure scheduler backlog, simulation and presentation separately. Local feedback must distinguish a pending action from a committed one.
- **Speech.** Report send-to-emission, propagation, first permitted reception, first agent response, playback and transcript timing in world ticks and wall time. Include the distribution of deliberate pauses, refusals and nonresponses. A local send indicator cannot count as a reply.
- **Focus and recovery.** Measure time to legible text, return-pose error, pointer recapture, stop distance, input leakage, frame stalls at the glass and pause acknowledgement during burst. Prioritize the stop path. Test the worst case of a just-submitted batch. Shrink the burst or add safe checkpoints when it prevents responsive control.

Report p50, p95, p99 and the worst hitch along the route. Test at 60 Hz and high refresh with the integrated 20 Hz world. Compare fixed and adaptive rendering at the same camera speed. Limit quality adaptation to declared presentation choices. Keep all agent sensory work, authority checks and visual error guarantees intact.

## R5. Portability

The portable `SeedBundle` target is ≤2,000,000 gzipped bytes including the cartridge, configuration, seed, required manifest and declared bundled prior and receipt. Pin compression settings. Publish compressed and raw sizes for each member. Also publish all fetched dependencies, the complete offline footprint and the paused archive. A manifest with external dependencies qualifies only as a connected profile. Keep self-contained qualification separate. Demonstrate an offline boot with network disabled and an empty cache for any self-contained claim.

The existing receipt carries `4T` raw input bytes for `T` scalar steps. One million steps already use 4 MB before compression. This raw count alone does not disprove a compressed-size target. A century would require 252.288 GB for those words alone. Widen the tick type and evaluate recursive segment proofs with checked tape commitments and independently retrievable replay logs. A compact proof cannot reconstruct an omitted input log. Verify clean restore with the declared dependency set and reject missing content. The snapshot budget is distinct from the seed budget.

## R6. Quantify intelligence and speed separately

Use the left end of a range for the first milestone. Require every upper endpoint for [AC8](WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md#ac8-a-century-in-a-minute). Use E1 and E6 for all comparisons, including uninteresting failures. Keep the prior absolute gates, including R4. A gain relative to a slow baseline cannot qualify an absolute deadline. Register the comparator for each ratio on pilot data, including alternative reuse methods such as the S9 prefix and suffix approach.

| Claim | Target | Numerator and denominator for the comparison |
|---|---:|---|
| Counterfactual reasoning efficiency | 100× | Time for best unshared search divided by time for S9 to return the same checked predictions, backups and actions. Also report held-out decision success per second at fixed cost. |
| Effective planning horizon | 1,000×–1,000,000× | E6 certified dependency horizon relative to the strongest earlier planner at matched resources. Require actual execution, interruption and transfer. |
| Stable-world execution | 1,000×–1,000,000× | Baseline time divided by S9–S10 time for the same committed interval and trace on a fixed stable suite. Include rare changes, first stops and reactivation. |
| Repetitive cognitive execution | 100×–10,000× | Reference time divided by optimized time for identical private state transitions on routine and sleep traces. Preserve all S4 effects. Report novel learning separately. |
| Continual learning efficiency | 10×–100× | Baseline charged work to a predeclared transfer and retention criterion divided by new work. Cap at a common deadline in work units. Include update search, sleep and failed edits. |
| Knowledge retained per mutable byte | 100× | Ratio of verified held-out capabilities retained after interference at equal total mutable byte caps. Also report curves against actual peak bytes including journals, indices, generated code and persistent changes. |
| Cross-generation rediscovery speed | 100× | Mean G3 capped reproduction time with neither records nor tools divided by that with both. Require separate records evidence, successful transfer and discovery incidence in all assigned sources. |
| Entire integrated simulation | 100×–1,000× | Baseline elapsed time divided by complete optimized elapsed time at equal committed world ticks. Same agent program, world, seed, observation workload, precision, checks and device. Include recovery. |

For capability counts freeze disjoint functional tests and their weights, delay, perturbations and minimum performance. Use one credit per independently verified capability. Keep immutable inputs identical and count private data wherever stored. Report actual retained count per byte too. For time-to-criterion metrics freeze the assessment grid, require sustained success and use the full cap for valid nonattainment. Pair the ratio with absolute success, E1 missingness bounds and paired incidence. A timeout does not reveal the eventual completion time. Do not substitute a cap for an unmeasured machine runtime.

For a ratio of means `E[A]/E[B]` with positive denominator, test `E[A−kB] > 0` on independent paired clusters for threshold `k`. Require a positive lower bound on the denominator and the registered absolute floors. If `A∈[0,a]` and `B∈[0,b]`, E1 can use range width `a+kb`. Use a justified method for unbounded times. Register thresholds and adjust across the family before unsealing. Use simultaneous rung bounds for horizons. Never divide by zero, average per-tick ratios or extrapolate a missing dense run. Publish observed ratios, uncertainty, limits and hardware costs. Keep fixed-history timings separate from changes in policy quality at equal budgets.

### Check ceilings first

- If fraction `d` of equal-cost operations remains after **transitive** invalidation and extra work costs fraction `h` of the original, the best simplified factor is `1/(d+h)`. At 0.1% dirty, 1,000× requires zero overhead in this model. At `h=0.004` it becomes 200×. Measure cost-weighted affected work, including global broadcasts.
- For `N` naive rollouts costing `C` each, a shared computation costing `C₀` plus residuals `Δ_i` and overhead `H` gives `NC/(C₀+Σ Δ_i+H)`. With 1,024 rollouts, `C₀=C` and 1% of `C` added per branch, the denominator is `11.24C`. That gives about 91.1× before overhead. For 100× the mean added fraction must be at most 0.90234375% with zero overhead, less with overhead. Measure changed branches, event ordering and memory pressure.
- By R4 a target `K` requires `(1−f)+f/s+h ≤ 1/K`. Even unlimited local speed at zero overhead requires 99% coverage for 100×, 99.9% for 1,000× and 99.9999% for 1,000,000×. At finite local speed the bounds tighten. The existing 95–99% eligibility hypothesis cannot by itself produce a 1,000× integrated gain. Profile the remaining serial work, including verification. Never multiply overlapping speedups.

## R7. Size the connected world

Use [W1–W7](WRELA_FRONTIER_WORLD_SCALE.md). The continental plan covers `2^48` m², or 281,474,976.710656 km². It contains `2^62` addressable one-meter cubes. A uniform 20-byte layout would take about 92.23 decimal exabytes before any second buffer. This rules out full residency. The following **trial allocations** test a sparse layout. Prove or replace them with measured per-field sizes. They do not guarantee that the full state fits.

| Candidate allocation | Count | Bytes |
|---|---:|---:|
| Regional volumes, two 128-byte buffers | 1,024² columns × 16 strata | 4,294,967,296 |
| Local interiors, two 64-byte buffers | 64 sites × 64³ cells | 2,147,483,648 |
| R2 one-bit private bases | 64 × 4B weights | 32,000,000,000 |
| R2 four i16 tiers | 64 × 64M mutable synapses | 32,768,000,000 |
| Combined payload in this example | Before other state | 71,210,450,944 |

Profile all levels between the roots and interiors. Include intermediate leaves, reserved balance neighbors, subfaces, dense halos, local surface charts, mobile bodies, materials, sky, weather, persistent structures, residuals, archives, events, private indices, extra model state, rollback, render buffers, proofs and staging. A 1-cell halo around a 64³ interior adds `66³−64³ = 25,352` cells before sharing. A 128-byte root cannot hold arbitrarily many species. Charge spill pages explicitly. Price the GPU and host peaks separately under §6.3.1. Apply S1 limits to every binding and R2 partitions to generated code. A 62-bit coordinate is a logical key, never a direct byte address.

**Extensive quantities.** One coarse volume is `2^38` m³. Even a test density bound of 10,000 kg/m³ permits 2,748,779,069,440,000,000 grams there. The whole domain at this bound needs 86 unsigned magnitude bits in grams. Select checked multiword intermediates for weighted splits, products, cumulative flux, energy and global sums. Derive limits separately for every material and unit, including partial volumes and negative work. No density bound follows from the coordinate format. Keep low words and all remainders through partition moves.

**Traffic model.** A complete coarse pass every 4,096 ticks averages 81,920 volume visits per simulated second. Starting with the first pass at tick 4,096, a century includes 15,398,437 full passes plus 2,048 ticks. This is 258,342,903,611,392 visits or about 66.14 PB of logical traffic for a single 128-byte read and write per volume per pass. Include faster forced updates and terminal partial state. Compare W5 moving-queue trials at equal delivery schedules, changing payload entropy independently of distance. A full local read and write of all interiors every tick costs another 2 GiB/tick, about 42.95 GB/s at 1× or 429.50 TB/s at 5 µs/tick. Count these as logical traffic before reuse, distinct from measured device traffic.

Measure at 1, 8 and 64 active sites, then increase until the first failed fit or deadline. Cross calm, storm, synchronized migration and simultaneous construction. Sweep the full regional layer even if only one site is visible. Measure exact skipped work, dirty closure size, influence radius, queue depth, page faults, I/O, mandatory synchronization, time to first visible change and recovery. Cross active fraction with simulated age to expose growth in durable changes. Reject any apparent speedup due to dropping exchanges or coarsening the pinned model. If a target misses, report the largest passing profile, bottleneck and the open target. Retain one GPU and one arm at a time.

## R8. Price one life and a variable amount of thought

Keep the short E5 turnover experiments. At 20 Hz their 10,000–50,000 ticks span 8 min 20 s to 41 min 40 s. Add a separate continuing individual with stable identity, an uninterrupted causal history and age-dependent checkpoints. At the same 20 Hz use the following schedule. Months here are 30 days and years are 365 days.

| Age | Committed ticks |
|---|---:|
| Day | 1,728,000 |
| Month | 51,840,000 |
| Year | 630,720,000 |
| 10 years | 6,307,200,000 |
| 30 years | 18,921,600,000 |
| 50 years | 31,536,000,000 |
| Century | 63,072,000,000 |

A long-lived research profile must declare its lifespan law at initialization and keep the ordinary body, sensory bandwidth, welfare constraints and energy ledger. Do not replace the subject or silently concatenate descendants. Include interruptions, uncompleted projects and attrition. The 30-year interview in B8 requires this much actual lived history. R1 estimates elapsed time. Recalculate the projected cost using observed rates by age, memory size and activity, including failed runs.

### Pilot thought budgets

| Activity | Candidate internal procedure steps per episode |
|---|---:|
| Familiar movement | 1–10 |
| Routine manipulation | 10–100 |
| Conversation | 100–10,000 |
| Unknown interactive problem | 10,000–1,000,000 |
| Engineering investigation | 1,000,000–100,000,000 |
| Mathematical investigation | 100,000,000–10,000,000,000 |

These are pilot ranges. Sweep budgets and compare quality, interrupts and response latency. Count a step as one bounded instruction of the S11 interpreter. Charge variable-size operations by expansion, operands, bytes, draws, verification and calls. Keep neural operations, hardware time, body actions and mJ in separate ledgers. A call to a large procedure never counts as one cheap step. Include the full cost of failed simulations, searching curricula, discarded proofs, note-taking, sleep and model maintenance.

Let `b` be a positive upper bound on charged instruction equivalents per tick for this body. A project costing `W` such units needs at least `ceil(W/b)` ticks even without interruptions. For example, at 10,000 per tick a 10-billion-unit project takes at least 1,000,000 ticks, or 13 h 53 min 20 s. Check energy, memory and world throughput before choosing `b`. Run many short resumable deliberations under S8. Neither a cache hit nor a higher host burst rate grants extra mental time.

At 48 bytes per packet and one packet per tick, retaining every packet for a century takes 3,027,456,000,000 bytes for one individual before indices, visual tiles and replay. Measure actual sample rates. Keep the scientific archive separate from the paid private memory. Benchmark forgetting, consolidation, autobiographical retrieval and storage growth at each age. Avoid giving a learner a free search over its external audit trace.

## R9. One century in under one hour

**First milestone. Pass all three dimensions in one run.** Advance the W1 continental world for 100 years with 64 continuously learning individuals, each with 10¹² represented cognitive coefficient positions, on the single §6.3.1 Blackwell VM. Require the [G6 evidence](WRELA_FRONTIER_GRAND_CHALLENGE.md#g6-completion-record). Keep the hour and ten-minute rungs. Final AC8 acceptance requires under 60 seconds at 10T per resident on each of the two profiles, independently replicated. No performance result on that workload is available yet.

### Time to a verified result

Use `T = 100 × 365 × 86400 × 20 = 63,072,000,000` committed world ticks. This is 3,153,600,000 simulated seconds and 4,036,608,000,000 agent-ticks of presence. Charge updates at their actual cadence. For a wall budget `B` in seconds the boundary is `T/B` ticks/s, `10⁹ B/T` amortized ns/tick and `T/(20 B)` times real time. Compare unrounded elapsed time with the deadline.

| Wall budget | Committed ticks/s | ns/tick | × real time | Illustrative VM cost |
|---|---:|---:|---:|---:|
| 30 days | 24,333.33 | 41,095.89 | 1,216.67 | $1,284.90 |
| 7 days | 104,285.71 | 9,589.04 | 5,214.29 | $299.81 |
| 24 hours | 730,000 | 1,369.86 | 36,500 | $42.83 |
| 6 hours | 2,920,000 | 342.47 | 146,000 | $10.71 |
| **1 hour** | **17,520,000** | **57.0776** | **876,000** | **$1.78** |
| 30 minutes | 35,040,000 | 28.5388 | 1,752,000 | $0.89 |
| 10 minutes | 105,120,000 | 9.51294 | 5,256,000 | $0.30 |
| 1 minute | 1,051,200,000 | 0.951294 | 52,560,000 | $0.03 |

Start on a ready VM with pinned tools, source, permitted initial data and empty workload caches. Start the clock before workload compilation, initialization, synthesis and tuning. Finish after final verification and durable publication of the checkpoint, event log, input commitments and receipts. Include failed work, retries, waiting, spills and recovery. A restart from a checkpoint keeps the original start time. Report uninterrupted success separately. Charge setup, off-VM restore tests, human review and independent runs to the campaign. No prior trajectory, specialized precomputation or second compute service may do work for the timed run.

At 60 seconds the same assumed 1,597 GB/s permits about 1,519 bytes of device traffic per committed tick for the whole system. The rate in the middle atmospheric example below becomes about 297.61 TB/s if streamed without reuse. A single 1 ms global stall every 1,051,200 ticks consumes the entire minute in aggregate. Keep a continuous record of compulsory communication and critical-path time. Require strictly better than the boundary.

### Find the work that cannot fit

1. **Serial dependence.** At 1–5 µs for every complete tick the century takes 17.52–87.6 hours. Measure the fraction that truly requires that latency on the critical path. With a fixed serialized overhead `F` seconds and unavoidable nonoverlapping stalls of length `d`, require `F + count × d < 3600` even before other work. At 1 ms per global stall, 3.6 million stalls alone consume the hour. That is one per 17,520 ticks, or 14.6 simulated minutes. At 100 µs per serialized block, 1,752 ticks per block only break even. Do not charge overlapping local events as global stalls.
2. **Arithmetic.** The R1 example of 64M scalar operations per individual every tick needs 71.76192 quadrillion operations/s at the hour boundary for cognition alone. Measure what executes after exact composition. Separately count the cognitive work charged to each mind.
3. **Traffic.** Streaming 64M one-bit weights per mind every tick would require 512 MB/tick or 8.97024 PB/s. At the [Server Edition peak of 1,597 GB/s](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/), the entire hour allows about 91,153 bytes of device-memory traffic per committed tick on average. R7's 2 GiB logical interior pass alone is over 23,500 times that allowance if it crosses device memory every tick. Measure actual bytes at each tier. Include logging and proof traffic. Cache reuse, fusion and checked intervals can change physical traffic.
4. **Local test.** On the M4 emit a histogram of certified lengths, failed proposals, invalidations and first causes of synchronization. Replay a quiet season, a storm, synchronized wakeups and a changing private model. Compute the longest dependency chain and bytes that must cross each boundary. Apply R4 before ruling out a design. M4 elapsed time cannot predict a Blackwell speedup by itself.

**A decision the local trace can inform.** Suppose a complete baseline tick costs 5 µs. R4 requires a remaining time fraction below `1/87.6 ≈ 1.14155%`. At 95% eligibility the unchanged work alone takes 4.38 hours. At 99% eligibility it takes 52.56 minutes, leaving only 446.4 seconds for everything else. Even with zero added overhead the eligible part then needs a speedup greater than `0.99 / (1/87.6 − 0.01) ≈ 699.39×`. If the trace exposes a mandatory per-tick global operation, investigate that operation before optimizing the already fast regions. Recompute these fractions on the target device.

### Scale of one mind

| Positions per mind | Across 64 | Flat one-bit payload across 64 |
|---|---:|---:|
| 4B | 256B | 32 GB |
| 16B | 1.024T | 128 GB |
| 100B | 6.4T | 800 GB |
| **1T** | **64T** | **8 TB** |
| 10T required | 640T | 80 TB |

Use decimal units here. Keep four counts per individual and age. Record the fixed logical shape of reachable, distinct coefficient slots, independently mutable state and encoded bits under R2, peak physical residency by tier, and actual positions and operations used per decision. Exclude padding, aliases, dead experts and repeated context draws. Publish coverage by expert and lifetime, recovery after interference, cold misses and residual growth. Verify sampled expansions against S4. A generated trillion gives no entitlement to claim a trillion learned degrees of freedom.

Increase one axis at a time in pilots. Test longer horizons at fixed size and larger representations at fixed time. Then rerun the joint workload from the beginning. Keep the 64-agent explicit baseline and compare smaller generators at matched stored bits and work on E8 transfer and retention. A capability gain needs its own replicated evidence.

### Planetary work

For [P1–P10](WRELA_FRONTIER_PLANETARY_PHYSICS.md) measure surface, ocean, air and solid Earth separately. With `N` cells along each cube face edge, `L` layers, update interval `Δt` seconds and one full pass of `b` bytes per cell, the idealized logical traffic over R9 is `6 N² L × floor(3153600000/Δt) × b` for completed intervals. Add partial steps, subcycles, source terms, halo exchange and all local nests. Count every read and write. The following arithmetic uses a hypothetical 128-byte read and 128-byte write per cell. The intervals are cost probes, subject to P4 stability and fidelity tests.

| Air grid per face × layers | Interval | Global air cells | Logical PB per century | TB/s if streamed in one hour |
|---|---:|---:|---:|---:|
| 32² × 24 | 300 s | 147,456 | 0.397 | 0.110 |
| 96² × 48 | 120 s | 2,654,208 | 17.857 | 4.960 |
| 256² × 72 | 60 s | 28,311,552 | 380.942 | 105.817 |

At the R9 bandwidth ceiling, the middle row alone needs over 3.1 hours if streamed each step. To attempt one hour, measure temporal blocking, flux reuse, certified operator composition and the cost of updating coupled boundaries. Atmosphere, ocean, minds and verification share the same allowance. A coarser model must qualify on held-out phenomena and carry its own label. Record the maximum forecast horizon of any reuse, failures during storm growth and time spent in exact fallback. Keep one full-planet run with the full R9 population and power of representation as a separate joint goal. Neither regional playback nor prescribed weather qualifies.

### Cost of the decision

The table multiplies hours by the [Iowa G4 Spot example](https://cloud.google.com/products/compute/pricing/accelerator-optimized?hl=en) of $1.78458/h checked on 2026-12-14. It assumes continuous VM use at that price. It excludes other charges and guarantees neither capacity nor rate. Reprice the whole campaign before launch. Report actual all-in cost per completed century and total spend across attempts, controls and replications. Track a sub-$100 century independently of the time target.

Plan against **$100 monthly credits** with a proposed $80 ceiling for VM compute and $20 reserved for other charges and uncertainty. At the example rate 44 VM-hours cost $78.52. Subtract other uses, pending charges, setup, recovery and teardown before allocating runs. Use the smaller of the remaining allocation and confirmed eligible credit headroom after reserves. Require an explicit runtime limit, automatic VM deletion, bounded retained storage and verified cleanup. Stop launching when the remaining envelope cannot cover the next bounded trial. Never assume next month's credits, a quota increase or paid overflow. Use samples for the 7- and 30-day estimates while they exceed the budget. Mark those projections as unverified.
