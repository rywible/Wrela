# Frontier semantic contracts

[Implementation plan](WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md) · [Experiments](WRELA_FRONTIER_EXPERIMENT_PROTOCOLS.md) · [Resources](WRELA_FRONTIER_RESOURCE_MODEL.md) · [Grand challenge](WRELA_FRONTIER_GRAND_CHALLENGE.md) · [Browser playtests](WRELA_FRONTIER_BROWSER_PLAYTESTS.md) · [World scale](WRELA_FRONTIER_WORLD_SCALE.md) · [Compiler handoff](WRELA_FRONTIER_COMPILER_READINESS.md) · [Planetary physics](WRELA_FRONTIER_PLANETARY_PHYSICS.md)

These are proposed obligations for 39.5–46. A name here does not establish a Lean theorem. Require a positive execution, a failing mutation and an audited soundness theorem for each checker. Record the exact hypotheses in the build report.

## S1. One reference transition

Pin a configuration `C` containing the elaborated cartridge, layout and arithmetic versions, physical constants, initial assets, clock law and randomness algorithm. The following signatures describe total behavior on checked, admissible inputs. Reject malformed input before commit. Make capacity exhaustion a defined outcome of the transition.

```text
sense(C, W, a)                    -> PacketStream
think(C, M[a], PacketStream, R[a]) -> (M'[a], Intent[a], Spend[a])
step(C, S, I[t])                  -> (S', Events)
present(C, S, View, History)      -> (Pixels, PCM, History')
advance(C, S_t, I[t:t+n])         -> (S_(t+n), Events[t:t+n])
```

`W` is the permitted physical snapshot used by the packet producer. `S` includes the world, private minds, logical time, random counters, pending actions, clock holds, delays, live inventories, unresolved transfers and every mutable cold value. Carry the E5 detector continuation alongside the world. A requested interval that straddles a stop returns only the authorized prefix and its length. The full-length signature above describes an admitted slice. Include private journals, learned generators, residuals, free lists where order matters, and simulation-visible cache state. Use canonical byte order, sorted keys, lengths, type tags and initialized padding. A cache can disappear from the encoding only after proving erasure preserves future transitions. Decode lazy representations to the same logical values for comparison. Require round-trip and injectivity on well-formed canonical encodings.

Freeze this order for tick `t`.

1. Validate the tick and apply recorded physical inputs and their ledger entries to the pre-state. Latch the clocks from the declared pre-update snapshot.
2. Sample all agents from that same snapshot. Use independently sampled environment, private and evaluator seeds. Index private draws by local lineage, tick, purpose and draw number. Do not expose seed material or use future world draws as private entropy. Hidden allocations must never renumber private streams.
3. Run each enabled private update once. Hold the specified values on inactive clocks. Reserve the simulated work budget from local stores before execution. Charge every attempted search and discarded draft. Define deterministic interruption and a feasible fallback when the budget runs out. A later rejected physical intent cannot refund deliberation.
4. Resolve simultaneous requests by a deterministic local rule. Reserve all scarce inputs and output capacity before committing transfers. Declare one physical pass order in the cartridge. Include propagation, growth, reactions, contacts, emissions and receipt of delayed signals.
5. Check the ledger, update queues and holds, emit ordered public events and required audit observations, then increment the logical tick. An action first changes perception through a subsequent sample. Include detector state in the committed audit record under S6.
6. Render zero or more human frames independently. Presentation history contains interpolation and audio buffers only. Arbitrary presentation, cache eviction and host pacing must preserve the canonical successor.

Bind the actual `DeclEval` and `ParIR` order to this specification. Use snapshots and explicit staging when a source update would expose a newer value. Prove the refinement through lowering and the audited backends. Keep the five-library import order and 14 `ParStmt` constructors.

| Obligation | Required comparison |
|---|---|
| Dynamics, learning, archive and jumps | Canonical successor values and the required event trace equal the serial result. |
| Agent observation | Identical packet bytes, validity, timing and ordering for the same permitted inputs. |
| Human output | Exact backend agreement in each selected mode. A separate bound relates perceptual RGB to exact RGB. |
| Prediction and conjecture | Score against withheld experience. Predictions have no authority to commit physical transitions. |

### What the compiler theorem covers

The original direct theorem in [EndToEndV2](../spec/WrelaVerify/EndToEndV2.lean) quantifies over **accepted** cartridges and well-formed memories. It compares repeated evaluation with the modeled Wasm and parallel GPU pass semantics under valid orders. WGSL text decoding and the zero-float check are separate conclusions. The theorem does not itself execute the decoded shader, insert a new tape frame on each tick or compare observed bytes. Inspect [the exact Wasm fragment](../spec/WrelaBackends/WasmCodec.lean) at the pinned revision. At review, `wasmV2ExactFrag` excludes refresh holds, requires `4 ≤ stateBytes < 2³⁰` and checks statement forms at fuel 8. Its map and shear cases admit only limited constant kernels over at most 4,096 elements. A feasible memory partition alone does not extend that fragment.

The [C1–C2 hardware review](WRELA_FRONTIER_COMPILER_READINESS.md) distinguishes the original theorem from the newer [execution plan](../spec/WrelaVerify/ExecutionPlan.lean). Record route, proof flags, artifact and positive execution separately. In particular, a direct `orderedColumns` build is outside the original universal result. Treat first-failure monitoring and delivery of a mandatory stop as separate obligations. Cover the accepted pixel overflow before using this observer as a sensor oracle.

Require three connected witnesses for each production cartridge.

1. Supply the actual source, schedule and successful compilation result. List every lowered statement form, applicable support predicate and active execution path. Prove the accepted result exists without removing a feature. A checked extension or a proved decomposition into supported kernels must preserve the same reference transition.
2. Show that loading a validated frame preserves layout and relates canonical state to each backend memory. Prove one successful step consumes that frame and yields related successor memories, observations and ordered events. Prove well-formedness again. Induct over **changing** tapes. Test alternating inputs, a delayed sample across restore and two different inputs yielding equal final state but different events.
3. Link pass semantics to the emitted program or report that refinement as open. Run the exact emitted bytes on each declared adapter. Capture dispatch counts, observed bytes and state. Perturb a used shader operation and require a visible mismatch. An interpreter fallback cannot qualify a hardware execution.

Retain the monolithic reference for small worlds. For large worlds check a partition manifest of logical spans, concrete pages, address widths, disjoint writes, immutable snapshots, transfer order and reduction sites. Prove that assembling the committed spans implements one reference step. Cover dynamic migration, unresolved writes and partial allocation failure. No one address space has to hold a private copy of every other address space.

### First-person presentation and input

The [browser camera](WRELA_FRONTIER_BROWSER_PLAYTESTS.md) uses a presentation pose and a committed physical pose. Keep pointer motion, optical framing, interpolation, caret preview and page focus out of `step`. A deliberate visible gesture, physical movement, published edit or utterance enters through a recorded intent. If physical gaze affects the world, transmit it explicitly. Never infer world input from the number of rendered frames.

Quantize each ordered input event once against a pinned timebase and calibration. Assign half-open tick intervals and a stable tie order. Specify the cutoff and disposition of late events. Record the final assigned tick. Consume deltas once, even when rendering repeatedly or dropping a frame. At a focus change cancel held inputs and prevent key events from crossing between movement, text and speech. Validate the ray, physical origin, reach, target version and occlusion at commit. A speculative view never grants a new physical capability.

Test three replays. With no world intents, arbitrary camera motion leaves the world and sensor history unchanged. Given the same world tape, changing display rate preserves canonical state and events. Given the same view query, render profile, time, history and snapshots, compare the exact output bytes at matched sample times. Different refresh rates need not produce identical frame counts. Store view and edit context separately for authorized restore. A private UI event must never enter an agent packet.

### Compile-time world configurations

A runnable `module world Device<const Limit=3, const Shape=1>` has a single
source body. Its standalone entry and an import with no arguments use the
same complete default tuple. `import "device" as East<7,3>;` selects another
tuple for a separate instance. An ordinary `world` still cannot be imported.

Defaults are natural literals, not runtime settings. Supply either all
arguments or none. Forward a parameter to a child import **inside** the
body; file-scope imports cannot capture it. A lexically bound name stays
local. Default selection does not excuse an ill-typed unused branch.
Treat every changed tuple as a new linked program: identical field names
are not evidence of state compatibility.

Run [the importer regression](../spec/WrelaModuleWorldDefaultsSmoke.lean)
from `spec/` with `lake env lean -j1 --run WrelaModuleWorldDefaultsSmoke.lean`.
It compares an unparameterized baseline with the default ABI and complete
state, and checks disjoint same-source instances and refusal cases.

For a complete world that owns its name, use a **root configuration**
instead of turning it into a reusable module. The authored world might be
`root world Lab<const Width=4> { … }`. Direct execution chooses its
defaults. To run a different tuple, a sibling file consists entirely of
`root import "Lab.Wrela" as Lab<8>;`. The name must match the world.
There is no alias prefix, namespace lift, second world, or implicit tuple
completion. All ordinary imports belong inside the template body.

The selector names a bare `.Wrela` file with an ASCII alphanumeric,
underscore or hyphen stem. A filesystem link resolves it to a different
regular file in the selector's canonical directory. A virtual byte graph
can check only logical keys and contents. Neither a selector nor a template
can serve as an importable module. As for other programs, retain the entry
bytes, exact keyed dependency contents **and** canonical emitted program
for replay. Two unused argument values can have identical emitted bytes.
Do not resume a source-pinned archive solely on ABI or state compatibility.

[EntryUnit](../spec/WrelaLang/EntryUnit.lean) proves that successful root
closure uses the ordinary monomorphizer and leaves no import behind. This
does not prove general equivalence of specializations or filesystem identity.
Run `lake env lean -j1 --run WrelaRootEntryReview.lean` from `spec/` for
default, alternative, scope, span, ABI and state checks, and `./test-cli.sh`
for direct commands, framed linkage and refusal of relocated templates.

The optional **emitter** shortcut recognizes just a pure scalar step whose
whole body branches on equality of two nonnegative i32 literals. The full
program and ordinary Wasm and WGSL still have to lower. For permitted dense
regions both emitters may use a second lowering of the selected body only
if it strictly reduces both the word count and encoded Wasm size. Reference
execution, AD, admission limits, scalar comparisons and exposed schedule
counts continue to use the full, unspecialized program. No runtime flag,
mutable literal, cache hit or faster hardware is assumed.

[StepChoice](../spec/WrelaVerify/StepChoice.lean) proves the source guard,
the word equality and preservation of dispatch and destinations. In a mixed
clock program the original refresh suffix stays at the same indices, and a
changed region that reads a hold forces fallback. These are
local laws, not a whole-backend correctness theorem. [The focused test](../spec/WrelaStepChoiceSmoke.lean)
replays eight steps of each branch and a dynamic control, compares all six
memory segments between emitted arms, and rejects a malformed dead arm.

## S2. Time and replay

The [layout](../spec/WrelaLang/SoaLayout.lean) currently reserves a `u32` tick. Both [DeclEval](../spec/WrelaLang/DeclEval.lean) and [ParIR](../spec/WrelaIR/ParIR.lean) currently increment it modulo 2³². At 20 Hz this wraps after 6.8096 years of 365 days.

Use `t = hi × 2³² + lo` with two unsigned words. Reserve a versioned, disjoint header slot for `hi`. Increment it on low-word carry. Stop before full overflow. Update comparisons, delays, timeouts, age counters, retrieval keys, generated codecs, backend state, receipts, and archive formats together. Low bits suffice for the four periodic clocks because 1, 4, 16 and 64 divide 2³². A delay comparison needs both words. Reject an unsupported clock encoding before restore. Test `2³²−1 → 2³²` with a pending delay, pause, cold read and speculation in flight. At 63,072,000,000 ticks expect `(hi,lo) = (14,2942457856)`.

### Exact pacing with variable rates

Let `g` be the positive Q16 rate word and `Cµ = 50,000 × 65,536 = 3,276,800,000`. The interval requested by one world tick is `Cµ/g` microseconds. The fractional credit `p/q` is in microseconds, with `q > 0` and `0 ≤ p < q`. Start at `0/1`.

```text
N = p*g + Cµ*q
D = q*g
(dt, r) = divmod(N, D)
(p', q') = reduce(r, D)       # zero becomes 0/1
```

By Euclidean division, `dt + p'/q' = p/q + Cµ/g`. Sum over any contiguous interval. The error in the integer sum equals starting credit minus ending credit, strictly between −1 and +1 µs. The augmented sum is exact. Fractional credit must survive pause, resume and rate changes. With `g ≥ 1`, `dt ≤ Cµ` fits `u32`. An unrestricted sequence may require large denominators.

For a finite rate palette and reduced entry credit `p₀/q₀` use `L = lcm(q₀, {g / gcd(g,Cµ)})` over all allowed words `g`. The entry denominator matters when switching palettes. Store credit as `u/L`. Precompute exact integer increments `Cµ L/g`. Divide `u + increment` by `L` each tick. Prove that the widest sum fits the chosen host type. For arbitrary ramps use checked multiprecision rational arithmetic or a proved exact conversion between palettes. Never reset or round credit at a change. Charge time and storage to the pacer. For a constant rate, batch `n` scheduled intervals by one widened `divmod(u + n × increment, L)`. Compute any prefix deadline by substituting its length. Keep intermediate deadlines, slips and interactive input obligations observable. Never multiply a rounded single-tick interval by `n`.

Regression from zero credit, using rates `3×, 1×` three times, gives `[16666, 50000, 16667, 50000, 16667, 50000]`. The old raw remainder carry gives `200004` µs instead of `200000`. Include the six-tick vector, a nonzero initial credit, maximum words, long ramps, reversals and invalid zero rates.

### Physical time, interaction and pause

- Use a monotone host reading with a pinned rational conversion to microseconds. Keep the original count and timebase in the audit. Compute deadlines from accumulated ideal time relative to a segment origin. Use exact cross-products for nonintegral clock frequencies. Subtract exact pause intervals in the original clock units before conversion. Persist the fractional timebase remainder. `pauseGapUs` alone can lose a fraction on every resume. Test late, early and regressing readings.
- Version the input format. Use `hwTick : u64`, `humanDtUs : u32` for the scheduled integer interval, `gammaQ16 : u32`, `gammaDotQ16 : i32`, `mode` and `pauseGapUs : u64`. Record actual elapsed time separately. Use a separate control record for pause and resume. The `pausedResume` variant tags that record and carries the gap. Do not apply the rate update on it. A resume emits no simulation step. The first real tick must not consume the gap as simulated time.
- Define acceleration against requested elapsed time. For `k > 0`, divide the rate change by the preceding ideal interval. Compute `v = (g[k]−g[k−1]) × 10⁶ × g[k−1]` with widened signed arithmetic. Check `|v| ≤ MAX_ACCEL_Q16 × Cµ` before storing `floor(v/Cµ)`. Pin the signed range and limit in the manifest. Initialize the first sample at zero. Test abrupt rate changes separately from admitted ramps. A pause holds the last running rate and credit. For example, a direct 100× to 1× change implies −198,000 per second, or −12,976,128,000 in Q16. Reject that derivative in i32. Use a legal ramp or a separately tagged discontinuous control event with no derivative claim. Never silently saturate.
- In paced mode flag a miss when absolute deadline error exceeds the declared jitter bound. In unpaced burst report achieved throughput and any missed requested budget. Never stretch physical time to hide a miss.
- **Closed world.** Keep all host fields outside `step`, including mode, slack and gaps. Prove identical canonical trajectories for every pacing schedule under identical initial state, configuration and physical input tape.
- **Interactive world.** Expose only the declared human-channel timing packet at the scheduled logical tick. Record its bytes, the interaction and ordering. Require bit-identical replay of that tape under arbitrary execution pacing. Changing a visible timing packet is an intervention. Measure adaptation separately.

## S3. Conservation over integers

The [existing flux result](../spec/WrelaVerify/ParLawVerify.lean) conserves a 32-bit column sum modulo 2³². Lift each concrete update to a checked mathematical integer update. Require a range proof before every narrowing, including intermediate sums. Prove nonnegative inventory, sufficient capacity and an injective encoding over the reachable range. Reject wrap, saturation or dropped output as ways to balance a ledger.

Define `n` as the vector of nonnegative integer quantities in declared formula units. Within S3, `C` denotes the elemental count matrix and `S` the net stoichiometric matrix. These symbols are local to the reaction calculation. For permitted integer extents `x ≥ 0` require `C S = 0` and `n' = n + S x` for the reaction pass alone. Store nonnegative reactant and product matrices `A,B` with `S = B − A`. Reserve gross inputs `A x ≤ n` and output capacity before this pass. Net nonnegativity alone permits a pair of reverse reactions to fire from empty stores. Require explicit availability for catalysts and any intermediate work. Apply energy feasibility separately. Require `C n' = C n` in a closed reaction. Track phase and location separately. Derive mass from pinned positive integer element weights. Declare an explicit composition for every proxy material. A mixed lane without a composition tag is inadmissible.

For any region and interval use the same signed ledger identity for each element, charge and total energy in its own units.

```text
final + exported = initial + imported
E = thermal including latent + chemical + kinetic + gravitational
    + elastic + electrical and magnetic + acoustic + radiative + metabolic
```

Assign each store a single owner. Include any carried sub-unit energy in a common exact denominator. Choose one thermodynamic convention for pressure work. Internal heat transfers debit one store and credit another. Compute chemical heat from the negative change of the pinned chemical energy table, accounting for work and other outputs. Simulated computation transfers metabolic energy to heat or another named store. Hardware joules are separate. Include sunlight, the sky, external tutors, off-grid flows, discarded items and in-flight signals. Free water can change through chemistry. Prove the water-only invariant for transport and phase changes, and elemental balance across reactions.

**Cycle test.** Let `e` be the vector of chemical energies per formula unit at a fixed reference condition. With no other work, heat released per reaction is `q = −Sᵀe`. Hence a closed reaction cycle `Sx = 0` yields `qᵀx = 0`. Test the two paths from biomass and oxygen to gas and water. The heat of direct oxidation must equal that of carbonization followed by carbon oxidation when the other stores end identically. Reject independently fitted heat bonuses that violate the cycle. For composition-dependent storage compute differences of one state function and include all environmental work.

### Small integer fixture

Order the quantities as `[CH₂O, C, O₂, CO₂, H₂O, Fe₂O₃, Fe]`. Use `CH₂O` as a declared simplified biomass unit. The rows below are ordered H, C, O and Fe.

```text
C = [[2,0,0,0,2,0,0],
     [1,1,0,1,0,0,0],
     [1,0,2,2,1,3,0],
     [0,0,0,0,0,2,1]]

s_burn   = [-1, 0,-1, 1,1, 0,0]
s_char   = [-1, 1, 0, 0,1, 0,0]
s_reduce = [ 0,-3, 0, 3,0,-2,4]
s_carbon = [ 0,-1,-1, 1,0, 0,0]   # s_char + s_carbon = s_burn
```

Check each column independently. The reduction consumes two oxide units and three carbon units, producing four iron and three carbon dioxide units. Transfer additional carbon to the alloy from a separately debited inventory. These are balanced simulation fixtures. Eligibility, kinetics, calibration and energy still require their own evidence. Test a missing gas, an unaffordable reaction and an exhausted destination pool.

### Conservative spatial updates

1. Derive flux from a common snapshot. For nonnegative available quantity `w` and nonnegative proposed flows `f_i`, sum in widened arithmetic. Emit zero for `F = Σ f_i = 0`. Otherwise emit `floor(f_i × min(w,F) / F)`. The sum is at most `min(w,F)`. For a progress-preserving source allocation, let `b = min(w,F)`. Award each of the `b − Σ floor(f_i b/F)` remaining units to a distinct largest remainder `(f_i b) mod F`. Every selected fraction is positive and its integer allocation remains ≤ its proposal. Resolve ties with a rotating local edge order derived from logical activations. A source with one unit and four equal outlets then offers exactly one unit. Test a rotating tie across four activations. Use the activation count of this clock so a stride of 64 cannot select the same outlet every time.
2. Reserve destination capacities across **all** incoming edges. Apply the same allocation to incoming offers using each destination's free capacity at the snapshot. An unaccepted unit stays at its source. This rule is feasible but need not maximize aggregate flow. Do not count space freed by outgoing transfers unless acceptance is proved jointly. Debit only accepted quantities. Apply every transfer once as paired opposite changes. Include halo mailboxes until delivery. Test a full cell with four simultaneous incoming fluxes.
3. For heat use signed temperature differences, a nonnegative conductance per step, one orientation per edge and rounding toward zero on the magnitude. Bound transfers by available heat and a stable step or equilibrium limit. Re-evaluate active neighbors, sources and clock events. A zero local derivative alone cannot justify sleep.
4. Account for gravitational work, dissipation and latent heat. Derive temperature from total thermal inventory, composition and mass. Define empty-cell behavior. Allocate tree growth from carbon, water, light and nutrients. Pay for thickening, transfer all stores on pruning and reject a full pool atomically. Prove nondecreasing area for surviving segments. If requiring parent area to cover child areas, use their **actual retained areas** plus local demand. Peak historical demand alone is insufficient.
5. For electrical work carry fractional units. With constant `V_mV`, `I_mA` and `Δt_us`, the energy in mJ is `V_mV × I_mA × Δt_us / 10⁹`. Integrate charge separately. Debit chemical or field storage for work and heat exactly once. Reserve a common substep clock for rapid events. Apply the same ledger across substeps.

### Stability of simultaneous integer conduction

A conserved sum permits unstable transfers. Two cells with unit heat capacity and initial heats `(8,0)` can swap all heat every step forever. Use the following sufficient test for a closed conduction substep. Hold masses, geometry and composition fixed. Split reactions and other work into separate ledger passes.

Let `T_i(H)` be a nondecreasing continuous piecewise-linear temperature law with slope at most `L_i` across the reachable heat interval. Use exact rational interpolation for the comparison, including flat latent plateaus. A rounded display temperature is not such a law. Orient each active edge from hotter to colder and set `Δ_e = T_hot − T_cold`. Require

```text
0 ≤ q_e ≤ κ_e Δ_e               accepted heat, rounded down in ledger quanta
L_i Σ_(e incident to i) κ_e ≤ 1   κ includes the duration of this substep
d_i = total incoming − total outgoing
```

Omit zero conductances. Capacity clipping may only reduce the individual transfers. If the step bound fails, subdivide time and recompute the fluxes. Check the **sum** at a high-degree junction. Use a common conversion between local heat quanta and edge units. Under this condition each new temperature stays within its old local neighbor range. A rising node can increase by at most `L_i Σ κ_e` times the largest incoming temperature gap. The falling case is symmetric.

For a stronger check define `V = Σ_i ∫ T_i(h) dh` from fixed reference heats to current heats. This is a diagnostic, not a second physical energy store. The slope bound and weighted Cauchy inequality give

```text
ΔV ≤ −Σ_e q_e Δ_e + ½ Σ_i L_i d_i²
d_i² ≤ (Σ_incident κ_e) (Σ_incident q_e²/κ_e)
```

For strict dissipation require the stronger `L_i Σ κ_e ≤ 1/2`. Each edge occurs twice, so `ΔV ≤ −½ Σ_e q_e Δ_e`. Use exact piecewise-quadratic differences for the checker. This proves descent for nonzero flow. Integer rounding can still trap a nonuniform temperature profile. Report the unresolved gradient. Never spend an accumulated rounding residue if that would violate the current transfer bound. Test the swap, a star, a plateau, a full destination and a subquantum gradient.

## S4. Permitted information and learning

For each agent, define its view as the sequence of permitted sensor packets with delivery ticks, its own previous actions, its private draws and permitted initialization. Prove two implications separately.

1. Worlds that agree on the modality-specific physical dependency region, including signal history, produce identical packets. The observation module must prove that hidden data cannot reach a visible packet by an undeclared route.
2. Equal views at equal logical times produce identical private state and intents for deterministic `think`. Induct on the private transition. Couple the random tapes for a pathwise test. Marginalize over the same draw law for distributional equality.

Use the [blanket checks](../spec/WrelaLang/DeclElab.lean) for reads and writes. Add producer checks for packet contents and test end-to-end paired worlds. Private tables require owner-separated indexing. World-wide `sheaf_h1` is forbidden inside `blanket(a)`. Compute a private consistency test only over permitted local records. Prevent timing, eviction, row order, allocator exhaustion, shared gradients and global random draws from becoming implicit inputs. A deduplicated private page must split on write. Resolve logical read latency from the declared model.

Prove Stage-0 provenance through checked re-execution from a pinned content-free generator, action tape and transformation chain. Exclude legible imagery, tutor signals, shaped rewards, social metadata and private model imports. A digest identifies bytes under its stated assumption. A Boolean label or inspection of final weights cannot prove their training history. Bind the loaded weights to a verified training derivation or explicitly record the remaining trust assumption and keep the provenance gate open.

### Exact ordered composition for integer memory

For a diagonal lane, let `D = 32768`, `0 ≤ a ≤ 32700` and `b = floor(Bu/D)`. Fix all inputs and coefficients for the block independently of the state being scanned.

```text
f(x) = clamp_i16(floor(a*x/D) + b)
```

Widen before multiplication and addition. Here `B` is a single diagonal coefficient. A dense projection needs a separate sum bound. Use mathematical floor on signed products as in [DeclEval](../spec/WrelaLang/DeclEval.lean). Without clipping and with `|b| ≤ Bmax`, the magnitude is bounded by `ρ^t |h₀| + (Bmax+1)(1−ρ^t)/(1−ρ)` for `ρ = 32700/D`. The extra unit covers rounding. Check actual pre-clamp widths separately. Clipping establishes a finite range. Strict contraction of the real coefficient does not guarantee discrete forgetting. For example, with positive `a < D` and zero bias, both −1 and 0 are fixed points.

**Counterexample.** For `a = 24576`, `b = 0` and `x = 2`, two steps give `2 → 1 → 0`. One multiplication by the squared Q15 coefficient `18432` gives 1. Saturating additions can also change under regrouping. Reject an affine-pair scan for this recurrence.

**Exact candidate.** The unrounded product increases by `a/D ∈ [0,1]` at adjacent integer inputs. Floor, integer translation and clipping preserve the property `f(x+1)−f(x) ∈ {0,1}`. If two maps have this property, their composition does too. A later map sees either the same index or two adjacent indices.

Encode a map by its first output and a bit per adjacent increment. Set `m = −32768` and `rank(bits,k)` to the number of ones in the first `k` positions.

```text
f(x) = base_f + rank(bits_f, x−m)
base_(g∘f) = g(base_f)
bit_(g∘f)[i] = 0                         if bit_f[i] = 0
             = bit_g[f(m+i)−m]           otherwise
```

The second branch never indexes past the last bit because `f(m+i+1)` must fit. Reconstruction by telescoping proves injectivity. Use identity and ordered composition `combine(earlier,later) = later ∘ earlier`. Associativity follows from function composition. Order matters. Lower a balanced tree of staged `parMap` operations, with ordinary additive scans for rank. The current `ACBinOp` cannot express general ordered composition. Only the tree has logarithmic depth in block count. Measure construction, rank, synchronization, reconstruction and total work.

One full lane costs 8,194 bytes before rank metadata. Restrict summaries to certified reachable intervals or sparse runs when profitable. A second optimization propagates only the two endpoints of an input interval. When they coincide, monotonicity proves the final lane value for **every** input in the interval. This can start independent suffix work. It cannot erase intermediate observations, gradient tape, metabolic costs or events. Materialize those separately or fall back. Use serial execution for state-dependent coefficients, uncertified intervals, cross-lane coupling or an expensive summary. Require exact replay of resets and held inputs.

### Sparse exact summaries for long blocks

There is a tighter storage bound for the fixed-input diagonal case. Write `w = upper − lower` for the current output width in integer steps. The difference of floors is at most the ceiling of the difference. Clipping cannot increase the width. Hence

```text
w₀ = 65,535
w_next ≤ ceil(a w / 32,768) ≤ floor((32,700 w + 32,767) / 32,768)
```

The rightmost bound reaches 481 after 2,642 applications of the recurrence and stays there. This count assumes a qualifying step on every application. This is sharp. With `a = 32700` and `b = 0`, every value from −481 through 0 is already fixed. Never assume that all lanes eventually coalesce.

Store the initial output and the sorted input thresholds at which the block map increases. For each output `y` strictly above the minimum through the maximum, record `τ(y) = min{x : f(x) ≥ y}`. Each increment is one, so the number of thresholds equals the width. Reconstruct by adding the count of thresholds at or below the input to the initial output. A block of at least 2,642 steps needs at most `2 + 481×2 = 964` payload bytes per lane before length, alignment and indexing. Use the smaller encoding per block. For the full domain, a threshold list beats the bitset below 4,096 changes before metadata.

Compute exact endpoints first. The thresholds of a composed block can be built in parallel by reversing each target through the steps. For `m = −32768` and `M = 32767`, use these rules in order.

```text
τ_f(y) = m                                         if y ≤ m
       = M+1                                       if y > M
       = m if b ≥ y else M+1                       if a = 0
       = clamp_[m,M+1](ceil((y−b) × 32768 / a))   otherwise
τ_(g∘f)(y) = τ_f(τ_g(y))
```

The sentinel `M+1` means unreachable and requires a widened temporary. The serialized thresholds for actual increments lie inside the signed domain. For a positive denominator implement `ceil(z/a) = −floor(−z/a)` in widened arithmetic. The inverse law follows because a monotone map reaches a target on a suffix. Test clipping, zero coefficients, negative inputs and composed summaries against all 65,536 initial states on small fixtures.

Benchmark direct composition, backward threshold construction, the bitset and serial replay. Reverse construction can cost one walk per threshold. Prefer summaries when reuse or parallel slack pays for them. A small final summary does not bound peak storage or prove speedup. Neither this argument nor the width bound covers a gate chosen from the evolving hidden state.

### Compose sparse maps without replaying their steps

Let `F` be the earlier map, `G` the later map and `T_F[i]` the zero-based list of input values where `F` increases. Set `l = F(m)` and `h = F(M)`. Each change in the composition occurs when `F` first reaches an input at which `G` increases.

```text
base = base_G + upper_bound(T_G, l)
for t in T_G with l < t ≤ h, in increasing order:
    emit T_F[t − l − 1]
```

Here `upper_bound` returns the count of entries ≤ the query. The emitted list length equals `G(h)−G(l)` and cannot exceed either input count. This follows because `F` visits every integer from `l` to `h` in order. A constant block emits nothing. Locate the slice with two searches. With indexed thresholds the remaining work is one gather per surviving change. Compare against serial replay, including summary construction, prefix stitching and the cost of any intermediate outputs.

**Fixed 548-byte candidate.** For `k ≤ 481` store the signed 16-bit base, 9-bit count and 481 slots of seven low bits. For each sorted threshold `t_i` set `z_i = t_i − m − 1` in `[0,65534]`. Set bit `floor(z_i/128) + i` of a 992-bit vector. Those positions strictly increase and the last is at most `511 + 480 = 991`. Decode `z_i = 128 × (select1(i) − i) + low[i]` using zero-based set-bit positions. This is an Elias–Fano representation specialized to the lane domain.

The total `16 + 9 + 481×7 + 992 = 4,384` bits equals 137 u32 words. Pin least-significant-bit-first field order, little-endian words, and zero padding. Reject invalid counts, stray set bits, nonzero unused slots, non-increasing decoded thresholds, out-of-range values and `base + k > M`. The size excludes optional select indices and scratch. Only select this format for a checked small count. An identity, short or inactive span may need a different encoding. Count **actual qualifying lane updates**, excluding held ticks. Validate reset and input-dependent cases separately.

The same algebra can serve a backward recurrence **only** if the saved forward tape fixes all coefficients, the accumulated adjoint input is known, and the exact update has the same monotone unit-step property. Test that special case against serial gradients. Fall back for signed gains, coupled routing or a changed accumulation order.

### Generated experts

Define each private expert by a fixed slot domain, decoder version and integer law `W[i,j] = Gθ(i,j,c) + Δ[i,j]`. Freeze context `c` from permitted data at the specified read point. Charge generation, routing, private patches, journal writes, optimizer state, recompression and eviction. Test a sparse residual update after a cached read and after restore. Treat changing the decoder or rank as a learning intervention unless exact equivalence is proved.

Try `Gθ = U Vᵀ` with two 65,536 × 64 integer factors. Over exact integers the finite sums give `Wx = U(Vᵀx) + Δx`. The dense base has 4,294,967,296 positions. The factors contain 8,388,608 entries and require that many scalar multiplications for one base matrix-vector product. The ratio of 512 applies to those counts alone. With entry bounds `A,B,X` for the factors and input, bound the first contraction by `65536 B X` and the second by `64 A × 65536 B X` in absolute value. Add the largest residual row sum of absolute values times `X` before sizing the final accumulator. Check all intermediate widths.

Put quantization exactly where the reference does. For example, two half-unit contributions truncated separately give zero while truncating their sum gives one. Reject a rewrite that moves a Q15 rounding or clamp without proof. On the M4 compare small dense and factored outputs, every training update and the next read. Vary signs, overflow edges, routing ties and chunk cuts. If per-weight decoding prevents reassociation, use the original arithmetic or evaluate a separately declared factored model under E1.

### Training equivalence

For learning, specify a surrogate adjoint explicitly. Freeze the rounding estimator, clamp mask including endpoints, quantizer scales, routing tie rule, update order, tape and replay cuts. A straight-through rule estimates a gradient. Prove agreement with the declared integer training algorithm. Compare gradients and resulting weights against serial replay, including at chunk boundaries. Stop gradients at a boundary only in a declared truncated variant. Keep the learned model, the training algorithm and the proof of execution distinct.

## S5. Exact perception and bounded presentation

- Define the reference on a finite quantized ray, pose, light, asset and time domain. Specify tie handling at bins, poles, silhouettes and zero directions. Construct the moment from the origin and direction with widened cross-products. Document quantization error before claiming unit length or orthogonality. Pin the mapping between ray coordinates and bins.
- Separate training, refinement, validation and sealed evaluation rays. For every accepted domain cell prove output bounds by exhaustive checks, conservative interval subdivision or an independently checked analytic enclosure. Cover seams, articulation and interpolation. When uncertain, use an exact residual or reference execution. Count fallback work. A sampled maximum is an empirical statistic.
- Prove bounds after the entire RGB pipeline. An error bound before a nonlinear LUT or a top-K selection does not imply the same bound afterward. Check the exact branch and LOS for every sensor coefficient. A human-only approximation cannot change what an agent sees.
- Two backends in the same mode must emit equal bytes for the same query and presentation history. Check `max |RGB_fast − RGB_exact| ≤ 2` separately for perceptual output. Use exact alpha, dimensions, timing and PCM. Compare sensor packets separately. Require stable tie-breaking, deterministic interpolation and per-stage memory proofs.
- Advance persistent radiation and acoustic quantities in `step`. If propagation is `F`, reuse the actual difference `F(new) − F(old)`. Replacing it with `F(new−old)` requires an additivity proof on the reachable domain. Include changed geometry, emission, saturation and residual rounding. Validate against full recomputation. Prove presentation-only cache invalidation or discard the cache.
- Treat consistency tests as diagnostics. Zero local overlap disagreement cannot establish factual truth, globally optimal fit or an invisible surface. Require a specified cover, restriction operators and checked obstruction computation before claiming a cohomological result. Require a norm-preservation witness before calling a quantized transform isometric.

For P2–P8 evaluate the same world radiance and occluders before observer-specific optics. Use the physical ray and emission time of each observation. A reflection needs a permitted indirect light path. It cannot disclose the hidden object's identifier, unobstructed depth or exact state. Mutate a reflector, an occluder and a human-only display setting independently. Require only changes predicted by the observer model. Charge all extra sensing.

### Certify a decision before evaluating every score

Use one checked comparison for cortical winners, sparse expert routing and WHT selection. Let the reference rank by descending integer score with a fixed unique tie key. Produce conservative intervals `[l_i,u_i]` containing the exact scores **after** scaling, rounding and saturation. For a proposed set of exactly `k` distinct winners, compare the worst winner's lower-bound key with the best excluded upper-bound key using the same total order. Accept membership only if the former wins. Handle `k=0` and `k=N` directly. When bounds overlap, tighten ambiguous scores or evaluate them exactly. A point tie is resolved by the fixed key.

For a partially evaluated dot product, bound the missing terms by `Σ |x_j| B_j` with certified coefficient bounds `|w_j| ≤ B_j`. Widen before taking absolute values. Propagate the envelope through the actual reduction tree. Only use the partial-sum argument when the reference has exact accumulation up to the bounded rounding step. If a branch or an overflow could change results, refine. Membership alone does not certify order within the winners, their values, probabilities, loss terms, updates, random draw consumption or simulated work. Compute every live result by the reference or by its own equivalence proof.

For a final RGB channel enclosed in integer `[L,U]`, the legal outputs at error `ε` lie in `[U−ε,L+ε] ∩ [0,255]`. A nonempty intersection allows a common display value. For example, `[100,104]` permits 102 at `ε=2`, while `[100,105]` requires refinement. Pin a canonical output rule independent of scheduling. If enclosure strategies vary, certify the result of the same canonical rule in each backend. Exact agent observation requires a singleton interval or exact recovery.

## S6. One checked interface for accelerated execution

Define `Jump(C, start, inputSlice, duration, end, trace, witness)` over canonical states or checked lossless representations. Use the same reference for a block of one tick or a century. Interpret `start` and `end` as canonical state plus the continuation state of all mandatory monitors. External audit state is inaccessible to the learner.

```text
checkJump(C, j) = true
  implies valid(j.start) and length(j.inputSlice) = j.duration
      and advance(C, j.start, j.inputSlice) = (j.end, j.trace)
      and no mandatory stop occurs strictly before the end
      and a stop at the end seals the continuation until authorized resume
```

The trace covers externally visible events, scheduled inspections, ledger entries, mandatory stops and requested replay observations. Permit a proved lossless trace representation with a decoder. Split at the earliest required interaction or stop. Never skip an unobserved welfare checkpoint. A prefix request needs a prefix witness or deterministic replay from a checked checkpoint.

- **Composition.** Check the shared state by exact value, matching configuration, contiguous ticks and the actual adjacent input slices. Concatenate traces in order. The append law for `advance` yields composition and associativity. An empty interval is identity. A nonempty continuation requires a compatible unsealed start. Never execute beyond a stop. Include the incoming monitor state in that compatibility check. Prove refinement at every recursive level. Require exact decoded traces for semantic equality. Permit compact commitments only for the separately labeled cryptographic receipt.
- **Speculation.** Proposals can come from any model. Verify fine transitions from actual candidate starts. Commit only a chain from the known start. Discard uncommitted effects, including every journal write, random draw and human-visible event. The [64-bit FNV hash](../spec/WrelaCore/MemRegion.lean) is a rejection filter. Accept shared immutable identity with a proved canonicalization invariant or compare decoded contents exactly. Exercise deliberately colliding test digests.
- **Space.** Compute the backward dependency region from every read, write, message, topology change, causal input and contention rule. For a local stencil the necessary halo grows by the sum of per-step radii. Advance the full cone and commit the valid interior. Split before a new interaction. Global allocation or reduction requires synchronization or a certified decomposition.
- **Lazy execution.** Include exact incoming boundary histories, time and clock phase, rules, neighboring state, external tape and private dependencies in reuse conditions. A region can affect an observer later through water, heat or an intermediate region. Prove no early influence or wake the affected region. Preserve outstanding transfers exactly once.
- **Memoization and events.** Verify the stored transition on insertion and validate every dependency on reuse. Two successive jumps compose only if the second starts at the first result with the correct next inputs. Prove no earlier event in the skipped interval. Execute the first uncertain tick normally. Constant endpoint maps alone never imply equal traces.
- **Failure.** Fall back to the exact serial transition on missing evidence, rejection or resource exhaustion. Record all costs. Halt at the previous verified state on an invalid reference input or failed invariant. In tests, disable fallback to demonstrate that the intended checker really rejects a mutation.

### First-stop semantics across jumps

Model each registered detector as a deterministic transducer over ordered audit observations with a continuation state. For a segment, return the outgoing state and the first triggering offset, or no trigger. Compose by feeding the first segment's outgoing state to the second. A trigger in the first segment wins. Otherwise shift a trigger in the second by the first segment's length. Induct on segment concatenation to prove agreement with serial inspection. Preserve ties and every coincident reason in canonical order.

For a consecutive-tick predicate, crossing `> 1,000` means the first completed run of 1,001 positive samples. With `r` previous consecutive positives, an incoming prefix of at least `1001−r` triggers at that one-based offset. Two locally clean blocks of 600 and 401 positives trigger together. A single intervening negative resets the count. For a cheap screening summary retain length, prefix, suffix and longest run. Combine the longest runs with the cross-seam candidate `suffix_left + prefix_right`. On a hit descend left first to find the earliest crossing or replay the certified prefix. Do not infer the first offset from the maximum alone.

Use this example for the duration counter only. Freeze the actual marker logic under E5. If a monitor has no proven compressed transition, replay its full input trace before commit. Discard later speculative outputs and stop at the triggering state. A resume is a distinct authorized control event. Persist detector state and the acknowledged event ID. Specify rearming without losing subsequent triggers or counting the same event twice. A monitor summary cannot replace unrelated trace obligations.

### Archive and lineage

Separate a portable seed, a paused snapshot, the input log, immutable assets and a proof. Bind program, layout, arithmetic and asset versions, start and end canonical states, tick range, input order and event obligations. Require the proved relation to implement the full executed transition, including cold data and any certified jumps. The current [IVC relation](../crates/wrela-ivc/src/lib.rs) operates on a scalar recurrence and carries a vector of input words. Add a checked refinement to the world relation before crediting it with world execution. Distinguish kernel-checked equalities from cryptographic commitments and list assumptions for the latter.

Test cold restore on a clean machine, decoding and continuing past rollover with identical future inputs. Mutate a private page, a zero-input interval, an asset, a tick, an event and the program separately. All forged continuations must fail before exposure. See [resource accounting](WRELA_FRONTIER_RESOURCE_MODEL.md) for the byte budgets.

### Home and alternate histories

These guarantees apply within a world’s pinned version. New releases may drop support for earlier formats. Identify a historical point by immutable world lineage, branch, committed tick and ordered event cursor. Include the desk revision for edits while paused. Index the available prefix from initialization through the verified head of every retained branch. A bookmark is a shortcut. Every intervening committed point must remain reachable. For a time between ticks show the preceding committed instant and its exact timestamp. Interpolated camera frames create no new state.

1. **Inspect.** Locate an earlier checked checkpoint, verify its dependencies and replay to the chosen boundary with the original rules, ordered inputs, private state, clock credit, random streams and monitor continuations. Use a checked jump only with a valid prefix witness. Reading old views must respect access controls and cannot deliver messages, write memories, advance time or expose private minds.
2. **Branch.** Atomically retain the parent head and fork the exact prefix into a named child. Preserve prior identity lineage. Track histories separately after divergence. Share immutable pages and split mutable resources on write. Keep branch labels outside the simulation. Require identical future inputs to reproduce the original trajectory until an actual intervention. New physical input in the past requires a visible branch. Never import future knowledge into earlier residents.
3. **Return.** Pause the child, verify and restore the saved Home head. No child changes to physical state, agent memories, notes or permissions flow back automatically. An explicitly shared, separately attributed document is a new intervention. Keep knowledge the human acquired on another branch out of independent research claims.
4. **Keep control state outside rewind.** Resolve present-day revocations and access restrictions before opening an old view. A historical permission cannot grant access today. A pending E5 stop seals continued execution, including forks that would bypass it. No rewind, version change or fork may erase a stop, replace lost evidence or reissue an external side effect.
5. **Keep the promise under storage pressure.** Retain versioned assets, input histories, deltas, checkpoints and executable semantics for the reachable graph of that version. Pin every dependency before publishing a new head. Verify copies before retiring storage. Compact only with equivalent reconstruction. Reserve space for a clean pause. If capacity runs out, pause before losing a point and offer verified expansion or export. Never silently prune history. A missing dependency is a restore failure.

## S7. Learn causal structure in each private mind

Add `CausalFactor` inside S4. Encode recurring private patches, motions, object relations and time lags as typed variables. Infer candidate scopes from predictive residuals, repeated interactions and short distinguishing experiments under E3. Start without evaluator variable names, world coordinates, ground-truth parents or another agent's latent state. Permit several partitions, including a joint fallback. Track the encoder version, evidence and uncertainty with each candidate.

For a fixed hypothesis, let `h` be a private history summary, `a` a permitted probe and `z'` a vector of predicted variables at the next step. Include a residual or unknown outcome. Use a declared acyclic order for within-step parents `P_i ⊆ {1,…,i−1}` and local past scopes `U_i`. A candidate law is

```text
p(z' | h, do(a)) = ∏ᵢ pᵢ(z'ᵢ | h[Uᵢ], a, z'[Pᵢ])
```

Normalize every conditional row. Marginalize hidden hypotheses with their private weights. A mixture can be densely coupled even when each member is sparse. This factorization is a modeling assumption. Ordinary action-conditioned frequencies can be confounded by what the actor already knew. Estimate effects of randomized feasible probes within their supported histories, log assignment probabilities and distinguish assignment from achieved contact. Where identification fails, retain rivals or abstain. Test reversal, hidden common causes, apparent noninteraction and delayed feedback. A model may only claim an effect at a resolution its evidence distinguishes.

**An identification test.** Let a hidden fair bit `R` set an observed action `A=R` in historical data. Consider two mechanisms for an outcome, `Y=R` and `Y=A`. Both give identical historical pairs to an observer of `(A,Y)` alone. Under a new independent randomized assignment of `A`, the difference `P(Y=1 | do(A=1)) − P(Y=1 | do(A=0))` is zero in the first and one in the second. Require an honest ambiguity before probing and improved intervention forecasts afterward. Repeat with a blocked actuator so assignment and execution differ.

**First learning algorithm.** Propose adding, deleting or splitting a parent scope, including grouped changes to find interactions invisible to one-variable tests. For a categorical row with `q` outcomes and past counts `c_j`, start with the rational predictor `(c_j+1)/(Σ c_i+q)`. Score the next local observation before updating. Compare the resulting code length plus structure, encoder and exception costs using E3. Maintain a bounded set of competing orders. Charge proposals, probes and table growth. Version evidence by observation regime and encoder. Do not pool incompatible experiments after an encoder change. Use a fresh prediction block to test a selected structure. Keep a fixed paid allowance for alternatives to the current best model.

**How much work can disappear?** For 32 variables of alphabet size 16, a dense joint table has `16^32 = 2^128` entries. An independent unary product has 512. A product of 32 factors of scope at most four needs at most 2,097,152 entries for one fixed context. These counts omit indices, parameters for other contexts, normalization, history, hypothesis weights and metadata. The unary case cannot in general express the same law. A compact factor graph need not permit cheap inference.

For each query, include action, evidence, latent and output variables. Restrict evidence. Eliminate in a measured order, starting with a minimum-fill heuristic. Join every bucket containing the removed variable, sum it out, and add fill edges between all remaining neighbors. Include the final output join. For `n` variables of cardinality at most `q`, `m` dense factors and maximum intermediate scope `w+1`, this costs `O((n+m) q^(w+1))` scalar operations under ordinary tabular elimination, excluding order search, representation conversion and integer bit costs. Report achieved induced width, peak live entries and conditioning costs, including unrolled time and model selection. Do not infer treewidth from the largest input factor.

Compare with dense summation on small exact rational fixtures. For live integer approximations freeze reduction order, scale, normalization, tie handling and overflow behavior. Reassociation through a rounding step requires its own proof. Price approximate beam search, sampling or low-rank messages as different strategies. Test calibration, missed interactions and action regret. Split a scope, add a common parent or revoke dependent programs when interventions break a prediction. No causal fit authorizes a public jump.

## S8. Compose and improve private programs

Extend `KBank` with typed parameters, lexical binding, higher-order arguments, branching and fuel-bounded iteration. Type each program by inputs, result, permitted reads, writes, emissions, private draws and a worst-case resource bound. Permit calls to earlier immutable definitions and structural recursion with a strictly decreasing natural measure and a hard global fuel cap. Check closure captures and indirect calls. Reject cyclic value graphs, unchecked effects and bounds that overflow. Interrupt safely on changed observations, failed preconditions, timeouts or exhausted fuel.

A program can plan an experiment, compare two predictions, construct a procedure or produce a demonstration. An actual demonstration passes through the same body as every other action. The receiver must infer the procedure from physical evidence. No node pointer, type tag or hidden success flag crosses minds.

**Description versus execution.** Suppose `P₀` describes one primitive opportunity and `P_{d+1}` sequences four references to `P_d`, allowing parameter transforms. This family uses `d+1` definitions and `4d` references for `4^d` logical leaves. Depths 4, 8, 12 and 16 yield 256, 65,536, 16,777,216 and 4,294,967,296. Include parameter bit lengths and distinct context costs. These are potential leaves, not verified successful plans. A repeated identical action can realize the whole count while solving a trivial task.

For this family decode the next path from a checked base-four cursor. Store the terminal count in a sufficiently wide type. Charge traversal, captures, cursor updates, tests and replanning. General programs need an explicit bounded continuation or a rejected expansion. Keep the six live levels, 64-node frontier, three motor tiers, 36-step chunk limit and 128-tick timeout. A stored cursor cannot extend an expired subgoal. Require new authorization from current evidence and real progress, or replan. Check all 21-action restrictions, costs, interrupts and physical feasibility at every emitted step. Test billions of logical leaves by index and by small exhaustive expansions. Claim a long successful horizon only from executed E6 trials.

### Private optimization during sleep

Use the existing `GodelSwitch` whitelist. Keep the checker, language, Layer A, monitors, clock, allocator, energy law and access boundaries immutable. Distinguish three cases.

1. **Execution only.** A fixed trusted checker admits a rewrite of a private kernel only with an equality derivation on its domain. Preserve all reads visible to later learning, ordered outputs, exceptions, private draws, charged simulated work and S4 training traces when applicable. Compare specialization, common subexpressions, stable routing and cached sufficient statistics. Guard on every version and argument. Run the original on a miss.
2. **Cheaper private strategy.** A learned procedure can compute a result with fewer charged operations under the fixed cost law. Store it as a new private program. Include profiling, search, verification, guard and invalidation costs. Savings may fund more private experiments only through ordinary remaining budgets. Compare a spend-savings arm with one that idles the saved allowance. Never convert host cache hits into extra thought.
3. **Changed learning.** Search only allowed plasticity, replay, routing, search parameters and weight generators. A better predictor is a policy proposal. Require E3 and E6 transfer on fresh histories and clean initialization, rollback on regression and independent Layer A checks. Successful samples cannot prove equivalence.

At sleep boundaries summarize private counts, propose bounded edits, check effects, evaluate on a disjoint private replay split, stage a versioned change and retain the prior version. Account for validation bias and periodic reevaluation. Seal the external test suite from this process. Rollback changes future behavior only. Past actions, spent resources, evidence and monitor history persist. A disabled optimizer must leave an executable baseline.

## S9. Generate dependencies once and reuse them safely

For a deterministic kernel under a fixed configuration derive a sufficient projection `K`, result `V` and application rule. Prove `K(x) = K(y) ⇒ V(x) = V(y)`. The result includes a relative ordered write patch, outputs, events, dependency changes, fuel and draw effects, failures and monitor inputs. Prove applying the patch to the **current** base agrees with a fresh run and leaves the complement untouched. Equal read values do not justify restoring the old entire state.

Generate `DeltaEval` alongside [the ParIR evaluator](../spec/WrelaIR/ParIR.lean). Use the actual statement semantics and a checked effect summary for each lowered function. Preserve evolving-memory reads in ordered folds. A frozen snapshot is valid only where specified or proved equivalent. Generate one coverage test per constructor, plus mixed-order alias tests.

| Constructor | Minimum dependency obligation |
|---|---|
| `snapshot` | Source ranges, epoch, destination lifetime and overlap. |
| `parMap` | Each invocation's input versions, indices, guards and earlier writes it can see. |
| `parShear` | Address transform, bounds and alias effects in the actual visit order. |
| `parEdgeFlux` | Both endpoints, capacity competitors, edge order, reservations and spill. |
| `parStencil` | Halo, absence, boundary rule and precise version read by each neighbor. |
| `parReduce` | All contributors, identity and ordered intermediate values. |
| `parScan` | Prefix dependencies and carry state until certified reconvergence. |
| `parScatter` | Routing, old and new destinations, collisions, winners and losing writes. |
| `parTopK` | Eligibility, values and tie keys, including possible promotion from outside the prior winners. |
| `parLinearOp` | Operand support, zeros becoming nonzero, scales and rounding order. |
| `coldSlabRead` | Logical key, index, version, failed lookup, decoded bytes and pending edits. |
| `parSpeculate` | Branch guards, validation and discarded effects under the specified commit rule. |
| `clockGate` | Time, phase, first activation and transitions between skipped and executed states. |
| `seqKernel` | Ordered reads and writes, dynamic control, termination, errors and fuel. Use a full dependency barrier if opaque. |

Start with conservative static regions. Refine by traced reads only with a proof that unchanged prior reads force the same control and address sequence. Include anti-dependencies, write order, ranges for negative queries, shape, insertions, deletions, availability, clock and input cursor. Bump affected versions before lookup, also on rollback or reuse of an address. Prevent version wrap and stale identity across restores. Use immutable identity with a proof or exact contents under S6. A hash only selects candidates.

Propagate changes through the affected operations in reference order. Rebuild edges when addresses or branches change. Stop propagation only at equality of the **complete** downstream interface. Keep changed hidden state even if emitted pixels agree. Recompute a whole ordered region when closure is uncertain. Prove the pass by induction over the versioned execution, using the projection and patch lemmas for hits and original semantics for misses. Include dependency maintenance, validation, compaction and dense fallback in R6.

### Counterfactual execution

Use the same representation separately inside each actor's private learned simulator. Fork immutable state and store branch-local changes. Key reuse by owner, model and encoder versions, sufficient belief and context, action, remaining horizon, noise identity, history-dependent objectives, tie order and resource state. Share a deterministic transition without sharing visit counts, exploration bonuses, rewards from another path or random draws. Retain parent-specific PUCT edges and back up once per actual visit in reference order. Sharing prefixes cannot increase independent sample size.

Replay the naive search with the same private draw schedule. Compare every prediction, choice, visit, backup, ledger entry and resulting update. Distinguish equal inputs from equal outputs by chance. A merge of approximately similar beliefs, a changed rollout allocation or a new noise coupling is a new E6 algorithm. A branch never reads latent physical state or commits real effects. A host dependency cache cannot mix minds or leak hit timing into private experience.

### One worked connection between learning and speed

Use S7's sparse model to compile an exact family of related S9 queries. Start with a chain of local transition factors `T_i(x_i,x_{i+1})` over `q` states. A factor can describe a private prediction about the next part of an assembly or the next interval of a procedure. A probe changes one local law. Build a balanced binary tree of interval summaries. At a join with shared variable `y` use

```text
M_[l,r)(x,z) = Σ_y M_[l,m)(x,y) M_[m,r)(y,z)
```

By distributivity, each entry sums the weights of all internal assignments with fixed endpoints. Induct over the tree. On one leaf substitution every interval disjoint from it has identical inputs, so only the leaf and its ancestors need new summaries. Keep the base immutable and release each branch after its last use. For many substitutions recompute the union of affected paths. For wider graphs include every separator variable and measure its cardinality. An omitted remote influence can invalidate the entire result.

With `L` power-of-two leaves a full build takes `L−1` joins and stores `2L−1` tables. A single changed leaf needs `log₂ L` joins and at most `1+log₂ L` new tables. Dense joins use `O(q³)` scalar operations. At `L=4,096` and `q=16`, 1,024 separate single-leaf probes visit 8,387,584 nodes rebuilding from scratch or 21,503 with one full build and 13 nodes per probe. The latter needs 8,191 base tables containing 2,096,896 entries in total. The roughly 390× ratio counts node visits only. Leaves, joins, scoring, normalization and proof costs differ.

Use fixed exact denominators on small tests and price bit growth. For quantized joins preserve the same declared tree and reduction order on hits and misses. A tree with rounded intermediate values can disagree with left-to-right prediction. Require an equivalence proof for a transparent substitution or treat the tree as the new model. This example answers a fixed endpoint query. It cannot replace an adaptive rollout that needs intermediate observations. Compare against prefix and suffix messages, a tuned batched solver and the best S9 baseline. Vary the fraction of probes changing one factor, a whole subchain, all factors or the model itself. Predict the crossover before measuring it.

## S10. Discover exact temporal operators

Mine public, versioned transition definitions for closed families. An untrusted host enumerates candidate supports, invariants and forms, rejects them on counterexamples and submits a proof term or checked certificate. Test affine recurrences, bounded reservoirs, periodic permutations and independent component products before general search. Rank by measured net saving after guard, proof and reuse costs. Forbid access to private program libraries as a source of physics rules.

For a fixed rule `F` over an augmented state containing clocks, inputs, boundary history, trace and monitors, prove `D(x,n) ⇒ J(x,n) = F^n(x)`. Make the certificate partial. Check the domain at the second start when composing, or prove closure. Reject any interval crossing a first stop under S6. A state identity after a cycle can still emit a different trace. The verifier needs the trace decoder and the earliest possible interruption. Check bounds on the duration arithmetic itself.

- For `x ↦ ax+b` modulo `2^32`, composing `(a,b)` then `(c,d)` gives `(ca,cb+d)` in the ring. Square and accumulate from `(1,0)` using bits of `n`. Induct on the bits for logarithmically many pair operations. No division by `a−1` is necessary. This proves a field update only where the law really is modular. Never wrap an S3 inventory.
- For fixed `q ≥ 0`, `0 ≤ x ≤ C` and update `min(C,x+q)`, the endpoint is `min(C,x+nq)`. Debit the actual increase from an available source. For `x < b ≤ C` and `q > 0` the first tick reaching threshold `b` is `ceil((b−x)/q)`. Handle already reached and unreachable cases separately. Split before any earlier change to rate, source, capacity or obligation. Reconstruct accepted subtransfers and heat exactly.
- For independent components require noninterference over the entire interval, including allocation and ordered outputs. Merge traces by the canonical event order. A newly opened channel or shared reservoir can end independence immediately.

### Recursive discovery of faster jumps

Feed verified public operators back into the search vocabulary. Look for repeated sequences of these operators, including mixed durations, and try to replace each sequence with a cheaper formula or reusable summary. Calling a half-duration procedure twice gives a composition proof but still doubles the work. Keep that literal composition as a baseline for the next round.

1. Record immutable versions of the child operators, their order, guards and input slices. Only reference earlier definitions. Reject cycles and invalidate dependent entries when a rule or assumption changes.
2. Check the new implementation against the ordered children and compose their S6 proofs back to the original tick. Preserve intermediate guards, clocks, transfers, ledger entries, decoded events, monitor state and the earliest stop. Prove the intermediate conditions from the start or check them where needed. Split at the first uncertainty and use S6 fallback. An unproved candidate may only propose speculative work.
3. Repeat within a declared search budget. Measure each generation against the best existing verified alternative on unseen traces under R4. Charge mining, rejected proposals, cold starts, verification, first-stop handling, materialization, storage and retuning. Stop expanding a branch when the budget expires or evidence of further savings runs out. Keep the last profitable verified path available.

Use the six existing Phase 44 schedules to consume S6 certificates. The [Phase 44 experiment](WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md#741-recursive-jump-discovery) tests whether recursive discovery adds value beyond a single round.

## S11. Let one individual build an executable model

Use the same `AgentMindV2` throughout. Implement the following representations as bounded private data, evaluated through typed, fuel-metered cartridge code. The agent can invent abstractions and notation. The trusted evaluator continues to enforce S4 and S8. Do not expose a general host compiler, hidden world resets, a solver service or privileged observations.

### Representation and rule discovery

A private hypothesis contains an observation encoder, latent state, a transition program, a predicted observation distribution, possible goals and explicit unknown cases. Include versioned units, variable bindings, uncertainty, exceptions, predictions that failed and the observations supporting each revision. Candidate object identity, topology and goal can all be wrong at once.

1. Infer competing segmentations, correspondences across motion, actuator effects, time scales and possible success cues from ordinary packet histories. Include partial observability, noisy sensors, missing actions and a model in which the presumed task has no such goal.
2. Generate alternative descriptions using typed variables, relations, coordinate changes, equivalence classes, symmetries, invariants, recursion and new operators. Let the agent define new data structures and small languages by composition. Each definition must elaborate into the old bounded evaluator or be rejected. Keep a searchable record of what was supplied at birth.
3. For an observed history `h_t` and chosen action `a_t`, score the next packet **before** updating. One candidate code length is `L(M) + Σ_t −log₂ p_M(o_{t+1} | h_t,a_t)`. Charge transforms, goal assumptions, parameters, exception tables and residuals once. Use the same frozen code and positive escape mass. For live integer code pin a bounded probability table and cost approximation. Preserve the exact evaluation score separately. Goals with identical observable predictions remain unresolved.
4. Simulate rival programs on S9 private branches. Rank complete contingent plans by E3 decision value under a common time and energy allowance. Include direct action, an informative probe, further thought and stopping. No simulated observation is evidence about the real system. Commit only a permitted physical action. Preserve failed forecasts, split a representation on a distinguishing example and invalidate descendants.
5. On a new problem, test the old abstraction against fresh evidence before transferring it. Reuse a rule across appearances and reject it on a familiar-looking exception. Require improved predictions **and** more successful decisions on untouched families. Accurate rendering of irrelevant features can reduce code length without improving action.

**A falsifiable example.** With `n` binary switches, suppose every press applies a fixed XOR mask and has no other effect. The final state is `b ⊕ A x` for starting state `b` and press parity vector `x`. To reach `g` solve `A x = g ⊕ b` over `GF(2)`. For a square system, dense elimination costs `O(n³)` field operations and `O(n²)` bits of coefficient storage, compared with `2^n` possible parity vectors. At `n=100` the latter is about `1.27×10^30`. Count inference, representation invention, failed probes and physical moves separately. One consistent solution need not minimize actions. A null space leaves a further optimization problem.

Use unreachable goals, rank deficiency, redundant controls, hidden state, nonlinear pair effects and a switch whose mask changes after a delay. Require abstention or model revision when superposition fails. A finite number of positive trials cannot establish linearity in every context. Keep this solver and its vocabulary out of the independent agent's initial library. Compare learned structure with an evaluator-only solver and a matched generic search. This toy family illustrates possible savings and does not model the distribution of ARC tasks.

### Proof, conjecture and personal notation

Maintain distinct statuses for conjecture, empirical fit, refuted statement, verified conditional theorem and physical applicability. Each formal statement has explicit binders, types, domain, definitions and hypotheses. Retain maps from personal marks to terms. A theorem about a candidate model inherits its hypotheses when applied to a machine. A physical observation can refute the model without invalidating a theorem.

Search forward from available facts and backward from a goal. Group failed derivations by unsatisfied subgoal. Propose an intermediate lemma, auxiliary construction, invariant, induction variable or stronger statement. Search small models for counterexamples before spending the larger proof budget. Generalize a recurring argument only with explicit side conditions. Track an acyclic dependency graph. A conjecture may guide search but cannot close another proof until independently proved. Count invalid terms, dead ends and unused lemmas.

For a first task, infer a parity invariant from a mechanism, formalize when the goal is unreachable and propose a modification that breaks the invariant. Test on an unfamiliar geometry. Require the proof and the physical prediction separately. Include false statements differing by a single quantifier and apparent invariants broken by one boundary case.

**Authority.** Use the existing powered proof desk in admitted worlds. Submit a closed proof object against a pinned problem and imports. Return only the declared physical valid or mismatch signal at a charged cadence. The public verifier supplies no tactics, intermediate goals or suggested terms. Use fixed public timing classes independent of private failure position. Timeouts and unsupported submissions remain distinct in the external log. A private learned checker has no certification authority.

Replay accepted terms independently with the pinned Lean kernel, audited dependencies and allowed axioms. Reject new axioms, unfilled goals, hidden imports, changed targets, circular support and inconsistent supplied premises where detected. Audit equivalence to the original statement and its intended domain separately. Freeze the problem before search. Record any human formalization. A human translation earns an assisted result. An agent-originated conjecture needs a separate novelty review under G5.

## S12. Improve the method of learning

In voluntary study or sleep, draw exercises from mistakes, forgotten skills, rival predictions, alternative representations and combinations of old ideas. Generate solvable instances from witnessed constructions, remove hints, vary constraints and include false conjectures and impossible goals. The agent sees only evidence available to it. Its private generated answers require explicit justification. Prevent self-confirmation by separating simulated rehearsal, measured physical evidence and independent proof.

For a candidate permitted update rule `U` and a common budget `B > 0`, evaluate normalized learning progress using E3. On the preregistered grid `0=c₀<…<c_m=B` with task score `P_i∈[0,1]`, define

```text
J_task(U) = Σ_i (c_{i+1}−c_i)(P_i+P_{i+1}) / (2B)
J(U)      = mean over assigned independent task families of J_task(U)
```

This is the exact integral of the piecewise linear interpolant divided by `B`. Its range is `[0,1]`. Pin the grid and scoring rule to prevent selective sampling. Full performance throughout gives 1. A linear climb from 0 to 1 gives 1/2. Separate a higher starting score from a faster acquisition rate using paired fresh starts, early checkpoints, time to criterion and retention. Charge design work in the integrated trial. Report conditional deployment cost separately.

At a decision point estimate the benefit of another bounded computation from earlier prediction and decision errors. Compare expected value after computing and acting from the then-current world with acting now, including delay, stale observations, foregone opportunities and energy exactly once. Estimate the continuation value on separate trials from selection. Maintain a small paid exploration allocation and enforce hard interrupts. The world advances during thought. Preserve appointments, sleep, E5 monitors and bodily state. After a deadline inspect the new evidence and authorize a new step or abandon the goal. A project can last decades through persistent notes and revalidation. A single search cannot renew itself indefinitely.

Constrain edits to S8 and Layer A. Keep the self-generated curriculum separate from blind evaluation. Compare two successive improvements on later unseen families and earlier retained skills. A positive replay score, an extra hour of compute or a copied solution cannot qualify as improved learning.

## Reproducible arithmetic checks

Save the following block to a temporary `FrontierExamples.lean`. Run `lean /path/to/FrontierExamples.lean` from `spec/` using the repository toolchain. These checks cover the Euclidean division step, adjacent increments, closure, the rounding counterexample, the width inequality and the numerical iteration. They also prove the width bound for arbitrary lists of at least 2,642 valid updates and check the packed index arithmetic. Encoding validity, end-to-end refinements and performance remain implementation obligations.

```lean
import Std

namespace FrontierExamples

theorem credit (p q g : Nat) (hq : 0 < q) (hg : 0 < g) :
    let n := p*g + 3276800000*q
    let d := q*g
    d * (n / d) + n % d = n ∧ n % d < d := by
  intro n d
  exact ⟨Nat.div_add_mod n d, Nat.mod_lt n (Nat.mul_pos hq hg)⟩

def lane (a b x : Int) : Int :=
  max (-32768) (min 32767 ((a*x)/32768 + b))

def unitSteps (f : Int → Int) : Prop :=
  ∀ x, f (x+1) = f x ∨ f (x+1) = f x + 1

theorem adjacent (a b : Int) (lo : 0 ≤ a) (hi : a ≤ 32700) :
    unitSteps (lane a b) := by
  intro x
  unfold lane
  rw [Int.mul_add, Int.mul_one]
  omega

theorem compose (f g : Int → Int) (hf : unitSteps f) (hg : unitSteps g) :
    unitSteps (g ∘ f) := by
  intro x
  simp only [Function.comp_apply]
  rcases hf x with h | h
  · exact Or.inl (congrArg g h)
  · rw [h]
    exact hg (f x)

theorem rounding :
    lane 24576 0 (lane 24576 0 2) = 0 ∧ lane 18432 0 2 = 1 := by decide

theorem width (a b x y : Int) (lo : 0 ≤ a) (hi : a ≤ 32700) (h : x ≤ y) :
    0 ≤ lane a b y - lane a b x ∧
    lane a b y - lane a b x ≤ (32700 * (y-x) + 32767) / 32768 := by
  have hb := Int.mul_le_mul_of_nonneg_right hi (show 0 ≤ y-x by omega)
  have hn := Int.mul_nonneg lo (show 0 ≤ y-x by omega)
  rw [Int.mul_sub] at hb hn
  unfold lane
  omega

def limit : Nat → Nat → Nat
  | 0, w => w
  | n+1, w => limit n ((32700*w + 32767) / 32768)

set_option maxRecDepth 6000 in
set_option maxHeartbeats 2000000 in
theorem thresholdCount : limit 2642 65535 = 481 := by decide +kernel

#print axioms thresholdCount
#print axioms credit
#print axioms adjacent
#print axioms compose
#print axioms rounding
#print axioms width

def run (steps : List (Int × Int)) (x : Int) : Int :=
  steps.foldl (fun z ab => lane ab.1 ab.2 z) x

theorem runWidth (steps : List (Int × Int))
    (ok : ∀ ab ∈ steps, 0 ≤ ab.1 ∧ ab.1 ≤ 32700)
    (x y : Int) (w : Nat) (lo : x ≤ y) (hi : y - x ≤ (w : Int)) :
    0 ≤ run steps y - run steps x ∧
    run steps y - run steps x ≤ (limit steps.length w : Int) := by
  induction steps generalizing x y w with
  | nil => simp [run, limit] <;> omega
  | cons ab rest ih =>
    have ha := ok ab (by simp)
    have h := width ab.1 ab.2 x y ha.1 ha.2 lo
    change 0 ≤ run rest (lane ab.1 ab.2 y) - run rest (lane ab.1 ab.2 x) ∧
      run rest (lane ab.1 ab.2 y) - run rest (lane ab.1 ab.2 x) ≤
        (limit rest.length ((32700*w + 32767)/32768) : Int)
    exact ih (fun a ha => ok a (by simp [ha])) _ _ _ (by omega) (by omega)

theorem plateau (n : Nat) : limit n 481 = 481 := by
  induction n with
  | zero => rfl
  | succ n ih => exact ih

theorem splitLimit (n k w : Nat) :
    limit (n+k) w = limit k (limit n w) := by
  induction n generalizing w with
  | zero => simp [limit]
  | succ n ih =>
    rw [Nat.succ_add, limit]
    exact ih ((32700*w + 32767)/32768)

theorem longBlock (steps : List (Int × Int))
    (ok : ∀ ab ∈ steps, 0 ≤ ab.1 ∧ ab.1 ≤ 32700)
    (hn : 2642 ≤ steps.length) :
    run steps 32767 - run steps (-32768) ≤ 481 := by
  have h := (runWidth steps ok (-32768) 32767 65535 (by decide) (by decide)).2
  have eq : steps.length = 2642 + (steps.length - 2642) := by omega
  rw [eq, splitLimit, thresholdCount, plateau] at h
  exact h

theorem packedPosition (z i : Nat) (hz : z < 65535) (hi : i < 481) :
    z / 128 + i < 992 ∧
    128 * ((z / 128 + i) - i) + z % 128 = z := by omega

theorem packedBytes : 16 + 9 + 481*7 + 992 = 548*8 := by decide

#print axioms longBlock
#print axioms packedPosition
#print axioms packedBytes

end FrontierExamples
```

### Additional checks for reuse, jumps and world scale

Run this block as a second standalone Lean file with the pinned toolchain in `spec/`. It proves a composition rule conditional on sound accepted calls, a sufficient-projection lemma, a bounded reservoir endpoint and integer identities for page cuts, inventory, a delay channel and the midpoint spring. The spring result assumes the exact discrete equations and does not guarantee that an integer solution exists. The proofs do not establish S9 dependency completeness, a concrete S6 monitor, S3 physics or any timing result. Those need separate witnesses.

```lean
import Std

namespace FrontierScale

-- A local state can include a persistent event rope, spent fuel and monitor state.
def run {α : Type} (f : α → α) : Nat → α → α
  | 0, x => x
  | n+1, x => run f n (f x)

theorem appendRun {α : Type} (f : α → α) (n m : Nat) (x : α) :
    run f (n + m) x = run f m (run f n x) := by
  induction n generalizing x with
  | zero => simp [run]
  | succ n ih => rw [Nat.succ_add, run, run, ih]

def twice {α : Type} (j : α → Option α) (x : α) : Option α :=
  (j x).bind j

theorem checkedDouble {α : Type} (f : α → α) (n : Nat) (j : α → Option α)
    (sound : ∀ x y, j x = some y → y = run f n x)
    (x y : α) (h : twice j x = some y) : y = run f (n+n) x := by
  rw [appendRun]
  unfold twice at h
  cases hj : j x with
  | none => simp [hj] at h
  | some z =>
    rw [← sound x z hj]
    exact sound z y (by simpa [hj] using h)

-- An unchanged sufficient projection permits reuse of this pure result.
theorem reuse {α β γ : Type} (key : α → β) (kernel : α → γ)
    (ev : β → γ) (sufficient : ∀ x, kernel x = ev (key x))
    (x y : α) (same : key x = key y) : kernel x = kernel y := by
  rw [sufficient x, sufficient y, same]

-- The precondition cap is fixed for the block. Discharge never goes negative.
def pump (cap q x : Nat) := min cap (x + q)
theorem pumpRun (cap q n x : Nat) (hx : x ≤ cap) :
    run (pump cap q) n x = min cap (x + n*q) := by
  induction n generalizing x with
  | zero => simp [run] <;> omega
  | succ n ih =>
    rw [run, ih (pump cap q x) (Nat.min_le_left cap (x+q)), Nat.succ_mul]
    unfold pump
    omega

theorem signedAddress (x : Int) :
    x = 16 * (x / 16) + x % 16 ∧ 0 ≤ x % 16 ∧ x % 16 < 16 := by omega

theorem splitBudget (n a b : Nat) (h : a+b ≤ n) :
    a + b + (n-a-b) = n := by omega

-- Prefix differences are signed. Physical acceptance still requires nonnegative transfers.
def stock (P : Int → Int) (d t : Int) := P t - P (t-d)

theorem channelBlock (P : Int → Int) (d t n : Int) :
    stock P d (t+n) + (P (t+n-d) - P (t-d)) =
    stock P d t + (P (t+n) - P t) := by
  unfold stock
  omega

-- For an exact midpoint step the corresponding integer identities suffice.
theorem workBalance (m k x x₁ v v₁ F dt : Int)
    (force : 2 * F = -(k*(x+x₁)))
    (impulse : m*(v₁-v) = F*dt)
    (distance : 2*(x₁-x) = (v₁+v)*dt) :
    m*(v₁*v₁-v*v) + k*(x₁*x₁-x*x) = 0 := by
  calc
    _ = m*(v₁-v)*(v₁+v) + k*(x+x₁)*(x₁-x) := by grind
    _ = F*(2*(x₁-x)) + k*(x+x₁)*(x₁-x) := by rw [impulse, distance]; grind
    _ = (2*F + k*(x+x₁))*(x₁-x) := by grind
    _ = 0 := by rw [force]; grind

#print axioms channelBlock
#print axioms workBalance

#print axioms checkedDouble
#print axioms reuse
#print axioms pumpRun
#print axioms signedAddress
#print axioms splitBudget

end FrontierScale
```

### Additional checks for representation and learning

Use a separate Lean file. Starting from zero, each of two switches toggles an adjacent pair of bits. Even parity is necessary and sufficient for reachability. A third single-bit switch breaks that restriction. A separate bound covers one weighted trapezoid with scores scaled to `[0,n]`. Summing that bound and dividing by `2 n B` for `n,B > 0` gives the S12 upper bound. These are evaluator fixtures. They say nothing about whether an agent can find the invariant by itself.

```lean
import Std

namespace FrontierResearch

-- Toggle adjacent pairs. This is evaluator data only.
def applyMasks (a b : Bool) : Bool × Bool × Bool := (a, a ^^ b, b)

theorem evenReach (x y z : Bool) :
    (∃ a b, applyMasks a b = (x,y,z)) ↔ (x ^^ y ^^ z) = false := by
  cases x <;> cases y <;> cases z <;> decide

def withExtraSwitch (a b c : Bool) : Bool × Bool × Bool := (a ^^ c, a ^^ b, b)

theorem changedRule :
    ¬ (∃ a b, applyMasks a b = (true, false, false)) ∧
      withExtraSwitch false false true = (true, false, false) := by decide

theorem trapezoidWeight (a b n : Nat) (ha : a ≤ n) (hb : b ≤ n) (w : Nat) :
    w * (a+b) ≤ w * (2*n) := Nat.mul_le_mul_left _ (by omega)

#print axioms evenReach
#print axioms changedRule
#print axioms trapezoidWeight
end FrontierResearch
```
