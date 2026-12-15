# Frontier world scale and physical complexity

[Plan](WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md) · [Semantics](WRELA_FRONTIER_SEMANTIC_CONTRACTS.md) · [Experiments](WRELA_FRONTIER_EXPERIMENT_PROTOCOLS.md) · [Resources](WRELA_FRONTIER_RESOURCE_MODEL.md) · [Grand challenge](WRELA_FRONTIER_GRAND_CHALLENGE.md) · [Browser](WRELA_FRONTIER_BROWSER_PLAYTESTS.md) · [Compiler handoff](WRELA_FRONTIER_COMPILER_READINESS.md) · [Planetary physics](WRELA_FRONTIER_PLANETARY_PHYSICS.md)

**A river diverted in one valley should change what a downstream community can grow, build, transport and teach, even while nobody is watching.** Use that experiment to tie scale to agency. A large seed, a scenic horizon and many material names are insufficient.

These are proposed qualification profiles. Preserve the original dense reference, Phase 43 population, single-GPU constraint, 20 Hz proper time and 21 raw actions. The world grows by adding interacting regions and constructible physical mechanisms. No agent receives a map, causal graph, global inventory, blueprint or destination command.

## W1. Define the world before choosing a scheduler

Keep two versioned cartridges with separate claims.

- **Uniform reference.** Preserve the existing rules on fixed grids. Use eagerly evaluated small domains to test exact schedules, physics and calibration. Retain all existing gates.
- **Multiscale world.** Define the physical state as a partition into nonoverlapping cells of different sizes, plus local surfaces, assemblies, fields, travelers and exchanges. Cell resolution, time laws, dormant summaries and refinement rules are part of the pinned scientific model. Define its eager serial transition first. Require S1–S6 exactness against that transition. Compare physical fidelity to the uniform model in W6.

Neither GPU memory pressure, viewer position, render distance, measured load, cache policy nor whether a human opens a window can change the partition. An agent's actual arrival, an approaching flood, a growing structure or a physical measurement can require detail under a deterministic rule. Mere inspection is read-only. Never erase an unfavorable event by coarsening. If an optimization claims the original fine trajectory, independently prove the S6 equivalence, including recoverable state and events.

| Qualification | Horizontal extent per side | Vertical span | Required evidence |
|---|---:|---:|---|
| Oracle | 64 m | 64 m | Eager 64³ reference, all seams, opposed flows, one full split and merge. |
| Basin | 4,096 m | 1,024 m | One connected watershed, eight separated worksites and a measured upstream intervention. |
| Region | 262,144 m | 16,384 m | At least eight distinct catchments, 64 concurrent local sites, travel, persistent works and a seasonal forcing cycle. |
| Continental | 16,777,216 m | 16,384 m | 1,048,576 interacting regional columns, 64 simultaneous detailed sites and the W6–W7 trials on one connected map. |

Use the oracle in 39.5, the basin in 40, the region in 41–43 and the continental profile in 44. Small fixtures use cropped, aligned portions of the hierarchy with explicit boundaries. They need no out-of-domain parent inventory. Rehearse the full address layout and regional sweep early. These are different workloads. The browser may stream a bounded view into the same history. Report local-only and offline profiles separately. Never combine their scores.

## W2. Address by region and refine by physical need

**These are the planar controls.** [P1](WRELA_FRONTIER_PLANETARY_PHYSICS.md#p1-one-planet-and-one-clock) defines the connected globe. Use W2 coordinates inside bounded charts. Cross faces through explicit spherical neighbors and rotations. Measure surface area, gravity, volume and transport in physical units.

Use a finite planar domain. Choose closed lateral boundaries, a declared sky exchange and a bedrock floor. Pin any other boundary law as a different profile. Do not wrap neighbors across an edge by integer overflow. The continental box spans `[−2²³,2²³)` m on both horizontal axes and `[−2¹³,2¹³)` m vertically.

1. Start with 1,024 × 1,024 columns each 16,384 m wide. Divide each into 16 strata of 1,024 m. These are coarse control volumes. Store integrated quantities and a checked description of internal terrain and drainage. An occupied surface can cut a stratum.
2. Split a cell horizontally into four children four times to reach a 1,024 m cube. Then allow ten octree divisions to 1 m. Select branches independently. Promote the last 16 m cube to a dense 16³ page when beneficial. Neighbor lookup must handle unequal resolution. Balance neighbors to at most one split per face per axis or explicitly enumerate the finer subfaces.
3. Keep coarse indices and level tags separate from local [Morton indices](../spec/WrelaLang/Topology.lean). Use mathematical floor for negative coordinates. At −1 m the 16 m page is −1 with local index 15. Biasing global meter coordinates takes 24, 24 and 14 bits. That 62-bit leaf address omits level, face, version and actor identity. Never stuff those into spare bits without a layout proof.
4. Keep a split integer origin and local metric pose for navigation. Rebase at seams without a rounded world-coordinate round trip. Use separate local millimeter or finer charts for workpieces. A surface patch has a parent transform, bounded extent, scale, material inventory and contents. Spatial refinement never creates a free instrument, manufacturing precision or extra energy.
5. Enforce ownership using a half-open cover. An ancestor and descendant never own the same material simultaneously. Keep aggregate parent columns as derived views. A body crossing pages has one authoritative owner and read-only replicas. Hand off its identity, constraints and in-flight work atomically.

### Generating a coherent continent

Key the initial terrain by version, seed, scale, coordinate and field. Condition local generation on the parent inventory and shared face data. Generate coarse ridges, basins, drainage outlets, coastlines and strata before adding local relief, caves and deposits. Share an orientation-independent key for each face. Use a deterministic drainage forest with a strict descending rank to an outlet or a declared closed basin at initialization. Runtime erosion and construction can change drainage. Recompute affected connectivity, including depressions and backflow. A generated rank cannot impose a permanent direction of flow.

Generate correlated geology, rainfall, soil depth, exposure and transport costs. Require both useful correlations and held-out counterexamples, such as dry sites with similar-looking vegetation. Test generation in reversed order, in parallel, from empty cache and after restoring changed terrain. A seed regenerates only the unchanged baseline. Preserve every excavation, planting, inscription, device and channel modification as canonical state or a proved lossless delta.

## W3. Conservative refinement and exchange

For every extensive inventory `X` and split into children `i` require `Σ X_i = X_parent`. Use exact apportionment with S3 capacities. Split actual species or formula units. Derive element totals, concentration, pressure, temperature and other intensive quantities afterward. Partition momentum and account for kinetic, gravitational and stored strain energy. Reject a proposed split that cannot pay for a proposed velocity profile or height difference. Resolve it by a deterministic admissible reconstruction or a finer preexisting representation. Never patch a deficit with unrecorded heat.

Require `restrict(prolong(c)) = c` for every admitted coarse record, including any retained moments. In general `prolong(restrict(f)) ≠ f`. Two children with inventories `(4,0)` and `(0,4)` have the same total but differ at the outlet. Preserve the difference with a residual, keep the children, or use only the explicitly calibrated coarse physical law. Never average away private journals, agents, constructed artifacts, writing, ownership, unstable contacts or pending obligations. Keep long-lived exact objects as independent, location-indexed records even on coarse terrain.

For geometry-dependent demands use this order at a tick boundary.

1. Deliver due messages and compute refinement requests from committed physical state. Include swept contact paths, reaching and sensing distances, active gradients, deadlines and possible new neighbors. Predict the margin from a proved dependency bound over the interval to the next check. If no finite bound applies, synchronize or refine before the read.
2. Union and balance requests in a canonical order. Specify enter and exit thresholds and a minimum stable dwell time in proper ticks. Include these counters in replay state. Abort the tick before any visible effect if required detail cannot be represented. Page, serialize or expand storage and retry. Report a capacity failure if necessary. Never silently change resolution.
3. Resolve all cross-scale exchanges in the finest common physical face partition and scheduled time intervals. A face key includes both canonical endpoints, subface, transfer kind and half-open interval. Give each accepted transfer a single owner. Fine debits and coarse credits must sum to opposite values. Never evaluate an independent coarse transfer on the same face.
4. Across unequal clocks, reserve source units and receiving capacity on each accepted substep. Move the payload to a counted transit store until receipt. A receiver cannot spend a future credit. Synchronize early on any threshold or incoming event that could affect the slow step. Reconcile reservation, face and transit sums before merging children or evicting a page.
5. Commit the S3 ledger, events, provenance, stop monitors and updated cover together. Check interruption before and after each transfer. Replaying a completed transfer has no second effect.

**Small witness.** A coarse source has 13 units and the fine side offers capacities `[2,0,7,1]`. Under requests saturating those capacities accept ten, leave three and put ten in transit. After delivery the transit balance is zero. Repeat with split and merge at the deadline, a duplicate delivery, an invalid child address and a full destination. Reject double credit even when a later opposite mistake restores the global total.

## W4. Make distance, weather and work matter

Use the same integer transfer and event machinery across scales. Freeze units, reference trajectories and domain limits for each mechanism. Keep coefficients and capabilities out of evaluator-controlled rewards.

| Coupled processes | Canonical state and transfer | What an agent can change |
|---|---|---|
| Sky, terrain and water | Seasonal and diurnal forcing, wind transport, cloud water, vapor, precipitation, snow, soil water, groundwater and runoff. Debit phase heat and account for open-sky exchanges. | Shade a surface, collect rain, build a cistern, dig a drain, redirect runoff or measure evaporation. |
| Ground and living landscape | Layered rock, sediment, dissolved minerals, soil depth, water table, light, seed dispersal, plant competition and decay. Preserve elements through growth and decomposition. | Move seeds and soil, terrace a slope, restore ground cover, expose stone or reshape a channel. |
| Coasts and movement | Buoyancy, displaced water, drag, currents, load, wind and finite transport capacity. Exchange force and work with the surrounding medium. | Shape a float, build a bridge or landing, route goods, place markers and compare travel costs. |
| Workshops and power | Rigid parts, compliant connections, friction, belts, axles, fluid pressure, capacitors, relays, heat loss, wear and failure. | Assemble a pump, loom, mill, press, clock or feedback regulator from generic contact and material laws. |
| Instruments and communication | Local optical surfaces, occlusion, sound delay, resonances, marks, movable scales and finite signal energy. | Build a gauge, sightline, signaling station or public record. Carry a measurement or a design to another workshop. |

Define a physical connection through conjugate quantities and a conservative transfer. Examples include force times displacement, torque times angle, pressure times displaced volume and potential times charge. Convert to a common exact energy quantum. In a closed assembly require `work_in + stored_before = work_out + stored_after + dissipated`. Here stored energy excludes the dissipated heat. Credit that heat once in S3. Enforce momentum and angular impulse at contacts, including supports and external reservoirs. Resolve simultaneous constraints under a pinned integer rule. Reject negative inventories, cyclic free work, creation of charge or extra motion from substep reordering. Charge all travel and maintenance.

A calibrated example for a water lift is `useful work = mass × gravity × height gain`. At the chosen test gravity 10 m/s², lifting 5 kg by 2 m costs 100 J. With 160 J delivered and no other storage change, account for 60 J of losses. Demand the same conservation after changing the gearing. Score delivered water at the specified height over a full cycle, including resets and resource depletion. No `Pump`, `Bridge` or `Irrigate` command exists.

Use fast local steps for contact and actuator effects. A candidate regional exchange interval is 4,096 ticks or 204.8 s. Prove advection, propagation, capacity and stability limits on each actual cell before using it. For an explicit upwind transport step on a rectangular grid with constant velocity components, require `Σ_d |v_d| Δt/Δx_d ≤ 1` so the retained coefficient is nonnegative. At this interval a horizontal speed of 80 m/s or vertical speed of 5 m/s alone uses the entire coarse-cell allowance. A simultaneous combination requires subdivision. Treat waves, diffusion and reactive transitions under their own bounds. Include known forcing changes even without observers.

### First executable transport law

Start with a passive nonreacting constituent in a fixed carrier. This gives a small solvable calibration case before coupling sediment, heat and phase changes. Let `X_i` denote the integer amount in volume `V_i > 0`. On each oriented outward subface `f` use area `A_f` and the **same** signed normal speed as the neighbor with opposite sign. For an interval `Δt` form the rational proposal

```text
λ_if = max(v_if,0) A_f Δt / V_i
Q_if = X_i λ_if
X_i' = X_i − Σ_f q_if + Σ_f q_neighbor→i
```

Use exact compatible length and time units. Require `Σ_f λ_if ≤ 1` per cell, including all outward subfaces. This gives a nonnegative retained quantity in the rational step. For a closed balanced velocity field with equal incoming and outgoing carrier volumes per cell, uniform concentration is a fixed point of that rational step. It need not be fixed by independent integer rounding.

For the integer reference, first take floors of the rational offers. Distribute exactly `floor(Σ Q_if)−Σ floor(Q_if)` additional units by descending fractional part and a canonical rotating tie key. Then apply S3 destination limits. Debit only accepted amounts and carry in-flight transfers under W3. In a closed box the accepted transfers telescope exactly when transit is counted. Without capacity rejection each offer differs by less than one quantum from the rational offer. That local bound says nothing about cumulative drift or the progress of repeated subquantum transfers. Test a long slow trickle. For that regime accumulate fractional entitlement on conserved face histories with a proved bound, or use a finer physical quantum and requalify. Never let stale credit move material from an empty source.

As a reference pulse use a one-dimensional line with constant positive flow, Courant fraction 1/2 and initial mass `2^k` in one cell. Keep boundaries farther than `k` cells away. At step `j ≤ k` the exact mass at offset `r` is `2^(k−j) × binomial(j,r)` for `0 ≤ r ≤ j` by Pascal's recurrence. Every outgoing half is integral before the final step. At `k=4` require `[1,4,6,4,1]`. Repeat through a partition boundary with equal physical cells and then use W6 for unequal cell sizes. A fast implementation can evaluate the closed form only if all intermediate obligations are also met.

### Make construction open-ended

Represent a mechanism as a graph induced by actual contact geometry, materials, constraints and assembly history. Ports carry signed transfers with units, limits, failure thresholds, storage and wear. A contact appears or vanishes through motion and material changes. A library of named machines cannot determine function. Use the same interaction laws for a hand tool, a remote linkage and a feedback-controlled structure.

For a first coupled fixture let `x` be a spring displacement, `k ≥ 0` its stiffness and `x'` the next displacement. Use `U(x)=kx²/2` and the interval force `−k(x+x')/2`. Then `F(x'−x) = U(x)−U(x')` exactly with widened rational products. For a mass `m > 0` check `m(v'−v)=F Δt` and `x'−x=(v'+v)Δt/2`. Multiplying gives the matching kinetic energy change. Test rest, reversal, a loaded cycle and a damped cycle. If a quantized solution cannot satisfy the balances, use a checked representable microstep or a specified conservative discrete law with an explicit residual store. Never accept an unexplained energy increase. Include the physical support when checking momentum.

Require a deterministic bounded solver, exact acceptance predicate and an admissible failure transition for contact islands. Freeze how failed motion, remaining work, stress and time advance. Split disconnected assemblies only after checking coupling through supports, air, water, sound and supply. Couple the spring fixture to a load and a valve developed from contact and pressure. Vary sign, leverage and timing. Require a fresh configuration to work when rearranged by an agent.

## W5. Avoid evaluating an ocean of empty cells

- Keep immutable initial fields, mutable sparse changes, event queues and durable objects separate. Use an indexed hierarchy of next activation times, exact incoming transfers and conservative bounds on first possible influence. Process same-time events in canonical order. Use two-word times and the S6 monitor continuation.
- Compile S9 dependencies for cell updates, assembly constraints, long-range visibility and observer queries. Invalidate a negative lookup when a new object enters an empty region. Bound effects of remote changes on sky, reflected light, water, sound and connectivity. A global input can force a global update.
- Use time-indexed analytic forcing only when it yields the declared exact inputs and ledger integrals. Batch equal-phase independent cells. Use S10 checked jumps for unchanged spans, periodic transport and closed local processes. A cold region with an unresolved outflow or future observer must supply the exact needed history before the first influence.
- Keep coarse parents and far-field rendering caches derived from committed state. Query visibility hierarchically for sightlines over water or between ridges. Preserve sensor limits, shadows and S5 output tolerances. Render distance cannot create sensory information.
- Stream tasks over the one device in §6.3.1. Factor independent regions by their true dependency cones. A barrier at every world tick is the safe fallback. Include host sorting, paging, wake storms, recovery and verification in elapsed time. Use [R7](WRELA_FRONTIER_RESOURCE_MODEL.md) before raising occupancy.

### Different horizons in one history

Try one-tick proposals for active conversation, 1–16 ticks for construction, 16–256 for a workshop, 256–16,384 for travel, thousands for growth and millions for geology. These are lengths to test. Every site keeps the same physical clock. For an interval of transitions `[t,t+n)` cap the endpoint at the earliest transition with an unresolved incoming influence, outgoing obligation, read, shared write, interaction, refinement or monitor decision. A proved exact boundary stream or S6 summary can resolve an obligation. Without positive lookahead process the shared tick in canonical order. Merge mutually dependent sites when necessary.

Test a distant traveler changing a boundary one tick before, on and after a proposed endpoint. Also trigger a global detector mid-interval. Compare with eager execution through the earliest stop, including every in-flight transfer. A site may prepare later states privately. Publish only the longest gap-free prefix verified across all sites, input streams, ledgers and monitors. Roll back any excess work before exposing a result.

### Jump across an active route

Start with a restricted **moving** case. A sealed conduit of fixed length and velocity has integral travel time `d ≥ 1` ticks. Its eager law is a queue of `d` slots. At boundary `t` deliver accepted amount `u[t−d]` and then admit `u[t]`. Freeze prehistory for negative indices. Require available source, reserved destination, a verified flow regime and a complete ledger for driving work, energy and contents. This is a calibration law for fixed transport. Free-surface rivers and pressure waves need their own physics.

Let `B[t]` be stock immediately before delivery. Define `P(b)−P(a) = Σ_{a≤s<b} u[s]` on signed indices with `P(0)=0`. Then

```text
B[t] = P(t) − P(t−d)
B[t+1] + u[t−d] = B[t] + u[t]
delivered over [t,t+n) = P(t+n−d) − P(t−d)
```

Store maximal equal runs of the complete payload with start times and prefix totals. A queue slice is a shifted input slice, so it retains **order** as well as inventory. Split at the union of each input change, its delayed copy, external events and first possible violations. Between breakpoints stock is affine. Check both endpoints for capacity and descend to the first threshold if needed. A single missing pressure, temperature, wear, monitor or visible state proof forces a shorter interval or eager replay. A change in speed must restore the actual ordered contents before continuing.

At 2 m/s, a 16,384 m reach takes 163,840 proper ticks. Seven such reaches cover 114,688 m in 1,146,880 ticks with immediate legal handoff, plus any separately modeled dwell. For `k` runs an indexed interval lookup costs `O(log k)` plus returned runs and all required checks. When every payload differs the representation can cost more than the queue. Compare to an optimized eager ring buffer. Test an upstream pulse, simultaneous arrival and departure, a full sink, a mid-route opening and a restore one tick before delivery. Report complete throughput on the coupled system. This fixture cannot substitute for W7's watershed.

## W6. Separate numerical fidelity from execution parity

**Exact qualification.** Require identical canonical results between eager and scheduled execution of the same profile. Cover clocks, seams, halos, simultaneous flows, edits, long absences, false cache hits, observer changes and archive recovery. Randomize page size, residency, execution order and camera path independently. Force the optimized path to run at least once, then force its rejection. Compare the complete S6 trace on small worlds and check every interval witness on long runs.

**Model qualification.** Run nested uniform and multiscale basins with the same forcing, initial extensive totals, observation points and imposed actions. Restrict both to a common measurement grid. Test resting water, a traveling pulse, a rain shadow, a seasonal freeze, a dry channel, a released store, a moving load and a persistent hand-built device. Translate each fixture across a partition seam. Refine space and time separately. Look for drift at phase changes, delay bias and artificial barriers.

For nonnegative reference field `x` and candidate `y` on the same cells use `Σ |x−y| / max(Σ x, one quantum)` on extensive totals. For an empty reference publish absolute spurious mass too. For signed fields use `Σ |x|` in the denominator. Register scales and tolerances before running. Initial engineered-fixture targets are ≤1% field error for nonempty smooth transport tests, arrival within one common sampling interval, ≤2% relative error in nonzero useful work, and zero invented connections, ledger defects or lost durable objects. Require exact zeros for the dry and inactive controls where the physical law prescribes them. Measure front position separately on discontinuities. Leave any failed regime unqualified. Compare distributions across independent lineages for long chaotic histories. Never describe a calibrated match as bit-exact uniform physics.

## W7. Demonstrate scale through consequences

Require all of the following in the continental campaign, alongside G1–G6. Set the task conditions in the evaluator. Keep routes, causes and solution methods hidden. Use a physically reachable pilot before freezing distances and time budgets.

1. **A working continent.** Touch every regional column through a checked complete sweep, including its exchanges or certified inactivity. Over one full seasonal cycle require nonzero transfers across at least 100,000 distinct intercolumn faces in a single connected component. Count each geometric face once even if it carries several species or time steps. Publish flux magnitudes and the proportion above a preregistered physically useful minimum. Count only faces above that minimum toward the connected component. Sustain 64 physically occupied sites with disjoint 64³ one-meter interiors for at least 100,000 consecutive ticks. Each must perform real scored physical work. Report active sites, fine cell-ticks and effects on distant states. Scenery, replicated worlds and empty allocations earn no credit.
2. **An unseen watershed.** Start a controlled diversion upstream. Track a signed difference in downstream discharge across at least four regional boundaries over a route of at least 100 km. Use an unchanged fork, a sham edit and a disconnected basin. Register a positive arrival window and minimum effect from calibration. Require unchanged downstream history before first possible influence and conservation afterward. Observe neither site during the intervening interval in one replay.
3. **Persistent infrastructure.** Operate an agent-built mechanism for a simulated season while its builders are absent. Revisit after eviction and restore. Measure useful output, wear, failure, maintenance and the transmitted effect. Verify an altered mechanism under the same load. No free regeneration on wake.
4. **Transport and transfer.** Agents move a time-sensitive physical load or a measurement along a route of at least 100 km using landmarks or their own instruments. Change a crossing or weather regime. Test replanning and delivery, including communication delay and transport costs. Do not grant remote inventory access or teleportation.
5. **A new use for an old discovery.** Require one independently discovered process to join at least three physical subsystems and operate in a region with different conditions. Remove each required link in a matched fork. A renderer label or a prebuilt object never earns credit. Require transfer to a fresh population through G3 and synthesis through G4.

Publish separate counts for spatial extent, physically updated regions, certified skips, durable modifications, connected mechanisms, agents with real interventions, and replicated remote consequences. Use [E7](WRELA_FRONTIER_EXPERIMENT_PROTOCOLS.md) to distinguish added complexity from increased travel time.

## W8. Generate materials, instruments and new kinds of machinery

**Test whether making one tool makes a new observation possible.** Require a sequence in which an instrument reveals a distinction, that distinction supports a prediction, and the prediction permits a better instrument or a new machine. Freeze the underlying property before any measurement. An instrument can reveal detail that was latent in a material. It cannot cause an answer to be generated from the question.

| Scale | Representation and coupling |
|---|---|
| Around 1,000 km | Climate forcing and long-range atmospheric transport across regional columns. |
| 1–100 km | Catchments, storms, coastal transport, animal movement and altered trade routes. |
| 1–1,000 m | Terrain, habitats, stands of trees, settlements, load-bearing structures and roads. |
| 1–100 cm | Contacts, textiles, furniture, optics, sound, tools, joints and machines. |
| 1–10 mm | Written marks, surface geometry, gear contact, woven patterns and measurement error. |
| Selected micrometer patches | Optical surfaces, defects, conductive paths and fabrication under qualified fine laws. |
| Subgrid constituents | Versioned effective properties, uncertainty and retained internal state calibrated on small detailed fixtures. |

Use W2 coordinate charts and W3 single ownership. Resolve overlap by a declared physical interface and an explicit cut between models. Preserve stored energy, geometry, wear, residues and measurement-relevant variation through every cut. Use W6 to calibrate each coarse law against the next finer qualified model across its declared regime. Pin any regime change in the eager semantics. A full microscopic continent is outside the R7 residency model.

### Material state and fabrication

Track composition, phase, structure, orientation, deformation, damage and processing history. Derive density, heat capacity, thermal and electrical transport, stiffness, plastic yield, friction, surface response and optical properties with versioned constitutive laws. An inexpensive coefficient table needs units, interpolation rules, valid ranges and a calibration dataset. Extrapolation must be identified and tested independently. Keep lookup by a desired function or invented object name out of the dynamics.

For an early diagnostic use two equal-footprint layers with positive thicknesses `d₁,d₂` and conductivities `k₁,k₂`. In the stationary one-dimensional case without contact resistance, area `A` and imposed temperature difference `ΔT` give heat rate `A ΔT / (d₁/k₁ + d₂/k₂)`. With equal positive length `d` and a side-by-side split into areas `A₁,A₂`, the parallel rate is `(A₁k₁ + A₂k₂) ΔT/d`. Use consistent units, insulated sides, controlled end temperatures and reservoir accounting. For a same-inventory comparison take `d=d₁+d₂` and `A_i=A d_i/d` so each constituent retains its volume. Equal amounts of two constituents can behave differently under different geometry. Test reorientation, imperfect contact, a zero-conductance path and reassembly after damage. Do not infer a universal mixing law from this fixture.

Require construction and disassembly from raw contacts and material changes. Test a shelter, bridge, transport device, fabric, resonator, printing surface, measurement device and calculating mechanism. Include maintenance, misuse, recombination and a configuration outside the pilot library. Award function for independent, repeatable physical performance. A supplied rig proves feasibility only.

### Instruments and computation

1. Start with a ruler, clock, balance, pendulum and acoustic reference. Progress to a telescope, microscope, spectroscope and electrical meter as their underlying fields qualify. Model aperture, resolution, noise, reference stability, alignment, energy, back-action and failure. A colored texture cannot stand in for a spectral observation. Add a physical spectral response with calibrated bands before claiming spectroscopy.
2. Randomize a hidden quantity. Compare unaided, functioning, sham, miscalibrated and repaired instruments at equal resources. Evaluate a preregistered prediction on new samples, uncertainty coverage, smallest reliable difference at a fixed false-positive rate and a downstream decision. Require both the S4 sensory path and reduced measurement error. A meter display may move a pointer, emit light or make sound. It cannot deliver a hidden field to a mind.
3. Use W4 mechanical contacts to demonstrate a stateful counter and conditional routing. Target an agent-constructed programmable computer with physically stored instructions, mutable data, a conditional branch, bounded input and legible output. Freeze the device before drawing test inputs. Run at least two independently written programs on the same unchanged mechanism. Change the program through its ordinary interface. Test cold start, wrong program, clock disturbance and a disconnected component. Verify its trace externally. No external execution callback or preassigned machine semantics.
4. Repeat the computer challenge with Phase 46 electrical fabrication if enabled. Charge propagation, heat and switching. A host acceleration must recover intermediate physical states as well as the answer. An agent may use only a working device it can physically access.

## W9. Let ecology and culture leave history

Make habitats change what later learners can do. Use light, water, soil, cover, food, movement costs and seasonal cues. Couple vegetation, pollination, seed dispersal, animal foraging and migration, competition, decomposition and succession. Track age, occupancy, biomass, energy and local movement. Debit growth and movement. Preserve matter through consumption and return to soil. A population-level representation needs a declared transition law and W6 comparisons. Never collapse a tracked individual or erase the history of a marked animal on eviction.

**Ecology trial.** Pair matched catchments. Change access to a crossing or pollination corridor in one, perform a sham change in another, and include a disconnected region. Measure seed set, recruitment, migration, soil change and downstream yield over multiple seasons. Compare absolute conservation and distributions across independent histories. Restore access and test recovery or persistent change. Include an abandoned settlement with weathering, regrowth and surviving artifacts.

**Culture trial.** Start isolated settlements with matched materials and differing terrain or routes. Counterbalance initial conditions. Record how road wear, buildings, repairs, music, notation, games, teaching, public records and gathering places arise through ordinary use. Test whether a practice survives founder replacement, transfers to newcomers or adapts after contact. Use G3 controls to separate environment, surviving equipment and informative marks. Label authored visitor scenes and cultural priors. Do not infer a tradition from a visual style assigned by the renderer.

At each scale report independently used material combinations, demonstrable instrument gains, working devices, persistent ecological effects and replicated cultural transmission. Add E7 intervention evidence. Leave claims about unmodeled phenomena open. Area, texture count and simulated age alone cannot establish richness.
