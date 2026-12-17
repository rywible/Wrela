# Checked one-row reachability query

The checked Frontier planner computes all eight rows of a Boolean square and consumes only the row selected by its local sensor-derived subgoal key. `SubgoalPlan.reach_selected` computes the same selected row and goal bit after the same signed clamps. There is no cache: the next input may carry an entirely different graph or query.

Lean’s `WrelaVerify.SubgoalReach.selected_exact` proves equality of the two expression forms for every matrix, every signed query and the same arbitrary pure row product. The paired smoke separately checks the actual Wrela definitions and emitted execution. It tests all eight source rows on independently changing two-hop graphs, both signed clamp directions, a distinct false case for each row, and an intentionally wrong row that must disagree. It then uses the same checked specialization as the optional Scout on the current linked FrontierWorld source and replays eight real weather-channel inputs. It checks that water and delivered sensor packets change, that both arms retain private-history and FloorPayment admission, and that TypedDecl, scheduled WordRegions and decoded AuditWasm agree on committed state and both rings. The two decoded arms must also agree in all six memory segments, including scratch. The regular smoke emits no trace files or private packet values.

Run from `spec/`: `lake env lean -j1 --run WrelaSubgoalReachSmoke.lean`. On the checked comparison the active `policy` IR used 2,119 vs 1,902 word operations; encoded Wasm was 87,892 vs 84,686 bytes. These are actual static compiler counts, not runtime speed, native/GPU parity, energy credit or a change in what the resident pays. The original Frontier and EmbodiedFrontier policies remain selected. Before a new automatic rewrite may stage a candidate, its typed source shape, effect/ownership constraints and decoded execution must pass the same checks; any different shape or changed result retains the original. No switch or changed policy is authorized here.

## Independent Wasmtime fuel check

After `lake build` in `spec/`, run `cargo test -p wrela-cli --test cli_e2e frontier_selected_reach_row_uses_less_native_fuel_at_equal_boundaries -- --nocapture` from the repository root. The checked smoke passes only the two generated fixture artifacts and their replay boundaries over an anonymous test pipe. No payload, trace, or private values are written to disk or printed.

Wasmtime independently executes both artifacts from the same full entering memory at each of the eight replay boundaries, plus one fork that changes only rain from the same initial state and must raise public water. Every post-state must equal the decoded reference byte-for-byte, including scratch, not just by digest. The shared intermediate cap on the first step additionally admits the selected-row candidate with the same exact result and traps the incumbent. On this replay, the total native fuel was 3,673,608 vs 3,640,344 (0.91% lower), with no per-step increase. This measures deterministic guest fuel under the pinned engine, excludes compilation and replay overhead, and does not establish wall-clock throughput, GPU behavior, energy savings, broader workload gains, or any authority to deploy the candidate.

## Observe it on fresh live transitions

`wrela advance cartridges/showcase/FrontierWorld.Wrela --verify hardware --tape INPUT.json --shadow-selected-reach STRIDE` uses the existing bounded native Scout. This choice is disabled by default and mutually exclusive with `--shadow-wasm-scalar`. The normal artifact still drives every replay, physical GPU comparison and commit. No candidate code or state is installed.

The optional worker recognizes the exact owner-lane source shape and immutable helper bodies after linking, changes one square temporary and its sole query in memory, then uses ordinary elaboration and checked lowering. A changed helper or second use refuses, not falls back to an unproved transformation. The proof names the pure row projection; audit and finite replay are separately reported, not a complete compiler theorem. Lean requires complete manifest and initialization equality, unchanged private-history and paid settlement admission, and strictly fewer real encoded bytes. The optional native Scout then checks two full six-segment cold pairs, one with poisoned scratch; the candidate must be strictly cheaper in each metered Wasmtime pair. This preflight is native-only, not a replacement for an interpreter certification. Its measured fuel (or reserved charge on a trap) reduces the existing session's guest-fuel allowance before any live sample. Every live observation still requires bit-for-bit successor agreement, including scratch. Existing admissions and observation-only authority are unchanged.

In CPU qualification of this Scout option, three fresh matched Frontier boundaries used 1,231,342 vs 1,220,254 guest fuel (0.90% lower in the candidate). The diagnostic itself cost 2,998,694 guest fuel including both cold arms, under the unchanged six-million session limit. The run does not save fuel because the incumbent remains active. A same-artifact fuel tie and an independent scratch mutation are rejection controls. No physical GPU performance or broader workload claim is made here.


### Recheck with paid workshop feedback

The measurements above predate the paid workshop response added to
`FrontierWorld.Wrela` at `74a7880`. On that exact source, the rechecked
incumbent and selected artifacts encoded to 88,719 and 85,513 bytes.
Both fresh native cold pairs, including poisoned scratch, matched all six
segments. Cold preflight cost 1,784,808 guest fuel for both arms.

| Accepted boundaries checked | Incumbent guest fuel | Candidate guest fuel | Scout guest fuel including cold |
| --- | ---: | ---: | ---: |
| First three, including the cold no-input transition | 1,236,118 | 1,225,030 | 3,009,838 |
| 32–34, including a genuine sole paid workshop response after ordinary weather-driven progression | 1,187,166 | 1,176,078 | 2,960,886 |

The regular no-input/early-weather control still rejects the same-artifact
fuel tie and the independent scratch mutation. The second row is an additional
CPU recheck: the incumbent-only Live twin matched the observed continuation,
and the candidate matched every full frame including the new response state.
The 31 authoritative startup transitions in that replay were *not* Scout
probes; their ordinary work is common to the compared histories and is not in
the Scout-charge column. Each observed three-frame set had lower candidate
guest fuel, but neither run substituted the candidate. Even crediting the observed 11,088 fuel
difference once, the two observation charges exceed it by 2,998,750 and
2,949,798 respectively. No later match or positive payback is predicted.

`advance --shadow-selected-reach STRIDE` still requires
`--verify hardware --tape INPUT.json` and a physical integrated/discrete GPU
for the authoritative comparison. It does not accept a candidate file or
offer CPU-only verified advance. The CPU unit tests exercise the native
observation path, not that hardware gate. The optional report gives aggregate
fuel, counters and the first divergent segment, not any private frame bytes.

### The current query is not evidence of learned reachability

The active Frontier policy ORs one forward cycle edge into each adjacency
row, then sets its destination to (current + 2) & 7. The checked row
product always finds those two mandatory edges, irrespective of any learned
adjacency values, owner or trace. This is a defect in the evidence, not an
invitation to replace planning by a constant. ReachCycle proves the exact
finite predicate and signed masks; the smoke checks the linked helper bodies,
eight authored row expressions and real source/target bindings. It refuses a
removed edge, a relabelled goal or a second square consumer. With no optional
edges, deleting either required arc gives a reachable=false test. No folded
artifact or new Scout/plan policy is made available.

This does not say the rest of policy or physical response is constant. A
meaningful next planner experiment needs an actually contingent affordance,
such as a local route whose edges arise from the same owner's paid accepted
movements (and can be blocked or invalidated by the current physical chart).
Workshop contact from a different owner, mere intent, an obstructed sweep, a
no-response site and an expired observation cannot establish an edge.
A receipt for a local effect is not proof of a new route or of global reach.

Also note the finite fuel obstruction in
WrelaVerify.ResourceEnvelope.scout_fully_metered_obstruction. If every
admitted candidate is executed again as a separately charged full observer
probe and is at least half as costly as the incumbent on every admitted frame,
those same frames cannot pay for the probing, even with zero setup cost.
An exact cheaper local witness can inform the next bounded investigation,
not a deployment or a forecast extrapolated from sampled savings.
