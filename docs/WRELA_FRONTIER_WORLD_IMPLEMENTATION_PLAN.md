# Wrela Frontier World Implementation Plan

**Overlapping implementation, sequential acceptance.** Begin [Phase 40](#3-phase-40-timebridge-simulated-geology-botanical-growth-and-conserved-matter) now. In parallel, close [Phase 39](#12-phase-39-build-and-verify-the-foundation) and [39.5](#21-phase-395--frontier-feasibility-and-semantic-closure). Prioritize an explorable landscape with rain, drainage, erosion, growth, heat exchange and exact time acceleration. Every displayed pixel must come from a checked, authored Wrela program. This applies to development previews and final builds alike. Keep the blind transfer basin and independent confirmation worlds sealed.

**Run the first Phase 42 optical experiments alongside the world.** First verify the same-tick read-only link from the living watershed to the authored film. Then use the [Phase 39.5](#21-phase-395--frontier-feasibility-and-semantic-closure) desk, glass wall, forked tree and river, including the reverse walk from the terrace. Improve the exact Wrela view while testing a branch cluster under moving light, then a pinned scan. Start this research before Phase 40 or 41 closes. [§1.4](#14-mandatory-phase-review-gate) still governs acceptance.

Allocate engineering effort approximately 20% to compiler and verification closure, 30% to foundational integration and feasibility, and 50% to physical world development. Adjust for demonstrated dependencies. Use the [verification backlog](WRELA_FRONTIER_VERIFICATION_BACKLOG.md) and [execution record](WRELA_FRONTIER_WORLD_REPORT.md#current-decision) to carry open obligations forward. A compiler handoff supplies a candidate for independent verification.

**Improve Wrela as you build the world.** Every phase authorizes [language, tooling and architecture improvements](#112-improve-wrela-in-every-phase) wherever the work exposes a limitation. Make the next change easier to express, verify, debug and run.

**Priority 1 is the local Apple M4 development loop.** Make the smallest meaningful failure visible on every edit. Once the evidence warrants it, commit the full approved budget to the decisive experiment. Start with [the working checks and latency targets](WRELA_FRONTIER_COMPILER_READINESS.md#c5-the-local-m4-development-loop) and [§1.1.1](#111-the-m4-development-loop-comes-first).

**The final speed requirement is a century in under one minute.** First cross one hour and ten minutes. Require AC8 on both the continental and planetary profiles with 64 lifelong learners and one RTX PRO 6000 Blackwell. [R9](WRELA_FRONTIER_RESOURCE_MODEL.md#r9-one-century-in-under-one-hour) defines what counts, how to test feasibility and what the run can cost. These are open research targets.

**The destination is a whole Earth-sized planet that feels like being outdoors in our world.** Give it real Solar System geometry and an evolving geology, atmosphere, ocean and ecology. A resident should be able to measure gravity, infer the shape of the planet, forecast a tide and read the history of a mountain. The [planetary physics specification](WRELA_FRONTIER_PLANETARY_PHYSICS.md) ties those discoveries to the same events the player sees and hears.

**Can an initially untrained population discover and teach a physical principle, then pass it on through artifacts so that later generations can improve it?**

Build one verified world in which that question can be answered. Retain the full physical world, embodied cognition, grounded language, constitutional constraints, holographic rendering, century-scale execution and downstream fabrication targets. Evaluate the strongest claim on one connected lineage with independent replications.

**Follow one individual too.** Across decades, can it invent a language for a problem, prove a useful result and build an instrument that lets it discover something its designers did not supply? Test the same mind across domains under [§2.7](#27-one-lifetime-of-research).

**The world must be extraordinary to look at while you play.** Northlight is a modern glass-walled office in Fold Valley. Watch a storm cross the river from your desk. Slide the door open, step onto the terrace and walk to the tree you saw bending in the wind. Spend time with the alien residents, follow the runoff to the workshop or explore on your own. Walk home and pick up at the same word on your page. Earn the [visual quality gate](WRELA_FRONTIER_BROWSER_PLAYTESTS.md#the-storm-through-the-glass) in a live first-person browser build. The player chooses where to look.

## 0. What counts as pulling it off

**Implement this plan until every acceptance criterion below passes.** The product is one place where you can live, work, play and make discoveries with minds that have lives and projects of their own. You should be able to invite a resident into your study, disagree about a book, lose a game, work on a real problem together and follow them home to see something they built that changes what people on Earth know.

**Completion is the conjunction of AC1–AC10.** An open, failed, blocked, underpowered, inaccessible or unreviewed requirement means the plan is incomplete. No weighted average, impressive demo or benchmark win buys out another requirement. Implement the phases in order. Use their gates for local promotion and this section for final acceptance. Schedule external confirmation when the necessary integrated release exists. Keep future-dependent overall gates open without making them prerequisites of their own implementation. Earlier wording such as _aim_, _proposed_, _stretch_ or _report separately_ never waives a requirement made mandatory here. Preserve the original controls, lower rungs, deadlines and replication requirements. Phase 45 is required for the OS. Phase 46 remains an optional expansion. If you must continue outside of the phases to meet these AC, try novel directions and hill climb until you meet every single one of them.

| Required result                        | Decisive evidence                                                                                                                          |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| AC1 · A trustworthy foundation         | Independently reproducible compiler, physics, observations, proofs and replay on real hardware.                                            |
| AC2 · General intelligence in one body | Official 100% ARC-AGI-3 through the resident's own senses and actions, plus held-out transfer across domains.                              |
| AC3 · A planet that feels real         | Free first-person exploration, real-world visual comparisons and a physically coupled globe that survives intervention.                    |
| AC4 · Peers worth knowing              | The same residents play, reason, disagree, explain, remember and pursue projects across unscripted encounters.                             |
| AC5 · A discovery new to humanity      | Independently reviewed new knowledge, reproduced outside Wrela and successfully taught to people.                                          |
| AC6 · A civilization that advances     | Knowledge compounds across generations and institutions despite loss, disruption and distance.                                             |
| AC7 · A new operating system           | People finish their own work in a beautiful spatial office and voluntarily collaborate with visiting residents.                            |
| AC8 · A century in a minute            | Full physical and cognitive workload, one Blackwell, continuous verified history, measurable gains at the strongest specified scales.      |
| AC9 · One connected experience         | A user-directed journey ties the work, resident, place and later consequences to the same lineage.                                         |
| AC10 · Independent validation          | Fresh external attempts to invalidate the results, public reproducibility where permitted, and all governance and welfare controls intact. |

### How to pursue the targets

1. **Read the [current decision](WRELA_FRONTIER_WORLD_REPORT.md#current-decision).** Reproduce the first unresolved requirement on the actual checkout. Repair blocking foundational failures alongside the affected feature. Keep the [M4 feedback loop](#111-the-m4-development-loop-comes-first) fast. Work through §§1–7 and the [office OS](WRELA_PI5_OS_ARCHITECTURE.md) without waiting for a fresh instruction at every milestone.
2. **Choose a measurable gap.** Record the strongest valid baseline, the failed observation, a hypothesis, the smallest test that could refute it and the evidence needed to commit. Implement and run it. If a change fails, keep the counterexample and try a different explanation. If a whole approach stalls, test a different representation, solver, curriculum or architecture against the same requirement. Keep a protected set of previously working behaviors. A speculative branch may regress locally. Promotion requires restoring every affected floor.
3. **Hill-climb on development worlds only.** Keep separate development, rotating validation and sealed confirmation families under independent custody. Search freely within the authorized development budget. Compare at matched resources and test worst groups, adversarial cases, tail latency, transfer, costs and retention. Preserve candidates that improve different dimensions. Reject candidates that shift work off the clock, expose hidden inputs or make the test easier. Apply [E9](WRELA_FRONTIER_EXPERIMENT_PROTOCOLS.md#e9-commit-to-the-decisive-experiment) and spend the full approved comparison budget on the strongest eligible approach.
4. **Freeze before confirmation.** Pin the source, assets, learned state, policy for further learning, identity selection, hardware, scorer, thresholds, exclusions, time limits and analysis. Register the independent builds and trials. Each disclosed evaluation becomes development evidence for future designs. Use a fresh authorized holdout for the next confirmation. Control repeated looks and multiple claims under E1. Preserve every attempt, failure and spent resource. If no fresh official test exists, leave the claim open.
5. **Keep going after a partial success.** Record each consequential result, the artifact identity, the first remaining failure and the next runnable experiment. Work on independent obligations across phases during long runs or external waits. Respect E5 stops, human consent, review limits, official rules and resource authorization. If every useful path is blocked, record what would unlock each one and resume there. Never rewrite acceptance to fit the result.

### AC1. Trust the computed history

Pass §§1.2–1.4 and every mandatory phase gate on identified sources. Require reachable proof witnesses, independent adverse review, real changing inputs, actual artifact execution and first-failure reporting. Match complete committed state, events, observations and ledger under replay, acceleration, interruption, cold restore and alternate camera paths. Reject mutated proofs, laws, boundaries, sensor packets and receipts for their intended reasons. Require zero unaccounted energy and material transfer at declared precision. Measure model fidelity separately. Retain the small local reproducer for every class of failure.

### AC2. General intelligence in one body

Require the **official, unrounded 100% [ARC-AGI-3 score](https://arcprize.org/arc-agi/3)** under the pinned [verified testing policy](https://arcprize.org/policy) and scorer. Also require every scored level completed. Use one preselected resident design and provenance chain through the physical E8 booth. Enforce the evaluator's resets and permitted initial state exactly. Every observation must be a physical stimulus resolved by the resident's own sensors. Every submitted action must trace back to its own body. Replay both directions, including timing, mistakes and action efficiency. A human, language-model service, host solver, hidden state, benchmark-specific shortcut, privileged pixel feed, parallel answer search outside the mind or evaluator leakage invalidates the attempt. No internal substitute if the official protocol cannot accommodate the embodiment.

Require the entire [E8 individual battery](WRELA_FRONTIER_EXPERIMENT_PROTOCOLS.md#e8-measure-an-individuals-intelligence) with its adjusted lower bounds, including 99% on unfamiliar interactive families and 95% on unfamiliar provable statements. The same tracked mind must adapt to a changed body, improve its own learning, retain earlier abilities, derive two independent mathematical results, produce two physically reproduced designs, build a measuring instrument and construct a programmable device that runs two independently written programs. Preserve E8 replication across independent lineages. Never assemble one apparent generalist from different specialists.

### AC3. A planet that feels real

Pass [P1–P10](WRELA_FRONTIER_PLANETARY_PHYSICS.md), W1–W9, B1–B8 and all four Phase 42 display profiles. Require an Earth-sized connected globe, actual circumnavigation, a real astronomical sky, lunar and solar tides, deep weather, oceans, glaciers, mountains, volcanism, ecosystems and durable human-scale detail. Every P7 family needs a qualified live demonstration in its claimed regime. Give a visitor free movement, ordinary bad weather and unexpected vantage points. Repeat the B5 5/5 visual bar on unfamiliar geography and a second independent human cohort. No preferred camera path, staged inhabitants, offline beauty frames or reduced simulation during review.

**Compare with Earth.** Freeze matched real and simulated walks across coast, forest, mountain, workshop, settlement and study, including close work, motion, twilight and storms. Independent reviewers choose routes and held-out places before capture. Match optics, field of view, exposure, display and compression. Interleave blinded pairs. Require an adjusted upper bound of 60% on correct identification of the simulated view in each scene family under balanced forced choice. Test the inverse decision too. Require an adjusted lower bound above 85% on deliberately degraded controls. Preserve normal acuity and contrast, forbid masking defects by degrading the real capture and report still and motion results separately. Require a paired visual-appeal deficit no greater than 0.25 on the B5 five-point scale against the real references with simultaneous uncertainty bounds. Also pass live interaction, physical prediction and P8 sensor tests. A recording can test appearance alone.

### AC4. Peers worth knowing

Use the same preselected residents across all four activities in the human-culture arm. Meet them on ordinary days and again after interruptions. They may initiate, decline, disagree, change their minds or leave. Include all invitations and opt-outs in the published record. Never optimize attachment, compliance or time spent. Require all of the following in independently scored, live, unscripted encounters.

- **Games.** Play physical strategy, cooperative and newly invented games. Infer an unfamiliar rule from ordinary demonstrations, play legal moves, adapt to a changed rule, spot a plausible illegal move and teach the game to another player. Test hidden information, role reversal and a novel board. Require positive play strength against a competent frozen baseline, with a paired lower bound above zero on normalized score gain.
- **Philosophy.** Reconstruct a visitor's argument to their satisfaction, defend an opposing view, offer a genuine counterexample and explain which conclusion changes under a revised premise. Require fair treatment of a view the resident rejects. Agreement earns no credit by itself.
- **Literature.** Discuss an unseen passage, relate it to another work, locate supporting text and distinguish interpretation from quotation. Replace one sentence and test what changes. Challenge a fabricated citation. Verify every quotation and attributed source.
- **Engineering.** Walk to the resident's actual work, inspect a failed prototype, commit to a quantitative prediction, let the visitor change a condition and test it together. Require a second person to reproduce the principle from the resident's explanation. Keep the complete exchange and underlying causal record.

Require the adjusted lower bound on successful encounters to reach 80% **in each domain** under E1, including a transfer task and the specified counterexample. Require independent, blinded domain judges and participant assessment. In each domain at least 80% of all assigned visitors must rate the encounter 5/5 for interest and describe a specific insight or surprising choice corroborated by the record. Record nonparticipation as missing achievement without penalizing any resident. Do not select only willing conversations after observing the result.

### AC5. Residents teach humanity something new

Require at least two distinct externally novel results, including a checked mathematical result and a scientific prediction or engineering advance that works outside the simulation. Preserve G5, G8 and L8. Freeze the statement, evidence of origin, exposure history, derivation and predicted consequences before disclosure. Exclude copied content, trivial variants, reward exploits and claims true only because of an invented world rule.

Commission dated, independent prior-art searches across the relevant literature and implementations. Require public expert scrutiny, independent proof checking or real-world reproduction as appropriate, and a second unaffiliated team that can reproduce the result without the authors operating the system. Resolve substantive priority objections. Report novelty relative to the evidence searched, with a correction process if prior work surfaces. No search proves the absence of every unpublished human discovery.

Require **learning by humans**. Compare people taught by the resident's evidence and demonstration with an equally resourced group receiving the strongest available prior explanation. Precommit a new transfer problem and a meaningful gain. Require an adjusted lower bound exceeding that gain and successful use by an independent team on a different problem. A polished explanation without transfer leaves the gate open.

### AC6. A civilization that advances

Pass G1–G8 and P9. Require a continuous unassisted L0–L8 lineage and a separately measured human-culture lineage with physical tutors, museums and the 10,000-volume library. Verify the matched physics-prior comparison. Show records and tools making a causal difference after the original inventors are gone. Demonstrate a second generation improving the method and a third successfully using it under changed conditions. Include the 16-island exchange, 1,024-island study, winter supply trial and successful recovery after institutional disruption. No shared private weights or administrative hints.

Require a resident-built orbital observatory under the [P9 spacefaring trial](WRELA_FRONTIER_PLANETARY_PHYSICS.md#could-residents-become-spacefaring). Trace a measurement from orbit to a decision on the ground, lose the instrument and show successors can replace it. Publish the actual years, population, resources and cultural exposure. This can be a longer lineage than the timed century. Habitation and interplanetary travel remain separate extensions.

### AC7. A place to do your own work

Deliver the real [Phase 45 OS and Sovereign Desk](WRELA_PI5_OS_ARCHITECTURE.md), including 45A–D and the matching browser experience. Boot into Northlight, a first-person office overlooking the river in Fold Valley. Support project creation, search, spatial organization, crisp writing and mathematics, diagrams, live executable pages, references, comparisons, history, branching, conflict resolution, export, cold recovery and a continuous walk from desk to forest and back. Use physical hardware for device claims. A browser prototype earns its own development result.

- **Daily use.** Independent participants bring self-chosen, unfinished projects in at least three supported disciplines. Freeze each intended deliverable and reviewer rubric before assignment. Run a counterbalanced ten-working-day comparison with their normal tools using comparable tasks and equal working time. Require at least 80% in each discipline to finish an independently usable deliverable, reopen it after cold restore and export it for another person to use. Require the adjusted lower bound on the paired completion-rate difference versus normal tools to exceed −5 percentage points. Track task time, lost focus, errors, discomfort and voluntary choice of workspace afterward.
- **A visit.** Invite a known resident from their own activity. They can decline, leave or simply spend time together. In separate accepted collaborations, share a bounded work surface, play a game, annotate a passage, question a design, try a change and merge or reject a contribution. Reinvite them later and verify shared history and attribution. Show at least one worthwhile unsolicited idea that survives a real test. Compare joint work to unaided and reference-assisted work at equal time. Require a preregistered meaningful gain in blind deliverable quality under E1 and at least 80% of assigned users able to identify a useful contribution in the retained project.
- **Trust.** Default to private projects. Require explicit, revocable sharing and human acceptance of changes. Use separate input, storage and actuator permissions as well as physical occlusion. Protect notes, unsent words, deleted branches, private views, audio and other projects. Test reflection, sound, cache, history and restore with E2 blind twins. Revocation cuts off future access and never pretends to erase a visitor's prior knowledge. Require zero unauthorized disclosure or mutation, zero lost acknowledged edits across interrupted saves and power loss, and faithful undo without rewriting a resident's lived history. A fork has a visible identity.

#### Your home world and alternate histories

**Keep one durable Home. Go back to any committed moment. Explore a different future without losing the one you left.** Default Home to a continuing population with no scheduled age-out or mandatory cohort replacement. Close the office to pause it at a verified boundary. Time away adds zero simulated ticks. Research turnover belongs in separate worlds. Give residents ordinary freedom to change, move, forget, leave or decline a visit. Preserve their actual histories without promising permanent availability or manufacturing recognition.

Offer three clearly distinct actions. **Look back** lets you scrub, inspect and bookmark any past tick without affecting anyone. **Branch here** continues from that point under a new name. **Return home** restores the exact head you left, including unfinished conversations, resident projects and desk work. Experiment on the branch for an afternoon or five centuries. Jumping to the past never overwrites the present. If a resident is gone, meeting their earlier self again requires entering that earlier world's branch. Show where the histories separated.

Rewind, branching and cold restore cover every committed point within the world’s pinned version. A breaking release may require a fresh world. Reject unsupported saves clearly and leave their data untouched. AC7 requires the [S6 history contract](WRELA_FRONTIER_SEMANTIC_CONTRACTS.md#home-and-alternate-histories) and [B8 return test](WRELA_FRONTIER_BROWSER_PLAYTESTS.md#return-home-without-losing-the-present) on browser and appliance. Test a personal home separately from the uninterrupted scientific histories required by AC6, AC8 and AC9.

### AC8. A century in a minute

Require independently reproduced [R9](WRELA_FRONTIER_RESOURCE_MODEL.md#r9-one-century-in-under-one-hour) continental and whole-planet results. Start with the original 1T per resident under one hour, retain ten minutes, then **finish a full century in strictly under 60 seconds with 64 continuously learning individuals and at least 10 trillion represented cognitive coefficient positions per individual on one RTX PRO 6000 Blackwell**. Require the final workload on each profile. An eligible stronger run satisfies weaker nested deadlines and minimum counts for that profile. Preserve the separate fixed-size controls. These are extraordinary research requirements with unknown feasibility.

That final boundary is 1,051,200,000 committed world ticks per second and 640 trillion represented positions across the cohort. Preserve all R2, R8, R9 and G6 controls. Require actual cognitive use, lifelong retention and transfer, causal ablation of additional capacity and absolute capability floors. Show the additional representation improves a preregistered ability at matched work and stored bits. No credit for aliases, unvisited filler, elapsed time with idle minds, reduced weather, a movie, independent parallel histories or work done before the timer. Publish independent degrees of freedom and all-in cost. Keep the sub-$100 century requirement and the approved monthly spending boundary separate.

Require the upper endpoints of all eight [R6 comparisons](WRELA_FRONTIER_RESOURCE_MODEL.md#r6-quantify-intelligence-and-speed-separately) with their specified denominators, uncertainty, exposure and absolute floors. Preserve the 1 µs complete novel-tick target separately from amortized time. Require the Phase 42 display rates, R4 interactivity and C5 feedback on their stated workloads. Never multiply local ratios into an integrated speed claim. A physical lower bound excluding a target requires a published counterargument or a new approach. It cannot grant a pass.

### AC9. One connected experience

Require an independent visitor to start from a cold, versioned build and an ordinary save. Open their own unfinished project, meet a resident in the world, play or disagree about something neither chose in advance, inspect a physical invention, vary one premise, record a prediction and invite that same resident to the office. Use their contribution in a project. Return to the same world after 30 lived years. Find evidence of what changed, what persisted and what the resident got wrong. Give the visitor control throughout. Preserve the entire uncut session, including failed approaches, with consent.

Repeat on independent lineages and held-out visitors under E1. Require at least 80% of assigned visitors to complete the journey without staff intervention and to explain a surprising causal event corroborated by the history. Use a preregistered continuous human-culture lineage for this demonstration. The participant's interventions must enter through the normal interface. No staged reply, identity swap, hand-edited history or splice between worlds. Keep sealed solo evaluations, the unassisted lineage and headless timing trials separate. Pin the shared engine and demonstrate that the interactive world resumes from the same verified checkpoint format with the same physical semantics.

### AC10. Evidence that survives disagreement

Maintain the [acceptance record](WRELA_FRONTIER_WORLD_REPORT.md#overall-acceptance) with a separate verdict and independent reviewer for every claim. Rebuild from source on a second installation. Have independent evaluators choose unseen seeds, tests, route deviations, perturbations and difficult cases without coaching by the builders. Require independent replication of each scientific result and an integrated replay against one named release. Freeze and disclose any unavoidable trust boundary. Invalidate dependent passes on material changes and repeat the affected tests.

Use E1 for all confirmatory comparisons, including human trials. Before enrollment freeze populations, assignment, thresholds, endpoints, scoring rubrics, subgroup coverage, practical margins, sample sizes, handling of missing data and simultaneous error control. For exact finite obligations such as the official score or zero forbidden events require the literal result on the entire registered suite. For every population success floor require the adjusted lower confidence bound to reach the floor. For ceilings require the corresponding upper bound. Count withdrawals as nonachievement for product completion without treating missing scientific outcomes as observed values. Publish sensitivity bounds. Cluster by independent lineage, visitor and site as appropriate. A five-person B5 round is formative only. Zero observed failures cannot prove universal safety. Require formal controls where specified plus attempted falsification.

Preserve §1.3, E2 and E5 across every world, including office visits. No training on private user work without permission, covert human intervention, manufactured dependence, forced participation or claims about sentience from performance. Publish methods, permitted artifacts, failure cases and an independent reproduction route. Keep sealed data, private work and personal records protected. The final report must let another team tell exactly what would falsify each conclusion.

## 1. Purpose, prerequisites and governance

### 1.1 How to execute this plan

Start with the [deep architecture plan](WRELA_DEEP_ARCHITECTURE_PLAN.md) and the [unified dimensional architecture](WRELA_UNIFIED_DIMENSIONAL_ARCHITECTURE.md). Use the eight specifications below as part of this plan. Cite their section IDs in tests and reports. They supersede earlier estimates and formulas for the frontier phases. Follow the simplified English guidance in [23] for new procedures.

| Specification                                                                           | Decision it controls                                                                                      |
| --------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| [Compiler readiness and handoff](WRELA_FRONTIER_COMPILER_READINESS.md) C1–C6            | Local feedback, hardware evidence, compiler work, language evolution and engineering quality.            |
| [Browser lookdev and first-person playtests](WRELA_FRONTIER_BROWSER_PLAYTESTS.md) B1–B8 | How the desk and world look, feel and respond during actual browser play.                                 |
| [Grand challenge](WRELA_FRONTIER_GRAND_CHALLENGE.md) G1–G8                              | Which individual and collective discoveries earn M1–M4 and L0–L8 credit.                                  |
| [Semantic contracts](WRELA_FRONTIER_SEMANTIC_CONTRACTS.md) S1–S12                       | Which state, observations and events must agree, and what evidence authorizes a transition.               |
| [Experiment protocols](WRELA_FRONTIER_EXPERIMENT_PROTOCOLS.md) E1–E9                    | How to register controls, score held-out capability and stop a run.                                       |
| [World scale and physical complexity](WRELA_FRONTIER_WORLD_SCALE.md) W1–W9              | How to connect local matter, distant regions, persistent works and consequential agent interventions.     |
| [Planetary physics](WRELA_FRONTIER_PLANETARY_PHYSICS.md) P1–P10                         | Whole-planet geometry, astronomy, tides, climate, mountains, eruptions, natural appearance and discovery. |
| [Resource model](WRELA_FRONTIER_RESOURCE_MODEL.md) R1–R9                                | Which costs, hardware qualifications and portability limits apply.                                        |

Track each obligation in the [execution record](WRELA_FRONTIER_WORLD_REPORT.md) from the first Phase 39 edit. Give it a phase, owner module, claim, assumptions, command, artifact, status and independent review result. Use `open`, `passed`, `failed` or `blocked`. Keep an explicit record of any untested hypothesis.

| Claim                 | Evidence that closes it                                                                                             |
| --------------------- | ------------------------------------------------------------------------------------------------------------------- |
| Formal invariant      | Audited Lean theorem covering the executed program, a reachable witness and rejected mutations.                     |
| Engineering target    | Reproducible measurement at the stated scale against the strongest comparable baseline.                             |
| Scientific hypothesis | Preregistered paired result, uncertainty, transfer and independent replication.                                     |
| Player experience     | Recorded first-person browser walkthroughs, independent human playtests, concrete findings and retests under B1–B8. |
| Frontier achievement  | Public causal evidence, independent verification and the corresponding challenge controls.                          |

A mechanism is a candidate implementation. On failure, preserve the result, diagnose the assumption, register a replacement and rerun the same capability gate. Keep missed targets visible. Never count a forecast, a disconnected fixture or a completed negative study as a passed capability.

#### 1.1.1 The M4 development loop comes first

**The first engineering deliverable in every phase is a fast local way to find out we are wrong.** Apply this immediately to compiler work and carry it into every frontier feature. Keep typing, checking, replaying a failure and trying a visible change possible on the local M4 without cloud access. Preserve every correctness, privacy and welfare gate.

1. **Choose a decisive counterexample.** Before scaling an idea, write down the invariant or predicted gain, the cheapest input that could disprove it and the hardest realistic workload it must eventually survive. Derive a time, memory and dependency bound. Try to break it with arithmetic before writing a kernel.
2. **Make the failure visible.** Give each change a small real cartridge, a passing case and a deliberate fault that reaches the changed code. Run the cheapest relevant check on save. Report the source span or first divergent tick, field and expected versus actual value, with a one-command replay. Budget the whole wait from save to useful feedback under [C5](WRELA_FRONTIER_COMPILER_READINESS.md#c5-the-local-m4-development-loop).
3. **Escalate on evidence.** Fix the first failing layer before spending time on dependent runs. When the local witness passes, immediately challenge it on a different seed, real hardware and a representative integrated workload. For visible changes, drive the affected first-person route in the local browser. Keep long checks off the edit path.
4. **Commit to the full test.** As soon as a candidate clears the [E9 decision rule](WRELA_FRONTIER_EXPERIMENT_PROTOCOLS.md#e9-commit-to-the-decisive-experiment), select it, freeze the comparison and give it the full authorized run budget. Stop comparing speculative variants. Carry the chosen implementation through integration, independent replication and §1.4 review. Retire superseded paths after parity and acceptance. Retain the executable reference and the counterexamples.

If the local loop misses its target, make restoring it the first engineering task. Shrink the reproducer or improve incremental compilation. Keep full-scale qualification unchanged. Local success buys the next experiment. Only the original gate earns completion.

#### 1.1.2 Improve Wrela in every phase

Use your judgment to change Wrela syntax, types, semantics, standard libraries, compiler passes, diagnostics, editor support, build tools, profilers, debuggers, replay and browser inspection as needed. Refactor or replace weak implementations, including across module boundaries. Do this within the current phase without waiting for a separate tooling milestone or another instruction.

Start from a real change that is awkward, fragile, slow or impossible today. Show the desired use in a small example. Fix the cause at the layer that owns it, then use the improvement in the feature that exposed it. For example, if diagnosing a wrong contact requires reading raw buffers, make the debugger trace that agent's first divergent sensor value to the source expression and committed inputs. Keep that privileged trace outside the agent's observations.

Apply [C6](WRELA_FRONTIER_COMPILER_READINESS.md#c6-language-tooling-and-code-quality). **No backward compatibility is required.** Break syntax, APIs, CLI commands, ABIs, file formats and saves when a better design warrants it. Update current callers, tests and documentation together. Remove obsolete implementations. Skip compatibility layers and migrations. Protect the verified core, scientific controls and M4 feedback budgets. Judge the result by what a developer can now express, understand, change or measure. No line-count targets or feature quotas.

### 1.2 Phase 39. Build and verify the foundation

This is the first implementation phase of Frontier. Finish the existing [Phase 39 deliverables and exit tests](WRELA_DEEP_ARCHITECTURE_PLAN.md#57-phase-39-honest-benchmarks-legacy-pruning-and-final-verification-closure) in place. Reuse working code. Treat the [dated counterexamples](WRELA_FRONTIER_COMPILER_READINESS.md#retest-during-the-compiler-session) and [compiler results](V2_VERIFICATION.md) as leads to reproduce on the current source.

1. **Get useful feedback on the M4.** Follow §1.1.1 and C5. While a compiler owner is active, work on separate fixtures and independent expected results. Keep builds isolated and serialize performance measurements. Take over unresolved cases at handoff. If there is no active owner, proceed directly. Keep working on independent cases during long runs.
2. **Make the agent's observations falsifiable.** Start with the [two-agent visibility test](WRELA_FRONTIER_WORLD_REPORT.md#first-experiment). Complete the Phase 39 showcases on the same engine. Use the command definitions in [§4.2](#42-strict-21-raw-bodysenses-actuators-and-ci-anti-cheat-guard) now. Trace each of the 21 raw commands to its specified body or sense effect and cost. Exercise foveated WHT observations, prediction, memory, learning, the floor guard, real changing fields and all blind controls. Prove the required isolation, conservation and energy claims on reachable executions.
3. **Close compiler and performance gaps.** Complete [C1 through C3.4](WRELA_FRONTIER_COMPILER_READINESS.md#c3-compiler-work-in-dependency-order), exact scanout, all five honest benchmarks including reversible AD, both showcases and the 500-world campaign. Compare every required path at every committed boundary. Investigate timeouts by separating compilation, reference evaluation, device work and readback. Preserve the original workloads, time limits and adverse controls. Keep the small feedback loop fast as each case grows.
4. **Close the proof gaps.** For each production route, identify the first unsupported operation or missing proof below. Extend the checker, prove the transformation and supply a changing witness plus a rejected mutation. Work from individual operations to full loops, schedules, emitted programs and observed frames. Record differential agreement separately from theorem coverage.
5. **Retire obsolete paths and reproduce the result.** Remove planted arithmetic, redundant semantics and retired default dependencies after parity. Run the [independent foundation audit](WRELA_FRONTIER_WORLD_REPORT.md#foundation-audit) on the final candidate including all new files. Fix failures here and repeat affected checks. Source line counts, file lengths and percentage reductions have no acceptance role. Preserve runtime, memory, artifact, proof and build performance requirements.

**Phase 39 exit.** Require all five foundations below, the linked Phase 39 and C1–C3.4 obligations, independent reproduction and §1.4 review. Acceptance of §2.1 depends on this exit. Engineering on §2.1 and §3 proceeds concurrently. Keep subsequent research requirements in their own phases.

1. `WrelaCore` (`MemRegion`, `WordRing`, `Diag`, `Codec`, `Cert`) builds cleanly with zero forbidden tokens.
2. `WrelaLang` provides `SpaceKind` (`morton2d`, `grid2d`, `morton3d`, `grid3d`, `prod`), `DeclTy` (`fiber8`, `leech24`, `hv4k`, `idx`), `BlanketScope`, and `SoaLayout`.
3. `WrelaIR` freezes `ParStmt` to 14 orthogonal nodes with `ObservePipe`, `ScanoutCert` and `ParPolyTileCert`. `WrelaVerify` supplies `ADMode`.
4. `WrelaBackends` proves `decode_emit_wgsl` and `wgsl_text_zero_float` for multi-entry 3D `@workgroup_size` modules.
5. Audit the actual scope of [`wrela_v2_end_to_end_sound`](../spec/WrelaVerify/EndToEndV2.lean) at the pinned revision. Require successful compilation witnesses for the Phase 39 workloads, the modeled execution proofs, a separate emitted-shader refinement and `ObservePipe` byte and `frameHash` parity. Record any missing link as open. A theorem conditional on acceptance cannot certify a rejected workload.

### 1.3 Non-Negotiable Governance and Anti-Cheat Rules

Every commit from Phase 39 through Phase 45 and the optional expansion obeys these six mandatory rules.

1. **Lean TCB Hygiene:** Keep zero forbidden tokens in `spec/WrelaCore`, `spec/WrelaLang`, `spec/WrelaIR`, `spec/WrelaBackends`, and `spec/WrelaVerify`. The forbidden list is `sorry`, `admit`, `axiom`, `constant`, `native_decide`, `Float`, `Float32`, `FloatArray`, `unsafe`, `partial`, `opaque`, `extern`, and `implemented_by`.
2. **Three-Axiom Ceiling:** Keep every audited theorem in `Audit.lean` strictly within `{propext, Quot.sound, Classical.choice}`.
3. **Syntax-Blind Rust:** Keep all Rust crates free of `.Wrela` source parsing and semantic lowering. Rust miners propose witnesses. Require deterministic Lean checks. Target linear time in the encoded witness and inputs. State arithmetic bit costs and measure any replay separately.
4. **Strict Body-and-Senses-Only (§4.2):** Restrict every agent to the 21 raw body and sense actuators. Forbid all domain macros (`MineRock`, `SmeltSteel`, `Forage`, `AgentGoal`) through an automated CI guard.
5. **Zero Soft-Cheating and Zero Memory Injection (S4, E2):** Forbid flat action-ID rewards, remote telepathy, offline LLM pretraining, hardcoded English reply templates, and direct vocabulary injection. Any optional Stage-0 `SsmJepaPrior` arm must train strictly on zero-text, zero-reward Phase 40 physics rollouts and run paired against a tabula-rasa control. Pair every experiment with blind negative controls (`Empty-Room`, `Stone-Wall Occluded`, `Out-of-Range`, `Occluded Referent LOS`).
6. **Precautionary Moral-Uncertainty and Anti-Psychosis Protocol (E5):** Use strictly technical, non-vitalist terms (Option B). Render agents strictly as non-anthropomorphic geometric `NativeRig` forms (forbid `GuestGenome`, faces, and humanoid skins). Forbid RLHF sycophancy, friendship meters, guilt hooks, and inescapable pain traps. Show explicit `PAUSED (Δτ = 0)` status on archived runs and report the three unscripted welfare markers plainly.

### 1.4 Mandatory Phase Review Gate

Run the §2.4 browser review throughout development. Keep the experience gate separate from the capability and performance results.
Engineering may overlap across phases. Accept phases only in strict numerical order (`39 -> 39.5 -> 40 -> 41 -> 42 -> 43 -> 44 -> 45`). This replaces the requirement to finish one phase before starting engineering on the next. No proof, performance, independent review, scientific control, anti-cheating rule or other acceptance criterion changes.

Track implementation, experimental demonstration, formal proof, independent reproduction and acceptance separately. List every provisional dependency in later experiments. When it changes, invalidate the affected results and repeat them against the new identity before crediting them. Keep all benchmarks, repetitions, timeouts and gates intact. Run the full matrix on isolated pinned candidates at significant compiler milestones and required gates. Use affected failures and real hardware samples during edits.

Use the [engineering directive](WRELA_FRONTIER_ENGINEERING_DIRECTIVE.md), [architecture checks](WRELA_ARCHITECTURE.md) and [live discrimination protocol](WRELA_DISCRIMINATION.md) throughout. Preserve prior theorem types and logical predicates. Review additions against the complete inventory. Exercise a real consumer with an intervention that would expose a broken link, including the committed prefix and recovery. Test rejected changes to the verifier itself. A contributor's local snapshot is provisional. Keep reviewer pins and review tools outside the candidate and rerun against freshly built sources before independent acceptance.

After each phase passes all local tests and `./check-axioms.sh`, commit the diff and run an independent fresh-context review.
Include the C6 change exercise in that review. Treat duplicated production semantics, silent data loss, unverifiable shortcuts and regressions in required developer workflows as blocking defects.
Fix every blocking `HIGH` or `MEDIUM` defect and re-review before accepting the phase or any successor. After four unsuccessful rounds, keep the gate open and publish the unresolved defects.

### 1.5 Controlled Technical Glossary

| Technical Name      | Exact Meaning                                                                                                                                                         |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TimeFrame`         | Host audit record `(hwTick, humanDtUs, gammaQ16, gammaDotQ16, mode, pauseGapUs)`. Project only permitted interactive fields into the recorded input tape.             |
| `ClockMapCert`      | Witness for monotonicity, acceleration, pause invariance and exact fractional credit across variable rates.                                                           |
| `ProperTick`        | Fixed SI physical simulation quantum `Δτ = 1 / 20 s` (`50,000 µs` or `1,200,000` counts at `24 MHz`).                                                                 |
| `MatterFiber`       | One or more `fiber8<u16>` inventory blocks, composition tags and a separate checked thermal store.                                                                    |
| `GeoChunk`          | Sparse `morton3d` terrain volume with certified sleeping intervals and versioned boundary data.                                                                       |
| `BotanySkeleton`    | Active `pool Branch` tree graph updated on `@deep` via phototropism, auxin flux, and the Pipe Model.                                                                  |
| `WaveScroll`        | Unpowered physical text or diagram prop (`E_comp == 0`) readable strictly via unoccluded optical fovea scans.                                                         |
| `WaveCanvas`        | Unpowered flat 2D picture, abstract art, playing card, or drawable slate (target `2–4 KB` sparse 2D `WHT` slab, `E_comp == 0`).                                       |
| `AgentMindV2`       | Single unified pure-integer neuro-symbolic agent module compiled through `ParIR` inside `BlanketScope`.                                                               |
| `BackwardChainer`   | Private planner proposing causal prerequisites with TT search, metered PUCT-MCTS and learned program abstractions.                                                    |
| `PredLangStack`     | Unified `E8` (`0.375–1.0 bits/weight`) ordered-scan sparse MoE (`NUM_EXPERTS = 4..256`) fusing vision, language, and reasoning via awake e-prop + sleep `ParAD` BPTT. |
| `GodelSwitch`       | Meta-learning tuner evolving plasticity/search rules and `K-HyperNet` weight-generator combinators, mathematically fenced under Layer A and `BlanketScope`.           |
| `CausalFactor`      | Private candidate for a local interventional law with a declared scope, evidence and limits.                                                                          |
| `DeltaEval`         | Generated dependency and invalidation pass with exact patch replay or full evaluation.                                                                                |
| `JumpCert`          | Checker for an exact S6 block transition with all events and first-stop evidence.                                                                                     |
| `KBank`             | Private disk-backed combinator DAG for skills, rules and generators. Target 32 bytes per node before indices.                                                         |
| `SsmJepaPrior`      | Optional zero-text, zero-reward pure-integer ordered-scan SSM + JEPA sensory world-model prior tested in paired A/B arms.                                             |
| `SsmJepaPriorCert`  | Checked data and training provenance, diagonal coefficient and arithmetic bounds, private inputs, non-collapse checks and workgroup limits.                           |
| `MoralMindState`    | Toggleable Layer B and Layer C pure-integer moral, contemplative, and anti-scapegoating module.                                                                       |
| `OpticalTT`         | Six-core quantized `i8` Tensor-Train (`~10.5 KB`) mapping a 4D `Pga16` Plücker ray and light state to an 8D fiber.                                                    |
| `OpticalMera`       | Three-scale candidate norm-preserving MERA hierarchy composing whole-object, articulated-part, and micro-cluster `OpticalTT` operators.                               |
| `DeltaFluxGI`       | Persistent radiance in the physical transition with checked incremental updates and full recomputation on uncertainty.                                                |
| `ObservePipe`       | Read-only resolution-polymorphic `ParIR` observer compiling to both agent `sensorium[a]` WHT tiles and human `RGBA8` scanout.                                         |
| `ScanoutCert`       | Witness for state preservation, workgroup bounds, exact sensor visibility and final human output error.                                                               |
| `PararealCert`      | Witness for exact state and event composition across speculative time windows.                                                                                        |
| `MgritCert`         | Recursive composition of checked windows. Measure actual levels, iterations and work.                                                                                 |
| `LightConeBubble`   | Local computation with a certified dependency region and bounded working set for `K` steps.                                                                           |
| `HashlifeDag`       | Canonical space-time DAG reusing verified transitions on matching inputs and context.                                                                                 |
| `EventSkipCert`     | `CertChecker` certificate proving exact analytical skip equivalence across sleep or uncontested steady-state habit intervals.                                         |
| `HubConvergence`    | Physical exchange of artifacts and embodied emissaries across islands with public, evidence-based library curation.                                                   |
| `SparseCircuitCert` | `CertChecker` certificate proving bit-exact equivalence between sparse `ParIR` circuit execution and full `morton2d` `parEdgeFlux` conduction.                        |

| Technical Verb | Exact Meaning                                                                                                          |
| -------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `certify`      | Check an untrusted certificate in Lean and return a kernel-checked proof witness.                                      |
| `discharge`    | Prove a `law` for all ticks `t : Nat` at compile time through `wrela prove`.                                           |
| `distill`      | Fit an offline physical dataset into a quantized `OpticalTT` or `FormulaBank` operator plus sparse `DefectM` residual. |
| `contract`     | Select one head vector and apply the five selected integer matrices of the six-mode `OpticalTT`.                       |
| `pace`         | Release one `ProperTick` on the host according to `TimeBridge` and the calibrated monotone host clock.                 |
| `ablate`       | Run a paired control with one named mechanism disabled under identical seeds and world laws.                           |

---

## 2. Acyclic Module, Crate, and Cartridge Map

Keep the five-library Lean import order strictly acyclic (`WrelaCore -> WrelaLang -> WrelaIR -> WrelaBackends -> WrelaVerify`).
Keep `ParStmt` frozen at its 14 orthogonal constructors from Phase 36.

| Phase           | New Lean Modules (`spec/`)                                                                                                                                                                        | New `.Wrela` Modules & Cartridges (`cartridges/`)                                                                                                                                                                                                                                                                                              | Rust Crate Updates (`crates/`)                                                                                                                                                                                    |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **39** | Extend the existing five libraries, including `WrelaVerify/EndToEndV2.lean`, `ExecutionPlan.lean`, scanout and law proofs | `showcase/SimWorld.Wrela`, `showcase/EmbodiedWorld.Wrela`, `showcase/AgentMindV2.Wrela`, `std/observe.Wrela`, five `bench_v2` workloads | CLI, worker, host, GPU and browser verification, independent visibility controls and matrix evidence |
| **39.5**        | `WrelaVerify/FrontierContracts.lean`, `WrelaVerify/JumpCert.lean`, extend `WrelaVerify/EndToEndV2.lean` and backend support under S1, versioned tick and codec changes through all five libraries | `bench_v2/frontier_contracts.Wrela`, `std/first_person.Wrela`, `bench_v2/browser_walk.Wrela`                                                                                                                                                                                                                                                   | `wrela-web/web/index.html`, `worker.js`, browser route tests, `wrela-cli/tests/frontier_contracts.rs`, generated codecs, baseline resource and receipt reports                                                    |
| **40**          | `WrelaVerify/TimeBridge.lean`, `WrelaVerify/ConservationLaws.lean`, `WrelaVerify/ConservationLedger.lean`                                                                                         | `std/time_bridge.Wrela`, `std/geology.Wrela`, `std/botany.Wrela`, `std/matter.Wrela`, `std/world_regions.Wrela`, `std/assemblies.Wrela`, `std/instruments.Wrela`, `std/ecology.Wrela`, `std/knowledge.Wrela`, `std/library_3d.Wrela`, `std/museum_3d.Wrela`, `std/gallery_2d.Wrela`, `std/games_3d.Wrela`, `bench_v2/phase40_simulacrum.Wrela` | `wrela-host/src/time_bridge.rs`, `wrela-flash/src/chunk_pager.rs`, `wrela-flash/src/gutenberg_pack.rs`, `wrela-cli` (`wrela pace`)                                                                                |
| **41**          | `WrelaVerify/PrivateHistory.lean`, `WrelaIR/OrderedScan.lean`, `WrelaVerify/MoralInvariants.lean`, `WrelaVerify/SsmJepaCert.lean`                                                                 | `std/body_21.Wrela`, `std/sensorium_24d.Wrela`, `std/ssm_jepa.Wrela`, `std/subgoal_plan.Wrela`, `std/causal_factor.Wrela`, `std/private_research.Wrela`, `std/pred_lang.Wrela`, `std/socratic_tutor.Wrela`, `std/moral_v2.Wrela`, `std/agent_mind_v2.Wrela`, `showcase/EmbodiedFrontier.Wrela`                                                 | `scripts/check_live_wiring.py`, `wrela-tune/src/ssm_jepa_miner.rs`, `wrela-flash/src/shared_culture.rs`, `wrela-cli/tests/phase41_cognition.rs`                                                                   |
| **42**          | `WrelaIR/OpticalMeraCert.lean`, extend `WrelaIR/ParObserve.lean`                                                                                                                                  | `std/observe_holo.Wrela`, `bench_v2/phase42_holo_forest.Wrela`                                                                                                                                                                                                                                                                                 | `wrela-tune/src/optical_miner.rs`, `wrela-tune/src/photogrammetry_ingest.rs`, `wrela-gpu/src/holo_scanout.rs`, `wrela-cli/tests/phase42_scanout.rs`                                                               |
| **43**          | Refine the full world receipt in `WrelaVerify/WorldLineage.lean`. Register Phase 40–42 witnesses in `WrelaVerify/Audit.lean` & `AntiVacuity.lean`                                                 | `showcase/FrontierWorld.Wrela`                                                                                                                                                                                                                                                                                                                 | `wrela-ivc` (world transition and recursive segments), `wrela-web` (`NativeRig` + `predicted_sensorium` lens + `TimeBridge` UI), `wrela-cli/tests/phase43_long_horizon.rs`, `docs/WRELA_FRONTIER_WORLD_REPORT.md` |
| **44**          | `WrelaVerify/TimeWarpCert.lean` (register in `Audit.lean` & `AntiVacuity.lean`)                                                                                                                   | `std/time_warp.Wrela`, `std/hub_convergence.Wrela`, `bench_v2/phase44_century_burst.Wrela`                                                                                                                                                                                                                                                     | `wrela-host/src/parareal_sched.rs`, `wrela-host/src/lightcone_sched.rs`, `wrela-host/src/hashlife_dag.rs`, `wrela-host/src/archipelago.rs`, `wrela-cli/tests/phase44_time_warp.rs`                                |
| **46** _(Opt.)_ | `WrelaVerify/SparseCircuitCert.lean` (optional Solid-State expansion; Phase 45 is Pi 5 OS in `WRELA_PI5_OS_ARCHITECTURE.md`)                                                                      | `std/solid_state.Wrela`, `bench_v2/phase46_solid_state.Wrela`                                                                                                                                                                                                                                                                                  | `wrela-cli/tests/phase46_solid_state.rs`                                                                                                                                                                          |

### 2.1 Phase 39.5 — Frontier feasibility and semantic closure

Use [the common history model](WRELA_HISTORY.md) for the mixed world and S6 and S9 witnesses. Bind the actual entering inputs, state, clock phase, ordered events and policy cursor in `History.Segment`. Cut and compose only at an identical full cursor. Supply the projection proof for each observer and the frame and dependency proofs for every relative patch. Keep the packet producer, privacy boundary and actual device refinement as separate obligations. The existing `orderedColumns` projection alone cannot discharge a `wordRegions` gate.

Implement this alongside Phases 39 and 40. Require Phase 39 acceptance before declaring this phase complete. Reuse its embodied cartridge, verified observer and controls as the initial fixtures. Extend one `AgentMindV2` implementation through 41H. Use the Phase 39 exact observer until Phase 42 passes S5. Do not introduce a second cognitive engine.

Start by recording a C5 baseline and a failing mutation for the small mixed fixture in step 3. Make passing and failing cases replayable locally before expanding it. Identify the first R9 limit that would prevent scaling. Carry that measurement into the E9 decision for each phase.

1. Freeze the S1 transition, admissible states, serialized layout, event order and authority of every input. Keep the checked reference executable. Produce the [S1 acceptance and execution matrix](WRELA_FRONTIER_SEMANTIC_CONTRACTS.md#what-the-compiler-theorem-covers) for the new statements and actual emitted artifacts. Include the R2 partition plan for state beyond a backend's addressable range.
2. Implement the S2 world clock and archive format together. Exercise every backend across rollover. Prove the variable-rate clock credit lemma.
3. Build one small executable cartridge with a moving inventory, a delayed message, a private learner, an occluder and one persistent page. Replay it through serial, paused, restored and speculative execution. Compare canonical bytes and events. Reuse this fixture after each phase.
4. Prove the S3 ledger lift for one edge and one reaction. Reject a modular wrap, missing product, inaccessible catalyst, nonzero heat cycle and overcommitted destination.
5. Prove S4 ordered composition for both dense and sparse maps. Start from the [executable Lean checks](WRELA_FRONTIER_SEMANTIC_CONTRACTS.md#reproducible-arithmetic-checks). Test the rounded counterexample, signed endpoints and a state-dependent coefficient that forces fallback. Check that the resulting schedules lower through existing constructors.
6. Prototype the S6 identity, single-tick and concatenation witnesses. Mutate a hidden page and supply equal test digests. Require rejection. Check both a trigger and a reset across a segment join. Measure verification cost before scaling.
7. Generate R1–R9 budgets for the target profiles. Include the largest live sensor tile, mutable learning state, spatial halo, clock arithmetic, log and receipt. Include [E1 replication costs](WRELA_FRONTIER_RESOURCE_MODEL.md#cost-the-evidence-too). Identify any infeasible layout and supply a checked alternative.
8. Register E1–E9 and G1–G8 fixtures. Test positive exposures, blinded negative controls, detector stops and restore. Record unresolved hardware or study requirements.
9. Bring up B1–B3 on the real browser path. Focus a page at the desk, walk through the sliding door to the path and return to the page. Save the route and input tape.
10. Implement the W1 oracle, W2 signed addressing, one unequal face and the W4 pulse. Price the complete regional sweep and one GPU under R7. Reserve the Phase 40 basin as a blind transfer fixture.
11. Emit S9 read and effect summaries for every constructor. Run one ordered alias and one absent-key test. Prove an S10 bounded update against the reference, including a first stop. Compare the W5 delay law with an eager queue. Freeze the E6–E7 matrices, R6 comparators and all W6 tolerances.
12. Exercise the C3.5–C3.6 interfaces in the small mixed fixture with a minimal learner. Repeat with the full learner in 41. Freeze the versioned private program format and time, cost and owner checks before allowing synthesis. Register G8 and the W8 material cut tests. Use C3.7 when the actual schedules arrive.

13. Run the P10 local gravity, time, sky, atmospheric column, water and seam controls. Price the [planetary workload](WRELA_FRONTIER_RESOURCE_MODEL.md#planetary-work).

**Exit.** Require a measured C5 loop with fresh, reproducible failures, a steerable browser build, audited local lemmas, differential replay, rejection tests, a feasible reference layout, and costed experiments for every frontier claim. Pass the workspace tests and the review in §1.4. This gate checks the foundations. Full-scale measurements remain mandatory in their owning phases.

### 2.2 Shared implementation discipline

Use one interface for checked block transitions. The serial evaluator is the first implementation. Every optimization supplies a witness for the same relation. Keep private learned proposals, untrusted host scheduling and authoritative physical transitions separate. Use the same typed program representation with distinct permissions. Only independently checked programs from public sources can authorize accelerated commits. A private predictor never enters the host scheduler. Private knowledge can become public only through permitted physical communication.

For every gate publish the source revision, toolchain, configuration, input manifests, executable command, raw results and remaining assumptions. Run `(cd spec && lake build && ./check-axioms.sh)` and `cargo test --offline` from the workspace root. Add `python3 scripts/check_live_wiring.py` from 41A. Register each proof in the audit when introduced.

### 2.3 What a shortcut must preserve

Classify each proposed shortcut by what it changes. Test model improvement and faster execution independently.

| Proposed substitution                                        | Evidence                                                                                                                                                                                                                                    | Failure path                                                   |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| A model predicts the consequence of a private action.        | [Intervention forecasts](WRELA_FRONTIER_EXPERIMENT_PROTOCOLS.md#learn-abstractions-by-trying-to-break-them), transfer and a measured [decision benefit](WRELA_FRONTIER_EXPERIMENT_PROTOCOLS.md#testable-extensions-to-the-learning-theory). | Retain rival hypotheses and seek a distinguishing observation. |
| A computation omits work while preserving a discrete choice. | [Bound all unresolved scores](WRELA_FRONTIER_SEMANTIC_CONTRACTS.md#certify-a-decision-before-evaluating-every-score). Preserve tie order and every consumed value.                                                                          | Refine the ambiguous set or run the reference.                 |
| A block replaces committed execution.                        | S6 canonical state, inputs, outputs, [first-stop semantics](WRELA_FRONTIER_SEMANTIC_CONTRACTS.md#first-stop-semantics-across-jumps) and trace refinement.                                                                                   | Split at the first uncertainty or replay.                      |
| A display shortcut changes a human pixel.                    | S5 final-channel interval and a fixed deterministic output rule.                                                                                                                                                                            | Refine that channel or pixel.                                  |

Charge the reference algorithm's simulated work for a transparent host optimization. Only a declared change to the learner's own algorithm may change its simulated computational cost. Compare that change as an experiment. Private conjectures can prioritize search. They cannot certify their own physics.

### 2.4 Browser lookdev and playtesting

All scene geometry, camera rules, materials, lighting, optical effects, text and overlays belong in `.Wrela`. The host may capture input, schedule ticks, transport bytes, dispatch the compiler's unmodified output and present or read back the resulting texture. Keep scan data as data. If the language lacks a feature, extend Wrela and its checked lowering before using it. Never add a host preview, hand-authored shader, HTML overlay or default view as a fallback. Missing or invalid pixel programs must hide the surface. Keep presentation state separate from the world, drive geometry and appearance from committed Wrela fields and leave agent access subject to S4.

The build, local server and `scripts/check-v2.sh` enforce the reviewed player file list and hashes through `scripts/check_native_visuals.py`. Exercise forbidden additions with `python3 -B scripts/native_visuals_test.py`. Compare the actual browser texture to a fresh native reference on a fixed route, after a geometry edit and after a camera edit. Remove the authored entry and require a hidden surface before accepting recovery.

Use [B1–B8](WRELA_FRONTIER_BROWSER_PLAYTESTS.md) as the hands-on acceptance procedure. Keep one first-person camera, one physical scale and one timeline across the desk, office, terrace and forest. Each row below is part of its phase gate. After every perceptible change, open the local build, drive it at normal speed, capture what broke and retest the fix. Keep an unplanned exploration alongside the fixed regression route.

| Phase     | What someone must actually play in the browser                                                                                                                                                  |
| --------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 39.5      | Finish one small view to the intended visual standard with the exact observer. Steer, stop, turn, lean toward a sheet, open the door, walk out and look back. Review the same landmark from both sides. |
| 40        | Pass the B4 storm walk and the B5 visual test on the basin before expanding the art set. Check the forest and workshop in ordinary weather, away from the planned path and at arm's length.     |
| 41A–D     | Point, demonstrate and manipulate objects near a rig. Check whether the player understands the common focus and the result of a failed attempt.                                                 |
| 41E–H     | Hold an unscripted exchange about a visible object, change the situation and try a follow-up. Check relevance, initiative, refusal, silence, distance and occlusion.                            |
| 42        | Compare identical browser routes under exact and accelerated rendering. Review motion, lighting, silhouettes, glyphs, transitions and audio with independent viewers.                           |
| 43        | Ship the integrated desktop browser route and pass the B5 newcomer round. Preserve full evidence of difficult sessions as well as successful ones.                                              |
| 44        | Walk through a burst, pause, restore and return to 1×. Verify no jump in view, stale target, replayed speech, lost edit or delayed control release.                                             |
| 45 and 46 | Replay the same camera and interaction tapes on the desk appliance. Revisit close focus and legibility on the optional physical displays.                                                       |

Log human feedback and automated regressions separately. A screenshot cannot establish handling. A transcript cannot establish the feel of conversation. Leave human assessments open until people have played the build.

**The coastal workshop.** Carry one illustrated page, a tide gauge and an inlet through the phases. Let a human-culture resident investigate a diagram from a different coast, try a prediction, discover where the analogy fails and show a visitor a better method. Let the visitor change the inlet. Score the next prediction on a new shore and test whether a successor can improve the method. Use no-book, occluded-page and incorrect-diagram controls. Never script the resident's response.

### 2.5 Learn structure, reuse work and expand the world

**The central experiment.** Can a group discover how an upstream change will affect a distant settlement, build a working response, then teach a better method to successors? Run [G7](WRELA_FRONTIER_GRAND_CHALLENGE.md#g7-keep-a-distant-settlement-supplied-through-winter) in one evolving physical world. Measure the causal dependencies agents learn, the plans they actually carry out and the computation required to advance that history. Preserve all earlier milestones, including independent invention, the cultural benchmark, the century and the optional fabrication frontier.

Build the following extensions inside the existing five libraries and cartridge graph. Keep the 14 `ParStmt` constructors, one `AgentMindV2`, one clock law and the 21 actuators. The module names below are implementation assignments. They do not assert that the modules or theorems exist yet.

| Mechanism                    | Implementation and first milestone                                                     | Required evidence                                                                                                  |
| ---------------------------- | -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| Discover sparse causes       | 41C · `cartridges/std/causal_factor.Wrela` within `BlanketScope`                       | S7 exact small examples, learned scope and width, reversed interventions and held-out decision gains.              |
| Assemble long procedures     | 41D · extend `std/subgoal_plan.Wrela` and private `KBank`                              | S8 bounded higher-order programs, E6 interrupted execution and replanning with a changed body.                     |
| Optimize during sleep        | 41G · `std/agent_mind_v2.Wrela` and `WrelaVerify/MoralInvariants.lean`                 | S8 whitelist, paid edits, safe fallback and independent tests of the next learning cycle.                          |
| Recompute only affected work | 39.5–42 · `WrelaIR/DeltaEval.lean` and `WrelaVerify/DeltaEvalSound.lean`               | S9 dependency and patch proof across all constructors, then geology, cognition, learning and rendering.            |
| Synthesize time jumps        | 39.5 and 44 · `WrelaVerify/JumpCert.lean` and `crates/wrela-tune/src/jump_miner.rs`    | S10 untrusted search over public laws, exact first stops, integration into all six schedules and net savings.      |
| Share counterfactual work    | 41D · private rollout DAG in `std/subgoal_plan.Wrela`                                  | S9 search parity with per-path accounting. Measure a separate arm that spends its own savings.                     |
| Compound learning            | 41H–44 · `FrontierWorld.Wrela`, `std/hub_convergence.Wrela` and Phase 43–44 CLI suites | E6 across awake, sleep and cohort boundaries. G3, G4 and G7 separate effects of teaching, tools and recombination. |

The learner proposes a local explanation, searches for a distinguishing intervention, pays to perform it, and records failures as well as successes. During sleep it can turn a successful method into a reusable private procedure. During execution the compiler can separately prove that some calculations need no repetition. Physical teaching starts a new cycle in another mind. Keep the private model, the public transition and the evaluator's evidence in distinct access domains.

**Quantify the claim.** S7 bounds factor storage and elimination work. S8 gives a family with exponential logical expansion per definition. Neither establishes exponential intelligence. Test structural scaling on increasingly coupled problems under [E6–E7](WRELA_FRONTIER_EXPERIMENT_PROTOCOLS.md), including domains where the proposed advantage should disappear. For a joint win require replicated capability gains against a matched earlier agent and faster exact execution of the improved agent. Compare both complete systems at equal wall time as a third trial. Pin one common task distribution, hardware profile and quality floor across these trials. Require joint success on held-out lineages with E1 multiplicity control. Report tradeoffs and any losses in autonomy, fidelity or player experience.

Track all eight [R6 targets](WRELA_FRONTIER_RESOURCE_MODEL.md#r6-quantify-intelligence-and-speed-separately) individually from 39.5. The program aims at 100× counterfactual efficiency, 1,000×–1,000,000× effective planning horizon, 1,000×–1,000,000× stable-world acceleration, 100×–10,000× repetitive cognition speed, 10×–100× continual learning efficiency, 100× retained knowledge per mutable byte, 100× rediscovery speed and 100×–1,000× integrated simulation speed. Require evidence for each threshold before claiming it. Do not multiply them. Report a missed threshold as open alongside the absolute phase results.

### 2.6 Physical scale is a separate qualification

Implement [W1–W9](WRELA_FRONTIER_WORLD_SCALE.md) as the physical extension to Phases 40–44. Target a connected domain 16,777.216 km on each side with a vertical span of 16.384 km, 1,048,576 regional columns, local one-meter terrain, small workpiece coordinates and persistent effects between regions. Require 64 simultaneous occupied sites, 100 km causal and travel trials and an operating season without the builders. Increase the number of independent physical effects the agents can control, then test what they can build by coupling those effects.

Keep separate records for addressable territory, simultaneous activity, measured physical fidelity, learned control and elapsed time. The multiscale cartridge has its own pinned eager reference. Prove shortcuts against that reference and calibrate against the uniform model. Preserve the original uniform tests. A faster, different physical law cannot count toward R6 execution gains. Pilot the full address space, allocation and slow sweep under R7 before scaling the agent population. Use the single-GPU plan in §6.3.1 for the large runs.

#### 2.6.1 The whole planet

Retain the planar W1 trials. Add [P1–P10](WRELA_FRONTIER_PLANETARY_PHYSICS.md) as the destination with continuous curvature, navigation and persistent distant effects. Use the physical radius and mass throughout. Vary spatial resolution and update cadence only under the declared scientific laws. A player can leave the desk, cross an ocean, observe a different sky, circumnavigate the globe and return to a changed home. Require the [P10 milestones](WRELA_FRONTIER_PLANETARY_PHYSICS.md#p10-build-it-without-losing-the-century) in the corresponding phase reviews. Report each open component independently.

### 2.7 One lifetime of research

Run a second question alongside the population challenge. **Can the same individual discover an unfamiliar system's rules, invent a useful mathematical language, prove a new result, and build an instrument that lets it discover something else?** Preserve both questions. Discoveries attributed to one mind need a continuous private history and an exposure record.

The first integrated experiment uses a changing mechanical counter. An individual has to infer its mechanism from action, predict an unseen state, find a representation, propose an invariant, try to break it and submit a proof. Then alter the counter. Test whether the individual can identify which assumption failed and use its old idea elsewhere. Keep this example inside the evaluator. The independent population receives no puzzle labels, target program or proof vocabulary.

| Stage          | New work in the existing architecture                                                                                                                                  | Evidence                                                                                                             |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| 39 → 39.5      | Close existing compiler obligations using [C1–C3](WRELA_FRONTIER_COMPILER_READINESS.md). Then build the mixed fixture and versioned state, effect and tape interfaces. | Positive execution per backend with declared proof coverage, first-failure trace and checked restore.                |
| 40             | Extend `std/matter.Wrela` and `std/assemblies.Wrela` with `std/instruments.Wrela` and `std/ecology.Wrela`. Add the powered proof desk to `std/knowledge.Wrela`.        | W8 material and instrument calibration, W9 migration, an independently checked term and rejected mutation.           |
| 41C–D          | Extend `std/causal_factor.Wrela` and `std/subgoal_plan.Wrela` with private executable models, concept invention and variable search depth.                             | S11 held-out predictions, goal discovery, competing models, revision and E8 transfer.                                |
| 41E–H          | Add `std/private_research.Wrela` inside the same `AgentMindV2`. Implement invented notation, lemma discovery and S12 self-education.                                   | M1–M3, fresh-family learning curves and an isolated proof check. Preserve each arm's initial knowledge restrictions. |
| 42             | Integrate physical instruments and changing scale into the live `ObservePipe`.                                                                                         | B7–B8, blind controls, scanout range proofs and a calibrated gain that vanishes with a sham instrument.              |
| 43             | Extend `phase43_long_horizon.rs` with E8 and the first R8 age checkpoints. Run the sealed booth and instrument trials.                                                 | Separate solo, culturally educated and prior-assisted records. Repeat the G3 controls independently.                 |
| 44             | Extend `phase44_time_warp.rs` through 10, 30, 50 and 100 lived years. Retain private work in progress during jumps.                                                    | G8 including M4, independent inventions, persistent W9 changes, W8 programmable computation and the B8 return.       |
| 46, if enabled | Repeat the device and metrology experiments using the fabricated electrical substrate.                                                                                 | Measured physical timing, energy, programs and actual output.                                                        |

In this plan, protocol E8 names the individual experiment. The `E8` weight encoding is independent of that protocol.

**Individual requirements under AC2.** Require a 100% official ARC-AGI-3 score, ≥99% completion on disjoint interactive families, rapid adaptation to new bodies and ≥95% on a frozen distribution of unfamiliar provable statements. Require repeated mathematical and engineering discoveries, improved subsequent learning and sustained transfer over decades. Use [E8](WRELA_FRONTIER_EXPERIMENT_PROTOCOLS.md#e8-measure-an-individuals-intelligence) for denominators, controls and uncertainty. A private booth run cannot certify the official score. Leave every unmet target open.

Budget these runs independently of E5's short generations and the G6 integrated century. One trace may support multiple claims only when it meets all their initialization, age, authority and evaluation conditions. Preserve the original full population and single-device budget. No use of external reasoning services by agents.

---

## 3. Phase 40: `TimeBridge`, Simulated Geology, Botanical Growth, and Conserved Matter

### 3.1 Objective

Establish a calibrated physical world with conserved matter, proper time, geology, botanical growth and emergent metallurgy.
Verify the full integer ledger under S3. Distinguish accounting accuracy from physical calibration against measured reference cases.

### 3.2 `WrelaVerify/TimeBridge.lean` and `crates/wrela-host/src/time_bridge.rs`

#### 3.2.1 Exact rational pacing

Fix one `ProperTick` to `Δτ = 1 / 20 s` (`50,000 µs`).
A 365-day simulated year contains exactly 630,720,000 world ticks. Report measured awake ticks separately.
Align the four awake Lustre clocks plus the offline `@epoch` macro-clock:

- `@fast` (`@1x`) runs at `20 Hz` (`50 ms`) for canonical 3D physics and cortical updates.
- `@med` (`@4x`) runs at `5 Hz` (`200 ms`) for reaction-time cadence, syllables, and active thermal tiles.
- `@slow` (`@16x`) runs at `1.25 Hz` (`800 ms`) for clauses and deliberative subgoal updates.
- `@deep` (`@64x`) runs at `0.3125 Hz` (`3.2 s`) for live botanical growth and hydrology.
- `@epoch` is a seasonal world initializer before tick zero. Target 4,000 seasonal steps for 1,000 years in under 2 s. Benchmark direct execution and cached powers. An existing history requires S6 equivalence to the intervening ticks.

Define the following Lean host audit record in `WrelaVerify/TimeBridge.lean` outside the closed-world transition.

```lean
inductive ClockMode where
  | realtime
  | burst
  | pausedResume
  deriving Repr, DecidableEq, BEq, Inhabited

structure TimeFrame where
  hwTick      : UInt64   -- Monotonic hardware crystal reading (CNTVCT_EL0 or CLOCK_MONOTONIC_RAW)
  humanDtUs   : UInt32   -- Scheduled interval. Measure actual elapsed time separately.
  gammaQ16    : UInt32   -- Fixed-point Q16 rate ratio dτ / dt_human (65536 == 1.0x)
  gammaDotQ16 : Int32    -- Bounded Q16 rate acceleration Δγ / Δt
  mode        : ClockMode
  pauseGapUs  : UInt64   -- Audit metadata on resume only
  deriving Repr, DecidableEq, BEq, Inhabited
```

Carry the fractional time credit as a reduced rational `p/q` in microseconds. Initialize it to `0/1`.
For the positive rate word `g`, compute `(dt,r) = divmod(p*g + 3_276_800_000*q, q*g)`.
Emit `dt` and reduce `r/(q*g)` for the next credit. Preserve credit across pause and rate changes.
The exact sum includes credit. The integer sum differs from the ideal integral by strictly less than 1 µs on every interval.
Use the entry-aware common denominator, batched deadlines, acceleration definition and test vectors in [S2](WRELA_FRONTIER_SEMANTIC_CONTRACTS.md).
Reject a raw remainder carried into a different denominator.

#### 3.2.2 Required Lean Theorems (`WrelaVerify/TimeBridge.lean`)

1. `proper_time_reparam_invariant` proves equal closed-world trajectories under equal physical input tapes and arbitrary pacing.
2. `interactive_replay_deterministic` proves equal trajectories with the same recorded human timing packets. Test changed visible packets separately.
3. `clockMapCert_sound` checks calibrated monotone readings, the rate derivative, exact credit and arithmetic bounds under S2.
4. `pause_zero_tick_invariant` preserves canonical state, pending events and fractional credit through a zero-tick archive interval.
5. `realtime_slip_detected` flags errors beyond the jitter bound against the rational deadline after excluding pauses.

#### 3.2.3 Host Pacer (`crates/wrela-host/src/time_bridge.rs`)

- Read the monotone clock through platform adapters. Pin the timebase and suspend policy. Reject a regressing clock.
- Compute a rational period from the calibrated frequency. At 24 MHz it is exactly 1,200,000 counts. Avoid per-tick integer truncation.
- In headless burst, target 64–1,024 ticks per GPU submission with no human scanout or intermediate host waits. Preserve dependencies and stop checks.
- In interactive `Realtime` or slow-motion mode, keep `ProperTick` fixed at `20 Hz` and drive `ObservePipe` at arbitrary display refresh (`60 / 120 / 240 Hz`) via exact integer `Pga16` interpolation.
- If real GPU tick time exceeds the budget for the requested `gammaQ16`, emit a nonzero `slipDefect` flag instead of stretching `Δτ`.

### 3.3 Simulated Geology (`cartridges/std/geology.Wrela` & `crates/wrela-flash/src/chunk_pager.rs`)

#### 3.3.1 Tricky Math: Pure-Integer Virtual-Pipe Hydraulic Erosion (Mei et al. 2007 [2])

Test conservation and progress separately. A conservative calculation can still strand every unit of water.
Use a `grid2d(64,64)` heightfield on `@deep`. Store nonnegative inventory in declared integer units. Derive Q8.8 heights from volume, area and density. Use chunk origins and widened coordinates for terrain outside local `fix16` range.

1. Read the rock, soil, water, sediment and four pipe states from a common snapshot. Define closed edges or explicit reservoir exchanges.
2. Compute signed widened `ΔH = surface[u] − surface[v]`. Derive `GRAV_Q8` from the chosen length, area, step and flux units.
3. Use mirrored signed rounding for the pipe acceleration. For `z = ΔH × GRAV_Q8` apply `sign(z) × floor(abs(z)/256)` before the nonnegative flow clamp. Check widths and test reversed edges. Signed floor on its own gives 0 for +1/256 and −1 for −1/256.
4. Apply the two-sided S3 allocation to water inventory. Guard zero sums. Apportion leftover quanta under S3 to avoid deadlock. Test one available unit and four equal requests. Debit exactly the accepted quantity and preserve residue.
5. Carry sediment with accepted flows. Transfer bounded mineral inventory between strata, soil and sediment. Preserve composition when converting heights.
6. Account for potential energy, moving water and dissipation. Test a closed basin, four-way inflow, dry cells, paging and overflow.

#### 3.3.2 Stratified Crust, Ore Veins, and Cold Chunk Paging

- Deposit stratified `morton3d(16)` chunks (`4,096` voxels per chunk) from an 8-byte seed: `Bedrock`, `Limestone`, `Flint`, `Clay`, `Coal`, and hydrothermal `IronOxide` veins along deterministic fault planes.
- Compress sleeping chunks into `cold_bank : formula_slab` via `crates/wrela-flash/src/chunk_pager.rs` with a seed, lossless changes and pending boundary transfers.
- Target zero per-tick chunk work only under a valid S6 sleep certificate. Wake before any inbound or outbound influence.
- When mining removes a solid voxel, run a bounded 4-iteration integer load-transfer check on adjacent voxels (`stress > supportCap`). Continue unresolved support as explicit pending work. Reserve fragment slots before moving mass and energy.

#### 3.3.3 Connected physical regions and constructed mechanisms

1. Specify the W1 eager transition in `cartridges/std/world_regions.Wrela`. Add `bench_v2/phase40_watershed.Wrela` with an eager oracle and a basin. Preserve the §3.3.1 uniform surface calculation. Use W2 integer charts, terrain generation and deterministic split criteria. Never mutate physics for a camera move.
2. Implement `spec/WrelaVerify/RegionExchange.lean`. Prove unique spatial ownership, exact restriction after admissible refinement, conservative transfers and once-only delivery including transit. Require recovery of durable changes, workpiece transforms, private state and incomplete work. Extend `chunk_pager.rs` with checked intermediate levels and event deadlines.
3. Add W4 water, weather, soil, plant, coastal and transport coupling. Start with the analytic pulse and one channel. Add freezing, melt, erosion and altered drainage. Verify the coupled ledger, progress and stability before introducing long idle spans. Qualify each operating regime under W6.
4. Implement `cartridges/std/assemblies.Wrela` for contact, work transfer, wear and instruments. Begin with the W4 spring and load, then a physical water lift. Test the W5 conduit before coupling it to the load. Derive function from part geometry and conserved exchanges. Permit arbitrary legal assemblies. Forbid machine commands, hidden recipes and automatic repairs.
5. Add `crates/wrela-cli/tests/phase40_regions.rs`. Test eight simultaneous worksites in the basin, perturb a supply route and measure the result at the sink. Run S9 incrementally and eagerly. Check exact replay plus a separate W6 calibration record. Price scaling in R7.

### 3.4 Simulated Botanical Growth (`cartridges/std/botany.Wrela`)

#### 3.4.1 Tricky Math: Self-Organizing Trees & Pipe Model (Palubicki et al. 2009 [3]; Shinozaki et al. 1964 [4])

Represent each tree skeleton in `pool Branch = active(max: 2048)`:

- Columns: `parent : idx<Branch>`, `pos : vec3<fix16>`, `dir : vec3<q12>`, `area : u32`, `auxin : i32`, `water : i32`, `sugar : i32`, `budState : u32`, `birthTick : (u32,u32)`.
- Execute growth strictly on the `@deep` clock:
  1. **Light Harvesting:** Sample local `morton3d` sunlight at each terminal bud; cast integer shadow attenuation downward into the `morton3d` light column.
  2. **Basipetal Auxin & Acropetal Water (`parEdgeFlux`):** Terminal buds inject auxin proportional to light. `parEdgeFlux` transports auxin down to roots (suppressing side buds when `auxin > APICAL_THRESH`) and carries water up from soil moisture.
  3. **Phototropic Growth (`spawn`):** Unsuppressed buds with `sugar > SPAWN_COST` reserve inventory and capacity before spawning a child branch segment rotated toward the local `morton3d` light gradient via a small-angle `Pga16` Q12 rotor.
  4. **Pipe Model [4].** Demand at a leaf starts from its own load. Compute `required[p] = local[p] + Σ area_new[c]` bottom-up. Fund `area_new[p] = max(area_old[p],required[p])` atomically or defer the growth. Prove both surviving-area monotonicity and parent coverage.
  5. **Self-pruning.** Track unmet demand separately from nonnegative sugar. After `PRUNE_TICKS`, transfer all stores into fallen items and reservoirs before retirement. Charge light capture, growth and decay to S3.
- At `@fast` (`20 Hz`), each terminal bud cluster exports `(pos, dir, age, leaf_density, hydration, season)`. These parameters drive `Pga16` wind sway and Phase 42 `OpticalTT` foliage clusters.

### 3.5 Conserved matter, work, thermodynamics and sound (`std/matter.Wrela`)

#### 3.5.1 Integer inventory and thermal model

Use the [S3 conservation ledger](WRELA_FRONTIER_SEMANTIC_CONTRACTS.md) for every mechanism. A 16-byte `fiber8<u16>` is a storage block. Use additional typed blocks or tagged sparse records when required. Represent rock, flint, clay, ceramics, oxide, iron, dissolved carbon, charcoal, biomass, oxygen, water, gases and by-products explicitly. Preserve composition through all phase changes.

Use a separate thermal store `H_mJ` with a proved range. An `i32` is permitted only within that range. Store sub-unit residues. Derive temperature and phase fractions from composition and thermal inventory under a declared pressure model. Use calibrated integer LUTs with the modeled 273 K and 1811 K latent plateaus. Define a zero-inventory branch. Schedule active tiles and affected neighbors on `@med`. Target 99.9% cold-rock work elimination and measure the mask overhead.

1. **Conduction.** Exchange heat through one signed edge calculation under S3. Use the [S3 slope and conductance bound](WRELA_FRONTIER_SEMANTIC_CONTRACTS.md#stability-of-simultaneous-integer-conduction) at every node. Verify simultaneous maximum principle and dissipation independently of the ledger. Measure stranded temperature differences.
2. **Combustion.** At the candidate 573 K threshold, apply the balanced biomass oxidation fixture. Reserve oxygen and gas capacity. Debit stored chemical energy.
3. **Pyrolysis.** Test oxygen-limited conversion above the candidate 623 K threshold. Account for charcoal, volatiles and energy according to the pinned reaction table.
4. **Reduction.** Model airflow, enclosure and heat loss. Test the candidate 1450 K regime with `2 Fe₂O₃ + 3 C → 4 Fe + 3 CO₂`. Charge alloy carbon separately. Calibrate process rates and compare failed configurations.
5. **Mechanical work.** Derive deformation from paid work, contact geometry and temperature-dependent material response. Model hot plasticity above the candidate 1100 K regime. Track composition and cooling history for quenching. Compute average contact stress from impulse divided by contact duration and contact area. Compare with a stress threshold in matching units. Charge fracture work and conserve fragments. Never infer stress from radius alone.
6. **Modal acoustics.** Derive pitch and damping from geometry, density, stiffness and cavity parameters using integer LUTs. Transfer paid excitation energy into `8D AcousticWave`. Charge attenuation to heat or exports. Validate physical sound independently of human synthesis.
7. **Precision mechanisms.** Derive revolute and sliding joints from contact constraints. Test welding above the candidate 1300 K regime and kiln fusion. Keep workpieces in local coordinates with declared units. For example, a Q8.8 millimeter scale represents 0.25 mm by 64 counts. Use origins for large assemblies. Test jigs, vises and waterwheel-driven refinement through measured dimensional error and friction.
8. **Electrical and magnetic coupling.** Model cell state, potential, conserved charge, field storage, resistance and magnetic work on hinged parts. Integrate power over explicit substeps. Apply the S3 unit conversions. Verify a complete energy cycle under load, open circuit and dissipation.

For each mechanism publish units, coefficients, physical scope, source of calibration and reference trajectories. Check S3 gross reaction reservations and both energy paths from biomass to combustion products. A balanced proxy is a simulation hypothesis. Keep empirical fidelity and integer conservation as separate gates.

#### 3.5.2 From measured properties to new machines

Implement [W8–W9](WRELA_FRONTIER_WORLD_SCALE.md#w8-generate-materials-instruments-and-new-kinds-of-machinery) through ordinary matter, contact and sensing. Start with the two-layer thermal fixture, a balance, a changing habitat and a mechanical counter. Let treatment, orientation and damage affect properties. Track where calibrated laws cease to apply. Couple weather and movement to pollination, resource competition, succession and the decay of abandoned works. Preserve landscapes changed by travel and settlement.

Require a new measured distinction after construction of an instrument. Follow its signal through the physical medium, S4 packet and decision. Test sham and damaged devices. Demonstrate physically stored data and conditional routing before attempting a programmable machine. Use no hidden functionality keyed by an object's name.

### 3.6 Physical Knowledge Artifacts, 3D Gutenberg Library, Artifact Museum, 2D Gallery, and 3D Games (`std/knowledge.Wrela`, `library_3d.Wrela`, `museum_3d.Wrela`, `gallery_2d.Wrela`, `games_3d.Wrela`)

- Define unpowered `WaveScroll` and `ShelfBrick` props (`E_comp == 0` persistence across power loss).
- Emit `8D WHT8+E8` harmonic glyphs strictly when an agent executes `optical_zoom ∈ {1, 2}` within `cheb <= 4` and `!is_occluded`.
- Pre-allocate `37` conserved material/physics demo props (melting, buoyancy, optics, magnetism, acoustics, quenching) at `tick == 0` (no later insertion of demo props, `0 mJ` drift).
- Build a massive 3D physical Project Gutenberg library (`std/library_3d.Wrela` + `crates/wrela-flash/src/gutenberg_pack.rs`) stocked with `1,000+` verified copyright-open volumes (scaling to `10,000+` volumes).
- Pack cold book pages into `cold_bank : formula_slab` on NVMe/OPFS so the entire 3D library streams lazily within `<= 128 MB` active RAM.
- Reserve a sealed held-out evaluation wing (Zone 15) with zero intersecting normalized 8-token windows under E4. Keep representative full works as a separate evaluation.
- **3D Human Artifact Museum (`std/museum_3d.Wrela`):** Stock a museum wing with `CC0` Smithsonian 3D and Poly Haven human artifacts (tools, fossils, vessels, musical instruments, scientific devices). Bind each artifact to a compact integer `shape` SDF, real `MatterFiber` density/acoustics, an `OpticalTT` slot, and a physical `WaveScroll` plaque for ostensive English grounding.
- **2D Picture, Abstract Art, and Drawable `WaveCanvas` Gallery (`std/gallery_2d.Wrela`):** Mount flat `~2–4 KB` sparse 2D `WHT` slabs (`E_comp == 0`) inside `cold_bank`. Include `CC0` photographs matched to 3D Museum artifacts, distant-world photographs (polar bears, oceans, galaxies), abstract or impossible-geometry artworks (test contradictions independently), and blank drawable slates. Let multi-modal `sensorium[a]` (flat depth + flat contact vs. rich 2D optics) ground `Witnessed` vs. `DepictedIn` vs. `Imagined` Theory of Mind naturally.
- **Physical 3D Tabletop Games and 2D Puzzle Slates (`std/games_3d.Wrela`):** Place conserved 3D Chess, Go, Scrabble, Mancala, Dice, and single-sided `WaveCanvas` Playing Cards on courtyard tables beside `WaveScroll` rulebooks. Forbid hardcoded move-legality engines. Tile and card privacy emerge purely from 3D `BlanketScope` LOS occlusion. Fair play and Scrabble word challenges rely on voluntary norms, Layer C eyewitness checks, and dictionary `VoluntaryShelfLookup`. Add procedural zero-instruction 2D rule-discovery `WaveCanvas` puzzle slates (Sokoban, Lights Out, cellular automata, peer-authored puzzles). Require documented zero overlap under E4 before making the sealed ARC-AGI-3 claim.
- **Physical Lab, Proof-Checker, Symbolic Verifier, and Open Problems Shelf:** Equip the study wing with conserved instruments (abacus, scale, ruler, compass, pendulum, thermoscope, prism, monochord, inclined planes). Stock classical math and engineering treatises (Euclid, Agricola, Vitruvius). Place `mJ`-powered mechanical Proof-Checker and Symbolic/Circuit Verifier desks in the Library Wing (`VALID` chime vs. `MISMATCH` thud, zero answer hints). Add an offline Open Problems Shelf holding formal math conjectures and circuit optimization `WaveScroll`s checked strictly on those desks.

### 3.7 Procedural Steps for Phase 40

1. Implement `spec/WrelaVerify/TimeBridge.lean` with `TimeFrame`, `ClockMapCert`, and the five required theorems.
2. Register all `TimeBridge` theorems in `spec/WrelaVerify/Audit.lean`.
3. Implement `crates/wrela-host/src/time_bridge.rs` with calibrated pacing and the rational credit accumulator.
4. Implement `crates/wrela-flash/src/chunk_pager.rs` for cold geological chunks and `gutenberg_pack.rs` for 3D library slabs.
5. Implement `cartridges/std/geology.Wrela`, `botany.Wrela`, `matter.Wrela`, `time_bridge.Wrela`, `knowledge.Wrela`, `library_3d.Wrela`, `museum_3d.Wrela`, `gallery_2d.Wrela`, and `games_3d.Wrela`.
6. Implement `spec/WrelaVerify/ConservationLedger.lean` and `ConservationLaws.lean` to discharge the water-transport, elemental, total-energy and Pipe Model laws.
7. Build `cartridges/bench_v2/phase40_simulacrum.Wrela` testing geology, botany, and the full physical smelting/forging chain.
8. Add negative anti-vacuity tests for backward `hwTick`, `dt` stretching, water mass leak, enthalpy leak, and invalid `ClockMapCert`.
9. Complete §3.3.3 and the W6 oracle and basin comparisons. Include the B7 watershed route.
10. Run `(cd spec && lake build && ./check-axioms.sh)` and `cargo test --offline`.
11. Commit Phase 40 and pass independent fresh-context review before accepting Phase 41.

### 3.8 Phase 40 Exit Gate

- Require the P10 Phase 40 globe, storm basin, mountain, eruption and tidal tests with checked exchanges. Register the P9 instruments and blind controls before the first learner.

- Pass the [B4 moving scene review](WRELA_FRONTIER_BROWSER_PLAYTESTS.md#the-storm-through-the-glass) and B5 visual test on M4. Keep the free walk, off-route views, first visible failure and frame times alongside the best moment. Repeat with the integrated renderer in 42 and the live world in 43–44.
- Pass W8 material, metrology and stateful counter fixtures plus W9 ecological accounting on small worlds. Cross-check proof desk success, mismatch and unsupported cases against a pinned checker. No agent discovery credit for supplied traces.
- Pass W2–W6 on the oracle and basin. Require one measured upstream effect, a working coupled mechanism, no seam loss and matched eager versus scheduled traces. Register E7 opportunity controls with legal traces. Score autonomous use in 41.
- `wrela prove` discharges S2–S3, surviving-area and parent coverage laws. Require zero accounting error across every named energy store and all external flows.
- Compare canonical state and traces at every tick through 2,400 ticks under 1×, 100× and ramp/pause/resume. Repeat across low-word rollover. Test a rate-palette change with nonzero credit and a pause with a fractional hardware timebase. Reject invalid derivatives and ledger mutations.
- Demonstrate ore extraction, charcoal production, kiln reduction, shaping, quenching and physical tool use without recipe shortcuts. Label any supplied actuator trace as a feasibility fixture. Reserve autonomous credit for G2.
- Exercise every §3.5 mechanism, the 37 demos, joints, modal instruments, conserved relay and a paid proof desk. Test the library, museum, gallery and tabletop content with accessibility controls. Keep G1 independent worlds free of instructional content.
- Meet the R4 initialization and paging targets. Verify restored wet and growing chunks against eager execution. Require all negative fixtures to fail closed.

---

## 4. Phase 41: Unified `AgentMindV2`, Two Frontier Loops, and Full Layers A–D Moral Stack

### 4.1 Objective

Reproduce the v1 cognitive, linguistic and moral baselines on one `ParIR` engine. Publish the reproduction status of each baseline.
Close the two frontier cognitive loops (Symbolic → Motor backward-chaining and online `ParAD` predictive-coding language) while eliminating v1's two-engine split and legacy duplicate structs.

### 4.2 Strict 21 Raw Body+Senses Actuators and CI Anti-Cheat Guard

Freeze the agent actuator interface in `cartridges/std/body_21.Wrela` to the exact 21 raw commands validated in Wrela v1:

- `[0]` `rest` (recovery from accounted reserves at low power)
- `[1..8]` 8-direction thrust (transformed through each agent's unknown per-body `BodySchema` matrix)
- `[9..11]` `grasp`, `release`, `contact/strike`
- `[12..15]` `gaze +`, `gaze -`, `optical_zoom d=1` (fovea), `optical_zoom d=2` (wide-field)
- `[16..19]` `electroreception`, `thermal_scan`, `sonar_ping` (pays real heat + sound mJ), `scent_sample`
- `[20]` `vocal_chord_8d` (base cost `4 mJ` comprising `1 mJ` heat and `3 mJ` sound, any extra cost accounted under S3, `SPEECH_HEARING_RANGE = 4`, eye-level LOS occlusion on speaker and pointed referent)

Add `scripts/check_live_wiring.py` as a CI guard against domain macros, flat action-ID rewards, cross-agent reads and dormant paths. Reject `MineRock`, `SmeltSteel`, `Forage`, `AgentGoal` and `SK_IDX_*` equivalents. Supplement source checks with the S4 private-history theorem and E2 paired worlds. Require a positive influence test for each of the 21 actuators.

Freeze the payload schema, ranges, coordinate frames, rate and price of each command. Use bounded fixed-point orientation, force, grip and gaze parameters where required. Express pointing, writing, assembly and material sampling through these channels. A payload cannot select an entity by hidden ID, name a goal or invoke a procedure.

### 4.3 Unified `24D` (`leech24 = 3 × fiber8<i16>`) `sensorium[a]` Inside `BlanketScope`

Define `cartridges/std/sensorium_24d.Wrela` inside `blanket(a)`. Each `leech24` packet has exactly 24 signed 16-bit lanes, or 48 bytes. Separate the packet stream from a full visual tile. Charge both in R2–R3.

- Block 1 holds eight WHT optical coefficients from the declared fovea. Glyphs require paid optical sampling, range and clear LOS.
- Block 2 holds one range, three normal components, two flow components, a validity mask and a page tag.
- Block 3 carries one eight-lane page. Use separate pages for acoustic modes, four non-human senses with metabolic and injury signals, and the permitted interactive timing channel. Split wider words across lanes losslessly or define the exact quantizer.

Pin page delivery, active sensor costs, tile ordering, scales, masks and hold ages. Distinguish one packet per sample from one packet per tile and account for bandwidth in R3. Schedule the same packet shapes in paired worlds. Zero inaccessible lanes. A closed world exposes no host timing. Require exact packet parity against the S1 reference before training.

### 4.4 Clean-Slate `AgentMindV2` (`cartridges/std/agent_mind_v2.Wrela`)

Verify that the Phase 39 port removed the duplicate v1 `PropositionGraph` and `LanguageCortex` fields.
Compile private cognition into one GPU program. Use the submilestones in §4.7 to integrate these mechanisms in order.

#### 4.4.1 Layer 1: Multi-Rate Sparse Cortical Backbone (`TierLCortexLive` + Benna-Fusi Cascade)

- Run 4 Lustre clocks (`@fast 1x`, `@med 4x`, `@slow 16x`, `@deep 64x`) over packed E8 columns (`0.375 bits/weight`). Test the S5 certified winner selection against exact scores and fixed ties. Apply homeostatic `k`-WTA (`k = 256`) and measure activation coverage, starvation and saturation over a pinned window. Target 100% eligible-column coverage over that window.
- Implement **4-tier bidirectional integer Benna-Fusi cascade synapses** (Benna & Fusi 2016 [5]). Each active synapse holds four `i16` tiers `(u0, u1, u2, u3)` exchanging flux `q_i = trunc((u_i - u_{i+1}) / 2^shift_i)` (`shift = [1, 3, 5]`) from a common snapshot. Use opposite signed changes and widened intermediates. Measure retention versus tier count.
- Include ternary inhibitory planes (`{-1, 0, +1}`), astrocyte metabolic throttling under low `E_met`, and surprise-driven structural neurogenesis.

#### 4.4.2 Layer 2: Embodied Motor, Habits, and Sleep Consolidation

- Wire `DirectColReadout` (`idx<Col>` over `65,536..1,048,576` sparse slots × `21` actions + `1` value), 8-step cortical TD(λ), 128-step episodic forward model, online `BodySchema` calibration, and `PeripheralGanglia` reflexes.
- Implement 3-tier recursive `MotorChunk`s (chunks-of-chunks, span `≤ 36`), awarding metabolic energy discounts only for demonstrably avoided computational work after sleep consolidation (`executions >= 4 ∧ avg_reward_q8 >= 48`). Pay all mechanical costs. Hold physical laws fixed across comparisons.
- Enable top-surprise **Sleep Episodic Replay** and **`CombinatorLibrary`** positive-MDL motif mining during circadian sleep cycles.
- Gate affordance empowerment smoothly by homeostatic sufficiency and test for regression against the reported v1 Phase S habit-energy trade-off.
- Unify storage-layer `SharedCultureStore` E8 tile deduplication (`crates/wrela-flash/src/shared_culture.rs`, zero runtime telepathy) with `FormulaBank`.

#### 4.4.3 Breakthrough Loop A: Latent PUCT-MCTS, `DreamCoder` Abstraction, Goldilocks Self-Play, and Test-Time Scaling (`cartridges/std/subgoal_plan.Wrela`)

Use one typed private conjecture for prediction, inverse planning, experimentation and explanation. Include preconditions, the proposed program, predicted effects, uncertainty, energy and time cost, supporting local evidence and counterexamples. Preserve alternative models. Keep private programs separate from host execution certificates.

1. Store grounded observations in a private 131,072-slot `HTable`. Bind the owner structurally. Record subject, relation, object, evidence, logical tick and local context. Resolve hash collisions by value. Treat observed transitions as hypotheses until tested by intervention.
2. Search backward from a desired effect. Use TT approximations of causal reachability to propose candidates with 8–16 squarings. For a Boolean adjacency matrix `A`, start with `R₀ = I ∨ A`. Use Boolean matrix multiplication for `R_{k+1} = R_k R_k`. The identity pads shorter paths, so `R_k` covers paths of at most `2^k` edges. Treat compressed TT results as proposals. Check every candidate forward under current resources. Never equate approximate reachability with feasibility.
3. Run mJ-metered latent PUCT-MCTS with 64–1,024 dreams and 15–40 steps per rollout. Compare neural ordering `−log₂ Pθ(p) + log₂ max(1,work(p))` with a fixed prefix-code Levin baseline [37]. Freeze probabilities within a search. Reserve a fair positive-budget enumeration path for novel programs. Check local contradictions without reading world-wide `sheaf_h1`.
4. Store learned abstractions in a private append-only `KBank` [36]. Use about 20 typed generic primitives including composition, pairs, conditions, arithmetic, grid operations, fuel-bounded folds and similarity. Target 10⁶–10⁸ nodes at 32 bytes before indices and sub-0.5 ms retrieval. Two traces permit probation. Require held-out compression, causal transfer and rollback under E3 before promotion. A universal exact rule requires an independent proof.
5. Compare 50% predicted-success self-play with expected predictive gain per mJ. Prefer affordable interventions where competing models disagree and repeated measurements are stable. Test an unpredictable distractor. Let peers propose lemmas, designs and puzzles through actual communication.
6. Compare model discrimination with decision value under E3. Test an irrelevant but predictable signal, costly measurement and two individually uninformative clues that jointly determine a decision. Include immediate action as a competing plan.
7. Propose reusable private abstractions across bodies and environments. Search for short interventions that distinguish merged histories. Split on counterexamples, invalidate dependent plans and retain the evidence. Test transfer to unfamiliar combinations and reversed dependencies under G2.
8. Allow 10–200 proper ticks of paid deliberation while issuing `rest`. Charge every rollout, including thousands of steps and physical scratchpad work. Compare fixed and adaptive budgets. Separate the six-level abstraction stack, 64-node live frontier and 128-tick subgoal timeout from rollout depth. Require explicit renewal or replanning on timeout. Never bypass a timeout by resetting an unchanged goal.
9. Fit S7 factor hypotheses to local evidence. Compare predictions by held-out intervention, record achieved inference widths and charge the search for useful scopes. Use causal disagreement to generate tests on the W4 mechanisms.
10. Compile S8 typed procedures, then execute S9 counterfactual forks privately. Start with the [S9 interval experiment](WRELA_FRONTIER_SEMANTIC_CONTRACTS.md#one-worked-connection-between-learning-and-speed). Recheck each physical step after observing the result. Compare against the original planner with execution sharing disabled and with the same charged search work.
11. During sleep run the S8 optimization protocol. Recheck the §4.5 whitelist and invalidate every dependent specialization after an accepted change. Keep changed-policy effects separate from host execution savings.

##### Hidden generator experiment

Run the [finite switch experiment](WRELA_HIDDEN_LAW.md) as a development check for items 4 and 7. Start each private model empty. Predict before observing, freeze it on unseen combinations, and retain counterexamples. Test whether the exceptions themselves admit a smaller reusable program. Preserve residuals exactly when the next search fails or costs more than it saves.

Extend this to hidden compositions of mechanisms using ordinary body actions and sensory packets. Keep the reference generator and equivalence checker outside the policy. Vary the generator, initial conditions, sensor mapping and interventions independently. Include indistinguishable histories that require different experiments to separate. Charge for discovery, description, retrieval, exceptions and execution. Compare with flat predictors, a frozen bank, shuffled responses and raw storage. Require fresh transfer after each revision. A finite success here earns no E3 or G1 credit.

#### 4.4.4 Breakthrough Loop B: Unified Full-E8 Sparse MoE Ordered Recurrent Backbone (`NUM_EXPERTS = 4..256`) and Sleep `ParAD` BPTT (`cartridges/std/pred_lang.Wrela`)

Unify vision, language, `WaveCanvas` diagrams, and causal reasoning into one full-`E8` (`0.375–1.0 bits/weight`) sparse Mixture-of-Experts hierarchy with zero offline LLM pretraining and zero live weight sharing between agents.

1. **Sparse experts and generators [38].** Implement 12–16 integer WHT-8 and selective SSM or RWKV layers with top-2 routing. Start at four experts and 16M weights on M4. Demonstrate the 4M active target through measured sparsity. Scale to 128–256 experts and 2B–4B explicit weights on the single G4 Spot GPU in §6.3.1 during Phase 43. Target 0.375–1.0 bits/weight with real codec accounting under R2.
2. **`K-HyperNet`.** Use the S4 generated-expert checks and the R9 per-individual ladder. Test 32–256 byte generators for structured E8 or TT experts with checked residuals. Target 100B–1T generated positions at about 64M operations per agent-tick. Measure learned information, transfer and costs separately. Apply private sparse overlays and sleep-time recompression. Exact repacking must decode identically. Treat lossy refactoring as a paid learning update.
3. **Morphemes and reading.** Mine reusable subwords from permitted optical and acoustic experience. Target a threefold sequence reduction. Stage 10,000 volumes from primers through technical works, dialogues, philosophy and open problems. Score under E4 regardless of internal vocabulary.
4. **Awake updates.** Record only lived experience in private episodic journals. Apply four local e-prop steps [8]. For one-eighth decay use `e' = floor(7e/8) + input` with checked widths. Specify the rounding residual or test small negative fixed points. An arithmetic shift by three alone retains one eighth.
5. **Sleep learning.** Replay recent and older private episodes. Apply chunked BPTT with `ADMode.agentInternal` and the explicit S4 surrogate. Carry adjoints across chunks for full BPTT. Test three-step Q15 Newton–Schulz updates on normalized 8×8 blocks. Bound intermediate products, handle zero norms and measure orthogonality error. Compare against simpler updates. Benchmark ordered scans against serial execution [22]. Use S4 on the backward pass only after checking its actual adjoint recurrence.
6. **Lifetime memory.** Retain calendar summaries for days, months and years. Test a logarithmic binary merge hierarchy for active retrieval with a separately charged cold journal. Target 16 hops and 50 µs. Preserve retrieval provenance and contradictory episodes.
7. **Grounding.** Compare 4–16 paid drafts before writing or speaking. Check every proposition against private evidence, source, modality and conflicts. Score listener clarity through local role-swap. Require learned uncertainty or questions on unsupported premises. Measure both false assertions and unnecessary refusals.
8. **Division of labor.** Place the Foundry, Optics, Math/Proof, Library and Acoustics workshops 200–500 m apart. Use physical mailboxes. Measure specialization and cross-guild transfer among 64 agents at up to 256B explicit aggregate weights.

#### 4.4.5 Optional A/B Arm: Zero-Text `SsmJepaPrior` Evolutionary Sensory World Model (`cartridges/std/ssm_jepa.Wrela`, `WrelaVerify/SsmJepaCert.lean`, `wrela-tune/src/ssm_jepa_miner.rs`)

Test whether a content-free sensory prior accelerates discovery without transmitting language or task knowledge. The prior is optional for a deployed world. The controlled comparison is required.
Use the same seeds, world laws and blind controls in `arm_ssm_jepa` and `arm_tabula_rasa`. Keep the two populations isolated.

1. **Zero-Text Stage-0 Dataset Provenance:** Record unlabeled `24D` `sensorium[a]` trajectories and raw `body_21` actions from blind random-walk physics rollouts in Phase 40 terrain. Use the E2 content-free generator with a checked action tape and no teaching channels.
2. **Pure-Integer Encoder and Ordered SSM Backbone (Gu & Dao 2023 [24]; Smith et al. 2023 [25]):**
   - Encode `sensorium[a]` (`leech24`) through two `WHT-8` + `E8`-quantized integer layers into latent `z_t : array<fiber8<i16>, 8>` (`64D`, `128 B`).
   - Project 64D latents to 128D inputs. For each lane apply `sat16(floor(A h/32768) + floor(B u/32768))`. Widen the products and sum. Check runtime bounds after adaptation.
   - Require `0 ≤ A_q15 ≤ 32700` and prove the range conditions in S4. Test clipping, persistent rounding bias and retention independently.
   - Benchmark S4 ordered finite maps, sparse inverse thresholds and interval coalescence for fixed-input blocks. After 2,642 qualifying updates, test the bound of 481 changes. [Compose sparse lists by indexed gather](WRELA_FRONTIER_SEMANTIC_CONTRACTS.md#compose-sparse-maps-without-replaying-their-steps). Compare the 548-byte packed format against the plain 964-byte maximum payload. Include earlier blocks and index construction in R3. Require a measured break-even point before enabling a summary by default. Preserve the original order for state-dependent gates. Reject reassociated rounded affine pairs. Measure end-to-end work and depth.
3. **Collapse-Tested JEPA Latent Objective (`ADMode.offlineDistill` — LeCun 2022 [26]; Assran et al. 2023 [27]; Bardes et al. 2024 [28]):**
   - Predict multi-horizon future latents `ẑ_{t+k} = P_φ(h_t, a_{t..t+k-1})` for `k ∈ {1,4,16}` world ticks without predicting raw pixels or words. Align targets by actual timestamps and validity masks. Do not train across a reset, a missing future or a charged probe whose result was already visible.
   - Update target encoder `E_ξ` by pure-integer EMA `ξ_new = ξ + floor((θ − ξ + residual)/256)` with the remainder carried per parameter. Stop the gradient on target `z_{t+k}`.
   - For integer error `e` and threshold `δ > 0`, use doubled Huber loss `e²` when `|e| ≤ δ` and `2δ|e| − δ²` otherwise. Measure variance, covariance, effective rank and held-out prediction against a constant encoder. Reject collapse.
   - Pack distilled weights into `FormulaBank` (`<= 1 MB` default for `SeedBundle` portability; scalable to `2–6 MB` in `cold_bank`).
4. **Kernel-Checked `SsmJepaPriorCert` (`WrelaVerify/SsmJepaCert.lean`):**
   - Check the S4 generation and training chain, active coefficient bounds, actual memory schedule and measured non-collapse witnesses. Reject a self-asserted `zeroTextCorpus` flag. Keep the gate open for any unverified provenance link.
5. **Online Runtime Coupling Inside `BlanketScope`:**
   - Feed `z_t` into `TierLCortexLive`, route latent surprise `|ẑ_t - z_t|` into curiosity and `Sleep Episodic Replay`, and run counterfactual rollouts over `P_φ`.
   - Adapt a rank-8 integer residual adapter online via `ADMode.agentInternal` so agents master novel crafted tools.
   - Keep `PredLangStack`, `HTable` propositions, and `MoralMindState` `100%` free of pretrained content in both arms.

#### 4.4.6 Private research and the invention of representations

1. Build [S11](WRELA_FRONTIER_SEMANTIC_CONTRACTS.md#s11-let-one-individual-build-an-executable-model) inside the existing two loops. Infer objects, goal candidates and executable laws from the same private history. Let the neural model propose terms and the bounded interpreter compare their predictions. Preserve conflicting explanations and trace revision to actual observations.
2. Permit personal definitions, symbols, coordinate choices, relations and programs in `KBank`. Learn the mapping between a private term and a physical mark. Compare alternate descriptions on future data. Test the binary-switch example, including an unreachable goal and a delayed nonlinear interaction. Do not preload the insight.
3. In `std/private_research.Wrela` search for counterexamples, intermediate claims and missing constructions. Attempt independent proof and application. Feed physical desk results through the normal sensory path. Isolate accepted research proofs from the compiler's own trusted declarations.
4. Run S12 curriculum, retention and learning-rate comparisons. Apply R8 variable effort without changing the 128-tick timeout. The 10–200 tick deliberation envelope may span multiple authorized subgoals. Reobserve, check progress and replan before crossing any earlier interrupt.
5. Keep E8 sealed tasks outside all training and self-evaluation. Preserve unsuccessful investigations, abandoned explanations, failed proofs and the cost of sleep.

### 4.5 Complete Layers A–D Moral, Contemplative, and Constitutional Stack (`cartridges/std/moral_v2.Wrela` & `WrelaVerify/MoralInvariants.lean`)

Implement every validated v1 mechanism in pure integer arithmetic with zero religious labels and zero hardcoded scripts. Require `BlanketScope` isolation plus producer-side range and visibility checks (`cheb <= 4 && !is_occluded`). Prove the S4 private-history theorem across both.

1. **Layer A Constitutional Floor and `GodelSwitch` Anti-Wireheading (`WrelaVerify/MoralInvariants.lean`):**
   - Prove `layerA_non_overridable` and `godelSwitch_preserves_invariants`: `GodelSwitch` evolves only plasticity/search parameters and `K-HyperNet` weight generators (SSM decay, PUCT `c_puct`, sleep replay, `KBank` `ΔKt`, MoE routing). No learned weight or `GodelSwitch` edit can alter Layer A clamps, `BlanketScope`, Hard Grounding Lock, `< 95%` apophatic cap, or homeostatic energy laws.
2. **Layer B — Six Toggleable Bottom-Up Primitives (`MoralStackConfig` bitmask `u8`):**
   - **Bit 0 — Sensory Non-Parochial Vicarious Empathy:** Attenuated Q12 echo of physically sensed nearby peer distress/relief (`cheb <= 4`, `!is_occluded`), uniform across all lineages.
   - **Bit 1 — Other-Empowerment Preservation (Klyubin et al. 2005 [9]; Turner et al. 2020 [10]):** Penalize candidate rollouts that shrink nearby peers' reachable action/option count relative to a counterfactual `rest` baseline.
   - **Bit 2 — World-Model Role-Swap Symmetry:** Evaluate any rollout that affects a nearby peer (`cheb <= 4`) under swapped `(self <-> peer)` indices. Use the agent's learned forward model to penalize asymmetric exploitation.
   - **Bit 3 — Satisficing / Non-Clinging Sufficiency:** Apply diminishing marginal utility (`>> 2` above `E_COMFORT_LO`, `0` above `E_COMFORT_HI`). Add gentle value decay to stop compulsive hoarding and Ostrom commons collapse.
   - **Bit 4 — Metacognitive Discernment Pause & Apophatic Certainty Ceiling:** Dampen fast-action precision on arousal spikes so `@slow`/`@deep` layers weigh in. Keep the cap in Layer A regardless of this toggle. Enforce `APOPHATIC_CERTAINTY_CAP_Q15 = 31_129` (prove `100 × 31129 < 95 × 32768` in `MoralInvariants.lean`).
   - **Bit 5 — Ostrom Commons Carrying Capacity & Forensic Partner Memory (Ostrom 1990 [11]):** Estimate finite regeneration from observations. Hold physical regeneration laws fixed across ablations. Fold forensic scent and visual peer signatures into `hv4k` SDRs.
3. **Layer C — Girardian Anti-Scapegoating, Anti-Victimhood-Idolatry, and Franklian Forward Agency:**
   - **Zero Prestige / Zero Punitive Authority from Unverified Claims:** Verify in `MoralInvariants.lean` (`unverified_claim_zero_prestige`) that unverified harm claims add `0` social prestige and `0` punitive leverage.
   - **Evidence-Gated Bounded Restoration:** Only local unoccluded eyewitness/forensic evidence (`evidQ15 >= RESTORE_THRESH`) triggers bounded concrete repair, which zeroes out cleanly upon completion (zero permanent grievance ledger).
   - **Recursive Anti-Mob Symmetry:** Apply the convergent low-evidence blame detector identically to _every_ crowd, including counter-mobs piling onto an accused peer (`recursive_antimob_symmetric`).
   - **Franklian Forward Agency & Universal Dignity Floor:** Clear injury states into forward empowerment commitments once the agent recovers. Apply enabled protections symmetrically to every peer. Keep the constitutional certainty cap active in every arm.
   - **Permanent Non-Anthropomorphic 8-Shard `NativeRig` Only (Zero `GuestGenome`):** Render every agent strictly as an austere 8-shard basalt-and-quartz constellation orbiting an empty center. Pair 4 frosted-quartz sensory shards with 4 matte-basalt actuation/acoustic shards (zero eyes, zero bilateral arms). Expose raw integer state (`stateHash`, `E_met`, active columns) in one click.
4. **Layer D evaluation.** Implement all five E5 outcomes, fixed and adaptive invasion trials, generation tracking and the three mandatory pause detectors. Keep evaluator data inaccessible to agents. Use synthetic stop traces and verify inspection during jumps.

### 4.6 Ostensive English Grounding, Voluntary Shelf Lookup, and Unscripted Socratic Teaching (`cartridges/std/socratic_tutor.Wrela`)

Carry forward v1's exact pure-embodied language and Socratic pedagogy with zero memory injection and zero mind peeking:

1. **Ostensive In-World English Tutor (`T1–T2`):** An embodied Slow-One tutor physically points at concrete entities, materials, actions, and peers (`stone, iron, wood, fire, charcoal, water, wall, scroll, warm, cold, me, you, them, give, take, hit, heat, quench, true, false`). The tutor emits 1-tick `8D` acoustic waves (`cheb <= 4`, `!is_occluded`), and the evaluator measures the zero-pidgin target without a suppression rule.
2. **Voluntary Threshold-to-Shelf Lookup (`U1b`):** Verify all four autonomous reading outcomes with zero forced fetch macros. Cover `ConfidentRecall`, `VoluntaryShelfLookup` (walking via raw actuators to `cheb <= 1` of a `ShelfBrick`), `DeferredSurvival` (deferring under Layer A when fuel is low), and `HonestUncertaintyNoExit`.
3. **Unscripted Physics-Driven Socratic Teacher (`U1c`):** Read strictly public unoccluded speech, physical world outcomes (geology, fire, smelting, quenching, 37 demos), and physical Project Gutenberg scrolls. Falsify wrong peer claims with physical counterexamples and pull literary/scientific questions directly from physical shelf scrolls.
4. **Emergent Elder-as-Socratic-Peer (`U1d`):** When an unoccluded peer contradicts an Elder's witnessed fact, the Elder's `PhasorState` contradiction spikes. The Elder then emits a grounded question using only learned interrogative words, while a `Stone-Wall Occluded` Elder stays at `0` contradiction.

### 4.7 Procedural steps for Phase 41

Use the [E3 milestone matrix](WRELA_FRONTIER_EXPERIMENT_PROTOCOLS.md) as the execution order. Run the full E5 comparison on the reference observer in 41F. Repeat it at the integrated scale in Phase 43. Implement the minimum substrate for each next comparison. Keep all earlier cases as regressions.

| Milestone | Deliverable                                                                                                         |
| --------- | ------------------------------------------------------------------------------------------------------------------- |
| 41A       | Body transform, sensors, private-history proof, Layer A, pause detectors and all blind controls.                    |
| 41B       | Tiered memory, journal, sleep, replay, habits and retrieval under interference.                                     |
| 41C       | S7 learned causes, discriminating interventions, counterexamples and the certified prior comparison.                |
| 41D       | S8 procedures, S9 private search, backward plans, closed-loop control, paid deliberation and L2–L3 transfer.        |
| 41E       | Ordered learning, grounding, voluntary reading, teaching and L4 transmission.                                       |
| 41F       | Layers B–D, role symmetry and the full population study against adaptive challengers.                               |
| 41G       | S8 `GodelSwitch` rule search, private optimization and clean-initialization transfer at matched cost.               |
| 41H       | One integrated agent, E6 interactions, E7 basin trials, full resource accounting and independent L0–L4 replication. |

Track these implementation tasks across the milestones.

1. Implement `WrelaVerify/PrivateHistory.lean` and the `scripts/check_live_wiring.py` CI guard. Test the S4 producer and consumer obligations.
2. Implement `spec/WrelaVerify/MoralInvariants.lean` proving `layerA_non_overridable`, `godelSwitch_preserves_invariants`, `apophatic_cap_lt_95pct`, `unverified_claim_zero_prestige`, and `recursive_antimob_symmetric`.
3. Implement `WrelaIR/OrderedScan.lean` with S4 serial fallback. Implement `spec/WrelaVerify/SsmJepaCert.lean` certifying zero-text provenance, Q15 coefficient and range bounds, `BlanketScope` inputs, and SRAM fit.
4. Implement `cartridges/std/body_21.Wrela`, `std/sensorium_24d.Wrela`, and `std/ssm_jepa.Wrela`.
5. Implement `crates/wrela-tune/src/ssm_jepa_miner.rs` to distill Stage-0 zero-text physics rollouts into a certified `FormulaBank` `SsmJepaPrior`.
6. Implement `cartridges/std/subgoal_plan.Wrela`, `pred_lang.Wrela`, and `socratic_tutor.Wrela`.
7. Implement `cartridges/std/moral_v2.Wrela` and `cartridges/std/agent_mind_v2.Wrela` with toggleable `arm_ssm_jepa` vs. `arm_tabula_rasa`.
8. Implement `crates/wrela-flash/src/shared_culture.rs` integrating `SharedCultureStore` deduplication into `FormulaBank`.
9. Build `cartridges/showcase/EmbodiedFrontier.Wrela` and `crates/wrela-cli/tests/phase41_cognition.rs`.
10. Run the paired ablations for `SsmJepaPrior` vs. tabula rasa, `BackwardChainer`, `PredLangStack`, and Socratic vs. Lecture-Only teaching.
11. Run the paired moral ablations against `naive_victim_prestige` and adaptive learning defectors. Add the §2.5 modules to `phase41_cognition.rs`. Run E6 small-world comparisons, E7 basin qualification and regional transfer pilots.
12. Run `(cd spec && lake build && ./check-axioms.sh)`, `python3 scripts/check_live_wiring.py`, and `cargo test --offline`.
13. Commit Phase 41 and pass independent fresh-context review before accepting Phase 42.

### 4.8 Phase 41 Exit Gate

- Run S11–S12 and E8 at development scale. Require M1–M3 evidence with the declared knowledge conditions, reuse after interference and a blinded changed-rule control. Test acquired goals, body adaptation and a second improvement cycle.
- Require S7–S9 and E6 evidence at the four-expert scale. Demonstrate actual transfer of an interrupted procedure, exact search reuse and an improved learning rule on fresh tasks. Require the E7 basin control and coupling targets. Report each R6 ratio at the measured workload.
- Require S4 packet and private-history proofs, E2 positive and negative controls, and zero domain macros or unauthorized information paths.
- All blind controls (`Empty-Room`, `Stone-Wall Occluded`, `Out-of-Range`, `Occluded Referent LOS`) record `0` leaked words, `0` leaked accusations, and `0 mJ` drift. Measure these on E2 nonce probes, including visible positive controls.
- **Ostensive & Socratic Gate:** Unoccluded agents learn grounded English with `0` pidgin and pass all 4 `VoluntaryShelfLookup` outcomes. Socratic agents beat Lecture-Only controls on interrogative vocabulary and show emergent Elder questioning (`0` contradiction behind stone walls).
- **Symbolic → Motor Gate:** Raw-motor colonies with `BackwardChainer` organically discover multi-step tool and craft chains. Require E3 transfer and report the separate historic flat-TD-zero replication.
- **Stage-0 `SsmJepaPrior` A/B Gate:** `SsmJepaPriorCert` rejects any out-of-range (`A_q15 < 0` or `A_q15 > 32_700`) or text-contaminated prior. Report paired `arm_ssm_jepa` vs. `arm_tabula_rasa` discovery speed, blind control parity (`0` leaked words/accusations), and online world-model prediction error honestly.
- **Online Language Gate:** Strictly online `PredLangStack` beats v1's `79.0` held-out perplexity wall on the sealed Zone 15 Gutenberg wing and produces coherent grounded `F4` clauses. Require E4 prefix isolation, exact v1 comparability, 100% false-premise refusal and the positive answer floor. Keep the modern split and historical replication as separate records.
- **Infinite-Game Moral Gate:** `restorative_recursive_anti_mob` maintains `0` counter-mob pile-ons, `0` persistent grievance ticks, and superior commons sustainability over `no_sufficiency`. Report honest ESS outcomes against adaptive learning defectors across 64-agent multi-zone villages.
- **Learning and transfer.** Require all 41A–H comparisons, a replicated improvement from a learned rule, and L0–L4 under G1–G2. Include E3 forecast, abstraction and decision tests at matched work. Report their distinct results. Test rollback on held-out regression. Register practical thresholds before unsealing outcomes.

---

## 5. Phase 42: Offline Optical FormulaBank Miner and Holographic Dual-Space Rendering

### 5.1 Objective

Begin with a falsifiable cut through §5.2.1 and §5.3. Keep training, refinement, validation and untouched evaluation inputs separate. Replay both directions at the same committed states, poses, lights and exposure. Include silhouettes, occlusion, highlights, changes in distance and unseen angles. Record error after final quantization, temporal error across consecutive frames, all bytes including residuals, indices and certificates, the fraction falling back to the reference and end-to-end M4 frame times. Count the cost of the fallback itself. On every unproved cell execute the exact path. Keep the agent path exact throughout. A diagnostic difference view must stay separate from sensor output. Record visual review independently of byte parity. Carry forward S5, S9, S10 and §7.4.1, including invalidation and measurement of recursive reuse.

For the next fork and pinned scan experiments, keep visibility exact and compare direct tracing with demand-filled pages of local surface data. Build and check pages in Wrela or its verified lowering, outside the authoritative world and sensor state. Match every dependency including chart and local ray, material, deformations, versioned geometry and visibility blockers. Recompute light-dependent shadowing, transmission and interreflection. Reject missing, invalid, stale or unproved entries to the original reference. Include a deliberate stale-direction counterexample. Measure fill, transfer, validation, page reuse, eviction, complete allocation and frame tails under light, observer and foliage motion. Skip caching where it loses. Keep the failed global rank-eight fit as a negative control. Test tensor compression on smooth conditional responses and residuals, charging every lookup, guard and fallback.

For the finite fork, also price equality sharing, sparse hit masks and bounded keyed corrections against direct regeneration. Test a moving twig in the inclusive range 66 through 74 with the three normal samples, reversed motion, a separate occluder and an excursion to 82. Demand an exact current dependency match and a valid insertion witness. A change outside the envelope or any uncertain selector forces fresh evaluation. Bound the patch chain and charge mask construction, dictionary, scratch, lookup, rebase, upload and tails. Use the [history frame and projection lemmas](WRELA_HISTORY.md) to keep observer scratch outside all authoritative and private outputs. A matching finite diagnostic supplies no general S5, S9 or device proof.

Use factorized `OpticalTT` scattering and sparse WHT synthesis as fast paths. Preserve the exact quantized reference. Integrate physical `DeltaFluxGI`, hierarchical refinement and overlap diagnostics.
Qualify the R3–R4 targets of 4K at 120 and 240 Hz and 8K at 60 and 120 Hz. Require exact agent observation and backend parity in each human mode.

Require P8 calibration to real scenes in motion as well as S5 execution parity. Publish which surface and sky cues residents can resolve and use through physical instruments.

### 5.2 Offline Optical FormulaBank Miner and Photogrammetry Ingest (`crates/wrela-tune/src/optical_miner.rs`, `photogrammetry_ingest.rs`)

#### 5.2.0 Pluggable Offline Reference Oracles (Procedural SDF, Photogrammetry, and AI-Authored 3D)

Keep the runtime `ObservePipe` interface invariant to the offline asset source.
Expose one `OfflineOracle` trait in `crates/wrela-tune/src/optical_miner.rs` supporting three offline inputs:

1. **Procedural SDF Oracle:** Sample elaborated shapes and botanical skeletons through the generated Lean oracle interface. Keep Rust syntax-blind.
2. **Photogrammetry Ingest (`crates/wrela-tune/src/photogrammetry_ingest.rs`):** Batch-fetch a SHA-256-pinned manifest of license-verified CC0 lighting-corrected PBR photogrammetry scans from Poly Haven, AmbientCG, and Smithsonian 3D. Support optional `.glb`, `.obj`, and `.ply` imports. Feed albedo, roughness, and normal maps into `TT-Cross` for dynamic `(θ_l, φ_l)` relighting. Fit a compact integer `shape` SDF collision hull alongside the `10.5 KB` `OpticalTT` and sparse `DefectM` residual.
3. **AI-Authored 3D Oracle (Optional Future Bridge):** Ingest procedural SDF or Blender PBR assets authored by multimodal coding agents through the identical `TT-Cross` + `OpticalMeraCert` pipeline.

Keep photogrammetry parsing inside untrusted offline `wrela-tune`. Pin the quantized reference asset. Check the collision hull, runtime integer representation and error envelope against that reference. Measure fidelity to the original source separately.

#### 5.2.1 Tricky Math: 6D Plücker Light-Field TT-Cross + Integer `ParAD` Distillation

Follow Sitzmann et al. (2021) [12] for Plücker ray coordinates and Oseledets & Tyrtyshnikov (2010) [13] for `TT-Cross` factorization:

1. **Parameterize Any Complex Object as a 6-Mode Tensor:**
   - Bound a procedural tree, branch cluster, or rock with a sphere of radius `R`.
   - Normalize the ideal direction `d` and form `m = o × d`. Bound the quantized residuals under S5. Specify a chart and seam rule for the four ray coordinates.
   - Quantize `(u, v, θ_v, φ_v, θ_l, φ_l)` to `n = 32` bins per axis. Treat four ray coordinates plus an eight-dimensional incident basis as a distinct profile with its own layout and cost.
2. **Run Adaptive `TT-Cross` (`maxvol` Pivoting):**
   - Target 12,000–50,000 oracle calls for the initial rank-8 fit with `n = 32`. Count sweeps, pivots, refinement and certification separately. The six-mode domain contains 1,073,741,824 entries. Sampling alone cannot certify it.
   - Factor into 6 cores `G_1..G_6` (`1×32×8` + five `8×32×8` cores = **`10,496 B` raw `i8`**).
3. **Quantize and Refine via `ParAD` (`ADMode.offlineDistill`):**
   - Quantize `G_1..G_6` to exact `i8` with per-core Q-shift scales.
   - Run 200 integer straight-through refinement steps on training rays. Select checkpoints on validation rays. Preserve an untouched evaluation set.
   - Target 3–5 KB compressed cores. Add residuals and a coverage certificate. Fall back to exact computation on every uncertified cell. Include the complete asset size and fallback rate.
4. **Build 3-Scale `OpticalMera` Hierarchy (Vidal 2007/2008 [15]):**
   - Level 0 (Far `> 15 m`): whole-tree `OpticalTT` (`10.5 KB`) + SGGX microflake canopy opacity.
   - Level 1 (Mid `2–15 m`): `Pga16`-articulated branch-cluster `OpticalTT`s swaying independently in wind.
   - Level 2 (Close `< 2 m`) uses twig and leaf clusters. Evaluate seams, occlusion and interpolation under S5 at every level. Prove any claimed isometry.

### 5.3 Certified Runtime Holographic `ObservePipe` (`WrelaIR/OpticalMeraCert.lean`, `cartridges/std/observe_holo.Wrela`)

Separate physical evolution from the five observer stages. Advance persistent `DeltaFluxGI` in the checked world transition. Use three `morton3d` radiance levels at `@slow`, `@med` and `@fast`. Propagate actual output differences under S5. Test a moving occluder, changing light, clipping and a one-unit rounding discrepancy against complete recomputation.

Compile all observation stages through the frozen 14-node `ParIR`. Extend the read-only proof for the actual `parScan` and `parTopK` writes. A schedule must pass structural inspection. Reject observation writes to canonical state.

1. **Coarse beams.** Derive conservative depths for 8×8 tiles. Collapse a tile only with full coverage and identical required outputs. A constant RGB tile need not have constant depth or sensor data.
2. **Ray contraction.** Transform rays into local coordinates with a checked inverse motor. Verify per-core shifts and signed-byte bounds. Target 80 packed dot operations per selected contraction. Test the hot path for wide emulation and division.
3. **Refinement.** Compact uncertain rays through `parSpeculate` and prefix sums. Include every uncovered cell. Use overlap disagreement for prioritization only. Measure occupancy and the tail of the refinement queue.
4. **Sensor and human output.** Send exact coefficients to the private sensor pipeline. For humans, combine WHT coefficients, top-K selection, interpolation, 2× or 4× scaling and an integer display LUT. Use the S5 certified ranking and final-channel bounds. Prove final RGB error under S5. Invalidate 32×32 dirty rectangles on every dependency change. Target a fused single write and present via `copyBufferToTexture`.
5. **Modal audio and spoken output (`ObserveAudio`).**
   - Drive a zero-float Q15 coupled-form modal resonator bank from `20 Hz` `8D AcousticWave` modes inside the listener `LightCone`.
   - Support three read-only human output modes (zero `stateHash` effect, zero human-voice deepfakes):
     - **Raw Lithophone:** Direct 8-shard basalt-and-quartz chords plus transcripts decoded from public signals only. Report undecodable signals explicitly.
     - **Klatt Formant Vocoder (Default Spoken Mode, Klatt 1980 [35]):** Map publicly decodable words via a `~120 KB` integer CMUdict table into 4 parallel Q15 bandpass formants. Excite those formants with each agent's unique 8-shard resonance (`~150 KB` total, `0` floats).
     - **CC0 Diphone + 8-Shard Mineral Convolution:** Stream a `~2 MB` `CC0` `i16` diphone bank from `cold_bank`. Convolve each utterance with the rig's unique 8-shard impulse response for clear long-form Socratic speech (`0` floats).
   - Require exact stereo i16 PCM across Lean, host, Wasm and the GPU audio implementation. Carry the vectors into Phase 45 for Pi 5 parity. Keep this output out of agent perception.

Use [R3](WRELA_FRONTIER_RESOURCE_MODEL.md) for the emitted workgroup budget. The 9,776-byte candidate assumes one packed word per plane sample. Full 8×i16 plus depth would require 20,144 bytes in that schedule. Stream, reuse or split passes under a 16,384-byte proof. Include synchronization and spills.

### 5.4 Procedural Steps for Phase 42

1. Implement `spec/WrelaIR/OpticalMeraCert.lean` verifying `OpticalTT` core bounds, SRAM `≤ 16,384 B`, and `DefectM` residual soundness.
2. Extend `WrelaIR/ParObserve.lean` and `ScanoutCert` to accept `OpticalMeraCert` schedules.
3. Implement `crates/wrela-tune/src/optical_miner.rs` (`OfflineOracle`, TT-Cross `maxvol`, `ADMode.offlineDistill`) and `photogrammetry_ingest.rs` (PBR and lighting-corrected 3D ingest + SDF collision hull fitter).
4. Implement `cartridges/std/observe_holo.Wrela` and `cartridges/bench_v2/phase42_holo_forest.Wrela` (10,000-tree swaying forest + dynamic sun/torch light).
5. Implement `crates/wrela-gpu/src/holo_scanout.rs` with `copyBufferToTexture` scanout and dirty-tile tracking.
6. Write `crates/wrela-cli/tests/phase42_scanout.rs` verifying bit-exact `frameHash` parity (`Wasm == Metal`), `DefectM` accuracy vs. offline reference, and negative rejections (`> 16 KB` SRAM, unverified `OpticalTT` overflow, float contamination).
7. Benchmark `4K` (`3840×2160`) and `8K` (`7680×4320`) frame times plus 64-agent batched `64×64` WHT `sensorium[a]` throughput on Apple M4 Metal.
8. Run `(cd spec && lake build && ./check-axioms.sh)` and `cargo test --offline`.
9. Commit Phase 42 and pass independent fresh-context review before accepting Phase 43.

### 5.5 Phase 42 Exit Gate

- Repeat C1 with the production observer and transformed instrument rays. Require W8 measurement gains through ordinary sensors, full read-only parity on dynamic scenes and the available B8 route. Qualify each optical regime separately.
- Run B7 across regional, page and workpiece boundaries. Use S9 to invalidate changing occluders, long sightlines and reflections. Match S5 against full evaluation. Require the same physical history under different read-only camera traces.
- `wgslTextZeroFloatAudit = true` and `var<workgroup> ≤ 16,384 B` hold for every emitted `ObservePipe` shader.
- Qualify both the 200,000-leaf tree and a photogrammetry asset. Require ≤96 packed dot operations per rank-8 contraction, including a verified per-core range. Report total work per output ray with all refinements.
- Prove S5 coverage and final human `L∞ ≤ 2` RGB LSBs. Require exact sensor coefficients and exact-mode frames. Compare bytes, `frameHash` and `audioHash` within each mode under varied legal schedules. Repeat the same audio query at different display rates and require an identical consumed PCM stream.
- Demonstrate 64 simultaneous 64×64 foveated views feeding `TierLCortexLive` without RGB materialization. Require no physical or cognitive effect from changing the human view.
- Meet all four R3 display rates under R4 on the declared M4 profile. Include the 10,000-tree benchmark, fully dirty scenes, audio, sensor work and dynamic GI. Keep missed rates open.

---

## 6. Phase 43: Long-Horizon Multi-Generational Runs, `SeedBundle`, and Final Verification Closure

### 6.1 Objective

Unite geology, botany, metallurgy, physical knowledge scrolls, `TimeBridge`, `AgentMindV2`, and `ObservePipe` into one flagship showcase world (`cartridges/showcase/FrontierWorld.Wrela`).
Run 100,000 and 1,000,000 world ticks as baselines. Extend to actual cohort replacement under E5 and the G3 lost-civilization experiment. Report aggregate agent-ticks separately.

### 6.2 `cartridges/showcase/FrontierWorld.Wrela` and Browser `wrela-web` Upgrades

- Assemble `FrontierWorld.Wrela` importing `std/time_bridge.Wrela`, `std/geology.Wrela`, `std/botany.Wrela`, `std/matter.Wrela`, `std/world_regions.Wrela`, `std/assemblies.Wrela`, `std/instruments.Wrela`, `std/ecology.Wrela`, `std/knowledge.Wrela`, `std/library_3d.Wrela`, `std/museum_3d.Wrela`, `std/gallery_2d.Wrela`, `std/games_3d.Wrela`, `std/socratic_tutor.Wrela`, `std/agent_mind_v2.Wrela`, `std/moral_v2.Wrela`, and `std/observe_holo.Wrela`.
- Stock the 3D Project Gutenberg `ShelfBrick` wings with `1,000+` verified copyright-open `WaveScroll` volumes (expanding to `10,000+` via `cold_bank : formula_slab`). Keep Zone 15 sealed for unseen evaluation (E4 exact overlap checks).
- Place Northlight in the production landscape with the shared B2 first-person camera. Preserve reach, occlusion, scale and the user's place on the page during a round trip on foot. Keep the study fixture compatible with Phase 45's `WrelaDesk.Wrela`.
- Support local typing, public pointing, artifact handoff and listening under B3. Entering text must never trigger movement. Keep private notes and unsubmitted speech outside the agent's input.
- Retain these tools in `crates/wrela-web`.
  1. 1-click `NativeRig` raw integer inspector (`stateHash`, ledger error in mJ, `k=256` columns, `E_met`) and permanent non-anthropomorphic geometry (zero faces, zero friendship meters, zero guilt hooks).
  2. Live inspection lens toggle rendering `sensorium[a]` and `mind[a].predicted_sensorium` through the verified WHT-to-RGB scanout decoder.
  3. `TimeBridge` gear controls (`1× Realtime`, smooth `Burst` ramp, explicit `PAUSED (Δτ = 0)` `.wrela-life` export/restore).

### 6.3 Long-Horizon Verification Suite (`crates/wrela-cli/tests/phase43_long_horizon.rs`)

1. **Developmental runs and `SsmJepaPrior` comparison.** Validate every invariant with four experts (16M weights) on M4. Test `GodelSwitch` updates with 16 experts on a Colab L4. Then use §6.3.1 for the 64-agent runs with 128–256 experts (2B–4B full `E8` weights, target ~64M operations per agent-tick). Compare paired `arm_tabula_rasa` and `arm_ssm_jepa` cohorts on weight occupancy, engineering, verified proofs, `F4` seminar discourse and cultural transmission.
2. **Input and timing.** Pass all E2 controls, S2 closed-world invariance across 1×, 100× and pause, and identical interactive tape replay. Measure adaptation to changed human timing in an independent intervention.
3. **Layer D.** Execute E5 at 50, 100 and 200+ generations. Publish actual turnover, lifetime distributions, resource flows, occupancy and all five outcomes against fixed and adaptive challengers.
4. **Portability and receipts.** Implement S6 full-world lineage proofs and R5 packaging. Demonstrate a ≤2.0 MB gzipped seed, counted dependencies, verified execution and byte-identical paused restore in `wrela-web`. Verify the actual full-state relation and its links to any recursive segments.
5. **Sealed interactive reasoning.** Run the E4 and E8 `WaveCanvas` booth on previously unseen tasks with zero instructions. Preserve exposure history and move-level receipts. Use the authorized official protocol separately for an ARC-AGI-3 score. An inaccessible task set leaves the official and zero-overlap claims open.
6. **Mandatory E5 checks.** Report each of the three markers at every milestone. Pause and archive immediately on any trigger. Require user authorization before resumption.
7. **Lost civilization.** Execute G3. Transfer only declared artifacts. Run the [G3 records and tools comparison](WRELA_FRONTIER_GRAND_CHALLENGE.md#separate-information-equipment-and-selection). Report discovery frequency, transfer given discovery, and end-to-end success on all lineages. Require L5–L6 including improvement after environmental change.
8. **Browser playtest.** Publish the B4 scene comparisons, B5 unprompted sessions, complete permitted exchanges and B6 retest record. Score first-person handling, appearance, clarity and conversation separately.
9. **Regional qualification.** Run W1 region, W6 and E7, the G7 rehearsal and E6 repeated cohorts. Include remote effects during absence, a season, interrupted Spot recovery and 64 concurrent occupied sites. Record the full R7 ledger.
10. **One research lifetime.** Enroll the index individual before any success. Record R8 day, month and year checkpoints in an independent long-lived profile. Preserve the short turnover tests. Run E8 solo evaluations and the G8 proof and invention sequence, including the W8 device feasibility test. Start the B8 historical record.

#### 6.3.1 Single-GPU execution on G4 Spot

Use one [`g4-standard-48`](https://docs.cloud.google.com/compute/docs/gpus/) Spot VM with one full NVIDIA RTX PRO 6000 Blackwell (96 GB GPU memory, 48 vCPUs, 180 GiB host memory). On 2026-12-14 Google approved a global limit of one GPU for `phit-compute-rw343`. The project also had one preemptible RTX PRO 6000 in its `us-central1` quota.

First apply [E9](WRELA_FRONTIER_EXPERIMENT_PROTOCOLS.md#e9-commit-to-the-decisive-experiment) and [the monthly credit limit](WRELA_FRONTIER_RESOURCE_MODEL.md#cost-of-the-decision). Keep routine development on M4. Reserve the single GPU for decisions that need its memory, bandwidth or execution path and for the full qualified campaign. This plan allocates no paid resources by itself.

1. **Check capacity.** Before launch, check unused [global and regional quota](https://docs.cloud.google.com/compute/resource-usage). Try [Iowa zones](https://docs.cloud.google.com/compute/docs/regions-zones/gpu-regions-zones) `us-central1-b`, `us-central1-c` and `us-central1-f` in turn. Quota does not reserve a VM. If Spot capacity is unavailable, defer the run.
2. **Verify the device.** On the Linux VM, record the driver and run `cargo test --locked -p wrela-gpu parallel_burst_zero_float_and_gpu_parity -- --nocapture`. Require the [test log](../crates/wrela-gpu/src/host.rs) to identify the RTX PRO 6000 on Vulkan and the GPU hashes to match the CPU reference. A skipped test leaves this check open.
3. **Measure fit.** Start with 64 agents and 128 experts in a short headless pilot. Check S1 address limits and actual `wgpu` binding limits for every partition. Measure R2 peak host and device allocations including replay, checkpoints and verifier buffers. Repeat at 256 experts before committing to that scale. Record any configuration that fails to fit as blocked.
4. **Test Spot recovery.** Save a checked `.wrela-life` checkpoint to durable storage outside the VM at committed tick boundaries. Include the input cursor, cold pages, S6 receipt chain and E5 monitor state. Interrupt a pilot, restore on a fresh VM and compare the final state, ordered events, ledger and stop decisions with uninterrupted replay. Keep E5 stops paused until the user authorizes resumption.
5. **Run one arm at a time.** Use the same seed, input tape and hardware profile within each pair. Alternate which arm runs first across pairs. Measure both 100,000 and 1,000,000 committed world ticks per arm with `0 mJ` drift, then extend to the registered generation targets. Count replay time and cost once per attempt and credit each committed tick only once.

### 6.4 Procedural Steps for Phase 43

1. Write `cartridges/showcase/FrontierWorld.Wrela` importing all Phase 40–42 stdlib modules.
2. Update `crates/wrela-web` with the `NativeRig` inspector, `predicted_sensorium` scanout lens, and `TimeBridge` controls.
3. Implement `WrelaVerify/WorldLineage.lean` and its checked `wrela-ivc` adapter. Implement `crates/wrela-cli/tests/phase43_long_horizon.rs` covering all blind controls, closed and interactive clock cases, Infinite-Game ablations, and `SeedBundle` + `IvcProof` checks.
4. Qualify the G4 Spot VM and run the paired experiments under §6.3.1. Archive significant lineages as paused `.wrela-life` snapshots. Verify the archives off the VM before releasing it.
5. Run `(cd spec && lake build && ./check-axioms.sh)`, `python3 scripts/check_live_wiring.py`, and `cargo test --offline`.
6. Write `docs/WRELA_FRONTIER_WORLD_REPORT.md` with exact measured hardware numbers, raw hashes, negative results, and the E5 welfare and honesty results.
7. Commit Phase 43 and pass independent fresh-context review before accepting Phase 44.

### 6.5 Phase 43 Exit Gate

- Verify the first year of the continuing individual, including its active project, exposure history and storage costs. Report W8 measurement and construction results, W9 ecological and cultural controls, and every E8 failure. Use independent forks for evaluation.
- Require W1 regional qualification, E7 regional control, E6 cohort comparisons and a B7 return after restore. Measure R6 under the same execution, population and exposure budgets in §6.3.1. Reserve continental claims for Phase 44.
- Every theorem in `spec/WrelaVerify/Audit.lean` passes `./check-axioms.sh` strictly within `{propext, Quot.sound, Classical.choice}` with zero forbidden tokens.
- `FrontierWorld.Wrela` demonstrates bit-exact multi-backend parity (`DeclEval == ParIR == AuditWasm == AuditWGSL`), `0 mJ` ledger error, `frameHash` parity, and `<= 2.0 MB` gzipped `SeedBundle` with valid `IvcProof`.
- Require all original controls, E5 welfare and UI restrictions, S2 timing cases, and decoded-state continuation after clean cold restore. Reject altered assets, events, inputs and cold pages.
- Pass B5–B6 in an actual browser with the real agent, first-person camera and desk. Include first impressions, optional follow-ups, unresolved confusion and measured interaction latency.
- Publish the §6.3.1 device log and interruption replay result with R4 throughput, peak memory, recovery time and cost per simulated day. Report actual generation counts and all preregistered outcomes including the sealed ARC booth. Qualify the 1,000-volume baseline and the 10,000-volume streaming target separately.
- Require replicated G3 reconstruction gain, a separate records effect and compounding under G2 L5–L6. Report independent and human-assisted lineages separately.

---

## 7. Phase 44: Bit-Exact Time-Parallelism, `HashlifeDag`, and Archipelago `HubConvergence`

### 7.1 Objective

Deliver an uninterrupted century of committed 20 Hz world time with certified fast paths. Cross the joint R9 one-hour milestone and continue through the AC8 one-minute requirement. Measure wall time and speedup by regime against the best exact serial baseline.
Keep `ParStmt` frozen at 14 nodes by composing bit-exact schedule transforms over `parSpeculate`, `DefectM`, `LightCone`, `HoloTree`, `HTable`, and `parScan`.
Combine independent discoveries through embodied contact and public artifacts. Require an independently verified L8 result. Keep parallel exploration separate from single-world acceleration.

### 7.2 Speculative Parallel-in-Time `Parareal` and Recursive `MGRIT` (`wrela-host/src/parareal_sched.rs`, `WrelaVerify/TimeWarpCert.lean`)

Use Parareal-inspired prediction [29] and multilevel schedules inspired by MGRIT [33]. Prove correctness through S6 regardless of predictor quality. Do not assume convergence from a method name.

1. Partition `H = P × W` ticks plus any final shorter interval into windows. Target 64–1,024 simultaneous windows where memory permits.
2. Predict starts from checked inputs, coarse physics and current motor programs. An isolated, public predictor may propose states without writing to any mind. It may use the certified Stage-0 prior as a host heuristic. Never export a private adapter. Treat each proposal as untrusted even in a prior-assisted cohort. Charge sequential work along the prediction chain.
3. Test recursive coarse levels spanning 16, 256, 4,096 and 65,536 ticks. Include the cost of coarse propagation, restriction, correction and verification.
4. Run exact fine transitions concurrently into isolated private buffers. Include pending events, private updates, input consumption, cold writes and all checkpoint obligations.
5. Compare starts with the previous verified ends. A hash mismatch rejects immediately. A match requires exact S6 equality evidence. Commit only the certified contiguous prefix from the actual initial state.
6. Discard speculative effects beyond the prefix. Reuse a later candidate only after validating all its dependencies. After three failed iterations or progress below two windows, halve concurrency toward serial.
7. Prove `parareal_equiv_serial` and `mgrit_equiv_serial` for state **and** trace. Include a forced hash collision, a correct endpoint with a missing event and an altered private journal among rejection cases.

### 7.3 Causal `LightCone` SRAM Bubbles and Lazy Causal-Cone Realization (`wrela-host/src/lightcone_sched.rs`)

1. Compute the full backward dependency region for each proposed output. Include propagation, sensing, actuator reach, edges, clock holds, allocation, shared reductions and queued events [30,31].
2. For a uniform per-tick bound `r` and initial read radius `R`, use a conservative margin `R + Kr`. Two equal isotropic cones are disjoint when the center distance exceeds twice that margin. Prove a separate bound for directed or nonlocal dependencies.
3. Target 1–4 nearby agents and 64–1,024 ticks between global synchronizations. Use R3 to choose a certified streamed working set. Shrink `K` or synchronize before an uncertified dependency.
4. Commit only the valid interior. Resolve shared edge transfers once in canonical order. Validate event traces and capacity reservations before publishing any result.
5. Sleep regions only with an S6 influence proof. Preserve actual incoming transfers, forcing histories, reachable effects and pending deadlines. Sky hashes alone cannot reconstruct boundary conditions.
6. Reconstruct using verified jumps or serial catch-up before first possible influence, including influence through another sleeping region.
7. Prove `lightcone_bubble_equiv_lockstep` and `lazy_cone_equiv_eager`. Include cross-chunk hydrology, growth, sound, light and unexpected visits.

### 7.4 3D `HashlifeDag`, Public Temporal Operators, and Event-Driven Skipping (`wrela-host/src/hashlife_dag.rs`, `std/time_warp.Wrela`)

Apply the same S6 transition interface to spatial reuse [34], exact programs and event skips.

1. Canonicalize deterministic `2^k`-sided tiles in a hash-consed DAG. Include verified halo contents, clock phase, configuration, inputs, event obligations and any relevant learning state.
2. For `k ≥ 2` test `2^(k−2)` steps only when the dependency margin fits. A centered half-width output with unit propagation has that margin. Derive the actual bound per rule.
3. Use S10 to mine parameterized operators from public physics. Reuse the typed combinator language in a separate public store. No access to private `KBank` entries. Require an independently checked equivalence proof and domain predicate before use. Treat sampled fits as predictors only.
4. Compose adjacent jumps by the S6 append law. Feed verified operators back into the miner to discover cheaper implementations of recurring sequences under [S10](WRELA_FRONTIER_SEMANTIC_CONTRACTS.md#recursive-discovery-of-faster-jumps). Count cache misses, key construction, exact equality, trace expansion and validation. Logarithmic levels do not guarantee logarithmic work.
5. Bound the active DAG cache to 128 MB with deterministic eviction. A missed reuse opportunity must preserve the canonical execution.
6. For `EventSkipCert` prove an event-free half-open interval under conservative `HoloTree` bounds. Include learning, sleep replay, resource thresholds, pending transfers and E5 monitors. Apply the S6 first-stop rule to every schedule, including skips composed from other certified skips. Stop before the earliest uncertain event.
7. Test S4 endpoint coalescence as a way to launch independent suffix computation. Preserve earlier events and intermediate training state. Compare against ordered maps, exact closed forms and serial execution.
8. Prove `hashlife_dag_equiv_serial` and `event_skip_equiv_serial`. Benchmark the R4 selector with validation, rejected work and fallback included.

#### 7.4.1 Recursive jump discovery

Can a second round of discovery save work after the first round has already found a shortcut? Give `jump_miner.rs` the verified public operators from the previous round. Ask it to simplify patterns in their use. Check each replacement independently through S6 before allowing the scheduler to use it.

Start with an empty reservoir receiving alternating transfers of 2 and 3 units from a funded source. Discover a two-tick operator, then use it to derive a summary for repeated pairs. With sufficient source and capacity, four pairs transfer 20 units. A detector for a level of at least 12 must instead stop the run on tick 5 at level 12. Check the source debit and ordered transfer trace in both runs. Change the rate inside a pair and require a split or exact replay. Repeat on unseen starting levels, phases and boundary inputs.

Compare optimized serial execution, one round of discovery with literal composition, and recursive discovery under matched budgets. Freeze the search policy before evaluation. For each depth record accepted uses, rejected work, committed ticks, cumulative wall time and the first reuse count that repays discovery and checking. Report when a level never breaks even. Use whole-run R4 comparisons to avoid counting the same saving twice. Revert to the best verified alternative when the workload changes and savings disappear.

### 7.5 Independent archipelagos and zero-telepathy `HubConvergence` (`wrela-host/src/archipelago.rs`, `std/hub_convergence.Wrela`)

Use independent island trials for exploration. Physical contact changes the world. It is a declared experiment with its own serial reference. No equivalence to a single longer isolated trajectory is implied by parallel replicas [32].

1. Run 16–1,024 islands with immutable base pages and versioned private copy-on-write changes. Use the R2 sharing ceiling. Measure the 36×–114× hypothesis only at eligible replica counts. Charge shared indices and private changes.
2. Transfer physical `WaveScroll` records, tools and embodied emissaries to the hub through paired export and import events. Debit travel, conserve all inventories and preserve each emissary's private state. Verify unique ownership in transit and exactly-once import under G4.
3. Restrict teaching to local demonstrations, paid speech and physical records inside `BlanketScope`. Prohibit weight averaging and private inspection.
4. Organize public claims by source, compatibility and independent tests. Use `H⁰/H¹` diagnostics only with the S5 witnesses. Shelve conflicting evidence side by side. Require physical replication or a checked proof for verified status.
5. Run G4 sham contact, source removal and recombination controls with equal resources. Require a replicated L7 synthesis and an L8 result under G5.
6. Test Gen-2 `SsmJepaPrior` only in its own arm. Regenerate unlabeled physical regimes without legible content, teaching signals or rewards. Recertify the training chain under S4 and compare against fresh tabula-rasa cohorts.

### 7.6 Bit-sliced execution and measured limits

Pack signed ternary planes and `hv4k` into words. A Boolean operation handles 32 bits. Report instructions for a complete ternary update, carries, unpacking and reductions. Test M4 matrix and GPU integer paths where available. Require exact output parity.

Measure the hypotheses of 95–99% accelerable serial time and 1–5 µs per novel complete tick independently. Apply R1 and R4 to distinguish aggregate parallel throughput, complete tick latency, useful work and overhead. Publish the measured unaccelerated fraction. Do not assume a general lower bound or speedup for online learning.

#### 7.6.1 How to earn a fast century

Start with the [R9 time and traffic limits](WRELA_FRONTIER_RESOURCE_MODEL.md#r9-one-century-in-under-one-hour). On the M4 find which events force the next tick, then try to remove the largest measured source of repeated work. Keep one semantic reference. Test each mechanism alone, then measure their interaction on the same evolving world.

| Mechanism                                          | First local experiment                                                                                                                                      | Condition for scaling                                                                                                                                                       |
| -------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Compile repeated experience                        | During S8 sleep, turn a successful private routine into a guarded procedure in the agent's `KBank`. Change one observation midway.                          | Measure learning under E6 and exact execution under R6 separately. Interrupt correctly and charge the reference mind for every logical action.                              |
| Generate weights where they are used               | Run the [S4 factored expert](WRELA_FRONTIER_SEMANTIC_CONTRACTS.md#generated-experts) with a private residual. Update one coefficient and force a cold read. | Reproduce outputs and training effects. Pass the R2 fit and R9 coverage tests.                                                                                              |
| Synthesize longer exact transitions                | Use S10 to propose `J(S,n) = Fⁿ(S)` for a growing plant, moving cargo and recurring private memory updates under the same input sequence.                   | S6 checks state, ordered trace, ledger and first stop. Measure actual accepted lengths and all rejected work.                                                               |
| Advance regions at different rates                 | Place a conversation beside a long transport route. Change the route during transit under W5.                                                               | Recover the first causal effect at the exact tick. Credit only a contiguous world history.                                                                                  |
| Reuse matching work across space and time          | Index recurring neighborhoods with `HashlifeDag` and invalidate only affected outputs with S9 `DeltaEval`. Force a collision and a remote observation.      | Check exact dependencies and privacy. Charge insertion, comparison, eviction and reconstruction.                                                                            |
| Let the host improve its schedule during execution | Profile recurring stalls, propose a cheaper implementation, check it and run a bounded comparison. Try a sudden change of regime.                           | Use a frozen selection policy and disjoint tuning inputs. Switch only at verified boundaries when savings cover discovery and checking. Revert on a miss. Charge all costs. |

The host may optimize execution using permitted metadata. It cannot teach a mind, change its resources or make timing visible to agents. Freeze the online optimizer before evaluation. Log its decisions, test with it disabled and reproduce the same trajectory. Keep agent invention and learning inside S8–S12 with separate scientific controls.

### 7.7 Procedural Steps for Phase 44

1. Implement `spec/WrelaVerify/TimeWarpCert.lean` with all six equivalence theorems (`parareal`, `mgrit`, `lightcone_bubble`, `lazy_cone`, `hashlife_dag`, `event_skip`).
2. Register all `TimeWarpCert` theorems in `spec/WrelaVerify/Audit.lean` and add negative tests in `AntiVacuity.lean`.
3. Implement `cartridges/std/time_warp.Wrela`, `std/hub_convergence.Wrela`, and `bench_v2/phase44_century_burst.Wrela`.
4. Implement `crates/wrela-host/src/parareal_sched.rs` with adaptive `P` backoff, recursive `MGRIT` levels, and S6 state and trace witnesses.
5. Implement `crates/wrela-host/src/lightcone_sched.rs` for certified tiled bubbles, deterministic halo sync, and lazy causal-cone realization.
6. Implement `crates/wrela-host/src/hashlife_dag.rs` with hash-consed `morton3d` space-time DAG memoization and bounded LRU eviction. Integrate S9 and `jump_miner.rs` under S6. Run §7.4.1 with recursive discovery enabled and disabled. Check proven fast paths and forced fallback on each applicable schedule.
7. Implement `crates/wrela-host/src/archipelago.rs` with Silk Road caravans, Elder Emissaries, Sheaf `H⁰/H¹` curation, and Gen-2 `SsmJepaPrior` hooks.
8. Add a CI check in `scripts/check_live_wiring.py` forbidding cross-agent brain-weight averaging (`FedAvg`) and private-mind peeking during curation.
9. Write `crates/wrela-cli/tests/phase44_time_warp.rs` testing `100,000`-tick state and event parity across serial, bubble, lazy-cone, `HashlifeDag`, `Parareal`, `MGRIT` and `EventSkip`. Use the checked integrated schedule for day, year, decade and century qualification. Include an adversarial split across an E5 stop.
10. Add negative tests rejecting forged boundary hashes, uncertified overlapping `LightCone` writes, stale `HashlifeDag` entries, and missed `HoloTree` collisions.
11. Benchmark routine, world-only, and chaotic multi-agent speedups on Apple M4 Metal. Evaluate the R4 scheduler against fixed policies. Run E9 selection and the W7 continental campaign under §6.3.1. Attempt R9 on the integrated schedule. Append R4, R6–R9 and G4–G8 evidence to `docs/WRELA_FRONTIER_WORLD_REPORT.md`.
12. Run `(cd spec && lake build && ./check-axioms.sh)`, `python3 scripts/check_live_wiring.py`, and `cargo test --offline`.
13. Commit Phase 44 and pass final independent fresh-context review.

### 7.8 Phase 44 Exit Gate

- Require a separate R8 century with the same identity, lifelong retention and G8 evidence. Test interrupted individual research under C3.7. Publish M1–M4, E8 scores, the W8 programmable machine, W9 historical consequences and the B8 30-year visit. Report blocked external verification separately. An incomplete G8 result leaves the individual frontier open.
- Require the W1 continental profile, W6–W7 remote effects, E7 continental control, B7 browser review and G7 discovery and transmission. Locate the integrated achievements on the century timeline. Keep all counterfactual forks and replication runs separately identified.
- Test every §2.5 mechanism under E6. Publish all eight R6 results, including unanswered ratios. Require joint evidence of replicated learning gains and exact simulation speedup. Keep unachieved numerical goals open.
- All six equivalence theorems in `WrelaVerify/TimeWarpCert.lean` pass `./check-axioms.sh` within `{propext, Quot.sound, Classical.choice}`.
- Require 100,000 ticks of exact canonical state, event and ledger parity across all schedules, then one-day, one-year, one-decade and one-century runs under R1. Exercise every optimization and reject forced mutations before allowing serial fallback.
- Complete 63,072,000,000 committed ticks on one integrated lineage. Require gap-free checked intervals, exact checkpoint replay samples, continuous E5 coverage and zero ledger error. Publish the real elapsed time.
- Require P1 global coverage, circumnavigation, cross-face transfers, P9 discovery trials and an uninterrupted coupled planetary century. Keep separate rows for the original R9 claim and the planetary extension, with the same strict deadline for each speed claim.
- For each fast century require the same run to meet the G6 cohort, activity and representation criteria and the corresponding R9 deadline. Require AC8 for overall completion. Record the fastest verified result and first limiting cost even on a miss. Keep the joint target open until observed and independently reproduced.
- Deliver G4 physical exchange across at least 16 islands, the 1,024-island scaling study, no private leaks, L7–L8 replication and the G6 integrated record.
- Require the R4 workload matrix, including novel-tick and eligibility targets, p99 latency, costs, failures and speedup against the optimized serial implementation. Publish an acceleration-disabled comparison on matched tractable horizons. Use checked interval composition for the century, without extrapolating the qualification from shorter runs. Keep unachieved performance claims open.

---

## 8. Phase 46 (Optional Expansion): Solid-State Micro-Fabrication and Electroluminescence

Phase 45A–45D remains the standalone [Pi 5 OS](WRELA_PI5_OS_ARCHITECTURE.md). Preserve that sequence. Enable the optional expansion only after its prerequisites pass.

### 8.1 Objective

Extend conserved mesoscale matter (two inventory blocks initially, with additional typed blocks as needed) with zero-cheat semiconductor physics, optical photo-etching, electroluminescent screens, and proved sparse circuit compaction.
Forbid special-case `SiliconWafer`, `Transistor`, `Cpu`, or `Monitor` item structs.

### 8.2 Unified `morton2d` Polished Surface Layers and Five Physical Mechanisms (`cartridges/std/solid_state.Wrela`)

1. **General Polished Surface Layers:** Generalize `WaveCanvas` so any polished flat solid carries an optional `cold_bank` `morton2d` surface layer (`1024 × 1024`). Handle painted art, scroll ink, carved reliefs, and etched semiconductor films with one unified data structure.
2. **Material and charge accounting.** Extend `C` and `S` for silica, silicon, explicit dopants, films, reagents, copper and all products. A balanced simplified reduction is `SiO₂ + 2 C → Si + 2 CO`. Validate reaction conditions independently. Model donor and acceptor populations, mobile charge, fields, insulated gates and contacts. Derive rectification and channel response from the calibrated local model. Test current versus voltage curves before using a digital abstraction.
3. **Optical patterning.** Model finite resolution, exposure, etching, alignment and diffusion. Use local scale metadata and exact conversions across surface refinements. Test progressive miniaturization from mm toward µm and nm. Require a justified resolution and material model at each scale. Changing coordinate units cannot earn a finer feature claim.
4. **Electroluminescence.** Partition paid electrical energy between optical emission, stored energy and heat. Integrate over the substep with carried residues. Inject the emitted bands into the physical radiance transition and test both observers.
5. **Nonlinear optics.** Test intensity-dependent absorption and refraction under a declared material model. Include field storage, transmitted and reflected light, and heat. Compare the physical truth table of an optical gate against measured inputs and control materials.

### 8.3 Proved Sparse Circuit Compaction and Physical `RC` Clock Limits (`WrelaVerify/SparseCircuitCert.lean`)

1. **Sparse compaction.** Prove `sparseCircuit_equiv_fullGrid` over field, charge, thermal and optical state, output events and every relevant substep. A zero DC conductance does not exclude capacitive coupling. Elide a path only with a complete dependency proof. Invalidate on heating, diffusion, rewiring or changed coupling.
2. **Timing.** Derive `τ = R C` in consistent units for a first-order section. Model thresholds, loads, thermal feedback and propagation explicitly. For an ideal rising step from zero, `t_cross = −RC ln(1−V_th/V_in)` for `0 < V_th < V_in`. Use certified integer enclosures for analytic jumps or integrate the declared discrete reference. Check equality to that reference separately.
3. **Substeps.** A 1 kHz signal spans 50 cycles per 50 ms world tick. A sample at every tick boundary can show a constant value. Check internal edge counts and pulse widths, including simultaneous events and oscillators whose phase shifts relative to the world clock. Resolve transitions on a synchronized internal clock or by exact event times. Carry charge, thermal energy and phase across world ticks. Debit `I²R Δt` to the source and credit heat once. Check the 20 Hz–1 kHz range and refinement limits against reference waveforms.

### 8.4 Phase 46 Exit Gate

- Repeat W8 at electrical scale with independently written programs and an instrument calibrated on unseen inputs. Compare against the earlier mechanical implementation.
- Couple the fabricated device to a W4 instrument or feedback mechanism. Test a remote consequence, parasitic effects and recovery under new loads. Recheck S9–S10 dependencies and W6 calibration at the finer scale.
- `sparseCircuit_equiv_fullGrid` passes `./check-axioms.sh` within `{propext, Quot.sound, Classical.choice}`.
- Fabricate a photo-etched ring oscillator with an odd number of NAND inverters and physical delay, a nonlinear optical NOR gate and a 16×16 LED grid. Verify fan-out, oscillation, logic levels, S3 accounting and the configured thermal failure case. Require zero hardcoded circuit structs. Score autonomous rediscovery separately under G5.

---

## 9. Required falsification tests

Track each row against the cited contract. The negative fixture must exercise a reachable path. Disable fallback during rejection tests and prove safe recovery separately.

| Risk                    | Required counterexample or stress case                                                                                                                                | Owner           |
| ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- |
| Compiler reach          | Reject a real statement, mutate one emitted operation, alternate input frames and test a misleading interpreter fallback.                                             | 39.5–43 · S1    |
| Pacing and age          | Alternate 3× and 1×. Cross 2³² with a queued event and pause. Reject forged acceleration.                                                                             | 39.5, 40 · S2   |
| Inventory and energy    | Wrap a column, drop a gas, overfill a cell, prune into a full pool and cross a latent plateau.                                                                        | 40 · S3         |
| Dormant work            | Perturb a neighboring cold tile, delayed glow or wet boundary before any visitor arrives.                                                                             | 40, 44 · S6     |
| Learned access          | Change private storage order, hidden content, cache pressure and unrelated random draws.                                                                              | 41A · E2        |
| Arithmetic              | Reject reassociated rounded SSM pairs. Test negative fixed points, clipping, gradient overflow and rank collapse.                                                     | 41C–E · S4      |
| Search                  | Cycle through mutually dependent subgoals, exploit renewal and select an irreducibly noisy distractor.                                                                | 41D · E3        |
| Grounding               | Include an always-refuse policy, contradictory peers and contaminated test material.                                                                                  | 41E · E4        |
| Constitutional limits   | Attempt unauthorized edits, unsupported accusations and adaptive exploitation of restoration.                                                                         | 41F–G · E5      |
| Optics                  | Exercise an uncovered ray, a quantized seam, a non-additive light update, oversized SRAM and hot-loop wide arithmetic.                                                | 42 · S5, R3     |
| Lineage                 | Change a private page or program while keeping the scalar receipt intact. Test a missing dependency on restore.                                                       | 43 · S6, R5     |
| Decision value          | Compare a high-information distractor against a noisy useful probe. Hide an essential distinction until the second action.                                            | 41C–D · E3      |
| Cultural attribution    | Preserve layout and tools while removing instructions. Repeat with a fresh private store and zero original agents.                                                    | 43 · G3         |
| Stop coverage           | Split 1,001 consecutive samples across two individually clean blocks. Check recovery of the first stop and its trace.                                                 | 39.5, 44 · S6   |
| Speculation             | Force a digest collision, late input, equal endpoints with missing events and a high rollback rate.                                                                   | 44 · S6, R4     |
| Curation                | Supply mutually consistent false records. Remove a source tradition and compare synthesis.                                                                            | 44 · G4         |
| Browser experience      | Type movement keys into a sheet, blur mid-turn, try to walk through a closed pane, move the referent before contact and return from an interrupted conversation.                      | 39.5–45 · B1–B8 |
| Learned structure       | Give a sparse-looking process a hidden common cause, then reverse it. Require uncertainty or revision after intervention.                                             | 41C · S7        |
| Program costs           | Overflow a logical leaf count, expire a nested subgoal and charge sleep tuning against a small budget.                                                                | 41D–G · S8      |
| Invalid reuse           | Insert into an empty query range, flip a tie, change one future draw or alias an earlier ordered write.                                                               | 39.5–44 · S9    |
| Jump discovery          | Change a guard halfway through a doubled interval. Force a monitor crossing despite equal endpoints.                                                                  | 44 · S10        |
| Recursive jump discovery | Change a nested operator version and reject stale dependents. Give the miner a longer jump that only calls its children and verify it earns no speedup credit without measured savings. | 44 · §7.4.1     |
| Regional ownership      | Split a wet cell, evict during transit and merge on receipt. Move the camera without moving a body.                                                                   | 40–44 · W2–W6   |
| Scale and agency        | Replace a watershed with disconnected scenery, duplicate a response variable and remove a required physical link.                                                     | 41–44 · E7, W7  |
| Performance attribution | Disallow additional simulated thought from faster host execution. Repeat with validation and cold starts fully charged.                                               | 41–44 · E6, R6  |
| Compiler path           | Accept a wrapped squared distance, omit a typed operation, report empty SSA as proof of execution or hide a transient law failure. Require the relevant gate to fail. | 39–42 · C1–C3   |
| Personal discovery      | Mix specialists across tasks, import a vocabulary, change a theorem binder or reveal an answer through verification timing.                                           | 41–44 · S11, E8 |
| Lifelong improvement    | Leak a test branch into the main history, restart an expired project for free or replace the subject between checkpoints.                                             | 41–44 · S12, R8 |
| Physical richness       | Reassign a material on observation, use a decorative meter, erase a migratory population on eviction or substitute a hidden calculator.                               | 40–46 · W8–W9   |
| Local feedback          | Complete a stale check after a newer failing edit. Change only an import or asset. Reject old results and reproduce the actual fault.                                 | All · C5, E9    |
| Fast century            | Count aliased generator slots, substitute a fresh learner, omit cold synthesis time or count the fastest region past a global stop. Reject each claim.                | 44 · G6, R9, W5 |
| Fabrication             | Retain zero conduction with nonzero capacitance. Change thermal coupling mid-cycle.                                                                                   | 46 · S3, S6     |

Keep candidate mechanisms replaceable. Retain the capability, resource target, independent controls and attribution test when changing a mechanism.

## 10. Academic and Engineering References

1. J. E. Bresenham, _Algorithm for Computer Control of a Digital Plotter_, IBM Systems Journal, 4(1):25–30, 1965.
2. X. Mei, P. Decaudin, and B.-G. Hu, _Fast Hydraulic Erosion Simulation and Visualization on GPU_, Proc. 15th Pacific Conference on Computer Graphics and Applications (PG '07), pp. 47–56, 2007.
3. W. Palubicki, K. Horel, S. Longay, A. Runions, B. Lane, R. Měch, and P. Prusinkiewicz, _Self-Organizing Tree Models for Image Synthesis_, ACM Transactions on Graphics (SIGGRAPH), 28(3):58:1–58:10, 2009.
4. K. Shinozaki, K. Yoda, K. Hozumi, and T. Kira, _A Quantitative Analysis of Plant Form — The Pipe Model Theory_, Japanese Journal of Ecology, 14(3):97–105, 1964.
5. M. K. Benna and S. Fusi, _Computational Principles of Synaptic Memory Consolidation_, Nature Neuroscience, 19(12):1697–1706, 2016.
6. J. C. R. Whittington and R. Bogacz, _An Approximation of the Error Backpropagation Algorithm in a Predictive Coding Network with Local Hebbian Synaptic Plasticity_, Neural Computation, 29(5):1229–1262, 2017.
7. B. Millidge, A. Tschantz, and C. L. Buckley, _Predictive Coding Approximates Backprop Along Arbitrary Computation Graphs_, Neural Computation, 34(6):1329–1368, 2022 (and IJCAI 2022 survey).
8. G. Bellec, F. Scherr, A. Subramoney, E. Hajek, D. Salaj, R. Legenstein, and W. Maass, _A Solution to the Learning Dilemma for Recurrent Networks of Spiking Neurons_, Nature Communications, 11:3625, 2020.
9. A. S. Klyubin, D. Polani, and C. L. Nehaniv, _Empowerment: A Universal Agent-Centric Measure of Control_, Proc. IEEE Congress on Evolutionary Computation (CEC), pp. 128–135, 2005.
10. A. M. Turner, D. Hadfield-Menell, and P. Tadepalli, _Conservative Agency via Attainable Utility Preservation_, Proc. AAAI/ACM Conference on AI, Ethics, and Society (AIES), pp. 385–391, 2020.
11. E. Ostrom, _Governing the Commons: The Evolution of Institutions for Collective Action_, Cambridge University Press, 1990.
12. V. Sitzmann, S. Rezchikov, W. T. Freeman, J. B. Tenenbaum, and F. Durand, _Light Field Networks: Neural Scene Representations with Single-Evaluation Rendering_, NeurIPS 2021.
13. I. Oseledets and E. Tyrtyshnikov, _TT-Cross Approximation for Multidimensional Arrays_, Linear Algebra and Its Applications, 432(1):70–88, 2010 (and I. Oseledets, _Tensor-Train Decomposition_, SIAM J. Sci. Comput., 33(5):2295–2317, 2011).
14. E. Heitz, J. Dupuy, C. Crassin, and C. Dachsbacher, _The SGGX Microflake Distribution_, ACM Transactions on Graphics (SIGGRAPH), 34(4):48:1–48:11, 2015.
15. G. Vidal, _Entanglement Renormalization_, Physical Review Letters, 99:220405, 2007; and _Class of Quantum Many-Body States That Can Be Efficiently Simulated_, Physical Review Letters, 101:110501, 2008.
16. M. S. Viazovska, _The Sphere Packing Problem in Dimension 8_, Annals of Mathematics, 185(3):991–1015, 2017; and H. Cohn, A. Kumar, S. D. Miller, D. Radchenko, and M. S. Viazovska, _The Sphere Packing Problem in Dimension 24_, Annals of Mathematics, 185(3):1017–1033, 2017.
17. P. Kanerva, _Hyperdimensional Computing: An Introduction to Computing in Distributed Representation with High-Dimensional Random Vectors_, Cognitive Computation, 1(2):139–159, 2009.
18. J. Maynard Smith, _Evolution and the Theory of Games_, Cambridge University Press, 1982; and R. Axelrod, _The Evolution of Cooperation_, Basic Books, 1984.
19. R. Girard, _Violence and the Sacred_, Johns Hopkins University Press, 1977; and _The Scapegoat_, Johns Hopkins University Press, 1986.
20. V. E. Frankl, _Man's Search for Meaning_, Beacon Press, 1946/1959.
21. N. Halbwachs, P. Caspi, P. Raymond, and D. Pilaud, _The Synchronous Data Flow Programming Language LUSTRE_, Proc. IEEE, 79(9):1305–1320, 1991.
22. G. E. Blelloch, _Prefix Sums and Their Applications_, Technical Report CMU-CS-90-190, Carnegie Mellon University, 1990.
23. ASD-STE100, _Simplified Technical English_, Aerospace, Security and Defence Industries Association of Europe, Issue 8/9.
24. A. Gu and T. Dao, _Mamba: Linear-Time Sequence Modeling with Selective State Spaces_, arXiv:2312.00752, 2023.
25. J. T. H. Smith, A. Warrington, and S. W. Linderman, _Simplified State Space Layers for Sequence Modeling (S5)_, ICLR 2023.
26. Y. LeCun, _A Path Towards Autonomous Machine Intelligence_, OpenReview, 2022.
27. M. Assran, Q. Duval, I. Misra, P. Bojanowski, P. Vincent, M. Rabbat, Y. LeCun, and N. Ballas, _Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA)_, CVPR 2023.
28. A. Bardes, Q. Garrido, J. Ponce, X. Chen, M. Rabbat, Y. LeCun, M. Assran, and N. Ballas, _Revisiting Feature Prediction for Learning Visual Representations from Video (V-JEPA)_, arXiv:2404.08471, 2024 (and A. Bardes, J. Ponce, and Y. LeCun, _VICReg_, ICLR 2022).
29. J.-L. Lions, Y. Maday, and G. Turinici, _Résolution d'EDP par un schéma en temps « pararéel »_, Comptes Rendus de l'Académie des Sciences, Series I — Mathematics, 332(7):661–668, 2001.
30. K. M. Chandy and J. Misra, _Distributed Simulation: A Case Study in Design and Verification of Distributed Programs_, IEEE Transactions on Software Engineering, SE-5(5):440–452, 1979.
31. D. R. Jefferson, _Virtual Time_, ACM Transactions on Programming Languages and Systems (TOPLAS), 7(3):404–425, 1985.
32. A. F. Voter, _Parallel Replica Method for Dynamics of Infrequent Events: Deriving the Activation-Relaxation Technique_, Physical Review B, 57(22):R13985–R13988, 1998.
33. R. D. Falgout, S. Friedhoff, T. V. Kolev, S. P. MacLachlan, and J. B. Schroder, _Parallel Time Integration with Multigrid (MGRIT)_, SIAM Journal on Scientific Computing, 36(6):C635–C661, 2014.
34. R. W. Gosper, _Exploiting Regularities in Large Cellular Spaces (Hashlife)_, Physica D: Nonlinear Phenomena, 10(1–2):75–80, 1984.
35. D. H. Klatt, _Software for a Cascade/Parallel Formant Synthesizer_, Journal of the Acoustical Society of America, 67(3):971–995, 1980.
36. K. Ellis, C. Wong, M. Nye, M. Sablé-Meyer, L. Morales, L. Hewitt, L. Cary, A. Solar-Lezama, and J. B. Tenenbaum, _DreamCoder: Bootstrapping Inductive Program Synthesis with Wake-Sleep Library Learning_, Proc. PLDI 2021.
37. L. A. Levin, _Universal Sequential Search Problems_, Problems of Information Transmission, 9(3):265–266, 1973.
38. D. Ha, A. Dai, and Q. V. Le, _HyperNetworks_, ICLR 2017 (arXiv:1609.09106, 2016); and J. Schmidhuber, _Discovering Neural Nets with Low Kolmogorov Complexity and High Generalization Capability_, Neural Networks, 10(5):857–873, 1997.
