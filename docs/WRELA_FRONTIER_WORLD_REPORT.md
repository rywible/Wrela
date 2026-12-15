# Frontier World execution record

[Implementation plan](WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md) · [Foundation criteria](WRELA_DEEP_ARCHITECTURE_PLAN.md#574-phase-39-exit-gate)

## Current decision

**Start Frontier at [Phase 39](WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md#12-phase-39-build-and-verify-the-foundation).** The foundation is open for implementation. Start the experiment below now. Read [the compiler report](V2_VERIFICATION.md) and inspect the working tree, including untracked inputs. If another worker is still editing the compiler, use a separate test and fixture, leave its files intact and isolate build outputs. Take over remaining failures when that work lands. No separate start approval is required.

**After each result**, record the exact source, command, observation and next failing case here. Carry successes forward only after checking their dependencies. Work through the [foundation obligations](#foundation-obligations), repair the implementation and repeat the [audit](#foundation-audit). On independent acceptance, continue to §2.1 without a new planning pass.

**Throughout every phase**, improve Wrela and its tools where a real feature exposes friction. Record the [C6 change exercise](WRELA_FRONTIER_COMPILER_READINESS.md#c6-language-tooling-and-code-quality) with the phase review. For the visibility experiment, check whether a developer can locate a swapped ray from the failing test alone.

## First experiment

**Can two agents in one world see different things for the right reason?** Add a regression in `crates/wrela-cli/tests/frontier_visibility.rs` using [EmbodiedWorld](../cartridges/showcase/EmbodiedWorld.Wrela) and its real sensing and policy steps. Use the existing contact test in [phase38_e2e.rs](../crates/wrela-cli/tests/phase38_e2e.rs) as a control. If the regression already exists, rerun it and take the first uncovered case. Begin with expected values derived from geometry on paper.

1. Align two forward rays with a flat target, using raw coordinates from the cartridge. Vary its front face from depth 32 to 64. Cover only the second ray with a fixed opaque wall at depth 16. On the first tick expect depths `(32,16)` then `(64,16)` in two fresh runs. With contact defined by `0 ≤ depth < 64`, expect increments `(1,1)` then `(0,1)`. Remove the wall and require the second ray to see the change. Remove both objects and require two misses at −1 with zero contact.
2. Hold initial private state, draws, lighting and all other accessible inputs fixed. Compare each agent's packet and subsequent private state separately. The hidden target change must leave the occluded agent unchanged through the first decision. Swap agents and repeat. An equal aggregate or two identical observers cannot establish this result. Deliberately feed the second agent the first ray in a faulty test variant and require detection at the first sensor sample.
3. Run `cargo test --offline --locked -p wrela-cli --test frontier_visibility -- --nocapture` after creating the test. Require named cases to execute. Grow the cheapest failing case into consecutive ticks with motion, all six paths, real WHT and frame readbacks, hidden referents, range controls and the Phase 39 blind proofs. This first depth check alone earns no full observation or cognition claim.

## Overall acceptance

[AC1–AC10](WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md#0-what-counts-as-pulling-it-off) are jointly required. Split each row into its required subclaims as the phase opens. Record the candidate source, sealed comparison, enrollment, independent reviewer, adverse evidence and reproduction command. A parent passes only when every required child passes on compatible evidence.

| Gate | Status | What still needs independent acceptance |
|---|---|---|
| AC1 | open | A trustworthy foundation |
| AC2 | blocked | General intelligence in one body |
| AC3 | blocked | A planet that feels real |
| AC4 | blocked | Peers worth knowing |
| AC5 | blocked | A discovery new to humanity |
| AC6 | blocked | A civilization that advances |
| AC7 | blocked | A new operating system |
| AC8 | blocked | A century in a minute |
| AC9 | blocked | One connected experience |
| AC10 | blocked | Independent validation |

## Foundation audit

Use [the compiler exit tests](WRELA_DEEP_ARCHITECTURE_PLAN.md#574-phase-39-exit-gate), [Frontier Phase 39](WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md#12-phase-39-build-and-verify-the-foundation) and [C1–C3.4](WRELA_FRONTIER_COMPILER_READINESS.md) together. Treat the compiler author's report as a set of claims to reproduce.

1. Reconcile the plan, tools and tests against the exact source tree. Check the handoff with `shasum -a 256 -c docs/evidence/v2-sources.sha256` from the repository root. Check for additional files outside the manifest. Include new files, local modules, pinned dependencies, toolchain, asset versions and actual adapter. Use a clean isolated rebuild. Retain a path and digest for the evidence. Compare the checkout again after testing. Recheck changes before carrying results forward.
2. Start with `scripts/check-v2.sh`, expand through `scripts/check-v2.sh all` and `scripts/check-v2.sh matrix`. Inspect the scripts on this revision first. Verify the invoked suites actually ran. Run each omitted check separately even when an earlier command stops. Include Lean audit, all offline tests, real hardware, both showcases, five benchmarks, random worlds, browser execution, M4 latency and legacy removal. Require all twelve matrix rows with six actual executions each. Count the 64³ timeout as a failure even if an untimed diagnostic passes.
3. Inspect how a success is computed. Trace one changed input to observed output through the actual binaries. Reject an empty artifact, skipped adapter, route alias, shared reference masquerading as an independent check, changed denominator, relaxed threshold or no-op update. Count timeouts. Prove the checker catches a forged result. Read representative theorem statements, premises and nontrivial witnesses. Require separate support for shader refinement, execution parity, law proofs and observed timing.
4. Have an independent reviewer try to overturn the decision on the same source identity. Log each open requirement, exact failure and owner. Repair failures in Phase 39 or coordinate with the active owner, then independently recheck the affected chain. Require acceptance before promotion to Phase 39.5.

## Foundation obligations

| Requirement | Status | Evidence to collect |
|---|---|---|
| Clean build and proof hygiene | open | Pinned tree, commands, build logs, forbidden token scan, actual theorem names and axioms. |
| Exact scanout and execution | open | C1, camera and hidden-surface controls, changing inputs, exact readbacks and rejection tests. |
| Direct compilation and parity | open | C2 and C3.1–4, all named workloads, random worlds, execution routes and mutation failures. |
| Formal coverage | open | Reachable laws, executed optimized program, emitted shader refinement and all five §1.2 foundations. |
| Physical and cognitive showcases | open | Phase 39 bodies, 21 effects, real sensors, changing observations, blindness pairs, ledger, AD and replay. |
| M4 development and performance | open | C5, incremental and cold build, p95 actual feedback, isolated device benchmarks, memory and failures. |
| Engineering quality | open | C6 follow-up change and fault diagnosis, affected proofs, clean rejection of stale artifacts and a working example. |
| Workspace and browser | open | Complete offline test counts, loader on real browser, artifact rejection and committed observation parity. |
| Legacy removal | open | Dead math scan, default build dependencies, replacement parity and preservation of proof coverage. |
| Independent decision | blocked | All requirements, source identity, adverse evidence and reviewer disposition. |

## Evidence history

**2026-12-14 · Working tree based on `d5b338d` · Interim observations.** The compiler owner's run built 12/12 sources and passed 11/12 strict comparisons. The 64³ stencil exceeded 120 seconds in hardware verification. A workspace run also measured 658 µs against the Phase 28 limit of 500 µs per block. The subsequent Phase 28 rerun passed the original threshold. Recheck both against the latest handoff. Independently, a wall behind both agents gave two misses but two contacts on five agreeing paths. The owner subsequently reported a passing six-path contact regression. Reproduce it before accepting the fix. These observations predate a frozen candidate. All final audit claims remain open.

**2026-12-14 · Source check.** All 287 entries in the compiler [source manifest](evidence/v2-sources.sha256) matched the local checkout at inspection. Manifest SHA-256 was `ee95f86c92a43fc41be56e56148c76b68c1c53f093f4d5893b64b07bcf870350`. This identifies the files checked at that point. It does not establish that a particular binary or test run used them.

**2026-12-14 · Compiler handoff in progress.** The owner reports that the independent cell-by-cell 64³ hardware test passed. The timed six-way comparison remains a separate obligation. Strict law checks reported zero of two full proofs for SimWorld and zero of four for EmbodiedWorld. Reproduce each with `target/debug/wrela prove cartridges/showcase/SimWorld.Wrela --v2 --require-all` and the corresponding `EmbodiedWorld.Wrela` invocation. Trace the first missing proof from the declared predicate to the scheduled updates. Keep the laws and strict mode intact.

Append dated outcomes here. Keep the top decision short and replace it when the next action changes. Preserve unsuccessful attempts below. Store large local logs and replay data by digest outside the source tree. Link a reproducible command and a durable, nonprivate summary. A deleted temporary file cannot be the only record of a pass.

For each entry record the requirement, owner module, revision and dirty-source identity, hypothesis, comparator, input, seed, command, expected outcome, actual result, first divergence, scope, costs, artifact identity, independent review and decision. Use `open`, `passed`, `failed` or `blocked` for each claim. Report an unavailable fact as unknown. Include pending jobs, the next command and the observation that would change the decision.
