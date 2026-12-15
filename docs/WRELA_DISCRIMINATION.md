# Can this observation catch the wrong result?

Transfer can conserve heat and dye while moving heat in the wrong direction. It can also wait one tick and catch up on the second. The first fault passes a variation check. The second passes an exact endpoint check. All four versions of Transfer prove both modular laws.

[History](WRELA_HISTORY.md) asks whether a view determines a required effect. For a finite experiment, give each case a label specifying which differences the consumer needs. Assign the same label to cases that must look identical. Require two different labels and check every pair.

```text
selected observations(a) = selected observations(b)  ↔  claim(a) = claim(b)
```

The forward implication catches blindness. The reverse catches forbidden distinctions, such as using a hidden input to distinguish shielded observations. A claim that merely needs sufficiency can use `Adequate` directly. Exact agreement is the stronger contract used by this gate.

## Edit loop

Build the tools once from the checkout under test. Rebuild after compiler or checker changes. The standalone runner uses the existing binaries.

```sh
(cd spec && lake build wrela-oracle wrela-discriminate)
cargo build --offline --locked -p wrela-cli -p wrela-exec
python3 -B scripts/v2_discriminate.py --case transfer
python3 -B scripts/v2_discriminate.py --changed cartridges/std/body_21.Wrela
python3 -B scripts/v2_discriminate.py --case transfer --without moment
```

The last command should exit 1. Forward and backward have identical totals [100, 100] and variations [2002, 2008]. Their moments are [204, 208] and [196, 192]. The late case gives [200, 208]. Thus both ticks matter. The moment here is the sum of each cell index times its quantity, computed from the trace.

The selector uses the registered entry files and imported modules. A shared body edit runs WitnessWorld, Seam, private observation, the sensor intervention and the learner test. An unknown path, including a compiler edit, selects all families. No results are reused. Exploration allows reference evaluation and prints how many runs used it. It gives no independent backend credit.

## What is checked

| Family | Live contrast | Minimum for this catalogue | First decisive tick |
|---|---|---|---|
| [witness](WRELA_ARCHITECTURE.md) | Rain, dry, swapped visibility, forgotten first packet, sealed vent | Soil, packet and action | 3 |
| transfer | Forward, idle, backward, late | Heat moment | 2 |
| seam | After exchange, entering snapshot, disconnected marker | Owner 0 intent | 2 |
| private | Two displacement tapes under each assignment of the exposed eye, both owners sampled | Per-owner intent | 1 |
| watershed | One face, stationary, skipped face, lost fractional carry | Vapour moment | 2 |
| influence | Displacement, clamped low or high sensor lane, shielded owner | Paid action | 1 |
| learner | EmbodiedWorld with and without the private filter update | Physical pitch | 3 |
| parir | Matrix Boundary4097, dropped first or last lane, wrong clock | Both endpoint lanes | 2 |

The [runner](../scripts/v2_discriminate.py) makes temporary sources from the checkout. It requires all 32 named runs, exact law names and sample counts, complete traces and independently specified outcomes. It checks concrete activation, including stock crossing, a changed visible packet and a carried half-unit. The private comparison requires identical shielded sensor packets and owned outputs across the tape change and a difference for the exposed owner. The observer reads only the two declared private outputs. Trusted fixture checks can inspect more state.

Watershed uses the chart's drift and circulation statements and real world_regions module on an 8×8 corner pulse at rate one. This isolates transport from weather. ParIR injects source variations into a matrix fixture and checks all 4,097 lanes. Neither experiment exhausts its parent workload.

## How to use the harness

Use the smallest case that exercises the proposed change. Run the full catalogue when shared behavior changes. The default edit loop starts no build. Add `--challenge` to test the verifier itself.

```sh
python3 -B scripts/v2_discriminate.py --case influence --challenge
python3 -B scripts/v2_discriminate.py --case learner --without pitch
python3 -B scripts/v2_discriminate.py --changed cartridges/showcase/AgentMindV2.Wrela
```

The middle command should exit 1. The two bodies have the same heat history, even though their pitch histories differ. For an unfamiliar feature, first identify an observation that should change and another that must stay fixed. Check that the relevant cause actually occurs. Preserve the first observed failure. Add a family only when its claim and expected outcomes can be specified independently of the implementation being tested.

### Controlled interventions

[Evidence.lean](../spec/WrelaVerify/Evidence.lean) supplies a reusable single-step experiment with two physical inputs and three settings. The natural setting executes the original transition. The other two hold one mediator at either natural value while both physical inputs still vary. All six arms share initialization and admission. Each must fire, commit, preserve the upstream measurement for its input and preserve the shielded view. The natural mediator and outcome must both change. Clamping must remove the input effect and reproduce the corresponding natural outcome.

* `Evidence.sound` validates the whole design through the standard certificate interface. `reachable` gives an admitted one-tick History segment for every arm. `intervention` proves that clamping reverses the opposite input's result. `depends` proves that the mediator determines the response on the six arms.
* `private_effect` instantiates `History.policy` for a valid owner on initialized, distinct, nonempty tapes with equal permitted views. The smoke test requires a successful shielded witness. It also requires rejection for the exposed owner, a repeated tape and an empty tape.
* Seam changes just the displacement from −4 to +4. Depth moves from 68 to 76. Fixing delivered lane 8 to either value forces action 13 or 12 respectively with the camera still observing both depths. The second owner stays shielded. The Lean and compiled checks exercise the same three source variants. The experiment author must establish that the chosen intervention really changes only the designated mechanism.
* EmbodiedWorld freezes the learning update on a temporary copy. Initial memory matches. Each owner receives the same packets across both variants through tick three. Both owners' prediction losses first diverge at tick two, with all six intent fields still equal. The next commands change physical pitch to +32 versus −32. This establishes influence on the specified trajectory. It does not establish that learning improves performance. Keep the wider private prediction tests in the full gate.

### Challenge the checker

For each live family, [the verifier tests](../scripts/v2_evidence.py) substitute a different real outcome, delete and duplicate a row, shorten a history, collapse the labels, and introduce an internally consistent observation collision. They remove each probe from the selected minimum in turn. The native checker must reject each fault for the expected reason and then accept the unmodified trial again. A crash, malformed response or blanket rejection is a failure. These 59 checks cover the registered fault model. The [test suite](../scripts/v2_discriminate_test.py) also exercises a verifier that accepts everything, one that gives the wrong diagnostic and one that cannot recover.

## Qualification

```sh
python3 -B scripts/v2_discriminate_test.py
python3 -B scripts/v2_discriminate.py --hardware --report qualification.json
(cd spec && lake build && lake env lean --run WrelaHistorySmoke.lean quick && ./check-axioms.sh)
```

Use a fresh report path. The hardware gate requires the scheduled path on each tick, zero reference kernels, independent executable fingerprints, and agreement through TypedDecl, ParIR, AuditWasm, Wasmtime and Metal. A report records the input and tool digests, per-run source, tape and trace digests, routes, monitors and every finite trial. A trial can be rechecked by piping its single-line JSON to `spec/.lake/build/bin/wrela-discriminate`. Rerun the experiment to establish origin and freshness. A JSON record alone cannot establish execution.

`scripts/check-v2.sh quick` runs the checker regressions, Lean replay and all eight exploration suites and the verifier challenges. The all and matrix modes require the hardware runs. Ordinary compilation, proof search and watch mode remain unchanged.

### Evidence lifetime

```sh
python3 -B scripts/v2_discriminate.py --status qualification.json
python3 -B scripts/v2_discriminate.py --hardware --replay qualification.json
```

Record and replay invoke the local Lake and offline Cargo builds. They run the selected Lean Transfer and Seam intervention witnesses when their families are included. They compare inputs across execution and refuse to overwrite an existing report. Use the default checkout binaries and a new path outside the source inputs. Hardware and report runs always challenge the checker.

The version 2 record binds the selected families to their registered cartridge dependencies. The shared set conservatively includes Lean and crate sources, Cargo dependency files' referenced assets, manifests, tool binaries, host metadata and the runner. A change to AgentMindV2 affects the learner family. A change to a shared compiler input affects every family. Maintain the explicit import lists when adding cases. Temporary runs copy only the registered imports. A missing dependency or unknown schema fails closed. Regenerate earlier reports.

`--status` checks the local checksum and lists dependency drift per family. It performs no execution. `--replay` reruns every recorded case, checks all faults and compares the fresh runs, trials and witness results. It cannot upgrade an exploratory result to hardware. A scoped replay covers only its recorded families. For a full gate run the unfiltered command from a clean build under independent custody. The checksum detects damage. Anyone able to edit the runner and its records can change both. Preserve independent review, separate held-out tests and the original acceptance criteria.

## Proof boundary

[Discrimination.lean](../spec/WrelaVerify/Discrimination.lean) defines the trusted predicates and [WrelaDiscriminate.lean](../spec/WrelaDiscriminate.lean) searches for a key. Each probe supplies one integer per tick. The solver considers all subsets of up to twelve permitted probes. It minimizes probe count. The first decisive tick is a separate diagnostic for that chosen key. Full validation still reads all registered measurements and all ticks.

* `sound` checks the ordered readings against the fixed contract, requires a live distinction, and proves exact agreement and minimum cardinality among allowed subsets. `complete` covers every sublist of the ordered catalogue. `blind` rules out deterministic repair of a collision using the same observations.
* `replay_sound` derives readings from one shared function over newly committed states. It requires checked History segments of the specified length and a firing witness in each new suffix. `past` proves that dropping the suffix restores the earlier committed history. The [Lean smoke test](../spec/WrelaHistorySmoke.lean) constructs four initialized Transfer replays and rejects dead, missing, out-of-range, blind and redundant evidence. It also tests stale activation across a Seam checkpoint.
* `transfer_blind` and `transfer_minimum` are closed results about the reference profiles. `wider_limit` supplies distinct profiles with equal total, variation and moment. To lift a finite result, `extend` requires coverage of observations and effects plus realization of the claim labels.

Source selection, the adequacy of the fault model, initialization, permitted views, the meaning of activation, trace extraction and hardware execution remain explicit obligations. A finite certificate cannot show that arbitrary future programs or theorem premises are meaningful. Add a family by fixing the required run names and dependencies, independently deriving expected outcomes, generating the controls, checking activation and demonstrating a collision when a necessary probe is removed. Keep broader claims open until their coverage and refinement obligations are discharged.
