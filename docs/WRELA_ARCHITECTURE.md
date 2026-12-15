# Architecture and evidence for Frontier changes

The [engineering directive](WRELA_FRONTIER_ENGINEERING_DIRECTIVE.md) describes how to choose a useful experiment. These checks support the existing build and review process. They confer no merger or acceptance authority.

## Experiment

Run from the repository root with the pinned Lean toolchain, cached Cargo dependencies and the normal development build. The first two commands need a previously built checkout. Use the reviewer’s snapshot for the optional impact lookup.

```sh
python3 -B scripts/v2_discriminate.py --case witness --challenge
python3 -B scripts/v2_discriminate.py --changed cartridges/std/body_21.Wrela
python3 -B scripts/v2_architecture.py --impact "$BASE" --changed cartridges/std/botany.Wrela
python3 -B scripts/v2_architecture.py
scripts/check-v2.sh quick
```

The first command checks five histories and challenges the observer. Removing soil with `--case witness --without soil` must produce a collision between rain and the sealed vent. The second command selects affected live families from the registered inputs. Shared or unknown inputs widen the trial selection. The third command estimates consumers in a saved graph without compiling. It cannot see new edges. The fourth rebuilds the audit and extracts current dependencies. The quick suite includes the axiom audit, structural gate, unit controls and all eight exploration families. It allows reference execution for exploration.

## What the proof establishes

[Architecture.lean](../spec/WrelaVerify/Architecture.lean) defines an edge from a consumer to its dependency. Every edge must stay at or below the consumer’s layer and descend strictly in topological order. The kernel checks the extracted list, including the presence of crossings at each adjacent Lean layer. The path theorems exclude cycles and upward reachability. An empty graph alone would satisfy the ordering property.

| Boundary | Extraction and policy | Limit |
|---|---|---|
| Lean | Parse module headers from Core, Lang, IR, Backends and Verify in ascending order. Exclude Init and Std. | Tooling, smoke executables and the outer audit are outside these libraries. |
| Rust | Inspect locked workspace metadata including optional, dev, build and target dependencies. Check package identity, canonical path and allowed direct targets. | This describes declared workspace crate dependencies. File inclusion, FFI and runtime effects need separate checks. |
| Wrela | Parse cartridge units and resolve imports. Standard modules cannot depend on applications. Reject cycles, ambiguous targets and unknown endpoints. | Unparseable legacy bench units and three named legacy standard files are allowed only as import-free leaves. |
| Execution | Match reported region addresses to ABI columns. Check scheduled route shape, policy access against isolation metadata and the live rain pass interfaces. | These checks cover the exercised reports and traces. They rely on accurate compiler and runtime reporting. |

[WrelaArchitecture.lean](../spec/WrelaArchitecture.lean) is run fresh as a standalone probe. Parsing, filesystem discovery, Cargo metadata, rank assignment and correspondence to the shipped program remain trusted inputs. The source and theorem inventories are separate checks. Run `python3 -B scripts/v2_architecture_live_test.py` to exercise upward Lean and cartridge imports, an unknown dependency and a same-layer cycle against temporary sources. The all suite includes these controls.

The locality theorem requires each observable port to depend only on the module’s own inputs and declared upstream ports. This includes time, failure, recovery and any ambient inputs relevant to the claim. A counterexample shows how an undeclared Boolean defeats reuse. An impact set closed under reverse edges supports reuse under the stated locality and stability premises. The change script computes consumers in the union of both graphs, including removed dependencies. Unknown file ownership widens to all nodes. The report includes affected statement owners and direct references, as well as changes in alternate import paths. These are review aids. No proof, execution or acceptance result is reused on that basis.

[Obligation.lean](../spec/WrelaVerify/Obligation.lean) proves that a replacement accepting the old domain and implying the old guarantees retains the earlier contract. Its combined theorem assumes nonempty retained contracts, inhabited domains, correctness, a discriminating observation and a claim determined by the integrated result. It produces two admissible inputs differing in observation, result and claim. An explicit example rejects restriction to inputs below eight. Applying the theorem to a new mechanism requires establishing its premises for that mechanism.

## Keep obligations stable

The inventory in [obligations.tsv](../spec/obligations.tsv) binds resolved theorem names, binder counts and SHA-256 digests of elaborated statements. It removes bound names and expression metadata. Entries beginning with `@` cover reachable project definitions returning Prop and the constructor types of logical inductives, followed through those predicates. Proof bodies can change. General computational definitions, data representations and environmental assumptions can change meaning without changing these signatures. Review those changes against real consumers. Syntactic changes can also preserve meaning and still trigger review.

Keep old results as corollaries. Add new results to the audit and its required set and update its exact count. Run `python3 -B scripts/v2_architecture.py --propose "$NEW_TSV"` with a fresh external path. This refuses changes or deletions to existing obligations. Diff against the inventory. Submit additions for separate review with their proofs. A contract migration requires an explicit decision about compatibility, including old callers and lost inputs. Never clear a failing baseline to get a pass.

## A concrete closed loop

[WitnessWorld](../cartridges/witness/WitnessWorld.Wrela) connects a finite rain pulse to soil, imported plant growth, a 24-lane packet, private memory, a paid turn and a delayed vent returning water to the cloud. Two owners differ in visibility. With rain, the first owner receives a packet on tick one, turns on tick two and first changes the soil through the vent on tick three. Dry weather, swapped eyes, amnesia and a sealed vent break different links. The sealed vent preserves the packet and turn while soil diverges. The checks read both owners across initialization and all four commits, including energy, water, resources, charge and heat. Hardware qualification also archives after the first packet and checks that a cold continuation joins byte for byte to the uninterrupted trace.

This finite witness tests an integrated path. It supplies no planetary-scale, rendering, intelligence or performance guarantee. Use [discrimination](WRELA_DISCRIMINATION.md) for the other families, scope and failure cases. Add a fresh intervention when the default faults cannot distinguish the claimed advance.

## Reproduce a change independently

A reviewer starts from a known clean, approved checkout and keeps the snapshot, reviewer script and digest outside candidate control. Use a fresh external directory. Communicate the digest through a trusted channel independently of the candidate.

```sh
TRUST=$(mktemp -d)
BASE="$TRUST/base.json"
python3 -B scripts/v2_architecture.py --snapshot "$BASE"
cp scripts/review_change.py "$TRUST/review_change.py"
PIN=$(shasum -a 256 "$BASE" | awk '{print $1}')
```

The contributor uses that baseline and pin in a stable candidate checkout. Set INTENT to the observable consequence and its falsifier. A new external output directory is created. Omit `--hardware` during iteration for targeted provisional evidence.

```sh
OUT="$(mktemp -d)/bundle"
python3 -B scripts/v2_architecture.py --base "$BASE" --pin "$PIN" \
  --intent "$INTENT" --hardware --out "$OUT"
```

The bundle binds intent, source delta, graph, statement inventory and fresh experiments. The manifest covers Cargo.toml, Cargo.lock, README, .gitignore and files under spec, crates, cartridges, scripts, docs and .cargo, excluding build products and caches. Other files and repository metadata need separate review. A source change detected during a phase invalidates the run. The experiment report records local tool identities and host information.

Review the entire diff first. Run the separately held script on a clean, disposable reviewer installation with trusted tools and dependencies, no candidate build caches and no access to private data or acceptance authority. It executes candidate code and provides no sandbox. Use the absolute path to the candidate checkout.

```sh
python3 -I -B "$TRUST/review_change.py" --base "$BASE" --pin "$PIN" \
  --checkout "$CANDIDATE" --bundle "$OUT"
```

The reviewer checks its own pin, the protected files and the change bundle, reruns the unfiltered hardware comparison, and compares the fresh delta, source identities, trials, artifacts, adapter, histories and challenges. Host and local binary identities may differ between installations. Compare those separately when environment equivalence matters. Hardware or adapter incompatibility leaves reproduction open. The report format changes to discrimination version 3 with this gate.

Changes to controls, including scripts, proof gates, documentation, test directories, toolchain manifests and the reference world, need separate review. Split the control proposal where feasible. Only the independent reviewer may establish a new approved baseline. A successful reproduction still needs an independent decision on relevance, newly chosen counterexamples, untouched obligations and the original Frontier criteria. Files in a writable checkout alone cannot enforce that separation.
