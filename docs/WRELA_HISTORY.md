# Causally sufficient histories

**A world has one authoritative history per lineage. Give each consumer the least information that is both permitted and sufficient for its job.** The [frontier contracts](WRELA_FRONTIER_SEMANTIC_CONTRACTS.md) set the obligations. The modules below are implementations of specific parts of S1, S3, S4, S6 and S9. They leave the five libraries and ParIR unchanged.

## Decide what can be forgotten

Fix the admissible histories, rule versions, observer, sampling instant, horizon and coupling of random inputs. For an actor-visible representation K, prove both implications.

```text
permitted(x) = permitted(y)  ⇒  K(x) = K(y)  ⇒  required(x) = required(y)
```

[History.Sufficient](../spec/WrelaVerify/History.lean) expresses one implication. Use `Sufficient.trans` for a chain, `map` for a deterministic consumer and `pair` when two results must survive. To disprove a design, produce two histories with equal permitted views but different required answers. The theorem `impossible` excludes every deterministic intermediate key respecting that view. For example, (4,0,0,0) and (0,4,0,0) have the same total. No function of that total can recover the first outlet. See `no_total_only_key`.

For a continuing computation, include the outgoing state needed by future requests. A view sufficient for one image can fail after a door opens. For an exact shortcut preserve the ordered effects, including failures, clock phase, transfers, draws, charges and monitor inputs relevant to its scope. A host-only key may use more information. Keep hit timing and the key itself outside the actor's experience.

Among proved alternatives choose by measured end-to-end cost including construction, validation, memory, replacement and misses. A short program plus residuals is a possible encoding. There is no general guarantee that a small exact encoding exists. A resident's hypothesis can be tested against held-out experience without ever gaining permission to replace physical dynamics. Human display approximations still need the separate final-channel error and isolation proofs in S5.

## Reuse the proofs

For a live counterexample and a minimum set of observations, see [discrimination checks](WRELA_DISCRIMINATION.md).

All names below live in `WrelaVerify.History`.

| Need | Reusable result | What a new caller supplies |
|---|---|---|
| Carry a relation through paired executions | [prefixes](../spec/WrelaVerify/History.lean) now underlies both [private_history](../spec/WrelaVerify/PrivateHistory.lean) and [Twin.history](../spec/WrelaVerify/TwinHistory.lean) | Initial relation, one-step preservation and matching inputs at the actual cut |
| Reuse an update | [Patch.exact](../spec/WrelaVerify/History.lean) proves equality with a fresh execution and preservation of a declared view | The dependency key, relative effect, proof of application to the current base and proof for the entire protected complement |
| Join or split an interval | [identity, single, compose, cut, unique](../spec/WrelaVerify/HistoryRun.lean) | One policy and transition, exact input slices and the same full cursor on both sides |
| Stop publication | [reject, trigger, sealed, no_earlier_stop](../spec/WrelaVerify/HistoryRun.lean) | A validator and a stateful detector with reasons in canonical order |
| Transfer to another representation | [project_trace, serial, ordered](../spec/WrelaVerify/HistoryArtifact.lean) | A trace refinement and a policy whose reads factor through the supplied view |
| Protect one owner on changing tapes | [policy, lookup_exact](../spec/WrelaVerify/HistoryPrivate.lean) and [private_commits](../spec/WrelaVerify/HistoryCommit.lean) | Checked private kernel, state-only owned spans, equal initial private bytes, frame lengths, segment dimensions and deliveries at policy entry |
| Sample laws | [law_sufficient, cached_samples](../spec/WrelaVerify/HistoryLaw.lean) | Actual entering clock mask and endpoint answers at the successor, preserving declaration order |
| Compose a physical ledger | [inventory, adjacent, cached_history](../spec/WrelaVerify/HistoryExchange.lean) | For one lane, valid initial capacity. For two reaction histories, valid S3 sequences with opposite internal energy terms |

### What the checker accepts

`Request` fixes the policy, deterministic transition, initial cursor, actual tape and claimed finish. The goal is `Segment`. A unit certificate selects the exact replay checker through `WrelaCore.applyCertified`. A successful check compares all fields and proves the number of published states equals the requested length. A detector stop at the final tick is allowed. A longer request must be cut there. A failed invariant keeps the previous state, records the failed attempt for audit and seals the cursor. A caller can certify the shorter good prefix separately. A sealed cursor permits the empty identity only. Resume authorization is external.

The caller must bind the configuration, valid initial state, authorized inputs and control state. Checking a request against a caller-supplied tape does not authenticate that tape. A checkpoint must itself be checked against its predecessor. A changed checkpoint cannot be trusted simply because its suffix can execute. `seenRev` is the auditor's attempted sequence. `committedRev` is the accepted sequence in reverse order. Both contain privileged state. Expose only authorized projections. This small reference checker retains linear history and replays the interval. It is a specification for comparing faster witnesses.

For a full-memory transition, include ordered events in the state if they cannot be reconstructed from the before and after values. In the typed examples, `load` replaces the entire input segment each tick. The host must supply unread queue bytes in that replacement. The Seam test constructs the next frame from the actual prior queue. For input-dependent clock guards use the loaded entering memory. The [worker](../spec/WrelaSpec/OracleWorker.lean) and the test use the same `sampleLaw` function. The worker still reports diagnostic failures across the whole interval. The reference publication rule stops at the first one.

### What the adapters prove

* `ordered` connects a successful TimeBridge replay, any split of its memory trace, an accepted orderedColumns plan, valid sizes and dispatch orders, decoded Wasm and decoded WGSL. A monitor reading only state words gets the same result, including the accepted prefix. Wasm supplies full memory. The WGSL conclusion is projected. The theorem concerns decoded Lean semantics. Physical device parity and the Rust publication path require separate checks.
* `private_commits` applies to the same checked program on two admitted segments. The packet producer still owes a proof that only permitted causes reach its output. `remember` and `lookup` implement a read-only owner query. The entry binds program, layout and owner by type. A changed private byte or packet forces a miss. Never use the answer to overwrite a world or expose the host hit bit to the policy.
* `ReductionRows.endpoint_exact` and `readouts_exact` identify cached law and probe lists with the source evaluators. Reuse is per declaration in source order and requires a successful proof-backed byte comparison for the actual pair of memories. Pool, unsupported or effectful reads take the full evaluation path. The interval monitor continues to sample on the entering clock. The mixed-column smoke trial flips just one law and probe, then restores the original input.
* `delivery` caches the comparison of key and deadline for a fixed arrival. It uses the current amount on a hit. `cached_history` lifts equality to all prefixes and detectors. `inventory` counts free, in-flight and received quantities. The mathematical lane model and the Wrela subface cartridge are exercised separately. Refinement of the cartridge to the lane model, global ownership and the full watershed ledger remain open.

## Reproduce the boundary cases

From the repository root with the pinned toolchain, run

```sh
(cd spec && lake build && lake env lean --run WrelaHistorySmoke.lean quick && ./check-axioms.sh)
(cd spec && lake env lean --run WrelaHistorySmoke.lean all)
python3 -B scripts/v2_seam.py
python3 -B scripts/v2_seam_faults.py
```

The Python checks need the built CLI and oracle and a WebGPU adapter. The [Lean smoke test](../spec/WrelaHistorySmoke.lean) uses a single quintet and two tail slots in quick mode. Full mode keeps all 517 slots, including the face crossing the workgroup boundary.

* A mutation gives traces [6,5] and [1,5] across a pause. All six final source memory segments agree. Only the first history stops on 6. Both decoded routes must agree with their corresponding source.
* [Seam](../cartridges/examples/Seam.Wrela) passes three laws under both snapshot choices. Its authored post-exchange ranges are [76,64] with intents [12,13]. A test-only substitution of entering inventory gives [68,72] with intents [13,12]. This isolates one timing choice. The cartridge retains its authored order. An S1 transition that promises common pre-update sensing must stage the full physical snapshot explicitly.
* Changing the displacement replaces one owner's packet while the shielded owner's view stays equal. The cache misses and hits respectively. A private-byte edit must miss for either owner. The interval checks reject a changed queue, reset detector, reordered tape, attempted overrun and a transient invariant failure.
* The subface test checks [2,0,7,1] in flight at the cut and settled after six ticks. A separate lane test exercises a changed current amount, capacity, a stale key and duplicate delivery.

This evidence leaves general wordRegions execution, the full physical packet producer, authenticated lineage and the remaining [frontier gates](WRELA_FRONTIER_VERIFICATION_BACKLOG.md) open.
