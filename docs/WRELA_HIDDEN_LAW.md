# Discovering a hidden switch rule

From the repository root with the V2 CLI and oracle built, run `python3 -B scripts/v2_hidden_law.py`. This also runs in the quick and full V2 checks. It does not need the workload matrix.

## What the learner knows

The [Wrela cartridge](../cartridges/bench_v2/phase41_hidden_law.Wrela) gives five independent owners the same policy. Each sets eight switches. On the next tick, one byte of brightness arrives in lane 0 of the ordinary 48-byte packet. Lane 14 marks it valid. Every other lane is zero. The generator lives on the world side. The compiler checks private history, and the test deliberately substitutes a direct read of the lamp to require rejection.

The [learner](../cartridges/std/residual_law.Wrela) starts with no terms. It knows a family of programs and an intervention schedule. Each term specifies which switches must be on and a byte to XOR into the prediction. Eight terms fit in one private row. The learner probes small sets first so that the current forecast already includes every previously learned contribution from a proper subset. Whatever remains after XOR with the observation becomes a candidate term for precisely that set. A full row keeps its contents and records overflow.

## Where the evidence comes from

1. Fit on the empty set, eight single switches and 28 pairs.
2. Freeze the row and challenge it on all 56 triples. Panels 0, 2 and 4 produced identical histories during fitting. Only panel 2 contradicts that shared hypothesis on triples.
3. Revisit the triples. Only owners with counterexamples can extend their rows. On panel 2 the learner discovers that setting switches 0, 2 and 7 together adds an XOR of 77. This one correction applies to 32 inputs, including 31 combinations it has never seen.
4. Freeze again and audit all 256 settings. Report the 163 previously untouched settings separately. The [trace check](../scripts/v2_hidden_law.py) reads each forecast from the commit *before* its answer. It checks every packet, intervention, model update and error counter across 405 ticks against independent calculations.

| Panel | Triple errors before revision | Final errors on 163 fresh settings | Final errors on all 256 | Encoded fresh responses |
|---|---:|---:|---:|---:|
| Two-switch interactions | 0 | 0 | 0 | 14 bytes |
| Different wiring | 0 | 0 | 0 | 8 bytes |
| Hidden three-switch interaction | 1 | 0 | 0 | 16 bytes |
| Capacity exceeded | 53 | 162 | 240 | 164 bytes, raw |
| Hidden four-switch interaction | 0 | 16 | 16 | 46 bytes |

The test codec assumes a shared decoder and fixed input order. It charges one byte for the term count, two per term, one for the exception count and two per exception. Raw mode costs a one-byte tag plus 163 response bytes. The test decodes both forms and checks every byte. These are serialized response sizes. They exclude runtime memory, the shared decoder, the cost of the training observations and the work to discover a rule.

## What is proved

[Lean](../spec/WrelaHiddenLaw.lean) checks equivalence of three concrete recovered programs to independent mathematical panel definitions for every eight-bit input. It also checks counterexamples for the premature model and the two failed panels. The test matches the live rows and response tables to those witnesses and compares TypedDecl, ParIR and AuditWasm execution. The connection from trace to theorem is a test. There is no general theorem that this learner recovers arbitrary generators.

This development fixture uses synthetic switches and a restricted polynomial basis. It leaves the live Fold Valley and AgentMindV2 policies unchanged. The four-switch case is a guard against treating successful predictions as a proof. The capacity case shows that even a short deterministic generator can be expensive to express in the wrong language. The next [Phase 41 experiment](WRELA_FRONTIER_WORLD_IMPLEMENTATION_PLAN.md#hidden-generator-experiment) must test new compositions and transfer through the normal body interface.
