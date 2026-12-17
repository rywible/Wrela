# Scripted life-raise development fixture

`wrela life-raise` and its `wrela train` alias test the compiled update and
checkpoint transport. They construct dialogue/debate examples in the CLI and
read shelf bytes from disk rather than consuming checked sensory arrivals. A
successful command is not evidence of deployed sensory learning, physical
shelf access, or release acceptance.

**CLI compatibility change.** Both aliases refuse to run without the explicit
`--scripted-development` flag, before inspecting supplied files, starting a
backend, or creating an output directory. Update development-only scripts to
use `wrela life-raise --scripted-development --out-dir PATH` (or the `train`
alias with the same options). Help is still available without opt-in. The
switch acknowledges the use of fixtures; it cannot qualify the run as deployed
sensory learning.

- Pack only already-supplied next-byte pairs. Empty, or wholly shorter-than-two
  byte, journals fail before an update instead of training on a substitute.
- Development archives use `<stem>.scripted-development.wmind` and start with
  the eight bytes `WMDEVEL\0` before a byte-identical `WMIND04` payload. The live
  decoder rejects the intact archive even if renamed to a recognized resident
  filename. No live development decoder was added. A development test or
  offline tool can inspect the contained payload. The wrapper, filename, and
  JSON labels do not authenticate raw `WMIND04` bytes: they cannot identify
  existing raw artifacts or a payload intentionally removed from its wrapper.
  Legacy counters do not prove lived experience.
- Consumers should use the report's `evidenceScope` and `validation*` fields,
  rather than the former `heldOut*` keys. The report includes a
  `tierCSelectionDiagnostic` when the optional development selection runs.
  `--heldout-val` remains a compatibility flag for choosing a development
  validation passage. The shelf-page overlap filter is not a sealed or fully
  independent validation protocol. When `--tier-c-calibrate` is on, LR
  selection and the pre/mid/final/ablation values use the same bytes. The
  Oracle receives aggregate scores and sample count, not witnessed sensory
  or experimental provenance.

## Why the four-clock gate needs both a negative and a positive exposure

The old 64-position fixture demanded all fifteen storage groups change.
It failed on both deep projections after the clock correction. The first
deep event completes at the end of that window. Its earliest causal effect
on the fast readout is at zero-based row 84. Requiring a learning signal
before then would reward leakage. Decay alone can change storage.

- Retain the original 64 positions, two updates, reset locations and score
  comparison. Require the thirteen reachable groups to change. For **each**
  deep projection on each step require equality to the emitted optimizer
  with zero supplied cotangent and identical entering momentum, event count,
  rate and loss. Compare all checkpoint bytes, momentum and diff counts
  across the two backends, not just the byte-head momentum.
- Require the emitted hold chain to reach fast row 84 in both continuous
  112-position rows. In two more updates require all fifteen groups to
  change **and** both deepest projections to differ from their exact
  zero-cotangent rivals. These controls are mandatory in the same test.
- The paired CLI runs retain the original short fixture and add 112 positions
  on the same existing development shelf material. Both lengths must
  preserve exact backend bytes, validation improvement and matching diff
  receipts. The long arm requires all fifteen. E4 contamination rejection
  is tested independently after opt-in, before any backend is acquired.

A software adapter can verify shader arithmetic, not physical GPU speed.
Independent acceptance needs an actual committed import
from actor-bound, paid sensory receipts, matched causal controls, and a
separately enrolled validation route that cannot influence LR selection,
checkpoint selection, or the training stream. This command does not do that.
