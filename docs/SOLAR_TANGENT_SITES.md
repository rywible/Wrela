# One watershed source, two solar sites

[The optional study](../cartridges/bench_v2/phase40_solar_tangent_sites.Wrela)
runs the **same** checked 64×64 catchment twice. Both instances have the
same material stocks, conservation laws and 64-tick schedule. Each uses
its own face normal against a common equinox beam for atmospheric demand
and plant light. Each fast observer reads the last committed deep epoch
through a typed hold. The first packet has no observation. At an exact
pole the radial exposure is valid but no azimuth is invented.

The ordinary [watershed](../cartridges/bench_v2/phase40_watershed.Wrela)
retains its local sun. Its default executable, shader, ABI and initial
bytes must not drift. A direct unsupported tuple cannot qualify a
geographic sample: it returns the unlicensed packet and falls back to
local forcing, not permanent darkness. **Only the study entry and all of
its laws qualify the site.**

In that study only, the existing unsigned deep epoch counts committed
64-tick activations. The two physical consumers and the held observer
derive the interval from the same epoch; the observer projects the
preceding activation. The low 30 bits still drive the original material
age, so the geology/first-age reset at that wrap remains real. This is
astronomical phase continuity, not continuous material aging.

The licensed completed range is `1..4294967294`. All ones saturates
instead of wrapping to zero and revokes both receipts. A disagreement
between ages or unsigned regression also invalidates a receipt and is
recorded persistently. If advanced despite the failed qualification law,
terminal material runs retain local forcing and publish no licensed
solar observations. None of this adds a second advancing clock, changes
the calibrated default ABI, or establishes an absolute long-lived clock.
The source scale is about 436 model years at 20 ticks/sec; this is an
arithmetic bound, not a simulated trajectory of that length.

These are independent catchments with a common time reference, not a
conservative seam transfer, a two-way atmosphere, a live camera, orbital
mechanics or evidence of a continuous planet. Equal initial or executable
bytes are not permission to resume a differently sourced archive.

## CPU check

Build the current CLI and oracle. To compare against stock, use the same
current toolchain and a clean copy of the last local-only source:

```sh
set -eu
(cd spec && lake build)
cargo build --locked -p wrela-cli
export WRELA_ORACLE="$PWD/spec/.lake/build/bin/wrela-oracle"
stock=$(mktemp -d)
git archive 665018798f4c8f0ef42419a8053786f830280e7b -- cartridges | tar -x -C "$stock"
target/debug/wrela build "$stock/cartridges/bench_v2/phase40_watershed.Wrela" \
  --target v2 --out "$stock/stock.wasm"
node scripts/v2_solar_sites.mjs "$stock/stock"
```

Use Node 24 or later. The script uses the real module linker and native
law checker, then instantiates emitted Wasm with the normal web worker.
It checks all named laws on the first tick and requires the invalid-face
trial to fail the geometry license specifically. It compares physical
field bytes across an equivalent edge and a half-day swap, distinguishes
a pole from an invalid point, and checks observation timing for 130 fast
ticks. The main run resumes on a fresh instance from tick 63, just before
the next material step.

The lifetime controls place selected epoch, hold and low-word clock
values in an already warm fixture. They advance genuine emitted Wasm
across native low-word wrap, the 30-bit material reset, the signed 32-bit
crossing and the terminal domain. Fresh instances must match complete
state, input and output through each short suffix. Reintroducing zero in
the raw clock words after exhaustion must not restore the license.

A separate control uses **two descriptions of one physical date**:
a late clock with no origin shift, and a fresh clock at the corresponding
day offset. Compare the complete sky packets. At multiples of 2³⁰ the
material ages also coincide; all catchment fields except the intentionally
different full epoch must agree. The test does not implement a second
solar or water model. Starting at interval 26,998 also crosses the day
boundary without staged state. These are bounded CPU regressions, not
a replay of the preceding centuries or a hardware qualification.
