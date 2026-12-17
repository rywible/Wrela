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
its laws qualify the site.** A regression of either material epoch
permanently invalidates its horizon. Do not extrapolate the study past
the first 30-bit material counter wrap, even if a host can keep ticking.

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
the next material step. This is a deterministic regression, not a GPU
test or a proof that every future trajectory is valid.
