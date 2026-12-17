# Qualified local solar optics

`std/site_optics.Wrela` is a closed, pure observation utility. It owns no
clock, channels or state. A consumer must use the local solar packet of the
same committed physical watershed it observes. A site must declare an exact
cardinal bearing: its horizontal east in the scene's X/Z plane. North is
East × Up. The signed radial dot and the physical radial Q8 exposure are
unchanged by bearing. A pole has a radial measurement but no geographic
azimuth; an unsurveyed or invalid site cannot yield a directional observation.

The exact signed, unrounded radial dot admits the direct solar beam only
above the geometric horizon. The rounded altitude is a view coordinate, not
the horizon test. Direct and reflected rays consult the same packet; a
ground-facing ray is not a sky sample. A blocked local beam contributes no
solar sky radiance in this planar approximation. There is no modeled
twilight, reflected illumination from across the horizon, lunar/stellar
sources, or view-dependent weather forcing in this qualification.

## Reproduce

From the repo root, with the current CLI and oracle already built:

```sh
export WRELA_ORACLE="$PWD/spec/.lake/build/bin/wrela-oracle"
target/debug/wrela run cartridges/bench_v2/site_optics_witness.Wrela \
  --verify wasm --ticks 3200
(cd spec && lake env lean WrelaVerify/SiteOpticsBearing.lean)
```

Inspect the five `lawMonitor` entries named in the witness; the native
cross-check compares the full runtime interval and may be slow. In the
measured fast CPU qualification, the ordinary CLI built this same authored
site and the existing sealed browser worker executed its emitted Wasm for
3,200 ticks; the checked coverage field was 15 and the sticky failure field
was zero. There is no new browser resource, launcher, or change to pins.
`site_optics_witness.Wrela` computes both the findings and verdict. Its
checked probes read one typed, committed material epoch and its actual
water/air/plant state, with no staged state or external assets. The crossing
requires before, exact horizon and above cases, and actual nonzero exposed
canopy under the later source. It also verifies an exact 90° bearing
change, same-plane reflection, rejection of a ground-facing sky ray, and no
azimuth for pole, invalid geometry or noncardinal bearing. An intentionally
unclipped legacy sky is nonzero below the horizon in the same execution, so
an always-dark source cannot pass. A separately built negative variant routed that unclipped sky value only
when the local beam was obscured: the same coverage completed and exactly
the hemisphere check failed.

The Lean lemmas justify the ideal integer cardinal coordinate permutation
and the distinction between exact hemisphere and rounded incidence. They do
not claim end-to-end compiler refinement or an atmospheric radiative-transfer
proof. The Wrela checks/CPU evidence do not qualify GPU execution.

## Renderer status

The optional [BrowserWalk selectors](BROWSER_SURVEYED_LIGHT.md) now
choose the site as a root configuration, not an importable world.
The default keeps the previous local sky. A new site must supply a
bearing and a committed, licensed material frame. Source changes require
a fresh replay, even where ABI and scene pixels match. Neither the
path-traced Northlight fixture nor the living resident world is a
consumer of this study.
