# Optional BrowserWalk solar reference sites

These three selectors instantiate the same root-only BrowserWalk. They do
not define new worlds, modules, renderer branches on the host, or browser
assets. They are experiments, not geolocation of the existing scene,
a connected planetary survey, or a film/night-quality claim.

Order of the tuple: site mode; oriented face; U and V each biased by 128;
starting deep interval; surveyed east bearing (1 = model +X, 2 = +Z,
3 = -X, 4 = -Z, 0 does not bind a bearing). The default route and all-zero
tuple use the calibrated local model. Site mode 1 uses the same checked committed clock for material forcing
and directional optics. Main sky and volume samples use committed site
weather; a legacy low-cost wood/furniture reflection hint still uses a
clear-air approximation and is not a weather-qualified light path. A valid
polar material sample cannot supply an azimuth. A missing bearing,
invalid face, or unqualified horizon never masquerades as night.

## Build and compare

Use the root-entry-enabled oracle. The browser default launcher still
targets `browser_walk.Wrela`, not any of these selectors. To inspect
one checked sample without changing that launcher:

```sh
export WRELA_ORACLE="$PWD/spec/.lake/build/bin/wrela-oracle"
stock=$(mktemp -d)
target/debug/wrela build cartridges/bench_v2/browser_walk.Wrela \
  --target v2 --out "$stock/default.wasm"
target/debug/wrela build cartridges/bench_v2/browser_walk_surveyed_dawn.Wrela \
  --target v2 --out "$stock/dawn.wasm"
target/debug/wrela watch cartridges/bench_v2/browser_walk_surveyed_dawn.Wrela \
  --events --verify view --shape gallery --width 96 --height 54
```

For a controlled byte check, use the same current toolchain with an
archived c36234f default source, including its original dependencies.
Compare the ABI, transition Wasm and WGSL and initial state, not the
file's source identity or the complete compiler diagnostic envelope.
The CPU pilot compared those four artifacts, full committed state from the
same movement tape, and the legacy RGB at two off-axis viewpoints.
It also compared day, reverse, shore, night and horizon samples against
the checked phase/material study and used two independent CPU executors.
The [physical gate](SITE_SOLAR_OPTICS.md) tests stage-aligned incidence,
the exact signed horizon, and the fixed-geometry reflection/control paths.

Switching source or selected parameters can rebuild the view and restart
the browser actor. The browser retains a running actor only when its
stored manifest and physical bundle match byte for byte. The root
conversion can change diagnostic metadata even when state transitions
and prior accepted pixels do not change. Continuation archives are stricter:
they bind exact authored and linked source and dependencies; use the
original version or replay into the new configuration. Do not reinterpret
an old save merely because it has the same ABI.

Optional model only: the renderer currently lacks real twilight, lunar
lighting, distant atmospheric transport, and the same-site path-traced
bridge. Its measured correction is absence of impossible direct sun
under the site horizon, not a calibrated photometric nighttime sky.
