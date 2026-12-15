#!/usr/bin/env python3
"""Test-only browser harness for catchment Wasm and clock replay. No graphics."""
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from v2_walk import ROOT, seal

ENTRY = ROOT / "cartridges/bench_v2/phase40_watershed.Wrela"
CLOCK = ROOT / "crates/wrela-host/src/time_bridge.rs"
FILES = ("index.html", "v2_watershed_worker.js", "worker.js")


@lru_cache(maxsize=2)
def clock_wasm(source):
    with TemporaryDirectory() as folder:
        out = Path(folder) / "time_bridge.wasm"
        proc = subprocess.run(["rustc", "--edition=2021", "--target", "wasm32-unknown-unknown",
                               "--crate-type", "cdylib", "--crate-name", "time_bridge",
                               "-C", "opt-level=s", "-C", "panic=abort", "-C", "strip=symbols",
                               "-", "-o", out],
                              input=source, capture_output=True, cwd=ROOT, timeout=30)
        if proc.returncode:
            raise ValueError(proc.stderr.decode(errors="replace")[:2000])
        return out.read_bytes()


def package(event, clock, assets, inputs, cache):
    result = event["result"]
    if "readout" not in result:
        import json
        raise ValueError(json.loads(result["manifest"]).get("readoutFailure", "Missing Wrela readout"))
    resources = {"readout": bytes(result["readout"]), "manifest": result["manifest"].encode(), "initial": bytes(result["initial"]),
                 "wasm": bytes(result["wasm"]), "clock": clock_wasm(inputs.blobs[clock])}
    return seal(event, assets, inputs, cache, resources, FILES)


if __name__ == "__main__":
    raise SystemExit("The host-rendered watershed preview was removed. "
                     "Run scripts/v2_northlight.py for the Wrela view or "
                     "scripts/v2_watershed_test.py --verify for the state test.")
