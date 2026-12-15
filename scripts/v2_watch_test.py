#!/usr/bin/env python3
"""Exercise save-to-verdict latency and invalidation with a live CLI and worker."""
import argparse
import json
import math
import os
from pathlib import Path
import select
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "target/debug/wrela"
TRANSFER = (ROOT / "cartridges/examples/Transfer.Wrela").read_text()


def require(predicate, detail):
    if not predicate:
        raise RuntimeError(detail)


def save(path, source):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(source)
    os.replace(tmp, path)


def test(folder, mode, samples):
    path = folder / "Main.Wrela"
    save(path, TRANSFER)
    process = subprocess.Popen([CLI, "watch", path, "--verify", mode], cwd=ROOT,
                               stdout=subprocess.PIPE, text=True)
    generation = superseded = 0

    def verdict():
        nonlocal generation, superseded
        deadline = time.monotonic() + 15
        while True:
            remaining = deadline - time.monotonic()
            require(remaining > 0 and select.select([process.stdout], [], [], remaining)[0],
                    "timed out waiting for verdict")
            event = json.loads(process.stdout.readline())
            generation += 1
            require(event["generation"] == generation, event)
            if not event.get("superseded"):
                return event
            superseded += 1

    def passed(event, variation=2008):
        require(event["ok"], event)
        r = event["result"]
        require(r["checkedSteps"] == 2 and r["probes"]["variation"] == variation, r)
        require(all(r["lawMonitor"][law] == {"samples": 2, "firstFailedStep": None}
                    for law in ("closed", "dye_closed")), r)
        if mode == "hardware":
            require(r["hardwareExecuted"] and r["adapter"]["name"] in r["verified"], r)

    try:
        passed(verdict())
        timings = {}
        for label, source in [
            ("field", TRANSFER.replace("shear age", "shear typo")),
            ("law", TRANSFER.replace("== 100;", "== 99;")),
            ("pass", TRANSFER),
        ]:
            times = []
            for i in range(samples + 5):
                start = time.perf_counter_ns()
                save(path, source + f"\n// {i}\n")
                event = verdict()
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if label == "field":
                    require(not event["ok"] and "E3002" in event["error"], event)
                elif label == "law":
                    require(not event["ok"], event)
                    laws = event["result"]["lawMonitor"]
                    require(laws["closed"]["firstFailedStep"] == 1 and
                            laws["dye_closed"]["firstFailedStep"] is None, event)
                else:
                    passed(event)
                if i >= 5:
                    times.append(elapsed)
            times.sort()
            timings[label] = {name: round(times[math.ceil(samples * q) - 1], 3)
                              for name, q in [("p50", .5), ("p95", .95), ("max", 1)]}
        if mode == "par":
            # Resolve an import that did not exist, then change just that module.
            dep = folder / "Steps.Wrela"
            save(path, 'import "Steps.Wrela" as Steps;\n' +
                 TRANSFER.replace("u < v { 1 }", "u < v { Steps__amount(1) }"))
            missing = verdict()
            require(not missing["ok"] and "Steps.Wrela" in missing["error"], missing)
            for factor in (1, 2, 1):
                save(dep, "module Steps { step amount(x: i32) -> i32 { x * " + str(factor) + " } }")
                passed(verdict(), 2000 + 8 * factor**2)
        # Coalescing saves is allowed. The quiet final revision must be evaluated.
        for i in range(20):
            save(path, TRANSFER.replace("u < v { 1 }", "u < v { 3 }") + f"\n// burst {i}\n")
        save(path, TRANSFER)
        event = verdict()
        while event.get("result", {}).get("probes", {}).get("variation") == 2072:
            event = verdict()
        passed(event)
        print(json.dumps({"mode": mode, "samples": samples, "ms": timings,
                          "generations": generation, "superseded": superseded}))
        # Time gates require a distribution. Small smoke runs check correctness.
        if samples >= 30:
            for label, values in timings.items():
                budget = 50 if label == "field" else 100 if mode == "par" else 500
                require(values["p95"] <= budget, (mode, label, values, budget))
    finally:
        process.terminate()
        process.wait(timeout=5)


def invalidation(folder):
    # Replace a live worker atomically, then interrupt a hardware comparison.
    oracle = folder / "worker"
    real = Path(os.environ.get("WRELA_ORACLE", ROOT / "spec/.lake/build/bin/wrela-oracle"))
    shutil.copy2(real, oracle)
    path = folder / "Live.Wrela"
    save(path, TRANSFER)
    proc = subprocess.Popen([CLI, "watch", path, "--oracle", oracle, "--verify", "hardware",
                             "--events", "--ticks", "8"], cwd=ROOT,
                            stdout=subprocess.PIPE, bufsize=0)

    def event():
        require(select.select([proc.stdout], [], [], 10)[0], "missing watch event")
        return json.loads(proc.stdout.readline())

    try:
        start = event()
        require(start["pending"] == "hardware", start)
        replacement = folder / "replacement"
        shutil.copy2(real, replacement)
        # Synchronize on a completed generation for the binary-only edit.
        first = event()
        require(first["ok"] and first["worker"] == start["worker"], first)
        os.replace(replacement, oracle)
        second = event()
        require(second["generation"] == 2 and second["worker"] != first["worker"]
                and second["linkedHash"] == start["linkedHash"], second)
        save(path, TRANSFER.replace("== 100;", "== 99;"))
        dropped = event()
        require(dropped == {"generation": 2, "superseded": True}, dropped)
        pending = event()
        final = event()
        require(not final["ok"] and pending["generation"] == final["generation"] == 3
                and final["worker"] == second["worker"]
                and final["result"]["lawMonitor"]["closed"]["firstFailedStep"] == 1, final)
        print(json.dumps({"replacedWorker": True, "superseded": 1, "finalGeneration": 3}))
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    if args.samples <= 0:
        parser.error("positive sample count required")
    for mode in ["par", "hardware"]:
        with tempfile.TemporaryDirectory() as tmpdir:
            test(Path(tmpdir), mode, args.samples)
    with tempfile.TemporaryDirectory() as tmpdir:
        invalidation(Path(tmpdir))
