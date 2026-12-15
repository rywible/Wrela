#!/usr/bin/env python3
"""Measure the twelve C2 inputs on one CLI/oracle pair. Exit 1 for incomplete coverage."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
CLI = Path(os.environ.get("WRELA_CLI", ROOT / "target/debug/wrela")).resolve()
ORACLE = Path(os.environ.get("WRELA_ORACLE", ROOT / "spec/.lake/build/bin/wrela-oracle")).resolve()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    # Include all candidate library files so adding a local override also
    # invalidates the comparison.
    return {str(p.relative_to(ROOT)): digest(p)
            for p in sorted((ROOT / "cartridges").rglob("*.Wrela"))}


def run(*args):
    start = time.perf_counter_ns()
    # The CLI owns a persistent child. Killing just the CLI can strand an
    # evaluator in the middle of a long tick and contaminate subsequent rows.
    with subprocess.Popen([CLI, *args, "--oracle", ORACLE], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, cwd=ROOT, start_new_session=True) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=120)
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
        result = subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)
    elapsed = round((time.perf_counter_ns() - start) / 1e6, 3)
    return result, elapsed


def cases(tmp):
    for name, n, rhs, rate in [
        ("Constant35", 35, "3", 1), ("Boundary4096", 4096, "3", 1),
        ("Boundary4097", 4097, "3", 1), ("Read35", 35, "y[i]", 1),
        ("Slow35", 35, "3", 16),
    ]:
        src = tmp / (name + ".Wrela")
        src.write_text(f"""world {name} {{
 index I = fin({n});
 clock c = @{rate}x;
 field x[I] : i32 = 1;
 field y[I] : i32 = 3;
 dynamics update @c (locality: 0, rewind: landauer) {{
  for i: I {{ shear x[i] += {rhs}; }}
 }}
}}""")
        yield src
    for name in ["showcase/SimWorld", "showcase/EmbodiedWorld", "bench_v2/hv4k_bundle",
                 "bench_v2/particles_soa", "bench_v2/sdf_raymarch3d", "bench_v2/rev_ad_fit",
                 "bench_v2/stencil3d_64"]:
        yield ROOT / "cartridges" / (name + ".Wrela")


def observations(abi, data, ticks):
    """A successful endpoint cannot stand in for a missing or failed law sample."""
    if data["abiHash"] != abi["abiHash"] or data["elapsedSteps"] != ticks:
        raise RuntimeError("wrong ABI or interval")
    for field in ("laws", "probes"):
        names = [item["name"] for item in abi[field]]
        if len(names) != len(set(names)) or set(names) != data[field].keys():
            raise RuntimeError(f"incomplete or ambiguous {field}")
    monitor = data["lawMonitor"]
    if monitor.keys() != data["laws"].keys() or data["lawViolation"]:
        raise RuntimeError("missing or failed law")
    for name, evidence in monitor.items():
        if (type(evidence["samples"]) is not int or not 0 < evidence["samples"] <= ticks
                or evidence["firstFailedStep"] is not None):
            raise RuntimeError(f"unsampled or failed law {name}")
    return {k: data[k] for k in ("laws", "lawMonitor", "probes")}


def measure(src, tmp, repeats, row):
    row["stage"] = "check"
    check, row["check_ms"] = run("check", src)
    if check.returncode:
        raise RuntimeError(check.stderr)
    inspect, _ = run("inspect", src, "--stage", "par")
    plan = json.loads(inspect.stdout)
    row.update(route=plan["route"], referenceKernels=plan["referenceKernels"],
               rawReferenceKernels=plan["rawReferenceKernels"],
               wasmModelProof=plan.get("wasmModelProof", False), blocked=plan.get("blocked"))
    out = tmp / (src.stem + ".wasm")
    row["stage"] = "build"
    build, row["build_ms"] = run("build", src, "--target", "v2", "--out", out)
    files = [out.with_suffix(suffix) for suffix in (".wasm", ".wgsl", ".state", ".manifest.json")]
    if build.returncode:
        if any(p.exists() for p in files) or not row["blocked"]:
            raise RuntimeError("inconsistent rejection: " + build.stderr)
        if row["blocked"]:
            par, _ = run("run", src, "--ticks", "2", "--verify", "par")
            if par.returncode or json.loads(par.stdout)["checkedSteps"] != 2:
                raise RuntimeError("reference check failed: " + par.stderr)
            row["parSteps"] = 2
        return row
    if not all(p.is_file() and p.stat().st_size for p in files):
        raise RuntimeError("incomplete direct build")
    manifest = json.loads(files[-1].read_text())
    abi = manifest["manifest"]
    expected = {k: manifest[k]["artifactHash"] for k in ("wasm", "wgsl")}
    row.update(direct=True, artifacts={p.name: digest(p) for p in files})
    ticks = 18 if src.stem == "Slow35" else 4
    row["ticks"] = ticks
    if manifest["wasm"]["audit"] is not True or manifest["wgsl"]["zeroFloat"] is not True:
        raise RuntimeError("missing artifact audit")
    row["stage"] = "vector"
    probe = subprocess.run(["node", ROOT / "scripts/v2_vector.mjs", out, files[2], str(ticks)],
                           text=True, capture_output=True, timeout=30)
    if probe.returncode:
        raise RuntimeError(probe.stderr)
    observed = json.loads(probe.stdout)
    if (observed["binary"] != row["artifacts"][out.name]
            or len(observed["loops"]) != manifest["wasm"]["simdLoops"]):
        raise RuntimeError("binary does not match reported SIMD coverage")
    row["vectorMutants"] = observed["loops"]
    row["liveVectorLoops"] = sum(
        bool(loop["firstChangedStep"] and loop["operation"]) for loop in observed["loops"])
    if plan["route"] == "wordRegions":
        regions = plan["regions"]
        if not regions or any(r["ops"] <= 0 or r["card"] <= 0 for r in regions):
            raise RuntimeError("empty scheduled ParIR")
        row["regions"] = [r["name"] for r in regions]
    for mode, count in (("hardware", 5), ("tiled", 6)):
        row["stage"] = mode
        if mode == "tiled":
            tile = tmp / (src.stem + ".sram.wgsl")
            inspected, _ = run("inspect", src, "--stage", "sram", "--out", tile)
            if inspected.returncode or not tile.is_file() or not tile.stat().st_size:
                raise RuntimeError("missing tiled artifact " + inspected.stderr)
            metadata = json.loads(inspected.stdout)
            if metadata["stepsPerDispatch"] != 2 or not metadata["zeroFloat"]:
                raise RuntimeError("invalid tiled dispatch")
            row["artifacts"][tile.name] = digest(tile)
        times = []
        for _ in range(repeats):
            result, elapsed = run("run", src, "--verify", mode, "--ticks", str(ticks))
            if result.returncode:
                raise RuntimeError(result.stderr or result.stdout)
            data = json.loads(result.stdout)
            seen = observations(abi, data, ticks)
            if row.setdefault("observations", seen) != seen:
                raise RuntimeError("different probes or monitored laws across runs")
            adapter = row.setdefault("adapter", data["adapter"])
            paths = ["TypedDecl", "ParIR", "AuditWasm", "Wasmtime", adapter["name"]]
            if mode == "tiled":
                paths.append("WGSL SRAM pairs")
            if not (data["artifacts"] == expected and adapter == data["adapter"]
                    and adapter["deviceType"] in ("IntegratedGpu", "DiscreteGpu")
                    and data["wasmEligible"] and data["wgslEligible"] and data["exactLowering"]
                    and data["verified"] == paths and data["route"] == row["route"]
                    and data["ok"] and data["hardwareExecuted"] and data["checkedSteps"] == ticks
                    and len(set(data["verified"])) == count):
                raise RuntimeError("incomplete execution evidence")
            if row.setdefault("stateHash", data["stateHash"]) != data["stateHash"]:
                raise RuntimeError("different endpoint across runs")
            if (data["referenceKernels"] != row["referenceKernels"]
                    or data["rawReferenceKernels"] != row["rawReferenceKernels"]):
                raise RuntimeError("changed reference kernel coverage")
            scheduled = data.get("scheduledParSteps", 0)
            if row.setdefault("scheduledParSteps", scheduled) != scheduled:
                raise RuntimeError("changed scheduled execution coverage")
            if data["simdLoops"] != manifest["wasm"]["simdLoops"] or data["lawViolation"]:
                raise RuntimeError("inconsistent vector or law evidence")
            if mode == "tiled" and (data["sram"]["artifactHash"] != metadata["artifactHash"]
                                    or row.setdefault("sram", data["sram"]) != data["sram"]):
                raise RuntimeError("inconsistent SRAM evidence")
            row["simdLoops"] = data["simdLoops"]
            row["independentPar"] = scheduled == ticks and not row["referenceKernels"]
            times.append(elapsed)
        row[mode + "_median_ms"] = statistics.median(times)
        row["paths"] = data["verified"]
    # Exercise the original gate interpreter too, including its shared sites.
    # It has its own evidence and never substitutes for scheduled execution.
    row["stage"] = "raw"
    checkpoint = tmp / (src.stem + ".committed")
    raw, row["raw_ms"] = run("run", src, "--verify", "par", "--ticks", str(ticks),
                             "--out", checkpoint)
    if raw.returncode:
        raise RuntimeError(raw.stderr or raw.stdout)
    original = json.loads(raw.stdout)
    row["committedState"] = digest(checkpoint)
    if (observations(abi, original, ticks) != row["observations"]
            or observed["state"] != row["committedState"] or original["checkedSteps"] != ticks
            or original["stateHash"] != row["stateHash"]
            or original["referenceKernels"] != row["rawReferenceKernels"]
            or original["scheduledParSteps"] != 0 or original["lawViolation"]):
        raise RuntimeError("inconsistent raw ParIR verification")
    row["rawSteps"] = ticks
    row["six"] = (row["sram"]["boundariesCompared"] == ticks
                  and row["sram"]["sharedBytes"] > 0 and row["sram"]["pairs"] * 2 == ticks)
    row["stage"] = "complete"
    row["strictSix"] = (row["independentPar"] and row["six"] and row["simdLoops"] > 0
                        and row["liveVectorLoops"] > 0)
    return row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repeats", type=int, default=1)
    args = cli.parse_args()
    if args.repeats < 1:
        cli.error("positive repeat count required")
    sources = inputs()
    builds = {p.name: digest(p) for p in (CLI, ORACLE)}
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        for src in cases(Path(folder)):
            row = {"name": src.stem, "source": digest(src), "direct": False, "six": False,
                   "strictSix": False}
            rows.append(row)
            try:
                measure(src, Path(folder), args.repeats, row)
            except (RuntimeError, ValueError, KeyError, subprocess.TimeoutExpired) as e:
                row["error"] = str(e)[:2048]
    if sources != inputs() or any(digest(p) != builds[p.name] for p in (CLI, ORACLE)):
        raise RuntimeError("inputs changed during measurement")
    passed = sum(r["six"] for r in rows)
    independent = sum(r["six"] and r["independentPar"] for r in rows)
    strict = sum(r.get("strictSix", False) for r in rows)
    print(json.dumps({
        "strictSix": strict,
        "direct": sum(r["direct"] for r in rows),
        "strictWithoutReferenceKernelsInRawPlan": sum(
            r["strictSix"] and not r["rawReferenceKernels"] for r in rows),
        "binaries": builds,
        "cartridgesDigest": hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest(),
        "independentParSix": independent,
        "repeats": args.repeats,
        "rows": rows,
        "sixWay": passed,
        "required": 12,
    }, indent=2))
    return 0 if strict == len(rows) == 12 else 1


if __name__ == "__main__":
    raise SystemExit(main())
