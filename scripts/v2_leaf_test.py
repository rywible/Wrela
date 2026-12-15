#!/usr/bin/env python3
"""Check a Lean or Rust leaf and counterexamples, optionally measuring save-to-verdict."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import NamedTuple

SPEC = Path(__file__).resolve().parents[1] / "spec"


class Leaf(NamedTuple):
    module: str
    caller: str
    smoke: str
    clean: str
    mutation: str
    success: str
    failure: str
    proof_failure: str = ""
    library: str = "WrelaVerify"


CASES = {
    "laws": Leaf("SourceSheaf", "SourceLaws", "WrelaFrontierSmoke.lean",
                 "(budget : Nat := 2)", "(budget : Nat := 0)", "Cohort proved.",
                 "unexpected proof result for shared, expected true"),
    "columns": Leaf("WasmColumn", "WasmColumnSound", "WrelaOrderedWasmSmoke.lean",
                    "load k.src", "load k.dst", "Fault.tail tick 1 divergent indices #[4, 5, 6]",
                    "Fault.none tick 1 expected #[] got #[0, 1, 2, 3, 4, 5, 6]",
                    "unsolved goals", "WrelaBackends"),
    "shader": Leaf("DirectMachine", "DirectRefinement", "WrelaDirectSmoke.lean",
                   ".add => some (x + y)", ".add => some (x - y)",
                   "Decoded direct shader matched", "wrong shader step",
                   "Tactic `rfl` failed"),
}


def run(args, *, cwd=SPEC, env=None, reject=""):
    result = subprocess.run(args, env=env, cwd=cwd, capture_output=True, text=True)
    transcript = result.stdout + result.stderr
    if reject:
        if not result.returncode or reject not in transcript:
            raise RuntimeError(f"missed checker mutation or unexpected failure {transcript[:600]}\n{transcript[-500:]}")
    elif result.returncode:
        raise RuntimeError(transcript[-1500:])
    return transcript


def summarize(xs):
    xs = sorted(xs)
    return {k: round(xs[math.ceil(len(xs)*f)-1], 2) for k, f in
            [("p50", .5), ("p95", .95), ("max", 1)]}


def abi_benchmark(root, samples):
    """Measure the real ABI crate and collision test without editing the checkout."""
    project = SPEC.parent
    crate = Path("crates/wrela-abi")
    src = crate / "src/lib.rs"
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copyfile(project / name, root / name)
    (root / "crates").mkdir()
    for item in (project / "crates").glob("*/Cargo.toml"):
        path = item.parent.relative_to(project)
        if path == crate:
            shutil.copytree(project / path, root / path)
        else:
            (root / path).symlink_to(item.parent, target_is_directory=True)
    saved = root / src
    code = saved.read_text()
    guard = " && self.canonical == other.canonical"
    if code.count(guard) != 1:
        raise RuntimeError("expected one manifest collision guard")
    fault = code.replace(guard, "")
    name = "tests::matching_digest_cannot_substitute_for_the_exact_manifest"
    command = ["cargo", "test", "--locked", "--offline", "-p", "wrela-abi", "--lib",
               name, "--", "--exact", "--test-threads=1"]
    env = dict(os.environ, CARGO_TARGET_DIR=str(root / "target"))
    values = {"rejected": [], "restored": []}

    def trial(revision, bad):
        start = time.perf_counter_ns()
        saved.write_text((fault if bad else code) + f"\n// save {revision}\n")
        transcript = run(command, cwd=root, env=env,
                         reject="assertion failed: !base.same_manifest(&other)" if bad else "")
        end = time.perf_counter_ns()
        verdict = "FAILED" if bad else "ok"
        if f"test {name} ... {verdict}" not in transcript:
            raise RuntimeError(transcript)
        return (end - start) / 1e6

    cold = trial("cold", False)
    for i in range(-5 if samples else 0, max(samples, 1)):
        for key, bad in (("rejected", True), ("restored", False)):
            elapsed = trial(i, bad)
            if i >= 0:
                values[key].append(elapsed)
    if (project / src).read_text() != code:
        raise RuntimeError("ABI source changed during measurement")
    report = {k: summarize(xs) for k, xs in values.items()}
    print(json.dumps({"module": str(src), "samples": max(samples, 1),
                      "coldBuildAndTestMs": round(cold, 2), "saveToVerdictMs": report,
                      "source": hashlib.sha256(code.encode()).hexdigest()}))
    if samples >= 30 and any(row["p95"] > 5000 for row in report.values()):
        raise RuntimeError("Rust leaf missed 5 second p95")


def benchmark(root, samples, case):
    module = Path(f"{case.library}/{case.module}.lean")
    caller = Path(f"{case.library}/{case.caller}.lean")
    # Keep the real module name, imports and driver. Use fresh output for
    # every edit. The alternating failing revision detects stale imports.
    lean = run(["lake", "env", "which", "lean"]).strip()
    search = run(["lake", "env", "printenv", "LEAN_PATH"]).strip()
    src = root / module
    src.parent.mkdir()
    deps = SPEC / ".lake/build/lib/lean" / case.library
    umbrella = deps.with_suffix(".olean")
    if umbrella.exists():
        (root / umbrella.name).symlink_to(umbrella)
    for path in deps.glob("*.olean"):
        if path.stem not in {src.stem, caller.stem}:
            (src.parent / path.name).symlink_to(path)
    # Re-elaborate the caller against the saved implementation. Reusing a
    # stale proof or a previously specialized default can hide the edit.
    driver = root / caller
    driver.write_bytes((SPEC / caller).read_bytes())
    env = dict(os.environ, LEAN_PATH=str(root) + os.pathsep + search)
    initial = (SPEC / module).read_text()
    broken = initial.replace(case.clean, case.mutation)
    if initial == broken:
        raise RuntimeError("missing mutation site")
    values = {"rejected": [], "restored": []}
    compile_times = []
    for i in range(samples):
        for key, edit in [("rejected", broken), ("restored", initial)]:
            code = edit + f"\n-- save {i}\n"
            t0 = time.perf_counter_ns()
            src.write_text(code)
            out = src.with_suffix(".olean")
            out.unlink(missing_ok=True)
            run([lean, "-o", out, module], cwd=root, env=env)
            t1 = time.perf_counter_ns()
            driver_out = driver.with_suffix(".olean")
            driver_out.unlink(missing_ok=True)
            fault = key == "rejected"
            run([lean, "-o", driver_out, caller], cwd=root, env=env,
                reject=case.proof_failure if fault else "")
            log = run([lean, "--run", case.smoke], env=env, reject=case.failure if fault else "")
            t2 = time.perf_counter_ns()
            if key == "restored" and case.success not in log:
                raise RuntimeError(log)
            values[key].append((t2-t0)/1e6)
            compile_times.append((t1-t0)/1e6)
    if (SPEC / module).read_text() != initial or (SPEC / caller).read_bytes() != driver.read_bytes():
        raise RuntimeError("module changed during measurement")
    report = {k: summarize(xs) for k, xs in values.items()}
    print(json.dumps({"module": str(module), "samples": samples, "saveToVerdictMs": report,
                      "saveToOleanMs": summarize(compile_times),
                      "source": hashlib.sha256(initial.encode()).hexdigest()}))
    if samples >= 30 and any(row["p95"] > 5000 for row in report.values()):
        raise RuntimeError("proof leaf missed 5 second p95")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=0)
    parser.add_argument("--case", choices=[*CASES, "abi"], default="laws")
    args = parser.parse_args()
    if args.samples < 0:
        parser.error("negative sample count")
    if args.case == "abi":
        with tempfile.TemporaryDirectory() as tmp:
            abi_benchmark(Path(tmp), args.samples)
        raise SystemExit()
    case = CASES[args.case]
    t0 = time.perf_counter_ns()
    targets = [f"{case.library}.{case.caller}"]
    if args.case == "columns":
        targets.append("WrelaVerify.PlanLowering")
    run(["lake", "build", *targets])
    print(run(["lake", "env", "lean", "--run", case.smoke]).strip(), flush=True)
    print(json.dumps({"currentCheckMs": round((time.perf_counter_ns()-t0)/1e6, 2)}), flush=True)
    if args.samples:
        with tempfile.TemporaryDirectory() as tmp:
            benchmark(Path(tmp), args.samples, case)
