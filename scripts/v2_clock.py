#!/usr/bin/env python3
"""Cross-check versioned TimeBridge records against a real closed cartridge.

The default logical counter includes fractional pauses. --wall records raw
host time without suppressing late flags. This is a replay experiment on the
development chart. It does not establish an independent backend comparison.
"""
import argparse
from fractions import Fraction
import json
from math import ceil
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter_ns

from v2_matrix import ROOT, CLI, ORACLE, digest, run
from v2_seam import require

ENTRY = ROOT / "cartridges/bench_v2/phase40_watershed.Wrela"
RUNNER = ROOT / "target/debug/examples/clock_replay"
SPEC = ROOT / "spec"
RAMP = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 16, 20, 24, 25, 30, 32, 40, 48, 50, 60, 64, 75, 80, 96, 100)
NAMES = ("realtime", "hundred", "variable")
STEPS = 2400
ONE = 65536
JITTER = 2000


def distribution(values):
    xs = sorted(values)
    return {**{f"p{p}Us": round(float(xs[ceil(len(xs)*p/100)-1]), 3)
               for p in (50, 95, 99, 100)},
            "overJitter": sum(x > JITTER for x in xs)}


def inspect(file, mode, summary, wall):
    """Independently recover the requested trace from absolute count units."""
    lines = file.read_text().splitlines()
    initial = (100 if mode == "hundred" else 1)*ONE
    h = list(map(int, lines[0].split()))
    version, origin, hz, den, counts, us, tolerance, jitter, limit, scale, g0, n = h
    require(h == [1, origin, 10**9 if wall else 24*10**6, 1,
                  summary["sampleCounts"], summary["sampleReferenceUs"],
                  summary["sampleToleranceUs"], JITTER, 2**31-1, 2400, initial, STEPS], h)
    result = []
    gap = 0
    due = Fraction(0)
    prior = g0
    prev = origin
    gaps = 0
    for line in lines[1:]:
        row = list(map(int, line.split()))
        k = len(result)
        if row[0] == 2:
            _, start, end, held, elapsed = row
            require(mode == "variable" and k == n//2 and gaps == 0 and
                    prev <= start <= end and held == prior and
                    elapsed == (end-start)*10**6*den//hz, row)
            if not wall:
                require(end-start == 41, row)
            gap += end-start
            gaps += 1
            prev = end
            continue
        tag, done, dt, rate, accel, whole, p, q, missed, start = row
        x = k % 48
        expected_rate = RAMP[min(x,48-x)] * ONE if mode == "variable" else initial
        require(tag == 0 and expected_rate == rate and prev <= start <= done, row)
        v = (rate-prior)*10**6*prior
        require(abs(v) <= limit*50000*ONE and accel == v//(50000*ONE), row)
        before = int(due)
        due += Fraction(50000*ONE, rate)
        fraction = due - int(due)
        require((whole,p,q,dt) == (int(due),fraction.numerator,fraction.denominator,
                                   int(due)-before), row)
        release = Fraction((start-origin-gap)*10**6*den, hz)-due
        cost = Fraction((done-start)*10**6*den,hz)
        require(release >= 0 and missed == int(release+cost > jitter), row)
        require(wall or (start == done and release < Fraction(10**6*den,hz)), row)
        result.append((release,cost,release+cost))
        prior,prev = rate,done
    require(len(result) == n and gaps == int(mode == "variable"), (len(result),gaps))
    metrics = {name: distribution(xs) for name,xs in
               zip(("release","execution","completion"), zip(*result))}
    require(metrics["completion"]["overJitter"] == summary["misses"][NAMES.index(mode)], metrics)
    if not wall:
        require(summary["misses"] == [0,0,0], summary)
    return metrics


def check(folder, wall):
    require(not list(folder.iterdir()), "choose a new or empty output directory")
    inputs = [ENTRY, *sorted((ROOT / "cartridges/std").glob("*.Wrela")), RUNNER, CLI, ORACLE,
              SPEC / "WrelaClockSmoke.lean",
              *(SPEC / f"WrelaVerify/{name}.lean" for name in ("TimeBridge","ClockCredit","ClockWire"))]
    sources = {str(f): digest(f) for f in inputs}
    wasm = folder / "catchment.wasm"
    build,elapsed = run("build",ENTRY,"--target","v2","--out",wasm)
    require(build.returncode == 0, build.stderr)
    replay = folder / "replay"
    shutil.copy2(RUNNER,replay)
    artifacts = {f.name:digest(f) for f in folder.iterdir()}
    require(artifacts["replay"] == sources[str(RUNNER)], "changed runner")
    mode = "wall" if wall else "counter"
    result = subprocess.run([replay,wasm,folder,str(STEPS),mode], text=True,
                            stdout=subprocess.PIPE, check=True, timeout=240 if wall else 30)
    summary = json.loads(result.stdout)
    expected = "CLOCK_MONOTONIC_RAW" if wall else "logical 24 MHz test vector"
    require(summary["checkedStepsPerRun"] == STEPS and summary["runs"] == 3 and
            summary["clock"] == expected and summary["jitterUs"] == JITTER and
            summary["stateBytes"] == wasm.with_suffix(".state").stat().st_size > 0, summary)
    files = [folder / f"{key}.clock" for key in NAMES]
    records = {f.name:digest(f) for f in files}
    metrics = {f.stem:inspect(f,f.stem,summary,wall) for f in files}
    verdict = subprocess.run(["lake","env","lean","--run","WrelaClockSmoke.lean",*files],
                             cwd=SPEC, text=True, stdout=subprocess.PIPE, check=True)
    require(verdict.stdout.count(f"{STEPS} verified steps") == 3 and
            "15 rejected time mutations" in verdict.stdout, verdict.stdout)
    altered = folder / "altered.clock"
    bad = files[0].read_text().splitlines()
    row = bad[-1].split()
    row[8] = str(1-int(row[8]))
    bad[-1] = " ".join(row)
    altered.write_text("\n".join(bad)+"\n")
    fail = subprocess.run(["lake","env","lean","--run","WrelaClockSmoke.lean",altered],
                          cwd=SPEC, text=True, stderr=subprocess.STDOUT,stdout=subprocess.PIPE)
    require(fail.returncode != 0 and f"invalid pace trace {altered}" in fail.stdout, fail.stdout)
    for key,value in {**artifacts, **records, **sources}.items():
        require(digest(folder/key) == value, f"changed input {key}")
    report = {**summary,"timings":metrics,"cartridgeBuildMs":elapsed,
              "artifacts":artifacts,"records":records,"inputs":sources,
              "lean":verdict.stdout.splitlines(),"alteredLastFlagRejected":True}
    (folder/"result.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({**summary,"timings":metrics,"alteredLastFlagRejected":True}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wall",action="store_true")
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    start = perf_counter_ns()
    subprocess.run(["lake","build","wrela-oracle","WrelaVerify.ClockWire"],
                   cwd=SPEC,stdout=subprocess.DEVNULL,check=True)
    cargo = ["cargo","build","--offline","--locked","-p"]
    subprocess.run([*cargo,"wrela-cli"],cwd=ROOT,check=True)
    subprocess.run([*cargo,"wrela-host","--example","clock_replay"],cwd=ROOT,check=True)
    built = perf_counter_ns()
    if args.out:
        args.out.mkdir(parents=True,exist_ok=True)
        check(args.out.resolve(),args.wall)
    else:
        with tempfile.TemporaryDirectory() as name:
            check(Path(name).resolve(),args.wall)
    print(json.dumps({"prepareMs":(built-start)/1e6,"integrationMs":(perf_counter_ns()-built)/1e6}))


if __name__ == "__main__":
    main()
