#!/usr/bin/env python3
"""Independent integer oracle for the eight-mode reversible fitting problem.

H is a dense sign matrix here. No use of butterflies, compiler internals or
stored forward trajectory. Differentiate the selected branch over the integers.
Check range before using a mathematical integer as a primal i32.
"""
import argparse
from dataclasses import dataclass
from fractions import Fraction
import json
import math
import struct
from pathlib import Path
import tempfile

from v2_ad import verify
from v2_matrix import ROOT, digest, run

SOURCE = ROOT / "cartridges/bench_v2/rev_ad_fit.Wrela"
X = (-18, -12, -7, -1, 3, 9, 15, 21)
P = (1, -2, 3, 0, -4, 5, -6, 7)
U = (2, -1, 0, 1, 0, 2, -1, 1)
Y = (7, 1, -4, 5, 3, -2, 0, 4)
NAMES = [f"field.{key}{i}" for key in "xpu" for i in range(8)] + ["field.gain"]


def require(cond, details):
    if not cond:
        raise ValueError(details)


def h(xs):
    require(len(xs) == 8, xs)
    return [sum((-1 if (i & j).bit_count() % 2 else 1) * x for j, x in enumerate(xs))
            for i in range(8)]


def checked(z):
    require(-(2**31) <= z < 2**31, ("out-of-range reference", z))
    return z


def kick(q, g):
    return [checked(a - max(-16, min(16, checked(g*b)))) for a, b in zip(h(U), q)]


def advance(q, p, g):
    v = [checked(a + b) for a, b in zip(p, kick(q, g))]
    return [checked(a + b) for a, b in zip(q, v)], v


def tangent(q, g, dq, dp, du, dg):
    dp = [b + u - ((x * dg + g * a) if -16 < g*x < 16 else 0)
          for x, a, b, u in zip(q, dq, dp, h(du))]
    return [a+b for a, b in zip(dq, dp)], dp


@dataclass
class Evidence:
    final: list[int]
    value: int
    grad: list[int]
    plus: int
    minus: int
    branches: int
    max_bits: int


def reverse(q, p, g, steps):
    delta = [checked(a-b) for a, b in zip(h(q), Y)]
    xbar, pbar, ubar, gbar = h([2*v for v in delta]), [0]*8, [0]*8, 0
    yield [*q, *p, *U, g], [*xbar, *pbar, *ubar, gbar], 0
    for _ in range(steps):
        z = [checked(x-v) for x, v in zip(q, p)]
        v = [checked(a-b) for a, b in zip(p, kick(z, g))]
        require(advance(z, v, g) == (q, p), "reference step did not replay")
        pbar = [a+b for a, b in zip(pbar, xbar)]
        ubar = [a+b for a, b in zip(ubar, h(pbar))]
        mask = 0
        for i, x in enumerate(z):
            if abs(g * x) < 16:
                mask |= 1 << i
                xbar[i] -= pbar[i] * g
                gbar -= pbar[i] * x
        q, p = z, v
        yield [*q, *p, *U, g], [*xbar, *pbar, *ubar, gbar], mask


def reference(steps, g, lanes):
    q, p = list(X), list(P)
    cols = [[0]*8, [0]*8, [0]*8, 1]
    ones = [[1]*8, [1]*8, [1]*8, 1]
    plus, minus, masks, peak = 0, 0, set(), 0
    for _ in range(steps):
        plus += sum(g * x == 16 for x in q)
        minus += sum(g * x == -16 for x in q)
        masks.add(sum((-16 < g * x < 16) << i for i, x in enumerate(q)))
        for d in (cols, ones):
            d[:2] = tangent(q, g, *d)
            peak = max(peak, *map(abs, d[0]+d[1]))
        q, p = advance(q, p, g)
    delta = [checked(a-b) for a, b in zip(h(q), Y)]
    loss = checked(sum(checked(v*v) for v in delta) * lanes)
    for initial, grad, _ in reverse(q, p, g, steps):
        peak = max(peak, *map(abs, grad))
    require(initial == [*X, *P, *U, g], ("initial state mismatch", initial))
    for d, expected in ((cols, grad[-1]), (ones, sum(grad))):
        result = 2 * sum(a*b for a, b in zip(delta, h(d[0])))
        require(result == expected, ("tangent vs adjoint", result, expected))
    return Evidence([*q, *p, *U, g], loss, grad, plus, minus, len(masks), peak.bit_length())


def fixture(tmp, steps, lanes, gain):
    src = SOURCE.read_text()
    modified = src.replace("fin(16)", f"fin({lanes})").replace(
        "gain[Sample] : i32 = 1;", f"gain[Sample] : i32 = {gain};")
    if src == modified:
        require(lanes == 16 and gain == 1, "mutation missed")
        return SOURCE
    path = tmp / f"Fit{gain}.Wrela"
    path.write_text(modified)
    return path


def compare_primal(path, tmp, expected, lanes):
    abi, _ = run("inspect", path, "--stage", "abi")
    require(not abi.returncode, abi.stderr)
    offsets = {c["name"]: c["off"] for c in json.loads(abi.stdout)["columns"]}
    state = (tmp / "hardware.state").read_bytes()
    for name, want in zip(NAMES, expected):
        words = struct.unpack_from(f"<{lanes}i", state, offsets[name])
        require(words == (want,) * lanes, (path, name, words, want))


def check_trace(trace, data, ref, steps, lanes, gain):
    reverse_data = data["reverse"]
    width = data["adjointBytes"]
    primes = data["moduli"]
    require(len(primes) == data["replicas"] == 32, primes)
    product = 1
    for p in primes:
        require(65025 <= p < 65536 and math.gcd(product, p) == 1, p)
        product *= p
    require(1 << (1 + ref.max_bits) < product, "aliasing would be possible")
    require(width == 64 + 54 * 32 * lanes * 4 and data["maskBitsPerSample"] == 8
            and data["tapeBytes"] == 4 * 32 * lanes
            and trace.stat().st_size == reverse_data["traceBytes"] == (steps+1)*width,
            (data["tapeBytes"], width, trace.stat().st_size))
    offsets = {c["name"]: c["off"] for c in reverse_data["abi"]["columns"]}
    require(len(offsets) == 54, offsets)
    words = struct.Struct("<32I")
    peak = 0
    with open(trace, "rb") as f:
        records = reverse(ref.final[:8], ref.final[8:16], gain, steps)
        for tick, (q, grads, mask) in enumerate(records, 1):
            frame = f.read(width)
            require(frame[:64] == struct.pack("<I60x", tick), ("tick", tick))
            peak = max(peak, *map(abs, grads))

            def compare(name, expected):
                off = offsets[name]
                want = words.pack(*expected) * lanes
                if frame[off:off+len(want)] != want:
                    raise ValueError((name, "reverse frame", tick, "wanted", expected,
                                      "first sample", words.unpack_from(frame, off)))
            compare("modulus", primes)
            compare("mask", [mask] * 32)
            compare("loss", [ref.value // lanes] * 32)
            compare("fault", [0] * 32)
            for name, x, z in zip(NAMES, q, grads):
                compare("primal." + name, [x % 2**32] * 32)
                compare("adjoint." + name, [z % p for p in primes])
    require(peak.bit_length() <= ref.max_bits, "untracked adjoint")
    return peak.bit_length()


def check_gradients(data, ref, steps, lanes):
    reverse_data = data["reverse"]
    stages = reverse_data["stages"]
    require(data["value"] == ref.value and data["hardwareExecuted"] and data["nonzero"]
            and data["inverseLaneSteps"] == reverse_data["replayedLaneSteps"] == steps * lanes
            and reverse_data["checkedSteps"] == steps and data["samples"] == lanes
            and sorted(data["columns"]) == sorted(NAMES)
            and len(reverse_data["rows"]) == lanes
            and reverse_data["adapter"]["deviceType"] in ("DiscreteGpu", "IntegratedGpu")
            and len(set(reverse_data["verified"])) == 3
            and [s["part"] for s in stages] == ["terminal", "reverse"]
            and [s["comparedSteps"] for s in stages] == [1, steps]
            and [s["dispatches"] for s in stages] == [1, 2]
            and all(s["simdLoops"] > 0 and s["baselineFuel"] > 0 and s["wasmFuel"] > 0 for s in stages),
            data)
    for row in reverse_data["rows"]:
        require(row["loss"]*lanes == ref.value and len(row["gradients"]) == len(NAMES)
                and dict(zip(data["columns"], map(int, row["gradients"]))) == dict(zip(NAMES, ref.grad)),
                ("wrong sample", row))
    require({k: int(v) for k, v in data["gradientSums"].items()}
            == dict(zip(NAMES, (z*lanes for z in ref.grad))), "wrong gradient sums")
    require(int(data["allOnesJvp"]) == sum(ref.grad) * lanes, "wrong directional derivative")


def compare_reverse(path, tmp, ref, steps, lanes, gain):
    trace = tmp / "reverse.bin"
    terminal = tmp / "terminal.state"
    actual, ms = run("inspect", path, "--stage", "ad", "--ticks", str(steps),
                     "--verify", "hardware", "--trace-out", trace, "--out", terminal)
    require(actual.returncode == 0, actual.stderr)
    require(terminal.read_bytes() == (tmp / "hardware.state").read_bytes(), "terminal mismatch")
    data = json.loads(actual.stdout)
    check_gradients(data, ref, steps, lanes)
    peak = check_trace(trace, data, ref, steps, lanes, gain)
    stages = [{k:v for k, v in stage.items() if k != "regions"} for stage in data["reverse"]["stages"]]
    print(json.dumps({"input": digest(path), "ticks": steps, "lanes": lanes, "gain": gain,
                      "reverseTrace": digest(trace), "peakAdjointBits": peak, "reverseMs": ms,
                      "stages": stages, "adapter": data["reverse"]["adapter"],
                      "dataBytes": data["adjointBytes"], "debugBytes": data["reverse"]["traceBytes"]}),
          flush=True)


def asymmetric(tmp):
    path = tmp / "Unequal.Wrela"
    src = SOURCE.read_text().replace("fin(16)", "fin(5)")
    path.write_text(src.replace("gain[Sample] : i32 = 1;", "gain[Sample] : i32 = at(2, 2);"))
    ref = [reference(2, g, 1) for g in [0, 0, 2, 0, 0]]
    require(ref[0].value != ref[2].value and ref[0].grad != ref[2].grad, "uniform input")
    gradients = dict(zip(NAMES, map(sum, zip(*(r.grad for r in ref)))))
    verify(path, 2, 5, sum(r.value for r in ref), gradients, tmp)
    actual, _ = run("inspect", path, "--stage", "ad", "--ticks", "2", "--verify", "hardware")
    require(actual.returncode == 0, actual.stderr)
    data = json.loads(actual.stdout)
    rows = data["reverse"]["rows"]
    require(data["hardwareExecuted"] and data["reverse"]["checkedSteps"] == 2 and len(rows) == 5, data)
    for i, (row, r) in enumerate(zip(rows, ref)):
        observed = dict(zip(data["columns"], map(int, row["gradients"])))
        require(row["loss"] == r.value and observed == dict(zip(NAMES, r.grad)), ("sample", i, row))
    require({k: int(v) for k,v in data["gradientSums"].items()} == gradients, "wrong column sum")


def reject(tmp):
    src = SOURCE.read_text().replace("fin(16)", "fin(5)")
    for fault, new, code in [
        ("+= p0[i]", "+= prev p0[i]", "E9114"),
        ("freq, 7", "freq, 8", "E3004"),
        ("= -18;", "= -2147483649;", "E1002"),
    ]:
        path = tmp / "Rejected.Wrela"
        require(src.count(fault) == 1, fault)
        path.write_text(src.replace(fault, new))
        if code == "E9114":
            valid, _ = run("check", path)
            require(valid.returncode == 0, valid.stderr)
        bad, _ = run("inspect", path, "--stage", "ad", "--ticks", "2")
        require(bad.returncode and code in bad.stderr, bad)
    changed = tmp / "Projection.Wrela"
    changed.write_text(src.replace("freq, 7", "freq, 6"))
    bad, _ = run("inspect", changed, "--stage", "ad", "--ticks", "2")
    require(not bad.returncode, bad.stderr)
    ad = json.loads(bad.stdout)
    base = reference(2, 1, 5)
    require(ad["value"] != base.value and Fraction(ad["gradientSums"]["field.gain"]) != 5*base.grad[-1],
            ("unobserved projection fault", ad))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    steps, lanes = (2, 5) if args.small else (1000, 16)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        if not args.reference_only:
            reject(tmp)
            asymmetric(tmp)
        for gain in (1, 2):
            ref = reference(steps, gain, lanes)
            require(ref.grad[-1] and ref.branches > 1, ref)
            print(json.dumps({"steps": steps, "lanes": lanes, "gain": gain, **vars(ref)}), flush=True)
            if not args.reference_only:
                path = fixture(tmp, steps, lanes, gain)
                verify(path, steps, lanes, ref.value, dict(zip(NAMES, (z * lanes for z in ref.grad))), tmp)
                compare_primal(path, tmp, ref.final, lanes)
                compare_reverse(path, tmp, ref, steps, lanes, gain)
