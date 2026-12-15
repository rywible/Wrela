#!/usr/bin/env python3
"""Test executable offline sensitivity and the emitted primal at every commit."""
from fractions import Fraction
import json
from pathlib import Path
import tempfile

from v2_matrix import ROOT, digest, run


def signed(x):
    return (x + 2**31) % 2**32 - 2**31


def reference(steps):
    # Independent tangent in the gain direction. Round only the primal.
    x, v = 12, 3
    dx, dv = Fraction(0), Fraction(0)
    for _ in range(steps):
        force = signed(x*x) >> 4
        dv += 1 - (x*dx/8 if 0 < force < 128 else 0)
        dx += dv
        v = signed(v + 2 - min(max(force, 0), 128))
        x = signed(x + v)
    return signed(16*x*x), 32*x*dx


def verify(path, steps, lanes, score, gradients, tmp):
    inverse = tmp / "primal.state"
    actual = tmp / "hardware.state"
    ad, ms = run("inspect", path, "--stage", "ad", "--ticks", str(steps), "--out", inverse)
    if ad.returncode:
        raise ValueError(ad.stderr)
    evidence = json.loads(ad.stdout)
    if (evidence["value"] != score or evidence["inverseLaneSteps"] != steps * lanes
            or not evidence["nonzero"] or evidence["hardwareExecuted"]):
        raise ValueError(evidence)
    sums = {k: Fraction(v) for k, v in evidence["gradientSums"].items()}
    for k, expected in gradients.items():
        if sums[k] != expected:
            raise ValueError((path, k, sums[k], expected))
    if sum(sums.values()) != Fraction(evidence["allOnesJvp"]):
        raise ValueError("JVP/VJP mismatch")
    hw, elapsed = run("run", path, "--ticks", str(steps), "--verify", "tiled", "--out", actual)
    if hw.returncode:
        raise ValueError(hw.stderr or hw.stdout)
    frame = json.loads(hw.stdout)
    if (frame["checkedSteps"] != steps or frame["scheduledParSteps"] != steps
            or frame["sram"]["boundariesCompared"] != steps or frame["probes"]["loss"] != score
            or not frame["hardwareExecuted"] or len(set(frame["verified"])) != 6
            or frame["referenceKernels"] or frame["simdLoops"] < 1 or digest(inverse) != digest(actual)):
        raise ValueError(frame)
    print(json.dumps({"input": digest(path), "state": digest(actual), "ad": evidence,
                      "primalArtifacts": frame["artifacts"], "sram": frame["sram"],
                      "adapter": frame["adapter"], "adMs": ms, "verifyPrimalMs": elapsed}), flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        small = ROOT / "crates/wrela-cli/tests/fixtures/regions/Orbit.Wrela"
        # After two steps p=43. The partials of p are 19, 5, and 19.
        verify(small, 2, 5, 9245,
               {"field.pos": 8170, "field.vel": 2150, "field.gain": 8170}, tmp)
        bad = tmp / "Cycle.Wrela"
        bad.write_text(small.read_text().replace("+= vel[i]", "+= prev vel[i]"))
        check, _ = run("check", bad)
        reject, _ = run("inspect", bad, "--stage", "ad", "--ticks", "2")
        if check.returncode or not reject.returncode or "E9114" not in reject.stderr:
            raise RuntimeError("failed to reject a noninvertible shear")
        score, gain = reference(1000)
        verify(ROOT / "cartridges/bench_v2/controls/rev_ad_fit.Wrela", 1000, 16, score,
               {"field.gain": gain}, tmp)
