#!/usr/bin/env python3
"""Independent full-precision complex Q15 checks, including packed tails."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from v2_matrix import ROOT
from v2_seam import checked, checked_pair, require

SOURCE = ROOT / "cartridges/examples/Phasor.Wrela"
STEPS = (22517,14677,36913,56897)


def sat(x):
    return min(32767, max(-32768, x))


def inputs(n):
    return [(n * step % 65536) - 32768 for step in STEPS]


def expected(row):
    a,b,c,d = map(sat,row)
    x = sat((a*c-b*d) // 32768)
    y = sat((a*d+b*c) // 32768)
    z = sat((sat(x+y)*c) // 32768)
    return (a,b,c,d,x,y,z,x-y+z)


def trial(path, ticks, override=None):
    text = SOURCE.read_text()
    if override:
        for step,v in zip(STEPS,override):
            old = f"((n * {step}) & 65535) - 32768"
            require(text.count(old) == 1, old)
            text = text.replace(old, f"if n == 0 {{ {v} }} else {{ {old} }}")
    path.write_text(text)
    proof, _ = checked("inspect", path, "--stage", "isolation")
    require(proof["privateHistory"] and proof["owners"] == 5
            and set(proof["packetFields"]) == {"ar","ai","br","bi"}, proof)
    frames, _, result, ms = checked_pair(path, ticks)
    cols = ("ar","ai","br","bi","real","imaginary","scaled","output_word")
    for name in cols:
        frames.field(0, name, [0]*5)
        if name != "output_word":
            c = frames.columns["field."+name]
            require(c["elemBytes"] == 2 and c["ty"] == "q15" and c["bytes"] == 10, c)
    for t in range(1,ticks+1):
        rows = [expected(override if n == 0 and override else inputs(n))
                for n in range(5*t-5,5*t)]
        for name,xs in zip(cols, zip(*rows)):
            frames.field(t,name,list(xs))
    require(result["probes"]["mix"] == sum(row[-1] for row in rows), result["probes"])
    print(json.dumps(dict(first=expected(override or inputs(0)), vectors=ticks*5,
                          state=result["stateHash"], cold_ms=ms)), flush=True)


def faults(path):
    src = SOURCE.read_text()
    for old,new,code in [
        ("phasor_im(ar[a]", "phasor_im(to_i32(ar[a])", "E3001"),
        ("store real[a] = x;", "store real[a] = to_i32(x);", "E3001"),
        ("phasor_re(ar[a]", "phasor_re(ar[fold(b: Agent, last = a) { b }]", "E3005"),
        ("phasor_re(ar[a]", "phasor_re(ar[0]", "E3004"),
    ]:
        require(src.count(old) == 1,old)
        path.write_text(src.replace(old,new))
        checked("check",path,code=1,error=code)
    path.write_text(src.replace("let y = phasor_im", "let y = phasor_re"))
    r, _ = checked("run", path, "--ticks","2","--verify","tiled", code=1)
    require(not r["ok"] and r["hardwareExecuted"] and len(set(r["verified"])) == 6
            and r["sram"]["boundariesCompared"] == 2 and r["checkedSteps"] == 2
            and r["lawMonitor"]["extreme"] == {"samples":2,"firstFailedStep":1}
            and r["endpointViolation"] is False, r)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        path = Path(work) / SOURCE.name
        faults(path)
        trial(path,2 if args.small else 32)
        if not args.small:
            for override in [(-32768,32767,32767,32767),(-32768,-32768,-32768,32767),
                             (-32768,-32768,32767,32767),(32767,32767,32767,32767),
                             (0,-1,1,1),(65536,-65536,32768,-32769)]:
                trial(path,2,override)


if __name__ == "__main__":
    main()
