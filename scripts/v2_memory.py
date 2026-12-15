#!/usr/bin/env python3
"""Compare the raw table of each owner to a serial dictionary and probe sequence."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from v2_matrix import ROOT
from v2_seam import checked, checked_pair, require

SOURCE = ROOT / "cartridges/examples/Memory.Wrela"
KEY = "if n < 9 { n << 3 } else { (n - 9) << 3 }"


def bucket(k):
    h = 14695981039346656037
    for b in k.to_bytes(4, "little", signed=True):
        h = ((h ^ b) * 1099511628211) % 2**64
    return h % 8


class Model:
    def __init__(self):
        self.keys = [None]*8
        self.data = {}

    def image(self):
        occupied = sum(2**i for i, k in enumerate(self.keys) if k is not None)
        return [occupied] + [k or 0 for k in self.keys] + [self.data.get(k, 0) for k in self.keys]

    def advance(self, key, value):
        before = self.data.get(key, 0)
        status = 1 if key in self.data else -1 if len(self.data) == 8 else 0
        if status == 0:
            j = bucket(key)
            while self.keys[j] is not None:
                j = (j+1) % 8
            self.keys[j] = key
        if status >= 0:
            self.data[key] = value
        return status, before, self.data.get(key, 0)


def changed(src, old, new):
    require(src.count(old) == 1, old)
    return src.replace(old, new)


def trial(path, low, signed, ticks):
    src = SOURCE.read_text()
    sign = 1 if not signed else -1
    if signed or low:
        expr = f"({KEY}) + {low}"
        if signed:
            expr = f"0 - 1 - ({expr})"
        src = changed(src, KEY, expr)
    if signed:
        src = changed(src, "{ n } else { 0 - n - 1 }",
                      "{ 2147483647 - n } else { (0 - 2147483647 - 1) + n }")
    path.write_text(src)
    proof, _ = checked("inspect", path, "--stage", "isolation")
    require(proof["privateHistory"] and proof["owners"] == 2
            and proof["privateTables"] == ["history"] and proof["policy"] == "policy"
            and set(proof["packetFields"]) == {"key","value"}, proof)
    frames, _, result, ms = checked_pair(path, ticks)
    column = frames.columns["field.history"]
    require(column["ty"] == "htable8" and column["elemBytes"] == 68
            and column["bytes"] == 136 and column["seg"] == "state", column)
    banks = [Model(), Model()]
    frames.field(0, "history", [0]*34)
    for name in ("key", "value", "before", "after", "status"):
        frames.field(0, name, [0, 0])
    starts = set()
    for n in range(ticks):
        k = (n if n < 9 else n-9)*8 + low
        k = sign*k - int(signed)
        starts.add(bucket(k))
        v = 2147483647-n if signed else n
        items = [v,-1-v]
        t = n+1
        frames.field(t, "key", [k,k])
        frames.field(t, "value", items)
        states = [b.advance(k, x) for b, x in zip(banks, items)]
        for field, xs in zip(("status", "before", "after"), zip(*states)):
            frames.field(t, field, list(xs))
        frames.field(t, "history", banks[0].image()+banks[1].image())
        require([r[0] for r in states] == [0 if n < 8 else -1 if n in (8, 17) else 1]*2, states)
    require(len(starts) == 1 and result["probes"]["retrieved"] == sum(x[1] for x in states)
            and result["probes"]["written"] == sum(x[2] for x in states)
            and result["probes"]["availability"] == sum(x[0] for x in states), result["probes"])
    start, = starts
    print(json.dumps(dict(low=low, signed=signed, start=start, ticks=ticks,
                          state=result["stateHash"], cold_ms=ms)), flush=True)
    return start


def faults(path):
    source = SOURCE.read_text()
    for old, new, code in [
        ("htable8 = 0", "htable8 = 1", "E3001"),
        ("ht8_put(bank, k, v)", "ht8_put(bank, k, bank)", "E3001"),
        ("ht8_get(bank, k)", "ht8_get(k, k)", "E3001"),
        ("history[a];", "history[0];", "E3004"),
        ("history[a];", "history[fold(b: Agent, last = a) { b }];", "E3005"),
        ("history[a];", "if sample[a] == 0 { history[a] } else { history[a] };", "E3005"),
    ]:
        path.write_text(changed(source, old, new))
        checked("check", path, code=1, error=code)
    path.write_text(changed(source, "ht8_put(bank, k, v)", "ht8_put(bank, k, v + 1)"))
    r, _ = checked("run", path, "--ticks", "2", "--verify", "tiled", code=1)
    require(not r["ok"] and r["hardwareExecuted"] and len(set(r["verified"])) == 6
            and r["sram"]["boundariesCompared"] == 2 and r["checkedSteps"] == 2
            and r["lawMonitor"]["no_eviction"] == {"samples":2, "firstFailedStep":1}, r)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        path = Path(work) / SOURCE.name
        faults(path)
        if args.small:
            trial(path, 0, False, 10)
        else:
            for signed in [False, True]:
                require({trial(path, i, signed, 18) for i in range(8)} == set(range(8)),
                        "uncovered initial bucket")


if __name__ == "__main__":
    main()
