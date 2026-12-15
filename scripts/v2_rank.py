#!/usr/bin/env python3
"""Check signed local top-k, the private index and its actuator at every commit."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from v2_matrix import ROOT
from v2_seam import checked_pair, checked, require

SOURCE = ROOT / "cartridges/examples/Rank.Wrela"
FIRST = [3, 7, 7, 5, 0, 7, 2, 2]
SECOND = [-4, -4, -4, -4, -2, -4, -2, -1]
LO = -(1 << 31)
HI = (1 << 31) - 1


def change(text, old, new):
    require(text.count(old) == 1, old)
    return text.replace(old, new)


def rank(row, k):
    return sorted(range(len(row)), key=lambda i: (-row[i], i))[:k] + [-1]*(8-k)


def route(row, k):
    a, b = rank(row, k)[:2]
    return a + 8*b


def packed(row):
    def expr(n):
        if n == LO:
            return "0 - 2147483647 - 1"
        return str(n) if n >= 0 else f"0 - {-n}"
    return "pack8_i32(" + ", ".join(map(expr, row)) + ")"


def check_plan(path, policy, k, kernels):
    plan, _ = checked("inspect", path, "--stage", "par")
    require(plan["route"] == "wordRegions" and not plan["referenceKernels"], plan.get("blocked"))
    require(plan["rankIntervalTheorem"] == "WrelaVerify.RankArtifact.decoded", plan)
    region, = [r for r in plan["regions"] if r["name"] == policy]
    blocks = region["laneBlocks"]
    require([b["kernel"] for b in blocks] == kernels, blocks)
    end = 0
    for block in blocks:
        start = block["start"]
        require(block["owner"] == "a" and block["path"] and end <= start, block)
        end = start + block["count"]
        require(start < end <= region["ops"] and len(block["inputs"]) == len(block["outputs"]) == 8
                and all(0 <= i < start for i in block["inputs"])
                and all(0 <= i < end for i in block["outputs"]), block)
        if block["kernel"] == "parTopK":
            require(block["k"] == k and block["count"] == 9+9*sum(min(k, n) for n in range(8))
                    and len(set(block["outputs"][:k])) == k
                    and all(start < i < end for i in block["outputs"][:k])
                    and block["outputs"][k:] == [start]*(8-k), block)
    return region


def run_trace(path, ticks):
    frames, sram, _, ms = checked_pair(path, ticks)
    require(sram["pairedRankTheorem"] == "WrelaVerify.RankArtifact.pair_decoded", sram)
    return frames, ms


def qualify(path, k, x, y):
    source = change(SOURCE.read_text(), packed(FIRST), packed(x))
    source = change(source, packed(SECOND), packed(y))
    source = change(source, "topk8(scores, 2)", f"topk8(scores, {k})")
    source = change(source, "== 56;", f"== {route(x, k) + route(y, k)};")
    path.write_text(source)
    check_plan(path, "route", k, ["parTopK"])
    frames, ms = run_trace(path, 2)
    for name, n in [("packet", 16), ("winners", 16), ("selected", 2), ("readout", 2)]:
        frames.field(0, name, [0]*n)
    for t, (left, right) in enumerate([(x, y), (y, x)], 1):
        a, b = rank(left, k), rank(right, k)
        frames.field(t, "packet", left + right)
        frames.field(t, "winners", a + b)
        frames.field(t, "selected", [a[0], b[0]])
        frames.field(t, "readout", [route(left, k), route(right, k)])
    print(json.dumps(dict(k=k, rows=[x,y], cold_ms=ms)), flush=True)


def adverse(path):
    for old, new, code in [
        *(("topk8(scores, 2)", f"topk8(scores, {k})", "E3004")
          for k in ("0", "9", "lane8_i32(scores, 1)")),
        ("lane8_i32(ranked, 0)", "lane8_i32(ranked, lane8_i32(scores, 1))", "E3004"),
        ("idx<Col> = 0", "idx<Col> = 8", "E3004"),
        ("if to_i32(c) == first { c }", "if to_i32(c) == first { a }", "E3001"),
        ("let scores = packet[a]", "let scores = packet[0]", "E3004"),
        ("let scores = packet[a]", "let scores = packet[fold(peer: Agent, old = a) { peer }]", "E3005"),
        ("let scores = packet[a]", "let scores = if left[a] == 1 { packet[a] } else { packet[a] }", "E3005"),
    ]:
        path.write_text(change(SOURCE.read_text(), old, new))
        checked("check", path, code=1, error=code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        path = Path(folder) / SOURCE.name
        adverse(path)
        qualify(path, 2, FIRST, SECOND)
        if not args.small:
            qualify(path, 2, [9] + FIRST[1:], SECOND)
            for k in range(1, 9):
                x = [LO, HI, LO, -1, 0, HI, 1, HI]
                y = [LO]*8 if k % 2 else list(range(7, -1, -1))
                qualify(path, k, x[k:] + x[:k], y)


if __name__ == "__main__":
    main()
