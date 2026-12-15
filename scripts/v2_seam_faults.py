#!/usr/bin/env python3
"""Non-vacuity and transactional rejection tests for the seam experiment."""
import argparse
import json
from pathlib import Path
import struct
import tempfile

from v2_seam import ROOT, Trace, checked, digest, prepare, require, tape, unpack, write


def change(text, before, after):
    require(before in text and before != after, before)
    return text.replace(before, after)


def archive_faults(tmp, n):
    world = prepare(tmp, n)
    data = tape()
    events = write(tmp / "events", data)
    archive, trace = tmp / "pause", tmp / "trace"
    args = ["advance", world, "--tape", events, "--verify", "hardware"]
    good, _ = checked(*args, "--until", "1", "--archive", archive, "--trace-out", trace)
    source = archive.read_bytes()
    pages = unpack(source)
    abi = good["program"]["abi"]
    frozen = Trace(abi, trace.read_bytes())
    # The pending ring is nonempty. The first and last stock values fall
    # on different pages for the 4,097-cell case.
    base = frozen.columns["field.stock"]["off"]
    last = base + 4*(n-1)
    ring = frozen.base["input"] + frozen.channels["pending"]["countOff"]
    count, = struct.unpack_from("<I", frozen.frames[1], ring)
    require(count == 1, count)

    def byte(address):
        matches = [pos + 16 + address-off for pos, off, width in pages if off <= address < off+width]
        require(len(matches) == 1, address)
        return matches[0]

    def flip(i):
        bad = bytearray(source)
        bad[i] ^= 1
        return bad

    a, b, c = [p[0] for p in pages[:3]]
    first, second = source[a:b], source[b:c]
    cases = [
        ("wrong version", flip(0), "version"),
        ("stale boundary", flip(8), "boundary"),
        ("missing last byte", source[:-1], "page"),
        ("trailing", source + b"x", "trailing bytes"),
        ("out of order", source[:a]+second+first+source[c:], "page offset"),
        ("repeat", source[:b]+first+source[b:], "page offset"),
        ("wrong length", flip(a+8), "page length"),
        ("monitor", flip(a-1), "monitor"),
        ("cold page", flip(byte(last)), "changed page"),
        ("ring cursor", flip(byte(ring)), "changed page"),
        ("discarded padding", flip(byte(frozen.size-1)), "changed page"),
    ]
    damaged = tmp / "damaged"
    next_save = tmp / "untouched"
    sentinel = b"previous verified snapshot"
    next_save.write_bytes(sentinel)
    original = digest(trace)
    rejections = []

    def reject(label, reason):
        checked(*args, "--from", damaged, "--at", "1", "--archive", next_save,
                "--trace-out", trace, code=2, error=reason)
        require(next_save.read_bytes() == sentinel and digest(trace) == original, label)
        require(not list(tmp.glob("*.part")), "unpublished staging file")
        rejections.append(label)

    for label, contents, reason in cases:
        damaged.write_bytes(contents)
        reject(label, reason)
    damaged.write_bytes(source)
    for path in [world, tmp / "std/body_21.Wrela"]:
        before = path.read_text()
        path.write_text(before + "// Edited provenance\n")
        reject("edited " + path.name, "incompatible archive")
        path.write_text(before)
    for i in [0, -1]:
        other = tape()
        other["events"][i]["bytes"][0] ^= 1
        write(events, other)
        reject("edited tape event " + str(i), "tape or detectors")
    write(events, data)
    final, _ = checked(*args, "--from", damaged, "--at", "1", "--archive", next_save)
    require(final["tick"] == 4 and next_save.read_bytes() != sentinel, final["tick"])
    print(json.dumps(dict(cells=n, rejections=rejections, recoveredTick=final["tick"])), flush=True)


def variants(tmp, n):
    world = prepare(tmp, n)
    text = world.read_text()
    left, right = (30, 32) if n == 35 else (4094, 4096)
    data = write(tmp / "events", tape(True))
    trace = tmp / "trace"

    def check_variant(edit, *, status=0):
        world.write_text(edit)
        abi, _ = checked("inspect", world, "--stage", "abi")
        report, _ = checked("run", world, "--tape", data, "--verify", "tiled", "--trace-out", trace,
                            code=status)
        require(report["checkedSteps"] == report["scheduledParSteps"] == 4 and
                report["hardwareExecuted"] and len(set(report["verified"])) == 6 and
                report["sram"]["boundariesCompared"] == 4 and not report["referenceKernels"], report)
        return Trace(abi, trace.read_bytes()), report

    baseline, metadata = check_variant(text)
    queue, _ = check_variant(change(text, "delay(1)", "delay(2)"))
    queue.verify(n, True, half_width=8, delay=2)
    other, _ = check_variant(change(text, f"idx<Cell> = {right}", f"idx<Cell> = {left}"))
    off, _ = check_variant(change(text, "if adjacent", "if adjacent && a == b"))
    inverted, _ = check_variant(change(text, "at(1, 256)", "at(0, 256)"))
    alias, _ = check_variant(change(text, "let z = 0 - shift - 8 * stock[target[a]];",
                                     "let dst = target[a]; let z = 0 - shift - 8 * stock[dst];"))
    require(alias.frames == baseline.frames, "inlining changed an observable")
    for tick in range(1, 5):
        odd = tick % 2
        other.field(tick, "range", [68 if odd else 72, -1])
        other.field(tick, "intent", [13 if odd else 12, 0])
        off.field(tick, "range", [68 if odd else 64, -1])
        off.field(tick, "intent", [13, 0])
        inverted.field(tick, "range", [-1, 76 if odd else 64])
        inverted.field(tick, "detections", [0, tick])
        inverted.field(tick, "intent", [0, 12 if odd else 13])
        same = ["stock", "entering", "offset"]
        for name in same:
            base = baseline.read(tick, "field."+name)
            for x in [queue, other, inverted]:
                x.field(tick, name, base)
        require(baseline.read(tick, "field.Sense__sensorium")[:24] ==
                inverted.read(tick, "field.Sense__sensorium")[24:], ("owner swap", tick))
    # The two depth classes must really exercise different spectrum lanes.
    require(baseline.read(1, "field.Sense__sensorium")[:8] !=
            baseline.read(2, "field.Sense__sensorium")[:8], "unchanged optical block")
    leak, r = check_variant(change(text, f"at({left}, 1)", f"at({left}, 2)"), status=1)
    require(r["lawMonitor"]["closed"] == dict(samples=4, firstFailedStep=1)
            and sum(leak.read(1, "field.stock")) == 2, r["lawMonitor"])
    for replacement in [f"idx<Cell> = {n}", "idx<Object> = 0"]:
        world.write_text(change(text, f"idx<Cell> = {right}", replacement))
        checked("check", world, code=1, error="E3004")
    world.write_text(text)
    print(json.dumps(dict(cells=n, variants=["delay", "reader", "edge", "swap", "alias", "inventory",
                                         "range error", "wrong domain"], sram=metadata["sram"])), flush=True)


def partition(tmp):
    path = tmp / "Interval.Wrela"
    src = (ROOT / "crates/wrela-cli/tests/fixtures/regions/Interval.Wrela").read_text()
    start, sample, law = [src.index(x) for x in ("  dynamics shift", "  dynamics sample", "  law closed")]
    early = src[:start] + src[sample:law] + src[start:sample] + src[law:]
    path.write_text(early)
    failure, _ = checked("inspect", path, "--stage", "sram", code=1, error="Early read")
    require(failure["blocked"]["code"] == "E9113" and failure["blocked"]["dynamics"] == "sample", failure)
    checked("run", path, "--verify", "hardware", "--ticks", "2")
    for radius in (1, 2, 3):
        test = src.replace("254", str(256-radius)).replace("radius: 2", f"radius: {radius}")
        test = test.replace("locality: 2", f"locality: {radius}")
        path.write_text(test)
        report, _ = checked("run", path, "--verify", "tiled", "--ticks", "2")
        require(report["probes"] == {"seen": 1} and report["sram"]["boundariesCompared"] == 2
                and [p["workgroups"] for p in report["sram"]["passes"]] == [2,1,1], report)
    print(json.dumps(dict(radii=[1,2,3], early="rejected")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("archive", "variants", "partition"))
    parser.add_argument("--cells", type=int, choices=(35, 4097))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        if not args.case or args.case == "partition":
            partition(Path(folder))
    for size in [args.cells] if args.cells else [35, 4097]:
        for case, check in [("archive", archive_faults), ("variants", variants)]:
            if not args.case or args.case == case:
                with tempfile.TemporaryDirectory() as folder:
                    check(Path(folder), size)
