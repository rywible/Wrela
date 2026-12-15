#!/usr/bin/env python3
"""Seam, ordered stop and cold-restore qualification on the normal compiler path."""
import argparse
import base64
import resource
import sys
import zlib
import json
from math import isqrt
from pathlib import Path
import shutil
import struct
import tempfile
import time

from v2_matrix import CLI, ORACLE, ROOT, digest, run, execution_evidence, fingerprint, operand_evidence, observations


SOURCE = ROOT / "cartridges/examples/Seam.Wrela"
DELTAS = (4, -4, 4, -4)


def require(ok, details):
    if not ok:
        raise AssertionError(details)


def checked(*args, code=0, error=""):
    res, ms = run(*args)
    require(res.returncode == code and error in res.stderr,
            (args, res.returncode, res.stderr[:1200], res.stdout[:600]))
    return (json.loads(res.stdout) if res.stdout else None), ms


def checked_pair(path, ticks):
    trace = path.with_suffix(".trace")
    abi, _ = checked("inspect", path, "--stage", "abi")
    out = path.with_suffix(".wasm")
    checked("build", path, "--target", "v2", "--out", out)
    artifacts = {ext: fingerprint(out.with_suffix("." + ext)) for ext in ("wasm", "wgsl")}
    tile = path.with_suffix(".sram.wgsl")
    sram, _ = checked("inspect", path, "--stage", "sram", "--out", tile)
    tape = path.with_suffix(".json")
    tape.write_text(json.dumps(dict(version=1, ticks=ticks, events=[])))
    result, ms = checked("run", path, "--tape", tape, "--verify", "tiled", "--trace-out", trace)
    execution_evidence(result, artifacts, result["adapter"], "wordRegions", "tiled", ticks)
    require(result["sram"]["artifactHash"] == fingerprint(tile), "SRAM artifact mismatch")
    require(operand_evidence(tile, sram.get("tileOperands"))
            and result["sram"]["tileOperands"] == sram["tileOperands"], "changed paired operands")
    require(result["abiHash"] == abi["abiHash"] and not result["lawViolation"], result["laws"])
    observations(abi, result, ticks, path.stem)
    frames = Trace(abi, trace.read_bytes())
    require(len(frames.frames) == ticks + 1, ("missing boundary", len(frames.frames)))
    return frames, sram, result, ms


def write(path, data):
    path.write_text(json.dumps(data, separators=(",", ":")))
    return path


def prepare(root, n):
    src = SOURCE.read_text()
    if n == 4097:
        for a, b in (("fin(35)", "fin(4097)"), ("at(30, 1)", "at(4094, 1)"),
                     ("== 30", "== 4094"), ("== 32", "== 4096"),
                     ("idx<Cell> = 32", "idx<Cell> = 4096")):
            require(a in src, a)
            src = src.replace(a, b)
    else:
        require(n == 35, n)
    (root / "std").mkdir(exist_ok=True)
    for name in ("body_21.Wrela", "sensorium_24d.Wrela"):
        shutil.copyfile(ROOT / "cartridges/std" / name, root / "std" / name)
    path = root / SOURCE.name
    path.write_text(src)
    return path


def tape(paired=False):
    events = []
    for i, delta in enumerate(DELTAS):
        for channel in ("displacement", "pending"):
            events.append(dict(at=i - i % 2 if paired else i, channel=channel,
                               bytes=list(struct.pack("<i", delta))))
    return dict(version=1, ticks=len(DELTAS), events=events)


def luma(ox, oz, yaw, j, half_width):
    # Pixel (64+j,64) of the 128x128 frustum, raw Q8.8. Compute the
    # surface gradient independently of both the optical shader and the CLI.
    raw = [2 + 4*j + yaw, -2, 256]
    norm = isqrt(sum(x*x for x in raw))
    dx, dy, dz = [x*256 // norm for x in raw]

    def box(x, y, z):
        return max(abs(x) - half_width, abs(y) - 48, abs(z - 72) - 8)

    t = 0
    for _ in range(32):
        if t > 16384:
            break
        x, y, z = ox + dx*t//256, dy*t//256, oz + dz*t//256
        dist = box(x, y, z)
        if dist > 0:
            t += dist
            continue
        nx = box(x+4, y, z) - box(x-4, y, z)
        ny = box(x, y+4, z) - box(x, y-4, z)
        nz = box(x, y, z+4) - box(x, y, z-4)
        length = max(1, isqrt(nx*nx + ny*ny + nz*nz))
        k = max(0, (148*nx + 180*ny - 108*nz)//(2*length))
        fog = min(120, t//32)
        r, g, b = 42+k-fog//2, 42+5*k//4-fog//3, 66+3*k//4-fog//4
        return sum(max(0, min(c, 255)) for c in [r, g, g, b])//4
    return (40 + 2*60 + 112)//4


def walsh(xs):
    # Sylvester matrix product, deliberately independent of the butterflies.
    return [sum(x * (-1)**((k & j).bit_count()) for j, x in enumerate(xs))
            for k in range(8)]


class Trace:
    def __init__(self, abi, data):
        self.columns = {c["name"]: c for c in abi["columns"]}
        self.channels = {c["name"]: c for c in abi["channels"]}
        dims = abi["layout"]
        s, i, o = (dims[name+"Bytes"] for name in ("state", "input", "output"))
        self.base = {"state": 0, "input": s, "output": s+i}
        self.size = s + i + o
        require(len(data) % self.size == 0, ("partial trace", len(data)))
        self.frames = [memoryview(data)[a:a+self.size] for a in range(0, len(data), self.size)]

    def read(self, t, name):
        c = self.columns[name]
        pos = self.base[c["seg"]] + c["off"]
        code = {1:"b", 2:"h", 4:"i", 16:"h", 32:"i", 48:"h", 68:"i"}[c["elemBytes"]]
        count = c["bytes"]//struct.calcsize("<"+code)
        return list(struct.unpack_from(f"<{count}{code}", self.frames[t], pos))

    def field(self, t, name, want):
        got = self.read(t, "field." + name)
        require(len(got) == len(want), (t, name, len(got), len(want)))
        for j, (a, b) in enumerate(zip(got, want)):
            require(a == b, (t, name, j, a, b))

    def ring(self, t, channel, pushes, pops):
        ch = self.channels[channel]
        cap = ch["cap"]
        start = self.base[ch["dir"]]
        for key, value in [("headOff", pops % cap), ("tailOff", len(pushes) % cap),
                           ("countOff", len(pushes) - pops)]:
            got, = struct.unpack_from("<I", self.frames[t], start + ch[key])
            require(got == value, (t, channel, key, got, value))
        want = [0]*cap
        for i, item in enumerate(pushes):
            want[i % cap] = item
        got = self.read(t, ch["ringCols"][0])
        require(got == want, (t, channel, got, want))

    def verify(self, n, paired, *, half_width, delay=1):
        require(len(self.frames) == len(DELTAS)+1, len(self.frames))
        left, right = (30, 32) if n == 35 else (4094, 4096)
        initial = [0]*n
        initial[left] = 1
        self.field(0, "stock", initial)
        offset = yaw = 0
        for t, delta in enumerate(DELTAS, 1):
            source, sink = (left, right) if t % 2 else (right, left)
            incoming, final = [0]*n, [0]*n
            incoming[source] = final[sink] = 1
            self.field(t, "stock", final)
            self.field(t, "entering", incoming)
            offset += delta
            oz = -offset - 8*final[right]
            depth = 64 - oz
            self.field(t, "offset", [offset])
            self.field(t, "origin.x", [0, 256])
            self.field(t, "origin.y", [0, 0])
            self.field(t, "origin.z", [oz]*2)
            self.field(t, "range", [depth, -1])
            lumas, lanes = [], []
            for a in range(2):
                xs = [luma(a*256, oz, yaw if not a else 0, j, half_width) for j in range(8)]
                lumas.extend(xs)
                packet = walsh(xs) + [0]*16
                packet[8] = depth if not a else 0
                packet[14] = 1-a
                packet[20] = 49-t
                lanes.extend(packet)
            self.field(t, "Sense__luma", lumas)
            self.field(t, "Sense__sensorium", lanes)
            self.field(t, "detections", [t, 0])
            cmd = 12 if depth > 70 else 13
            for name in ("intent", "Body__action"):
                self.field(t, name, [cmd, 0])
            yaw += 1 if cmd == 12 else -1
            self.field(t, "Body__gaze", [yaw, 0])
            self.field(t, "Body__charge", [48-t]*2)
            self.field(t, "Body__heat", [t]*2)
            events = DELTAS[:t+(t % 2 if paired else 0)]
            count = max(t-delay, 0)
            self.ring(t, "displacement", events, t)
            self.ring(t, "pending", events, count)
            self.ring(t, "delivered", DELTAS[:count], 0)


def unpack(data):
    require(data[:8] == b"WRELAPA1", data[:8])
    pos = 12
    for _ in range(5):
        length, = struct.unpack_from("<Q", data, pos)
        pos += 8 + length
    pages = []
    base = 0
    while pos < len(data):
        address, width = struct.unpack_from("<QQ", data, pos)
        require(address == base and 0 < width <= 16384, (pos, address, width, base))
        pages.append((pos, address, width))
        pos += 16 + width
        base += width
    require(pos == len(data), (pos, len(data)))
    return pages


def verify_pause(whole, archive, n):
    data = archive.read_bytes()
    pages = unpack(data)
    raw = b"".join(data[i+16:i+16+width] for i, _, width in pages)
    require(raw == whole.frames[1], "paused bytes")
    stock = whole.columns["field.stock"]["off"]
    if n == 4097:
        require((stock, 16384) in [(a, w) for _, a, w in pages], pages)
        require((stock+16384, 4) in [(a, w) for _, a, w in pages], pages)
    return pages


def same_traces(trace, prefix, suffix, width):
    a, b = prefix.read_bytes(), suffix.read_bytes()
    require(a[-width:] == b[:width], "shared boundary mismatch")
    require(a + b[width:] == trace.read_bytes(), "composition failure")


def integration(tmp, n, *, paired=True, half_width=8, record=None):
    binaries = [digest(CLI), digest(ORACLE)]
    start = time.perf_counter_ns()
    world = prepare(tmp, n)
    tape_file = write(tmp / "events.json", tape())
    args = ["advance", world, "--tape", tape_file, "--verify", "hardware"]
    trace = tmp / "whole.frames"
    report, ms = checked(*args, "--trace-out", trace)
    program = report["program"]
    abi = program["abi"]
    require(report["tick"] == report["checkedCandidates"] == 4 and report["ok"], report["observations"])
    require(len(set(report["verifiedPerCandidate"])) == 5, report["verifiedPerCandidate"])
    require(report["observations"]["probes"] == dict(source=32 if n == 35 else 4096,
            sink=30 if n == 35 else 4094, total=4), report["observations"])
    require(len(program["dependencies"]) == 2, program["dependencies"])
    whole = Trace(abi, trace.read_bytes())
    whole.verify(n, False, half_width=half_width)
    archive, prefix, suffix = [tmp / name for name in ("paused", "before", "after")]
    pause, pause_ms = checked(*args, "--until", "1", "--archive", archive, "--trace-out", prefix)
    pages = verify_pause(whole, archive, n)
    require(pause["archive"]["pages"] == len(pages), pause["archive"])
    resume = ["--from", archive, "--at", "1"]
    restored, cold_ms = checked(*args, *resume, "--trace-out", suffix)
    require(restored["restore"]["replayedCandidates"] == 1 and restored["checkedCandidates"] == 3,
            restored["restore"])
    require(restored["observations"] == report["observations"], restored["observations"])
    same_traces(trace, prefix, suffix, whole.size)

    views = []
    for pose in ("0,0,-12", "256,0,-12"):
        view = tmp / (pose + ".rgb")
        camera, _ = checked("inspect", world, "--stage", "observe", "--shape", "marker",
                            "--width", "64", "--height", "36", "--camera", pose,
                            "--verify", "all", "--out", view)
        require(view.stat().st_size == 64*36*3, camera)
        views.append(digest(view))
    require(len(set(views)) == 2, views)
    frozen = tmp / "frozen"
    still, _ = checked(*args, *resume, "--until", "1", "--archive", frozen)
    require(still["checkedCandidates"] == 0 and frozen.read_bytes() == archive.read_bytes(), still["tick"])

    config = write(tmp / "stops.json", [dict(probe="sink", min=30, run=2),
                                       dict(probe="total", min=1, run=2)])
    halt, frozen = tmp / "halt", tmp / "seal"
    monitor = ["--stops", config]
    stop, _ = checked(*args, *monitor, "--archive", halt, "--trace-out", prefix)
    require(stop["tick"] == stop["checkedCandidates"] == 2 and stop["firstStop"] ==
            dict(eventId=2, rejected=False, reasons=["probe/sink", "probe/total"]), stop["firstStop"])
    seal = ["--from", halt, "--at", "2"]
    checked(*args, *monitor, *seal, code=2, error="sealed continuation")
    accepted, _ = checked(*args, *monitor, *seal, "--acknowledge", "2", "--trace-out", suffix)
    require(accepted["tick"] == 4 and accepted["firstStop"] is None, accepted["firstStop"])
    same_traces(trace, prefix, suffix, whole.size)

    bad = tmp / "Transient.Wrela"
    changed = world.read_text().replace("intent[a]) <= 13", "intent[a]) != 12")
    require(changed != world.read_text(), "missing mutant")
    bad.write_text(changed)
    bad_args = ["advance", bad, *args[2:]]
    failed, _ = checked(*bad_args, "--trace-out", prefix, "--archive", frozen, code=1)
    require(failed["tick"] == 0 and failed["checkedCandidates"] == 1 and failed["firstStop"] ==
            dict(eventId=1, rejected=True, reasons=["law/sight"]), failed["firstStop"])
    require(prefix.read_bytes() == whole.frames[0], "invalid candidate leaked into committed trace")
    checked(*bad_args, "--from", frozen, "--at", "1", "--acknowledge", "1",
            code=2, error="invariant failure")
    recovered, _ = checked("run", bad, *args[2:], code=1)
    require(not recovered["ok"] and recovered["laws"]["sight"] and recovered["checkedSteps"] == 4
            and recovered["lawMonitor"]["sight"] == dict(firstFailedStep=1, samples=4), recovered)

    if paired:
        grouped = write(tmp / "pair.json", tape(True))
        six, _ = checked("run", world, "--tape", grouped, "--verify", "tiled", "--trace-out", suffix)
        require(six["sram"]["boundariesCompared"] == 4 and len(set(six["verified"])) == 6
                and six["scheduledParSteps"] == 4 and not six["referenceKernels"], six)
        require([p["workgroups"] for p in six["sram"]["passes"]] ==
                ([17, 1, 1] if n == 4097 else [1, 1]), six["sram"])
        frames = Trace(abi, suffix.read_bytes())
        frames.verify(n, True, half_width=half_width)
        for actual, expected in zip(frames.frames, whole.frames):
            require(actual[:whole.base["input"]] == expected[:whole.base["input"]], "queued state")
            require(actual[whole.base["output"]:] == expected[whole.base["output"]:], "queued output")

    summary = dict(cells=n, sha256=digest(world), trace=digest(trace), archive=digest(archive),
                   pages=len(pages), timing=dict(fullMs=ms, pauseMs=pause_ms, restoreMs=cold_ms),
                   views=views, storage=report["storage"], io=report["io"], paired=paired,
                   adapter=report["adapter"], firstStop=stop["firstStop"], invariant=failed["firstStop"])
    require(binaries == [digest(CLI), digest(ORACLE)], "changed binary during run")
    summary["integrationMs"] = round((time.perf_counter_ns()-start)/1e6, 3)
    # ru_maxrss is a high-water statistic over completed children, not a
    # sum across processes. Run one size per Python process for a record.
    unit = 1 if sys.platform == "darwin" else 1024
    summary["childrenMaxRssBytes"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * unit
    summary["executables"] = dict(cli=binaries[0], oracle=binaries[1])
    if record:
        require(paired, "records require the complete paired path")
        def pack(path):
            return {"sha256": digest(path), "bytes": path.stat().st_size,
                    "zlibBase64": base64.b64encode(zlib.compress(path.read_bytes(), 9)).decode()}
        clock = [r for r in program["wasm"]["regions"] if r["name"].startswith("release")]
        require(len(clock) == 1 and clock[0]["startTick"] == 1, clock)
        require(program["wasm"]["exactLowering"] and program["wgsl"]["zeroFloat"] and
                program["wasm"]["audit"], "missing backend checks")
        record.mkdir(parents=True, exist_ok=True)
        write(record/f"seam-{n}.json",
              dict(summary=summary, entry=world.read_text(), hardware=report, paired=six,
                   inputs=tape(), queued=tape(True), pause=pause["archive"], restore=restored["restore"],
                   resumed=restored["observations"], stop=stop["observations"],
                   transientLaw=recovered["lawMonitor"],
                   frames=pack(trace), pairedFrames=pack(suffix), checkpoint=pack(archive),
                   sources={p.name:digest(p) for p in (tmp/"std").iterdir()}))
    print(json.dumps(summary), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, choices=(35, 4097))
    parser.add_argument("--ordinary", action="store_true")
    parser.add_argument("--record", type=Path)
    args = parser.parse_args()
    require(not args.record or (args.cells and not args.ordinary), "record requires --cells and all routes")
    for size in [args.cells] if args.cells else [35, 4097]:
        with tempfile.TemporaryDirectory() as folder:
            integration(Path(folder), size, paired=not args.ordinary, record=args.record)
