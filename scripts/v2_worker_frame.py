#!/usr/bin/env python3
"""Exercise the production oracle framing loop before and after a rejected frame."""
import argparse
import json
import struct
import subprocess
import time

from v2_matrix import ORACLE, ROOT, digest
from v2_watch_test import quantiles

U32 = struct.Struct("<I")
LIMIT = 16 * 1024 * 1024


def require(ok, info):
    if not ok:
        raise AssertionError(info)


def leb(n):
    return bytes((n,)) if n < 128 else bytes((128 | (n & 127),)) + leb(n >> 7)


def field(payload):
    return leb(len(payload)) + payload


def frame(tag, source, data):
    return bytes((tag,)) + field(source) + field(data)


def take(buf, start):
    n = 0
    for i in range(4):
        x = buf[start+i]
        n |= (x & 127) << (i*7)
        if x < 128:
            end = start + i + 1 + n
            require(end <= len(buf) and buf[start:start+i+1] == leb(n), (start, n))
            return buf[start+i+1:end], end
    raise AssertionError("reply length")


def exchange(p, body):
    p.stdin.write(U32.pack(len(body)))
    p.stdin.write(body)
    p.stdin.flush()
    size, = U32.unpack(p.stdout.read(4))
    require(3 <= size <= LIMIT, size)
    response = p.stdout.read(size)
    meta, pos = take(response, 1)
    data, end = take(response, pos)
    require(size == end and len(response) == size, (size, len(response), end))
    return response[0], json.loads(meta), data


def reject(p, body, stage):
    code, meta, data = exchange(p, body)
    require(code == 1 and meta == {"ok": False, "stage": stage} and not data, meta)


def exercise(p, samples, full):
    src = (ROOT/"cartridges/examples/Packet.Wrela").read_bytes()
    code, meta, initial = exchange(p, frame(12, src, U32.pack(0)))
    require(code == 0 and meta["checkedSteps"] == 0 and initial, meta)
    # A well-framed unknown tag reaches dispatch. It isolates transport and
    # decoding from parsing, world evaluation, and device work.
    bad = [b"", b"\0", b"\0\x80", b"\0\1\0", b"\0\0\x80",
           b"\0\x80\0\0", b"\0\0\x80\0", b"\0\0\0\0",
           b"\0"+b"\xff"*4+b"\0\0", b"\0\0"+b"\x80"*5+b"\0"]
    for data in bad:
        reject(p, data, "frame")
    for n in (0, 1, 127, 128, 16383, 16384):
        raw = frame(0, bytes(n), b"\xff"*n)
        reject(p, raw, "tag")
        reject(p, raw[:-1], "frame")
        reject(p, raw+b"\0", "frame")
    if full:
        # Both length fields consume four bytes.
        split = (LIMIT-9)//2
        raw = frame(0, bytes(split), bytes(LIMIT-9-split))
        require(len(raw) == LIMIT, len(raw))
        reject(p, raw, "tag")
        reject(p, raw[:-1], "frame")
    body = frame(0, src, U32.pack(1)+initial)
    elapsed = []
    for i in range(5+samples):
        start = time.perf_counter_ns()
        reject(p, body, "tag")
        if i >= 5:
            elapsed.append((time.perf_counter_ns()-start)/1e6)
    code, meta, changed = exchange(p, frame(12, src, U32.pack(1)+initial))
    require(code == 0 and meta["scheduledParSteps"] == meta["checkedSteps"] == 1 and
            meta["probes"]["sent"] == 8 and len(changed) == len(initial) and
            changed != initial and changed[:4] == U32.pack(1), meta)
    print(json.dumps(dict(bytes=len(body), worker=digest(ORACLE), cap=full, warmups=5,
                          samples=samples, ms=quantiles(elapsed), rawMs=elapsed)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--cap", action="store_true")
    args = parser.parse_args()
    require(args.samples > 0, "missing samples")
    if args.cap:
        oversized = subprocess.run([ORACLE, "framed-worker"], input=U32.pack(LIMIT+1),
                                   stdout=subprocess.PIPE, timeout=5)
        require(oversized.returncode == 2 and not oversized.stdout, oversized)
    with subprocess.Popen([ORACLE, "framed-worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            exercise(proc, args.samples, args.cap)
            proc.stdin.write(U32.pack(2**32-1))
            proc.stdin.flush()
            require(proc.wait(timeout=5) == 0, "worker shutdown")
        finally:
            if proc.poll() is None:
                proc.terminate()
