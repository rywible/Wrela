#!/usr/bin/env python3
"""Generate ordered word programs and check every output lane with Python integers."""
import argparse
import hashlib
import json
import operator
from pathlib import Path
import random
import struct
import tempfile

from v2_matrix import CLI, ORACLE, digest, run

OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "^": operator.xor,
       "&": operator.and_, "|": operator.or_, "<<": operator.lshift, ">>": operator.rshift}


def word(n, signed):
    u = n % (1 << 32)
    return u - (1 << 32) if signed and u >= 1 << 31 else u


def expression(rng, depth, vector):
    if not depth:
        return rng.choice(["x", "lane" if not vector else "x", rng.randint(1, 99991)])
    op = rng.choice(list(OPS)[:6] if vector else list(OPS))
    return op, expression(rng, depth - 1, vector), expression(rng, rng.randrange(depth), vector)


def render(tree, signed):
    if isinstance(tree, tuple):
        op, a, b = tree
        return f"({render(a, signed)} {op} {render(b, signed)})"
    if not signed and isinstance(tree, int):
        return f"to_u32({tree})"
    return "x[i]" if tree == "x" else str(tree)


def evaluate(tree, x, lane, signed):
    if not isinstance(tree, tuple):
        return {"x": x, "lane": lane}.get(tree, tree)
    op, a, b = tree
    left, right = (evaluate(t, x, lane, signed) for t in (a, b))
    if op in ("<<", ">>"):
        right = abs(right) % 32
    return word(OPS[op](left, right), signed)


def case(seed, index, folder, vectors):
    rng = random.Random(seed + index)
    signed = index % 2 == 0
    vector = vectors or index % 4 < 2
    ty = "i32" if signed else "u32"
    card = rng.choice([4, 7, 31, 35, 64, 255, 256, 257, 513])
    period = rng.choice([1, 4])
    ticks = 6
    tree = expression(rng, rng.randint(2, 4), vector)
    lane = "" if vector else f"let lane = to_{ty}(i);"
    update = "delta" if vector else "if x[i] < lane { delta } else { delta ^ lane }"
    x0 = 2147483646 if signed else 4294967294
    y0 = rng.randint(1, 1000)
    code = f"""world Generated {{
  index I = fin({card});
  clock cadence = @{period}x;
  field x[I] : {ty} = {x0};
  field y[I] : {ty} = {y0};
  dynamics evolve @cadence (locality: 0, rewind: landauer) {{
    for i: I {{
      {lane}
      let delta = {render(tree, signed)} | 1;
      shear y[i] += {update};
      shear x[i] ^= (y[i] - prev y[i]) + 7;
    }}
  }}
}}"""
    path = folder / "Generated.Wrela"
    state = folder / f"{index}.state"
    path.write_text(code)
    abi, _ = run("inspect", path, "--stage", "abi")
    if abi.returncode:
        raise RuntimeError(abi.stderr)
    offsets = {c["name"]: c["off"] for c in json.loads(abi.stdout)["columns"]}
    execution, _ = run("run", path, "--verify", "tiled", "--ticks", str(ticks), "--out", state)
    if execution.returncode:
        raise RuntimeError(execution.stderr or execution.stdout)
    report = json.loads(execution.stdout)
    if not (report["hardwareExecuted"] and report["route"] == "wordRegions"
            and report["checkedSteps"] == report["scheduledParSteps"] == report["sram"]["boundariesCompared"] == ticks
            and report["referenceKernels"] == []
            and report["simdLoops"] == int(vector) and len(set(report["verified"])) == 6
            and report["sram"]["sharedBytes"] > 0 and report["sram"]["pairs"] * 2 == ticks
            and report["verified"] == ["TypedDecl", "ParIR", "AuditWasm", "Wasmtime",
                                       report["adapter"]["name"], "WGSL SRAM pairs"]):
        raise RuntimeError(report)
    memory = state.read_bytes()
    changed = False
    for i in range(card):
        x, y = x0, y0
        for _ in range(0, ticks, period):
            delta = evaluate(tree, x, i, signed) | 1
            if not vector and x >= i:
                delta = word(delta ^ i, signed)
            y = word(y + delta, signed)
            x = word(x ^ word(delta + 7, signed), signed)
        changed |= (x, y) != (x0, y0)
        for name, expected in (("x", x), ("y", y)):
            actual, = struct.unpack_from("<i" if signed else "<I", memory,
                                         offsets["field." + name] + i * 4)
            if expected != actual:
                raise RuntimeError(f"{name}[{i}] expected {expected}, got {actual}")
    if not changed:
        raise RuntimeError("generator produced an unchanged endpoint")
    return {"lanes": card, "source": digest(path), "state": digest(state),
            "adapter": report["adapter"], "artifacts": report["artifacts"],
            "sram": report["sram"]["artifactHash"], "simd": report["simdLoops"],
            "sharedPar": bool(report["referenceKernels"]), "scheduledSteps": report["scheduledParSteps"],
            "sharedRawPar": bool(report["rawReferenceKernels"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=3971)
    parser.add_argument("--cases", type=int, default=24)
    parser.add_argument("--vectors", action="store_true", help="require a vector loop in every program")
    args = parser.parse_args()
    if args.cases < 1:
        parser.error("positive case count required")
    rows = []
    binaries = {p.name: digest(p) for p in (CLI, ORACLE)}
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        for i in range(args.cases):
            try:
                rows.append(case(args.seed, i, folder, args.vectors))
            except Exception:
                print(f"Reproduce with --seed {args.seed} --cases {i + 1}" + (" --vectors" if args.vectors else ""))
                print((folder / "Generated.Wrela").read_text())
                raise
    if binaries != {p.name: digest(p) for p in (CLI, ORACLE)}:
        raise RuntimeError("compiler changed during generated checks")
    if len({r["source"] for r in rows}) != args.cases or any(r["adapter"] != rows[0]["adapter"] for r in rows):
        raise RuntimeError("duplicate input or inconsistent adapter")
    totals = {k: sum(r[k] for r in rows)
              for k in ("lanes", "simd", "sharedPar", "sharedRawPar", "scheduledSteps")}
    print(json.dumps({"seed": args.seed, "cases": len(rows), "ticks": 6, "vectors": args.vectors,
                      **totals, "adapter": rows[0]["adapter"], "binaries": binaries,
                      "evidence": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()}))


if __name__ == "__main__":
    main()
