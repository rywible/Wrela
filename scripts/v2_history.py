#!/usr/bin/env python3
"""Paired controller proofs and an independent comparison of every private byte."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from v2_matrix import ROOT, fingerprint, run
from v2_seam import checked, checked_pair, require
from v2_sight import MARK, RIGHT, WALL, WORLD, camera, csv, replace_once, scene, slab


def pair(folder, owner):
    def placed(name, z):
        p = scene(folder / f"{name}{owner}.Wrela", "terrain", slab(z, WALL))
        place = f"""    field placed[Agent] : i32 = at({owner}, 256) @world;
    dynamics place @fast (locality: 0, rewind: none) {{
      for a: Agent {{
        shear pos[a] += vec3(to_fix16(placed[a]), 0, 0);
        store placed[a] = 0;
      }}
    }}
    dynamics sense"""
        p.write_text(replace_once(p.read_text(), "dynamics sense", place))
        return p
    return placed("Near", 56), placed("Far", 408)


def prove(a, b, owner, n, stage=None, matched=None):
    args = ("inspect", a, "--stage", "sight", "--against", b, "--shape", "terrain",
            "--witness", csv(MARK), "--camera", camera(RIGHT), "--owner", str(owner), "--ticks", str(n))
    data, ms = checked(*args, code=int(stage is not None))
    require(data["opticsProved"] and data["owners"] == 2 and data["historyRequest"] == [owner, n]
            and data["ledgerTheorem"] == "WrelaVerify.Sight.energy"
            and data["controllerTheorem"] == (None if stage == "controller" else "WrelaVerify.Twin.history")
            and data["proved"] is (stage is None), data)
    fault = data["firstConflict"]
    if stage in ("controller", "owner"):
        require(data["history"] is None and fault == {"stage": stage}, data)
    else:
        h = data["history"]
        k = n if matched is None else matched
        require(h["matched"] == k and h["owner"] == owner and h["requested"] == n
                and h["comparisonTheorem"] == "WrelaVerify.Twin.compare_exact"
                and h["prefixTheorem"] == "WrelaVerify.Twin.exact_prefix"
                and h["privateTheorem"] == "WrelaVerify.Twin.replay", data)
        require(fault == (None if k == n else dict(stage=stage, tick=k+1)), data)
    print(json.dumps(dict(test="history", sources=[a.stem, b.stem], ms=ms, **data)), flush=True)
    return data


def controls(root, a, b, small):
    # Same camera. The left agent has no shield, regardless of owner number.
    prove(a, b, 0, 1, "delivery", 0)
    prove(a, b, 1, 1)
    mind = root / "AgentMindV2.Wrela"
    other = root / "Other.Wrela"
    alt = root / "Learn.Wrela"
    alt.write_text(replace_once(b.read_text(), '"AgentMindV2.Wrela"', '"Other.Wrela"'))
    other.write_text(replace_once(mind.read_text(), "w + change", "w - change"))
    prove(a, alt, 1, 1, "controller")
    if small:
        return
    other.write_text(replace_once(mind.read_text(), "hv4k = 17", "hv4k = 18"))
    prove(a, alt, 1, 1, "controller")
    # Changing locations alone must preserve the paired result.
    other.write_text("// Move all subsequent source spans.\n" + mind.read_text())
    prove(a, alt, 1, 2)
    prove(a, b, 2, 1, "owner")
    late = root / "Late.Wrela"
    late.write_text(replace_once(b.read_text(), "Sense__gate(valid, depth)",
        "Sense__gate(valid, if Sense__cursor[a] == 2 { depth + 1 } else { depth })"))
    prove(a, late, 1, 4, "delivery", 2)
    unplaced = [scene(root / f"Origin{z}.Wrela", "terrain", slab(z, WALL)) for z in (56, 408)]
    prove(*unplaced, 1, 2, "delivery", 0)
    for opts in (("--ticks", "1"), ("--owner", "0"), ("--ticks", "0", "--owner", "0")):
        result, _ = run("inspect", a, "--stage", "sight", "--against", b, "--shape", "terrain",
                        "--witness", csv(MARK), *opts)
        require(result.returncode and "sight replay requires" in result.stderr, result)


def hardware(path, n, expected):
    data, _ = checked("inspect", path, "--stage", "isolation")
    require(data["checked"] and data["privateHistory"] and data["owners"] == 2
            and data["packetFields"] == ["Sense__sensorium"], data)
    fields = data["privateAndIntentFields"]
    require(len(fields) >= 25 and len(fields) == len(set(fields))
            and {"Mind__command", "Mind__associations", "Mind__predicted_sensorium",
                 "Mind__belief", "Mind__filters"} <= set(fields), fields)
    frames, _, report, ms = checked_pair(path, n)
    actual = report["replay"]
    require(actual["sourceHash"] == expected and actual["events"] == 0
            and actual["boundaries"] == n+1 and report["adapter"]["backend"] == "Metal"
            and not report["lawViolation"] and all(report["laws"].values()), report)
    print(json.dumps(dict(test="paired-hardware", world=path.stem, verified=report["verified"],
                          ms=ms, fields=fields, trace=fingerprint(path.with_suffix(".trace")),
                          abi=report["abiHash"], sram=report["sram"]["artifactHash"], **actual)), flush=True)
    return frames, fields


def cell(frames, t, name, i):
    c = frames.columns["field." + name]
    require(c["card"] == 2 and c["seg"] == "state" and c["bytes"] == 2*c["elemBytes"] > 0, c)
    start = c["off"] + i*c["elemBytes"]
    return frames.frames[t][start:start+c["elemBytes"]].tobytes()


def compare(folder, i, n):
    a, b = pair(folder, i)
    j = 1-i
    proof = prove(a, b, i, n)
    prove(a, b, j, n, "delivery", 0)
    x, fields = hardware(a, n, proof["sourceHashes"][0])
    y, other = hardware(b, n, proof["sourceHashes"][1])
    require(fields == other and x.columns == y.columns, other)
    for src, d in ((x, 32), (y, 384)):
        require(src.read(1, "field.pos.x")[i] == 257 and src.read(1, "field.pos.x")[j] == 1,
                "wrong placement")
        require(src.read(1, "field.Mind__range")[i] == 16 and src.read(1, "field.Mind__range")[j] == d,
                "depth did not follow position")
    changed = set()
    hidden = [*fields, "Sense__sensorium", "Body__action", "Body__charge", "Body__heat", "Body__acoustic"]
    for t in range(n+1):
        for f in hidden:
            require(cell(x,t,f,i) == cell(y,t,f,i), (i,t,f))
            if cell(x,t,f,i) != cell(x,0,f,i):
                changed.add(f)
        if t:
            require(cell(x,t,"Mind__previous_packet",i) == cell(x,t,"Sense__sensorium",i),
                    ("stale packet",i,t))
    for f in ("Sense__sensorium", "Mind__predicted_sensorium", "Mind__depth"):
        require(cell(x,1,f,j) != cell(y,1,f,j), ("silent visible control",j,f))
    require({"Mind__command", "Mind__filters", "Mind__predicted_sensorium", "Body__charge",
             "Body__action", "Sense__sensorium"} <= changed, changed)
    print(json.dumps(dict(test="matched-bytes", owner=i, ticks=n, changed=sorted(changed),
                          fields=hidden, bytesPerCommit=sum(len(cell(x,0,f,i)) for f in hidden),
                          positions=[x.read(t,"field.pos.x")[i] for t in range(n+1)])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        shutil.copytree(ROOT / "cartridges/std", root / "std")
        shutil.copyfile(WORLD.with_name("AgentMindV2.Wrela"), root / "AgentMindV2.Wrela")
        controls(root, *pair(root, 1), args.small)
        if not args.small:
            for i in (1,0):
                compare(root, i, 8)


if __name__ == "__main__":
    main()
