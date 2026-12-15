#!/usr/bin/env python3
"""Generate live contrasts, check every commit, then ask Lean for a minimum key."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import v2_evidence as evidence
import v2_witness
from v2_matrix import ROOT, cases, digest, execution_evidence, fingerprint, observations, run
from v2_seam import Trace, checked, require, tape, write

CHECKER = evidence.CHECKER
CART = ROOT / "cartridges"
TRANSFER = "examples/Transfer.Wrela"
SEAM = "examples/Seam.Wrela"
WATER = "bench_v2/phase40_watershed.Wrela"
BODY = ("std/body_21.Wrela", "std/sensorium_24d.Wrela")
EMBODIED = "showcase/EmbodiedWorld.Wrela"
MIND = "showcase/AgentMindV2.Wrela"
REGION = "std/world_regions.Wrela"
WITNESS = "witness/WitnessWorld.Wrela"
DEPS = {"witness": (WITNESS, "std/botany.Wrela", *BODY),
        "transfer": (TRANSFER,), "seam": (SEAM, *BODY), "private": (SEAM, *BODY),
        "watershed": (WATER, REGION), "parir": (), "influence": (SEAM, *BODY),
        "learner": (EMBODIED, MIND, "std/observe.Wrela", "std/physics.Wrela", *BODY)}


# Independent of the generators. Dropping even one mutant must break the gate.
REQUIRED = {
    "witness": ["rain", "dry", "covered", "amnesia", "sealed"],
    "transfer": ["forward", "idle", "backward", "late"],
    "seam": ["after", "before", "decoupled"],
    "private": ["eye0_far", "eye0_near", "eye1_far", "eye1_near"],
    "watershed": ["one", "still", "skip", "forget"],
    "learner": ["learning", "frozen"],
    "influence": ["live_near", "live_far", "low_near", "low_far", "high_near", "high_far"],
    "parir": ["full", "head", "tail", "slow"],
}


def replace(src, old, new):
    require(src.count(old) == 1 and old != new, ("stale mutation", old))
    return src.replace(old, new)


def affected(paths):
    result = set()
    for path in paths:
        jobs = {k for k, files in DEPS.items() if Path(path).resolve() in
                [(CART / f).resolve() for f in files]}
        # Shared code, unknown paths and new dependencies widen to all suites.
        result.update(jobs or DEPS)
    return [k for k in DEPS if k in result]


def solve(payload):
    proc = subprocess.run([CHECKER], text=True, input=json.dumps(payload) + "\n",
                          capture_output=True, check=False, timeout=10)
    if proc.returncode:
        raise ValueError(proc.stderr.strip())
    return json.loads(proc.stdout)


def qualify(exp, probes, contract, readings, ticks, without):
    names = REQUIRED[exp.family]
    expected = ([f"{name}_owner{a}" for name in names for a in (0, 1)]
                if exp.family == "private" else names)
    require(list(exp.runs) == names and [n for n, _, _ in contract] == expected,
            (exp.family, "changed challenge roster"))
    require(without is None or without in probes, ("unknown probe", without))
    available = [j for j, p in enumerate(probes) if p != without]
    payload = dict(probes=probes, ticks=ticks, available=available,
                   contract=[[name, [claim, signals]] for name, claim, signals in contract],
                   readings=readings)
    exp.payload = payload
    key = solve(payload)
    # Earliest prefix that decides the claim using the chosen minimum key.
    for end in range(1, ticks + 1):
        seen = {}
        for _, claim, expected in contract:
            signature = tuple(tuple(expected[probes.index(p)][:end]) for p in key)
            if seen.setdefault(signature, claim) != claim:
                break
        else:
            return key, end
    raise ValueError("invalid observation key")


class Experiment:
    def __init__(self, folder, family, hardware):
        self.folder = folder
        self.hardware = hardware
        self.reference = set()
        self.family = family
        self.runs = {}
        self.payload = None
        (folder / "std").mkdir()
        for name in DEPS[family][1:]:
            shutil.copyfile(CART / name, folder / (Path(name).name if name == MIND else name))

    def execute(self, name, src, laws, ticks, events=(), prove=False):
        require(name not in self.runs, ("duplicate run", name))
        path = self.folder / (name + ".Wrela")
        path.write_text(src)
        if prove:
            proc, _ = run("prove", path, "--v2", "--require-all")
            require(proc.returncode == 0 and "proved=2/2" in proc.stdout, (name, proc.stderr))
        abi, _ = checked("inspect", path, "--stage", "abi")
        test = write(path.with_suffix(".json"), dict(version=1, ticks=ticks, events=events))
        trace = path.with_suffix(".trace")
        mode = "hardware" if self.hardware else "par"
        result, _ = checked("run", path, "--tape", test, "--verify", mode, "--trace-out", trace)
        observations(abi, result, ticks, name)
        require(result["ok"] and result["checkedSteps"] == ticks and result["exactLowering"]
                and set(result["lawMonitor"]) == set(laws) and laws
                and result["replay"]["events"] == len(events), (name, "execution coverage"))
        if self.hardware:
            out = path.with_suffix(".wasm")
            checked("build", path, "--target", "v2", "--out", out)
            hashes = {ext: fingerprint(out.with_suffix("." + ext)) for ext in ("wasm", "wgsl")}
            execution_evidence(result, hashes, result["adapter"], "wordRegions", mode, ticks)
        else:
            require(result["verified"] == ["TypedDecl", "ParIR"] and not result["hardwareExecuted"],
                    (name, "wrong exploration route"))
            if result["referenceKernels"] or result["scheduledParSteps"] != ticks:
                self.reference.add(name)
        isolation = None
        if self.family in ("witness", "seam", "private", "influence", "learner"):
            isolation, _ = checked("inspect", path, "--stage", "isolation")
        ports = v2_witness.footprint(abi, result, isolation)
        if self.family == "witness" and name == "rain":
            v2_witness.check_ports(abi, result)
        frames = Trace(abi, trace.read_bytes())
        require(len(frames.frames) == ticks + 1, (name, "incomplete trace"))
        self.runs[name] = dict(regions=ports, source=digest(path), tape=digest(test), trace=digest(trace),
                               adapter=result.get("adapter"), artifacts=result.get("artifacts"),
                               abiHash=result["abiHash"], verified=result["verified"],
                               referenceKernels=result["referenceKernels"],
                               scheduledParSteps=result["scheduledParSteps"],
                               checkedSteps=result["checkedSteps"], lawMonitor=result["lawMonitor"])
        if self.hardware and self.family == "witness" and name == "rain":
            self.runs[name]["checkpoint"] = v2_witness.checkpoint(path, test, trace, frames.size)
        return frames


def witness(exp, without):
    return v2_witness.exercise(exp, (CART / WITNESS).read_text(), replace, qualify, without)


def moment(xs):
    return sum(i * x for i, x in enumerate(xs))


def transfer(exp, without):
    src = (CART / TRANSFER).read_text()
    flow = "if u < v { 1 }"
    programs = {
        "forward": src,
        "idle": replace(src, flow, "if u < v { 0 }"),
        "backward": replace(src, flow, "if v < u { 1 }"),
        "late": replace(src, flow, "if u < v { if prev age[u] == 0 { 0 } else { 2 } }"),
    }
    contract, readings = [], []
    for name, shifts in [("forward", [1, 2]), ("idle", [0, 0]), ("backward", [-1, -2]),
                         ("late", [0, 2])]:
        contract.append((name, name, [[100, 100], [2000+2*d*d for d in shifts],
                                      [200+4*d for d in shifts]]))
        f = exp.execute(name, programs[name], ["closed", "dye_closed"], 2, prove=True)
        for t, d in enumerate([0, *shifts]):
            f.field(t, "heat", [20-d, 20, 20, 20, 20+d])
            f.field(t, "dye", [10+2*t, 10, 10, 10, 10-2*t])
            f.field(t, "age", [t]*5)
        heat = [f.read(t, "field.heat") for t in (1, 2)]
        readings.append([name, [[sum(xs) for xs in heat], [sum(x*x for x in xs) for xs in heat],
                                [moment(xs) for xs in heat]]])
    return qualify(exp, ["total", "variation", "moment"], contract, readings, 2, without)


def seam_run(exp, name, src, sign=1, owner=0):
    events = tape()["events"][:4]
    if sign < 0:
        events[0]["bytes"], events[2]["bytes"] = events[2]["bytes"], events[0]["bytes"]
    f = exp.execute(name, src, ["closed", "paid", "sight"], 2, events)
    f.field(0, "stock", [int(i == 30) for i in range(35)])
    for t in (1, 2):
        f.field(t, "stock", [int(i == (32 if t == 1 else 30)) for i in range(35)])
        f.field(t, "entering", [int(i == (30 if t == 1 else 32)) for i in range(35)])
        f.field(t, "offset", [4*sign if t == 1 else 0])
        f.field(t, "detections", [t if a == owner else 0 for a in range(2)])
        f.field(t, "Body__heat", [t, t])
        f.field(t, "Body__charge", [48-t, 48-t])
    return f


def seam(exp, without):
    src = (CART / SEAM).read_text()
    stock = "stock[target[a]]"
    programs = {"after": src, "before": replace(src, stock, "entering[target[a]]"),
                "decoupled": replace(src, stock, "0")}
    contract, readings = [], []
    for name, depth, intent in [("after", [76, 64], [12, 13]), ("before", [68, 72], [13, 12]),
                                ("decoupled", [68, 64], [13, 13])]:
        contract.append((name, name, [[32, 30], [1, 2], intent]))
        f = seam_run(exp, name, programs[name])
        for t in (1, 2):
            f.field(t, "range", [depth[t-1], -1])
            f.field(t, "Body__action", [intent[t-1], 0])
        readings.append([name, [[moment(f.read(t, "field.stock")) for t in (1, 2)],
                                [sum(f.read(t, "field.detections")) for t in (1, 2)],
                                [f.read(t, "field.intent")[0] for t in (1, 2)]]])
    return qualify(exp, ["sink", "total", "intent"], contract, readings, 2, without)


def private(exp, without):
    src = (CART / SEAM).read_text()
    swapped = replace(src, "at(1, 256)", "at(0, 256)")
    contract, readings = [], []
    for owner in (0, 1):
        previous = {}
        for sign, label, intent in [(1, "far", [12, 13]), (-1, "near", [13, 13])]:
            name = f"eye{owner}_{label}"
            f = seam_run(exp, name, swapped if owner else src, sign, owner)
            for a in (0, 1):
                visible = a == owner
                tag = f"{name}_owner{a}"
                contract.append((tag, label if visible else "shielded",
                                 [[1, 2], intent] if visible else [[0, 0], [0, 0]]))
                def lane(field):
                    return [f.read(t, "field." + field)[a] for t in (1, 2)]
                owned = [lane("detections"), lane("intent")]
                packets = [f.read(t, "field.Sense__sensorium")[24*a:24*(a+1)] for t in (1, 2)]
                require([p[8] for p in packets] == ([72+4*sign, 64] if visible else [0, 0]),
                        (tag, "delivery"))
                if sign < 0:
                    old_packets, old_owned = previous[a]
                    require((old_packets != packets) == visible and (old_owned != owned) == visible,
                            (tag, "private contrast"))
                previous[a] = packets, owned
                readings.append([tag, owned])
    return qualify(exp, ["detections", "intent"], contract, readings, 2, without)


def influence(exp, without):
    """Change only displacement. Then hold the delivered depth fixed in both directions."""
    src = (CART / SEAM).read_text()
    gate = "Sense__gate(valid, hit)"
    programs = {"live": src,
                "low": replace(src, gate, "Sense__gate(valid, 68)"),
                "high": replace(src, gate, "Sense__gate(valid, 76)")}
    contract, readings = [], []
    shield = None
    for setting, program in programs.items():
        for i, (physical, depth) in enumerate([("near", 68), ("far", 76)]):
            # Only the displacement event, no pending relay on this tick.
            event = dict(tape()["events"][2 if i == 0 else 0], at=0)
            name = f"{setting}_{physical}"
            f = exp.execute(name, program, ["closed", "paid", "sight"], 1, [event])
            delivered = depth if setting == "live" else 68 if setting == "low" else 76
            action = 13 if delivered == 68 else 12
            f.field(0, "stock", [int(j == 30) for j in range(35)])
            f.field(1, "stock", [int(j == 32) for j in range(35)])
            f.field(1, "offset", [-4 if i == 0 else 4])
            f.field(1, "range", [depth, -1])
            f.field(1, "Body__heat", [1, 1])
            f.field(1, "Body__charge", [47, 47])
            f.field(1, "detections", [1, 0])
            f.field(1, "intent", [action, 0])
            f.field(1, "Body__action", [action, 0])
            f.field(1, "Body__gaze", [-1 if action == 13 else 1, 0])
            packet = f.read(1, "field.Sense__sensorium")
            require(len(packet) == 48 and packet[8] == delivered and packet[32] == 0,
                    (name, "wrong delivery"))
            if shield is None:
                shield = packet[24:]
            require(packet[24:] == shield, (name, "shielded owner's packet changed"))
            contract.append((name, str(action), [[depth], [1], [action]]))
            readings.append([name, [[f.read(1, "field." + col)[0]]
                                    for col in ("range", "Body__heat", "Body__action")]])
    return qualify(exp, ["range", "heat", "action"], contract, readings, 1, without)


def learner(exp, without):
    """Follow the existing private-predictor intervention into the physical body."""
    src = (CART / EMBODIED).read_text()
    frozen = replace(src, "Mind__learn(Mind__filters[a], prediction, sample)", "Mind__filters[a]")
    laws = [field + "_closed" for field in ("heat", "light", "sound", "scent", "body_energy")]
    contract, readings, traces = [], [], []
    for name, program, direction in [("learning", src, 1), ("frozen", frozen, -1)]:
        f = exp.execute(name, program, laws, 3)
        traces.append(f)
        f.field(0, "Mind__filters", [0]*48)
        pitch = [0, 0, direction*32]
        for t, command in enumerate([1, 4, 12 if direction == 1 else 13], 1):
            f.field(t, "Mind__command", [command]*2)
            f.field(t, "Body__action", [command]*2)
            f.field(t, "Body__pitch", [pitch[t-1]]*2)
            f.field(t, "Body__heat", [[2, 5, 6][t-1]]*2)
            require(any(f.read(t, "field.Mind__filters")) == (direction == 1),
                    (name, t, "unexpected filter activation"))
        contract.append((name, name, [[2, 5, 6], pitch]))
        readings.append([name, [[f.read(t, "field.Body__" + c)[0] for t in range(1, 4)]
                                for c in ("heat", "pitch")]])
    a, b = traces
    require(a.frames[0] == b.frames[0], "learning changed initial state")
    for t in (1, 2, 3):
        b.field(t, "Sense__sensorium", a.read(t, "field.Sense__sensorium"))
        if t <= 2:
            for port in ("command", "force", "aperture", "tilt", "distance", "voice"):
                b.field(t, "Mind__" + port, a.read(t, "field.Mind__" + port))
            x, y = (f.read(t, "field.Mind__optical_loss") for f in traces)
            require(len(x) == len(y) == 2 and all((u != v) == (t == 2) for u, v in zip(x, y)),
                    (t, "unexpected prediction error timing"))
    return qualify(exp, ["heat", "pitch"], contract, readings, 3, without)


def water_slice():
    # Preserve the chart's actual transport statements. Isolate climate inputs
    # and use an odd pulse at a corner so that carry and direction both matter.
    src = (CART / WATER).read_text()
    def section(start, end):
        require(src.count(start) == src.count(end) == 1, ("watershed changed", start, end))
        return src[src.index(start):src.index(end)]
    offer = section("      let drift = Hydro__advect_due", "      store water[c] = wet;")
    circulate = section("  dynamics circulate @deep", "  dynamics propose @deep")
    return """import "std/world_regions.Wrela" as Hydro;
world WaterContrast {
  index Cell = grid2d(8,8);
  clock deep = @1x;
  field vapour[Cell] : i32 = at(7, 13) @world;
  field air_credit[Cell] : i32 = 0 @world;
  field airborne[Cell] : i32 = 0 @world;
  field local_air[Cell] : i32 = 0 @world;
  dynamics drift_air @deep (locality: 0, rewind: none) {
    for c: Cell {
      let remaining = vapour[c];
""" + offer + """    }
  }
""" + replace(circulate, "to_i32(c),64", "to_i32(c),8") + """
  law closed { reduce(+, 0, for c: Cell => vapour[c]) == 13; }
}
"""


def watershed(exp, without):
    src = water_slice()
    upstream = "Hydro__upwind(to_i32(c),8)"
    programs = {"one": src, "still": replace(src, upstream, "to_i32(c)"),
                "skip": replace(src, upstream, "Hydro__upwind(" + upstream + ",8)"),
                "forget": replace(src, "{ credit }", "{ 0 }")}
    # First pulse goes south at the NE corner. At tick two the donor
    # has seven units and one carried half, hence four departures.
    contract, readings = [], []
    for name, profiles in [
        ("one", [{7: 7, 15: 6}, {7: 3, 15: 7, 23: 3}]),
        ("still", [{7: 13}, {7: 13}]),
        ("skip", [{7: 7, 23: 6}, {7: 3, 23: 7, 39: 3}]),
        ("forget", [{7: 7, 15: 6}, {7: 4, 15: 6, 23: 3}]),
    ]:
        contract.append((name, name, [[13, 13], [sum(i*x for i, x in p.items()) for p in profiles]]))
        f = exp.execute(name, programs[name], ["closed"], 2)
        for t, p in enumerate([{7: 13}, *profiles]):
            f.field(t, "vapour", [p.get(i, 0) for i in range(64)])
        f.field(1, "airborne", [6 if i == 7 else 0 for i in range(64)])
        f.field(1, "air_credit", [int(i == 7 and name != "forget") for i in range(64)])
        xs = [f.read(t, "field.vapour") for t in (1, 2)]
        readings.append([name, [[sum(v) for v in xs], [moment(v) for v in xs]]])
    return qualify(exp, ["inventory", "moment"], contract, readings, 2, without)


def parir(exp, without):
    # Extend the matrix's real boundary fixture. Require both ends to
    # separate a truncated final workgroup from a lost first lane.
    src = next(p for p in cases(exp.folder) if p.stem == "Boundary4097").read_text().rstrip()
    require(src.endswith("}"), "Boundary4097 changed")
    src = src[:-1] + """
  law bounded { reduce(+, 0, for i: I => if x[i] < 1 || x[i] > 7 { 1 } else { 0 }) == 0; }
}"""
    def drop(i):
        return replace(src, "+= 3;", f"+= if to_i32(i) == {i} {{ 0 }} else {{ 3 }};")
    programs = {"full": src, "head": drop(0), "tail": drop(4096),
                "slow": replace(src, "@1x", "@4x")}
    contract, readings = [], []
    for name, head, tail in [("full", [4, 7], [4, 7]), ("head", [1, 1], [4, 7]),
                             ("tail", [4, 7], [1, 1]), ("slow", [4, 4], [4, 4])]:
        contract.append((name, name, [head, tail]))
        f = exp.execute(name, programs[name], ["bounded"], 2)
        f.field(0, "x", [1]*4097)
        for t in (1, 2):
            middle = 4 if name == "slow" else 1+3*t
            f.field(t, "x", [head[t-1]] + [middle]*4095 + [tail[t-1]])
        readings.append([name, [[f.read(t, "field.x")[i] for t in (1, 2)] for i in (0, 4096)]])
    return qualify(exp, ["first", "last"], contract, readings, 2, without)


SUITES = {f.__name__: f for f in (witness, transfer, seam, private, watershed, parir, influence, learner)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--case", choices=SUITES)
    mode.add_argument("--changed", nargs="+", type=Path, help="select by changed paths")
    mode.add_argument("--status", type=Path, help="check local dependency drift without execution")
    mode.add_argument("--replay", type=Path, help="rebuild and compare fresh measurements")
    parser.add_argument("--hardware", action="store_true", help="require independent Metal execution")
    parser.add_argument("--without", help="remove a probe from one case and expose collisions")
    parser.add_argument("--challenge", action="store_true", help="require negative verifier controls")
    parser.add_argument("--report", type=Path, help="record inputs and challenges in a new file")
    args = parser.parse_args()
    if args.report and args.report.exists():
        parser.error("use a new report path")
    if args.without and (not args.case or args.report):
        parser.error("--without requires --case and cannot issue evidence")
    if args.status and (args.report or args.challenge):
        parser.error("--status only compares dependencies")
    require(set(SUITES) == set(DEPS) == set(REQUIRED), "missing suite registration")
    old = None
    if args.replay or args.status:
        old = evidence.read(args.replay or args.status, REQUIRED)
        require(not args.hardware or old["hardware"], "exploration cannot supply hardware evidence")
        args.hardware = old["hardware"]
        jobs = list(old["families"])
    else:
        jobs = affected(args.changed) if args.changed else [args.case] if args.case else list(SUITES)
    require(jobs, "no trials selected")
    if args.report or args.replay:
        before = evidence.source_pin()
        evidence.build()
        require(before == evidence.source_pin(), "source changed during build")
    pins = evidence.inputs(jobs, DEPS) if old or args.report else None
    if old:
        drift = evidence.changes(old["inputs"], pins)
        for family, changed in drift.items():
            status = "stale " + ", ".join(changed[:6]) if changed else "inputs unchanged"
            print(f"{family}: {status}")
        require(not any(drift.values()), "stale evidence, rerun affected families")
        if args.status:
            print("Local dependency comparison only. Use --replay to verify execution.")
            return
    record = {}
    witnesses = evidence.witnesses(jobs) if pins else {}
    for family in jobs:
        start = time.perf_counter()
        with tempfile.TemporaryDirectory() as d:
            exp = Experiment(Path(d), family, args.hardware)
            try:
                key, end = SUITES[family](exp, args.without)
                require(exp.payload is not None, "missing certificate")
                faults = (evidence.challenge(exp.payload, key, solve)
                          if args.challenge or pins or args.hardware else [])
            except (AssertionError, RuntimeError, ValueError) as err:
                raise SystemExit(f"{family}: {err}") from err
            route = "hardware" if args.hardware else f"exploration ({len(exp.reference)} reference runs)"
            record[family] = dict(runs=exp.runs, trial=exp.payload, minimum=key, firstTick=end,
                                  challenges=faults, leanWitness=witnesses.get(family))
            print(f"{family}: {len(exp.runs)} runs, {route}, minimum {key}, first decisive tick {end}, "
                  f"{len(faults)} faults rejected, {(time.perf_counter()-start)*1000:.0f} ms", flush=True)

    if pins:
        require(evidence.inputs(jobs, DEPS) == pins, "dependencies changed during experiment")
    if args.replay:
        evidence.compare(old["families"], record)
        print("Fresh executions, trials and challenges matched.")
    if args.report:
        evidence.save(args.report, args.hardware, pins, record)


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, KeyError, OSError, ValueError, subprocess.SubprocessError) as err:
        raise SystemExit(f"Evidence unavailable: {err}") from err
