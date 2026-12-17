#!/usr/bin/env python3
"""Exercise save-to-verdict latency and invalidation with a live CLI and worker."""
import argparse
import json
import math
import os
from pathlib import Path
import select
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "target/debug/wrela"
TRANSFER = (ROOT / "cartridges/examples/Transfer.Wrela").read_text()


def require(predicate, detail):
    if not predicate:
        raise RuntimeError(detail)


def save(path, source):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(source)
    os.replace(tmp, path)


def source_hash(source):
    value = 14695981039346656037
    for byte in source.encode():
        value = ((value ^ byte) * 1099511628211) & 0xffffffffffffffff
    return f"{value:016x}"


def quantiles(xs):
    xs = sorted(xs)
    return {name: round(xs[math.ceil(len(xs) * q) - 1], 3)
            for name, q in [("p50", .5), ("p95", .95), ("max", 1)]}


def test(folder, mode, samples):
    path = folder / "Main.Wrela"
    save(path, TRANSFER)
    process = subprocess.Popen([CLI, "watch", path, "--verify", mode], cwd=ROOT,
                               stdout=subprocess.PIPE, bufsize=0)
    generation = superseded = 0

    def verdict():
        nonlocal generation, superseded
        deadline = time.monotonic() + 15
        while True:
            remaining = deadline - time.monotonic()
            require(remaining > 0 and select.select([process.stdout], [], [], remaining)[0],
                    "timed out waiting for verdict")
            event = json.loads(process.stdout.readline())
            generation += 1
            require(event["generation"] == generation, event)
            if not event.get("superseded"):
                return event
            superseded += 1

    def passed(event, variation=2008):
        require(event["ok"], event)
        r = event["result"]
        require(r["checkedSteps"] == 2 and r["probes"]["variation"] == variation, r)
        require(all(r["lawMonitor"][law] == {"samples": 2, "firstFailedStep": None}
                    for law in ("closed", "dye_closed")), r)
        if mode == "hardware":
            require(r["hardwareExecuted"] and r["adapter"]["name"] in r["verified"], r)

    try:
        initial = verdict()
        passed(initial)
        require(initial["entryHash"] == source_hash(TRANSFER), initial)
        timings = {}
        phases = {}
        for label, source in [
            ("field", TRANSFER.replace("shear age", "shear typo")),
            ("law", TRANSFER.replace("== 100;", "== 99;")),
            ("pass", TRANSFER),
        ]:
            times = []
            parts = {}
            for i in range(samples + 5):
                edit = source + f"\n// {i}\n"
                start = time.perf_counter_ns()
                save(path, edit)
                written = time.perf_counter_ns()
                event = verdict()
                elapsed = (time.perf_counter_ns() - start) / 1e6
                require(event["entryHash"] == source_hash(edit) and event["worker"] == initial["worker"], event)
                if label == "field":
                    require(not event["ok"] and "E3002" in event["error"], event)
                elif label == "law":
                    require(not event["ok"], event)
                    laws = event["result"]["lawMonitor"]
                    require(laws["closed"]["firstFailedStep"] == 1 and
                            laws["dye_closed"]["firstFailedStep"] is None, event)
                else:
                    passed(event)
                if i >= 5:
                    times.append(elapsed)
                    write = (written - start) / 1e6
                    link = event["linkUs"] / 1000
                    elapsed_in_cli = event["elapsedUs"] / 1000
                    values = {"save": write, "detectQueueAndDelivery": elapsed - write - elapsed_in_cli,
                              "link": link}
                    if "readyUs" in event:
                        ready = event["readyUs"] / 1000
                        values.update(setup=ready-link, compareAndReadback=elapsed_in_cli-ready)
                    else:
                        values["verdictAfterLink"] = elapsed_in_cli-link
                    for key, value in values.items():
                        parts.setdefault(key, []).append(value)
            timings[label] = quantiles(times)
            phases[label] = {k: quantiles(xs) for k, xs in parts.items()}
        if mode == "par":
            # Resolve an import that did not exist, then change just that module.
            dep = folder / "Steps.Wrela"
            save(path, 'import "Steps.Wrela" as Steps;\n' +
                 TRANSFER.replace("u < v { 1 }", "u < v { Steps__amount(1) }"))
            missing = verdict()
            require(not missing["ok"] and "Steps.Wrela" in missing["error"], missing)
            for token, code in [("@", "E1002"), ("missing_input", "E3002")]:
                bad = "module Steps {\n  step amount(x: i32) -> i32 { " + token + " * 2 }\n}"
                save(dep, bad)
                failed = verdict()
                require(not failed["ok"], failed)
                diag = failed["diagnostic"]
                require(diag["code"] == code and diag["source"] == dep.name
                        and Path(diag["sourcePath"]).samefile(dep)
                        and bad[diag["byteStart"]:diag["byteEnd"]] == token, failed)
                replay = subprocess.run([CLI, "check", path], cwd=ROOT, text=True, capture_output=True)
                require(replay.returncode != 0 and f"{dep.name}:2:" in replay.stderr and
                        bad.splitlines()[1] in replay.stderr, replay)
            for factor in (1, 2, 1):
                save(dep, "module Steps { step amount(x: i32) -> i32 { x * " + str(factor) + " } }")
                passed(verdict(), 2000 + 8 * factor**2)
        # Coalescing saves is allowed. The quiet final revision must be evaluated.
        before = generation
        for i in range(20):
            save(path, TRANSFER.replace("u < v { 1 }", "u < v { 3 }") + f"\n// burst {i}\n")
        final = TRANSFER + "\n// quiet revision\n"
        start = time.perf_counter_ns()
        save(path, final)
        event = verdict()
        final_ms = (time.perf_counter_ns() - start) / 1e6
        passed(event)
        require(event["entryHash"] == source_hash(final), ("stale burst", event))
        print(json.dumps({"mode": mode, "samples": samples, "ms": timings,
                          "generations": generation, "superseded": superseded,
                          "burstCoalesced": 21-(generation-before), "burstFinalMs": round(final_ms, 3),
                          "phaseMs": phases}), flush=True)
        # Time gates require a distribution. Small smoke runs check correctness.
        if samples >= 30:
            for label, values in timings.items():
                budget = 50 if label == "field" else 100 if mode == "par" else 500
                require(values["p95"] <= budget, (mode, label, values, budget))
    finally:
        process.terminate()
        process.wait(timeout=5)


def paired_edits(folder, mode, samples, case):
    """Alternate a single semantic mutation and the restored two-tick path."""
    fixtures = ROOT / ("crates/wrela-cli/tests/fixtures/lowering" if case == "Nested" else "cartridges/examples")
    if case == "Forecast":
        fixtures = ROOT / "cartridges/showcase"
    if case == "Payment":
        from v2_payment import BODY, CHEAP, TARIFF, THEOREM, STATEMENT, fixture
        entry = fixture(small=True)
        save(folder.parent / "std" / BODY.name, BODY.read_text())
    else:
        entry = (fixtures / f"{case}.Wrela").read_text()
    original = entry
    path = folder / f"{case}.Wrela"
    changed = path
    cmd = [CLI, "watch", path, "--verify", mode]
    if case == "Forecast":
        changed = folder / "AgentMindV2.Wrela"
        original = (fixtures / changed.name).read_text()
        broken = original.replace("w + change", "w - change")
        labels = ("reverseUpdate", "restored")
        save(changed, original)
    elif case == "Payment":
        broken = original.replace(TARIFF, CHEAP)
        labels = ("discount", "restored")
        cmd.extend(["--require-payment", "--require-integer", "energy_closed"])
    elif case == "Settlement":
        from v2_settlement import BODY
        changed = folder.parent / "std" / BODY.name
        original = BODY.read_text()
        broken = original.replace("request <= 20", "request <= 21")
        labels = ("unapproved", "restored")
        cmd.extend(["--require-settlement", "--require-integer", "energy_closed"])
        save(changed, original)
    elif case == "Nested":
        changed = folder / "Formula.Wrela"
        original = (fixtures / changed.name).read_text()
        # Signed word division now lowers. Keep a nested division with a
        # valid source type that the shared backends still reject.
        broken = original.replace("x + 2", "to_i32(to_fix16(x) / to_fix16(2))")
        labels = ("unsupported", "restored")
        save(changed, original)
    elif case == "Packet":
        broken = original.replace("store command[a] = signal[a];", "store command[a] = 11 - signal[a];")
        labels = ("wrongPacket", "restored")
    elif case == "SensorPacket":
        broken = original.replace("lane24(retained[a], 1)", "lane24(retained[a], 2)")
        labels = ("wrongHalf", "restored")
    elif case == "Memory":
        broken = original.replace("ht8_put(bank, k, v)", "ht8_put(bank, k, v + 1)")
        labels = ("corruptValue", "restored")
    elif case == "Phasor":
        broken = original.replace("let y = phasor_im", "let y = phasor_re")
        labels = ("realAsImaginary", "restored")
    elif case == "Rank":
        broken = original.replace("pack8_i32(3, 7", "pack8_i32(9, 7")
        labels = ("outrank", "restored")
    elif case == "Fovea":
        broken = original.replace("2 - spacing[a]", "1")
        labels = ("wrongZoom", "restored")
    elif case == "Ledger":
        broken = original.replace("heat[a] + paid;", "heat[a] + paid + 1;")
        labels = ("extraCredit", "restored")
    elif case == "Conduction":
        changed = folder / "std/physics.Wrela"
        changed.parent.mkdir()
        original = (ROOT / "cartridges/std/physics.Wrela").read_text()
        require(original.count(">> 5") == 2, "missing conduction shift")
        broken = original.replace(">> 5", ">> 4")
        labels = ("overdraft", "restored")
        save(changed, original)
    elif case == "Audibility":
        broken = original.replace("move(32, 8, 0)", "move(32, 0, 0)")
        labels = ("occluded", "restored")
    elif case == "Receiver":
        broken = original.replace("to_i32(a) + 2", "2")
        labels = ("redirected", "restored")
    elif case == "Cohort":
        broken = original.replace("= 47;", "= at(0, 47);")
        labels = ("unequal", "equal")
    else:
        raise ValueError(case)
    require(original != broken, f"missing mutation site in {case}")
    if case in ("Conduction", "Ledger") and mode == "proof":
        cmd.extend(["--require-integer", "closed"])
    save(path, entry)
    t0 = time.perf_counter_ns()
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, bufsize=0)
    try:
        def read():
            require(select.select([proc.stdout], [], [], 5)[0], f"missing {case} verdict")
            return json.loads(proc.stdout.readline())

        initial = read()
        first = (time.perf_counter_ns() - t0) / 1e6
        require(initial["ok"] and initial["entryHash"] == source_hash(entry), initial)
        last_linked = initial["linkedHash"]
        times = {label: [] for label in labels}
        generation = 1
        warmups = 5 if samples >= 30 else 0
        for i in range(samples + warmups):
            for source, name in zip((broken, original), labels):
                restored = name == labels[1]
                generation += 1
                edit = source + f"\n// sample {i}\n"
                start = time.perf_counter_ns()
                save(changed, edit)
                ev = read()
                elapsed = (time.perf_counter_ns()-start) / 1e6
                expected = restored or (case == "Conduction" and mode != "proof")
                require(ev["entryHash"] == source_hash(edit if changed == path else entry)
                        and ev["generation"] == generation and ev["worker"] == initial["worker"]
                        and ev["ok"] == expected and ev["linkedHash"] != last_linked, ev)
                last_linked = ev["linkedHash"]
                if case == "Nested" and not restored:
                    d = ev["diagnostic"]
                    require("result" not in ev and d["code"] == "E9110" and d["dynamics"] == "twist"
                            and d["kernel"] == "seqKernel" and d["node"] == "binop" and d["operation"] == "/"
                            and d["mode"] == "fix16.8" and d["type"] == "fix16" and d["sourceKind"] == "original"
                            and Path(d["sourcePath"]) == changed.resolve()
                            and edit.encode()[d["byteStart"]:d["byteEnd"]] == b"to_fix16(x) / to_fix16(2)", ev)
                    if i >= warmups:
                        times[name].append(elapsed)
                    continue
                r = ev["result"]
                if case == "Payment":
                    guard = r["settlement"]
                    law, = r["laws"]
                    require(mode == "proof" and ev["ticks"] is None and r["missingIntegerProofs"] == []
                            and law["integerConservation"] and law["proved"] and guard["owners"] == 4
                            and guard["proved"] and not r["missingSettlementProof"]
                            and r["missingPaymentProof"] == (not restored) and guard["paid"] == restored
                            and guard["payment"] == (THEOREM if restored else None)
                            and guard["statement"] == (STATEMENT if restored else None)
                            and (guard["paymentReason"] is None) == restored, r)
                elif case == "Settlement":
                    guard = r["settlement"]
                    law, = r["laws"]
                    require(mode == "proof" and ev["ticks"] is None
                            and r["missingIntegerProofs"] == []
                            and law["name"] == "energy_closed" and law["integerConservation"]
                            and law["proved"] and guard["owners"] == 25
                            and r["missingSettlementProof"] == (not restored)
                            and guard["proved"] == restored
                            and guard["theorem"] == ("WrelaVerify.Floor.settled_action" if restored else None)
                            and guard["bound"] == ("WrelaVerify.Floor.admissible" if restored else None)
                            and guard["reason"] == (None if restored else "unrecognized approval predicate"), r)
                elif mode == "proof" and case in ("Conduction", "Ledger"):
                    require(ev["ticks"] is None and len(r["laws"]) == 1, ev)
                    law = r["laws"][0]
                    require(law["name"] == "closed" and law["integerConservation"] == restored
                            and law["proved"] == (case == "Conduction" or restored)
                            and r["missingIntegerProofs"] == ([] if restored else ["closed"]), r)
                    if case == "Conduction":
                        require(law["modularTransferComponent"], r)
                elif mode == "proof":
                    require(len(r["laws"]) == 1 and r["laws"][0]["name"] == "shared" and
                            r["laws"][0]["proved"] == restored, r)
                else:
                    require(r["checkedSteps"] == r["elapsedSteps"] == 2, r)
                    if case == "Conduction":
                        require(r["probes"]["center"] == (62 if restored else 504)
                                and r["laws"]["closed"] is True and r["lawMonitor"]["closed"] ==
                                {"samples": 2, "firstFailedStep": None}, r)
                    elif case == "Ledger":
                        require(r["probes"]["waste"] == (8 if restored else 14)
                                and r["laws"]["closed"] == restored and r["lawMonitor"]["closed"] ==
                                {"samples": 2, "firstFailedStep": None if restored else 1}, r)
                    elif case in ("SensorPacket", "Audibility", "Fovea"):
                        probe, value, law = {
                            "SensorPacket": ("sent", 1, "single"),
                            "Audibility": ("pressure_sum", 23, "received"),
                            "Fovea": ("edge", 72, "contrast"),
                        }[case]
                        require(r["probes"][probe] == (value if restored else 0)
                                and r["laws"][law] == restored and r["lawMonitor"][law] ==
                                {"samples": 2, "firstFailedStep": None if restored else 1}, r)
                    elif case in ("Memory", "Phasor"):
                        law, probes = {
                            "Memory": ("no_eviction", {"retrieved": 0, "availability": 0,
                                                        "written": -1 if restored else 1}),
                            "Phasor": ("extreme", {"mix": -55843 if restored else -30811}),
                        }[case]
                        # Only the complex input at tick one has the extreme
                        # numerator. The endpoint recovers even with the fault.
                        endpoint = restored or case == "Phasor"
                        require(r["probes"] == probes and r["laws"] == {law: endpoint}
                                and r["endpointViolation"] == (not endpoint)
                                and r["lawViolation"] == (not restored)
                                and r["lawMonitor"] == {law: {
                                    "samples": 2, "firstFailedStep": None if restored else 1}}, r)
                    elif case == "Rank":
                        require(r["probes"] == {"routed": 56 if restored else 47,
                                                "selected_sum": 8 if restored else 7}
                                and r["laws"]["routing"] == restored and r["lawMonitor"]["routing"] ==
                                {"samples": 2, "firstFailedStep": None if restored else 1}, r)
                    elif case == "Forecast":
                        require(r["probes"]["predicted_dc"] == (335 if restored else 176)
                                and r["probes"]["optical_loss"] == 954796
                                and r["lawMonitor"]["learned"] == {
                                    "samples": 2, "firstFailedStep": None if restored else 2}, r)
                    elif case == "Nested":
                        require("diagnostic" not in ev and r["probes"]["total"] == 525
                                and r["hardwareExecuted"] and r["adapter"]["name"] in r["verified"], ev)
                    elif case == "Receiver":
                        require(r["probes"]["sent"] == (17 if restored else 34)
                                and r["laws"]["distinct"] == restored and r["lawMonitor"] == {
                                    "conserved": {"samples": 2, "firstFailedStep": None},
                                    "distinct": {"samples": 2, "firstFailedStep": None if restored else 1}
                                }, r)
                    elif case == "Packet":
                        require(r["probes"]["sent"] == (6 if restored else 16)
                                and r["laws"]["bounded"] == restored and r["lawMonitor"]["bounded"] ==
                                {"samples": 2, "firstFailedStep": None if restored else 1}, r)
                    else:
                        require(r["laws"]["shared"] is True and r["lawMonitor"]["shared"] ==
                                {"samples": 1, "firstFailedStep": None if restored else 1}, r)
                    if mode == "tiled":
                        require(r["hardwareExecuted"] is True and r["adapter"]["name"] in r["verified"]
                                and len(set(r["verified"])) == 6 and r["scheduledParSteps"] == 2
                                and r["sram"]["boundariesCompared"] == 2, r)
                if i >= warmups:
                    times[name].append(elapsed)
        timings = {k: quantiles(xs) for k, xs in times.items()}
        print(json.dumps({"case": case, "mode": mode, "samples": samples, "ms": timings,
                          "generations": generation, "firstMs": round(first, 3)}), flush=True)
        if samples >= 30:
            for name, row in timings.items():
                budget = 50 if name in ("unsupported", "unapproved", "discount") else (500 if mode in ("hardware", "tiled") else 100)
                require(row["p95"] <= budget, (name, row, budget))
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def sight_edits(folder, samples):
    from v2_sight import WALL, scene, slab
    left = scene(folder / "Near.Wrela", "wall", slab(56, WALL))
    right = scene(folder / "Far.Wrela", "wall", slab(408, WALL))
    targets = [left, right]
    initial = [path.read_text() for path in targets]
    start = time.perf_counter_ns()
    proc = subprocess.Popen([CLI, "watch", left, "--verify", "sight", "--events",
                             "--against", right, "--shape", "wall", "--camera", "257,0,1025",
                             "--witness", "128,0,56"], stdout=subprocess.PIPE, bufsize=0)
    try:
        generation = 0
        worker = None
        dropped = 0

        def read():
            require(select.select([proc.stdout], [], [], 5)[0], "sight verdict timed out")
            return json.loads(proc.stdout.readline())

        def verdict(sources, depths):
            nonlocal generation, worker, dropped
            while True:
                generation += 1
                pending = read()
                require(pending["generation"] == generation, pending)
                ev = read() if pending.get("pending") == "sight" else pending
                require(ev["generation"] == generation, ev)
                if ev.get("superseded"):
                    dropped += 1
                    continue
                if worker is None:
                    worker = ev["worker"]
                pair = [source_hash(x) for x in sources]
                require(pending.get("pending") == "sight"
                        and pending["linkedHash"] == ev["linkedHash"] == pair[0]
                        and pending["againstHash"] == ev["againstHash"] == pair[1]
                        and ev["worker"] == worker and ev["ticks"] is None
                        and ev["entryHash"] == pair[0]
                        and {Path(p) for p in ev["dependencies"]} == set(targets), ev)
                r = ev["result"]
                require([f"{x:016x}" for x in r["sourceHashes"]] == pair
                        and r["centralDepths"] == depths and ev["ok"] == r["proved"]
                        and r["proved"] == (depths[0] == depths[1]), r)
                if not ev["ok"]:
                    require(r["firstConflict"]["stage"] == "central depth", r)
                return ev

        current = initial.copy()
        verdict(current, [15, 15])
        launch = (time.perf_counter_ns()-start)/1e6
        warmups = 5 if samples >= 30 else 0
        timings = {"leftFault": [], "leftRestored": [], "rightFault": [], "rightRestored": []}
        for k in range(samples+warmups):
            for i, label in enumerate(("left", "right")):
                for ok in (False, True):
                    key = label + ("Restored" if ok else "Fault")
                    src = initial[i] if ok else initial[i].replace(WALL, WALL.replace("256, 0, 24", "-256, 0, 24"))
                    current[i] = src + f"\n// {k}\n"
                    depths = [15, 15]
                    if not ok:
                        depths[i] = [31, 383][i]
                    start = time.perf_counter_ns()
                    save(targets[i], current[i])
                    verdict(current, depths)
                    ms = (time.perf_counter_ns()-start)/1e6
                    if k >= warmups:
                        timings[key].append(ms)
        # Coalesce a burst across both inputs and demand both final hashes.
        old = generation
        for k in range(20):
            save(targets[k % 2], initial[k % 2] + f"\n// burst {k}\n")
        current = [s + "\n// settled\n" for s in initial]
        start = time.perf_counter_ns()
        for path, src in zip(targets, current):
            save(path, src)
        verdict(current, [15, 15])
        quiet = (time.perf_counter_ns()-start)/1e6
        rows = {k: quantiles(v) for k,v in timings.items()}
        print(json.dumps(dict(case="Sight", mode="proof", samples=samples, ms=rows, firstMs=round(launch,3),
                              generations=generation, burstCoalesced=22-(generation-old),
                              superseded=dropped, burstFinalMs=round(quiet,3))), flush=True)
        if samples >= 30:
            for key, row in rows.items():
                require(row["p95"] <= (50 if key.endswith("Fault") else 100), (key,row))
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def invalidate_sight(folder):
    from v2_sight import WALL, scene, slab
    left = scene(folder / "Near.Wrela", "wall", slab(56, WALL))
    right = scene(folder / "Far.Wrela", "wall", slab(408, WALL))
    proc = subprocess.Popen([CLI, "watch", left, "--verify", "sight", "--events",
                             "--against", right, "--shape", "wall", "--camera", "257,0,1025",
                             "--witness", "128,0,56", "--width", "128", "--height", "128"],
                            stdout=subprocess.PIPE, bufsize=0)
    try:
        def read():
            require(select.select([proc.stdout], [], [], 5)[0], "missing paired edit")
            return json.loads(proc.stdout.readline())
        old = read()
        require(old["generation"] == 1 and old["pending"] == "sight", old)
        # An already linked control changes while the first comparison is in flight.
        changed = right.read_text().replace(WALL, WALL.replace("256, 0, 24", "-256, 0, 24"))
        start = time.perf_counter_ns()
        save(right, changed)
        dropped = read()
        require(dropped["generation"] == 1 and dropped["superseded"] is True
                and "result" not in dropped, dropped)
        fresh, done = read(), read()
        require(fresh["pending"] == "sight" and fresh["generation"] == done["generation"] == 2
                and fresh["worker"] == old["worker"] == done["worker"]
                and old["linkedHash"] == done["linkedHash"] == fresh["linkedHash"]
                and old["againstHash"] != fresh["againstHash"] == done["againstHash"] == source_hash(changed)
                and not done["ok"] and done["result"]["centralDepths"] == [15, 383], done)
        print(json.dumps(dict(case="Sight", superseded=1, firstGeneration=1, finalGeneration=2,
                              correctedMs=round((time.perf_counter_ns()-start)/1e6,3))), flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def history_edits(folder, samples):
    from v2_sight import WORLD, replace_once
    from v2_history import pair
    shutil.copytree(ROOT / "cartridges/std", folder / "std")
    shutil.copyfile(WORLD.with_name("AgentMindV2.Wrela"), folder / "AgentMindV2.Wrela")
    left, right = pair(folder, 1)
    base = right.read_text()
    args = [CLI, "watch", left, "--verify", "sight", "--events",
            "--against", right, "--shape", "terrain", "--camera", "257,0,1025",
            "--witness", "128,0,56", "--owner", "1", "--ticks"]

    def read():
        require(select.select([proc.stdout], [], [], 5)[0], "missing sight history")
        return json.loads(proc.stdout.readline())

    def verdict(k, valid):
        pending, done = read(), read()
        r = done["result"]
        hashes = [f"{h:016x}" for h in r["sourceHashes"]]
        require(pending["pending"] == "sight" and done["ticks"] == 2
                and pending["generation"] == done["generation"] == k
                and pending["worker"] == done["worker"]
                and pending["linkedHash"] == done["linkedHash"] == hashes[0]
                and pending["againstHash"] == done["againstHash"] == hashes[1]
                and r["opticsProved"] and done["ok"] == r["proved"] == valid, done)
        h = r["history"]
        require(h["owner"] == 1 and h["requested"] == 2 and h["matched"] == (2 if valid else 1)
                and h["privateTheorem"] == "WrelaVerify.Twin.replay"
                and r["firstConflict"] == (None if valid else {"stage":"delivery","tick":2}), r)
        return done

    start = time.perf_counter_ns()
    proc = subprocess.Popen([*args,"2"], stdout=subprocess.PIPE, bufsize=0)
    try:
        first = verdict(1, True)
        launch = (time.perf_counter_ns()-start)/1e6
        generation = 1
        warmups = 5 if samples >= 30 else 0
        timings = {"wrongPacket": [], "restored": []}
        parts = {k: [] for k in timings}
        for j in range(samples+warmups):
            for valid in (False,True):
                gen = replace_once(base, "128, 0, 408", f"128, 0, {409+j}")
                if not valid:
                    gen = replace_once(gen, "Sense__gate(valid, depth)",
                        "Sense__gate(valid, if Sense__cursor[a] == 1 { depth + 1 } else { depth })")
                generation += 1
                start = time.perf_counter_ns()
                save(right, gen)
                result = verdict(generation, valid)
                elapsed = (time.perf_counter_ns()-start)/1e6
                require(result["worker"] == first["worker"]
                        and result["linkedHash"] == first["linkedHash"]
                        and result["againstHash"] != first["againstHash"]
                        and result["result"]["centralDepths"] == [15,15], result)
                if j >= warmups:
                    key = "restored" if valid else "wrongPacket"
                    timings[key].append(elapsed)
                    parts[key].append(result["linkUs"]/1000)
        rows = {k: quantiles(v) for k,v in timings.items()}
        print(json.dumps(dict(case="History", mode="source", ticks=2, samples=samples, ms=rows,
                              linkMs={k: quantiles(v) for k,v in parts.items()}, firstMs=round(launch,3),
                              generations=generation)), flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    # Supersede an expensive replay via a transitive controller edit alone.
    helper = folder / "Other.Wrela"
    text = (folder / "AgentMindV2.Wrela").read_text()
    save(helper, text)
    save(right, replace_once(base, '"AgentMindV2.Wrela"', '"Other.Wrela"'))
    proc = subprocess.Popen([*args,"128"], stdout=subprocess.PIPE, bufsize=0)
    try:
        old = read()
        require(old["pending"] == "sight" and old["generation"] == 1, old)
        start = time.perf_counter_ns()
        save(helper, replace_once(text, "w + change", "w - change"))
        dropped, fresh, done = read(), read(), read()
        elapsed = (time.perf_counter_ns()-start)/1e6
        require(dropped["generation"] == 1 and dropped["superseded"] and "result" not in dropped
                and fresh["worker"] == done["worker"] != old["worker"]
                and done["generation"] == fresh["generation"] == 2
                and old["linkedHash"] == done["linkedHash"] == fresh["linkedHash"]
                and old["againstHash"] != fresh["againstHash"] == done["againstHash"]
                and not done["ok"] and done["result"]["firstConflict"] == {"stage":"controller"}
                and done["result"]["history"] is None and helper.resolve() in {Path(p).resolve() for p in done["dependencies"]}, done)
        print(json.dumps(dict(case="History", superseded=1, replacedWorker=True,
                              correctedMs=round(elapsed,3))), flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=5)
    if samples >= 30:
        for key, row in rows.items():
            require(row["p95"] <= 100, (key,row))


def adjoint_edits(folder, samples):
    """An inverse cycle is a compiler error, a changed gain is a new verdict."""
    from v2_spectral import SOURCE, reference, check_gradients
    baseline = SOURCE.read_text().replace("fin(16)", "fin(5)")
    changed = baseline.replace("gain[Sample] : i32 = 1;", "gain[Sample] : i32 = 2;")
    cycle = baseline.replace("+= p0[i]", "+= prev p0[i]")
    require(len({baseline, changed, cycle}) == 3, "missed adjoint mutation")
    expected = {g: reference(2, g, 5) for g in (1, 2)}
    path = folder / "Fit.Wrela"
    save(path, baseline)
    start = time.perf_counter_ns()
    proc = subprocess.Popen([CLI, "watch", path, "--verify", "ad"], cwd=ROOT,
                            stdout=subprocess.PIPE, bufsize=0)
    try:
        def read():
            require(select.select([proc.stdout], [], [], 10)[0], "missing adjoint verdict")
            return json.loads(proc.stdout.readline())

        first = read()
        cold = (time.perf_counter_ns()-start) / 1e6
        require(first["ok"] and first["entryHash"] == source_hash(baseline), first)
        check_gradients(first["result"], expected[1], 2, 5)
        elapsed = {"cycle": [], "gain2": [], "restore": []}
        component = {k: [] for k in ("link", "build", "rational", "host", "pipelines",
                                     "run", "readback", "decode", "outside")}
        gen = first["generation"]
        warmups = 5 if samples >= 30 else 0
        for i in range(samples + warmups):
            for name, edit, gain in [("cycle", cycle, 0), ("gain2", changed, 2), ("restore", baseline, 1)]:
                src = edit + f"\n// edit {i}\n"
                t = time.perf_counter_ns()
                save(path, src)
                ev = read()
                delay = (time.perf_counter_ns()-t) / 1e6
                gen += 1
                require(ev["generation"] == gen and ev["worker"] == first["worker"]
                        and ev["entryHash"] == source_hash(src) and ev["ok"] == bool(gain), ev)
                if i >= warmups:
                    elapsed[name].append(delay)
                if not gain:
                    require(ev["diagnostic"]["code"] == "E9114" and "result" not in ev, ev)
                    continue
                check_gradients(ev["result"], expected[gain], 2, 5)
                report = ev["result"]["reverse"]
                require(report["traceBytes"] == 0 and all(
                    s["pipelineReused"] and s["wasmReused"] and s["scalarReused"]
                    for s in report["stages"]), report["stages"])
                if i < warmups:
                    continue
                component["link"].append(ev["linkUs"]/1000)
                component["outside"].append(delay-ev["elapsedUs"]/1000)
                for k in ("rational", "decode"):
                    component[k].append(report[k+"Us"]/1000)
                for k in ("build", "host", "pipelines", "run", "readback"):
                    field = "wasmUs" if k == "host" else k+"Us"
                    component[k].append(sum(s[field] for s in report["stages"])/1000)
        for name, times in elapsed.items():
            budget = 50 if name == "cycle" else 500
            print(json.dumps({"case":"adjoint", "edit":name, "samples":samples, "warmups":warmups,
                              "coldMs":round(cold,3), "saveToVerdictMs":quantiles(times),
                              "overBudget":sum(t>budget for t in times), "targetMs":budget,
                              "stale":0, "timeouts":0}))
        print(json.dumps({"case":"adjoint", "warmBreakdownMs":{k:quantiles(v) for k,v in component.items()},
                          "readbackIncludedInRun":True}))
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def pipeline_edits(folder):
    """Warm code is not a warm state. Every comparison starts over."""
    src = (ROOT / "cartridges/examples/Packet.Wrela").read_text()
    path = folder / "Packet.Wrela"
    save(path, src)
    proc = subprocess.Popen([CLI, "watch", path, "--verify", "tiled"], cwd=ROOT,
                            stdout=subprocess.PIPE, bufsize=0)
    try:
        worker = None
        # The changed recurrence returns to the initial signal on the second
        # tick. Require the transient sample even on a cache hit.
        transient = src.replace("7 - signal", "9 - signal")
        layout = src.replace("fin(2)", "fin(3)")
        for generation, (edit, total, failure, hit) in enumerate([
                (src, 6, None, False),
                (src.replace("= 3 @sensorium", "= 5 @sensorium"), 10, None, True),
                (transient, 6, 1, False),
                (src, 6, None, True),
                (transient, 6, 1, True),
                (layout, 9, 1, False),
                # Three distinct new programs. Each undo must still hit
                # both halves of the most recently restored program.
                (transient, 6, 1, True),
                *((edit, 6, 1, hit) for x in [11, 13, 15]
                  for edit, hit in [(src.replace("7 - signal", f"{x} - signal"), False),
                                    (transient, True)]),
        ], 1):
            if generation > 1:
                save(path, edit)
            require(select.select([proc.stdout], [], [], 10)[0], "missing pipeline verdict")
            ev = json.loads(proc.stdout.readline())
            worker = worker or ev["worker"]
            require(ev["worker"] == worker and ev["generation"] == generation
                    and ev["entryHash"] == source_hash(edit) and ev["ok"] == (failure is None), ev)
            r = ev["result"]
            require(r["scheduledParSteps"] == 2 and r["sram"]["boundariesCompared"] == 2
                    and r["hardwareExecuted"] and len(set(r["verified"])) == 6
                    and r["probes"]["sent"] == total and r["lawMonitor"]["bounded"] ==
                    {"samples": 2, "firstFailedStep": failure}, r)
            setup = r["setup"]
            require(setup["ordinaryReused"] is hit and setup["tiledReused"] is hit
                    and setup["wasmReused"] is hit, setup)
        print(json.dumps({"pipelineGenerations": generation, "cold": 6, "reused": 7,
                          "initialStateChanged": True, "mutatedRecurrenceRejected": True}))
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def body_edits(folder, mode, samples, change="body"):
    """Full linked two-agent sample. Track first compilation separately."""
    shutil.copytree(ROOT / "cartridges/std", folder / "std")
    shutil.copytree(ROOT / "cartridges/showcase", folder / "showcase")
    path = folder / "showcase/EmbodiedWorld.Wrela"
    original = path.read_text()
    bad = original.replace("== 1024;", "== 1025;")
    require(bad != original, "missing heat law")
    calculation = "store Body__heat[a] = Body__heat[a] + paid;"
    require(original.count(calculation) == 1, "missing energy calculation")
    changed_program = change != "body"
    law = "body_energy_closed" if changed_program else "heat_closed"
    start = time.perf_counter_ns()
    proc = subprocess.Popen([CLI, "watch", path, "--verify", mode], cwd=ROOT,
                            stdout=subprocess.PIPE, bufsize=0)
    try:
        def read():
            require(select.select([proc.stdout], [], [], 30)[0], "missing linked verdict")
            return json.loads(proc.stdout.readline())

        initial = read()
        first = (time.perf_counter_ns() - start)/1e6
        require(initial["ok"] and initial["entryHash"] == source_hash(original), initial)
        require(not initial["result"]["setup"]["ordinaryReused"]
                and not initial["result"]["setup"]["wasmReused"], initial)
        if mode == "tiled":
            require(initial["result"]["setup"]["tiledReused"] is False, initial)
        cold_changes = []
        bad_states = set()
        fresh_temporal_code = None
        fresh_operands = set()
        times = {"wrong": [], "restored": []}
        phases = {label: {} for label in times}
        generation = 1
        warmups = 5 if samples >= 30 else 0
        for i in range(samples + warmups):
            if changed_program:
                amount = i + 1 if change == "fresh" else 1
                bad = original.replace(calculation, f"{calculation[:-1]} + {amount};")
            for source, name in [(bad, "wrong"), (original, "restored")]:
                generation += 1
                edit = source + f"\n// sample {i}\n"
                start = time.perf_counter_ns()
                save(path, edit)
                written = time.perf_counter_ns()
                ev = read()
                elapsed = (time.perf_counter_ns()-start)/1e6
                require(ev["generation"] == generation and ev["worker"] == initial["worker"]
                        and ev["entryHash"] == source_hash(edit) and ev["ok"] == (name == "restored"), ev)
                r = ev["result"]
                altered = changed_program and name == "wrong"
                if altered and change == "fresh":
                    require(r["stateHash"] not in bad_states, "duplicate state under different energy edits")
                    bad_states.add(r["stateHash"])
                    if mode == "tiled":
                        data = r["sram"]["tileOperands"]
                        require(data["binding"] == 5 and data["hash"] not in fresh_operands
                                and data["theorem"] == "WrelaVerify.TileOperands.decoded", data)
                        fresh_operands.add(data["hash"])
                        if i == 0:
                            fresh_temporal_code = r["sram"]["artifactHash"]
                        require(fresh_temporal_code == r["sram"]["artifactHash"] and
                                r["setup"]["tiledSetup"]["pipelineReused"] == (i > 0), r["setup"])
                if altered and not r["setup"]["ordinaryReused"]:
                    cold_changes.append({"wallMs": round(elapsed, 3), "setup": r["setup"]})
                reused = not altered or (i > 0 and change != "fresh")
                require(r["checkedSteps"] == r["scheduledParSteps"] == 2
                        and r["hardwareExecuted"] and r["adapter"]["name"] in r["verified"]
                        and r["setup"]["ordinaryReused"] is reused and r["setup"]["wasmReused"] is reused
                        and r["probes"]["predicted_depth"] == 1078
                        and (r["stateHash"] != initial["result"]["stateHash"]) == altered
                        and r["lawMonitor"][law] == {
                            "samples": 2, "firstFailedStep": 1 if name == "wrong" else None}, r)
                if mode == "tiled":
                    require(r["setup"]["tiledReused"] is reused and len(set(r["verified"])) == 6
                            and r["sram"]["boundariesCompared"] == 2, r)
                if i >= warmups:
                    times[name].append(elapsed)
                    save_ms = (written-start)/1e6
                    values = {"save": save_ms, "detectQueueDelivery": elapsed-save_ms-ev["elapsedUs"]/1000,
                              "link": ev["linkUs"]/1000, "wasmtimeSetup": r["setup"]["hostUs"]/1000,
                              "pipelines": r["setup"]["pipelinesUs"]/1000,
                              "ordinaryBuild": r["setup"]["ordinaryBuildUs"]/1000,
                              "tiledBuild": r["setup"]["tiledBuildUs"]/1000,
                              "worldLoad": r["setup"]["worldLoadUs"]/1000,
                              "compareReadback": (ev["elapsedUs"]-ev["readyUs"])/1000}
                    for k, v in values.items():
                        phases[name].setdefault(k, []).append(v)
        timings = {k: quantiles(xs) for k, xs in times.items()}
        print(json.dumps({"case": "EmbodiedWorld", "edit": change, "mode": mode, "samples": samples, "ms": timings,
                          "misses": cold_changes, "distinctFaultStates": len(bad_states),
                          "distinctOperandBuffers": len(fresh_operands), "pairedCode": fresh_temporal_code,
                          "firstMs": round(first, 2), "generations": generation, "stale": 0,
                          "timeouts": 0, "phasesMs": {k: {p: quantiles(v) for p, v in row.items()}
                                                      for k, row in phases.items()}}), flush=True)
        if samples >= 30:
            for name, row in timings.items():
                require(row["p95"] <= 500, (mode, name, row, 500))
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def template_watch(folder):
    # Identical file contents, three resolutions. Only a physical sibling
    # of the selector may supply the program that owns subsequent imports.
    template = """root world Transfer<const Step=1> {
      index Cell = fin(5);
      index Edge = neighbors(Cell, radius: 1);
      field heat[Cell] : i32 = 20;
      clock fast = @1x;
      dynamics flow @fast (locality: 1, rewind: landauer) {
        for (u, v): Edge { flux heat[u -> v] = if u < v { Step } else { 0 }; }
      }
      law closed { reduce(+, 0, for c: Cell => heat[c]) == 100; }
    }
"""
    (folder / "nested").mkdir()
    targets = ["Home.Wrela", "nested/Home.Wrela", "Other.Wrela"]
    for target in targets:
        save(folder / target, template)
    entry = folder / "Select.Wrela"
    source = 'root import "Alias.Wrela" as Transfer<7>;\n'
    save(entry, source)
    alias = folder / "Alias.Wrela"
    alias.symlink_to(targets[0])
    proc = subprocess.Popen([CLI, "watch", entry, "--verify", "proof"], cwd=ROOT,
                            stdout=subprocess.PIPE, bufsize=0)
    try:
        for generation, target in enumerate(targets, 1):
            if generation != 1:
                swap = folder / "swap"
                swap.symlink_to(target)
                os.replace(swap, alias)
            require(select.select([proc.stdout], [], [], 5)[0], "missing template verdict")
            event = json.loads(proc.stdout.readline())
            require(event["generation"] == generation and event["entryHash"] == source_hash(source)
                    and event["ok"] == (generation != 2), event)
            if generation == 2:
                require("root template" in event["error"] and "linkedHash" not in event, event)
            else:
                require([law["proved"] for law in event["result"]["laws"]] == [True], event)
                if generation == 1:
                    linked = event["linkedHash"]
                else:
                    require(event["linkedHash"] == linked, event)
        print(json.dumps({"templateEdits": generation, "relocated": "rejected"}))
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def proof_edits(folder):
    path = folder / "Proof.Wrela"
    save(path, TRANSFER)
    proc = subprocess.Popen([CLI, "watch", path, "--verify", "proof"], cwd=ROOT,
                            stdout=subprocess.PIPE, bufsize=0)
    try:
        worker = None
        for generation, (src, expected) in enumerate([
                (TRANSFER, [True, True]),
                (TRANSFER.replace("== 100;", "== 99;"), [False, True]),
                (TRANSFER.replace("shear age[c] += 1;", "shear age[c] += 1; shear heat[c] += age[c] >> 5;"),
                 [False, True]),
                ("world Empty { index C = fin(1); }", []),
                (TRANSFER, [True, True]),
        ], 1):
            if generation > 1:
                save(path, src)
            require(select.select([proc.stdout], [], [], 5)[0], "missing proof verdict")
            event = json.loads(proc.stdout.readline())
            worker = worker or event["worker"]
            require(event["generation"] == generation and event["worker"] == worker
                    and event["ticks"] is None and event["entryHash"] == source_hash(src)
                    and event["ok"] == (bool(expected) and all(expected)), event)
            require([law["proved"] for law in event["result"]["laws"]] == expected, event)
        print(json.dumps({"proofEdits": generation, "wrongInitial": "rejected",
                          "lateLeak": "rejected", "empty": "rejected"}))
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def invalidation(folder):
    # Replace a live worker atomically, then interrupt a hardware comparison.
    oracle = folder / "worker"
    real = Path(os.environ.get("WRELA_ORACLE", ROOT / "spec/.lake/build/bin/wrela-oracle"))
    shutil.copy2(real, oracle)
    path = folder / "Live.Wrela"
    save(path, TRANSFER)
    proc = subprocess.Popen([CLI, "watch", path, "--oracle", oracle, "--verify", "hardware",
                             "--events", "--ticks", "8"], cwd=ROOT,
                            stdout=subprocess.PIPE, bufsize=0)

    def event():
        require(select.select([proc.stdout], [], [], 10)[0], "missing watch event")
        return json.loads(proc.stdout.readline())

    try:
        start = event()
        require(start["pending"] == "hardware", start)
        replacement = folder / "replacement"
        shutil.copy2(real, replacement)
        # Synchronize on a completed generation for the binary-only edit.
        first = event()
        require(first["ok"] and first["worker"] == start["worker"], first)
        os.replace(replacement, oracle)
        second = event()
        require(second["generation"] == 2 and second["worker"] != first["worker"]
                and second["linkedHash"] == start["linkedHash"], second)
        save(path, TRANSFER.replace("== 100;", "== 99;"))
        dropped = event()
        require(dropped["generation"] == 2 and dropped["superseded"] is True
                and dropped["completedSteps"] < 8 and "result" not in dropped
                and dropped["entryHash"] == second["entryHash"], dropped)
        pending = event()
        final = event()
        require(not final["ok"] and pending["generation"] == final["generation"] == 3
                and final["worker"] == second["worker"]
                and final["result"]["lawMonitor"]["closed"]["firstFailedStep"] == 1, final)
        require(final["result"]["checkedSteps"] == 8 and final["entryHash"] == pending["entryHash"]
                and final["entryHash"] != dropped["entryHash"], final)
        print(json.dumps({"replacedWorker": True, "superseded": 1, "finalGeneration": 3,
                          "stoppedAfterSteps": dropped["completedSteps"]}))
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--case", choices=["all", "transfer", "cohort", "packet", "receiver", "pipelines",
                                           "body", "energy", "fresh", "proof", "invalidation", "sensorpacket", "audibility", "fovea",
                                           "ledger", "conduction", "diagnostic", "forecast", "adjoint", "rank", "memory", "phasor", "settlement", "payment", "sight", "history"],
                        default="all")
    args = parser.parse_args()
    if args.samples <= 0:
        parser.error("positive sample count required")
    if args.case in ("all", "history"):
        with tempfile.TemporaryDirectory() as tmpdir:
            history_edits(Path(tmpdir), args.samples)
    if args.case in ("all", "sight"):
        with tempfile.TemporaryDirectory() as tmpdir:
            sight_edits(Path(tmpdir), args.samples)
            invalidate_sight(Path(tmpdir))
    for case in ("Settlement", "Payment"):
        if args.case in ("all", case.lower()):
            with tempfile.TemporaryDirectory() as tmpdir:
                base = Path(tmpdir)
                (base / "std").mkdir()
                (base / "examples").mkdir()
                paired_edits(base / "examples", "proof", args.samples, case)
    if args.case in ("all", "adjoint"):
        with tempfile.TemporaryDirectory() as tmpdir:
            adjoint_edits(Path(tmpdir), args.samples)
    if args.case in ("all", "diagnostic"):
        for mode in ("hardware", "tiled"):
            with tempfile.TemporaryDirectory() as tmpdir:
                paired_edits(Path(tmpdir), mode, args.samples, "Nested")
    if args.case in ("all", "pipelines"):
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline_edits(Path(tmpdir))
    if args.case in ("all", "body", "energy", "fresh"):
        for mode in ["hardware", "tiled"]:
            with tempfile.TemporaryDirectory() as tmpdir:
                body_edits(Path(tmpdir), mode, args.samples, "body" if args.case == "all" else args.case)
    if args.case in ("all", "transfer"):
        for mode in ["par", "hardware"]:
            with tempfile.TemporaryDirectory() as tmpdir:
                test(Path(tmpdir), mode, args.samples)
    for case in ("Rank", "Memory", "Phasor", "Forecast", "Cohort", "Packet", "Receiver", "SensorPacket", "Audibility", "Fovea",
                 "Ledger", "Conduction"):
        if args.case not in ("all", case.lower()):
            continue
        for mode in (["proof"] if case in ("Ledger", "Conduction") else []) + ["par", "tiled"]:
            with tempfile.TemporaryDirectory() as tmpdir:
                paired_edits(Path(tmpdir), mode, args.samples, case)
    with tempfile.TemporaryDirectory() as tmpdir:
        if args.case in ("all", "invalidation"):
            invalidation(Path(tmpdir))
        if args.case in ("all", "proof"):
            proof_edits(Path(tmpdir))
            template_watch(Path(tmpdir))
            paired_edits(Path(tmpdir), "proof", args.samples, "Cohort")
