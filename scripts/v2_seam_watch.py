#!/usr/bin/env python3
"""Save-to-verdict for a stopped hardware run, split at a real checkpoint."""
import argparse
import json
from pathlib import Path
import select
import subprocess
import tempfile
from time import perf_counter_ns as now

from v2_matrix import CLI, ORACLE, ROOT, digest
from v2_seam import prepare, require, tape, write
from v2_watch_test import quantiles, save, source_hash


def trial(tmp, n, samples):
    path = prepare(tmp, n)
    entry = path.read_text()
    bad = entry.replace("intent[a]) <= 13", "intent[a]) != 13")
    require(entry != bad, "missing mutation")
    first, last = (30, 32) if n == 35 else (4094, 4096)
    events = write(tmp / "events.json", tape())
    rules = [dict(probe="sink", min=30, run=2), dict(probe="total", min=1, run=2)]
    stops = write(tmp / "stops.json", rules)
    cmd = [CLI, "watch", path, "--verify", "advance", "--events", "--oracle", ORACLE,
           "--at", "1", "--tape", events, "--stops", stops]
    warmups = 5 if samples >= 30 else 0
    cold = now()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=0, cwd=ROOT)
    try:
        def read():
            require(select.select([p.stdout], [], [], 30)[0], f"timeout on {n} cells")
            line = p.stdout.readline()
            require(line, "empty watch response")
            return json.loads(line)

        def receive(source, gen, wrong=False):
            pending = read()
            detected = now()
            ev = read()
            end = now()
            require(pending["pending"] == "advance" and ev["entryHash"] == pending["entryHash"] ==
                    source_hash(source) and ev["generation"] == pending["generation"] == gen
                    and ev["linkedHash"] == pending["linkedHash"] and ev["ok"] != wrong, ev)
            return ev, detected, end

        def validate(event, wrong=False, length=2):
            r = event["result"]
            reasons = (["law/sight"] if wrong else []) + ["probe/sink", "probe/total"]
            tick = 1 if wrong else length
            require(event["ticks"] == 4 and event["worker"] == worker and
                    r["attempts"] == length and r["committed"] == tick and r["cut"] == 1 and
                    r["status"] == "STOPPED" and r["firstStop"] ==
                    dict(eventId=length, rejected=wrong, reasons=reasons), event)
            require(r["checkedCandidates"] == length*2-1 and r["suffixBoundariesCompared"] == length
                    and r["restore"]["replayedCandidates"] == 1
                    and r["pause"]["archiveBytes"] == r["restore"]["archiveBytes"]
                    and r["restore"]["pages"] == r["pause"]["pages"]
                    and r["restore"]["frameBytes"] == r["pause"]["frameBytes"]
                    and r["traceBytes"] >= r["restore"]["frameBytes"]*length, r)
            require(r["observations"]["probes"] ==
                    dict(source=first if tick % 2 else last,
                         sink=last if tick % 2 else first, total=tick)
                    and r["observations"]["lawHistory"]["closed"] ==
                    dict(samples=tick, firstFailedStep=None), r)
            require(r["adapter"]["deviceType"] in ("IntegratedGpu", "DiscreteGpu")
                    and r["restartSetup"]["ordinaryReused"] and r["restartSetup"]["wasmReused"], r)
            return r

        initial, _, start = receive(entry, 1)
        worker = initial["worker"]
        first_report = validate(initial)
        cold_ms = (start-cold)/1e6
        require(not first_report["setup"]["ordinaryReused"], first_report["setup"])
        gen = 1
        rows = {"invariant": [], "restored": []}
        for i in range(warmups + samples):
            for label, src in [("invariant", bad), ("restored", entry)]:
                gen += 1
                wrong = label == "invariant"
                source = src + f"\n// generation {gen}\n"
                before = now()
                save(path, source)
                saved = now()
                event, pending, received = receive(source, gen, wrong)
                r = validate(event, wrong)
                require(r["setup"]["ordinaryReused"] and r["setup"]["wasmReused"], r["setup"])
                require((r["stateHash"] == first_report["stateHash"]) != wrong, r)
                if i >= warmups:
                    elapsed = (received-before)/1e6
                    row = {k: t/1000 for k, t in r["timingUs"].items()}
                    row.update(saveToVerdict=elapsed, write=(saved-before)/1e6,
                               link=event["linkUs"]/1000, toPending=(pending-before)/1e6,
                               detectQueueDelivery=elapsed - (saved-before)/1e6 - event["elapsedUs"]/1000)
                    rows[label].append(row)
        # Change a queued message, then the monitor alone. The worker must
        # notice both edits even with the entire source tree unchanged.
        altered = tape()
        altered["events"][1]["bytes"] = [7, 0, 0, 0]
        save(events, json.dumps(altered))
        gen += 1
        changed = validate(receive(source, gen)[0])
        require(changed["outputHash"] != first_report["outputHash"] and
                changed["tapeHash"] != first_report["tapeHash"] and
                changed["stateHash"] == first_report["stateHash"], changed)
        save(stops, json.dumps([dict(d, run=3) for d in rules]))
        gen += 1
        validate(receive(source, gen)[0], length=3)
        # Force a pending job to be superseded. Only the final edit should
        # produce a visible verdict after the burst.
        save(path, bad + "\n// burst start\n")
        first_pending = read()
        require(first_pending["pending"] == "advance", first_pending)
        for i in range(20):
            save(path, bad + f"\n// obsolete {i}\n")
        final = entry + "\n// final after burst\n"
        start = now()
        save(path, final)
        skipped = 0
        while True:
            event = read()
            if event.get("superseded"):
                skipped += 1
            elif "pending" not in event:
                break
        final_ms = (now()-start)/1e6
        require(event["entryHash"] == source_hash(final) and event["generation"] > gen
                and skipped > 0 and event["ok"], event)
        validate(event, length=3)
        for k, data in rows.items():
            qs = {name: quantiles([r[name] for r in data]) for name in data[0]}
            print(json.dumps(dict(case="seam", cells=n, edit=k, samples=samples, warmups=warmups,
                                  coldMs=round(cold_ms, 3), phasesMs=qs, budgetMs=30000,
                                  overBudget=sum(r["saveToVerdict"] > 30000 for r in data),
                                  rawMs=[round(r["saveToVerdict"],3) for r in data],
                                  burstFinalMs=round(final_ms, 3), superseded=skipped,
                                  coalesced=22-(event["generation"]-gen), stale=0, timeouts=0,
                                  adapter=first_report["adapter"], cli=digest(CLI), worker=digest(ORACLE),
                                  source=digest(ROOT / "cartridges/examples/Seam.Wrela"))), flush=True)
            if samples >= 30:
                require(qs["saveToVerdict"]["p95"] <= 30000, qs)
    finally:
        p.terminate()
        p.wait(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--cells", type=int, choices=(35,4097))
    args = parser.parse_args()
    require(args.samples > 0, "positive sample count")
    for size in [args.cells] if args.cells else [35,4097]:
        with tempfile.TemporaryDirectory() as folder:
            trial(Path(folder), size, args.samples)
