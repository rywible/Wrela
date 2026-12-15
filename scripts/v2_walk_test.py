#!/usr/bin/env python3
"""Loopback-only browser regression. Use --verify for native replay comparisons."""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import time
from urllib.parse import urlsplit, parse_qs

from v2_browser import BROWSER
from v2_matrix import fingerprint
from v2_walk import ROOT, CLI, ORACLE, WEB, STATIC, ENTRY, ROUTE, Handler, digest, probe_server, tape


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def log(**data):
    print(json.dumps(data, separators=(",", ":")), flush=True)


def checked(*args):
    proc = subprocess.run([CLI, *args, "--oracle", ORACLE], cwd=ROOT,
                          text=True, capture_output=True, timeout=30)
    require(proc.returncode == 0, proc.stderr[:500])
    return json.loads(proc.stdout)


def native(folder, entry, route):
    events = folder / "inputs.json"
    events.write_text(json.dumps(tape(json.loads(route.read_bytes()))))
    traces = []
    for mode in ("par", "hardware"):
        trace = folder / (mode + ".trace")
        report = checked("run", entry, "--tape", events, "--trace-out", trace, "--verify", mode)
        if mode == "hardware":
            require(report["hardwareExecuted"] and report["adapter"]["backend"] == "Metal", report)
        log(mode=mode, trace=digest(trace.read_bytes()), replay=report["replay"],
            adapter=report.get("adapter"), verified=report["verified"])
        traces.append(trace.read_bytes())
    require(traces[0] == traces[1], "native replay disagreement")
    return traces[0]


def compare(folder, entry, size, pose, raw, snapshot):
    out = folder / "native.rgb"
    eye = ",".join(map(str, pose[:3] + pose[4:]))
    result = checked("inspect", entry, "--stage", "observe", "--shape", "gallery",
                     "--width", str(size[0]), "--height", str(size[1]),
                     "--eye", eye, "--snapshot", snapshot, "--verify", "hardware", "--out", out)
    require(result["filmStateBytes"] == snapshot.stat().st_size and
            result["filmStateHash"] == result["stateHash"] == fingerprint(snapshot),
            "the native reference read a different committed state")
    require(result["authoredFilm"] and result["filmPlanChecked"] and result["filmEntry"]=="gallery_pixel", result)
    require(result["parIRExecuted"] and result["scanoutCert"] and result["viewUniform"]
            and result["adapter"]["backend"] == "Metal", result)
    expected = out.read_bytes()
    if raw != expected:
        i = next((i for i, pair in enumerate(zip(raw, expected)) if pair[0] != pair[1]),
                 min(len(raw), len(expected)))
        raise RuntimeError(f"RGB disagreement at byte {i}, got {raw[i:i+4]}, expected {expected[i:i+4]}")
    log(eye=eye, rgb=digest(raw), bytes=len(raw), frameHash=result["referenceRgbHash"],
        shaderHash=result["shaderHash"], wgslExecutionProof=result["wgslExecutionProof"])


class Probe(Handler):
    # Observe the unmodified, pinned shell only in this disposable test server.
    def send_bytes(self, data, mime="application/json", code=200):
        if mime.startswith("text/html"):
            data = data.replace(b"<head>", b'<head><script src="/probe.js"></script>')
        return super().send_bytes(data, mime, code)

    def do_GET(self):
        if self.path == "/probe.js":
            return self.send_bytes(Path(__file__).with_name("v2_walk_probe.js").read_bytes(),
                                   "text/javascript")
        if self.path == "/expected":
            if self.server.trace is None:
                return self.send_bytes(b"", code=204)
            return self.send_bytes(self.server.trace, "application/octet-stream")
        super().do_GET()

    def do_POST(self):
        at = time.perf_counter_ns()
        target = urlsplit(self.path)
        n = int(self.headers.get("Content-Length", 0))
        if n > 32 * 1024**2 or n <= 0:
            return self.send_error(400)
        content = self.rfile.read(n)
        code = 200
        if target.path == "/probe":
            msg = json.loads(content)
        elif target.path == "/pixels":
            query = parse_qs(target.query)
            msg = dict(type="pixels", rgb=content, serial=int(query["serial"][0]),
                       tick=int(query["tick"][0]))
            if self.server.finish:
                code = 202
                self.server.finish = False
        else:
            return self.send_error(404)
        self.server.events.put((at, msg))
        self.send_bytes(b"{}", code=code)


@contextmanager
def chrome(folder, url):
    # No virtual clock or rendering feature overrides. Require a real GPU.
    args = [BROWSER, "--headless", "--enable-gpu", "--no-first-run",
            "--disable-background-networking", "--window-size=1360,900",
            "--user-data-dir=" + str(folder / "profile"), url]
    with (folder / "browser.log").open("wb") as errors, subprocess.Popen(
            args, stdout=subprocess.DEVNULL, stderr=errors) as proc:
        try:
            yield
        except Exception:
            print((folder / "browser.log").read_text(errors="replace")[-600:])
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def receive(server, kind, timeout=12):
    deadline = time.perf_counter() + timeout
    while True:
        try:
            stamp, data = server.events.get(timeout=max(0., deadline - time.perf_counter()))
        except queue.Empty:
            log(timeout=kind, current=server.revisions.current)
            raise TimeoutError(kind) from None
        if data["type"] == "revision" and data["status"] in (
                "building", "ready", "starting", "superseded"):
            continue
        if data["type"] == kind:
            return stamp, data
        raise RuntimeError(f"expected {kind}, got {str(data)[:500]}")


def summary(samples):
    xs = sorted(samples)
    return dict(n=len(xs), p50=xs[math.ceil(.50 * len(xs)) - 1],
                p95=xs[math.ceil(.95 * len(xs)) - 1], worst=xs[-1])


def elapsed(begin, end):
    return round((end - begin) / 1e6, 3)


def save(path, s):
    tmp = path.with_name(path.name + ".saving")
    tmp.write_text(s)
    before = time.perf_counter_ns()
    os.replace(tmp, path)
    return before


def run(folder, args):
    size = (args.width, args.height)
    entry, route, web = folder / ENTRY.name, folder / ROUTE.name, folder / "web"
    web.mkdir()
    for name in STATIC:
        shutil.copyfile(WEB / name, web / name)
    module = folder / "std/first_person.Wrela"
    shutil.copytree(ROOT / "cartridges/std", module.parent)
    shutil.copyfile(ENTRY.with_name("phase40_watershed.Wrela"), folder / "phase40_watershed.Wrela")
    shutil.copyfile(ENTRY, entry)
    shutil.copyfile(ROUTE, route)
    src = entry.read_text()
    require("sphere(38)" in src, "expected a visible specimen")
    variant = src.replace("sphere(38)", "sphere(56)")
    schedule = json.loads(route.read_bytes())
    snapshot = folder / "paused.state"
    trace = native(folder, entry, route) if args.verify else None
    if args.verify:
        layout = checked("inspect", entry, "--stage", "abi")["layout"]
        stride = sum(layout[k] for k in ("stateBytes", "inputBytes", "outputBytes"))
        require(len(trace) == (tape(schedule)["ticks"]+1)*stride, "wrong committed trace size")
    log(size=size, entry=digest(entry.read_bytes()), module=digest(module.read_bytes()),
        browser=subprocess.check_output([BROWSER, "--version"], text=True).strip())
    start = time.perf_counter_ns()
    with probe_server(*size, entry, route, web, Probe) as server:
        server.events = queue.Queue()
        server.trace = trace
        server.finish = False
        with chrome(folder, f"http://127.0.0.1:{server.server_port}/"):
            at, frame = receive(server, "present")
            log(coldMs=elapsed(start, at), frame=frame)
            require(frame["adapter"].get("fallback") is False and
                    frame["adapter"].get("vendor") == "apple", "expected a non-fallback Apple GPU")
            _, anchor = receive(server, "checkpoint")
            log(checkpoint=anchor)
            require(anchor["paused"] and anchor["replay"] and anchor["mutations"] == 9, anchor)
            if trace is not None:
                require(anchor["bytes"] == len(trace) and anchor["tick"] > 0, "incomplete native comparison")
                start_state = stride * anchor["tick"]
                snapshot.write_bytes(trace[start_state:start_state+layout["stateBytes"]])
                require(snapshot.read_bytes() != trace[:layout["stateBytes"]], "reused the initial world")
            _, initial = receive(server, "pixels")
            reference = initial["rgb"]
            require(initial["tick"] == anchor["tick"] and len(reference) == size[0]*size[1]*3
                    and len(set(reference)) > 20, "missing identifiable reference frame")
            if args.verify:
                compare(folder, entry, size, anchor["pose"], reference, snapshot)

            def accept(begin, restore, retained=True, fresh=False):
                shown, d = receive(server, "present")
                require(d["entry"] == f"{fingerprint(entry):016x}" and
                        d["build"] == server.revisions.current["build"] and d["serial"] == server.revisions.current["serial"]
                        and d["retained"] == retained and d["paused"], d)
                if retained:
                    require(d["tick"] == anchor["tick"] and d["pose"] == anchor["pose"]
                            and d["replay"], d)
                else:
                    require(d["tick"] == schedule.get("liveStartTick", 0)+1 and not d["replay"], d)
                read, pixels = receive(server, "pixels")
                require(pixels["serial"] == d["serial"] and pixels["tick"] == d["tick"],
                        "out of order pixels")
                raw = pixels["rgb"]
                if retained:
                    require((raw == reference) == restore, "wrong frame after visual edit")
                if fresh and args.verify:
                    compare(folder, entry, size, d["pose"], raw, snapshot)
                times = dict(saveMs=elapsed(begin, shown), readMs=elapsed(begin, read),
                             workerUs=d["workerUs"], linkUs=d["linkUs"], scanoutUs=d["scanoutUs"],
                             cartridgeUs=d["cartridgeUs"], submitMs=d["submitMs"], **d["stages"])
                log(serial=d["serial"], tick=d["tick"], build=d["build"], restore=restore,
                    retained=retained, rgb=digest(raw), **times)
                return raw, times

            warmup = 5 if args.samples >= 5 else 0
            edits, restores, failures = [], [], []
            changed = None
            for n in range(args.samples + warmup):
                suffix = f"\n// revision {n}\n"
                raw, timing = accept(save(entry, variant + suffix), False, fresh=n == 0)
                if changed is None:
                    changed = raw
                require(raw == changed, "unstable visual output")
                before = save(entry, src.replace("sphere(38)", "sphere(typo)") + suffix)
                rejected, error = receive(server, "revision")
                require(error["status"] == "error" and error["hidden"]
                        and error["entry"] == f"{fingerprint(entry):016x}"
                        and json.loads(error["error"])["code"] == "E1002", error)
                log(rejectMs=elapsed(before, rejected), serial=error["serial"], error=error["error"][:180])
                _, restore = accept(save(entry, src + suffix), True)
                if n >= warmup:
                    failures.append(elapsed(before, rejected))
                    edits.append(timing)
                    restores.append(restore)
            # Exercise the authored ray direction separately from SDF geometry.
            lens = src.replace("let u = ((x+x+1-w)*256)", "let u = ((x+x+1-w)*192)")
            require(lens != src, "missing camera projection in Wrela")
            accept(save(entry, lens), False, fresh=True)
            accept(save(entry, src), True)
            # A valid cartridge with no pixel program still compiles using the
            # old fixed observer. The browser must refuse to expose that view.
            missing = src.replace("step @snapshot gallery_pixel(", "step @snapshot unused_pixel(")
            require(missing != src, "missing authored Northlight pixel entry")
            save(entry, missing)
            _, error = receive(server, "revision")
            require(error["status"] == "error" and error["hidden"] and
                    "Missing authored Wrela pixel program" in error["error"], error)
            accept(save(entry, src), True)
            first = server.revisions.current["serial"]
            save(entry, variant)
            # Observe a pending compile, then supersede it repeatedly.
            pending = server.revisions.after(first)
            require(pending["status"] == "building", pending)
            for i in range(12):
                save(entry, (src if i%2 else variant) + f"\n// burst {i}\n")
            server.finish = args.verify
            accept(save(entry, src), True)
            burst = [x["status"] for x in server.revisions.history if x["serial"] > first]
            require(burst[-1] == "ready" and burst.count("ready") == 1 and "superseded" in burst, burst)
            if args.verify:
                _, end = receive(server, "finish", 18)
                log(finish=end)
                require(end["end"]["tick"] == tape(json.loads(route.read_bytes()))["ticks"] and
                        end["live"]["tick"] > end["end"]["tick"] and not end["live"]["replay"], end)
            # An import-only simulation change must invalidate the old pose and tape.
            src_module = module.read_text()
            mutated = src_module.replace("= 3456 @world", "= 256 @world")
            require(mutated != src_module, "missing camera initializer")
            accept(save(module, mutated), False, retained=False)
            accept(save(module, src_module), False, retained=False)
            if edits:
                log(warmups=warmup, burst=burst, stale=0, timeouts=0, rejectedMs=summary(failures),
                    changed={k: summary([s[k] for s in edits]) for k in edits[0]},
                    restored={k: summary([s[k] for s in restores]) for k in restores[0]})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--height", type=int, default=36)
    p.add_argument("--verify", action="store_true", help="compare to native replay and exact small frames")
    args = p.parse_args()
    if args.samples < 1:
        p.error("need a positive sample count")
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp), args)
