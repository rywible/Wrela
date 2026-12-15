#!/usr/bin/env python3
"""Serve the real V2 cartridge and shader from one linked revision on loopback."""
import argparse
import base64
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import subprocess
from threading import Condition, Event, Thread
import time
from urllib.parse import urlsplit, parse_qs

from v2_matrix import ROOT, CLI, ORACLE
from check_native_visuals import STATIC, check_pin, check_shell, check_tree

WEB = ROOT / "crates/wrela-web/web"
ENTRY = ROOT / "cartridges/bench_v2/browser_walk.Wrela"
ROUTE = ENTRY.with_suffix(".json")
INPUTS = ("strafe", "forward", "turn", "tilt", "buttons")


def tape(route):
    if route["version"] != 1 or route["hz"] != 20:
        raise ValueError("invalid route timebase")
    events = []
    tick = 0
    for segment in route["segments"]:
        if set(segment) - {"ticks", *INPUTS} or not 1 <= segment["ticks"] <= 10000:
            raise ValueError("invalid input segment")
        for _ in range(segment["ticks"]):
            for key in INPUTS:
                if key in segment:
                    value = segment[key].to_bytes(4, "little", signed=True)
                    events.append({"at": tick, "channel": key, "bytes": list(value)})
            tick += 1
    return {"version": 1, "ticks": tick, "events": events}


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


class Superseded(RuntimeError):
    """An input changed before the new result could be served."""


def stamp(path):
    s = path.stat()
    sec, ns = divmod(s.st_ctime_ns, 1_000_000_000)
    return {"size": s.st_size, "mtime": s.st_mtime_ns,
            "identity": [s.st_dev, s.st_ino, sec, ns] if os.name == "posix" else None}


class Sources:
    def __init__(self, event, binaries):
        self.sources = [(ROOT / path, resolved, bytes(buf) if buf is not None else None)
                        for path, resolved, buf in event["sources"]]
        self.binaries = list(zip(binaries, event["binaries"], strict=True))
        self.blobs = {path: buf for path, _, buf in self.sources}

    def current(self):
        try:
            for path, resolved, buf in self.sources:
                if buf is None:
                    if path.is_file():
                        return False
                elif str(path.resolve(strict=True)) != resolved or path.read_bytes() != buf:
                    return False
            return all(stamp(path) == meta for path, meta in self.binaries)
        except OSError:
            return False

    def fingerprints(self, cache):
        if not self.current():
            raise Superseded
        hashes = []
        for path, expected in self.binaries:
            if path not in cache or cache[path][0] != expected:
                with path.open("rb") as f:
                    sha = hashlib.sha256()
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        sha.update(chunk)
                if stamp(path) != expected:
                    raise Superseded
                cache[path] = expected, sha.hexdigest()
            hashes.append(cache[path][1])
        return hashes


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def shell_id(files):
    return digest(canonical({name: digest(blob) for name, blob in files.items()}))


def require_film(view):
    if (view.get("authoredFilm") is not True or view.get("filmPlanChecked") is not True
            or view.get("shape") != "gallery" or view.get("filmEntry") != "gallery_pixel"):
        raise ValueError("Missing authored Wrela pixel program")


def pack(event, route, assets, inputs, cache):
    from v2_watershed import CLOCK, clock_wasm
    check_pin(str(CLOCK.relative_to(ROOT)), inputs.blobs[CLOCK])
    result = event["result"]
    view = result["view"]
    require_film(view)
    # The browser authenticates the original byte sequences. Keep JSON
    # containing full-width numeric fingerprints as text at this boundary.
    resources = {
        "manifest": result["manifest"].encode(),
        "initial": bytes(result["initial"]),
        "wasm": bytes(result["wasm"]),
        "shader": result["shader"].encode(),
        "view": json.dumps(view, separators=(",", ":")).encode(),
        "route": inputs.blobs[route],
        "clock": clock_wasm(inputs.blobs[CLOCK]),
    }
    check_shell({name: inputs.blobs[assets/name] for name in STATIC})
    replay = tape(json.loads(resources["route"]))
    resources["tape"] = json.dumps(replay, separators=(",", ":")).encode()
    return seal(event, assets, inputs, cache, resources, STATIC)


def seal(event, assets, inputs, cache, resources, names):
    cli, oracle = inputs.fingerprints(cache)
    hashes = {k: digest(data) for k, data in resources.items()}
    shell = {name: inputs.blobs[assets / name] for name in names}
    source = [digest(buf) if buf is not None else None for _, _, buf in inputs.sources]
    manifest = {"assets": hashes, "shell": {k: digest(v) for k, v in shell.items()},
                "dependencies": source, "linked": event["linkedHash"], "cli": cli, "oracle": oracle}
    identity = canonical(manifest)
    result = {"build": digest(identity), "identity": identity.decode(),
              "files": {k: base64.b64encode(b).decode() for k, b in resources.items()}}
    if not inputs.current():
        raise Superseded
    return result, shell_id(shell)


class Revisions:
    def __init__(self, verbose=True, names=STATIC, package=pack):
        self.names = names
        self.package = package
        self.verbose = verbose
        self.cv = Condition()
        self.current = {"serial": time.time_ns() // 1000, "status": "starting"}
        self.inputs = None
        self.cache = {}
        self.shells = {}
        self.bundle = None
        self.history = []

    def shell(self, web):
        snapshot = {name: (web / name).read_bytes() for name in self.names}
        if self.names == STATIC:
            check_shell(snapshot, web)
        key = shell_id(snapshot)
        with self.cv:
            self.shells[key] = snapshot
            while len(self.shells) > 3:
                del self.shells[next(iter(self.shells))]
        return key, snapshot

    def publish(self, data, bundle=None, inputs=None):
        with self.cv:
            self.current = dict(data, serial=self.current["serial"] + 1)
            self.bundle = bundle
            self.inputs = inputs
            self.history.append(self.current)
            del self.history[:-256]
            self.cv.notify_all()
        if self.verbose:
            print(json.dumps(self.current, separators=(",", ":")), flush=True)

    def after(self, serial):
        with self.cv:
            self.cv.wait_for(lambda: self.current["serial"] != serial, timeout=8)
            return self.current

    def valid(self):
        with self.cv:
            if self.inputs and not self.inputs.current():
                self.publish({"status": "superseded"})
            return self.current, self.bundle

    def read(self, process, route, web, binaries):
        try:
            for line in process.stdout:
                event = json.loads(line)
                base = {"generation": event["generation"], "worker": event.get("worker"),
                        "entry": event.get("entryHash"), "workerUs": event.get("elapsedUs")}
                if event.get("superseded"):
                    self.publish(dict(base, status="superseded"))
                elif "pending" in event:
                    self.publish(dict(base, status="building"))
                elif not event.get("ok"):
                    self.publish(dict(base, status="error", error=event.get("error", "build failed")))
                else:
                    try:
                        inputs = Sources(event, binaries)
                        data, key = self.package(event, route, web, inputs, self.cache)
                    except Superseded:
                        self.publish(dict(base, status="superseded"))
                        continue
                    except (ValueError, OSError, KeyError, OverflowError, TypeError) as error:
                        self.publish(dict(base, status="error", error=str(error)))
                        continue
                    self.publish(dict(base, status="ready", build=data["build"],
                                      shell=key, linkUs=event["linkUs"],
                                      scanoutUs=event["result"]["scanoutUs"],
                                      cartridgeUs=event["result"]["cartridgeUs"]), data, inputs)
            self.publish({"status": "error", "error": "compiler watch stopped"})
        except Exception as exc:
            self.publish({"status": "error", "error": str(exc)})


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_bytes(self, data, mime="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; "
                         "worker-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        url = urlsplit(self.path)
        name = url.path[1:] or "index.html"
        revisions = self.server.revisions
        if name == "changes":
            raw = parse_qs(url.query).get("after", ["-1"])[0]
            if not raw.isdecimal() or len(raw) > 19:
                raw = "-1"
            revisions.after(int(raw))
            return self.send_bytes(json.dumps(revisions.valid()[0]).encode())
        if name == "bundle":
            current, revision = revisions.valid()
            requested = parse_qs(url.query).get("serial", [""])[0]
            if revision is None or requested != str(current["serial"]):
                return self.send_bytes(b"{}", code=409)
            return self.send_bytes(json.dumps(revision, separators=(",", ":")).encode())
        if name.startswith("shell/"):
            _, key, *rest = name.split("/", 2)
            resource = rest[0] if rest else ""
            with revisions.cv:
                data = revisions.shells.get(key, {}).get(resource)
            if data is None:
                return self.send_error(404)
            return self.send_bytes(data, mimetypes.guess_type(resource)[0] or "text/plain")
        if name == "index.html":
            try:
                key, snapshot = revisions.shell(self.server.web)
            except (OSError, ValueError):
                return self.send_error(503)
            # Serve the page and its module graph from one immutable shell.
            html = snapshot[revisions.names[0]].replace(b'"./', f'"./shell/{key}/'.encode())
            return self.send_bytes(html, "text/html; charset=utf-8")
        self.send_error(404)


def supervise(revisions, stop, args, route, web, binaries):
    while not stop.is_set():
        try:
            with subprocess.Popen(args, cwd=ROOT, stdout=subprocess.PIPE, text=True) as worker:
                reader = Thread(target=revisions.read, args=(worker, route, web, binaries), daemon=True)
                reader.start()
                while reader.is_alive() and not stop.wait(.05):
                    pass
                if worker.poll() is None:
                    worker.terminate()
                try:
                    worker.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
                reader.join()
        except OSError as error:
            revisions.publish({"status": "error", "error": str(error)})
        if not stop.wait(.25):
            revisions.publish({"status": "starting"})


def launch(port, width, height):
    """The interactive player has exactly one cartridge and one module graph."""
    return _serve(port, width, height, ENTRY, ROUTE, WEB, Handler, STATIC, pack, True)


def probe_server(width, height, entry, route, web, handler, names=STATIC, package=pack):
    """Disposable local tests only. No user-selected port or production assets."""
    if web.resolve() == WEB.resolve() or handler is Handler:
        raise ValueError("Probes need a disposable test directory and handler")
    return _serve(0, width, height, entry, route, web, handler, names, package, False)


@contextmanager
def _serve(port, width, height, entry, route, web, handler, names, package, verbose):
    check_tree()
    cli, oracle = CLI, ORACLE
    headless = width is None and height is None
    if headless:
        from v2_watershed import FILES, package as state_only
        if port != 0 or names != FILES or package is not state_only or web == WEB:
            raise ValueError("Only the isolated catchment state test may omit a view")
    else:
        if names != STATIC or package is not pack:
            raise ValueError("Only the compiler-generated Wrela view can be served")
        check_shell({name: (web/name).read_bytes() for name in STATIC}, web)
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.revisions = Revisions(verbose, names, package)
    server.web = web
    args = [cli, "watch", entry, "--events", "--oracle", oracle, "--verify"]
    if headless:
        args.append("cartridge")
    else:
        from v2_watershed import CLOCK
        args.extend(["view", "--shape", "gallery", "--width", str(width), "--height", str(height)])
        args.extend(["--asset", CLOCK])
    for asset in [route, *(web / name for name in names)]:
        args.extend(["--asset", asset])
    stop = Event()
    with server:
        manager = Thread(target=supervise, daemon=True,
                         args=(server.revisions, stop, args, route, web, [cli, oracle]))
        manager.start()
        http = Thread(target=server.serve_forever, daemon=True)
        http.start()
        try:
            yield server
        finally:
            stop.set()
            server.shutdown()
            manager.join()
            http.join()


def main(default_port=8042):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=default_port)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    args = parser.parse_args()
    with launch(args.port, args.width, args.height) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            while True:
                time.sleep(60)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
