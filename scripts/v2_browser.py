#!/usr/bin/env python3
"""Exercise the repository loader in local headless Chrome, without a server."""
import base64
import json
import os
from pathlib import Path
import subprocess
import tempfile

from v2_matrix import ROOT, digest, run

BROWSER = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def data(path):
    return base64.b64encode(path.read_bytes()).decode("ascii")


def check(folder, path):
    wasm = folder / "Main.wasm"
    build, _ = run("build", path, "--target", "v2", "--out", wasm)
    if build.returncode:
        raise RuntimeError(build.stderr)
    expected = folder / "reference"
    verdict, _ = run("run", path, "--ticks", "2", "--verify", "tiled", "--out", expected)
    if verdict.returncode:
        raise RuntimeError(verdict.stderr)
    frame = json.loads(verdict.stdout)
    if frame["sram"]["boundariesCompared"] != 2 or not frame["hardwareExecuted"]:
        raise RuntimeError("missing hardware observation")
    worker = ROOT / "crates/wrela-web/web/worker.js"
    page = folder / "index.html"
    page.write_text(f"""<!doctype html><body>pending<script type="module">
      import {{instantiateV2}} from 'data:text/javascript;base64,{data(worker)}'
      const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0))
      try {{
        const wasm = bytes('{data(wasm)}')
        const manifest = new TextDecoder().decode(bytes('{data(wasm.with_suffix(".manifest.json"))}'))
        const initial = bytes('{data(wasm.with_suffix(".state"))}')
        const expected = bytes('{data(expected)}')
        const world = await instantiateV2(manifest, wasm, initial)
        world.tick()
        world.tick()
        const got = world.state()
        const diff = got.findIndex((x,i) => x !== expected[i])
        if (got.length !== expected.length || diff !== -1 || got[0] !== 2) {{
          throw Error('state mismatch at byte ' + diff)
        }}
        wasm[wasm.length-1] ^= 1
        let blocked = false
        try {{ await instantiateV2(manifest,wasm,initial) }}
        catch (e) {{ blocked = e.message.includes('manifest disagree') }}
        if (!blocked) throw Error('changed binary was not rejected at load')
        document.body.textContent = 'verified'
      }} catch(e) {{ document.body.textContent = String(e) }}
    </script>""")
    browser = subprocess.run([BROWSER, "--headless", "--no-first-run", "--disable-background-networking",
                              "--user-data-dir=" + str(folder/"profile"), "--virtual-time-budget=10000",
                              "--dump-dom", page.as_uri()], text=True, capture_output=True, timeout=60)
    if browser.returncode or "<body>verified</body>" not in browser.stdout:
        raise RuntimeError((browser.stdout[:200], browser.stderr[-300:]))
    print(json.dumps({"world": path.stem, "wasm": digest(wasm), "state": digest(expected),
                      "loader": digest(worker), "ticks": 2, "mutantRejected": True,
                      "browser": subprocess.check_output([BROWSER, "--version"], text=True).strip()}))


if __name__ == "__main__":
    for name in ("SimWorld", "EmbodiedWorld"):
        with tempfile.TemporaryDirectory() as folder:
            check(Path(folder), ROOT / f"cartridges/showcase/{name}.Wrela")
