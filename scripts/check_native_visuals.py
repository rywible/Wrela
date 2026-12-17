#!/usr/bin/env python3
"""Fail closed on changes to the reviewed Wrela presentation boundary."""
import hashlib
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
WEB = Path("crates/wrela-web/web")
STATIC = ("index.html", "worker.js", "walk.js", "walk-worker.js")
# No automatic blessing of the current checkout. Every change to executable
# browser code needs an explicit review of the new bytes and this allowlist.
PINS = {
    "crates/wrela-host/src/time_bridge.rs": "76ebe87d19b55b3d93dbf64d2d867bf6f138fd861cdc6b1cac149e4c62442bb2",
    "scripts/v2_browser.py": "b530f6e34e302dd4ff01764f680c5da8ecb5bdc4ec6fb76b3c6b91c820a1f07a",
    "scripts/v2_walk_test.py": "3ec7d0dfac6f1e40455c91a0fdf3726e6b8ec798394d8525ae4f07f8948135cc",
    "scripts/v2_watershed_test.py": "0452dba0f486ae8efc234d2035bf70ee63dbb74cb82ff12fb357de19b892ca93",
    "scripts/v2_watershed.py": "0920eb74952c4176fc9699b2b2e81c637f1336b759cc565d80273d68104e607b",
    "crates/wrela-web/archive.js": "68d74c4641d1ae68c28c1ca9eeae160b822bab825324cb7745e85ff098d8301d",
    "crates/wrela-web/web/index.html": "7542544ecc482ae03a79d3ad83b3df723a2485f3703bc3827f05b7f413157785",
    "crates/wrela-web/web/walk-worker.js": "19cc81130559a89b8819b0fba0899645e983ef1fd1031e1caa5c53eb23c195bb",
    "crates/wrela-web/web/walk.js": "dec61dfe3c9666f12d22f7fd362d621e0f7c82198e75869ed775e365f7a5668d",
    "crates/wrela-web/web/worker.js": "af107c051c4db98204819c66920bee04f2c8d503d4e9f0ccec7534c86061c65a",
    "scripts/v2_walk.py": "03b1ba98f2825f38f231683209bd5ae88d9984cad9fc980d88bb41e4e57be907",
    "scripts/v2_northlight.py": "346b7a3e799b021b01808bfe56145afb11006010085307a37d9f0f459b7c6e60",
    "scripts/v2_walk_pacing_test.mjs": "38167e20247ffb84d8faf7c99a7f0d183f287378afcffada8aafe78daf61188a",
    "scripts/v2_walk_probe.js": "1b4da76b3ead2630307e25da0c45bd24a01346c71d59f1eeb577caa9ec074e6c",
    "scripts/v2_watershed_probe.js": "f7203e8c397e9106558cfe1f97b8b672a3ea86046144c0e46a6c067589a6ed36",
    "scripts/v2_watershed_worker.js": "fbadb1683726dd21678ae488e743660b1e924006c30c31deafa93456634326db",
    "scripts/v2_solar_sites.mjs": "98a88259f6a5fe3c3af51f34f80d1189d2d03cc928aaa3af31069ed52ddd5b86",
    "scripts/v2_vector.mjs": "4b20f18345e6e68097a8a8a495908a8a9e720e7f7fd2b8718d3f2c2fc7c8e534",
}
FRONTEND = {".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".vue", ".svelte",
            ".html", ".htm", ".css", ".scss", ".svg", ".wgsl", ".glsl", ".vert",
            ".frag", ".metal", ".hlsl", ".spv", ".wasm", ".wat"}
FOREIGN = re.compile(
    rb"<(?:img|svg|style|video|link|iframe|object|picture|div|p|span|button)\b"
    rb"|@(?:compute|fragment|vertex)\b"
    rb"|\b(?:three\.js|THREE\.|WebGL\w*|GLSL|ShaderMaterial|CanvasRenderingContext2D"
    rb"|OffscreenCanvasRenderingContext2D|createRenderPipeline\w*|beginRenderPass"
    rb"|createElement(?:NS)?|appendChild|textContent|style|drawImage|fillRect|strokeRect"
    rb"|createImageBitmap|transferFromImageBitmap|copyExternalImageToTexture|writeTexture"
    rb"|fillText|putImageData|innerHTML|insertAdjacentHTML)\b"
    rb"""|["']three["'/]|getContext\s*\(\s*['"](?:2d|webgl2?)['"]""", re.I)
# Catch previews smuggled into a launcher as a string instead of a .js file.
EMBEDDED = re.compile(
    rb"<(?:script|canvas|style|html|!doctype\s+html|iframe|svg)\b|document\."
    rb"|\.getContext\s*\(|createShaderModule|createRenderPipeline|\bWebGL\w*\b"
    rb"""|["']three["'/]|\bTHREE\.[A-Za-z]|\bImageDraw\b""", re.I)
HOST_SOURCES = {".py", ".sh", ".rs", ".swift", ".c", ".cpp", ".m", ".mm", ".rb", ".go"}
GUARD_FILES = {"scripts/check_native_visuals.py", "scripts/native_visuals_test.py"}


def check_pin(name, data):
    if name not in PINS or hashlib.sha256(data).hexdigest() != PINS[name]:
        raise ValueError(f"Unreviewed presentation code: {name}. Author visuals in .Wrela.")


def check_shell(snapshot, directory=None):
    if set(snapshot) != set(STATIC):
        raise ValueError("Unexpected Wrela shell module")
    if directory is not None:
        if directory.is_symlink() or {p.name for p in directory.iterdir()} != set(STATIC):
            raise ValueError("Only the pinned host files may live in the browser directory")
        if any((directory / name).is_symlink() for name in STATIC):
            raise ValueError("Shell symlinks are forbidden")
    for name, data in snapshot.items():
        if FOREIGN.search(data):
            raise ValueError(f"Host rendering is forbidden in {name}")
        check_pin(str(WEB/name), data)
    for name, data in snapshot.items():
        if name != "walk-worker.js" and b"createShaderModule" in data:
            raise ValueError("Only the display adapter may load the compiler artifact")
    worker = snapshot["walk-worker.js"]
    if worker.count(b"createShaderModule") != 1 or worker.count(
            b"createShaderModule({code:decoder.decode(bundle.data.shader)})") != 1:
        raise ValueError("Scanout must use the unmodified compiler artifact")


def check_tree(root=ROOT):
    web = root/WEB
    check_shell({name:(web/name).read_bytes() for name in STATIC}, web)
    for name in PINS:
        path = root/name
        if path.is_symlink():
            raise ValueError(f"Unexpected link: {name}")
        blob = path.read_bytes()
        check_pin(name, blob)
        if path.suffix in {".js", ".mjs"} and path.parent != web:
            if FOREIGN.search(blob) or b"createShaderModule" in blob:
                raise ValueError(f"Auxiliary scripts cannot draw frames: {name}")
    for base, dirs, filenames in os.walk(root):
        relative = Path(base).relative_to(root)
        dirs[:] = [d for d in dirs if relative/d not in
                   (Path(".git"), Path("target"), Path("spec/.lake")) and d != "__pycache__"]
        for name in filenames:
            path = relative/name
            if str(path) in PINS or str(path) in GUARD_FILES:
                continue
            if path.suffix.lower() in HOST_SOURCES and EMBEDDED.search((root/path).read_bytes()):
                raise ValueError(f"Embedded browser source in {path}")
            if path.suffix.lower() in FRONTEND:
                raise ValueError(f"Unexpected browser or shader source: {path}")


if __name__ == "__main__":
    check_tree()
    print("Checked native Wrela browser boundary")
