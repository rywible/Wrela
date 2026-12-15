"""Reproduce the pinned offline reference pack. No network in the player."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "cartridges/bench_v2/northlight_materials.json"
CACHE = ROOT / "target/northlight"


def verified(item, data):
    if len(data) != item.get("size", len(data)) or hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError("Reference bytes changed for " + item.get("file", item.get("source", "?")))
    return data


def fetch(url):
    return subprocess.run(["curl", "--fail", "--silent", "--show-error", "--retry", "2",
                           "--max-time", "90", "--proto", "=https", "-A",
                           "WrelaFrontier/0.1 (offline material ingest)", url],
                          capture_output=True, check=True).stdout


def store(item, data):
    verified(item, data)
    with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as f:
        f.write(data)
    os.replace(f.name, CACHE / item["file"])


def library(offline=True):
    lock = json.loads(LOCK.read_bytes())
    if lock["version"] != 1 or "renderer" in lock:
        raise ValueError("Unknown offline material format")
    CACHE.mkdir(parents=True, exist_ok=True)
    maps = []
    for material in [*lock["assets"].values(), *lock.get("models", {}).values()]:
        if material["license"] != "CC0-1.0" or not material["source"].startswith("https://polyhaven.com/a/"):
            raise ValueError("Unknown scan license")
        maps.extend((material["maps"] if "maps" in material else material["files"]).values())
    files = maps
    if len(set(item["file"] for item in files)) != len(files):
        raise ValueError("Duplicate reference entry")
    for item in files:
        if Path(item["file"]).name != item["file"] or Path(item["file"]).suffix not in {".jpg", ".png", ".hdr", ".gltf", ".bin", ".exr"}:
            raise ValueError("Bad asset name")
    if not offline:
        def download(item):
            if not item["url"].startswith("https://dl.polyhaven.org/file/ph-assets/"):
                raise ValueError("Unknown asset service")
            if not (CACHE / item["file"]).exists():
                store(item, fetch(item["url"]))
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(download, maps))
    data = {}
    for item in files:
        name = item["file"]
        if not (CACHE / name).exists():
            raise FileNotFoundError(f"Missing {name}. Run python3 -B scripts/v2_materials.py --fetch")
        data[name] = verified(item, (CACHE / name).read_bytes())
    return data


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--fetch", action="store_true", help="Acquire missing files from pinned sources")
    data = library(not args.parse_args().fetch)
    print(f"Verified {len(data)} offline files, {sum(map(len, data.values()))} bytes")
