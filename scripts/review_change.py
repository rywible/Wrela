#!/usr/bin/env python3
"""Run a fresh comparison on a disposable reviewer-controlled installation.

Copy this file from the trusted baseline. Run it outside the candidate checkout
with python3 -I. This is a comparison tool, not an execution sandbox.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def protected(name):
    return (name.startswith(("scripts/", "docs/", "spec/WrelaSpec/Audit.", "spec/WrelaArchitecture.",
            "spec/WrelaVerify/Architecture.", "spec/obligations.", "spec/check-axioms", "spec/lakefile.",
            "spec/WrelaVerify/Obligation.", "spec/WrelaVerify/Discrimination.", "spec/WrelaDiscriminate.",
            "spec/WrelaVerify/Evidence.", "spec/test-cli.", ".cargo/", "cartridges/witness/"))
            or "/tests/" in name or name.endswith(("Smoke.lean", "Cargo.toml", "Cargo.lock",
                                                   "build.rs", "lean-toolchain", "lake-manifest.json")))


def verify_controls(root, files):
    protected_paths = {p for p in files if protected(p)}
    require("scripts/v2_architecture.py" in protected_paths and "spec/obligations.tsv" in protected_paths,
            "missing controls in baseline")
    for rel in sorted(protected_paths):
        path = (root / rel).resolve()
        require(path.is_relative_to(root) and sha(path.read_bytes()) == files[rel],
                f"control changed, independent review and new pin required: {rel}")
    for folder in ("scripts", "spec", "crates", "cartridges", ".cargo", "docs"):
        for parent, dirs, names in os.walk(root / folder):
            dirs[:] = [d for d in dirs if d not in ("target", ".lake", "__pycache__")]
            for file in names:
                if file.endswith((".olean", ".ilean", ".pyc", ".DS_Store")):
                    continue
                rel = str((Path(parent)/file).relative_to(root))
                require(not protected(rel) or rel in protected_paths, f"new control: {rel}")


def measured(report):
    require(report.pop("checksum") == sha(json.dumps(report, sort_keys=True, separators=(",", ":"),
                                                    allow_nan=False).encode()), "invalid report checksum")
    require(report["hardware"] is True and report["families"], "hardware comparison required")
    # Installations may differ. Compare all source pins, every trial and every
    # measured result. Retain both sets of machine identities in the raw reports.
    for item in ("host", "target/debug/wrela", "target/debug/wrela-exec",
                 "spec/.lake/build/bin/wrela-oracle", "spec/.lake/build/bin/wrela-discriminate"):
        del report["inputs"]["shared"][item]
    return report


def load_bundle(directory):
    receipt = json.loads((directory/"change.json").read_bytes())
    raw = (directory/"experiments.json").read_bytes()
    require(receipt.pop("experiments") == sha(raw), "damaged experiment bundle")
    report = json.loads(raw)
    require(not receipt["reviewChanges"] and receipt["changed"], "control changes need separate review")
    return receipt, measured(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "bundle", "checkout"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--pin", required=True)
    args = parser.parse_args()
    base = args.base.resolve()
    root = args.checkout.resolve()
    raw = base.read_bytes()
    require(sha(raw) == args.pin, "baseline digest mismatch")
    require(not Path(__file__).resolve().is_relative_to(root), "run the trusted copy from outside the checkout")
    require(not base.is_relative_to(root), "keep the trusted baseline outside the checkout")
    files = json.loads(raw)["files"]
    require(sha(Path(__file__).read_bytes()) == files["scripts/review_change.py"],
            "reviewer does not match pinned version")
    verify_controls(root, files)
    claimed, results = load_bundle(args.bundle)
    require(claimed["base"] == args.pin, "different starting point")
    with tempfile.TemporaryDirectory() as tmp:
        fresh = Path(tmp)/"fresh"
        subprocess.run([sys.executable, "-B", "scripts/v2_architecture.py", "--base", base,
                        "--pin", args.pin, "--intent", claimed["intent"], "--hardware",
                        "--out", fresh], cwd=root, check=True)
        actual, runs = load_bundle(fresh)
        verify_controls(root, files)
        require(claimed == actual and results == runs, "fresh change or measurements differ")
    print("Reproduced the scoped change and hardware trials. Independent verdict pending.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as err:
        raise SystemExit(f"Review blocked: {err}") from err
