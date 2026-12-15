#!/usr/bin/env python3
"""Check structural boundaries and retained Lean statements. Compare two complete source pins."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from review_change import protected
from v2_matrix import ROOT, digest
from v2_evidence import checksum
from v2_seam import require

SPEC = ROOT / "spec"
LOCK = SPEC / "obligations.tsv"
FORMAT = "wrela/change/1"
# Direct internal dependencies, including build, optional, target and dev edges.
# The outer CLI may exercise other front ends in its integration tests.
CRATES = {
    "abi": (0, []), "flash": (0, []), "ivc": (0, []),
    "host": (1, ["abi"]), "web": (1, ["abi", "flash", "ivc"]),
    "gpu": (2, ["abi", "host"]), "exec": (2, ["host"]),
    "tune": (3, ["gpu", "host"]),
    "cli": (4, ["host", "gpu", "tune", "flash", "ivc", "web"]),
}


def command(args, cwd=ROOT, env=None):
    proc = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True, timeout=900)
    if proc.returncode:
        raise RuntimeError((proc.stdout + proc.stderr)[-4000:])
    return proc.stdout


def crate_graph(packages):
    roots = {p["name"]: Path(p["manifest_path"]).resolve().parent for p in packages}
    require(len(roots) == len(packages) and set(roots) == {"wrela-"+n for n in CRATES},
            "workspace changed, classify every crate")
    result = []
    for p in packages:
        name = p["name"]
        rank, allowed = CRATES[name.removeprefix("wrela-")]
        require(roots[name] == ROOT/"crates"/name, ("moved crate", name))
        edges = set()
        for dep in p["dependencies"]:
            target = dep["name"]
            if not dep.get("path") and not target.startswith("wrela-"):
                continue
            require(target in roots and dep.get("path") and Path(dep["path"]).resolve() == roots[target]
                    and target.removeprefix("wrela-") in allowed, ("forbidden crate import", name, target))
            edges.add(target)
        result.append([name, [rank, sorted(edges)]])
    return result


def contracts(path):
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        name, ty = row.pop("name"), row.pop("type")
        require(name not in rows and row.pop("proposition") is True and ty, ("invalid statement", name))
        rows[name] = dict(row, signature=hashlib.sha256(ty.encode()).hexdigest())
    require(rows, "empty statement inventory")
    return rows


def lock_text(rows):
    return "".join(f"{name}\t{r['binders']}\t{r['signature']}\n" for name, r in sorted(rows.items()))


def retain(before, after):
    missing = sorted(before.keys() - after.keys())
    changed = [(k, before[k]["binders"], after[k]["binders"]) for k in sorted(before.keys() & after.keys())
               if any(before[k][field] != after[k][field] for field in ("signature", "binders"))]
    require(before and not missing and not changed,
            ("retained obligations failed", "missing", missing[:10],
             "changed (old and new binder counts)", changed[:10],
             "prove a stronger result under a new name and keep the previous theorem as a corollary"))


def check_lock(rows, proposal=None):
    frozen = {}
    for line in LOCK.read_text().splitlines():
        name, arity, key = line.split("\t")
        require(name not in frozen, ("duplicate obligation", name))
        frozen[name] = dict(binders=int(arity), signature=key)
    retain(frozen, rows)
    if proposal:
        with proposal.open("x") as f:
            f.write(lock_text(rows))
    else:
        require(frozen.keys() == rows.keys(), ("new audited names, review --propose output",
                                               sorted(rows.keys() - frozen.keys())[:10]))


def sources():
    paths = {ROOT / p for p in ("Cargo.toml", "Cargo.lock", ".gitignore", "README.md")}
    for directory in ("spec", "crates", "cartridges", "scripts", "docs", ".cargo"):
        for folder, dirs, files in os.walk(ROOT / directory):
            dirs[:] = [p for p in dirs if p not in ("target", ".lake", "__pycache__")]
            for filename in files:
                if not filename.endswith((".olean", ".ilean", ".pyc", ".DS_Store")):
                    paths.add(Path(folder) / filename)
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def inspect_tree(proposal=None):
    before = sources()
    meta = json.loads(command(["cargo", "metadata", "--locked", "--offline", "--no-deps",
                               "--format-version", "1"]))
    command(["lake", "build", "WrelaSpec.Audit"], cwd=SPEC)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        cargo, graph, types = (out / n for n in ("cargo", "graph", "types"))
        cargo.write_text(json.dumps(crate_graph(meta["packages"])))
        env = dict(os.environ, WRELA_CRATE_GRAPH=str(cargo), WRELA_GRAPH=str(graph),
                   WRELA_CONTRACTS=str(types))
        log = command(["lake", "env", "lean", "WrelaArchitecture.lean"], SPEC, env)
        for name in ("validated", "inhabited"):
            require(log.count(f"'ArchitectureProbe.{name}'") == 1, ("missing graph certificate", name))
        require("'ArchitectureProbe.validated' does not depend on any axioms" in log
                and "sorryAx" not in log, "graph certificate requires extra assumptions")
        print(log.strip(), flush=True)
        nodes = json.loads(graph.read_text())
        edges = {name: sorted(set(deps)) for name, (_, deps) in nodes}
        require(len(edges) == len(nodes) and all(set(ds) <= edges.keys() for ds in edges.values()),
                "incomplete graph")
        rows = contracts(types)
    require(before == sources(), "source changed during inspection")
    check_lock(rows, proposal)
    predicates = sum(k.startswith("@") for k in rows)
    print(f"{len(rows)-predicates} audited theorem types and {predicates} predicates checked", flush=True)
    return dict(files=before, edges=edges, contracts=rows)


def closure(edges, roots):
    seen, todo = set(), list(roots)
    while todo:
        node = todo.pop()
        if node not in seen:
            seen.add(node)
            todo.extend(edges.get(node, []))
    return seen


def redundant(edges):
    # Reachability only. A direct import can convey elaboration or visibility
    # behavior. Never delete one without recompiling and rechecking consumers.
    return [[k, dep] for k, ds in sorted(edges.items()) for dep in sorted(ds)
            if dep in closure(edges, set(ds) - {dep})]


def owner(path):
    p = Path(path)
    if path.startswith("cartridges/") and p.suffix == ".Wrela":
        return path.removeprefix("cartridges/")
    if path.startswith("crates/") and len(p.parts) > 2:
        return p.parts[1]
    if path.startswith("spec/") and p.suffix == ".lean":
        return ".".join(p.with_suffix("").parts[1:])
    return None


def delta(old, new):
    changed = sorted(p for p in old["files"].keys() | new["files"].keys()
                     if old["files"].get(p) != new["files"].get(p))
    retain(old["contracts"], new["contracts"])
    reverse, edges = {}, []
    for version in (old, new):
        direct = set()
        for k, ds in version["edges"].items():
            for dep in ds:
                reverse.setdefault(dep, set()).add(k)
                direct.add((k, dep))
        edges.append(direct)
    nodes = set(old["edges"]) | set(new["edges"])
    roots = {owner(p) for p in changed}
    roots.update(k for k, _ in edges[0] ^ edges[1])
    unknown = roots - nodes
    impacted = nodes if unknown else closure(reverse, roots)
    contracts_changed = [k for k, r in new["contracts"].items() if unknown or k not in old["contracts"]
                         or r["owner"] in impacted or impacted.intersection(r["uses"])]
    controls = [p for p in changed if protected(p)]
    return dict(changed=changed, addedEdges=sorted(edges[1]-edges[0]), removedEdges=sorted(edges[0]-edges[1]),
                affectedModules=sorted(impacted), broadInvalidation=bool(unknown),
                affectedTheorems=sorted(contracts_changed), reviewChanges=controls)


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True, separators=(",", ":"))
        f.write("\n")
    print(path, digest(path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    opts = p.add_mutually_exclusive_group()
    opts.add_argument("--impact", type=Path, help="fast advisory lookup in a previous snapshot")
    p.add_argument("--changed", nargs="+", help="repo-relative paths for --impact")
    opts.add_argument("--snapshot", type=Path, help="export a baseline to a new path outside the checkout")
    opts.add_argument("--propose", type=Path, help="export additive statement inventory for review")
    opts.add_argument("--base", type=Path, help="compare against a separately held snapshot")
    p.add_argument("--pin", help="SHA-256 of the separately held snapshot")
    p.add_argument("--intent", help="intended change")
    p.add_argument("--out", type=Path, help="new evidence directory outside the checkout")
    p.add_argument("--hardware", action="store_true", help="require hardware in change evidence")
    args = p.parse_args()
    for path in (args.snapshot, args.propose, args.out):
        if path and (path.exists() or path.resolve().is_relative_to(ROOT)):
            p.error("choose a new output path outside the checkout")
    if args.impact or args.changed:
        if not (args.impact and args.changed) or args.out or args.pin or args.hardware:
            p.error("use --impact SNAPSHOT --changed PATH ... for advisory lookup")
        old = json.loads(args.impact.read_text())
        require(old["format"] == FORMAT, "unknown baseline")
        changed = {str(Path(path)): None for path in args.changed}
        estimate = delta(old, dict(old, files={**old["files"], **changed}))
        print(json.dumps(dict(estimate, advisory=True)))
        return
    if args.base:
        if not (args.pin and args.intent and args.intent.strip() and args.out):
            p.error("--base requires --pin, --intent and --out")
        raw = args.base.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == args.pin, "baseline identity mismatch")
        base = json.loads(raw)
        require(base["format"] == FORMAT, "unknown baseline")
    elif args.pin or args.intent or args.out or args.hardware:
        p.error("change evidence requires --base")
    tree = inspect_tree(args.propose)
    if args.snapshot or args.base:
        print(command(["./check-axioms.sh"], SPEC).strip(), flush=True)
        require(tree["files"] == sources(), "source changed during audit")
    if args.snapshot:
        write(args.snapshot, dict(tree, format=FORMAT))
    if not args.base:
        return
    diff = delta(base, tree)
    require(diff["changed"], "empty change")
    args.out.mkdir()
    report = args.out / "experiments.json"
    cmd = [sys.executable, "-B", "scripts/v2_discriminate.py", "--report", str(report)]
    if args.hardware:
        cmd.append("--hardware")
    else:
        cmd.extend(["--changed", *diff["changed"]])
    subprocess.run(cmd, cwd=ROOT, check=True)
    require(tree["files"] == sources(), "sources changed during qualification")
    prior = {tuple(edge) for edge in redundant(base["edges"])}
    current = {tuple(edge) for edge in redundant(tree["edges"])}
    write(args.out / "change.json", dict(format=FORMAT, intent=args.intent, base=args.pin,
          candidate=checksum(tree), experiments=digest(report), **diff,
          newAlternateImportPaths=sorted(current-prior), removedAlternateImportPaths=sorted(prior-current),
          status="independent review required"))
    print("Provisional evidence only. Review changes:", diff["reviewChanges"])


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as e:
        raise SystemExit(f"Architecture check failed: {e}") from e
