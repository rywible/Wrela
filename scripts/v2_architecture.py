#!/usr/bin/env python3
"""Check structural boundaries and retained Lean statements. Compare two complete source pins."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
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

# Permanent Hard TCB-Only Rust Lock (AGENTS.md Principle 2 / #647 / #666):
# ONLY irreducible host TCB `.rs` files may exist under `crates/*/src/`.
# Adding ANY non-TCB `.rs` file anywhere under `crates/*/src/` fails CI immediately.
TCB_RUST_SRC_ALLOWLIST = frozenset({
    "crates/wrela-abi/src/lib.rs",
    "crates/wrela-cli/src/dialogue_cmd.rs",
    "crates/wrela-cli/src/inspect.rs",
    "crates/wrela-cli/src/inspect/adjoint.rs",
    "crates/wrela-cli/src/inspect/advance.rs",
    "crates/wrela-cli/src/inspect/bench_v2.rs",
    "crates/wrela-cli/src/inspect/lens.rs",
    "crates/wrela-cli/src/inspect/observe.rs",
    "crates/wrela-cli/src/inspect/playback.rs",
    "crates/wrela-cli/src/inspect/replicas.rs",
    "crates/wrela-cli/src/inspect/sight.rs",
    "crates/wrela-cli/src/inspect/watch.rs",
    "crates/wrela-cli/src/lib.rs",
    "crates/wrela-cli/src/main.rs",
    "crates/wrela-cli/src/runner.rs",
    "crates/wrela-cli/src/spatial_cmd.rs",
    "crates/wrela-cli/src/spatial_runtime.rs",
    "crates/wrela-cli/src/train_cmd.rs",
    "crates/wrela-exec/src/main.rs",
    "crates/wrela-flash/src/chunk_pager.rs",
    "crates/wrela-flash/src/experiment_ledger.rs",
    "crates/wrela-flash/src/formula_codec.rs",
    "crates/wrela-flash/src/gutenberg_pack.rs",
    "crates/wrela-flash/src/lib.rs",
    "crates/wrela-gpu/src/audit.rs",
    "crates/wrela-gpu/src/formula_wgsl.rs",
    "crates/wrela-gpu/src/host.rs",
    "crates/wrela-gpu/src/lib.rs",
    "crates/wrela-gpu/src/mind_gpu.rs",
    "crates/wrela-gpu/src/par_dispatch.rs",
    "crates/wrela-gpu/src/scanout.rs",
    "crates/wrela-gpu/src/sdf_observe.rs",
    "crates/wrela-gpu/src/session.rs",
    "crates/wrela-gpu/src/session/operands.rs",
    "crates/wrela-host/src/archipelago.rs",
    "crates/wrela-host/src/bitslice_exec.rs",
    "crates/wrela-host/src/cache_verdict.rs",
    "crates/wrela-host/src/cartridge.rs",
    "crates/wrela-host/src/hashlife_dag.rs",
    "crates/wrela-host/src/landauer_godel.rs",
    "crates/wrela-host/src/lib.rs",
    "crates/wrela-host/src/lightcone_sched.rs",
    "crates/wrela-host/src/parareal_sched.rs",
    "crates/wrela-host/src/raw_clock.rs",
    "crates/wrela-host/src/spatial_os.rs",
    "crates/wrela-host/src/time_bridge.rs",
    "crates/wrela-host/src/time_schedule.rs",
    "crates/wrela-host/src/wmind04_io.rs",
    "crates/wrela-ivc/src/lib.rs",
    "crates/wrela-tune/src/asset_catalog.rs",
    "crates/wrela-tune/src/bench.rs",
    "crates/wrela-tune/src/botanical_oracle.rs",
    "crates/wrela-tune/src/compiler.rs",
    "crates/wrela-tune/src/cost.rs",
    "crates/wrela-tune/src/decl_dispatch.rs",
    "crates/wrela-tune/src/defect_cascade.rs",
    "crates/wrela-tune/src/distill.rs",
    "crates/wrela-tune/src/egraph.rs",
    "crates/wrela-tune/src/frontier_alg.rs",
    "crates/wrela-tune/src/frontier_geom.rs",
    "crates/wrela-tune/src/frontier_octonion.rs",
    "crates/wrela-tune/src/frontier_synth.rs",
    "crates/wrela-tune/src/generated_rules.rs",
    "crates/wrela-tune/src/gpu_miner.rs",
    "crates/wrela-tune/src/invariant_solver.rs",
    "crates/wrela-tune/src/landauer.rs",
    "crates/wrela-tune/src/leech_pga.rs",
    "crates/wrela-tune/src/lib.rs",
    "crates/wrela-tune/src/lightcone.rs",
    "crates/wrela-tune/src/main.rs",
    "crates/wrela-tune/src/micro_geo_exporter.rs",
    "crates/wrela-tune/src/net_cert.rs",
    "crates/wrela-tune/src/optical_miner.rs",
    "crates/wrela-tune/src/oracle.rs",
    "crates/wrela-tune/src/oracle_wire.rs",
    "crates/wrela-tune/src/photogrammetry_ingest.rs",
    "crates/wrela-tune/src/poly_tile.rs",
    "crates/wrela-tune/src/rvsdg.rs",
    "crates/wrela-tune/src/sheaf_mera.rs",
    "crates/wrela-tune/src/speculative.rs",
    "crates/wrela-tune/src/ssm_jepa_miner.rs",
    "crates/wrela-tune/src/superopt.rs",
    "crates/wrela-tune/src/world.rs",
    "crates/wrela-tune/src/world/live.rs",
    "crates/wrela-tune/src/world/live/archive.rs",
    "crates/wrela-tune/src/world/tape.rs",
    "crates/wrela-web/src/dialogue_server.rs",
    "crates/wrela-web/src/lib.rs",
    "crates/wrela-web/src/main.rs",
})

# Frozen legacy TCB runtime files permitted to mention `@compute` / `@workgroup_size` in production code.
# STRICTLY ZERO allowed in `mind_gpu.rs` or any other/new `.rs` file.
LEGACY_TCB_WGSL_ALLOWLIST = frozenset({
    "crates/wrela-gpu/src/audit.rs",
    "crates/wrela-gpu/src/formula_wgsl.rs",
    "crates/wrela-gpu/src/host.rs",
    "crates/wrela-gpu/src/par_dispatch.rs",
    "crates/wrela-gpu/src/sdf_observe.rs",
    "crates/wrela-tune/src/gpu_miner.rs",
})

FORBIDDEN_RUST_SIDECAR_RE = re.compile(
    r"\b(?:real_mind|mill_ambiguity|dialogue_channel|fused_window|async_horizon|"
    r"k_hypernet|MindGpuEngine|northlight_v[0-9a-zA-Z_]*_assets)\b"
    r"|(?<![\"/])\bAgentMindV2\b(?!(?:\.Wrela|\"))"
)
WGSL_SHADER_ATTR_RE = re.compile(r"@compute\b|@workgroup_size\b")
RUST_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
RUST_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
RUST_CFG_TEST_MOD_RE = re.compile(r"(?m)^#\[cfg\(test\)\]\s*\n\s*(?:pub\s+)?mod\s+tests\b")


def strip_rust_comments(text):
    return RUST_LINE_COMMENT_RE.sub("", RUST_BLOCK_COMMENT_RE.sub("", text))


def strip_rust_cfg_test_tail(text):
    m = RUST_CFG_TEST_MOD_RE.search(text)
    return text[:m.start()] if m else text


def check_tcb_rust_lock(root=ROOT):
    """Enforce AGENTS.md Principle 2 Permanent Hard TCB-Only Rust Lock."""
    crates_dir = Path(root) / "crates"
    if not crates_dir.is_dir():
        return
    unlisted_src = []
    forbidden_refs = []
    unauthorized_wgsl = []
    for folder, dirs, files in os.walk(crates_dir):
        dirs[:] = sorted(d for d in dirs if d != "target")
        for filename in sorted(files):
            if not filename.endswith(".rs"):
                continue
            path = Path(folder) / filename
            rel = path.relative_to(root).as_posix()
            parts = path.relative_to(crates_dir).parts
            in_crate_src = len(parts) >= 3 and parts[1] == "src"
            if in_crate_src and rel not in TCB_RUST_SRC_ALLOWLIST:
                unlisted_src.append(rel)
            raw = path.read_text(encoding="utf-8")
            code = strip_rust_comments(raw)
            m_ref = FORBIDDEN_RUST_SIDECAR_RE.search(code)
            if m_ref:
                forbidden_refs.append((rel, m_ref.group(0)))
            if in_crate_src and rel not in LEGACY_TCB_WGSL_ALLOWLIST:
                prod_code = strip_rust_cfg_test_tail(code)
                m_wgsl = WGSL_SHADER_ATTR_RE.search(prod_code)
                if m_wgsl:
                    unauthorized_wgsl.append((rel, m_wgsl.group(0)))
    require(not unlisted_src,
            ("TCB-only Rust lock violation: unauthorized .rs file(s) under crates/*/src/", unlisted_src[:10]))
    require(not forbidden_refs,
            ("TCB-only Rust lock violation: forbidden deleted sidecar reference(s) in crates/", forbidden_refs[:10]))
    require(not unauthorized_wgsl,
            ("TCB-only Rust lock violation: hand-written WGSL shader attribute(s) outside frozen legacy TCB list",
             unauthorized_wgsl[:10]))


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
    check_tcb_rust_lock(ROOT)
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
