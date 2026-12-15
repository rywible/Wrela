#!/usr/bin/env bash
# Phase 2 CI Axiom Gate for WrelaSpec.
# Verifies:
#   1. Zero forbidden TCB constructs (sorry, admit, axiom, constant, Float,
#      Float32, FloatArray, native_decide, unsafe, partial, opaque, extern,
#      implemented_by) in non-comment Lean code across Wrela libraries and executables.
#   2. spec/WrelaSpec/Audit.lean compiles cleanly with zero unexpected lines.
#   3. Every #print axioms theorem in Audit.lean depends ONLY on a subset of
#      {propext, Quot.sound, Classical.choice}.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "[1/3] Checking TCB hygiene across Wrela libraries and executables..."
python3 - <<'PY'
import glob, re, sys

def strip_lean_comments(src: str) -> str:
    out = []
    i = 0
    n = len(src)
    depth = 0
    in_str = False
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if depth > 0:
            if c == "/" and nxt == "-":
                depth += 1
                out.append("  ")
                i += 2
            elif c == "-" and nxt == "/":
                depth -= 1
                out.append("  ")
                i += 2
            else:
                out.append("\n" if c == "\n" else " ")
                i += 1
        elif in_str:
            if c == "\\" and i + 1 < n:
                out.append("  ")
                i += 2
            elif c == '"':
                in_str = False
                out.append('"')
                i += 1
            else:
                out.append("\n" if c == "\n" else " ")
                i += 1
        else:
            if c == "/" and nxt == "-":
                depth = 1
                out.append("  ")
                i += 2
            elif c == "-" and nxt == "-":
                while i < n and src[i] != "\n":
                    out.append(" ")
                    i += 1
            elif c == "'" and i + 2 < n and src[i + 1] != "'" and src[i + 1] != "\n":
                # Lean char literal: `'x'` or `'\x'` (must not toggle string state on `'"'`)
                if src[i + 1] == "\\" and i + 3 < n and src[i + 3] == "'":
                    out.append("    ")
                    i += 4
                elif src[i + 2] == "'":
                    out.append("   ")
                    i += 3
                else:
                    out.append(c)
                    i += 1
            elif c == '"':
                in_str = True
                out.append('"')
                i += 1
            else:
                out.append(c)
                i += 1
    return "".join(out)

# Match forbidden TCB keywords anywhere in non-comment code (including after
# modifiers like `private axiom`, `@[attr] axiom`, `constant`, `Float32`, `FloatArray`).
pat = re.compile(
    r"(?:^|[^A-Za-z0-9_])(sorry|admit|axiom|constant|native_decide|Float|Float32|FloatArray|unsafe|partial|opaque|extern|implemented_by)(?:[^A-Za-z0-9_]|$)"
)

lib_globs = ["Wrela*.lean", "Wrela*/**/*.lean"]
paths = sorted({p for g in lib_globs for p in glob.glob(g, recursive=True)})
hits = []
for path in paths:
    with open(path, "r", encoding="utf-8") as f:
        cleaned = strip_lean_comments(f.read())
    for lineno, line in enumerate(cleaned.splitlines(), 1):
        # Allow `#print axioms ...` directives in Audit.lean / Theorems.lean
        if re.match(r"^\s*#print\s+axioms\b", line):
            continue
        m = pat.search(line)
        if m:
            hits.append((path, lineno, m.group(1), line.strip()))

if hits:
    for path, lineno, tok, line in hits:
        print(f"FAIL: {path}:{lineno}: forbidden TCB token {tok!r}: {line}", file=sys.stderr)
    sys.exit(1)

print(f"  ok: TCB hygiene clean across all {len(paths)} Lean files in the Wrela libraries and executables")
PY

echo "[2/3] Running Lean axiom audit on WrelaSpec/Audit.lean..."
AUDIT_OUT="$(lake env lean WrelaSpec/Audit.lean 2>&1)"

echo "[3/3] Checking axiom footprints against {propext, Quot.sound, Classical.choice}..."
python3 - "$AUDIT_OUT" <<'PY'
import re, sys

text = sys.argv[1]
allowed = {"propext", "Quot.sound", "Classical.choice"}
seen_names = []
bad = []
unexpected = []

for raw_line in text.splitlines():
    line = raw_line.strip()
    if not line:
        continue
    m_none = re.match(r"^'([^']+)' does not depend on any axioms$", line)
    if m_none:
        seen_names.append(m_none.group(1))
        continue
    m = re.match(r"^'([^']+)' depends on axioms: \[([^\]]*)\]$", line)
    if m:
        thm = m.group(1)
        seen_names.append(thm)
        axs = [a.strip() for a in m.group(2).split(",") if a.strip()]
        extra = [a for a in axs if a not in allowed]
        if extra:
            bad.append((thm, extra))
        continue
    unexpected.append(line)

if unexpected:
    print("FAIL: unexpected output from Audit.lean:", file=sys.stderr)
    for u in unexpected:
        print("  ", u, file=sys.stderr)
    sys.exit(1)

seen = len(seen_names)
unique_seen = len(set(seen_names))
# Neither a duplicate nor a different theorem with the same count can
# replace a critical contract.
required = {
    "WrelaVerify.transferComponent_sound", "WrelaVerify.parLawCert_sound", "WrelaVerify.declaredSumLaw_sound",
    "WrelaVerify.certifiedLaw_observed", "WrelaVerify.decodedWasm_commitTrace",
    "WrelaIR.parGodelSwitch_sound", "WrelaIR.applyTuneSchedule_sem_invariant",
    "WrelaVerify.WordCode.scalar_binary",
    "WrelaVerify.WordCode.scalar_choose",
    "WrelaVerify.WordCode.vector_binary",
    "WrelaIR.ScheduledPar.no_shared_kernel",
    "WrelaIR.WordRegion.fastBinary_eq", "WrelaIR.observe_display_sensor", "WrelaIR.WordRegion.deferred_sum",
    "WrelaBackends.WasmRegs.run_eq", "WrelaVerify.ExecutionPlan.evalDecoded_shallow",
    "WrelaVerify.ExecutionPlan.emitted_schedule", "WrelaVerify.ExecutionPlan.checkCommit_sound",
    "WrelaIR.WordRegion.clockPeriod_sound", "WrelaIR.WordRegion.paired_gather", "WrelaIR.WordRegion.packed_blend", "WrelaVerify.ExecutionPlan.emitted_artifacts",
    "WrelaIR.WordRegion.intern_resolves", "WrelaIR.WordRegion.intern_value", "WrelaBackends.wideRoot_trial",
    "WrelaVerify.wrela_v2_end_to_end_sound",
}
missing = required.difference(seen_names)
if missing:
    sys.exit(f"FAIL: missing critical contracts {sorted(missing)}")
if seen != 576 or unique_seen != 576:
    print(f"FAIL: expected exactly 576 unique audited theorems in Audit.lean, saw {seen} ({unique_seen} unique)", file=sys.stderr)
    sys.exit(1)

if bad:
    for thm, extra in bad:
        print(f"FAIL: {thm} uses disallowed axioms: {extra}", file=sys.stderr)
    sys.exit(1)

print(f"  ok: {seen} curated top-level theorems verified; all axioms subset of {{propext, Quot.sound, Classical.choice}}")
PY
