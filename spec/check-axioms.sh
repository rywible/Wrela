#!/usr/bin/env bash
# Phase 2 CI Axiom Gate for WrelaSpec.
# Verifies:
#   1. Zero forbidden TCB constructs (sorry, admit, custom axiom, Float,
#      native_decide, unsafe, partial, opaque, extern, implemented_by) in
#      non-comment Lean code across spec/WrelaSpec/.
#   2. spec/WrelaSpec/Audit.lean compiles cleanly.
#   3. Every #print axioms theorem in Audit.lean depends ONLY on a subset of
#      {propext, Quot.sound, Classical.choice}.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "[1/3] Checking TCB hygiene across WrelaSpec/..."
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
            elif c == '"':
                in_str = True
                out.append('"')
                i += 1
            else:
                out.append(c)
                i += 1
    return "".join(out)

pat = re.compile(
    r"(?:^|[^A-Za-z0-9_])(sorry|admit|native_decide|Float|unsafe|partial|opaque|extern|implemented_by)(?:[^A-Za-z0-9_]|$)"
    r"|^\s*axiom\b"
)

hits = []
for path in sorted(glob.glob("WrelaSpec/*.lean")):
    if path.endswith("Audit.lean"):
        continue
    with open(path, "r", encoding="utf-8") as f:
        cleaned = strip_lean_comments(f.read())
    for lineno, line in enumerate(cleaned.splitlines(), 1):
        m = pat.search(line)
        if m:
            hits.append((path, lineno, m.group(0).strip(), line.strip()))

if hits:
    for path, lineno, tok, line in hits:
        print(f"FAIL: {path}:{lineno}: forbidden TCB token {tok!r}: {line}", file=sys.stderr)
    sys.exit(1)

print("  ok: TCB hygiene clean across all WrelaSpec/*.lean files")
PY

echo "[2/3] Running Lean axiom audit on WrelaSpec/Audit.lean..."
AUDIT_OUT="$(lake env lean WrelaSpec/Audit.lean 2>&1)"

echo "[3/3] Checking axiom footprints against {propext, Quot.sound, Classical.choice}..."
python3 - "$AUDIT_OUT" <<'PY'
import re, sys

text = sys.argv[1]
allowed = {"propext", "Quot.sound", "Classical.choice"}
seen = 0
bad = []

for line in text.splitlines():
    m_none = re.match(r"^'([^']+)' does not depend on any axioms$", line.strip())
    if m_none:
        seen += 1
        continue
    m = re.match(r"^'([^']+)' depends on axioms: \[([^\]]*)\]$", line.strip())
    if m:
        seen += 1
        thm = m.group(1)
        axs = [a.strip() for a in m.group(2).split(",") if a.strip()]
        extra = [a for a in axs if a not in allowed]
        if extra:
            bad.append((thm, extra))

if seen < 35:
    print(f"FAIL: expected at least 35 audited theorems, saw {seen}", file=sys.stderr)
    print(text, file=sys.stderr)
    sys.exit(1)

if bad:
    for thm, extra in bad:
        print(f"FAIL: {thm} uses disallowed axioms: {extra}", file=sys.stderr)
    sys.exit(1)

print(f"  ok: {seen} top-level theorems verified; all axioms subset of {{propext, Quot.sound, Classical.choice}}")
PY
