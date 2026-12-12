#!/bin/sh
# End-to-end CLI smoke tests for wrela-oracle (Phase 8 gate, Lean side).
# Requires: built executable at .lake/build/bin/wrela-oracle and python3.
set -eu
cd "$(dirname "$0")"
EXE=${EXE:-./.lake/build/bin/wrela-oracle}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
fail() { echo "FAIL: $1" >&2; exit 1; }

# gen emits JSON lines with source/state/input
"$EXE" gen --seed 7 --count 3 --depth 4 > "$TMP/gen.jsonl" || fail "gen exit"
python3 - "$TMP/gen.jsonl" <<'PYEOF'
import json, sys
objs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
assert len(objs) == 3, objs
for o in objs:
    assert set(o) == {"seed", "coreCode", "source", "state", "input"}, o.keys()
    assert len(o["state"]) == 2048 and len(o["input"]) == 2048
print("ok gen")
PYEOF

# parse-check accepts a hand-written program, rejects garbage
printf '@pure fn f(x : i32) -> i32 { return x; }\n' > "$TMP/ok.wrela"
"$EXE" parse-check --source "$TMP/ok.wrela" > "$TMP/pc.json" || fail "parse-check ok exit"
grep -q '"ok":true' "$TMP/pc.json" || fail "parse-check ok body"
printf 'not a program @@@\n' > "$TMP/bad.wrela"
if "$EXE" parse-check --source "$TMP/bad.wrela" > "$TMP/pcb.json"; then
  fail "parse-check bad should exit nonzero"
fi
grep -q '"ok":false' "$TMP/pcb.json" || fail "parse-check bad body"
echo "ok parse-check"

# eval is deterministic and reports masks
printf '@step fn step() { state[0] = 42; }\n' > "$TMP/step.wrela"
head -c 1024 /dev/zero > "$TMP/zero.bin"
"$EXE" eval --source "$TMP/step.wrela" --state "$TMP/zero.bin" \
  --input "$TMP/zero.bin" > "$TMP/e1.json" || fail "eval exit"
"$EXE" eval --source "$TMP/step.wrela" --state "$TMP/zero.bin" \
  --input "$TMP/zero.bin" > "$TMP/e2.json" || fail "eval exit 2"
cmp "$TMP/e1.json" "$TMP/e2.json" || fail "eval determinism"
grep -q '"stateHash":' "$TMP/e1.json" || fail "eval stateHash"
grep -q '"semanticCov":' "$TMP/e1.json" || fail "eval semanticCov"
echo "ok eval"

# verify: proof path for rev, sabotage rejected
python3 - "$TMP" <<'PYEOF'
import pathlib, re, sys
tmp = pathlib.Path(sys.argv[1])
src = pathlib.Path("WrelaSpec/WasmAudit.lean").read_text()
m = re.search(r"def revWasmBytes : List UInt8 :=\s*\[(.*?)\]\n", src, re.S)
nums = [int(x, 0) for x in re.findall(r"0x[0-9a-fA-F]+|\d+", m.group(1))]
(tmp / "rev.wasm").write_bytes(bytes(nums))
bad = bytearray(bytes(nums)); bad[-2] = 0x71
(tmp / "rev_bad.wasm").write_bytes(bytes(bad))
(tmp / "rev.wrela").write_text(
    "@pure fn rev(x : i32) -> i32 { return x ^ 23130; }\n")
print("ok fixtures")
PYEOF
"$EXE" verify --source "$TMP/rev.wrela" --wasm "$TMP/rev.wasm" \
  --fn rev > "$TMP/v.json" || fail "verify rev exit"
grep -q '"mode":"proof"' "$TMP/v.json" || fail "verify rev mode"
if "$EXE" verify --source "$TMP/rev.wrela" --wasm "$TMP/rev_bad.wasm" \
    --fn rev > "$TMP/vb.json"; then
  fail "verify sabotaged wasm should exit nonzero"
fi
echo "ok verify"

# verify clamp proof path (negated literals recognized)
python3 - "$TMP" <<'PYEOF'
import pathlib, re, sys
tmp = pathlib.Path(sys.argv[1])
src = pathlib.Path("WrelaSpec/Validate.lean").read_text()
m = re.search(r"def clampBytes : List UInt8 :=\s*\[(.*?)\]", src, re.S)
nums = [int(x, 0) for x in re.findall(r"0x[0-9a-fA-F]+|\d+", m.group(1))]
(tmp / "clamp.wasm").write_bytes(bytes(nums))
(tmp / "clamp.wrela").write_text(
    "@pure fn clamp(x : i32) -> i32 { let r : i32 = -100; "
    "if (-100 < x) { r = x; } if (100 < r) { r = 100; } return r; }\n")
print("ok clamp fixtures")
PYEOF
"$EXE" verify --source "$TMP/clamp.wrela" --wasm "$TMP/clamp.wasm" \
  --fn clamp > "$TMP/vc.json" || fail "verify clamp exit"
grep -q '"mode":"proof"' "$TMP/vc.json" || fail "verify clamp mode"
echo "ok verify clamp"

# worker protocol
python3 - "$TMP" <<'PYEOF'
import pathlib, sys
tmp = pathlib.Path(sys.argv[1])
src = (tmp / "step.wrela").read_bytes().hex()
zero = "00" * 1024
(tmp / "worker.in").write_text(f"eval {src} {zero} {zero}\nquit\n")
print("ok worker fixtures")
PYEOF
"$EXE" worker < "$TMP/worker.in" > "$TMP/w.jsonl" || fail "worker exit"
grep -q '"ok":true' "$TMP/w.jsonl" || fail "worker eval body"
python3 - "$EXE" <<'PYEOF'
import subprocess, sys, time
p = subprocess.Popen([sys.argv[1], "worker"], stdin=subprocess.PIPE,
                     stdout=subprocess.PIPE, text=True)
p.stdin.write("quit\n"); p.stdin.flush()
try:
    rc = p.wait(timeout=5)
except subprocess.TimeoutExpired:
    p.kill()
    print("FAIL: worker quit did not exit promptly", file=sys.stderr)
    sys.exit(1)
assert rc == 0, rc
print("ok worker quit")
PYEOF
echo "ok worker"

echo "all CLI tests passed"
