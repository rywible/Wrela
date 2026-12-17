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

# Standalone V2 commands must not run or describe a world rejected by check.
python3 - "$EXE" "$TMP" <<'PYEOF'
import json, pathlib, subprocess, sys
exe, tmp = sys.argv[1], pathlib.Path(sys.argv[2])
src, dep = tmp / 'gate.Wrela', tmp / 'config.Wrela'
for imported in (False, True):
    checker = 'check-module' if imported else 'check-v2'
    args = ['--source', str(src)]
    if imported:
        args += ['--dep', f'config.Wrela={dep}']
    for max_step, fan_in, expected in [(4, 256, None), (16, 256, 'E9301'), (4, 2048, 'E9302')]:
        config = f"""
          step mind_lyapunov_radius() -> i32 {{ 768 }}
          step mind_clamp_abs() -> i32 {{ 1536 }}
          step mind_wd_shift() -> i32 {{ 7 }}
          step mind_max_step() -> i32 {{ {max_step} }}
          step mind_fan_in() -> i32 {{ {fan_in} }}
          step mind_input_rms() -> i32 {{ 2048 }}
          step mind_act_rail() -> i32 {{ 131072 }}
        """
        imports = ''
        if imported:
            dep.write_text('module Config<index D> {' + config + '}')
            imports = 'import "config.Wrela" as C<I>;\n'
            config = ''
        src.write_text(imports + 'world Gate { index I = fin(1); clock fast = @1x; field x[I] : i32 = 0;'
                       + config + ' dynamics bump @fast (locality: 0, rewind: landauer) {'
                       + ' for i: I { shear x[i] += 1; } } }')
        reference = None
        for cmd in (checker, 'manifest-v2', 'eval-v2', 'par-v2'):
            result = subprocess.run([exe, cmd, *args], stdout=subprocess.PIPE, timeout=15)
            data = json.loads(result.stdout)
            case = (cmd, imported, expected, data)
            if expected is None:
                assert result.returncode == 0 and data['ok'] is True, case
            else:
                assert result.returncode == 1 and data['ok'] is False, case
                assert data['stage'] == 'mind-stability' and data['diag']['code'] == expected, case
                if cmd == checker:
                    reference = data['diag']
                assert data['diag'] == reference, case
print("ok V2 standalone and imported mind admission")
PYEOF

# Aliasing is a set of possible dependencies, not an exponentially
# repeated bag of syntactic paths. Check the positive and negative sides.
python3 - "$EXE" "$TMP" <<'PYEOF'
import json, pathlib, subprocess, sys
exe, tmp = sys.argv[1], pathlib.Path(sys.argv[2])
path = tmp / "aliases.Wrela"
prefix = """world Dependencies {
  index I = fin(4);
  clock fast = @1x;
  field x[I] : i32 = 1;
  field y[I] : i32 = 2;
  dynamics d @fast (locality: 0, rewind: landauer) {
    for i:I {
"""
def check(block, alias):
    path.write_text(prefix + block + "\n    }\n  }\n}\n")
    p = subprocess.run([exe, "inspect", "--source", str(path), "--stage", "elab"],
                       capture_output=True, timeout=15)
    m = json.loads(p.stdout)
    if alias:
        assert p.returncode == 1 and m["ok"] is False and m["code"] == "E3008", m
    else:
        assert p.returncode == 0 and m["ok"] is True and m["checked"] is True, m

# A diamond repeats one named leaf but cannot erase a distant target.
for leaf in ["x", "y"]:
    chain = [f"let a0 = {leaf}[i];"]
    for n in range(1, 17):
        chain.append(f"let a{n} = a{n-1} + a{n-1};")
    check("\n".join(chain + ["shear x[i] += a16;"]), leaf == "x")
    check(f"let tmp = 0; shear tmp ^= {leaf}[i]; shear x[i] ^= tmp;", leaf == "x")
check("let x0 = 10; let y0 = x0; shear x0 += (let x0 = 0; y0);", True)
print("ok transitive repeated aliases, mutated local and nested shadow")
PYEOF

# A scope describes what acceptance can establish, not the verdict itself.
python3 - "$EXE" "$TMP" <<'PYEOF'
import json, pathlib, subprocess, sys
exe, tmp = sys.argv[1], pathlib.Path(sys.argv[2])
old, new = tmp / 'old.Wrela', tmp / 'new.Wrela'
for path, k in [(old, 1), (new, 2)]:
    path.write_text(f"""world Bounce {{
      index I = fin(1); clock fast = @1x; field x[I] : i32 = 0;
      dynamics bounce @fast (locality: 0, rewind: none) {{
        for i: I {{ store x[i] = {k} - x[i]; }}
      }}
    }}""")

def check(tier, accepted, *args):
    result = subprocess.run([exe, 'godel-switch', '--old', str(old), '--new', str(new), *args],
                            stdout=subprocess.PIPE, timeout=15)
    row = json.loads(result.stdout)
    assert result.returncode == (0 if accepted else 2), row
    assert row['ok'] is True and row['tier'] == tier and row['accepted'] is accepted, row
    scope = row['evidenceScope']
    assert scope['deploymentAuthority'] is False, row
    assert scope['traceCompared'] is ('--require-exact-prefix' in args), row
    assert scope['tagCheck'] == 'equalityOnly' and scope['stabilityCheck'] == 'staticSourceDiagnostics', row
    return row

# Different traces meet again at tick 2. A claimed cost change alone flips the result.
a = ['--old-mac', '2', '--new-mac', '1']
odd = check('A', False, *a, '--ticks', '1')
even = check('A', True, *a, '--ticks', '2')
flat = check('A', False, '--old-mac', '2', '--new-mac', '2', '--ticks', '2')
assert odd['oldStateHash'] != odd['newStateHash'] and even['oldStateHash'] == even['newStateHash']
scope = even['evidenceScope']
assert scope == odd['evidenceScope'] == flat['evidenceScope']
assert scope['comparison'] == 'endpointStateHash64' and scope['initialState'] == 'sourceInitialization'
assert scope['macSource'] == 'caller' and scope['costMeasured'] is False
assert scope['expectedTagSource'] == 'canonicalDefault' and scope['claimedTagSource'] == 'expectedTagDefault'
assert scope['blanketPolicy'] == 'nonDegradation'
strict = check('A', False, *a, '--ticks', '2', '--require-blanket')
assert strict['evidenceScope']['blanketPolicy'] == 'requireBoth' and not strict['oldBlanketOk']

# No trials are supplied. The summary alone can pass or fail the margin.
c = ['--tier-c', '--base-bpb-q12', '16800', '--samples', '64', '--range-q12', '16384',
     '--tag', '0x2', '--claimed-tag', '2']
scope = check('C', True, *c, '--cand-bpb-q12', '13600')['evidenceScope']
assert scope == check('C', False, *c, '--cand-bpb-q12', '16300')['evidenceScope']
assert scope['comparison'] == 'integerHoeffdingMargin' and scope['trialsReproduced'] is False
assert scope['lossSampleRangeSource'] == 'callerSummary' and scope['logInvDeltaSource'] == 'default'
assert scope['expectedTagSource'] == scope['claimedTagSource'] == 'caller'
# Stronger mode never accepts a candidate that merely meets again at the endpoint.
prefix = ['--require-exact-prefix', '--ticks', '2']
def exact(accepted, *args):
    row = check('A', accepted, *args, *prefix)
    scope = row['evidenceScope']
    assert scope['comparison'] == 'exactMemoryPrefix'
    assert scope['coverage'] == 'initialAndEveryTickAllSegments' and scope['inputDelivery'] == 'none'
    assert not scope['costMeasured'] and 'oldStateHash' not in row and 'newStateHash' not in row
    return row['exactPrefixOk']

assert exact(False, *a) is False
# Genuine semantics-preserving source edit.
new.write_text(old.read_text().replace('1 - x[i]', '(1 + 0) - x[i]'))
assert exact(True, *a) is True
# Both radix spellings accept UInt64.max, not a modulo or default value.
for expected, claimed in [('18446744073709551615', '0xffffffffffffffff'),
                           ('0XFFFFFFFFFFFFFFFF', '18446744073709551615')]:
    row = check('A', True, *a, *prefix, '--tag', expected, '--claimed-tag', claimed)
    assert row['expectedTag'] == row['claimedTag'] == '0xffffffffffffffff'
    assert row['evidenceScope']['expectedTagSource'] == row['evidenceScope']['claimedTagSource'] == 'caller'
assert exact(False, '--old-mac', '2', '--new-mac', '2') is True
assert exact(False, *a, '--tag', '1', '--claimed-tag', '2') is True
assert exact(False, *a, '--require-blanket') is True
# Differing initialization is a divergent prefix even with equal post-tick memory.
old.write_text(old.read_text().replace('1 - x[i]', '0'))
new.write_text(old.read_text().replace('i32 = 0', 'i32 = 1'))
check('A', True, *a, '--ticks', '2')
assert exact(False, *a) is False

# Equal state at every tick is not enough: output is observable too.
for path, k in [(old, 1), (new, 2)]:
    path.write_text(f"""world Emit {{
      index I = fin(1); clock fast = @1x; field x[I] : i32 = 0;
      channel signals[cap: 8] : i32 @output;
      dynamics speak @fast (locality: 0, rewind: none) {{ push signals({k}); }}
    }}""")
for ticks in ('1', '2'):
    check('A', True, *a, '--ticks', ticks)
assert exact(False, *a) is False

inputs = ['--old', str(old), '--new', str(new), *a, '--require-exact-prefix']
for bad in ([], ['--ticks', '0'], ['--ticks', '65'], ['--ticks', 'junk'],
            ['--ticks', '2', '--ticks', '1'], ['--ticks', '2', '--tier-c'],
            ['--ticks', '2', '--tag', '0x10000000000000000'],
            ['--ticks', '2', '--tag', '18446744073709551616'],
            ['--ticks', '2', '--claimed-tag', '18446744073709551616'],
            ['--ticks', '2', '--tag', '9_000'], ['--ticks', '2', '--claimed-tag', 'bad'],
            ['--ticks', '2', '--require-exact-prefix'], ['--ticks', '2', '--unknown']):
    result = subprocess.run([exe, 'godel-switch', *inputs, *bad], capture_output=True, timeout=15)
    assert result.returncode == 2 and not result.stdout and b"usage:" in result.stderr, (bad, result)
print('ok godel-switch evidence scope')
PYEOF

# The normal WGSL path is unchanged; the shadow path returns metadata only.
python3 - "$EXE" "$TMP" <<'PYEOF'
import json, pathlib, subprocess, sys
exe, tmp = sys.argv[1], pathlib.Path(sys.argv[2])
src, wgsl, unused = tmp / 'ordered.Wrela', tmp / 'ordered.wgsl', tmp / 'shadow.wgsl'
body = """world Ordered {
  index I = fin(35); clock base = @1x;
  field x[I] : i32 = 3; field y[I] : i32 = 5;
  dynamics shift @base (locality: 0, rewind: landauer) {
    for i: I { shear x[i] += y[i]; shear y[i] ^= x[i]; }
  }
"""
def run(stage, target=None):
    args = [exe, 'inspect', '--source', str(src), '--stage', stage]
    if target is not None:
        args += ['--out', str(target)]
    p = subprocess.run(args, capture_output=True, timeout=15)
    return p, json.loads(p.stdout)
src.write_text(body + '}')
assert run('wgsl', wgsl)[0].returncode == 0
before = wgsl.read_bytes()
p, row = run('schedule-shadow', unused)
assert row['ok'] is True and row['status'] == 'shadowCandidate', row
assert not unused.exists(), row        # An --out request cannot install a candidate.
assert p.returncode == 1 and row['deployed'] is False and row['hardwareExecuted'] is False, row
assert row['incumbentDispatches'] == 3 and row['candidateDispatches'] == 2, row
assert row['incumbentArtifactHash'] != row['candidateArtifactHash'] and row['joinedAt'] == 0, row
assert run('wgsl', wgsl)[0].returncode == 0 and wgsl.read_bytes() == before
src.write_text(body + 'tune generic { shift: fuse; }}')
p, row = run('schedule-shadow')
assert p.returncode == 0 and row['status'] == 'retainIncumbent' and row['incumbentDispatches'] == 2, row
src.write_text(body.replace('rewind: landauer', 'rewind: none')
                   .replace('shear x[i] += y[i]; shear y[i] ^= x[i];', 'store x[i] = y[i];') + '}')
p, row = run('schedule-shadow')
assert p.returncode == 0 and row['status'] == 'unsupportedRoute', row
print("ok production WGSL + shadow schedule receipt")
PYEOF

# Custody fixture: synthetic stimulus is not a resident policy or a physical producer.
python3 - "$EXE" "$TMP" <<'PYEOF'
import json, pathlib, subprocess, sys
exe, tmp = sys.argv[1], pathlib.Path(sys.argv[2])
src = tmp / "egress.Wrela"
body = """world MotorCustody {
  index A = fin(2); clock fast = @1x;
  channel host_word[cap: 8] : i32 @input;
  field own_contact[A] : i32 = 0 @sensorium;
  field hand_pulse[A] : i32 = 0 @actuator;
  field external_trace[A] : i32 = 0 @world;
  dynamics consume @fast (locality: 0, rewind: none) {
    pop raw = host_word;
    for a: A { store external_trace[a] = raw; }
  }
  dynamics release @fast blanket(a) (locality: 0, rewind: none) {
    for a: A { store hand_pulse[a] = own_contact[a]; }
  }
}"""
def check(code, *, admitted=True):
    src.write_text(code)
    p = subprocess.run([exe, "inspect", "--source", str(src), "--stage", "isolation"],
                       capture_output=True, timeout=15)
    row = json.loads(p.stdout)
    if admitted:
        assert p.returncode == 0 and row["ok"] is True, row
        scope = row["actuatorEgress"]
        assert scope["physicalProducerVerified"] is False and scope["executionAuthority"] is False, scope
        assert scope["freshness"] == "staticSourceOnlyNoCommittedActuation", scope
        assert scope["proof"].endswith(".custody_history"), scope
        return row
    assert p.returncode == 1 and row["ok"] is False, row
    return row
actuator_history = check(body)
assert actuator_history["actuatorEgress"]["fields"] == ["hand_pulse"]
assert actuator_history["privateHistoryScope"] == "privateStateAndActuatorHistory"
# A recurrent mind can preserve private history without a motor. At the
# same output word it must respond to prior private state and local packets.
mind_only = body.replace("hand_pulse", "memory_word").replace("@actuator", "@mind").replace(
    "store memory_word[a] = own_contact[a];", "store memory_word[a] = (memory_word[a] * 17) ^ own_contact[a];")
mind = check(mind_only)
assert mind["privateHistory"] and mind["actuatorEgress"]["fields"] == [], mind
assert mind["privateHistoryScope"] == "actuatorlessPrivateRecurrenceHistory", mind
assert mind["privateHistoryProof"].endswith(".certifyMindHistory_sound"), mind
for mutant in (
    mind_only.replace("(memory_word[a] * 17) ^ own_contact[a]", "own_contact[a]"),
    mind_only.replace("(memory_word[a] * 17) ^ own_contact[a]", "memory_word[a] + 1"),
    mind_only.replace("(memory_word[a] * 17) ^ own_contact[a]", "memory_word[a] ^ (own_contact[a] ^ own_contact[a])"),
    mind_only.replace("store memory_word[a] = (memory_word[a] * 17) ^ own_contact[a];",
                      "let sensed = own_contact[a];"),
):
    rejected = check(mutant)
    assert not rejected["privateHistory"] and rejected["privateHistoryScope"] is None, rejected
    assert rejected["actuatorEgress"]["fields"] == [], rejected
world_leak = check(mind_only.replace(" ^ own_contact[a]", " ^ external_trace[a]"), admitted=False)
assert world_leak["code"] == "E3005", world_leak
renamed = body.replace("hand_pulse", "choose").replace("own_contact", "observation")
assert check(renamed)["actuatorEgress"]["fields"] == ["choose"]
# Solo writer with duplicated own-lane stores can preserve privacy, but is not a single-shot egress.
twice = check(body.replace("= own_contact[a];", "= own_contact[a]; store hand_pulse[a] = 11;"))
assert twice["privateHistory"] and twice["actuatorEgress"]["fields"] == [], twice
# A bare injected host word must not be presented as an owner's choice.
injected = check(body.replace("store external_trace[a] = raw;", "store hand_pulse[a] = raw;"))
assert not injected["privateHistory"] and injected["actuatorEgress"]["fields"] == [], injected
# Actuator tags do not permit another lane or a seeded action.
cross = check(body.replace("for a: A { store hand_pulse[a] = own_contact[a]; }",
                           "for b: A { store hand_pulse[b] = 11; }"), admitted=False)
assert cross["code"] == "E3005", cross
assert check(body.replace("hand_pulse[A] : i32 = 0", "hand_pulse[A] : i32 = 11"))["actuatorEgress"]["fields"] == []
# A direct channel pop in the owner kernel either fails elaboration or is denied custody.
direct = body.replace("store hand_pulse[a] = own_contact[a];", "pop raw = host_word; store hand_pulse[a] = raw;")
src.write_text(direct)
p = subprocess.run([exe, "inspect", "--source", str(src), "--stage", "isolation"], capture_output=True, timeout=15)
row = json.loads(p.stdout)
assert (p.returncode == 1 and row["ok"] is False) or (
    p.returncode == 0 and not row["privateHistory"] and row["actuatorEgress"]["fields"] == []), row
print("ok sole-owner actuator custody")
PYEOF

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

# Exercise the current binary protocol independently of the Rust client.
cat > "$TMP/frames.py" <<'PYEOF'
import io, json, struct, subprocess

def field(data):
    n, size = len(data), bytearray()
    while n >= 128:
        size.append(128 | (n & 127))
        n >>= 7
    return bytes(size) + bytes([n]) + data

def take(buf):
    n = 0
    for shift in range(0, 28, 7):
        byte, = buf.read(1)
        n |= (byte & 127) << shift
        if byte < 128:
            payload = buf.read(n)
            assert len(payload) == n
            return payload
    raise ValueError("bad frame length")

def exchange_raw(exe, requests):
    wire = bytearray()
    for tag, source, opts in requests:
        body = bytes([tag]) + field(source) + field(opts)
        wire.extend(struct.pack("<I", len(body)) + body)
    wire.extend(struct.pack("<I", 0xffffffff))
    out = io.BytesIO(subprocess.check_output([exe, "framed-worker"], input=wire, timeout=15))
    replies = []
    for _ in requests:
        size, = struct.unpack("<I", out.read(4))
        frame = io.BytesIO(out.read(size))
        status, = frame.read(1)
        info = json.loads(take(frame))
        artifact = take(frame)
        assert frame.tell() == size
        replies.append((status, info, artifact))
    assert not out.read(1)
    return replies

def exchange(exe, requests):
    replies = []
    for status, info, artifact in exchange_raw(exe, requests):
        assert (status == 0) == info["ok"]
        replies.append((info, artifact))
    return replies
PYEOF
export PYTHONPATH="$TMP${PYTHONPATH:+:$PYTHONPATH}"
python3 - "$EXE" <<'PYEOF'
from frames import exchange
import sys, subprocess, struct
source = b"world Counter { index I = fin(1); field x[I] : i32 = 42; probe total { reduce(+, 0, for i: I => x[i]); } }"
(info, memory), = exchange(sys.argv[1], [(10,source,struct.pack("<I",1))])
assert info["probes"]["total"] == 42 and memory[:4] == struct.pack("<I",1)
with subprocess.Popen([sys.argv[1], "framed-worker"], stdin=subprocess.PIPE) as p:
    p.stdin.write(struct.pack("<I", 0xffffffff))
    p.stdin.flush()
    assert p.wait(timeout=5) == 0
print("ok framed worker evaluation and quit")
PYEOF


# Unlike evaluation, a successful link identifies a closed artifact or a
# missing input rather than carrying a boolean "ok" field.
python3 - "$EXE" "$TMP" <<'PYEOF'
from frames import exchange_raw
import json, pathlib, struct, subprocess, sys
exe, tmp = sys.argv[1], pathlib.Path(sys.argv[2])
template = tmp / "Thermal.Wrela"
selection = tmp / "Selector.Wrela"
template.write_text("""root world Thermal<const Delta=2> {
  index Cell = fin(1);
  clock fast = @1x;
  field x[Cell] : i32 = 5 @world;
  dynamics heat @fast (locality: 0, rewind: none) {
    for i: Cell { store x[i] = x[i] + Delta; }
  }
  probe total { reduce(+, 0, for i: Cell => x[i]); }
}""")
selection.write_text('root import "Thermal.Wrela" as Thermal<7>;')
def link(src, deps):
    return (11, src, json.dumps(deps).encode())
values = {template.name:template.read_text()}
missing, default, chosen, bad = exchange_raw(exe, [
    link(selection.read_bytes(), {}),
    link(template.read_bytes(), {}),
    link(selection.read_bytes(), values),
    link(b'root import "Thermal.Wrela" as Different<7>;', values)])
assert missing == (0, {"missing":[template.name], "rootTemplate":template.name}, b""), missing
assert bad[0] == 1 and bad[1]['code'] == 'E2003' and not bad[2], bad
for response, expected in ((default, 7), (chosen, 12)):
    assert response[0] == 0 and response[1] == {'closed':True} and response[2], response
    ((status, info, _),) = exchange_raw(exe, [(10, response[2], struct.pack("<I", 1))])
    assert status == 0 and info['ok'] and info['probes']['total'] == expected, info

def run(cmd, name, mapping=None, accept=True):
    args = [exe, cmd, '--source', str(name)]
    if mapping is not None:
        args += ['--dep', f'{template.name}={mapping}']
    result = subprocess.run(args, stdout=subprocess.PIPE, timeout=15)
    data = json.loads(result.stdout)
    assert result.returncode == (0 if accept else 1) and data['ok'] == accept, (cmd, data)
    if not accept:
        assert data['stage'] == 'module' and data['diag']['code'] == 'E2003', data

run('check-v2', template)
moved = tmp / "moved"
moved.mkdir()
copy = moved / template.name
copy.write_bytes(template.read_bytes())
commands = ('check-module', 'manifest-v2', 'eval-v2', 'par-v2')
for cmd in commands:
    run(cmd, selection, template)
    run(cmd, selection, copy, False)
template.unlink()
template.symlink_to(copy)
for cmd in commands:
    run(cmd, selection, template, False)
print("ok configured root linkage, evaluated state and physical path custody")
PYEOF


# export-rules, export-rvsdg, and compile (--strict-prod + fallback)
"$EXE" export-rules > "$TMP/rules.json" || fail "export-rules exit"
python3 - "$TMP/rules.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["tier1_count"] >= 57, d["tier1_count"]
assert d["tier2_count"] >= 19, d["tier2_count"]
assert len(d["rules"]) == d["tier1_count"] + d["tier2_count"], len(d["rules"])
print("ok export-rules")
PYEOF

printf '@pure fn opt_test(x : i32) -> i32 { if (1) { return x ^ x; } else { return x + 1; } }\n' > "$TMP/opt.wrela"
# Phase 25 default gate: raw imperative source is REJECTED without --internal-core-ir
if "$EXE" export-rvsdg --source "$TMP/opt.wrela" > "$TMP/rvsdg_rej.json"; then
  fail "export-rvsdg on raw imperative source without --internal-core-ir should exit nonzero"
fi
grep -q '"ok":false' "$TMP/rvsdg_rej.json" || fail "export-rvsdg default reject body"
if "$EXE" compile --source "$TMP/opt.wrela" > "$TMP/compile_rej.json"; then
  fail "compile on raw imperative source without --internal-core-ir should exit nonzero"
fi
grep -q '"stage":"decl-compile"' "$TMP/compile_rej.json" || fail "compile default reject stage"
if "$EXE" compile-wgsl --source "$TMP/opt.wrela" > "$TMP/wgsl_rej.json"; then
  fail "compile-wgsl on raw imperative source without --internal-core-ir should exit nonzero"
fi
grep -q '"stage":"decl-compile-wgsl"' "$TMP/wgsl_rej.json" || fail "compile-wgsl default reject stage"

# With explicit --internal-core-ir, Phase 1-21 imperative regression path works
"$EXE" export-rvsdg --source "$TMP/opt.wrela" --internal-core-ir > "$TMP/rvsdg.json" || fail "export-rvsdg exit"
grep -q '"name":"opt_test"' "$TMP/rvsdg.json" || fail "export-rvsdg body"
echo "ok export-rvsdg"

# Fallback Dev succeeds without --strict-prod (under --internal-core-ir)
"$EXE" compile --source "$TMP/opt.wrela" --internal-core-ir --out "$TMP/dev.wasm" > "$TMP/cdev.json" || fail "compile dev exit"
grep -q '"mode":"fallback_dev"' "$TMP/cdev.json" || fail "compile dev mode"

# --strict-prod rejects when no trace is provided
if "$EXE" compile --source "$TMP/opt.wrela" --internal-core-ir --strict-prod > "$TMP/crej.json"; then
  fail "compile --strict-prod without trace should exit nonzero"
fi
grep -q '"ok":false' "$TMP/crej.json" || fail "compile --strict-prod reject body"

# --strict-prod accepts a valid multi-tier certified trace (Tier 2 gamma_const_true + Tier 1 xor_self)
"$EXE" compile --source "$TMP/opt.wrela" --internal-core-ir --trace "t2:0:-:gamma_const_true;t1:0:-:0:-:xor_self" --hot-kernel opt_test --strict-prod --out "$TMP/prod.wasm" > "$TMP/cprod.json" || fail "compile strict-prod valid trace exit"
grep -q '"mode":"optimized"' "$TMP/cprod.json" || fail "compile strict-prod mode"
# --strict-prod with a marked hot kernel NOT touched by the trace must fail
if "$EXE" compile --source "$TMP/opt.wrela" --internal-core-ir --trace "t2:0:-:gamma_const_true" --hot-kernel missing_kernel --strict-prod > "$TMP/cbadhk.json"; then
  fail "compile --strict-prod with unoptimized hot kernel should exit nonzero"
fi
grep -q '"ok":false' "$TMP/cbadhk.json" || fail "compile --strict-prod missing hot kernel body"
python3 - "$TMP/dev.wasm" "$TMP/prod.wasm" <<'PYEOF'
import pathlib, sys
d = pathlib.Path(sys.argv[1]).read_bytes()
p = pathlib.Path(sys.argv[2]).read_bytes()
assert d[:4] == b"\x00asm" and p[:4] == b"\x00asm"
assert len(p) < len(d), f"expected optimized wasm ({len(p)}) < dev wasm ({len(d)})"
print(f"ok compile prod ({len(d)}B -> {len(p)}B)")
PYEOF

# worker compile with --hot-kernel enforcement (and declarative default gate)
python3 - "$TMP" "$EXE" <<'PYEOF'
import json, pathlib, subprocess, sys
tmp = pathlib.Path(sys.argv[1])
exe = sys.argv[2]
from frames import exchange
src = (tmp / "opt.wrela").read_bytes()
results = exchange(exe, [(3, src, opts.encode()) for opts in [
    "dev\ndecl\n\n\n\nwasm\n",
    "strict\ncore\nt2:0:-:gamma_const_true;t1:0:-:0:-:xor_self\nopt_test\n\nwasm\n",
    "strict\ncore\nt2:0:-:gamma_const_true\nmissing_kernel\n\nwasm\n",
]])
lines = [row for row, _ in results]
assert results[1][1][4:8] == b"\x00asm"
assert len(lines) == 3, lines
assert lines[0]["ok"] is False and lines[0]["stage"] == "decl-compile", lines[0]
assert lines[1]["ok"] is True and lines[1]["mode"] == "optimized", lines[1]
assert lines[2]["ok"] is False and lines[2]["strictProd"] is True, lines[2]
print("ok worker compile hot-kernel & decl default gate")
PYEOF

# Explicit Lean per-target schedule compilation (`--target apple-m4|rpi5|generic-x86_64 --kernel opt_test --strict-prod --internal-core-ir`)
for tgt in apple-m4 rpi5 generic-x86_64; do
  "$EXE" compile --source "$TMP/opt.wrela" --internal-core-ir --target "$tgt" --kernel opt_test --strict-prod > "$TMP/ctgt_${tgt}.json" || fail "compile target $tgt exit"
  grep -q '"mode":"optimized"' "$TMP/ctgt_${tgt}.json" || fail "compile target $tgt mode"
  grep -q "\"target\":\"${tgt}\"" "$TMP/ctgt_${tgt}.json" || fail "compile target $tgt field"
done
# Reject conflicting `--target` + `--trace` and `--kernel` without `--target`
if "$EXE" compile --source "$TMP/opt.wrela" --internal-core-ir --target apple-m4 --kernel opt_test --trace "bogus" --strict-prod > "$TMP/cconf1.json"; then
  fail "compile --target + --trace should fail"
fi
grep -q '"stage":"args"' "$TMP/cconf1.json" || fail "compile conflict1 stage"
if "$EXE" compile --source "$TMP/opt.wrela" --internal-core-ir --kernel opt_test > "$TMP/cconf2.json"; then
  fail "compile --kernel without --target should fail"
fi
grep -q '"stage":"args"' "$TMP/cconf2.json" || fail "compile conflict2 stage"
echo "ok compile per-target schedules"

# Phase 22: Declarative `.Wrela 2.0` front-end (`parse-decl` & `decl-gen-cov`)
"$EXE" decl-gen-cov --seed 0 --count 100 --emit-source "$TMP/gen0.Wrela" > "$TMP/decl_cov.json" || fail "decl-gen-cov exit"
grep -q '"ok":true' "$TMP/decl_cov.json" || fail "decl-gen-cov ok"
grep -q '"fullCoverage":true' "$TMP/decl_cov.json" || fail "decl-gen-cov fullCoverage"
grep -q '"covMask":"0x00ffffffffffffff"' "$TMP/decl_cov.json" || fail "decl-gen-cov mask"
"$EXE" parse-decl --source "$TMP/gen0.Wrela" > "$TMP/decl_ok.json" || fail "parse-decl valid exit"
grep -q '"ok":true' "$TMP/decl_ok.json" || fail "parse-decl valid ok"
grep -q '"fullCoverage":true' "$TMP/decl_ok.json" || fail "parse-decl valid fullCoverage"
printf 'world Bad { step cmp_bad(x: i32) -> bool { 1 == 2 == 3 } }\n' > "$TMP/decl_cmp.Wrela"
if "$EXE" parse-decl --source "$TMP/decl_cmp.Wrela" > "$TMP/decl_cmp.json"; then
  fail "parse-decl chained comparison should fail"
fi
grep -q '"stage":"decl-parse"' "$TMP/decl_cmp.json" || fail "parse-decl chained cmp stage"
printf 'world Bad { egg b { budget: 2 MB; } }\n' > "$TMP/decl_egg.Wrela"
if "$EXE" parse-decl --source "$TMP/decl_egg.Wrela" > "$TMP/decl_egg.json"; then
  fail "parse-decl deprecated egg keyword should fail"
fi
grep -q '"stage":"decl-parse"' "$TMP/decl_egg.json" || fail "parse-decl egg stage"
printf 'world Bad \200 {}\n' > "$TMP/decl_nonascii.Wrela"
if "$EXE" parse-decl --source "$TMP/decl_nonascii.Wrela" > "$TMP/decl_nonascii.json"; then
  fail "parse-decl non-ASCII byte should fail"
fi
grep -q '"stage":"decl-lex"' "$TMP/decl_nonascii.json" || fail "parse-decl nonascii stage"
echo "ok phase22 parse-decl & decl-gen-cov"

# Phase 23: Declarative `.Wrela 2.0` static checker (`check-decl`)
cat > "$TMP/p23_good.Wrela" <<'WRELA'
world GoodPhys {
  index Cell = morton3d(8);
  index Edge = neighbors(Cell, radius: 1);
  pool Agent = active(max: 16);
  clock fast = @1x;
  clock slow = @16x;
  field heat[Cell] : i32 = 100;
  field trace[Cell] : i32 = 0;
  entity body[Agent] { pos : i32; vel : i32; }
  dynamics step_fast @fast (locality: 1, rewind: landauer) {
    for a: Agent { shear body[a].pos += body[a].vel; }
    for (u, v): Edge {
      let q = (prev heat[u] - prev heat[v]) >> 4;
      flux heat[u -> v] = q;
    }
  }
  dynamics step_slow @slow (locality: 0, rewind: landauer) {
    for c: Cell { shear trace[c] ^= hold(heat[c]); }
  }
  law energy_closed {
    reduce(+, 0, for c: Cell => heat[c]) == 51200;
  }
}
WRELA
"$EXE" check-decl --source "$TMP/p23_good.Wrela" > "$TMP/p23_good.json" || fail "check-decl good exit"
grep -q '"ok":true' "$TMP/p23_good.json" || fail "check-decl good ok"
grep -q '"inferredLocality":1' "$TMP/p23_good.json" || fail "check-decl good locality"

cat > "$TMP/p23_bad_idx.Wrela" <<'WRELA'
world BadIdx {
  index Cell = fin(8);
  pool Agent = active(max: 16);
  clock fast = @1x;
  field heat[Cell] : i32 = 0;
  dynamics d @fast (locality: 0, rewind: landauer) {
    for a: Agent { let x = heat[a]; }
  }
}
WRELA
if "$EXE" check-decl --source "$TMP/p23_bad_idx.Wrela" > "$TMP/p23_bad_idx.json"; then
  fail "check-decl out-of-set index should fail"
fi
grep -q '"firstFailure":"index-bounds"' "$TMP/p23_bad_idx.json" || fail "check-decl bad idx stage"

cat > "$TMP/p23_bad_shear.Wrela" <<'WRELA'
world BadShear {
  index Cell = fin(8);
  clock fast = @1x;
  field heat[Cell] : i32 = 1;
  dynamics d @fast (locality: 0, rewind: landauer) {
    for c: Cell {
      let tmp = heat[c];
      shear heat[c] += tmp;
    }
  }
}
WRELA
if "$EXE" check-decl --source "$TMP/p23_bad_shear.Wrela" > "$TMP/p23_bad_shear.json"; then
  fail "check-decl let-aliased self-referential shear should fail"
fi
grep -q '"firstFailure":"shear-bijective"' "$TMP/p23_bad_shear.json" || fail "check-decl bad shear stage"
echo "ok phase23 check-decl"

# Phase 24: Certified declarative lowering (`lower-decl` & worker `lower-decl`)
cat > "$TMP/p24_world.Wrela" <<'WRELA'
world Phase24Cli {
  index Cell = fin(4);
  index Edge = neighbors(Cell, radius: 1);
  pool Agent = active(max: 2);
  clock fast = @1x;
  field heat[Cell] : i32 = 0;
  entity body[Agent] { pos : i32; vel : i32; }
  channel obs[cap: 4] : i32 @output;
  shape box1(p: vec3<fix16>) -> fix16 { eval(box(4, 4, 4), p); }
  cortex ctrl[active: 1 .. 2] { hot_state : 64B; }
  step bump(x: i32) -> i32 { x + 1 }
  dynamics physics @fast (locality: 1, rewind: landauer) {
    for a: Agent {
      let d = box1(body[a].pos);
      let b = bump(d);
      shear body[a].vel += b;
      shear body[a].pos += body[a].vel;
      push obs(body[a].pos);
    }
    for (u, v): Edge {
      let q = (prev heat[u] - prev heat[v]) >> 1;
      flux heat[u -> v] = q;
    }
  }
  law heat_total { reduce(+, 0, for c: Cell => heat[c]) == 16; }
  probe pos_sum { reduce(+, 0, for a: Agent => body[a].pos); }
}
WRELA
"$EXE" lower-decl --source "$TMP/p24_world.Wrela" \
  --emit-wasm "$TMP/p24.wasm" --emit-wgsl "$TMP/p24.wgsl" --emit-tags "$TMP/p24.tags.json" \
  --eval-state "000000001000000000000000" --ticks 3 --fuel 32768 > "$TMP/p24_low.json" || fail "lower-decl good exit"
grep -q '"ok":true' "$TMP/p24_low.json" || fail "lower-decl good ok"
grep -q '"wgslZeroFloatAudit":true' "$TMP/p24_low.json" || fail "lower-decl wgsl audit"
grep -q '"declMatchesCore":true' "$TMP/p24_low.json" || fail "lower-decl decl==core parity"
grep -q '"coreMatchesWgsl":true' "$TMP/p24_low.json" || fail "lower-decl core==wgsl parity"
grep -q '"slotMap":{' "$TMP/p24_low.json" || fail "lower-decl slotMap json"
grep -q '"wgslTaskPhases":' "$TMP/p24_low.json" || fail "lower-decl wgslTaskPhases json"
grep -q '"landauerRewind":true' "$TMP/p24.tags.json" || fail "lower-decl tags landauer"
"$EXE" lower-decl --source "$TMP/p24_world.Wrela" --eval-fn law_heat_total > "$TMP/p24_law.json" || fail "lower-decl eval law"
grep -q '"nonInterfering":true' "$TMP/p24_law.json" || fail "lower-decl law noninterference"
"$EXE" lower-decl --source "$TMP/p24_world.Wrela" --eval-fn probe_pos_sum > "$TMP/p24_probe.json" || fail "lower-decl eval probe"
grep -q '"nonInterfering":true' "$TMP/p24_probe.json" || fail "lower-decl probe noninterference"
if "$EXE" lower-decl --source "$TMP/p24_world.Wrela" --eval-state "ZZZZ" > "$TMP/p24_badhex.json"; then
  fail "lower-decl malformed hex should fail"
fi
grep -q '"stage":"hex"' "$TMP/p24_badhex.json" || fail "lower-decl bad hex stage"
if "$EXE" lower-decl --source "$TMP/p23_bad_shear.Wrela" > "$TMP/p24_bad.json"; then
  fail "lower-decl invalid world should fail"
fi
grep -q '"ok":false' "$TMP/p24_bad.json" || fail "lower-decl reject body"
python3 - "$TMP" "$EXE" <<'PYEOF'
import json, pathlib, subprocess, sys
tmp = pathlib.Path(sys.argv[1])
exe = sys.argv[2]
assert (tmp / "p24.wasm").read_bytes()[:4] == b"\x00asm"
assert len((tmp / "p24.wgsl").read_text()) > 500
from frames import exchange
(row, _), = exchange(exe, [(7, (tmp / "p24_world.Wrela").read_bytes(), b"0000000010000000\n00\n2")])
assert row["ok"] is True and row["declMatchesCore"] is True and row["coreMatchesWgsl"] is True, row
print("ok phase24 lower-decl & worker parity")
PYEOF

# Phase 25: Declarative-by-default compile (--target both), export-rvsdg declMeta, and tune invariance
cat > "$TMP/p25_tuned.Wrela" <<'WRELA'
world Phase25Cli {
  index Cell = fin(4);
  clock fast = @1x;
  field heat[Cell] : i32 = 0;
  field acc[Cell] : i32 = 0;
  step bump(x: i32) -> i32 { (x & 255) + 0 }
  dynamics phys @fast (locality: 0, rewind: landauer) {
    for c: Cell {
      let b = bump(heat[c]);
      shear acc[c] += b;
    }
  }
  tune fast_sched {
    phys: light_cone(2) + stoke(16);
  }
}
WRELA
cat > "$TMP/p25_notune.Wrela" <<'WRELA'
world Phase25Cli {
  index Cell = fin(4);
  clock fast = @1x;
  field heat[Cell] : i32 = 0;
  field acc[Cell] : i32 = 0;
  step bump(x: i32) -> i32 { (x & 255) + 0 }
  dynamics phys @fast (locality: 0, rewind: landauer) {
    for c: Cell {
      let b = bump(heat[c]);
      shear acc[c] += b;
    }
  }
}
WRELA
"$EXE" compile --source "$TMP/p25_tuned.Wrela" --target both --out "$TMP/p25_both.wasm" --wgsl-out "$TMP/p25_both.wgsl" > "$TMP/p25_both.json" || fail "phase25 compile --target both"
"$EXE" compile --source "$TMP/p25_notune.Wrela" --target both --out "$TMP/p25_notune.wasm" --wgsl-out "$TMP/p25_notune.wgsl" > "$TMP/p25_notune.json" || fail "phase25 compile notune"
"$EXE" compile --source "$TMP/p25_tuned.Wrela" --target both --trace "t1:0:seqL:0:-:add_i32_zero_r" --strict-prod --out "$TMP/p25_opt.wasm" --wgsl-out "$TMP/p25_opt.wgsl" > "$TMP/p25_opt.json" || fail "phase25 compile strict-prod opt"
"$EXE" export-rvsdg --source "$TMP/p25_tuned.Wrela" > "$TMP/p25_rvsdg.json" || fail "phase25 export-rvsdg decl"
python3 - "$TMP" <<'PYEOF'
import json, pathlib, sys
tmp = pathlib.Path(sys.argv[1])
j_both = json.loads((tmp / "p25_both.json").read_text())
j_nt = json.loads((tmp / "p25_notune.json").read_text())
j_opt = json.loads((tmp / "p25_opt.json").read_text())
j_rvsdg = json.loads((tmp / "p25_rvsdg.json").read_text())
assert j_both["ok"] and j_both["surface"] == "declarative" and j_both["wgslZeroFloatAudit"] is True, j_both
assert len(j_both["tunes"]) == 1 and len(j_nt["tunes"]) == 0
assert (tmp / "p25_both.wasm").read_bytes() == (tmp / "p25_notune.wasm").read_bytes(), "tune removal must not change dev wasm"
assert (tmp / "p25_both.wgsl").read_text() == (tmp / "p25_notune.wgsl").read_text(), "tune removal must not change dev wgsl"
assert j_opt["ok"] and j_opt["mode"] == "optimized" and j_opt["wgslZeroFloatAudit"] is True, j_opt
assert (tmp / "p25_opt.wasm").read_bytes() != (tmp / "p25_both.wasm").read_bytes(), "strict-prod opt must transform wasm"
assert "declMeta" in j_rvsdg and j_rvsdg["declMeta"]["world"] == "Phase25Cli", j_rvsdg.keys()
assert j_rvsdg["declMeta"]["tags"]["dynamics"] == ["phys"], j_rvsdg["declMeta"]
print("ok phase25 decl-default compile --target both & tune invariance")
PYEOF

# Phase 26: Declarative SeedBundle lowering (`lower-bundle`) & Gödel Machine (`decl-godel-check`)
cat > "$TMP/p26_cur.Wrela" <<'WRELA'
world Phase26Cli {
  index Cell = fin(4);
  clock fast = @1x;
  field heat[Cell] : i32 = 5;
  field acc[Cell] : i32 = 0;
  step bump(x: i32) -> i32 { (x & 255) + 0 }
  dynamics phys @fast (locality: 0, rewind: landauer) {
    for c: Cell {
      let b = bump(heat[c]);
      shear acc[c] += b;
    }
  }
  law heat_total { reduce(+, 0, for c: Cell => heat[c]) == 20; }
  tune sched0 { phys: stoke(16); }
  bundle sim_seed {
    budget: 2 MB;
    grow: 60s @fast;
    primer: "primers/base.bin";
    lineage_proof: ivc_hypernova(every: 100);
    seed_url: hex16;
  }
}
WRELA
cat > "$TMP/p26_cand_ok.Wrela" <<'WRELA'
world Phase26Cli {
  index Cell = fin(4);
  clock fast = @1x;
  field heat[Cell] : i32 = 5;
  field acc[Cell] : i32 = 0;
  step bump(x: i32) -> i32 { (x & 127) + 0 }
  dynamics phys @fast (locality: 0, rewind: landauer) {
    for c: Cell {
      let b = bump(heat[c]);
      shear acc[c] += b;
    }
  }
  law heat_total { reduce(+, 0, for c: Cell => heat[c]) == 20; }
  tune sched1 { phys: stoke(64); }
  bundle sim_seed {
    budget: 2 MB;
    grow: 60s @fast;
    primer: "primers/base.bin";
    lineage_proof: ivc_hypernova(every: 100);
    seed_url: hex16;
  }
}
WRELA
cat > "$TMP/p26_cand_hostile_law.Wrela" <<'WRELA'
world Phase26Cli {
  index Cell = fin(4);
  clock fast = @1x;
  field heat[Cell] : i32 = 5;
  field acc[Cell] : i32 = 0;
  step bump(x: i32) -> i32 { (x & 127) + 0 }
  dynamics phys @fast (locality: 0, rewind: landauer) {
    for c: Cell {
      let b = bump(heat[c]);
      shear acc[c] += b;
    }
  }
  law heat_total { 1 == 1; }
  tune sched1 { phys: stoke(64); }
  bundle sim_seed {
    budget: 2 MB;
    grow: 60s @fast;
    primer: "primers/base.bin";
    lineage_proof: ivc_hypernova(every: 100);
    seed_url: hex16;
  }
}
WRELA
"$EXE" lower-bundle --source "$TMP/p26_cur.Wrela" --payload-bytes 8192 --out "$TMP/p26_b.wasm" --wgsl-out "$TMP/p26_b.wgsl" > "$TMP/p26_b.json" || fail "phase26 lower-bundle ok"
if "$EXE" lower-bundle --source "$TMP/p26_cur.Wrela" --payload-bytes 2097153 > "$TMP/p26_b_over.json"; then
  fail "phase26 lower-bundle oversized must fail"
fi
"$EXE" decl-godel-check --source "$TMP/p26_cur.Wrela" --cand "$TMP/p26_cand_ok.Wrela" \
  --trace "t1:0:seqL:0:-:add_i32_zero_r" --strict-prod \
  --out "$TMP/p26_g.wasm" --wgsl-out "$TMP/p26_g.wgsl" > "$TMP/p26_g.json" || fail "phase26 decl-godel-check valid"
if "$EXE" decl-godel-check --source "$TMP/p26_cur.Wrela" --cand "$TMP/p26_cand_hostile_law.Wrela" > "$TMP/p26_g_bad.json"; then
  fail "phase26 decl-godel-check hostile law mutation must fail"
fi
python3 - "$TMP" <<'PYEOF'
import json, pathlib, sys
tmp = pathlib.Path(sys.argv[1])
jb = json.loads((tmp / "p26_b.json").read_text())
jbo = json.loads((tmp / "p26_b_over.json").read_text())
jg = json.loads((tmp / "p26_g.json").read_text())
jgb = json.loads((tmp / "p26_g_bad.json").read_text())
assert jb["ok"] and jb["manifest"]["bundleName"] == "sim_seed" and jb["manifest"]["bundleBytes"] == 8192, jb
assert jb["manifest"]["budgetBytes"] == 2097152 and jb["wgslZeroFloatAudit"] is True, jb
assert jbo["ok"] is False and jbo["stage"] == "lower-bundle", jbo
assert jg["ok"] and jg["mode"] == "optimized" and jg["layoutPreserved"] is True and jg["lawsPreserved"] is True, jg
assert jg["wgslZeroFloatAudit"] is True and (tmp / "p26_g.wasm").read_bytes()[:4] == b"\x00asm", jg
assert jgb["ok"] is False and jgb["stage"] == "decl-godel-check", jgb
print("ok phase26 lower-bundle & decl-godel-check")
PYEOF

# Phase 26 Round 2 regression: Layer-A floor_guard source immutability & transitive law callee protection
cat > "$TMP/p26_guard_cur.Wrela" <<'WRELA'
world Phase26GuardCli {
  index Cell = fin(4);
  clock fast = @1x;
  field heat[Cell] : i32 = 5;
  field acc[Cell] : i32 = 0;
  channel obs[cap: 4] : i32 @output;
  step bump(x: i32) -> i32 { (x & 255) + 0 }
  step floor_guard(v: i32) -> i32 { v & 255 }
  step law_helper(x: i32) -> i32 { x & 255 }
  dynamics phys @fast (locality: 0, rewind: landauer) {
    let g = floor_guard(1);
    push obs(g);
    for c: Cell {
      let b = bump(heat[c]);
      shear acc[c] += b;
    }
  }
  law heat_total { reduce(+, 0, for c: Cell => law_helper(heat[c])) == 20; }
}
WRELA
sed 's/step floor_guard(v: i32) -> i32 { v & 255 }/step floor_guard(v: i32) -> i32 { 999999 }/' "$TMP/p26_guard_cur.Wrela" > "$TMP/p26_guard_bad_floor.Wrela"
sed 's/step law_helper(x: i32) -> i32 { x & 255 }/step law_helper(x: i32) -> i32 { 5 }/' "$TMP/p26_guard_cur.Wrela" > "$TMP/p26_guard_bad_helper.Wrela"
sed 's/step bump(x: i32) -> i32 { (x & 255) + 0 }/step bump(x: i32) -> i32 { (x \& 127) + 0 }/' "$TMP/p26_guard_cur.Wrela" > "$TMP/p26_guard_ok_bump.Wrela"
"$EXE" decl-godel-check --source "$TMP/p26_guard_cur.Wrela" --cand "$TMP/p26_guard_ok_bump.Wrela" \
  --floor-guard step_floor_guard --entry step_world --trace "t1:0:seqL:0:-:add_i32_zero_r" --strict-prod > "$TMP/p26_g_ok2.json" || fail "phase26 valid bump under floor_guard"
grep -q '"ok":true' "$TMP/p26_g_ok2.json" || fail "phase26 valid bump under floor_guard ok"
if "$EXE" decl-godel-check --source "$TMP/p26_guard_cur.Wrela" --cand "$TMP/p26_guard_bad_floor.Wrela" --floor-guard step_floor_guard --entry step_world > "$TMP/p26_g_bf.json"; then
  fail "phase26 source-level floor_guard mutation MUST be rejected"
fi
if "$EXE" decl-godel-check --source "$TMP/p26_guard_cur.Wrela" --cand "$TMP/p26_guard_bad_helper.Wrela" --floor-guard step_floor_guard --entry step_world > "$TMP/p26_g_bh.json"; then
  fail "phase26 transitive law_helper mutation MUST be rejected"
fi
echo "ok phase26 floor_guard & transitive law_helper immutability"

echo "all CLI tests passed"
