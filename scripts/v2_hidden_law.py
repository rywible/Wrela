#!/usr/bin/env python3
"""Check the packet-only switch experiment, its Lean witnesses and a lossless codec."""
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from v2_matrix import ROOT
from v2_seam import Trace, checked, require

SOURCE = ROOT / "cartridges/bench_v2/phase41_hidden_law.Wrela"
DOMAIN = range(256)
FIT = sorted((x for x in DOMAIN if x.bit_count() <= 2), key=int.bit_count)
TRIPLES = [x for x in DOMAIN if x.bit_count() == 3]
UNSEEN = [x for x in DOMAIN if x.bit_count() > 3]
SCHEDULE = [(stage, x) for stage, xs in enumerate((FIT, TRIPLES, TRIPLES, DOMAIN)) for x in xs]


def predict(bank, x):
    y = 0
    for word in bank:
        if (word & x) == (word & 255):
            y ^= word >> 8
    return y


def encode(bank, inputs, outputs):
    # The decoder knows the ordered input set. Charge for the mode, terms,
    # exception count, and both the address and XOR delta of every exception.
    raw = bytes([255, *outputs])
    exceptions = [(x, y ^ predict(bank, x)) for x, y in zip(inputs, outputs, strict=True)
                  if y != predict(bank, x)]
    if len(exceptions) >= 256:
        return raw
    packed = bytes([len(bank)]) + b"".join(w.to_bytes(2, "little") for w in bank)
    packed += bytes([len(exceptions)]) + b"".join(bytes(pair) for pair in exceptions)
    return packed if len(packed) < len(raw) else raw


def decode(data, inputs):
    n = data[0]
    if n == 255:
        return data[1:]
    end = 1 + 2*n
    bank = [int.from_bytes(data[j:j+2], "little") for j in range(1, end, 2)]
    require(len(data) == end + 1 + 2*data[end], "invalid exception count")
    residual = dict(zip(data[end+1::2], data[end+2::2], strict=True))
    return bytes(predict(bank, x) ^ residual.get(x, 0) for x in inputs)


def run_trace(work):
    proof, _ = checked("inspect", SOURCE, "--stage", "isolation")
    require(proof["privateHistory"] and proof["owners"] == 5 and proof["policy"] == "investigate"
            and proof["packetFields"] == ["Sense__sensorium"], proof)
    abi, _ = checked("inspect", SOURCE, "--stage", "abi")
    tape, trace = work / "run.json", work / "commits.trace"
    tape.write_text(json.dumps(dict(version=1, ticks=len(SCHEDULE), events=[])))
    result, ms = checked("run", SOURCE, "--tape", tape, "--verify", "wasm", "--trace-out", trace)
    require(result["ok"] and result["checkedSteps"] == len(SCHEDULE)
            and result["abiHash"] == abi["abiHash"]
            and {"TypedDecl", "ParIR", "AuditWasm"} <= set(result["verified"]), result)
    frames = Trace(abi, trace.read_bytes())
    require(len(frames.frames) == len(SCHEDULE)+1, "incomplete trace")
    print(json.dumps(dict(ticks=len(SCHEDULE), verified=result["verified"], run_ms=ms,
                          fit=len(FIT), challenge=len(TRIPLES), unseen=len(UNSEEN))))
    return frames


def verify(frames, witnesses):
    banks = [[] for _ in witnesses]
    overflow, refuted, misses = [0]*5, [0]*5, [0]*5
    frozen = None
    forecasts = [[] for _ in witnesses]

    def check_state(t, phase, x):
        for name, values in (("pending", [x]*5), ("switches", [x]*5), ("stage", [phase]*5),
                             ("refuted", refuted), ("misses", misses), ("overflow", overflow),
                             ("terms", [v for bank in banks for v in bank + [0]*(8-len(bank))])):
            frames.field(t, "Mind__" + name, values)
        frames.field(t, "Mind__forecast", [predict(bank, x) for bank in banks])

    for t, (phase, x) in enumerate(SCHEDULE):
        # Read the forecast from the preceding commit, before the world responds.
        check_state(t, phase, x)
        predicted = frames.read(t, "field.Mind__forecast")
        actual = [table[x] for _, table in witnesses]
        frames.field(t+1, "lamp", actual)
        frames.field(t+1, "Sense__sensorium", [v for y in actual for v in [y]+[0]*13+[1]+[0]*9])
        if t == len(FIT):
            require(banks[0] == banks[2] == banks[4], "distinguished identical experience")
        if phase == 3 and x == 0:
            frozen = [bank.copy() for bank in banks]
        for i, y in enumerate(actual):
            delta = predicted[i] ^ y
            if phase == 1:
                refuted[i] += int(delta != 0)
            elif phase == 3:
                forecasts[i].append(predicted[i])
                misses[i] += int(delta != 0)
            elif delta and (phase == 0 or refuted[i]):
                if len(banks[i]) == 8:
                    overflow[i] = 1
                else:
                    banks[i].insert(0, (delta << 8) | x)

    check_state(len(SCHEDULE), 4, 0)
    require(frozen == banks == [bank for bank, _ in witnesses], "Lean witness mismatch")
    require(refuted == [0, 0, 1, 53, 0] and overflow == [0, 0, 0, 1, 0]
            and misses == [0, 0, 0, 240, 16], (refuted, overflow, misses))
    for i, (bank, table) in enumerate(witnesses):
        errors = sum(forecasts[i][x] != table[x] for x in UNSEEN)
        expected = bytes(table[x] for x in UNSEEN)
        encoded = encode(bank, UNSEEN, expected)
        require(decode(encoded, UNSEEN) == expected, ("round trip", i))
        require(len(encoded) == [14, 8, 16, 164, 46][i], ("wire size", i, len(encoded)))
        print(json.dumps(dict(panel=i, terms=len(bank), triple_errors=refuted[i],
                              overflow=bool(overflow[i]), unseen_errors=errors, audit_errors=misses[i],
                              encoding="raw" if encoded[0] == 255 else "terms+xor",
                              unseen_bytes=len(encoded))))


def reject_leak(work):
    (work / "std").mkdir()
    for name in ("sensorium_24d.Wrela", "residual_law.Wrela"):
        shutil.copyfile(ROOT / "cartridges/std" / name, work / "std" / name)
    mutant = work / SOURCE.name
    mutant.write_text(SOURCE.read_text().replace("lane24(Sense__sensorium[a], 0)", "lamp[a]"))
    checked("check", mutant, code=1, error="E3005")


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        work = Path(folder)
        reject_leak(work)
        frames = run_trace(work)
        proof = subprocess.check_output(["lake", "env", "lean", "WrelaHiddenLaw.lean"],
                                        cwd=ROOT / "spec", text=True)
        verify(frames, json.loads(proof))
