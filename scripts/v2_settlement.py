#!/usr/bin/env python3
"""Keep payment conservation separate from the decision authorizing the action."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from v2_matrix import ROOT, run
from v2_seam import checked, checked_pair, require


SOURCE = ROOT / "cartridges/examples/Settlement.Wrela"
BODY = ROOT / "cartridges/std/body_21.Wrela"
WORLD = ROOT / "cartridges/showcase/EmbodiedWorld.Wrela"
REQUESTS = [*range(-1, 22), -(2**31), 2**31 - 1]
CALL = "Body__floor_guard(Mind__command[a], Mind__force[a], Body__charge[a])"


def price(request, force):
    magnitude = min(max(force, 1), 4)
    if request in range(1, 9):
        return 1 + magnitude
    if request == 11:
        return 2 + magnitude
    return {
        0: 1, 9: 2, 10: 2, 12: 1, 13: 1, 14: 4, 15: 2, 16: 2,
        17: 2, 18: 5, 19: 2, 20: 4,
    }[request]


def check_guard(path, expected, n=25):
    data, _ = checked("inspect", path, "--stage", "laws")
    proof = data["settlement"]
    require(proof["owners"] == n and proof["proved"] is expected, proof)
    # A forged command can still conserve every millijoule.
    require(data["laws"] and all(x["integerConservation"] and x["proved"] for x in data["laws"]),
            data["laws"])
    if expected:
        require(proof["theorem"] == "WrelaVerify.Floor.settled_action"
                and proof["bound"] == "WrelaVerify.Floor.admissible"
                and proof["reason"] is None, proof)
    else:
        require(not proof["theorem"] and not proof["bound"] and proof["reason"], proof)
    law = "body_energy_closed" if n == 2 else "energy_closed"
    trial, _ = run("prove", path, "--require-integer", law, "--require-settlement")
    require(trial.returncode == (0 if expected else 1), (trial.stdout, trial.stderr))
    if expected:
        require("settlement PROVED" in trial.stdout, trial.stdout)
    else:
        require("--require-settlement needs a proof" in trial.stderr, trial.stderr)
    return proof


def replace_once(text, site, other):
    require(text.count(site) == 1, site)
    return text.replace(site, other)


def faults(path, body, small):
    source = path.read_text()
    std = body.read_text()
    faults = [
        (body, "request <= 20", "request <= 21"),
        (path, CALL, "Mind__command[a]"),
        (path, CALL, CALL.replace("Body__charge", "Body__reserve")),
        (body, "cmd == 18 { 5 }", "cmd == 18 { 4 }"),
        (path, "  law energy_closed", """  dynamics override_command @fast (locality: 0, rewind: none) {
    for a: Agent { store Body__action[a] = Mind__command[a]; }
  }
  law energy_closed"""),
        (path, CALL, CALL.replace("Mind__command[a], Mind__force[a]", "Mind__force[a], Mind__command[a]")),
        (path, CALL, CALL.replace("Mind__command[a]", "prev Mind__command[a]")),
        (path, "dynamics settle @fast", "dynamics settle @slow"),
        (body, "available >= tariff", "available > tariff"),
        (body, "tariff(request, force)", "tariff(force, request)"),
        (body, "1 + clamp(force, 1, 4)", "1 + clamp(force, 1, 3)"),
        (body, "{ 1 + clamp(force", "{ 2 + clamp(force"),
    ]
    for target, old, new in faults[:2] if small else faults:
        text = source if target == path else std
        mutant = replace_once(text, old, new)
        if new.endswith("@slow"):
            mutant = replace_once(mutant, "clock fast = @1x;", "clock fast = @1x;\n  clock slow = @4x;")
            # Keep this a typed cross-clock world. A failed elaboration
            # would say nothing about the reachable-state proof gate.
            mutant = replace_once(mutant, CALL, "Body__floor_guard(hold(Mind__command[a]), "
                                  "hold(Mind__force[a]), hold(Body__charge[a]))")
            mutant = replace_once(mutant, "Body__tariff(Body__action[a]",
                                  "Body__tariff(hold(Body__action[a])")
            mutant = replace_once(mutant, "=> Body__action[a]", "=> hold(Body__action[a])")
        target.write_text(mutant)
        try:
            check_guard(path, False)
            if new == "request <= 21":
                # A larger upper bound breaks settlement, while conservation
                # and the six paths still agree on the incorrect action.
                frames, _, result, _ = checked_pair(path, 2)
                require(frames.read(1, "field.Body__action")[22] == 21, "code 21 was not exposed")
                require(result["laws"]["energy_closed"], result["laws"])
        finally:
            target.write_text(text)


def compare(path, ticks):
    proof = check_guard(path, True)
    frames, _, result, ms = checked_pair(path, ticks)
    left = [48] * len(REQUESTS)
    spent = [0] * len(REQUESTS)
    frames.field(0, "Body__charge", left)
    frames.field(0, "Body__heat", spent)
    frames.field(0, "Body__action", spent)
    seen, denied, exact = set(), set(), set()
    for t in range(1, ticks+1):
        force = [-(2**31), 2**31-1][t-1] if t <= 2 else (t-1) % 8
        actions = []
        for i, request in enumerate(REQUESTS):
            valid = request in range(21)
            fee = price(request, force) if valid else None
            approved = valid and left[i] >= fee
            if approved:
                seen.add(request)
                if left[i] == fee:
                    exact.add(request)
            else:
                denied.add(request)
            action = request if approved else 0
            actions.append(action)
            debit = min(left[i], price(action, force))
            left[i] -= debit
            spent[i] += debit
        for k in ("request", "Mind__command"):
            frames.field(t, k, REQUESTS)
        for k in ("strength", "Mind__force"):
            frames.field(t, k, [force]*len(REQUESTS))
        frames.field(t, "Body__action", actions)
        frames.field(t, "Body__charge", left)
        frames.field(t, "Body__heat", spent)
    require(seen == set(range(21)) and set(REQUESTS) - seen <= denied, (seen, denied))
    if ticks >= 50:
        require(denied == set(REQUESTS) and exact and not any(left), (denied, exact, left))
    require(result["probes"] == {"spending": sum(spent), "actions": sum(actions)}, result["probes"])
    print(json.dumps(dict(proof=proof, steps=ticks, state=result["stateHash"],
                          paid=len(seen), denied=len(denied), exact=sorted(exact), cold_ms=ms)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        p = Path(folder)
        (p / "examples").mkdir()
        shutil.copytree(ROOT / "cartridges/std", p / "std")
        fixture = p / "examples" / SOURCE.name
        shutil.copyfile(SOURCE, fixture)
        faults(fixture, p / "std" / BODY.name, args.small)
        compare(fixture, 2 if args.small else 50)
    check_guard(WORLD, True, n=2)


if __name__ == "__main__":
    main()
