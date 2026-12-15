#!/usr/bin/env python3
"""A wrong bill can preserve every inventory and pass the action guard."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

from v2_matrix import run
from v2_seam import checked, checked_pair, require
from v2_settlement import BODY, SOURCE, WORLD, REQUESTS, price, replace_once

TARIFF = "Body__tariff(Body__action[a], Mind__force[a])"
CHEAP = TARIFF + " - 1"
SAMPLE = [0, 11, 18, 20]
THEOREM = "WrelaVerify.Floor.Billing.paid_action"
STATEMENT = "WrelaVerify.Floor.Billing.statement"


def fixture(small):
    # Use the checked-in dispatch verbatim. Vary the policy input only.
    source, world = SOURCE.read_text(), WORLD.read_text()
    account = world[world.index("  dynamics account "):world.index("  dynamics body_step ")]
    require(account.count(TARIFF) == 1, account)
    source = source[:source.index("  dynamics account ")] + account + source[source.index("  law energy_closed"):]
    if small:
        source = replace_once(source, "fin(25)", "fin(4)")
        source = (source[:source.index("      store request[a]")] +
                  "      store request[a] = if i == 0 { 0 } else { if i == 1 { 11 } "
                  "else { if i == 2 { 18 } else { 20 } } };\n" +
                  source[source.index("      store strength[a]"):])
    n = len(SAMPLE if small else REQUESTS)
    return replace_once(source, "Body__charge[a] + Body__heat[a]) == 1200;",
                        "Body__charge[a] + Body__reserve[a] + Body__heat[a] + "
                        f"Body__acoustic[a]) == {240*n};")


def check_payment(path, n, expected, law="energy_closed"):
    data, _ = checked("inspect", path, "--stage", "laws")
    guard = data["settlement"]
    require(guard["proved"] and guard["owners"] == n and guard["paid"] is expected, guard)
    require(data["laws"] and all(x["integerConservation"] and x["proved"] for x in data["laws"]),
            data["laws"])
    trial, _ = run("prove", path, "--require-integer", law, "--require-payment")
    require(trial.returncode == (0 if expected else 1), (trial.stdout, trial.stderr))
    require("settlement PROVED" in trial.stdout, trial.stdout)
    if expected:
        require(guard["payment"] == THEOREM and guard["statement"] == STATEMENT
                and guard["paymentReason"] is None and "payment PROVED" in trial.stdout, guard)
    else:
        require(guard["payment"] is None and guard["statement"] is None and guard["paymentReason"]
                and "--require-payment needs a proof" in trial.stderr, (guard, trial.stderr))
    return guard


def mutants(path, body, n, small):
    mutations = [
        (path, TARIFF, CHEAP),
        (body, "cmd == 0 && available", "cmd >= 0 && available"),
        (path, TARIFF, TARIFF.replace("Mind__force[a]", "Body__charge[a]")),
        (path, TARIFF, TARIFF.replace("Body__action[a]", "Mind__command[a]")),
        (path, TARIFF, TARIFF.replace("Body__action[a]", "prev Body__action[a]")),
        (body, "== 18 { 3 }", "== 18 { 2 }"),
        (path, "Body__radiated(Body__action[a])", "0"),
        (path, "Body__rest(Body__action[a]", "Body__rest(Mind__command[a]"),
        (path, "  dynamics account ", """  dynamics reprice @fast (locality: 0, rewind: none) {
    for a: Agent { store cursor[a] = 0; }
  }
  dynamics account """),
        # Send the work to the wrong sink while preserving the same inventory.
        (path, "store Body__heat[a] = Body__heat[a] + paid;",
         "store Body__acoustic[a] = Body__acoustic[a] + paid;"),
    ]
    for target, site, bad in mutations[:2] if small else mutations:
        text = target.read_text()
        target.write_text(replace_once(text, site, bad))
        try:
            check_payment(path, n, False)
            if bad == CHEAP:
                frames, _, out, _ = checked_pair(path, 2)
                # The force is INT_MIN on the first tick. Code 11 costs three.
                j = (SAMPLE if small else REQUESTS).index(11)
                require(frames.read(1, "field.Body__charge")[j] == 46
                        and frames.read(1, "field.Body__action")[j] == 11
                        and out["laws"]["energy_closed"], "discount was not observable")
        finally:
            target.write_text(text)
    return 2 if small else len(mutations)


def compare(path, requests, ticks, rejected):
    n = len(requests)
    check_payment(path, n, True)
    frames, _, out, ms = checked_pair(path, ticks)
    charge, reserve, heat, acoustic = [48]*n, [192]*n, [0]*n, [0]*n
    cases = set()

    def books(t):
        for k, xs in zip(("charge", "reserve", "heat", "acoustic"),
                         (charge, reserve, heat, acoustic)):
            frames.field(t, "Body__" + k, xs)
        require(all(sum(v) == 240 for v in zip(charge, reserve, heat, acoustic)), t)

    books(0)
    for t in range(1, ticks+1):
        force = [-(2**31), 2**31-1][t-1] if t <= 2 else (t-1) % 8
        actions = []
        for i, cmd in enumerate(requests):
            valid = cmd in range(21)
            approved = valid and charge[i] >= price(cmd, force)
            action = cmd if approved else 0
            actions.append(action)
            if valid and not approved:
                cases.add("denied")
            if action == 0 and charge[i] <= 60 and reserve[i] >= 4:
                charge[i] += 4
                reserve[i] -= 4
                cases.add("recovery")
            due = price(action, force)
            spent = min(charge[i], due)
            if spent == 0:
                cases.add("empty")
            elif action:
                cases.add("paid")
            radio = {11: 1, 18: 3, 20: 3}.get(action, 0)
            if radio:
                cases.add("radiated")
            charge[i] -= spent
            heat[i] += spent - radio
            acoustic[i] += radio
        frames.field(t, "Mind__command", requests)
        frames.field(t, "Mind__force", [force]*n)
        frames.field(t, "Body__action", actions)
        books(t)
    require({"recovery", "paid", "radiated"} <= cases, cases)
    if ticks > 240:
        require({"denied", "empty"} <= cases and not any(charge+reserve), cases)
    require(out["probes"] == {"spending": sum(heat), "actions": sum(actions)}, out["probes"])
    print(json.dumps(dict(owners=n, ticks=ticks, theorem=THEOREM, cases=sorted(cases),
                          rejected=rejected, state=out["stateHash"], cold_ms=ms)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    requests = SAMPLE if args.small else REQUESTS
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "examples").mkdir()
        (root / "std").mkdir()
        body = root / "std" / BODY.name
        shutil.copyfile(BODY, body)
        path = root / "examples" / SOURCE.name
        path.write_text(fixture(args.small))
        rejected = mutants(path, body, len(requests), args.small)
        compare(path, requests, 2 if args.small else 256, rejected)
    check_payment(WORLD, 2, True, law="body_energy_closed")


if __name__ == "__main__":
    main()
