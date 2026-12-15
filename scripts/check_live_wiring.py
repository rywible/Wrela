#!/usr/bin/env python3
"""Source lint, checked private history and live six-path witnesses for §4.2.

Source lint is deliberately conservative. Only Lean decides whether a policy
is isolated. The influence witnesses must execute even on a lint-clean tree.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WORLD = ROOT / "cartridges/showcase/EmbodiedWorld.Wrela"
MIND = WORLD.with_name("AgentMindV2.Wrela")
BODY = ROOT / "cartridges/std/body_21.Wrela"
SENSE = BODY.with_name("sensorium_24d.Wrela")
ACTUATORS = {"command", "force", "aperture", "tilt", "distance", "voice"}
BANNED = ("minerock", "smeltsteel", "forage", "agentgoal", "skidx", "guestgenome",
          "reward", "payoff", "friendshipmeter", "replytemplate")
WITNESSES = {
    "frontier_body": (
        "body_schema_swaps_axes_and_rejects_a_duplicated_axis",
        "bounded_steering_changes_the_hit_and_never_silently_clips",
        "every_command_has_a_paid_physical_effect",
        "packed_segment_gate_and_redirected_speaker",
        "hearing_requires_paid_range_and_both_referent_paths",
    ),
    "frontier_store": (
        "store_requires_irreversible_scope_and_keeps_blanket",
        "private_history_protects_every_commit_and_rejects_world_injection",
        "packet_codec_preserves_signed_lanes_and_copy_boundaries",
        "packet_projection_guards_and_table_conflict",
        "optical_sampling_is_a_world_capability",
    ),
    "frontier_prediction": (
        "private_prediction_scores_the_prior_and_rejects_reversed_learning",
        "missing_delivery_preserves_weights_and_clears_the_trace_input",
        "moving_showcase_scores_each_owners_next_packet",
        "changing_the_private_predictor_reaches_a_later_intent",
        "local_competition_is_signed_sparse_and_reaches_the_body",
        "private_memory::replay_owner_tables_traces_and_phasors",
        "online_replay_rejects_the_first_wrong_lane_even_after_recovery",
        "signed_packet_lens_checks_both_octets_and_padded_rows",
        "lens_aligns_forecasts_with_the_next_commit_and_preserves_state",
    ),
    "frontier_visibility": (
        "masked_and_visible_agents_swap_places",
        "redirected_ray_fails_at_first_sample",
        "hidden_referent_preserves_all_pixels_and_walsh_coefficients",
        "fovea_receives_observed_wht_and_rejects_wrong_zoom",
    ),
}


def code(source):
    return re.sub(r"//[^\n]*|/\*.*?\*/", " ", source, flags=re.S)


def identifiers(text):
    for token in re.findall(r"[A-Za-z_]\w*", code(text)):
        key = token.lower().replace("_", "")
        if any(word in key for word in BANNED):
            yield f"prohibited capability or incentive identifier {token}"


def wiring(world, mind, body, sense):
    world, mind, body, sense = (code(text) for text in (world, mind, body, sense))
    declared = re.findall(r"\bfield\s+(\w+)\s*\[Agent\]\s*:\s*i32\s*=\s*\d+\s*@actuator\s*;", mind)
    if set(declared) != ACTUATORS or len(declared) != mind.count("@actuator"):
        yield f"unexpected actuator interface {declared}"
    if any("@actuator" in src for src in (world, body, sense)):
        yield "extra actuator port outside the mind"
    if re.search(r"\bMind__\w+\s*\[\s*(?!a\s*\])\S", world):
        yield "cross-agent controller access"
    kernels = re.split(r"\bdynamics\s+", world)
    policy = [k for k in kernels[1:] if re.match(r"policy\s+@\w+\s+blanket\(a\)", k)]
    if len(policy) != 1:
        yield "expected one policy with an owner blanket"
        return
    if re.search(r"\bBody__|\bto_[iu]32\s*\(\s*a\s*\)|\b(?:ht_get|ht_put|sheaf_h1)\s*\(", policy[0]):
        yield "raw body, owner ID or shared lookup in policy"
    outputs = policy[0]
    other = "\n".join(k for k in kernels[1:] if k != outputs)
    for required in ("learn", "loss", "predict_packet"):
        if not re.search(rf"\bstep\s+{required}\s*\(", mind) or not re.search(
                rf"\bMind__{required}\s*\(", outputs):
            yield f"missing private prediction step {required}"
    if ("fwht8(" not in outputs or "topk8(scores, 2)" not in outputs
            or outputs.count("Mind__select_column(") != 2
            or outputs.count("Mind__read_column(") != 4
            or outputs.count("Mind__integrate_column(") != 8):
        yield "disconnected sparse readout"
    for op in ("ht8_status", "ht8_get", "ht8_put", "hamming", "phasor_re", "phasor_im"):
        if len(re.findall(rf"\b{op}\s*\(", outputs)) != 1:
            yield f"disconnected private memory {op}"
    if not re.search(r"\bfield\s+associations\[Agent\]\s*:\s*htable8\s*=\s*0\s*@mind\s*;", mind):
        yield "expected empty private associations"
    if (not re.search(r"\bfield\s+belief\[Agent\]\s*:\s*hv4k\s*=\s*0\s*@mind\s*;", mind)
            or not re.search(r"\bshear\s+Mind__belief\[a\]\s*\^=", outputs)
            or re.search(r"\bMind__(?:belief|context)\b", other)):
        yield "disconnected or externally used private trace"
    for name in ("filters", "previous_packet", "predicted_sensorium", "winner", "runner", "columns",
                 "associations", "phase_x", "phase_y"):
        ref = rf"\bMind__{name}\s*\[\s*a\s*\]"
        if len(re.findall(rf"\bstore\s+{ref}\s*=", outputs)) != 1 or len(re.findall(ref, outputs)) < 2:
            yield f"disconnected private history {name}"
        if re.search(ref, other):
            yield f"world use of private packet {name}"
    for port in sorted(ACTUATORS):
        ref = rf"\bMind__{port}\s*\[\s*a\s*\]"
        if len(re.findall(rf"\bstore\s+{ref}\s*=", outputs)) != 1:
            yield f"missing or repeated command output {port}"
        if re.search(rf"\b(?:shear|store)\s+{ref}", other) or not re.search(ref, other):
            yield f"overridden or unconsumed {port}"
    if any("Mind__command[" in k and not k.startswith(("policy ", "settle ")) for k in kernels[1:]):
        yield "raw command ID used outside the policy and physical settlement"
    for required in ("tariff", "radiated", "rest", "floor_guard", "thrust_u", "thrust_v",
                     "grasp_release", "contact", "turn", "optical_zoom", "electroreception",
                     "thermal_scan", "sonar_ping", "scent_sample", "vocal_chord_8d", "in_range", "mix"):
        if not re.search(rf"\bstep\s+{required}\s*\(", body) or not re.search(rf"\bBody__{required}\s*\(", other):
            yield f"no live body call to {required}"
    sensing = "\n".join(k for k in kernels[1:] if not k.startswith(("settle ", "body_step ", "policy ")))
    for control in ("gaze", "pitch", "spacing", "emission", "modes", "pointing"):
        if not re.search(rf"\bBody__{control}\s*\[", sensing):
            yield f"dormant sensor control {control}"
    if (sense.count("@sensorium") != 1 or
            not re.search(r"\bfield\s+sensorium\s*\[Agent\]\s*:\s*leech24\s*=\s*0\s*@sensorium\s*;", sense)
            or any("@sensorium" in src for src in (world, body, mind))):
        yield "expected one signed 24-lane input"
    if not re.search(r"\bstore\s+Sense__sensorium\[a\]\s*=\s*pack24\s*\(", sensing):
        yield "no packet delivery"
    if re.findall(r"\bSense__\w+\b", outputs) != ["Sense__sensorium"]:
        yield "expected a single packet binding in policy"
    for projection, arg, width, source in (("lane8", "wht", 8, sensing), ("lane24", "sample", 24, outputs)):
        indices = re.findall(rf"\b{projection}\s*\(\s*{arg}\s*,\s*(\d+)\s*\)", source)
        if set(map(int, indices)) != set(range(width)):
            yield f"incomplete {projection} coverage"
    if not re.search(r"\bwalsh8\s*\(Sense__luma\[a\]\)", sensing):
        yield "disconnected Walsh input"
    if not re.search(r"\bsdf_luma8\s*\(terrain,\s*pos\[a\]", sensing):
        yield "disconnected optical pose"


def self_test():
    for name in ["MineRock", "smelt_steel", "FORAGE", "agent__Goal", "SK_IDX_skill",
                 "flatActionReward", "pay_off", "GuestGenome"]:
        if not list(identifiers(f"step {name}(x: i32) -> i32 {{ x }}")):
            raise RuntimeError(f"identifier mutation escaped: {name}")
    src, mind, body, sense = (path.read_text() for path in (WORLD, MIND, BODY, SENSE))
    for anchor, change, marker in [
        ("Mind__voice[a]", "Mind__voice[b]", "cross-agent"),
        ("Body__thermal_scan(", "unused(", "thermal_scan"),
        ("Body__pointing[b]", "0", "pointing"),
        ("walsh8(Sense__luma[a])", "Sense__luma[a]", "Walsh"),
        ("lane8(wht, 7)", "lane8(wht, 0)", "lane8"),
        ("lane24(sample, 23)", "lane24(sample, 22)", "lane24"),
        ("Sense__sensorium[a] = pack24", "Sense__sensorium[a] = detached", "delivery"),
        ("blanket(a)", "", "blanket"),
        ("store Mind__command[a] =", "let lost =", "command output"),
        ("Mind__learn(", "old(", "private prediction"),
        ("topk8(scores, 2)", "scores", "sparse readout"),
        ("Mind__integrate_column(3,", "other(3,", "sparse readout"),
        ("Mind__read_column(response, next)", "lead", "sparse readout"),
        ("ht8_get(bank,", "ht_get(bank,", "private memory"),
        ("hamming(Mind__belief", "distance(Mind__belief", "private memory"),
        ("phasor_re(", "phasor_im(", "private memory"),
        ("shear Mind__belief[a]", "shear Mind__context[a]", "private trace"),
        ("store Mind__associations[a]", "let stale", "private history"),
        ("store Mind__predicted_sensorium[a]", "let discarded", "private history"),
        ("Mind__previous_packet[a]);", "sample);", "private history"),
    ]:
        bad = src.replace(anchor, change)
        if src == bad or not any(marker in why for why in wiring(bad, mind, body, sense)):
            raise RuntimeError(f"wiring mutation escaped: {anchor}")
    try:
        check_log("test missing ... ok\n")
    except RuntimeError:
        return
    raise RuntimeError("empty suite accepted")


def check_log(log):
    for names in WITNESSES.values():
        for name in names:
            if not re.search(rf"^test {name} \.\.\. ok$", log, re.M):
                raise RuntimeError(f"missing live test {name}")


def guard(source_only=False, cargo_log=None):
    self_test()
    faults = []
    sources = sorted((ROOT / "cartridges").rglob("*.Wrela"))
    for path in sources:
        faults.extend(f"{path.relative_to(ROOT)}: {msg}" for msg in identifiers(path.read_text()))
    faults.extend(wiring(*(p.read_text() for p in (WORLD, MIND, BODY, SENSE))))
    if faults:
        raise RuntimeError("\n".join(faults))
    verdict = subprocess.run([ROOT / "target/debug/wrela", "inspect", WORLD, "--stage", "isolation"],
                             cwd=ROOT, text=True, check=True, capture_output=True)
    report = json.loads(verdict.stdout)
    if not (report["privateHistory"] is True and report["policy"] == "policy"
            and report["owners"] == 2 and report["packetFields"] == ["Sense__sensorium"]
            and report["privateTables"] == ["Mind__associations"]
            and report["settlement"]["proved"] is True and report["settlement"]["owners"] == 2
            and report["settlement"]["theorem"] == "WrelaVerify.Floor.settled_action"
            and report["settlement"]["bound"] == "WrelaVerify.Floor.admissible"
            and report["settlement"]["paid"] is True
            and report["settlement"]["payment"] == "WrelaVerify.Floor.Billing.paid_action"
            and report["settlement"]["statement"] == "WrelaVerify.Floor.Billing.statement"
            and report["settlement"]["ownerLedger"] == "WrelaVerify.Floor.Billing.owner_closed"
            and all(f"Mind__{k}" in report["privateAndIntentFields"]
                    for k in [*ACTUATORS, "winner", "runner", "columns", "associations", "belief",
                              "phase_x", "phase_y", "context"])
            and {"Mind__predicted_sensorium", "Mind__previous_packet", "Mind__filters"}
            <= set(report["privatePackets"])):
        raise RuntimeError(f"private history not proved: {report}")
    if source_only:
        print("Source and private-history checks passed. Physical witnesses pending.")
        return
    if cargo_log:
        log = cargo_log.read_text()
    else:
        args = ["cargo", "test", "--offline", "--locked", "-p", "wrela-cli"]
        for suite in WITNESSES:
            args.extend(["--test", suite])
        proc = subprocess.run([*args, "--", "--test-threads=1"], cwd=ROOT,
                              stdout=subprocess.PIPE, text=True)
        print(proc.stdout, end="")
        proc.check_returncode()
        log = proc.stdout
    check_log(log)
    print(json.dumps({"cartridges": len(sources), "actuators": 21, "sourceHistory": True,
                      "settlementProof": report["settlement"]["proved"],
                      "paymentProof": report["settlement"]["paid"],
                      "physicalDependencyProof": report["physicalDependencies"],
                      "physicalWitnesses": sum(map(len, WITNESSES.values()))}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--source-only", action="store_true", help="fast lint and private-history proof")
    options.add_argument("--cargo-log", type=Path, help="test log from this CI job")
    try:
        guard(**vars(parser.parse_args()))
    except (RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
