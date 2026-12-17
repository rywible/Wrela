#!/usr/bin/env python3
"""Fail-closed controls for the change gate and for actual lowered access metadata."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import review_change
import v2_architecture as gate
from v2_witness import footprint


def snapshot():
    return {"contracts": {"law": {"signature": "strong", "binders": 1, "owner": "WrelaVerify",
                                  "uses": ["WrelaCore"]}},
            "files": {"spec/WrelaCore.lean": "v1"},
            "edges": {"WrelaCore": [], "WrelaIR": ["WrelaCore"], "WrelaVerify": ["WrelaIR"],
                      "other": []}}


class Controls(unittest.TestCase):
    def test_old_and_new_consumers(self):
        old = snapshot()
        new = deepcopy(old)
        new["files"]["spec/WrelaCore.lean"] = "v2"
        new["edges"]["WrelaIR"] = []
        new["edges"]["other"] = ["WrelaCore"]
        result = gate.delta(old, new)
        self.assertEqual(set(result["affectedModules"]), set(old["edges"]))
        self.assertEqual(result["affectedTheorems"], ["law"])
        self.assertEqual(result["removedEdges"], [("WrelaIR", "WrelaCore")])
        self.assertFalse(result["broadInvalidation"])

    def test_local_and_unknown_edits(self):
        old = snapshot()
        new = deepcopy(old)
        new["files"]["spec/WrelaVerify.lean"] = "new"
        self.assertEqual(gate.delta(old, new)["affectedModules"], ["WrelaVerify"])
        new["files"]["scripts/check-v2.sh"] = "new"
        change = gate.delta(old, new)
        self.assertTrue(change["broadInvalidation"])
        self.assertEqual(change["reviewChanges"], ["scripts/check-v2.sh"])

    def test_theorem_and_predicate_regression(self):
        rows = snapshot()["contracts"]
        rows["@meaning"] = dict(rows["law"])
        for k in rows:
            for edit in (None, {"signature": "weaker"}, {"binders": 2}):
                after = deepcopy(rows)
                if edit is None:
                    del after[k]
                else:
                    after[k].update(edit)
                with self.assertRaisesRegex(AssertionError, "retained obligations failed"):
                    gate.retain(rows, after)
        gate.retain(rows, dict(rows, stronger=rows["law"]))

    def test_redundancy_is_advisory(self):
        edges = snapshot()["edges"]
        edges["WrelaVerify"].append("WrelaCore")
        self.assertEqual(gate.redundant(edges), [["WrelaVerify", "WrelaCore"]])

    def test_crate_bounds_even_when_renamed(self):
        packages = json.loads(gate.command(["cargo", "metadata", "--no-deps", "--format-version", "1",
                                             "--locked", "--offline"]))["packages"]
        self.assertTrue(gate.crate_graph(packages))
        abi = next(p for p in packages if p["name"] == "wrela-abi")
        abi["dependencies"].append(dict(name="wrela-host", rename="innocent",
                                         path=str(gate.ROOT / "crates/wrela-host")))
        with self.assertRaisesRegex(AssertionError, "forbidden crate import"):
            gate.crate_graph(packages)

    def test_private_access_and_route(self):
        abi = dict(columns=[dict(name="field."+n, seg="state", off=4*i, bytes=4)
                            for i, n in enumerate(["Sense__sensorium", "intent", "world"])])
        policy = dict(policy="read", privateAndIntentFields=["intent"], owners=2,
                      privateHistory=True, packetFields=["Sense__sensorium"])
        r = dict(name="read", ops=2, card=2, reads=[0], writes=[4], portReads=[], portWrites=[])
        result = dict(route="wordRegions", dispatches=1, regions=[r])
        self.assertTrue(footprint(abi, result, policy))
        for bad in (dict(reads=[0, 8]), dict(writes=[0]), dict(ops=0), dict(portReads=[[True, 0]]),
                    dict(reads=[12]), dict(reads=[])):
            with self.assertRaises(AssertionError):
                footprint(abi, dict(result, regions=[dict(r, **bad)]), policy)
        with self.assertRaises(AssertionError):
            footprint(abi, dict(result, regions=[]), policy)

    def test_reviewer_rejects_control_edits(self):
        with TemporaryDirectory() as d:
            root = Path(d).resolve()
            files = {}
            for name in ["scripts/v2_architecture.py", "spec/obligations.tsv"]:
                p = root / name
                p.parent.mkdir(exist_ok=True)
                p.write_text("frozen")
                files[name] = gate.digest(p)
            review_change.verify_controls(root, files)
            p.write_text("changed")
            with self.assertRaisesRegex(ValueError, "control changed"):
                review_change.verify_controls(root, files)

    def test_tcb_rust_lock_rejects_unauthorized_src_sidecars_and_wgsl(self):
        with TemporaryDirectory() as d:
            root = Path(d).resolve()
            # Clean allowlisted TCB tree passes (comments mentioning forbidden names are ignored).
            mind = root / "crates/wrela-gpu/src/mind_gpu.rs"
            mind.parent.mkdir(parents=True)
            mind.write_text("//! ZERO real_mind::* and ZERO @compute WGSL.\npub fn ok() -> i32 { 0 }\n")
            host_lib = root / "crates/wrela-host/src/lib.rs"
            host_lib.parent.mkdir(parents=True)
            host_lib.write_text("pub mod wmind04_io;\n")
            gate.check_tcb_rust_lock(root)

            # Negative control 1: unauthorized new `.rs` file under `crates/wrela-host/src/`.
            rogue = root / "crates/wrela-host/src/rogue_neural_sidecar.rs"
            rogue.write_text("pub fn sneak() -> i32 { 42 }\n")
            with self.assertRaisesRegex(AssertionError, "unauthorized .rs file"):
                gate.check_tcb_rust_lock(root)
            rogue.unlink()

            # Negative control 2: hand-written `@compute` WGSL in `crates/wrela-gpu/src/mind_gpu.rs`.
            mind.write_text('pub const BAD: &str = "@compute @workgroup_size(64) fn bad() {}";\n')
            with self.assertRaisesRegex(AssertionError, "hand-written WGSL"):
                gate.check_tcb_rust_lock(root)
            mind.write_text("pub fn ok() -> i32 { 0 }\n")

            # Negative control 3: forbidden sidecar import/declaration anywhere in `crates/`.
            host_lib.write_text("pub mod real_mind;\n")
            with self.assertRaisesRegex(AssertionError, "forbidden deleted sidecar"):
                gate.check_tcb_rust_lock(root)
            host_lib.write_text("pub mod wmind04_io;\n")

            # Negative control 4: forbidden `MindGpuEngine`, `northlight_v8b_assets`, or Rust `AgentMindV2` in tests.
            bad_test = root / "crates/wrela-cli/tests/sneak.rs"
            bad_test.parent.mkdir(parents=True)
            bad_test.write_text("fn t() { let _ = northlight_v8b_assets::x(); }\n")
            with self.assertRaisesRegex(AssertionError, "forbidden deleted sidecar"):
                gate.check_tcb_rust_lock(root)
            bad_test.write_text("struct AgentMindV2 { x: i32 }\n")
            with self.assertRaisesRegex(AssertionError, "forbidden deleted sidecar"):
                gate.check_tcb_rust_lock(root)
            # Quoted `.Wrela` cartridge paths like `"AgentMindV2.Wrela"` remain allowed in tests.
            bad_test.write_text('const P: &str = "cartridges/showcase/AgentMindV2.Wrela";\n')
            gate.check_tcb_rust_lock(root)
            bad_test.unlink()
            gate.check_tcb_rust_lock(root)


if __name__ == "__main__":
    unittest.main()
