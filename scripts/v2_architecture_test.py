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


if __name__ == "__main__":
    unittest.main()
