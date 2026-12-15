#!/usr/bin/env python3
"""Negative controls for the real checker and the dependency selector."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import v2_evidence as evidence
from v2_discriminate import (BODY, CART, MIND, REGION, SEAM, SUITES, TRANSFER, WATER,
                             affected, qualify, replace, solve)


def trial():
    return dict(ticks=1, probes=["left", "right"], available=[0, 1],
                contract=[["a", ["zero", [[0], [0]]]], ["b", ["one", [[0], [1]]]],
                          ["c", ["two", [[1], [0]]]]],
                readings=[["a", [[0], [0]]], ["b", [[0], [1]]], ["c", [[1], [0]]]])


class Qualification(unittest.TestCase):
    def test_minimum(self):
        self.assertEqual(solve(trial()), ["left", "right"])
        for allowed in ([], [0], [1]):
            with self.assertRaisesRegex(ValueError, "collision"):
                solve(dict(trial(), available=allowed))

    def test_invariance(self):
        t = trial()
        t["contract"][2][1][0] = "zero"
        self.assertEqual(solve(t), ["right"])
        # Every label can still be recovered from both raw coordinates,
        # but one separates a pair required to stay indistinguishable.
        t["contract"].append(["d", ["two", [[1], [1]]]])
        t["readings"].append(["d", [[1], [1]]])
        with self.assertRaisesRegex(ValueError, "collision b vs d"):
            solve(t)

    def test_no_vacuous_success(self):
        t = trial()
        for contract in ([], t["contract"][:1], [t["contract"][0]] + t["contract"]):
            with self.assertRaisesRegex(ValueError, "inactive"):
                solve(dict(t, contract=contract, readings=[[n, s] for n, (_, s) in contract]))
        for bad in (dict(ticks=0), dict(ticks=2), dict(available=[2]),
                    dict(available=[0, 0]), dict(probes=["left", "left"])):
            with self.assertRaisesRegex(ValueError, "invalid"):
                solve(dict(t, **bad))
        for _, row in t["contract"]:
            row[0] = "same"
        with self.assertRaisesRegex(ValueError, "inactive"):
            solve(t)

    def test_untrusted_measurements(self):
        t = trial()
        data = t["readings"]
        edited = deepcopy(data)
        edited[0][1][1] = [9]
        for bad in ([], data[1:], data[::-1], data + data, edited):
            with self.assertRaisesRegex(ValueError, "readings differ"):
                solve(dict(t, readings=bad))

    def test_shrinking_family(self):
        exp = SimpleNamespace(family="transfer", runs={"forward": {}, "backward": {}})
        with self.assertRaisesRegex(AssertionError, "changed challenge roster"):
            qualify(exp, ["p"], [("forward", "a", [[1]]), ("backward", "b", [[2]])],
                    [["forward", [[1]]], ["backward", [[2]]]], 1, None)

    def test_verifier_must_reject_and_recover(self):
        t = trial()
        key = ["left", "right"]
        self.assertEqual(len(evidence.challenge(t, key, solve)), 8)
        with self.assertRaisesRegex(AssertionError, "accepted substituted outcome"):
            evidence.challenge(t, key, lambda _: key)

        def broken(_):
            raise ValueError("malformed input")
        with self.assertRaisesRegex(AssertionError, "wrong rejection"):
            evidence.challenge(t, key, broken)

        def sticky(candidate):
            if candidate == t:
                return []
            return solve(candidate)
        with self.assertRaisesRegex(AssertionError, "control failed"):
            evidence.challenge(t, key, sticky)

    def test_invalidation(self):
        self.assertEqual(affected([CART / MIND]), ["learner"])
        before = {"shared": {"oracle": "A"}, "local": {"learner": {MIND: "1"}, "transfer": {}}}
        after = deepcopy(before)
        after["local"]["learner"][MIND] = "2"
        self.assertEqual(evidence.changes(before, after), {"learner": [MIND], "transfer": []})
        del after["shared"]["oracle"]
        after["shared"]["new"] = "new"
        self.assertEqual(evidence.changes(before, after)["transfer"], ["new", "oracle"])
        with self.assertRaisesRegex(AssertionError, "different family scope"):
            evidence.changes(before, dict(after, local={}))

    def test_report_and_fresh_measurements(self):
        row = {"runs": {"a": {"trace": "observed"}}, "challenges": ["missing case"]}
        families = {"test": row}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trial.json"
            evidence.save(path, False, {"local": {"test": {}}}, families)
            old = evidence.read(path, {"test": ["a"]})
            evidence.compare(old["families"], families)
            with self.assertRaises(FileExistsError):
                evidence.save(path, False, {}, {})
            path.write_text(path.read_text().replace("observed", "edited"))
            with self.assertRaisesRegex(AssertionError, "damaged"):
                evidence.read(path, {"test": ["a"]})
            # Even a newly checksummed lie fails comparison against a fresh run.
            old["families"]["test"]["runs"]["a"]["trace"] = "edited"
            with self.assertRaisesRegex(AssertionError, "execution changed"):
                evidence.compare(old["families"], families)
            with self.assertRaisesRegex(AssertionError, "trial or controls changed"):
                evidence.compare(families, {"test": dict(row, challenges=[])})

    def test_scope(self):
        self.assertEqual(set(SUITES), {"witness", "transfer", "seam", "private", "watershed", "parir", "influence", "learner"})
        self.assertEqual(affected([CART / TRANSFER]), ["transfer"])
        self.assertEqual(affected([CART / SEAM]), ["seam", "private", "influence"])
        for src in BODY:
            self.assertEqual(affected([CART / src]), ["witness", "seam", "private", "influence", "learner"])
        self.assertEqual(affected([CART / REGION, CART / WATER]), ["watershed"])
        self.assertEqual(affected([CART / TRANSFER, CART / "unknown"]), list(SUITES))
        for src in ("", "xx"):
            with self.assertRaises(AssertionError):
                replace(src, "x", "y")


if __name__ == "__main__":
    unittest.main()
