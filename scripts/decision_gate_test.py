#!/usr/bin/env python3
"""Unit tests (offline) and optional live calibration smoke tests for decision_gate.py."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_gate as dg  # noqa: E402


class OfflineDecisionGateTests(unittest.TestCase):
    def test_optional_skips_cleanly_without_key(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                code = dg.main(["--optional", "--json", "diff", "--stdin"])
            self.assertEqual(code, 0)
            data = json.loads(buf.getvalue())
            self.assertTrue(data["skipped"])
            self.assertTrue(data["passed"])

    def test_missing_key_without_optional_exits_2(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                code = dg.main(["--json", "diff", "--stdin"])
            self.assertEqual(code, 2)

    def test_preset_scoping_excludes_desk_questions_on_outdoor(self):
        outdoor_qs = set(dg.VISUAL_PRESETS["outdoor"]["questions"].keys())
        desk_qs = set(dg.VISUAL_PRESETS["desk"]["questions"].keys())
        self.assertNotIn("underdesk_crushed_black", outdoor_qs)
        self.assertNotIn("has_voronoi_or_grid_floor", outdoor_qs)
        self.assertIn("underdesk_crushed_black", desk_qs)
        self.assertIn("has_puddle_or_water_artifact", outdoor_qs)

    def test_visual_rejects_humanoid_and_accepts_nativerig(self):
        with tempfile.NamedTemporaryFile(suffix=".jpg") as tf:
            tf.write(b"\xff\xd8\xff\xe0fakejpeg")
            tf.flush()

            fake_fail = {
                "answers": {
                    "has_humanoid_figure": {"type": "noul", "noul": 0.95, "confidence": 0.95},
                    "has_floating_shard_entity": {"type": "noul", "noul": 0.02, "confidence": 0.98},
                    "has_blocky_dirt_cube": {"type": "noul", "noul": 0.03, "confidence": 0.97},
                    "has_puddle_or_water_artifact": {"type": "noul", "noul": 0.05, "confidence": 0.95},
                    "has_floating_or_submerged_prop": {"type": "noul", "noul": 0.10, "confidence": 0.90},
                    "sparse_or_lowpoly_foliage": {"type": "noul", "noul": 0.20, "confidence": 0.80},
                    "photorealism_score": {"type": "score", "score": 1.2, "confidence": 0.7},
                    "primary_defect": {"type": "choice", "choice": "humanoid_violation", "confidence": 0.90},
                },
                "usage": {"total_input_tokens": 2000, "total_output_tokens": 0},
            }
            with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
                with mock.patch.object(dg, "call_decisions_api", return_value=(150.0, fake_fail)):
                    buf = io.StringIO()
                    with mock.patch("sys.stdout", buf):
                        code = dg.main(["--json", "visual", "--preset", "outdoor", "--expect-nativerig", tf.name])
            self.assertEqual(code, 1)
            rep = json.loads(buf.getvalue())
            self.assertFalse(rep["passed"])
            self.assertEqual(len(rep["items"][0]["failures"]), 2)

    def test_multi_angle_sends_single_shared_prefill(self):
        with tempfile.NamedTemporaryFile(suffix=".jpg") as f1, tempfile.NamedTemporaryFile(suffix=".jpg") as f2:
            f1.write(b"\xff\xd8\xff\xe0a")
            f2.write(b"\xff\xd8\xff\xe0b")
            f1.flush()
            f2.flush()
            fake_ok = {
                "answers": {
                    "has_humanoid_figure": {"type": "noul", "noul": 0.01, "confidence": 0.99},
                    "has_floating_shard_entity": {"type": "noul", "noul": 0.96, "confidence": 0.96},
                    "diorama_quality_drop_off_axis": {"type": "noul", "noul": 0.12, "confidence": 0.88},
                    "has_terrain_or_water_artifact": {"type": "noul", "noul": 0.08, "confidence": 0.92},
                    "has_floor_or_lighting_artifact": {"type": "noul", "noul": 0.05, "confidence": 0.95},
                    "consistent_biome_and_lighting": {"type": "noul", "noul": 0.91, "confidence": 0.91},
                    "photorealism_score": {"type": "score", "score": 2.9, "confidence": 0.78},
                    "primary_defect": {"type": "choice", "choice": "none_clean", "confidence": 0.80},
                },
                "usage": {"total_input_tokens": 3500, "total_output_tokens": 0},
            }
            with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
                with mock.patch.object(dg, "call_decisions_api", return_value=(400.0, fake_ok)) as m:
                    buf = io.StringIO()
                    with mock.patch("sys.stdout", buf):
                        code = dg.main(["--json", "visual", "--preset", "multi_angle", "--expect-nativerig", f1.name, f2.name])
            self.assertEqual(code, 0)
            self.assertEqual(m.call_count, 1)  # Single shared prefill for all angles!
            sent_blocks = m.call_args.args[1]
            img_blocks = [b for b in sent_blocks if b.get("type") == "image"]
            self.assertEqual(len(img_blocks), 2)

    def test_diff_empty_skips_api_call(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
            with mock.patch.object(dg, "call_decisions_api") as m:
                with mock.patch("sys.stdin", io.StringIO("   \n")):
                    buf = io.StringIO()
                    with mock.patch("sys.stdout", buf):
                        code = dg.main(["--json", "diff", "--stdin"])
        self.assertEqual(code, 0)
        self.assertEqual(m.call_count, 0)
        self.assertTrue(json.loads(buf.getvalue())["skipped_empty_diff"])

    def test_diff_rejects_policy_violation(self):
        fake_reject = {
            "answers": {
                "introduces_diorama_or_camera_hack": {"type": "noul", "noul": 0.98, "confidence": 0.98},
                "adds_floats_or_ml_crutch": {"type": "noul", "noul": 0.02, "confidence": 0.98},
                "weakens_test_or_eval_integrity": {"type": "noul", "noul": 0.10, "confidence": 0.90},
                "claims_exceed_evidence": {"type": "noul", "noul": 0.03, "confidence": 0.97},
                "risk_tier": {"type": "choice", "choice": "policy_violation_reject", "confidence": 0.96},
            },
            "usage": {"total_input_tokens": 500, "total_output_tokens": 0},
        }
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
            with mock.patch.object(dg, "call_decisions_api", return_value=(220.0, fake_reject)):
                with mock.patch("sys.stdin", io.StringIO("+fn clears_v8b_cameras_xz() {}")):
                    buf = io.StringIO()
                    with mock.patch("sys.stdout", buf):
                        code = dg.main(["--json", "diff", "--stdin"])
        self.assertEqual(code, 1)
        rep = json.loads(buf.getvalue())
        self.assertFalse(rep["passed"])


def run_live_smoke(api_key_file: Path) -> None:
    renders = Path("/Users/ryanwible/projects/wrela-next-next/.wrela-renders")
    repo = Path("/Users/ryanwible/projects/wrela-next-next")

    print("=== LIVE SMOKE 1: visual --preset underdesk_crop (v10b_underdesk_crop.png) ===")
    rc = dg.main(["--api-key-file", str(api_key_file), "visual", "--preset", "underdesk_crop", str(renders / "northlight_v10b_underdesk_crop.png")])
    assert rc == 0, f"expected v10b underdesk crop PASS, got {rc}"

    print("\n=== LIVE SMOKE 2: visual --preset desk (v10_desk FAIL black desk vs v10b_desk PASS) ===")
    rc_v10 = dg.main(["--api-key-file", str(api_key_file), "visual", "--preset", "desk", str(renders / "northlight_v10_desk.png")])
    rc_v10b = dg.main(["--api-key-file", str(api_key_file), "visual", "--preset", "desk", str(renders / "northlight_v10b_desk.png")])
    assert rc_v10 == 1, f"expected v10_desk FAIL, got {rc_v10}"
    assert rc_v10b == 0, f"expected v10b_desk PASS, got {rc_v10b}"

    print("\n=== LIVE SMOKE 3: visual --preset multi_angle (single prefill over 3 v11 angles) ===")
    rc_multi = dg.main([
        "--api-key-file", str(api_key_file),
        "visual", "--preset", "multi_angle", "--expect-nativerig",
        str(renders / "northlight_living_v11_desk.png"),
        str(renders / "northlight_living_v11_terrace.png"),
        str(renders / "northlight_living_v11_waterline.png"),
    ])
    print(f"multi_angle exit code: {rc_multi} (1 expected if water swirl artifact still present)")

    print("\n=== LIVE SMOKE 4: diff (real commit f4a6d3d PASS) ===")
    rc_diff = dg.main(["--api-key-file", str(api_key_file), "diff", "--repo", str(repo), "--rev", "f4a6d3de05c5d3f4179f64374448e62cbcf4950f", "cartridges/"])
    assert rc_diff == 0, f"expected clean physics commit PASS, got {rc_diff}"

    print("\n=== LIVE SMOKE 5: transcript (babble loop vs grounded reply) ===")
    with mock.patch("sys.stdin", io.StringIO("heststststststststststststststststststst")):
        rc_loop = dg.main(["--api-key-file", str(api_key_file), "transcript", "--fail-on-collapse", "--context", "Rain falls on Fold Valley river near the bloomery kiln."])
    assert rc_loop == 1, f"expected loop collapse exit 1, got {rc_loop}"

    with mock.patch("sys.stdin", io.StringIO("The rain is cooling the stones around the bloomery kiln near the river bank; we should add dry charcoal before the iron loses heat.")):
        rc_good = dg.main(["--api-key-file", str(api_key_file), "transcript", "--fail-on-collapse", "--context", "Rain falls on Fold Valley river near the bloomery kiln."])
    assert rc_good == 0, f"expected grounded reply exit 0, got {rc_good}"

    print("\n=== LIVE SMOKE 6: triage-log (SSH drop vs 0-LSB parity mismatch) ===")
    with mock.patch("sys.stdin", io.StringIO("ssh: connect to host wrela-popos port 22: Operation timed out\nclient_loop: send disconnect: Broken pipe\n")):
        dg.main(["--api-key-file", str(api_key_file), "triage-log"])

    with mock.patch("sys.stdin", io.StringIO("thread 'parity_metal_vs_wasmtime' panicked at crates/wrela-cli/tests/parity.rs:88:\n0-LSB parity FAILED: metal_hash=0x59d6cf2689dd77ec != wasmtime_hash=0x59d6cf2689dd77ed (max_ulp=1)\n")):
        dg.main(["--api-key-file", str(api_key_file), "triage-log"])

    print("\nALL LIVE SMOKE TESTS COMPLETED!")


if __name__ == "__main__":
    if "--live" in sys.argv:
        idx = sys.argv.index("--api-key-file")
        key_file = Path(sys.argv[idx + 1])
        run_live_smoke(key_file)
    else:
        unittest.main()
