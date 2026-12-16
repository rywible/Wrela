#!/usr/bin/env python3
"""Unit tests (offline) and optional live Vertex AI E2E smoke tests for decision_gate.py."""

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
    def test_optional_skips_cleanly_without_creds(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                code = dg.main(["--optional", "--json", "diff", "--stdin"])
            self.assertEqual(code, 0)
            data = json.loads(buf.getvalue())
            self.assertTrue(data["skipped"])
            self.assertTrue(data["passed"])

    def test_missing_creds_without_optional_exits_2(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                code = dg.main(["--json", "diff", "--stdin"])
            self.assertEqual(code, 2)

    def test_vertex_backend_preferred_when_configured(self):
        with tempfile.NamedTemporaryFile(suffix=".json") as sa:
            sa.write(b"{}")
            sa.flush()
            env = {
                "WRELA_VERTEX_PROJECT": "demo-proj",
                "WRELA_VERTEX_LOCATION": "global",
                "WRELA_VERTEX_SA_FILE": sa.name,
                "GEMINI_API_KEY": "unused-key",
            }
            with mock.patch.dict(os.environ, env, clear=True):
                args = dg.build_parser().parse_args(["diff", "--stdin"])
                bk = dg.resolve_backend(args)
            self.assertIsNotNone(bk)
            self.assertEqual(bk.kind, "vertex")
            self.assertIn("aiplatform.googleapis.com/v1beta1/projects/demo-proj/locations/global/decisions", bk.decisions_url())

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
            self.assertEqual(m.call_count, 1)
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

    def test_locate_parses_detections(self):
        with tempfile.NamedTemporaryFile(suffix=".jpg") as tf:
            tf.write(b"\xff\xd8\xff\xe0fake")
            tf.flush()
            fake_loc = {
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": json.dumps({
                                "detections": [{
                                    "label": "dirt cube",
                                    "kind": "defect",
                                    "box_2d": [500, 100, 600, 200],
                                    "point": [550, 150],
                                    "note": "blocky",
                                }]
                            })
                        }]
                    }
                }],
                "usageMetadata": {"promptTokenCount": 1200},
            }
            with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
                with mock.patch.object(dg, "post_json", return_value=(4200.0, fake_loc)):
                    buf = io.StringIO()
                    with mock.patch("sys.stdout", buf):
                        code = dg.main(["--json", "locate", tf.name])
            self.assertEqual(code, 0)
            rep = json.loads(buf.getvalue())
            self.assertEqual(len(rep["detections"]), 1)
            self.assertEqual(rep["detections"][0]["box_2d"], [500, 100, 600, 200])


def run_live_vertex_smoke() -> None:
    renders = Path("/Users/ryanwible/projects/wrela-next-next/.wrela-renders")
    repo = Path("/Users/ryanwible/projects/wrela-next-next")

    print("=== VERTEX LIVE 1: decision_gate.py visual --preset desk (auto-auth via ~/.zshenv!) ===")
    rc = dg.main(["visual", "--preset", "desk", str(renders / "northlight_v10b_desk.png")])
    assert rc == 0, f"expected v10b_desk PASS, got {rc}"

    print("\n=== VERTEX LIVE 2: decision_gate.py diff (real commit f4a6d3d) ===")
    rc_d = dg.main(["diff", "--repo", str(repo), "--rev", "f4a6d3de05c5d3f4179f64374448e62cbcf4950f", "cartridges/"])
    assert rc_d == 0, f"expected f4a6d3d PASS, got {rc_d}"

    print("\n=== VERTEX LIVE 3: decision_gate.py locate --save-crops (gemini-robotics-er-2-preview) ===")
    with tempfile.TemporaryDirectory() as td:
        rc_l = dg.main(["locate", "--save-crops", td, str(renders / "northlight_v9_terrace.png")])
        assert rc_l == 0
        crops = sorted(Path(td).glob("*.png"))
        print(f"  Saved {len(crops)} pixel-exact crops: {[c.name for c in crops]}")
        assert len(crops) >= 1

    print("\nALL VERTEX AI LIVE SMOKE TESTS PASSED!")


if __name__ == "__main__":
    if "--live-vertex" in sys.argv:
        run_live_vertex_smoke()
    else:
        unittest.main()
