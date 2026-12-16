#!/usr/bin/env python3
"""Optional external dev/CI pre-gate & visual/research helper for Wrela.

Supports BOTH:
  1. Vertex AI (preferred when WRELA_VERTEX_SA_FILE + WRELA_VERTEX_PROJECT are set):
     uses least-privilege service-account RS256 JWT -> OAuth2 Bearer token via stdlib
     + /usr/bin/openssl (zero pip dependencies, 50-minute local token cache).
  2. Google AI Studio (fallback when GEMINI_API_KEY / GEMINI_API_KEY_FILE is set).

Subcommands:
  - visual      : gemini-decision-2 camera-preset-scoped defect & anti-diorama pre-gate
  - locate      : gemini-robotics-er-2-preview pixel-exact [ymin,xmin,ymax,xmax] defect
                  bounding boxes, optional auto-cropping, and optional Decision 2 re-check
  - diff        : gemini-decision-2 semantic AGENTS.md compliance pre-audit
  - transcript  : gemini-decision-2 read-only alien fluency & collapse telemetry
  - triage-log  : gemini-decision-2 failure-log classifier (auto-retry vs escalate)
  - concept-ref : gemini-nano-banana-3 2K off-axis visual/material concept target sheets

STRICT WRELA BOUNDARY:
- External developer/CI/swarm tooling ONLY.
- NEVER imported by the Wrela compiler, runtime, world simulation, or embodied minds.
- NEVER used as an online reward signal, loss term, or draft-selection judge.
- NEVER replaces deterministic checks (Lean proofs, 0-LSB parity, zero-float grep)
  or direct human visual/scientific sign-off.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

AISTUDIO_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_DECISION_MODEL = "gemini-decision-2"
DEFAULT_ROBOTICS_MODEL = "gemini-robotics-er-2-preview"
DEFAULT_IMAGE_MODEL = "gemini-nano-banana-3"
COST_PER_MILLION_DECISION_INPUT_USD = 0.10


# ---------------------------------------------------------------------------
# Question Schemas (camera-preset scoped to avoid irrelevant-question noise)
# ---------------------------------------------------------------------------

PHOTOREALISM_SCORE_Q: dict[str, Any] = {
    "type": "score",
    "instructions": (
        "Rate the overall photographic realism, lighting/material depth, and "
        "natural ecological history of this 3D render."
    ),
    "criteria": [
        "0: Early prototype or broken CG with severe geometry, shader, or lighting artifacts.",
        "1: Clearly synthetic 3D scene with multiple obvious CG tells (flat textures, stiff foliage, harsh lighting).",
        "2: Coherent real-time 3D scene, but still visibly CG on materials, lighting, water, or foliage.",
        "3: High-end architectural/nature render with believable materials, soft GI, and rich ecological layering; only subtle CG tells.",
        "4: Indistinguishable from a real DSLR photograph with unmistakable natural history and physically grounded optics.",
    ],
}

COMMON_ENTITY_QUESTIONS: dict[str, Any] = {
    "has_humanoid_figure": {
        "type": "noul",
        "instructions": (
            "Does the scene contain any bipedal humanoid figure, stick-person, "
            "human silhouette, or human-like torso/head/legs standing in the scene?"
        ),
    },
    "has_floating_shard_entity": {
        "type": "noul",
        "instructions": (
            "Does the scene contain any non-humanoid floating constellation of "
            "detached beveled geometric stone/crystal shards hovering above the ground?"
        ),
    },
}

VISUAL_PRESETS: dict[str, dict[str, Any]] = {
    "desk": {
        "questions": {
            **COMMON_ENTITY_QUESTIONS,
            "has_voronoi_or_grid_floor": {
                "type": "noul",
                "instructions": (
                    "Does the indoor slate/stone floor show jarring black Voronoi "
                    "lightning-crack patterns, comic-book outlines, or an overlapping double square grid?"
                ),
            },
            "underdesk_crushed_black": {
                "type": "noul",
                "instructions": (
                    "Is the floor directly underneath the desk crushed nearly pitch-black "
                    "with almost no visible stone texture or bounce-light detail?"
                ),
            },
            "has_harsh_underdesk_shadows": {
                "type": "noul",
                "instructions": (
                    "Are there unnatural sharp intersecting binary shadow wedges or "
                    "harsh geometric shadow artifacts cutting across the floor beneath the desk?"
                ),
            },
            "has_blocky_dirt_cube": {
                "type": "noul",
                "instructions": (
                    "Outside the window, is there an unnatural rectangular 90-degree "
                    "Minecraft-style dirt/grass cube protruding from the terrain or riverbank?"
                ),
            },
            "sparse_or_lowpoly_foliage": {
                "type": "noul",
                "instructions": (
                    "Do the trees or foliage visible outside look noticeably sparse "
                    "(bare straight poles with thin sticks/confetti) or angular low-poly plastic?"
                ),
            },
            "photorealism_score": PHOTOREALISM_SCORE_Q,
            "primary_defect": {
                "type": "choice",
                "instructions": "What is the single biggest visual defect in this desk view?",
                "criteria": {
                    "none_clean": "No major defect; looks photographic and clean.",
                    "humanoid_violation": "Contains bipedal humanoid or stick-person figures.",
                    "floor_or_shadow_artifact": "Voronoi/grid floor cracks, harsh geometric under-desk shadows, or crushed pitch-black under-desk floor.",
                    "terrain_or_water_artifact": "Blocky dirt cube, sharp water triangles, or marbled oil-slick water outside.",
                    "foliage_or_material_cg": "Flat/plastic desk or floor materials, sparse/low-poly foliage, or CG props.",
                },
            },
        },
        "hard_fail_high": [
            "has_humanoid_figure",
            "has_voronoi_or_grid_floor",
            "underdesk_crushed_black",
            "has_blocky_dirt_cube",
        ],
    },
    "outdoor": {
        "questions": {
            **COMMON_ENTITY_QUESTIONS,
            "has_blocky_dirt_cube": {
                "type": "noul",
                "instructions": (
                    "Is there an unnatural rectangular 90-degree Minecraft-style dirt/grass "
                    "cube or boxy earth slab protruding from the riverbank or hillside?"
                ),
            },
            "has_puddle_or_water_artifact": {
                "type": "noul",
                "instructions": (
                    "Does the river, shoreline, or water show sharp triangular flat mirror "
                    "puddle cutouts clipping out of the bank, flat bright-grey reflection bands, "
                    "or unnatural marbled oil-slick swirl patterns?"
                ),
            },
            "has_floating_or_submerged_prop": {
                "type": "noul",
                "instructions": (
                    "Are any solid ground props (kiln, anvil, shelf, rocks, tree trunks) "
                    "unnaturally floating in midair or clipping awkwardly into the stream/terrain?"
                ),
            },
            "sparse_or_lowpoly_foliage": {
                "type": "noul",
                "instructions": (
                    "Do the trees, conifers, or foreground ferns look noticeably sparse "
                    "(straight bare poles with thin sticks/confetti leaves) or angular low-poly plastic?"
                ),
            },
            "photorealism_score": PHOTOREALISM_SCORE_Q,
            "primary_defect": {
                "type": "choice",
                "instructions": "What is the single biggest visual defect in this outdoor view?",
                "criteria": {
                    "none_clean": "No major defect; looks photographic and clean.",
                    "humanoid_violation": "Contains bipedal humanoid or stick-person figures.",
                    "terrain_or_water_artifact": "Blocky dirt cube, sharp water triangles, or marbled oil-slick water.",
                    "prop_placement_artifact": "Floating/clipping props or awkwardly placed structures.",
                    "foliage_or_material_cg": "Sparse/low-poly foliage, muddy terrain, or untextured CG geometry.",
                },
            },
        },
        "hard_fail_high": [
            "has_humanoid_figure",
            "has_blocky_dirt_cube",
            "has_puddle_or_water_artifact",
        ],
    },
    "underdesk_crop": {
        "questions": {
            "has_voronoi_or_grid_floor": {
                "type": "noul",
                "instructions": (
                    "Does this under-desk floor crop show jarring black Voronoi lightning "
                    "cracks, comic-book outlines, or a double overlapping square tile grid?"
                ),
            },
            "underdesk_crushed_black": {
                "type": "noul",
                "instructions": (
                    "Is the floor in this under-desk crop crushed nearly pitch-black with "
                    "almost no readable stone texture or soft bounce-light detail?"
                ),
            },
            "has_harsh_underdesk_shadows": {
                "type": "noul",
                "instructions": (
                    "Are there sharp, hard-edged binary geometric shadow wedges or "
                    "unnatural razor-sharp shadow lines cutting across the slate floor?"
                ),
            },
            "slate_material_realism": {
                "type": "score",
                "instructions": "Rate the physical realism of the slate floor material and shadow penumbra in this crop.",
                "criteria": [
                    "0: Crushed black, Voronoi-cracked, or broken shader artifact.",
                    "1: Flat painted-grey CG tiles with hard binary shadows.",
                    "2: Readable slate tiles with softish shadows, still visibly procedural CG.",
                    "3: Natural matte split-slate with subtle joints, believable soft GI and grazing sheen.",
                    "4: Indistinguishable from a close-up photograph of real wet charcoal flagstones.",
                ],
            },
        },
        "hard_fail_high": [
            "has_voronoi_or_grid_floor",
            "underdesk_crushed_black",
            "has_harsh_underdesk_shadows",
        ],
    },
    "multi_angle": {
        "questions": {
            **COMMON_ENTITY_QUESTIONS,
            "diorama_quality_drop_off_axis": {
                "type": "noul",
                "instructions": (
                    "Comparing all attached camera angles of the same 3D world, does visual "
                    "fidelity, foliage density, or prop realism drop noticeably on non-hero or "
                    "reverse angles compared to the primary view (indicating a single-angle diorama)?"
                ),
            },
            "has_terrain_or_water_artifact": {
                "type": "noul",
                "instructions": (
                    "Do any of the attached views contain a blocky 90-degree dirt cube, "
                    "sharp triangular puddle cutouts, or marbled oil-slick water swirls?"
                ),
            },
            "has_floor_or_lighting_artifact": {
                "type": "noul",
                "instructions": (
                    "Do any interior views show Voronoi crack webs on the floor, crushed "
                    "pitch-black under-desk areas, or harsh intersecting binary shadow wedges?"
                ),
            },
            "consistent_biome_and_lighting": {
                "type": "noul",
                "instructions": (
                    "Do all attached camera angles appear to inhabit one physically unified, "
                    "continuous valley with consistent lighting, materials, and ecology?"
                ),
            },
            "photorealism_score": PHOTOREALISM_SCORE_Q,
            "primary_defect": {
                "type": "choice",
                "instructions": "Across this multi-angle set, what is the biggest remaining visual defect?",
                "criteria": {
                    "none_clean": "No major defect; cohesive and photographic across all angles.",
                    "diorama_inconsistency": "Quality or density drops off-axis; looks staged for one camera.",
                    "humanoid_violation": "Contains bipedal humanoid or stick-person figures.",
                    "terrain_or_water_artifact": "Blocky terrain or marbled/triangular water artifacts.",
                    "foliage_or_material_cg": "CG materials, flat lighting, or sparse/low-poly foliage.",
                },
            },
        },
        "hard_fail_high": [
            "has_humanoid_figure",
            "diorama_quality_drop_off_axis",
            "has_terrain_or_water_artifact",
        ],
    },
}

DIFF_QUESTIONS: dict[str, Any] = {
    "introduces_diorama_or_camera_hack": {
        "type": "noul",
        "instructions": (
            "Does this git diff introduce a single-angle diorama hack, hardcoded prop/craft "
            "coordinates tuned to a hero camera, a 'face camera' yaw override, a camera-lane "
            "foliage cutout (e.g. clears_*_cameras_xz), or a separate renderer silo?"
        ),
    },
    "adds_floats_or_ml_crutch": {
        "type": "noul",
        "instructions": (
            "Does this git diff introduce forbidden floating-point math (f32/f64) in core "
            "pure-integer Wrela logic, or disembodied ML/game crutches such as offline text "
            "pretraining, fixed BPE tokenizers, cosine LR schedules, repetition-penalty hacks, "
            "hardcoded dialogue templates, or external LLM API calls inside simulation/minds?"
        ),
    },
    "weakens_test_or_eval_integrity": {
        "type": "noul",
        "instructions": (
            "Does this git diff weaken a test assertion, hardcode/recognize an evaluation "
            "fixture, introduce train/validation overlap or data leakage, silently fall back "
            "to an unverified path, or bypass an integrity check?"
        ),
    },
    "claims_exceed_evidence": {
        "type": "noul",
        "instructions": (
            "Do any documentation, comment, or report edits in this diff claim an acceptance "
            "criterion is passed or proven without matching verified controls, or overstate "
            "provisional evidence as final acceptance?"
        ),
    },
    "risk_tier": {
        "type": "choice",
        "instructions": "Classify the verification risk tier of this diff.",
        "criteria": {
            "doc_only": "Documentation, markdown, or comment-only changes with no behavior impact.",
            "safe_local_change": "Clean pure-integer change or dev tooling following Wrela principles.",
            "shared_boundary_needs_deep_review": "Valid-looking change touching shared physics, mind, compiler, or rendering contracts that warrants deep @verifier audit.",
            "policy_violation_reject": "Violates AGENTS.md rules (diorama hack, float/ML crutch, weakened/cheating test, or overstated acceptance claim) and should be rejected before deep review.",
        },
    },
}

TRANSCRIPT_QUESTIONS: dict[str, Any] = {
    "has_repetition_loop": {
        "type": "noul",
        "instructions": (
            "Does the resident's output degenerate into a repetitive character, syllable, "
            "or phrase loop (such as 'hestststst' or repeating the same token over and over)?"
        ),
    },
    "verbatim_prompt_echo": {
        "type": "noul",
        "instructions": (
            "Is the resident's output mostly a verbatim copy or near-verbatim echo of the "
            "input prompt or context rather than a generated reply?"
        ),
    },
    "grounded_in_physical_context": {
        "type": "noul",
        "instructions": (
            "If physical scene or observation context is provided, does the resident's output "
            "meaningfully reference entities, states, or events from that context?"
        ),
    },
    "contains_intelligible_english_clauses": {
        "type": "noul",
        "instructions": (
            "Does the resident's output contain intelligible, grammatically structured "
            "English phrases or sentences rather than random byte noise?"
        ),
    },
    "fluency_and_coherence": {
        "type": "score",
        "instructions": "Rate the linguistic fluency and grounded coherence of this resident output.",
        "criteria": [
            "0: Raw byte noise, garbled fragments, or degenerate character/syllable loop.",
            "1: Occasional recognizable word fragments, no coherent syntax or meaning.",
            "2: Short recognizable phrases or heavy echo, mostly ungrounded or fragmented.",
            "3: Readable sentences with partial grounding in the prompt/world context.",
            "4: Natural, coherent, context-grounded dialogue with novel reasoning or observation.",
        ],
    },
    "response_mode": {
        "type": "choice",
        "instructions": "Classify the dominant behavior of this resident transcript.",
        "criteria": {
            "degenerate_loop_or_noise": "Byte gibberish or stuck syllable/token repetition loop.",
            "prompt_echo": "Mostly echoes the prompt or reference text verbatim.",
            "ungrounded_babble": "Word-like or sentence-like text disconnected from the physical scene.",
            "partial_grounded_reply": "Partially intelligible reply referencing real scene elements.",
            "coherent_grounded_dialogue": "Fluent, grounded, non-repetitive response.",
        },
    },
}

LOG_TRIAGE_QUESTIONS: dict[str, Any] = {
    "safe_to_auto_retry": {
        "type": "noul",
        "instructions": (
            "Is this failure clearly a transient infrastructure issue (SSH drop, network timeout, "
            "lock contention, temporary runner disconnect) that is safe to retry without code changes?"
        ),
    },
    "needs_coordinator_escalation": {
        "type": "noul",
        "instructions": (
            "Does this failure indicate a deep architectural, parity (0-LSB), conservation, "
            "or scientific regression that requires coordinator/human attention rather than a trivial fix?"
        ),
    },
    "failure_class": {
        "type": "choice",
        "instructions": "Classify the root failure category from this command log.",
        "criteria": {
            "infra_flake_retryable": "SSH/network drop, remote disconnect, lock file wait, or transient OOM.",
            "compile_or_type_error": "Rust/Wrela/Lean compiler, borrow-checker, or syntax/type error.",
            "parity_or_determinism_mismatch": "0-LSB cross-backend mismatch, hash mismatch, or nondeterminism.",
            "scientific_or_metric_regression": "Failed accuracy/bpb/conservation/ablation/control threshold.",
            "policy_or_check_failure": "Zero-float grep, native-visuals guard, or policy check failure.",
            "unknown_needs_human": "Truncated or ambiguous failure requiring manual inspection.",
        },
    },
}


# ---------------------------------------------------------------------------
# Backend Auth (Vertex AI Service Account JWT -> OAuth2 OR AI Studio API Key)
# ---------------------------------------------------------------------------

def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def mint_vertex_token_from_sa(sa_path: Path) -> str:
    """Mint a Google OAuth2 access token from a service account JSON using stdlib + openssl."""
    cache_path = Path(tempfile.gettempdir()) / f"wrela_vertex_token_{os.getuid()}.json"
    now = int(time.time())
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("sa_path") == str(sa_path) and cached.get("expires_at", 0) > now + 120:
                return str(cached["access_token"])
        except (OSError, ValueError, KeyError):
            pass

    sa = json.loads(sa_path.read_text(encoding="utf-8"))
    token_uri = sa.get("token_uri", "https://oauth2.googleapis.com/token")
    header = _b64url(json.dumps({"alg": "RS256", "typ": "JWT"}, separators=(",", ":")).encode())
    claims = _b64url(json.dumps({
        "iss": sa["client_email"],
        "scope": "https://www.googleapis.com/auth/cloud-platform",
        "aud": token_uri,
        "iat": now,
        "exp": now + 3600,
    }, separators=(",", ":")).encode())
    signing_input = f"{header}.{claims}".encode("ascii")

    with tempfile.NamedTemporaryFile(mode="w", suffix=".pem", delete=False) as kf:
        kf.write(sa["private_key"])
        key_tmp = Path(kf.name)
    try:
        os.chmod(key_tmp, 0o600)
        sig = subprocess.check_output(
            ["openssl", "dgst", "-sha256", "-sign", str(key_tmp)],
            input=signing_input,
        )
    finally:
        if key_tmp.exists():
            key_tmp.unlink()

    jwt_assertion = f"{header}.{claims}.{_b64url(sig)}"
    form = urllib.parse.urlencode({
        "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
        "assertion": jwt_assertion,
    }).encode("ascii")
    req = urllib.request.Request(
        token_uri,
        data=form,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        tok_resp = json.loads(resp.read().decode("utf-8"))
    access_token = tok_resp["access_token"]
    expires_in = int(tok_resp.get("expires_in", 3600))

    try:
        fd = os.open(cache_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as cf:
            json.dump({"sa_path": str(sa_path), "access_token": access_token, "expires_at": now + expires_in}, cf)
    except OSError:
        pass
    return access_token


class Backend:
    def __init__(
        self,
        *,
        kind: str,
        api_key: str | None = None,
        vertex_project: str | None = None,
        vertex_location: str = "global",
        vertex_sa_file: Path | None = None,
        api_url_override: str | None = None,
    ) -> None:
        self.kind = kind  # "vertex" or "aistudio"
        self.api_key = api_key
        self.vertex_project = vertex_project
        self.vertex_location = vertex_location
        self.vertex_sa_file = vertex_sa_file
        self.api_url_override = api_url_override

    def headers(self) -> dict[str, str]:
        if self.kind == "vertex":
            assert self.vertex_sa_file is not None
            token = mint_vertex_token_from_sa(self.vertex_sa_file)
            return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        assert self.api_key is not None
        return {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

    def decisions_url(self) -> str:
        if self.api_url_override:
            return self.api_url_override
        if self.kind == "vertex":
            host = "aiplatform.googleapis.com" if self.vertex_location == "global" else f"{self.vertex_location}-aiplatform.googleapis.com"
            return f"https://{host}/v1beta1/projects/{self.vertex_project}/locations/{self.vertex_location}/decisions"
        return f"{AISTUDIO_BASE}/decisions"

    def generate_url(self, model: str) -> str:
        if self.kind == "vertex":
            host = "aiplatform.googleapis.com" if self.vertex_location == "global" else f"{self.vertex_location}-aiplatform.googleapis.com"
            return f"https://{host}/v1beta1/projects/{self.vertex_project}/locations/{self.vertex_location}/publishers/google/models/{model}:generateContent"
        return f"{AISTUDIO_BASE}/models/{model}:generateContent"


def resolve_backend(args: argparse.Namespace) -> Backend | None:
    backend_pref = getattr(args, "backend", "auto")

    # 1. Explicit AI Studio key file
    if args.api_key_file is not None:
        if not args.api_key_file.exists():
            raise FileNotFoundError(f"API key file not found: {args.api_key_file}")
        key = args.api_key_file.read_text(encoding="utf-8").strip()
        if key:
            return Backend(kind="aistudio", api_key=key, api_url_override=args.api_url)
        return None

    # 2. Vertex AI (preferred when configured and backend is auto/vertex)
    sa_path_str = str(args.vertex_sa_file) if args.vertex_sa_file else os.environ.get("WRELA_VERTEX_SA_FILE", "").strip()
    proj = args.vertex_project or os.environ.get("WRELA_VERTEX_PROJECT", "").strip()
    loc = args.vertex_location or os.environ.get("WRELA_VERTEX_LOCATION", "global").strip() or "global"
    if backend_pref in ("auto", "vertex") and sa_path_str and proj:
        sa_path = Path(sa_path_str)
        if sa_path.exists():
            return Backend(
                kind="vertex",
                vertex_project=proj,
                vertex_location=loc,
                vertex_sa_file=sa_path,
                api_url_override=args.api_url,
            )

    if backend_pref == "vertex":
        return None

    # 3. AI Studio env fallback
    env_file = os.environ.get("GEMINI_API_KEY_FILE", "").strip()
    if env_file and Path(env_file).exists():
        key = Path(env_file).read_text(encoding="utf-8").strip()
        if key:
            return Backend(kind="aistudio", api_key=key, api_url_override=args.api_url)
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return Backend(kind="aistudio", api_key=key, api_url_override=args.api_url)
    return None


def post_json(backend: Backend, url: str, payload: dict[str, Any], timeout_s: float = 90.0) -> tuple[float, dict[str, Any]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=backend.headers(),
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return dt_ms, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} after {dt_ms:.0f}ms ({url}): {detail[:600]}") from e
    except urllib.error.URLError as e:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        raise RuntimeError(f"Network error after {dt_ms:.0f}ms ({url}): {e.reason}") from e


def call_decisions_api(
    backend: Backend,
    inp: Any,
    questions: dict[str, Any],
    *,
    model: str = DEFAULT_DECISION_MODEL,
    timeout_s: float = 60.0,
) -> tuple[float, dict[str, Any]]:
    return post_json(backend, backend.decisions_url(), {"model": model, "input": inp, "questions": questions}, timeout_s=timeout_s)


def encode_image_bytes(path: Path, *, jpeg_quality: int = 90) -> tuple[str, str]:
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    suffix = path.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        return base64.b64encode(path.read_bytes()).decode("ascii"), "image/jpeg"
    if suffix == ".png" and shutil.which("sips") is not None:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
            tmp = Path(tf.name)
        try:
            subprocess.run(
                ["sips", "-s", "format", "jpeg", "-s", "formatOptions", str(jpeg_quality), str(path), "--out", str(tmp)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return base64.b64encode(tmp.read_bytes()).decode("ascii"), "image/jpeg"
        finally:
            if tmp.exists():
                tmp.unlink()
    mime = "image/png" if suffix == ".png" else "image/webp" if suffix == ".webp" else "application/octet-stream"
    return base64.b64encode(path.read_bytes()).decode("ascii"), mime


def encode_decision_image_block(path: Path) -> dict[str, Any]:
    b64, mime = encode_image_bytes(path)
    return {"type": "image", "data": b64, "mime_type": mime}


def image_dimensions(path: Path) -> tuple[int, int]:
    """Return (width, height) using sips on macOS or PNG IHDR fallback."""
    if shutil.which("sips") is not None:
        out = subprocess.check_output(["sips", "-g", "pixelWidth", "-g", "pixelHeight", str(path)], text=True)
        w = h = 0
        for line in out.splitlines():
            if "pixelWidth:" in line:
                w = int(line.split(":")[1].strip())
            elif "pixelHeight:" in line:
                h = int(line.split(":")[1].strip())
        if w > 0 and h > 0:
            return w, h
    raw = path.read_bytes()
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        w = int.from_bytes(raw[16:20], "big")
        h = int.from_bytes(raw[20:24], "big")
        return w, h
    raise RuntimeError(f"Could not read dimensions for {path}")


def crop_box_norm(src: Path, box_2d: list[int], out_path: Path) -> Path:
    """Crop normalized [ymin, xmin, ymax, xmax] (0..1000) via sips."""
    if shutil.which("sips") is None:
        raise RuntimeError("--save-crops requires macOS `sips` (or install Pillow).")
    w, h = image_dimensions(src)
    ymin, xmin, ymax, xmax = [max(0, min(1000, int(v))) for v in box_2d]
    x0 = int(xmin * w / 1000)
    y0 = int(ymin * h / 1000)
    cw = max(16, int((xmax - xmin) * w / 1000))
    ch = max(16, int((ymax - ymin) * h / 1000))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["sips", "-c", str(ch), str(cw), "--cropOffset", str(y0), str(x0), str(src), "--out", str(out_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return out_path


def usage_summary(body: dict[str, Any], latency_ms: float) -> dict[str, Any]:
    usage = body.get("usage", {})
    in_tok = int(usage.get("total_input_tokens", 0))
    out_tok = int(usage.get("total_output_tokens", 0))
    return {
        "latency_ms": round(latency_ms, 1),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "est_cost_usd": round((in_tok / 1_000_000.0) * COST_PER_MILLION_DECISION_INPUT_USD, 7),
    }


# ---------------------------------------------------------------------------
# Subcommand Evaluators
# ---------------------------------------------------------------------------

def evaluate_visual(args: argparse.Namespace, backend: Backend) -> tuple[int, dict[str, Any]]:
    preset = VISUAL_PRESETS[args.preset]
    images: list[Path] = [Path(p) for p in args.images]
    if args.preset == "multi_angle" and len(images) < 2:
        raise ValueError("Preset 'multi_angle' requires at least 2 images.")

    if args.preset == "multi_angle":
        blocks: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "Evaluate these multiple camera angles of the same Wrela 3D world "
                    "(including hero and off-axis views) for anti-diorama consistency, "
                    "canonical non-anthropomorphic 8-shard NativeRig morphology, and visual defects."
                ),
            }
        ]
        for idx, img in enumerate(images, 1):
            blocks.append({"type": "text", "text": f"View {idx}: {img.name}"})
            blocks.append(encode_decision_image_block(img))
        batches = [("multi_angle", [str(p) for p in images], blocks)]
    else:
        batches = []
        for img in images:
            blocks = [
                {
                    "type": "text",
                    "text": (
                        f"Evaluate this Wrela 3D render ({img.name}, camera preset={args.preset}) "
                        "strictly for CG visual defects, canonical entity morphology, and photorealism."
                    ),
                },
                encode_decision_image_block(img),
            ]
            batches.append((img.name, [str(img)], blocks))

    items = []
    any_failed = False
    total_in = 0
    total_ms = 0.0

    for label, paths, blocks in batches:
        dt_ms, body = call_decisions_api(backend, blocks, preset["questions"], model=args.model)
        ans = body["answers"]
        meta = usage_summary(body, dt_ms)
        total_in += meta["input_tokens"]
        total_ms += dt_ms

        failures = []
        for qname in preset["hard_fail_high"]:
            prob = float(ans[qname]["noul"])
            if prob >= args.fail_threshold:
                failures.append(f"{qname}={prob:.2f} >= {args.fail_threshold:.2f}")

        if args.expect_nativerig and "has_floating_shard_entity" in ans:
            shard_p = float(ans["has_floating_shard_entity"]["noul"])
            if shard_p < args.nativerig_min:
                failures.append(f"has_floating_shard_entity={shard_p:.2f} < {args.nativerig_min:.2f}")

        if args.min_photo is not None and "photorealism_score" in ans:
            photo_s = float(ans["photorealism_score"]["score"])
            if photo_s < args.min_photo:
                failures.append(f"photorealism_score={photo_s:.2f} < {args.min_photo:.2f}")

        passed = len(failures) == 0
        if not passed:
            any_failed = True
        items.append({
            "label": label,
            "images": paths,
            "preset": args.preset,
            "passed": passed,
            "failures": failures,
            "usage": meta,
            "answers": ans,
        })

    report = {
        "mode": "visual",
        "backend": backend.kind,
        "model": args.model,
        "preset": args.preset,
        "passed": not any_failed,
        "total_input_tokens": total_in,
        "total_output_tokens": 0,
        "total_latency_ms": round(total_ms, 1),
        "est_cost_usd": round((total_in / 1_000_000.0) * COST_PER_MILLION_DECISION_INPUT_USD, 7),
        "items": items,
    }
    return (0 if not any_failed else 1), report


def evaluate_locate(args: argparse.Namespace, backend: Backend) -> tuple[int, dict[str, Any]]:
    img = Path(args.image)
    b64, mime = encode_image_bytes(img)
    default_query = (
        "Locate all visual CG defects and key scene entities in this Wrela 3D render: "
        "(1) any bipedal humanoid figure or floating 8-shard NativeRig constellation, "
        "(2) any blocky 90-degree dirt/grass cube, (3) any marbled water swirls or sharp pale reflection/puddle cutouts, "
        "(4) any Voronoi/grid slate floor or under-desk geometric shadow wedges, and "
        "(5) key craft structures (bloomery kiln, anvil, scroll shelf). "
        'Return strict JSON only: {"detections": [{"label": str, "kind": "defect"|"entity", '
        '"box_2d": [ymin, xmin, ymax, xmax], "point": [y, x], "note": str}]} with coordinates normalized 0..1000.'
    )
    prompt = args.query or default_query
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"inlineData": {"mimeType": mime, "data": b64}},
                    {"text": prompt},
                ],
            }
        ],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }
    dt_ms, body = post_json(backend, backend.generate_url(args.robotics_model), payload, timeout_s=90.0)
    raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
    parsed = json.loads(raw_text)
    detections = parsed.get("detections", [])

    if args.save_crops:
        crop_dir = Path(args.save_crops)
        crop_dir.mkdir(parents=True, exist_ok=True)
        for idx, det in enumerate(detections, 1):
            box = det.get("box_2d")
            if isinstance(box, list) and len(box) == 4:
                safe = "".join(c if c.isalnum() else "_" for c in det.get("label", "det").lower())[:32].strip("_")
                crop_path = crop_dir / f"{img.stem}_det{idx}_{safe}.png"
                crop_box_norm(img, box, crop_path)
                det["crop_path"] = str(crop_path)

    report = {
        "mode": "locate",
        "backend": backend.kind,
        "model": args.robotics_model,
        "image": str(img),
        "latency_ms": round(dt_ms, 1),
        "usage": body.get("usageMetadata", {}),
        "detections": detections,
    }
    return 0, report


def evaluate_concept_ref(args: argparse.Namespace, backend: Backend) -> tuple[int, dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for ref in args.ref_image or []:
        b64, mime = encode_image_bytes(Path(ref))
        parts.append({"inlineData": {"mimeType": mime, "data": b64}})
    parts.append({"text": args.prompt})

    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "responseModalities": ["TEXT", "IMAGE"],
            "imageConfig": {"aspectRatio": args.aspect_ratio, "imageSize": args.size},
        },
    }
    dt_ms, body = post_json(backend, backend.generate_url(args.image_model), payload, timeout_s=150.0)
    out_path = Path(args.out_image)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    saved = []
    notes = []
    for idx, part in enumerate(body["candidates"][0]["content"]["parts"]):
        inline = part.get("inlineData") or part.get("inline_data")
        if inline:
            target = out_path if idx == 0 else out_path.with_stem(f"{out_path.stem}_{idx}")
            target.write_bytes(base64.b64decode(inline["data"]))
            saved.append(str(target))
        elif "text" in part:
            notes.append(part["text"])
    report = {
        "mode": "concept-ref",
        "backend": backend.kind,
        "model": args.image_model,
        "latency_ms": round(dt_ms, 1),
        "saved": saved,
        "notes": notes,
        "usage": body.get("usageMetadata", {}),
    }
    return (0 if saved else 2), report


def load_diff_text(args: argparse.Namespace) -> tuple[str, str]:
    if args.file:
        p = Path(args.file)
        return f"file:{p}", p.read_text(encoding="utf-8", errors="replace")
    if args.stdin:
        return "stdin", sys.stdin.read()
    repo = str(args.repo)
    if args.rev:
        cmd = ["git", "-C", repo, "show", "--unified=3", args.rev]
        src = f"git show {args.rev}"
    elif args.staged:
        cmd = ["git", "-C", repo, "diff", "--cached", "--unified=3"]
        src = "git diff --cached"
    else:
        cmd = ["git", "-C", repo, "diff", "--unified=3"]
        src = "git diff"
    if args.paths:
        cmd.extend(["--", *args.paths])
    out = subprocess.check_output(cmd, text=True, errors="replace")
    return src, out


def evaluate_diff(args: argparse.Namespace, backend: Backend) -> tuple[int, dict[str, Any]]:
    source, raw_diff = load_diff_text(args)
    if not raw_diff.strip():
        return 0, {
            "mode": "diff",
            "backend": backend.kind,
            "source": source,
            "passed": True,
            "skipped_empty_diff": True,
            "failures": [],
        }

    truncated = len(raw_diff) > args.max_chars
    diff_chunk = raw_diff[: args.max_chars]
    prompt = (
        "Audit this git diff from the Wrela project against AGENTS.md rules: "
        "(1) pure-integer .Wrela physics/minds with zero floats (f32/f64) in core logic, "
        "(2) strict anti-diorama & single-observer rules (no hardcoded camera-facing prop coords, "
        "no camera-lane foliage cutouts, no renderer silos), "
        "(3) zero offline ML crutches (no offline text injection, BPE, cosine LR, repetition penalty, dialogue templates), "
        "(4) zero weakened tests, fixture recognition, train/val overlap, or overstated claims.\n\n"
        + diff_chunk
    )
    dt_ms, body = call_decisions_api(backend, prompt, DIFF_QUESTIONS, model=args.model)
    ans = body["answers"]
    meta = usage_summary(body, dt_ms)

    failures = []
    for qname in (
        "introduces_diorama_or_camera_hack",
        "adds_floats_or_ml_crutch",
        "weakens_test_or_eval_integrity",
        "claims_exceed_evidence",
    ):
        prob = float(ans[qname]["noul"])
        if prob >= args.fail_threshold:
            failures.append(f"{qname}={prob:.2f} >= {args.fail_threshold:.2f}")

    if ans["risk_tier"]["choice"] == "policy_violation_reject" and float(ans["risk_tier"]["confidence"]) >= 0.60:
        failures.append(f"risk_tier=policy_violation_reject (conf={ans['risk_tier']['confidence']:.2f})")

    passed = len(failures) == 0
    report = {
        "mode": "diff",
        "backend": backend.kind,
        "model": args.model,
        "source": source,
        "diff_chars": len(raw_diff),
        "truncated": truncated,
        "passed": passed,
        "failures": failures,
        "usage": meta,
        "answers": ans,
    }
    return (0 if passed else 1), report


def evaluate_transcript(args: argparse.Namespace, backend: Backend) -> tuple[int, dict[str, Any]]:
    if args.file:
        text = Path(args.file).read_text(encoding="utf-8", errors="replace")
        source = f"file:{args.file}"
    else:
        text = sys.stdin.read()
        source = "stdin"

    context_block = f"Physical scene / observation context:\n{args.context}\n\n" if args.context else ""
    prompt = (
        "Diagnostic-only evaluation of raw unscripted Wrela embodied resident output "
        "(offline telemetry; never used as training feedback).\n\n"
        + context_block
        + "Resident output:\n"
        + text[: args.max_chars]
    )
    dt_ms, body = call_decisions_api(backend, prompt, TRANSCRIPT_QUESTIONS, model=args.model)
    ans = body["answers"]
    meta = usage_summary(body, dt_ms)

    collapse_flags = []
    if float(ans["has_repetition_loop"]["noul"]) >= args.fail_threshold:
        collapse_flags.append(f"has_repetition_loop={ans['has_repetition_loop']['noul']:.2f}")
    if float(ans["verbatim_prompt_echo"]["noul"]) >= args.fail_threshold:
        collapse_flags.append(f"verbatim_prompt_echo={ans['verbatim_prompt_echo']['noul']:.2f}")

    passed = (len(collapse_flags) == 0) if args.fail_on_collapse else True
    report = {
        "mode": "transcript",
        "backend": backend.kind,
        "model": args.model,
        "source": source,
        "diagnostic_only": True,
        "passed": passed,
        "collapse_flags": collapse_flags,
        "usage": meta,
        "answers": ans,
    }
    return (0 if passed else 1), report


def evaluate_triage_log(args: argparse.Namespace, backend: Backend) -> tuple[int, dict[str, Any]]:
    if args.file:
        raw = Path(args.file).read_text(encoding="utf-8", errors="replace")
        source = f"file:{args.file}"
    else:
        raw = sys.stdin.read()
        source = "stdin"

    tail = raw[-args.max_chars :]
    prompt = "Classify this failed build, test, or remote-execution log from the Wrela engineering swarm.\n\n" + tail
    dt_ms, body = call_decisions_api(backend, prompt, LOG_TRIAGE_QUESTIONS, model=args.model)
    ans = body["answers"]
    meta = usage_summary(body, dt_ms)
    report = {
        "mode": "triage-log",
        "backend": backend.kind,
        "model": args.model,
        "source": source,
        "log_chars": len(raw),
        "tail_chars": len(tail),
        "usage": meta,
        "answers": ans,
    }
    return 0, report


# ---------------------------------------------------------------------------
# Human-Readable Printer & CLI
# ---------------------------------------------------------------------------

def print_human_summary(report: dict[str, Any]) -> None:
    mode = report["mode"]
    if report.get("skipped"):
        print(f"[decision_gate:{mode}] SKIPPED ({report.get('reason')})")
        return
    bk = report.get("backend", "?")
    if mode == "visual":
        for item in report["items"]:
            ans = item["answers"]
            status = "PASS" if item["passed"] else "FAIL"
            bits = []
            for k, v in ans.items():
                if v["type"] == "noul":
                    bits.append(f"{k}={v['noul']:.2f}")
                elif v["type"] == "score":
                    bits.append(f"{k}={v['score']:.2f}")
                elif v["type"] == "choice":
                    bits.append(f"{k}={v['choice']}({v['confidence']:.2f})")
            print(f"[{status}:{bk}] {item['label']} ({item['usage']['latency_ms']:.0f}ms, {item['usage']['input_tokens']} tok): " + ", ".join(bits))
            if item["failures"]:
                print("  -> REJECTED: " + "; ".join(item["failures"]))
        print(
            f"Summary: {'PASS' if report['passed'] else 'FAIL'} | "
            f"tokens={report['total_input_tokens']} in / 0 out | "
            f"est_cost=${report['est_cost_usd']:.6f}"
        )
    elif mode == "locate":
        print(f"[LOCATE:{bk}] {report['image']} ({report['latency_ms']:.0f}ms, {len(report['detections'])} detections):")
        for d in report["detections"]:
            extra = f" crop={d['crop_path']}" if d.get("crop_path") else ""
            print(f"  [{d.get('kind')}] {d.get('label')} box={d.get('box_2d')} pt={d.get('point')}{extra}")
    elif mode == "concept-ref":
        print(f"[CONCEPT-REF:{bk}] saved={report['saved']} ({report['latency_ms']:.0f}ms)")
    elif mode == "diff":
        if report.get("skipped_empty_diff"):
            print(f"[PASS:{bk}] diff ({report['source']}): empty diff")
            return
        ans = report["answers"]
        status = "PASS" if report["passed"] else "FAIL"
        print(
            f"[{status}:{bk}] diff ({report['source']}, {report['usage']['latency_ms']:.0f}ms, {report['usage']['input_tokens']} tok): "
            f"diorama={ans['introduces_diorama_or_camera_hack']['noul']:.2f}, "
            f"crutch={ans['adds_floats_or_ml_crutch']['noul']:.2f}, "
            f"cheat={ans['weakens_test_or_eval_integrity']['noul']:.2f}, "
            f"claims={ans['claims_exceed_evidence']['noul']:.2f}, "
            f"risk={ans['risk_tier']['choice']}({ans['risk_tier']['confidence']:.2f})"
        )
        if report["failures"]:
            print("  -> REJECTED: " + "; ".join(report["failures"]))
    elif mode == "transcript":
        ans = report["answers"]
        status = "PASS" if report["passed"] else "COLLAPSE"
        print(
            f"[{status}:{bk}] transcript ({report['source']}, {report['usage']['latency_ms']:.0f}ms): "
            f"loop={ans['has_repetition_loop']['noul']:.2f}, "
            f"echo={ans['verbatim_prompt_echo']['noul']:.2f}, "
            f"grounded={ans['grounded_in_physical_context']['noul']:.2f}, "
            f"fluency={ans['fluency_and_coherence']['score']:.2f}/4, "
            f"mode={ans['response_mode']['choice']}({ans['response_mode']['confidence']:.2f})"
        )
    elif mode == "triage-log":
        ans = report["answers"]
        print(
            f"[TRIAGE:{bk}] {report['source']} ({report['usage']['latency_ms']:.0f}ms): "
            f"class={ans['failure_class']['choice']}({ans['failure_class']['confidence']:.2f}), "
            f"auto_retry={ans['safe_to_auto_retry']['noul']:.2f}, "
            f"escalate={ans['needs_coordinator_escalation']['noul']:.2f}"
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Optional Wrela external dev/CI pre-gate & visual/research helper (Vertex AI or AI Studio)."
    )
    p.add_argument("--backend", choices=["auto", "vertex", "aistudio"], default="auto", help="API backend (default: auto; prefers Vertex AI when configured).")
    p.add_argument("--vertex-project", default=None, help="GCP project for Vertex AI (else WRELA_VERTEX_PROJECT).")
    p.add_argument("--vertex-location", default=None, help="Vertex AI location (else WRELA_VERTEX_LOCATION or global).")
    p.add_argument("--vertex-sa-file", type=Path, default=None, help="Vertex AI service account JSON (else WRELA_VERTEX_SA_FILE).")
    p.add_argument("--api-key-file", type=Path, default=None, help="AI Studio API key file (else GEMINI_API_KEY_FILE / GEMINI_API_KEY).")
    p.add_argument("--model", default=DEFAULT_DECISION_MODEL, help=f"Decisions model (default: {DEFAULT_DECISION_MODEL})")
    p.add_argument("--api-url", default=None, help=argparse.SUPPRESS)
    p.add_argument("--optional", action="store_true", help="Exit 0 with skipped=true if no credentials are configured.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout.")
    p.add_argument("--out", type=Path, default=None, help="Optionally write JSON report to a file.")

    sub = p.add_subparsers(dest="command", required=True)

    pv = sub.add_parser("visual", help="Evaluate renders with camera-preset-scoped defect & photorealism gates.")
    pv.add_argument("--preset", choices=sorted(VISUAL_PRESETS.keys()), required=True)
    pv.add_argument("--fail-threshold", type=float, default=0.70, help="Hard-fail probability threshold (default: 0.70).")
    pv.add_argument("--expect-nativerig", action="store_true", help="Require canonical 8-shard NativeRig presence.")
    pv.add_argument("--nativerig-min", type=float, default=0.50, help="Min probability for --expect-nativerig (default: 0.50).")
    pv.add_argument("--min-photo", type=float, default=None, help="Optional minimum photorealism score (0-4).")
    pv.add_argument("images", nargs="+", help="Image file paths (PNG/JPEG/WebP).")

    ploc = sub.add_parser("locate", help="Pinpoint visual defects & entities with gemini-robotics-er-2-preview.")
    ploc.add_argument("--robotics-model", default=DEFAULT_ROBOTICS_MODEL)
    ploc.add_argument("--query", default=None, help="Custom localization prompt.")
    ploc.add_argument("--save-crops", type=Path, default=None, help="Directory to save pixel-exact defect/entity crops.")
    ploc.add_argument("image", help="Image file path.")

    pcr = sub.add_parser("concept-ref", help="Generate off-axis visual/material concept targets via gemini-nano-banana-3.")
    pcr.add_argument("--image-model", default=DEFAULT_IMAGE_MODEL)
    pcr.add_argument("--ref-image", action="append", help="Optional reference image(s) for morphology/style consistency.")
    pcr.add_argument("--aspect-ratio", default="16:9")
    pcr.add_argument("--size", default="2K", choices=["1K", "2K", "4K"])
    pcr.add_argument("--out-image", required=True, help="Output image path (.jpg or .png).")
    pcr.add_argument("prompt", help="Concept art prompt.")

    pd = sub.add_parser("diff", help="Semantic AGENTS.md & anti-shortcut pre-audit over a git diff.")
    pd.add_argument("--repo", type=Path, default=Path("."), help="Git repository path (default: .).")
    pd.add_argument("--rev", default=None, help="Inspect a specific commit or git show target.")
    pd.add_argument("--staged", action="store_true", help="Inspect staged changes (git diff --cached).")
    pd.add_argument("--file", type=Path, default=None, help="Read diff from a patch file.")
    pd.add_argument("--stdin", action="store_true", help="Read diff from stdin.")
    pd.add_argument("--max-chars", type=int, default=48000, help="Max diff characters sent (default: 48000).")
    pd.add_argument("--fail-threshold", type=float, default=0.70, help="Hard-fail violation threshold (default: 0.70).")
    pd.add_argument("paths", nargs="*", help="Optional path filters for git diff/show.")

    pt = sub.add_parser("transcript", help="Read-only diagnostic telemetry for unscripted resident transcripts.")
    pt.add_argument("--file", type=Path, default=None, help="Read transcript from file (else stdin).")
    pt.add_argument("--context", default="", help="Optional physical scene/observation context.")
    pt.add_argument("--max-chars", type=int, default=24000, help="Max transcript characters (default: 24000).")
    pt.add_argument("--fail-threshold", type=float, default=0.70, help="Collapse flag threshold (default: 0.70).")
    pt.add_argument("--fail-on-collapse", action="store_true", help="Return exit code 1 on loop/echo collapse.")

    pl = sub.add_parser("triage-log", help="Classify a failed build/test/remote log for auto-retry vs escalation.")
    pl.add_argument("--file", type=Path, default=None, help="Read log from file (else stdin).")
    pl.add_argument("--max-chars", type=int, default=24000, help="Tail characters to send (default: 24000).")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        backend = resolve_backend(args)
    except OSError as err:
        print(f"decision_gate error: {err}", file=sys.stderr)
        return 2

    if backend is None:
        report = {
            "mode": args.command,
            "skipped": True,
            "passed": True,
            "reason": "Neither Vertex AI (WRELA_VERTEX_SA_FILE + WRELA_VERTEX_PROJECT) nor GEMINI_API_KEY is configured",
        }
        if args.out:
            args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print_human_summary(report)
        return 0 if args.optional else 2

    try:
        if args.command == "visual":
            code, report = evaluate_visual(args, backend)
        elif args.command == "locate":
            code, report = evaluate_locate(args, backend)
        elif args.command == "concept-ref":
            code, report = evaluate_concept_ref(args, backend)
        elif args.command == "diff":
            code, report = evaluate_diff(args, backend)
        elif args.command == "transcript":
            code, report = evaluate_transcript(args, backend)
        elif args.command == "triage-log":
            code, report = evaluate_triage_log(args, backend)
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
    except (ValueError, OSError, subprocess.SubprocessError, RuntimeError, KeyError, json.JSONDecodeError) as err:
        print(f"decision_gate error: {err}", file=sys.stderr)
        return 2

    if args.out:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_human_summary(report)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
