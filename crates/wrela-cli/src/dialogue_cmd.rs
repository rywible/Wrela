//! Live `wrela dialogue [--village] [--bind ADDR] [--seed N] [--scale 3m|4m|16m]
//! [--checkpoint-dir DIR] [--repl] [--open] [--soundproof] [--check] [--gpu] [--oracle BIN]`
//! CLI subcommand mounting `wrela_web::dialogue_server::DialogueSessionServer` directly on:
//! - Default single-room mode: **REAL COMPILED `cartridges/showcase/DialogueFrontier.Wrela`
//!   (Wasmtime)** (`WrelaDialogueSessionBackend`, Rule #214) paired with the genuine
//!   3.25M-parameter pure-integer `RealMindDialogueResident` (`AgentMindV2`), optionally backed
//!   by direct native hardware GPU `2*E8` MoE dispatch (`DirectGpuDialogueResident`).
//! - Multi-resident village mode (`--village`): **REAL COMPILED
//!   `cartridges/showcase/VillageDialogue.Wrela` (Wasmtime)** (`WrelaVillageSessionBackend`)
//!   running 3 distinct embodied `AgentMindV2` residents (`hearth_keeper`, `mill_observer`,
//!   `alcove_archivist`) with strictly private episodic-semantic memory, CRC32-verified `.wmind`
//!   checkpoint persistence, physical inverse-square acoustics + stone partition attenuation,
//!   dual-LOS SDF pointing, resident-to-resident chatter, physical `WaveScroll` shelf, and
//!   optional interactive terminal `--repl`.

use std::io::{self, BufRead, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use wrela_cli::mind_gpu_bridge::{
    DirectGpuDialogueResident, GpuDialogueTelemetry, GPU_DIALOGUE_EXECUTION_MODE,
};
use wrela_cli::wrela_dialogue_world::{
    default_village_resident_specs, gallery_object_center_mm, CompiledDialogueFrontier,
    CompiledVillageDialogue, VillageMindResident, WrelaDialogueConfig,
    WrelaDialogueSessionBackend, WrelaVillageSessionBackend,
};
use wrela_gpu::mind_gpu::MindGpuEngine;
use wrela_gpu::GpuContext;
use wrela_host::real_mind::backbone::{MindAccounting, MindConfig};
use wrela_host::real_mind::RealMindDialogueResident;
use wrela_tune::oracle::OracleClient;
use wrela_web::dialogue_server::{
    ChatterResponse, CheckpointResponse, ChessActionResponse, ChessStateDto, DialogueSessionServer,
    LibraryCatalogDto, LibraryReadResponse, MoveResponse, NorthlightLiveSnapshotDto, PointResponse,
    ScrollResponse, SessionStateDto, SleepResponse, TalkResponse, ValleyActionResponse,
    VillageInfoDto,
};

const PHYSICS_BACKEND_LABEL: &str = "compiled_wrela_dialogue_frontier";
const VILLAGE_PHYSICS_BACKEND_LABEL: &str = "compiled_wrela_village_dialogue";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VillageWorldKind {
    VillageDialogue,
    NorthlightLiving,
}

impl VillageWorldKind {
    fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "village" | "village-dialogue" | "villagedialogue" => Ok(Self::VillageDialogue),
            "northlight-living" | "northlight_living" | "northlight" | "valley" => {
                Ok(Self::NorthlightLiving)
            }
            other => Err(format!(
                "unknown --world '{other}' (expected village or northlight-living)"
            )),
        }
    }

    fn cartridge_rel_path(self) -> &'static str {
        match self {
            Self::VillageDialogue => "cartridges/showcase/VillageDialogue.Wrela",
            Self::NorthlightLiving => "cartridges/showcase/NorthlightLiving.Wrela",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MindScalePreset {
    Default3M,
    Scale4M,
    Scale16M,
    Scale500M,
    Scale2B,
}

impl MindScalePreset {
    fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "3m" | "default" | "default_verified" => Ok(Self::Default3M),
            "4m" | "scale_4m" => Ok(Self::Scale4M),
            "16m" | "22m" | "scale_16m" => Ok(Self::Scale16M),
            "500m" | "scale_500m" => Ok(Self::Scale500M),
            "2b" | "scale_2b" => Ok(Self::Scale2B),
            other => Err(format!(
                "unknown --scale '{other}' (expected 3m, 4m, 16m, 22m, 500m, or 2b)"
            )),
        }
    }

    fn mind_config(self, seed: u64) -> MindConfig {
        match self {
            Self::Default3M => MindConfig::default_verified(seed),
            Self::Scale4M => MindConfig::scale_4m(seed),
            Self::Scale16M => MindConfig::scale_16m(seed),
            Self::Scale500M => MindConfig::scale_500m(seed),
            Self::Scale2B => MindConfig::scale_2b(seed),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Default3M => "default_verified_3m",
            Self::Scale4M => "scale_4m",
            Self::Scale16M => "scale_16m_22m",
            Self::Scale500M => "scale_500m",
            Self::Scale2B => "scale_2b",
        }
    }
}

fn resolve_cartridge_path(rel_path: &str) -> PathBuf {
    let rel = PathBuf::from(rel_path);
    if rel.exists() {
        return rel;
    }
    let up = PathBuf::from("../..").join(rel_path);
    if up.exists() {
        return up;
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel_path)
}

fn resolve_dialogue_cartridge() -> PathBuf {
    resolve_cartridge_path("cartridges/showcase/DialogueFrontier.Wrela")
}

fn resolve_village_cartridge(kind: VillageWorldKind) -> PathBuf {
    resolve_cartridge_path(kind.cartridge_rel_path())
}

fn auto_discover_village_checkpoint_dir() -> Option<PathBuf> {
    let candidates = [
        PathBuf::from(".wrela-checkpoints/village"),
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.wrela-checkpoints/village"),
    ];
    for c in candidates {
        if c.is_dir() {
            return Some(c);
        }
    }
    None
}

fn spawn_oracle_worker(
    oracle_bin: Option<&Path>,
) -> Result<wrela_tune::oracle::OracleWorker, String> {
    let default_oracle =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    let client = if let Some(explicit) = oracle_bin {
        OracleClient::discover(Some(explicit))
    } else {
        OracleClient::discover(None).or_else(|_| OracleClient::discover(Some(&default_oracle)))
    }
    .map_err(|e| format!("discover wrela-oracle: {e}"))?;
    client
        .spawn_worker()
        .map_err(|e| format!("spawn wrela-oracle worker: {e}"))
}

fn compile_dialogue_frontier(oracle_bin: Option<&Path>) -> Result<CompiledDialogueFrontier, String> {
    let mut worker = spawn_oracle_worker(oracle_bin)?;
    let path = resolve_dialogue_cartridge();
    CompiledDialogueFrontier::compile(&mut worker, &path)
}

fn compile_village_dialogue(
    oracle_bin: Option<&Path>,
    world_kind: VillageWorldKind,
) -> Result<CompiledVillageDialogue, String> {
    let mut worker = spawn_oracle_worker(oracle_bin)?;
    let path = resolve_village_cartridge(world_kind);
    if !path.exists() {
        return Err(format!(
            "{} not found at {}",
            world_kind.cartridge_rel_path(),
            path.display()
        ));
    }
    CompiledVillageDialogue::compile_path(&mut worker, &path)
}

fn http_json_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<(u16, String), String> {
    let mut stream =
        TcpStream::connect(addr).map_err(|e| format!("connect {addr} failed: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let payload = body.unwrap_or("");
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n")
    };
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write {method} {path} failed: {e}"))?;
    let mut raw = String::new();
    stream
        .read_to_string(&mut raw)
        .map_err(|e| format!("read {method} {path} failed: {e}"))?;
    let (head, resp_body) = raw
        .split_once("\r\n\r\n")
        .ok_or_else(|| format!("malformed HTTP response for {method} {path}"))?;
    let status_line = head.lines().next().unwrap_or("");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("invalid HTTP status line '{status_line}'"))?;
    Ok((status, resp_body.to_string()))
}

fn run_self_check(
    server: DialogueSessionServer,
    acc: MindAccounting,
    use_gpu: bool,
    gpu_telemetry: Option<Arc<Mutex<GpuDialogueTelemetry>>>,
) -> ExitCode {
    let addr = server.local_addr();
    let check_res: Result<serde_json::Value, String> = (|| {
        // 1. GET /api/state — anti-telepathy / blanket surface check.
        let (st, state_body) = http_json_request(addr, "GET", "/api/state", None)?;
        if st != 200 || !state_body.contains("\"real-mind-v2\"") || state_body.contains("w_lm_head")
        {
            return Err("GET /api/state verification failed".into());
        }

        // 2. POST /api/point at gallery_artifact_00 inside compiled DialogueFrontier.Wrela.
        let obj0 = gallery_object_center_mm(0);
        let obj1 = gallery_object_center_mm(1);
        let pt_req = serde_json::json!({ "target_mm": obj0 }).to_string();
        let (st, pt_body) = http_json_request(addr, "POST", "/api/point", Some(&pt_req))?;
        if st != 200
            || !pt_body.contains("\"gallery_artifact_00\"")
            || !pt_body.contains("\"dual_los_clear\":true")
        {
            return Err(format!("POST /api/point failed (status={st}, body={pt_body})"));
        }

        // 3. POST /api/talk — awake ostensive teaching turn #1 (gallery_artifact_00).
        let (st, talk1_body) = http_json_request(
            addr,
            "POST",
            "/api/talk",
            Some(r#"{"text":"dark stone","use_last_point":true}"#),
        )?;
        if st != 200 {
            return Err(format!("POST /api/talk #1 failed (status={st})"));
        }
        let talk1: TalkResponse = serde_json::from_str(&talk1_body)
            .map_err(|e| format!("parse /api/talk #1 JSON: {e}"))?;
        if talk1.speaker_energy_ledger.drift_mj != 0
            || talk1
                .resident_outcomes
                .first()
                .map(|o| o.resident_energy_ledger.drift_mj)
                != Some(0)
        {
            return Err("energy conservation drift on /api/talk #1".into());
        }

        // 4. POST /api/talk — awake ostensive teaching turn #2 (gallery_artifact_01).
        let talk2_req = serde_json::json!({
            "text": "warm amber",
            "point_target_mm": obj1,
        })
        .to_string();
        let (st, talk2_body) = http_json_request(addr, "POST", "/api/talk", Some(&talk2_req))?;
        if st != 200 {
            return Err(format!("POST /api/talk #2 failed (status={st})"));
        }
        let talk2: TalkResponse = serde_json::from_str(&talk2_body)
            .map_err(|e| format!("parse /api/talk #2 JSON: {e}"))?;
        if talk2.speaker_energy_ledger.drift_mj != 0
            || talk2
                .resident_outcomes
                .first()
                .map(|o| o.resident_energy_ledger.drift_mj)
                != Some(0)
        {
            return Err("energy conservation drift on /api/talk #2".into());
        }

        // 5. POST /api/sleep — Sleep Integer-Muon / ParAD BPTT (direct GPU MoE dispatch if --gpu).
        let (st, sleep_body) =
            http_json_request(addr, "POST", "/api/sleep", Some(r#"{"ticks":2}"#))?;
        if st != 200 {
            return Err(format!("POST /api/sleep failed (status={st})"));
        }
        let sleep_resp: SleepResponse = serde_json::from_str(&sleep_body)
            .map_err(|e| format!("parse /api/sleep JSON: {e}"))?;
        let sleep_rep = sleep_resp
            .reports
            .first()
            .ok_or_else(|| "empty sleep reports".to_string())?;
        if sleep_rep.episodes_replayed == 0 {
            return Err("sleep replayed 0 episodes".into());
        }

        // 6. POST /api/talk — silent pointing eval query (zero weight updates!).
        let query_req = serde_json::json!({
            "text": "",
            "point_target_mm": obj0,
        })
        .to_string();
        let (st, query_body) = http_json_request(addr, "POST", "/api/talk", Some(&query_req))?;
        if st != 200 {
            return Err(format!("POST /api/talk query failed (status={st})"));
        }
        let query_resp: TalkResponse = serde_json::from_str(&query_body)
            .map_err(|e| format!("parse /api/talk query JSON: {e}"))?;
        let query_out = query_resp
            .resident_outcomes
            .first()
            .ok_or_else(|| "missing resident outcome on query".to_string())?;
        if query_resp.speaker_energy_ledger.drift_mj != 0
            || query_out.resident_energy_ledger.drift_mj != 0
        {
            return Err("energy conservation drift on query /api/talk".into());
        }

        let gpu_tel_snapshot = gpu_telemetry.as_ref().map(|h| {
            h.lock()
                .expect("gpu dialogue telemetry lock")
                .clone()
        });
        if let Some(ref tel) = gpu_tel_snapshot {
            if !tel.zero_float_certified
                || !tel.zero_lsb_verified
                || !tel.cpu_moe_skipped
                || tel.gpu_forward_dispatches == 0
                || tel.gpu_sleep_dispatches == 0
                || tel.gpu_sleep_cycles == 0
                || tel.gpu_synced_experts == 0
            {
                return Err(format!(
                    "GPU self-check telemetry invariant failed: zero_float={} zero_lsb={} cpu_moe_skipped={} forward_dispatches={} sleep_dispatches={} sleep_cycles={} synced_experts={}",
                    tel.zero_float_certified,
                    tel.zero_lsb_verified,
                    tel.cpu_moe_skipped,
                    tel.gpu_forward_dispatches,
                    tel.gpu_sleep_dispatches,
                    tel.gpu_sleep_cycles,
                    tel.gpu_synced_experts
                ));
            }
        }

        let backend_label = match gpu_tel_snapshot {
            Some(ref tel) => format!("{}-mind-gpu", tel.adapter_backend.to_ascii_lowercase()),
            None => "cpu".to_string(),
        };
        let execution_mode = if use_gpu {
            GPU_DIALOGUE_EXECUTION_MODE
        } else {
            "cpu"
        };

        let query_token_syms: Vec<&str> = query_out
            .response_tokens
            .iter()
            .map(|t| t.symbol.as_str())
            .collect();

        Ok(serde_json::json!({
            "ok": true,
            "service": "wrela-real-mind-dialogue",
            "physics_backend": PHYSICS_BACKEND_LABEL,
            "resident": "real-mind-v2",
            "gpu": use_gpu,
            "backend": backend_label,
            "execution_mode": execution_mode,
            "learned_params": acc.total_learned_params,
            "resident_bytes": acc.total_resident_bytes,
            "check_passed": true,
            "check_summary": {
                "teach_turns": 2,
                "teach1_response_transcript": talk1.resident_outcomes.first().map(|o| o.response_transcript.as_str()).unwrap_or(""),
                "teach2_response_transcript": talk2.resident_outcomes.first().map(|o| o.response_transcript.as_str()).unwrap_or(""),
                "sleep_ticks": sleep_rep.sleep_ticks,
                "sleep_episodes_replayed": sleep_rep.episodes_replayed,
                "associations_consolidated": sleep_rep.associations_consolidated,
                "prototype_clusters": sleep_rep.prototype_clusters,
                "query_response_transcript": query_out.response_transcript,
                "query_response_tokens": query_token_syms,
                "human_available_mj": query_resp.speaker_energy_ledger.available_mj,
                "resident_available_mj": query_out.resident_energy_ledger.available_mj,
                "human_energy_drift_mj": query_resp.speaker_energy_ledger.drift_mj,
                "resident_energy_drift_mj": query_out.resident_energy_ledger.drift_mj
            },
            "gpu_telemetry": gpu_tel_snapshot
        }))
    })();

    server.shutdown();

    match check_res {
        Ok(report) => {
            println!("{report}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: self-check failed: {e}");
            ExitCode::from(1)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_village_self_check(
    server: DialogueSessionServer,
    per_resident_params: Vec<usize>,
    use_gpu: bool,
    backend_label: String,
    scale_label: &str,
    checkpoint_dir: Option<PathBuf>,
    gpu_handles: Vec<(u32, String, Arc<Mutex<GpuDialogueTelemetry>>)>,
) -> ExitCode {
    let addr = server.local_addr();
    let _source_checkpoint_dir = checkpoint_dir;
    // Always isolate step-8 `--check` checkpoint save/load roundtrips in a PID-scoped temp dir
    // so `--check --checkpoint-dir <DIR>` is strictly 100% read-only on user checkpoints!
    let tmp_ckpt_dir =
        std::env::temp_dir().join(format!("wrela_village_check_{}", std::process::id()));
    let cleanup_tmp = true;

    let check_res: Result<serde_json::Value, String> = (|| {
        // 1. GET /api/state & GET /api/village — 3 distinct residents, zero private weight leaks.
        let (st, state_body) = http_json_request(addr, "GET", "/api/state", None)?;
        if st != 200 || state_body.contains("w_lm_head") || state_body.contains("episodic_slots") {
            return Err("GET /api/state anti-telepathy verification failed".into());
        }
        let state0: SessionStateDto =
            serde_json::from_str(&state_body).map_err(|e| format!("parse /api/state: {e}"))?;
        if state0.residents.len() != 3 || state0.human_energy_ledger.drift_mj != 0 {
            return Err(format!(
                "expected 3 residents and 0 energy drift, got {} residents / {} drift",
                state0.residents.len(),
                state0.human_energy_ledger.drift_mj
            ));
        }
        let (st, v_body) = http_json_request(addr, "GET", "/api/village", None)?;
        if st != 200 || v_body.contains("w_lm_head") {
            return Err(format!("GET /api/village failed (status={st})"));
        }
        let vinfo: VillageInfoDto =
            serde_json::from_str(&v_body).map_err(|e| format!("parse /api/village: {e}"))?;

        // 2. Point from courtyard (0, 8000, 0) at gallery_artifact_00:
        //    With partial stone partition active, Hearth(0) & Terrace(1) see clear dual_los,
        //    while Alcove(2) behind stone wall has dual_los == false!
        let obj0 = gallery_object_center_mm(0);
        let pt_req = serde_json::json!({ "target_mm": obj0 }).to_string();
        let (st, pt_body) = http_json_request(addr, "POST", "/api/point", Some(&pt_req))?;
        if st != 200 {
            return Err(format!("POST /api/point failed (status={st})"));
        }
        let pt_courtyard: PointResponse =
            serde_json::from_str(&pt_body).map_err(|e| format!("parse /api/point: {e}"))?;
        if pt_courtyard.resident_los.len() != 3 {
            return Err("POST /api/point did not return LOS for all 3 residents".into());
        }

        // 3. Teach in courtyard -> verify 0 energy drift across human + all 3 residents.
        let (st, talk1_body) = http_json_request(
            addr,
            "POST",
            "/api/talk",
            Some(r#"{"text":"dark stone","use_last_point":true}"#),
        )?;
        if st != 200 {
            return Err(format!("POST /api/talk courtyard failed (status={st})"));
        }
        let talk1: TalkResponse =
            serde_json::from_str(&talk1_body).map_err(|e| format!("parse /api/talk #1: {e}"))?;
        if talk1.speaker_energy_ledger.drift_mj != 0
            || talk1
                .resident_outcomes
                .iter()
                .any(|o| o.resident_energy_ledger.drift_mj != 0)
        {
            return Err("energy conservation drift on courtyard /api/talk".into());
        }

        // 3a. Non-Echo Query Zero-Mutation Falsification Control (`#441` / `#474`):
        //     Sending a novel distractor query (`?glorp snarkle`) AND `ask_attr` MUST NOT echo
        //     unheard distractor words and MUST leave heard_vocab_size & teaching_turns invariant!
        let (st, v_pre_q) = http_json_request(addr, "GET", "/api/village", None)?;
        if st != 200 {
            return Err(format!("GET /api/village pre-query failed (status={st})"));
        }
        let v_before_q: VillageInfoDto = serde_json::from_str(&v_pre_q)
            .map_err(|e| format!("parse /api/village pre-query: {e}"))?;
        let (st, q_dist_body) = http_json_request(
            addr,
            "POST",
            "/api/talk",
            Some(r#"{"text":"?glorp snarkle","use_last_point":true}"#),
        )?;
        if st != 200 {
            return Err(format!("POST /api/talk non-echo distractor failed (status={st})"));
        }
        let q_dist: TalkResponse = serde_json::from_str(&q_dist_body)
            .map_err(|e| format!("parse non-echo distractor: {e}"))?;
        let distractor_echoed = q_dist.resident_outcomes.iter().any(|o| {
            let low = o.response_transcript.to_ascii_lowercase();
            low.contains("glorp") || low.contains("snarkle")
        });
        if distractor_echoed {
            return Err("non-echo query echoed unheard distractor token!".into());
        }
        let (st, _) = http_json_request(
            addr,
            "POST",
            "/api/talk",
            Some(r#"{"text":"ask_attr","use_last_point":true}"#),
        )?;
        if st != 200 {
            return Err(format!("POST /api/talk ask_attr failed (status={st})"));
        }
        let (st, v_post_q) = http_json_request(addr, "GET", "/api/village", None)?;
        if st != 200 {
            return Err(format!("GET /api/village post-query failed (status={st})"));
        }
        let v_after_q: VillageInfoDto = serde_json::from_str(&v_post_q)
            .map_err(|e| format!("parse /api/village post-query: {e}"))?;
        let non_echo_zero_mutation = v_before_q
            .checkpoints
            .iter()
            .zip(v_after_q.checkpoints.iter())
            .all(|(a, b)| {
                a.heard_vocab_size == b.heard_vocab_size && a.teaching_turns == b.teaching_turns
            });
        if !non_echo_zero_mutation {
            return Err(
                "non-echo conversational query mutated resident heard_vocab_size or teaching_turns!"
                    .into(),
            );
        }

        // 3b. Live Physical 3D Chess in Courtyard (`GET /api/chess` & `POST /api/chess`):
        //     human move e2->e4, Hearth resident live-mind turn, Alcove out-of-reach negative control!
        let (st, ch0_body) = http_json_request(addr, "GET", "/api/chess", None)?;
        if st != 200 {
            return Err(format!("GET /api/chess failed (status={st})"));
        }
        let chess0: ChessStateDto =
            serde_json::from_str(&ch0_body).map_err(|e| format!("parse /api/chess: {e}"))?;
        if chess0.pieces_closed_total != 32
            || chess0.pieces_conservation_drift != 0
            || !chess0.human_in_reach
        {
            return Err(format!(
                "initial chess invariant failed: total={} drift={} reach={}",
                chess0.pieces_closed_total,
                chess0.pieces_conservation_drift,
                chess0.human_in_reach
            ));
        }
        let (st, hm_body) = http_json_request(
            addr,
            "POST",
            "/api/chess",
            Some(r#"{"action":"move","from":"e2","to":"e4"}"#),
        )?;
        if st != 200 {
            return Err(format!("POST /api/chess move e2->e4 failed (status={st})"));
        }
        let chess_hm: ChessActionResponse =
            serde_json::from_str(&hm_body).map_err(|e| format!("parse chess move: {e}"))?;
        if !chess_hm.executed || chess_hm.state.pieces_closed_total != 32 {
            return Err(format!(
                "human chess move e2->e4 rejected: reason={:?}",
                chess_hm.reason
            ));
        }
        let (st, rt_body) = http_json_request(
            addr,
            "POST",
            "/api/chess",
            Some(r#"{"action":"turn","resident_id":0}"#),
        )?;
        if st != 200 {
            return Err(format!("POST /api/chess turn resident 0 failed (status={st})"));
        }
        let chess_rt: ChessActionResponse =
            serde_json::from_str(&rt_body).map_err(|e| format!("parse chess turn 0: {e}"))?;
        if !chess_rt.executed || chess_rt.state.pieces_closed_total != 32 {
            return Err(format!(
                "Hearth resident chess turn failed: reason={:?}",
                chess_rt.reason
            ));
        }
        let (st, alc_turn_body) = http_json_request(
            addr,
            "POST",
            "/api/chess",
            Some(r#"{"action":"turn","resident_id":2}"#),
        )?;
        if st != 200 {
            return Err(format!("POST /api/chess turn resident 2 failed (status={st})"));
        }
        let chess_alc_turn: ChessActionResponse = serde_json::from_str(&alc_turn_body)
            .map_err(|e| format!("parse chess turn 2: {e}"))?;
        if chess_alc_turn.executed {
            return Err("Alcove resident behind stone partition MUST NOT execute chess move".into());
        }

        // 4a. Negative control: attempting to walk INSIDE the solid stone alcove partition
        //     (`x in [-6100, -4900], z in [-8000, 9000]`) MUST fail closed with HTTP 409 Conflict!
        let (st_wall, _) = http_json_request(
            addr,
            "POST",
            "/api/move",
            Some(r#"{"position_mm":[-5500,8000,500]}"#),
        )?;
        if st_wall != 409 {
            return Err(format!(
                "expected 409 Conflict walking inside stone partition, got {st_wall}"
            ));
        }

        // 4b. Walk into Library Alcove (-9000, 8000, 1000) & speak to Agent 2!
        let (st, mv_body) = http_json_request(
            addr,
            "POST",
            "/api/move",
            Some(r#"{"position_mm":[-9000,8000,1000]}"#),
        )?;
        if st != 200 {
            return Err(format!("POST /api/move to alcove failed (status={st})"));
        }
        let _mv: MoveResponse =
            serde_json::from_str(&mv_body).map_err(|e| format!("parse /api/move: {e}"))?;
        let obj1 = gallery_object_center_mm(1);
        let alcove_talk_req = serde_json::json!({
            "text": "warm amber",
            "point_target_mm": obj1,
        })
        .to_string();
        let (st, talk2_body) =
            http_json_request(addr, "POST", "/api/talk", Some(&alcove_talk_req))?;
        if st != 200 {
            return Err(format!("POST /api/talk alcove failed (status={st})"));
        }
        let talk2: TalkResponse =
            serde_json::from_str(&talk2_body).map_err(|e| format!("parse /api/talk #2: {e}"))?;
        if talk2.speaker_energy_ledger.drift_mj != 0 {
            return Err("energy conservation drift on alcove /api/talk".into());
        }

        // 4c. Negative control: human in Library Alcove behind stone partition CANNOT reach chess table!
        let (st, alc_hm_body) = http_json_request(
            addr,
            "POST",
            "/api/chess",
            Some(r#"{"action":"move","from":"e4","to":"e5"}"#),
        )?;
        if st != 200 {
            return Err(format!("POST /api/chess from alcove failed (status={st})"));
        }
        let chess_alc_hm: ChessActionResponse =
            serde_json::from_str(&alc_hm_body).map_err(|e| format!("parse alcove chess: {e}"))?;
        if chess_alc_hm.executed {
            return Err("human in Alcove behind stone partition MUST NOT reach chess table".into());
        }

        // 4d. Live 3-Stage Open 3D Library (`GET /api/library`, `POST /api/library/read`) +
        //     Physical 3D Chess Rulebook WaveScroll + Zone 15 Fail-Closed Negative Controls!
        let (st, lib_cat_body) = http_json_request(addr, "GET", "/api/library", None)?;
        if st != 200 {
            return Err(format!("GET /api/library failed (status={st})"));
        }
        let lib_cat: LibraryCatalogDto =
            serde_json::from_str(&lib_cat_body).map_err(|e| format!("parse /api/library: {e}"))?;
        if !lib_cat.zone15_sealed
            || lib_cat.e4_receipt.intersecting_windows != 0
            || lib_cat.stage1_count == 0
            || lib_cat.stage2_count == 0
            || lib_cat.stage3_count == 0
        {
            return Err(format!(
                "library catalog invariant failed: sealed={} e4_overlap={} stages=({},{},{})",
                lib_cat.zone15_sealed,
                lib_cat.e4_receipt.intersecting_windows,
                lib_cat.stage1_count,
                lib_cat.stage2_count,
                lib_cat.stage3_count
            ));
        }
        let (st, rb_body) = http_json_request(
            addr,
            "POST",
            "/api/library/read",
            Some(r#"{"rulebook":true,"page":0}"#),
        )?;
        if st != 200 {
            return Err(format!("POST /api/library/read rulebook failed (status={st})"));
        }
        let rb_read: LibraryReadResponse =
            serde_json::from_str(&rb_body).map_err(|e| format!("parse rulebook read: {e}"))?;
        if !rb_read.text.contains("sixty four alternating squares")
            || rb_read.human_energy_ledger.drift_mj != 0
            || !rb_read.resident_reads.get(2).is_some_and(|r| r.shelf_visible)
        {
            return Err("Physical 3D Chess Rulebook read verification failed".into());
        }
        let (st_z15_cat, _) = http_json_request(
            addr,
            "POST",
            "/api/library/read",
            Some(r#"{"volume_id":1500,"page":0}"#),
        )?;
        let (st_z15_raw, _) = http_json_request(
            addr,
            "POST",
            "/api/library/read",
            Some(r#"{"volume_id":9600,"page":0}"#),
        )?;
        if st_z15_cat != 403 || st_z15_raw != 403 {
            return Err(format!(
                "Zone 15 sealed wing MUST fail closed with 403 Forbidden (got vol=1500 -> {st_z15_cat}, vol=9600 -> {st_z15_raw})"
            ));
        }

        // Walk back to courtyard and reset physical 3D chessboard cleanly (32/32 on board, 0 in tray).
        let (st, _) = http_json_request(
            addr,
            "POST",
            "/api/move",
            Some(r#"{"position_mm":[0,8000,0]}"#),
        )?;
        if st != 200 {
            return Err(format!("POST /api/move back to courtyard failed (status={st})"));
        }
        let (st, rst_body) =
            http_json_request(addr, "POST", "/api/chess", Some(r#"{"action":"reset"}"#))?;
        if st != 200 {
            return Err(format!("POST /api/chess reset failed (status={st})"));
        }
        let chess_rst: ChessActionResponse =
            serde_json::from_str(&rst_body).map_err(|e| format!("parse chess reset: {e}"))?;
        if !chess_rst.executed
            || chess_rst.state.on_board_count != 32
            || chess_rst.state.in_tray_count != 0
        {
            return Err("physical chessboard reset failed to restore 32/32 pieces".into());
        }

        // 5. Trigger physical resident-to-resident chatter round (`POST /api/chatter`).
        let (st, ch_body) =
            http_json_request(addr, "POST", "/api/chatter", Some(r#"{"rounds":1}"#))?;
        if st != 200 {
            return Err(format!("POST /api/chatter failed (status={st})"));
        }
        let chatter_resp: ChatterResponse =
            serde_json::from_str(&ch_body).map_err(|e| format!("parse /api/chatter: {e}"))?;
        if chatter_resp.exchanges.is_empty() {
            return Err("POST /api/chatter produced 0 resident-to-resident exchanges".into());
        }
        if !chatter_resp.exchanges.iter().any(|ex| ex.heard) {
            return Err("POST /api/chatter had 0 physically heard peer exchanges".into());
        }

        // 6. Physical WaveScroll shelf inscribe + read (`POST /api/scroll`).
        let (st, sc_w_body) = http_json_request(
            addr,
            "POST",
            "/api/scroll",
            Some(r#"{"action":"inscribe","payload":[324478056]}"#),
        )?;
        if st != 200 {
            return Err(format!("POST /api/scroll inscribe failed (status={st})"));
        }
        let _sc_w: ScrollResponse =
            serde_json::from_str(&sc_w_body).map_err(|e| format!("parse scroll write: {e}"))?;
        let (st, sc_r_body) =
            http_json_request(addr, "POST", "/api/scroll", Some(r#"{"action":"read"}"#))?;
        if st != 200 {
            return Err(format!("POST /api/scroll read failed (status={st})"));
        }
        let sc_r: ScrollResponse =
            serde_json::from_str(&sc_r_body).map_err(|e| format!("parse scroll read: {e}"))?;

        // 7. Sleep consolidation across ALL 3 residents (`POST /api/sleep`).
        let (st, sleep_body) =
            http_json_request(addr, "POST", "/api/sleep", Some(r#"{"ticks":1}"#))?;
        if st != 200 {
            return Err(format!("POST /api/sleep failed (status={st})"));
        }
        let sleep_resp: SleepResponse =
            serde_json::from_str(&sleep_body).map_err(|e| format!("parse /api/sleep: {e}"))?;
        if sleep_resp.reports.len() != 3 {
            return Err(format!(
                "expected 3 sleep reports, got {}",
                sleep_resp.reports.len()
            ));
        }

        // 8. Atomic CRC32 `.wmind` checkpoint save + reload roundtrip across all 3 residents!
        let ckpt_req =
            serde_json::json!({ "dir": tmp_ckpt_dir.display().to_string() }).to_string();
        let (st, save_body) =
            http_json_request(addr, "POST", "/api/checkpoint/save", Some(&ckpt_req))?;
        if st != 200 {
            return Err(format!(
                "POST /api/checkpoint/save failed (status={st}, body={save_body})"
            ));
        }
        let saved: CheckpointResponse = serde_json::from_str(&save_body)
            .map_err(|e| format!("parse /api/checkpoint/save: {e}"))?;
        let (st, load_body) =
            http_json_request(addr, "POST", "/api/checkpoint/load", Some(&ckpt_req))?;
        if st != 200 {
            return Err(format!(
                "POST /api/checkpoint/load failed (status={st}, body={load_body})"
            ));
        }
        let loaded: CheckpointResponse = serde_json::from_str(&load_body)
            .map_err(|e| format!("parse /api/checkpoint/load: {e}"))?;
        let hashes_match = saved.checkpoints.len() == 3
            && loaded.checkpoints.len() == 3
            && saved
                .checkpoints
                .iter()
                .zip(loaded.checkpoints.iter())
                .all(|(a, b)| a.state_hash_hex == b.state_hash_hex && b.loaded_from_disk);
        if !hashes_match {
            return Err("checkpoint save/load state_hash_hex mismatch".into());
        }

        let gpu_snapshots: Vec<serde_json::Value> = gpu_handles
            .iter()
            .map(|(rid, rname, h)| {
                let tel = h.lock().expect("village gpu telemetry lock").clone();
                serde_json::json!({
                    "resident_id": rid,
                    "resident_name": rname,
                    "telemetry": tel
                })
            })
            .collect();
        if use_gpu {
            if gpu_handles.len() != 3 {
                return Err(format!(
                    "expected 3 GPU resident telemetry handles, got {}",
                    gpu_handles.len()
                ));
            }
            for (rid, _, h) in &gpu_handles {
                let tel = h.lock().expect("village gpu telemetry lock").clone();
                if !tel.zero_float_certified
                    || !tel.zero_lsb_verified
                    || !tel.cpu_moe_skipped
                    || tel.gpu_forward_dispatches == 0
                    || tel.gpu_sleep_dispatches == 0
                    || tel.gpu_sleep_cycles == 0
                    || tel.gpu_synced_experts == 0
                {
                    return Err(format!(
                        "resident {rid} GPU invariant failed: zero_float={} zero_lsb={} fwd={} sleep={} cycles={} synced={}",
                        tel.zero_float_certified,
                        tel.zero_lsb_verified,
                        tel.gpu_forward_dispatches,
                        tel.gpu_sleep_dispatches,
                        tel.gpu_sleep_cycles,
                        tel.gpu_synced_experts
                    ));
                }
            }
        }

        let total_learned_params: usize = per_resident_params.iter().sum();
        Ok(serde_json::json!({
            "ok": true,
            "service": "wrela-real-mind-village-dialogue",
            "physics_backend": VILLAGE_PHYSICS_BACKEND_LABEL,
            "cartridge": vinfo.cartridge,
            "resident_count": 3,
            "scale": scale_label,
            "gpu": use_gpu,
            "backend": backend_label,
            "execution_mode": if use_gpu { GPU_DIALOGUE_EXECUTION_MODE } else { "cpu" },
            "learned_params_per_resident": per_resident_params.first().copied().unwrap_or(0),
            "per_resident_learned_params": per_resident_params,
            "total_learned_params": total_learned_params,
            "check_passed": true,
            "check_summary": {
                "courtyard_dual_los": pt_courtyard.resident_los.iter().map(|l| l.dual_los_clear).collect::<Vec<_>>(),
                "courtyard_heard_counts": talk1.resident_outcomes.iter().map(|o| o.acoustic_arrival.received_tokens.len()).collect::<Vec<_>>(),
                "wall_collision_rejected_409": st_wall == 409,
                "alcove_heard_counts": talk2.resident_outcomes.iter().map(|o| o.acoustic_arrival.received_tokens.len()).collect::<Vec<_>>(),
                "chatter_exchanges": chatter_resp.exchanges.len(),
                "chatter_heard_count": chatter_resp.exchanges.iter().filter(|e| e.heard).count(),
                "scroll_read_per_agent": sc_r.payload,
                "sleep_replayed_per_resident": sleep_resp.reports.iter().map(|r| r.episodes_replayed).collect::<Vec<_>>(),
                "checkpoint_roundtrip_bit_exact": hashes_match,
                "resident_hashes": loaded.checkpoints.iter().map(|c| c.state_hash_hex.as_str()).collect::<Vec<_>>(),
                "human_energy_drift_mj": talk2.speaker_energy_ledger.drift_mj,
                "chess_pieces_closed": chess_rst.state.pieces_closed_total,
                "chess_human_move_ok": chess_hm.executed,
                "chess_hearth_turn_ok": chess_rt.executed,
                "chess_hearth_turn_move": format!(
                    "{}->{}",
                    chess_rt.from_square.as_deref().unwrap_or("?"),
                    chess_rt.to_square.as_deref().unwrap_or("?")
                ),
                "chess_alcove_blocked": !chess_alc_turn.executed && !chess_alc_hm.executed,
                "library_stage_counts": [lib_cat.stage1_count, lib_cat.stage2_count, lib_cat.stage3_count],
                "library_e4_overlap": lib_cat.e4_receipt.intersecting_windows,
                "library_rulebook_glyph": rb_read.resident_reads.get(2).map(|r| r.obs_library_glyph).unwrap_or(0),
                "library_zone15_denied_403": st_z15_cat == 403 && st_z15_raw == 403,
                "non_echo_zero_mutation": non_echo_zero_mutation,
                "non_echo_distractor_echo": distractor_echoed,
            },
            "gpu_telemetry": if use_gpu { Some(gpu_snapshots) } else { None }
        }))
    })();

    server.shutdown();
    if cleanup_tmp {
        let _ = std::fs::remove_dir_all(&tmp_ckpt_dir);
    }

    match check_res {
        Ok(report) => {
            println!("{report}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: village self-check failed: {e}");
            ExitCode::from(1)
        }
    }
}

fn format_byte_latent_summary(
    bl: &wrela_web::dialogue_server::ByteLatentTelemetryDto,
) -> String {
    if !bl.has_byte_latent {
        return String::new();
    }
    let comp_x100 = (u64::from(bl.chunk_compression_q8) * 100) / 256;
    format!(
        " | byte_latent(params={}, eps={}, cites={}, comp={}.{:02}x, gap={}, drafts={})",
        bl.byte_params,
        bl.journal_episodes,
        bl.library_citations,
        comp_x100 / 100,
        comp_x100 % 100,
        bl.last_epistemic_gap_q12,
        bl.last_drafts_used
    )
}

fn print_repl_help() {
    println!(
        "=== Wrela Village Dialogue REPL (3 Embodied AgentMindV2 Residents, Zero Templates) ===\n\
         Commands:\n\
           <words>                    Non-echo conversational query (multi-word raw bytes on WMIND03; ZERO weight/vocab/journal mutation)\n\
           /talk <words>              Non-echo conversational query using last /point if active\n\
           /ask [0..26] <words>       Non-echo grounded Q&A (e.g. /ask 0 ask_attr | /ask what do you see)\n\
           /query <0..26> [words]     Silent or spoken non-echo pointing query (zero weight update)\n\
           /teach <0..26> <words>     Explicit ostensive teaching (Online E-Prop / sensorium update)\n\
           /point <0..26>             Point at gallery artifact <id> and inspect dual-LOS\n\
           /zone <name>               Walk to: courtyard | hearth | terrace | alcove | doorway\n\
           /move <x_dm> <z_dm>        Walk to exact decimetre coordinates (e.g. /move -90 10)\n\
           /chatter [rounds]          Let residents speak to each other across physical acoustics\n\
           /chess                     Show 3D chessboard, capture tray, 32-piece conservation & reach\n\
           /chess move <from> <to>    Physically grasp & place a chess piece (e.g. /chess move e2 e4)\n\
           /chess turn [res_id]       Let resident <0|1|2> perceive board & move via its live mind\n\
           /chess reset               Reset all 32 physical pieces from capture tray onto board\n\
           /library                   List 3-stage open-license 3D Library & Zone-15 E4 audit\n\
           /read <vol_id> [page]      Read a physical ShelfBrick volume (Zone 15 >=9600 fails closed)\n\
           /rulebook [page]           Shortcut to Physical 3D Chess Rulebook WaveScroll (vol 2)\n\
           /valley                    Show Fold Valley NorthlightLiveSnapshot (10/10 laws + ChunkPager)\n\
           /walk-valley <x> <z> [id]  Walk resident step-by-step across Fold Valley (0..7, 0..7)\n\
           /chop <site> [id]          Fell live conifer/alder at outdoor site 0..15 (carbon conserved)\n\
           /mine <site> [id]          Mine subterranean iron ore (NorthlightLiving + ChunkPager)\n\
           /kindle <site> [id]        Open-air wood combustion at outdoor site (T>=573K)\n\
           /kiln <site> [id]          Sealed charcoal pyrolysis (wood -> coke, T>=623K)\n\
           /smelt <site> [id]         Bloomery iron smelting (oxide + coke -> iron, T>=1450K)\n\
           /carburize <site> [id]     Steel carburization (iron + coke -> steel alloy, T>=1100K)\n\
           /fire-clay <site> [id]     Kiln ceramic firing (clay -> ceramic, T>=1300K)\n\
           /build-weir <site> [id]    Build stone river weir raising upstream river depth\n\
           /sleep [ticks] [res_id]    Run Sleep Integer-Muon / ParAD BPTT consolidation\n\
           /scroll read | write <n>   Read or inscribe physical WaveScroll shelf in Library Alcove\n\
           /save [dir]                Save CRC32-verified .wmind (WMIND01/02/03) checkpoints\n\
           /load [dir]                Reload .wmind checkpoints from disk\n\
           /state                     Show positions, energy ledgers (0 drift), KBank & ByteLatent telemetry\n\
           /help                      Show this help\n\
           /quit                      Exit cleanly (use /save [dir] or --autosave to persist)"
    );
}

fn format_talk_response(resp: &TalkResponse) {
    if !resp.emitted_transcript.is_empty() {
        println!(
            "[tick {}] You said: \"{}\" (cost={} mJ, avail={} mJ, drift={} mJ)",
            resp.tick,
            resp.emitted_transcript,
            resp.speaker_energy_cost_mj,
            resp.speaker_energy_ledger.available_mj,
            resp.speaker_energy_ledger.drift_mj
        );
    } else {
        println!(
            "[tick {}] Silent query (point={})",
            resp.tick,
            resp.pointing_hit
                .object_label
                .as_deref()
                .unwrap_or("none")
        );
    }
    for out in &resp.resident_outcomes {
        let heard = !out.acoustic_arrival.received_tokens.is_empty();
        let recv_uj = out
            .acoustic_arrival
            .received_tokens
            .first()
            .map(|t| t.received_energy_uj)
            .unwrap_or(0);
        let los_str = match &out.pointing_los {
            Some(l) if l.dual_los_clear => "LOS:clear",
            Some(_) => "LOS:blocked",
            None => "LOS:-",
        };
        let reply = if out.response_transcript.is_empty() {
            "(silent)".to_string()
        } else {
            format!("\"{}\"", out.response_transcript)
        };
        println!(
            "  [{}] {} | heard={} ({} uJ, dist={}mm, wall={}‰) | {} | reply: {}",
            out.resident_id,
            out.resident_name,
            if heard { "yes" } else { "no" },
            recv_uj,
            out.acoustic_arrival.distance_mm,
            out.acoustic_arrival.wall_transmission_permille,
            los_str,
            reply
        );
    }
}

fn run_interactive_repl(addr: SocketAddr, auto_save_dir: Option<&Path>) {
    print_repl_help();
    if let Ok((200, v_raw)) = http_json_request(addr, "GET", "/api/village", None) {
        if let Ok(v) = serde_json::from_str::<VillageInfoDto>(&v_raw) {
            println!(
                "Mounted {} ({}) | zone={} | checkpoints={}",
                v.cartridge,
                v.mode,
                v.human_zone,
                v.checkpoint_dir.as_deref().unwrap_or("(in-memory)")
            );
            for c in &v.checkpoints {
                let kb_labels: Vec<&str> = c.kbank_concepts.iter().map(|k| k.label.as_str()).collect();
                let bl_str = format_byte_latent_summary(&c.byte_latent);
                println!(
                    "  Resident {} ({}) | loaded={} | vocab={} | turns={} | sleep={} | kbank={}(tensions={}, {:?}){} | hash={}",
                    c.resident_id,
                    c.resident_name,
                    c.loaded_from_disk,
                    c.heard_vocab_size,
                    c.teaching_turns,
                    c.sleep_cycles,
                    c.kbank_active_concepts,
                    c.kbank_unresolved_tensions,
                    kb_labels,
                    bl_str,
                    c.state_hash_hex
                );
            }
        }
    }

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line_res in stdin.lock().lines() {
        let Ok(raw_line) = line_res else {
            break;
        };
        let line = raw_line.trim();
        if line.is_empty() {
            print!("village> ");
            let _ = stdout.flush();
            continue;
        }
        if line == "/quit" || line == "/exit" {
            break;
        }
        if line == "/help" {
            print_repl_help();
        } else if line == "/state" || line == "/where" {
            match (
                http_json_request(addr, "GET", "/api/state", None),
                http_json_request(addr, "GET", "/api/village", None),
            ) {
                (Ok((200, s_raw)), Ok((200, v_raw))) => {
                    if let (Ok(st), Ok(v)) = (
                        serde_json::from_str::<SessionStateDto>(&s_raw),
                        serde_json::from_str::<VillageInfoDto>(&v_raw),
                    ) {
                        println!(
                            "tick={} | zone={} | human_pos={:?} mm | energy={} mJ (drift={} mJ)",
                            st.tick,
                            v.human_zone,
                            st.human_position_mm,
                            st.human_energy_ledger.available_mj,
                            st.human_energy_ledger.drift_mj
                        );
                        for r in &st.residents {
                            let ckpt = v
                                .checkpoints
                                .iter()
                                .find(|c| c.resident_id == r.resident_id);
                            let kb_str = if let Some(c) = ckpt {
                                let labels: Vec<String> = c
                                    .kbank_concepts
                                    .iter()
                                    .map(|k| format!("{}(s={},r={})", k.label, k.strength_q12, k.reuse_count))
                                    .collect();
                                format!(
                                    "kbank={}(tensions={}, [{}])",
                                    c.kbank_active_concepts,
                                    c.kbank_unresolved_tensions,
                                    labels.join(", ")
                                )
                            } else {
                                "kbank=0".to_string()
                            };
                            let bl_str = ckpt
                                .map(|c| format_byte_latent_summary(&c.byte_latent))
                                .unwrap_or_default();
                            println!(
                                "  [{}] {} @ {:?} mm | energy={} mJ (drift={}) | sleep={} | assoc={} | {}{} | last=\"{}\"",
                                r.resident_id,
                                r.name,
                                r.position_mm,
                                r.energy_ledger.available_mj,
                                r.energy_ledger.drift_mj,
                                r.sleep_cycles,
                                r.learned_associations_count,
                                kb_str,
                                bl_str,
                                r.last_utterance_transcript
                            );
                        }
                        if let Some(ref shelf) = v.scroll_shelf {
                            println!(
                                "  WaveScroll shelf: occupied={}/{} ({})",
                                shelf.occupied_slots, shelf.slot_count, shelf.last_event
                            );
                        }
                    }
                }
                _ => println!("error: failed to fetch /api/state"),
            }
        } else if let Some(rest) = line.strip_prefix("/zone ").or_else(|| line.strip_prefix("/walk "))
        {
            let zone_name = rest.trim().to_ascii_lowercase();
            let pos = match zone_name.as_str() {
                "courtyard" | "center" => Some([0, 8_000, 0]),
                "hearth" | "study" => Some([0, 8_000, 1_500]),
                "terrace" | "mill" => Some([5_000, 8_000, 1_000]),
                "alcove" | "library" => Some([-9_000, 8_000, 1_000]),
                "doorway" | "north" => Some([-5_500, 8_000, 13_000]),
                _ => None,
            };
            if let Some(p) = pos {
                let req = serde_json::json!({ "position_mm": p }).to_string();
                match http_json_request(addr, "POST", "/api/move", Some(&req)) {
                    Ok((200, body)) => {
                        if let Ok(mv) = serde_json::from_str::<MoveResponse>(&body) {
                            println!(
                                "[tick {}] Walked to '{}' ({:?} mm)",
                                mv.tick, zone_name, mv.position_mm
                            );
                        }
                    }
                    Ok((st, body)) => println!("move failed ({st}): {body}"),
                    Err(e) => println!("move error: {e}"),
                }
            } else {
                println!("unknown zone '{zone_name}' (try: courtyard | hearth | terrace | alcove | doorway)");
            }
        } else if let Some(rest) = line.strip_prefix("/move ") {
            let nums: Vec<i32> = rest
                .split_whitespace()
                .filter_map(|t| t.parse::<i32>().ok())
                .collect();
            if nums.len() >= 2 {
                let req = serde_json::json!({
                    "position_mm": [nums[0] * 100, 8_000, nums[1] * 100]
                })
                .to_string();
                match http_json_request(addr, "POST", "/api/move", Some(&req)) {
                    Ok((200, body)) => println!("{body}"),
                    Ok((st, body)) => println!("move failed ({st}): {body}"),
                    Err(e) => println!("move error: {e}"),
                }
            } else {
                println!("usage: /move <x_dm> <z_dm>");
            }
        } else if let Some(rest) = line.strip_prefix("/point ") {
            if let Ok(oid) = rest.trim().parse::<u8>() {
                if oid < 27 {
                    let target = gallery_object_center_mm(oid);
                    let req = serde_json::json!({ "target_mm": target }).to_string();
                    match http_json_request(addr, "POST", "/api/point", Some(&req)) {
                        Ok((200, body)) => {
                            if let Ok(pt) = serde_json::from_str::<PointResponse>(&body) {
                                println!(
                                    "[tick {}] Pointed at {}",
                                    pt.tick,
                                    pt.hit.object_label.as_deref().unwrap_or("none")
                                );
                                for l in &pt.resident_los {
                                    println!(
                                        "  resident {} | sees_speaker={} sees_referent={} dual_los={}",
                                        l.resident_id,
                                        l.sees_speaker_gesture,
                                        l.sees_referent,
                                        l.dual_los_clear
                                    );
                                }
                            }
                        }
                        Ok((st, body)) => println!("point failed ({st}): {body}"),
                        Err(e) => println!("point error: {e}"),
                    }
                } else {
                    println!("artifact id must be in 0..26");
                }
            } else {
                println!("usage: /point <0..26>");
            }
        } else if let Some(rest) = line.strip_prefix("/query ") {
            let mut parts = rest.trim().splitn(2, char::is_whitespace);
            let oid_s = parts.next().unwrap_or("");
            let extra_words = parts.next().unwrap_or("").trim();
            if let Ok(oid) = oid_s.parse::<u8>() {
                if oid < 27 {
                    let target = gallery_object_center_mm(oid);
                    let text_val = if extra_words.is_empty() {
                        String::new()
                    } else {
                        format!("?{extra_words}")
                    };
                    let req = serde_json::json!({ "text": text_val, "point_target_mm": target })
                        .to_string();
                    match http_json_request(addr, "POST", "/api/talk", Some(&req)) {
                        Ok((200, body)) => {
                            if let Ok(tr) = serde_json::from_str::<TalkResponse>(&body) {
                                format_talk_response(&tr);
                            }
                        }
                        Ok((st, body)) => println!("query failed ({st}): {body}"),
                        Err(e) => println!("query error: {e}"),
                    }
                } else {
                    println!("artifact id must be in 0..26");
                }
            } else {
                println!("usage: /query <0..26> [1..3 words]");
            }
        } else if let Some(rest) = line.strip_prefix("/ask ") {
            let trimmed = rest.trim();
            let mut parts = trimmed.splitn(2, char::is_whitespace);
            let first = parts.next().unwrap_or("");
            let second = parts.next().unwrap_or("").trim();
            let req = if let Ok(oid) = first.parse::<u8>() {
                if oid < 27 {
                    let target = gallery_object_center_mm(oid);
                    let text_val = if second.is_empty() {
                        String::new()
                    } else {
                        format!("?{second}")
                    };
                    Some(
                        serde_json::json!({ "text": text_val, "point_target_mm": target })
                            .to_string(),
                    )
                } else {
                    println!("artifact id must be in 0..26");
                    None
                }
            } else if !trimmed.is_empty() {
                Some(
                    serde_json::json!({ "text": format!("?{trimmed}"), "use_last_point": true })
                        .to_string(),
                )
            } else {
                println!("usage: /ask [0..26] <1..3 words>");
                None
            };
            if let Some(req_body) = req {
                match http_json_request(addr, "POST", "/api/talk", Some(&req_body)) {
                    Ok((200, body)) => {
                        if let Ok(tr) = serde_json::from_str::<TalkResponse>(&body) {
                            format_talk_response(&tr);
                        }
                    }
                    Ok((st, body)) => println!("ask failed ({st}): {body}"),
                    Err(e) => println!("ask error: {e}"),
                }
            }
        } else if let Some(rest) = line.strip_prefix("/talk ") {
            let words_s = rest.trim();
            if words_s.is_empty() {
                println!("usage: /talk <1..3 words>");
            } else {
                let req = serde_json::json!({
                    "text": format!("?{words_s}"),
                    "use_last_point": true
                })
                .to_string();
                match http_json_request(addr, "POST", "/api/talk", Some(&req)) {
                    Ok((200, body)) => {
                        if let Ok(tr) = serde_json::from_str::<TalkResponse>(&body) {
                            format_talk_response(&tr);
                        }
                    }
                    Ok((st, body)) => println!("talk failed ({st}): {body}"),
                    Err(e) => println!("talk error: {e}"),
                }
            }
        } else if let Some(rest) = line.strip_prefix("/teach ") {
            let mut parts = rest.splitn(2, char::is_whitespace);
            let oid_s = parts.next().unwrap_or("");
            let words_s = parts.next().unwrap_or("").trim();
            if let Ok(oid) = oid_s.parse::<u8>() {
                if oid < 27 && !words_s.is_empty() {
                    let target = gallery_object_center_mm(oid);
                    let req = serde_json::json!({
                        "text": words_s,
                        "point_target_mm": target
                    })
                    .to_string();
                    match http_json_request(addr, "POST", "/api/talk", Some(&req)) {
                        Ok((200, body)) => {
                            if let Ok(tr) = serde_json::from_str::<TalkResponse>(&body) {
                                format_talk_response(&tr);
                            }
                        }
                        Ok((st, body)) => println!("teach failed ({st}): {body}"),
                        Err(e) => println!("teach error: {e}"),
                    }
                } else {
                    println!("usage: /teach <0..26> <1..3 words>");
                }
            } else {
                println!("usage: /teach <0..26> <1..3 words>");
            }
        } else if line == "/chatter" || line.starts_with("/chatter ") || line == "/listen" {
            let rounds = line
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(1);
            let req = serde_json::json!({ "rounds": rounds }).to_string();
            match http_json_request(addr, "POST", "/api/chatter", Some(&req)) {
                Ok((200, body)) => {
                    if let Ok(ch) = serde_json::from_str::<ChatterResponse>(&body) {
                        if ch.exchanges.is_empty() {
                            println!("[tick {}] No resident spoke aloud yet (teach or load checkpoints first).", ch.tick);
                        } else {
                            for ex in &ch.exchanges {
                                println!(
                                    "[tick {}] {} -> {} (dist={}mm, wall={}‰, {} uJ, heard={}): \"{}\" | reply: \"{}\"",
                                    ex.tick,
                                    ex.speaker_name,
                                    ex.listener_name,
                                    ex.distance_mm,
                                    ex.wall_transmission_permille,
                                    ex.received_energy_uj,
                                    ex.heard,
                                    ex.emitted_transcript,
                                    ex.listener_reply_transcript
                                );
                            }
                        }
                    }
                }
                Ok((st, body)) => println!("chatter failed ({st}): {body}"),
                Err(e) => println!("chatter error: {e}"),
            }
        } else if line == "/chess" || line.starts_with("/chess ") {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() == 1 || parts[1].eq_ignore_ascii_case("state") || parts[1].eq_ignore_ascii_case("show") {
                match http_json_request(addr, "GET", "/api/chess", None) {
                    Ok((200, body)) => {
                        if let Ok(st) = serde_json::from_str::<ChessStateDto>(&body) {
                            println!(
                                "[tick {}] Physical 3D Chessboard (digest={:#x}, moves={}, last={})",
                                st.tick,
                                st.board_digest,
                                st.moves_applied,
                                st.last_move_notation.as_deref().unwrap_or("none")
                            );
                            println!("{}", st.ascii_board);
                            for rv in &st.resident_views {
                                println!(
                                    "  [{}] {} | sees_board={} | in_reach={} | digest={:#x} | tray={}",
                                    rv.resident_id,
                                    rv.resident_name,
                                    rv.sees_board,
                                    rv.in_reach,
                                    rv.board_digest,
                                    rv.tray_count
                                );
                            }
                        }
                    }
                    Ok((st, body)) => println!("chess failed ({st}): {body}"),
                    Err(e) => println!("chess error: {e}"),
                }
            } else if parts[1].eq_ignore_ascii_case("move") && parts.len() >= 4 {
                let req = serde_json::json!({
                    "action": "move",
                    "from": parts[2],
                    "to": parts[3]
                })
                .to_string();
                match http_json_request(addr, "POST", "/api/chess", Some(&req)) {
                    Ok((200, body)) => {
                        if let Ok(resp) = serde_json::from_str::<ChessActionResponse>(&body) {
                            if resp.executed {
                                println!(
                                    "[tick {}] {} moved {} -> {}{} (avail={} mJ, drift={} mJ)",
                                    resp.state.tick,
                                    resp.actor,
                                    resp.from_square.as_deref().unwrap_or("?"),
                                    resp.to_square.as_deref().unwrap_or("?"),
                                    resp.captured_piece
                                        .as_deref()
                                        .map(|c| format!(" [captured {c} -> tray]"))
                                        .unwrap_or_default(),
                                    resp.state.human_energy_ledger.available_mj,
                                    resp.state.human_energy_ledger.drift_mj
                                );
                            } else {
                                println!(
                                    "[tick {}] Move {} -> {} blocked: {}",
                                    resp.state.tick,
                                    resp.from_square.as_deref().unwrap_or("?"),
                                    resp.to_square.as_deref().unwrap_or("?"),
                                    resp.reason.as_deref().unwrap_or("rejected")
                                );
                            }
                            println!("{}", resp.state.ascii_board);
                        }
                    }
                    Ok((st, body)) => println!("chess move failed ({st}): {body}"),
                    Err(e) => println!("chess move error: {e}"),
                }
            } else if parts[1].eq_ignore_ascii_case("turn") {
                let res_id = parts.get(2).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                let req = serde_json::json!({
                    "action": "turn",
                    "resident_id": res_id
                })
                .to_string();
                match http_json_request(addr, "POST", "/api/chess", Some(&req)) {
                    Ok((200, body)) => {
                        if let Ok(resp) = serde_json::from_str::<ChessActionResponse>(&body) {
                            if resp.executed {
                                println!(
                                    "[tick {}] Resident {} played {} -> {}{} (mind_work={} mJ, ZERO legality engine)",
                                    resp.state.tick,
                                    resp.actor,
                                    resp.from_square.as_deref().unwrap_or("?"),
                                    resp.to_square.as_deref().unwrap_or("?"),
                                    resp.captured_piece
                                        .as_deref()
                                        .map(|c| format!(" [captured {c} -> tray]"))
                                        .unwrap_or_default(),
                                    resp.resident_mind_energy_mj.unwrap_or(0)
                                );
                            } else {
                                println!(
                                    "[tick {}] Resident {} could not move: {}",
                                    resp.state.tick,
                                    resp.actor,
                                    resp.reason.as_deref().unwrap_or("rejected")
                                );
                            }
                            println!("{}", resp.state.ascii_board);
                        }
                    }
                    Ok((st, body)) => println!("chess turn failed ({st}): {body}"),
                    Err(e) => println!("chess turn error: {e}"),
                }
            } else if parts[1].eq_ignore_ascii_case("reset") {
                match http_json_request(addr, "POST", "/api/chess", Some(r#"{"action":"reset"}"#)) {
                    Ok((200, body)) => {
                        if let Ok(resp) = serde_json::from_str::<ChessActionResponse>(&body) {
                            if resp.executed {
                                println!("[tick {}] Physical 3D chessboard reset (32/32 on board).", resp.state.tick);
                            } else {
                                println!(
                                    "[tick {}] Chess reset blocked: {}",
                                    resp.state.tick,
                                    resp.reason.as_deref().unwrap_or("rejected")
                                );
                            }
                            println!("{}", resp.state.ascii_board);
                        }
                    }
                    Ok((st, body)) => println!("chess reset failed ({st}): {body}"),
                    Err(e) => println!("chess reset error: {e}"),
                }
            } else if parts[1].eq_ignore_ascii_case("place") && parts.len() >= 4 {
                if let Ok(pid) = parts[2].parse::<u32>() {
                    let req = serde_json::json!({
                        "action": "place_from_tray",
                        "piece_id": pid,
                        "to": parts[3]
                    })
                    .to_string();
                    match http_json_request(addr, "POST", "/api/chess", Some(&req)) {
                        Ok((200, body)) => {
                            if let Ok(resp) = serde_json::from_str::<ChessActionResponse>(&body) {
                                println!(
                                    "[tick {}] place_from_tray executed={} reason={:?}",
                                    resp.state.tick, resp.executed, resp.reason
                                );
                                println!("{}", resp.state.ascii_board);
                            }
                        }
                        Ok((st, body)) => println!("chess place failed ({st}): {body}"),
                        Err(e) => println!("chess place error: {e}"),
                    }
                } else {
                    println!("usage: /chess place <piece_id 0..31> <square>");
                }
            } else {
                println!("usage: /chess | /chess move <from> <to> | /chess turn [0|1|2] | /chess reset | /chess place <pid> <to>");
            }
        } else if line == "/library" || line == "/books" {
            match http_json_request(addr, "GET", "/api/library", None) {
                Ok((200, body)) => {
                    if let Ok(cat) = serde_json::from_str::<LibraryCatalogDto>(&body) {
                        println!(
                            "[tick {}] 3-Stage Open-License 3D Library | Stage1={} Stage2={} Stage3={} SealedZ15={} | E4 overlap={} (open_win={}, z15_win={}) | pager_ram={} B",
                            cat.tick,
                            cat.stage1_count,
                            cat.stage2_count,
                            cat.stage3_count,
                            cat.sealed_count,
                            cat.e4_receipt.intersecting_windows,
                            cat.e4_receipt.open_windows_indexed,
                            cat.e4_receipt.zone15_windows_checked,
                            cat.pager_resident_bytes
                        );
                        for v in &cat.volumes {
                            let tag = if v.sealed { "SEALED-Z15" } else { "OPEN" };
                            println!(
                                "  vol {:>4} | stage {:>2} | zone {:>2} [{:<10}] | {:<23} | {} pages | {}",
                                v.volume_id,
                                v.stage,
                                v.zone,
                                tag,
                                v.license_spdx,
                                v.page_count,
                                v.title
                            );
                        }
                    }
                }
                Ok((st, body)) => println!("library failed ({st}): {body}"),
                Err(e) => println!("library error: {e}"),
            }
        } else if line == "/rulebook" || line.starts_with("/rulebook ") || line.starts_with("/read ") {
            let parts: Vec<&str> = line.split_whitespace().collect();
            let req_opt = if line.starts_with("/rulebook") {
                let page = parts.get(1).and_then(|s| s.parse::<u16>().ok()).unwrap_or(0);
                Some(serde_json::json!({ "rulebook": true, "page": page }).to_string())
            } else if let Some(vid) = parts.get(1).and_then(|s| s.parse::<u32>().ok()) {
                let page = parts.get(2).and_then(|s| s.parse::<u16>().ok()).unwrap_or(0);
                Some(serde_json::json!({ "volume_id": vid, "page": page }).to_string())
            } else {
                println!("usage: /read <vol_id> [page] | /rulebook [page]");
                None
            };
            if let Some(req) = req_opt {
                match http_json_request(addr, "POST", "/api/library/read", Some(&req)) {
                    Ok((200, body)) => {
                        if let Ok(rd) = serde_json::from_str::<LibraryReadResponse>(&body) {
                            println!(
                                "[tick {}] Vol {} (stage {}, zone {}, {}, page {}/{}, glyph={:#x}): {}",
                                rd.tick,
                                rd.volume_id,
                                rd.stage,
                                rd.zone,
                                rd.license_spdx,
                                rd.page + 1,
                                rd.page_count,
                                rd.glyph_word,
                                rd.title
                            );
                            println!("  \"{}\"", rd.text);
                            if !rd.tokens_read_aloud.is_empty() {
                                println!("  Read aloud: {:?}", rd.tokens_read_aloud);
                            }
                            for rr in &rd.resident_reads {
                                println!(
                                    "  [{}] {} | shelf_visible={} (glyph={:#x}, zone={}) | grounded={} | heard={:?} | reply=\"{}\"",
                                    rr.resident_id,
                                    rr.resident_name,
                                    rr.shelf_visible,
                                    rr.obs_library_glyph,
                                    rr.obs_library_zone,
                                    rr.mind_draft_grounded,
                                    rr.heard_words,
                                    rr.response_transcript
                                );
                            }
                        }
                    }
                    Ok((403, body)) => println!("SEALED ZONE 15 DENIED (403): {body}"),
                    Ok((st, body)) => println!("read failed ({st}): {body}"),
                    Err(e) => println!("read error: {e}"),
                }
            }
        } else if line == "/valley" || line == "/valley state" {
            match http_json_request(addr, "GET", "/api/valley", None) {
                Ok((200, body)) => {
                    if let Ok(snap) = serde_json::from_str::<NorthlightLiveSnapshotDto>(&body) {
                        println!(
                            "[tick {}] {} | laws={}/10 (ok={}) | felled_bits={:#06x} | upstream_river={} | reaches={:?} | chunk_pager(mined={}, collapsed={}, mass_drift={})",
                            snap.tick,
                            snap.cartridge,
                            snap.conservation_laws_count,
                            snap.conservation_laws_verified,
                            snap.valley_tree_felled_bits,
                            snap.upstream_river_depth,
                            snap.river_reaches,
                            snap.chunk_pager.total_mined_voxels,
                            snap.chunk_pager.total_collapsed_voxels,
                            snap.chunk_pager.mass_conservation_drift
                        );
                        for a in &snap.agents {
                            println!(
                                "  [{}] {} @ cell({},{}) world_q8({},{}) | site={} | water={} weir={} | energy={} mJ",
                                a.resident_id,
                                a.resident_name,
                                a.cell_x,
                                a.cell_z,
                                a.world_x_q8,
                                a.world_z_q8,
                                a.site_id,
                                a.local_water,
                                a.local_weir,
                                a.self_energy_mj
                            );
                        }
                        for s in &snap.sites {
                            if s.site_felled > 0
                                || s.mine_depth > 0
                                || s.coke > 0
                                || s.iron > 0
                                || s.steel_alloy > 0
                                || s.ceramic > 0
                                || s.weir_height > 0
                                || s.temp_k > 300
                            {
                                println!(
                                    "  Site {:>2} ({},{}) | T={}K damper={} | felled={} wood={} coke={} | mine={} iron={} steel={} cer={} | weir={}",
                                    s.site_id,
                                    s.cell_x,
                                    s.cell_z,
                                    s.temp_k,
                                    s.air_damper,
                                    s.site_felled,
                                    s.wood,
                                    s.coke,
                                    s.mine_depth,
                                    s.iron,
                                    s.steel_alloy,
                                    s.ceramic,
                                    s.weir_height
                                );
                            }
                        }
                    }
                }
                Ok((st, body)) => println!("valley failed ({st}): {body}"),
                Err(e) => println!("valley error: {e}"),
            }
        } else if let Some(rest) = line.strip_prefix("/walk-valley ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if let (Some(tx), Some(tz)) = (
                parts.first().and_then(|s| s.parse::<i32>().ok()),
                parts.get(1).and_then(|s| s.parse::<i32>().ok()),
            ) {
                let res_id = parts.get(2).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                let req = serde_json::json!({
                    "action": "walk",
                    "resident_id": res_id,
                    "target_x": tx,
                    "target_z": tz
                })
                .to_string();
                match http_json_request(addr, "POST", "/api/valley", Some(&req)) {
                    Ok((200, body)) => {
                        if let Ok(resp) = serde_json::from_str::<ValleyActionResponse>(&body) {
                            println!(
                                "[tick {}] {} walked -> executed={} steps={} site={:?} reason={:?}",
                                resp.snapshot.tick,
                                resp.resident_name,
                                resp.executed,
                                resp.steps_taken,
                                resp.site_id,
                                resp.reason
                            );
                        }
                    }
                    Ok((st, body)) => println!("walk-valley failed ({st}): {body}"),
                    Err(e) => println!("walk-valley error: {e}"),
                }
            } else {
                println!("usage: /walk-valley <x 0..7> <z 0..7> [res_id]");
            }
        } else if line.starts_with("/chop ")
            || line.starts_with("/mine ")
            || line.starts_with("/stoke ")
            || line.starts_with("/kindle ")
            || line.starts_with("/kiln ")
            || line.starts_with("/smelt ")
            || line.starts_with("/carburize ")
            || line.starts_with("/fire-clay ")
            || line.starts_with("/build-weir ")
        {
            let parts: Vec<&str> = line.split_whitespace().collect();
            let raw_cmd = parts[0].trim_start_matches('/');
            let site_id = parts.get(1).and_then(|s| s.parse::<u8>().ok());
            let res_id = parts.get(2).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
            if let Some(sid) = site_id {
                let auto_stoke = matches!(
                    raw_cmd,
                    "kindle" | "kiln" | "smelt" | "carburize" | "fire-clay"
                );
                let req = serde_json::json!({
                    "action": raw_cmd,
                    "site_id": sid,
                    "resident_id": res_id,
                    "auto_stoke": auto_stoke
                })
                .to_string();
                match http_json_request(addr, "POST", "/api/valley", Some(&req)) {
                    Ok((200, body)) => {
                        if let Ok(resp) = serde_json::from_str::<ValleyActionResponse>(&body) {
                            println!(
                                "[tick {}] {} {} @ site {} | executed={} steps={} mineral={:?} felled_bits={:#06x} upstream_river={} reason={:?}",
                                resp.snapshot.tick,
                                resp.resident_name,
                                resp.action,
                                sid,
                                resp.executed,
                                resp.steps_taken,
                                resp.mined_mineral,
                                resp.snapshot.valley_tree_felled_bits,
                                resp.snapshot.upstream_river_depth,
                                resp.reason
                            );
                        }
                    }
                    Ok((st, body)) => println!("{raw_cmd} failed ({st}): {body}"),
                    Err(e) => println!("{raw_cmd} error: {e}"),
                }
            } else {
                println!("usage: /{raw_cmd} <site 0..15> [res_id]");
            }
        } else if line == "/sleep" || line.starts_with("/sleep ") {
            let parts: Vec<&str> = line.split_whitespace().collect();
            let ticks = parts.get(1).and_then(|s| s.parse::<u32>().ok()).unwrap_or(4);
            let resident_id = parts.get(2).and_then(|s| s.parse::<u32>().ok());
            let req = serde_json::json!({ "ticks": ticks, "resident_id": resident_id }).to_string();
            match http_json_request(addr, "POST", "/api/sleep", Some(&req)) {
                Ok((200, body)) => {
                    if let Ok(sr) = serde_json::from_str::<SleepResponse>(&body) {
                        for r in &sr.reports {
                            println!(
                                "[tick {}] Resident {} slept {} ticks | replayed={} | assoc={} | prototypes={}",
                                sr.tick,
                                r.resident_id,
                                r.sleep_ticks,
                                r.episodes_replayed,
                                r.associations_consolidated,
                                r.prototype_clusters
                            );
                        }
                    }
                }
                Ok((st, body)) => println!("sleep failed ({st}): {body}"),
                Err(e) => println!("sleep error: {e}"),
            }
        } else if let Some(rest) = line.strip_prefix("/scroll ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            let req = match parts.first().copied() {
                Some("read") | Some("list") => serde_json::json!({ "action": "read" }).to_string(),
                Some("write") | Some("inscribe") => {
                    let word = parts.get(1).and_then(|s| s.parse::<i32>().ok()).unwrap_or(1);
                    serde_json::json!({ "action": "inscribe", "payload": [word] }).to_string()
                }
                _ => {
                    println!("usage: /scroll read | /scroll write <i32>");
                    print!("village> ");
                    let _ = stdout.flush();
                    continue;
                }
            };
            match http_json_request(addr, "POST", "/api/scroll", Some(&req)) {
                Ok((200, body)) => println!("{body}"),
                Ok((st, body)) => println!("scroll failed ({st}): {body}"),
                Err(e) => println!("scroll error: {e}"),
            }
        } else if line == "/save" || line.starts_with("/save ") {
            let dir = line.split_whitespace().nth(1).map(|s| s.to_string());
            let req = serde_json::json!({ "dir": dir }).to_string();
            match http_json_request(addr, "POST", "/api/checkpoint/save", Some(&req)) {
                Ok((200, body)) => {
                    if let Ok(cp) = serde_json::from_str::<CheckpointResponse>(&body) {
                        println!("Saved {} checkpoints to {}:", cp.checkpoints.len(), cp.dir);
                        for c in &cp.checkpoints {
                            println!(
                                "  [{}] {} -> {} ({} bytes, hash={})",
                                c.resident_id,
                                c.resident_name,
                                c.path,
                                c.checkpoint_bytes,
                                c.state_hash_hex
                            );
                        }
                    }
                }
                Ok((st, body)) => println!("save failed ({st}): {body}"),
                Err(e) => println!("save error: {e}"),
            }
        } else if line == "/load" || line.starts_with("/load ") {
            let dir = line.split_whitespace().nth(1).map(|s| s.to_string());
            let req = serde_json::json!({ "dir": dir }).to_string();
            match http_json_request(addr, "POST", "/api/checkpoint/load", Some(&req)) {
                Ok((200, body)) => {
                    if let Ok(cp) = serde_json::from_str::<CheckpointResponse>(&body) {
                        println!("Loaded {} checkpoints from {}:", cp.checkpoints.len(), cp.dir);
                        for c in &cp.checkpoints {
                            let bl_str = format_byte_latent_summary(&c.byte_latent);
                            println!(
                                "  [{}] {} (vocab={}, turns={}, sleep={}, kbank={}, tensions={}{}, hash={})",
                                c.resident_id,
                                c.resident_name,
                                c.heard_vocab_size,
                                c.teaching_turns,
                                c.sleep_cycles,
                                c.kbank_active_concepts,
                                c.kbank_unresolved_tensions,
                                bl_str,
                                c.state_hash_hex
                            );
                        }
                    }
                }
                Ok((st, body)) => println!("load failed ({st}): {body}"),
                Err(e) => println!("load error: {e}"),
            }
        } else if line.starts_with('/') {
            println!("unknown command '{line}' (type /help)");
        } else {
            // Bare conversational input defaults strictly to non-echo query gating (`#474`):
            // NEVER echo-memorizes weights/vocab unless user explicitly calls `/teach`.
            let req = serde_json::json!({
                "text": format!("?{line}"),
                "use_last_point": true
            })
            .to_string();
            match http_json_request(addr, "POST", "/api/talk", Some(&req)) {
                Ok((200, body)) => {
                    if let Ok(tr) = serde_json::from_str::<TalkResponse>(&body) {
                        format_talk_response(&tr);
                    }
                }
                Ok((st, body)) => println!("talk failed ({st}): {body}"),
                Err(e) => println!("talk error: {e}"),
            }
        }

        print!("village> ");
        let _ = stdout.flush();
    }

    if let Some(dir) = auto_save_dir {
        let req = serde_json::json!({ "dir": dir.display().to_string() }).to_string();
        if let Ok((200, _)) = http_json_request(addr, "POST", "/api/checkpoint/save", Some(&req)) {
            println!("Auto-saved village checkpoints to {}.", dir.display());
        }
    }
}

pub fn run_dialogue_cli(args: &[String]) -> ExitCode {
    let mut bind_addr = "127.0.0.1:8787".to_string();
    let mut seed: u64 = 0xD1A1_2026;
    let mut self_check = false;
    let mut use_gpu = false;
    let mut village_mode = false;
    let mut repl_mode = false;
    let mut open_room = false;
    let mut soundproof_wall = false;
    let mut autosave = false;
    let mut scale = MindScalePreset::Default3M;
    let mut world_kind = VillageWorldKind::VillageDialogue;
    let mut checkpoint_dir: Option<PathBuf> = None;
    let mut oracle_bin: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                eprintln!(
                    "usage: wrela dialogue [--village] [--world village|northlight-living] [--bind 127.0.0.1:8787] [--seed N]\n\
                     \x20                     [--scale 3m|4m|16m|22m|500m|2b] [--checkpoint-dir DIR] [--repl] [--open]\n\
                     \x20                     [--soundproof] [--check] [--gpu] [--oracle BIN]\n\
                     Launches the live HTTP/JSON + SSE DialogueSessionServer backed by REAL COMPILED\n\
                     Wrela cartridges (Wasmtime) and genuine pure-integer AgentMindV2 residents.\n\
                     Default: single-room cartridges/showcase/DialogueFrontier.Wrela.\n\
                     --village: mounts multi-resident VillageDialogue.Wrela (or --world northlight-living\n\
                     for unified AC9 NorthlightLiving.Wrela + live ChunkPager subterranean mining)\n\
                     with 3 embodied residents (hearth_keeper, mill_observer, alcove_archivist),\n\
                     CRC32-verified .wmind checkpoint load/save, resident-to-resident acoustics,\n\
                     physical WaveScroll shelf, and optional interactive terminal --repl.\n\
                     Pass --gpu to attach isolated per-resident RealMindGpuResident VRAM slabs\n\
                     with fail-closed 0-LSB hardware certification."
                );
                return ExitCode::SUCCESS;
            }
            "--bind" => {
                i += 1;
                let Some(addr) = args.get(i) else {
                    eprintln!("error: --bind requires an address");
                    return ExitCode::from(2);
                };
                bind_addr = addr.clone();
            }
            "--seed" => {
                i += 1;
                let Some(s) = args.get(i).and_then(|v| v.parse::<u64>().ok()) else {
                    eprintln!("error: --seed requires an unsigned integer");
                    return ExitCode::from(2);
                };
                seed = s;
            }
            "--scale" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --scale requires 3m, 4m, 16m, 22m, 500m, or 2b");
                    return ExitCode::from(2);
                };
                match MindScalePreset::parse(v) {
                    Ok(p) => scale = p,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--checkpoint-dir" => {
                i += 1;
                let Some(p) = args.get(i) else {
                    eprintln!("error: --checkpoint-dir requires a directory path");
                    return ExitCode::from(2);
                };
                checkpoint_dir = Some(PathBuf::from(p));
            }
            "--oracle" => {
                i += 1;
                let Some(p) = args.get(i) else {
                    eprintln!("error: --oracle requires a path");
                    return ExitCode::from(2);
                };
                oracle_bin = Some(PathBuf::from(p));
            }
            "--village" => {
                village_mode = true;
            }
            "--world" => {
                i += 1;
                let Some(w) = args.get(i) else {
                    eprintln!("error: --world requires village or northlight-living");
                    return ExitCode::from(2);
                };
                match VillageWorldKind::parse(w) {
                    Ok(k) => {
                        world_kind = k;
                        village_mode = true;
                    }
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::from(2);
                    }
                }
            }
            "--repl" => {
                repl_mode = true;
            }
            "--open" => {
                open_room = true;
            }
            "--soundproof" => {
                soundproof_wall = true;
            }
            "--autosave" => {
                autosave = true;
            }
            "--check" => {
                self_check = true;
                bind_addr = "127.0.0.1:0".to_string();
            }
            "--gpu" => {
                use_gpu = true;
            }
            other => {
                eprintln!("error: unknown option '{other}' for wrela dialogue");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    if village_mode {
        return run_village_dialogue_cli(
            &bind_addr,
            seed,
            scale,
            world_kind,
            checkpoint_dir.or_else(|| {
                if self_check {
                    None
                } else {
                    auto_discover_village_checkpoint_dir()
                }
            }),
            oracle_bin.as_deref(),
            use_gpu,
            !open_room,
            soundproof_wall,
            autosave,
            self_check,
            repl_mode,
        );
    }

    let compiled = match compile_dialogue_frontier(oracle_bin.as_deref()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: failed to compile DialogueFrontier.Wrela: {e}");
            return ExitCode::from(1);
        }
    };

    let (server, acc, gpu_telemetry_handle, backend_label, adapter_name) = if use_gpu {
        let ctx = match GpuContext::acquire() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("error: wrela dialogue --gpu failed to acquire GPU adapter: {e}");
                return ExitCode::from(1);
            }
        };
        let engine = match MindGpuEngine::new(ctx) {
            Ok(e) => Arc::new(e),
            Err(e) => {
                eprintln!("error: wrela dialogue --gpu failed to initialize MindGpuEngine: {e}");
                return ExitCode::from(1);
            }
        };
        let resident = match DirectGpuDialogueResident::new(1, seed, engine) {
            Ok(r) => r,
            Err(e) => {
                eprintln!(
                    "error: wrela dialogue --gpu failed to upload RealMindGpuResident slabs: {e}"
                );
                return ExitCode::from(1);
            }
        };
        let acc = resident.accounting();
        let tel = resident.telemetry();
        let tel_handle = resident.telemetry_handle();
        let backend_label = format!("{}-mind-gpu", tel.adapter_backend.to_ascii_lowercase());
        let adapter_name = Some(tel.adapter_name);
        let backend = match WrelaDialogueSessionBackend::new(
            &compiled,
            WrelaDialogueConfig::default(),
            "real-mind-v2",
            resident,
        ) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("error: failed to instantiate DialogueFrontier.Wrela --gpu backend: {e}");
                return ExitCode::from(1);
            }
        };
        let server = match DialogueSessionServer::start(&bind_addr, Box::new(backend)) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: failed to start wrela dialogue --gpu server on {bind_addr}: {e}");
                return ExitCode::from(1);
            }
        };
        (server, acc, Some(tel_handle), backend_label, adapter_name)
    } else {
        let resident = RealMindDialogueResident::new(1, seed);
        let acc = resident.accounting();
        let backend = match WrelaDialogueSessionBackend::new(
            &compiled,
            WrelaDialogueConfig::default(),
            "real-mind-v2",
            resident,
        ) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("error: failed to instantiate DialogueFrontier.Wrela backend: {e}");
                return ExitCode::from(1);
            }
        };
        let server = match DialogueSessionServer::start(&bind_addr, Box::new(backend)) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: failed to start wrela dialogue server on {bind_addr}: {e}");
                return ExitCode::from(1);
            }
        };
        (server, acc, None, "cpu".to_string(), None)
    };

    if self_check {
        return run_self_check(server, acc, use_gpu, gpu_telemetry_handle);
    }

    println!(
        "{}",
        serde_json::json!({
            "service": "wrela-real-mind-dialogue",
            "physics_backend": PHYSICS_BACKEND_LABEL,
            "url": server.base_url(),
            "resident": "real-mind-v2",
            "gpu": use_gpu,
            "backend": backend_label,
            "execution_mode": if use_gpu { GPU_DIALOGUE_EXECUTION_MODE } else { "cpu" },
            "adapter": adapter_name,
            "learned_params": acc.total_learned_params,
            "resident_bytes": acc.total_resident_bytes,
            "endpoints": [
                "GET /api/health",
                "GET /api/state",
                "GET /api/events?since=0",
                "POST /api/move",
                "POST /api/look",
                "POST /api/point",
                "POST /api/talk",
                "POST /api/sleep"
            ]
        })
    );

    if repl_mode {
        run_interactive_repl(server.local_addr(), None);
        server.shutdown();
        return ExitCode::SUCCESS;
    }

    let keep_running = Arc::new(AtomicBool::new(true));
    while keep_running.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(250));
    }
    server.shutdown();
    ExitCode::SUCCESS
}

#[allow(clippy::too_many_arguments)]
fn run_village_dialogue_cli(
    bind_addr: &str,
    seed: u64,
    scale: MindScalePreset,
    world_kind: VillageWorldKind,
    checkpoint_dir: Option<PathBuf>,
    oracle_bin: Option<&Path>,
    use_gpu: bool,
    wall_present: bool,
    soundproof_wall: bool,
    autosave: bool,
    self_check: bool,
    repl_mode: bool,
) -> ExitCode {
    let compiled = match compile_village_dialogue(oracle_bin, world_kind) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: failed to compile {}: {e}", world_kind.cartridge_rel_path());
            return ExitCode::from(1);
        }
    };

    let (gpu_engine, backend_label, adapter_name) = if use_gpu {
        let ctx = match GpuContext::acquire() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("error: wrela dialogue --village --gpu failed to acquire GPU adapter: {e}");
                return ExitCode::from(1);
            }
        };
        let engine = match MindGpuEngine::new(ctx) {
            Ok(e) => Arc::new(e),
            Err(e) => {
                eprintln!(
                    "error: wrela dialogue --village --gpu failed to initialize MindGpuEngine: {e}"
                );
                return ExitCode::from(1);
            }
        };
        let label = format!(
            "{}-mind-gpu",
            engine.context().info.backend.to_ascii_lowercase()
        );
        let adapter = Some(engine.context().info.name.clone());
        (Some(engine), label, adapter)
    } else {
        (None, "cpu".to_string(), None)
    };

    let specs = default_village_resident_specs();
    let mut residents = Vec::with_capacity(specs.len());
    for (idx, spec) in specs.iter().enumerate() {
        let r_seed = seed ^ ((idx as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let ckpt_path = checkpoint_dir
            .as_ref()
            .map(|dir| dir.join(&spec.checkpoint_filename))
            .filter(|p| p.exists());
        // Load directly from WMIND01/WMIND02 when present on disk so mixed-scale checkpoint
        // directories (e.g. 541M/2.08B flagship elder + 22.57M companions) never allocate a
        // throwaway backbone before loading!
        let mut r = if let Some(path) = ckpt_path {
            match VillageMindResident::from_checkpoint_file(spec.resident_id, &spec.name, &path) {
                Ok(loaded) => loaded,
                Err(e) => {
                    eprintln!("error: failed to load checkpoint {}: {e}", path.display());
                    return ExitCode::from(1);
                }
            }
        } else {
            VillageMindResident::new(spec.resident_id, &spec.name, scale.mind_config(r_seed))
        };
        if let Some(ref engine) = gpu_engine {
            if let Err(e) = r.attach_gpu_engine(Arc::clone(engine)) {
                eprintln!(
                    "error: wrela dialogue --village --gpu failed 0-LSB certification for resident {}: {e}",
                    spec.resident_id
                );
                return ExitCode::from(1);
            }
        }
        residents.push(r);
    }
    let per_resident_params: Vec<usize> = residents
        .iter()
        .map(|r| r.accounting().total_learned_params)
        .collect();
    let total_learned_params: usize = per_resident_params.iter().sum();

    let cfg = WrelaDialogueConfig {
        wall_present,
        soundproof_wall,
        energy_override_mj: None,
    };
    let backend = match WrelaVillageSessionBackend::new(
        &compiled,
        cfg,
        residents,
        checkpoint_dir.clone(),
    ) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: failed to instantiate VillageDialogue.Wrela backend: {e}");
            return ExitCode::from(1);
        }
    };
    let summaries = backend.resident_summaries();
    let gpu_handles = backend.gpu_telemetry_handles();
    let server = match DialogueSessionServer::start(bind_addr, Box::new(backend)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to start wrela dialogue --village server on {bind_addr}: {e}");
            return ExitCode::from(1);
        }
    };

    if self_check {
        return run_village_self_check(
            server,
            per_resident_params,
            use_gpu,
            backend_label,
            scale.label(),
            checkpoint_dir,
            gpu_handles,
        );
    }

    println!(
        "{}",
        serde_json::json!({
            "service": "wrela-real-mind-village-dialogue",
            "physics_backend": VILLAGE_PHYSICS_BACKEND_LABEL,
            "cartridge": compiled.cartridge_name,
            "url": server.base_url(),
            "resident_count": summaries.len(),
            "residents": summaries,
            "scale": scale.label(),
            "gpu": use_gpu,
            "backend": backend_label,
            "execution_mode": if use_gpu { GPU_DIALOGUE_EXECUTION_MODE } else { "cpu" },
            "adapter": adapter_name,
            "learned_params_per_resident": per_resident_params.first().copied().unwrap_or(0),
            "per_resident_learned_params": per_resident_params,
            "total_learned_params": total_learned_params,
            "checkpoint_dir": checkpoint_dir.as_ref().map(|p| p.display().to_string()),
            "endpoints": [
                "GET /api/health",
                "GET /api/state",
                "GET /api/village",
                "GET /api/chess",
                "GET /api/library",
                "GET /api/valley",
                "GET /api/events?since=0",
                "POST /api/move",
                "POST /api/look",
                "POST /api/point",
                "POST /api/talk",
                "POST /api/chatter",
                "POST /api/sleep",
                "POST /api/scroll",
                "POST /api/chess",
                "POST /api/library/read",
                "POST /api/valley",
                "POST /api/checkpoint/save",
                "POST /api/checkpoint/load"
            ]
        })
    );

    if repl_mode {
        run_interactive_repl(
            server.local_addr(),
            if autosave {
                checkpoint_dir.as_deref()
            } else {
                None
            },
        );
        server.shutdown();
        return ExitCode::SUCCESS;
    }

    let keep_running = Arc::new(AtomicBool::new(true));
    while keep_running.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(250));
    }
    server.shutdown();
    ExitCode::SUCCESS
}
