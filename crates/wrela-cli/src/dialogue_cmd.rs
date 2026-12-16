//! Live `wrela dialogue [--bind ADDR] [--seed N] [--check] [--gpu] [--oracle BIN]` CLI
//! subcommand mounting `wrela_web::dialogue_server::DialogueSessionServer` directly on
//! **REAL COMPILED `cartridges/showcase/DialogueFrontier.Wrela` (Wasmtime)** (`WrelaDialogueSessionBackend`,
//! Rule #214) paired with the genuine 3.25M-parameter pure-integer `RealMindDialogueResident`
//! (`AgentMindV2`), optionally backed by direct native hardware GPU `2*E8` MoE dispatch
//! (`DirectGpuDialogueResident` / `RealMindGpuResident` via `MoeLayerDispatcher` /
//! `wrela_gpu::mind_gpu`) skipping the CPU `2*E8` expert loop completely.

use std::io::{Read, Write};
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
    gallery_object_center_mm, CompiledDialogueFrontier, WrelaDialogueConfig,
    WrelaDialogueSessionBackend,
};
use wrela_gpu::mind_gpu::MindGpuEngine;
use wrela_gpu::GpuContext;
use wrela_host::real_mind::backbone::MindAccounting;
use wrela_host::real_mind::RealMindDialogueResident;
use wrela_tune::oracle::OracleClient;
use wrela_web::dialogue_server::{DialogueSessionServer, SleepResponse, TalkResponse};

const PHYSICS_BACKEND_LABEL: &str = "compiled_wrela_dialogue_frontier";

fn resolve_dialogue_cartridge() -> PathBuf {
    let rel = PathBuf::from("cartridges/showcase/DialogueFrontier.Wrela");
    if rel.exists() {
        return rel;
    }
    let up = PathBuf::from("../../cartridges/showcase/DialogueFrontier.Wrela");
    if up.exists() {
        return up;
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cartridges/showcase/DialogueFrontier.Wrela")
}

fn compile_dialogue_frontier(oracle_bin: Option<&Path>) -> Result<CompiledDialogueFrontier, String> {
    let default_oracle =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    let client = if let Some(explicit) = oracle_bin {
        OracleClient::discover(Some(explicit))
    } else {
        OracleClient::discover(None).or_else(|_| OracleClient::discover(Some(&default_oracle)))
    }
    .map_err(|e| format!("discover wrela-oracle: {e}"))?;
    let mut worker = client
        .spawn_worker()
        .map_err(|e| format!("spawn wrela-oracle worker: {e}"))?;
    let path = resolve_dialogue_cartridge();
    CompiledDialogueFrontier::compile(&mut worker, &path)
}

fn http_json_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<(u16, String), String> {
    let mut stream =
        TcpStream::connect(addr).map_err(|e| format!("connect {addr} failed: {e}"))?;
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

pub fn run_dialogue_cli(args: &[String]) -> ExitCode {
    let mut bind_addr = "127.0.0.1:8787".to_string();
    let mut seed: u64 = 0xD1A1_2026;
    let mut self_check = false;
    let mut use_gpu = false;
    let mut oracle_bin: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                eprintln!(
                    "usage: wrela dialogue [--bind 127.0.0.1:8787] [--seed N] [--check] [--gpu] [--oracle BIN]\n\
                     Launches the live HTTP/JSON + SSE DialogueSessionServer backed by REAL COMPILED\n\
                     cartridges/showcase/DialogueFrontier.Wrela (Wasmtime) and the 3.25M-parameter\n\
                     pure-integer RealMindDialogueResident (AgentMindV2).\n\
                     Pass --gpu to attach RealMindGpuResident directly via MoeLayerDispatcher\n\
                     (wrela_gpu::mind_gpu) so Top-2 2*E8 MoE matvecs run natively on GPU\n\
                     with zero duplicate CPU execution, live on_expert_updated VRAM sync,\n\
                     and fail-closed startup 0-LSB hardware certification."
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
            "--oracle" => {
                i += 1;
                let Some(p) = args.get(i) else {
                    eprintln!("error: --oracle requires a path");
                    return ExitCode::from(2);
                };
                oracle_bin = Some(PathBuf::from(p));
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

    let keep_running = Arc::new(AtomicBool::new(true));
    while keep_running.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(250));
    }
    server.shutdown();
    ExitCode::SUCCESS
}
