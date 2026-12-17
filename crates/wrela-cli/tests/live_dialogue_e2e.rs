//! Live pure-Wrela HTTP/JSON + SSE end-to-end verification suite (`wrela dialogue`)
//! driving ONLY compiled, Lean-verified `.Wrela` cartridges through generic
//! `WrelaHost` (Wasmtime) + generic `WrelaGpuSession` (`wgpu` Metal/Vulkan WGSL):
//! - `cartridges/showcase/NorthlightLiving.Wrela` (`10/10` proved conservation laws)
//! - `cartridges/std/byte_latent_mind.Wrela` (`3/3` proved conservation laws)
//!
//! Permanent TCB-Only Rust Lock: ZERO `wrela_host::real_mind::*`, ZERO
//! `wrela_host::dialogue_channel::*`, ZERO `wrela_gpu::mind_gpu::*`, ZERO floats.

use std::path::{Path, PathBuf};

use wrela_cli::dialogue_cmd::{
    http_json_request, CompiledNorthlightBundle, NorthlightWrelaBackend,
};
use wrela_gpu::GpuContext;
use wrela_web::dialogue_server::{
    ChessActionResponse, DialogueSessionServer, NorthlightLiveSnapshotDto, SessionStateDto, SleepResponse,
    TalkResponse, ValleyActionResponse, VillageInfoDto, VisitorReplyDisposition,
};

fn oracle_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("WRELA_ORACLE") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    let local = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    if local.exists() {
        return Some(local);
    }
    None
}

#[test]
fn northlight_living_and_byte_latent_mind_http_metal_0lsb_e2e() {
    let bundle = CompiledNorthlightBundle::compile(oracle_path().as_deref())
        .expect("compile NorthlightLiving.Wrela + byte_latent_mind.Wrela");
    assert!(bundle.world.wgsl_sram_bytes <= 16_384);
    assert!(bundle.mind.wgsl_sram_bytes <= 16_384);

    let gpu_available = GpuContext::acquire().is_ok();
    let tmp_dir = std::env::temp_dir().join(format!("wrela_m19_live_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let cpu_backend = NorthlightWrelaBackend::new(&bundle, false, Some(tmp_dir.clone()))
        .expect("cpu NorthlightWrelaBackend")
        .with_soundproof_wall(true);
    let gpu_backend = NorthlightWrelaBackend::new(&bundle, gpu_available, Some(tmp_dir.clone()))
        .expect("gpu NorthlightWrelaBackend")
        .with_soundproof_wall(true);
    let ctrl_backend =
        NorthlightWrelaBackend::new(&bundle, false, None).expect("no-weir control backend");
    let adapter = gpu_backend
        .gpu_adapter_name()
        .unwrap_or("wasmtime-cpu")
        .to_string();

    let srv_cpu = DialogueSessionServer::start("127.0.0.1:0", Box::new(cpu_backend))
        .expect("start cpu server");
    let srv_gpu = DialogueSessionServer::start("127.0.0.1:0", Box::new(gpu_backend))
        .expect("start gpu server");
    let srv_ctrl = DialogueSessionServer::start("127.0.0.1:0", Box::new(ctrl_backend))
        .expect("start no-weir control server");

    let post_valley_both = |req_json: &str| -> ValleyActionResponse {
        let (sc, bc) = http_json_request(srv_cpu.local_addr(), "POST", "/api/valley", Some(req_json))
            .expect("cpu /api/valley");
        let (sg, bg) = http_json_request(srv_gpu.local_addr(), "POST", "/api/valley", Some(req_json))
            .expect("gpu /api/valley");
        assert_eq!(sc, 200, "cpu /api/valley failed: {bc}");
        assert_eq!(sg, 200, "gpu /api/valley failed: {bg}");
        let rc: ValleyActionResponse = serde_json::from_str(&bc).unwrap();
        let rg: ValleyActionResponse = serde_json::from_str(&bg).unwrap();
        assert_eq!(rg, rc, "0-LSB GPU == CPU mismatch for {req_json}");
        assert!(rg.snapshot.conservation_laws_verified);
        assert_eq!(rg.snapshot.conservation_laws_count, 10);
        assert_eq!(rg.snapshot.chunk_pager.mass_conservation_drift, 0);
        rg
    };

    // 1. Initial GET /api/valley & /api/village checks (10/10 laws, ChunkPager, zero private leaks).
    let (st0, raw0) = http_json_request(srv_gpu.local_addr(), "GET", "/api/valley", None).unwrap();
    assert_eq!(st0, 200);
    let snap0: NorthlightLiveSnapshotDto = serde_json::from_str(&raw0).unwrap();
    assert!(snap0.conservation_laws_verified);
    assert_eq!(snap0.conservation_laws_count, 10);
    assert_eq!(snap0.valley_tree_felled_bits, 0);
    assert_eq!(snap0.chunk_pager.resident_chunks, 1);
    assert_eq!(snap0.chunk_pager.mass_conservation_drift, 0);

    // 2. Negative controls: indoor chop, stone-wall collision (409), Zone 15 (403), behind-wall Alcove silence.
    let indoor = post_valley_both(r#"{"action":"chop","resident_id":0}"#);
    assert!(!indoor.executed, "indoor chop must fail closed");

    let (st_col, _) = http_json_request(
        srv_gpu.local_addr(),
        "POST",
        "/api/move",
        Some(r#"{"position_mm":[-5500,8000,0]}"#),
    )
    .unwrap();
    assert_eq!(st_col, 409, "moving into stone partition must return 409");

    for vol in [1500u32, 9600u32] {
        let req = serde_json::json!({"volume_id": vol, "page": 0}).to_string();
        let (sc, _) =
            http_json_request(srv_cpu.local_addr(), "POST", "/api/library/read", Some(&req))
                .unwrap();
        let (sg, _) =
            http_json_request(srv_gpu.local_addr(), "POST", "/api/library/read", Some(&req))
                .unwrap();
        assert_eq!(sc, 403, "Zone 15 vol {vol} must return 403 on CPU");
        assert_eq!(sg, 403, "Zone 15 vol {vol} must return 403 on GPU");
    }

    // 3. Study 3D chess (e2 -> e4) + behind-wall Alcove chess fail-closed!
    for addr in [srv_cpu.local_addr(), srv_gpu.local_addr()] {
        let (st, raw) = http_json_request(
            addr,
            "POST",
            "/api/chess",
            Some(r#"{"action":"move","from":"e2","to":"e4"}"#),
        )
        .unwrap();
        assert_eq!(st, 200);
        let ch: ChessActionResponse = serde_json::from_str(&raw).unwrap();
        assert!(ch.executed);
        assert_eq!(ch.state.pieces_closed_total, 32);
        assert_eq!(ch.state.pieces_conservation_drift, 0);
    }

    // 4. '?' sends actual sound but leaves the WMIND04 journal/slabs unchanged.
    let (_, vb_raw) = http_json_request(srv_gpu.local_addr(), "GET", "/api/village", None).unwrap();
    let vb: VillageInfoDto = serde_json::from_str(&vb_raw).unwrap();

    let (st_qc, raw_qc) = http_json_request(
        srv_cpu.local_addr(),
        "POST",
        "/api/talk",
        Some(r#"{"text":"?what is near the river"}"#),
    )
    .unwrap();
    let (st_qg, raw_qg) = http_json_request(
        srv_gpu.local_addr(),
        "POST",
        "/api/talk",
        Some(r#"{"text":"?what is near the river"}"#),
    )
    .unwrap();
    assert_eq!(st_qc, 200);
    assert_eq!(st_qg, 200);
    let tc: TalkResponse = serde_json::from_str(&raw_qc).unwrap();
    let tg: TalkResponse = serde_json::from_str(&raw_qg).unwrap();
    assert_eq!(tc, tg, "identical CPU/GPU actions and receipts");
    let utterance = "what is near the river";
    assert_eq!(tg.emitted_transcript, utterance);
    assert_eq!(tg.emitted_tokens.len(), utterance.len());
    assert_eq!(tg.speaker_energy_cost_mj, 8 * utterance.len() as u64);
    let hearth = &tg.resident_outcomes[0];
    assert_eq!(hearth.acoustic_arrival.received_transcript, utterance);
    assert_eq!(hearth.acoustic_arrival.received_tokens.len(), utterance.len());
    for pulse in &hearth.acoustic_arrival.received_tokens {
        assert!((40..=4000).contains(&pulse.received_energy_uj));
    }
    // Don't require untrained residents to invent a reply. If a reply arrives,
    // the visitor must have decoded a paid pulse for every displayed byte.
    assert!(!hearth.response_transcript.starts_with("wrela:h="), "placeholder reply");
    assert_eq!(hearth.response_tokens.len(), hearth.response_transcript.len());
    assert_eq!(
        hearth.reply_disposition,
        Some(VisitorReplyDisposition::from_decoded_pulses(hearth.response_tokens.len())),
    );
    let raw: serde_json::Value = serde_json::from_str(&raw_qg).unwrap();
    assert!(raw.get("reply_check").is_none(), "debug-only counts escaped onto HTTP");
    assert!(raw["resident_outcomes"][0].get("evaluated_drafts").is_none());

    assert!(hearth.response_energy_cost_mj >= 8 * hearth.response_tokens.len() as u64);
    let alcove = &tg.resident_outcomes[2];
    assert!(alcove.acoustic_arrival.occluded_by_wall);
    assert_eq!(alcove.acoustic_arrival.wall_transmission_permille, 0);
    assert!(alcove.acoustic_arrival.received_tokens.is_empty());
    assert!(alcove.response_transcript.is_empty());
    assert_eq!(alcove.reply_disposition, Some(VisitorReplyDisposition::NoAudibleReply));
    assert_eq!(alcove.response_energy_cost_mj, 0);

    let (_, va_raw) = http_json_request(srv_gpu.local_addr(), "GET", "/api/village", None).unwrap();
    let va: VillageInfoDto = serde_json::from_str(&va_raw).unwrap();
    assert_eq!(va.checkpoints[0].byte_latent.byte_params, 1_451_904);
    assert_eq!(
        va.checkpoints[0].byte_latent.journal_episodes,
        vb.checkpoints[0].byte_latent.journal_episodes,
        "the journal-read-only query must not add an episode"
    );
    let public: serde_json::Value = serde_json::from_str(&va_raw).unwrap();
    for metric in ["learned_params", "heard_vocab_size"] {
        assert!(public["checkpoints"][0].get(metric).is_none(), "{metric} is unmeasured");
    }
    for metric in ["last_epistemic_gap_q12", "last_drafts_used", "chunk_compression_q8"] {
        assert!(public["checkpoints"][0]["byte_latent"].get(metric).is_none(), "{metric} is unmeasured");
    }

    assert_eq!(
        va.checkpoints[0].state_hash_hex, vb.checkpoints[0].state_hash_hex,
        "read-only '?' query must leave WMIND04 state 0-LSB immutable"
    );

    // Awake talk + sleep replay the physically received bytes, never a copied reply.
    // Soundproof Alcove (2) receives no lived episodes & stays 0-LSB untouched.
    for addr in [srv_cpu.local_addr(), srv_gpu.local_addr()] {
        let (st_t, _) = http_json_request(
            addr,
            "POST",
            "/api/talk",
            Some(r#"{"text":"water flows downhill through stone channels"}"#),
        )
        .unwrap();
        assert_eq!(st_t, 200);
        let (st_s, raw_s) =
            http_json_request(addr, "POST", "/api/sleep", Some(r#"{"ticks":2}"#)).unwrap();
        assert_eq!(st_s, 200);
        let slp: SleepResponse = serde_json::from_str(&raw_s).unwrap();
        assert_eq!(slp.reports[0].episodes_replayed, 1);
        assert_eq!(slp.reports[0].associations_consolidated, 2);
        assert_eq!(slp.reports[0].trainer_batches_completed, 2);
        let public: serde_json::Value = serde_json::from_str(&raw_s).unwrap();
        assert!(public["reports"][0].get("prototype_clusters").is_none());
        let (status, raw_state) = http_json_request(addr, "GET", "/api/state", None).unwrap();
        assert_eq!(status, 200);
        let session: SessionStateDto = serde_json::from_str(&raw_state).unwrap();
        assert_eq!(session.residents[0].sleep_cycles, 1, "live state must report actual WMIND04 sleep");
        assert_eq!(session.residents[2].sleep_cycles, 0);

        assert_eq!(slp.reports[2].episodes_replayed, 0, "occluded Alcove must replay 0 episodes");
    }
    let (_, vc_post_raw) = http_json_request(srv_cpu.local_addr(), "GET", "/api/village", None).unwrap();
    let (_, vg_post_raw) = http_json_request(srv_gpu.local_addr(), "GET", "/api/village", None).unwrap();
    let vc_post: VillageInfoDto = serde_json::from_str(&vc_post_raw).unwrap();
    let vg_post: VillageInfoDto = serde_json::from_str(&vg_post_raw).unwrap();
    assert_eq!(
        vg_post.checkpoints[0].state_hash_hex, vc_post.checkpoints[0].state_hash_hex,
        "WMIND04 compiled sleep must stay 0-LSB identical GPU == Wasmtime"
    );
    assert_ne!(
        vg_post.checkpoints[0].state_hash_hex, vb.checkpoints[0].state_hash_hex,
        "open-blanket resident WMIND04 must genuinely consolidate during /api/sleep"
    );
    assert_eq!(
        vg_post.checkpoints[2].state_hash_hex, vb.checkpoints[2].state_hash_hex,
        "Stone-Wall occluded Alcove WMIND04 must remain 0-LSB untouched"
    );

    // 5. Full outdoor Fold Valley + ChunkPager causal chain (0-LSB GPU == CPU):
    let w1 = post_valley_both(r#"{"action":"walk","resident_id":0,"target_x":3,"target_z":3}"#);
    assert!(w1.executed && w1.steps_taken == 2 && w1.site_id == Some(1));
    let chop1 = post_valley_both(r#"{"action":"chop","resident_id":0,"site_id":1}"#);
    assert!(chop1.executed && (chop1.snapshot.valley_tree_felled_bits & (1 << 1)) != 0);

    let cold_kiln = post_valley_both(
        r#"{"action":"kiln","resident_id":0,"site_id":5,"auto_stoke":false}"#,
    );
    assert!(!cold_kiln.executed && cold_kiln.snapshot.coke[5] == 0);

    let mined = post_valley_both(r#"{"action":"mine","resident_id":0,"site_id":5,"count":4}"#);
    assert!(mined.executed && mined.snapshot.mine_depth[5] == 4);
    assert_eq!(mined.snapshot.chunk_pager.total_mined_voxels, 4);
    assert_eq!(mined.snapshot.chunk_pager.mass_conservation_drift, 0);

    let chop5 = post_valley_both(r#"{"action":"chop","resident_id":0,"site_id":5,"count":4}"#);
    assert!(chop5.executed && (chop5.snapshot.valley_tree_felled_bits & (1 << 5)) != 0);

    let kindled =
        post_valley_both(r#"{"action":"kindle","resident_id":0,"site_id":5,"auto_stoke":true}"#);
    assert!(kindled.executed && kindled.snapshot.sites[5].gas == 1);

    let kilned = post_valley_both(
        r#"{"action":"kiln","resident_id":0,"site_id":5,"auto_stoke":true,"count":7}"#,
    );
    assert!(kilned.executed && kilned.snapshot.coke[5] == 7);

    let smelted = post_valley_both(
        r#"{"action":"smelt","resident_id":0,"site_id":5,"auto_stoke":true,"count":2}"#,
    );
    assert!(smelted.executed && smelted.snapshot.iron[5] == 8);
    assert!(
        smelted.snapshot.site_temp_k[5] <= 1900,
        "Stefan-Boltzmann bloomery equilibrium must stay <= 1900 K, got {}",
        smelted.snapshot.site_temp_k[5]
    );

    let steel = post_valley_both(
        r#"{"action":"carburize","resident_id":0,"site_id":5,"auto_stoke":true}"#,
    );
    assert!(steel.executed && steel.snapshot.steel_alloy[5] == 1);

    let cer = post_valley_both(
        r#"{"action":"fire_clay","resident_id":0,"site_id":5,"auto_stoke":true}"#,
    );
    assert!(cer.executed && cer.snapshot.ceramic[5] == 1);

    // 6. Stone weir controlled intervention vs tick-matched no-weir twin!
    let weir = post_valley_both(r#"{"action":"build_weir","resident_id":1,"site_id":1,"count":3}"#);
    assert!(weir.executed && weir.snapshot.weir_height[1] == 3);
    for step in 0..8 {
        let tz = if step % 2 == 0 { 5 } else { 4 };
        let req = serde_json::json!({"action":"walk","resident_id":0,"target_x":3,"target_z":tz})
            .to_string();
        let _ = post_valley_both(&req);
    }
    let (_, raw_weir) = http_json_request(srv_gpu.local_addr(), "GET", "/api/valley", None).unwrap();
    let snap_weir: NorthlightLiveSnapshotDto = serde_json::from_str(&raw_weir).unwrap();

    let mut ctrl_step = 0usize;
    loop {
        let (_, raw_c) =
            http_json_request(srv_ctrl.local_addr(), "GET", "/api/valley", None).unwrap();
        let cur: NorthlightLiveSnapshotDto = serde_json::from_str(&raw_c).unwrap();
        if cur.tick >= snap_weir.tick {
            assert_eq!(cur.tick, snap_weir.tick);
            assert_eq!(cur.weir_height[1], 0);
            assert!(
                snap_weir.upstream_river_depth > cur.upstream_river_depth,
                "stone weir must raise upstream river depth ({}) above tick-matched control ({})",
                snap_weir.upstream_river_depth,
                cur.upstream_river_depth
            );
            eprintln!(
                "[M19 TCB PURE-WRELA E2E PASS] gpu={gpu_available} ({adapter}) | world_ledger_laws=10/10 | felled={:#06x} mine=4 (drift=0) iron=8 steel=1 cer=1 T={}K | upstream_river_weir={} vs no_weir={} | alcove_silent=true",
                snap_weir.valley_tree_felled_bits,
                snap_weir.site_temp_k[5],
                snap_weir.upstream_river_depth,
                cur.upstream_river_depth
            );
            break;
        }
        let tz_c = if ctrl_step % 2 == 0 { 2 } else { 1 };
        let req_c =
            serde_json::json!({"action":"walk","resident_id":0,"target_x":3,"target_z":tz_c})
                .to_string();
        let (st_c, _) =
            http_json_request(srv_ctrl.local_addr(), "POST", "/api/valley", Some(&req_c)).unwrap();
        assert_eq!(st_c, 200);
        ctrl_step += 1;
    }

    // 7. Pure binary WMIND04 checkpoint save/load + 1-bit CRC32 tamper fail-closed + SSE stream!
    let (st_sv, _) =
        http_json_request(srv_gpu.local_addr(), "POST", "/api/checkpoint/save", Some("{}")).unwrap();
    assert_eq!(st_sv, 200);
    let ckpt_path = tmp_dir.join("resident_0_hearth.wmind");
    assert_eq!(
        &std::fs::read(&ckpt_path).unwrap()[0..8],
        b"WMIND04\0",
        "saved dialogue resident checkpoint must be canonical WMIND04"
    );
    let (st_ld, _) =
        http_json_request(srv_gpu.local_addr(), "POST", "/api/checkpoint/load", Some("{}")).unwrap();
    assert_eq!(st_ld, 200);

    let mut tampered = std::fs::read(&ckpt_path).unwrap();
    let mid = tampered.len() / 2;
    tampered[mid] ^= 0x01;
    std::fs::write(&ckpt_path, &tampered).unwrap();
    let (st_bad, raw_bad) =
        http_json_request(srv_gpu.local_addr(), "POST", "/api/checkpoint/load", Some("{}")).unwrap();
    assert_eq!(st_bad, 400, "1-bit tampered WMIND04 checkpoint must fail closed: {raw_bad}");
    assert!(raw_bad.to_ascii_lowercase().contains("crc"));

    let (st_sse, sse_body) =
        http_json_request(srv_gpu.local_addr(), "GET", "/api/events?since=0", None).unwrap();
    assert_eq!(st_sse, 200);
    assert!(sse_body.contains("event: valley"));
    assert!(sse_body.contains("event: talk"));

    srv_cpu.shutdown();
    srv_gpu.shutdown();
    srv_ctrl.shutdown();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
