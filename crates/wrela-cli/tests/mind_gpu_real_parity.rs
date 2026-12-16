//! Hardware parity, cross-agent isolation, and honest Apple M4 Metal vs CPU
//! benchmarks bridging `wrela_host::real_mind::PureIntBackbone` (`DEFAULT_VERIFIED`
//! 3.25M & `SCALE_16M` 22.57M `2*E8` Sparse Top-2 MoE) onto `wrela_gpu::mind_gpu`.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use wrela_cli::mind_gpu_bridge::{
    benchmark_real_mind_moe_gpu, cpu_layer_moe_top2_ref,
    default_real_mind_study_room_with_resident, verify_layer_i8_eprop_roundtrip,
    DirectGpuDialogueResident, ExpertProjection, LiveRealMindBackend, RealMindGpuResident,
    GPU_DIALOGUE_EXECUTION_MODE,
};
use wrela_gpu::mind_gpu::{EpropUpdateConfig, MindGpuEngine, MoeTopKRoute};
use wrela_gpu::GpuContext;
use wrela_host::dialogue_channel::{
    AcousticArrival, DialogueResident, Dir3Q14, PerceivedPointing, PhonemeToken,
    PhysicalSensoryTurn, ReceivedAcousticToken, SpeakerPose, Vec3Mm, DEFAULT_TOKEN_INTENSITY_MJ,
};
use wrela_host::real_mind::backbone::{
    DetRng, MindConfig, MoeLayerDispatcher, PureIntBackbone, SENSORY_FLAT_DIM,
};
use wrela_host::real_mind::eprop_bptt::{online_eprop_utterance_step, EPropEligibility};
use wrela_host::real_mind::RealMindDialogueResident;
use wrela_web::dialogue_server::{
    DialogueSessionServer, MoveResponse, PointResponse, SessionStateDto, SleepResponse,
    TalkResponse,
};

fn make_sensory(seed: u64) -> ([i32; SENSORY_FLAT_DIM], Vec<u16>) {
    let mut rng = DetRng::new(seed);
    let mut flat = [0i32; SENSORY_FLAT_DIM];
    for v in &mut flat {
        *v = rng.next_signed(2048);
    }
    let tokens = vec![
        (1 + rng.next_usize(30)) as u16,
        (32 + rng.next_usize(30)) as u16,
        (64 + rng.next_usize(30)) as u16,
    ];
    (flat, tokens)
}

fn make_i16_vec(len: usize, seed: u64) -> Vec<i16> {
    let mut rng = DetRng::new(seed);
    (0..len).map(|_| rng.next_signed(4096) as i16).collect()
}

fn make_i32_vec(len: usize, range: i32, seed: u64) -> Vec<i32> {
    let mut rng = DetRng::new(seed);
    (0..len).map(|_| rng.next_signed(range)).collect()
}

#[test]
fn default_3m_zero_lsb_forward_live_eprop_sync_and_inplace_update_parity() {
    let Ok(ctx) = GpuContext::acquire() else {
        eprintln!("[mind_gpu_real_parity] skipping live GPU test (no adapter)");
        return;
    };
    let engine = MindGpuEngine::new(ctx).expect("MindGpuEngine init");
    assert!(engine.audit_report().zero_float_certified);
    assert!(engine.update_audit_report().zero_float_certified);
    assert!(engine.e8_audit_report().zero_float_certified);

    let cfg = MindConfig::default_verified(2026);
    let mut backbone = PureIntBackbone::new(cfg);
    let acct = backbone.accounting(cfg.mem_slots, cfg.semantic_slots);
    assert_eq!(acct.total_learned_params, 3_252_500);

    let mut resident = RealMindGpuResident::from_backbone(&engine, 1, &backbone, 4)
        .expect("upload 3.25M DEFAULT_VERIFIED backbone to GPU");
    assert_eq!(resident.total_learned_params(), 3_252_500);
    assert_eq!(resident.num_layers(), 3);

    // 1. Multi-tick 0-LSB bit-exact parity across ALL 3 layers against live `PureIntBackbone`.
    let mut last_trace = None;
    for tick in 0..4u64 {
        let (flat, tokens) = make_sensory(100 + tick);
        let trace = backbone.forward_tick_with_memory(flat, &tokens, |_| (vec![0i32; cfg.d_model], 0));
        for (l, cache) in trace.layer_caches.iter().enumerate() {
            let gpu = resident
                .forward_layer_moe_top2_gpu(
                    &engine,
                    l,
                    &cache.x_norm,
                    cache.top_experts,
                    cache.top_weights_q15,
                )
                .expect("gpu Top-2 E8 forward");
            let cpu = cpu_layer_moe_top2_ref(
                &backbone.layers[l],
                &cache.x_norm,
                cache.top_experts,
                cache.top_weights_q15,
            );
            assert_eq!(gpu.expert_hidden, cache.expert_hidden, "tick {tick} layer {l} hidden mismatch");
            assert_eq!(gpu.expert_out, cache.expert_out, "tick {tick} layer {l} out mismatch");
            assert_eq!(gpu.moe_delta, cpu.moe_delta, "tick {tick} layer {l} moe_delta mismatch");
        }
        last_trace = Some(trace);
    }

    // 2. Run a genuine live CPU E-Prop utterance update, verify GPU diverges BEFORE sync
    // (negative control against stale/vacuous pass), then sync updated experts and verify
    // 0-LSB parity is restored!
    let trace = last_trace.unwrap();
    let target_tokens = [5u16, 17u16, 42u16];
    let mut elig = EPropEligibility::new(cfg.d_model, cfg.num_layers);
    let dec = backbone.decode_utterance(
        &trace.latent_h,
        0,
        target_tokens.len(),
        Some(&target_tokens),
        None,
    );
    let (_loss, _hits, _tot, _mj) = online_eprop_utterance_step(
        &mut backbone,
        &mut elig,
        &trace,
        &dec,
        &target_tokens,
        2048,
    );

    // Sync active experts on every layer and confirm 0-LSB match after live E-Prop update.
    let mut any_expert_changed = false;
    for (l, cache) in trace.layer_caches.iter().enumerate() {
        let cpu_after = cpu_layer_moe_top2_ref(
            &backbone.layers[l],
            &cache.x_norm,
            cache.top_experts,
            cache.top_weights_q15,
        );
        let gpu_stale = resident
            .forward_layer_moe_top2_gpu(
                &engine,
                l,
                &cache.x_norm,
                cache.top_experts,
                cache.top_weights_q15,
            )
            .unwrap();
        if gpu_stale.moe_delta != cpu_after.moe_delta {
            any_expert_changed = true;
        }
        for &e in &cache.top_experts {
            resident
                .sync_expert_from_backbone(&engine, &backbone, l, e)
                .expect("sync updated expert");
        }
        let gpu_synced = resident
            .forward_layer_moe_top2_gpu(
                &engine,
                l,
                &cache.x_norm,
                cache.top_experts,
                cache.top_weights_q15,
            )
            .unwrap();
        assert_eq!(
            gpu_synced, cpu_after,
            "layer {l} post-E-Prop synced GPU output must match CPU 0-LSB"
        );
    }
    assert!(
        any_expert_changed,
        "live E-Prop utterance update should modify at least one active expert"
    );

    // 3. Direct GPU-resident in-place E-Prop outer-product update parity on BOTH Up and Down slabs!
    let route_up = MoeTopKRoute::top2(2, 200, 9, 56, 6, 8);
    let x_up = make_i16_vec(cfg.d_model, 0xAA01);
    let post_up = make_i32_vec(cfg.d_expert, 2048, 0xAA02);
    let pre_up = make_i32_vec(cfg.d_model, 2048, 0xAA03);
    let upd_up = EpropUpdateConfig {
        expert_id: 2,
        lr_scale: -25,
        pre_shift: 3,
        update_shift: 14,
        bias_shift: 6,
        update_biases: true,
    };
    let (before_up, after_up) = verify_layer_i8_eprop_roundtrip(
        &engine,
        &mut resident,
        &backbone,
        0,
        ExpertProjection::Up,
        &x_up,
        &route_up,
        &post_up,
        &pre_up,
        &upd_up,
    )
    .expect("Up slab in-place GPU E-Prop roundtrip parity");
    assert_ne!(before_up, after_up, "in-place GPU E-Prop must change Up slab output");

    let route_dn = MoeTopKRoute::top2(4, 180, 13, 76, 6, 8);
    let x_dn = make_i16_vec(cfg.d_expert, 0xBB01);
    let post_dn = make_i32_vec(cfg.d_model, 2048, 0xBB02);
    let pre_dn = make_i32_vec(cfg.d_expert, 2048, 0xBB03);
    let upd_dn = EpropUpdateConfig {
        expert_id: 13,
        lr_scale: -31,
        pre_shift: 3,
        update_shift: 14,
        bias_shift: 6,
        update_biases: true,
    };
    let (before_dn, after_dn) = verify_layer_i8_eprop_roundtrip(
        &engine,
        &mut resident,
        &backbone,
        2,
        ExpertProjection::Down,
        &x_dn,
        &route_dn,
        &post_dn,
        &pre_dn,
        &upd_dn,
    )
    .expect("Down slab in-place GPU E-Prop roundtrip parity");
    assert_ne!(before_dn, after_dn, "in-place GPU E-Prop must change Down slab output");
}

#[test]
fn scale_16m_22m_zero_lsb_forward_and_inplace_eprop_parity() {
    let Ok(ctx) = GpuContext::acquire() else {
        eprintln!("[mind_gpu_real_parity] skipping live 22.57M GPU test (no adapter)");
        return;
    };
    let engine = MindGpuEngine::new(ctx).expect("MindGpuEngine init");

    let cfg = MindConfig::scale_16m(7777);
    let mut backbone = PureIntBackbone::new(cfg);
    let acct = backbone.accounting(cfg.mem_slots, cfg.semantic_slots);
    assert_eq!(acct.total_learned_params, 22_569_956);

    let mut resident = RealMindGpuResident::from_backbone(&engine, 7, &backbone, 2)
        .expect("upload 22.57M SCALE_16M backbone to GPU");
    assert_eq!(resident.total_learned_params(), 22_569_956);
    assert_eq!(resident.num_layers(), 4);

    let (flat, tokens) = make_sensory(7777);
    let trace = backbone.forward_tick_with_memory(flat, &tokens, |_| (vec![0i32; cfg.d_model], 0));
    for (l, cache) in trace.layer_caches.iter().enumerate() {
        let gpu = resident
            .forward_layer_moe_top2_gpu(
                &engine,
                l,
                &cache.x_norm,
                cache.top_experts,
                cache.top_weights_q15,
            )
            .expect("SCALE_16M gpu Top-2 E8 forward");
        let cpu = cpu_layer_moe_top2_ref(
            &backbone.layers[l],
            &cache.x_norm,
            cache.top_experts,
            cache.top_weights_q15,
        );
        assert_eq!(gpu.expert_hidden, cache.expert_hidden, "22.57M layer {l} hidden mismatch");
        assert_eq!(gpu.expert_out, cache.expert_out, "22.57M layer {l} out mismatch");
        assert_eq!(gpu.moe_delta, cpu.moe_delta, "22.57M layer {l} moe_delta mismatch");
    }

    // Verify in-place GPU E-Prop update parity on tail expert #47 of layer 3 in SCALE_16M!
    let route = MoeTopKRoute::top2(5, 160, 47, 96, 7, 8);
    let x_up = make_i16_vec(cfg.d_model, 0xCC01);
    let post_up = make_i32_vec(cfg.d_expert, 2048, 0xCC02);
    let pre_up = make_i32_vec(cfg.d_model, 2048, 0xCC03);
    let upd_cfg = EpropUpdateConfig {
        expert_id: 47,
        lr_scale: -29,
        pre_shift: 3,
        update_shift: 14,
        bias_shift: 6,
        update_biases: true,
    };
    let (before, after) = verify_layer_i8_eprop_roundtrip(
        &engine,
        &mut resident,
        &backbone,
        3,
        ExpertProjection::Up,
        &x_up,
        &route,
        &post_up,
        &pre_up,
        &upd_cfg,
    )
    .expect("22.57M tail-expert #47 in-place GPU E-Prop roundtrip");
    assert_ne!(before, after);
}

#[test]
fn strict_cross_agent_hardware_slab_isolation_on_real_mind_backbones() {
    let Ok(ctx) = GpuContext::acquire() else {
        eprintln!("[mind_gpu_real_parity] skipping live isolation test (no adapter)");
        return;
    };
    let engine = MindGpuEngine::new(ctx).expect("MindGpuEngine init");

    let cfg_a = MindConfig::default_verified(11);
    let cfg_b = MindConfig::default_verified(22);
    let mut bb_a = PureIntBackbone::new(cfg_a);
    let mut bb_b = PureIntBackbone::new(cfg_b);

    let res_a = RealMindGpuResident::from_backbone(&engine, 101, &bb_a, 2).unwrap();
    let mut res_b = RealMindGpuResident::from_backbone(&engine, 202, &bb_b, 2).unwrap();

    let (flat, tokens) = make_sensory(999);
    let tr_a = bb_a.forward_tick_with_memory(flat, &tokens, |_| (vec![0i32; cfg_a.d_model], 0));
    let tr_b = bb_b.forward_tick_with_memory(flat, &tokens, |_| (vec![0i32; cfg_b.d_model], 0));
    let ca = &tr_a.layer_caches[1];
    let cb = &tr_b.layer_caches[1];

    let e8_a_before = res_a
        .forward_layer_moe_top2_gpu(&engine, 1, &ca.x_norm, ca.top_experts, ca.top_weights_q15)
        .unwrap();
    let e8_b_before = res_b
        .forward_layer_moe_top2_gpu(&engine, 1, &cb.x_norm, cb.top_experts, cb.top_weights_q15)
        .unwrap();

    let route = MoeTopKRoute::top2(1, 200, 7, 56, 6, 8);
    let x_i16 = make_i16_vec(cfg_a.d_model, 0xDD01);
    let i8_a_before = res_a
        .forward_i8_slab_gpu(&engine, 1, ExpertProjection::Up, &x_i16, &route)
        .unwrap();
    let i8_b_before = res_b
        .forward_i8_slab_gpu(&engine, 1, ExpertProjection::Up, &x_i16, &route)
        .unwrap();
    assert_ne!(i8_a_before, i8_b_before);

    // Mutate Agent B via BOTH in-place GPU E-Prop AND synced E8 expert mutation.
    let post = make_i32_vec(cfg_b.d_expert, 4096, 0xDD02);
    let pre = make_i32_vec(cfg_b.d_model, 4096, 0xDD03);
    let upd = EpropUpdateConfig {
        expert_id: 1,
        lr_scale: -45,
        pre_shift: 2,
        update_shift: 12,
        bias_shift: 4,
        update_biases: true,
    };
    res_b
        .apply_inplace_eprop_update_gpu(&engine, 1, ExpertProjection::Up, &post, &pre, &upd)
        .expect("mutate Agent B i8 slab");

    // Also mutate Agent B's active E8 expert and sync to Agent B's E8BlockSlab.
    let active_e = cb.top_experts[0];
    for w in &mut bb_b.layers[1].experts[active_e].w_up.master {
        *w = w.saturating_add(256).clamp(-4096, 4096);
    }
    bb_b.layers[1].experts[active_e].w_up.requantize_all();
    res_b
        .sync_expert_from_backbone(&engine, &bb_b, 1, active_e)
        .expect("sync mutated Agent B E8 expert");

    let e8_a_after = res_a
        .forward_layer_moe_top2_gpu(&engine, 1, &ca.x_norm, ca.top_experts, ca.top_weights_q15)
        .unwrap();
    let e8_b_after = res_b
        .forward_layer_moe_top2_gpu(&engine, 1, &cb.x_norm, cb.top_experts, cb.top_weights_q15)
        .unwrap();
    let i8_a_after = res_a
        .forward_i8_slab_gpu(&engine, 1, ExpertProjection::Up, &x_i16, &route)
        .unwrap();
    let i8_b_after = res_b
        .forward_i8_slab_gpu(&engine, 1, ExpertProjection::Up, &x_i16, &route)
        .unwrap();

    // Strict hardware isolation: Agent A has ZERO byte change on BOTH E8 and i8 slabs!
    assert_eq!(e8_a_after, e8_a_before, "Agent A E8 slab must remain 100% bit-identical");
    assert_eq!(i8_a_after, i8_a_before, "Agent A i8 slab must remain 100% bit-identical");
    // Positive control: Agent B strictly changed on BOTH E8 and i8 slabs!
    assert_ne!(e8_b_after.moe_delta, e8_b_before.moe_delta);
    assert_ne!(i8_b_after, i8_b_before);
    // And Agent B's updated E8 slab matches Agent B's updated CPU reference 0-LSB!
    let cpu_b_after = cpu_layer_moe_top2_ref(
        &bb_b.layers[1],
        &cb.x_norm,
        cb.top_experts,
        cb.top_weights_q15,
    );
    assert_eq!(e8_b_after, cpu_b_after);

    // Fail-closed OOB layer & expert controls.
    assert!(res_a
        .forward_layer_moe_top2_gpu(&engine, 99, &ca.x_norm, ca.top_experts, ca.top_weights_q15)
        .is_err());
    assert!(res_a
        .forward_layer_moe_top2_gpu(&engine, 0, &ca.x_norm, [99, 0], ca.top_weights_q15)
        .is_err());
}

#[test]
fn honest_m4_metal_vs_cpu_latency_3m_and_22m_single_tick_and_sleep_batch() {
    let Ok(ctx) = GpuContext::acquire() else {
        eprintln!("[mind_gpu_real_parity] skipping live latency benchmark (no adapter)");
        return;
    };
    let engine = MindGpuEngine::new(ctx).expect("MindGpuEngine init");

    for (name, cfg, max_batch, batches) in [
        ("DEFAULT_VERIFIED_3.25M", MindConfig::default_verified(42), 256usize, vec![1usize, 64, 256]),
        ("SCALE_16M_22.57M", MindConfig::scale_16m(42), 256usize, vec![1usize, 64, 256]),
    ] {
        let mut backbone = PureIntBackbone::new(cfg);
        let resident = RealMindGpuResident::from_backbone(&engine, 1, &backbone, max_batch)
            .expect("upload backbone");

        // Pre-record `max_batch` genuine `forward_tick_with_memory` layer inputs & Top-2 routes.
        let mut x_all: Vec<Vec<Vec<i32>>> = (0..cfg.num_layers).map(|_| Vec::with_capacity(max_batch)).collect();
        let mut e_all: Vec<Vec<[usize; 2]>> = (0..cfg.num_layers).map(|_| Vec::with_capacity(max_batch)).collect();
        let mut w_all: Vec<Vec<[i32; 2]>> = (0..cfg.num_layers).map(|_| Vec::with_capacity(max_batch)).collect();
        for t in 0..max_batch {
            let (flat, tokens) = make_sensory(10_000 + t as u64);
            let tr = backbone.forward_tick_with_memory(flat, &tokens, |_| (vec![0i32; cfg.d_model], 0));
            for (l, cache) in tr.layer_caches.into_iter().enumerate() {
                x_all[l].push(cache.x_norm);
                e_all[l].push(cache.top_experts);
                w_all[l].push(cache.top_weights_q15);
            }
        }

        for batch in batches {
            let x_slice: Vec<Vec<Vec<i32>>> = x_all.iter().map(|v| v[..batch].to_vec()).collect();
            let e_slice: Vec<Vec<[usize; 2]>> = e_all.iter().map(|v| v[..batch].to_vec()).collect();
            let w_slice: Vec<Vec<[i32; 2]>> = w_all.iter().map(|v| v[..batch].to_vec()).collect();
            let rep = benchmark_real_mind_moe_gpu(
                &engine,
                name,
                &backbone,
                &resident,
                &x_slice,
                &e_slice,
                &w_slice,
                5,
            )
            .expect("benchmark_real_mind_moe_gpu");
            assert!(rep.parity_zero_lsb);
            eprintln!(
                "[bridge {name} batch={batch:3} on {} ({})] params={} e8_gpu_bytes={} cpu={:.4}ms/t ({:.2}ms/batch) gpu_compute={:.4}ms/t ({:.2}ms/batch) gpu_e2e={:.4}ms/t speedup_compute={:.2}x speedup_e2e={:.2}x",
                rep.adapter_name,
                rep.adapter_backend,
                rep.total_learned_params,
                rep.e8_gpu_bytes,
                rep.cpu_moe_ms_per_tick,
                rep.cpu_moe_ms_per_tick * (batch as f64),
                rep.gpu_moe_compute_ms_per_tick,
                rep.gpu_moe_compute_ms_per_tick * (batch as f64),
                rep.gpu_moe_e2e_ms_per_tick,
                rep.speedup_compute,
                rep.speedup_e2e,
            );
        }
    }
}

fn http_json(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).expect("connect dialogue server");
    let payload = body.unwrap_or("");
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n")
    };
    stream.write_all(req.as_bytes()).expect("write HTTP request");
    let mut raw = String::new();
    stream.read_to_string(&mut raw).expect("read HTTP response");
    let (head, resp_body) = raw.split_once("\r\n\r\n").expect("valid HTTP response");
    let status: u16 = head
        .lines()
        .next()
        .unwrap_or("")
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .expect("HTTP status code");
    (status, resp_body.to_string())
}

#[test]
fn wrela_dialogue_cli_check_cpu_vs_gpu_zero_lsb_parity() {
    if GpuContext::acquire().is_err() {
        eprintln!("[mind_gpu_real_parity] skipping live CLI --gpu check (no GPU adapter)");
        return;
    }

    let bin = env!("CARGO_BIN_EXE_wrela");
    let run_cli = |args: &[&str]| -> (serde_json::Value, f64) {
        let t0 = Instant::now();
        let out = Command::new(bin)
            .args(args)
            .output()
            .expect("spawn wrela dialogue --check");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(
            out.status.success(),
            "wrela {args:?} failed: stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        let parsed: serde_json::Value =
            serde_json::from_slice(&out.stdout).expect("parse --check JSON");
        (parsed, ms)
    };

    // Warm up BOTH CPU and GPU binaries first to eliminate cold macOS dyld / shader-cache artifacts.
    let (_cpu_cold, _) = run_cli(&["dialogue", "--check", "--seed", "77"]);
    let (_gpu_cold, _) = run_cli(&["dialogue", "--check", "--gpu", "--seed", "77"]);

    // Interleaved warm measurements: GPU1 -> CPU1 -> CPU2 -> GPU2.
    let (gpu_json, gpu_ms_1) = run_cli(&["dialogue", "--check", "--gpu", "--seed", "77"]);
    let (cpu_json, cpu_ms_1) = run_cli(&["dialogue", "--check", "--seed", "77"]);
    let (cpu_json_2, cpu_ms_2) = run_cli(&["dialogue", "--check", "--seed", "77"]);
    let (gpu_json_2, gpu_ms_2) = run_cli(&["dialogue", "--check", "--gpu", "--seed", "77"]);

    assert_eq!(cpu_json["ok"], true);
    assert_eq!(cpu_json["check_passed"], true);
    assert_eq!(cpu_json["gpu"], false);
    assert_eq!(cpu_json["backend"], "cpu");
    assert_eq!(cpu_json["execution_mode"], "cpu");
    assert!(cpu_json["gpu_telemetry"].is_null());
    assert_eq!(cpu_json["learned_params"], 3_252_500);
    assert_eq!(cpu_json_2["check_summary"], cpu_json["check_summary"]);

    assert_eq!(gpu_json["ok"], true);
    assert_eq!(gpu_json["check_passed"], true);
    assert_eq!(gpu_json["gpu"], true);
    assert_eq!(gpu_json["execution_mode"], GPU_DIALOGUE_EXECUTION_MODE);
    assert!(
        gpu_json["backend"]
            .as_str()
            .map(|s| s.ends_with("-mind-gpu"))
            .unwrap_or(false),
        "unexpected GPU backend label: {}",
        gpu_json["backend"]
    );
    assert_eq!(gpu_json["learned_params"], 3_252_500);
    assert_eq!(gpu_json_2["check_summary"], gpu_json["check_summary"]);

    // Strict 0-LSB bit-exact parity across ALL deterministic CLI check summary fields!
    assert_eq!(
        gpu_json["check_summary"], cpu_json["check_summary"],
        "wrela dialogue --check --gpu must match CPU bit-for-bit"
    );
    assert_eq!(gpu_json["learned_params"], cpu_json["learned_params"]);
    assert_eq!(gpu_json["resident_bytes"], cpu_json["resident_bytes"]);
    assert_eq!(gpu_json["check_summary"]["human_energy_drift_mj"], 0);
    assert_eq!(gpu_json["check_summary"]["resident_energy_drift_mj"], 0);

    // Positive controls on GPU telemetry: honest direct execution_mode, CPU MoE skipped,
    // real hardware adapter, awake + sleep GPU dispatches, live on_expert_updated VRAM syncs,
    // zero-float shader audit, and startup 0-LSB hardware certification!
    let tel = &gpu_json["gpu_telemetry"];
    assert_eq!(tel["execution_mode"], GPU_DIALOGUE_EXECUTION_MODE);
    assert_eq!(
        tel["execution_mode"],
        "direct_native_gpu_moe_dispatch_zero_cpu_duplicate"
    );
    assert_eq!(tel["cpu_moe_skipped"], true);
    assert_eq!(tel["zero_float_certified"], true);
    assert_eq!(tel["zero_lsb_verified"], true);
    assert!(tel["e8_gpu_bytes"].as_u64().unwrap_or(0) > 0);
    assert!(tel["gpu_forward_dispatches"].as_u64().unwrap_or(0) > 0);
    assert!(tel["gpu_sleep_dispatches"].as_u64().unwrap_or(0) > 0);
    assert!(tel["gpu_sleep_cycles"].as_u64().unwrap_or(0) >= 1);
    assert!(tel["gpu_sleep_ticks_dispatched"].as_u64().unwrap_or(0) > 0);
    assert!(tel["gpu_synced_experts"].as_u64().unwrap_or(0) > 0);
    assert_eq!(tel["zero_lsb_verified_layers"].as_u64().unwrap_or(0), 3);

    // Negative control: unknown CLI flag fails closed with exit code 2.
    let bad = Command::new(bin)
        .args(["dialogue", "--bogus-gpu-flag"])
        .output()
        .expect("spawn invalid flag control");
    assert_eq!(bad.status.code(), Some(2));

    let cpu_warm_avg_ms = 0.5 * (cpu_ms_1 + cpu_ms_2);
    let gpu_warm_avg_ms = 0.5 * (gpu_ms_1 + gpu_ms_2);
    eprintln!(
        "[cli dialogue --check (warm interleaved)] adapter={} ({}) mode={} cpu_moe_skipped={} cpu_warm={:.2}ms ({:.2}/{:.2}) gpu_warm={:.2}ms ({:.2}/{:.2}) ratio_gpu_over_cpu={:.2}x fwd_dispatches={} sleep_dispatches={} sleep_ticks={} synced_experts={} e8_gpu_bytes={} zero_lsb=true",
        tel["adapter_name"].as_str().unwrap_or("?"),
        tel["adapter_backend"].as_str().unwrap_or("?"),
        tel["execution_mode"].as_str().unwrap_or("?"),
        tel["cpu_moe_skipped"],
        cpu_warm_avg_ms,
        cpu_ms_1,
        cpu_ms_2,
        gpu_warm_avg_ms,
        gpu_ms_1,
        gpu_ms_2,
        gpu_warm_avg_ms / cpu_warm_avg_ms.max(0.001),
        tel["gpu_forward_dispatches"],
        tel["gpu_sleep_dispatches"],
        tel["gpu_sleep_ticks_dispatched"],
        tel["gpu_synced_experts"],
        tel["e8_gpu_bytes"],
    );
}

#[test]
fn live_http_dialogue_talk_and_sleep_cpu_vs_gpu_zero_lsb_parity_and_timings() {
    let Ok(ctx) = GpuContext::acquire() else {
        eprintln!("[mind_gpu_real_parity] skipping live HTTP GPU parity test (no adapter)");
        return;
    };
    let engine = Arc::new(MindGpuEngine::new(ctx).expect("MindGpuEngine init"));
    let seed: u64 = 0x2026_CAFE;

    let cpu_resident = RealMindDialogueResident::new(1, seed);
    let gpu_resident =
        DirectGpuDialogueResident::new(1, seed, Arc::clone(&engine)).expect("GPU resident");
    let gpu_tel_handle = gpu_resident.telemetry_handle();
    assert_eq!(
        gpu_tel_handle.lock().unwrap().execution_mode,
        GPU_DIALOGUE_EXECUTION_MODE
    );
    assert!(gpu_tel_handle.lock().unwrap().cpu_moe_skipped);

    let cpu_server = DialogueSessionServer::start(
        "127.0.0.1:0",
        Box::new(LiveRealMindBackend::new(
            default_real_mind_study_room_with_resident(cpu_resident),
        )),
    )
    .expect("start CPU DialogueSessionServer");
    let gpu_server = DialogueSessionServer::start(
        "127.0.0.1:0",
        Box::new(LiveRealMindBackend::new(
            default_real_mind_study_room_with_resident(gpu_resident),
        )),
    )
    .expect("start GPU DialogueSessionServer");

    let cpu_addr = cpu_server.local_addr();
    let gpu_addr = gpu_server.local_addr();

    // 1. Initial GET /api/state parity + anti-telepathy surface check.
    let (st_c, body_c) = http_json(cpu_addr, "GET", "/api/state", None);
    let (st_g, body_g) = http_json(gpu_addr, "GET", "/api/state", None);
    assert_eq!(st_c, 200);
    assert_eq!(st_g, 200);
    assert!(!body_c.contains("w_lm_head"));
    assert!(!body_g.contains("w_lm_head"));
    let state_c: SessionStateDto = serde_json::from_str(&body_c).expect("CPU state");
    let state_g: SessionStateDto = serde_json::from_str(&body_g).expect("GPU state");
    assert_eq!(state_g, state_c, "initial /api/state must match bit-for-bit");

    // 2. POST /api/move parity.
    let move_req = r#"{"delta_mm":[0,0,200]}"#;
    let (st_c, body_c) = http_json(cpu_addr, "POST", "/api/move", Some(move_req));
    let (st_g, body_g) = http_json(gpu_addr, "POST", "/api/move", Some(move_req));
    assert_eq!(st_c, 200);
    assert_eq!(st_g, 200);
    let mv_c: MoveResponse = serde_json::from_str(&body_c).expect("CPU move");
    let mv_g: MoveResponse = serde_json::from_str(&body_g).expect("GPU move");
    assert_eq!(mv_g, mv_c);

    // 3. POST /api/point parity.
    let pt_req = r#"{"target_mm":[-1200,1200,2000]}"#;
    let (st_c, body_c) = http_json(cpu_addr, "POST", "/api/point", Some(pt_req));
    let (st_g, body_g) = http_json(gpu_addr, "POST", "/api/point", Some(pt_req));
    assert_eq!(st_c, 200);
    assert_eq!(st_g, 200);
    let pt_c: PointResponse = serde_json::from_str(&body_c).expect("CPU point");
    let pt_g: PointResponse = serde_json::from_str(&body_g).expect("GPU point");
    assert_eq!(pt_g, pt_c);
    assert_eq!(pt_g.hit.object_label.as_deref(), Some("basalt_stone"));

    // 4. 9 live awake ostensive /api/talk turns (3 rounds x 3 objects) -> strict 0-LSB parity!
    let teach_turns = [
        r#"{"text":"dark stone","point_target_mm":[-1200,1200,2000]}"#,
        r#"{"text":"warm amber","point_target_mm":[0,1200,2000]}"#,
        r#"{"text":"blue prism","point_target_mm":[1200,1200,2000]}"#,
    ];
    let mut cpu_talk_us = 0u64;
    let mut gpu_talk_us = 0u64;
    for round in 0..3 {
        for (idx, payload) in teach_turns.iter().enumerate() {
            let tc = Instant::now();
            let (st_c, body_c) = http_json(cpu_addr, "POST", "/api/talk", Some(payload));
            cpu_talk_us += tc.elapsed().as_micros() as u64;

            let tg = Instant::now();
            let (st_g, body_g) = http_json(gpu_addr, "POST", "/api/talk", Some(payload));
            gpu_talk_us += tg.elapsed().as_micros() as u64;

            assert_eq!(st_c, 200);
            assert_eq!(st_g, 200);
            let resp_c: TalkResponse = serde_json::from_str(&body_c).expect("CPU talk");
            let resp_g: TalkResponse = serde_json::from_str(&body_g).expect("GPU talk");
            assert_eq!(
                resp_g, resp_c,
                "live HTTP /api/talk round {round} item {idx} diverged between CPU and GPU"
            );
            assert_eq!(resp_g.speaker_energy_ledger.drift_mj, 0);
            assert_eq!(resp_g.resident_outcomes[0].resident_energy_ledger.drift_mj, 0);
        }
    }

    let tel_before_sleep = gpu_tel_handle.lock().unwrap().clone();
    // 9 awake teach turns * (2 teach ticks + 2 decode ticks) * 3 layers = 108 direct GPU dispatches!
    assert_eq!(tel_before_sleep.gpu_forward_dispatches, 108);
    assert!(tel_before_sleep.gpu_synced_experts > 0);
    assert_eq!(tel_before_sleep.gpu_sleep_dispatches, 0);
    assert_eq!(tel_before_sleep.gpu_sleep_cycles, 0);

    // 5. Live POST /api/sleep (3 epochs across 9 replay episodes -> direct GPU Sleep BPTT!).
    let sleep_req = r#"{"ticks":3}"#;
    let tc = Instant::now();
    let (st_c, body_c) = http_json(cpu_addr, "POST", "/api/sleep", Some(sleep_req));
    let cpu_sleep_us = tc.elapsed().as_micros() as u64;

    let tg = Instant::now();
    let (st_g, body_g) = http_json(gpu_addr, "POST", "/api/sleep", Some(sleep_req));
    let gpu_sleep_us = tg.elapsed().as_micros() as u64;

    assert_eq!(st_c, 200);
    assert_eq!(st_g, 200);
    let sleep_c: SleepResponse = serde_json::from_str(&body_c).expect("CPU sleep");
    let sleep_g: SleepResponse = serde_json::from_str(&body_g).expect("GPU sleep");
    assert_eq!(
        sleep_g, sleep_c,
        "live HTTP /api/sleep must match bit-for-bit between CPU and GPU"
    );
    assert!(sleep_g.reports[0].episodes_replayed > 0);

    let tel_after_sleep = gpu_tel_handle.lock().unwrap().clone();
    assert_eq!(
        tel_after_sleep.gpu_sleep_cycles, 1,
        "1 /api/sleep call must record exactly 1 direct GPU sleep cycle"
    );
    // 3 epochs * 9 episodes * 2 ticks = 54 sleep ticks * 3 layers = 162 direct GPU sleep dispatches!
    assert_eq!(
        tel_after_sleep.gpu_sleep_ticks_dispatched, 54,
        "3 epochs * 9 episodes * 2 ticks = 54 sleep ticks dispatched directly on GPU"
    );
    assert_eq!(
        tel_after_sleep.gpu_sleep_dispatches, 162,
        "54 sleep ticks * 3 layers = 162 direct GPU sleep MoE dispatches"
    );
    assert!(
        tel_after_sleep.gpu_synced_experts > tel_before_sleep.gpu_synced_experts,
        "Sleep BPTT must live-sync updated experts via on_expert_updated"
    );

    // 6. 3 held-out silent pointing /api/talk eval queries (zero weight updates!).
    let eval_queries = [
        r#"{"text":"","point_target_mm":[-1200,1200,2000]}"#,
        r#"{"text":"","point_target_mm":[0,1200,2000]}"#,
        r#"{"text":"","point_target_mm":[1200,1200,2000]}"#,
    ];
    for (idx, payload) in eval_queries.iter().enumerate() {
        let (st_c, body_c) = http_json(cpu_addr, "POST", "/api/talk", Some(payload));
        let (st_g, body_g) = http_json(gpu_addr, "POST", "/api/talk", Some(payload));
        assert_eq!(st_c, 200);
        assert_eq!(st_g, 200);
        let resp_c: TalkResponse = serde_json::from_str(&body_c).expect("CPU eval talk");
        let resp_g: TalkResponse = serde_json::from_str(&body_g).expect("GPU eval talk");
        assert_eq!(
            resp_g, resp_c,
            "silent pointing eval query {idx} diverged between CPU and GPU"
        );
        assert_eq!(resp_g.speaker_energy_ledger.drift_mj, 0);
        assert_eq!(resp_g.resident_outcomes[0].resident_energy_ledger.drift_mj, 0);
    }

    // Negative control on eval: silent pointing queries must NOT sync any weights (`gpu_synced_experts`
    // unchanged) while executing live direct GPU forward passes (`gpu_forward_dispatches` +18)!
    let tel_final = gpu_tel_handle.lock().unwrap().clone();
    assert_eq!(
        tel_final.gpu_synced_experts, tel_after_sleep.gpu_synced_experts,
        "silent eval queries must perform zero weight mutations"
    );
    assert_eq!(
        tel_final.gpu_forward_dispatches,
        tel_after_sleep.gpu_forward_dispatches + 18,
        "3 silent eval queries x 2 ticks x 3 layers = +18 direct GPU forward dispatches"
    );
    assert!(tel_final.cpu_moe_skipped);
    assert!(tel_final.zero_float_certified);
    assert!(tel_final.zero_lsb_verified);

    // 7. Final GET /api/state bit-exact parity across CPU & GPU servers!
    let (st_c, body_c) = http_json(cpu_addr, "GET", "/api/state", None);
    let (st_g, body_g) = http_json(gpu_addr, "GET", "/api/state", None);
    assert_eq!(st_c, 200);
    assert_eq!(st_g, 200);
    let final_c: SessionStateDto = serde_json::from_str(&body_c).expect("CPU final state");
    let final_g: SessionStateDto = serde_json::from_str(&body_g).expect("GPU final state");
    assert_eq!(final_g, final_c, "final /api/state must match bit-for-bit");

    cpu_server.shutdown();
    gpu_server.shutdown();

    eprintln!(
        "[live HTTP dialogue CPU vs DIRECT GPU on {} ({})] mode={} cpu_moe_skipped={} 9x/api/talk: cpu={:.2}ms ({:.2}ms/turn) gpu={:.2}ms ({:.2}ms/turn) | /api/sleep(3 epochs, 54 ticks): cpu={:.2}ms gpu={:.2}ms | gpu_fwd_e2e={:.2}ms gpu_sleep_e2e={:.2}ms | fwd_dispatches={} sleep_dispatches={} synced_experts={} zero_lsb=true",
        tel_final.adapter_name,
        tel_final.adapter_backend,
        tel_final.execution_mode,
        tel_final.cpu_moe_skipped,
        cpu_talk_us as f64 / 1000.0,
        cpu_talk_us as f64 / 9000.0,
        gpu_talk_us as f64 / 1000.0,
        gpu_talk_us as f64 / 9000.0,
        cpu_sleep_us as f64 / 1000.0,
        gpu_sleep_us as f64 / 1000.0,
        tel_final.gpu_forward_e2e_us as f64 / 1000.0,
        tel_final.gpu_sleep_e2e_us as f64 / 1000.0,
        tel_final.gpu_forward_dispatches,
        tel_final.gpu_sleep_dispatches,
        tel_final.gpu_synced_experts,
    );
}

#[test]
fn direct_gpu_moe_dispatcher_zero_lsb_and_1lsb_vram_tamper_proves_zero_cpu_duplicate() {
    let Ok(ctx) = GpuContext::acquire() else {
        eprintln!("[mind_gpu_real_parity] skipping direct GPU tamper control (no adapter)");
        return;
    };
    let engine = Arc::new(MindGpuEngine::new(ctx).expect("MindGpuEngine init"));

    let self_pose = SpeakerPose {
        position_mm: Vec3Mm::new(1800, 1600, 400),
        look_dir: Dir3Q14::from_delta(-1, 0, 1).unwrap(),
    };
    let basalt_pointing = PerceivedPointing {
        target_relative_mm: Vec3Mm::new(-3000, -400, 1600),
        speaker_to_target_mm: 3400,
        target_signature: [960, 140, 140, 950, 140, 160, 960, 120],
    };
    let make_turn = |heard: Vec<ReceivedAcousticToken>| PhysicalSensoryTurn {
        tick: 1,
        self_pose,
        self_available_mj: 100_000,
        acoustic_arrival: AcousticArrival {
            distance_mm: 2400,
            inv_square_gain_q16: 16384,
            wall_transmission_permille: 1000,
            occluded_by_wall: false,
            out_of_range: false,
            received_tokens: heard,
        },
        perceived_pointing: Some(basalt_pointing.clone()),
        visible_objects: Vec::new(),
    };
    let teach_turn = make_turn(vec![
        ReceivedAcousticToken {
            token: PhonemeToken::from_symbol("dark", DEFAULT_TOKEN_INTENSITY_MJ, 0),
            received_energy_uj: 5000,
            snr_q12: 4096,
        },
        ReceivedAcousticToken {
            token: PhonemeToken::from_symbol("stone", DEFAULT_TOKEN_INTENSITY_MJ, 0),
            received_energy_uj: 5000,
            snr_q12: 4096,
        },
    ]);
    let silent_eval_turn = make_turn(Vec::new());

    // ------------------------------------------------------------------------
    // 1. Direct `MoeLayerDispatcher` on `RealMindGpuResident` (including `dispatch_moe_batch`)
    //    vs CPU default: exact 0-LSB parity on `latent_h`, `state_hash()`, awake E-Prop, & sleep!
    // ------------------------------------------------------------------------
    let seed = 0xBAD5_EED1u64;
    let mut cpu_ref = RealMindDialogueResident::new(1, seed);
    let mut gpu_direct =
        DirectGpuDialogueResident::new(1, seed, Arc::clone(&engine)).expect("direct GPU resident");
    assert!(gpu_direct.inner().has_moe_dispatcher());

    let cpu_r1 = cpu_ref.observe_and_respond(&teach_turn);
    let gpu_r1 = gpu_direct.observe_and_respond(&teach_turn);
    assert_eq!(gpu_r1, cpu_r1, "direct GPU teach response must match CPU 0-LSB");
    assert_eq!(
        gpu_direct.inner().mind.backbone.state_hash(),
        cpu_ref.mind.backbone.state_hash(),
        "direct GPU backbone state_hash must match CPU 0-LSB after awake E-Prop"
    );

    let cpu_slp = cpu_ref.sleep_consolidate(2);
    let gpu_slp = gpu_direct.sleep_consolidate(2);
    assert_eq!(gpu_slp, cpu_slp, "direct GPU sleep report must match CPU 0-LSB");
    assert_eq!(
        gpu_direct.inner().mind.backbone.state_hash(),
        cpu_ref.mind.backbone.state_hash(),
        "direct GPU backbone state_hash must match CPU 0-LSB after Sleep BPTT"
    );

    // Exhaustive all-layer all-expert VRAM coherence audit after live awake + sleep!
    assert_eq!(
        gpu_direct
            .verify_vram_coherence_against_cpu()
            .expect("live VRAM must stay 0-LSB coherent with CPU after E-Prop + Sleep BPTT"),
        3
    );

    // Verify `MoeLayerDispatcher::dispatch_moe_batch` directly on `RealMindGpuResident`.
    {
        let mut batch_disp = RealMindGpuResident::from_backbone_shared(
            Arc::clone(&engine),
            9,
            &cpu_ref.mind.backbone,
            8,
        )
        .expect("shared GPU dispatcher");
        let cfg = cpu_ref.mind.backbone.cfg;
        let x_norms: Vec<Vec<i32>> = (0..4)
            .map(|i| make_i32_vec(cfg.d_model, 2048, 0x7700 + i))
            .collect();
        let top_e = [[0, 3], [2, 5], [7, 11], [14, 15]];
        let top_w = [[20000, 12768], [18000, 14768], [24000, 8768], [16384, 16384]];
        let gpu_batch = batch_disp.dispatch_moe_batch(0, &x_norms, &top_e, &top_w);
        for t in 0..4 {
            let cpu_ref_out =
                cpu_layer_moe_top2_ref(&cpu_ref.mind.backbone.layers[0], &x_norms[t], top_e[t], top_w[t]);
            assert_eq!(
                gpu_batch[t], cpu_ref_out.moe_delta,
                "MoeLayerDispatcher::dispatch_moe_batch tick {t} must match CPU 0-LSB"
            );
        }
    }

    // ------------------------------------------------------------------------
    // 2. DECISIVE NEGATIVE CONTROL — 1-LSB Hardware GPU VRAM Tamper (CPU weights UNTOUCHED!):
    //    Tamper `b_down[0] += 1` ONLY inside GPU VRAM (`e8_down.biases_buf`), leaving CPU
    //    `backbone.layers[0].experts` 100% identical to `cpu_bb`. If CPU MoE were still running
    //    (shadow mode), `latent_h` and `state_hash()` would be unchanged! Because direct GPU
    //    dispatch skips the CPU MoE loop completely, `latent_h` and `state_hash()` MUST diverge!
    // ------------------------------------------------------------------------
    let cfg = MindConfig::default_verified(0xDEAD_15B1);
    let mut cpu_bb = PureIntBackbone::new(cfg);
    let mut gpu_bb = PureIntBackbone::new(cfg);
    assert_eq!(cpu_bb.state_hash(), gpu_bb.state_hash());

    let mut clean_gpu = RealMindGpuResident::from_backbone_shared(
        Arc::clone(&engine),
        21,
        &gpu_bb,
        4,
    )
    .expect("clean GPU dispatcher");
    let mut tampered_gpu = RealMindGpuResident::from_backbone_shared(
        Arc::clone(&engine),
        22,
        &gpu_bb,
        4,
    )
    .expect("tampered GPU dispatcher");

    // Mutate ONLY GPU VRAM on `tampered_gpu` by EXACT 1 LSB (`b_down[0] += 1`) across layer 0;
    // `gpu_bb` CPU weights stay 100% IDENTICAL to `cpu_bb`!
    for ex_idx in 0..gpu_bb.layers[0].num_experts {
        let mut ex_copy = gpu_bb.layers[0].experts[ex_idx].clone();
        ex_copy.b_down[0] = ex_copy.b_down[0].saturating_add(1);
        tampered_gpu
            .sync_e8_expert_direct(&engine, 0, ex_idx, &ex_copy)
            .expect("write 1-LSB tampered bias into GPU VRAM");
    }

    let (flat, toks) = make_sensory(0xC0DE_15B1);
    let mut gpu_bb_clean = gpu_bb.clone();
    let tr_cpu = cpu_bb.forward_tick_with_memory(flat, &toks, |_| (vec![0i32; cfg.d_model], 0));
    let tr_gpu_clean = gpu_bb_clean.forward_tick_with_memory_and_dispatcher(
        flat,
        &toks,
        |_| (vec![0i32; cfg.d_model], 0),
        Some(&mut clean_gpu),
    );
    let tr_gpu_tampered = gpu_bb.forward_tick_with_memory_and_dispatcher(
        flat,
        &toks,
        |_| (vec![0i32; cfg.d_model], 0),
        Some(&mut tampered_gpu),
    );

    assert_eq!(
        tr_gpu_clean.latent_h, tr_cpu.latent_h,
        "untampered direct GPU dispatch must match CPU 0-LSB"
    );
    assert_eq!(gpu_bb_clean.state_hash(), cpu_bb.state_hash());
    assert_ne!(
        tr_gpu_tampered.latent_h, tr_cpu.latent_h,
        "1-LSB tamper strictly inside GPU VRAM MUST alter live latent_h (proving zero duplicate CPU MoE!)"
    );
    assert_ne!(
        gpu_bb.state_hash(),
        cpu_bb.state_hash(),
        "1-LSB GPU VRAM tamper MUST alter live recurrent state_hash()"
    );

    // ------------------------------------------------------------------------
    // 3. Fail-Closed VRAM Coherence Audit + `on_expert_updated` Restore Positive Control:
    //    Mutate CPU `backbone.layers[0].experts` by exact 1-LSB (`b_down[0] += 1`) WITHOUT
    //    calling `on_expert_updated` -> `verify_vram_coherence_against_cpu()` MUST fail closed
    //    and flip `zero_lsb_verified == false`; calling `sync_expert_to_vram` restores 0-LSB!
    // ------------------------------------------------------------------------
    let mut bad_resident =
        DirectGpuDialogueResident::new(1, seed, Arc::clone(&engine)).expect("GPU resident");
    let bad_tel = bad_resident.telemetry_handle();
    let _ = bad_resident.observe_and_respond(&teach_turn);
    assert!(bad_tel.lock().unwrap().zero_lsb_verified);

    for ex in &mut bad_resident.inner_mut().mind.backbone.layers[0].experts {
        ex.b_down[0] = ex.b_down[0].saturating_add(1);
    }
    let audit_err = bad_resident.verify_vram_coherence_against_cpu();
    assert!(
        audit_err.is_err(),
        "verify_vram_coherence_against_cpu MUST fail closed on 1-LSB unsynced slab mismatch"
    );
    assert!(
        !bad_tel.lock().unwrap().zero_lsb_verified,
        "telemetry.zero_lsb_verified MUST flip to false upon 1-LSB mismatch"
    );

    // Matched positive control: stream all 16 mutated layer-0 experts via `on_expert_updated`
    // (`sync_expert_to_vram`) and confirm 0-LSB coherence + eval pass!
    let synced_before = bad_tel.lock().unwrap().gpu_synced_experts;
    let num_ex = bad_resident.inner().mind.backbone.layers[0].num_experts;
    for ex_idx in 0..num_ex {
        bad_resident
            .sync_expert_to_vram(0, ex_idx)
            .expect("sync 1-LSB mutated expert via on_expert_updated");
    }
    assert_eq!(
        bad_tel.lock().unwrap().gpu_synced_experts,
        synced_before + num_ex as u64,
        "all 16 mutated layer-0 experts must sync via on_expert_updated"
    );
    assert_eq!(
        bad_resident
            .verify_vram_coherence_against_cpu()
            .expect("synced resident must pass 0-LSB coherence audit"),
        3
    );
    let _ = bad_resident.observe_and_respond(&silent_eval_turn);
    assert!(
        bad_tel.lock().unwrap().zero_lsb_verified,
        "synced resident must keep zero_lsb_verified == true"
    );
}
