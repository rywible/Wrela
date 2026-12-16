//! Hardware parity, cross-agent isolation, and honest Apple M4 Metal vs CPU
//! benchmarks bridging `wrela_host::real_mind::PureIntBackbone` (`DEFAULT_VERIFIED`
//! 3.25M & `SCALE_16M` 22.57M `2*E8` Sparse Top-2 MoE) onto `wrela_gpu::mind_gpu`.

use wrela_cli::mind_gpu_bridge::{
    benchmark_real_mind_moe_gpu, cpu_layer_moe_top2_ref, verify_layer_i8_eprop_roundtrip,
    ExpertProjection, RealMindGpuResident,
};
use wrela_gpu::mind_gpu::{EpropUpdateConfig, MindGpuEngine, MoeTopKRoute};
use wrela_gpu::GpuContext;
use wrela_host::real_mind::backbone::{DetRng, MindConfig, PureIntBackbone, SENSORY_FLAT_DIM};
use wrela_host::real_mind::eprop_bptt::{online_eprop_utterance_step, EPropEligibility};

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
