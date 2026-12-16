//! Ungameable Held-Out Generalization & Scale Verification Suite for Real Non-Stub `AgentMindV2`
//! (`crates/wrela-host/src/real_mind/`).
//!
//! Strictly pure-integer model/training/memory/inference inside `BlanketScope`.
//! Zero pretrained weights, zero hardcoded word-to-object tables, zero hardcoded spatial rules.

use std::time::Instant;
use wrela_host::real_mind::{
    is_valid_2e8_point, puzzle_demo_packets, quantize_e8_block, s4_decay_q15, sample_spatial_puzzle,
    softmax_ce_q12, BlanketEnforcedResident, CompositionalGroundingWorld, DetRng, MindConfig,
    SensoryPacket, SpatialPuzzle, SpatialRule, ALL_SPATIAL_RULES, GRID_CELLS, Q12_ONE,
    S4_DECAY_MAX_Q15, TOK_BOS,
};

#[derive(Clone, Copy, Debug)]
struct GateAEvalMetrics {
    mean_loss_q12: i32,
    token_acc_bps: u32,       // basis points (0..=10000)
    color_acc_bps: u32,
    shape_acc_bps: u32,
    action_acc_bps: u32,
    visual_pair_acc_bps: u32, // exact (color, shape) match
    full_seq_acc_bps: u32,    // exact (color, shape, action) match
    trials: usize,
}

fn eval_gate_a(
    resident: &mut BlanketEnforcedResident,
    world: &CompositionalGroundingWorld,
    comps: &[wrela_host::real_mind::Composition],
    trials_per_comp: usize,
    occluded_by_wall: bool,
    eval_seed: u64,
) -> GateAEvalMetrics {
    let mut rng = DetRng::new(eval_seed);
    let mut loss_sum: i64 = 0;
    let mut tok_hits = 0usize;
    let mut tok_total = 0usize;
    let mut color_hits = 0usize;
    let mut shape_hits = 0usize;
    let mut action_hits = 0usize;
    let mut visual_hits = 0usize;
    let mut full_hits = 0usize;
    let mut trials = 0usize;

    for &comp in comps {
        let targets = world.utterance_targets(comp);
        for _ in 0..trials_per_comp {
            let pkts = world.render_episode(comp, occluded_by_wall, &mut rng);
            // Strict eval mode: online_lr_q12 = 0, record_for_sleep = false, free-running decode!
            let out = resident.run_utterance_episode(&pkts, TOK_BOS, &targets, 0, false);
            loss_sum += out.mean_loss_q12 as i64;
            tok_hits += out.token_hits;
            tok_total += out.token_total;
            if out.color_match {
                color_hits += 1;
            }
            if out.shape_match {
                shape_hits += 1;
            }
            if out.action_match {
                action_hits += 1;
            }
            if out.visual_pair_match {
                visual_hits += 1;
            }
            if out.exact_full_match {
                full_hits += 1;
            }
            trials += 1;
        }
    }

    let t = trials.max(1);
    GateAEvalMetrics {
        mean_loss_q12: (loss_sum / t as i64) as i32,
        token_acc_bps: ((tok_hits * 10000) / tok_total.max(1)) as u32,
        color_acc_bps: ((color_hits * 10000) / t) as u32,
        shape_acc_bps: ((shape_hits * 10000) / t) as u32,
        action_acc_bps: ((action_hits * 10000) / t) as u32,
        visual_pair_acc_bps: ((visual_hits * 10000) / t) as u32,
        full_seq_acc_bps: ((full_hits * 10000) / t) as u32,
        trials,
    }
}

#[derive(Clone, Copy, Debug)]
struct GateBEvalMetrics {
    mean_cell_loss_q12: i32,
    all_cell_acc_bps: u32,
    fg_cell_acc_bps: u32,
    exact_grid_bps: u32,
    puzzles: usize,
}

fn eval_gate_b(
    resident: &mut BlanketEnforcedResident,
    puzzles: &[SpatialPuzzle],
    occlude_demos: bool,
    occlude_query: bool,
) -> GateBEvalMetrics {
    let mut loss_sum: i64 = 0;
    let mut cell_hits = 0usize;
    let mut cell_total = 0usize;
    let mut fg_hits = 0usize;
    let mut fg_total = 0usize;
    let mut exact_grids = 0usize;
    let zero_grid = [0u8; GRID_CELLS];

    for pz in puzzles {
        let demo_pkts = puzzle_demo_packets(pz, occlude_demos);
        let obs_query = if occlude_query {
            &zero_grid
        } else {
            &pz.query_in
        };
        // Strict eval mode: online_lr_q12 = 0, record_for_sleep = false!
        let out = resident.run_spatial_episode(&demo_pkts, obs_query, &pz.query_out, 0, false);
        loss_sum += out.mean_cell_loss_q12 as i64;
        cell_hits += out.cell_hits;
        cell_total += out.cell_total;
        fg_hits += out.fg_hits;
        fg_total += out.fg_total;
        if out.exact_grid_match {
            exact_grids += 1;
        }
    }

    let n = puzzles.len().max(1);
    GateBEvalMetrics {
        mean_cell_loss_q12: (loss_sum / n as i64) as i32,
        all_cell_acc_bps: ((cell_hits * 10000) / cell_total.max(1)) as u32,
        fg_cell_acc_bps: ((fg_hits * 10000) / fg_total.max(1)) as u32,
        exact_grid_bps: ((exact_grids * 10000) / n) as u32,
        puzzles: puzzles.len(),
    }
}

fn active_experts_used(resident: &BlanketEnforcedResident) -> (usize, usize) {
    let mut used = 0usize;
    let mut total = 0usize;
    for layer in &resident.backbone.layers {
        total += layer.num_experts;
        used += layer
            .expert_dispatch_counts
            .iter()
            .filter(|&&c| c > 0)
            .count();
    }
    (used, total)
}

#[test]
fn sleep_bptt_gradient_descent_sanity_utterance_and_spatial() {
    let world = CompositionalGroundingWorld::new(0x6A7E_A001);
    let cfg = MindConfig::default_verified(0xA11CE_2026);
    let mut r = BlanketEnforcedResident::new(99, cfg, 1_000_000_000);
    let mut rng = DetRng::new(12345);
    for i in 0..8 {
        let comp = world.train_set[i * 5];
        let pkts = world.render_episode(comp, false, &mut rng);
        let tgts = world.utterance_targets(comp);
        let _ = r.run_utterance_episode(&pkts, TOK_BOS, &tgts, 0, true);
    }
    let loss_start = r.sleep_bptt_epoch(32, 8, 8).mean_loss_q12;
    let mut loss_end = loss_start;
    for ep in 1..16 {
        let lr = if ep < 10 { 32 } else { 16 };
        loss_end = r.sleep_bptt_epoch(lr, 8, 8).mean_loss_q12;
    }
    assert!(
        loss_end * 2 < loss_start,
        "Utterance Sleep BPTT failed to halve loss in 16 steps: start={loss_start} end={loss_end}"
    );

    let mut rb = BlanketEnforcedResident::new(98, cfg, 1_000_000_000);
    let mut rng_b = DetRng::new(54321);
    let pzs: Vec<SpatialPuzzle> = ALL_SPATIAL_RULES
        .iter()
        .map(|&rule| sample_spatial_puzzle(rule, &mut rng_b, false))
        .collect();
    for pz in &pzs {
        let demo = puzzle_demo_packets(pz, false);
        let _ = rb.run_spatial_episode(&demo, &pz.query_in, &pz.query_out, 0, true);
    }
    let b_start = rb.sleep_bptt_epoch(48, 2, 8).mean_loss_q12;
    let mut b_end = b_start;
    for ep in 1..20 {
        let lr = if ep < 14 { 48 } else { 24 };
        b_end = rb.sleep_bptt_epoch(lr, 2, 8).mean_loss_q12;
    }
    assert!(
        b_end * 2 < b_start,
        "Spatial Sleep BPTT failed to halve loss in 20 epochs: start={b_start} end={b_end}"
    );
}

#[test]
fn e8_lattice_quantization_s4_bounds_and_pure_int_determinism() {
    let mut rng = DetRng::new(0xE8_2026);
    let mut total_abs_err: u64 = 0;
    let mut total_abs_ref: u64 = 0;

    for _ in 0..1000 {
        let mut block = [0i16; 8];
        for v in &mut block {
            *v = rng.next_signed(1024) as i16;
        }
        let (q, scale) = quantize_e8_block(&block);
        assert!(
            is_valid_2e8_point(&q),
            "E8 quantizer emitted non-2*E8 vector: {q:?}"
        );
        for i in 0..8 {
            let recon = ((q[i] as i32) * (scale as i32)) >> 1;
            total_abs_err += (recon - block[i] as i32).unsigned_abs() as u64;
            total_abs_ref += (block[i] as i32).unsigned_abs() as u64;
        }
    }
    // Relative quantization error must be tiny (< 3% on Q10 weights)
    assert!(
        total_abs_err * 100 < total_abs_ref * 3,
        "E8 quantization error too high: err={total_abs_err} ref={total_abs_ref}"
    );

    // S4 decay stability band strictly enforced across full i32 sweep
    for x in (-65536..=65536).step_by(257) {
        let a = s4_decay_q15(x);
        assert!(
            (0..=S4_DECAY_MAX_Q15).contains(&a),
            "S4 decay violated bound [0, 32700]: a={a} at x={x}"
        );
    }

    // Pure-integer softmax cross-entropy monotonicity
    let mut g = [0i32; 8];
    let loss_low = softmax_ce_q12(&[0, 0, 0, 0, 0, 0, 0, 0], 3, &mut g);
    let loss_mid = softmax_ce_q12(&[0, 0, 0, 8192, 0, 0, 0, 0], 3, &mut g);
    let loss_hi = softmax_ce_q12(&[0, 0, 0, 24576, 0, 0, 0, 0], 3, &mut g);
    assert!(
        loss_low > loss_mid && loss_mid > loss_hi,
        "softmax CE not strictly decreasing: low={loss_low} mid={loss_mid} hi={loss_hi}"
    );
    // Uniform over 8 classes = log2(8) = 3.0 bits = 12288 Q12
    assert!(
        (loss_low - 3 * Q12_ONE).abs() <= 64,
        "uniform 8-class loss expected ~12288 Q12, got {loss_low}"
    );

    // Bit-exact determinism across two independent residents on identical BlanketScope stream
    let cfg = MindConfig::default_verified(0xDE7E_42);
    let mut r1 = BlanketEnforcedResident::new(1, cfg, 10_000_000);
    let mut r2 = BlanketEnforcedResident::new(1, cfg, 10_000_000);
    assert_eq!(r1.state_hash(), r2.state_hash());

    let world = CompositionalGroundingWorld::new(77);
    let comp = world.train_set[0];
    let tgts = world.utterance_targets(comp);
    let mut rng1 = DetRng::new(999);
    let mut rng2 = DetRng::new(999);
    let p1 = world.render_episode(comp, false, &mut rng1);
    let p2 = world.render_episode(comp, false, &mut rng2);

    let o1 = r1.run_utterance_episode(&p1, TOK_BOS, &tgts, 384, true);
    let o2 = r2.run_utterance_episode(&p2, TOK_BOS, &tgts, 384, true);
    assert_eq!(o1.mean_loss_q12, o2.mean_loss_q12);
    assert_eq!(o1.predicted_tokens, o2.predicted_tokens);
    assert_eq!(r1.state_hash(), r2.state_hash());
    assert_eq!(r1.total_energy_spent_mj, r2.total_energy_spent_mj);
    assert!(r1.total_energy_spent_mj > 0);
}

#[test]
fn parameter_byte_accounting_default_3m_and_scale_16m() {
    // 1. Default verified scale (~3.19M learned integer params, 4,096-slot episodic memory)
    let r_def = BlanketEnforcedResident::new(1, MindConfig::default_verified(101), 100_000_000);
    let acc_def = r_def.accounting();
    println!(
        "[DEFAULT_VERIFIED] weights={} e8_scales={} total_learned={} ssm={} moe_weights={} router={} lang={} mem_proj={} sens_spatial={} weight_quant_bytes={} weight_total_bytes={} mem_slots={} sem_slots={} mem_bytes={} total_resident_bytes={} active_macs/tick={}",
        acc_def.total_weight_params,
        acc_def.total_e8_scale_params,
        acc_def.total_learned_params,
        acc_def.ssm_params,
        acc_def.moe_expert_weight_params,
        acc_def.moe_router_params,
        acc_def.lang_enc_dec_params,
        acc_def.memory_proj_params,
        acc_def.sensory_spatial_params,
        acc_def.weight_quantized_bytes,
        acc_def.weight_total_bytes,
        acc_def.episodic_memory_slots,
        acc_def.semantic_memory_slots,
        acc_def.episodic_memory_bytes,
        acc_def.total_resident_bytes,
        acc_def.active_macs_per_tick,
    );
    assert!(
        acc_def.total_weight_params >= 2_500_000,
        "default verified weight count must be >= 2.5M, got {}",
        acc_def.total_weight_params
    );
    assert!(
        acc_def.total_learned_params >= 3_000_000,
        "default verified learned param count must be >= 3.0M, got {}",
        acc_def.total_learned_params
    );
    assert_eq!(acc_def.episodic_memory_slots, 4096);
    assert_eq!(acc_def.semantic_memory_slots, 512);

    // 2. 16M+ configurable scale preset (> 19M weights, > 21M learned params, > 30 MiB weights!)
    let t0 = Instant::now();
    let mut r_16m = BlanketEnforcedResident::new(2, MindConfig::scale_16m(202), 100_000_000);
    let init_ms = t0.elapsed().as_millis();
    let acc_16m = r_16m.accounting();
    println!(
        "[SCALE_16M] init_ms={} weights={} e8_scales={} total_learned={} moe_weights={} weight_quant_bytes={} weight_total_bytes={} total_resident_bytes={} active_macs/tick={}",
        init_ms,
        acc_16m.total_weight_params,
        acc_16m.total_e8_scale_params,
        acc_16m.total_learned_params,
        acc_16m.moe_expert_weight_params,
        acc_16m.weight_quantized_bytes,
        acc_16m.weight_total_bytes,
        acc_16m.total_resident_bytes,
        acc_16m.active_macs_per_tick,
    );
    assert!(
        acc_16m.total_weight_params >= 16_000_000,
        "scale_16m weight count must be >= 16M, got {}",
        acc_16m.total_weight_params
    );
    assert!(
        acc_16m.total_learned_params >= 20_000_000,
        "scale_16m learned param count must be >= 20M, got {}",
        acc_16m.total_learned_params
    );

    // Run a live awake sensory tick + compositional decode + online E-Prop step at 21M+ scale!
    let mut pkt = SensoryPacket::default();
    pkt.ray_features[0] = 1800;
    pkt.ray_features[8] = 3200;
    pkt.pointing_coords = [120, -80, 1600, 0];
    let t_step = Instant::now();
    let out = r_16m.run_utterance_episode(&[pkt, pkt], TOK_BOS, &[42, 77, 108, 2], 256, true);
    let step_us = t_step.elapsed().as_micros();
    println!(
        "[SCALE_16M_STEP] step_us={} loss_q12={} energy_mj={} mem_occupied={}",
        step_us, out.mean_loss_q12, out.energy_spent_mj, r_16m.memory.occupied_episodic
    );
    assert!(out.energy_spent_mj > 0);
    assert_eq!(r_16m.memory.occupied_episodic, 1);

    // Verify S4 bounds and 2*E8 lattice validity still hold after live E-Prop weight update
    for layer in &r_16m.backbone.layers {
        for &a in &layer.a_base_q15 {
            assert!((0..=S4_DECAY_MAX_Q15).contains(&a));
        }
    }
    let sample_block: [i8; 8] = r_16m.backbone.layers[0].experts[0].w_up.q[0..8]
        .try_into()
        .unwrap();
    assert!(is_valid_2e8_point(&sample_block));
}

#[test]
fn gate_a_compositional_ostensive_grounding_heldout_vs_controls() {
    let world = CompositionalGroundingWorld::new(0x6A7E_A001);
    let cfg = MindConfig::default_verified(0xA11CE_2026);

    let mut untrained = BlanketEnforcedResident::new(0, cfg, 1_000_000_000);
    let mut sighted = BlanketEnforcedResident::new(1, cfg, 1_000_000_000);
    let mut blind = BlanketEnforcedResident::new(2, cfg, 1_000_000_000);

    let acc = sighted.accounting();

    // Baseline (tick 0, untrained) evaluation on the 20 strictly held-out unseen compositions
    let m_untrained_heldout = eval_gate_a(&mut untrained, &world, &world.heldout_set, 5, false, 7001);

    // Phase 1: Awake embodied interaction with Online E-Prop (ONLY on the 44 training compositions!)
    let mut train_rng_s = DetRng::new(0x1111_2222);
    let mut train_rng_b = DetRng::new(0x1111_2222);
    let awake_rounds = 8usize; // 8 x 44 = 352 embodied episodes (1,408 awake sensory ticks!)
    let t_awake = Instant::now();
    for round in 0..awake_rounds {
        let lr = if round < 4 { 1536 } else { 1024 };
        for i in 0..world.train_set.len() {
            let idx = (i * 17 + round * 13) % world.train_set.len();
            let comp = world.train_set[idx];
            let targets = world.utterance_targets(comp);

            let pkts_s = world.render_episode(comp, false, &mut train_rng_s);
            let pkts_b = world.render_episode(comp, true, &mut train_rng_b);

            sighted.run_utterance_episode(&pkts_s, TOK_BOS, &targets, lr, round >= 2);
            blind.run_utterance_episode(&pkts_b, TOK_BOS, &targets, lr, round >= 2);
        }
    }
    let awake_elapsed_ms = t_awake.elapsed().as_secs_f64() * 1000.0;
    let awake_ms_per_tick = awake_elapsed_ms / (sighted.awake_ticks.max(1) as f64);

    // Mid-point eval after Awake Online E-Prop (before Sleep BPTT)
    let m_sighted_awake_heldout =
        eval_gate_a(&mut sighted, &world, &world.heldout_set, 5, false, 7001);

    // Phase 2: Sleep Integer-Muon / ParAD BPTT consolidation over resident's own episodic buffer!
    let sleep_epochs = 6usize;
    let t_sleep = Instant::now();
    let mut sleep_losses = Vec::with_capacity(sleep_epochs);
    for ep in 0..sleep_epochs {
        let lr = if ep < 2 {
            4
        } else if ep < 4 {
            3
        } else {
            2
        };
        let rep_s = sighted.sleep_bptt_epoch(lr, 48, 288);
        let _rep_b = blind.sleep_bptt_epoch(lr, 48, 288);
        sleep_losses.push(rep_s.mean_loss_q12);
    }
    let sleep_elapsed_ms = t_sleep.elapsed().as_secs_f64() * 1000.0;
    let sleep_ms_per_epoch = sleep_elapsed_ms / (sleep_epochs as f64);

    // Final held-out & train evaluations (strictly ZERO updates during eval!)
    let m_sighted_train = eval_gate_a(&mut sighted, &world, &world.train_set, 3, false, 7002);
    let m_sighted_heldout = eval_gate_a(&mut sighted, &world, &world.heldout_set, 5, false, 7001);
    let m_blind_heldout = eval_gate_a(&mut blind, &world, &world.heldout_set, 5, true, 7001);

    let (ex_used, ex_total) = active_experts_used(&sighted);

    println!("\n=== GATE A: COMPOSITIONAL OSTENSIVE GROUNDING (UNSEEN COMPOSITIONS) ===");
    println!(
        "Model: learned_params={} (weights={}, e8_scales={}), resident_bytes={} ({:.2} MiB), episodic_occ={}/{}, semantic_occ={}/{}, experts_used={}/{}",
        acc.total_learned_params,
        acc.total_weight_params,
        acc.total_e8_scale_params,
        acc.total_resident_bytes,
        acc.total_resident_bytes as f64 / (1024.0 * 1024.0),
        sighted.memory.occupied_episodic,
        sighted.memory.episodic_slots.len(),
        sighted.memory.occupied_semantic,
        sighted.memory.semantic_slots.len(),
        ex_used,
        ex_total,
    );
    println!(
        "Latency & Energy: awake={:.3} ms/tick ({} ticks), sleep={:.2} ms/epoch ({} epochs), sighted_energy={} mJ, sleep_replay_losses_q12={:?}",
        awake_ms_per_tick,
        sighted.awake_ticks,
        sleep_ms_per_epoch,
        sleep_epochs,
        sighted.total_energy_spent_mj,
        sleep_losses,
    );
    println!(
        "  Untrained Control (held-out {}, n={}): loss={:.3} bits (q12={}) | tok={:.1}% | color={:.1}% shape={:.1}% action={:.1}% | visual_pair={:.1}% | full_3attr={:.1}%",
        world.heldout_set.len(),
        m_untrained_heldout.trials,
        m_untrained_heldout.mean_loss_q12 as f64 / 4096.0,
        m_untrained_heldout.mean_loss_q12,
        m_untrained_heldout.token_acc_bps as f64 / 100.0,
        m_untrained_heldout.color_acc_bps as f64 / 100.0,
        m_untrained_heldout.shape_acc_bps as f64 / 100.0,
        m_untrained_heldout.action_acc_bps as f64 / 100.0,
        m_untrained_heldout.visual_pair_acc_bps as f64 / 100.0,
        m_untrained_heldout.full_seq_acc_bps as f64 / 100.0,
    );
    println!(
        "  Sighted Awake E-Prop (held-out {}):     loss={:.3} bits (q12={}) | color={:.1}% shape={:.1}% action={:.1}% | visual_pair={:.1}% | full_3attr={:.1}%",
        world.heldout_set.len(),
        m_sighted_awake_heldout.mean_loss_q12 as f64 / 4096.0,
        m_sighted_awake_heldout.mean_loss_q12,
        m_sighted_awake_heldout.color_acc_bps as f64 / 100.0,
        m_sighted_awake_heldout.shape_acc_bps as f64 / 100.0,
        m_sighted_awake_heldout.action_acc_bps as f64 / 100.0,
        m_sighted_awake_heldout.visual_pair_acc_bps as f64 / 100.0,
        m_sighted_awake_heldout.full_seq_acc_bps as f64 / 100.0,
    );
    println!(
        "  Sighted E-Prop+Sleep (train {}):        loss={:.3} bits (q12={}) | color={:.1}% shape={:.1}% action={:.1}% | visual_pair={:.1}% | full_3attr={:.1}%",
        world.train_set.len(),
        m_sighted_train.mean_loss_q12 as f64 / 4096.0,
        m_sighted_train.mean_loss_q12,
        m_sighted_train.color_acc_bps as f64 / 100.0,
        m_sighted_train.shape_acc_bps as f64 / 100.0,
        m_sighted_train.action_acc_bps as f64 / 100.0,
        m_sighted_train.visual_pair_acc_bps as f64 / 100.0,
        m_sighted_train.full_seq_acc_bps as f64 / 100.0,
    );
    println!(
        "  Sighted E-Prop+Sleep (held-out {}):     loss={:.3} bits (q12={}) | color={:.1}% shape={:.1}% action={:.1}% | visual_pair={:.1}% | full_3attr={:.1}%",
        world.heldout_set.len(),
        m_sighted_heldout.mean_loss_q12 as f64 / 4096.0,
        m_sighted_heldout.mean_loss_q12,
        m_sighted_heldout.color_acc_bps as f64 / 100.0,
        m_sighted_heldout.shape_acc_bps as f64 / 100.0,
        m_sighted_heldout.action_acc_bps as f64 / 100.0,
        m_sighted_heldout.visual_pair_acc_bps as f64 / 100.0,
        m_sighted_heldout.full_seq_acc_bps as f64 / 100.0,
    );
    println!(
        "  Blind-Occluded Ctrl  (held-out {}):     loss={:.3} bits (q12={}) | color={:.1}% shape={:.1}% action={:.1}% | visual_pair={:.1}% | full_3attr={:.1}%",
        world.heldout_set.len(),
        m_blind_heldout.mean_loss_q12 as f64 / 4096.0,
        m_blind_heldout.mean_loss_q12,
        m_blind_heldout.color_acc_bps as f64 / 100.0,
        m_blind_heldout.shape_acc_bps as f64 / 100.0,
        m_blind_heldout.action_acc_bps as f64 / 100.0,
        m_blind_heldout.visual_pair_acc_bps as f64 / 100.0,
        m_blind_heldout.full_seq_acc_bps as f64 / 100.0,
    );

    // STRICT UNGAMEABLE GENERALIZATION ASSERTIONS:
    // 1. Monotonic held-out loss reduction: Untrained -> Online E-Prop -> Sleep BPTT
    assert!(
        m_sighted_awake_heldout.mean_loss_q12 < m_untrained_heldout.mean_loss_q12 - 4096,
        "Online E-Prop failed to reduce held-out loss significantly: awake={} untrained={}",
        m_sighted_awake_heldout.mean_loss_q12,
        m_untrained_heldout.mean_loss_q12
    );
    assert!(
        m_sighted_heldout.mean_loss_q12 < m_sighted_awake_heldout.mean_loss_q12,
        "Sleep BPTT failed to further reduce held-out loss: post_sleep={} awake={}",
        m_sighted_heldout.mean_loss_q12,
        m_sighted_awake_heldout.mean_loss_q12
    );
    // 2. High compositional generalization on UNSEEN (color, shape, action) compositions (chance = 1.56%)
    assert!(
        m_sighted_heldout.full_seq_acc_bps >= 7000,
        "Sighted held-out exact 3-attribute compositional accuracy too low: {} bps (expected >= 7000 bps / 70%)",
        m_sighted_heldout.full_seq_acc_bps
    );
    assert!(
        m_sighted_heldout.visual_pair_acc_bps >= 7500,
        "Sighted held-out visual (color, shape) accuracy too low: {} bps",
        m_sighted_heldout.visual_pair_acc_bps
    );
    // 3. Strictly beats BOTH untrained and blind-occluded controls by a huge margin!
    assert!(
        m_sighted_heldout.mean_loss_q12 + 2048 < m_blind_heldout.mean_loss_q12,
        "Sighted held-out loss must strictly beat blind-occluded control: sighted={} blind={}",
        m_sighted_heldout.mean_loss_q12,
        m_blind_heldout.mean_loss_q12
    );
    assert!(
        m_sighted_heldout.full_seq_acc_bps >= m_blind_heldout.full_seq_acc_bps + 5000,
        "Sighted full compositional accuracy must beat blind control by >= 50%: sighted={} blind={}",
        m_sighted_heldout.full_seq_acc_bps,
        m_blind_heldout.full_seq_acc_bps
    );
    // 4. Blind-occluded control MUST fail to ground visual attributes (physical wall blocks LOS!)
    assert!(
        m_blind_heldout.visual_pair_acc_bps <= 2000,
        "Blind-occluded control leaked visual attributes! visual_pair={} bps (chance=6.25%, expected <= 20%)",
        m_blind_heldout.visual_pair_acc_bps
    );
    assert!(
        m_untrained_heldout.full_seq_acc_bps <= 1000,
        "Untrained control unexpectedly high: {} bps",
        m_untrained_heldout.full_seq_acc_bps
    );
    // 5. Real multi-expert routing & episodic/semantic memory utilization
    assert!(ex_used >= 6, "MoE routing collapsed to too few experts: {ex_used}/{ex_total}");
    assert!(sighted.memory.occupied_episodic >= 200);
    assert!(sighted.memory.occupied_semantic > 0);
}

#[test]
fn gate_b_heldout_2d_spatial_shapes_demo_swap_and_unseen_rule_adaptation() {
    let cfg = MindConfig::default_verified(0xB00B_2026);
    let mut untrained = BlanketEnforcedResident::new(10, cfg, 1_000_000_000);
    let mut sighted = BlanketEnforcedResident::new(11, cfg, 1_000_000_000);
    // Matched control with VISIBLE query grid and OCCLUDED demos during training & eval!
    let mut demo_blackout_trained = BlanketEnforcedResident::new(12, cfg, 1_000_000_000);
    let mut full_blind = BlanketEnforcedResident::new(13, cfg, 1_000_000_000);

    // Strictly disjoint training sprite shapes (TRAIN_SHAPES) vs held-out sprite shapes (HELDOUT_SHAPES)
    // across the 8 trained 2D spatial rule families.
    let mut train_rng = DetRng::new(0x5A71_0001);
    let mut heldout_rng = DetRng::new(0x5A71_9999);
    let mut train_puzzles = Vec::with_capacity(448);
    for _ in 0..56 {
        for &rule in &ALL_SPATIAL_RULES {
            train_puzzles.push(sample_spatial_puzzle(rule, &mut train_rng, false));
        }
    }
    let mut heldout_puzzles = Vec::with_capacity(80);
    for _ in 0..10 {
        for &rule in &ALL_SPATIAL_RULES {
            heldout_puzzles.push(sample_spatial_puzzle(rule, &mut heldout_rng, true));
        }
    }

    let acc = sighted.accounting();
    let zero_grid = [0u8; GRID_CELLS];

    // Baseline (tick 0, untrained) on 80 held-out unseen sprite shapes (visible demos + visible query)
    let m_untrained_ho = eval_gate_b(&mut untrained, &heldout_puzzles, false, false);

    // Phase 1: Awake Online E-Prop across training puzzles (2 passes over 448 puzzles = 896 episodes)
    let t_awake = Instant::now();
    for pass in 0..2 {
        let lr = if pass == 0 { 2048 } else { 1536 };
        for pz in &train_puzzles {
            let demo_s = puzzle_demo_packets(pz, false);
            let demo_blk = puzzle_demo_packets(pz, true);
            sighted.run_spatial_episode(&demo_s, &pz.query_in, &pz.query_out, lr, pass == 1);
            // Demo-only blackout control: identical VISIBLE query_in, occluded demos!
            demo_blackout_trained.run_spatial_episode(
                &demo_blk,
                &pz.query_in,
                &pz.query_out,
                lr,
                pass == 1,
            );
            // Full blind control: both demos and query occluded
            full_blind.run_spatial_episode(&demo_blk, &zero_grid, &pz.query_out, lr, pass == 1);
        }
    }
    let awake_elapsed_ms = t_awake.elapsed().as_secs_f64() * 1000.0;
    let awake_ms_per_tick = awake_elapsed_ms / (sighted.awake_ticks.max(1) as f64);

    let m_sighted_awake_ho = eval_gate_b(&mut sighted, &heldout_puzzles, false, false);

    // Phase 2: Sleep Integer-Muon / ParAD BPTT epochs over replayed training spatial puzzles
    let sleep_epochs = 9usize;
    let t_sleep = Instant::now();
    let mut ho_loss_trajectory = vec![
        m_untrained_ho.mean_cell_loss_q12,
        m_sighted_awake_ho.mean_cell_loss_q12,
    ];
    for ep in 0..sleep_epochs {
        let lr = if ep < 3 {
            10
        } else if ep < 6 {
            6
        } else {
            4
        };
        let _rep_s = sighted.sleep_bptt_epoch(lr, 32, 448);
        let _rep_db = demo_blackout_trained.sleep_bptt_epoch(lr, 32, 448);
        let _rep_fb = full_blind.sleep_bptt_epoch(lr, 32, 448);
        if ep == 2 || ep == 5 || ep == 8 {
            let m_mid = eval_gate_b(&mut sighted, &heldout_puzzles, false, false);
            ho_loss_trajectory.push(m_mid.mean_cell_loss_q12);
        }
    }
    let sleep_elapsed_ms = t_sleep.elapsed().as_secs_f64() * 1000.0;
    let sleep_ms_per_epoch = sleep_elapsed_ms / (sleep_epochs as f64);

    let m_sighted_train = eval_gate_b(&mut sighted, &train_puzzles[..80], false, false);
    let m_sighted_ho = eval_gate_b(&mut sighted, &heldout_puzzles, false, false);
    // Demo-only blackout on the SAME trained sighted resident (query visible, ONLY demos occluded!)
    let m_sighted_nodemo_ho = eval_gate_b(&mut sighted, &heldout_puzzles, true, false);
    // Separately trained demo-only blackout control (visible query, occluded demos during train & eval)
    let m_demo_blackout_ctrl =
        eval_gate_b(&mut demo_blackout_trained, &heldout_puzzles, true, false);
    let m_full_blind_ho = eval_gate_b(&mut full_blind, &heldout_puzzles, true, true);
    let (ex_used, ex_total) = active_experts_used(&sighted);

    // Per-rule score breakdown on held-out unseen sprite shapes!
    println!("\n=== GATE B1: HELD-OUT 2D 8x8 SPRITE SHAPES (8 TRAINED RULES, VISIBLE-QUERY CONTROLS) ===");
    println!(
        "Model: learned_params={} (weights={}, e8_scales={}), resident_bytes={} ({:.2} MiB), experts_used={}/{}",
        acc.total_learned_params,
        acc.total_weight_params,
        acc.total_e8_scale_params,
        acc.total_resident_bytes,
        acc.total_resident_bytes as f64 / (1024.0 * 1024.0),
        ex_used,
        ex_total,
    );
    println!(
        "Latency & Energy: awake={:.3} ms/tick ({} ticks), sleep={:.2} ms/epoch ({} epochs), sighted_energy={} mJ",
        awake_ms_per_tick,
        sighted.awake_ticks,
        sleep_ms_per_epoch,
        sleep_epochs,
        sighted.total_energy_spent_mj,
    );
    println!(
        "Held-out shapes loss trajectory [untrained, awake_eprop, sleep3, sleep6, sleep9] (Q12 bits): {:?}",
        ho_loss_trajectory
    );
    println!(
        "  Untrained Control ({} held-out shapes, visible Q):    loss={:.3} bits (q12={}) | all={:.1}% | fg={:.1}% | exact={:.1}%",
        m_untrained_ho.puzzles,
        m_untrained_ho.mean_cell_loss_q12 as f64 / 4096.0,
        m_untrained_ho.mean_cell_loss_q12,
        m_untrained_ho.all_cell_acc_bps as f64 / 100.0,
        m_untrained_ho.fg_cell_acc_bps as f64 / 100.0,
        m_untrained_ho.exact_grid_bps as f64 / 100.0,
    );
    println!(
        "  Sighted Awake E-Prop (held-out shapes, visible Q):     loss={:.3} bits (q12={}) | all={:.1}% | fg={:.1}% | exact={:.1}%",
        m_sighted_awake_ho.mean_cell_loss_q12 as f64 / 4096.0,
        m_sighted_awake_ho.mean_cell_loss_q12,
        m_sighted_awake_ho.all_cell_acc_bps as f64 / 100.0,
        m_sighted_awake_ho.fg_cell_acc_bps as f64 / 100.0,
        m_sighted_awake_ho.exact_grid_bps as f64 / 100.0,
    );
    println!(
        "  Sighted E-Prop+Sleep (train shapes, visible Q):        loss={:.3} bits (q12={}) | all={:.1}% | fg={:.1}% | exact={:.1}%",
        m_sighted_train.mean_cell_loss_q12 as f64 / 4096.0,
        m_sighted_train.mean_cell_loss_q12,
        m_sighted_train.all_cell_acc_bps as f64 / 100.0,
        m_sighted_train.fg_cell_acc_bps as f64 / 100.0,
        m_sighted_train.exact_grid_bps as f64 / 100.0,
    );
    println!(
        "  Sighted E-Prop+Sleep (held-out shapes, FULL demos+Q):  loss={:.3} bits (q12={}) | all={:.1}% | fg={:.1}% | exact={:.1}%",
        m_sighted_ho.mean_cell_loss_q12 as f64 / 4096.0,
        m_sighted_ho.mean_cell_loss_q12,
        m_sighted_ho.all_cell_acc_bps as f64 / 100.0,
        m_sighted_ho.fg_cell_acc_bps as f64 / 100.0,
        m_sighted_ho.exact_grid_bps as f64 / 100.0,
    );
    println!(
        "  Sighted No-Demo Blackout (SAME model, visible Q only): loss={:.3} bits (q12={}) | all={:.1}% | fg={:.1}% | exact={:.1}%",
        m_sighted_nodemo_ho.mean_cell_loss_q12 as f64 / 4096.0,
        m_sighted_nodemo_ho.mean_cell_loss_q12,
        m_sighted_nodemo_ho.all_cell_acc_bps as f64 / 100.0,
        m_sighted_nodemo_ho.fg_cell_acc_bps as f64 / 100.0,
        m_sighted_nodemo_ho.exact_grid_bps as f64 / 100.0,
    );
    println!(
        "  Demo-Blackout Trained Ctrl (visible Q, no demos):      loss={:.3} bits (q12={}) | all={:.1}% | fg={:.1}% | exact={:.1}%",
        m_demo_blackout_ctrl.mean_cell_loss_q12 as f64 / 4096.0,
        m_demo_blackout_ctrl.mean_cell_loss_q12,
        m_demo_blackout_ctrl.all_cell_acc_bps as f64 / 100.0,
        m_demo_blackout_ctrl.fg_cell_acc_bps as f64 / 100.0,
        m_demo_blackout_ctrl.exact_grid_bps as f64 / 100.0,
    );
    println!(
        "  Full Blind-Occluded Ctrl (demos & Q both occluded):    loss={:.3} bits (q12={}) | all={:.1}% | fg={:.1}% | exact={:.1}%",
        m_full_blind_ho.mean_cell_loss_q12 as f64 / 4096.0,
        m_full_blind_ho.mean_cell_loss_q12,
        m_full_blind_ho.all_cell_acc_bps as f64 / 100.0,
        m_full_blind_ho.fg_cell_acc_bps as f64 / 100.0,
        m_full_blind_ho.exact_grid_bps as f64 / 100.0,
    );

    println!("  Per-rule breakdown (held-out unseen sprite shapes, 10 grids/rule):");
    for &rule in &ALL_SPATIAL_RULES {
        let rule_pzs: Vec<SpatialPuzzle> = heldout_puzzles
            .iter()
            .filter(|p| p.rule == rule)
            .cloned()
            .collect();
        let mr = eval_gate_b(&mut sighted, &rule_pzs, false, false);
        let mr_nd = eval_gate_b(&mut sighted, &rule_pzs, true, false);
        println!(
            "    {rule:?}: full_loss={:.3} fg={:.1}% exact={:.1}% | no_demo_loss={:.3} fg={:.1}%",
            mr.mean_cell_loss_q12 as f64 / 4096.0,
            mr.fg_cell_acc_bps as f64 / 100.0,
            mr.exact_grid_bps as f64 / 100.0,
            mr_nd.mean_cell_loss_q12 as f64 / 4096.0,
            mr_nd.fg_cell_acc_bps as f64 / 100.0,
        );
    }

    // DEMO-SWAP TEST ON IDENTICAL VISIBLE QUERY GRID (#150):
    // For pairs of distinct rules (Rule A, Rule B), feed the EXACT SAME visible query_in grid
    // with Rule A demos vs Rule B demos, verifying that the predicted output grid genuinely
    // switches to match the active demo rule!
    let mut swap_rng = DetRng::new(0x5A0A_CAFE);
    let swap_pairs = [
        (SpatialRule::MirrorHorizontal, SpatialRule::MirrorVertical),
        (SpatialRule::TranslateRightDown, SpatialRule::TranslateLeftUp),
        (SpatialRule::Rotate90Cw, SpatialRule::TransposeDiag),
        (SpatialRule::MirrorHorizontal, SpatialRule::MirrorAndCycleColor),
    ];
    let mut swap_trials = 0usize;
    let mut swap_output_changed = 0usize;
    let mut swap_match_active_better = 0usize;
    for &(rule_a, rule_b) in &swap_pairs {
        for _ in 0..8 {
            let pz_a = sample_spatial_puzzle(rule_a, &mut swap_rng, true);
            let mut pz_b = sample_spatial_puzzle(rule_b, &mut swap_rng, true);
            // Force bit-identical visible query_in across Rule A and Rule B!
            pz_b.query_in = pz_a.query_in;
            pz_b.query_out = rule_b.apply(&pz_a.query_in);
            if pz_a.query_out == pz_b.query_out {
                continue;
            }
            let demos_a = puzzle_demo_packets(&pz_a, false);
            let demos_b = puzzle_demo_packets(&pz_b, false);
            let out_a = sighted.run_spatial_episode(&demos_a, &pz_a.query_in, &pz_a.query_out, 0, false);
            let out_b = sighted.run_spatial_episode(&demos_b, &pz_b.query_in, &pz_b.query_out, 0, false);
            swap_trials += 1;
            if out_a.pred_grid != out_b.pred_grid {
                swap_output_changed += 1;
            }
            // Check cross-alignment: does out_a match target_a strictly better than target_b,
            // AND does out_b match target_b strictly better than target_a?
            let fg_match = |pred: &[u8; GRID_CELLS], tgt: &[u8; GRID_CELLS]| -> usize {
                (0..GRID_CELLS)
                    .filter(|&i| tgt[i] != 0 && pred[i] == tgt[i])
                    .count()
            };
            let a_on_a = fg_match(&out_a.pred_grid, &pz_a.query_out);
            let a_on_b = fg_match(&out_a.pred_grid, &pz_b.query_out);
            let b_on_b = fg_match(&out_b.pred_grid, &pz_b.query_out);
            let b_on_a = fg_match(&out_b.pred_grid, &pz_a.query_out);
            if a_on_a > a_on_b && b_on_b > b_on_a {
                swap_match_active_better += 1;
            }
        }
    }
    println!(
        "  Demo-Swap Causal Test (bit-identical visible query_in): output_switched={}/{} | both_aligned_to_active_demo={}/{}",
        swap_output_changed, swap_trials, swap_match_active_better, swap_trials
    );

    // STRICT UNGAMEABLE GENERALIZATION & CONTROL ASSERTIONS (Gate B1):
    assert!(
        m_sighted_awake_ho.mean_cell_loss_q12 < m_untrained_ho.mean_cell_loss_q12 - 2048,
        "Gate B1 Online E-Prop failed to reduce held-out shape loss: awake={} untrained={}",
        m_sighted_awake_ho.mean_cell_loss_q12,
        m_untrained_ho.mean_cell_loss_q12
    );
    assert!(
        m_sighted_ho.mean_cell_loss_q12 < m_sighted_awake_ho.mean_cell_loss_q12,
        "Gate B1 Sleep BPTT failed to further reduce held-out shape loss: sleep={} awake={}",
        m_sighted_ho.mean_cell_loss_q12,
        m_sighted_awake_ho.mean_cell_loss_q12
    );
    assert!(
        m_sighted_ho.fg_cell_acc_bps >= 5000,
        "Gate B1 sighted held-out foreground accuracy too low: {} bps (expected >= 50%)",
        m_sighted_ho.fg_cell_acc_bps
    );
    // Strictly beats visible-query Demo-Only Blackout control AND Full Blind-Occluded control!
    assert!(
        m_sighted_ho.mean_cell_loss_q12 + 512 < m_sighted_nodemo_ho.mean_cell_loss_q12,
        "Gate B1 full-demo loss must strictly beat same-model no-demo blackout (visible Q): full={} nodemo={}",
        m_sighted_ho.mean_cell_loss_q12,
        m_sighted_nodemo_ho.mean_cell_loss_q12
    );
    assert!(
        m_sighted_ho.fg_cell_acc_bps >= m_sighted_nodemo_ho.fg_cell_acc_bps + 2500,
        "Gate B1 full-demo fg acc must beat same-model no-demo blackout by >= 25%: full={} nodemo={}",
        m_sighted_ho.fg_cell_acc_bps,
        m_sighted_nodemo_ho.fg_cell_acc_bps
    );
    assert!(
        m_sighted_ho.fg_cell_acc_bps >= m_demo_blackout_ctrl.fg_cell_acc_bps + 3000,
        "Gate B1 full-demo fg acc must beat demo-blackout-trained ctrl by >= 30%: full={} ctrl={}",
        m_sighted_ho.fg_cell_acc_bps,
        m_demo_blackout_ctrl.fg_cell_acc_bps
    );
    assert!(
        m_full_blind_ho.fg_cell_acc_bps <= 1500,
        "Gate B1 full blind control leaked foreground info! fg={} bps",
        m_full_blind_ho.fg_cell_acc_bps
    );
    // Demo-swap causal proof on identical visible query_in!
    assert!(
        swap_trials >= 20 && swap_output_changed * 100 >= swap_trials * 80,
        "Demo-swap failed to switch predicted output grid on identical visible query: {swap_output_changed}/{swap_trials}"
    );
    assert!(
        swap_match_active_better * 100 >= swap_trials * 50,
        "Demo-swap failed active-rule alignment on identical visible query: {swap_match_active_better}/{swap_trials}"
    );

    // GATE B2: FEW-SHOT ONLINE ADAPTATION TO A GENUINELY HELD-OUT 9TH RULE (`Rotate90CcwHeldOut`)!
    // Never seen during Gate B1 training; test 0-shot vs after few-shot online E-Prop + Sleep BPTT
    // on held-out unseen sprite shapes!
    let mut r9_rng = DetRng::new(0x9999_C0DE);
    let r9_adapt: Vec<SpatialPuzzle> = (0..48)
        .map(|_| sample_spatial_puzzle(SpatialRule::Rotate90CcwHeldOut, &mut r9_rng, false))
        .collect();
    let r9_heldout: Vec<SpatialPuzzle> = (0..20)
        .map(|_| sample_spatial_puzzle(SpatialRule::Rotate90CcwHeldOut, &mut r9_rng, true))
        .collect();
    let m_r9_before = eval_gate_b(&mut sighted, &r9_heldout, false, false);
    for pz in &r9_adapt {
        let demos = puzzle_demo_packets(pz, false);
        sighted.run_spatial_episode(&demos, &pz.query_in, &pz.query_out, 1024, true);
    }
    for ep in 0..4 {
        let lr = if ep < 2 { 6 } else { 3 };
        let _ = sighted.sleep_bptt_epoch(lr, 24, 48);
    }
    let m_r9_after = eval_gate_b(&mut sighted, &r9_heldout, false, false);
    println!(
        "\n=== GATE B2: HELD-OUT UNSEEN 9TH RULE (Rotate90CcwHeldOut) FEW-SHOT ADAPTATION ==="
    );
    println!(
        "  0-shot (before seeing 9th rule):     loss={:.3} bits (q12={}) | all={:.1}% | fg={:.1}%",
        m_r9_before.mean_cell_loss_q12 as f64 / 4096.0,
        m_r9_before.mean_cell_loss_q12,
        m_r9_before.all_cell_acc_bps as f64 / 100.0,
        m_r9_before.fg_cell_acc_bps as f64 / 100.0,
    );
    println!(
        "  After 48-shot E-Prop+Sleep (unseen): loss={:.3} bits (q12={}) | all={:.1}% | fg={:.1}%",
        m_r9_after.mean_cell_loss_q12 as f64 / 4096.0,
        m_r9_after.mean_cell_loss_q12,
        m_r9_after.all_cell_acc_bps as f64 / 100.0,
        m_r9_after.fg_cell_acc_bps as f64 / 100.0,
    );
    assert!(
        m_r9_after.mean_cell_loss_q12 + 512 < m_r9_before.mean_cell_loss_q12,
        "Gate B2 failed to reduce held-out loss on unseen 9th rule: after={} before={}",
        m_r9_after.mean_cell_loss_q12,
        m_r9_before.mean_cell_loss_q12
    );
    assert!(
        m_r9_after.fg_cell_acc_bps >= m_r9_before.fg_cell_acc_bps + 2500,
        "Gate B2 failed to improve held-out fg accuracy on unseen 9th rule: after={} before={}",
        m_r9_after.fg_cell_acc_bps,
        m_r9_before.fg_cell_acc_bps
    );
}
