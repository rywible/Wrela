//! Wave 2A `@real-mind` M13 Verification Suite:
//! 1. Compact Packed `2*E8` `WMIND02` (`1.0 bit/weight` first-shell codebook + Exact `i8` mode)
//!    & locked `MindConfig::scale_500m()` / `scale_2b()` pure-integer parameter/memory accounting.
//! 2. Mechanism #1 (Reducibility-Gated Deliberation `epistemic_gap > tau`) & Mechanism #2
//!    (Compute-Weighted Sleep Compilation `Memoize -> Refactor -> Forget` + `#281` active forgetting).
//! 3. Learned 3D Chess Legality & Tactical Captures from Physical `WaveScroll` Rulebook
//!    (ZERO hardcoded chess legality engine inside `AgentMindV2`!).
//! 4. Morpheme `PredLang` Staged Open-Corpus Reading (modern English + philosophy), strict
//!    non-echo zero-mutation Q&A, and Evidence-Checked `SocraticTutor` Multi-Draft Critique.

use std::collections::HashSet;
use wrela_flash::gutenberg_pack::{starter_curriculum_corpus, SEALED_EVAL_ZONE};
use wrela_host::dialogue_channel::{
    AcousticArrival, DialogueResident, Dir3Q14, PerceivedObject, PerceivedPointing, PhonemeToken,
    PhysicalSensoryTurn, ReceivedAcousticToken, SpeakerPose, Vec3Mm, DEFAULT_TOKEN_INTENSITY_MJ,
};
use wrela_host::real_mind::{
    choose_learned_chess_move, compute_weighted_sleep_compile, decode_2e8_shell_index,
    decode_wmind_bytes, deliberate_reducibility_gated, encode_wmind02_bytes, encode_wmind_bytes,
    eval_reading_language_model, is_valid_2e8_point, predict_chess_move_probs_q12,
    quantize_2e8_shell_index, query_reading_non_echo, sample_compositional_puzzle,
    socratic_multi_draft_critique, train_chess_move_step, train_reading_language_model,
    train_reading_qa_pair, BlanketEnforcedResident, ChessMoveObservation, CompositionalTask,
    DetRng, MindConfig, MorphemePredLang, PhysicalChessFeedback, PrimitiveOp, PureIntBackbone,
    RealMindDialogueResident, ReducibilityGateConfig, Wmind02PackMode, E8_SHELL_CODEBOOK_MAX,
    GRID_CELLS, Q12_ONE, TOK_CHESS_ILLEGAL, TOK_CHESS_LEGAL_CAPTURE, TOK_CHESS_LEGAL_QUIET,
};

fn mk_pointed_turn(sig: [i16; 8], words: &[&str]) -> PhysicalSensoryTurn {
    let received_tokens: Vec<ReceivedAcousticToken> = words
        .iter()
        .map(|w| ReceivedAcousticToken {
            token: PhonemeToken::from_symbol((*w).to_string(), DEFAULT_TOKEN_INTENSITY_MJ, 0),
            received_energy_uj: 4_000,
            snr_q12: Q12_ONE as u16,
        })
        .collect();
    PhysicalSensoryTurn {
        tick: 1,
        self_pose: SpeakerPose {
            position_mm: Vec3Mm::new(0, 1_600, 0),
            look_dir: Dir3Q14::from_delta(0, 0, 1).unwrap(),
        },
        self_available_mj: 500_000,
        visible_objects: vec![PerceivedObject {
            signature: sig,
            relative_mm: Vec3Mm::new(900, 0, 400),
        }],
        perceived_pointing: Some(PerceivedPointing {
            speaker_to_target_mm: 1_100,
            target_relative_mm: Vec3Mm::new(900, 0, 400),
            target_signature: sig,
        }),
        acoustic_arrival: AcousticArrival {
            distance_mm: 1_200,
            inv_square_gain_q16: 65_536,
            wall_transmission_permille: 1_000,
            occluded_by_wall: false,
            out_of_range: false,
            received_tokens,
        },
    }
}

fn reply_words(resp: &wrela_host::dialogue_channel::ResidentResponse) -> Vec<String> {
    resp.utterance_tokens
        .iter()
        .map(|t| t.symbol.clone())
        .collect()
}

// ============================================================================
// TEST 1: Compact `WMIND02` (`2*E8` 1-bit Shell + Exact i8) & 500M / 2B Accounting
// ============================================================================

#[test]
fn m13_wmind02_compact_e8_shell_and_500m_2b_scale_accounting() {
    // 1. Verify ALL 241 Conway-Sloane `2*E8` first-shell codebook entries are distinct & valid!
    let mut seen = HashSet::new();
    for idx in 0..=E8_SHELL_CODEBOOK_MAX {
        let pt = decode_2e8_shell_index(idx);
        assert!(
            is_valid_2e8_point(&pt),
            "2*E8 shell codebook idx {idx} produced invalid point {pt:?}"
        );
        assert!(
            seen.insert(pt),
            "duplicate 2*E8 shell codebook point at idx {idx}: {pt:?}"
        );
    }
    assert_eq!(seen.len(), 241);

    // 2. Verify O(8) `quantize_2e8_shell_index` matches exact brute-force 241-point L2 search!
    let mut rng = DetRng::new(0xE854_1301);
    for blk in 0..256 {
        let mut x = [0i16; 8];
        for k in 0..8 {
            x[k] = ((rng.next_u64() % 4001) as i32 - 2000) as i16;
        }
        let scale = ((rng.next_u64() % 900) + 64) as u16;
        let fast_idx = quantize_2e8_shell_index(&x, scale);
        let fast_pt = decode_2e8_shell_index(fast_idx);
        // Exact `2*E8` lattice convention: reconstructed value is `(pt[k] * scale) / 2`, so exact
        // integer squared error is proportional to `sum_k (2 * x[k] - pt[k] * scale)^2`!
        let sq_err = |pt: [i8; 8]| -> i64 {
            let mut e = 0i64;
            for k in 0..8 {
                let d = (x[k] as i64) * 2 - (pt[k] as i64) * (scale as i64);
                e += d * d;
            }
            e
        };
        let fast_err = sq_err(fast_pt);
        let mut best_brute_err = i64::MAX;
        for idx in 0..=E8_SHELL_CODEBOOK_MAX {
            let e = sq_err(decode_2e8_shell_index(idx));
            if e < best_brute_err {
                best_brute_err = e;
            }
        }
        assert_eq!(
            fast_err, best_brute_err,
            "block {blk}: fast O(8) quantize_2e8_shell_index err {fast_err} != brute {best_brute_err}"
        );
    }

    // 3. Verify zero-alloc `accounting_estimate()` matches exact `PureIntBackbone::new` accounting!
    let cfg_3m = MindConfig::default_verified(77);
    let est_3m = cfg_3m.accounting_estimate();
    let real_3m = PureIntBackbone::new(cfg_3m).accounting(cfg_3m.mem_slots, cfg_3m.semantic_slots);
    assert_eq!(est_3m.total_learned_params, real_3m.total_learned_params);
    assert_eq!(
        est_3m.moe_expert_weight_params,
        real_3m.moe_expert_weight_params
    );
    assert_eq!(est_3m.active_macs_per_tick, real_3m.active_macs_per_tick);
    assert_eq!(est_3m.total_resident_bytes, real_3m.total_resident_bytes);

    // 4. Verify locked `#477/#478` `scale_500m` & `scale_2b` scale targets & packed `WMIND02` budgets!
    let cfg_500m = MindConfig::scale_500m(77);
    let acc_500m = cfg_500m.accounting_estimate();
    let wmind02_500m_bytes = cfg_500m.estimated_wmind02_shell_bytes();
    assert!(
        acc_500m.total_learned_params >= 500_000_000,
        "scale_500m must be >= 500M params, got {}",
        acc_500m.total_learned_params
    );
    assert!(
        wmind02_500m_bytes <= 100 * 1024 * 1024,
        "scale_500m WMIND02 shell must fit well inside 128 MiB Mobile Safari cap, got {} B",
        wmind02_500m_bytes
    );

    let cfg_2b = MindConfig::scale_2b(77);
    let acc_2b = cfg_2b.accounting_estimate();
    let wmind02_2b_bytes = cfg_2b.estimated_wmind02_shell_bytes();
    assert!(
        acc_2b.total_learned_params >= 2_000_000_000,
        "scale_2b must be >= 2.0B params, got {}",
        acc_2b.total_learned_params
    );
    assert!(
        wmind02_2b_bytes <= 360 * 1024 * 1024,
        "scale_2b WMIND02 shell must fit well under 400 MiB, got {} B",
        wmind02_2b_bytes
    );

    // 5. Real `3.25M` resident export: `WMIND01` vs `WMIND02 (ExactE8I8)` vs `WMIND02 (PackedE8Shell1Bit)`!
    let mut res = RealMindDialogueResident::new(1, 77);
    let sig_warm = [900, 180, 180, 880, 180, 180, 880, 180];
    let sig_cool = [180, 180, 900, 180, 880, 180, 180, 880];
    for _ in 0..24 {
        res.observe_and_respond(&mk_pointed_turn(sig_warm, &["warm", "stone", "hold"]));
        res.observe_and_respond(&mk_pointed_turn(sig_cool, &["cool", "weir", "pulse"]));
    }
    let _ = res.sleep_consolidate(6);

    let probe_warm = mk_pointed_turn(sig_warm, &[]);
    let probe_cool = mk_pointed_turn(sig_cool, &[]);
    let orig_reply_warm = reply_words(&res.observe_non_echo_query(&probe_warm));
    let orig_reply_cool = reply_words(&res.observe_non_echo_query(&probe_cool));
    assert!(
        !orig_reply_warm.is_empty() && !orig_reply_cool.is_empty(),
        "trained resident must produce grounded replies before export: warm={orig_reply_warm:?}, cool={orig_reply_cool:?}"
    );
    let orig_hash = res.mind.state_hash();

    let w1_bytes = encode_wmind_bytes(&res, "hearth");
    let w2_exact_bytes = encode_wmind02_bytes(&res, "hearth", Wmind02PackMode::ExactE8I8);
    let w2_shell_bytes = encode_wmind02_bytes(&res, "hearth", Wmind02PackMode::PackedE8Shell1Bit);

    assert!(
        w2_exact_bytes.len() * 2 < w1_bytes.len(),
        "WMIND02 ExactE8I8 ({}) should be >2x smaller than WMIND01 ({})",
        w2_exact_bytes.len(),
        w1_bytes.len()
    );
    assert!(
        w2_shell_bytes.len() * 5 < w1_bytes.len(),
        "WMIND02 PackedE8Shell1Bit ({}) should be >5x smaller than WMIND01 ({})",
        w2_shell_bytes.len(),
        w1_bytes.len()
    );

    // Backwards-compatible decode of WMIND01 + ExactE8I8 + PackedE8Shell1Bit
    let (mut dec_w1, name_w1) = decode_wmind_bytes(&w1_bytes).expect("WMIND01 decode must succeed");
    assert_eq!(name_w1, "hearth");
    assert_eq!(dec_w1.mind.state_hash(), orig_hash);
    assert_eq!(
        reply_words(&dec_w1.observe_non_echo_query(&probe_warm)),
        orig_reply_warm
    );

    let (mut dec_w2_exact, name_w2e) =
        decode_wmind_bytes(&w2_exact_bytes).expect("WMIND02 ExactE8I8 decode must succeed");
    assert_eq!(name_w2e, "hearth");
    assert_eq!(
        dec_w2_exact.mind.state_hash(),
        orig_hash,
        "WMIND02 ExactE8I8 must preserve 0-LSB identical state_hash!"
    );
    assert_eq!(
        reply_words(&dec_w2_exact.observe_non_echo_query(&probe_warm)),
        orig_reply_warm
    );
    assert_eq!(
        reply_words(&dec_w2_exact.observe_non_echo_query(&probe_cool)),
        orig_reply_cool
    );

    let (mut dec_w2_shell, name_w2s) = decode_wmind_bytes(&w2_shell_bytes)
        .expect("WMIND02 PackedE8Shell1Bit decode must succeed");
    assert_eq!(name_w2s, "hearth");
    // Every unpacked MoE weight block must remain a valid `2*E8` lattice point!
    for layer in &dec_w2_shell.mind.backbone.layers {
        for exp in &layer.experts {
            for blk in exp.w_up.q.chunks_exact(8) {
                let mut arr = [0i8; 8];
                arr.copy_from_slice(blk);
                assert!(is_valid_2e8_point(&arr));
            }
        }
    }
    let shell_reply_warm = reply_words(&dec_w2_shell.observe_non_echo_query(&probe_warm));
    let shell_reply_cool = reply_words(&dec_w2_shell.observe_non_echo_query(&probe_cool));
    assert!(
        !shell_reply_warm.is_empty(),
        "WMIND02 PackedE8Shell1Bit must still produce grounded replies (orig_warm={orig_reply_warm:?}, orig_cool={orig_reply_cool:?}, shell_warm={shell_reply_warm:?}, shell_cool={shell_reply_cool:?})"
    );
    // Must seamlessly resume Online E-Prop + Sleep BPTT via lazy `ensure_master()`!
    let _ = dec_w2_shell.observe_and_respond(&mk_pointed_turn(sig_warm, &["warm", "stone", "hold"]));
    let _ = dec_w2_shell.sleep_consolidate(1);
    assert!(
        dec_w2_shell.mind.backbone.layers[0]
            .experts
            .iter()
            .any(|e| !e.w_up.master.is_empty()),
        "resuming E-Prop/BPTT on a WMIND02 inference-packed resident must materialize master weights on routed experts"
    );

    // Fail-closed corruption checks (CRC32 tamper & bad pack_mode)
    let mut bad_crc = w2_shell_bytes.clone();
    bad_crc[40] ^= 0x55;
    assert!(decode_wmind_bytes(&bad_crc).is_err());

    let mut bad_mode = w2_shell_bytes.clone();
    bad_mode[12] = 9; // invalid pack_mode
    assert!(decode_wmind_bytes(&bad_mode).is_err());

    eprintln!(
        "[M13 TEST 1 PASS] 241-pt 2*E8 shell O(8)==brute=256/256 | 3.25M WMIND01={} B -> WMIND02_exact={} B ({:.2}x) -> WMIND02_1bit={} B ({:.2}x) | scale_500m={} params ({} active MACs, est WMIND02={:.1} MiB) | scale_2b={} params ({} active MACs, est WMIND02={:.1} MiB)",
        w1_bytes.len(),
        w2_exact_bytes.len(),
        w1_bytes.len() as f64 / w2_exact_bytes.len() as f64,
        w2_shell_bytes.len(),
        w1_bytes.len() as f64 / w2_shell_bytes.len() as f64,
        acc_500m.total_learned_params,
        acc_500m.active_macs_per_tick,
        wmind02_500m_bytes as f64 / (1024.0 * 1024.0),
        acc_2b.total_learned_params,
        acc_2b.active_macs_per_tick,
        wmind02_2b_bytes as f64 / (1024.0 * 1024.0),
    );
}

// ============================================================================
// TEST 2: Mechanism #1 (Reducibility Gate) & Mechanism #2 (Compute-Weighted Sleep)
// ============================================================================

#[test]
fn m13_mechanism1_reducibility_gate_and_mechanism2_compute_weighted_sleep() {
    let mut mind = BlanketEnforcedResident::new(1, MindConfig::default_verified(2026), 100_000_000);
    let gate_cfg = ReducibilityGateConfig {
        tau_q12: 1400,
        min_rollouts: 16,
        max_rollouts: 640,
        use_kbank: true,
    };

    // Task A: Expensive multi-step irreducible spatial program (depth-4 EnclosedInteriorFill)
    let mut rng_a = DetRng::new(0xA101);
    let puz_fill_train =
        sample_compositional_puzzle(CompositionalTask::EnclosedInteriorFill, false, &mut rng_a);
    let fill_train_demos: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = vec![
        (puz_fill_train.demo_in[0], puz_fill_train.demo_out[0]),
        (puz_fill_train.demo_in[1], puz_fill_train.demo_out[1]),
        (puz_fill_train.query_in, puz_fill_train.query_out),
    ];

    // Task B: Cheap depth-1 spatial program (MirrorH)
    let mut rng_b = DetRng::new(0xB202);
    let puz_mir_train = sample_compositional_puzzle(
        CompositionalTask::Primitive(PrimitiveOp::MirrorH),
        false,
        &mut rng_b,
    );
    let mir_train_demos: Vec<([u8; GRID_CELLS], [u8; GRID_CELLS])> = vec![
        (puz_mir_train.demo_in[0], puz_mir_train.demo_out[0]),
        (puz_mir_train.demo_in[1], puz_mir_train.demo_out[1]),
        (puz_mir_train.query_in, puz_mir_train.query_out),
    ];

    // BEFORE SLEEP: Both tasks are unfamiliar -> Mechanism #1 MUST escalate BOTH to System-2 Loop A!
    let pre_fill = deliberate_reducibility_gated(&mut mind, &fill_train_demos, gate_cfg);
    let pre_mir = deliberate_reducibility_gated(&mut mind, &mir_train_demos, gate_cfg);

    assert!(
        pre_fill.used_system2 && pre_fill.rollouts_used > 0,
        "pre-sleep EnclosedInteriorFill must escalate to System 2: {pre_fill:?}"
    );
    assert_eq!(pre_fill.demo_score_q12, Q12_ONE);
    assert!(
        pre_mir.used_system2 && pre_mir.rollouts_used > 0,
        "pre-sleep MirrorH must escalate to System 2: {pre_mir:?}"
    );
    assert_eq!(pre_mir.demo_score_q12, Q12_ONE);
    assert!(
        pre_fill.rollouts_used > pre_mir.rollouts_used,
        "depth-4 Fill ({}) should cost strictly more rollouts than depth-1 MirrorH ({})",
        pre_fill.rollouts_used,
        pre_mir.rollouts_used
    );
    assert_eq!(
        mind.kbank.sleep_compile_queue.len(),
        2,
        "both expensive Loop A solutions must be memoized into sleep_compile_queue"
    );
    let fill_prio = mind.kbank.sleep_compile_queue[0].priority_weight;
    let mir_prio = mind.kbank.sleep_compile_queue[1].priority_weight;
    assert!(
        fill_prio > mir_prio,
        "compute-weighted priority(Fill)={fill_prio} must strictly exceed priority(MirrorH)={mir_prio}"
    );

    // MECHANISM #2: Compute-Weighted Sleep Compilation (`Memoize -> Refactor -> Forget`)!
    let sleep_rep = compute_weighted_sleep_compile(&mut mind, 8, gate_cfg.tau_q12);
    assert_eq!(sleep_rep.entries_processed, 2);
    assert_eq!(
        sleep_rep.entry_summaries[0].3, fill_prio,
        "compute-weighted sleep MUST prioritize highest `rollouts * mdl_gain` entry FIRST!"
    );
    assert!(
        sleep_rep.entry_summaries[0].4 > sleep_rep.entry_summaries[1].4,
        "expensive Fill must receive strictly higher ParAD BPTT replay weight than cheap MirrorH: {:?}",
        sleep_rep.entry_summaries
    );
    assert_eq!(
        sleep_rep.graduated_to_o1, 2,
        "both memoized programs must graduate to O(1) pure-backbone System 1 after sleep: {sleep_rep:?} | pre_fill={:?} pre_mir={:?} mir_chk={:?}",
        pre_fill.best_ops,
        pre_mir.best_ops,
        wrela_host::real_mind::estimate_epistemic_gap_and_sys1(&mut mind, &mir_train_demos, false),
    );
    assert_eq!(sleep_rep.remaining_in_queue, 0);
    assert!(
        sleep_rep.active_forgotten_total >= 2,
        "Mechanism #2 must actively forget (#281) raw traces once O(1) verified: {sleep_rep:?}"
    );

    // AFTER SLEEP: Test on STRICTLY HELD-OUT UNSEEN SHAPES (`use_kbank = false`, PURE distilled backbone!)
    let pure_backbone_gate = ReducibilityGateConfig {
        use_kbank: false,
        ..gate_cfg
    };
    let mut fill_o1_exact = 0usize;
    let mut fill_o1_rollouts = 0usize;
    for s in 0..4u64 {
        let mut rng_h = DetRng::new(0xF100 + s * 17);
        let puz =
            sample_compositional_puzzle(CompositionalTask::EnclosedInteriorFill, true, &mut rng_h);
        let demos = vec![
            (puz.demo_in[0], puz.demo_out[0]),
            (puz.demo_in[1], puz.demo_out[1]),
            (puz.query_in, puz.query_out),
        ];
        let out = deliberate_reducibility_gated(&mut mind, &demos, pure_backbone_gate);
        assert!(
            !out.used_system2 && out.rollouts_used == 0,
            "held-out Fill shape {s} MUST solve in O(1) (0 rollouts, use_kbank=false): {out:?}"
        );
        assert!(out.epistemic_gap_q12 <= gate_cfg.tau_q12);
        if out.demo_score_q12 == Q12_ONE {
            fill_o1_exact += 1;
        }
        fill_o1_rollouts += out.rollouts_used;
    }
    assert_eq!(fill_o1_exact, 4);
    assert_eq!(fill_o1_rollouts, 0);

    let mut rng_mh = DetRng::new(0xF299);
    let puz_mir_heldout = sample_compositional_puzzle(
        CompositionalTask::Primitive(PrimitiveOp::MirrorH),
        true,
        &mut rng_mh,
    );
    let mir_heldout = vec![
        (puz_mir_heldout.demo_in[0], puz_mir_heldout.demo_out[0]),
        (puz_mir_heldout.demo_in[1], puz_mir_heldout.demo_out[1]),
        (puz_mir_heldout.query_in, puz_mir_heldout.query_out),
    ];
    let post_mir = deliberate_reducibility_gated(&mut mind, &mir_heldout, pure_backbone_gate);
    assert!(
        !post_mir.used_system2
            && post_mir.rollouts_used == 0
            && post_mir.demo_score_q12 == Q12_ONE,
        "held-out MirrorH MUST solve in O(1) with 0 rollouts: {post_mir:?}"
    );

    // NEGATIVE / NOVELTY CONTROL: Genuinely UNCOMPILED 2-op CoreOp task (`Rot90` = `[Transpose, ReverseAxis0]`, NEVER trained!)
    // Mechanism #1 MUST detect high epistemic gap (`> tau`) and AUTOMATICALLY escalate to System-2 Loop A!
    let mut rng_nov = DetRng::new(0xC303);
    let puz_novel = sample_compositional_puzzle(
        CompositionalTask::Primitive(PrimitiveOp::Rot90),
        true,
        &mut rng_nov,
    );
    let novel_demos = vec![
        (puz_novel.demo_in[0], puz_novel.demo_out[0]),
        (puz_novel.demo_in[1], puz_novel.demo_out[1]),
        (puz_novel.query_in, puz_novel.query_out),
    ];
    let novel_out = deliberate_reducibility_gated(&mut mind, &novel_demos, gate_cfg);
    assert!(
        novel_out.used_system2 && novel_out.rollouts_used > 0,
        "genuinely novel uncompiled Rot90 MUST still trigger System 2 deliberation: {novel_out:?}"
    );
    assert!(
        novel_out.epistemic_gap_q12 > gate_cfg.tau_q12,
        "novel task epistemic gap ({}) must exceed tau ({})",
        novel_out.epistemic_gap_q12,
        gate_cfg.tau_q12
    );
    assert_eq!(novel_out.demo_score_q12, Q12_ONE);

    eprintln!(
        "[M13 TEST 2 PASS] Mechanism #1 & #2: pre_fill={} r (prio={}) vs pre_mir={} r (prio={}) -> sleep_compile graduated={}/2, forgotten={} -> heldout_fill=4/4 O(1) (0 r, 100% savings!), heldout_mir=O(1) (0 r) | novel Rot90 gap={} > tau={} -> escalated System-2 ({} r, score={})",
        pre_fill.rollouts_used,
        fill_prio,
        pre_mir.rollouts_used,
        mir_prio,
        sleep_rep.graduated_to_o1,
        sleep_rep.active_forgotten_total,
        novel_out.epistemic_gap_q12,
        gate_cfg.tau_q12,
        novel_out.rollouts_used,
        novel_out.demo_score_q12,
    );
}

// ============================================================================
// TEST 3: Learned 3D Chess from Physical `WaveScroll` Rulebook (ZERO Hardcoded Engine!)
// ============================================================================

/// External physical chessboard environment helper (STRICTLY part of the test world, NEVER inside
/// `AgentMindV2`!). Computes physical move legality & optical ray occluders for Light pieces
/// (`1=P, 2=R, 3=N, 4=B, 6=K`) on an 8x8 board (`row 0..7`, `col 0..7`, Light advances `+dr`).
fn env_chess_ray_occluders(board: &[u8; GRID_CELLS], from_sq: usize, to_sq: usize) -> i32 {
    let fr = (from_sq / 8) as i32;
    let fc = (from_sq % 8) as i32;
    let tr = (to_sq / 8) as i32;
    let tc = (to_sq % 8) as i32;
    let dr = tr - fr;
    let dc = tc - fc;
    if dr == 0 && dc == 0 {
        return 0;
    }
    if dr != 0 && dc != 0 && dr.abs() != dc.abs() {
        return 0;
    }
    let sr = dr.signum();
    let sc = dc.signum();
    let steps = dr.abs().max(dc.abs());
    let mut occ = 0i32;
    for s in 1..steps {
        let r = (fr + sr * s) as usize;
        let c = (fc + sc * s) as usize;
        if board[r * 8 + c] != 0 {
            occ += 1;
        }
    }
    occ
}

fn env_chess_ground_truth(
    board: &[u8; GRID_CELLS],
    from_sq: usize,
    to_sq: usize,
) -> PhysicalChessFeedback {
    if from_sq == to_sq || from_sq >= 64 || to_sq >= 64 {
        return PhysicalChessFeedback::Illegal;
    }
    let src = board[from_sq];
    let dst = board[to_sq];
    if src == 0 || src > 6 {
        return PhysicalChessFeedback::Illegal;
    }
    if dst >= 1 && dst <= 6 {
        return PhysicalChessFeedback::Illegal;
    }
    let fr = (from_sq / 8) as i32;
    let fc = (from_sq % 8) as i32;
    let tr = (to_sq / 8) as i32;
    let tc = (to_sq % 8) as i32;
    let dr = tr - fr;
    let dc = tc - fc;
    let adr = dr.abs();
    let adc = dc.abs();
    let occ = env_chess_ray_occluders(board, from_sq, to_sq);
    let is_enemy = dst >= 7;

    let legal = match src {
        1 => (dr == 1 && dc == 0 && dst == 0) || (dr == 1 && adc == 1 && is_enemy),
        2 => ((adr == 0) ^ (adc == 0)) && occ == 0,
        3 => (adr == 2 && adc == 1) || (adr == 1 && adc == 2),
        4 => adr > 0 && adr == adc && occ == 0,
        6 => adr <= 1 && adc <= 1 && (adr + adc > 0),
        _ => false,
    };
    if !legal {
        PhysicalChessFeedback::Illegal
    } else if is_enemy {
        PhysicalChessFeedback::LegalCapture
    } else {
        PhysicalChessFeedback::LegalQuiet
    }
}

fn sample_chess_case(
    rng: &mut DetRng,
    piece: u8,
    desired: PhysicalChessFeedback,
    rulebook_tokens: &[u16],
    board_occluded: bool,
) -> (ChessMoveObservation, PhysicalChessFeedback) {
    for _ in 0..400 {
        let mut board = [0u8; GRID_CELLS];
        let fr = (1 + (rng.next_u64() % 5)) as usize;
        let fc = (1 + (rng.next_u64() % 6)) as usize;
        let from_sq = fr * 8 + fc;
        board[from_sq] = piece;
        for _ in 0..4 {
            let sq = (rng.next_u64() % 64) as usize;
            if board[sq] == 0 {
                board[sq] = if (rng.next_u64() & 1) == 0 {
                    1 + (rng.next_u64() % 4) as u8
                } else {
                    7 + (rng.next_u64() % 4) as u8
                };
            }
        }
        let tr = (rng.next_u64() % 8) as usize;
        let tc = (rng.next_u64() % 8) as usize;
        let to_sq = tr * 8 + tc;
        if to_sq == from_sq {
            continue;
        }
        if desired == PhysicalChessFeedback::LegalCapture && board[to_sq] < 7 {
            board[to_sq] = 7 + (rng.next_u64() % 4) as u8;
        } else if desired == PhysicalChessFeedback::LegalQuiet {
            board[to_sq] = 0;
        }
        let fb = env_chess_ground_truth(&board, from_sq, to_sq);
        if fb == desired {
            let occ = env_chess_ray_occluders(&board, from_sq, to_sq);
            return (
                ChessMoveObservation {
                    board,
                    from_sq,
                    to_sq,
                    ray_occluders: occ,
                    rulebook_tokens: rulebook_tokens.to_vec(),
                    board_occluded,
                },
                fb,
            );
        }
    }
    panic!("failed to sample chess case for piece={piece} desired={desired:?}");
}

#[test]
fn m13_learned_chess_from_physical_rulebook_zero_hardcoded_engine() {
    // 1. Read the ACTUAL Stage-1 Physical 3D Chess Rulebook WaveScroll from `starter_curriculum_corpus()`!
    let corpus = starter_curriculum_corpus();
    let rulebook_vol = corpus
        .iter()
        .find(|v| v.volume.volume_id == 2)
        .expect("Stage-1 Physical 3D Chess Rulebook volume_id=2 must exist");
    let mut tok = MorphemePredLang::new(150);
    let rule_refs: Vec<&str> = rulebook_vol.volume.pages.iter().map(String::as_str).collect();
    tok.fit_corpus(&rule_refs);
    let rulebook_tokens = tok.encode_readonly(&rulebook_vol.volume.pages[1..=2].join(" "));
    assert!(
        rulebook_tokens.len() >= 12,
        "physical WaveScroll rulebook must encode into real morpheme tokens"
    );

    let pieces = [1u8, 2, 3, 4, 6]; // Pawn, Rook, Knight, Bishop, King
    let classes = [
        PhysicalChessFeedback::Illegal,
        PhysicalChessFeedback::LegalQuiet,
        PhysicalChessFeedback::LegalCapture,
    ];

    // 2. Build strictly disjoint TRAIN (`seed=0xC4E5_0001`) and HELD-OUT TEST (`seed=0xC4E5_9999`) boards!
    let mut train_rng = DetRng::new(0xC4E5_0001);
    let mut train_cases = Vec::new();
    for _ in 0..8 {
        for &p in &pieces {
            for &cls in &classes {
                train_cases.push(sample_chess_case(
                    &mut train_rng,
                    p,
                    cls,
                    &rulebook_tokens,
                    false,
                ));
            }
        }
    }

    let mut test_rng = DetRng::new(0xC4E5_9999);
    let mut test_cases = Vec::new();
    for _ in 0..4 {
        for &p in &pieces {
            for &cls in &classes {
                test_cases.push(sample_chess_case(
                    &mut test_rng,
                    p,
                    cls,
                    &rulebook_tokens,
                    false,
                ));
            }
        }
    }

    // Also build 20 held-out tactical choice boards: 1 LegalCapture + 1 LegalQuiet + 2 Illegal moves
    let mut tactical_boards = Vec::new();
    for i in 0..20 {
        let p = pieces[i % pieces.len()];
        let (cap_obs, _) = sample_chess_case(
            &mut test_rng,
            p,
            PhysicalChessFeedback::LegalCapture,
            &rulebook_tokens,
            false,
        );
        let (quiet_obs, _) = sample_chess_case(
            &mut test_rng,
            p,
            PhysicalChessFeedback::LegalQuiet,
            &rulebook_tokens,
            false,
        );
        let (ill1_obs, _) = sample_chess_case(
            &mut test_rng,
            p,
            PhysicalChessFeedback::Illegal,
            &rulebook_tokens,
            false,
        );
        let (ill2_obs, _) = sample_chess_case(
            &mut test_rng,
            p,
            PhysicalChessFeedback::Illegal,
            &rulebook_tokens,
            false,
        );
        tactical_boards.push(vec![ill1_obs, quiet_obs, cap_obs, ill2_obs]);
    }

    // 3. Train `3.25M` `AgentMindV2` purely through Online E-Prop + Sleep BPTT + `KBank` counterexamples!
    let mut trained = BlanketEnforcedResident::new(1, MindConfig::default_verified(303), 100_000_000);
    let mut untrained =
        BlanketEnforcedResident::new(2, MindConfig::default_verified(303), 100_000_000);

    for epoch in 0..5 {
        let lr = if epoch < 3 { 768 } else { 512 };
        for (idx, (obs, fb)) in train_cases.iter().enumerate() {
            let record = epoch == 0 && (idx % 2 == 0);
            let _ = train_chess_move_step(
                &mut trained,
                obs,
                *fb,
                lr,
                record,
                (epoch * train_cases.len() + idx) as u32,
            );
        }
        let _ = trained.sleep_bptt_epoch(6, 16, 128);
    }

    assert!(
        !trained.kbank.counterexamples.is_empty(),
        "learning chess legality must log real illegal-move counterexamples in KBank!"
    );

    // 4. Evaluate on STRICTLY HELD-OUT UNSEEN CHESS POSITIONS vs Untrained & Board-Occluded controls!
    let eval_suite =
        |mind: &mut BlanketEnforcedResident, occlude_board: bool| -> (usize, usize, usize) {
            let mut exact3 = 0usize;
            let mut legal_bin = 0usize;
            for (obs, fb) in &test_cases {
                let mut eval_obs = obs.clone();
                if occlude_board {
                    eval_obs.board_occluded = true;
                }
                let (probs, pred_cls) = predict_chess_move_probs_q12(mind, &eval_obs);
                if pred_cls == *fb {
                    exact3 += 1;
                }
                let pred_is_legal = (probs[1] + probs[2]) > probs[0];
                let true_is_legal = *fb != PhysicalChessFeedback::Illegal;
                if pred_is_legal == true_is_legal {
                    legal_bin += 1;
                }
            }
            let mut tactical_cap_hits = 0usize;
            for cands in &tactical_boards {
                let eval_cands: Vec<ChessMoveObservation> = cands
                    .iter()
                    .map(|c| {
                        let mut x = c.clone();
                        if occlude_board {
                            x.board_occluded = true;
                        }
                        x
                    })
                    .collect();
                let (best_idx, _) = choose_learned_chess_move(mind, &eval_cands);
                if best_idx == 2 {
                    tactical_cap_hits += 1;
                }
            }
            (exact3, legal_bin, tactical_cap_hits)
        };

    let (tr_exact3, tr_legal, tr_tactical) = eval_suite(&mut trained, false);
    let (un_exact3, un_legal, un_tactical) = eval_suite(&mut untrained, false);
    let (occ_exact3, occ_legal, occ_tactical) = eval_suite(&mut trained, true);

    let total = test_cases.len();
    assert!(
        tr_legal * 100 >= total * 80,
        "trained held-out legal/illegal accuracy {tr_legal}/{total} must be >= 80%"
    );
    assert!(
        tr_exact3 * 100 >= total * 72,
        "trained held-out 3-class (Illegal/Quiet/Capture) accuracy {tr_exact3}/{total} must be >= 72%"
    );
    assert!(
        tr_tactical >= 15,
        "trained held-out tactical capture selection {tr_tactical}/20 must be >= 15/20 (75%)"
    );
    assert!(
        tr_exact3 >= un_exact3 + 18,
        "trained ({tr_exact3}/{total}) must massively beat untrained ({un_exact3}/{total})"
    );
    assert!(
        tr_exact3 >= occ_exact3 + 18,
        "trained ({tr_exact3}/{total}) must massively beat board-occluded control ({occ_exact3}/{total})"
    );
    assert!(
        tr_tactical > un_tactical && tr_tactical > occ_tactical,
        "trained tactical captures ({tr_tactical}/20) must beat untrained ({un_tactical}/20) and occluded ({occ_tactical}/20)"
    );

    assert_eq!(TOK_CHESS_ILLEGAL, 200);
    assert_eq!(TOK_CHESS_LEGAL_QUIET, 201);
    assert_eq!(TOK_CHESS_LEGAL_CAPTURE, 202);

    eprintln!(
        "[M13 TEST 3 PASS] Learned Chess (ZERO hardcoded engine, Stage-1 WaveScroll Rulebook): held-out legal_bin={}/{} ({:.1}%), 3-class={}/{} ({:.1}%), tactical_capture={}/20 | Untrained: legal={}/{}, 3-class={}/{}, cap={}/20 | Board-Occluded: legal={}/{}, 3-class={}/{}, cap={}/20 | KBank counterexamples={}",
        tr_legal,
        total,
        100.0 * tr_legal as f64 / total as f64,
        tr_exact3,
        total,
        100.0 * tr_exact3 as f64 / total as f64,
        tr_tactical,
        un_legal,
        total,
        un_exact3,
        total,
        un_tactical,
        occ_legal,
        total,
        occ_exact3,
        total,
        occ_tactical,
        trained.kbank.counterexamples.len(),
    );
}

// ============================================================================
// TEST 4: Morpheme `PredLang` Staged Open-Corpus Reading + Non-Echo Q&A + Socratic Critique
// ============================================================================

#[test]
fn m13_morpheme_predlang_reading_and_socratic_multi_draft_critique() {
    // 1. Load ONLY open-shelf Stage 1/2/3 volumes (`zone < SEALED_EVAL_ZONE`)!
    let corpus = starter_curriculum_corpus();
    let open_pages: Vec<String> = corpus
        .iter()
        .filter(|v| v.volume.address.zone < SEALED_EVAL_ZONE)
        .flat_map(|v| v.volume.pages.iter().cloned())
        .collect();
    assert!(
        open_pages.len() >= 18,
        "starter curriculum open shelves must contain >= 18 pages, got {}",
        open_pages.len()
    );

    let train_passages: Vec<&str> = open_pages.iter().map(String::as_str).collect();
    let heldout_unseen_passages: Vec<&str> = vec![
        "red glows warm while blue cools toward sky and stone resists compression across walls",
        "the rook moves horizontally along unobstructed ranks while the bishop glides diagonally",
        "an honest witness checks direct sight against physical measurements rather than rumor",
        "a watershed channels rain downhill into rivers while deeper water absorbs red light",
        "practical wisdom and open inquiry test claims with evidence against dogmatic conformity",
    ];

    // 2. Fit pure-integer `MorphemePredLang` strictly on the open-shelf training corpus!
    let mut tok = MorphemePredLang::new(199);
    tok.fit_corpus(&train_passages);
    assert!(tok.sym_to_id.len() >= 100);
    // Verify productive morphological decomposition works on unseen inflected forms!
    let morph_ids = tok.encode_readonly("unbroken reread observers scrolls measured");
    assert!(
        morph_ids.len() >= 6,
        "MorphemePredLang must decompose unseen prefix/suffix inflections into multiple morpheme IDs, got {morph_ids:?}"
    );

    // 3. Train `3.25M` `AgentMindV2` on staged open-corpus reading + grounded reading Q&A!
    let mut trained = BlanketEnforcedResident::new(1, MindConfig::default_verified(404), 100_000_000);
    let mut untrained =
        BlanketEnforcedResident::new(2, MindConfig::default_verified(404), 100_000_000);

    let pre_eval = eval_reading_language_model(&mut untrained, &tok, &heldout_unseen_passages, 4);
    assert!(pre_eval.windows_evaluated >= 25);

    let qa_pairs = [
        ("what does stone resist", "compression"),
        ("how does rook move", "horizontally"),
        ("how does bishop move", "diagonally"),
        ("what does mill defend", "inquiry"),
        ("what does watershed collect", "rain"),
    ];

    // Stage 1 -> Stage 2 -> Stage 3 reading passes + grounded Q&A + Sleep BPTT
    for epoch in 0..3 {
        let _ = train_reading_language_model(&mut trained, &tok, &train_passages[..10], 4, 1, 512);
        let _ = train_reading_language_model(&mut trained, &tok, &train_passages[10..], 4, 1, 512);
        for pass in 0..8 {
            for (q, a) in &qa_pairs {
                train_reading_qa_pair(&mut trained, &mut tok, q, a, 896, epoch == 0 && pass < 3);
            }
        }
        let _ = trained.sleep_bptt_epoch(6, 16, 128);
    }
    // Brief post-sleep grounded reading Q&A consolidation (keeps LM intact while sharpening BOS_READING_QA!)
    for _ in 0..4 {
        for (q, a) in &qa_pairs {
            train_reading_qa_pair(&mut trained, &mut tok, q, a, 640, false);
        }
    }
    for (_, a) in &qa_pairs {
        assert!(
            tok.sym_to_id.contains_key(*a),
            "Q&A answer word {a:?} must be interned in MorphemePredLang"
        );
    }

    let post_eval = eval_reading_language_model(&mut trained, &tok, &heldout_unseen_passages, 4);
    assert!(
        post_eval.mean_bpt_q12 + 250 < pre_eval.mean_bpt_q12,
        "held-out reading perplexity must strictly drop: post={} bpt_q12 vs pre={} bpt_q12",
        post_eval.mean_bpt_q12,
        pre_eval.mean_bpt_q12
    );
    assert!(
        post_eval.top1_hits > pre_eval.top1_hits,
        "held-out next-morpheme top1 hits ({}) must strictly beat untrained ({})",
        post_eval.top1_hits,
        pre_eval.top1_hits
    );

    // 4. Strictly Read-Only Non-Echo Reading Q&A (`0%` prompt echo, ZERO weight/vocab/replay mutation!)
    let lm_head_before = trained.backbone.w_lm_head.clone();
    let tok_embed_before = trained.backbone.tok_embed.clone();
    let router0_before = trained.backbone.layers[0].w_router.clone();
    let expert0_q_before = trained.backbone.layers[0].experts[0].w_up.q.clone();
    let replay_len_before = trained.memory.replay_episodes.len();
    let vocab_before_qa = tok.sym_to_id.len();
    let mut qa_hits = 0usize;
    for (q, expected) in &qa_pairs {
        let ans = query_reading_non_echo(&mut trained, &tok, q);
        if ans.as_deref() == Some(*expected) {
            qa_hits += 1;
        }
    }
    assert!(
        qa_hits >= 4,
        "non-echo reading Q&A must answer >= 4/5 grounded questions accurately, got {qa_hits}/5"
    );
    let distractor_ans = query_reading_non_echo(&mut trained, &tok, "glorp snarkle blivets?");
    assert!(
        !matches!(
            distractor_ans.as_deref(),
            Some("glorp") | Some("snarkle") | Some("blivets")
        ),
        "non-echo reading Q&A must NEVER echo unseen distractor words: {distractor_ans:?}"
    );
    assert_eq!(
        trained.backbone.w_lm_head, lm_head_before,
        "read-only reading Q&A must leave w_lm_head 100% bit-identical!"
    );
    assert_eq!(
        trained.backbone.tok_embed, tok_embed_before,
        "read-only reading Q&A must leave tok_embed 100% bit-identical!"
    );
    assert_eq!(
        trained.backbone.layers[0].w_router, router0_before,
        "read-only reading Q&A must leave MoE router weights 100% bit-identical!"
    );
    assert_eq!(
        trained.backbone.layers[0].experts[0].w_up.q, expert0_q_before,
        "read-only reading Q&A must leave 2*E8 expert weights 100% bit-identical!"
    );
    assert_eq!(
        trained.memory.replay_episodes.len(),
        replay_len_before,
        "read-only reading Q&A must NEVER record replay episodes!"
    );
    assert_eq!(
        tok.sym_to_id.len(),
        vocab_before_qa,
        "read-only reading Q&A must NEVER intern new vocabulary tokens!"
    );

    // 5. Evidence-Checked `SocraticTutor` Multi-Draft Critique (Mechanism #1 Gated!)
    let fast_crit = socratic_multi_draft_critique(
        &mut trained,
        &tok,
        "how does rook move",
        &["horizontally", "ranks"],
        &["diagonally"],
        3200,
    );
    assert!(
        !fast_crit.escalated_multi_draft && fast_crit.drafts_evaluated == 1,
        "confident evidence-consistent query must stay on O(1) single-draft fast path: {fast_crit:?}"
    );
    assert_eq!(fast_crit.rejected_contradictions, 0);

    let cx_before = trained.kbank.counterexamples.len();
    let crit = socratic_multi_draft_critique(
        &mut trained,
        &tok,
        "how does rook move",
        &["diagonally"],
        &["horizontally"],
        3200,
    );
    assert!(
        crit.escalated_multi_draft && crit.drafts_evaluated == 3,
        "contradicted draft must escalate to evidence-checked 3-draft Socratic critique: {crit:?}"
    );
    assert!(
        crit.rejected_contradictions >= 1,
        "Socratic critique must reject the contradicted draft: {crit:?}"
    );
    assert_ne!(
        crit.chosen_reply, "horizontally",
        "Socratic critique must NOT emit the contradicted word!"
    );
    assert!(
        trained.kbank.counterexamples.len() > cx_before,
        "Socratic critique must record rejected draft as a CounterexampleRecord in KBank!"
    );

    eprintln!(
        "[M13 TEST 4 PASS] Morpheme PredLang Reading + Socratic Critique: held-out bpt_q12 {} -> {} (top1 {}/{} -> {}/{}) | Non-echo QA={}/5 (0% echo, 0-LSB invariant) | Socratic fast_path=1 draft (escalated={}) vs contradicted=3 drafts (rejected={}, chosen={:?}, kbank_cx={})",
        pre_eval.mean_bpt_q12,
        post_eval.mean_bpt_q12,
        pre_eval.top1_hits,
        pre_eval.windows_evaluated,
        post_eval.top1_hits,
        post_eval.windows_evaluated,
        qa_hits,
        fast_crit.escalated_multi_draft,
        crit.rejected_contradictions,
        crit.chosen_reply,
        trained.kbank.counterexamples.len(),
    );
}
