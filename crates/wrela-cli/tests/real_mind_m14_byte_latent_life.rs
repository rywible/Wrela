//! Wave 3 Track 2 (`@real-mind` M14) Verification Suite:
//! 1. Exact Pure-Integer 256-Byte `AutoregressiveCe` (`0-LSB` math matching `#508/#509`) &
//!    3-Step Q15 Newton-Schulz Integer-Muon convergence + `ByteLatentConfig` accounting.
//! 2. Tokenizer-Free 4-Rate Byte-Latent Cortical Backbone (`@fast 1x -> @med ~4x -> @slow ~16x
//!    -> @deep ~64x`) over 512–2,048 raw UTF-8 byte contexts, proving `>= 3.0x` emergent
//!    dynamic surprise/entropy chunking compression and held-out `bits/byte` reduction.
//! 3. Zero Offline Text Injection — Pure `BlanketScope` Embodied Life Loop (`OstensiveTutor` +
//!    Behind-Wall Occluded `0/9` Control, `VoluntaryShelfLookup` + Fail-Closed Zone-15 Control,
//!    `PhysicalChessTurn` with `chess_pieces_closed == 32` conservation, `PeerSocraticDebate`
//!    with Mechanism #1 `4..=16` multi-draft critique, circadian sleep replaying strictly private
//!    `EmbodiedLifeJournal`, and `0%` prompt echo read-only multi-turn byte generation).
//! 4. Backwards-Compatible `WMIND03` (`ExactE8I8` `0-LSB` + `PackedE8Shell1Bit` `1.0 bit/weight`)
//!    persistence alongside `WMIND01` & `WMIND02`, with fail-closed CRC32 & Zone-15 security!

use wrela_flash::gutenberg_pack::{starter_curriculum_corpus, SEALED_EVAL_ZONE};
use wrela_host::real_mind::{
    autoregressive_byte_ce_q12, decode_wmind_bytes, encode_ostensive_sensory_flat,
    encode_wmind02_bytes, encode_wmind03_bytes, encode_wmind_bytes, ingest_sensorium_event,
    is_valid_2e8_point, query_embodied_byte_reply, run_circadian_sleep_day,
    BlanketEnforcedResident, ByteLatentBackbone, ByteLatentConfig, ChessMoveObservation,
    EmbodiedSensoriumError, EmbodiedSensoriumEvent, MindConfig, PhysicalChessFeedback,
    RealMindDialogueResident, SensoriumSourceTag, Wmind02PackMode, BYTE_VOCAB, GRID_CELLS,
    Q12_ONE, WMIND03_MAGIC,
};

// ============================================================================
// TEST 1: Exact Pure-Integer `AutoregressiveCe` (`0-LSB`) & Accounting
// ============================================================================

#[test]
fn m14_autoregressive_ce_0lsb_exact_math_and_muon_convergence() {
    // 1. Uniform logits -> exact 8.000 bits/byte (`32_768` Q12) & zero-sum Q15 gradient!
    let uniform = [0i32; BYTE_VOCAB];
    let (ce_u, g_q15_u, g_q11_u) = autoregressive_byte_ce_q12(&uniform, b'a');
    assert_eq!(
        ce_u,
        8 * Q12_ONE,
        "uniform 256-byte softmax CE must equal exact 8.000 bpb (32768 Q12), got {ce_u}"
    );
    let sum_g15: i64 = g_q15_u.iter().map(|&v| v as i64).sum();
    assert!(
        sum_g15.abs() <= 256,
        "exact softmax backward gradient sum must be ~0, got {sum_g15}"
    );
    for &v in &g_q11_u {
        assert!((-2048..=2048).contains(&v), "d_logit_q11 out of bounds: {v}");
    }

    // 2. Strongly peaked target logit (`12.0` nat gap = `49_152` Q12 -> `255 * e^-12 = 0.0016` -> `< 100 Q12`)
    let mut peaked = [-16_384i32; BYTE_VOCAB];
    peaked[b'W' as usize] = 32_768;
    let (ce_p, _, _) = autoregressive_byte_ce_q12(&peaked, b'W');
    assert!(
        ce_p < 100,
        "peaked target logit must yield near-0 bpb (< 100 Q12), got {ce_p}"
    );

    // 3. Zero-alloc `ByteLatentConfig::accounting_estimate()` matches exact `ByteLatentBackbone::new`!
    let cfg_def = ByteLatentConfig::default_verified(77);
    let est_def = cfg_def.accounting_estimate();
    let real_def = ByteLatentBackbone::new(cfg_def).accounting();
    assert_eq!(est_def.total_learned_params, real_def.total_learned_params);
    assert_eq!(est_def.fast_params, real_def.fast_params);
    assert_eq!(est_def.med_params, real_def.med_params);
    assert_eq!(est_def.slow_params, real_def.slow_params);
    assert_eq!(est_def.deep_params, real_def.deep_params);

    let est_med = ByteLatentConfig::scale_medium(77).accounting_estimate();
    let est_lrg = ByteLatentConfig::scale_large(77).accounting_estimate();
    assert!(est_med.total_learned_params > est_def.total_learned_params * 5);
    assert!(est_lrg.total_learned_params > est_med.total_learned_params * 5);

    // 4. Bit-exact `0-LSB` deterministic parity across twin backbones + 3-step Q15 Muon convergence!
    let mut a = ByteLatentBackbone::new(ByteLatentConfig::default_verified(101));
    let mut b = ByteLatentBackbone::new(ByteLatentConfig::default_verified(101));
    let sample = b"Light travels in straight rays through clear air and bends at the water surface by Snell refraction. Stone resists compression and muffles sound across walls.";
    let pre = a.eval_byte_sequence_ce(sample, None, 0);
    for _ in 0..12 {
        let _ = a.train_byte_sequence_ce_bptt(sample, None, 0, 512, 128);
        let _ = b.train_byte_sequence_ce_bptt(sample, None, 0, 512, 128);
    }
    assert_eq!(
        a.weight_hash(),
        b.weight_hash(),
        "twin ByteLatentBackbones must remain 0-LSB bit-exact across Muon BPTT!"
    );
    let post = a.eval_byte_sequence_ce(sample, None, 0);
    assert!(
        post.mean_bpb_q12 + 4096 < pre.mean_bpb_q12,
        "3-step Q15 Muon BPTT must drive autoregressive byte CE sharply down: pre={} -> post={}",
        pre.mean_bpb_q12,
        post.mean_bpb_q12
    );
    assert!(
        post.top1_hits > pre.top1_hits + 20,
        "top-1 next-byte accuracy must jump cleanly: pre={} -> post={}",
        pre.top1_hits,
        post.top1_hits
    );

    eprintln!(
        "[M14 TEST 1 PASS] AutoregressiveCe 0-LSB (uniform={} Q12 == 8.000 bpb, peaked={} Q12) | ByteLatent params: default={}, medium={}, large={} (est WMIND03={:.1} MiB) | Twin Muon BPTT 0-LSB hash={:#018x}, bpb_q12 {} -> {} (top1 {}/{} -> {}/{})",
        ce_u,
        ce_p,
        est_def.total_learned_params,
        est_med.total_learned_params,
        est_lrg.total_learned_params,
        est_lrg.estimated_wmind03_shell_bytes as f64 / (1024.0 * 1024.0),
        a.weight_hash(),
        pre.mean_bpb_q12,
        post.mean_bpb_q12,
        pre.top1_hits,
        pre.bytes_evaluated,
        post.top1_hits,
        post.bytes_evaluated,
    );
}

// ============================================================================
// TEST 2: 4-Rate Byte-Latent (`512–2048` B Context, `>= 3.0x` Chunking, Held-Out BPB Drop)
// ============================================================================

#[test]
fn m14_byte_latent_multirate_chunking_and_true_ce_bptt_512_2048_ctx() {
    // Load strictly open-shelf Stage 1/2/3 text (`zone < 15`, NEVER Zone 15!)
    let corpus = starter_curriculum_corpus();
    let open_pages: Vec<String> = corpus
        .iter()
        .filter(|v| v.volume.address.zone < SEALED_EVAL_ZONE)
        .flat_map(|v| v.volume.pages.iter().cloned())
        .collect();
    assert!(open_pages.len() >= 18);

    // Construct a real 1,024+ byte continuous lived context (testing 512–2,048 byte window!)
    let mut long_ctx = String::new();
    for p in open_pages.iter().take(8) {
        long_ctx.push_str(p);
        long_ctx.push(' ');
    }
    let long_bytes = long_ctx.as_bytes();
    assert!(
        long_bytes.len() >= 1024,
        "long lived byte context must be >= 1024 bytes, got {}",
        long_bytes.len()
    );

    // Strictly UNSEEN held-out modern English + philosophy byte passage (ZERO overlap with training!)
    let heldout_unseen_text = "Red light glows warm over the clear river cobbles while blue light cools toward the high sky. \
        The carved wooden rook glides horizontally along unobstructed files and ranks, whereas the bishop moves diagonally across open squares of one color. \
        An honest observer checks every claim against direct physical measurements and shelf records rather than unverified rumor, \
        balancing practical wisdom with open inquiry and exact integer conservation across every step.";
    let heldout_bytes = heldout_unseen_text.as_bytes();
    assert!(heldout_bytes.len() >= 450);

    let mut trained = ByteLatentBackbone::new(ByteLatentConfig::default_verified(2026));
    let mut untrained = ByteLatentBackbone::new(ByteLatentConfig::default_verified(2026));

    // Zero-update baseline on strictly unseen held-out passage + 1024+ byte context!
    let pre_hash = untrained.weight_hash();
    let pre_heldout = untrained.eval_byte_sequence_ce(heldout_bytes, None, 2);
    assert_eq!(
        untrained.weight_hash(),
        pre_hash,
        "read-only eval_byte_sequence_ce must leave weights 100% bit-identical!"
    );

    // Verify all 4 timescales (@fast 1x, @med ~4x, @slow ~16x, @deep ~64x) & >= 3.0x compression on 1024+ byte ctx!
    let long_eval = untrained.eval_byte_sequence_ce(long_bytes, None, 2);
    assert!(
        long_eval.bytes_evaluated >= 1024,
        "must process >= 1024 raw bytes in one lived context, got {}",
        long_eval.bytes_evaluated
    );
    assert!(
        long_eval.compression_ratio_q8 >= 768,
        "dynamic surprise chunking MUST achieve >= 3.00x (768 Q8) compression natively, got {} ({:.2}x)",
        long_eval.compression_ratio_q8,
        long_eval.compression_ratio_q8 as f64 / 256.0
    );
    assert!(
        long_eval.chunks_emitted >= 100 && long_eval.slow_steps >= 20 && long_eval.deep_steps >= 5,
        "all 4 cortical timescales (@fast/@med/@slow/@deep) must fire across 1024+ B ctx: {long_eval:?}"
    );

    // Train on open-shelf Stage 1/2/3 pages via TRUE autoregressive byte CE ParAD BPTT + 3-step Muon!
    for pass in 0..3 {
        let lr = if pass == 0 { 512 } else { 384 };
        let mlr = if pass == 0 { 10 } else { 8 };
        for page in &open_pages {
            let _ = trained.train_byte_sequence_ce_bptt(page.as_bytes(), None, 2, lr, mlr);
        }
    }

    let post_hash = trained.weight_hash();
    let post_heldout = trained.eval_byte_sequence_ce(heldout_bytes, None, 2);
    assert_eq!(
        trained.weight_hash(),
        post_hash,
        "post-train read-only eval must leave weights 100% bit-identical!"
    );
    assert!(
        post_heldout.compression_ratio_q8 >= 768,
        "post-train dynamic chunking must keep >= 3.00x compression, got {} ({:.2}x)",
        post_heldout.compression_ratio_q8,
        post_heldout.compression_ratio_q8 as f64 / 256.0
    );
    assert!(
        post_heldout.mean_bpb_q12 + 3000 < pre_heldout.mean_bpb_q12,
        "held-out unseen English+philosophy bits/byte must drop sharply vs untrained: pre={} ({:.3} bpb) -> post={} ({:.3} bpb)",
        pre_heldout.mean_bpb_q12,
        pre_heldout.mean_bpb_q12 as f64 / 4096.0,
        post_heldout.mean_bpb_q12,
        post_heldout.mean_bpb_q12 as f64 / 4096.0,
    );
    assert!(
        post_heldout.top1_hits > pre_heldout.top1_hits + 20,
        "held-out unseen next-byte top-1 hits must jump sharply: pre={} -> post={}",
        pre_heldout.top1_hits,
        post_heldout.top1_hits
    );

    eprintln!(
        "[M14 TEST 2 PASS] 4-Rate ByteLatent (1024+ B ctx={}, chunks={}, slow={}, deep={}, comp={:.2}x >= 3.0x) | Strictly Unseen Held-Out English+Philosophy ({} B): bpb_q12 {} ({:.3} bpb) -> {} ({:.3} bpb), top1 {}/{} -> {}/{}, post_comp={:.2}x",
        long_eval.bytes_evaluated,
        long_eval.chunks_emitted,
        long_eval.slow_steps,
        long_eval.deep_steps,
        long_eval.compression_ratio_q8 as f64 / 256.0,
        post_heldout.bytes_evaluated,
        pre_heldout.mean_bpb_q12,
        pre_heldout.mean_bpb_q12 as f64 / 4096.0,
        post_heldout.mean_bpb_q12,
        post_heldout.mean_bpb_q12 as f64 / 4096.0,
        pre_heldout.top1_hits,
        pre_heldout.bytes_evaluated,
        post_heldout.top1_hits,
        post_heldout.bytes_evaluated,
        post_heldout.compression_ratio_q8 as f64 / 256.0,
    );
}

// ============================================================================
// TEST 3: Zero Offline Text Injection — Pure `BlanketScope` Embodied Life Loop
// ============================================================================

fn obj_signature_3x3(color: usize, shape: usize) -> [i16; 8] {
    [
        if color == 0 { 920 } else if color == 1 { 140 } else { 150 },
        if color == 0 { 160 } else if color == 1 { 180 } else { 900 },
        if color == 0 { 150 } else if color == 1 { 910 } else { 170 },
        if shape == 0 { 910 } else { 160 },
        if shape == 0 { 160 } else if shape == 1 { 900 } else { 170 },
        if shape == 0 { 170 } else if shape == 1 { 160 } else { 920 },
        720,
        340,
    ]
}

#[test]
fn m14_zero_offline_injection_embodied_life_and_behind_wall_controls() {
    let mut sighted =
        BlanketEnforcedResident::new(1, MindConfig::default_verified(303), 100_000_000);
    sighted.enable_byte_latent(ByteLatentConfig::default_verified(303));

    let mut behind_wall =
        BlanketEnforcedResident::new(2, MindConfig::default_verified(303), 100_000_000);
    behind_wall.enable_byte_latent(ByteLatentConfig::default_verified(303));

    let colors = ["red", "blue", "green"];
    let shapes = ["cube", "sphere", "prism"];

    // --- DAY 1 AWAKE: Ostensive Tutor Pointing (T1-T2) on 9 physical objects (3 practice rounds) ---
    for _round in 0..3 {
        for ci in 0..3 {
            for si in 0..3 {
                let sig = obj_signature_3x3(ci, si);
                let label = format!("{} {}", colors[ci], shapes[si]);
                let rel = [(ci as i16 - 1) * 400, 0, 900 + (si as i16) * 200];

                let ev_sighted = EmbodiedSensoriumEvent::OstensiveTutorPointing {
                    surface_signature: sig,
                    target_relative_mm: rel,
                    speaker_distance_mm: 1100,
                    vis_occluded: false,
                    prompt_bytes: b"what do you see".to_vec(),
                    utterance_bytes: label.as_bytes().to_vec(),
                };
                let ev_occluded = EmbodiedSensoriumEvent::OstensiveTutorPointing {
                    surface_signature: sig,
                    target_relative_mm: rel,
                    speaker_distance_mm: 1100,
                    vis_occluded: true, // physical stone wall blocks visual LOS!
                    prompt_bytes: b"what do you see".to_vec(),
                    utterance_bytes: label.as_bytes().to_vec(),
                };
                let _ = ingest_sensorium_event(&mut sighted, &ev_sighted, 384).unwrap();
                let _ = ingest_sensorium_event(&mut behind_wall, &ev_occluded, 384).unwrap();
            }
        }
    }

    // --- DAY 1 AWAKE: Voluntary 3D Library Shelf Lookup (U1b, strictly zone < 15!) ---
    let corpus = starter_curriculum_corpus();
    for vol in corpus.iter().filter(|v| v.volume.volume_id <= 3) {
        for (pi, page) in vol.volume.pages.iter().take(2).enumerate() {
            let ev_lib = EmbodiedSensoriumEvent::VoluntaryShelfLookup {
                volume_id: vol.volume.volume_id,
                page_idx: pi as u16,
                zone_id: vol.volume.address.zone,
                title_bytes: vol.volume.title.as_bytes().to_vec(),
                page_bytes: page.as_bytes().to_vec(),
            };
            let _ = ingest_sensorium_event(&mut sighted, &ev_lib, 384).unwrap();
        }
    }

    // FAIL-CLOSED NEGATIVE CONTROL: Attempting to read Sealed Zone 15 MUST fail closed!
    let bytes_before_z15 = sighted.life_journal.total_sensorium_bytes;
    let eps_before_z15 = sighted.life_journal.episodes.len();
    let z15_err = ingest_sensorium_event(
        &mut sighted,
        &EmbodiedSensoriumEvent::VoluntaryShelfLookup {
            volume_id: 1500,
            page_idx: 0,
            zone_id: SEALED_EVAL_ZONE,
            title_bytes: b"Sealed Zone 15".to_vec(),
            page_bytes: b"Quartzite pendulum oscillation calibrated under vacuum.".to_vec(),
        },
        384,
    );
    assert_eq!(
        z15_err.unwrap_err(),
        EmbodiedSensoriumError::SealedZoneDenied {
            volume_id: 1500,
            zone_id: SEALED_EVAL_ZONE
        },
        "Zone 15 voluntary lookup MUST fail closed!"
    );
    assert_eq!(sighted.life_journal.sealed_zone_refusals, 1);
    assert_eq!(sighted.life_journal.total_sensorium_bytes, bytes_before_z15);
    assert_eq!(sighted.life_journal.episodes.len(), eps_before_z15);
    assert!(!sighted.life_journal.has_citation(1500, 0));
    assert!(sighted.life_journal.has_citation(2, 1)); // Chess Rulebook page 1 verified!

    // --- DAY 1 AWAKE: Physical 3D Chess Turn (`chess_pieces_closed == 32`) + Conservation Control ---
    let mut board = [0u8; GRID_CELLS];
    board[8 + 0] = 2; // Light Rook on a2
    board[8 + 4] = 7; // Dark Pawn on e2
    let obs_capture = ChessMoveObservation {
        board,
        from_sq: 8,
        to_sq: 12,
        ray_occluders: 0,
        rulebook_tokens: vec![20, 21, 22, 23],
        board_occluded: false,
    };
    let bad_conservation = ingest_sensorium_event(
        &mut sighted,
        &EmbodiedSensoriumEvent::PhysicalChessTurn {
            observation: obs_capture.clone(),
            feedback: PhysicalChessFeedback::LegalCapture,
            board_plus_tray_pieces: 31, // violated conservation!
            rulebook_excerpt_bytes: b"Rook moves horizontally along unobstructed ranks".to_vec(),
            move_notation_bytes: b"a2->e2".to_vec(),
        },
        512,
    );
    assert_eq!(
        bad_conservation.unwrap_err(),
        EmbodiedSensoriumError::ChessPieceConservationViolated {
            board_plus_tray: 31
        }
    );
    let _ = ingest_sensorium_event(
        &mut sighted,
        &EmbodiedSensoriumEvent::PhysicalChessTurn {
            observation: obs_capture,
            feedback: PhysicalChessFeedback::LegalCapture,
            board_plus_tray_pieces: 32,
            rulebook_excerpt_bytes: b"Rook moves horizontally along unobstructed ranks".to_vec(),
            move_notation_bytes: b"a2->e2".to_vec(),
        },
        512,
    )
    .unwrap();
    assert_eq!(sighted.life_journal.chess_turns, 1);

    // --- CIRCADIAN SLEEP (12 DAYS x 1 primary pass, constant Benna-Fusi LR): Replays STRICTLY each resident's OWN private EmbodiedLifeJournal! ---
    let sleep1 = run_circadian_sleep_day(&mut sighted, 1, 448, 64, 1400).unwrap();
    let sleep2 = run_circadian_sleep_day(&mut sighted, 1, 448, 64, 1400).unwrap();
    let sleep3 = run_circadian_sleep_day(&mut sighted, 1, 448, 64, 1400).unwrap();
    for _ in 0..8 {
        let _ = run_circadian_sleep_day(&mut sighted, 1, 448, 64, 1400).unwrap();
    }
    let sleep4 = run_circadian_sleep_day(&mut sighted, 1, 448, 64, 1400).unwrap();
    for _ in 0..4 {
        let _ = run_circadian_sleep_day(&mut behind_wall, 1, 448, 64, 1400).unwrap();
    }

    assert_eq!(sighted.life_journal.circadian_sleep_days, 12);
    assert!(
        sleep4.mean_sleep_bpb_q12 < sleep1.mean_sleep_bpb_q12,
        "circadian sleep over private journal must reduce bpb across days: day1={} -> day4={}",
        sleep1.mean_sleep_bpb_q12,
        sleep4.mean_sleep_bpb_q12
    );
    assert!(
        sighted
            .life_journal
            .episodes
            .iter()
            .all(|e| e.zone_id < SEALED_EVAL_ZONE),
        "private journal must NEVER contain any Zone-15 episode"
    );

    // --- EVALUATION 1: Behind-Wall Occlusion Control (0 visual discrimination behind wall!) ---
    let mut sighted_unique = std::collections::BTreeSet::new();
    let mut sighted_word_hits = 0usize;
    let mut sighted_onset_hits = 0usize;
    let mut sighted_bpb_sum: i64 = 0;
    let mut occluded_bpb_sum: i64 = 0;
    let mut occluded_replies = Vec::new();
    let mut occluded_hits = 0usize;

    for ci in 0..3 {
        for si in 0..3 {
            let sig = obj_signature_3x3(ci, si);
            let rel = [(ci as i16 - 1) * 400, 0, 900 + (si as i16) * 200];
            let s_flat = encode_ostensive_sensory_flat(&sig, &rel, 1100, false);
            let o_flat = encode_ostensive_sensory_flat(&sig, &rel, 1100, true);
            let expected = format!("{} {}", colors[ci], shapes[si]);
            let framed_eval = wrela_host::real_mind::frame_embodied_dialogue_bytes(
                b"what do you see",
                expected.as_bytes(),
            );
            sighted_bpb_sum += sighted
                .byte_latent
                .as_mut()
                .unwrap()
                .eval_byte_sequence_ce(&framed_eval, Some(&s_flat), 1)
                .mean_bpb_q12 as i64;
            occluded_bpb_sum += behind_wall
                .byte_latent
                .as_mut()
                .unwrap()
                .eval_byte_sequence_ce(&framed_eval, Some(&o_flat), 1)
                .mean_bpb_q12 as i64;

            let s_out = query_embodied_byte_reply(
                &mut sighted,
                b"what do you see",
                Some(&s_flat),
                1,
                24,
                &[],
                &[],
                4096,
                4,
            )
            .unwrap();
            let o_out = query_embodied_byte_reply(
                &mut behind_wall,
                b"what do you see",
                Some(&o_flat),
                1,
                24,
                &[],
                &[],
                4096,
                4,
            )
            .unwrap();

            if s_out.generated_text.contains(colors[ci]) || s_out.generated_text.contains(shapes[si])
            {
                sighted_word_hits += 1;
            }
            if s_out.generated_text.as_bytes().first().copied()
                == colors[ci].as_bytes().first().copied()
            {
                sighted_onset_hits += 1;
            }
            sighted_unique.insert(s_out.generated_text.clone());
            if o_out.generated_text.trim() == expected {
                occluded_hits += 1;
            }
            occluded_replies.push(o_out.generated_text);
        }
    }
    let sighted_mean_bpb = (sighted_bpb_sum / 9) as i32;
    let occluded_mean_bpb = (occluded_bpb_sum / 9) as i32;
    assert!(
        sighted_mean_bpb + 800 < occluded_mean_bpb && occluded_mean_bpb >= sighted_mean_bpb * 2,
        "sighted resident must achieve strictly lower bits/byte (>=2x better, >800 Q12 margin) on grounded objects than behind-wall control: sighted={sighted_mean_bpb} vs occluded={occluded_mean_bpb}"
    );
    // Behind-wall resident sees identical stone wall for all 9 objects -> MUST emit 1 identical
    // ungrounded response (cannot discriminate any visual attribute!) while sighted discriminates!
    let occluded_distinct: std::collections::BTreeSet<&String> = occluded_replies.iter().collect();
    assert_eq!(
        occluded_distinct.len(),
        1,
        "behind-wall occluded resident MUST see identical wall and produce 0 visual discrimination across all 9 objects: {occluded_replies:?}"
    );
    assert!(
        occluded_hits <= 1,
        "behind-wall exact match can be at most chance (<= 1/9), got {occluded_hits}/9"
    );
    assert!(
        sighted_unique.len() >= 5 && sighted_onset_hits >= 7 && sighted_word_hits >= 5,
        "sighted resident must visually ground & discriminate objects through BlanketScope (unique={}/9, onset={}/9, full_words={}/9, replies={:?})",
        sighted_unique.len(),
        sighted_onset_hits,
        sighted_word_hits,
        sighted_unique
    );

    // --- EVALUATION 2: Peer Socratic Contradiction Debate (`4..=16` multi-draft critique + KBank cx!) ---
    let cx_before = sighted.kbank.counterexamples.len();
    let debate_rec = ingest_sensorium_event(
        &mut sighted,
        &EmbodiedSensoriumEvent::PeerSocraticDebate {
            peer_id: 7,
            question_bytes: b"what do you see".to_vec(),
            peer_claim_bytes: b"fake neon rumor".to_vec(),
            witnessed_evidence_terms: vec!["red".into(), "cube".into(), "blue".into()],
            contradicted_terms: vec!["fake".into(), "rumor".into()],
            tau_q12: 0, // force Mechanism #1 multi-draft critique escalation!
            num_drafts: 6,
        },
        0,
    )
    .unwrap();
    let d_out = debate_rec.debate_outcome.expect("debate outcome must exist");
    assert!(d_out.escalated_multi_draft);
    assert_eq!(d_out.drafts_evaluated, 6);
    assert!(
        sighted.kbank.counterexamples.len() > cx_before,
        "peer Socratic contradiction must log a CounterexampleRecord in KBank!"
    );

    // --- EVALUATION 3: Strictly Read-Only Multi-Turn Query (`0%` prompt echo & `0-LSB` weight invariance!) ---
    let w_hash_before = sighted.byte_latent.as_ref().unwrap().weight_hash();
    let j_len_before = sighted.life_journal.episodes.len();
    let dist_out = query_embodied_byte_reply(
        &mut sighted,
        b"zxqv blorf snarkle?",
        None,
        1,
        24,
        &[],
        &[],
        4096,
        4,
    )
    .unwrap();
    let dl = dist_out.generated_text.to_ascii_lowercase();
    assert!(
        !dl.contains("zxqv") && !dl.contains("blorf") && !dl.contains("snarkle"),
        "read-only multi-turn byte generation must have 0% prompt echo on unseen gibberish: {:?}",
        dist_out.generated_text
    );
    assert_eq!(
        sighted.byte_latent.as_ref().unwrap().weight_hash(),
        w_hash_before,
        "read-only byte query must leave ByteLatentBackbone weights 100% bit-identical!"
    );
    assert_eq!(
        sighted.life_journal.episodes.len(),
        j_len_before,
        "read-only byte query must NEVER mutate EmbodiedLifeJournal!"
    );

    // Verify source provenance breakdown in private journal (100% embodied `@sensorium`!)
    assert_eq!(sighted.life_journal.ostensive_events, 27);
    assert!(sighted.life_journal.voluntary_library_reads >= 6);
    assert_eq!(sighted.life_journal.chess_turns, 1);
    assert_eq!(sighted.life_journal.socratic_debates, 1);
    assert!(sighted
        .life_journal
        .episodes
        .iter()
        .any(|e| e.source_tag == SensoriumSourceTag::LibraryShelfRead));

    eprintln!(
        "[M14 TEST 3 PASS] Zero-Offline-Injection Embodied Life: sensorium_bytes={} (ostensive=27, lib_reads={}, chess=1, debates=1, z15_refusals=1) | sleep_bpb {} -> {} -> {} -> {} | Sighted vis_bpb={} vs Behind-Wall={} | Sighted unique={}/9, color_onset={}/9, full_words={}/9 (sample={:?}) vs Behind-Wall distinct={} (hits={}/9) | Socratic multi-draft={} drafts (kbank_cx={}) | 0% prompt echo & 0-LSB read-only invariance!",
        sighted.life_journal.total_sensorium_bytes,
        sighted.life_journal.voluntary_library_reads,
        sleep1.mean_sleep_bpb_q12,
        sleep2.mean_sleep_bpb_q12,
        sleep3.mean_sleep_bpb_q12,
        sleep4.mean_sleep_bpb_q12,
        sighted_mean_bpb,
        occluded_mean_bpb,
        sighted_unique.len(),
        sighted_onset_hits,
        sighted_word_hits,
        sighted_unique.iter().take(5).collect::<Vec<_>>(),
        occluded_distinct.len(),
        occluded_hits,
        d_out.drafts_evaluated,
        sighted.kbank.counterexamples.len(),
    );
}

// ============================================================================
// TEST 4: Backwards-Compatible `WMIND03` (`WMIND01` + `WMIND02` + `WMIND03`) & Fail-Closed Security
// ============================================================================

#[test]
fn m14_wmind03_roundtrip_backward_compat_and_fail_closed_security() {
    let mut res = RealMindDialogueResident::new(1, 77);
    res.mind
        .enable_byte_latent(ByteLatentConfig::default_verified(77));

    // Feed real embodied sensorium events + circadian sleep
    let _ = ingest_sensorium_event(
        &mut res.mind,
        &EmbodiedSensoriumEvent::VoluntaryShelfLookup {
            volume_id: 2,
            page_idx: 1,
            zone_id: 0,
            title_bytes: b"Physical 3D Chess Rulebook".to_vec(),
            page_bytes: b"Rook moves horizontally or vertically along unobstructed ranks and files. Bishop glides diagonally.".to_vec(),
        },
        512,
    )
    .unwrap();
    let _ = run_circadian_sleep_day(&mut res.mind, 3, 512, 10, 1400).unwrap();

    let probe_bytes = b"Rook moves horizontally along unobstructed ranks.";
    let orig_bb_hash = res.mind.state_hash();
    let orig_bl_hash = res.mind.byte_latent.as_ref().unwrap().weight_hash();
    let orig_bpb = res
        .mind
        .byte_latent
        .as_mut()
        .unwrap()
        .eval_byte_sequence_ce(probe_bytes, None, 2)
        .mean_bpb_q12;
    let orig_reply = query_embodied_byte_reply(
        &mut res.mind,
        b"vol:2 p:1 z:0",
        None,
        2,
        24,
        &[],
        &[],
        4096,
        4,
    )
    .unwrap()
    .generated_text;

    // 1. Verify backwards compatibility: encode & decode WMIND01, WMIND02, WMIND03_exact, WMIND03_1bit!
    let w1 = encode_wmind_bytes(&res, "hearth");
    let w2 = encode_wmind02_bytes(&res, "hearth", Wmind02PackMode::ExactE8I8);
    let w3_exact = encode_wmind03_bytes(&res, "hearth", Wmind02PackMode::ExactE8I8);
    let w3_shell = encode_wmind03_bytes(&res, "hearth", Wmind02PackMode::PackedE8Shell1Bit);
    assert_eq!(&w3_exact[0..8], WMIND03_MAGIC);
    assert_eq!(&w3_shell[0..8], WMIND03_MAGIC);
    assert!(
        w3_shell.len() * 2 < w3_exact.len(),
        "WMIND03 PackedE8Shell1Bit ({}) must be >2x smaller than WMIND03 ExactE8I8 ({})",
        w3_shell.len(),
        w3_exact.len()
    );

    let (dec_w1, n1) = decode_wmind_bytes(&w1).expect("WMIND01 decode must succeed");
    assert_eq!(n1, "hearth");
    assert_eq!(dec_w1.mind.state_hash(), orig_bb_hash);
    assert!(dec_w1.mind.byte_latent.is_none());

    let (dec_w2, n2) = decode_wmind_bytes(&w2).expect("WMIND02 decode must succeed");
    assert_eq!(n2, "hearth");
    assert_eq!(dec_w2.mind.state_hash(), orig_bb_hash);
    assert!(dec_w2.mind.byte_latent.is_none());

    // 2. WMIND03 ExactE8I8 -> 100% 0-LSB identical backbone, ByteLatent, BPB, reply, and journal!
    let (mut dec_w3e, n3e) = decode_wmind_bytes(&w3_exact).expect("WMIND03 ExactE8I8 must decode");
    assert_eq!(n3e, "hearth");
    assert_eq!(dec_w3e.mind.state_hash(), orig_bb_hash);
    let dec_bl = dec_w3e
        .mind
        .byte_latent
        .as_mut()
        .expect("WMIND03 must restore ByteLatentBackbone");
    assert_eq!(
        dec_bl.weight_hash(),
        orig_bl_hash,
        "WMIND03 ExactE8I8 must restore 0-LSB identical ByteLatentBackbone weights!"
    );
    let dec_bpb = dec_bl.eval_byte_sequence_ce(probe_bytes, None, 2).mean_bpb_q12;
    assert_eq!(dec_bpb, orig_bpb);
    assert_eq!(dec_w3e.mind.life_journal, res.mind.life_journal);
    let dec_reply = query_embodied_byte_reply(
        &mut dec_w3e.mind,
        b"vol:2 p:1 z:0",
        None,
        2,
        24,
        &[],
        &[],
        4096,
        4,
    )
    .unwrap()
    .generated_text;
    assert_eq!(dec_reply, orig_reply);

    // 3. WMIND03 PackedE8Shell1Bit -> valid 2*E8 lattice points & seamlessly resumes BPTT!
    let (mut dec_w3s, n3s) =
        decode_wmind_bytes(&w3_shell).expect("WMIND03 PackedE8Shell1Bit must decode");
    assert_eq!(n3s, "hearth");
    let dec_bl_s = dec_w3s
        .mind
        .byte_latent
        .as_mut()
        .expect("WMIND03 shell must restore ByteLatentBackbone");
    for ex in &dec_bl_s.med_experts {
        for blk in ex.w_up.q.chunks_exact(8) {
            let mut arr = [0i8; 8];
            arr.copy_from_slice(blk);
            assert!(is_valid_2e8_point(&arr));
        }
    }
    let resumed = dec_bl_s.train_byte_sequence_ce_bptt(probe_bytes, None, 2, 384, 8);
    assert!(resumed.bytes_evaluated > 20);

    // 4. Fail-closed security checks (CRC32 tamper & invalid pack_mode)
    let mut bad_crc = w3_shell.clone();
    bad_crc[32] ^= 0xAA;
    assert!(decode_wmind_bytes(&bad_crc).is_err());

    let mut bad_mode = w3_shell.clone();
    bad_mode[12] = 7;
    assert!(decode_wmind_bytes(&bad_mode).is_err());

    eprintln!(
        "[M14 TEST 4 PASS] WMIND01/02/03 transparent decode: WMIND03_exact={} B (0-LSB bpb={}, journal_eps={}) -> WMIND03_1bit={} B ({:.2}x smaller, valid 2*E8, BPTT resume OK) + CRC32/mode fail-closed!",
        w3_exact.len(),
        dec_bpb,
        dec_w3e.mind.life_journal.episodes.len(),
        w3_shell.len(),
        w3_exact.len() as f64 / w3_shell.len() as f64,
    );
}
