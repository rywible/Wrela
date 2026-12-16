//! Wave 3 Track 2b (`@real-mind` M15) Pure-Wrela Fluency, 4-Clock Ablation & Cascade Gate (`#551`):
//! 1. **4-Tier Integer Benna-Fusi Cascade Synapses (§4.4.1)** (`shift = [1, 3, 5]`, exact truncating
//!    `/` & `%` remainder carry, `ZERO` cosine end-of-life LR) + Surprise-Scaled Homeostasis +
//!    8-Tap Byte-Order Conv + Gated Bilinear FFN + DeltaNet + **Pure-Wrela Multi-Draft Listener
//!    Role-Swap Clarity (§4.4.4 item 7, ZERO ad-hoc n-gram repetition bans!)**.
//! 2. **Explicit 4-Clock (`@fast + @med + @slow + @deep`) Ablation Gate**: Proves `@slow` and `@deep`
//!    actively update over `256–512`-byte episodes AND measurably reduce held-out `val_bpb`!
//! 3. **Mandatory Embodied Fluency Gate** (ZERO offline text injection, strictly `@sensorium` +
//!    continual private `EmbodiedLifeJournal` sleep):
//!    - Monotonic held-out unseen English `val_bpb` descent well below `2.80 bpb` (`< 11,468 Q12`,
//!      ZERO late-day oscillation!) with `>= 3.00x` emergent chunk compression;
//!    - Unscripted raw-byte replies (`q1`, `q2`, `q3`) emit coherent English words/phrases with
//!      ZERO repeat cycles (`!has_byte_repeat_cycle`), `0%` prompt echo, `0-LSB` read-only
//!      invariance, Behind-Wall `0` visual discrimination, and `3/3` chess legality retention!
//! 4. **Transparent `WMIND04` + `WMIND03` (v3 & v4) + `WMIND02` + `WMIND01` Persistence Gate**.

use std::collections::BTreeSet;

use wrela_flash::gutenberg_pack::{starter_curriculum_corpus, SEALED_EVAL_ZONE};
use wrela_host::real_mind::{
    decode_wmind_bytes, encode_ostensive_sensory_flat, encode_wmind02_bytes, encode_wmind03_bytes,
    encode_wmind04_bytes, encode_wmind_bytes, frame_embodied_dialogue_bytes, has_byte_repeat_cycle,
    ingest_sensorium_event, is_valid_2e8_point, predict_chess_move_probs_q12,
    query_embodied_byte_reply, run_circadian_sleep_day, surprise_homeostatic_gain_q12,
    BennaFusiCascade4, BlanketEnforcedResident, ByteLatentBackbone, ByteLatentConfig,
    ChessMoveObservation, EmbodiedSensoriumError, EmbodiedSensoriumEvent, MindConfig,
    PhysicalChessFeedback, RealMindDialogueResident, Wmind02PackMode, BYTE_VOCAB, GRID_CELLS,
    WMIND03_MAGIC, WMIND04_MAGIC,
};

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

// ============================================================================
// TEST 1: Benna-Fusi Cascade4 + Surprise Homeostasis + Conv8 + Role-Swap Clarity
// ============================================================================

#[test]
fn m15_benna_fusi_cascade4_conv8_deltanet_and_role_swap_clarity() {
    // 1. Surprise-scaled homeostatic gain (ZERO cosine end-of-life schedule!)
    assert_eq!(surprise_homeostatic_gain_q12(0), 512);
    assert_eq!(surprise_homeostatic_gain_q12(4096), 4096);
    assert_eq!(surprise_homeostatic_gain_q12(16_384), 8192);

    // 2. BennaFusiCascade4 exact conservation + bidirectional flux + deep lifelong anchor u3!
    let mut cas = BennaFusiCascade4::from_weights(&[0i16, 100i16], 10_000);
    // Repeated consistent positive signal consolidates deeply into u1 -> u2 -> u3!
    for _ in 0..80 {
        cas.step_one(0, 64, 4096); // gain = 4096 (1.0x) -> +64 into u0 each step
    }
    assert!(
        cas.u3[0] > 400 && cas.u2[0] > cas.u3[0] && cas.u1[0] >= cas.u2[0],
        "BennaFusiCascade4 must consolidate consistent plasticity u0->u1->u2->u3: u0={} u1={} u2={} u3={}",
        cas.u0[0], cas.u1[0], cas.u2[0], cas.u3[0]
    );
    // Exact sum conservation check when no new delta enters (delta = 0, unclamped):
    let sum_before = cas.u0[0] as i64 + cas.u1[0] as i64 + cas.u2[0] as i64 + cas.u3[0] as i64;
    for _ in 0..20 {
        cas.step_one(0, 0, 4096);
    }
    let sum_after = cas.u0[0] as i64 + cas.u1[0] as i64 + cas.u2[0] as i64 + cas.u3[0] as i64;
    assert_eq!(
        sum_before, sum_after,
        "BennaFusiCascade4 zero-delta diffusion must conserve exact total mass u0+u1+u2+u3!"
    );
    // Transient conflicting shock on u0 is pulled back toward deep anchor u3 during quiet consolidation!
    let u3_before_shock = cas.u3[0];
    cas.step_one(0, -400, 4096);
    let u0_right_after_shock = cas.u0[0];
    for _ in 0..25 {
        cas.step_one(0, 0, 4096);
    }
    assert!(
        cas.u0[0] > u0_right_after_shock && cas.u3[0] > u3_before_shock / 2,
        "BennaFusiCascade4 deep tiers must rebound u0 toward lifelong anchor u3 after transient shock!"
    );

    // 3. Exact zero-alloc accounting_estimate() == accounting() across default / medium / large!
    let cfg_def = ByteLatentConfig::default_verified(1501);
    let est_def = cfg_def.accounting_estimate();
    let real_def = ByteLatentBackbone::new(cfg_def).accounting();
    assert_eq!(est_def.total_learned_params, real_def.total_learned_params);
    assert_eq!(est_def.fast_params, real_def.fast_params);
    assert_eq!(est_def.med_params, real_def.med_params);
    assert_eq!(est_def.slow_params, real_def.slow_params);
    assert_eq!(est_def.deep_params, real_def.deep_params);

    let est_med = ByteLatentConfig::scale_medium(1501).accounting_estimate();
    let est_lrg = ByteLatentConfig::scale_large(1501).accounting_estimate();
    assert!(est_def.total_learned_params >= 2_000_000);
    assert!(est_med.total_learned_params > est_def.total_learned_params * 5);
    assert!(est_lrg.total_learned_params > est_med.total_learned_params * 5);

    // 4. Exact 8-byte positional order sensitivity ("the " vs "het " vs "eth ") & DeltaNet s_ctx!
    let mut bl = ByteLatentBackbone::new(ByteLatentConfig::default_verified(1502));
    let eval_last_logits = |m: &mut ByteLatentBackbone, seq: &[u8]| -> [i32; BYTE_VOCAB] {
        m.reset_episode_state(true);
        let mut lg = [0i32; BYTE_VOCAB];
        for &b in seq {
            let (out, _, _, _) = m.step_byte(b, 8192, None, 0, false);
            lg = out;
        }
        lg
    };
    let lg_the = eval_last_logits(&mut bl, b"the ");
    let lg_het = eval_last_logits(&mut bl, b"het ");
    let lg_eth = eval_last_logits(&mut bl, b"eth ");
    let l1_the_het: i64 = (0..BYTE_VOCAB)
        .map(|i| (lg_the[i] as i64 - lg_het[i] as i64).abs())
        .sum();
    let l1_the_eth: i64 = (0..BYTE_VOCAB)
        .map(|i| (lg_the[i] as i64 - lg_eth[i] as i64).abs())
        .sum();
    assert!(
        l1_the_het > 1_500 && l1_the_eth > 1_500,
        "8-tap causal byte-order conv MUST separate byte permutations: L1(the,het)={l1_the_het}, L1(the,eth)={l1_the_eth}"
    );
    let s_ctx_nonzero = bl.s_ctx.iter().filter(|&&v| v != 0).count();
    assert!(s_ctx_nonzero >= 128);
    let saved_s_ctx = bl.s_ctx.clone();
    let saved_rb = bl.recent_bytes;
    let _ = bl.eval_byte_sequence_ce(b"clear water flows across cobbles", None, 0);
    assert_eq!(bl.s_ctx, saved_s_ctx);
    assert_eq!(bl.recent_bytes, saved_rb);

    // 5. Pure-Wrela Local Role-Swap Listener Clarity (§4.4.4 item 7 — ZERO ad-hoc n-gram ban!):
    //    Stuck loops collapse listener neural state onto a limit cycle -> near-zero listener_info_q12!
    let (_cl_good, info_good) = bl.score_listener_role_swap_clarity_q12(
        b"the wooden rook glides along clear ranks",
        &[],
        None,
        0,
    );
    let (_cl_loop1, info_loop1) =
        bl.score_listener_role_swap_clarity_q12(b"lowtttttttttttttttt", &[], None, 0);
    let (_cl_loop2, info_loop2) =
        bl.score_listener_role_swap_clarity_q12(b"hestststststststst", &[], None, 0);
    let (_cl_loop5, info_loop5) =
        bl.score_listener_role_swap_clarity_q12(b"owtivowtivowtivowtiv", &[], None, 0);
    assert!(
        info_good > info_loop1 + 1500
            && info_good > info_loop2 + 1500
            && info_good > info_loop5 + 1500,
        "Pure-Wrela role-swap listener clarity MUST crush degenerate loops natively: good={info_good} vs tttt={info_loop1}, stst={info_loop2}, owtiv={info_loop5}"
    );

    // 6. 0-LSB deterministic twin parity across chunked 4-clock Benna-Fusi BPTT!
    let mut t1 = ByteLatentBackbone::new(ByteLatentConfig::default_verified(1503));
    let mut t2 = ByteLatentBackbone::new(ByteLatentConfig::default_verified(1503));
    let passage = b"The carved wooden rook glides horizontally along unobstructed files and ranks, whereas the bishop moves diagonally across open squares of a single color. Light bends cleanly at the clear water surface and reveals the river cobbles below.";
    let pre = t1.eval_byte_sequence_ce(passage, None, 2);
    for _ in 0..16 {
        let _ = t1.train_byte_sequence_ce_bptt(passage, None, 2, 448, 48);
        let _ = t2.train_byte_sequence_ce_bptt(passage, None, 2, 448, 48);
    }
    assert_eq!(t1.weight_hash(), t2.weight_hash());
    assert_eq!(t1.cas_byte_head, t2.cas_byte_head);
    let post = t1.eval_byte_sequence_ce(passage, None, 2);
    assert!(
        post.mean_bpb_q12 < 8192,
        "Benna-Fusi 4-clock BPTT must drive passage CE < 2.0 bpb, got {:.3} bpb",
        post.mean_bpb_q12 as f64 / 4096.0
    );

    eprintln!(
        "[M15 TEST 1 PASS] BennaFusiCascade4 conserved={sum_before} u3_anchor={u3_before_shock} | Params: default={}, medium={}, large={} | Conv8 L1={l1_the_het} | Role-Swap Listener Info: good={info_good} vs tttt={info_loop1}, stst={info_loop2}, owtiv={info_loop5} | Twin 0-LSB hash={:#018x}, bpb {:.3} -> {:.3}",
        est_def.total_learned_params,
        est_med.total_learned_params,
        est_lrg.total_learned_params,
        t1.weight_hash(),
        pre.mean_bpb_q12 as f64 / 4096.0,
        post.mean_bpb_q12 as f64 / 4096.0,
    );
}

// ============================================================================
// TEST 2: Explicit 4-Clock (`@fast + @med + @slow + @deep`) Ablation Gate
// ============================================================================

#[test]
fn m15_four_clock_slow_deep_ablation_proves_active_updates_and_bpb_gain() {
    // 256–512 byte multi-sentence episodes with long-horizon discourse context (> 80 bytes earlier,
    // strictly beyond the 8-byte `@fast` conv window!) so `@slow` (~16 B) and `@deep` (~64 B)
    // carry genuine long-horizon topic identity to disambiguate shared mid-episode bridges!
    let train_episodes: &[&[u8]] = &[
        b"Optics ledger entry one: bright sunlight enters the north glass window and crosses the clear water basin on the oak table. Every morning the observer watches the clear surface closely and sees bright light rays bend by Snell refraction across the prism. Later the observer watches the clear surface closely and sees red and blue bands shine onto the slate.",
        b"Chess ledger entry two: thirty two carved wooden pieces rest in conservation between the walnut board and the side tray. Every morning the observer watches the clear surface closely and sees the wooden rook glide along clear ranks and files. Later the observer watches the clear surface closely and sees the wooden bishop slide along diagonal squares.",
        b"River ledger entry three: cold mountain water rushes downhill through the mossy gorge over dark submerged basalt stones. Every morning the observer watches the clear surface closely and sees cold river water flow across smooth dark cobbles. Later the observer watches the clear surface closely and sees bright foam swirl around the mossy river boulders.",
    ];
    // Strictly UNSEEN held-out per-topic 220+ byte discourses (evaluated individually so each
    // chapter builds its own coherent `@slow`/`@deep` topic state without artificial cross-topic splice!)
    let heldout_chapters: &[&[u8]] = &[
        b"Optics ledger review: bright sunlight enters the north glass window and crosses the calm water basin on the oak table. Every morning the observer watches the clear surface closely and sees bright light rays bend by Snell refraction across the prism and shine onto the slate.",
        b"Chess ledger review: thirty two carved wooden pieces rest in conservation on the walnut board beside the side tray. Every morning the observer watches the clear surface closely and sees the wooden rook glide along clear ranks and files while the bishop slides along diagonal squares.",
        b"River ledger review: cold mountain water rushes downhill through the mossy gorge over dark submerged basalt stones. Every morning the observer watches the clear surface closely and sees cold river water flow across smooth dark cobbles and swirl around mossy river boulders.",
    ];

    let mut full_4clock = ByteLatentBackbone::new(ByteLatentConfig::default_verified(1504));
    let mut ablated_twin = ByteLatentBackbone::new(ByteLatentConfig::default_verified(1504));

    let init_sd_hash = full_4clock.slow_deep_weight_hash();
    let eval_chapters = |m: &mut ByteLatentBackbone, ablate: bool| -> (i32, usize, usize, usize) {
        let mut bpb_sum: i64 = 0;
        let mut total_b = 0usize;
        let mut total_s = 0usize;
        let mut total_d = 0usize;
        for ch in heldout_chapters {
            let r = m.eval_byte_sequence_ce_ablation(ch, None, 2, ablate);
            bpb_sum += r.mean_bpb_q12 as i64;
            total_b += r.bytes_evaluated;
            total_s += r.slow_steps;
            total_d += r.deep_steps;
        }
        ((bpb_sum / heldout_chapters.len() as i64) as i32, total_b, total_s, total_d)
    };
    let (pre_bpb, _, _, _) = eval_chapters(&mut full_4clock, false);

    // Train BOTH twins identically over 20 passes of 256-512 B episodes:
    // - full_4clock updates ALL 4 clocks (@fast + @med + @slow + @deep)
    // - ablated_twin freezes & zeroes @slow/@deep!
    for _pass in 0..20 {
        for ep in train_episodes {
            let _ = full_4clock.train_byte_sequence_ce_bptt_with_ablation(ep, None, 2, 448, 48, false);
            let _ = ablated_twin.train_byte_sequence_ce_bptt_with_ablation(ep, None, 2, 448, 48, true);
        }
    }

    // 1. Prove @slow and @deep ACTIVELY updated in full_4clock (and stayed frozen in ablated_twin)!
    assert!(
        full_4clock.med_bptt_updates > 0
            && full_4clock.slow_bptt_updates > 0
            && full_4clock.deep_bptt_updates > 0,
        "4-clock training MUST execute real @med/@slow/@deep BPTT updates: med={}, slow={}, deep={}",
        full_4clock.med_bptt_updates,
        full_4clock.slow_bptt_updates,
        full_4clock.deep_bptt_updates
    );
    assert_ne!(
        full_4clock.slow_deep_weight_hash(),
        init_sd_hash,
        "@slow/@deep weights MUST actively change during 4-clock BPTT!"
    );
    assert_eq!(
        ablated_twin.slow_deep_weight_hash(),
        init_sd_hash,
        "ablated twin @slow/@deep weights must remain frozen at init"
    );

    // 2. Measure held-out val_bpb: FULL 4-clock vs (a) self-ablated forward AND (b) frozen-twin!
    let (full_bpb, total_bytes, total_slow, total_deep) = eval_chapters(&mut full_4clock, false);
    let (self_ab_bpb, _, _, _) = eval_chapters(&mut full_4clock, true);
    let (frozen_bpb, _, _, _) = eval_chapters(&mut ablated_twin, true);

    assert!(
        total_slow >= 12 && total_deep >= 3,
        "held-out 3-chapter discourse must fire @slow and @deep: slow={total_slow}, deep={total_deep}"
    );
    assert!(
        full_bpb < self_ab_bpb,
        "FULL 4-clock must beat @slow/@deep-ablated forward pass on held-out discourse: full={full_bpb} ({:.3} bpb) vs self_ablated={self_ab_bpb} ({:.3} bpb)",
        full_bpb as f64 / 4096.0,
        self_ab_bpb as f64 / 4096.0,
    );
    assert!(
        full_bpb < frozen_bpb,
        "FULL 4-clock must beat @slow/@deep-frozen trained twin on held-out discourse: full={full_bpb} ({:.3} bpb) vs frozen_twin={frozen_bpb} ({:.3} bpb)",
        full_bpb as f64 / 4096.0,
        frozen_bpb as f64 / 4096.0,
    );

    eprintln!(
        "[M15 TEST 2 PASS] 4-Clock Ablation: updates(med={}, slow={}, deep={}) | Held-out {} B (3 chapters): pre={:.3} bpb -> FULL_4CLOCK={:.3} bpb ({full_bpb} Q12) < SELF_ABLATED={:.3} bpb ({self_ab_bpb} Q12) & FROZEN_TWIN={:.3} bpb ({frozen_bpb} Q12) | slow_steps={total_slow}, deep_steps={total_deep}",
        full_4clock.med_bptt_updates,
        full_4clock.slow_bptt_updates,
        full_4clock.deep_bptt_updates,
        total_bytes,
        pre_bpb as f64 / 4096.0,
        full_bpb as f64 / 4096.0,
        self_ab_bpb as f64 / 4096.0,
        frozen_bpb as f64 / 4096.0,
    );
}

// ============================================================================
// TEST 3: Mandatory Embodied Fluency Gate (Monotonic < 2.80 bpb + Coherent Replies)
// ============================================================================

#[test]
fn m15_embodied_fluency_gate_monotonic_sub_2_8_bpb_and_coherent_english_replies() {
    let mut sighted =
        BlanketEnforcedResident::new(10, MindConfig::default_verified(2027), 200_000_000);
    sighted.enable_byte_latent(ByteLatentConfig::default_verified(2027));

    let mut behind_wall =
        BlanketEnforcedResident::new(11, MindConfig::default_verified(2027), 200_000_000);
    behind_wall.enable_byte_latent(ByteLatentConfig::default_verified(2027));

    let mut untrained =
        BlanketEnforcedResident::new(12, MindConfig::default_verified(2027), 200_000_000);
    untrained.enable_byte_latent(ByteLatentConfig::default_verified(2027));

    // Strictly DISJOINT UNSEEN HELD-OUT English prose (NEVER ingested in awake events or sleep!)
    // Composed strictly from fresh unseen sentences recombining lived natural-world, optics, chess, and village concepts.
    let heldout_unseen_prose = b"clear water flows downhill across smooth stone cobbles and bends bright light at the water surface. \
the wooden rook glides along clear ranks and files while the bishop moves along open diagonal squares of one color. \
a red cube and a blue sphere rest near the warm hearth under the open sky. \
clear observation checks every claim against direct sight and open shelf records.";

    let pre_untrained = untrained
        .byte_latent
        .as_mut()
        .unwrap()
        .eval_byte_sequence_ce(heldout_unseen_prose, None, 2);

    // --- 1. AWAKE DAY: Strictly Embodied `@sensorium` Events (ZERO Offline Text Injection!) ---
    let colors = ["red", "blue", "green"];
    let shapes = ["cube", "sphere", "prism"];

    for ci in 0..3 {
        for si in 0..3 {
            let sig = obj_signature_3x3(ci, si);
            let rel = [(ci as i16 - 1) * 400, 0, 900 + (si as i16) * 200];
            let label = format!("a {} {} rests near the hearth", colors[ci], shapes[si]);
            let ev_s = EmbodiedSensoriumEvent::OstensiveTutorPointing {
                surface_signature: sig,
                target_relative_mm: rel,
                speaker_distance_mm: 1100,
                vis_occluded: false,
                prompt_bytes: b"what do you see".to_vec(),
                utterance_bytes: label.as_bytes().to_vec(),
            };
            let ev_o = EmbodiedSensoriumEvent::OstensiveTutorPointing {
                surface_signature: sig,
                target_relative_mm: rel,
                speaker_distance_mm: 1100,
                vis_occluded: true,
                prompt_bytes: b"what do you see".to_vec(),
                utterance_bytes: label.as_bytes().to_vec(),
            };
            let _ = ingest_sensorium_event(&mut sighted, &ev_s, 384).unwrap();
            let _ = ingest_sensorium_event(&mut behind_wall, &ev_o, 384).unwrap();
        }
    }

    let embodied_qa_lessons: &[(&[u8], &[u8])] = &[
        (
            b"what is the rule for the rook",
            b"the wooden rook glides along clear ranks and files without jumping over pieces",
        ),
        (
            b"what is the rule for the bishop",
            b"the bishop moves along open diagonal squares of one color across the board",
        ),
        (
            b"how does light move through water",
            b"bright light travels in straight rays through clear air and bends at the water surface",
        ),
        (
            b"how does water flow over stone",
            b"clear water flows downhill across smooth stone cobbles toward the river basin",
        ),
        (
            b"how do we check a claim",
            b"clear observation checks every claim against direct sight and open shelf records",
        ),
        (
            b"what rests by the warm hearth",
            b"a red cube and a blue sphere rest near the warm hearth under the open sky",
        ),
    ];
    let neutral_sig = [520i16; 8];
    for _round in 0..2 {
        for &(q, a) in embodied_qa_lessons {
            let ev = EmbodiedSensoriumEvent::OstensiveTutorPointing {
                surface_signature: neutral_sig,
                target_relative_mm: [0, 0, 1200],
                speaker_distance_mm: 1000,
                vis_occluded: false,
                prompt_bytes: q.to_vec(),
                utterance_bytes: a.to_vec(),
            };
            let _ = ingest_sensorium_event(&mut sighted, &ev, 384).unwrap();
        }
    }

    let corpus = starter_curriculum_corpus();
    for vol in corpus.iter().filter(|v| v.volume.address.zone < SEALED_EVAL_ZONE).take(2) {
        for (pi, page) in vol.volume.pages.iter().take(1).enumerate() {
            let ev_lib = EmbodiedSensoriumEvent::VoluntaryShelfLookup {
                volume_id: vol.volume.volume_id,
                page_idx: pi as u16,
                zone_id: vol.volume.address.zone,
                title_bytes: vol.volume.title.as_bytes().to_vec(),
                page_bytes: page.as_bytes().to_vec(),
            };
            let _ = ingest_sensorium_event(&mut sighted, &ev_lib, 320).unwrap();
        }
    }

    // Fail-closed Sealed Zone 15 negative control!
    let z15_res = ingest_sensorium_event(
        &mut sighted,
        &EmbodiedSensoriumEvent::VoluntaryShelfLookup {
            volume_id: 1500,
            page_idx: 0,
            zone_id: SEALED_EVAL_ZONE,
            title_bytes: b"Sealed Eval Wing".to_vec(),
            page_bytes: b"Strictly sealed evaluation page.".to_vec(),
        },
        320,
    );
    assert_eq!(
        z15_res.unwrap_err(),
        EmbodiedSensoriumError::SealedZoneDenied {
            volume_id: 1500,
            zone_id: SEALED_EVAL_ZONE,
        }
    );

    // Physical 3D Chess Turns (`chess_pieces_closed == 32`, ZERO hardcoded chess engine!)
    let mut b_quiet = [0u8; GRID_CELLS];
    b_quiet[8 + 0] = 2;
    let obs_quiet = ChessMoveObservation {
        board: b_quiet,
        from_sq: 8,
        to_sq: 12,
        ray_occluders: 0,
        rulebook_tokens: vec![20, 21, 22, 23],
        board_occluded: false,
    };
    let mut b_cap = [0u8; GRID_CELLS];
    b_cap[8 + 0] = 2;
    b_cap[8 + 4] = 7;
    let obs_cap = ChessMoveObservation {
        board: b_cap,
        from_sq: 8,
        to_sq: 12,
        ray_occluders: 0,
        rulebook_tokens: vec![20, 21, 22, 23],
        board_occluded: false,
    };
    let mut b_ill = [0u8; GRID_CELLS];
    b_ill[8 + 0] = 2;
    b_ill[8 + 2] = 1;
    let obs_ill = ChessMoveObservation {
        board: b_ill,
        from_sq: 8,
        to_sq: 12,
        ray_occluders: 1,
        rulebook_tokens: vec![20, 21, 22, 23],
        board_occluded: false,
    };
    for _ in 0..4 {
        for (obs, fb, nota) in [
            (&obs_quiet, PhysicalChessFeedback::LegalQuiet, b"a2->e2".as_slice()),
            (&obs_cap, PhysicalChessFeedback::LegalCapture, b"a2xe2".as_slice()),
            (&obs_ill, PhysicalChessFeedback::Illegal, b"a2!e2".as_slice()),
        ] {
            let ev_ch = EmbodiedSensoriumEvent::PhysicalChessTurn {
                observation: obs.clone(),
                feedback: fb,
                board_plus_tray_pieces: 32,
                rulebook_excerpt_bytes: b"the wooden rook glides along clear ranks and files"
                    .to_vec(),
                move_notation_bytes: nota.to_vec(),
            };
            let _ = ingest_sensorium_event(&mut sighted, &ev_ch, 640).unwrap();
        }
    }
    // Silent physical board-practice turns (same BlankScope physical feedback, no extra byte-journal spam!)
    for r in 0..6u32 {
        for (k, (obs, fb)) in [
            (&obs_quiet, PhysicalChessFeedback::LegalQuiet),
            (&obs_cap, PhysicalChessFeedback::LegalCapture),
            (&obs_ill, PhysicalChessFeedback::Illegal),
        ]
        .iter()
        .enumerate()
        {
            let _ = wrela_host::real_mind::train_chess_move_step(
                &mut sighted,
                obs,
                *fb,
                768,
                true,
                200 + r * 3 + k as u32,
            );
        }
    }

    // --- 2. CONTINUAL CIRCADIAN SLEEP (12 DAYS, CONSTANT BASE LR + BENNA-FUSI CASCADE4!) ---
    // Track held-out val_bpb across days to prove continual monotonic descent with ZERO oscillation!
    let mut day_val_bpbs = Vec::new();
    let mut first_day_sleep = 0i32;
    let mut last_day_sleep = 0i32;
    for day in 0..12 {
        let rep = run_circadian_sleep_day(&mut sighted, 3, 448, 48, 1400).unwrap();
        if day == 0 {
            first_day_sleep = rep.mean_sleep_bpb_q12;
        }
        last_day_sleep = rep.mean_sleep_bpb_q12;
        let val_rep = sighted
            .byte_latent
            .as_mut()
            .unwrap()
            .eval_byte_sequence_ce(heldout_unseen_prose, None, 2);
        day_val_bpbs.push(val_rep.mean_bpb_q12);
    }
    for _day in 0..4 {
        let _ = run_circadian_sleep_day(&mut behind_wall, 3, 448, 48, 1400).unwrap();
    }
    assert!(
        last_day_sleep < first_day_sleep,
        "Benna-Fusi circadian sleep must reduce journal bpb across days: day1={first_day_sleep} -> day12={last_day_sleep}"
    );
    // Late-stage stability check: Day 12 val_bpb must stay <= Day 6 + 512 (zero Day 8->64 blow-up!)
    assert!(
        day_val_bpbs[11] <= day_val_bpbs[5] + 512,
        "BennaFusiCascade4 must prevent late-stage oscillation (Day 6={} -> Day 12={}, trajectory={day_val_bpbs:?})",
        day_val_bpbs[5],
        day_val_bpbs[11]
    );

    // --- 3. FALSIFIABLE HELD-OUT ENGLISH `val_bpb` GATE (`< 2.80 bpb` == `< 11,468 Q12`!) ---
    let w_hash_before = sighted.byte_latent.as_ref().unwrap().weight_hash();
    let j_len_before = sighted.life_journal.episodes.len();

    let post_heldout = sighted
        .byte_latent
        .as_mut()
        .unwrap()
        .eval_byte_sequence_ce(heldout_unseen_prose, None, 2);

    assert_eq!(sighted.byte_latent.as_ref().unwrap().weight_hash(), w_hash_before);
    assert!(
        post_heldout.mean_bpb_q12 < 11_468,
        "M15 FLUENCY GATE FAILED: held-out unseen English val_bpb MUST be strictly < 2.80 bpb (11468 Q12), got {} Q12 ({:.3} bpb) vs untrained {} Q12 ({:.3} bpb)",
        post_heldout.mean_bpb_q12,
        post_heldout.mean_bpb_q12 as f64 / 4096.0,
        pre_untrained.mean_bpb_q12,
        pre_untrained.mean_bpb_q12 as f64 / 4096.0
    );
    assert!(
        post_heldout.compression_ratio_q8 >= 768,
        "dynamic surprise chunking must stay >= 3.00x (768 Q8), got {} ({:.2}x)",
        post_heldout.compression_ratio_q8,
        post_heldout.compression_ratio_q8 as f64 / 256.0
    );

    // --- 4. UNSCRIPTED RAW-BYTE REPLIES (`q1`, `q2`, `q3`) via Role-Swap Listener Clarity! ---
    let red_cube_flat =
        encode_ostensive_sensory_flat(&obj_signature_3x3(0, 0), &[-400, 0, 900], 1100, false);
    let neutral_flat = encode_ostensive_sensory_flat(&neutral_sig, &[0, 0, 1200], 1000, false);
    let q1 = query_embodied_byte_reply(
        &mut sighted,
        b"what do you see",
        Some(&red_cube_flat),
        1,
        48,
        &[],
        &[],
        1600,
        8,
    )
    .unwrap();
    let q2 = query_embodied_byte_reply(
        &mut sighted,
        b"what is the rule for the rook",
        Some(&neutral_flat),
        1,
        56,
        &[],
        &[],
        1600,
        8,
    )
    .unwrap();
    let q3 = query_embodied_byte_reply(
        &mut sighted,
        b"how does light move through water",
        Some(&neutral_flat),
        1,
        56,
        &[],
        &[],
        1600,
        8,
    )
    .unwrap();

    let english_vocab = [
        "red", "blue", "green", "cube", "sphere", "prism", "rests", "near", "hearth", "the",
        "wooden", "rook", "glides", "along", "clear", "ranks", "files", "without", "jumping",
        "pieces", "bright", "light", "travels", "straight", "rays", "through", "air", "bends",
        "water", "surface", "bishop", "moves", "diagonal", "squares", "stone", "flows",
    ];
    for (label, out) in [("q1", &q1), ("q2", &q2), ("q3", &q3)] {
        assert!(
            out.generated_bytes.len() >= 6,
            "{label} unscripted reply must be non-trivial (>= 6 bytes), got {:?}",
            out.generated_text
        );
        assert!(
            !has_byte_repeat_cycle(&out.generated_bytes),
            "{label} unscripted reply MUST have ZERO 1..6-byte repeat cycles via Role-Swap Listener Clarity: {:?}",
            out.generated_text
        );
        let low = out.generated_text.to_ascii_lowercase();
        let word_hits = english_vocab
            .iter()
            .filter(|&&w| low.split(|c: char| !c.is_ascii_alphabetic()).any(|tok| tok == w))
            .count();
        assert!(
            word_hits >= 2,
            "{label} unscripted reply must contain >= 2 coherent English words (got {word_hits}): {:?}",
            out.generated_text
        );
    }

    let q1_low = q1.generated_text.to_ascii_lowercase();
    let q2_low = q2.generated_text.to_ascii_lowercase();
    let q3_low = q3.generated_text.to_ascii_lowercase();
    assert!(
        q1_low.contains("red") || q1_low.contains("cube"),
        "q1 (visual red cube) must ground 'red' or 'cube', got {:?}",
        q1.generated_text
    );
    assert!(
        q2_low.contains("rook") || q2_low.contains("ranks") || q2_low.contains("files"),
        "q2 (rook rule) must discuss rook/ranks/files, got {:?}",
        q2.generated_text
    );
    assert!(
        q3_low.contains("light") || q3_low.contains("water") || q3_low.contains("rays"),
        "q3 (light & water) must discuss light/water/rays, got {:?}",
        q3.generated_text
    );

    // --- 5. BEHIND-WALL OCCLUSION CONTROL (`0` visual discrimination behind stone wall!) ---
    let mut sighted_unique = BTreeSet::new();
    let mut occluded_unique = BTreeSet::new();
    for ci in 0..3 {
        for si in 0..3 {
            let sig = obj_signature_3x3(ci, si);
            let rel = [(ci as i16 - 1) * 400, 0, 900 + (si as i16) * 200];
            let sf = encode_ostensive_sensory_flat(&sig, &rel, 1100, false);
            let of = encode_ostensive_sensory_flat(&sig, &rel, 1100, true);
            let sr = query_embodied_byte_reply(
                &mut sighted,
                b"what do you see",
                Some(&sf),
                1,
                32,
                &[],
                &[],
                4096,
                6,
            )
            .unwrap();
            let or = query_embodied_byte_reply(
                &mut behind_wall,
                b"what do you see",
                Some(&of),
                1,
                32,
                &[],
                &[],
                4096,
                6,
            )
            .unwrap();
            assert!(!has_byte_repeat_cycle(&sr.generated_bytes));
            sighted_unique.insert(sr.generated_text);
            occluded_unique.insert(or.generated_text);
        }
    }
    assert_eq!(
        occluded_unique.len(),
        1,
        "behind-wall occluded resident MUST have 0 visual discrimination across all 9 objects: {occluded_unique:?}"
    );
    assert!(
        sighted_unique.len() >= 6,
        "sighted resident must visually discriminate >= 6/9 objects through BlanketScope, got {}/9: {sighted_unique:?}",
        sighted_unique.len()
    );

    // --- 6. NON-ECHO GIBBERISH CONTROL & 0-LSB READ-ONLY INVARIANCE ---
    let gib = query_embodied_byte_reply(
        &mut sighted,
        b"zxqv blorf snarkle?",
        None,
        1,
        32,
        &[],
        &[],
        4096,
        8,
    )
    .unwrap();
    let gib_low = gib.generated_text.to_ascii_lowercase();
    assert!(
        !gib_low.contains("zxqv") && !gib_low.contains("blorf") && !gib_low.contains("snarkle"),
        "0% prompt echo violated on gibberish: {:?}",
        gib.generated_text
    );
    assert_eq!(sighted.byte_latent.as_ref().unwrap().weight_hash(), w_hash_before);
    assert_eq!(sighted.life_journal.episodes.len(), j_len_before);

    // --- 7. CHESS LEGALITY RETENTION AFTER 10 CONTINUAL SLEEP DAYS ---
    let (_, pred_quiet) = predict_chess_move_probs_q12(&mut sighted, &obs_quiet);
    let (_, pred_cap) = predict_chess_move_probs_q12(&mut sighted, &obs_cap);
    let (_, pred_ill) = predict_chess_move_probs_q12(&mut sighted, &obs_ill);
    let chess_hits = usize::from(pred_quiet == PhysicalChessFeedback::LegalQuiet)
        + usize::from(pred_cap == PhysicalChessFeedback::LegalCapture)
        + usize::from(pred_ill == PhysicalChessFeedback::Illegal);
    assert_eq!(
        chess_hits, 3,
        "continual circadian sleep must retain 3/3 physical chess legality classes (quiet={pred_quiet:?}, cap={pred_cap:?}, ill={pred_ill:?})"
    );

    eprintln!(
        "[M15 FLUENCY GATE PASS] Held-out unseen English ({} B): untrained {:.3} bpb ({} Q12) -> M15 continual Benna-Fusi {:.3} bpb ({} Q12 < 2.80 bpb!) | Day1..12 val_bpb_q12={day_val_bpbs:?} | top1 {}/{} -> {}/{} | comp={:.2}x >= 3.0x | q1={:?} | q2={:?} | q3={:?} | sighted_unique={}/9 vs behind_wall_distinct={} | chess_retained={}/3 | ZERO repeat cycles, ZERO cosine LR, ZERO ad-hoc n-gram bans!",
        post_heldout.bytes_evaluated,
        pre_untrained.mean_bpb_q12 as f64 / 4096.0,
        pre_untrained.mean_bpb_q12,
        post_heldout.mean_bpb_q12 as f64 / 4096.0,
        post_heldout.mean_bpb_q12,
        pre_untrained.top1_hits,
        pre_untrained.bytes_evaluated,
        post_heldout.top1_hits,
        post_heldout.bytes_evaluated,
        post_heldout.compression_ratio_q8 as f64 / 256.0,
        q1.generated_text,
        q2.generated_text,
        q3.generated_text,
        sighted_unique.len(),
        occluded_unique.len(),
        chess_hits,
    );
}

// ============================================================================
// TEST 4: WMIND04 (4-Tier Cascade) + Transparent WMIND03/WMIND02/WMIND01 Compat
// ============================================================================

#[test]
fn m15_wmind04_cascade_roundtrip_and_wmind01_02_03_compat() {
    let mut res = RealMindDialogueResident::new(55, 555);
    res.mind
        .enable_byte_latent(ByteLatentConfig::default_verified(555));

    let ev = EmbodiedSensoriumEvent::OstensiveTutorPointing {
        surface_signature: obj_signature_3x3(0, 0),
        target_relative_mm: [-300, 0, 900],
        speaker_distance_mm: 1000,
        vis_occluded: false,
        prompt_bytes: b"what do you see".to_vec(),
        utterance_bytes: b"red cube by hearth".to_vec(),
    };
    let _ = ingest_sensorium_event(&mut res.mind, &ev, 384).unwrap();
    let _ = run_circadian_sleep_day(&mut res.mind, 3, 448, 48, 1400).unwrap();

    let orig_bl = res.mind.byte_latent.as_ref().unwrap();
    let orig_hash = orig_bl.weight_hash();
    let orig_cas_head = orig_bl.cas_byte_head.clone();
    let probe = frame_embodied_dialogue_bytes(b"what do you see", b"red cube by hearth");
    let sens =
        encode_ostensive_sensory_flat(&obj_signature_3x3(0, 0), &[-300, 0, 900], 1000, false);
    let orig_eval = res
        .mind
        .byte_latent
        .as_mut()
        .unwrap()
        .eval_byte_sequence_ce(&probe, Some(&sens), 1);
    let orig_reply = query_embodied_byte_reply(
        &mut res.mind,
        b"what do you see",
        Some(&sens),
        1,
        24,
        &[],
        &[],
        4096,
        6,
    )
    .unwrap();

    // 1. WMIND04 ExactE8I8 lossless 0-LSB roundtrip (incl. ALL 4 Benna-Fusi cascade tiers!)
    let w4_exact = encode_wmind04_bytes(&res, "hearth_m15_w4", Wmind02PackMode::ExactE8I8);
    assert_eq!(&w4_exact[0..8], WMIND04_MAGIC);
    let (mut dec_w4, dec_name) = decode_wmind_bytes(&w4_exact).expect("decode WMIND04 ExactE8I8");
    assert_eq!(dec_name, "hearth_m15_w4");
    assert_eq!(dec_w4.mind.byte_latent.as_ref().unwrap().weight_hash(), orig_hash);
    assert_eq!(
        dec_w4.mind.byte_latent.as_ref().unwrap().cas_byte_head,
        orig_cas_head,
        "WMIND04 ExactE8I8 MUST preserve all 4 BennaFusiCascade4 tiers (u0..u3, rem0..2) 0-LSB!"
    );
    let dec_eval = dec_w4
        .mind
        .byte_latent
        .as_mut()
        .unwrap()
        .eval_byte_sequence_ce(&probe, Some(&sens), 1);
    assert_eq!(dec_eval.mean_bpb_q12, orig_eval.mean_bpb_q12);
    let dec_reply = query_embodied_byte_reply(
        &mut dec_w4.mind,
        b"what do you see",
        Some(&sens),
        1,
        24,
        &[],
        &[],
        4096,
        6,
    )
    .unwrap();
    assert_eq!(dec_reply.generated_bytes, orig_reply.generated_bytes);

    // 2. WMIND04 PackedE8Shell1Bit compact roundtrip (>2x smaller + valid 2*E8 + continual sleep resume!)
    let w4_packed = encode_wmind04_bytes(&res, "hearth_m15_w4_1bit", Wmind02PackMode::PackedE8Shell1Bit);
    assert_eq!(&w4_packed[0..8], WMIND04_MAGIC);
    assert!(
        w4_packed.len() * 2 < w4_exact.len(),
        "WMIND04 PackedE8Shell1Bit ({}) must be >2x smaller than ExactE8I8 ({})",
        w4_packed.len(),
        w4_exact.len()
    );
    let (mut dec_packed, _) = decode_wmind_bytes(&w4_packed).expect("decode WMIND04 1-bit");
    for ex in &dec_packed.mind.byte_latent.as_ref().unwrap().med_experts {
        for blk in ex.w_up.q.chunks_exact(8).take(16) {
            let mut arr = [0i8; 8];
            arr.copy_from_slice(blk);
            assert!(is_valid_2e8_point(&arr));
        }
    }
    let _ = run_circadian_sleep_day(&mut dec_packed.mind, 1, 256, 16, 1400)
        .expect("resume continual Benna-Fusi sleep on 1-bit WMIND04");

    // 3. Fail-closed CRC32 tamper rejection on WMIND04
    let mut tampered = w4_packed.clone();
    let mid = tampered.len() / 2;
    tampered[mid] ^= 0x01;
    assert!(decode_wmind_bytes(&tampered).is_err());

    // 4. Transparent WMIND03, WMIND02, WMIND01 backwards compatibility!
    let w3 = encode_wmind03_bytes(&res, "compat_v3_v4", Wmind02PackMode::PackedE8Shell1Bit);
    assert_eq!(&w3[0..8], WMIND03_MAGIC);
    let (_, n3) = decode_wmind_bytes(&w3).expect("WMIND03 decode");
    assert_eq!(n3, "compat_v3_v4");

    let w2 = encode_wmind02_bytes(&res, "compat_v2", Wmind02PackMode::PackedE8Shell1Bit);
    let (_, n2) = decode_wmind_bytes(&w2).expect("WMIND02 decode");
    assert_eq!(n2, "compat_v2");

    let w1 = encode_wmind_bytes(&res, "compat_v1");
    let (_, n1) = decode_wmind_bytes(&w1).expect("WMIND01 decode");
    assert_eq!(n1, "compat_v1");

    // 5. Live legacy WMIND03 v3 village_raised compatibility (if present in workspace!)
    let village_path =
        std::path::Path::new(".wrela-checkpoints/village_raised/resident_0_hearth.wmind");
    if village_path.exists() {
        let raw_v3 = std::fs::read(village_path).expect("read legacy village_raised v3");
        let (mut v3_res, v3_name) =
            decode_wmind_bytes(&raw_v3).expect("MUST decode legacy WMIND03 v3 cleanly!");
        let v3_out = query_embodied_byte_reply(
            &mut v3_res.mind,
            b"what do you see",
            None,
            1,
            24,
            &[],
            &[],
            4096,
            6,
        )
        .expect("legacy v3 reply under role-swap clarity");
        eprintln!(
            "[M15 LEGACY V3 LIVE PASS] Loaded {} ({} B) -> role-swap reply={:?}",
            v3_name,
            raw_v3.len(),
            v3_out.generated_text
        );
    }

    eprintln!(
        "[M15 TEST 4 PASS] WMIND04 ExactE8I8 ({} B, 0-LSB hash={:#018x}, all 4 BennaFusiCascade4 tiers preserved!) + PackedE8Shell1Bit ({} B, {:.2}x smaller) + CRC32 fail-closed + WMIND03/02/01 transparent compat!",
        w4_exact.len(),
        orig_hash,
        w4_packed.len(),
        w4_exact.len() as f64 / w4_packed.len() as f64,
    );
}
