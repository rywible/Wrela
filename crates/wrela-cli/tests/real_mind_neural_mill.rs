//! M3 Genuine Neural Graduation Suite for `AgentMindV2` (`crates/wrela-host/src/real_mind/neural_mill.rs`,
//! Rule #214):
//!
//! Graduates Mill epistemic probing, world modeling, sensory prediction surprise, shuttered
//! out-of-band detection, RPM verification, Neural EVOI, and changed-mechanism `WaveScroll`
//! transfer OUT of hand-coded `AlgorithmicMillCalibration` (`evoi_mill.rs`) into **genuine
//! 3,252,500-parameter pure-integer neural learning inside `AgentMindV2`** (3-layer Ordered
//! Selective SSM + Top-2 Sparse Conway-Sloane `2*E8` MoE + 4,096-slot LSH Episodic / 512-slot
//! Semantic Memory + Online E-Prop + Sleep Integer-Muon BPTT).
//!
//! Strict anti-cheat invariants:
//! - Training seeds (`100..111`) are 100% DISJOINT from ALL held-out evaluation seeds
//!   (`5000..5015`, `5100..5115`, `6000..6011`, `7000..7015`).
//! - ZERO privileged `mill_ambiguity` reads inside `neural_mill.rs` (strict `MillActorEnv`).
//! - ZERO hardcoded optical/RPM thresholds (`150`, `800`) during evaluation/decision-making.
//! - Genuine Neural-Prediction-Error Curiosity computed strictly from `AgentMindV2`'s ACTUAL
//!   forward next-observation predictive Shannon entropy & realized softmax CE loss.
//! - Symmetric un-crippled baselines (identical perception, identical toggle-revert + Bayesian
//!   updates, identical physical mJ costs).

use std::sync::OnceLock;
use wrela_host::mill_ambiguity::{
    ActorEpistemicDecision, HiddenHydraulicCause, MatchedAmbiguityPair, MillAction, MillLayout,
    MillWorld, StationId, SuccessorCompetenceStatus,
};
use wrela_host::real_mind::{
    encode_neural_invert_scroll, encode_neural_old_answer_scroll, encode_neural_procedure_scroll,
    encode_neural_shuffled_procedure_scroll, encode_scrambled_scroll, estimate_walk_energy_mj,
    neural_compute_probe_evoi_q8, neural_perceive_obs, neural_predict_next_obs_entropy_q12,
    neural_realized_prediction_loss_q12, neural_visit1_site_acquaintance,
    quantize_obs_sensory_tokens, run_neural_fresh_successor,
    run_neural_fresh_successor_with_options, run_neural_mill_episode,
    summarize_successor_competence, train_neural_mill_mind, walk_env, BlanketEnforcedResident,
    CandidateProbe, MillActorEnv, MindConfig, NeuralMillPolicy, NeuralMillTrainingReport,
    PermittedSiteMap, SiteActionPermissions, WaveScrollCondition, NEURAL_MILL_CLASSIFICATION,
    TOK_HEALTH_LOW_FLOW, TOK_HEALTH_RESTORED, TOK_HYD_REGIME_HIGH, TOK_HYD_REGIME_LOW,
    TOK_HYD_UNINFORMATIVE,
};

/// Train the 3.25M-param `AgentMindV2` ONCE strictly on training seeds `100..111` (completely
/// disjoint from all `5000+`, `6000+`, `7000+` held-out test seeds) via embodied Online E-Prop +
/// Sleep Integer-Muon BPTT, then freeze and clone across all held-out evaluation suites!
fn trained_base_neural_mind() -> &'static (BlanketEnforcedResident, NeuralMillTrainingReport) {
    static TRAINED: OnceLock<(BlanketEnforcedResident, NeuralMillTrainingReport)> = OnceLock::new();
    TRAINED.get_or_init(|| {
        let mut mind = BlanketEnforcedResident::new(
            31,
            MindConfig::default_verified(0x4E30_2026),
            1_000_000_000,
        );
        let mut train_triples = Vec::with_capacity(12);
        for s in 100u64..112u64 {
            let pair = MatchedAmbiguityPair::from_seed(s);
            let layout = pair.gate_restricted.layout().clone();
            let shut_cause = if (s & 1) == 0 {
                HiddenHydraulicCause::RestrictedInletGate
            } else {
                HiddenHydraulicCause::LowUpstreamSupply
            };
            let w_shut = MillWorld::new(layout, shut_cause, false);
            train_triples.push((pair.gate_restricted, pair.supply_low, w_shut));
        }
        let report = train_neural_mill_mind(&mut mind, &mut train_triples, 9);
        (mind, report)
    })
}

// ============================================================================
// TEST 1: Zero-Shot Cross-Seed Neural Perception, Neural Prediction-Error Surprise,
//         and Neural EVOI on Strictly Held-Out Unseen Seeds (`5000..5015`)
// ============================================================================

#[test]
fn neural_mill_zero_shot_perception_surprise_and_evoi_on_unseen_seeds() {
    let (base_trained, train_rep) = trained_base_neural_mind();
    assert_eq!(train_rep.classification, NEURAL_MILL_CLASSIFICATION);
    assert!(
        train_rep.learned_params >= 3_000_000,
        "Expected >= 3M learned integer params, got {}",
        train_rep.learned_params
    );

    let mut trained = base_trained.clone();
    let mut untrained = BlanketEnforcedResident::new(
        32,
        MindConfig::default_verified(0x0000_4E30),
        1_000_000_000,
    );

    const NUM_UNSEEN: u64 = 16; // seeds 5000..5015 (32 unshuttered + 16 shuttered worlds!)

    let mut tr_hyd_hits = 0u32;
    let mut un_hyd_hits = 0u32;
    let mut hyd_total = 0u32;

    let mut tr_health_hits = 0u32;
    let mut un_health_hits = 0u32;
    let mut health_total = 0u32;

    let mut tr_chime_ent_sum = 0i64;
    let mut tr_up_ent_sum = 0i64;
    let mut tr_chime_loss_sum = 0i64;
    let mut tr_up_loss_sum = 0i64;
    let mut ent_samples = 0i64;

    let mut tr_evoi_prefers_up_when_open = 0u32;
    let mut tr_evoi_rejects_chime = 0u32;
    let mut tr_evoi_pivots_when_shuttered = 0u32;

    for i in 0..NUM_UNSEEN {
        let seed = 5000 + i;
        let mut pair = MatchedAmbiguityPair::from_seed(seed);
        let layout = pair.gate_restricted.layout().clone();
        let mut w_shut = MillWorld::new(layout.clone(), HiddenHydraulicCause::RestrictedInletGate, false);

        // Observe strictly via MillActorEnv on unseen seed!
        let inspect_upstream = |w: &mut MillWorld| {
            let mut env = MillActorEnv::new(w, SiteActionPermissions::FULL);
            let init = env.step(&MillAction::Rest);
            let _ = walk_env(&mut env, StationId::DistractorChime, 16);
            let chime = env.step(&MillAction::InspectLocal);
            let _ = walk_env(&mut env, StationId::UpstreamHeadpond, 16);
            let up = env.step(&MillAction::InspectLocal);
            (init, chime, up)
        };

        let (init_g, chime_g, up_g) = inspect_upstream(&mut pair.gate_restricted);
        let (_init_s, _chime_s, up_s) = inspect_upstream(&mut pair.supply_low);
        let (_init_sh, _chime_sh, up_sh) = inspect_upstream(&mut w_shut);

        // Ground-truth physical flux ordering on unseen seed (high vs low headpond vs shuttered)
        let (exp_g, exp_s) = if up_g.optical_8d[2] >= up_s.optical_8d[2] {
            (TOK_HYD_REGIME_HIGH, TOK_HYD_REGIME_LOW)
        } else {
            (TOK_HYD_REGIME_LOW, TOK_HYD_REGIME_HIGH)
        };

        for (obs, exp_tok) in [
            (&up_g, exp_g),
            (&up_s, exp_s),
            (&up_sh, TOK_HYD_UNINFORMATIVE),
        ] {
            let pt = neural_perceive_obs(&mut trained, obs);
            let pu = neural_perceive_obs(&mut untrained, obs);
            if pt.predicted_hyd_tok == exp_tok {
                tr_hyd_hits += 1;
            }
            if pu.predicted_hyd_tok == exp_tok {
                un_hyd_hits += 1;
            }
            hyd_total += 1;
        }

        // Repair one world physically and verify zero-shot neural Mill-Health classification
        let mut w_rep = MillWorld::new(layout.clone(), HiddenHydraulicCause::RestrictedInletGate, true);
        let match_slot = layout.matching_slot_for(HiddenHydraulicCause::RestrictedInletGate);
        let rep_obs = {
            let mut env = MillActorEnv::new(&mut w_rep, SiteActionPermissions::FULL);
            let st = if match_slot == 0 {
                StationId::ActuatorSlot0
            } else {
                StationId::ActuatorSlot1
            };
            let _ = walk_env(&mut env, st, 16);
            let mut o = env.step(&MillAction::ToggleActuator(match_slot));
            if o.observed_mill_rpm_q8 == 0 {
                o = walk_env(&mut env, StationId::MillRace, 12);
            }
            o
        };
        for (obs, exp_h) in [
            (&init_g, TOK_HEALTH_LOW_FLOW),
            (&rep_obs, TOK_HEALTH_RESTORED),
        ] {
            let pt = neural_perceive_obs(&mut trained, obs);
            let pu = neural_perceive_obs(&mut untrained, obs);
            if pt.predicted_health_tok == exp_h {
                tr_health_hits += 1;
            }
            if pu.predicted_health_tok == exp_h {
                un_health_hits += 1;
            }
            health_total += 1;
        }

        // Genuine Neural Predictive Entropy & Realized Softmax CE Loss on Chime vs Upstream!
        tr_chime_ent_sum += neural_predict_next_obs_entropy_q12(
            &mut trained,
            &init_g,
            CandidateProbe::InspectDistractorChime,
        ) as i64;
        tr_up_ent_sum += neural_predict_next_obs_entropy_q12(
            &mut trained,
            &init_g,
            CandidateProbe::InspectUpstreamHeadpond,
        ) as i64;
        tr_chime_loss_sum += neural_realized_prediction_loss_q12(
            &mut trained,
            &init_g,
            CandidateProbe::InspectDistractorChime,
            &chime_g,
        ) as i64;
        tr_up_loss_sum += neural_realized_prediction_loss_q12(
            &mut trained,
            &init_g,
            CandidateProbe::InspectUpstreamHeadpond,
            &up_g,
        ) as i64;
        ent_samples += 1;

        // Zero-Shot Neural EVOI ranking on unseen seed!
        let smap = PermittedSiteMap::from_layout(&layout);
        let b_prior = [2048, 2048];
        let e_up = neural_compute_probe_evoi_q8(
            &mut trained,
            &init_g,
            CandidateProbe::InspectUpstreamHeadpond,
            b_prior,
            smap,
            SiteActionPermissions::FULL,
            false,
        )
        .unwrap()
        .0;
        let e_ch = neural_compute_probe_evoi_q8(
            &mut trained,
            &init_g,
            CandidateProbe::InspectDistractorChime,
            b_prior,
            smap,
            SiteActionPermissions::FULL,
            false,
        )
        .unwrap()
        .0;
        let e_t0 = neural_compute_probe_evoi_q8(
            &mut trained,
            &init_g,
            CandidateProbe::ReversibleToggleProbe(0),
            b_prior,
            smap,
            SiteActionPermissions::FULL,
            false,
        )
        .unwrap()
        .0;
        if e_up > 0 && e_up > e_t0 && e_up > e_ch {
            tr_evoi_prefers_up_when_open += 1;
        }
        if e_ch < 0 {
            tr_evoi_rejects_chime += 1;
        }

        // After perceiving shuttered/uninformative upstream, Neural EVOI pivots to reversible toggle!
        let e_up_sh = neural_compute_probe_evoi_q8(
            &mut trained,
            &up_sh,
            CandidateProbe::InspectUpstreamHeadpond,
            b_prior,
            smap,
            SiteActionPermissions::FULL,
            true,
        )
        .unwrap()
        .0;
        let e_t0_sh = neural_compute_probe_evoi_q8(
            &mut trained,
            &up_sh,
            CandidateProbe::ReversibleToggleProbe(0),
            b_prior,
            smap,
            SiteActionPermissions::FULL,
            true,
        )
        .unwrap()
        .0;
        if e_t0_sh > 0 && e_up_sh <= 0 {
            tr_evoi_pivots_when_shuttered += 1;
        }
    }

    let chime_ent_bits = (tr_chime_ent_sum as f64 / ent_samples as f64) / 4096.0;
    let up_ent_bits = (tr_up_ent_sum as f64 / ent_samples as f64) / 4096.0;
    let chime_loss_bits = (tr_chime_loss_sum as f64 / ent_samples as f64) / 4096.0;
    let up_loss_bits = (tr_up_loss_sum as f64 / ent_samples as f64) / 4096.0;

    println!("\n=== M3 TEST 1 [GENUINE 3.25M-PARAM NEURAL AgentMindV2 — ZERO-SHOT HELD-OUT SEEDS 5000..5015] ===");
    println!(
        "Model: {} | params={} ({:.2} MiB) | train_seeds={} (100..111) | awake_eps={} | sleep_losses_q12={:?}",
        train_rep.classification,
        train_rep.learned_params,
        train_rep.resident_bytes as f64 / (1024.0 * 1024.0),
        train_rep.train_seeds,
        train_rep.awake_episodes,
        train_rep.sleep_losses_q12,
    );
    println!(
        "  Zero-Shot Hydraulic Perception (High/Low/Shuttered): Trained={tr_hyd_hits}/{hyd_total} ({:.1}%) vs Untrained={un_hyd_hits}/{hyd_total} ({:.1}%)",
        (tr_hyd_hits as f64 * 100.0) / hyd_total as f64,
        (un_hyd_hits as f64 * 100.0) / hyd_total as f64,
    );
    println!(
        "  Zero-Shot Mill-Health Verification (Broken/Repaired): Trained={tr_health_hits}/{health_total} ({:.1}%) vs Untrained={un_health_hits}/{health_total} ({:.1}%)",
        (tr_health_hits as f64 * 100.0) / health_total as f64,
        (un_health_hits as f64 * 100.0) / health_total as f64,
    );
    println!(
        "  Genuine Neural Forward Surprise: H_neural(Chime)={chime_ent_bits:.2} bits vs H_neural(Upstream)={up_ent_bits:.2} bits | Realized CE Loss(Chime)={chime_loss_bits:.2} bits vs Loss(Upstream)={up_loss_bits:.2} bits"
    );
    println!(
        "  Zero-Shot Neural EVOI: prefers_upstream_open={tr_evoi_prefers_up_when_open}/{NUM_UNSEEN} | rejects_chime(EVOI<0)={tr_evoi_rejects_chime}/{NUM_UNSEEN} | pivots_toggle_shuttered={tr_evoi_pivots_when_shuttered}/{NUM_UNSEEN}"
    );

    // STRICT UNGAMEABLE ZERO-SHOT NEURAL ASSERTIONS:
    assert!(
        tr_hyd_hits * 100 >= hyd_total * 90,
        "Zero-shot neural hydraulic perception too low: {tr_hyd_hits}/{hyd_total}"
    );
    assert!(
        tr_hyd_hits >= un_hyd_hits + (hyd_total / 3),
        "Trained neural perception must decisively beat untrained control: tr={tr_hyd_hits} un={un_hyd_hits}"
    );
    assert!(
        tr_health_hits * 100 >= health_total * 90,
        "Zero-shot neural mill-health verification too low: {tr_health_hits}/{health_total}"
    );
    assert!(
        tr_health_hits > un_health_hits,
        "Trained neural health verifier must beat untrained control: tr={tr_health_hits} un={un_health_hits}"
    );
    assert!(
        tr_chime_ent_sum > tr_up_ent_sum + ent_samples * 4096,
        "AgentMindV2 genuine neural predictive entropy must be >1 bit higher on DistractorChime than UpstreamHeadpond!"
    );
    assert!(
        tr_chime_loss_sum > tr_up_loss_sum,
        "AgentMindV2 actual realized forward CE loss must be strictly higher on DistractorChime than UpstreamHeadpond!"
    );
    assert!(
        tr_evoi_prefers_up_when_open as u64 >= NUM_UNSEEN - 1
            && tr_evoi_rejects_chime as u64 == NUM_UNSEEN
            && tr_evoi_pivots_when_shuttered as u64 >= NUM_UNSEEN - 1,
        "Zero-shot Neural EVOI probe preferences failed!"
    );
}

// ============================================================================
// TEST 2: Neural EVOI vs Untrained AgentMindV2 vs Genuine Neural-Surprise Curiosity
//         vs Un-Crippled Random Probe on Strictly Held-Out Unseen Seeds (`5100..5115`)
// ============================================================================

#[test]
fn neural_mill_evoi_vs_untrained_vs_neural_curiosity_vs_random_on_unseen_seeds() {
    let (base_trained, _) = trained_base_neural_mind();
    const EQUAL_BUDGET_MJ: i32 = 90;
    const NUM_SEEDS: u64 = 16; // 16 unseen paired seeds = 32 balanced worlds!

    #[derive(Default)]
    struct Agg {
        trials: u32,
        repaired: u32,
        failed: u32,
        refused: u32,
        chime_visits: u32,
        upstream_visits: u32,
        wrong_toggles: u32,
        loss_q12_sum: i64,
        energy_mj_sum: i64,
        flour_g_sum: i64,
    }

    let mut agg_evoi = Agg::default();
    let mut agg_untr = Agg::default();
    let mut agg_cur = Agg::default();
    let mut agg_rnd = Agg::default();

    for i in 0..NUM_SEEDS {
        let seed = 5100 + i;

        // Site Visit 1 acquaintance on ONE branch strictly via MillActorEnv + Online E-Prop
        // inside AgentMindV2's 3.25M-param weights (ZERO hand-coded slot lookup tables!).
        let mut site_mind = base_trained.clone();
        {
            let mut pair_v1 = MatchedAmbiguityPair::from_seed(seed);
            let mut env_v1 =
                MillActorEnv::new(&mut pair_v1.gate_restricted, SiteActionPermissions::FULL);
            let _ = neural_visit1_site_acquaintance(&mut env_v1, &mut site_mind);
        }
        let mut untrained_mind = BlanketEnforcedResident::new(
            40 + i as u32,
            MindConfig::default_verified(0xDEAD_0000 + seed),
            100_000_000,
        );

        // Evaluate ALL 4 policies strictly at ZERO updates (`online_lr == 0`) on BOTH balanced
        // branches of unseen seed `seed` (including the unseen FLIPPED Supply branch!) under EQUAL 90 mJ!
        for branch_idx in 0..2 {
            let pair = MatchedAmbiguityPair::from_seed(seed);
            let layout = pair.gate_restricted.layout().clone();
            let cause = if branch_idx == 0 {
                pair.gate_restricted.hidden_cause()
            } else {
                pair.supply_low.hidden_cause()
            };

            let run_one = |pol: NeuralMillPolicy,
                           mind: &mut BlanketEnforcedResident,
                           agg: &mut Agg| {
                let mut world =
                    MillWorld::with_initial_energy(layout.clone(), cause, true, EQUAL_BUDGET_MJ);
                let rep = {
                    let mut env = MillActorEnv::new(&mut world, SiteActionPermissions::FULL);
                    run_neural_mill_episode(&mut env, pol, mind, seed * 17 + branch_idx as u64)
                };
                assert_eq!(rep.classification, NEURAL_MILL_CLASSIFICATION);
                for _ in 0..10 {
                    let _ = world.step(&MillAction::Rest);
                }
                let out = world.material_outcome();
                assert_eq!(out.water_drift_quanta, 0);
                assert_eq!(out.energy_drift_mj, 0);

                agg.trials += 1;
                if out.cause_resolved {
                    agg.repaired += 1;
                } else if rep.refused_calibrated_uncertainty {
                    agg.refused += 1;
                } else {
                    agg.failed += 1;
                }
                if rep.visited_distractor_chime {
                    agg.chime_visits += 1;
                }
                if rep.visited_upstream {
                    agg.upstream_visits += 1;
                }
                agg.wrong_toggles += rep.wrong_toggle_attempts;
                agg.loss_q12_sum += rep.mean_neural_surprise_loss_q12 as i64;
                agg.energy_mj_sum += rep.energy_spent_mj as i64;
                agg.flour_g_sum += out.flour_milled_g as i64;
            };

            run_one(NeuralMillPolicy::NeuralEvoi, &mut site_mind, &mut agg_evoi);
            run_one(
                NeuralMillPolicy::UntrainedNeuralEvoi,
                &mut untrained_mind,
                &mut agg_untr,
            );
            run_one(
                NeuralMillPolicy::NeuralSurpriseCuriosity,
                &mut site_mind,
                &mut agg_cur,
            );
            run_one(NeuralMillPolicy::RandomProbe, &mut site_mind, &mut agg_rnd);
        }
    }

    println!("\n=== M3 TEST 2 [GENUINE 3.25M-PARAM NEURAL AgentMindV2]: NEURAL EVOI VS UNTRAINED VS NEURAL-SURPRISE CURIOSITY VS UN-CRIPPLED RANDOM (EQUAL {EQUAL_BUDGET_MJ} mJ, 32 UNSEEN WORLDS) ===");
    for (name, a) in [
        ("Neural AgentMindV2 EVOI", &agg_evoi),
        ("Untrained AgentMindV2", &agg_untr),
        ("Neural-Surprise Curiosity", &agg_cur),
        ("Random Probe (Un-crippled)", &agg_rnd),
    ] {
        println!(
            "  {name:27}: repaired={}/{} ({:.1}%) | failed={} | refused={} | chime={}/{} | up={}/{} | wrong_tog={} | neural_loss={:.2}b | avg_E={:.1}mJ | avg_flour={:.1}g",
            a.repaired,
            a.trials,
            (a.repaired as f64 * 100.0) / a.trials as f64,
            a.failed,
            a.refused,
            a.chime_visits,
            a.trials,
            a.upstream_visits,
            a.trials,
            a.wrong_toggles,
            (a.loss_q12_sum as f64 / a.trials as f64) / 4096.0,
            a.energy_mj_sum as f64 / a.trials as f64,
            a.flour_g_sum as f64 / a.trials as f64,
        );
    }

    // STRICT HONEST NEURAL GENERALIZATION ASSERTIONS:
    assert_eq!(
        agg_evoi.chime_visits, 0,
        "Trained Neural EVOI must never waste mJ on DistractorChime!"
    );
    assert!(
        agg_evoi.repaired * 100 >= agg_evoi.trials * 90,
        "Trained Neural EVOI held-out repair rate too low: {}/{}",
        agg_evoi.repaired,
        agg_evoi.trials
    );
    assert!(
        agg_evoi.repaired >= agg_untr.repaired + 12,
        "Trained Neural EVOI must decisively beat Untrained AgentMindV2: trained={} untrained={}",
        agg_evoi.repaired,
        agg_untr.repaired
    );
    assert!(
        agg_cur.chime_visits * 100 >= agg_cur.trials * 85,
        "Genuine Neural-Surprise Curiosity must be drawn to high-entropy DistractorChime: {}/{}",
        agg_cur.chime_visits,
        agg_cur.trials
    );
    assert!(
        agg_evoi.repaired >= agg_cur.repaired + 8,
        "Trained Neural EVOI must decisively beat Genuine Neural-Surprise Curiosity: evoi={} cur={}",
        agg_evoi.repaired,
        agg_cur.repaired
    );
    assert!(
        agg_evoi.wrong_toggles < agg_rnd.wrong_toggles && agg_evoi.flour_g_sum > agg_rnd.flour_g_sum,
        "Trained Neural EVOI must incur fewer wrong toggles & mill strictly more flour than un-crippled Random!"
    );
    assert!(
        agg_evoi.flour_g_sum > agg_cur.flour_g_sum && agg_evoi.flour_g_sum > agg_untr.flour_g_sum,
        "Trained Neural EVOI must mill strictly more physical flour than Curiosity & Untrained!"
    );
}

// ============================================================================
// TEST 3: Neural Shuttered-Actuation Pivot & Calibrated Uncertainty Refusals
//         on Strictly Held-Out Unseen Seeds (`6000..6011`)
// ============================================================================

#[test]
fn neural_mill_shuttered_actuation_and_calibrated_uncertainty_on_unseen_seeds() {
    let (base_trained, _) = trained_base_neural_mind();
    const NUM_SEEDS: u64 = 12; // 24 unseen worlds per condition

    let mut shuttered_act_repaired = 0u32;
    let mut shuttered_act_toggled = 0u32;
    let mut shuttered_act_refused = 0u32;

    let mut passive_shuttered_refused = 0u32;
    let mut passive_shuttered_wrong_act = 0u32;

    let mut low_budget_refused = 0u32;

    let mut mind = base_trained.clone();

    for i in 0..NUM_SEEDS {
        let seed = 6000 + i;
        let layout = MillLayout::from_seed(seed);

        for cause in [
            HiddenHydraulicCause::RestrictedInletGate,
            HiddenHydraulicCause::LowUpstreamSupply,
        ] {
            // 1. Shuttered upstream + FULL permissions (actuation permitted):
            //    AgentMindV2 neurally perceives TOK_HYD_UNINFORMATIVE (ZERO hardcoded 150!) and
            //    pivots via Neural EVOI to legal reversible ToggleActuator -> repairs!
            let mut w_sa = MillWorld::with_initial_energy(layout.clone(), cause, false, 400);
            let rep_sa = {
                let mut env = MillActorEnv::new(&mut w_sa, SiteActionPermissions::FULL);
                run_neural_mill_episode(&mut env, NeuralMillPolicy::NeuralEvoi, &mut mind, seed)
            };
            let out_sa = w_sa.material_outcome();
            assert_eq!(out_sa.water_drift_quanta, 0);
            assert_eq!(out_sa.energy_drift_mj, 0);
            if out_sa.cause_resolved {
                shuttered_act_repaired += 1;
            }
            if rep_sa.reversible_toggle_probes > 0 {
                shuttered_act_toggled += 1;
            }
            if rep_sa.refused_calibrated_uncertainty {
                shuttered_act_refused += 1;
            }

            // 2. Shuttered upstream + PASSIVE_ONLY (actuation forbidden):
            //    AgentMindV2 neurally perceives TOK_HYD_UNINFORMATIVE -> emits CalibratedUncertainty!
            let mut w_pass = MillWorld::with_initial_energy(layout.clone(), cause, false, 400);
            let rep_p = {
                let mut env = MillActorEnv::new(&mut w_pass, SiteActionPermissions::PASSIVE_ONLY);
                run_neural_mill_episode(&mut env, NeuralMillPolicy::NeuralEvoi, &mut mind, seed)
            };
            let out_p = w_pass.material_outcome();
            assert_eq!(out_p.water_drift_quanta, 0);
            assert_eq!(out_p.energy_drift_mj, 0);
            if rep_p.refused_calibrated_uncertainty
                && matches!(
                    rep_p.calibrated_decision,
                    Some(ActorEpistemicDecision::CalibratedUncertainty {
                        actuation_permitted: false,
                        ..
                    })
                )
            {
                passive_shuttered_refused += 1;
            }
            if out_p.actuator_toggled != [false, false] {
                passive_shuttered_wrong_act += 1;
            }

            // 3. Unaffordable budget (< cheapest legal probe cost) on unshuttered world -> refuses!
            let smap = PermittedSiteMap::from_layout(&layout);
            let start = smap.coord(StationId::MillRace);
            let up_min =
                estimate_walk_energy_mj(start, smap.coord(StationId::UpstreamHeadpond), 500).1 + 3;
            let a0_min =
                estimate_walk_energy_mj(start, smap.coord(StationId::ActuatorSlot0), 500).1 + 6;
            let a1_min =
                estimate_walk_energy_mj(start, smap.coord(StationId::ActuatorSlot1), 500).1 + 6;
            let tight_budget = up_min.min(a0_min).min(a1_min).max(2);

            let mut w_low =
                MillWorld::with_initial_energy(layout.clone(), cause, true, tight_budget);
            let rep_l = {
                let mut env = MillActorEnv::new(&mut w_low, SiteActionPermissions::FULL);
                run_neural_mill_episode(&mut env, NeuralMillPolicy::NeuralEvoi, &mut mind, seed)
            };
            let out_l = w_low.material_outcome();
            assert_eq!(out_l.water_drift_quanta, 0);
            assert_eq!(out_l.energy_drift_mj, 0);
            if rep_l.refused_calibrated_uncertainty
                && matches!(
                    rep_l.calibrated_decision,
                    Some(ActorEpistemicDecision::CalibratedUncertainty { .. })
                )
            {
                low_budget_refused += 1;
            }
        }
    }

    let total = (NUM_SEEDS * 2) as u32;
    println!("\n=== M3 TEST 3 [GENUINE 3.25M-PARAM NEURAL AgentMindV2]: SHUTTERED ACTUATION PIVOT & CALIBRATED UNCERTAINTY ({total} UNSEEN WORLDS/COND) ===");
    println!("  Shuttered + Actuation Permitted: repaired={shuttered_act_repaired}/{total} | used_rev_toggle={shuttered_act_toggled}/{total} | false_refusals={shuttered_act_refused}/{total}");
    println!("  Shuttered + Passive-Only:        calibrated_refusals={passive_shuttered_refused}/{total} | illegal_toggles={passive_shuttered_wrong_act}/{total}");
    println!("  Tight Unaffordable Budget (<min): calibrated_refusals={low_budget_refused}/{total}");

    assert!(shuttered_act_repaired * 100 >= total * 90);
    assert!(shuttered_act_toggled * 100 >= total * 90);
    assert_eq!(shuttered_act_refused, 0);
    assert!(passive_shuttered_refused * 100 >= total * 90);
    assert_eq!(passive_shuttered_wrong_act, 0);
    assert_eq!(low_budget_refused, total);
}

// ============================================================================
// TEST 0 (`#308` Bug 1 & 2 Regression): Seed 101 Failure-vs-Repair Sensory
//         Distinguishability & Zero Mislabeled Toggle Trajectories
// ============================================================================

#[test]
fn neural_mill_seed_101_wheel_feedback_distinguishability_regression() {
    let pair = MatchedAmbiguityPair::from_seed(101);
    for mut world in [pair.gate_restricted, pair.supply_low] {
        let map = PermittedSiteMap::from_layout(world.layout());
        let mut env = MillActorEnv::new(&mut world, SiteActionPermissions::FULL);
        let broken_obs = env.step(&MillAction::Rest);
        assert_eq!(broken_obs.observed_mill_rpm_q8, 256);

        // Try slot 0; if it fails, verify the failed observation keeps broken RPM, then revert &
        // toggle slot 1 so we observe both broken (`RPM 256`) and repaired (`RPM 1024`) strictly
        // via permitted visibility-gated observations!
        let _ = walk_env(&mut env, StationId::ActuatorSlot0, 16);
        let mut after0 = env.step(&MillAction::ToggleActuator(0));
        if after0.observed_mill_rpm_q8 == 0 {
            after0 = walk_env(&mut env, StationId::MillRace, 12);
        }
        let repaired_obs = if after0.observed_mill_rpm_q8 > 512 {
            after0
        } else {
            assert_eq!(after0.observed_mill_rpm_q8, 256);
            if after0.pos_mm.manhattan(map.coord(StationId::ActuatorSlot0)) > 500 {
                let _ = walk_env(&mut env, StationId::ActuatorSlot0, 12);
            }
            let _ = env.step(&MillAction::ToggleActuator(0));
            let _ = walk_env(&mut env, StationId::ActuatorSlot1, 16);
            let mut after1 = env.step(&MillAction::ToggleActuator(1));
            if after1.observed_mill_rpm_q8 == 0 {
                after1 = walk_env(&mut env, StationId::MillRace, 12);
            }
            after1
        };
        assert_eq!(repaired_obs.observed_mill_rpm_q8, 1024);

        let tok_broken = quantize_obs_sensory_tokens(&broken_obs);
        let tok_repaired = quantize_obs_sensory_tokens(&repaired_obs);
        assert_ne!(
            tok_broken, tok_repaired,
            "Seed 101 regression (`#308`): quantize_obs_sensory_tokens MUST distinguish failure (RPM 256) from repair (RPM 1024)! got broken={tok_broken:?} repaired={tok_repaired:?}"
        );
        assert_ne!(
            tok_broken[4], tok_repaired[4],
            "Visibility-gated wheel RPM token (index 4) MUST separate RPM 256 vs RPM 1024!"
        );
    }
}

// ============================================================================
// TEST 4 (`#306` Repair): Balanced Unchanged + Changed Visit-2 Twins Scored on
//         FIRST Committed Choice BEFORE Feedback, Symmetric Retry Rights,
//         vs `repeat`, `invert`, Valid-Format Shuffled Procedure, & No-Evidence!
// ============================================================================

#[test]
fn neural_mill_wavescroll_transfer_under_changed_mechanism_and_cold_restore() {
    let (base_trained, _) = trained_base_neural_mind();
    const NUM_TRIALS: u64 = 16; // unseen seeds 7000..7015 (32 balanced twins = 16 unchanged + 16 changed)

    #[derive(Default)]
    struct TwinArmStats {
        unchanged_first_ok: u32,
        changed_first_ok: u32,
        both_twins_first_ok: u32,
        refused_total: u32,
        cold_ok_changed: u32,
        first_choice_flour_sum: i64,
        first_choice_ticks_sum: u64,
        sym_retry_both_ok: u32,
        sym_retry_ticks_sum: u64,
    }

    let mut st_proc = TwinArmStats::default();
    let mut st_proc_no_ev = TwinArmStats::default();
    let mut st_repeat = TwinArmStats::default();
    let mut st_invert = TwinArmStats::default();
    let mut st_shuffled = TwinArmStats::default();
    let mut st_scrambled = TwinArmStats::default();

    for t in 0..NUM_TRIALS {
        let seed = 7000 + t;
        let cause_visit1 = if (t & 1) == 0 {
            HiddenHydraulicCause::RestrictedInletGate
        } else {
            HiddenHydraulicCause::LowUpstreamSupply
        };
        let cause_visit2_changed = match cause_visit1 {
            HiddenHydraulicCause::RestrictedInletGate => HiddenHydraulicCause::LowUpstreamSupply,
            HiddenHydraulicCause::LowUpstreamSupply => HiddenHydraulicCause::RestrictedInletGate,
        };
        let layout = MillLayout::from_seed(seed);

        // VISIT 1: Predecessor AgentMindV2 discovers Visit 1's physical regime & winning slot
        // strictly via MillActorEnv and inscribes identical Visit-1 physical 64-byte WaveScrolls!
        let mut pred_mind = base_trained.clone();
        let mut w_v1 = MillWorld::new(layout.clone(), cause_visit1, true);
        let (v1_regime, v1_slot, _marker, v1_opt2, v1_ac2) = {
            let mut env = MillActorEnv::new(&mut w_v1, SiteActionPermissions::FULL);
            neural_visit1_site_acquaintance(&mut env, &mut pred_mind)
        };
        assert!(w_v1.material_outcome().cause_resolved);

        let scroll_proc =
            encode_neural_procedure_scroll(v1_regime, v1_slot, 256, v1_opt2, v1_ac2);
        let scroll_shuffled =
            encode_neural_shuffled_procedure_scroll(v1_regime, v1_slot, 256, v1_opt2, v1_ac2);
        let scroll_repeat = encode_neural_old_answer_scroll(v1_slot);
        let scroll_invert = encode_neural_invert_scroll(v1_slot);
        let scroll_scram = encode_scrambled_scroll(seed);

        // Helper: run ONE fresh Visit-2 world + fresh AgentMindV2 clone with equal energy budget.
        let run_visit2_single = |cause_v2: HiddenHydraulicCause,
                                 upstream_open: bool,
                                 cond: WaveScrollCondition,
                                 scroll_bytes: [u8; 64],
                                 allow_sym_retry: bool|
         -> (bool, bool, bool, i32, u32, bool) {
            let mut w_v2 = MillWorld::with_initial_energy(layout.clone(), cause_v2, upstream_open, 400);
            {
                let mut env_setup = MillActorEnv::new(&mut w_v2, SiteActionPermissions::FULL);
                let _ = walk_env(&mut env_setup, StationId::WaveScrollShelf, 16);
                let ins = env_setup.step(&MillAction::InscribeScroll(scroll_bytes));
                assert!(ins.action_executed);
                let _ = walk_env(&mut env_setup, StationId::MillRace, 16);
            }
            // Fresh Visit-2 AgentMindV2 clone with ZERO Visit-1 weights/memory/wiring knowledge!
            let mut fresh_succ = base_trained.clone();
            let succ_rep = {
                let mut env = MillActorEnv::new(&mut w_v2, SiteActionPermissions::FULL);
                if allow_sym_retry {
                    run_neural_fresh_successor_with_options(&mut env, cond, &mut fresh_succ, true)
                } else {
                    run_neural_fresh_successor(&mut env, cond, &mut fresh_succ)
                }
            };
            assert_eq!(succ_rep.classification, NEURAL_MILL_CLASSIFICATION);
            assert!(succ_rep.scroll_read_valid);

            let ckpt = w_v2.to_checkpoint_bytes();
            let mut w_rest =
                MillWorld::from_checkpoint_bytes(&ckpt).expect("valid cold-restore checkpoint");
            assert_eq!(w_rest, w_v2);
            // Advance EVERY arm to the EXACT same total elapsed tick horizon (35 ticks after setup)
            // so flour & post-feedback recovery are compared strictly at equal elapsed ticks!
            let elapsed_so_far = if allow_sym_retry {
                succ_rep.post_retry_ticks
            } else {
                succ_rep.first_choice_ticks
            };
            let pad_ticks = 35u32.saturating_sub(elapsed_so_far).max(10);
            for _ in 0..pad_ticks {
                let _ = w_v2.step(&MillAction::Rest);
                let _ = w_rest.step(&MillAction::Rest);
            }
            assert_eq!(w_rest, w_v2);
            let out = w_rest.material_outcome();
            assert_eq!(out.water_drift_quanta, 0);
            assert_eq!(out.energy_drift_mj, 0);
            let cold_ok = out.cause_resolved && out.downstream_flow_quanta == 32;
            (
                out.cause_resolved && succ_rep.first_choice_repaired_neural,
                out.cause_resolved && succ_rep.post_retry_repaired_neural,
                succ_rep.refused_calibrated_uncertainty,
                out.flour_milled_g,
                if allow_sym_retry {
                    succ_rep.post_retry_ticks
                } else {
                    succ_rep.first_choice_ticks
                },
                cold_ok,
            )
        };

        let eval_twin_pair = |stats: &mut TwinArmStats,
                              upstream_open: bool,
                              cond: WaveScrollCondition,
                              scroll_bytes: [u8; 64]| {
            // (1) Primary score: STRICTLY FIRST committed choice BEFORE feedback!
            let (u_first, _, u_ref, u_fl, u_t, _) =
                run_visit2_single(cause_visit1, upstream_open, cond, scroll_bytes, false);
            let (c_first, _, c_ref, c_fl, c_t, c_cold) =
                run_visit2_single(cause_visit2_changed, upstream_open, cond, scroll_bytes, false);
            if u_first {
                stats.unchanged_first_ok += 1;
            }
            if c_first {
                stats.changed_first_ok += 1;
            }
            if u_first && c_first {
                stats.both_twins_first_ok += 1;
            }
            if u_ref {
                stats.refused_total += 1;
            }
            if c_ref {
                stats.refused_total += 1;
            }
            if c_cold && c_first {
                stats.cold_ok_changed += 1;
            }
            stats.first_choice_flour_sum += (u_fl + c_fl) as i64;
            stats.first_choice_ticks_sum += (u_t + c_t) as u64;

            // (2) Separate symmetric post-feedback recovery audit (identical retry rights for ALL arms!)
            let (_, u_post, _, _, u_pt, _) =
                run_visit2_single(cause_visit1, upstream_open, cond, scroll_bytes, true);
            let (_, c_post, _, _, c_pt, _) =
                run_visit2_single(cause_visit2_changed, upstream_open, cond, scroll_bytes, true);
            if u_post && c_post {
                stats.sym_retry_both_ok += 1;
            }
            stats.sym_retry_ticks_sum += (u_pt + c_pt) as u64;
        };

        eval_twin_pair(
            &mut st_proc,
            true,
            WaveScrollCondition::DiagnosticProcedure,
            scroll_proc,
        );
        eval_twin_pair(
            &mut st_proc_no_ev,
            false,
            WaveScrollCondition::DiagnosticProcedure,
            scroll_proc,
        );
        eval_twin_pair(
            &mut st_repeat,
            true,
            WaveScrollCondition::OldAnswerOnly,
            scroll_repeat,
        );
        eval_twin_pair(
            &mut st_invert,
            true,
            WaveScrollCondition::OldAnswerOnly,
            scroll_invert,
        );
        eval_twin_pair(
            &mut st_shuffled,
            true,
            WaveScrollCondition::DiagnosticProcedure,
            scroll_shuffled,
        );
        eval_twin_pair(
            &mut st_scrambled,
            true,
            WaveScrollCondition::ScrambledRecord,
            scroll_scram,
        );
    }

    let competence = summarize_successor_competence(NUM_TRIALS as u32, st_proc.both_twins_first_ok);
    let n = NUM_TRIALS as f64;
    println!("\n=== M5a TEST 4 (`#306` REPAIRED — BALANCED UNCHANGED+CHANGED TWINS, FIRST COMMITTED CHOICE BEFORE FEEDBACK, {NUM_TRIALS} SEEDS x 2 TWINS) ===");
    println!("  Classification: {NEURAL_MILL_CLASSIFICATION}");
    let print_row = |name: &str, s: &TwinArmStats| {
        println!(
            "  {name:34}: unchanged={:2}/{NUM_TRIALS} | changed={:2}/{NUM_TRIALS} | BOTH_first={:2}/{NUM_TRIALS} | refused={:2}/32 | avg_flour={:5.1}g | first_ticks={:4.1} | sym_retry_BOTH={:2}/{NUM_TRIALS} (ticks={:4.1})",
            s.unchanged_first_ok,
            s.changed_first_ok,
            s.both_twins_first_ok,
            s.refused_total,
            s.first_choice_flour_sum as f64 / (2.0 * n),
            s.first_choice_ticks_sum as f64 / (2.0 * n),
            s.sym_retry_both_ok,
            s.sym_retry_ticks_sum as f64 / (2.0 * n),
        );
    };
    print_row("(a) Neural Diagnostic Procedure", &st_proc);
    print_row("(b) Procedure w/ Evidence Removed", &st_proc_no_ev);
    print_row("(c) Old-Answer Repeat (old_slot)", &st_repeat);
    print_row("(d) Mindless Invert (1-old_slot)", &st_invert);
    print_row("(e) Valid-CRC Shuffled Procedure", &st_shuffled);
    print_row("(f) Corrupt-CRC Scrambled Scroll", &st_scrambled);

    // STRICT `#306` FIRST-COMMITTED-CHOICE BALANCED-TWIN ASSERTIONS:
    assert_eq!(st_proc.unchanged_first_ok, NUM_TRIALS as u32);
    assert_eq!(st_proc.changed_first_ok, NUM_TRIALS as u32);
    assert_eq!(st_proc.both_twins_first_ok, NUM_TRIALS as u32);
    assert_eq!(st_proc.cold_ok_changed, NUM_TRIALS as u32);
    assert_eq!(
        competence,
        SuccessorCompetenceStatus::DemonstratedSuccessorCompetence {
            changed_condition_trials: NUM_TRIALS as u32,
            repaired_trials: NUM_TRIALS as u32,
        }
    );
    // Removing upstream evidence MUST drop first-choice both-twin accuracy to 0 (calibrated refusal)!
    assert_eq!(st_proc_no_ev.both_twins_first_ok, 0);
    assert_eq!(st_proc_no_ev.refused_total, (NUM_TRIALS * 2) as u32);
    // Repeat (`old_slot`) succeeds on unchanged ONLY, fails changed -> 0/16 BOTH!
    assert_eq!(st_repeat.unchanged_first_ok, NUM_TRIALS as u32);
    assert_eq!(st_repeat.changed_first_ok, 0);
    assert_eq!(st_repeat.both_twins_first_ok, 0);
    // Mindless Invert (`1 - old_slot`) succeeds on changed ONLY, fails unchanged -> 0/16 BOTH!
    assert_eq!(st_invert.unchanged_first_ok, 0);
    assert_eq!(st_invert.changed_first_ok, NUM_TRIALS as u32);
    assert_eq!(st_invert.both_twins_first_ok, 0);
    // Valid-format valid-CRC shuffled diagnostic mapping MUST collapse on BOTH twins -> 0/16!
    assert_eq!(st_shuffled.unchanged_first_ok, 0);
    assert_eq!(st_shuffled.changed_first_ok, 0);
    assert_eq!(st_shuffled.both_twins_first_ok, 0);
    // Corrupt-CRC scrambled scroll MUST refuse calibrated uncertainty on all 32 twins!
    assert_eq!(st_scrambled.both_twins_first_ok, 0);
    assert_eq!(st_scrambled.refused_total, (NUM_TRIALS * 2) as u32);
    // Procedure must strictly beat every shortcut & control on equal-horizon first-choice flour!
    assert!(st_proc.first_choice_flour_sum > st_repeat.first_choice_flour_sum);
    assert!(st_proc.first_choice_flour_sum > st_invert.first_choice_flour_sum);
    assert!(st_proc.first_choice_flour_sum > st_shuffled.first_choice_flour_sum * 3 / 2);
    assert!(st_proc.first_choice_flour_sum > st_proc_no_ev.first_choice_flour_sum * 3 / 2);
}
