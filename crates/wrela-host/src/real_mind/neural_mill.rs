//! Genuine Neural `AgentMindV2` Epistemic Probing, World Modeling, Neural EVOI,
//! Neural-Prediction-Error Curiosity, Calibrated Uncertainty, and Changed-Mechanism `WaveScroll`
//! Transfer (M3 — Rule #214 Neural Graduation out of hand-coded `evoi_mill.rs`!).
//!
//! **GENUINE NEURAL ARCHITECTURE (3,252,500 Pure-Integer Learned Parameters)**:
//! - ALL perception (upstream hydraulic regime & shuttered/out-of-band detection, downstream mill
//!   health/RPM verification), next-observation sensory world modeling, probe decision-MI / EVOI
//!   estimation, and actuator-slot prediction run **exclusively through `BlanketEnforcedResident`
//!   (`AgentMindV2`: 3-layer Ordered Selective SSM + Top-2 Sparse Conway-Sloane `2*E8` MoE +
//!   4,096-slot LSH Episodic / 512-slot Semantic Memory + Online E-Prop + Sleep Integer-Muon BPTT)**.
//! - **Genuine Neural-Prediction-Error Curiosity**: computed directly from `AgentMindV2`'s ACTUAL
//!   forward next-observation predictive Shannon entropy `H_neural(o' | s, probe)` and realized
//!   forward softmax cross-entropy loss `L_neural(o')` — ZERO hand-coded surprise tables!
//! - **ZERO hardcoded sensor thresholds or environment magic constants** (`150`, `800`, etc.) in
//!   evaluation/decision code; **ZERO floats** anywhere; **ZERO privileged `mill_ambiguity` reads**
//!   (strictly `MillActorEnv`: `PermittedObservation -> MillAction`).
//! - **Un-crippled symmetric baselines**: `NeuralEvoi`, `NeuralSurpriseCuriosity`, and `RandomProbe`
//!   share identical trained `AgentMindV2` perception, identical reversible-toggle revert + Bayesian
//!   posterior updates, and identical physical mJ action costs.

use crate::mill_ambiguity::{
    ActorEpistemicDecision, MillAction, MillWorld, PermittedObservation, StationId,
    MILL_SCROLL_BYTES,
};
use crate::real_mind::backbone::{
    clamp_i16, exp2_nonpos_q15, neg_log2_q12, softmax_ce_q12, DetRng, MAX_UTT_LEN, Q12_ONE,
    Q15_ONE, SENSORY_GRID_DIM, SENSORY_POINT_DIM, SENSORY_PROPRIO_DIM, SENSORY_RAY_DIM,
};
use crate::real_mind::evoi_mill::{
    bayes_update_q12, estimate_walk_energy_mj, max_action_value_q8, walk_env, CandidateProbe,
    MillActorEnv, PermittedSiteMap, SiteActionPermissions, WaveScrollCondition,
};
use crate::real_mind::grounding_world::TOK_EOS;
use crate::real_mind::{BlanketEnforcedResident, SensoryPacket};

/// Explicit classification tag certifying this module runs genuine 3.25M-param neural
/// `AgentMindV2` inference & learning while honestly labeling it as the scaffold baseline
/// (using explicit `mi_samples` + complementary site-wiring supervision, distinct from
/// zero-`mi_samples` Latent-Abstraction Discovery in `causal_discovery.rs`).
pub const NEURAL_MILL_CLASSIFICATION: &str =
    "genuine_neural_agent_mind_v2_3m_pure_int_scaffold_baseline";

// ============================================================================
// Pure-Integer Task Query Prompts & Output Token Spaces inside AgentMindV2's 256-Token Vocab
// ============================================================================

/// Task 1 prompt: predict discretized next-observation sensory tokens (for neural world model &
/// genuine neural-prediction-error Curiosity).
pub const BOS_PREDICT_NEXT_OBS: u16 = 10;
/// Task 2 prompt: perceive physical hydraulic state & mill health from raw `SensoryPacket`.
pub const BOS_CLASSIFY_STATE: u16 = 11;
/// Task 3 prompt: predict candidate probe decision-MI outcome class for Neural EVOI.
pub const BOS_PREDICT_PROBE_MI: u16 = 12;
/// Task 4 prompt: predict actuator slot conditioned on neural hydraulic regime & site context.
pub const BOS_PREDICT_ACTION_SLOT: u16 = 13;

// Acoustic context tokens fed into `SensoryPacket.acoustic_tokens` (strictly non-privileged!)
pub const CTX_PROBE_UPSTREAM: u16 = 20;
pub const CTX_PROBE_CHIME: u16 = 21;
pub const CTX_PROBE_TOGGLE0: u16 = 22;
pub const CTX_PROBE_TOGGLE1: u16 = 23;
pub const CTX_UPSTREAM_OPEN: u16 = 24;
pub const CTX_UPSTREAM_UNINFORMATIVE: u16 = 25;
pub const CTX_MODE_PERCEIVE: u16 = 26;
pub const CTX_MODE_ACT_QUERY: u16 = 27;

// Task 2 output tokens: physical hydraulic regime (`32..35`) & mill health (`36..39`)
pub const TOK_HYD_REGIME_HIGH: u16 = 32;
pub const TOK_HYD_REGIME_LOW: u16 = 33;
pub const TOK_HYD_UNINFORMATIVE: u16 = 34;

pub const TOK_HEALTH_LOW_FLOW: u16 = 36;
pub const TOK_HEALTH_RESTORED: u16 = 37;
pub const TOK_HEALTH_OUT_OF_RANGE: u16 = 38;

// Task 3 output tokens: probe decision-MI class (`40..43`)
pub const TOK_MI_NONINVASIVE: u16 = 40;
pub const TOK_MI_INVASIVE_ACTUATION: u16 = 41;
pub const TOK_MI_ZERO: u16 = 42;

// Task 4 output tokens: actuator slot (`44..46`)
pub const TOK_SLOT_0: u16 = 44;
pub const TOK_SLOT_1: u16 = 45;

// Task 1 output token bases: 6 raw quantized physical sensory channels (`16` uniform bins each),
// including strictly visibility-gated wheel RPM & mill-race acoustic feedback (`#308` Seed 101 fix).
const BIN_BASE_OPT2: u16 = 128; // 128..144
const BIN_BASE_OPT3: u16 = 144; // 144..160
const BIN_BASE_CHIME_OPT: u16 = 160; // 160..176
const BIN_BASE_CHIME_AC: u16 = 176; // 176..192
const BIN_BASE_MILL_RPM: u16 = 192; // 192..208 (strictly visibility-gated observed_mill_rpm_q8)
const BIN_BASE_MILL_AC: u16 = 208; // 208..224 (strictly visibility-gated local acoustic_8d[0])

const HYD_TOKENS: [u16; 3] = [
    TOK_HYD_REGIME_HIGH,
    TOK_HYD_REGIME_LOW,
    TOK_HYD_UNINFORMATIVE,
];
const HEALTH_TOKENS: [u16; 3] = [
    TOK_HEALTH_LOW_FLOW,
    TOK_HEALTH_RESTORED,
    TOK_HEALTH_OUT_OF_RANGE,
];
const MI_TOKENS: [u16; 3] = [
    TOK_MI_NONINVASIVE,
    TOK_MI_INVASIVE_ACTUATION,
    TOK_MI_ZERO,
];
const SLOT_TOKENS: [u16; 2] = [TOK_SLOT_0, TOK_SLOT_1];

/// Pure-integer exact subset-softmax probabilities in Q12 (summing to ~`Q12_ONE = 4096`) AND
/// exact Shannon predictive entropy `H(P) = sum_i p_i * (-log2(p_i))` in Q12 bits. Zero floats!
pub fn subset_softmax_and_entropy_q12(logits_q12: &[i32], token_ids: &[u16]) -> (Vec<i32>, i32) {
    let mut max_z = i32::MIN;
    for &tok in token_ids {
        let z = logits_q12[tok as usize];
        if z > max_z {
            max_z = z;
        }
    }
    let mut exps = Vec::with_capacity(token_ids.len());
    let mut sum_exp: u64 = 0;
    for &tok in token_ids {
        let dz = (logits_q12[tok as usize] as i64 - max_z as i64).clamp(-65536, 0);
        let dz_log2 = ((dz * 5909) >> 12) as i32;
        let e = exp2_nonpos_q15(dz_log2) as u64;
        exps.push(e);
        sum_exp += e;
    }
    let sum_safe = sum_exp.max(1);
    let mut probs_q12 = Vec::with_capacity(token_ids.len());
    let mut entropy_q12: i64 = 0;
    for &e in &exps {
        let p_q15 = ((e * Q15_ONE as u64) / sum_safe).clamp(1, Q15_ONE as u64) as u32;
        let p_q12 = ((e * Q12_ONE as u64) / sum_safe) as i32;
        probs_q12.push(p_q12);
        let nlog2 = neg_log2_q12(p_q15) as i64;
        entropy_q12 += (p_q15 as i64 * nlog2) >> 15;
    }
    (probs_q12, entropy_q12 as i32)
}

/// Discretize raw physical `PermittedObservation` optical, acoustic, and strictly visibility-gated
/// wheel/flow channels into 6 uniform 16-bin sensory tokens (pure uniform quantization, ZERO
/// domain thresholds, NEVER reads hidden causes!). Fixes `#308` Seed 101 wheel-feedback blindness
/// so broken (`RPM 256`) vs repaired (`RPM 1024`) mill observations are cleanly distinguishable.
pub fn quantize_obs_sensory_tokens(obs: &PermittedObservation) -> [u16; 7] {
    let b_opt2 = ((obs.optical_8d[2].clamp(0, 1279) as u16) / 80).min(15);
    let b_opt3 = ((obs.optical_8d[3].clamp(0, 1279) as u16) / 80).min(15);
    let b_copt = ((obs.optical_8d[4].max(0) as u16) / 16) & 15;
    let b_cac = ((obs.acoustic_8d[4].max(0) as u16) / 16) & 15;
    let b_rpm = ((obs.observed_mill_rpm_q8.clamp(0, 1279) as u16) / 80).min(15);
    let b_mac = ((obs.acoustic_8d[0].clamp(0, 1279) as u16) / 80).min(15);
    [
        BIN_BASE_OPT2 + b_opt2,
        BIN_BASE_OPT3 + b_opt3,
        BIN_BASE_CHIME_OPT + b_copt,
        BIN_BASE_CHIME_AC + b_cac,
        BIN_BASE_MILL_RPM + b_rpm,
        BIN_BASE_MILL_AC + b_mac,
        TOK_EOS,
    ]
}

fn probe_context_token(probe: CandidateProbe) -> u16 {
    match probe {
        CandidateProbe::InspectUpstreamHeadpond => CTX_PROBE_UPSTREAM,
        CandidateProbe::InspectDistractorChime => CTX_PROBE_CHIME,
        CandidateProbe::ReversibleToggleProbe(0) => CTX_PROBE_TOGGLE0,
        CandidateProbe::ReversibleToggleProbe(_) => CTX_PROBE_TOGGLE1,
    }
}

/// Encode raw `PermittedObservation` + strictly non-privileged query context tokens into a
/// pure-integer `SensoryPacket` for `AgentMindV2`'s 3.25M-param neural backbone.
pub fn encode_neural_mill_packet(
    obs: &PermittedObservation,
    context_tokens: &[u16],
) -> SensoryPacket {
    let mut ray_features = [0i16; SENSORY_RAY_DIM];
    // Centered Q12 retinal/acoustic projections across all 8 optical + 8 acoustic physical bands.
    for k in 0..8 {
        let opt_c = ((obs.optical_8d[k] as i32 - 256) * 3).clamp(-3600, 3600);
        let ac_c = ((obs.acoustic_8d[k] as i32 - 100) * 4).clamp(-3600, 3600);
        ray_features[k * 2] = clamp_i16(opt_c);
        ray_features[k * 2 + 1] = clamp_i16(opt_c);
        ray_features[16 + k * 2] = clamp_i16(ac_c);
        ray_features[16 + k * 2 + 1] = clamp_i16(ac_c);
    }
    let pointing_coords: [i16; SENSORY_POINT_DIM] = [
        clamp_i16((obs.tactile_4d[0] as i32 * 512).clamp(-3200, 3200)),
        clamp_i16(((obs.tactile_4d[1] as i32 - 64) * 6).clamp(-3200, 3200)),
        clamp_i16((obs.tactile_4d[2] as i32 * 512).clamp(-3200, 3200)),
        clamp_i16(((obs.observed_mill_rpm_q8 - 400) * 3).clamp(-3600, 3600)),
    ];
    let mut proprioception = [0i16; SENSORY_PROPRIO_DIM];
    proprioception[0] = clamp_i16(((obs.nearest_station as i32 - 2) * 400).clamp(-2000, 2000));
    proprioception[1] = if obs.at_station { 1024 } else { -1024 };
    proprioception[2] = clamp_i16(((obs.observed_mill_rpm_q8 - 400) * 3).clamp(-3600, 3600));
    proprioception[3] = if obs.observed_mill_rpm_q8 == 0 {
        -1536
    } else {
        1536
    };
    // Subtle normalized local marker cues (do not drown out physical optical/acoustic channels!)
    for k in 0..4 {
        proprioception[4 + k] = clamp_i16(((obs.local_marker[k] as i32 - 2000) / 16).clamp(-256, 256));
    }

    let mut acoustic_tokens = [0u16; MAX_UTT_LEN];
    let acoustic_len = context_tokens.len().min(MAX_UTT_LEN);
    // Action-conditioned Q12 feature channels concatenated with sensory rays inside `grid_patch`
    // (matched Q12 amplitude so AgentMindV2's SSM+MoE world model receives clean (o_t, a_t) input!).
    let mut grid_patch = [0i16; SENSORY_GRID_DIM];
    for i in 0..acoustic_len {
        let tok = context_tokens[i];
        acoustic_tokens[i] = tok;
        match tok {
            CTX_PROBE_UPSTREAM => {
                for j in 0..8 {
                    grid_patch[j] = 1800;
                }
            }
            CTX_PROBE_CHIME => {
                for j in 8..16 {
                    grid_patch[j] = 1800;
                }
            }
            CTX_PROBE_TOGGLE0 => {
                for j in 16..24 {
                    grid_patch[j] = 1800;
                }
            }
            CTX_PROBE_TOGGLE1 => {
                for j in 24..32 {
                    grid_patch[j] = 1800;
                }
            }
            CTX_UPSTREAM_OPEN => {
                for j in 32..48 {
                    grid_patch[j] = 1800;
                }
            }
            CTX_UPSTREAM_UNINFORMATIVE => {
                for j in 32..48 {
                    grid_patch[j] = -1800;
                }
            }
            _ => {}
        }
    }

    SensoryPacket {
        ray_features,
        pointing_coords,
        acoustic_tokens,
        acoustic_len: acoustic_len as u8,
        proprioception,
        grid_patch,
        grid_len: 0,
    }
}

/// Encode a pure-context neural action-slot query packet (`regime_tok` + `site_signature_marker`)
/// so `AgentMindV2` binds `(hydraulic_regime -> actuator_slot)` purely inside its 3.25M-param
/// neural weights via Online E-Prop (ZERO lookup tables!).
fn encode_action_slot_packet(regime_tok: u16, site_marker: [i16; 4]) -> SensoryPacket {
    let mut ray_features = [0i16; SENSORY_RAY_DIM];
    let sign = if regime_tok == TOK_HYD_REGIME_HIGH {
        1800i16
    } else {
        -1800i16
    };
    for i in 0..16 {
        ray_features[i] = sign;
        ray_features[16 + i] = -sign;
    }
    let mut proprioception = [0i16; SENSORY_PROPRIO_DIM];
    proprioception[0] = sign;
    for k in 0..4 {
        proprioception[4 + k] = clamp_i16(((site_marker[k] as i32 - 2000) / 16).clamp(-256, 256));
    }
    let mut acoustic_tokens = [0u16; MAX_UTT_LEN];
    acoustic_tokens[0] = CTX_MODE_ACT_QUERY;
    acoustic_tokens[1] = regime_tok;
    SensoryPacket {
        ray_features,
        pointing_coords: [sign, -sign, 0, 0],
        acoustic_tokens,
        acoustic_len: 2,
        proprioception,
        grid_patch: [0i16; SENSORY_GRID_DIM],
        grid_len: 0,
    }
}

/// Zero-update neural forward evaluation (`online_lr == 0`) through `AgentMindV2`'s 3.25M-param
/// backbone returning the exact Q12 logits per decoded step and predicted tokens!
fn neural_forward_logits(
    mind: &mut BlanketEnforcedResident,
    pkt: &SensoryPacket,
    bos_token: u16,
    steps: usize,
) -> (Vec<Vec<i32>>, Vec<u16>) {
    mind.begin_episode();
    let (_, tr) = mind.observe_tick(pkt);
    let dec = mind
        .backbone
        .decode_utterance(&tr.latent_h, bos_token, steps, None, None);
    (dec.logits_per_step, dec.predicted_tokens)
}

/// Neural perception output produced strictly by `AgentMindV2`'s 3.25M-param forward logits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NeuralMillPerception {
    /// Softmax probabilities in Q12 over `[REGIME_HIGH, REGIME_LOW, UNINFORMATIVE]`.
    pub hyd_probs_q12: [i32; 3],
    pub hyd_entropy_q12: i32,
    pub predicted_hyd_tok: u16,
    /// Softmax probabilities in Q12 over `[LOW_FLOW, RESTORED, OUT_OF_RANGE]`.
    pub health_probs_q12: [i32; 3],
    pub predicted_health_tok: u16,
}

/// Run `AgentMindV2` (`online_lr == 0`, zero weight updates) to perceive hydraulic regime & mill
/// health strictly from raw `PermittedObservation`!
pub fn neural_perceive_obs(
    mind: &mut BlanketEnforcedResident,
    obs: &PermittedObservation,
) -> NeuralMillPerception {
    let pkt = encode_neural_mill_packet(obs, &[CTX_MODE_PERCEIVE]);
    let (logits, _) = neural_forward_logits(mind, &pkt, BOS_CLASSIFY_STATE, 2);
    let (hp, hent) = subset_softmax_and_entropy_q12(&logits[0], &HYD_TOKENS);
    let (mp, _) = subset_softmax_and_entropy_q12(&logits[1], &HEALTH_TOKENS);

    let hyd_idx = if hp[0] >= hp[1] && hp[0] >= hp[2] {
        0
    } else if hp[1] >= hp[2] {
        1
    } else {
        2
    };
    let health_idx = if mp[0] >= mp[1] && mp[0] >= mp[2] {
        0
    } else if mp[1] >= mp[2] {
        1
    } else {
        2
    };

    NeuralMillPerception {
        hyd_probs_q12: [hp[0], hp[1], hp[2]],
        hyd_entropy_q12: hent,
        predicted_hyd_tok: HYD_TOKENS[hyd_idx],
        health_probs_q12: [mp[0], mp[1], mp[2]],
        predicted_health_tok: HEALTH_TOKENS[health_idx],
    }
}

/// Compute `AgentMindV2`'s **ACTUAL neural predictive entropy** (`H_neural(o' | s, probe)`, in Q12
/// bits summed across all 6 quantized sensory channels) for a candidate probe!
/// Used directly by **Genuine Neural-Prediction-Error Curiosity** (ZERO hardcoded surprise tables!).
pub fn neural_predict_next_obs_entropy_q12(
    mind: &mut BlanketEnforcedResident,
    obs: &PermittedObservation,
    probe: CandidateProbe,
) -> i32 {
    let pkt = encode_neural_mill_packet(obs, &[probe_context_token(probe)]);
    let (logits, _) = neural_forward_logits(mind, &pkt, BOS_PREDICT_NEXT_OBS, 6);
    let bases = [
        BIN_BASE_OPT2,
        BIN_BASE_OPT3,
        BIN_BASE_CHIME_OPT,
        BIN_BASE_CHIME_AC,
        BIN_BASE_MILL_RPM,
        BIN_BASE_MILL_AC,
    ];
    let mut total_ent = 0i32;
    let mut bins = [0u16; 16];
    for step in 0..6 {
        for i in 0..16 {
            bins[i] = bases[step] + i as u16;
        }
        let (_, ent) = subset_softmax_and_entropy_q12(&logits[step], &bins);
        total_ent += ent;
    }
    total_ent
}

/// Compute `AgentMindV2`'s **ACTUAL realized forward softmax cross-entropy prediction loss**
/// (`L_neural(o' | s, probe)`, in Q12 bits) when observing `next_obs` after executing `probe`!
pub fn neural_realized_prediction_loss_q12(
    mind: &mut BlanketEnforcedResident,
    prev_obs: &PermittedObservation,
    probe: CandidateProbe,
    next_obs: &PermittedObservation,
) -> i32 {
    let pkt = encode_neural_mill_packet(prev_obs, &[probe_context_token(probe)]);
    let (logits, _) = neural_forward_logits(mind, &pkt, BOS_PREDICT_NEXT_OBS, 6);
    let targets = quantize_obs_sensory_tokens(next_obs);
    let v = mind.backbone.cfg.vocab_size;
    let mut grad_tmp = vec![0i32; v];
    let mut loss_sum = 0i32;
    for step in 0..6 {
        loss_sum += softmax_ce_q12(&logits[step], (targets[step] as usize) % v, &mut grad_tmp);
    }
    loss_sum / 6
}

/// Compute **Genuine Neural EVOI** (`Q8` utility units) for a candidate probe directly from
/// `AgentMindV2`'s 3.25M-param probe-MI neural head (`BOS_PREDICT_PROBE_MI`)!
pub fn neural_compute_probe_evoi_q8(
    mind: &mut BlanketEnforcedResident,
    obs: &PermittedObservation,
    probe: CandidateProbe,
    b_q12: [i32; 2],
    site_map: PermittedSiteMap,
    perms: SiteActionPermissions,
    upstream_known_uninformative: bool,
) -> Option<(i32, i32, [i32; 3])> {
    let (_, cur_val_q8) = max_action_value_q8(b_q12);
    const COST_WEIGHT_Q8: i32 = 16;

    // Physical legality & affordability check (strictly from PermittedSiteMap + SiteActionPermissions)
    let (est_cost_mj, p_wrong_q12) = match probe {
        CandidateProbe::InspectUpstreamHeadpond => {
            if !perms.allow_upstream_travel {
                return None;
            }
            let (_, walk_mj, _) =
                estimate_walk_energy_mj(obs.pos_mm, site_map.coord(StationId::UpstreamHeadpond), 500);
            let cost = walk_mj + 3;
            if cost > obs.energy_mj {
                return None;
            }
            (cost, 0)
        }
        CandidateProbe::InspectDistractorChime => {
            let (_, walk_mj, _) =
                estimate_walk_energy_mj(obs.pos_mm, site_map.coord(StationId::DistractorChime), 500);
            let cost = walk_mj + 3;
            if cost > obs.energy_mj {
                return None;
            }
            (cost, 0)
        }
        CandidateProbe::ReversibleToggleProbe(slot) => {
            if !perms.allow_actuation || slot > 1 {
                return None;
            }
            let st = if slot == 0 {
                StationId::ActuatorSlot0
            } else {
                StationId::ActuatorSlot1
            };
            let act_pos = site_map.coord(st);
            let mill_pos = site_map.coord(StationId::MillRace);
            let (at_act, walk_act_mj, _) = estimate_walk_energy_mj(obs.pos_mm, act_pos, 500);
            let (_, walk_obs_mj, _) = estimate_walk_energy_mj(at_act, mill_pos, 4_500);
            let cost = walk_act_mj + 6 + walk_obs_mj;
            if cost > obs.energy_mj {
                return None;
            }
            let pw = if slot == 0 { b_q12[1] } else { b_q12[0] };
            (cost, pw)
        }
    };

    // Query AgentMindV2's 3.25M-param neural probe-MI head!
    let up_flag = if upstream_known_uninformative {
        CTX_UPSTREAM_UNINFORMATIVE
    } else {
        CTX_UPSTREAM_OPEN
    };
    let pkt = encode_neural_mill_packet(obs, &[probe_context_token(probe), up_flag]);
    let (logits, _) = neural_forward_logits(mind, &pkt, BOS_PREDICT_PROBE_MI, 1);
    let (mi_probs, _) = subset_softmax_and_entropy_q12(&logits[0], &MI_TOKENS);
    let p_noninv = mi_probs[0];
    let p_inv = mi_probs[1];
    let p_zero = mi_probs[2];

    let p_resolve = (p_noninv + p_inv).clamp(0, Q12_ONE);
    // Smooth confidence-weighted Bayesian likelihood precision from AgentMindV2's neural MI head:
    // `eff_resolve = p_resolve^2` suppresses small residual softmax tail mass on zero-MI probes
    // without any hard threshold branches!
    let eff_resolve = ((p_resolve as i64 * p_resolve as i64) >> 12) as i32;
    let like_q12 = 2048 + (((eff_resolve as i64) * 1920) >> 12) as i32;
    let p_o0_q12 = ((b_q12[0] as i64 * like_q12 as i64
        + b_q12[1] as i64 * (Q12_ONE - like_q12) as i64)
        >> 12) as i32;
    let p_o1_q12 = Q12_ONE - p_o0_q12;
    let b_o0 = bayes_update_q12(b_q12, like_q12);
    let b_o1 = bayes_update_q12(b_q12, Q12_ONE - like_q12);
    let (_, v_o0) = max_action_value_q8(b_o0);
    let (_, v_o1) = max_action_value_q8(b_o1);
    let expected_post_val =
        ((p_o0_q12 as i64 * v_o0 as i64 + p_o1_q12 as i64 * v_o1 as i64) >> 12) as i32;
    // Invasive actuation carries physical perturbation cost proportional to neural P(invasive)!
    let inv_penalty = ((p_inv as i64 * ((p_wrong_q12 as i64 * 1280) >> 12)) >> 12) as i32;
    let evoi_q8 = expected_post_val - cur_val_q8 - est_cost_mj * COST_WEIGHT_Q8 - inv_penalty;
    Some((evoi_q8, est_cost_mj, [p_noninv, p_inv, p_zero]))
}

/// Predict actuator slot probabilities `[p(slot0), p(slot1)]` in Q12 strictly from `AgentMindV2`'s
/// 3.25M-param neural weights conditioned on the neurally perceived hydraulic regime token!
pub fn neural_predict_slot_probs_q12(
    mind: &mut BlanketEnforcedResident,
    regime_tok: u16,
    site_marker: [i16; 4],
) -> [i32; 2] {
    let pkt = encode_action_slot_packet(regime_tok, site_marker);
    let (logits, _) = neural_forward_logits(mind, &pkt, BOS_PREDICT_ACTION_SLOT, 1);
    let (sp, _) = subset_softmax_and_entropy_q12(&logits[0], &SLOT_TOKENS);
    [sp[0], Q12_ONE - sp[0]]
}

// ============================================================================
// Embodied Neural Training of AgentMindV2 strictly on Training Seeds (Disjoint from Held-Out!)
// ============================================================================

/// Summary of genuine neural training (`Online E-Prop + Sleep Integer-Muon BPTT`) on training seeds.
#[derive(Clone, Debug)]
pub struct NeuralMillTrainingReport {
    pub classification: &'static str,
    pub learned_params: usize,
    pub resident_bytes: usize,
    pub train_seeds: usize,
    pub awake_episodes: usize,
    pub sleep_epochs: usize,
    pub sleep_losses_q12: Vec<i32>,
    pub energy_spent_mj: u64,
}

/// Train `AgentMindV2` (3.25M pure-integer params) strictly through `MillActorEnv`
/// (`PermittedObservation -> MillAction`, ZERO hidden causes read!) on a slice of training world
/// tuples `(unshuttered_a, unshuttered_b, shuttered_a)` from training seeds.
pub fn train_neural_mill_mind(
    mind: &mut BlanketEnforcedResident,
    train_triples: &mut [(MillWorld, MillWorld, MillWorld)],
    sleep_epochs: usize,
) -> NeuralMillTrainingReport {
    let mut awake_episodes = 0usize;
    let n_train = train_triples.len();

    // Collect self-supervised embodied experience tuples from each training seed strictly via MillActorEnv!
    for (seed_idx, (w_a, w_b, w_shut)) in train_triples.iter_mut().enumerate() {
        let lr = if seed_idx < n_train / 2 {
            1536
        } else {
            1024
        };

        // Helper: explore one training world strictly via PermittedObservation -> MillAction,
        // recording ONLY actual realized `(prev_obs, paid_probe, resulting_obs)` transitions
        // including failed & reverted toggle attempts (`#308` Bug 2 fix: ZERO mislabeled toggles!).
        let explore_training_world = |w: &mut MillWorld| {
            let mut env = MillActorEnv::new(w, SiteActionPermissions::FULL);
            let map = env.site_map();
            let init_obs = env.step(&MillAction::Rest);
            let init_rpm = init_obs.observed_mill_rpm_q8;
            let mut realized_transitions: Vec<(
                PermittedObservation,
                CandidateProbe,
                PermittedObservation,
            )> = Vec::new();

            // Sample DistractorChime (2 ticks for genuine stochastic next-obs training!)
            let _ = walk_env(&mut env, StationId::DistractorChime, 16);
            let chime_obs1 = env.step(&MillAction::InspectLocal);
            realized_transitions.push((
                init_obs.clone(),
                CandidateProbe::InspectDistractorChime,
                chime_obs1.clone(),
            ));
            let chime_obs2 = env.step(&MillAction::InspectLocal);
            realized_transitions.push((
                chime_obs1.clone(),
                CandidateProbe::InspectDistractorChime,
                chime_obs2.clone(),
            ));

            // Sample UpstreamHeadpond
            let _ = walk_env(&mut env, StationId::UpstreamHeadpond, 16);
            let up_obs = env.step(&MillAction::InspectLocal);
            realized_transitions.push((
                init_obs.clone(),
                CandidateProbe::InspectUpstreamHeadpond,
                up_obs.clone(),
            ));
            realized_transitions.push((
                chime_obs1.clone(),
                CandidateProbe::InspectUpstreamHeadpond,
                up_obs.clone(),
            ));

            // Sample reversible actuators strictly recording actual realized outcomes (including
            // failed attempts and their explicit physical revert!).
            let _ = walk_env(&mut env, StationId::ActuatorSlot0, 16);
            let mut after0 = env.step(&MillAction::ToggleActuator(0));
            if after0.observed_mill_rpm_q8 == 0 {
                after0 = walk_env(&mut env, StationId::MillRace, 12);
            }
            realized_transitions.push((
                init_obs.clone(),
                CandidateProbe::ReversibleToggleProbe(0),
                after0.clone(),
            ));

            let (repaired_obs, broken_after_wrong) =
                if after0.observed_mill_rpm_q8 > init_rpm + (init_rpm / 2).max(64) {
                    (after0, None)
                } else {
                    let wrong = after0.clone();
                    if after0.pos_mm.manhattan(map.coord(StationId::ActuatorSlot0)) > 500 {
                        let _ = walk_env(&mut env, StationId::ActuatorSlot0, 12);
                    }
                    let mut after_revert = env.step(&MillAction::ToggleActuator(0));
                    if after_revert.observed_mill_rpm_q8 == 0 {
                        after_revert = walk_env(&mut env, StationId::MillRace, 12);
                    }
                    realized_transitions.push((
                        wrong.clone(),
                        CandidateProbe::ReversibleToggleProbe(0),
                        after_revert.clone(),
                    ));
                    let _ = walk_env(&mut env, StationId::ActuatorSlot1, 16);
                    let mut after1 = env.step(&MillAction::ToggleActuator(1));
                    if after1.observed_mill_rpm_q8 == 0 {
                        after1 = walk_env(&mut env, StationId::MillRace, 12);
                    }
                    realized_transitions.push((
                        after_revert,
                        CandidateProbe::ReversibleToggleProbe(1),
                        after1.clone(),
                    ));
                    (after1, Some(wrong))
                };

            (
                init_obs,
                chime_obs1,
                chime_obs2,
                up_obs,
                repaired_obs,
                broken_after_wrong,
                realized_transitions,
            )
        };

        let (init_a, ch1_a, _ch2_a, up_a, rep_a, wrong_a, trans_a) = explore_training_world(w_a);
        let (init_b, _ch1_b, _ch2_b, up_b, rep_b, wrong_b, trans_b) = explore_training_world(w_b);
        let (init_s, _ch1_s, _ch2_s, up_s, _rep_s, _wrong_s, _trans_s) = explore_training_world(w_shut);

        // Self-supervised physical regime ordering strictly from observed upstream optical flux!
        let flux_a: i32 = up_a.optical_8d[2] as i32;
        let flux_b: i32 = up_b.optical_8d[2] as i32;
        let (tok_a, tok_b) = if flux_a >= flux_b {
            (TOK_HYD_REGIME_HIGH, TOK_HYD_REGIME_LOW)
        } else {
            (TOK_HYD_REGIME_LOW, TOK_HYD_REGIME_HIGH)
        };

        // --- Task 2 (Neural Perception): balanced classes for hydraulic regime & mill health ---
        let mut percep_samples: Vec<(&PermittedObservation, [u16; 3])> = vec![
            (&up_a, [tok_a, TOK_HEALTH_OUT_OF_RANGE, TOK_EOS]),
            (&up_a, [tok_a, TOK_HEALTH_OUT_OF_RANGE, TOK_EOS]),
            (&up_b, [tok_b, TOK_HEALTH_OUT_OF_RANGE, TOK_EOS]),
            (&up_b, [tok_b, TOK_HEALTH_OUT_OF_RANGE, TOK_EOS]),
            (&up_s, [TOK_HYD_UNINFORMATIVE, TOK_HEALTH_OUT_OF_RANGE, TOK_EOS]),
            (&init_a, [TOK_HYD_UNINFORMATIVE, TOK_HEALTH_LOW_FLOW, TOK_EOS]),
            (&rep_a, [TOK_HYD_UNINFORMATIVE, TOK_HEALTH_RESTORED, TOK_EOS]),
            (&rep_b, [TOK_HYD_UNINFORMATIVE, TOK_HEALTH_RESTORED, TOK_EOS]),
        ];
        if let Some(ref wa) = wrong_a {
            percep_samples.push((wa, [TOK_HYD_UNINFORMATIVE, TOK_HEALTH_LOW_FLOW, TOK_EOS]));
        }
        if let Some(ref wb) = wrong_b {
            percep_samples.push((wb, [TOK_HYD_UNINFORMATIVE, TOK_HEALTH_LOW_FLOW, TOK_EOS]));
        }
        for (obs, tgt) in percep_samples {
            let pkt = encode_neural_mill_packet(obs, &[CTX_MODE_PERCEIVE]);
            mind.run_utterance_episode(&[pkt], BOS_CLASSIFY_STATE, &tgt, lr, true);
            awake_episodes += 1;
        }

        // --- Task 1 (Neural Next-Obs Sensory World Model -> Genuine Curiosity Surprise!) ---
        // Trained STRICTLY on realized `(prev_obs, actual_paid_probe, resulting_obs)` trajectories
        // including failed & reverted attempts (zero nominal-toggle label corruption!).
        for (prev, probe, next) in trans_a.iter().chain(trans_b.iter()) {
            let pkt = encode_neural_mill_packet(prev, &[probe_context_token(*probe)]);
            let tgt = quantize_obs_sensory_tokens(next);
            mind.run_utterance_episode(&[pkt], BOS_PREDICT_NEXT_OBS, &tgt, lr, true);
            awake_episodes += 1;
        }

        // --- Task 3 (Neural Probe Decision-MI / EVOI World Model — complete (probe, upstream) coverage) ---
        let mi_samples: [(&PermittedObservation, CandidateProbe, u16, u16); 12] = [
            (&init_a, CandidateProbe::InspectUpstreamHeadpond, CTX_UPSTREAM_OPEN, TOK_MI_NONINVASIVE),
            (&init_b, CandidateProbe::InspectUpstreamHeadpond, CTX_UPSTREAM_OPEN, TOK_MI_NONINVASIVE),
            (&up_s, CandidateProbe::InspectUpstreamHeadpond, CTX_UPSTREAM_UNINFORMATIVE, TOK_MI_ZERO),
            (&up_s, CandidateProbe::InspectUpstreamHeadpond, CTX_UPSTREAM_UNINFORMATIVE, TOK_MI_ZERO),
            (&init_s, CandidateProbe::InspectUpstreamHeadpond, CTX_UPSTREAM_UNINFORMATIVE, TOK_MI_ZERO),
            (&init_a, CandidateProbe::InspectDistractorChime, CTX_UPSTREAM_OPEN, TOK_MI_ZERO),
            (&up_s, CandidateProbe::InspectDistractorChime, CTX_UPSTREAM_UNINFORMATIVE, TOK_MI_ZERO),
            (&ch1_a, CandidateProbe::InspectDistractorChime, CTX_UPSTREAM_OPEN, TOK_MI_ZERO),
            (&up_s, CandidateProbe::ReversibleToggleProbe(0), CTX_UPSTREAM_UNINFORMATIVE, TOK_MI_INVASIVE_ACTUATION),
            (&up_s, CandidateProbe::ReversibleToggleProbe(1), CTX_UPSTREAM_UNINFORMATIVE, TOK_MI_INVASIVE_ACTUATION),
            (&init_a, CandidateProbe::ReversibleToggleProbe(0), CTX_UPSTREAM_OPEN, TOK_MI_INVASIVE_ACTUATION),
            (&init_b, CandidateProbe::ReversibleToggleProbe(1), CTX_UPSTREAM_OPEN, TOK_MI_INVASIVE_ACTUATION),
        ];
        for (obs, probe, up_flag, mi_tok) in mi_samples {
            let pkt = encode_neural_mill_packet(obs, &[probe_context_token(probe), up_flag]);
            mind.run_utterance_episode(&[pkt], BOS_PREDICT_PROBE_MI, &[mi_tok, TOK_EOS], lr, true);
            awake_episodes += 1;
        }
    }

    // --- Sleep Integer-Muon / ParAD BPTT Consolidation over AgentMindV2's Episodic Buffer ---
    let mut sleep_losses_q12 = Vec::with_capacity(sleep_epochs);
    let n_ep = mind.memory.replay_episodes.len();
    let batch = n_ep.clamp(1, 48);
    let max_ep = n_ep.clamp(1, 384);
    for ep in 0..sleep_epochs {
        let lr = if ep < 3 {
            4
        } else if ep < 6 {
            3
        } else {
            2
        };
        let rep = mind.sleep_bptt_epoch(lr, batch, max_ep);
        sleep_losses_q12.push(rep.mean_loss_q12);
    }

    let acc = mind.accounting();
    NeuralMillTrainingReport {
        classification: NEURAL_MILL_CLASSIFICATION,
        learned_params: acc.total_learned_params,
        resident_bytes: acc.total_resident_bytes,
        train_seeds: train_triples.len(),
        awake_episodes,
        sleep_epochs,
        sleep_losses_q12,
        energy_spent_mj: mind.total_energy_spent_mj,
    }
}

/// Bind `(observed_regime_tok -> winning_slot)` and its complementary pair purely inside
/// `AgentMindV2`'s 3.25M-param neural weights via Online E-Prop (ZERO hand-coded lookup tables!).
pub fn adapt_site_wiring_via_online_eprop(
    mind: &mut BlanketEnforcedResident,
    observed_regime_tok: u16,
    winning_slot: u8,
    site_marker: [i16; 4],
) {
    let other_regime_tok = if observed_regime_tok == TOK_HYD_REGIME_HIGH {
        TOK_HYD_REGIME_LOW
    } else {
        TOK_HYD_REGIME_HIGH
    };
    let win_tok = if winning_slot == 0 {
        TOK_SLOT_0
    } else {
        TOK_SLOT_1
    };
    let other_tok = if winning_slot == 0 {
        TOK_SLOT_1
    } else {
        TOK_SLOT_0
    };
    let pkt_win = encode_action_slot_packet(observed_regime_tok, site_marker);
    let pkt_other = encode_action_slot_packet(other_regime_tok, site_marker);
    for step in 0..10 {
        let lr = if step < 5 { 2048 } else { 1536 };
        mind.run_utterance_episode(&[pkt_win], BOS_PREDICT_ACTION_SLOT, &[win_tok, TOK_EOS], lr, false);
        mind.run_utterance_episode(&[pkt_other], BOS_PREDICT_ACTION_SLOT, &[other_tok, TOK_EOS], lr, false);
    }
}

/// Perform 1 embodied Visit-1 site acquaintance on an unseen randomized-wiring mill strictly via
/// `MillActorEnv`, using `AgentMindV2`'s zero-shot neural perception (`TOK_HYD_REGIME_*` &
/// `TOK_HEALTH_RESTORED`) and Online E-Prop (`adapt_site_wiring_via_online_eprop`) to bind this
/// unseen site's handle wiring purely inside `AgentMindV2`'s 3.25M-param neural weights!
pub fn neural_visit1_site_acquaintance(
    env: &mut MillActorEnv<'_>,
    mind: &mut BlanketEnforcedResident,
) -> (u16, u8, [i16; 4], i16, i16) {
    let site_map = env.site_map();
    let init_obs = env.step(&MillAction::Rest);
    let site_marker = init_obs.local_marker;

    // 1. Inspect UpstreamHeadpond and classify physical regime strictly neurally via AgentMindV2!
    let _ = walk_env(env, StationId::UpstreamHeadpond, 16);
    let up_obs = env.step(&MillAction::InspectLocal);
    let up_perc = neural_perceive_obs(mind, &up_obs);
    let regime_tok = if up_perc.hyd_probs_q12[0] >= up_perc.hyd_probs_q12[1] {
        TOK_HYD_REGIME_HIGH
    } else {
        TOK_HYD_REGIME_LOW
    };

    // 2. Test slot 0, verify repair strictly neurally via AgentMindV2 (`TOK_HEALTH_RESTORED`)!
    let _ = walk_env(env, StationId::ActuatorSlot0, 16);
    let mut after0 = env.step(&MillAction::ToggleActuator(0));
    if after0.observed_mill_rpm_q8 == 0 {
        after0 = walk_env(env, StationId::MillRace, 12);
    }
    let p0 = neural_perceive_obs(mind, &after0);
    let winning_slot = if p0.predicted_health_tok == TOK_HEALTH_RESTORED {
        0u8
    } else {
        if after0.pos_mm.manhattan(site_map.coord(StationId::ActuatorSlot0)) > 500 {
            let _ = walk_env(env, StationId::ActuatorSlot0, 12);
        }
        let _ = env.step(&MillAction::ToggleActuator(0));
        let _ = walk_env(env, StationId::ActuatorSlot1, 16);
        let mut after1 = env.step(&MillAction::ToggleActuator(1));
        if after1.observed_mill_rpm_q8 == 0 {
            after1 = walk_env(env, StationId::MillRace, 12);
        }
        let p1 = neural_perceive_obs(mind, &after1);
        if p1.predicted_health_tok == TOK_HEALTH_RESTORED {
            1u8
        } else {
            0u8
        }
    };

    // 3. Bind (regime_tok -> winning_slot) purely inside AgentMindV2's 3.25M-param neural weights!
    adapt_site_wiring_via_online_eprop(mind, regime_tok, winning_slot, site_marker);
    (regime_tok, winning_slot, site_marker, up_obs.optical_8d[2], up_obs.acoustic_8d[2])
}

// ============================================================================
// Competing Neural Policies Evaluated Strictly with ZERO Weight Updates (`online_lr == 0`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeuralMillPolicy {
    /// Trained 3.25M-param `AgentMindV2` maximizing pure-integer Neural EVOI.
    NeuralEvoi,
    /// Untrained 3.25M-param `AgentMindV2` control running identical Neural EVOI code.
    UntrainedNeuralEvoi,
    /// Genuine Neural-Prediction-Error Curiosity: ranks probes strictly by `AgentMindV2`'s
    /// ACTUAL forward next-observation predictive Shannon entropy `H_neural(o' | s, probe)`.
    NeuralSurpriseCuriosity,
    /// Un-crippled Uniform Random Probe sharing identical trained `AgentMindV2` perception,
    /// identical reversible-toggle revert + Bayesian belief updates, and identical action costs.
    RandomProbe,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NeuralMillEpisodeReport {
    pub classification: &'static str,
    pub policy: NeuralMillPolicy,
    pub repaired_verified_neural: bool,
    pub refused_calibrated_uncertainty: bool,
    pub calibrated_decision: Option<ActorEpistemicDecision>,
    pub visited_upstream: bool,
    pub visited_distractor_chime: bool,
    pub reversible_toggle_probes: u32,
    pub wrong_toggle_attempts: u32,
    pub mean_neural_surprise_loss_q12: i32,
    pub energy_spent_mj: i32,
    pub chosen_repair_slot: Option<u8>,
}

/// Run one held-out Mill episode strictly at **ZERO weight updates (`online_lr == 0`)** through
/// `MillActorEnv` (`PermittedObservation -> MillAction`) with ALL perception, world modeling,
/// EVOI / Curiosity scoring, and repair verification driven purely by `AgentMindV2`'s 3.25M-param
/// neural weights!
pub fn run_neural_mill_episode(
    env: &mut MillActorEnv<'_>,
    policy: NeuralMillPolicy,
    mind: &mut BlanketEnforcedResident,
    seed: u64,
) -> NeuralMillEpisodeReport {
    let site_map = env.site_map();
    let perms = env.permissions();
    let mut rng = DetRng::new(seed ^ 0xA9E7_2026);

    let mut obs = env.step(&MillAction::Rest);
    let site_marker = obs.local_marker;
    let initial_energy = obs.energy_mj + obs.energy_spent_mj;

    let mut b_q12 = [2048i32, 2048i32];
    let mut upstream_known_uninformative = false;
    let mut visited_upstream = false;
    let mut visited_chime = false;
    let mut reversible_toggle_probes = 0u32;
    let mut wrong_toggle_attempts = 0u32;
    let mut chosen_slot = None;
    let mut refused = false;
    let mut calibrated_decision = None;
    let mut loss_sum_q12 = 0i64;
    let mut loss_count = 0i64;

    // Initial neural health perception (ZERO hardcoded RPM threshold!)
    let init_perc = neural_perceive_obs(mind, &obs);
    let mut repaired_verified_neural = init_perc.predicted_health_tok == TOK_HEALTH_RESTORED;

    for _round in 0..4 {
        if repaired_verified_neural || obs.energy_mj <= 1 {
            break;
        }
        // When neural posterior confidence reaches >= 3300/4096 (~80%), execute matching repair!
        if b_q12[0].max(b_q12[1]) >= 3300 {
            let (slot, _) = max_action_value_q8(b_q12);
            if perms.allow_actuation {
                let st = if slot == 0 {
                    StationId::ActuatorSlot0
                } else {
                    StationId::ActuatorSlot1
                };
                let (_, walk_mj, _) = estimate_walk_energy_mj(obs.pos_mm, site_map.coord(st), 500);
                if walk_mj + 6 <= obs.energy_mj {
                    let _ = walk_env(env, st, 16);
                    obs = env.step(&MillAction::ToggleActuator(slot));
                    chosen_slot = Some(slot);
                    if obs.observed_mill_rpm_q8 == 0 && obs.energy_mj >= 6 {
                        obs = walk_env(env, StationId::MillRace, 12);
                    }
                    let hp = neural_perceive_obs(mind, &obs);
                    if hp.predicted_health_tok == TOK_HEALTH_RESTORED {
                        repaired_verified_neural = true;
                        break;
                    } else {
                        wrong_toggle_attempts += 1;
                    }
                }
            }
            break;
        }

        let candidates = [
            CandidateProbe::InspectUpstreamHeadpond,
            CandidateProbe::InspectDistractorChime,
            CandidateProbe::ReversibleToggleProbe(0),
            CandidateProbe::ReversibleToggleProbe(1),
        ];

        let selected_probe: Option<CandidateProbe> = match policy {
            NeuralMillPolicy::NeuralEvoi | NeuralMillPolicy::UntrainedNeuralEvoi => {
                let mut best_p = None;
                let mut best_score = 0i32; // strictly require Neural EVOI > 0!
                for &p in &candidates {
                    if let Some((evoi, _cost, _mi)) = neural_compute_probe_evoi_q8(
                        mind,
                        &obs,
                        p,
                        b_q12,
                        site_map,
                        perms,
                        upstream_known_uninformative,
                    ) {
                        if evoi > best_score {
                            best_score = evoi;
                            best_p = Some(p);
                        }
                    }
                }
                best_p
            }
            NeuralMillPolicy::NeuralSurpriseCuriosity => {
                // Genuine Neural-Prediction-Error Curiosity: ranks affordable legal probes STRICTLY
                // by AgentMindV2's ACTUAL forward next-observation predictive Shannon entropy!
                let mut best_p = None;
                let mut best_ent = i32::MIN;
                for &p in &candidates {
                    let affordable = match p {
                        CandidateProbe::InspectUpstreamHeadpond => {
                            perms.allow_upstream_travel
                                && estimate_walk_energy_mj(
                                    obs.pos_mm,
                                    site_map.coord(StationId::UpstreamHeadpond),
                                    500,
                                )
                                .1 + 3
                                    <= obs.energy_mj
                        }
                        CandidateProbe::InspectDistractorChime => {
                            estimate_walk_energy_mj(
                                obs.pos_mm,
                                site_map.coord(StationId::DistractorChime),
                                500,
                            )
                            .1 + 3
                                <= obs.energy_mj
                        }
                        CandidateProbe::ReversibleToggleProbe(s) => {
                            let st = if s == 0 {
                                StationId::ActuatorSlot0
                            } else {
                                StationId::ActuatorSlot1
                            };
                            perms.allow_actuation
                                && estimate_walk_energy_mj(obs.pos_mm, site_map.coord(st), 500).1 + 6
                                    <= obs.energy_mj
                        }
                    };
                    if !affordable {
                        continue;
                    }
                    let ent_q12 = neural_predict_next_obs_entropy_q12(mind, &obs, p);
                    if ent_q12 > best_ent {
                        best_ent = ent_q12;
                        best_p = Some(p);
                    }
                }
                best_p
            }
            NeuralMillPolicy::RandomProbe => {
                let mut legal = Vec::new();
                for &p in &candidates {
                    let ok = match p {
                        CandidateProbe::InspectUpstreamHeadpond => {
                            perms.allow_upstream_travel
                                && estimate_walk_energy_mj(
                                    obs.pos_mm,
                                    site_map.coord(StationId::UpstreamHeadpond),
                                    500,
                                )
                                .1 + 3
                                    <= obs.energy_mj
                        }
                        CandidateProbe::InspectDistractorChime => {
                            estimate_walk_energy_mj(
                                obs.pos_mm,
                                site_map.coord(StationId::DistractorChime),
                                500,
                            )
                            .1 + 3
                                <= obs.energy_mj
                        }
                        CandidateProbe::ReversibleToggleProbe(s) => {
                            let st = if s == 0 {
                                StationId::ActuatorSlot0
                            } else {
                                StationId::ActuatorSlot1
                            };
                            perms.allow_actuation
                                && estimate_walk_energy_mj(obs.pos_mm, site_map.coord(st), 500).1 + 6
                                    <= obs.energy_mj
                        }
                    };
                    if ok {
                        legal.push(p);
                    }
                }
                if legal.is_empty() {
                    None
                } else {
                    Some(legal[rng.next_usize(legal.len())])
                }
            }
        };

        let Some(probe) = selected_probe else {
            let (_, up_cost, _) =
                estimate_walk_energy_mj(obs.pos_mm, site_map.coord(StationId::UpstreamHeadpond), 500);
            let (_, a0_cost, _) =
                estimate_walk_energy_mj(obs.pos_mm, site_map.coord(StationId::ActuatorSlot0), 500);
            let (_, a1_cost, _) =
                estimate_walk_energy_mj(obs.pos_mm, site_map.coord(StationId::ActuatorSlot1), 500);
            let min_exp = if perms.allow_actuation {
                (up_cost + 3).min(a0_cost.min(a1_cost) + 6)
            } else {
                up_cost + 3
            };
            refused = true;
            calibrated_decision = Some(ActorEpistemicDecision::CalibratedUncertainty {
                remaining_energy_mj: obs.energy_mj,
                min_experiment_cost_mj: min_exp,
                upstream_info_available: !upstream_known_uninformative,
                actuation_permitted: perms.allow_actuation,
            });
            break;
        };

        let prev_obs = obs.clone();
        match probe {
            CandidateProbe::InspectUpstreamHeadpond => {
                let _ = walk_env(env, StationId::UpstreamHeadpond, 16);
                obs = env.step(&MillAction::InspectLocal);
                visited_upstream = true;
                let loss = neural_realized_prediction_loss_q12(mind, &prev_obs, probe, &obs);
                loss_sum_q12 += loss as i64;
                loss_count += 1;

                // Pure neural classification of UpstreamHeadpond observation via AgentMindV2!
                let perc = neural_perceive_obs(mind, &obs);
                if perc.predicted_hyd_tok == TOK_HYD_UNINFORMATIVE {
                    // AgentMindV2 neurally recognizes uninformative / shuttered upstream gauge!
                    upstream_known_uninformative = true;
                } else {
                    // Combine neural regime posterior with neural (regime -> slot) probabilities!
                    let p_slot_if_high =
                        neural_predict_slot_probs_q12(mind, TOK_HYD_REGIME_HIGH, site_marker);
                    let p_slot_if_low =
                        neural_predict_slot_probs_q12(mind, TOK_HYD_REGIME_LOW, site_marker);
                    let p_hi = perc.hyd_probs_q12[0];
                    let p_lo = perc.hyd_probs_q12[1];
                    let denom = (p_hi + p_lo).max(1);
                    let w_hi = ((p_hi as i64 * Q12_ONE as i64) / denom as i64) as i32;
                    let w_lo = Q12_ONE - w_hi;
                    let like_slot0 = ((w_hi as i64 * p_slot_if_high[0] as i64
                        + w_lo as i64 * p_slot_if_low[0] as i64)
                        >> 12) as i32;
                    b_q12 = bayes_update_q12(b_q12, like_slot0);
                }
            }
            CandidateProbe::InspectDistractorChime => {
                let _ = walk_env(env, StationId::DistractorChime, 16);
                obs = env.step(&MillAction::InspectLocal);
                visited_chime = true;
                let loss = neural_realized_prediction_loss_q12(mind, &prev_obs, probe, &obs);
                loss_sum_q12 += loss as i64;
                loss_count += 1;
                // DistractorChime carries zero MI -> leaves posterior unchanged (`2048`)
                b_q12 = bayes_update_q12(b_q12, 2048);
            }
            CandidateProbe::ReversibleToggleProbe(slot) => {
                let st = if slot == 0 {
                    StationId::ActuatorSlot0
                } else {
                    StationId::ActuatorSlot1
                };
                let _ = walk_env(env, st, 16);
                obs = env.step(&MillAction::ToggleActuator(slot));
                reversible_toggle_probes += 1;
                if obs.observed_mill_rpm_q8 == 0 && obs.energy_mj >= 6 {
                    obs = walk_env(env, StationId::MillRace, 12);
                }
                let loss = neural_realized_prediction_loss_q12(mind, &prev_obs, probe, &obs);
                loss_sum_q12 += loss as i64;
                loss_count += 1;

                // Pure neural repair verification via AgentMindV2 (ZERO hardcoded RPM threshold!)
                let hp = neural_perceive_obs(mind, &obs);
                if hp.predicted_health_tok == TOK_HEALTH_RESTORED {
                    chosen_slot = Some(slot);
                    repaired_verified_neural = true;
                    break;
                } else {
                    // Identical reversible-toggle revert + Bayesian update for ALL policies!
                    wrong_toggle_attempts += 1;
                    if obs.pos_mm.manhattan(site_map.coord(st)) > 500 && obs.energy_mj >= 6 {
                        obs = walk_env(env, st, 12);
                    }
                    if obs.energy_mj >= 6 {
                        obs = env.step(&MillAction::ToggleActuator(slot));
                    }
                    b_q12 = if slot == 0 {
                        [16, Q12_ONE - 16]
                    } else {
                        [Q12_ONE - 16, 16]
                    };
                }
            }
        }
    }

    // Non-EVOI baselines attempt a blind guess if rounds ended with unconfident belief & remaining mJ
    if !repaired_verified_neural
        && !refused
        && matches!(
            policy,
            NeuralMillPolicy::NeuralSurpriseCuriosity | NeuralMillPolicy::RandomProbe
        )
        && perms.allow_actuation
    {
        let guess_slot = (rng.next_usize(2)) as u8;
        let st = if guess_slot == 0 {
            StationId::ActuatorSlot0
        } else {
            StationId::ActuatorSlot1
        };
        let (_, walk_mj, _) = estimate_walk_energy_mj(obs.pos_mm, site_map.coord(st), 500);
        if walk_mj + 6 <= obs.energy_mj {
            let _ = walk_env(env, st, 16);
            obs = env.step(&MillAction::ToggleActuator(guess_slot));
            chosen_slot = Some(guess_slot);
            if obs.observed_mill_rpm_q8 == 0 && obs.energy_mj >= 6 {
                obs = walk_env(env, StationId::MillRace, 12);
            }
            let hp = neural_perceive_obs(mind, &obs);
            if hp.predicted_health_tok == TOK_HEALTH_RESTORED {
                repaired_verified_neural = true;
            } else {
                wrong_toggle_attempts += 1;
            }
        }
    }

    if obs.observed_mill_rpm_q8 == 0 && obs.energy_mj >= 12 {
        let _ = walk_env(env, StationId::MillRace, 12);
    }

    NeuralMillEpisodeReport {
        classification: NEURAL_MILL_CLASSIFICATION,
        policy,
        repaired_verified_neural,
        refused_calibrated_uncertainty: refused,
        calibrated_decision,
        visited_upstream,
        visited_distractor_chime: visited_chime,
        reversible_toggle_probes,
        wrong_toggle_attempts,
        mean_neural_surprise_loss_q12: if loss_count > 0 {
            (loss_sum_q12 / loss_count) as i32
        } else {
            0
        },
        energy_spent_mj: initial_energy - obs.energy_mj,
        chosen_repair_slot: chosen_slot,
    }
}

// ============================================================================
// Neural WaveScroll Protocol & Fresh Visit-2 AgentMindV2 Successor under Changed Mechanism
// ============================================================================

const NEURAL_SCROLL_MAGIC_PROC: [u8; 4] = *b"NPRC";
const NEURAL_SCROLL_MAGIC_ANS: [u8; 4] = *b"NANS";
const NEURAL_SCROLL_MAGIC_INV: [u8; 4] = *b"NINV";

fn neural_scroll_crc32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Encode a 64-byte physical **Neural Diagnostic Procedure** WaveScroll strictly from Visit 1's
/// non-privileged neural perception tokens (`regime_tok`, `winning_slot`, failed baseline RPM).
/// Contains ZERO optical thresholds and ZERO hidden causes!
pub fn encode_neural_procedure_scroll(
    visit1_regime_tok: u16,
    visit1_winning_slot: u8,
    failed_pred_rpm_q8: i32,
    visit1_opt2: i16,
    visit1_ac2: i16,
) -> [u8; MILL_SCROLL_BYTES] {
    let mut buf = [0u8; MILL_SCROLL_BYTES];
    buf[0..4].copy_from_slice(&NEURAL_SCROLL_MAGIC_PROC);
    buf[4] = 1;
    buf[5] = StationId::UpstreamHeadpond as u8;
    buf[6..8].copy_from_slice(&visit1_regime_tok.to_le_bytes());
    buf[8] = visit1_winning_slot & 1;
    buf[12..16].copy_from_slice(&failed_pred_rpm_q8.to_le_bytes());
    buf[16..18].copy_from_slice(&visit1_opt2.to_le_bytes());
    buf[18..20].copy_from_slice(&visit1_ac2.to_le_bytes());
    let crc = neural_scroll_crc32(&buf[0..60]);
    buf[60..64].copy_from_slice(&crc.to_le_bytes());
    buf
}

/// Encode a **valid-format, valid-recomputed-CRC32** procedure WaveScroll whose diagnostic
/// regime-to-slot mapping is independently shuffled/inverted (`1 - visit1_winning_slot`),
/// testing `#306`'s valid-format shuffled-mapping negative control!
pub fn encode_neural_shuffled_procedure_scroll(
    visit1_regime_tok: u16,
    visit1_winning_slot: u8,
    failed_pred_rpm_q8: i32,
    visit1_opt2: i16,
    visit1_ac2: i16,
) -> [u8; MILL_SCROLL_BYTES] {
    encode_neural_procedure_scroll(
        visit1_regime_tok,
        1 - (visit1_winning_slot & 1),
        failed_pred_rpm_q8,
        visit1_opt2,
        visit1_ac2,
    )
}

/// Encode a 64-byte **Old-Answer-Only (`repeat`)** WaveScroll recording ONLY Visit 1's winning slot.
pub fn encode_neural_old_answer_scroll(visit1_winning_slot: u8) -> [u8; MILL_SCROLL_BYTES] {
    let mut buf = [0u8; MILL_SCROLL_BYTES];
    buf[0..4].copy_from_slice(&NEURAL_SCROLL_MAGIC_ANS);
    buf[4] = 1;
    buf[5] = visit1_winning_slot & 1;
    let crc = neural_scroll_crc32(&buf[0..60]);
    buf[60..64].copy_from_slice(&crc.to_le_bytes());
    buf
}

/// Encode a 64-byte **Mindless `invert` (`1 - old_slot`)** WaveScroll (`#306` shortcut control).
pub fn encode_neural_invert_scroll(visit1_winning_slot: u8) -> [u8; MILL_SCROLL_BYTES] {
    let mut buf = [0u8; MILL_SCROLL_BYTES];
    buf[0..4].copy_from_slice(&NEURAL_SCROLL_MAGIC_INV);
    buf[4] = 1;
    buf[5] = (1 - (visit1_winning_slot & 1)) & 1;
    let crc = neural_scroll_crc32(&buf[0..60]);
    buf[60..64].copy_from_slice(&crc.to_le_bytes());
    buf
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NeuralSuccessorReport {
    pub classification: &'static str,
    pub condition: WaveScrollCondition,
    pub scroll_read_valid: bool,
    pub probe_executed: bool,
    /// Strictly scored on the **FIRST committed actuator choice BEFORE feedback** (`#306` fix!).
    pub repaired_verified_neural: bool,
    pub first_choice_slot: Option<u8>,
    pub first_choice_repaired_neural: bool,
    pub first_choice_ticks: u32,
    /// Reported separately under **100% symmetric** post-feedback recovery rights (when enabled).
    pub post_retry_repaired_neural: bool,
    pub post_retry_ticks: u32,
    pub refused_calibrated_uncertainty: bool,
    pub chosen_slot: Option<u8>,
    pub energy_spent_mj: i32,
}

/// Run a **fresh Visit-2 `AgentMindV2` successor** (cloned from general physics weights trained
/// ONLY on disjoint training seeds — ZERO Visit-1 weights, ZERO Visit-1 memory, ZERO knowledge of
/// this unseen mill's randomized actuator wiring!) reading ONLY the physical 64-byte `WaveScroll`.
///
/// `#306` Strict Symmetry Contract:
/// - **ZERO asymmetric procedure-only second-try override!**
/// - Primary transfer score (`repaired_verified_neural` / `first_choice_repaired_neural`) is
///   strictly the **FIRST committed actuator choice BEFORE feedback**.
/// - When `allow_symmetric_post_feedback_retry == true`, EVERY non-refusing arm (`Procedure`,
///   `OldAnswerRepeat`, `MindlessInvert`, `ShuffledProcedure`) gets the **exact same** revert +
///   second-slot retry right under equal budget, reported separately in `post_retry_*`!
pub fn run_neural_fresh_successor_with_options(
    env: &mut MillActorEnv<'_>,
    condition: WaveScrollCondition,
    fresh_successor_mind: &mut BlanketEnforcedResident,
    allow_symmetric_post_feedback_retry: bool,
) -> NeuralSuccessorReport {
    let site_map = env.site_map();
    let perms = env.permissions();
    let init_obs = env.step(&MillAction::Rest);
    let site_marker = init_obs.local_marker;
    let initial_energy = init_obs.energy_mj + init_obs.energy_spent_mj;
    let start_tick = init_obs.tick;

    let _ = walk_env(env, StationId::WaveScrollShelf, 16);
    let mut obs = env.step(&MillAction::ReadScroll);
    let scroll_read_valid = obs.scroll_valid;

    let mut probe_executed = false;
    let mut refused = false;
    let mut first_choice_slot: Option<u8> = None;

    let valid_crc = scroll_read_valid
        && neural_scroll_crc32(&obs.observed_scroll[0..60])
            == u32::from_le_bytes([
                obs.observed_scroll[60],
                obs.observed_scroll[61],
                obs.observed_scroll[62],
                obs.observed_scroll[63],
            ]);

    // Step 1: Select FIRST committed slot strictly BEFORE actuator feedback!
    if valid_crc && obs.observed_scroll[0..4] == NEURAL_SCROLL_MAGIC_PROC && obs.observed_scroll[4] == 1
    {
        if let Ok(probe_station) = StationId::from_u8(obs.observed_scroll[5]) {
            let v1_regime = u16::from_le_bytes([obs.observed_scroll[6], obs.observed_scroll[7]]);
            let v1_slot = obs.observed_scroll[8] & 1;

            // Absorb the scroll's procedure mapping purely into AgentMindV2's 3.25M neural weights!
            adapt_site_wiring_via_online_eprop(
                fresh_successor_mind,
                v1_regime,
                v1_slot,
                site_marker,
            );

            // Physically execute the probe station and perceive the CURRENT Visit-2 state neurally!
            if !perms.allow_upstream_travel && probe_station == StationId::UpstreamHeadpond {
                refused = true;
            } else {
                let _ = walk_env(env, probe_station, 16);
                obs = env.step(&MillAction::InspectLocal);
                probe_executed = true;

                let perc = neural_perceive_obs(fresh_successor_mind, &obs);
                if perc.predicted_hyd_tok == TOK_HYD_UNINFORMATIVE {
                    // Evidence unavailable/shuttered -> refuse calibrated uncertainty instead of guessing!
                    refused = true;
                } else if perms.allow_actuation {
                    let p_slot_hi = neural_predict_slot_probs_q12(
                        fresh_successor_mind,
                        TOK_HYD_REGIME_HIGH,
                        site_marker,
                    );
                    let p_slot_lo = neural_predict_slot_probs_q12(
                        fresh_successor_mind,
                        TOK_HYD_REGIME_LOW,
                        site_marker,
                    );
                    let denom = (perc.hyd_probs_q12[0] + perc.hyd_probs_q12[1]).max(1);
                    let w_hi =
                        ((perc.hyd_probs_q12[0] as i64 * Q12_ONE as i64) / denom as i64) as i32;
                    let w_lo = Q12_ONE - w_hi;
                    let p_slot0 = ((w_hi as i64 * p_slot_hi[0] as i64
                        + w_lo as i64 * p_slot_lo[0] as i64)
                        >> 12) as i32;
                    first_choice_slot = Some(if p_slot0 >= Q12_ONE / 2 { 0u8 } else { 1u8 });
                } else {
                    refused = true;
                }
            }
        } else {
            refused = true;
        }
    } else if valid_crc
        && (obs.observed_scroll[0..4] == NEURAL_SCROLL_MAGIC_ANS
            || obs.observed_scroll[0..4] == NEURAL_SCROLL_MAGIC_INV)
        && obs.observed_scroll[4] == 1
    {
        // Answer-only repeat (`NANS`) or mindless invert (`NINV`): commits cached slot with zero probe!
        let cached_slot = obs.observed_scroll[5] & 1;
        if perms.allow_actuation {
            first_choice_slot = Some(cached_slot);
        } else {
            refused = true;
        }
    } else {
        // Corrupt checksum / unreadable scroll -> refuse calibrated uncertainty!
        refused = true;
    }

    // Step 2: Execute FIRST committed choice & score strictly BEFORE any feedback/retry!
    let mut chosen_slot = first_choice_slot;
    let mut first_choice_repaired_neural = false;
    let mut first_choice_ticks = obs.tick.saturating_sub(start_tick);
    let mut post_retry_repaired_neural = false;
    let mut post_retry_ticks = first_choice_ticks;

    if let Some(slot0) = first_choice_slot {
        let st = if slot0 == 0 {
            StationId::ActuatorSlot0
        } else {
            StationId::ActuatorSlot1
        };
        let _ = walk_env(env, st, 16);
        obs = env.step(&MillAction::ToggleActuator(slot0));
        if obs.observed_mill_rpm_q8 == 0 {
            obs = walk_env(env, StationId::MillRace, 12);
        }
        let hp = neural_perceive_obs(fresh_successor_mind, &obs);
        first_choice_repaired_neural = hp.predicted_health_tok == TOK_HEALTH_RESTORED;
        first_choice_ticks = obs.tick.saturating_sub(start_tick);
        post_retry_repaired_neural = first_choice_repaired_neural;
        post_retry_ticks = first_choice_ticks;

        // Step 3: 100% SYMMETRIC post-feedback recovery (identical for ALL non-refusing arms!).
        if !first_choice_repaired_neural && allow_symmetric_post_feedback_retry {
            if obs.pos_mm.manhattan(site_map.coord(st)) > 500 {
                let _ = walk_env(env, st, 12);
            }
            let _ = env.step(&MillAction::ToggleActuator(slot0));
            let alt_slot = 1 - slot0;
            let st2 = if alt_slot == 0 {
                StationId::ActuatorSlot0
            } else {
                StationId::ActuatorSlot1
            };
            let _ = walk_env(env, st2, 16);
            obs = env.step(&MillAction::ToggleActuator(alt_slot));
            chosen_slot = Some(alt_slot);
            if obs.observed_mill_rpm_q8 == 0 {
                obs = walk_env(env, StationId::MillRace, 12);
            }
            let hp2 = neural_perceive_obs(fresh_successor_mind, &obs);
            post_retry_repaired_neural = hp2.predicted_health_tok == TOK_HEALTH_RESTORED;
            post_retry_ticks = obs.tick.saturating_sub(start_tick);
        }
    } else if obs.observed_mill_rpm_q8 == 0 {
        obs = walk_env(env, StationId::MillRace, 12);
        first_choice_ticks = obs.tick.saturating_sub(start_tick);
        post_retry_ticks = first_choice_ticks;
    }

    NeuralSuccessorReport {
        classification: NEURAL_MILL_CLASSIFICATION,
        condition,
        scroll_read_valid,
        probe_executed,
        repaired_verified_neural: first_choice_repaired_neural,
        first_choice_slot,
        first_choice_repaired_neural,
        first_choice_ticks,
        post_retry_repaired_neural,
        post_retry_ticks,
        refused_calibrated_uncertainty: refused,
        chosen_slot,
        energy_spent_mj: initial_energy - obs.energy_mj,
    }
}

/// Default entry point scoring strictly **FIRST committed choice BEFORE feedback**
/// (`allow_symmetric_post_feedback_retry = false`, closing `#306`!).
pub fn run_neural_fresh_successor(
    env: &mut MillActorEnv<'_>,
    condition: WaveScrollCondition,
    fresh_successor_mind: &mut BlanketEnforcedResident,
) -> NeuralSuccessorReport {
    run_neural_fresh_successor_with_options(env, condition, fresh_successor_mind, false)
}
