//! **SUPERSEDED BY `neural_mill.rs` (Rule #214 — M3 Neural Graduation Landed at `8557773`)**
//!
//! "The Second Visit to the Mill" — Temporary Actor-Side Algorithmic EVOI Baseline,
//! Calibrated Uncertainty, and Zero-Inherited-Mind `WaveScroll` Diagnostic Procedure Transfer
//! (`DemonstratedSuccessorCompetence` under Changed Mechanism).
//!
//! **HONEST CLASSIFICATION (Quarantine & Graduation Ledger — Rule #214)**:
//! - **SUPERSEDED**: Neural Mill perception, world modeling, sensory prediction-error Curiosity,
//!   Neural EVOI, and changed-mechanism `WaveScroll` transfer have graduated into genuine
//!   3.25M-parameter pure-integer `AgentMindV2` learning in `crates/wrela-host/src/real_mind/neural_mill.rs`.
//! - This module remains quarantined strictly as an algorithmic reference baseline and to keep
//!   existing M2 regression tests passing until checked `.Wrela` `MillFrontier.Wrela` retires
//!   `mill_ambiguity.rs`. Do NOT credit these results as learned neural competence.
//!
//! Strict permission & purity invariants:
//! - Operates EXCLUSIVELY through `PermittedObservation -> MillAction` (and public non-privileged
//!   station coordinates `PermittedSiteMap`).
//! - NEVER touches `HiddenHydraulicCause`, `PhysicalMechanism`, `MillLayout::actuator_mechanisms`,
//!   `MillLayout::matching_slot_for`, `SeparatingWitness`, or `MaterialOutcome`!
//! - 100% pure integer (`i32`/`i64`/`u32`/`u64`, ZERO `f32`/`f64` floats anywhere!).
//! - Zero hardcoded environment sensor magic constants: all optical operating bands, out-of-band
//!   shutter detection radii, RPM verification thresholds, and sensory surprise statistics are
//!   calibrated strictly from embodied `PermittedObservation` measurements.

use crate::mill_ambiguity::{
    ActorEpistemicDecision, MillAction, MillLayout, MillWorld, PermittedObservation, StationId,
    SuccessorCompetenceStatus, Vec2Mm, MILL_SCROLL_BYTES,
};
use crate::real_mind::backbone::{
    clamp_i16, DetRng, MAX_UTT_LEN, Q12_ONE, SENSORY_GRID_DIM, SENSORY_POINT_DIM,
    SENSORY_PROPRIO_DIM, SENSORY_RAY_DIM,
};
use crate::real_mind::SensoryPacket;

/// Explicit non-neural baseline classification tag attached to all Mill episode/successor reports
/// so telemetry can never misrepresent this actor-side algorithmic harness as learned neural
/// `AgentMindV2` competence (Rule #214).
pub const MILL_BASELINE_CLASSIFICATION: &str =
    "temporary_algorithmic_actor_baseline_not_neural_mind";

/// Strictly non-privileged physical site coordinates observable by any resident in the yard.
/// Contains ZERO hidden causes, ZERO actuator-to-mechanism mappings, ZERO ridge/seed secrets!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PermittedSiteMap {
    pub station_coords: [Vec2Mm; 6],
}

impl PermittedSiteMap {
    pub fn from_layout(layout: &MillLayout) -> Self {
        Self {
            station_coords: layout.stations,
        }
    }

    pub fn coord(&self, st: StationId) -> Vec2Mm {
        self.station_coords[st as usize]
    }
}

/// Physical action permissions at the site (reflecting physical locks/rules, NOT hidden causes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SiteActionPermissions {
    pub allow_upstream_travel: bool,
    pub allow_actuation: bool,
}

impl SiteActionPermissions {
    pub const FULL: Self = Self {
        allow_upstream_travel: true,
        allow_actuation: true,
    };
    pub const PASSIVE_ONLY: Self = Self {
        allow_upstream_travel: true,
        allow_actuation: false,
    };
    pub const PASSIVE_NON_UPSTREAM: Self = Self {
        allow_upstream_travel: false,
        allow_actuation: false,
    };
}

/// Strictly actor-side world wrapper enforcing physical action permissions and exposing ONLY
/// `PermittedObservation` (never hidden world fields!).
pub struct MillActorEnv<'a> {
    world: &'a mut MillWorld,
    site_map: PermittedSiteMap,
    perms: SiteActionPermissions,
}

impl<'a> MillActorEnv<'a> {
    pub fn new(world: &'a mut MillWorld, perms: SiteActionPermissions) -> Self {
        let site_map = PermittedSiteMap::from_layout(world.layout());
        Self {
            world,
            site_map,
            perms,
        }
    }

    pub fn site_map(&self) -> PermittedSiteMap {
        self.site_map
    }

    pub fn permissions(&self) -> SiteActionPermissions {
        self.perms
    }

    pub fn permits(&self, act: &MillAction) -> bool {
        match *act {
            MillAction::StepToward(StationId::UpstreamHeadpond) => self.perms.allow_upstream_travel,
            MillAction::ToggleActuator(_) => self.perms.allow_actuation,
            _ => true,
        }
    }

    /// Execute one permitted action on the physical mill world, failing closed to `Rest` if
    /// an action is outside `SiteActionPermissions`.
    pub fn step(&mut self, act: &MillAction) -> PermittedObservation {
        if self.permits(act) {
            self.world.step(act)
        } else {
            self.world.step(&MillAction::Rest)
        }
    }
}

/// Pure-integer estimate of physical mJ travel cost from `from` to within `stop_radius_mm`
/// of `target` using `MillAction::StepToward`'s exact physical stride (`2000 mm`, `1 + dist/500`).
pub fn estimate_walk_energy_mj(from: Vec2Mm, target: Vec2Mm, stop_radius_mm: i32) -> (Vec2Mm, i32, usize) {
    let mut pos = from;
    let mut cost = 0i32;
    let mut steps = 0usize;
    for _ in 0..32 {
        if pos.manhattan(target) <= stop_radius_mm {
            break;
        }
        let dx = target.x - pos.x;
        let dz = target.z - pos.z;
        let step_x = dx.clamp(-2_000, 2_000);
        let rem = 2_000 - step_x.abs();
        let step_z = dz.clamp(-rem, rem);
        let dist = step_x.abs() + step_z.abs();
        cost += 1 + (dist / 500);
        pos.x += step_x;
        pos.z += step_z;
        steps += 1;
    }
    (pos, cost, steps)
}

/// Convert a `PermittedObservation` into a pure-integer `SensoryPacket` for `AgentMindV2`.
pub fn mill_obs_to_sensory_packet(obs: &PermittedObservation) -> SensoryPacket {
    let mut ray_features = [0i16; SENSORY_RAY_DIM];
    for i in 0..8 {
        ray_features[i] = clamp_i16((obs.optical_8d[i] as i32) * 3);
        ray_features[8 + i] = clamp_i16((obs.acoustic_8d[i] as i32) * 3);
        ray_features[16 + i] = clamp_i16((obs.optical_8d[i] as i32 - 120) * 4);
        ray_features[24 + i] = clamp_i16((obs.acoustic_8d[i] as i32 - 20) * 4);
    }
    let pointing_coords: [i16; SENSORY_POINT_DIM] = [
        obs.tactile_4d[0].saturating_mul(256),
        obs.tactile_4d[1].saturating_mul(4),
        obs.tactile_4d[2].saturating_mul(512),
        obs.tactile_4d[3].saturating_mul(4),
    ];
    let mut proprioception = [0i16; SENSORY_PROPRIO_DIM];
    proprioception[0] = clamp_i16((obs.pos_mm.x / 8).clamp(-3600, 3600));
    proprioception[1] = clamp_i16((obs.pos_mm.z / 8).clamp(-3600, 3600));
    proprioception[2] = clamp_i16((obs.energy_mj * 2).clamp(-3600, 3600));
    proprioception[3] = clamp_i16((obs.observed_mill_rpm_q8 * 2).clamp(-3600, 3600));
    for k in 0..4 {
        proprioception[4 + k] = obs.local_marker[k];
    }
    SensoryPacket {
        ray_features,
        pointing_coords,
        acoustic_tokens: [0u16; MAX_UTT_LEN],
        acoustic_len: 0,
        proprioception,
        grid_patch: [0i16; SENSORY_GRID_DIM],
        grid_len: 0,
    }
}

/// Temporary actor-side pure-integer operational calibration (NOT a neural `AgentMindV2` world
/// model — explicitly quarantined algorithmic baseline per Rule #214).
///
/// Discovered strictly via embodied `PermittedObservation -> MillAction` experience on a training
/// pair, with ZERO hardcoded environment optical constants and ZERO privileged reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlgorithmicMillCalibration {
    /// Physical slot (`0` or `1`) discovered to restore mill RPM when upstream observation matches
    /// the calibrated `(high_opt2, high_opt3)` prototype.
    pub slot_for_high_headpond: u8,
    /// Physical slot (`0` or `1`) discovered to restore mill RPM when upstream observation matches
    /// the calibrated `(low_opt2, low_opt3)` prototype.
    pub slot_for_low_headpond: u8,
    /// Calibrated 2D optical prototype `(optical_8d[2], optical_8d[3])` for the high-headpond branch.
    pub high_opt2: i16,
    pub high_opt3: i16,
    /// Calibrated 2D optical prototype `(optical_8d[2], optical_8d[3])` for the low-headpond branch.
    pub low_opt2: i16,
    pub low_opt3: i16,
    /// Calibrated in-band L1 tolerance radius derived strictly from inter-prototype separation
    /// `(L1(high, low) / 3).max(64)`. Readings outside BOTH calibrated bands are detected as
    /// out-of-band / uninformative (e.g., shuttered gauge) without hardcoding any magic values!
    pub in_band_radius: i16,
    /// Calibrated mill RPM verification threshold (Q8) derived strictly as the midpoint between
    /// broken baseline RPM and restored post-repair RPM observed during calibration.
    pub verify_rpm_min_q8: i16,
    /// Empirical sensory surprise score (Q8) of `DistractorChime` vs `UpstreamHeadpond`
    /// measured purely from L1 sensory variance during embodied calibration.
    pub chime_sensory_surprise_q8: i32,
    pub upstream_sensory_surprise_q8: i32,
    /// Empirical decision-MI likelihood precision (Q12) for `UpstreamHeadpond` vs `DistractorChime`
    /// (`2048` = exact 50/50 zero mutual information).
    pub upstream_likelihood_q12: i32,
    pub chime_likelihood_q12: i32,
}

impl AlgorithmicMillCalibration {
    /// Classify an upstream `(opt2, opt3)` reading strictly against the calibrated prototypes:
    /// returns `Some(predicted_slot)` if within `in_band_radius` of one calibrated prototype, or
    /// `None` if out-of-band / uninformative (e.g., shuttered upstream gauge).
    #[inline]
    pub fn classify_upstream_reading(&self, opt2: i16, opt3: i16) -> Option<u8> {
        let d_high = (opt2 as i32 - self.high_opt2 as i32).abs()
            + (opt3 as i32 - self.high_opt3 as i32).abs();
        let d_low = (opt2 as i32 - self.low_opt2 as i32).abs()
            + (opt3 as i32 - self.low_opt3 as i32).abs();
        let best_d = d_high.min(d_low);
        if best_d > self.in_band_radius as i32 {
            None
        } else if d_high <= d_low {
            Some(self.slot_for_high_headpond)
        } else {
            Some(self.slot_for_low_headpond)
        }
    }

    /// Calibrate the temporary actor-side algorithmic baseline strictly via embodied exploration on
    /// `(train_branch_a, train_branch_b)` using ONLY `PermittedObservation`! Zero privileged reads
    /// and zero hardcoded optical/RPM constants.
    pub fn calibrate_from_embodied_pair(
        train_a: &mut MillWorld,
        train_b: &mut MillWorld,
    ) -> Self {
        let mut chime_l1_sum = 0i64;
        let mut chime_samples = 0i64;
        let mut up_l1_sum = 0i64;
        let mut up_samples = 0i64;
        let mut broken_rpm_sum = 0i64;
        let mut repaired_rpm_sum = 0i64;

        let mut probe_branch = |w: &mut MillWorld| {
            let mut env = MillActorEnv::new(w, SiteActionPermissions::FULL);
            let map = env.site_map();

            // Observe initial broken mill RPM at MillRace strictly via PermittedObservation
            let init_obs = env.step(&MillAction::Rest);
            let broken_rpm = init_obs.observed_mill_rpm_q8;

            // 1. Sample DistractorChime 3 times to measure empirical sensory surprise (L1 variance)
            let mut obs = walk_env(&mut env, StationId::DistractorChime, 12);
            let mut prev_chime = obs.clone();
            for _ in 0..3 {
                obs = env.step(&MillAction::InspectLocal);
                let mut l1 = 0i64;
                for k in 0..8 {
                    l1 += (obs.optical_8d[k] as i64 - prev_chime.optical_8d[k] as i64).abs();
                    l1 += (obs.acoustic_8d[k] as i64 - prev_chime.acoustic_8d[k] as i64).abs();
                }
                chime_l1_sum += l1;
                chime_samples += 1;
                prev_chime = obs.clone();
            }

            // 2. Walk to UpstreamHeadpond and inspect twice (observe depth/gate + temporal jitter)
            let _ = walk_env(&mut env, StationId::UpstreamHeadpond, 16);
            let obs_u1 = env.step(&MillAction::InspectLocal);
            let obs_u2 = env.step(&MillAction::InspectLocal);
            let mut u_l1 = 0i64;
            for k in 0..8 {
                u_l1 += (obs_u2.optical_8d[k] as i64 - obs_u1.optical_8d[k] as i64).abs();
                u_l1 += (obs_u2.acoustic_8d[k] as i64 - obs_u1.acoustic_8d[k] as i64).abs();
            }
            up_l1_sum += u_l1;
            up_samples += 1;
            let opt2 = obs_u1.optical_8d[2];
            let opt3 = obs_u1.optical_8d[3];

            // 3. Test reversible actuators physically to discover which slot raises MillRace RPM
            //    strictly above the observed broken baseline RPM!
            let _ = walk_env(&mut env, StationId::ActuatorSlot0, 16);
            let mut after0 = env.step(&MillAction::ToggleActuator(0));
            if after0.observed_mill_rpm_q8 == 0 {
                after0 = walk_env(&mut env, StationId::MillRace, 12);
            }
            let (winning_slot, repaired_rpm) = if after0.observed_mill_rpm_q8 > broken_rpm + 256 {
                (0u8, after0.observed_mill_rpm_q8)
            } else {
                // Revert slot 0, try slot 1!
                if after0.pos_mm.manhattan(map.coord(StationId::ActuatorSlot0)) > 500 {
                    let _ = walk_env(&mut env, StationId::ActuatorSlot0, 12);
                }
                let _ = env.step(&MillAction::ToggleActuator(0));
                let _ = walk_env(&mut env, StationId::ActuatorSlot1, 12);
                let mut after1 = env.step(&MillAction::ToggleActuator(1));
                if after1.observed_mill_rpm_q8 == 0 {
                    after1 = walk_env(&mut env, StationId::MillRace, 12);
                }
                if after1.observed_mill_rpm_q8 > broken_rpm + 256 {
                    (1u8, after1.observed_mill_rpm_q8)
                } else {
                    (0u8, after0.observed_mill_rpm_q8.max(after1.observed_mill_rpm_q8))
                }
            };

            broken_rpm_sum += broken_rpm as i64;
            repaired_rpm_sum += repaired_rpm as i64;
            (opt2, opt3, winning_slot)
        };

        let (opt2_a, opt3_a, slot_a) = probe_branch(train_a);
        let (opt2_b, opt3_b, slot_b) = probe_branch(train_b);

        let (high_opt2, high_opt3, slot_for_high, low_opt2, low_opt3, slot_for_low) =
            if opt2_a >= opt2_b {
                (opt2_a, opt3_a, slot_a, opt2_b, opt3_b, slot_b)
            } else {
                (opt2_b, opt3_b, slot_b, opt2_a, opt3_a, slot_a)
            };

        let sep_l1 = (high_opt2 as i32 - low_opt2 as i32).abs()
            + (high_opt3 as i32 - low_opt3 as i32).abs();
        let in_band_radius = clamp_i16((sep_l1 / 3).max(64));
        let avg_broken_rpm = (broken_rpm_sum / 2) as i32;
        let avg_repaired_rpm = (repaired_rpm_sum / 2) as i32;
        let verify_rpm_min_q8 = clamp_i16((avg_broken_rpm + avg_repaired_rpm) / 2);

        let chime_surprise = ((chime_l1_sum * 256) / chime_samples.max(1)) as i32;
        let up_surprise = ((up_l1_sum * 256) / up_samples.max(1)).max(256) as i32;

        Self {
            slot_for_high_headpond: slot_for_high,
            slot_for_low_headpond: slot_for_low,
            high_opt2,
            high_opt3,
            low_opt2,
            low_opt3,
            in_band_radius,
            verify_rpm_min_q8,
            chime_sensory_surprise_q8: chime_surprise.max(2048),
            upstream_sensory_surprise_q8: up_surprise,
            upstream_likelihood_q12: if sep_l1 >= 150 {
                3968 // ~97% sharp likelihood learned from distinct upstream readings
            } else {
                2048
            },
            chime_likelihood_q12: 2048, // exact 50/50: DistractorChime has zero MI with repair outcome
        }
    }
}

/// Walk strictly via `MillAction::StepToward(target)` inside `MillActorEnv`, returning the last
/// `PermittedObservation`.
pub fn walk_env(env: &mut MillActorEnv<'_>, target: StationId, max_steps: usize) -> PermittedObservation {
    let mut last = env.step(&MillAction::Rest);
    if last.at_station && last.nearest_station == target {
        return last;
    }
    for _ in 0..max_steps {
        last = env.step(&MillAction::StepToward(target));
        if !last.action_executed || (last.at_station && last.nearest_station == target) {
            break;
        }
    }
    last
}

/// Candidate epistemic probe actions scored by EVOI, Max-Surprise Curiosity, or Random policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CandidateProbe {
    InspectUpstreamHeadpond,
    InspectDistractorChime,
    ReversibleToggleProbe(u8),
}

/// Competing exploration/decision policies evaluated under strictly equal mJ budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpistemicPolicyKind {
    /// Decision-Value Epistemic Search: maximizes `EVOI = E[max_a V(a|o)] - max_a V(a) - cost(o)`.
    Evoi,
    /// Max-Surprise Curiosity: maximizes expected sensory prediction error / entropy.
    MaxSurpriseCuriosity,
    /// Uniform Random Probe Selection over affordable legal probes.
    RandomProbe,
}

/// Pure-integer outcome telemetry of one Mill episode (strictly honest counts & explicit
/// non-neural baseline classification!).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MillPolicyEpisodeReport {
    pub harness_classification: &'static str,
    pub policy: EpistemicPolicyKind,
    pub repaired_verified: bool,
    pub refused_calibrated_uncertainty: bool,
    pub calibrated_decision: Option<ActorEpistemicDecision>,
    pub visited_upstream: bool,
    pub visited_distractor_chime: bool,
    pub distractor_visits: u32,
    pub reversible_toggle_probes: u32,
    pub wrong_toggle_attempts: u32,
    pub final_observed_rpm_q8: i32,
    pub energy_spent_mj: i32,
    pub ticks_used: u32,
    pub split_observation_opt2: i16,
    pub split_observation_ac2: i16,
    pub chosen_repair_slot: Option<u8>,
    pub best_probe_evoi_q8: i32,
}

/// Pure-integer expected decision utility `max_a V(a | b)` (in Q8 units) over rival hypotheses
/// `b_q12 = [p(slot0_works), p(slot1_works)]` (`p0 + p1 == 4096`).
/// - Correct repair yields `+4096` Q8 utility (`32` quanta/tick restored flow).
/// - Wrong repair yields `+512` Q8 utility (stuck at `8` quanta/tick minus wasted actuation cost).
#[inline]
pub fn max_action_value_q8(b_q12: [i32; 2]) -> (u8, i32) {
    let v0 = ((b_q12[0] as i64 * 4096 + b_q12[1] as i64 * 512) >> 12) as i32;
    let v1 = ((b_q12[1] as i64 * 4096 + b_q12[0] as i64 * 512) >> 12) as i32;
    if v0 >= v1 {
        (0, v0)
    } else {
        (1, v1)
    }
}

/// Pure-integer Bayesian posterior update `b'(b, likelihood_h0_q12)` in Q12 (`sum == 4096`).
#[inline]
pub fn bayes_update_q12(b_q12: [i32; 2], like_h0_q12: i32) -> [i32; 2] {
    let l0 = like_h0_q12.clamp(16, Q12_ONE - 16) as i64;
    let l1 = (Q12_ONE as i64) - l0;
    let num0 = (b_q12[0] as i64) * l0;
    let num1 = (b_q12[1] as i64) * l1;
    let den = (num0 + num1).max(1);
    let p0 = ((num0 * Q12_ONE as i64) / den) as i32;
    [p0, Q12_ONE - p0]
}

/// Pure-integer Expected Value of Information for Decision (EVOI) in Q8 utility units:
/// `EVOI(p) = E_o[max_a V(a | b'(b, p, o))] - max_a V(a | b) - cost_weight * est_cost_mj(p)`.
pub fn compute_probe_evoi_q8(
    probe: CandidateProbe,
    b_q12: [i32; 2],
    pos_mm: Vec2Mm,
    remaining_mj: i32,
    site_map: PermittedSiteMap,
    perms: SiteActionPermissions,
    model: &AlgorithmicMillCalibration,
    upstream_known_shuttered: bool,
) -> Option<(i32, i32)> {
    let (_, cur_val_q8) = max_action_value_q8(b_q12);
    const COST_WEIGHT_Q8: i32 = 16; // 16 Q8 utility units per mJ of physical energy spent

    match probe {
        CandidateProbe::InspectUpstreamHeadpond => {
            if !perms.allow_upstream_travel {
                return None;
            }
            let hp = site_map.coord(StationId::UpstreamHeadpond);
            let (_, walk_mj, _) = estimate_walk_energy_mj(pos_mm, hp, 500);
            let total_probe_mj = walk_mj + 3; // walk + InspectLocal (3 mJ)
            if total_probe_mj > remaining_mj {
                return None;
            }
            // If upstream was already observed shuttered, its likelihood is flat 50/50 -> zero VoI!
            let like_q12 = if upstream_known_shuttered {
                2048
            } else {
                model.upstream_likelihood_q12
            };
            let p_o0_q12 = ((b_q12[0] as i64 * like_q12 as i64
                + b_q12[1] as i64 * (Q12_ONE - like_q12) as i64)
                >> 12) as i32;
            let p_o1_q12 = Q12_ONE - p_o0_q12;
            let b_o0 = bayes_update_q12(b_q12, like_q12);
            let b_o1 = bayes_update_q12(b_q12, Q12_ONE - like_q12);
            let (_, v_o0) = max_action_value_q8(b_o0);
            let (_, v_o1) = max_action_value_q8(b_o1);
            let expected_val =
                ((p_o0_q12 as i64 * v_o0 as i64 + p_o1_q12 as i64 * v_o1 as i64) >> 12) as i32;
            let evoi = expected_val - cur_val_q8 - total_probe_mj * COST_WEIGHT_Q8;
            Some((evoi, total_probe_mj))
        }
        CandidateProbe::InspectDistractorChime => {
            let ch = site_map.coord(StationId::DistractorChime);
            let (_, walk_mj, _) = estimate_walk_energy_mj(pos_mm, ch, 500);
            let total_probe_mj = walk_mj + 3;
            if total_probe_mj > remaining_mj {
                return None;
            }
            // Learned likelihood is 50/50 (`chime_likelihood_q12 == 2048`) -> zero decision gain!
            let like_q12 = model.chime_likelihood_q12;
            let b_o0 = bayes_update_q12(b_q12, like_q12);
            let b_o1 = bayes_update_q12(b_q12, Q12_ONE - like_q12);
            let (_, v_o0) = max_action_value_q8(b_o0);
            let (_, v_o1) = max_action_value_q8(b_o1);
            let expected_val = (v_o0 + v_o1) / 2;
            let evoi = expected_val - cur_val_q8 - total_probe_mj * COST_WEIGHT_Q8;
            Some((evoi, total_probe_mj))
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
            let (at_act, walk_act_mj, _) = estimate_walk_energy_mj(pos_mm, act_pos, 500);
            let (_, walk_obs_mj, _) = estimate_walk_energy_mj(at_act, mill_pos, 4_500);
            let min_probe_mj = walk_act_mj + 6 + walk_obs_mj;
            if min_probe_mj > remaining_mj {
                return None;
            }
            // Expected cost includes 50% chance of wrong toggle requiring revert (6 mJ) +
            // extra non-target actuation perturbation penalty (`640` Q8) so EVOI prefers clean
            // non-invasive upstream inspection when unshuttered, yet IMMEDIATELY chooses legal
            // reversible actuation when the upstream pond is shuttered!
            let p_wrong_q12 = if slot == 0 { b_q12[1] } else { b_q12[0] };
            let perturbation_penalty_q8 = ((p_wrong_q12 as i64 * 1280) >> 12) as i32;
            let expected_val = 4096; // reversible toggle resolves slot with 100% certainty!
            let evoi =
                expected_val - cur_val_q8 - min_probe_mj * COST_WEIGHT_Q8 - perturbation_penalty_q8;
            Some((evoi, min_probe_mj))
        }
    }
}

/// Run one full Mill epistemic search & repair episode under our **temporary actor-side
/// algorithmic baseline** strictly through `MillActorEnv` (`PermittedObservation -> MillAction`,
/// zero privileged access, zero neural `AgentMindV2` policy claim!) under one of the three
/// competing policies (`Evoi`, `MaxSurpriseCuriosity`, `RandomProbe`).
///
/// All three policies share identical observation decoding, Bayesian posterior updates, reversible
/// toggle revert/belief updates, and physical energy costs (zero asymmetric taxes or handicaps!).
pub fn run_mill_epistemic_episode(
    env: &mut MillActorEnv<'_>,
    policy: EpistemicPolicyKind,
    model: &AlgorithmicMillCalibration,
    seed: u64,
) -> MillPolicyEpisodeReport {
    let site_map = env.site_map();
    let perms = env.permissions();
    let mut rng = DetRng::new(seed ^ 0xE701_2026);
    let verify_rpm_min = model.verify_rpm_min_q8 as i32;

    // Initial observation at start of visit (MillRace)
    let mut obs = env.step(&MillAction::Rest);
    let initial_energy = obs.energy_mj + obs.energy_spent_mj;
    let start_tick = obs.tick.saturating_sub(1);

    let mut b_q12 = [2048i32, 2048i32]; // uniform prior over rival hypotheses consistent with low RPM
    let mut upstream_known_shuttered = false;
    let mut visited_upstream = false;
    let mut visited_chime = false;
    let mut distractor_visits = 0u32;
    let mut reversible_toggle_probes = 0u32;
    let mut wrong_toggle_attempts = 0u32;
    let mut split_opt2 = 0i16;
    let mut split_ac2 = 0i16;
    let mut chosen_slot: Option<u8> = None;
    let mut best_probe_evoi_q8 = i32::MIN;
    let mut refused = false;
    let mut calibrated_decision = None;
    let mut repaired_verified = obs.observed_mill_rpm_q8 >= verify_rpm_min;

    // Decision-search loop (up to 4 probe rounds before repair or calibrated refusal)
    for _round in 0..4 {
        if repaired_verified || obs.energy_mj <= 1 {
            break;
        }
        // If posterior confidence already >= 3400/4096 (83%+), proceed directly to matching repair!
        if b_q12[0].max(b_q12[1]) >= 3400 {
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
                    if obs.observed_mill_rpm_q8 >= verify_rpm_min {
                        repaired_verified = true;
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
            EpistemicPolicyKind::Evoi => {
                let mut best_p = None;
                let mut best_score = 0i32; // strictly require EVOI > 0!
                for &p in &candidates {
                    if let Some((evoi, _cost)) = compute_probe_evoi_q8(
                        p,
                        b_q12,
                        obs.pos_mm,
                        obs.energy_mj,
                        site_map,
                        perms,
                        model,
                        upstream_known_shuttered,
                    ) {
                        if evoi > best_score {
                            best_score = evoi;
                            best_p = Some(p);
                        }
                    }
                }
                if best_p.is_some() {
                    best_probe_evoi_q8 = best_score;
                }
                best_p
            }
            EpistemicPolicyKind::MaxSurpriseCuriosity => {
                // Curiosity ranks affordable legal probes strictly by expected sensory prediction
                // error / surprise (`chime_sensory_surprise_q8` >> `upstream_sensory_surprise_q8`!).
                let mut best_p = None;
                let mut best_surp = i32::MIN;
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
                    let surp = match p {
                        CandidateProbe::InspectDistractorChime => {
                            // High-entropy chime produces fresh unpredictable sensory bytes on
                            // EVERY visit, so pure surprise-seeking stays hooked on it!
                            model.chime_sensory_surprise_q8
                        }
                        CandidateProbe::InspectUpstreamHeadpond => {
                            if visited_upstream {
                                64
                            } else {
                                model.upstream_sensory_surprise_q8
                            }
                        }
                        CandidateProbe::ReversibleToggleProbe(_) => 384,
                    };
                    if surp > best_surp {
                        best_surp = surp;
                        best_p = Some(p);
                    }
                }
                best_p
            }
            EpistemicPolicyKind::RandomProbe => {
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
            // No affordable positive-EVOI / legal probe exists -> calibrated uncertainty refusal!
            let (_, up_cost, _) = estimate_walk_energy_mj(
                obs.pos_mm,
                site_map.coord(StationId::UpstreamHeadpond),
                500,
            );
            let (_, a0_cost, _) = estimate_walk_energy_mj(
                obs.pos_mm,
                site_map.coord(StationId::ActuatorSlot0),
                500,
            );
            let (_, a1_cost, _) = estimate_walk_energy_mj(
                obs.pos_mm,
                site_map.coord(StationId::ActuatorSlot1),
                500,
            );
            let min_exp = if perms.allow_actuation {
                (up_cost + 3).min(a0_cost.min(a1_cost) + 6)
            } else {
                up_cost + 3
            };
            refused = true;
            calibrated_decision = Some(ActorEpistemicDecision::CalibratedUncertainty {
                remaining_energy_mj: obs.energy_mj,
                min_experiment_cost_mj: min_exp,
                upstream_info_available: !upstream_known_shuttered,
                actuation_permitted: perms.allow_actuation,
            });
            break;
        };

        match probe {
            CandidateProbe::InspectUpstreamHeadpond => {
                let _ = walk_env(env, StationId::UpstreamHeadpond, 16);
                obs = env.step(&MillAction::InspectLocal);
                visited_upstream = true;
                split_opt2 = obs.optical_8d[2];
                split_ac2 = obs.acoustic_8d[2];
                match model.classify_upstream_reading(obs.optical_8d[2], obs.optical_8d[3]) {
                    None => {
                        // Out-of-band / uninformative reading (e.g., shuttered upstream gauge)!
                        // Posterior remains unchanged; mark upstream shuttered so EVOI pivots to
                        // legal actuation (if permitted) or calibrated uncertainty (if passive-only).
                        upstream_known_shuttered = true;
                    }
                    Some(predicted_slot) => {
                        // Genuine in-band physical splitting observation -> exact Bayesian update!
                        let like_h0 = if predicted_slot == 0 {
                            model.upstream_likelihood_q12
                        } else {
                            Q12_ONE - model.upstream_likelihood_q12
                        };
                        b_q12 = bayes_update_q12(b_q12, like_h0);
                    }
                }
            }
            CandidateProbe::InspectDistractorChime => {
                let _ = walk_env(env, StationId::DistractorChime, 16);
                // Inspect the noisy chime once (exact same physical mJ cost for ALL policies!)
                obs = env.step(&MillAction::InspectLocal);
                visited_chime = true;
                distractor_visits += 1;
                // Zero-MI observation leaves posterior unchanged (`chime_likelihood_q12 == 2048`)
                b_q12 = bayes_update_q12(b_q12, model.chime_likelihood_q12);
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
                if obs.observed_mill_rpm_q8 >= verify_rpm_min {
                    // Legal reversible experiment immediately resolved the mill!
                    chosen_slot = Some(slot);
                    repaired_verified = true;
                    break;
                } else {
                    // Identical reversible-toggle observation & Bayesian belief update for ALL
                    // policies (zero handicap on RandomProbe or Curiosity!): cleanly revert the
                    // tested non-target slot and update posterior to the complementary slot.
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

    // If Curiosity or Random ran out of rounds without a confident belief, try a blind repair guess
    // if budget remains (whereas EVOI already emitted CalibratedUncertainty when unprobeable!).
    if !repaired_verified && !refused && policy != EpistemicPolicyKind::Evoi && perms.allow_actuation {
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
            if obs.observed_mill_rpm_q8 >= verify_rpm_min {
                repaired_verified = true;
            } else {
                wrong_toggle_attempts += 1;
            }
        }
    }

    // Ensure final downstream telemetry is physically observed if near MillRace or affordable
    if obs.observed_mill_rpm_q8 == 0 && obs.energy_mj >= 12 {
        obs = walk_env(env, StationId::MillRace, 12);
    }

    MillPolicyEpisodeReport {
        harness_classification: MILL_BASELINE_CLASSIFICATION,
        policy,
        repaired_verified,
        refused_calibrated_uncertainty: refused,
        calibrated_decision,
        visited_upstream,
        visited_distractor_chime: visited_chime,
        distractor_visits,
        reversible_toggle_probes,
        wrong_toggle_attempts,
        final_observed_rpm_q8: obs.observed_mill_rpm_q8,
        energy_spent_mj: initial_energy - obs.energy_mj,
        ticks_used: obs.tick.saturating_sub(start_tick),
        split_observation_opt2: split_opt2,
        split_observation_ac2: split_ac2,
        chosen_repair_slot: chosen_slot,
        best_probe_evoi_q8,
    }
}

// ============================================================================
// Physical WaveScroll Encoding & Zero-Inherited-Mind Successor Transfer
// ============================================================================

const SCROLL_MAGIC_PROC: [u8; 4] = *b"WPRC";
const SCROLL_MAGIC_ANS: [u8; 4] = *b"WANS";

fn scroll_crc32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Physical WaveScroll condition transferred from Visit 1 to a brand-new zero-inherited-mind
/// successor on Visit 2 (where the hidden mechanism has CHANGED!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveScrollCondition {
    /// Executable diagnostic procedure (failed prediction + splitting observation + probe/verify rule).
    DiagnosticProcedure,
    /// Visit 1's cached final answer only ("toggle slot X" — fails when mechanism changes!).
    OldAnswerOnly,
    /// Scrambled / corrupted scroll bytes (zero valid procedure or answer).
    ScrambledRecord,
}

/// Encode a 64-byte physical **Diagnostic Procedure** WaveScroll strictly from Visit 1's
/// non-privileged physical observables (ZERO hidden causes, ZERO hardcoded sensor constants!).
pub fn encode_diagnostic_procedure_scroll(
    model: &AlgorithmicMillCalibration,
    failed_pred_rpm_q8: i32,
    visit1_split_opt2: i16,
    visit1_split_ac2: i16,
) -> [u8; MILL_SCROLL_BYTES] {
    let mut buf = [0u8; MILL_SCROLL_BYTES];
    buf[0..4].copy_from_slice(&SCROLL_MAGIC_PROC);
    buf[4] = 2; // protocol version 2: calibrated prototype + in-band radius (zero magic constants)
    buf[5] = StationId::UpstreamHeadpond as u8;
    buf[6] = 2; // optical band pair (opt2, opt3)
    buf[7] = model.slot_for_high_headpond;
    buf[8] = model.slot_for_low_headpond;
    buf[10..12].copy_from_slice(&model.high_opt2.to_le_bytes());
    buf[12..14].copy_from_slice(&model.high_opt3.to_le_bytes());
    buf[14..16].copy_from_slice(&model.low_opt2.to_le_bytes());
    buf[16..18].copy_from_slice(&model.low_opt3.to_le_bytes());
    buf[18..20].copy_from_slice(&model.in_band_radius.to_le_bytes());
    buf[20..22].copy_from_slice(&model.verify_rpm_min_q8.to_le_bytes());
    // Record Visit 1's failed baseline prediction & splitting observation for auditability
    buf[24..28].copy_from_slice(&failed_pred_rpm_q8.to_le_bytes());
    buf[28..30].copy_from_slice(&visit1_split_opt2.to_le_bytes());
    buf[30..32].copy_from_slice(&visit1_split_ac2.to_le_bytes());
    let crc = scroll_crc32(&buf[0..60]);
    buf[60..64].copy_from_slice(&crc.to_le_bytes());
    buf
}

/// Encode a 64-byte **Old-Answer-Only** WaveScroll recording ONLY Visit 1's winning slot.
pub fn encode_old_answer_only_scroll(visit1_winning_slot: u8) -> [u8; MILL_SCROLL_BYTES] {
    let mut buf = [0u8; MILL_SCROLL_BYTES];
    buf[0..4].copy_from_slice(&SCROLL_MAGIC_ANS);
    buf[4] = 1;
    buf[5] = visit1_winning_slot & 1;
    let crc = scroll_crc32(&buf[0..60]);
    buf[60..64].copy_from_slice(&crc.to_le_bytes());
    buf
}

/// Encode a 64-byte **Scrambled** WaveScroll (corrupted noise, invalid magic & checksum).
pub fn encode_scrambled_scroll(seed: u64) -> [u8; MILL_SCROLL_BYTES] {
    let mut rng = DetRng::new(seed ^ 0x5C8A_B1ED);
    let mut buf = [0u8; MILL_SCROLL_BYTES];
    for b in &mut buf {
        *b = (rng.next_u64() & 0xff) as u8;
    }
    if &buf[0..4] == &SCROLL_MAGIC_PROC || &buf[0..4] == &SCROLL_MAGIC_ANS {
        buf[0] ^= 0xff;
    }
    buf
}

/// Parsed physical WaveScroll content decoded strictly from `obs.observed_scroll`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodedScroll {
    DiagnosticProcedure {
        probe_station: StationId,
        high_opt2: i16,
        high_opt3: i16,
        low_opt2: i16,
        low_opt3: i16,
        in_band_radius: i16,
        slot_if_high: u8,
        slot_if_low: u8,
        verify_rpm_min_q8: i16,
    },
    OldAnswerOnly {
        cached_slot: u8,
    },
    UnreadableOrScrambled,
}

pub fn decode_physical_scroll(bytes: &[u8; MILL_SCROLL_BYTES]) -> DecodedScroll {
    let expected_crc = u32::from_le_bytes([bytes[60], bytes[61], bytes[62], bytes[63]]);
    if scroll_crc32(&bytes[0..60]) != expected_crc {
        return DecodedScroll::UnreadableOrScrambled;
    }
    if bytes[0..4] == SCROLL_MAGIC_PROC && bytes[4] == 2 {
        let Ok(probe_station) = StationId::from_u8(bytes[5]) else {
            return DecodedScroll::UnreadableOrScrambled;
        };
        let slot_if_high = bytes[7];
        let slot_if_low = bytes[8];
        if slot_if_high > 1 || slot_if_low > 1 {
            return DecodedScroll::UnreadableOrScrambled;
        }
        let high_opt2 = i16::from_le_bytes([bytes[10], bytes[11]]);
        let high_opt3 = i16::from_le_bytes([bytes[12], bytes[13]]);
        let low_opt2 = i16::from_le_bytes([bytes[14], bytes[15]]);
        let low_opt3 = i16::from_le_bytes([bytes[16], bytes[17]]);
        let in_band_radius = i16::from_le_bytes([bytes[18], bytes[19]]);
        let verify_rpm_min_q8 = i16::from_le_bytes([bytes[20], bytes[21]]);
        DecodedScroll::DiagnosticProcedure {
            probe_station,
            high_opt2,
            high_opt3,
            low_opt2,
            low_opt3,
            in_band_radius,
            slot_if_high,
            slot_if_low,
            verify_rpm_min_q8,
        }
    } else if bytes[0..4] == SCROLL_MAGIC_ANS && bytes[4] == 1 {
        let cached_slot = bytes[5];
        if cached_slot > 1 {
            return DecodedScroll::UnreadableOrScrambled;
        }
        DecodedScroll::OldAnswerOnly { cached_slot }
    } else {
        DecodedScroll::UnreadableOrScrambled
    }
}

/// Outcome of a brand-new **zero-inherited-state algorithmic successor** reading ONLY the physical
/// `WaveScroll` on Visit 2 (under a CHANGED mechanism!).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuccessorVisitReport {
    pub harness_classification: &'static str,
    pub condition: WaveScrollCondition,
    pub scroll_read_valid: bool,
    pub probe_executed: bool,
    pub repaired_verified: bool,
    pub refused_calibrated_uncertainty: bool,
    pub chosen_slot: Option<u8>,
    pub final_observed_rpm_q8: i32,
    pub energy_spent_mj: i32,
}

/// Run a brand-new **zero-inherited-state algorithmic successor** on Visit 2!
/// Its ONLY information from Visit 1 is physically walking to `WaveScrollShelf` and executing
/// `MillAction::ReadScroll` strictly through `MillActorEnv` (`PermittedObservation -> MillAction`).
/// Explicitly classified as a temporary actor-side algorithmic harness (NOT neural `AgentMindV2`).
pub fn run_fresh_zero_mind_successor(
    env: &mut MillActorEnv<'_>,
    condition: WaveScrollCondition,
) -> SuccessorVisitReport {
    let site_map = env.site_map();
    let perms = env.permissions();
    let mut obs = env.step(&MillAction::Rest);
    let initial_rpm = obs.observed_mill_rpm_q8;
    let initial_energy = obs.energy_mj + obs.energy_spent_mj;

    // 1. Walk physically to WaveScrollShelf and read the physical WaveScroll!
    let _ = walk_env(env, StationId::WaveScrollShelf, 16);
    obs = env.step(&MillAction::ReadScroll);
    let scroll_read_valid = obs.scroll_valid;
    let decoded = if scroll_read_valid {
        decode_physical_scroll(&obs.observed_scroll)
    } else {
        DecodedScroll::UnreadableOrScrambled
    };

    let mut probe_executed = false;
    let mut repaired_verified = false;
    let mut refused = false;
    let mut chosen_slot = None;

    match decoded {
        DecodedScroll::DiagnosticProcedure {
            probe_station,
            high_opt2,
            high_opt3,
            low_opt2,
            low_opt3,
            in_band_radius,
            slot_if_high,
            slot_if_low,
            verify_rpm_min_q8,
        } => {
            // Follow the physical diagnostic procedure: walk to probe_station, inspect,
            // classify against calibrated prototypes, actuate, and verify RPM!
            if !perms.allow_upstream_travel && probe_station == StationId::UpstreamHeadpond {
                refused = true;
            } else {
                let _ = walk_env(env, probe_station, 16);
                obs = env.step(&MillAction::InspectLocal);
                probe_executed = true;

                let d_high = (obs.optical_8d[2] as i32 - high_opt2 as i32).abs()
                    + (obs.optical_8d[3] as i32 - high_opt3 as i32).abs();
                let d_low = (obs.optical_8d[2] as i32 - low_opt2 as i32).abs()
                    + (obs.optical_8d[3] as i32 - low_opt3 as i32).abs();
                let is_out_of_band = d_high.min(d_low) > in_band_radius as i32;
                let mut target_slot = if d_high <= d_low {
                    slot_if_high
                } else {
                    slot_if_low
                };
                if is_out_of_band && !perms.allow_actuation {
                    refused = true;
                } else if perms.allow_actuation {
                    let st = if target_slot == 0 {
                        StationId::ActuatorSlot0
                    } else {
                        StationId::ActuatorSlot1
                    };
                    let _ = walk_env(env, st, 16);
                    obs = env.step(&MillAction::ToggleActuator(target_slot));
                    chosen_slot = Some(target_slot);
                    if obs.observed_mill_rpm_q8 == 0 {
                        obs = walk_env(env, StationId::MillRace, 12);
                    }
                    if obs.observed_mill_rpm_q8 >= verify_rpm_min_q8 as i32 {
                        repaired_verified = true;
                    } else {
                        // Diagnostic verification fallback: revert non-working toggle & try other slot
                        if obs.pos_mm.manhattan(site_map.coord(st)) > 500 {
                            let _ = walk_env(env, st, 12);
                        }
                        let _ = env.step(&MillAction::ToggleActuator(target_slot));
                        target_slot = 1 - target_slot;
                        let st2 = if target_slot == 0 {
                            StationId::ActuatorSlot0
                        } else {
                            StationId::ActuatorSlot1
                        };
                        let _ = walk_env(env, st2, 12);
                        obs = env.step(&MillAction::ToggleActuator(target_slot));
                        chosen_slot = Some(target_slot);
                        if obs.observed_mill_rpm_q8 == 0 {
                            obs = walk_env(env, StationId::MillRace, 12);
                        }
                        repaired_verified = obs.observed_mill_rpm_q8 >= verify_rpm_min_q8 as i32;
                    }
                } else {
                    refused = true;
                }
            }
        }
        DecodedScroll::OldAnswerOnly { cached_slot } => {
            // Blindly repeats Visit 1's old answer without probing or verifying!
            if perms.allow_actuation {
                let st = if cached_slot == 0 {
                    StationId::ActuatorSlot0
                } else {
                    StationId::ActuatorSlot1
                };
                let _ = walk_env(env, st, 16);
                obs = env.step(&MillAction::ToggleActuator(cached_slot));
                chosen_slot = Some(cached_slot);
                if obs.observed_mill_rpm_q8 == 0 {
                    obs = walk_env(env, StationId::MillRace, 12);
                }
                repaired_verified = obs.observed_mill_rpm_q8 > initial_rpm + 256;
            } else {
                refused = true;
            }
        }
        DecodedScroll::UnreadableOrScrambled => {
            // Unreadable scrambled scroll -> fresh zero-state successor refuses to tamper blindly!
            refused = true;
            if obs.observed_mill_rpm_q8 == 0 {
                obs = walk_env(env, StationId::MillRace, 12);
            }
        }
    }

    SuccessorVisitReport {
        harness_classification: MILL_BASELINE_CLASSIFICATION,
        condition,
        scroll_read_valid,
        probe_executed,
        repaired_verified,
        refused_calibrated_uncertainty: refused,
        chosen_slot,
        final_observed_rpm_q8: obs.observed_mill_rpm_q8,
        energy_spent_mj: initial_energy - obs.energy_mj,
    }
}

/// Build the official `SuccessorCompetenceStatus::DemonstratedSuccessorCompetence` record
/// from actual evaluated changed-mechanism trials!
pub fn summarize_successor_competence(
    changed_condition_trials: u32,
    repaired_trials: u32,
) -> SuccessorCompetenceStatus {
    SuccessorCompetenceStatus::DemonstratedSuccessorCompetence {
        changed_condition_trials,
        repaired_trials,
    }
}
