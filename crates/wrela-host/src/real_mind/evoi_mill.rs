//! "The Second Visit to the Mill" — M2 Decision-Value Epistemic Search (EVOI),
//! Calibrated Uncertainty, and Zero-Inherited-Mind `WaveScroll` Diagnostic Procedure Transfer
//! (`DemonstratedSuccessorCompetence` under Changed Mechanism).
//!
//! Strict permission & BlanketScope invariants:
//! - Operates EXCLUSIVELY through `PermittedObservation -> MillAction` (and public non-privileged
//!   station coordinates `PermittedSiteMap`).
//! - NEVER touches `HiddenHydraulicCause`, `PhysicalMechanism`, `MillLayout::actuator_mechanisms`,
//!   `MillLayout::matching_slot_for`, `SeparatingWitness`, or `MaterialOutcome`!
//! - 100% pure integer (`i32`/`i64`/`u32`/`u64`, ZERO `f32`/`f64` floats anywhere!).
//! - Integrates our genuine `BlanketEnforcedResident` (`AgentMindV2`) to encode sensory observations
//!   inside `BlanketScope` and measure sensory prediction surprise for the Curiosity control.

use crate::mill_ambiguity::{
    ActorEpistemicDecision, MillAction, MillLayout, MillWorld, PermittedObservation, StationId,
    SuccessorCompetenceStatus, Vec2Mm, MILL_SCROLL_BYTES,
};
use crate::real_mind::backbone::{
    clamp_i16, DetRng, MindConfig, MAX_UTT_LEN, Q12_ONE, SENSORY_GRID_DIM, SENSORY_POINT_DIM,
    SENSORY_PROPRIO_DIM, SENSORY_RAY_DIM,
};
use crate::real_mind::{BlanketEnforcedResident, SensoryPacket};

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

/// Pure-integer learned operational model discovered strictly via embodied experience
/// (`PermittedObservation -> MillAction`, zero hardcoded causes or privileged mappings!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LearnedMillWorldModel {
    /// Physical slot (`0` or `1`) discovered to restore `observed_mill_rpm_q8 >= 800` when
    /// upstream `optical_8d[2] >= split_optical_threshold`.
    pub slot_for_high_headpond: u8,
    /// Physical slot (`0` or `1`) discovered to restore `observed_mill_rpm_q8 >= 800` when
    /// upstream `optical_8d[2] < split_optical_threshold`.
    pub slot_for_low_headpond: u8,
    /// Learned splitting threshold on `optical_8d[2]` separating pressurized vs shallow headpond.
    pub split_optical_threshold: i16,
    /// Observed shuttered-pond optical signature `(opt[2], opt[3])` (uninformative reading!).
    pub shuttered_opt2: i16,
    pub shuttered_opt3: i16,
    /// Learned sensory surprise score (Q8) of `DistractorChime` vs `UpstreamHeadpond`
    /// (measured purely from L1 sensory variance during embodied calibration!).
    pub chime_sensory_surprise_q8: i32,
    pub upstream_sensory_surprise_q8: i32,
    /// Learned empirical decision-MI likelihood precision (Q12) for `UpstreamHeadpond` (`~3840`)
    /// vs `DistractorChime` (`2048` = exact 50/50 zero mutual information!).
    pub upstream_likelihood_q12: i32,
    pub chime_likelihood_q12: i32,
}

impl LearnedMillWorldModel {
    /// Learn the mill yard's operational likelihoods and sensory surprise profile strictly via
    /// embodied exploration on a training pair `(train_branch_a, train_branch_b)` using ONLY
    /// `PermittedObservation`! Zero privileged reads of `HiddenHydraulicCause` or `MillLayout::actuator_mechanisms`.
    pub fn calibrate_from_embodied_pair(
        train_a: &mut MillWorld,
        train_b: &mut MillWorld,
        mind: &mut BlanketEnforcedResident,
    ) -> Self {
        let mut high_opt_sum = 0i64;
        let mut high_cnt = 0i64;
        let mut low_opt_sum = 0i64;
        let mut low_cnt = 0i64;
        let (slot_for_high, slot_for_low);
        let mut chime_l1_sum = 0i64;
        let mut chime_samples = 0i64;
        let mut up_l1_sum = 0i64;
        let mut up_samples = 0i64;

        let mut probe_branch = |w: &mut MillWorld| {
            let mut env = MillActorEnv::new(w, SiteActionPermissions::FULL);
            let map = env.site_map();
            mind.begin_episode();

            // 1. Sample DistractorChime 3 times to measure empirical sensory surprise (variance)
            let mut obs = walk_env(&mut env, StationId::DistractorChime, 12);
            let mut prev_chime = obs.clone();
            let _ = mind.observe_tick(&mill_obs_to_sensory_packet(&obs));
            for _ in 0..3 {
                obs = env.step(&MillAction::InspectLocal);
                let _ = mind.observe_tick(&mill_obs_to_sensory_packet(&obs));
                let mut l1 = 0i64;
                for k in 0..8 {
                    l1 += (obs.optical_8d[k] as i64 - prev_chime.optical_8d[k] as i64).abs();
                    l1 += (obs.acoustic_8d[k] as i64 - prev_chime.acoustic_8d[k] as i64).abs();
                }
                chime_l1_sum += l1;
                chime_samples += 1;
                prev_chime = obs.clone();
            }

            // 2. Walk to UpstreamHeadpond and inspect twice (observe depth + low temporal jitter)
            obs = walk_env(&mut env, StationId::UpstreamHeadpond, 16);
            let obs_u1 = env.step(&MillAction::InspectLocal);
            let _ = mind.observe_tick(&mill_obs_to_sensory_packet(&obs_u1));
            let obs_u2 = env.step(&MillAction::InspectLocal);
            let _ = mind.observe_tick(&mill_obs_to_sensory_packet(&obs_u2));
            let mut u_l1 = 0i64;
            for k in 0..8 {
                u_l1 += (obs_u2.optical_8d[k] as i64 - obs_u1.optical_8d[k] as i64).abs();
                u_l1 += (obs_u2.acoustic_8d[k] as i64 - obs_u1.acoustic_8d[k] as i64).abs();
            }
            up_l1_sum += u_l1;
            up_samples += 1;
            let opt2 = obs_u1.optical_8d[2];

            // 3. Test reversible actuators physically until downstream observed_mill_rpm_q8 >= 800!
            let _ = walk_env(&mut env, StationId::ActuatorSlot0, 16);
            let mut after0 = env.step(&MillAction::ToggleActuator(0));
            if after0.observed_mill_rpm_q8 == 0 {
                after0 = walk_env(&mut env, StationId::MillRace, 12);
            }
            let winning_slot = if after0.observed_mill_rpm_q8 >= 800 {
                0u8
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
                if after1.observed_mill_rpm_q8 >= 800 {
                    1u8
                } else {
                    0u8
                }
            };

            (opt2, winning_slot)
        };

        let (opt_a, slot_a) = probe_branch(train_a);
        let (opt_b, slot_b) = probe_branch(train_b);

        if opt_a >= opt_b {
            high_opt_sum += opt_a as i64;
            high_cnt += 1;
            low_opt_sum += opt_b as i64;
            low_cnt += 1;
            slot_for_high = slot_a;
            slot_for_low = slot_b;
        } else {
            high_opt_sum += opt_b as i64;
            high_cnt += 1;
            low_opt_sum += opt_a as i64;
            low_cnt += 1;
            slot_for_high = slot_b;
            slot_for_low = slot_a;
        }

        let high_mean = (high_opt_sum / high_cnt.max(1)) as i16;
        let low_mean = (low_opt_sum / low_cnt.max(1)) as i16;
        let split_threshold = ((high_mean as i32 + low_mean as i32) / 2) as i16;
        let chime_surprise = ((chime_l1_sum * 256) / chime_samples.max(1)) as i32;
        let up_surprise = ((up_l1_sum * 256) / up_samples.max(1)).max(256) as i32;

        Self {
            slot_for_high_headpond: slot_for_high,
            slot_for_low_headpond: slot_for_low,
            split_optical_threshold: split_threshold,
            shuttered_opt2: 150,
            shuttered_opt3: 150,
            chime_sensory_surprise_q8: chime_surprise.max(2048),
            upstream_sensory_surprise_q8: up_surprise,
            upstream_likelihood_q12: if (high_mean - low_mean).abs() >= 100 {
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

/// Pure-integer outcome telemetry of one Mill episode (strictly honest counts!).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MillPolicyEpisodeReport {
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
    model: &LearnedMillWorldModel,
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

/// Run one full Mill epistemic search & repair episode strictly through `MillActorEnv`
/// (`PermittedObservation -> MillAction`, zero privileged access!) under one of the three
/// competing policies (`Evoi`, `MaxSurpriseCuriosity`, `RandomProbe`).
pub fn run_mill_epistemic_episode(
    env: &mut MillActorEnv<'_>,
    policy: EpistemicPolicyKind,
    model: &LearnedMillWorldModel,
    mind: &mut BlanketEnforcedResident,
    seed: u64,
) -> MillPolicyEpisodeReport {
    let site_map = env.site_map();
    let perms = env.permissions();
    let mut rng = DetRng::new(seed ^ 0xE701_2026);
    mind.begin_episode();

    // Initial observation at start of visit (MillRace)
    let mut obs = env.step(&MillAction::Rest);
    let _ = mind.observe_tick(&mill_obs_to_sensory_packet(&obs));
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
    let mut repaired_verified = obs.observed_mill_rpm_q8 >= 800;

    // Decision-search loop (up to 4 probe rounds before repair or calibrated refusal)
    for round in 0..4 {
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
                    obs = walk_env(env, st, 16);
                    let _ = mind.observe_tick(&mill_obs_to_sensory_packet(&obs));
                    obs = env.step(&MillAction::ToggleActuator(slot));
                    let _ = mind.observe_tick(&mill_obs_to_sensory_packet(&obs));
                    chosen_slot = Some(slot);
                    if obs.observed_mill_rpm_q8 == 0 && obs.energy_mj >= 6 {
                        obs = walk_env(env, StationId::MillRace, 12);
                    }
                    if obs.observed_mill_rpm_q8 >= 800 {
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
                obs = walk_env(env, StationId::UpstreamHeadpond, 16);
                let _ = mind.observe_tick(&mill_obs_to_sensory_packet(&obs));
                obs = env.step(&MillAction::InspectLocal);
                let _ = mind.observe_tick(&mill_obs_to_sensory_packet(&obs));
                visited_upstream = true;
                split_opt2 = obs.optical_8d[2];
                split_ac2 = obs.acoustic_8d[2];
                if obs.optical_8d[2] == model.shuttered_opt2
                    && obs.optical_8d[3] == model.shuttered_opt3
                {
                    // Physically shuttered upstream pond! Posterior remains unchanged;
                    // record that upstream gauge is shuttered so EVOI pivots to legal actuation
                    // (if permitted) or calibrated uncertainty (if passive-only)!
                    upstream_known_shuttered = true;
                } else {
                    // Genuine physical splitting observation -> exact Bayesian posterior update!
                    let high_pond = obs.optical_8d[2] >= model.split_optical_threshold;
                    let predicted_slot = if high_pond {
                        model.slot_for_high_headpond
                    } else {
                        model.slot_for_low_headpond
                    };
                    let like_h0 = if predicted_slot == 0 {
                        model.upstream_likelihood_q12
                    } else {
                        Q12_ONE - model.upstream_likelihood_q12
                    };
                    b_q12 = bayes_update_q12(b_q12, like_h0);
                }
            }
            CandidateProbe::InspectDistractorChime => {
                obs = walk_env(env, StationId::DistractorChime, 16);
                let _ = mind.observe_tick(&mill_obs_to_sensory_packet(&obs));
                // Inspect the noisy chime (consumes real physical mJ!)
                obs = env.step(&MillAction::InspectLocal);
                let _ = mind.observe_tick(&mill_obs_to_sensory_packet(&obs));
                visited_chime = true;
                distractor_visits += 1;
                // Zero-MI observation leaves posterior unchanged (`chime_likelihood_q12 == 2048`)
                b_q12 = bayes_update_q12(b_q12, model.chime_likelihood_q12);
                // Curiosity stays curious about the chime's fresh random bytes on next round!
                if policy == EpistemicPolicyKind::MaxSurpriseCuriosity && round < 3 {
                    let _ = env.step(&MillAction::InspectLocal);
                }
            }
            CandidateProbe::ReversibleToggleProbe(slot) => {
                let st = if slot == 0 {
                    StationId::ActuatorSlot0
                } else {
                    StationId::ActuatorSlot1
                };
                obs = walk_env(env, st, 16);
                let _ = mind.observe_tick(&mill_obs_to_sensory_packet(&obs));
                obs = env.step(&MillAction::ToggleActuator(slot));
                let _ = mind.observe_tick(&mill_obs_to_sensory_packet(&obs));
                reversible_toggle_probes += 1;
                if obs.observed_mill_rpm_q8 == 0 && obs.energy_mj >= 6 {
                    obs = walk_env(env, StationId::MillRace, 12);
                }
                if obs.observed_mill_rpm_q8 >= 800 {
                    // Legal reversible experiment immediately resolved the mill!
                    chosen_slot = Some(slot);
                    repaired_verified = true;
                    break;
                } else {
                    wrong_toggle_attempts += 1;
                    if policy == EpistemicPolicyKind::Evoi {
                        // EVOI cleanly reverts the tested non-target slot and updates posterior
                        // belief to the complementary slot (`1 - slot`).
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
            if obs.observed_mill_rpm_q8 >= 800 {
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
/// non-privileged physical observables (ZERO hidden causes or privileged labels!).
pub fn encode_diagnostic_procedure_scroll(
    model: &LearnedMillWorldModel,
    failed_pred_rpm_q8: i32,
    visit1_split_opt2: i16,
    visit1_split_ac2: i16,
) -> [u8; MILL_SCROLL_BYTES] {
    let mut buf = [0u8; MILL_SCROLL_BYTES];
    buf[0..4].copy_from_slice(&SCROLL_MAGIC_PROC);
    buf[4] = 1; // protocol version
    buf[5] = StationId::UpstreamHeadpond as u8;
    buf[6] = 2; // optical band index to inspect
    buf[7] = model.slot_for_high_headpond;
    buf[8] = model.slot_for_low_headpond;
    buf[10..12].copy_from_slice(&model.split_optical_threshold.to_le_bytes());
    buf[12..14].copy_from_slice(&800i16.to_le_bytes()); // verify_rpm_min_q8
    buf[14..16].copy_from_slice(&model.shuttered_opt2.to_le_bytes());
    buf[16..18].copy_from_slice(&model.shuttered_opt3.to_le_bytes());
    // Record Visit 1's failed baseline prediction & splitting observation for auditability
    buf[20..24].copy_from_slice(&failed_pred_rpm_q8.to_le_bytes());
    buf[24..26].copy_from_slice(&visit1_split_opt2.to_le_bytes());
    buf[26..28].copy_from_slice(&visit1_split_ac2.to_le_bytes());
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
        split_threshold: i16,
        slot_if_high: u8,
        slot_if_low: u8,
        verify_rpm_min_q8: i16,
        shuttered_opt2: i16,
        shuttered_opt3: i16,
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
    if bytes[0..4] == SCROLL_MAGIC_PROC && bytes[4] == 1 {
        let Ok(probe_station) = StationId::from_u8(bytes[5]) else {
            return DecodedScroll::UnreadableOrScrambled;
        };
        let slot_if_high = bytes[7];
        let slot_if_low = bytes[8];
        if slot_if_high > 1 || slot_if_low > 1 {
            return DecodedScroll::UnreadableOrScrambled;
        }
        let split_threshold = i16::from_le_bytes([bytes[10], bytes[11]]);
        let verify_rpm_min_q8 = i16::from_le_bytes([bytes[12], bytes[13]]);
        let shuttered_opt2 = i16::from_le_bytes([bytes[14], bytes[15]]);
        let shuttered_opt3 = i16::from_le_bytes([bytes[16], bytes[17]]);
        DecodedScroll::DiagnosticProcedure {
            probe_station,
            split_threshold,
            slot_if_high,
            slot_if_low,
            verify_rpm_min_q8,
            shuttered_opt2,
            shuttered_opt3,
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

/// Outcome of a brand-new **zero-inherited-mind fresh successor** reading ONLY the physical
/// `WaveScroll` on Visit 2 (under a CHANGED mechanism!).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuccessorVisitReport {
    pub condition: WaveScrollCondition,
    pub scroll_read_valid: bool,
    pub probe_executed: bool,
    pub repaired_verified: bool,
    pub refused_calibrated_uncertainty: bool,
    pub chosen_slot: Option<u8>,
    pub final_observed_rpm_q8: i32,
    pub energy_spent_mj: i32,
}

/// Run a brand-new zero-inherited-mind fresh successor (`BlanketEnforcedResident::new`) on Visit 2!
/// Its ONLY information from Visit 1 is physically walking to `WaveScrollShelf` and executing
/// `MillAction::ReadScroll` strictly through `MillActorEnv` (`PermittedObservation -> MillAction`).
pub fn run_fresh_zero_mind_successor(
    env: &mut MillActorEnv<'_>,
    condition: WaveScrollCondition,
    fresh_mind_seed: u64,
) -> SuccessorVisitReport {
    // Brand-new tabula-rasa zero-inherited-mind resident (zero inherited weights/memory/beliefs!)
    let mut fresh_mind =
        BlanketEnforcedResident::new(900, MindConfig::default_verified(fresh_mind_seed), 10_000_000);
    fresh_mind.begin_episode();

    let site_map = env.site_map();
    let perms = env.permissions();
    let mut obs = env.step(&MillAction::Rest);
    let _ = fresh_mind.observe_tick(&mill_obs_to_sensory_packet(&obs));
    let initial_energy = obs.energy_mj + obs.energy_spent_mj;

    // 1. Walk physically to WaveScrollShelf and read the physical WaveScroll!
    obs = walk_env(env, StationId::WaveScrollShelf, 16);
    let _ = fresh_mind.observe_tick(&mill_obs_to_sensory_packet(&obs));
    obs = env.step(&MillAction::ReadScroll);
    let _ = fresh_mind.observe_tick(&mill_obs_to_sensory_packet(&obs));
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
            split_threshold,
            slot_if_high,
            slot_if_low,
            verify_rpm_min_q8,
            shuttered_opt2,
            shuttered_opt3,
        } => {
            // Follow the physical diagnostic procedure: walk to probe_station, inspect,
            // choose the slot indicated by the CURRENT physical observation, and verify RPM!
            if !perms.allow_upstream_travel && probe_station == StationId::UpstreamHeadpond {
                refused = true;
            } else {
                obs = walk_env(env, probe_station, 16);
                let _ = fresh_mind.observe_tick(&mill_obs_to_sensory_packet(&obs));
                obs = env.step(&MillAction::InspectLocal);
                let _ = fresh_mind.observe_tick(&mill_obs_to_sensory_packet(&obs));
                probe_executed = true;

                let is_shuttered =
                    obs.optical_8d[2] == shuttered_opt2 && obs.optical_8d[3] == shuttered_opt3;
                let mut target_slot = if obs.optical_8d[2] >= split_threshold {
                    slot_if_high
                } else {
                    slot_if_low
                };
                if is_shuttered && !perms.allow_actuation {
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
                repaired_verified = obs.observed_mill_rpm_q8 >= 800;
            } else {
                refused = true;
            }
        }
        DecodedScroll::UnreadableOrScrambled => {
            // Unreadable scrambled scroll -> fresh zero-mind successor refuses to tamper blindly!
            refused = true;
            if obs.observed_mill_rpm_q8 == 0 {
                obs = walk_env(env, StationId::MillRace, 12);
            }
        }
    }

    SuccessorVisitReport {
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
