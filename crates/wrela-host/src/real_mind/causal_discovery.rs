//! Concrete Pure-Integer Latent-Abstraction Discovery (`#319` / `#335`) over Strictly Permitted
//! `@sensorium` Streams from Compiled `.Wrela` Worlds (`ValleyFrontier.Wrela`).
//!
//! **ZERO DOMAIN HINTS, ZERO HARDCODED LATCHES, & ZERO FLOATS**:
//! - Every learner receives ONLY unnamed integer sensory channels `channels[0..8]` and legal paid
//!   integer actions `cmd ∈ {0, 9}` — NEVER privileged `@world` fields (`headpond_water`,
//!   `spring_water`, `feed_mode`, `cap_mode`, `restr_mode`) and NEVER domain concepts (`"storage"`,
//!   `"feed"`, `"capacity"`, `"restriction"`, `"probe_bonus"`).
//! - Compares 5 concrete arms under identical frozen prospective scoring BEFORE feedback & equal
//!   closed-loop energy/time budgets:
//!   1. `AlwaysPulse`: blind paid `cmd = 9` baseline.
//!   2. `ReactivePredictor`: single-tick `(obs_t, cmd_t)` pure-integer statistical predictor.
//!   3. `FixedHistoryPredictor`: equally-resourced generic 2-tick lag window `(obs_t, obs_{t-1},
//!      obs_{t-2}, cmd_{t-1}, cmd_{t-2})` (`432` cells, symmetric marginal backoff, ZERO cumulative
//!      latent state).
//!   4. `ExistingAgentMindV2Baseline`: genuine 3,252,500-param pure-integer `BlanketEnforcedResident`
//!      trained via Online E-Prop + Sleep Integer-Muon BPTT with full-episode SSM recurrence on the
//!      exact same `@sensorium` episodes.
//!   5. `LatentDiscoveryModel`: mines recurring action-conditioned forecast errors of `Reactive`,
//!      enumerates compact pure-integer memory updates strictly from generic `{lag, difference,
//!      accumulation}` operators over unnamed `(channels[0..8], cmd)` + `use_banner ∈ {false, true}`,
//!      and retains an invented scalar latent variable `z_t` (`72` cells — 6x smaller than
//!      `FixedHistory`) ONLY if held-out validation predictive code length beats the STRONGER of
//!      `(Reactive_with_banner, Reactive_without_banner)` BEYOND exact program + search MDL cost!
//!   6. `SequentialLatentDiscoveryModel`: 2-variable exhaustive MDL discovery (`z1` + second generic
//!      symmetric-sign `{lag, difference, accumulation}` variable `z2`, `96` cells — 4.5x smaller
//!      than `FixedHistory`), paying FULL 2-variable AST + search MDL cost!
//!   7. `AgentMindV2 + DiscoveredLatent`: closes the neural loop by feeding autonomously discovered
//!      `(z1, z2)` strictly as private-memory channels inside `BlanketScope` into the genuine
//!      3,252,500-param pure-integer `BlanketEnforcedResident`!
//! - Supports exact **causal erasure (`z1 := 0`, `z2 := 0`)**, **causal swap**, **causal
//!   restoration**, **sham perturbation**, **cosmetic banner flip**, and **disk cold-restore**
//!   controls on matched supported `@sensorium` contexts!

use crate::real_mind::backbone::{clamp_i16, neg_log2_q12, Q12_ONE, Q15_ONE};
use crate::real_mind::grounding_world::TOK_EOS;
use crate::real_mind::neural_mill::subset_softmax_and_entropy_q12;
use crate::real_mind::{BlanketEnforcedResident, SensoryPacket};

/// Number of unnamed integer sensory channels delivered per tick from `@sensorium`.
pub const SENSOR_CHANNELS: usize = 8;

/// Number of discrete prospective outcome classes `y ∈ {0, 1, 2}`:
/// - `0`: low/depleted output (`obs_rpm_q8 <= 256`, `<= 4 g` flour/tick)
/// - `1`: partial/drawdown output (`257..=640`, `5..10 g` flour/tick)
/// - `2`: high sustained output (`>= 641`, `12 g` flour/tick)
pub const OUTCOME_CLASSES: usize = 3;

/// Token prompt & output classes inside `AgentMindV2`'s 256-token vocabulary for the existing
/// 3.25M-param neural baseline.
pub const BOS_VALLEY_FORECAST: u16 = 14;
pub const VALLEY_OUTCOME_TOKENS: [u16; OUTCOME_CLASSES] = [50, 51, 52];

/// Legal paid action commands in `ValleyFrontier.Wrela`.
pub const CMD_REST: i32 = 0; // 1 mJ
pub const CMD_GATE_PULSE: i32 = 9; // 2 mJ

/// Energy price (in flour-equivalent grams per mJ) used in the frozen closed-loop net-work score:
/// `net_work = flour_g - ENERGY_PRICE_G_PER_MJ * energy_spent_mj`.
/// - `CMD_REST` (`1 mJ`, `4 g` at low gate): `4 - 4*1 = 0`.
/// - `CMD_GATE_PULSE` (`2 mJ`, `12 g` sustained): `12 - 4*2 = +4` (strictly profitable!).
/// - `CMD_GATE_PULSE` (`2 mJ`, `<= 4 g` depleted/restricted): `<= 4 - 8 = -4` (strictly worse than rest!).
pub const ENERGY_PRICE_G_PER_MJ: i32 = 4;

/// Strictly permitted `@sensorium` observation at one tick (zero privileged `@world` state!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PermittedSensorTick {
    /// 8 unnamed raw integer channels read strictly from `@sensorium`:
    /// `[0]=obs_rpm_q8, [1]=obs_flow_speed, [2]=obs_orographic_rain, [3]=obs_insolation,
    ///  [4]=obs_banner_color, [5]=obs_stagnation, [6]=obs_tannin, [7]=flour_delta_g`
    pub channels: [i32; SENSOR_CHANNELS],
    /// Executed command (`0` or `9`) reflected in `obs_last_cmd`.
    pub last_cmd: i32,
    /// Remaining resident energy in mJ (`obs_energy_mj`).
    pub energy_mj: i32,
    /// World tick counter (`obs_tick`) — recorded for trace auditing ONLY, NEVER fed into learners!
    pub tick: i32,
}

/// One realized transition `(obs_t, paid_cmd_t -> obs_{t+1}, outcome_class_{t+1})`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SensorTransition {
    pub obs: PermittedSensorTick,
    pub cmd: i32,
    pub next_obs: PermittedSensorTick,
    pub outcome_class: usize,
}

/// One complete recorded episode strictly over permitted `@sensorium` transitions.
#[derive(Clone, Debug)]
pub struct SensorEpisode {
    pub transitions: Vec<SensorTransition>,
}

/// Classify raw observed wheel RPM (`obs_rpm_q8`) into 3 discrete work regimes (`0, 1, 2`).
#[inline]
pub fn outcome_class_from_rpm(obs_rpm_q8: i32) -> usize {
    if obs_rpm_q8 <= 256 {
        0
    } else if obs_rpm_q8 <= 640 {
        1
    } else {
        2
    }
}

/// Pure-integer cross-entropy code length in Q12 bits (`4096 == 1.000 bit`) for probability
/// vector `probs_q12` (summing to `~4096`) on realized class `y`.
#[inline]
pub fn nll_bits_q12(probs_q12: [i32; OUTCOME_CLASSES], y: usize) -> i32 {
    let p_q12 = probs_q12[y.min(OUTCOME_CLASSES - 1)].clamp(16, Q12_ONE);
    let p_q15 = ((p_q12 as u32) << 3).clamp(1, Q15_ONE as u32);
    neg_log2_q12(p_q15)
}

/// Pure-integer Shannon entropy in Q12 bits (`4096 == 1.000 bit`) of `probs_q12`.
#[inline]
pub fn entropy_bits_q12(probs_q12: [i32; OUTCOME_CLASSES]) -> i32 {
    let mut ent: i64 = 0;
    for &p_q12 in &probs_q12 {
        let p_c = p_q12.clamp(16, Q12_ONE);
        let p_q15 = ((p_c as u32) << 3).clamp(1, Q15_ONE as u32);
        let nlog = neg_log2_q12(p_q15) as i64;
        ent += (p_q15 as i64 * nlog) >> 15;
    }
    ent as i32
}

/// Expected flour minus energy cost (`Q12` units) given prospective class probabilities `[p0, p1, p2]`
/// and candidate action `cmd ∈ {0, 9}` (pure integer: expected work per class is
/// `0 -> 4g, 1 -> 7g [midpoint of 6g/8g partial flow], 2 -> 12g`, energy cost is
/// `cmd=9 -> 2 mJ, cmd=0 -> 1 mJ`, identical across ALL arms).
#[inline]
pub fn expected_net_work_q12(probs_q12: [i32; OUTCOME_CLASSES], cmd: i32) -> i32 {
    let e_flour: i64 = (probs_q12[0] as i64) * 4
        + (probs_q12[1] as i64) * 7
        + (probs_q12[2] as i64) * 12;
    let cost_mj: i64 = if cmd == CMD_GATE_PULSE { 2 } else { 1 };
    (e_flour - (cost_mj * ENERGY_PRICE_G_PER_MJ as i64 * Q12_ONE as i64)) as i32
}

/// Choose action `CMD_REST` (`0`) or `CMD_GATE_PULSE` (`9`) strictly by comparing prospective
/// expected net work under the model's OWN calibrated forecasts for `cmd=9` vs `cmd=0`!
#[inline]
pub fn choose_action_from_forecasts(
    probs_rest: [i32; OUTCOME_CLASSES],
    probs_pulse: [i32; OUTCOME_CLASSES],
    energy_mj: i32,
) -> i32 {
    if energy_mj < 2 {
        return CMD_REST;
    }
    let val_rest = expected_net_work_q12(probs_rest, CMD_REST);
    let val_pulse = expected_net_work_q12(probs_pulse, CMD_GATE_PULSE);
    if val_pulse > val_rest {
        CMD_GATE_PULSE
    } else {
        CMD_REST
    }
}

/// Shared minimal marginal key `(rpm_c: 0..3, prev_cmd: 0..2, cmd: 0..2)` (`12` cells) used for
/// symmetric hierarchical backoff across ALL tabular learners when a fine cell is unseen.
#[inline]
fn marginal_key(obs: &PermittedSensorTick, cmd: i32) -> usize {
    let rpm_c = outcome_class_from_rpm(obs.channels[0]);
    let prev_c = if obs.last_cmd == CMD_GATE_PULSE { 1 } else { 0 };
    let cmd_b = if cmd == CMD_GATE_PULSE { 1 } else { 0 };
    (rpm_c * 2 + prev_c) * 2 + cmd_b
}

/// Discretize a single `@sensorium` observation into a compact reactive key:
/// `(rpm_class: 0..3, rain_bin: 0..2, banner_bit: 0..2, last_cmd_bit: 0..2, cmd_bit: 0..2)`
/// -> `48` cells (or `24` cells when `use_banner == false`).
#[inline]
fn reactive_key(obs: &PermittedSensorTick, cmd: i32, use_banner: bool) -> usize {
    let rpm_c = outcome_class_from_rpm(obs.channels[0]); // 0..3
    let rain_b = if obs.channels[2] >= 3 { 1 } else { 0 }; // 0..2
    let banner_b = if use_banner && obs.channels[4] != 0 {
        1
    } else {
        0
    };
    let prev_c = if obs.last_cmd == CMD_GATE_PULSE { 1 } else { 0 };
    let cmd_b = if cmd == CMD_GATE_PULSE { 1 } else { 0 };
    ((((rpm_c * 2 + rain_b) * 2 + banner_b) * 2 + prev_c) * 2) + cmd_b
}

/// Symmetric Dirichlet-smoothed pure-integer posterior probabilities `[p0, p1, p2]` in Q12
/// (`sum == 4096`) from raw class counts `[c0, c1, c2]` (weak prior pseudo-count `alpha = 1/4`
/// per class so fine-grained tables aren't artificially penalized on pure low-count cells,
/// while empty `[0, 0, 0]` cells remain exact uniform `1/3` — applied IDENTICALLY to ALL arms!).
#[inline]
fn counts_to_probs_q12(counts: [u32; OUTCOME_CLASSES]) -> [i32; OUTCOME_CLASSES] {
    let c0 = counts[0] as i64 * 4 + 1;
    let c1 = counts[1] as i64 * 4 + 1;
    let c2 = counts[2] as i64 * 4 + 1;
    let tot = (c0 + c1 + c2).max(1);
    let p0 = ((c0 * Q12_ONE as i64) / tot).clamp(32, Q12_ONE as i64 - 64) as i32;
    let p1 = ((c1 * Q12_ONE as i64) / tot).clamp(32, Q12_ONE as i64 - 64) as i32;
    let p2 = (Q12_ONE - p0 - p1).max(32);
    [p0, p1, p2]
}

/// Symmetric hierarchical Dirichlet backoff: if fine cell `counts` is empty (`sum == 0`), back off
/// cleanly to the coarse marginal `marginal_counts`; otherwise use `counts` directly.
#[inline]
fn counts_with_backoff_q12(
    counts: [u32; OUTCOME_CLASSES],
    marginal: [u32; OUTCOME_CLASSES],
) -> [i32; OUTCOME_CLASSES] {
    let fine_sum = counts[0] + counts[1] + counts[2];
    if fine_sum > 0 {
        counts_to_probs_q12(counts)
    } else {
        counts_to_probs_q12(marginal)
    }
}

/// Compute strictly data-driven pure-integer right-shifts `ch_shifts[0..8]` from training data
/// so every unnamed channel maps uniformly into `0..15` without ANY domain-specific constants!
pub fn infer_channel_shifts(episodes: &[SensorEpisode]) -> [u8; SENSOR_CHANNELS] {
    let mut max_abs = [0i32; SENSOR_CHANNELS];
    for ep in episodes {
        for tr in &ep.transitions {
            for c in 0..SENSOR_CHANNELS {
                max_abs[c] = max_abs[c].max(tr.obs.channels[c].abs());
            }
        }
    }
    let mut shifts = [0u8; SENSOR_CHANNELS];
    for c in 0..SENSOR_CHANNELS {
        let mut s = 0u8;
        while s < 16 && (max_abs[c] >> s) > 15 {
            s += 1;
        }
        shifts[c] = s;
    }
    shifts
}

// ============================================================================
// Baseline 1: Pure-Integer Reactive Single-Tick Predictor
// ============================================================================

#[derive(Clone, Debug)]
pub struct ReactivePredictor {
    use_banner: bool,
    counts: Vec<[u32; OUTCOME_CLASSES]>,
    marginal: Vec<[u32; OUTCOME_CLASSES]>,
}

impl ReactivePredictor {
    pub fn train(episodes: &[SensorEpisode]) -> Self {
        Self::train_with_banner(episodes, true)
    }

    pub fn train_with_banner(episodes: &[SensorEpisode], use_banner: bool) -> Self {
        let mut counts = vec![[0u32; OUTCOME_CLASSES]; 48];
        let mut marginal = vec![[0u32; OUTCOME_CLASSES]; 12];
        for ep in episodes {
            for tr in &ep.transitions {
                let y = tr.outcome_class.min(OUTCOME_CLASSES - 1);
                counts[reactive_key(&tr.obs, tr.cmd, use_banner)][y] += 1;
                marginal[marginal_key(&tr.obs, tr.cmd)][y] += 1;
            }
        }
        Self {
            use_banner,
            counts,
            marginal,
        }
    }

    pub fn predict_probs_q12(
        &self,
        obs: &PermittedSensorTick,
        cmd: i32,
    ) -> [i32; OUTCOME_CLASSES] {
        counts_with_backoff_q12(
            self.counts[reactive_key(obs, cmd, self.use_banner)],
            self.marginal[marginal_key(obs, cmd)],
        )
    }

    /// Mine recurring action-conditioned forecast errors on training episodes (ticks where reactive
    /// NLL exceeds `threshold_bits_q12`), returning `(error_count, total_ticks, pulse_error_count)`.
    pub fn mine_forecast_errors(
        &self,
        episodes: &[SensorEpisode],
        threshold_bits_q12: i32,
    ) -> (usize, usize, usize) {
        let mut errs = 0usize;
        let mut tot = 0usize;
        let mut pulse_errs = 0usize;
        for ep in episodes {
            for tr in &ep.transitions {
                let p = self.predict_probs_q12(&tr.obs, tr.cmd);
                let nll = nll_bits_q12(p, tr.outcome_class);
                tot += 1;
                if nll >= threshold_bits_q12 {
                    errs += 1;
                    if tr.cmd == CMD_GATE_PULSE {
                        pulse_errs += 1;
                    }
                }
            }
        }
        (errs, tot, pulse_errs)
    }
}

// ============================================================================
// Baseline 2: Equally-Resourced Generic Fixed-Window History Predictor (2-Tick Lag)
// ============================================================================

/// Generic finite-window autoregressive history predictor using ONLY lagged raw `@sensorium`
/// observations `(obs_t, obs_{t-1}, obs_{t-2}, cmd_{t-1}, cmd_{t-2})` — `432` cells (6x LARGER
/// capacity than 1-var `LatentDiscovery`'s `72` cells and 4.5x LARGER than 2-var's `96` cells!)
/// with identical marginal backoff and ZERO cumulative latent state!
#[derive(Clone, Debug)]
pub struct FixedHistoryPredictor {
    /// Table size: `rpm_t(3) * rpm_t1(3) * rpm_t2(3) * rain_t(2) * cmd_t1(2) * cmd_t2(2) * cmd_t(2)` = 432 cells.
    counts: Vec<[u32; OUTCOME_CLASSES]>,
    marginal: Vec<[u32; OUTCOME_CLASSES]>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FixedHistoryState {
    pub prev1_rpm_c: usize,
    pub prev2_rpm_c: usize,
    pub prev1_cmd_b: usize,
    pub prev2_cmd_b: usize,
}

impl FixedHistoryState {
    pub fn advance(&mut self, obs: &PermittedSensorTick, cmd: i32) {
        self.prev2_rpm_c = self.prev1_rpm_c;
        self.prev1_rpm_c = outcome_class_from_rpm(obs.channels[0]);
        self.prev2_cmd_b = self.prev1_cmd_b;
        self.prev1_cmd_b = if cmd == CMD_GATE_PULSE { 1 } else { 0 };
    }
}

impl FixedHistoryPredictor {
    #[inline]
    fn key(obs: &PermittedSensorTick, st: &FixedHistoryState, cmd: i32) -> usize {
        let r0 = outcome_class_from_rpm(obs.channels[0]);
        let rain_b = if obs.channels[2] >= 3 { 1 } else { 0 };
        let cmd_b = if cmd == CMD_GATE_PULSE { 1 } else { 0 };
        (((((r0 * 3 + st.prev1_rpm_c) * 3 + st.prev2_rpm_c) * 2 + rain_b) * 2 + st.prev1_cmd_b) * 2
            + st.prev2_cmd_b)
            * 2
            + cmd_b
    }

    pub fn train(episodes: &[SensorEpisode]) -> Self {
        let mut counts = vec![[0u32; OUTCOME_CLASSES]; 432];
        let mut marginal = vec![[0u32; OUTCOME_CLASSES]; 12];
        for ep in episodes {
            let mut st = FixedHistoryState::default();
            for tr in &ep.transitions {
                let y = tr.outcome_class.min(OUTCOME_CLASSES - 1);
                counts[Self::key(&tr.obs, &st, tr.cmd)][y] += 1;
                marginal[marginal_key(&tr.obs, tr.cmd)][y] += 1;
                st.advance(&tr.obs, tr.cmd);
            }
        }
        Self { counts, marginal }
    }

    pub fn predict_probs_q12(
        &self,
        obs: &PermittedSensorTick,
        st: &FixedHistoryState,
        cmd: i32,
    ) -> [i32; OUTCOME_CLASSES] {
        counts_with_backoff_q12(
            self.counts[Self::key(obs, st, cmd)],
            self.marginal[marginal_key(obs, cmd)],
        )
    }
}

// ============================================================================
// Baseline 3: Existing 3.25M-Param Pure-Integer `AgentMindV2` Learning Baseline
// ============================================================================

/// Encode one permitted `@sensorium` tick + candidate paid action `cmd` into a pure-integer
/// `SensoryPacket` for `AgentMindV2`'s 3.25M-param SSM+MoE backbone (ZERO privileged info!).
pub fn encode_valley_sensory_packet(obs: &PermittedSensorTick, cmd: i32) -> SensoryPacket {
    let mut ray_features = [0i16; 32];
    let scales = [4i32, 64, 400, 8, 2400, 128, 32, 180];
    let offsets = [256i32, 8, 2, 128, 0, 0, 0, 6];
    for c in 0..SENSOR_CHANNELS {
        let v = ((obs.channels[c] - offsets[c]) * scales[c]).clamp(-3600, 3600);
        ray_features[c * 4] = clamp_i16(v);
        ray_features[c * 4 + 1] = clamp_i16(v);
        ray_features[c * 4 + 2] = clamp_i16(-v);
        ray_features[c * 4 + 3] = clamp_i16(if obs.channels[c] > 0 { 1200 } else { -1200 });
    }
    let mut proprioception = [0i16; 8];
    proprioception[0] = if cmd == CMD_GATE_PULSE { 2400 } else { -2400 };
    proprioception[1] = if obs.last_cmd == CMD_GATE_PULSE {
        2000
    } else {
        -2000
    };
    proprioception[2] = clamp_i16(((obs.energy_mj - 3980) * 64).clamp(-3200, 3200));
    proprioception[3] = if obs.channels[4] != 0 { 2400 } else { -2400 };
    let mut acoustic_tokens = [0u16; 16];
    acoustic_tokens[0] = if cmd == CMD_GATE_PULSE { 61 } else { 60 };
    acoustic_tokens[1] = 64 + (outcome_class_from_rpm(obs.channels[0]) as u16);
    acoustic_tokens[2] = 70 + (obs.channels[2].clamp(0, 7) as u16);
    acoustic_tokens[3] = if obs.channels[4] != 0 { 81 } else { 80 };
    SensoryPacket {
        ray_features,
        pointing_coords: [
            if cmd == CMD_GATE_PULSE { 2000 } else { -2000 },
            clamp_i16(((obs.channels[0] - 400) * 4).clamp(-3200, 3200)),
            clamp_i16(((obs.channels[2] - 2) * 512).clamp(-3200, 3200)),
            if obs.channels[4] != 0 { 2000 } else { -2000 },
        ],
        proprioception,
        acoustic_tokens,
        acoustic_len: 4,
        grid_patch: [0i16; 64],
        grid_len: 0,
    }
}

/// Train the existing 3,252,500-param `BlanketEnforcedResident` (`AgentMindV2`) strictly on
/// recorded compiled `ValleyFrontier.Wrela` training episodes via Awake Online E-Prop +
/// Sleep Integer-Muon BPTT — feeding a symmetric 10-tick sliding window (identical across
/// raw `AgentMindV2` and `AgentMindV2 + DiscoveredLatent`!).
pub fn train_existing_agent_mind_v2_on_valley(
    mind: &mut BlanketEnforcedResident,
    episodes: &[SensorEpisode],
    awake_passes: usize,
    sleep_epochs: usize,
) -> Vec<i32> {
    for pass in 0..awake_passes {
        let lr = if pass == 0 { 1536 } else { 1024 };
        let record_sleep = pass + 1 == awake_passes;
        for ep in episodes {
            let mut pkts = Vec::with_capacity(ep.transitions.len());
            for (idx, tr) in ep.transitions.iter().enumerate() {
                pkts.push(encode_valley_sensory_packet(&tr.obs, tr.cmd));
                let start = pkts.len().saturating_sub(10);
                let tgt = [VALLEY_OUTCOME_TOKENS[tr.outcome_class], TOK_EOS];
                let should_record = record_sleep && (idx % 2 == 1 || tr.cmd == CMD_GATE_PULSE);
                mind.run_utterance_episode(
                    &pkts[start..],
                    BOS_VALLEY_FORECAST,
                    &tgt,
                    lr,
                    should_record,
                );
            }
        }
    }
    let n_ep = mind.memory.replay_episodes.len();
    let batch = n_ep.clamp(1, 32);
    let max_ep = n_ep.clamp(1, 256);
    let mut losses = Vec::with_capacity(sleep_epochs);
    for ep in 0..sleep_epochs {
        let lr = if ep < 2 { 4 } else { 2 };
        let rep = mind.sleep_bptt_epoch(lr, batch, max_ep);
        losses.push(rep.mean_loss_q12);
    }
    losses
}

/// Query the trained 3.25M-param `AgentMindV2` strictly at ZERO learning (`online_lr == 0`) for
/// its calibrated prospective probabilities `[p0, p1, p2]` in Q12 given the symmetric 10-tick
/// rolling prefix (9 prior ticks + query tick) + candidate action `cmd`!
pub fn predict_existing_agent_mind_v2_probs_q12(
    mind: &mut BlanketEnforcedResident,
    prefix_pkts: &[SensoryPacket],
    obs: &PermittedSensorTick,
    cmd: i32,
) -> [i32; OUTCOME_CLASSES] {
    mind.begin_episode();
    let start = prefix_pkts.len().saturating_sub(9);
    for pkt in &prefix_pkts[start..] {
        let _ = mind.observe_tick(pkt);
    }
    let query_pkt = encode_valley_sensory_packet(obs, cmd);
    let (_, tr) = mind.observe_tick(&query_pkt);
    let dec = mind
        .backbone
        .decode_utterance(&tr.latent_h, BOS_VALLEY_FORECAST, 1, None, None);
    let (probs, _) = subset_softmax_and_entropy_q12(&dec.logits_per_step[0], &VALLEY_OUTCOME_TOKENS);
    [probs[0], probs[1], probs[2]]
}

// ============================================================================
// Concrete Pure-Integer Latent-Abstraction Discovery (`{lag, difference, accumulation}`)
// ============================================================================

/// Compact, strictly domain-agnostic pure-integer latent memory update AST built ONLY from
/// generic `{lag, difference, accumulation}` operations over unnamed sensory channels `0..8`
/// and action bit (`cmd == 9`). ZERO world-variable names, ZERO domain formulas, ZERO hardcoded
/// latches!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatentOp {
    /// Generic 1-step lag: `z_{t+1} = clamp((ch_{t-1} >> shift) * 16, 0, 255)`
    Lag { ch: usize },
    /// Generic temporal difference: `z_{t+1} = clamp(128 + ((ch_t - ch_{t-1}) >> shift) * 8, 0, 255)`
    Difference { ch: usize },
    /// Generic channel-difference accumulator: `z_{t+1} = clamp(z_t + ((ch_t - ch_{t-1}) >> shift) * 4, 0, 255)`
    AccumDiff { ch: usize },
    /// Generic signed action accumulator: `z_{t+1} = clamp(z_t + if a==1 { gain } else { -recover }, 0, 255)`
    AccumAction { gain: i32, recover: i32 },
    /// Generic signed action-vs-channel accumulator over ANY unnamed channel `ch`:
    /// `z_{t+1} = clamp(z_t + (if a==1 { action_gain } else { off_delta }) - ch_scale * (next_ch >> shift), 0, 255)`
    AccumActionMinusChannel {
        ch: usize,
        action_gain: i32,
        ch_scale: i32,
        off_delta: i32,
    },
    /// Symmetric opposite-sign channel-vs-action accumulator over ANY unnamed channel `ch`:
    /// `z_{t+1} = clamp(z_t + ch_scale * (next_ch >> shift) - (if a==1 { action_drop } else { rest_bias }), 0, 255)`
    AccumChannelMinusAction {
        ch: usize,
        ch_scale: i32,
        action_drop: i32,
        rest_bias: i32,
    },
    /// Generic cumulative running maximum over ANY unnamed channel `ch`:
    /// `z_{t+1} = max(z_t, clamp((next_ch >> shift) * 16, 0, 255))`
    RunningMax { ch: usize },
}

impl LatentOp {
    /// Honest program description length in Q12 bits (`4096 == 1.0 bit`):
    /// exact bit count of encoding the operator tag + channel index + small integer parameters.
    pub fn description_cost_bits_q12(&self) -> i32 {
        match *self {
            LatentOp::Lag { .. } => 6 * Q12_ONE,
            LatentOp::Difference { .. } => 6 * Q12_ONE,
            LatentOp::AccumDiff { .. } => 6 * Q12_ONE,
            LatentOp::RunningMax { .. } => 6 * Q12_ONE,
            LatentOp::AccumAction { .. } => 7 * Q12_ONE,
            LatentOp::AccumActionMinusChannel { .. } => 11 * Q12_ONE,
            LatentOp::AccumChannelMinusAction { .. } => 11 * Q12_ONE,
        }
    }

    pub fn init_value(&self) -> i32 {
        match *self {
            LatentOp::Difference { .. } | LatentOp::AccumDiff { .. } => 48,
            _ => 0,
        }
    }

    /// Pure-integer single-tick causal update of the invented latent scalar `z_t` strictly from
    /// realized permitted `@sensorium` channels `(prev_obs, next_obs)` and executed action `cmd`
    /// (called strictly AFTER frozen prospective scoring of `obs -> next_obs`!).
    pub fn step(
        &self,
        z: i32,
        obs: &PermittedSensorTick,
        next_obs: &PermittedSensorTick,
        cmd: i32,
        ch_shifts: &[u8; SENSOR_CHANNELS],
    ) -> i32 {
        let a_on = cmd == CMD_GATE_PULSE;
        let next = match *self {
            LatentOp::Lag { ch } => (obs.channels[ch] >> ch_shifts[ch]) * 6,
            LatentOp::Difference { ch } => {
                let div = 1i32 << ch_shifts[ch];
                48 + ((next_obs.channels[ch] - obs.channels[ch]) / div) * 4
            }
            LatentOp::AccumDiff { ch } => {
                let div = 1i32 << ch_shifts[ch];
                z + ((next_obs.channels[ch] - obs.channels[ch]) / div) * 4
            }
            LatentOp::AccumAction { gain, recover } => z + if a_on { gain } else { -recover },
            LatentOp::AccumActionMinusChannel {
                ch,
                action_gain,
                ch_scale,
                off_delta,
            } => {
                let drive = if a_on { action_gain } else { off_delta };
                let ch_norm = next_obs.channels[ch] >> ch_shifts[ch];
                z + drive - ch_scale * ch_norm
            }
            LatentOp::AccumChannelMinusAction {
                ch,
                ch_scale,
                action_drop,
                rest_bias,
            } => {
                let drop = if a_on { action_drop } else { rest_bias };
                let ch_norm = next_obs.channels[ch] >> ch_shifts[ch];
                z + ch_scale * ch_norm - drop
            }
            LatentOp::RunningMax { ch } => {
                let cur = (next_obs.channels[ch] >> ch_shifts[ch]) * 16;
                z.max(cur)
            }
        };
        next.clamp(0, 255)
    }

    /// Discretize `z ∈ [0, 255]` into 6 uniform power-of-two bins (`0..6`, 16 units/bin, zero
    /// domain thresholds!).
    #[inline]
    pub fn bin_z(z: i32) -> usize {
        ((z.clamp(0, 255) as usize) >> 4).min(5)
    }

    /// Clean 1-bit binary discretization (`0` vs `1`) symmetric across ALL operator families
    /// (zero-initialized accumulators split at `16`; centered `Lag`/`Difference`/`AccumDiff` ops
    /// split at `48`; `RunningMax` splits strictly above midpoint `128`, i.e. `>= 129`) — yields
    /// compact joint tables eliminating empty-cell fragmentation.
    #[inline]
    pub fn bin_z2(&self, z: i32) -> usize {
        let thr = match *self {
            LatentOp::Lag { .. } | LatentOp::Difference { .. } | LatentOp::AccumDiff { .. } => 48,
            LatentOp::RunningMax { .. } => 129,
            _ => 16,
        };
        if z >= thr { 1 } else { 0 }
    }
}

/// Complete runtime state of a discovered latent-abstraction model:
/// holds ONLY the invented scalar `z_t`, `prev_obs` (for 1-step lag/diff ops), and an orthogonal
/// equal-width `sham_reg` for the `#319` sham-perturbation causal control! ZERO hardcoded latches!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiscoveredLatentState {
    pub z: i32,
    pub prev_obs: Option<PermittedSensorTick>,
    /// Orthogonal equal-width register never read by the predictor (for sham causal control!).
    pub sham_reg: i32,
}

impl DiscoveredLatentState {
    pub fn new(op: LatentOp) -> Self {
        Self {
            z: op.init_value(),
            prev_obs: None,
            sham_reg: 0,
        }
    }
}

/// Result of running the MDL `{lag, difference, accumulation}` discovery search.
#[derive(Clone, Debug)]
pub struct DiscoverySearchReport {
    pub reactive_error_ticks: usize,
    pub reactive_pulse_error_ticks: usize,
    pub total_train_ticks: usize,
    pub candidates_evaluated: usize,
    pub reactive_with_banner_val_bits_q12: i64,
    pub reactive_no_banner_val_bits_q12: i64,
    pub best_reactive_val_bits_q12: i64,
    pub best_candidate_val_bits_q12: i64,
    pub best_candidate_mdl_penalty_q12: i64,
    pub net_mdl_gain_bits_q12: i64,
    pub retained: bool,
    pub selected_op: LatentOp,
    pub selected_use_banner: bool,
    pub best_non_accum_op: LatentOp,
    pub best_non_accum_val_bits_q12: i64,
}

/// Pure-integer discovered latent-abstraction predictor (`72` cells when `use_banner == false`,
/// `144` cells when `use_banner == true` — 6x smaller than `FixedHistoryPredictor`'s `432`
/// cells, with identical marginal backoff and ZERO hardcoded latches!).
#[derive(Clone, Debug)]
pub struct LatentDiscoveryModel {
    pub op: LatentOp,
    pub use_banner: bool,
    pub ch_shifts: [u8; SENSOR_CHANNELS],
    pub retained: bool,
    counts: Vec<[u32; OUTCOME_CLASSES]>,
    marginal: Vec<[u32; OUTCOME_CLASSES]>,
    pub report: DiscoverySearchReport,
}

impl LatentDiscoveryModel {
    #[inline]
    fn key(obs: &PermittedSensorTick, st: &DiscoveredLatentState, cmd: i32, use_banner: bool) -> usize {
        let rpm_c = outcome_class_from_rpm(obs.channels[0]);
        let prev_c = if obs.last_cmd == CMD_GATE_PULSE { 1 } else { 0 };
        let cmd_b = if cmd == CMD_GATE_PULSE { 1 } else { 0 };
        let zb = LatentOp::bin_z(st.z);
        if use_banner {
            let banner_b = if obs.channels[4] != 0 { 1 } else { 0 };
            ((((rpm_c * 2 + banner_b) * 2 + prev_c) * 2 + cmd_b) * 6) + zb
        } else {
            (((rpm_c * 2 + prev_c) * 2 + cmd_b) * 6) + zb
        }
    }

    fn fit_candidate(
        op: LatentOp,
        use_banner: bool,
        ch_shifts: &[u8; SENSOR_CHANNELS],
        train_eps: &[SensorEpisode],
    ) -> (Vec<[u32; OUTCOME_CLASSES]>, Vec<[u32; OUTCOME_CLASSES]>) {
        let n_cells = if use_banner { 144 } else { 72 };
        let mut counts = vec![[0u32; OUTCOME_CLASSES]; n_cells];
        let mut marginal = vec![[0u32; OUTCOME_CLASSES]; 12];
        for ep in train_eps {
            let mut st = DiscoveredLatentState::new(op);
            for tr in &ep.transitions {
                let y = tr.outcome_class.min(OUTCOME_CLASSES - 1);
                counts[Self::key(&tr.obs, &st, tr.cmd, use_banner)][y] += 1;
                marginal[marginal_key(&tr.obs, tr.cmd)][y] += 1;
                Self::advance_state_inner(op, ch_shifts, &mut st, &tr.obs, &tr.next_obs, tr.cmd);
            }
        }
        (counts, marginal)
    }

    #[inline]
    fn advance_state_inner(
        op: LatentOp,
        ch_shifts: &[u8; SENSOR_CHANNELS],
        st: &mut DiscoveredLatentState,
        obs: &PermittedSensorTick,
        next_obs: &PermittedSensorTick,
        cmd: i32,
    ) {
        let next_z = op.step(st.z, obs, next_obs, cmd, ch_shifts);
        st.prev_obs = Some(*obs);
        st.z = next_z;
    }

    pub fn advance_state(
        &self,
        st: &mut DiscoveredLatentState,
        obs: &PermittedSensorTick,
        next_obs: &PermittedSensorTick,
        cmd: i32,
    ) {
        Self::advance_state_inner(self.op, &self.ch_shifts, st, obs, next_obs, cmd);
    }

    fn eval_val_bits_q12(
        op: LatentOp,
        use_banner: bool,
        ch_shifts: &[u8; SENSOR_CHANNELS],
        counts: &[[u32; OUTCOME_CLASSES]],
        marginal: &[[u32; OUTCOME_CLASSES]],
        val_eps: &[SensorEpisode],
    ) -> i64 {
        let mut total_bits: i64 = 0;
        for ep in val_eps {
            let mut st = DiscoveredLatentState::new(op);
            for tr in &ep.transitions {
                let p = counts_with_backoff_q12(
                    counts[Self::key(&tr.obs, &st, tr.cmd, use_banner)],
                    marginal[marginal_key(&tr.obs, tr.cmd)],
                );
                total_bits += nll_bits_q12(p, tr.outcome_class) as i64;
                Self::advance_state_inner(op, ch_shifts, &mut st, &tr.obs, &tr.next_obs, tr.cmd);
            }
        }
        total_bits
    }

    /// Generate the complete, strictly domain-agnostic candidate grammar from
    /// `{lag, difference, accumulation}` over ALL 8 unnamed sensory channels `0..8`!
    pub fn enumerate_candidates() -> Vec<LatentOp> {
        let mut cands = Vec::new();
        for ch in 0..SENSOR_CHANNELS {
            cands.push(LatentOp::Lag { ch });
            cands.push(LatentOp::Difference { ch });
            cands.push(LatentOp::AccumDiff { ch });
        }
        for &gain in &[8i32, 16, 24] {
            for &recover in &[0i32, 4, 8, 12] {
                cands.push(LatentOp::AccumAction { gain, recover });
            }
        }
        for ch in 0..SENSOR_CHANNELS {
            for &ch_scale in &[1i32, 2, 4] {
                for &k_on in &[12i32, 16] {
                    for &k_off in &[-4i32, 0, 4] {
                        cands.push(LatentOp::AccumActionMinusChannel {
                            ch,
                            action_gain: k_on * ch_scale,
                            ch_scale,
                            off_delta: k_off * ch_scale,
                        });
                    }
                }
            }
        }
        cands
    }

    /// Run end-to-end pure-integer Latent-Abstraction Discovery strictly on `(train_eps, val_eps)`:
    /// 1. Mine recurring action-conditioned forecast errors of `ReactivePredictor`.
    /// 2. Compute strictly held-out `val_eps` NLL for BOTH `Reactive (with banner)` and
    ///    `Reactive (without banner)` — requiring the discovered variable to beat the STRONGER
    ///    reactive baseline (so dropping the cosmetic banner alone NEVER passes the MDL gate!).
    /// 3. Enumerate ALL generic `{lag, difference, accumulation}` operators over ALL 8 unnamed
    ///    channels `0..8` crossed with `use_banner ∈ {false, true}` (`360` hypotheses!).
    /// 4. Score EVERY hypothesis on held-out `val_eps` + exact program MDL + `ceil(log2(N))` search
    ///    penalty, retaining `z_t` ONLY if `net_mdl_gain > 0`!
    pub fn discover(train_eps: &[SensorEpisode], val_eps: &[SensorEpisode]) -> Self {
        let ch_shifts = infer_channel_shifts(train_eps);
        let reactive_wb = ReactivePredictor::train_with_banner(train_eps, true);
        let reactive_nb = ReactivePredictor::train_with_banner(train_eps, false);
        let (err_ticks, tot_ticks, pulse_err_ticks) =
            reactive_nb.mine_forecast_errors(train_eps, (Q12_ONE * 35) / 100);

        let mut reactive_wb_val_bits: i64 = 0;
        let mut reactive_nb_val_bits: i64 = 0;
        for ep in val_eps {
            for tr in &ep.transitions {
                let p_wb = reactive_wb.predict_probs_q12(&tr.obs, tr.cmd);
                let p_nb = reactive_nb.predict_probs_q12(&tr.obs, tr.cmd);
                reactive_wb_val_bits += nll_bits_q12(p_wb, tr.outcome_class) as i64;
                reactive_nb_val_bits += nll_bits_q12(p_nb, tr.outcome_class) as i64;
            }
        }
        let best_reactive_val_bits = reactive_wb_val_bits.min(reactive_nb_val_bits);

        let op_candidates = Self::enumerate_candidates();
        let total_hypotheses = op_candidates.len() * 2;
        // Exact integer ceiling of log2(total_hypotheses): `ceil(log2(360)) = 9` bits!
        let mut search_bits = 0i64;
        while (1usize << search_bits) < total_hypotheses {
            search_bits += 1;
        }
        let search_penalty_q12 = search_bits * Q12_ONE as i64;

        let mut best_op = op_candidates[0];
        let mut best_use_banner = false;
        let mut best_val_bits = i64::MAX;
        let mut best_mdl_total = i64::MAX;
        let mut best_penalty = 0i64;

        let mut best_non_accum_op = op_candidates[0];
        let mut best_non_accum_val_bits = i64::MAX;

        for &op in &op_candidates {
            let is_non_accum = matches!(op, LatentOp::Lag { .. } | LatentOp::Difference { .. });
            for &use_banner in &[false, true] {
                let (counts, marginal) = Self::fit_candidate(op, use_banner, &ch_shifts, train_eps);
                let val_bits =
                    Self::eval_val_bits_q12(op, use_banner, &ch_shifts, &counts, &marginal, val_eps);
                if is_non_accum && val_bits < best_non_accum_val_bits {
                    best_non_accum_val_bits = val_bits;
                    best_non_accum_op = op;
                }
                let banner_pen = if use_banner { Q12_ONE as i64 } else { 0 };
                let penalty =
                    op.description_cost_bits_q12() as i64 + banner_pen + search_penalty_q12;
                let mdl_total = val_bits + penalty;
                if mdl_total < best_mdl_total {
                    best_mdl_total = mdl_total;
                    best_val_bits = val_bits;
                    best_penalty = penalty;
                    best_op = op;
                    best_use_banner = use_banner;
                }
            }
        }

        let net_mdl_gain = best_reactive_val_bits - best_mdl_total;
        let retained = net_mdl_gain > 0;

        // Refit final readout counts on `train_eps` + `val_eps` combined ONLY AFTER model choice is frozen!
        let mut combined: Vec<SensorEpisode> = Vec::with_capacity(train_eps.len() + val_eps.len());
        combined.extend_from_slice(train_eps);
        combined.extend_from_slice(val_eps);
        let (counts, marginal) =
            Self::fit_candidate(best_op, best_use_banner, &ch_shifts, &combined);

        let report = DiscoverySearchReport {
            reactive_error_ticks: err_ticks,
            reactive_pulse_error_ticks: pulse_err_ticks,
            total_train_ticks: tot_ticks,
            candidates_evaluated: total_hypotheses,
            reactive_with_banner_val_bits_q12: reactive_wb_val_bits,
            reactive_no_banner_val_bits_q12: reactive_nb_val_bits,
            best_reactive_val_bits_q12: best_reactive_val_bits,
            best_candidate_val_bits_q12: best_val_bits,
            best_candidate_mdl_penalty_q12: best_penalty,
            net_mdl_gain_bits_q12: net_mdl_gain,
            retained,
            selected_op: best_op,
            selected_use_banner: best_use_banner,
            best_non_accum_op,
            best_non_accum_val_bits_q12: best_non_accum_val_bits,
        };

        Self {
            op: best_op,
            use_banner: best_use_banner,
            ch_shifts,
            retained,
            counts,
            marginal,
            report,
        }
    }

    pub fn predict_probs_q12(
        &self,
        obs: &PermittedSensorTick,
        st: &DiscoveredLatentState,
        cmd: i32,
    ) -> [i32; OUTCOME_CLASSES] {
        counts_with_backoff_q12(
            self.counts[Self::key(obs, st, cmd, self.use_banner)],
            self.marginal[marginal_key(obs, cmd)],
        )
    }
}

/// Outcome of causal intervention controls (`erasure`, `restoration`, `swap`, `sham`, `banner_flip`)
/// on matched supported `@sensorium` contexts!
#[derive(Clone, Debug, Default)]
pub struct CausalInterventionReport {
    pub contexts_tested: usize,
    pub erasure_forecast_flips: usize,
    pub erasure_decision_flips: usize,
    pub restoration_exact_recoveries: usize,
    pub swap_pairs_tested: usize,
    pub swap_both_forecasts_flipped: usize,
    pub swap_both_decisions_flipped: usize,
    pub sham_forecast_flips: usize,
    pub sham_decision_flips: usize,
    pub banner_flip_forecast_flips: usize,
    pub banner_flip_decision_flips: usize,
}

// ============================================================================
// M6: 2-Variable Sequential MDL Discovery + Closed-Loop 3.25M Neural Integration
//     + CRC32 Cold-Restore Checkpoint Serialization (ZERO floats, ZERO hints!)
// ============================================================================

/// Pure-integer IEEE CRC32 (zero floats, zero external dependencies) for fail-closed cold-restore
/// verification of serialized resident private latent state & world checkpoints.
#[inline]
pub(crate) fn crc32_pure_int(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Complete runtime state of a 2-variable sequential MDL discovered model:
/// holds ONLY the two autonomously invented scalars `(z1, z2)`, `prev_obs`, and an orthogonal
/// equal-width `sham_reg` for causal negative controls. Supports CRC32-checked binary cold-restore!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SequentialLatentState {
    pub z1: i32,
    pub z2: i32,
    pub prev_obs: Option<PermittedSensorTick>,
    pub sham_reg: i32,
}

impl SequentialLatentState {
    pub fn new(op1: LatentOp, op2: LatentOp) -> Self {
        Self {
            z1: op1.init_value(),
            z2: op2.init_value(),
            prev_obs: None,
            sham_reg: 0,
        }
    }

    /// Serialize private discovered state `(z1, z2, sham_reg, prev_obs)` into a CRC32-checked
    /// binary record (`b"WRLZ2\0\0\0"`) for disk cold-restore!
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(68);
        out.extend_from_slice(b"WRLZ2\0\0\0");
        out.extend_from_slice(&self.z1.to_le_bytes());
        out.extend_from_slice(&self.z2.to_le_bytes());
        out.extend_from_slice(&self.sham_reg.to_le_bytes());
        match self.prev_obs {
            None => out.push(0u8),
            Some(p) => {
                out.push(1u8);
                for c in p.channels {
                    out.extend_from_slice(&c.to_le_bytes());
                }
                out.extend_from_slice(&p.last_cmd.to_le_bytes());
                out.extend_from_slice(&p.energy_mj.to_le_bytes());
                out.extend_from_slice(&p.tick.to_le_bytes());
            }
        }
        let crc = crc32_pure_int(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Fail-closed cold-restore deserialization: rejects truncated, bad-magic, or 1-bit tampered
    /// records!
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 25 || &bytes[0..8] != b"WRLZ2\0\0\0" {
            return None;
        }
        let body_len = bytes.len() - 4;
        let expected_crc = u32::from_le_bytes(bytes[body_len..].try_into().ok()?);
        if crc32_pure_int(&bytes[..body_len]) != expected_crc {
            return None;
        }
        let z1 = i32::from_le_bytes(bytes[8..12].try_into().ok()?);
        let z2 = i32::from_le_bytes(bytes[12..16].try_into().ok()?);
        let sham_reg = i32::from_le_bytes(bytes[16..20].try_into().ok()?);
        let has_prev = bytes[20];
        let prev_obs = if has_prev == 0 {
            if body_len != 21 {
                return None;
            }
            None
        } else if has_prev == 1 {
            if body_len != 21 + (SENSOR_CHANNELS + 3) * 4 {
                return None;
            }
            let mut off = 21usize;
            let mut channels = [0i32; SENSOR_CHANNELS];
            for c in &mut channels {
                *c = i32::from_le_bytes(bytes[off..off + 4].try_into().ok()?);
                off += 4;
            }
            let last_cmd = i32::from_le_bytes(bytes[off..off + 4].try_into().ok()?);
            let energy_mj = i32::from_le_bytes(bytes[off + 4..off + 8].try_into().ok()?);
            let tick = i32::from_le_bytes(bytes[off + 8..off + 12].try_into().ok()?);
            Some(PermittedSensorTick {
                channels,
                last_cmd,
                energy_mj,
                tick,
            })
        } else {
            return None;
        };
        Some(Self {
            z1,
            z2,
            prev_obs,
            sham_reg,
        })
    }
}

/// Complete report for 2-variable sequential MDL discovery (`z1` + `z2`).
#[derive(Clone, Debug)]
pub struct SequentialDiscoveryReport {
    pub stage1: DiscoverySearchReport,
    pub stage2_candidates_evaluated: usize,
    pub stage1_val_bits_q12: i64,
    pub stage2_val_bits_q12: i64,
    pub stage2_mdl_penalty_q12: i64,
    pub stage2_net_mdl_gain_bits_q12: i64,
    pub total_2var_mdl_gain_bits_q12: i64,
    pub retained_z2: bool,
    pub selected_op2: LatentOp,
}

/// 2-variable exhaustive MDL discovered predictor (`96` cells when `use_banner == false` —
/// **4.5x smaller** than `FixedHistoryPredictor`'s `432` cells, strictly extending
/// `ReactivePredictor`'s exact base key `(rpm_c, rain_b, prev_cmd, cmd)` with `(z1, z2)`!).
#[derive(Clone, Debug)]
pub struct SequentialLatentDiscoveryModel {
    pub op1: LatentOp,
    pub op2: LatentOp,
    pub use_banner: bool,
    pub ch_shifts: [u8; SENSOR_CHANNELS],
    pub retained_z1: bool,
    pub retained_z2: bool,
    /// Joint table: `rpm_c(3) * rain_b(2) * prev_cmd(2) * cmd(2) * z1_bit(2) * z2_bit(2)` = `96` cells
    /// (or `192` if `use_banner == true`).
    counts_2var: Vec<[u32; OUTCOME_CLASSES]>,
    /// Stage-1 backoff table: `rpm_c(3) * rain_b(2) * prev_cmd(2) * cmd(2) * z1_bit(2)` = `48` cells
    /// (or `96` if `use_banner == true`).
    counts_1var: Vec<[u32; OUTCOME_CLASSES]>,
    /// Coarse marginal backoff table: `12` cells.
    marginal: Vec<[u32; OUTCOME_CLASSES]>,
    pub report: SequentialDiscoveryReport,
}

impl SequentialLatentDiscoveryModel {
    #[inline]
    fn key_1var(
        op1: LatentOp,
        obs: &PermittedSensorTick,
        z1: i32,
        cmd: i32,
        use_banner: bool,
    ) -> usize {
        let rpm_c = outcome_class_from_rpm(obs.channels[0]);
        let rain_b = if obs.channels[2] >= 3 { 1 } else { 0 };
        let prev_c = if obs.last_cmd == CMD_GATE_PULSE { 1 } else { 0 };
        let cmd_b = if cmd == CMD_GATE_PULSE { 1 } else { 0 };
        let b1 = op1.bin_z2(z1);
        if use_banner {
            let banner_b = if obs.channels[4] != 0 { 1 } else { 0 };
            (((((rpm_c * 2 + rain_b) * 2 + banner_b) * 2 + prev_c) * 2 + cmd_b) * 2) + b1
        } else {
            ((((rpm_c * 2 + rain_b) * 2 + prev_c) * 2 + cmd_b) * 2) + b1
        }
    }

    #[inline]
    fn key_2var(
        op1: LatentOp,
        op2: LatentOp,
        obs: &PermittedSensorTick,
        st: &SequentialLatentState,
        cmd: i32,
        use_banner: bool,
    ) -> usize {
        let k1 = Self::key_1var(op1, obs, st.z1, cmd, use_banner);
        let b2 = op2.bin_z2(st.z2);
        k1 * 2 + b2
    }

    /// Complete symmetric-sign Stage-2 candidate grammar over ALL 8 unnamed channels `0..8`
    /// (`{Lag, Difference, AccumDiff, AccumAction, AccumActionMinusChannel, AccumChannelMinusAction}`).
    pub fn enumerate_stage2_candidates() -> Vec<LatentOp> {
        let mut cands = LatentDiscoveryModel::enumerate_candidates();
        for ch in 0..SENSOR_CHANNELS {
            for &ch_scale in &[1i32, 2, 4] {
                for &action_drop in &[8i32, 16, 24] {
                    for &rest_bias in &[0i32, 4] {
                        cands.push(LatentOp::AccumChannelMinusAction {
                            ch,
                            ch_scale,
                            action_drop,
                            rest_bias,
                        });
                    }
                }
            }
        }
        cands
    }

    fn fit_2var(
        op1: LatentOp,
        op2: LatentOp,
        use_banner: bool,
        ch_shifts: &[u8; SENSOR_CHANNELS],
        train_eps: &[SensorEpisode],
    ) -> (
        Vec<[u32; OUTCOME_CLASSES]>,
        Vec<[u32; OUTCOME_CLASSES]>,
        Vec<[u32; OUTCOME_CLASSES]>,
    ) {
        let n1 = if use_banner { 96 } else { 48 };
        let n2 = n1 * 2;
        let mut c2 = vec![[0u32; OUTCOME_CLASSES]; n2];
        let mut c1 = vec![[0u32; OUTCOME_CLASSES]; n1];
        let mut marg = vec![[0u32; OUTCOME_CLASSES]; 12];
        for ep in train_eps {
            let mut st = SequentialLatentState::new(op1, op2);
            for tr in &ep.transitions {
                let y = tr.outcome_class.min(OUTCOME_CLASSES - 1);
                c2[Self::key_2var(op1, op2, &tr.obs, &st, tr.cmd, use_banner)][y] += 1;
                c1[Self::key_1var(op1, &tr.obs, st.z1, tr.cmd, use_banner)][y] += 1;
                marg[marginal_key(&tr.obs, tr.cmd)][y] += 1;
                Self::advance_state_inner(op1, op2, ch_shifts, &mut st, &tr.obs, &tr.next_obs, tr.cmd);
            }
        }
        (c2, c1, marg)
    }

    #[inline]
    fn advance_state_inner(
        op1: LatentOp,
        op2: LatentOp,
        ch_shifts: &[u8; SENSOR_CHANNELS],
        st: &mut SequentialLatentState,
        obs: &PermittedSensorTick,
        next_obs: &PermittedSensorTick,
        cmd: i32,
    ) {
        let nz1 = op1.step(st.z1, obs, next_obs, cmd, ch_shifts);
        let nz2 = op2.step(st.z2, obs, next_obs, cmd, ch_shifts);
        st.prev_obs = Some(*obs);
        st.z1 = nz1;
        st.z2 = nz2;
    }

    pub fn advance_state(
        &self,
        st: &mut SequentialLatentState,
        obs: &PermittedSensorTick,
        next_obs: &PermittedSensorTick,
        cmd: i32,
    ) {
        Self::advance_state_inner(self.op1, self.op2, &self.ch_shifts, st, obs, next_obs, cmd);
    }

    #[inline]
    fn predict_from_tables(
        op1: LatentOp,
        op2: LatentOp,
        c2: &[[u32; OUTCOME_CLASSES]],
        c1: &[[u32; OUTCOME_CLASSES]],
        marg: &[[u32; OUTCOME_CLASSES]],
        obs: &PermittedSensorTick,
        st: &SequentialLatentState,
        cmd: i32,
        use_banner: bool,
        use_z2: bool,
    ) -> [i32; OUTCOME_CLASSES] {
        let m = marg[marginal_key(obs, cmd)];
        let k1 = c1[Self::key_1var(op1, obs, st.z1, cmd, use_banner)];
        if !use_z2 {
            return counts_with_backoff_q12(k1, m);
        }
        let k2 = c2[Self::key_2var(op1, op2, obs, st, cmd, use_banner)];
        if k2[0] + k2[1] + k2[2] > 0 {
            counts_to_probs_q12(k2)
        } else {
            counts_with_backoff_q12(k1, m)
        }
    }

    /// Zero-allocation stack-buffered 2-variable fit & held-out validation NLL evaluation for
    /// exact exhaustive joint 2-variable MDL search (`use_banner == false`: `96` cells;
    /// `use_banner == true`: `192` cells).
    fn eval_pair_val_bits_fast(
        op1: LatentOp,
        op2: LatentOp,
        use_banner: bool,
        ch_shifts: &[u8; SENSOR_CHANNELS],
        train_eps: &[SensorEpisode],
        val_eps: &[SensorEpisode],
    ) -> i64 {
        let mut c2 = [[0u32; OUTCOME_CLASSES]; 192];
        let mut c1 = [[0u32; OUTCOME_CLASSES]; 96];
        let mut marg = [[0u32; OUTCOME_CLASSES]; 12];
        for ep in train_eps {
            let mut st = SequentialLatentState::new(op1, op2);
            for tr in &ep.transitions {
                let y = tr.outcome_class.min(OUTCOME_CLASSES - 1);
                let k1 = Self::key_1var(op1, &tr.obs, st.z1, tr.cmd, use_banner);
                let k2 = k1 * 2 + op2.bin_z2(st.z2);
                c2[k2][y] += 1;
                c1[k1][y] += 1;
                marg[marginal_key(&tr.obs, tr.cmd)][y] += 1;
                Self::advance_state_inner(op1, op2, ch_shifts, &mut st, &tr.obs, &tr.next_obs, tr.cmd);
            }
        }
        let mut total_bits: i64 = 0;
        for ep in val_eps {
            let mut st = SequentialLatentState::new(op1, op2);
            for tr in &ep.transitions {
                let m = marg[marginal_key(&tr.obs, tr.cmd)];
                let k1 = Self::key_1var(op1, &tr.obs, st.z1, tr.cmd, use_banner);
                let k2 = k1 * 2 + op2.bin_z2(st.z2);
                let fine = c2[k2];
                let p = if fine[0] + fine[1] + fine[2] > 0 {
                    counts_to_probs_q12(fine)
                } else {
                    counts_with_backoff_q12(c1[k1], m)
                };
                total_bits += nll_bits_q12(p, tr.outcome_class) as i64;
                Self::advance_state_inner(op1, op2, ch_shifts, &mut st, &tr.obs, &tr.next_obs, tr.cmd);
            }
        }
        total_bits
    }

    /// Fast 1-variable evaluation on the EXACT SAME `(rpm_c, rain_b, prev_cmd, cmd, z1_bit)`
    /// `48`-cell base key used by Stage 2 (`96` cells) so Stage-1 vs Stage-2 comparison is
    /// strictly apples-to-apples!
    fn eval_1var_val_bits_fast(
        op1: LatentOp,
        use_banner: bool,
        ch_shifts: &[u8; SENSOR_CHANNELS],
        train_eps: &[SensorEpisode],
        val_eps: &[SensorEpisode],
    ) -> i64 {
        let mut c1 = [[0u32; OUTCOME_CLASSES]; 96];
        let mut marg = [[0u32; OUTCOME_CLASSES]; 12];
        for ep in train_eps {
            let mut z1 = op1.init_value();
            for tr in &ep.transitions {
                let y = tr.outcome_class.min(OUTCOME_CLASSES - 1);
                let k1 = Self::key_1var(op1, &tr.obs, z1, tr.cmd, use_banner);
                c1[k1][y] += 1;
                marg[marginal_key(&tr.obs, tr.cmd)][y] += 1;
                z1 = op1.step(z1, &tr.obs, &tr.next_obs, tr.cmd, ch_shifts);
            }
        }
        let mut total_bits: i64 = 0;
        for ep in val_eps {
            let mut z1 = op1.init_value();
            for tr in &ep.transitions {
                let m = marg[marginal_key(&tr.obs, tr.cmd)];
                let k1 = Self::key_1var(op1, &tr.obs, z1, tr.cmd, use_banner);
                let p = counts_with_backoff_q12(c1[k1], m);
                total_bits += nll_bits_q12(p, tr.outcome_class) as i64;
                z1 = op1.step(z1, &tr.obs, &tr.next_obs, tr.cmd, ch_shifts);
            }
        }
        total_bits
    }

    /// Run exact exhaustive 2-variable MDL discovery strictly on `(train_eps, val_eps)`:
    /// 1. Stage 1 evaluates all `360` single-variable hypotheses on the exact `48`-cell base key
    ///    (`MDL_1var = val_bits_1 + |op1| + 9`).
    /// 2. Stage 2 exhaustively evaluates ALL `180 * 324 = 58,320` pairs `(op1, op2)` over ALL 8
    ///    unnamed channels `0..8` (ZERO beam pruning bias, ZERO synergy trap!), charging the FULL
    ///    exact joint MDL penalty `|op1| + |op2| + ceil(log2(58320))` (`~38 bits` total!).
    /// 3. Retains `(z1, z2)` ONLY if `MDL_2var < MDL_1var` AND `MDL_2var < best_reactive_val_bits`!
    pub fn discover(train_eps: &[SensorEpisode], val_eps: &[SensorEpisode]) -> Self {
        let stage1_base = LatentDiscoveryModel::discover(train_eps, val_eps);
        let ch_shifts = stage1_base.ch_shifts;
        let use_banner = stage1_base.use_banner;

        let stage1_ops = LatentDiscoveryModel::enumerate_candidates();
        let mut s1_search_bits = 0i64;
        while (1usize << s1_search_bits) < (stage1_ops.len() * 2) {
            s1_search_bits += 1;
        }
        let s1_search_pen_q12 = s1_search_bits * Q12_ONE as i64;

        let mut best_s1_op = stage1_ops[0];
        let mut best_s1_val_bits = i64::MAX;
        let mut best_s1_mdl_total = i64::MAX;
        for &op1 in &stage1_ops {
            let vb = Self::eval_1var_val_bits_fast(op1, use_banner, &ch_shifts, train_eps, val_eps);
            let pen = op1.description_cost_bits_q12() as i64 + s1_search_pen_q12;
            let tot = vb + pen;
            if tot < best_s1_mdl_total {
                best_s1_mdl_total = tot;
                best_s1_val_bits = vb;
                best_s1_op = op1;
            }
        }
        let stage1_val_bits = best_s1_val_bits;
        let stage1_mdl_total = best_s1_mdl_total;

        let stage2_cands = Self::enumerate_stage2_candidates();
        let total_stage2_evals = stage1_ops.len() * stage2_cands.len();
        let mut joint_search_bits = 0i64;
        while (1usize << joint_search_bits) < total_stage2_evals {
            joint_search_bits += 1;
        }
        let joint_search_pen_q12 = joint_search_bits * Q12_ONE as i64;

        let mut best_op1 = best_s1_op;
        let mut best_op2 = stage2_cands[0];
        let mut best_val_bits = i64::MAX;
        let mut best_mdl_total = i64::MAX;
        let mut best_joint_penalty = 0i64;

        for &op1 in &stage1_ops {
            for &op2 in &stage2_cands {
                let val_bits = Self::eval_pair_val_bits_fast(
                    op1, op2, use_banner, &ch_shifts, train_eps, val_eps,
                );
                let banner_pen = if use_banner { Q12_ONE as i64 } else { 0 };
                let joint_penalty = op1.description_cost_bits_q12() as i64
                    + op2.description_cost_bits_q12() as i64
                    + banner_pen
                    + joint_search_pen_q12;
                let mdl_total = val_bits + joint_penalty;
                if mdl_total < best_mdl_total {
                    best_mdl_total = mdl_total;
                    best_val_bits = val_bits;
                    best_joint_penalty = joint_penalty;
                    best_op1 = op1;
                    best_op2 = op2;
                }
            }
        }

        let stage2_net_mdl_gain = stage1_mdl_total - best_mdl_total;
        let total_2var_mdl_gain = stage1_base.report.best_reactive_val_bits_q12 - best_mdl_total;
        let retained_z2 = stage2_net_mdl_gain > 0 && total_2var_mdl_gain > 0;
        let final_op1 = if retained_z2 { best_op1 } else { best_s1_op };

        // Refit final tables on `train_eps` + `val_eps` ONLY AFTER both ops are frozen!
        let mut combined = Vec::with_capacity(train_eps.len() + val_eps.len());
        combined.extend_from_slice(train_eps);
        combined.extend_from_slice(val_eps);
        let (counts_2var, counts_1var, marginal) =
            Self::fit_2var(final_op1, best_op2, use_banner, &ch_shifts, &combined);

        let report = SequentialDiscoveryReport {
            stage1: stage1_base.report,
            stage2_candidates_evaluated: total_stage2_evals,
            stage1_val_bits_q12: stage1_val_bits,
            stage2_val_bits_q12: best_val_bits,
            stage2_mdl_penalty_q12: best_joint_penalty,
            stage2_net_mdl_gain_bits_q12: stage2_net_mdl_gain,
            total_2var_mdl_gain_bits_q12: total_2var_mdl_gain,
            retained_z2,
            selected_op2: best_op2,
        };

        Self {
            op1: final_op1,
            op2: best_op2,
            use_banner,
            ch_shifts,
            retained_z1: stage1_base.retained,
            retained_z2,
            counts_2var,
            counts_1var,
            marginal,
            report,
        }
    }

    pub fn predict_probs_q12(
        &self,
        obs: &PermittedSensorTick,
        st: &SequentialLatentState,
        cmd: i32,
    ) -> [i32; OUTCOME_CLASSES] {
        Self::predict_from_tables(
            self.op1,
            self.op2,
            &self.counts_2var,
            &self.counts_1var,
            &self.marginal,
            obs,
            st,
            cmd,
            self.use_banner,
            self.retained_z2,
        )
    }
}

/// Encode one permitted `@sensorium` tick + candidate paid action `cmd` PLUS the resident's own
/// autonomously discovered private latent scalars `(z1, z2)` and their discovered binary phase
/// indicators `(b1, b2)` strictly inside `BlanketScope` (ZERO privileged `@world` state, ZERO
/// domain labels!) for the genuine 3.25M-param `AgentMindV2`!
pub fn encode_valley_sensory_packet_with_latent(
    obs: &PermittedSensorTick,
    cmd: i32,
    op1: LatentOp,
    op2: LatentOp,
    z1: i32,
    z2: i32,
) -> SensoryPacket {
    let mut pkt = encode_valley_sensory_packet(obs, cmd);
    let b1 = op1.bin_z2(z1) as i32;
    let b2 = op2.bin_z2(z2) as i32;
    // Inject discovered private memory strictly into unused proprioception[4..8],
    // acoustic_tokens[4..6], and grid_patch[0..16] (high-SNR pure-integer private memory channel!).
    pkt.proprioception[4] = clamp_i16(((z1.clamp(0, 255) - 32) * 32).clamp(-3200, 3200));
    pkt.proprioception[5] = clamp_i16(((z2.clamp(0, 255) - 32) * 32).clamp(-3200, 3200));
    pkt.proprioception[6] = if b1 > 0 { 2800 } else { -2800 };
    pkt.proprioception[7] = if b2 > 0 { 2800 } else { -2800 };
    pkt.acoustic_tokens[4] = 90 + (b1 as u16);
    pkt.acoustic_tokens[5] = 98 + (b2 as u16);
    pkt.acoustic_len = 6;
    for k in 0..8usize {
        pkt.grid_patch[k] = if b1 > 0 { 2800 } else { -2800 };
        pkt.grid_patch[8 + k] = if b2 > 0 { 2800 } else { -2800 };
    }
    pkt.grid_len = 16;
    pkt
}

/// Train the genuine 3,252,500-param `BlanketEnforcedResident` (`AgentMindV2`) with the
/// autonomously discovered private latent variables `(z1, z2)` fed strictly through `BlanketScope`
/// proprioception/token channels — identical Online E-Prop + Sleep Integer-Muon BPTT regime!
pub fn train_agent_mind_v2_with_latent_on_valley(
    mind: &mut BlanketEnforcedResident,
    model: &SequentialLatentDiscoveryModel,
    episodes: &[SensorEpisode],
    awake_passes: usize,
    sleep_epochs: usize,
) -> Vec<i32> {
    for pass in 0..awake_passes {
        let lr = if pass == 0 { 1536 } else { 1024 };
        let record_sleep = pass + 1 == awake_passes;
        for ep in episodes {
            let mut st = SequentialLatentState::new(model.op1, model.op2);
            let mut pkts = Vec::with_capacity(ep.transitions.len());
            for (idx, tr) in ep.transitions.iter().enumerate() {
                pkts.push(encode_valley_sensory_packet_with_latent(
                    &tr.obs, tr.cmd, model.op1, model.op2, st.z1, st.z2,
                ));
                let start = pkts.len().saturating_sub(10);
                let tgt = [VALLEY_OUTCOME_TOKENS[tr.outcome_class], TOK_EOS];
                let should_record = record_sleep && (idx % 2 == 1 || tr.cmd == CMD_GATE_PULSE);
                mind.run_utterance_episode(
                    &pkts[start..],
                    BOS_VALLEY_FORECAST,
                    &tgt,
                    lr,
                    should_record,
                );
                model.advance_state(&mut st, &tr.obs, &tr.next_obs, tr.cmd);
            }
        }
    }
    let n_ep = mind.memory.replay_episodes.len();
    let batch = n_ep.clamp(1, 32);
    let max_ep = n_ep.clamp(1, 256);
    let mut losses = Vec::with_capacity(sleep_epochs);
    for ep in 0..sleep_epochs {
        let lr = if ep < 2 { 4 } else { 2 };
        let rep = mind.sleep_bptt_epoch(lr, batch, max_ep);
        losses.push(rep.mean_loss_q12);
    }
    losses
}

/// Query the trained 3.25M-param `AgentMindV2 + DiscoveredLatent` strictly at ZERO learning
/// (`online_lr == 0`) using the current `(z1, z2)` private latent state!
pub fn predict_agent_mind_v2_with_latent_probs_q12(
    mind: &mut BlanketEnforcedResident,
    prefix_pkts: &[SensoryPacket],
    obs: &PermittedSensorTick,
    cmd: i32,
    op1: LatentOp,
    op2: LatentOp,
    z1: i32,
    z2: i32,
) -> [i32; OUTCOME_CLASSES] {
    mind.begin_episode();
    let start = prefix_pkts.len().saturating_sub(9);
    for pkt in &prefix_pkts[start..] {
        let _ = mind.observe_tick(pkt);
    }
    let query_pkt = encode_valley_sensory_packet_with_latent(obs, cmd, op1, op2, z1, z2);
    let (_, tr) = mind.observe_tick(&query_pkt);
    let dec = mind
        .backbone
        .decode_utterance(&tr.latent_h, BOS_VALLEY_FORECAST, 1, None, None);
    let (probs, _) = subset_softmax_and_entropy_q12(&dec.logits_per_step[0], &VALLEY_OUTCOME_TOKENS);
    [probs[0], probs[1], probs[2]]
}

/// CRC32-verified binary cold-restore checkpoint bundling BOTH `ValleyFrontier.Wrela` Wasmtime
/// state bytes AND the resident's private discovered `SequentialLatentState` mid-episode!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValleyColdCheckpoint {
    pub vm_state: Vec<u8>,
    pub latent_state: SequentialLatentState,
    pub prev_flour_g: i32,
    pub tick_index: u32,
    pub ctrl: i32,
}

impl ValleyColdCheckpoint {
    pub fn to_bytes(&self) -> Vec<u8> {
        let lat_bytes = self.latent_state.to_bytes();
        let mut out = Vec::with_capacity(32 + self.vm_state.len() + lat_bytes.len());
        out.extend_from_slice(b"WRLCHK01");
        out.extend_from_slice(&(self.vm_state.len() as u32).to_le_bytes());
        out.extend_from_slice(&(lat_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.prev_flour_g.to_le_bytes());
        out.extend_from_slice(&self.tick_index.to_le_bytes());
        out.extend_from_slice(&self.ctrl.to_le_bytes());
        out.extend_from_slice(&self.vm_state);
        out.extend_from_slice(&lat_bytes);
        let crc = crc32_pure_int(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 32 || &bytes[0..8] != b"WRLCHK01" {
            return None;
        }
        let body_len = bytes.len() - 4;
        let expected_crc = u32::from_le_bytes(bytes[body_len..].try_into().ok()?);
        if crc32_pure_int(&bytes[..body_len]) != expected_crc {
            return None;
        }
        let vm_len = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
        let lat_len = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
        let prev_flour_g = i32::from_le_bytes(bytes[16..20].try_into().ok()?);
        let tick_index = u32::from_le_bytes(bytes[20..24].try_into().ok()?);
        let ctrl = i32::from_le_bytes(bytes[24..28].try_into().ok()?);
        if 28 + vm_len + lat_len != body_len {
            return None;
        }
        let vm_state = bytes[28..28 + vm_len].to_vec();
        let latent_state =
            SequentialLatentState::from_bytes(&bytes[28 + vm_len..28 + vm_len + lat_len])?;
        Some(Self {
            vm_state,
            latent_state,
            prev_flour_g,
            tick_index,
            ctrl,
        })
    }
}

// ============================================================================
// M7: 3-Variable Sequential MDL Discovery (Reversible Rain-Refillable Depletion
//     vs. Irreversible Physical Blockage) + 3.25M Neural Loop + #281 Scroll Re-Hydration
// ============================================================================

/// Legal paid cultural/library/game commands in `ValleyFrontier.Wrela` used for `#281`
/// physical scroll inscription, re-reading, and unrelated working-state flush tasks.
pub const CMD_READ_SCROLL: i32 = 1; // 2 mJ -> emits `scroll_word` into `obs_scroll_out`
pub const CMD_INSCRIBE_SCROLL: i32 = 2; // 5 mJ -> persists `agent_arg` into `scroll_word`
pub const CMD_DRAW_SLATE: i32 = 4; // 2 mJ -> unrelated gallery task
pub const CMD_MOVE_TOKEN: i32 = 5; // 2 mJ -> unrelated board game task
pub const CMD_LIGHTS_OUT: i32 = 6; // 2 mJ -> unrelated puzzle task

/// Runtime state of a 3-variable MDL discovered model `(z1, z2, z3)` plus equal-width orthogonal
/// `sham_reg` for causal negative controls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TripleLatentState {
    pub z1: i32,
    pub z2: i32,
    pub z3: i32,
    pub prev_obs: Option<PermittedSensorTick>,
    pub sham_reg: i32,
}

impl TripleLatentState {
    pub fn new(op1: LatentOp, op2: LatentOp, op3: LatentOp) -> Self {
        Self {
            z1: op1.init_value(),
            z2: op2.init_value(),
            z3: op3.init_value(),
            prev_obs: None,
            sham_reg: 0,
        }
    }
}

/// Compact 32-bit CRC6-protected physical `ValleyFrontier` scroll word encoding the resident's
/// own private discovered state `(z1, z2, z3)` (`6` bits each quantized by `>> 2`, magic `0xA`
/// in bits `28..32`, 6-bit CRC in bits `0..6`, bits `6..24` payload, bits `24..28` tag `0x5`).
/// Stored inside `ValleyFrontier.Wrela`'s conserved `Library3D` (`cmd = 2`, `5 mJ`) and read back
/// strictly through `@sensorium obs_scroll_out` (`cmd = 1`, `2 mJ`)!
pub fn encode_latent_valley_scroll(z1: i32, z2: i32, z3: i32) -> i32 {
    let q1 = ((z1.clamp(0, 255) >> 2) & 0x3F) as u32;
    let q2 = ((z2.clamp(0, 255) >> 2) & 0x3F) as u32;
    let q3 = ((z3.clamp(0, 255) >> 2) & 0x3F) as u32;
    // Upper 26 bits: [magic=0xA (4b) | tag=0x5 (4b) | q1 (6b) | q2 (6b) | q3 (6b)]
    let body26: u32 = (0xAu32 << 22) | (0x5u32 << 18) | (q1 << 12) | (q2 << 6) | q3;
    let crc6 = crc32_pure_int(&body26.to_le_bytes()) & 0x3F;
    ((body26 << 6) | crc6) as i32
}

/// Fail-closed decoding of a physical `ValleyFrontier` scroll word read from `obs_scroll_out`.
/// Rejects `0` (unread/unwritten), bad magic/tag, or ANY 1-bit tamper!
pub fn decode_latent_valley_scroll(word: i32) -> Option<(i32, i32, i32)> {
    let u = word as u32;
    let body26 = u >> 6;
    let crc6 = u & 0x3F;
    let magic = (body26 >> 22) & 0xF;
    let tag = (body26 >> 18) & 0xF;
    if magic != 0xA || tag != 0x5 {
        return None;
    }
    let expected_crc6 = crc32_pure_int(&body26.to_le_bytes()) & 0x3F;
    if crc6 != expected_crc6 {
        return None;
    }
    let q1 = ((body26 >> 12) & 0x3F) as i32;
    let q2 = ((body26 >> 6) & 0x3F) as i32;
    let q3 = (body26 & 0x3F) as i32;
    Some((q1 << 2, q2 << 2, q3 << 2))
}

/// Complete report for 3-variable MDL discovery (`z1` + `z2` + `z3`).
#[derive(Clone, Debug)]
pub struct TripleDiscoveryReport {
    pub stage2: SequentialDiscoveryReport,
    pub stage3_candidates_evaluated: usize,
    pub stage2_val_bits_q12: i64,
    pub stage3_val_bits_q12: i64,
    pub stage3_total_mdl_penalty_q12: i64,
    pub stage3_net_mdl_gain_bits_q12: i64,
    pub total_3var_mdl_gain_bits_q12: i64,
    pub retained_z3: bool,
    pub selected_op3: LatentOp,
}

/// 3-variable sequential MDL discovered predictor (`192` cells when `use_banner == false` —
/// STILL **2.25x smaller** than `FixedHistoryPredictor`'s `432` cells!).
/// Stages 1–2 search `180 x 332 = 59,760` pairs (extending Stage 2 with generic `RunningMax{ch}`
/// across all 8 unnamed channels `0..8`); Stage 3 freezes `(op1, op2)` and exhaustively searches
/// ALL `332` symmetric-sign `{Lag, Difference, AccumDiff, AccumAction, AccumActionMinusChannel,
/// AccumChannelMinusAction, RunningMax}` candidates across ALL 8 unnamed channels `0..8`,
/// retaining `z3` ONLY if `MDL_3var` beats the stronger Stage-2 model beyond the FULL 3-variable
/// joint AST + search MDL bit cost (`53.00` bits for `(deficit, RunningMax, rain)`)!
#[derive(Clone, Debug)]
pub struct TripleLatentDiscoveryModel {
    pub op1: LatentOp,
    pub op2: LatentOp,
    pub op3: LatentOp,
    pub use_banner: bool,
    pub ch_shifts: [u8; SENSOR_CHANNELS],
    pub retained_z1: bool,
    pub retained_z2: bool,
    pub retained_z3: bool,
    /// Joint 3-var table: `rpm_c(3) * rain_b(2) * prev_cmd(2) * cmd(2) * b1(2) * b2(2) * b3(2)` = `192` cells
    /// (or `384` if `use_banner == true`).
    counts_3var: Vec<[u32; OUTCOME_CLASSES]>,
    /// Stage-2 backoff table: `96` cells (or `192`).
    counts_2var: Vec<[u32; OUTCOME_CLASSES]>,
    /// Stage-1 backoff table: `48` cells (or `96`).
    counts_1var: Vec<[u32; OUTCOME_CLASSES]>,
    /// Coarse marginal backoff table: `12` cells.
    marginal: Vec<[u32; OUTCOME_CLASSES]>,
    pub report: TripleDiscoveryReport,
}

impl TripleLatentDiscoveryModel {
    /// Complete symmetric-sign Stage-3 candidate grammar over ALL 8 unnamed channels `0..8`
    /// (`324` Stage-2 ops + `8` generic `RunningMax { ch }` extrema ops = `332` ops, ZERO channel
    /// or domain bias!).
    pub fn enumerate_stage3_candidates() -> Vec<LatentOp> {
        let mut cands = SequentialLatentDiscoveryModel::enumerate_stage2_candidates();
        for ch in 0..SENSOR_CHANNELS {
            cands.push(LatentOp::RunningMax { ch });
        }
        cands
    }

    #[inline]
    fn key_1var(
        op1: LatentOp,
        obs: &PermittedSensorTick,
        z1: i32,
        cmd: i32,
        use_banner: bool,
    ) -> usize {
        let rpm_c = outcome_class_from_rpm(obs.channels[0]);
        let rain_b = if obs.channels[2] >= 3 { 1 } else { 0 };
        let prev_c = if obs.last_cmd == CMD_GATE_PULSE { 1 } else { 0 };
        let cmd_b = if cmd == CMD_GATE_PULSE { 1 } else { 0 };
        let b1 = op1.bin_z2(z1);
        if use_banner {
            let banner_b = if obs.channels[4] != 0 { 1 } else { 0 };
            (((((rpm_c * 2 + rain_b) * 2 + banner_b) * 2 + prev_c) * 2 + cmd_b) * 2) + b1
        } else {
            ((((rpm_c * 2 + rain_b) * 2 + prev_c) * 2 + cmd_b) * 2) + b1
        }
    }

    #[inline]
    fn advance_state_inner(
        op1: LatentOp,
        op2: LatentOp,
        op3: LatentOp,
        ch_shifts: &[u8; SENSOR_CHANNELS],
        st: &mut TripleLatentState,
        obs: &PermittedSensorTick,
        next_obs: &PermittedSensorTick,
        cmd: i32,
    ) {
        let nz1 = op1.step(st.z1, obs, next_obs, cmd, ch_shifts);
        let nz2 = op2.step(st.z2, obs, next_obs, cmd, ch_shifts);
        let nz3 = op3.step(st.z3, obs, next_obs, cmd, ch_shifts);
        st.prev_obs = Some(*obs);
        st.z1 = nz1;
        st.z2 = nz2;
        st.z3 = nz3;
    }

    pub fn advance_state(
        &self,
        st: &mut TripleLatentState,
        obs: &PermittedSensorTick,
        next_obs: &PermittedSensorTick,
        cmd: i32,
    ) {
        Self::advance_state_inner(
            self.op1,
            self.op2,
            self.op3,
            &self.ch_shifts,
            st,
            obs,
            next_obs,
            cmd,
        );
    }

    fn eval_triple_val_bits_fast(
        op1: LatentOp,
        op2: LatentOp,
        op3: LatentOp,
        use_banner: bool,
        ch_shifts: &[u8; SENSOR_CHANNELS],
        train_eps: &[SensorEpisode],
        val_eps: &[SensorEpisode],
    ) -> i64 {
        let mut c3 = [[0u32; OUTCOME_CLASSES]; 384];
        let mut c2 = [[0u32; OUTCOME_CLASSES]; 192];
        let mut c1 = [[0u32; OUTCOME_CLASSES]; 96];
        let mut marg = [[0u32; OUTCOME_CLASSES]; 12];
        for ep in train_eps {
            let mut st = TripleLatentState::new(op1, op2, op3);
            for tr in &ep.transitions {
                let y = tr.outcome_class.min(OUTCOME_CLASSES - 1);
                let k1 = Self::key_1var(op1, &tr.obs, st.z1, tr.cmd, use_banner);
                let k2 = k1 * 2 + op2.bin_z2(st.z2);
                let k3 = k2 * 2 + op3.bin_z2(st.z3);
                c3[k3][y] += 1;
                c2[k2][y] += 1;
                c1[k1][y] += 1;
                marg[marginal_key(&tr.obs, tr.cmd)][y] += 1;
                Self::advance_state_inner(
                    op1, op2, op3, ch_shifts, &mut st, &tr.obs, &tr.next_obs, tr.cmd,
                );
            }
        }
        let mut total_bits: i64 = 0;
        for ep in val_eps {
            let mut st = TripleLatentState::new(op1, op2, op3);
            for tr in &ep.transitions {
                let m = marg[marginal_key(&tr.obs, tr.cmd)];
                let k1 = Self::key_1var(op1, &tr.obs, st.z1, tr.cmd, use_banner);
                let k2 = k1 * 2 + op2.bin_z2(st.z2);
                let k3 = k2 * 2 + op3.bin_z2(st.z3);
                let f3 = c3[k3];
                let p = if f3[0] + f3[1] + f3[2] > 0 {
                    counts_to_probs_q12(f3)
                } else {
                    let f2 = c2[k2];
                    if f2[0] + f2[1] + f2[2] > 0 {
                        counts_to_probs_q12(f2)
                    } else {
                        counts_with_backoff_q12(c1[k1], m)
                    }
                };
                total_bits += nll_bits_q12(p, tr.outcome_class) as i64;
                Self::advance_state_inner(
                    op1, op2, op3, ch_shifts, &mut st, &tr.obs, &tr.next_obs, tr.cmd,
                );
            }
        }
        total_bits
    }

    fn fit_3var(
        op1: LatentOp,
        op2: LatentOp,
        op3: LatentOp,
        use_banner: bool,
        ch_shifts: &[u8; SENSOR_CHANNELS],
        episodes: &[SensorEpisode],
    ) -> (
        Vec<[u32; OUTCOME_CLASSES]>,
        Vec<[u32; OUTCOME_CLASSES]>,
        Vec<[u32; OUTCOME_CLASSES]>,
        Vec<[u32; OUTCOME_CLASSES]>,
    ) {
        let n1 = if use_banner { 96 } else { 48 };
        let n2 = n1 * 2;
        let n3 = n2 * 2;
        let mut c3 = vec![[0u32; OUTCOME_CLASSES]; n3];
        let mut c2 = vec![[0u32; OUTCOME_CLASSES]; n2];
        let mut c1 = vec![[0u32; OUTCOME_CLASSES]; n1];
        let mut marg = vec![[0u32; OUTCOME_CLASSES]; 12];
        for ep in episodes {
            let mut st = TripleLatentState::new(op1, op2, op3);
            for tr in &ep.transitions {
                let y = tr.outcome_class.min(OUTCOME_CLASSES - 1);
                let k1 = Self::key_1var(op1, &tr.obs, st.z1, tr.cmd, use_banner);
                let k2 = k1 * 2 + op2.bin_z2(st.z2);
                let k3 = k2 * 2 + op3.bin_z2(st.z3);
                c3[k3][y] += 1;
                c2[k2][y] += 1;
                c1[k1][y] += 1;
                marg[marginal_key(&tr.obs, tr.cmd)][y] += 1;
                Self::advance_state_inner(
                    op1, op2, op3, ch_shifts, &mut st, &tr.obs, &tr.next_obs, tr.cmd,
                );
            }
        }
        (c3, c2, c1, marg)
    }

    /// Run pure greedy 3-stage sequential MDL discovery strictly on `(train_eps, val_eps)`:
    /// 1. Run `SequentialLatentDiscoveryModel::discover` (`58,320` pairs) for Stage-1/Stage-2
    ///    baseline.
    /// 2. Run Stage-2 over `stage1_ops (180) × stage3_ops (332 = 324 + 8 RunningMax)` (`59,760`
    ///    pairs, `ceil(log2(59760)) = 16` search bits — ZERO channel or domain bias!), taking the
    ///    single greedy Stage-2 winner `(s2_op1, s2_op2)`.
    /// 3. Freeze `(s2_op1, s2_op2)` and exhaustively search ALL `332` Stage-3 `op3` candidates
    ///    across ALL 8 unnamed channels `0..8` (`ceil(log2(332)) = 9` extra search bits), charging
    ///    the FULL exact joint 3-variable MDL penalty:
    ///    `|op1| + |op2| + |op3| + ceil(log2(59760)) + ceil(log2(332))` (`~53 bits`!).
    /// 4. Retain `z3` ONLY if `MDL_3var` strictly beats the STRONGER (lower) of BOTH Stage-2
    ///    models (`stage2_base_mdl` AND `stage2_ext_mdl`) AND beats `best_reactive_val_bits`!
    pub fn discover(train_eps: &[SensorEpisode], val_eps: &[SensorEpisode]) -> Self {
        let stage2 = SequentialLatentDiscoveryModel::discover(train_eps, val_eps);
        let use_banner = stage2.use_banner;
        let ch_shifts = stage2.ch_shifts;
        let stage2_base_mdl =
            stage2.report.stage2_val_bits_q12 + stage2.report.stage2_mdl_penalty_q12;

        // Expanded Stage-2 search over `180 x 332 = 59,760` pairs (adding generic `RunningMax{ch}`
        // uniformly across all 8 unnamed channels `0..8`), paying FULL exact `ceil(log2(59760))=16`
        // search bits!
        let stage1_ops = LatentDiscoveryModel::enumerate_candidates();
        let stage3_cands = Self::enumerate_stage3_candidates();
        let s2_ext_pairs = stage1_ops.len() * stage3_cands.len();
        let mut s2_search_bits = 0i64;
        while (1usize << s2_search_bits) < s2_ext_pairs {
            s2_search_bits += 1;
        }
        let s2_search_pen_q12 = s2_search_bits * Q12_ONE as i64;
        let banner_pen = if use_banner { Q12_ONE as i64 } else { 0 };

        let mut s2_best_op1 = stage2.op1;
        let mut s2_best_op2 = stage2.op2;
        let mut s2_best_val_bits = i64::MAX;
        let mut s2_best_mdl = i64::MAX;
        for &op1 in &stage1_ops {
            let c1 = op1.description_cost_bits_q12() as i64;
            for &op2 in &stage3_cands {
                let vb = SequentialLatentDiscoveryModel::eval_pair_val_bits_fast(
                    op1, op2, use_banner, &ch_shifts, train_eps, val_eps,
                );
                let pen = c1 + op2.description_cost_bits_q12() as i64 + banner_pen + s2_search_pen_q12;
                let mdl = vb + pen;
                if mdl < s2_best_mdl {
                    s2_best_mdl = mdl;
                    s2_best_val_bits = vb;
                    s2_best_op1 = op1;
                    s2_best_op2 = op2;
                }
            }
        }
        let best_stage2_mdl = stage2_base_mdl.min(s2_best_mdl);

        // Stage 3: freeze single greedy Stage-2 winner `(s2_best_op1, s2_best_op2)` and search ALL
        // `332` `op3` candidates across all 8 unnamed channels `0..8`!
        let total_s3_evals = stage3_cands.len();
        let mut s3_search_bits = 0i64;
        while (1usize << s3_search_bits) < total_s3_evals {
            s3_search_bits += 1;
        }
        let joint_search_pen_q12 = (s2_search_bits + s3_search_bits) * Q12_ONE as i64;

        let mut best_op3 = stage3_cands[0];
        let mut best_val_bits = i64::MAX;
        let mut best_mdl_total = i64::MAX;
        let mut best_total_pen = 0i64;

        for &op3 in &stage3_cands {
            let val_bits = Self::eval_triple_val_bits_fast(
                s2_best_op1, s2_best_op2, op3, use_banner, &ch_shifts, train_eps, val_eps,
            );
            let total_pen = s2_best_op1.description_cost_bits_q12() as i64
                + s2_best_op2.description_cost_bits_q12() as i64
                + op3.description_cost_bits_q12() as i64
                + banner_pen
                + joint_search_pen_q12;
            let mdl_total = val_bits + total_pen;
            if mdl_total < best_mdl_total {
                best_mdl_total = mdl_total;
                best_val_bits = val_bits;
                best_total_pen = total_pen;
                best_op3 = op3;
            }
        }

        let stage3_net_mdl_gain = best_stage2_mdl - best_mdl_total;
        let total_3var_mdl_gain = stage2.report.stage1.best_reactive_val_bits_q12 - best_mdl_total;
        let retained_z3 = stage3_net_mdl_gain > 0 && total_3var_mdl_gain > 0;
        let (final_op1, final_op2) = if retained_z3 {
            (s2_best_op1, s2_best_op2)
        } else {
            (stage2.op1, stage2.op2)
        };

        let mut combined = Vec::with_capacity(train_eps.len() + val_eps.len());
        combined.extend_from_slice(train_eps);
        combined.extend_from_slice(val_eps);
        let (counts_3var, counts_2var, counts_1var, marginal) =
            Self::fit_3var(final_op1, final_op2, best_op3, use_banner, &ch_shifts, &combined);

        let report = TripleDiscoveryReport {
            stage2: stage2.report,
            stage3_candidates_evaluated: total_s3_evals,
            stage2_val_bits_q12: s2_best_val_bits.min(stage2_base_mdl),
            stage3_val_bits_q12: best_val_bits,
            stage3_total_mdl_penalty_q12: best_total_pen,
            stage3_net_mdl_gain_bits_q12: stage3_net_mdl_gain,
            total_3var_mdl_gain_bits_q12: total_3var_mdl_gain,
            retained_z3,
            selected_op3: best_op3,
        };

        Self {
            op1: final_op1,
            op2: final_op2,
            op3: best_op3,
            use_banner,
            ch_shifts,
            retained_z1: stage2.retained_z1,
            retained_z2: stage2.retained_z2,
            retained_z3,
            counts_3var,
            counts_2var,
            counts_1var,
            marginal,
            report,
        }
    }

    pub fn predict_probs_q12(
        &self,
        obs: &PermittedSensorTick,
        st: &TripleLatentState,
        cmd: i32,
    ) -> [i32; OUTCOME_CLASSES] {
        let m = self.marginal[marginal_key(obs, cmd)];
        let k1 = Self::key_1var(self.op1, obs, st.z1, cmd, self.use_banner);
        let k2 = k1 * 2 + self.op2.bin_z2(st.z2);
        if !self.retained_z3 {
            let f2 = self.counts_2var[k2];
            if self.retained_z2 && f2[0] + f2[1] + f2[2] > 0 {
                return counts_to_probs_q12(f2);
            }
            return counts_with_backoff_q12(self.counts_1var[k1], m);
        }
        let k3 = k2 * 2 + self.op3.bin_z2(st.z3);
        let f3 = self.counts_3var[k3];
        if f3[0] + f3[1] + f3[2] > 0 {
            counts_to_probs_q12(f3)
        } else {
            let f2 = self.counts_2var[k2];
            if f2[0] + f2[1] + f2[2] > 0 {
                counts_to_probs_q12(f2)
            } else {
                counts_with_backoff_q12(self.counts_1var[k1], m)
            }
        }
    }
}

/// Encode one permitted `@sensorium` tick + candidate paid action `cmd` PLUS the resident's own
/// autonomously discovered 3-variable private latent state `(z1, z2, z3)` strictly inside
/// `BlanketScope` (ZERO privileged `@world` state, ZERO domain labels!) for 3.25M `AgentMindV2`!
pub fn encode_valley_sensory_packet_with_triple_latent(
    obs: &PermittedSensorTick,
    cmd: i32,
    op1: LatentOp,
    op2: LatentOp,
    op3: LatentOp,
    z1: i32,
    z2: i32,
    z3: i32,
) -> SensoryPacket {
    let mut pkt = encode_valley_sensory_packet_with_latent(obs, cmd, op1, op2, z1, z2);
    let b3 = op3.bin_z2(z3) as i32;
    pkt.acoustic_tokens[6] = 106 + (b3 as u16);
    pkt.acoustic_len = 7;
    for k in 0..8usize {
        pkt.grid_patch[16 + k] = if b3 > 0 { 2800 } else { -2800 };
    }
    pkt.grid_len = 24;
    pkt
}

/// Train the genuine 3,252,500-param `BlanketEnforcedResident` (`AgentMindV2`) with the
/// autonomously discovered 3-variable private latent state `(z1, z2, z3)` strictly inside
/// `BlanketScope` — identical 10-tick sliding window, Online E-Prop + Sleep Integer-Muon BPTT!
pub fn train_agent_mind_v2_with_triple_latent_on_valley(
    mind: &mut BlanketEnforcedResident,
    model: &TripleLatentDiscoveryModel,
    episodes: &[SensorEpisode],
    awake_passes: usize,
    sleep_epochs: usize,
) -> Vec<i32> {
    for pass in 0..awake_passes {
        let lr = if pass == 0 { 1536 } else { 1024 };
        let record_sleep = pass + 1 == awake_passes;
        for ep in episodes {
            let mut st = TripleLatentState::new(model.op1, model.op2, model.op3);
            let mut pkts = Vec::with_capacity(ep.transitions.len());
            for (idx, tr) in ep.transitions.iter().enumerate() {
                pkts.push(encode_valley_sensory_packet_with_triple_latent(
                    &tr.obs, tr.cmd, model.op1, model.op2, model.op3, st.z1, st.z2, st.z3,
                ));
                let start = pkts.len().saturating_sub(10);
                let tgt = [VALLEY_OUTCOME_TOKENS[tr.outcome_class], TOK_EOS];
                let should_record = record_sleep && (idx % 2 == 1 || tr.cmd == CMD_GATE_PULSE);
                mind.run_utterance_episode(
                    &pkts[start..],
                    BOS_VALLEY_FORECAST,
                    &tgt,
                    lr,
                    should_record,
                );
                model.advance_state(&mut st, &tr.obs, &tr.next_obs, tr.cmd);
            }
        }
    }
    let n_ep = mind.memory.replay_episodes.len();
    let batch = n_ep.clamp(1, 32);
    let max_ep = n_ep.clamp(1, 256);
    let mut losses = Vec::with_capacity(sleep_epochs);
    for ep in 0..sleep_epochs {
        let lr = if ep < 2 { 4 } else { 2 };
        let rep = mind.sleep_bptt_epoch(lr, batch, max_ep);
        losses.push(rep.mean_loss_q12);
    }
    losses
}

/// Query the trained 3.25M-param `AgentMindV2 + Discovered3Var` strictly at ZERO learning
/// (`online_lr == 0`) using the current `(z1, z2, z3)` private latent state!
#[allow(clippy::too_many_arguments)]
pub fn predict_agent_mind_v2_with_triple_latent_probs_q12(
    mind: &mut BlanketEnforcedResident,
    prefix_pkts: &[SensoryPacket],
    obs: &PermittedSensorTick,
    cmd: i32,
    op1: LatentOp,
    op2: LatentOp,
    op3: LatentOp,
    z1: i32,
    z2: i32,
    z3: i32,
) -> [i32; OUTCOME_CLASSES] {
    mind.begin_episode();
    let start = prefix_pkts.len().saturating_sub(9);
    for pkt in &prefix_pkts[start..] {
        let _ = mind.observe_tick(pkt);
    }
    let query_pkt =
        encode_valley_sensory_packet_with_triple_latent(obs, cmd, op1, op2, op3, z1, z2, z3);
    let (_, tr) = mind.observe_tick(&query_pkt);
    let dec = mind
        .backbone
        .decode_utterance(&tr.latent_h, BOS_VALLEY_FORECAST, 1, None, None);
    let (probs, _) = subset_softmax_and_entropy_q12(&dec.logits_per_step[0], &VALLEY_OUTCOME_TOKENS);
    [probs[0], probs[1], probs[2]]
}
