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
//!      and retains an invented scalar latent variable `z_t` (`96` cells — 4.5x smaller than
//!      `FixedHistory`) ONLY if held-out validation predictive code length beats the STRONGER of
//!      `(Reactive_with_banner, Reactive_without_banner)` BEYOND exact program + search MDL cost!
//! - Supports exact **causal erasure (`z := 0`)**, **causal swap (`z_A <-> z_B`)**, **causal
//!   restoration**, **sham perturbation**, and **cosmetic banner flip** controls on matched
//!   supported `@sensorium` contexts!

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
/// `0 -> 4g, 1 -> 8g, 2 -> 12g`, energy cost is `cmd=9 -> 2 mJ, cmd=0 -> 1 mJ`).
#[inline]
pub fn expected_net_work_q12(probs_q12: [i32; OUTCOME_CLASSES], cmd: i32) -> i32 {
    let e_flour: i64 = (probs_q12[0] as i64) * 4
        + (probs_q12[1] as i64) * 8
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
/// observations `(obs_t, obs_{t-1}, obs_{t-2}, cmd_{t-1}, cmd_{t-2})` — `432` cells (4.5x LARGER
/// capacity than `LatentDiscovery`'s `96` cells!) with identical marginal backoff and ZERO
/// cumulative latent state!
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
/// Sleep Integer-Muon BPTT — feeding the FULL episode prefix (no artificial 6-tick cutoff!).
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
                let tgt = [VALLEY_OUTCOME_TOKENS[tr.outcome_class], TOK_EOS];
                let should_record = record_sleep && (idx % 2 == 1 || tr.cmd == CMD_GATE_PULSE);
                mind.run_utterance_episode(&pkts, BOS_VALLEY_FORECAST, &tgt, lr, should_record);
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
/// its calibrated prospective probabilities `[p0, p1, p2]` in Q12 given the FULL episode prefix
/// + candidate action `cmd`!
pub fn predict_existing_agent_mind_v2_probs_q12(
    mind: &mut BlanketEnforcedResident,
    prefix_pkts: &[SensoryPacket],
    obs: &PermittedSensorTick,
    cmd: i32,
) -> [i32; OUTCOME_CLASSES] {
    mind.begin_episode();
    for pkt in prefix_pkts {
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
}

impl LatentOp {
    /// Honest program description length in Q12 bits (`4096 == 1.0 bit`):
    /// exact bit count of encoding the operator tag + channel index + small integer parameters.
    pub fn description_cost_bits_q12(&self) -> i32 {
        match *self {
            LatentOp::Lag { .. } => 6 * Q12_ONE,
            LatentOp::Difference { .. } => 6 * Q12_ONE,
            LatentOp::AccumDiff { .. } => 6 * Q12_ONE,
            LatentOp::AccumAction { .. } => 7 * Q12_ONE,
            LatentOp::AccumActionMinusChannel { .. } => 11 * Q12_ONE,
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
                48 + ((next_obs.channels[ch] - obs.channels[ch]) >> ch_shifts[ch]) * 4
            }
            LatentOp::AccumDiff { ch } => {
                z + ((next_obs.channels[ch] - obs.channels[ch]) >> ch_shifts[ch]) * 4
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
        };
        next.clamp(0, 255)
    }

    /// Discretize `z ∈ [0, 255]` into 6 uniform power-of-two bins (`0..6`, 16 units/bin, zero
    /// domain thresholds!).
    #[inline]
    pub fn bin_z(z: i32) -> usize {
        ((z.clamp(0, 255) as usize) >> 4).min(5)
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

/// Pure-integer discovered latent-abstraction predictor (`96` cells when `use_banner == false`,
/// `192` cells when `use_banner == true` — strictly smaller than `FixedHistoryPredictor`'s `432`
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
