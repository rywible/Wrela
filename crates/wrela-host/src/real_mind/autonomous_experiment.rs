//! Generic Pure-Integer Autonomous Experimental Design & Voluntary Skipping (`#363` / `#365`).
//!
//! **STRICT ANTI-CHEAT & PURE-INTEGER INVARIANTS**:
//! - ZERO `f32`/`f64` arithmetic anywhere (exact `i32`/`i64` Q12 fixed-point).
//! - ZERO scenario-specific enumerators, ZERO `H`-threshold lookup tables, ZERO simulator forks,
//!   ZERO probe bonuses, ZERO channel/informative labels!
//! - All `EXP_SENSOR_CHANNELS = 12` legal `@sensorium` channels are exposed symmetrically as an
//!   unnamed integer array `channels[0..12]`, and all `EXP_NUM_ACTIONS = 3` legal actions are
//!   exposed symmetrically as unnamed indices `0..3` with only their visible scalar prices.
//! - Unsupervised latent-context clusters `z ∈ {0, 1}` are discovered strictly from future
//!   commitment-outcome disagreement via pure-integer EM (ZERO privileged `@world` labels!).
//! - Informative channels and multi-step observation likelihoods `P(o | prefix, a, z)` are learned
//!   strictly from empirical conditional mutual information across ALL unnamed channels.
//! - Exploratory actions vs immediate commitment are selected by ONE unified, generic
//!   finite-horizon Bellman / POMDP EVOI backup over the learner's OWN learned model and the
//!   visible runtime action prices — voluntarily inventing multi-step protocols (e.g. `8 -> 9 -> 9`)
//!   when EVOI > 0, and voluntarily skipping them when horizon `H`, visible price, observation
//!   availability, or no-gain commitment structure makes EVOI <= 0!

use crate::real_mind::backbone::{neg_log2_q12, Q12_ONE, Q15_ONE};

/// Number of unnamed legal actions exposed symmetrically (`0..3`).
pub const EXP_NUM_ACTIONS: usize = 3;

/// Number of unnamed legal `@sensorium` channels exposed symmetrically (`0..12`).
pub const EXP_SENSOR_CHANNELS: usize = 12;

/// Maximum multi-step exploratory lookahead depth (`3` ticks -> `1 + 3 + 9 = 13` decision nodes).
pub const EXP_MAX_EXPLORE_DEPTH: usize = 3;

/// Number of prefix decision nodes for depth `0, 1, 2` (`1 + 3 + 9 = 13`).
pub const EXP_PREFIX_NODES: usize = 13;

/// Number of unsupervised latent context clusters (`z ∈ {0, 1}`).
pub const EXP_NUM_CLUSTERS: usize = 2;

/// Maximum discrete observation buckets per `(prefix_node, action)` learned empirically.
pub const EXP_MAX_OBS_BINS: usize = 4;

/// Maximum tracked cumulative usage count for learned commitment-phase yield dynamics.
pub const EXP_MAX_USAGE: usize = 24;

/// Strictly permitted single-tick observation + realized physical yield & visible paid energy.
/// All `12` channels are unnamed integers; the learner NEVER sees channel names or `@world` fields!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpTickObs {
    pub channels: [i32; EXP_SENSOR_CHANNELS],
    pub yield_g: i32,
    pub paid_mj: i32,
}

/// One anonymous recorded trajectory from offline development experience (ZERO world labels!).
#[derive(Clone, Debug)]
pub struct ExpEpisode {
    pub actions: Vec<usize>,
    pub obs: Vec<ExpTickObs>,
}

/// Visible runtime action pricing (NEVER baked into learned physical dynamics, so fixed-`H`
/// price sweeps and no-gain payoff shifts operate zero-shot through the exact Bellman backup!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisiblePriceSpec {
    /// Conversion rate in flour-equivalent grams per mJ (standard `ValleyFrontier`: `4`).
    pub price_per_mj: i32,
    /// Base energy tariff in mJ for each unnamed action `0..3` (e.g., `[1, 2, 2]`).
    pub base_cost_mj: [i32; EXP_NUM_ACTIONS],
    /// Optional additional visible measurement/action surcharge in flour-equivalent grams (`[0, 0, 0]`).
    pub extra_cost_g: [i32; EXP_NUM_ACTIONS],
}

impl VisiblePriceSpec {
    /// Standard `ValleyFrontier.Wrela` tariff: `4 g/mJ`, `cmd=0 -> 1 mJ`, `cmd=8 -> 2 mJ`, `cmd=9 -> 2 mJ`.
    pub const fn valley_default() -> Self {
        Self {
            price_per_mj: 4,
            base_cost_mj: [1, 2, 2],
            extra_cost_g: [0, 0, 0],
        }
    }

    #[inline]
    pub fn action_cost_g(&self, a: usize) -> i32 {
        self.price_per_mj * self.base_cost_mj[a] + self.extra_cost_g[a]
    }

    #[inline]
    pub fn step_net_payoff(&self, yield_g: i32, a: usize) -> i32 {
        yield_g - self.action_cost_g(a)
    }

    /// Lowest-cost unnamed action (used as the resting tail of an open-loop commitment schedule).
    #[inline]
    pub fn lowest_cost_action(&self) -> usize {
        let mut best_a = 0usize;
        let mut best_c = self.action_cost_g(0);
        for a in 1..EXP_NUM_ACTIONS {
            let c = self.action_cost_g(a);
            if c < best_c {
                best_c = c;
                best_a = a;
            }
        }
        best_a
    }
}

/// Prefix tree node index helper for depth `0` (`0`), depth `1` (`1..=3`), depth `2` (`4..=12`).
#[inline]
pub fn prefix_child(node: usize, a: usize) -> usize {
    node * EXP_NUM_ACTIONS + 1 + a
}

/// Learned empirical discrete observation model for ONE `(prefix_node, action)` transition.
#[derive(Clone, Debug)]
pub struct LearnedObsChannelModel {
    /// Unnamed channel index `0..12` selected strictly by empirical mutual information with `z`
    /// (`None` if no channel exceeds the pure-integer MI noise floor).
    pub selected_channel: Option<usize>,
    /// Conditional mutual information `I(O; Z)` in Q12 bits (`4096 == 1.0 bit`).
    pub mi_bits_q12: i32,
    /// Sorted representative thresholds/values for mapping raw channel integers -> `0..num_bins`.
    pub cutpoints: [i32; EXP_MAX_OBS_BINS],
    pub num_bins: usize,
    /// Learned observation likelihood `P_q12(bin | node, a, z)` summing to `~4096` per cluster `z`.
    pub probs_q12: [[i32; EXP_MAX_OBS_BINS]; EXP_NUM_CLUSTERS],
}

impl Default for LearnedObsChannelModel {
    fn default() -> Self {
        Self {
            selected_channel: None,
            mi_bits_q12: 0,
            cutpoints: [0; EXP_MAX_OBS_BINS],
            num_bins: 1,
            probs_q12: [[Q12_ONE, 0, 0, 0]; EXP_NUM_CLUSTERS],
        }
    }
}

impl LearnedObsChannelModel {
    #[inline]
    pub fn bin_value(&self, raw: i32) -> usize {
        if self.num_bins <= 1 {
            return 0;
        }
        // Nearest representative cutpoint (exact match for small discrete sets, clean monotone
        // Voronoi partition for larger integer ranges).
        let mut best_b = 0usize;
        let mut best_d = (raw as i64 - self.cutpoints[0] as i64).abs();
        for b in 1..self.num_bins {
            let d = (raw as i64 - self.cutpoints[b] as i64).abs();
            if d < best_d {
                best_d = d;
                best_b = b;
            }
        }
        best_b
    }

    #[inline]
    pub fn observe_bin(&self, obs: &ExpTickObs) -> usize {
        match self.selected_channel {
            Some(ch) => self.bin_value(obs.channels[ch]),
            None => 0,
        }
    }
}

/// Runtime belief state of the planner, including an equal-width orthogonal `sham_reg` for
/// causal belief-intervention vs sham negative controls!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannerBeliefState {
    /// Posterior belief `[P(z=0), P(z=1)]` in Q12 (`b0 + b1 == 4096`).
    pub belief_q12: [i32; EXP_NUM_CLUSTERS],
    /// Current exploratory depth (`0..=EXP_MAX_EXPLORE_DEPTH`).
    pub depth: usize,
    /// Current prefix tree node (`0..13` while `depth < 3`).
    pub prefix_node: usize,
    /// Cumulative usage count of the autonomously identified depletion-driving action.
    pub usage: usize,
    /// Equal-width orthogonal register NEVER read by the planner (for causal sham control!).
    pub sham_reg: i32,
}

/// Commitment schedule chosen when stopping exploration: execute `commit_count` steps of unnamed
/// `commit_action`, then rest (`lowest_cost_action`) for `rem_h - commit_count` steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitmentPlan {
    pub commit_action: usize,
    pub commit_count: usize,
    pub expected_value_q4: i64,
}

/// Planner decision at the current tick: either execute an exploratory action `a` OR stop
/// exploring and lock in `CommitmentPlan` for the remaining horizon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlannerDecision {
    Explore {
        action: usize,
        q_value_q4: i64,
        stop_value_q4: i64,
        evoi_q4: i64,
    },
    Commit(CommitmentPlan),
}

/// Diagnostic summary of unsupervised latent-context learning & channel discovery.
#[derive(Clone, Debug)]
pub struct AutonomousLearnerReport {
    pub episodes_trained: usize,
    pub cluster_counts: [usize; EXP_NUM_CLUSTERS],
    pub deplete_action: usize,
    pub discovered_channels: Vec<(usize, usize, usize, i32)>, // (prefix_node, action, ch, mi_q12)
}

/// Pure-integer learned world model `P(o', r' | s, a, z)` over unsupervised latent clusters `z`,
/// powering the unified generic finite-horizon Bellman / POMDP EVOI planner!
#[derive(Clone, Debug)]
pub struct GenericBellmanEvoiPlanner {
    pub prior_q12: [i32; EXP_NUM_CLUSTERS],
    /// Autonomously identified unnamed action index whose cumulative count best explains yield
    /// variance (ZERO hardcoded action index!).
    pub deplete_action: usize,
    /// Learned physical yield `E[yield_g * 16 | z, usage, action]` (in Q4 integer units).
    pub yield_q4: [[[i32; EXP_NUM_ACTIONS]; EXP_MAX_USAGE + 1]; EXP_NUM_CLUSTERS],
    /// Observation counts behind `yield_q4` (for backoff to action mean when a high `usage` cell
    /// was never visited).
    pub yield_counts: [[[u32; EXP_NUM_ACTIONS]; EXP_MAX_USAGE + 1]; EXP_NUM_CLUSTERS],
    /// Learned prefix-tree observation models `obs_model[prefix_node][action]`.
    pub obs_model: [[LearnedObsChannelModel; EXP_NUM_ACTIONS]; EXP_PREFIX_NODES],
    /// Unsupervised cluster assignment inferred for each training episode (`0`, `1`, or `2` if
    /// physically indistinguishable `loss[0] == loss[1]` -> exact 50/50 soft responsibility!).
    pub train_assignments: Vec<usize>,
    /// Exact pure-integer Soft-EM responsibilities `[q(z=0|e), q(z=1|e)]` in Q12 (`sum == 4096`).
    pub train_resp_q12: Vec<[i32; EXP_NUM_CLUSTERS]>,
    pub report: AutonomousLearnerReport,
}

/// Pure-integer Shannon entropy `H(p)` in Q12 bits (`4096 == 1.0 bit`) for up to 4 bins.
#[inline]
fn entropy4_q12(probs_q12: &[i32], n: usize) -> i32 {
    let mut h: i64 = 0;
    for &p in probs_q12.iter().take(n) {
        if p <= 0 {
            continue;
        }
        let p_q15 = ((p as u32) << 3).clamp(1, Q15_ONE as u32);
        let nl = neg_log2_q12(p_q15) as i64;
        h += (p_q15 as i64 * nl) >> 15;
    }
    h as i32
}

/// Fit empirical discrete cutpoints (up to 4 unique sorted values or quartiles) and compute
/// exact pure-integer conditional mutual information `I(O_ch; Z)` in Q12 bits using Soft-EM
/// responsibilities `(w0_q4, w1_q4)` (`0..=16`, sum `16`)!
fn fit_single_channel_mi(
    samples: &[(i32, i32, i32)], // (w0_q4, w1_q4, raw channel value)
) -> (i32, [i32; EXP_MAX_OBS_BINS], usize, [[i32; EXP_MAX_OBS_BINS]; EXP_NUM_CLUSTERS]) {
    if samples.len() < 4 {
        return (0, [0; EXP_MAX_OBS_BINS], 1, [[Q12_ONE, 0, 0, 0]; EXP_NUM_CLUSTERS]);
    }
    let mut vals: Vec<i32> = samples.iter().map(|&(_, _, v)| v).collect();
    vals.sort_unstable();
    let mut uniq = vals.clone();
    uniq.dedup();
    if uniq.len() <= 1 {
        return (0, [uniq[0], 0, 0, 0], 1, [[Q12_ONE, 0, 0, 0]; EXP_NUM_CLUSTERS]);
    }

    let mut cutpoints = [0i32; EXP_MAX_OBS_BINS];
    let num_bins = if uniq.len() <= EXP_MAX_OBS_BINS {
        for (i, &v) in uniq.iter().enumerate() {
            cutpoints[i] = v;
        }
        uniq.len()
    } else {
        // 4 deterministic quartile representatives (pure integer indexing).
        let n = vals.len();
        cutpoints[0] = vals[n / 8];
        cutpoints[1] = vals[(3 * n) / 8];
        cutpoints[2] = vals[(5 * n) / 8];
        cutpoints[3] = vals[(7 * n) / 8];
        let mut dedup_c = Vec::with_capacity(4);
        for &c in &cutpoints {
            if !dedup_c.contains(&c) {
                dedup_c.push(c);
            }
        }
        for (i, &c) in dedup_c.iter().enumerate() {
            cutpoints[i] = c;
        }
        dedup_c.len()
    };
    if num_bins <= 1 {
        return (0, cutpoints, 1, [[Q12_ONE, 0, 0, 0]; EXP_NUM_CLUSTERS]);
    }

    let mut counts = [[0i64; EXP_MAX_OBS_BINS]; EXP_NUM_CLUSTERS];
    let mut z_tot = [0i64; EXP_NUM_CLUSTERS];
    let mut o_tot = [0i64; EXP_MAX_OBS_BINS];
    for &(w0, w1, v) in samples {
        let mut best_b = 0usize;
        let mut best_d = (v as i64 - cutpoints[0] as i64).abs();
        for b in 1..num_bins {
            let d = (v as i64 - cutpoints[b] as i64).abs();
            if d < best_d {
                best_d = d;
                best_b = b;
            }
        }
        counts[0][best_b] += w0 as i64;
        counts[1][best_b] += w1 as i64;
        z_tot[0] += w0 as i64;
        z_tot[1] += w1 as i64;
        o_tot[best_b] += (w0 + w1) as i64;
    }
    if z_tot[0] == 0 || z_tot[1] == 0 {
        return (0, cutpoints, 1, [[Q12_ONE, 0, 0, 0]; EXP_NUM_CLUSTERS]);
    }
    let total = z_tot[0] + z_tot[1];

    // Exact empirical I(O; Z) = H(O) - sum_z P(z) * H(O | z) in Q12 bits!
    let mut p_o = [0i32; EXP_MAX_OBS_BINS];
    for b in 0..num_bins {
        p_o[b] = ((o_tot[b] * Q12_ONE as i64) / total) as i32;
    }
    let h_o = entropy4_q12(&p_o, num_bins);

    let mut h_o_given_z: i64 = 0;
    let mut probs_q12 = [[0i32; EXP_MAX_OBS_BINS]; EXP_NUM_CLUSTERS];
    for z in 0..EXP_NUM_CLUSTERS {
        let mut pz_emp = [0i32; EXP_MAX_OBS_BINS];
        for b in 0..num_bins {
            pz_emp[b] = ((counts[z][b] * Q12_ONE as i64) / z_tot[z]) as i32;
        }
        let hz = entropy4_q12(&pz_emp, num_bins) as i64;
        let wz = (z_tot[z] * Q12_ONE as i64) / total;
        h_o_given_z += (wz * hz) >> 12;

        // Weakly smoothed posterior likelihood `P(bin | node, a, z)` (alpha = 1/8 sample = 2 in Q4).
        let mut sum_p = 0i32;
        let denom = z_tot[z] + (num_bins as i64 * 2);
        for b in 0..num_bins {
            let num = counts[z][b] + 2;
            let p = ((num * Q12_ONE as i64) / denom).clamp(16, Q12_ONE as i64 - 16) as i32;
            probs_q12[z][b] = p;
            sum_p += p;
        }
        let diff = Q12_ONE - sum_p;
        probs_q12[z][0] = (probs_q12[z][0] + diff).max(16);
    }
    let mi_q12 = (h_o - h_o_given_z as i32).max(0);
    (mi_q12, cutpoints, num_bins, probs_q12)
}

/// Automatically identify WHICH unnamed action `a ∈ 0..3` drives cumulative usage-dependent yield
/// changes (strictly by comparing pooled within-usage yield variance reduction across `a = 0, 1, 2`
/// — ZERO hardcoded action index!).
fn infer_deplete_action(episodes: &[ExpEpisode]) -> usize {
    let mut best_a = 0usize;
    let mut best_score: i64 = -1;
    for cand_a in 0..EXP_NUM_ACTIONS {
        let mut sum_y = [0i64; EXP_MAX_USAGE + 1];
        let mut cnt_y = [0i64; EXP_MAX_USAGE + 1];
        let mut tot_y: i64 = 0;
        let mut tot_n: i64 = 0;
        for ep in episodes {
            let mut u = 0usize;
            for (&act, ob) in ep.actions.iter().zip(ep.obs.iter()) {
                if act == cand_a {
                    sum_y[u] += ob.yield_g as i64;
                    cnt_y[u] += 1;
                    tot_y += ob.yield_g as i64;
                    tot_n += 1;
                    u = (u + 1).min(EXP_MAX_USAGE);
                }
            }
        }
        if tot_n == 0 {
            continue;
        }
        let grand_mean_q4 = (tot_y * 16) / tot_n;
        // Between-usage variance score (higher = `cand_a` has stronger usage-dependent yield shift!)
        let mut between: i64 = 0;
        for u in 0..=EXP_MAX_USAGE {
            if cnt_y[u] > 0 {
                let mu_q4 = (sum_y[u] * 16) / cnt_y[u];
                let d = mu_q4 - grand_mean_q4;
                between += cnt_y[u] * d * d;
            }
        }
        // Tie-break by total positive yield magnitude so non-depleting high-yield actions win over rest.
        let score = between * 16 + tot_y.max(0);
        if score > best_score {
            best_score = score;
            best_a = cand_a;
        }
    }
    best_a
}

/// Fit per-cluster physical yield table `E[yield_g * 16 | z, usage, action]` from Soft-EM
/// responsibilities `resp_q12` (strictly pure integer!).
fn fit_yield_tables(
    episodes: &[ExpEpisode],
    resp_q12: &[[i32; EXP_NUM_CLUSTERS]],
    deplete_action: usize,
) -> (
    [[[i32; EXP_NUM_ACTIONS]; EXP_MAX_USAGE + 1]; EXP_NUM_CLUSTERS],
    [[[u32; EXP_NUM_ACTIONS]; EXP_MAX_USAGE + 1]; EXP_NUM_CLUSTERS],
) {
    let mut sum_y = [[[0i64; EXP_NUM_ACTIONS]; EXP_MAX_USAGE + 1]; EXP_NUM_CLUSTERS];
    let mut wt_y = [[[0i64; EXP_NUM_ACTIONS]; EXP_MAX_USAGE + 1]; EXP_NUM_CLUSTERS];
    let mut cnt_y = [[[0u32; EXP_NUM_ACTIONS]; EXP_MAX_USAGE + 1]; EXP_NUM_CLUSTERS];
    let mut act_sum = [[0i64; EXP_NUM_ACTIONS]; EXP_NUM_CLUSTERS];
    let mut act_wt = [[0i64; EXP_NUM_ACTIONS]; EXP_NUM_CLUSTERS];

    for (ep, r) in episodes.iter().zip(resp_q12.iter()) {
        let w_q4 = [(r[0] >> 8) as i64, (r[1] >> 8) as i64]; // 0, 8, or 16
        let mut u = 0usize;
        for (&a, ob) in ep.actions.iter().zip(ep.obs.iter()) {
            for z in 0..EXP_NUM_CLUSTERS {
                if w_q4[z] > 0 {
                    sum_y[z][u][a] += (ob.yield_g as i64) * w_q4[z];
                    wt_y[z][u][a] += w_q4[z];
                    cnt_y[z][u][a] += (w_q4[z] >= 8) as u32;
                    act_sum[z][a] += (ob.yield_g as i64) * w_q4[z];
                    act_wt[z][a] += w_q4[z];
                }
            }
            if a == deplete_action {
                u = (u + 1).min(EXP_MAX_USAGE);
            }
        }
    }

    let mut yield_q4 = [[[0i32; EXP_NUM_ACTIONS]; EXP_MAX_USAGE + 1]; EXP_NUM_CLUSTERS];
    for z in 0..EXP_NUM_CLUSTERS {
        for a in 0..EXP_NUM_ACTIONS {
            let fallback = if act_wt[z][a] > 0 {
                ((act_sum[z][a] * 16) / act_wt[z][a]) as i32
            } else {
                0
            };
            let mut last_known = fallback;
            for u in 0..=EXP_MAX_USAGE {
                if wt_y[z][u][a] > 0 {
                    last_known = ((sum_y[z][u][a] * 16) / wt_y[z][u][a]) as i32;
                    yield_q4[z][u][a] = last_known;
                } else {
                    yield_q4[z][u][a] = last_known;
                }
            }
        }
    }
    (yield_q4, cnt_y)
}

/// Fit all `13 x 3` prefix-tree observation models by evaluating ALL `12` unnamed channels equally
/// using Soft-EM responsibilities `resp_q12` and retaining the channel with highest conditional
/// mutual information `I(O; Z)` above a strict noise floor (`>= 512` Q12 = `0.125` bits).
fn fit_prefix_obs_models(
    episodes: &[ExpEpisode],
    resp_q12: &[[i32; EXP_NUM_CLUSTERS]],
) -> [[LearnedObsChannelModel; EXP_NUM_ACTIONS]; EXP_PREFIX_NODES] {
    let mut buckets: Vec<Vec<Vec<Vec<(i32, i32, i32)>>>> = vec![
        vec![vec![Vec::new(); EXP_SENSOR_CHANNELS]; EXP_NUM_ACTIONS];
        EXP_PREFIX_NODES
    ];
    for (ep, r) in episodes.iter().zip(resp_q12.iter()) {
        let w0 = r[0] >> 8;
        let w1 = r[1] >> 8;
        let mut node = 0usize;
        let max_d = ep.actions.len().min(ep.obs.len()).min(EXP_MAX_EXPLORE_DEPTH);
        for d in 0..max_d {
            let a = ep.actions[d];
            let ob = &ep.obs[d];
            for ch in 0..EXP_SENSOR_CHANNELS {
                buckets[node][a][ch].push((w0, w1, ob.channels[ch]));
            }
            if d + 1 < EXP_MAX_EXPLORE_DEPTH {
                node = prefix_child(node, a);
            }
        }
    }

    let mut models: [[LearnedObsChannelModel; EXP_NUM_ACTIONS]; EXP_PREFIX_NODES] =
        core::array::from_fn(|_| core::array::from_fn(|_| LearnedObsChannelModel::default()));

    const MI_THRESHOLD_Q12: i32 = 512;

    for node in 0..EXP_PREFIX_NODES {
        for a in 0..EXP_NUM_ACTIONS {
            let mut best_mi = 0i32;
            let mut best_model = LearnedObsChannelModel::default();
            for ch in 0..EXP_SENSOR_CHANNELS {
                let (mi, cuts, nbins, probs) = fit_single_channel_mi(&buckets[node][a][ch]);
                if mi > best_mi && mi >= MI_THRESHOLD_Q12 {
                    best_mi = mi;
                    best_model = LearnedObsChannelModel {
                        selected_channel: Some(ch),
                        mi_bits_q12: mi,
                        cutpoints: cuts,
                        num_bins: nbins,
                        probs_q12: probs,
                    };
                }
            }
            models[node][a] = best_model;
        }
    }
    models
}

/// Map a relative action window of length `1`, `2`, or `3` directly to its `(prefix_node, action)`
/// slot in the `13 x 3` lookahead table:
/// - `[a0]` -> `(0, a0)`
/// - `[a0, a1]` -> `(1 + a0, a1)`
/// - `[a0, a1, a2]` -> `(4 + 3*a0 + a1, a2)`
#[inline]
fn rel_window_slot(prev2: Option<usize>, prev1: Option<usize>, cur: usize) -> (usize, usize) {
    match (prev2, prev1) {
        (Some(a0), Some(a1)) => (prefix_child(prefix_child(0, a0), a1), cur),
        (None, Some(a0)) => (prefix_child(0, a0), cur),
        _ => (0, cur),
    }
}

/// Infer the earliest cumulative usage count `u_div` at which the two clusters' learned physical
/// yields diverge on `deplete_action` (strictly from learned `yield_q4`, ZERO hardcoded threshold!).
/// Pooling relative action windows strictly on ticks `usage < u_div` prevents late commitment-phase
/// depletion (`usage >= u_div`) from confounding early-window conditional mutual information!
fn infer_yield_divergence_usage(
    yield_q4: &[[[i32; EXP_NUM_ACTIONS]; EXP_MAX_USAGE + 1]; EXP_NUM_CLUSTERS],
    deplete_action: usize,
) -> usize {
    for u in 0..=EXP_MAX_USAGE {
        let diff = (yield_q4[0][u][deplete_action] - yield_q4[1][u][deplete_action]).abs();
        if diff >= 16 {
            return u;
        }
    }
    EXP_MAX_USAGE
}

/// Check clean single-dose unconfounded identifiability for a relative action window `window`
/// starting at `start = t + 1 - window.len()`:
/// 1. Every prior action `b` in `actions[0..start]` must belong to `window` (no external
///    confounder action occurred before `window` that could create a residual plume/echo).
/// 2. The initiating action `window[0]` must NOT appear in `actions[0..start]` (no prior
///    multi-dose stacking of `window[0]` before `window`).
/// 100% general, zero hardcoded action IDs, zero privileged labels!
#[inline]
fn is_unconfounded_window_occurrence(actions: &[usize], start: usize, window: &[usize]) -> bool {
    let init_a = window[0];
    for &b in &actions[..start] {
        if b == init_a || !window.contains(&b) {
            return false;
        }
    }
    true
}

/// Position-invariant relative action-window observation learner `P(o_t | a_{t-k..t}, z)`:
/// pools `(w0, w1, ch_val)` across ALL clean unconfounded occurrences (`t >= L - 1`,
/// `usage_before_t < u_div.max(1)`) for every relative action window of length `L ∈ {1, 2, 3}`!
///
/// Crucially, if a multi-step protocol (e.g. `8 -> 9 -> 9`) NEVER appeared at absolute opening
/// ticks `t = 0, 1, 2` in training data, but DID appear at shifted windows `t = 1..3` or `t = 2..4`
/// (`9->8->9->9`, `9->9->8->9->9`), this position-invariant learner discovers the law strictly from
/// shifted windows without confounding by residual echoes, and enables the generic Bellman/POMDP
/// EVOI planner to invent & deploy it at `t = 0..2`!
fn fit_relative_window_obs_models(
    episodes: &[ExpEpisode],
    resp_q12: &[[i32; EXP_NUM_CLUSTERS]],
    deplete_action: usize,
    u_div: usize,
) -> [[LearnedObsChannelModel; EXP_NUM_ACTIONS]; EXP_PREFIX_NODES] {
    let mut buckets: Vec<Vec<Vec<Vec<(i32, i32, i32)>>>> = vec![
        vec![vec![Vec::new(); EXP_SENSOR_CHANNELS]; EXP_NUM_ACTIONS];
        EXP_PREFIX_NODES
    ];
    let max_pre_div_u = u_div.max(1);
    for (ep, r) in episodes.iter().zip(resp_q12.iter()) {
        // Exact 50/50 unlabelled episodes (`r[0] == r[1]`) carry zero cluster-assignment
        // information; excluding them from MI estimation prevents 50% uniform label noise
        // from attenuating true conditional mutual information `I(O; Z)`!
        if r[0] == r[1] {
            continue;
        }
        let w0 = r[0] >> 8;
        let w1 = r[1] >> 8;
        let len = ep.actions.len().min(ep.obs.len());
        let mut u = 0usize;
        for t in 0..len {
            let a = ep.actions[t];
            let ob = &ep.obs[t];
            if u < max_pre_div_u {
                // Length-1 relative window `[a_t]`
                if is_unconfounded_window_occurrence(&ep.actions, t, &[a]) {
                    let (n1, act1) = rel_window_slot(None, None, a);
                    for ch in 0..EXP_SENSOR_CHANNELS {
                        buckets[n1][act1][ch].push((w0, w1, ob.channels[ch]));
                    }
                }
                // Length-2 relative window `[a_{t-1}, a_t]`
                if t >= 1 {
                    let win2 = [ep.actions[t - 1], a];
                    if is_unconfounded_window_occurrence(&ep.actions, t - 1, &win2) {
                        let (n2, act2) = rel_window_slot(None, Some(win2[0]), a);
                        for ch in 0..EXP_SENSOR_CHANNELS {
                            buckets[n2][act2][ch].push((w0, w1, ob.channels[ch]));
                        }
                    }
                }
                // Length-3 relative window `[a_{t-2}, a_{t-1}, a_t]`
                if t >= 2 {
                    let win3 = [ep.actions[t - 2], ep.actions[t - 1], a];
                    if is_unconfounded_window_occurrence(&ep.actions, t - 2, &win3) {
                        let (n3, act3) = rel_window_slot(Some(win3[0]), Some(win3[1]), a);
                        for ch in 0..EXP_SENSOR_CHANNELS {
                            buckets[n3][act3][ch].push((w0, w1, ob.channels[ch]));
                        }
                    }
                }
            }
            if a == deplete_action {
                u = (u + 1).min(EXP_MAX_USAGE);
            }
        }
    }

    let mut models: [[LearnedObsChannelModel; EXP_NUM_ACTIONS]; EXP_PREFIX_NODES] =
        core::array::from_fn(|_| core::array::from_fn(|_| LearnedObsChannelModel::default()));

    // Position-invariant relative windows require strong separation (`>= 0.50` bits = `2048` Q12)
    // to reject partially confounded mixed-history windows while cleanly accepting true causal laws!
    const REL_MI_THRESHOLD_Q12: i32 = 2048;

    for node in 0..EXP_PREFIX_NODES {
        for a in 0..EXP_NUM_ACTIONS {
            let mut best_mi = 0i32;
            let mut best_model = LearnedObsChannelModel::default();
            for ch in 0..EXP_SENSOR_CHANNELS {
                let (mi, cuts, nbins, probs) = fit_single_channel_mi(&buckets[node][a][ch]);
                if mi > best_mi && mi >= REL_MI_THRESHOLD_Q12 {
                    best_mi = mi;
                    best_model = LearnedObsChannelModel {
                        selected_channel: Some(ch),
                        mi_bits_q12: mi,
                        cutpoints: cuts,
                        num_bins: nbins,
                        probs_q12: probs,
                    };
                }
            }
            models[node][a] = best_model;
        }
    }
    models
}

impl GenericBellmanEvoiPlanner {
    /// Position-invariant unsupervised world-model learner (`P(o_t | a_{t-k..t}, z)`) strictly
    /// from anonymous shuffled episodes (ZERO world labels, ZERO channel labels, ZERO hardcoded
    /// action sequences!). Learns multi-step causal observation laws from shifted windows even when
    /// those sequences NEVER occurred at absolute opening ticks `t = 0..2`, allowing the exact
    /// same generic Bellman/POMDP EVOI planner to invent & deploy them at `t = 0..2`!
    pub fn learn_unsupervised_relative_window(episodes: &[ExpEpisode]) -> Self {
        assert!(!episodes.is_empty(), "need at least one training episode");
        let deplete_action = infer_deplete_action(episodes);

        let mut pool_sum = [[0i64; EXP_NUM_ACTIONS]; EXP_MAX_USAGE + 1];
        let mut pool_cnt = [[0i64; EXP_NUM_ACTIONS]; EXP_MAX_USAGE + 1];
        for ep in episodes {
            let mut u = 0usize;
            for (&a, ob) in ep.actions.iter().zip(ep.obs.iter()) {
                pool_sum[u][a] += ob.yield_g as i64;
                pool_cnt[u][a] += 1;
                if a == deplete_action {
                    u = (u + 1).min(EXP_MAX_USAGE);
                }
            }
        }
        let mut resids: Vec<(usize, i64)> = Vec::with_capacity(episodes.len());
        for (ei, ep) in episodes.iter().enumerate() {
            let mut u = 0usize;
            let mut r: i64 = 0;
            for (&a, ob) in ep.actions.iter().zip(ep.obs.iter()) {
                let mu_q4 = if pool_cnt[u][a] > 0 {
                    (pool_sum[u][a] * 16) / pool_cnt[u][a]
                } else {
                    0
                };
                r += (ob.yield_g as i64 * 16) - mu_q4;
                if a == deplete_action {
                    u = (u + 1).min(EXP_MAX_USAGE);
                }
            }
            resids.push((ei, r));
        }

        let mut resp_q12: Vec<[i32; EXP_NUM_CLUSTERS]> = vec![[2048, 2048]; episodes.len()];
        let mut c0_init = 0usize;
        let mut c1_init = 0usize;
        for &(ei, r) in &resids {
            if r < -16 {
                resp_q12[ei] = [Q12_ONE, 0];
                c0_init += 1;
            } else if r > 16 {
                resp_q12[ei] = [0, Q12_ONE];
                c1_init += 1;
            }
        }
        if c0_init == 0 || c1_init == 0 {
            for ei in 0..episodes.len() {
                resp_q12[ei] = if ei % 2 == 0 { [Q12_ONE, 0] } else { [0, Q12_ONE] };
            }
        }

        // 6 iterations of pure-integer Soft-EM with position-invariant relative action windows!
        for _iter in 0..6 {
            let (yield_q4, _) = fit_yield_tables(episodes, &resp_q12, deplete_action);
            let u_div = infer_yield_divergence_usage(&yield_q4, deplete_action);
            let obs_model = fit_relative_window_obs_models(episodes, &resp_q12, deplete_action, u_div);

            let mut next_resp = vec![[2048, 2048]; episodes.len()];
            let mut n0 = 0usize;
            let mut n1 = 0usize;
            let max_pre_div_u = u_div.max(1);
            for (ei, ep) in episodes.iter().enumerate() {
                let mut loss = [0i64; EXP_NUM_CLUSTERS];
                for z in 0..EXP_NUM_CLUSTERS {
                    let mut u = 0usize;
                    let len = ep.actions.len().min(ep.obs.len());
                    for t in 0..len {
                        let a = ep.actions[t];
                        let ob = &ep.obs[t];
                        let err = (ob.yield_g * 16 - yield_q4[z][u][a]) as i64;
                        loss[z] += (err * err) >> 2;
                        if u < max_pre_div_u {
                            let (is_clean, node, act) = if t >= 2 {
                                let win3 = [ep.actions[t - 2], ep.actions[t - 1], a];
                                let (n, ac) = rel_window_slot(Some(win3[0]), Some(win3[1]), a);
                                (is_unconfounded_window_occurrence(&ep.actions, t - 2, &win3), n, ac)
                            } else if t == 1 {
                                let win2 = [ep.actions[0], a];
                                let (n, ac) = rel_window_slot(None, Some(win2[0]), a);
                                (is_unconfounded_window_occurrence(&ep.actions, 0, &win2), n, ac)
                            } else {
                                let (n, ac) = rel_window_slot(None, None, a);
                                (true, n, ac)
                            };
                            if is_clean {
                                let m = &obs_model[node][act];
                                if m.selected_channel.is_some() {
                                    let bin = m.observe_bin(ob);
                                    let p_q12 = m.probs_q12[z][bin].clamp(16, Q12_ONE);
                                    let p_q15 = ((p_q12 as u32) << 3).clamp(1, Q15_ONE as u32);
                                    loss[z] += neg_log2_q12(p_q15) as i64 * 2;
                                }
                            }
                        }
                        if a == deplete_action {
                            u = (u + 1).min(EXP_MAX_USAGE);
                        }
                    }
                }
                if (loss[0] - loss[1]).abs() < 32 {
                    next_resp[ei] = [2048, 2048];
                } else if loss[1] < loss[0] {
                    next_resp[ei] = [0, Q12_ONE];
                    n1 += 1;
                } else {
                    next_resp[ei] = [Q12_ONE, 0];
                    n0 += 1;
                }
            }
            if n0 > 0 && n1 > 0 {
                resp_q12 = next_resp;
            }
        }

        let (yield_q4, yield_counts) = fit_yield_tables(episodes, &resp_q12, deplete_action);
        let u_div = infer_yield_divergence_usage(&yield_q4, deplete_action);
        let obs_model = fit_relative_window_obs_models(episodes, &resp_q12, deplete_action, u_div);

        let mut cluster_counts = [0usize; EXP_NUM_CLUSTERS];
        let mut assignments = vec![2usize; episodes.len()];
        let mut sum_p0: i64 = 0;
        for (ei, r) in resp_q12.iter().enumerate() {
            sum_p0 += r[0] as i64;
            if r[0] > r[1] {
                assignments[ei] = 0;
                cluster_counts[0] += 1;
            } else if r[1] > r[0] {
                assignments[ei] = 1;
                cluster_counts[1] += 1;
            }
        }
        let tot = episodes.len().max(1) as i64;
        let p0 = (sum_p0 / tot).clamp(64, Q12_ONE as i64 - 64) as i32;
        let prior_q12 = [p0, Q12_ONE - p0];

        let mut discovered_channels = Vec::new();
        for node in 0..EXP_PREFIX_NODES {
            for a in 0..EXP_NUM_ACTIONS {
                if let Some(ch) = obs_model[node][a].selected_channel {
                    discovered_channels.push((node, a, ch, obs_model[node][a].mi_bits_q12));
                }
            }
        }

        let report = AutonomousLearnerReport {
            episodes_trained: episodes.len(),
            cluster_counts,
            deplete_action,
            discovered_channels,
        };

        Self {
            prior_q12,
            deplete_action,
            yield_q4,
            yield_counts,
            obs_model,
            train_assignments: assignments,
            train_resp_q12: resp_q12,
            report,
        }
    }

    /// Learn a complete pure-integer world model `P(o', r' | s, a, z)` strictly from anonymous
    /// development episodes `episodes` (ZERO world labels, ZERO channel labels, ZERO `H` tables!).
    pub fn learn_unsupervised(episodes: &[ExpEpisode]) -> Self {
        assert!(!episodes.is_empty(), "need at least one training episode");
        let deplete_action = infer_deplete_action(episodes);

        // Step 1: Unsupervised future-outcome disagreement initialization!
        // Compute pooled mean yield `E[yield | usage, a]` across all anonymous episodes, then
        // score each episode's cumulative yield residual `sum_t (yield_t - pooled_mean[u][a])`.
        let mut pool_sum = [[0i64; EXP_NUM_ACTIONS]; EXP_MAX_USAGE + 1];
        let mut pool_cnt = [[0i64; EXP_NUM_ACTIONS]; EXP_MAX_USAGE + 1];
        for ep in episodes {
            let mut u = 0usize;
            for (&a, ob) in ep.actions.iter().zip(ep.obs.iter()) {
                pool_sum[u][a] += ob.yield_g as i64;
                pool_cnt[u][a] += 1;
                if a == deplete_action {
                    u = (u + 1).min(EXP_MAX_USAGE);
                }
            }
        }
        let mut resids: Vec<(usize, i64)> = Vec::with_capacity(episodes.len());
        for (ei, ep) in episodes.iter().enumerate() {
            let mut u = 0usize;
            let mut r: i64 = 0;
            for (&a, ob) in ep.actions.iter().zip(ep.obs.iter()) {
                let mu_q4 = if pool_cnt[u][a] > 0 {
                    (pool_sum[u][a] * 16) / pool_cnt[u][a]
                } else {
                    0
                };
                r += (ob.yield_g as i64 * 16) - mu_q4;
                if a == deplete_action {
                    u = (u + 1).min(EXP_MAX_USAGE);
                }
            }
            resids.push((ei, r));
        }

        // Pure-integer Soft-EM initialization: negative residual -> cluster 0, positive -> cluster 1,
        // exact zero residual (physically indistinguishable) -> exact 50/50 `[2048, 2048]`!
        let mut resp_q12: Vec<[i32; EXP_NUM_CLUSTERS]> = vec![[2048, 2048]; episodes.len()];
        let mut c0_init = 0usize;
        let mut c1_init = 0usize;
        for &(ei, r) in &resids {
            if r < -16 {
                resp_q12[ei] = [Q12_ONE, 0];
                c0_init += 1;
            } else if r > 16 {
                resp_q12[ei] = [0, Q12_ONE];
                c1_init += 1;
            }
        }
        if c0_init == 0 || c1_init == 0 {
            for ei in 0..episodes.len() {
                resp_q12[ei] = if ei % 2 == 0 { [Q12_ONE, 0] } else { [0, Q12_ONE] };
            }
        }

        // Step 2: 6 iterations of pure-integer Soft-EM refining `(yield_q4, obs_model, resp_q12)`!
        for _iter in 0..6 {
            let (yield_q4, _yield_counts) = fit_yield_tables(episodes, &resp_q12, deplete_action);
            let obs_model = fit_prefix_obs_models(episodes, &resp_q12);

            let mut next_resp = vec![[2048, 2048]; episodes.len()];
            let mut n0 = 0usize;
            let mut n1 = 0usize;
            for (ei, ep) in episodes.iter().enumerate() {
                let mut loss = [0i64; EXP_NUM_CLUSTERS];
                for z in 0..EXP_NUM_CLUSTERS {
                    let mut u = 0usize;
                    let mut node = 0usize;
                    let len = ep.actions.len().min(ep.obs.len());
                    for d in 0..len {
                        let a = ep.actions[d];
                        let ob = &ep.obs[d];
                        let err = (ob.yield_g * 16 - yield_q4[z][u][a]) as i64;
                        loss[z] += (err * err) >> 2;
                        if d < EXP_MAX_EXPLORE_DEPTH {
                            let m = &obs_model[node][a];
                            if m.selected_channel.is_some() {
                                let bin = m.observe_bin(ob);
                                let p_q12 = m.probs_q12[z][bin].clamp(16, Q12_ONE);
                                let p_q15 = ((p_q12 as u32) << 3).clamp(1, Q15_ONE as u32);
                                loss[z] += neg_log2_q12(p_q15) as i64 * 2;
                            }
                            if d + 1 < EXP_MAX_EXPLORE_DEPTH {
                                node = prefix_child(node, a);
                            }
                        }
                        if a == deplete_action {
                            u = (u + 1).min(EXP_MAX_USAGE);
                        }
                    }
                }
                if (loss[0] - loss[1]).abs() < 32 {
                    // Physically indistinguishable episode -> keep exact 50/50 soft posterior!
                    next_resp[ei] = [2048, 2048];
                } else if loss[1] < loss[0] {
                    next_resp[ei] = [0, Q12_ONE];
                    n1 += 1;
                } else {
                    next_resp[ei] = [Q12_ONE, 0];
                    n0 += 1;
                }
            }
            if n0 > 0 && n1 > 0 {
                resp_q12 = next_resp;
            }
        }

        // Final M-step on converged soft responsibilities
        let (yield_q4, yield_counts) = fit_yield_tables(episodes, &resp_q12, deplete_action);
        let obs_model = fit_prefix_obs_models(episodes, &resp_q12);

        let mut cluster_counts = [0usize; EXP_NUM_CLUSTERS];
        let mut assignments = vec![2usize; episodes.len()];
        let mut sum_p0: i64 = 0;
        for (ei, r) in resp_q12.iter().enumerate() {
            sum_p0 += r[0] as i64;
            if r[0] > r[1] {
                assignments[ei] = 0;
                cluster_counts[0] += 1;
            } else if r[1] > r[0] {
                assignments[ei] = 1;
                cluster_counts[1] += 1;
            }
        }
        let tot = episodes.len().max(1) as i64;
        let p0 = (sum_p0 / tot).clamp(64, Q12_ONE as i64 - 64) as i32;
        let prior_q12 = [p0, Q12_ONE - p0];

        let mut discovered_channels = Vec::new();
        for node in 0..EXP_PREFIX_NODES {
            for a in 0..EXP_NUM_ACTIONS {
                if let Some(ch) = obs_model[node][a].selected_channel {
                    discovered_channels.push((node, a, ch, obs_model[node][a].mi_bits_q12));
                }
            }
        }

        let report = AutonomousLearnerReport {
            episodes_trained: episodes.len(),
            cluster_counts,
            deplete_action,
            discovered_channels,
        };

        Self {
            prior_q12,
            deplete_action,
            yield_q4,
            yield_counts,
            obs_model,
            train_assignments: assignments,
            train_resp_q12: resp_q12,
            report,
        }
    }

    /// Initialize fresh runtime belief state at `t = 0` from the learner's own prior!
    pub fn initial_belief(&self) -> PlannerBeliefState {
        PlannerBeliefState {
            belief_q12: self.prior_q12,
            depth: 0,
            prefix_node: 0,
            usage: 0,
            sham_reg: 0,
        }
    }

    /// Pure-integer Bayesian posterior update given `(prefix_node, action, obs_bin)`!
    #[inline]
    pub fn bayes_update_bin(
        &self,
        belief_q12: [i32; EXP_NUM_CLUSTERS],
        prefix_node: usize,
        action: usize,
        obs_bin: usize,
    ) -> [i32; EXP_NUM_CLUSTERS] {
        let m = &self.obs_model[prefix_node][action];
        if m.selected_channel.is_none() {
            return belief_q12;
        }
        let l0 = m.probs_q12[0][obs_bin].max(16) as i64;
        let l1 = m.probs_q12[1][obs_bin].max(16) as i64;
        let w0 = (belief_q12[0] as i64) * l0;
        let w1 = (belief_q12[1] as i64) * l1;
        let denom = (w0 + w1).max(1);
        let b0 = ((w0 * Q12_ONE as i64) / denom).clamp(1, Q12_ONE as i64 - 1) as i32;
        [b0, Q12_ONE - b0]
    }

    /// Advance runtime belief state strictly from realized `@sensorium` observation `obs` after
    /// executing unnamed action `action`! (Never touches `sham_reg`!)
    pub fn observe_and_update(&self, st: &mut PlannerBeliefState, action: usize, obs: &ExpTickObs) {
        if st.depth < EXP_MAX_EXPLORE_DEPTH {
            let bin = self.obs_model[st.prefix_node][action].observe_bin(obs);
            st.belief_q12 = self.bayes_update_bin(st.belief_q12, st.prefix_node, action, bin);
            if st.depth + 1 < EXP_MAX_EXPLORE_DEPTH {
                st.prefix_node = prefix_child(st.prefix_node, action);
            }
            st.depth += 1;
        }
        if action == self.deplete_action {
            st.usage = (st.usage + 1).min(EXP_MAX_USAGE);
        }
    }

    /// Expected physical net payoff (in Q4 units, `16 == 1.0` net flour-eq) of executing one step
    /// of action `a` at usage `u` under cluster `z` and visible runtime pricing `prices`.
    #[inline]
    fn step_reward_q4(&self, z: usize, u: usize, a: usize, prices: &VisiblePriceSpec) -> i64 {
        (self.yield_q4[z][u.min(EXP_MAX_USAGE)][a] as i64) - (prices.action_cost_g(a) as i64 * 16)
    }

    /// Expected total return (in Q4 units) of locking in commitment `(commit_action, commit_count)`
    /// followed by `lowest_cost_action` for `rem_h` ticks under cluster `z` starting from `u`.
    fn commitment_return_for_cluster_q4(
        &self,
        z: usize,
        u: usize,
        rem_h: usize,
        commit_action: usize,
        commit_count: usize,
        prices: &VisiblePriceSpec,
    ) -> i64 {
        let rest_a = prices.lowest_cost_action();
        let k = commit_count.min(rem_h);
        let mut cur_u = u;
        let mut total: i64 = 0;
        for _ in 0..k {
            total += self.step_reward_q4(z, cur_u, commit_action, prices);
            if commit_action == self.deplete_action {
                cur_u = (cur_u + 1).min(EXP_MAX_USAGE);
            }
        }
        for _ in k..rem_h {
            total += self.step_reward_q4(z, cur_u, rest_a, prices);
            if rest_a == self.deplete_action {
                cur_u = (cur_u + 1).min(EXP_MAX_USAGE);
            }
        }
        total
    }

    /// Best irrevocable commitment plan `argmax_{(a_c, k)} E_{z ~ b}[R_commit(z, u, rem_h, a_c, k)]`
    /// under posterior belief `belief_q12` and visible runtime prices `prices`!
    pub fn best_commitment_plan(
        &self,
        belief_q12: [i32; EXP_NUM_CLUSTERS],
        usage: usize,
        rem_h: usize,
        prices: &VisiblePriceSpec,
    ) -> CommitmentPlan {
        if rem_h == 0 {
            return CommitmentPlan {
                commit_action: prices.lowest_cost_action(),
                commit_count: 0,
                expected_value_q4: 0,
            };
        }
        let rest_a = prices.lowest_cost_action();
        let mut best = CommitmentPlan {
            commit_action: rest_a,
            commit_count: 0,
            expected_value_q4: i64::MIN,
        };
        // Evaluate `k = 0` (all rest) once, plus `k = 1..=rem_h` across ALL unnamed actions symmetrically!
        let r0_z0 = self.commitment_return_for_cluster_q4(0, usage, rem_h, rest_a, 0, prices);
        let r0_z1 = self.commitment_return_for_cluster_q4(1, usage, rem_h, rest_a, 0, prices);
        let v0 = (belief_q12[0] as i64 * r0_z0 + belief_q12[1] as i64 * r0_z1) >> 12;
        best.expected_value_q4 = v0;

        for a_c in 0..EXP_NUM_ACTIONS {
            if a_c == rest_a {
                continue;
            }
            for k in 1..=rem_h {
                let rz0 = self.commitment_return_for_cluster_q4(0, usage, rem_h, a_c, k, prices);
                let rz1 = self.commitment_return_for_cluster_q4(1, usage, rem_h, a_c, k, prices);
                let val = (belief_q12[0] as i64 * rz0 + belief_q12[1] as i64 * rz1) >> 12;
                if val > best.expected_value_q4 {
                    best = CommitmentPlan {
                        commit_action: a_c,
                        commit_count: k,
                        expected_value_q4: val,
                    };
                }
            }
        }
        best
    }

    /// Exact generic finite-horizon Bellman / POMDP value function over the learner's OWN learned
    /// model (`depth..=EXP_MAX_EXPLORE_DEPTH`, zero `H` lookup tables, zero simulator forks!).
    fn bellman_value_q4(
        &self,
        depth: usize,
        prefix_node: usize,
        usage: usize,
        belief_q12: [i32; EXP_NUM_CLUSTERS],
        rem_h: usize,
        prices: &VisiblePriceSpec,
    ) -> i64 {
        if rem_h == 0 {
            return 0;
        }
        let v_stop = self
            .best_commitment_plan(belief_q12, usage, rem_h, prices)
            .expected_value_q4;
        if depth >= EXP_MAX_EXPLORE_DEPTH {
            return v_stop;
        }
        let mut best_v = v_stop;
        for a in 0..EXP_NUM_ACTIONS {
            let qa = self.bellman_q_action_q4(depth, prefix_node, usage, belief_q12, rem_h, a, prices);
            if qa > best_v {
                best_v = qa;
            }
        }
        best_v
    }

    /// Exact Bellman action-value `Q(state, a)` in Q4 units for taking exploratory step `a`!
    fn bellman_q_action_q4(
        &self,
        depth: usize,
        prefix_node: usize,
        usage: usize,
        belief_q12: [i32; EXP_NUM_CLUSTERS],
        rem_h: usize,
        action: usize,
        prices: &VisiblePriceSpec,
    ) -> i64 {
        let r0 = self.step_reward_q4(0, usage, action, prices);
        let r1 = self.step_reward_q4(1, usage, action, prices);
        let r_imm = (belief_q12[0] as i64 * r0 + belief_q12[1] as i64 * r1) >> 12;
        if rem_h <= 1 {
            return r_imm;
        }
        let next_u = if action == self.deplete_action {
            (usage + 1).min(EXP_MAX_USAGE)
        } else {
            usage
        };
        let next_node = if depth + 1 < EXP_MAX_EXPLORE_DEPTH {
            prefix_child(prefix_node, action)
        } else {
            prefix_node
        };
        let m = &self.obs_model[prefix_node][action];
        if m.selected_channel.is_none() || m.num_bins <= 1 {
            let v_next =
                self.bellman_value_q4(depth + 1, next_node, next_u, belief_q12, rem_h - 1, prices);
            return r_imm + v_next;
        }

        let mut exp_cont: i64 = 0;
        for bin in 0..m.num_bins {
            let p_o_q12 = ((belief_q12[0] as i64 * m.probs_q12[0][bin] as i64)
                + (belief_q12[1] as i64 * m.probs_q12[1][bin] as i64))
                >> 12;
            if p_o_q12 <= 0 {
                continue;
            }
            let b_post = self.bayes_update_bin(belief_q12, prefix_node, action, bin);
            let v_post =
                self.bellman_value_q4(depth + 1, next_node, next_u, b_post, rem_h - 1, prices);
            exp_cont += (p_o_q12 * v_post) >> 12;
        }
        r_imm + exp_cont
    }

    /// Select the optimal decision at `st` with `rem_h` remaining ticks and visible runtime pricing
    /// `prices` strictly by comparing exact Bellman EVOI (`max_a Q(a) - V_commit(now)`)!
    /// Strictly requires `evoi_q4 > 0` to explore rather than committing immediately.
    pub fn decide(
        &self,
        st: &PlannerBeliefState,
        rem_h: usize,
        prices: &VisiblePriceSpec,
    ) -> PlannerDecision {
        let stop_plan = self.best_commitment_plan(st.belief_q12, st.usage, rem_h, prices);
        if st.depth >= EXP_MAX_EXPLORE_DEPTH || rem_h <= 1 {
            return PlannerDecision::Commit(stop_plan);
        }
        let mut best_a = 0usize;
        let mut best_q = i64::MIN;
        for a in 0..EXP_NUM_ACTIONS {
            let qa = self.bellman_q_action_q4(
                st.depth,
                st.prefix_node,
                st.usage,
                st.belief_q12,
                rem_h,
                a,
                prices,
            );
            if qa > best_q {
                best_q = qa;
                best_a = a;
            }
        }
        let evoi_q4 = best_q - stop_plan.expected_value_q4;
        if evoi_q4 > 0 {
            PlannerDecision::Explore {
                action: best_a,
                q_value_q4: best_q,
                stop_value_q4: stop_plan.expected_value_q4,
                evoi_q4,
            }
        } else {
            PlannerDecision::Commit(stop_plan)
        }
    }

    // ------------------------------------------------------------------------
    // Built-in Active System-ID Baselines (using the EXACT SAME learned model!)
    // ------------------------------------------------------------------------

    /// Baseline A: Myopic 1-step Information-Gain planner (picks `argmax_a I(O_{t+1}; Z | a)` if
    /// `I > 0`, otherwise commits immediately — FAILS on 2-step lagged dye advection because
    /// `I(O_1; Z | a_0) == 0`!).
    pub fn decide_myopic_1step_ig(
        &self,
        st: &PlannerBeliefState,
        rem_h: usize,
        prices: &VisiblePriceSpec,
    ) -> PlannerDecision {
        let stop_plan = self.best_commitment_plan(st.belief_q12, st.usage, rem_h, prices);
        if st.depth >= EXP_MAX_EXPLORE_DEPTH || rem_h <= 1 {
            return PlannerDecision::Commit(stop_plan);
        }
        // Only looks at immediate 1-step conditional MI at `(st.prefix_node, a)`!
        let cur_h = entropy4_q12(&st.belief_q12, EXP_NUM_CLUSTERS);
        if cur_h < 256 {
            return PlannerDecision::Commit(stop_plan);
        }
        let mut best_a = 0usize;
        let mut best_ig = 0i32;
        for a in 0..EXP_NUM_ACTIONS {
            let ig = self.expected_1step_ig_q12(st.prefix_node, a, st.belief_q12);
            if ig > best_ig {
                best_ig = ig;
                best_a = a;
            }
        }
        if best_ig >= 256 {
            PlannerDecision::Explore {
                action: best_a,
                q_value_q4: 0,
                stop_value_q4: stop_plan.expected_value_q4,
                evoi_q4: best_ig as i64,
            }
        } else {
            PlannerDecision::Commit(stop_plan)
        }
    }

    /// Baseline B: Pure Multi-Step Information-Gain (Active System-ID without decision-theoretic
    /// EVOI!) — maximizes 3-step expected Shannon entropy reduction `H(b) - E[H(b_3)]`, regardless
    /// of horizon `H`, visible price, or no-gain commitment structure!
    pub fn decide_multistep_pure_ig(
        &self,
        st: &PlannerBeliefState,
        rem_h: usize,
        prices: &VisiblePriceSpec,
    ) -> PlannerDecision {
        let stop_plan = self.best_commitment_plan(st.belief_q12, st.usage, rem_h, prices);
        if st.depth >= EXP_MAX_EXPLORE_DEPTH || rem_h <= 1 {
            return PlannerDecision::Commit(stop_plan);
        }
        let cur_h = entropy4_q12(&st.belief_q12, EXP_NUM_CLUSTERS);
        if cur_h < 256 {
            return PlannerDecision::Commit(stop_plan);
        }
        let mut best_a = 0usize;
        let mut best_ig = 0i32;
        for a in 0..EXP_NUM_ACTIONS {
            let ig = self.multistep_ig_action_q12(st.depth, st.prefix_node, a, st.belief_q12, rem_h);
            if ig > best_ig {
                best_ig = ig;
                best_a = a;
            }
        }
        if best_ig >= 256 {
            PlannerDecision::Explore {
                action: best_a,
                q_value_q4: 0,
                stop_value_q4: stop_plan.expected_value_q4,
                evoi_q4: best_ig as i64,
            }
        } else {
            PlannerDecision::Commit(stop_plan)
        }
    }

    fn expected_1step_ig_q12(
        &self,
        prefix_node: usize,
        action: usize,
        belief_q12: [i32; EXP_NUM_CLUSTERS],
    ) -> i32 {
        let m = &self.obs_model[prefix_node][action];
        if m.selected_channel.is_none() || m.num_bins <= 1 {
            return 0;
        }
        let h_before = entropy4_q12(&belief_q12, EXP_NUM_CLUSTERS);
        let mut h_after: i64 = 0;
        for bin in 0..m.num_bins {
            let p_o = ((belief_q12[0] as i64 * m.probs_q12[0][bin] as i64)
                + (belief_q12[1] as i64 * m.probs_q12[1][bin] as i64))
                >> 12;
            if p_o <= 0 {
                continue;
            }
            let bp = self.bayes_update_bin(belief_q12, prefix_node, action, bin);
            h_after += (p_o * entropy4_q12(&bp, EXP_NUM_CLUSTERS) as i64) >> 12;
        }
        (h_before - h_after as i32).max(0)
    }

    fn multistep_ig_action_q12(
        &self,
        depth: usize,
        prefix_node: usize,
        action: usize,
        belief_q12: [i32; EXP_NUM_CLUSTERS],
        rem_h: usize,
    ) -> i32 {
        let ig_now = self.expected_1step_ig_q12(prefix_node, action, belief_q12);
        if depth + 1 >= EXP_MAX_EXPLORE_DEPTH || rem_h <= 1 {
            return ig_now;
        }
        let next_node = prefix_child(prefix_node, action);
        let m = &self.obs_model[prefix_node][action];
        if m.selected_channel.is_none() || m.num_bins <= 1 {
            let mut best_next = 0i32;
            for a2 in 0..EXP_NUM_ACTIONS {
                best_next = best_next.max(self.multistep_ig_action_q12(
                    depth + 1,
                    next_node,
                    a2,
                    belief_q12,
                    rem_h - 1,
                ));
            }
            return best_next;
        }
        let mut exp_future: i64 = 0;
        for bin in 0..m.num_bins {
            let p_o = ((belief_q12[0] as i64 * m.probs_q12[0][bin] as i64)
                + (belief_q12[1] as i64 * m.probs_q12[1][bin] as i64))
                >> 12;
            if p_o <= 0 {
                continue;
            }
            let bp = self.bayes_update_bin(belief_q12, prefix_node, action, bin);
            let mut best_next = 0i32;
            for a2 in 0..EXP_NUM_ACTIONS {
                best_next = best_next.max(self.multistep_ig_action_q12(
                    depth + 1,
                    next_node,
                    a2,
                    bp,
                    rem_h - 1,
                ));
            }
            exp_future += (p_o * best_next as i64) >> 12;
        }
        ig_now + exp_future as i32
    }
}
