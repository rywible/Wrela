//! Phase 41 (§4.4.5) Offline Zero-Text Stage-0 `SsmJepaPrior` Miner.
//!
//! Distills unlabeled 24D `sensorium[a]` + raw `body_21` action trajectories
//! into a certified pure-integer `SsmJepaPrior` (0 <= A_q15 <= 32700) using:
//! - Exact pure-integer WHT-8 + E8 lane encoding matching `std/ssm_jepa.Wrela`,
//! - Pure-integer EMA target encoder with exact per-parameter remainder carry,
//! - Doubled Huber latent objective across horizons k in {1, 4, 16},
//! - Strict provenance & non-collapse certification rejecting text-contaminated
//!   datasets, out-of-range SSM coefficients, or constant/collapsed encoders.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const LATENT_DIM: usize = 8;
pub const MAX_A_Q15: i32 = 32_700;

/// One unlabeled Stage-0 physics observation step (raw 24D sensorium + raw body_21 action).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stage0Step {
    pub tick: u32,
    pub sensorium: [i32; 24],
    pub action: i32,
    pub reset_boundary: bool,
}

/// Content-free Stage-0 dataset bundle with checked provenance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stage0Dataset {
    pub seed: u64,
    pub text_tokens: u64,
    pub teaching_channels: u64,
    pub steps: Vec<Stage0Step>,
}

/// Non-collapse and held-out evaluation witnesses for `SsmJepaPriorCert`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollapseWitness {
    pub min_lane_variance: i64,
    pub mean_spread: i64,
    pub effective_active_lanes: usize,
    pub heldout_huber_prior: i64,
    pub heldout_huber_constant: i64,
}

/// Certified zero-text pure-integer `SsmJepaPrior`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SsmJepaPrior {
    pub a_q15: i32,
    pub b_q15: i32,
    pub residual_w_q12: [i32; LATENT_DIM],
    pub ema_target_xi: [i32; LATENT_DIM],
    pub ema_target_rem: [i32; LATENT_DIM],
    pub text_tokens: u64,
    pub dataset_sha256: String,
    pub witness: CollapseWitness,
}

/// Exact match with `SsmJepa__e8_quantize_lane` in `cartridges/std/ssm_jepa.Wrela`.
#[inline]
pub fn e8_quantize_lane(x: i32) -> i32 {
    let c = x.clamp(-8192, 8191);
    let bias = if c >= 0 { 2 } else { -2 };
    ((c + bias) >> 2).clamp(-2048, 2047)
}

/// Exact match with `SsmJepa__encode_sensorium_8` in `cartridges/std/ssm_jepa.Wrela`.
pub fn encode_sensorium_8(s: &[i32; 24]) -> [i32; LATENT_DIM] {
    let d = s[8].clamp(-512, 512);
    let fl = s[14] & 15;
    [
        e8_quantize_lane(s[0] + (d >> 1)),
        e8_quantize_lane(s[1] - (d >> 2)),
        e8_quantize_lane(s[2] + (fl << 4)),
        e8_quantize_lane(s[3] - (fl << 3)),
        e8_quantize_lane(s[4] + (s[0] >> 2)),
        e8_quantize_lane(s[5] - (s[1] >> 2)),
        e8_quantize_lane(s[6] + (s[2] >> 2)),
        e8_quantize_lane(s[7] - (s[3] >> 2)),
    ]
}

/// Exact match with `SsmJepa__ssm_lane_step` (S4 bounds: 0 <= A_q15 <= 32700).
#[inline]
pub fn ssm_lane_step(h: i32, u: i32, a_q15: i32, b_q15: i32) -> i32 {
    let a = a_q15.clamp(0, MAX_A_Q15) as i64;
    let b = b_q15.clamp(-MAX_A_Q15, MAX_A_Q15) as i64;
    let rec = (i64::from(h.clamp(-32768, 32767)) * a) >> 15;
    let drv = (i64::from(u.clamp(-32768, 32767)) * b) >> 15;
    (rec + drv).clamp(-32768, 32767) as i32
}

/// Pure-integer EMA target encoder step carrying exact remainder per parameter:
/// `xi_new = xi + floor((theta - xi + rem) / 256)`.
#[inline]
pub fn ema_step(xi: i32, theta: i32, rem: i32) -> (i32, i32) {
    let diff = theta.clamp(-32768, 32767) - xi.clamp(-32768, 32767) + rem.clamp(0, 255);
    let q = diff >> 8;
    let xi_new = (xi + q).clamp(-32768, 32767);
    let rem_new = diff - (q << 8);
    (xi_new, rem_new)
}

/// Exact match with `SsmJepa__predict_latent_k`.
#[inline]
pub fn predict_latent_k(h: i32, action: i32, w_res_q12: i32, a_q15: i32, k: i32) -> i32 {
    let pred_a = a_q15.clamp(24576, MAX_A_Q15);
    let act_drv = if action == 8 {
        16
    } else if action == 4 {
        -16
    } else {
        (action & 7) << 1
    };
    let base1 = ssm_lane_step(h, act_drv, pred_a, 4096);
    let base4 = ssm_lane_step(base1, act_drv, pred_a, 6144);
    let base16 = ssm_lane_step(base4, act_drv, pred_a, 8192);
    let raw = if k <= 1 {
        base1
    } else if k <= 4 {
        base4
    } else {
        base16
    };
    let res = (i64::from(w_res_q12.clamp(-4096, 4096)) * i64::from(h.clamp(-2048, 2047))) >> 12;
    (i64::from(raw) + res).clamp(-32768, 32767) as i32
}

/// Exact match with `SsmJepa__huber_doubled`.
#[inline]
pub fn huber_doubled(err: i32, delta: i32) -> i64 {
    let d = i64::from(delta.clamp(1, 1024));
    let ae = i64::from(err.abs().clamp(0, 4096));
    if ae <= d {
        ae * ae
    } else {
        2 * d * ae - d * d
    }
}

/// Exact match with `SsmJepa__latent_spread`.
#[inline]
pub fn latent_spread(z: &[i32; LATENT_DIM]) -> i32 {
    let lo = *z.iter().min().unwrap_or(&0);
    let hi = *z.iter().max().unwrap_or(&0);
    hi - lo
}

fn dataset_digest(ds: &Stage0Dataset) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"ssm-jepa-stage0-v1");
    hasher.update(ds.seed.to_le_bytes());
    hasher.update(ds.text_tokens.to_le_bytes());
    hasher.update(ds.teaching_channels.to_le_bytes());
    for step in &ds.steps {
        hasher.update(step.tick.to_le_bytes());
        hasher.update(step.action.to_le_bytes());
        hasher.update([u8::from(step.reset_boundary)]);
        for lane in step.sensorium {
            hasher.update(lane.to_le_bytes());
        }
    }
    format!("{:x}", hasher.finalize())
}

/// Certify a candidate `SsmJepaPrior` (rejects out-of-range A_q15, text contamination,
/// or collapsed/worse-than-constant encoders).
pub fn verify_prior_cert(prior: &SsmJepaPrior) -> Result<(), String> {
    if prior.text_tokens != 0 {
        return Err(format!(
            "SsmJepaPriorCert rejected text-contaminated corpus (text_tokens={})",
            prior.text_tokens
        ));
    }
    if !(0..=MAX_A_Q15).contains(&prior.a_q15) {
        return Err(format!(
            "SsmJepaPriorCert rejected out-of-range A_q15={} (must be in [0, {MAX_A_Q15}])",
            prior.a_q15
        ));
    }
    if prior.b_q15.abs() > MAX_A_Q15 {
        return Err(format!(
            "SsmJepaPriorCert rejected out-of-range B_q15={}",
            prior.b_q15
        ));
    }
    if prior.witness.mean_spread <= 0
        || prior.witness.effective_active_lanes < 2
        || prior.witness.min_lane_variance <= 0
    {
        return Err(format!(
            "SsmJepaPriorCert rejected collapsed encoder (spread={}, active_lanes={}, min_var={})",
            prior.witness.mean_spread,
            prior.witness.effective_active_lanes,
            prior.witness.min_lane_variance
        ));
    }
    if prior.witness.heldout_huber_prior >= prior.witness.heldout_huber_constant {
        return Err(format!(
            "SsmJepaPriorCert rejected non-improving prior (prior={} >= constant={})",
            prior.witness.heldout_huber_prior, prior.witness.heldout_huber_constant
        ));
    }
    Ok(())
}

/// Evaluate a candidate `(a_q15, b_q15, w_res)` on a causal slice of encoded trajectories
/// starting from warm causal state `h_init` without crossing reset boundaries, across horizons `k in {1, 4}`.
fn eval_slice_huber(
    latents: &[[i32; LATENT_DIM]],
    steps: &[Stage0Step],
    h_init: [i32; LATENT_DIM],
    a_q15: i32,
    b_q15: i32,
    w_res: &[i32; LATENT_DIM],
) -> (i64, [i32; LATENT_DIM]) {
    let mut h = h_init;
    let mut total = 0i64;
    for t in 0..latents.len() {
        if steps[t].reset_boundary {
            h = [0; LATENT_DIM];
        }
        for lane in 0..LATENT_DIM {
            h[lane] = ssm_lane_step(h[lane], latents[t][lane], a_q15, b_q15);
        }
        for &horizon in &[1usize, 4usize] {
            if t + horizon < latents.len()
                && !(t + 1..=t + horizon).any(|k| steps[k].reset_boundary)
            {
                for lane in 0..LATENT_DIM {
                    let pred =
                        predict_latent_k(h[lane], steps[t].action, w_res[lane], a_q15, horizon as i32);
                    total += huber_doubled(latents[t + horizon][lane] - pred, 64);
                }
            }
        }
    }
    (total, h)
}

/// Distill a certified zero-text `SsmJepaPrior` from Stage-0 unlabeled physics rollouts.
/// Splits trajectories strictly into 60% train / 20% validation / 20% untouched held-out evaluation.
pub fn distill_stage0_prior(ds: &Stage0Dataset) -> Result<SsmJepaPrior, String> {
    if ds.text_tokens != 0 || ds.teaching_channels != 0 {
        return Err(format!(
            "refusing contaminated Stage-0 dataset (text_tokens={}, teaching_channels={})",
            ds.text_tokens, ds.teaching_channels
        ));
    }
    if ds.steps.len() < 30 {
        return Err(format!(
            "insufficient Stage-0 rollout length ({} < 30)",
            ds.steps.len()
        ));
    }
    for step in &ds.steps {
        if !(0..=20).contains(&step.action) {
            return Err(format!("non-body_21 action {} at tick {}", step.action, step.tick));
        }
    }

    let latents: Vec<[i32; LATENT_DIM]> = ds
        .steps
        .iter()
        .map(|s| encode_sensorium_8(&s.sensorium))
        .collect();

    let n = latents.len();
    let train_end = (n * 6) / 10;
    let val_end = (n * 8) / 10;
    let train_z = &latents[..train_end];
    let train_s = &ds.steps[..train_end];
    let val_z = &latents[train_end..val_end];
    let val_s = &ds.steps[train_end..val_end];
    let test_z = &latents[val_end..];
    let test_s = &ds.steps[val_end..];

    // Grid search over S4-legal decay rates A_q15 in [4096, 32700] with unit-DC-gain
    // input coupling B_q15 = clamp(32768 - A_q15, 1, 32700) plus optional gain factors,
    // running straight-through integer residual updates on train and selecting strictly
    // on the disjoint validation split.
    let candidates_a = [4096, 8192, 16384, 24576, 28672, 30720];
    let mut best_val = i64::MAX;
    let mut best_cfg = (16384i32, 16384i32, [0i32; LATENT_DIM]);

    for &a_q15 in &candidates_a {
        let unit_b = (32768 - a_q15).clamp(1, MAX_A_Q15);
        for &b_q15 in &[unit_b, (unit_b >> 1).max(1), (unit_b + (unit_b >> 2)).min(MAX_A_Q15)] {
            let mut w_res = [0i32; LATENT_DIM];
            let mut h_train_end = [0i32; LATENT_DIM];
            for _epoch in 0..8 {
                let mut h = [0i32; LATENT_DIM];
                for t in 0..train_z.len().saturating_sub(1) {
                    if train_s[t].reset_boundary || train_s[t + 1].reset_boundary {
                        h = [0; LATENT_DIM];
                        continue;
                    }
                    for lane in 0..LATENT_DIM {
                        h[lane] = ssm_lane_step(h[lane], train_z[t][lane], a_q15, b_q15);
                        let pred =
                            predict_latent_k(h[lane], train_s[t].action, w_res[lane], a_q15, 1);
                        let err = (train_z[t + 1][lane] - pred).clamp(-1024, 1024);
                        let grad = (i64::from(err) * i64::from(h[lane].clamp(-512, 512))) >> 11;
                        w_res[lane] = (w_res[lane] + grad.clamp(-64, 64) as i32).clamp(-4096, 4096);
                    }
                }
                h_train_end = h;
            }
            let (val_loss, _h_val) = eval_slice_huber(val_z, val_s, h_train_end, a_q15, b_q15, &w_res);
            if val_loss < best_val {
                best_val = val_loss;
                best_cfg = (a_q15, b_q15, w_res);
            }
        }
    }

    // Compute pure-integer EMA target state with exact remainder carry over train+val,
    // carrying strictly causal forward SSM state into the untouched held-out test slice.
    let (a_q15, b_q15, w_res) = best_cfg;
    let mut ema_xi = [0i32; LATENT_DIM];
    let mut ema_rem = [0i32; LATENT_DIM];
    let mut h = [0i32; LATENT_DIM];
    for t in 0..val_end {
        if ds.steps[t].reset_boundary {
            h = [0; LATENT_DIM];
        }
        for lane in 0..LATENT_DIM {
            h[lane] = ssm_lane_step(h[lane], latents[t][lane], a_q15, b_q15);
            if t < train_end {
                let (xi_n, rem_n) = ema_step(ema_xi[lane], h[lane], ema_rem[lane]);
                ema_xi[lane] = xi_n;
                ema_rem[lane] = rem_n;
            }
        }
    }

    // Untouched held-out evaluation vs constant-mean encoder baseline + non-collapse witnesses.
    let (heldout_huber_prior, _h_test) =
        eval_slice_huber(test_z, test_s, h, a_q15, b_q15, &w_res);

    let mut lane_means = [0i64; LATENT_DIM];
    for z in train_z {
        for lane in 0..LATENT_DIM {
            lane_means[lane] += i64::from(z[lane]);
        }
    }
    for m in &mut lane_means {
        *m /= train_z.len().max(1) as i64;
    }

    let mut heldout_huber_constant = 0i64;
    for t in 0..test_z.len() {
        for &horizon in &[1usize, 4usize] {
            if t + horizon < test_z.len()
                && !(t + 1..=t + horizon).any(|k| test_s[k].reset_boundary)
            {
                for lane in 0..LATENT_DIM {
                    let err = test_z[t + horizon][lane] - lane_means[lane] as i32;
                    heldout_huber_constant += huber_doubled(err, 64);
                }
            }
        }
    }

    let mut lane_vars = [0i64; LATENT_DIM];
    for z in test_z {
        for lane in 0..LATENT_DIM {
            let diff = i64::from(z[lane]) - lane_means[lane];
            lane_vars[lane] += diff * diff;
        }
    }
    for v in &mut lane_vars {
        *v /= test_z.len().max(1) as i64;
    }
    let min_lane_variance = *lane_vars.iter().min().unwrap_or(&0);
    let effective_active_lanes = lane_vars.iter().filter(|&&v| v > 0).count();
    let mean_spread = test_z
        .iter()
        .map(|z| i64::from(latent_spread(z)))
        .sum::<i64>()
        / test_z.len().max(1) as i64;

    let prior = SsmJepaPrior {
        a_q15,
        b_q15,
        residual_w_q12: w_res,
        ema_target_xi: ema_xi,
        ema_target_rem: ema_rem,
        text_tokens: ds.text_tokens,
        dataset_sha256: dataset_digest(ds),
        witness: CollapseWitness {
            min_lane_variance,
            mean_spread,
            effective_active_lanes,
            heldout_huber_prior,
            heldout_huber_constant,
        },
    };
    verify_prior_cert(&prior)?;
    Ok(prior)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_stage0_physics(len: usize, collapsed: bool) -> Stage0Dataset {
        let mut steps = Vec::with_capacity(len);
        let mut z_pos = 16i32;
        let mut vel = 4i32;
        for t in 0..len {
            let action = if z_pos < 80 { 8 } else { 4 };
            if action == 8 {
                vel = (vel + 2).min(12);
            } else {
                vel = (vel - 2).max(-12);
            }
            z_pos = (z_pos + vel).clamp(0, 128);
            let mut sensorium = [0i32; 24];
            if !collapsed {
                let d = 128 - z_pos;
                sensorium[0] = d * 6;
                sensorium[1] = vel * 24 + d * 2;
                sensorium[2] = (z_pos - 64) * 5;
                sensorium[3] = (d - 48) * 4;
                sensorium[4] = z_pos * 4;
                sensorium[5] = -vel * 18;
                sensorium[6] = (d & 63) * 6;
                sensorium[7] = (z_pos & 31) * 8;
                sensorium[8] = d;
                sensorium[14] = 3 | if d <= 48 { 4 } else { 0 };
            }
            steps.push(Stage0Step {
                tick: t as u32,
                sensorium,
                action,
                reset_boundary: false,
            });
        }
        Stage0Dataset {
            seed: 41_445,
            text_tokens: 0,
            teaching_channels: 0,
            steps,
        }
    }

    #[test]
    fn distills_certified_zero_text_prior_and_rejects_contamination_collapse_and_bounds() {
        let ds = synthetic_stage0_physics(120, false);
        let prior = distill_stage0_prior(&ds).expect("clean Stage-0 physics must certify");
        assert!(prior.a_q15 >= 0 && prior.a_q15 <= MAX_A_Q15);
        assert_eq!(prior.text_tokens, 0);
        assert!(
            prior.witness.heldout_huber_prior < prior.witness.heldout_huber_constant,
            "prior must beat constant baseline on untouched held-out split"
        );
        assert_eq!(prior.witness.effective_active_lanes, LATENT_DIM);

        // Negative control 1: text contamination rejected.
        let mut dirty_text = ds.clone();
        dirty_text.text_tokens = 1;
        assert!(distill_stage0_prior(&dirty_text).is_err());

        // Negative control 2: collapsed constant sensorium rejected.
        let collapsed = synthetic_stage0_physics(120, true);
        assert!(distill_stage0_prior(&collapsed).is_err());

        // Negative control 3: out-of-range A_q15 (> 32700 or < 0) rejected by verifier.
        let mut bad_hi = prior.clone();
        bad_hi.a_q15 = 32_701;
        assert!(verify_prior_cert(&bad_hi).is_err());
        let mut bad_lo = prior.clone();
        bad_lo.a_q15 = -1;
        assert!(verify_prior_cert(&bad_lo).is_err());
    }

    #[test]
    fn ema_remainder_carry_conserves_exact_step_sum() {
        let mut xi = 0i32;
        let mut rem = 0i32;
        for _ in 0..256 {
            (xi, rem) = ema_step(xi, 1, rem);
        }
        // With exact remainder carry, 256 steps toward target=1 advance xi by exactly 1
        // (unlike naive floor truncation which stalls permanently at 0!).
        assert_eq!(xi, 1);
        assert_eq!(rem, 0);
    }
}
