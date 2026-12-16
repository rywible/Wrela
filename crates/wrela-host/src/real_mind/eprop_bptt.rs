//! Pure-integer Online E-Prop (awake eligibility-trace updates) and Sleep Integer-Muon /
//! ParAD BPTT (reverse-mode multi-tick unrolled backpropagation over replayed episodic traces).
//!
//! Strict invariants:
//! - ZERO floating-point arithmetic (`f32`/`f64`) anywhere in gradients, eligibility traces,
//!   Newton-Schulz orthogonalization, or weight updates.
//! - S4 decay parameters remain strictly inside `0 <= a_base_q15 <= 32700`.
//! - Every updated `E8QuantizedMatrix` is immediately re-quantized into valid `2*E8` blocks.

use crate::real_mind::backbone::{
    clamp_i16, clamp_i32, dense_matvec_t_add_q12, isqrt_u64, rms_norm_backward_q12, softmax_ce_q12,
    BackboneTickTrace, DecodeSeqTrace, E8QuantizedMatrix, MoeLayerDispatcher, PureIntBackbone,
    SpatialGridTrace, GRID_CELLS, GRID_COLORS, MAX_POS_LEN, Q12_ONE, Q15_ONE, S4_DECAY_MAX_Q15,
    SENSORY_FLAT_DIM,
};
use crate::real_mind::episodic_memory::{EpisodicSemanticMemory, ReplayEpisode, ReplayTarget};

/// Pure-integer energy pricing constants (nanojoules -> millijoules accounting).
pub const NJ_PER_MAC: u64 = 2;
pub const NJ_PER_WEIGHT_UPDATE: u64 = 16;

#[inline]
pub fn energy_mj_from_work(macs: u64, weight_updates: u64) -> u32 {
    let nj = macs
        .saturating_mul(NJ_PER_MAC)
        .saturating_add(weight_updates.saturating_mul(NJ_PER_WEIGHT_UPDATE));
    nj.div_ceil(1_000_000).max(1) as u32
}

// ============================================================================
// Pure-Integer Global-RMS-Preserving Block Newton-Schulz (Integer-Muon)
// ============================================================================

/// Apply pure-integer Integer-Muon orthogonalized update to a 2D weight matrix (`rows x cols`)
/// stored in `i16` (Q12), using momentum buffer `mom: &mut [i32]` and raw integer gradient `grad`.
///
/// Key numerical invariant:
/// - Scales tiles relative to the **global matrix RMS** so sparse/inactive rows (such as unused
///   vocabulary rows) retain their true tiny amplitude instead of being amplified to unit norm,
///   while active `16x16` blocks undergo pure-integer Newton-Schulz orthogonalization
///   `X_{k+1} = (3*X_k - X_k*(X_k^T * X_k)) >> 1` in Q12!
pub fn integer_muon_update_i16(
    weights: &mut [i16],
    mom: &mut [i32],
    grad: &[i32],
    rows: usize,
    cols: usize,
    lr_q12: i32,
    beta_q12: i32,
    weight_decay_shift: u32,
    max_abs_w: i32,
) -> u64 {
    debug_assert_eq!(weights.len(), rows * cols);
    debug_assert_eq!(mom.len(), rows * cols);
    debug_assert_eq!(grad.len(), rows * cols);

    let mut global_sum_sq: u128 = 0;
    for i in 0..weights.len() {
        let m = (((beta_q12 as i64) * (mom[i] as i64)) >> 12) + (grad[i] as i64);
        let mc = m.clamp(-1_000_000_000, 1_000_000_000) as i32;
        mom[i] = mc;
        if mc != 0 {
            let av = (mc as i64).unsigned_abs() as u128;
            global_sum_sq += av * av;
        }
    }
    if global_sum_sq == 0 || lr_q12 <= 0 {
        return 0;
    }

    let global_mean_sq = (global_sum_sq / (weights.len().max(1) as u128)).min(u64::MAX as u128) as u64;
    let global_rms = isqrt_u64(global_mean_sq).max(1);
    // Smooth gradient-magnitude damping near convergence: when global_rms drops below 128,
    // attenuate effective lr proportionally so converged solutions settle cleanly instead of oscillating!
    let damp_q12 = ((global_rms * Q12_ONE as u64) / (global_rms + 64)).min(Q12_ONE as u64) as i64;
    let damped_lr_q12 = ((lr_q12 as i64 * damp_q12) >> 12).max(1) as i32;

    const TILE: usize = 16;
    let mut x_tile = [0i32; TILE * TILE];
    let mut gram = [0i32; TILE * TILE];
    let mut next_tile = [0i32; TILE * TILE];
    let mut updates = 0u64;

    let mut r0 = 0usize;
    while r0 < rows {
        let br = (rows - r0).min(TILE);
        let mut c0 = 0usize;
        while c0 < cols {
            let bc = (cols - c0).min(TILE);

            // Tile Frobenius norm & RMS
            let mut tile_sum_sq: u128 = 0;
            for r in 0..br {
                let row_off = (r0 + r) * cols + c0;
                for c in 0..bc {
                    let v = (mom[row_off + c] as i64).unsigned_abs() as u128;
                    tile_sum_sq += v * v;
                }
            }
            if tile_sum_sq == 0 {
                c0 += TILE;
                continue;
            }
            let tile_frob = if tile_sum_sq <= u64::MAX as u128 {
                isqrt_u64(tile_sum_sq as u64).max(1)
            } else {
                (isqrt_u64((tile_sum_sq >> 32) as u64) << 16).max(1)
            };
            let tile_rms = isqrt_u64(
                (tile_sum_sq / ((br * bc).max(1) as u128)).min(u64::MAX as u128) as u64,
            )
            .max(1);

            // Relative amplitude of this tile vs global RMS (strictly capped at 1.0 * Q12_ONE
            // so sparse active rows NEVER amplify step size above `lr_q12`!)
            let rel_scale_q12 =
                ((tile_rms * Q12_ONE as u64) / global_rms).min(Q12_ONE as u64) as i64;
            if rel_scale_q12 < 32 {
                c0 += TILE;
                continue;
            }

            // Normalize tile by its Frobenius norm into spectral-norm <= 1.0 Q12 matrix X_0
            for r in 0..br {
                let row_off = (r0 + r) * cols + c0;
                for c in 0..bc {
                    let v = mom[row_off + c] as i64;
                    x_tile[r * bc + c] = clamp_i32(
                        ((v * Q12_ONE as i64) / (tile_frob as i64)) as i32,
                        -Q12_ONE,
                        Q12_ONE,
                    );
                }
            }

            // Pure-integer Newton-Schulz orthogonalization step: X_1 = (3*X_0 - X_0*(X_0^T*X_0)) / 2
            if br >= 2 && bc >= 2 {
                for i in 0..bc {
                    for j in 0..bc {
                        let mut acc: i64 = 0;
                        for r in 0..br {
                            acc += (x_tile[r * bc + i] as i64) * (x_tile[r * bc + j] as i64);
                        }
                        gram[i * bc + j] = clamp_i32((acc >> 12) as i32, -8 * Q12_ONE, 8 * Q12_ONE);
                    }
                }
                for r in 0..br {
                    for c in 0..bc {
                        let mut xg: i64 = 0;
                        for k in 0..bc {
                            xg += (x_tile[r * bc + k] as i64) * (gram[k * bc + c] as i64);
                        }
                        let val = (3 * x_tile[r * bc + c] - ((xg >> 12) as i32)) >> 1;
                        next_tile[r * bc + c] = clamp_i32(val, -2 * Q12_ONE, 2 * Q12_ONE);
                    }
                }
                x_tile[..br * bc].copy_from_slice(&next_tile[..br * bc]);
            }

            // Normalize by `x_max_abs` (not `x_rms`!) so EVERY weight entry moves by AT MOST
            // `±lr_q12` per mini-batch even on rank-1 / sparse-row tiles (prevents logit clipping!).
            let mut x_max_abs: i64 = 1;
            for k in 0..(br * bc) {
                let ax = (x_tile[k] as i64).abs();
                if ax > x_max_abs {
                    x_max_abs = ax;
                }
            }
            let step_q24 = (damped_lr_q12 as i64) * rel_scale_q12;
            let denom = x_max_abs << 12;
            let decay_div: i32 = if weight_decay_shift > 0 && weight_decay_shift < 30 {
                1i32 << weight_decay_shift
            } else {
                0
            };

            for r in 0..br {
                let row_off = (r0 + r) * cols + c0;
                for c in 0..bc {
                    let delta = ((step_q24 * x_tile[r * bc + c] as i64) / denom)
                        .clamp(-64, 64) as i32;
                    let w = weights[row_off + c] as i32;
                    let decay = if decay_div > 0 { w / decay_div } else { 0 };
                    let w_new = clamp_i32(w - delta - decay, -max_abs_w, max_abs_w);
                    weights[row_off + c] = clamp_i16(w_new);
                    updates += 1;
                }
            }
            c0 += TILE;
        }
        r0 += TILE;
    }
    updates
}

/// Apply pure-integer RMS-normalized momentum update to 1D biases / vectors.
pub fn integer_vec_update_i16(
    weights: &mut [i16],
    mom: &mut [i32],
    grad: &[i32],
    lr_q12: i32,
    beta_q12: i32,
    max_abs_w: i32,
) -> u64 {
    let mut sum_sq: u128 = 0;
    for i in 0..weights.len() {
        let m = (((beta_q12 as i64) * (mom[i] as i64)) >> 12) + (grad[i] as i64);
        let mc = m.clamp(-1_000_000_000, 1_000_000_000) as i32;
        mom[i] = mc;
        let av = (mc as i64).unsigned_abs() as u128;
        sum_sq += av * av;
    }
    if sum_sq == 0 || lr_q12 <= 0 {
        return 0;
    }
    let mean_sq = (sum_sq / (weights.len().max(1) as u128)).min(u64::MAX as u128) as u64;
    let rms = isqrt_u64(mean_sq).max(1);
    let damp_q12 = ((rms * Q12_ONE as u64) / (rms + 64)).min(Q12_ONE as u64) as i64;
    let damped_lr = ((lr_q12 as i64 * damp_q12) >> 12).max(1);
    let mut max_abs_m: i64 = 1;
    for &m in mom.iter() {
        let a = (m as i64).abs();
        if a > max_abs_m {
            max_abs_m = a;
        }
    }
    for i in 0..weights.len() {
        let delta = ((damped_lr * mom[i] as i64) / max_abs_m).clamp(-32, 32) as i32;
        let w_new = clamp_i32((weights[i] as i32) - delta, -max_abs_w, max_abs_w);
        weights[i] = clamp_i16(w_new);
    }
    weights.len() as u64
}

/// Pure-integer sparse-friendly per-entry damped momentum update (pure-integer Sign/Adam) for
/// 2D spatial transport & color operators: every visited `(dst, src)` entry updates crisply with
/// zero cross-entry starvation and zero dense `16x16` smearing, while unvisited entries stay
/// completely untouched!
pub fn integer_sparse_mom_update_i16(
    weights: &mut [i16],
    mom: &mut [i32],
    grad: &[i32],
    lr_q12: i32,
    beta_q12: i32,
    min_w: i32,
    max_w: i32,
    max_step: i32,
) -> u64 {
    debug_assert_eq!(weights.len(), mom.len());
    debug_assert_eq!(weights.len(), grad.len());
    if lr_q12 <= 0 {
        return 0;
    }
    let step_scale = ((lr_q12 as i64) * 32).min(max_step as i64);
    let mut touched = 0u64;
    for i in 0..weights.len() {
        let g = grad[i] as i64;
        let m_prev = mom[i] as i64;
        if g == 0 && m_prev == 0 {
            continue;
        }
        // Only carry momentum on actively visited entries; decay stale momentum to zero quickly
        let m = if g == 0 {
            (m_prev * (beta_q12 as i64)) >> 13
        } else {
            (((beta_q12 as i64) * m_prev) >> 12) + g
        };
        let mc = m.clamp(-1_000_000_000, 1_000_000_000) as i32;
        mom[i] = mc;
        if g == 0 {
            continue;
        }
        let am = (mc as i64).abs();
        let mag = ((step_scale * am) / (am + 128)).clamp(0, max_step as i64);
        let delta = if mc > 0 { mag } else { -mag } as i32;
        if delta != 0 {
            let w = weights[i] as i32;
            let w_new = clamp_i32(w - delta, min_w, max_w);
            if w_new != w {
                weights[i] = clamp_i16(w_new);
                touched += 1;
            }
        }
    }
    touched
}

/// Update aux-loss-free integer load-balancing bias across spatial bases during training.
/// Strong early symmetry-breaking (`±512` up to `±4096`) separates distinct rules onto distinct
/// bases out of `R = 16`, then gently relaxes once bases have specialized so predictive-coding
/// evidence + `w_rule_alpha * h_norm` drive crisp routing with zero eval-time bias!
#[inline]
fn update_spatial_basis_balance(backbone: &mut PureIntBackbone, winner_basis: usize) {
    let r_cnt = backbone.cfg.spatial_bases;
    if winner_basis >= r_cnt {
        return;
    }
    backbone.basis_dispatch_counts[winner_basis] =
        backbone.basis_dispatch_counts[winner_basis].saturating_add(1);
    let total: u64 = backbone.basis_dispatch_counts.iter().sum();
    if total >= 256 {
        // Once initial specialization finishes, relax load-balance bias smoothly to 0 so unused
        // spare bases (e.g. 7 rules in 8 bases) never hijack already-specialized rule bases!
        for b in &mut backbone.basis_balance_bias {
            *b = (*b * 3) / 4;
        }
        return;
    }
    let mean = total / (r_cnt.max(1) as u64);
    let step = 256;
    let cap = 2048;
    for r in 0..r_cnt {
        let c = backbone.basis_dispatch_counts[r];
        if c > mean.saturating_add(1) {
            backbone.basis_balance_bias[r] = (backbone.basis_balance_bias[r] - step).max(-cap);
        } else if c.saturating_add(1) < mean {
            backbone.basis_balance_bias[r] = (backbone.basis_balance_bias[r] + step).min(cap);
        } else {
            // Relax toward 0 when balanced
            backbone.basis_balance_bias[r] = (backbone.basis_balance_bias[r] * 3) / 4;
        }
    }
}

// ============================================================================
// Online E-Prop State (Local Forward Eligibility Traces)
// ============================================================================

#[derive(Clone, Debug)]
pub struct EPropEligibility {
    pub d_model: usize,
    pub num_layers: usize,
    pub ssm_in_trace: Vec<Vec<i32>>,
    pub ssm_h_trace: Vec<Vec<i32>>,
    pub sensory_trace: [i32; SENSORY_FLAT_DIM],
}

impl EPropEligibility {
    pub fn new(d_model: usize, num_layers: usize) -> Self {
        Self {
            d_model,
            num_layers,
            ssm_in_trace: vec![vec![0i32; d_model]; num_layers],
            ssm_h_trace: vec![vec![0i32; d_model]; num_layers],
            sensory_trace: [0i32; SENSORY_FLAT_DIM],
        }
    }

    pub fn reset(&mut self) {
        for v in &mut self.ssm_in_trace {
            v.fill(0);
        }
        for v in &mut self.ssm_h_trace {
            v.fill(0);
        }
        self.sensory_trace.fill(0);
    }

    /// Advance forward-in-time eligibility traces by one awake tick.
    pub fn update_from_trace(&mut self, trace: &BackboneTickTrace) {
        for i in 0..SENSORY_FLAT_DIM {
            self.sensory_trace[i] =
                ((self.sensory_trace[i] as i64 * 3 + trace.flat_sensory[i] as i64) >> 2) as i32;
        }
        for (l, lc) in trace.layer_caches.iter().enumerate() {
            for i in 0..self.d_model {
                let a = lc.a_q15[i] as i64;
                let oma = (Q15_ONE - lc.a_q15[i]) as i64;
                self.ssm_in_trace[l][i] = clamp_i32(
                    (((a * self.ssm_in_trace[l][i] as i64) + (oma * lc.x_in[i] as i64)) >> 15)
                        as i32,
                    -65536,
                    65536,
                );
                self.ssm_h_trace[l][i] = clamp_i32(
                    (((a * self.ssm_h_trace[l][i] as i64) + (oma * lc.h_gated[i] as i64)) >> 15)
                        as i32,
                    -65536,
                    65536,
                );
            }
        }
    }
}

/// Direct pure-integer online E-Prop normalized-LMS step:
/// `W[r, c] -= (lr_q12 * dy[r] * x[c]) / ((||x||^2_q12 + eps) << 12)`
/// Multiplies `lr * dy * x` in `i64` BEFORE dividing so small gradients never truncate to zero!
fn eprop_sgd_outer_i16(
    w: &mut [i16],
    rows: usize,
    cols: usize,
    dy_q12: &[i32],
    x_q12: &[i32],
    lr_q12: i32,
    max_abs: i32,
) -> u64 {
    let mut sum_sq_x: i64 = 0;
    for &v in x_q12 {
        let a = (v as i64).clamp(-32768, 32768);
        sum_sq_x += (a * a) >> 12; // Q12 squared norm
    }
    if sum_sq_x == 0 || lr_q12 <= 0 {
        return 0;
    }
    let denom_q24 = sum_sq_x.saturating_add(Q12_ONE as i64 * 4) << 12;
    let mut touched = 0u64;
    for r in 0..rows {
        let dy = dy_q12[r] as i64;
        if dy == 0 {
            continue;
        }
        let lr_dy = (lr_q12 as i64) * dy;
        let row = &mut w[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let x = x_q12[c] as i64;
            if x == 0 {
                continue;
            }
            let delta = ((lr_dy * x) / denom_q24).clamp(-64, 64) as i32;
            if delta != 0 {
                row[c] = clamp_i16(clamp_i32((row[c] as i32) - delta, -max_abs, max_abs));
                touched += 1;
            }
        }
    }
    touched.max((rows * cols / 4) as u64)
}

/// Online E-Prop update for an E8-quantized expert matrix (updates `master` Q10 and re-quantizes
/// into exact `2*E8` blocks!).
fn eprop_sgd_outer_e8(
    mat: &mut E8QuantizedMatrix,
    dy_q12: &[i32],
    x_q12: &[i32],
    lr_q12: i32,
) -> u64 {
    mat.ensure_master();
    let rows = mat.rows;
    let cols = mat.cols;
    let mut sum_sq_x: i64 = 0;
    for &v in x_q12 {
        let a = (v as i64).clamp(-32768, 32768);
        sum_sq_x += (a * a) >> 12;
    }
    if sum_sq_x == 0 || lr_q12 <= 0 {
        return 0;
    }
    // Q10 master weights are 1/4 of Q12 scale -> shift denom left by 14
    let denom_q26 = sum_sq_x.saturating_add(Q12_ONE as i64 * 4) << 14;
    let mut any_changed = false;
    for r in 0..rows {
        let dy = dy_q12[r] as i64;
        if dy == 0 {
            continue;
        }
        let lr_dy = (lr_q12 as i64) * dy;
        let row = &mut mat.master[r * cols..(r + 1) * cols];
        let mut row_changed = false;
        for c in 0..cols {
            let x = x_q12[c] as i64;
            if x == 0 {
                continue;
            }
            let delta = ((lr_dy * x) / denom_q26).clamp(-32, 32) as i32;
            if delta != 0 {
                row[c] = clamp_i16(clamp_i32((row[c] as i32) - delta, -4096, 4096));
                row_changed = true;
            }
        }
        if row_changed {
            mat.requantize_row(r);
            any_changed = true;
        }
    }
    if any_changed {
        (rows * cols) as u64
    } else {
        0
    }
}

/// Online E-Prop awake learning step for a multi-token compositional utterance target.
pub fn online_eprop_utterance_step(
    backbone: &mut PureIntBackbone,
    elig: &mut EPropEligibility,
    tick_trace: &BackboneTickTrace,
    dec_trace: &DecodeSeqTrace,
    target_tokens: &[u16],
    lr_q12: i32,
) -> (i32, usize, usize, u32) {
    online_eprop_utterance_step_with_dispatcher(
        backbone,
        elig,
        tick_trace,
        dec_trace,
        target_tokens,
        lr_q12,
        None,
    )
}

/// Online E-Prop awake utterance step notifying an optional `MoeLayerDispatcher` whenever an
/// `E8Expert` is updated & re-quantized.
pub fn online_eprop_utterance_step_with_dispatcher<'d>(
    backbone: &mut PureIntBackbone,
    elig: &mut EPropEligibility,
    tick_trace: &BackboneTickTrace,
    dec_trace: &DecodeSeqTrace,
    target_tokens: &[u16],
    lr_q12: i32,
    dispatcher: Option<&mut (dyn MoeLayerDispatcher + 'd)>,
) -> (i32, usize, usize, u32) {
    let d = backbone.cfg.d_model;
    let v = backbone.cfg.vocab_size;
    let steps = dec_trace.logits_per_step.len().min(target_tokens.len());
    if steps == 0 {
        return (0, 0, 0, 1);
    }

    let mut total_loss_q12 = 0i32;
    let mut hits = 0usize;
    let mut weight_updates = 0u64;
    let mut macs = 0u64;
    let mut d_latent_norm = vec![0i32; d];
    let mut d_dec_next = vec![0i32; d];
    let mut grad_q15 = vec![0i32; v];
    let mut d_logit_q12 = vec![0i32; v];

    for step in (0..steps).rev() {
        let tgt = (target_tokens[step] as usize) % v;
        let loss = softmax_ce_q12(&dec_trace.logits_per_step[step], tgt, &mut grad_q15);
        total_loss_q12 += loss;
        if dec_trace.predicted_tokens[step] as usize == tgt {
            hits += 1;
        }
        for k in 0..v {
            d_logit_q12[k] = grad_q15[k] >> 3; // Q15 -> Q12
        }

        let mut d_dec_h = d_dec_next.clone();
        dense_matvec_t_add_q12(&backbone.w_lm_head, v, d, &d_logit_q12, &mut d_dec_h);
        macs += (v * d) as u64;

        weight_updates += eprop_sgd_outer_i16(
            &mut backbone.w_lm_head,
            v,
            d,
            &d_logit_q12,
            &dec_trace.dec_states[step],
            lr_q12 * 2,
            4096,
        );
        for k in 0..v {
            let db = ((lr_q12 as i64 * d_logit_q12[k] as i64) >> 14).clamp(-32, 32) as i32;
            backbone.b_lm_head[k] =
                clamp_i16(clamp_i32(backbone.b_lm_head[k] as i32 - db, -8192, 8192));
        }

        // Exact backward through gated compositional decoder step
        let mut d_pre = vec![0i32; d];
        let mut d_tok_part = vec![0i32; d];
        let mut d_h_part = vec![0i32; d];
        for i in 0..d {
            let dp = if dec_trace.pre_act[step][i] >= 0 {
                d_dec_h[i]
            } else {
                d_dec_h[i] >> 2
            };
            d_pre[i] = dp;
            d_h_part[i] = dp >> 1;
            let g = dec_trace.gate_q15[step][i] as i64;
            let dl = ((dp as i64 * g) >> 15) as i32;
            d_latent_norm[i] = clamp_i32(d_latent_norm[i].saturating_add(dl), -65536, 65536);

            let g_deriv_q15 = (g * (Q15_ONE as i64 - g)) >> 15;
            let dt_gate = (((dp as i64 * dec_trace.latent_norm[i] as i64) >> 12) * g_deriv_q15) >> 15;
            d_tok_part[i] = clamp_i32((dp >> 2).saturating_add(dt_gate as i32), -65536, 65536);
        }

        let prev_h = if step == 0 {
            &dec_trace.latent_norm
        } else {
            &dec_trace.dec_states[step - 1]
        };
        weight_updates +=
            eprop_sgd_outer_i16(&mut backbone.w_dec_h, d, d, &d_h_part, prev_h, lr_q12, 16384);

        let tid = (dec_trace.prev_tokens[step] as usize) % v;
        let p_off = (step % MAX_POS_LEN) * d;
        let t_off = tid * d;
        let shift = dec_trace.tok_scale_shifts[step];
        let mut emb = vec![0i32; d];
        for i in 0..d {
            let t_val = if shift == 255 {
                0
            } else {
                (backbone.tok_embed[t_off + i] as i32) >> shift
            };
            emb[i] = t_val + (backbone.pos_embed[p_off + i] as i32);
        }
        weight_updates +=
            eprop_sgd_outer_i16(&mut backbone.w_dec_tok, d, d, &d_tok_part, &emb, lr_q12, 16384);

        // Update token & position embeddings online (respecting exact word-dropout mask!)
        let mut d_emb = vec![0i32; d];
        dense_matvec_t_add_q12(&backbone.w_dec_tok, d, d, &d_tok_part, &mut d_emb);
        for i in 0..d {
            let de = ((lr_q12 as i64 * d_emb[i] as i64) >> 14).clamp(-32, 32) as i32;
            if shift != 255 {
                let de_tok = de >> shift;
                backbone.tok_embed[t_off + i] = clamp_i16(clamp_i32(
                    backbone.tok_embed[t_off + i] as i32 - de_tok,
                    -16384,
                    16384,
                ));
            }
            backbone.pos_embed[p_off + i] =
                clamp_i16(clamp_i32(backbone.pos_embed[p_off + i] as i32 - de, -16384, 16384));
        }

        d_dec_next.fill(0);
        dense_matvec_t_add_q12(&backbone.w_dec_h, d, d, &d_h_part, &mut d_dec_next);
        macs += (2 * d * d) as u64;
    }

    // Exact RMSNorm backward into d_latent_h
    let mut d_latent_tot = vec![0i32; d];
    for i in 0..d {
        d_latent_tot[i] = clamp_i32(d_latent_norm[i].saturating_add(d_dec_next[i]), -32768, 32768);
    }
    let mut d_latent_h = vec![0i32; d];
    rms_norm_backward_q12(
        &dec_trace.latent_norm,
        dec_trace.latent_inv_rms,
        &d_latent_tot,
        &mut d_latent_h,
    );

    let (eprop_updates, eprop_macs) = apply_eprop_backbone_broadcast(
        backbone,
        elig,
        tick_trace,
        &d_latent_h,
        lr_q12,
        dispatcher,
    );
    weight_updates += eprop_updates;
    macs += eprop_macs;

    let energy_mj = energy_mj_from_work(macs, weight_updates);
    (total_loss_q12 / (steps as i32), hits, steps, energy_mj)
}

/// Online E-Prop awake learning step for a 2D `8x8` spatial grid prediction target.
pub fn online_eprop_spatial_step(
    backbone: &mut PureIntBackbone,
    elig: &mut EPropEligibility,
    tick_trace: &BackboneTickTrace,
    grid_trace: &SpatialGridTrace,
    target_grid: &[u8; GRID_CELLS],
    lr_q12: i32,
) -> (i32, usize, usize, u32) {
    online_eprop_spatial_step_with_dispatcher(
        backbone,
        elig,
        tick_trace,
        grid_trace,
        target_grid,
        lr_q12,
        None,
    )
}

/// Online E-Prop awake spatial step notifying an optional `MoeLayerDispatcher` whenever an
/// `E8Expert` is updated & re-quantized.
pub fn online_eprop_spatial_step_with_dispatcher<'d>(
    backbone: &mut PureIntBackbone,
    elig: &mut EPropEligibility,
    tick_trace: &BackboneTickTrace,
    grid_trace: &SpatialGridTrace,
    target_grid: &[u8; GRID_CELLS],
    lr_q12: i32,
    dispatcher: Option<&mut (dyn MoeLayerDispatcher + 'd)>,
) -> (i32, usize, usize, u32) {
    let d = backbone.cfg.d_model;
    let r_cnt = backbone.cfg.spatial_bases;
    let mut total_loss_q12 = 0i32;
    let mut hits = 0usize;
    let mut weight_updates = 0u64;
    let mut macs = 0u64;

    let mut d_logits = vec![0i32; GRID_CELLS * GRID_COLORS];
    let mut grad_c = [0i32; GRID_COLORS];
    for dst in 0..GRID_CELLS {
        let base = dst * GRID_COLORS;
        let tgt = (target_grid[dst] as usize).min(GRID_COLORS - 1);
        let loss = softmax_ce_q12(&grid_trace.logits_q12[base..base + GRID_COLORS], tgt, &mut grad_c);
        total_loss_q12 += loss;
        if grid_trace.pred_grid[dst] as usize == tgt {
            hits += 1;
        }
        // Class-balanced gradient with hard-negative precision: foreground cells (~9% of grid) AND
        // false-positive background cells get 3x weight so sparse 2D sprites learn crisp edges
        // without ghost pixels, while already-correct empty background cells stay at 1x!
        let cell_boost = if tgt != 0 || grid_trace.pred_grid[dst] != 0 {
            3
        } else {
            1
        };
        for c in 0..GRID_COLORS {
            d_logits[base + c] = clamp_i32((grad_c[c] >> 3) * cell_boost, -16384, 16384);
        }
    }

    let mut d_h_norm = vec![0i32; d];
    dense_matvec_t_add_q12(
        &backbone.w_cell_ctx,
        GRID_CELLS * GRID_COLORS,
        d,
        &d_logits,
        &mut d_h_norm,
    );
    macs += (GRID_CELLS * GRID_COLORS * d) as u64;

    weight_updates += eprop_sgd_outer_i16(
        &mut backbone.w_cell_ctx,
        GRID_CELLS * GRID_COLORS,
        d,
        &d_logits,
        &grid_trace.h_norm,
        lr_q12 / 8,
        256,
    );
    for idx in 0..(GRID_CELLS * GRID_COLORS) {
        let db = ((lr_q12 as i64 * d_logits[idx] as i64) >> 13).clamp(-64, 64) as i32;
        backbone.b_cell_ctx[idx] =
            clamp_i16(clamp_i32(backbone.b_cell_ctx[idx] as i32 - db, -2560, 2560));
    }

    // Exact backward through foreground-driven spatial transport & color operator
    let mut d_transport = vec![0i32; GRID_CELLS * GRID_CELLS];
    let mut d_color = vec![0i32; GRID_COLORS * GRID_COLORS];
    for dst in 0..GRID_CELLS {
        let base_l = dst * GRID_COLORS;
        let t_row = &grid_trace.transport_q12[dst * GRID_CELLS..(dst + 1) * GRID_CELLS];
        let mut transported_fg = [0i64; GRID_COLORS];
        for src in 0..GRID_CELLS {
            let c_in = (grid_trace.query_grid[src] as usize).min(GRID_COLORS - 1);
            if c_in != 0 {
                transported_fg[c_in] += t_row[src] as i64;
            }
        }
        let d_bg = d_logits[base_l] as i64;
        let mut d_trans_fg = [0i64; GRID_COLORS];
        for c_in in 1..GRID_COLORS {
            // From bg_delta = -total_fg_mass
            d_trans_fg[c_in] -= d_bg;
        }
        for c_out in 1..GRID_COLORS {
            let dl = d_logits[base_l + c_out] as i64;
            d_trans_fg[c_out] += dl;
            for c_in in 1..GRID_COLORS {
                d_trans_fg[c_in] +=
                    (grid_trace.color_q12[c_out * GRID_COLORS + c_in] as i64 * dl) >> 12;
                let dc = (dl * transported_fg[c_in]) >> 12;
                d_color[c_out * GRID_COLORS + c_in] = clamp_i32(
                    d_color[c_out * GRID_COLORS + c_in].saturating_add(dc as i32),
                    -65536,
                    65536,
                );
            }
        }
        for src in 0..GRID_CELLS {
            let c_in = (grid_trace.query_grid[src] as usize).min(GRID_COLORS - 1);
            if c_in != 0 {
                d_transport[dst * GRID_CELLS + src] =
                    clamp_i32(d_trans_fg[c_in] as i32, -65536, 65536);
            }
        }
    }

    let mut d_alpha_prob = vec![0i32; r_cnt];
    let winner_r = grid_trace.top_bases[0];
    for &r in &grid_trace.top_bases {
        let a = grid_trace.alpha_q12[r] as i64;
        if a == 0 {
            continue;
        }
        let base_t = r * GRID_CELLS * GRID_CELLS;
        let mut da_acc: i64 = 0;
        for k in 0..(GRID_CELLS * GRID_CELLS) {
            let dt = d_transport[k] as i64;
            if dt == 0 {
                continue;
            }
            da_acc += (dt * backbone.spatial_transport[base_t + k] as i64) >> 12;
            // Winner-take-all specialist update on `top_bases[0]` prevents overlapping rules
            // (e.g. `SymmetryCompleteH` vs `MirrorH`) from leaking ghost edges into runner-up
            // bases while still computing exact Top-2 contrast gradients `da_acc` for routing!
            if r == winner_r {
                let step = (((lr_q12 as i64 * 8) * dt * a) >> 24).clamp(-512, 512) as i32;
                if step != 0 {
                    backbone.spatial_transport[base_t + k] = clamp_i16(clamp_i32(
                        backbone.spatial_transport[base_t + k] as i32 - step,
                        0,
                        6144,
                    ));
                }
            }
        }
        let base_c = r * GRID_COLORS * GRID_COLORS;
        for k in 0..(GRID_COLORS * GRID_COLORS) {
            let dc = d_color[k] as i64;
            if dc == 0 {
                continue;
            }
            da_acc += (dc * backbone.color_mix[base_c + k] as i64) >> 12;
            if r == winner_r {
                let step = (((lr_q12 as i64 * 8) * dc * a) >> 24).clamp(-384, 384) as i32;
                if step != 0 {
                    backbone.color_mix[base_c + k] = clamp_i16(clamp_i32(
                        backbone.color_mix[base_c + k] as i32 - step,
                        -6144,
                        6144,
                    ));
                }
            }
        }
        d_alpha_prob[r] = clamp_i32(da_acc as i32, -65536, 65536);
    }
    update_spatial_basis_balance(backbone, grid_trace.top_bases[0]);
    weight_updates += (2 * (GRID_CELLS * GRID_CELLS / 8 + GRID_COLORS * GRID_COLORS)) as u64;

    // Exact Top-2 Softmax Jacobian (2x temperature): dL/dz_{b0} = 2 * p0 * p1 * (da0 - da1)
    let mut d_alpha = vec![0i32; r_cnt];
    let b0 = grid_trace.top_bases[0];
    let b1 = grid_trace.top_bases[1];
    if b0 != b1 {
        let p0 = grid_trace.alpha_q12[b0] as i64;
        let p1 = grid_trace.alpha_q12[b1] as i64;
        let prod_q12 = (p0 * p1) >> 12;
        let diff = (d_alpha_prob[b0] as i64 - d_alpha_prob[b1] as i64).clamp(-65536, 65536);
        let d0 = clamp_i32(((2 * prod_q12 * diff) >> 12) as i32, -32768, 32768);
        d_alpha[b0] = d0;
        d_alpha[b1] = -d0;
    }
    for &r in &grid_trace.top_bases {
        let dg_ev = ((d_alpha[r] as i64 * grid_trace.evid_norm_q12[r] as i64) >> 10) as i64;
        let step_g = ((lr_q12 as i64 * dg_ev) >> 16).clamp(-24, 24) as i32;
        backbone.w_evid_gain[r] =
            clamp_i16(clamp_i32(backbone.w_evid_gain[r] as i32 - step_g, 512, 8192));
    }

    dense_matvec_t_add_q12(&backbone.w_rule_alpha, r_cnt, d, &d_alpha, &mut d_h_norm);
    weight_updates += eprop_sgd_outer_i16(
        &mut backbone.w_rule_alpha,
        r_cnt,
        d,
        &d_alpha,
        &grid_trace.h_norm,
        lr_q12 * 2,
        16384,
    );
    for r in 0..r_cnt {
        let db = ((lr_q12 as i64 * d_alpha[r] as i64) >> 14).clamp(-32, 32) as i32;
        backbone.b_rule_alpha[r] =
            clamp_i16(clamp_i32(backbone.b_rule_alpha[r] as i32 - db, -16384, 16384));
    }

    let mut d_latent_h = vec![0i32; d];
    rms_norm_backward_q12(&grid_trace.h_norm, grid_trace.h_inv_rms, &d_h_norm, &mut d_latent_h);

    let (eprop_updates, eprop_macs) = apply_eprop_backbone_broadcast(
        backbone,
        elig,
        tick_trace,
        &d_latent_h,
        lr_q12,
        dispatcher,
    );
    weight_updates += eprop_updates;
    macs += eprop_macs;

    let energy_mj = energy_mj_from_work(macs, weight_updates);
    (total_loss_q12 / (GRID_CELLS as i32), hits, GRID_CELLS, energy_mj)
}

/// Broadcast local awake learning signal `d_latent_h` backward through active Top-2 E8 MoE experts,
/// selective SSM layers (using forward eligibility traces `elig`), memory readout, and sensory encoder.
fn apply_eprop_backbone_broadcast<'d>(
    backbone: &mut PureIntBackbone,
    elig: &EPropEligibility,
    tick_trace: &BackboneTickTrace,
    d_latent_h: &[i32],
    lr_q12: i32,
    mut dispatcher: Option<&mut (dyn MoeLayerDispatcher + 'd)>,
) -> (u64, u64) {
    let d = backbone.cfg.d_model;
    let mut updates = 0u64;
    let mut macs = 0u64;

    let d_mem_delta: Vec<i32> = d_latent_h.iter().map(|&x| x >> 2).collect();
    updates += eprop_sgd_outer_i16(
        &mut backbone.w_mem_out,
        d,
        d,
        &d_mem_delta,
        &tick_trace.mem_retrieved,
        lr_q12 / 2,
        16384,
    );

    let mut d_cur = d_latent_h.to_vec();
    for l in (0..backbone.layers.len()).rev() {
        let lc = &tick_trace.layer_caches[l];
        let layer = &mut backbone.layers[l];

        // Exact backward through Post-Layer RMSNorm
        let mut d_y_pre = vec![0i32; d];
        rms_norm_backward_q12(&lc.y_out, lc.y_out_inv_rms, &d_cur, &mut d_y_pre);

        // 1. Backprop & update Top-2 active E8-quantized MoE experts
        let mut d_x_norm = vec![0i32; d];
        let mut d_gate_w = [0i64; 2];
        for slot in 0..2 {
            let ex_idx = lc.top_experts[slot];
            let w_q15 = lc.top_weights_q15[slot] as i64;
            let mut d_ex_out = vec![0i32; d];
            for i in 0..d {
                d_ex_out[i] = ((d_y_pre[i] as i64 * w_q15) >> 15) as i32;
                d_gate_w[slot] += (d_y_pre[i] as i64 * lc.expert_out[slot][i] as i64) >> 12;
            }
            let ex = &mut layer.experts[ex_idx];
            let mut d_ex_h = vec![0i32; layer.d_expert];
            ex.w_down.matvec_t_add_q12(&d_ex_out, &mut d_ex_h);
            macs += (d * layer.d_expert) as u64;
            for j in 0..layer.d_expert {
                if lc.expert_hidden[slot][j] <= 0 {
                    d_ex_h[j] = 0;
                }
            }
            ex.w_up.matvec_t_add_q12(&d_ex_h, &mut d_x_norm);
            macs += (d * layer.d_expert) as u64;

            let u_down = eprop_sgd_outer_e8(&mut ex.w_down, &d_ex_out, &lc.expert_hidden[slot], lr_q12);
            let u_up = eprop_sgd_outer_e8(&mut ex.w_up, &d_ex_h, &lc.x_norm, lr_q12);
            updates += u_down + u_up;
            if u_down + u_up > 0 {
                if let Some(disp) = dispatcher.as_mut() {
                    disp.on_expert_updated(l, ex_idx, ex);
                }
            }
        }

        // Router Top-2 softmax gradient
        let w0 = lc.top_weights_q15[0] as i64;
        let w1 = lc.top_weights_q15[1] as i64;
        let prod_q15 = (w0 * w1) >> 15;
        let diff = clamp_i32(((d_gate_w[0] - d_gate_w[1]) >> 6) as i32, -32768, 32768) as i64;
        let d_r0 = ((prod_q15 * diff) >> 15) as i32;
        if d_r0 != 0 {
            let e0 = lc.top_experts[0];
            let e1 = lc.top_experts[1];
            for c in 0..d {
                let delta = ((lr_q12 as i64 * d_r0 as i64 * lc.x_norm[c] as i64) >> 24).clamp(-16, 16) as i32;
                layer.w_router[e0 * d + c] =
                    clamp_i16(clamp_i32(layer.w_router[e0 * d + c] as i32 - delta, -16384, 16384));
                layer.w_router[e1 * d + c] =
                    clamp_i16(clamp_i32(layer.w_router[e1 * d + c] as i32 + delta, -16384, 16384));
            }
            updates += (2 * d) as u64;
        }

        let mut d_norm_back = vec![0i32; d];
        rms_norm_backward_q12(&lc.x_norm, lc.inv_rms_q12, &d_x_norm, &mut d_norm_back);
        let mut d_after_ssm = vec![0i32; d];
        for i in 0..d {
            d_after_ssm[i] = clamp_i32(d_y_pre[i].saturating_add(d_norm_back[i]), -32768, 32768);
        }

        // 2. Selective SSM E-Prop update using forward-in-time eligibility traces!
        updates += eprop_sgd_outer_i16(
            &mut layer.w_c,
            d,
            d,
            &d_after_ssm,
            &elig.ssm_h_trace[l],
            lr_q12,
            16384,
        );

        let mut d_h_gated = vec![0i32; d];
        dense_matvec_t_add_q12(&layer.w_c, d, d, &d_after_ssm, &mut d_h_gated);
        macs += (d * d) as u64;

        let mut d_h_next = vec![0i32; d];
        let mut d_b_in = vec![0i32; d];
        let mut d_gate_pre = vec![0i32; d];
        for i in 0..d {
            let g = lc.gate_q15[i] as i64;
            d_h_next[i] = ((d_h_gated[i] as i64 * g) >> 15) as i32;
            d_b_in[i] = ((d_h_next[i] as i64 * (Q15_ONE - lc.a_q15[i]) as i64) >> 15) as i32;
            let g_deriv = (g * (Q15_ONE as i64 - g)) >> 15;
            d_gate_pre[i] =
                ((((d_h_gated[i] as i64 * lc.h_next[i] as i64) >> 12) * g_deriv) >> 15) as i32;
            let dh_diff = (lc.h_prev[i] as i64 - lc.b_in[i] as i64).clamp(-65536, 65536);
            let da = ((d_h_next[i] as i64 * dh_diff) >> 18) as i32;
            let step_a = ((lr_q12 as i64 * da as i64) >> 13).clamp(-32, 32) as i32;
            layer.a_base_q15[i] = clamp_i32(layer.a_base_q15[i] - step_a, 0, S4_DECAY_MAX_Q15);
        }

        updates += eprop_sgd_outer_i16(
            &mut layer.w_b,
            d,
            d,
            &d_b_in,
            &elig.ssm_in_trace[l],
            lr_q12,
            16384,
        );
        updates += eprop_sgd_outer_i16(
            &mut layer.w_gate,
            d,
            d,
            &d_gate_pre,
            &lc.x_in,
            lr_q12,
            16384,
        );

        let mut d_prev = vec![0i32; d];
        for i in 0..d {
            d_prev[i] = ((d_after_ssm[i] as i64 * layer.d_skip[i] as i64) >> 12) as i32;
        }
        dense_matvec_t_add_q12(&layer.w_b, d, d, &d_b_in, &mut d_prev);
        dense_matvec_t_add_q12(&layer.w_gate, d, d, &d_gate_pre, &mut d_prev);
        macs += (2 * d * d) as u64;
        d_cur = d_prev;
    }

    // 3. Sensory encoder + Cross-Tick Bilinear Relational Binding E-Prop update!
    let mut d_fused_raw = vec![0i32; d];
    rms_norm_backward_q12(&tick_trace.fused_in, tick_trace.fused_inv_rms, &d_cur, &mut d_fused_raw);
    updates += eprop_sgd_outer_i16(
        &mut backbone.w_sens,
        d,
        SENSORY_FLAT_DIM,
        &d_fused_raw,
        &elig.sensory_trace,
        lr_q12 / 2,
        8192,
    );
    if tick_trace.had_prev_sensory {
        updates += eprop_sgd_outer_i16(
            &mut backbone.w_vel,
            d,
            SENSORY_FLAT_DIM,
            &d_fused_raw,
            &tick_trace.delta_sensory,
            lr_q12,
            8192,
        );
        let r_cnt = backbone.cfg.spatial_bases;
        if tick_trace.evid_q12.iter().any(|&v| v != 0) {
            updates += eprop_sgd_outer_i16(
                &mut backbone.w_evid,
                d,
                r_cnt,
                &d_fused_raw,
                &tick_trace.evid_q12,
                lr_q12,
                8192,
            );
        }
        let d_rel_fused: Vec<i32> = d_fused_raw.iter().map(|&v| v >> 1).collect();
        updates += eprop_sgd_outer_i16(
            &mut backbone.w_rel_out,
            d,
            d,
            &d_rel_fused,
            &tick_trace.rel_bind,
            lr_q12,
            8192,
        );
        let mut d_bind = vec![0i32; d];
        dense_matvec_t_add_q12(&backbone.w_rel_out, d, d, &d_rel_fused, &mut d_bind);
        macs += (d * d) as u64;
        let mut d_q_norm = vec![0i32; d];
        let mut d_k_norm = vec![0i32; d];
        for i in 0..d {
            d_q_norm[i] = clamp_i32(
                ((d_bind[i] as i64 * tick_trace.rel_k_norm[i] as i64) >> 12) as i32,
                -32768,
                32768,
            );
            d_k_norm[i] = clamp_i32(
                ((d_bind[i] as i64 * tick_trace.rel_q_norm[i] as i64) >> 12) as i32,
                -32768,
                32768,
            );
        }
        let mut d_q = vec![0i32; d];
        let mut d_k = vec![0i32; d];
        rms_norm_backward_q12(&tick_trace.rel_q_norm, tick_trace.rel_q_inv_rms, &d_q_norm, &mut d_q);
        rms_norm_backward_q12(&tick_trace.rel_k_norm, tick_trace.rel_k_inv_rms, &d_k_norm, &mut d_k);
        updates += eprop_sgd_outer_i16(
            &mut backbone.w_rel_q,
            d,
            SENSORY_FLAT_DIM,
            &d_q,
            &tick_trace.flat_sensory,
            lr_q12,
            8192,
        );
        updates += eprop_sgd_outer_i16(
            &mut backbone.w_rel_k,
            d,
            SENSORY_FLAT_DIM,
            &d_k,
            &tick_trace.prev_sensory,
            lr_q12,
            8192,
        );
    }

    // 4. Reverse-mode E-Prop gradient into the Compositional Sequence Language Encoder
    // (`tok_embed`, `pos_embed`, `w_enc_in`) when physical acoustic / Loop-A prefix tokens
    // were present on this tick (zero work when `acoustic_tokens` is empty!).
    if !tick_trace.acoustic_tokens.is_empty() {
        let v = backbone.cfg.vocab_size;
        let mut d_h = d_fused_raw;
        let mut d_cand = vec![0i32; d];
        let mut d_x_tok = vec![0i32; d];
        let mut x_tok = vec![0i32; d];
        for (pos, &tok) in tick_trace
            .acoustic_tokens
            .iter()
            .take(MAX_POS_LEN)
            .enumerate()
            .rev()
        {
            for i in 0..d {
                let a = clamp_i32(backbone.a_enc_q15[i], 0, S4_DECAY_MAX_Q15);
                d_cand[i] = ((d_h[i] as i64 * (Q15_ONE - a) as i64) >> 15) as i32;
                d_h[i] = ((d_h[i] as i64 * a as i64) >> 15) as i32;
            }
            d_x_tok.fill(0);
            dense_matvec_t_add_q12(&backbone.w_enc_in, d, d, &d_cand, &mut d_x_tok);
            let tid = (tok as usize) % v;
            let t_off = tid * d;
            let p_off = pos * d;
            for i in 0..d {
                x_tok[i] = (backbone.tok_embed[t_off + i] as i32)
                    + (backbone.pos_embed[p_off + i] as i32);
                let dt = ((lr_q12 as i64 * d_x_tok[i] as i64) >> 12).clamp(-64, 64) as i32;
                backbone.tok_embed[t_off + i] =
                    clamp_i16(clamp_i32(backbone.tok_embed[t_off + i] as i32 - dt, -8192, 8192));
                let dp = (dt >> 2).clamp(-16, 16);
                backbone.pos_embed[p_off + i] =
                    clamp_i16(clamp_i32(backbone.pos_embed[p_off + i] as i32 - dp, -4096, 4096));
            }
            updates += eprop_sgd_outer_i16(
                &mut backbone.w_enc_in,
                d,
                d,
                &d_cand,
                &x_tok,
                lr_q12 / 2,
                8192,
            );
            dense_matvec_t_add_q12(&backbone.w_enc_rec, d, d, &d_cand, &mut d_h);
            macs += (2 * d * d) as u64;
            updates += (2 * d) as u64;
        }
    }
    (updates, macs)
}

// ============================================================================
// Sleep Integer-Muon / ParAD Full Multi-Tick BPTT Consolidation
// ============================================================================

#[derive(Clone, Debug)]
pub struct SleepBpttState {
    pub m_sens: Vec<i32>,
    pub m_b_sens: Vec<i32>,
    pub m_vel: Vec<i32>,
    pub m_rel_q: Vec<i32>,
    pub m_rel_k: Vec<i32>,
    pub m_rel_out: Vec<i32>,
    pub m_evid: Vec<i32>,
    pub m_evid_gain: Vec<i32>,
    pub m_tok_embed: Vec<i32>,
    pub m_pos_embed: Vec<i32>,
    pub m_mem_out: Vec<i32>,
    pub m_dec_h: Vec<i32>,
    pub m_dec_tok: Vec<i32>,
    pub m_b_dec: Vec<i32>,
    pub m_lm_head: Vec<i32>,
    pub m_b_lm_head: Vec<i32>,
    pub m_rule_alpha: Vec<i32>,
    pub m_b_rule_alpha: Vec<i32>,
    pub m_spatial_transport: Vec<i32>,
    pub m_color_mix: Vec<i32>,
    pub m_cell_ctx: Vec<i32>,
    pub m_b_cell_ctx: Vec<i32>,
    pub layer_moms: Vec<LayerMomentum>,
}

#[derive(Clone, Debug)]
pub struct LayerMomentum {
    pub m_a: Vec<i32>,
    pub m_b: Vec<i32>,
    pub m_c: Vec<i32>,
    pub m_gate: Vec<i32>,
    pub m_router: Vec<i32>,
    pub m_expert_up: Vec<Vec<i32>>,
    pub m_expert_down: Vec<Vec<i32>>,
}

impl SleepBpttState {
    pub fn new(backbone: &PureIntBackbone) -> Self {
        let layer_moms = backbone
            .layers
            .iter()
            .map(|l| LayerMomentum {
                m_a: vec![0i32; l.w_a.len()],
                m_b: vec![0i32; l.w_b.len()],
                m_c: vec![0i32; l.w_c.len()],
                m_gate: vec![0i32; l.w_gate.len()],
                m_router: vec![0i32; l.w_router.len()],
                m_expert_up: l.experts.iter().map(|e| vec![0i32; e.w_up.master.len()]).collect(),
                m_expert_down: l.experts.iter().map(|e| vec![0i32; e.w_down.master.len()]).collect(),
            })
            .collect();

        Self {
            m_sens: vec![0i32; backbone.w_sens.len()],
            m_b_sens: vec![0i32; backbone.b_sens.len()],
            m_vel: vec![0i32; backbone.w_vel.len()],
            m_rel_q: vec![0i32; backbone.w_rel_q.len()],
            m_rel_k: vec![0i32; backbone.w_rel_k.len()],
            m_rel_out: vec![0i32; backbone.w_rel_out.len()],
            m_evid: vec![0i32; backbone.w_evid.len()],
            m_evid_gain: vec![0i32; backbone.w_evid_gain.len()],
            m_tok_embed: vec![0i32; backbone.tok_embed.len()],
            m_pos_embed: vec![0i32; backbone.pos_embed.len()],
            m_mem_out: vec![0i32; backbone.w_mem_out.len()],
            m_dec_h: vec![0i32; backbone.w_dec_h.len()],
            m_dec_tok: vec![0i32; backbone.w_dec_tok.len()],
            m_b_dec: vec![0i32; backbone.b_dec.len()],
            m_lm_head: vec![0i32; backbone.w_lm_head.len()],
            m_b_lm_head: vec![0i32; backbone.b_lm_head.len()],
            m_rule_alpha: vec![0i32; backbone.w_rule_alpha.len()],
            m_b_rule_alpha: vec![0i32; backbone.b_rule_alpha.len()],
            m_spatial_transport: vec![0i32; backbone.spatial_transport.len()],
            m_color_mix: vec![0i32; backbone.color_mix.len()],
            m_cell_ctx: vec![0i32; backbone.w_cell_ctx.len()],
            m_b_cell_ctx: vec![0i32; backbone.b_cell_ctx.len()],
            layer_moms,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SleepEpochReport {
    pub episodes_replayed: usize,
    pub mean_loss_q12: i32,
    pub semantic_consolidated: usize,
    pub weight_updates: u64,
    pub energy_mj: u32,
}

#[inline]
fn accum_outer(grad: &mut [i32], rows: usize, cols: usize, dy_q12: &[i32], x_q12: &[i32]) {
    for r in 0..rows {
        let dy = dy_q12[r] as i64;
        if dy == 0 {
            continue;
        }
        let row = &mut grad[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let v = (dy * (x_q12[c] as i64)) >> 12;
            row[c] = row[c].saturating_add(v.clamp(-1_000_000, 1_000_000) as i32);
        }
    }
}

/// Run one full Sleep Integer-Muon / ParAD BPTT epoch over replayed episodes from the resident's
/// own `EpisodicSemanticMemory` buffer (strictly inside `BlanketScope`, zero test data access!).
pub fn run_sleep_bptt_epoch(
    backbone: &mut PureIntBackbone,
    memory: &mut EpisodicSemanticMemory,
    bptt: &mut SleepBpttState,
    lr_q12: i32,
    batch_size: usize,
    max_episodes: usize,
) -> SleepEpochReport {
    run_sleep_bptt_epoch_with_dispatcher(
        backbone,
        memory,
        bptt,
        lr_q12,
        batch_size,
        max_episodes,
        None,
    )
}

/// Execute one Sleep Integer-Muon / ParAD BPTT epoch with an optional pure-integer
/// `MoeLayerDispatcher` (forward ticks run through `dispatcher`, and every updated `E8Expert`
/// invokes `on_expert_updated` immediately after re-quantization!).
pub fn run_sleep_bptt_epoch_with_dispatcher<'d>(
    backbone: &mut PureIntBackbone,
    memory: &mut EpisodicSemanticMemory,
    bptt: &mut SleepBpttState,
    lr_q12: i32,
    batch_size: usize,
    max_episodes: usize,
    mut dispatcher: Option<&mut (dyn MoeLayerDispatcher + 'd)>,
) -> SleepEpochReport {
    let n_avail = memory.replay_episodes.len();
    if n_avail == 0 {
        return SleepEpochReport {
            episodes_replayed: 0,
            mean_loss_q12: 0,
            semantic_consolidated: 0,
            weight_updates: 0,
            energy_mj: 1,
        };
    }

    let semantic_consolidated = memory.consolidate_during_sleep(64);
    let count = n_avail.min(max_episodes);
    let episodes: Vec<ReplayEpisode> = memory.replay_episodes[n_avail - count..n_avail].to_vec();

    let d = backbone.cfg.d_model;
    let v = backbone.cfg.vocab_size;
    let r_cnt = backbone.cfg.spatial_bases;
    let batch = batch_size.max(1);

    let mut total_loss_sum: i64 = 0;
    let mut total_updates = 0u64;
    let mut total_macs = 0u64;

    let mut g_sens = vec![0i32; backbone.w_sens.len()];
    let mut g_b_sens = vec![0i32; backbone.b_sens.len()];
    let mut g_vel = vec![0i32; backbone.w_vel.len()];
    let mut g_rel_q = vec![0i32; backbone.w_rel_q.len()];
    let mut g_rel_k = vec![0i32; backbone.w_rel_k.len()];
    let mut g_rel_out = vec![0i32; backbone.w_rel_out.len()];
    let mut g_evid = vec![0i32; backbone.w_evid.len()];
    let mut g_evid_gain = vec![0i32; backbone.w_evid_gain.len()];
    let mut g_tok_embed = vec![0i32; backbone.tok_embed.len()];
    let mut g_pos_embed = vec![0i32; backbone.pos_embed.len()];
    let mut g_mem_out = vec![0i32; backbone.w_mem_out.len()];
    let mut g_dec_h = vec![0i32; backbone.w_dec_h.len()];
    let mut g_dec_tok = vec![0i32; backbone.w_dec_tok.len()];
    let mut g_b_dec = vec![0i32; backbone.b_dec.len()];
    let mut g_lm_head = vec![0i32; backbone.w_lm_head.len()];
    let mut g_b_lm_head = vec![0i32; backbone.b_lm_head.len()];
    let mut g_rule_alpha = vec![0i32; backbone.w_rule_alpha.len()];
    let mut g_b_rule_alpha = vec![0i32; backbone.b_rule_alpha.len()];
    let mut g_spatial_transport = vec![0i32; backbone.spatial_transport.len()];
    let mut g_color_mix = vec![0i32; backbone.color_mix.len()];
    let mut g_cell_ctx = vec![0i32; backbone.w_cell_ctx.len()];
    let mut g_b_cell_ctx = vec![0i32; backbone.b_cell_ctx.len()];

    struct LayerGrad {
        g_a: Vec<i32>,
        g_b: Vec<i32>,
        g_c: Vec<i32>,
        g_gate: Vec<i32>,
        g_a_base: Vec<i32>,
        g_router: Vec<i32>,
        g_expert_up: Vec<Vec<i32>>,
        g_expert_down: Vec<Vec<i32>>,
        expert_touched: Vec<bool>,
    }
    // Lazily materialize per-expert momentum buffers if resuming Sleep BPTT on a compact
    // `WMIND02` inference-packed resident whose `master` / `m_expert_*` started empty!
    for (li, l) in backbone.layers.iter().enumerate() {
        if let Some(lm) = bptt.layer_moms.get_mut(li) {
            for (ei, ex) in l.experts.iter().enumerate() {
                if lm.m_expert_up[ei].len() != ex.w_up.q.len() {
                    lm.m_expert_up[ei].resize(ex.w_up.q.len(), 0);
                }
                if lm.m_expert_down[ei].len() != ex.w_down.q.len() {
                    lm.m_expert_down[ei].resize(ex.w_down.q.len(), 0);
                }
            }
        }
    }

    let mut layer_grads: Vec<LayerGrad> = backbone
        .layers
        .iter()
        .map(|l| LayerGrad {
            g_a: vec![0i32; l.w_a.len()],
            g_b: vec![0i32; l.w_b.len()],
            g_c: vec![0i32; l.w_c.len()],
            g_gate: vec![0i32; l.w_gate.len()],
            g_a_base: vec![0i32; l.a_base_q15.len()],
            g_router: vec![0i32; l.w_router.len()],
            g_expert_up: l.experts.iter().map(|e| vec![0i32; e.w_up.q.len()]).collect(),
            g_expert_down: l.experts.iter().map(|e| vec![0i32; e.w_down.q.len()]).collect(),
            expert_touched: vec![false; l.num_experts],
        })
        .collect();

    let mut epoch_had_spatial = false;

    for chunk in episodes.chunks(batch) {
        g_sens.fill(0);
        g_b_sens.fill(0);
        g_vel.fill(0);
        g_rel_q.fill(0);
        g_rel_k.fill(0);
        g_rel_out.fill(0);
        g_evid.fill(0);
        g_evid_gain.fill(0);
        g_tok_embed.fill(0);
        g_pos_embed.fill(0);
        g_mem_out.fill(0);
        g_dec_h.fill(0);
        g_dec_tok.fill(0);
        g_b_dec.fill(0);
        g_lm_head.fill(0);
        g_b_lm_head.fill(0);
        g_rule_alpha.fill(0);
        g_b_rule_alpha.fill(0);
        g_spatial_transport.fill(0);
        g_color_mix.fill(0);
        g_cell_ctx.fill(0);
        g_b_cell_ctx.fill(0);
        for lg in &mut layer_grads {
            lg.g_a.fill(0);
            lg.g_b.fill(0);
            lg.g_c.fill(0);
            lg.g_gate.fill(0);
            lg.g_a_base.fill(0);
            lg.g_router.fill(0);
            for (idx, touched) in lg.expert_touched.iter_mut().enumerate() {
                if *touched {
                    lg.g_expert_up[idx].fill(0);
                    lg.g_expert_down[idx].fill(0);
                    *touched = false;
                }
            }
        }

        for ep in chunk {
            if ep.ticks.is_empty() {
                continue;
            }
            backbone.reset_recurrent_state();
            let mut tick_traces = Vec::with_capacity(ep.ticks.len());
            for tk in &ep.ticks {
                let disp_ref = dispatcher.as_mut().map(|d| &mut **d);
                let tr = backbone.forward_tick_with_memory_and_dispatcher(
                    tk.flat_sensory,
                    &tk.acoustic_tokens,
                    |q| memory.retrieve(q),
                    disp_ref,
                );
                total_macs += tr.macs;
                tick_traces.push(tr);
            }
            let last_tr = tick_traces.last().unwrap();

            let mut d_latent_final = vec![0i32; d];
            match &ep.target {
                ReplayTarget::Utterance {
                    bos_token,
                    target_tokens,
                } => {
                    let drop_seed = ep
                        .stored_tick
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .wrapping_add(total_updates);
                    let dec = backbone.decode_utterance(
                        &last_tr.latent_h,
                        *bos_token,
                        target_tokens.len(),
                        Some(target_tokens),
                        Some(drop_seed),
                    );
                    total_macs += dec.macs;
                    let steps = dec.logits_per_step.len().min(target_tokens.len());
                    let mut ep_loss = 0i32;
                    let mut d_latent_norm = vec![0i32; d];
                    let mut d_dec_next = vec![0i32; d];
                    let mut grad_q15 = vec![0i32; v];
                    let mut d_logit_q12 = vec![0i32; v];

                    for step in (0..steps).rev() {
                        let tgt = (target_tokens[step] as usize) % v;
                        ep_loss += softmax_ce_q12(&dec.logits_per_step[step], tgt, &mut grad_q15);
                        for k in 0..v {
                            d_logit_q12[k] = grad_q15[k] >> 3;
                            g_b_lm_head[k] = g_b_lm_head[k].saturating_add(d_logit_q12[k]);
                        }
                        accum_outer(&mut g_lm_head, v, d, &d_logit_q12, &dec.dec_states[step]);

                        let mut d_dec_h = d_dec_next.clone();
                        dense_matvec_t_add_q12(&backbone.w_lm_head, v, d, &d_logit_q12, &mut d_dec_h);
                        total_macs += (v * d) as u64;

                        let mut d_h_part = vec![0i32; d];
                        let mut d_tok_part = vec![0i32; d];
                        for i in 0..d {
                            let dp = if dec.pre_act[step][i] >= 0 {
                                d_dec_h[i]
                            } else {
                                d_dec_h[i] >> 2
                            };
                            d_h_part[i] = dp >> 1;
                            g_b_dec[i] = g_b_dec[i].saturating_add(dp >> 1);
                            let g = dec.gate_q15[step][i] as i64;
                            let dl = ((dp as i64 * g) >> 15) as i32;
                            d_latent_norm[i] =
                                clamp_i32(d_latent_norm[i].saturating_add(dl), -65536, 65536);

                            let g_deriv_q15 = (g * (Q15_ONE as i64 - g)) >> 15;
                            let dt_gate =
                                (((dp as i64 * dec.latent_norm[i] as i64) >> 12) * g_deriv_q15) >> 15;
                            d_tok_part[i] =
                                clamp_i32((dp >> 2).saturating_add(dt_gate as i32), -65536, 65536);
                        }

                        let prev_h = if step == 0 {
                            &dec.latent_norm
                        } else {
                            &dec.dec_states[step - 1]
                        };
                        accum_outer(&mut g_dec_h, d, d, &d_h_part, prev_h);

                        let tid = (dec.prev_tokens[step] as usize) % v;
                        let p_off = (step % MAX_POS_LEN) * d;
                        let t_off = tid * d;
                        let shift = dec.tok_scale_shifts[step];
                        let mut emb = vec![0i32; d];
                        for i in 0..d {
                            let t_val = if shift == 255 {
                                0
                            } else {
                                (backbone.tok_embed[t_off + i] as i32) >> shift
                            };
                            emb[i] = t_val + (backbone.pos_embed[p_off + i] as i32);
                        }
                        accum_outer(&mut g_dec_tok, d, d, &d_tok_part, &emb);

                        let mut d_emb = vec![0i32; d];
                        dense_matvec_t_add_q12(&backbone.w_dec_tok, d, d, &d_tok_part, &mut d_emb);
                        for i in 0..d {
                            if shift != 255 {
                                g_tok_embed[t_off + i] =
                                    g_tok_embed[t_off + i].saturating_add(d_emb[i] >> shift);
                            }
                            g_pos_embed[p_off + i] = g_pos_embed[p_off + i].saturating_add(d_emb[i]);
                        }

                        d_dec_next.fill(0);
                        dense_matvec_t_add_q12(&backbone.w_dec_h, d, d, &d_h_part, &mut d_dec_next);
                        total_macs += (2 * d * d) as u64;
                    }
                    let mut d_latent_tot = vec![0i32; d];
                    for i in 0..d {
                        d_latent_tot[i] =
                            clamp_i32(d_latent_norm[i].saturating_add(d_dec_next[i]), -32768, 32768);
                    }
                    rms_norm_backward_q12(
                        &dec.latent_norm,
                        dec.latent_inv_rms,
                        &d_latent_tot,
                        &mut d_latent_final,
                    );
                    total_loss_sum += (ep_loss / (steps.max(1) as i32)) as i64;
                }
                ReplayTarget::SpatialGrid {
                    query_grid,
                    target_grid,
                } => {
                    epoch_had_spatial = true;
                    // Consolidate under pure eval-time routing (zero artificial balance bias!)
                    let gtr = backbone.predict_spatial_grid_with_routing(
                        &last_tr.latent_h,
                        query_grid,
                        false,
                    );
                    total_macs += gtr.macs;

                    let mut d_logits = vec![0i32; GRID_CELLS * GRID_COLORS];
                    let mut grad_c = [0i32; GRID_COLORS];
                    let mut ep_loss = 0i32;
                    for dst in 0..GRID_CELLS {
                        let base = dst * GRID_COLORS;
                        let tgt = (target_grid[dst] as usize).min(GRID_COLORS - 1);
                        ep_loss += softmax_ce_q12(
                            &gtr.logits_q12[base..base + GRID_COLORS],
                            tgt,
                            &mut grad_c,
                        );
                        let cell_boost = if tgt != 0 || gtr.pred_grid[dst] != 0 {
                            3
                        } else {
                            1
                        };
                        for c in 0..GRID_COLORS {
                            let dl = clamp_i32((grad_c[c] >> 3) * cell_boost, -16384, 16384);
                            d_logits[base + c] = dl;
                            g_b_cell_ctx[base + c] = g_b_cell_ctx[base + c].saturating_add(dl);
                        }
                    }
                    total_loss_sum += (ep_loss / (GRID_CELLS as i32)) as i64;

                    let mut d_h_norm = vec![0i32; d];
                    accum_outer(
                        &mut g_cell_ctx,
                        GRID_CELLS * GRID_COLORS,
                        d,
                        &d_logits,
                        &gtr.h_norm,
                    );
                    dense_matvec_t_add_q12(
                        &backbone.w_cell_ctx,
                        GRID_CELLS * GRID_COLORS,
                        d,
                        &d_logits,
                        &mut d_h_norm,
                    );

                    // Exact backward through foreground-driven spatial transport & color operator
                    let mut d_transport = vec![0i32; GRID_CELLS * GRID_CELLS];
                    let mut d_color = vec![0i32; GRID_COLORS * GRID_COLORS];
                    for dst in 0..GRID_CELLS {
                        let base_l = dst * GRID_COLORS;
                        let t_row = &gtr.transport_q12[dst * GRID_CELLS..(dst + 1) * GRID_CELLS];
                        let mut transported_fg = [0i64; GRID_COLORS];
                        for src in 0..GRID_CELLS {
                            let c_in = (query_grid[src] as usize).min(GRID_COLORS - 1);
                            if c_in != 0 {
                                transported_fg[c_in] += t_row[src] as i64;
                            }
                        }
                        let d_bg = d_logits[base_l] as i64;
                        let mut d_trans_fg = [0i64; GRID_COLORS];
                        for c_in in 1..GRID_COLORS {
                            d_trans_fg[c_in] -= d_bg;
                        }
                        for c_out in 1..GRID_COLORS {
                            let dl = d_logits[base_l + c_out] as i64;
                            d_trans_fg[c_out] += dl;
                            for c_in in 1..GRID_COLORS {
                                d_trans_fg[c_in] +=
                                    (gtr.color_q12[c_out * GRID_COLORS + c_in] as i64 * dl) >> 12;
                                let dc = (dl * transported_fg[c_in]) >> 12;
                                d_color[c_out * GRID_COLORS + c_in] = d_color
                                    [c_out * GRID_COLORS + c_in]
                                    .saturating_add(dc.clamp(-1_000_000, 1_000_000) as i32);
                            }
                        }
                        for src in 0..GRID_CELLS {
                            let c_in = (query_grid[src] as usize).min(GRID_COLORS - 1);
                            if c_in != 0 {
                                d_transport[dst * GRID_CELLS + src] =
                                    clamp_i32(d_trans_fg[c_in] as i32, -65536, 65536);
                            }
                        }
                    }

                    let mut d_alpha_prob = vec![0i32; r_cnt];
                    let winner_r = gtr.top_bases[0];
                    for &r in &gtr.top_bases {
                        let a = gtr.alpha_q12[r] as i64;
                        if a == 0 {
                            continue;
                        }
                        let base_t = r * GRID_CELLS * GRID_CELLS;
                        let mut da_acc: i64 = 0;
                        for k in 0..(GRID_CELLS * GRID_CELLS) {
                            let dt = d_transport[k] as i64;
                            if dt == 0 {
                                continue;
                            }
                            da_acc += (dt * backbone.spatial_transport[base_t + k] as i64) >> 12;
                            if r == winner_r {
                                let gw = (dt * a) >> 12;
                                g_spatial_transport[base_t + k] = g_spatial_transport[base_t + k]
                                    .saturating_add(gw.clamp(-1_000_000, 1_000_000) as i32);
                            }
                        }
                        let base_c = r * GRID_COLORS * GRID_COLORS;
                        for k in 0..(GRID_COLORS * GRID_COLORS) {
                            let dc = d_color[k] as i64;
                            if dc == 0 {
                                continue;
                            }
                            da_acc += (dc * backbone.color_mix[base_c + k] as i64) >> 12;
                            if r == winner_r {
                                let gw = (dc * a) >> 12;
                                g_color_mix[base_c + k] = g_color_mix[base_c + k]
                                    .saturating_add(gw.clamp(-1_000_000, 1_000_000) as i32);
                            }
                        }
                        d_alpha_prob[r] = clamp_i32(da_acc as i32, -65536, 65536);
                    }
                    update_spatial_basis_balance(backbone, gtr.top_bases[0]);

                    // Exact Top-2 Softmax Jacobian (2x temperature) into alpha logits
                    let mut d_alpha = vec![0i32; r_cnt];
                    let b0 = gtr.top_bases[0];
                    let b1 = gtr.top_bases[1];
                    if b0 != b1 {
                        let p0 = gtr.alpha_q12[b0] as i64;
                        let p1 = gtr.alpha_q12[b1] as i64;
                        let prod_q12 = (p0 * p1) >> 12;
                        let diff =
                            (d_alpha_prob[b0] as i64 - d_alpha_prob[b1] as i64).clamp(-65536, 65536);
                        let d0 = clamp_i32(((2 * prod_q12 * diff) >> 12) as i32, -32768, 32768);
                        d_alpha[b0] = d0;
                        d_alpha[b1] = -d0;
                    }
                    for &r in &gtr.top_bases {
                        g_b_rule_alpha[r] = g_b_rule_alpha[r].saturating_add(d_alpha[r]);
                        let dg_ev = ((d_alpha[r] as i64 * gtr.evid_norm_q12[r] as i64) >> 9)
                            .clamp(-1_000_000, 1_000_000) as i32;
                        g_evid_gain[r] = g_evid_gain[r].saturating_add(dg_ev);
                    }
                    accum_outer(&mut g_rule_alpha, r_cnt, d, &d_alpha, &gtr.h_norm);
                    dense_matvec_t_add_q12(
                        &backbone.w_rule_alpha,
                        r_cnt,
                        d,
                        &d_alpha,
                        &mut d_h_norm,
                    );
                    rms_norm_backward_q12(
                        &gtr.h_norm,
                        gtr.h_inv_rms,
                        &d_h_norm,
                        &mut d_latent_final,
                    );
                    total_macs += (r_cnt * d + GRID_CELLS * GRID_COLORS * d) as u64;
                }
            }

            // 3. True Multi-Tick Reverse-Mode BPTT across `t = T-1 ..= 0` through all `L` SSM+MoE layers!
            let mut dh_carry: Vec<Vec<i32>> = vec![vec![0i32; d]; backbone.layers.len()];
            for t in (0..tick_traces.len()).rev() {
                let tr = &tick_traces[t];
                let mut d_cur = if t + 1 == tick_traces.len() {
                    let d_mem: Vec<i32> = d_latent_final.iter().map(|&x| x >> 2).collect();
                    accum_outer(&mut g_mem_out, d, d, &d_mem, &tr.mem_retrieved);
                    d_latent_final.clone()
                } else {
                    vec![0i32; d]
                };

                for l in (0..backbone.layers.len()).rev() {
                    let lc = &tr.layer_caches[l];
                    let layer = &backbone.layers[l];
                    let lg = &mut layer_grads[l];

                    let d_cur_nonzero = d_cur.iter().any(|&v| v != 0);
                    let mut d_after_ssm = vec![0i32; d];
                    if d_cur_nonzero {
                        let mut d_y_pre = vec![0i32; d];
                        rms_norm_backward_q12(&lc.y_out, lc.y_out_inv_rms, &d_cur, &mut d_y_pre);

                        let mut d_x_norm = vec![0i32; d];
                        let mut d_gate_w = [0i64; 2];
                        for slot in 0..2 {
                            let ex_idx = lc.top_experts[slot];
                            lg.expert_touched[ex_idx] = true;
                            let w_q15 = lc.top_weights_q15[slot] as i64;
                            let mut d_ex_out = vec![0i32; d];
                            for i in 0..d {
                                d_ex_out[i] = ((d_y_pre[i] as i64 * w_q15) >> 15) as i32;
                                d_gate_w[slot] +=
                                    (d_y_pre[i] as i64 * lc.expert_out[slot][i] as i64) >> 12;
                            }
                            let ex = &layer.experts[ex_idx];
                            accum_outer(
                                &mut lg.g_expert_down[ex_idx],
                                d,
                                layer.d_expert,
                                &d_ex_out,
                                &lc.expert_hidden[slot],
                            );
                            let mut d_ex_h = vec![0i32; layer.d_expert];
                            ex.w_down.matvec_t_add_q12(&d_ex_out, &mut d_ex_h);
                            for j in 0..layer.d_expert {
                                if lc.expert_hidden[slot][j] <= 0 {
                                    d_ex_h[j] = 0;
                                }
                            }
                            accum_outer(
                                &mut lg.g_expert_up[ex_idx],
                                layer.d_expert,
                                d,
                                &d_ex_h,
                                &lc.x_norm,
                            );
                            ex.w_up.matvec_t_add_q12(&d_ex_h, &mut d_x_norm);
                            total_macs += (2 * d * layer.d_expert) as u64;
                        }

                        let w0 = lc.top_weights_q15[0] as i64;
                        let w1 = lc.top_weights_q15[1] as i64;
                        let prod_q15 = (w0 * w1) >> 15;
                        let diff = clamp_i32(((d_gate_w[0] - d_gate_w[1]) >> 6) as i32, -32768, 32768)
                            as i64;
                        let d_r0 = ((prod_q15 * diff) >> 15) as i32;
                        if d_r0 != 0 {
                            let e0 = lc.top_experts[0];
                            let e1 = lc.top_experts[1];
                            for c in 0..d {
                                let g = ((d_r0 as i64 * lc.x_norm[c] as i64) >> 12) as i32;
                                lg.g_router[e0 * d + c] = lg.g_router[e0 * d + c].saturating_add(g);
                                lg.g_router[e1 * d + c] = lg.g_router[e1 * d + c].saturating_sub(g);
                            }
                        }

                        let mut d_norm_back = vec![0i32; d];
                        rms_norm_backward_q12(&lc.x_norm, lc.inv_rms_q12, &d_x_norm, &mut d_norm_back);
                        for i in 0..d {
                            d_after_ssm[i] =
                                clamp_i32(d_y_pre[i].saturating_add(d_norm_back[i]), -32768, 32768);
                        }
                    }

                    let mut d_h_gated = vec![0i32; d];
                    if d_cur_nonzero {
                        accum_outer(&mut lg.g_c, d, d, &d_after_ssm, &lc.h_gated);
                        dense_matvec_t_add_q12(&layer.w_c, d, d, &d_after_ssm, &mut d_h_gated);
                        total_macs += (d * d) as u64;
                    }

                    let mut d_h_total = vec![0i32; d];
                    let mut d_gate_pre = vec![0i32; d];
                    let mut d_b_in = vec![0i32; d];
                    let mut d_a_pre = vec![0i32; d];
                    let mut next_dh_carry = vec![0i32; d];

                    for i in 0..d {
                        let dh_out = ((d_h_gated[i] as i64 * lc.gate_q15[i] as i64) >> 15) as i32;
                        let dh = clamp_i32(dh_out.saturating_add(dh_carry[l][i]), -65536, 65536);
                        d_h_total[i] = dh;

                        let g_deriv_q15 =
                            ((lc.gate_q15[i] as i64 * (Q15_ONE - lc.gate_q15[i]) as i64) >> 15) as i64;
                        d_gate_pre[i] = clamp_i32(
                            ((((d_h_gated[i] as i64 * lc.h_next[i] as i64) >> 12) * g_deriv_q15) >> 15)
                                as i32,
                            -65536,
                            65536,
                        );

                        next_dh_carry[i] = ((dh as i64 * lc.a_q15[i] as i64) >> 15) as i32;
                        d_b_in[i] = ((dh as i64 * (Q15_ONE - lc.a_q15[i]) as i64) >> 15) as i32;

                        let a_deriv_q15 =
                            ((lc.a_q15[i] as i64 * (Q15_ONE - lc.a_q15[i]) as i64) >> 15) as i64;
                        let diff_hb = (lc.h_prev[i] as i64 - lc.b_in[i] as i64).clamp(-65536, 65536);
                        let da_p = ((((dh as i64 * diff_hb) >> 12) * a_deriv_q15) >> 15) as i32;
                        d_a_pre[i] = clamp_i32(da_p, -65536, 65536);
                        lg.g_a_base[i] = lg.g_a_base[i].saturating_add(d_a_pre[i]);
                    }
                    dh_carry[l] = next_dh_carry;

                    accum_outer(&mut lg.g_b, d, d, &d_b_in, &lc.x_in);
                    accum_outer(&mut lg.g_a, d, d, &d_a_pre, &lc.x_in);
                    accum_outer(&mut lg.g_gate, d, d, &d_gate_pre, &lc.x_in);

                    let mut d_prev = vec![0i32; d];
                    for i in 0..d {
                        d_prev[i] = ((d_after_ssm[i] as i64 * layer.d_skip[i] as i64) >> 12) as i32;
                    }
                    dense_matvec_t_add_q12(&layer.w_b, d, d, &d_b_in, &mut d_prev);
                    dense_matvec_t_add_q12(&layer.w_a, d, d, &d_a_pre, &mut d_prev);
                    dense_matvec_t_add_q12(&layer.w_gate, d, d, &d_gate_pre, &mut d_prev);
                    total_macs += (3 * d * d) as u64;
                    d_cur = d_prev;
                }

                let mut d_fused_raw = vec![0i32; d];
                rms_norm_backward_q12(&tr.fused_in, tr.fused_inv_rms, &d_cur, &mut d_fused_raw);
                accum_outer(&mut g_sens, d, SENSORY_FLAT_DIM, &d_fused_raw, &tr.flat_sensory);
                for i in 0..d {
                    g_b_sens[i] = g_b_sens[i].saturating_add(d_fused_raw[i]);
                }
                if tr.had_prev_sensory {
                    accum_outer(&mut g_vel, d, SENSORY_FLAT_DIM, &d_fused_raw, &tr.delta_sensory);
                    if tr.evid_q12.iter().any(|&v| v != 0) {
                        accum_outer(&mut g_evid, d, r_cnt, &d_fused_raw, &tr.evid_q12);
                    }
                    let d_rel_fused: Vec<i32> = d_fused_raw.iter().map(|&v| v >> 1).collect();
                    accum_outer(&mut g_rel_out, d, d, &d_rel_fused, &tr.rel_bind);
                    let mut d_bind = vec![0i32; d];
                    dense_matvec_t_add_q12(&backbone.w_rel_out, d, d, &d_rel_fused, &mut d_bind);
                    total_macs += (d * d) as u64;
                    let mut d_q_norm = vec![0i32; d];
                    let mut d_k_norm = vec![0i32; d];
                    for i in 0..d {
                        d_q_norm[i] = clamp_i32(
                            ((d_bind[i] as i64 * tr.rel_k_norm[i] as i64) >> 12) as i32,
                            -32768,
                            32768,
                        );
                        d_k_norm[i] = clamp_i32(
                            ((d_bind[i] as i64 * tr.rel_q_norm[i] as i64) >> 12) as i32,
                            -32768,
                            32768,
                        );
                    }
                    let mut d_q = vec![0i32; d];
                    let mut d_k = vec![0i32; d];
                    rms_norm_backward_q12(&tr.rel_q_norm, tr.rel_q_inv_rms, &d_q_norm, &mut d_q);
                    rms_norm_backward_q12(&tr.rel_k_norm, tr.rel_k_inv_rms, &d_k_norm, &mut d_k);
                    accum_outer(&mut g_rel_q, d, SENSORY_FLAT_DIM, &d_q, &tr.flat_sensory);
                    accum_outer(&mut g_rel_k, d, SENSORY_FLAT_DIM, &d_k, &tr.prev_sensory);
                }
                if !tr.acoustic_tokens.is_empty() {
                    let mut d_h = d_fused_raw;
                    let mut d_cand = vec![0i32; d];
                    let mut d_x_tok = vec![0i32; d];
                    for (pos, &tok) in tr
                        .acoustic_tokens
                        .iter()
                        .take(MAX_POS_LEN)
                        .enumerate()
                        .rev()
                    {
                        for i in 0..d {
                            let a = clamp_i32(backbone.a_enc_q15[i], 0, S4_DECAY_MAX_Q15);
                            d_cand[i] = ((d_h[i] as i64 * (Q15_ONE - a) as i64) >> 15) as i32;
                            d_h[i] = ((d_h[i] as i64 * a as i64) >> 15) as i32;
                        }
                        d_x_tok.fill(0);
                        dense_matvec_t_add_q12(&backbone.w_enc_in, d, d, &d_cand, &mut d_x_tok);
                        let tid = (tok as usize) % v;
                        let t_off = tid * d;
                        let p_off = pos * d;
                        for i in 0..d {
                            g_tok_embed[t_off + i] =
                                g_tok_embed[t_off + i].saturating_add(d_x_tok[i]);
                            g_pos_embed[p_off + i] =
                                g_pos_embed[p_off + i].saturating_add(d_x_tok[i] >> 2);
                        }
                        dense_matvec_t_add_q12(&backbone.w_enc_rec, d, d, &d_cand, &mut d_h);
                        total_macs += (2 * d * d) as u64;
                    }
                }
            }
        }

        // 4. Apply calibrated Global-RMS-Preserving Integer-Muon orthogonalized updates!
        let beta = 2048; // 0.50 momentum in Q12 (smooth acceleration without post-awake overshoot)
        let lr_core = (lr_q12 * 3 / 4).max(2);
        let lr_e8 = (lr_q12 / 2).max(2);

        total_updates += integer_muon_update_i16(
            &mut backbone.w_sens,
            &mut bptt.m_sens,
            &g_sens,
            d,
            SENSORY_FLAT_DIM,
            lr_core,
            beta,
            12,
            8192,
        );
        total_updates += integer_vec_update_i16(
            &mut backbone.b_sens,
            &mut bptt.m_b_sens,
            &g_b_sens,
            lr_core / 2,
            beta,
            4096,
        );
        total_updates += integer_muon_update_i16(
            &mut backbone.w_vel,
            &mut bptt.m_vel,
            &g_vel,
            d,
            SENSORY_FLAT_DIM,
            lr_q12,
            beta,
            13,
            8192,
        );
        total_updates += integer_muon_update_i16(
            &mut backbone.w_rel_q,
            &mut bptt.m_rel_q,
            &g_rel_q,
            d,
            SENSORY_FLAT_DIM,
            lr_q12,
            beta,
            13,
            8192,
        );
        total_updates += integer_muon_update_i16(
            &mut backbone.w_rel_k,
            &mut bptt.m_rel_k,
            &g_rel_k,
            d,
            SENSORY_FLAT_DIM,
            lr_q12,
            beta,
            13,
            8192,
        );
        total_updates += integer_muon_update_i16(
            &mut backbone.w_rel_out,
            &mut bptt.m_rel_out,
            &g_rel_out,
            d,
            d,
            lr_q12,
            beta,
            13,
            8192,
        );
        total_updates += integer_muon_update_i16(
            &mut backbone.w_evid,
            &mut bptt.m_evid,
            &g_evid,
            d,
            r_cnt,
            lr_q12,
            beta,
            13,
            8192,
        );
        total_updates += integer_vec_update_i16(
            &mut backbone.w_evid_gain,
            &mut bptt.m_evid_gain,
            &g_evid_gain,
            lr_q12,
            beta,
            8192,
        );
        for g in &mut backbone.w_evid_gain {
            if *g < 256 {
                *g = 256;
            }
        }
        total_updates += integer_muon_update_i16(
            &mut backbone.tok_embed,
            &mut bptt.m_tok_embed,
            &g_tok_embed,
            v,
            d,
            lr_q12,
            beta,
            12,
            16384,
        );
        total_updates += integer_muon_update_i16(
            &mut backbone.pos_embed,
            &mut bptt.m_pos_embed,
            &g_pos_embed,
            MAX_POS_LEN,
            d,
            lr_q12,
            beta,
            12,
            16384,
        );
        total_updates += integer_muon_update_i16(
            &mut backbone.w_mem_out,
            &mut bptt.m_mem_out,
            &g_mem_out,
            d,
            d,
            lr_core,
            beta,
            12,
            16384,
        );
        total_updates += integer_muon_update_i16(
            &mut backbone.w_dec_h,
            &mut bptt.m_dec_h,
            &g_dec_h,
            d,
            d,
            lr_q12,
            beta,
            12,
            16384,
        );
        total_updates += integer_muon_update_i16(
            &mut backbone.w_dec_tok,
            &mut bptt.m_dec_tok,
            &g_dec_tok,
            d,
            d,
            lr_q12,
            beta,
            12,
            16384,
        );
        total_updates +=
            integer_vec_update_i16(&mut backbone.b_dec, &mut bptt.m_b_dec, &g_b_dec, lr_q12, beta, 16384);
        total_updates += integer_muon_update_i16(
            &mut backbone.w_lm_head,
            &mut bptt.m_lm_head,
            &g_lm_head,
            v,
            d,
            lr_q12,
            beta,
            12,
            4096,
        );
        total_updates += integer_vec_update_i16(
            &mut backbone.b_lm_head,
            &mut bptt.m_b_lm_head,
            &g_b_lm_head,
            lr_q12,
            beta,
            8192,
        );
        total_updates += integer_muon_update_i16(
            &mut backbone.w_rule_alpha,
            &mut bptt.m_rule_alpha,
            &g_rule_alpha,
            r_cnt,
            d,
            lr_q12,
            beta,
            12,
            16384,
        );
        total_updates += integer_vec_update_i16(
            &mut backbone.b_rule_alpha,
            &mut bptt.m_b_rule_alpha,
            &g_b_rule_alpha,
            lr_q12,
            beta,
            16384,
        );
        total_updates += integer_sparse_mom_update_i16(
            &mut backbone.spatial_transport,
            &mut bptt.m_spatial_transport,
            &g_spatial_transport,
            lr_q12,
            beta,
            0,
            6144,
            512,
        );
        total_updates += integer_sparse_mom_update_i16(
            &mut backbone.color_mix,
            &mut bptt.m_color_mix,
            &g_color_mix,
            lr_q12,
            beta,
            -6144,
            6144,
            384,
        );
        total_updates += integer_muon_update_i16(
            &mut backbone.w_cell_ctx,
            &mut bptt.m_cell_ctx,
            &g_cell_ctx,
            GRID_CELLS * GRID_COLORS,
            d,
            (lr_core / 8).max(1),
            beta,
            12,
            256,
        );
        total_updates += integer_vec_update_i16(
            &mut backbone.b_cell_ctx,
            &mut bptt.m_b_cell_ctx,
            &g_b_cell_ctx,
            lr_core,
            beta,
            2560,
        );

        for l in 0..backbone.layers.len() {
            let layer = &mut backbone.layers[l];
            let lg = &layer_grads[l];
            let lm = &mut bptt.layer_moms[l];
            total_updates += integer_muon_update_i16(
                &mut layer.w_a,
                &mut lm.m_a,
                &lg.g_a,
                d,
                d,
                lr_core / 2,
                beta,
                12,
                16384,
            );
            total_updates += integer_muon_update_i16(
                &mut layer.w_b,
                &mut lm.m_b,
                &lg.g_b,
                d,
                d,
                lr_core,
                beta,
                12,
                16384,
            );
            total_updates += integer_muon_update_i16(
                &mut layer.w_c,
                &mut lm.m_c,
                &lg.g_c,
                d,
                d,
                lr_core,
                beta,
                12,
                16384,
            );
            total_updates += integer_muon_update_i16(
                &mut layer.w_gate,
                &mut lm.m_gate,
                &lg.g_gate,
                d,
                d,
                lr_core,
                beta,
                12,
                16384,
            );
            total_updates += integer_muon_update_i16(
                &mut layer.w_router,
                &mut lm.m_router,
                &lg.g_router,
                layer.num_experts,
                d,
                lr_core,
                beta,
                12,
                16384,
            );
            for i in 0..d {
                let step = ((lr_core as i64 * lg.g_a_base[i] as i64) >> 14).clamp(-128, 128) as i32;
                layer.a_base_q15[i] = clamp_i32(layer.a_base_q15[i] - step, 0, S4_DECAY_MAX_Q15);
            }
            for ex_idx in 0..layer.num_experts {
                if !lg.expert_touched[ex_idx] {
                    continue;
                }
                let ex = &mut layer.experts[ex_idx];
                ex.w_up.ensure_master();
                ex.w_down.ensure_master();
                total_updates += integer_muon_update_i16(
                    &mut ex.w_up.master,
                    &mut lm.m_expert_up[ex_idx],
                    &lg.g_expert_up[ex_idx],
                    layer.d_expert,
                    d,
                    lr_e8,
                    beta,
                    12,
                    4096,
                );
                ex.w_up.requantize_all();
                total_updates += integer_muon_update_i16(
                    &mut ex.w_down.master,
                    &mut lm.m_expert_down[ex_idx],
                    &lg.g_expert_down[ex_idx],
                    d,
                    layer.d_expert,
                    lr_e8,
                    beta,
                    12,
                    4096,
                );
                ex.w_down.requantize_all();
                if let Some(disp) = dispatcher.as_mut() {
                    disp.on_expert_updated(l, ex_idx, ex);
                }
            }
        }
    }

    // Pure-integer synaptic homeostasis (uniform L1 downscaling during sleep consolidation):
    // prunes random initialization noise (`0..128`) on unvisited/non-target transport edges down
    // to exact `0` over sleep epochs while preserving strongly driven learned spatial edges
    // (`~3500..5120`), strictly when spatial replay episodes were consolidated in this epoch.
    if epoch_had_spatial {
        for w in &mut backbone.spatial_transport {
            if *w > 0 {
                *w = (*w - 16).max(0);
            }
        }
    }

    let mean_loss_q12 = (total_loss_sum / (count.max(1) as i64)) as i32;
    let energy_mj = energy_mj_from_work(total_macs, total_updates);
    SleepEpochReport {
        episodes_replayed: count,
        mean_loss_q12,
        semantic_consolidated,
        weight_updates: total_updates,
        energy_mj,
    }
}
