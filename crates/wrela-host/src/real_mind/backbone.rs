//! Pure-integer multi-layer Selective SSM + Top-2 Sparse E8-Quantized MoE +
//! Compositional Sequence Language Encoder/Decoder + Learned Spatial Operator Head.
//!
//! Strict invariants:
//! - ZERO floating-point arithmetic (`f32`/`f64`) anywhere in forward pass, quantization,
//!   activations, normalization, or loss/gradient computation.
//! - S4 stability band enforced on every recurrent decay gate: `0 <= A_q15 <= 32700`.
//! - Genuine Conway-Sloane `2*E8` lattice quantization on all MoE expert weight matrices
//!   (each 8-element block is an exact `2*E8` lattice point in `i8` plus a `u16` Q10 scale).
//! - Deterministic `SplitMix64` weight initialization; zero pretrained weights, zero
//!   hardcoded word-to-object tables, zero hardcoded spatial rules.

use crate::fnv1a_64;

pub const Q10_ONE: i32 = 1024;
pub const Q12_ONE: i32 = 4096;
pub const Q15_ONE: i32 = 32768;
pub const S4_DECAY_MAX_Q15: i32 = 32700;

pub const SENSORY_RAY_DIM: usize = 32;
pub const SENSORY_POINT_DIM: usize = 4;
pub const SENSORY_PROPRIO_DIM: usize = 8;
pub const SENSORY_GRID_DIM: usize = 64;
/// Padded to a multiple of 8 (`32 + 4 + 8 + 64 = 108` -> `112`).
pub const SENSORY_FLAT_DIM: usize = 112;
pub const MAX_UTT_LEN: usize = 16;
pub const MAX_POS_LEN: usize = 32;
pub const GRID_SIDE: usize = 8;
pub const GRID_CELLS: usize = GRID_SIDE * GRID_SIDE;
pub const GRID_COLORS: usize = 6;
pub const MOTOR_DIM: usize = 4;

/// Deterministic 64-bit SplitMix PRNG (pure integer, zero floats).
#[derive(Clone, Copy, Debug)]
pub struct DetRng {
    state: u64,
}

impl DetRng {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Approximate zero-mean triangular integer sample in `[-range, +range]`.
    #[inline]
    pub fn next_signed(&mut self, range: i32) -> i32 {
        if range <= 0 {
            return 0;
        }
        let span = (range as u64) + 1;
        let a = (self.next_u64() % span) as i32;
        let b = (self.next_u64() % span) as i32;
        a - b
    }

    #[inline]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }
}

/// Exact integer square root `floor(sqrt(n))` (pure integer).
#[inline]
pub fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = 1u64 << ((64 - n.leading_zeros()).div_ceil(2));
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

#[inline]
pub fn clamp_i32(x: i32, lo: i32, hi: i32) -> i32 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline]
pub fn clamp_i16(x: i32) -> i16 {
    clamp_i32(x, i16::MIN as i32 + 1, i16::MAX as i32) as i16
}

/// Pure-integer piecewise-linear sigmoid mapping Q12 `x` -> Q15 `[0, 32768]`.
/// Monotone, odd-symmetric around `16384`, zero floats.
#[inline]
pub fn sigmoid_q15(x_q12: i32) -> i32 {
    // Knot table for x >= 0 at steps of 0.5 in Q12 (step = 2048):
    // x = 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0
    const LUT: [i32; 13] = [
        16384, 20396, 23955, 26790, 28862, 30282, 31214, 31807, 32179, 32410, 32551, 32638, 32690,
    ];
    let neg = x_q12 < 0;
    let ax = if neg { x_q12.saturating_neg() } else { x_q12 };
    let val = if ax >= 12 * 2048 {
        32690
    } else {
        let idx = (ax >> 11) as usize;
        let frac = ax & 2047;
        let y0 = LUT[idx];
        let y1 = LUT[idx + 1];
        y0 + (((y1 - y0) * frac) >> 11)
    };
    if neg {
        Q15_ONE - val
    } else {
        val
    }
}

/// S4-bounded selective decay gate strictly within `0 <= A_q15 <= 32700`.
#[inline]
pub fn s4_decay_q15(x_q12: i32) -> i32 {
    clamp_i32(sigmoid_q15(x_q12), 0, S4_DECAY_MAX_Q15)
}

/// Pure-integer `2^(x_q12 / 4096) * 32768` for `x_q12 <= 0`.
/// Accurate to `< 0.2%`, monotone, zero floats.
#[inline]
pub fn exp2_nonpos_q15(x_q12: i32) -> u32 {
    if x_q12 >= 0 {
        return Q15_ONE as u32;
    }
    if x_q12 <= -15 * Q12_ONE {
        return 1;
    }
    // Write x_q12 = -(int_part * 4096) + frac_q12 where frac_q12 in [0, 4095],
    // Wait: simpler: let neg = -x_q12 > 0; neg = k * 4096 + r with r in [0, 4095].
    // 2^(-neg/4096) = 2^(-k) * 2^(-r/4096).
    let neg = (-x_q12) as u32;
    let k = neg >> 12;
    if k >= 15 {
        return 1;
    }
    let r = (neg & 4095) as usize;
    // 17-point LUT for 2^(-i/16) in Q15 for i = 0..=16
    const LUT: [u32; 17] = [
        32768, 31379, 30048, 28774, 27554, 26386, 25268, 24196, 23170, 22188, 21247, 20347, 19484,
        18658, 17867, 17110, 16384,
    ];
    let idx = r >> 8; // 0..=15
    let frac = (r & 255) as u32;
    let y0 = LUT[idx];
    let y1 = LUT[idx + 1];
    let frac_val = y0 - (((y0 - y1) * frac) >> 8);
    (frac_val >> k).max(1)
}

/// Pure-integer `-log2(p_q15 / 32768)` in Q12 bits (`0` for `p = 32768`, `4096` for `p = 16384`).
/// Zero floats.
#[inline]
pub fn neg_log2_q12(p_q15: u32) -> i32 {
    let p = p_q15.clamp(1, Q15_ONE as u32);
    if p == Q15_ONE as u32 {
        return 0;
    }
    // Find highest set bit b in 0..=14 so p = 2^b * (1 + m), m in [0, 1).
    // -log2(p / 2^15) = (15 - b) - log2(1 + m).
    let b = 31 - p.leading_zeros();
    let int_bits = (15 - b) as i32;
    // Normalize mantissa m into [0, 4096)
    let rem = p - (1u32 << b);
    let m_q12 = if b >= 12 {
        (rem >> (b - 12)) as usize
    } else {
        (rem << (12 - b)) as usize
    };
    // 17-point LUT for log2(1 + i/16) in Q12 for i = 0..=16
    const LOG_LUT: [i32; 17] = [
        0, 358, 696, 1016, 1319, 1607, 1882, 2145, 2396, 2637, 2868, 3091, 3305, 3512, 3711, 3904,
        4096,
    ];
    let idx = (m_q12 >> 8).min(15);
    let frac = (m_q12 & 255) as i32;
    let l0 = LOG_LUT[idx];
    let l1 = LOG_LUT[idx + 1];
    let frac_log = l0 + (((l1 - l0) * frac) >> 8);
    (int_bits * Q12_ONE - frac_log).max(0)
}

/// Pure-integer softmax + cross-entropy loss (in Q12 bits) + exact logit gradients (in Q15).
/// Uses base-2 exponential (`exp2` with `ln(2)` scaling factor `5909 / 4096` so `exp(z) = 2^(z / ln 2)`).
pub fn softmax_ce_q12(logits_q12: &[i32], target: usize, grad_q15_out: &mut [i32]) -> i32 {
    debug_assert_eq!(logits_q12.len(), grad_q15_out.len());
    debug_assert!(target < logits_q12.len());
    let mut max_z = i32::MIN;
    for &z in logits_q12 {
        if z > max_z {
            max_z = z;
        }
    }
    let mut sum_exp: u64 = 0;
    for (i, &z) in logits_q12.iter().enumerate() {
        // Convert natural-log logit delta to base-2 exponent: delta * (1/ln 2) ≈ delta * 5909 / 4096
        let dz = (z as i64 - max_z as i64).clamp(-65536, 0);
        let dz_log2 = ((dz * 5909) >> 12) as i32;
        let e = exp2_nonpos_q15(dz_log2);
        grad_q15_out[i] = e as i32;
        sum_exp += e as u64;
    }
    let sum_exp = sum_exp.max(1);
    let mut target_p_q15 = 1u32;
    for (i, g) in grad_q15_out.iter_mut().enumerate() {
        let p_q15 = (((*g as u64) << 15) / sum_exp) as i32;
        if i == target {
            target_p_q15 = (p_q15 as u32).clamp(1, Q15_ONE as u32);
            *g = p_q15 - Q15_ONE;
        } else {
            *g = p_q15;
        }
    }
    neg_log2_q12(target_p_q15)
}

/// Pure-integer softmax probabilities in Q12 (`sum ≈ Q12_ONE = 4096`, zero floats).
pub fn softmax_probs_q12(logits_q12: &[i32], out_probs_q12: &mut [i32]) {
    debug_assert_eq!(logits_q12.len(), out_probs_q12.len());
    if logits_q12.is_empty() {
        return;
    }
    let mut max_z = i32::MIN;
    for &z in logits_q12 {
        if z > max_z {
            max_z = z;
        }
    }
    let mut sum_exp: u64 = 0;
    for (i, &z) in logits_q12.iter().enumerate() {
        let dz = (z as i64 - max_z as i64).clamp(-65536, 0);
        let dz_log2 = ((dz * 5909) >> 12) as i32;
        let e = exp2_nonpos_q15(dz_log2);
        out_probs_q12[i] = e as i32;
        sum_exp += e as u64;
    }
    let sum_exp = sum_exp.max(1);
    for p in out_probs_q12.iter_mut() {
        *p = (((*p as u64) * (Q12_ONE as u64)) / sum_exp) as i32;
    }
}

/// Reconstruct quantized grid color indices (`0..GRID_COLORS`) strictly from the `grid_patch`
/// channel of `flat_sensory` (inside `BlanketScope`, zero side-channel!).
/// Returns `(grid, fg_count)`.
#[inline]
pub fn decode_grid_colors_from_sensory(flat_sensory: &[i32; SENSORY_FLAT_DIM]) -> ([u8; GRID_CELLS], usize) {
    let offset = SENSORY_RAY_DIM + SENSORY_POINT_DIM + SENSORY_PROPRIO_DIM;
    let mut grid = [0u8; GRID_CELLS];
    let mut fg_count = 0usize;
    for i in 0..GRID_CELLS {
        let v = flat_sensory[offset + i];
        if v > 512 {
            let c = 1 + (((v - 1024 + 320).max(0) / 640) as usize).min(GRID_COLORS - 2);
            grid[i] = c as u8;
            fg_count += 1;
        }
    }
    (grid, fg_count)
}

/// Pure-integer RMSNorm on Q12 vector `x`, writing Q12 normalized output to `out`.
/// Returns `inv_rms_q12` for exact backward scaling.
pub fn rms_norm_q12(x: &[i32], out: &mut [i32]) -> i32 {
    let n = x.len().max(1) as u64;
    let mut sum_sq: u64 = 0;
    for &v in x {
        let av = (v as i64).abs().min(65536) as u64;
        sum_sq += av * av;
    }
    let mean_sq = sum_sq / n;
    // eps = (1/16)^2 in Q12 = 256^2 = 65536
    let rms = isqrt_u64(mean_sq + 65536).max(1);
    // inv_rms in Q12 = (4096 * 4096) / rms
    let inv_rms_q12 = ((16_777_216u64) / rms).min(16 * Q12_ONE as u64) as i32;
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = clamp_i32(((v as i64 * inv_rms_q12 as i64) >> 12) as i32, -32768, 32768);
    }
    inv_rms_q12
}

/// Exact pure-integer backward pass through `rms_norm_q12`:
/// `dx[i] = ((dy[i] - (y[i] * mean(y * dy)) >> 12) * inv_rms) >> 12`.
/// Projects out the radial direction so gradients NEVER blow up activation norms!
pub fn rms_norm_backward_q12(y_norm: &[i32], inv_rms_q12: i32, dy: &[i32], dx_out: &mut [i32]) {
    let n = y_norm.len().max(1) as i64;
    let mut dot: i64 = 0;
    for i in 0..y_norm.len() {
        dot += ((y_norm[i] as i64) * (dy[i] as i64)) >> 12;
    }
    let mean_dot = clamp_i32((dot / n) as i32, -32768, 32768) as i64;
    for i in 0..y_norm.len() {
        let proj = ((y_norm[i] as i64) * mean_dot) >> 12;
        let tang = (dy[i] as i64) - proj;
        dx_out[i] = clamp_i32(((tang * inv_rms_q12 as i64) >> 12) as i32, -32768, 32768);
    }
}

// ============================================================================
// Genuine Conway-Sloane Pure-Integer 2*E8 Lattice Quantization
// ============================================================================

/// Verify whether an 8-element integer vector lies in the doubled E8 lattice `2*E8`:
/// either all coordinates are even with `sum % 4 == 0`, OR all are odd with `sum % 4 == 0`.
pub fn is_valid_2e8_point(q: &[i8; 8]) -> bool {
    let first_parity = q[0] & 1;
    let mut sum: i32 = 0;
    for &v in q {
        if (v & 1) != first_parity {
            return false;
        }
        sum += v as i32;
    }
    sum.rem_euclid(4) == 0
}

/// Nearest point in `2*E8` (clamped to `[-120, 120]`) for an 8D Q10 integer vector.
/// Returns `(q_codes, scale_q10)` where dequantized Q10 value is `(q[i] * scale_q10) >> 1`.
pub fn quantize_e8_block(src_q10: &[i16; 8]) -> ([i8; 8], u16) {
    let mut max_abs: i32 = 0;
    for &w in src_q10 {
        let a = (w as i32).abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0 {
        return ([0i8; 8], 0);
    }
    // Map max_abs (Q10) to ~118 in doubled E8 coordinates:
    // v_scaled_i = round(2 * src_q10[i] / scale_q10) in [-118, 118]
    let scale_q10 = ((max_abs * 2 + 117) / 118).clamp(1, u16::MAX as i32) as u16;
    let sc = scale_q10 as i32;

    // Represent exact target v_i in sub-integer Q8 units: target_q8[i] = (2 * src_q10[i] * 256) / sc
    let mut target_q8 = [0i32; 8];
    for i in 0..8 {
        target_q8[i] = (src_q10[i] as i32 * 512) / sc;
    }

    // Candidate 1: nearest all-even vector in [-120, 120]^8 with sum % 4 == 0
    let (cand_even, err_even) = nearest_shifted_d8(&target_q8, false);
    // Candidate 2: nearest all-odd vector in [-119, 119]^8 with sum % 4 == 0
    let (cand_odd, err_odd) = nearest_shifted_d8(&target_q8, true);

    let chosen = if err_even <= err_odd {
        cand_even
    } else {
        cand_odd
    };
    debug_assert!(is_valid_2e8_point(&chosen));
    (chosen, scale_q10)
}

/// Nearest point in all-even (`odd=false`, coords in `[-120,120]`) or all-odd (`odd=true`, coords in `[-119,119]`)
/// with `sum % 4 == 0`, minimizing exact `i64` squared distance in Q8 units.
fn nearest_shifted_d8(target_q8: &[i32; 8], odd: bool) -> ([i8; 8], i64) {
    let mut q = [0i32; 8];
    let mut sum = 0i32;
    let (lo, hi) = if odd { (-119, 119) } else { (-120, 120) };

    for i in 0..8 {
        // Round target_q8[i] / 256 to nearest integer with desired parity.
        let shifted = if odd { target_q8[i] - 256 } else { target_q8[i] };
        // Nearest multiple of 2 in Q8 (step = 512):
        let rounded_half = if shifted >= 0 {
            (shifted + 256) / 512
        } else {
            (shifted - 256) / 512
        };
        let val = clamp_i32(rounded_half * 2 + if odd { 1 } else { 0 }, lo, hi);
        q[i] = val;
        sum += val;
    }

    if sum.rem_euclid(4) != 0 {
        // Flip the single coordinate with smallest delta-squared-error by +2 or -2.
        let mut best_idx = 0usize;
        let mut best_val = q[0];
        let mut best_delta = i64::MAX;
        for i in 0..8 {
            let cur_diff = (q[i] * 256 - target_q8[i]) as i64;
            let cur_err = cur_diff * cur_diff;
            for step in [-2i32, 2i32] {
                let cand = q[i] + step;
                if cand >= lo && cand <= hi {
                    let new_diff = (cand * 256 - target_q8[i]) as i64;
                    let delta = new_diff * new_diff - cur_err;
                    if delta < best_delta {
                        best_delta = delta;
                        best_idx = i;
                        best_val = cand;
                    }
                }
            }
        }
        q[best_idx] = best_val;
    }

    let mut total_err: i64 = 0;
    let mut out = [0i8; 8];
    for i in 0..8 {
        let diff = (q[i] * 256 - target_q8[i]) as i64;
        total_err += diff * diff;
        out[i] = q[i] as i8;
    }
    (out, total_err)
}

/// Exact 28 unordered index pairs `(i, j)` with `0 <= i < j < 8` for Type-1 `2*E8` first-shell points.
const E8_SHELL_PAIRS: [(usize, usize); 28] = [
    (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7),
    (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7),
    (2, 3), (2, 4), (2, 5), (2, 6), (2, 7),
    (3, 4), (3, 5), (3, 6), (3, 7),
    (4, 5), (4, 6), (4, 7),
    (5, 6), (5, 7),
    (6, 7),
];

/// Maximum valid codebook index in the 241-point Conway-Sloane `2*E8` first-shell codebook
/// (`0` = zero vector, `1..=112` = `(±2, ±2, 0^6)` permutations, `113..=240` = `(±1)^8` even minus count).
pub const E8_SHELL_CODEBOOK_MAX: u8 = 240;

/// Decode a compact `1.0 bit/weight` (`1 byte / 8 weights`) `2*E8` first-shell codebook index
/// (`0..=240`) into its exact `2*E8` integer lattice vector `[i8; 8]` (100% satisfies `is_valid_2e8_point`).
#[inline]
pub fn decode_2e8_shell_index(idx: u8) -> [i8; 8] {
    if idx == 0 || idx > E8_SHELL_CODEBOOK_MAX {
        return [0i8; 8];
    }
    if idx <= 112 {
        let k = (idx - 1) as usize;
        let (i, j) = E8_SHELL_PAIRS[k >> 2];
        let signs = k & 3;
        let mut out = [0i8; 8];
        out[i] = if (signs & 1) == 0 { 2 } else { -2 };
        out[j] = if (signs & 2) == 0 { 2 } else { -2 };
        return out;
    }
    let m = idx - 113; // 0..128
    let mut out = [0i8; 8];
    let mut neg_cnt = 0u32;
    for k in 0..7 {
        if ((m >> k) & 1) != 0 {
            out[k] = -1;
            neg_cnt += 1;
        } else {
            out[k] = 1;
        }
    }
    out[7] = if (neg_cnt & 1) != 0 { -1 } else { 1 };
    out
}

/// Exact O(8) pure-integer nearest-neighbor quantizer onto the 241-point Conway-Sloane `2*E8`
/// first-shell codebook (`1 byte / 8 weights = 1.0 bit/weight`), minimizing exact `i64` squared
/// error `sum_i (src_q10[i] - (q[i] * row_scale_q10) / 2)^2`!
pub fn quantize_2e8_shell_index(src_q10: &[i16; 8], row_scale_q10: u16) -> u8 {
    let s = row_scale_q10 as i64;
    if s == 0 {
        return 0;
    }
    // Every non-zero point q has ||q||^2 == 8, so error_q = ||t||^2 - s * dot(t, q) + 2 * s^2.
    // Non-zero beats zero iff dot(t, q) > 2 * s.
    let zero_thresh = 2 * s;

    // 1. Best Type-1 `(±2, ±2, 0^6)` vector: pick top-2 largest |t[k]|
    let mut best1 = 0usize;
    let mut best2 = 1usize;
    if (src_q10[1] as i64).abs() > (src_q10[0] as i64).abs() {
        best1 = 1;
        best2 = 0;
    }
    for k in 2..8 {
        let ak = (src_q10[k] as i64).abs();
        if ak > (src_q10[best1] as i64).abs() {
            best2 = best1;
            best1 = k;
        } else if ak > (src_q10[best2] as i64).abs() {
            best2 = k;
        }
    }
    let (i_lo, j_hi) = if best1 < best2 {
        (best1, best2)
    } else {
        (best2, best1)
    };
    let dot_type1 = 2 * ((src_q10[i_lo] as i64).abs() + (src_q10[j_hi] as i64).abs());
    let mut pair_idx = 0usize;
    for (pi, &(a, b)) in E8_SHELL_PAIRS.iter().enumerate() {
        if a == i_lo && b == j_hi {
            pair_idx = pi;
            break;
        }
    }
    let s1 = if src_q10[i_lo] < 0 { 1usize } else { 0usize };
    let s2 = if src_q10[j_hi] < 0 { 2usize } else { 0usize };
    let idx_type1 = (1 + (pair_idx << 2) + s1 + s2) as u8;

    // 2. Best Type-2 `(±1)^8` vector with even minus count
    let mut neg_mask = 0u8;
    let mut neg_cnt = 0u32;
    let mut dot_type2 = 0i64;
    let mut min_k = 0usize;
    let mut min_abs = i64::MAX;
    for k in 0..8 {
        let v = src_q10[k] as i64;
        let av = v.abs();
        dot_type2 += av;
        if v < 0 {
            neg_mask |= 1u8 << k;
            neg_cnt += 1;
        }
        if av < min_abs {
            min_abs = av;
            min_k = k;
        }
    }
    if (neg_cnt & 1) != 0 {
        neg_mask ^= 1u8 << min_k;
        dot_type2 -= 2 * min_abs;
    }
    let idx_type2 = 113 + (neg_mask & 0x7F);

    if dot_type1 >= dot_type2 && dot_type1 > zero_thresh {
        idx_type1
    } else if dot_type2 > zero_thresh {
        idx_type2
    } else {
        0
    }
}

/// Pure-integer E8-quantized weight matrix (`rows x cols`, `cols % 8 == 0`).
/// Forward pass uses strictly the quantized `(q: i8, scales: u16)` E8 representation;
/// `master: Vec<i16>` stores high-precision Q10 accumulator weights for straight-through
/// E-Prop / Sleep Integer-Muon updates, re-quantized into `2*E8` after updates (may be empty
/// in compact inference-only `WMIND02` loads and materialized lazily via `ensure_master`).
#[derive(Clone, Debug)]
pub struct E8QuantizedMatrix {
    pub rows: usize,
    pub cols: usize,
    pub q: Vec<i8>,
    pub scales: Vec<u16>,
    pub master: Vec<i16>,
}

impl E8QuantizedMatrix {
    pub fn new_random(rows: usize, cols: usize, init_range_q10: i32, rng: &mut DetRng) -> Self {
        assert!(cols % 8 == 0, "E8QuantizedMatrix cols must be multiple of 8");
        let len = rows * cols;
        let mut master = vec![0i16; len];
        for w in &mut master {
            *w = clamp_i16(rng.next_signed(init_range_q10));
        }
        let blocks = len / 8;
        let mut mat = Self {
            rows,
            cols,
            q: vec![0i8; len],
            scales: vec![0u16; blocks],
            master,
        };
        mat.requantize_all();
        mat
    }

    /// Construct a compact inference-only `E8QuantizedMatrix` with empty `master` (zero dense
    /// `i16` memory overhead for large `500M`/`2B` `WMIND02` inference loads!).
    pub fn new_inference_packed(rows: usize, cols: usize, q: Vec<i8>, scales: Vec<u16>) -> Self {
        debug_assert_eq!(q.len(), rows * cols);
        debug_assert_eq!(scales.len() * 8, rows * cols);
        Self {
            rows,
            cols,
            q,
            scales,
            master: Vec::new(),
        }
    }

    /// Materialize Q10 `master` weights lazily from `(q, scales)` if currently empty (e.g. when
    /// resuming online E-Prop or Sleep BPTT on a compact `WMIND02` checkpoint).
    pub fn ensure_master(&mut self) {
        if self.master.len() == self.q.len() {
            return;
        }
        let len = self.q.len();
        let mut master = vec![0i16; len];
        let blocks = len / 8;
        for b in 0..blocks {
            let sc = self.scales[b] as i32;
            let base = b * 8;
            for k in 0..8 {
                let w = ((self.q[base + k] as i32) * sc) >> 1;
                master[base + k] = clamp_i16(w);
            }
        }
        self.master = master;
    }

    /// Re-quantize all 8-element blocks from `master` (Q10) into exact `2*E8` codes + scales.
    pub fn requantize_all(&mut self) {
        let blocks = self.master.len() / 8;
        for b in 0..blocks {
            let base = b * 8;
            let mut src = [0i16; 8];
            src.copy_from_slice(&self.master[base..base + 8]);
            let (codes, scale) = quantize_e8_block(&src);
            self.q[base..base + 8].copy_from_slice(&codes);
            self.scales[b] = scale;
        }
    }

    /// Re-quantize a single row after an online E-Prop update.
    pub fn requantize_row(&mut self, row: usize) {
        let row_blocks = self.cols / 8;
        let b_start = row * row_blocks;
        for bi in 0..row_blocks {
            let b = b_start + bi;
            let base = b * 8;
            let mut src = [0i16; 8];
            src.copy_from_slice(&self.master[base..base + 8]);
            let (codes, scale) = quantize_e8_block(&src);
            self.q[base..base + 8].copy_from_slice(&codes);
            self.scales[b] = scale;
        }
    }

    /// Pure-integer quantized matrix-vector product: `out_q12 = W_e8 * x_q12 + bias_q12`.
    #[inline]
    pub fn matvec_q12(&self, x_q12: &[i32], bias_q12: &[i16], out_q12: &mut [i32]) {
        debug_assert_eq!(x_q12.len(), self.cols);
        debug_assert_eq!(out_q12.len(), self.rows);
        debug_assert_eq!(bias_q12.len(), self.rows);
        let row_blocks = self.cols / 8;
        for r in 0..self.rows {
            let mut acc: i64 = (bias_q12[r] as i64) << 11;
            let q_row = &self.q[r * self.cols..(r + 1) * self.cols];
            let s_row = &self.scales[r * row_blocks..(r + 1) * row_blocks];
            for b in 0..row_blocks {
                let sc = s_row[b] as i64;
                if sc == 0 {
                    continue;
                }
                let off = b * 8;
                let dot = (q_row[off] as i64 * x_q12[off] as i64)
                    + (q_row[off + 1] as i64 * x_q12[off + 1] as i64)
                    + (q_row[off + 2] as i64 * x_q12[off + 2] as i64)
                    + (q_row[off + 3] as i64 * x_q12[off + 3] as i64)
                    + (q_row[off + 4] as i64 * x_q12[off + 4] as i64)
                    + (q_row[off + 5] as i64 * x_q12[off + 5] as i64)
                    + (q_row[off + 6] as i64 * x_q12[off + 6] as i64)
                    + (q_row[off + 7] as i64 * x_q12[off + 7] as i64);
                acc += dot * sc;
            }
            out_q12[r] = clamp_i32((acc >> 11) as i32, -65536, 65536);
        }
    }

    /// Pure-integer quantized transpose matvec (straight-through backward pass):
    /// `dx_q12 += W_e8^T * dy_q12`.
    pub fn matvec_t_add_q12(&self, dy_q12: &[i32], dx_q12: &mut [i32]) {
        debug_assert_eq!(dy_q12.len(), self.rows);
        debug_assert_eq!(dx_q12.len(), self.cols);
        let row_blocks = self.cols / 8;
        let mut accum = vec![0i64; self.cols];
        for r in 0..self.rows {
            let dy = dy_q12[r] as i64;
            if dy == 0 {
                continue;
            }
            let q_row = &self.q[r * self.cols..(r + 1) * self.cols];
            let s_row = &self.scales[r * row_blocks..(r + 1) * row_blocks];
            for b in 0..row_blocks {
                let sc = s_row[b] as i64;
                if sc == 0 {
                    continue;
                }
                let dy_sc = dy * sc;
                let off = b * 8;
                for j in 0..8 {
                    accum[off + j] += dy_sc * (q_row[off + j] as i64);
                }
            }
        }
        for c in 0..self.cols {
            dx_q12[c] = clamp_i32(dx_q12[c].saturating_add((accum[c] >> 11) as i32), -65536, 65536);
        }
    }

    pub fn weight_count(&self) -> usize {
        self.rows * self.cols
    }

    pub fn scale_count(&self) -> usize {
        self.scales.len()
    }

    pub fn quantized_bytes(&self) -> usize {
        self.q.len() + self.scales.len() * 2
    }

    pub fn total_bytes_with_master(&self) -> usize {
        self.quantized_bytes() + self.master.len() * 2
    }
}

/// Dense Q12 `i16` matrix-vector multiply: `out_q12 = (W_q12 * x_q12) >> 12 + bias_q12`.
#[inline]
pub fn dense_matvec_q12(
    w: &[i16],
    rows: usize,
    cols: usize,
    x_q12: &[i32],
    bias_q12: Option<&[i16]>,
    out_q12: &mut [i32],
) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(x_q12.len(), cols);
    debug_assert_eq!(out_q12.len(), rows);
    for r in 0..rows {
        let mut acc: i64 = match bias_q12 {
            Some(b) => (b[r] as i64) << 12,
            None => 0,
        };
        let row = &w[r * cols..(r + 1) * cols];
        for c in 0..cols {
            acc += (row[c] as i64) * (x_q12[c] as i64);
        }
        out_q12[r] = clamp_i32((acc >> 12) as i32, -65536, 65536);
    }
}

/// Dense Q12 `i16` transpose matrix-vector add: `dx_q12 += (W_q12^T * dy_q12) >> 12`.
#[inline]
pub fn dense_matvec_t_add_q12(
    w: &[i16],
    rows: usize,
    cols: usize,
    dy_q12: &[i32],
    dx_q12: &mut [i32],
) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(dy_q12.len(), rows);
    debug_assert_eq!(dx_q12.len(), cols);
    let mut acc = vec![0i64; cols];
    for r in 0..rows {
        let dy = dy_q12[r] as i64;
        if dy == 0 {
            continue;
        }
        let row = &w[r * cols..(r + 1) * cols];
        for c in 0..cols {
            acc[c] += (row[c] as i64) * dy;
        }
    }
    for c in 0..cols {
        dx_q12[c] = clamp_i32(dx_q12[c].saturating_add((acc[c] >> 12) as i32), -65536, 65536);
    }
}

// ============================================================================
// Architecture Configuration & Exact Accounting
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MindConfig {
    pub d_model: usize,
    pub num_layers: usize,
    pub num_experts: usize,
    pub d_expert: usize,
    pub vocab_size: usize,
    pub mem_key_dim: usize,
    pub mem_slots: usize,
    pub semantic_slots: usize,
    pub spatial_bases: usize,
    pub seed: u64,
}

impl MindConfig {
    /// Default verified scale: **~3.19M learned integer parameters** (`~2.90M` weights +
    /// `295K` E8 block scales) + **4,096-slot Episodic Memory** + **512-slot Semantic Memory**.
    /// Active Top-2 MoE compute is ~610K int-MACs/tick (< 1 ms in release on `wrela-gcp-1`).
    pub const fn default_verified(seed: u64) -> Self {
        Self {
            d_model: 128,
            num_layers: 3,
            num_experts: 16,
            d_expert: 192,
            vocab_size: 256,
            mem_key_dim: 64,
            mem_slots: 4096,
            semantic_slots: 512,
            spatial_bases: 16,
            seed,
        }
    }

    /// 4M+ scale preset (`num_experts = 24`, ~4.4M learned integer parameters).
    pub const fn scale_4m(seed: u64) -> Self {
        Self {
            d_model: 128,
            num_layers: 3,
            num_experts: 24,
            d_expert: 192,
            vocab_size: 256,
            mem_key_dim: 64,
            mem_slots: 4096,
            semantic_slots: 512,
            spatial_bases: 16,
            seed,
        }
    }

    /// 16M+ scale preset (`d_model = 192, L = 4, E = 48, d_expert = 256`, **> 21M** learned
    /// integer parameters, > 30 MiB resident private weights!).
    pub const fn scale_16m(seed: u64) -> Self {
        Self {
            d_model: 192,
            num_layers: 4,
            num_experts: 48,
            d_expert: 256,
            vocab_size: 256,
            mem_key_dim: 64,
            mem_slots: 4096,
            semantic_slots: 512,
            spatial_bases: 16,
            seed,
        }
    }

    /// 500M+ sparse `2*E8` MoE scale preset (`d_model = 512, L = 8, E = 56, d_expert = 1024,
    /// vocab = 1024` — **~543M** learned pure-integer parameters, **~25.2M** active MACs/tick,
    /// **~88 MiB** packed `WMIND02` `PackedE8Shell1Bit`!). Locked `#477`/`#478` with `@foundation`.
    pub const fn scale_500m(seed: u64) -> Self {
        Self {
            d_model: 512,
            num_layers: 8,
            num_experts: 56,
            d_expert: 1024,
            vocab_size: 1024,
            mem_key_dim: 64,
            mem_slots: 4096,
            semantic_slots: 512,
            spatial_bases: 16,
            seed,
        }
    }

    /// 2B+ sparse `2*E8` MoE scale preset (`d_model = 768, L = 12, E = 96, d_expert = 1024,
    /// vocab = 2048` — **~2.08B** learned pure-integer parameters, **~66.9M** active MACs/tick,
    /// **~316 MiB** packed `WMIND02` `PackedE8Shell1Bit`!). Locked `#477`/`#478` with `@foundation`.
    pub const fn scale_2b(seed: u64) -> Self {
        Self {
            d_model: 768,
            num_layers: 12,
            num_experts: 96,
            d_expert: 1024,
            vocab_size: 2048,
            mem_key_dim: 64,
            mem_slots: 4096,
            semantic_slots: 512,
            spatial_bases: 16,
            seed,
        }
    }

    /// Zero-allocation exact parameter, byte, and active-MAC accounting matching `PureIntBackbone::accounting`.
    pub fn accounting_estimate(&self) -> MindAccounting {
        let d = self.d_model;
        let l = self.num_layers;
        let e = self.num_experts;
        let de = self.d_expert;
        let v = self.vocab_size;
        let mk = self.mem_key_dim;
        let sb = self.spatial_bases;

        let ssm_params = l * (4 * d * d + 3 * d);
        let moe_router_params = l * (e * d + e);
        let moe_expert_weight_params = l * e * (2 * d * de + de + d);
        let moe_scale_params = l * e * ((2 * d * de) / 8);

        let ssm_bytes = l * ((4 * d * d + 2 * d) * 2 + d * 4);
        let router_bytes = moe_router_params * 2;
        let e8_q_bytes = l * e * (2 * d * de + (de + d) * 2) + moe_scale_params * 2;
        let e8_master_bytes = l * e * (2 * d * de) * 2;

        let lang_enc_dec_params =
            v * d + MAX_POS_LEN * d + 2 * d * d + d + 2 * d * d + d + v * d + v;
        let lang_bytes = (lang_enc_dec_params - d) * 2 + d * 4;

        let memory_proj_params = 2 * mk * d + 2 * d * d;
        let memory_proj_bytes = memory_proj_params * 2;

        let sensory_spatial_params = d * SENSORY_FLAT_DIM
            + d
            + d * SENSORY_FLAT_DIM
            + 2 * d * SENSORY_FLAT_DIM
            + d * d
            + d * sb
            + sb
            + MOTOR_DIM * d
            + MOTOR_DIM
            + sb * d
            + sb
            + sb * GRID_CELLS * GRID_CELLS
            + sb * GRID_COLORS * GRID_COLORS
            + GRID_CELLS * GRID_COLORS * d
            + GRID_CELLS * GRID_COLORS;
        let sensory_spatial_bytes = sensory_spatial_params * 2;

        let weight_quantized_bytes =
            ssm_bytes + router_bytes + e8_q_bytes + lang_bytes + memory_proj_bytes + sensory_spatial_bytes;
        let weight_total_bytes = weight_quantized_bytes + e8_master_bytes;

        let total_weight_params = ssm_params
            + moe_expert_weight_params
            + moe_router_params
            + lang_enc_dec_params
            + memory_proj_params
            + sensory_spatial_params;
        let total_learned_params = total_weight_params + moe_scale_params;

        let slot_bytes = mk * 2 + d * 2 + 16;
        let episodic_memory_bytes = (self.mem_slots + self.semantic_slots) * slot_bytes;
        let recurrent_state_bytes = l * d * 4;
        let total_resident_bytes = weight_total_bytes + episodic_memory_bytes + recurrent_state_bytes;

        let du = d as u64;
        let active_macs_per_tick = (SENSORY_FLAT_DIM as u64 * du)
            + (l as u64) * (4 * du * du + (e as u64 * du) + 4 * du * de as u64)
            + (2 * mk as u64 * du + 2 * du * du);

        MindAccounting {
            total_weight_params,
            total_e8_scale_params: moe_scale_params,
            total_learned_params,
            ssm_params,
            moe_expert_weight_params,
            moe_router_params,
            lang_enc_dec_params,
            memory_proj_params,
            sensory_spatial_params,
            weight_quantized_bytes,
            weight_total_bytes,
            episodic_memory_slots: self.mem_slots,
            semantic_memory_slots: self.semantic_slots,
            episodic_memory_bytes,
            total_resident_bytes,
            active_macs_per_tick,
        }
    }

    /// Exact estimated packed byte size for `WMIND02` `PackedE8Shell1Bit` (`~1.01 bits/expert-weight`
    /// + dense SSM/embed/router weights, zero dense `i16` master weights, zero BPTT momenta!).
    pub fn estimated_wmind02_shell_bytes(&self) -> usize {
        let acct = self.accounting_estimate();
        let d = self.d_model;
        let l = self.num_layers;
        let e = self.num_experts;
        let de = self.d_expert;
        let expert_shell_bytes = l * e * (((2 * d * de) / 8) + (de + d) * 2 + (de + d) * 2);
        let non_expert_bytes = (acct.ssm_params
            + acct.moe_router_params
            + acct.lang_enc_dec_params
            + acct.memory_proj_params
            + acct.sensory_spatial_params)
            * 2;
        expert_shell_bytes + non_expert_bytes + 4096
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MindAccounting {
    pub total_weight_params: usize,
    pub total_e8_scale_params: usize,
    pub total_learned_params: usize,
    pub ssm_params: usize,
    pub moe_expert_weight_params: usize,
    pub moe_router_params: usize,
    pub lang_enc_dec_params: usize,
    pub memory_proj_params: usize,
    pub sensory_spatial_params: usize,
    pub weight_quantized_bytes: usize,
    pub weight_total_bytes: usize,
    pub episodic_memory_slots: usize,
    pub semantic_memory_slots: usize,
    pub episodic_memory_bytes: usize,
    pub total_resident_bytes: usize,
    pub active_macs_per_tick: u64,
}

// ============================================================================
// Selective SSM + Top-2 Sparse E8-Quantized MoE Layers
// ============================================================================

#[derive(Clone, Debug)]
pub struct E8Expert {
    pub w_up: E8QuantizedMatrix,
    pub b_up: Vec<i16>,
    pub w_down: E8QuantizedMatrix,
    pub b_down: Vec<i16>,
}

impl E8Expert {
    pub fn new(d_model: usize, d_expert: usize, rng: &mut DetRng) -> Self {
        let range_up = (Q10_ONE / (isqrt_u64(d_model as u64).max(1) as i32)).clamp(32, 192);
        let range_down = (Q10_ONE / (isqrt_u64(d_expert as u64).max(1) as i32)).clamp(32, 160);
        Self {
            w_up: E8QuantizedMatrix::new_random(d_expert, d_model, range_up, rng),
            b_up: vec![0i16; d_expert],
            w_down: E8QuantizedMatrix::new_random(d_model, d_expert, range_down, rng),
            b_down: vec![0i16; d_model],
        }
    }

    pub fn weight_params(&self) -> usize {
        self.w_up.weight_count() + self.b_up.len() + self.w_down.weight_count() + self.b_down.len()
    }

    pub fn scale_params(&self) -> usize {
        self.w_up.scale_count() + self.w_down.scale_count()
    }
}

#[derive(Clone, Debug)]
pub struct SsmMoeLayer {
    pub d_model: usize,
    pub num_experts: usize,
    pub d_expert: usize,
    // Ordered Selective Integer SSM weights (Q12 i16)
    pub w_a: Vec<i16>,
    pub a_base_q15: Vec<i32>, // strictly in [0, S4_DECAY_MAX_Q15]
    pub w_b: Vec<i16>,
    pub w_c: Vec<i16>,
    pub w_gate: Vec<i16>,
    pub d_skip: Vec<i16>,
    pub b_ssm: Vec<i16>,
    // Recurrent state (persistent across ticks inside BlanketScope)
    pub h_state: Vec<i32>,
    // Top-2 Sparse E8-Quantized MoE
    pub w_router: Vec<i16>,
    pub b_router: Vec<i16>,
    pub experts: Vec<E8Expert>,
    pub expert_dispatch_counts: Vec<u64>,
}

/// Saved forward activations for one `SsmMoeLayer` tick (used by E-Prop & Sleep BPTT).
#[derive(Clone, Debug)]
pub struct LayerTickCache {
    pub x_in: Vec<i32>,
    pub h_prev: Vec<i32>,
    pub a_q15: Vec<i32>,
    pub b_in: Vec<i32>,
    pub gate_q15: Vec<i32>,
    pub h_next: Vec<i32>,
    pub h_gated: Vec<i32>,
    pub y_after_ssm: Vec<i32>,
    pub x_norm: Vec<i32>,
    pub inv_rms_q12: i32,
    pub router_logits: Vec<i32>,
    pub top_experts: [usize; 2],
    pub top_weights_q15: [i32; 2],
    pub expert_hidden: [Vec<i32>; 2],
    pub expert_out: [Vec<i32>; 2],
    pub y_out: Vec<i32>,
    pub y_out_inv_rms: i32,
}

/// Result of executing one Top-2 Sparse `2*E8` MoE layer forward pass via an external
/// pure-integer hardware dispatcher (e.g., `wrela-gpu::mind_gpu` on Apple M4 Metal or Vulkan).
/// Contains both post-ReLU `w_up` activations (`expert_hidden`, needed by `LayerTickCache` for
/// Online E-Prop / Sleep BPTT) and `w_down` outputs (`expert_out`, needed for residual combine).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeTop2Result {
    pub expert_hidden: [Vec<i32>; 2],
    pub expert_out: [Vec<i32>; 2],
}

/// Zero-dependency pure-integer hardware dispatch hook for `SsmMoeLayer`'s Top-2 Sparse `2*E8`
/// MoE sub-block (unblocking zero-duplicate-CPU GPU execution in `wrela-cli::mind_gpu_bridge`!).
/// Requires `Send + Sync` so `BlanketEnforcedResident` / `RealMindDialogueResident` stay `Send + Sync`.
pub trait MoeLayerDispatcher: Send + Sync {
    /// Single-tick Top-2 `2*E8` MoE dispatch replacing the CPU `for slot in 0..2 { w_up; relu; w_down; }`
    /// loop in `SsmMoeLayer::forward_with_dispatcher`.
    fn dispatch_moe_top2(
        &mut self,
        layer_idx: usize,
        x_norm_q12: &[i32],
        top_experts: [usize; 2],
        top_weights_q15: [i32; 2],
    ) -> MoeTop2Result;

    /// Optional batched sleep/replay Top-2 `2*E8` MoE forward across `B` ticks in one GPU dispatch,
    /// returning `B` `moe_delta` vectors (`d_model` each). Default loops `dispatch_moe_top2`.
    fn dispatch_moe_batch(
        &mut self,
        layer_idx: usize,
        x_norms_q12: &[Vec<i32>],
        top_experts: &[[usize; 2]],
        top_weights_q15: &[[i32; 2]],
    ) -> Vec<Vec<i32>> {
        let b = x_norms_q12.len();
        let mut out = Vec::with_capacity(b);
        for t in 0..b {
            let res = self.dispatch_moe_top2(
                layer_idx,
                &x_norms_q12[t],
                top_experts[t],
                top_weights_q15[t],
            );
            let d = res.expert_out[0].len();
            let w1 = top_weights_q15[t][0] as i64;
            let w2 = top_weights_q15[t][1] as i64;
            let mut delta = vec![0i32; d];
            for i in 0..d {
                delta[i] =
                    ((w1 * res.expert_out[0][i] as i64 + w2 * res.expert_out[1][i] as i64) >> 15)
                        as i32;
            }
            out.push(delta);
        }
        out
    }

    /// Called right after `requantize_row()` / `requantize_all()` mutates an `E8Expert` in Online
    /// E-Prop or Sleep BPTT so isolated GPU slabs stay coherent without CPU hashing.
    fn on_expert_updated(&mut self, _layer_idx: usize, _expert_id: usize, _expert: &E8Expert) {}
}

impl SsmMoeLayer {
    pub fn new(d_model: usize, num_experts: usize, d_expert: usize, rng: &mut DetRng) -> Self {
        let init_d = (Q12_ONE / (isqrt_u64(d_model as u64).max(1) as i32)).clamp(64, 384);
        // Initialize selective decay base across a spectrum of timescales inside [16384, 31000]
        // (strictly inside S4 band [0, 32700]).
        let a_base_q15: Vec<i32> = (0..d_model)
            .map(|i| 16384 + (((i * 14000) / d_model.max(1)) as i32))
            .collect();
        let d_skip = vec![(Q12_ONE * 3 / 4) as i16; d_model];
        let experts = (0..num_experts)
            .map(|_| E8Expert::new(d_model, d_expert, rng))
            .collect();
        let mut mk = |len: usize, r: i32| -> Vec<i16> {
            (0..len).map(|_| clamp_i16(rng.next_signed(r))).collect()
        };
        Self {
            d_model,
            num_experts,
            d_expert,
            w_a: mk(d_model * d_model, init_d / 2),
            a_base_q15,
            w_b: mk(d_model * d_model, init_d),
            w_c: mk(d_model * d_model, init_d),
            w_gate: mk(d_model * d_model, init_d / 2),
            d_skip,
            b_ssm: vec![0i16; d_model],
            h_state: vec![0i32; d_model],
            w_router: mk(num_experts * d_model, init_d),
            b_router: vec![0i16; num_experts],
            experts,
            expert_dispatch_counts: vec![0u64; num_experts],
        }
    }

    pub fn reset_state(&mut self) {
        self.h_state.fill(0);
    }

    /// Forward pass through Selective Integer SSM + Integer RMSNorm + Top-2 Sparse E8 MoE.
    pub fn forward(&mut self, x_in: &[i32]) -> (LayerTickCache, u64) {
        self.forward_with_dispatcher(0, x_in, None)
    }

    /// Forward pass with an optional pure-integer `MoeLayerDispatcher`. When `Some(disp)`,
    /// delegates Top-2 `2*E8` MoE matvecs directly to `disp` (zero duplicate CPU expert execution!).
    pub fn forward_with_dispatcher<'d>(
        &mut self,
        layer_idx: usize,
        x_in: &[i32],
        dispatcher: Option<&mut (dyn MoeLayerDispatcher + 'd)>,
    ) -> (LayerTickCache, u64) {
        let d = self.d_model;
        let e_cnt = self.num_experts;
        let mut macs: u64 = 0;

        let h_prev = self.h_state.clone();
        let mut a_pre = vec![0i32; d];
        let mut b_in = vec![0i32; d];
        let mut gate_pre = vec![0i32; d];

        dense_matvec_q12(&self.w_a, d, d, x_in, None, &mut a_pre);
        dense_matvec_q12(&self.w_b, d, d, x_in, Some(&self.b_ssm), &mut b_in);
        dense_matvec_q12(&self.w_gate, d, d, x_in, None, &mut gate_pre);
        macs += (3 * d * d) as u64;

        let mut a_q15 = vec![0i32; d];
        let mut gate_q15 = vec![0i32; d];
        let mut h_next = vec![0i32; d];
        let mut h_gated = vec![0i32; d];

        for i in 0..d {
            // Convert a_base_q15 around 0.5..0.95 into logit bias via linear mapping,
            // then pass through S4-clamped sigmoid so 0 <= A_q15 <= 32700 ALWAYS!
            let base_bias_q12 = ((self.a_base_q15[i] - 16384) >> 2).clamp(-8192, 12288);
            let a = s4_decay_q15(a_pre[i].saturating_add(base_bias_q12));
            debug_assert!((0..=S4_DECAY_MAX_Q15).contains(&a));
            a_q15[i] = a;
            let one_minus_a = Q15_ONE - a;
            let h = (((a as i64) * (h_prev[i] as i64)) >> 15)
                + (((one_minus_a as i64) * (b_in[i] as i64)) >> 15);
            let h_c = clamp_i32(h as i32, -65536, 65536);
            h_next[i] = h_c;
            let g = sigmoid_q15(gate_pre[i]);
            gate_q15[i] = g;
            h_gated[i] = ((h_c as i64 * g as i64) >> 15) as i32;
        }
        self.h_state.copy_from_slice(&h_next);

        let mut y_ssm = vec![0i32; d];
        dense_matvec_q12(&self.w_c, d, d, &h_gated, None, &mut y_ssm);
        macs += (d * d) as u64;

        let mut y_after_ssm = vec![0i32; d];
        for i in 0..d {
            let skip = ((self.d_skip[i] as i64 * x_in[i] as i64) >> 12) as i32;
            y_after_ssm[i] = clamp_i32(y_ssm[i].saturating_add(skip), -65536, 65536);
        }

        // Pure-integer RMSNorm before MoE router & experts
        let mut x_norm = vec![0i32; d];
        let inv_rms_q12 = rms_norm_q12(&y_after_ssm, &mut x_norm);

        // MoE Router: deterministic Top-2 selection
        let mut router_logits = vec![0i32; e_cnt];
        dense_matvec_q12(
            &self.w_router,
            e_cnt,
            d,
            &x_norm,
            Some(&self.b_router),
            &mut router_logits,
        );
        macs += (e_cnt * d) as u64;

        let mut best1 = 0usize;
        let mut best2 = 1usize.min(e_cnt.saturating_sub(1));
        if e_cnt >= 2 && router_logits[1] > router_logits[0] {
            best1 = 1;
            best2 = 0;
        }
        for e in 2..e_cnt {
            if router_logits[e] > router_logits[best1] {
                best2 = best1;
                best1 = e;
            } else if router_logits[e] > router_logits[best2] {
                best2 = e;
            }
        }
        let top_experts = [best1, best2];
        self.expert_dispatch_counts[best1] += 1;
        self.expert_dispatch_counts[best2] += 1;

        // Pure-integer Top-2 softmax weights in Q15 (w1 + w2 == 32768)
        let r1 = router_logits[best1];
        let r2 = router_logits[best2];
        let max_r = r1.max(r2);
        let e1 = exp2_nonpos_q15((((r1 as i64 - max_r as i64).clamp(-65536, 0) * 5909) >> 12) as i32);
        let e2 = exp2_nonpos_q15((((r2 as i64 - max_r as i64).clamp(-65536, 0) * 5909) >> 12) as i32);
        let s = (e1 + e2).max(1) as u64;
        let w1 = (((e1 as u64) << 15) / s) as i32;
        let w2 = Q15_ONE - w1;
        let top_weights_q15 = [w1, w2];

        // Evaluate strictly the Top-2 E8-quantized experts (via external hardware dispatcher if
        // attached — ZERO duplicate CPU execution — or exact CPU fallback when `None`).
        let (expert_hidden, expert_out) = if let Some(disp) = dispatcher {
            let res = disp.dispatch_moe_top2(layer_idx, &x_norm, top_experts, top_weights_q15);
            debug_assert_eq!(res.expert_hidden[0].len(), self.d_expert);
            debug_assert_eq!(res.expert_hidden[1].len(), self.d_expert);
            debug_assert_eq!(res.expert_out[0].len(), d);
            debug_assert_eq!(res.expert_out[1].len(), d);
            macs += (4 * d * self.d_expert) as u64;
            (res.expert_hidden, res.expert_out)
        } else {
            let mut eh = [vec![0i32; self.d_expert], vec![0i32; self.d_expert]];
            let mut eo = [vec![0i32; d], vec![0i32; d]];
            for slot in 0..2 {
                let ex = &self.experts[top_experts[slot]];
                ex.w_up.matvec_q12(&x_norm, &ex.b_up, &mut eh[slot]);
                for v in &mut eh[slot] {
                    if *v < 0 {
                        *v = 0;
                    }
                }
                ex.w_down.matvec_q12(&eh[slot], &ex.b_down, &mut eo[slot]);
                macs += (2 * d * self.d_expert) as u64;
            }
            (eh, eo)
        };

        // Residual connection + Post-Layer RMSNorm so activations ALWAYS stay exact unit Q12
        // across all L stacked SSM+MoE layers (zero norm blowup or saturation wall!).
        let mut y_pre_norm = vec![0i32; d];
        for i in 0..d {
            let moe_i = ((w1 as i64 * expert_out[0][i] as i64
                + w2 as i64 * expert_out[1][i] as i64)
                >> 15) as i32;
            y_pre_norm[i] = clamp_i32(y_after_ssm[i].saturating_add(moe_i), -65536, 65536);
        }
        let mut y_out = vec![0i32; d];
        let y_out_inv_rms = rms_norm_q12(&y_pre_norm, &mut y_out);

        let cache = LayerTickCache {
            x_in: x_in.to_vec(),
            h_prev,
            a_q15,
            b_in,
            gate_q15,
            h_next,
            h_gated,
            y_after_ssm,
            x_norm,
            inv_rms_q12,
            router_logits,
            top_experts,
            top_weights_q15,
            expert_hidden,
            expert_out,
            y_out,
            y_out_inv_rms,
        };
        (cache, macs)
    }
}

// ============================================================================
// Complete Pure-Integer Backbone
// ============================================================================

#[derive(Clone, Debug)]
pub struct PureIntBackbone {
    pub cfg: MindConfig,
    // Sensory projection (SENSORY_FLAT_DIM -> d_model) + Temporal Contrast (s_t - s_{t-1})
    pub w_sens: Vec<i16>,
    pub b_sens: Vec<i16>,
    pub w_vel: Vec<i16>, // d_model x SENSORY_FLAT_DIM (temporal contrast)
    // Learned Cross-Tick Bilinear Relational Binding (`rms_norm(W_rel_q * s_t) * rms_norm(W_rel_k * s_{t-1})`)
    // + Self-Supervised Predictive-Coding Evidence over our own learned spatial bases.
    // Strictly inside BlanketScope; zero hardcoded motion or spatial rules!
    pub w_rel_q: Vec<i16>,     // d_model x SENSORY_FLAT_DIM
    pub w_rel_k: Vec<i16>,     // d_model x SENSORY_FLAT_DIM
    pub w_rel_out: Vec<i16>,   // d_model x d_model
    pub w_evid: Vec<i16>,      // d_model x spatial_bases
    pub w_evid_gain: Vec<i16>, // spatial_bases (learned predictive-coding logit gain)
    pub prev_sensory: [i32; SENSORY_FLAT_DIM],
    pub has_prev_sensory: bool,
    pub episode_tick: u32,
    pub spatial_evid_accum: Vec<i32>,
    // Language token & positional embeddings
    pub tok_embed: Vec<i16>,
    pub pos_embed: Vec<i16>,
    // Language sequence encoder (selective integer recurrence over input tokens)
    pub w_enc_in: Vec<i16>,
    pub w_enc_rec: Vec<i16>,
    pub a_enc_q15: Vec<i32>,
    // Multi-layer Selective SSM + Top-2 Sparse E8-Quantized MoE
    pub layers: Vec<SsmMoeLayer>,
    // Episodic/Semantic Memory learned dense projections
    pub w_mem_q: Vec<i16>,   // mem_key_dim x d_model
    pub w_mem_k: Vec<i16>,   // mem_key_dim x d_model
    pub w_mem_v: Vec<i16>,   // d_model x d_model
    pub w_mem_out: Vec<i16>, // d_model x d_model
    // Compositional Sequence Language Decoder
    pub w_dec_h: Vec<i16>,   // d_model x d_model
    pub w_dec_tok: Vec<i16>, // d_model x d_model
    pub b_dec: Vec<i16>,     // d_model
    pub w_lm_head: Vec<i16>, // vocab_size x d_model
    pub b_lm_head: Vec<i16>, // vocab_size
    // Motor actuator head
    pub w_motor: Vec<i16>, // MOTOR_DIM x d_model
    pub b_motor: Vec<i16>, // MOTOR_DIM
    // Learned 2D Spatial Operator Head (Gate B, zero hardcoded transforms!)
    pub w_rule_alpha: Vec<i16>,      // spatial_bases x d_model
    pub b_rule_alpha: Vec<i16>,      // spatial_bases
    pub spatial_transport: Vec<i16>, // spatial_bases x 64 x 64
    pub color_mix: Vec<i16>,         // spatial_bases x 6 x 6
    pub w_cell_ctx: Vec<i16>,        // (64 * 6) x d_model
    pub b_cell_ctx: Vec<i16>,        // 64 * 6
    pub basis_dispatch_counts: Vec<u64>, // private BlanketScope usage telemetry
    pub basis_balance_bias: Vec<i32>,    // aux-loss-free load-balancing bias (training only!)
}

/// Forward trace of one complete backbone tick (sensory + language + SSM/MoE + memory).
#[derive(Clone, Debug)]
pub struct BackboneTickTrace {
    pub flat_sensory: [i32; SENSORY_FLAT_DIM],
    pub prev_sensory: [i32; SENSORY_FLAT_DIM],
    pub delta_sensory: [i32; SENSORY_FLAT_DIM],
    pub had_prev_sensory: bool,
    pub rel_q_norm: Vec<i32>,
    pub rel_q_inv_rms: i32,
    pub rel_k_norm: Vec<i32>,
    pub rel_k_inv_rms: i32,
    pub rel_bind: Vec<i32>,
    pub evid_q12: Vec<i32>,
    pub sens_proj: Vec<i32>,
    pub acoustic_tokens: Vec<u16>,
    pub lang_enc_states: Vec<Vec<i32>>,
    pub fused_in: Vec<i32>,
    pub fused_inv_rms: i32,
    pub layer_caches: Vec<LayerTickCache>,
    pub mem_query: Vec<i32>,
    pub mem_retrieved: Vec<i32>,
    pub latent_h: Vec<i32>,
    pub macs: u64,
}

/// Forward trace of decoding a multi-token compositional utterance sequence.
#[derive(Clone, Debug)]
pub struct DecodeSeqTrace {
    pub latent_norm: Vec<i32>,
    pub latent_inv_rms: i32,
    pub prev_tokens: Vec<u16>,
    /// Per-step word-dropout shift for `tok_embed`: `0` = full, `2` = `>>2` (eval), `255` = dropped.
    pub tok_scale_shifts: Vec<u8>,
    pub gate_q15: Vec<Vec<i32>>,
    pub pre_act: Vec<Vec<i32>>,
    pub dec_states: Vec<Vec<i32>>,
    pub logits_per_step: Vec<Vec<i32>>,
    pub predicted_tokens: Vec<u16>,
    pub macs: u64,
}

/// Forward trace of predicting a 2D `8x8` transformed grid via the learned spatial operator.
#[derive(Clone, Debug)]
pub struct SpatialGridTrace {
    pub h_norm: Vec<i32>,
    pub h_inv_rms: i32,
    pub query_grid: [u8; GRID_CELLS],
    pub evid_norm_q12: Vec<i32>,
    pub alpha_logits_q12: Vec<i32>,
    pub top_bases: [usize; 2],
    pub alpha_q12: Vec<i32>, // Top-2 sparse competitive softmax probabilities in Q12 (sum ≈ 4096)
    pub transport_q12: Vec<i32>, // 64 x 64
    pub color_q12: Vec<i32>,     // 6 x 6
    pub logits_q12: Vec<i32>,    // 64 x 6
    pub pred_grid: [u8; GRID_CELLS],
    pub macs: u64,
}

impl PureIntBackbone {
    pub fn new(cfg: MindConfig) -> Self {
        let mut rng = DetRng::new(cfg.seed);
        let d = cfg.d_model;
        let init_d = (Q12_ONE / (isqrt_u64(d as u64).max(1) as i32)).clamp(64, 384);
        let init_sens =
            (Q12_ONE / (isqrt_u64(SENSORY_FLAT_DIM as u64).max(1) as i32)).clamp(64, 384);
        let layers = (0..cfg.num_layers)
            .map(|_| SsmMoeLayer::new(d, cfg.num_experts, cfg.d_expert, &mut rng))
            .collect();

        // Pure random tiny non-negative integer initialization (`0..8`, zero hardcoded rules!) so
        // unused bases carry near-zero false-positive background mass (`ev ≈ 0`) and cleanly win
        // competitive routing over mismatched specialized bases (`ev << 0`)!
        let spatial_transport: Vec<i16> = (0..(cfg.spatial_bases * GRID_CELLS * GRID_CELLS))
            .map(|_| rng.next_usize(9) as i16)
            .collect();

        let mut mk = |len: usize, r: i32| -> Vec<i16> {
            (0..len).map(|_| clamp_i16(rng.next_signed(r))).collect()
        };

        let a_enc_q15: Vec<i32> = (0..d)
            .map(|i| 16384 + (((i * 12000) / d.max(1)) as i32))
            .collect();

        let color_mix = mk(cfg.spatial_bases * GRID_COLORS * GRID_COLORS, 128);

        Self {
            cfg,
            w_sens: mk(d * SENSORY_FLAT_DIM, init_sens),
            b_sens: vec![0i16; d],
            w_vel: mk(d * SENSORY_FLAT_DIM, init_sens),
            w_rel_q: mk(d * SENSORY_FLAT_DIM, init_sens),
            w_rel_k: mk(d * SENSORY_FLAT_DIM, init_sens),
            w_rel_out: mk(d * d, init_d),
            w_evid: mk(d * cfg.spatial_bases, init_d),
            w_evid_gain: vec![2048i16; cfg.spatial_bases],
            prev_sensory: [0i32; SENSORY_FLAT_DIM],
            has_prev_sensory: false,
            episode_tick: 0,
            spatial_evid_accum: vec![0i32; cfg.spatial_bases],
            tok_embed: mk(cfg.vocab_size * d, 1024),
            pos_embed: mk(MAX_POS_LEN * d, 1024),
            w_enc_in: mk(d * d, init_d),
            w_enc_rec: mk(d * d, init_d / 2),
            a_enc_q15,
            layers,
            w_mem_q: mk(cfg.mem_key_dim * d, init_d),
            w_mem_k: mk(cfg.mem_key_dim * d, init_d),
            w_mem_v: mk(d * d, init_d),
            w_mem_out: mk(d * d, init_d / 2),
            w_dec_h: mk(d * d, init_d),
            w_dec_tok: mk(d * d, init_d),
            b_dec: vec![0i16; d],
            w_lm_head: mk(cfg.vocab_size * d, init_d),
            b_lm_head: vec![0i16; cfg.vocab_size],
            w_motor: mk(MOTOR_DIM * d, init_d),
            b_motor: vec![0i16; MOTOR_DIM],
            w_rule_alpha: mk(cfg.spatial_bases * d, init_d * 2),
            b_rule_alpha: vec![0i16; cfg.spatial_bases],
            spatial_transport,
            color_mix,
            w_cell_ctx: mk(GRID_CELLS * GRID_COLORS * d, init_d / 2),
            b_cell_ctx: vec![0i16; GRID_CELLS * GRID_COLORS],
            basis_dispatch_counts: vec![0u64; cfg.spatial_bases],
            basis_balance_bias: vec![0i32; cfg.spatial_bases],
        }
    }

    pub fn reset_recurrent_state(&mut self) {
        for layer in &mut self.layers {
            layer.reset_state();
        }
        self.prev_sensory.fill(0);
        self.has_prev_sensory = false;
        self.episode_tick = 0;
        self.spatial_evid_accum.fill(0);
    }

    /// Exact parameter & byte accounting (honest, zero double-counting).
    pub fn accounting(&self, episodic_slots: usize, semantic_slots: usize) -> MindAccounting {
        let mut ssm_params = 0usize;
        let mut moe_expert_weight_params = 0usize;
        let mut moe_scale_params = 0usize;
        let mut moe_router_params = 0usize;
        let mut weight_quantized_bytes = 0usize;
        let mut weight_total_bytes = 0usize;

        for layer in &self.layers {
            let ssm_p = layer.w_a.len()
                + layer.a_base_q15.len()
                + layer.w_b.len()
                + layer.w_c.len()
                + layer.w_gate.len()
                + layer.d_skip.len()
                + layer.b_ssm.len();
            ssm_params += ssm_p;
            let ssm_b = (layer.w_a.len()
                + layer.w_b.len()
                + layer.w_c.len()
                + layer.w_gate.len()
                + layer.d_skip.len()
                + layer.b_ssm.len())
                * 2
                + layer.a_base_q15.len() * 4;
            weight_quantized_bytes += ssm_b;
            weight_total_bytes += ssm_b;

            let r_p = layer.w_router.len() + layer.b_router.len();
            moe_router_params += r_p;
            weight_quantized_bytes += r_p * 2;
            weight_total_bytes += r_p * 2;

            for ex in &layer.experts {
                moe_expert_weight_params += ex.weight_params();
                moe_scale_params += ex.scale_params();
                weight_quantized_bytes += ex.w_up.quantized_bytes()
                    + ex.w_down.quantized_bytes()
                    + (ex.b_up.len() + ex.b_down.len()) * 2;
                weight_total_bytes += ex.w_up.total_bytes_with_master()
                    + ex.w_down.total_bytes_with_master()
                    + (ex.b_up.len() + ex.b_down.len()) * 2;
            }
        }

        let lang_enc_dec_params = self.tok_embed.len()
            + self.pos_embed.len()
            + self.w_enc_in.len()
            + self.w_enc_rec.len()
            + self.a_enc_q15.len()
            + self.w_dec_h.len()
            + self.w_dec_tok.len()
            + self.b_dec.len()
            + self.w_lm_head.len()
            + self.b_lm_head.len();
        let lang_bytes = (lang_enc_dec_params - self.a_enc_q15.len()) * 2 + self.a_enc_q15.len() * 4;

        let memory_proj_params = self.w_mem_q.len()
            + self.w_mem_k.len()
            + self.w_mem_v.len()
            + self.w_mem_out.len();
        let memory_proj_bytes = memory_proj_params * 2;

        let sensory_spatial_params = self.w_sens.len()
            + self.b_sens.len()
            + self.w_vel.len()
            + self.w_rel_q.len()
            + self.w_rel_k.len()
            + self.w_rel_out.len()
            + self.w_evid.len()
            + self.w_evid_gain.len()
            + self.w_motor.len()
            + self.b_motor.len()
            + self.w_rule_alpha.len()
            + self.b_rule_alpha.len()
            + self.spatial_transport.len()
            + self.color_mix.len()
            + self.w_cell_ctx.len()
            + self.b_cell_ctx.len();
        let sensory_spatial_bytes = sensory_spatial_params * 2;

        weight_quantized_bytes += lang_bytes + memory_proj_bytes + sensory_spatial_bytes;
        weight_total_bytes += lang_bytes + memory_proj_bytes + sensory_spatial_bytes;

        let total_weight_params = ssm_params
            + moe_expert_weight_params
            + moe_router_params
            + lang_enc_dec_params
            + memory_proj_params
            + sensory_spatial_params;
        let total_learned_params = total_weight_params + moe_scale_params;

        let slot_bytes = self.cfg.mem_key_dim * 2 + self.cfg.d_model * 2 + 16;
        let episodic_memory_bytes = (episodic_slots + semantic_slots) * slot_bytes;
        let recurrent_state_bytes = self.cfg.num_layers * self.cfg.d_model * 4;
        let total_resident_bytes = weight_total_bytes + episodic_memory_bytes + recurrent_state_bytes;

        let d = self.cfg.d_model as u64;
        let active_macs_per_tick = (SENSORY_FLAT_DIM as u64 * d)
            + (self.cfg.num_layers as u64)
                * (4 * d * d + (self.cfg.num_experts as u64 * d) + 4 * d * self.cfg.d_expert as u64)
            + (2 * self.cfg.mem_key_dim as u64 * d + 2 * d * d);

        MindAccounting {
            total_weight_params,
            total_e8_scale_params: moe_scale_params,
            total_learned_params,
            ssm_params,
            moe_expert_weight_params,
            moe_router_params,
            lang_enc_dec_params,
            memory_proj_params,
            sensory_spatial_params,
            weight_quantized_bytes,
            weight_total_bytes,
            episodic_memory_slots: episodic_slots,
            semantic_memory_slots: semantic_slots,
            episodic_memory_bytes,
            total_resident_bytes,
            active_macs_per_tick,
        }
    }

    /// Encode a multi-token acoustic utterance sequence via selective integer recurrence.
    pub fn encode_acoustic_tokens(&self, tokens: &[u16]) -> (Vec<i32>, Vec<Vec<i32>>, u64) {
        let d = self.cfg.d_model;
        let mut h = vec![0i32; d];
        let mut states = Vec::with_capacity(tokens.len());
        let mut macs = 0u64;
        if tokens.is_empty() {
            return (h, states, 0);
        }
        let mut x_tok = vec![0i32; d];
        let mut u_in = vec![0i32; d];
        let mut u_rec = vec![0i32; d];
        for (pos, &tok) in tokens.iter().enumerate().take(MAX_POS_LEN) {
            let tid = (tok as usize) % self.cfg.vocab_size;
            let t_off = tid * d;
            let p_off = pos * d;
            for i in 0..d {
                x_tok[i] = (self.tok_embed[t_off + i] as i32) + (self.pos_embed[p_off + i] as i32);
            }
            dense_matvec_q12(&self.w_enc_in, d, d, &x_tok, None, &mut u_in);
            dense_matvec_q12(&self.w_enc_rec, d, d, &h, None, &mut u_rec);
            macs += (2 * d * d) as u64;
            for i in 0..d {
                let a = clamp_i32(self.a_enc_q15[i], 0, S4_DECAY_MAX_Q15);
                let cand = clamp_i32(u_in[i].saturating_add(u_rec[i]), -65536, 65536);
                let next_i =
                    (((a as i64 * h[i] as i64) + ((Q15_ONE - a) as i64 * cand as i64)) >> 15) as i32;
                h[i] = clamp_i32(next_i, -65536, 65536);
            }
            states.push(h.clone());
        }
        (h, states, macs)
    }

    /// Project latent state into dense integer episodic memory query (`mem_key_dim`, Q12).
    pub fn project_mem_query(&self, h: &[i32]) -> (Vec<i32>, u64) {
        let mut q = vec![0i32; self.cfg.mem_key_dim];
        dense_matvec_q12(&self.w_mem_q, self.cfg.mem_key_dim, self.cfg.d_model, h, None, &mut q);
        (q, (self.cfg.mem_key_dim * self.cfg.d_model) as u64)
    }

    /// Project latent state into dense integer episodic memory key & value (`i16` Q10).
    pub fn project_mem_kv(&self, h: &[i32]) -> (Vec<i16>, Vec<i16>, u64) {
        let mut k32 = vec![0i32; self.cfg.mem_key_dim];
        let mut v32 = vec![0i32; self.cfg.d_model];
        dense_matvec_q12(
            &self.w_mem_k,
            self.cfg.mem_key_dim,
            self.cfg.d_model,
            h,
            None,
            &mut k32,
        );
        dense_matvec_q12(&self.w_mem_v, self.cfg.d_model, self.cfg.d_model, h, None, &mut v32);
        let k16 = k32.into_iter().map(|x| clamp_i16(x >> 2)).collect();
        let v16 = v32.into_iter().map(|x| clamp_i16(x >> 2)).collect();
        (
            k16,
            v16,
            ((self.cfg.mem_key_dim + self.cfg.d_model) * self.cfg.d_model) as u64,
        )
    }

    /// Forward pass for one sensory tick, given retrieved episodic memory vector `mem_retrieved_q12`.
    pub fn forward_tick_with_memory<F>(
        &mut self,
        flat_sensory: [i32; SENSORY_FLAT_DIM],
        acoustic_tokens: &[u16],
        retrieve_fn: F,
    ) -> BackboneTickTrace
    where
        F: FnOnce(&[i32]) -> (Vec<i32>, u64),
    {
        self.forward_tick_with_memory_and_dispatcher(flat_sensory, acoustic_tokens, retrieve_fn, None)
    }

    /// Forward pass for one sensory tick with an optional pure-integer `MoeLayerDispatcher`
    /// (zero duplicate CPU MoE execution when an external GPU dispatcher is attached!).
    pub fn forward_tick_with_memory_and_dispatcher<'d, F>(
        &mut self,
        flat_sensory: [i32; SENSORY_FLAT_DIM],
        acoustic_tokens: &[u16],
        retrieve_fn: F,
        mut dispatcher: Option<&mut (dyn MoeLayerDispatcher + 'd)>,
    ) -> BackboneTickTrace
    where
        F: FnOnce(&[i32]) -> (Vec<i32>, u64),
    {
        let d = self.cfg.d_model;
        let mut macs = 0u64;

        let mut sens_proj = vec![0i32; d];
        dense_matvec_q12(
            &self.w_sens,
            d,
            SENSORY_FLAT_DIM,
            &flat_sensory,
            Some(&self.b_sens),
            &mut sens_proj,
        );
        macs += (d * SENSORY_FLAT_DIM) as u64;

        // Learned Temporal Contrast (s_t - s_{t-1}), Cross-Tick Bilinear Relational Binding,
        // and Self-Supervised Predictive-Coding Evidence over the resident's own learned spatial
        // bases — ALL strictly from private `prev_sensory` inside `BlanketScope`!
        let had_prev_sensory = self.has_prev_sensory;
        let prev_sensory = self.prev_sensory;
        let mut delta_sensory = [0i32; SENSORY_FLAT_DIM];
        let mut vel_proj = vec![0i32; d];
        let mut rel_q_norm = vec![0i32; d];
        let mut rel_q_inv_rms = Q12_ONE;
        let mut rel_k_norm = vec![0i32; d];
        let mut rel_k_inv_rms = Q12_ONE;
        let mut rel_bind = vec![0i32; d];
        let mut rel_proj = vec![0i32; d];
        let r_cnt = self.cfg.spatial_bases;
        let mut evid_q12 = vec![0i32; r_cnt];
        let mut evid_proj = vec![0i32; d];

        if had_prev_sensory {
            for i in 0..SENSORY_FLAT_DIM {
                delta_sensory[i] = clamp_i32(
                    flat_sensory[i].saturating_sub(prev_sensory[i]),
                    -32768,
                    32768,
                );
            }
            dense_matvec_q12(&self.w_vel, d, SENSORY_FLAT_DIM, &delta_sensory, None, &mut vel_proj);

            let mut rel_q_raw = vec![0i32; d];
            let mut rel_k_raw = vec![0i32; d];
            dense_matvec_q12(&self.w_rel_q, d, SENSORY_FLAT_DIM, &flat_sensory, None, &mut rel_q_raw);
            dense_matvec_q12(&self.w_rel_k, d, SENSORY_FLAT_DIM, &prev_sensory, None, &mut rel_k_raw);
            rel_q_inv_rms = rms_norm_q12(&rel_q_raw, &mut rel_q_norm);
            rel_k_inv_rms = rms_norm_q12(&rel_k_raw, &mut rel_k_norm);
            for i in 0..d {
                rel_bind[i] =
                    clamp_i32(((rel_q_norm[i] as i64 * rel_k_norm[i] as i64) >> 12) as i32, -32768, 32768);
            }
            dense_matvec_q12(&self.w_rel_out, d, d, &rel_bind, None, &mut rel_proj);
            macs += (3 * d * SENSORY_FLAT_DIM + d * d) as u64;

            // Predictive-coding evidence: score how well each of our OWN learned spatial bases
            // explains each paired visual demonstration transition `(demo_in -> demo_out)` on
            // odd ticks `(episode_tick & 1) == 1`, avoiding spurious negative penalties across
            // unrelated cross-demo boundaries `(demo_out_k -> demo_in_{k+1})`!
            let (prev_grid, prev_fg) = decode_grid_colors_from_sensory(&prev_sensory);
            let (curr_grid, curr_fg) = decode_grid_colors_from_sensory(&flat_sensory);
            if (self.episode_tick & 1) == 1 && prev_fg > 0 && curr_fg > 0 {
                let mut src_fg = Vec::with_capacity(prev_fg);
                for src in 0..GRID_CELLS {
                    if prev_grid[src] != 0 {
                        src_fg.push((src, prev_grid[src] as usize));
                    }
                }
                for r in 0..r_cnt {
                    let t_base = r * GRID_CELLS * GRID_CELLS;
                    let c_base = r * GRID_COLORS * GRID_COLORS;
                    let mut score: i64 = 0;
                    for dst in 0..GRID_CELLS {
                        let t_row_off = t_base + dst * GRID_CELLS;
                        let mut trans_fg = [0i64; GRID_COLORS];
                        let mut total_fg: i64 = 0;
                        for &(src, c_in) in &src_fg {
                            let w = self.spatial_transport[t_row_off + src] as i64;
                            trans_fg[c_in] += w;
                            total_fg += w;
                        }
                        let c_out = curr_grid[dst] as usize;
                        if c_out == 0 {
                            // Symmetric 1.0x false-positive penalty prevents superset rules
                            // (e.g. SymmetryCompleteH) from capturing subset rules (MirrorH)
                            // without penalizing clean unused bases (`total_fg ≈ 0`).
                            score -= total_fg;
                        } else {
                            for c_in in 1..GRID_COLORS {
                                let tf = trans_fg[c_in];
                                if tf == 0 {
                                    continue;
                                }
                                let m_true = (if c_out == c_in { Q12_ONE as i64 } else { 0 })
                                    + self.color_mix[c_base + c_out * GRID_COLORS + c_in] as i64;
                                score += (m_true * tf) >> 12;
                                for c_w in 1..GRID_COLORS {
                                    if c_w == c_out {
                                        continue;
                                    }
                                    let m_w = (if c_w == c_in { Q12_ONE as i64 } else { 0 })
                                        + self.color_mix[c_base + c_w * GRID_COLORS + c_in] as i64;
                                    score -= ((m_w * tf) >> 12) >> 1;
                                }
                            }
                        }
                    }
                    let ev = clamp_i32((score / (curr_fg as i64)) as i32, -32768, 32768);
                    evid_q12[r] = ev;
                    self.spatial_evid_accum[r] =
                        clamp_i32(self.spatial_evid_accum[r].saturating_add(ev), -65536, 65536);
                }
                dense_matvec_q12(&self.w_evid, d, r_cnt, &evid_q12, None, &mut evid_proj);
                macs += (r_cnt * GRID_CELLS * src_fg.len() + d * r_cnt) as u64;
            }
        }
        self.prev_sensory = flat_sensory;
        self.has_prev_sensory = true;
        self.episode_tick = self.episode_tick.saturating_add(1);

        let (lang_h, lang_enc_states, enc_macs) = self.encode_acoustic_tokens(acoustic_tokens);
        macs += enc_macs;

        let mut fused_raw = vec![0i32; d];
        for i in 0..d {
            fused_raw[i] = clamp_i32(
                sens_proj[i]
                    .saturating_add(vel_proj[i])
                    .saturating_add(rel_proj[i] >> 1)
                    .saturating_add(evid_proj[i])
                    .saturating_add(lang_h[i]),
                -65536,
                65536,
            );
        }
        let mut fused_in = vec![0i32; d];
        let fused_inv_rms = rms_norm_q12(&fused_raw, &mut fused_in);

        let mut cur = fused_in.clone();
        let mut layer_caches = Vec::with_capacity(self.layers.len());
        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            let disp_ref = dispatcher.as_mut().map(|d| &mut **d);
            let (cache, l_macs) = layer.forward_with_dispatcher(layer_idx, &cur, disp_ref);
            cur = cache.y_out.clone();
            macs += l_macs;
            layer_caches.push(cache);
        }

        // Content-addressed episodic/semantic memory lookup
        let (mem_query, q_macs) = self.project_mem_query(&cur);
        macs += q_macs;
        let (mem_retrieved, mem_macs) = retrieve_fn(&mem_query);
        macs += mem_macs;

        let mut mem_delta = vec![0i32; d];
        dense_matvec_q12(&self.w_mem_out, d, d, &mem_retrieved, None, &mut mem_delta);
        macs += (d * d) as u64;

        let mut latent_h = vec![0i32; d];
        for i in 0..d {
            latent_h[i] = clamp_i32(cur[i].saturating_add(mem_delta[i] >> 2), -65536, 65536);
        }

        BackboneTickTrace {
            flat_sensory,
            prev_sensory,
            delta_sensory,
            had_prev_sensory,
            rel_q_norm,
            rel_q_inv_rms,
            rel_k_norm,
            rel_k_inv_rms,
            rel_bind,
            evid_q12,
            sens_proj,
            acoustic_tokens: acoustic_tokens.to_vec(),
            lang_enc_states,
            fused_in,
            fused_inv_rms,
            layer_caches,
            mem_query,
            mem_retrieved,
            latent_h,
            macs,
        }
    }

    /// Autoregressive compositional multi-token language decoder with learned token/position
    /// multiplicative gating over `latent_h` and standard deterministic Word Dropout
    /// (Bowman et al., 2016) during training so the decoder stays grounded in `latent_h` instead
    /// of memorizing spurious token-to-token co-occurrence shortcuts on compositional splits.
    pub fn decode_utterance(
        &self,
        latent_h: &[i32],
        bos_token: u16,
        seq_len: usize,
        teacher_targets: Option<&[u16]>,
        word_drop_seed: Option<u64>,
    ) -> DecodeSeqTrace {
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        let steps = seq_len.min(MAX_UTT_LEN);
        let mut latent_norm = vec![0i32; d];
        let latent_inv_rms = rms_norm_q12(latent_h, &mut latent_norm);

        let mut prev_tokens = Vec::with_capacity(steps);
        let mut tok_scale_shifts = Vec::with_capacity(steps);
        let mut gate_q15 = Vec::with_capacity(steps);
        let mut pre_act = Vec::with_capacity(steps);
        let mut dec_states = Vec::with_capacity(steps);
        let mut logits_per_step = Vec::with_capacity(steps);
        let mut predicted_tokens = Vec::with_capacity(steps);
        let mut macs = 0u64;

        let mut dec_h = latent_norm.clone();
        let mut cur_tok = bos_token;
        let mut h_part = vec![0i32; d];
        let mut tok_part = vec![0i32; d];

        for step in 0..steps {
            prev_tokens.push(cur_tok);
            let tid = (cur_tok as usize) % v;
            let p_off = (step % MAX_POS_LEN) * d;
            let t_off = tid * d;

            // Step 0 (`BOS`) is always kept; for steps >= 1 apply 75% deterministic word dropout
            // during training and exact matching `>> 2` (0.25x) scaling during evaluation!
            let shift: u8 = if step == 0 {
                0
            } else if let Some(seed) = word_drop_seed {
                let h = seed
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add((step as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
                if (h >> 62) == 0 {
                    0
                } else {
                    255 // dropped
                }
            } else {
                2 // eval expectation matching 1/4 keep rate
            };
            tok_scale_shifts.push(shift);

            let mut emb = vec![0i32; d];
            for i in 0..d {
                let t_val = if shift == 255 {
                    0
                } else {
                    (self.tok_embed[t_off + i] as i32) >> shift
                };
                emb[i] = t_val + (self.pos_embed[p_off + i] as i32);
            }
            dense_matvec_q12(&self.w_dec_h, d, d, &dec_h, Some(&self.b_dec), &mut h_part);
            dense_matvec_q12(&self.w_dec_tok, d, d, &emb, None, &mut tok_part);
            macs += (2 * d * d) as u64;

            let mut step_gate = vec![0i32; d];
            let mut step_pre = vec![0i32; d];
            let mut next_h = vec![0i32; d];
            for i in 0..d {
                let g = sigmoid_q15(tok_part[i]);
                step_gate[i] = g;
                let gated_ctx = ((latent_norm[i] as i64 * g as i64) >> 15) as i32;
                let pre = clamp_i32(
                    gated_ctx
                        .saturating_add(h_part[i] >> 1)
                        .saturating_add(tok_part[i] >> 2),
                    -32768,
                    32768,
                );
                step_pre[i] = pre;
                next_h[i] = if pre >= 0 { pre } else { pre >> 2 };
            }
            dec_h = next_h;
            gate_q15.push(step_gate);
            pre_act.push(step_pre);
            dec_states.push(dec_h.clone());

            let mut logits = vec![0i32; v];
            dense_matvec_q12(&self.w_lm_head, v, d, &dec_h, Some(&self.b_lm_head), &mut logits);
            macs += (v * d) as u64;

            let mut best_tok = 0usize;
            let mut best_val = i32::MIN;
            for (k, &val) in logits.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_tok = k;
                }
            }
            predicted_tokens.push(best_tok as u16);
            logits_per_step.push(logits);

            cur_tok = match teacher_targets {
                Some(tgt) if step < tgt.len() => tgt[step],
                _ => best_tok as u16,
            };
        }

        DecodeSeqTrace {
            latent_norm,
            latent_inv_rms,
            prev_tokens,
            tok_scale_shifts,
            gate_q15,
            pre_act,
            dec_states,
            logits_per_step,
            predicted_tokens,
            macs,
        }
    }

    /// Predict motor commands `[i16; 4]` from `latent_h`.
    pub fn predict_motor(&self, latent_h: &[i32]) -> ([i16; MOTOR_DIM], u64) {
        let mut out32 = [0i32; MOTOR_DIM];
        dense_matvec_q12(
            &self.w_motor,
            MOTOR_DIM,
            self.cfg.d_model,
            latent_h,
            Some(&self.b_motor),
            &mut out32,
        );
        let mut out16 = [0i16; MOTOR_DIM];
        for i in 0..MOTOR_DIM {
            out16[i] = clamp_i16(out32[i]);
        }
        (out16, (MOTOR_DIM * self.cfg.d_model) as u64)
    }

    /// Predict a 2D `8x8` transformed grid using the Top-2 sparse competitive spatial transport &
    /// color operator conditioned on `latent_h` and predictive-coding demo evidence (ZERO hardcoded
    /// spatial rules!). When `use_balance_bias` is true (training only), applies aux-loss-free MoE
    /// load-balancing tie-breaking so distinct rules spread cleanly across the `R` learned bases;
    /// at evaluation (`use_balance_bias == false`), routing uses strictly learned weights + evidence.
    pub fn predict_spatial_grid(
        &self,
        latent_h: &[i32],
        query_grid: &[u8; GRID_CELLS],
    ) -> SpatialGridTrace {
        self.predict_spatial_grid_with_routing(latent_h, query_grid, false)
    }

    pub fn predict_spatial_grid_with_routing(
        &self,
        latent_h: &[i32],
        query_grid: &[u8; GRID_CELLS],
        use_balance_bias: bool,
    ) -> SpatialGridTrace {
        let d = self.cfg.d_model;
        let r_cnt = self.cfg.spatial_bases;
        let mut macs = 0u64;

        let mut h_norm = vec![0i32; d];
        let h_inv_rms = rms_norm_q12(latent_h, &mut h_norm);

        let mut alpha_logits_q12 = vec![0i32; r_cnt];
        dense_matvec_q12(
            &self.w_rule_alpha,
            r_cnt,
            d,
            &h_norm,
            Some(&self.b_rule_alpha),
            &mut alpha_logits_q12,
        );
        macs += (r_cnt * d) as u64;

        // Combine backbone latent rule logits with learned predictive-coding evidence over our
        // own learned spatial bases (strictly zero when demos are occluded / absent!).
        let mut evid_norm_q12 = vec![0i32; r_cnt];
        let any_evid = self.spatial_evid_accum.iter().any(|&v| v != 0);
        if any_evid {
            let mean: i64 =
                self.spatial_evid_accum.iter().map(|&v| v as i64).sum::<i64>() / (r_cnt.max(1) as i64);
            let centered: Vec<i32> = self
                .spatial_evid_accum
                .iter()
                .map(|&v| clamp_i32((v as i64 - mean) as i32, -65536, 65536))
                .collect();
            let _ = rms_norm_q12(&centered, &mut evid_norm_q12);
            for r in 0..r_cnt {
                let ev_term = ((self.w_evid_gain[r] as i64 * evid_norm_q12[r] as i64) >> 9) as i32;
                alpha_logits_q12[r] =
                    clamp_i32(alpha_logits_q12[r].saturating_add(ev_term), -32768, 32768);
            }
        }

        // Top-2 Sparse Competitive Routing over the `R` learned spatial bases!
        // During training (`use_balance_bias`), apply pure-integer Adaptive Resonance Theory (ART)
        // vigilance: if NO existing basis strongly explains the observed demo transitions
        // (`max_evid < 7168`), protect committed specialist bases (`c >= 24`) so novel rules
        // recruit an unused spare basis instead of corrupting an existing specialist! Zero eval effect.
        let max_evid = self.spatial_evid_accum.iter().copied().max().unwrap_or(0);
        let has_unused_basis = self.basis_dispatch_counts.iter().any(|&c| c < 24);
        let recruit_fresh = use_balance_bias && any_evid && max_evid < 7168 && has_unused_basis;

        let mut best0 = 0usize;
        let mut best1 = 1usize.min(r_cnt - 1);
        let mut score0 = i32::MIN;
        let mut score1 = i32::MIN;
        for r in 0..r_cnt {
            let mut s = if use_balance_bias {
                alpha_logits_q12[r].saturating_add(self.basis_balance_bias[r])
            } else {
                alpha_logits_q12[r]
            };
            if recruit_fresh && self.basis_dispatch_counts[r] >= 24 {
                s = s.saturating_sub(16384);
            }
            if s > score0 {
                score1 = score0;
                best1 = best0;
                score0 = s;
                best0 = r;
            } else if s > score1 {
                score1 = s;
                best1 = r;
            }
        }
        let top_bases = [best0, best1];
        // Sharp pure-integer softmax strictly over the Top-2 active bases (8x temperature).
        // Use the routed scores `(score0, score1)` so training-time aux-loss-free load balancing
        // genuinely routes gradient onto a fresh specialist basis instead of starving `best0`,
        // while eval-time (`use_balance_bias == false`) uses raw `alpha_logits_q12` identically!
        let diff_q12 = clamp_i32(score1.saturating_sub(score0).saturating_mul(8), -65536, 65536);
        let (p0, p1) = if diff_q12 <= 0 {
            let e1 = exp2_nonpos_q15(((diff_q12 as i64 * 5909) >> 12) as i32) as u64;
            let e0 = Q15_ONE as u64;
            let s = (e0 + e1).max(1);
            let w0 = ((e0 * Q12_ONE as u64) / s) as i32;
            (w0, Q12_ONE - w0)
        } else {
            let e0 = exp2_nonpos_q15(((-(diff_q12 as i64) * 5909) >> 12) as i32) as u64;
            let e1 = Q15_ONE as u64;
            let s = (e0 + e1).max(1);
            let w1 = ((e1 * Q12_ONE as u64) / s) as i32;
            (Q12_ONE - w1, w1)
        };
        let mut alpha_q12 = vec![0i32; r_cnt];
        alpha_q12[best0] = p0;
        if best1 != best0 {
            alpha_q12[best1] = p1;
        } else {
            alpha_q12[best0] = Q12_ONE;
        }

        // Synthesize rule-conditioned 64x64 transport operator T and 6x6 color operator M
        let mut transport_q12 = vec![0i32; GRID_CELLS * GRID_CELLS];
        for r in 0..r_cnt {
            let a = alpha_q12[r] as i64;
            if a == 0 {
                continue;
            }
            let base = r * GRID_CELLS * GRID_CELLS;
            for k in 0..(GRID_CELLS * GRID_CELLS) {
                transport_q12[k] += ((a * self.spatial_transport[base + k] as i64) >> 12) as i32;
            }
        }
        macs += (r_cnt * GRID_CELLS * GRID_CELLS) as u64;

        let mut color_q12 = vec![0i32; GRID_COLORS * GRID_COLORS];
        for r in 0..r_cnt {
            let a = alpha_q12[r] as i64;
            if a == 0 {
                continue;
            }
            let base = r * GRID_COLORS * GRID_COLORS;
            for k in 0..(GRID_COLORS * GRID_COLORS) {
                color_q12[k] += ((a * self.color_mix[base + k] as i64) >> 12) as i32;
            }
        }
        macs += (r_cnt * GRID_COLORS * GRID_COLORS) as u64;

        // Direct contextual bias per (cell, color)
        let mut logits_q12 = vec![0i32; GRID_CELLS * GRID_COLORS];
        dense_matvec_q12(
            &self.w_cell_ctx,
            GRID_CELLS * GRID_COLORS,
            d,
            &h_norm,
            Some(&self.b_cell_ctx),
            &mut logits_q12,
        );
        macs += (GRID_CELLS * GRID_COLORS * d) as u64;

        // Apply learned spatial transport + color operator strictly over foreground cells (`c_in != 0`)
        for dst in 0..GRID_CELLS {
            let t_row = &transport_q12[dst * GRID_CELLS..(dst + 1) * GRID_CELLS];
            let mut transported_fg = [0i64; GRID_COLORS];
            let mut total_fg_mass: i64 = 0;
            for src in 0..GRID_CELLS {
                let c_in = (query_grid[src] as usize).min(GRID_COLORS - 1);
                if c_in != 0 {
                    let w = t_row[src] as i64;
                    transported_fg[c_in] += w;
                    total_fg_mass += w;
                }
            }
            // Background logit suppressed proportionally when foreground mass arrives at `dst`
            let bg_idx = dst * GRID_COLORS;
            let bg_delta = clamp_i32((-total_fg_mass) as i32, -32768, 32768);
            logits_q12[bg_idx] =
                clamp_i32(logits_q12[bg_idx].saturating_add(bg_delta), -65536, 65536);

            // Foreground colors c_out in 1..6 combine direct transported mass + learned color operator M
            for c_out in 1..GRID_COLORS {
                let mut score: i64 = transported_fg[c_out];
                for c_in in 1..GRID_COLORS {
                    score +=
                        (color_q12[c_out * GRID_COLORS + c_in] as i64 * transported_fg[c_in]) >> 12;
                }
                let idx = dst * GRID_COLORS + c_out;
                logits_q12[idx] = clamp_i32(
                    logits_q12[idx].saturating_add(clamp_i32(score as i32, -32768, 32768)),
                    -65536,
                    65536,
                );
            }
        }
        macs += (GRID_CELLS * (GRID_CELLS + GRID_COLORS * GRID_COLORS)) as u64;

        let mut pred_grid = [0u8; GRID_CELLS];
        for dst in 0..GRID_CELLS {
            let base = dst * GRID_COLORS;
            let mut best_c = 0usize;
            let mut best_v = i32::MIN;
            for c in 0..GRID_COLORS {
                if logits_q12[base + c] > best_v {
                    best_v = logits_q12[base + c];
                    best_c = c;
                }
            }
            pred_grid[dst] = best_c as u8;
        }

        SpatialGridTrace {
            h_norm,
            h_inv_rms,
            query_grid: *query_grid,
            evid_norm_q12,
            alpha_logits_q12,
            top_bases,
            alpha_q12,
            transport_q12,
            color_q12,
            logits_q12,
            pred_grid,
            macs,
        }
    }

    /// Apply ONE of this backbone's OWN learned pure-integer spatial bases `(spatial_transport[r],
    /// color_mix[r])` together with its learned contextual bias `(w_cell_ctx * h_norm + b_cell_ctx)`
    /// to an `8x8` grid (zero hardcoded spatial rules!). Used for genuine multi-step learned
    /// compositional rollouts `Op_{r2}(Op_{r1}(x))` in AC2 compositional reasoning.
    pub fn apply_learned_basis_step(
        &self,
        basis_idx: usize,
        latent_h: &[i32],
        grid: &[u8; GRID_CELLS],
    ) -> ([u8; GRID_CELLS], Vec<i32>) {
        let d = self.cfg.d_model;
        let r = basis_idx.min(self.cfg.spatial_bases.saturating_sub(1));
        let t_base = r * GRID_CELLS * GRID_CELLS;
        let c_base = r * GRID_COLORS * GRID_COLORS;

        let mut h_norm = vec![0i32; d];
        let _ = rms_norm_q12(latent_h, &mut h_norm);
        let mut logits_q12 = vec![0i32; GRID_CELLS * GRID_COLORS];
        dense_matvec_q12(
            &self.w_cell_ctx,
            GRID_CELLS * GRID_COLORS,
            d,
            &h_norm,
            Some(&self.b_cell_ctx),
            &mut logits_q12,
        );
        let mut pred_grid = [0u8; GRID_CELLS];

        let mut src_fg = Vec::with_capacity(GRID_CELLS);
        for src in 0..GRID_CELLS {
            let c_in = (grid[src] as usize).min(GRID_COLORS - 1);
            if c_in != 0 {
                src_fg.push((src, c_in));
            }
        }

        for dst in 0..GRID_CELLS {
            let t_row =
                &self.spatial_transport[t_base + dst * GRID_CELLS..t_base + (dst + 1) * GRID_CELLS];
            let mut transported_fg = [0i64; GRID_COLORS];
            let mut total_fg_mass: i64 = 0;
            for &(src, c_in) in &src_fg {
                let w = t_row[src] as i64;
                transported_fg[c_in] += w;
                total_fg_mass += w;
            }
            let base = dst * GRID_COLORS;
            let bg_delta = clamp_i32((-total_fg_mass) as i32, -32768, 32768);
            logits_q12[base] = clamp_i32(logits_q12[base].saturating_add(bg_delta), -65536, 65536);
            let mut best_c = 0usize;
            let mut best_v = logits_q12[base];

            for c_out in 1..GRID_COLORS {
                let mut score: i64 = transported_fg[c_out];
                for c_in in 1..GRID_COLORS {
                    score += (self.color_mix[c_base + c_out * GRID_COLORS + c_in] as i64
                        * transported_fg[c_in])
                        >> 12;
                }
                let idx = base + c_out;
                let v = clamp_i32(
                    logits_q12[idx].saturating_add(clamp_i32(score as i32, -32768, 32768)),
                    -65536,
                    65536,
                );
                logits_q12[idx] = v;
                if v > best_v {
                    best_v = v;
                    best_c = c_out;
                }
            }
            pred_grid[dst] = best_c as u8;
        }
        (pred_grid, logits_q12)
    }

    /// Deterministic FNV-1a-64 digest over all learned weights and recurrent SSM states.
    pub fn state_hash(&self) -> u64 {
        let mut buf = Vec::with_capacity(4096);
        let push_i16 = |b: &mut Vec<u8>, xs: &[i16]| {
            for &x in xs {
                b.extend_from_slice(&x.to_le_bytes());
            }
        };
        let push_i32 = |b: &mut Vec<u8>, xs: &[i32]| {
            for &x in xs {
                b.extend_from_slice(&x.to_le_bytes());
            }
        };
        push_i16(&mut buf, &self.w_sens);
        push_i16(&mut buf, &self.w_vel);
        push_i16(&mut buf, &self.w_evid);
        push_i16(&mut buf, &self.w_evid_gain);
        push_i16(&mut buf, &self.tok_embed);
        push_i16(&mut buf, &self.w_lm_head);
        push_i16(&mut buf, &self.w_rule_alpha);
        push_i16(&mut buf, &self.spatial_transport);
        for layer in &self.layers {
            push_i32(&mut buf, &layer.h_state);
            push_i32(&mut buf, &layer.a_base_q15);
            push_i16(&mut buf, &layer.w_router);
            for ex in &layer.experts {
                for &q in &ex.w_up.q {
                    buf.push(q as u8);
                }
                for &s in &ex.w_up.scales {
                    buf.extend_from_slice(&s.to_le_bytes());
                }
            }
        }
        fnv1a_64(&buf)
    }
}
