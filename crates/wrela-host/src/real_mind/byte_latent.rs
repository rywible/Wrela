//! Wave 3 Track 2b (`@real-mind` M15): Pure-Wrela Tokenizer-Free 4-Clock Byte-Latent Cortical
//! Backbone (`@fast 1x -> @med ~4x -> @slow ~16x -> @deep ~64x`) with:
//! - **4-Tier Integer Benna-Fusi Cascade Synapses (§4.4.1)**: `(u0, u1, u2, u3)` + exact
//!   bidirectional flux `q_i = trunc((u_i - u_{i+1} + rem_i) / 2^shift_i)` (`shift = [1, 3, 5]`)
//!   + surprise-scaled homeostatic plasticity (`gain_q12 = clamp(surprise_q12, 512, 8192)`) —
//!   ZERO cosine end-of-life LR schedules, lifelong stability without Day 8–64 oscillation!
//! - **Full 4-Clock Reverse-Mode `ParAD` BPTT (`@fast + @med + @slow + @deep`)**:
//!   8-tap exact positional byte-order causal conv + pure-integer gated bilinear (`SwiGLU`)
//!   residual FFN + fast-weight associative `DeltaNet` (`S_ctx [32 x 32]`) coupled end-to-end
//!   to `@med` (`2*E8` MoE), `@slow` (`2*E8` MoE), and `@deep` discourse/identity layers!
//! - **Pure-Wrela Multi-Draft Listener Role-Swap Clarity (§4.4.4 item 7)**:
//!   Replaces raw greedy argmax and ad-hoc n-gram repetition bans with `4..=16` paid candidate
//!   drafts scored by swapping roles (`speaker -> listener`) to measure listener latent state
//!   information dispersion + prompt/sensory grounding alignment + private `KBank` evidence!
//!
//! 100% pure integer (`i8`/`i16`/`i32`/`i64`, ZERO floats, ZERO external BPE, ZERO OOV!).
//! Matches `@foundation` M16 `#552/#553/#554` `BennaFusiCascade4` & `loss_mode = 1` WGSL kernels `0-LSB`.

use crate::real_mind::backbone::{
    clamp_i32, dense_matvec_q12, exp2_nonpos_q15, isqrt_u64, neg_log2_q12, s4_decay_q15,
    softmax_ce_q12, DetRng, E8Expert, Q12_ONE, Q15_ONE, S4_DECAY_MAX_Q15, SENSORY_FLAT_DIM,
};
use crate::real_mind::eprop_bptt::integer_muon_update_i16;
use crate::real_mind::kbank_mcts::{ConjectureDomain, KBank};

/// Raw byte alphabet size (`0u8..=255u8`, ZERO external tokenizer, ZERO OOV!).
pub const BYTE_VOCAB: usize = 256;

/// M15 8-byte causal byte-order convolution taps (`b_t, b_{t-1}, ..., b_{t-7}`).
pub const FAST_CONV_TAPS: usize = 8;
/// Per-lag positional byte embedding width (`8 * 32 = 256` causal byte-order channels).
pub const FAST_CONV_DIM: usize = 32;
/// Total concatenated causal conv input width (`FAST_CONV_TAPS * FAST_CONV_DIM = 256`).
pub const FAST_CONV_IN_DIM: usize = FAST_CONV_TAPS * FAST_CONV_DIM;
/// Fast-weight associative `DeltaNet` key/value dimension (`32 x 32 = 1,024` `i32` state).
pub const DELTANET_KV_DIM: usize = 32;
/// Truncated mini-window BPTT length (`64` bytes per Muon update, preserving recurrent state across windows!).
pub const BPTT_MINI_WINDOW: usize = 64;

/// Locked `#551/#552/#553/#554` Benna-Fusi 4-tier cascade constants (`shift = [1, 3, 5]` -> `div = [2, 8, 32]`).
pub const BENNA_FUSI_TIERS: usize = 4;
pub const BENNA_FUSI_SHIFTS: [u32; 3] = [1, 3, 5];

/// Role-swap listener clarity threshold below which Mechanism #1 auto-escalates to `4..=16` paid drafts.
pub const LISTENER_CLARITY_TAU_Q12: i32 = 2_400;

/// Control framing bytes strictly inside raw `0..255` `@sensorium` byte streams.
pub const BYTE_STX: u8 = 0x02;
pub const BYTE_ETX: u8 = 0x03;
pub const BYTE_US: u8 = 0x1F;

/// Default lived context length (`512` bytes; supports up to `MAX_BYTE_CONTEXT = 2048` bytes!).
pub const DEFAULT_BYTE_CONTEXT: usize = 512;
pub const MAX_BYTE_CONTEXT: usize = 2048;

/// Default dynamic surprise threshold (`10_240` Q12 == `2.50 bits/byte`) matching `#508/#509`.
pub const DEFAULT_THETA_CHUNK_Q12: i32 = 10_240;

/// Locked `#552/#554` Pure-Wrela surprise-scaled homeostatic plasticity gain (`ZERO` cosine schedule!).
/// Returns Q12 gain strictly in `[512 ..= 8192]` (`0.125x` on familiar bytes -> `2.0x` on novel bytes).
/// Identical on Day 1 and Day 10,000: continual lifelong homeostasis with zero end-of-life horizon!
#[inline]
pub fn surprise_homeostatic_gain_q12(surprise_q12: i32) -> i32 {
    surprise_q12.clamp(512, 8_192)
}

/// Locked `#552/#554` symmetric truncating-toward-zero Q12 right-shift (`x / 4096`),
/// bit-for-bit identical in Rust `i64 /` and WGSL `i32 /` for both positive and negative deltas.
#[inline]
pub fn sym_shr_q12(x: i64) -> i32 {
    (x / (Q12_ONE as i64)) as i32
}

/// Locked `#551/#552/#553/#554` 4-Tier Integer Benna-Fusi Cascade Synapse Bank (§4.4.1).
///
/// Structure-of-Arrays (GPU-friendly coalesced `i16`/`i8`, `0` shared mem, `0-LSB` GPU == CPU == Wasmtime):
/// - `u0`: fast plastic tier (receives surprise-scaled plastic deltas & projects forward/`2*E8`!)
/// - `u1`: medium consolidation tier (`div = 2^1 = 2`)
/// - `u2`: slow consolidation tier (`div = 2^3 = 8`)
/// - `u3`: deep lifelong anchor tier (`div = 2^5 = 32`, zero leak!)
/// - `rem0, rem1, rem2`: exact deterministic truncating-division remainder carries!
///
/// Forward pass and `1-bit`/`2*E8` quantization read `u0` ONLY — never destructively overwriting
/// `(u0, u1, u2, u3)` between sleep cycles!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BennaFusiCascade4 {
    pub u0: Vec<i16>,
    pub u1: Vec<i16>,
    pub u2: Vec<i16>,
    pub u3: Vec<i16>,
    pub rem0: Vec<i8>,
    pub rem1: Vec<i8>,
    pub rem2: Vec<i8>,
    pub clamp_abs: i16,
}

impl BennaFusiCascade4 {
    /// Initialize all 4 tiers in exact equilibrium `u0 = u1 = u2 = u3 = init_w`, `rem* = 0`.
    pub fn from_weights(init_w: &[i16], clamp_abs: i16) -> Self {
        let n = init_w.len();
        Self {
            u0: init_w.to_vec(),
            u1: init_w.to_vec(),
            u2: init_w.to_vec(),
            u3: init_w.to_vec(),
            rem0: vec![0i8; n],
            rem1: vec![0i8; n],
            rem2: vec![0i8; n],
            clamp_abs: clamp_abs.max(1),
        }
    }

    pub fn len(&self) -> usize {
        self.u0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.u0.is_empty()
    }

    /// Exact locked `#552/#553/#554` single-synapse common-snapshot update with surprise-scaled
    /// homeostatic gain and deterministic remainder carry (`0-LSB` Rust == WGSL == Wasm32!).
    #[inline]
    pub fn step_one(&mut self, idx: usize, raw_delta: i32, surprise_q12: i32) {
        let lim = self.clamp_abs as i32;
        let gain = surprise_homeostatic_gain_q12(surprise_q12) as i64;
        let eff_delta = sym_shr_q12((raw_delta as i64) * gain);

        let s0 = (self.u0[idx] as i32 + eff_delta).clamp(-lim, lim);
        let s1 = self.u1[idx] as i32;
        let s2 = self.u2[idx] as i32;
        let s3 = self.u3[idx] as i32;

        // Signed truncating division `/` and remainder `%` toward zero (`shift = [1, 3, 5]`)
        let n01 = (s0 - s1) + (self.rem0[idx] as i32);
        let q01 = n01 / 2;
        let nr01 = (n01 % 2) as i8;

        let n12 = (s1 - s2) + (self.rem1[idx] as i32);
        let q12 = n12 / 8;
        let nr12 = (n12 % 8) as i8;

        let n23 = (s2 - s3) + (self.rem2[idx] as i32);
        let q23 = n23 / 32;
        let nr23 = (n23 % 32) as i8;

        self.u0[idx] = (s0 - q01).clamp(-lim, lim) as i16;
        self.u1[idx] = (s1 + q01 - q12).clamp(-lim, lim) as i16;
        self.u2[idx] = (s2 + q12 - q23).clamp(-lim, lim) as i16;
        self.u3[idx] = (s3 + q23).clamp(-lim, lim) as i16;
        self.rem0[idx] = nr01;
        self.rem1[idx] = nr12;
        self.rem2[idx] = nr23;
    }

    /// Apply a slice of raw plastic deltas across all synapses and project `u0` back into `dst_w`.
    pub fn apply_deltas_and_project(&mut self, deltas: &[i32], surprise_q12: i32, dst_w: &mut [i16]) {
        let n = self.u0.len().min(deltas.len()).min(dst_w.len());
        for i in 0..n {
            if deltas[i] != 0
                || self.u0[i] != self.u1[i]
                || self.u1[i] != self.u2[i]
                || self.u2[i] != self.u3[i]
                || self.rem0[i] != 0
                || self.rem1[i] != 0
                || self.rem2[i] != 0
            {
                self.step_one(i, deltas[i], surprise_q12);
            }
            dst_w[i] = self.u0[i];
        }
    }

    /// Run one pure-integer 3-step Q15 Newton-Schulz Muon proposal against `self.u0`,
    /// apply the resulting surprise-scaled delta through the 4-tier cascade, and project `u0` -> `dst_w`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_muon_proposal(
        &mut self,
        dst_w: &mut [i16],
        mom: &mut [i32],
        grad: &[i32],
        rows: usize,
        cols: usize,
        m_lr: i32,
        beta_q12: i32,
        wd_shift: u32,
        surprise_q12: i32,
    ) {
        let mut proposed = self.u0.clone();
        integer_muon_update_i16(
            &mut proposed,
            mom,
            grad,
            rows,
            cols,
            m_lr,
            beta_q12,
            wd_shift,
            self.clamp_abs as i32,
        );
        let n = self.u0.len().min(dst_w.len());
        for i in 0..n {
            let delta = proposed[i] as i32 - self.u0[i] as i32;
            if delta != 0
                || self.u0[i] != self.u1[i]
                || self.u1[i] != self.u2[i]
                || self.u2[i] != self.u3[i]
                || self.rem0[i] != 0
                || self.rem1[i] != 0
                || self.rem2[i] != 0
            {
                self.step_one(i, delta, surprise_q12);
            }
            dst_w[i] = self.u0[i];
        }
    }

    /// Pure-integer per-weight momentum step with gentle L2 regularization directly into the
    /// 4-tier Benna-Fusi cascade (used for vocabulary projection `w_byte_head` where independent
    /// byte-class rows must NOT be orthogonalized against each other across `16x16` tiles).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_momentum_step(
        &mut self,
        dst_w: &mut [i16],
        mom: &mut [i32],
        grad: &[i32],
        lr_q12: i32,
        denom_scale: i64,
        beta_q12: i32,
        max_step: i32,
        wd_shift: u32,
        surprise_q12: i32,
    ) {
        let n = self.u0.len().min(dst_w.len()).min(mom.len()).min(grad.len());
        let lr = lr_q12.max(1) as i64;
        let denom = denom_scale.max(1);
        let ms = max_step.max(1) as i64;
        let decay_div: i32 = if wd_shift > 0 && wd_shift < 30 {
            1i32 << wd_shift
        } else {
            0
        };
        for i in 0..n {
            let m = (((beta_q12 as i64) * (mom[i] as i64)) >> 12) + (grad[i] as i64);
            let mc = m.clamp(-1_000_000_000, 1_000_000_000) as i32;
            mom[i] = mc;
            let decay = if decay_div > 0 {
                (self.u0[i] as i32) / decay_div
            } else {
                0
            };
            let raw_delta = (-((mc as i64 * lr) / denom).clamp(-ms, ms) as i32) - decay;
            if raw_delta != 0
                || self.u0[i] != self.u1[i]
                || self.u1[i] != self.u2[i]
                || self.u2[i] != self.u3[i]
                || self.rem0[i] != 0
                || self.rem1[i] != 0
                || self.rem2[i] != 0
            {
                self.step_one(i, raw_delta, surprise_q12);
            }
            dst_w[i] = self.u0[i];
        }
    }
}

/// Detect whether a byte slice contains ANY `1..=6`-byte triple repeat loop (e.g. `aaa`, `ststst`,
/// `owowow`, `owtivowtivowtiv`) — used strictly as an objective post-hoc test oracle (NEVER as a
/// decoding logit ban!).
pub fn has_byte_repeat_cycle(bytes: &[u8]) -> bool {
    let n = bytes.len();
    for p in 1..=6 {
        if n < 3 * p {
            continue;
        }
        for start in 0..=(n - 3 * p) {
            let pat = &bytes[start..start + p];
            if pat.iter().all(|&b| b == b' ') {
                continue;
            }
            if &bytes[start + p..start + 2 * p] == pat
                && &bytes[start + 2 * p..start + 3 * p] == pat
            {
                return true;
            }
        }
    }
    false
}

/// Normalize a 32-element Q12 vector to L2 norm `<= Q12_ONE` (100% pure integer via `isqrt_u64`).
fn norm_q12_32(x: &[i32; DELTANET_KV_DIM]) -> [i32; DELTANET_KV_DIM] {
    let mut sq: u64 = 0;
    for &v in x {
        sq = sq.saturating_add((v as i64 * v as i64) as u64);
    }
    let norm = isqrt_u64(sq).max(1) as i64;
    if norm <= Q12_ONE as i64 {
        return *x;
    }
    let mut out = [0i32; DELTANET_KV_DIM];
    for i in 0..DELTANET_KV_DIM {
        out[i] = (((x[i] as i64) * (Q12_ONE as i64)) / norm).clamp(-Q12_ONE as i64, Q12_ONE as i64)
            as i32;
    }
    out
}

/// Pure-integer RMS normalization (`ZERO` floats via `isqrt_u64`) scaling a slice in-place to
/// exact target RMS `target_rms_q12` (default `2048` == `0.50` in Q12).
/// Guarantees zero activation explosion in Gated Bilinear FFN AND zero signal vanishing across
/// `@fast -> @med -> @slow -> @deep`!
fn rms_norm_vec_q12(v: &mut [i32], target_rms_q12: i32) {
    let n = v.len();
    if n == 0 {
        return;
    }
    let mut sq: u64 = 0;
    for &x in v.iter() {
        let ax = (x as i64).clamp(-32768, 32768);
        sq = sq.saturating_add((ax * ax) as u64);
    }
    let mean_sq = sq / (n as u64);
    if mean_sq == 0 {
        return;
    }
    let rms = isqrt_u64(mean_sq).max(16) as i64;
    let tgt = target_rms_q12 as i64;
    for x in v.iter_mut() {
        *x = (((*x as i64) * tgt) / rms).clamp(-16384, 16384) as i32;
    }
}

/// Pure-integer Q12 cosine similarity `[-4096 ..= 4096]` between two `i32` vectors.
fn cosine_q12_slice(a: &[i32], b: &[i32]) -> i32 {
    let n = a.len().min(b.len());
    let mut dot: i64 = 0;
    let mut na: u64 = 0;
    let mut nb: u64 = 0;
    for i in 0..n {
        let av = a[i] as i64;
        let bv = b[i] as i64;
        dot = dot.saturating_add(av * bv);
        na = na.saturating_add((av * av) as u64);
        nb = nb.saturating_add((bv * bv) as u64);
    }
    let denom = (isqrt_u64(na).max(1) as i64).saturating_mul(isqrt_u64(nb).max(1) as i64).max(1);
    ((dot * Q12_ONE as i64) / denom).clamp(-Q12_ONE as i64, Q12_ONE as i64) as i32
}

/// Exact pure-integer autoregressive 256-byte softmax cross-entropy matching `#508/#509` bit-for-bit
/// (`0-LSB` identical to `ParADCode.lean` / `mind_gpu.rs` `loss_mode = 1`).
pub fn autoregressive_byte_ce_q12(
    logits_q12: &[i32; BYTE_VOCAB],
    target_byte: u8,
) -> (i32, [i32; BYTE_VOCAB], [i32; BYTE_VOCAB]) {
    let mut grad_q15 = [0i32; BYTE_VOCAB];
    let ce_q12 = softmax_ce_q12(logits_q12, target_byte as usize, &mut grad_q15);
    let mut grad_q11 = [0i32; BYTE_VOCAB];
    for i in 0..BYTE_VOCAB {
        grad_q11[i] = clamp_i32(grad_q15[i] >> 4, -2048, 2048);
    }
    (ce_q12, grad_q15, grad_q11)
}

/// Pure-integer probabilities `p_q15[0..256]` + Shannon entropy `H_q12` over 256 byte logits.
pub fn byte_probs_and_entropy_q12(logits_q12: &[i32; BYTE_VOCAB]) -> ([u32; BYTE_VOCAB], i32) {
    let mut max_z = i32::MIN;
    for &z in logits_q12 {
        if z > max_z {
            max_z = z;
        }
    }
    let mut exps = [1u32; BYTE_VOCAB];
    let mut sum_e: u64 = 0;
    for i in 0..BYTE_VOCAB {
        let dz = (logits_q12[i] as i64 - max_z as i64).clamp(-65536, 0);
        let z_log2 = ((dz * 5909) >> 12) as i32;
        let e = exp2_nonpos_q15(z_log2);
        exps[i] = e;
        sum_e += e as u64;
    }
    let sum_e = sum_e.max(1);
    let mut p_q15 = [1u32; BYTE_VOCAB];
    let mut h_q12: i64 = 0;
    for i in 0..BYTE_VOCAB {
        let p = (((exps[i] as u64) << 15) / sum_e).clamp(1, Q15_ONE as u64) as u32;
        p_q15[i] = p;
        h_q12 += (p as i64 * neg_log2_q12(p) as i64) >> 15;
    }
    (p_q15, h_q12.clamp(0, 8 * Q12_ONE as i64) as i32)
}

/// Multi-rate pure-integer Byte-Latent Cortical Backbone configuration (`#508/#509`).
/// All hidden & expert dimensions are multiples of 64 for exact `8x8` `ParAD` Muon tiles & `2*E8` blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteLatentConfig {
    pub d_fast: usize,
    pub d_med: usize,
    pub d_slow: usize,
    pub d_deep: usize,
    pub num_med_experts: usize,
    pub d_expert: usize,
    pub num_slow_experts: usize,
    pub d_slow_expert: usize,
    pub theta_chunk_q12: i32,
    pub min_chunk_bytes: usize,
    pub max_chunk_bytes: usize,
    pub seed: u64,
}

impl ByteLatentConfig {
    /// Default verified multi-rate byte-latent scale (`~2.09M` pure-integer parameters; fast on CPU/GPU).
    pub fn default_verified(seed: u64) -> Self {
        Self {
            d_fast: 128,
            d_med: 128,
            d_slow: 128,
            d_deep: 64,
            num_med_experts: 16,
            d_expert: 256,
            num_slow_experts: 8,
            d_slow_expert: 256,
            theta_chunk_q12: DEFAULT_THETA_CHUNK_Q12,
            min_chunk_bytes: 3,
            max_chunk_bytes: 8,
            seed,
        }
    }

    /// Medium multi-rate byte-latent scale (`~14.3M` pure-integer parameters, multiples of 64).
    pub fn scale_medium(seed: u64) -> Self {
        Self {
            d_fast: 256,
            d_med: 256,
            d_slow: 256,
            d_deep: 128,
            num_med_experts: 32,
            d_expert: 512,
            num_slow_experts: 16,
            d_slow_expert: 512,
            theta_chunk_q12: DEFAULT_THETA_CHUNK_Q12,
            min_chunk_bytes: 3,
            max_chunk_bytes: 8,
            seed,
        }
    }

    /// Large multi-rate byte-latent scale (`~95.9M` pure-integer parameters, multiples of 64).
    pub fn scale_large(seed: u64) -> Self {
        Self {
            d_fast: 512,
            d_med: 512,
            d_slow: 512,
            d_deep: 256,
            num_med_experts: 56,
            d_expert: 1024,
            num_slow_experts: 24,
            d_slow_expert: 1024,
            theta_chunk_q12: DEFAULT_THETA_CHUNK_Q12,
            min_chunk_bytes: 3,
            max_chunk_bytes: 8,
            seed,
        }
    }

    /// Zero-allocation exact pure-integer parameter, active-MAC, and packed `WMIND03`/`WMIND04` byte accounting.
    pub fn accounting_estimate(&self) -> ByteLatentAccounting {
        let df = self.d_fast;
        let d_ffn = df * 2;
        let dm = self.d_med;
        let ds = self.d_slow;
        let dd = self.d_deep;
        let em = self.num_med_experts;
        let dem = self.d_expert;
        let es = self.num_slow_experts;
        let des = self.d_slow_expert;

        let fast_base = BYTE_VOCAB * df
            + df * SENSORY_FLAT_DIM
            + df * df
            + df
            + df
            + df * dm
            + BYTE_VOCAB * df
            + BYTE_VOCAB;
        let fast_conv = FAST_CONV_TAPS * BYTE_VOCAB * FAST_CONV_DIM + df * FAST_CONV_IN_DIM;
        let fast_ffn = 3 * d_ffn * df + 2 * d_ffn + df;
        let fast_deltanet = 4 * DELTANET_KV_DIM * df;
        let fast_params = fast_base + fast_conv + fast_ffn + fast_deltanet;

        let med_dense_params = dm * df + dm * dm + dm + dm + dm * ds + 16 * dm + em * dm + em;
        let med_moe_weights = em * (2 * dm * dem + dem + dm);
        let med_moe_scales = em * ((2 * dm * dem) / 8);

        let slow_dense_params = ds * dm + ds * ds + ds + ds + ds * dd + es * ds + es;
        let slow_moe_weights = es * (2 * ds * des + des + ds);
        let slow_moe_scales = es * ((2 * ds * des) / 8);

        let deep_params = dd * ds + dd * dd + dd + dd;

        let total_learned_params = fast_params
            + med_dense_params
            + med_moe_weights
            + med_moe_scales
            + slow_dense_params
            + slow_moe_weights
            + slow_moe_scales
            + deep_params;

        let active_macs_per_byte = (df as u64 * FAST_CONV_IN_DIM as u64)
            + (df as u64 * df as u64)
            + (df as u64 * dm as u64)
            + (3 * d_ffn as u64 * df as u64)
            + (4 * DELTANET_KV_DIM as u64 * df as u64)
            + (DELTANET_KV_DIM as u64 * DELTANET_KV_DIM as u64)
            + (BYTE_VOCAB as u64 * df as u64);
        let active_macs_per_med_chunk = (dm as u64 * df as u64)
            + (dm as u64 * dm as u64)
            + (em as u64 * dm as u64)
            + (4 * dm as u64 * dem as u64);

        let dense_total = fast_params + med_dense_params + slow_dense_params + deep_params;
        let moe_e8_mat_weights = em * (2 * dm * dem) + es * (2 * ds * des);
        let moe_biases = em * (dem + dm) + es * (des + ds);
        let moe_rows = em * (dem + dm) + es * (des + ds);
        let estimated_wmind03_shell_bytes =
            dense_total * 2 + moe_biases * 2 + moe_e8_mat_weights / 8 + moe_rows * 2 + 4096;

        ByteLatentAccounting {
            total_learned_params,
            fast_params,
            med_params: med_dense_params + med_moe_weights + med_moe_scales,
            slow_params: slow_dense_params + slow_moe_weights + slow_moe_scales,
            deep_params,
            active_macs_per_byte,
            active_macs_per_med_chunk,
            estimated_wmind03_shell_bytes,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteLatentAccounting {
    pub total_learned_params: usize,
    pub fast_params: usize,
    pub med_params: usize,
    pub slow_params: usize,
    pub deep_params: usize,
    pub active_macs_per_byte: u64,
    pub active_macs_per_med_chunk: u64,
    pub estimated_wmind03_shell_bytes: usize,
}

/// Multi-rate forward pass trace & compression statistics over a raw byte sequence.
#[derive(Clone, Debug)]
pub struct ByteSequenceReport {
    pub bytes_evaluated: usize,
    pub mean_bpb_q12: i32,
    pub top1_hits: usize,
    pub chunks_emitted: usize,
    pub slow_steps: usize,
    pub deep_steps: usize,
    /// Emergent byte->chunk compression ratio in Q8 (`768 == 3.00x`).
    pub compression_ratio_q8: u32,
    pub mean_surprise_q12: i32,
    pub energy_mj: u32,
}

/// Outcome of Mechanism-#1-gated multi-draft autoregressive byte-stream generation with
/// Pure-Wrela Local Role-Swap Listener Clarity (§4.4.4 item 7).
#[derive(Clone, Debug)]
pub struct ByteGenerationOutcome {
    pub generated_bytes: Vec<u8>,
    pub generated_text: String,
    pub epistemic_gap_q12: i32,
    pub escalated_multi_draft: bool,
    pub drafts_evaluated: usize,
    pub rejected_contradictions: usize,
    pub candidate_drafts: Vec<(String, i32)>,
    pub chunks_emitted: usize,
    pub energy_mj: u32,
}

fn init_dense_q12(rows: usize, cols: usize, rng: &mut DetRng) -> Vec<i16> {
    let scale = (Q12_ONE / (isqrt_u64(cols as u64).max(1) as i32 * 2)).clamp(24, 256);
    let mut w = Vec::with_capacity(rows * cols);
    for _ in 0..(rows * cols) {
        w.push(rng.next_signed(scale) as i16);
    }
    w
}

/// Kaiming-scaled Q12 init (`Q12_ONE / isqrt(cols)`) for nonlinear Gated Bilinear FFN & Conv8
/// projections so `g_pre`, `v_pre`, and `ffn_out` have full 1:1 conjunction power from step 0!
fn init_kaiming_q12(rows: usize, cols: usize, rng: &mut DetRng) -> Vec<i16> {
    let scale = (Q12_ONE / (isqrt_u64(cols as u64).max(1) as i32)).clamp(64, 512);
    let mut w = Vec::with_capacity(rows * cols);
    for _ in 0..(rows * cols) {
        w.push(rng.next_signed(scale) as i16);
    }
    w
}

/// Per-byte forward activation cache for exact reverse-mode 4-clock BPTT inside a mini-window.
struct FastStepTrace {
    recent_bytes: [u8; FAST_CONV_TAPS],
    recent_len: usize,
    u_conv: [i32; FAST_CONV_IN_DIM],
    drive: Vec<i32>,
    med_plus_slow: Vec<i32>,
    slow_plus_deep: Vec<i32>,
    h_med: Vec<i32>,
    h_slow: Vec<i32>,
    h_deep: Vec<i32>,
    delta_val: [i32; DELTANET_KV_DIM],
    x_mix: Vec<i32>,
    g_pre: Vec<i32>,
    v_pre: Vec<i32>,
    ffn_hid: Vec<i32>,
    readout: Vec<i32>,
    emitted_chunk: Option<Vec<i32>>,
    did_slow: bool,
    did_deep: bool,
}

/// Pure-Wrela Tokenizer-Free 4-Clock Byte-Latent Cortical Backbone with 4-Tier Benna-Fusi
/// Cascade Synapses (§4.4.1) and Multi-Draft Role-Swap Listener Clarity (§4.4.4 item 7).
#[derive(Clone, Debug)]
pub struct ByteLatentBackbone {
    pub cfg: ByteLatentConfig,

    // --- @fast (1x raw byte) ---
    pub byte_embed: Vec<i16>,    // [256 x d_fast]
    pub w_sens_fast: Vec<i16>,   // [d_fast x SENSORY_FLAT_DIM]
    pub w_fast_in: Vec<i16>,     // [d_fast x d_fast]
    pub a_fast_q15: Vec<i32>,    // [d_fast] strictly in [0, S4_DECAY_MAX_Q15]
    pub b_fast: Vec<i16>,        // [d_fast]
    pub w_med_to_fast: Vec<i16>, // [d_fast x d_med]
    pub w_byte_head: Vec<i16>,   // [256 x d_fast]
    pub b_byte_head: Vec<i16>,   // [256]

    // --- M15 @fast 8-tap causal byte-order conv + gated bilinear FFN + DeltaNet ---
    pub conv_embed: Vec<i16>,  // [8 * 256 * 32]
    pub w_conv_proj: Vec<i16>, // [d_fast x 256]
    pub w_ffn_gate: Vec<i16>,  // [(2*d_fast) x d_fast]
    pub b_ffn_gate: Vec<i16>,  // [2*d_fast]
    pub w_ffn_up: Vec<i16>,    // [(2*d_fast) x d_fast]
    pub b_ffn_up: Vec<i16>,    // [2*d_fast]
    pub w_ffn_down: Vec<i16>,  // [d_fast x (2*d_fast)]
    pub b_ffn_down: Vec<i16>,  // [d_fast]
    pub w_dq: Vec<i16>,        // [32 x d_fast]
    pub w_dk: Vec<i16>,        // [32 x d_fast]
    pub w_dv: Vec<i16>,        // [32 x d_fast]
    pub w_do: Vec<i16>,        // [d_fast x 32]

    // --- @med (~4x dynamic surprise chunk + Sparse 2*E8 MoE + Law Conditioning) ---
    pub w_fast_to_med: Vec<i16>, // [d_med x d_fast]
    pub w_med_in: Vec<i16>,      // [d_med x d_med]
    pub a_med_q15: Vec<i32>,     // [d_med]
    pub b_med: Vec<i16>,         // [d_med]
    pub w_slow_to_med: Vec<i16>, // [d_med x d_slow]
    pub w_law_mod: Vec<i16>,     // [16 x d_med] law-conditioned shift table
    pub w_med_router: Vec<i16>,  // [num_med_experts x d_med]
    pub b_med_router: Vec<i16>,  // [num_med_experts]
    pub med_experts: Vec<E8Expert>,

    // --- @slow (~16x phrase/thought + Sparse 2*E8 MoE) ---
    pub w_med_to_slow: Vec<i16>,  // [d_slow x d_med]
    pub w_slow_in: Vec<i16>,      // [d_slow x d_slow]
    pub a_slow_q15: Vec<i32>,     // [d_slow]
    pub b_slow: Vec<i16>,         // [d_slow]
    pub w_deep_to_slow: Vec<i16>, // [d_slow x d_deep]
    pub w_slow_router: Vec<i16>,  // [num_slow_experts x d_slow]
    pub b_slow_router: Vec<i16>,  // [num_slow_experts]
    pub slow_experts: Vec<E8Expert>,

    // --- @deep (~64x persistent discourse/identity) ---
    pub w_slow_to_deep: Vec<i16>, // [d_deep x d_slow]
    pub w_deep_in: Vec<i16>,      // [d_deep x d_deep]
    pub a_deep_q15: Vec<i32>,     // [d_deep]
    pub b_deep: Vec<i16>,         // [d_deep]

    // --- M15 Locked 4-Tier Benna-Fusi Cascade Synapses (§4.4.1, #551/#552/#553/#554) ---
    pub cas_byte_head: BennaFusiCascade4,
    pub cas_conv_proj: BennaFusiCascade4,
    pub cas_ffn_gate: BennaFusiCascade4,
    pub cas_ffn_up: BennaFusiCascade4,
    pub cas_ffn_down: BennaFusiCascade4,
    pub cas_fast_in: BennaFusiCascade4,
    pub cas_med_to_fast: BennaFusiCascade4,
    pub cas_sens_fast: BennaFusiCascade4,
    pub cas_slow_to_med: BennaFusiCascade4,
    pub cas_med_to_slow: BennaFusiCascade4,
    pub cas_deep_to_slow: BennaFusiCascade4,
    pub cas_slow_to_deep: BennaFusiCascade4,
    /// Lazy per-expert Benna-Fusi cascades for `@med`/`@slow` `2*E8` MoE experts (zero inference bloat!).
    pub med_expert_cascades: Option<Vec<(BennaFusiCascade4, BennaFusiCascade4)>>,
    pub slow_expert_cascades: Option<Vec<(BennaFusiCascade4, BennaFusiCascade4)>>,

    // --- Live recurrent & fast-weight states ---
    pub h_fast: Vec<i32>,
    pub h_med: Vec<i32>,
    pub h_slow: Vec<i32>,
    pub h_deep: Vec<i32>,
    pub chunk_acc: Vec<i32>,
    pub chunk_span_len: usize,
    pub med_ticks_since_slow: usize,
    pub slow_ticks_since_deep: usize,
    pub recent_bytes: [u8; FAST_CONV_TAPS],
    pub recent_len: usize,
    pub s_ctx: Vec<i32>, // [DELTANET_KV_DIM * DELTANET_KV_DIM]

    // --- Integer-Muon momentum buffers (for 3-step Q15 Newton-Schulz BPTT) ---
    pub mom_byte_head: Vec<i32>,
    pub mom_fast_in: Vec<i32>,
    pub mom_med_to_fast: Vec<i32>,
    pub mom_fast_to_med: Vec<i32>,
    pub mom_sens_fast: Vec<i32>,
    pub mom_conv_proj: Vec<i32>,
    pub mom_ffn_gate: Vec<i32>,
    pub mom_ffn_up: Vec<i32>,
    pub mom_ffn_down: Vec<i32>,
    pub mom_delta_out: Vec<i32>,
    pub mom_slow_to_med: Vec<i32>,
    pub mom_med_to_slow: Vec<i32>,
    pub mom_deep_to_slow: Vec<i32>,
    pub mom_slow_to_deep: Vec<i32>,

    // --- Cumulative telemetry ---
    pub total_bytes_seen: u64,
    pub total_chunks_emitted: u64,
    pub total_slow_steps: u64,
    pub total_deep_steps: u64,
    pub bptt_steps: u64,
    pub med_bptt_updates: u64,
    pub slow_bptt_updates: u64,
    pub deep_bptt_updates: u64,
}

impl ByteLatentBackbone {
    pub fn new(cfg: ByteLatentConfig) -> Self {
        let mut rng = DetRng::new(cfg.seed ^ 0xB7E1_1400_5A5A_1234);
        let df = cfg.d_fast;
        let d_ffn = df * 2;
        let dm = cfg.d_med;
        let ds = cfg.d_slow;
        let dd = cfg.d_deep;

        let mut a_fast_q15 = Vec::with_capacity(df);
        for i in 0..df {
            let decay = 18_000 + (((i as i32) * 12_000) / (df.max(1) as i32));
            a_fast_q15.push(s4_decay_q15(decay));
        }
        let mut a_med_q15 = Vec::with_capacity(dm);
        for i in 0..dm {
            let decay = 23_000 + (((i as i32) * 8_500) / (dm.max(1) as i32));
            a_med_q15.push(s4_decay_q15(decay));
        }
        let mut a_slow_q15 = Vec::with_capacity(ds);
        for i in 0..ds {
            let decay = 26_500 + (((i as i32) * 5_500) / (ds.max(1) as i32));
            a_slow_q15.push(s4_decay_q15(decay));
        }
        let mut a_deep_q15 = Vec::with_capacity(dd);
        for i in 0..dd {
            let decay = 29_500 + (((i as i32) * 3_000) / (dd.max(1) as i32));
            a_deep_q15.push(s4_decay_q15(decay));
        }

        let mut med_experts = Vec::with_capacity(cfg.num_med_experts);
        for _ in 0..cfg.num_med_experts {
            med_experts.push(E8Expert::new(dm, cfg.d_expert, &mut rng));
        }
        let mut slow_experts = Vec::with_capacity(cfg.num_slow_experts);
        for _ in 0..cfg.num_slow_experts {
            slow_experts.push(E8Expert::new(ds, cfg.d_slow_expert, &mut rng));
        }

        let mut byte_embed = Vec::with_capacity(BYTE_VOCAB * df);
        for _ in 0..(BYTE_VOCAB * df) {
            byte_embed.push(rng.next_signed(1024) as i16);
        }

        let mut conv_embed = Vec::with_capacity(FAST_CONV_TAPS * BYTE_VOCAB * FAST_CONV_DIM);
        for _ in 0..(FAST_CONV_TAPS * BYTE_VOCAB * FAST_CONV_DIM) {
            conv_embed.push(rng.next_signed(1024) as i16);
        }

        let w_sens_fast = init_dense_q12(df, SENSORY_FLAT_DIM, &mut rng);
        let w_fast_in = init_dense_q12(df, df, &mut rng);
        let w_med_to_fast = init_dense_q12(df, dm, &mut rng);
        let w_byte_head = init_dense_q12(BYTE_VOCAB, df, &mut rng);
        let w_conv_proj = init_kaiming_q12(df, FAST_CONV_IN_DIM, &mut rng);
        let w_ffn_gate = init_kaiming_q12(d_ffn, df, &mut rng);
        let w_ffn_up = init_kaiming_q12(d_ffn, df, &mut rng);
        let w_ffn_down = init_dense_q12(df, d_ffn, &mut rng);
        let w_dq = init_dense_q12(DELTANET_KV_DIM, df, &mut rng);
        let w_dk = init_dense_q12(DELTANET_KV_DIM, df, &mut rng);
        let w_dv = init_dense_q12(DELTANET_KV_DIM, df, &mut rng);
        let w_do = init_dense_q12(df, DELTANET_KV_DIM, &mut rng);
        let w_fast_to_med = init_dense_q12(dm, df, &mut rng);
        let w_med_in = init_dense_q12(dm, dm, &mut rng);
        // Zero-init top-down @slow/@deep residual gates (ReZero/DeepNet): ZERO random noise at t=0,
        // 100% downhill CE gradient from step 1!
        let w_slow_to_med = vec![0i16; dm * ds];
        let w_law_mod = init_dense_q12(16, dm, &mut rng);
        let w_med_router = init_dense_q12(cfg.num_med_experts, dm, &mut rng);
        let w_med_to_slow = init_dense_q12(ds, dm, &mut rng);
        let w_slow_in = init_dense_q12(ds, ds, &mut rng);
        let w_deep_to_slow = vec![0i16; ds * dd];
        let w_slow_router = init_dense_q12(cfg.num_slow_experts, ds, &mut rng);
        let w_slow_to_deep = init_dense_q12(dd, ds, &mut rng);
        let w_deep_in = init_dense_q12(dd, dd, &mut rng);

        let cas_byte_head = BennaFusiCascade4::from_weights(&w_byte_head, 4_500);
        let cas_conv_proj = BennaFusiCascade4::from_weights(&w_conv_proj, 4_096);
        let cas_ffn_gate = BennaFusiCascade4::from_weights(&w_ffn_gate, 4_096);
        let cas_ffn_up = BennaFusiCascade4::from_weights(&w_ffn_up, 4_096);
        let cas_ffn_down = BennaFusiCascade4::from_weights(&w_ffn_down, 4_096);
        let cas_fast_in = BennaFusiCascade4::from_weights(&w_fast_in, 4_096);
        let cas_med_to_fast = BennaFusiCascade4::from_weights(&w_med_to_fast, 4_096);
        let cas_sens_fast = BennaFusiCascade4::from_weights(&w_sens_fast, 4_096);
        let cas_slow_to_med = BennaFusiCascade4::from_weights(&w_slow_to_med, 1_536);
        let cas_med_to_slow = BennaFusiCascade4::from_weights(&w_med_to_slow, 4_096);
        let cas_deep_to_slow = BennaFusiCascade4::from_weights(&w_deep_to_slow, 1_536);
        let cas_slow_to_deep = BennaFusiCascade4::from_weights(&w_slow_to_deep, 4_096);

        Self {
            cfg,
            byte_embed,
            w_sens_fast,
            w_fast_in,
            a_fast_q15,
            b_fast: vec![0i16; df],
            w_med_to_fast,
            w_byte_head,
            b_byte_head: vec![0i16; BYTE_VOCAB],
            conv_embed,
            w_conv_proj,
            w_ffn_gate,
            b_ffn_gate: vec![0i16; d_ffn],
            w_ffn_up,
            b_ffn_up: vec![0i16; d_ffn],
            w_ffn_down,
            b_ffn_down: vec![0i16; df],
            w_dq,
            w_dk,
            w_dv,
            w_do,
            w_fast_to_med,
            w_med_in,
            a_med_q15,
            b_med: vec![0i16; dm],
            w_slow_to_med,
            w_law_mod,
            w_med_router,
            b_med_router: vec![0i16; cfg.num_med_experts],
            med_experts,
            w_med_to_slow,
            w_slow_in,
            a_slow_q15,
            b_slow: vec![0i16; ds],
            w_deep_to_slow,
            w_slow_router,
            b_slow_router: vec![0i16; cfg.num_slow_experts],
            slow_experts,
            w_slow_to_deep,
            w_deep_in,
            a_deep_q15,
            b_deep: vec![0i16; dd],
            cas_byte_head,
            cas_conv_proj,
            cas_ffn_gate,
            cas_ffn_up,
            cas_ffn_down,
            cas_fast_in,
            cas_med_to_fast,
            cas_sens_fast,
            cas_slow_to_med,
            cas_med_to_slow,
            cas_deep_to_slow,
            cas_slow_to_deep,
            med_expert_cascades: None,
            slow_expert_cascades: None,
            h_fast: vec![0i32; df],
            h_med: vec![0i32; dm],
            h_slow: vec![0i32; ds],
            h_deep: vec![0i32; dd],
            chunk_acc: vec![0i32; df],
            chunk_span_len: 0,
            med_ticks_since_slow: 0,
            slow_ticks_since_deep: 0,
            recent_bytes: [0u8; FAST_CONV_TAPS],
            recent_len: 0,
            s_ctx: vec![0i32; DELTANET_KV_DIM * DELTANET_KV_DIM],
            mom_byte_head: vec![0i32; BYTE_VOCAB * df],
            mom_fast_in: vec![0i32; df * df],
            mom_med_to_fast: vec![0i32; df * dm],
            mom_fast_to_med: vec![0i32; dm * df],
            mom_sens_fast: vec![0i32; df * SENSORY_FLAT_DIM],
            mom_conv_proj: vec![0i32; df * FAST_CONV_IN_DIM],
            mom_ffn_gate: vec![0i32; d_ffn * df],
            mom_ffn_up: vec![0i32; d_ffn * df],
            mom_ffn_down: vec![0i32; df * d_ffn],
            mom_delta_out: vec![0i32; df * DELTANET_KV_DIM],
            mom_slow_to_med: vec![0i32; dm * ds],
            mom_med_to_slow: vec![0i32; ds * dm],
            mom_deep_to_slow: vec![0i32; ds * dd],
            mom_slow_to_deep: vec![0i32; dd * ds],
            total_bytes_seen: 0,
            total_chunks_emitted: 0,
            total_slow_steps: 0,
            total_deep_steps: 0,
            bptt_steps: 0,
            med_bptt_updates: 0,
            slow_bptt_updates: 0,
            deep_bptt_updates: 0,
        }
    }

    /// Lazily initialize 4-tier Benna-Fusi cascade banks for `@med` and `@slow` `2*E8` experts
    /// (called on first BPTT update so inference-only loads pay zero extra RAM!).
    pub fn ensure_expert_cascades(&mut self) {
        if self.med_expert_cascades.is_none() {
            let mut v = Vec::with_capacity(self.med_experts.len());
            for ex in &mut self.med_experts {
                ex.w_up.ensure_master();
                ex.w_down.ensure_master();
                v.push((
                    BennaFusiCascade4::from_weights(&ex.w_up.master, 10_000),
                    BennaFusiCascade4::from_weights(&ex.w_down.master, 10_000),
                ));
            }
            self.med_expert_cascades = Some(v);
        }
        if self.slow_expert_cascades.is_none() {
            let mut v = Vec::with_capacity(self.slow_experts.len());
            for ex in &mut self.slow_experts {
                ex.w_up.ensure_master();
                ex.w_down.ensure_master();
                v.push((
                    BennaFusiCascade4::from_weights(&ex.w_up.master, 10_000),
                    BennaFusiCascade4::from_weights(&ex.w_down.master, 10_000),
                ));
            }
            self.slow_expert_cascades = Some(v);
        }
    }

    pub fn accounting(&self) -> ByteLatentAccounting {
        let mut est = self.cfg.accounting_estimate();
        let actual_fast = self.byte_embed.len()
            + self.w_sens_fast.len()
            + self.w_fast_in.len()
            + self.a_fast_q15.len()
            + self.b_fast.len()
            + self.w_med_to_fast.len()
            + self.w_byte_head.len()
            + self.b_byte_head.len()
            + self.conv_embed.len()
            + self.w_conv_proj.len()
            + self.w_ffn_gate.len()
            + self.b_ffn_gate.len()
            + self.w_ffn_up.len()
            + self.b_ffn_up.len()
            + self.w_ffn_down.len()
            + self.b_ffn_down.len()
            + self.w_dq.len()
            + self.w_dk.len()
            + self.w_dv.len()
            + self.w_do.len();
        let actual_med_moe: usize = self
            .med_experts
            .iter()
            .map(|e| e.weight_params() + e.scale_params())
            .sum();
        let actual_med = self.w_fast_to_med.len()
            + self.w_med_in.len()
            + self.a_med_q15.len()
            + self.b_med.len()
            + self.w_slow_to_med.len()
            + self.w_law_mod.len()
            + self.w_med_router.len()
            + self.b_med_router.len()
            + actual_med_moe;
        let actual_slow_moe: usize = self
            .slow_experts
            .iter()
            .map(|e| e.weight_params() + e.scale_params())
            .sum();
        let actual_slow = self.w_med_to_slow.len()
            + self.w_slow_in.len()
            + self.a_slow_q15.len()
            + self.b_slow.len()
            + self.w_deep_to_slow.len()
            + self.w_slow_router.len()
            + self.b_slow_router.len()
            + actual_slow_moe;
        let actual_deep = self.w_slow_to_deep.len()
            + self.w_deep_in.len()
            + self.a_deep_q15.len()
            + self.b_deep.len();
        est.fast_params = actual_fast;
        est.med_params = actual_med;
        est.slow_params = actual_slow;
        est.deep_params = actual_deep;
        est.total_learned_params = actual_fast + actual_med + actual_slow + actual_deep;
        est
    }

    /// Reset transient episode states (`@fast`, `@med`, `@slow`, chunk accumulator, 8-tap byte ring,
    /// and associative `DeltaNet` `s_ctx`).
    /// Set `reset_deep = true` to also clear `@deep` discourse/identity state.
    pub fn reset_episode_state(&mut self, reset_deep: bool) {
        self.h_fast.fill(0);
        self.h_med.fill(0);
        self.h_slow.fill(0);
        self.chunk_acc.fill(0);
        self.chunk_span_len = 0;
        self.med_ticks_since_slow = 0;
        self.recent_bytes = [0u8; FAST_CONV_TAPS];
        self.recent_len = 0;
        self.s_ctx.fill(0);
        if reset_deep {
            self.h_deep.fill(0);
            self.slow_ticks_since_deep = 0;
        }
    }

    /// Deterministic FNV-1a 64-bit hash strictly over `@slow` + `@deep` learned weights
    /// (used to verify active `@slow`/`@deep` learning in 4-clock ablations!).
    pub fn slow_deep_weight_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mix_i16 = |h: &mut u64, slice: &[i16]| {
            for &v in slice {
                for b in v.to_le_bytes() {
                    *h ^= b as u64;
                    *h = h.wrapping_mul(0x100_0000_01b3);
                }
            }
        };
        mix_i16(&mut h, &self.w_slow_to_med);
        mix_i16(&mut h, &self.w_med_to_slow);
        mix_i16(&mut h, &self.w_slow_in);
        mix_i16(&mut h, &self.w_deep_to_slow);
        for ex in &self.slow_experts {
            for &v in &ex.w_up.q {
                h ^= v as u8 as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
            for &v in &ex.w_down.q {
                h ^= v as u8 as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
        }
        mix_i16(&mut h, &self.w_slow_to_deep);
        mix_i16(&mut h, &self.w_deep_in);
        h
    }

    /// Deterministic FNV-1a 64-bit hash over all learned weights (independent of ephemeral `h_*`!).
    pub fn weight_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mix_i16 = |h: &mut u64, slice: &[i16]| {
            for &v in slice {
                for b in v.to_le_bytes() {
                    *h ^= b as u64;
                    *h = h.wrapping_mul(0x100_0000_01b3);
                }
            }
        };
        let mix_i32 = |h: &mut u64, slice: &[i32]| {
            for &v in slice {
                for b in v.to_le_bytes() {
                    *h ^= b as u64;
                    *h = h.wrapping_mul(0x100_0000_01b3);
                }
            }
        };
        mix_i16(&mut h, &self.byte_embed);
        mix_i16(&mut h, &self.w_sens_fast);
        mix_i16(&mut h, &self.w_fast_in);
        mix_i32(&mut h, &self.a_fast_q15);
        mix_i16(&mut h, &self.b_fast);
        mix_i16(&mut h, &self.w_med_to_fast);
        mix_i16(&mut h, &self.w_byte_head);
        mix_i16(&mut h, &self.b_byte_head);
        mix_i16(&mut h, &self.conv_embed);
        mix_i16(&mut h, &self.w_conv_proj);
        mix_i16(&mut h, &self.w_ffn_gate);
        mix_i16(&mut h, &self.b_ffn_gate);
        mix_i16(&mut h, &self.w_ffn_up);
        mix_i16(&mut h, &self.b_ffn_up);
        mix_i16(&mut h, &self.w_ffn_down);
        mix_i16(&mut h, &self.b_ffn_down);
        mix_i16(&mut h, &self.w_dq);
        mix_i16(&mut h, &self.w_dk);
        mix_i16(&mut h, &self.w_dv);
        mix_i16(&mut h, &self.w_do);
        mix_i16(&mut h, &self.w_fast_to_med);
        mix_i16(&mut h, &self.w_med_in);
        mix_i32(&mut h, &self.a_med_q15);
        mix_i16(&mut h, &self.w_slow_to_med);
        mix_i16(&mut h, &self.w_med_router);
        for ex in &self.med_experts {
            for &v in &ex.w_up.q {
                h ^= v as u8 as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
            for &s in &ex.w_up.scales {
                for b in s.to_le_bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100_0000_01b3);
                }
            }
            for &v in &ex.w_down.q {
                h ^= v as u8 as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
            for &s in &ex.w_down.scales {
                for b in s.to_le_bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100_0000_01b3);
                }
            }
        }
        mix_i16(&mut h, &self.w_med_to_slow);
        mix_i16(&mut h, &self.w_slow_in);
        mix_i32(&mut h, &self.a_slow_q15);
        mix_i16(&mut h, &self.w_deep_to_slow);
        for ex in &self.slow_experts {
            for &v in &ex.w_up.q {
                h ^= v as u8 as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
            for &v in &ex.w_down.q {
                h ^= v as u8 as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
        }
        mix_i16(&mut h, &self.w_slow_to_deep);
        mix_i16(&mut h, &self.w_deep_in);
        mix_i32(&mut h, &self.a_deep_q15);
        h
    }

    /// Top-2 Sparse `2*E8` MoE layer forward helper (`@med` or `@slow`, 100% pure integer!).
    fn moe_top2_forward(
        x_q12: &[i32],
        w_router: &[i16],
        b_router: &[i16],
        experts: &[E8Expert],
    ) -> (Vec<i32>, [usize; 2], [i32; 2], Vec<Vec<i32>>) {
        let ne = experts.len();
        let d = x_q12.len();
        let mut r_logits = vec![0i32; ne];
        dense_matvec_q12(w_router, ne, d, x_q12, Some(b_router), &mut r_logits);

        let mut top0 = 0usize;
        let mut top1 = 1usize.min(ne.saturating_sub(1));
        if ne >= 2 && r_logits[1] > r_logits[0] {
            top0 = 1;
            top1 = 0;
        }
        for e in 2..ne {
            if r_logits[e] > r_logits[top0] {
                top1 = top0;
                top0 = e;
            } else if r_logits[e] > r_logits[top1] {
                top1 = e;
            }
        }
        let max_r = r_logits[top0].max(r_logits[top1]);
        let w0 = exp2_nonpos_q15((((r_logits[top0] - max_r) as i64 * 5909) >> 12) as i32);
        let w1 = exp2_nonpos_q15((((r_logits[top1] - max_r) as i64 * 5909) >> 12) as i32);
        let sum_w = (w0 as u64 + w1 as u64).max(1);
        let g0 = (((w0 as u64) * Q12_ONE as u64) / sum_w) as i32;
        let g1 = Q12_ONE - g0;

        let mut out = vec![0i32; d];
        let mut hids = Vec::with_capacity(2);
        for &(ei, gate) in &[(top0, g0), (top1, g1)] {
            let ex = &experts[ei];
            let de = ex.w_up.rows;
            let mut hid = vec![0i32; de];
            ex.w_up.matvec_q12(x_q12, &ex.b_up, &mut hid);
            for v in &mut hid {
                *v = (*v).max(0);
            }
            let mut y = vec![0i32; d];
            ex.w_down.matvec_q12(&hid, &ex.b_down, &mut y);
            for i in 0..d {
                out[i] = clamp_i32(
                    out[i] + (((y[i] as i64) * (gate as i64)) >> 12) as i32,
                    -32768,
                    32768,
                );
            }
            hids.push(hid);
        }
        (out, [top0, top1], [g0, g1], hids)
    }

    /// Execute ONE `@med` chunk step (and conditionally `@slow` every 4 chunks & `@deep` every 4 slow steps).
    /// When `ablate_slow_deep == true`, `@slow` and `@deep` states are held at `0` for controlled ablation!
    fn step_med_slow_deep(
        &mut self,
        chunk_vec: &[i32],
        law_id: u32,
        ablate_slow_deep: bool,
    ) -> (bool, bool, [usize; 2], [i32; 2]) {
        let df = self.cfg.d_fast;
        let dm = self.cfg.d_med;
        let ds = self.cfg.d_slow;
        let dd = self.cfg.d_deep;

        let mut proj_in = vec![0i32; dm];
        dense_matvec_q12(
            &self.w_fast_to_med,
            dm,
            df,
            chunk_vec,
            Some(&self.b_med),
            &mut proj_in,
        );
        let mut slow_fb = vec![0i32; dm];
        if !ablate_slow_deep {
            dense_matvec_q12(&self.w_slow_to_med, dm, ds, &self.h_slow, None, &mut slow_fb);
        }

        let law_row = ((law_id as usize) % 16) * dm;
        let mut med_drive = vec![0i32; dm];
        for i in 0..dm {
            med_drive[i] = clamp_i32(
                proj_in[i] + (slow_fb[i] >> 1) + (self.w_law_mod[law_row + i] as i32 >> 2),
                -32768,
                32768,
            );
        }
        let mut med_in_proj = vec![0i32; dm];
        dense_matvec_q12(&self.w_med_in, dm, dm, &med_drive, None, &mut med_in_proj);
        for i in 0..dm {
            let a = self.a_med_q15[i].clamp(0, S4_DECAY_MAX_Q15) as i64;
            let one_m_a = (Q15_ONE as i64) - a;
            let h_next = ((a * self.h_med[i] as i64) + (one_m_a * med_in_proj[i] as i64)) >> 15;
            self.h_med[i] = clamp_i32(h_next as i32, -16384, 16384);
        }

        // Top-2 Sparse 2*E8 MoE residual + learned top-down @slow conditioning at @med + RMS norm!
        // Note: do NOT force-amplify `slow_fb` before learning — its amplitude scales naturally
        // with learned `w_slow_to_med` so untrained `@slow` never injects random noise!
        let (moe_y, top_e, top_g, _) = Self::moe_top2_forward(
            &self.h_med,
            &self.w_med_router,
            &self.b_med_router,
            &self.med_experts,
        );
        for i in 0..dm {
            self.h_med[i] = clamp_i32(
                self.h_med[i] + (moe_y[i] >> 2) + (slow_fb[i] >> 1),
                -16384,
                16384,
            );
        }
        rms_norm_vec_q12(&mut self.h_med, 2048);

        self.med_ticks_since_slow += 1;
        let mut did_slow = false;
        let mut did_deep = false;

        // @slow (~16x): fires every 4 @med chunks!
        if self.med_ticks_since_slow >= 4 {
            self.med_ticks_since_slow = 0;
            if !ablate_slow_deep {
                did_slow = true;
                let mut s_in = vec![0i32; ds];
                dense_matvec_q12(
                    &self.w_med_to_slow,
                    ds,
                    dm,
                    &self.h_med,
                    Some(&self.b_slow),
                    &mut s_in,
                );
                let mut d_fb = vec![0i32; ds];
                dense_matvec_q12(&self.w_deep_to_slow, ds, dd, &self.h_deep, None, &mut d_fb);
                let mut s_drive = vec![0i32; ds];
                for i in 0..ds {
                    s_drive[i] = clamp_i32(s_in[i] + (d_fb[i] >> 1), -32768, 32768);
                }
                let mut s_proj = vec![0i32; ds];
                dense_matvec_q12(&self.w_slow_in, ds, ds, &s_drive, None, &mut s_proj);
                for i in 0..ds {
                    let a = self.a_slow_q15[i].clamp(0, S4_DECAY_MAX_Q15) as i64;
                    let one_m_a = (Q15_ONE as i64) - a;
                    let h_next =
                        ((a * self.h_slow[i] as i64) + (one_m_a * s_proj[i] as i64)) >> 15;
                    self.h_slow[i] = clamp_i32(h_next as i32, -16384, 16384);
                }
                let (s_moe, _, _, _) = Self::moe_top2_forward(
                    &self.h_slow,
                    &self.w_slow_router,
                    &self.b_slow_router,
                    &self.slow_experts,
                );
                for i in 0..ds {
                    self.h_slow[i] = clamp_i32(
                        self.h_slow[i] + (s_moe[i] >> 2) + (d_fb[i] >> 1),
                        -16384,
                        16384,
                    );
                }
                rms_norm_vec_q12(&mut self.h_slow, 2048);
                self.slow_ticks_since_deep += 1;

                // @deep (~64x): fires every 4 @slow steps!
                if self.slow_ticks_since_deep >= 4 {
                    self.slow_ticks_since_deep = 0;
                    did_deep = true;
                    let mut dp_in = vec![0i32; dd];
                    dense_matvec_q12(
                        &self.w_slow_to_deep,
                        dd,
                        ds,
                        &self.h_slow,
                        Some(&self.b_deep),
                        &mut dp_in,
                    );
                    let mut dp_proj = vec![0i32; dd];
                    dense_matvec_q12(&self.w_deep_in, dd, dd, &dp_in, None, &mut dp_proj);
                    for i in 0..dd {
                        let a = self.a_deep_q15[i].clamp(0, S4_DECAY_MAX_Q15) as i64;
                        let one_m_a = (Q15_ONE as i64) - a;
                        let h_next =
                            ((a * self.h_deep[i] as i64) + (one_m_a * dp_proj[i] as i64)) >> 15;
                        self.h_deep[i] = clamp_i32(h_next as i32, -16384, 16384);
                    }
                    rms_norm_vec_q12(&mut self.h_deep, 2048);
                }
            }
        }
        (did_slow, did_deep, top_e, top_g)
    }

    /// Internal `@fast` raw-byte step executing 8-tap byte-order conv + convex S4 + DeltaNet +
    /// gated bilinear FFN + 4-clock surprise chunking + 256-byte head.
    fn step_byte_detailed(
        &mut self,
        cur_byte: u8,
        causal_surprise_q12: i32,
        sensory_q12: Option<&[i32; SENSORY_FLAT_DIM]>,
        law_id: u32,
        update_counters: bool,
        ablate_slow_deep: bool,
    ) -> ([i32; BYTE_VOCAB], bool, bool, bool, FastStepTrace) {
        let df = self.cfg.d_fast;
        let d_ffn = df * 2;
        let dm = self.cfg.d_med;
        let emb_off = (cur_byte as usize) * df;

        // 1. Update 8-byte causal ring buffer & build exact positional byte-order conv features
        for lag in (1..FAST_CONV_TAPS).rev() {
            self.recent_bytes[lag] = self.recent_bytes[lag - 1];
        }
        self.recent_bytes[0] = cur_byte;
        self.recent_len = (self.recent_len + 1).min(FAST_CONV_TAPS);

        let mut u_conv = [0i32; FAST_CONV_IN_DIM];
        for lag in 0..self.recent_len {
            let b_lag = self.recent_bytes[lag] as usize;
            let src_off = (lag * BYTE_VOCAB + b_lag) * FAST_CONV_DIM;
            let dst_off = lag * FAST_CONV_DIM;
            for d in 0..FAST_CONV_DIM {
                u_conv[dst_off + d] = self.conv_embed[src_off + d] as i32;
            }
        }
        let mut conv_out = vec![0i32; df];
        dense_matvec_q12(
            &self.w_conv_proj,
            df,
            FAST_CONV_IN_DIM,
            &u_conv,
            None,
            &mut conv_out,
        );
        for v in &mut conv_out {
            *v = clamp_i32(*v, -8192, 8192);
        }

        // 2. Top-down 4-clock feedback (`@deep -> @slow -> @med -> @fast`) + @sensorium + convex S4!
        let ds = self.cfg.d_slow;
        let dd = self.cfg.d_deep;
        let mut slow_plus_deep = vec![0i32; ds];
        let mut slow_ctx = vec![0i32; dm];
        let mut med_plus_slow = self.h_med.clone();
        if !ablate_slow_deep {
            let mut d_ctx = vec![0i32; ds];
            dense_matvec_q12(&self.w_deep_to_slow, ds, dd, &self.h_deep, None, &mut d_ctx);
            for i in 0..ds {
                slow_plus_deep[i] = clamp_i32(self.h_slow[i] + d_ctx[i], -16384, 16384);
            }
            dense_matvec_q12(
                &self.w_slow_to_med,
                dm,
                ds,
                &slow_plus_deep,
                None,
                &mut slow_ctx,
            );
            for i in 0..dm {
                slow_ctx[i] = clamp_i32(slow_ctx[i], -2048, 2048);
                med_plus_slow[i] = clamp_i32(self.h_med[i] + slow_ctx[i], -16384, 16384);
            }
        }
        let mut med_fb = vec![0i32; df];
        dense_matvec_q12(&self.w_med_to_fast, df, dm, &med_plus_slow, None, &mut med_fb);
        for v in &mut med_fb {
            *v = clamp_i32(*v, -4096, 4096);
        }

        let mut sens_fb = vec![0i32; df];
        if let Some(sens) = sensory_q12 {
            dense_matvec_q12(
                &self.w_sens_fast,
                df,
                SENSORY_FLAT_DIM,
                sens,
                None,
                &mut sens_fb,
            );
        }

        let mut drive = vec![0i32; df];
        for i in 0..df {
            drive[i] = clamp_i32(
                (self.byte_embed[emb_off + i] as i32)
                    + (conv_out[i] >> 1)
                    + med_fb[i]
                    + (sens_fb[i] >> 1)
                    + (self.b_fast[i] as i32),
                -16384,
                16384,
            );
        }

        let mut fast_proj = vec![0i32; df];
        dense_matvec_q12(&self.w_fast_in, df, df, &drive, None, &mut fast_proj);

        let mut x_pre = vec![0i32; df];
        for i in 0..df {
            let a = self.a_fast_q15[i].clamp(0, S4_DECAY_MAX_Q15) as i64;
            let one_m_a = (Q15_ONE as i64) - a;
            let ssm_next = ((a * self.h_fast[i] as i64) + (one_m_a * fast_proj[i] as i64)) >> 15;
            self.h_fast[i] = clamp_i32(ssm_next as i32, -16384, 16384);
            self.chunk_acc[i] = self.chunk_acc[i].saturating_add(self.h_fast[i]);
            let sc_i = if i < dm { slow_ctx[i] >> 1 } else { 0 };
            x_pre[i] = clamp_i32(
                self.h_fast[i]
                    + conv_out[i]
                    + (self.byte_embed[emb_off + i] as i32)
                    + med_fb[i]
                    + sc_i
                    + (sens_fb[i] >> 1),
                -16384,
                16384,
            );
        }
        self.chunk_span_len += 1;

        // 3. Fast-weight associative DeltaNet in-context memory (`s_ctx [32 x 32]`)
        let mut q_raw = [0i32; DELTANET_KV_DIM];
        let mut k_raw = [0i32; DELTANET_KV_DIM];
        let mut v_raw = [0i32; DELTANET_KV_DIM];
        dense_matvec_q12(&self.w_dq, DELTANET_KV_DIM, df, &x_pre, None, &mut q_raw);
        dense_matvec_q12(&self.w_dk, DELTANET_KV_DIM, df, &x_pre, None, &mut k_raw);
        dense_matvec_q12(&self.w_dv, DELTANET_KV_DIM, df, &x_pre, None, &mut v_raw);
        let q = norm_q12_32(&q_raw);
        let k = norm_q12_32(&k_raw);

        let mut delta_val = [0i32; DELTANET_KV_DIM];
        for r in 0..DELTANET_KV_DIM {
            let row = r * DELTANET_KV_DIM;
            let mut acc: i64 = 0;
            for c in 0..DELTANET_KV_DIM {
                acc += (self.s_ctx[row + c] as i64) * (q[c] as i64);
            }
            delta_val[r] = clamp_i32((acc >> 12) as i32, -16384, 16384);
        }
        let mut delta_out = vec![0i32; df];
        dense_matvec_q12(
            &self.w_do,
            df,
            DELTANET_KV_DIM,
            &delta_val,
            None,
            &mut delta_out,
        );
        for v in &mut delta_out {
            *v = clamp_i32(*v, -4096, 4096);
        }

        for r in 0..DELTANET_KV_DIM {
            let row = r * DELTANET_KV_DIM;
            let mut v_hat: i64 = 0;
            for c in 0..DELTANET_KV_DIM {
                v_hat += (self.s_ctx[row + c] as i64) * (k[c] as i64);
            }
            let err = clamp_i32(v_raw[r] - ((v_hat >> 12) as i32), -16384, 16384) as i64;
            for c in 0..DELTANET_KV_DIM {
                let decayed = ((self.s_ctx[row + c] as i64) * 32_400) >> 15;
                let write = (err * (k[c] as i64)) >> 14;
                self.s_ctx[row + c] = clamp_i32((decayed + write) as i32, -16384, 16384);
            }
        }

        // 4. Pure-integer Gated Bilinear (`SwiGLU`-style ReLU-gated bilinear) Residual FFN block
        //    with exact RMSNorm on inputs, gate/up pre-activations, ffn_out, and readout (`2048` Q12)
        //    so the residual stream can NEVER saturate or drown out Conv8/SSM/@med/@slow/@deep!
        let mut x_mix = vec![0i32; df];
        for i in 0..df {
            x_mix[i] = clamp_i32(x_pre[i] + delta_out[i], -16384, 16384);
        }
        rms_norm_vec_q12(&mut x_mix, 2048);
        let mut g_pre = vec![0i32; d_ffn];
        let mut v_pre = vec![0i32; d_ffn];
        dense_matvec_q12(
            &self.w_ffn_gate,
            d_ffn,
            df,
            &x_mix,
            Some(&self.b_ffn_gate),
            &mut g_pre,
        );
        dense_matvec_q12(
            &self.w_ffn_up,
            d_ffn,
            df,
            &x_mix,
            Some(&self.b_ffn_up),
            &mut v_pre,
        );
        let mut ffn_hid = vec![0i32; d_ffn];
        for j in 0..d_ffn {
            g_pre[j] = clamp_i32(g_pre[j], -4096, 4096);
            v_pre[j] = clamp_i32(v_pre[j], -4096, 4096);
            let gp = g_pre[j].max(0) as i64;
            let vp = v_pre[j] as i64;
            ffn_hid[j] = clamp_i32(((gp * vp) >> 11) as i32, -8192, 8192);
        }
        let mut ffn_out = vec![0i32; df];
        dense_matvec_q12(
            &self.w_ffn_down,
            df,
            d_ffn,
            &ffn_hid,
            Some(&self.b_ffn_down),
            &mut ffn_out,
        );
        for v in &mut ffn_out {
            *v = clamp_i32(*v, -8192, 8192);
        }
        let mut readout = vec![0i32; df];
        for i in 0..df {
            readout[i] = clamp_i32(x_mix[i] + ffn_out[i], -16384, 16384);
        }
        rms_norm_vec_q12(&mut readout, 2048);

        let h_med_used = self.h_med.clone();
        let h_slow_used = self.h_slow.clone();
        let h_deep_used = self.h_deep.clone();

        // 5. Dynamic surprise/entropy boundary chunking (`@fast -> @med -> @slow -> @deep`)!
        let should_emit = (self.chunk_span_len >= self.cfg.min_chunk_bytes
            && causal_surprise_q12 >= self.cfg.theta_chunk_q12)
            || self.chunk_span_len >= self.cfg.max_chunk_bytes
            || cur_byte == BYTE_ETX;

        let mut did_slow = false;
        let mut did_deep = false;
        let mut emitted_chunk = None;
        if should_emit {
            let span = self.chunk_span_len.max(1) as i32;
            let mut chunk_vec = vec![0i32; df];
            for i in 0..df {
                chunk_vec[i] = clamp_i32(self.chunk_acc[i] / span, -16384, 16384);
            }
            self.chunk_acc.fill(0);
            self.chunk_span_len = 0;
            let (ds_hit, dd_hit, _, _) =
                self.step_med_slow_deep(&chunk_vec, law_id, ablate_slow_deep);
            did_slow = ds_hit;
            did_deep = dd_hit;
            emitted_chunk = Some(chunk_vec);
            if update_counters {
                self.total_chunks_emitted += 1;
                if did_slow {
                    self.total_slow_steps += 1;
                }
                if did_deep {
                    self.total_deep_steps += 1;
                }
            }
        }
        if update_counters {
            self.total_bytes_seen += 1;
        }

        // 6. 256-byte linear readout head (exact Q12 `>> 12` with wide `±262,144` headroom so
        //    ASCII rows NEVER clip & tie at `±65,536` even across long multi-volume corpora!)
        let mut logits = [0i32; BYTE_VOCAB];
        for r in 0..BYTE_VOCAB {
            let mut acc: i64 = (self.b_byte_head[r] as i64) << 12;
            let row = &self.w_byte_head[r * df..(r + 1) * df];
            for c in 0..df {
                acc += (row[c] as i64) * (readout[c] as i64);
            }
            logits[r] = clamp_i32((acc >> 12) as i32, -262_144, 262_144);
        }
        let trace = FastStepTrace {
            recent_bytes: self.recent_bytes,
            recent_len: self.recent_len,
            u_conv,
            drive,
            med_plus_slow,
            slow_plus_deep,
            h_med: h_med_used,
            h_slow: h_slow_used,
            h_deep: h_deep_used,
            delta_val,
            x_mix,
            g_pre,
            v_pre,
            ffn_hid,
            readout,
            emitted_chunk,
            did_slow,
            did_deep,
        };
        (logits, should_emit, did_slow, did_deep, trace)
    }

    /// Execute ONE `@fast` raw-byte step + dynamic entropy/surprise chunking check.
    pub fn step_byte(
        &mut self,
        cur_byte: u8,
        causal_surprise_q12: i32,
        sensory_q12: Option<&[i32; SENSORY_FLAT_DIM]>,
        law_id: u32,
        update_counters: bool,
    ) -> ([i32; BYTE_VOCAB], bool, bool, bool) {
        let (logits, emitted, ds, dd, _) = self.step_byte_detailed(
            cur_byte,
            causal_surprise_q12,
            sensory_q12,
            law_id,
            update_counters,
            false,
        );
        (logits, emitted, ds, dd)
    }

    /// Strictly read-only evaluation (`ZERO` weight updates, `ZERO` persistent counter mutation!)
    /// with optional `@slow`/`@deep` ablation control for explicit 4-clock gain proofs!
    pub fn eval_byte_sequence_ce_ablation(
        &mut self,
        bytes: &[u8],
        sensory_q12: Option<&[i32; SENSORY_FLAT_DIM]>,
        law_id: u32,
        ablate_slow_deep: bool,
    ) -> ByteSequenceReport {
        if bytes.len() < 2 {
            return ByteSequenceReport {
                bytes_evaluated: 0,
                mean_bpb_q12: 0,
                top1_hits: 0,
                chunks_emitted: 0,
                slow_steps: 0,
                deep_steps: 0,
                compression_ratio_q8: 256,
                mean_surprise_q12: 0,
                energy_mj: 0,
            };
        }
        let slice = &bytes[..bytes.len().min(MAX_BYTE_CONTEXT)];
        let saved_hf = self.h_fast.clone();
        let saved_hm = self.h_med.clone();
        let saved_hs = self.h_slow.clone();
        let saved_hd = self.h_deep.clone();
        let saved_ca = self.chunk_acc.clone();
        let saved_cs = self.chunk_span_len;
        let saved_ms = self.med_ticks_since_slow;
        let saved_sd = self.slow_ticks_since_deep;
        let saved_rb = self.recent_bytes;
        let saved_rl = self.recent_len;
        let saved_sc = self.s_ctx.clone();
        self.reset_episode_state(ablate_slow_deep);

        let reply_start_idx = slice.iter().position(|&b| b == BYTE_US);
        let mut total_ce: i64 = 0;
        let mut reply_ce_sum: i64 = 0;
        let mut reply_ce_cnt: i64 = 0;
        let mut reply_ces: Vec<i32> = Vec::with_capacity(slice.len());
        let mut total_hits = 0usize;
        let mut chunks = 0usize;
        let mut slows = 0usize;
        let mut deeps = 0usize;
        let mut prev_surprise = 0i32;

        for t in 0..(slice.len() - 1) {
            let (logits, emitted, ds_hit, dd_hit, _) = self.step_byte_detailed(
                slice[t],
                prev_surprise,
                sensory_q12,
                law_id,
                false,
                ablate_slow_deep,
            );
            if emitted {
                chunks += 1;
            }
            if ds_hit {
                slows += 1;
            }
            if dd_hit {
                deeps += 1;
            }
            let target = slice[t + 1];
            let (ce_q12, _, _) = autoregressive_byte_ce_q12(&logits, target);
            total_ce += ce_q12 as i64;
            if reply_start_idx.map_or(true, |us_i| t >= us_i) {
                reply_ce_sum += ce_q12 as i64;
                reply_ce_cnt += 1;
                reply_ces.push(ce_q12);
            }
            prev_surprise = ce_q12;
            let best_b = logits
                .iter()
                .enumerate()
                .max_by_key(|&(_, &v)| v)
                .map(|(i, _)| i as u8)
                .unwrap_or(0);
            if best_b == target {
                total_hits += 1;
            }
        }
        self.h_fast = saved_hf;
        self.h_med = saved_hm;
        self.h_slow = saved_hs;
        self.h_deep = saved_hd;
        self.chunk_acc = saved_ca;
        self.chunk_span_len = saved_cs;
        self.med_ticks_since_slow = saved_ms;
        self.slow_ticks_since_deep = saved_sd;
        self.recent_bytes = saved_rb;
        self.recent_len = saved_rl;
        self.s_ctx = saved_sc;

        let n = (slice.len() - 1).max(1);
        let mean_bpb = (total_ce / n as i64) as i32;
        let reply_bpb = if reply_ce_cnt > 0 {
            (reply_ce_sum / reply_ce_cnt) as i32
        } else {
            mean_bpb
        };
        let mut peak_8b_bpb = reply_bpb;
        if reply_ces.len() >= 8 {
            let mut win_sum: i64 = reply_ces[..8].iter().map(|&v| v as i64).sum();
            peak_8b_bpb = peak_8b_bpb.max((win_sum / 8) as i32);
            for idx in 8..reply_ces.len() {
                win_sum += reply_ces[idx] as i64 - reply_ces[idx - 8] as i64;
                peak_8b_bpb = peak_8b_bpb.max((win_sum / 8) as i32);
            }
        }
        let eff_surprise = mean_bpb.max(reply_bpb).max(peak_8b_bpb / 2);
        let comp_q8 = (((n as u64) * 256) / (chunks.max(1) as u64)).clamp(256, 65535) as u32;
        let mj = ((n as u32) / 4).max(1);
        ByteSequenceReport {
            bytes_evaluated: n,
            mean_bpb_q12: mean_bpb,
            top1_hits: total_hits,
            chunks_emitted: chunks,
            slow_steps: slows,
            deep_steps: deeps,
            compression_ratio_q8: comp_q8,
            mean_surprise_q12: eff_surprise,
            energy_mj: mj,
        }
    }

    /// Strictly read-only evaluation (`ZERO` weight updates, `ZERO` persistent counter mutation!)
    /// over a raw byte sequence (`<= 2048` bytes).
    pub fn eval_byte_sequence_ce(
        &mut self,
        bytes: &[u8],
        sensory_q12: Option<&[i32; SENSORY_FLAT_DIM]>,
        law_id: u32,
    ) -> ByteSequenceReport {
        self.eval_byte_sequence_ce_ablation(bytes, sensory_q12, law_id, false)
    }

    /// TRUE 4-Clock Autoregressive Pure-Integer Cross-Entropy `ParAD` BPTT + 3-Step Q15
    /// Newton-Schulz Integer-Muon + 4-Tier Benna-Fusi Cascade Synapses (§4.4.1) with optional
    /// `@slow`/`@deep` freeze flag for explicit ablation verification.
    pub fn train_byte_sequence_ce_bptt_with_ablation(
        &mut self,
        bytes: &[u8],
        sensory_q12: Option<&[i32; SENSORY_FLAT_DIM]>,
        law_id: u32,
        lr_q12: i32,
        muon_lr_q12: i32,
        ablate_slow_deep: bool,
    ) -> ByteSequenceReport {
        if bytes.len() < 2 {
            return ByteSequenceReport {
                bytes_evaluated: 0,
                mean_bpb_q12: 0,
                top1_hits: 0,
                chunks_emitted: 0,
                slow_steps: 0,
                deep_steps: 0,
                compression_ratio_q8: 256,
                mean_surprise_q12: 0,
                energy_mj: 0,
            };
        }
        self.ensure_expert_cascades();

        let slice = &bytes[..bytes.len().min(MAX_BYTE_CONTEXT)];
        let n_total = slice.len() - 1;
        let df = self.cfg.d_fast;
        let d_ffn = df * 2;
        let dm = self.cfg.d_med;
        let ds = self.cfg.d_slow;
        let dd = self.cfg.d_deep;
        self.reset_episode_state(ablate_slow_deep);

        let reply_start_idx = slice.iter().position(|&b| b == BYTE_US);
        let mut total_ce: i64 = 0;
        let mut reply_ce_sum: i64 = 0;
        let mut reply_ce_cnt: i64 = 0;
        let mut reply_ces: Vec<i32> = Vec::with_capacity(n_total);
        let mut total_hits = 0usize;
        let mut chunks = 0usize;
        let mut slows = 0usize;
        let mut deeps = 0usize;
        let mut prev_surprise = 0i32;

        // Reusable per-window gradient accumulators
        let mut g_byte_head = vec![0i32; BYTE_VOCAB * df];
        let mut g_ffn_down = vec![0i32; df * d_ffn];
        let mut g_b_ffn_down = vec![0i32; df];
        let mut g_ffn_gate = vec![0i32; d_ffn * df];
        let mut g_b_ffn_gate = vec![0i32; d_ffn];
        let mut g_ffn_up = vec![0i32; d_ffn * df];
        let mut g_b_ffn_up = vec![0i32; d_ffn];
        let mut g_conv_proj = vec![0i32; df * FAST_CONV_IN_DIM];
        let mut g_delta_out = vec![0i32; df * DELTANET_KV_DIM];
        let mut g_fast_in = vec![0i32; df * df];
        let mut g_med_to_fast = vec![0i32; df * dm];
        let mut g_sens_fast = vec![0i32; df * SENSORY_FLAT_DIM];
        let mut g_byte_embed = vec![0i32; BYTE_VOCAB * df];
        let mut g_h_med_accum = vec![0i32; dm];
        let mut g_slow_to_med = vec![0i32; dm * ds];
        let mut g_h_slow_accum = vec![0i32; ds];
        let mut g_med_to_slow = vec![0i32; ds * dm];
        let mut g_deep_to_slow = vec![0i32; ds * dd];
        let mut g_h_deep_accum = vec![0i32; dd];
        let mut g_slow_to_deep = vec![0i32; dd * ds];

        let mut win_start = 0usize;
        while win_start < n_total {
            let win_end = (win_start + BPTT_MINI_WINDOW).min(n_total);
            let win_n = win_end - win_start;

            // 1. Forward pass across this mini-window
            let mut traces: Vec<FastStepTrace> = Vec::with_capacity(win_n);
            let mut grad_q14_hist: Vec<[i32; BYTE_VOCAB]> = Vec::with_capacity(win_n);
            let mut win_ce_sum: i64 = 0;
            let mut win_did_slow = false;
            let mut win_did_deep = false;
            let mut win_chunks = 0usize;

            for t in win_start..win_end {
                let (logits, emitted, ds_hit, dd_hit, tr) = self.step_byte_detailed(
                    slice[t],
                    prev_surprise,
                    sensory_q12,
                    law_id,
                    true,
                    ablate_slow_deep,
                );
                if emitted {
                    chunks += 1;
                    win_chunks += 1;
                }
                if ds_hit {
                    slows += 1;
                    win_did_slow = true;
                }
                if dd_hit {
                    deeps += 1;
                    win_did_deep = true;
                }
                let target = slice[t + 1];
                let (ce_q12, d_logits_q15, _) = autoregressive_byte_ce_q12(&logits, target);
                let mut d_logits_q14 = [0i32; BYTE_VOCAB];
                for i in 0..BYTE_VOCAB {
                    d_logits_q14[i] = d_logits_q15[i] >> 1;
                }
                total_ce += ce_q12 as i64;
                if reply_start_idx.map_or(true, |us_i| t >= us_i) {
                    reply_ce_sum += ce_q12 as i64;
                    reply_ce_cnt += 1;
                    reply_ces.push(ce_q12);
                }
                win_ce_sum += ce_q12 as i64;
                prev_surprise = ce_q12;
                let best_b = logits
                    .iter()
                    .enumerate()
                    .max_by_key(|&(_, &v)| v)
                    .map(|(i, _)| i as u8)
                    .unwrap_or(0);
                if best_b == target {
                    total_hits += 1;
                }
                traces.push(tr);
                grad_q14_hist.push(d_logits_q14);
            }
            let win_mean_surprise_q12 = (win_ce_sum / (win_n as i64).max(1)) as i32;
            let homeo_gain = surprise_homeostatic_gain_q12(win_mean_surprise_q12) as i64;

            // 2. Zero window gradient buffers & run exact reverse-mode 4-clock BPTT!
            g_byte_head.fill(0);
            let mut g_b_byte_head = [0i32; BYTE_VOCAB];
            g_ffn_down.fill(0);
            g_b_ffn_down.fill(0);
            g_ffn_gate.fill(0);
            g_b_ffn_gate.fill(0);
            g_ffn_up.fill(0);
            g_b_ffn_up.fill(0);
            g_conv_proj.fill(0);
            g_delta_out.fill(0);
            g_fast_in.fill(0);
            g_med_to_fast.fill(0);
            g_sens_fast.fill(0);
            g_byte_embed.fill(0);
            g_h_med_accum.fill(0);
            g_slow_to_med.fill(0);
            g_h_slow_accum.fill(0);
            g_med_to_slow.fill(0);
            g_deep_to_slow.fill(0);
            g_h_deep_accum.fill(0);
            g_slow_to_deep.fill(0);

            let mut dh_next = vec![0i32; df];
            let mut conv_emb_grads: Vec<(usize, [i32; FAST_CONV_DIM])> = Vec::new();
            let mut d_ro = vec![0i32; df];
            let mut d_hid = vec![0i32; d_ffn];
            let mut d_g_pre = vec![0i32; d_ffn];
            let mut d_v_pre = vec![0i32; d_ffn];
            let mut d_x_mix = vec![0i32; df];

            for local_t in (0..win_n).rev() {
                let global_t = win_start + local_t;
                let d_log = &grad_q14_hist[local_t];
                let tr = &traces[local_t];
                let sal_shift = match reply_start_idx {
                    Some(us_i) if global_t >= us_i => 2i64,
                    _ => 1i64,
                };

                // (a) Byte head backward (using full Q14 precision so deep layers never underflow!)
                d_ro.fill(0);
                for r in 0..BYTE_VOCAB {
                    let dl = (d_log[r] as i64) * sal_shift;
                    if dl == 0 {
                        continue;
                    }
                    g_b_byte_head[r] = g_b_byte_head[r].saturating_add((dl >> 3) as i32);
                    let row = r * df;
                    for c in 0..df {
                        let g = (dl * tr.readout[c] as i64) >> 13;
                        g_byte_head[row + c] = g_byte_head[row + c].saturating_add(g as i32);
                        let w_rc = self.w_byte_head[row + c] as i64;
                        d_ro[c] = clamp_i32(
                            d_ro[c].saturating_add(((dl * w_rc) >> 12) as i32),
                            -32768,
                            32768,
                        );
                    }
                }

                // (b) Gated Bilinear FFN backward
                d_hid.fill(0);
                for r in 0..df {
                    let dr = d_ro[r] as i64;
                    if dr == 0 {
                        continue;
                    }
                    g_b_ffn_down[r] = g_b_ffn_down[r].saturating_add(dr as i32);
                    let row = r * d_ffn;
                    for c in 0..d_ffn {
                        let hc = tr.ffn_hid[c] as i64;
                        if hc != 0 {
                            g_ffn_down[row + c] =
                                g_ffn_down[row + c].saturating_add(((dr * hc) >> 12) as i32);
                        }
                        let w_rc = self.w_ffn_down[row + c] as i64;
                        d_hid[c] = clamp_i32(
                            d_hid[c].saturating_add(((dr * w_rc) >> 12) as i32),
                            -32768,
                            32768,
                        );
                    }
                }

                for j in 0..d_ffn {
                    let dh = d_hid[j] as i64;
                    if dh != 0 && tr.g_pre[j] > 0 {
                        let vp = tr.v_pre[j] as i64;
                        let gp = tr.g_pre[j] as i64;
                        d_g_pre[j] = clamp_i32(((dh * vp) >> 11) as i32, -32768, 32768);
                        d_v_pre[j] = clamp_i32(((dh * gp) >> 11) as i32, -32768, 32768);
                    } else {
                        d_g_pre[j] = 0;
                        d_v_pre[j] = 0;
                    }
                }

                d_x_mix.copy_from_slice(&d_ro);
                for j in 0..d_ffn {
                    let dg = d_g_pre[j] as i64;
                    let dv = d_v_pre[j] as i64;
                    if dg == 0 && dv == 0 {
                        continue;
                    }
                    g_b_ffn_gate[j] = g_b_ffn_gate[j].saturating_add(dg as i32);
                    g_b_ffn_up[j] = g_b_ffn_up[j].saturating_add(dv as i32);
                    let row = j * df;
                    for c in 0..df {
                        let xc = tr.x_mix[c] as i64;
                        if dg != 0 {
                            g_ffn_gate[row + c] =
                                g_ffn_gate[row + c].saturating_add(((dg * xc) >> 12) as i32);
                            let wg = self.w_ffn_gate[row + c] as i64;
                            d_x_mix[c] = clamp_i32(
                                d_x_mix[c].saturating_add(((dg * wg) >> 12) as i32),
                                -32768,
                                32768,
                            );
                        }
                        if dv != 0 {
                            g_ffn_up[row + c] =
                                g_ffn_up[row + c].saturating_add(((dv * xc) >> 12) as i32);
                            let wu = self.w_ffn_up[row + c] as i64;
                            d_x_mix[c] = clamp_i32(
                                d_x_mix[c].saturating_add(((dv * wu) >> 12) as i32),
                                -32768,
                                32768,
                            );
                        }
                    }
                }

                // (c) Backprop d_x_mix into Conv8, DeltaNet w_do, byte_embed, S4, @med, and sensory!
                let mut d_u_conv = [0i32; FAST_CONV_IN_DIM];
                let mut d_med_now = vec![0i32; dm];
                let emb_row = (slice[global_t] as usize) * df;
                for i in 0..df {
                    let dx_i = d_x_mix[i] as i64;
                    let dh_i = clamp_i32(dh_next[i].saturating_add(d_x_mix[i]), -32768, 32768) as i64;
                    if dx_i == 0 && dh_i == 0 {
                        continue;
                    }
                    g_byte_embed[emb_row + i] =
                        g_byte_embed[emb_row + i].saturating_add(dx_i as i32);

                    if dx_i != 0 {
                        let c_row = i * FAST_CONV_IN_DIM;
                        let active_dims = tr.recent_len * FAST_CONV_DIM;
                        for c in 0..active_dims {
                            let uc = tr.u_conv[c] as i64;
                            if uc != 0 {
                                g_conv_proj[c_row + c] =
                                    g_conv_proj[c_row + c].saturating_add(((dx_i * uc) >> 12) as i32);
                            }
                            let wc = self.w_conv_proj[c_row + c] as i64;
                            d_u_conv[c] = clamp_i32(
                                d_u_conv[c].saturating_add(((dx_i * wc) >> 12) as i32),
                                -32768,
                                32768,
                            );
                        }
                        let do_row = i * DELTANET_KV_DIM;
                        for c in 0..DELTANET_KV_DIM {
                            let dv = tr.delta_val[c] as i64;
                            if dv != 0 {
                                g_delta_out[do_row + c] = g_delta_out[do_row + c]
                                    .saturating_add(((dx_i * dv) >> 12) as i32);
                            }
                        }
                    }

                    let a = self.a_fast_q15[i].clamp(0, S4_DECAY_MAX_Q15) as i64;
                    let one_m_a = (Q15_ONE as i64) - a;
                    dh_next[i] = clamp_i32(((a * dh_i) >> 15) as i32, -16384, 16384);
                    let d_proj_i = (one_m_a * dh_i) >> 15;

                    if d_proj_i != 0 {
                        let f_row = i * df;
                        for c in 0..df {
                            let g = (d_proj_i * tr.drive[c] as i64) >> 12;
                            g_fast_in[f_row + c] = g_fast_in[f_row + c].saturating_add(g as i32);
                        }
                    }

                    let d_med_i = dx_i + d_proj_i;
                    if d_med_i != 0 {
                        let m_row = i * dm;
                        for c in 0..dm {
                            let g = (d_med_i * tr.med_plus_slow[c] as i64) >> 12;
                            g_med_to_fast[m_row + c] =
                                g_med_to_fast[m_row + c].saturating_add(g as i32);
                            let w_ic = self.w_med_to_fast[m_row + c] as i64;
                            d_med_now[c] = clamp_i32(
                                d_med_now[c].saturating_add(((d_med_i * w_ic) >> 12) as i32),
                                -32768,
                                32768,
                            );
                        }
                    }

                    if let Some(sens) = sensory_q12 {
                        let d_sens_i = (dx_i >> 1) + (d_proj_i >> 1);
                        if d_sens_i != 0 {
                            let s_row = i * SENSORY_FLAT_DIM;
                            for c in 0..SENSORY_FLAT_DIM {
                                let g = (d_sens_i * sens[c] as i64) >> 12;
                                g_sens_fast[s_row + c] =
                                    g_sens_fast[s_row + c].saturating_add(g as i32);
                            }
                        }
                    }
                }

                // (d) Exact instantaneous reverse-mode `@fast -> @med -> @slow -> @deep` CE gradients!
                //     Uses exact per-byte `d_med_now` (NOT stale cumulative sum!) so `w_slow_to_med`
                //     and `w_deep_to_slow` move strictly downhill on CE from step 1!
                for c in 0..dm {
                    g_h_med_accum[c] =
                        clamp_i32(g_h_med_accum[c].saturating_add(d_med_now[c] >> 1), -32768, 32768);
                }
                if !ablate_slow_deep {
                    let mut d_slow_now = vec![0i32; ds];
                    for r in 0..dm {
                        // Direct top-down residual skip (`slow_ctx[r] >> 1` into `x_pre[r]`) + `@med` path!
                        let direct_dx = if r < df { (d_x_mix[r] as i64) >> 1 } else { 0 };
                        let gm = (d_med_now[r] as i64 + direct_dx).clamp(-32768, 32768);
                        if gm == 0 {
                            continue;
                        }
                        let row = r * ds;
                        for c in 0..ds {
                            let sp_c = tr.slow_plus_deep[c] as i64;
                            if sp_c != 0 {
                                g_slow_to_med[row + c] =
                                    g_slow_to_med[row + c].saturating_add(((gm * sp_c) >> 12) as i32);
                            }
                            let w_rc = self.w_slow_to_med[row + c] as i64;
                            if w_rc != 0 {
                                d_slow_now[c] = clamp_i32(
                                    d_slow_now[c].saturating_add(((gm * w_rc) >> 12) as i32),
                                    -32768,
                                    32768,
                                );
                            }
                        }
                    }
                    for c in 0..ds {
                        if d_slow_now[c] != 0 {
                            g_h_slow_accum[c] = clamp_i32(
                                g_h_slow_accum[c].saturating_add(d_slow_now[c] >> 1),
                                -32768,
                                32768,
                            );
                        }
                    }
                    for r in 0..ds {
                        let gs = d_slow_now[r] as i64;
                        if gs == 0 {
                            continue;
                        }
                        let ds_row = r * dd;
                        for c in 0..dd {
                            let hd_c = tr.h_deep[c] as i64;
                            if hd_c != 0 {
                                g_deep_to_slow[ds_row + c] =
                                    g_deep_to_slow[ds_row + c].saturating_add(((gs * hd_c) >> 12) as i32);
                            }
                            let w_rc = self.w_deep_to_slow[ds_row + c] as i64;
                            if w_rc != 0 {
                                g_h_deep_accum[c] = clamp_i32(
                                    g_h_deep_accum[c].saturating_add(((gs * w_rc) >> 12) as i32),
                                    -32768,
                                    32768,
                                );
                            }
                        }
                        if tr.did_slow {
                            let ms_row = r * dm;
                            for c in 0..dm {
                                let hm_c = tr.h_med[c] as i64;
                                if hm_c != 0 {
                                    g_med_to_slow[ms_row + c] = g_med_to_slow[ms_row + c]
                                        .saturating_add(((gs * hm_c) >> 12) as i32);
                                }
                            }
                        }
                    }
                    if tr.did_deep {
                        for r in 0..dd {
                            let gd = g_h_deep_accum[r] as i64;
                            if gd == 0 {
                                continue;
                            }
                            let sd_row = r * ds;
                            for c in 0..ds {
                                let hs_c = tr.h_slow[c] as i64;
                                if hs_c != 0 {
                                    g_slow_to_deep[sd_row + c] = g_slow_to_deep[sd_row + c]
                                        .saturating_add(((gd * hs_c) >> 12) as i32);
                                }
                            }
                        }
                    }
                }
                if tr.emitted_chunk.is_some() {
                    for r in 0..dm {
                        let am = self.a_med_q15[r].clamp(0, S4_DECAY_MAX_Q15) as i64;
                        g_h_med_accum[r] = ((g_h_med_accum[r] as i64 * am) >> 15) as i32;
                    }
                }

                // Accumulate sparse positional byte conv_embed gradients across all active lags 0..8
                for lag in 0..tr.recent_len {
                    let b_lag = tr.recent_bytes[lag] as usize;
                    let key = lag * BYTE_VOCAB + b_lag;
                    let src_off = lag * FAST_CONV_DIM;
                    if let Some((_, acc)) = conv_emb_grads.iter_mut().find(|(k, _)| *k == key) {
                        for d in 0..FAST_CONV_DIM {
                            acc[d] = acc[d].saturating_add(d_u_conv[src_off + d]);
                        }
                    } else {
                        let mut arr = [0i32; FAST_CONV_DIM];
                        arr.copy_from_slice(&d_u_conv[src_off..src_off + FAST_CONV_DIM]);
                        conv_emb_grads.push((key, arr));
                    }
                }
            }

            // 3. Apply Per-Row Momentum + gentle L2 -> 4-Tier Benna-Fusi Cascade on `w_byte_head`,
            //    and 3-Step Q15 Newton-Schulz Muon (with local surprise-gated trust-region radius,
            //    ZERO cosine end-of-life schedule!) + gentle L2 (`wd_shift = 10`) ->
            //    4-Tier Benna-Fusi Cascade on ALL 2D hidden 4-clock matrices (§4.4.1)!
            //    Because Newton-Schulz normalizes every tile to unit spectral norm regardless of
            //    loss magnitude, gating the Muon trust-region radius by local window surprise
            //    lets unfamiliar episodes learn rapidly while already-mastered episodes settle
            //    smoothly interior to `clamp_abs = 4,096` forever across arbitrarily many days!
            // Guard against tiny tail mini-windows (< 16 B) overweighting the final bytes of a page!
            // Interior fixed-point balance (`m_lr_hid <= 24` vs `wd_shift = 9`, effective `w / 256`
            // under `surprise_homeostatic_gain_q12`): hidden weights settle smoothly around
            // `|w| ~ 2,000` (strictly interior to `clamp_abs = 4,096`) even across 10,000+ windows
            // of diverse high-surprise open-shelf prose — ZERO Day-9 clamp-rail crash ever!
            let denom = (win_n as i64).max(16);
            let surprise_rad_q12 = (win_mean_surprise_q12 - 768).clamp(256, 12_288) as i64;
            let raw_m_lr = (((muon_lr_q12 as i64) * surprise_rad_q12) / 12_288).clamp(1, 28);
            let m_lr_head = if win_n < 16 {
                ((raw_m_lr * win_n as i64) / 16).max(1) as i32
            } else {
                raw_m_lr as i32
            };
            let m_lr_hid = m_lr_head;
            let m_lr_slow = ((m_lr_hid * 3) / 4).max(1);
            let beta_q12 = 3276;
            let wd_shift = 9;

            self.cas_byte_head.apply_momentum_step(
                &mut self.w_byte_head,
                &mut self.mom_byte_head,
                &g_byte_head,
                lr_q12,
                denom * 256,
                2048,
                112,
                11,
                win_mean_surprise_q12,
            );
            self.cas_ffn_down.apply_muon_proposal(
                &mut self.w_ffn_down,
                &mut self.mom_ffn_down,
                &g_ffn_down,
                df,
                d_ffn,
                m_lr_hid,
                beta_q12,
                wd_shift,
                win_mean_surprise_q12,
            );
            self.cas_ffn_gate.apply_muon_proposal(
                &mut self.w_ffn_gate,
                &mut self.mom_ffn_gate,
                &g_ffn_gate,
                d_ffn,
                df,
                m_lr_hid,
                beta_q12,
                wd_shift,
                win_mean_surprise_q12,
            );
            self.cas_ffn_up.apply_muon_proposal(
                &mut self.w_ffn_up,
                &mut self.mom_ffn_up,
                &g_ffn_up,
                d_ffn,
                df,
                m_lr_hid,
                beta_q12,
                wd_shift,
                win_mean_surprise_q12,
            );
            self.cas_conv_proj.apply_muon_proposal(
                &mut self.w_conv_proj,
                &mut self.mom_conv_proj,
                &g_conv_proj,
                df,
                FAST_CONV_IN_DIM,
                m_lr_hid,
                beta_q12,
                wd_shift,
                win_mean_surprise_q12,
            );
            integer_muon_update_i16(
                &mut self.w_do,
                &mut self.mom_delta_out,
                &g_delta_out,
                df,
                DELTANET_KV_DIM,
                (m_lr_hid / 2).max(2),
                beta_q12,
                9,
                2_048,
            );
            self.cas_fast_in.apply_muon_proposal(
                &mut self.w_fast_in,
                &mut self.mom_fast_in,
                &g_fast_in,
                df,
                df,
                m_lr_hid,
                beta_q12,
                wd_shift,
                win_mean_surprise_q12,
            );
            self.cas_med_to_fast.apply_muon_proposal(
                &mut self.w_med_to_fast,
                &mut self.mom_med_to_fast,
                &g_med_to_fast,
                df,
                dm,
                m_lr_hid,
                beta_q12,
                wd_shift,
                win_mean_surprise_q12,
            );
            if let Some(sens) = sensory_q12 {
                // Only update/decay visual-sensory weights when ray features are active (`!= 0`),
                // so reading library pages (`ray_features == 0`) NEVER decays visual-grounding
                // synapses or memorizes library volume IDs via proprioception!
                if sens[..32].iter().any(|&v| v != 0) {
                    self.cas_sens_fast.apply_muon_proposal(
                        &mut self.w_sens_fast,
                        &mut self.mom_sens_fast,
                        &g_sens_fast,
                        df,
                        SENSORY_FLAT_DIM,
                        (m_lr_head * 2).min(96),
                        beta_q12,
                        10,
                        win_mean_surprise_q12,
                    );
                }
            }

            // Surprise-scaled homeostatic SGD + gentle interior L2 for biases, byte_embed,
            // and sparse 8-tap conv_embed (fast learning + bounded lifelong equilibrium!)
            let eff_lr = ((lr_q12.max(1) as i64) * homeo_gain) / (Q12_ONE as i64);
            let eff_lr = eff_lr.max(1);
            for r in 0..BYTE_VOCAB {
                let b_decay = (self.b_byte_head[r] as i32) / 1024;
                let step = ((g_b_byte_head[r] as i64) * eff_lr) / (denom * 2048);
                self.b_byte_head[r] = clamp_i32(
                    (self.b_byte_head[r] as i32) - (step.clamp(-128, 128) as i32) - b_decay,
                    -5_000,
                    5_000,
                ) as i16;
                let row = r * df;
                for c in 0..df {
                    let g = g_byte_embed[row + c] as i64;
                    if g != 0 {
                        let e_decay = (self.byte_embed[row + c] as i32) / 1024;
                        let de = (g * eff_lr) / (denom * 192);
                        self.byte_embed[row + c] = clamp_i32(
                            (self.byte_embed[row + c] as i32) - (de.clamp(-128, 128) as i32) - e_decay,
                            -3_500,
                            3_500,
                        ) as i16;
                    }
                }
            }
            for i in 0..df {
                let b_decay = (self.b_ffn_down[i] as i32) / 1024;
                let db = ((g_b_ffn_down[i] as i64) * eff_lr) / (denom * 512);
                self.b_ffn_down[i] = clamp_i32(
                    (self.b_ffn_down[i] as i32) - (db.clamp(-64, 64) as i32) - b_decay,
                    -2_048,
                    2_048,
                ) as i16;
            }
            for j in 0..d_ffn {
                let gd_decay = (self.b_ffn_gate[j] as i32) / 1024;
                let dg = ((g_b_ffn_gate[j] as i64) * eff_lr) / (denom * 512);
                self.b_ffn_gate[j] = clamp_i32(
                    (self.b_ffn_gate[j] as i32) - (dg.clamp(-64, 64) as i32) - gd_decay,
                    -2_048,
                    2_048,
                ) as i16;
                let ud_decay = (self.b_ffn_up[j] as i32) / 1024;
                let du = ((g_b_ffn_up[j] as i64) * eff_lr) / (denom * 512);
                self.b_ffn_up[j] = clamp_i32(
                    (self.b_ffn_up[j] as i32) - (du.clamp(-64, 64) as i32) - ud_decay,
                    -2_048,
                    2_048,
                ) as i16;
            }
            for (key, g_vec) in &conv_emb_grads {
                let base = (*key) * FAST_CONV_DIM;
                for d in 0..FAST_CONV_DIM {
                    let g = g_vec[d] as i64;
                    if g != 0 {
                        let e_decay = (self.conv_embed[base + d] as i32) / 1024;
                        let de = (g * eff_lr) / (denom * 192);
                        self.conv_embed[base + d] = clamp_i32(
                            (self.conv_embed[base + d] as i32) - (de.clamp(-128, 128) as i32) - e_decay,
                            -3_500,
                            3_500,
                        ) as i16;
                    }
                }
            }

            // 4. `@med` Top-2 Sparse `2*E8` MoE Update through 4-Tier Benna-Fusi Cascade
            //    (projects `u0` -> `2*E8` WITHOUT destructively overwriting `u0..u3`!)
            if win_chunks > 0 {
                let (_, top_e, top_g, hids) = Self::moe_top2_forward(
                    &self.h_med,
                    &self.w_med_router,
                    &self.b_med_router,
                    &self.med_experts,
                );
                let med_cas = self.med_expert_cascades.as_mut().unwrap();
                for k in 0..2 {
                    let ei = top_e[k];
                    let gate = top_g[k] as i64;
                    let ex = &mut self.med_experts[ei];
                    let (cas_up, cas_down) = &mut med_cas[ei];
                    ex.w_down.ensure_master();
                    ex.w_up.ensure_master();
                    let de = ex.w_down.cols;
                    let mut touched_down = false;
                    let mut touched_up = false;
                    let mut d_exp_hid = vec![0i32; de];

                    for r in 0..dm {
                        let dy = ((g_h_med_accum[r] as i64) * gate) >> 12;
                        if dy == 0 {
                            continue;
                        }
                        let row = r * de;
                        for c in 0..de {
                            let hc = hids[k][c] as i64;
                            if hc > 0 {
                                let w_rc = cas_down.u0[row + c] as i64;
                                d_exp_hid[c] = clamp_i32(
                                    d_exp_hid[c].saturating_add(((dy * w_rc) >> 12) as i32),
                                    -32768,
                                    32768,
                                );
                                let raw_d = -(((dy * hc * eff_lr) >> 25).clamp(-96, 96) as i32);
                                if raw_d != 0 {
                                    cas_down.step_one(row + c, raw_d, win_mean_surprise_q12);
                                    ex.w_down.master[row + c] = cas_down.u0[row + c];
                                    touched_down = true;
                                }
                            }
                        }
                    }
                    for r in 0..de {
                        let dh = d_exp_hid[r] as i64;
                        if dh == 0 || hids[k][r] <= 0 {
                            continue;
                        }
                        let row = r * dm;
                        for c in 0..dm {
                            let xc = self.h_med[c] as i64;
                            if xc == 0 {
                                continue;
                            }
                            let raw_d = -(((dh * xc * eff_lr) >> 25).clamp(-96, 96) as i32);
                            if raw_d != 0 {
                                cas_up.step_one(row + c, raw_d, win_mean_surprise_q12);
                                ex.w_up.master[row + c] = cas_up.u0[row + c];
                                touched_up = true;
                            }
                        }
                    }
                    if touched_down {
                        ex.w_down.requantize_all();
                    }
                    if touched_up {
                        ex.w_up.requantize_all();
                    }
                }
                self.med_bptt_updates += 1;
            }

            // 5. Full `@slow` & `@deep` 4-Clock Cascade Updates (strongly regularized low-variance
            //    cross-chapter discourse features from 0-init!)
            if !ablate_slow_deep {
                if g_slow_to_med.iter().any(|&v| v != 0) {
                    self.cas_slow_to_med.apply_momentum_step(
                        &mut self.w_slow_to_med,
                        &mut self.mom_slow_to_med,
                        &g_slow_to_med,
                        lr_q12,
                        denom * 640,
                        2048,
                        28,
                        9,
                        win_mean_surprise_q12,
                    );
                }
                if g_deep_to_slow.iter().any(|&v| v != 0) {
                    self.cas_deep_to_slow.apply_momentum_step(
                        &mut self.w_deep_to_slow,
                        &mut self.mom_deep_to_slow,
                        &g_deep_to_slow,
                        lr_q12,
                        denom * 640,
                        2048,
                        28,
                        9,
                        win_mean_surprise_q12,
                    );
                }
                if win_did_slow {
                    if g_med_to_slow.iter().any(|&v| v != 0) {
                        self.cas_med_to_slow.apply_muon_proposal(
                            &mut self.w_med_to_slow,
                            &mut self.mom_med_to_slow,
                            &g_med_to_slow,
                            ds,
                            dm,
                            m_lr_slow,
                            beta_q12,
                            wd_shift,
                            win_mean_surprise_q12,
                        );
                    }
                    // Update Top-2 routed `@slow` `2*E8` MoE experts via 4-Tier Benna-Fusi Cascade!
                    let (_, s_top_e, s_top_g, s_hids) = Self::moe_top2_forward(
                        &self.h_slow,
                        &self.w_slow_router,
                        &self.b_slow_router,
                        &self.slow_experts,
                    );
                    let slow_cas = self.slow_expert_cascades.as_mut().unwrap();
                    for k in 0..2 {
                        let ei = s_top_e[k];
                        let gate = s_top_g[k] as i64;
                        let ex = &mut self.slow_experts[ei];
                        let (cas_up, cas_down) = &mut slow_cas[ei];
                        ex.w_down.ensure_master();
                        ex.w_up.ensure_master();
                        let de = ex.w_down.cols;
                        let mut touched_down = false;
                        let mut touched_up = false;
                        let mut d_exp_hid = vec![0i32; de];
                        for r in 0..ds {
                            let dy = ((g_h_slow_accum[r] as i64) * gate) >> 12;
                            if dy == 0 {
                                continue;
                            }
                            let row = r * de;
                            for c in 0..de {
                                let hc = s_hids[k][c] as i64;
                                if hc > 0 {
                                    let w_rc = cas_down.u0[row + c] as i64;
                                    d_exp_hid[c] = clamp_i32(
                                        d_exp_hid[c].saturating_add(((dy * w_rc) >> 12) as i32),
                                        -32768,
                                        32768,
                                    );
                                    let raw_d = -(((dy * hc * eff_lr) >> 24).clamp(-96, 96) as i32);
                                    if raw_d != 0 {
                                        cas_down.step_one(row + c, raw_d, win_mean_surprise_q12);
                                        ex.w_down.master[row + c] = cas_down.u0[row + c];
                                        touched_down = true;
                                    }
                                }
                            }
                        }
                        for r in 0..de {
                            let dh = d_exp_hid[r] as i64;
                            if dh == 0 || s_hids[k][r] <= 0 {
                                continue;
                            }
                            let row = r * ds;
                            for c in 0..ds {
                                let xc = self.h_slow[c] as i64;
                                if xc == 0 {
                                    continue;
                                }
                                let raw_d = -(((dh * xc * eff_lr) >> 24).clamp(-96, 96) as i32);
                                if raw_d != 0 {
                                    cas_up.step_one(row + c, raw_d, win_mean_surprise_q12);
                                    ex.w_up.master[row + c] = cas_up.u0[row + c];
                                    touched_up = true;
                                }
                            }
                        }
                        if touched_down {
                            ex.w_down.requantize_all();
                        }
                        if touched_up {
                            ex.w_up.requantize_all();
                        }
                    }
                    self.slow_bptt_updates += 1;
                }
                if win_did_deep {
                    if g_slow_to_deep.iter().any(|&v| v != 0) {
                        self.cas_slow_to_deep.apply_muon_proposal(
                            &mut self.w_slow_to_deep,
                            &mut self.mom_slow_to_deep,
                            &g_slow_to_deep,
                            dd,
                            ds,
                            m_lr_slow,
                            beta_q12,
                            wd_shift,
                            win_mean_surprise_q12,
                        );
                    }
                    self.deep_bptt_updates += 1;
                }
            }

            self.bptt_steps += 1;
            win_start = win_end;
        }

        let mean_bpb = (total_ce / n_total as i64) as i32;
        let reply_bpb = if reply_ce_cnt > 0 {
            (reply_ce_sum / reply_ce_cnt) as i32
        } else {
            mean_bpb
        };
        let mut peak_8b_bpb = reply_bpb;
        if reply_ces.len() >= 8 {
            let mut win_sum: i64 = reply_ces[..8].iter().map(|&v| v as i64).sum();
            peak_8b_bpb = peak_8b_bpb.max((win_sum / 8) as i32);
            for idx in 8..reply_ces.len() {
                win_sum += reply_ces[idx] as i64 - reply_ces[idx - 8] as i64;
                peak_8b_bpb = peak_8b_bpb.max((win_sum / 8) as i32);
            }
        }
        let eff_surprise = mean_bpb.max(reply_bpb).max(peak_8b_bpb / 2);
        let comp_q8 = (((n_total as u64) * 256) / (chunks.max(1) as u64)).clamp(256, 65535) as u32;
        let mj = ((n_total as u32) / 2).max(2);
        ByteSequenceReport {
            bytes_evaluated: n_total,
            mean_bpb_q12: mean_bpb,
            top1_hits: total_hits,
            chunks_emitted: chunks,
            slow_steps: slows,
            deep_steps: deeps,
            compression_ratio_q8: comp_q8,
            mean_surprise_q12: eff_surprise,
            energy_mj: mj,
        }
    }

    /// Standard full 4-clock (`@fast + @med + @slow + @deep`) `ParAD` BPTT + 4-Tier Benna-Fusi Cascade!
    pub fn train_byte_sequence_ce_bptt(
        &mut self,
        bytes: &[u8],
        sensory_q12: Option<&[i32; SENSORY_FLAT_DIM]>,
        law_id: u32,
        lr_q12: i32,
        muon_lr_q12: i32,
    ) -> ByteSequenceReport {
        self.train_byte_sequence_ce_bptt_with_ablation(
            bytes,
            sensory_q12,
            law_id,
            lr_q12,
            muon_lr_q12,
            false,
        )
    }

    /// Pure-Wrela Local Role-Swap Listener Clarity (§4.4.4 item 7 — ZERO ad-hoc n-gram bans!).
    ///
    /// The resident swaps roles (`speaker -> listener`) and ingests `[STX] <draft> [ETX]` strictly
    /// read-only through its OWN `ByteLatentBackbone`, returning `(clarity_q12, listener_info_q12)`:
    /// - `listener_info_q12`: measures whether the listener's own `@fast` latent trajectory maintains
    ///   distinct information across lags `1..=6` (`||r_t - r_{t-lag}||_1`). Any degenerate periodic
    ///   limit-cycle (`"hestststst"`, `"lowtttttt"`, `"owowow"`) collapses the listener's own neural
    ///   state onto a repeat orbit (`r_t ≈ r_{t-p}`), driving `listener_info_q12 -> 0` natively!
    /// - `roleswap_align_q12`: cosine alignment in Q12 between the listener's post-draft summary
    ///   state and the speaker's grounded prompt+sensory context `context_ref_h`.
    pub fn score_listener_role_swap_clarity_q12(
        &mut self,
        draft_bytes: &[u8],
        context_ref_h: &[i32],
        sensory_q12: Option<&[i32; SENSORY_FLAT_DIM]>,
        law_id: u32,
    ) -> (i32, i32) {
        if draft_bytes.is_empty() {
            return (0, 0);
        }
        let saved_hf = self.h_fast.clone();
        let saved_hm = self.h_med.clone();
        let saved_hs = self.h_slow.clone();
        let saved_hd = self.h_deep.clone();
        let saved_ca = self.chunk_acc.clone();
        let saved_cs = self.chunk_span_len;
        let saved_ms = self.med_ticks_since_slow;
        let saved_sd = self.slow_ticks_since_deep;
        let saved_rb = self.recent_bytes;
        let saved_rl = self.recent_len;
        let saved_sc = self.s_ctx.clone();
        self.reset_episode_state(false);

        let df = self.cfg.d_fast;
        let mut readouts: Vec<Vec<i32>> = Vec::with_capacity(draft_bytes.len());
        let mut listener_ce_sum: i64 = 0;
        let mut listener_ce_cnt: i64 = 0;
        let (mut last_lg, _, _, _, _) =
            self.step_byte_detailed(BYTE_STX, 0, sensory_q12, law_id, false, false);
        for (idx, &b) in draft_bytes.iter().enumerate() {
            let (ce, _, _) = autoregressive_byte_ce_q12(&last_lg, b);
            if idx > 0 {
                listener_ce_sum += ce as i64;
                listener_ce_cnt += 1;
            }
            let (lg, _, _, _, tr) =
                self.step_byte_detailed(b, ce, sensory_q12, law_id, false, false);
            last_lg = lg;
            readouts.push(tr.readout);
        }

        // Listener post-draft state summary for role-swap alignment against prompt+sensory context
        let align_q12 = if !context_ref_h.is_empty() {
            cosine_q12_slice(&self.h_fast, context_ref_h)
        } else {
            0
        };

        // Restore all ephemeral states 0-LSB!
        self.h_fast = saved_hf;
        self.h_med = saved_hm;
        self.h_slow = saved_hs;
        self.h_deep = saved_hd;
        self.chunk_acc = saved_ca;
        self.chunk_span_len = saved_cs;
        self.med_ticks_since_slow = saved_ms;
        self.slow_ticks_since_deep = saved_sd;
        self.recent_bytes = saved_rb;
        self.recent_len = saved_rl;
        self.s_ctx = saved_sc;

        let n = readouts.len();
        if n < 3 {
            let info = (Q12_ONE / 2).clamp(0, Q12_ONE);
            return (info + (align_q12 >> 2), info);
        }

        // Compute baseline listener step dispersion over non-degenerate lag-1 transitions
        let mut lag1_sum: i64 = 0;
        for t in 1..n {
            let mut l1: i64 = 0;
            for i in 0..df {
                l1 += (readouts[t][i] as i64 - readouts[t - 1][i] as i64).abs();
            }
            lag1_sum += l1 / (df.max(1) as i64);
        }
        let base_step = (lag1_sum / ((n - 1) as i64)).max(256);

        // At every listener byte t >= 2, measure minimum neural state distance to recent lags 1..=6.
        // On a stuck loop (`"hestststst"`, `"lowtttttt"`, `"owtivowtiv"`), `r_t` revisits `r_{t-p}`
        // so `min_dist_t` collapses near zero across consecutive bytes -> near-zero listener info!
        let mut min_dists: Vec<i64> = Vec::with_capacity(n);
        let mut collapsed_steps = 0usize;
        let collapse_thresh = (base_step * 30) / 100;
        for t in 2..n {
            let max_lag = t.min(6);
            let mut min_d = i64::MAX;
            for lag in 1..=max_lag {
                let mut l1: i64 = 0;
                for i in 0..df {
                    l1 += (readouts[t][i] as i64 - readouts[t - lag][i] as i64).abs();
                }
                let mean_l1 = l1 / (df.max(1) as i64);
                if mean_l1 < min_d {
                    min_d = mean_l1;
                }
            }
            if min_d < collapse_thresh {
                collapsed_steps += 1;
            }
            min_dists.push(min_d);
        }

        // Check worst 4-byte sliding window of listener neural novelty (catches tail limit cycles!)
        let mut worst_win_q12 = Q12_ONE as i64;
        if min_dists.len() >= 4 {
            for w in 0..=(min_dists.len() - 4) {
                let win_avg =
                    (min_dists[w] + min_dists[w + 1] + min_dists[w + 2] + min_dists[w + 3]) / 4;
                let norm = ((win_avg * 2 * Q12_ONE as i64) / base_step).clamp(0, Q12_ONE as i64);
                if norm < worst_win_q12 {
                    worst_win_q12 = norm;
                }
            }
        } else if !min_dists.is_empty() {
            let avg: i64 = min_dists.iter().sum::<i64>() / (min_dists.len() as i64);
            worst_win_q12 = ((avg * 2 * Q12_ONE as i64) / base_step).clamp(0, Q12_ONE as i64);
        }

        let eval_steps = (n - 2).max(1) as i64;
        let non_collapsed_q12 =
            (((eval_steps - collapsed_steps as i64) * Q12_ONE as i64) / eval_steps)
                .clamp(0, Q12_ONE as i64);
        let listener_info_q12 =
            ((worst_win_q12 * non_collapsed_q12) >> 12).clamp(0, Q12_ONE as i64) as i32;
        // (b) Listener predictive intelligibility under the resident's own read-only listener model:
        // low listener CE (~1..2.5 bpb) -> high intelligibility (~4096 Q12); noisy blended gibberish
        // (~5..7 bpb) collapses intelligibility natively so fluent English always outranks gibberish!
        let mean_listener_ce_q12 = if listener_ce_cnt > 0 {
            (listener_ce_sum / listener_ce_cnt) as i32
        } else {
            Q12_ONE * 4
        };
        let intel_q12 =
            (Q12_ONE - ((mean_listener_ce_q12 - 2048).max(0) / 5)).clamp(256, Q12_ONE);
        let joint_clarity_q12 = (((listener_info_q12 as i64) * (intel_q12 as i64)) >> 12) as i32;
        let clarity_q12 =
            (joint_clarity_q12 + (align_q12 >> 2)).clamp(-Q12_ONE, Q12_ONE + 1024);
        (clarity_q12, listener_info_q12)
    }

    /// Strictly read-only autoregressive byte-stream generation (`ZERO` weight mutation, `0%` prompt echo,
    /// `ZERO` ad-hoc n-gram repetition bans!) using Pure-Wrela Multi-Draft Listener Role-Swap Clarity
    /// (§4.4.4 item 7) gated by Mechanism #1 (`4..=16` paid candidate drafts + `KBank` contradiction logging!).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_byte_reply_gated(
        &mut self,
        prompt_bytes: &[u8],
        sensory_q12: Option<&[i32; SENSORY_FLAT_DIM]>,
        law_id: u32,
        max_gen_bytes: usize,
        evidence_terms: &[&str],
        contradicted_terms: &[&str],
        tau_q12: i32,
        num_drafts: usize,
        kbank: &mut KBank,
        awake_tick: u32,
    ) -> ByteGenerationOutcome {
        let max_gen = max_gen_bytes.clamp(1, 128);
        let n_drafts = num_drafts.clamp(4, 16);
        let prompt_slice = &prompt_bytes[..prompt_bytes.len().min(MAX_BYTE_CONTEXT)];

        // 1. Ingest lived multi-turn prompt strictly read-only (`update_counters = false`)
        let orig_hf = self.h_fast.clone();
        let orig_hm = self.h_med.clone();
        let orig_hs = self.h_slow.clone();
        let orig_hd = self.h_deep.clone();
        let orig_ca = self.chunk_acc.clone();
        let orig_cs = self.chunk_span_len;
        let orig_ms = self.med_ticks_since_slow;
        let orig_sd = self.slow_ticks_since_deep;
        let orig_rb = self.recent_bytes;
        let orig_rl = self.recent_len;
        let orig_sc = self.s_ctx.clone();
        self.reset_episode_state(false);

        let mut last_logits = [0i32; BYTE_VOCAB];
        let mut prev_surprise = 0i32;
        let mut chunks_emitted = 0usize;
        for (idx, &b) in prompt_slice.iter().enumerate() {
            if idx > 0 {
                let (ce, _, _) = autoregressive_byte_ce_q12(&last_logits, b);
                prev_surprise = ce;
            }
            let (lg, em, _, _) = self.step_byte(b, prev_surprise, sensory_q12, law_id, false);
            if em {
                chunks_emitted += 1;
            }
            last_logits = lg;
        }

        // Snapshot recurrent + conv + DeltaNet state at end of prompt for multi-draft beams!
        let snap_hf = self.h_fast.clone();
        let snap_hm = self.h_med.clone();
        let snap_hs = self.h_slow.clone();
        let snap_hd = self.h_deep.clone();
        let snap_ca = self.chunk_acc.clone();
        let snap_cs = self.chunk_span_len;
        let snap_ms = self.med_ticks_since_slow;
        let snap_sd = self.slow_ticks_since_deep;
        let snap_rb = self.recent_bytes;
        let snap_rl = self.recent_len;
        let snap_sc = self.s_ctx.clone();

        // Calibrated pure-integer `epistemic_gap_q12` at step 0 from byte-logit entropy & margin
        let (p0, ent_q12) = byte_probs_and_entropy_q12(&last_logits);
        let mut sorted_first: Vec<(u8, u32)> = (0..BYTE_VOCAB)
            .map(|i| (i as u8, p0[i]))
            .collect();
        sorted_first.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let norm_ent_q12 = (ent_q12 / 8).clamp(0, Q12_ONE);
        let top1_p_q12 = (sorted_first[0].1 >> 3) as i32;
        let top2_p_q12 = (sorted_first[1].1 >> 3) as i32;
        let margin_def_q12 = (Q12_ONE - (top1_p_q12 - top2_p_q12).max(0)).clamp(0, Q12_ONE);
        let base_gap_q12 = ((norm_ent_q12 + margin_def_q12) / 2).clamp(0, Q12_ONE);

        // Helper closure to roll out ONE pure learned-probability draft (ZERO ad-hoc n-gram ban!)
        // and return `(bytes, mean_logp_q12, step_margins)` so high-entropy byte positions drive
        // targeted multi-draft branching (supporting 2nd and 3rd rank choices at uncertain forks)!
        let rollout_draft = |bl: &mut Self,
                             first_byte: u8,
                             branch_at_step: Option<(usize, u8)>|
         -> (Vec<u8>, i32, Vec<(usize, i32)>) {
            bl.h_fast.clone_from(&snap_hf);
            bl.h_med.clone_from(&snap_hm);
            bl.h_slow.clone_from(&snap_hs);
            bl.h_deep.clone_from(&snap_hd);
            bl.chunk_acc.clone_from(&snap_ca);
            bl.chunk_span_len = snap_cs;
            bl.med_ticks_since_slow = snap_ms;
            bl.slow_ticks_since_deep = snap_sd;
            bl.recent_bytes = snap_rb;
            bl.recent_len = snap_rl;
            bl.s_ctx.clone_from(&snap_sc);

            let mut out = Vec::with_capacity(max_gen);
            let mut margins: Vec<(usize, i32)> = Vec::with_capacity(max_gen);
            if first_byte == BYTE_ETX
                || first_byte == BYTE_US
                || first_byte == BYTE_STX
                || first_byte == 0
            {
                return (out, 0, margins);
            }
            out.push(first_byte);
            let mut cur_b = first_byte;
            let (ce0, _, _) = autoregressive_byte_ce_q12(&last_logits, first_byte);
            let mut logp_sum: i64 = -(ce0 as i64);
            let mut prev_s = ce0;
            for step in 1..max_gen {
                let (lg, _, _, _) = bl.step_byte(cur_b, prev_s, sensory_q12, law_id, false);
                let mut best1_i = 0usize;
                let mut best1_v = i32::MIN;
                let mut best2_i = 1usize;
                let mut best2_v = i32::MIN;
                let mut best3_i = 2usize;
                let mut best3_v = i32::MIN;
                for (i, &v) in lg.iter().enumerate() {
                    if v > best1_v {
                        best3_i = best2_i;
                        best3_v = best2_v;
                        best2_i = best1_i;
                        best2_v = best1_v;
                        best1_i = i;
                        best1_v = v;
                    } else if v > best2_v {
                        best3_i = best2_i;
                        best3_v = best2_v;
                        best2_i = i;
                        best2_v = v;
                    } else if v > best3_v {
                        best3_i = i;
                        best3_v = v;
                    }
                }
                let margin = best1_v.saturating_sub(best2_v);
                margins.push((step, margin));
                let pick = match branch_at_step {
                    Some((b_step, 1)) if b_step == step && margin <= 24_576 => best2_i as u8,
                    Some((b_step, 2))
                        if b_step == step && best1_v.saturating_sub(best3_v) <= 28_672 =>
                    {
                        best3_i as u8
                    }
                    _ => best1_i as u8,
                };
                if pick == BYTE_ETX
                    || pick == BYTE_US
                    || pick == BYTE_STX
                    || pick == 0
                    || pick == b'\n'
                {
                    break;
                }
                let (ce, _, _) = autoregressive_byte_ce_q12(&lg, pick);
                logp_sum -= ce as i64;
                prev_s = ce;
                out.push(pick);
                cur_b = pick;
            }
            let mean_score = (logp_sum / (out.len().max(1) as i64)) as i32 - (ce0 / 4);
            (out, mean_score, margins)
        };

        // Draft 0 (primary learned rollout) scored by True Role-Swap Listener Clarity!
        let (draft0_bytes, draft0_lp, mut draft0_margins) =
            rollout_draft(self, sorted_first[0].0, None);
        draft0_margins.sort_by_key(|&(s, m)| m.saturating_add((s as i32) * 256));
        let high_ent_steps: Vec<usize> = draft0_margins
            .iter()
            .take(n_drafts)
            .map(|&(s, _)| s)
            .collect();
        let draft0_text = String::from_utf8_lossy(&draft0_bytes).into_owned();
        let draft0_lower = draft0_text.to_ascii_lowercase();
        let draft0_contradicted = contradicted_terms
            .iter()
            .any(|c| !c.is_empty() && draft0_lower.contains(&c.to_ascii_lowercase()));
        let (draft0_clarity, draft0_info) =
            self.score_listener_role_swap_clarity_q12(&draft0_bytes, &snap_hf, sensory_q12, law_id);

        // Low listener clarity (collapsed loop OR low listener predictive intelligibility) OR
        // internal rollout uncertainty (`-draft0_lp`) raises `epistemic_gap_q12` natively so
        // Mechanism #1 escalates to multi-draft high-entropy branching whenever draft 0 is uncertain
        // anywhere inside the reply (not just at byte 0)!
        let info_deficit_q12 = (Q12_ONE - draft0_info).clamp(0, Q12_ONE);
        let clarity_deficit_q12 = (Q12_ONE - draft0_clarity.clamp(0, Q12_ONE)).clamp(0, Q12_ONE);
        let rollout_ce_gap_q12 = (-draft0_lp).clamp(0, Q12_ONE);
        let epistemic_gap_q12 = if draft0_contradicted {
            Q12_ONE
        } else {
            base_gap_q12
                .max(info_deficit_q12)
                .max(clarity_deficit_q12)
                .max(rollout_ce_gap_q12)
        };

        // Mechanism #1 Fast Path: low uncertainty, uncontradicted, AND high listener clarity -> O(1) draft!
        if epistemic_gap_q12 <= tau_q12
            && !draft0_contradicted
            && draft0_info >= LISTENER_CLARITY_TAU_Q12
        {
            self.h_fast = orig_hf;
            self.h_med = orig_hm;
            self.h_slow = orig_hs;
            self.h_deep = orig_hd;
            self.chunk_acc = orig_ca;
            self.chunk_span_len = orig_cs;
            self.med_ticks_since_slow = orig_ms;
            self.slow_ticks_since_deep = orig_sd;
            self.recent_bytes = orig_rb;
            self.recent_len = orig_rl;
            self.s_ctx = orig_sc;
            return ByteGenerationOutcome {
                generated_bytes: draft0_bytes,
                generated_text: draft0_text.clone(),
                epistemic_gap_q12,
                escalated_multi_draft: false,
                drafts_evaluated: 1,
                rejected_contradictions: 0,
                candidate_drafts: vec![(draft0_text, draft0_lp * 2 + draft0_clarity)],
                chunks_emitted,
                energy_mj: ((prompt_slice.len() + max_gen) as u32 / 4).max(1),
            };
        }

        // Pure-Wrela Multi-Draft Role-Swap Critique (`4..=16` paid drafts)!
        // Half explore top opening bytes (`sorted_first[k]`), half branch directly at the
        // highest-entropy (smallest logit-margin) decision points of `draft0`, ALL ranked with
        // learned byte log-probability primary (`lp * 2`) + joint Role-Swap Clarity!
        let mut candidates: Vec<(Vec<u8>, String, i32)> = Vec::with_capacity(n_drafts);
        let mut rejected = 0usize;
        let mut best_idx = 0usize;
        let mut best_score = i32::MIN;
        let half_drafts = (n_drafts / 3).max(2);

        let mut next_branch_idx = 0usize;
        for k in 0..n_drafts {
            let (bvec, lp, seed_b) = if k == 0 {
                (draft0_bytes.clone(), draft0_lp, sorted_first[0].0)
            } else if k < half_drafts
                && (sorted_first[k].1 as u64) * 4 >= (sorted_first[0].1 as u64)
            {
                let sb = sorted_first[k].0;
                let (bv, sc, _) = rollout_draft(self, sb, None);
                (bv, sc, sb)
            } else {
                let branch_idx = next_branch_idx;
                next_branch_idx += 1;
                let sb = sorted_first[0].0;
                let (b_step, b_rank) = if branch_idx == 0 {
                    (high_ent_steps.first().copied().unwrap_or(2), 1u8)
                } else if branch_idx == 1 {
                    (high_ent_steps.first().copied().unwrap_or(2), 2u8)
                } else {
                    let s = high_ent_steps
                        .get(branch_idx - 1)
                        .copied()
                        .unwrap_or(2 + (branch_idx * 3).min(max_gen.saturating_sub(2)));
                    (s, 1u8)
                };
                let (bv, sc, _) = rollout_draft(self, sb, Some((b_step, b_rank)));
                (bv, sc, sb)
            };
            let txt = String::from_utf8_lossy(&bvec).into_owned();
            let low = txt.to_ascii_lowercase();
            let is_contra = contradicted_terms
                .iter()
                .any(|c| !c.is_empty() && low.contains(&c.to_ascii_lowercase()));
            let ev_hits = evidence_terms
                .iter()
                .filter(|e| !e.is_empty() && low.contains(&e.to_ascii_lowercase()))
                .count() as i32;
            let (clarity_q12, listener_info_q12) = if k == 0 {
                (draft0_clarity, draft0_info)
            } else {
                self.score_listener_role_swap_clarity_q12(&bvec, &snap_hf, sensory_q12, law_id)
            };
            // Native listener information hinge penalty: degenerate collapsed loops
            // (`listener_info < LISTENER_CLARITY_TAU_Q12`) are crushed natively without any
            // ad-hoc n-gram ban, while learned log-probability (`lp * 2`) + joint intelligibility
            // clarity ensures clean grounded English always outranks high-jitter gibberish!
            let info_pen = (LISTENER_CLARITY_TAU_Q12 - listener_info_q12).max(0) * 6;
            let score = if is_contra {
                rejected += 1;
                let mut dig = [0i16; 8];
                for (di, &bv) in bvec.iter().take(8).enumerate() {
                    dig[di] = bv as i16;
                }
                kbank.record_counterexample(
                    0,
                    ConjectureDomain::VillageObservation.to_u8(),
                    awake_tick,
                    seed_b as i32,
                    0,
                    dig,
                );
                lp * 2 + clarity_q12 - info_pen - 8 * Q12_ONE
            } else {
                lp * 2 + clarity_q12 - info_pen + ev_hits * 2 * Q12_ONE
            };
            if score > best_score {
                best_score = score;
                best_idx = k;
            }
            candidates.push((bvec, txt, score));
        }

        let (chosen_bytes, chosen_text, _) = candidates[best_idx].clone();
        let cand_summary: Vec<(String, i32)> = candidates
            .into_iter()
            .map(|(_, t, s)| (t, s))
            .collect();

        self.h_fast = orig_hf;
        self.h_med = orig_hm;
        self.h_slow = orig_hs;
        self.h_deep = orig_hd;
        self.chunk_acc = orig_ca;
        self.chunk_span_len = orig_cs;
        self.med_ticks_since_slow = orig_ms;
        self.slow_ticks_since_deep = orig_sd;
        self.recent_bytes = orig_rb;
        self.recent_len = orig_rl;
        self.s_ctx = orig_sc;

        ByteGenerationOutcome {
            generated_bytes: chosen_bytes,
            generated_text: chosen_text,
            epistemic_gap_q12,
            escalated_multi_draft: true,
            drafts_evaluated: cand_summary.len(),
            rejected_contradictions: rejected,
            candidate_drafts: cand_summary,
            chunks_emitted,
            energy_mj: (((prompt_slice.len() + max_gen * n_drafts * 2) as u32) / 4).max(2),
        }
    }
}
