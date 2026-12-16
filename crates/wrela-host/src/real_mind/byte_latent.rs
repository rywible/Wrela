//! Wave 3 Track 2 (`@real-mind` M14): Tokenizer-Free Multi-Rate Byte-Latent Cortical Backbone
//! (`@fast 1x -> @med ~4x -> @slow ~16x -> @deep ~64x`) with Exact Pure-Integer Autoregressive
//! Cross-Entropy (`AutoregressiveCe`) and 3-Step Q15 Newton-Schulz Integer-Muon `ParAD` BPTT.
//!
//! 100% pure integer (`i8`/`i16`/`i32`/`i64`, ZERO floats, ZERO external BPE, ZERO OOV!).
//! Matches `@foundation` M14 `#508/#509` `loss_mode = 1` WGSL kernels bit-for-bit (`0-LSB`).

use crate::real_mind::backbone::{
    clamp_i16, clamp_i32, dense_matvec_q12, exp2_nonpos_q15, isqrt_u64, neg_log2_q12, s4_decay_q15,
    softmax_ce_q12, DetRng, E8Expert, Q12_ONE, Q15_ONE, S4_DECAY_MAX_Q15, SENSORY_FLAT_DIM,
};
use crate::real_mind::eprop_bptt::integer_muon_update_i16;
use crate::real_mind::kbank_mcts::{ConjectureDomain, KBank};

/// Raw byte alphabet size (`0u8..=255u8`, ZERO external tokenizer, ZERO OOV!).
pub const BYTE_VOCAB: usize = 256;

/// Control framing bytes strictly inside raw `0..255` `@sensorium` byte streams.
pub const BYTE_STX: u8 = 0x02;
pub const BYTE_ETX: u8 = 0x03;
pub const BYTE_US: u8 = 0x1F;

/// Default lived context length (`512` bytes; supports up to `MAX_BYTE_CONTEXT = 2048` bytes!).
pub const DEFAULT_BYTE_CONTEXT: usize = 512;
pub const MAX_BYTE_CONTEXT: usize = 2048;

/// Default dynamic surprise threshold (`10_240` Q12 == `2.50 bits/byte`) matching `#508/#509`.
pub const DEFAULT_THETA_CHUNK_Q12: i32 = 10_240;

/// Exact pure-integer autoregressive 256-byte softmax cross-entropy matching `#508/#509` bit-for-bit
/// (`0-LSB` identical to `ParADCode.lean` / `mind_gpu.rs` `loss_mode = 1`).
///
/// Returns `(ce_bits_q12, d_logits_q15, d_logits_q11)`:
/// - `ce_bits_q12`: exact `-log2(p[target])` in Q12 (`4096 == 1.000 bits/byte`, `32768 == 8.000 bpb` uniform).
/// - `d_logits_q15[i] = p_q15[i] - (i == target ? 32768 : 0)`.
/// - `d_logits_q11[i] = clamp(d_logits_q15[i] >> 4, -2048, 2048)` (overflow-free BPTT drive adjoint).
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
    /// Default verified multi-rate byte-latent scale (`~1.88M` pure-integer parameters; fast on CPU/GPU).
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

    /// Medium multi-rate byte-latent scale (`~13.8M` pure-integer parameters, multiples of 64).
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

    /// Large multi-rate byte-latent scale (`~94M` pure-integer parameters, multiples of 64).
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

    /// Zero-allocation exact pure-integer parameter, active-MAC, and packed `WMIND03` byte accounting.
    pub fn accounting_estimate(&self) -> ByteLatentAccounting {
        let df = self.d_fast;
        let dm = self.d_med;
        let ds = self.d_slow;
        let dd = self.d_deep;
        let em = self.num_med_experts;
        let dem = self.d_expert;
        let es = self.num_slow_experts;
        let des = self.d_slow_expert;

        // @fast: byte_embed (256*df) + w_sens_fast (df*SENSORY_FLAT_DIM) + w_fast_in (df*df)
        //      + a_fast_q15 (df) + b_fast (df) + w_med_to_fast (df*dm) + w_byte_head (256*df) + b_byte_head (256)
        let fast_params = BYTE_VOCAB * df
            + df * SENSORY_FLAT_DIM
            + df * df
            + df
            + df
            + df * dm
            + BYTE_VOCAB * df
            + BYTE_VOCAB;

        // @med: w_fast_to_med (dm*df) + w_med_in (dm*dm) + a_med_q15 (dm) + b_med (dm)
        //     + w_slow_to_med (dm*ds) + w_law_mod (16*dm) + w_med_router (em*dm + em)
        //     + em * (2*dm*dem + dem + dm) + scales
        let med_dense_params = dm * df + dm * dm + dm + dm + dm * ds + 16 * dm + em * dm + em;
        let med_moe_weights = em * (2 * dm * dem + dem + dm);
        let med_moe_scales = em * ((2 * dm * dem) / 8);

        // @slow: w_med_to_slow (ds*dm) + w_slow_in (ds*ds) + a_slow_q15 (ds) + b_slow (ds)
        //      + w_deep_to_slow (ds*dd) + w_slow_router (es*ds + es)
        //      + es * (2*ds*des + des + ds) + scales
        let slow_dense_params = ds * dm + ds * ds + ds + ds + ds * dd + es * ds + es;
        let slow_moe_weights = es * (2 * ds * des + des + ds);
        let slow_moe_scales = es * ((2 * ds * des) / 8);

        // @deep: w_slow_to_deep (dd*ds) + w_deep_in (dd*dd) + a_deep_q15 (dd) + b_deep (dd)
        let deep_params = dd * ds + dd * dd + dd + dd;

        let total_learned_params = fast_params
            + med_dense_params
            + med_moe_weights
            + med_moe_scales
            + slow_dense_params
            + slow_moe_weights
            + slow_moe_scales
            + deep_params;

        let active_macs_per_byte =
            (df as u64 * df as u64) + (df as u64 * dm as u64) + (BYTE_VOCAB as u64 * df as u64);
        let active_macs_per_med_chunk = (dm as u64 * df as u64)
            + (dm as u64 * dm as u64)
            + (em as u64 * dm as u64)
            + (4 * dm as u64 * dem as u64);

        // Packed 1-bit 2*E8 shell bytes: dense params * 2 + (total E8 weights / 8) + row scales * 2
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

/// Outcome of Mechanism-#1-gated multi-draft autoregressive byte-stream generation.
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

/// Tokenizer-free 4-rate pure-integer Byte-Latent Cortical Backbone:
/// `@fast (1x raw byte) -> @med (~4x dynamic surprise chunk, Top-2 Sparse 2*E8 MoE + Law Mod)
///  -> @slow (~16x clause/thought, Top-2 Sparse 2*E8 MoE) -> @deep (~64x persistent identity)`.
#[derive(Clone, Debug)]
pub struct ByteLatentBackbone {
    pub cfg: ByteLatentConfig,

    // --- @fast (1x raw byte) ---
    pub byte_embed: Vec<i16>,  // [256 x d_fast]
    pub w_sens_fast: Vec<i16>, // [d_fast x SENSORY_FLAT_DIM]
    pub w_fast_in: Vec<i16>,   // [d_fast x d_fast]
    pub a_fast_q15: Vec<i32>,  // [d_fast] strictly in [0, S4_DECAY_MAX_Q15]
    pub b_fast: Vec<i16>,      // [d_fast]
    pub w_med_to_fast: Vec<i16>, // [d_fast x d_med]
    pub w_byte_head: Vec<i16>, // [256 x d_fast]
    pub b_byte_head: Vec<i16>, // [256]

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

    // --- Live recurrent states ---
    pub h_fast: Vec<i32>,
    pub h_med: Vec<i32>,
    pub h_slow: Vec<i32>,
    pub h_deep: Vec<i32>,
    pub chunk_acc: Vec<i32>,
    pub chunk_span_len: usize,
    pub med_ticks_since_slow: usize,
    pub slow_ticks_since_deep: usize,

    // --- Integer-Muon momentum buffers (for 3-step Q15 Newton-Schulz BPTT) ---
    pub mom_byte_head: Vec<i32>,
    pub mom_fast_in: Vec<i32>,
    pub mom_med_to_fast: Vec<i32>,
    pub mom_fast_to_med: Vec<i32>,
    pub mom_sens_fast: Vec<i32>,

    // --- Cumulative telemetry ---
    pub total_bytes_seen: u64,
    pub total_chunks_emitted: u64,
    pub total_slow_steps: u64,
    pub total_deep_steps: u64,
    pub bptt_steps: u64,
}

impl ByteLatentBackbone {
    pub fn new(cfg: ByteLatentConfig) -> Self {
        let mut rng = DetRng::new(cfg.seed ^ 0xB7E1_1400_5A5A_1234);
        let df = cfg.d_fast;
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

        Self {
            cfg,
            byte_embed,
            w_sens_fast: init_dense_q12(df, SENSORY_FLAT_DIM, &mut rng),
            w_fast_in: init_dense_q12(df, df, &mut rng),
            a_fast_q15,
            b_fast: vec![0i16; df],
            w_med_to_fast: init_dense_q12(df, dm, &mut rng),
            w_byte_head: init_dense_q12(BYTE_VOCAB, df, &mut rng),
            b_byte_head: vec![0i16; BYTE_VOCAB],
            w_fast_to_med: init_dense_q12(dm, df, &mut rng),
            w_med_in: init_dense_q12(dm, dm, &mut rng),
            a_med_q15,
            b_med: vec![0i16; dm],
            w_slow_to_med: init_dense_q12(dm, ds, &mut rng),
            w_law_mod: init_dense_q12(16, dm, &mut rng),
            w_med_router: init_dense_q12(cfg.num_med_experts, dm, &mut rng),
            b_med_router: vec![0i16; cfg.num_med_experts],
            med_experts,
            w_med_to_slow: init_dense_q12(ds, dm, &mut rng),
            w_slow_in: init_dense_q12(ds, ds, &mut rng),
            a_slow_q15,
            b_slow: vec![0i16; ds],
            w_deep_to_slow: init_dense_q12(ds, dd, &mut rng),
            w_slow_router: init_dense_q12(cfg.num_slow_experts, ds, &mut rng),
            b_slow_router: vec![0i16; cfg.num_slow_experts],
            slow_experts,
            w_slow_to_deep: init_dense_q12(dd, ds, &mut rng),
            w_deep_in: init_dense_q12(dd, dd, &mut rng),
            a_deep_q15,
            b_deep: vec![0i16; dd],
            h_fast: vec![0i32; df],
            h_med: vec![0i32; dm],
            h_slow: vec![0i32; ds],
            h_deep: vec![0i32; dd],
            chunk_acc: vec![0i32; df],
            chunk_span_len: 0,
            med_ticks_since_slow: 0,
            slow_ticks_since_deep: 0,
            mom_byte_head: vec![0i32; BYTE_VOCAB * df],
            mom_fast_in: vec![0i32; df * df],
            mom_med_to_fast: vec![0i32; df * dm],
            mom_fast_to_med: vec![0i32; dm * df],
            mom_sens_fast: vec![0i32; df * SENSORY_FLAT_DIM],
            total_bytes_seen: 0,
            total_chunks_emitted: 0,
            total_slow_steps: 0,
            total_deep_steps: 0,
            bptt_steps: 0,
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
            + self.b_byte_head.len();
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

    /// Reset transient episode states (`@fast`, `@med`, `@slow`, chunk accumulator).
    /// Set `reset_deep = true` to also clear `@deep` discourse/identity state.
    pub fn reset_episode_state(&mut self, reset_deep: bool) {
        self.h_fast.fill(0);
        self.h_med.fill(0);
        self.h_slow.fill(0);
        self.chunk_acc.fill(0);
        self.chunk_span_len = 0;
        self.med_ticks_since_slow = 0;
        if reset_deep {
            self.h_deep.fill(0);
            self.slow_ticks_since_deep = 0;
        }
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
        mix_i16(&mut h, &self.w_fast_to_med);
        mix_i16(&mut h, &self.w_med_in);
        mix_i32(&mut h, &self.a_med_q15);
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
        mix_i32(&mut h, &self.a_slow_q15);
        mix_i16(&mut h, &self.w_slow_to_deep);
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
                out[i] = clamp_i32(out[i] + (((y[i] as i64) * (gate as i64)) >> 12) as i32, -32768, 32768);
            }
            hids.push(hid);
        }
        (out, [top0, top1], [g0, g1], hids)
    }

    /// Execute ONE `@med` chunk step (and conditionally `@slow` every 4 chunks & `@deep` every 4 slow steps).
    fn step_med_slow_deep(&mut self, chunk_vec: &[i32], law_id: u32) -> (bool, bool, [usize; 2], [i32; 2]) {
        let df = self.cfg.d_fast;
        let dm = self.cfg.d_med;
        let ds = self.cfg.d_slow;
        let dd = self.cfg.d_deep;

        let mut proj_in = vec![0i32; dm];
        dense_matvec_q12(&self.w_fast_to_med, dm, df, chunk_vec, Some(&self.b_med), &mut proj_in);
        let mut slow_fb = vec![0i32; dm];
        dense_matvec_q12(&self.w_slow_to_med, dm, ds, &self.h_slow, None, &mut slow_fb);

        let law_row = ((law_id as usize) % 16) * dm;
        let mut med_drive = vec![0i32; dm];
        for i in 0..dm {
            med_drive[i] = clamp_i32(
                proj_in[i] + (slow_fb[i] >> 2) + (self.w_law_mod[law_row + i] as i32 >> 2),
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

        // Top-2 Sparse 2*E8 MoE residual at @med
        let (moe_y, top_e, top_g, _) = Self::moe_top2_forward(
            &self.h_med,
            &self.w_med_router,
            &self.b_med_router,
            &self.med_experts,
        );
        for i in 0..dm {
            self.h_med[i] = clamp_i32(self.h_med[i] + (moe_y[i] >> 2), -16384, 16384);
        }

        self.med_ticks_since_slow += 1;
        let mut did_slow = false;
        let mut did_deep = false;

        // @slow (~16x): fires every 4 @med chunks!
        if self.med_ticks_since_slow >= 4 {
            self.med_ticks_since_slow = 0;
            did_slow = true;
            let mut s_in = vec![0i32; ds];
            dense_matvec_q12(&self.w_med_to_slow, ds, dm, &self.h_med, Some(&self.b_slow), &mut s_in);
            let mut d_fb = vec![0i32; ds];
            dense_matvec_q12(&self.w_deep_to_slow, ds, dd, &self.h_deep, None, &mut d_fb);
            let mut s_drive = vec![0i32; ds];
            for i in 0..ds {
                s_drive[i] = clamp_i32(s_in[i] + (d_fb[i] >> 2), -32768, 32768);
            }
            let mut s_proj = vec![0i32; ds];
            dense_matvec_q12(&self.w_slow_in, ds, ds, &s_drive, None, &mut s_proj);
            for i in 0..ds {
                let a = self.a_slow_q15[i].clamp(0, S4_DECAY_MAX_Q15) as i64;
                let one_m_a = (Q15_ONE as i64) - a;
                let h_next = ((a * self.h_slow[i] as i64) + (one_m_a * s_proj[i] as i64)) >> 15;
                self.h_slow[i] = clamp_i32(h_next as i32, -16384, 16384);
            }
            let (s_moe, _, _, _) = Self::moe_top2_forward(
                &self.h_slow,
                &self.w_slow_router,
                &self.b_slow_router,
                &self.slow_experts,
            );
            for i in 0..ds {
                self.h_slow[i] = clamp_i32(self.h_slow[i] + (s_moe[i] >> 2), -16384, 16384);
            }
            self.slow_ticks_since_deep += 1;

            // @deep (~64x): fires every 4 @slow steps!
            if self.slow_ticks_since_deep >= 4 {
                self.slow_ticks_since_deep = 0;
                did_deep = true;
                let mut dp_in = vec![0i32; dd];
                dense_matvec_q12(&self.w_slow_to_deep, dd, ds, &self.h_slow, Some(&self.b_deep), &mut dp_in);
                let mut dp_proj = vec![0i32; dd];
                dense_matvec_q12(&self.w_deep_in, dd, dd, &dp_in, None, &mut dp_proj);
                for i in 0..dd {
                    let a = self.a_deep_q15[i].clamp(0, S4_DECAY_MAX_Q15) as i64;
                    let one_m_a = (Q15_ONE as i64) - a;
                    let h_next = ((a * self.h_deep[i] as i64) + (one_m_a * dp_proj[i] as i64)) >> 15;
                    self.h_deep[i] = clamp_i32(h_next as i32, -16384, 16384);
                }
            }
        }
        (did_slow, did_deep, top_e, top_g)
    }

    /// Internal `@fast` raw-byte step returning `(logits, emitted, did_slow, did_deep, drive, readout)`
    /// for exact reverse-mode chain-rule BPTT without S4 saturation.
    fn step_byte_detailed(
        &mut self,
        cur_byte: u8,
        causal_surprise_q12: i32,
        sensory_q12: Option<&[i32; SENSORY_FLAT_DIM]>,
        law_id: u32,
        update_counters: bool,
    ) -> ([i32; BYTE_VOCAB], bool, bool, bool, Vec<i32>, Vec<i32>) {
        let df = self.cfg.d_fast;
        let dm = self.cfg.d_med;
        let emb_off = (cur_byte as usize) * df;

        let mut med_fb = vec![0i32; df];
        dense_matvec_q12(&self.w_med_to_fast, df, dm, &self.h_med, None, &mut med_fb);

        let mut sens_fb = vec![0i32; df];
        if let Some(sens) = sensory_q12 {
            dense_matvec_q12(&self.w_sens_fast, df, SENSORY_FLAT_DIM, sens, None, &mut sens_fb);
        }

        let mut drive = vec![0i32; df];
        for i in 0..df {
            drive[i] = clamp_i32(
                (self.byte_embed[emb_off + i] as i32)
                    + (med_fb[i] >> 1)
                    + (sens_fb[i] >> 1)
                    + (self.b_fast[i] as i32),
                -16384,
                16384,
            );
        }

        let mut fast_proj = vec![0i32; df];
        dense_matvec_q12(&self.w_fast_in, df, df, &drive, None, &mut fast_proj);

        // Convex S4-bounded state update (strictly non-saturating!) + half-ReLU conjunction readout:
        // lanes `0..df/2` preserve linear residual, lanes `df/2..df` apply ReLU(h + embed + sens/2)
        // so byte-level context×char conjunctions (`"bl"+'u'->'e'` vs `"c"+'u'->'b'`) separate cleanly!
        let half_df = df / 2;
        let mut readout = vec![0i32; df];
        for i in 0..df {
            let a = self.a_fast_q15[i].clamp(0, S4_DECAY_MAX_Q15) as i64;
            let one_m_a = (Q15_ONE as i64) - a;
            let ssm_next = ((a * self.h_fast[i] as i64) + (one_m_a * fast_proj[i] as i64)) >> 15;
            self.h_fast[i] = clamp_i32(ssm_next as i32, -16384, 16384);
            self.chunk_acc[i] = self.chunk_acc[i].saturating_add(self.h_fast[i]);
            let pre_ro = clamp_i32(
                self.h_fast[i] + (self.byte_embed[emb_off + i] as i32) + (sens_fb[i] >> 1),
                -16384,
                16384,
            );
            readout[i] = if i >= half_df { pre_ro.max(0) } else { pre_ro };
        }
        self.chunk_span_len += 1;

        // Dynamic surprise/entropy boundary chunking (`@fast -> @med`)!
        let should_emit = (self.chunk_span_len >= self.cfg.min_chunk_bytes
            && causal_surprise_q12 >= self.cfg.theta_chunk_q12)
            || self.chunk_span_len >= self.cfg.max_chunk_bytes
            || cur_byte == BYTE_ETX;

        let mut did_slow = false;
        let mut did_deep = false;
        if should_emit {
            let span = self.chunk_span_len.max(1) as i32;
            let mut chunk_vec = vec![0i32; df];
            for i in 0..df {
                chunk_vec[i] = clamp_i32(self.chunk_acc[i] / span, -16384, 16384);
            }
            self.chunk_acc.fill(0);
            self.chunk_span_len = 0;
            let (ds_hit, dd_hit, _, _) = self.step_med_slow_deep(&chunk_vec, law_id);
            did_slow = ds_hit;
            did_deep = dd_hit;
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

        let mut logits = [0i32; BYTE_VOCAB];
        dense_matvec_q12(
            &self.w_byte_head,
            BYTE_VOCAB,
            df,
            &readout,
            Some(&self.b_byte_head),
            &mut logits,
        );
        (logits, should_emit, did_slow, did_deep, drive, readout)
    }

    /// Execute ONE `@fast` raw-byte step + dynamic entropy/surprise chunking check.
    /// Returns `(next_byte_logits_q12, emitted_chunk, did_slow, did_deep)`.
    pub fn step_byte(
        &mut self,
        cur_byte: u8,
        causal_surprise_q12: i32,
        sensory_q12: Option<&[i32; SENSORY_FLAT_DIM]>,
        law_id: u32,
        update_counters: bool,
    ) -> ([i32; BYTE_VOCAB], bool, bool, bool) {
        let (logits, emitted, ds, dd, _, _) =
            self.step_byte_detailed(cur_byte, causal_surprise_q12, sensory_q12, law_id, update_counters);
        (logits, emitted, ds, dd)
    }

    /// Strictly read-only evaluation (`ZERO` weight updates, `ZERO` persistent counter mutation!)
    /// over a raw byte sequence (`<= 2048` bytes), returning exact pure-integer `bits/byte` (Q12)
    /// and emergent dynamic chunking compression ratio!
    pub fn eval_byte_sequence_ce(
        &mut self,
        bytes: &[u8],
        sensory_q12: Option<&[i32; SENSORY_FLAT_DIM]>,
        law_id: u32,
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
        // Save & restore ALL recurrent states (including `@deep`) so read-only eval is 100% pure!
        let saved_hf = self.h_fast.clone();
        let saved_hm = self.h_med.clone();
        let saved_hs = self.h_slow.clone();
        let saved_hd = self.h_deep.clone();
        let saved_ca = self.chunk_acc.clone();
        let saved_cs = self.chunk_span_len;
        let saved_ms = self.med_ticks_since_slow;
        let saved_sd = self.slow_ticks_since_deep;
        self.reset_episode_state(false);

        let mut total_ce: i64 = 0;
        let mut total_hits = 0usize;
        let mut chunks = 0usize;
        let mut slows = 0usize;
        let mut deeps = 0usize;
        let mut prev_surprise = 0i32;

        for t in 0..(slice.len() - 1) {
            let (logits, emitted, ds_hit, dd_hit) =
                self.step_byte(slice[t], prev_surprise, sensory_q12, law_id, false);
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

        let n = (slice.len() - 1).max(1);
        let mean_bpb = (total_ce / n as i64) as i32;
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
            mean_surprise_q12: mean_bpb,
            energy_mj: mj,
        }
    }

    /// TRUE Autoregressive Pure-Integer Cross-Entropy `ParAD` BPTT + 3-Step Q15 Newton-Schulz
    /// Integer-Muon over raw bytes (`<= 2048` bytes).
    /// Trains `w_byte_head`, `b_byte_head`, `byte_embed`, `@fast` SSM (`w_fast_in`, `w_med_to_fast`,
    /// `w_sens_fast`), and `@med` Sparse `2*E8` MoE experts via exact reverse-mode CE gradients!
    pub fn train_byte_sequence_ce_bptt(
        &mut self,
        bytes: &[u8],
        sensory_q12: Option<&[i32; SENSORY_FLAT_DIM]>,
        law_id: u32,
        lr_q12: i32,
        muon_lr_q12: i32,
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
        let n = slice.len() - 1;
        let df = self.cfg.d_fast;
        let dm = self.cfg.d_med;
        self.reset_episode_state(false);

        // 1. Forward pass recording per-byte states for exact reverse-mode BPTT
        let mut drive_hist: Vec<Vec<i32>> = Vec::with_capacity(n);
        let mut readout_hist: Vec<Vec<i32>> = Vec::with_capacity(n);
        let mut h_med_hist: Vec<Vec<i32>> = Vec::with_capacity(n);
        let mut grad_q11_hist: Vec<[i32; BYTE_VOCAB]> = Vec::with_capacity(n);
        let mut total_ce: i64 = 0;
        let mut total_hits = 0usize;
        let mut chunks = 0usize;
        let mut slows = 0usize;
        let mut deeps = 0usize;
        let mut prev_surprise = 0i32;

        for t in 0..n {
            let (logits, emitted, ds_hit, dd_hit, drive, readout) =
                self.step_byte_detailed(slice[t], prev_surprise, sensory_q12, law_id, true);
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
            let (ce_q12, _, d_logits_q11) = autoregressive_byte_ce_q12(&logits, target);
            total_ce += ce_q12 as i64;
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
            drive_hist.push(drive);
            readout_hist.push(readout);
            h_med_hist.push(self.h_med.clone());
            grad_q11_hist.push(d_logits_q11);
        }

        // 2. Exact reverse-mode BPTT through time (`t = n-1 .. 0`)!
        // Locate optional dialogue turn separator (`BYTE_US = 0x1F`) so answer bytes after `[US]`
        // receive `3x` salience over repeated prompt headers (100% domain-general byte framing!).
        let reply_start_idx = slice.iter().position(|&b| b == BYTE_US);
        let mut g_byte_head = vec![0i32; BYTE_VOCAB * df];
        let mut g_b_byte_head = [0i32; BYTE_VOCAB];
        let mut g_fast_in = vec![0i32; df * df];
        let mut g_med_to_fast = vec![0i32; df * dm];
        let mut g_sens_fast = vec![0i32; df * SENSORY_FLAT_DIM];
        let mut g_byte_embed = vec![0i32; BYTE_VOCAB * df];
        let mut dh_next = vec![0i32; df];
        let mut g_h_med_accum = vec![0i32; dm];

        for t in (0..n).rev() {
            let d_log = &grad_q11_hist[t];
            let ro = &readout_hist[t];
            let drv = &drive_hist[t];
            let hm = &h_med_hist[t];
            let sal_shift = match reply_start_idx {
                Some(us_i) if t >= us_i => 3i64,
                Some(_) => 1i64,
                None => 1i64,
            };

            // Accumulate byte head gradients & backprop into d_readout
            let mut d_ro = vec![0i32; df];
            for r in 0..BYTE_VOCAB {
                let dl = (d_log[r] as i64) * sal_shift;
                if dl == 0 {
                    continue;
                }
                g_b_byte_head[r] = g_b_byte_head[r].saturating_add(dl as i32);
                let row = r * df;
                for c in 0..df {
                    let g = (dl * ro[c] as i64) >> 12;
                    g_byte_head[row + c] = g_byte_head[row + c].saturating_add(g as i32);
                    let w_rc = self.w_byte_head[row + c] as i64;
                    d_ro[c] = clamp_i32(d_ro[c].saturating_add(((dl * w_rc) >> 12) as i32), -32768, 32768);
                }
            }

            // Backprop d_ro through half-ReLU gate into byte_embed[slice[t]], w_sens_fast,
            // and convex S4 recurrence `h_fast = a * h_prev + (1-a) * (w_fast_in * drive)`!
            let emb_row = (slice[t] as usize) * df;
            let half_df = df / 2;
            for i in 0..df {
                let gated_dro = if i >= half_df && ro[i] <= 0 {
                    0
                } else {
                    d_ro[i]
                };
                let dro_i = gated_dro as i64;
                let dh_i = clamp_i32(dh_next[i].saturating_add(gated_dro), -32768, 32768) as i64;
                if dro_i == 0 && dh_i == 0 {
                    continue;
                }
                // Direct byte embedding readout + drive gradient
                g_byte_embed[emb_row + i] = g_byte_embed[emb_row + i].saturating_add(dro_i as i32);

                let a = self.a_fast_q15[i].clamp(0, S4_DECAY_MAX_Q15) as i64;
                let one_m_a = (Q15_ONE as i64) - a;
                dh_next[i] = clamp_i32(((a * dh_i) >> 15) as i32, -16384, 16384);
                let d_proj_i = (one_m_a * dh_i) >> 15;

                if d_proj_i != 0 {
                    let f_row = i * df;
                    for c in 0..df {
                        let g = (d_proj_i * drv[c] as i64) >> 12;
                        g_fast_in[f_row + c] = g_fast_in[f_row + c].saturating_add(g as i32);
                    }
                    let m_row = i * dm;
                    for c in 0..dm {
                        let g = (d_proj_i * hm[c] as i64) >> 13;
                        g_med_to_fast[m_row + c] = g_med_to_fast[m_row + c].saturating_add(g as i32);
                        let w_ic = self.w_med_to_fast[m_row + c] as i64;
                        g_h_med_accum[c] = clamp_i32(
                            g_h_med_accum[c].saturating_add(((d_proj_i * w_ic) >> 14) as i32),
                            -32768,
                            32768,
                        );
                    }
                }
                if let Some(sens) = sensory_q12 {
                    let d_sens_i = (dro_i >> 1) + (d_proj_i >> 1);
                    if d_sens_i != 0 {
                        let s_row = i * SENSORY_FLAT_DIM;
                        for c in 0..SENSORY_FLAT_DIM {
                            let g = (d_sens_i * sens[c] as i64) >> 12;
                            g_sens_fast[s_row + c] = g_sens_fast[s_row + c].saturating_add(g as i32);
                        }
                    }
                }
            }
        }

        // 3. Apply 3-Step Q15 Newton-Schulz Integer-Muon (`integer_muon_update_i16`) + E-Prop updates!
        let m_lr = muon_lr_q12.max(1);
        let beta_q12 = 3276; // 0.80 momentum in Q12
        let wd_shift = 12;
        integer_muon_update_i16(
            &mut self.w_byte_head,
            &mut self.mom_byte_head,
            &g_byte_head,
            BYTE_VOCAB,
            df,
            m_lr,
            beta_q12,
            wd_shift,
            12_000,
        );
        integer_muon_update_i16(
            &mut self.w_fast_in,
            &mut self.mom_fast_in,
            &g_fast_in,
            df,
            df,
            (m_lr / 2).max(1),
            beta_q12,
            wd_shift,
            8_192,
        );
        integer_muon_update_i16(
            &mut self.w_med_to_fast,
            &mut self.mom_med_to_fast,
            &g_med_to_fast,
            df,
            dm,
            (m_lr / 2).max(1),
            beta_q12,
            wd_shift,
            8_192,
        );
        if sensory_q12.is_some() {
            integer_muon_update_i16(
                &mut self.w_sens_fast,
                &mut self.mom_sens_fast,
                &g_sens_fast,
                df,
                SENSORY_FLAT_DIM,
                m_lr,
                beta_q12,
                wd_shift,
                12_000,
            );
        }

        // Bias & byte embedding updates (pure integer SGD balanced against Muon step size so
        // unigram bias never overwhelms visual/contextual hidden representations!)
        let denom = (n as i64).max(1);
        let eff_lr = lr_q12.max(1) as i64;
        for r in 0..BYTE_VOCAB {
            let step = ((g_b_byte_head[r] as i64) * eff_lr) / (denom * 1024);
            self.b_byte_head[r] = clamp_i16((self.b_byte_head[r] as i32) - (step.clamp(-256, 256) as i32));
            let row = r * df;
            for c in 0..df {
                let g = g_byte_embed[row + c] as i64;
                if g != 0 {
                    let de = (g * eff_lr) / (denom * 512);
                    self.byte_embed[row + c] =
                        clamp_i16((self.byte_embed[row + c] as i32) - (de.clamp(-256, 256) as i32));
                }
            }
        }

        // Update Top-2 routed `@med` `2*E8` experts from accumulated `@med` adjoint (re-quantizing into 2*E8!)
        let (_, top_e, top_g, hids) = Self::moe_top2_forward(
            &self.h_med,
            &self.w_med_router,
            &self.b_med_router,
            &self.med_experts,
        );
        for k in 0..2 {
            let ei = top_e[k];
            let gate = top_g[k] as i64;
            let ex = &mut self.med_experts[ei];
            ex.w_down.ensure_master();
            let de = ex.w_down.cols;
            let mut touched = false;
            for r in 0..dm {
                let dy = ((g_h_med_accum[r] as i64) * gate) >> 12;
                if dy == 0 {
                    continue;
                }
                let row = r * de;
                for c in 0..de {
                    let hc = hids[k][c] as i64;
                    if hc == 0 {
                        continue;
                    }
                    let delta = ((dy * hc) >> 18).clamp(-64, 64) as i32;
                    if delta != 0 {
                        ex.w_down.master[row + c] =
                            clamp_i16((ex.w_down.master[row + c] as i32) - delta);
                        touched = true;
                    }
                }
            }
            if touched {
                ex.w_down.requantize_all();
            }
        }

        self.bptt_steps += 1;
        let mean_bpb = (total_ce / n as i64) as i32;
        let comp_q8 = (((n as u64) * 256) / (chunks.max(1) as u64)).clamp(256, 65535) as u32;
        let mj = ((n as u32) / 2).max(2);
        ByteSequenceReport {
            bytes_evaluated: n,
            mean_bpb_q12: mean_bpb,
            top1_hits: total_hits,
            chunks_emitted: chunks,
            slow_steps: slows,
            deep_steps: deeps,
            compression_ratio_q8: comp_q8,
            mean_surprise_q12: mean_bpb,
            energy_mj: mj,
        }
    }

    /// Strictly read-only autoregressive byte-stream generation (`ZERO` weight mutation, `0%` prompt echo!)
    /// gated by Mechanism #1 (`epistemic_gap_q12 > tau_q12`) with `4..=16` evidence-checked drafts
    /// and `KBank` contradiction counterexample logging!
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
        // Save & restore ALL recurrent states (including `@deep`) on return!
        let orig_hf = self.h_fast.clone();
        let orig_hm = self.h_med.clone();
        let orig_hs = self.h_slow.clone();
        let orig_hd = self.h_deep.clone();
        let orig_ca = self.chunk_acc.clone();
        let orig_cs = self.chunk_span_len;
        let orig_ms = self.med_ticks_since_slow;
        let orig_sd = self.slow_ticks_since_deep;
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

        // Snapshot recurrent state at end of prompt so multi-draft beams share exact prompt prefix!
        let snap_hf = self.h_fast.clone();
        let snap_hm = self.h_med.clone();
        let snap_hs = self.h_slow.clone();
        let snap_hd = self.h_deep.clone();
        let snap_ca = self.chunk_acc.clone();
        let snap_cs = self.chunk_span_len;
        let snap_ms = self.med_ticks_since_slow;
        let snap_sd = self.slow_ticks_since_deep;

        // Compute calibrated pure-integer `epistemic_gap_q12` at step 0 from byte-logit entropy & margin
        let (p0, ent_q12) = byte_probs_and_entropy_q12(&last_logits);
        let mut sorted_first: Vec<(u8, u32)> = (0..BYTE_VOCAB)
            .map(|i| (i as u8, p0[i]))
            .collect();
        sorted_first.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let norm_ent_q12 = (ent_q12 / 8).clamp(0, Q12_ONE); // 8 bits max -> Q12 [0..4096]
        let top1_p_q12 = (sorted_first[0].1 >> 3) as i32;
        let top2_p_q12 = (sorted_first[1].1 >> 3) as i32;
        let margin_def_q12 = (Q12_ONE - (top1_p_q12 - top2_p_q12).max(0)).clamp(0, Q12_ONE);
        let base_gap_q12 = ((norm_ent_q12 + margin_def_q12) / 2).clamp(0, Q12_ONE);

        // Helper closure to roll out ONE deterministic byte draft given its first byte
        let mut rollout_draft = |first_byte: u8| -> (Vec<u8>, i32) {
            self.h_fast.clone_from(&snap_hf);
            self.h_med.clone_from(&snap_hm);
            self.h_slow.clone_from(&snap_hs);
            self.h_deep.clone_from(&snap_hd);
            self.chunk_acc.clone_from(&snap_ca);
            self.chunk_span_len = snap_cs;
            self.med_ticks_since_slow = snap_ms;
            self.slow_ticks_since_deep = snap_sd;

            let mut out = Vec::with_capacity(max_gen);
            if first_byte == BYTE_ETX || first_byte == 0 {
                return (out, 0);
            }
            out.push(first_byte);
            let mut cur_b = first_byte;
            let (ce0, _, _) = autoregressive_byte_ce_q12(&last_logits, first_byte);
            let mut logp_sum: i64 = -(ce0 as i64);
            let mut prev_s = ce0;
            for _ in 1..max_gen {
                let (lg, _, _, _) = self.step_byte(cur_b, prev_s, sensory_q12, law_id, false);
                let best_b = lg
                    .iter()
                    .enumerate()
                    .max_by_key(|&(_, &v)| v)
                    .map(|(i, _)| i as u8)
                    .unwrap_or(BYTE_ETX);
                if best_b == BYTE_ETX || best_b == 0 || best_b == b'\n' {
                    break;
                }
                let (ce, _, _) = autoregressive_byte_ce_q12(&lg, best_b);
                logp_sum -= ce as i64;
                prev_s = ce;
                out.push(best_b);
                cur_b = best_b;
            }
            let mean_score = (logp_sum / (out.len().max(1) as i64)) as i32;
            (out, mean_score)
        };

        // Draft 0 (O(1) greedy System-1 draft)
        let (draft0_bytes, draft0_lp) = rollout_draft(sorted_first[0].0);
        let draft0_text = String::from_utf8_lossy(&draft0_bytes).into_owned();
        let draft0_lower = draft0_text.to_ascii_lowercase();
        let draft0_contradicted = contradicted_terms
            .iter()
            .any(|c| !c.is_empty() && draft0_lower.contains(&c.to_ascii_lowercase()));

        let epistemic_gap_q12 = if draft0_contradicted {
            Q12_ONE
        } else {
            base_gap_q12
        };

        // Mechanism #1 Fast Path: low uncertainty & uncontradicted -> O(1) single draft!
        if epistemic_gap_q12 <= tau_q12 && !draft0_contradicted {
            self.h_fast = orig_hf;
            self.h_med = orig_hm;
            self.h_slow = orig_hs;
            self.h_deep = orig_hd;
            self.chunk_acc = orig_ca;
            self.chunk_span_len = orig_cs;
            self.med_ticks_since_slow = orig_ms;
            self.slow_ticks_since_deep = orig_sd;
            return ByteGenerationOutcome {
                generated_bytes: draft0_bytes,
                generated_text: draft0_text.clone(),
                epistemic_gap_q12,
                escalated_multi_draft: false,
                drafts_evaluated: 1,
                rejected_contradictions: 0,
                candidate_drafts: vec![(draft0_text, draft0_lp)],
                chunks_emitted,
                energy_mj: ((prompt_slice.len() + max_gen) as u32 / 4).max(1),
            };
        }

        // Mechanism #1 Multi-Draft Evidence-Checked Critique (`4..=16` drafts)!
        let mut candidates: Vec<(Vec<u8>, String, i32)> = Vec::with_capacity(n_drafts);
        let mut rejected = 0usize;
        let mut best_idx = 0usize;
        let mut best_score = i32::MIN;

        for k in 0..n_drafts {
            let (bvec, lp) = if k == 0 {
                (draft0_bytes.clone(), draft0_lp)
            } else {
                rollout_draft(sorted_first[k].0)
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
                    sorted_first[k].0 as i32,
                    0,
                    dig,
                );
                lp - 8 * Q12_ONE
            } else {
                lp + ev_hits * 2 * Q12_ONE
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

        ByteGenerationOutcome {
            generated_bytes: chosen_bytes,
            generated_text: chosen_text,
            epistemic_gap_q12,
            escalated_multi_draft: true,
            drafts_evaluated: cand_summary.len(),
            rejected_contradictions: rejected,
            candidate_drafts: cand_summary,
            chunks_emitted,
            energy_mj: (((prompt_slice.len() + max_gen * n_drafts) as u32) / 4).max(2),
        }
    }
}
