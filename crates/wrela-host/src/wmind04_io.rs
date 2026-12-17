//! Pure binary `WMIND04` checkpoint I/O codec (Irreducible TCB).
//!
//! Strictly binary container serialization/deserialization + IEEE CRC32 integrity
//! verification + atomic file persistence + tabula-rasa slab allocation.
//! ZERO neural forward/backward/optimizer math, ZERO floating-point operations,
//! ZERO `real_mind::*` dependencies.

use std::fs;
use std::path::Path;

pub const WMIND04_MAGIC: &[u8; 8] = b"WMIND04\0";
pub const WMIND04_DEVELOPMENT_MAGIC: &[u8; 8] = b"WMDEVEL\0";
pub const WMIND04_SLAB_VERSION: u32 = 4;
pub const WMIND04_SLAB_SUBFORMAT: u32 = 2; // Pure Wrela slab-native WMIND04 container
pub const FAST_CONV_TAPS: usize = 8;
pub const FAST_CONV_DIM: usize = 16;
pub const FAST_CONV_IN_DIM: usize = FAST_CONV_TAPS * FAST_CONV_DIM; // 128
pub const DELTANET_KV_DIM: usize = 32;
pub const SENSORY_FLAT_DIM: usize = 64;
pub const BYTE_VOCAB: usize = 256;

/// Pure architectural dimensions of a 4-rate Byte-Latent Wrela mind checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wmind04Config {
    pub d_fast: usize,
    pub d_med: usize,
    pub d_slow: usize,
    pub d_deep: usize,
    pub d_expert: usize,
    pub num_med_experts: usize,
    pub num_slow_experts: usize,
    pub theta_chunk_q12: i32,
    pub seed: u64,
}

impl Wmind04Config {
    pub fn scale_default(seed: u64, theta_chunk_q12: i32) -> Self {
        Self {
            d_fast: 128,
            d_med: 128,
            d_slow: 128,
            d_deep: 128,
            d_expert: 128,
            num_med_experts: 16,
            num_slow_experts: 16,
            theta_chunk_q12,
            seed,
        }
    }

    pub fn scale_medium(seed: u64, theta_chunk_q12: i32) -> Self {
        Self {
            d_fast: 256,
            d_med: 256,
            d_slow: 256,
            d_deep: 256,
            d_expert: 256,
            num_med_experts: 16,
            num_slow_experts: 16,
            theta_chunk_q12,
            seed,
        }
    }

    pub fn scale_large(seed: u64, theta_chunk_q12: i32) -> Self {
        Self {
            d_fast: 512,
            d_med: 512,
            d_slow: 512,
            d_deep: 512,
            d_expert: 512,
            num_med_experts: 16,
            num_slow_experts: 16,
            theta_chunk_q12,
            seed,
        }
    }

    pub fn d_ffn(&self) -> usize {
        self.d_fast * 2
    }

    pub fn total_params(&self) -> usize {
        let df = self.d_fast;
        let dff = self.d_ffn();
        let dm = self.d_med;
        let ds = self.d_slow;
        let dd = self.d_deep;
        let de = self.d_expert;
        BYTE_VOCAB * df
            + FAST_CONV_TAPS * BYTE_VOCAB * FAST_CONV_DIM
            + df * FAST_CONV_IN_DIM
            + df * df
            + df
            + df
            + 3 * DELTANET_KV_DIM * df
            + df * DELTANET_KV_DIM
            + dff * df * 2
            + df * dff
            + dff * 2
            + df
            + BYTE_VOCAB * df
            + BYTE_VOCAB
            + dm * df
            + df * dm
            + dm * dm
            + dm
            + dm
            + ds * dm
            + dm * ds
            + ds * ds
            + ds
            + ds
            + dd * ds
            + ds * dd
            + dd * dd
            + dd
            + dd
            + df * SENSORY_FLAT_DIM
            + self.num_med_experts * (de * dm + dm * de)
            + self.num_slow_experts * (de * ds + ds * de)
    }
}

/// Pure 4-tier Benna-Fusi cascade binary slab (data container only — ZERO update math).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cascade4Slab {
    pub u0: Vec<i16>,
    pub u1: Vec<i16>,
    pub u2: Vec<i16>,
    pub u3: Vec<i16>,
    pub rem0: Vec<i8>,
    pub rem1: Vec<i8>,
    pub rem2: Vec<i8>,
    pub clamp_abs: i16,
}

impl Cascade4Slab {
    pub fn from_init_weights(w: &[i16], clamp_abs: i16) -> Self {
        let n = w.len();
        Self {
            u0: w.to_vec(),
            u1: w.to_vec(),
            u2: w.to_vec(),
            u3: w.to_vec(),
            rem0: vec![0i8; n],
            rem1: vec![0i8; n],
            rem2: vec![0i8; n],
            clamp_abs,
        }
    }

    pub fn len(&self) -> usize {
        self.u0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.u0.is_empty()
    }

    pub fn max_abs_u0(&self) -> i32 {
        self.u0.iter().map(|&v| (v as i32).abs()).max().unwrap_or(0)
    }
}

/// Complete pure-integer binary checkpoint container for one embodied Wrela resident.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wmind04Checkpoint {
    pub resident_id: u32,
    pub name: String,
    pub cfg: Wmind04Config,
    pub days_lived: u32,
    pub lived_bytes_total: u64,
    pub citations: Vec<(u16, u16, u16)>, // (volume_id, page_idx, zone_id)

    // Input embeddings & biases (scale-invariant muP input layers)
    pub byte_embed: Vec<i16>,      // [256 * d_fast]
    pub conv_embed: Vec<i16>,      // [8 * 256 * 16]
    pub b_fast: Vec<i16>,          // [d_fast]
    pub a_fast_q15: Vec<i16>,      // [d_fast]
    pub b_med: Vec<i16>,           // [d_med]
    pub a_med_q15: Vec<i16>,       // [d_med]
    pub b_slow: Vec<i16>,          // [d_slow]
    pub a_slow_q15: Vec<i16>,      // [d_slow]
    pub b_deep: Vec<i16>,          // [d_deep]
    pub a_deep_q15: Vec<i16>,      // [d_deep]
    pub b_ffn_gate: Vec<i16>,      // [2 * d_fast]
    pub b_ffn_up: Vec<i16>,        // [2 * d_fast]
    pub b_ffn_down: Vec<i16>,      // [d_fast]
    pub b_byte_head: Vec<i16>,     // [256]

    // Fixed associative projections (DeltaNet Q/K/V/O + recurrent inner mixes)
    pub w_dq: Vec<i16>,            // [32 * d_fast]
    pub w_dk: Vec<i16>,            // [32 * d_fast]
    pub w_dv: Vec<i16>,            // [32 * d_fast]
    pub w_do: Vec<i16>,            // [d_fast * 32]
    pub w_med_in: Vec<i16>,        // [d_med * d_med]
    pub w_slow_in: Vec<i16>,       // [d_slow * d_slow]
    pub w_deep_in: Vec<i16>,       // [d_deep * d_deep]

    // 4-Tier Benna-Fusi Cascade plastic slabs (all trainable matrices!)
    pub cas_conv_proj: Cascade4Slab,    // [d_fast * 128]
    pub cas_fast_in: Cascade4Slab,      // [d_fast * d_fast]
    pub cas_ffn_gate: Cascade4Slab,     // [2*d_fast * d_fast]
    pub cas_ffn_up: Cascade4Slab,       // [2*d_fast * d_fast]
    pub cas_ffn_down: Cascade4Slab,     // [d_fast * 2*d_fast]
    pub cas_byte_head: Cascade4Slab,    // [256 * d_fast]
    pub cas_sens_fast: Cascade4Slab,    // [d_fast * 64]
    pub cas_fast_to_med: Cascade4Slab,  // [d_med * d_fast]
    pub cas_med_to_fast: Cascade4Slab,  // [d_fast * d_med]
    pub cas_med_to_slow: Cascade4Slab,  // [d_slow * d_med]
    pub cas_slow_to_med: Cascade4Slab,  // [d_med * d_slow]
    pub cas_slow_to_deep: Cascade4Slab, // [d_deep * d_slow]
    pub cas_deep_to_slow: Cascade4Slab, // [d_slow * d_deep]

    // SparseMoE expert banks (`@med` and `@slow`)
    pub med_experts_up: Vec<Vec<i16>>,
    pub med_experts_down: Vec<Vec<i16>>,
    pub slow_experts_up: Vec<Vec<i16>>,
    pub slow_experts_down: Vec<Vec<i16>>,
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn symmetric_i16(&mut self, radius: i32) -> i16 {
        let r = radius.max(1) as u64;
        let span = 2 * r + 1;
        ((self.next_u64() % span) as i64 - (r as i64)) as i16
    }
}

fn init_matrix(rng: &mut SplitMix64, len: usize, radius: i32) -> Vec<i16> {
    (0..len).map(|_| rng.symmetric_i16(radius)).collect()
}

fn init_s4_decays(dim: usize, lo_q15: i32, hi_q15: i32) -> Vec<i16> {
    let span = (hi_q15 - lo_q15).max(1);
    let denom = dim.saturating_sub(1).max(1) as i32;
    (0..dim)
        .map(|i| (lo_q15 + (span * (i as i32)) / denom).clamp(0, 32600) as i16)
        .collect()
}

/// Exact tabula-rasa deterministic initialization (ZERO offline text injection!).
/// Uses exact integer muP init radii (`1/sqrt(fan_in)` for hidden, `1/d_fast` for readout).
pub fn init_wmind04_tabula_rasa(resident_id: u32, name: &str, cfg: Wmind04Config) -> Wmind04Checkpoint {
    let mut rng = SplitMix64(cfg.seed ^ ((resident_id as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)));
    let df = cfg.d_fast;
    let dff = cfg.d_ffn();
    let dm = cfg.d_med;
    let ds = cfg.d_slow;
    let dd = cfg.d_deep;
    let de = cfg.d_expert;

    let hid_init = |fan_in: usize| -> i32 {
        let fi = (fan_in as i32).max(128);
        // 192 * sqrt(128 / fan_in) -> 192 at 128, 136 at 256, 96 at 512
        let ratio = (134_217_728i32 / fi).max(1) as u32;
        let mut r = 0u32;
        for k in 0..16u32 {
            let cand = r | (1u32 << (15 - k));
            if cand.saturating_mul(cand) <= ratio {
                r = cand;
            }
        }
        let sc_q12 = ((r as i32) * 4).clamp(1, 4096);
        ((192 * sc_q12) >> 12).max(24)
    };
    let hid_clamp = |base: i32, fan_in: usize| -> i16 {
        let fi = (fan_in as i32).max(128);
        let ratio = (134_217_728i32 / fi).max(1) as u32;
        let mut r = 0u32;
        for k in 0..16u32 {
            let cand = r | (1u32 << (15 - k));
            if cand.saturating_mul(cand) <= ratio {
                r = cand;
            }
        }
        let sc_q12 = ((r as i32) * 4).clamp(1, 4096);
        ((base * sc_q12) >> 12).clamp(64, 4096) as i16
    };

    let byte_embed = init_matrix(&mut rng, BYTE_VOCAB * df, 1024);
    let conv_embed = init_matrix(&mut rng, FAST_CONV_TAPS * BYTE_VOCAB * FAST_CONV_DIM, 1024);
    let w_conv_proj = init_matrix(&mut rng, df * FAST_CONV_IN_DIM, hid_init(FAST_CONV_IN_DIM));
    let w_fast_in = init_matrix(&mut rng, df * df, hid_init(df));
    let w_dq = init_matrix(&mut rng, DELTANET_KV_DIM * df, hid_init(df));
    let w_dk = init_matrix(&mut rng, DELTANET_KV_DIM * df, hid_init(df));
    let w_dv = init_matrix(&mut rng, DELTANET_KV_DIM * df, hid_init(df));
    let w_do = init_matrix(&mut rng, df * DELTANET_KV_DIM, 192);
    let w_ffn_gate = init_matrix(&mut rng, dff * df, hid_init(df));
    let w_ffn_up = init_matrix(&mut rng, dff * df, hid_init(df));
    let w_ffn_down = init_matrix(&mut rng, df * dff, hid_init(dff));
    // Zero-init readout head (exact muP readout init = 0 -> uniform 8.0 bpb at Day 0!)
    let w_byte_head = vec![0i16; BYTE_VOCAB * df];
    let w_sens_fast = init_matrix(&mut rng, df * SENSORY_FLAT_DIM, 128);

    let w_fast_to_med = init_matrix(&mut rng, dm * df, hid_init(df));
    let w_med_to_fast = init_matrix(&mut rng, df * dm, hid_init(dm) / 2);
    let w_med_in = init_matrix(&mut rng, dm * dm, hid_init(dm));
    let w_med_to_slow = init_matrix(&mut rng, ds * dm, hid_init(dm));
    // ReZero-gentle top-down residual gates (`slow -> med`, `deep -> slow`)
    let w_slow_to_med = init_matrix(&mut rng, dm * ds, 32);
    let w_slow_in = init_matrix(&mut rng, ds * ds, hid_init(ds));
    let w_slow_to_deep = init_matrix(&mut rng, dd * ds, hid_init(ds));
    let w_deep_to_slow = init_matrix(&mut rng, ds * dd, 32);
    let w_deep_in = init_matrix(&mut rng, dd * dd, hid_init(dd));

    let med_experts_up = (0..cfg.num_med_experts)
        .map(|_| init_matrix(&mut rng, de * dm, hid_init(dm)))
        .collect();
    let med_experts_down = (0..cfg.num_med_experts)
        .map(|_| init_matrix(&mut rng, dm * de, hid_init(de)))
        .collect();
    let slow_experts_up = (0..cfg.num_slow_experts)
        .map(|_| init_matrix(&mut rng, de * ds, hid_init(ds)))
        .collect();
    let slow_experts_down = (0..cfg.num_slow_experts)
        .map(|_| init_matrix(&mut rng, ds * de, hid_init(de)))
        .collect();

    let r_bh = ((1024 * 128) / (df as i32).max(128)).clamp(128, 1024) as i16;
    Wmind04Checkpoint {
        resident_id,
        name: name.to_string(),
        cfg,
        days_lived: 0,
        lived_bytes_total: 0,
        citations: Vec::new(),
        byte_embed,
        conv_embed,
        b_fast: vec![0i16; df],
        a_fast_q15: init_s4_decays(df, 16384, 31200),
        b_med: vec![0i16; dm],
        a_med_q15: init_s4_decays(dm, 20480, 31744),
        b_slow: vec![0i16; ds],
        a_slow_q15: init_s4_decays(ds, 24576, 32000),
        b_deep: vec![0i16; dd],
        a_deep_q15: init_s4_decays(dd, 26624, 32256),
        b_ffn_gate: vec![0i16; dff],
        b_ffn_up: vec![0i16; dff],
        b_ffn_down: vec![0i16; df],
        b_byte_head: vec![0i16; BYTE_VOCAB],
        w_dq,
        w_dk,
        w_dv,
        w_do,
        w_med_in,
        w_slow_in,
        w_deep_in,
        cas_conv_proj: Cascade4Slab::from_init_weights(&w_conv_proj, 1024),
        cas_fast_in: Cascade4Slab::from_init_weights(&w_fast_in, hid_clamp(1024, df)),
        cas_ffn_gate: Cascade4Slab::from_init_weights(&w_ffn_gate, hid_clamp(1024, df)),
        cas_ffn_up: Cascade4Slab::from_init_weights(&w_ffn_up, hid_clamp(1024, df)),
        cas_ffn_down: Cascade4Slab::from_init_weights(&w_ffn_down, hid_clamp(1024, dff)),
        cas_byte_head: Cascade4Slab::from_init_weights(&w_byte_head, r_bh),
        cas_sens_fast: Cascade4Slab::from_init_weights(&w_sens_fast, 1024),
        cas_fast_to_med: Cascade4Slab::from_init_weights(&w_fast_to_med, hid_clamp(1024, df)),
        cas_med_to_fast: Cascade4Slab::from_init_weights(&w_med_to_fast, hid_clamp(1024, dm)),
        cas_med_to_slow: Cascade4Slab::from_init_weights(&w_med_to_slow, hid_clamp(1024, dm)),
        cas_slow_to_med: Cascade4Slab::from_init_weights(&w_slow_to_med, hid_clamp(256, ds)),
        cas_slow_to_deep: Cascade4Slab::from_init_weights(&w_slow_to_deep, hid_clamp(1024, ds)),
        cas_deep_to_slow: Cascade4Slab::from_init_weights(&w_deep_to_slow, hid_clamp(256, dd)),
        med_experts_up,
        med_experts_down,
        slow_experts_up,
        slow_experts_down,
    }
}

/// Standard IEEE 802.3 CRC32 (bit-exact pure-integer).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

fn push_u16(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_i32(buf: &mut Vec<u8>, v: i32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_i16_vec(buf: &mut Vec<u8>, vs: &[i16]) {
    push_u32(buf, vs.len() as u32);
    buf.reserve(vs.len() * 2);
    for &v in vs {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}
fn push_i8_vec(buf: &mut Vec<u8>, vs: &[i8]) {
    push_u32(buf, vs.len() as u32);
    buf.reserve(vs.len());
    for &v in vs {
        buf.push(v as u8);
    }
}
fn push_cascade(buf: &mut Vec<u8>, c: &Cascade4Slab) {
    buf.extend_from_slice(&c.clamp_abs.to_le_bytes());
    push_i16_vec(buf, &c.u0);
    push_i16_vec(buf, &c.u1);
    push_i16_vec(buf, &c.u2);
    push_i16_vec(buf, &c.u3);
    push_i8_vec(buf, &c.rem0);
    push_i8_vec(buf, &c.rem1);
    push_i8_vec(buf, &c.rem2);
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "WMIND04 offset overflow".to_string())?;
        if end > self.data.len() {
            return Err(format!(
                "WMIND04 truncated at byte {} (need {n}, len {})",
                self.pos,
                self.data.len()
            ));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u16(&mut self) -> Result<u16, String> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }
    fn i16(&mut self) -> Result<i16, String> {
        let s = self.take(2)?;
        Ok(i16::from_le_bytes([s[0], s[1]]))
    }
    fn u32(&mut self) -> Result<u32, String> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn i32(&mut self) -> Result<i32, String> {
        let s = self.take(4)?;
        Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn u64(&mut self) -> Result<u64, String> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }
    fn i16_vec(&mut self, expected: Option<usize>) -> Result<Vec<i16>, String> {
        let n = self.u32()? as usize;
        if let Some(exp) = expected {
            if n != exp {
                return Err(format!("WMIND04 i16 slab len {n} != expected {exp}"));
            }
        }
        let raw = self.take(n.saturating_mul(2))?;
        let mut out = Vec::with_capacity(n);
        for c in raw.chunks_exact(2) {
            out.push(i16::from_le_bytes([c[0], c[1]]));
        }
        Ok(out)
    }
    fn i8_vec(&mut self, expected: usize) -> Result<Vec<i8>, String> {
        let n = self.u32()? as usize;
        if n != expected {
            return Err(format!("WMIND04 i8 slab len {n} != expected {expected}"));
        }
        let raw = self.take(n)?;
        Ok(raw.iter().map(|&b| b as i8).collect())
    }
    fn cascade(&mut self, expected: usize) -> Result<Cascade4Slab, String> {
        let clamp_abs = self.i16()?;
        if clamp_abs <= 0 {
            return Err(format!("WMIND04 invalid cascade clamp_abs {clamp_abs}"));
        }
        let u0 = self.i16_vec(Some(expected))?;
        let u1 = self.i16_vec(Some(expected))?;
        let u2 = self.i16_vec(Some(expected))?;
        let u3 = self.i16_vec(Some(expected))?;
        let rem0 = self.i8_vec(expected)?;
        let rem1 = self.i8_vec(expected)?;
        let rem2 = self.i8_vec(expected)?;
        Ok(Cascade4Slab {
            u0,
            u1,
            u2,
            u3,
            rem0,
            rem1,
            rem2,
            clamp_abs,
        })
    }
}

/// Encode a `Wmind04Checkpoint` into canonical `WMIND04\0` binary format with IEEE CRC32 footer.
pub fn encode_wmind04_slabs(ckpt: &Wmind04Checkpoint) -> Vec<u8> {
    encode_wmind04_with_prefix(ckpt, &[])
}

fn encode_wmind04_with_prefix(ckpt: &Wmind04Checkpoint, prefix: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ckpt.cfg.total_params() * 3 + 4096 + prefix.len());
    out.extend_from_slice(prefix);
    out.extend_from_slice(WMIND04_MAGIC);
    push_u32(&mut out, WMIND04_SLAB_VERSION);
    push_u32(&mut out, WMIND04_SLAB_SUBFORMAT);
    push_u32(&mut out, ckpt.resident_id);
    let name_bytes = ckpt.name.as_bytes();
    push_u32(&mut out, name_bytes.len() as u32);
    out.extend_from_slice(name_bytes);

    push_u32(&mut out, ckpt.cfg.d_fast as u32);
    push_u32(&mut out, ckpt.cfg.d_med as u32);
    push_u32(&mut out, ckpt.cfg.d_slow as u32);
    push_u32(&mut out, ckpt.cfg.d_deep as u32);
    push_u32(&mut out, ckpt.cfg.d_expert as u32);
    push_u32(&mut out, ckpt.cfg.num_med_experts as u32);
    push_u32(&mut out, ckpt.cfg.num_slow_experts as u32);
    push_i32(&mut out, ckpt.cfg.theta_chunk_q12);
    push_u64(&mut out, ckpt.cfg.seed);

    push_u32(&mut out, ckpt.days_lived);
    push_u64(&mut out, ckpt.lived_bytes_total);
    push_u32(&mut out, ckpt.citations.len() as u32);
    for &(vol, page, zone) in &ckpt.citations {
        push_u16(&mut out, vol);
        push_u16(&mut out, page);
        push_u16(&mut out, zone);
    }

    push_i16_vec(&mut out, &ckpt.byte_embed);
    push_i16_vec(&mut out, &ckpt.conv_embed);
    push_i16_vec(&mut out, &ckpt.b_fast);
    push_i16_vec(&mut out, &ckpt.a_fast_q15);
    push_i16_vec(&mut out, &ckpt.b_med);
    push_i16_vec(&mut out, &ckpt.a_med_q15);
    push_i16_vec(&mut out, &ckpt.b_slow);
    push_i16_vec(&mut out, &ckpt.a_slow_q15);
    push_i16_vec(&mut out, &ckpt.b_deep);
    push_i16_vec(&mut out, &ckpt.a_deep_q15);
    push_i16_vec(&mut out, &ckpt.b_ffn_gate);
    push_i16_vec(&mut out, &ckpt.b_ffn_up);
    push_i16_vec(&mut out, &ckpt.b_ffn_down);
    push_i16_vec(&mut out, &ckpt.b_byte_head);

    push_i16_vec(&mut out, &ckpt.w_dq);
    push_i16_vec(&mut out, &ckpt.w_dk);
    push_i16_vec(&mut out, &ckpt.w_dv);
    push_i16_vec(&mut out, &ckpt.w_do);
    push_i16_vec(&mut out, &ckpt.w_med_in);
    push_i16_vec(&mut out, &ckpt.w_slow_in);
    push_i16_vec(&mut out, &ckpt.w_deep_in);

    push_cascade(&mut out, &ckpt.cas_conv_proj);
    push_cascade(&mut out, &ckpt.cas_fast_in);
    push_cascade(&mut out, &ckpt.cas_ffn_gate);
    push_cascade(&mut out, &ckpt.cas_ffn_up);
    push_cascade(&mut out, &ckpt.cas_ffn_down);
    push_cascade(&mut out, &ckpt.cas_byte_head);
    push_cascade(&mut out, &ckpt.cas_sens_fast);
    push_cascade(&mut out, &ckpt.cas_fast_to_med);
    push_cascade(&mut out, &ckpt.cas_med_to_fast);
    push_cascade(&mut out, &ckpt.cas_med_to_slow);
    push_cascade(&mut out, &ckpt.cas_slow_to_med);
    push_cascade(&mut out, &ckpt.cas_slow_to_deep);
    push_cascade(&mut out, &ckpt.cas_deep_to_slow);

    push_u32(&mut out, ckpt.med_experts_up.len() as u32);
    for ex in &ckpt.med_experts_up {
        push_i16_vec(&mut out, ex);
    }
    push_u32(&mut out, ckpt.med_experts_down.len() as u32);
    for ex in &ckpt.med_experts_down {
        push_i16_vec(&mut out, ex);
    }
    push_u32(&mut out, ckpt.slow_experts_up.len() as u32);
    for ex in &ckpt.slow_experts_up {
        push_i16_vec(&mut out, ex);
    }
    push_u32(&mut out, ckpt.slow_experts_down.len() as u32);
    for ex in &ckpt.slow_experts_down {
        push_i16_vec(&mut out, ex);
    }

    // The inner WMIND04, including its checksum, is unchanged.
    let crc = crc32_ieee(&out[prefix.len()..]);
    push_u32(&mut out, crc);
    out
}

/// Fail-closed decoder verifying magic, version, IEEE CRC32, dimensions, and S4 decay bounds.
pub fn decode_wmind04_slabs(bytes: &[u8]) -> Result<Wmind04Checkpoint, String> {
    if bytes.len() < 20 {
        return Err("WMIND04 file too short".into());
    }
    if &bytes[0..8] != WMIND04_MAGIC {
        return Err("WMIND04 bad magic".into());
    }
    let payload_len = bytes.len() - 4;
    let stored_crc = u32::from_le_bytes([
        bytes[payload_len],
        bytes[payload_len + 1],
        bytes[payload_len + 2],
        bytes[payload_len + 3],
    ]);
    let calc_crc = crc32_ieee(&bytes[..payload_len]);
    if stored_crc != calc_crc {
        return Err(format!(
            "WMIND04 CRC32 mismatch (stored={stored_crc:#010x} != calc={calc_crc:#010x})"
        ));
    }

    let mut r = Reader {
        data: &bytes[..payload_len],
        pos: 8,
    };
    let ver = r.u32()?;
    let sub = r.u32()?;
    if ver != WMIND04_SLAB_VERSION || sub != WMIND04_SLAB_SUBFORMAT {
        return Err(format!("WMIND04 unsupported version/subformat ({ver}/{sub})"));
    }
    let resident_id = r.u32()?;
    let name_len = r.u32()? as usize;
    let name = std::str::from_utf8(r.take(name_len)?)
        .map_err(|e| format!("WMIND04 invalid utf8 name: {e}"))?
        .to_string();

    let cfg = Wmind04Config {
        d_fast: r.u32()? as usize,
        d_med: r.u32()? as usize,
        d_slow: r.u32()? as usize,
        d_deep: r.u32()? as usize,
        d_expert: r.u32()? as usize,
        num_med_experts: r.u32()? as usize,
        num_slow_experts: r.u32()? as usize,
        theta_chunk_q12: r.i32()?,
        seed: r.u64()?,
    };
    let df = cfg.d_fast;
    let dff = cfg.d_ffn();
    let dm = cfg.d_med;
    let ds = cfg.d_slow;
    let dd = cfg.d_deep;
    let de = cfg.d_expert;

    let days_lived = r.u32()?;
    let lived_bytes_total = r.u64()?;
    let n_cit = r.u32()? as usize;
    let mut citations = Vec::with_capacity(n_cit);
    for _ in 0..n_cit {
        let vol = r.u16()?;
        let page = r.u16()?;
        let zone = r.u16()?;
        if zone >= 15 {
            return Err(format!("WMIND04 fail-closed: sealed zone {zone} in citations"));
        }
        citations.push((vol, page, zone));
    }

    let byte_embed = r.i16_vec(Some(BYTE_VOCAB * df))?;
    let conv_embed = r.i16_vec(Some(FAST_CONV_TAPS * BYTE_VOCAB * FAST_CONV_DIM))?;
    let b_fast = r.i16_vec(Some(df))?;
    let a_fast_q15 = r.i16_vec(Some(df))?;
    let b_med = r.i16_vec(Some(dm))?;
    let a_med_q15 = r.i16_vec(Some(dm))?;
    let b_slow = r.i16_vec(Some(ds))?;
    let a_slow_q15 = r.i16_vec(Some(ds))?;
    let b_deep = r.i16_vec(Some(dd))?;
    let a_deep_q15 = r.i16_vec(Some(dd))?;
    for v in a_fast_q15
        .iter()
        .chain(&a_med_q15)
        .chain(&a_slow_q15)
        .chain(&a_deep_q15)
    {
        if *v < 0 || *v > 32600 {
            return Err(format!("WMIND04 S4 decay {v} outside [0, 32600]"));
        }
    }
    let b_ffn_gate = r.i16_vec(Some(dff))?;
    let b_ffn_up = r.i16_vec(Some(dff))?;
    let b_ffn_down = r.i16_vec(Some(df))?;
    let b_byte_head = r.i16_vec(Some(BYTE_VOCAB))?;

    let w_dq = r.i16_vec(Some(DELTANET_KV_DIM * df))?;
    let w_dk = r.i16_vec(Some(DELTANET_KV_DIM * df))?;
    let w_dv = r.i16_vec(Some(DELTANET_KV_DIM * df))?;
    let w_do = r.i16_vec(Some(df * DELTANET_KV_DIM))?;
    let w_med_in = r.i16_vec(Some(dm * dm))?;
    let w_slow_in = r.i16_vec(Some(ds * ds))?;
    let w_deep_in = r.i16_vec(Some(dd * dd))?;

    let cas_conv_proj = r.cascade(df * FAST_CONV_IN_DIM)?;
    let cas_fast_in = r.cascade(df * df)?;
    let cas_ffn_gate = r.cascade(dff * df)?;
    let cas_ffn_up = r.cascade(dff * df)?;
    let cas_ffn_down = r.cascade(df * dff)?;
    let cas_byte_head = r.cascade(BYTE_VOCAB * df)?;
    let cas_sens_fast = r.cascade(df * SENSORY_FLAT_DIM)?;
    let cas_fast_to_med = r.cascade(dm * df)?;
    let cas_med_to_fast = r.cascade(df * dm)?;
    let cas_med_to_slow = r.cascade(ds * dm)?;
    let cas_slow_to_med = r.cascade(dm * ds)?;
    let cas_slow_to_deep = r.cascade(dd * ds)?;
    let cas_deep_to_slow = r.cascade(ds * dd)?;

    let read_experts = |r: &mut Reader<'_>, cnt: usize, exp_len: usize| -> Result<Vec<Vec<i16>>, String> {
        let n = r.u32()? as usize;
        if n != cnt {
            return Err(format!("WMIND04 expert count {n} != {cnt}"));
        }
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(r.i16_vec(Some(exp_len))?);
        }
        Ok(v)
    };
    let med_experts_up = read_experts(&mut r, cfg.num_med_experts, de * dm)?;
    let med_experts_down = read_experts(&mut r, cfg.num_med_experts, dm * de)?;
    let slow_experts_up = read_experts(&mut r, cfg.num_slow_experts, de * ds)?;
    let slow_experts_down = read_experts(&mut r, cfg.num_slow_experts, ds * de)?;

    if r.pos != payload_len {
        return Err(format!(
            "WMIND04 trailing bytes: consumed {} of {}",
            r.pos, payload_len
        ));
    }

    Ok(Wmind04Checkpoint {
        resident_id,
        name,
        cfg,
        days_lived,
        lived_bytes_total,
        citations,
        byte_embed,
        conv_embed,
        b_fast,
        a_fast_q15,
        b_med,
        a_med_q15,
        b_slow,
        a_slow_q15,
        b_deep,
        a_deep_q15,
        b_ffn_gate,
        b_ffn_up,
        b_ffn_down,
        b_byte_head,
        w_dq,
        w_dk,
        w_dv,
        w_do,
        w_med_in,
        w_slow_in,
        w_deep_in,
        cas_conv_proj,
        cas_fast_in,
        cas_ffn_gate,
        cas_ffn_up,
        cas_ffn_down,
        cas_byte_head,
        cas_sens_fast,
        cas_fast_to_med,
        cas_med_to_fast,
        cas_med_to_slow,
        cas_slow_to_med,
        cas_slow_to_deep,
        cas_deep_to_slow,
        med_experts_up,
        med_experts_down,
        slow_experts_up,
        slow_experts_down,
    })
}

/// Atomically persist a `Wmind04Checkpoint` via tmp-file + rename, returning `(bytes_len, fnv1a_hash)`.
pub fn save_wmind04_slabs_atomic(ckpt: &Wmind04Checkpoint, path: &Path) -> Result<(usize, u64), String> {
    write_checkpoint_atomic(&encode_wmind04_slabs(ckpt), path)
}

/// Keep scripted development artifacts out of the live WMIND04 decoder.
/// The outer magic is a format discriminator, not authenticated provenance.
pub fn save_wmind04_development_atomic(
    ckpt: &Wmind04Checkpoint,
    path: &Path,
) -> Result<(usize, u64), String> {
    write_checkpoint_atomic(&encode_wmind04_with_prefix(ckpt, WMIND04_DEVELOPMENT_MAGIC), path)
}

fn write_checkpoint_atomic(bytes: &[u8], path: &Path) -> Result<(usize, u64), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
    }
    let h = crate::fnv1a_64(bytes);
    let tmp = path.with_extension("wmind.tmp");
    fs::write(&tmp, bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), path.display()))?;
    Ok((bytes.len(), h))
}

/// Load and fail-closed verify a `WMIND04` checkpoint from disk.
pub fn load_wmind04_slabs(path: &Path) -> Result<Wmind04Checkpoint, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    decode_wmind04_slabs(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn development_archive_retains_canonical_payload_but_is_not_a_live_checkpoint() {
        let cfg = Wmind04Config {
            d_fast: 8, d_med: 8, d_slow: 8, d_deep: 8, d_expert: 8,
            num_med_experts: 2, num_slow_experts: 2,
            ..Wmind04Config::scale_default(2026, 10240)
        };
        let mut ckpt = init_wmind04_tabula_rasa(0, "Development", cfg);
        ckpt.days_lived = 2;
        let path = std::env::temp_dir().join(format!(
            "wrela_development_checkpoint_{}",
            std::process::id(),
        ));
        let archive = path.join("vesper.scripted-development.wmind");
        let renamed = path.join("resident_0_hearth.wmind");
        let (written, hash) = save_wmind04_development_atomic(&ckpt, &archive).unwrap();
        fs::rename(&archive, &renamed).unwrap();
        let stored = fs::read(&renamed).unwrap();
        assert_eq!(written, stored.len());
        assert_eq!(hash, crate::fnv1a_64(&stored));
        assert_eq!(load_wmind04_slabs(&renamed).unwrap_err(), "WMIND04 bad magic");
        let payload = stored.strip_prefix(WMIND04_DEVELOPMENT_MAGIC).unwrap();
        assert_eq!(&payload[..8], WMIND04_MAGIC);
        assert_eq!(payload, encode_wmind04_slabs(&ckpt));

        // The same loader and pathname accept genuine raw WMIND04.
        save_wmind04_slabs_atomic(&ckpt, &renamed).unwrap();
        assert_eq!(load_wmind04_slabs(&renamed).unwrap(), ckpt);
        fs::remove_dir_all(&path).unwrap();
    }

    #[test]
    fn wmind04_pure_binary_roundtrip_and_crc_fail_closed() {
        let cfg = Wmind04Config::scale_default(2026, 10240);
        let mut ckpt = init_wmind04_tabula_rasa(0, "TestResident", cfg);
        ckpt.days_lived = 3;
        ckpt.lived_bytes_total = 12345;
        ckpt.citations.push((1, 2, 0));
        let raw = encode_wmind04_slabs(&ckpt);
        assert_eq!(&raw[0..8], WMIND04_MAGIC);
        let dec = decode_wmind04_slabs(&raw).expect("decode clean WMIND04");
        assert_eq!(dec, ckpt);

        let mut tampered = raw.clone();
        tampered[24] ^= 0x5A;
        assert!(decode_wmind04_slabs(&tampered).is_err());
    }
}
