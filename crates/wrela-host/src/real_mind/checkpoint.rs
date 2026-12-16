//! Pure-Integer Fail-Closed `WMIND01` Binary Checkpoint Persistence (`#378`).
//!
//! Serializes and restores a complete `RealMindDialogueResident` (including `MindConfig` across
//! `default_verified` 3.25M / `scale_4m` / `scale_16m` 22.57M, full `PureIntBackbone` weights +
//! `2*E8` codes/scales/master + recurrent SSM state, occupied `EpisodicSemanticMemory` slots +
//! LSH planes + `ReplayEpisode` buffer, `EPropEligibility`, sparse bit-exact `SleepBpttState`
//! momentum, learned acoustic vocabulary `sym_to_vocab`/`vocab_to_sym`/`observed_seq_len`, and
//! the resident's private `KBank` concept library) with a trailing pure-integer IEEE CRC32.
//!
//! ZERO `f32`/`f64`, ZERO external dependencies, strictly fail-closed on magic/version/bounds/CRC!

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::real_mind::backbone::{
    clamp_i16, decode_2e8_shell_index, quantize_2e8_shell_index, E8Expert, E8QuantizedMatrix,
    MindConfig, PureIntBackbone, SsmMoeLayer, E8_SHELL_CODEBOOK_MAX, GRID_CELLS, GRID_COLORS,
    MAX_POS_LEN, MOTOR_DIM, S4_DECAY_MAX_Q15, SENSORY_FLAT_DIM,
};
use crate::real_mind::byte_latent::{
    BennaFusiCascade4, ByteLatentBackbone, ByteLatentConfig, BYTE_VOCAB, DELTANET_KV_DIM,
    FAST_CONV_DIM, FAST_CONV_IN_DIM, FAST_CONV_TAPS,
};
use crate::real_mind::causal_discovery::crc32_pure_int;
use crate::real_mind::dialogue_adapter::RealMindDialogueResident;
use crate::real_mind::embodied_life::{
    EmbodiedLifeJournal, JournalEpisode, SensoriumSourceTag, MAX_JOURNAL_EPISODES,
    SEALED_EVAL_ZONE_ID,
};
use crate::real_mind::episodic_memory::{
    EpisodicSemanticMemory, MemorySlot, ReplayEpisode, ReplayTarget, ReplayTick, NUM_LSH_BUCKETS,
};
use crate::real_mind::eprop_bptt::{EPropEligibility, LayerMomentum, SleepBpttState};
use crate::real_mind::kbank_mcts::KBank;
use crate::real_mind::BlanketEnforcedResident;

/// Canonical 8-byte magic header for full training `.wmind` checkpoint files (`WMIND01\0`).
pub const WMIND_MAGIC: &[u8; 8] = b"WMIND01\0";
const WMIND_VERSION: u32 = 1;

/// Canonical 8-byte magic header for compact packed `2*E8` inference `.wmind` checkpoint files
/// (`WMIND02\0` — omits dense `i16` master weights & BPTT momenta so `500M` fits in `~88 MiB` and
/// `2B` fits in `~316 MiB` on Apple M4 16 GB!). Locked `#477`/`#478`.
pub const WMIND02_MAGIC: &[u8; 8] = b"WMIND02\0";
const WMIND02_VERSION: u32 = 2;

/// Canonical 8-byte magic header for Wave 3 Byte-Latent + Embodied Life `.wmind` checkpoint files
/// (`WMIND03\0` — backwards-compatible superset of `WMIND02` carrying `ByteLatentBackbone` +
/// private `EmbodiedLifeJournal` + IEEE CRC32).
/// Supports decoding legacy M14 `version = 3` (e.g. `.wrela-checkpoints/village_raised/*.wmind`)
/// AND encoding/decoding M15 `version = 4` (8-tap conv + gated bilinear FFN + associative DeltaNet).
pub const WMIND03_MAGIC: &[u8; 8] = b"WMIND03\0";
const WMIND03_LEGACY_VERSION: u32 = 3;
const WMIND03_VERSION: u32 = 4;

/// Canonical 8-byte magic header for Wave 3 Track 2b (`#551`) Pure-Wrela 4-Clock + 4-Tier
/// Benna-Fusi Cascade `.wmind` checkpoint files (`WMIND04\0` — persists full 4-tier `(u0,u1,u2,u3)`
/// plastic cascade state in `ExactE8I8` mode and compact 1-bit `2*E8` shell in `PackedE8Shell1Bit`
/// mode, with IEEE CRC32 and 100% transparent backwards compatibility with `WMIND01`/`02`/`03`!).
pub const WMIND04_MAGIC: &[u8; 8] = b"WMIND04\0";
const WMIND04_VERSION: u32 = 4;

/// Compact `2*E8` packing mode for `WMIND02` checkpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Wmind02PackMode {
    /// Lossless `0-LSB` exact `(q: i8, scales: u16)` `2*E8` weights (`1.25 B/weight`, omits `master` & BPTT momenta).
    ExactE8I8 = 0,
    /// Ultra-compact `1.01 bits/weight` 241-point Conway-Sloane `2*E8` first-shell codebook + per-row `u16` scale
    /// (`~88 MiB` at `500M`, `~316 MiB` at `2B`; 100% valid `2*E8` points!).
    PackedE8Shell1Bit = 1,
}

impl Wmind02PackMode {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Wmind02PackMode::ExactE8I8),
            1 => Ok(Wmind02PackMode::PackedE8Shell1Bit),
            _ => Err(format!("WMIND02 unsupported pack_mode {v}")),
        }
    }
}

struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn new(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn bytes_lp(&mut self, b: &[u8]) {
        self.u32(b.len() as u32);
        self.buf.extend_from_slice(b);
    }

    fn vec_i8(&mut self, v: &[i8]) {
        self.u32(v.len() as u32);
        self.buf.reserve(v.len());
        for &x in v {
            self.buf.push(x as u8);
        }
    }

    fn vec_u16(&mut self, v: &[u16]) {
        self.u32(v.len() as u32);
        self.buf.reserve(v.len() * 2);
        for &x in v {
            self.buf.extend_from_slice(&x.to_le_bytes());
        }
    }

    fn vec_i16(&mut self, v: &[i16]) {
        self.u32(v.len() as u32);
        self.buf.reserve(v.len() * 2);
        for &x in v {
            self.buf.extend_from_slice(&x.to_le_bytes());
        }
    }

    fn vec_i32(&mut self, v: &[i32]) {
        self.u32(v.len() as u32);
        self.buf.reserve(v.len() * 4);
        for &x in v {
            self.buf.extend_from_slice(&x.to_le_bytes());
        }
    }

    fn vec_u64(&mut self, v: &[u64]) {
        self.u32(v.len() as u32);
        self.buf.reserve(v.len() * 8);
        for &x in v {
            self.buf.extend_from_slice(&x.to_le_bytes());
        }
    }

    /// Compact sparse encoding for `Vec<i32>` momentum buffers (zero overhead when zero, 100%
    /// bit-exact when non-zero!).
    fn sparse_vec_i32(&mut self, v: &[i32]) {
        self.u32(v.len() as u32);
        let nnz = v.iter().filter(|&&x| x != 0).count();
        self.u32(nnz as u32);
        self.buf.reserve(nnz * 8);
        for (idx, &x) in v.iter().enumerate() {
            if x != 0 {
                self.u32(idx as u32);
                self.i32(x);
            }
        }
    }

    fn e8_mat(&mut self, m: &E8QuantizedMatrix) {
        self.u32(m.rows as u32);
        self.u32(m.cols as u32);
        self.vec_i8(&m.q);
        self.vec_u16(&m.scales);
        if m.master.len() == m.q.len() {
            self.vec_i16(&m.master);
        } else {
            // Reconstruct master on the fly if saving an inference-packed matrix as WMIND01
            let mut reconstructed = vec![0i16; m.q.len()];
            for b in 0..(m.q.len() / 8) {
                let sc = m.scales[b] as i32;
                let base = b * 8;
                for k in 0..8 {
                    reconstructed[base + k] = clamp_i16(((m.q[base + k] as i32) * sc) >> 1);
                }
            }
            self.vec_i16(&reconstructed);
        }
    }

    fn e8_mat_wmind02(&mut self, m: &E8QuantizedMatrix, mode: Wmind02PackMode) {
        self.u32(m.rows as u32);
        self.u32(m.cols as u32);
        match mode {
            Wmind02PackMode::ExactE8I8 => {
                self.vec_i8(&m.q);
                self.vec_u16(&m.scales);
            }
            Wmind02PackMode::PackedE8Shell1Bit => {
                let row_blocks = m.cols / 8;
                let mut row_scales = Vec::with_capacity(m.rows);
                let mut shell_indices = Vec::with_capacity(m.rows * row_blocks);
                for r in 0..m.rows {
                    // Compute exact per-row Q10 scale strictly from dequantized `2*E8` weights
                    let mut sum_abs: i64 = 0;
                    for bi in 0..row_blocks {
                        let b = r * row_blocks + bi;
                        let sc = m.scales[b] as i64;
                        let base = b * 8;
                        for k in 0..8 {
                            let w = ((m.q[base + k] as i64) * sc) >> 1;
                            sum_abs += w.abs();
                        }
                    }
                    // L2-optimal per-row Q10 scale for unit-RMS `2*E8` first-shell (`||q/2||^2 = 2`,
                    // per-coord RMS = 0.5 -> optimal scale ≈ 2.5 * mean(|w|))!
                    let row_sc =
                        ((sum_abs * 5) / (2 * m.cols.max(1) as i64)).clamp(1, u16::MAX as i64)
                            as u16;
                    row_scales.push(row_sc);
                    for bi in 0..row_blocks {
                        let b = r * row_blocks + bi;
                        let sc = m.scales[b] as i32;
                        let base = b * 8;
                        let mut src = [0i16; 8];
                        for k in 0..8 {
                            src[k] = clamp_i16(((m.q[base + k] as i32) * sc) >> 1);
                        }
                        shell_indices.push(quantize_2e8_shell_index(&src, row_sc));
                    }
                }
                self.vec_u16(&row_scales);
                self.bytes_lp(&shell_indices);
            }
        }
    }

    fn memory_slot(&mut self, s: &MemorySlot) {
        self.u8(s.occupied as u8);
        self.vec_i16(&s.key);
        self.vec_i16(&s.value);
        self.i32(s.salience_q12);
        self.u64(s.tick);
        self.u8(s.bucket);
        self.u32(s.hit_count);
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err("WMIND01 unexpected EOF".into());
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn bytes_lp(&mut self) -> Result<&'a [u8], String> {
        let len = self.u32()? as usize;
        self.take(len)
    }

    fn string_lp(&mut self) -> Result<String, String> {
        let b = self.bytes_lp()?;
        String::from_utf8(b.to_vec()).map_err(|_| "WMIND01 invalid UTF-8".to_string())
    }

    fn vec_i8(&mut self) -> Result<Vec<i8>, String> {
        let len = self.u32()? as usize;
        let b = self.take(len)?;
        let mut out = Vec::with_capacity(len);
        for &x in b {
            out.push(x as i8);
        }
        Ok(out)
    }

    fn vec_u16(&mut self) -> Result<Vec<u16>, String> {
        let len = self.u32()? as usize;
        let b = self.take(len.checked_mul(2).ok_or("WMIND01 len overflow")?)?;
        let mut out = Vec::with_capacity(len);
        for chunk in b.chunks_exact(2) {
            out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        Ok(out)
    }

    fn vec_i16(&mut self) -> Result<Vec<i16>, String> {
        let len = self.u32()? as usize;
        let b = self.take(len.checked_mul(2).ok_or("WMIND01 len overflow")?)?;
        let mut out = Vec::with_capacity(len);
        for chunk in b.chunks_exact(2) {
            out.push(i16::from_le_bytes([chunk[0], chunk[1]]));
        }
        Ok(out)
    }

    fn vec_i32(&mut self) -> Result<Vec<i32>, String> {
        let len = self.u32()? as usize;
        let b = self.take(len.checked_mul(4).ok_or("WMIND01 len overflow")?)?;
        let mut out = Vec::with_capacity(len);
        for chunk in b.chunks_exact(4) {
            out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    fn vec_u64(&mut self) -> Result<Vec<u64>, String> {
        let len = self.u32()? as usize;
        let b = self.take(len.checked_mul(8).ok_or("WMIND01 len overflow")?)?;
        let mut out = Vec::with_capacity(len);
        for chunk in b.chunks_exact(8) {
            out.push(u64::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(out)
    }

    fn sparse_vec_i32(&mut self) -> Result<Vec<i32>, String> {
        let len = self.u32()? as usize;
        let nnz = self.u32()? as usize;
        if nnz > len {
            return Err("WMIND01 sparse nnz > len".into());
        }
        let mut out = vec![0i32; len];
        for _ in 0..nnz {
            let idx = self.u32()? as usize;
            let val = self.i32()?;
            if idx >= len {
                return Err("WMIND01 sparse idx out of bounds".into());
            }
            out[idx] = val;
        }
        Ok(out)
    }

    fn e8_mat(&mut self) -> Result<E8QuantizedMatrix, String> {
        let rows = self.u32()? as usize;
        let cols = self.u32()? as usize;
        let q = self.vec_i8()?;
        let scales = self.vec_u16()?;
        let master = self.vec_i16()?;
        let expected = rows.checked_mul(cols).ok_or("WMIND01 e8 dim overflow")?;
        if q.len() != expected || master.len() != expected || scales.len() * 8 != expected {
            return Err("WMIND01 e8 matrix size mismatch".into());
        }
        Ok(E8QuantizedMatrix {
            rows,
            cols,
            q,
            scales,
            master,
        })
    }

    fn e8_mat_wmind02(&mut self, mode: Wmind02PackMode) -> Result<E8QuantizedMatrix, String> {
        let rows = self.u32()? as usize;
        let cols = self.u32()? as usize;
        if cols % 8 != 0 {
            return Err("WMIND02 e8 cols must be multiple of 8".into());
        }
        let expected = rows.checked_mul(cols).ok_or("WMIND02 e8 dim overflow")?;
        let blocks = expected / 8;
        match mode {
            Wmind02PackMode::ExactE8I8 => {
                let q = self.vec_i8()?;
                let scales = self.vec_u16()?;
                if q.len() != expected || scales.len() != blocks {
                    return Err("WMIND02 exact e8 matrix size mismatch".into());
                }
                Ok(E8QuantizedMatrix::new_inference_packed(rows, cols, q, scales))
            }
            Wmind02PackMode::PackedE8Shell1Bit => {
                let row_scales = self.vec_u16()?;
                if row_scales.len() != rows {
                    return Err("WMIND02 row_scales length mismatch".into());
                }
                let shell_bytes = self.bytes_lp()?;
                if shell_bytes.len() != blocks {
                    return Err("WMIND02 shell_indices length mismatch".into());
                }
                let row_blocks = cols / 8;
                let mut q = vec![0i8; expected];
                let mut scales = vec![0u16; blocks];
                for r in 0..rows {
                    let rsc = row_scales[r];
                    for bi in 0..row_blocks {
                        let b = r * row_blocks + bi;
                        let idx = shell_bytes[b];
                        if idx > E8_SHELL_CODEBOOK_MAX {
                            return Err(format!("WMIND02 invalid 2*E8 shell index {idx} > {E8_SHELL_CODEBOOK_MAX}"));
                        }
                        let pt = decode_2e8_shell_index(idx);
                        q[b * 8..b * 8 + 8].copy_from_slice(&pt);
                        scales[b] = if idx == 0 { 0 } else { rsc };
                    }
                }
                Ok(E8QuantizedMatrix::new_inference_packed(rows, cols, q, scales))
            }
        }
    }

    fn memory_slot(&mut self) -> Result<MemorySlot, String> {
        let occupied = self.u8()? != 0;
        let key = self.vec_i16()?;
        let value = self.vec_i16()?;
        let salience_q12 = self.i32()?;
        let tick = self.u64()?;
        let bucket = self.u8()?;
        let hit_count = self.u32()?;
        Ok(MemorySlot {
            occupied,
            key,
            value,
            salience_q12,
            tick,
            bucket,
            hit_count,
        })
    }
}

fn write_mind_config(w: &mut Writer, cfg: &MindConfig) {
    w.u32(cfg.d_model as u32);
    w.u32(cfg.num_layers as u32);
    w.u32(cfg.num_experts as u32);
    w.u32(cfg.d_expert as u32);
    w.u32(cfg.vocab_size as u32);
    w.u32(cfg.mem_key_dim as u32);
    w.u32(cfg.mem_slots as u32);
    w.u32(cfg.semantic_slots as u32);
    w.u32(cfg.spatial_bases as u32);
    w.u64(cfg.seed);
}

fn read_mind_config(r: &mut Reader<'_>) -> Result<MindConfig, String> {
    Ok(MindConfig {
        d_model: r.u32()? as usize,
        num_layers: r.u32()? as usize,
        num_experts: r.u32()? as usize,
        d_expert: r.u32()? as usize,
        vocab_size: r.u32()? as usize,
        mem_key_dim: r.u32()? as usize,
        mem_slots: r.u32()? as usize,
        semantic_slots: r.u32()? as usize,
        spatial_bases: r.u32()? as usize,
        seed: r.u64()?,
    })
}

fn write_backbone(w: &mut Writer, b: &PureIntBackbone) {
    write_backbone_inner(w, b, None);
}

fn write_backbone_inner(w: &mut Writer, b: &PureIntBackbone, wmind02_mode: Option<Wmind02PackMode>) {
    write_mind_config(w, &b.cfg);
    w.vec_i16(&b.w_sens);
    w.vec_i16(&b.b_sens);
    w.vec_i16(&b.w_vel);
    w.vec_i16(&b.w_rel_q);
    w.vec_i16(&b.w_rel_k);
    w.vec_i16(&b.w_rel_out);
    w.vec_i16(&b.w_evid);
    w.vec_i16(&b.w_evid_gain);
    w.vec_i32(&b.prev_sensory);
    w.u8(b.has_prev_sensory as u8);
    w.u32(b.episode_tick);
    w.vec_i32(&b.spatial_evid_accum);
    w.vec_i16(&b.tok_embed);
    w.vec_i16(&b.pos_embed);
    w.vec_i16(&b.w_enc_in);
    w.vec_i16(&b.w_enc_rec);
    w.vec_i32(&b.a_enc_q15);
    w.u32(b.layers.len() as u32);
    for l in &b.layers {
        w.u32(l.d_model as u32);
        w.u32(l.num_experts as u32);
        w.u32(l.d_expert as u32);
        w.vec_i16(&l.w_a);
        w.vec_i32(&l.a_base_q15);
        w.vec_i16(&l.w_b);
        w.vec_i16(&l.w_c);
        w.vec_i16(&l.w_gate);
        w.vec_i16(&l.d_skip);
        w.vec_i16(&l.b_ssm);
        w.vec_i32(&l.h_state);
        w.vec_i16(&l.w_router);
        w.vec_i16(&l.b_router);
        w.u32(l.experts.len() as u32);
        for ex in &l.experts {
            if let Some(mode) = wmind02_mode {
                w.e8_mat_wmind02(&ex.w_up, mode);
                w.vec_i16(&ex.b_up);
                w.e8_mat_wmind02(&ex.w_down, mode);
                w.vec_i16(&ex.b_down);
            } else {
                w.e8_mat(&ex.w_up);
                w.vec_i16(&ex.b_up);
                w.e8_mat(&ex.w_down);
                w.vec_i16(&ex.b_down);
            }
        }
        w.vec_u64(&l.expert_dispatch_counts);
    }
    w.vec_i16(&b.w_mem_q);
    w.vec_i16(&b.w_mem_k);
    w.vec_i16(&b.w_mem_v);
    w.vec_i16(&b.w_mem_out);
    w.vec_i16(&b.w_dec_h);
    w.vec_i16(&b.w_dec_tok);
    w.vec_i16(&b.b_dec);
    w.vec_i16(&b.w_lm_head);
    w.vec_i16(&b.b_lm_head);
    w.vec_i16(&b.w_motor);
    w.vec_i16(&b.b_motor);
    w.vec_i16(&b.w_rule_alpha);
    w.vec_i16(&b.b_rule_alpha);
    w.vec_i16(&b.spatial_transport);
    w.vec_i16(&b.color_mix);
    w.vec_i16(&b.w_cell_ctx);
    w.vec_i16(&b.b_cell_ctx);
    w.vec_u64(&b.basis_dispatch_counts);
    w.vec_i32(&b.basis_balance_bias);
}

fn expect_len(name: &str, got: usize, expected: usize) -> Result<(), String> {
    if got != expected {
        return Err(format!(
            "WMIND01 dense tensor length mismatch for {name}: got {got}, expected {expected}"
        ));
    }
    Ok(())
}

fn read_backbone_inner(
    r: &mut Reader<'_>,
    wmind02_mode: Option<Wmind02PackMode>,
) -> Result<PureIntBackbone, String> {
    let cfg = read_mind_config(r)?;
    let d = cfg.d_model;
    let sb = cfg.spatial_bases;
    let vs = cfg.vocab_size;

    let w_sens = r.vec_i16()?;
    expect_len("w_sens", w_sens.len(), d * SENSORY_FLAT_DIM)?;
    let b_sens = r.vec_i16()?;
    expect_len("b_sens", b_sens.len(), d)?;
    let w_vel = r.vec_i16()?;
    expect_len("w_vel", w_vel.len(), d * SENSORY_FLAT_DIM)?;
    let w_rel_q = r.vec_i16()?;
    expect_len("w_rel_q", w_rel_q.len(), d * SENSORY_FLAT_DIM)?;
    let w_rel_k = r.vec_i16()?;
    expect_len("w_rel_k", w_rel_k.len(), d * SENSORY_FLAT_DIM)?;
    let w_rel_out = r.vec_i16()?;
    expect_len("w_rel_out", w_rel_out.len(), d * d)?;
    let w_evid = r.vec_i16()?;
    expect_len("w_evid", w_evid.len(), d * sb)?;
    let w_evid_gain = r.vec_i16()?;
    expect_len("w_evid_gain", w_evid_gain.len(), sb)?;
    let ps = r.vec_i32()?;
    expect_len("prev_sensory", ps.len(), SENSORY_FLAT_DIM)?;
    let mut prev_sensory = [0i32; SENSORY_FLAT_DIM];
    prev_sensory.copy_from_slice(&ps);
    let has_prev_sensory = r.u8()? != 0;
    let episode_tick = r.u32()?;
    let spatial_evid_accum = r.vec_i32()?;
    expect_len("spatial_evid_accum", spatial_evid_accum.len(), sb)?;
    let tok_embed = r.vec_i16()?;
    expect_len("tok_embed", tok_embed.len(), vs * d)?;
    let pos_embed = r.vec_i16()?;
    expect_len("pos_embed", pos_embed.len(), MAX_POS_LEN * d)?;
    let w_enc_in = r.vec_i16()?;
    expect_len("w_enc_in", w_enc_in.len(), d * d)?;
    let w_enc_rec = r.vec_i16()?;
    expect_len("w_enc_rec", w_enc_rec.len(), d * d)?;
    let a_enc_q15 = r.vec_i32()?;
    expect_len("a_enc_q15", a_enc_q15.len(), d)?;
    if a_enc_q15.iter().any(|&a| !(0..=S4_DECAY_MAX_Q15).contains(&a)) {
        return Err("WMIND01 a_enc_q15 S4 decay out of [0, 32700] bounds".into());
    }

    let n_layers = r.u32()? as usize;
    expect_len("layers", n_layers, cfg.num_layers)?;
    let mut layers = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        let d_model = r.u32()? as usize;
        let num_experts = r.u32()? as usize;
        let d_expert = r.u32()? as usize;
        expect_len("layer.d_model", d_model, cfg.d_model)?;
        expect_len("layer.num_experts", num_experts, cfg.num_experts)?;
        expect_len("layer.d_expert", d_expert, cfg.d_expert)?;
        let w_a = r.vec_i16()?;
        expect_len("layer.w_a", w_a.len(), d_model * d_model)?;
        let a_base_q15 = r.vec_i32()?;
        expect_len("layer.a_base_q15", a_base_q15.len(), d_model)?;
        if a_base_q15.iter().any(|&a| !(0..=S4_DECAY_MAX_Q15).contains(&a)) {
            return Err("WMIND01 layer.a_base_q15 S4 decay out of [0, 32700] bounds".into());
        }
        let w_b = r.vec_i16()?;
        expect_len("layer.w_b", w_b.len(), d_model * d_model)?;
        let w_c = r.vec_i16()?;
        expect_len("layer.w_c", w_c.len(), d_model * d_model)?;
        let w_gate = r.vec_i16()?;
        expect_len("layer.w_gate", w_gate.len(), d_model * d_model)?;
        let d_skip = r.vec_i16()?;
        expect_len("layer.d_skip", d_skip.len(), d_model)?;
        let b_ssm = r.vec_i16()?;
        expect_len("layer.b_ssm", b_ssm.len(), d_model)?;
        let h_state = r.vec_i32()?;
        expect_len("layer.h_state", h_state.len(), d_model)?;
        let w_router = r.vec_i16()?;
        expect_len("layer.w_router", w_router.len(), num_experts * d_model)?;
        let b_router = r.vec_i16()?;
        expect_len("layer.b_router", b_router.len(), num_experts)?;
        let n_exp = r.u32()? as usize;
        expect_len("layer.experts", n_exp, num_experts)?;
        let mut experts = Vec::with_capacity(n_exp);
        for _ in 0..n_exp {
            let w_up = if let Some(mode) = wmind02_mode {
                r.e8_mat_wmind02(mode)?
            } else {
                r.e8_mat()?
            };
            expect_len("expert.w_up.rows", w_up.rows, d_expert)?;
            expect_len("expert.w_up.cols", w_up.cols, d_model)?;
            let b_up = r.vec_i16()?;
            expect_len("expert.b_up", b_up.len(), d_expert)?;
            let w_down = if let Some(mode) = wmind02_mode {
                r.e8_mat_wmind02(mode)?
            } else {
                r.e8_mat()?
            };
            expect_len("expert.w_down.rows", w_down.rows, d_model)?;
            expect_len("expert.w_down.cols", w_down.cols, d_expert)?;
            let b_down = r.vec_i16()?;
            expect_len("expert.b_down", b_down.len(), d_model)?;
            experts.push(E8Expert {
                w_up,
                b_up,
                w_down,
                b_down,
            });
        }
        let expert_dispatch_counts = r.vec_u64()?;
        expect_len("layer.expert_dispatch_counts", expert_dispatch_counts.len(), num_experts)?;
        layers.push(SsmMoeLayer {
            d_model,
            num_experts,
            d_expert,
            w_a,
            a_base_q15,
            w_b,
            w_c,
            w_gate,
            d_skip,
            b_ssm,
            h_state,
            w_router,
            b_router,
            experts,
            expert_dispatch_counts,
        });
    }
    let w_mem_q = r.vec_i16()?;
    expect_len("w_mem_q", w_mem_q.len(), cfg.mem_key_dim * d)?;
    let w_mem_k = r.vec_i16()?;
    expect_len("w_mem_k", w_mem_k.len(), cfg.mem_key_dim * d)?;
    let w_mem_v = r.vec_i16()?;
    expect_len("w_mem_v", w_mem_v.len(), d * d)?;
    let w_mem_out = r.vec_i16()?;
    expect_len("w_mem_out", w_mem_out.len(), d * d)?;
    let w_dec_h = r.vec_i16()?;
    expect_len("w_dec_h", w_dec_h.len(), d * d)?;
    let w_dec_tok = r.vec_i16()?;
    expect_len("w_dec_tok", w_dec_tok.len(), d * d)?;
    let b_dec = r.vec_i16()?;
    expect_len("b_dec", b_dec.len(), d)?;
    let w_lm_head = r.vec_i16()?;
    expect_len("w_lm_head", w_lm_head.len(), vs * d)?;
    let b_lm_head = r.vec_i16()?;
    expect_len("b_lm_head", b_lm_head.len(), vs)?;
    let w_motor = r.vec_i16()?;
    expect_len("w_motor", w_motor.len(), MOTOR_DIM * d)?;
    let b_motor = r.vec_i16()?;
    expect_len("b_motor", b_motor.len(), MOTOR_DIM)?;
    let w_rule_alpha = r.vec_i16()?;
    expect_len("w_rule_alpha", w_rule_alpha.len(), sb * d)?;
    let b_rule_alpha = r.vec_i16()?;
    expect_len("b_rule_alpha", b_rule_alpha.len(), sb)?;
    let spatial_transport = r.vec_i16()?;
    expect_len("spatial_transport", spatial_transport.len(), sb * GRID_CELLS * GRID_CELLS)?;
    let color_mix = r.vec_i16()?;
    expect_len("color_mix", color_mix.len(), sb * GRID_COLORS * GRID_COLORS)?;
    let w_cell_ctx = r.vec_i16()?;
    expect_len("w_cell_ctx", w_cell_ctx.len(), GRID_CELLS * GRID_COLORS * d)?;
    let b_cell_ctx = r.vec_i16()?;
    expect_len("b_cell_ctx", b_cell_ctx.len(), GRID_CELLS * GRID_COLORS)?;
    let basis_dispatch_counts = r.vec_u64()?;
    expect_len("basis_dispatch_counts", basis_dispatch_counts.len(), sb)?;
    let basis_balance_bias = r.vec_i32()?;
    expect_len("basis_balance_bias", basis_balance_bias.len(), sb)?;

    Ok(PureIntBackbone {
        cfg,
        w_sens,
        b_sens,
        w_vel,
        w_rel_q,
        w_rel_k,
        w_rel_out,
        w_evid,
        w_evid_gain,
        prev_sensory,
        has_prev_sensory,
        episode_tick,
        spatial_evid_accum,
        tok_embed,
        pos_embed,
        w_enc_in,
        w_enc_rec,
        a_enc_q15,
        layers,
        w_mem_q,
        w_mem_k,
        w_mem_v,
        w_mem_out,
        w_dec_h,
        w_dec_tok,
        b_dec,
        w_lm_head,
        b_lm_head,
        w_motor,
        b_motor,
        w_rule_alpha,
        b_rule_alpha,
        spatial_transport,
        color_mix,
        w_cell_ctx,
        b_cell_ctx,
        basis_dispatch_counts,
        basis_balance_bias,
    })
}

fn write_memory(w: &mut Writer, mem: &EpisodicSemanticMemory) {
    w.u32(mem.key_dim as u32);
    w.u32(mem.val_dim as u32);
    w.u32(mem.episodic_slots.len() as u32);
    let occ_ep: Vec<(usize, &MemorySlot)> = mem
        .episodic_slots
        .iter()
        .enumerate()
        .filter(|(_, s)| s.occupied)
        .collect();
    w.u32(occ_ep.len() as u32);
    for (idx, s) in occ_ep {
        w.u32(idx as u32);
        w.memory_slot(s);
    }

    w.u32(mem.semantic_slots.len() as u32);
    let occ_sem: Vec<(usize, &MemorySlot)> = mem
        .semantic_slots
        .iter()
        .enumerate()
        .filter(|(_, s)| s.occupied)
        .collect();
    w.u32(occ_sem.len() as u32);
    for (idx, s) in occ_sem {
        w.u32(idx as u32);
        w.memory_slot(s);
    }

    w.vec_i8(&mem.lsh_planes);
    for b in &mem.buckets {
        w.u32(b.len() as u32);
        for &si in b {
            w.u32(si as u32);
        }
    }
    w.u32(mem.write_cursor as u32);
    w.u32(mem.occupied_episodic as u32);
    w.u32(mem.occupied_semantic as u32);
    w.u64(mem.total_writes);
    w.u64(mem.total_reads);
    w.u64(mem.total_consolidations);
    w.u32(mem.max_replay_episodes as u32);
    w.u32(mem.replay_cursor as u32);
    w.u32(mem.replay_episodes.len() as u32);
    for ep in &mem.replay_episodes {
        w.u32(ep.ticks.len() as u32);
        for tk in &ep.ticks {
            w.vec_i32(&tk.flat_sensory);
            w.vec_u16(&tk.acoustic_tokens);
        }
        match &ep.target {
            ReplayTarget::Utterance {
                bos_token,
                target_tokens,
            } => {
                w.u8(0);
                w.u16(*bos_token);
                w.vec_u16(target_tokens);
            }
            ReplayTarget::SpatialGrid {
                query_grid,
                target_grid,
            } => {
                w.u8(1);
                w.buf.extend_from_slice(query_grid);
                w.buf.extend_from_slice(target_grid);
            }
        }
        w.i32(ep.salience_q12);
        w.u64(ep.stored_tick);
    }
}

fn read_memory(r: &mut Reader<'_>) -> Result<EpisodicSemanticMemory, String> {
    let key_dim = r.u32()? as usize;
    let val_dim = r.u32()? as usize;
    let n_ep = r.u32()? as usize;
    let mut episodic_slots: Vec<MemorySlot> = (0..n_ep)
        .map(|_| MemorySlot::empty(key_dim, val_dim))
        .collect();
    let occ_ep = r.u32()? as usize;
    for _ in 0..occ_ep {
        let idx = r.u32()? as usize;
        if idx >= n_ep {
            return Err("WMIND01 episodic slot idx out of bounds".into());
        }
        episodic_slots[idx] = r.memory_slot()?;
    }

    let n_sem = r.u32()? as usize;
    let mut semantic_slots: Vec<MemorySlot> = (0..n_sem)
        .map(|_| MemorySlot::empty(key_dim, val_dim))
        .collect();
    let occ_sem = r.u32()? as usize;
    for _ in 0..occ_sem {
        let idx = r.u32()? as usize;
        if idx >= n_sem {
            return Err("WMIND01 semantic slot idx out of bounds".into());
        }
        semantic_slots[idx] = r.memory_slot()?;
    }

    let lsh_planes = r.vec_i8()?;
    let mut buckets: [Vec<usize>; NUM_LSH_BUCKETS] = Default::default();
    for b in &mut buckets {
        let blen = r.u32()? as usize;
        b.reserve(blen);
        for _ in 0..blen {
            b.push(r.u32()? as usize);
        }
    }
    let write_cursor = r.u32()? as usize;
    let occupied_episodic = r.u32()? as usize;
    let occupied_semantic = r.u32()? as usize;
    let total_writes = r.u64()?;
    let total_reads = r.u64()?;
    let total_consolidations = r.u64()?;
    let max_replay_episodes = r.u32()? as usize;
    let replay_cursor = r.u32()? as usize;
    let n_rep = r.u32()? as usize;
    let mut replay_episodes = Vec::with_capacity(n_rep);
    for _ in 0..n_rep {
        let n_ticks = r.u32()? as usize;
        let mut ticks = Vec::with_capacity(n_ticks);
        for _ in 0..n_ticks {
            let fs = r.vec_i32()?;
            if fs.len() != SENSORY_FLAT_DIM {
                return Err("WMIND01 replay flat_sensory dim mismatch".into());
            }
            let mut flat_sensory = [0i32; SENSORY_FLAT_DIM];
            flat_sensory.copy_from_slice(&fs);
            let acoustic_tokens = r.vec_u16()?;
            ticks.push(ReplayTick {
                flat_sensory,
                acoustic_tokens,
            });
        }
        let tag = r.u8()?;
        let target = match tag {
            0 => {
                let bos_token = r.u16()?;
                let target_tokens = r.vec_u16()?;
                ReplayTarget::Utterance {
                    bos_token,
                    target_tokens,
                }
            }
            1 => {
                let mut query_grid = [0u8; GRID_CELLS];
                let mut target_grid = [0u8; GRID_CELLS];
                query_grid.copy_from_slice(r.take(GRID_CELLS)?);
                target_grid.copy_from_slice(r.take(GRID_CELLS)?);
                ReplayTarget::SpatialGrid {
                    query_grid,
                    target_grid,
                }
            }
            _ => return Err(format!("WMIND01 bad replay target tag {tag}")),
        };
        let salience_q12 = r.i32()?;
        let stored_tick = r.u64()?;
        replay_episodes.push(ReplayEpisode {
            ticks,
            target,
            salience_q12,
            stored_tick,
        });
    }

    Ok(EpisodicSemanticMemory {
        key_dim,
        val_dim,
        episodic_slots,
        semantic_slots,
        lsh_planes,
        buckets,
        write_cursor,
        occupied_episodic,
        occupied_semantic,
        total_writes,
        total_reads,
        total_consolidations,
        replay_episodes,
        max_replay_episodes,
        replay_cursor,
    })
}

fn write_elig(w: &mut Writer, e: &EPropEligibility) {
    w.u32(e.d_model as u32);
    w.u32(e.num_layers as u32);
    w.u32(e.ssm_in_trace.len() as u32);
    for v in &e.ssm_in_trace {
        w.vec_i32(v);
    }
    w.u32(e.ssm_h_trace.len() as u32);
    for v in &e.ssm_h_trace {
        w.vec_i32(v);
    }
    w.vec_i32(&e.sensory_trace);
}

fn read_elig(r: &mut Reader<'_>) -> Result<EPropEligibility, String> {
    let d_model = r.u32()? as usize;
    let num_layers = r.u32()? as usize;
    let ni = r.u32()? as usize;
    let mut ssm_in_trace = Vec::with_capacity(ni);
    for _ in 0..ni {
        ssm_in_trace.push(r.vec_i32()?);
    }
    let nh = r.u32()? as usize;
    let mut ssm_h_trace = Vec::with_capacity(nh);
    for _ in 0..nh {
        ssm_h_trace.push(r.vec_i32()?);
    }
    let st = r.vec_i32()?;
    if st.len() != SENSORY_FLAT_DIM {
        return Err("WMIND01 sensory_trace dim mismatch".into());
    }
    let mut sensory_trace = [0i32; SENSORY_FLAT_DIM];
    sensory_trace.copy_from_slice(&st);
    Ok(EPropEligibility {
        d_model,
        num_layers,
        ssm_in_trace,
        ssm_h_trace,
        sensory_trace,
    })
}

fn write_bptt(w: &mut Writer, b: &SleepBpttState) {
    w.sparse_vec_i32(&b.m_sens);
    w.sparse_vec_i32(&b.m_b_sens);
    w.sparse_vec_i32(&b.m_vel);
    w.sparse_vec_i32(&b.m_rel_q);
    w.sparse_vec_i32(&b.m_rel_k);
    w.sparse_vec_i32(&b.m_rel_out);
    w.sparse_vec_i32(&b.m_evid);
    w.sparse_vec_i32(&b.m_evid_gain);
    w.sparse_vec_i32(&b.m_tok_embed);
    w.sparse_vec_i32(&b.m_pos_embed);
    w.sparse_vec_i32(&b.m_mem_out);
    w.sparse_vec_i32(&b.m_dec_h);
    w.sparse_vec_i32(&b.m_dec_tok);
    w.sparse_vec_i32(&b.m_b_dec);
    w.sparse_vec_i32(&b.m_lm_head);
    w.sparse_vec_i32(&b.m_b_lm_head);
    w.sparse_vec_i32(&b.m_rule_alpha);
    w.sparse_vec_i32(&b.m_b_rule_alpha);
    w.sparse_vec_i32(&b.m_spatial_transport);
    w.sparse_vec_i32(&b.m_color_mix);
    w.sparse_vec_i32(&b.m_cell_ctx);
    w.sparse_vec_i32(&b.m_b_cell_ctx);
    w.u32(b.layer_moms.len() as u32);
    for lm in &b.layer_moms {
        w.sparse_vec_i32(&lm.m_a);
        w.sparse_vec_i32(&lm.m_b);
        w.sparse_vec_i32(&lm.m_c);
        w.sparse_vec_i32(&lm.m_gate);
        w.sparse_vec_i32(&lm.m_router);
        w.u32(lm.m_expert_up.len() as u32);
        for v in &lm.m_expert_up {
            w.sparse_vec_i32(v);
        }
        w.u32(lm.m_expert_down.len() as u32);
        for v in &lm.m_expert_down {
            w.sparse_vec_i32(v);
        }
    }
}

fn read_bptt(r: &mut Reader<'_>) -> Result<SleepBpttState, String> {
    let m_sens = r.sparse_vec_i32()?;
    let m_b_sens = r.sparse_vec_i32()?;
    let m_vel = r.sparse_vec_i32()?;
    let m_rel_q = r.sparse_vec_i32()?;
    let m_rel_k = r.sparse_vec_i32()?;
    let m_rel_out = r.sparse_vec_i32()?;
    let m_evid = r.sparse_vec_i32()?;
    let m_evid_gain = r.sparse_vec_i32()?;
    let m_tok_embed = r.sparse_vec_i32()?;
    let m_pos_embed = r.sparse_vec_i32()?;
    let m_mem_out = r.sparse_vec_i32()?;
    let m_dec_h = r.sparse_vec_i32()?;
    let m_dec_tok = r.sparse_vec_i32()?;
    let m_b_dec = r.sparse_vec_i32()?;
    let m_lm_head = r.sparse_vec_i32()?;
    let m_b_lm_head = r.sparse_vec_i32()?;
    let m_rule_alpha = r.sparse_vec_i32()?;
    let m_b_rule_alpha = r.sparse_vec_i32()?;
    let m_spatial_transport = r.sparse_vec_i32()?;
    let m_color_mix = r.sparse_vec_i32()?;
    let m_cell_ctx = r.sparse_vec_i32()?;
    let m_b_cell_ctx = r.sparse_vec_i32()?;
    let nl = r.u32()? as usize;
    let mut layer_moms = Vec::with_capacity(nl);
    for _ in 0..nl {
        let m_a = r.sparse_vec_i32()?;
        let m_b = r.sparse_vec_i32()?;
        let m_c = r.sparse_vec_i32()?;
        let m_gate = r.sparse_vec_i32()?;
        let m_router = r.sparse_vec_i32()?;
        let nu = r.u32()? as usize;
        let mut m_expert_up = Vec::with_capacity(nu);
        for _ in 0..nu {
            m_expert_up.push(r.sparse_vec_i32()?);
        }
        let nd = r.u32()? as usize;
        let mut m_expert_down = Vec::with_capacity(nd);
        for _ in 0..nd {
            m_expert_down.push(r.sparse_vec_i32()?);
        }
        layer_moms.push(LayerMomentum {
            m_a,
            m_b,
            m_c,
            m_gate,
            m_router,
            m_expert_up,
            m_expert_down,
        });
    }
    Ok(SleepBpttState {
        m_sens,
        m_b_sens,
        m_vel,
        m_rel_q,
        m_rel_k,
        m_rel_out,
        m_evid,
        m_evid_gain,
        m_tok_embed,
        m_pos_embed,
        m_mem_out,
        m_dec_h,
        m_dec_tok,
        m_b_dec,
        m_lm_head,
        m_b_lm_head,
        m_rule_alpha,
        m_b_rule_alpha,
        m_spatial_transport,
        m_color_mix,
        m_cell_ctx,
        m_b_cell_ctx,
        layer_moms,
    })
}

/// Serialize a `RealMindDialogueResident` (including full `BlanketEnforcedResident`, learned
/// vocabulary, and `KBank`) into a CRC32-verified `WMIND01` binary record.
pub fn encode_wmind_bytes(resident: &RealMindDialogueResident, name: &str) -> Vec<u8> {
    let est = resident.mind.accounting().weight_total_bytes + 65_536;
    let mut w = Writer::new(est);
    w.buf.extend_from_slice(WMIND_MAGIC);
    w.u32(WMIND_VERSION);
    w.u32(resident.resident_id_raw());
    w.bytes_lp(name.as_bytes());

    // BlanketEnforcedResident core
    write_backbone(&mut w, &resident.mind.backbone);
    write_memory(&mut w, &resident.mind.memory);
    write_elig(&mut w, &resident.mind.elig);
    write_bptt(&mut w, &resident.mind.bptt);
    w.u64(resident.mind.energy_budget_mj);
    w.u64(resident.mind.total_energy_spent_mj);
    w.u64(resident.mind.awake_ticks);
    w.u64(resident.mind.sleep_epochs);

    // Learned acoustic dialogue vocabulary & counters
    let sym_map = resident.sym_to_vocab_ref();
    w.u32(sym_map.len() as u32);
    for (&tid, &vid) in sym_map {
        w.u32(tid);
        w.u16(vid);
    }
    let vocab_map = resident.vocab_to_sym_ref();
    w.u32(vocab_map.len() as u32);
    for (&vid, sym) in vocab_map {
        w.u16(vid);
        w.bytes_lp(sym.as_bytes());
    }
    w.u16(resident.next_vocab_id_raw());
    w.i32(resident.online_lr_q12_raw());
    w.u32(resident.observed_seq_len() as u32);
    w.u64(resident.sleep_cycles());
    w.u32(resident.episodes_consolidated() as u32);
    w.u32(resident.teaching_turns() as u32);

    // Tagged KBank extension section (`b"KBNK"`)
    let kb_bytes = resident.kbank().to_bytes();
    w.bytes_lp(&kb_bytes);

    let crc = crc32_pure_int(&w.buf);
    w.u32(crc);
    w.buf
}

/// Serialize a `RealMindDialogueResident` into a compact packed `2*E8` **`WMIND02`** binary
/// record (omits dense `i16` `master` weights & BPTT momenta, reducing checkpoint size by
/// `3×–20×` so `500M` fits in `~88 MiB` and `2B` fits in `~316 MiB` on Apple M4 16 GB!).
pub fn encode_wmind02_bytes(
    resident: &RealMindDialogueResident,
    name: &str,
    mode: Wmind02PackMode,
) -> Vec<u8> {
    let est = resident.mind.backbone.cfg.estimated_wmind02_shell_bytes() + 65_536;
    let mut w = Writer::new(est);
    w.buf.extend_from_slice(WMIND02_MAGIC);
    w.u32(WMIND02_VERSION);
    w.u8(mode as u8);
    w.u32(resident.resident_id_raw());
    w.bytes_lp(name.as_bytes());

    write_backbone_inner(&mut w, &resident.mind.backbone, Some(mode));
    write_memory(&mut w, &resident.mind.memory);
    write_elig(&mut w, &resident.mind.elig);
    w.u64(resident.mind.energy_budget_mj);
    w.u64(resident.mind.total_energy_spent_mj);
    w.u64(resident.mind.awake_ticks);
    w.u64(resident.mind.sleep_epochs);

    let sym_map = resident.sym_to_vocab_ref();
    w.u32(sym_map.len() as u32);
    for (&tid, &vid) in sym_map {
        w.u32(tid);
        w.u16(vid);
    }
    let vocab_map = resident.vocab_to_sym_ref();
    w.u32(vocab_map.len() as u32);
    for (&vid, sym) in vocab_map {
        w.u16(vid);
        w.bytes_lp(sym.as_bytes());
    }
    w.u16(resident.next_vocab_id_raw());
    w.i32(resident.online_lr_q12_raw());
    w.u32(resident.observed_seq_len() as u32);
    w.u64(resident.sleep_cycles());
    w.u32(resident.episodes_consolidated() as u32);
    w.u32(resident.teaching_turns() as u32);

    let kb_bytes = resident.kbank().to_bytes();
    w.bytes_lp(&kb_bytes);

    let crc = crc32_pure_int(&w.buf);
    w.u32(crc);
    w.buf
}

fn write_cascade4(w: &mut Writer, cas: &BennaFusiCascade4) {
    w.i32(cas.clamp_abs as i32);
    w.vec_i16(&cas.u0);
    w.vec_i16(&cas.u1);
    w.vec_i16(&cas.u2);
    w.vec_i16(&cas.u3);
    w.vec_i8(&cas.rem0);
    w.vec_i8(&cas.rem1);
    w.vec_i8(&cas.rem2);
}

fn read_cascade4(r: &mut Reader<'_>, expected_len: usize) -> Result<BennaFusiCascade4, String> {
    let clamp_abs = r.i32()?.clamp(1, i16::MAX as i32) as i16;
    let u0 = r.vec_i16()?;
    expect_len("cas.u0", u0.len(), expected_len)?;
    let u1 = r.vec_i16()?;
    expect_len("cas.u1", u1.len(), expected_len)?;
    let u2 = r.vec_i16()?;
    expect_len("cas.u2", u2.len(), expected_len)?;
    let u3 = r.vec_i16()?;
    expect_len("cas.u3", u3.len(), expected_len)?;
    let rem0 = r.vec_i8()?;
    expect_len("cas.rem0", rem0.len(), expected_len)?;
    let rem1 = r.vec_i8()?;
    expect_len("cas.rem1", rem1.len(), expected_len)?;
    let rem2 = r.vec_i8()?;
    expect_len("cas.rem2", rem2.len(), expected_len)?;
    Ok(BennaFusiCascade4 {
        u0,
        u1,
        u2,
        u3,
        rem0,
        rem1,
        rem2,
        clamp_abs: clamp_abs.max(1),
    })
}

fn write_byte_latent(
    w: &mut Writer,
    bl: &ByteLatentBackbone,
    mode: Wmind02PackMode,
    include_cascade: bool,
) {
    w.u32(bl.cfg.d_fast as u32);
    w.u32(bl.cfg.d_med as u32);
    w.u32(bl.cfg.d_slow as u32);
    w.u32(bl.cfg.d_deep as u32);
    w.u32(bl.cfg.num_med_experts as u32);
    w.u32(bl.cfg.d_expert as u32);
    w.u32(bl.cfg.num_slow_experts as u32);
    w.u32(bl.cfg.d_slow_expert as u32);
    w.i32(bl.cfg.theta_chunk_q12);
    w.u32(bl.cfg.min_chunk_bytes as u32);
    w.u32(bl.cfg.max_chunk_bytes as u32);
    w.u64(bl.cfg.seed);

    w.vec_i16(&bl.byte_embed);
    w.vec_i16(&bl.w_sens_fast);
    w.vec_i16(&bl.w_fast_in);
    w.vec_i32(&bl.a_fast_q15);
    w.vec_i16(&bl.b_fast);
    w.vec_i16(&bl.w_med_to_fast);
    w.vec_i16(&bl.w_byte_head);
    w.vec_i16(&bl.b_byte_head);

    w.vec_i16(&bl.w_fast_to_med);
    w.vec_i16(&bl.w_med_in);
    w.vec_i32(&bl.a_med_q15);
    w.vec_i16(&bl.b_med);
    w.vec_i16(&bl.w_slow_to_med);
    w.vec_i16(&bl.w_law_mod);
    w.vec_i16(&bl.w_med_router);
    w.vec_i16(&bl.b_med_router);
    w.u32(bl.med_experts.len() as u32);
    for ex in &bl.med_experts {
        w.e8_mat_wmind02(&ex.w_up, mode);
        w.vec_i16(&ex.b_up);
        w.e8_mat_wmind02(&ex.w_down, mode);
        w.vec_i16(&ex.b_down);
    }

    w.vec_i16(&bl.w_med_to_slow);
    w.vec_i16(&bl.w_slow_in);
    w.vec_i32(&bl.a_slow_q15);
    w.vec_i16(&bl.b_slow);
    w.vec_i16(&bl.w_deep_to_slow);
    w.vec_i16(&bl.w_slow_router);
    w.vec_i16(&bl.b_slow_router);
    w.u32(bl.slow_experts.len() as u32);
    for ex in &bl.slow_experts {
        w.e8_mat_wmind02(&ex.w_up, mode);
        w.vec_i16(&ex.b_up);
        w.e8_mat_wmind02(&ex.w_down, mode);
        w.vec_i16(&ex.b_down);
    }

    w.vec_i16(&bl.w_slow_to_deep);
    w.vec_i16(&bl.w_deep_in);
    w.vec_i32(&bl.a_deep_q15);
    w.vec_i16(&bl.b_deep);

    w.vec_i32(&bl.h_deep);
    w.u64(bl.total_bytes_seen);
    w.u64(bl.total_chunks_emitted);
    w.u64(bl.total_slow_steps);
    w.u64(bl.total_deep_steps);
    w.u64(bl.bptt_steps);

    // M15 (WMIND03 v4 / WMIND04): 8-tap causal byte-order conv + gated bilinear FFN + DeltaNet
    w.vec_i16(&bl.conv_embed);
    w.vec_i16(&bl.w_conv_proj);
    w.vec_i16(&bl.w_ffn_gate);
    w.vec_i16(&bl.b_ffn_gate);
    w.vec_i16(&bl.w_ffn_up);
    w.vec_i16(&bl.b_ffn_up);
    w.vec_i16(&bl.w_ffn_down);
    w.vec_i16(&bl.b_ffn_down);
    w.vec_i16(&bl.w_dq);
    w.vec_i16(&bl.w_dk);
    w.vec_i16(&bl.w_dv);
    w.vec_i16(&bl.w_do);

    if include_cascade {
        w.u64(bl.med_bptt_updates);
        w.u64(bl.slow_bptt_updates);
        w.u64(bl.deep_bptt_updates);
        let save_tiers = mode == Wmind02PackMode::ExactE8I8;
        w.u8(u8::from(save_tiers));
        if save_tiers {
            write_cascade4(w, &bl.cas_byte_head);
            write_cascade4(w, &bl.cas_conv_proj);
            write_cascade4(w, &bl.cas_ffn_gate);
            write_cascade4(w, &bl.cas_ffn_up);
            write_cascade4(w, &bl.cas_ffn_down);
            write_cascade4(w, &bl.cas_fast_in);
            write_cascade4(w, &bl.cas_med_to_fast);
            write_cascade4(w, &bl.cas_sens_fast);
            write_cascade4(w, &bl.cas_slow_to_med);
            write_cascade4(w, &bl.cas_med_to_slow);
            write_cascade4(w, &bl.cas_deep_to_slow);
            write_cascade4(w, &bl.cas_slow_to_deep);
        }
    }
}

fn read_byte_latent(
    r: &mut Reader<'_>,
    mode: Wmind02PackMode,
    is_v4: bool,
    has_wmind04_cascade: bool,
) -> Result<ByteLatentBackbone, String> {
    let cfg = ByteLatentConfig {
        d_fast: r.u32()? as usize,
        d_med: r.u32()? as usize,
        d_slow: r.u32()? as usize,
        d_deep: r.u32()? as usize,
        num_med_experts: r.u32()? as usize,
        d_expert: r.u32()? as usize,
        num_slow_experts: r.u32()? as usize,
        d_slow_expert: r.u32()? as usize,
        theta_chunk_q12: r.i32()?,
        min_chunk_bytes: r.u32()? as usize,
        max_chunk_bytes: r.u32()? as usize,
        seed: r.u64()?,
    };
    let df = cfg.d_fast;
    let dm = cfg.d_med;
    let ds = cfg.d_slow;
    let dd = cfg.d_deep;
    if df == 0 || dm == 0 || ds == 0 || dd == 0 || df % 8 != 0 || dm % 8 != 0 || ds % 8 != 0 {
        return Err("WMIND03 invalid ByteLatentConfig dims".into());
    }

    let byte_embed = r.vec_i16()?;
    expect_len("bl.byte_embed", byte_embed.len(), BYTE_VOCAB * df)?;
    let w_sens_fast = r.vec_i16()?;
    expect_len("bl.w_sens_fast", w_sens_fast.len(), df * SENSORY_FLAT_DIM)?;
    let w_fast_in = r.vec_i16()?;
    expect_len("bl.w_fast_in", w_fast_in.len(), df * df)?;
    let a_fast_q15 = r.vec_i32()?;
    expect_len("bl.a_fast_q15", a_fast_q15.len(), df)?;
    for &a in &a_fast_q15 {
        if !(0..=S4_DECAY_MAX_Q15).contains(&a) {
            return Err(format!("WMIND03 a_fast_q15 out of S4 bounds: {a}"));
        }
    }
    let b_fast = r.vec_i16()?;
    expect_len("bl.b_fast", b_fast.len(), df)?;
    let w_med_to_fast = r.vec_i16()?;
    expect_len("bl.w_med_to_fast", w_med_to_fast.len(), df * dm)?;
    let w_byte_head = r.vec_i16()?;
    expect_len("bl.w_byte_head", w_byte_head.len(), BYTE_VOCAB * df)?;
    let b_byte_head = r.vec_i16()?;
    expect_len("bl.b_byte_head", b_byte_head.len(), BYTE_VOCAB)?;

    let w_fast_to_med = r.vec_i16()?;
    expect_len("bl.w_fast_to_med", w_fast_to_med.len(), dm * df)?;
    let w_med_in = r.vec_i16()?;
    expect_len("bl.w_med_in", w_med_in.len(), dm * dm)?;
    let a_med_q15 = r.vec_i32()?;
    expect_len("bl.a_med_q15", a_med_q15.len(), dm)?;
    for &a in &a_med_q15 {
        if !(0..=S4_DECAY_MAX_Q15).contains(&a) {
            return Err(format!("WMIND03 a_med_q15 out of S4 bounds: {a}"));
        }
    }
    let b_med = r.vec_i16()?;
    expect_len("bl.b_med", b_med.len(), dm)?;
    let w_slow_to_med = r.vec_i16()?;
    expect_len("bl.w_slow_to_med", w_slow_to_med.len(), dm * ds)?;
    let w_law_mod = r.vec_i16()?;
    expect_len("bl.w_law_mod", w_law_mod.len(), 16 * dm)?;
    let w_med_router = r.vec_i16()?;
    expect_len("bl.w_med_router", w_med_router.len(), cfg.num_med_experts * dm)?;
    let b_med_router = r.vec_i16()?;
    expect_len("bl.b_med_router", b_med_router.len(), cfg.num_med_experts)?;
    let n_me = r.u32()? as usize;
    if n_me != cfg.num_med_experts {
        return Err("WMIND03 med_experts count mismatch".into());
    }
    let mut med_experts = Vec::with_capacity(n_me);
    for _ in 0..n_me {
        let w_up = r.e8_mat_wmind02(mode)?;
        let b_up = r.vec_i16()?;
        let w_down = r.e8_mat_wmind02(mode)?;
        let b_down = r.vec_i16()?;
        med_experts.push(E8Expert {
            w_up,
            b_up,
            w_down,
            b_down,
        });
    }

    let w_med_to_slow = r.vec_i16()?;
    expect_len("bl.w_med_to_slow", w_med_to_slow.len(), ds * dm)?;
    let w_slow_in = r.vec_i16()?;
    expect_len("bl.w_slow_in", w_slow_in.len(), ds * ds)?;
    let a_slow_q15 = r.vec_i32()?;
    expect_len("bl.a_slow_q15", a_slow_q15.len(), ds)?;
    for &a in &a_slow_q15 {
        if !(0..=S4_DECAY_MAX_Q15).contains(&a) {
            return Err(format!("WMIND03 a_slow_q15 out of S4 bounds: {a}"));
        }
    }
    let b_slow = r.vec_i16()?;
    expect_len("bl.b_slow", b_slow.len(), ds)?;
    let w_deep_to_slow = r.vec_i16()?;
    expect_len("bl.w_deep_to_slow", w_deep_to_slow.len(), ds * dd)?;
    let w_slow_router = r.vec_i16()?;
    expect_len("bl.w_slow_router", w_slow_router.len(), cfg.num_slow_experts * ds)?;
    let b_slow_router = r.vec_i16()?;
    expect_len("bl.b_slow_router", b_slow_router.len(), cfg.num_slow_experts)?;
    let n_se = r.u32()? as usize;
    if n_se != cfg.num_slow_experts {
        return Err("WMIND03 slow_experts count mismatch".into());
    }
    let mut slow_experts = Vec::with_capacity(n_se);
    for _ in 0..n_se {
        let w_up = r.e8_mat_wmind02(mode)?;
        let b_up = r.vec_i16()?;
        let w_down = r.e8_mat_wmind02(mode)?;
        let b_down = r.vec_i16()?;
        slow_experts.push(E8Expert {
            w_up,
            b_up,
            w_down,
            b_down,
        });
    }

    let w_slow_to_deep = r.vec_i16()?;
    expect_len("bl.w_slow_to_deep", w_slow_to_deep.len(), dd * ds)?;
    let w_deep_in = r.vec_i16()?;
    expect_len("bl.w_deep_in", w_deep_in.len(), dd * dd)?;
    let a_deep_q15 = r.vec_i32()?;
    expect_len("bl.a_deep_q15", a_deep_q15.len(), dd)?;
    for &a in &a_deep_q15 {
        if !(0..=S4_DECAY_MAX_Q15).contains(&a) {
            return Err(format!("WMIND03 a_deep_q15 out of S4 bounds: {a}"));
        }
    }
    let b_deep = r.vec_i16()?;
    expect_len("bl.b_deep", b_deep.len(), dd)?;

    let h_deep = r.vec_i32()?;
    expect_len("bl.h_deep", h_deep.len(), dd)?;
    let total_bytes_seen = r.u64()?;
    let total_chunks_emitted = r.u64()?;
    let total_slow_steps = r.u64()?;
    let total_deep_steps = r.u64()?;
    let bptt_steps = r.u64()?;

    let d_ffn = df * 2;
    let conv_emb_len = FAST_CONV_TAPS * BYTE_VOCAB * FAST_CONV_DIM;
    let (
        conv_embed,
        w_conv_proj,
        w_ffn_gate,
        b_ffn_gate,
        w_ffn_up,
        b_ffn_up,
        w_ffn_down,
        b_ffn_down,
        w_dq,
        w_dk,
        w_dv,
        w_do,
    ) = if is_v4 {
        let conv_embed = r.vec_i16()?;
        expect_len("bl.conv_embed", conv_embed.len(), conv_emb_len)?;
        let w_conv_proj = r.vec_i16()?;
        expect_len("bl.w_conv_proj", w_conv_proj.len(), df * FAST_CONV_IN_DIM)?;
        let w_ffn_gate = r.vec_i16()?;
        expect_len("bl.w_ffn_gate", w_ffn_gate.len(), d_ffn * df)?;
        let b_ffn_gate = r.vec_i16()?;
        expect_len("bl.b_ffn_gate", b_ffn_gate.len(), d_ffn)?;
        let w_ffn_up = r.vec_i16()?;
        expect_len("bl.w_ffn_up", w_ffn_up.len(), d_ffn * df)?;
        let b_ffn_up = r.vec_i16()?;
        expect_len("bl.b_ffn_up", b_ffn_up.len(), d_ffn)?;
        let w_ffn_down = r.vec_i16()?;
        expect_len("bl.w_ffn_down", w_ffn_down.len(), df * d_ffn)?;
        let b_ffn_down = r.vec_i16()?;
        expect_len("bl.b_ffn_down", b_ffn_down.len(), df)?;
        let w_dq = r.vec_i16()?;
        expect_len("bl.w_dq", w_dq.len(), DELTANET_KV_DIM * df)?;
        let w_dk = r.vec_i16()?;
        expect_len("bl.w_dk", w_dk.len(), DELTANET_KV_DIM * df)?;
        let w_dv = r.vec_i16()?;
        expect_len("bl.w_dv", w_dv.len(), DELTANET_KV_DIM * df)?;
        let w_do = r.vec_i16()?;
        expect_len("bl.w_do", w_do.len(), df * DELTANET_KV_DIM)?;
        (
            conv_embed,
            w_conv_proj,
            w_ffn_gate,
            b_ffn_gate,
            w_ffn_up,
            b_ffn_up,
            w_ffn_down,
            b_ffn_down,
            w_dq,
            w_dk,
            w_dv,
            w_do,
        )
    } else {
        // Legacy M14 WMIND03 version 3: zero-initialize residual M15 blocks so legacy
        // checkpoints (e.g. `.wrela-checkpoints/village_raised/*.wmind`) load 100% cleanly!
        (
            vec![0i16; conv_emb_len],
            vec![0i16; df * FAST_CONV_IN_DIM],
            vec![0i16; d_ffn * df],
            vec![0i16; d_ffn],
            vec![0i16; d_ffn * df],
            vec![0i16; d_ffn],
            vec![0i16; df * d_ffn],
            vec![0i16; df],
            vec![0i16; DELTANET_KV_DIM * df],
            vec![0i16; DELTANET_KV_DIM * df],
            vec![0i16; DELTANET_KV_DIM * df],
            vec![0i16; df * DELTANET_KV_DIM],
        )
    };

    let (
        med_bptt_updates,
        slow_bptt_updates,
        deep_bptt_updates,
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
    ) = if has_wmind04_cascade {
        let med_u = r.u64()?;
        let slow_u = r.u64()?;
        let deep_u = r.u64()?;
        let has_tiers = r.u8()?;
        if has_tiers > 1 {
            return Err(format!("WMIND04 invalid has_cascade_tiers flag {has_tiers}"));
        }
        if has_tiers == 1 {
            (
                med_u,
                slow_u,
                deep_u,
                read_cascade4(r, BYTE_VOCAB * df)?,
                read_cascade4(r, df * FAST_CONV_IN_DIM)?,
                read_cascade4(r, d_ffn * df)?,
                read_cascade4(r, d_ffn * df)?,
                read_cascade4(r, df * d_ffn)?,
                read_cascade4(r, df * df)?,
                read_cascade4(r, df * dm)?,
                read_cascade4(r, df * SENSORY_FLAT_DIM)?,
                read_cascade4(r, dm * ds)?,
                read_cascade4(r, ds * dm)?,
                read_cascade4(r, ds * dd)?,
                read_cascade4(r, dd * ds)?,
            )
        } else {
            (
                med_u,
                slow_u,
                deep_u,
                BennaFusiCascade4::from_weights(&w_byte_head, 4_500),
                BennaFusiCascade4::from_weights(&w_conv_proj, 4_096),
                BennaFusiCascade4::from_weights(&w_ffn_gate, 4_096),
                BennaFusiCascade4::from_weights(&w_ffn_up, 4_096),
                BennaFusiCascade4::from_weights(&w_ffn_down, 4_096),
                BennaFusiCascade4::from_weights(&w_fast_in, 4_096),
                BennaFusiCascade4::from_weights(&w_med_to_fast, 4_096),
                BennaFusiCascade4::from_weights(&w_sens_fast, 4_096),
                BennaFusiCascade4::from_weights(&w_slow_to_med, 1_536),
                BennaFusiCascade4::from_weights(&w_med_to_slow, 4_096),
                BennaFusiCascade4::from_weights(&w_deep_to_slow, 1_536),
                BennaFusiCascade4::from_weights(&w_slow_to_deep, 4_096),
            )
        }
    } else {
        (
            0,
            0,
            0,
            BennaFusiCascade4::from_weights(&w_byte_head, 4_500),
            BennaFusiCascade4::from_weights(&w_conv_proj, 4_096),
            BennaFusiCascade4::from_weights(&w_ffn_gate, 4_096),
            BennaFusiCascade4::from_weights(&w_ffn_up, 4_096),
            BennaFusiCascade4::from_weights(&w_ffn_down, 4_096),
            BennaFusiCascade4::from_weights(&w_fast_in, 4_096),
            BennaFusiCascade4::from_weights(&w_med_to_fast, 4_096),
            BennaFusiCascade4::from_weights(&w_sens_fast, 4_096),
            BennaFusiCascade4::from_weights(&w_slow_to_med, 1_536),
            BennaFusiCascade4::from_weights(&w_med_to_slow, 4_096),
            BennaFusiCascade4::from_weights(&w_deep_to_slow, 1_536),
            BennaFusiCascade4::from_weights(&w_slow_to_deep, 4_096),
        )
    };

    Ok(ByteLatentBackbone {
        cfg,
        byte_embed,
        w_sens_fast,
        w_fast_in,
        a_fast_q15,
        b_fast,
        w_med_to_fast,
        w_byte_head,
        b_byte_head,
        conv_embed,
        w_conv_proj,
        w_ffn_gate,
        b_ffn_gate,
        w_ffn_up,
        b_ffn_up,
        w_ffn_down,
        b_ffn_down,
        w_dq,
        w_dk,
        w_dv,
        w_do,
        w_fast_to_med,
        w_med_in,
        a_med_q15,
        b_med,
        w_slow_to_med,
        w_law_mod,
        w_med_router,
        b_med_router,
        med_experts,
        w_med_to_slow,
        w_slow_in,
        a_slow_q15,
        b_slow,
        w_deep_to_slow,
        w_slow_router,
        b_slow_router,
        slow_experts,
        w_slow_to_deep,
        w_deep_in,
        a_deep_q15,
        b_deep,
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
        h_deep,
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
        total_bytes_seen,
        total_chunks_emitted,
        total_slow_steps,
        total_deep_steps,
        bptt_steps,
        med_bptt_updates,
        slow_bptt_updates,
        deep_bptt_updates,
    })
}

fn write_life_journal(w: &mut Writer, j: &EmbodiedLifeJournal) {
    w.u64(j.total_sensorium_bytes);
    w.u64(j.ostensive_events);
    w.u64(j.voluntary_library_reads);
    w.u64(j.chess_turns);
    w.u64(j.socratic_debates);
    w.u64(j.sealed_zone_refusals);
    w.u64(j.circadian_sleep_days);
    w.u64(j.sleep_replayed_episodes);
    w.u32(j.verified_citations.len() as u32);
    for &(vid, pg, z) in &j.verified_citations {
        w.u32(vid);
        w.u16(pg);
        w.u8(z);
    }
    w.u32(j.episodes.len() as u32);
    for ep in &j.episodes {
        w.u8(ep.source_tag as u8);
        w.u8(ep.zone_id);
        w.u32(ep.citation_volume_id);
        w.u16(ep.citation_page_idx);
        w.u32(ep.law_id);
        w.u64(ep.recorded_tick);
        w.i32(ep.salience_q12);
        w.vec_i32(&ep.sensory_flat_q12);
        w.bytes_lp(&ep.lived_bytes);
    }
}

fn read_life_journal(r: &mut Reader<'_>) -> Result<EmbodiedLifeJournal, String> {
    let total_sensorium_bytes = r.u64()?;
    let ostensive_events = r.u64()?;
    let voluntary_library_reads = r.u64()?;
    let chess_turns = r.u64()?;
    let socratic_debates = r.u64()?;
    let sealed_zone_refusals = r.u64()?;
    let circadian_sleep_days = r.u64()?;
    let sleep_replayed_episodes = r.u64()?;
    let n_cit = r.u32()? as usize;
    if n_cit > 10_000 {
        return Err("WMIND03 verified_citations count out of bounds".into());
    }
    let mut verified_citations = Vec::with_capacity(n_cit);
    for _ in 0..n_cit {
        let vid = r.u32()?;
        let pg = r.u16()?;
        let z = r.u8()?;
        if z >= SEALED_EVAL_ZONE_ID {
            return Err(format!("WMIND03 sealed zone {z} citation rejected fail-closed"));
        }
        verified_citations.push((vid, pg, z));
    }
    let n_ep = r.u32()? as usize;
    if n_ep > MAX_JOURNAL_EPISODES {
        return Err(format!("WMIND03 journal episodes {n_ep} > {MAX_JOURNAL_EPISODES}"));
    }
    let mut episodes = Vec::with_capacity(n_ep);
    for _ in 0..n_ep {
        let tag_u8 = r.u8()?;
        let source_tag = SensoriumSourceTag::from_u8(tag_u8)
            .ok_or_else(|| format!("WMIND03 invalid SensoriumSourceTag {tag_u8}"))?;
        let zone_id = r.u8()?;
        if zone_id >= SEALED_EVAL_ZONE_ID {
            return Err(format!("WMIND03 sealed zone {zone_id} episode rejected fail-closed"));
        }
        let citation_volume_id = r.u32()?;
        let citation_page_idx = r.u16()?;
        let law_id = r.u32()?;
        let recorded_tick = r.u64()?;
        let salience_q12 = r.i32()?;
        let sf = r.vec_i32()?;
        expect_len("journal.sensory_flat_q12", sf.len(), SENSORY_FLAT_DIM)?;
        let mut sensory_flat_q12 = [0i32; SENSORY_FLAT_DIM];
        sensory_flat_q12.copy_from_slice(&sf);
        let lived_bytes = r.bytes_lp()?.to_vec();
        episodes.push(JournalEpisode {
            source_tag,
            zone_id,
            citation_volume_id,
            citation_page_idx,
            law_id,
            recorded_tick,
            salience_q12,
            sensory_flat_q12,
            lived_bytes,
        });
    }
    Ok(EmbodiedLifeJournal {
        total_sensorium_bytes,
        ostensive_events,
        voluntary_library_reads,
        chess_turns,
        socratic_debates,
        sealed_zone_refusals,
        circadian_sleep_days,
        sleep_replayed_episodes,
        verified_citations,
        episodes,
    })
}

fn encode_wmind03_or_04_inner(
    resident: &RealMindDialogueResident,
    name: &str,
    mode: Wmind02PackMode,
    magic: &[u8; 8],
    version: u32,
    include_cascade: bool,
) -> Vec<u8> {
    let est_bl = resident
        .mind
        .byte_latent
        .as_ref()
        .map(|b| b.cfg.accounting_estimate().estimated_wmind03_shell_bytes)
        .unwrap_or(0);
    let est = resident.mind.backbone.cfg.estimated_wmind02_shell_bytes() + est_bl + 65_536;
    let mut w = Writer::new(est);
    w.buf.extend_from_slice(magic);
    w.u32(version);
    w.u8(mode as u8);
    w.u32(resident.resident_id_raw());
    w.bytes_lp(name.as_bytes());

    write_backbone_inner(&mut w, &resident.mind.backbone, Some(mode));
    write_memory(&mut w, &resident.mind.memory);
    write_elig(&mut w, &resident.mind.elig);
    w.u64(resident.mind.energy_budget_mj);
    w.u64(resident.mind.total_energy_spent_mj);
    w.u64(resident.mind.awake_ticks);
    w.u64(resident.mind.sleep_epochs);

    let sym_map = resident.sym_to_vocab_ref();
    w.u32(sym_map.len() as u32);
    for (&tid, &vid) in sym_map {
        w.u32(tid);
        w.u16(vid);
    }
    let vocab_map = resident.vocab_to_sym_ref();
    w.u32(vocab_map.len() as u32);
    for (&vid, sym) in vocab_map {
        w.u16(vid);
        w.bytes_lp(sym.as_bytes());
    }
    w.u16(resident.next_vocab_id_raw());
    w.i32(resident.online_lr_q12_raw());
    w.u32(resident.observed_seq_len() as u32);
    w.u64(resident.sleep_cycles());
    w.u32(resident.episodes_consolidated() as u32);
    w.u32(resident.teaching_turns() as u32);

    let kb_bytes = resident.kbank().to_bytes();
    w.bytes_lp(&kb_bytes);

    match &resident.mind.byte_latent {
        Some(bl) => {
            w.u8(1);
            write_byte_latent(&mut w, bl, mode, include_cascade);
        }
        None => {
            w.u8(0);
        }
    }
    write_life_journal(&mut w, &resident.mind.life_journal);

    let crc = crc32_pure_int(&w.buf);
    w.u32(crc);
    w.buf
}

/// Serialize a `RealMindDialogueResident` (including optional Wave 3 `ByteLatentBackbone` and
/// private `EmbodiedLifeJournal`) into canonical **`WMIND03\0`** binary format with IEEE CRC32!
pub fn encode_wmind03_bytes(
    resident: &RealMindDialogueResident,
    name: &str,
    mode: Wmind02PackMode,
) -> Vec<u8> {
    encode_wmind03_or_04_inner(resident, name, mode, WMIND03_MAGIC, WMIND03_VERSION, false)
}

/// Serialize a `RealMindDialogueResident` into canonical **`WMIND04\0`** binary format
/// (`#551`: 4-Clock `ByteLatentBackbone` + full 4-Tier `BennaFusiCascade4` plastic tiers in
/// `ExactE8I8` mode / compact 1-bit `2*E8` shell in `PackedE8Shell1Bit` mode + `EmbodiedLifeJournal` + CRC32).
pub fn encode_wmind04_bytes(
    resident: &RealMindDialogueResident,
    name: &str,
    mode: Wmind02PackMode,
) -> Vec<u8> {
    encode_wmind03_or_04_inner(resident, name, mode, WMIND04_MAGIC, WMIND04_VERSION, true)
}

/// Fail-closed deserialization supporting **`WMIND01\0`**, **`WMIND02\0`**, **`WMIND03\0`**
/// (legacy v3 AND v4), AND **`WMIND04\0`**, verifying magic, version, IEEE CRC32, S4 decay bounds,
/// `2*E8` shell indices, E4 Zone-15 journal safety, and exact byte consumption!
pub fn decode_wmind_bytes(bytes: &[u8]) -> Result<(RealMindDialogueResident, String), String> {
    if bytes.len() < 16 {
        return Err("WMIND truncated header".into());
    }
    let is_v1 = &bytes[0..8] == WMIND_MAGIC;
    let is_v2 = &bytes[0..8] == WMIND02_MAGIC;
    let is_v3 = &bytes[0..8] == WMIND03_MAGIC;
    let is_v4_magic = &bytes[0..8] == WMIND04_MAGIC;
    if !is_v1 && !is_v2 && !is_v3 && !is_v4_magic {
        return Err("WMIND bad magic (expected WMIND01, WMIND02, WMIND03, or WMIND04)".into());
    }
    let body_len = bytes.len() - 4;
    let expected_crc = u32::from_le_bytes(bytes[body_len..].try_into().unwrap());
    let actual_crc = crc32_pure_int(&bytes[..body_len]);
    if actual_crc != expected_crc {
        return Err(format!(
            "WMIND CRC32 mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
        ));
    }

    let mut r = Reader::new(&bytes[..body_len]);
    let _ = r.take(8)?; // magic
    let ver = r.u32()?;
    let wmind02_mode = if is_v1 {
        if ver != WMIND_VERSION {
            return Err(format!("WMIND01 unsupported version {ver}"));
        }
        None
    } else if is_v2 {
        if ver != WMIND02_VERSION {
            return Err(format!("WMIND02 unsupported version {ver}"));
        }
        Some(Wmind02PackMode::from_u8(r.u8()?)?)
    } else if is_v3 {
        if ver != WMIND03_LEGACY_VERSION && ver != WMIND03_VERSION {
            return Err(format!("WMIND03 unsupported version {ver}"));
        }
        Some(Wmind02PackMode::from_u8(r.u8()?)?)
    } else {
        if ver != WMIND04_VERSION {
            return Err(format!("WMIND04 unsupported version {ver}"));
        }
        Some(Wmind02PackMode::from_u8(r.u8()?)?)
    };
    let resident_id = r.u32()?;
    let name = r.string_lp()?;

    let backbone = read_backbone_inner(&mut r, wmind02_mode)?;
    let memory = read_memory(&mut r)?;
    let elig = read_elig(&mut r)?;
    let bptt = if is_v1 {
        read_bptt(&mut r)?
    } else {
        SleepBpttState::new(&backbone)
    };
    let energy_budget_mj = r.u64()?;
    let total_energy_spent_mj = r.u64()?;
    let awake_ticks = r.u64()?;
    let sleep_epochs = r.u64()?;

    let mut mind = BlanketEnforcedResident::from_parts(
        resident_id,
        backbone,
        memory,
        elig,
        bptt,
        KBank::new(),
        energy_budget_mj,
        total_energy_spent_mj,
        awake_ticks,
        sleep_epochs,
    );

    let n_sym = r.u32()? as usize;
    let mut sym_to_vocab = BTreeMap::new();
    for _ in 0..n_sym {
        let tid = r.u32()?;
        let vid = r.u16()?;
        sym_to_vocab.insert(tid, vid);
    }
    let n_voc = r.u32()? as usize;
    let mut vocab_to_sym = BTreeMap::new();
    for _ in 0..n_voc {
        let vid = r.u16()?;
        let sym = r.string_lp()?;
        vocab_to_sym.insert(vid, sym);
    }
    let next_vocab_id = r.u16()?;
    let online_lr_q12 = r.i32()?;
    let observed_seq_len = r.u32()? as usize;
    let sleep_cycles = r.u64()?;
    let episodes_consolidated = r.u32()? as usize;
    let teaching_turns = r.u32()? as usize;

    let kb_slice = r.bytes_lp()?;
    let kbank = KBank::from_bytes(kb_slice)?;

    if is_v3 || is_v4_magic {
        let mode = wmind02_mode.unwrap();
        let is_v4 = is_v4_magic || ver == WMIND03_VERSION;
        let has_bl = r.u8()?;
        if has_bl > 1 {
            return Err(format!("WMIND03/04 invalid has_byte_latent flag {has_bl}"));
        }
        if has_bl == 1 {
            mind.byte_latent = Some(read_byte_latent(&mut r, mode, is_v4, is_v4_magic)?);
        }
        mind.life_journal = read_life_journal(&mut r)?;
    }

    if r.pos != body_len {
        return Err(format!(
            "WMIND trailing bytes: parsed {} of {}",
            r.pos, body_len
        ));
    }

    let resident = RealMindDialogueResident::from_checkpoint_parts(
        resident_id,
        mind,
        sym_to_vocab,
        vocab_to_sym,
        next_vocab_id,
        online_lr_q12,
        observed_seq_len,
        sleep_cycles,
        episodes_consolidated,
        teaching_turns,
        kbank,
    );
    Ok((resident, name))
}

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Atomic temp-file + `sync_all()` + `std::fs::rename` persistence for `WMIND01` checkpoints.
pub fn save_wmind_to_path(
    resident: &RealMindDialogueResident,
    path: impl AsRef<Path>,
    name: &str,
) -> Result<(), String> {
    let path = path.as_ref();
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => {
            std::fs::create_dir_all(p)
                .map_err(|e| format!("create_dir_all {}: {e}", p.display()))?;
            p
        }
        _ => Path::new("."),
    };
    let bytes = encode_wmind_bytes(resident, name);
    let base = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("resident.wmind");
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{base}.tmp.{}.{seq}", std::process::id()));

    let write_res = (|| -> Result<(), String> {
        let mut f = std::fs::File::create(&tmp_path)
            .map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
        f.write_all(&bytes)
            .map_err(|e| format!("write {}: {e}", tmp_path.display()))?;
        f.sync_all()
            .map_err(|e| format!("sync {}: {e}", tmp_path.display()))?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(e) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!(
            "atomic rename {} -> {}: {e}",
            tmp_path.display(),
            path.display()
        ));
    }
    Ok(())
}

pub fn save_wmind02_to_path(
    resident: &RealMindDialogueResident,
    path: impl AsRef<Path>,
    name: &str,
    mode: Wmind02PackMode,
) -> Result<(), String> {
    let path = path.as_ref();
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => {
            std::fs::create_dir_all(p)
                .map_err(|e| format!("create_dir_all {}: {e}", p.display()))?;
            p
        }
        _ => Path::new("."),
    };
    let bytes = encode_wmind02_bytes(resident, name, mode);
    let base = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("resident.wmind");
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{base}.tmp.{}.{seq}", std::process::id()));

    let write_res = (|| -> Result<(), String> {
        let mut f = std::fs::File::create(&tmp_path)
            .map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
        f.write_all(&bytes)
            .map_err(|e| format!("write {}: {e}", tmp_path.display()))?;
        f.sync_all()
            .map_err(|e| format!("sync {}: {e}", tmp_path.display()))?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(e) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!(
            "atomic rename {} -> {}: {e}",
            tmp_path.display(),
            path.display()
        ));
    }
    Ok(())
}

pub fn save_wmind03_to_path(
    resident: &RealMindDialogueResident,
    path: impl AsRef<Path>,
    name: &str,
    mode: Wmind02PackMode,
) -> Result<(), String> {
    let path = path.as_ref();
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => {
            std::fs::create_dir_all(p)
                .map_err(|e| format!("create_dir_all {}: {e}", p.display()))?;
            p
        }
        _ => Path::new("."),
    };
    let bytes = encode_wmind03_bytes(resident, name, mode);
    let base = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("resident.wmind");
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{base}.tmp.{}.{seq}", std::process::id()));

    let write_res = (|| -> Result<(), String> {
        let mut f = std::fs::File::create(&tmp_path)
            .map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
        f.write_all(&bytes)
            .map_err(|e| format!("write {}: {e}", tmp_path.display()))?;
        f.sync_all()
            .map_err(|e| format!("sync {}: {e}", tmp_path.display()))?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(e) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!(
            "atomic rename {} -> {}: {e}",
            tmp_path.display(),
            path.display()
        ));
    }
    Ok(())
}

pub fn save_wmind04_to_path(
    resident: &RealMindDialogueResident,
    path: impl AsRef<Path>,
    name: &str,
    mode: Wmind02PackMode,
) -> Result<(), String> {
    let path = path.as_ref();
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => {
            std::fs::create_dir_all(p)
                .map_err(|e| format!("create_dir_all {}: {e}", p.display()))?;
            p
        }
        _ => Path::new("."),
    };
    let bytes = encode_wmind04_bytes(resident, name, mode);
    let base = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("resident.wmind");
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{base}.tmp.{}.{seq}", std::process::id()));

    let write_res = (|| -> Result<(), String> {
        let mut f = std::fs::File::create(&tmp_path)
            .map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
        f.write_all(&bytes)
            .map_err(|e| format!("write {}: {e}", tmp_path.display()))?;
        f.sync_all()
            .map_err(|e| format!("sync {}: {e}", tmp_path.display()))?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(e) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!(
            "atomic rename {} -> {}: {e}",
            tmp_path.display(),
            path.display()
        ));
    }
    Ok(())
}

pub fn load_wmind_from_path(
    path: impl AsRef<Path>,
) -> Result<(RealMindDialogueResident, String), String> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    decode_wmind_bytes(&bytes)
}
