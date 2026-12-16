//! `wrela-gpu::k_hypernet` — Mechanism #3: Law-Conditioned `100B -> 1T` `K-HyperNet`
//! On-the-Fly Workgroup-SRAM Expert Generator + Benna-Fusi Sparse CoW Counterexample Overlay.
//!
//! **CORE INVARIANTS (ZERO FLOATS, STRICT SHANNON / R2 HONESTY, `<= 16 KiB` SRAM)**:
//! - **Zero floating-point arithmetic**: every generator expansion, `2*E8` lattice snap,
//!   Benna-Fusi 4-tier cascade update, Sleep `ParAD` reverse-mode generator refactoring step,
//!   and GPU WGSL matvec uses strictly deterministic `i8`/`i16`/`i32`/`i64`/`u32`/`u64`.
//! - **Portable `<= 16 KiB` Workgroup SRAM (`R3`)**: `K_HYPERNET_MATVEC_WGSL` uses exactly
//!   **`5,792` bytes (`5.66 KiB`)** of `var<workgroup>` SRAM and passes `validate_wgsl_zero_float`
//!   (`naga` parser + uniformity + zero-float certification).
//! - **Exact `0-LSB` GPU == CPU Reference Parity**: Apple M4 Metal / Vulkan GPU execution matches
//!   `k_hypernet_matvec_cpu_ref` bit-for-bit across all inputs, regimes, `2*E8` snaps, and overlays.
//! - **Strict Shannon / R2 Accounting (`WRELA_FRONTIER_RESOURCE_MODEL.md:61,257-269`)**:
//!   Every receipt reports ALL FOUR counts strictly separately:
//!   1. `virtual_addressable_positions` (`100B` / `1T` generated virtual slots — NEVER conflated
//!      with learned degrees of freedom),
//!   2. `learned_r2_degrees_of_freedom` & exact stored bytes (seeds + TT cores + overlays + meta),
//!   3. `peak_residency_bytes` (host, device VRAM, workgroup SRAM, shared immutable, private CoW),
//!   4. `active_ops_per_tick` & `active_positions_per_decision`.

use crate::audit::{validate_wgsl_zero_float, WgslAuditReport};
use crate::host::{map_and_read_buffer, GpuContext, GpuDeviceInfo, GpuError};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::time::Instant;
use wgpu::util::DeviceExt;
use wrela_host::fnv1a_64;

/// Generator tensor-train / bilinear rank `R = 8` (exact match to `2*E8` 8-lane blocks).
pub const K_HYPERNET_RANK: usize = 8;

/// Exact static `var<workgroup>` SRAM usage of `K_HYPERNET_MATVEC_WGSL` in bytes:
/// - `wg_g_law`: 64 × 4 B = 256 B
/// - `wg_m_law`: 64 × 4 B = 256 B
/// - `wg_g_ctx`: 8 × 4 B = 32 B
/// - `wg_col_hi`: 512 × 4 B = 2,048 B
/// - `wg_col_lo`: 512 × 4 B = 2,048 B
/// - `wg_u_mod`: 32 × 4 B = 128 B
/// - `wg_red_lo`: 128 × 4 B = 512 B
/// - `wg_red_hi`: 128 × 4 B = 512 B
/// Total = 5,792 bytes (`5.66 KiB <= 16,384 B` AuditWGSL portable cap).
pub const K_HYPERNET_WORKGROUP_SRAM_BYTES: usize = 5_792;

/// Portable AuditWGSL workgroup SRAM ceiling (`16 KiB`).
pub const K_HYPERNET_WORKGROUP_SRAM_CAP_BYTES: usize = 16_384;

/// Maximum `col_hi_len` or `col_lo_len` supported inside the `5,792 B` workgroup SRAM tiles
/// (`64 × 64 = 4,096` max `in_dim` per expert).
pub const K_HYPERNET_MAX_FACTOR_LEN: usize = 64;

/// Output rows computed in parallel per workgroup (`@workgroup_size(32, 4, 1)`).
pub const K_HYPERNET_ROWS_PER_WG: usize = 4;

/// Bytes per learned `LawGeneratorSeed` (`G_law[8][8]` + `M_law[8][8]` = `128 B`).
pub const K_HYPERNET_SEED_BYTES: usize = 128;

/// Certified pure-integer Law-Conditioned `K-HyperNet` On-the-Fly Workgroup-SRAM Expert Generator
/// + `2*E8` Lattice Snap + Sparse CoW Benna-Fusi Overlay MatVec WGSL shader (ZERO FLOATS!).
pub const K_HYPERNET_MATVEC_WGSL: &str = r#"
// Pure-integer Law-Conditioned K-HyperNet On-the-Fly Workgroup-SRAM Expert MatVec (ZERO FLOATS)
// Workgroup SRAM: 5,792 bytes (<= 16,384 B portable AuditWGSL cap).

struct I64 {
    lo: u32,
    hi: i32,
};

struct KHyperNetUniform {
    dims0: vec4<u32>,         // x=out_dim, y=in_dim, z=row_lo_len, w=col_lo_len
    dims1: vec4<u32>,         // x=row_hi_len, y=col_hi_len, z=law_id, w=layer_id
    dims2: vec4<u32>,         // x=epistemic_regime, y=overlay_len, z=out_shift, w=seed_stride_words
    ctx0: vec4<i32>,          // semantic_context_q8[0..4]
    ctx1: vec4<i32>,          // semantic_context_q8[4..8]
    layer_offsets: vec4<u32>, // u32 word offsets into tt_cores_packed: row_hi, row_lo, col_hi, col_lo
};

@group(0) @binding(0) var<storage, read> law_seeds_packed : array<u32>;
@group(0) @binding(1) var<storage, read> tt_cores_packed : array<u32>;
@group(0) @binding(2) var<storage, read> overlay_entries : array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> input_x : array<i32>;
@group(0) @binding(4) var<uniform> cfg : KHyperNetUniform;
@group(0) @binding(5) var<storage, read_write> output_y : array<i32>;

var<workgroup> wg_g_law : array<i32, 64>;
var<workgroup> wg_m_law : array<i32, 64>;
var<workgroup> wg_g_ctx : array<i32, 8>;
var<workgroup> wg_col_hi : array<i32, 512>;
var<workgroup> wg_col_lo : array<i32, 512>;
var<workgroup> wg_u_mod : array<i32, 32>;
var<workgroup> wg_red_lo : array<u32, 128>;
var<workgroup> wg_red_hi : array<i32, 128>;

fn i64_zero() -> I64 {
    return I64(0u, 0i);
}

fn i64_from_i32(v: i32) -> I64 {
    return I64(bitcast<u32>(v), v >> 31u);
}

fn i64_add(a: I64, b: I64) -> I64 {
    let lo = a.lo + b.lo;
    let carry = select(0i, 1i, lo < a.lo);
    return I64(lo, a.hi + b.hi + carry);
}

fn i64_shr_sat_i32(a: I64, shift_raw: u32) -> i32 {
    let s = shift_raw & 31u;
    var slo: u32 = a.lo;
    var shi: i32 = a.hi;
    if (s > 0u) {
        slo = (a.lo >> s) | (bitcast<u32>(a.hi) << (32u - s));
        shi = a.hi >> s;
    }
    let sign_ext = bitcast<i32>(slo) >> 31u;
    if (shi == sign_ext) {
        return bitcast<i32>(slo);
    }
    if (shi >= 0i) {
        return 2147483647i;
    }
    return bitcast<i32>(0x80000000u);
}

fn unpack_i8(word: u32, byte_idx: u32) -> i32 {
    let shift = (byte_idx & 3u) * 8u;
    let raw = (word >> shift) & 0xFFu;
    return bitcast<i32>(raw << 24u) >> 24u;
}

fn read_seed_i8(word_base: u32, byte_idx: u32) -> i32 {
    let w = law_seeds_packed[word_base + (byte_idx >> 2u)];
    return unpack_i8(w, byte_idx & 3u);
}

fn read_core_i8(word_base: u32, byte_idx: u32) -> i32 {
    let w = tt_cores_packed[word_base + (byte_idx >> 2u)];
    return unpack_i8(w, byte_idx & 3u);
}

fn regime_hash_i8(regime: u32, layer_id: u32, k: u32) -> i32 {
    var x: u32 = (regime * 2654435761u) ^ (layer_id * 2246822519u) ^ ((k + 1u) * 3266489917u);
    x = (x ^ (x >> 16u)) * 2246822507u;
    x = (x ^ (x >> 13u)) * 3266489909u;
    x = x ^ (x >> 16u);
    let centered = i32(x & 0x7Fu) - 64i;
    return centered;
}

fn ctx_lane(k: u32) -> i32 {
    switch (k) {
        case 0u: { return cfg.ctx0.x; }
        case 1u: { return cfg.ctx0.y; }
        case 2u: { return cfg.ctx0.z; }
        case 3u: { return cfg.ctx0.w; }
        case 4u: { return cfg.ctx1.x; }
        case 5u: { return cfg.ctx1.y; }
        case 6u: { return cfg.ctx1.z; }
        default: { return cfg.ctx1.w; }
    }
}

fn clamp_i32(v: i32, lo: i32, hi: i32) -> i32 {
    return min(max(v, lo), hi);
}

fn find_overlay_deltas(row_idx: u32, c_block: u32) -> vec2<u32> {
    let n = cfg.dims2.y;
    if (n == 0u) {
        return vec2<u32>(0u, 0u);
    }
    var lo: u32 = 0u;
    var hi: u32 = n;
    for (var iter: u32 = 0u; iter < 24u; iter = iter + 1u) {
        if (lo >= hi) {
            break;
        }
        let mid = lo + ((hi - lo) >> 1u);
        let e = overlay_entries[mid];
        if (e.x == row_idx && e.y == c_block) {
            return vec2<u32>(e.z, e.w);
        }
        let less = (e.x < row_idx) || (e.x == row_idx && e.y < c_block);
        if (less) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return vec2<u32>(0u, 0u);
}

@compute @workgroup_size(32, 4, 1)
fn k_hypernet_matvec_main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let tid = ly * 32u + lx; // 0..127

    let out_dim = cfg.dims0.x;
    let in_dim = cfg.dims0.y;
    let row_lo_len = cfg.dims0.z;
    let col_lo_len = cfg.dims0.w;
    let col_hi_len = cfg.dims1.y;
    let law_id = cfg.dims1.z;
    let layer_id = cfg.dims1.w;
    let regime = cfg.dims2.x;
    let out_shift = cfg.dims2.z;
    let seed_word_base = law_id * cfg.dims2.w;

    // 1. Collaboratively stage 128 B law generator seed (G_law + M_law) into workgroup SRAM.
    if (tid < 64u) {
        wg_g_law[tid] = read_seed_i8(seed_word_base, tid);
        wg_m_law[tid] = read_seed_i8(seed_word_base, tid + 64u);
    }

    // 2. Collaboratively stage col_core_hi and col_core_lo into workgroup SRAM.
    let col_hi_elems = col_hi_len * 8u;
    let col_lo_elems = col_lo_len * 8u;
    for (var i: u32 = tid; i < col_hi_elems; i = i + 128u) {
        wg_col_hi[i] = read_core_i8(cfg.layer_offsets.z, i);
    }
    for (var j: u32 = tid; j < col_lo_elems; j = j + 128u) {
        wg_col_lo[j] = read_core_i8(cfg.layer_offsets.w, j);
    }
    workgroupBarrier();

    // 3. Compute law-conditioned regime+context modulation vector g_ctx[0..8].
    if (tid < 8u) {
        let m = tid;
        var acc: i32 = 0i;
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let cmix = clamp_i32(ctx_lane(k) + regime_hash_i8(regime, layer_id, k), -127i, 127i);
            acc = acc + cmix * wg_m_law[k * 8u + m];
        }
        wg_g_ctx[m] = clamp_i32(acc >> 7u, -127i, 127i);
    }
    workgroupBarrier();

    // 4. Compute row-side law-conditioned generator factors wg_u_mod[ly][0..8] for the 4 rows.
    let row_idx = wg_id.x * 4u + ly;
    if (lx < 8u) {
        let m = lx;
        var u_mod_val: i32 = 0i;
        if (row_idx < out_dim) {
            let r_hi = row_idx / row_lo_len;
            let r_lo = row_idx - r_hi * row_lo_len;
            var u_law_acc: i32 = 0i;
            for (var k: u32 = 0u; k < 8u; k = k + 1u) {
                let rh = read_core_i8(cfg.layer_offsets.x, r_hi * 8u + k);
                let rl = read_core_i8(cfg.layer_offsets.y, r_lo * 8u + k);
                let uk = (rh * rl) >> 7u;
                u_law_acc = u_law_acc + uk * wg_g_law[k * 8u + m];
            }
            let u_law = clamp_i32(u_law_acc >> 7u, -1024i, 1024i);
            let mod_term = (u_law * wg_g_ctx[m]) >> 9u;
            u_mod_val = clamp_i32(u_law + mod_term, -1024i, 1024i);
        }
        wg_u_mod[ly * 8u + m] = u_mod_val;
    }
    workgroupBarrier();

    // 5. Split-K on-the-fly 2*E8 weight expansion + Benna-Fusi CoW overlay + exact 64-bit MAC.
    var total: I64 = i64_zero();
    let num_blocks = in_dim >> 3u;
    if (row_idx < out_dim) {
        let u0 = wg_u_mod[ly * 8u + 0u];
        let u1 = wg_u_mod[ly * 8u + 1u];
        let u2 = wg_u_mod[ly * 8u + 2u];
        let u3 = wg_u_mod[ly * 8u + 3u];
        let u4 = wg_u_mod[ly * 8u + 4u];
        let u5 = wg_u_mod[ly * 8u + 5u];
        let u6 = wg_u_mod[ly * 8u + 6u];
        let u7 = wg_u_mod[ly * 8u + 7u];

        for (var c_block: u32 = lx; c_block < num_blocks; c_block = c_block + 32u) {
            let col_base = c_block << 3u;
            let c_hi = col_base / col_lo_len;
            let c_lo_base = col_base - c_hi * col_lo_len;
            let ch_off = c_hi * 8u;

            let ch0 = wg_col_hi[ch_off + 0u];
            let ch1 = wg_col_hi[ch_off + 1u];
            let ch2 = wg_col_hi[ch_off + 2u];
            let ch3 = wg_col_hi[ch_off + 3u];
            let ch4 = wg_col_hi[ch_off + 4u];
            let ch5 = wg_col_hi[ch_off + 5u];
            let ch6 = wg_col_hi[ch_off + 6u];
            let ch7 = wg_col_hi[ch_off + 7u];

            var w_even : array<i32, 8>;
            var w_res : array<i32, 8>;
            var sum_even: i32 = 0i;
            for (var j: u32 = 0u; j < 8u; j = j + 1u) {
                let cl_off = (c_lo_base + j) * 8u;
                let s =
                    u0 * ((ch0 * wg_col_lo[cl_off + 0u]) >> 7u) +
                    u1 * ((ch1 * wg_col_lo[cl_off + 1u]) >> 7u) +
                    u2 * ((ch2 * wg_col_lo[cl_off + 2u]) >> 7u) +
                    u3 * ((ch3 * wg_col_lo[cl_off + 3u]) >> 7u) +
                    u4 * ((ch4 * wg_col_lo[cl_off + 4u]) >> 7u) +
                    u5 * ((ch5 * wg_col_lo[cl_off + 5u]) >> 7u) +
                    u6 * ((ch6 * wg_col_lo[cl_off + 6u]) >> 7u) +
                    u7 * ((ch7 * wg_col_lo[cl_off + 7u]) >> 7u);
                let w_raw = clamp_i32(s >> 9u, -126i, 126i);
                let ev = w_raw & (-2i);
                w_even[j] = ev;
                w_res[j] = w_raw - ev;
                sum_even = sum_even + ev;
            }

            // Exact 2*E8 D8 parity snap: all entries even in [-126, 126] and sum % 4 == 0.
            if ((sum_even & 3i) != 0i) {
                var adj_idx: u32 = 8u;
                for (var j: u32 = 0u; j < 8u; j = j + 1u) {
                    if (w_res[j] == 1i && w_even[j] <= 124i) {
                        adj_idx = j;
                        break;
                    }
                }
                if (adj_idx < 8u) {
                    w_even[adj_idx] = w_even[adj_idx] + 2i;
                } else if (w_even[0] <= 124i) {
                    w_even[0] = w_even[0] + 2i;
                } else {
                    w_even[0] = w_even[0] - 2i;
                }
            }

            // Apply sparse Benna-Fusi CoW counterexample overlay delta (O(log N), 0 when empty).
            let ov = find_overlay_deltas(row_idx, c_block);
            var block_acc: i32 = 0i;
            for (var j: u32 = 0u; j < 8u; j = j + 1u) {
                let d_word = select(ov.x, ov.y, j >= 4u);
                let delta = unpack_i8(d_word, j & 3u);
                let w_eff = clamp_i32(w_even[j] + delta, -128i, 127i);
                let x_val = clamp_i32(input_x[col_base + j], -32768i, 32767i);
                block_acc = block_acc + w_eff * x_val;
            }
            total = i64_add(total, i64_from_i32(block_acc));
        }
    }

    wg_red_lo[tid] = total.lo;
    wg_red_hi[tid] = total.hi;
    workgroupBarrier();

    // 6. Exact 64-bit split-K tree reduction across the 32 lanes of each row.
    for (var stride: u32 = 16u; stride > 0u; stride = stride >> 1u) {
        if (lx < stride) {
            let a = I64(wg_red_lo[tid], wg_red_hi[tid]);
            let b = I64(wg_red_lo[tid + stride], wg_red_hi[tid + stride]);
            let s = i64_add(a, b);
            wg_red_lo[tid] = s.lo;
            wg_red_hi[tid] = s.hi;
        }
        workgroupBarrier();
    }

    if (lx == 0u && row_idx < out_dim) {
        let sum_all = I64(wg_red_lo[tid], wg_red_hi[tid]);
        output_y[row_idx] = i64_shr_sat_i32(sum_all, out_shift);
    }
}
"#;

/// Canonical scale presets for Mechanism #3 Law-Conditioned `K-HyperNet`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KHyperNetScale {
    /// Compact showdown / fast unit profile (`128 × 128` active expert, `16` laws, `8` regimes).
    ShowdownCompact,
    /// `100B+` virtual addressable positions (`16` layers × `256` laws × `8` regimes × `4` semantic
    /// slots × `1024 × 1024` = `137,438,953,472` virtual positions; Top-2 active = `33.55M` ops/tick).
    Scale100B,
    /// `1T+` virtual addressable positions (`32` layers × `512` laws × `8` regimes × `8` semantic
    /// slots × `1024 × 1024` = `1,099,511,627,776` virtual positions; Top-2 active = `67.11M` ops/tick).
    Scale1T,
}

/// Complete immutable shape specification for a Law-Conditioned `K-HyperNet`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KHyperNetConfig {
    pub label: String,
    pub num_layers: usize,
    pub num_laws: usize,
    pub num_regimes: usize,
    pub num_semantic_slots: usize,
    pub row_hi_len: usize,
    pub row_lo_len: usize,
    pub col_hi_len: usize,
    pub col_lo_len: usize,
    /// Active experts routed per layer per cognitive tick (default `2` for Top-2 MoE).
    pub top_k_active: usize,
    /// Output arithmetic right-shift (`>> out_shift`) applied after 64-bit accumulation.
    pub out_shift: u32,
}

impl KHyperNetConfig {
    pub fn for_scale(scale: KHyperNetScale) -> Self {
        match scale {
            KHyperNetScale::ShowdownCompact => Self {
                label: "showdown-compact".into(),
                num_layers: 2,
                num_laws: 16,
                num_regimes: 8,
                num_semantic_slots: 4,
                row_hi_len: 8,
                row_lo_len: 8,
                col_hi_len: 8,
                col_lo_len: 8,
                top_k_active: 2,
                out_shift: 7,
            },
            KHyperNetScale::Scale100B => Self {
                label: "100B-virtual".into(),
                num_layers: 16,
                num_laws: 256,
                num_regimes: 8,
                num_semantic_slots: 4,
                row_hi_len: 32,
                row_lo_len: 32,
                col_hi_len: 32,
                col_lo_len: 32,
                top_k_active: 2,
                out_shift: 9,
            },
            KHyperNetScale::Scale1T => Self {
                label: "1T-virtual".into(),
                num_layers: 32,
                num_laws: 512,
                num_regimes: 8,
                num_semantic_slots: 8,
                row_hi_len: 32,
                row_lo_len: 32,
                col_hi_len: 32,
                col_lo_len: 32,
                top_k_active: 2,
                out_shift: 9,
            },
        }
    }

    pub fn out_dim(&self) -> usize {
        self.row_hi_len * self.row_lo_len
    }

    pub fn in_dim(&self) -> usize {
        self.col_hi_len * self.col_lo_len
    }

    pub fn positions_per_virtual_expert(&self) -> u64 {
        (self.out_dim() as u64) * (self.in_dim() as u64)
    }

    pub fn total_virtual_experts(&self) -> u64 {
        (self.num_layers as u64)
            * (self.num_laws as u64)
            * (self.num_regimes as u64)
            * (self.num_semantic_slots as u64)
    }

    /// Count #1 (Shannon/R2): Total reachable virtual addressable weight positions.
    /// Explicitly distinct from independently learned degrees of freedom!
    pub fn virtual_addressable_positions(&self) -> u64 {
        self.total_virtual_experts() * self.positions_per_virtual_expert()
    }

    /// Count #4 (Shannon/R2): Active integer MAC operations per full-stack cognitive tick
    /// (`num_layers * top_k_active * out_dim * in_dim`).
    pub fn active_ops_per_tick(&self) -> u64 {
        (self.num_layers as u64)
            * (self.top_k_active as u64)
            * self.positions_per_virtual_expert()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.num_layers == 0 || self.num_laws == 0 || self.num_regimes == 0 {
            return Err("KHyperNetConfig requires non-zero layers, laws, and regimes".into());
        }
        if self.row_hi_len == 0
            || self.row_lo_len == 0
            || self.col_hi_len == 0
            || self.col_lo_len == 0
        {
            return Err("KHyperNetConfig factor lengths must be > 0".into());
        }
        if self.col_hi_len > K_HYPERNET_MAX_FACTOR_LEN
            || self.col_lo_len > K_HYPERNET_MAX_FACTOR_LEN
        {
            return Err(format!(
                "col_hi_len ({}) and col_lo_len ({}) must be <= {K_HYPERNET_MAX_FACTOR_LEN} to fit 5,792 B workgroup SRAM",
                self.col_hi_len, self.col_lo_len
            ));
        }
        if self.col_lo_len % 8 != 0 {
            return Err(format!(
                "col_lo_len ({}) must be a multiple of 8 for 2*E8 block alignment",
                self.col_lo_len
            ));
        }
        Ok(())
    }
}

/// Law-Conditioned Generator Key `(layer_id, active_kbank_law_id, epistemic_regime, semantic_context_q8)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LawConditionedKey {
    pub layer_id: u32,
    pub active_kbank_law_id: u32,
    pub epistemic_regime: u32,
    pub semantic_context_q8: [i8; 8],
}

impl LawConditionedKey {
    pub fn new(
        layer_id: u32,
        active_kbank_law_id: u32,
        epistemic_regime: u32,
        semantic_context_q8: [i8; 8],
    ) -> Self {
        Self {
            layer_id,
            active_kbank_law_id,
            epistemic_regime,
            semantic_context_q8,
        }
    }
}

/// Learned `128 B` pure-integer generator seed for one `KBank` law (`G_law[8][8]` + `M_law[8][8]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LawGeneratorSeed {
    /// Core bilinear law matrix `G_law[k * 8 + m]` (`64 B`, signed `i8`).
    pub g_law: [i8; 64],
    /// Regime & semantic-context modulation matrix `M_law[k * 8 + m]` (`64 B`, signed `i8`).
    pub m_law: [i8; 64],
    /// High-precision `i32` sleep `ParAD` master accumulator for `g_law` (Q4 fixed-point).
    pub master_g_law: [i32; 64],
    /// High-precision `i32` sleep `ParAD` master accumulator for `m_law` (Q4 fixed-point).
    pub master_m_law: [i32; 64],
    /// Immutable base-seed version number (bumped strictly on sleep refactoring!).
    pub version: u32,
}

impl LawGeneratorSeed {
    pub fn deterministic(law_id: u32, seed: u64) -> Self {
        let mut s = seed ^ (law_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x4B48_5950;
        let mut next_i8 = || -> i8 {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (((z % 161) as i32) - 80) as i8
        };
        let mut g_law = [0i8; 64];
        let mut m_law = [0i8; 64];
        let mut master_g_law = [0i32; 64];
        let mut master_m_law = [0i32; 64];
        for i in 0..64 {
            // Keep diagonal slightly stronger for well-conditioned initial rank-8 maps.
            let is_diag = (i / 8) == (i % 8);
            let gv = if is_diag {
                (next_i8() as i32 / 2 + 56).clamp(-120, 120) as i8
            } else {
                next_i8()
            };
            let mv = (next_i8() as i32 / 2) as i8;
            g_law[i] = gv;
            m_law[i] = mv;
            master_g_law[i] = (gv as i32) << 4;
            master_m_law[i] = (mv as i32) << 4;
        }
        Self {
            g_law,
            m_law,
            master_g_law,
            master_m_law,
            version: 1,
        }
    }
}

/// Shared Tensor-Train factor cores for one layer (shared across all laws, regimes, contexts).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerTtCores {
    pub row_core_hi: Vec<i8>, // row_hi_len * 8
    pub row_core_lo: Vec<i8>, // row_lo_len * 8
    pub col_core_hi: Vec<i8>, // col_hi_len * 8
    pub col_core_lo: Vec<i8>, // col_lo_len * 8
}

impl LayerTtCores {
    pub fn deterministic(cfg: &KHyperNetConfig, layer_id: usize, seed: u64) -> Self {
        let mut s = seed ^ ((layer_id as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95));
        let mut gen = |len: usize| -> Vec<i8> {
            let mut out = Vec::with_capacity(len);
            for idx in 0..len {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s ^ (idx as u64);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                // Keep TT factors well-scaled in [-96, 96] so (a*b)>>7 has clean dynamic range.
                let v = (((z % 193) as i32) - 96) as i8;
                out.push(v);
            }
            out
        };
        Self {
            row_core_hi: gen(cfg.row_hi_len * K_HYPERNET_RANK),
            row_core_lo: gen(cfg.row_lo_len * K_HYPERNET_RANK),
            col_core_hi: gen(cfg.col_hi_len * K_HYPERNET_RANK),
            col_core_lo: gen(cfg.col_lo_len * K_HYPERNET_RANK),
        }
    }

    pub fn stored_bytes(&self) -> usize {
        self.row_core_hi.len()
            + self.row_core_lo.len()
            + self.col_core_hi.len()
            + self.col_core_lo.len()
    }
}

/// One Benna-Fusi 4-tier pure-integer synaptic cascade entry covering an 8-weight `2*E8` block.
///
/// Tier 0 (`u0`, fast volatile) absorbs awake counterexamples in `O(1)`; conservative integer
/// diffusive coupling transfers persistent signal into deeper tiers (`u1 -> u2 -> u3`) while
/// resisting catastrophic forgetting.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BennaFusiBlockEntry {
    pub row_idx: u32,
    pub col_block: u32,
    /// 4-tier cascade `[tier][lane 0..8]` in signed `i16` (`u0` = fast active delta in Q3).
    pub tiers: [[i16; 8]; 4],
    pub base_seed_version: u32,
    pub write_count: u32,
}

impl BennaFusiBlockEntry {
    pub fn new(row_idx: u32, col_block: u32, base_seed_version: u32) -> Self {
        Self {
            row_idx,
            col_block,
            tiers: [[0i16; 8]; 4],
            base_seed_version,
            write_count: 0,
        }
    }

    /// Apply an awake counterexample delta to tier 0 and diffuse conservatively across tiers 0..3.
    pub fn apply_delta_and_cascade(&mut self, delta_q3: &[i16; 8]) {
        for j in 0..8 {
            let mut u0 = (self.tiers[0][j] as i32 + delta_q3[j] as i32).clamp(-1024, 1024);
            let mut u1 = self.tiers[1][j] as i32;
            let mut u2 = self.tiers[2][j] as i32;
            let mut u3 = self.tiers[3][j] as i32;

            // Benna-Fusi conservative multi-timescale integer diffusive coupling:
            // g01 = 1/4, g12 = 1/8, g23 = 1/16, anchor leak on u3 = 1/32.
            let f01 = (u0 - u1) >> 2;
            let f12 = (u1 - u2) >> 3;
            let f23 = (u2 - u3) >> 4;
            u0 = (u0 - f01).clamp(-1024, 1024);
            u1 = (u1 + f01 - f12).clamp(-1024, 1024);
            u2 = (u2 + f12 - f23).clamp(-1024, 1024);
            u3 = (u3 + f23 - (u3 >> 5)).clamp(-1024, 1024);

            self.tiers[0][j] = u0 as i16;
            self.tiers[1][j] = u1 as i16;
            self.tiers[2][j] = u2 as i16;
            self.tiers[3][j] = u3 as i16;
        }
        self.write_count = self.write_count.saturating_add(1);
    }

    /// Effective signed `i8` weight delta contributed by the fast active cascade tier (`u0 >> 3`).
    pub fn effective_deltas_i8(&self) -> [i8; 8] {
        let mut out = [0i8; 8];
        for j in 0..8 {
            out[j] = ((self.tiers[0][j] as i32) >> 3).clamp(-127, 127) as i8;
        }
        out
    }

    /// Pack into GPU shader `vec4<u32>(row_idx, col_block, d0..d3, d4..d7)`.
    pub fn to_gpu_vec4(&self) -> [u32; 4] {
        let d = self.effective_deltas_i8();
        let lo = u32::from_le_bytes([d[0] as u8, d[1] as u8, d[2] as u8, d[3] as u8]);
        let hi = u32::from_le_bytes([d[4] as u8, d[5] as u8, d[6] as u8, d[7] as u8]);
        [self.row_idx, self.col_block, lo, hi]
    }
}

/// Recorded awake counterexample waiting for Sleep `ParAD` Generator Refactoring.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingCounterexample {
    pub key: LawConditionedKey,
    pub input_x: Vec<i32>,
    pub target_y: Vec<i32>,
}

/// Private Sparse Copy-on-Write Benna-Fusi Counterexample Overlay for one agent.
///
/// Maps each patched `LawConditionedKey` to a sorted `BTreeMap<(row_idx, col_block), BennaFusiBlockEntry>`.
/// Unpatched experts occupy **0 bytes** (strictly CoW over the immutable base generator!).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BennaFusiCowOverlay {
    pub pages: BTreeMap<LawConditionedKey, BTreeMap<(u32, u32), BennaFusiBlockEntry>>,
    pub pending_counterexamples: Vec<PendingCounterexample>,
    pub total_cow_writes: u64,
    pub total_overlays_refactored: u64,
    pub total_overlay_bytes_freed: u64,
}

impl BennaFusiCowOverlay {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn active_entry_count(&self) -> usize {
        self.pages.values().map(BTreeMap::len).sum()
    }

    pub fn active_page_count(&self) -> usize {
        self.pages.len()
    }

    /// Exact stored byte size of all live private CoW overlay pages (payload + index metadata).
    /// Each `BennaFusiBlockEntry` stores: `row_idx(4) + col_block(4) + 4*8*2(64) + ver(4) + cnt(4) = 80 B`.
    /// Each page header stores `LawConditionedKey (20 B)`.
    pub fn stored_bytes(&self) -> usize {
        self.pages.len() * 20 + self.active_entry_count() * 80
    }

    /// Packed GPU `vec4<u32>` overlay list sorted by `(row_idx, col_block)` for one `key`.
    pub fn packed_gpu_entries_for_key(&self, key: &LawConditionedKey) -> Vec<[u32; 4]> {
        match self.pages.get(key) {
            None => Vec::new(),
            Some(map) => map.values().map(BennaFusiBlockEntry::to_gpu_vec4).collect(),
        }
    }

    /// Clear all private CoW overlay pages belonging to `law_id` after Sleep `ParAD` refactoring.
    pub fn clear_law_after_refactor(&mut self, law_id: u32) -> (usize, usize) {
        let keys_to_drop: Vec<LawConditionedKey> = self
            .pages
            .keys()
            .copied()
            .filter(|k| k.active_kbank_law_id == law_id)
            .collect();
        let mut entries_cleared = 0usize;
        let bytes_before = self.stored_bytes();
        for k in keys_to_drop {
            if let Some(m) = self.pages.remove(&k) {
                entries_cleared += m.len();
            }
        }
        self.pending_counterexamples
            .retain(|c| c.key.active_kbank_law_id != law_id);
        let bytes_freed = bytes_before.saturating_sub(self.stored_bytes());
        self.total_overlays_refactored += entries_cleared as u64;
        self.total_overlay_bytes_freed += bytes_freed as u64;
        (entries_cleared, bytes_freed)
    }
}

/// Complete Shannon / R2 / R3 / R4 honest resource accounting receipt
/// (`WRELA_FRONTIER_RESOURCE_MODEL.md:61,257-269`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KHyperNetResourceReceipt {
    pub scale_label: String,
    // --- Count #1: Virtual addressable positions (NOT learned DoF!) ---
    pub virtual_addressable_positions: u64,
    pub total_virtual_experts: u64,
    // --- Count #2: Independently learned R2 degrees of freedom & exact stored bytes ---
    pub learned_r2_degrees_of_freedom: u64,
    pub seed_bytes: usize,
    pub tt_core_bytes: usize,
    pub overlay_cow_bytes: usize,
    pub routing_meta_bytes: usize,
    pub total_stored_bytes: usize,
    pub shannon_capacity_bits_upper_bound: u64,
    // --- Count #3: Peak residency strictly separated by tier ---
    pub host_resident_bytes: usize,
    pub device_vram_bytes: usize,
    pub workgroup_sram_bytes: usize,
    pub shared_immutable_bytes: usize,
    pub private_cow_overlay_bytes: usize,
    pub r3_sram_within_16kib: bool,
    pub r4_vram_within_300mib: bool,
    // --- Count #4: Actual active work per decision & per cognitive tick ---
    pub active_positions_per_decision: u64,
    pub active_ops_per_tick: u64,
    // --- R2 CoW metrics ---
    pub active_cow_pages: usize,
    pub active_cow_entries: usize,
    pub total_cow_writes: u64,
    pub total_overlays_refactored: u64,
    pub dense_crossover_entries: usize,
}

/// Receipt emitted by Sleep `ParAD` Generator Refactoring (`Memoize CoW -> Refactor Seed -> Forget CoW`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SleepRefactorReceipt {
    pub law_id: u32,
    pub counterexamples_consumed: usize,
    pub epochs_run: usize,
    pub base_loss_before: u64,
    pub base_loss_after: u64,
    pub overlays_cleared: usize,
    pub overlay_bytes_freed: usize,
    pub new_seed_version: u32,
}

/// Complete Law-Conditioned `K-HyperNet` State (immutable/sleep-updated base seeds + shared TT cores
/// + private Benna-Fusi CoW counterexample overlay).
#[derive(Clone, Debug)]
pub struct KHyperNetState {
    pub cfg: KHyperNetConfig,
    pub law_seeds: Vec<LawGeneratorSeed>,
    pub layer_cores: Vec<LayerTtCores>,
    pub overlay: BennaFusiCowOverlay,
}

impl KHyperNetState {
    pub fn new(cfg: KHyperNetConfig, seed: u64) -> Result<Self, String> {
        cfg.validate()?;
        let law_seeds = (0..cfg.num_laws)
            .map(|l| LawGeneratorSeed::deterministic(l as u32, seed))
            .collect();
        let layer_cores = (0..cfg.num_layers)
            .map(|ly| LayerTtCores::deterministic(&cfg, ly, seed))
            .collect();
        Ok(Self {
            cfg,
            law_seeds,
            layer_cores,
            overlay: BennaFusiCowOverlay::new(),
        })
    }

    /// Pack all `law_seeds` (`128 B` = `32` `u32` words per law) for GPU upload.
    pub fn pack_law_seeds_u32(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.law_seeds.len() * (K_HYPERNET_SEED_BYTES / 4));
        for s in &self.law_seeds {
            for chunk in s.g_law.chunks_exact(4) {
                out.push(u32::from_le_bytes([
                    chunk[0] as u8,
                    chunk[1] as u8,
                    chunk[2] as u8,
                    chunk[3] as u8,
                ]));
            }
            for chunk in s.m_law.chunks_exact(4) {
                out.push(u32::from_le_bytes([
                    chunk[0] as u8,
                    chunk[1] as u8,
                    chunk[2] as u8,
                    chunk[3] as u8,
                ]));
            }
        }
        out
    }

    /// Pack all `layer_cores` into one contiguous `u32` buffer, returning `(words, per_layer_offsets)`.
    pub fn pack_tt_cores_u32(&self) -> (Vec<u32>, Vec<[u32; 4]>) {
        let mut out = Vec::new();
        let mut offsets = Vec::with_capacity(self.layer_cores.len());
        let push_i8 = |buf: &mut Vec<u32>, src: &[i8]| -> u32 {
            let off = buf.len() as u32;
            for chunk in src.chunks_exact(4) {
                buf.push(u32::from_le_bytes([
                    chunk[0] as u8,
                    chunk[1] as u8,
                    chunk[2] as u8,
                    chunk[3] as u8,
                ]));
            }
            off
        };
        for c in &self.layer_cores {
            let o0 = push_i8(&mut out, &c.row_core_hi);
            let o1 = push_i8(&mut out, &c.row_core_lo);
            let o2 = push_i8(&mut out, &c.col_core_hi);
            let o3 = push_i8(&mut out, &c.col_core_lo);
            offsets.push([o0, o1, o2, o3]);
        }
        (out, offsets)
    }

    /// Exact pure-integer CPU reference matching `K_HYPERNET_MATVEC_WGSL` bit-for-bit (`0-LSB`).
    pub fn matvec_cpu_ref(&self, key: LawConditionedKey, input_x: &[i32]) -> Vec<i32> {
        k_hypernet_matvec_cpu_ref(
            &self.cfg,
            &self.law_seeds[key.active_kbank_law_id as usize],
            &self.layer_cores[key.layer_id as usize],
            &self.overlay.packed_gpu_entries_for_key(&key),
            key,
            input_x,
        )
    }

    /// Awake `O(1)` Benna-Fusi Sparse CoW Counterexample Patch:
    /// Immediately patches ONLY `key`'s private sparse overlay entries (zero mutation of shared
    /// `G_law` seeds and zero interference on sibling experts!) so `y_pred` shifts toward `target_y`.
    pub fn apply_awake_counterexample_cow(
        &mut self,
        key: LawConditionedKey,
        input_x: &[i32],
        target_y: &[i32],
        max_blocks_per_row: usize,
    ) -> (u64, u64, usize) {
        let out_dim = self.cfg.out_dim();
        let in_dim = self.cfg.in_dim();
        let num_blocks = in_dim / 8;
        assert_eq!(input_x.len(), in_dim);
        assert_eq!(target_y.len(), out_dim);

        let pred_before = self.matvec_cpu_ref(key, input_x);
        let loss_before = squared_error_u64(&pred_before, target_y);

        // Precompute active block energy |x| so we patch only the highest-leverage sparse blocks.
        let mut block_scores: Vec<(i64, usize)> = (0..num_blocks)
            .map(|cb| {
                let mut e = 0i64;
                for j in 0..8 {
                    let xv = input_x[cb * 8 + j].clamp(-32768, 32767) as i64;
                    e += xv * xv;
                }
                (e, cb)
            })
            .collect();
        block_scores.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let top_blocks: Vec<usize> = block_scores
            .into_iter()
            .take(max_blocks_per_row.max(1).min(num_blocks))
            .filter(|(e, _)| *e > 0)
            .map(|(_, cb)| cb)
            .collect();

        let seed_ver = self.law_seeds[key.active_kbank_law_id as usize].version;
        let shift_scale = 1i64 << (self.cfg.out_shift & 31);
        let total_top_energy: i64 = top_blocks
            .iter()
            .map(|&cb| {
                (0..8)
                    .map(|j| {
                        let xv = input_x[cb * 8 + j].clamp(-32768, 32767) as i64;
                        xv * xv
                    })
                    .sum::<i64>()
            })
            .sum::<i64>()
            .max(1);

        let page = self.overlay.pages.entry(key).or_default();
        let mut blocks_written = 0usize;
        for r in 0..out_dim {
            let err = (target_y[r] as i64) - (pred_before[r] as i64);
            if err == 0 {
                continue;
            }
            // Required dot-product delta before `>> out_shift`: `err * 2^out_shift`.
            let req_dot = err.saturating_mul(shift_scale);
            for &cb in &top_blocks {
                let mut delta_q3 = [0i16; 8];
                let mut any_nz = false;
                for j in 0..8 {
                    let xv = input_x[cb * 8 + j].clamp(-32768, 32767) as i64;
                    if xv == 0 {
                        continue;
                    }
                    // Exact integer projection delta_w = round(req_dot * xv / total_top_energy),
                    // scaled by Q3 (×8) + 4/3 compensation for Benna-Fusi tier-0 diffusion (1 - 1/4 = 3/4).
                    let dw_q3 = ((req_dot.saturating_mul(xv).saturating_mul(11)) / total_top_energy)
                        .clamp(-960, 960) as i16;
                    if dw_q3 != 0 {
                        delta_q3[j] = dw_q3;
                        any_nz = true;
                    }
                }
                if any_nz {
                    let entry = page
                        .entry((r as u32, cb as u32))
                        .or_insert_with(|| BennaFusiBlockEntry::new(r as u32, cb as u32, seed_ver));
                    entry.apply_delta_and_cascade(&delta_q3);
                    blocks_written += 1;
                    self.overlay.total_cow_writes += 1;
                }
            }
        }

        // Queue counterexample for Sleep ParAD Generator Refactoring.
        self.overlay
            .pending_counterexamples
            .push(PendingCounterexample {
                key,
                input_x: input_x.to_vec(),
                target_y: target_y.to_vec(),
            });

        let pred_after = self.matvec_cpu_ref(key, input_x);
        let loss_after = squared_error_u64(&pred_after, target_y);
        (loss_before, loss_after, blocks_written)
    }

    /// Sleep `ParAD` Generator Refactoring (`Memoize CoW -> Refactor Shared Law Seed -> Forget CoW`):
    /// Updates `G_law[8][8]` via exact pure-integer reverse-mode `ParAD` directly from the pending
    /// counterexamples for `law_id`, then clears/forgets `law_id`'s private CoW overlay entries!
    ///
    /// Because `G_law` is shared across ALL sibling virtual experts `(layer, law_id, regime, ctx)`,
    /// refactoring ONE counterexample repairs sibling virtual experts globally!
    pub fn sleep_refactor_law_generator(
        &mut self,
        law_id: u32,
        epochs: usize,
        step_scale_shift: u32,
    ) -> SleepRefactorReceipt {
        let ces: Vec<PendingCounterexample> = self
            .overlay
            .pending_counterexamples
            .iter()
            .filter(|c| c.key.active_kbank_law_id == law_id)
            .cloned()
            .collect();
        if ces.is_empty() {
            return SleepRefactorReceipt {
                law_id,
                counterexamples_consumed: 0,
                epochs_run: 0,
                base_loss_before: 0,
                base_loss_after: 0,
                overlays_cleared: 0,
                overlay_bytes_freed: 0,
                new_seed_version: self.law_seeds[law_id as usize].version,
            };
        }

        let eval_base_loss = |state: &KHyperNetState| -> u64 {
            let mut sum = 0u64;
            for ce in &ces {
                let pred = k_hypernet_matvec_cpu_ref(
                    &state.cfg,
                    &state.law_seeds[law_id as usize],
                    &state.layer_cores[ce.key.layer_id as usize],
                    &[], // strictly base generator (ZERO overlay!)
                    ce.key,
                    &ce.input_x,
                );
                sum = sum.saturating_add(squared_error_u64(&pred, &ce.target_y));
            }
            sum
        };

        let base_loss_before = eval_base_loss(self);
        let out_dim = self.cfg.out_dim();
        let in_dim = self.cfg.in_dim();
        let row_lo_len = self.cfg.row_lo_len;
        let col_lo_len = self.cfg.col_lo_len;

        // Monotone pure-integer adaptive step-size schedule + best-seed guard:
        // halves `step_mag` whenever an epoch overshoots the `2*E8` quantization floor!
        let mut step_mag = (128i64 >> (step_scale_shift & 7)).max(8);
        let mut best_loss = base_loss_before;
        let mut best_g = self.law_seeds[law_id as usize].g_law;
        let mut best_master = self.law_seeds[law_id as usize].master_g_law;

        for _ep in 0..epochs {
            let mut grad_g = [0i64; 64];
            for ce in &ces {
                let layer = &self.layer_cores[ce.key.layer_id as usize];
                let seed = &self.law_seeds[law_id as usize];
                let pred = k_hypernet_matvec_cpu_ref(
                    &self.cfg,
                    seed,
                    layer,
                    &[],
                    ce.key,
                    &ce.input_x,
                );
                let g_ctx = compute_g_ctx_cpu(seed, ce.key);

                // Precompute input projection `proj_x[m] = sum_col ((col_hi[m]*col_lo[m])>>7) * x[col]`.
                // This exact bilinear factorization makes reverse-mode ParAD O((out_dim + in_dim) * 8)!
                let mut proj_x = [0i64; K_HYPERNET_RANK];
                for col in 0..in_dim {
                    let xv = ce.input_x[col].clamp(-32768, 32767) as i64;
                    let c_hi = col / col_lo_len;
                    let c_lo = col - c_hi * col_lo_len;
                    for m in 0..K_HYPERNET_RANK {
                        let ch = layer.col_core_hi[c_hi * 8 + m] as i32;
                        let cl = layer.col_core_lo[c_lo * 8 + m] as i32;
                        let vm = ((ch * cl) >> 7) as i64;
                        proj_x[m] += vm * xv;
                    }
                }
                // Scale `proj_x[m]` by `(1 + g_ctx[m]/512) / 512` (exact integer derivative of `u_mod` w.r.t. `u_law`).
                let mut eff_x = [0i64; K_HYPERNET_RANK];
                for m in 0..K_HYPERNET_RANK {
                    let mod_q9 = 512i64 + (g_ctx[m] as i64);
                    eff_x[m] = (proj_x[m] >> 9).saturating_mul(mod_q9) >> 9;
                }

                // Accumulate `err_u[k] = sum_r (target_y[r] - pred[r]) * u[r, k]`.
                let mut err_u = [0i64; K_HYPERNET_RANK];
                for r in 0..out_dim {
                    let err = (ce.target_y[r] as i64) - (pred[r] as i64);
                    if err == 0 {
                        continue;
                    }
                    let r_hi = r / row_lo_len;
                    let r_lo = r - r_hi * row_lo_len;
                    for k in 0..K_HYPERNET_RANK {
                        let rh = layer.row_core_hi[r_hi * 8 + k] as i32;
                        let rl = layer.row_core_lo[r_lo * 8 + k] as i32;
                        let uk = ((rh * rl) >> 7) as i64;
                        err_u[k] += err * uk;
                    }
                }

                // Exact reverse-mode outer product: dL/dG_law[k, m] ∝ -err_u[k] * eff_x[m].
                for k in 0..K_HYPERNET_RANK {
                    for m in 0..K_HYPERNET_RANK {
                        let g_km = (err_u[k] >> 4).saturating_mul(eff_x[m] >> 4);
                        grad_g[k * 8 + m] = grad_g[k * 8 + m].saturating_add(g_km);
                    }
                }
            }

            // Normalize gradient by max-abs (pure-integer sign-preserving Muon/L∞ step) for guaranteed stability!
            let max_abs = grad_g.iter().map(|&v| v.abs()).max().unwrap_or(0);
            if max_abs == 0 {
                break;
            }
            {
                let seed = &mut self.law_seeds[law_id as usize];
                for idx in 0..64 {
                    let delta_q4 =
                        ((grad_g[idx].saturating_mul(step_mag)) / max_abs).clamp(-256, 256) as i32;
                    seed.master_g_law[idx] =
                        (seed.master_g_law[idx] + delta_q4).clamp(-127 * 16, 127 * 16);
                    seed.g_law[idx] = (seed.master_g_law[idx] >> 4).clamp(-127, 127) as i8;
                }
            }
            let cur_loss = eval_base_loss(self);
            if cur_loss < best_loss {
                best_loss = cur_loss;
                best_g = self.law_seeds[law_id as usize].g_law;
                best_master = self.law_seeds[law_id as usize].master_g_law;
            } else if cur_loss > best_loss {
                // Backtrack & halve step size (exact pure-integer line-search damping!).
                self.law_seeds[law_id as usize].g_law = best_g;
                self.law_seeds[law_id as usize].master_g_law = best_master;
                step_mag = (step_mag >> 1).max(8);
            }
        }
        self.law_seeds[law_id as usize].g_law = best_g;
        self.law_seeds[law_id as usize].master_g_law = best_master;

        let base_loss_after = best_loss;
        self.law_seeds[law_id as usize].version =
            self.law_seeds[law_id as usize].version.saturating_add(1);
        let new_seed_version = self.law_seeds[law_id as usize].version;

        // Clear/forget private CoW overlay only when base generator genuinely improved!
        let (overlays_cleared, overlay_bytes_freed) = if base_loss_after < base_loss_before {
            self.overlay.clear_law_after_refactor(law_id)
        } else {
            (0, 0)
        };

        SleepRefactorReceipt {
            law_id,
            counterexamples_consumed: ces.len(),
            epochs_run: epochs,
            base_loss_before,
            base_loss_after,
            overlays_cleared,
            overlay_bytes_freed,
            new_seed_version,
        }
    }

    /// Emit the complete, strictly separated Shannon / R2 / R3 / R4 resource receipt.
    pub fn resource_receipt(&self) -> KHyperNetResourceReceipt {
        let seed_bytes = self.law_seeds.len() * K_HYPERNET_SEED_BYTES;
        let tt_core_bytes: usize = self.layer_cores.iter().map(LayerTtCores::stored_bytes).sum();
        let overlay_cow_bytes = self.overlay.stored_bytes();
        // Routing metadata: 4 B version + 4 B law_id table per law + 16 B layer offset table per layer.
        let routing_meta_bytes = self.law_seeds.len() * 8 + self.layer_cores.len() * 16;
        let total_stored_bytes = seed_bytes + tt_core_bytes + overlay_cow_bytes + routing_meta_bytes;

        // Independently learned R2 degrees of freedom (signed i8 parameters in seeds + TT cores +
        // active sparse overlay lanes). NEVER inflated by virtual expansion!
        let learned_r2_degrees_of_freedom = (seed_bytes as u64)
            + (tt_core_bytes as u64)
            + ((self.overlay.active_entry_count() as u64) * 8);

        let shared_immutable_bytes = seed_bytes + tt_core_bytes + routing_meta_bytes;
        let private_cow_overlay_bytes = overlay_cow_bytes;
        // Device VRAM: packed seeds + packed TT cores + max active overlay buffer + I/O vectors.
        let io_bytes = (self.cfg.in_dim() + self.cfg.out_dim()) * 4 + 96;
        let device_vram_bytes =
            seed_bytes + tt_core_bytes + (self.overlay.active_entry_count().max(1) * 16) + io_bytes;
        // Host also holds i32 master accumulators for sleep ParAD (64*2*4 = 512 B per law).
        let host_resident_bytes =
            total_stored_bytes + self.law_seeds.len() * (64 * 2 * 4);

        // Dense crossover: number of 80 B CoW block entries before one virtual expert's overlay
        // exceeds a dense 1-bit (`out_dim * in_dim / 8`) explicit copy.
        let dense_1bit_expert_bytes = (self.cfg.out_dim() * self.cfg.in_dim()) / 8;
        let dense_crossover_entries = (dense_1bit_expert_bytes / 80).max(1);

        KHyperNetResourceReceipt {
            scale_label: self.cfg.label.clone(),
            virtual_addressable_positions: self.cfg.virtual_addressable_positions(),
            total_virtual_experts: self.cfg.total_virtual_experts(),
            learned_r2_degrees_of_freedom,
            seed_bytes,
            tt_core_bytes,
            overlay_cow_bytes,
            routing_meta_bytes,
            total_stored_bytes,
            shannon_capacity_bits_upper_bound: (total_stored_bytes as u64) * 8,
            host_resident_bytes,
            device_vram_bytes,
            workgroup_sram_bytes: K_HYPERNET_WORKGROUP_SRAM_BYTES,
            shared_immutable_bytes,
            private_cow_overlay_bytes,
            r3_sram_within_16kib: K_HYPERNET_WORKGROUP_SRAM_BYTES
                <= K_HYPERNET_WORKGROUP_SRAM_CAP_BYTES,
            r4_vram_within_300mib: device_vram_bytes <= 300 * 1024 * 1024,
            active_positions_per_decision: self.cfg.positions_per_virtual_expert(),
            active_ops_per_tick: self.cfg.active_ops_per_tick(),
            active_cow_pages: self.overlay.active_page_count(),
            active_cow_entries: self.overlay.active_entry_count(),
            total_cow_writes: self.overlay.total_cow_writes,
            total_overlays_refactored: self.overlay.total_overlays_refactored,
            dense_crossover_entries,
        }
    }
}

/// Pure-integer helper matching WGSL `regime_hash_i8`.
#[inline]
pub fn regime_hash_i8_cpu(regime: u32, layer_id: u32, k: u32) -> i32 {
    let mut x = regime
        .wrapping_mul(2654435761u32)
        ^ layer_id.wrapping_mul(2246822519u32)
        ^ (k + 1).wrapping_mul(3266489917u32);
    x = (x ^ (x >> 16)).wrapping_mul(2246822507u32);
    x = (x ^ (x >> 13)).wrapping_mul(3266489909u32);
    x ^= x >> 16;
    ((x & 0x7Fu32) as i32) - 64
}

/// Pure-integer helper matching WGSL `wg_g_ctx[0..8]`.
pub fn compute_g_ctx_cpu(seed: &LawGeneratorSeed, key: LawConditionedKey) -> [i32; 8] {
    let mut g_ctx = [0i32; 8];
    for m in 0..8 {
        let mut acc = 0i32;
        for k in 0..8 {
            let cmix = (key.semantic_context_q8[k] as i32
                + regime_hash_i8_cpu(key.epistemic_regime, key.layer_id, k as u32))
            .clamp(-127, 127);
            acc += cmix * (seed.m_law[k * 8 + m] as i32);
        }
        g_ctx[m] = (acc >> 7).clamp(-127, 127);
    }
    g_ctx
}

/// Expand one 8-weight `2*E8` block on CPU — bit-exact mirror of `K_HYPERNET_MATVEC_WGSL`!
/// Every returned coordinate is guaranteed even in `[-126, 126]` with `sum % 4 == 0` (`2*E8` lattice).
pub fn expand_2e8_block_cpu(
    u_mod: &[i32; 8],
    layer: &LayerTtCores,
    col_lo_len: usize,
    c_block: usize,
) -> [i32; 8] {
    let col_base = c_block * 8;
    let c_hi = col_base / col_lo_len;
    let c_lo_base = col_base - c_hi * col_lo_len;
    let ch_off = c_hi * 8;

    let mut w_even = [0i32; 8];
    let mut w_res = [0i32; 8];
    let mut sum_even = 0i32;
    for j in 0..8 {
        let cl_off = (c_lo_base + j) * 8;
        let mut s = 0i32;
        for m in 0..8 {
            let ch = layer.col_core_hi[ch_off + m] as i32;
            let cl = layer.col_core_lo[cl_off + m] as i32;
            s += u_mod[m] * ((ch * cl) >> 7);
        }
        let w_raw = (s >> 9).clamp(-126, 126);
        let ev = w_raw & !1i32;
        w_even[j] = ev;
        w_res[j] = w_raw - ev;
        sum_even += ev;
    }

    if (sum_even & 3) != 0 {
        let mut adj_idx = 8usize;
        for j in 0..8 {
            if w_res[j] == 1 && w_even[j] <= 124 {
                adj_idx = j;
                break;
            }
        }
        if adj_idx < 8 {
            w_even[adj_idx] += 2;
        } else if w_even[0] <= 124 {
            w_even[0] += 2;
        } else {
            w_even[0] -= 2;
        }
    }
    w_even
}

#[inline]
fn find_overlay_deltas_cpu(entries: &[[u32; 4]], row_idx: u32, c_block: u32) -> [u32; 2] {
    if entries.is_empty() {
        return [0, 0];
    }
    let mut lo = 0usize;
    let mut hi = entries.len();
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let e = entries[mid];
        if e[0] == row_idx && e[1] == c_block {
            return [e[2], e[3]];
        }
        if e[0] < row_idx || (e[0] == row_idx && e[1] < c_block) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    [0, 0]
}

/// Bit-exact pure-integer CPU reference for `K_HYPERNET_MATVEC_WGSL` (`0-LSB` parity oracle).
pub fn k_hypernet_matvec_cpu_ref(
    cfg: &KHyperNetConfig,
    seed: &LawGeneratorSeed,
    layer: &LayerTtCores,
    sorted_overlay: &[[u32; 4]],
    key: LawConditionedKey,
    input_x: &[i32],
) -> Vec<i32> {
    let out_dim = cfg.out_dim();
    let in_dim = cfg.in_dim();
    let row_lo_len = cfg.row_lo_len;
    let col_lo_len = cfg.col_lo_len;
    let num_blocks = in_dim / 8;
    let g_ctx = compute_g_ctx_cpu(seed, key);
    let shift = cfg.out_shift & 31;

    let mut out = vec![0i32; out_dim];
    for row_idx in 0..out_dim {
        let r_hi = row_idx / row_lo_len;
        let r_lo = row_idx - r_hi * row_lo_len;
        let mut u_mod = [0i32; 8];
        for m in 0..8 {
            let mut u_law_acc = 0i32;
            for k in 0..8 {
                let rh = layer.row_core_hi[r_hi * 8 + k] as i32;
                let rl = layer.row_core_lo[r_lo * 8 + k] as i32;
                let uk = (rh * rl) >> 7;
                u_law_acc += uk * (seed.g_law[k * 8 + m] as i32);
            }
            let u_law = (u_law_acc >> 7).clamp(-1024, 1024);
            let mod_term = (u_law * g_ctx[m]) >> 9;
            u_mod[m] = (u_law + mod_term).clamp(-1024, 1024);
        }

        let mut total = 0i64;
        for c_block in 0..num_blocks {
            let w_e8 = expand_2e8_block_cpu(&u_mod, layer, col_lo_len, c_block);
            let ov = find_overlay_deltas_cpu(sorted_overlay, row_idx as u32, c_block as u32);
            let col_base = c_block * 8;
            let mut block_acc = 0i32;
            for j in 0..8 {
                let d_word = if j < 4 { ov[0] } else { ov[1] };
                let delta = (((d_word >> ((j & 3) * 8)) & 0xFF) as u8 as i8) as i32;
                let w_eff = (w_e8[j] + delta).clamp(-128, 127);
                let x_val = input_x[col_base + j].clamp(-32768, 32767);
                block_acc += w_eff * x_val;
            }
            total += block_acc as i64;
        }
        let shifted = total >> shift;
        out[row_idx] = shifted.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    }
    out
}

/// Exact integer sum-of-squared-errors `sum_i (pred[i] - target[i])^2`.
pub fn squared_error_u64(pred: &[i32], target: &[i32]) -> u64 {
    pred.iter()
        .zip(target.iter())
        .map(|(&p, &t)| {
            let d = (p as i64) - (t as i64);
            (d.saturating_mul(d)) as u64
        })
        .fold(0u64, u64::saturating_add)
}

/// Receipt from a live GPU dispatch of `KHyperNetGpuEngine`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KHyperNetDispatchReceipt {
    pub adapter: String,
    pub backend: String,
    pub elapsed_us: u64,
    pub output_hash: u64,
    pub out_dim: usize,
    pub in_dim: usize,
    pub overlay_entries_applied: usize,
    pub workgroup_sram_bytes: usize,
    pub zero_float_certified: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KHyperNetUniformPod {
    dims0: [u32; 4],
    dims1: [u32; 4],
    dims2: [u32; 4],
    ctx0: [i32; 4],
    ctx1: [i32; 4],
    layer_offsets: [u32; 4],
}

impl KHyperNetUniformPod {
    fn as_bytes(&self) -> &[u8] {
        // Pure-POD fixed-layout `repr(C)` struct of 24 32-bit words (96 bytes).
        unsafe {
            std::slice::from_raw_parts(
                (self as *const Self) as *const u8,
                std::mem::size_of::<Self>(),
            )
        }
    }
}

/// Certified Zero-Float GPU Engine for Law-Conditioned `100B -> 1T` `K-HyperNet` On-the-Fly
/// Workgroup-SRAM Expert Expansion + Benna-Fusi Sparse CoW Overlay.
pub struct KHyperNetGpuEngine {
    ctx: GpuContext,
    audit: WgslAuditReport,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    cfg: KHyperNetConfig,
    layer_offsets: Vec<[u32; 4]>,
    law_seeds_buf: wgpu::Buffer,
    tt_cores_buf: wgpu::Buffer,
}

impl KHyperNetGpuEngine {
    /// Construct and zero-float-audit the `K-HyperNet` GPU engine, uploading ONLY the compact
    /// learned law seeds (`128 B/law`) and shared TT cores — NEVER materializing dense experts!
    pub fn new(ctx: GpuContext, state: &KHyperNetState) -> Result<Self, GpuError> {
        state.cfg.validate().map_err(GpuError::InvalidLayout)?;
        let audit = validate_wgsl_zero_float(K_HYPERNET_MATVEC_WGSL)?;
        if !audit.zero_float_certified {
            return Err(GpuError::InvalidLayout(
                "K_HYPERNET_MATVEC_WGSL failed zero-float certification".into(),
            ));
        }

        let module = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wrela-k-hypernet-matvec"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(K_HYPERNET_MATVEC_WGSL)),
        });

        let bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("k-hypernet-bgl"),
                entries: &[
                    bgl_storage(0, true),
                    bgl_storage(1, true),
                    bgl_storage(2, true),
                    bgl_storage(3, true),
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    bgl_storage(5, false),
                ],
            });

        let pl = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("k-hypernet-pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });

        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("k-hypernet-matvec-pipeline"),
                layout: Some(&pl),
                module: &module,
                entry_point: Some("k_hypernet_matvec_main"),
                compilation_options: Default::default(),
                cache: None,
            });

        let seeds_u32 = state.pack_law_seeds_u32();
        let (tt_u32, layer_offsets) = state.pack_tt_cores_u32();

        let law_seeds_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("k-hypernet-law-seeds"),
                contents: u32_slice_bytes(&seeds_u32),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        let tt_cores_buf = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("k-hypernet-tt-cores"),
                contents: u32_slice_bytes(&tt_u32),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });

        Ok(Self {
            ctx,
            audit,
            pipeline,
            bgl,
            cfg: state.cfg.clone(),
            layer_offsets,
            law_seeds_buf,
            tt_cores_buf,
        })
    }

    pub fn device_info(&self) -> &GpuDeviceInfo {
        &self.ctx.info
    }

    pub fn audit_report(&self) -> &WgslAuditReport {
        &self.audit
    }

    /// Re-upload updated `law_seeds` to GPU after Sleep `ParAD` Generator Refactoring.
    pub fn sync_law_seeds(&self, state: &KHyperNetState) {
        let seeds_u32 = state.pack_law_seeds_u32();
        self.ctx
            .queue
            .write_buffer(&self.law_seeds_buf, 0, u32_slice_bytes(&seeds_u32));
    }

    /// Dispatch ONE virtual expert expansion + `2*E8` snap + sparse CoW overlay matvec on GPU.
    pub fn dispatch_matvec(
        &self,
        key: LawConditionedKey,
        input_x: &[i32],
        sorted_overlay: &[[u32; 4]],
    ) -> Result<(Vec<i32>, KHyperNetDispatchReceipt), GpuError> {
        let out_dim = self.cfg.out_dim();
        let in_dim = self.cfg.in_dim();
        if input_x.len() != in_dim {
            return Err(GpuError::InvalidLayout(format!(
                "input_x len {} != in_dim {}",
                input_x.len(),
                in_dim
            )));
        }
        if (key.layer_id as usize) >= self.cfg.num_layers
            || (key.active_kbank_law_id as usize) >= self.cfg.num_laws
        {
            return Err(GpuError::InvalidLayout(format!(
                "key out of range: layer={} law={}",
                key.layer_id, key.active_kbank_law_id
            )));
        }

        // Ensure storage buffer is non-empty even when `sorted_overlay` is empty.
        let dummy = [[0u32; 4]];
        let ov_slice: &[[u32; 4]] = if sorted_overlay.is_empty() {
            &dummy
        } else {
            sorted_overlay
        };
        let mut ov_flat = Vec::with_capacity(ov_slice.len() * 4);
        for e in ov_slice {
            ov_flat.extend_from_slice(e);
        }

        let overlay_buf = self
            .ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("k-hypernet-overlay"),
                contents: u32_slice_bytes(&ov_flat),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let input_buf = self
            .ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("k-hypernet-input-x"),
                contents: i32_slice_bytes(input_x),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let uniform = KHyperNetUniformPod {
            dims0: [
                out_dim as u32,
                in_dim as u32,
                self.cfg.row_lo_len as u32,
                self.cfg.col_lo_len as u32,
            ],
            dims1: [
                self.cfg.row_hi_len as u32,
                self.cfg.col_hi_len as u32,
                key.active_kbank_law_id,
                key.layer_id,
            ],
            dims2: [
                key.epistemic_regime,
                sorted_overlay.len() as u32,
                self.cfg.out_shift,
                (K_HYPERNET_SEED_BYTES / 4) as u32,
            ],
            ctx0: [
                key.semantic_context_q8[0] as i32,
                key.semantic_context_q8[1] as i32,
                key.semantic_context_q8[2] as i32,
                key.semantic_context_q8[3] as i32,
            ],
            ctx1: [
                key.semantic_context_q8[4] as i32,
                key.semantic_context_q8[5] as i32,
                key.semantic_context_q8[6] as i32,
                key.semantic_context_q8[7] as i32,
            ],
            layer_offsets: self.layer_offsets[key.layer_id as usize],
        };

        let uniform_buf = self
            .ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("k-hypernet-uniform"),
                contents: uniform.as_bytes(),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let out_bytes = (out_dim * 4) as u64;
        let out_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("k-hypernet-output-y"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("k-hypernet-readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("k-hypernet-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.law_seeds_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.tt_cores_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: overlay_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: input_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });

        let t0 = Instant::now();
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("k-hypernet-enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("k-hypernet-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            let num_wg = ((out_dim + K_HYPERNET_ROWS_PER_WG - 1) / K_HYPERNET_ROWS_PER_WG) as u32;
            pass.dispatch_workgroups(num_wg, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &readback_buf, 0, out_bytes);
        self.ctx.queue.submit(Some(encoder.finish()));

        let raw = map_and_read_buffer(&self.ctx.device, &readback_buf, out_bytes)?;
        let elapsed_us = t0.elapsed().as_micros() as u64;

        let mut output = Vec::with_capacity(out_dim);
        for chunk in raw.chunks_exact(4) {
            output.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let output_hash = fnv1a_64(&raw);

        Ok((
            output,
            KHyperNetDispatchReceipt {
                adapter: self.ctx.info.name.clone(),
                backend: self.ctx.info.backend.clone(),
                elapsed_us,
                output_hash,
                out_dim,
                in_dim,
                overlay_entries_applied: sorted_overlay.len(),
                workgroup_sram_bytes: K_HYPERNET_WORKGROUP_SRAM_BYTES,
                zero_float_certified: self.audit.zero_float_certified,
            },
        ))
    }
}

/// Multi-agent CoW Deduplication & R2 Residency Report (`WRELA_FRONTIER_RESOURCE_MODEL.md:63,72`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultiAgentCowReport {
    pub num_agents: usize,
    pub virtual_positions_per_agent: u64,
    pub aggregate_virtual_positions: u64,
    pub shared_immutable_physical_bytes: usize,
    pub aggregate_private_cow_bytes: usize,
    pub total_physical_bytes: usize,
    pub total_logical_bytes_without_sharing: usize,
    /// Exact integer logical-to-physical sharing ratio in Q8 (`256 == 1.0x`).
    pub logical_to_physical_ratio_q8: u64,
    pub r4_aggregate_within_300mib: bool,
}

/// Compute exact R2 multi-agent sharing & CoW deduplication accounting across `agents` sharing one
/// immutable `K-HyperNet` base generator with independent private `BennaFusiCowOverlay`s.
pub fn multi_agent_cow_accounting(
    base_state: &KHyperNetState,
    agent_overlays: &[BennaFusiCowOverlay],
) -> MultiAgentCowReport {
    let base_rec = base_state.resource_receipt();
    let shared_immutable_physical_bytes = base_rec.shared_immutable_bytes;
    let aggregate_private_cow_bytes: usize = agent_overlays
        .iter()
        .map(BennaFusiCowOverlay::stored_bytes)
        .sum();
    let num_agents = agent_overlays.len();
    let total_physical_bytes = shared_immutable_physical_bytes + aggregate_private_cow_bytes;
    let total_logical_bytes_without_sharing =
        shared_immutable_physical_bytes.saturating_mul(num_agents) + aggregate_private_cow_bytes;
    let logical_to_physical_ratio_q8 = if total_physical_bytes > 0 {
        ((total_logical_bytes_without_sharing as u64) * 256) / (total_physical_bytes as u64)
    } else {
        256
    };
    MultiAgentCowReport {
        num_agents,
        virtual_positions_per_agent: base_rec.virtual_addressable_positions,
        aggregate_virtual_positions: base_rec
            .virtual_addressable_positions
            .saturating_mul(num_agents as u64),
        shared_immutable_physical_bytes,
        aggregate_private_cow_bytes,
        total_physical_bytes,
        total_logical_bytes_without_sharing,
        logical_to_physical_ratio_q8,
        r4_aggregate_within_300mib: total_physical_bytes <= 300 * 1024 * 1024,
    }
}

fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn u32_slice_bytes(words: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) }
}

fn i32_slice_bytes(words: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) }
}
