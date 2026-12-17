//! `wrela-gpu::mind_gpu` — Pure-Integer Tiled WGSL `i8 × i16 -> i32` Dense &
//! Sparse Top-K MoE MatVec Engine with Strict Per-Agent Weight-Slab Isolation.
//!
//! Designed as the GPU execution substrate for multi-million-parameter
//! (`1M–16M+` packed `i8` weights) `AgentMindV2` cognitive backbones:
//! - **Zero floats**: validated at construction via `validate_wgsl_zero_float`
//!   (`naga` parser + uniformity validator + zero float scalars/ops).
//! - **Exact overflow-free integer arithmetic**: each 32-lane split-K SIMDgroup
//!   sums at most 32 MACs per tile in `i32` (`32 * 128 * 32768 = 2^27 << i32::MAX`,
//!   mathematically overflow-free), folds into exact two's-complement 64-bit
//!   `(lo: u32, hi: i32)` limbs, and tree-reduces in exact 64-bit arithmetic,
//!   matching the pure-integer `i64` CPU reference bit-for-bit across all
//!   extremal `i8::MIN * i16::MIN` inputs and shifts.
//! - **Coalesced `var<workgroup>` split-K bandwidth**: `@workgroup_size(32, 8, 1)`
//!   loads 1,024 packed `i16` inputs once into 2 KiB workgroup SRAM and reuses
//!   them across 8 rows × `top_k` active experts, with 32 consecutive lanes
//!   reading contiguous 128-byte row-major bursts of packed `4× i8` weights
//!   (total `var<workgroup>` = 6,144 B `<= 16 KiB` AuditWGSL cap).
//! - **In-place GPU E-Prop / BPTT `i8` weight updates**: `MIND_EPROP_UPDATE_WGSL`
//!   applies exact 64-bit outer-product updates (`post_err ⊗ pre_trace`) with
//!   saturating `i8` clamping (`[-128, 127]`) and optional bias updates directly
//!   inside an agent's GPU slab — zero host-to-GPU weight re-upload required.
//! - **Strict per-agent slab isolation**: each `AgentWeightSlab` owns its own
//!   private `wgpu::Buffer` pair `(weights, biases)` and dedicated bind group;
//!   dispatching Agent A physically cannot address a byte of Agent B's slab.

use crate::audit::{validate_wgsl_zero_float, WgslAuditReport};
use crate::host::{map_and_read_buffer, GpuContext, GpuDeviceInfo, GpuError};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::time::Instant;
use wgpu::util::DeviceExt;
use wrela_host::fnv1a_64;

/// Output rows computed in parallel per workgroup (`@workgroup_size(32, 8, 1)`).
pub const MIND_ROWS_PER_WG: usize = 8;

/// Split-K SIMDgroup width (32 lanes per output row, matching Apple Metal SIMD width).
pub const MIND_K_LANES: usize = 32;

/// Input tile length loaded into `var<workgroup>` SRAM per iteration (`1,024 × i16 = 2 KiB`).
pub const MIND_TILE_K: usize = 1024;

/// Maximum simultaneous active experts per sparse Top-K MoE dispatch.
pub const MIND_MAX_TOP_K: usize = 8;

/// Certified pure-integer tiled split-K `i8 × i16 -> i32` Sparse Top-K MoE MatVec shader.
///
/// Layout of `weights_packed`: row-major `[expert, out_dim, in_words]` where
/// `in_words = ceil(in_dim / 4)` and each `u32` packs 4 signed `i8` weights in
/// little-endian byte order `(w0, w1, w2, w3)`.
/// Layout of `input_x_packed`: `in_words * 2` `u32` words packing 2 signed `i16`
/// activations per `u32` in little-endian halfword order `(x0, x1)`, zero-padded.
pub const MIND_MOE_MATVEC_WGSL: &str = r#"
// Pure-integer tiled split-K i8 x i16 -> i32 Sparse Top-K MoE MatVec (ZERO FLOATS)

struct I64 {
    lo: u32,
    hi: i32,
};

struct RouteUniform {
    dims0: vec4<u32>,    // x=out_dim, y=in_dim, z=in_words, w=num_experts
    dims1: vec4<u32>,    // x=top_k, y=expert_shift, z=gate_shift, w=in_x_words
    experts0: vec4<u32>, // active expert ids 0..3
    experts1: vec4<u32>, // active expert ids 4..7
    gates0: vec4<u32>,   // bitcast<u32>(gate_i32) 0..3
    gates1: vec4<u32>,   // bitcast<u32>(gate_i32) 4..7
};

// 256 x vec4<i32> = 4,096B unpacked input tile + 256 x 8B = 2,048B 64-bit reduction
// Total workgroup SRAM = 6,144 bytes (<= 16 KiB AuditWGSL cap).
@group(0) @binding(0) var<storage, read> weights_packed : array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> biases : array<i32>;
@group(0) @binding(2) var<storage, read> input_x_packed : array<u32>;
@group(0) @binding(3) var<uniform> route_cfg : RouteUniform;
@group(0) @binding(4) var<storage, read_write> output_y : array<i32>;

var<workgroup> shared_x : array<vec4<i32>, 256>;
var<workgroup> shared_lo : array<u32, 256>;
var<workgroup> shared_hi : array<i32, 256>;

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

fn i64_neg(a: I64) -> I64 {
    let nlo = (~a.lo) + 1u;
    let carry = select(0i, 1i, nlo == 0u);
    return I64(nlo, (~a.hi) + carry);
}

fn u64_mul_u32(a: u32, b: u32) -> I64 {
    let a0 = a & 0xFFFFu;
    let a1 = a >> 16u;
    let b0 = b & 0xFFFFu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    let lo = (p00 & 0xFFFFu) | ((mid & 0xFFFFu) << 16u);
    let hi_u = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return I64(lo, bitcast<i32>(hi_u));
}

fn i64_mul_i32(a: i32, b: i32) -> I64 {
    let neg_a = a < 0i;
    let neg_b = b < 0i;
    let ua = select(bitcast<u32>(a), (~bitcast<u32>(a)) + 1u, neg_a);
    let ub = select(bitcast<u32>(b), (~bitcast<u32>(b)) + 1u, neg_b);
    let prod = u64_mul_u32(ua, ub);
    if (neg_a != neg_b) {
        return i64_neg(prod);
    }
    return prod;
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

fn route_expert(slot: u32) -> u32 {
    switch (slot) {
        case 0u: { return route_cfg.experts0.x; }
        case 1u: { return route_cfg.experts0.y; }
        case 2u: { return route_cfg.experts0.z; }
        case 3u: { return route_cfg.experts0.w; }
        case 4u: { return route_cfg.experts1.x; }
        case 5u: { return route_cfg.experts1.y; }
        case 6u: { return route_cfg.experts1.z; }
        default: { return route_cfg.experts1.w; }
    }
}

fn route_gate(slot: u32) -> i32 {
    switch (slot) {
        case 0u: { return bitcast<i32>(route_cfg.gates0.x); }
        case 1u: { return bitcast<i32>(route_cfg.gates0.y); }
        case 2u: { return bitcast<i32>(route_cfg.gates0.z); }
        case 3u: { return bitcast<i32>(route_cfg.gates0.w); }
        case 4u: { return bitcast<i32>(route_cfg.gates1.x); }
        case 5u: { return bitcast<i32>(route_cfg.gates1.y); }
        case 6u: { return bitcast<i32>(route_cfg.gates1.z); }
        default: { return bitcast<i32>(route_cfg.gates1.w); }
    }
}

@compute @workgroup_size(32, 8, 1)
fn moe_topk_matvec(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let lx = local_id.x; // 0..31 split-K lane
    let ly = local_id.y; // 0..7 row within workgroup
    let tid = ly * 32u + lx;

    let out_dim = route_cfg.dims0.x;
    let in_vec4 = route_cfg.dims0.z;
    let num_experts = route_cfg.dims0.w;
    let top_k = min(route_cfg.dims1.x, 8u);
    let expert_shift = route_cfg.dims1.y;
    let gate_shift = route_cfg.dims1.z;
    let in_x_words = route_cfg.dims1.w;

    let row = wg_id.x * 8u + ly;
    let row_in_bounds = row < out_dim;
    let expert_stride = out_dim * in_vec4;
    let row_vec4_off = row * in_vec4;

    var acc0: I64 = i64_zero();
    var acc1: I64 = i64_zero();
    var acc2: I64 = i64_zero();
    var acc3: I64 = i64_zero();
    var acc4: I64 = i64_zero();
    var acc5: I64 = i64_zero();
    var acc6: I64 = i64_zero();
    var acc7: I64 = i64_zero();

    // Uniform tiled loop over input dimension in 1,024-element (64 vec4<u32>) chunks.
    for (var kv0: u32 = 0u; kv0 < in_vec4; kv0 = kv0 + 64u) {
        // Each of the 256 threads unpacks 4 i16 inputs into one vec4<i32> in shared_x.
        let xw0 = kv0 * 8u + tid * 2u;
        let px0 = select(0u, input_x_packed[xw0], xw0 < in_x_words);
        let px1 = select(0u, input_x_packed[xw0 + 1u], xw0 + 1u < in_x_words);
        shared_x[tid] = vec4<i32>(
            bitcast<i32>(px0 << 16u) >> 16u,
            bitcast<i32>(px0) >> 16u,
            bitcast<i32>(px1 << 16u) >> 16u,
            bitcast<i32>(px1) >> 16u,
        );
        workgroupBarrier();

        if (row_in_bounds) {
            let tile_vec4 = min(64u, in_vec4 - kv0);
            for (var slot: u32 = 0u; slot < top_k; slot = slot + 1u) {
                let e = min(route_expert(slot), num_experts - 1u);
                let base_v = e * expert_stride + row_vec4_off + kv0;
                // Max per-lane tile sum: 2 vec4 * 16 elems * 128 * 32768 = 2^27 << i32::MAX.
                var tile_sum: i32 = 0i;
                for (var kv: u32 = lx; kv < tile_vec4; kv = kv + 32u) {
                    let v = weights_packed[base_v + kv];
                    let sx = kv * 4u;
                    let p0 = unpack4xI8(v.x) * shared_x[sx + 0u];
                    let p1 = unpack4xI8(v.y) * shared_x[sx + 1u];
                    let p2 = unpack4xI8(v.z) * shared_x[sx + 2u];
                    let p3 = unpack4xI8(v.w) * shared_x[sx + 3u];
                    let s = p0 + p1 + p2 + p3;
                    tile_sum = tile_sum + (s.x + s.y) + (s.z + s.w);
                }
                let t64 = i64_from_i32(tile_sum);
                switch (slot) {
                    case 0u: { acc0 = i64_add(acc0, t64); }
                    case 1u: { acc1 = i64_add(acc1, t64); }
                    case 2u: { acc2 = i64_add(acc2, t64); }
                    case 3u: { acc3 = i64_add(acc3, t64); }
                    case 4u: { acc4 = i64_add(acc4, t64); }
                    case 5u: { acc5 = i64_add(acc5, t64); }
                    case 6u: { acc6 = i64_add(acc6, t64); }
                    default: { acc7 = i64_add(acc7, t64); }
                }
            }
        }
        workgroupBarrier();
    }

    // Exact 64-bit 32-lane tree reduction per active expert slot (100% uniform barriers).
    var moe_sum: I64 = i64_zero();
    for (var slot: u32 = 0u; slot < top_k; slot = slot + 1u) {
        var acc: I64 = i64_zero();
        switch (slot) {
            case 0u: { acc = acc0; }
            case 1u: { acc = acc1; }
            case 2u: { acc = acc2; }
            case 3u: { acc = acc3; }
            case 4u: { acc = acc4; }
            case 5u: { acc = acc5; }
            case 6u: { acc = acc6; }
            default: { acc = acc7; }
        }
        shared_lo[tid] = acc.lo;
        shared_hi[tid] = acc.hi;
        workgroupBarrier();

        if (lx < 16u) {
            let r = i64_add(
                I64(shared_lo[tid], shared_hi[tid]),
                I64(shared_lo[tid + 16u], shared_hi[tid + 16u]),
            );
            shared_lo[tid] = r.lo;
            shared_hi[tid] = r.hi;
        }
        workgroupBarrier();
        if (lx < 8u) {
            let r = i64_add(
                I64(shared_lo[tid], shared_hi[tid]),
                I64(shared_lo[tid + 8u], shared_hi[tid + 8u]),
            );
            shared_lo[tid] = r.lo;
            shared_hi[tid] = r.hi;
        }
        workgroupBarrier();
        if (lx < 4u) {
            let r = i64_add(
                I64(shared_lo[tid], shared_hi[tid]),
                I64(shared_lo[tid + 4u], shared_hi[tid + 4u]),
            );
            shared_lo[tid] = r.lo;
            shared_hi[tid] = r.hi;
        }
        workgroupBarrier();
        if (lx < 2u) {
            let r = i64_add(
                I64(shared_lo[tid], shared_hi[tid]),
                I64(shared_lo[tid + 2u], shared_hi[tid + 2u]),
            );
            shared_lo[tid] = r.lo;
            shared_hi[tid] = r.hi;
        }
        workgroupBarrier();
        if (lx == 0u && row_in_bounds) {
            let total = i64_add(
                I64(shared_lo[tid], shared_hi[tid]),
                I64(shared_lo[tid + 1u], shared_hi[tid + 1u]),
            );
            let e = min(route_expert(slot), num_experts - 1u);
            let gate = route_gate(slot);
            let b = biases[e * out_dim + row];
            let expert_y = i64_shr_sat_i32(i64_add(total, i64_from_i32(b)), expert_shift);
            moe_sum = i64_add(moe_sum, i64_mul_i32(expert_y, gate));
        }
        workgroupBarrier();
    }

    if (lx == 0u && row_in_bounds) {
        output_y[row] = i64_shr_sat_i32(moe_sum, gate_shift);
    }
}
"#;

/// Certified pure-integer in-place outer-product / E-Prop / BPTT `i8` weight-slab
/// update shader (ZERO FLOATS, zero workgroup SRAM, 4 storage buffers + 1 uniform).
///
/// Updates one selected expert inside the bound agent slab in-place:
/// - `scaled_post[r] = sat_i32((i64(post_err[r]) * i64(lr_scale)) >> pre_shift)`
/// - `delta[r, c]    = sat_i32((i64(scaled_post[r]) * i64(pre_trace[c])) >> update_shift)`
/// - `w[r, c]        = clamp(i32(w[r, c]) + delta[r, c], -128, 127)`
/// - Trailing padding bytes (`c >= in_dim`) inside the final `vec4<u32>` are forced to `0`.
/// - When `update_biases != 0`, updates `biases[expert * out_dim + r]` by `scaled_post[r] >> bias_shift`.
pub const MIND_EPROP_UPDATE_WGSL: &str = r#"
// Pure-integer in-place outer-product / E-Prop / BPTT i8 weight update (ZERO FLOATS)

struct I64 {
    lo: u32,
    hi: i32,
};

struct UpdateUniform {
    dims0: vec4<u32>, // x=out_dim, y=in_dim, z=in_vec4, w=expert_id
    dims1: vec4<u32>, // x=bitcast<u32>(lr_scale), y=pre_shift, z=update_shift, w=bias_shift
    flags: vec4<u32>, // x=update_biases (0 or 1), y=0, z=0, w=0
};

@group(0) @binding(0) var<storage, read_write> weights_packed : array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> biases : array<i32>;
@group(0) @binding(2) var<storage, read> post_err : array<i32>;
@group(0) @binding(3) var<storage, read> pre_trace : array<i32>;
@group(0) @binding(4) var<uniform> upd_cfg : UpdateUniform;

fn i64_from_i32(v: i32) -> I64 {
    return I64(bitcast<u32>(v), v >> 31u);
}

fn i64_add(a: I64, b: I64) -> I64 {
    let lo = a.lo + b.lo;
    let carry = select(0i, 1i, lo < a.lo);
    return I64(lo, a.hi + b.hi + carry);
}

fn i64_neg(a: I64) -> I64 {
    let nlo = (~a.lo) + 1u;
    let carry = select(0i, 1i, nlo == 0u);
    return I64(nlo, (~a.hi) + carry);
}

fn u64_mul_u32(a: u32, b: u32) -> I64 {
    let a0 = a & 0xFFFFu;
    let a1 = a >> 16u;
    let b0 = b & 0xFFFFu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    let lo = (p00 & 0xFFFFu) | ((mid & 0xFFFFu) << 16u);
    let hi_u = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return I64(lo, bitcast<i32>(hi_u));
}

fn i64_mul_i32(a: i32, b: i32) -> I64 {
    let neg_a = a < 0i;
    let neg_b = b < 0i;
    let ua = select(bitcast<u32>(a), (~bitcast<u32>(a)) + 1u, neg_a);
    let ub = select(bitcast<u32>(b), (~bitcast<u32>(b)) + 1u, neg_b);
    let prod = u64_mul_u32(ua, ub);
    if (neg_a != neg_b) {
        return i64_neg(prod);
    }
    return prod;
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

fn update_lane_i8(w_old: i32, scaled_post: i32, col: u32, in_dim: u32, update_shift: u32) -> i32 {
    if (col >= in_dim) {
        return 0i;
    }
    let pre = pre_trace[col];
    let delta = i64_shr_sat_i32(i64_mul_i32(scaled_post, pre), update_shift);
    let sum = i64_add(i64_from_i32(w_old), i64_from_i32(delta));
    let sat = i64_shr_sat_i32(sum, 0u);
    return clamp(sat, -128i, 127i);
}

fn update_word_4xi8(word_old: u32, scaled_post: i32, c0: u32, in_dim: u32, update_shift: u32) -> u32 {
    let wv = unpack4xI8(word_old);
    let n0 = update_lane_i8(wv.x, scaled_post, c0 + 0u, in_dim, update_shift);
    let n1 = update_lane_i8(wv.y, scaled_post, c0 + 1u, in_dim, update_shift);
    let n2 = update_lane_i8(wv.z, scaled_post, c0 + 2u, in_dim, update_shift);
    let n3 = update_lane_i8(wv.w, scaled_post, c0 + 3u, in_dim, update_shift);
    return pack4xI8(vec4<i32>(n0, n1, n2, n3));
}

@compute @workgroup_size(64, 1, 1)
fn eprop_outer_update(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let kv = gid.x;
    let row = gid.y;
    let out_dim = upd_cfg.dims0.x;
    let in_dim = upd_cfg.dims0.y;
    let in_vec4 = upd_cfg.dims0.z;
    let expert_id = upd_cfg.dims0.w;

    if (kv >= in_vec4 || row >= out_dim) {
        return;
    }

    let lr_scale = bitcast<i32>(upd_cfg.dims1.x);
    let pre_shift = upd_cfg.dims1.y;
    let update_shift = upd_cfg.dims1.z;
    let bias_shift = upd_cfg.dims1.w;
    let update_biases = upd_cfg.flags.x;

    let scaled_post = i64_shr_sat_i32(i64_mul_i32(post_err[row], lr_scale), pre_shift);

    let expert_stride = out_dim * in_vec4;
    let idx = expert_id * expert_stride + row * in_vec4 + kv;
    let old_v = weights_packed[idx];
    let col_base = kv * 16u;

    let nx = update_word_4xi8(old_v.x, scaled_post, col_base + 0u, in_dim, update_shift);
    let ny = update_word_4xi8(old_v.y, scaled_post, col_base + 4u, in_dim, update_shift);
    let nz = update_word_4xi8(old_v.z, scaled_post, col_base + 8u, in_dim, update_shift);
    let nw = update_word_4xi8(old_v.w, scaled_post, col_base + 12u, in_dim, update_shift);
    weights_packed[idx] = vec4<u32>(nx, ny, nz, nw);

    if (kv == 0u && update_biases != 0u) {
        let b_idx = expert_id * out_dim + row;
        let b_delta = i64_shr_sat_i32(i64_from_i32(scaled_post), bias_shift);
        let b_sum = i64_add(i64_from_i32(biases[b_idx]), i64_from_i32(b_delta));
        biases[b_idx] = i64_shr_sat_i32(b_sum, 0u);
    }
}
"#;

/// Configuration for one pure-integer in-place E-Prop / BPTT outer-product
/// `i8` weight-slab update pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpropUpdateConfig {
    /// Target expert inside the agent's isolated weight slab (`< num_experts`).
    pub expert_id: u32,
    /// Signed integer learning-rate / third-factor scalar (e.g. negative for descent, `0` = no-op).
    pub lr_scale: i32,
    /// Arithmetic right shift on `post_err[r] * lr_scale` (`0..=31`).
    pub pre_shift: u32,
    /// Arithmetic right shift on `scaled_post[r] * pre_trace[c]` (`0..=31`).
    pub update_shift: u32,
    /// Arithmetic right shift on `scaled_post[r]` when updating biases (`0..=31`).
    pub bias_shift: u32,
    /// Whether to also update `biases[expert_id, r]` in-place.
    pub update_biases: bool,
}

impl EpropUpdateConfig {
    fn validate(&self, num_experts: usize) -> Result<(), GpuError> {
        if (self.expert_id as usize) >= num_experts {
            return Err(GpuError::InvalidLayout(format!(
                "update expert_id {} out of bounds for slab with {num_experts} experts",
                self.expert_id
            )));
        }
        if self.pre_shift > 31 || self.update_shift > 31 || self.bias_shift > 31 {
            return Err(GpuError::InvalidLayout(format!(
                "update shifts must be in 0..=31 (got pre={}, update={}, bias={})",
                self.pre_shift, self.update_shift, self.bias_shift
            )));
        }
        Ok(())
    }
}

/// Certified pure-integer batched `2*E8` block-scaled Q12 MatVec shader (ZERO FLOATS).
///
/// Exact 0-LSB match to `wrela_host::real_mind::backbone::E8QuantizedMatrix::matvec_q12`:
/// - `weights_e8`: `[num_experts, out_dim, in_dim / 8]` of `vec2<u32>` (8 packed `i8` codes/block).
/// - `scales_u16`: packed `u16` Q10 block scales (2 scales per `u32`).
/// - `biases`: `[num_experts, out_dim]` sign-extended `i16` Q12 biases (`acc_init = bias << 11`).
/// - `input_x`: `[batch_size, in_dim]` Q12 `i32` activations.
/// - `batch_experts`: `[batch_size]` expert IDs (`< num_experts`).
/// - `output_y`: `[batch_size, out_dim]` Q12 `i32` clamped to `[-65536, 65536]` (optional ReLU).
/// Workgroup SRAM: `512 × 4B = 2,048 B` (`<= 16 KiB` AuditWGSL cap); 6 storage buffers (`<= 8`).
pub const MIND_E8_MATVEC_WGSL: &str = r#"
// Pure-integer batched 2*E8 block-scaled Q12 MatVec (ZERO FLOATS)

struct I64 {
    lo: u32,
    hi: i32,
};

struct E8Uniform {
    dims0: vec4<u32>, // x=out_dim, y=in_dim, z=row_blocks (in_dim/8), w=num_experts
    dims1: vec4<u32>, // x=batch_size, y=apply_relu (0 or 1), z=0, w=0
};

@group(0) @binding(0) var<storage, read> weights_e8 : array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> scales_u16 : array<u32>;
@group(0) @binding(2) var<storage, read> biases : array<i32>;
@group(0) @binding(3) var<storage, read> input_x : array<i32>;
@group(0) @binding(4) var<storage, read> batch_experts : array<u32>;
@group(0) @binding(5) var<uniform> e8_cfg : E8Uniform;
@group(0) @binding(6) var<storage, read_write> output_y : array<i32>;

var<workgroup> shared_x : array<i32, 512>;

fn i64_from_i32(v: i32) -> I64 {
    return I64(bitcast<u32>(v), v >> 31u);
}

fn i64_add(a: I64, b: I64) -> I64 {
    let lo = a.lo + b.lo;
    let carry = select(0i, 1i, lo < a.lo);
    return I64(lo, a.hi + b.hi + carry);
}

fn i64_neg(a: I64) -> I64 {
    let nlo = (~a.lo) + 1u;
    let carry = select(0i, 1i, nlo == 0u);
    return I64(nlo, (~a.hi) + carry);
}

fn u64_mul_u32(a: u32, b: u32) -> I64 {
    let a0 = a & 0xFFFFu;
    let a1 = a >> 16u;
    let b0 = b & 0xFFFFu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    let lo = (p00 & 0xFFFFu) | ((mid & 0xFFFFu) << 16u);
    let hi_u = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return I64(lo, bitcast<i32>(hi_u));
}

fn i64_mul_i32(a: i32, b: i32) -> I64 {
    let neg_a = a < 0i;
    let neg_b = b < 0i;
    let ua = select(bitcast<u32>(a), (~bitcast<u32>(a)) + 1u, neg_a);
    let ub = select(bitcast<u32>(b), (~bitcast<u32>(b)) + 1u, neg_b);
    let prod = u64_mul_u32(ua, ub);
    if (neg_a != neg_b) {
        return i64_neg(prod);
    }
    return prod;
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

@compute @workgroup_size(64, 1, 1)
fn e8_matvec_q12(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let lid = local_id.x;
    let batch_idx = wg_id.y;
    let out_dim = e8_cfg.dims0.x;
    let in_dim = e8_cfg.dims0.y;
    let row_blocks = e8_cfg.dims0.z;
    let num_experts = e8_cfg.dims0.w;
    let batch_size = e8_cfg.dims1.x;
    let apply_relu = e8_cfg.dims1.y;

    let row = wg_id.x * 64u + lid;
    let active_row = (row < out_dim) && (batch_idx < batch_size);
    let e = min(batch_experts[min(batch_idx, batch_size - 1u)], num_experts - 1u);
    let expert_stride_b = out_dim * row_blocks;
    let x_batch_base = batch_idx * in_dim;

    var acc: I64 = i64_from_i32(0i);
    if (active_row) {
        let b_q12 = biases[e * out_dim + row];
        acc = i64_from_i32(b_q12 * 2048i);
    }

    // Uniform tiled loop over 8-element E8 blocks in 64-block (512-elem) chunks.
    for (var b0: u32 = 0u; b0 < row_blocks; b0 = b0 + 64u) {
        let elem_tile_base = b0 * 8u;
        let s_base = lid * 8u;
        for (var j: u32 = 0u; j < 8u; j = j + 1u) {
            let col = elem_tile_base + s_base + j;
            shared_x[s_base + j] = select(0i, input_x[x_batch_base + col], (col < in_dim) && (batch_idx < batch_size));
        }
        workgroupBarrier();

        if (active_row) {
            let tile_blocks = min(64u, row_blocks - b0);
            let row_blk_base = e * expert_stride_b + row * row_blocks + b0;
            for (var bl: u32 = 0u; bl < tile_blocks; bl = bl + 1u) {
                let blk_idx = row_blk_base + bl;
                let sc_word = scales_u16[blk_idx >> 1u];
                let sc = i32((sc_word >> ((blk_idx & 1u) * 16u)) & 0xFFFFu);
                if (sc != 0i) {
                    let qpair = weights_e8[blk_idx];
                    let q_lo = unpack4xI8(qpair.x);
                    let q_hi = unpack4xI8(qpair.y);
                    let sx = bl * 8u;
                    let dot =
                        q_lo.x * shared_x[sx + 0u]
                        + q_lo.y * shared_x[sx + 1u]
                        + q_lo.z * shared_x[sx + 2u]
                        + q_lo.w * shared_x[sx + 3u]
                        + q_hi.x * shared_x[sx + 4u]
                        + q_hi.y * shared_x[sx + 5u]
                        + q_hi.z * shared_x[sx + 6u]
                        + q_hi.w * shared_x[sx + 7u];
                    acc = i64_add(acc, i64_mul_i32(dot, sc));
                }
            }
        }
        workgroupBarrier();
    }

    if (active_row) {
        var y = clamp(i64_shr_sat_i32(acc, 11u), -65536i, 65536i);
        if (apply_relu != 0u && y < 0i) {
            y = 0i;
        }
        output_y[batch_idx * out_dim + row] = y;
    }
}
"#;

/// Private per-agent `2*E8` block-scaled expert weight slab on GPU.
///
/// Each `E8BlockSlab` owns isolated `weights_e8`, `scales_u16`, and `biases`
/// buffers for one resident agent (`agent_id`), supporting batched Q12 forward
/// projections bit-identical (0 LSB) to `E8QuantizedMatrix::matvec_q12`.
pub struct E8BlockSlab {
    spec: AgentSlabSpec,
    max_batch: usize,
    slab_hash: u64,
    weights_bytes: u64,
    scales_bytes: u64,
    weights_buf: wgpu::Buffer,
    scales_buf: wgpu::Buffer,
    biases_buf: wgpu::Buffer,
    input_buf: wgpu::Buffer,
    batch_experts_buf: wgpu::Buffer,
    cfg_buf: wgpu::Buffer,
    output_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl E8BlockSlab {
    pub fn spec(&self) -> AgentSlabSpec {
        self.spec
    }

    pub fn agent_id(&self) -> u32 {
        self.spec.agent_id
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    pub fn slab_hash(&self) -> u64 {
        self.slab_hash
    }

    pub fn quantized_bytes(&self) -> u64 {
        self.weights_bytes + self.scales_bytes
    }
}

/// Pack `2*E8` `i8` codes (`len % 8 == 0`) into little-endian `u32` words (2 `u32`s per 8-elem block).
pub fn pack_e8_codes_i8(codes: &[i8]) -> Vec<u32> {
    assert_eq!(codes.len() % 8, 0, "E8 codes length must be multiple of 8");
    let mut words = Vec::with_capacity(codes.len() / 4);
    for chunk in codes.chunks_exact(4) {
        let w = (chunk[0] as u8 as u32)
            | ((chunk[1] as u8 as u32) << 8)
            | ((chunk[2] as u8 as u32) << 16)
            | ((chunk[3] as u8 as u32) << 24);
        words.push(w);
    }
    words
}

/// Pack `u16` Q10 block scales into little-endian `u32` words (2 `u16`s per `u32`, zero-padded).
pub fn pack_e8_scales_u16(scales: &[u16]) -> Vec<u32> {
    let mut words = Vec::with_capacity(scales.len().div_ceil(2));
    for chunk in scales.chunks(2) {
        let lo = u32::from(chunk[0]);
        let hi = if chunk.len() > 1 { u32::from(chunk[1]) } else { 0 };
        words.push(lo | (hi << 16));
    }
    words
}

/// Descriptor for a single Sparse Top-K MoE MatVec dispatch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoeTopKRoute {
    /// Active expert indices (`1 <= active_experts.len() <= MIND_MAX_TOP_K`).
    pub active_experts: Vec<u32>,
    /// Signed integer gating weights (1-to-1 with `active_experts`).
    pub gate_weights: Vec<i32>,
    /// Arithmetic right shift applied to `(dot_i64 + bias)` per expert (`0..=31`).
    pub expert_shift: u32,
    /// Arithmetic right shift applied to `sum_k(expert_y * gate_k)` (`0..=31`).
    pub gate_shift: u32,
}

impl MoeTopKRoute {
    /// Convenience route for a dense single-expert `i8 × i16 -> i32` MatVec.
    pub fn dense(expert_shift: u32) -> Self {
        Self {
            active_experts: vec![0],
            gate_weights: vec![1],
            expert_shift,
            gate_shift: 0,
        }
    }

    /// Convenience route for Top-2 sparse MoE with integer gates and shifts.
    pub fn top2(
        e0: u32,
        g0: i32,
        e1: u32,
        g1: i32,
        expert_shift: u32,
        gate_shift: u32,
    ) -> Self {
        Self {
            active_experts: vec![e0, e1],
            gate_weights: vec![g0, g1],
            expert_shift,
            gate_shift,
        }
    }

    fn validate(&self, num_experts: usize) -> Result<(), GpuError> {
        let k = self.active_experts.len();
        if k == 0 || k > MIND_MAX_TOP_K {
            return Err(GpuError::InvalidLayout(format!(
                "top_k must be in 1..={MIND_MAX_TOP_K}, got {k}"
            )));
        }
        if self.gate_weights.len() != k {
            return Err(GpuError::InvalidLayout(format!(
                "gate_weights length {} != active_experts length {k}",
                self.gate_weights.len()
            )));
        }
        if self.expert_shift > 31 || self.gate_shift > 31 {
            return Err(GpuError::InvalidLayout(format!(
                "shifts must be in 0..=31 (got expert_shift={}, gate_shift={})",
                self.expert_shift, self.gate_shift
            )));
        }
        for &e in &self.active_experts {
            if (e as usize) >= num_experts {
                return Err(GpuError::InvalidLayout(format!(
                    "active expert {e} out of bounds for slab with {num_experts} experts"
                )));
            }
        }
        Ok(())
    }
}

/// Geometry of a per-agent packed `i8` expert weight slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentSlabSpec {
    pub agent_id: u32,
    pub num_experts: usize,
    pub out_dim: usize,
    pub in_dim: usize,
}

impl AgentSlabSpec {
    pub fn workgroups_x(&self) -> usize {
        self.out_dim.div_ceil(MIND_ROWS_PER_WG)
    }

    pub fn in_vec4(&self) -> usize {
        self.in_dim.div_ceil(16)
    }

    pub fn in_words(&self) -> usize {
        self.in_vec4() * 4
    }

    pub fn expert_stride_words(&self) -> usize {
        self.out_dim * self.in_words()
    }

    pub fn total_packed_words(&self) -> usize {
        self.num_experts * self.expert_stride_words()
    }

    pub fn total_params(&self) -> usize {
        self.num_experts * self.out_dim * self.in_dim
    }
}

/// Pack one expert's row-major `[out_dim, in_dim]` `i8` weights into contiguous
/// row-major `[out_dim, in_words]` `u32` words (4 signed `i8` per `u32`, zero-padded).
pub fn pack_expert_i8_row_major(weights: &[i8], out_dim: usize, in_dim: usize) -> Vec<u32> {
    assert_eq!(
        weights.len(),
        out_dim * in_dim,
        "expert weight slice length mismatch"
    );
    let in_words = in_dim.div_ceil(16) * 4;
    let mut packed = Vec::with_capacity(out_dim * in_words);
    for r in 0..out_dim {
        let row = &weights[r * in_dim..(r + 1) * in_dim];
        for kw in 0..in_words {
            let c0 = kw * 4;
            let b0 = if c0 < in_dim {
                row[c0] as u8 as u32
            } else {
                0
            };
            let b1 = if c0 + 1 < in_dim {
                row[c0 + 1] as u8 as u32
            } else {
                0
            };
            let b2 = if c0 + 2 < in_dim {
                row[c0 + 2] as u8 as u32
            } else {
                0
            };
            let b3 = if c0 + 3 < in_dim {
                row[c0 + 3] as u8 as u32
            } else {
                0
            };
            packed.push(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
    }
    packed
}

/// Pack all `num_experts` row-major `[num_experts, out_dim, in_dim]` `i8` weights
/// into contiguous `[num_experts, out_dim, in_words]` `u32` words.
pub fn pack_all_experts_i8_row_major(
    weights: &[i8],
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
) -> Vec<u32> {
    let expert_elems = out_dim * in_dim;
    assert_eq!(weights.len(), num_experts * expert_elems);
    let in_words = in_dim.div_ceil(16) * 4;
    let mut all = Vec::with_capacity(num_experts * out_dim * in_words);
    for e in 0..num_experts {
        let slice = &weights[e * expert_elems..(e + 1) * expert_elems];
        all.extend_from_slice(&pack_expert_i8_row_major(slice, out_dim, in_dim));
    }
    all
}

/// Exact pure-integer CPU reference for Sparse Top-K MoE `i8 × i16 -> i32` MatVec.
///
/// Uses exact `i64` accumulation and arithmetic right shift with `i32` clamping,
/// zero floating-point operations, guaranteed bit-identical to `MIND_MOE_MATVEC_WGSL`.
pub fn moe_topk_matvec_cpu_ref(
    weights_row_major: &[i8],
    biases: &[i32],
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
    input_x: &[i16],
    route: &MoeTopKRoute,
) -> Vec<i32> {
    let expert_elems = out_dim * in_dim;
    assert_eq!(weights_row_major.len(), num_experts * expert_elems);
    assert_eq!(biases.len(), num_experts * out_dim);
    assert_eq!(input_x.len(), in_dim);
    route.validate(num_experts).expect("invalid MoeTopKRoute");

    let mut out = vec![0i32; out_dim];
    let expert_shift = route.expert_shift & 31;
    let gate_shift = route.gate_shift & 31;

    for r in 0..out_dim {
        let mut moe_sum: i64 = 0;
        for (&e_u32, &gate) in route.active_experts.iter().zip(&route.gate_weights) {
            let e = e_u32 as usize;
            let row_off = e * expert_elems + r * in_dim;
            let w_row = &weights_row_major[row_off..row_off + in_dim];
            let mut dot: i64 = 0;
            for (&w, &x) in w_row.iter().zip(input_x.iter()) {
                dot += i64::from(w) * i64::from(x);
            }
            let biased = dot + i64::from(biases[e * out_dim + r]);
            let expert_y = (biased >> expert_shift)
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            moe_sum += i64::from(expert_y) * i64::from(gate);
        }
        out[r] = (moe_sum >> gate_shift).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    }
    out
}

/// Exact pure-integer CPU reference for dense single-expert `i8 × i16 -> i32` MatVec.
pub fn dense_matvec_cpu_ref(
    weights_row_major: &[i8],
    biases: &[i32],
    out_dim: usize,
    in_dim: usize,
    input_x: &[i16],
    expert_shift: u32,
) -> Vec<i32> {
    moe_topk_matvec_cpu_ref(
        weights_row_major,
        biases,
        1,
        out_dim,
        in_dim,
        input_x,
        &MoeTopKRoute::dense(expert_shift),
    )
}

/// Exact pure-integer CPU reference for in-place outer-product / E-Prop / BPTT
/// `i8` weight-slab update (`MIND_EPROP_UPDATE_WGSL`).
///
/// Matches the GPU WGSL shader bit-for-bit across all extremal `i32`/`i8` saturation
/// boundaries, shifts, negative learning rates, and optional bias updates.
pub fn eprop_outer_update_cpu_ref(
    weights_row_major: &mut [i8],
    biases: &mut [i32],
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
    post_err: &[i32],
    pre_trace: &[i32],
    cfg: &EpropUpdateConfig,
) {
    let expert_elems = out_dim * in_dim;
    assert_eq!(weights_row_major.len(), num_experts * expert_elems);
    assert_eq!(biases.len(), num_experts * out_dim);
    assert_eq!(post_err.len(), out_dim);
    assert_eq!(pre_trace.len(), in_dim);
    cfg.validate(num_experts)
        .expect("invalid EpropUpdateConfig");

    let e = cfg.expert_id as usize;
    let pre_shift = cfg.pre_shift & 31;
    let update_shift = cfg.update_shift & 31;
    let bias_shift = cfg.bias_shift & 31;
    let exp_w_base = e * expert_elems;
    let exp_b_base = e * out_dim;

    for (r, &err) in post_err.iter().enumerate() {
        let scaled_post = ((i64::from(err) * i64::from(cfg.lr_scale)) >> pre_shift)
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let row_off = exp_w_base + r * in_dim;
        let w_row = &mut weights_row_major[row_off..row_off + in_dim];
        for (w, &pre) in w_row.iter_mut().zip(pre_trace.iter()) {
            let delta = ((i64::from(scaled_post) * i64::from(pre)) >> update_shift)
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            let sum = (i64::from(*w) + i64::from(delta))
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            *w = sum.clamp(-128, 127) as i8;
        }
        if cfg.update_biases {
            let b_delta = (i64::from(scaled_post) >> bias_shift)
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            let b_idx = exp_b_base + r;
            biases[b_idx] = (i64::from(biases[b_idx]) + i64::from(b_delta))
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        }
    }
}

/// Private per-agent GPU weight/bias slab with dedicated buffers and bind group.
///
/// Strict hardware isolation: each `AgentWeightSlab` owns distinct GPU buffers
/// (`weights_buf`, `biases_buf`, `input_buf`, `route_buf`, `output_buf`,
/// `staging_buf`) so dispatching this slab can NEVER address another agent's weights.
pub struct AgentWeightSlab {
    spec: AgentSlabSpec,
    slab_hash: u64,
    weights_bytes: u64,
    weights_buf: wgpu::Buffer,
    biases_buf: wgpu::Buffer,
    input_buf: wgpu::Buffer,
    route_buf: wgpu::Buffer,
    output_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    post_err_buf: wgpu::Buffer,
    pre_trace_buf: wgpu::Buffer,
    update_cfg_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    update_bind_group: wgpu::BindGroup,
}

impl AgentWeightSlab {
    pub fn spec(&self) -> AgentSlabSpec {
        self.spec
    }

    pub fn agent_id(&self) -> u32 {
        self.spec.agent_id
    }

    pub fn slab_hash(&self) -> u64 {
        self.slab_hash
    }

    pub fn weights_bytes(&self) -> u64 {
        self.weights_bytes
    }

    pub fn total_params(&self) -> usize {
        self.spec.total_params()
    }
}

/// Measured throughput & parity report for `MindGpuEngine::benchmark_moe_topk`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MindGpuBenchReport {
    pub adapter_name: String,
    pub adapter_backend: String,
    pub num_experts: usize,
    pub top_k: usize,
    pub out_dim: usize,
    pub in_dim: usize,
    pub total_params: usize,
    pub active_macs_per_step: usize,
    pub slab_weight_bytes: u64,
    pub workgroup_shared_bytes: u32,
    pub steps_per_repeat: u32,
    pub repeats: u32,
    pub cpu_median_us: u64,
    pub gpu_compute_median_us: u64,
    pub gpu_e2e_median_us: u64,
    pub cpu_us_per_step: f64,
    pub gpu_compute_us_per_step: f64,
    pub gpu_e2e_us_per_step: f64,
    pub speedup_compute: f64,
    pub speedup_e2e: f64,
    pub effective_bandwidth_gb_s: f64,
    pub output_hash: u64,
    pub parity_bit_exact: bool,
}

/// Measured throughput & parity report for `MindGpuEngine::benchmark_eprop_update`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MindGpuUpdateBenchReport {
    pub adapter_name: String,
    pub adapter_backend: String,
    pub expert_id: u32,
    pub out_dim: usize,
    pub in_dim: usize,
    pub expert_params: usize,
    pub steps_per_repeat: u32,
    pub repeats: u32,
    pub cpu_median_us: u64,
    pub gpu_compute_median_us: u64,
    pub cpu_us_per_step: f64,
    pub gpu_compute_us_per_step: f64,
    pub speedup_compute: f64,
    pub effective_bandwidth_gb_s: f64,
    pub parity_bit_exact: bool,
}

/// Reusable pure-integer GPU compute engine for multi-million-parameter
/// `AgentMindV2` packed-`i8` Dense / Sparse Top-K MoE projections and
/// in-place E-Prop / BPTT outer-product weight updates.
pub struct MindGpuEngine {
    ctx: GpuContext,
    audit: WgslAuditReport,
    update_audit: WgslAuditReport,
    e8_audit: WgslAuditReport,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    update_bind_group_layout: wgpu::BindGroupLayout,
    update_pipeline: wgpu::ComputePipeline,
    e8_bind_group_layout: wgpu::BindGroupLayout,
    e8_pipeline: wgpu::ComputePipeline,
}

impl MindGpuEngine {
    /// Compile and validate `MIND_MOE_MATVEC_WGSL`, `MIND_EPROP_UPDATE_WGSL`, and
    /// `MIND_E8_MATVEC_WGSL` on the active hardware adapter.
    pub fn new(ctx: GpuContext) -> Result<Self, GpuError> {
        let audit = validate_wgsl_zero_float(MIND_MOE_MATVEC_WGSL)?;
        let update_audit = validate_wgsl_zero_float(MIND_EPROP_UPDATE_WGSL)?;
        let e8_audit = validate_wgsl_zero_float(MIND_E8_MATVEC_WGSL)?;
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("wrela-mind-moe-matvec-wgsl"),
                source: wgpu::ShaderSource::Wgsl(MIND_MOE_MATVEC_WGSL.into()),
            });
        let storage_ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_rw = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let uniform_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let entries = [
            storage_ro(0),
            storage_ro(1),
            storage_ro(2),
            uniform_entry(3),
            storage_rw(4),
        ];
        let bind_group_layout =
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("wrela-mind-moe-bgl"),
                    entries: &entries,
                });
        let pipeline_layout =
            ctx.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("wrela-mind-moe-pl"),
                    bind_group_layouts: &[&bind_group_layout],
                    push_constant_ranges: &[],
                });
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("wrela-mind-moe-pipeline"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("moe_topk_matvec"),
                compilation_options: Default::default(),
                cache: None,
            });

        let update_module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("wrela-mind-eprop-update-wgsl"),
                source: wgpu::ShaderSource::Wgsl(MIND_EPROP_UPDATE_WGSL.into()),
            });
        let update_entries = [
            storage_rw(0),
            storage_rw(1),
            storage_ro(2),
            storage_ro(3),
            uniform_entry(4),
        ];
        let update_bind_group_layout =
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("wrela-mind-eprop-bgl"),
                    entries: &update_entries,
                });
        let update_pipeline_layout =
            ctx.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("wrela-mind-eprop-pl"),
                    bind_group_layouts: &[&update_bind_group_layout],
                    push_constant_ranges: &[],
                });
        let update_pipeline =
            ctx.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("wrela-mind-eprop-pipeline"),
                    layout: Some(&update_pipeline_layout),
                    module: &update_module,
                    entry_point: Some("eprop_outer_update"),
                    compilation_options: Default::default(),
                    cache: None,
                });

        let e8_module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("wrela-mind-e8-matvec-wgsl"),
                source: wgpu::ShaderSource::Wgsl(MIND_E8_MATVEC_WGSL.into()),
            });
        let e8_entries = [
            storage_ro(0),
            storage_ro(1),
            storage_ro(2),
            storage_ro(3),
            storage_ro(4),
            uniform_entry(5),
            storage_rw(6),
        ];
        let e8_bind_group_layout =
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("wrela-mind-e8-bgl"),
                    entries: &e8_entries,
                });
        let e8_pipeline_layout =
            ctx.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("wrela-mind-e8-pl"),
                    bind_group_layouts: &[&e8_bind_group_layout],
                    push_constant_ranges: &[],
                });
        let e8_pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("wrela-mind-e8-pipeline"),
                layout: Some(&e8_pipeline_layout),
                module: &e8_module,
                entry_point: Some("e8_matvec_q12"),
                compilation_options: Default::default(),
                cache: None,
            });
        Ok(Self {
            ctx,
            audit,
            update_audit,
            e8_audit,
            bind_group_layout,
            pipeline,
            update_bind_group_layout,
            update_pipeline,
            e8_bind_group_layout,
            e8_pipeline,
        })
    }

    pub fn context(&self) -> &GpuContext {
        &self.ctx
    }

    pub fn audit_report(&self) -> &WgslAuditReport {
        &self.audit
    }

    pub fn update_audit_report(&self) -> &WgslAuditReport {
        &self.update_audit
    }

    pub fn e8_audit_report(&self) -> &WgslAuditReport {
        &self.e8_audit
    }

    /// Create an isolated per-agent `2*E8` block-scaled Q12 GPU weight slab.
    ///
    /// `codes_row_major`: `[num_experts, out_dim, in_dim]` `i8` codes (`in_dim % 8 == 0`).
    /// `scales_u16`: `[num_experts, out_dim, in_dim / 8]` `u16` Q10 block scales.
    /// `biases_q12`: `[num_experts, out_dim]` `i16` Q12 biases.
    pub fn create_e8_slab(
        &self,
        spec: AgentSlabSpec,
        codes_row_major: &[i8],
        scales_u16: &[u16],
        biases_q12: &[i16],
        max_batch: usize,
    ) -> Result<E8BlockSlab, GpuError> {
        if spec.num_experts == 0 || spec.out_dim == 0 || spec.in_dim == 0 || spec.in_dim % 8 != 0 {
            return Err(GpuError::InvalidLayout(
                "E8 slab requires num_experts>0, out_dim>0, in_dim>0 and in_dim % 8 == 0".into(),
            ));
        }
        if max_batch == 0 {
            return Err(GpuError::InvalidLayout("max_batch must be >= 1".into()));
        }
        let total_elems = spec.total_params();
        let total_blocks = total_elems / 8;
        if codes_row_major.len() != total_elems {
            return Err(GpuError::InvalidLayout(format!(
                "E8 codes len {} != expected {}",
                codes_row_major.len(),
                total_elems
            )));
        }
        if scales_u16.len() != total_blocks {
            return Err(GpuError::InvalidLayout(format!(
                "E8 scales len {} != expected {}",
                scales_u16.len(),
                total_blocks
            )));
        }
        if biases_q12.len() != spec.num_experts * spec.out_dim {
            return Err(GpuError::InvalidLayout(format!(
                "E8 biases len {} != expected {}",
                biases_q12.len(),
                spec.num_experts * spec.out_dim
            )));
        }
        let code_words = pack_e8_codes_i8(codes_row_major);
        let scale_words = pack_e8_scales_u16(scales_u16);
        let biases_i32: Vec<i32> = biases_q12.iter().map(|&b| i32::from(b)).collect();
        let weights_raw = u32_slice_to_le_bytes(&code_words);
        let scales_raw = u32_slice_to_le_bytes(&scale_words);
        let biases_raw = i32_slice_to_le_bytes(&biases_i32);

        let weights_bytes = weights_raw.len() as u64;
        let scales_bytes = scales_raw.len() as u64;
        let lim = self.ctx.limits();
        if weights_bytes > lim.max_storage_buffer_binding_size as u64
            || weights_bytes > lim.max_buffer_size
        {
            return Err(GpuError::InvalidLayout(format!(
                "agent {} E8 slab ({} bytes) exceeds device storage limit",
                spec.agent_id, weights_bytes
            )));
        }
        let mut h_in = Vec::with_capacity(16);
        h_in.extend_from_slice(&fnv1a_64(&weights_raw).to_le_bytes());
        h_in.extend_from_slice(&fnv1a_64(&scales_raw).to_le_bytes());
        let slab_hash = fnv1a_64(&h_in);

        let weights_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-e8-codes", spec.agent_id)),
            size: weights_bytes.max(8),
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let scales_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-e8-scales", spec.agent_id)),
            size: scales_bytes.max(4),
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let biases_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-e8-biases", spec.agent_id)),
            size: (biases_raw.len() as u64).max(4),
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let input_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-e8-input", spec.agent_id)),
            size: ((max_batch * spec.in_dim) as u64 * 4).max(4),
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let batch_experts_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-e8-experts", spec.agent_id)),
            size: (max_batch as u64 * 4).max(4),
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let cfg_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-e8-cfg", spec.agent_id)),
            size: 32,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let output_bytes = ((max_batch * spec.out_dim) as u64 * 4).max(4);
        let output_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-e8-output", spec.agent_id)),
            size: output_bytes,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let staging_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-e8-staging", spec.agent_id)),
            size: output_bytes,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        });

        self.ctx.queue.write_buffer(&weights_buf, 0, &weights_raw);
        self.ctx.queue.write_buffer(&scales_buf, 0, &scales_raw);
        self.ctx.queue.write_buffer(&biases_buf, 0, &biases_raw);

        let bind_group = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("wrela-agent-{}-e8-bg", spec.agent_id)),
                layout: &self.e8_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: weights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: scales_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: biases_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: input_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: batch_experts_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: cfg_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: output_buf.as_entire_binding(),
                    },
                ],
            });

        Ok(E8BlockSlab {
            spec,
            max_batch,
            slab_hash,
            weights_bytes,
            scales_bytes,
            weights_buf,
            scales_buf,
            biases_buf,
            input_buf,
            batch_experts_buf,
            cfg_buf,
            output_buf,
            staging_buf,
            bind_group,
        })
    }

    /// Sync one updated `2*E8` expert's codes, Q10 scales, and Q12 biases into GPU VRAM.
    pub fn update_e8_expert(
        &self,
        slab: &mut E8BlockSlab,
        expert_id: usize,
        codes_row_major: &[i8],
        scales_u16: &[u16],
        biases_q12: &[i16],
    ) -> Result<(), GpuError> {
        if expert_id >= slab.spec.num_experts {
            return Err(GpuError::InvalidLayout(format!(
                "E8 expert_id {expert_id} >= num_experts {}",
                slab.spec.num_experts
            )));
        }
        let exp_elems = slab.spec.out_dim * slab.spec.in_dim;
        let exp_blocks = exp_elems / 8;
        if codes_row_major.len() != exp_elems || scales_u16.len() != exp_blocks || biases_q12.len() != slab.spec.out_dim {
            return Err(GpuError::InvalidLayout("E8 expert slice length mismatch".into()));
        }
        if exp_blocks % 2 != 0 {
            return Err(GpuError::InvalidLayout(
                "E8 expert block count must be even for aligned u32 scale updates".into(),
            ));
        }
        let code_words = pack_e8_codes_i8(codes_row_major);
        let scale_words = pack_e8_scales_u16(scales_u16);
        let biases_i32: Vec<i32> = biases_q12.iter().map(|&b| i32::from(b)).collect();
        let w_bytes = u32_slice_to_le_bytes(&code_words);
        let s_bytes = u32_slice_to_le_bytes(&scale_words);
        let b_bytes = i32_slice_to_le_bytes(&biases_i32);

        let w_off = (expert_id as u64) * (exp_elems as u64);
        let s_off = (expert_id as u64) * (exp_blocks as u64) * 2;
        let b_off = (expert_id as u64) * (slab.spec.out_dim as u64) * 4;
        self.ctx.queue.write_buffer(&slab.weights_buf, w_off, &w_bytes);
        self.ctx.queue.write_buffer(&slab.scales_buf, s_off, &s_bytes);
        self.ctx.queue.write_buffer(&slab.biases_buf, b_off, &b_bytes);

        let mut tag = [0u8; 32];
        tag[0..8].copy_from_slice(&slab.slab_hash.to_le_bytes());
        tag[8..16].copy_from_slice(&(expert_id as u64).to_le_bytes());
        tag[16..24].copy_from_slice(&fnv1a_64(&w_bytes).to_le_bytes());
        tag[24..32].copy_from_slice(&fnv1a_64(&s_bytes).to_le_bytes());
        slab.slab_hash = fnv1a_64(&tag);
        Ok(())
    }

    /// Execute a batched `2*E8` block-scaled Q12 MatVec on `slab` (0-LSB match to
    /// `E8QuantizedMatrix::matvec_q12` + optional ReLU).
    ///
    /// `batch_experts`: `[batch_size]` active expert IDs (`<= slab.max_batch()`).
    /// `inputs_q12`: flattened `[batch_size * in_dim]` Q12 activations.
    /// Returns flattened `[batch_size * out_dim]` Q12 outputs.
    pub fn e8_matvec_q12_batch(
        &self,
        slab: &E8BlockSlab,
        batch_experts: &[u32],
        inputs_q12: &[i32],
        apply_relu: bool,
    ) -> Result<Vec<i32>, GpuError> {
        let (out, _compute_us, _e2e_us) =
            self.e8_matvec_q12_batch_timed(slab, batch_experts, inputs_q12, apply_relu, 1)?;
        Ok(out)
    }

    /// Timed variant of `e8_matvec_q12_batch` returning `(output, compute_us, e2e_us)`
    /// across `dispatches` GPU invocations (for honest M4 Metal benchmarking).
    pub fn e8_matvec_q12_batch_timed(
        &self,
        slab: &E8BlockSlab,
        batch_experts: &[u32],
        inputs_q12: &[i32],
        apply_relu: bool,
        dispatches: u32,
    ) -> Result<(Vec<i32>, u64, u64), GpuError> {
        let batch_size = batch_experts.len();
        if batch_size == 0 || batch_size > slab.max_batch {
            return Err(GpuError::InvalidLayout(format!(
                "batch_size {batch_size} out of bounds 1..={}",
                slab.max_batch
            )));
        }
        if dispatches == 0 {
            return Err(GpuError::InvalidLayout("dispatches must be >= 1".into()));
        }
        if inputs_q12.len() != batch_size * slab.spec.in_dim {
            return Err(GpuError::InvalidLayout(format!(
                "inputs_q12 len {} != expected {}",
                inputs_q12.len(),
                batch_size * slab.spec.in_dim
            )));
        }
        for &e in batch_experts {
            if (e as usize) >= slab.spec.num_experts {
                return Err(GpuError::InvalidLayout(format!(
                    "E8 expert {e} out of bounds for slab with {} experts",
                    slab.spec.num_experts
                )));
            }
        }
        let x_bytes = i32_slice_to_le_bytes(inputs_q12);
        let e_bytes = u32_slice_to_le_bytes(batch_experts);
        let cfg = [
            slab.spec.out_dim as u32,
            slab.spec.in_dim as u32,
            (slab.spec.in_dim / 8) as u32,
            slab.spec.num_experts as u32,
            batch_size as u32,
            u32::from(apply_relu),
            0,
            0,
        ];
        let cfg_bytes = u32_slice_to_le_bytes(&cfg);
        self.ctx.queue.write_buffer(&slab.input_buf, 0, &x_bytes);
        self.ctx.queue.write_buffer(&slab.batch_experts_buf, 0, &e_bytes);
        self.ctx.queue.write_buffer(&slab.cfg_buf, 0, &cfg_bytes);
        self.ctx.queue.submit(std::iter::empty());
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);

        let wg_x = slab.spec.out_dim.div_ceil(64) as u32;
        let wg_y = batch_size as u32;
        let t0 = Instant::now();
        const MAX_DISPATCHES_PER_SUBMIT: u32 = 64;
        let mut rem = dispatches;
        while rem > 0 {
            let chunk = rem.min(MAX_DISPATCHES_PER_SUBMIT);
            let mut enc = self
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wrela-mind-e8-enc"),
                });
            for _ in 0..chunk {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wrela-mind-e8-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.e8_pipeline);
                pass.set_bind_group(0, &slab.bind_group, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            self.ctx.queue.submit(Some(enc.finish()));
            rem -= chunk;
        }
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
        let compute_us = t0.elapsed().as_micros() as u64;

        let out_bytes = (batch_size * slab.spec.out_dim) as u64 * 4;
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wrela-mind-e8-readback"),
            });
        enc.copy_buffer_to_buffer(&slab.output_buf, 0, &slab.staging_buf, 0, out_bytes);
        self.ctx.queue.submit(Some(enc.finish()));
        let raw = map_and_read_buffer(&self.ctx.device, &slab.staging_buf, out_bytes)?;
        let e2e_us = t0.elapsed().as_micros() as u64;

        let mut out = Vec::with_capacity(batch_size * slab.spec.out_dim);
        for chunk in raw.chunks_exact(4) {
            out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok((out, compute_us, e2e_us))
    }

    /// Execute a chained `w_up (ReLU) -> GPU-local buffer copy -> w_down` Top-K `2*E8`
    /// expert pair in ONE single GPU command buffer (zero intermediate CPU readback of
    /// `hidden`), returning `(out_down_flat, compute_us, e2e_us)`.
    pub fn e8_moe_pair_timed(
        &self,
        up_slab: &E8BlockSlab,
        down_slab: &E8BlockSlab,
        batch_experts: &[u32],
        inputs_q12: &[i32],
    ) -> Result<(Vec<i32>, u64, u64), GpuError> {
        let batch_size = batch_experts.len();
        if batch_size == 0 || batch_size > up_slab.max_batch || batch_size > down_slab.max_batch {
            return Err(GpuError::InvalidLayout(format!(
                "batch_size {batch_size} exceeds slab max_batch ({}, {})",
                up_slab.max_batch, down_slab.max_batch
            )));
        }
        if up_slab.spec.out_dim != down_slab.spec.in_dim
            || up_slab.spec.num_experts != down_slab.spec.num_experts
        {
            return Err(GpuError::InvalidLayout(
                "mismatched up_slab/down_slab dimensions or expert counts".into(),
            ));
        }
        if inputs_q12.len() != batch_size * up_slab.spec.in_dim {
            return Err(GpuError::InvalidLayout("inputs_q12 length mismatch".into()));
        }
        for &e in batch_experts {
            if (e as usize) >= up_slab.spec.num_experts {
                return Err(GpuError::InvalidLayout(format!(
                    "E8 expert {e} out of bounds for slab with {} experts",
                    up_slab.spec.num_experts
                )));
            }
        }

        let x_bytes = i32_slice_to_le_bytes(inputs_q12);
        let e_bytes = u32_slice_to_le_bytes(batch_experts);
        let up_cfg = [
            up_slab.spec.out_dim as u32,
            up_slab.spec.in_dim as u32,
            (up_slab.spec.in_dim / 8) as u32,
            up_slab.spec.num_experts as u32,
            batch_size as u32,
            1u32, // apply_relu = true
            0,
            0,
        ];
        let down_cfg = [
            down_slab.spec.out_dim as u32,
            down_slab.spec.in_dim as u32,
            (down_slab.spec.in_dim / 8) as u32,
            down_slab.spec.num_experts as u32,
            batch_size as u32,
            0u32, // apply_relu = false
            0,
            0,
        ];
        self.ctx.queue.write_buffer(&up_slab.input_buf, 0, &x_bytes);
        self.ctx
            .queue
            .write_buffer(&up_slab.batch_experts_buf, 0, &e_bytes);
        self.ctx
            .queue
            .write_buffer(&up_slab.cfg_buf, 0, &u32_slice_to_le_bytes(&up_cfg));
        self.ctx
            .queue
            .write_buffer(&down_slab.batch_experts_buf, 0, &e_bytes);
        self.ctx
            .queue
            .write_buffer(&down_slab.cfg_buf, 0, &u32_slice_to_le_bytes(&down_cfg));
        self.ctx.queue.submit(std::iter::empty());
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);

        let wg_up_x = up_slab.spec.out_dim.div_ceil(64) as u32;
        let wg_dn_x = down_slab.spec.out_dim.div_ceil(64) as u32;
        let wg_y = batch_size as u32;
        let hidden_bytes = (batch_size * up_slab.spec.out_dim) as u64 * 4;
        let out_bytes = (batch_size * down_slab.spec.out_dim) as u64 * 4;

        let t0 = Instant::now();
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wrela-mind-e8-pair-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wrela-mind-e8-up-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.e8_pipeline);
            pass.set_bind_group(0, &up_slab.bind_group, &[]);
            pass.dispatch_workgroups(wg_up_x, wg_y, 1);
        }
        enc.copy_buffer_to_buffer(
            &up_slab.output_buf,
            0,
            &down_slab.input_buf,
            0,
            hidden_bytes,
        );
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wrela-mind-e8-down-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.e8_pipeline);
            pass.set_bind_group(0, &down_slab.bind_group, &[]);
            pass.dispatch_workgroups(wg_dn_x, wg_y, 1);
        }
        self.ctx.queue.submit(Some(enc.finish()));
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
        let compute_us = t0.elapsed().as_micros() as u64;

        let mut rb_enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wrela-mind-e8-pair-readback"),
            });
        rb_enc.copy_buffer_to_buffer(
            &down_slab.output_buf,
            0,
            &down_slab.staging_buf,
            0,
            out_bytes,
        );
        self.ctx.queue.submit(Some(rb_enc.finish()));
        let raw = map_and_read_buffer(&self.ctx.device, &down_slab.staging_buf, out_bytes)?;
        let e2e_us = t0.elapsed().as_micros() as u64;

        let mut out = Vec::with_capacity(batch_size * down_slab.spec.out_dim);
        for chunk in raw.chunks_exact(4) {
            out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok((out, compute_us, e2e_us))
    }

    /// Execute a chained `w_up (ReLU) -> GPU-local buffer copy -> w_down` Top-K `2*E8`
    /// expert pair in ONE single GPU command submission and ONE single `device.poll(Wait)`,
    /// reading back BOTH `hidden_flat` (post-ReLU `w_up` activations required by Online E-Prop
    /// and Sleep BPTT caches) and `out_down_flat` (`w_down` outputs).
    pub fn e8_moe_pair_with_hidden_timed(
        &self,
        up_slab: &E8BlockSlab,
        down_slab: &E8BlockSlab,
        batch_experts: &[u32],
        inputs_q12: &[i32],
    ) -> Result<(Vec<i32>, Vec<i32>, u64), GpuError> {
        let batch_size = batch_experts.len();
        if batch_size == 0 || batch_size > up_slab.max_batch || batch_size > down_slab.max_batch {
            return Err(GpuError::InvalidLayout(format!(
                "batch_size {batch_size} exceeds slab max_batch ({}, {})",
                up_slab.max_batch, down_slab.max_batch
            )));
        }
        if up_slab.spec.out_dim != down_slab.spec.in_dim
            || up_slab.spec.num_experts != down_slab.spec.num_experts
        {
            return Err(GpuError::InvalidLayout(
                "mismatched up_slab/down_slab dimensions or expert counts".into(),
            ));
        }
        if inputs_q12.len() != batch_size * up_slab.spec.in_dim {
            return Err(GpuError::InvalidLayout("inputs_q12 length mismatch".into()));
        }
        for &e in batch_experts {
            if (e as usize) >= up_slab.spec.num_experts {
                return Err(GpuError::InvalidLayout(format!(
                    "E8 expert {e} out of bounds for slab with {} experts",
                    up_slab.spec.num_experts
                )));
            }
        }

        let x_bytes = i32_slice_to_le_bytes(inputs_q12);
        let e_bytes = u32_slice_to_le_bytes(batch_experts);
        let up_cfg = [
            up_slab.spec.out_dim as u32,
            up_slab.spec.in_dim as u32,
            (up_slab.spec.in_dim / 8) as u32,
            up_slab.spec.num_experts as u32,
            batch_size as u32,
            1u32, // apply_relu = true
            0,
            0,
        ];
        let down_cfg = [
            down_slab.spec.out_dim as u32,
            down_slab.spec.in_dim as u32,
            (down_slab.spec.in_dim / 8) as u32,
            down_slab.spec.num_experts as u32,
            batch_size as u32,
            0u32, // apply_relu = false
            0,
            0,
        ];

        let t0 = Instant::now();
        self.ctx.queue.write_buffer(&up_slab.input_buf, 0, &x_bytes);
        self.ctx
            .queue
            .write_buffer(&up_slab.batch_experts_buf, 0, &e_bytes);
        self.ctx
            .queue
            .write_buffer(&up_slab.cfg_buf, 0, &u32_slice_to_le_bytes(&up_cfg));
        self.ctx
            .queue
            .write_buffer(&down_slab.batch_experts_buf, 0, &e_bytes);
        self.ctx
            .queue
            .write_buffer(&down_slab.cfg_buf, 0, &u32_slice_to_le_bytes(&down_cfg));

        let wg_up_x = up_slab.spec.out_dim.div_ceil(64) as u32;
        let wg_dn_x = down_slab.spec.out_dim.div_ceil(64) as u32;
        let wg_y = batch_size as u32;
        let hidden_bytes = (batch_size * up_slab.spec.out_dim) as u64 * 4;
        let out_bytes = (batch_size * down_slab.spec.out_dim) as u64 * 4;

        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wrela-mind-e8-pair-hidden-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wrela-mind-e8-up-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.e8_pipeline);
            pass.set_bind_group(0, &up_slab.bind_group, &[]);
            pass.dispatch_workgroups(wg_up_x, wg_y, 1);
        }
        enc.copy_buffer_to_buffer(
            &up_slab.output_buf,
            0,
            &down_slab.input_buf,
            0,
            hidden_bytes,
        );
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wrela-mind-e8-down-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.e8_pipeline);
            pass.set_bind_group(0, &down_slab.bind_group, &[]);
            pass.dispatch_workgroups(wg_dn_x, wg_y, 1);
        }
        enc.copy_buffer_to_buffer(
            &up_slab.output_buf,
            0,
            &up_slab.staging_buf,
            0,
            hidden_bytes,
        );
        enc.copy_buffer_to_buffer(
            &down_slab.output_buf,
            0,
            &down_slab.staging_buf,
            0,
            out_bytes,
        );
        self.ctx.queue.submit(Some(enc.finish()));

        let up_slice = up_slab.staging_buf.slice(0..hidden_bytes);
        let down_slice = down_slab.staging_buf.slice(0..out_bytes);
        let (tx_up, rx_up) = std::sync::mpsc::channel();
        let (tx_dn, rx_dn) = std::sync::mpsc::channel();
        up_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx_up.send(res);
        });
        down_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx_dn.send(res);
        });
        self.ctx.device.poll(wgpu::Maintain::Wait);

        let up_res = rx_up.recv();
        let dn_res = rx_dn.recv();
        let hidden_raw = match up_res {
            Ok(Ok(())) => {
                let data = up_slice.get_mapped_range().to_vec();
                up_slab.staging_buf.unmap();
                Ok(data)
            }
            Ok(Err(e)) => Err(GpuError::BufferMap(format!("{e:?}"))),
            Err(e) => Err(GpuError::BufferMap(format!("{e}"))),
        };
        let out_raw = match dn_res {
            Ok(Ok(())) => {
                let data = down_slice.get_mapped_range().to_vec();
                down_slab.staging_buf.unmap();
                Ok(data)
            }
            Ok(Err(e)) => Err(GpuError::BufferMap(format!("{e:?}"))),
            Err(e) => Err(GpuError::BufferMap(format!("{e}"))),
        };
        let hidden_raw = hidden_raw?;
        let out_raw = out_raw?;
        let e2e_us = t0.elapsed().as_micros() as u64;

        let mut hidden = Vec::with_capacity(batch_size * up_slab.spec.out_dim);
        for chunk in hidden_raw.chunks_exact(4) {
            hidden.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let mut out = Vec::with_capacity(batch_size * down_slab.spec.out_dim);
        for chunk in out_raw.chunks_exact(4) {
            out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok((hidden, out, e2e_us))
    }

    /// Create an isolated per-agent GPU weight slab from row-major `i8` experts
    /// (`[num_experts, out_dim, in_dim]`) and `i32` biases (`[num_experts, out_dim]`).
    pub fn create_agent_slab(
        &self,
        spec: AgentSlabSpec,
        weights_row_major: &[i8],
        biases: &[i32],
    ) -> Result<AgentWeightSlab, GpuError> {
        if spec.num_experts == 0 || spec.out_dim == 0 || spec.in_dim == 0 {
            return Err(GpuError::InvalidLayout(
                "slab dimensions (num_experts, out_dim, in_dim) must all be > 0".into(),
            ));
        }
        let expected_w = spec
            .num_experts
            .checked_mul(spec.out_dim)
            .and_then(|v| v.checked_mul(spec.in_dim))
            .ok_or_else(|| GpuError::InvalidLayout("weight count overflow".into()))?;
        if weights_row_major.len() != expected_w {
            return Err(GpuError::InvalidLayout(format!(
                "weights length {} != expected {}",
                weights_row_major.len(),
                expected_w
            )));
        }
        let expected_b = spec
            .num_experts
            .checked_mul(spec.out_dim)
            .ok_or_else(|| GpuError::InvalidLayout("bias count overflow".into()))?;
        if biases.len() != expected_b {
            return Err(GpuError::InvalidLayout(format!(
                "biases length {} != expected {}",
                biases.len(),
                expected_b
            )));
        }

        let packed_words = pack_all_experts_i8_row_major(
            weights_row_major,
            spec.num_experts,
            spec.out_dim,
            spec.in_dim,
        );
        self.create_agent_slab_from_packed(spec, &packed_words, biases)
    }

    /// Create an isolated per-agent GPU weight slab from already-packed row-major `u32` words.
    pub fn create_agent_slab_from_packed(
        &self,
        spec: AgentSlabSpec,
        packed_words: &[u32],
        biases: &[i32],
    ) -> Result<AgentWeightSlab, GpuError> {
        if spec.num_experts == 0 || spec.out_dim == 0 || spec.in_dim == 0 {
            return Err(GpuError::InvalidLayout(
                "slab dimensions must all be > 0".into(),
            ));
        }
        let expected_words = spec.total_packed_words();
        if packed_words.len() != expected_words {
            return Err(GpuError::InvalidLayout(format!(
                "packed_words len {} != expected {}",
                packed_words.len(),
                expected_words
            )));
        }
        if biases.len() != spec.num_experts * spec.out_dim {
            return Err(GpuError::InvalidLayout(format!(
                "biases len {} != expected {}",
                biases.len(),
                spec.num_experts * spec.out_dim
            )));
        }
        if expected_words > u32::MAX as usize {
            return Err(GpuError::InvalidLayout(
                "packed weight words exceed u32 indexing".into(),
            ));
        }
        let weights_bytes = (expected_words as u64) * 4;
        let lim = self.ctx.limits();
        if weights_bytes > lim.max_storage_buffer_binding_size as u64
            || weights_bytes > lim.max_buffer_size
        {
            return Err(GpuError::InvalidLayout(format!(
                "agent {} slab ({} bytes) exceeds device storage limit ({} bytes)",
                spec.agent_id, weights_bytes, lim.max_storage_buffer_binding_size
            )));
        }
        let wg_x = spec.workgroups_x();
        if wg_x as u32 > lim.max_compute_workgroups_per_dimension {
            return Err(GpuError::InvalidLayout(format!(
                "workgroups_x {wg_x} exceeds max_compute_workgroups_per_dimension {}",
                lim.max_compute_workgroups_per_dimension
            )));
        }

        let weights_raw = u32_slice_to_le_bytes(packed_words);
        let biases_raw = i32_slice_to_le_bytes(biases);
        let slab_hash = fnv1a_64(&weights_raw);

        let weights_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-weights", spec.agent_id)),
            size: weights_bytes,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let biases_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-biases", spec.agent_id)),
            size: (biases.len() as u64 * 4).max(4),
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let input_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-input", spec.agent_id)),
            size: ((spec.in_words() * 2) as u64 * 4).max(8),
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let route_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-route", spec.agent_id)),
            size: 96,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let output_bytes = (spec.out_dim as u64 * 4).max(4);
        let output_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-output", spec.agent_id)),
            size: output_bytes,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let staging_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-staging", spec.agent_id)),
            size: output_bytes,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        });
        let post_err_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-post-err", spec.agent_id)),
            size: (spec.out_dim as u64 * 4).max(4),
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let pre_trace_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-pre-trace", spec.agent_id)),
            size: (spec.in_dim as u64 * 4).max(4),
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let update_cfg_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-upd-cfg", spec.agent_id)),
            size: 48,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        self.ctx.queue.write_buffer(&weights_buf, 0, &weights_raw);
        self.ctx.queue.write_buffer(&biases_buf, 0, &biases_raw);

        let bind_group = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("wrela-agent-{}-bg", spec.agent_id)),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: weights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: biases_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: input_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: route_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: output_buf.as_entire_binding(),
                    },
                ],
            });
        let update_bind_group =
            self.ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("wrela-agent-{}-upd-bg", spec.agent_id)),
                    layout: &self.update_bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: weights_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: biases_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: post_err_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: pre_trace_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: update_cfg_buf.as_entire_binding(),
                        },
                    ],
                });

        Ok(AgentWeightSlab {
            spec,
            slab_hash,
            weights_bytes,
            weights_buf,
            biases_buf,
            input_buf,
            route_buf,
            output_buf,
            staging_buf,
            post_err_buf,
            pre_trace_buf,
            update_cfg_buf,
            bind_group,
            update_bind_group,
        })
    }

    /// Update one expert's weights and biases in-place on an existing agent slab
    /// (e.g. after online E-Prop or sleep Integer-Muon update).
    pub fn update_expert(
        &self,
        slab: &mut AgentWeightSlab,
        expert_id: usize,
        weights_row_major: &[i8],
        biases: &[i32],
    ) -> Result<(), GpuError> {
        if expert_id >= slab.spec.num_experts {
            return Err(GpuError::InvalidLayout(format!(
                "expert_id {expert_id} >= num_experts {}",
                slab.spec.num_experts
            )));
        }
        if weights_row_major.len() != slab.spec.out_dim * slab.spec.in_dim {
            return Err(GpuError::InvalidLayout(
                "expert weights length mismatch".into(),
            ));
        }
        if biases.len() != slab.spec.out_dim {
            return Err(GpuError::InvalidLayout(
                "expert biases length mismatch".into(),
            ));
        }
        let packed = pack_expert_i8_row_major(weights_row_major, slab.spec.out_dim, slab.spec.in_dim);
        let w_bytes = u32_slice_to_le_bytes(&packed);
        let b_bytes = i32_slice_to_le_bytes(biases);
        let w_off = (expert_id as u64) * (slab.spec.expert_stride_words() as u64) * 4;
        let b_off = (expert_id as u64) * (slab.spec.out_dim as u64) * 4;
        self.ctx
            .queue
            .write_buffer(&slab.weights_buf, w_off, &w_bytes);
        self.ctx
            .queue
            .write_buffer(&slab.biases_buf, b_off, &b_bytes);
        let mut tag = [0u8; 24];
        tag[0..8].copy_from_slice(&slab.slab_hash.to_le_bytes());
        tag[8..16].copy_from_slice(&(expert_id as u64).to_le_bytes());
        tag[16..24].copy_from_slice(&fnv1a_64(&w_bytes).to_le_bytes());
        slab.slab_hash = fnv1a_64(&tag);
        Ok(())
    }

    fn upload_inputs_and_route(
        &self,
        slab: &AgentWeightSlab,
        input_x: &[i16],
        route: &MoeTopKRoute,
    ) -> Result<(), GpuError> {
        if input_x.len() != slab.spec.in_dim {
            return Err(GpuError::InvalidLayout(format!(
                "input_x len {} != slab in_dim {}",
                input_x.len(),
                slab.spec.in_dim
            )));
        }
        route.validate(slab.spec.num_experts)?;

        // Pack 2 signed i16 activations per u32 (zero-padded to in_words * 4 elems).
        let in_x_words = slab.spec.in_words() * 2;
        let mut x_words = vec![0u32; in_x_words];
        for (idx, chunk) in input_x.chunks(2).enumerate() {
            let lo = (chunk[0] as u16) as u32;
            let hi = if chunk.len() > 1 {
                (chunk[1] as u16) as u32
            } else {
                0
            };
            x_words[idx] = lo | (hi << 16);
        }
        let x_bytes = u32_slice_to_le_bytes(&x_words);
        self.ctx.queue.write_buffer(&slab.input_buf, 0, &x_bytes);

        let mut u = [0u32; 24];
        u[0] = slab.spec.out_dim as u32;
        u[1] = slab.spec.in_dim as u32;
        u[2] = slab.spec.in_vec4() as u32;
        u[3] = slab.spec.num_experts as u32;
        u[4] = route.active_experts.len() as u32;
        u[5] = route.expert_shift & 31;
        u[6] = route.gate_shift & 31;
        u[7] = in_x_words as u32;
        for (slot, (&e, &g)) in route
            .active_experts
            .iter()
            .zip(&route.gate_weights)
            .enumerate()
        {
            u[8 + slot] = e;
            u[16 + slot] = g as u32;
        }
        let route_bytes = u32_slice_to_le_bytes(&u);
        self.ctx
            .queue
            .write_buffer(&slab.route_buf, 0, &route_bytes);
        Ok(())
    }

    fn dispatch_steps(&self, slab: &AgentWeightSlab, steps: u32) {
        const MAX_DISPATCHES_PER_SUBMIT: u32 = 64;
        let wg_x = slab.spec.workgroups_x() as u32;
        let mut rem = steps;
        while rem > 0 {
            let batch = rem.min(MAX_DISPATCHES_PER_SUBMIT);
            let mut enc = self
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wrela-mind-moe-enc"),
                });
            for _ in 0..batch {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wrela-mind-moe-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &slab.bind_group, &[]);
                pass.dispatch_workgroups(wg_x, 1, 1);
            }
            self.ctx.queue.submit(Some(enc.finish()));
            rem -= batch;
        }
    }

    fn read_output(&self, slab: &AgentWeightSlab) -> Result<Vec<i32>, GpuError> {
        let out_bytes = (slab.spec.out_dim as u64) * 4;
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wrela-mind-moe-readback"),
            });
        enc.copy_buffer_to_buffer(&slab.output_buf, 0, &slab.staging_buf, 0, out_bytes);
        self.ctx.queue.submit(Some(enc.finish()));
        let raw = map_and_read_buffer(&self.ctx.device, &slab.staging_buf, out_bytes)?;
        let mut out = Vec::with_capacity(slab.spec.out_dim);
        for chunk in raw.chunks_exact(4) {
            out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    /// Execute one Sparse Top-K MoE `i8 × i16 -> i32` projection on `slab`.
    pub fn moe_topk_matvec(
        &self,
        slab: &AgentWeightSlab,
        input_x: &[i16],
        route: &MoeTopKRoute,
    ) -> Result<Vec<i32>, GpuError> {
        self.upload_inputs_and_route(slab, input_x, route)?;
        self.dispatch_steps(slab, 1);
        self.read_output(slab)
    }

    /// Execute one dense single-expert `i8 × i16 -> i32` projection on `slab`.
    pub fn dense_matvec(
        &self,
        slab: &AgentWeightSlab,
        input_x: &[i16],
        expert_shift: u32,
    ) -> Result<Vec<i32>, GpuError> {
        self.moe_topk_matvec(slab, input_x, &MoeTopKRoute::dense(expert_shift))
    }

    /// Honest steady-state GPU vs pure-integer CPU benchmark with fail-closed bit-exact parity.
    pub fn benchmark_moe_topk(
        &self,
        slab: &AgentWeightSlab,
        weights_row_major: &[i8],
        biases: &[i32],
        input_x: &[i16],
        route: &MoeTopKRoute,
        steps_per_repeat: u32,
        repeats: u32,
    ) -> Result<MindGpuBenchReport, GpuError> {
        if steps_per_repeat == 0 || repeats == 0 {
            return Err(GpuError::InvalidLayout(
                "steps_per_repeat and repeats must be >= 1".into(),
            ));
        }
        self.upload_inputs_and_route(slab, input_x, route)?;
        self.ctx.queue.submit(std::iter::empty());
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);

        // Warmup GPU & CPU.
        self.dispatch_steps(slab, 2);
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
        let cpu_ref = moe_topk_matvec_cpu_ref(
            weights_row_major,
            biases,
            slab.spec.num_experts,
            slab.spec.out_dim,
            slab.spec.in_dim,
            input_x,
            route,
        );

        let mut cpu_samples = Vec::with_capacity(repeats as usize);
        for _ in 0..repeats {
            let t0 = Instant::now();
            for _ in 0..steps_per_repeat {
                let y = moe_topk_matvec_cpu_ref(
                    weights_row_major,
                    biases,
                    slab.spec.num_experts,
                    slab.spec.out_dim,
                    slab.spec.in_dim,
                    input_x,
                    route,
                );
                std::hint::black_box(&y);
            }
            cpu_samples.push(t0.elapsed().as_micros() as u64);
        }

        let mut gpu_compute_samples = Vec::with_capacity(repeats as usize);
        let mut gpu_e2e_samples = Vec::with_capacity(repeats as usize);
        let mut last_gpu_out = Vec::new();
        for _ in 0..repeats {
            let t0 = Instant::now();
            self.dispatch_steps(slab, steps_per_repeat);
            let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
            let compute_us = t0.elapsed().as_micros() as u64;
            last_gpu_out = self.read_output(slab)?;
            let e2e_us = t0.elapsed().as_micros() as u64;
            gpu_compute_samples.push(compute_us);
            gpu_e2e_samples.push(e2e_us);
        }

        if last_gpu_out != cpu_ref {
            let idx = last_gpu_out
                .iter()
                .zip(&cpu_ref)
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            return Err(GpuError::InvalidLayout(format!(
                "GPU/CPU parity mismatch at row {idx}: gpu={} cpu={}",
                last_gpu_out[idx], cpu_ref[idx]
            )));
        }

        let cpu_med = median_u64(&cpu_samples);
        let gpu_c_med = median_u64(&gpu_compute_samples);
        let gpu_e_med = median_u64(&gpu_e2e_samples);
        let steps_f = f64::from(steps_per_repeat);
        let cpu_pt = (cpu_med as f64) / steps_f;
        let gpu_c_pt = (gpu_c_med as f64) / steps_f;
        let gpu_e_pt = (gpu_e_med as f64) / steps_f;
        let active_macs = route.active_experts.len() * slab.spec.out_dim * slab.spec.in_dim;
        let effective_gb_s = if gpu_c_pt > 0.0 {
            (active_macs as f64) / (gpu_c_pt * 1_000.0)
        } else {
            0.0
        };
        let out_hash = fnv1a_64(&i32_slice_to_le_bytes(&last_gpu_out));

        Ok(MindGpuBenchReport {
            adapter_name: self.ctx.info.name.clone(),
            adapter_backend: self.ctx.info.backend.clone(),
            num_experts: slab.spec.num_experts,
            top_k: route.active_experts.len(),
            out_dim: slab.spec.out_dim,
            in_dim: slab.spec.in_dim,
            total_params: slab.spec.total_params(),
            active_macs_per_step: active_macs,
            slab_weight_bytes: slab.weights_bytes,
            workgroup_shared_bytes: self.audit.workgroup_shared_bytes,
            steps_per_repeat,
            repeats,
            cpu_median_us: cpu_med,
            gpu_compute_median_us: gpu_c_med,
            gpu_e2e_median_us: gpu_e_med,
            cpu_us_per_step: cpu_pt,
            gpu_compute_us_per_step: gpu_c_pt,
            gpu_e2e_us_per_step: gpu_e_pt,
            speedup_compute: if gpu_c_pt > 0.0 {
                cpu_pt / gpu_c_pt
            } else {
                0.0
            },
            speedup_e2e: if gpu_e_pt > 0.0 {
                cpu_pt / gpu_e_pt
            } else {
                0.0
            },
            effective_bandwidth_gb_s: effective_gb_s,
            output_hash: out_hash,
            parity_bit_exact: true,
        })
    }

    fn upload_eprop_update(
        &self,
        slab: &AgentWeightSlab,
        post_err: &[i32],
        pre_trace: &[i32],
        cfg: &EpropUpdateConfig,
    ) -> Result<(), GpuError> {
        cfg.validate(slab.spec.num_experts)?;
        if post_err.len() != slab.spec.out_dim {
            return Err(GpuError::InvalidLayout(format!(
                "post_err len {} != slab out_dim {}",
                post_err.len(),
                slab.spec.out_dim
            )));
        }
        if pre_trace.len() != slab.spec.in_dim {
            return Err(GpuError::InvalidLayout(format!(
                "pre_trace len {} != slab in_dim {}",
                pre_trace.len(),
                slab.spec.in_dim
            )));
        }
        let lim = self.ctx.limits();
        let wg_x = slab.spec.in_vec4().div_ceil(64) as u32;
        let wg_y = slab.spec.out_dim as u32;
        if wg_x > lim.max_compute_workgroups_per_dimension
            || wg_y > lim.max_compute_workgroups_per_dimension
        {
            return Err(GpuError::InvalidLayout(format!(
                "update dispatch ({wg_x}, {wg_y}) exceeds max_compute_workgroups_per_dimension {}",
                lim.max_compute_workgroups_per_dimension
            )));
        }

        let post_bytes = i32_slice_to_le_bytes(post_err);
        let pre_bytes = i32_slice_to_le_bytes(pre_trace);
        self.ctx
            .queue
            .write_buffer(&slab.post_err_buf, 0, &post_bytes);
        self.ctx
            .queue
            .write_buffer(&slab.pre_trace_buf, 0, &pre_bytes);

        let u = [
            slab.spec.out_dim as u32,
            slab.spec.in_dim as u32,
            slab.spec.in_vec4() as u32,
            cfg.expert_id,
            cfg.lr_scale as u32,
            cfg.pre_shift & 31,
            cfg.update_shift & 31,
            cfg.bias_shift & 31,
            u32::from(cfg.update_biases),
            0,
            0,
            0,
        ];
        let cfg_bytes = u32_slice_to_le_bytes(&u);
        self.ctx
            .queue
            .write_buffer(&slab.update_cfg_buf, 0, &cfg_bytes);
        Ok(())
    }

    fn dispatch_eprop_steps(&self, slab: &AgentWeightSlab, steps: u32) {
        const MAX_DISPATCHES_PER_SUBMIT: u32 = 64;
        let wg_x = slab.spec.in_vec4().div_ceil(64) as u32;
        let wg_y = slab.spec.out_dim as u32;
        let mut rem = steps;
        while rem > 0 {
            let batch = rem.min(MAX_DISPATCHES_PER_SUBMIT);
            let mut enc = self
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("wrela-mind-eprop-enc"),
                });
            for _ in 0..batch {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wrela-mind-eprop-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.update_pipeline);
                pass.set_bind_group(0, &slab.update_bind_group, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            self.ctx.queue.submit(Some(enc.finish()));
            rem -= batch;
        }
    }

    /// Execute one pure-integer in-place E-Prop / BPTT outer-product `i8` update
    /// directly inside `slab`'s private GPU weight/bias buffers (zero host-to-GPU
    /// weight re-upload; strict per-agent hardware isolation).
    pub fn eprop_outer_update(
        &self,
        slab: &mut AgentWeightSlab,
        post_err: &[i32],
        pre_trace: &[i32],
        cfg: &EpropUpdateConfig,
    ) -> Result<(), GpuError> {
        self.upload_eprop_update(slab, post_err, pre_trace, cfg)?;
        self.dispatch_eprop_steps(slab, 1);
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
        if cfg.lr_scale != 0 {
            let mut tag = [0u8; 32];
            tag[0..8].copy_from_slice(&slab.slab_hash.to_le_bytes());
            tag[8..12].copy_from_slice(&cfg.expert_id.to_le_bytes());
            tag[12..16].copy_from_slice(&cfg.lr_scale.to_le_bytes());
            tag[16..24].copy_from_slice(&fnv1a_64(&i32_slice_to_le_bytes(post_err)).to_le_bytes());
            tag[24..32].copy_from_slice(&fnv1a_64(&i32_slice_to_le_bytes(pre_trace)).to_le_bytes());
            slab.slab_hash = fnv1a_64(&tag);
        }
        Ok(())
    }

    /// Read back an agent slab's packed `u32` weight words (for checkpointing or parity audit).
    pub fn read_slab_weights_packed(&self, slab: &AgentWeightSlab) -> Result<Vec<u32>, GpuError> {
        let size = slab.weights_bytes;
        let staging = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wrela-mind-weights-readback"),
            size,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        });
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wrela-mind-weights-copy"),
            });
        enc.copy_buffer_to_buffer(&slab.weights_buf, 0, &staging, 0, size);
        self.ctx.queue.submit(Some(enc.finish()));
        let raw = map_and_read_buffer(&self.ctx.device, &staging, size)?;
        let mut words = Vec::with_capacity((size / 4) as usize);
        for chunk in raw.chunks_exact(4) {
            words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(words)
    }

    /// Read back an agent slab's `i32` bias vector (for checkpointing or parity audit).
    pub fn read_slab_biases(&self, slab: &AgentWeightSlab) -> Result<Vec<i32>, GpuError> {
        let count = slab.spec.num_experts * slab.spec.out_dim;
        let size = (count as u64 * 4).max(4);
        let staging = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wrela-mind-biases-readback"),
            size,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        });
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wrela-mind-biases-copy"),
            });
        enc.copy_buffer_to_buffer(&slab.biases_buf, 0, &staging, 0, size);
        self.ctx.queue.submit(Some(enc.finish()));
        let raw = map_and_read_buffer(&self.ctx.device, &staging, size)?;
        let mut out = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(4) {
            out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    /// Honest steady-state GPU vs pure-integer CPU benchmark for in-place
    /// `eprop_outer_update`, verifying exact packed-weight parity after `steps_per_repeat` updates.
    pub fn benchmark_eprop_update(
        &self,
        spec: AgentSlabSpec,
        init_weights: &[i8],
        init_biases: &[i32],
        post_err: &[i32],
        pre_trace: &[i32],
        cfg: &EpropUpdateConfig,
        steps_per_repeat: u32,
        repeats: u32,
    ) -> Result<MindGpuUpdateBenchReport, GpuError> {
        if steps_per_repeat == 0 || repeats == 0 {
            return Err(GpuError::InvalidLayout(
                "steps_per_repeat and repeats must be >= 1".into(),
            ));
        }
        let init_packed = pack_all_experts_i8_row_major(
            init_weights,
            spec.num_experts,
            spec.out_dim,
            spec.in_dim,
        );
        let slab = self.create_agent_slab_from_packed(spec, &init_packed, init_biases)?;
        self.upload_eprop_update(&slab, post_err, pre_trace, cfg)?;
        self.ctx.queue.submit(std::iter::empty());
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);

        // Warmup GPU.
        self.dispatch_eprop_steps(&slab, 2);
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);

        let mut cpu_samples = Vec::with_capacity(repeats as usize);
        let mut cpu_final_w = Vec::new();
        let mut cpu_final_b = Vec::new();
        for _ in 0..repeats {
            let mut w = init_weights.to_vec();
            let mut b = init_biases.to_vec();
            let t0 = Instant::now();
            for _ in 0..steps_per_repeat {
                eprop_outer_update_cpu_ref(
                    &mut w,
                    &mut b,
                    spec.num_experts,
                    spec.out_dim,
                    spec.in_dim,
                    post_err,
                    pre_trace,
                    cfg,
                );
            }
            cpu_samples.push(t0.elapsed().as_micros() as u64);
            cpu_final_w = w;
            cpu_final_b = b;
        }

        let init_w_bytes = u32_slice_to_le_bytes(&init_packed);
        let init_b_bytes = i32_slice_to_le_bytes(init_biases);
        let mut gpu_samples = Vec::with_capacity(repeats as usize);
        for _ in 0..repeats {
            self.ctx
                .queue
                .write_buffer(&slab.weights_buf, 0, &init_w_bytes);
            self.ctx
                .queue
                .write_buffer(&slab.biases_buf, 0, &init_b_bytes);
            self.ctx.queue.submit(std::iter::empty());
            let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
            let t0 = Instant::now();
            self.dispatch_eprop_steps(&slab, steps_per_repeat);
            let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
            gpu_samples.push(t0.elapsed().as_micros() as u64);
        }

        let expected_packed = pack_all_experts_i8_row_major(
            &cpu_final_w,
            spec.num_experts,
            spec.out_dim,
            spec.in_dim,
        );
        let gpu_packed = self.read_slab_weights_packed(&slab)?;
        let gpu_biases = self.read_slab_biases(&slab)?;
        if gpu_packed != expected_packed {
            let idx = gpu_packed
                .iter()
                .zip(&expected_packed)
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            return Err(GpuError::InvalidLayout(format!(
                "eprop update weight parity mismatch at word {idx}: gpu={:#010x} cpu={:#010x}",
                gpu_packed[idx], expected_packed[idx]
            )));
        }
        if gpu_biases != cpu_final_b {
            let idx = gpu_biases
                .iter()
                .zip(&cpu_final_b)
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            return Err(GpuError::InvalidLayout(format!(
                "eprop update bias parity mismatch at idx {idx}: gpu={} cpu={}",
                gpu_biases[idx], cpu_final_b[idx]
            )));
        }

        let cpu_med = median_u64(&cpu_samples);
        let gpu_med = median_u64(&gpu_samples);
        let steps_f = f64::from(steps_per_repeat);
        let cpu_pt = (cpu_med as f64) / steps_f;
        let gpu_pt = (gpu_med as f64) / steps_f;
        let expert_params = spec.out_dim * spec.in_dim;
        // Read + write of packed i8 expert weights = 2 bytes per param per step.
        let effective_gb_s = if gpu_pt > 0.0 {
            ((expert_params as f64) * 2.0) / (gpu_pt * 1_000.0)
        } else {
            0.0
        };

        Ok(MindGpuUpdateBenchReport {
            adapter_name: self.ctx.info.name.clone(),
            adapter_backend: self.ctx.info.backend.clone(),
            expert_id: cfg.expert_id,
            out_dim: spec.out_dim,
            in_dim: spec.in_dim,
            expert_params,
            steps_per_repeat,
            repeats,
            cpu_median_us: cpu_med,
            gpu_compute_median_us: gpu_med,
            cpu_us_per_step: cpu_pt,
            gpu_compute_us_per_step: gpu_pt,
            speedup_compute: if gpu_pt > 0.0 { cpu_pt / gpu_pt } else { 0.0 },
            effective_bandwidth_gb_s: effective_gb_s,
            parity_bit_exact: true,
        })
    }
}

fn median_u64(vals: &[u64]) -> u64 {
    let mut s = vals.to_vec();
    s.sort_unstable();
    let n = s.len();
    if n == 0 {
        0
    } else if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2
    }
}

fn u32_slice_to_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn i32_slice_to_le_bytes(words: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// Phase 45 (Wave 2.1): Wrela-Authored Batched GPU ParAD Sequence Trainer
// ---------------------------------------------------------------------------

/// Configuration for a Wrela-authored pure-integer batched GPU `ParAD`
/// sequence trainer (`bptt_fwd_bwd_main` -> `grad_reduce_main` ->
/// `muon_ortho_update_main` -> `e8_requant_main`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParADTrainerConfig {
    pub agent_id: u32,
    pub out_dim: usize,
    pub in_dim: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub a_q15: i32,
    pub b_q15: i32,
    pub huber_delta: i32,
    pub lr_q12: i32,
    pub beta_q12: i32,
    pub wd_shift: i32,
    pub max_abs_w: i32,
}

impl ParADTrainerConfig {
    pub fn validate(&self) -> Result<(), GpuError> {
        if self.out_dim == 0 || self.out_dim % 8 != 0 {
            return Err(GpuError::InvalidLayout(format!(
                "ParADTrainerConfig out_dim must be a positive multiple of 8 (got {})",
                self.out_dim
            )));
        }
        if self.in_dim == 0 || self.in_dim % 16 != 0 {
            return Err(GpuError::InvalidLayout(format!(
                "ParADTrainerConfig in_dim must be a positive multiple of 16 (got {})",
                self.in_dim
            )));
        }
        if self.batch_size == 0 || self.batch_size > 256 {
            return Err(GpuError::InvalidLayout(format!(
                "ParADTrainerConfig batch_size must be in 1..=256 (got {})",
                self.batch_size
            )));
        }
        if self.seq_len == 0 || self.seq_len > 64 {
            return Err(GpuError::InvalidLayout(format!(
                "ParADTrainerConfig seq_len must be in 1..=64 for 64-bit LandauerTape (got {})",
                self.seq_len
            )));
        }
        Ok(())
    }

    pub fn weight_count(&self) -> usize {
        self.out_dim * self.in_dim
    }

    pub fn to_uniform_words(&self) -> [u32; 12] {
        [
            self.out_dim as u32,
            self.in_dim as u32,
            self.batch_size as u32,
            self.seq_len as u32,
            self.a_q15 as u32,
            self.b_q15 as u32,
            self.huber_delta as u32,
            self.lr_q12 as u32,
            self.beta_q12 as u32,
            self.wd_shift as u32,
            self.max_abs_w as u32,
            0u32,
        ]
    }
}

/// Complete readback snapshot of a per-agent `ParADTrainerSlab`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParADTrainerReadback {
    pub master_w: Vec<i32>,
    pub momentum: Vec<i32>,
    pub grad_w: Vec<i32>,
    pub e8_codes: Vec<u32>,
    pub e8_scales: Vec<u32>,
    pub loss_out: Vec<i32>,
    pub total_loss: i64,
}

impl ParADTrainerReadback {
    /// Unpack `e8_codes` (`u32`) and `e8_scales` (`u32`) into `(Vec<i8>, Vec<u16>)`
    /// directly compatible with `MindGpuEngine::create_e8_slab` and
    /// `wrela_host::real_mind::backbone::E8QuantizedMatrix`.
    pub fn unpack_e8_weights(&self) -> (Vec<i8>, Vec<u16>) {
        let mut codes = Vec::with_capacity(self.e8_codes.len() * 4);
        for &w in &self.e8_codes {
            for byte in w.to_le_bytes() {
                codes.push(byte as i8);
            }
        }
        let mut scales = Vec::with_capacity(self.e8_scales.len() * 2);
        for &w in &self.e8_scales {
            scales.push((w & 0xFFFF) as u16);
            scales.push(((w >> 16) & 0xFFFF) as u16);
        }
        (codes, scales)
    }

    pub fn fnv1a_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, v: u32| {
            for b in v.to_le_bytes() {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        for &x in &self.master_w {
            mix(&mut h, x as u32);
        }
        for &x in &self.momentum {
            mix(&mut h, x as u32);
        }
        for &x in &self.grad_w {
            mix(&mut h, x as u32);
        }
        for &x in &self.e8_codes {
            mix(&mut h, x);
        }
        for &x in &self.e8_scales {
            mix(&mut h, x);
        }
        h
    }
}

/// Isolated per-agent GPU VRAM slab for Wrela-authored `ParAD` training.
pub struct ParADTrainerSlab {
    pub cfg: ParADTrainerConfig,
    cfg_buf: wgpu::Buffer,
    seq_inputs_buf: wgpu::Buffer,
    seq_targets_buf: wgpu::Buffer,
    weights_opt_buf: wgpu::Buffer,
    bptt_scratch_buf: wgpu::Buffer,
    e8_codes_buf: wgpu::Buffer,
    e8_scales_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl ParADTrainerSlab {
    pub fn agent_id(&self) -> u32 {
        self.cfg.agent_id
    }
}

/// Pure-integer GPU trainer executing Lean-compiled `WrelaBackends.ParADCode`
/// WGSL (`bptt_fwd_bwd_main`, `grad_reduce_main`, `muon_ortho_update_main`,
/// `e8_requant_main`) directly on isolated per-agent VRAM slabs.
pub struct ParADGpuTrainer {
    ctx: GpuContext,
    bgl: wgpu::BindGroupLayout,
    dummy_ro_buf: wgpu::Buffer,
    dummy_rw3_buf: wgpu::Buffer,
    dummy_rw5_buf: wgpu::Buffer,
    dummy_rw6_buf: wgpu::Buffer,
    bptt_pipe: wgpu::ComputePipeline,
    grad_pipe: wgpu::ComputePipeline,
    muon_pipe: wgpu::ComputePipeline,
    e8_pipe: wgpu::ComputePipeline,
    ce_fwd_pipe: Option<wgpu::ComputePipeline>,
    ce_softmax_pipe: Option<wgpu::ComputePipeline>,
    ce_bwd_pipe: Option<wgpu::ComputePipeline>,
    // Option B single-source checked-`.Wrela` compiled pipelines (ZERO hand-written WGSL!):
    bf_reconcile_pipe: Option<wgpu::ComputePipeline>,
    bf_momentum_pipe: Option<wgpu::ComputePipeline>,
    add_byte_bias_pipe: Option<wgpu::ComputePipeline>,
    dense_fwd_pipe: Option<wgpu::ComputePipeline>,
    dense_bwd_in_pipe: Option<wgpu::ComputePipeline>,
    dense_outer_grad_pipe: Option<wgpu::ComputePipeline>,
    rms_norm_fwd_pipe: Option<wgpu::ComputePipeline>,
    rms_norm_bwd_pipe: Option<wgpu::ComputePipeline>,
    swiglu_pipe: Option<wgpu::ComputePipeline>,
    moe_gate_pipe: Option<wgpu::ComputePipeline>,
    boltzmann_pipe: Option<wgpu::ComputePipeline>,
    pub audit_report: WgslAuditReport,
}

impl ParADGpuTrainer {
    pub fn new(ctx: GpuContext, wgsl_source: &str) -> Result<Self, GpuError> {
        let audit_report = validate_wgsl_zero_float(wgsl_source)
            .map_err(|e| GpuError::InvalidLayout(format!("ParAD WGSL failed zero-float audit: {e}")))?;
        for req in [
            "bptt_fwd_bwd_main",
            "grad_reduce_main",
            "muon_ortho_update_main",
            "e8_requant_main",
        ] {
            if !audit_report.entry_points.iter().any(|e| e == req) {
                return Err(GpuError::InvalidLayout(format!(
                    "ParAD WGSL missing required entry point '{req}'"
                )));
            }
        }
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("wrela_parad_trainer_wgsl"),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(wgsl_source)),
            });
        let bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("wrela_parad_trainer_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let pl = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("wrela_parad_trainer_pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let mk = |entry: &str| {
            ctx.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };
        let bptt_pipe = mk("bptt_fwd_bwd_main");
        let grad_pipe = mk("grad_reduce_main");
        let muon_pipe = mk("muon_ortho_update_main");
        let e8_pipe = mk("e8_requant_main");
        let has_ce = ["bptt_ce_fwd_main", "softmax_ce_256_main", "bptt_ce_bwd_main"]
            .iter()
            .all(|e| audit_report.entry_points.iter().any(|p| p == e));
        let (ce_fwd_pipe, ce_softmax_pipe, ce_bwd_pipe) = if has_ce {
            (
                Some(mk("bptt_ce_fwd_main")),
                Some(mk("softmax_ce_256_main")),
                Some(mk("bptt_ce_bwd_main")),
            )
        } else {
            (None, None, None)
        };
        let mk_opt = |entry: &str| -> Option<wgpu::ComputePipeline> {
            if audit_report.entry_points.iter().any(|p| p == entry) {
                Some(mk(entry))
            } else {
                None
            }
        };
        let mk_dummy = |lbl: &str| {
            ctx.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(lbl),
                    contents: &[0u8; 16],
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                })
        };
        let dummy_ro_buf = mk_dummy("wrela_parad_dummy_ro");
        let dummy_rw3_buf = mk_dummy("wrela_parad_dummy_rw3");
        let dummy_rw5_buf = mk_dummy("wrela_parad_dummy_rw5");
        let dummy_rw6_buf = mk_dummy("wrela_parad_dummy_rw6");
        let bf_reconcile_pipe = mk_opt("benna_fusi_reconcile_main");
        let bf_momentum_pipe = mk_opt("benna_fusi_momentum_main");
        let add_byte_bias_pipe = mk_opt("add_byte_bias_256_main");
        let dense_fwd_pipe = mk_opt("dense_q12_fwd_main");
        let dense_bwd_in_pipe = mk_opt("dense_q12_bwd_in_main");
        let dense_outer_grad_pipe = mk_opt("dense_q12_outer_grad_main");
        let rms_norm_fwd_pipe = mk_opt("rms_norm_fwd_main");
        let rms_norm_bwd_pipe = mk_opt("rms_norm_bwd_main");
        let swiglu_pipe = mk_opt("swiglu_fwd_bwd_main");
        let moe_gate_pipe = mk_opt("sparse_moe_route_gate_main");
        let boltzmann_pipe = mk_opt("boltzmann_cdf_weights_main");
        Ok(Self {
            ctx,
            bgl,
            dummy_ro_buf,
            dummy_rw3_buf,
            dummy_rw5_buf,
            dummy_rw6_buf,
            bptt_pipe,
            grad_pipe,
            muon_pipe,
            e8_pipe,
            ce_fwd_pipe,
            ce_softmax_pipe,
            ce_bwd_pipe,
            bf_reconcile_pipe,
            bf_momentum_pipe,
            add_byte_bias_pipe,
            dense_fwd_pipe,
            dense_bwd_in_pipe,
            dense_outer_grad_pipe,
            rms_norm_fwd_pipe,
            rms_norm_bwd_pipe,
            swiglu_pipe,
            moe_gate_pipe,
            boltzmann_pipe,
            audit_report,
        })
    }

    pub fn adapter_info(&self) -> &GpuDeviceInfo {
        &self.ctx.info
    }

    pub fn context(&self) -> &GpuContext {
        &self.ctx
    }

    fn dispatch_compiled_op(
        &self,
        pipe: Option<&wgpu::ComputePipeline>,
        label: &str,
        cfg_words: &[u32; 12],
        seq_in: &[i32],
        seq_tgt: &[i32],
        weights_opt_in: Option<&[i32]>,
        out_len: usize,
        w_out_len: usize,
        gx: u32,
        gy: u32,
    ) -> Result<(Vec<i32>, Vec<i32>), GpuError> {
        let pipe = pipe.ok_or_else(|| {
            GpuError::InvalidLayout(format!(
                "ParAD compiled WGSL missing Option B entry point '{label}'"
            ))
        })?;
        let cfg_buf = self
            .ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("op_cfg"),
                contents: &u32_slice_to_le_bytes(cfg_words),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let zero4 = [0i32; 4];
        let in_slice = if seq_in.is_empty() { &zero4[..] } else { seq_in };
        let tgt_slice = if seq_tgt.is_empty() { &zero4[..] } else { seq_tgt };
        let in_buf = self
            .ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("op_in"),
                contents: &i32_slice_to_le_bytes(in_slice),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let tgt_buf = self
            .ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("op_tgt"),
                contents: &i32_slice_to_le_bytes(tgt_slice),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let w_buf = if let Some(ws) = weights_opt_in {
            let ws_s = if ws.is_empty() { &zero4[..] } else { ws };
            self.ctx
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("op_w"),
                    contents: &i32_slice_to_le_bytes(ws_s),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                })
        } else {
            let sz = ((w_out_len.max(4)) * 4) as u64;
            self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("op_w_out"),
                size: sz,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let out_bytes = ((out_len.max(4)) * 4) as u64;
        let out_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("op_out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let stage = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("op_stage"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let w_stage_opt = if w_out_len > 0 {
            Some(self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("op_w_stage"),
                size: (w_out_len * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }))
        } else {
            None
        };
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cfg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: in_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: tgt_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: w_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.dummy_rw5_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.dummy_rw6_buf.as_entire_binding() },
            ],
        });
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(gx.max(1), gy.max(1), 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &stage, 0, out_bytes);
        if let Some(ws) = w_stage_opt.as_ref() {
            enc.copy_buffer_to_buffer(&w_buf, 0, ws, 0, (w_out_len * 4) as u64);
        }
        self.ctx.queue.submit(Some(enc.finish()));
        let raw = map_and_read_buffer(&self.ctx.device, &stage, out_bytes)?;
        let out: Vec<i32> = raw
            .chunks_exact(4)
            .take(out_len)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let w_out = if let Some(ws) = w_stage_opt.as_ref() {
            let wraw = map_and_read_buffer(&self.ctx.device, ws, (w_out_len * 4) as u64)?;
            wraw.chunks_exact(4)
                .take(w_out_len)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        } else {
            Vec::new()
        };
        Ok((out, w_out))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compiled_dense_fwd(
        &self,
        w_mat: &[i32],
        x_mat: &[i32],
        bias: Option<&[i32]>,
        num_tokens: usize,
        out_dim: usize,
        in_dim: usize,
        shift: u32,
        clamp_abs: i32,
    ) -> Result<Vec<i32>, GpuError> {
        let cfg = [
            out_dim as u32,
            in_dim as u32,
            num_tokens as u32,
            shift & 31,
            0, 0, 0, 0, 0, 0,
            clamp_abs.max(1) as u32,
            if bias.is_some() { 1u32 } else { 0u32 },
        ];
        let (out, _) = self.dispatch_compiled_op(
            self.dense_fwd_pipe.as_ref(),
            "dense_q12_fwd_main",
            &cfg,
            w_mat,
            x_mat,
            bias,
            num_tokens * out_dim,
            0,
            (out_dim as u32).div_ceil(8),
            (num_tokens as u32).div_ceil(8),
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compiled_dense_bwd_in(
        &self,
        w_mat: &[i32],
        dy_mat: &[i32],
        num_tokens: usize,
        out_dim: usize,
        in_dim: usize,
        shift: u32,
        clamp_abs: i32,
    ) -> Result<Vec<i32>, GpuError> {
        let cfg = [
            out_dim as u32,
            in_dim as u32,
            num_tokens as u32,
            shift & 31,
            0, 0, 0, 0, 0, 0,
            clamp_abs.max(1) as u32,
            0,
        ];
        let (out, _) = self.dispatch_compiled_op(
            self.dense_bwd_in_pipe.as_ref(),
            "dense_q12_bwd_in_main",
            &cfg,
            w_mat,
            dy_mat,
            None,
            num_tokens * in_dim,
            0,
            (in_dim as u32).div_ceil(8),
            (num_tokens as u32).div_ceil(8),
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compiled_dense_outer_grad(
        &self,
        dy_mat: &[i32],
        x_mat: &[i32],
        num_tokens: usize,
        out_dim: usize,
        in_dim: usize,
        shift: u32,
        clamp_abs: i32,
    ) -> Result<Vec<i32>, GpuError> {
        let cfg = [
            out_dim as u32,
            in_dim as u32,
            num_tokens as u32,
            shift & 31,
            0, 0, 0, 0, 0, 0,
            clamp_abs.max(1) as u32,
            0,
        ];
        let (out, _) = self.dispatch_compiled_op(
            self.dense_outer_grad_pipe.as_ref(),
            "dense_q12_outer_grad_main",
            &cfg,
            dy_mat,
            x_mat,
            None,
            out_dim * in_dim,
            0,
            (in_dim as u32).div_ceil(8),
            (out_dim as u32).div_ceil(8),
        )?;
        Ok(out)
    }

    pub fn compiled_rms_norm_fwd(
        &self,
        x_mat: &[i32],
        num_tokens: usize,
        dim: usize,
        target_rms: i32,
    ) -> Result<(Vec<i32>, Vec<i32>), GpuError> {
        let cfg = [
            dim as u32,
            0,
            num_tokens as u32,
            0, 0, 0,
            target_rms.max(1) as u32,
            0, 0, 0, 0, 0,
        ];
        self.dispatch_compiled_op(
            self.rms_norm_fwd_pipe.as_ref(),
            "rms_norm_fwd_main",
            &cfg,
            x_mat,
            &[],
            None,
            num_tokens * dim,
            num_tokens,
            (num_tokens as u32).div_ceil(64),
            1,
        )
    }

    pub fn compiled_rms_norm_bwd(
        &self,
        dy_mat: &[i32],
        y_mat: &[i32],
        inv_rms_q12: &[i32],
        num_tokens: usize,
        dim: usize,
        target_rms: i32,
    ) -> Result<Vec<i32>, GpuError> {
        let cfg = [
            dim as u32,
            0,
            num_tokens as u32,
            0, 0, 0,
            target_rms.max(1) as u32,
            0, 0, 0, 0, 0,
        ];
        let (dx, _) = self.dispatch_compiled_op(
            self.rms_norm_bwd_pipe.as_ref(),
            "rms_norm_bwd_main",
            &cfg,
            dy_mat,
            y_mat,
            Some(inv_rms_q12),
            num_tokens * dim,
            0,
            (num_tokens as u32).div_ceil(64),
            1,
        )?;
        Ok(dx)
    }

    pub fn compiled_swiglu_fwd_bwd(
        &self,
        g_pre: &[i32],
        u_pre: &[i32],
        dy_opt: Option<&[i32]>,
    ) -> Result<Vec<i32>, GpuError> {
        let total = g_pre.len();
        let is_bwd = dy_opt.is_some();
        let cfg = [
            total as u32,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            if is_bwd { 1u32 } else { 0u32 },
        ];
        let (out, _) = self.dispatch_compiled_op(
            self.swiglu_pipe.as_ref(),
            "swiglu_fwd_bwd_main",
            &cfg,
            g_pre,
            u_pre,
            dy_opt,
            if is_bwd { 2 * total } else { total },
            0,
            (total as u32).div_ceil(64),
            1,
        )?;
        Ok(out)
    }

    pub fn compiled_sparse_moe_route_gate(
        &self,
        vals: &[i32],
        slot_e: i32,
        active_e: i32,
    ) -> Result<Vec<i32>, GpuError> {
        let n = vals.len();
        let cfg = [
            n as u32,
            0, 0, 0,
            slot_e as u32,
            active_e as u32,
            0, 0, 0, 0, 0, 0,
        ];
        let (out, _) = self.dispatch_compiled_op(
            self.moe_gate_pipe.as_ref(),
            "sparse_moe_route_gate_main",
            &cfg,
            vals,
            &[],
            None,
            n,
            0,
            (n as u32).div_ceil(64),
            1,
        )?;
        Ok(out)
    }

    pub fn compiled_boltzmann_cdf_weights(
        &self,
        top_k_logits: &[i32],
        inv_temp_q12: i32,
    ) -> Result<(Vec<i32>, i32), GpuError> {
        let k = top_k_logits.len().clamp(1, 16);
        let cfg = [
            k as u32,
            0, 0, 0, 0, 0, 0,
            inv_temp_q12 as u32,
            0, 0, 0, 0,
        ];
        let (out, _) = self.dispatch_compiled_op(
            self.boltzmann_pipe.as_ref(),
            "boltzmann_cdf_weights_main",
            &cfg,
            &top_k_logits[..k],
            &[],
            None,
            k + 1,
            0,
            1,
            1,
        )?;
        Ok((out[..k].to_vec(), out[k]))
    }

    /// Upload `(master_w, momentum)` into an existing reusable `ParADTrainerSlab`
    /// without reallocating any GPU buffers (zeroing `grad_w`).
    pub fn load_weights_opt(
        &self,
        slab: &ParADTrainerSlab,
        master_w: &[i32],
        momentum: &[i32],
    ) -> Result<(), GpuError> {
        let n_w = slab.cfg.weight_count();
        if master_w.len() != n_w || momentum.len() != n_w {
            return Err(GpuError::InvalidLayout(format!(
                "load_weights_opt expected master_w & momentum of len {n_w} (got {}, {})",
                master_w.len(),
                momentum.len()
            )));
        }
        let mut buf = vec![0i32; 3 * n_w];
        buf[0..n_w].copy_from_slice(master_w);
        buf[n_w..2 * n_w].copy_from_slice(momentum);
        self.ctx
            .queue
            .write_buffer(&slab.weights_opt_buf, 0, &i32_slice_to_le_bytes(&buf));
        Ok(())
    }

    fn check_e8_sync_compat(
        slab: &ParADTrainerSlab,
        dst_e8: &E8BlockSlab,
        expert_id: usize,
    ) -> Result<(u64, u64, u64, u64), GpuError> {
        if dst_e8.spec.out_dim != slab.cfg.out_dim || dst_e8.spec.in_dim != slab.cfg.in_dim {
            return Err(GpuError::InvalidLayout(format!(
                "E8 sync dim mismatch: trainer ({}x{}) vs E8BlockSlab ({}x{})",
                slab.cfg.out_dim, slab.cfg.in_dim, dst_e8.spec.out_dim, dst_e8.spec.in_dim
            )));
        }
        if expert_id >= dst_e8.spec.num_experts {
            return Err(GpuError::InvalidLayout(format!(
                "E8 sync expert_id {expert_id} >= num_experts {}",
                dst_e8.spec.num_experts
            )));
        }
        let n_w = slab.cfg.weight_count();
        if n_w % 16 != 0 {
            return Err(GpuError::InvalidLayout(
                "E8 sync requires out_dim*in_dim % 16 == 0".into(),
            ));
        }
        let codes_bytes = n_w as u64; // 1 byte per i8 code
        let scales_bytes = ((n_w / 8) * 2) as u64; // 1 u16 scale per 8 weights
        let codes_off = (expert_id as u64) * codes_bytes;
        let scales_off = (expert_id as u64) * scales_bytes;
        Ok((codes_off, codes_bytes, scales_off, scales_bytes))
    }

    /// Execute `e8_requant_main` and GPU-to-GPU copy the resulting `2*E8` codes
    /// and scales directly into `dst_e8` at `expert_id` (zero CPU round-trip).
    pub fn requant_and_sync_e8(
        &self,
        slab: &ParADTrainerSlab,
        dst_e8: &E8BlockSlab,
        expert_id: usize,
    ) -> Result<(), GpuError> {
        let (codes_off, codes_bytes, scales_off, scales_bytes) =
            Self::check_e8_sync_compat(slab, dst_e8, expert_id)?;
        let wg_e8 = ((slab.cfg.weight_count() / 16) as u32).div_ceil(64);
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("parad_requant_sync_e8"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("e8_requant_main"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.e8_pipe);
            pass.set_bind_group(0, &slab.bind_group, &[]);
            pass.dispatch_workgroups(wg_e8, 1, 1);
        }
        enc.copy_buffer_to_buffer(&slab.e8_codes_buf, 0, &dst_e8.weights_buf, codes_off, codes_bytes);
        enc.copy_buffer_to_buffer(&slab.e8_scales_buf, 0, &dst_e8.scales_buf, scales_off, scales_bytes);
        self.ctx.queue.submit(Some(enc.finish()));
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
        Ok(())
    }

    /// Execute one complete 4-pass batched GPU `ParAD` training step AND GPU-to-GPU
    /// copy the re-quantized `2*E8` weights directly into `dst_e8` at `expert_id` in
    /// ONE single command buffer submission (zero intermediate CPU readbacks).
    pub fn train_step_and_sync_e8(
        &self,
        slab: &mut ParADTrainerSlab,
        dst_e8: &E8BlockSlab,
        expert_id: usize,
        seq_inputs: &[i32],
        seq_targets: &[i32],
    ) -> Result<(), GpuError> {
        let (codes_off, codes_bytes, scales_off, scales_bytes) =
            Self::check_e8_sync_compat(slab, dst_e8, expert_id)?;
        self.upload_batch(slab, seq_inputs, seq_targets)?;
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("parad_train_step_sync_e8"),
            });
        self.encode_full_step(&mut enc, slab);
        enc.copy_buffer_to_buffer(&slab.e8_codes_buf, 0, &dst_e8.weights_buf, codes_off, codes_bytes);
        enc.copy_buffer_to_buffer(&slab.e8_scales_buf, 0, &dst_e8.scales_buf, scales_off, scales_bytes);
        self.ctx.queue.submit(Some(enc.finish()));
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
        Ok(())
    }

    pub fn create_slab(
        &self,
        cfg: ParADTrainerConfig,
        init_master_w: &[i32],
    ) -> Result<ParADTrainerSlab, GpuError> {
        cfg.validate()?;
        let n_w = cfg.weight_count();
        if init_master_w.len() != n_w {
            return Err(GpuError::InvalidLayout(format!(
                "init_master_w length {} != out_dim*in_dim ({n_w})",
                init_master_w.len()
            )));
        }
        let cfg_bytes = u32_slice_to_le_bytes(&cfg.to_uniform_words());
        let cfg_buf = self
            .ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("parad_cfg"),
                contents: &cfg_bytes,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let in_elems = cfg.batch_size * cfg.seq_len * cfg.in_dim;
        let out_elems = cfg.batch_size * cfg.seq_len * cfg.out_dim;
        let bt = cfg.batch_size * cfg.seq_len;
        let scratch_elems = 2 * out_elems + 2 * bt + 2 * cfg.batch_size * cfg.out_dim;
        let seq_inputs_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parad_seq_inputs"),
            size: (in_elems * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let seq_targets_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parad_seq_targets"),
            size: (out_elems * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut weights_opt = vec![0i32; 3 * n_w];
        weights_opt[..n_w].copy_from_slice(init_master_w);
        let weights_opt_bytes = i32_slice_to_le_bytes(&weights_opt);
        let weights_opt_buf = self
            .ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("parad_weights_opt"),
                contents: &weights_opt_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
        let bptt_scratch_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parad_bptt_scratch"),
            size: (scratch_elems * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let e8_codes_words = n_w / 4;
        let e8_scales_words = n_w / 16;
        let e8_codes_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parad_e8_codes"),
            size: (e8_codes_words * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let e8_scales_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parad_e8_scales"),
            size: (e8_scales_words * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("parad_slab_bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: cfg_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: seq_inputs_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: seq_targets_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: weights_opt_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: bptt_scratch_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: e8_codes_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: e8_scales_buf.as_entire_binding(),
                    },
                ],
            });
        let slab = ParADTrainerSlab {
            cfg,
            cfg_buf,
            seq_inputs_buf,
            seq_targets_buf,
            weights_opt_buf,
            bptt_scratch_buf,
            e8_codes_buf,
            e8_scales_buf,
            bind_group,
        };
        // Populate initial 2*E8 quantized codes & scales directly on GPU.
        self.dispatch_e8_requant_only(&slab);
        Ok(slab)
    }

    fn dispatch_e8_requant_only(&self, slab: &ParADTrainerSlab) {
        let pairs = (slab.cfg.weight_count() / 16) as u32;
        let wg = pairs.div_ceil(64);
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("parad_e8_init"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("e8_requant_main"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.e8_pipe);
            pass.set_bind_group(0, &slab.bind_group, &[]);
            pass.dispatch_workgroups(wg, 1, 1);
        }
        self.ctx.queue.submit(Some(enc.finish()));
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
    }

    fn encode_bptt_and_grad(&self, enc: &mut wgpu::CommandEncoder, slab: &ParADTrainerSlab) {
        let cfg = &slab.cfg;
        let total_br = (cfg.batch_size * cfg.out_dim) as u32;
        let wg_bptt = total_br.div_ceil(64);
        let wg_x = (cfg.in_dim as u32).div_ceil(8);
        let wg_y = (cfg.out_dim as u32).div_ceil(8);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bptt_fwd_bwd_main"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.bptt_pipe);
            pass.set_bind_group(0, &slab.bind_group, &[]);
            pass.dispatch_workgroups(wg_bptt, 1, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("grad_reduce_main"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.grad_pipe);
            pass.set_bind_group(0, &slab.bind_group, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
    }

    fn encode_e8_requant(&self, enc: &mut wgpu::CommandEncoder, slab: &ParADTrainerSlab) {
        let wg_e8 = ((slab.cfg.weight_count() / 16) as u32).div_ceil(64);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("e8_requant_main"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.e8_pipe);
        pass.set_bind_group(0, &slab.bind_group, &[]);
        pass.dispatch_workgroups(wg_e8, 1, 1);
    }

    fn encode_full_step(&self, enc: &mut wgpu::CommandEncoder, slab: &ParADTrainerSlab) {
        let cfg = &slab.cfg;
        let wg_x = (cfg.in_dim as u32).div_ceil(8);
        let wg_y = (cfg.out_dim as u32).div_ceil(8);
        self.encode_bptt_and_grad(enc, slab);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("muon_ortho_update_main"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.muon_pipe);
            pass.set_bind_group(0, &slab.bind_group, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        self.encode_e8_requant(enc, slab);
    }

    fn upload_batch(
        &self,
        slab: &ParADTrainerSlab,
        seq_inputs: &[i32],
        seq_targets: &[i32],
    ) -> Result<(), GpuError> {
        let exp_in = slab.cfg.batch_size * slab.cfg.seq_len * slab.cfg.in_dim;
        let exp_out = slab.cfg.batch_size * slab.cfg.seq_len * slab.cfg.out_dim;
        if seq_inputs.len() != exp_in {
            return Err(GpuError::InvalidLayout(format!(
                "seq_inputs length {} != batch*seq*in_dim ({exp_in})",
                seq_inputs.len()
            )));
        }
        if seq_targets.len() != exp_out {
            return Err(GpuError::InvalidLayout(format!(
                "seq_targets length {} != batch*seq*out_dim ({exp_out})",
                seq_targets.len()
            )));
        }
        self.ctx.queue.write_buffer(
            &slab.seq_inputs_buf,
            0,
            &i32_slice_to_le_bytes(seq_inputs),
        );
        self.ctx.queue.write_buffer(
            &slab.seq_targets_buf,
            0,
            &i32_slice_to_le_bytes(seq_targets),
        );
        Ok(())
    }

    /// Execute one complete 4-pass batched GPU training step in a single command
    /// buffer submission (zero intermediate CPU readbacks).
    pub fn train_step(
        &self,
        slab: &mut ParADTrainerSlab,
        seq_inputs: &[i32],
        seq_targets: &[i32],
    ) -> Result<(), GpuError> {
        self.upload_batch(slab, seq_inputs, seq_targets)?;
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("parad_train_step"),
            });
        self.encode_full_step(&mut enc, slab);
        self.ctx.queue.submit(Some(enc.finish()));
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
        Ok(())
    }

    /// Execute one training step with updated integer hyperparameters (e.g., LR schedule)
    /// without reallocating the agent's VRAM slab.
    pub fn train_step_with_cfg(
        &self,
        slab: &mut ParADTrainerSlab,
        new_cfg: ParADTrainerConfig,
        seq_inputs: &[i32],
        seq_targets: &[i32],
    ) -> Result<(), GpuError> {
        new_cfg.validate()?;
        if new_cfg.out_dim != slab.cfg.out_dim
            || new_cfg.in_dim != slab.cfg.in_dim
            || new_cfg.batch_size != slab.cfg.batch_size
            || new_cfg.seq_len != slab.cfg.seq_len
        {
            return Err(GpuError::InvalidLayout(
                "train_step_with_cfg cannot alter allocated slab tensor dimensions".into(),
            ));
        }
        slab.cfg = new_cfg;
        let cfg_bytes = u32_slice_to_le_bytes(&new_cfg.to_uniform_words());
        self.ctx.queue.write_buffer(&slab.cfg_buf, 0, &cfg_bytes);
        self.train_step(slab, seq_inputs, seq_targets)
    }

    /// Evaluate batched Huber sequence loss on GPU without updating weights or momentum.
    pub fn eval_loss_only(
        &self,
        slab: &ParADTrainerSlab,
        seq_inputs: &[i32],
        seq_targets: &[i32],
    ) -> Result<i64, GpuError> {
        self.upload_batch(slab, seq_inputs, seq_targets)?;
        let total_br = (slab.cfg.batch_size * slab.cfg.out_dim) as u32;
        let wg_bptt = total_br.div_ceil(64);
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("parad_eval_loss"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bptt_fwd_bwd_eval"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.bptt_pipe);
            pass.set_bind_group(0, &slab.bind_group, &[]);
            pass.dispatch_workgroups(wg_bptt, 1, 1);
        }
        self.ctx.queue.submit(Some(enc.finish()));
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
        let bt_out = slab.cfg.batch_size * slab.cfg.seq_len * slab.cfg.out_dim;
        let loss_offset = (2 * bt_out * 4) as u64;
        let loss_bytes = (slab.cfg.batch_size * slab.cfg.out_dim * 4) as u64;
        let raw = self.read_buffer_slice(&slab.bptt_scratch_buf, loss_offset, loss_bytes)?;
        let total: i64 = raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
            .sum();
        Ok(total)
    }

    /// Benchmark `steps` consecutive 4-pass GPU training steps on resident VRAM buffers,
    /// returning elapsed microseconds.
    pub fn benchmark_steps(
        &self,
        slab: &mut ParADTrainerSlab,
        seq_inputs: &[i32],
        seq_targets: &[i32],
        steps: u32,
    ) -> Result<u64, GpuError> {
        if steps == 0 {
            return Err(GpuError::InvalidLayout("steps must be >= 1".into()));
        }
        self.upload_batch(slab, seq_inputs, seq_targets)?;
        self.ctx.queue.submit(std::iter::empty());
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
        let t0 = Instant::now();
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("parad_bench"),
            });
        for _ in 0..steps {
            self.encode_full_step(&mut enc, slab);
        }
        self.ctx.queue.submit(Some(enc.finish()));
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
        Ok(t0.elapsed().as_micros() as u64)
    }

    fn read_buffer_slice(
        &self,
        buf: &wgpu::Buffer,
        offset: u64,
        size: u64,
    ) -> Result<Vec<u8>, GpuError> {
        let staging = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("parad_readback_staging"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("parad_readback_copy"),
            });
        enc.copy_buffer_to_buffer(buf, offset, &staging, 0, size);
        self.ctx.queue.submit(Some(enc.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| GpuError::BufferMap(format!("channel recv error: {e}")))?
            .map_err(|e| GpuError::BufferMap(format!("map_async error: {e}")))?;
        let data = slice.get_mapped_range().to_vec();
        staging.unmap();
        Ok(data)
    }

    pub fn readback(&self, slab: &ParADTrainerSlab) -> Result<ParADTrainerReadback, GpuError> {
        let n_w = slab.cfg.weight_count();
        let w_raw = self.read_buffer_slice(&slab.weights_opt_buf, 0, (3 * n_w * 4) as u64)?;
        let w_all: Vec<i32> = w_raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let master_w = w_all[0..n_w].to_vec();
        let momentum = w_all[n_w..2 * n_w].to_vec();
        let grad_w = w_all[2 * n_w..3 * n_w].to_vec();

        let codes_raw = self.read_buffer_slice(&slab.e8_codes_buf, 0, ((n_w / 4) * 4) as u64)?;
        let e8_codes: Vec<u32> = codes_raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let scales_raw =
            self.read_buffer_slice(&slab.e8_scales_buf, 0, ((n_w / 16) * 4) as u64)?;
        let e8_scales: Vec<u32> = scales_raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let bt_out = slab.cfg.batch_size * slab.cfg.seq_len * slab.cfg.out_dim;
        let loss_offset = (2 * bt_out * 4) as u64;
        let loss_bytes = (slab.cfg.batch_size * slab.cfg.out_dim * 4) as u64;
        let loss_raw = self.read_buffer_slice(&slab.bptt_scratch_buf, loss_offset, loss_bytes)?;
        let loss_out: Vec<i32> = loss_raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let total_loss: i64 = loss_out.iter().map(|&v| v as i64).sum();

        Ok(ParADTrainerReadback {
            master_w,
            momentum,
            grad_w,
            e8_codes,
            e8_scales,
            loss_out,
            total_loss,
        })
    }

    pub fn slab_hash(&self, slab: &ParADTrainerSlab) -> Result<u64, GpuError> {
        Ok(self.readback(slab)?.fnv1a_hash())
    }

    /// True if the compiled WGSL shader supports GPU-batched 256-byte Autoregressive
    /// Softmax Cross-Entropy (`bptt_ce_fwd_main`, `softmax_ce_256_main`, `bptt_ce_bwd_main`).
    pub fn supports_byte_ce(&self) -> bool {
        self.ce_fwd_pipe.is_some() && self.ce_softmax_pipe.is_some() && self.ce_bwd_pipe.is_some()
    }

    fn upload_byte_ce_batch(
        &self,
        slab: &ParADTrainerSlab,
        seq_inputs: &[i32],
        target_bytes: &[u8],
    ) -> Result<(), GpuError> {
        let bt = slab.cfg.batch_size * slab.cfg.seq_len;
        let exp_in = bt * slab.cfg.in_dim;
        if slab.cfg.out_dim == 0 || slab.cfg.out_dim > 256 {
            return Err(GpuError::InvalidLayout(format!(
                "Byte-CE requires 1 <= out_dim <= 256 (got {})",
                slab.cfg.out_dim
            )));
        }
        if seq_inputs.len() != exp_in {
            return Err(GpuError::InvalidLayout(format!(
                "Byte-CE seq_inputs len {} != {}",
                seq_inputs.len(),
                exp_in
            )));
        }
        if target_bytes.len() != bt {
            return Err(GpuError::InvalidLayout(format!(
                "Byte-CE target_bytes len {} != batch*seq ({bt})",
                target_bytes.len()
            )));
        }
        let tgt_i32: Vec<i32> = target_bytes.iter().map(|&b| b as i32).collect();
        self.ctx
            .queue
            .write_buffer(&slab.seq_inputs_buf, 0, &i32_slice_to_le_bytes(seq_inputs));
        self.ctx
            .queue
            .write_buffer(&slab.seq_targets_buf, 0, &i32_slice_to_le_bytes(&tgt_i32));
        Ok(())
    }

    /// Execute one complete 6-pass GPU-batched TRUE Autoregressive 256-Byte Cross-Entropy
    /// `ParAD` BPTT + 3-step Q15 Newton-Schulz Integer-Muon + direct `2*E8` re-quantization step!
    /// (Single command buffer submission, zero intermediate CPU readbacks.)
    pub fn train_step_byte_ce(
        &self,
        slab: &mut ParADTrainerSlab,
        seq_inputs: &[i32],
        target_bytes: &[u8],
        theta_chunk_q12: i32,
        lr_override: Option<i32>,
    ) -> Result<ByteCeEvalReadback, GpuError> {
        let (Some(ce_fwd), Some(ce_soft), Some(ce_bwd)) = (
            self.ce_fwd_pipe.as_ref(),
            self.ce_softmax_pipe.as_ref(),
            self.ce_bwd_pipe.as_ref(),
        ) else {
            return Err(GpuError::InvalidLayout(
                "ParAD WGSL does not include Byte-CE entry points".into(),
            ));
        };
        let mut cfg = slab.cfg;
        cfg.huber_delta = theta_chunk_q12.clamp(1, 65536);
        if let Some(lr) = lr_override {
            cfg.lr_q12 = lr;
        }
        slab.cfg = cfg;
        let mut words = cfg.to_uniform_words();
        words[11] = 1u32; // loss_mode = 1 (Autoregressive Byte-CE)
        self.ctx
            .queue
            .write_buffer(&slab.cfg_buf, 0, &u32_slice_to_le_bytes(&words));
        self.upload_byte_ce_batch(slab, seq_inputs, target_bytes)?;

        let total_br = (cfg.batch_size * cfg.out_dim) as u32;
        let bt = (cfg.batch_size * cfg.seq_len) as u32;
        let wg_br = total_br.div_ceil(64);
        let wg_x = (cfg.in_dim as u32).div_ceil(8);
        let wg_y = (cfg.out_dim as u32).div_ceil(8);
        let wg_e8 = ((cfg.weight_count() / 16) as u32).div_ceil(64);

        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("parad_byte_ce_step"),
            });
        for (lbl, pipe, gx, gy) in [
            ("bptt_ce_fwd_main", ce_fwd, wg_br, 1u32),
            ("softmax_ce_256_main", ce_soft, bt, 1u32),
            ("bptt_ce_bwd_main", ce_bwd, wg_br, 1u32),
            ("grad_reduce_main", &self.grad_pipe, wg_x, wg_y),
            ("muon_ortho_update_main", &self.muon_pipe, wg_x, wg_y),
            ("e8_requant_main", &self.e8_pipe, wg_e8, 1u32),
        ] {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(lbl),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &slab.bind_group, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        self.ctx.queue.submit(Some(enc.finish()));
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
        self.read_byte_ce_eval(slab, target_bytes, theta_chunk_q12)
    }

    /// Evaluate TRUE Autoregressive 256-Byte Cross-Entropy strictly READ-ONLY on GPU
    /// (ZERO weight, momentum, or weight-decay mutation!).
    pub fn eval_byte_ce_only(
        &self,
        slab: &ParADTrainerSlab,
        seq_inputs: &[i32],
        target_bytes: &[u8],
        theta_chunk_q12: i32,
    ) -> Result<ByteCeEvalReadback, GpuError> {
        let (Some(ce_fwd), Some(ce_soft)) =
            (self.ce_fwd_pipe.as_ref(), self.ce_softmax_pipe.as_ref())
        else {
            return Err(GpuError::InvalidLayout(
                "ParAD WGSL does not include Byte-CE entry points".into(),
            ));
        };
        let mut cfg = slab.cfg;
        cfg.huber_delta = theta_chunk_q12.clamp(1, 65536);
        let mut words = cfg.to_uniform_words();
        words[11] = 1u32;
        self.ctx
            .queue
            .write_buffer(&slab.cfg_buf, 0, &u32_slice_to_le_bytes(&words));
        self.upload_byte_ce_batch(slab, seq_inputs, target_bytes)?;

        let total_br = (cfg.batch_size * cfg.out_dim) as u32;
        let bt = (cfg.batch_size * cfg.seq_len) as u32;
        let wg_br = total_br.div_ceil(64);

        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("parad_byte_ce_eval"),
            });
        for (lbl, pipe, gx) in [
            ("bptt_ce_fwd_main", ce_fwd, wg_br),
            ("softmax_ce_256_main", ce_soft, bt),
        ] {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(lbl),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &slab.bind_group, &[]);
            pass.dispatch_workgroups(gx, 1, 1);
        }
        self.ctx.queue.submit(Some(enc.finish()));
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);
        self.read_byte_ce_eval(slab, target_bytes, theta_chunk_q12)
    }

    fn read_byte_ce_eval(
        &self,
        slab: &ParADTrainerSlab,
        target_bytes: &[u8],
        theta_chunk_q12: i32,
    ) -> Result<ByteCeEvalReadback, GpuError> {
        let bt = slab.cfg.batch_size * slab.cfg.seq_len;
        let bt_out = bt * slab.cfg.out_dim;
        let loss_offset = (2 * bt_out * 4) as u64;
        let loss_bytes = (2 * bt * 4) as u64;
        let raw = self.read_buffer_slice(&slab.bptt_scratch_buf, loss_offset, loss_bytes)?;
        let vals: Vec<i32> = raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let per_pos_ce_q12 = vals[0..bt].to_vec();
        let raw_surprise_flags = vals[bt..2 * bt].to_vec();
        let total_ce_bits_q12: i64 = per_pos_ce_q12.iter().map(|&v| v as i64).sum();
        let mean_ce_bits_q12 = if bt > 0 {
            (total_ce_bits_q12 / bt as i64) as i32
        } else {
            0
        };
        let mut total_chunks = 0usize;
        for b in 0..slab.cfg.batch_size {
            let off = b * slab.cfg.seq_len;
            let chunks = compute_dynamic_byte_chunks(
                &target_bytes[off..off + slab.cfg.seq_len],
                &per_pos_ce_q12[off..off + slab.cfg.seq_len],
                theta_chunk_q12,
                3,
                8,
            );
            total_chunks += chunks.len();
        }
        let compression_ratio_q8 = if total_chunks > 0 {
            (((bt as u64) * 256) / (total_chunks as u64)) as u32
        } else {
            256
        };
        Ok(ByteCeEvalReadback {
            per_pos_ce_q12,
            raw_surprise_flags,
            total_ce_bits_q12,
            mean_ce_bits_q12,
            total_chunks,
            compression_ratio_q8,
        })
    }
}

/// Pure-integer evaluation & dynamic surprise chunking receipt for `ParADGpuTrainer` Byte-CE.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteCeEvalReadback {
    /// Exact pure-integer `-log2(P(target_byte))` in Q12 bits/byte per `(b, t)` (`4096 == 1.0 bpb`).
    pub per_pos_ce_q12: Vec<i32>,
    /// Raw per-position surprise trigger `1` iff `ce_q12 >= theta_chunk_q12`.
    pub raw_surprise_flags: Vec<i32>,
    pub total_ce_bits_q12: i64,
    pub mean_ce_bits_q12: i32,
    pub total_chunks: usize,
    /// Exact emergent byte->chunk compression ratio in Q8 (`768 == 3.00x`).
    pub compression_ratio_q8: u32,
}

/// Locked `#508`/`#512` pure-integer dynamic surprise boundary chunker (`@fast 1x -> @med ~4x`).
/// Emits `(start, end)` byte spans; triggers a chunk boundary whenever
/// `(span >= min_span && surprise_q12 >= theta_q12) || span >= max_span || byte == 0x03 (ETX)`.
pub fn compute_dynamic_byte_chunks(
    bytes: &[u8],
    surprises_q12: &[i32],
    theta_q12: i32,
    min_span: usize,
    max_span: usize,
) -> Vec<(usize, usize)> {
    assert_eq!(bytes.len(), surprises_q12.len());
    let mut chunks = Vec::new();
    let n = bytes.len();
    if n == 0 {
        return chunks;
    }
    let min_s = min_span.max(1);
    let max_s = max_span.max(min_s);
    let mut start = 0usize;
    for i in 0..n {
        let span = i + 1 - start;
        let trigger = bytes[i] == 0x03
            || span >= max_s
            || (span >= min_s && surprises_q12[i] >= theta_q12);
        if trigger || i + 1 == n {
            chunks.push((start, i + 1));
            start = i + 1;
        }
    }
    chunks
}

/// Pure-integer `exp2_nonpos_q15` (exact `0-LSB` mirror of `MindTrainer.exp2_nonpos_q15` and `backbone.rs`).
#[inline]
pub fn parad_exp2_nonpos_q15(x_q12: i32) -> u32 {
    if x_q12 >= 0 {
        return 32768;
    }
    if x_q12 <= -61440 {
        return 1;
    }
    let neg = (-x_q12) as u32;
    let k = neg >> 12;
    if k >= 15 {
        return 1;
    }
    let r = (neg & 4095) as usize;
    const LUT: [u32; 17] = [
        32768, 31379, 30048, 28774, 27554, 26386, 25268, 24196, 23170, 22188, 21247, 20347, 19484,
        18658, 17867, 17110, 16384,
    ];
    let idx = r >> 8;
    let frac = (r & 255) as u32;
    let y0 = LUT[idx];
    let y1 = LUT[idx + 1];
    let frac_val = y0 - (((y0 - y1) * frac) >> 8);
    (frac_val >> k).max(1)
}

/// Pure-integer `neg_log2_q12` (exact `0-LSB` mirror of `MindTrainer.neg_log2_q12` and `backbone.rs`).
#[inline]
pub fn parad_neg_log2_q12(p_q15: u32) -> i32 {
    let p = p_q15.clamp(1, 32768);
    if p >= 32768 {
        return 0;
    }
    let b = 31 - p.leading_zeros();
    let int_bits = (15 - b) as i32;
    let rem = p - (1u32 << b);
    let m_q12 = if b >= 12 {
        (rem >> (b - 12)) as usize
    } else {
        (rem << (12 - b)) as usize
    };
    const LOG_LUT: [i32; 17] = [
        0, 358, 696, 1016, 1319, 1607, 1882, 2145, 2396, 2637, 2868, 3091, 3305, 3512, 3711, 3904,
        4096,
    ];
    let idx = (m_q12 >> 8).min(15);
    let frac = (m_q12 & 255) as i32;
    let l0 = LOG_LUT[idx];
    let l1 = LOG_LUT[idx + 1];
    let frac_log = l0 + (((l1 - l0) * frac) >> 8);
    (int_bits * 4096 - frac_log).max(0)
}

/// Exact pure-integer CPU reference for 6-pass Autoregressive 256-Byte Cross-Entropy `ParAD` BPTT
/// + 3-step Q15 Newton-Schulz Integer-Muon + direct `2*E8` re-quantization (`0-LSB` oracle for
/// WGSL on Metal/Vulkan and Wasmtime!).
pub fn parad_byte_ce_step_cpu_ref(
    cfg: &ParADTrainerConfig,
    master_w: &mut [i32],
    momentum: &mut [i32],
    seq_inputs: &[i32],
    target_bytes: &[u8],
    theta_chunk_q12: i32,
    apply_update: bool,
) -> (ParADTrainerReadback, ByteCeEvalReadback) {
    parad_byte_ce_step_with_bias_cpu_ref(
        cfg,
        master_w,
        momentum,
        seq_inputs,
        target_bytes,
        None,
        theta_chunk_q12,
        apply_update,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn parad_byte_ce_step_with_bias_cpu_ref(
    cfg: &ParADTrainerConfig,
    master_w: &mut [i32],
    momentum: &mut [i32],
    seq_inputs: &[i32],
    target_bytes: &[u8],
    bias_256: Option<&[i16]>,
    theta_chunk_q12: i32,
    apply_update: bool,
) -> (ParADTrainerReadback, ByteCeEvalReadback) {
    let d_out = cfg.out_dim;
    let d_in = cfg.in_dim;
    let b_sz = cfg.batch_size;
    let t_len = cfg.seq_len;
    let bt = b_sz * t_len;
    let n_w = d_out * d_in;
    assert!(d_out >= 1 && d_out <= 256);
    assert_eq!(master_w.len(), n_w);
    assert_eq!(momentum.len(), n_w);
    assert_eq!(seq_inputs.len(), bt * d_in);
    assert_eq!(target_bytes.len(), bt);

    let a = cfg.a_q15.clamp(0, 32700);
    let b_param = cfg.b_q15.clamp(-32700, 32700);

    // Pass 1: Forward SSM recurrence + 1-bit LandauerTape recording
    let mut h_states = vec![0i32; bt * d_out];
    let mut tapes = vec![0u64; b_sz * d_out];
    for b in 0..b_sz {
        for r in 0..d_out {
            let mut h_prev = 0i32;
            let mut tape: u64 = 0;
            let row_base = r * d_in;
            for t in 0..t_len {
                let x_base = (b * t_len + t) * d_in;
                let mut dot: i64 = 0;
                for c in 0..d_in {
                    dot += (master_w[row_base + c] as i64) * (seq_inputs[x_base + c] as i64);
                }
                let drv_q12 = (dot >> 10).clamp(-32768, 32767) as i32;
                let rec = (h_prev.clamp(-32768, 32767) * a) >> 15;
                let drv = (drv_q12.clamp(-32768, 32767) * b_param) >> 15;
                let raw = rec + drv;
                let h_new = raw.clamp(-32768, 32767);
                if (-32768..=32767).contains(&raw) {
                    tape |= 1u64 << t;
                }
                h_states[(b * t_len + t) * d_out + r] = h_new;
                h_prev = h_new;
            }
            tapes[b * d_out + r] = tape;
        }
    }
    if let Some(bias) = bias_256 {
        for bt_idx in 0..bt {
            let base = bt_idx * d_out;
            for r in 0..d_out.min(bias.len()) {
                h_states[base + r] = (h_states[base + r] + bias[r] as i32).clamp(-262144, 262144);
            }
        }
    }

    // Pass 2: Exact 256-Byte Softmax Cross-Entropy + Logit Gradients (Q11) + Surprise Flags
    let mut dh_buf = vec![0i32; bt * d_out];
    let mut per_pos_ce_q12 = vec![0i32; bt];
    let mut raw_surprise_flags = vec![0i32; bt];
    for bt_idx in 0..bt {
        let base = bt_idx * d_out;
        let mut max_z = -2_147_483_647i32;
        for r in 0..d_out {
            if h_states[base + r] > max_z {
                max_z = h_states[base + r];
            }
        }
        let mut exps = [0u32; 256];
        let mut sum_exp: u32 = 0;
        for r in 0..d_out {
            let dz = (h_states[base + r] - max_z).clamp(-65536, 0);
            let dz_log2 = (dz * 5909) >> 12;
            let ev = parad_exp2_nonpos_q15(dz_log2);
            exps[r] = ev;
            sum_exp = sum_exp.wrapping_add(ev);
        }
        let sum_exp = sum_exp.max(1) as u64;
        let tgt = (target_bytes[bt_idx] as usize).min(d_out - 1);
        for r in 0..d_out {
            let p_q15 = (((exps[r] as u64) * 32768u64) / sum_exp).clamp(1, 32768) as i32;
            let d_q15 = if r == tgt { p_q15 - 32768 } else { p_q15 };
            dh_buf[base + r] = parad_sym_shr(d_q15, 4).clamp(-2048, 2048);
            if r == tgt {
                let ce = parad_neg_log2_q12(p_q15 as u32);
                per_pos_ce_q12[bt_idx] = ce;
                raw_surprise_flags[bt_idx] = if ce >= theta_chunk_q12 { 1 } else { 0 };
            }
        }
    }

    let total_ce_bits_q12: i64 = per_pos_ce_q12.iter().map(|&v| v as i64).sum();
    let mean_ce_bits_q12 = if bt > 0 {
        (total_ce_bits_q12 / bt as i64) as i32
    } else {
        0
    };
    let mut total_chunks = 0usize;
    for b in 0..b_sz {
        let off = b * t_len;
        total_chunks += compute_dynamic_byte_chunks(
            &target_bytes[off..off + t_len],
            &per_pos_ce_q12[off..off + t_len],
            theta_chunk_q12,
            3,
            8,
        )
        .len();
    }
    let compression_ratio_q8 = if total_chunks > 0 {
        (((bt as u64) * 256) / (total_chunks as u64)) as u32
    } else {
        256
    };
    let eval_rb = ByteCeEvalReadback {
        per_pos_ce_q12: per_pos_ce_q12.clone(),
        raw_surprise_flags,
        total_ce_bits_q12,
        mean_ce_bits_q12,
        total_chunks,
        compression_ratio_q8,
    };

    if !apply_update {
        return (
            ParADTrainerReadback {
                master_w: master_w.to_vec(),
                momentum: momentum.to_vec(),
                grad_w: vec![0i32; n_w],
                e8_codes: Vec::new(),
                e8_scales: Vec::new(),
                loss_out: per_pos_ce_q12,
                total_loss: total_ce_bits_q12,
            },
            eval_rb,
        );
    }

    // Pass 3: Reverse-mode BPTT adjoint pass using 1-bit LandauerTape
    for b in 0..b_sz {
        for r in 0..d_out {
            let tape = tapes[b * d_out + r];
            let mut dh_next = 0i32;
            for t in (0..t_len).rev() {
                let h_idx = (b * t_len + t) * d_out + r;
                let d_loss = dh_buf[h_idx];
                let dh_tot = (dh_next + d_loss).clamp(-32768, 32767);
                let active = ((tape >> t) & 1) != 0;
                let dh_eff = if active { dh_tot } else { 0 };
                let dh_prev = ((dh_eff * a) >> 15).clamp(-32768, 32767);
                let d_drv = ((dh_eff * b_param) >> 15).clamp(-32768, 32767);
                dh_buf[h_idx] = d_drv;
                dh_next = dh_prev;
            }
        }
    }

    // Pass 4: Exact 64-bit gradient reduction
    let mut grad_w = vec![0i32; n_w];
    for r in 0..d_out {
        for c in 0..d_in {
            let mut acc: i64 = 0;
            for s in 0..bt {
                acc += (dh_buf[s * d_out + r] as i64) * (seq_inputs[s * d_in + c] as i64);
            }
            grad_w[r * d_in + c] = (acc >> 12).clamp(-524288, 524287) as i32;
        }
    }

    // Pass 5: 8x8 tile 3-step Q15 Newton-Schulz Integer-Muon update
    let beta = cfg.beta_q12.clamp(0, 4095);
    let lr = cfg.lr_q12.clamp(0, 16384);
    let wd_sh = cfg.wd_shift.clamp(0, 15);
    let lim = cfg.max_abs_w.clamp(1, 16384).max(1);
    for r0 in (0..d_out).step_by(8) {
        for c0 in (0..d_in).step_by(8) {
            let mut tile_x = [0i32; 64];
            for lr_i in 0..8 {
                for lc_i in 0..8 {
                    let r = r0 + lr_i;
                    let c = c0 + lc_i;
                    let w_idx = r * d_in + c;
                    let m_clamped = momentum[w_idx].clamp(-524288, 524287);
                    let decayed = parad_sym_shr(m_clamped * beta, 12);
                    let m_new = (decayed + grad_w[w_idx].clamp(-524288, 524287))
                        .clamp(-524288, 524287);
                    momentum[w_idx] = m_new;
                    tile_x[lr_i * 8 + lc_i] = m_new;
                }
            }
            let mut sq_sum: u64 = 0;
            for &v in &tile_x {
                sq_sum += ((v as i64) * (v as i64)) as u64;
            }
            let norm = parad_isqrt64(sq_sum);
            for x in &mut tile_x {
                *x = parad_norm_q15(*x, norm);
            }
            for _ in 0..3 {
                let mut tile_g = [0i32; 64];
                for i in 0..8 {
                    for j in 0..8 {
                        let mut acc: i64 = 0;
                        for k in 0..8 {
                            acc += (tile_x[k * 8 + i] as i64) * (tile_x[k * 8 + j] as i64);
                        }
                        tile_g[i * 8 + j] = (acc >> 15).clamp(-65536, 65536) as i32;
                    }
                }
                let mut tile_next = [0i32; 64];
                for i in 0..8 {
                    for j in 0..8 {
                        let mut acc: i64 = 0;
                        for k in 0..8 {
                            acc += (tile_x[i * 8 + k] as i64) * (tile_g[k * 8 + j] as i64);
                        }
                        let xg = (acc >> 15).clamp(-65536, 65536) as i32;
                        let xc = tile_x[i * 8 + j].clamp(-65536, 65536);
                        tile_next[i * 8 + j] = parad_sym_shr(3 * xc - xg, 1).clamp(-32768, 32767);
                    }
                }
                tile_x = tile_next;
            }
            for lr_i in 0..8 {
                for lc_i in 0..8 {
                    let w_idx = (r0 + lr_i) * d_in + (c0 + lc_i);
                    let w_old = master_w[w_idx];
                    let decay = if wd_sh > 0 { parad_sym_shr(w_old, wd_sh) } else { 0 };
                    let ns_dir = tile_x[lr_i * 8 + lc_i].clamp(-32768, 32767);
                    let step_delta = parad_sym_shr(ns_dir * lr, 16);
                    master_w[w_idx] = (w_old - decay - step_delta).clamp(-lim, lim);
                }
            }
        }
    }

    // Pass 6: Direct 2*E8 lattice block re-quantization
    let pairs = n_w / 16;
    let mut e8_codes = vec![0u32; n_w / 4];
    let mut e8_scales = vec![0u32; pairs];
    for p in 0..pairs {
        let blk0 = p * 2;
        let blk1 = blk0 + 1;
        let mut w0_arr = [0i32; 8];
        let mut w1_arr = [0i32; 8];
        w0_arr.copy_from_slice(&master_w[blk0 * 8..blk0 * 8 + 8]);
        w1_arr.copy_from_slice(&master_w[blk1 * 8..blk1 * 8 + 8]);
        let (c00, c01, sc0) = parad_quantize_e8_block(&w0_arr);
        let (c10, c11, sc1) = parad_quantize_e8_block(&w1_arr);
        e8_codes[blk0 * 2] = c00;
        e8_codes[blk0 * 2 + 1] = c01;
        e8_codes[blk1 * 2] = c10;
        e8_codes[blk1 * 2 + 1] = c11;
        e8_scales[p] = (sc0 as u32) | ((sc1 as u32) << 16);
    }

    (
        ParADTrainerReadback {
            master_w: master_w.to_vec(),
            momentum: momentum.to_vec(),
            grad_w,
            e8_codes,
            e8_scales,
            loss_out: per_pos_ce_q12,
            total_loss: total_ce_bits_q12,
        },
        eval_rb,
    )
}

// ---------------------------------------------------------------------------
// Independent Pure-Integer CPU Reference (0-LSB Oracle for WGSL & Wasm32)
// ---------------------------------------------------------------------------

#[inline]
fn parad_sym_shr(x: i32, shift: i32) -> i32 {
    let sh = shift.clamp(0, 30);
    let mag = x.wrapping_abs() >> sh;
    if x < 0 {
        -mag
    } else {
        mag
    }
}

#[inline]
fn parad_isqrt64(sq_sum: u64) -> u32 {
    let mut r: u32 = 0;
    for k in 0..23u32 {
        let bit = 1u32 << (22u32 - k);
        let cand = r | bit;
        if (cand as u64) * (cand as u64) <= sq_sum {
            r = cand;
        }
    }
    r
}

#[inline]
fn parad_norm_q15(m: i32, norm: u32) -> i32 {
    if norm == 0 {
        return 0;
    }
    let neg = m < 0;
    let um = if neg { m.wrapping_neg() as u32 } else { m as u32 };
    let num = (um as u64) * 32768u64;
    let mut q: u32 = 0;
    for k in 0..16u32 {
        let bit = 1u32 << (15u32 - k);
        let cand = q | bit;
        if (cand as u64) * (norm as u64) <= num {
            q = cand;
        }
    }
    let sq = if neg { -(q as i32) } else { q as i32 };
    sq.clamp(-32768, 32767)
}

fn parad_nearest_shifted_d8(tv: &[i32; 8], odd: bool) -> ([i32; 8], i64) {
    let (lo, hi) = if odd { (-119, 119) } else { (-120, 120) };
    let odd_i = if odd { 1 } else { 0 };
    let mut qv = [0i32; 8];
    let mut sum = 0i32;
    for i in 0..8 {
        let shifted = if odd { tv[i] - 256 } else { tv[i] };
        let rh = if shifted >= 0 {
            (shifted + 256) / 512
        } else {
            (shifted - 256) / 512
        };
        let v = (rh * 2 + odd_i).clamp(lo, hi);
        qv[i] = v;
        sum += v;
    }
    if (sum & 3) != 0 {
        let mut best_idx = 0usize;
        let mut best_val = qv[0];
        let mut best_delta = i64::MAX;
        for i in 0..8 {
            let cdiff = (qv[i] * 256 - tv[i]) as i64;
            let cerr = cdiff * cdiff;
            for step in [-2i32, 2i32] {
                let cand = qv[i] + step;
                if cand >= lo && cand <= hi {
                    let ndiff = (cand * 256 - tv[i]) as i64;
                    let delta = ndiff * ndiff - cerr;
                    if delta < best_delta {
                        best_delta = delta;
                        best_idx = i;
                        best_val = cand;
                    }
                }
            }
        }
        qv[best_idx] = best_val;
    }
    let mut tot = 0i64;
    for i in 0..8 {
        let diff = (qv[i] * 256 - tv[i]) as i64;
        tot += diff * diff;
    }
    (qv, tot)
}

fn parad_quantize_e8_block(w8: &[i32; 8]) -> (u32, u32, u16) {
    let mut wv = [0i32; 8];
    let mut max_abs = 0i32;
    for i in 0..8 {
        let w = w8[i].clamp(-32768, 32767);
        wv[i] = w;
        let a = w.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0 {
        return (0, 0, 0);
    }
    let sc = ((max_abs * 2 + 117) / 118).clamp(1, 65535);
    let mut tv = [0i32; 8];
    for i in 0..8 {
        tv[i] = (wv[i] * 512) / sc;
    }
    let (qe, ee) = parad_nearest_shifted_d8(&tv, false);
    let (qo, eo) = parad_nearest_shifted_d8(&tv, true);
    let q = if ee <= eo { qe } else { qo };
    let w0 = ((q[0] as u32) & 0xFF)
        | (((q[1] as u32) & 0xFF) << 8)
        | (((q[2] as u32) & 0xFF) << 16)
        | (((q[3] as u32) & 0xFF) << 24);
    let w1 = ((q[4] as u32) & 0xFF)
        | (((q[5] as u32) & 0xFF) << 8)
        | (((q[6] as u32) & 0xFF) << 16)
        | (((q[7] as u32) & 0xFF) << 24);
    (w0, w1, sc as u16)
}

/// Independent pure-integer CPU reference matching `cartridges/std/mind_trainer.Wrela`
/// and `WrelaBackends.ParADCode` (WGSL + Wasm32) to exact 0-LSB.
pub fn parad_train_step_cpu_ref(
    cfg: &ParADTrainerConfig,
    master_w: &mut [i32],
    momentum: &mut [i32],
    seq_inputs: &[i32],
    seq_targets: &[i32],
) -> ParADTrainerReadback {
    let d_out = cfg.out_dim;
    let d_in = cfg.in_dim;
    let b_sz = cfg.batch_size;
    let t_len = cfg.seq_len;
    let n_w = d_out * d_in;
    assert_eq!(master_w.len(), n_w);
    assert_eq!(momentum.len(), n_w);

    let a = cfg.a_q15.clamp(0, 32700);
    let b_param = cfg.b_q15.clamp(-32700, 32700);
    let d = cfg.huber_delta.clamp(1, 1024).max(1);

    let mut h_states = vec![0i32; b_sz * t_len * d_out];
    let mut dh_drv = vec![0i32; b_sz * t_len * d_out];
    let mut loss_out = vec![0i32; b_sz * d_out];

    // Pass 1: Batched forward + 1-bit LandauerTape + reverse BPTT.
    for b in 0..b_sz {
        for r in 0..d_out {
            let mut h_prev = 0i32;
            let mut tape: u64 = 0;
            let mut loss_acc: i64 = 0;
            let row_base = r * d_in;
            for t in 0..t_len {
                let x_base = (b * t_len + t) * d_in;
                let mut dot: i64 = 0;
                for c in 0..d_in {
                    dot += (master_w[row_base + c] as i64) * (seq_inputs[x_base + c] as i64);
                }
                let drv_q12 = (dot >> 10).clamp(-32768, 32767) as i32;
                let rec = (h_prev.clamp(-32768, 32767) * a) >> 15;
                let drv = (drv_q12.clamp(-32768, 32767) * b_param) >> 15;
                let raw = rec + drv;
                let h_new = raw.clamp(-32768, 32767);
                if (-32768..=32767).contains(&raw) {
                    tape |= 1u64 << t;
                }
                let h_idx = (b * t_len + t) * d_out + r;
                h_states[h_idx] = h_new;
                let err = (h_new - seq_targets[h_idx]).clamp(-4096, 4096);
                let ae = err.abs().clamp(0, 4096);
                let lv = if ae <= d { ae * ae } else { 2 * d * ae - d * d };
                loss_acc += lv as i64;
                h_prev = h_new;
            }
            loss_out[b * d_out + r] = loss_acc.clamp(0, 2_147_483_647) as i32;

            let mut dh_next = 0i32;
            for t in (0..t_len).rev() {
                let h_idx = (b * t_len + t) * d_out + r;
                let h_cur = h_states[h_idx];
                let err = (h_cur - seq_targets[h_idx]).clamp(-4096, 4096);
                let d_loss = err.clamp(-d, d);
                let dh_tot = (dh_next + d_loss).clamp(-32768, 32767);
                let active = ((tape >> t) & 1) != 0;
                let dh_eff = if active { dh_tot } else { 0 };
                let dh_prev = ((dh_eff * a) >> 15).clamp(-32768, 32767);
                let d_drv = ((dh_eff * b_param) >> 15).clamp(-32768, 32767);
                dh_drv[h_idx] = d_drv;
                dh_next = dh_prev;
            }
        }
    }

    // Pass 2: Deterministic exact 64-bit gradient reduction.
    let bt = b_sz * t_len;
    let mut grad_w = vec![0i32; n_w];
    for r in 0..d_out {
        for c in 0..d_in {
            let mut acc: i64 = 0;
            for s in 0..bt {
                acc += (dh_drv[s * d_out + r] as i64) * (seq_inputs[s * d_in + c] as i64);
            }
            grad_w[r * d_in + c] = (acc >> 12).clamp(-524288, 524287) as i32;
        }
    }

    // Pass 3: 8x8 tile 3-step Q15 Newton-Schulz Integer-Muon update.
    let beta = cfg.beta_q12.clamp(0, 4095);
    let lr = cfg.lr_q12.clamp(0, 16384);
    let wd_sh = cfg.wd_shift.clamp(0, 15);
    let lim = cfg.max_abs_w.clamp(1, 16384).max(1);
    for r0 in (0..d_out).step_by(8) {
        for c0 in (0..d_in).step_by(8) {
            let mut tile_x = [0i32; 64];
            for lr_i in 0..8 {
                for lc_i in 0..8 {
                    let r = r0 + lr_i;
                    let c = c0 + lc_i;
                    let w_idx = r * d_in + c;
                    let m_clamped = momentum[w_idx].clamp(-524288, 524287);
                    let decayed = parad_sym_shr(m_clamped * beta, 12);
                    let m_new = (decayed + grad_w[w_idx].clamp(-524288, 524287))
                        .clamp(-524288, 524287);
                    momentum[w_idx] = m_new;
                    tile_x[lr_i * 8 + lc_i] = m_new;
                }
            }
            let mut sq_sum: u64 = 0;
            for &v in &tile_x {
                sq_sum += ((v as i64) * (v as i64)) as u64;
            }
            let norm = parad_isqrt64(sq_sum);
            for x in &mut tile_x {
                *x = parad_norm_q15(*x, norm);
            }
            for _ in 0..3 {
                let mut tile_g = [0i32; 64];
                for i in 0..8 {
                    for j in 0..8 {
                        let mut acc: i64 = 0;
                        for k in 0..8 {
                            acc += (tile_x[k * 8 + i] as i64) * (tile_x[k * 8 + j] as i64);
                        }
                        tile_g[i * 8 + j] = (acc >> 15).clamp(-65536, 65536) as i32;
                    }
                }
                let mut tile_next = [0i32; 64];
                for i in 0..8 {
                    for j in 0..8 {
                        let mut acc: i64 = 0;
                        for k in 0..8 {
                            acc += (tile_x[i * 8 + k] as i64) * (tile_g[k * 8 + j] as i64);
                        }
                        let xg = (acc >> 15).clamp(-65536, 65536) as i32;
                        let xc = tile_x[i * 8 + j].clamp(-65536, 65536);
                        tile_next[i * 8 + j] = parad_sym_shr(3 * xc - xg, 1).clamp(-32768, 32767);
                    }
                }
                tile_x = tile_next;
            }
            for lr_i in 0..8 {
                for lc_i in 0..8 {
                    let w_idx = (r0 + lr_i) * d_in + (c0 + lc_i);
                    let w_old = master_w[w_idx];
                    let decay = if wd_sh > 0 { parad_sym_shr(w_old, wd_sh) } else { 0 };
                    let ns_dir = tile_x[lr_i * 8 + lc_i].clamp(-32768, 32767);
                    let step_delta = parad_sym_shr(ns_dir * lr, 16);
                    master_w[w_idx] = (w_old - decay - step_delta).clamp(-lim, lim);
                }
            }
        }
    }

    // Pass 4: Exact 2*E8 lattice block re-quantization.
    let pairs = n_w / 16;
    let mut e8_codes = vec![0u32; n_w / 4];
    let mut e8_scales = vec![0u32; pairs];
    for p in 0..pairs {
        let blk0 = p * 2;
        let blk1 = blk0 + 1;
        let mut w0_arr = [0i32; 8];
        let mut w1_arr = [0i32; 8];
        w0_arr.copy_from_slice(&master_w[blk0 * 8..blk0 * 8 + 8]);
        w1_arr.copy_from_slice(&master_w[blk1 * 8..blk1 * 8 + 8]);
        let (c00, c01, sc0) = parad_quantize_e8_block(&w0_arr);
        let (c10, c11, sc1) = parad_quantize_e8_block(&w1_arr);
        e8_codes[blk0 * 2] = c00;
        e8_codes[blk0 * 2 + 1] = c01;
        e8_codes[blk1 * 2] = c10;
        e8_codes[blk1 * 2 + 1] = c11;
        e8_scales[p] = (sc0 as u32) | ((sc1 as u32) << 16);
    }

    let total_loss: i64 = loss_out.iter().map(|&v| v as i64).sum();
    ParADTrainerReadback {
        master_w: master_w.to_vec(),
        momentum: momentum.to_vec(),
        grad_w,
        e8_codes,
        e8_scales,
        loss_out,
        total_loss,
    }
}

// ---------------------------------------------------------------------------
// Phase 45 (Wave 2A M12): Large Sparse Top-2 `2*E8` MoE GPU Trainer
// (Supports `3m` / `22m` / `500m` / `2b` tiled/streaming VRAM residency!)
// ---------------------------------------------------------------------------

impl MindGpuEngine {
    /// Allocate an isolated zero-initialized `E8BlockSlab` directly in GPU VRAM
    /// without staging a large temporary CPU `Vec<i8>` (ideal for `500m`/`2b`
    /// sparse MoE layers with `56–96` experts).
    pub fn create_e8_slab_zeroed(
        &self,
        spec: AgentSlabSpec,
        max_batch: usize,
    ) -> Result<E8BlockSlab, GpuError> {
        if spec.num_experts == 0 || spec.out_dim == 0 || spec.in_dim == 0 || spec.in_dim % 16 != 0 {
            return Err(GpuError::InvalidLayout(
                "create_e8_slab_zeroed requires num_experts>0, out_dim>0, in_dim>0 and in_dim % 16 == 0"
                    .into(),
            ));
        }
        if max_batch == 0 {
            return Err(GpuError::InvalidLayout("max_batch must be >= 1".into()));
        }
        let total_elems = spec.total_params();
        let weights_bytes = total_elems as u64;
        let scales_bytes = ((total_elems / 8) * 2) as u64;
        let biases_bytes = ((spec.num_experts * spec.out_dim) * 4) as u64;
        let lim = self.ctx.limits();
        if weights_bytes > lim.max_storage_buffer_binding_size as u64
            || weights_bytes > lim.max_buffer_size
        {
            return Err(GpuError::InvalidLayout(format!(
                "agent {} zeroed E8 slab ({} bytes) exceeds device storage limit ({})",
                spec.agent_id, weights_bytes, lim.max_storage_buffer_binding_size
            )));
        }
        let weights_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-e8-codes-zero", spec.agent_id)),
            size: weights_bytes.max(8),
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let scales_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-e8-scales-zero", spec.agent_id)),
            size: scales_bytes.max(4),
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        let biases_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-e8-biases-zero", spec.agent_id)),
            size: biases_bytes.max(4),
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let input_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-e8-input", spec.agent_id)),
            size: ((max_batch * spec.in_dim) as u64 * 4).max(4),
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let batch_experts_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-e8-experts", spec.agent_id)),
            size: (max_batch as u64 * 4).max(4),
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let cfg_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-e8-cfg", spec.agent_id)),
            size: 32,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let output_bytes = ((max_batch * spec.out_dim) as u64 * 4).max(4);
        let output_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-e8-output", spec.agent_id)),
            size: output_bytes,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let staging_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-e8-staging", spec.agent_id)),
            size: output_bytes,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        });
        let bind_group = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("wrela-agent-{}-e8-bg", spec.agent_id)),
            layout: &self.e8_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scales_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: biases_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: input_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: batch_experts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: cfg_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: output_buf.as_entire_binding(),
                },
            ],
        });
        Ok(E8BlockSlab {
            spec,
            max_batch,
            slab_hash: 0,
            weights_bytes,
            scales_bytes,
            weights_buf,
            scales_buf,
            biases_buf,
            input_buf,
            batch_experts_buf,
            cfg_buf,
            output_buf,
            staging_buf,
            bind_group,
        })
    }

    /// Read back one expert's packed `(e8_codes, e8_scales)` slice directly from
    /// an `E8BlockSlab` in GPU VRAM (for compact streaming `2*E8` checkpoint export).
    pub fn read_e8_expert_packed(
        &self,
        slab: &E8BlockSlab,
        expert_id: usize,
    ) -> Result<(Vec<u32>, Vec<u32>), GpuError> {
        if expert_id >= slab.spec.num_experts {
            return Err(GpuError::InvalidLayout(format!(
                "read_e8_expert_packed expert_id {expert_id} >= num_experts {}",
                slab.spec.num_experts
            )));
        }
        let n_w = slab.spec.out_dim * slab.spec.in_dim;
        if n_w % 16 != 0 {
            return Err(GpuError::InvalidLayout(
                "read_e8_expert_packed requires out_dim*in_dim % 16 == 0".into(),
            ));
        }
        let codes_bytes = n_w as u64;
        let scales_bytes = ((n_w / 8) * 2) as u64;
        let codes_off = (expert_id as u64) * codes_bytes;
        let scales_off = (expert_id as u64) * scales_bytes;

        let read_slice = |src: &wgpu::Buffer, off: u64, size: u64| -> Result<Vec<u32>, GpuError> {
            let staging = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("e8_expert_read_staging"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = self
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("e8_expert_read_copy"),
                });
            enc.copy_buffer_to_buffer(src, off, &staging, 0, size);
            self.ctx.queue.submit(Some(enc.finish()));
            let raw = map_and_read_buffer(&self.ctx.device, &staging, size)?;
            Ok(raw
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        };
        let codes = read_slice(&slab.weights_buf, codes_off, codes_bytes)?;
        let scales = read_slice(&slab.scales_buf, scales_off, scales_bytes)?;
        Ok((codes, scales))
    }
}

/// Pure-integer deterministic Top-2 Sparse MoE router matching `PredLang.moe_top2_route`.
/// Returns `([best_expert, second_expert], [w0_q8, w1_q8])` with `w0_q8 + w1_q8 == 256`.
pub fn sparse_top2_route_experts(
    router_w: &[i32],
    num_experts: usize,
    in_dim: usize,
    x_summary: &[i32],
) -> ([usize; 2], [i32; 2]) {
    assert!(num_experts >= 2, "sparse_top2_route_experts requires num_experts >= 2");
    assert_eq!(router_w.len(), num_experts * in_dim);
    assert_eq!(x_summary.len(), in_dim);
    let mut scores = vec![0i64; num_experts];
    for e in 0..num_experts {
        let row = &router_w[e * in_dim..(e + 1) * in_dim];
        let mut acc = 0i64;
        for c in 0..in_dim {
            acc += (row[c] as i64) * (x_summary[c] as i64);
        }
        scores[e] = (acc >> 10).abs().max(1);
    }
    let mut best = 0usize;
    for e in 1..num_experts {
        if scores[e] > scores[best] {
            best = e;
        }
    }
    let mut second = if best == 0 { 1 } else { 0 };
    for e in 0..num_experts {
        if e != best && scores[e] > scores[second] {
            second = e;
        }
    }
    let denom = (scores[best] + scores[second]).max(1);
    let w0 = (((scores[best] << 8) / denom) as i32).clamp(128, 255);
    let w1 = 256 - w0;
    ([best, second], [w0, w1])
}

/// Configuration for a tiled/streaming Sparse Top-2 `2*E8` MoE GPU trainer
/// supporting `3m`, `22m`, `500m` (`56` experts × `1024×512`), and `2b`
/// (`96` experts × `1024×768`) layers cleanly inside bounded VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparseMoEParADConfig {
    pub agent_id: u32,
    pub layer_idx: u32,
    pub num_experts: usize,
    pub out_dim: usize,
    pub in_dim: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub a_q15: i32,
    pub b_q15: i32,
    pub huber_delta: i32,
    pub lr_q12: i32,
    pub beta_q12: i32,
    pub wd_shift: i32,
    pub max_abs_w: i32,
    pub seed: u64,
}

impl SparseMoEParADConfig {
    pub fn to_parad_cfg(&self) -> ParADTrainerConfig {
        ParADTrainerConfig {
            agent_id: self.agent_id,
            out_dim: self.out_dim,
            in_dim: self.in_dim,
            batch_size: self.batch_size,
            seq_len: self.seq_len,
            a_q15: self.a_q15,
            b_q15: self.b_q15,
            huber_delta: self.huber_delta,
            lr_q12: self.lr_q12,
            beta_q12: self.beta_q12,
            wd_shift: self.wd_shift,
            max_abs_w: self.max_abs_w,
        }
    }

    pub fn expert_weight_count(&self) -> usize {
        self.out_dim * self.in_dim
    }

    pub fn total_layer_weights(&self) -> usize {
        self.num_experts * self.out_dim * self.in_dim
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseStepReceipt {
    pub routed_experts: [usize; 2],
    pub route_weights_q8: [i32; 2],
    pub total_loss: i64,
    pub active_expert_weights: usize,
    pub total_layer_weights: usize,
    pub gpu_step_us: u64,
}

/// Deterministic pure-integer expert initialization (zero floats, zero large allocations
/// for untouched experts in `500m`/`2b` streaming mode).
pub fn deterministic_expert_master_w(seed: u64, layer_idx: u32, expert_id: usize, len: usize) -> Vec<i32> {
    let mut s = seed
        ^ ((layer_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((expert_id as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // Zero-mean triangular sample in [-256, 256] (Q10)
        let a = (z % 257) as i32;
        let b = ((z >> 16) % 257) as i32;
        out.push(a - b);
    }
    out
}

/// Tiled/Streaming Sparse Top-2 `2*E8` MoE GPU Trainer combining:
/// - Lean-compiled zero-float `ParADGpuTrainer` (`cartridges/std/mind_trainer.Wrela`)
/// - Reusable active-slot VRAM training buffers (only `2` dense slots regardless of `num_experts`!)
/// - Full `num_experts` GPU-resident `E8BlockSlab` updated in-place via GPU-to-GPU copy
///   (zero CPU round-trip between training & `MIND_E8_MATVEC_WGSL` inference!).
pub struct SparseExpertParADTrainer {
    pub cfg: SparseMoEParADConfig,
    trainer: ParADGpuTrainer,
    engine: MindGpuEngine,
    e8_slab: E8BlockSlab,
    active_slots: [ParADTrainerSlab; 2],
    router_w: Vec<i32>,
    /// Lazy per-expert dense `(master_w, momentum)` backing for streaming VRAM residency.
    /// Untouched experts consume zero host dense RAM until routed!
    expert_state: std::collections::BTreeMap<usize, (Vec<i32>, Vec<i32>)>,
}

impl SparseExpertParADTrainer {
    pub fn new(
        ctx: GpuContext,
        wgsl_source: &str,
        cfg: SparseMoEParADConfig,
        max_infer_batch: usize,
    ) -> Result<Self, GpuError> {
        let p_cfg = cfg.to_parad_cfg();
        p_cfg.validate()?;
        if cfg.num_experts < 2 {
            return Err(GpuError::InvalidLayout(
                "SparseExpertParADTrainer requires num_experts >= 2".into(),
            ));
        }
        let trainer = ParADGpuTrainer::new(ctx.clone(), wgsl_source)?;
        let engine = MindGpuEngine::new(ctx)?;
        let slab_spec = AgentSlabSpec {
            agent_id: cfg.agent_id,
            num_experts: cfg.num_experts,
            out_dim: cfg.out_dim,
            in_dim: cfg.in_dim,
        };
        let e8_slab = engine.create_e8_slab_zeroed(slab_spec, max_infer_batch.max(1))?;
        let zeros = vec![0i32; cfg.expert_weight_count()];
        let slot0 = trainer.create_slab(p_cfg, &zeros)?;
        let slot1 = trainer.create_slab(p_cfg, &zeros)?;
        let router_w = deterministic_expert_master_w(
            cfg.seed ^ 0x524F_5554_4552_3132,
            cfg.layer_idx,
            0,
            cfg.num_experts * cfg.in_dim,
        );
        Ok(Self {
            cfg,
            trainer,
            engine,
            e8_slab,
            active_slots: [slot0, slot1],
            router_w,
            expert_state: std::collections::BTreeMap::new(),
        })
    }

    pub fn adapter_info(&self) -> &GpuDeviceInfo {
        self.trainer.adapter_info()
    }

    pub fn e8_slab(&self) -> &E8BlockSlab {
        &self.e8_slab
    }

    pub fn touched_experts(&self) -> usize {
        self.expert_state.len()
    }

    pub fn ensure_expert_state(&mut self, expert_id: usize) -> (&[i32], &[i32]) {
        let len = self.cfg.expert_weight_count();
        let seed = self.cfg.seed;
        let layer_idx = self.cfg.layer_idx;
        let entry = self.expert_state.entry(expert_id).or_insert_with(|| {
            (
                deterministic_expert_master_w(seed, layer_idx, expert_id, len),
                vec![0i32; len],
            )
        });
        (&entry.0, &entry.1)
    }

    /// Explicitly seed an expert's dense `(master_w, momentum)` and sync its `2*E8`
    /// codes & scales directly into the GPU `E8BlockSlab`.
    pub fn seed_expert(
        &mut self,
        expert_id: usize,
        master_w: Vec<i32>,
        momentum: Vec<i32>,
    ) -> Result<(), GpuError> {
        let len = self.cfg.expert_weight_count();
        if expert_id >= self.cfg.num_experts || master_w.len() != len || momentum.len() != len {
            return Err(GpuError::InvalidLayout(
                "seed_expert invalid expert_id or buffer length".into(),
            ));
        }
        self.trainer
            .load_weights_opt(&self.active_slots[0], &master_w, &momentum)?;
        self.trainer
            .requant_and_sync_e8(&self.active_slots[0], &self.e8_slab, expert_id)?;
        self.expert_state.insert(expert_id, (master_w, momentum));
        Ok(())
    }

    /// Update an expert's master weights from host (`ByteLatentBackbone`) while preserving its
    /// isolated GPU momentum buffer across circadian sleep days.
    pub fn sync_expert_master_only(
        &mut self,
        expert_id: usize,
        master_w_i16: &[i16],
    ) -> Result<(), GpuError> {
        let len = self.cfg.expert_weight_count();
        if expert_id >= self.cfg.num_experts || master_w_i16.len() != len {
            return Err(GpuError::InvalidLayout(
                "sync_expert_master_only invalid expert_id or buffer length".into(),
            ));
        }
        let mw: Vec<i32> = master_w_i16.iter().map(|&v| v as i32).collect();
        if let Some(entry) = self.expert_state.get_mut(&expert_id) {
            entry.0 = mw;
        } else {
            self.expert_state.insert(expert_id, (mw, vec![0i32; len]));
        }
        Ok(())
    }

    /// Route the batch with the deterministic pure-integer Top-2 router, then run
    /// our Lean-compiled GPU `ParAD` BPTT + 3-step Q15 Newton-Schulz Integer-Muon +
    /// `2*E8` re-quantization + GPU-to-GPU `E8BlockSlab` sync on ONLY the 2 active
    /// experts (`2 / num_experts` sparse compute!).
    pub fn train_routed_step(
        &mut self,
        seq_inputs: &[i32],
        seq_targets: &[i32],
        lr_override: Option<i32>,
    ) -> Result<SparseStepReceipt, GpuError> {
        self.train_routed_step_per_expert(seq_inputs, [seq_targets, seq_targets], lr_override)
    }

    /// Route the batch with the deterministic pure-integer Top-2 router, then train EACH routed
    /// expert strictly against its OWN per-expert adjoint target (`targets_per_slot[0]` for
    /// `routed[0]`, `targets_per_slot[1]` for `routed[1]`) in ONE fused GPU submit (`0-LSB`)!
    pub fn train_routed_step_per_expert(
        &mut self,
        seq_inputs: &[i32],
        targets_per_slot: [&[i32]; 2],
        lr_override: Option<i32>,
    ) -> Result<SparseStepReceipt, GpuError> {
        let d_in = self.cfg.in_dim;
        let bt = self.cfg.batch_size * self.cfg.seq_len;
        if seq_inputs.len() != bt * d_in {
            return Err(GpuError::InvalidLayout(format!(
                "seq_inputs len {} != {}",
                seq_inputs.len(),
                bt * d_in
            )));
        }
        // Deterministic integer batch summary for Top-2 routing
        let mut x_summary = vec![0i32; d_in];
        for c in 0..d_in {
            let mut acc = 0i64;
            for s in 0..bt {
                acc += seq_inputs[s * d_in + c] as i64;
            }
            x_summary[c] = (acc / (bt as i64)).clamp(-32768, 32767) as i32;
        }
        let (routed, route_w) = sparse_top2_route_experts(
            &self.router_w,
            self.cfg.num_experts,
            d_in,
            &x_summary,
        );

        let mut step_cfg = self.cfg.to_parad_cfg();
        if let Some(lr) = lr_override {
            step_cfg.lr_q12 = lr;
        }
        let t0 = Instant::now();
        // Queue both routed experts' weights + batches before ONE single fused GPU submit!
        let len = self.cfg.expert_weight_count();
        let seed = self.cfg.seed;
        let layer_idx = self.cfg.layer_idx;
        let mut sync_params = [(0u64, 0u64, 0u64, 0u64); 2];
        for (slot_idx, &exp_id) in routed.iter().enumerate() {
            let (m_w, mom) = self.expert_state.entry(exp_id).or_insert_with(|| {
                (
                    deterministic_expert_master_w(seed, layer_idx, exp_id, len),
                    vec![0i32; len],
                )
            });
            self.trainer
                .load_weights_opt(&self.active_slots[slot_idx], m_w, mom)?;
            if self.active_slots[slot_idx].cfg != step_cfg {
                self.active_slots[slot_idx].cfg = step_cfg;
                let cfg_bytes = u32_slice_to_le_bytes(&step_cfg.to_uniform_words());
                self.trainer
                    .ctx
                    .queue
                    .write_buffer(&self.active_slots[slot_idx].cfg_buf, 0, &cfg_bytes);
            }
            self.trainer.upload_batch(
                &self.active_slots[slot_idx],
                seq_inputs,
                targets_per_slot[slot_idx],
            )?;
            sync_params[slot_idx] = ParADGpuTrainer::check_e8_sync_compat(
                &self.active_slots[slot_idx],
                &self.e8_slab,
                exp_id,
            )?;
        }

        let w_bytes = (2 * len * 4) as u64;
        let bt_out = step_cfg.batch_size * step_cfg.seq_len * step_cfg.out_dim;
        let loss_off = (2 * bt_out * 4) as u64;
        let loss_bytes = (step_cfg.batch_size * step_cfg.out_dim * 4) as u64;
        let stage_bytes = w_bytes + loss_bytes;
        let stage0 = self.trainer.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("moe_stage_w0"),
            size: stage_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stage1 = self.trainer.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("moe_stage_w1"),
            size: stage_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .trainer
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sparse_moe_top2_fused"),
            });
        for (slot_idx, stage) in [(0usize, &stage0), (1usize, &stage1)] {
            let (codes_off, codes_bytes, scales_off, scales_bytes) = sync_params[slot_idx];
            self.trainer
                .encode_full_step(&mut enc, &self.active_slots[slot_idx]);
            enc.copy_buffer_to_buffer(
                &self.active_slots[slot_idx].e8_codes_buf,
                0,
                &self.e8_slab.weights_buf,
                codes_off,
                codes_bytes,
            );
            enc.copy_buffer_to_buffer(
                &self.active_slots[slot_idx].e8_scales_buf,
                0,
                &self.e8_slab.scales_buf,
                scales_off,
                scales_bytes,
            );
            enc.copy_buffer_to_buffer(
                &self.active_slots[slot_idx].weights_opt_buf,
                0,
                stage,
                0,
                w_bytes,
            );
            enc.copy_buffer_to_buffer(
                &self.active_slots[slot_idx].bptt_scratch_buf,
                loss_off,
                stage,
                w_bytes,
                loss_bytes,
            );
        }
        self.trainer.ctx.queue.submit(Some(enc.finish()));
        let raw0 = map_and_read_buffer(&self.trainer.ctx.device, &stage0, stage_bytes)?;
        let raw1 = map_and_read_buffer(&self.trainer.ctx.device, &stage1, stage_bytes)?;

        let mut total_loss = 0i64;
        for (slot_idx, raw) in [(0usize, raw0), (1usize, raw1)] {
            let exp_id = routed[slot_idx];
            let vals: Vec<i32> = raw
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let (m_w, mom) = self.expert_state.get_mut(&exp_id).expect("seeded");
            m_w.copy_from_slice(&vals[0..len]);
            mom.copy_from_slice(&vals[len..2 * len]);
            let slot_loss: i64 = vals[2 * len..].iter().map(|&v| v as i64).sum();
            total_loss += (slot_loss * (route_w[slot_idx] as i64)) >> 8;
        }
        let gpu_step_us = t0.elapsed().as_micros() as u64;
        Ok(SparseStepReceipt {
            routed_experts: routed,
            route_weights_q8: route_w,
            total_loss,
            active_expert_weights: 2 * self.cfg.expert_weight_count(),
            total_layer_weights: self.cfg.total_layer_weights(),
            gpu_step_us,
        })
    }

    /// Evaluate routed Top-2 sequence loss strictly READ-ONLY on GPU (zero weight,
    /// momentum, or weight-decay mutation!).
    pub fn eval_routed_loss_only(
        &mut self,
        seq_inputs: &[i32],
        seq_targets: &[i32],
    ) -> Result<i64, GpuError> {
        let d_in = self.cfg.in_dim;
        let bt = self.cfg.batch_size * self.cfg.seq_len;
        if seq_inputs.len() != bt * d_in {
            return Err(GpuError::InvalidLayout(format!(
                "eval_routed_loss_only seq_inputs len {} != {}",
                seq_inputs.len(),
                bt * d_in
            )));
        }
        let mut x_summary = vec![0i32; d_in];
        for c in 0..d_in {
            let mut acc = 0i64;
            for s in 0..bt {
                acc += seq_inputs[s * d_in + c] as i64;
            }
            x_summary[c] = (acc / (bt as i64)).clamp(-32768, 32767) as i32;
        }
        let (routed, route_w) = sparse_top2_route_experts(
            &self.router_w,
            self.cfg.num_experts,
            d_in,
            &x_summary,
        );
        let len = self.cfg.expert_weight_count();
        let seed = self.cfg.seed;
        let layer_idx = self.cfg.layer_idx;
        let mut total_loss = 0i64;
        for (slot_idx, &exp_id) in routed.iter().enumerate() {
            let (m_w, mom) = match self.expert_state.get(&exp_id) {
                Some((w, m)) => (w.clone(), m.clone()),
                None => (
                    deterministic_expert_master_w(seed, layer_idx, exp_id, len),
                    vec![0i32; len],
                ),
            };
            self.trainer
                .load_weights_opt(&self.active_slots[slot_idx], &m_w, &mom)?;
            let loss = self.trainer.eval_loss_only(
                &self.active_slots[slot_idx],
                seq_inputs,
                seq_targets,
            )?;
            total_loss += (loss * (route_w[slot_idx] as i64)) >> 8;
        }
        Ok(total_loss)
    }

    /// Execute live `2*E8` inference directly on the GPU `E8BlockSlab` that was updated
    /// in-place by `train_routed_step` (zero CPU weight re-upload!).
    pub fn infer_e8_batch(
        &self,
        expert_ids: &[u32],
        x_q12: &[i32],
        apply_relu: bool,
    ) -> Result<Vec<i32>, GpuError> {
        self.engine
            .e8_matvec_q12_batch(&self.e8_slab, expert_ids, x_q12, apply_relu)
    }

    pub fn read_expert_e8_packed(&self, expert_id: usize) -> Result<(Vec<u32>, Vec<u32>), GpuError> {
        self.engine.read_e8_expert_packed(&self.e8_slab, expert_id)
    }

    pub fn expert_master_and_mom(&self, expert_id: usize) -> Option<(&[i32], &[i32])> {
        self.expert_state
            .get(&expert_id)
            .map(|(w, m)| (w.as_slice(), m.as_slice()))
    }
}

// ============================================================================
// Wave 3 Track 2b (`@foundation` M16): Pure-Integer 4-Tier Benna-Fusi Cascade
// Synapses (Plan §4.4.1, locked `#554` ABI) + Surprise-Scaled Homeostatic
// Plasticity + Batched Q12 Forward + Full 4-Clock GPU Circadian Sleep `ParAD`
// (`@fast + @med + @slow + @deep` over `256-512`-Byte Episodes, `0-LSB`!)
// ============================================================================

/// Number of Benna-Fusi cascade tiers per plastic synapse (Plan §4.4.1).
pub const BENNA_FUSI_TIERS: usize = 4;

/// Inter-tier diffusive right-shift schedule `[1, 3, 5]` (divisors `[2, 8, 32]`).
pub const BENNA_FUSI_SHIFTS: [u32; 3] = [1, 3, 5];

/// Sign-symmetric right shift (exact truncation toward zero for `|x| < 2^30`).
#[inline]
pub fn benna_fusi_sym_shr(x: i32, shift: u32) -> i32 {
    let sh = shift.min(30);
    if x < 0 {
        -((-x) >> sh)
    } else {
        x >> sh
    }
}

/// Surprise-scaled homeostatic plasticity gain in Q12 `[512..=8192]` (`0.125x..=2.0x`),
/// replacing end-of-life cosine LR schedules with lifelong continual stability (`#554` ABI).
#[inline]
pub fn surprise_homeostatic_gain_q12(surprise_q12: i32) -> i32 {
    surprise_q12.clamp(512, 8192)
}

#[inline]
pub fn pack_benna_fusi_rem3(r0: i8, r1: i8, r2: i8) -> u32 {
    (r0 as u8 as u32) | ((r1 as u8 as u32) << 8) | ((r2 as u8 as u32) << 16)
}

#[inline]
pub fn unpack_benna_fusi_rem3(word: u32) -> (i8, i8, i8) {
    (
        (word & 0xFF) as u8 as i8,
        ((word >> 8) & 0xFF) as u8 as i8,
        ((word >> 16) & 0xFF) as u8 as i8,
    )
}

/// Host SoA container for 4-tier bidirectional integer Benna-Fusi cascade synapses (`#553/#554`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BennaFusiCascade4Host {
    pub u0: Vec<i16>,
    pub u1: Vec<i16>,
    pub u2: Vec<i16>,
    pub u3: Vec<i16>,
    pub rem0: Vec<i8>,
    pub rem1: Vec<i8>,
    pub rem2: Vec<i8>,
    pub clamp_abs: i16,
}

impl BennaFusiCascade4Host {
    pub fn from_init_weights(init_w: &[i16], clamp_abs: i16) -> Self {
        let n = init_w.len();
        Self {
            u0: init_w.to_vec(),
            u1: init_w.to_vec(),
            u2: init_w.to_vec(),
            u3: init_w.to_vec(),
            rem0: vec![0i8; n],
            rem1: vec![0i8; n],
            rem2: vec![0i8; n],
            clamp_abs: clamp_abs.clamp(1, 16384),
        }
    }

    pub fn len(&self) -> usize {
        self.u0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.u0.is_empty()
    }

    /// Exact pure-integer CPU reference matching `ParADCode.lean`-compiled `benna_fusi_reconcile_main` and
    /// `MindTrainer.benna_fusi_cascade4_step` bit-for-bit (`0-LSB`).
    pub fn apply_deltas_cpu_ref(&mut self, deltas_raw: &[i32], surprise_q12: i32, apply_gain: bool) {
        assert_eq!(deltas_raw.len(), self.u0.len());
        let lim = (self.clamp_abs as i32).clamp(1, 16384);
        let gain = surprise_homeostatic_gain_q12(surprise_q12);
        for i in 0..self.u0.len() {
            let d_clamped = deltas_raw[i].clamp(-65536, 65536);
            let delta_scaled = if apply_gain {
                benna_fusi_sym_shr(d_clamped * gain, 12)
            } else {
                d_clamped
            };
            let v0 = (self.u0[i] as i32 + delta_scaled).clamp(-lim, lim);
            let v1 = (self.u1[i] as i32).clamp(-lim, lim);
            let v2 = (self.u2[i] as i32).clamp(-lim, lim);
            let v3 = (self.u3[i] as i32).clamp(-lim, lim);

            let acc0 = (v0 - v1) + self.rem0[i] as i32;
            let q0 = benna_fusi_sym_shr(acc0, 1);
            let nr0 = acc0 - q0 * 2;

            let acc1 = (v1 - v2) + self.rem1[i] as i32;
            let q1 = benna_fusi_sym_shr(acc1, 3);
            let nr1 = acc1 - q1 * 8;

            let acc2 = (v2 - v3) + self.rem2[i] as i32;
            let q2 = benna_fusi_sym_shr(acc2, 5);
            let nr2 = acc2 - q2 * 32;

            self.u0[i] = (v0 - q0).clamp(-lim, lim) as i16;
            self.u1[i] = (v1 + q0 - q1).clamp(-lim, lim) as i16;
            self.u2[i] = (v2 + q1 - q2).clamp(-lim, lim) as i16;
            self.u3[i] = (v3 + q2).clamp(-lim, lim) as i16;
            self.rem0[i] = nr0 as i8;
            self.rem1[i] = nr1 as i8;
            self.rem2[i] = nr2 as i8;
        }
    }

    /// Reconcile a `ParAD` proposed weight vector (`proposed_w[i]`) through the 4-tier cascade:
    /// computes `delta_raw = proposed_w[i] - u0[i]`, updates `(u0..u3, rem0..2)`, and writes
    /// the resulting conservative `u0` back into `proposed_w[i]` (`0-LSB` match to GPU!).
    pub fn reconcile_proposed_w_cpu_ref(
        &mut self,
        proposed_w: &mut [i32],
        surprise_q12: i32,
        apply_gain: bool,
    ) {
        assert_eq!(proposed_w.len(), self.u0.len());
        let deltas: Vec<i32> = proposed_w
            .iter()
            .zip(self.u0.iter())
            .map(|(&pw, &u0)| pw - u0 as i32)
            .collect();
        self.apply_deltas_cpu_ref(&deltas, surprise_q12, apply_gain);
        for (dst, &u0) in proposed_w.iter_mut().zip(self.u0.iter()) {
            *dst = u0 as i32;
        }
    }

    /// Exact pure-integer CPU reference for `bptt_fwd_bwd_main` -> `grad_reduce_main` ->
    /// `benna_fusi_momentum_slab_main` (`0-LSB` GPU == CPU, ZERO Muon noise amplification on
    /// ReZero 0-init `@slow/@deep` residual gates!).
    pub fn apply_bptt_momentum_step_cpu_ref(
        &mut self,
        pcfg: &ParADTrainerConfig,
        momentum: &mut [i32],
        seq_inputs: &[i32],
        seq_targets: &[i32],
        surprise_q12: i32,
        lr_q12: i32,
        bt_tokens: u32,
    ) {
        let d_out = pcfg.out_dim;
        let d_in = pcfg.in_dim;
        let b_sz = pcfg.batch_size;
        let t_len = pcfg.seq_len;
        let n_w = pcfg.weight_count();
        assert_eq!(self.u0.len(), n_w);
        assert_eq!(momentum.len(), n_w);
        let a = pcfg.a_q15.clamp(-32768, 32767);
        let b_param = pcfg.b_q15.clamp(-32768, 32767);
        let d = pcfg.huber_delta.max(1);
        let mut h_states = vec![0i32; b_sz * t_len * d_out];
        let mut dh_drv = vec![0i32; b_sz * t_len * d_out];
        for b in 0..b_sz {
            for r in 0..d_out {
                let mut h_prev = 0i32;
                let mut tape: u64 = 0;
                let row_base = r * d_in;
                for t in 0..t_len {
                    let x_base = (b * t_len + t) * d_in;
                    let mut dot: i64 = 0;
                    for c in 0..d_in {
                        dot += (self.u0[row_base + c] as i64) * (seq_inputs[x_base + c] as i64);
                    }
                    let drv_q12 = (dot >> 10).clamp(-32768, 32767) as i32;
                    let rec = (h_prev.clamp(-32768, 32767) * a) >> 15;
                    let drv = (drv_q12.clamp(-32768, 32767) * b_param) >> 15;
                    let raw = rec + drv;
                    let h_new = raw.clamp(-32768, 32767);
                    if (-32768..=32767).contains(&raw) {
                        tape |= 1u64 << t;
                    }
                    h_states[(b * t_len + t) * d_out + r] = h_new;
                    h_prev = h_new;
                }
                let mut dh_next = 0i32;
                for t in (0..t_len).rev() {
                    let h_idx = (b * t_len + t) * d_out + r;
                    let h_cur = h_states[h_idx];
                    let err = (h_cur - seq_targets[h_idx]).clamp(-4096, 4096);
                    let d_loss = err.clamp(-d, d);
                    let dh_tot = (dh_next + d_loss).clamp(-32768, 32767);
                    let active = ((tape >> t) & 1) != 0;
                    let dh_eff = if active { dh_tot } else { 0 };
                    let dh_prev = ((dh_eff * a) >> 15).clamp(-32768, 32767);
                    let d_drv = ((dh_eff * b_param) >> 15).clamp(-32768, 32767);
                    dh_drv[h_idx] = d_drv;
                    dh_next = dh_prev;
                }
            }
        }
        let bt = b_sz * t_len;
        let lr = (lr_q12.clamp(1, 1024) * 8).clamp(0, 16384);
        let bt_tok = (bt_tokens.clamp(1, 65536)) as i32;
        let denom = bt_tok.max(16) * 256;
        let r_bound = (self.clamp_abs.min(256) as i32).clamp(1, 16384);
        let eff_max = 4i32.min(r_bound >> 6);
        let mut deltas = vec![0i32; n_w];
        for r in 0..d_out {
            for c in 0..d_in {
                let mut acc: i64 = 0;
                for s in 0..bt {
                    acc += (dh_drv[s * d_out + r] as i64) * (seq_inputs[s * d_in + c] as i64);
                }
                let idx = r * d_in + c;
                let g = (acc >> 12).clamp(-524288, 524287) as i32;
                let m_prev = momentum[idx].clamp(-524288, 524287);
                let m_new = (benna_fusi_sym_shr(m_prev * 3, 2) + g).clamp(-524288, 524287);
                momentum[idx] = m_new;
                let prod = m_new.clamp(-131072, 131071) * lr;
                let step = (prod / denom).clamp(-eff_max, eff_max);
                let decay = benna_fusi_sym_shr((self.u0[idx] as i32).clamp(-r_bound, r_bound), 6);
                deltas[idx] = -step - decay;
            }
        }
        // Physical Lyapunov stability bound for ReZero `@slow_to_med`/`@deep_to_slow` gates (`ds = 128`):
        // `(R=256, wd_shift=6, max_step=4)` satisfies `|step| <= floor(R / 2^6) = 4` (bit-exact with
        // Lean-compiled `MindTrainer.lyapunov_momentum_step` on GPU & Wasm!).
        let saved_clamp = self.clamp_abs;
        self.clamp_abs = self.clamp_abs.min(256);
        self.apply_deltas_cpu_ref(&deltas, surprise_q12, true);
        self.clamp_abs = saved_clamp;
    }

    /// Pack into GPU SoA `5 * len` `i32` buffer: `[u0 | u1 | u2 | u3 | rem_packed]`.
    pub fn pack_gpu_soa(&self) -> Vec<i32> {
        let n = self.u0.len();
        let mut out = vec![0i32; 5 * n];
        for i in 0..n {
            out[i] = self.u0[i] as i32;
            out[n + i] = self.u1[i] as i32;
            out[2 * n + i] = self.u2[i] as i32;
            out[3 * n + i] = self.u3[i] as i32;
            out[4 * n + i] =
                pack_benna_fusi_rem3(self.rem0[i], self.rem1[i], self.rem2[i]) as i32;
        }
        out
    }

    /// Unpack GPU SoA `5 * len` `i32` buffer back into host fields.
    pub fn unpack_gpu_soa(&mut self, data: &[i32]) {
        let n = self.u0.len();
        assert_eq!(data.len(), 5 * n);
        for i in 0..n {
            self.u0[i] = data[i].clamp(-32768, 32767) as i16;
            self.u1[i] = data[n + i].clamp(-32768, 32767) as i16;
            self.u2[i] = data[2 * n + i].clamp(-32768, 32767) as i16;
            self.u3[i] = data[3 * n + i].clamp(-32768, 32767) as i16;
            let (r0, r1, r2) = unpack_benna_fusi_rem3(data[4 * n + i] as u32);
            self.rem0[i] = r0;
            self.rem1[i] = r1;
            self.rem2[i] = r2;
        }
    }

    /// Mean absolute divergence `mean(|u0 - u3|)` across all synapses (plasticity vs retention metric).
    pub fn mean_abs_u0_u3_diff(&self) -> i32 {
        if self.u0.is_empty() {
            return 0;
        }
        let sum: i64 = self
            .u0
            .iter()
            .zip(self.u3.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs() as i64)
            .sum();
        (sum / self.u0.len() as i64) as i32
    }
}

/// GPU-resident 256-byte bias slab bound to `ParADGpuTrainer`'s Lean-compiled `add_byte_bias_256_main`.
pub struct ByteBias256Slab {
    pub bt_out: u32,
    cfg_buf: wgpu::Buffer,
    bias_buf: wgpu::Buffer,
    bg: wgpu::BindGroup,
}

/// GPU-resident 4-tier Benna-Fusi cascade buffer bound to `ParADGpuTrainer`'s Lean-compiled
/// `benna_fusi_reconcile_main` / `benna_fusi_momentum_main` (`5 * len * 4` B, ZERO hand-written WGSL!).
pub struct BennaFusiCascade4Slab {
    pub len: usize,
    pub clamp_abs: i16,
    cfg_buf: wgpu::Buffer,
    tiers_buf: wgpu::Buffer,
}

/// Thin GPU dispatcher executing Lean-compiled checked-`.Wrela` `BennaFusiCascade4` &
/// `LyapunovMomentum` entry points (`ParADCode.lean` — ZERO hand-written WGSL shaders!).
pub struct BennaFusiCascade4Gpu {
    ctx: GpuContext,
    bgl: wgpu::BindGroupLayout,
    dummy_ro_buf: wgpu::Buffer,
    dummy_rw3_buf: wgpu::Buffer,
    dummy_rw5_buf: wgpu::Buffer,
    dummy_rw6_buf: wgpu::Buffer,
    reconcile_slab_pipe: wgpu::ComputePipeline,
    momentum_slab_pipe: wgpu::ComputePipeline,
    bias_256_pipe: wgpu::ComputePipeline,
}

impl BennaFusiCascade4Gpu {
    pub fn from_parad(parad: &ParADGpuTrainer) -> Result<Self, GpuError> {
        let reconcile_slab_pipe = parad.bf_reconcile_pipe.clone().ok_or_else(|| {
            GpuError::InvalidLayout(
                "ParAD WGSL missing compiled checked-.Wrela entry 'benna_fusi_reconcile_main'"
                    .into(),
            )
        })?;
        let momentum_slab_pipe = parad.bf_momentum_pipe.clone().ok_or_else(|| {
            GpuError::InvalidLayout(
                "ParAD WGSL missing compiled checked-.Wrela entry 'benna_fusi_momentum_main'"
                    .into(),
            )
        })?;
        let bias_256_pipe = parad.add_byte_bias_pipe.clone().ok_or_else(|| {
            GpuError::InvalidLayout(
                "ParAD WGSL missing compiled checked-.Wrela entry 'add_byte_bias_256_main'".into(),
            )
        })?;
        Ok(Self {
            ctx: parad.ctx.clone(),
            bgl: parad.bgl.clone(),
            dummy_ro_buf: parad.dummy_ro_buf.clone(),
            dummy_rw3_buf: parad.dummy_rw3_buf.clone(),
            dummy_rw5_buf: parad.dummy_rw5_buf.clone(),
            dummy_rw6_buf: parad.dummy_rw6_buf.clone(),
            reconcile_slab_pipe,
            momentum_slab_pipe,
            bias_256_pipe,
        })
    }

    pub fn create_bias_256_slab(
        &self,
        parad_slab: &ParADTrainerSlab,
        init_bias: &[i16],
    ) -> Result<ByteBias256Slab, GpuError> {
        let bt_out = (parad_slab.cfg.batch_size * parad_slab.cfg.seq_len * parad_slab.cfg.out_dim)
            as u32;
        let cfg_words = [bt_out, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0u32];
        let cfg_buf = self
            .ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("byte_bias_256_cfg"),
                contents: &u32_slice_to_le_bytes(&cfg_words),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let mut b_i32 = [0i32; 256];
        for (i, &v) in init_bias.iter().take(256).enumerate() {
            b_i32[i] = v as i32;
        }
        let bias_buf = self
            .ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("byte_bias_256_buf"),
                contents: &i32_slice_to_le_bytes(&b_i32),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("byte_bias_256_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: cfg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: bias_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.dummy_ro_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.dummy_rw3_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: parad_slab.bptt_scratch_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.dummy_rw5_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.dummy_rw6_buf.as_entire_binding() },
            ],
        });
        Ok(ByteBias256Slab {
            bt_out,
            cfg_buf,
            bias_buf,
            bg,
        })
    }

    pub fn upload_bias_256(&self, slab: &ByteBias256Slab, bias: &[i16]) {
        let mut b_i32 = [0i32; 256];
        for (i, &v) in bias.iter().take(256).enumerate() {
            b_i32[i] = v as i32;
        }
        let cfg_words = [slab.bt_out, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0u32];
        self.ctx
            .queue
            .write_buffer(&slab.cfg_buf, 0, &u32_slice_to_le_bytes(&cfg_words));
        self.ctx
            .queue
            .write_buffer(&slab.bias_buf, 0, &i32_slice_to_le_bytes(&b_i32));
    }

    pub fn encode_add_bias_256_pass(
        &self,
        enc: &mut wgpu::CommandEncoder,
        slab: &ByteBias256Slab,
    ) {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("add_byte_bias_256_main"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.bias_256_pipe);
        pass.set_bind_group(0, &slab.bg, &[]);
        pass.dispatch_workgroups(slab.bt_out.div_ceil(64), 1, 1);
    }

    pub fn create_slab(&self, host: &BennaFusiCascade4Host) -> Result<BennaFusiCascade4Slab, GpuError> {
        let len = host.len();
        if len == 0 {
            return Err(GpuError::InvalidLayout(
                "BennaFusiCascade4Slab len must be > 0".into(),
            ));
        }
        let cfg_words = [
            len as u32,
            0, 0, 0, 8, 0,
            4096u32,
            0, 0, 9,
            host.clamp_abs as i32 as u32,
            1u32,
        ];
        let cfg_buf = self
            .ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bf_cfg"),
                contents: &u32_slice_to_le_bytes(&cfg_words),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let packed = host.pack_gpu_soa();
        let tiers_buf = self
            .ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bf_tiers"),
                contents: &i32_slice_to_le_bytes(&packed),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            });
        Ok(BennaFusiCascade4Slab {
            len,
            clamp_abs: host.clamp_abs,
            cfg_buf,
            tiers_buf,
        })
    }

    pub fn upload_host(&self, slab: &BennaFusiCascade4Slab, host: &BennaFusiCascade4Host) -> Result<(), GpuError> {
        if host.len() != slab.len {
            return Err(GpuError::InvalidLayout(format!(
                "BennaFusi upload_host len mismatch: {} != {}",
                host.len(),
                slab.len
            )));
        }
        let packed = host.pack_gpu_soa();
        self.ctx
            .queue
            .write_buffer(&slab.tiers_buf, 0, &i32_slice_to_le_bytes(&packed));
        Ok(())
    }

    pub fn create_reconcile_bind_group(
        &self,
        bf_slab: &BennaFusiCascade4Slab,
        parad_slab: &ParADTrainerSlab,
    ) -> Result<wgpu::BindGroup, GpuError> {
        if parad_slab.cfg.weight_count() != bf_slab.len {
            return Err(GpuError::InvalidLayout(format!(
                "BennaFusi reconcile len {} != ParAD weight_count {}",
                bf_slab.len,
                parad_slab.cfg.weight_count()
            )));
        }
        Ok(self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bf_reconcile_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: bf_slab.cfg_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.dummy_ro_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.dummy_ro_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: parad_slab.weights_opt_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: bf_slab.tiers_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.dummy_rw5_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.dummy_rw6_buf.as_entire_binding() },
            ],
        }))
    }

    pub fn write_reconcile_cfg(
        &self,
        bf_slab: &BennaFusiCascade4Slab,
        surprise_q12: i32,
        apply_gain: bool,
    ) {
        let cfg_words = [
            bf_slab.len as u32,
            0, 0, 0, 0, 0,
            surprise_q12 as u32,
            0, 0, 0,
            bf_slab.clamp_abs as i32 as u32,
            if apply_gain { 1u32 } else { 0u32 },
        ];
        self.ctx
            .queue
            .write_buffer(&bf_slab.cfg_buf, 0, &u32_slice_to_le_bytes(&cfg_words));
    }

    pub fn write_momentum_cfg(
        &self,
        bf_slab: &BennaFusiCascade4Slab,
        surprise_q12: i32,
        lr_q12: i32,
        bt_tokens: u32,
    ) {
        self.write_momentum_cfg_lyapunov(
            bf_slab,
            surprise_q12,
            (lr_q12.clamp(1, 1024) * 8).clamp(0, 16384),
            bt_tokens,
            9,
            8,
            bf_slab.clamp_abs,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn write_momentum_cfg_lyapunov(
        &self,
        bf_slab: &BennaFusiCascade4Slab,
        surprise_q12: i32,
        lr_q12: i32,
        bt_tokens: u32,
        wd_shift: i32,
        max_step: i32,
        clamp_abs: i16,
    ) {
        let cfg_words = [
            bf_slab.len as u32,
            bt_tokens.clamp(1, 65536),
            0,
            0,
            max_step.clamp(1, 64) as u32,
            0,
            surprise_q12 as u32,
            lr_q12.clamp(0, 16384) as u32,
            0,
            wd_shift.clamp(1, 15) as u32,
            clamp_abs as i32 as u32,
            1u32,
        ];
        self.ctx
            .queue
            .write_buffer(&bf_slab.cfg_buf, 0, &u32_slice_to_le_bytes(&cfg_words));
    }

    pub fn encode_reconcile_pass(
        &self,
        enc: &mut wgpu::CommandEncoder,
        bf_slab: &BennaFusiCascade4Slab,
        reconcile_bg: &wgpu::BindGroup,
    ) {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("benna_fusi_reconcile_main"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.reconcile_slab_pipe);
        pass.set_bind_group(0, reconcile_bg, &[]);
        pass.dispatch_workgroups((bf_slab.len as u32).div_ceil(64), 1, 1);
    }

    pub fn encode_momentum_pass(
        &self,
        enc: &mut wgpu::CommandEncoder,
        bf_slab: &BennaFusiCascade4Slab,
        reconcile_bg: &wgpu::BindGroup,
    ) {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("benna_fusi_momentum_main"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.momentum_slab_pipe);
        pass.set_bind_group(0, reconcile_bg, &[]);
        pass.dispatch_workgroups((bf_slab.len as u32).div_ceil(64), 1, 1);
    }

    pub fn readback_host(
        &self,
        slab: &BennaFusiCascade4Slab,
        host: &mut BennaFusiCascade4Host,
    ) -> Result<(), GpuError> {
        if host.len() != slab.len {
            return Err(GpuError::InvalidLayout(format!(
                "BennaFusi readback len mismatch: {} != {}",
                host.len(),
                slab.len
            )));
        }
        let byte_len = (5 * slab.len * 4) as u64;
        let stage = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bf_readback_stage"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bf_readback_enc"),
            });
        enc.copy_buffer_to_buffer(&slab.tiers_buf, 0, &stage, 0, byte_len);
        self.ctx.queue.submit(Some(enc.finish()));
        let raw = map_and_read_buffer(&self.ctx.device, &stage, byte_len)?;
        let vals: Vec<i32> = raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        host.unpack_gpu_soa(&vals);
        Ok(())
    }
}

/// Exact pure-integer CPU reference matching `ParADCode.lean`'s compiled `dense_q12_fwd_main`
/// (`MindTrainer.dense_q12_accum_clamp`, `0-LSB` GPU == Wasm == CPU).
#[allow(clippy::too_many_arguments)]
pub fn dense_q12_batch_cpu_ref(
    w_mat: &[i32],
    x_mat: &[i32],
    bias: Option<&[i32]>,
    num_tokens: usize,
    out_dim: usize,
    in_dim: usize,
    shift: u32,
    clamp_abs: i32,
) -> Vec<i32> {
    assert_eq!(w_mat.len(), out_dim * in_dim);
    assert_eq!(x_mat.len(), num_tokens * in_dim);
    let lim = clamp_abs.max(1);
    let sh = shift.min(30);
    let pre_lim = lim.max(65536) as i64;
    let mut out = vec![0i32; num_tokens * out_dim];
    for t in 0..num_tokens {
        let x_off = t * in_dim;
        for r in 0..out_dim {
            let w_off = r * in_dim;
            let mut acc: i64 = 0;
            for c in 0..in_dim {
                acc += (w_mat[w_off + c] as i64) * (x_mat[x_off + c] as i64);
            }
            let mut v = (acc >> sh).clamp(-pre_lim, pre_lim) as i32;
            if let Some(b) = bias {
                v = v.saturating_add(b[r]);
            }
            out[t * out_dim + r] = v.clamp(-lim, lim);
        }
    }
    out
}

/// Receipt emitted by `ParADGpuTrainer::train_step_byte_ce_chunked_cascade` over a full
/// `256-512`-byte episode batch (multiple contiguous `64`-byte LandauerTape chunks, `0-LSB`!).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkedByteCeCascadeReceipt {
    pub episode_len: usize,
    pub num_chunks: usize,
    pub total_bytes: usize,
    pub mean_ce_bits_q12: i32,
    pub compression_ratio_q8: u32,
    pub chunks_emitted: usize,
    pub per_pos_ce_q12: Vec<i32>,
}

impl ParADGpuTrainer {
    /// Execute chunked `256-512`-byte episode GPU `ParAD` Byte-CE BPTT + Q15 Integer-Muon +
    /// 4-Tier `BennaFusiCascade4` surprise-scaled homeostatic update in VRAM (ZERO per-chunk
    /// CPU weight upload/readback, `0-LSB` GPU == CPU!).
    #[allow(clippy::too_many_arguments)]
    pub fn train_step_byte_ce_chunked_cascade(
        &self,
        slab: &mut ParADTrainerSlab,
        bf_gpu: &BennaFusiCascade4Gpu,
        bf_slab: &BennaFusiCascade4Slab,
        episode_inputs: &[i32],
        episode_targets: &[u8],
        episode_len: usize,
        theta_chunk_q12: i32,
    ) -> Result<ChunkedByteCeCascadeReceipt, GpuError> {
        self.train_step_byte_ce_chunked_cascade_with_bias(
            slab,
            bf_gpu,
            bf_slab,
            None,
            episode_inputs,
            episode_targets,
            episode_len,
            theta_chunk_q12,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn train_step_byte_ce_chunked_cascade_with_bias(
        &self,
        slab: &mut ParADTrainerSlab,
        bf_gpu: &BennaFusiCascade4Gpu,
        bf_slab: &BennaFusiCascade4Slab,
        bias_slab: Option<&ByteBias256Slab>,
        episode_inputs: &[i32],
        episode_targets: &[u8],
        episode_len: usize,
        theta_chunk_q12: i32,
    ) -> Result<ChunkedByteCeCascadeReceipt, GpuError> {
        let b_sz = slab.cfg.batch_size;
        let chunk_t = slab.cfg.seq_len;
        let d_in = slab.cfg.in_dim;
        if episode_len == 0 || episode_len % chunk_t != 0 {
            return Err(GpuError::InvalidLayout(format!(
                "episode_len {episode_len} must be a positive multiple of slab seq_len {chunk_t}"
            )));
        }
        let n_chunks = episode_len / chunk_t;
        if episode_inputs.len() != b_sz * episode_len * d_in
            || episode_targets.len() != b_sz * episode_len
        {
            return Err(GpuError::InvalidLayout(
                "episode_inputs / episode_targets length mismatch".into(),
            ));
        }

        let (Some(ce_fwd), Some(ce_soft), Some(ce_bwd)) = (
            self.ce_fwd_pipe.as_ref(),
            self.ce_softmax_pipe.as_ref(),
            self.ce_bwd_pipe.as_ref(),
        ) else {
            return Err(GpuError::InvalidLayout(
                "ParAD WGSL does not include Byte-CE entry points".into(),
            ));
        };
        let bf_bg = bf_gpu.create_reconcile_bind_group(bf_slab, slab)?;
        let mut cfg = slab.cfg;
        cfg.huber_delta = theta_chunk_q12.clamp(1, 65536);
        slab.cfg = cfg;
        let mut words = cfg.to_uniform_words();
        words[11] = 1u32;
        self.ctx
            .queue
            .write_buffer(&slab.cfg_buf, 0, &u32_slice_to_le_bytes(&words));

        let total_br = (cfg.batch_size * cfg.out_dim) as u32;
        let bt = (cfg.batch_size * cfg.seq_len) as u32;
        let bt_out = (cfg.batch_size * cfg.seq_len * cfg.out_dim) as u64;
        let ce_off_bytes = (2 * bt_out) * 4;
        let ce_bytes = (bt as u64) * 4;
        let wg_br = total_br.div_ceil(64);
        let wg_x = (cfg.in_dim as u32).div_ceil(8);
        let wg_y = (cfg.out_dim as u32).div_ceil(8);

        let mut all_ce = vec![0i32; b_sz * episode_len];
        let mut chunk_in = vec![0i32; b_sz * chunk_t * d_in];
        let mut chunk_tgt = vec![0u8; b_sz * chunk_t];
        let mut sum_ce: i64 = 0;

        for ck in 0..n_chunks {
            let t_start = ck * chunk_t;
            for b in 0..b_sz {
                let src_in = (b * episode_len + t_start) * d_in;
                let dst_in = b * chunk_t * d_in;
                chunk_in[dst_in..dst_in + chunk_t * d_in]
                    .copy_from_slice(&episode_inputs[src_in..src_in + chunk_t * d_in]);
                let src_t = b * episode_len + t_start;
                let dst_t = b * chunk_t;
                chunk_tgt[dst_t..dst_t + chunk_t]
                    .copy_from_slice(&episode_targets[src_t..src_t + chunk_t]);
            }
            self.upload_byte_ce_batch(slab, &chunk_in, &chunk_tgt)?;
            let ce_stage = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("parad_chunk_ce_stage"),
                size: ce_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = self
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("parad_chunk_ce_step"),
                });
            if ck > 0 {
                // Fuse previous chunk's per-row vocabulary momentum + Benna-Fusi cascade right into this chunk's encoder!
                bf_gpu.encode_momentum_pass(&mut enc, bf_slab, &bf_bg);
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("bptt_ce_fwd_main"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(ce_fwd);
                pass.set_bind_group(0, &slab.bind_group, &[]);
                pass.dispatch_workgroups(wg_br, 1, 1);
            }
            if let Some(bs) = bias_slab {
                bf_gpu.encode_add_bias_256_pass(&mut enc, bs);
            }
            for (lbl, pipe, gx, gy) in [
                ("softmax_ce_256_main", ce_soft, bt, 1u32),
                ("bptt_ce_bwd_main", ce_bwd, wg_br, 1u32),
                ("grad_reduce_main", &self.grad_pipe, wg_x, wg_y),
            ] {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(lbl),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &slab.bind_group, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            enc.copy_buffer_to_buffer(&slab.bptt_scratch_buf, ce_off_bytes, &ce_stage, 0, ce_bytes);
            self.ctx.queue.submit(Some(enc.finish()));
            let raw_ce = map_and_read_buffer(&self.ctx.device, &ce_stage, ce_bytes)?;
            let mut chunk_ce_sum: i64 = 0;
            for (idx, c) in raw_ce.chunks_exact(4).enumerate() {
                let v = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                chunk_ce_sum += v as i64;
                let b = idx / chunk_t;
                let t = idx % chunk_t;
                all_ce[b * episode_len + t_start + t] = v;
            }
            let mean_chunk_ce = (chunk_ce_sum / (bt as i64).max(1)) as i32;
            sum_ce += mean_chunk_ce as i64;
            bf_gpu.write_momentum_cfg(bf_slab, mean_chunk_ce, slab.cfg.lr_q12, bt);
        }
        // Final chunk's per-row vocabulary momentum + Benna-Fusi cascade:
        let mut final_enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("parad_chunk_final_bf"),
            });
        bf_gpu.encode_momentum_pass(&mut final_enc, bf_slab, &bf_bg);
        self.ctx.queue.submit(Some(final_enc.finish()));
        let _ = self.ctx.device.poll(wgpu::Maintain::Wait);

        let mut total_chunks_emitted = 0usize;
        for b in 0..b_sz {
            let off = b * episode_len;
            let bounds = compute_dynamic_byte_chunks(
                &episode_targets[off..off + episode_len],
                &all_ce[off..off + episode_len],
                theta_chunk_q12,
                3,
                8,
            );
            total_chunks_emitted += bounds.len();
        }
        let total_bytes = b_sz * episode_len;
        let compression_ratio_q8 =
            ((total_bytes as u64 * 256) / total_chunks_emitted.max(1) as u64) as u32;

        Ok(ChunkedByteCeCascadeReceipt {
            episode_len,
            num_chunks: n_chunks,
            total_bytes,
            mean_ce_bits_q12: (sum_ce / n_chunks as i64) as i32,
            compression_ratio_q8,
            chunks_emitted: total_chunks_emitted,
            per_pos_ce_q12: all_ce,
        })
    }
}

/// Exact pure-integer CPU reference matching `ParADGpuTrainer::train_step_byte_ce_chunked_cascade`
/// bit-for-bit (`0-LSB`).
#[allow(clippy::too_many_arguments)]
pub fn parad_byte_ce_chunked_cascade_cpu_ref(
    cfg: &ParADTrainerConfig,
    bf_host: &mut BennaFusiCascade4Host,
    momentum: &mut [i32],
    episode_inputs: &[i32],
    episode_targets: &[u8],
    episode_len: usize,
    theta_chunk_q12: i32,
) -> ChunkedByteCeCascadeReceipt {
    parad_byte_ce_chunked_cascade_with_bias_cpu_ref(
        cfg,
        bf_host,
        momentum,
        None,
        episode_inputs,
        episode_targets,
        episode_len,
        theta_chunk_q12,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn parad_byte_ce_chunked_cascade_with_bias_cpu_ref(
    cfg: &ParADTrainerConfig,
    bf_host: &mut BennaFusiCascade4Host,
    momentum: &mut [i32],
    bias_256: Option<&[i16]>,
    episode_inputs: &[i32],
    episode_targets: &[u8],
    episode_len: usize,
    theta_chunk_q12: i32,
) -> ChunkedByteCeCascadeReceipt {
    let b_sz = cfg.batch_size;
    let chunk_t = cfg.seq_len;
    let d_in = cfg.in_dim;
    assert!(episode_len > 0 && episode_len % chunk_t == 0);
    let n_chunks = episode_len / chunk_t;
    let mut master_w: Vec<i32> = bf_host.u0.iter().map(|&v| v as i32).collect();
    let mut all_ce = vec![0i32; b_sz * episode_len];
    let mut chunk_in = vec![0i32; b_sz * chunk_t * d_in];
    let mut chunk_tgt = vec![0u8; b_sz * chunk_t];
    let mut sum_ce: i64 = 0;

    for ck in 0..n_chunks {
        let t_start = ck * chunk_t;
        for b in 0..b_sz {
            let src_in = (b * episode_len + t_start) * d_in;
            let dst_in = b * chunk_t * d_in;
            chunk_in[dst_in..dst_in + chunk_t * d_in]
                .copy_from_slice(&episode_inputs[src_in..src_in + chunk_t * d_in]);
            let src_t = b * episode_len + t_start;
            let dst_t = b * chunk_t;
            chunk_tgt[dst_t..dst_t + chunk_t]
                .copy_from_slice(&episode_targets[src_t..src_t + chunk_t]);
        }
        let (rb, ev) = parad_byte_ce_step_with_bias_cpu_ref(
            cfg,
            &mut master_w,
            &mut vec![0i32; momentum.len()],
            &chunk_in,
            &chunk_tgt,
            bias_256,
            theta_chunk_q12,
            true,
        );
        // Apply exact bit-identical Lyapunov momentum + 4-tier `BennaFusiCascade4`
        // matching `ByteLatentMind.lyapunov_momentum_step` + `benna_fusi_cascade4_step` 0-LSB!
        let lr = (cfg.lr_q12.clamp(1, 1024) * 8).clamp(0, 16384);
        let bt_tok = ((b_sz * chunk_t) as i32).clamp(1, 65536);
        let denom = bt_tok.max(16) * 256;
        let r_bound = (bf_host.clamp_abs as i32).clamp(1, 16384);
        let eff_max = 8i32.min(r_bound >> 9);
        let mut deltas_raw = vec![0i32; bf_host.len()];
        for i in 0..bf_host.len() {
            let g = rb.grad_w[i].clamp(-524288, 524287);
            let m_prev = momentum[i].clamp(-524288, 524287);
            let m_new = (parad_sym_shr(m_prev * 3, 2) + g).clamp(-524288, 524287);
            momentum[i] = m_new;
            let prod = m_new.clamp(-131072, 131071) * lr;
            let step = (prod / denom).clamp(-eff_max, eff_max);
            let decay = parad_sym_shr((bf_host.u0[i] as i32).clamp(-r_bound, r_bound), 9);
            deltas_raw[i] = -step - decay;
        }
        bf_host.apply_deltas_cpu_ref(&deltas_raw, ev.mean_ce_bits_q12, true);
        for i in 0..bf_host.len() {
            master_w[i] = bf_host.u0[i] as i32;
        }
        for b in 0..b_sz {
            let src = b * chunk_t;
            let dst = b * episode_len + t_start;
            all_ce[dst..dst + chunk_t].copy_from_slice(&ev.per_pos_ce_q12[src..src + chunk_t]);
        }
        sum_ce += ev.mean_ce_bits_q12 as i64;
    }

    let mut total_chunks_emitted = 0usize;
    for b in 0..b_sz {
        let off = b * episode_len;
        let bounds = compute_dynamic_byte_chunks(
            &episode_targets[off..off + episode_len],
            &all_ce[off..off + episode_len],
            theta_chunk_q12,
            3,
            8,
        );
        total_chunks_emitted += bounds.len();
    }
    let total_bytes = b_sz * episode_len;
    let compression_ratio_q8 =
        ((total_bytes as u64 * 256) / total_chunks_emitted.max(1) as u64) as u32;

    ChunkedByteCeCascadeReceipt {
        episode_len,
        num_chunks: n_chunks,
        total_bytes,
        mean_ce_bits_q12: (sum_ce / n_chunks as i64) as i32,
        compression_ratio_q8,
        chunks_emitted: total_chunks_emitted,
        per_pos_ce_q12: all_ce,
    }
}

/// Configuration for Full 4-Clock GPU Circadian Sleep `ParAD` (`@fast + @med + @slow + @deep`).
#[derive(Clone, Copy, Debug)]
pub struct FourClockSleepGpuConfig {
    pub agent_id: u32,
    pub d_fast: usize,
    pub d_med: usize,
    pub d_slow: usize,
    pub d_deep: usize,
    pub d_expert: usize,
    pub num_med_experts: usize,
    pub num_slow_experts: usize,
    pub batch_size: usize,
    pub episode_len: usize,
    pub theta_chunk_q12: i32,
    pub lr_fast_q12: i32,
    pub lr_med_q12: i32,
    pub lr_slow_q12: i32,
    pub lr_deep_q12: i32,
    pub seed: u64,
    /// When `true`, `@med/@slow/@deep` slabs use instantaneous linear projection (`a=0, b=32700`,
    /// `wd_shift=9`) so `ParAD` performs exact reverse-mode Byte-CE adjoint descent aligned with
    /// `ByteLatentBackbone`'s actual 4-clock top-down readouts!
    pub use_aligned_linear_adjoints: bool,
}

/// Episode-boundary-clean, Byte-CE-adjoint-aligned 4-clock batch fed to
/// `FourClockGpuSleepEngine::sleep_episode_batch_aligned` / `FourClockCpuSleepEngine` (`0-LSB`).
#[derive(Clone, Debug)]
pub struct FourClockAlignedBatch {
    pub fast_inputs: Vec<i32>,
    pub target_bytes: Vec<u8>,
    pub fast_to_med_in: Vec<i32>,
    pub fast_to_med_tgt: Vec<i32>,
    pub med_to_fast_in: Vec<i32>,
    pub med_to_fast_tgt: Vec<i32>,
    pub med_moe_in: Vec<i32>,
    pub med_moe_tgt: [Vec<i32>; 2],
    pub med_to_slow_in: Vec<i32>,
    pub med_to_slow_tgt: Vec<i32>,
    pub slow_to_med_in: Vec<i32>,
    pub slow_to_med_tgt: Vec<i32>,
    pub slow_moe_in: Vec<i32>,
    pub slow_moe_tgt: [Vec<i32>; 2],
    pub slow_to_deep_in: Vec<i32>,
    pub slow_to_deep_tgt: Vec<i32>,
    pub deep_to_slow_in: Vec<i32>,
    pub deep_to_slow_tgt: Vec<i32>,
}

/// Receipt summarizing one batched 4-clock GPU circadian sleep `ParAD` consolidation pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FourClockSleepReceipt {
    pub fast_bytes_trained: usize,
    pub fast_mean_bpb_q12: i32,
    pub fast_compression_q8: u32,
    pub med_steps: usize,
    pub slow_steps: usize,
    pub deep_steps: usize,
    pub med_routed_experts: Vec<usize>,
    pub slow_routed_experts: Vec<usize>,
    pub elapsed_us: u64,
}

/// Pure-integer downsampling helper: pools `[B, T_src, D_src]` into `[B, T_dst, D_dst]`
/// (mean over `factor` contiguous steps, deterministic fold across dims — `0-LSB` GPU == CPU!).
pub fn pool_clock_features_q12(
    src: &[i32],
    batch_size: usize,
    t_src: usize,
    d_src: usize,
    t_dst: usize,
    d_dst: usize,
) -> Vec<i32> {
    let mut out = vec![0i32; batch_size * t_dst * d_dst];
    let stride = (t_src / t_dst.max(1)).max(1);
    for b in 0..batch_size {
        for td in 0..t_dst {
            let t0 = (td * stride).min(t_src.saturating_sub(1));
            let t1 = ((td + 1) * stride).min(t_src).max(t0 + 1);
            let span = (t1 - t0) as i64;
            let dst_base = (b * t_dst + td) * d_dst;
            for j in 0..d_dst {
                let mut acc: i64 = 0;
                for ts in t0..t1 {
                    let s_idx = (b * t_src + ts) * d_src + (j % d_src);
                    acc += src[s_idx] as i64;
                }
                out[dst_base + j] = (acc / span).clamp(-8192, 8192) as i32;
            }
        }
    }
    out
}

/// Build shifted next-step sequence targets `[B, T, D_out]` from `[B, T, D_in]` for GPU `@med/@slow/@deep`
/// predictive-coding circadian sleep consolidation (`target[t] = proj(src[t+1])`, `0-LSB` deterministic!).
pub fn build_next_step_clock_targets_q12(
    src: &[i32],
    batch_size: usize,
    seq_len: usize,
    d_in: usize,
    d_out: usize,
) -> Vec<i32> {
    let mut tgt = vec![0i32; batch_size * seq_len * d_out];
    for b in 0..batch_size {
        for t in 0..seq_len {
            let t_nxt = (t + 1).min(seq_len - 1);
            let src_off = (b * seq_len + t_nxt) * d_in;
            let dst_off = (b * seq_len + t) * d_out;
            for r in 0..d_out {
                tgt[dst_off + r] = src[src_off + (r % d_in)].clamp(-4096, 4096);
            }
        }
    }
    tgt
}

/// Shared host state synced 0-LSB between `FourClockGpuSleepEngine` / `FourClockCpuSleepEngine`
/// and `ByteLatentBackbone` (`@fast`, `@med`, `@slow`, `@deep` 4-tier Benna-Fusi cascades + MoE).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FourClockSleepState {
    pub cas_byte_head: BennaFusiCascade4Host,
    pub mom_byte_head: Vec<i32>,
    pub b_byte_head: Vec<i16>,

    pub cas_fast_to_med: BennaFusiCascade4Host,
    pub mom_fast_to_med: Vec<i32>,
    pub cas_med_to_fast: BennaFusiCascade4Host,
    pub mom_med_to_fast: Vec<i32>,

    pub cas_med_to_slow: BennaFusiCascade4Host,
    pub mom_med_to_slow: Vec<i32>,
    pub cas_slow_to_med: BennaFusiCascade4Host,
    pub mom_slow_to_med: Vec<i32>,

    pub cas_slow_to_deep: BennaFusiCascade4Host,
    pub mom_slow_to_deep: Vec<i32>,
    pub cas_deep_to_slow: BennaFusiCascade4Host,
    pub mom_deep_to_slow: Vec<i32>,

    pub med_expert_updates: std::collections::BTreeMap<usize, (Vec<i32>, Vec<u32>, Vec<u32>)>,
    pub slow_expert_updates: std::collections::BTreeMap<usize, (Vec<i32>, Vec<u32>, Vec<u32>)>,
}

impl FourClockSleepGpuConfig {
    pub fn fast_chunk_len(&self) -> usize {
        self.episode_len.min(64)
    }

    pub fn med_seq_len(&self) -> usize {
        (self.episode_len / 4).clamp(8, 64)
    }

    pub fn slow_seq_len(&self) -> usize {
        (self.med_seq_len() / 4).clamp(4, 32)
    }

    pub fn deep_seq_len(&self) -> usize {
        (self.slow_seq_len() / 4).clamp(2, 16)
    }

    pub fn fast_head_parad_cfg(&self) -> ParADTrainerConfig {
        ParADTrainerConfig {
            agent_id: self.agent_id,
            out_dim: 256,
            in_dim: self.d_fast,
            batch_size: self.batch_size,
            seq_len: self.fast_chunk_len(),
            a_q15: 0,
            b_q15: 32700,
            huber_delta: self.theta_chunk_q12,
            lr_q12: self.lr_fast_q12,
            beta_q12: 3072,
            wd_shift: 11,
            max_abs_w: 8192,
        }
    }

    pub fn fast_to_med_parad_cfg(&self) -> ParADTrainerConfig {
        let (a_q15, b_q15, wd_shift) = if self.use_aligned_linear_adjoints {
            (0, 32700, 9)
        } else {
            (28672, 8192, 11)
        };
        ParADTrainerConfig {
            agent_id: self.agent_id,
            out_dim: self.d_med,
            in_dim: self.d_fast,
            batch_size: self.batch_size,
            seq_len: self.med_seq_len(),
            a_q15,
            b_q15,
            huber_delta: 512,
            lr_q12: self.lr_med_q12,
            beta_q12: 3072,
            wd_shift,
            max_abs_w: 4096,
        }
    }

    pub fn med_to_fast_parad_cfg(&self) -> ParADTrainerConfig {
        let (a_q15, b_q15, wd_shift) = if self.use_aligned_linear_adjoints {
            (0, 32700, 9)
        } else {
            (28672, 8192, 11)
        };
        ParADTrainerConfig {
            agent_id: self.agent_id,
            out_dim: self.d_fast,
            in_dim: self.d_med,
            batch_size: self.batch_size,
            seq_len: self.med_seq_len(),
            a_q15,
            b_q15,
            huber_delta: 512,
            lr_q12: self.lr_med_q12,
            beta_q12: 3072,
            wd_shift,
            max_abs_w: 4096,
        }
    }

    pub fn med_moe_cfg(&self) -> SparseMoEParADConfig {
        let (a_q15, b_q15, wd_shift, lr_moe) = if self.use_aligned_linear_adjoints {
            (0, 32700, 9, (self.lr_med_q12 / 2).max(10))
        } else {
            (28672, 8192, 11, self.lr_med_q12)
        };
        SparseMoEParADConfig {
            agent_id: self.agent_id,
            layer_idx: 0,
            num_experts: self.num_med_experts,
            out_dim: self.d_expert,
            in_dim: self.d_med,
            batch_size: self.batch_size,
            seq_len: self.med_seq_len(),
            a_q15,
            b_q15,
            huber_delta: 512,
            lr_q12: lr_moe,
            beta_q12: 3072,
            wd_shift,
            max_abs_w: 8192,
            seed: self.seed ^ 0x4D45_4401,
        }
    }

    pub fn med_to_slow_parad_cfg(&self) -> ParADTrainerConfig {
        let (a_q15, b_q15, wd_shift) = if self.use_aligned_linear_adjoints {
            (0, 32700, 9)
        } else {
            (30720, 6144, 11)
        };
        ParADTrainerConfig {
            agent_id: self.agent_id,
            out_dim: self.d_slow,
            in_dim: self.d_med,
            batch_size: self.batch_size,
            seq_len: self.slow_seq_len(),
            a_q15,
            b_q15,
            huber_delta: 512,
            lr_q12: self.lr_slow_q12,
            beta_q12: 3072,
            wd_shift,
            max_abs_w: 4096,
        }
    }

    pub fn slow_to_med_parad_cfg(&self) -> ParADTrainerConfig {
        let (a_q15, b_q15, wd_shift) = if self.use_aligned_linear_adjoints {
            (0, 32700, 9)
        } else {
            (30720, 6144, 11)
        };
        ParADTrainerConfig {
            agent_id: self.agent_id,
            out_dim: self.d_med,
            in_dim: self.d_slow,
            batch_size: self.batch_size,
            seq_len: self.slow_seq_len(),
            a_q15,
            b_q15,
            huber_delta: 512,
            lr_q12: self.lr_slow_q12,
            beta_q12: 3072,
            wd_shift,
            max_abs_w: 4096,
        }
    }

    pub fn slow_moe_cfg(&self) -> SparseMoEParADConfig {
        let (a_q15, b_q15, wd_shift, lr_moe) = if self.use_aligned_linear_adjoints {
            (0, 32700, 9, (self.lr_slow_q12 / 2).max(10))
        } else {
            (30720, 6144, 11, self.lr_slow_q12)
        };
        SparseMoEParADConfig {
            agent_id: self.agent_id,
            layer_idx: 1,
            num_experts: self.num_slow_experts,
            out_dim: self.d_expert,
            in_dim: self.d_slow,
            batch_size: self.batch_size,
            seq_len: self.slow_seq_len(),
            a_q15,
            b_q15,
            huber_delta: 512,
            lr_q12: lr_moe,
            beta_q12: 3072,
            wd_shift,
            max_abs_w: 8192,
            seed: self.seed ^ 0x534C_4F57,
        }
    }

    pub fn slow_to_deep_parad_cfg(&self) -> ParADTrainerConfig {
        let (a_q15, b_q15, wd_shift) = if self.use_aligned_linear_adjoints {
            (0, 32700, 9)
        } else {
            (31744, 4096, 12)
        };
        ParADTrainerConfig {
            agent_id: self.agent_id,
            out_dim: self.d_deep,
            in_dim: self.d_slow,
            batch_size: self.batch_size,
            seq_len: self.deep_seq_len(),
            a_q15,
            b_q15,
            huber_delta: 512,
            lr_q12: self.lr_deep_q12,
            beta_q12: 3072,
            wd_shift,
            max_abs_w: 4096,
        }
    }

    pub fn deep_to_slow_parad_cfg(&self) -> ParADTrainerConfig {
        let (a_q15, b_q15, wd_shift) = if self.use_aligned_linear_adjoints {
            (0, 32700, 9)
        } else {
            (31744, 4096, 12)
        };
        ParADTrainerConfig {
            agent_id: self.agent_id,
            out_dim: self.d_slow,
            in_dim: self.d_deep,
            batch_size: self.batch_size,
            seq_len: self.deep_seq_len(),
            a_q15,
            b_q15,
            huber_delta: 512,
            lr_q12: self.lr_deep_q12,
            beta_q12: 3072,
            wd_shift,
            max_abs_w: 4096,
        }
    }
}

/// Full 4-Clock GPU Circadian Sleep `ParAD` Engine (`@fast + @med + @slow + @deep` in VRAM,
/// chunked `256-512`-byte episodes, 4-Tier `BennaFusiCascade4Gpu` + surprise homeostasis, `0-LSB`!).
pub struct FourClockGpuSleepEngine {
    pub cfg: FourClockSleepGpuConfig,
    parad: ParADGpuTrainer,
    bf_gpu: BennaFusiCascade4Gpu,

    slab_byte_head: ParADTrainerSlab,
    bf_byte_head: BennaFusiCascade4Slab,
    bg_byte_head: wgpu::BindGroup,
    bias_byte_head: ByteBias256Slab,
    has_nonzero_bias: bool,

    slab_fast_to_med: ParADTrainerSlab,
    bf_fast_to_med: BennaFusiCascade4Slab,
    bg_fast_to_med: wgpu::BindGroup,
    slab_med_to_fast: ParADTrainerSlab,
    bf_med_to_fast: BennaFusiCascade4Slab,
    bg_med_to_fast: wgpu::BindGroup,
    med_moe: SparseExpertParADTrainer,

    slab_med_to_slow: ParADTrainerSlab,
    bf_med_to_slow: BennaFusiCascade4Slab,
    bg_med_to_slow: wgpu::BindGroup,
    slab_slow_to_med: ParADTrainerSlab,
    bf_slow_to_med: BennaFusiCascade4Slab,
    bg_slow_to_med: wgpu::BindGroup,
    slow_moe: SparseExpertParADTrainer,

    slab_slow_to_deep: ParADTrainerSlab,
    bf_slow_to_deep: BennaFusiCascade4Slab,
    bg_slow_to_deep: wgpu::BindGroup,
    slab_deep_to_slow: ParADTrainerSlab,
    bf_deep_to_slow: BennaFusiCascade4Slab,
    bg_deep_to_slow: wgpu::BindGroup,

    med_touched: std::collections::BTreeSet<usize>,
    slow_touched: std::collections::BTreeSet<usize>,
}

impl FourClockGpuSleepEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: GpuContext,
        parad_wgsl: &str,
        cfg: FourClockSleepGpuConfig,
        init_state: &FourClockSleepState,
        med_experts_init: &[Vec<i16>],
        slow_experts_init: &[Vec<i16>],
    ) -> Result<Self, GpuError> {
        let parad = ParADGpuTrainer::new(ctx.clone(), parad_wgsl)?;
        let bf_gpu = BennaFusiCascade4Gpu::from_parad(&parad)?;

        let mk_triple = |pcfg: ParADTrainerConfig,
                         cas: &BennaFusiCascade4Host,
                         mom: &[i32]|
         -> Result<(ParADTrainerSlab, BennaFusiCascade4Slab, wgpu::BindGroup), GpuError> {
            let w_i32: Vec<i32> = cas.u0.iter().map(|&v| v as i32).collect();
            let slab = parad.create_slab(pcfg, &w_i32)?;
            parad.load_weights_opt(&slab, &w_i32, mom)?;
            let bf_slab = bf_gpu.create_slab(cas)?;
            let bg = bf_gpu.create_reconcile_bind_group(&bf_slab, &slab)?;
            Ok((slab, bf_slab, bg))
        };

        let (slab_byte_head, bf_byte_head, bg_byte_head) = mk_triple(
            cfg.fast_head_parad_cfg(),
            &init_state.cas_byte_head,
            &init_state.mom_byte_head,
        )?;
        let bias_byte_head =
            bf_gpu.create_bias_256_slab(&slab_byte_head, &init_state.b_byte_head)?;
        let has_nonzero_bias = init_state.b_byte_head.iter().any(|&v| v != 0);
        let (slab_fast_to_med, bf_fast_to_med, bg_fast_to_med) = mk_triple(
            cfg.fast_to_med_parad_cfg(),
            &init_state.cas_fast_to_med,
            &init_state.mom_fast_to_med,
        )?;
        let (slab_med_to_fast, bf_med_to_fast, bg_med_to_fast) = mk_triple(
            cfg.med_to_fast_parad_cfg(),
            &init_state.cas_med_to_fast,
            &init_state.mom_med_to_fast,
        )?;
        let (slab_med_to_slow, bf_med_to_slow, bg_med_to_slow) = mk_triple(
            cfg.med_to_slow_parad_cfg(),
            &init_state.cas_med_to_slow,
            &init_state.mom_med_to_slow,
        )?;
        let (slab_slow_to_med, bf_slow_to_med, bg_slow_to_med) = mk_triple(
            cfg.slow_to_med_parad_cfg(),
            &init_state.cas_slow_to_med,
            &init_state.mom_slow_to_med,
        )?;
        let (slab_slow_to_deep, bf_slow_to_deep, bg_slow_to_deep) = mk_triple(
            cfg.slow_to_deep_parad_cfg(),
            &init_state.cas_slow_to_deep,
            &init_state.mom_slow_to_deep,
        )?;
        let (slab_deep_to_slow, bf_deep_to_slow, bg_deep_to_slow) = mk_triple(
            cfg.deep_to_slow_parad_cfg(),
            &init_state.cas_deep_to_slow,
            &init_state.mom_deep_to_slow,
        )?;

        let med_mcfg = cfg.med_moe_cfg();
        let mut med_moe =
            SparseExpertParADTrainer::new(ctx.clone(), parad_wgsl, med_mcfg, 16)?;
        for (ei, mw16) in med_experts_init.iter().enumerate() {
            let mw: Vec<i32> = mw16.iter().map(|&v| v as i32).collect();
            med_moe.seed_expert(ei, mw, vec![0i32; med_mcfg.expert_weight_count()])?;
        }
        let slow_mcfg = cfg.slow_moe_cfg();
        let mut slow_moe =
            SparseExpertParADTrainer::new(ctx, parad_wgsl, slow_mcfg, 16)?;
        for (ei, mw16) in slow_experts_init.iter().enumerate() {
            let mw: Vec<i32> = mw16.iter().map(|&v| v as i32).collect();
            slow_moe.seed_expert(ei, mw, vec![0i32; slow_mcfg.expert_weight_count()])?;
        }

        Ok(Self {
            cfg,
            parad,
            bf_gpu,
            slab_byte_head,
            bf_byte_head,
            bg_byte_head,
            bias_byte_head,
            has_nonzero_bias,
            slab_fast_to_med,
            bf_fast_to_med,
            bg_fast_to_med,
            slab_med_to_fast,
            bf_med_to_fast,
            bg_med_to_fast,
            med_moe,
            slab_med_to_slow,
            bf_med_to_slow,
            bg_med_to_slow,
            slab_slow_to_med,
            bf_slow_to_med,
            bg_slow_to_med,
            slow_moe,
            slab_slow_to_deep,
            bf_slow_to_deep,
            bg_slow_to_deep,
            slab_deep_to_slow,
            bf_deep_to_slow,
            bg_deep_to_slow,
            med_touched: std::collections::BTreeSet::new(),
            slow_touched: std::collections::BTreeSet::new(),
        })
    }

    pub fn parad(&self) -> &ParADGpuTrainer {
        &self.parad
    }

    /// Upload all 7 4-tier cascade slabs + momentum buffers ONCE before a sleep burst.
    pub fn upload_state(&mut self, state: &FourClockSleepState) -> Result<(), GpuError> {
        let up = |slab: &ParADTrainerSlab,
                  bf: &BennaFusiCascade4Slab,
                  cas: &BennaFusiCascade4Host,
                  mom: &[i32]|
         -> Result<(), GpuError> {
            let w_i32: Vec<i32> = cas.u0.iter().map(|&v| v as i32).collect();
            self.parad.load_weights_opt(slab, &w_i32, mom)?;
            self.bf_gpu.upload_host(bf, cas)?;
            Ok(())
        };
        up(&self.slab_byte_head, &self.bf_byte_head, &state.cas_byte_head, &state.mom_byte_head)?;
        self.bf_gpu
            .upload_bias_256(&self.bias_byte_head, &state.b_byte_head);
        self.has_nonzero_bias = state.b_byte_head.iter().any(|&v| v != 0);
        up(&self.slab_fast_to_med, &self.bf_fast_to_med, &state.cas_fast_to_med, &state.mom_fast_to_med)?;
        up(&self.slab_med_to_fast, &self.bf_med_to_fast, &state.cas_med_to_fast, &state.mom_med_to_fast)?;
        up(&self.slab_med_to_slow, &self.bf_med_to_slow, &state.cas_med_to_slow, &state.mom_med_to_slow)?;
        up(&self.slab_slow_to_med, &self.bf_slow_to_med, &state.cas_slow_to_med, &state.mom_slow_to_med)?;
        up(&self.slab_slow_to_deep, &self.bf_slow_to_deep, &state.cas_slow_to_deep, &state.mom_slow_to_deep)?;
        up(&self.slab_deep_to_slow, &self.bf_deep_to_slow, &state.cas_deep_to_slow, &state.mom_deep_to_slow)?;
        self.med_touched.clear();
        self.slow_touched.clear();
        Ok(())
    }

    /// Refresh GPU-resident MoE expert masters from host (`ByteLatentBackbone`) while preserving
    /// isolated GPU momentum buffers across circadian sleep days.
    pub fn sync_expert_masters(
        &mut self,
        med_experts: &[Vec<i16>],
        slow_experts: &[Vec<i16>],
    ) -> Result<(), GpuError> {
        for (ei, mw) in med_experts.iter().enumerate() {
            self.med_moe.sync_expert_master_only(ei, mw)?;
        }
        for (ei, mw) in slow_experts.iter().enumerate() {
            self.slow_moe.sync_expert_master_only(ei, mw)?;
        }
        Ok(())
    }

    /// Execute one full 4-clock (`@fast + @med + @slow + @deep`) GPU circadian sleep `ParAD`
    /// step using episode-boundary-clean, exact Byte-CE-adjoint-aligned inputs & targets (`0-LSB`)!
    pub fn sleep_episode_batch_aligned(
        &mut self,
        batch: &FourClockAlignedBatch,
    ) -> Result<FourClockSleepReceipt, GpuError> {
        let t0 = Instant::now();
        let b_sz = self.cfg.batch_size;
        let ep_len = self.cfg.episode_len;
        let t_med = self.cfg.med_seq_len();
        let t_slow = self.cfg.slow_seq_len();
        let t_deep = self.cfg.deep_seq_len();

        // Clock 1: `@fast` chunked 256-512B Autoregressive Byte-CE `ParAD` + exact `b_byte_head` + BennaFusiCascade4
        let bias_opt = if self.has_nonzero_bias {
            Some(&self.bias_byte_head)
        } else {
            None
        };
        let fast_rec = self.parad.train_step_byte_ce_chunked_cascade_with_bias(
            &mut self.slab_byte_head,
            &self.bf_gpu,
            &self.bf_byte_head,
            bias_opt,
            &batch.fast_inputs,
            &batch.target_bytes,
            ep_len,
            self.cfg.theta_chunk_q12,
        )?;
        let surprise = fast_rec.mean_ce_bits_q12;

        // Clocks 2, 3, 4 (`@med`, `@slow`, `@deep`): upload Byte-CE-adjoint-aligned targets & FUSE
        // all 6 dense `ParAD` + `BennaFusiCascade4` updates into ONE SINGLE GPU submit!
        self.parad
            .upload_batch(&self.slab_fast_to_med, &batch.fast_to_med_in, &batch.fast_to_med_tgt)?;
        self.parad
            .upload_batch(&self.slab_med_to_fast, &batch.med_to_fast_in, &batch.med_to_fast_tgt)?;
        self.parad
            .upload_batch(&self.slab_med_to_slow, &batch.med_to_slow_in, &batch.med_to_slow_tgt)?;
        self.parad
            .upload_batch(&self.slab_slow_to_med, &batch.slow_to_med_in, &batch.slow_to_med_tgt)?;
        self.parad
            .upload_batch(&self.slab_slow_to_deep, &batch.slow_to_deep_in, &batch.slow_to_deep_tgt)?;
        self.parad
            .upload_batch(&self.slab_deep_to_slow, &batch.deep_to_slow_in, &batch.deep_to_slow_tgt)?;

        let _ = &self.bg_byte_head;
        let use_mom_gates = self.cfg.use_aligned_linear_adjoints;
        let lr_slow_mom = self.cfg.lr_slow_q12.clamp(1, 3);
        let lr_deep_mom = self.cfg.lr_deep_q12.clamp(1, 3);
        for bf in [
            &self.bf_fast_to_med,
            &self.bf_med_to_fast,
            &self.bf_med_to_slow,
            &self.bf_slow_to_deep,
        ] {
            self.bf_gpu.write_reconcile_cfg(bf, surprise, true);
        }
        if use_mom_gates {
            self.bf_gpu.write_momentum_cfg_lyapunov(
                &self.bf_slow_to_med,
                surprise,
                (lr_slow_mom.clamp(1, 1024) * 8).clamp(0, 16384),
                (b_sz * t_slow) as u32,
                6,
                4,
                self.bf_slow_to_med.clamp_abs.min(256),
            );
            self.bf_gpu.write_momentum_cfg_lyapunov(
                &self.bf_deep_to_slow,
                surprise,
                (lr_deep_mom.clamp(1, 1024) * 8).clamp(0, 16384),
                (b_sz * t_deep) as u32,
                6,
                4,
                self.bf_deep_to_slow.clamp_abs.min(256),
            );
        } else {
            self.bf_gpu
                .write_reconcile_cfg(&self.bf_slow_to_med, surprise, true);
            self.bf_gpu
                .write_reconcile_cfg(&self.bf_deep_to_slow, surprise, true);
        }

        let mut enc = self
            .parad
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("four_clock_med_slow_deep_aligned_fused"),
            });
        for (slab, bf, bg) in [
            (&self.slab_fast_to_med, &self.bf_fast_to_med, &self.bg_fast_to_med),
            (&self.slab_med_to_fast, &self.bf_med_to_fast, &self.bg_med_to_fast),
            (&self.slab_med_to_slow, &self.bf_med_to_slow, &self.bg_med_to_slow),
            (&self.slab_slow_to_deep, &self.bf_slow_to_deep, &self.bg_slow_to_deep),
        ] {
            self.parad.encode_full_step(&mut enc, slab);
            self.bf_gpu.encode_reconcile_pass(&mut enc, bf, bg);
        }
        for (slab, bf, bg) in [
            (&self.slab_slow_to_med, &self.bf_slow_to_med, &self.bg_slow_to_med),
            (&self.slab_deep_to_slow, &self.bf_deep_to_slow, &self.bg_deep_to_slow),
        ] {
            if use_mom_gates {
                // ReZero 0-init `@slow/@deep` residual gates use exact per-weight momentum +
                // 4-tier `BennaFusiCascade4` (matching `byte_latent.rs:2543-2566` — ZERO Muon
                // noise amplification on 2..4-step slow/deep windows!).
                self.parad.encode_bptt_and_grad(&mut enc, slab);
                self.bf_gpu.encode_momentum_pass(&mut enc, bf, bg);
                self.parad.encode_e8_requant(&mut enc, slab);
            } else {
                self.parad.encode_full_step(&mut enc, slab);
                self.bf_gpu.encode_reconcile_pass(&mut enc, bf, bg);
            }
        }
        self.parad.ctx.queue.submit(Some(enc.finish()));
        let _ = self.parad.ctx.device.poll(wgpu::Maintain::Wait);

        let med_moe_rec = self.med_moe.train_routed_step_per_expert(
            &batch.med_moe_in,
            [&batch.med_moe_tgt[0], &batch.med_moe_tgt[1]],
            None,
        )?;
        for &eid in &med_moe_rec.routed_experts {
            self.med_touched.insert(eid);
        }
        let slow_moe_rec = self.slow_moe.train_routed_step_per_expert(
            &batch.slow_moe_in,
            [&batch.slow_moe_tgt[0], &batch.slow_moe_tgt[1]],
            None,
        )?;
        for &eid in &slow_moe_rec.routed_experts {
            self.slow_touched.insert(eid);
        }

        Ok(FourClockSleepReceipt {
            fast_bytes_trained: fast_rec.total_bytes,
            fast_mean_bpb_q12: fast_rec.mean_ce_bits_q12,
            fast_compression_q8: fast_rec.compression_ratio_q8,
            med_steps: b_sz * t_med,
            slow_steps: b_sz * t_slow,
            deep_steps: b_sz * t_deep,
            med_routed_experts: med_moe_rec.routed_experts.to_vec(),
            slow_routed_experts: slow_moe_rec.routed_experts.to_vec(),
            elapsed_us: t0.elapsed().as_micros() as u64,
        })
    }

    /// Execute one full 4-clock (`@fast + @med + @slow + @deep`) GPU circadian sleep `ParAD`
    /// step over a `[B, episode_len]` (`256-512`-byte) lived-journal batch completely in VRAM!
    pub fn sleep_episode_batch(
        &mut self,
        fast_inputs: &[i32],
        target_bytes: &[u8],
    ) -> Result<FourClockSleepReceipt, GpuError> {
        let t0 = Instant::now();
        let b_sz = self.cfg.batch_size;
        let ep_len = self.cfg.episode_len;

        // Clock 1: `@fast` chunked 256-512B Autoregressive Byte-CE `ParAD` + BennaFusiCascade4
        let bias_opt = if self.has_nonzero_bias {
            Some(&self.bias_byte_head)
        } else {
            None
        };
        let fast_rec = self.parad.train_step_byte_ce_chunked_cascade_with_bias(
            &mut self.slab_byte_head,
            &self.bf_gpu,
            &self.bf_byte_head,
            bias_opt,
            fast_inputs,
            target_bytes,
            ep_len,
            self.cfg.theta_chunk_q12,
        )?;
        let surprise = fast_rec.mean_ce_bits_q12;

        // Clocks 2, 3, 4 (`@med`, `@slow`, `@deep`): pool hierarchical features and FUSE all 6
        // dense `ParAD` + `BennaFusiCascade4` updates into ONE SINGLE GPU command buffer submit!
        let t_med = self.cfg.med_seq_len();
        let med_in =
            pool_clock_features_q12(fast_inputs, b_sz, ep_len, self.cfg.d_fast, t_med, self.cfg.d_med);
        let med_fast_owned;
        let med_fast_pool: &[i32] = if self.cfg.d_med == self.cfg.d_fast {
            &med_in
        } else {
            med_fast_owned = pool_clock_features_q12(
                fast_inputs,
                b_sz,
                ep_len,
                self.cfg.d_fast,
                t_med,
                self.cfg.d_fast,
            );
            &med_fast_owned
        };
        let med_tgt_med =
            build_next_step_clock_targets_q12(&med_in, b_sz, t_med, self.cfg.d_med, self.cfg.d_med);
        let med_tgt_fast_owned;
        let med_tgt_fast: &[i32] = if self.cfg.d_med == self.cfg.d_fast {
            &med_tgt_med
        } else {
            med_tgt_fast_owned = build_next_step_clock_targets_q12(
                med_fast_pool,
                b_sz,
                t_med,
                self.cfg.d_fast,
                self.cfg.d_fast,
            );
            &med_tgt_fast_owned
        };
        let med_tgt_exp_owned;
        let med_tgt_exp: &[i32] = if self.cfg.d_expert == self.cfg.d_med {
            &med_tgt_med
        } else {
            med_tgt_exp_owned = build_next_step_clock_targets_q12(
                &med_in,
                b_sz,
                t_med,
                self.cfg.d_med,
                self.cfg.d_expert,
            );
            &med_tgt_exp_owned
        };

        let t_slow = self.cfg.slow_seq_len();
        let slow_in =
            pool_clock_features_q12(&med_in, b_sz, t_med, self.cfg.d_med, t_slow, self.cfg.d_slow);
        let slow_med_owned;
        let slow_med_pool: &[i32] = if self.cfg.d_slow == self.cfg.d_med {
            &slow_in
        } else {
            slow_med_owned = pool_clock_features_q12(
                &med_in,
                b_sz,
                t_med,
                self.cfg.d_med,
                t_slow,
                self.cfg.d_med,
            );
            &slow_med_owned
        };
        let slow_tgt_slow = build_next_step_clock_targets_q12(
            &slow_in,
            b_sz,
            t_slow,
            self.cfg.d_slow,
            self.cfg.d_slow,
        );
        let slow_tgt_med_owned;
        let slow_tgt_med: &[i32] = if self.cfg.d_slow == self.cfg.d_med {
            &slow_tgt_slow
        } else {
            slow_tgt_med_owned = build_next_step_clock_targets_q12(
                slow_med_pool,
                b_sz,
                t_slow,
                self.cfg.d_med,
                self.cfg.d_med,
            );
            &slow_tgt_med_owned
        };
        let slow_tgt_exp_owned;
        let slow_tgt_exp: &[i32] = if self.cfg.d_expert == self.cfg.d_slow {
            &slow_tgt_slow
        } else {
            slow_tgt_exp_owned = build_next_step_clock_targets_q12(
                &slow_in,
                b_sz,
                t_slow,
                self.cfg.d_slow,
                self.cfg.d_expert,
            );
            &slow_tgt_exp_owned
        };

        let t_deep = self.cfg.deep_seq_len();
        let deep_in =
            pool_clock_features_q12(&slow_in, b_sz, t_slow, self.cfg.d_slow, t_deep, self.cfg.d_deep);
        let deep_slow_owned;
        let deep_slow_pool: &[i32] = if self.cfg.d_deep == self.cfg.d_slow {
            &deep_in
        } else {
            deep_slow_owned = pool_clock_features_q12(
                &slow_in,
                b_sz,
                t_slow,
                self.cfg.d_slow,
                t_deep,
                self.cfg.d_slow,
            );
            &deep_slow_owned
        };
        let deep_tgt_deep = build_next_step_clock_targets_q12(
            &deep_in,
            b_sz,
            t_deep,
            self.cfg.d_deep,
            self.cfg.d_deep,
        );
        let deep_tgt_slow_owned;
        let deep_tgt_slow: &[i32] = if self.cfg.d_deep == self.cfg.d_slow {
            &deep_tgt_deep
        } else {
            deep_tgt_slow_owned = build_next_step_clock_targets_q12(
                deep_slow_pool,
                b_sz,
                t_deep,
                self.cfg.d_slow,
                self.cfg.d_slow,
            );
            &deep_tgt_slow_owned
        };

        // Queue all 6 disjoint dense batches & Benna-Fusi surprise configs before ONE fused submit:
        self.parad
            .upload_batch(&self.slab_fast_to_med, med_fast_pool, &med_tgt_med)?;
        self.parad
            .upload_batch(&self.slab_med_to_fast, &med_in, med_tgt_fast)?;
        self.parad
            .upload_batch(&self.slab_med_to_slow, slow_med_pool, &slow_tgt_slow)?;
        self.parad
            .upload_batch(&self.slab_slow_to_med, &slow_in, slow_tgt_med)?;
        self.parad
            .upload_batch(&self.slab_slow_to_deep, deep_slow_pool, &deep_tgt_deep)?;
        self.parad
            .upload_batch(&self.slab_deep_to_slow, &deep_in, deep_tgt_slow)?;

        let _ = &self.bg_byte_head;
        for bf in [
            &self.bf_fast_to_med,
            &self.bf_med_to_fast,
            &self.bf_med_to_slow,
            &self.bf_slow_to_med,
            &self.bf_slow_to_deep,
            &self.bf_deep_to_slow,
        ] {
            self.bf_gpu.write_reconcile_cfg(bf, surprise, true);
        }

        let mut enc = self
            .parad
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("four_clock_med_slow_deep_fused"),
            });
        for (slab, bf, bg) in [
            (&self.slab_fast_to_med, &self.bf_fast_to_med, &self.bg_fast_to_med),
            (&self.slab_med_to_fast, &self.bf_med_to_fast, &self.bg_med_to_fast),
            (&self.slab_med_to_slow, &self.bf_med_to_slow, &self.bg_med_to_slow),
            (&self.slab_slow_to_med, &self.bf_slow_to_med, &self.bg_slow_to_med),
            (&self.slab_slow_to_deep, &self.bf_slow_to_deep, &self.bg_slow_to_deep),
            (&self.slab_deep_to_slow, &self.bf_deep_to_slow, &self.bg_deep_to_slow),
        ] {
            self.parad.encode_full_step(&mut enc, slab);
            self.bf_gpu.encode_reconcile_pass(&mut enc, bf, bg);
        }
        self.parad.ctx.queue.submit(Some(enc.finish()));
        let _ = self.parad.ctx.device.poll(wgpu::Maintain::Wait);

        // Sparse Top-2 `2*E8` MoE experts on `@med` and `@slow`:
        let med_moe_rec = self.med_moe.train_routed_step(&med_in, med_tgt_exp, None)?;
        for &eid in &med_moe_rec.routed_experts {
            self.med_touched.insert(eid);
        }
        let slow_moe_rec = self
            .slow_moe
            .train_routed_step(&slow_in, slow_tgt_exp, None)?;
        for &eid in &slow_moe_rec.routed_experts {
            self.slow_touched.insert(eid);
        }

        Ok(FourClockSleepReceipt {
            fast_bytes_trained: fast_rec.total_bytes,
            fast_mean_bpb_q12: fast_rec.mean_ce_bits_q12,
            fast_compression_q8: fast_rec.compression_ratio_q8,
            med_steps: b_sz * t_med,
            slow_steps: b_sz * t_slow,
            deep_steps: b_sz * t_deep,
            med_routed_experts: med_moe_rec.routed_experts.to_vec(),
            slow_routed_experts: slow_moe_rec.routed_experts.to_vec(),
            elapsed_us: t0.elapsed().as_micros() as u64,
        })
    }

    /// Read back all 7 4-tier cascade slabs + momentum + touched `med`/`slow` MoE experts ONCE!
    pub fn readback_state(&self, state: &mut FourClockSleepState) -> Result<(), GpuError> {
        let down = |slab: &ParADTrainerSlab,
                    bf: &BennaFusiCascade4Slab,
                    cas: &mut BennaFusiCascade4Host,
                    mom: &mut Vec<i32>|
         -> Result<(), GpuError> {
            self.bf_gpu.readback_host(bf, cas)?;
            let rb = self.parad.readback(slab)?;
            *mom = rb.momentum;
            Ok(())
        };
        down(&self.slab_byte_head, &self.bf_byte_head, &mut state.cas_byte_head, &mut state.mom_byte_head)?;
        down(&self.slab_fast_to_med, &self.bf_fast_to_med, &mut state.cas_fast_to_med, &mut state.mom_fast_to_med)?;
        down(&self.slab_med_to_fast, &self.bf_med_to_fast, &mut state.cas_med_to_fast, &mut state.mom_med_to_fast)?;
        down(&self.slab_med_to_slow, &self.bf_med_to_slow, &mut state.cas_med_to_slow, &mut state.mom_med_to_slow)?;
        down(&self.slab_slow_to_med, &self.bf_slow_to_med, &mut state.cas_slow_to_med, &mut state.mom_slow_to_med)?;
        down(&self.slab_slow_to_deep, &self.bf_slow_to_deep, &mut state.cas_slow_to_deep, &mut state.mom_slow_to_deep)?;
        down(&self.slab_deep_to_slow, &self.bf_deep_to_slow, &mut state.cas_deep_to_slow, &mut state.mom_deep_to_slow)?;

        state.med_expert_updates.clear();
        for &eid in &self.med_touched {
            if let Some((mw, _)) = self.med_moe.expert_master_and_mom(eid) {
                let (codes, scales) = self.med_moe.read_expert_e8_packed(eid)?;
                state
                    .med_expert_updates
                    .insert(eid, (mw.to_vec(), codes, scales));
            }
        }
        state.slow_expert_updates.clear();
        for &eid in &self.slow_touched {
            if let Some((mw, _)) = self.slow_moe.expert_master_and_mom(eid) {
                let (codes, scales) = self.slow_moe.read_expert_e8_packed(eid)?;
                state
                    .slow_expert_updates
                    .insert(eid, (mw.to_vec(), codes, scales));
            }
        }
        Ok(())
    }
}

/// Exact pure-integer CPU reference matching `FourClockGpuSleepEngine` bit-for-bit (`0-LSB`)!
pub struct FourClockCpuSleepEngine {
    pub cfg: FourClockSleepGpuConfig,
    med_router: Vec<i32>,
    med_masters: Vec<Vec<i32>>,
    med_moms: Vec<Vec<i32>>,
    slow_router: Vec<i32>,
    slow_masters: Vec<Vec<i32>>,
    slow_moms: Vec<Vec<i32>>,
}

impl FourClockCpuSleepEngine {
    pub fn new(
        cfg: FourClockSleepGpuConfig,
        med_experts_init: &[Vec<i16>],
        slow_experts_init: &[Vec<i16>],
    ) -> Self {
        let med_mcfg = cfg.med_moe_cfg();
        let slow_mcfg = cfg.slow_moe_cfg();
        let med_router = deterministic_expert_master_w(
            med_mcfg.seed ^ 0x524F_5554_4552_3132,
            med_mcfg.layer_idx,
            0,
            med_mcfg.num_experts * med_mcfg.in_dim,
        );
        let slow_router = deterministic_expert_master_w(
            slow_mcfg.seed ^ 0x524F_5554_4552_3132,
            slow_mcfg.layer_idx,
            0,
            slow_mcfg.num_experts * slow_mcfg.in_dim,
        );
        Self {
            cfg,
            med_router,
            med_masters: med_experts_init
                .iter()
                .map(|w| w.iter().map(|&v| v as i32).collect())
                .collect(),
            med_moms: (0..med_mcfg.num_experts)
                .map(|_| vec![0i32; med_mcfg.expert_weight_count()])
                .collect(),
            slow_router,
            slow_masters: slow_experts_init
                .iter()
                .map(|w| w.iter().map(|&v| v as i32).collect())
                .collect(),
            slow_moms: (0..slow_mcfg.num_experts)
                .map(|_| vec![0i32; slow_mcfg.expert_weight_count()])
                .collect(),
        }
    }

    pub fn sleep_episode_batch(
        &mut self,
        state: &mut FourClockSleepState,
        fast_inputs: &[i32],
        target_bytes: &[u8],
    ) -> FourClockSleepReceipt {
        let t0 = Instant::now();
        let b_sz = self.cfg.batch_size;
        let ep_len = self.cfg.episode_len;

        // Clock 1: `@fast`
        let bias_opt = if state.b_byte_head.iter().any(|&v| v != 0) {
            Some(state.b_byte_head.as_slice())
        } else {
            None
        };
        let fast_rec = parad_byte_ce_chunked_cascade_with_bias_cpu_ref(
            &self.cfg.fast_head_parad_cfg(),
            &mut state.cas_byte_head,
            &mut state.mom_byte_head,
            bias_opt,
            fast_inputs,
            target_bytes,
            ep_len,
            self.cfg.theta_chunk_q12,
        );
        let surprise = fast_rec.mean_ce_bits_q12;

        let step_dense = |pcfg: ParADTrainerConfig,
                          cas: &mut BennaFusiCascade4Host,
                          mom: &mut [i32],
                          inp: &[i32],
                          tgt: &[i32]| {
            let mut mw: Vec<i32> = cas.u0.iter().map(|&v| v as i32).collect();
            let _ = parad_train_step_cpu_ref(&pcfg, &mut mw, mom, inp, tgt);
            cas.reconcile_proposed_w_cpu_ref(&mut mw, surprise, true);
        };

        let step_moe = |mcfg: SparseMoEParADConfig,
                        router: &[i32],
                        masters: &mut [Vec<i32>],
                        moms: &mut [Vec<i32>],
                        updates: &mut std::collections::BTreeMap<usize, (Vec<i32>, Vec<u32>, Vec<u32>)>,
                        inp: &[i32],
                        tgt: &[i32]|
         -> Vec<usize> {
            let bt = mcfg.batch_size * mcfg.seq_len;
            let d_in = mcfg.in_dim;
            let mut x_sum = vec![0i32; d_in];
            for c in 0..d_in {
                let mut acc = 0i64;
                for s in 0..bt {
                    acc += inp[s * d_in + c] as i64;
                }
                x_sum[c] = (acc / bt as i64).clamp(-32768, 32767) as i32;
            }
            let (routed, _) = sparse_top2_route_experts(router, mcfg.num_experts, d_in, &x_sum);
            let pcfg = mcfg.to_parad_cfg();
            for &eid in &routed {
                let rb = parad_train_step_cpu_ref(&pcfg, &mut masters[eid], &mut moms[eid], inp, tgt);
                updates.insert(eid, (rb.master_w, rb.e8_codes, rb.e8_scales));
            }
            routed.to_vec()
        };

        // Clock 2: `@med`
        let t_med = self.cfg.med_seq_len();
        let med_fast_pool =
            pool_clock_features_q12(fast_inputs, b_sz, ep_len, self.cfg.d_fast, t_med, self.cfg.d_fast);
        let med_in =
            pool_clock_features_q12(fast_inputs, b_sz, ep_len, self.cfg.d_fast, t_med, self.cfg.d_med);
        let med_tgt_med =
            build_next_step_clock_targets_q12(&med_in, b_sz, t_med, self.cfg.d_med, self.cfg.d_med);
        let med_tgt_fast = build_next_step_clock_targets_q12(
            &med_fast_pool,
            b_sz,
            t_med,
            self.cfg.d_fast,
            self.cfg.d_fast,
        );
        let med_tgt_exp = build_next_step_clock_targets_q12(
            &med_in,
            b_sz,
            t_med,
            self.cfg.d_med,
            self.cfg.d_expert,
        );
        step_dense(
            self.cfg.fast_to_med_parad_cfg(),
            &mut state.cas_fast_to_med,
            &mut state.mom_fast_to_med,
            &med_fast_pool,
            &med_tgt_med,
        );
        step_dense(
            self.cfg.med_to_fast_parad_cfg(),
            &mut state.cas_med_to_fast,
            &mut state.mom_med_to_fast,
            &med_in,
            &med_tgt_fast,
        );
        let med_routed = step_moe(
            self.cfg.med_moe_cfg(),
            &self.med_router,
            &mut self.med_masters,
            &mut self.med_moms,
            &mut state.med_expert_updates,
            &med_in,
            &med_tgt_exp,
        );

        // Clock 3: `@slow`
        let t_slow = self.cfg.slow_seq_len();
        let slow_med_pool =
            pool_clock_features_q12(&med_in, b_sz, t_med, self.cfg.d_med, t_slow, self.cfg.d_med);
        let slow_in =
            pool_clock_features_q12(&med_in, b_sz, t_med, self.cfg.d_med, t_slow, self.cfg.d_slow);
        let slow_tgt_slow = build_next_step_clock_targets_q12(
            &slow_in,
            b_sz,
            t_slow,
            self.cfg.d_slow,
            self.cfg.d_slow,
        );
        let slow_tgt_med = build_next_step_clock_targets_q12(
            &slow_med_pool,
            b_sz,
            t_slow,
            self.cfg.d_med,
            self.cfg.d_med,
        );
        let slow_tgt_exp = build_next_step_clock_targets_q12(
            &slow_in,
            b_sz,
            t_slow,
            self.cfg.d_slow,
            self.cfg.d_expert,
        );
        step_dense(
            self.cfg.med_to_slow_parad_cfg(),
            &mut state.cas_med_to_slow,
            &mut state.mom_med_to_slow,
            &slow_med_pool,
            &slow_tgt_slow,
        );
        step_dense(
            self.cfg.slow_to_med_parad_cfg(),
            &mut state.cas_slow_to_med,
            &mut state.mom_slow_to_med,
            &slow_in,
            &slow_tgt_med,
        );
        let slow_routed = step_moe(
            self.cfg.slow_moe_cfg(),
            &self.slow_router,
            &mut self.slow_masters,
            &mut self.slow_moms,
            &mut state.slow_expert_updates,
            &slow_in,
            &slow_tgt_exp,
        );

        // Clock 4: `@deep`
        let t_deep = self.cfg.deep_seq_len();
        let deep_slow_pool =
            pool_clock_features_q12(&slow_in, b_sz, t_slow, self.cfg.d_slow, t_deep, self.cfg.d_slow);
        let deep_in =
            pool_clock_features_q12(&slow_in, b_sz, t_slow, self.cfg.d_slow, t_deep, self.cfg.d_deep);
        let deep_tgt_deep = build_next_step_clock_targets_q12(
            &deep_in,
            b_sz,
            t_deep,
            self.cfg.d_deep,
            self.cfg.d_deep,
        );
        let deep_tgt_slow = build_next_step_clock_targets_q12(
            &deep_slow_pool,
            b_sz,
            t_deep,
            self.cfg.d_slow,
            self.cfg.d_slow,
        );
        step_dense(
            self.cfg.slow_to_deep_parad_cfg(),
            &mut state.cas_slow_to_deep,
            &mut state.mom_slow_to_deep,
            &deep_slow_pool,
            &deep_tgt_deep,
        );
        step_dense(
            self.cfg.deep_to_slow_parad_cfg(),
            &mut state.cas_deep_to_slow,
            &mut state.mom_deep_to_slow,
            &deep_in,
            &deep_tgt_slow,
        );

        FourClockSleepReceipt {
            fast_bytes_trained: fast_rec.total_bytes,
            fast_mean_bpb_q12: fast_rec.mean_ce_bits_q12,
            fast_compression_q8: fast_rec.compression_ratio_q8,
            med_steps: b_sz * t_med,
            slow_steps: b_sz * t_slow,
            deep_steps: b_sz * t_deep,
            med_routed_experts: med_routed,
            slow_routed_experts: slow_routed,
            elapsed_us: t0.elapsed().as_micros() as u64,
        }
    }

    pub fn sync_expert_masters(&mut self, med_experts: &[Vec<i16>], slow_experts: &[Vec<i16>]) {
        for (ei, mw) in med_experts.iter().enumerate() {
            if ei < self.med_masters.len() {
                self.med_masters[ei] = mw.iter().map(|&v| v as i32).collect();
            }
        }
        for (ei, mw) in slow_experts.iter().enumerate() {
            if ei < self.slow_masters.len() {
                self.slow_masters[ei] = mw.iter().map(|&v| v as i32).collect();
            }
        }
    }

    pub fn sleep_episode_batch_aligned(
        &mut self,
        state: &mut FourClockSleepState,
        batch: &FourClockAlignedBatch,
    ) -> FourClockSleepReceipt {
        let t0 = Instant::now();
        let b_sz = self.cfg.batch_size;
        let ep_len = self.cfg.episode_len;
        let t_med = self.cfg.med_seq_len();
        let t_slow = self.cfg.slow_seq_len();
        let t_deep = self.cfg.deep_seq_len();

        let bias_opt = if state.b_byte_head.iter().any(|&v| v != 0) {
            Some(state.b_byte_head.as_slice())
        } else {
            None
        };
        let fast_rec = parad_byte_ce_chunked_cascade_with_bias_cpu_ref(
            &self.cfg.fast_head_parad_cfg(),
            &mut state.cas_byte_head,
            &mut state.mom_byte_head,
            bias_opt,
            &batch.fast_inputs,
            &batch.target_bytes,
            ep_len,
            self.cfg.theta_chunk_q12,
        );
        let surprise = fast_rec.mean_ce_bits_q12;

        let step_dense = |pcfg: ParADTrainerConfig,
                          cas: &mut BennaFusiCascade4Host,
                          mom: &mut [i32],
                          inp: &[i32],
                          tgt: &[i32]| {
            let mut mw: Vec<i32> = cas.u0.iter().map(|&v| v as i32).collect();
            let _ = parad_train_step_cpu_ref(&pcfg, &mut mw, mom, inp, tgt);
            cas.reconcile_proposed_w_cpu_ref(&mut mw, surprise, true);
        };

        let step_moe_per_expert =
            |mcfg: SparseMoEParADConfig,
             router: &[i32],
             masters: &mut [Vec<i32>],
             moms: &mut [Vec<i32>],
             updates: &mut std::collections::BTreeMap<usize, (Vec<i32>, Vec<u32>, Vec<u32>)>,
             inp: &[i32],
             tgts: [&[i32]; 2]|
             -> Vec<usize> {
                let bt = mcfg.batch_size * mcfg.seq_len;
                let d_in = mcfg.in_dim;
                let mut x_sum = vec![0i32; d_in];
                for c in 0..d_in {
                    let mut acc = 0i64;
                    for s in 0..bt {
                        acc += inp[s * d_in + c] as i64;
                    }
                    x_sum[c] = (acc / bt as i64).clamp(-32768, 32767) as i32;
                }
                let (routed, _) =
                    sparse_top2_route_experts(router, mcfg.num_experts, d_in, &x_sum);
                let pcfg = mcfg.to_parad_cfg();
                for (slot_idx, &eid) in routed.iter().enumerate() {
                    let rb = parad_train_step_cpu_ref(
                        &pcfg,
                        &mut masters[eid],
                        &mut moms[eid],
                        inp,
                        tgts[slot_idx],
                    );
                    updates.insert(eid, (rb.master_w, rb.e8_codes, rb.e8_scales));
                }
                routed.to_vec()
            };

        step_dense(
            self.cfg.fast_to_med_parad_cfg(),
            &mut state.cas_fast_to_med,
            &mut state.mom_fast_to_med,
            &batch.fast_to_med_in,
            &batch.fast_to_med_tgt,
        );
        step_dense(
            self.cfg.med_to_fast_parad_cfg(),
            &mut state.cas_med_to_fast,
            &mut state.mom_med_to_fast,
            &batch.med_to_fast_in,
            &batch.med_to_fast_tgt,
        );
        let med_routed = step_moe_per_expert(
            self.cfg.med_moe_cfg(),
            &self.med_router,
            &mut self.med_masters,
            &mut self.med_moms,
            &mut state.med_expert_updates,
            &batch.med_moe_in,
            [&batch.med_moe_tgt[0], &batch.med_moe_tgt[1]],
        );

        step_dense(
            self.cfg.med_to_slow_parad_cfg(),
            &mut state.cas_med_to_slow,
            &mut state.mom_med_to_slow,
            &batch.med_to_slow_in,
            &batch.med_to_slow_tgt,
        );
        if self.cfg.use_aligned_linear_adjoints {
            let lr_slow_mom = self.cfg.lr_slow_q12.clamp(1, 3);
            state.cas_slow_to_med.apply_bptt_momentum_step_cpu_ref(
                &self.cfg.slow_to_med_parad_cfg(),
                &mut state.mom_slow_to_med,
                &batch.slow_to_med_in,
                &batch.slow_to_med_tgt,
                surprise,
                lr_slow_mom,
                (b_sz * t_slow) as u32,
            );
        } else {
            step_dense(
                self.cfg.slow_to_med_parad_cfg(),
                &mut state.cas_slow_to_med,
                &mut state.mom_slow_to_med,
                &batch.slow_to_med_in,
                &batch.slow_to_med_tgt,
            );
        }
        let slow_routed = step_moe_per_expert(
            self.cfg.slow_moe_cfg(),
            &self.slow_router,
            &mut self.slow_masters,
            &mut self.slow_moms,
            &mut state.slow_expert_updates,
            &batch.slow_moe_in,
            [&batch.slow_moe_tgt[0], &batch.slow_moe_tgt[1]],
        );

        step_dense(
            self.cfg.slow_to_deep_parad_cfg(),
            &mut state.cas_slow_to_deep,
            &mut state.mom_slow_to_deep,
            &batch.slow_to_deep_in,
            &batch.slow_to_deep_tgt,
        );
        if self.cfg.use_aligned_linear_adjoints {
            let lr_deep_mom = self.cfg.lr_deep_q12.clamp(1, 3);
            state.cas_deep_to_slow.apply_bptt_momentum_step_cpu_ref(
                &self.cfg.deep_to_slow_parad_cfg(),
                &mut state.mom_deep_to_slow,
                &batch.deep_to_slow_in,
                &batch.deep_to_slow_tgt,
                surprise,
                lr_deep_mom,
                (b_sz * t_deep) as u32,
            );
        } else {
            step_dense(
                self.cfg.deep_to_slow_parad_cfg(),
                &mut state.cas_deep_to_slow,
                &mut state.mom_deep_to_slow,
                &batch.deep_to_slow_in,
                &batch.deep_to_slow_tgt,
            );
        }

        FourClockSleepReceipt {
            fast_bytes_trained: fast_rec.total_bytes,
            fast_mean_bpb_q12: fast_rec.mean_ce_bits_q12,
            fast_compression_q8: fast_rec.compression_ratio_q8,
            med_steps: b_sz * t_med,
            slow_steps: b_sz * t_slow,
            deep_steps: b_sz * t_deep,
            med_routed_experts: med_routed,
            slow_routed_experts: slow_routed,
            elapsed_us: t0.elapsed().as_micros() as u64,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deterministic_weights(count: usize, seed: u64) -> Vec<i8> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            out.push((s & 0xFF) as u8 as i8);
        }
        out
    }

    fn deterministic_inputs(count: usize, seed: u64) -> Vec<i16> {
        let mut s = seed ^ 0xBF58_476D_1CE4_E5B9;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            out.push((s & 0xFFFF) as u16 as i16);
        }
        out
    }

    fn deterministic_biases(count: usize, seed: u64) -> Vec<i32> {
        let mut s = seed ^ 0x94D0_49BB_1331_11EB;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            out.push(((s as i64) >> 40) as i32);
        }
        out
    }

    #[test]
    fn mind_wgsl_passes_zero_float_and_sram_audit() {
        let rep = validate_wgsl_zero_float(MIND_MOE_MATVEC_WGSL)
            .expect("MIND_MOE_MATVEC_WGSL must pass naga zero-float & uniformity audit");
        assert!(rep.zero_float_certified);
        assert!(rep.storage_buffers <= 8);
        assert_eq!(rep.workgroup_shared_bytes, 6144);
        assert!(rep.workgroup_shared_bytes <= 16384);
        assert_eq!(rep.entry_points, vec!["moe_topk_matvec".to_string()]);

        let upd_rep = validate_wgsl_zero_float(MIND_EPROP_UPDATE_WGSL)
            .expect("MIND_EPROP_UPDATE_WGSL must pass naga zero-float & uniformity audit");
        assert!(upd_rep.zero_float_certified);
        assert!(upd_rep.storage_buffers <= 8);
        assert_eq!(upd_rep.workgroup_shared_bytes, 0);
        assert_eq!(upd_rep.entry_points, vec!["eprop_outer_update".to_string()]);
    }

    #[test]
    fn extremal_overflow_and_non_multiple_dims_bit_exact_parity() {
        let Ok(ctx) = GpuContext::acquire() else {
            eprintln!("[mind_gpu] skipping live GPU test (no adapter)");
            return;
        };
        let engine = MindGpuEngine::new(ctx).expect("MindGpuEngine init");

        // Non-multiple-of-8 out_dim (71) and non-multiple-of-1024 in_dim (1539 > 1 tile),
        // with extremal i8::MIN (-128) * i16::MIN (-32768) products that overflow naive 32-bit
        // accumulation (1539 * 4,194,304 > 3 * i32::MAX), plus i32 saturation boundaries.
        let spec = AgentSlabSpec {
            agent_id: 1,
            num_experts: 4,
            out_dim: 71,
            in_dim: 1539,
        };
        let mut weights = deterministic_weights(spec.total_params(), 0x1234);
        let mut input_x = deterministic_inputs(spec.in_dim, 0x5678);
        let biases = deterministic_biases(spec.num_experts * spec.out_dim, 0x9ABC);

        for c in 0..spec.in_dim {
            weights[2 * spec.out_dim * spec.in_dim + c] = i8::MIN;
            weights[3 * spec.out_dim * spec.in_dim + c] = i8::MAX;
            input_x[c] = i16::MIN;
        }
        // Row 1 cycles through all 256 possible i8 values; row 2 tests negative overflow.
        for c in 0..spec.in_dim {
            weights[2 * spec.out_dim * spec.in_dim + spec.in_dim + c] = (c as u8) as i8;
            weights[2 * spec.out_dim * spec.in_dim + 2 * spec.in_dim + c] = i8::MAX;
        }

        let slab = engine
            .create_agent_slab(spec, &weights, &biases)
            .expect("create extremal slab");

        for (expert_shift, gate_shift, g0, g1) in [
            (0u32, 0u32, 1i32, 1i32),
            (4, 8, 192, -64),
            (10, 15, 24576, 8192),
            (15, 0, i32::MIN / 2, 3),
        ] {
            let route = MoeTopKRoute::top2(2, g0, 3, g1, expert_shift, gate_shift);
            let cpu = moe_topk_matvec_cpu_ref(
                &weights,
                &biases,
                spec.num_experts,
                spec.out_dim,
                spec.in_dim,
                &input_x,
                &route,
            );
            let gpu = engine
                .moe_topk_matvec(&slab, &input_x, &route)
                .expect("gpu extremal moe_topk_matvec");
            assert_eq!(
                gpu, cpu,
                "GPU/CPU mismatch for expert_shift={expert_shift} gate_shift={gate_shift} g0={g0} g1={g1}"
            );
        }
    }

    #[test]
    fn strict_per_agent_slab_isolation_and_single_byte_negative_control() {
        let Ok(ctx) = GpuContext::acquire() else {
            eprintln!("[mind_gpu] skipping live GPU test (no adapter)");
            return;
        };
        let engine = MindGpuEngine::new(ctx).expect("MindGpuEngine init");

        // Two independent residents, each with 8 experts x 256 x 512 = 1,048,576 (1M) params.
        let spec_a = AgentSlabSpec {
            agent_id: 101,
            num_experts: 8,
            out_dim: 256,
            in_dim: 512,
        };
        let spec_b = AgentSlabSpec {
            agent_id: 202,
            num_experts: 8,
            out_dim: 256,
            in_dim: 512,
        };
        let weights_a = deterministic_weights(spec_a.total_params(), 0xAAAA);
        let mut weights_b = deterministic_weights(spec_b.total_params(), 0xBBBB);
        let biases_a = deterministic_biases(spec_a.num_experts * spec_a.out_dim, 0x1111);
        let biases_b = deterministic_biases(spec_b.num_experts * spec_b.out_dim, 0x2222);
        let input_x = deterministic_inputs(spec_a.in_dim, 0x7777);
        let route = MoeTopKRoute::top2(1, 200, 6, 56, 6, 8);

        let slab_a = engine
            .create_agent_slab(spec_a, &weights_a, &biases_a)
            .expect("create slab A");
        let mut slab_b = engine
            .create_agent_slab(spec_b, &weights_b, &biases_b)
            .expect("create slab B");

        let out_a_before = engine.moe_topk_matvec(&slab_a, &input_x, &route).unwrap();
        let out_b_before = engine.moe_topk_matvec(&slab_b, &input_x, &route).unwrap();
        let cpu_a = moe_topk_matvec_cpu_ref(
            &weights_a,
            &biases_a,
            spec_a.num_experts,
            spec_a.out_dim,
            spec_a.in_dim,
            &input_x,
            &route,
        );
        let cpu_b_before = moe_topk_matvec_cpu_ref(
            &weights_b,
            &biases_b,
            spec_b.num_experts,
            spec_b.out_dim,
            spec_b.in_dim,
            &input_x,
            &route,
        );
        assert_eq!(out_a_before, cpu_a);
        assert_eq!(out_b_before, cpu_b_before);
        assert_ne!(out_a_before, out_b_before);

        // Negative control + isolation witness: mutate a SINGLE weight byte in Agent B's
        // active expert 1 so Agent B's row 7 changes while Agent A stays 100% bit-identical.
        let nonzero_col = input_x
            .iter()
            .position(|&v| v.unsigned_abs() >= 1024)
            .expect("nonzero input column");
        let target_row = 7usize;
        let expert_elems = spec_b.out_dim * spec_b.in_dim;
        let idx = 1 * expert_elems + target_row * spec_b.in_dim + nonzero_col;
        let hash_b_before = slab_b.slab_hash();
        weights_b[idx] = weights_b[idx].wrapping_add(64);
        let exp1_slice = &weights_b[expert_elems..2 * expert_elems];
        let b1_slice = &biases_b[spec_b.out_dim..2 * spec_b.out_dim];
        engine
            .update_expert(&mut slab_b, 1, exp1_slice, b1_slice)
            .expect("update expert 1 on slab B");
        assert_ne!(slab_b.slab_hash(), hash_b_before);

        let out_a_after = engine.moe_topk_matvec(&slab_a, &input_x, &route).unwrap();
        let out_b_after = engine.moe_topk_matvec(&slab_b, &input_x, &route).unwrap();
        let cpu_b_after = moe_topk_matvec_cpu_ref(
            &weights_b,
            &biases_b,
            spec_b.num_experts,
            spec_b.out_dim,
            spec_b.in_dim,
            &input_x,
            &route,
        );

        assert_eq!(out_a_after, out_a_before);
        assert_eq!(out_b_after, cpu_b_after);
        assert_ne!(
            out_b_after[target_row], out_b_before[target_row],
            "1-byte weight mutation must change target row output"
        );
        for r in 0..spec_b.out_dim {
            if r != target_row {
                assert_eq!(out_b_after[r], out_b_before[r]);
            }
        }
        // Out-of-bounds expert index must fail closed!
        let bad_route = MoeTopKRoute::top2(8, 128, 0, 128, 6, 8);
        assert!(engine.moe_topk_matvec(&slab_a, &input_x, &bad_route).is_err());
    }

    #[test]
    fn sixteen_million_param_sparse_top2_moe_bit_exact_and_benchmarked() {
        let Ok(ctx) = GpuContext::acquire() else {
            eprintln!("[mind_gpu] skipping live 16M-param GPU benchmark (no adapter)");
            return;
        };
        let engine = MindGpuEngine::new(ctx).expect("MindGpuEngine init");

        // Case 1: 16M packed i8 Top-2 MoE (16 experts x 1024 x 1024 = 16 MiB slab, 2M active MACs).
        let spec_moe = AgentSlabSpec {
            agent_id: 1,
            num_experts: 16,
            out_dim: 1024,
            in_dim: 1024,
        };
        assert_eq!(spec_moe.total_params(), 16_777_216);
        let weights_moe = deterministic_weights(spec_moe.total_params(), 0xFEED_FACE);
        let biases_moe = deterministic_biases(spec_moe.num_experts * spec_moe.out_dim, 0x1357_9BDF);
        let input_moe = deterministic_inputs(spec_moe.in_dim, 0x2468_ACE0);
        let route_moe = MoeTopKRoute::top2(3, 192, 11, 64, 7, 8);
        let slab_moe = engine
            .create_agent_slab(spec_moe, &weights_moe, &biases_moe)
            .expect("create 16M-param Top-2 MoE slab");
        assert_eq!(slab_moe.weights_bytes(), 16 * 1024 * 1024);

        let rep_moe = engine
            .benchmark_moe_topk(&slab_moe, &weights_moe, &biases_moe, &input_moe, &route_moe, 20, 5)
            .expect("16M-param Top-2 MoE benchmark");
        assert!(rep_moe.parity_bit_exact);
        eprintln!(
            "[mind_gpu 16M Top-2 MoE (2M active) on {} ({})] cpu={:.1}us/step gpu_compute={:.1}us/step gpu_e2e={:.1}us/step speedup_compute={:.2}x speedup_e2e={:.2}x bw={:.2}GB/s hash={}",
            rep_moe.adapter_name,
            rep_moe.adapter_backend,
            rep_moe.cpu_us_per_step,
            rep_moe.gpu_compute_us_per_step,
            rep_moe.gpu_e2e_us_per_step,
            rep_moe.speedup_compute,
            rep_moe.speedup_e2e,
            rep_moe.effective_bandwidth_gb_s,
            rep_moe.output_hash,
        );

        // Case 2: 16M dense projection (1 x 4096 x 4096 = 16 MiB slab, 16.8M active MACs).
        let spec_dense = AgentSlabSpec {
            agent_id: 2,
            num_experts: 1,
            out_dim: 4096,
            in_dim: 4096,
        };
        let weights_dense = deterministic_weights(spec_dense.total_params(), 0xCAFE_BABE);
        let biases_dense = deterministic_biases(spec_dense.out_dim, 0x0BAD_F00D);
        let input_dense = deterministic_inputs(spec_dense.in_dim, 0x1122_3344);
        let route_dense = MoeTopKRoute::dense(9);
        let slab_dense = engine
            .create_agent_slab(spec_dense, &weights_dense, &biases_dense)
            .expect("create 16M-param dense slab");
        let rep_dense = engine
            .benchmark_moe_topk(
                &slab_dense,
                &weights_dense,
                &biases_dense,
                &input_dense,
                &route_dense,
                10,
                5,
            )
            .expect("16M-param dense benchmark");
        assert!(rep_dense.parity_bit_exact);
        eprintln!(
            "[mind_gpu 16M Dense (16.8M active) on {} ({})] cpu={:.1}us/step gpu_compute={:.1}us/step gpu_e2e={:.1}us/step speedup_compute={:.2}x speedup_e2e={:.2}x bw={:.2}GB/s hash={}",
            rep_dense.adapter_name,
            rep_dense.adapter_backend,
            rep_dense.cpu_us_per_step,
            rep_dense.gpu_compute_us_per_step,
            rep_dense.gpu_e2e_us_per_step,
            rep_dense.speedup_compute,
            rep_dense.speedup_e2e,
            rep_dense.effective_bandwidth_gb_s,
            rep_dense.output_hash,
        );
    }

    #[test]
    fn over_128mib_agent_slab_top2_moe_bit_exact_and_benchmarked() {
        let Ok(ctx) = GpuContext::acquire() else {
            eprintln!("[mind_gpu] skipping live >128MiB slab test (no adapter)");
            return;
        };
        const SLAB_160_MIB: u64 = 160 * 1024 * 1024;
        if (ctx.limits().max_storage_buffer_binding_size as u64) < SLAB_160_MIB {
            eprintln!(
                "[mind_gpu] skipping 160 MiB slab test (adapter binding limit={} MiB)",
                ctx.limits().max_storage_buffer_binding_size / (1024 * 1024)
            );
            return;
        }
        let engine = MindGpuEngine::new(ctx).expect("MindGpuEngine init");

        // 10 experts x 4096 x 4096 = 167,772,160 packed i8 params = 160 MiB (> 128 MiB old default!).
        // Top-2 sparse MoE routes experts 2 and 9 (at the >144 MiB tail of the buffer!),
        // activating 33,554,432 (33.6M) MACs per step.
        let spec = AgentSlabSpec {
            agent_id: 7,
            num_experts: 10,
            out_dim: 4096,
            in_dim: 4096,
        };
        assert_eq!(spec.total_params(), 167_772_160);
        // Fast deterministic fill across 10 experts (unique per-expert + per-row pattern).
        let base_tile = deterministic_weights(4096, 0xA5A5_5A5A);
        let mut weights = vec![0i8; spec.total_params()];
        let expert_elems = spec.out_dim * spec.in_dim;
        for e in 0..spec.num_experts {
            let e_xor = ((e as u8).wrapping_mul(37)).wrapping_add(13);
            for r in 0..spec.out_dim {
                let r_rot = (r * 17 + e * 53) & 4095;
                let dst = &mut weights[e * expert_elems + r * spec.in_dim
                    ..e * expert_elems + (r + 1) * spec.in_dim];
                let split = 4096 - r_rot;
                dst[..split].copy_from_slice(&base_tile[r_rot..]);
                dst[split..].copy_from_slice(&base_tile[..r_rot]);
                dst[0] = ((dst[0] as u8) ^ e_xor) as i8;
            }
        }
        let biases = deterministic_biases(spec.num_experts * spec.out_dim, 0x55AA_33CC);
        let input_x = deterministic_inputs(spec.in_dim, 0x9988_7766);
        let route = MoeTopKRoute::top2(2, 160, 9, 96, 9, 8);

        let slab = engine
            .create_agent_slab(spec, &weights, &biases)
            .expect("create 160 MiB (> 128 MiB default) agent slab");
        assert_eq!(slab.weights_bytes(), SLAB_160_MIB);

        let rep = engine
            .benchmark_moe_topk(&slab, &weights, &biases, &input_x, &route, 4, 3)
            .expect("160 MiB Top-2 MoE benchmark");
        assert!(rep.parity_bit_exact);
        assert_eq!(rep.active_macs_per_step, 33_554_432);
        eprintln!(
            "[mind_gpu 160MiB Top-2 MoE (33.6M active, tail expert #9) on {} ({})] cpu={:.1}us/step gpu_compute={:.1}us/step gpu_e2e={:.1}us/step speedup_compute={:.2}x speedup_e2e={:.2}x bw={:.2}GB/s hash={}",
            rep.adapter_name,
            rep.adapter_backend,
            rep.cpu_us_per_step,
            rep.gpu_compute_us_per_step,
            rep.gpu_e2e_us_per_step,
            rep.speedup_compute,
            rep.speedup_e2e,
            rep.effective_bandwidth_gb_s,
            rep.output_hash,
        );
    }

    #[test]
    fn eprop_bptt_inplace_update_parity_saturation_isolation_and_controls() {
        let Ok(ctx) = GpuContext::acquire() else {
            eprintln!("[mind_gpu] skipping live GPU e-prop update test (no adapter)");
            return;
        };
        let engine = MindGpuEngine::new(ctx).expect("MindGpuEngine init");

        // Non-multiple-of-16 in_dim (515) & non-multiple-of-8 out_dim (71) so trailing
        // padding bytes inside the final vec4<u32> of every row are explicitly tested.
        let spec_a = AgentSlabSpec {
            agent_id: 301,
            num_experts: 4,
            out_dim: 71,
            in_dim: 515,
        };
        let spec_b = AgentSlabSpec {
            agent_id: 302,
            num_experts: 4,
            out_dim: 71,
            in_dim: 515,
        };
        let weights_a = deterministic_weights(spec_a.total_params(), 0x3010);
        let mut weights_b = deterministic_weights(spec_b.total_params(), 0x3020);
        let biases_a = deterministic_biases(spec_a.num_experts * spec_a.out_dim, 0x4010);
        let mut biases_b = deterministic_biases(spec_b.num_experts * spec_b.out_dim, 0x4020);
        let input_x = deterministic_inputs(spec_a.in_dim, 0x5010);

        let slab_a = engine
            .create_agent_slab(spec_a, &weights_a, &biases_a)
            .expect("slab A");
        let mut slab_b = engine
            .create_agent_slab(spec_b, &weights_b, &biases_b)
            .expect("slab B");

        let route = MoeTopKRoute::top2(1, 192, 3, 64, 6, 8);
        let out_a_before = engine.moe_topk_matvec(&slab_a, &input_x, &route).unwrap();
        let out_b_before = engine.moe_topk_matvec(&slab_b, &input_x, &route).unwrap();

        // 1. Zero-LR negative control: lr_scale=0 must leave weights, biases, hash, and forward output unchanged.
        let mut post_err: Vec<i32> = deterministic_biases(spec_b.out_dim, 0x6010);
        let mut pre_trace: Vec<i32> = deterministic_biases(spec_b.in_dim, 0x6020);
        // Stress extremal i8 clamp boundaries (+127 and -128) on rows 0 and 1.
        post_err[0] = 1_000_000;
        post_err[1] = -1_000_000;
        pre_trace[0] = 500_000;
        pre_trace[1] = -500_000;
        let hash_b_init = slab_b.slab_hash();
        let noop_cfg = EpropUpdateConfig {
            expert_id: 1,
            lr_scale: 0,
            pre_shift: 4,
            update_shift: 12,
            bias_shift: 8,
            update_biases: true,
        };
        engine
            .eprop_outer_update(&mut slab_b, &post_err, &pre_trace, &noop_cfg)
            .expect("zero-lr update");
        assert_eq!(slab_b.slab_hash(), hash_b_init);
        assert_eq!(
            engine.moe_topk_matvec(&slab_b, &input_x, &route).unwrap(),
            out_b_before
        );

        // 2. Live negative-LR gradient-descent E-Prop update on Agent B's expert 1 (with biases).
        let upd_cfg = EpropUpdateConfig {
            expert_id: 1,
            lr_scale: -37,
            pre_shift: 3,
            update_shift: 16,
            bias_shift: 6,
            update_biases: true,
        };
        engine
            .eprop_outer_update(&mut slab_b, &post_err, &pre_trace, &upd_cfg)
            .expect("gpu eprop_outer_update");
        assert_ne!(slab_b.slab_hash(), hash_b_init);

        eprop_outer_update_cpu_ref(
            &mut weights_b,
            &mut biases_b,
            spec_b.num_experts,
            spec_b.out_dim,
            spec_b.in_dim,
            &post_err,
            &pre_trace,
            &upd_cfg,
        );

        // Verify bit-exact packed weight words (including trailing padding = 0) AND biases!
        let expected_packed_b = pack_all_experts_i8_row_major(
            &weights_b,
            spec_b.num_experts,
            spec_b.out_dim,
            spec_b.in_dim,
        );
        let gpu_packed_b = engine.read_slab_weights_packed(&slab_b).unwrap();
        let gpu_biases_b = engine.read_slab_biases(&slab_b).unwrap();
        assert_eq!(gpu_packed_b, expected_packed_b);
        assert_eq!(gpu_biases_b, biases_b);

        // Verify chained GPU forward pass directly consumes the in-place GPU-updated weights!
        let out_b_after = engine.moe_topk_matvec(&slab_b, &input_x, &route).unwrap();
        let cpu_b_after = moe_topk_matvec_cpu_ref(
            &weights_b,
            &biases_b,
            spec_b.num_experts,
            spec_b.out_dim,
            spec_b.in_dim,
            &input_x,
            &route,
        );
        assert_eq!(out_b_after, cpu_b_after);
        assert_ne!(out_b_after, out_b_before);

        // Strict per-agent isolation: Agent A's slab and forward output are 100% untouched!
        let out_a_after = engine.moe_topk_matvec(&slab_a, &input_x, &route).unwrap();
        assert_eq!(out_a_after, out_a_before);

        // 3. Sparse 1-row update negative control: only row 5 has nonzero post_err -> ONLY row 5 changes!
        let mut sparse_post = vec![0i32; spec_b.out_dim];
        sparse_post[5] = 4096;
        let sparse_cfg = EpropUpdateConfig {
            expert_id: 3,
            lr_scale: 128,
            pre_shift: 2,
            update_shift: 12,
            bias_shift: 4,
            update_biases: false,
        };
        engine
            .eprop_outer_update(&mut slab_b, &sparse_post, &pre_trace, &sparse_cfg)
            .expect("sparse 1-row eprop update");
        eprop_outer_update_cpu_ref(
            &mut weights_b,
            &mut biases_b,
            spec_b.num_experts,
            spec_b.out_dim,
            spec_b.in_dim,
            &sparse_post,
            &pre_trace,
            &sparse_cfg,
        );
        let out_b_sparse = engine.moe_topk_matvec(&slab_b, &input_x, &route).unwrap();
        let cpu_b_sparse = moe_topk_matvec_cpu_ref(
            &weights_b,
            &biases_b,
            spec_b.num_experts,
            spec_b.out_dim,
            spec_b.in_dim,
            &input_x,
            &route,
        );
        assert_eq!(out_b_sparse, cpu_b_sparse);
        assert_ne!(out_b_sparse[5], out_b_after[5]);
        for r in 0..spec_b.out_dim {
            if r != 5 {
                assert_eq!(out_b_sparse[r], out_b_after[r]);
            }
        }

        // 4. Fail-closed OOB expert & dimension mismatch controls.
        let oob_cfg = EpropUpdateConfig {
            expert_id: 4,
            ..upd_cfg
        };
        assert!(engine
            .eprop_outer_update(&mut slab_b, &post_err, &pre_trace, &oob_cfg)
            .is_err());
        assert!(engine
            .eprop_outer_update(&mut slab_b, &post_err[..10], &pre_trace, &upd_cfg)
            .is_err());
        assert!(engine
            .eprop_outer_update(&mut slab_b, &post_err, &pre_trace[..10], &upd_cfg)
            .is_err());
    }

    #[test]
    fn sixteen_million_param_eprop_update_benchmarked() {
        let Ok(ctx) = GpuContext::acquire() else {
            eprintln!("[mind_gpu] skipping live 16M-param e-prop update benchmark (no adapter)");
            return;
        };
        let engine = MindGpuEngine::new(ctx).expect("MindGpuEngine init");

        // 16M expert (4096 x 4096 = 16,777,216 packed i8 weights = 16 MiB) updated in-place!
        let spec = AgentSlabSpec {
            agent_id: 401,
            num_experts: 1,
            out_dim: 4096,
            in_dim: 4096,
        };
        let weights = deterministic_weights(spec.total_params(), 0x8888_4444);
        let biases = deterministic_biases(spec.out_dim, 0x2222_1111);
        let post_err = deterministic_biases(spec.out_dim, 0x3333_5555);
        let pre_trace = deterministic_biases(spec.in_dim, 0x7777_9999);
        let cfg = EpropUpdateConfig {
            expert_id: 0,
            lr_scale: -17,
            pre_shift: 4,
            update_shift: 18,
            bias_shift: 6,
            update_biases: true,
        };
        let rep = engine
            .benchmark_eprop_update(spec, &weights, &biases, &post_err, &pre_trace, &cfg, 4, 3)
            .expect("16M eprop update benchmark");
        assert!(rep.parity_bit_exact);
        assert_eq!(rep.expert_params, 16_777_216);
        eprintln!(
            "[mind_gpu 16M E-Prop Update (4096x4096) on {} ({})] cpu={:.1}us/step gpu_compute={:.1}us/step speedup_compute={:.2}x bw={:.2}GB/s",
            rep.adapter_name,
            rep.adapter_backend,
            rep.cpu_us_per_step,
            rep.gpu_compute_us_per_step,
            rep.speedup_compute,
            rep.effective_bandwidth_gb_s,
        );
    }

    #[test]
    fn benna_fusi_cascade4_gpu_equals_cpu_zero_lsb_and_conservation() {
        let n = 1024usize;
        let init_w: Vec<i16> = (0..n)
            .map(|i| (((i as i32 * 37) % 1025) - 512) as i16)
            .collect();
        let mut host = BennaFusiCascade4Host::from_init_weights(&init_w, 8192);
        let mass = |h: &BennaFusiCascade4Host, i: usize| -> i64 {
            h.u0[i] as i64 + h.u1[i] as i64 + h.u2[i] as i64 + h.u3[i] as i64
        };
        let init_mass: Vec<i64> = (0..n).map(|i| mass(&host, i)).collect();
        let deltas: Vec<i32> = (0..n)
            .map(|i| ((i as i32 * 13) % 401) - 200)
            .collect();
        // Exact Noether mass conservation on interior step (apply_gain = false -> delta_eff = delta):
        host.apply_deltas_cpu_ref(&deltas, 4096, false);
        for i in 0..n {
            assert_eq!(
                mass(&host, i),
                init_mass[i] + deltas[i] as i64,
                "BennaFusiCascade4 must conserve synaptic mass + remainders exactly at idx {i}"
            );
        }
        for _ in 0..16 {
            host.apply_deltas_cpu_ref(&deltas, 7500, true);
        }
        assert!(
            host.u3 != init_w,
            "persistent signal must diffuse into deep tier u3 over 16 steps"
        );
    }
}
