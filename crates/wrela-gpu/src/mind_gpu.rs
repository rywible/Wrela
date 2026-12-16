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
//!   (total `var<workgroup>` = 4,096 B `<= 16 KiB` AuditWGSL cap).
//! - **Strict per-agent slab isolation**: each `AgentWeightSlab` owns its own
//!   private `wgpu::Buffer` pair `(weights, biases)` and dedicated bind group;
//!   dispatching Agent A physically cannot address a byte of Agent B's slab.

use crate::audit::{validate_wgsl_zero_float, WgslAuditReport};
use crate::host::{map_and_read_buffer, GpuContext, GpuError};
use serde::{Deserialize, Serialize};
use std::time::Instant;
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
    bind_group: wgpu::BindGroup,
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

/// Reusable pure-integer GPU compute engine for multi-million-parameter
/// `AgentMindV2` packed-`i8` Dense and Sparse Top-K MoE projections.
pub struct MindGpuEngine {
    ctx: GpuContext,
    audit: WgslAuditReport,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

impl MindGpuEngine {
    /// Compile and validate `MIND_MOE_MATVEC_WGSL` on the active hardware adapter.
    pub fn new(ctx: GpuContext) -> Result<Self, GpuError> {
        let audit = validate_wgsl_zero_float(MIND_MOE_MATVEC_WGSL)?;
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
        let entries = [
            storage_ro(0),
            storage_ro(1),
            storage_ro(2),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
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
        Ok(Self {
            ctx,
            audit,
            bind_group_layout,
            pipeline,
        })
    }

    pub fn context(&self) -> &GpuContext {
        &self.ctx
    }

    pub fn audit_report(&self) -> &WgslAuditReport {
        &self.audit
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
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let biases_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("wrela-agent-{}-biases", spec.agent_id)),
            size: (biases.len() as u64 * 4).max(4),
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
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
            bind_group,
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
}
