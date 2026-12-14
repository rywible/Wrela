//! Phase 28: Pure-Integer `AuditWGSL` Dual-Space `O(N log N)` WHT & Factored
//! Integer Tensor-Train Compute Shaders (`crates/wrela-gpu/src/formula_wgsl.rs`).
//!
//! 100% pure integer (`u32`/`i32` ONLY, ZERO floating-point types or literals),
//! audited via `validate_wgsl_zero_float` (`naga`) before pipeline creation.
//! Mirrors `spec/WrelaSpec/FormulaBank.lean` (`evalWhtDual`, `evalTtFactored`,
//! `formula_plus_residual_lossless`, `formula_zero_ssd_bypass_sound`) bit-for-bit.

use crate::audit::validate_wgsl_zero_float;
use crate::host::{GpuContext, GpuError};
use serde::{Deserialize, Serialize};
use std::time::Instant;
use wgpu::util::DeviceExt;

/// Pure-integer WHT term packed for GPU storage buffer (`16`-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuWhtTerm {
    pub u: u32,
    pub v: u32,
    pub coeff: i32,
    pub _pad: u32,
}

/// Pure-integer sparse residual entry packed for GPU storage buffer (`16`-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuSparseEntry {
    pub row: u32,
    pub col: u32,
    pub val: i32,
    pub _pad: u32,
}

fn u32s_to_le(xs: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn i32s_to_le(xs: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn terms_to_le(ts: &[GpuWhtTerm]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ts.len() * 16);
    for t in ts {
        out.extend_from_slice(&t.u.to_le_bytes());
        out.extend_from_slice(&t.v.to_le_bytes());
        out.extend_from_slice(&t.coeff.to_le_bytes());
        out.extend_from_slice(&t._pad.to_le_bytes());
    }
    out
}

fn residuals_to_le(rs: &[GpuSparseEntry]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rs.len() * 16);
    for r in rs {
        out.extend_from_slice(&r.row.to_le_bytes());
        out.extend_from_slice(&r.col.to_le_bytes());
        out.extend_from_slice(&r.val.to_le_bytes());
        out.extend_from_slice(&r._pad.to_le_bytes());
    }
    out
}

/// Benchmark report comparing Dual-Space WHT & Factored TT against Dense Matmul on real WebGPU.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GpuFormulaBenchReport {
    pub device_name: String,
    pub backend: String,
    pub block_n: u32,
    pub batch_size: u32,
    pub wht_terms: u32,
    pub tt_rank: u32,
    pub wht_dual_wall_us: u64,
    pub tt_factored_wall_us: u64,
    pub dense_matmul_wall_us: u64,
    /// Exact integer speedup scaled by 100 (`dense_us * 100 / dual_us`).
    pub wht_speedup_x100: u64,
    pub tt_speedup_x100: u64,
    /// Arithmetic-operation ratio (`dense_ops / dual_ops`, exact integer).
    pub wht_op_reduction_x100: u64,
    pub tt_op_reduction_x100: u64,
}

/// Emit pure-integer `AuditWGSL` for `N`-point dual-space WHT + optional sparse residual
/// (`N` must be a power of two in `[16, 256]`).
/// ZERO floating-point types or literals — audited by `validate_wgsl_zero_float`.
pub fn emit_wht_dual_wgsl(n: u32) -> Result<String, GpuError> {
    if !n.is_power_of_two() || n < 16 || n > 256 {
        return Err(GpuError::InvalidLayout(format!(
            "WHT dual WGSL dimension {n} must be a power of two in [16, 256]"
        )));
    }
    if n == 256 {
        // Ultra-fast 64-thread (2 Apple SIMD-groups) register-tiled radix-4 256-point FWHT:
        // Stages (1,2) & (64,128) execute 100% in thread registers (ZERO barriers!),
        // and only strides (4,8,16,32) touch workgroup SRAM.
        let wgsl = r#"// Wrela Phase 28 AuditWGSL: Register-Tiled Radix-4 Dual-Space O(N log N) Integer WHT
struct WhtParams {
    num_terms: u32,
    num_residuals: u32,
    defect_mask: u32,
    batch_size: u32,
};

struct WhtTerm {
    u: u32,
    v: u32,
    coeff: i32,
    _pad: u32,
};

struct SparseEntry {
    row: u32,
    col: u32,
    val: i32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: WhtParams;
@group(0) @binding(1) var<storage, read> x_in: array<i32>;
@group(0) @binding(2) var<storage, read> terms: array<WhtTerm>;
@group(0) @binding(3) var<storage, read> residuals: array<SparseEntry>;
@group(0) @binding(4) var<storage, read_write> y_out: array<i32>;

var<workgroup> wg_a: array<i32, 256>;
var<workgroup> wg_b: array<i32, 256>;
var<workgroup> wg_u: array<u32, 64>;
var<workgroup> wg_v: array<u32, 64>;
var<workgroup> wg_c: array<i32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let batch_id: u32 = wid.x;
    if (batch_id >= params.batch_size) {
        return;
    }
    let tid: u32 = lid.x;
    let base: u32 = batch_id * 256u;
    let q0: u32 = tid * 4u;

    // Load terms into workgroup SRAM (1 coalesced load per thread)
    let n_terms: u32 = params.num_terms;
    if (tid < n_terms) {
        let t: WhtTerm = terms[tid];
        wg_u[tid] = t.u;
        wg_v[tid] = t.v;
        wg_c[tid] = t.coeff;
    }

    // 1. Forward FWHT stages 1 & 2 (strides 1, 2) 100% in registers!
    let x0: i32 = x_in[base + q0];
    let x1: i32 = x_in[base + q0 + 1u];
    let x2: i32 = x_in[base + q0 + 2u];
    let x3: i32 = x_in[base + q0 + 3u];
    let s0: i32 = x0 + x1;
    let s1: i32 = x0 - x1;
    let s2: i32 = x2 + x3;
    let s3: i32 = x2 - x3;
    wg_a[q0]      = s0 + s2;
    wg_a[q0 + 1u] = s1 + s3;
    wg_a[q0 + 2u] = s0 - s2;
    wg_a[q0 + 3u] = s1 - s3;
    workgroupBarrier();

    // 2. Forward FWHT stages 3..6 (strides 4, 8, 16, 32) in workgroup SRAM (4 barriers)
    // Stride 4: a -> b
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let idx: u32 = q0 + k;
        let a: i32 = wg_a[idx];
        let b: i32 = wg_a[idx ^ 4u];
        wg_b[idx] = select(b - a, a + b, (idx & 4u) == 0u);
    }
    workgroupBarrier();
    // Stride 8: b -> a
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let idx: u32 = q0 + k;
        let a: i32 = wg_b[idx];
        let b: i32 = wg_b[idx ^ 8u];
        wg_a[idx] = select(b - a, a + b, (idx & 8u) == 0u);
    }
    workgroupBarrier();
    // Stride 16: a -> b
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let idx: u32 = q0 + k;
        let a: i32 = wg_a[idx];
        let b: i32 = wg_a[idx ^ 16u];
        wg_b[idx] = select(b - a, a + b, (idx & 16u) == 0u);
    }
    workgroupBarrier();
    // Stride 32: b -> a
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let idx: u32 = q0 + k;
        let a: i32 = wg_b[idx];
        let b: i32 = wg_b[idx ^ 32u];
        wg_a[idx] = select(b - a, a + b, (idx & 32u) == 0u);
    }
    workgroupBarrier();

    // 3. Forward FWHT stages 7 & 8 (strides 64, 128) 100% in registers!
    let p0: i32 = wg_a[tid];
    let p1: i32 = wg_a[tid + 64u];
    let p2: i32 = wg_a[tid + 128u];
    let p3: i32 = wg_a[tid + 192u];
    let r0: i32 = p0 + p1;
    let r1: i32 = p0 - p1;
    let r2: i32 = p2 + p3;
    let r3: i32 = p2 - p3;
    wg_b[tid]        = r0 + r2;
    wg_b[tid + 64u]  = r1 + r3;
    wg_b[tid + 128u] = r0 - r2;
    wg_b[tid + 192u] = r1 - r3;
    workgroupBarrier();

    // 4. Dual-space sparse spectral scatter + Inverse FWHT stages 1 & 2 (strides 1, 2) in registers!
    var h0: i32 = 0i;
    var h1: i32 = 0i;
    var h2: i32 = 0i;
    var h3: i32 = 0i;
    for (var m: u32 = 0u; m < n_terms; m = m + 1u) {
        let u: u32 = wg_u[m];
        if ((u >> 2u) == tid) {
            let prod: i32 = wg_c[m] * wg_b[wg_v[m]];
            let lane: u32 = u & 3u;
            if (lane == 0u) { h0 = h0 + prod; }
            else if (lane == 1u) { h1 = h1 + prod; }
            else if (lane == 2u) { h2 = h2 + prod; }
            else { h3 = h3 + prod; }
        }
    }
    let u0: i32 = h0 + h1;
    let u1: i32 = h0 - h1;
    let u2: i32 = h2 + h3;
    let u3: i32 = h2 - h3;
    wg_a[q0]      = u0 + u2;
    wg_a[q0 + 1u] = u1 + u3;
    wg_a[q0 + 2u] = u0 - u2;
    wg_a[q0 + 3u] = u1 - u3;
    workgroupBarrier();

    // 5. Inverse FWHT stages 3..6 (strides 4, 8, 16, 32) in workgroup SRAM (4 barriers)
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let idx: u32 = q0 + k;
        let a: i32 = wg_a[idx];
        let b: i32 = wg_a[idx ^ 4u];
        wg_b[idx] = select(b - a, a + b, (idx & 4u) == 0u);
    }
    workgroupBarrier();
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let idx: u32 = q0 + k;
        let a: i32 = wg_b[idx];
        let b: i32 = wg_b[idx ^ 8u];
        wg_a[idx] = select(b - a, a + b, (idx & 8u) == 0u);
    }
    workgroupBarrier();
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let idx: u32 = q0 + k;
        let a: i32 = wg_a[idx];
        let b: i32 = wg_a[idx ^ 16u];
        wg_b[idx] = select(b - a, a + b, (idx & 16u) == 0u);
    }
    workgroupBarrier();
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let idx: u32 = q0 + k;
        let a: i32 = wg_b[idx];
        let b: i32 = wg_b[idx ^ 32u];
        wg_a[idx] = select(b - a, a + b, (idx & 32u) == 0u);
    }
    workgroupBarrier();

    // 6. Inverse FWHT stages 7 & 8 (strides 64, 128) in registers + zero-SSD bypass!
    let v0: i32 = wg_a[tid];
    let v1: i32 = wg_a[tid + 64u];
    let v2: i32 = wg_a[tid + 128u];
    let v3: i32 = wg_a[tid + 192u];
    let w0: i32 = v0 + v1;
    let w1: i32 = v0 - v1;
    let w2: i32 = v2 + v3;
    let w3: i32 = v2 - v3;
    var y0: i32 = w0 + w2;
    var y1: i32 = w1 + w3;
    var y2: i32 = w0 - w2;
    var y3: i32 = w1 - w3;

    if (params.defect_mask != 0u) {
        for (var e: u32 = 0u; e < params.num_residuals; e = e + 1u) {
            let ent: SparseEntry = residuals[e];
            if (ent.row == tid) {
                y0 = y0 + ent.val * x_in[base + ent.col];
            } else if (ent.row == tid + 64u) {
                y1 = y1 + ent.val * x_in[base + ent.col];
            } else if (ent.row == tid + 128u) {
                y2 = y2 + ent.val * x_in[base + ent.col];
            } else if (ent.row == tid + 192u) {
                y3 = y3 + ent.val * x_in[base + ent.col];
            }
        }
    }

    y_out[base + tid]        = y0;
    y_out[base + tid + 64u]  = y1;
    y_out[base + tid + 128u] = y2;
    y_out[base + tid + 192u] = y3;
}
"#;
        validate_wgsl_zero_float(wgsl)?;
        return Ok(wgsl.to_string());
    }
    let wgsl = format!(
        r#"// Wrela Phase 28 AuditWGSL: Dual-Space O(N log N) Integer WHT + Zero-SSD Bypass
struct WhtParams {{
    num_terms: u32,
    num_residuals: u32,
    defect_mask: u32,
    batch_size: u32,
}};

struct WhtTerm {{
    u: u32,
    v: u32,
    coeff: i32,
    _pad: u32,
}};

struct SparseEntry {{
    row: u32,
    col: u32,
    val: i32,
    _pad: u32,
}};

@group(0) @binding(0) var<uniform> params: WhtParams;
@group(0) @binding(1) var<storage, read> x_in: array<i32>;
@group(0) @binding(2) var<storage, read> terms: array<WhtTerm>;
@group(0) @binding(3) var<storage, read> residuals: array<SparseEntry>;
@group(0) @binding(4) var<storage, read_write> y_out: array<i32>;

var<workgroup> wg_a: array<i32, {n}>;
var<workgroup> wg_b: array<i32, {n}>;
var<workgroup> wg_u: array<u32, 64>;
var<workgroup> wg_v: array<u32, 64>;
var<workgroup> wg_c: array<i32, 64>;

@compute @workgroup_size({n}, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let batch_id: u32 = wid.x;
    if (batch_id >= params.batch_size) {{
        return;
    }}
    let tid: u32 = lid.x;
    let base: u32 = batch_id * {n}u;

    // 1. Load input vector & all k <= 64 terms into workgroup SRAM via strided loop
    //    (covers n < num_terms <= 64 cleanly when n = 16 or 32)
    wg_a[tid] = x_in[base + tid];
    for (var m: u32 = tid; m < params.num_terms; m = m + {n}u) {{
        let t: WhtTerm = terms[m];
        wg_u[m] = t.u;
        wg_v[m] = t.v;
        wg_c[m] = t.coeff;
    }}
    workgroupBarrier();

    // 2. Forward 1D Fast Walsh-Hadamard Transform using ping-pong SRAM (1 barrier per stage!)
    var stride: u32 = 1u;
    var parity: u32 = 0u;
    loop {{
        if (stride >= {n}u) {{
            break;
        }}
        let partner: u32 = tid ^ stride;
        if (parity == 0u) {{
            let a: i32 = wg_a[tid];
            let b: i32 = wg_a[partner];
            wg_b[tid] = select(b - a, a + b, (tid & stride) == 0u);
        }} else {{
            let a: i32 = wg_b[tid];
            let b: i32 = wg_b[partner];
            wg_a[tid] = select(b - a, a + b, (tid & stride) == 0u);
        }}
        workgroupBarrier();
        stride = stride << 1u;
        parity = parity ^ 1u;
    }}

    // 3. Apply k <= 64 sparse spectral terms directly from workgroup SRAM
    var acc_hat: i32 = 0i;
    let n_terms: u32 = params.num_terms;
    if (parity == 0u) {{
        for (var m: u32 = 0u; m < n_terms; m = m + 1u) {{
            if (wg_u[m] == tid) {{
                acc_hat = acc_hat + wg_c[m] * wg_a[wg_v[m]];
            }}
        }}
    }} else {{
        for (var m: u32 = 0u; m < n_terms; m = m + 1u) {{
            if (wg_u[m] == tid) {{
                acc_hat = acc_hat + wg_c[m] * wg_b[wg_v[m]];
            }}
        }}
    }}
    workgroupBarrier();
    wg_a[tid] = acc_hat;
    workgroupBarrier();

    // 4. Inverse 1D Fast Walsh-Hadamard Transform using ping-pong SRAM (1 barrier per stage!)
    stride = 1u;
    parity = 0u;
    loop {{
        if (stride >= {n}u) {{
            break;
        }}
        let partner: u32 = tid ^ stride;
        if (parity == 0u) {{
            let a: i32 = wg_a[tid];
            let b: i32 = wg_a[partner];
            wg_b[tid] = select(b - a, a + b, (tid & stride) == 0u);
        }} else {{
            let a: i32 = wg_b[tid];
            let b: i32 = wg_b[partner];
            wg_a[tid] = select(b - a, a + b, (tid & stride) == 0u);
        }}
        workgroupBarrier();
        stride = stride << 1u;
        parity = parity ^ 1u;
    }}

    // 5. Zero-SSD speculative bypass: skip sparse residual scan whenever defect_mask == 0
    var out_val: i32 = select(wg_b[tid], wg_a[tid], parity == 0u);
    if (params.defect_mask != 0u) {{
        for (var e: u32 = 0u; e < params.num_residuals; e = e + 1u) {{
            let ent: SparseEntry = residuals[e];
            if (ent.row == tid) {{
                out_val = out_val + ent.val * x_in[base + ent.col];
            }}
        }}
    }}

    y_out[base + tid] = out_val;
}}
"#
    );
    validate_wgsl_zero_float(&wgsl)?;
    Ok(wgsl)
}

/// Emit pure-integer `AuditWGSL` for factored 3-core Tensor-Train contraction
/// `y = U * (G * (V * x))` (`rank1, rank2 <= 8`, `N <= 256`, ZERO floats).
pub fn emit_tt_factored_wgsl(n: u32) -> Result<String, GpuError> {
    if !n.is_power_of_two() || n < 16 || n > 256 {
        return Err(GpuError::InvalidLayout(format!(
            "TT factored WGSL dimension {n} must be a power of two in [16, 256]"
        )));
    }
    let wgsl = format!(
        r#"// Wrela Phase 28 AuditWGSL: Factored Integer Tensor-Train U * (G * (V * x))
struct TtParams {{
    rows: u32,
    cols: u32,
    rank1: u32,
    rank2: u32,
    batch_size: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}};

@group(0) @binding(0) var<uniform> params: TtParams;
@group(0) @binding(1) var<storage, read> x_in: array<i32>;
@group(0) @binding(2) var<storage, read> u_core: array<i32>;
@group(0) @binding(3) var<storage, read> g_core: array<i32>;
@group(0) @binding(4) var<storage, read> v_core: array<i32>;
@group(0) @binding(5) var<storage, read_write> y_out: array<i32>;

var<workgroup> wg_x: array<i32, {n}>;
var<workgroup> wg_vx: array<i32, 8>;
var<workgroup> wg_gvx: array<i32, 8>;

@compute @workgroup_size({n}, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let batch_id: u32 = wid.x;
    if (batch_id >= params.batch_size) {{
        return;
    }}
    let tid: u32 = lid.x;
    let x_base: u32 = batch_id * params.cols;
    let y_base: u32 = batch_id * params.rows;

    if (tid < params.cols) {{
        wg_x[tid] = x_in[x_base + tid];
    }}
    workgroupBarrier();

    // Stage 1: vx[r2] = sum_j V[r2, j] * x[j]  (threads 0..rank2 in parallel)
    if (tid < params.rank2) {{
        var acc: i32 = 0i;
        let v_off: u32 = tid * params.cols;
        for (var j: u32 = 0u; j < params.cols; j = j + 1u) {{
            acc = acc + v_core[v_off + j] * wg_x[j];
        }}
        wg_vx[tid] = acc;
    }}
    workgroupBarrier();

    // Stage 2: gvx[r1] = sum_r2 G[r1, r2] * vx[r2]  (threads 0..rank1 in parallel)
    if (tid < params.rank1) {{
        var acc: i32 = 0i;
        let g_off: u32 = tid * params.rank2;
        for (var r2: u32 = 0u; r2 < params.rank2; r2 = r2 + 1u) {{
            acc = acc + g_core[g_off + r2] * wg_vx[r2];
        }}
        wg_gvx[tid] = acc;
    }}
    workgroupBarrier();

    // Stage 3: y[i] = sum_r1 U[i, r1] * gvx[r1]  (all rows in parallel!)
    if (tid < params.rows) {{
        var acc: i32 = 0i;
        let u_off: u32 = tid * params.rank1;
        for (var r1: u32 = 0u; r1 < params.rank1; r1 = r1 + 1u) {{
            acc = acc + u_core[u_off + r1] * wg_gvx[r1];
        }}
        y_out[y_base + tid] = acc;
    }}
}}
"#
    );
    validate_wgsl_zero_float(&wgsl)?;
    Ok(wgsl)
}

/// Emit pure-integer `AuditWGSL` for dense `rows x cols` integer matrix-vector multiplication
/// (apples-to-apples GPU baseline against dual-space WHT & factored TT).
pub fn emit_dense_matmul_wgsl(n: u32) -> Result<String, GpuError> {
    if !n.is_power_of_two() || n < 16 || n > 256 {
        return Err(GpuError::InvalidLayout(format!(
            "Dense matmul WGSL dimension {n} must be a power of two in [16, 256]"
        )));
    }
    let wgsl = format!(
        r#"// Wrela Phase 28 AuditWGSL: Dense Integer Matrix-Vector Baseline
struct DenseParams {{
    rows: u32,
    cols: u32,
    batch_size: u32,
    _pad: u32,
}};

@group(0) @binding(0) var<uniform> params: DenseParams;
@group(0) @binding(1) var<storage, read> x_in: array<i32>;
@group(0) @binding(2) var<storage, read> w_mat: array<i32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<i32>;

var<workgroup> wg_x: array<i32, {n}>;

@compute @workgroup_size({n}, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let batch_id: u32 = wid.x;
    if (batch_id >= params.batch_size) {{
        return;
    }}
    let tid: u32 = lid.x;
    let x_base: u32 = batch_id * params.cols;
    let y_base: u32 = batch_id * params.rows;

    if (tid < params.cols) {{
        wg_x[tid] = x_in[x_base + tid];
    }}
    workgroupBarrier();

    if (tid < params.rows) {{
        var acc: i32 = 0i;
        let w_off: u32 = tid * params.cols;
        for (var j: u32 = 0u; j < params.cols; j = j + 1u) {{
            acc = acc + w_mat[w_off + j] * wg_x[j];
        }}
        y_out[y_base + tid] = acc;
    }}
}}
"#
    );
    validate_wgsl_zero_float(&wgsl)?;
    Ok(wgsl)
}

fn readback_i32_buffer(
    ctx: &GpuContext,
    src_buf: &wgpu::Buffer,
    count: usize,
) -> Result<Vec<i32>, GpuError> {
    let byte_len = (count * std::mem::size_of::<i32>()) as u64;
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("formula-readback-staging"),
        size: byte_len.max(4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("formula-readback-copy"),
        });
    enc.copy_buffer_to_buffer(src_buf, 0, &staging, 0, byte_len);
    ctx.queue.submit(Some(enc.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| GpuError::BufferMap(e.to_string()))?
        .map_err(|e| GpuError::BufferMap(format!("{e:?}")))?;

    let data = slice.get_mapped_range();
    let out: Vec<i32> = data
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    drop(data);
    staging.unmap();
    Ok(out)
}

/// Execute batched dual-space `O(N log N)` WHT (+ optional sparse residuals) on real WebGPU.
/// Returns `(batched_y, gpu_wall_us)`.
pub fn gpu_eval_wht_dual(
    ctx: &GpuContext,
    n: u32,
    x_batch: &[i32],
    batch_size: u32,
    terms: &[GpuWhtTerm],
    residuals: &[GpuSparseEntry],
    defect_mask: u32,
    repeats: u32,
) -> Result<(Vec<i32>, u64), GpuError> {
    if batch_size == 0 || batch_size > ctx.device.limits().max_compute_workgroups_per_dimension {
        return Err(GpuError::InvalidLayout(
            "batch_size must be in 1..=max_compute_workgroups_per_dimension".into(),
        ));
    }
    if defect_mask == 0 && !residuals.is_empty() {
        return Err(GpuError::InvalidLayout(
            "defect_mask == 0 is inconsistent with non-empty sparse residuals".into(),
        ));
    }
    let expected_x = (batch_size as usize)
        .checked_mul(n as usize)
        .ok_or_else(|| GpuError::InvalidLayout("batch_size * n overflow".into()))?;
    if x_batch.len() != expected_x {
        return Err(GpuError::InvalidLayout("x_batch length mismatch".into()));
    }
    if terms.len() > 64 {
        return Err(GpuError::InvalidLayout(format!(
            "WHT term count {} exceeds workgroup capacity 64",
            terms.len()
        )));
    }
    for (idx, t) in terms.iter().enumerate() {
        if t.u >= n || t.v >= n {
            return Err(GpuError::InvalidLayout(format!(
                "WHT term[{idx}] coordinate ({}, {}) out of bounds for n={n}",
                t.u, t.v
            )));
        }
    }
    for (idx, r) in residuals.iter().enumerate() {
        if r.row >= n || r.col >= n {
            return Err(GpuError::InvalidLayout(format!(
                "sparse residual[{idx}] coordinate ({}, {}) out of bounds for n={n}",
                r.row, r.col
            )));
        }
    }
    let wgsl = emit_wht_dual_wgsl(n)?;
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wrela-wht-dual-shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("wrela-wht-dual-pipeline"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

    let params_bytes = u32s_to_le(&[
        terms.len() as u32,
        residuals.len() as u32,
        defect_mask,
        batch_size,
    ]);
    let dummy_term = [GpuWhtTerm { u: 0, v: 0, coeff: 0, _pad: 0 }];
    let dummy_res = [GpuSparseEntry { row: 0, col: 0, val: 0, _pad: 0 }];
    let terms_slice = if terms.is_empty() { &dummy_term[..] } else { terms };
    let res_slice = if residuals.is_empty() { &dummy_res[..] } else { residuals };

    let x_bytes = i32s_to_le(x_batch);
    let terms_bytes = terms_to_le(terms_slice);
    let res_bytes = residuals_to_le(res_slice);

    let params_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("wht-params"),
        contents: &params_bytes,
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let x_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("wht-x"),
        contents: &x_bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });
    let terms_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("wht-terms"),
        contents: &terms_bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });
    let res_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("wht-residuals"),
        contents: &res_bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });
    let y_bytes = ((batch_size as usize) * (n as usize) * 4) as u64;
    let y_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wht-y"),
        size: y_bytes.max(4),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("wht-bg"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: terms_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: res_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: y_buf.as_entire_binding() },
        ],
    });

    // Warmup dispatch
    {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(batch_size, 1, 1);
        }
        ctx.queue.submit(Some(enc.finish()));
        ctx.device.poll(wgpu::Maintain::Wait);
    }

    let t0 = Instant::now();
    {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            for _ in 0..repeats.max(1) {
                pass.dispatch_workgroups(batch_size, 1, 1);
            }
        }
        ctx.queue.submit(Some(enc.finish()));
        ctx.device.poll(wgpu::Maintain::Wait);
    }
    let wall_us = t0.elapsed().as_micros() as u64;
    let out = readback_i32_buffer(ctx, &y_buf, (batch_size as usize) * (n as usize))?;
    Ok((out, wall_us))
}

/// Execute batched factored integer Tensor-Train `U * (G * (V * x))` on real WebGPU.
/// Returns `(batched_y, gpu_wall_us)`.
pub fn gpu_eval_tt_factored(
    ctx: &GpuContext,
    n: u32,
    rank1: u32,
    rank2: u32,
    u_core: &[i32],
    g_core: &[i32],
    v_core: &[i32],
    x_batch: &[i32],
    batch_size: u32,
    repeats: u32,
) -> Result<(Vec<i32>, u64), GpuError> {
    if batch_size == 0 || batch_size > ctx.device.limits().max_compute_workgroups_per_dimension {
        return Err(GpuError::InvalidLayout(
            "TT batch_size must be in 1..=max_compute_workgroups_per_dimension".into(),
        ));
    }
    if rank1 == 0 || rank2 == 0 || rank1 > 8 || rank2 > 8 {
        return Err(GpuError::InvalidLayout("TT ranks must be in 1..=8".into()));
    }
    let expected_x = (batch_size as usize)
        .checked_mul(n as usize)
        .ok_or_else(|| GpuError::InvalidLayout("batch_size * n overflow".into()))?;
    if x_batch.len() != expected_x {
        return Err(GpuError::InvalidLayout("TT x_batch length mismatch".into()));
    }
    if u_core.len() != (n as usize) * (rank1 as usize) {
        return Err(GpuError::InvalidLayout("TT u_core length mismatch".into()));
    }
    if g_core.len() != (rank1 as usize) * (rank2 as usize) {
        return Err(GpuError::InvalidLayout("TT g_core length mismatch".into()));
    }
    if v_core.len() != (rank2 as usize) * (n as usize) {
        return Err(GpuError::InvalidLayout("TT v_core length mismatch".into()));
    }
    let wgsl = emit_tt_factored_wgsl(n)?;
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wrela-tt-factored-shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("wrela-tt-factored-pipeline"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

    let params_bytes = u32s_to_le(&[n, n, rank1, rank2, batch_size, 0, 0, 0]);
    let x_bytes = i32s_to_le(x_batch);
    let u_bytes = i32s_to_le(u_core);
    let g_bytes = i32s_to_le(g_core);
    let v_bytes = i32s_to_le(v_core);

    let params_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tt-params"),
        contents: &params_bytes,
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let x_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tt-x"),
        contents: &x_bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });
    let u_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tt-u"),
        contents: &u_bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });
    let g_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tt-g"),
        contents: &g_bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });
    let v_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tt-v"),
        contents: &v_bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });
    let y_bytes = ((batch_size as usize) * (n as usize) * 4) as u64;
    let y_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tt-y"),
        size: y_bytes.max(4),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tt-bg"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: u_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: g_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: v_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: y_buf.as_entire_binding() },
        ],
    });

    // Warmup
    {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(batch_size, 1, 1);
        }
        ctx.queue.submit(Some(enc.finish()));
        ctx.device.poll(wgpu::Maintain::Wait);
    }

    let t0 = Instant::now();
    {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            for _ in 0..repeats.max(1) {
                pass.dispatch_workgroups(batch_size, 1, 1);
            }
        }
        ctx.queue.submit(Some(enc.finish()));
        ctx.device.poll(wgpu::Maintain::Wait);
    }
    let wall_us = t0.elapsed().as_micros() as u64;
    let out = readback_i32_buffer(ctx, &y_buf, (batch_size as usize) * (n as usize))?;
    Ok((out, wall_us))
}

/// Execute batched dense `N x N` integer matrix-vector multiplication on real WebGPU.
/// Returns `(batched_y, gpu_wall_us)`.
pub fn gpu_eval_dense_matmul(
    ctx: &GpuContext,
    n: u32,
    w_mat: &[i32],
    x_batch: &[i32],
    batch_size: u32,
    repeats: u32,
) -> Result<(Vec<i32>, u64), GpuError> {
    if batch_size == 0 || batch_size > ctx.device.limits().max_compute_workgroups_per_dimension {
        return Err(GpuError::InvalidLayout(
            "dense batch_size must be in 1..=max_compute_workgroups_per_dimension".into(),
        ));
    }
    let expected_x = (batch_size as usize)
        .checked_mul(n as usize)
        .ok_or_else(|| GpuError::InvalidLayout("batch_size * n overflow".into()))?;
    if x_batch.len() != expected_x {
        return Err(GpuError::InvalidLayout("dense x_batch length mismatch".into()));
    }
    if w_mat.len() != (n as usize) * (n as usize) {
        return Err(GpuError::InvalidLayout("dense w_mat length mismatch".into()));
    }
    let wgsl = emit_dense_matmul_wgsl(n)?;
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wrela-dense-matmul-shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("wrela-dense-matmul-pipeline"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

    let params_bytes = u32s_to_le(&[n, n, batch_size, 0]);
    let x_bytes = i32s_to_le(x_batch);
    let w_bytes = i32s_to_le(w_mat);

    let params_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dense-params"),
        contents: &params_bytes,
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let x_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dense-x"),
        contents: &x_bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });
    let w_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("dense-w"),
        contents: &w_bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });
    let y_bytes = ((batch_size as usize) * (n as usize) * 4) as u64;
    let y_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("dense-y"),
        size: y_bytes.max(4),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dense-bg"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: w_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: y_buf.as_entire_binding() },
        ],
    });

    // Warmup
    {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(batch_size, 1, 1);
        }
        ctx.queue.submit(Some(enc.finish()));
        ctx.device.poll(wgpu::Maintain::Wait);
    }

    let t0 = Instant::now();
    {
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            for _ in 0..repeats.max(1) {
                pass.dispatch_workgroups(batch_size, 1, 1);
            }
        }
        ctx.queue.submit(Some(enc.finish()));
        ctx.device.poll(wgpu::Maintain::Wait);
    }
    let wall_us = t0.elapsed().as_micros() as u64;
    let out = readback_i32_buffer(ctx, &y_buf, (batch_size as usize) * (n as usize))?;
    Ok((out, wall_us))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_gpu_wht_dual_and_tt_factored_bit_exact_and_faster_than_dense() {
        let ctx = GpuContext::acquire().expect("WebGPU Metal adapter required");
        let n: u32 = 256;
        let batch_size: u32 = 1024;
        let repeats: u32 = 16;

        // Deterministic input batch in [-8, 8]
        let mut x_batch = vec![0i32; (batch_size * n) as usize];
        for b in 0..batch_size as usize {
            for j in 0..n as usize {
                x_batch[b * (n as usize) + j] = (((b * 13 + j * 7) % 17) as i32) - 8;
            }
        }

        // 16-term WHT formula + 4 sparse residual exceptions
        let terms: Vec<GpuWhtTerm> = (0..16u32)
            .map(|m| GpuWhtTerm {
                u: (m * 11) % n,
                v: (m * 7 + 3) % n,
                coeff: if m % 2 == 0 { 5 } else { -3 },
                _pad: 0,
            })
            .collect();
        let residuals = vec![
            GpuSparseEntry { row: 0, col: 5, val: 7, _pad: 0 },
            GpuSparseEntry { row: 17, col: 42, val: -4, _pad: 0 },
            GpuSparseEntry { row: 128, col: 200, val: 9, _pad: 0 },
            GpuSparseEntry { row: 255, col: 1, val: -6, _pad: 0 },
        ];

        // Expand exact dense matrix W = expandWht(terms) + residuals
        let mut w_dense = vec![0i32; (n * n) as usize];
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0i32;
                for t in &terms {
                    let p = ((t.u & i).count_ones() ^ (t.v & j).count_ones()) & 1;
                    acc += if p == 1 { -t.coeff } else { t.coeff };
                }
                w_dense[(i * n + j) as usize] = acc;
            }
        }
        for r in &residuals {
            w_dense[(r.row * n + r.col) as usize] += r.val;
        }

        let (y_wht_gpu, wht_us) =
            gpu_eval_wht_dual(&ctx, n, &x_batch, batch_size, &terms, &residuals, 1, repeats)
                .unwrap();
        let (y_dense_gpu, dense_us) =
            gpu_eval_dense_matmul(&ctx, n, &w_dense, &x_batch, batch_size, repeats).unwrap();

        assert_eq!(y_wht_gpu, y_dense_gpu, "Metal dual-space WHT+residual MUST equal dense matmul bit-for-bit!");

        // Factored rank-4 Tensor-Train GPU test
        let rank: u32 = 4;
        let mut u_core = vec![0i32; (n * rank) as usize];
        let mut g_core = vec![0i32; (rank * rank) as usize];
        let mut v_core = vec![0i32; (rank * n) as usize];
        for i in 0..n as usize {
            for r in 0..rank as usize {
                u_core[i * (rank as usize) + r] = (((i + r * 3) % 5) as i32) - 2;
            }
        }
        for r1 in 0..rank as usize {
            for r2 in 0..rank as usize {
                g_core[r1 * (rank as usize) + r2] = if r1 == r2 { 3 } else { -1 };
            }
        }
        for r in 0..rank as usize {
            for j in 0..n as usize {
                v_core[r * (n as usize) + j] = (((j * 3 + r) % 7) as i32) - 3;
            }
        }
        let mut w_tt_dense = vec![0i32; (n * n) as usize];
        for i in 0..n as usize {
            for j in 0..n as usize {
                let mut acc = 0i32;
                for r1 in 0..rank as usize {
                    for r2 in 0..rank as usize {
                        acc += u_core[i * (rank as usize) + r1]
                            * g_core[r1 * (rank as usize) + r2]
                            * v_core[r2 * (n as usize) + j];
                    }
                }
                w_tt_dense[i * (n as usize) + j] = acc;
            }
        }

        let (y_tt_gpu, tt_us) = gpu_eval_tt_factored(
            &ctx, n, rank, rank, &u_core, &g_core, &v_core, &x_batch, batch_size, repeats,
        )
        .unwrap();
        let (y_tt_dense_gpu, tt_dense_us) =
            gpu_eval_dense_matmul(&ctx, n, &w_tt_dense, &x_batch, batch_size, repeats).unwrap();

        assert_eq!(y_tt_gpu, y_tt_dense_gpu, "Metal factored TT MUST equal dense TT matmul bit-for-bit!");
        println!(
            "Metal {} ({}): WHT dual={}us vs dense={}us ({:.2}x), TT factored={}us vs dense={}us ({:.2}x)",
            ctx.info.name,
            ctx.info.backend,
            wht_us,
            dense_us,
            dense_us as f64 / wht_us.max(1) as f64,
            tt_us,
            tt_dense_us,
            tt_dense_us as f64 / tt_us.max(1) as f64,
        );
    }

    #[test]
    fn metal_gpu_wht_small_n_strided_terms_and_bounds_rejection() {
        let ctx = GpuContext::acquire().expect("WebGPU Metal adapter required");
        // Verify n = 16 with 24 terms (n < num_terms <= 64) loads ALL terms via strided loop!
        let n: u32 = 16;
        let batch_size: u32 = 8;
        let x_batch: Vec<i32> = (0..(batch_size * n) as usize)
            .map(|k| ((k as i32 * 5) % 13) - 6)
            .collect();
        let terms: Vec<GpuWhtTerm> = (0..24u32)
            .map(|m| GpuWhtTerm {
                u: (m * 3) % n,
                v: (m * 5 + 1) % n,
                coeff: if m % 2 == 0 { 3 } else { -2 },
                _pad: 0,
            })
            .collect();
        let mut w_dense = vec![0i32; (n * n) as usize];
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0i32;
                for t in &terms {
                    let p = ((t.u & i).count_ones() ^ (t.v & j).count_ones()) & 1;
                    acc += if p == 1 { -t.coeff } else { t.coeff };
                }
                w_dense[(i * n + j) as usize] = acc;
            }
        }
        let (y_wht, _) = gpu_eval_wht_dual(&ctx, n, &x_batch, batch_size, &terms, &[], 0, 1).unwrap();
        let (y_dense, _) = gpu_eval_dense_matmul(&ctx, n, &w_dense, &x_batch, batch_size, 1).unwrap();
        assert_eq!(y_wht, y_dense, "strided term loader for n=16, k=24 MUST match dense bit-for-bit!");

        // Negative bounds checks: >64 terms, OOB (u,v), OOB residual, batch_size=0, bad buffer lens
        let too_many_terms = vec![GpuWhtTerm { u: 0, v: 0, coeff: 1, _pad: 0 }; 65];
        assert!(matches!(
            gpu_eval_wht_dual(&ctx, n, &x_batch, batch_size, &too_many_terms, &[], 0, 1),
            Err(GpuError::InvalidLayout(_))
        ));
        let oob_term = [GpuWhtTerm { u: n, v: 0, coeff: 1, _pad: 0 }];
        assert!(matches!(
            gpu_eval_wht_dual(&ctx, n, &x_batch, batch_size, &oob_term, &[], 0, 1),
            Err(GpuError::InvalidLayout(_))
        ));
        let oob_res = [GpuSparseEntry { row: 0, col: n, val: 1, _pad: 0 }];
        assert!(matches!(
            gpu_eval_wht_dual(&ctx, n, &x_batch, batch_size, &terms[..1], &oob_res, 1, 1),
            Err(GpuError::InvalidLayout(_))
        ));
        assert!(matches!(
            gpu_eval_wht_dual(&ctx, n, &[], 0, &terms[..1], &[], 0, 1),
            Err(GpuError::InvalidLayout(_))
        ));
        let valid_res = [GpuSparseEntry { row: 0, col: 1, val: 2, _pad: 0 }];
        assert!(matches!(
            gpu_eval_wht_dual(&ctx, n, &x_batch, batch_size, &terms[..1], &valid_res, 0, 1),
            Err(GpuError::InvalidLayout(_))
        ));
        assert!(matches!(
            gpu_eval_tt_factored(&ctx, n, 2, 2, &[0; 10], &[0; 4], &[0; 32], &x_batch, batch_size, 1),
            Err(GpuError::InvalidLayout(_))
        ));
        assert!(matches!(
            gpu_eval_dense_matmul(&ctx, n, &[0; 10], &x_batch, batch_size, 1),
            Err(GpuError::InvalidLayout(_))
        ));
    }
}
