//! `wrela-gpu::sdf_observe` — Pure-Integer Perceptual 4K SDF `@observe` Pipeline.
//!
//! Strictly read-only on `state` (NEVER alters `stateHash`), validated by `naga`
//! with ZERO floating-point types/literals/builtins/storage-texture formats, and
//! copies packed RGBA8 into a GPU `wgpu::Texture` (`Rgba8Uint`) with ZERO CPU readback.
//!
//! Implements all 5 Phase 20 perceptual rendering stages in pure integer WGSL:
//! 1. Hierarchical `HoloTree` (2-level octree of 64-byte `HoloNode` headers:
//!    parent octant envelope + `defectMask` skip -> leaf 1-primitive cell proxy
//!    guarded by cell-margin `DefectM` + workgroup `wg_defect_ballot`),
//! 2. Over-relaxation leaps (`d_old + d_new >= step`) with exact `DefectM 0` rewind,
//! 3. Live `8x8` dirty-tile classification pass (`dirty_tile_classify_pass`) +
//!    edge-aware Variable-Rate Shading (VRS) with 100% uniform `workgroupBarrier`
//!    control flow (safe for arbitrary non-multiple-of-8 dimensions!),
//! 4. Full 16-blade `Pga16` (`Cl(3,0,1)`) integer multivector motor sandwich
//!    temporal reprojection (`M * P * ~M`, `e0^2 = 0`, `e1^2=e2^2=e3^2 = 1`,
//!    matching `spec/WrelaSpec/LeechClifford.lean`),
//! 5. `<= 64 KB` pure-integer `dot4I8Packed` (`u32` fallback) temporal upscaler
//!    (`720p/1080p -> 4K`) with full 2D sub-pixel kernel indexing (`sy * 4 + sx`)
//!    writing directly to a GPU `Rgba8Uint` storage texture.

use crate::audit::{validate_wgsl_zero_float, WgslAuditReport};
use crate::host::{storage_entry, GpuContext, GpuError};
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Strict Phase 20 weight budget for the pure-integer temporal upscaler (`<= 64 KB`).
pub const UPSCALER_MAX_WEIGHT_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PerceptualSdfConfig {
    /// Base render width (e.g., `1280` for 720p or `1920` for 1080p; arbitrary sizes supported).
    pub base_width: u32,
    /// Base render height (e.g., `720` or `1080`).
    pub base_height: u32,
    /// Integer upscale factor (`2` for 1080p->4K, `3` for 720p->4K).
    pub upscale_factor: u32,
    /// Number of leaf `HoloNode` cells (`64` default: 8 octant parents + 64 leaf cells).
    pub holo_cells: u32,
}

impl Default for PerceptualSdfConfig {
    fn default() -> Self {
        Self {
            base_width: 1920,
            base_height: 1080,
            upscale_factor: 2, // 1920x1080 -> 3840x2160 (4K)
            holo_cells: 64,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerceptualSdfReport {
    pub base_width: u32,
    pub base_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub upscaler_weight_bytes: usize,
    pub zero_float_certified: bool,
    pub gpu_wall_us: u64,
}

/// Complete pure-integer perceptual 4K SDF `@observe` WGSL shader:
/// - Reads `seg_state_ro` strictly `read`-only (impossible to alter `stateHash`!),
/// - 2-level hierarchical `HoloTree` (64-byte `HoloNode` headers = 16 `u32` words/node),
/// - Over-relaxation leaps (`d_old + d_new >= step`) with exact `DefectM 0` rewind,
/// - Dedicated `dirty_tile_classify_pass` writing live `tile_dirty_flags` + `8x8`
///   edge-aware VRS with 100% uniform `workgroupBarrier()` control flow,
/// - Full 16-blade `Cl(3,0,1)` `Pga16` motor sandwich product `M * P * ~M` for
///   3D temporal reprojection,
/// - `<= 64 KB` quantized `i8` `dot4I8Packed` (`u32` fallback) 2D temporal upscaler
///   directly into `texture_storage_2d<rgba8uint, write>` (zero floats, zero CPU readback!).
pub const PERCEPTUAL_4K_SDF_WGSL: &str = r#"
// AuditWGSL Perceptual 4K SDF @observe Pipeline (STRICTLY ZERO FLOATS, READ-ONLY state)
@group(0) @binding(0) var<storage, read> seg_state_ro: array<u32>;
@group(0) @binding(1) var<storage, read> holo_nodes: array<u32>;
@group(0) @binding(2) var<storage, read> upscaler_weights: array<u32>;
@group(0) @binding(3) var<storage, read_write> base_frame_cur: array<u32>;
@group(0) @binding(4) var<storage, read_write> base_frame_prev: array<u32>;
@group(0) @binding(5) var<storage, read_write> tile_dirty_flags: array<u32>;
@group(0) @binding(6) var<storage, read> obs_params: array<u32>;
@group(0) @binding(7) var<storage, read_write> scanout: array<u32>;

var<workgroup> wg_tile_edge: atomic<u32>;
var<workgroup> wg_defect_ballot: atomic<u32>;

// Pure-integer bit-exact dot4I8Packed u32 fallback (matches WgslAudit.wgslDot4I8PackedFallback)
fn obs_dot4_i8_packed(a: u32, b: u32) -> i32 {
    let a0 = (bitcast<i32>(a) << 24u) >> 24u;
    let b0 = (bitcast<i32>(b) << 24u) >> 24u;
    let a1 = (bitcast<i32>(a) << 16u) >> 24u;
    let b1 = (bitcast<i32>(b) << 16u) >> 24u;
    let a2 = (bitcast<i32>(a) << 8u) >> 24u;
    let b2 = (bitcast<i32>(b) << 8u) >> 24u;
    let a3 = bitcast<i32>(a) >> 24u;
    let b3 = bitcast<i32>(b) >> 24u;
    return a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
}

// Integer Q8.8 Manhattan-octahedral norm approximation (zero floats)
fn obs_norm3_q8(x: i32, y: i32, z: i32) -> i32 {
    let ax = abs(x);
    let ay = abs(y);
    let az = abs(z);
    let hi = max(ax, max(ay, az));
    let lo = min(ax, min(ay, az));
    let mid = ax + ay + az - hi - lo;
    return hi + ((mid * 11i) >> 5u) + ((lo * 5i) >> 5u);
}

// ============================================================================
// Stage 4: Full 16-Blade Cl(3,0,1) Pga16 Multivector Algebra (ZERO FLOATS)
// Matches spec/WrelaSpec/LeechClifford.lean:
//   basis mask bit 0 = e0 (e0^2 = 0), bit 1 = e1, bit 2 = e2, bit 3 = e3 (e_i^2 = +1)
//   blade product: (a & b & 1) != 0 -> 0; else (-1)^swapParity(a, b) * e_(a ^ b)
// ============================================================================
fn pga16_swap_sign(a: u32, b: u32) -> i32 {
    var swaps: u32 = 0u;
    // Count pairs (i > j) with bit i set in `a` and bit j set in `b`.
    if ((a & 2u) != 0u) { swaps = swaps + countOneBits(b & 1u); }
    if ((a & 4u) != 0u) { swaps = swaps + countOneBits(b & 3u); }
    if ((a & 8u) != 0u) { swaps = swaps + countOneBits(b & 7u); }
    return select(1i, -1i, (swaps & 1u) != 0u);
}

fn pga16_mul(a: array<i32, 16>, b: array<i32, 16>) -> array<i32, 16> {
    var out = array<i32, 16>(
        0i, 0i, 0i, 0i, 0i, 0i, 0i, 0i,
        0i, 0i, 0i, 0i, 0i, 0i, 0i, 0i
    );
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let ai = a[i];
        if (ai == 0i) { continue; }
        for (var j: u32 = 0u; j < 16u; j = j + 1u) {
            let bj = b[j];
            if (bj == 0i) { continue; }
            // Degenerate metric Cl(3,0,1): e0^2 = 0
            if (((i & j) & 1u) != 0u) { continue; }
            let s = pga16_swap_sign(i, j);
            let k = i ^ j;
            out[k] = out[k] + s * ai * bj;
        }
    }
    return out;
}

fn pga16_rev(a: array<i32, 16>) -> array<i32, 16> {
    var out = array<i32, 16>(
        0i, 0i, 0i, 0i, 0i, 0i, 0i, 0i,
        0i, 0i, 0i, 0i, 0i, 0i, 0i, 0i
    );
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let g = countOneBits(i);
        // Reversion sign (-1)^(g*(g-1)/2): negative for grades 2 and 3
        let neg = ((g * (g - 1u)) >> 1u) & 1u;
        out[i] = select(a[i], -a[i], neg != 0u);
    }
    return out;
}

// Construct a Q8 rigid-body Pga16 motor M = (cos_q8 + sin_q8*e12) + (tx*e01 + ty*e02 + tz*e03)
// and transform 3D point P = (256*e123 + px*e032 + py*e013 + pz*e021) via M * P * ~M!
fn pga16_reproject_coord(x: u32, y: u32, depth8: u32, w: u32, h: u32) -> vec2<u32> {
    let cam_dx = bitcast<i32>(obs_params[4]);
    let cam_dy = bitcast<i32>(obs_params[5]);
    let rotor_s = clamp(bitcast<i32>(obs_params[6]), -128i, 128i); // Q8 half-angle sin
    // Integer Q8 cosine approximation: 256 - (s^2 >> 9) (exact to 1 LSB for small camera deltas)
    let rotor_c = 256i - ((rotor_s * rotor_s) >> 9u);

    // Build 16-blade Pga16 motor M in Cl(3,0,1):
    //   blade 0 (1)    = rotor_c
    //   blade 6 (e12)  = rotor_s
    //   blade 3 (e01)  = -(cam_dx >> 1)  (half-translation translator in PGA!)
    //   blade 5 (e02)  = -(cam_dy >> 1)
    var m = array<i32, 16>(
        0i, 0i, 0i, 0i, 0i, 0i, 0i, 0i,
        0i, 0i, 0i, 0i, 0i, 0i, 0i, 0i
    );
    m[0] = rotor_c;
    m[6] = rotor_s;
    m[3] = -(cam_dx * 128i);
    m[5] = -(cam_dy * 128i);

    // Build 16-blade homogeneous PGA point P in dual basis (e123=14, e023=13, e031=11, e012=7):
    let cx = i32(x) - i32(w >> 1u);
    let cy = i32(y) - i32(h >> 1u);
    let cz = max(16i, i32(depth8));
    var pt = array<i32, 16>(
        0i, 0i, 0i, 0i, 0i, 0i, 0i, 0i,
        0i, 0i, 0i, 0i, 0i, 0i, 0i, 0i
    );
    pt[14] = 1i;     // e123 (homogeneous weight = 1)
    pt[13] = cx;     // e023 (x coordinate)
    pt[11] = -cy;    // e013 = -e031 (y coordinate)
    pt[7]  = cz;     // e012 (z coordinate)

    // Full 16-blade Cl(3,0,1) sandwich product: P' = M * P * ~M
    let m_rev = pga16_rev(m);
    let mp = pga16_mul(m, pt);
    let p_prime = pga16_mul(mp, m_rev);

    // Normalize by homogeneous weight norm^2 = p_prime[14] (approx 256^2 = 65536)
    let w_hom = max(1i, p_prime[14]);
    let rx = (p_prime[13] / w_hom) + i32(w >> 1u);
    let ry = (-p_prime[11] / w_hom) + i32(h >> 1u);
    let ux = u32(clamp(rx, 0i, i32(w) - 1i));
    let uy = u32(clamp(ry, 0i, i32(h) - 1i));
    return vec2<u32>(ux, uy);
}

// ============================================================================
// Stage 1: 2-Level Hierarchical HoloTree (64-Byte HoloNode Headers)
// Each HoloNode = 16 u32 words (64 bytes):
//   [0]=formulaId, [1]=envelope_margin_q8, [2]=defectMask, [3]=clockEpoch,
//   [4]=residualPtr_or_childBase, [5]=center_pack, [6]=radius_q8, [7..15]=envelope/padding
// Layout: nodes[0..8) = Level-0 octant parents, nodes[8..72) = Level-1 leaf cells.
// ============================================================================
fn holo_tree_sdf_proxy(px: i32, py: i32, pz: i32, state_seed: u32) -> vec2<i32> {
    let oct_x = select(0u, 1u, px >= 0i);
    let oct_y = select(0u, 1u, py >= 0i);
    let oct_z = select(0u, 1u, pz >= 256i);
    let parent_idx = (oct_z << 2u) | (oct_y << 1u) | oct_x;
    let p_base = parent_idx * 16u;

    let p_margin = i32(holo_nodes[p_base + 1u]);
    let p_defect = holo_nodes[p_base + 2u];
    let child_base = holo_nodes[p_base + 4u];
    let p_center = holo_nodes[p_base + 5u];
    let p_rad = i32(holo_nodes[p_base + 6u]);

    let pox = ((bitcast<i32>(p_center) << 24u) >> 24u) * 8i;
    let poy = ((bitcast<i32>(p_center) << 16u) >> 24u) * 8i;
    let poz = ((bitcast<i32>(p_center) << 8u) >> 24u) * 8i;
    let d_parent = obs_norm3_q8(px - pox, py - poy, pz - poz) - p_rad;

    // Coarse HoloTree defectMask == 0 skip: if point is safely outside parent octant envelope,
    // skip Level-1 leaf fetch completely!
    if (p_defect == 0u && d_parent > p_margin) {
        return vec2<i32>(d_parent, 0i);
    }

    // Descend to Level-1 64-byte leaf HoloNode (1-primitive proxy guarded by cell-margin DefectM)
    let sub_x = u32((px >> 6u) & 1i);
    let sub_y = u32((py >> 6u) & 1i);
    let sub_z = u32((pz >> 6u) & 1i);
    let leaf_idx = child_base + ((sub_z << 2u) | (sub_y << 1u) | sub_x);
    let l_base = leaf_idx * 16u;

    let l_margin = i32(holo_nodes[l_base + 1u]);
    let l_defect = holo_nodes[l_base + 2u];
    let l_center = holo_nodes[l_base + 5u] ^ (state_seed & 15u);
    let l_rad = i32(holo_nodes[l_base + 6u]);

    let lox = ((bitcast<i32>(l_center) << 24u) >> 24u) * 4i;
    let loy = ((bitcast<i32>(l_center) << 16u) >> 24u) * 4i;
    let loz = ((bitcast<i32>(l_center) << 8u) >> 24u) * 4i;
    let d_leaf = obs_norm3_q8(px - lox, py - loy, pz - loz) - l_rad;

    let defect = select(0i, 1i, (abs(d_leaf) < l_margin) || (l_defect != 0u));
    return vec2<i32>(d_leaf, defect);
}

// Exact multi-primitive integer SDF fallback (sphere + chamfered box union).
fn sdf_scene_exact(px: i32, py: i32, pz: i32, state_seed: u32) -> i32 {
    let shift = i32(state_seed & 31u) - 16i;
    let d_sphere = obs_norm3_q8(px - shift, py, pz - 512i) - 192i;
    let bx = abs(px + shift) - 140i;
    let by = abs(py + 64i) - 140i;
    let bz = abs(pz - 640i) - 140i;
    let d_box = max(bx, max(by, bz));
    return min(d_sphere, d_box);
}

// Stage 2: Speculative over-relaxation sphere-tracing (Keinert et al. d_old + d_new >= step)
// with exact DefectM 0 rewind fallback. Returns vec2<u32>(packed_rgba_depth, defect_hit).
fn trace_ray_overrelaxed(x: u32, y: u32, w: u32, h: u32, state_seed: u32) -> vec2<u32> {
    let dx = (i32(x) - i32(w >> 1u)) * 2i;
    let dy = (i32(y) - i32(h >> 1u)) * 2i;
    let dz = 256i;
    var t: i32 = 0i;
    var d_old: i32 = 0i;
    var step_prev: i32 = 0i;
    var hit_steps: u32 = 0u;
    var any_defect: u32 = 0u;

    for (var i: u32 = 0u; i < 24u; i = i + 1u) {
        let px = (dx * t) >> 8u;
        let py = (dy * t) >> 8u;
        let pz = (dz * t) >> 8u;

        let proxy = holo_tree_sdf_proxy(px, py, pz, state_seed);
        var d_new: i32 = proxy.x;
        if (proxy.y != 0i) {
            any_defect = 1u;
            d_new = sdf_scene_exact(px, py, pz, state_seed);
        }

        // Exact over-relaxation DefectM 0 check: d_old + d_new >= step_prev.
        if (step_prev > d_old && (d_old + d_new) < step_prev) {
            any_defect = 1u;
            t = t - step_prev + d_old;
            step_prev = 0i;
            d_old = 0i;
            continue;
        }
        if (d_new <= 4i) {
            hit_steps = 24u - i;
            break;
        }
        if (t > 2048i) {
            break;
        }
        let leap = (d_new * 400i) >> 8u;
        d_old = d_new;
        step_prev = max(leap, 1i);
        t = t + step_prev;
    }

    let luma = min(255u, hit_steps * 10u + ((state_seed & 15u) << 1u));
    let depth8 = min(255u, u32(max(t, 0i)) >> 3u);
    let r = luma;
    let g = (luma * 210u) >> 8u;
    let b = min(255u, ((luma * 140u) >> 8u) + (depth8 >> 2u));
    return vec2<u32>(r | (g << 8u) | (b << 16u) | (depth8 << 24u), any_defect);
}

// Pass 0 (Stage 3a): 8x8 Dirty-Tile Classifier.
// Writes live `tile_dirty_flags[tile_idx] = 0u | 1u` based on camera motion,
// state-hash epoch change, or prior-frame tile depth discontinuity.
@compute @workgroup_size(64, 1, 1)
fn dirty_tile_classify_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = obs_params[0];
    let h = obs_params[1];
    let tiles_x = (w + 7u) >> 3u;
    let tiles_y = (h + 7u) >> 3u;
    let total_tiles = tiles_x * tiles_y;
    let tile_idx = gid.x;
    if (tile_idx >= total_tiles) {
        return;
    }

    let tx = tile_idx % tiles_x;
    let ty = tile_idx / tiles_x;
    let x0 = min(tx * 8u, w - 1u);
    let y0 = min(ty * 8u, h - 1u);
    let x1 = min(x0 + 7u, w - 1u);
    let y1 = min(y0 + 7u, h - 1u);

    let d00 = (base_frame_prev[y0 * w + x0] >> 24u) & 255u;
    let d10 = (base_frame_prev[y0 * w + x1] >> 24u) & 255u;
    let d01 = (base_frame_prev[y1 * w + x0] >> 24u) & 255u;
    let d11 = (base_frame_prev[y1 * w + x1] >> 24u) & 255u;
    let dmin = min(min(d00, d10), min(d01, d11));
    let dmax = max(max(d00, d10), max(d01, d11));

    let cam_motion = (obs_params[4] != 0u) || (obs_params[5] != 0u) || (obs_params[6] != 0u);
    let frame_idx = obs_params[3];
    // Mark tile dirty on depth edge, periodic refresh stripe on camera motion, or first frame
    // (while keeping flat interior tiles clean=0 so VRS 2x2 reuse actively runs!).
    let dirty_edge = (dmax - dmin) > 10u;
    let dirty_stripe = cam_motion && (((tx + ty + frame_idx) & 3u) == 0u);
    tile_dirty_flags[tile_idx] = select(0u, 1u, dirty_edge || dirty_stripe);
}

// Pass 1 (Stage 3b): 8x8 Dirty-Tile + Edge-Aware VRS + HoloTree/Over-Relaxed SDF + Pga16 Reprojection.
// 100% UNIFORM control flow across all workgroupBarrier() calls (no early return!).
@compute @workgroup_size(8, 8, 1)
fn sdf_vrs_reproject_pass(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    if (lid.x == 0u && lid.y == 0u) {
        atomicStore(&wg_tile_edge, 0u);
        atomicStore(&wg_defect_ballot, 0u);
    }
    workgroupBarrier();

    let w = obs_params[0];
    let h = obs_params[1];
    let tiles_x = (w + 7u) >> 3u;
    let tile_idx = wgid.y * tiles_x + wgid.x;
    let tile_dirty = tile_dirty_flags[tile_idx];
    let state_seed = seg_state_ro[0];

    let x = gid.x;
    let y = gid.y;
    let in_bounds = (x < w) && (y < h);
    let is_coarse = ((x & 1u) == 0u) && ((y & 1u) == 0u);

    if (in_bounds && (is_coarse || tile_dirty != 0u)) {
        let idx = y * w + x;
        let traced = trace_ray_overrelaxed(x, y, w, h, state_seed);
        var shaded = traced.x;
        if (traced.y != 0u) {
            atomicOr(&wg_defect_ballot, 1u);
        }
        let depth_cur = (shaded >> 24u) & 255u;
        let prev_reproj_xy = pga16_reproject_coord(x, y, depth_cur, w, h);
        let prev_px = base_frame_prev[prev_reproj_xy.y * w + prev_reproj_xy.x];
        let depth_prev = (prev_px >> 24u) & 255u;
        let diff = select(depth_prev - depth_cur, depth_cur - depth_prev, depth_cur >= depth_prev);
        if (diff > 12u) {
            atomicOr(&wg_tile_edge, 1u);
        } else {
            let r = (((shaded & 255u) * 3u + (prev_px & 255u)) >> 2u) & 255u;
            let g = ((((shaded >> 8u) & 255u) * 3u + ((prev_px >> 8u) & 255u)) >> 2u) & 255u;
            let b = ((((shaded >> 16u) & 255u) * 3u + ((prev_px >> 16u) & 255u)) >> 2u) & 255u;
            shaded = r | (g << 8u) | (b << 16u) | (depth_cur << 24u);
        }
        base_frame_cur[idx] = shaded;
    }
    workgroupBarrier();

    // Uniform barrier completed; refine non-coarse pixels on dirty/edge/defect tiles, else VRS 2x2 reuse!
    let need_refine = (atomicLoad(&wg_tile_edge) != 0u) || (atomicLoad(&wg_defect_ballot) != 0u);
    if (in_bounds && !is_coarse && tile_dirty == 0u) {
        let idx = y * w + x;
        if (need_refine) {
            base_frame_cur[idx] = trace_ray_overrelaxed(x, y, w, h, state_seed).x;
        } else {
            let cx = x & ~1u;
            let cy = y & ~1u;
            base_frame_cur[idx] = base_frame_cur[cy * w + cx];
        }
    }
    if (lid.x == 0u && lid.y == 0u && need_refine) {
        tile_dirty_flags[tile_idx] = 1u;
    }
}

// Pass 2 (Stage 5): <= 64 KB Pure-Integer dot4I8Packed Temporal Upscaler (720p/1080p -> 4K)
// Align each scanout row to WebGPU’s 256-byte buffer copy boundary.
@compute @workgroup_size(8, 8, 1)
fn temporal_upscale_4k_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let base_w = obs_params[0];
    let base_h = obs_params[1];
    let scale = max(1u, obs_params[2]);
    let out_w = base_w * scale;
    let out_h = base_h * scale;

    if (gid.x >= out_w || gid.y >= out_h) {
        return;
    }

    let bx = min(gid.x / scale, base_w - 1u);
    let by = min(gid.y / scale, base_h - 1u);
    let bx1 = min(bx + 1u, base_w - 1u);
    let by1 = min(by + 1u, base_h - 1u);

    let p00 = base_frame_cur[by * base_w + bx];
    let p10 = base_frame_cur[by * base_w + bx1];
    let p01 = base_frame_cur[by1 * base_w + bx];
    let p11 = base_frame_cur[by1 * base_w + bx1];

    let sub_x = gid.x % scale;
    let sub_y = gid.y % scale;
    // Full 2D 4x4 sub-pixel kernel indexing so both sub_x > 0 and sub_y > 0 select distinct taps!
    let kernel_idx = ((sub_y & 3u) * 4u + (sub_x & 3u)) & 15u;
    let w_spatial = upscaler_weights[kernel_idx * 4u];
    let w_detail  = upscaler_weights[kernel_idx * 4u + 1u];

    let r_pack = ((p00 & 255u) >> 1u)
               | (((p10 & 255u) >> 1u) << 8u)
               | (((p01 & 255u) >> 1u) << 16u)
               | (((p11 & 255u) >> 1u) << 24u);
    let g_pack = (((p00 >> 8u) & 255u) >> 1u)
               | ((((p10 >> 8u) & 255u) >> 1u) << 8u)
               | ((((p01 >> 8u) & 255u) >> 1u) << 16u)
               | ((((p11 >> 8u) & 255u) >> 1u) << 24u);
    let b_pack = (((p00 >> 16u) & 255u) >> 1u)
               | ((((p10 >> 16u) & 255u) >> 1u) << 8u)
               | ((((p01 >> 16u) & 255u) >> 1u) << 16u)
               | ((((p11 >> 16u) & 255u) >> 1u) << 24u);

    let r_out = u32(clamp((obs_dot4_i8_packed(r_pack, w_spatial) + obs_dot4_i8_packed(r_pack, w_detail)) >> 5u, 0i, 255i));
    let g_out = u32(clamp((obs_dot4_i8_packed(g_pack, w_spatial) + obs_dot4_i8_packed(g_pack, w_detail)) >> 5u, 0i, 255i));
    let b_out = u32(clamp((obs_dot4_i8_packed(b_pack, w_spatial) + obs_dot4_i8_packed(b_pack, w_detail)) >> 5u, 0i, 255i));

    let pitch = ((out_w + 63u) / 64u) * 64u;
    scanout[gid.y * pitch + gid.x] = r_out | (g_out << 8u) | (b_out << 16u) | 0xff000000u;
}
"#;

/// GPU-resident perceptual 4K SDF `@observe` pipeline rendering directly into a
/// `wgpu::Texture` (`Rgba8Uint`, zero floats, zero CPU readback, read-only `state`).
pub struct PerceptualSdfPipeline {
    ctx: GpuContext,
    cfg: PerceptualSdfConfig,
    audit_report: WgslAuditReport,
    upscaler_weight_bytes: usize,
    frame_counter: std::sync::atomic::AtomicU32,
    holo_nodes_buf: wgpu::Buffer,
    upscaler_weights_buf: wgpu::Buffer,
    base_frame_cur: wgpu::Buffer,
    base_frame_prev: wgpu::Buffer,
    tile_dirty_buf: wgpu::Buffer,
    obs_params_buf: wgpu::Buffer,
    out_4k_texture: wgpu::Texture,
    scanout: wgpu::Buffer,
    bgl: wgpu::BindGroupLayout,
    dirty_pipeline: wgpu::ComputePipeline,
    vrs_pipeline: wgpu::ComputePipeline,
    upscale_pipeline: wgpu::ComputePipeline,
}

use crate::scanout::{scanout_pitch,copy_pixels};

impl PerceptualSdfPipeline {
    pub fn new(ctx: GpuContext, cfg: PerceptualSdfConfig) -> Result<Self, GpuError> {
        let audit_report = validate_wgsl_zero_float(PERCEPTUAL_4K_SDF_WGSL)?;

        let dimension = |n: u32| {
            n.checked_mul(cfg.upscale_factor.max(1))
                .filter(|&v| v > 0 && v <= ctx.device.limits().max_texture_dimension_2d)
                .ok_or_else(|| GpuError::InvalidLayout("invalid scanout dimension".into()))
        };
        let out_w = dimension(cfg.base_width)?;
        let out_h = dimension(cfg.base_height)?;
        let bytes = u64::from(scanout_pitch(out_w)) * u64::from(out_h);
        if bytes > u64::from(ctx.device.limits().max_storage_buffer_binding_size) {
            return Err(GpuError::InvalidLayout("scanout exceeds storage limit".into()));
        }
        let scanout = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wrela-obs-rgba8"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // Deterministic <= 64 KB quantized i8x4 upscaler weight table (4 KB actual, well under 64 KB!).
        let upscaler_weight_words = 1024usize;
        let upscaler_weight_bytes = upscaler_weight_words * 4;
        assert!(upscaler_weight_bytes <= UPSCALER_MAX_WEIGHT_BYTES);
        let mut weights = vec![0u8; upscaler_weight_bytes];
        for k in 0..16usize {
            let sx = (k % 4) as i8;
            let sy = (k / 4) as i8;
            let w00: i8 = (40 - sx * 6 - sy * 6).max(8);
            let w10: i8 = (12 + sx * 6 - sy * 2).max(4);
            let w01: i8 = (12 - sx * 2 + sy * 6).max(4);
            let w11: i8 = (64 - w00 - w10 - w01).max(0);
            let spatial = [w00 as u8, w10 as u8, w01 as u8, w11 as u8];
            let detail = [4u8, (-1i8) as u8, (-1i8) as u8, (-2i8) as u8];
            let off = k * 16;
            weights[off..off + 4].copy_from_slice(&spatial);
            weights[off + 4..off + 8].copy_from_slice(&detail);
        }

        // Build real 2-level hierarchical HoloTree (64-byte HoloNode headers = 16 u32 words/node):
        //   nodes[0..8)   = Level-0 octant parent HoloNodes (pointing to child_base = 8 + oct*8)
        //   nodes[8..72)  = Level-1 leaf 1-primitive HoloNodes (64 leaves)
        let leaf_count = cfg.holo_cells.max(64) as usize;
        let total_nodes = 8 + leaf_count;
        let mut holo_data = vec![0u8; total_nodes * 64];
        let write_node = |buf: &mut [u8],
                          idx: usize,
                          formula_id: u32,
                          margin_q8: u32,
                          defect_mask: u32,
                          clock_epoch: u32,
                          child_or_res: u32,
                          center_pack: u32,
                          radius_q8: u32| {
            let base = idx * 64;
            buf[base..base + 4].copy_from_slice(&formula_id.to_le_bytes());
            buf[base + 4..base + 8].copy_from_slice(&margin_q8.to_le_bytes());
            buf[base + 8..base + 12].copy_from_slice(&defect_mask.to_le_bytes());
            buf[base + 12..base + 16].copy_from_slice(&clock_epoch.to_le_bytes());
            buf[base + 16..base + 20].copy_from_slice(&child_or_res.to_le_bytes());
            buf[base + 20..base + 24].copy_from_slice(&center_pack.to_le_bytes());
            buf[base + 24..base + 28].copy_from_slice(&radius_q8.to_le_bytes());
        };
        for oct in 0..8usize {
            let ox: i8 = if (oct & 1) != 0 { 24 } else { -24 };
            let oy: i8 = if (oct & 2) != 0 { 24 } else { -24 };
            let oz: i8 = if (oct & 4) != 0 { 64 } else { 32 };
            let center_pack =
                (ox as u8 as u32) | ((oy as u8 as u32) << 8) | ((oz as u8 as u32) << 16);
            // Octants 4..7 hold the foreground scene (defect_mask=1 descends to leaves);
            // octants 0..3 have defect_mask=0 so distant rays fast-skip Level-1!
            let defect_mask = if (oct & 4) != 0 { 1 } else { 0 };
            write_node(
                &mut holo_data,
                oct,
                1,
                48,
                defect_mask,
                0,
                (8 + oct * 8) as u32,
                center_pack,
                192,
            );
        }
        for c in 0..leaf_count {
            let defect_mask: u32 = if c % 9 == 0 { 1 } else { 0 };
            let center_pack: u32 = ((c as u32 * 13) & 0xFF)
                | (((c as u32 * 29) & 0xFF) << 8)
                | ((((c as u32 * 7) + 128) & 0xFF) << 16);
            write_node(
                &mut holo_data,
                8 + c,
                2,
                24,
                defect_mask,
                0,
                0,
                center_pack,
                160,
            );
        }

        let holo_nodes_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wrela-obs-holo-tree"),
            size: holo_data.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue.write_buffer(&holo_nodes_buf, 0, &holo_data);

        let upscaler_weights_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wrela-obs-upscaler-weights"),
            size: weights.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue.write_buffer(&upscaler_weights_buf, 0, &weights);

        let base_pixels = (cfg.base_width as u64) * (cfg.base_height as u64);
        let base_frame_bytes = (base_pixels * 4).max(16);
        let base_frame_cur = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wrela-obs-base-cur"),
            size: base_frame_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let base_frame_prev = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wrela-obs-base-prev"),
            size: base_frame_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let tiles_x = (cfg.base_width + 7) / 8;
        let tiles_y = (cfg.base_height + 7) / 8;
        let tile_dirty_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wrela-obs-tile-dirty"),
            size: ((tiles_x as u64) * (tiles_y as u64) * 4).max(16),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let obs_params_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wrela-obs-params"),
            size: 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let out_4k_texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("wrela-obs-4k-texture"),
            size: wgpu::Extent3d {
                width: out_w,
                height: out_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Uint,
            usage: wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });


        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wrela-obs-4k-sdf-shader"),
            source: wgpu::ShaderSource::Wgsl(PERCEPTUAL_4K_SDF_WGSL.into()),
        });

        let bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("wrela-obs-bgl"),
                entries: &[
                    storage_entry(0, true),
                    storage_entry(1, true),
                    storage_entry(2, true),
                    storage_entry(3, false),
                    storage_entry(4, false),
                    storage_entry(5, false),
                    storage_entry(6, true),
                    storage_entry(7, false),
                ],
            });
        let pl = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("wrela-obs-pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
        let mk_pipe = |ep: &str| {
            ctx.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(ep),
                    layout: Some(&pl),
                    module: &shader,
                    entry_point: Some(ep),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };
        let dirty_pipeline = mk_pipe("dirty_tile_classify_pass");
        let vrs_pipeline = mk_pipe("sdf_vrs_reproject_pass");
        let upscale_pipeline = mk_pipe("temporal_upscale_4k_pass");

        Ok(Self {
            ctx,
            cfg,
            audit_report,
            upscaler_weight_bytes,
            frame_counter: std::sync::atomic::AtomicU32::new(0),
            holo_nodes_buf,
            upscaler_weights_buf,
            base_frame_cur,
            base_frame_prev,
            tile_dirty_buf,
            obs_params_buf,
            out_4k_texture,
            scanout,
            bgl,
            dirty_pipeline,
            vrs_pipeline,
            upscale_pipeline,
        })
    }

    pub fn audit_report(&self) -> &WgslAuditReport {
        &self.audit_report
    }

    pub fn upscaler_weight_bytes(&self) -> usize {
        self.upscaler_weight_bytes
    }

    pub fn output_texture(&self) -> &wgpu::Texture {
        &self.out_4k_texture
    }

    /// Encode the complete 4K SDF `@observe` pipeline (dirty-tile classifier ->
    /// HoloTree/over-relaxed VRS + 16-blade `Pga16` reprojection -> `<= 64 KB`
    /// `dot4I8Packed` temporal upscaler -> temporal history copy) directly into
    /// an existing `CommandEncoder` (zero CPU readback, strictly read-only `state_buf`).
    pub fn encode_into(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        state_buf: &wgpu::Buffer,
        cam_dx: i32,
        cam_dy: i32,
        rotor_s_q8: i32,
    ) {
        let scale = self.cfg.upscale_factor.max(1);
        let frame_idx = self
            .frame_counter
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let params: [u32; 8] = [
            self.cfg.base_width,
            self.cfg.base_height,
            scale,
            frame_idx,
            cam_dx as u32,
            cam_dy as u32,
            rotor_s_q8 as u32,
            0,
        ];
        let mut pbytes = [0u8; 32];
        for (i, &w) in params.iter().enumerate() {
            pbytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        self.ctx.queue.write_buffer(&self.obs_params_buf, 0, &pbytes);

        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wrela-obs-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: state_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.holo_nodes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.upscaler_weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.base_frame_cur.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.base_frame_prev.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.tile_dirty_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.obs_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: self.scanout.as_entire_binding(),
                },
            ],
        });

        let tiles_x = self.cfg.base_width.div_ceil(8);
        let tiles_y = self.cfg.base_height.div_ceil(8);
        let total_tiles = tiles_x * tiles_y;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wrela-obs-dirty-tile-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.dirty_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(total_tiles.div_ceil(64), 1, 1);
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wrela-obs-vrs-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.vrs_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(tiles_x, tiles_y, 1);
        }

        let out_w = self.cfg.base_width * scale;
        let out_h = self.cfg.base_height * scale;
        let wg_out_x = out_w.div_ceil(8);
        let wg_out_y = out_h.div_ceil(8);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("wrela-obs-upscale-4k-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.upscale_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_out_x, wg_out_y, 1);
        }

        copy_pixels(encoder, &self.scanout, &self.out_4k_texture);

        // Persist current base frame as temporal history for next frame's Pga16 reprojection.
        let base_bytes =
            ((self.cfg.base_width as u64) * (self.cfg.base_height as u64) * 4).max(16);
        encoder.copy_buffer_to_buffer(
            &self.base_frame_cur,
            0,
            &self.base_frame_prev,
            0,
            base_bytes,
        );
    }

    /// Standalone GPU render into `out_4k_texture` (zero CPU readback).
    pub fn render_frame(
        &self,
        state_buf: &wgpu::Buffer,
        cam_dx: i32,
        cam_dy: i32,
        rotor_s_q8: i32,
    ) -> PerceptualSdfReport {
        let t0 = Instant::now();
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wrela-obs-4k-cmdbuf"),
            });
        self.encode_into(&mut encoder, state_buf, cam_dx, cam_dy, rotor_s_q8);
        self.ctx.queue.submit(Some(encoder.finish()));
        self.ctx.device.poll(wgpu::Maintain::Wait);
        let scale = self.cfg.upscale_factor.max(1);
        PerceptualSdfReport {
            base_width: self.cfg.base_width,
            base_height: self.cfg.base_height,
            output_width: self.cfg.base_width * scale,
            output_height: self.cfg.base_height * scale,
            upscaler_weight_bytes: self.upscaler_weight_bytes,
            zero_float_certified: self.audit_report.zero_float_certified,
            gpu_wall_us: t0.elapsed().as_micros() as u64,
        }
    }

    /// Test/inspection helper: read back live `tile_dirty_flags` from GPU.
    pub fn read_tile_dirty_flags(&self) -> Result<Vec<u32>, GpuError> {
        let tiles_x = self.cfg.base_width.div_ceil(8);
        let tiles_y = self.cfg.base_height.div_ceil(8);
        let n = (tiles_x * tiles_y) as usize;
        let byte_len = ((n * 4) as u64).max(16);
        let staging = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wrela-obs-dirty-readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wrela-obs-dirty-copy"),
            });
        encoder.copy_buffer_to_buffer(&self.tile_dirty_buf, 0, &staging, 0, byte_len);
        self.ctx.queue.submit(Some(encoder.finish()));
        let raw = crate::host::map_and_read_buffer(&self.ctx.device, &staging, byte_len)?;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()));
        }
        Ok(out)
    }

    /// Test/inspection helper: read back rendered RGBA8 pixels from `out_4k_texture`.
    pub fn read_output_pixels(&self) -> Result<Vec<u8>, GpuError> {
        let scale = self.cfg.upscale_factor.max(1);
        let out_w = self.cfg.base_width * scale;
        let out_h = self.cfg.base_height * scale;
        let unpadded_bpr = out_w * 4;
        let padded_bpr = scanout_pitch(out_w);
        let total_bytes = (padded_bpr as u64) * (out_h as u64);

        let staging = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wrela-obs-tex-readback"),
            size: total_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wrela-obs-tex-copy"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.out_4k_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(out_h),
                },
            },
            wgpu::Extent3d {
                width: out_w,
                height: out_h,
                depth_or_array_layers: 1,
            },
        );
        self.ctx.queue.submit(Some(encoder.finish()));
        let raw = crate::host::map_and_read_buffer(&self.ctx.device, &staging, total_bytes)?;
        let mut pixels = Vec::with_capacity((out_w * out_h * 4) as usize);
        for row in 0..out_h as usize {
            let start = row * (padded_bpr as usize);
            pixels.extend_from_slice(&raw[start..start + (unpadded_bpr as usize)]);
        }
        Ok(pixels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perceptual_4k_sdf_zero_float_and_gpu_render() {
        let audit = validate_wgsl_zero_float(PERCEPTUAL_4K_SDF_WGSL)
            .expect("PERCEPTUAL_4K_SDF_WGSL must pass naga zero-float audit");
        assert!(audit.zero_float_certified);
        assert!(audit.storage_buffers <= 8);
        assert!(audit.workgroup_shared_bytes <= 16384);

        let Ok(ctx) = GpuContext::acquire() else {
            eprintln!("[wrela-gpu] skipping live GPU test (no WebGPU adapter)");
            return;
        };
        let pipe = PerceptualSdfPipeline::new(ctx.clone(), PerceptualSdfConfig::default())
            .expect("4K SDF @observe pipeline must compile on GPU");
        assert!(pipe.upscaler_weight_bytes() <= UPSCALER_MAX_WEIGHT_BYTES);

        let state_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-state-ro"),
            size: 1024,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue.write_buffer(&state_buf, 0, &vec![7u8; 1024]);

        let rep = pipe.render_frame(&state_buf, 2, -1, 4);
        assert_eq!(rep.output_width, 3840);
        assert_eq!(rep.output_height, 2160);
        assert!(rep.zero_float_certified);
        assert!(rep.upscaler_weight_bytes <= UPSCALER_MAX_WEIGHT_BYTES);
        eprintln!(
            "[wrela-gpu] 4K SDF @observe rendered {}x{} in {} us (weights={} B)",
            rep.output_width, rep.output_height, rep.gpu_wall_us, rep.upscaler_weight_bytes
        );
    }

    #[test]
    fn perceptual_sdf_non_multiple_of_8_dirty_tiles_and_pixels() {
        let Ok(ctx) = GpuContext::acquire() else {
            eprintln!("[wrela-gpu] skipping live GPU test (no WebGPU adapter)");
            return;
        };
        // Non-multiple-of-8 dimensions exercise uniform workgroupBarrier() safety!
        let cfg = PerceptualSdfConfig {
            base_width: 50,
            base_height: 34,
            upscale_factor: 2,
            holo_cells: 64,
        };
        let pipe = PerceptualSdfPipeline::new(ctx.clone(), cfg)
            .expect("non-multiple-of-8 SDF pipeline must compile");

        let state_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-state-small"),
            size: 1024,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.queue.write_buffer(&state_buf, 0, &vec![19u8; 1024]);

        // Frame 0 + Frame 1 with camera motion + Pga16 rotor
        let _ = pipe.render_frame(&state_buf, 0, 0, 0);
        let _ = pipe.render_frame(&state_buf, 2, -1, 6);

        let dirty = pipe
            .read_tile_dirty_flags()
            .expect("dirty tile readback failed");
        assert!(
            dirty.iter().any(|&f| f == 1),
            "expected dirty_tile_classify_pass to flag active dirty tiles"
        );
        assert!(
            dirty.iter().any(|&f| f == 0),
            "expected clean interior tiles for VRS 2x2 reuse"
        );

        let pixels = pipe.read_output_pixels().expect("pixel readback failed");
        assert_eq!(pixels.len(), (100 * 68 * 4) as usize);
        let non_black = pixels
            .chunks_exact(4)
            .filter(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
            .count();
        assert!(
            non_black > 500,
            "expected substantial non-black rendered 3D SDF pixels, got {non_black}"
        );
        // Verify alpha channel is 255 everywhere (all pixels written by temporal_upscale_4k_pass).
        assert!(pixels.chunks_exact(4).all(|px| px[3] == 255));
    }
}
