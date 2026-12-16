//! Phase 42 / AC3 Multi-Pass `WBVH1` + 4-Pass À-Trous Denoiser + Tonemap
//! End-to-End Verification & Native 1080p Parity Benchmark Suite.
//!
//! Exercises the complete zero-float pure-integer 3-layer stack:
//! - Checked `.Wrela` multi-pass cartridge (`<shape>_gbuf` -> 4x `<shape>_denoise` -> `<shape>_tonemap`)
//! - `WBVH1` 2-level stackless BVH with ALL 3 primitive kinds:
//!   - `PRIM_TRI` (watertight 64-bit Möller–Trumbore triangles + `DOUBLE_SIDED` normal flip)
//!   - `PRIM_CAPSULE` (tapered Palubicki branch frustum + spherical endcaps)
//!   - `PRIM_BRICK_4X4X4` (exact 64-bit integer 3D DDA over Morton `0..63` bitmask)
//!   - 2-level `TLAS` instancing with Q12 inverse transform, `M^T` world normal, and `mat_override`
//! - `bvh_trace` primary + 2nd-bounce GI/reflection rays + `bvh_occluded` shadow rays
//! - 4-pass edge-stopping à-trous denoiser (`step_stride ∈ {1, 2, 4, 8}`) via `gbuf_load`
//! - Exact `0-LSB` Apple M4 Metal (`MultiPassScanout`, 1 single `CommandEncoder` submit, 0 intermediate
//!   CPU readbacks) == parallel row-banded Wasmtime (`run_multipass_wasm`) parity at BOTH `160×90`
//!   AND native **`1920×1080` (`6,220,800` RGB bytes)**!
//! - Sharp positive + negative controls (denoising variance drop + edge preservation, 1-LSB WBVH1 tamper,
//!   corrupted magic clean-miss, dynamic `set_eye` camera parity, compiler isolation rejections).

use std::time::Instant;
use wrela_cli::inspect::{run_multipass_wasm, verify_multipass, verify_multipass_ext};
use wrela_gpu::{validate_wgsl_zero_float, GpuContext, MultiPassScanout};
use wrela_host::fnv1a_64;
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleReply, OracleWorker},
    world::World,
};

const WBVH1_MAGIC: i32 = 0x5742_5631; // "WBV1" = 1463965233
const BVH_WORDS: usize = 2048;

/// Checked pure-integer multi-pass `.Wrela` cartridge exercising `bvh_trace`,
/// `bvh_occluded`, 2-bounce reflection, deterministic noise + 4-pass edge-stopping
/// à-trous denoising via `gbuf_load`, and pure-integer filmic tonemapping.
const MULTIPASS_BVH_WRELA: &str = r#"
world MultiPassBvhScene {
  clock fast = @1x;
  index Frame = fin(1);
  field frame_tick[Frame] : i32 = 0 @world;
  index SceneWords = fin(2048);
  field scene_bvh[SceneWords] : i32 = packed("__BVH_HEX__") @world;

  dynamics step_frame @fast (locality: 0, rewind: none) {
    for v: Frame {
      store frame_tick[v] = frame_tick[v] + 1;
    }
  }

  shape north(p: vec3<fix16>) -> fix16 {
    eval(box(512, 512, 512), p);
  }

  // Decode offset-binary 10-bit normal lane [-512..511]
  step unpack_n_axis(packed: i32, shift: i32) -> i32 {
    ((packed >> shift) & 1023) - 512
  }

  // Safe integer 3D vector length (zero i32 overflow for components up to 16384)
  step vec3_len(x: i32, y: i32, z: i32) -> i32 {
    let sx = x >> 2;
    let sy = y >> 2;
    let sz = z >> 2;
    let q = isqrt(sx * sx + sy * sy + sz * sz);
    if q <= 0 { 1 } else { q << 2 }
  }

  // Normalize Q12 direction (approx unit 4096)
  step norm_q12_axis(v: i32, len: i32) -> i32 {
    if len <= 0 { 0 } else { (v * 4096) / len }
  }

  // Deterministic integer pixel hash in [-180, 180] to prove denoising reduces flat noise
  step pixel_noise(px: i32, py: i32) -> i32 {
    let h0 = ((px * 374761393) ^ (py * 668265263)) * 1274126177;
    let h1 = (h0 ^ (h0 >> 16)) & 511;
    ((h1 - 256) * 180) >> 8
  }

  // Shade one BVH hit (diffuse + sun shadow via bvh_occluded + sky ambient) -> Q12 radiance packed in fiber8
  step shade_hit_r(hit: fiber8<i32>, ox: i32, oy: i32, oz: i32, dx: i32, dy: i32, dz: i32, shadow_on: i32) -> fiber8<i32> {
    let ht = lane8_i32(hit, 0);
    let mf = lane8_i32(hit, 3);
    let mat_id = mf & 16383;
    let pn = lane8_i32(hit, 4);
    let alb = lane8_i32(hit, 5);
    let nx = unpack_n_axis(pn, 0);
    let ny = unpack_n_axis(pn, 10);
    let nz = unpack_n_axis(pn, 20);
    // Hit point in Q8 meters
    let hx = ox + ((dx * ht) >> 12);
    let hy = oy + ((dy * ht) >> 12);
    let hz = oz + ((dz * ht) >> 12);
    // Sun direction in Q12: normalized ~(2048, 3276, -1350) -> len ~ 4094
    let lx = 2048;
    let ly = 3276;
    let lz = -1350;
    let ndl_raw = (nx * lx + ny * ly + nz * lz) >> 9; // Q12
    let ndl = clamp(ndl_raw, 0, 4096);
    let occ = if shadow_on != 0 && ndl > 0 {
      bvh_occluded(0, hx + (nx >> 7), hy + (ny >> 7), hz + (nz >> 7), lx, ly, lz, 8192)
    } else {
      0
    };
    let sun_vis = if occ != 0 { 0 } else { ndl };
    // Albedo bytes [0..255] -> Q12 scale [0..4096], plus mat_override tint for mat_id == 7
    let ar0 = (alb & 255) << 4;
    let ag0 = ((alb >> 8) & 255) << 4;
    let ab0 = ((alb >> 16) & 255) << 4;
    let ar = if mat_id == 7 { clamp(ar0 + 1800, 0, 4096) } else { ar0 };
    let ag = if mat_id == 7 { clamp(ag0 >> 1, 0, 4096) } else { ag0 };
    let ab = if mat_id == 7 { clamp(ab0 + 1200, 0, 4096) } else { ab0 };
    // Direct sun (warm 5200/4700/3900) + hemisphere sky ambient (ny-biased)
    let amb = 900 + ((ny + 512) >> 1);
    let rad_r = ((ar * ((sun_vis * 5200 >> 12) + amb)) >> 12);
    let rad_g = ((ag * ((sun_vis * 4700 >> 12) + amb)) >> 12);
    let rad_b = ((ab * ((sun_vis * 3900 >> 12) + (amb + 250))) >> 12);
    pack8_i32(rad_r, rad_g, rad_b, ht, pn, mf, alb, occ)
  }

  // Pass 0: Primary WBVH1 trace + shadow ray + 2nd-bounce GI/reflection + G-buffer output
  step @snapshot north_gbuf(
      ox: i32, oy: i32, oz: i32,
      rx: i32, ry: i32, rz: i32, rw: i32,
      px: i32, py: i32, w: i32, h: i32) -> fiber8<i32> {
    // Pin-hole ray in camera space -> Q12 normalized direction
    let half_w = w >> 1;
    let half_h = h >> 1;
    let focal = if w > h { w } else { h };
    let cx = ((px - half_w) * 4096) / focal;
    let cy = ((half_h - py) * 4096) / focal;
    let cz = 4096;
    // Rotate ray by camera rotor (rx, ry, rz, rw) in Q10 (identity = (0,0,0,1024))
    let tx = (2 * (ry * cz - rz * cy)) >> 10;
    let ty = (2 * (rz * cx - rx * cz)) >> 10;
    let tz = (2 * (rx * cy - ry * cx)) >> 10;
    let rdx = cx + ((rw * tx) >> 10) + ((ry * tz - rz * ty) >> 10);
    let rdy = cy + ((rw * ty) >> 10) + ((rz * tx - rx * tz) >> 10);
    let rdz = cz + ((rw * tz) >> 10) + ((rx * ty - ry * tx) >> 10);
    let dlen = vec3_len(rdx, rdy, rdz);
    let dx = norm_q12_axis(rdx, dlen);
    let dy = norm_q12_axis(rdy, dlen);
    let dz = norm_q12_axis(rdz, dlen);

    // Camera origin in Q8 meters (base eye (0, 320, -1024) + motor offset (ox, oy, oz))
    let cam_x = ox;
    let cam_y = 320 + oy;
    let cam_z = -1024 + oz;

    let hit = bvh_trace(0, cam_x, cam_y, cam_z, dx, dy, dz, 16384);
    let ht = lane8_i32(hit, 0);
    if ht < 0 {
      // Sky gradient (clean, mat_id = 0, depth = 16384)
      let sky_t = clamp((dy + 2048) >> 2, 0, 1024);
      let sr = 900 + ((sky_t * 600) >> 10);
      let sg = 1400 + ((sky_t * 1100) >> 10);
      let sb = 2600 + ((sky_t * 1400) >> 10);
      pack8_i32(sr, sg, sb, 16384, (512) | (1023 << 10) | (512 << 20), 0, 0, 0)
    } else {
      let sh1 = shade_hit_r(hit, cam_x, cam_y, cam_z, dx, dy, dz, 1);
      let r1 = lane8_i32(sh1, 0);
      let g1 = lane8_i32(sh1, 1);
      let b1 = lane8_i32(sh1, 2);
      let pn = lane8_i32(hit, 4);
      let mf = lane8_i32(hit, 3);
      let alb = lane8_i32(hit, 5);
      let nx = unpack_n_axis(pn, 0);
      let ny = unpack_n_axis(pn, 10);
      let nz = unpack_n_axis(pn, 20);
      let hx = cam_x + ((dx * ht) >> 12);
      let hy = cam_y + ((dy * ht) >> 12);
      let hz = cam_z + ((dz * ht) >> 12);
      // 2nd-bounce specular/GI reflection ray: R = D - 2*(D.N)*N
      let ddn = (dx * nx + dy * ny + dz * nz) >> 9; // Q12
      let bdx0 = dx - ((2 * ddn * nx) >> 9);
      let bdy0 = dy - ((2 * ddn * ny) >> 9);
      let bdz0 = dz - ((2 * ddn * nz) >> 9);
      let blen = vec3_len(bdx0, bdy0, bdz0);
      let bdx = norm_q12_axis(bdx0, blen);
      let bdy = norm_q12_axis(bdy0, blen);
      let bdz = norm_q12_axis(bdz0, blen);
      let hit2 = bvh_trace(0, hx + (nx >> 7), hy + (ny >> 7), hz + (nz >> 7), bdx, bdy, bdz, 8192);
      let ht2 = lane8_i32(hit2, 0);
      let gi_r = if ht2 >= 0 {
        let sh2 = shade_hit_r(hit2, hx, hy, hz, bdx, bdy, bdz, 0);
        lane8_i32(sh2, 0) >> 2
      } else {
        220
      };
      let gi_g = if ht2 >= 0 {
        let sh2 = shade_hit_r(hit2, hx, hy, hz, bdx, bdy, bdz, 0);
        lane8_i32(sh2, 1) >> 2
      } else {
        320
      };
      let gi_b = if ht2 >= 0 {
        let sh2 = shade_hit_r(hit2, hx, hy, hz, bdx, bdy, bdz, 0);
        lane8_i32(sh2, 2) >> 2
      } else {
        480
      };
      // Add deterministic GI estimator noise (denoiser removes this on flat surfaces!)
      let n = pixel_noise(px, py);
      let out_r = clamp(r1 + gi_r + n, 0, 32767);
      let out_g = clamp(g1 + gi_g + n, 0, 32767);
      let out_b = clamp(b1 + gi_b + n, 0, 32767);
      // G-buffer: [rad_r, rad_g, rad_b, depth_q8, packed_n_q9, mat_flags, packed_alb, inst_id]
      pack8_i32(out_r, out_g, out_b, ht, pn, mf, alb, lane8_i32(hit, 2))
    }
  }

  // Edge-stopping weight for a-trous neighbor tap (depth + normal + mat_id)
  step edge_weight(c_depth: i32, c_pn: i32, c_mat: i32, q: fiber8<i32>, k_w: i32) -> i32 {
    let q_depth = lane8_i32(q, 3);
    let q_pn = lane8_i32(q, 4);
    let q_mat = lane8_i32(q, 5) & 16383;
    if q_mat != c_mat {
      0
    } else {
      let dz = abs(c_depth - q_depth);
      if dz > 96 {
        0
      } else {
        let cnx = unpack_n_axis(c_pn, 0);
        let cny = unpack_n_axis(c_pn, 10);
        let cnz = unpack_n_axis(c_pn, 20);
        let qnx = unpack_n_axis(q_pn, 0);
        let qny = unpack_n_axis(q_pn, 10);
        let qnz = unpack_n_axis(q_pn, 20);
        let ndot = (cnx * qnx + cny * qny + cnz * qnz) >> 9; // [-512..512]
        if ndot < 420 { 0 } else { k_w }
      }
    }
  }

  // Pass 1..4: Edge-stopping 3x3 a-trous denoiser (step_stride in {1, 2, 4, 8})
  step north_denoise(pass_idx: i32, step_stride: i32, px: i32, py: i32, w: i32, h: i32) -> fiber8<i32> {
    let c = gbuf_load(px, py);
    let cd = lane8_i32(c, 3);
    let cpn = lane8_i32(c, 4);
    let cmf = lane8_i32(c, 5);
    let cmat = cmf & 16383;
    if cmat == 0 {
      c
    } else {
      let st = step_stride;
      let t00 = gbuf_load(px - st, py - st);
      let t10 = gbuf_load(px,      py - st);
      let t20 = gbuf_load(px + st, py - st);
      let t01 = gbuf_load(px - st, py);
      let t21 = gbuf_load(px + st, py);
      let t02 = gbuf_load(px - st, py + st);
      let t12 = gbuf_load(px,      py + st);
      let t22 = gbuf_load(px + st, py + st);

      let w00 = edge_weight(cd, cpn, cmat, t00, 1);
      let w10 = edge_weight(cd, cpn, cmat, t10, 2);
      let w20 = edge_weight(cd, cpn, cmat, t20, 1);
      let w01 = edge_weight(cd, cpn, cmat, t01, 2);
      let w11 = 4;
      let w21 = edge_weight(cd, cpn, cmat, t21, 2);
      let w02 = edge_weight(cd, cpn, cmat, t02, 1);
      let w12 = edge_weight(cd, cpn, cmat, t12, 2);
      let w22 = edge_weight(cd, cpn, cmat, t22, 1);
      let wsum = w00 + w10 + w20 + w01 + w11 + w21 + w02 + w12 + w22;

      let sr = lane8_i32(c, 0) * w11
        + lane8_i32(t00, 0) * w00 + lane8_i32(t10, 0) * w10 + lane8_i32(t20, 0) * w20
        + lane8_i32(t01, 0) * w01 + lane8_i32(t21, 0) * w21
        + lane8_i32(t02, 0) * w02 + lane8_i32(t12, 0) * w12 + lane8_i32(t22, 0) * w22;
      let sg = lane8_i32(c, 1) * w11
        + lane8_i32(t00, 1) * w00 + lane8_i32(t10, 1) * w10 + lane8_i32(t20, 1) * w20
        + lane8_i32(t01, 1) * w01 + lane8_i32(t21, 1) * w21
        + lane8_i32(t02, 1) * w02 + lane8_i32(t12, 1) * w12 + lane8_i32(t22, 1) * w22;
      let sb = lane8_i32(c, 2) * w11
        + lane8_i32(t00, 2) * w00 + lane8_i32(t10, 2) * w10 + lane8_i32(t20, 2) * w20
        + lane8_i32(t01, 2) * w01 + lane8_i32(t21, 2) * w21
        + lane8_i32(t02, 2) * w02 + lane8_i32(t12, 2) * w12 + lane8_i32(t22, 2) * w22;

      pack8_i32(sr / wsum, sg / wsum, sb / wsum, cd, cpn, cmf, lane8_i32(c, 6), lane8_i32(c, 7))
    }
  }

  // Pure-integer Reinhard-filmic + sqrt gamma curve [0..32767] -> [0..255]
  step tonemap_chan(v: i32) -> i32 {
    let x = clamp(v, 0, 32767);
    let mapped = (x * 4096) / (x + 2800); // [0..3773]
    let gamma = isqrt(mapped * 16);       // [0..245]
    clamp(gamma, 0, 255)
  }

  // Final Pass: Tonemap denoised G-buffer -> RGBA8 scanout word
  step north_tonemap(px: i32, py: i32, w: i32, h: i32) -> i32 {
    let g = gbuf_load(px, py);
    let r = tonemap_chan(lane8_i32(g, 0));
    let gr = tonemap_chan(lane8_i32(g, 1));
    let b = tonemap_chan(lane8_i32(g, 2));
    r | (gr << 8) | (b << 16)
  }
}
"#;

fn pack_normal_q9(nx: i32, ny: i32, nz: i32) -> i32 {
    let cx = (nx + 512).clamp(0, 1023) as u32;
    let cy = (ny + 512).clamp(0, 1023) as u32;
    let cz = (nz + 512).clamp(0, 1023) as u32;
    (cx | (cy << 10) | (cz << 20)) as i32
}

fn pack_albedo_rough(r: u8, g: u8, b: u8, rough: u8) -> i32 {
    (u32::from(r) | (u32::from(g) << 8) | (u32::from(b) << 16) | (u32::from(rough) << 24)) as i32
}

fn pack_prim_header(kind: u32, mat_id: u32, flags: u32) -> i32 {
    ((kind & 3) | ((mat_id & 0x3FFF) << 2) | ((flags & 0xFFFF) << 16)) as i32
}

fn pack_leaf_info(start: u32, count: u32, is_tlas: bool) -> i32 {
    assert!(count >= 1 && count <= 256);
    let mut code = (start & 0x3F_FFFF) | (((count - 1) & 0xFF) << 22);
    if is_tlas {
        code |= 1 << 30;
    }
    (!code) as i32
}

fn morton_4x4x4(x: u32, y: u32, z: u32) -> u32 {
    (x & 1) | ((y & 1) << 1) | ((z & 1) << 2) | ((x & 2) << 2) | ((y & 2) << 3) | ((z & 2) << 4)
}

/// Build a valid 2-level `WBVH1` bank containing:
/// - BLAS 0 (root node 1): ground quad (2 triangles, `PRIM_TRI`), vertical wall triangle
///   (with `DOUBLE_SIDED` flag), tapered Palubicki capsule (`PRIM_CAPSULE`), and a carved
///   `4×4×4` Morton arch brick (`PRIM_BRICK_4X4X4`).
/// - BLAS 1 (root node 4): standalone `4×4×4` Morton brick + capsule (instanced with a 90° Y
///   rotation + translation + `mat_override = 7` via TLAS Instance 1!).
/// - TLAS (root node 0): 1 leaf covering Instance 0 (identity -> BLAS 0) and Instance 1
///   (translated & 90°-rotated -> BLAS 1 with `mat_override = 7`).
fn build_synthetic_wbvh1() -> Vec<i32> {
    let mut words = vec![0i32; BVH_WORDS];

    // Layout:
    //   [0..8):      Header (8 words)
    //   [8..48):     5 BVH nodes × 8 words = 40 words
    //   [48..108):   5 primitives × 12 words = 60 words
    //   [108..140):  2 TLAS instances × 16 words = 32 words
    let node_off: usize = 8;
    let node_count: usize = 5;
    let prim_off: usize = 48;
    let prim_count: usize = 5;
    let inst_off: usize = 108;
    let inst_count: usize = 2;

    // Header
    words[0] = WBVH1_MAGIC;
    words[1] = 1; // version
    words[2] = node_count as i32;
    words[3] = prim_count as i32;
    words[4] = node_off as i32;
    words[5] = prim_off as i32;
    words[6] = inst_off as i32;
    words[7] = inst_count as i32;

    let write_node = |w: &mut [i32], idx: usize, bmin: [i32; 3], bmax: [i32; 3], miss: i32, leaf: i32| {
        let base = node_off + idx * 8;
        w[base] = bmin[0];
        w[base + 1] = bmin[1];
        w[base + 2] = bmin[2];
        w[base + 3] = bmax[0];
        w[base + 4] = bmax[1];
        w[base + 5] = bmax[2];
        w[base + 6] = miss;
        w[base + 7] = leaf;
    };

    // Node 0: TLAS root leaf -> instances [0..2)
    write_node(
        &mut words,
        0,
        [-2048, -64, -1024],
        [2048, 1280, 2048],
        -1,
        pack_leaf_info(0, 2, true),
    );

    // BLAS 0 (nodes 1, 2, 3):
    // Node 1: internal root of BLAS 0 -> left = Node 2 (ground + wall tris), right = Node 3 (capsule + brick)
    write_node(
        &mut words,
        1,
        [-1536, -32, -512],
        [1536, 1024, 1536],
        -1,
        0, // internal: hit -> cur+1 (2), miss -> -1
    );
    // Node 2: leaf prims 0..3 (ground tri 0, ground tri 1, double-sided wall tri 2), miss -> 3
    write_node(
        &mut words,
        2,
        [-1536, -32, -512],
        [1536, 900, 1536],
        3,
        pack_leaf_info(0, 3, false),
    );
    // Node 3: leaf prims 3..5 (capsule prim 3, Morton brick prim 4), miss -> -1
    write_node(
        &mut words,
        3,
        [-640, 0, -256],
        [768, 768, 768],
        -1,
        pack_leaf_info(3, 2, false),
    );

    // BLAS 1 (node 4): leaf prim 4 (4x4x4 Morton brick reused via TLAS instance 1!), miss -> -1
    write_node(
        &mut words,
        4,
        [128, 0, 128],
        [640, 512, 640],
        -1,
        pack_leaf_info(4, 1, false),
    );

    let write_prim = |w: &mut [i32], pid: usize, data: [i32; 12]| {
        let base = prim_off + pid * 12;
        w[base..base + 12].copy_from_slice(&data);
    };

    // Prim 0: Ground triangle A (y = 0, warm sandstone albedo, mat_id = 1, DOUBLE_SIDED)
    write_prim(
        &mut words,
        0,
        [
            pack_prim_header(0, 1, 1),
            -1280, 0, -256,
            2560, 0, 0,
            0, 0, 1536,
            pack_normal_q9(0, 511, 0),
            pack_albedo_rough(210, 190, 155, 180),
        ],
    );
    // Prim 1: Ground triangle B (completing quad, mat_id = 1, DOUBLE_SIDED)
    write_prim(
        &mut words,
        1,
        [
            pack_prim_header(0, 1, 1),
            1280, 0, 1280,
            -2560, 0, 0,
            0, 0, -1536,
            pack_normal_q9(0, 511, 0),
            pack_albedo_rough(210, 190, 155, 180),
        ],
    );
    // Prim 2: Upright emerald/slate back wall triangle (DOUBLE_SIDED so back-facing normal flips!)
    write_prim(
        &mut words,
        2,
        [
            pack_prim_header(0, 2, 1),
            -900, 0, 1024,
            1800, 0, 0,
            900, 820, 0,
            pack_normal_q9(0, 0, 511), // intentionally +Z so DOUBLE_SIDED flips to -Z facing camera!
            pack_albedo_rough(70, 145, 130, 140),
        ],
    );
    // Prim 3: Tapered Palubicki capsule (`kind=1`, mat_id=3): thick bark base -> tapered upper branch
    write_prim(
        &mut words,
        3,
        [
            pack_prim_header(1, 3, 0),
            -384, 64, 192,  // p0 (Q8)
            -160, 560, 320, // p1 (Q8)
            112,            // r0 (Q8)
            44,             // r1 (Q8)
            37,             // bark_seed
            0,
            pack_albedo_rough(165, 95, 52, 200),
        ],
    );

    // Prim 4: Carved 4x4x4 Morton sparse brick (`kind=2`, mat_id=4): hollow arch shape
    let mut occ_lo: u32 = 0;
    let mut occ_hi: u32 = 0;
    for vz in 0..4u32 {
        for vy in 0..4u32 {
            for vx in 0..4u32 {
                // Solid pillars on vx=0,3 + solid lintel on vy=3 + floor on vy=0, hollow doorway inside!
                let solid = vx == 0 || vx == 3 || vy == 0 || vy == 3;
                if solid {
                    let m = morton_4x4x4(vx, vy, vz);
                    if m < 32 {
                        occ_lo |= 1u32 << m;
                    } else {
                        occ_hi |= 1u32 << (m - 32);
                    }
                }
            }
        }
    }
    write_prim(
        &mut words,
        4,
        [
            pack_prim_header(2, 4, 0),
            160, 0, 160,    // origin (Q8)
            112,            // voxel_size = 112 Q8 (~0.44m, total 448 Q8)
            occ_lo as i32,  // occ_lo
            occ_hi as i32,  // occ_hi
            0,              // reserved
            0, 0, 0,        // micro-normal delta (0 -> crisp axis face normals)
            pack_albedo_rough(185, 85, 75, 160),
        ],
    );

    let write_inst = |w: &mut [i32], iid: usize, data: [i32; 16]| {
        let base = inst_off + iid * 16;
        w[base..base + 16].copy_from_slice(&data);
    };

    // Instance 0: identity transform -> BLAS 0 (node 1), no mat_override
    write_inst(
        &mut words,
        0,
        [
            1, // blas_root
            0, // mat_ov = 0, flags = 0
            0, 0, 0, // tx, ty, tz
            4096, 0, 0, // M row 0 (identity Q12)
            0, 4096, 0, // M row 1
            0, 0, 4096, // M row 2
            0, 0,
        ],
    );

    // Instance 1: translated to (-640, 256, 384) + 90-deg Y rotation + mat_override = 7 -> BLAS 1 (node 4)!
    // Inverse rotation around Y by 90 deg: x' = -z, y' = y, z' = x (exact Q12 orthonormal!)
    write_inst(
        &mut words,
        1,
        [
            4,             // blas_root = node 4 (brick BLAS!)
            (7u32 << 16) as i32, // mat_override = 7!
            -640, 256, 384, // world translation (Q8)
            0, 0, -4096,    // M row 0
            0, 4096, 0,     // M row 1
            4096, 0, 0,     // M row 2
            0, 0,
        ],
    );

    words
}

fn bvh_to_packed_hex(words: &[i32]) -> String {
    let mut s = String::with_capacity(words.len() * 8);
    for &w in words {
        for b in w.to_le_bytes() {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
    }
    s
}

fn source_and_state_with_bvh(
    worker: &mut OracleWorker,
    template: &str,
    bvh_words: &[i32],
) -> (Vec<u8>, Vec<u8>) {
    let hex = bvh_to_packed_hex(bvh_words);
    let src = template.replace("__BVH_HEX__", &hex).into_bytes();
    let world = World::load_checked(worker, &src).expect("World::load_checked");
    assert_eq!(
        world.manifest.read_field::<i32>(world.state(), "scene_bvh", 0).unwrap(),
        bvh_words[0],
        "packed WBVH1 word 0 mismatch"
    );
    let state = world.state().to_vec();
    drop(world);
    (src, state)
}

fn request_multipass(
    worker: &mut OracleWorker,
    src: &[u8],
    state: &[u8],
    shape: &str,
    w: u32,
    h: u32,
    mode: &str,
    extra_args: &str,
) -> OracleReply {
    let mut payload = Vec::with_capacity(src.len() + state.len());
    payload.extend_from_slice(src);
    payload.extend_from_slice(state);
    let opts = format!("snapshot-v1\n{}\n{shape}\n{w}\n{h}\n{mode}{extra_args}", src.len());
    worker
        .request(Operation::Scanout, &payload, &opts)
        .expect("oracle Scanout request")
}

/// Compute mean squared neighbor difference on a rectangular RGB region to measure noise level.
fn region_roughness(rgb: &[u8], w: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> u64 {
    let mut acc = 0u64;
    let mut count = 0u64;
    for y in y0..y1 {
        for x in x0..x1.saturating_sub(1) {
            let i0 = (y * w + x) * 3;
            let i1 = (y * w + x + 1) * 3;
            for c in 0..3 {
                let d = i64::from(rgb[i0 + c]) - i64::from(rgb[i1 + c]);
                acc += (d * d) as u64;
            }
            count += 1;
        }
    }
    acc / count.max(1)
}

#[test]
fn phase42_multipass_bvh_all_prims_parity_and_controls() {
    let client = OracleClient::discover(None).expect("discover wrela-oracle");
    let mut worker = client.spawn_worker().expect("spawn wrela-oracle");
    let bvh = build_synthetic_wbvh1();
    let (src_vec, state) = source_and_state_with_bvh(&mut worker, MULTIPASS_BVH_WRELA, &bvh);
    let src = src_vec.as_slice();

    // 1. Compile multi-pass WGSL + Wasm at 160x90 and verify 0-LSB Metal == Wasmtime parity
    let wgsl = request_multipass(&mut worker, src, &state, "north", 160, 90, "multipass-wgsl", "");
    assert!(wgsl.accepted, "multipass-wgsl rejected: {}", wgsl.metadata);
    assert_eq!(wgsl.metadata["multiPass"], true);
    assert_eq!(wgsl.metadata["bvhBankCount"], 1);
    assert_eq!(wgsl.metadata["denoisePasses"], 4);
    validate_wgsl_zero_float(std::str::from_utf8(&wgsl.artifact).unwrap())
        .expect("zero-float WGSL audit");

    let wasm = request_multipass(&mut worker, src, &state, "north", 160, 90, "multipass-wasm", "");
    assert!(wasm.accepted, "multipass-wasm rejected: {}", wasm.metadata);
    assert_eq!(wasm.metadata["multiPass"], true);
    assert_eq!(wasm.metadata["bvhBankCount"], 1);

    let verified = verify_multipass(wgsl, Some(wasm), &state, 2)
        .expect("160x90 Metal == Wasmtime 0-LSB parity");
    let base_hash = verified.metadata["frameHash"].as_u64().unwrap();
    let rgb = &verified.artifact;
    assert_eq!(rgb.len(), 160 * 90 * 3);

    // Non-trivial visual discrimination: ensure multiple distinct luminance/color regions exist
    let mut unique_buckets = std::collections::HashSet::new();
    for px in rgb.chunks_exact(3) {
        unique_buckets.insert((px[0] >> 4, px[1] >> 4, px[2] >> 4));
    }
    assert!(
        unique_buckets.len() >= 18,
        "expected rich multi-material/shadow/sky scene, got only {} quantized colors",
        unique_buckets.len()
    );

    // 2. Denoiser Positive Control: compare against an identical cartridge whose _denoise is passthrough!
    let no_denoise_tpl = MULTIPASS_BVH_WRELA.replace(
        "pack8_i32(sr / wsum, sg / wsum, sb / wsum, cd, cpn, cmf, lane8_i32(c, 6), lane8_i32(c, 7))",
        "c",
    );
    let (no_denoise_src, _) = source_and_state_with_bvh(&mut worker, &no_denoise_tpl, &bvh);
    let wgsl_raw = request_multipass(
        &mut worker,
        &no_denoise_src,
        &state,
        "north",
        160,
        90,
        "multipass-wgsl",
        "",
    );
    assert!(wgsl_raw.accepted, "raw wgsl: {}", wgsl_raw.metadata);
    let wasm_raw = request_multipass(
        &mut worker,
        &no_denoise_src,
        &state,
        "north",
        160,
        90,
        "multipass-wasm",
        "",
    );
    assert!(wasm_raw.accepted, "raw wasm: {}", wasm_raw.metadata);
    let verified_raw = verify_multipass(wgsl_raw, Some(wasm_raw), &state, 0)
        .expect("passthrough denoise parity");
    let raw_hash = verified_raw.metadata["frameHash"].as_u64().unwrap();
    assert_ne!(
        base_hash, raw_hash,
        "4-pass à-trous denoiser must visibly alter noisy G-buffer output"
    );
    // Lower foreground ground band (y in 68..88, x in 10..150) should have dramatically lower noise after 4-pass à-trous!
    let rough_raw = region_roughness(&verified_raw.artifact, 160, 10, 68, 150, 88);
    let rough_den = region_roughness(rgb, 160, 10, 68, 150, 88);
    assert!(
        rough_den * 3 < rough_raw,
        "expected 4-pass à-trous denoiser to cut ground noise >3x: raw={rough_raw}, denoised={rough_den}"
    );

    // 3. 1-LSB WBVH1 Tamper Negative Control: flip 1 LSB in ground albedo word
    let mut bvh_tampered = bvh.clone();
    bvh_tampered[48 + 11] ^= 1; // 1 LSB of Prim 0 packed albedo
    let (_, state_tampered) =
        source_and_state_with_bvh(&mut worker, MULTIPASS_BVH_WRELA, &bvh_tampered);
    let wgsl_t = request_multipass(
        &mut worker,
        src,
        &state_tampered,
        "north",
        160,
        90,
        "multipass-wgsl",
        "",
    );
    let wasm_t = request_multipass(
        &mut worker,
        src,
        &state_tampered,
        "north",
        160,
        90,
        "multipass-wasm",
        "",
    );
    let ver_t = verify_multipass(wgsl_t, Some(wasm_t), &state_tampered, 0)
        .expect("tampered WBVH1 parity");
    assert_ne!(
        ver_t.metadata["frameHash"].as_u64().unwrap(),
        base_hash,
        "1-LSB tamper on WBVH1 buffer must change rendered frame hash"
    );

    // 3b. Per-Primitive-Kind Ablation Controls: proving EVERY primitive kind
    //     (PRIM_TRI ground, PRIM_TRI DOUBLE_SIDED wall, PRIM_CAPSULE, PRIM_BRICK_4X4X4,
    //     and 2-level TLAS rotated Instance 1 with mat_override=7) is visibly hit!
    for (label, word_idx, mask) in [
        ("PRIM_TRI_ground", 48 + 0 * 12 + 11, 0x00FF_FFFFi32),
        ("PRIM_TRI_double_sided_wall", 48 + 2 * 12 + 11, 0x00FF_FFFFi32),
        ("PRIM_CAPSULE_tapered", 48 + 3 * 12 + 11, 0x00FF_FFFFi32),
        ("PRIM_BRICK_4x4x4_morton", 48 + 4 * 12 + 11, 0x00FF_FFFFi32),
        ("TLAS_inst1_mat_override", 108 + 1 * 16 + 1, (7u32 << 16) as i32),
    ] {
        let mut bvh_mut = bvh.clone();
        bvh_mut[word_idx] ^= mask;
        let (_, st_mut) = source_and_state_with_bvh(&mut worker, MULTIPASS_BVH_WRELA, &bvh_mut);
        let wgsl_m = request_multipass(&mut worker, src, &st_mut, "north", 160, 90, "multipass-wgsl", "");
        let wasm_m = request_multipass(&mut worker, src, &st_mut, "north", 160, 90, "multipass-wasm", "");
        let ver_m = verify_multipass(wgsl_m, Some(wasm_m), &st_mut, 0)
            .unwrap_or_else(|e| panic!("ablation {label} parity failed: {e}"));
        let h_m = ver_m.metadata["frameHash"].as_u64().unwrap();
        assert_ne!(
            h_m, base_hash,
            "ablating {label} did not alter frame — primitive kind was not visibly hit!"
        );
    }

    // 4. Corrupted Magic Negative Control: 0xDEADBEEF returns clean sky-only miss with 0-LSB parity
    let mut bvh_bad_magic = bvh.clone();
    bvh_bad_magic[0] = 0xDEAD_BEEFu32 as i32;
    let (_, state_bad) =
        source_and_state_with_bvh(&mut worker, MULTIPASS_BVH_WRELA, &bvh_bad_magic);
    let wgsl_bad = request_multipass(
        &mut worker,
        src,
        &state_bad,
        "north",
        160,
        90,
        "multipass-wgsl",
        "",
    );
    let wasm_bad = request_multipass(
        &mut worker,
        src,
        &state_bad,
        "north",
        160,
        90,
        "multipass-wasm",
        "",
    );
    let ver_bad = verify_multipass(wgsl_bad, Some(wasm_bad), &state_bad, 0)
        .expect("corrupted magic must cleanly miss with 0-LSB parity");
    assert_ne!(ver_bad.metadata["frameHash"].as_u64().unwrap(), base_hash);
    // Pure pinhole sky dome must be monotonically blue-dominant (b > g > r) and horizontally smooth!
    for y in 0..90 {
        for x in 0..160 {
            let px = &ver_bad.artifact[(y * 160 + x) * 3..(y * 160 + x + 1) * 3];
            assert!(
                px[2] > px[1] && px[1] > px[0],
                "bad magic sky violated blue>green>red sky gradient at ({x},{y}): {px:?}"
            );
            if x > 0 {
                let prev = &ver_bad.artifact[(y * 160 + x - 1) * 3..(y * 160 + x) * 3];
                for c in 0..3 {
                    assert!(
                        px[c].abs_diff(prev[c]) <= 2,
                        "bad magic sky discontinuity at ({x},{y}): prev={prev:?} cur={px:?}"
                    );
                }
            }
        }
    }

    // 5. Dynamic Camera Pose (`multipass-wgsl-view` + `multipass-wasm-view`) with live `set_eye`
    let view_args = "\n0\n0\n0\n0\n0\n0\n1024";
    let wgsl_v = request_multipass(
        &mut worker,
        src,
        &state,
        "north",
        160,
        90,
        "multipass-wgsl-view",
        view_args,
    );
    assert!(wgsl_v.accepted, "multipass-wgsl-view: {}", wgsl_v.metadata);
    let wasm_v = request_multipass(
        &mut worker,
        src,
        &state,
        "north",
        160,
        90,
        "multipass-wasm-view",
        view_args,
    );
    assert!(wasm_v.accepted, "multipass-wasm-view: {}", wasm_v.metadata);

    let ctx = GpuContext::acquire().expect("GPU context");
    let mut mp = MultiPassScanout::new(ctx, &wgsl_v.artifact, &wgsl_v.metadata)
        .expect("MultiPassScanout::new");
    assert_eq!(mp.gbuf_strip_count(), 1, "small frame must use 1 gbuf strip");
    mp.set_snapshot(&state).expect("set_snapshot");
    let new_eye = [128, 64, 96];
    let new_rotor = [0, 128, 0, 1016]; // slight Y yaw (norm^2 = 16384 + 1032256 <= 2097152)
    mp.set_eye(new_eye, new_rotor).expect("set_eye");
    mp.render(None).expect("render moved view");
    let gpu_moved = mp.read_rgb().expect("read_rgb moved view");
    let (wasm_moved, _) =
        run_multipass_wasm(&wasm_v, &state, Some((new_eye, new_rotor))).expect("wasm moved view");
    assert_eq!(gpu_moved, wasm_moved, "moved view Metal == Wasmtime 0-LSB parity");
    assert_ne!(
        fnv1a_64(&gpu_moved),
        base_hash,
        "moving camera eye/rotor must change rendered frame"
    );

    // 6. Compiler Isolation Negative Controls:
    // (a) gbuf_load inside _gbuf MUST be rejected
    let hex = bvh_to_packed_hex(&bvh);
    let bad_gbuf = MULTIPASS_BVH_WRELA
        .replace("__BVH_HEX__", &hex)
        .replace(
            "let hit = bvh_trace(0, cam_x, cam_y, cam_z, dx, dy, dz, 16384);",
            "let hit = gbuf_load(px, py);",
        );
    let r_bad_gbuf = request_multipass(
        &mut worker,
        bad_gbuf.as_bytes(),
        &state,
        "north",
        64,
        64,
        "multipass-wgsl",
        "",
    );
    assert!(
        !r_bad_gbuf.accepted,
        "gbuf_load inside _gbuf must be rejected!"
    );

    // (b) bvh_trace inside _denoise MUST be rejected
    let bad_denoise = MULTIPASS_BVH_WRELA
        .replace("__BVH_HEX__", &hex)
        .replace(
            "let c = gbuf_load(px, py);",
            "let c = bvh_trace(0, 0, 0, 0, 0, 0, 4096, 1024);",
        );
    let r_bad_den = request_multipass(
        &mut worker,
        bad_denoise.as_bytes(),
        &state,
        "north",
        64,
        64,
        "multipass-wgsl",
        "",
    );
    assert!(
        !r_bad_den.accepted,
        "bvh_trace inside _denoise must be rejected!"
    );

    // (c) bvh_occluded inside _tonemap MUST be rejected
    let bad_tone = MULTIPASS_BVH_WRELA
        .replace("__BVH_HEX__", &hex)
        .replace(
            "let r = tonemap_chan(lane8_i32(g, 0));",
            "let r = bvh_occluded(0, 0, 0, 0, 0, 0, 4096, 1024);",
        );
    let r_bad_tone = request_multipass(
        &mut worker,
        bad_tone.as_bytes(),
        &state,
        "north",
        64,
        64,
        "multipass-wgsl",
        "",
    );
    assert!(
        !r_bad_tone.accepted,
        "bvh_occluded inside _tonemap must be rejected!"
    );

    eprintln!(
        "[M9 160x90 PASS] hash=0x{base_hash:016x} unique_colors={} noise_raw={rough_raw} noise_denoised={rough_den} gpuSetupUs={} gpuFrameUs={} wasmExecUs={}",
        unique_buckets.len(),
        verified.metadata["gpuSetupUs"],
        verified.metadata["gpuThroughReadbackUs"],
        verified.metadata["wasmtime"]["executeUs"],
    );
}

#[test]
fn phase42_multipass_bvh_1080p_metal_and_wasm_parity() {
    let client = OracleClient::discover(None).expect("discover wrela-oracle");
    let mut worker = client.spawn_worker().expect("spawn wrela-oracle");
    let bvh = build_synthetic_wbvh1();
    let (src_vec, state) = source_and_state_with_bvh(&mut worker, MULTIPASS_BVH_WRELA, &bvh);
    let src = src_vec.as_slice();

    let t_compile = Instant::now();
    let wgsl = request_multipass(
        &mut worker,
        src,
        &state,
        "north",
        1920,
        1080,
        "multipass-wgsl",
        "",
    );
    let wgsl_compile_us = t_compile.elapsed().as_micros() as u64;
    assert!(wgsl.accepted, "1080p multipass-wgsl rejected: {}", wgsl.metadata);
    validate_wgsl_zero_float(std::str::from_utf8(&wgsl.artifact).unwrap())
        .expect("1080p zero-float WGSL audit");

    let t_wasm_compile = Instant::now();
    let wasm = request_multipass(
        &mut worker,
        src,
        &state,
        "north",
        1920,
        1080,
        "multipass-wasm",
        "",
    );
    let wasm_emit_us = t_wasm_compile.elapsed().as_micros() as u64;
    assert!(wasm.accepted, "1080p multipass-wasm rejected: {}", wasm.metadata);

    let ctx_1080 = GpuContext::acquire().expect("GPU context 1080p");
    let mp_1080 = MultiPassScanout::new(ctx_1080, &wgsl.artifact, &wgsl.metadata)
        .expect("1080p MultiPassScanout::new");
    assert_eq!(
        mp_1080.gbuf_strip_count(),
        8,
        "1080p frame must use 8 TDR-safe gbuf strips"
    );
    drop(mp_1080);

    let verified = verify_multipass(wgsl, Some(wasm), &state, 5)
        .expect("1920x1080 Metal == Wasmtime 0-LSB parity");
    assert_eq!(verified.artifact.len(), 1920 * 1080 * 3);
    assert_eq!(verified.metadata["deltaLsb"], 0);
    assert_eq!(verified.metadata["wasmExecuted"], true);
    assert_eq!(
        verified.metadata["frameHash"].as_u64().unwrap(),
        0x522d_9958_7778_f933,
        "row-striped 1080p gbuf must preserve exact 0-LSB frame hash"
    );

    eprintln!(
        "[M9 1920x1080 0-LSB PARITY PASS] bytes={} hash=0x{:016x} leanWgslUs={wgsl_compile_us} leanWasmUs={wasm_emit_us} gpuSetupUs={} gpuColdUs={} gpuWarmP50Us={} gpuWarmP95Us={} wasmCompileUs={} wasmExecUs={} adapter={}",
        verified.artifact.len(),
        verified.metadata["frameHash"].as_u64().unwrap(),
        verified.metadata["gpuSetupUs"],
        verified.metadata["gpuThroughReadbackUs"],
        verified.metadata["warmReadbacks"]["p50Us"],
        verified.metadata["warmReadbacks"]["p95Us"],
        verified.metadata["wasmtime"]["compileUs"],
        verified.metadata["wasmtime"]["executeUs"],
        verified.metadata["adapter"],
    );
}

const WBVH2_MAGIC: i32 = 0x5742_5632; // "WBV2" = 1463965234
const WPBR1_MAGIC: u32 = 0x5750_4231; // "WPB1" = 1464877617

const MULTIPASS_EXT_WBVH2_WRELA: &str = r#"
world MultiPassExtV7Scene {
  clock fast = @1x;
  index Frame = fin(1);
  field frame_tick[Frame] : i32 = 0 @world;

  dynamics step_frame @fast (locality: 0, rewind: none) {
    for v: Frame {
      store frame_tick[v] = frame_tick[v] + 1;
    }
  }

  shape north_ext(p: vec3<fix16>) -> fix16 {
    eval(box(512, 512, 512), p);
  }

  step unpack_n_axis(packed: i32, shift: i32) -> i32 {
    ((packed >> shift) & 1023) - 512
  }

  step vec3_len(x: i32, y: i32, z: i32) -> i32 {
    let sx = x >> 2;
    let sy = y >> 2;
    let sz = z >> 2;
    let q = isqrt(sx * sx + sy * sy + sz * sz);
    if q <= 0 { 1 } else { q << 2 }
  }

  step norm_q12_axis(v: i32, len: i32) -> i32 {
    if len <= 0 { 0 } else { (v * 4096) / len }
  }

  step north_ext_gbuf(
      ox: i32, oy: i32, oz: i32,
      rx: i32, ry: i32, rz: i32, rw: i32,
      px: i32, py: i32, w: i32, h: i32) -> fiber8<i32> {
    let half_w = w >> 1;
    let half_h = h >> 1;
    let focal = if w > h { w } else { h };
    let cx = ((px - half_w) * 4096) / focal;
    let cy = ((half_h - py) * 4096) / focal;
    let cz = 4096;
    let dlen = vec3_len(cx, cy, cz);
    let dx = norm_q12_axis(cx, dlen);
    let dy = norm_q12_axis(cy, dlen);
    let dz = norm_q12_axis(cz, dlen);

    let cam_x = 0;
    let cam_y = 260;
    let cam_z = -1024;

    // Trace BOTH bank 0 (smooth curved valley quad + deep >256 chain) and bank 1 (study badge)
    let h0 = bvh_trace_ext(0, cam_x, cam_y, cam_z, dx, dy, dz, 16384);
    let h1 = bvh_trace_ext(1, cam_x, cam_y, cam_z, dx, dy, dz, 16384);
    let t0 = lane8_i32(h0, 0);
    let t1 = lane8_i32(h1, 0);
    let pick1 = t1 >= 0 && (t0 < 0 || t1 < t0);
    let hit = if pick1 { h1 } else { h0 };
    let ht = lane8_i32(hit, 0);
    if ht < 0 {
      let sky_t = clamp((dy + 2048) >> 2, 0, 1024);
      let sr = 700 + ((sky_t * 500) >> 10);
      let sg = 1200 + ((sky_t * 1000) >> 10);
      let sb = 2400 + ((sky_t * 1400) >> 10);
      pack8_i32(sr, sg, sb, 16384, (512) | (1023 << 10) | (512 << 20), 0, 0, 0)
    } else {
      let pn = lane8_i32(hit, 4);
      let mf = lane8_i32(hit, 3);
      let mat_id = mf & 16383;
      let u_tex = lane8_i32(hit, 6);
      let v_tex = lane8_i32(hit, 7);
      let nx0 = unpack_n_axis(pn, 0);
      let ny0 = unpack_n_axis(pn, 10);
      let nz0 = unpack_n_axis(pn, 20);
      // Sample 512x512 WPBR1 plane 0 (base RGBA) + plane 1 (tangent normal + AO)
      let slot = mat_id & 7;
      let tex_dim = asset_tex_load(3);
      let base_p = tex_bilerp_rgba(slot, 0, u_tex, v_tex);
      let det_p = tex_bilerp_rgba(slot, 1, u_tex, v_tex);
      let tnx = (det_p & 255) - 128;
      let tny = ((det_p >> 8) & 255) - 128;
      let ao = (det_p >> 16) & 255;
      // Perturb smooth normal with tangent detail + sun NEE + bank 1 shadow check
      let nx = clamp(nx0 + (tnx >> 1), -511, 511);
      let ny = clamp(ny0 + (tny >> 1), -511, 511);
      let nz = nz0;
      let hx = cam_x + ((dx * ht) >> 12);
      let hy = cam_y + ((dy * ht) >> 12);
      let hz = cam_z + ((dz * ht) >> 12);
      let lx = 2048;
      let ly = 3276;
      let lz = -1350;
      let ndl = clamp((nx * lx + ny * ly + nz * lz) >> 9, 0, 4096);
      let occ = if ndl > 0 {
        bvh_occluded_ext(1, hx + (nx >> 7), hy + (ny >> 7), hz + (nz >> 7), lx, ly, lz, 8192)
      } else {
        0
      };
      let sun_vis = if occ != 0 { 0 } else { ndl };
      let tr = (base_p & 255) << 4;
      let tg = ((base_p >> 8) & 255) << 4;
      let tb = ((base_p >> 16) & 255) << 4;
      let amb = (650 + ((ao * 350) >> 8)) + (if tex_dim == 512 { 100 } else { 0 });
      let rad_r = (tr * ((sun_vis * 4800 >> 12) + amb)) >> 12;
      let rad_g = (tg * ((sun_vis * 4400 >> 12) + amb)) >> 12;
      let rad_b = (tb * ((sun_vis * 3900 >> 12) + amb)) >> 12;
      pack8_i32(clamp(rad_r, 0, 32767), clamp(rad_g, 0, 32767), clamp(rad_b, 0, 32767), ht, pn, mf, base_p, occ)
    }
  }

  step north_ext_denoise(pass_idx: i32, step_stride: i32, px: i32, py: i32, w: i32, h: i32) -> fiber8<i32> {
    gbuf_load(px, py)
  }

  step tonemap_chan(v: i32) -> i32 {
    let x = clamp(v, 0, 32767);
    let mapped = (x * 4096) / (x + 2800);
    clamp(isqrt(mapped * 16), 0, 255)
  }

  step north_ext_tonemap(px: i32, py: i32, w: i32, h: i32) -> i32 {
    let g = gbuf_load(px, py);
    let r = tonemap_chan(lane8_i32(g, 0));
    let gr = tonemap_chan(lane8_i32(g, 1));
    let b = tonemap_chan(lane8_i32(g, 2));
    r | (gr << 8) | (b << 16)
  }
}
"#;

fn pack_uv_q12(u_q12: i16, v_q12: i16) -> i32 {
    (u32::from(u_q12 as u16) | (u32::from(v_q12 as u16) << 16)) as i32
}

/// Build an external `WBVH2` binary buffer testing:
/// - `PRIM_TRI_SMOOTH` (`kind = 3`) with diverging vertex normals + tiled negative/wrap Q12 UVs
/// - Dual TLAS roots (`bank0_root = 0`, `bank1_root = 1`) in ONE `.wbvh2` file
/// - A 300-node deep skip chain (> 256 old cap!) proving the `1024`-step traversal cap!
fn build_synthetic_wbvh2(flat_normals: bool, enable_bank1: bool, mutate_deep_leaf: bool) -> Vec<u8> {
    // Nodes:
    //   0: bank0 TLAS root leaf -> inst 0
    //   1: bank1 TLAS root leaf -> inst 1
    //   2: BLAS 0 root (internal -> left = 3 [smooth quad], right = 4 [300-node chain])
    //   3: leaf prims 0..2 (smooth quad), miss -> 4
    //   4..303: 300-node chain (nodes 4..302 are internal miss-to-next dummy boxes,
    //           node 303 is leaf prim 2 at traversal step >= 300!)
    //   304: BLAS 1 leaf prim 3 (bank 1 elevated smooth badge casting shadow onto bank 0!)
    let node_count: usize = 305;
    let prim_count: usize = 4;
    let inst_count: usize = 2;
    let smooth_count: usize = 4;

    let node_off: usize = 12;
    let prim_off: usize = node_off + node_count * 8;
    let inst_off: usize = prim_off + prim_count * 12;
    let smooth_off: usize = inst_off + inst_count * 16;
    let total_words: usize = smooth_off + smooth_count * 6;
    let mut w = vec![0i32; total_words];

    // 12-word WBVH2 header
    w[0] = WBVH2_MAGIC;
    w[1] = 2;
    w[2] = node_count as i32;
    w[3] = prim_count as i32;
    w[4] = node_off as i32;
    w[5] = prim_off as i32;
    w[6] = inst_off as i32;
    w[7] = inst_count as i32;
    w[8] = smooth_off as i32;
    w[9] = smooth_count as i32;
    w[10] = 0; // bank0_root
    w[11] = if enable_bank1 { 1 } else { -1 }; // bank1_root

    let set_node = |buf: &mut [i32], idx: usize, bmin: [i32; 3], bmax: [i32; 3], miss: i32, leaf: i32| {
        let b = node_off + idx * 8;
        buf[b..b + 3].copy_from_slice(&bmin);
        buf[b + 3..b + 6].copy_from_slice(&bmax);
        buf[b + 6] = miss;
        buf[b + 7] = leaf;
    };

    // Bank 0 TLAS root (node 0 -> inst 0)
    set_node(&mut w, 0, [-1500, -200, -200], [1500, 1000, 1500], -1, pack_leaf_info(0, 1, true));
    // Bank 1 TLAS root (node 1 -> inst 1)
    set_node(&mut w, 1, [-600, 200, -100], [600, 900, 600], -1, pack_leaf_info(1, 1, true));
    // BLAS 0 root (node 2)
    set_node(&mut w, 2, [-1500, -200, -200], [1500, 1000, 1500], -1, 0);
    // Node 3: smooth curved quad prims 0..2, miss -> 4
    set_node(&mut w, 3, [-900, -50, 0], [900, 650, 900], 4, pack_leaf_info(0, 2, false));
    // Nodes 4..302: 299 internal nodes with disjoint empty AABB far off-screen so ray misses each
    // and advances via `miss_next = i + 1` -> forces >= 300 BVH steps to reach node 303!
    for i in 4..303 {
        set_node(&mut w, i, [9000, 9000, 9000], [9010, 9010, 9010], (i + 1) as i32, 0);
    }
    // Node 303: deep leaf prim 2 (right-side smooth patch hit ONLY when step_cap > 300!)
    set_node(&mut w, 303, [200, 50, 100], [850, 600, 400], -1, pack_leaf_info(2, 1, false));
    // Node 304: BLAS 1 elevated smooth badge (prim 3)
    set_node(&mut w, 304, [-320, 320, 50], [160, 720, 350], -1, pack_leaf_info(3, 1, false));

    let set_prim = |buf: &mut [i32], pid: usize, data: [i32; 12]| {
        let b = prim_off + pid * 12;
        buf[b..b + 12].copy_from_slice(&data);
    };
    let set_smooth = |buf: &mut [i32], sidx: usize, data: [i32; 6]| {
        let b = smooth_off + sidx * 6;
        buf[b..b + 6].copy_from_slice(&data);
    };

    // Prim 0 & 1: Smooth curved backdrop quad (`kind = 3`, mat_id = 1 [slot 1], DOUBLE_SIDED)
    set_prim(
        &mut w,
        0,
        [
            pack_prim_header(3, 1, 1),
            -700, 0, 520,
            1000, 0, 0,
            0, 560, 0,
            0, // smooth_idx = 0
            pack_albedo_rough(220, 200, 180, 120),
        ],
    );
    set_prim(
        &mut w,
        1,
        [
            pack_prim_header(3, 1, 1),
            300, 560, 520,
            -1000, 0, 0,
            0, -560, 0,
            1, // smooth_idx = 1
            pack_albedo_rough(220, 200, 180, 120),
        ],
    );
    // Prim 2: Deep node-303 smooth triangle (`kind = 3`, mat_id = 4 [slot 4], DOUBLE_SIDED)
    let deep_mat = if mutate_deep_leaf { 5 } else { 4 };
    set_prim(
        &mut w,
        2,
        [
            pack_prim_header(3, deep_mat, 1),
            260, 80, 220,
            520, 0, 0,
            260, 440, 0,
            2, // smooth_idx = 2
            pack_albedo_rough(210, 180, 160, 140),
        ],
    );
    // Prim 3: Bank 1 elevated smooth badge (`kind = 3`, mat_id = 2 [slot 2], DOUBLE_SIDED)
    set_prim(
        &mut w,
        3,
        [
            pack_prim_header(3, 2, 1),
            -260, 360, 180,
            340, 0, 0,
            170, 300, 0,
            3, // smooth_idx = 3
            pack_albedo_rough(240, 220, 190, 90),
        ],
    );

    // Smooth vertex normals (diverging left/right/up vs flat control) + tiled negative/wrap Q12 UVs!
    let n_left = if flat_normals { pack_normal_q9(0, 0, -511) } else { pack_normal_q9(-360, 120, -340) };
    let n_right = if flat_normals { pack_normal_q9(0, 0, -511) } else { pack_normal_q9(360, 120, -340) };
    let n_top = if flat_normals { pack_normal_q9(0, 0, -511) } else { pack_normal_q9(0, 380, -340) };
    set_smooth(&mut w, 0, [n_left, n_right, n_top, pack_uv_q12(-2048, 0), pack_uv_q12(6144, 0), pack_uv_q12(-2048, 6144)]);
    set_smooth(&mut w, 1, [n_top, n_top, n_right, pack_uv_q12(6144, 6144), pack_uv_q12(-2048, 6144), pack_uv_q12(6144, 0)]);
    set_smooth(&mut w, 2, [n_left, n_right, n_top, pack_uv_q12(0, 0), pack_uv_q12(4096, 0), pack_uv_q12(2048, 4096)]);
    set_smooth(&mut w, 3, [n_left, n_right, n_top, pack_uv_q12(0, 0), pack_uv_q12(4096, 0), pack_uv_q12(2048, 4096)]);

    let set_inst = |buf: &mut [i32], iid: usize, data: [i32; 16]| {
        let b = inst_off + iid * 16;
        buf[b..b + 16].copy_from_slice(&data);
    };
    set_inst(&mut w, 0, [2, 0, 0, 0, 0, 4096, 0, 0, 0, 4096, 0, 0, 0, 4096, 0, 0]);
    set_inst(&mut w, 1, [304, 0, 0, 0, 0, 4096, 0, 0, 0, 4096, 0, 0, 0, 4096, 0, 0]);

    let mut out = Vec::with_capacity(w.len() * 4);
    for v in w {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Build a full 16 MiB `WPBR1` 8-slot `512×512` 2-plane interleaved pure-integer PBR atlas!
fn build_synthetic_wpbr1_512() -> Vec<u8> {
    let slots: usize = 8;
    let dim: usize = 512;
    let planes: usize = 2;
    let data_off: usize = 8;
    let total_texels: usize = slots * dim * dim;
    let total_words: usize = data_off + total_texels * planes;
    let mut words = vec![0u32; total_words];
    words[0] = WPBR1_MAGIC;
    words[1] = 1;
    words[2] = slots as u32;
    words[3] = dim as u32;
    words[4] = planes as u32;
    words[5] = data_off as u32;
    words[6] = total_texels as u32;
    words[7] = 0;

    for slot in 0..slots {
        let base_r = ((slot * 47 + 80) & 255) as u32;
        let base_g = ((slot * 83 + 60) & 255) as u32;
        let base_b = ((slot * 127 + 90) & 255) as u32;
        for ty in 0..dim {
            for tx in 0..dim {
                let checker = (((tx >> 5) ^ (ty >> 5)) & 1) as u32;
                let r = (base_r + checker * 60 + ((tx & 31) as u32)).min(255);
                let g = (base_g + (1 - checker) * 55 + ((ty & 31) as u32)).min(255);
                let b = (base_b + ((tx ^ ty) & 31) as u32).min(255);
                let rough = (100 + ((tx + ty) & 63) as u32).min(255);
                let tnx = (96 + ((tx & 63) as u32)).min(255);
                let tny = (96 + ((ty & 63) as u32)).min(255);
                let ao = (160 + checker * 80).min(255);
                let h = ((tx + ty) & 255) as u32;
                let idx = data_off + (slot * dim * dim + ty * dim + tx) * planes;
                words[idx] = r | (g << 8) | (b << 16) | (rough << 24);
                words[idx + 1] = tnx | (tny << 8) | (ao << 16) | (h << 24);
            }
        }
    }
    let mut out = Vec::with_capacity(words.len() * 4);
    for v in words {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn phase42_multipass_wbvh2_wpbr1_smooth_normals_and_controls() {
    let client = OracleClient::discover(None).expect("discover wrela-oracle");
    let mut worker = client.spawn_worker().expect("spawn wrela-oracle");
    let src = MULTIPASS_EXT_WBVH2_WRELA.as_bytes();
    let empty_state: &[u8] = &[];

    let wgsl = worker
        .request(Operation::Scanout, src, "north_ext\n160\n90\nmultipass-wgsl")
        .expect("ext wgsl");
    assert!(wgsl.accepted, "ext wgsl rejected: {}", wgsl.metadata);
    assert_eq!(wgsl.metadata["usesExtBvh"], true);
    assert_eq!(wgsl.metadata["usesExtTex"], true);
    assert_eq!(wgsl.metadata["filmStateBytes"], 0);
    validate_wgsl_zero_float(std::str::from_utf8(&wgsl.artifact).unwrap())
        .expect("ext zero-float WGSL audit");

    let wasm = worker
        .request(Operation::Scanout, src, "north_ext\n160\n90\nmultipass-wasm")
        .expect("ext wasm");
    assert!(wasm.accepted, "ext wasm rejected: {}", wasm.metadata);
    assert_eq!(wasm.metadata["usesExtBvh"], true);
    assert_eq!(wasm.metadata["usesExtTex"], true);

    let wbvh2 = build_synthetic_wbvh2(false, true, false);
    let wpbr1 = build_synthetic_wpbr1_512();
    assert_eq!(wpbr1.len(), 32 + 8 * 512 * 512 * 8);

    // 1. Baseline: full 16 MiB 512x512 WPBR1 + dual-bank WBVH2 + PRIM_TRI_SMOOTH + >300-step chain
    let base = verify_multipass_ext(
        wgsl,
        Some(wasm),
        empty_state,
        Some(&wbvh2),
        Some(&wpbr1),
        2,
    )
    .expect("WBVH2+WPBR1 0-LSB Metal == Wasmtime parity");
    let base_hash = base.metadata["frameHash"].as_u64().unwrap();

    // Helper to run an ablation pair with 0-LSB parity
    let run_case = |worker: &mut OracleWorker, bvh: Option<&[u8]>, tex: Option<&[u8]>, tag: &str| -> u64 {
        let g = worker
            .request(Operation::Scanout, src, "north_ext\n160\n90\nmultipass-wgsl")
            .unwrap();
        let w = worker
            .request(Operation::Scanout, src, "north_ext\n160\n90\nmultipass-wasm")
            .unwrap();
        let v = verify_multipass_ext(g, Some(w), empty_state, bvh, tex, 0)
            .unwrap_or_else(|e| panic!("{tag} 0-LSB parity failed: {e}"));
        v.metadata["frameHash"].as_u64().unwrap()
    };

    // 2. Smooth vertex-normal interpolation proof: flat normals MUST change interior shading!
    let wbvh2_flat = build_synthetic_wbvh2(true, true, false);
    let h_flat = run_case(&mut worker, Some(&wbvh2_flat), Some(&wpbr1), "flat_normals");
    assert_ne!(h_flat, base_hash, "PRIM_TRI_SMOOTH vertex-normal interpolation had no effect!");

    // 3. Dual-bank ablation: disabling bank1_root (-1) cleanly removes bank 1 geometry & shadows!
    let wbvh2_no_b1 = build_synthetic_wbvh2(false, false, false);
    let h_no_b1 = run_case(&mut worker, Some(&wbvh2_no_b1), Some(&wpbr1), "disable_bank1");
    assert_ne!(h_no_b1, base_hash, "disabling bank1_root had no effect!");

    // 4. Deep >256 BVH step cap proof (300-node chain): mutating node 303 leaf MUST change hash!
    let wbvh2_deep = build_synthetic_wbvh2(false, true, true);
    let h_deep = run_case(&mut worker, Some(&wbvh2_deep), Some(&wpbr1), "deep_node_303");
    assert_ne!(h_deep, base_hash, "deep node-303 leaf past step 256 was not reached!");

    // 5. WPBR1 1-LSB texture tamper & fail-closed magic controls
    let mut wpbr1_tamper = wpbr1.clone();
    // Flip 1 bit inside slot 1 plane 0 across a tile
    for ty in 0..512usize {
        for tx in 0..512usize {
            let off = (8 + (1 * 512 * 512 + ty * 512 + tx) * 2) * 4;
            wpbr1_tamper[off] ^= 0x20;
        }
    }
    let h_tex_tamper = run_case(&mut worker, Some(&wbvh2), Some(&wpbr1_tamper), "wpbr1_tamper");
    assert_ne!(h_tex_tamper, base_hash, "WPBR1 texture mutation had no effect!");

    let mut wpbr1_bad = wpbr1.clone();
    wpbr1_bad[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    let h_tex_bad = run_case(&mut worker, Some(&wbvh2), Some(&wpbr1_bad), "wpbr1_bad_magic");
    assert_ne!(h_tex_bad, base_hash, "corrupted WPBR1 magic must fail closed cleanly");

    // 6. Omitting ext_bvh / corrupted WBVH2 magic fails closed cleanly to sky-only with 0-LSB parity!
    let h_no_bvh = run_case(&mut worker, None, Some(&wpbr1), "missing_ext_bvh");
    assert_ne!(h_no_bvh, base_hash);
    let mut wbvh2_bad = wbvh2.clone();
    wbvh2_bad[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    let h_bad_bvh = run_case(&mut worker, Some(&wbvh2_bad), Some(&wpbr1), "bad_wbvh2_magic");
    assert_eq!(h_bad_bvh, h_no_bvh, "corrupted WBVH2 magic must match missing ext_bvh sky-only miss");

    // 7. Compiler pass-isolation negative controls for ALL 4 new ext intrinsics
    for (label, before, after) in [
        ("bvh_trace_ext_in_denoise", "gbuf_load(px, py)", "bvh_trace_ext(0, 0, 0, 0, 0, 0, 4096, 1024)"),
        ("bvh_occluded_ext_in_tonemap", "let r = tonemap_chan(lane8_i32(g, 0));", "let r = bvh_occluded_ext(0, 0, 0, 0, 0, 0, 4096, 1024);"),
        ("tex_bilerp_rgba_in_tonemap", "let r = tonemap_chan(lane8_i32(g, 0));", "let r = tex_bilerp_rgba(0, 0, 0, 0);"),
        ("asset_tex_load_in_tonemap", "let r = tonemap_chan(lane8_i32(g, 0));", "let r = asset_tex_load(0);"),
    ] {
        let bad_src = MULTIPASS_EXT_WBVH2_WRELA.replace(before, after);
        let r = worker
            .request(Operation::Scanout, bad_src.as_bytes(), "north_ext\n64\n64\nmultipass-wgsl")
            .unwrap();
        assert!(!r.accepted, "{label} MUST be rejected by MultiPassFilm compiler!");
    }

    eprintln!(
        "[M10 WBVH2+WPBR1 0-LSB PASS] base=0x{base_hash:016x} flat=0x{h_flat:016x} no_b1=0x{h_no_b1:016x} deep303=0x{h_deep:016x} wpbr1_bytes={} gpuFrameUs={} wasmExecUs={}",
        wpbr1.len(),
        base.metadata["gpuThroughReadbackUs"],
        base.metadata["wasmtime"]["executeUs"],
    );
}
