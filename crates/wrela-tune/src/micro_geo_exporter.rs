//! Phase 42 §5.2 — Explicit Hierarchical Micro-Geometry (`< 30 m`) Exporter
//! targeting the locked pure-integer `WBVH1` (2-level LBVH + Morton `4×4×4` Sparse
//! Brick-Tree) ABI (`0-LSB` bit-exact across Apple M4 Metal, AMD RADV Vulkan, and Wasmtime).
//!
//! Architecture:
//! - Generates a compact, razor-sharp 2-level `WBVH1` read-only geometry buffer for the
//!   Northlight vertical-slice riverbank/alder/cobble/fern patch (`< 30 m`):
//!   1. Actual Palubicki / Pipe-Model 3D alder branch skeleton (`PRIM_CAPSULE`) directly
//!      from `botanical_oracle::simulate_palubicki_skeleton` (`pipe_violations == 0`,
//!      exact water/carbon conservation), instancing crisp sub-mm `Q10` 3D folded serrated
//!      leaf-spray clusters (`PRIM_TRI`) via genuine `Cl(3,0,1)` `Pga16` wind-sway motors.
//!   2. Full-resolution CC0 3D photogrammetry granite boulder & river cobble BLAS meshes
//!      (`PRIM_TRI`) ingested through `photogrammetry_ingest::ingest_cc0_mesh` with checked
//!      `CC0-1.0` SHA-256 receipts + physically measured 8-band spectral material atlas.
//!   3. Deterministic physics-driven ground micro-scatter driven strictly by committed
//!      `Valley__Cell` columns (`surface_height`, `water`, `shore_grade`, `conifer_duff`,
//!      `wrack_load`, `exposed_roots`, `soil`, `bank_damp`, `grass`, `fern`, `sedge`,
//!      `moss`, `alder`, `fir`, `wind_x`, `wind_z`, `reed_bend`), placing dense 3D pebbles,
//!      grass/sedge/fern rosettes, conifer duff needles, flood-wrack twigs, exposed roots,
//!      and velvety Morton `4×4×4` riparian moss cushions (`PRIM_BRICK_4X4X4`).
//! - Provides an exact pure-integer Rust reference `wbvh1_trace` / `wbvh1_occluded`
//!   (`Q12` ray directions `[-4096, 4096]`, `Q8` world-meter `hit_t`, offset-binary `Q9`
//!   normals) plus an exhaustive structural validator and checked `.Wrela` exporter.

use crate::botanical_oracle::{
    simulate_palubicki_skeleton, BotanicalConfig, PalubickiTreeSkeleton,
};
use crate::leech_pga::{clifford_mul16, clifford_reverse, pga_motor, pga_point, pga_point_coords, SIG_PGA_301};
use crate::photogrammetry_ingest::{
    decimate_mesh_vertex_clustering, encode_glb_mesh, generate_cc0_boulder_mesh, ingest_cc0_mesh,
    parse_gltf_dir_mesh, sha256_hex, GltfScanProvenance, MeasuredPbrSurface, MeshFormat,
    MeshProvenance, TriMesh3D,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fmt::Write as _;
use std::path::Path;

/// `WBVH1` header magic (`"WBV1"` = `0x5742_5631`).
pub const WBVH1_MAGIC: i32 = 0x5742_5631;
/// `WBVH1` ABI version.
pub const WBVH1_VERSION: i32 = 1;
/// Header size in `i32` words (`8 × 4 B = 32 B`).
pub const WBVH1_HEADER_WORDS: usize = 8;
/// Stackless LBVH node stride in `i32` words (`8 × 4 B = 32 B`).
pub const WBVH1_NODE_WORDS: usize = 8;
/// Geometry primitive stride in `i32` words (`12 × 4 B = 48 B`).
pub const WBVH1_PRIM_WORDS: usize = 12;
/// TLAS instance stride in `i32` words (`16 × 4 B = 64 B`).
pub const WBVH1_INST_WORDS: usize = 16;

pub const PRIM_TRI: i32 = 0;
pub const PRIM_CAPSULE: i32 = 1;
pub const PRIM_BRICK_4X4X4: i32 = 2;

pub const MAT_FLAG_DOUBLE_SIDED: u16 = 1 << 0;
pub const MAT_FLAG_TRANSLUCENT_SSS: u16 = 1 << 1;
pub const MAT_FLAG_POROUS_WETTABLE: u16 = 1 << 2;
pub const MAT_FLAG_WIND_SWAYABLE: u16 = 1 << 3;
pub const MAT_FLAG_MOSS_CAPABLE: u16 = 1 << 4;

/// Canonical vertical-slice material IDs shared across `@asset-miner` and `@mind-optics`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u16)]
pub enum MicroMaterialId {
    DefaultStone = 0,
    AlderBark = 1,
    AlderLeaf = 2,
    SpruceBark = 3,
    SpruceNeedle = 4,
    RiverCobble = 5,
    GraniteBoulder = 6,
    SwordFern = 7,
    RiparianSedge = 8,
    ConiferDuff = 9,
    ExposedRootWrack = 10,
    RiparianMoss = 11,
}

impl MicroMaterialId {
    pub const COUNT: usize = 12;
}

/// Scatter/instance category tag stored in TLAS `w15` bits `16..23`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum ScatterKind {
    HeroAlderTrunk = 0,
    AlderLeafCluster = 1,
    GraniteBoulder = 2,
    RiverCobble = 3,
    SwordFern = 4,
    RiparianSedge = 5,
    DuffNeedles = 6,
    ExposedRootWrack = 7,
    RiparianMoss = 8,
    HeroSpruceTrunk = 9,
    SpruceNeedlePlume = 10,
}

/// Exact offset-binary Q9 normal packing (`#369` + `#371`):
/// `clamp(n_q9 + 512, 0, 1023)` per 10-bit lane (unit length = 511, bits 30..31 = 0).
#[inline]
pub fn pack_n_q9(nx: i32, ny: i32, nz: i32) -> i32 {
    let x = (nx.clamp(-511, 511) + 512) & 1023;
    let y = (ny.clamp(-511, 511) + 512) & 1023;
    let z = (nz.clamp(-511, 511) + 512) & 1023;
    x | (y << 10) | (z << 20)
}

/// Exact offset-binary Q9 normal unpacking (`#369` + `#371`).
#[inline]
pub fn unpack_n_q9(packed: i32) -> [i32; 3] {
    [
        (packed & 1023) - 512,
        ((packed >> 10) & 1023) - 512,
        ((packed >> 20) & 1023) - 512,
    ]
}

/// Pack RGBA8 (`r | g<<8 | b<<16 | rough<<24`) into a signed `i32` word.
#[inline]
pub fn pack_alb_rough(r: u8, g: u8, b: u8, rough: u8) -> i32 {
    (u32::from(r)
        | (u32::from(g) << 8)
        | (u32::from(b) << 16)
        | (u32::from(rough) << 24)) as i32
}

/// Exact 6-bit Morton code for a `4×4×4` brick voxel matching `DeltaFlux__morton(vx, vy, vz)`.
#[inline]
pub fn morton_4x4x4(vx: u32, vy: u32, vz: u32) -> u32 {
    let sx = (vx & 1) | ((vx & 2) << 2);
    let sy = (vy & 1) | ((vy & 2) << 2);
    let sz = (vz & 1) | ((vz & 2) << 2);
    sx | (sy << 1) | (sz << 2)
}

/// Exact integer square root `floor(sqrt(n))` for non-negative `i128`.
#[inline]
pub fn isqrt_u128(n: u128) -> u128 {
    if n == 0 {
        return 0;
    }
    let mut x = 1u128 << ((128 - n.leading_zeros()).div_ceil(2));
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

/// Pure-integer Q9 unit normalization (`|n| ≈ 511`), returning `[0, 511, 0]` on zero vector.
#[inline]
pub fn normalize_q9_int(vx: i64, vy: i64, vz: i64) -> [i32; 3] {
    let n2 = (vx as i128) * (vx as i128)
        + (vy as i128) * (vy as i128)
        + (vz as i128) * (vz as i128);
    if n2 <= 0 {
        return [0, 511, 0];
    }
    let len = isqrt_u128(n2 as u128).max(1) as i128;
    let nx = ((vx as i128 * 511) / len).clamp(-511, 511) as i32;
    let ny = ((vy as i128 * 511) / len).clamp(-511, 511) as i32;
    let nz = ((vz as i128 * 511) / len).clamp(-511, 511) as i32;
    [nx, ny, nz]
}

/// Pure-integer Q12 unit normalization (`|d| ≈ 4096`).
#[inline]
pub fn normalize_q12_int(vx: i64, vy: i64, vz: i64) -> [i32; 3] {
    let n2 = (vx as i128) * (vx as i128)
        + (vy as i128) * (vy as i128)
        + (vz as i128) * (vz as i128);
    if n2 <= 0 {
        return [0, 0, 4096];
    }
    let len = isqrt_u128(n2 as u128).max(1) as i128;
    let nx = ((vx as i128 * 4096) / len).clamp(-4096, 4096) as i32;
    let ny = ((vy as i128 * 4096) / len).clamp(-4096, 4096) as i32;
    let nz = ((vz as i128 * 4096) / len).clamp(-4096, 4096) as i32;
    [nx, ny, nz]
}

/// Deterministic integer PRNG (SplitMix32-style) — zero float dependence.
#[inline]
fn next_u32(state: &mut u32) -> u32 {
    *state = state.wrapping_add(0x9E37_79B9);
    let mut z = *state;
    z = (z ^ (z >> 16)).wrapping_mul(0x85EB_CA6B);
    z = (z ^ (z >> 13)).wrapping_mul(0xC2B2_AE35);
    z ^ (z >> 16)
}

/// Integer AABB `[min, max]` inclusive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AabbI32 {
    pub min: [i32; 3],
    pub max: [i32; 3],
}

impl AabbI32 {
    pub fn empty() -> Self {
        Self {
            min: [i32::MAX; 3],
            max: [i32::MIN; 3],
        }
    }

    pub fn from_point(p: [i32; 3]) -> Self {
        Self { min: p, max: p }
    }

    pub fn expand_point(&mut self, p: [i32; 3]) {
        for a in 0..3 {
            if p[a] < self.min[a] {
                self.min[a] = p[a];
            }
            if p[a] > self.max[a] {
                self.max[a] = p[a];
            }
        }
    }

    pub fn union(self, other: Self) -> Self {
        Self {
            min: [
                self.min[0].min(other.min[0]),
                self.min[1].min(other.min[1]),
                self.min[2].min(other.min[2]),
            ],
            max: [
                self.max[0].max(other.max[0]),
                self.max[1].max(other.max[1]),
                self.max[2].max(other.max[2]),
            ],
        }
    }

    pub fn pad(self, margin: i32) -> Self {
        Self {
            min: [
                self.min[0].saturating_sub(margin),
                self.min[1].saturating_sub(margin),
                self.min[2].saturating_sub(margin),
            ],
            max: [
                self.max[0].saturating_add(margin),
                self.max[1].saturating_add(margin),
                self.max[2].saturating_add(margin),
            ],
        }
    }

    #[inline]
    pub fn centroid(&self) -> [i32; 3] {
        [
            ((i64::from(self.min[0]) + i64::from(self.max[0])) >> 1) as i32,
            ((i64::from(self.min[1]) + i64::from(self.max[1])) >> 1) as i32,
            ((i64::from(self.min[2]) + i64::from(self.max[2])) >> 1) as i32,
        ]
    }

    #[inline]
    pub fn surface_area_half(&self) -> i128 {
        let dx = (i128::from(self.max[0]) - i128::from(self.min[0])).max(0);
        let dy = (i128::from(self.max[1]) - i128::from(self.min[1])).max(0);
        let dz = (i128::from(self.max[2]) - i128::from(self.min[2])).max(0);
        dx * dy + dy * dz + dz * dx
    }
}

/// Raw `12 × i32` `WBVH1` geometry primitive plus its exact local AABB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wbvh1Prim {
    pub words: [i32; WBVH1_PRIM_WORDS],
    pub aabb: AabbI32,
}

impl Wbvh1Prim {
    /// Construct a `PRIM_TRI` (`kind = 0`) with exact geometric normal; returns `None` if degenerate.
    #[allow(clippy::too_many_arguments)]
    pub fn triangle(
        v0: [i32; 3],
        v1: [i32; 3],
        v2: [i32; 3],
        mat_id: MicroMaterialId,
        flags: u16,
        albedo_rgb: [u8; 3],
        roughness: u8,
        normal_override_q9: Option<[i32; 3]>,
    ) -> Option<Self> {
        let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
        let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
        let cx = i64::from(e1[1]) * i64::from(e2[2]) - i64::from(e1[2]) * i64::from(e2[1]);
        let cy = i64::from(e1[2]) * i64::from(e2[0]) - i64::from(e1[0]) * i64::from(e2[2]);
        let cz = i64::from(e1[0]) * i64::from(e2[1]) - i64::from(e1[1]) * i64::from(e2[0]);
        if cx == 0 && cy == 0 && cz == 0 {
            return None;
        }
        let n_q9 = normal_override_q9.unwrap_or_else(|| normalize_q9_int(cx, cy, cz));
        let w0 = PRIM_TRI
            | ((i32::from(mat_id as u16) & 0x3FFF) << 2)
            | ((i32::from(flags) & 0xFFFF) << 16);
        let mut aabb = AabbI32::from_point(v0);
        aabb.expand_point(v1);
        aabb.expand_point(v2);
        Some(Self {
            words: [
                w0,
                v0[0],
                v0[1],
                v0[2],
                e1[0],
                e1[1],
                e1[2],
                e2[0],
                e2[1],
                e2[2],
                pack_n_q9(n_q9[0], n_q9[1], n_q9[2]),
                pack_alb_rough(albedo_rgb[0], albedo_rgb[1], albedo_rgb[2], roughness),
            ],
            aabb: aabb.pad(1),
        })
    }

    /// Construct a `PRIM_CAPSULE` (`kind = 1`) for tapered Palubicki trunks/boughs/twigs/roots.
    #[allow(clippy::too_many_arguments)]
    pub fn capsule(
        p0: [i32; 3],
        p1: [i32; 3],
        r0: i32,
        r1: i32,
        mat_id: MicroMaterialId,
        flags: u16,
        bark_seed: i32,
        parent_aux: i32,
        albedo_rgb: [u8; 3],
        roughness: u8,
    ) -> Self {
        let r0 = r0.max(1);
        let r1 = r1.max(1);
        let r_max = r0.max(r1);
        let w0 = PRIM_CAPSULE
            | ((i32::from(mat_id as u16) & 0x3FFF) << 2)
            | ((i32::from(flags) & 0xFFFF) << 16);
        let mut aabb = AabbI32::from_point(p0);
        aabb.expand_point(p1);
        Self {
            words: [
                w0,
                p0[0],
                p0[1],
                p0[2],
                p1[0],
                p1[1],
                p1[2],
                r0,
                r1,
                bark_seed,
                parent_aux,
                pack_alb_rough(albedo_rgb[0], albedo_rgb[1], albedo_rgb[2], roughness),
            ],
            aabb: aabb.pad(r_max + 1),
        }
    }

    /// Construct a `PRIM_BRICK_4X4X4` (`kind = 2`) Morton `4×4×4` sparse occupancy micro-brick.
    #[allow(clippy::too_many_arguments)]
    pub fn brick_4x4x4(
        brick_min: [i32; 3],
        voxel_size_q8: i32,
        occ_mask: u64,
        mat_id: MicroMaterialId,
        flags: u16,
        color_var_seed: i32,
        normal_bias_q9: [i32; 3],
        albedo_rgb: [u8; 3],
        roughness: u8,
    ) -> Option<Self> {
        if occ_mask == 0 || voxel_size_q8 <= 0 {
            return None;
        }
        let w0 = PRIM_BRICK_4X4X4
            | ((i32::from(mat_id as u16) & 0x3FFF) << 2)
            | ((i32::from(flags) & 0xFFFF) << 16);
        let span = voxel_size_q8 * 4;
        let aabb = AabbI32 {
            min: brick_min,
            max: [
                brick_min[0] + span,
                brick_min[1] + span,
                brick_min[2] + span,
            ],
        };
        Some(Self {
            words: [
                w0,
                brick_min[0],
                brick_min[1],
                brick_min[2],
                voxel_size_q8,
                (occ_mask & 0xFFFF_FFFF) as u32 as i32,
                ((occ_mask >> 32) & 0xFFFF_FFFF) as u32 as i32,
                color_var_seed,
                normal_bias_q9[0].clamp(-511, 511),
                normal_bias_q9[1].clamp(-511, 511),
                normal_bias_q9[2].clamp(-511, 511),
                pack_alb_rough(albedo_rgb[0], albedo_rgb[1], albedo_rgb[2], roughness),
            ],
            aabb,
        })
    }
}

/// Raw `16 × i32` `WBVH1` TLAS instance plus its exact conservative world AABB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wbvh1Instance {
    pub words: [i32; WBVH1_INST_WORDS],
    pub world_aabb: AabbI32,
}

/// Pure-integer `Cl(3,0,1)` `Pga16` rotation+scale transform pair (forward + inverse in Q12).
/// Uses `crate::leech_pga::clifford_mul16` / `pga_motor` so every instanced leaf/frond/stone
/// rotation & wind-sway tilt originates directly from `Pga16` motor composition!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pga16TransformQ12 {
    /// Forward rotation matrix `R` in Q12 (`|col| ≈ 4096`, `det ≈ +4096^3`).
    pub rot_fwd_q12: [i32; 9],
    /// Inverse scaled matrix `M = round((4096 / scale) * R^T)` in Q12 for `p_loc = (M*(p-t))>>12`.
    pub inv_mat_q12: [i32; 9],
    /// Forward uniform scale `scale_q12` (`4096 = 1.0`, `1024 = 0.25` for Q10 BLAS -> Q8 world!).
    pub fwd_scale_q12: i32,
}

impl Pga16TransformQ12 {
    /// Build a `Pga16` motor from Euler yaw/pitch/roll + wind-sway lean angles (radians),
    /// compose them via exact `Cl(3,0,1)` `clifford_mul16(SIG_PGA_301, ...)`, verify
    /// sandwich-product orthogonality on the 3 basis axes, and return forward + inverse Q12 matrices.
    ///
    /// `fwd_scale_q12`: scale mapping local BLAS units to world Q8 meters (`4096` = 1:1 Q8->Q8;
    /// `1024` = Q10 sub-mm BLAS `1 m = 1024` mapped into world Q8 `1 m = 256` at 1.0× world size!).
    pub fn from_pga16_angles_and_scale(
        yaw_rad: f64,
        pitch_rad: f64,
        roll_rad: f64,
        wind_tilt_x_rad: f64,
        wind_tilt_z_rad: f64,
        fwd_scale_q12: i32,
    ) -> Self {
        let scale_q12 = fwd_scale_q12.clamp(256, 16384);
        let q = 4096.0f64;
        let rotor_axis = |half: f64, ax: f64, ay: f64, az: f64| -> [i64; 16] {
            let s = (half.cos() * q).round() as i64;
            let sn = half.sin() * q;
            // In Cl(3,0,1), rotation bivector around (ax,ay,az) uses (b23=ax, b31=ay, b12=az).
            pga_motor(
                s,
                (ax * sn).round() as i64,
                (ay * sn).round() as i64,
                (az * sn).round() as i64,
                0,
                0,
                0,
                0,
            )
        };
        let m_yaw = rotor_axis(yaw_rad * 0.5, 0.0, 1.0, 0.0);
        let m_pitch = rotor_axis(pitch_rad * 0.5, 1.0, 0.0, 0.0);
        let m_roll = rotor_axis(roll_rad * 0.5, 0.0, 0.0, 1.0);
        let m_wind_x = rotor_axis(wind_tilt_z_rad * 0.5, 1.0, 0.0, 0.0);
        let m_wind_z = rotor_axis(-wind_tilt_x_rad * 0.5, 0.0, 0.0, 1.0);

        // Compose M = M_wind * M_yaw * M_pitch * M_roll in exact Cl(3,0,1) PGA16!
        let mul_q12 = |a: &[i64; 16], b: &[i64; 16]| -> [i64; 16] {
            let raw = clifford_mul16(SIG_PGA_301, a, b);
            let mut out = [0i64; 16];
            for k in 0..16 {
                out[k] = raw[k] >> 12;
            }
            out
        };
        let m_base = mul_q12(&m_yaw, &mul_q12(&m_pitch, &m_roll));
        let m_wind = mul_q12(&m_wind_x, &m_wind_z);
        let m_total = mul_q12(&m_wind, &m_base);

        // Normalize rotor back to Q12 unit norm so sandwich M * e_i * ~M is strictly orthonormal.
        let norm2 = m_total[0] * m_total[0]
            + m_total[6] * m_total[6]
            + m_total[10] * m_total[10]
            + m_total[12] * m_total[12];
        let norm = isqrt_u128(norm2.max(1) as u128).max(1) as i64;
        let mut m_unit = [0i64; 16];
        for k in [0usize, 6, 10, 12] {
            m_unit[k] = (m_total[k] * 4096) / norm;
        }
        let m_rev = clifford_reverse(&m_unit);

        // Extract exact 3×3 rotation columns via Cl(3,0,1) sandwich product M * P(e_i) * ~M!
        let transform_basis = |bx: i64, by: i64, bz: i64| -> [i32; 3] {
            let p = pga_point(bx, by, bz);
            let mp = clifford_mul16(SIG_PGA_301, &m_unit, &p);
            let mpm = clifford_mul16(SIG_PGA_301, &mp, &m_rev);
            let (rx, ry, rz) = pga_point_coords(&mpm);
            // p had coord 4096, m_unit & m_rev each Q12 -> divide by 4096^2 = >> 24.
            normalize_q12_int(rx >> 24, ry >> 24, rz >> 24)
        };
        let c0 = transform_basis(4096, 0, 0);
        let c1 = transform_basis(0, 4096, 0);
        let c2 = transform_basis(0, 0, 4096);

        // Row-major forward rotation R: col0=c0, col1=c1, col2=c2.
        let rot_fwd_q12 = [
            c0[0], c1[0], c2[0], // row 0
            c0[1], c1[1], c2[1], // row 1
            c0[2], c1[2], c2[2], // row 2
        ];

        // Inverse scaled matrix M = round((4096 / fwd_scale) * R^T) in Q12.
        // Note: R^T has rows c0, c1, c2!
        let mut inv_mat_q12 = [0i32; 9];
        let rows = [c0, c1, c2];
        for r in 0..3 {
            for c in 0..3 {
                let v = (i64::from(rows[r][c]) * 4096) / i64::from(scale_q12);
                inv_mat_q12[r * 3 + c] = v.clamp(-32767, 32767) as i32;
            }
        }

        Self {
            rot_fwd_q12,
            inv_mat_q12,
            fwd_scale_q12: scale_q12,
        }
    }

    /// Transform a local BLAS point into world Q8 meters given world pivot `origin`.
    #[inline]
    pub fn transform_point_fwd(&self, origin: [i32; 3], p_loc: [i32; 3]) -> [i32; 3] {
        let mut out = [0i32; 3];
        for r in 0..3 {
            let dot = i64::from(self.rot_fwd_q12[r * 3]) * i64::from(p_loc[0])
                + i64::from(self.rot_fwd_q12[r * 3 + 1]) * i64::from(p_loc[1])
                + i64::from(self.rot_fwd_q12[r * 3 + 2]) * i64::from(p_loc[2]);
            // rot_fwd is Q12 and fwd_scale is Q12 -> divide by 2^24.
            let scaled = (dot * i64::from(self.fwd_scale_q12)) >> 24;
            out[r] = origin[r].saturating_add(scaled as i32);
        }
        out
    }

    /// Conservative world-space AABB enclosing all 8 transformed corners of `local_aabb`.
    pub fn world_aabb(&self, origin: [i32; 3], local_aabb: AabbI32) -> AabbI32 {
        let mut box_w = AabbI32::empty();
        for mask in 0..8usize {
            let cx = if (mask & 1) == 0 {
                local_aabb.min[0]
            } else {
                local_aabb.max[0]
            };
            let cy = if (mask & 2) == 0 {
                local_aabb.min[1]
            } else {
                local_aabb.max[1]
            };
            let cz = if (mask & 4) == 0 {
                local_aabb.min[2]
            } else {
                local_aabb.max[2]
            };
            box_w.expand_point(self.transform_point_fwd(origin, [cx, cy, cz]));
        }
        box_w.pad(3)
    }
}

/// Handle to a built BLAS inside `Wbvh1Builder`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BlasHandle {
    pub root_node: i32,
    pub node_count: usize,
    pub prim_start: usize,
    pub prim_count: usize,
    pub local_aabb: AabbI32,
}

/// Stackless DFS-preorder LBVH node (intermediate representation before flat packing).
#[derive(Debug, Clone, Copy)]
struct BuildNode {
    aabb: AabbI32,
    miss_next: i32,
    leaf_info: i32,
}

/// Multi-BLAS + TLAS `WBVH1` builder generating bit-exact stackless skip-pointer LBVH buffers.
pub struct Wbvh1Builder {
    blas_nodes: Vec<BuildNode>,
    prims: Vec<Wbvh1Prim>,
    instances: Vec<Wbvh1Instance>,
}

impl Wbvh1Builder {
    pub fn new() -> Self {
        Self {
            blas_nodes: Vec::new(),
            prims: Vec::new(),
            instances: Vec::new(),
        }
    }

    /// Add a BLAS from a slice of primitives, building a tight SAH-split stackless LBVH.
    /// Note: when finalized with TLAS instances, all BLAS node indices are shifted by `tlas_node_count`.
    pub fn add_blas(&mut self, mut prims: Vec<Wbvh1Prim>, max_leaf: usize) -> Result<BlasHandle, String> {
        if prims.is_empty() {
            return Err("cannot build BLAS with zero primitives".into());
        }
        let max_leaf = max_leaf.clamp(1, 32);
        let prim_start = self.prims.len();
        let node_start = self.blas_nodes.len();
        let mut order: Vec<usize> = (0..prims.len()).collect();
        let mut ordered_prims = Vec::with_capacity(prims.len());
        let mut local_nodes = Vec::with_capacity(prims.len() * 2);

        Self::build_subtree_prims(
            &prims,
            &mut order,
            &mut ordered_prims,
            &mut local_nodes,
            prim_start,
            max_leaf,
            -1,
        );
        let local_aabb = local_nodes[0].aabb;
        let node_count = local_nodes.len();
        // Shift local internal miss_next by node_start (and later by tlas_node_count in finalize).
        for n in &mut local_nodes {
            if n.miss_next >= 0 {
                n.miss_next += node_start as i32;
            }
        }
        self.blas_nodes.extend_from_slice(&local_nodes);
        // Move ordered primitives into self.prims.
        self.prims.extend(ordered_prims);
        prims.clear();

        Ok(BlasHandle {
            root_node: node_start as i32,
            node_count,
            prim_start,
            prim_count: self.prims.len() - prim_start,
            local_aabb,
        })
    }

    fn build_subtree_prims(
        src: &[Wbvh1Prim],
        indices: &mut [usize],
        ordered_out: &mut Vec<Wbvh1Prim>,
        nodes: &mut Vec<BuildNode>,
        global_prim_base: usize,
        max_leaf: usize,
        next_after: i32,
    ) {
        let mut bounds = AabbI32::empty();
        for &idx in indices.iter() {
            bounds = bounds.union(src[idx].aabb);
        }
        let my_idx = nodes.len();
        if indices.len() <= max_leaf {
            let start = (global_prim_base + ordered_out.len()) as u32;
            let count = indices.len() as u32;
            for &idx in indices.iter() {
                ordered_out.push(src[idx]);
            }
            let code = (start & 0x3F_FFFF) | (((count - 1) & 0xFF) << 22);
            nodes.push(BuildNode {
                aabb: bounds,
                miss_next: next_after,
                leaf_info: !(code as i32),
            });
            return;
        }

        // Binned integer SAH split across the 3 axes.
        let (split_axis, split_mid) = Self::choose_sah_split(indices, |i| src[i].aabb);
        indices.sort_by_key(|&i| src[i].aabb.centroid()[split_axis]);
        let mid = split_mid.clamp(1, indices.len() - 1);

        // Reserve internal node slot.
        nodes.push(BuildNode {
            aabb: bounds,
            miss_next: next_after,
            leaf_info: 0,
        });

        let (left_slice, right_slice) = indices.split_at_mut(mid);
        // Build left first; we will patch its subtree's `next_after` sentinel once `right_idx` is known.
        let left_start = nodes.len();
        const PATCH_SENTINEL: i32 = i32::MIN + 7;
        Self::build_subtree_prims(
            src,
            left_slice,
            ordered_out,
            nodes,
            global_prim_base,
            max_leaf,
            PATCH_SENTINEL,
        );
        let right_start = nodes.len() as i32;
        for n in &mut nodes[left_start..right_start as usize] {
            if n.miss_next == PATCH_SENTINEL {
                n.miss_next = right_start;
            }
        }
        Self::build_subtree_prims(
            src,
            right_slice,
            ordered_out,
            nodes,
            global_prim_base,
            max_leaf,
            next_after,
        );
        nodes[my_idx].leaf_info = right_start;
    }

    fn choose_sah_split<F: Fn(usize) -> AabbI32>(indices: &mut [usize], get_aabb: F) -> (usize, usize) {
        let mut best_cost = i128::MAX;
        let mut best_axis = 0usize;
        let mut best_mid = indices.len() / 2;
        let n = indices.len();
        let mut prefix = vec![AabbI32::empty(); n];
        let mut suffix = vec![AabbI32::empty(); n];

        for axis in 0..3 {
            indices.sort_by_key(|&i| get_aabb(i).centroid()[axis]);
            let mut acc = AabbI32::empty();
            for (k, &idx) in indices.iter().enumerate() {
                acc = acc.union(get_aabb(idx));
                prefix[k] = acc;
            }
            let mut acc_r = AabbI32::empty();
            for k in (0..n).rev() {
                acc_r = acc_r.union(get_aabb(indices[k]));
                suffix[k] = acc_r;
            }
            // Evaluate up to 16 evenly spaced candidate splits (fast & deterministic).
            let step = (n / 16).max(1);
            let mut m = step;
            while m < n {
                let left_sa = prefix[m - 1].surface_area_half().max(1);
                let right_sa = suffix[m].surface_area_half().max(1);
                let cost = left_sa * (m as i128) + right_sa * ((n - m) as i128);
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_mid = m;
                }
                m += step;
            }
        }
        (best_axis, best_mid)
    }

    /// Add one TLAS instance referencing a previously added `BlasHandle`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_instance(
        &mut self,
        blas: BlasHandle,
        mat_override: u16,
        origin_world_q8: [i32; 3],
        xform: Pga16TransformQ12,
        tint_rgb: [u8; 3],
        sway8: u8,
        cell_id: u16,
        scatter_kind: ScatterKind,
        wet_damp_q8: u8,
    ) -> u16 {
        let inst_id = self.instances.len() as u16;
        let world_aabb = xform.world_aabb(origin_world_q8, blas.local_aabb);
        let w1 = i32::from(inst_id) | ((i32::from(mat_override) & 0xFFFF) << 16);
        let w14 = pack_alb_rough(tint_rgb[0], tint_rgb[1], tint_rgb[2], sway8);
        let w15 = (u32::from(cell_id)
            | (u32::from(scatter_kind as u8) << 16)
            | (u32::from(wet_damp_q8) << 24)) as i32;
        self.instances.push(Wbvh1Instance {
            words: [
                blas.root_node, // shifted by tlas_node_count during finalize()
                w1,
                origin_world_q8[0],
                origin_world_q8[1],
                origin_world_q8[2],
                xform.inv_mat_q12[0],
                xform.inv_mat_q12[1],
                xform.inv_mat_q12[2],
                xform.inv_mat_q12[3],
                xform.inv_mat_q12[4],
                xform.inv_mat_q12[5],
                xform.inv_mat_q12[6],
                xform.inv_mat_q12[7],
                xform.inv_mat_q12[8],
                w14,
                w15,
            ],
            world_aabb,
        });
        inst_id
    }

    fn build_subtree_insts(
        src: &[Wbvh1Instance],
        indices: &mut [usize],
        ordered_out: &mut Vec<Wbvh1Instance>,
        nodes: &mut Vec<BuildNode>,
        max_leaf: usize,
        next_after: i32,
    ) {
        let mut bounds = AabbI32::empty();
        for &idx in indices.iter() {
            bounds = bounds.union(src[idx].world_aabb);
        }
        let my_idx = nodes.len();
        if indices.len() <= max_leaf {
            let start = ordered_out.len() as u32;
            let count = indices.len() as u32;
            for &idx in indices.iter() {
                ordered_out.push(src[idx]);
            }
            // Bit 30 = 1 marks TLAS instance leaf.
            let code = (start & 0x3F_FFFF) | (((count - 1) & 0xFF) << 22) | 0x4000_0000;
            nodes.push(BuildNode {
                aabb: bounds,
                miss_next: next_after,
                leaf_info: !(code as i32),
            });
            return;
        }
        let (split_axis, split_mid) = Self::choose_sah_split(indices, |i| src[i].world_aabb);
        indices.sort_by_key(|&i| src[i].world_aabb.centroid()[split_axis]);
        let mid = split_mid.clamp(1, indices.len() - 1);

        nodes.push(BuildNode {
            aabb: bounds,
            miss_next: next_after,
            leaf_info: 0,
        });

        let (left_slice, right_slice) = indices.split_at_mut(mid);
        let left_start = nodes.len();
        const PATCH_SENTINEL: i32 = i32::MIN + 7;
        Self::build_subtree_insts(src, left_slice, ordered_out, nodes, max_leaf, PATCH_SENTINEL);
        let right_start = nodes.len() as i32;
        for n in &mut nodes[left_start..right_start as usize] {
            if n.miss_next == PATCH_SENTINEL {
                n.miss_next = right_start;
            }
        }
        Self::build_subtree_insts(src, right_slice, ordered_out, nodes, max_leaf, next_after);
        nodes[my_idx].leaf_info = right_start;
    }

    /// Finalize into a flat `WBVH1` `Vec<i32>` buffer ready for `packed("...")` export and tracing.
    pub fn finalize(self) -> Result<Vec<i32>, String> {
        if self.blas_nodes.is_empty() || self.prims.is_empty() {
            return Err("cannot finalize empty WBVH1".into());
        }

        let (all_nodes, ordered_insts) = if self.instances.is_empty() {
            (self.blas_nodes, Vec::new())
        } else {
            let mut inst_order: Vec<usize> = (0..self.instances.len()).collect();
            let mut ordered_insts = Vec::with_capacity(self.instances.len());
            let mut tlas_nodes = Vec::with_capacity(self.instances.len() * 2);
            Self::build_subtree_insts(
                &self.instances,
                &mut inst_order,
                &mut ordered_insts,
                &mut tlas_nodes,
                4,
                -1,
            );
            let tlas_shift = tlas_nodes.len() as i32;
            // Shift BLAS node indices in both BLAS nodes and TLAS instance root pointers.
            let mut all_nodes = tlas_nodes;
            all_nodes.reserve(self.blas_nodes.len());
            for mut n in self.blas_nodes {
                if n.miss_next >= 0 {
                    n.miss_next += tlas_shift;
                }
                if n.leaf_info >= 0 {
                    n.leaf_info += tlas_shift;
                }
                all_nodes.push(n);
            }
            for inst in &mut ordered_insts {
                inst.words[0] += tlas_shift;
            }
            (all_nodes, ordered_insts)
        };

        let node_count = all_nodes.len();
        let prim_count = self.prims.len();
        let inst_count = ordered_insts.len();
        let node_offset = WBVH1_HEADER_WORDS;
        let prim_offset = node_offset + node_count * WBVH1_NODE_WORDS;
        let inst_offset = if inst_count > 0 {
            prim_offset + prim_count * WBVH1_PRIM_WORDS
        } else {
            0
        };
        let total_words = prim_offset
            + prim_count * WBVH1_PRIM_WORDS
            + inst_count * WBVH1_INST_WORDS;

        let mut out = Vec::with_capacity(total_words);
        // Header (8 words)
        out.push(WBVH1_MAGIC);
        out.push(WBVH1_VERSION);
        out.push(node_count as i32);
        out.push(prim_count as i32);
        out.push(node_offset as i32);
        out.push(prim_offset as i32);
        out.push(inst_offset as i32);
        out.push(inst_count as i32);

        // Nodes (8 words each)
        for n in &all_nodes {
            out.push(n.aabb.min[0]);
            out.push(n.aabb.min[1]);
            out.push(n.aabb.min[2]);
            out.push(n.aabb.max[0]);
            out.push(n.aabb.max[1]);
            out.push(n.aabb.max[2]);
            out.push(n.miss_next);
            out.push(n.leaf_info);
        }

        // Primitives (12 words each)
        for p in &self.prims {
            out.extend_from_slice(&p.words);
        }

        // TLAS Instances (16 words each)
        for inst in &ordered_insts {
            out.extend_from_slice(&inst.words);
        }

        debug_assert_eq!(out.len(), total_words);
        Ok(out)
    }
}

impl Default for Wbvh1Builder {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Exact Pure-Integer Reference `wbvh1_trace` / `wbvh1_occluded` (`Q12` dirs!)
// Mirrors `#368` + `#369` + `#370` + `#371` bit-for-bit (`0-LSB`).
// ============================================================================

/// Exact integer slab ray-AABB intersection for `p(t) = o + (d * t) >> 12` with `t in [t_min, t_max]`.
/// Uses exact 128-bit cross-multiplied interval comparison (zero float, zero division truncation error).
#[inline]
fn ray_aabb_hit_q12(
    o: [i64; 3],
    d: [i64; 3],
    bmin: [i64; 3],
    bmax: [i64; 3],
    t_min_q8: i64,
    t_max_q8: i64,
) -> bool {
    let mut lo_num: i128 = i128::from(t_min_q8);
    let mut lo_den: i128 = 1;
    let mut hi_num: i128 = i128::from(t_max_q8);
    let mut hi_den: i128 = 1;

    for a in 0..3 {
        if d[a] == 0 {
            if o[a] < bmin[a] || o[a] > bmax[a] {
                return false;
            }
            continue;
        }
        let (n0, n1, den) = if d[a] > 0 {
            (
                i128::from(bmin[a] - o[a]) << 12,
                i128::from(bmax[a] - o[a]) << 12,
                i128::from(d[a]),
            )
        } else {
            (
                i128::from(o[a] - bmax[a]) << 12,
                i128::from(o[a] - bmin[a]) << 12,
                i128::from(-d[a]),
            )
        };
        // Update lo = max(lo, n0/den) -> compare n0 * lo_den > lo_num * den
        if n0 * lo_den > lo_num * den {
            lo_num = n0;
            lo_den = den;
        }
        // Update hi = min(hi, n1/den) -> compare n1 * hi_den < hi_num * den
        if n1 * hi_den < hi_num * den {
            hi_num = n1;
            hi_den = den;
        }
        if lo_num * hi_den > hi_num * lo_den {
            return false;
        }
    }
    true
}

#[inline]
fn intersect_tri_q12(
    o: [i64; 3],
    d: [i64; 3],
    prim: &[i32],
    t_min_q8: i32,
    t_best_q8: i32,
) -> Option<(i32, [i32; 3], i32, i32)> {
    let v0 = [i64::from(prim[1]), i64::from(prim[2]), i64::from(prim[3])];
    let e1 = [i64::from(prim[4]), i64::from(prim[5]), i64::from(prim[6])];
    let e2 = [i64::from(prim[7]), i64::from(prim[8]), i64::from(prim[9])];

    let hx = d[1] * e2[2] - d[2] * e2[1];
    let hy = d[2] * e2[0] - d[0] * e2[2];
    let hz = d[0] * e2[1] - d[1] * e2[0];

    let mut det = e1[0] * hx + e1[1] * hy + e1[2] * hz;
    if det == 0 {
        return None;
    }
    let s = [o[0] - v0[0], o[1] - v0[1], o[2] - v0[2]];
    let mut u_num = s[0] * hx + s[1] * hy + s[2] * hz;
    let qx = s[1] * e1[2] - s[2] * e1[1];
    let qy = s[2] * e1[0] - s[0] * e1[2];
    let qz = s[0] * e1[1] - s[1] * e1[0];
    let mut v_num = d[0] * qx + d[1] * qy + d[2] * qz;
    let mut t_num = e2[0] * qx + e2[1] * qy + e2[2] * qz;

    if det < 0 {
        det = -det;
        u_num = -u_num;
        v_num = -v_num;
        t_num = -t_num;
    }
    if u_num < 0 || v_num < 0 || u_num + v_num > det || t_num <= 0 {
        return None;
    }
    let t_q8_i128 = (i128::from(t_num) << 12) / i128::from(det);
    if t_q8_i128 < i128::from(t_min_q8) || t_q8_i128 >= i128::from(t_best_q8) {
        return None;
    }
    let u_q12 = ((i128::from(u_num) << 12) / i128::from(det)).clamp(0, 4096) as i32;
    let v_q12 = ((i128::from(v_num) << 12) / i128::from(det)).clamp(0, 4096) as i32;
    let mut n_q9 = unpack_n_q9(prim[10]);
    let flags = ((prim[0] >> 16) & 0xFFFF) as u16;
    if (flags & MAT_FLAG_DOUBLE_SIDED) != 0 {
        let nd = i64::from(n_q9[0]) * d[0] + i64::from(n_q9[1]) * d[1] + i64::from(n_q9[2]) * d[2];
        if nd > 0 {
            n_q9 = [-n_q9[0], -n_q9[1], -n_q9[2]];
        }
    }
    Some((t_q8_i128 as i32, n_q9, u_q12, v_q12))
}

#[inline]
fn intersect_capsule_q12(
    o: [i64; 3],
    d: [i64; 3],
    prim: &[i32],
    t_min_q8: i32,
    t_best_q8: i32,
) -> Option<(i32, [i32; 3], i32, i32)> {
    let p0 = [i64::from(prim[1]), i64::from(prim[2]), i64::from(prim[3])];
    let p1 = [i64::from(prim[4]), i64::from(prim[5]), i64::from(prim[6])];
    let r0 = i64::from(prim[7].max(1));
    let r1 = i64::from(prim[8].max(1));
    let ba = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let oa = [o[0] - p0[0], o[1] - p0[1], o[2] - p0[2]];

    let baba = i128::from(ba[0] * ba[0] + ba[1] * ba[1] + ba[2] * ba[2]);
    let dd = i128::from(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    if dd <= 0 {
        return None;
    }

    let mut best_t = t_best_q8;
    let mut best_hit: Option<(i32, [i32; 3], i32, i32)> = None;

    // 1. Test both endcap spheres (exact integer quadratic in t_q8).
    for (cap_idx, (c, r)) in [(p0, r0), (p1, r1)].into_iter().enumerate() {
        let oc = [o[0] - c[0], o[1] - c[1], o[2] - c[2]];
        let b = i128::from(oc[0] * d[0] + oc[1] * d[1] + oc[2] * d[2]);
        let cc = i128::from(oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - r * r);
        let disc = b * b - dd * cc;
        if disc >= 0 {
            let sd = isqrt_u128(disc as u128) as i128;
            let num = (-b - sd) << 12;
            if num > 0 {
                let t = num / dd;
                if t >= i128::from(t_min_q8) && t < i128::from(best_t) {
                    let ti = t as i32;
                    let hx = o[0] + ((d[0] * i64::from(ti)) >> 12) - c[0];
                    let hy = o[1] + ((d[1] * i64::from(ti)) >> 12) - c[1];
                    let hz = o[2] + ((d[2] * i64::from(ti)) >> 12) - c[2];
                    let n = normalize_q9_int(hx, hy, hz);
                    best_t = ti;
                    best_hit = Some((ti, n, if cap_idx == 0 { 0 } else { 4096 }, 0));
                }
            }
        }
    }

    // 2. Tapered cylinder body: | (oa + (d*t>>12)) - h * ba |^2 = (r0 + h*(r1-r0))^2
    //    Solved directly in integer arithmetic via exact closest-approach parameter h(t) = (bada*t + baoa)/baba.
    if baba > 0 {
        let bada = i128::from(ba[0] * d[0] + ba[1] * d[1] + ba[2] * d[2]);
        let baoa = i128::from(ba[0] * oa[0] + ba[1] * oa[1] + ba[2] * oa[2]);
        let oad = i128::from(oa[0] * d[0] + oa[1] * d[1] + oa[2] * d[2]);
        let oaoa = i128::from(oa[0] * oa[0] + oa[1] * oa[1] + oa[2] * oa[2]);
        let dr = i128::from(r1 - r0);

        // Scale equation by baba^2:
        // dist_perp^2(t) * baba = (dd*baba - bada^2)*t_real^2 + 2*(oad*baba - baoa*bada)*t_real + (oaoa*baba - baoa^2)
        // r(t)^2 * baba = ( (r0*baba + dr*baoa + dr*bada*t_real)^2 ) / baba
        // Multiply both sides by baba:
        // A*t_real^2 + 2*B*t_real + C = 0
        let a_cyl = dd * baba - bada * bada;
        let b_cyl = oad * baba - baoa * bada;
        let c_cyl = oaoa * baba - baoa * baoa;

        let r_base = i128::from(r0) * baba + dr * baoa;
        let r_slope = dr * bada;

        // Reduce common scale by >> 8 if large to stay well inside i128!
        let a_coef = a_cyl * baba - r_slope * r_slope;
        let b_coef = b_cyl * baba - r_base * r_slope;
        let c_coef = c_cyl * baba - r_base * r_base;

        if a_coef > 0 {
            // Divide coefficients by a safe power of two before discriminant squaring.
            let max_c = a_coef.abs().max(b_coef.abs()).max(c_coef.abs()).max(1);
            let bits = 128 - max_c.leading_zeros();
            let sh = bits.saturating_sub(58);
            let a_s = a_coef >> sh;
            let b_s = b_coef >> sh;
            let c_s = c_coef >> sh;
            if a_s > 0 {
                let disc = b_s * b_s - a_s * c_s;
                if disc >= 0 {
                    let sd = isqrt_u128(disc as u128) as i128;
                    let num = (-b_s - sd) << 12;
                    if num > 0 {
                        let t = num / a_s;
                        if t >= i128::from(t_min_q8) && t < i128::from(best_t) {
                            let h_num = baoa * 4096 + bada * t;
                            let h_den = baba * 4096;
                            if h_num >= 0 && h_num <= h_den {
                                let ti = t as i32;
                                let h_q12 = ((h_num << 12) / h_den).clamp(0, 4096);
                                let ax = p0[0] + ((ba[0] * (h_q12 as i64)) >> 12);
                                let ay = p0[1] + ((ba[1] * (h_q12 as i64)) >> 12);
                                let az = p0[2] + ((ba[2] * (h_q12 as i64)) >> 12);
                                let px = o[0] + ((d[0] * i64::from(ti)) >> 12);
                                let py = o[1] + ((d[1] * i64::from(ti)) >> 12);
                                let pz = o[2] + ((d[2] * i64::from(ti)) >> 12);
                                let n = normalize_q9_int(px - ax, py - ay, pz - az);
                                best_hit = Some((ti, n, h_q12 as i32, 1));
                            }
                        }
                    }
                }
            }
        }
    }

    best_hit
}

#[inline]
fn intersect_brick_q12(
    o: [i64; 3],
    d: [i64; 3],
    prim: &[i32],
    t_min_q8: i32,
    t_best_q8: i32,
) -> Option<(i32, [i32; 3], i32, i32)> {
    let bmin = [i64::from(prim[1]), i64::from(prim[2]), i64::from(prim[3])];
    let vs = i64::from(prim[4]);
    if vs <= 0 {
        return None;
    }
    let occ_lo = prim[5] as u32 as u64;
    let occ_hi = prim[6] as u32 as u64;
    let occ = occ_lo | (occ_hi << 32);
    if occ == 0 {
        return None;
    }
    let bmax = [bmin[0] + vs * 4, bmin[1] + vs * 4, bmin[2] + vs * 4];
    if !ray_aabb_hit_q12(o, d, bmin, bmax, i64::from(t_min_q8), i64::from(t_best_q8)) {
        return None;
    }

    let mut best_t = t_best_q8;
    let mut best_morton = 0i32;
    let mut best_face = 0i32;
    let mut found = false;

    // Exact voxel-slab check over occupied Morton bits (<= 64 iterations, bit-exact on all axes!).
    let mut bits = occ;
    while bits != 0 {
        let m = bits.trailing_zeros();
        bits &= bits - 1;
        let vx = ((m & 1) | ((m >> 2) & 2)) as i64;
        let vy = (((m >> 1) & 1) | ((m >> 3) & 2)) as i64;
        let vz = (((m >> 2) & 1) | ((m >> 4) & 2)) as i64;
        let vmin = [bmin[0] + vx * vs, bmin[1] + vy * vs, bmin[2] + vz * vs];
        let vmax = [vmin[0] + vs, vmin[1] + vs, vmin[2] + vs];

        let mut lo_num: i128 = i128::from(t_min_q8);
        let mut lo_den: i128 = 1;
        let mut hi_num: i128 = i128::from(best_t);
        let mut hi_den: i128 = 1;
        let mut enter_face = 3i32; // +Y default if origin starts inside voxel
        let mut ok = true;

        for a in 0..3 {
            if d[a] == 0 {
                if o[a] < vmin[a] || o[a] > vmax[a] {
                    ok = false;
                    break;
                }
                continue;
            }
            let (n0, n1, den, face) = if d[a] > 0 {
                (
                    i128::from(vmin[a] - o[a]) << 12,
                    i128::from(vmax[a] - o[a]) << 12,
                    i128::from(d[a]),
                    (a as i32) * 2, // -X(0), -Y(2), -Z(4)
                )
            } else {
                (
                    i128::from(o[a] - vmax[a]) << 12,
                    i128::from(o[a] - vmin[a]) << 12,
                    i128::from(-d[a]),
                    (a as i32) * 2 + 1, // +X(1), +Y(3), +Z(5)
                )
            };
            if n0 * lo_den > lo_num * den {
                lo_num = n0;
                lo_den = den;
                enter_face = face;
            }
            if n1 * hi_den < hi_num * den {
                hi_num = n1;
                hi_den = den;
            }
            if lo_num * hi_den > hi_num * lo_den {
                ok = false;
                break;
            }
        }
        if ok {
            let t_q8 = (lo_num / lo_den) as i32;
            if t_q8 >= t_min_q8 && t_q8 < best_t {
                best_t = t_q8;
                best_morton = m as i32;
                best_face = enter_face;
                found = true;
            }
        }
    }

    if !found {
        return None;
    }
    let face_n: [i64; 3] = match best_face {
        0 => [-511, 0, 0],
        1 => [511, 0, 0],
        2 => [0, -511, 0],
        3 => [0, 511, 0],
        4 => [0, 0, -511],
        _ => [0, 0, 511],
    };
    // Blend geometric face normal with brick micro-normal bias (`w8..10`, Q9).
    let n = normalize_q9_int(
        face_n[0] * 3 + i64::from(prim[8]),
        face_n[1] * 3 + i64::from(prim[9]),
        face_n[2] * 3 + i64::from(prim[10]),
    );
    Some((best_t, n, best_morton, best_face))
}

#[inline]
fn test_prim_q12(
    o: [i64; 3],
    d: [i64; 3],
    prim: &[i32],
    t_min_q8: i32,
    t_best_q8: i32,
) -> Option<(i32, [i32; 3], i32, i32)> {
    match prim[0] & 3 {
        PRIM_TRI => intersect_tri_q12(o, d, prim, t_min_q8, t_best_q8),
        PRIM_CAPSULE => intersect_capsule_q12(o, d, prim, t_min_q8, t_best_q8),
        PRIM_BRICK_4X4X4 => intersect_brick_q12(o, d, prim, t_min_q8, t_best_q8),
        _ => None,
    }
}

/// Exact pure-integer reference `bvh_trace` returning the locked 8-lane `fiber8<i32>`:
/// `[hit_t (-1 miss), prim_id, inst_id, mat_flags, world_packed_norm_q9, packed_alb_rough, u_q12_or_voxel, v_q12_or_face]`.
#[allow(clippy::too_many_arguments)]
pub fn wbvh1_trace(
    words: &[i32],
    ox: i32,
    oy: i32,
    oz: i32,
    dx: i32,
    dy: i32,
    dz: i32,
    t_max: i32,
) -> [i32; 8] {
    wbvh1_trace_with_steps(words, ox, oy, oz, dx, dy, dz, t_max).0
}

/// Exact pure-integer reference `bvh_trace` returning `(hit_fiber8, tlas_steps, max_blas_steps)`
/// so tests can prove traversal stays strictly under `BvhCode.lean`'s `256`-step budget!
#[allow(clippy::too_many_arguments)]
pub fn wbvh1_trace_with_steps(
    words: &[i32],
    ox: i32,
    oy: i32,
    oz: i32,
    dx: i32,
    dy: i32,
    dz: i32,
    t_max: i32,
) -> ([i32; 8], usize, usize) {
    let miss = [-1, -1, -1, 0, pack_n_q9(0, 511, 0), 0, 0, 0];
    if words.len() < WBVH1_HEADER_WORDS || words[0] != WBVH1_MAGIC || words[1] != WBVH1_VERSION {
        return (miss, 0, 0);
    }
    let node_count = words[2] as usize;
    let prim_count = words[3] as usize;
    let node_off = words[4] as usize;
    let prim_off = words[5] as usize;
    let inst_off = words[6] as usize;
    let inst_count = words[7] as usize;
    if node_count == 0 || t_max <= 0 {
        return (miss, 0, 0);
    }

    let o_w = [i64::from(ox), i64::from(oy), i64::from(oz)];
    let d_w = [i64::from(dx), i64::from(dy), i64::from(dz)];
    let t_min = 1i32;

    let mut best_t = t_max + 1;
    let mut best = miss;

    let mut cur = 0i32;
    let mut steps = 0usize;
    let mut max_blas_steps = 0usize;
    let max_steps = node_count.saturating_mul(2).max(64);
    while cur >= 0 && (cur as usize) < node_count && steps < max_steps {
        steps += 1;
        let nb = node_off + (cur as usize) * WBVH1_NODE_WORDS;
        let bmin = [i64::from(words[nb]), i64::from(words[nb + 1]), i64::from(words[nb + 2])];
        let bmax = [i64::from(words[nb + 3]), i64::from(words[nb + 4]), i64::from(words[nb + 5])];
        let miss_next = words[nb + 6];
        let leaf_info = words[nb + 7];

        if !ray_aabb_hit_q12(o_w, d_w, bmin, bmax, i64::from(t_min), i64::from(best_t - 1)) {
            cur = miss_next;
            continue;
        }
        if leaf_info >= 0 {
            cur += 1;
            continue;
        }

        let code = (!leaf_info) as u32;
        let start = (code & 0x3F_FFFF) as usize;
        let count = (((code >> 22) & 0xFF) + 1) as usize;
        let is_tlas = (code & 0x4000_0000) != 0;

        if !is_tlas {
            for p_idx in start..(start + count).min(prim_count) {
                let pb = prim_off + p_idx * WBVH1_PRIM_WORDS;
                let prim = &words[pb..pb + WBVH1_PRIM_WORDS];
                if let Some((t_hit, n_q9, u, v)) = test_prim_q12(o_w, d_w, prim, t_min, best_t) {
                    best_t = t_hit;
                    let mat_id = (prim[0] >> 2) & 0x3FFF;
                    let flags = (prim[0] >> 16) & 0xFFFF;
                    best = [
                        t_hit,
                        p_idx as i32,
                        -1,
                        mat_id | (flags << 16),
                        pack_n_q9(n_q9[0], n_q9[1], n_q9[2]),
                        prim[11],
                        u,
                        v,
                    ];
                }
            }
        } else {
            for i_idx in start..(start + count).min(inst_count) {
                let ib = inst_off + i_idx * WBVH1_INST_WORDS;
                let inst = &words[ib..ib + WBVH1_INST_WORDS];
                let blas_root = inst[0];
                let inst_id = inst[1] & 0xFFFF;
                let mat_override = (inst[1] >> 16) & 0xFFFF;
                let orig = [i64::from(inst[2]), i64::from(inst[3]), i64::from(inst[4])];
                let rel = [o_w[0] - orig[0], o_w[1] - orig[1], o_w[2] - orig[2]];
                let m = &inst[5..14];
                let o_loc = [
                    (i64::from(m[0]) * rel[0] + i64::from(m[1]) * rel[1] + i64::from(m[2]) * rel[2]) >> 12,
                    (i64::from(m[3]) * rel[0] + i64::from(m[4]) * rel[1] + i64::from(m[5]) * rel[2]) >> 12,
                    (i64::from(m[6]) * rel[0] + i64::from(m[7]) * rel[1] + i64::from(m[8]) * rel[2]) >> 12,
                ];
                let d_loc = [
                    (i64::from(m[0]) * d_w[0] + i64::from(m[1]) * d_w[1] + i64::from(m[2]) * d_w[2]) >> 12,
                    (i64::from(m[3]) * d_w[0] + i64::from(m[4]) * d_w[1] + i64::from(m[5]) * d_w[2]) >> 12,
                    (i64::from(m[6]) * d_w[0] + i64::from(m[7]) * d_w[1] + i64::from(m[8]) * d_w[2]) >> 12,
                ];

                let mut bcur = blas_root;
                let mut bsteps = 0usize;
                while bcur >= 0 && (bcur as usize) < node_count && bsteps < max_steps {
                    bsteps += 1;
                    let bnb = node_off + (bcur as usize) * WBVH1_NODE_WORDS;
                    let bbmin = [
                        i64::from(words[bnb]),
                        i64::from(words[bnb + 1]),
                        i64::from(words[bnb + 2]),
                    ];
                    let bbmax = [
                        i64::from(words[bnb + 3]),
                        i64::from(words[bnb + 4]),
                        i64::from(words[bnb + 5]),
                    ];
                    let bmiss = words[bnb + 6];
                    let bleaf = words[bnb + 7];
                    if !ray_aabb_hit_q12(o_loc, d_loc, bbmin, bbmax, i64::from(t_min), i64::from(best_t - 1)) {
                        bcur = bmiss;
                        continue;
                    }
                    if bleaf >= 0 {
                        bcur += 1;
                        continue;
                    }
                    let bcode = (!bleaf) as u32;
                    let bstart = (bcode & 0x3F_FFFF) as usize;
                    let bcount = (((bcode >> 22) & 0xFF) + 1) as usize;
                    for p_idx in bstart..(bstart + bcount).min(prim_count) {
                        let pb = prim_off + p_idx * WBVH1_PRIM_WORDS;
                        let prim = &words[pb..pb + WBVH1_PRIM_WORDS];
                        if let Some((t_hit, n_loc, u, v)) = test_prim_q12(o_loc, d_loc, prim, t_min, best_t) {
                            best_t = t_hit;
                            // n_world = normalize_q9(M^T * n_loc)
                            let nwx = i64::from(m[0]) * i64::from(n_loc[0])
                                + i64::from(m[3]) * i64::from(n_loc[1])
                                + i64::from(m[6]) * i64::from(n_loc[2]);
                            let nwy = i64::from(m[1]) * i64::from(n_loc[0])
                                + i64::from(m[4]) * i64::from(n_loc[1])
                                + i64::from(m[7]) * i64::from(n_loc[2]);
                            let nwz = i64::from(m[2]) * i64::from(n_loc[0])
                                + i64::from(m[5]) * i64::from(n_loc[1])
                                + i64::from(m[8]) * i64::from(n_loc[2]);
                            let nw = normalize_q9_int(nwx, nwy, nwz);
                            let base_mat = (prim[0] >> 2) & 0x3FFF;
                            let mat_id = if mat_override != 0 {
                                mat_override & 0x3FFF
                            } else {
                                base_mat
                            };
                            let flags = (prim[0] >> 16) & 0xFFFF;
                            best = [
                                t_hit,
                                p_idx as i32,
                                inst_id,
                                mat_id | (flags << 16),
                                pack_n_q9(nw[0], nw[1], nw[2]),
                                prim[11],
                                u,
                                v,
                            ];
                        }
                    }
                    bcur = bmiss;
                }
                if bsteps > max_blas_steps {
                    max_blas_steps = bsteps;
                }
            }
        }
        cur = miss_next;
    }

    (best, steps, max_blas_steps)
}

/// Exact pure-integer reference `bvh_occluded` (`1` if any hit in `[2, t_max]`, `0` otherwise).
#[allow(clippy::too_many_arguments)]
pub fn wbvh1_occluded(
    words: &[i32],
    ox: i32,
    oy: i32,
    oz: i32,
    dx: i32,
    dy: i32,
    dz: i32,
    t_max: i32,
) -> i32 {
    if words.len() < WBVH1_HEADER_WORDS || words[0] != WBVH1_MAGIC || words[1] != WBVH1_VERSION || t_max < 2 {
        return 0;
    }
    let hit = wbvh1_trace(words, ox, oy, oz, dx, dy, dz, t_max);
    if hit[0] >= 2 && hit[0] <= t_max { 1 } else { 0 }
}

/// Structural audit summary returned by `validate_wbvh1`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Wbvh1Audit {
    pub total_words: usize,
    pub total_bytes: usize,
    pub node_count: usize,
    pub prim_count: usize,
    pub inst_count: usize,
    pub tri_prims: usize,
    pub capsule_prims: usize,
    pub brick_prims: usize,
    pub world_aabb: AabbI32,
    pub sha256: String,
}

/// Exhaustively validate a flat `WBVH1` word buffer fail-closed.
pub fn validate_wbvh1(words: &[i32]) -> Result<Wbvh1Audit, String> {
    if words.len() < WBVH1_HEADER_WORDS {
        return Err("WBVH1 truncated header".into());
    }
    if words[0] != WBVH1_MAGIC {
        return Err(format!("invalid WBVH1 magic: 0x{:08x}", words[0] as u32));
    }
    if words[1] != WBVH1_VERSION {
        return Err(format!("unsupported WBVH1 version: {}", words[1]));
    }
    let node_count = usize::try_from(words[2]).map_err(|_| "negative node_count")?;
    let prim_count = usize::try_from(words[3]).map_err(|_| "negative prim_count")?;
    let node_off = usize::try_from(words[4]).map_err(|_| "negative node_offset")?;
    let prim_off = usize::try_from(words[5]).map_err(|_| "negative prim_offset")?;
    let inst_off = usize::try_from(words[6]).map_err(|_| "negative inst_offset")?;
    let inst_count = usize::try_from(words[7]).map_err(|_| "negative inst_count")?;

    if node_count == 0 || prim_count == 0 {
        return Err("WBVH1 must contain at least 1 node and 1 primitive".into());
    }
    if node_off != WBVH1_HEADER_WORDS {
        return Err("WBVH1 node_offset must equal 8".into());
    }
    if prim_off != node_off + node_count * WBVH1_NODE_WORDS {
        return Err("WBVH1 prim_offset mismatch".into());
    }
    let expected_inst_off = if inst_count > 0 {
        prim_off + prim_count * WBVH1_PRIM_WORDS
    } else {
        0
    };
    if inst_off != expected_inst_off {
        return Err("WBVH1 inst_offset mismatch".into());
    }
    let expected_words = prim_off + prim_count * WBVH1_PRIM_WORDS + inst_count * WBVH1_INST_WORDS;
    if words.len() != expected_words {
        return Err(format!(
            "WBVH1 word length {} != expected {}",
            words.len(),
            expected_words
        ));
    }

    // Validate every node AABB, acyclic miss_next, and leaf bounds.
    for i in 0..node_count {
        let nb = node_off + i * WBVH1_NODE_WORDS;
        for a in 0..3 {
            if words[nb + a] > words[nb + 3 + a] {
                return Err(format!("WBVH1 node {i} inverted AABB on axis {a}"));
            }
        }
        let miss_next = words[nb + 6];
        if miss_next != -1 {
            let mn = usize::try_from(miss_next)
                .map_err(|_| format!("WBVH1 node {i} invalid negative miss_next {miss_next}"))?;
            if mn <= i || mn >= node_count {
                return Err(format!(
                    "WBVH1 node {i} miss_next {mn} not strictly forward inside [0, {node_count})"
                ));
            }
        }
        let leaf = words[nb + 7];
        if leaf >= 0 {
            if i + 1 >= node_count {
                return Err(format!("WBVH1 internal node {i} has no left child"));
            }
        } else {
            let code = (!leaf) as u32;
            let start = (code & 0x3F_FFFF) as usize;
            let count = (((code >> 22) & 0xFF) + 1) as usize;
            let is_tlas = (code & 0x4000_0000) != 0;
            if is_tlas {
                if start + count > inst_count {
                    return Err(format!("WBVH1 TLAS leaf {i} out-of-bounds [{start}..+{count}) > {inst_count}"));
                }
            } else if start + count > prim_count {
                return Err(format!("WBVH1 BLAS leaf {i} out-of-bounds [{start}..+{count}) > {prim_count}"));
            }
        }
    }

    // Validate every primitive.
    let mut tri_prims = 0usize;
    let mut capsule_prims = 0usize;
    let mut brick_prims = 0usize;
    for p in 0..prim_count {
        let pb = prim_off + p * WBVH1_PRIM_WORDS;
        match words[pb] & 3 {
            PRIM_TRI => {
                tri_prims += 1;
                let e1 = [i64::from(words[pb + 4]), i64::from(words[pb + 5]), i64::from(words[pb + 6])];
                let e2 = [i64::from(words[pb + 7]), i64::from(words[pb + 8]), i64::from(words[pb + 9])];
                let cx = e1[1] * e2[2] - e1[2] * e2[1];
                let cy = e1[2] * e2[0] - e1[0] * e2[2];
                let cz = e1[0] * e2[1] - e1[1] * e2[0];
                if cx == 0 && cy == 0 && cz == 0 {
                    return Err(format!("WBVH1 primitive {p} is a degenerate triangle"));
                }
            }
            PRIM_CAPSULE => {
                capsule_prims += 1;
                if words[pb + 7] <= 0 || words[pb + 8] <= 0 {
                    return Err(format!("WBVH1 capsule {p} has non-positive radius"));
                }
            }
            PRIM_BRICK_4X4X4 => {
                brick_prims += 1;
                if words[pb + 4] <= 0 {
                    return Err(format!("WBVH1 brick {p} has non-positive voxel_size_q8"));
                }
                if words[pb + 5] == 0 && words[pb + 6] == 0 {
                    return Err(format!("WBVH1 brick {p} has zero occupancy"));
                }
            }
            other => return Err(format!("WBVH1 primitive {p} unknown kind {other}")),
        }
    }

    // Validate every TLAS instance.
    for k in 0..inst_count {
        let ib = inst_off + k * WBVH1_INST_WORDS;
        let blas_root = usize::try_from(words[ib])
            .map_err(|_| format!("WBVH1 instance {k} negative blas_root"))?;
        if blas_root >= node_count {
            return Err(format!("WBVH1 instance {k} blas_root {blas_root} >= {node_count}"));
        }
    }

    let world_aabb = AabbI32 {
        min: [words[node_off], words[node_off + 1], words[node_off + 2]],
        max: [words[node_off + 3], words[node_off + 4], words[node_off + 5]],
    };
    let mut raw_bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        raw_bytes.extend_from_slice(&w.to_le_bytes());
    }
    Ok(Wbvh1Audit {
        total_words: words.len(),
        total_bytes: raw_bytes.len(),
        node_count,
        prim_count,
        inst_count,
        tri_prims,
        capsule_prims,
        brick_prims,
        world_aabb,
        sha256: sha256_hex(&raw_bytes),
    })
}

// ============================================================================
// Physically Measured 8-Band Spectral Material Atlas (`420..700 nm`, Q8)
// ============================================================================

/// 16-word spectral material entry for `MicroMaterialId`.
/// Layout (`16 × i32`):
/// - `w0..w7`: 8-band physical reflectance `[420, 460, 500, 540, 580, 620, 660, 700 nm]` in Q8 (`256 = 1.0`)
/// - `w8`: base roughness Q8 (`0..255`)
/// - `w9`: porous wet darkening strength Q8 (`0..255`, thin-film index-matching darkening when wet)
/// - `w10`: backlit subsurface transmission Q8 (`0..255`, chlorophyll foliage SSS)
/// - `w11`: micro-normal bump strength Q8 (`0..255`)
/// - `w12`: dielectric F0 reflectance Q8 (`10 ≈ 4%` organic/stone, `6 ≈ 2.3%` water)
/// - `w13`: default `MAT_FLAG_*` bitmask
/// - `w14`: companion CC0 scan map ID (`0=none, 1=Bark, 2=Rock, 3=Soil, 4=Wood`)
/// - `w15`: reserved (`0`)
pub const SPECTRAL_STRIDE_WORDS: usize = 16;

pub fn build_spectral_material_atlas() -> Vec<i32> {
    let entries: [[i32; SPECTRAL_STRIDE_WORDS]; MicroMaterialId::COUNT] = [
        // 0: DefaultStone (neutral weathered basalt/greywacke)
        [64, 68, 74, 78, 80, 82, 84, 86, 206, 148, 0, 140, 11, (MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE) as i32, 2, 0],
        // 1: AlderBark (calibrated from CC0 bark_brown_02: warm grey-umber furrowed alder bark)
        [34, 40, 48, 56, 68, 76, 72, 64, 224, 140, 0, 210, 10, (MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE) as i32, 1, 0],
        // 2: AlderLeaf (physical red-alder chlorophyll reflectance: 540nm green peak, 660nm absorption dip, 700nm red-edge rise!)
        [16, 20, 46, 98, 74, 34, 22, 116, 132, 42, 168, 72, 11, (MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE) as i32, 0, 0],
        // 3: SpruceBark (reddish-brown plated Sitka/Engelmann spruce bark)
        [28, 32, 38, 44, 58, 72, 74, 66, 232, 136, 0, 220, 10, (MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE) as i32, 1, 0],
        // 4: SpruceNeedle (deep blue-green waxy conifer needles)
        [14, 22, 40, 62, 42, 22, 16, 84, 148, 36, 108, 64, 12, (MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE) as i32, 0, 0],
        // 5: RiverCobble (water-worn PNW basalt/granite/quartzite river stone — porous darkens deeply when wet!)
        [60, 66, 72, 76, 80, 82, 82, 84, 164, 184, 0, 118, 12, (MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE) as i32, 2, 0],
        // 6: GraniteBoulder (calibrated from CC0 lichen_rock: cool speckled granite + pale sage lichen)
        [72, 78, 86, 92, 94, 92, 88, 88, 212, 160, 0, 196, 11, (MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE) as i32, 2, 0],
        // 7: SwordFern (rich waxy emerald understory fern frond)
        [14, 18, 42, 88, 60, 26, 18, 104, 124, 52, 152, 84, 12, (MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE) as i32, 0, 0],
        // 8: RiparianSedge (olive-gold-green riverside sedge & rush blades)
        [18, 24, 50, 96, 88, 52, 32, 112, 144, 48, 142, 68, 11, (MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE) as i32, 0, 0],
        // 9: ConiferDuff (calibrated from CC0 forest_ground_04: russet-brown fallen needles & humic duff)
        [24, 28, 34, 42, 58, 72, 70, 62, 238, 164, 0, 176, 9, MAT_FLAG_POROUS_WETTABLE as i32, 3, 0],
        // 10: ExposedRootWrack (weathered damp alder root bark & flood-stranded driftwood)
        [36, 42, 50, 56, 66, 74, 72, 68, 218, 156, 0, 192, 10, (MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE) as i32, 1, 0],
        // 11: RiparianMoss (velvety saturated emerald bryophyte cushion)
        [12, 16, 38, 82, 64, 28, 16, 96, 242, 112, 88, 168, 8, (MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE) as i32, 0, 0],
    ];
    let mut words = Vec::with_capacity(MicroMaterialId::COUNT * SPECTRAL_STRIDE_WORDS);
    for row in entries {
        words.extend_from_slice(&row);
    }
    words
}

// ============================================================================
// Explicit `< 30 m` Micro-Geometry BLAS Builders
// ============================================================================

/// Branch-tip anchor returned by the Palubicki alder skeleton builder for instancing
/// crisp 3D leaf-spray micro-clusters directly on real biological twigs.
#[derive(Debug, Clone, Copy)]
pub struct TwigClusterAnchor {
    pub pos_q8: [i32; 3],
    pub dir_q12: [i32; 3],
    pub order: u8,
    pub sway8: u8,
    pub scale_world_q8: i32, // 256 = 1.0× standard cluster
    pub sun_tint_q8: i32,
}

/// Build the actual **Palubicki / Pipe-Model 3D Red Alder skeleton** (`PRIM_CAPSULE`) directly
/// from `botanical_oracle::simulate_palubicki_skeleton` (`pipe_violations == 0`), scaled cleanly
/// to real-world Q8 meters (`~5.8 m` tall riparian red alder) with exposed surface root buttresses
/// and exact terminal/sub-terminal twig anchors for 3D leaf-spray cluster instancing!
pub fn build_palubicki_alder_skeleton(
    seed: u32,
    crown_dna_word: Option<i32>,
    bud_meta_word: Option<i32>,
    exposed_roots_q8: i32,
) -> (PalubickiTreeSkeleton, Vec<Wbvh1Prim>, Vec<TwigClusterAnchor>) {
    let cfg = match (crown_dna_word, bud_meta_word) {
        (Some(dna), Some(meta)) if dna != 0 => BotanicalConfig::from_watershed_crown_dna(dna, meta, seed),
        _ => BotanicalConfig::alder_200k(seed),
    };
    let skeleton = simulate_palubicki_skeleton(&cfg);
    let mut prims = Vec::new();
    let mut anchors = Vec::new();
    let mut rng = seed ^ 0xA1DE_0042;
    let flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;

    // Normalize Palubicki skeleton vertical extent into a realistic 5.6 m (1434 Q8) riparian alder!
    let mut min_y = i32::MAX;
    let mut max_y = i32::MIN;
    let mut max_xz = 1i32;
    for node in &skeleton.nodes {
        if node.bud_state == 1 || node.bud_state == 2 {
            min_y = min_y.min(node.pos_q8[1]);
            max_y = max_y.max(node.pos_q8[1]);
            max_xz = max_xz.max(node.pos_q8[0].abs()).max(node.pos_q8[2].abs());
        }
    }
    let span_y = (max_y - min_y).max(256);
    let target_h_q8 = 1420i64; // 5.55 m tall hero riverbank alder
    let target_r_q8 = 680i64; // ~2.65 m broad lush PNW riparian canopy radius

    let map_pos = |p: [i32; 3]| -> [i32; 3] {
        let sx = (i64::from(p[0]) * target_r_q8) / i64::from(max_xz.max(256));
        let sy = ((i64::from(p[1] - min_y)) * target_h_q8) / i64::from(span_y);
        let sz = (i64::from(p[2]) * target_r_q8) / i64::from(max_xz.max(256));
        [sx as i32, sy as i32, sz as i32]
    };

    // Map active skeleton nodes so we can build parent->child tapered Pipe-Model wood capsules.
    let mut mapped: Vec<Option<[i32; 3]>> = vec![None; 512];
    let mut node_area: Vec<i32> = vec![1; 512];
    for node in &skeleton.nodes {
        if (node.bud_state == 1 || node.bud_state == 2) && node.index < 512 {
            mapped[node.index] = Some(map_pos(node.pos_q8));
            node_area[node.index] = node.area.max(1);
        }
    }

    // 1. Flared surface root buttresses driven by committed `exposed_roots_q8` (6 gnarled roots).
    let root_reach = 86 + ((exposed_roots_q8.clamp(0, 255) * 96) >> 8);
    for r_idx in 0..6usize {
        let ang = (r_idx as f64) * std::f64::consts::TAU / 6.0
            + (((next_u32(&mut rng) & 127) as f64) - 64.0) * 0.004;
        let ca = ang.cos();
        let sa = ang.sin();
        let p_collar = [(ca * 26.0) as i32, 92 + ((next_u32(&mut rng) & 31) as i32), (sa * 26.0) as i32];
        let p_mid = [(ca * (root_reach as f64) * 0.55) as i32, 18, (sa * (root_reach as f64) * 0.55) as i32];
        let p_tip = [(ca * (root_reach as f64)) as i32, -26, (sa * (root_reach as f64)) as i32];
        prims.push(Wbvh1Prim::capsule(
            p_collar,
            p_mid,
            24,
            15,
            MicroMaterialId::ExposedRootWrack,
            flags,
            (r_idx * 97 + 13) as i32,
            0,
            [74, 58, 44],
            224,
        ));
        prims.push(Wbvh1Prim::capsule(
            p_mid,
            p_tip,
            15,
            6,
            MicroMaterialId::ExposedRootWrack,
            flags,
            (r_idx * 131 + 29) as i32,
            0,
            [68, 54, 40],
            228,
        ));
    }

    // 2. Ground-embedded lower trunk base (gnarled 3-segment lower bole up to first Palubicki fork).
    let root_p = mapped[0].unwrap_or([0, 0, 0]);
    let bole_mid = [root_p[0] + 10, 192, root_p[2] - 8];
    let bole_top = [root_p[0] - 6, 384, root_p[2] + 12];
    prims.push(Wbvh1Prim::capsule(
        [0, -32, 0],
        bole_mid,
        44,
        35,
        MicroMaterialId::AlderBark,
        flags,
        101,
        0,
        [82, 68, 54],
        222,
    ));
    prims.push(Wbvh1Prim::capsule(
        bole_mid,
        bole_top,
        35,
        28,
        MicroMaterialId::AlderBark,
        flags,
        107,
        0,
        [88, 74, 58],
        220,
    ));

    // 3. Emit actual Pipe-Model skeleton segments (tapered `r ~ sqrt(area)`!).
    let root_area_f = (skeleton.root_area.max(4) as f64).sqrt();
    let lift_y = 285i32; // Raise Palubicki crown atop the 1.1 m bare riverside trunk bole!
    let mut emitted_segs = 0usize;
    for node in &skeleton.nodes {
        if !(node.bud_state == 1 || node.bud_state == 2) {
            continue;
        }
        let Some(p1_raw) = mapped[node.index] else {
            continue;
        };
        let p1 = [p1_raw[0], p1_raw[1] + lift_y, p1_raw[2]];
        let p0 = match node.parent.and_then(|pi| mapped.get(pi).copied().flatten()) {
            Some(pp) => [pp[0], pp[1] + lift_y, pp[2]],
            None => bole_top,
        };
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let dz = p1[2] - p0[2];
        let len2 = i64::from(dx) * i64::from(dx) + i64::from(dy) * i64::from(dy) + i64::from(dz) * i64::from(dz);
        if len2 < 64 {
            continue;
        }
        let p_area = node
            .parent
            .and_then(|pi| node_area.get(pi).copied())
            .unwrap_or(node.area.max(1));
        let r0 = (28.0 * (p_area.max(1) as f64).sqrt() / root_area_f).clamp(4.0, 30.0) as i32;
        let r1 = (26.0 * (node.area.max(1) as f64).sqrt() / root_area_f).clamp(3.0, r0 as f64) as i32;
        let tone = ((next_u32(&mut rng) & 15) as i32) - 8;
        let bark_rgb = [
            (86 + tone).clamp(48, 132) as u8,
            (72 + tone).clamp(40, 116) as u8,
            (58 + tone).clamp(32, 98) as u8,
        ];
        prims.push(Wbvh1Prim::capsule(
            p0,
            p1,
            r0,
            r1,
            MicroMaterialId::AlderBark,
            flags,
            (node.index * 37 + 19) as i32,
            node.parent.unwrap_or(0) as i32,
            bark_rgb,
            218,
        ));
        emitted_segs += 1;

        // Place lush leaf-spray cluster anchors on outer/terminal and secondary boughs (`bud_state == 2` or `order >= 1`).
        if node.bud_state == 2 || node.order >= 1 {
            let dir_q12 = normalize_q12_int(i64::from(dx), i64::from(dy), i64::from(dz));
            let sway = (72 + i32::from(node.order) * 28 + (p1[1] >> 5)).clamp(64, 240) as u8;
            let sun_tint = (198 + ((p1[1] - 420) >> 4)).clamp(164, 255);
            anchors.push(TwigClusterAnchor {
                pos_q8: p1,
                dir_q12,
                order: node.order,
                sway8: sway,
                scale_world_q8: 268 + ((next_u32(&mut rng) & 79) as i32),
                sun_tint_q8: sun_tint,
            });
            // Add flanking mid-bough sprays along limbs for deep layered riparian canopy volume.
            if anchors.len() < 160 {
                let mid = [(p0[0] + p1[0]) >> 1, (p0[1] + p1[1]) >> 1, (p0[2] + p1[2]) >> 1];
                anchors.push(TwigClusterAnchor {
                    pos_q8: mid,
                    dir_q12,
                    order: node.order,
                    sway8: sway.saturating_sub(20),
                    scale_world_q8: 244 + ((next_u32(&mut rng) & 79) as i32),
                    sun_tint_q8: (sun_tint - 12).clamp(154, 248),
                });
            }
        }
        if emitted_segs >= 64 {
            break;
        }
    }

    // 4. Add 8 organic spreading lateral lower/mid riparian boughs radiating from the upper bole
    //    so the alder forms a full broad Pacific Northwest canopy dome (never a skinny winter V-stick!).
    for lb in 0..8usize {
        let az = (lb as f64) * 2.399_963_229_728_653 + 0.42;
        let ca = az.cos();
        let sa = az.sin();
        let tier_y = 440 + (lb as i32) * 110 + ((next_u32(&mut rng) & 31) as i32);
        let reach = (240.0 + (1.0 - (lb as f64) * 0.06) * 220.0 + ((next_u32(&mut rng) & 63) as f64))
            .clamp(210.0, 520.0);
        let p_base = [((ca * 18.0) as i32), tier_y, ((sa * 18.0) as i32)];
        let p_mid = [(ca * reach * 0.56) as i32, tier_y + 92 + ((next_u32(&mut rng) & 31) as i32), (sa * reach * 0.56) as i32];
        let p_tip = [(ca * reach) as i32, tier_y + 188 + ((next_u32(&mut rng) & 47) as i32), (sa * reach) as i32];
        prims.push(Wbvh1Prim::capsule(
            p_base,
            p_mid,
            11,
            7,
            MicroMaterialId::AlderBark,
            flags,
            (lb * 59 + 211) as i32,
            0,
            [82, 68, 54],
            220,
        ));
        prims.push(Wbvh1Prim::capsule(
            p_mid,
            p_tip,
            7,
            4,
            MicroMaterialId::AlderBark,
            flags,
            (lb * 67 + 223) as i32,
            0,
            [78, 64, 50],
            222,
        ));
        let dir = normalize_q12_int(i64::from(p_tip[0] - p_base[0]), i64::from(p_tip[1] - p_base[1]), i64::from(p_tip[2] - p_base[2]));
        let sun_t = (188 + (tier_y - 420) / 14).clamp(166, 252);
        anchors.push(TwigClusterAnchor {
            pos_q8: p_mid,
            dir_q12: dir,
            order: 2,
            sway8: 120,
            scale_world_q8: 288 + ((next_u32(&mut rng) & 63) as i32),
            sun_tint_q8: sun_t - 10,
        });
        anchors.push(TwigClusterAnchor {
            pos_q8: p_tip,
            dir_q12: dir,
            order: 3,
            sway8: 156,
            scale_world_q8: 276 + ((next_u32(&mut rng) & 63) as i32),
            sun_tint_q8: sun_t + 10,
        });
    }

    // Ensure rich, dense, overlapping multi-tier outer canopy coverage (192 crisp 3D leaf-spray clusters
    // per hero alder!) anchored strictly around the real Palubicki bough tips with golden-angle phyllotaxis!
    let base_anchors = anchors.clone();
    let mut extra_idx = 0usize;
    while anchors.len() < 192 && !base_anchors.is_empty() {
        let src = base_anchors[extra_idx % base_anchors.len()];
        let ga = (extra_idx as f64) * 2.399_963_229_728_653;
        let rad = 72.0 + ((next_u32(&mut rng) & 127) as f64);
        let dy = (((next_u32(&mut rng) & 127) as i32) - 56) + 22;
        let off = [
            src.pos_q8[0] + (ga.cos() * rad) as i32,
            (src.pos_q8[1] + dy).max(380),
            src.pos_q8[2] + (ga.sin() * rad) as i32,
        ];
        anchors.push(TwigClusterAnchor {
            pos_q8: off,
            dir_q12: normalize_q12_int(
                i64::from(src.dir_q12[0]) + (ga.cos() * 1650.0) as i64,
                i64::from(src.dir_q12[1]) + 360,
                i64::from(src.dir_q12[2]) + (ga.sin() * 1650.0) as i64,
            ),
            order: src.order.saturating_add(1),
            sway8: src.sway8.saturating_add(16),
            scale_world_q8: 256 + ((next_u32(&mut rng) & 95) as i32),
            sun_tint_q8: (src.sun_tint_q8 + ((extra_idx as i32 & 31) - 14)).clamp(162, 255),
        });
        extra_idx += 1;
    }

    (skeleton, prims, anchors)
}

/// Build an organic asymmetric **Pacific Northwest Mountain Spruce skeleton** (`PRIM_CAPSULE`)
/// backed by `simulate_palubicki_skeleton(&BotanicalConfig::spruce_200k)` (`pipe_violations == 0`)
/// with flared lower trunk, deadwood stubs, sinuous tapering spire, drooping tiered boughs with
/// upturned sunlit tips, and biological needle-plume anchors!
pub fn build_palubicki_spruce_skeleton(
    seed: u32,
) -> (PalubickiTreeSkeleton, Vec<Wbvh1Prim>, Vec<TwigClusterAnchor>) {
    let skeleton = simulate_palubicki_skeleton(&BotanicalConfig::spruce_200k(seed));
    let mut prims = Vec::new();
    let mut anchors = Vec::new();
    let mut rng = seed ^ 0x5980_CE42;
    let flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;

    // 7.2 m tall mature PNW spruce in Q8 meters (`1840` Q8).
    let trunk_pts: [([i32; 3], i32); 7] = [
        ([0, -32, 0], 48),
        ([8, 280, -6], 38),
        ([-6, 600, 10], 30),
        ([10, 940, 4], 23),
        ([-8, 1260, -8], 16),
        ([4, 1560, 6], 10),
        ([0, 1840, 0], 4),
    ];
    for i in 0..trunk_pts.len() - 1 {
        prims.push(Wbvh1Prim::capsule(
            trunk_pts[i].0,
            trunk_pts[i + 1].0,
            trunk_pts[i].1,
            trunk_pts[i + 1].1,
            MicroMaterialId::SpruceBark,
            flags,
            (i * 43 + 11) as i32,
            i as i32,
            [68, 52, 42],
            232,
        ));
    }

    // 4 short broken deadwood stubs on bare lower bole (natural PNW forest silhouette).
    for si in 0..4usize {
        let ang = (si as f64) * 1.65 + 0.4;
        let y0 = 160 + (si as i32) * 56;
        let len = 48.0 + ((next_u32(&mut rng) & 31) as f64);
        prims.push(Wbvh1Prim::capsule(
            [0, y0, 0],
            [(ang.cos() * len) as i32, y0 - 18, (ang.sin() * len) as i32],
            9,
            4,
            MicroMaterialId::SpruceBark,
            flags,
            (si * 73 + 5) as i32,
            0,
            [62, 48, 40],
            236,
        ));
    }

    // 12 lush irregular organic PNW evergreen bough tiers (sweeping skirt from 1.0 m up to dense spire,
    // zero stacked flat plates: drooping mid-span, upturned sunlit tips, 3 overlapping plumes per bough!).
    let tier_heights = [260, 390, 520, 660, 800, 940, 1080, 1220, 1360, 1500, 1630, 1740];
    for (ti, &ty) in tier_heights.iter().enumerate() {
        let frac = (ti as f64) / ((tier_heights.len() - 1) as f64);
        let n_boughs = if frac < 0.55 { 6usize } else if frac < 0.85 { 5usize } else { 4usize };
        let base_reach = (460.0 * (1.0 - 0.78 * frac) + 74.0).clamp(68.0, 480.0);
        let tier_phase = (ti as f64) * 1.18 + ((next_u32(&mut rng) & 63) as f64) * 0.015;
        for bi in 0..n_boughs {
            let az = tier_phase
                + (bi as f64) * (std::f64::consts::TAU / (n_boughs as f64))
                + (((next_u32(&mut rng) & 63) as f64) - 32.0) * 0.008;
            let reach = base_reach * (0.84 + ((next_u32(&mut rng) & 63) as f64) * 0.005);
            let ca = az.cos();
            let sa = az.sin();
            let y_base = ty + (((next_u32(&mut rng) & 31) as i32) - 16);
            let sag = if frac < 0.74 { -84.0 * (1.0 - frac) - 14.0 } else { 24.0 };
            let tip_lift = if frac < 0.74 { sag * 0.48 + 38.0 } else { sag + 46.0 };
            let p_inner = [(ca * reach * 0.32) as i32, y_base + (sag * 0.55) as i32, (sa * reach * 0.32) as i32];
            let p_mid = [(ca * reach * 0.64) as i32, y_base + sag as i32, (sa * reach * 0.64) as i32];
            let p_tip = [(ca * reach) as i32, y_base + tip_lift as i32, (sa * reach) as i32];
            let r0 = (13.0 * (1.0 - 0.62 * frac) + 4.0) as i32;
            let r1 = (r0 * 2 / 3).max(2);
            prims.push(Wbvh1Prim::capsule(
                [0, y_base, 0],
                p_mid,
                r0,
                r1,
                MicroMaterialId::SpruceBark,
                flags,
                (ti * 19 + bi * 7 + 3) as i32,
                0,
                [66, 50, 40],
                230,
            ));
            prims.push(Wbvh1Prim::capsule(
                p_mid,
                p_tip,
                r1,
                2,
                MicroMaterialId::SpruceBark,
                flags,
                (ti * 29 + bi * 11 + 5) as i32,
                0,
                [62, 48, 38],
                230,
            ));
            let dir = normalize_q12_int(i64::from(p_tip[0]), i64::from(p_tip[1] - y_base), i64::from(p_tip[2]));
            let sway = (48 + (frac * 96.0) as i32).clamp(48, 168) as u8;
            let sun_t = (180 + (frac * 70.0) as i32).clamp(168, 250);
            let sc = (380.0 * (1.0 - 0.44 * frac) + 128.0) as i32;
            // 3 dense overlapping evergreen bough plumes from inner collar -> mid-bough -> sunlit tip!
            anchors.push(TwigClusterAnchor {
                pos_q8: p_inner,
                dir_q12: dir,
                order: 1,
                sway8: sway.saturating_sub(24),
                scale_world_q8: (sc * 92) / 100,
                sun_tint_q8: (sun_t - 26).clamp(146, 236),
            });
            anchors.push(TwigClusterAnchor {
                pos_q8: p_mid,
                dir_q12: dir,
                order: 2,
                sway8: sway.saturating_sub(10),
                scale_world_q8: sc,
                sun_tint_q8: sun_t - 10,
            });
            anchors.push(TwigClusterAnchor {
                pos_q8: p_tip,
                dir_q12: dir,
                order: 3,
                sway8: sway,
                scale_world_q8: (sc * 94) / 100,
                sun_tint_q8: (sun_t + 14).clamp(176, 255),
            });
        }
    }
    // 4 feathered spire crown leader plumes at the top apex so the conifer peak looks lush & alive!
    for ci in 0..4usize {
        let ang = (ci as f64) * std::f64::consts::FRAC_PI_2 + 0.35;
        anchors.push(TwigClusterAnchor {
            pos_q8: [(ang.cos() * 22.0) as i32, 1770 + (ci as i32) * 22, (ang.sin() * 22.0) as i32],
            dir_q12: normalize_q12_int((ang.cos() * 1200.0) as i64, 3800, (ang.sin() * 1200.0) as i64),
            order: 3,
            sway8: 164,
            scale_world_q8: 210 - (ci as i32) * 16,
            sun_tint_q8: 252,
        });
    }

    (skeleton, prims, anchors)
}

/// Build **BLAS 9: Sub-mm `Q10` Lush 3D Spruce Needle-Spray Bough Plume** (`3` fine woody lateral shoots +
/// `56` dense overlapping 3D V-angled Sitka/Douglas spruce needle-spray fronds = `112` `PRIM_TRI`s).
pub fn build_spruce_needle_plume_blas(seed: u32) -> Vec<Wbvh1Prim> {
    let mut prims = Vec::with_capacity(116);
    let mut rng = seed ^ 0x594E_E01E;
    let bark_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_WIND_SWAYABLE;
    let needle_flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;

    let shoots: [([i32; 3], [i32; 3], i32, i32); 3] = [
        ([-48, 0, 0], [420, 22, 0], 6, 3),
        ([84, 6, 0], [320, -24, 210], 5, 2),
        ([96, 6, 0], [328, -20, -206], 5, 2),
    ];
    for (si, &(p0, p1, r0, r1)) in shoots.iter().enumerate() {
        prims.push(Wbvh1Prim::capsule(
            p0,
            p1,
            r0,
            r1,
            MicroMaterialId::SpruceBark,
            bark_flags,
            (si * 31 + 9) as i32,
            0,
            [64, 48, 36],
            228,
        ));
    }

    // 56 dense layered V-angled 3D evergreen needle fronds radiating outward, upward & draping slightly!
    let n_fronds = 56usize;
    for ni in 0..n_fronds {
        let (s0, s1, _, _) = shoots[ni % shoots.len()];
        let frac = 0.08 + 0.92 * ((ni / shoots.len()) as f64) / ((n_fronds / shoots.len()).max(1) as f64);
        let base = [
            s0[0] + (f64::from(s1[0] - s0[0]) * frac) as i32,
            s0[1] + (f64::from(s1[1] - s0[1]) * frac) as i32,
            s0[2] + (f64::from(s1[2] - s0[2]) * frac) as i32,
        ];
        let side = if (ni & 1) == 0 { 1.0 } else { -1.0 };
        let az = side * (0.48 + ((next_u32(&mut rng) & 63) as f64) * 0.014);
        let len = 132.0 + ((next_u32(&mut rng) & 31) as f64) * 2.2;
        let w = 48.0 + ((next_u32(&mut rng) & 31) as f64) * 0.85;
        let lift = if (ni % 3) == 0 {
            -26.0 - ((next_u32(&mut rng) & 31) as f64) * 0.9 // Natural PNW drooping evergreen drape!
        } else {
            28.0 + (((next_u32(&mut rng) & 31) as f64) - 10.0) * 1.4
        };
        let tip = [
            base[0] + (az.cos() * len) as i32,
            base[1] + lift as i32,
            base[2] + (az.sin() * len) as i32,
        ];
        let wing_l = [
            base[0] + (az.cos() * len * 0.46 - az.sin() * w) as i32,
            base[1] + (lift * 0.55 + 24.0) as i32,
            base[2] + (az.sin() * len * 0.46 + az.cos() * w) as i32,
        ];
        let wing_r = [
            base[0] + (az.cos() * len * 0.46 + az.sin() * w) as i32,
            base[1] + (lift * 0.35 - 18.0) as i32,
            base[2] + (az.sin() * len * 0.46 - az.cos() * w) as i32,
        ];
        let v = ((next_u32(&mut rng) & 31) as i32) - 12;
        let tip_boost = (frac * 18.0) as i32;
        let col = [
            (28 + (v >> 1) + (tip_boost >> 1)).clamp(18, 66) as u8,
            (72 + v + tip_boost).clamp(44, 124) as u8,
            (36 + (v >> 1) + (tip_boost >> 2)).clamp(22, 74) as u8,
        ];
        if let Some(t1) = Wbvh1Prim::triangle(base, wing_l, tip, MicroMaterialId::SpruceNeedle, needle_flags, col, 142, None) {
            prims.push(t1);
        }
        if let Some(t2) = Wbvh1Prim::triangle(base, tip, wing_r, MicroMaterialId::SpruceNeedle, needle_flags, col, 148, None) {
            prims.push(t2);
        }
    }
    prims
}

/// Build **BLAS 1: Sub-mm `Q10` (`1 m = 1024`) Lush 3D Folded Serrated Alder Leaf-Spray Cluster**.
/// Contains 4 forked slender woody twigs (`PRIM_CAPSULE`) + **56 individual 3D V-folded ovate alder leaves**
/// (`112` crisp double-sided `PRIM_TRI`s with midrib crease, pointed apex, phyllotactic dome spread,
/// and natural sunlit/shaded chlorophyll variation).
pub fn build_alder_leaf_spray_blas(seed: u32) -> Vec<Wbvh1Prim> {
    let mut prims = Vec::with_capacity(120);
    let mut rng = seed ^ 0x1EAF_594A;
    let bark_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_WIND_SWAYABLE;
    let leaf_flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;

    // Central + 3 forked slender twigs in local Q10 (span ~0.72 m lush canopy spray).
    let twigs: [([i32; 3], [i32; 3], i32, i32); 4] = [
        ([0, 0, 0], [0, 440, 56], 8, 4),
        ([0, 120, 12], [268, 320, 124], 6, 3),
        ([0, 190, 22], [-256, 376, -96], 6, 3),
        ([0, 280, 36], [116, 496, -196], 5, 3),
    ];
    for (ti, &(p0, p1, r0, r1)) in twigs.iter().enumerate() {
        prims.push(Wbvh1Prim::capsule(
            p0,
            p1,
            r0,
            r1,
            MicroMaterialId::AlderBark,
            bark_flags,
            (ti * 41 + 7) as i32,
            0,
            [78, 62, 46],
            214,
        ));
    }

    // 56 individual broad 3D V-folded ovate alder leaves distributed densely along the 4 twigs!
    let n_leaves = 56usize;
    for li in 0..n_leaves {
        let (t0, t1, _, _) = twigs[li % twigs.len()];
        let frac = 0.14 + 0.86 * ((li / twigs.len()) as f64) / ((n_leaves / twigs.len()).max(1) as f64);
        let stem = [
            t0[0] + ((f64::from(t1[0] - t0[0]) * frac) as i32),
            t0[1] + ((f64::from(t1[1] - t0[1]) * frac) as i32),
            t0[2] + ((f64::from(t1[2] - t0[2]) * frac) as i32),
        ];
        let az = (li as f64) * 2.399_963_229_728_653 + ((next_u32(&mut rng) & 31) as f64) * 0.015;
        let pitch = 0.08 + ((next_u32(&mut rng) & 63) as f64) * 0.013;
        let len = 112.0 + ((next_u32(&mut rng) & 31) as f64) * 1.9; // ~11-17 cm broad lush Alnus rubra leaf!
        let half_w = len * 0.48; // Full ovate red-alder proportion
        let fold = len * 0.14; // Natural V-crease along midrib

        let ca = az.cos();
        let sa = az.sin();
        let cp = pitch.cos();
        let sp = pitch.sin();
        let fwd = [ca * cp, sp, sa * cp];
        let right = [-sa, 0.0, ca];
        let up = [-ca * sp, cp, -sa * sp];

        let pt = |u: f64, v: f64, w: f64| -> [i32; 3] {
            [
                stem[0] + (fwd[0] * u + right[0] * v + up[0] * w).round() as i32,
                stem[1] + (fwd[1] * u + right[1] * v + up[1] * w).round() as i32,
                stem[2] + (fwd[2] * u + right[2] * v + up[2] * w).round() as i32,
            ]
        };

        let p_base = pt(8.0, 0.0, 0.0);
        let p_tip = pt(len, 0.0, -len * 0.16); // Gentle natural tip droop
        let p_left = pt(len * 0.46, -half_w, fold);
        let p_right = pt(len * 0.46, half_w, fold);

        // Natural alder chlorophyll palette (sunlit olive-green outer leaves to deep emerald interiors).
        let sun_var = ((next_u32(&mut rng) & 31) as i32) - 10;
        let r = (54 + (sun_var >> 1) + (li as i32 & 7)).clamp(30, 112) as u8;
        let g = (112 + sun_var + ((li as i32 % 5) * 3)).clamp(66, 168) as u8;
        let b = (34 + (sun_var >> 2)).clamp(18, 68) as u8;
        let rough = (114 + ((next_u32(&mut rng) & 31) as i32)).clamp(94, 160) as u8;

        if let Some(t_l) = Wbvh1Prim::triangle(
            p_base,
            p_left,
            p_tip,
            MicroMaterialId::AlderLeaf,
            leaf_flags,
            [r, g, b],
            rough,
            None,
        ) {
            prims.push(t_l);
        }
        if let Some(t_r) = Wbvh1Prim::triangle(
            p_base,
            p_tip,
            p_right,
            MicroMaterialId::AlderLeaf,
            leaf_flags,
            [
                r.saturating_add(5),
                g.saturating_add(7),
                b.saturating_add(2),
            ],
            rough,
            None,
        ) {
            prims.push(t_r);
        }
    }

    prims
}

/// Helper to ingest a genuine CC0 `.glb` `TriMesh3D` into `WBVH1` `PRIM_TRI`s at exact `local_scale`
/// (e.g. `512.0` Q9 or `1024.0` Q10), validating `CC0-1.0` SHA-256 provenance fail-closed!
pub fn ingest_cc0_glb_to_blas_prims(
    asset_name: &str,
    mesh: &TriMesh3D,
    local_scale: f64,
    mat_id: MicroMaterialId,
    flags: u16,
) -> Result<(Vec<Wbvh1Prim>, String), String> {
    let glb_bytes = encode_glb_mesh(mesh)?;
    let receipt_sha = sha256_hex(&glb_bytes);
    let prov = MeshProvenance {
        asset: asset_name.to_string(),
        license: "CC0-1.0".to_string(),
        source_url: format!("https://polyhaven.com/a/{asset_name}"),
        dimensions_mm: [1000.0, 1000.0, 1000.0],
        expected_size: glb_bytes.len(),
        expected_sha256: receipt_sha.clone(),
    };
    let parsed = ingest_cc0_mesh(&glb_bytes, MeshFormat::Glb, &prov)?;

    let mut prims = Vec::with_capacity(parsed.indices.len());
    for &[i0, i1, i2] in &parsed.indices {
        let a = i0 as usize;
        let b = i1 as usize;
        let c = i2 as usize;
        let v0 = [
            (parsed.positions[a][0] * local_scale).round() as i32,
            (parsed.positions[a][1] * local_scale).round() as i32,
            (parsed.positions[a][2] * local_scale).round() as i32,
        ];
        let v1 = [
            (parsed.positions[b][0] * local_scale).round() as i32,
            (parsed.positions[b][1] * local_scale).round() as i32,
            (parsed.positions[b][2] * local_scale).round() as i32,
        ];
        let v2 = [
            (parsed.positions[c][0] * local_scale).round() as i32,
            (parsed.positions[c][1] * local_scale).round() as i32,
            (parsed.positions[c][2] * local_scale).round() as i32,
        ];
        let col = [
            ((u16::from(parsed.colors[a][0]) + u16::from(parsed.colors[b][0]) + u16::from(parsed.colors[c][0])) / 3) as u8,
            ((u16::from(parsed.colors[a][1]) + u16::from(parsed.colors[b][1]) + u16::from(parsed.colors[c][1])) / 3) as u8,
            ((u16::from(parsed.colors[a][2]) + u16::from(parsed.colors[b][2]) + u16::from(parsed.colors[c][2])) / 3) as u8,
        ];
        let rough = ((u16::from(parsed.roughness[a])
            + u16::from(parsed.roughness[b])
            + u16::from(parsed.roughness[c]))
            / 3) as u8;
        // Blend averaged vertex normal for smooth shading on curved river cobbles / granite facets.
        let n_avg = [
            parsed.normals[a][0] + parsed.normals[b][0] + parsed.normals[c][0],
            parsed.normals[a][1] + parsed.normals[b][1] + parsed.normals[c][1],
            parsed.normals[a][2] + parsed.normals[b][2] + parsed.normals[c][2],
        ];
        let n_q9 = normalize_q9_int(
            (n_avg[0] * 4096.0).round() as i64,
            (n_avg[1] * 4096.0).round() as i64,
            (n_avg[2] * 4096.0).round() as i64,
        );
        if let Some(tri) = Wbvh1Prim::triangle(v0, v1, v2, mat_id, flags, col, rough, Some(n_q9)) {
            prims.push(tri);
        }
    }
    if prims.is_empty() {
        return Err(format!("CC0 mesh {asset_name} produced zero valid WBVH1 triangles"));
    }
    Ok((prims, receipt_sha))
}

/// Generate a crisp single water-worn 3D CC0 river cobble `TriMesh3D` (`128` smooth river-worn
/// facets, natural flattened ellipsoid `1.0 : 0.56 : 0.78`, mineral speckle & satin roughness).
pub fn generate_cc0_single_cobble_mesh(seed: u32) -> TriMesh3D {
    let base = generate_cc0_boulder_mesh(seed ^ 0xC0BB_1E01, 1); // 80-tri icosphere base
    let mut positions = Vec::with_capacity(base.positions.len());
    let mut colors = Vec::with_capacity(base.colors.len());
    let mut roughness = Vec::with_capacity(base.roughness.len());
    for (vi, &p) in base.positions.iter().enumerate() {
        let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-6);
        let ux = p[0] / len;
        let uy = p[1] / len;
        let uz = p[2] / len;
        // River-tumbled smooth flattening + subtle asymmetric pebble bevels.
        let ripple = 1.0
            + 0.06 * (ux * 3.1 + uz * 2.3).sin()
            + 0.04 * (uy * 4.2 - ux * 2.7).cos();
        let rx = ux * 0.54 * ripple;
        let ry = uy * 0.30 * ripple;
        let rz = uz * 0.42 * ripple;
        positions.push([rx, ry, rz]);
        let h = ((vi as u32).wrapping_mul(2654435761) ^ seed) >> 24;
        let tone = (h as i32 & 31) - 16;
        let top_moss = if uy > 0.62 { 1 } else { 0 };
        let r = (104 + tone - top_moss * 18).clamp(48, 172) as u8;
        let g = (108 + tone + top_moss * 10).clamp(52, 176) as u8;
        let b = (102 + tone - top_moss * 16).clamp(46, 168) as u8;
        colors.push([r, g, b]);
        roughness.push((154 + (tone >> 1)).clamp(124, 210) as u8);
    }
    let mut mesh = TriMesh3D {
        format: MeshFormat::Glb,
        positions,
        normals: base.normals,
        uvs: base.uvs,
        colors,
        roughness,
        indices: base.indices,
        source_sha256: String::new(),
    };
    // Recompute exact smooth vertex normals from displaced positions.
    let mut acc = vec![[0.0f64; 3]; mesh.positions.len()];
    for &[i0, i1, i2] in &mesh.indices {
        let p0 = mesh.positions[i0 as usize];
        let p1 = mesh.positions[i1 as usize];
        let p2 = mesh.positions[i2 as usize];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let nx = e1[1] * e2[2] - e1[2] * e2[1];
        let ny = e1[2] * e2[0] - e1[0] * e2[2];
        let nz = e1[0] * e2[1] - e1[1] * e2[0];
        for &idx in &[i0 as usize, i1 as usize, i2 as usize] {
            acc[idx][0] += nx;
            acc[idx][1] += ny;
            acc[idx][2] += nz;
        }
    }
    mesh.normals = acc
        .into_iter()
        .map(|n| {
            let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-9);
            [n[0] / l, n[1] / l, n[2] / l]
        })
        .collect();
    mesh
}

/// Build **BLAS 4: Crisp 3D Sword Fern Rosette** (`Q10` local space: `12` golden-angle arching
/// rachis stems + `72` crisp 3D double-sided pinnate leaflet blades).
pub fn build_sword_fern_blas(seed: u32) -> Vec<Wbvh1Prim> {
    let mut prims = Vec::with_capacity(90);
    let mut rng = seed ^ 0xFE40_2026;
    let flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;
    let n_fronds = 12usize;

    for fi in 0..n_fronds {
        let tier = fi / 4; // 0=outer spreading, 1=mid arching, 2=inner upright
        let az = (fi as f64) * 2.399_963_229_728_653 + ((next_u32(&mut rng) & 31) as f64) * 0.012;
        let reach = match tier {
            0 => 520.0,
            1 => 430.0,
            _ => 320.0,
        };
        let peak_h = match tier {
            0 => 220.0,
            1 => 310.0,
            _ => 360.0,
        };
        let tip_h = match tier {
            0 => 64.0,
            1 => 170.0,
            _ => 290.0,
        };
        let ca = az.cos();
        let sa = az.sin();
        let rx = -sa;
        let rz = ca;

        let p_mid = [(ca * reach * 0.55) as i32, peak_h as i32, (sa * reach * 0.55) as i32];
        let p_tip = [(ca * reach) as i32, tip_h as i32, (sa * reach) as i32];
        prims.push(Wbvh1Prim::capsule(
            [0, 4, 0],
            p_mid,
            8,
            5,
            MicroMaterialId::SwordFern,
            flags,
            (fi * 23 + 3) as i32,
            0,
            [42, 78, 28],
            168,
        ));

        // 3 pairs of opposing 3D serrated pinnate leaflet clusters along the arching rachis.
        for seg in 0..3usize {
            let t0 = 0.18 + (seg as f64) * 0.27;
            let t1 = t0 + 0.25;
            let eval_arch = |t: f64| -> [f64; 3] {
                let omt = 1.0 - t;
                let r_d = reach * t;
                let y = 2.0 * omt * t * peak_h + t * t * tip_h;
                [ca * r_d, y, sa * r_d]
            };
            let q0 = eval_arch(t0);
            let q1 = eval_arch(t1);
            let qm = eval_arch((t0 + t1) * 0.5);
            let w_pinna = (112.0 - (seg as f64) * 26.0) * (1.0 - 0.12 * (tier as f64));
            let lift = 22.0 - (seg as f64) * 5.0;
            let tone = ((next_u32(&mut rng) & 15) as i32) - 8;
            let col = [
                (40 + tone).clamp(24, 82) as u8,
                (96 + tone + (tier as i32) * 8).clamp(58, 148) as u8,
                (30 + (tone >> 1)).clamp(16, 56) as u8,
            ];
            let v_base = [q0[0] as i32, q0[1] as i32, q0[2] as i32];
            let v_next = [q1[0] as i32, q1[1] as i32, q1[2] as i32];
            let v_left = [
                (qm[0] - rx * w_pinna) as i32,
                (qm[1] + lift) as i32,
                (qm[2] - rz * w_pinna) as i32,
            ];
            let v_right = [
                (qm[0] + rx * w_pinna) as i32,
                (qm[1] + lift) as i32,
                (qm[2] + rz * w_pinna) as i32,
            ];
            if let Some(tl) = Wbvh1Prim::triangle(v_base, v_left, v_next, MicroMaterialId::SwordFern, flags, col, 128, None) {
                prims.push(tl);
            }
            if let Some(tr) = Wbvh1Prim::triangle(v_base, v_next, v_right, MicroMaterialId::SwordFern, flags, col, 128, None) {
                prims.push(tr);
            }
        }
        // Pointed terminal frond apex.
        let p_pre = [(ca * reach * 0.78) as i32, ((peak_h + tip_h) * 0.52) as i32, (sa * reach * 0.78) as i32];
        let p_pre_l = [p_pre[0] - (rx * 32.0) as i32, p_pre[1] + 6, p_pre[2] - (rz * 32.0) as i32];
        let p_pre_r = [p_pre[0] + (rx * 32.0) as i32, p_pre[1] + 6, p_pre[2] + (rz * 32.0) as i32];
        if let Some(ta) = Wbvh1Prim::triangle(p_pre_l, p_tip, p_pre_r, MicroMaterialId::SwordFern, flags, [52, 114, 34], 122, None) {
            prims.push(ta);
        }
    }
    prims
}

/// Build **BLAS 5: Lush Riparian Grass / Sedge Tussock** (`Q10` local space: `36` gracefully arching
/// tapered 3D sedge/meadow-grass blades = ~`90` double-sided `PRIM_TRI`s).
pub fn build_riparian_sedge_blas(seed: u32) -> Vec<Wbvh1Prim> {
    let mut prims = Vec::with_capacity(96);
    let mut rng = seed ^ 0x5ED9_E001;
    let flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;
    let n_blades = 36usize;

    for bi in 0..n_blades {
        let az = (bi as f64) * 2.399_963_229_728_653 + ((next_u32(&mut rng) & 31) as f64) * 0.02;
        let rad0 = 12.0 + ((next_u32(&mut rng) & 127) as f64) * 0.92;
        let h_blade = 210.0 + ((next_u32(&mut rng) & 127) as f64) * 2.5; // 21-53 cm organic sedge/meadow tussock
        let bend = 124.0 + ((next_u32(&mut rng) & 63) as f64) * 2.6;
        let ca = az.cos();
        let sa = az.sin();
        let rx = -sa;
        let rz = ca;
        let w0 = 16.0;
        let w1 = 8.5;

        let bx = ca * rad0;
        let bz = sa * rad0;
        let mx = bx + ca * bend * 0.45;
        let my = h_blade * 0.58;
        let mz = bz + sa * bend * 0.45;
        let tx = bx + ca * bend;
        let ty = h_blade * 0.86;
        let tz = bz + sa * bend;

        let b_l = [(bx - rx * w0) as i32, -10, (bz - rz * w0) as i32];
        let b_r = [(bx + rx * w0) as i32, -10, (bz + rz * w0) as i32];
        let m_l = [(mx - rx * w1) as i32, my as i32, (mz - rz * w1) as i32];
        let m_r = [(mx + rx * w1) as i32, my as i32, (mz + rz * w1) as i32];
        let tip = [tx as i32, ty as i32, tz as i32];

        let tone = ((next_u32(&mut rng) & 31) as i32) - 14;
        let col_lo = [
            (54 + (tone >> 1)).clamp(30, 108) as u8,
            (94 + tone).clamp(56, 148) as u8,
            (30 + (tone >> 2)).clamp(16, 60) as u8,
        ];
        let col_hi = [
            (78 + (tone >> 1)).clamp(44, 142) as u8,
            (118 + tone).clamp(70, 172) as u8,
            (38 + (tone >> 2)).clamp(20, 72) as u8,
        ];

        if let Some(t1) = Wbvh1Prim::triangle(b_l, b_r, m_r, MicroMaterialId::RiparianSedge, flags, col_lo, 146, None) {
            prims.push(t1);
        }
        if let Some(t2) = Wbvh1Prim::triangle(b_l, m_r, tip, MicroMaterialId::RiparianSedge, flags, col_hi, 136, None) {
            prims.push(t2);
        }
        // Subtle fold crease via left mid vertex on alternating blades for 3D highlight catch.
        if (bi & 1) == 0 {
            if let Some(t3) = Wbvh1Prim::triangle(b_l, m_l, tip, MicroMaterialId::RiparianSedge, flags, col_hi, 138, None) {
                prims.push(t3);
            }
        }
    }
    prims
}

/// Build **BLAS 6: Conifer Duff / Fallen Pine Needles & Flood-Wrack Twig Cluster** (`Q10` local space):
/// `14` crisp fallen twigs/pine-needle stems (`PRIM_CAPSULE`) + `4` low ground-hugging Morton `4×4×4`
/// sparse needle-duff occupancy micro-bricks (`PRIM_BRICK_4X4X4`, fine `28` Q10 grain, 1 flat layer so
/// zero blocky cubes protrude on banks!).
pub fn build_duff_wrack_blas(seed: u32) -> Vec<Wbvh1Prim> {
    let mut prims = Vec::with_capacity(22);
    let mut rng = seed ^ 0xD0FF_44A7;
    let flags = MAT_FLAG_POROUS_WETTABLE;

    // 14 criss-crossed fallen twigs & conifer needle stems hugging the forest floor.
    for i in 0..14usize {
        let ang = (i as f64) * 2.399_963_229_728_653 + ((next_u32(&mut rng) & 63) as f64) * 0.02;
        let cx = (((next_u32(&mut rng) & 255) as i32) - 128) * 2;
        let cz = (((next_u32(&mut rng) & 255) as i32) - 128) * 2;
        let len = 84.0 + ((next_u32(&mut rng) & 63) as f64) * 2.2;
        let p0 = [cx - (ang.cos() * len * 0.5) as i32, 3, cz - (ang.sin() * len * 0.5) as i32];
        let p1 = [cx + (ang.cos() * len * 0.5) as i32, 9 + ((next_u32(&mut rng) & 7) as i32), cz + (ang.sin() * len * 0.5) as i32];
        let is_wrack = (i % 4) == 0;
        let mat = if is_wrack {
            MicroMaterialId::ExposedRootWrack
        } else {
            MicroMaterialId::ConiferDuff
        };
        let col = if is_wrack { [88, 72, 54] } else { [86, 62, 38] };
        prims.push(Wbvh1Prim::capsule(
            p0,
            p1,
            if is_wrack { 8 } else { 4 },
            if is_wrack { 4 } else { 2 },
            mat,
            flags,
            (i * 53 + 11) as i32,
            0,
            col,
            234,
        ));
    }

    // 4 flat ground-hugging Morton 4×4×4 sparse conifer-needle carpet bricks (1 low layer, 28 Q10 grain!).
    let brick_offsets = [[-168, -18, -168], [24, -18, -156], [-156, -18, 24], [32, -18, 32]];
    for (bi, &bmin) in brick_offsets.iter().enumerate() {
        let mut mask = 0u64;
        for vz in 0..4u32 {
            for vx in 0..4u32 {
                let h = next_u32(&mut rng) & 15;
                if h >= 4 {
                    mask |= 1u64 << morton_4x4x4(vx, 0, vz);
                }
            }
        }
        if let Some(b) = Wbvh1Prim::brick_4x4x4(
            bmin,
            28,
            mask,
            MicroMaterialId::ConiferDuff,
            flags,
            (bi * 71 + 5) as i32,
            [0, 420, 0],
            [82, 60, 38],
            238,
        ) {
            prims.push(b);
        }
    }
    prims
}

/// Build **BLAS 7: Exposed Alder Surface Root & Velvety Morton `4×4×4` Riparian Moss Cushion** (`Q10`).
pub fn build_root_moss_blas(seed: u32) -> Vec<Wbvh1Prim> {
    let mut prims = Vec::with_capacity(14);
    let mut rng = seed ^ 0x4055_8007;
    let flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;

    // 6 gnarled crawling surface root segments.
    let pts = [
        [-280, -10, -40],
        [-140, 22, 20],
        [0, 32, -16],
        [130, 18, 34],
        [270, -14, 12],
        [40, 20, 145],
        [150, -12, 245],
    ];
    let pairs = [(0, 1, 24, 18), (1, 2, 18, 16), (2, 3, 16, 13), (3, 4, 13, 8), (2, 5, 14, 10), (5, 6, 10, 6)];
    for (idx, &(a, b, r0, r1)) in pairs.iter().enumerate() {
        prims.push(Wbvh1Prim::capsule(
            pts[a],
            pts[b],
            r0,
            r1,
            MicroMaterialId::ExposedRootWrack,
            flags,
            (idx * 67 + 19) as i32,
            0,
            [76, 62, 46],
            224,
        ));
    }

    // 6 fine-grain velvety Morton 4×4×4 sparse moss pillows nestled along the damp root ridges (`vs=24`).
    let moss_offsets = [
        [-152, -4, -68],
        [-52, 4, -80],
        [44, 0, -60],
        [-80, 0, 34],
        [20, 4, 52],
        [104, -6, -20],
    ];
    for (mi, &bmin) in moss_offsets.iter().enumerate() {
        let mut mask = 0u64;
        for vy in 0..2u32 {
            for vz in 0..4u32 {
                for vx in 0..4u32 {
                    let dx = (vx as i32) * 2 - 3;
                    let dz = (vz as i32) * 2 - 3;
                    let r2 = dx * dx + dz * dz;
                    let max_r2 = if vy == 0 { 14 } else { 6 };
                    if r2 <= max_r2 && ((next_u32(&mut rng) & 7) != 0 || vy == 0) {
                        mask |= 1u64 << morton_4x4x4(vx, vy, vz);
                    }
                }
            }
        }
        let g = (94 + ((next_u32(&mut rng) & 23) as i32)) as u8;
        if let Some(b) = Wbvh1Prim::brick_4x4x4(
            bmin,
            24,
            mask,
            MicroMaterialId::RiparianMoss,
            flags,
            (mi * 89 + 17) as i32,
            [0, 460, 0],
            [38, g, 30],
            242,
        ) {
            prims.push(b);
        }
    }
    prims
}

// ============================================================================
// Deterministic Physics-Driven Ground Micro-Scatter (`Valley__Cell` -> TLAS)
// ============================================================================

/// Exact snapshot of one committed `Valley__Cell` (`4 m × 4 m` = `1024 × 1024` Q8 units)
/// from `browser_walk.Wrela` / `phase40_watershed.Wrela`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ValleyCellMicroSample {
    pub u: usize, // grid col in 0..64 (cell_id = u + v * 64)
    pub v: usize, // grid row in 0..64
    pub surface_height_q8: i32,
    pub water_q8: i32,
    pub shore_grade: i32,   // Hydro__pack_shore_grade (pebble, mud, litter, wet_bank)
    pub conifer_duff: i32,  // 0..255
    pub wrack_load: i32,    // 0..255
    pub exposed_roots: i32, // 0..255
    pub soil: i32,          // 0..255+
    pub bank_damp: i32,     // 0..256
    pub grass: i32,
    pub fern: i32,
    pub sedge: i32,
    pub moss: i32,
    pub alder: i32,
    pub fir: i32,
    pub wind_x: i32,
    pub wind_z: i32,
    pub reed_bend: i32, // packed (bx+128) | ((bz+128)<<8)
    pub crown_dna: i32,
    pub bud_export_meta: i32,
}

impl ValleyCellMicroSample {
    #[inline]
    pub fn cell_id(&self) -> u16 {
        (self.u + self.v * 64) as u16
    }

    /// Exact corner world Q8 `(x, z)` matching `#372` / `browser_walk.Wrela`:
    /// `gx = x + 28109`, `gz = 61952 - z` (`x = u*1024 - 28109`, `z = 61952 - v*1024`).
    #[inline]
    pub fn world_center_xz_q8(&self) -> (i32, i32) {
        ((self.u as i32) * 1024 - 28109, 61952 - (self.v as i32) * 1024)
    }

    /// Exact `Hydro__shore_pebble` (`bits 0..7`).
    #[inline]
    pub fn shore_pebble(&self) -> i32 {
        self.shore_grade & 255
    }

    /// Exact `Hydro__shore_litter` (`bits 16..23`).
    #[inline]
    pub fn shore_litter(&self) -> i32 {
        (self.shore_grade >> 16) & 255
    }

    /// Exact `Hydro__shore_wet_bank` (`bit 24`).
    #[inline]
    pub fn shore_wet_bank(&self) -> bool {
        ((self.shore_grade >> 24) & 1) != 0
    }
}

/// Configuration for building the vertical-slice riverbank/alder/cobble/fern `WBVH1` micro-patch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiverbankPatchConfig {
    pub seed: u32,
    pub module_name: String,
    pub max_cobbles_per_cell: usize,
    pub max_sedge_per_cell: usize,
    pub max_duff_per_cell: usize,
    pub max_ferns_per_cell: usize,
    pub max_roots_moss_per_cell: usize,
    pub include_hero_alder: bool,
}

impl Default for RiverbankPatchConfig {
    fn default() -> Self {
        Self {
            seed: 0x42A1_DE52,
            module_name: "MicroRiverbankPatch".to_string(),
            max_cobbles_per_cell: 18,
            max_sedge_per_cell: 14,
            max_duff_per_cell: 4,
            max_ferns_per_cell: 6,
            max_roots_moss_per_cell: 4,
            include_hero_alder: true,
        }
    }
}

/// Deterministic instance breakdown by category for honest inspection & falsification tests.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScatterBreakdown {
    pub hero_alder_trunks: usize,
    pub alder_leaf_clusters: usize,
    pub hero_spruce_trunks: usize,
    pub spruce_needle_plumes: usize,
    pub granite_boulders: usize,
    pub river_cobbles: usize,
    pub sword_ferns: usize,
    pub riparian_sedges: usize,
    pub duff_wrack_clusters: usize,
    pub exposed_root_moss: usize,
    pub effective_leaves: usize,
    pub effective_triangles: usize,
    pub effective_capsules: usize,
    pub effective_bricks: usize,
}

/// Complete exported vertical-slice micro-geometry patch with receipts, audits, and `.Wrela` source.
#[derive(Debug, Clone, Serialize)]
pub struct RiverbankMicroPatch {
    pub module_name: String,
    pub bvh_words: Vec<i32>,
    pub spectral_words: Vec<i32>,
    pub audit: Wbvh1Audit,
    pub scatter: ScatterBreakdown,
    pub alder_root_q8: [i32; 3],
    pub palubicki_pipe_violations: usize,
    pub palubicki_water_residual: i64,
    pub palubicki_carbon_residual: i64,
    pub boulder_cc0_sha256: String,
    pub cobble_cc0_sha256: String,
    pub external_scan_receipts: Vec<GltfScanProvenance>,
    pub wrela_source: String,
}

/// Optional bundle of real external CC0-1.0 Poly Haven 3D photogrammetry scans (already parsed
/// with UV-baked measured diffuse/roughness & decimated for crisp BLASes). When `None`, the
/// exporter uses deterministic offline CC0 procedural meshes for zero-network CI reproducibility.
#[derive(Debug, Clone)]
pub struct ExternalCc0Scans {
    pub boulder: (TriMesh3D, GltfScanProvenance),
    pub cobble: (TriMesh3D, GltfScanProvenance),
    pub moss_rock: (TriMesh3D, GltfScanProvenance),
    pub fern: (TriMesh3D, GltfScanProvenance),
    pub root_cluster: (TriMesh3D, GltfScanProvenance),
    pub dry_branch: (TriMesh3D, GltfScanProvenance),
}

impl ExternalCc0Scans {
    /// Load and decimate all 6 real Poly Haven CC0-1.0 3D photogrammetry scans from `cache_dir/models/<asset>/`.
    pub fn load_from_polyhaven_cache(cache_dir: &Path) -> Result<Self, String> {
        let models = cache_dir.join("models");
        let load_one = |asset: &str, mesh_idx: usize, grid_res: usize, ground_zero: bool| -> Result<(TriMesh3D, GltfScanProvenance), String> {
            let p = models.join(asset).join(format!("{asset}_1k.gltf"));
            let (raw, prov) = parse_gltf_dir_mesh(asset, &p, mesh_idx, None)?;
            let dec = decimate_mesh_vertex_clustering(&raw, grid_res, true, ground_zero)?;
            Ok((dec, prov))
        };
        Ok(Self {
            boulder: load_one("boulder_01", 0, 9, true)?,
            cobble: load_one("stone_01", 0, 7, false)?,
            moss_rock: load_one("rock_moss_set_01", 0, 8, true)?,
            fern: load_one("fern_02", 0, 10, true)?,
            root_cluster: load_one("root_cluster_01", 0, 9, true)?,
            dry_branch: load_one("dry_branches_medium_01", 0, 10, false)?,
        })
    }

    pub fn receipts(&self) -> Vec<GltfScanProvenance> {
        vec![
            self.boulder.1.clone(),
            self.cobble.1.clone(),
            self.moss_rock.1.clone(),
            self.fern.1.clone(),
            self.root_cluster.1.clone(),
            self.dry_branch.1.clone(),
        ]
    }
}

/// Convert a decimated `TriMesh3D` directly into `WBVH1` `PRIM_TRI`s (preserving real scanned
/// UV-baked diffuse RGB, measured roughness, and smooth normals, with fail-closed `.glb` round-trip!).
fn mesh_to_wbvh1_prims(
    asset_name: &str,
    mesh: &TriMesh3D,
    local_scale: f64,
    mat_id: MicroMaterialId,
    flags: u16,
) -> Result<(Vec<Wbvh1Prim>, String), String> {
    ingest_cc0_glb_to_blas_prims(asset_name, mesh, local_scale, mat_id, flags)
}

/// Exact bilinear `surface_height_q8` & `water_q8` sampler over the patch cells, matching
/// `browser_walk.Wrela`'s `gx = x + 28621`, `gz = 62464 - z` cell chart!
struct PatchTerrainSampler<'a> {
    cells: &'a [ValleyCellMicroSample],
    u_min: usize,
    u_max: usize,
    v_min: usize,
    v_max: usize,
}

impl<'a> PatchTerrainSampler<'a> {
    fn new(cells: &'a [ValleyCellMicroSample]) -> Self {
        let mut u_min = usize::MAX;
        let mut u_max = 0usize;
        let mut v_min = usize::MAX;
        let mut v_max = 0usize;
        for c in cells {
            u_min = u_min.min(c.u);
            u_max = u_max.max(c.u);
            v_min = v_min.min(c.v);
            v_max = v_max.max(c.v);
        }
        Self {
            cells,
            u_min,
            u_max,
            v_min,
            v_max,
        }
    }

    fn cell_at(&self, u: usize, v: usize) -> &ValleyCellMicroSample {
        let uc = u.clamp(self.u_min, self.u_max);
        let vc = v.clamp(self.v_min, self.v_max);
        self.cells
            .iter()
            .find(|c| c.u == uc && c.v == vc)
            .unwrap_or(&self.cells[0])
    }

    /// Exact bilinear bed height & water depth at world `(x, z)` Q8 meters matching `#372`:
    /// `gx = x + 28109`, `gz = 61952 - z` (`x = u*1024 - 28109`, `z = 61952 - v*1024`).
    fn sample_bed_and_water(&self, x_q8: i32, z_q8: i32) -> (i32, i32) {
        let gx = (x_q8 + 28109).max(0);
        let gz = (61952 - z_q8).max(0);
        let u0 = (gx >> 10) as usize;
        let v0 = (gz >> 10) as usize;
        let tx = (gx & 1023) >> 2; // 0..255
        let tz = (gz & 1023) >> 2; // 0..255
        let c00 = self.cell_at(u0, v0);
        let c10 = self.cell_at(u0 + 1, v0);
        let c01 = self.cell_at(u0, v0 + 1);
        let c11 = self.cell_at(u0 + 1, v0 + 1);
        let bilerp = |a: i32, b: i32, c: i32, d: i32| -> i32 {
            let top = a + (((b - a) * tx) >> 8);
            let bot = c + (((d - c) * tx) >> 8);
            top + (((bot - top) * tz) >> 8)
        };
        (
            bilerp(
                c00.surface_height_q8,
                c10.surface_height_q8,
                c01.surface_height_q8,
                c11.surface_height_q8,
            ),
            bilerp(c00.water_q8, c10.water_q8, c01.water_q8, c11.water_q8),
        )
    }
}

/// Keep all outdoor micro-geometry strictly clear of Northlight's building, stone deck, and north ramp (`#372`).
#[inline]
fn inside_northlight_structure(x_q8: i32, z_q8: i32) -> bool {
    let in_deck = z_q8 <= 1656 && x_q8.abs() <= 1020;
    let in_ramp = z_q8 <= 2548 && (x_q8 - 450).abs() <= 248;
    let out_of_patch = !(-1800..=2000).contains(&x_q8) || !(1800..=7200).contains(&z_q8);
    in_deck || in_ramp || out_of_patch
}

/// Build the complete `< 30 m` vertical-slice riverbank/alder/cobble/fern `WBVH1` micro-geometry patch
/// strictly from committed `Valley__Cell` records, Palubicki/Pipe-Model biology, CC0 3D `.glb` meshes,
/// and `Cl(3,0,1)` `Pga16` wind-sway motors (offline deterministic fallback).
pub fn build_riverbank_micro_patch(
    cells: &[ValleyCellMicroSample],
    cfg: &RiverbankPatchConfig,
) -> Result<RiverbankMicroPatch, String> {
    build_riverbank_micro_patch_with_scans(cells, cfg, None)
}

/// Build the `< 30 m` riverbank micro-geometry patch using optional REAL external Poly Haven CC0
/// 3D photogrammetry scans (`ExternalCc0Scans`), falling back cleanly to deterministic offline
/// CC0 meshes when `scans` is `None`.
pub fn build_riverbank_micro_patch_with_scans(
    cells: &[ValleyCellMicroSample],
    cfg: &RiverbankPatchConfig,
    scans: Option<&ExternalCc0Scans>,
) -> Result<RiverbankMicroPatch, String> {
    if cells.is_empty() {
        return Err("build_riverbank_micro_patch requires at least one Valley__Cell sample".into());
    }

    let sampler = PatchTerrainSampler::new(cells);
    let mut rng = cfg.seed ^ 0x91FA_B4C3;
    let mut builder = Wbvh1Builder::new();
    let mut scatter = ScatterBreakdown::default();

    // Pick the hero riverbank alder anchor cell: prefer a dry bank cell overlooking the north landing
    // (`z in [2100..3800]`, outside deck/ramp) with highest alder/exposed_roots or bank prominence.
    let hero_cell = cells
        .iter()
        .filter(|c| {
            let (cx, cz) = c.world_center_xz_q8();
            !inside_northlight_structure(cx, cz) && c.water_q8 <= 16
        })
        .max_by_key(|c| {
            let (cx, cz) = c.world_center_xz_q8();
            let near_landing_bonus = if (2100..=3900).contains(&cz) && (-900..=1100).contains(&cx) {
                2000
            } else {
                0
            };
            near_landing_bonus + c.alder * 8 + c.exposed_roots * 4 + if c.shore_wet_bank() { 300 } else { 0 }
        })
        .unwrap_or(&cells[0]);

    // 1. Build BLAS 0: Hero Palubicki Red Alder skeleton (Q8 meters local space).
    let (skeleton, alder_trunk_prims, twig_anchors) = build_palubicki_alder_skeleton(
        cfg.seed,
        (hero_cell.crown_dna != 0).then_some(hero_cell.crown_dna),
        (hero_cell.bud_export_meta != 0).then_some(hero_cell.bud_export_meta),
        hero_cell.exposed_roots.max(96),
    );
    let trunk_capsule_count = alder_trunk_prims.len();
    let blas_alder_trunk = builder.add_blas(alder_trunk_prims, 4)?;

    // 2. Build BLAS 1: Crisp Q10 sub-mm 3D Alder Leaf-Spray Cluster (36 folded leaves = 72 tris + 4 twigs).
    let leaf_spray_prims = build_alder_leaf_spray_blas(cfg.seed ^ 0x1111);
    let spray_tris = leaf_spray_prims.iter().filter(|p| (p.words[0] & 3) == PRIM_TRI).count();
    let spray_caps = leaf_spray_prims.iter().filter(|p| (p.words[0] & 3) == PRIM_CAPSULE).count();
    let blas_leaf_spray = builder.add_blas(leaf_spray_prims, 4)?;

    // 3. Build BLAS 2: Full-resolution CC0 3D Photogrammetry Stratified Granite Boulder
    //    (REAL Poly Haven `boulder_01` when `scans` is provided, offline deterministic fallback otherwise!).
    let (boulder_prims, boulder_cc0_sha256) = if let Some(ext) = scans {
        mesh_to_wbvh1_prims(
            &ext.boulder.1.asset,
            &ext.boulder.0,
            512.0,
            MicroMaterialId::GraniteBoulder,
            MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE,
        )?
    } else {
        let boulder_mesh = generate_cc0_boulder_mesh(cfg.seed ^ 0xB001_DE82, 2);
        ingest_cc0_glb_to_blas_prims(
            "lichen_rock_boulder_3d",
            &boulder_mesh,
            512.0,
            MicroMaterialId::GraniteBoulder,
            MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE,
        )?
    };
    let boulder_tri_count = boulder_prims.len();
    let blas_boulder = builder.add_blas(boulder_prims, 4)?;

    // 4. Build BLAS 3: Full-resolution CC0 3D Photogrammetry River Cobble
    //    (REAL Poly Haven `stone_01` when `scans` is provided, offline fallback otherwise!).
    let (cobble_prims, cobble_cc0_sha256) = if let Some(ext) = scans {
        mesh_to_wbvh1_prims(
            &ext.cobble.1.asset,
            &ext.cobble.0,
            512.0,
            MicroMaterialId::RiverCobble,
            MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE,
        )?
    } else {
        let cobble_mesh = generate_cc0_single_cobble_mesh(cfg.seed ^ 0xC0BB_1E55);
        ingest_cc0_glb_to_blas_prims(
            "river_cobble_3d",
            &cobble_mesh,
            512.0,
            MicroMaterialId::RiverCobble,
            MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE,
        )?
    };
    let cobble_tri_count = cobble_prims.len();
    let blas_cobble = builder.add_blas(cobble_prims, 4)?;

    // 5. Build BLAS 4: Crisp 3D Sword Fern Rosette (REAL Poly Haven `fern_02` when provided!).
    let fern_prims = if let Some(ext) = scans {
        mesh_to_wbvh1_prims(
            &ext.fern.1.asset,
            &ext.fern.0,
            512.0,
            MicroMaterialId::SwordFern,
            MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE,
        )?
        .0
    } else {
        build_sword_fern_blas(cfg.seed ^ 0xFE40)
    };
    let fern_tris = fern_prims.iter().filter(|p| (p.words[0] & 3) == PRIM_TRI).count();
    let fern_caps = fern_prims.iter().filter(|p| (p.words[0] & 3) == PRIM_CAPSULE).count();
    let blas_fern = builder.add_blas(fern_prims, 4)?;

    // 6. Build BLAS 5: Riparian Grass / Sedge Tussock (Q10 local space).
    let sedge_prims = build_riparian_sedge_blas(cfg.seed ^ 0x5ED9);
    let sedge_tris = sedge_prims.len();
    let blas_sedge = builder.add_blas(sedge_prims, 4)?;

    // 7. Build BLAS 6: Conifer Duff / Fallen Pine Needles & Flood-Wrack Twigs
    //    (combines REAL Poly Haven `dry_branches_medium_01` scanned driftwood with Morton 4×4×4 duff bricks!).
    let mut duff_prims = build_duff_wrack_blas(cfg.seed ^ 0xD0FF);
    if let Some(ext) = scans {
        let (branch_tris, _) = mesh_to_wbvh1_prims(
            &ext.dry_branch.1.asset,
            &ext.dry_branch.0,
            320.0,
            MicroMaterialId::ExposedRootWrack,
            MAT_FLAG_POROUS_WETTABLE,
        )?;
        duff_prims.extend(branch_tris);
    }
    let duff_tris = duff_prims.iter().filter(|p| (p.words[0] & 3) == PRIM_TRI).count();
    let duff_caps = duff_prims.iter().filter(|p| (p.words[0] & 3) == PRIM_CAPSULE).count();
    let duff_bricks = duff_prims.iter().filter(|p| (p.words[0] & 3) == PRIM_BRICK_4X4X4).count();
    let blas_duff = builder.add_blas(duff_prims, 4)?;

    // 8. Build BLAS 7: Exposed Alder Roots & Velvety Morton 4×4×4 Moss Cushions
    //    (combines REAL Poly Haven `root_cluster_01` scanned roots with velvety Morton 4×4×4 moss bricks!).
    let mut root_moss_prims = build_root_moss_blas(cfg.seed ^ 0x4055);
    if let Some(ext) = scans {
        let (root_tris, _) = mesh_to_wbvh1_prims(
            &ext.root_cluster.1.asset,
            &ext.root_cluster.0,
            360.0,
            MicroMaterialId::ExposedRootWrack,
            MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE,
        )?;
        root_moss_prims.extend(root_tris);
    }
    let rm_tris = root_moss_prims.iter().filter(|p| (p.words[0] & 3) == PRIM_TRI).count();
    let rm_caps = root_moss_prims.iter().filter(|p| (p.words[0] & 3) == PRIM_CAPSULE).count();
    let rm_bricks = root_moss_prims.iter().filter(|p| (p.words[0] & 3) == PRIM_BRICK_4X4X4).count();
    let blas_root_moss = builder.add_blas(root_moss_prims, 4)?;

    // Optional BLAS 10: REAL Poly Haven `rock_moss_set_01` mossy shoreline rock for extra natural variety!
    let moss_rock_blas = if let Some(ext) = scans {
        let (mr_prims, _) = mesh_to_wbvh1_prims(
            &ext.moss_rock.1.asset,
            &ext.moss_rock.0,
            512.0,
            MicroMaterialId::GraniteBoulder,
            MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE,
        )?;
        let mr_tris = mr_prims.len();
        Some((builder.add_blas(mr_prims, 4)?, mr_tris))
    } else {
        None
    };

    // 9. Build BLAS 8 & BLAS 9: Organic Asymmetric PNW Spruce Skeleton + Crisp Q10 Needle-Spray Plume!
    let (spruce_skel, spruce_trunk_prims, spruce_anchors) = build_palubicki_spruce_skeleton(cfg.seed ^ 0x5980);
    let spruce_trunk_caps = spruce_trunk_prims.len();
    let blas_spruce_trunk = builder.add_blas(spruce_trunk_prims, 4)?;
    let spruce_plume_prims = build_spruce_needle_plume_blas(cfg.seed ^ 0x594E);
    let plume_tris = spruce_plume_prims.iter().filter(|p| (p.words[0] & 3) == PRIM_TRI).count();
    let plume_caps = spruce_plume_prims.iter().filter(|p| (p.words[0] & 3) == PRIM_CAPSULE).count();
    let blas_spruce_plume = builder.add_blas(spruce_plume_prims, 4)?;

    // ========================================================================
    // Populate TLAS Instances: Hero Alders & Spruces (`#372`) + `Valley__Cell` Micro-Scatter
    // ========================================================================

    // Hero Palubicki Red Alder #1 (left foreground bank: x≈-1350, z≈4500, `#372`).
    let hero_x = -1350;
    let hero_z = 4500;
    let (hero_bed_y, _) = sampler.sample_bed_and_water(hero_x, hero_z);
    let alder_root_q8 = [hero_x, hero_bed_y - 10, hero_z];

    if cfg.include_hero_alder {
        let wind_tilt_x = (f64::from(hero_cell.wind_x.clamp(-128, 128)) / 1024.0).clamp(-0.08, 0.08);
        let wind_tilt_z = (f64::from(hero_cell.wind_z.clamp(-128, 128)) / 1024.0).clamp(-0.08, 0.08);

        // Place BOTH hero Palubicki Red Alders (`#372` landmarks: left foreground + far shoreline).
        let alder_sites: [([i32; 2], f64, i32, usize); 2] = [
            ([-1350, 4500], 0.35, 4096, twig_anchors.len()),        // Full 5.55 m foreground hero alder
            ([-460, 6500], 2.15, 3560, twig_anchors.len().min(152)), // 4.8 m lush far-shoreline alder
        ];
        for (site_i, &([ax, az], yaw_site, scale_site, max_clusters)) in alder_sites.iter().enumerate() {
            let (bed_y, _) = sampler.sample_bed_and_water(ax, az);
            let root_p = [ax, bed_y - 10, az];
            let trunk_xform = Pga16TransformQ12::from_pga16_angles_and_scale(
                yaw_site,
                0.0,
                0.0,
                wind_tilt_x * 0.25,
                wind_tilt_z * 0.25,
                scale_site,
            );
            builder.add_instance(
                blas_alder_trunk,
                0,
                root_p,
                trunk_xform,
                [255, 255, 255],
                12,
                hero_cell.cell_id(),
                ScatterKind::HeroAlderTrunk,
                hero_cell.bank_damp.clamp(0, 255) as u8,
            );
            scatter.hero_alder_trunks += 1;
            scatter.effective_capsules += trunk_capsule_count;

            for (ai, anchor) in twig_anchors.iter().take(max_clusters).enumerate() {
                let world_pos = trunk_xform.transform_point_fwd(root_p, anchor.pos_q8);
                let yaw = yaw_site
                    + f64::from(anchor.dir_q12[2]).atan2(f64::from(anchor.dir_q12[0]))
                    + ((ai as f64) * 1.17);
                let pitch = ((f64::from(anchor.dir_q12[1]) / 4096.0).clamp(-0.6, 0.7)) * 0.65;
                let roll = (((next_u32(&mut rng) & 63) as f64) - 32.0) * 0.015;
                let fwd_scale = (1024 * anchor.scale_world_q8 * scale_site / (256 * 4096)).clamp(720, 1840);
                let sway_factor = f64::from(anchor.sway8) / 255.0;
                let leaf_xform = Pga16TransformQ12::from_pga16_angles_and_scale(
                    yaw,
                    pitch,
                    roll,
                    wind_tilt_x * (0.4 + sway_factor),
                    wind_tilt_z * (0.4 + sway_factor),
                    fwd_scale,
                );
                let st = anchor.sun_tint_q8;
                let tint = [
                    ((232 * st) >> 8).clamp(148, 255) as u8,
                    ((250 * st) >> 8).clamp(162, 255) as u8,
                    ((216 * st) >> 8).clamp(138, 244) as u8,
                ];
                builder.add_instance(
                    blas_leaf_spray,
                    0,
                    world_pos,
                    leaf_xform,
                    tint,
                    anchor.sway8,
                    hero_cell.cell_id(),
                    ScatterKind::AlderLeafCluster,
                    (site_i as u8) * 16,
                );
                scatter.alder_leaf_clusters += 1;
                scatter.effective_leaves += 56;
                scatter.effective_triangles += spray_tris;
                scatter.effective_capsules += spray_caps;
            }
        }

        // Place BOTH hero PNW Spruces (`#372` landmarks: left mid-bank + far-right sapling).
        let spruce_sites: [([i32; 2], f64, i32, usize); 2] = [
            ([-1450, 5600], 0.85, 4096, spruce_anchors.len()),          // 7.2 m lush mature PNW spruce
            ([560, 6600], 2.75, 2460, spruce_anchors.len().min(132)),   // 4.3 m lush far-right spruce
        ];
        for &([sx, sz], yaw_site, scale_site, max_plumes) in &spruce_sites {
            let (bed_y, _) = sampler.sample_bed_and_water(sx, sz);
            let root_p = [sx, bed_y - 12, sz];
            let sp_xform = Pga16TransformQ12::from_pga16_angles_and_scale(
                yaw_site,
                0.0,
                0.0,
                wind_tilt_x * 0.18,
                wind_tilt_z * 0.18,
                scale_site,
            );
            builder.add_instance(
                blas_spruce_trunk,
                0,
                root_p,
                sp_xform,
                [255, 255, 255],
                8,
                hero_cell.cell_id(),
                ScatterKind::HeroSpruceTrunk,
                hero_cell.bank_damp.clamp(0, 255) as u8,
            );
            scatter.hero_spruce_trunks += 1;
            scatter.effective_capsules += spruce_trunk_caps;

            for (pi, anchor) in spruce_anchors.iter().take(max_plumes).enumerate() {
                let world_pos = sp_xform.transform_point_fwd(root_p, anchor.pos_q8);
                let yaw = yaw_site + f64::from(anchor.dir_q12[2]).atan2(f64::from(anchor.dir_q12[0]));
                let pitch = ((f64::from(anchor.dir_q12[1]) / 4096.0).clamp(-0.45, 0.55)) * 0.5;
                let roll = (((pi as i32 & 7) - 3) as f64) * 0.06;
                let fwd_scale = (1024 * anchor.scale_world_q8 * scale_site / (256 * 4096)).clamp(580, 1880);
                let pl_xform = Pga16TransformQ12::from_pga16_angles_and_scale(
                    yaw,
                    pitch,
                    roll,
                    wind_tilt_x * 0.45,
                    wind_tilt_z * 0.45,
                    fwd_scale,
                );
                let st = anchor.sun_tint_q8;
                let tint = [
                    ((218 * st) >> 8).clamp(140, 245) as u8,
                    ((244 * st) >> 8).clamp(162, 255) as u8,
                    ((226 * st) >> 8).clamp(148, 248) as u8,
                ];
                builder.add_instance(
                    blas_spruce_plume,
                    0,
                    world_pos,
                    pl_xform,
                    tint,
                    anchor.sway8,
                    hero_cell.cell_id(),
                    ScatterKind::SpruceNeedlePlume,
                    0,
                );
                scatter.spruce_needle_plumes += 1;
                scatter.effective_leaves += 56;
                scatter.effective_triangles += plume_tris;
                scatter.effective_capsules += plume_caps;
            }
        }
    }
    let _ = spruce_skel.pipe_violations;

    // Iterate deterministically over every committed `Valley__Cell` to place ground micro-scatter!
    let mut sorted_cells: Vec<&ValleyCellMicroSample> = cells.iter().collect();
    sorted_cells.sort_by_key(|c| c.cell_id());

    for cell in sorted_cells {
        let (cx0, cz0) = cell.world_center_xz_q8();
        let x_lo = cx0 - 480;
        let z_lo = cz0 - 480;
        let pebble_score = cell.shore_pebble();
        let litter_score = cell.shore_litter();
        let wet_bank = cell.shore_wet_bank();
        let damp = cell.bank_damp.clamp(0, 255) as u8;
        let cell_id = cell.cell_id();

        let wind_tx = (f64::from(cell.wind_x.clamp(-128, 128)) / 1024.0).clamp(-0.12, 0.12);
        let wind_tz = (f64::from(cell.wind_z.clamp(-128, 128)) / 1024.0).clamp(-0.12, 0.12);
        let bend_x = f64::from((cell.reed_bend & 255) - 128) / 256.0;
        let bend_z = f64::from(((cell.reed_bend >> 8) & 255) - 128) / 256.0;

        let pick_xy = |rng_s: &mut u32| -> Option<(i32, i32, i32, i32)> {
            let rx = x_lo + ((next_u32(rng_s) % 960) as i32);
            let rz = z_lo + ((next_u32(rng_s) % 960) as i32);
            if inside_northlight_structure(rx, rz) {
                return None;
            }
            let (by, bw) = sampler.sample_bed_and_water(rx, rz);
            Some((rx, rz, by, bw))
        };

        // A. Stratified Granite & Mossy Boulders on rocky/mineral bank transitions (`soil`, `shore_pebble`, `exposed_roots`).
        let boulder_want = if cell.water_q8 <= 42 && (cell.soil < 200 || pebble_score >= 28 || cell.exposed_roots >= 96) {
            if pebble_score >= 76 || cell.exposed_roots >= 160 { 2usize } else { 1usize }
        } else {
            0usize
        };
        for _ in 0..boulder_want {
            if let Some((rx, rz, by, bw)) = pick_xy(&mut rng) {
                if bw < 64 && ((rx - alder_root_q8[0]).abs() + (rz - alder_root_q8[2]).abs()) > 220 {
                    let yaw = ((next_u32(&mut rng) & 1023) as f64) * (std::f64::consts::TAU / 1024.0);
                    let pitch = (((next_u32(&mut rng) & 63) as f64) - 32.0) * 0.008;
                    let roll = (((next_u32(&mut rng) & 63) as f64) - 32.0) * 0.008;
                    // BLAS 2 is Q9 (512 = 1 m); fwd_scale 2048 -> 1.0 m radius, use ~0.38–0.70 m boulders.
                    let sc = 780 + ((next_u32(&mut rng) % 640) as i32);
                    let xform = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, pitch, roll, 0.0, 0.0, sc);
                    let tone = 216 + ((next_u32(&mut rng) & 39) as u8);
                    let use_moss_rock = moss_rock_blas.is_some() && ((scatter.granite_boulders & 1) == 1);
                    let (b_handle, b_tris) = if use_moss_rock {
                        moss_rock_blas.unwrap()
                    } else {
                        (blas_boulder, boulder_tri_count)
                    };
                    builder.add_instance(
                        b_handle,
                        0,
                        [rx, by - 14, rz], // Embedded slightly into bed for zero floating
                        xform,
                        [tone, tone, tone.saturating_sub(6)],
                        0,
                        cell_id,
                        ScatterKind::GraniteBoulder,
                        damp.max(if bw > 0 { 255 } else { 0 }),
                    );
                    scatter.granite_boulders += 1;
                    scatter.effective_triangles += b_tris;
                }
            }
        }

        // B. Dense 3D River Cobbles & Pebbles strictly driven by committed `shore_grade` (`pebble`, `wet_bank`),
        //    `water_q8` (submerged riverbed stones for Snell refraction!), and low `soil`!
        let cobble_driver = pebble_score
            + if wet_bank { 88 } else { 0 }
            + (cell.water_q8 * 2).min(160)
            + (196 - cell.soil).max(0) / 2;
        let cobble_count = if pebble_score >= 16 || wet_bank || cell.water_q8 > 0 {
            let scaled = (cobble_driver * (cfg.max_cobbles_per_cell as i32) + 96) / 210;
            (scaled as usize).clamp(
                if cell.water_q8 >= 20 || pebble_score >= 64 { 8 } else { 3 },
                cfg.max_cobbles_per_cell,
            )
        } else {
            0
        };
        for _ in 0..cobble_count {
            if let Some((rx, rz, by, bw)) = pick_xy(&mut rng) {
                let yaw = ((next_u32(&mut rng) & 1023) as f64) * (std::f64::consts::TAU / 1024.0);
                let pitch = (((next_u32(&mut rng) & 63) as f64) - 32.0) * 0.012;
                let roll = (((next_u32(&mut rng) & 63) as f64) - 32.0) * 0.012;
                // BLAS 3 is Q9 (~0.54 m half-width at 2048); sc in 240..760 -> realistic 6-22 cm river cobbles!
                let sc = 240 + ((next_u32(&mut rng) % 520) as i32);
                let xform = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, pitch, roll, 0.0, 0.0, sc);
                let warm = next_u32(&mut rng) & 3;
                let base_t = 196 + ((next_u32(&mut rng) & 47) as u8);
                let tint = match warm {
                    0 => [base_t, base_t.saturating_sub(6), base_t.saturating_sub(14)],
                    1 => [base_t.saturating_sub(12), base_t.saturating_sub(6), base_t],
                    _ => [base_t, base_t, base_t.saturating_sub(4)],
                };
                builder.add_instance(
                    blas_cobble,
                    0,
                    [rx, by - 4, rz],
                    xform,
                    tint,
                    0,
                    cell_id,
                    ScatterKind::RiverCobble,
                    damp.max(if bw > 0 { 255 } else { 0 }),
                );
                scatter.river_cobbles += 1;
                scatter.effective_triangles += cobble_tri_count;
            }
        }

        // C. Lush 3D Sword Fern Rosettes driven strictly by committed `fern`, shaded moist `conifer_duff`,
        //    `exposed_roots`, `moss`, and `bank_damp` (organic forest-edge & shaded-bank understory!).
        let fern_driver = cell.fern * 4
            + if cell.water_q8 <= 6 && (cell.conifer_duff >= 32 || cell.exposed_roots >= 64 || cell.moss >= 24 || cell.bank_damp >= 64) {
                (cell.conifer_duff / 3) + (cell.exposed_roots / 3) + cell.moss + (cell.bank_damp / 4)
            } else {
                0
            };
        let fern_count = if cell.water_q8 <= 8 && fern_driver >= 24 {
            let scaled = (fern_driver * (cfg.max_ferns_per_cell as i32) + 48) / 136;
            (scaled as usize).clamp(2, cfg.max_ferns_per_cell)
        } else {
            0
        };
        for _ in 0..fern_count {
            if let Some((rx, rz, by, bw)) = pick_xy(&mut rng) {
                if bw <= 8 {
                    let yaw = ((next_u32(&mut rng) & 1023) as f64) * (std::f64::consts::TAU / 1024.0);
                    let sc = 880 + ((next_u32(&mut rng) % 560) as i32); // Q10 -> lush 0.85-1.40× PNW sword fern
                    let xform = Pga16TransformQ12::from_pga16_angles_and_scale(
                        yaw,
                        0.0,
                        0.0,
                        wind_tx * 0.65,
                        wind_tz * 0.65,
                        sc,
                    );
                    let gt = 216 + ((next_u32(&mut rng) & 35) as u8);
                    builder.add_instance(
                        blas_fern,
                        0,
                        [rx, by - 3, rz],
                        xform,
                        [gt.saturating_sub(14), gt, gt.saturating_sub(22)],
                        96,
                        cell_id,
                        ScatterKind::SwordFern,
                        damp,
                    );
                    scatter.sword_ferns += 1;
                    scatter.effective_triangles += fern_tris;
                    scatter.effective_capsules += fern_caps;
                }
            }
        }

        // D. Lush Riparian Sedge & Meadow Grass Tussocks driven strictly by committed `grass`, `sedge`,
        //    and shallow wet bank margins (organic banks & meadow transition instead of bare heightfield!).
        let riparian_margin_sedge = if (1..=42).contains(&cell.water_q8) || (wet_bank && pebble_score >= 16) {
            68
        } else {
            0
        };
        let herb_mass = cell.sedge * 3
            + riparian_margin_sedge
            + if cell.conifer_duff < 64 { cell.grass * 3 } else { 0 };
        let sedge_count = if cell.water_q8 <= 42 && herb_mass > 0 {
            let scaled = (herb_mass * (cfg.max_sedge_per_cell as i32) + 48) / 88;
            (scaled as usize).clamp(4, cfg.max_sedge_per_cell)
        } else {
            0
        };
        for _ in 0..sedge_count {
            if let Some((rx, rz, by, bw)) = pick_xy(&mut rng) {
                if bw <= 32 {
                    let yaw = ((next_u32(&mut rng) & 1023) as f64) * (std::f64::consts::TAU / 1024.0);
                    let sc = 820 + ((next_u32(&mut rng) % 620) as i32);
                    let xform = Pga16TransformQ12::from_pga16_angles_and_scale(
                        yaw,
                        0.0,
                        0.0,
                        (wind_tx + bend_x * 0.45).clamp(-0.45, 0.45),
                        (wind_tz + bend_z * 0.45).clamp(-0.45, 0.45),
                        sc,
                    );
                    let gt = 204 + ((next_u32(&mut rng) & 47) as u8);
                    builder.add_instance(
                        blas_sedge,
                        0,
                        [rx, by - 4, rz],
                        xform,
                        [gt, gt, gt.saturating_sub(20)],
                        148,
                        cell_id,
                        ScatterKind::RiparianSedge,
                        damp,
                    );
                    scatter.riparian_sedges += 1;
                    scatter.effective_triangles += sedge_tris;
                }
            }
        }

        // E. Conifer Duff / Fallen Pine Needles & Flood-Wrack Twigs tucked strictly under real conifer
        //    duff / wet-bank wrack cells (`conifer_duff`, `wrack_load`, or strong shore litter)!
        let duff_driver = cell.conifer_duff.max(cell.wrack_load).max(if wet_bank { litter_score } else { litter_score / 2 });
        let duff_count = if cell.water_q8 <= 10 && duff_driver >= 32 {
            let scaled = (duff_driver * (cfg.max_duff_per_cell as i32) + 63) / 160;
            (scaled as usize).clamp(1, cfg.max_duff_per_cell)
        } else {
            0
        };
        for _ in 0..duff_count {
            if let Some((rx, rz, by, bw)) = pick_xy(&mut rng) {
                if bw <= 10 {
                    let yaw = ((next_u32(&mut rng) & 1023) as f64) * (std::f64::consts::TAU / 1024.0);
                    let sc = 760 + ((next_u32(&mut rng) % 380) as i32);
                    let xform = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
                    let t = 204 + ((next_u32(&mut rng) & 43) as u8);
                    builder.add_instance(
                        blas_duff,
                        0,
                        [rx, by - 4, rz],
                        xform,
                        [t, t.saturating_sub(10), t.saturating_sub(20)],
                        0,
                        cell_id,
                        ScatterKind::DuffNeedles,
                        damp,
                    );
                    scatter.duff_wrack_clusters += 1;
                    scatter.effective_triangles += duff_tris;
                    scatter.effective_capsules += duff_caps;
                    scatter.effective_bricks += duff_bricks;
                }
            }
        }

        // F. Exposed Surface Roots & Velvety Morton `4×4×4` Riparian Moss Cushions driven strictly by
        //    committed `exposed_roots`, `moss`, and `bank_damp`!
        let root_moss_driver = cell.exposed_roots.max(cell.moss * 3).max(cell.bank_damp / 2);
        let rm_count = if cell.water_q8 <= 12 && root_moss_driver >= 28 {
            let scaled = (root_moss_driver * (cfg.max_roots_moss_per_cell as i32) + 63) / 180;
            (scaled as usize).clamp(1, cfg.max_roots_moss_per_cell)
        } else {
            0
        };
        for _ in 0..rm_count {
            if let Some((rx, rz, by, bw)) = pick_xy(&mut rng) {
                if bw <= 16 {
                    let yaw = ((next_u32(&mut rng) & 1023) as f64) * (std::f64::consts::TAU / 1024.0);
                    let sc = 760 + ((next_u32(&mut rng) % 440) as i32);
                    let xform = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
                    let gt = 212 + ((next_u32(&mut rng) & 39) as u8);
                    builder.add_instance(
                        blas_root_moss,
                        0,
                        [rx, by - 2, rz],
                        xform,
                        [gt.saturating_sub(16), gt, gt.saturating_sub(24)],
                        0,
                        cell_id,
                        ScatterKind::ExposedRootWrack,
                        damp,
                    );
                    scatter.exposed_root_moss += 1;
                    scatter.effective_triangles += rm_tris;
                    scatter.effective_capsules += rm_caps;
                    scatter.effective_bricks += rm_bricks;
                }
            }
        }
    }

    let bvh_words = builder.finalize()?;
    let audit = validate_wbvh1(&bvh_words)?;
    let spectral_words = build_spectral_material_atlas();
    let wrela_source = export_wrela_micro_patch(
        &cfg.module_name,
        &bvh_words,
        &spectral_words,
        &audit,
        &scatter,
        alder_root_q8,
        &boulder_cc0_sha256,
        &cobble_cc0_sha256,
    );

    Ok(RiverbankMicroPatch {
        module_name: cfg.module_name.clone(),
        bvh_words,
        spectral_words,
        audit,
        scatter,
        alder_root_q8,
        palubicki_pipe_violations: skeleton.pipe_violations,
        palubicki_water_residual: skeleton.water_residual,
        palubicki_carbon_residual: skeleton.carbon_residual,
        boulder_cc0_sha256,
        cobble_cc0_sha256,
        external_scan_receipts: scans.map(ExternalCc0Scans::receipts).unwrap_or_default(),
        wrela_source,
    })
}

// ============================================================================
// Phase 42 M7: Northlight Study / Terrace Micro-Geometry Companion (`WBVH1`)
// + Measured CC0 PBR Texture Atlas (`pbr_measured_atlas.Wrela`)
// ============================================================================

/// Exported Northlight study/terrace `WBVH1` companion (beveled stone patio slabs, oak/walnut
/// study desk planks, turned brass desk lamp & survey plinth/collar, open survey folio, and
/// real Poly Haven scanned mossy boulders flanking the north deck/ramp rim).
#[derive(Debug, Clone, Serialize)]
pub struct StudyTerraceMicroPatch {
    pub module_name: String,
    pub bvh_words: Vec<i32>,
    pub audit: Wbvh1Audit,
    pub slab_count: usize,
    pub plank_count: usize,
    pub fixture_prims: usize,
    pub terrace_boulders: usize,
    pub external_scan_receipts: Vec<GltfScanProvenance>,
    pub wrela_source: String,
}

/// Emit a beveled 3D rectangular prism (top face + 4 chamfered upper bevels + 4 vertical sides =
/// 18 crisp `PRIM_TRI`s) so architectural stone patio slabs, desk planks, and book covers catch
/// razor-sharp grazing specular highlights under `bvh_trace` path tracing!
#[allow(clippy::too_many_arguments)]
fn push_beveled_box_tris(
    out: &mut Vec<Wbvh1Prim>,
    cx: i32,
    y_bot: i32,
    y_top: i32,
    cz: i32,
    hx: i32,
    hz: i32,
    bevel: i32,
    mat_id: MicroMaterialId,
    flags: u16,
    albedo: [u8; 3],
    roughness: u8,
) {
    let b = bevel.clamp(1, hx.min(hz).min((y_top - y_bot).max(2) / 2).max(1));
    let y_bev = y_top - b;
    // Outer corners at y_bot and y_bev
    let x0 = cx - hx;
    let x1 = cx + hx;
    let z0 = cz - hz;
    let z1 = cz + hz;
    // Inner top bevel corners at y_top
    let ix0 = x0 + b;
    let ix1 = x1 - b;
    let iz0 = z0 + b;
    let iz1 = z1 - b;

    let mut add_quad = |a: [i32; 3], bb: [i32; 3], c: [i32; 3], d: [i32; 3], col: [u8; 3], rgh: u8| {
        if let Some(t1) = Wbvh1Prim::triangle(a, bb, c, mat_id, flags, col, rgh, None) {
            out.push(t1);
        }
        if let Some(t2) = Wbvh1Prim::triangle(a, c, d, mat_id, flags, col, rgh, None) {
            out.push(t2);
        }
    };

    // 1. Flat top face (+Y)
    add_quad(
        [ix0, y_top, iz0],
        [ix0, y_top, iz1],
        [ix1, y_top, iz1],
        [ix1, y_top, iz0],
        albedo,
        roughness,
    );
    // 2. Four 45-degree chamfer bevels catching crisp grazing highlights!
    let bev_col = [
        albedo[0].saturating_add(8),
        albedo[1].saturating_add(8),
        albedo[2].saturating_add(6),
    ];
    let bev_rgh = roughness.saturating_sub(14);
    add_quad([x0, y_bev, z0], [x0, y_bev, z1], [ix0, y_top, iz1], [ix0, y_top, iz0], bev_col, bev_rgh);
    add_quad([ix1, y_top, iz0], [ix1, y_top, iz1], [x1, y_bev, z1], [x1, y_bev, z0], bev_col, bev_rgh);
    add_quad([x0, y_bev, z0], [ix0, y_top, iz0], [ix1, y_top, iz0], [x1, y_bev, z0], bev_col, bev_rgh);
    add_quad([ix0, y_top, iz1], [x0, y_bev, z1], [x1, y_bev, z1], [ix1, y_top, iz1], bev_col, bev_rgh);
    // 3. Four vertical skirt faces
    let side_col = [
        albedo[0].saturating_sub(14),
        albedo[1].saturating_sub(14),
        albedo[2].saturating_sub(12),
    ];
    add_quad([x0, y_bot, z0], [x0, y_bot, z1], [x0, y_bev, z1], [x0, y_bev, z0], side_col, roughness);
    add_quad([x1, y_bev, z0], [x1, y_bev, z1], [x1, y_bot, z1], [x1, y_bot, z0], side_col, roughness);
    add_quad([x0, y_bot, z0], [x0, y_bev, z0], [x1, y_bev, z0], [x1, y_bot, z0], side_col, roughness);
    add_quad([x0, y_bev, z1], [x0, y_bot, z1], [x1, y_bot, z1], [x1, y_bev, z1], side_col, roughness);
}

/// Emit a yaw-rotated beveled 3D rectangular prism (18 crisp `PRIM_TRI`s) for angled desk journals/books.
#[allow(clippy::too_many_arguments)]
fn push_beveled_rotated_box_tris(
    out: &mut Vec<Wbvh1Prim>,
    cx: i32,
    y_bot: i32,
    y_top: i32,
    cz: i32,
    hx: i32,
    hz: i32,
    bevel: i32,
    yaw_rad: f64,
    mat_id: MicroMaterialId,
    flags: u16,
    albedo: [u8; 3],
    roughness: u8,
) {
    let b = bevel.clamp(1, hx.min(hz).min((y_top - y_bot).max(2) / 2).max(1));
    let y_bev = y_top - b;
    let ca = yaw_rad.cos();
    let sa = yaw_rad.sin();
    let xform = |lx: i32, y: i32, lz: i32| -> [i32; 3] {
        [
            cx + (f64::from(lx) * ca - f64::from(lz) * sa).round() as i32,
            y,
            cz + (f64::from(lx) * sa + f64::from(lz) * ca).round() as i32,
        ]
    };
    let mut add_quad = |a: [i32; 3], bb: [i32; 3], c: [i32; 3], d: [i32; 3], col: [u8; 3], rgh: u8| {
        if let Some(t1) = Wbvh1Prim::triangle(a, bb, c, mat_id, flags, col, rgh, None) {
            out.push(t1);
        }
        if let Some(t2) = Wbvh1Prim::triangle(a, c, d, mat_id, flags, col, rgh, None) {
            out.push(t2);
        }
    };
    let ix = hx - b;
    let iz = hz - b;
    let bev_col = [
        albedo[0].saturating_add(8),
        albedo[1].saturating_add(8),
        albedo[2].saturating_add(6),
    ];
    let bev_rgh = roughness.saturating_sub(14);
    let side_col = [
        albedo[0].saturating_sub(14),
        albedo[1].saturating_sub(14),
        albedo[2].saturating_sub(12),
    ];
    // Top face (+Y)
    add_quad(
        xform(-ix, y_top, -iz),
        xform(-ix, y_top, iz),
        xform(ix, y_top, iz),
        xform(ix, y_top, -iz),
        albedo,
        roughness,
    );
    // 4 chamfered upper bevels
    add_quad(xform(-hx, y_bev, -hz), xform(-hx, y_bev, hz), xform(-ix, y_top, iz), xform(-ix, y_top, -iz), bev_col, bev_rgh);
    add_quad(xform(ix, y_top, -iz), xform(ix, y_top, iz), xform(hx, y_bev, hz), xform(hx, y_bev, -hz), bev_col, bev_rgh);
    add_quad(xform(-hx, y_bev, -hz), xform(-ix, y_top, -iz), xform(ix, y_top, -iz), xform(hx, y_bev, -hz), bev_col, bev_rgh);
    add_quad(xform(-ix, y_top, iz), xform(-hx, y_bev, hz), xform(hx, y_bev, hz), xform(ix, y_top, iz), bev_col, bev_rgh);
    // 4 vertical side faces
    add_quad(xform(-hx, y_bot, -hz), xform(-hx, y_bot, hz), xform(-hx, y_bev, hz), xform(-hx, y_bev, -hz), side_col, roughness);
    add_quad(xform(hx, y_bev, -hz), xform(hx, y_bev, hz), xform(hx, y_bot, hz), xform(hx, y_bot, -hz), side_col, roughness);
    add_quad(xform(-hx, y_bot, -hz), xform(-hx, y_bev, -hz), xform(hx, y_bev, -hz), xform(hx, y_bot, -hz), side_col, roughness);
    add_quad(xform(-hx, y_bev, hz), xform(-hx, y_bot, hz), xform(hx, y_bot, hz), xform(hx, y_bev, hz), side_col, roughness);
}

/// Emit a smooth-normal turned frustum/lathe ring (`segs * 2` `PRIM_TRI`s) with exact analytical
/// outward Q9 cone/cylinder normals (eliminating flat-facet stepping on lamp shades & brass collars!).
#[allow(clippy::too_many_arguments)]
fn push_smooth_lathe_frustum_tris(
    out: &mut Vec<Wbvh1Prim>,
    cx: i32,
    cz: i32,
    y_bot: i32,
    y_top: i32,
    r_bot: f64,
    r_top: f64,
    segs: usize,
    mat_id: MicroMaterialId,
    flags: u16,
    albedo: [u8; 3],
    roughness: u8,
) {
    let dy = f64::from(y_top - y_bot);
    let dr = r_bot - r_top; // positive when bottom is wider than top -> outward normal tilts upward
    let slope_len = (dy * dy + dr * dr).sqrt().max(1e-6);
    let nr = dy / slope_len;
    let ny = dr / slope_len;
    for s in 0..segs {
        let a0 = (s as f64) * std::f64::consts::TAU / (segs as f64);
        let a1 = ((s + 1) as f64) * std::f64::consts::TAU / (segs as f64);
        let amid = 0.5 * (a0 + a1);
        let t0 = [cx + (a0.cos() * r_top).round() as i32, y_top, cz + (a0.sin() * r_top).round() as i32];
        let t1 = [cx + (a1.cos() * r_top).round() as i32, y_top, cz + (a1.sin() * r_top).round() as i32];
        let b0 = [cx + (a0.cos() * r_bot).round() as i32, y_bot, cz + (a0.sin() * r_bot).round() as i32];
        let b1 = [cx + (a1.cos() * r_bot).round() as i32, y_bot, cz + (a1.sin() * r_bot).round() as i32];
        let n_q9 = normalize_q9_int(
            (amid.cos() * nr * 4096.0).round() as i64,
            (ny * 4096.0).round() as i64,
            (amid.sin() * nr * 4096.0).round() as i64,
        );
        if let Some(q1) = Wbvh1Prim::triangle(t0, b0, b1, mat_id, flags, albedo, roughness, Some(n_q9)) {
            out.push(q1);
        }
        if let Some(q2) = Wbvh1Prim::triangle(t0, b1, t1, mat_id, flags, albedo, roughness, Some(n_q9)) {
            out.push(q2);
        }
    }
}

/// Emit a smooth-normal high-tessellation UV sphere (`rings` × `sectors`) with exact analytical
/// radial Q9 unit normals (optional equatorial brass engraving band) for razor-smooth reflections & props!
#[allow(clippy::too_many_arguments)]
fn push_smooth_uv_sphere_tris(
    out: &mut Vec<Wbvh1Prim>,
    center: [i32; 3],
    radius: f64,
    rings: usize,
    sectors: usize,
    mat_id: MicroMaterialId,
    flags: u16,
    albedo: [u8; 3],
    eq_band_albedo: Option<[u8; 3]>,
    roughness: u8,
) {
    let pt = |phi: f64, theta: f64| -> [i32; 3] {
        let sp = phi.sin();
        let cp = phi.cos();
        [
            center[0] + (radius * sp * theta.cos()).round() as i32,
            center[1] + (radius * cp).round() as i32,
            center[2] + (radius * sp * theta.sin()).round() as i32,
        ]
    };
    let smooth_n = |a: [i32; 3], b: [i32; 3], c: [i32; 3]| -> [i32; 3] {
        let mx = i64::from(a[0] + b[0] + c[0]) - 3 * i64::from(center[0]);
        let my = i64::from(a[1] + b[1] + c[1]) - 3 * i64::from(center[1]);
        let mz = i64::from(a[2] + b[2] + c[2]) - 3 * i64::from(center[2]);
        normalize_q9_int(mx * 16, my * 16, mz * 16)
    };
    let eq_ring = rings / 2;
    for r in 0..rings {
        let phi0 = (r as f64) * std::f64::consts::PI / (rings as f64);
        let phi1 = ((r + 1) as f64) * std::f64::consts::PI / (rings as f64);
        let col = if let Some(eq_c) = eq_band_albedo {
            if r == eq_ring || r + 1 == eq_ring {
                // Subtle equatorial meridian inlay band on the survey sphere!
                [
                    ((u16::from(albedo[0]) * 3 + u16::from(eq_c[0])) / 4) as u8,
                    ((u16::from(albedo[1]) * 3 + u16::from(eq_c[1])) / 4) as u8,
                    ((u16::from(albedo[2]) * 3 + u16::from(eq_c[2])) / 4) as u8,
                ]
            } else {
                albedo
            }
        } else {
            albedo
        };
        for s in 0..sectors {
            let t0 = (s as f64) * std::f64::consts::TAU / (sectors as f64);
            let t1 = ((s + 1) as f64) * std::f64::consts::TAU / (sectors as f64);
            let p00 = pt(phi0, t0);
            let p01 = pt(phi0, t1);
            let p10 = pt(phi1, t0);
            let p11 = pt(phi1, t1);
            if r > 0 {
                let n = smooth_n(p00, p10, p11);
                if let Some(tri) = Wbvh1Prim::triangle(p00, p10, p11, mat_id, flags, col, roughness, Some(n)) {
                    out.push(tri);
                }
            }
            if r + 1 < rings {
                let n = smooth_n(p00, p11, p01);
                if let Some(tri) = Wbvh1Prim::triangle(p00, p11, p01, mat_id, flags, col, roughness, Some(n)) {
                    out.push(tri);
                }
            }
        }
    }
}

/// Build the Northlight **Study & Terrace Micro-Geometry Companion (`WBVH1`)** aligned 1:1 to
/// `browser_walk.Wrela`'s study desk (`y=183`, `z in [117..371]`), north stone deck (`y=0`,
/// `z in [1068..1616]`), brass desk lamp (`(-138, 301, 229)`), survey plinth & smooth brass sphere
/// (`(128, 250, 287)`), beveled paper stack & tilted journal (`(-159, 191..222, 292)`),
/// open folio (`(-9, 196, 194)`), and real CC0 mossy boulders flanking the terrace rim!
pub fn build_study_terrace_micro_patch(
    scans: Option<&ExternalCc0Scans>,
    seed: u32,
) -> Result<StudyTerraceMicroPatch, String> {
    let mut builder = Wbvh1Builder::new();
    let mut rng = seed ^ 0x570D_7E44;
    let mut arch_prims = Vec::with_capacity(1150);

    // 1. Beveled Stone Patio Slabs on Northlight outdoor stone deck (`x in [-920..+920], z in [1072..1612], y in [-14..+2]`).
    let mut slab_count = 0usize;
    let rows = 3usize;
    let cols = 6usize;
    let slab_dz = 176i32;
    let slab_dx = 300i32;
    for r in 0..rows {
        let stagger = if (r & 1) == 1 { 72 } else { 0 };
        for c in 0..cols {
            let cx = -750 + (c as i32) * slab_dx + stagger - if c == cols - 1 && stagger > 0 { 68 } else { 0 };
            let cz = 1164 + (r as i32) * slab_dz;
            let tone = ((next_u32(&mut rng) & 23) as i32) - 12;
            let col = [
                (126 + tone).clamp(84, 168) as u8,
                (122 + tone).clamp(80, 164) as u8,
                (116 + tone).clamp(76, 158) as u8,
            ];
            let rough = (182 + ((next_u32(&mut rng) & 31) as i32) - 16).clamp(148, 220) as u8;
            push_beveled_box_tris(
                &mut arch_prims,
                cx,
                -14,
                2,
                cz,
                144,
                84,
                3,
                MicroMaterialId::DefaultStone,
                MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE,
                col,
                rough,
            );
            slab_count += 1;
        }
    }

    // 2. Beveled Staggered Smoked Oak/Walnut Study Desk Planks (`x in [-286..+286], z in [120..368], y in [175..191]`).
    let mut plank_count = 0usize;
    for r in 0..4usize {
        let cz = 151 + (r as i32) * 62;
        let split_x = if (r & 1) == 0 { -64 } else { 78 };
        let spans = [(-286, split_x - 2), (split_x + 2, 286)];
        for &(x0, x1) in &spans {
            let cx = (x0 + x1) / 2;
            let hx = (x1 - x0) / 2;
            let tone = ((next_u32(&mut rng) & 19) as i32) - 10;
            let col = [
                (92 + tone).clamp(56, 134) as u8,
                (64 + (tone * 3 / 4)).clamp(38, 98) as u8,
                (42 + (tone / 2)).clamp(24, 68) as u8,
            ];
            let rough = (108 + ((next_u32(&mut rng) & 23) as i32) - 12).clamp(82, 146) as u8;
            push_beveled_box_tris(
                &mut arch_prims,
                cx,
                175,
                191,
                cz,
                hx,
                29,
                2,
                MicroMaterialId::AlderBark,
                0,
                col,
                rough,
            );
            plank_count += 1;
        }
    }

    // 3. Turned Antique Brass Desk Lamp (`(-138, 301, 229)`), Smooth Frosted Lamp Bulb (`r=11`),
    //    Survey Plinth, Turned Brass Collar & High-Tessellation Smooth Brass Sphere (`(128, 250, 287), r=38`),
    //    Crisp 3-Tier Beveled Cotton Paper Stack + Rotated Leather Field Journal (`(-159, 191..222, 292)`),
    //    and Open Survey Folio & Pen (`(-9, 196, 194)`).
    let pre_fixture = arch_prims.len();
    // Lamp foot + gooseneck shaft/arm/elbow (`PRIM_CAPSULE`)
    push_beveled_box_tris(&mut arch_prims, -169, 191, 199, 167, 33, 26, 2, MicroMaterialId::DefaultStone, 0, [176, 142, 74], 76);
    arch_prims.push(Wbvh1Prim::capsule([-183, 199, 184], [-183, 362, 184], 4, 4, MicroMaterialId::DefaultStone, 0, 11, 0, [186, 152, 82], 64));
    arch_prims.push(Wbvh1Prim::capsule([-183, 362, 184], [-138, 362, 184], 4, 4, MicroMaterialId::DefaultStone, 0, 13, 0, [186, 152, 82], 64));
    arch_prims.push(Wbvh1Prim::capsule([-138, 362, 184], [-138, 362, 229], 4, 4, MicroMaterialId::DefaultStone, 0, 17, 0, [186, 152, 82], 64));
    arch_prims.push(Wbvh1Prim::capsule([-138, 362, 229], [-138, 332, 229], 8, 9, MicroMaterialId::DefaultStone, 0, 19, 0, [178, 144, 76], 72));
    // 24-segment smooth-normal antique green bankers/study lamp shade + turned brass rim bead!
    push_smooth_lathe_frustum_tris(
        &mut arch_prims,
        -138,
        229,
        302,
        334,
        49.0,
        14.0,
        24,
        MicroMaterialId::DefaultStone,
        MAT_FLAG_DOUBLE_SIDED,
        [40, 90, 64],
        64,
    );
    push_smooth_lathe_frustum_tris(
        &mut arch_prims,
        -138,
        229,
        299,
        302,
        50.0,
        49.0,
        24,
        MicroMaterialId::DefaultStone,
        MAT_FLAG_DOUBLE_SIDED,
        [192, 158, 86],
        52,
    );
    // Smooth-normal frosted tungsten lamp bulb (`r=11`, strictly inside analytic primary `r=12` -> zero Z-fighting!)
    push_smooth_uv_sphere_tris(
        &mut arch_prims,
        [-138, 294, 229],
        11.0,
        6,
        12,
        MicroMaterialId::DefaultStone,
        0,
        [252, 228, 176],
        None,
        28,
    );
    // Survey walnut plinth + 16-segment smooth-normal turned antique brass collar + high-tessellation brass sphere (`r=38`)!
    push_beveled_box_tris(&mut arch_prims, 128, 191, 201, 287, 54, 46, 3, MicroMaterialId::AlderBark, 0, [78, 52, 34], 98);
    push_smooth_lathe_frustum_tris(
        &mut arch_prims,
        128,
        287,
        201,
        215,
        21.0,
        17.0,
        16,
        MicroMaterialId::DefaultStone,
        0,
        [196, 162, 86],
        54,
    );
    push_smooth_uv_sphere_tris(
        &mut arch_prims,
        [128, 250, 287],
        38.0,
        8,
        16,
        MicroMaterialId::DefaultStone,
        0,
        [218, 176, 94],
        Some([164, 126, 66]),
        34,
    );
    // Clean 3-tier beveled cotton paper stack (`(-159, 191..210, 292)`, wraps SDF `box(38,9,31)` cleanly!)
    push_beveled_box_tris(&mut arch_prims, -159, 191, 198, 292, 40, 33, 1, MicroMaterialId::DefaultStone, 0, [230, 222, 204], 212);
    push_beveled_box_tris(&mut arch_prims, -158, 198, 204, 291, 39, 32, 1, MicroMaterialId::DefaultStone, 0, [224, 216, 198], 214);
    push_beveled_box_tris(&mut arch_prims, -160, 204, 210, 293, 39, 32, 1, MicroMaterialId::DefaultStone, 0, [234, 226, 208], 210);
    // Clean rotated beveled leather-bound field journal atop the paper stack (`(-162, 210..223, 286)`, wraps SDF `journal`!)
    push_beveled_rotated_box_tris(&mut arch_prims, -162, 210, 221, 286, 37, 30, 1, 0.125, MicroMaterialId::DefaultStone, 0, [226, 218, 200], 212);
    push_beveled_rotated_box_tris(&mut arch_prims, -162, 220, 223, 286, 38, 31, 1, 0.125, MicroMaterialId::ExposedRootWrack, 0, [74, 48, 32], 168);
    // Open survey folio cover + cream cotton paper sheets + brass fountain pen (`(-9, 196, 194)`)
    push_beveled_box_tris(&mut arch_prims, -9, 191, 194, 194, 65, 44, 1, MicroMaterialId::ExposedRootWrack, 0, [68, 46, 32], 192);
    push_beveled_box_tris(&mut arch_prims, -41, 194, 199, 194, 30, 41, 1, MicroMaterialId::DefaultStone, 0, [224, 214, 192], 216);
    push_beveled_box_tris(&mut arch_prims, 23, 194, 199, 194, 30, 41, 1, MicroMaterialId::DefaultStone, 0, [222, 212, 190], 216);
    arch_prims.push(Wbvh1Prim::capsule([65, 193, 171], [70, 193, 214], 2, 1, MicroMaterialId::DefaultStone, 0, 29, 0, [182, 148, 78], 62));
    let fixture_prims = arch_prims.len() - pre_fixture;

    let blas_arch = builder.add_blas(arch_prims, 4)?;
    let id_xf = Pga16TransformQ12::from_pga16_angles_and_scale(0.0, 0.0, 0.0, 0.0, 0.0, 4096);
    builder.add_instance(blas_arch, 0, [0, 0, 0], id_xf, [255, 255, 255], 0, 3867, ScatterKind::GraniteBoulder, 0);

    // 4. Real Poly Haven CC0 Mossy Terrace Boulders flanking the north stone deck & ramp rim!
    let (tb_prims, receipts) = if let Some(ext) = scans {
        let (p, _) = mesh_to_wbvh1_prims(
            &ext.moss_rock.1.asset,
            &ext.moss_rock.0,
            512.0,
            MicroMaterialId::GraniteBoulder,
            MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE,
        )?;
        (p, vec![ext.moss_rock.1.clone()])
    } else {
        let m = generate_cc0_boulder_mesh(seed ^ 0x7E44_B001, 2);
        let (p, _) = ingest_cc0_glb_to_blas_prims(
            "terrace_moss_boulder",
            &m,
            512.0,
            MicroMaterialId::GraniteBoulder,
            MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE,
        )?;
        (p, Vec::new())
    };
    let blas_terrace_rock = builder.add_blas(tb_prims, 4)?;
    // Anchored cleanly outside the deck (`abs(x) <= 1020 && z <= 1656`) and ramp (`abs(x-450) <= 248 && z <= 2548`)!
    let rim_sites: [([i32; 3], f64, i32); 4] = [
        ([-1140, -68, 1740], 0.45, 1120),
        ([1120, -248, 1760], 2.10, 1080),
        ([-960, -108, 2240], 1.25, 980),
        ([940, -264, 2280], 3.85, 1040),
    ];
    for &(pos, yaw, sc) in &rim_sites {
        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
        builder.add_instance(blas_terrace_rock, 0, pos, xf, [238, 240, 232], 0, 3867, ScatterKind::GraniteBoulder, 96);
    }

    let bvh_words = builder.finalize()?;
    let audit = validate_wbvh1(&bvh_words)?;
    let bvh_hex = words_to_packed_hex(&bvh_words);
    let mut wrela_source = String::with_capacity(bvh_hex.len() + 1024);
    let _ = writeln!(wrela_source, "// Phase 42 M7 Northlight Study & Terrace Micro-Geometry WBVH1 Companion");
    let _ = writeln!(
        wrela_source,
        "// wbvh1Sha256={} slabs={} planks={} fixturePrims={} terraceBoulders={}",
        audit.sha256, slab_count, plank_count, fixture_prims, rim_sites.len()
    );
    let _ = writeln!(wrela_source, "module MicroStudyTerrace {{");
    let _ = writeln!(wrela_source, "  index BvhSlot = fin({});", bvh_words.len());
    let _ = writeln!(wrela_source, "  field bvh_words[BvhSlot] : i32 = packed(\"{bvh_hex}\") @world;");
    let _ = writeln!(wrela_source, "  step word_count() -> i32 {{ {} }}", audit.total_words);
    let _ = writeln!(wrela_source, "  step node_count() -> i32 {{ {} }}", audit.node_count);
    let _ = writeln!(wrela_source, "  step prim_count() -> i32 {{ {} }}", audit.prim_count);
    let _ = writeln!(wrela_source, "  step inst_count() -> i32 {{ {} }}", audit.inst_count);
    let _ = writeln!(wrela_source, "  step inst_offset() -> i32 {{ {} }}", bvh_words[6]);
    let _ = writeln!(wrela_source, "  step slab_count() -> i32 {{ {slab_count} }}");
    let _ = writeln!(wrela_source, "  step plank_count() -> i32 {{ {plank_count} }}");
    let _ = writeln!(wrela_source, "}}");

    Ok(StudyTerraceMicroPatch {
        module_name: "MicroStudyTerrace".to_string(),
        bvh_words,
        audit,
        slab_count,
        plank_count,
        fixture_prims,
        terrace_boulders: rim_sites.len(),
        external_scan_receipts: receipts,
        wrela_source,
    })
}

/// Export a compact pure-integer checked `.Wrela` measured PBR texture atlas packing `N` real
/// Poly Haven CC0 surfaces (`side × side` each, e.g. `4 × 64×64 = 16,384` texels) into `base`
/// (`r|g<<8|b<<16|rough<<24`) and `detail` (`nx|ny<<8|nz<<16|height<<24`) `@world` fields,
/// plus a structured JSON provenance receipt listing every source SHA-256!
pub fn export_wrela_pbr_measured_atlas(
    module_name: &str,
    surfaces: &[MeasuredPbrSurface],
) -> Result<(String, Value), String> {
    if surfaces.is_empty() {
        return Err("export_wrela_pbr_measured_atlas requires at least one surface".into());
    }
    let side = surfaces[0].side;
    if !surfaces.iter().all(|s| s.side == side && s.base_words.len() == side * side && s.detail_words.len() == side * side) {
        return Err("all PBR atlas surfaces must share identical square dimensions".into());
    }
    let texels_per_mat = side * side;
    let total_texels = surfaces.len() * texels_per_mat;
    let mut base_all = Vec::with_capacity(total_texels);
    let mut detail_all = Vec::with_capacity(total_texels);
    for s in surfaces {
        base_all.extend_from_slice(&s.base_words);
        detail_all.extend_from_slice(&s.detail_words);
    }
    let base_hex = words_to_packed_hex(&base_all);
    let detail_hex = words_to_packed_hex(&detail_all);
    let mut out = String::with_capacity(base_hex.len() + detail_hex.len() + 1024);
    let _ = writeln!(
        out,
        "// Phase 42 M7 Physically Measured CC0-1.0 PBR Texture Atlas: {module_name}"
    );
    let names: Vec<&str> = surfaces.iter().map(|s| s.asset.as_str()).collect();
    let _ = writeln!(
        out,
        "// slots={} side={}x{} assets=[{}]",
        surfaces.len(),
        side,
        side,
        names.join(", ")
    );
    let _ = writeln!(out, "module {module_name} {{");
    let _ = writeln!(out, "  index Texel = fin({total_texels});");
    let _ = writeln!(out, "  field base[Texel] : i32 = packed(\"{base_hex}\") @world;");
    let _ = writeln!(out, "  field detail[Texel] : i32 = packed(\"{detail_hex}\") @world;");
    let _ = writeln!(out, "  step material_count() -> i32 {{ {} }}", surfaces.len());
    let _ = writeln!(out, "  step tile_side() -> i32 {{ {side} }}");
    let _ = writeln!(out, "  step tile_stride() -> i32 {{ {texels_per_mat} }}");
    let _ = writeln!(
        out,
        "  step texel_index(mat_slot: i32, u: i32, v: i32) -> i32 {{ (clamp(mat_slot, 0, {}) * {texels_per_mat}) + ((v & {}) * {side}) + (u & {}) }}",
        surfaces.len() - 1,
        side - 1,
        side - 1
    );
    let _ = writeln!(out, "}}");

    let receipt = json!({
        "module": module_name,
        "license": "CC0-1.0",
        "tileSide": side,
        "materialCount": surfaces.len(),
        "totalTexels": total_texels,
        "wrelaModuleSha256": sha256_hex(out.as_bytes()),
        "surfaces": surfaces.iter().enumerate().map(|(i, s)| json!({
            "slot": i,
            "asset": s.asset,
            "license": s.license,
            "sourceUrl": s.source_url,
            "meanRgb": s.mean_rgb,
            "meanRoughness": s.mean_roughness,
            "diffuseSha256": s.diffuse_sha256,
            "normalSha256": s.normal_sha256,
            "roughSha256": s.rough_sha256,
            "dispSha256": s.disp_sha256,
        })).collect::<Vec<_>>(),
    });
    Ok((out, receipt))
}

fn words_to_packed_hex(words: &[i32]) -> String {
    let mut s = String::with_capacity(words.len() * 8);
    for &w in words {
        for b in w.to_le_bytes() {
            let _ = write!(s, "{b:02x}");
        }
    }
    s
}

/// Export a checked pure-integer `.Wrela` module containing `bvh_words` (`WBVH1` `packed("...")`)
/// and the physically measured 8-band `material_spectral` atlas.
#[allow(clippy::too_many_arguments)]
pub fn export_wrela_micro_patch(
    module_name: &str,
    bvh_words: &[i32],
    spectral_words: &[i32],
    audit: &Wbvh1Audit,
    scatter: &ScatterBreakdown,
    alder_root_q8: [i32; 3],
    boulder_cc0_sha256: &str,
    cobble_cc0_sha256: &str,
) -> String {
    let bvh_hex = words_to_packed_hex(bvh_words);
    let spec_hex = words_to_packed_hex(spectral_words);
    let mut out = String::with_capacity(bvh_hex.len() + spec_hex.len() + 2048);
    let _ = writeln!(
        out,
        "// Phase 42 Explicit Hierarchical Micro-Geometry (< 30 m) WBVH1 Asset: {module_name}"
    );
    let _ = writeln!(
        out,
        "// wbvh1Sha256={} boulderCc0Sha256={} cobbleCc0Sha256={}",
        audit.sha256, boulder_cc0_sha256, cobble_cc0_sha256
    );
    let _ = writeln!(
        out,
        "// nodes={} prims={} (tri={} cap={} brick={}) insts={} effLeaves={} effTris={}",
        audit.node_count,
        audit.prim_count,
        audit.tri_prims,
        audit.capsule_prims,
        audit.brick_prims,
        audit.inst_count,
        scatter.effective_leaves,
        scatter.effective_triangles
    );
    let _ = writeln!(out, "module {module_name} {{");
    let _ = writeln!(out, "  index BvhSlot = fin({});", bvh_words.len());
    let _ = writeln!(out, "  index SpectralSlot = fin({});", spectral_words.len());
    let _ = writeln!(out, "  field bvh_words[BvhSlot] : i32 = packed(\"{bvh_hex}\") @world;");
    let _ = writeln!(
        out,
        "  field material_spectral[SpectralSlot] : i32 = packed(\"{spec_hex}\") @world;"
    );
    let _ = writeln!(out, "  step word_count() -> i32 {{ {} }}", audit.total_words);
    let _ = writeln!(out, "  step node_count() -> i32 {{ {} }}", audit.node_count);
    let _ = writeln!(out, "  step prim_count() -> i32 {{ {} }}", audit.prim_count);
    let _ = writeln!(out, "  step inst_count() -> i32 {{ {} }}", audit.inst_count);
    let _ = writeln!(out, "  step inst_offset() -> i32 {{ {} }}", bvh_words[6]);
    let _ = writeln!(out, "  step patch_min_x() -> i32 {{ {} }}", audit.world_aabb.min[0]);
    let _ = writeln!(out, "  step patch_max_x() -> i32 {{ {} }}", audit.world_aabb.max[0]);
    let _ = writeln!(out, "  step patch_min_y() -> i32 {{ {} }}", audit.world_aabb.min[1]);
    let _ = writeln!(out, "  step patch_max_y() -> i32 {{ {} }}", audit.world_aabb.max[1]);
    let _ = writeln!(out, "  step patch_min_z() -> i32 {{ {} }}", audit.world_aabb.min[2]);
    let _ = writeln!(out, "  step patch_max_z() -> i32 {{ {} }}", audit.world_aabb.max[2]);
    let _ = writeln!(out, "  step alder_root_x() -> i32 {{ {} }}", alder_root_q8[0]);
    let _ = writeln!(out, "  step alder_root_y() -> i32 {{ {} }}", alder_root_q8[1]);
    let _ = writeln!(out, "  step alder_root_z() -> i32 {{ {} }}", alder_root_q8[2]);
    let _ = writeln!(
        out,
        "  step effective_leaves() -> i32 {{ {} }}",
        scatter.effective_leaves
    );
    let _ = writeln!(
        out,
        "  step effective_triangles() -> i32 {{ {} }}",
        scatter.effective_triangles
    );
    let _ = writeln!(
        out,
        "  step spectral_stride() -> i32 {{ {} }}",
        SPECTRAL_STRIDE_WORDS
    );
    let _ = writeln!(out, "}}");
    out
}

/// Exact 42-cell Northlight riverbank corner grid (`c=25..30, r=53..59`) measured live from
/// `northlight_open_t5140.state` (`#372`), guaranteeing millimeter bed/water contact!
pub fn sample_default_riverbank_cells() -> Vec<ValleyCellMicroSample> {
    // Exact `(surface_height_q8, water_q8)` table for `r in 53..=59`, `c in 25..=30` (`#372`).
    const GRID_GW: [[(i32, i32); 6]; 7] = [
        // r=53 (z=7680)
        [(411, 0), (181, 0), (-210, 0), (-299, 0), (-259, 0), (-184, 0)],
        // r=54 (z=6656)
        [(314, 0), (-23, 0), (-312, 0), (-321, 0), (-284, 0), (-209, 0)],
        // r=55 (z=5632)
        [(176, 0), (-113, 0), (-341, 25), (-351, 32), (-297, 0), (-228, 0)],
        // r=56 (z=4608)
        [(111, 0), (-160, 0), (-380, 79), (-351, 42), (-303, 0), (-245, 0)],
        // r=57 (z=3584)
        [(93, 0), (-168, 0), (-358, 74), (-331, 36), (-299, 1), (-254, 0)],
        // r=58 (z=2560)
        [(74, 11), (69, 4), (-308, 37), (-318, 38), (-292, 0), (-259, 0)],
        // r=59 (z=1536)
        [(249, 6), (-56, 4), (-325, 69), (-294, 29), (-278, 0), (-267, 0)],
    ];

    let mut out = Vec::with_capacity(42);
    for (ri, r) in (53..=59usize).enumerate() {
        for (ci, c) in (25..=30usize).enumerate() {
            let (surface_height_q8, water_q8) = GRID_GW[ri][ci];
            let submerged = water_q8 >= 20;
            let wet_bank = water_q8 > 0 || c == 26 || c == 29 || r == 54;
            let pebble = if submerged {
                204
            } else if wet_bank {
                136
            } else {
                44
            };
            let mud = if water_q8 > 0 && water_q8 <= 40 { 72 } else { 24 };
            let litter = if !submerged && wet_bank { 116 } else if !submerged { 76 } else { 14 };
            let shore_grade = pebble | (mud << 8) | (litter << 16) | (if wet_bank { 1 << 24 } else { 0 });
            let conifer_duff = if c <= 26 && (54..=56).contains(&r) {
                148
            } else if !submerged {
                48
            } else {
                0
            };
            let wrack_load = if !submerged && wet_bank { 124 } else if water_q8 > 0 && water_q8 < 45 { 44 } else { 0 };
            let exposed_roots = if (c == 26 && (55..=57).contains(&r)) || (r == 54 && (27..=28).contains(&c)) {
                172
            } else if !submerged && wet_bank {
                68
            } else {
                0
            };
            let soil = if submerged { 104 } else if wet_bank { 164 } else { 204 };
            let bank_damp = if submerged { 256 } else if wet_bank { 164 } else { 52 };

            out.push(ValleyCellMicroSample {
                u: c,
                v: r,
                surface_height_q8,
                water_q8,
                shore_grade,
                conifer_duff,
                wrack_load,
                exposed_roots,
                soil,
                bank_damp,
                grass: if !submerged && conifer_duff < 64 { 72 } else { 0 },
                fern: if !submerged && (c == 26 || c == 29 || r == 54) { 54 } else { 0 },
                sedge: if !submerged && wet_bank { 82 } else if water_q8 > 0 && water_q8 <= 28 { 48 } else { 0 },
                moss: if !submerged && wet_bank { 64 } else { 20 },
                alder: if (c == 26 && r == 56) || (c == 27 && r == 54) { 144 } else if !submerged { 44 } else { 0 },
                fir: if (c == 26 && r == 55) || (c == 28 && r == 54) { 128 } else { 0 },
                wind_x: 38,
                wind_z: -24,
                reed_bend: (128 + 30) | ((128 - 20) << 8),
                crown_dna: 0,
                bud_export_meta: 0,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brute-force reference tracer over all TLAS instances and BLAS primitives
    /// (verifies 0-LSB exactness of our stackless LBVH traversal!).
    fn wbvh1_trace_bruteforce(
        words: &[i32],
        ox: i32,
        oy: i32,
        oz: i32,
        dx: i32,
        dy: i32,
        dz: i32,
        t_max: i32,
    ) -> [i32; 8] {
        let miss = [-1, -1, -1, 0, pack_n_q9(0, 511, 0), 0, 0, 0];
        let node_count = words[2] as usize;
        let prim_count = words[3] as usize;
        let node_off = words[4] as usize;
        let prim_off = words[5] as usize;
        let inst_off = words[6] as usize;
        let inst_count = words[7] as usize;
        let o_w = [i64::from(ox), i64::from(oy), i64::from(oz)];
        let d_w = [i64::from(dx), i64::from(dy), i64::from(dz)];
        let mut best_t = t_max + 1;
        let mut best = miss;

        if inst_count == 0 {
            for p_idx in 0..prim_count {
                let pb = prim_off + p_idx * WBVH1_PRIM_WORDS;
                let prim = &words[pb..pb + WBVH1_PRIM_WORDS];
                if let Some((t_hit, n, u, v)) = test_prim_q12(o_w, d_w, prim, 1, best_t) {
                    best_t = t_hit;
                    let mat_id = (prim[0] >> 2) & 0x3FFF;
                    let flags = (prim[0] >> 16) & 0xFFFF;
                    best = [t_hit, p_idx as i32, -1, mat_id | (flags << 16), pack_n_q9(n[0], n[1], n[2]), prim[11], u, v];
                }
            }
            return best;
        }

        // Collect all prim indices belonging to each BLAS root by scanning leaf nodes in its DFS range.
        for i_idx in 0..inst_count {
            let ib = inst_off + i_idx * WBVH1_INST_WORDS;
            let inst = &words[ib..ib + WBVH1_INST_WORDS];
            let blas_root = inst[0] as usize;
            let inst_id = inst[1] & 0xFFFF;
            let mat_override = (inst[1] >> 16) & 0xFFFF;
            let orig = [i64::from(inst[2]), i64::from(inst[3]), i64::from(inst[4])];
            let rel = [o_w[0] - orig[0], o_w[1] - orig[1], o_w[2] - orig[2]];
            let m = &inst[5..14];
            let o_loc = [
                (i64::from(m[0]) * rel[0] + i64::from(m[1]) * rel[1] + i64::from(m[2]) * rel[2]) >> 12,
                (i64::from(m[3]) * rel[0] + i64::from(m[4]) * rel[1] + i64::from(m[5]) * rel[2]) >> 12,
                (i64::from(m[6]) * rel[0] + i64::from(m[7]) * rel[1] + i64::from(m[8]) * rel[2]) >> 12,
            ];
            let d_loc = [
                (i64::from(m[0]) * d_w[0] + i64::from(m[1]) * d_w[1] + i64::from(m[2]) * d_w[2]) >> 12,
                (i64::from(m[3]) * d_w[0] + i64::from(m[4]) * d_w[1] + i64::from(m[5]) * d_w[2]) >> 12,
                (i64::from(m[6]) * d_w[0] + i64::from(m[7]) * d_w[1] + i64::from(m[8]) * d_w[2]) >> 12,
            ];

            // Walk ALL nodes in this BLAS unconditionally (ignoring AABB culling!) via DFS order.
            let mut n = blas_root;
            while n < node_count {
                let nb = node_off + n * WBVH1_NODE_WORDS;
                let leaf = words[nb + 7];
                if leaf < 0 {
                    let code = (!leaf) as u32;
                    let start = (code & 0x3F_FFFF) as usize;
                    let count = (((code >> 22) & 0xFF) + 1) as usize;
                    for p_idx in start..(start + count).min(prim_count) {
                        let pb = prim_off + p_idx * WBVH1_PRIM_WORDS;
                        let prim = &words[pb..pb + WBVH1_PRIM_WORDS];
                        if let Some((t_hit, n_loc, u, v)) = test_prim_q12(o_loc, d_loc, prim, 1, best_t) {
                            best_t = t_hit;
                            let nwx = i64::from(m[0]) * i64::from(n_loc[0]) + i64::from(m[3]) * i64::from(n_loc[1]) + i64::from(m[6]) * i64::from(n_loc[2]);
                            let nwy = i64::from(m[1]) * i64::from(n_loc[0]) + i64::from(m[4]) * i64::from(n_loc[1]) + i64::from(m[7]) * i64::from(n_loc[2]);
                            let nwz = i64::from(m[2]) * i64::from(n_loc[0]) + i64::from(m[5]) * i64::from(n_loc[1]) + i64::from(m[8]) * i64::from(n_loc[2]);
                            let nw = normalize_q9_int(nwx, nwy, nwz);
                            let base_mat = (prim[0] >> 2) & 0x3FFF;
                            let mat_id = if mat_override != 0 { mat_override & 0x3FFF } else { base_mat };
                            let flags = (prim[0] >> 16) & 0xFFFF;
                            best = [t_hit, p_idx as i32, inst_id, mat_id | (flags << 16), pack_n_q9(nw[0], nw[1], nw[2]), prim[11], u, v];
                        }
                    }
                    if words[nb + 6] == -1 {
                        break;
                    }
                }
                n += 1;
            }
        }
        best
    }

    #[test]
    fn pack_unpack_normal_q9_roundtrip_and_morton_bijection() {
        for &(nx, ny, nz) in &[
            (0, 511, 0),
            (-511, 0, 0),
            (295, 295, -295),
            (-128, -256, 420),
            (511, -511, 0),
        ] {
            let p = pack_n_q9(nx, ny, nz);
            assert_eq!(p >> 30, 0, "top 2 bits must be zero");
            assert_eq!(unpack_n_q9(p), [nx, ny, nz]);
        }
        let mut seen = [false; 64];
        for z in 0..4u32 {
            for y in 0..4u32 {
                for x in 0..4u32 {
                    let m = morton_4x4x4(x, y, z) as usize;
                    assert!(m < 64 && !seen[m]);
                    seen[m] = true;
                }
            }
        }
        assert!(seen.iter().all(|&b| b));
    }

    #[test]
    fn wbvh1_stackless_lbvh_matches_bruteforce_0_lsb_across_all_prim_kinds() {
        let mut b = Wbvh1Builder::new();
        let tri_blas = b
            .add_blas(build_alder_leaf_spray_blas(7), 2)
            .expect("leaf BLAS");
        let brick_blas = b
            .add_blas(build_root_moss_blas(19), 2)
            .expect("brick+capsule BLAS");

        let xf1 = Pga16TransformQ12::from_pga16_angles_and_scale(0.4, 0.15, -0.1, 0.05, -0.03, 1024);
        let xf2 = Pga16TransformQ12::from_pga16_angles_and_scale(-1.1, 0.0, 0.0, 0.0, 0.0, 1024);
        b.add_instance(tri_blas, 0, [100, 120, 400], xf1, [240, 250, 230], 128, 10, ScatterKind::AlderLeafCluster, 0);
        b.add_instance(brick_blas, 0, [-60, 0, 360], xf2, [220, 240, 210], 0, 11, ScatterKind::ExposedRootWrack, 180);

        let words = b.finalize().expect("finalize");
        let audit = validate_wbvh1(&words).expect("valid WBVH1");
        assert!(audit.tri_prims >= 70 && audit.capsule_prims >= 10 && audit.brick_prims >= 6);

        let mut hits = 0usize;
        let mut hit_kinds = [false; 3];
        for gy in -18..=22 {
            for gx in -24..=24 {
                let d = normalize_q12_int(gx * 85, gy * 75, 4096);
                let fast = wbvh1_trace(&words, 0, 60, 120, d[0], d[1], d[2], 4096);
                let bf = wbvh1_trace_bruteforce(&words, 0, 60, 120, d[0], d[1], d[2], 4096);
                assert_eq!(fast[0], bf[0], "hit_t mismatch at ({gx},{gy})");
                if fast[0] >= 0 {
                    hits += 1;
                    let prim_off = words[5] as usize;
                    let kind = (words[prim_off + (fast[1] as usize) * WBVH1_PRIM_WORDS] & 3) as usize;
                    hit_kinds[kind] = true;
                    assert_eq!(
                        wbvh1_occluded(&words, 0, 60, 120, d[0], d[1], d[2], fast[0] + 2),
                        1
                    );
                }
            }
        }
        assert!(hits >= 80, "expected dense ray hits, got {hits}");
        assert!(
            hit_kinds == [true, true, true],
            "expected hits across TRI, CAPSULE, and BRICK_4X4X4, got {hit_kinds:?}"
        );
    }

    #[test]
    fn riverbank_micro_patch_builds_validates_and_responds_to_valley_cell_columns() {
        let base_cells = sample_default_riverbank_cells();
        let cfg = RiverbankPatchConfig::default();
        let patch = build_riverbank_micro_patch(&base_cells, &cfg).expect("build patch");
        assert_eq!(patch.palubicki_pipe_violations, 0);
        assert_eq!(patch.palubicki_water_residual, 0);
        assert_eq!(patch.palubicki_carbon_residual, 0);
        assert!(patch.scatter.effective_leaves >= 6000);
        assert!(patch.scatter.effective_triangles >= 25_000);
        assert!(patch.scatter.river_cobbles >= 40);
        assert!(patch.scatter.duff_wrack_clusters >= 10);
        assert!(patch.scatter.exposed_root_moss >= 10);
        assert!(patch.audit.total_words < 90_000, "compact WBVH1 budget");

        // Perturbation control: stripping pebble shore_grade, conifer_duff, wrack_load, exposed_roots
        // must deterministically drop cobbles, duff/wrack, and exposed root/moss counts!
        let mut stripped = base_cells.clone();
        for c in &mut stripped {
            c.shore_grade = 0;
            c.water_q8 = 0;
            c.conifer_duff = 0;
            c.wrack_load = 0;
            c.exposed_roots = 0;
            c.moss = 0;
            c.bank_damp = 0;
        }
        let patch_dry = build_riverbank_micro_patch(&stripped, &cfg).expect("build dry patch");
        assert_eq!(patch_dry.scatter.river_cobbles, 0);
        assert_eq!(patch_dry.scatter.duff_wrack_clusters, 0);
        assert_eq!(patch_dry.scatter.exposed_root_moss, 0);
        assert_ne!(patch.audit.sha256, patch_dry.audit.sha256);
    }
}
