//! Universal Build-Time `WBVH2` / `WPBR1` Asset Catalog Packer (TCB-Compliant Offline Binary I/O).
//!
//! Pure offline asset binary codec, validator, physical PBR surface calibrator, and canonical
//! object-space archetype BLAS library:
//! - **ZERO hardcoded scene coordinates, ZERO camera positions/frustums, ZERO camera-facing yaw
//!   overrides, and ZERO Rust ecology/forest-history simulation!**
//! - All world placement is driven strictly by committed `.Wrela` `@snapshot` state (passed via
//!   `AssetPlacement` slices into `pack_catalog_from_placements`).
//! - Matches `spec/WrelaBackends/BvhCode.lean` (`WBVH2` v2 + `WPBR1` v1) bit-for-bit (`0-LSB`).

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::micro_geo_exporter::{
    generate_cc0_single_cobble_mesh, normalize_q9_int, pack_alb_rough, pack_n_q9, unpack_n_q9,
    AabbI32, Pga16TransformQ12, ScatterKind, MAT_FLAG_DOUBLE_SIDED, MAT_FLAG_MOSS_CAPABLE,
    MAT_FLAG_POROUS_WETTABLE, MAT_FLAG_TRANSLUCENT_SSS, MAT_FLAG_WIND_SWAYABLE, PRIM_BRICK_4X4X4,
    PRIM_CAPSULE, PRIM_TRI, WBVH1_INST_WORDS, WBVH1_NODE_WORDS, WBVH1_PRIM_WORDS,
};
use crate::photogrammetry_ingest::{
    decimate_mesh_vertex_clustering, decode_polyhaven_pbr_surface_v7, generate_cc0_boulder_mesh,
    parse_gltf_dir_mesh, sha256_hex, GltfScanProvenance, MeasuredPbrSurfaceV7, TriMesh3D,
};


pub const WBVH2_MAGIC: i32 = 0x5742_5632;
pub const WBVH2_VERSION: i32 = 2;
pub const WBVH2_HEADER_WORDS: usize = 12;
pub const WBVH2_SMOOTH_WORDS: usize = 6;
pub const WBVH2_STEP_CAP: usize = 1024;
pub const PRIM_TRI_SMOOTH: i32 = 3;

/// Locked `#447` `WPBR1` magic (`"WPB1"` = `0x5750_4231` = `1464877617`).
pub const WPBR1_MAGIC: u32 = 0x5750_4231;
pub const WPBR1_VERSION: u32 = 1;
pub const WPBR1_HEADER_WORDS: usize = 8;
pub const WPBR1_PLANES_PER_SLOT: usize = 2;

/// Canonical 8 `WPBR1` 512x512 material slot names (`#447`).
pub const WPBR1_SLOT_NAMES: [&str; 8] = [
    "slab_tiles",
    "oak_wood_planks",
    "river_small_rocks",
    "moss_wood",
    "conifer_bark",
    "granite_rock",
    "meadow_grass_soil",
    "cedar_slats",
];

#[inline]
fn next_u32(state: &mut u32) -> u32 {
    *state = state.wrapping_add(0x9E37_79B9);
    let mut z = *state;
    z = (z ^ (z >> 16)).wrapping_mul(0x85EB_CA6B);
    z = (z ^ (z >> 13)).wrapping_mul(0xC2B2_AE35);
    z ^ (z >> 16)
}

/// Pack signed Q12 `(u_q12, v_q12)` (`4096 = 1.0`, `[-8.0, +8.0)`) into one `i32` (`#447`).
#[inline]
pub fn pack_uv_q12(u_q12: i32, v_q12: i32) -> i32 {
    let u = (u_q12.clamp(-32768, 32767) as i16) as u16 as u32;
    let v = (v_q12.clamp(-32768, 32767) as i16) as u16 as u32;
    (u | (v << 16)) as i32
}

/// Unpack signed Q12 `(u_q12, v_q12)` from one `i32` (`#447`).
#[inline]
pub fn unpack_uv_q12(packed: i32) -> (i32, i32) {
    let u = (packed as i16) as i32;
    let v = ((packed >> 16) as i16) as i32;
    (u, v)
}

/// 6-word smooth-triangle attribute block (`#447`): `[n0, n1, n2, uv0, uv1, uv2]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SmoothTriAux {
    pub words: [i32; WBVH2_SMOOTH_WORDS],
}

/// One `WBVH2` primitive (`12 × i32`) plus optional `PRIM_TRI_SMOOTH` 6-word aux block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wbvh2Prim {
    pub words: [i32; WBVH1_PRIM_WORDS],
    pub aabb: AabbI32,
    pub smooth: Option<SmoothTriAux>,
}

impl Wbvh2Prim {
    pub fn from_wbvh1(p: crate::micro_geo_exporter::Wbvh1Prim) -> Self {
        Self {
            words: p.words,
            aabb: p.aabb,
            smooth: None,
        }
    }

    /// Construct a `PRIM_TRI_SMOOTH` (`kind = 3`) with per-vertex smooth Q9 normals & Q12 UVs!
    #[allow(clippy::too_many_arguments)]
    pub fn smooth_triangle(
        v0: [i32; 3],
        v1: [i32; 3],
        v2: [i32; 3],
        n0_q9: [i32; 3],
        n1_q9: [i32; 3],
        n2_q9: [i32; 3],
        uv0_q12: [i32; 2],
        uv1_q12: [i32; 2],
        uv2_q12: [i32; 2],
        mat_id: CatalogMaterialId,
        flags: u16,
        albedo_rgb: [u8; 3],
        roughness: u8,
    ) -> Option<Self> {
        let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
        let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
        let cx = i64::from(e1[1]) * i64::from(e2[2]) - i64::from(e1[2]) * i64::from(e2[1]);
        let cy = i64::from(e1[2]) * i64::from(e2[0]) - i64::from(e1[0]) * i64::from(e2[2]);
        let cz = i64::from(e1[0]) * i64::from(e2[1]) - i64::from(e1[1]) * i64::from(e2[0]);
        if cx == 0 && cy == 0 && cz == 0 {
            return None;
        }
        let w0 = PRIM_TRI_SMOOTH
            | ((i32::from(mat_id as u16) & 0x3FFF) << 2)
            | ((i32::from(flags) & 0xFFFF) << 16);
        let mut aabb = AabbI32::from_point(v0);
        aabb.expand_point(v1);
        aabb.expand_point(v2);
        let aux = SmoothTriAux {
            words: [
                pack_n_q9(n0_q9[0], n0_q9[1], n0_q9[2]),
                pack_n_q9(n1_q9[0], n1_q9[1], n1_q9[2]),
                pack_n_q9(n2_q9[0], n2_q9[1], n2_q9[2]),
                pack_uv_q12(uv0_q12[0], uv0_q12[1]),
                pack_uv_q12(uv1_q12[0], uv1_q12[1]),
                pack_uv_q12(uv2_q12[0], uv2_q12[1]),
            ],
        };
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
                0, // filled with smooth_idx during add_blas()
                pack_alb_rough(albedo_rgb[0], albedo_rgb[1], albedo_rgb[2], roughness),
            ],
            aabb: aabb.pad(1),
            smooth: Some(aux),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flat_triangle(
        v0: [i32; 3],
        v1: [i32; 3],
        v2: [i32; 3],
        mat_id: CatalogMaterialId,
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
            smooth: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn smooth_triangle_raw(
        v0: [i32; 3],
        mut v1: [i32; 3],
        mut v2: [i32; 3],
        n0_q9: [i32; 3],
        mut n1_q9: [i32; 3],
        mut n2_q9: [i32; 3],
        uv0_q12: [i32; 2],
        mut uv1_q12: [i32; 2],
        mut uv2_q12: [i32; 2],
        mat_id: u16,
        flags: u16,
        albedo_rgb: [u8; 3],
        roughness: u8,
        enforce_outward_winding: bool,
    ) -> Option<Self> {
        let mut e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
        let mut e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
        let cx = i64::from(e1[1]) * i64::from(e2[2]) - i64::from(e1[2]) * i64::from(e2[1]);
        let cy = i64::from(e1[2]) * i64::from(e2[0]) - i64::from(e1[0]) * i64::from(e2[2]);
        let cz = i64::from(e1[0]) * i64::from(e2[1]) - i64::from(e1[1]) * i64::from(e2[0]);
        if cx == 0 && cy == 0 && cz == 0 {
            return None;
        }
        if enforce_outward_winding {
            let nax = i64::from(n0_q9[0]) + i64::from(n1_q9[0]) + i64::from(n2_q9[0]);
            let nay = i64::from(n0_q9[1]) + i64::from(n1_q9[1]) + i64::from(n2_q9[1]);
            let naz = i64::from(n0_q9[2]) + i64::from(n1_q9[2]) + i64::from(n2_q9[2]);
            // `BvhCode.lean:261` treats `det = dot(e1, d × e2) = -dot(d, e1 × e2) > 0` as front-facing.
            // Ensure geometric normal `e1 × e2` agrees with the outward smooth vertex normals!
            let dot = i128::from(cx) * i128::from(nax)
                + i128::from(cy) * i128::from(nay)
                + i128::from(cz) * i128::from(naz);
            if dot < 0 {
                std::mem::swap(&mut v1, &mut v2);
                std::mem::swap(&mut n1_q9, &mut n2_q9);
                std::mem::swap(&mut uv1_q12, &mut uv2_q12);
                e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
                e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
            }
        }
        let w0 = PRIM_TRI_SMOOTH
            | ((i32::from(mat_id) & 0x3FFF) << 2)
            | ((i32::from(flags) & 0xFFFF) << 16);
        let mut aabb = AabbI32::from_point(v0);
        aabb.expand_point(v1);
        aabb.expand_point(v2);
        let aux = SmoothTriAux {
            words: [
                pack_n_q9(n0_q9[0], n0_q9[1], n0_q9[2]),
                pack_n_q9(n1_q9[0], n1_q9[1], n1_q9[2]),
                pack_n_q9(n2_q9[0], n2_q9[1], n2_q9[2]),
                pack_uv_q12(uv0_q12[0], uv0_q12[1]),
                pack_uv_q12(uv1_q12[0], uv1_q12[1]),
                pack_uv_q12(uv2_q12[0], uv2_q12[1]),
            ],
        };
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
                0,
                pack_alb_rough(albedo_rgb[0], albedo_rgb[1], albedo_rgb[2], roughness),
            ],
            aabb: aabb.pad(1),
            smooth: Some(aux),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flat_triangle_raw(
        v0: [i32; 3],
        v1: [i32; 3],
        v2: [i32; 3],
        mat_id: u16,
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
            | ((i32::from(mat_id) & 0x3FFF) << 2)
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
            smooth: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn capsule_raw(
        p0: [i32; 3],
        p1: [i32; 3],
        r0: i32,
        r1: i32,
        mat_id: u16,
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
            | ((i32::from(mat_id) & 0x3FFF) << 2)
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
            smooth: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn capsule(
        p0: [i32; 3],
        p1: [i32; 3],
        r0: i32,
        r1: i32,
        mat_id: CatalogMaterialId,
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
            smooth: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct BuildNode2 {
    aabb: AabbI32,
    miss_next: i32,
    leaf_info: i32,
}

#[derive(Debug, Clone, Copy)]
pub struct BlasHandle2 {
    pub root_node: i32,
    pub local_aabb: AabbI32,
    pub prim_count: usize,
    pub tri_count: usize,
    pub smooth_tri_count: usize,
    pub capsule_count: usize,
    pub brick_count: usize,
}

#[derive(Debug, Clone, Copy)]
struct Wbvh2Instance {
    words: [i32; WBVH1_INST_WORDS],
    world_aabb: AabbI32,
}

/// 2-Bank SAH `WBVH2` Builder (`bank 0` = Valley `0–150 m`, `bank 1` = Study/Terrace) targeting `#447`.
pub struct Wbvh2Builder {
    blas_nodes: Vec<BuildNode2>,
    prims: Vec<Wbvh2Prim>,
    smooth_aux: Vec<SmoothTriAux>,
    bank0_insts: Vec<Wbvh2Instance>,
    bank1_insts: Vec<Wbvh2Instance>,
}

impl Wbvh2Builder {
    pub fn new() -> Self {
        Self {
            blas_nodes: Vec::new(),
            prims: Vec::new(),
            smooth_aux: Vec::new(),
            bank0_insts: Vec::new(),
            bank1_insts: Vec::new(),
        }
    }

    pub fn add_blas(&mut self, prims: Vec<Wbvh2Prim>, max_leaf: usize) -> Result<BlasHandle2, String> {
        if prims.is_empty() {
            return Err("cannot add empty WBVH2 BLAS".into());
        }
        let max_leaf = max_leaf.clamp(1, 255);
        let root_node = self.blas_nodes.len() as i32;
        let prim_base = self.prims.len();
        let mut tri_count = 0usize;
        let mut smooth_tri_count = 0usize;
        let mut capsule_count = 0usize;
        let mut brick_count = 0usize;
        for p in &prims {
            match p.words[0] & 3 {
                PRIM_TRI => tri_count += 1,
                PRIM_TRI_SMOOTH => smooth_tri_count += 1,
                PRIM_CAPSULE => capsule_count += 1,
                PRIM_BRICK_4X4X4 => brick_count += 1,
                _ => {}
            }
        }

        let mut order: Vec<usize> = (0..prims.len()).collect();
        let mut ordered = Vec::with_capacity(prims.len());
        let mut local_nodes = Vec::with_capacity(prims.len() * 2);
        Self::build_subtree_prims(&prims, &mut order, &mut ordered, &mut local_nodes, prim_base, max_leaf, -1);

        let local_aabb = local_nodes[0].aabb;
        for mut n in local_nodes {
            if n.miss_next >= 0 {
                n.miss_next += root_node;
            }
            if n.leaf_info >= 0 {
                n.leaf_info += root_node;
            }
            self.blas_nodes.push(n);
        }
        let prim_count = ordered.len();
        for mut p in ordered {
            if let Some(aux) = p.smooth {
                let s_idx = self.smooth_aux.len() as i32;
                p.words[10] = s_idx;
                self.smooth_aux.push(aux);
            }
            self.prims.push(p);
        }
        Ok(BlasHandle2 {
            root_node,
            local_aabb,
            prim_count,
            tri_count,
            smooth_tri_count,
            capsule_count,
            brick_count,
        })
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

    fn build_subtree_prims(
        src: &[Wbvh2Prim],
        indices: &mut [usize],
        ordered_out: &mut Vec<Wbvh2Prim>,
        nodes: &mut Vec<BuildNode2>,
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
            nodes.push(BuildNode2 {
                aabb: bounds,
                miss_next: next_after,
                leaf_info: !(code as i32),
            });
            return;
        }
        let (split_axis, split_mid) = Self::choose_sah_split(indices, |i| src[i].aabb);
        indices.sort_by_key(|&i| src[i].aabb.centroid()[split_axis]);
        let mid = split_mid.clamp(1, indices.len() - 1);
        nodes.push(BuildNode2 {
            aabb: bounds,
            miss_next: next_after,
            leaf_info: 0,
        });
        let (left_slice, right_slice) = indices.split_at_mut(mid);
        let left_start = nodes.len();
        const PATCH_SENTINEL: i32 = i32::MIN + 7;
        Self::build_subtree_prims(src, left_slice, ordered_out, nodes, global_prim_base, max_leaf, PATCH_SENTINEL);
        let right_start = nodes.len() as i32;
        for n in &mut nodes[left_start..right_start as usize] {
            if n.miss_next == PATCH_SENTINEL {
                n.miss_next = right_start;
            }
        }
        Self::build_subtree_prims(src, right_slice, ordered_out, nodes, global_prim_base, max_leaf, next_after);
        nodes[my_idx].leaf_info = right_start;
    }

    fn build_subtree_insts(
        src: &[Wbvh2Instance],
        indices: &mut [usize],
        ordered_out: &mut Vec<Wbvh2Instance>,
        nodes: &mut Vec<BuildNode2>,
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
            let code = (start & 0x3F_FFFF) | (((count - 1) & 0xFF) << 22) | 0x4000_0000;
            nodes.push(BuildNode2 {
                aabb: bounds,
                miss_next: next_after,
                leaf_info: !(code as i32),
            });
            return;
        }
        let (split_axis, split_mid) = Self::choose_sah_split(indices, |i| src[i].world_aabb);
        indices.sort_by_key(|&i| src[i].world_aabb.centroid()[split_axis]);
        let mid = split_mid.clamp(1, indices.len() - 1);
        nodes.push(BuildNode2 {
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

    #[allow(clippy::too_many_arguments)]
    pub fn add_instance(
        &mut self,
        bank: usize,
        blas: BlasHandle2,
        mat_override: u16,
        origin_world_q8: [i32; 3],
        xform: Pga16TransformQ12,
        tint_rgb: [u8; 3],
        sway8: u8,
        cell_id: u16,
        scatter_kind: ScatterKind,
        wet_damp_q8: u8,
    ) {
        let inst_id = (self.bank0_insts.len() + self.bank1_insts.len()) as u16;
        let world_aabb = xform.world_aabb(origin_world_q8, blas.local_aabb);
        let target = if bank == 0 { &mut self.bank0_insts } else { &mut self.bank1_insts };
        let w1 = i32::from(inst_id) | ((i32::from(mat_override) & 0xFFFF) << 16);
        let w14 = pack_alb_rough(tint_rgb[0], tint_rgb[1], tint_rgb[2], sway8);
        let w15 = (u32::from(cell_id)
            | (u32::from(scatter_kind as u8) << 16)
            | (u32::from(wet_damp_q8) << 24)) as i32;
        target.push(Wbvh2Instance {
            words: [
                blas.root_node,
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
    }

    /// Finalize into locked `#447` flat `WBVH2` `Vec<i32>` buffer (ready for `.wbvh2` LE bytes).
    pub fn finalize(self) -> Result<Vec<i32>, String> {
        if self.blas_nodes.is_empty() || self.prims.is_empty() {
            return Err("cannot finalize empty WBVH2".into());
        }
        let mut all_nodes = Vec::new();
        let mut all_insts = Vec::new();

        // Bank 0 TLAS (0-150 m Valley)
        let bank0_root = if !self.bank0_insts.is_empty() {
            let r = all_nodes.len() as i32;
            let mut order: Vec<usize> = (0..self.bank0_insts.len()).collect();
            let mut tlas0 = Vec::with_capacity(self.bank0_insts.len() * 2);
            Self::build_subtree_insts(&self.bank0_insts, &mut order, &mut all_insts, &mut tlas0, 4, -1);
            all_nodes.extend(tlas0);
            r
        } else {
            -1
        };

        // Bank 1 TLAS (Northlight Study & Terrace)
        let bank1_root = if !self.bank1_insts.is_empty() {
            let shift = all_nodes.len() as i32;
            let mut order: Vec<usize> = (0..self.bank1_insts.len()).collect();
            let mut tlas1 = Vec::with_capacity(self.bank1_insts.len() * 2);
            Self::build_subtree_insts(&self.bank1_insts, &mut order, &mut all_insts, &mut tlas1, 4, -1);
            for mut n in tlas1 {
                if n.miss_next >= 0 {
                    n.miss_next += shift;
                }
                if n.leaf_info >= 0 {
                    n.leaf_info += shift;
                }
                all_nodes.push(n);
            }
            shift
        } else {
            -1
        };

        // Append BLAS nodes after both TLAS trees, shifting all node references cleanly!
        let blas_shift = all_nodes.len() as i32;
        for mut n in self.blas_nodes {
            if n.miss_next >= 0 {
                n.miss_next += blas_shift;
            }
            if n.leaf_info >= 0 {
                n.leaf_info += blas_shift;
            }
            all_nodes.push(n);
        }
        for inst in &mut all_insts {
            inst.words[0] += blas_shift;
        }

        let node_count = all_nodes.len();
        let prim_count = self.prims.len();
        let inst_count = all_insts.len();
        let smooth_count = self.smooth_aux.len();
        let node_offset = WBVH2_HEADER_WORDS;
        let prim_offset = node_offset + node_count * WBVH1_NODE_WORDS;
        let inst_offset = if inst_count > 0 {
            prim_offset + prim_count * WBVH1_PRIM_WORDS
        } else {
            0
        };
        let smooth_offset = if smooth_count > 0 {
            prim_offset + prim_count * WBVH1_PRIM_WORDS + inst_count * WBVH1_INST_WORDS
        } else {
            0
        };
        let total_words = prim_offset
            + prim_count * WBVH1_PRIM_WORDS
            + inst_count * WBVH1_INST_WORDS
            + smooth_count * WBVH2_SMOOTH_WORDS;

        let mut out = Vec::with_capacity(total_words);
        // Header (12 words, exact #447 layout)
        out.push(WBVH2_MAGIC);
        out.push(WBVH2_VERSION);
        out.push(node_count as i32);
        out.push(prim_count as i32);
        out.push(node_offset as i32);
        out.push(prim_offset as i32);
        out.push(inst_offset as i32);
        out.push(inst_count as i32);
        out.push(smooth_offset as i32);
        out.push(smooth_count as i32);
        out.push(bank0_root);
        out.push(bank1_root);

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
        for p in &self.prims {
            out.extend_from_slice(&p.words);
        }
        for inst in &all_insts {
            out.extend_from_slice(&inst.words);
        }
        for s in &self.smooth_aux {
            out.extend_from_slice(&s.words);
        }
        debug_assert_eq!(out.len(), total_words);
        Ok(out)
    }
}

impl Default for Wbvh2Builder {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Pure-Integer Exact Reference `WBVH2` Validator & Tracer (`#447` Lockstep)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Wbvh2Audit {
    pub total_words: usize,
    pub total_bytes: usize,
    pub node_count: usize,
    pub prim_count: usize,
    pub inst_count: usize,
    pub smooth_count: usize,
    pub bank0_root: i32,
    pub bank1_root: i32,
    pub tri_prims: usize,
    pub smooth_tri_prims: usize,
    pub capsule_prims: usize,
    pub brick_prims: usize,
    pub sha256: String,
}

/// Serialize `i32` words to little-endian byte buffer (for `.wbvh2`).
pub fn i32_words_to_le_bytes(words: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Serialize `u32` words to little-endian byte buffer (for `.wpbr1`).
pub fn u32_words_to_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Fail-closed structural validator for locked `#447` `WBVH2` buffers.
pub fn validate_wbvh2(words: &[i32]) -> Result<Wbvh2Audit, String> {
    if words.len() < WBVH2_HEADER_WORDS {
        return Err("WBVH2 truncated header".into());
    }
    if words[0] != WBVH2_MAGIC {
        return Err(format!("invalid WBVH2 magic: 0x{:08x}", words[0] as u32));
    }
    if words[1] != WBVH2_VERSION {
        return Err(format!("unsupported WBVH2 version: {}", words[1]));
    }
    let node_count = usize::try_from(words[2]).map_err(|_| "negative node_count")?;
    let prim_count = usize::try_from(words[3]).map_err(|_| "negative prim_count")?;
    let node_off = usize::try_from(words[4]).map_err(|_| "negative node_offset")?;
    let prim_off = usize::try_from(words[5]).map_err(|_| "negative prim_offset")?;
    let inst_off = usize::try_from(words[6]).map_err(|_| "negative inst_offset")?;
    let inst_count = usize::try_from(words[7]).map_err(|_| "negative inst_count")?;
    let smooth_off = usize::try_from(words[8]).map_err(|_| "negative smooth_offset")?;
    let smooth_count = usize::try_from(words[9]).map_err(|_| "negative smooth_count")?;
    let bank0_root = words[10];
    let bank1_root = words[11];

    if node_count == 0 || prim_count == 0 {
        return Err("WBVH2 requires >= 1 node and >= 1 prim".into());
    }
    if node_off != WBVH2_HEADER_WORDS {
        return Err("WBVH2 node_offset must equal 12".into());
    }
    if prim_off != node_off + node_count * WBVH1_NODE_WORDS {
        return Err("WBVH2 prim_offset mismatch".into());
    }
    let expected_inst_off = if inst_count > 0 {
        prim_off + prim_count * WBVH1_PRIM_WORDS
    } else {
        0
    };
    if inst_off != expected_inst_off {
        return Err("WBVH2 inst_offset mismatch".into());
    }
    let expected_smooth_off = if smooth_count > 0 {
        prim_off + prim_count * WBVH1_PRIM_WORDS + inst_count * WBVH1_INST_WORDS
    } else {
        0
    };
    if smooth_off != expected_smooth_off {
        return Err("WBVH2 smooth_offset mismatch".into());
    }
    let expected_words = prim_off
        + prim_count * WBVH1_PRIM_WORDS
        + inst_count * WBVH1_INST_WORDS
        + smooth_count * WBVH2_SMOOTH_WORDS;
    if words.len() != expected_words {
        return Err(format!("WBVH2 length {} != expected {expected_words}", words.len()));
    }
    for (b, root) in [(0, bank0_root), (1, bank1_root)] {
        if root != -1 && (root < 0 || (root as usize) >= node_count) {
            return Err(format!("WBVH2 bank{b}_root {root} out of bounds"));
        }
    }

    for i in 0..node_count {
        let nb = node_off + i * WBVH1_NODE_WORDS;
        for a in 0..3 {
            if words[nb + a] > words[nb + 3 + a] {
                return Err(format!("WBVH2 node {i} inverted AABB axis {a}"));
            }
        }
        let mn = words[nb + 6];
        if mn != -1 {
            let m = usize::try_from(mn).map_err(|_| format!("WBVH2 node {i} bad miss_next {mn}"))?;
            if m <= i || m >= node_count {
                return Err(format!("WBVH2 node {i} miss_next {m} not strictly forward"));
            }
        }
        let leaf = words[nb + 7];
        if leaf >= 0 {
            if i + 1 >= node_count {
                return Err(format!("WBVH2 internal node {i} missing left child"));
            }
        } else {
            let code = (!leaf) as u32;
            let start = (code & 0x3F_FFFF) as usize;
            let count = (((code >> 22) & 0xFF) + 1) as usize;
            if (code & 0x4000_0000) != 0 {
                if start + count > inst_count {
                    return Err(format!("WBVH2 TLAS leaf {i} OOB"));
                }
            } else if start + count > prim_count {
                return Err(format!("WBVH2 BLAS leaf {i} OOB"));
            }
        }
    }

    let mut tri_prims = 0usize;
    let mut smooth_tri_prims = 0usize;
    let mut capsule_prims = 0usize;
    let mut brick_prims = 0usize;
    for p in 0..prim_count {
        let pb = prim_off + p * WBVH1_PRIM_WORDS;
        match words[pb] & 3 {
            PRIM_TRI | PRIM_TRI_SMOOTH => {
                let is_smooth = (words[pb] & 3) == PRIM_TRI_SMOOTH;
                if is_smooth {
                    smooth_tri_prims += 1;
                    let s_idx = usize::try_from(words[pb + 10])
                        .map_err(|_| format!("WBVH2 smooth tri {p} negative smooth_idx"))?;
                    if s_idx >= smooth_count || smooth_off + (s_idx + 1) * WBVH2_SMOOTH_WORDS > words.len() {
                        return Err(format!("WBVH2 smooth tri {p} smooth_idx {s_idx} OOB"));
                    }
                } else {
                    tri_prims += 1;
                }
                let e1 = [i64::from(words[pb + 4]), i64::from(words[pb + 5]), i64::from(words[pb + 6])];
                let e2 = [i64::from(words[pb + 7]), i64::from(words[pb + 8]), i64::from(words[pb + 9])];
                let cx = e1[1] * e2[2] - e1[2] * e2[1];
                let cy = e1[2] * e2[0] - e1[0] * e2[2];
                let cz = e1[0] * e2[1] - e1[1] * e2[0];
                if cx == 0 && cy == 0 && cz == 0 {
                    return Err(format!("WBVH2 tri {p} degenerate"));
                }
            }
            PRIM_CAPSULE => {
                capsule_prims += 1;
                if words[pb + 7] <= 0 || words[pb + 8] <= 0 {
                    return Err(format!("WBVH2 capsule {p} non-positive radius"));
                }
            }
            PRIM_BRICK_4X4X4 => {
                brick_prims += 1;
                if words[pb + 4] <= 0 || (words[pb + 5] == 0 && words[pb + 6] == 0) {
                    return Err(format!("WBVH2 brick {p} invalid"));
                }
            }
            other => return Err(format!("WBVH2 unknown prim kind {other}")),
        }
    }
    for k in 0..inst_count {
        let ib = inst_off + k * WBVH1_INST_WORDS;
        let br = usize::try_from(words[ib]).map_err(|_| format!("WBVH2 inst {k} bad blas_root"))?;
        if br >= node_count {
            return Err(format!("WBVH2 inst {k} blas_root {br} OOB"));
        }
    }

    let bytes = i32_words_to_le_bytes(words);
    Ok(Wbvh2Audit {
        total_words: words.len(),
        total_bytes: bytes.len(),
        node_count,
        prim_count,
        inst_count,
        smooth_count,
        bank0_root,
        bank1_root,
        tri_prims,
        smooth_tri_prims,
        capsule_prims,
        brick_prims,
        sha256: sha256_hex(&bytes),
    })
}

#[inline]
fn ray_aabb_hit_q12_v2(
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
            (i128::from(bmin[a] - o[a]) << 12, i128::from(bmax[a] - o[a]) << 12, i128::from(d[a]))
        } else {
            (i128::from(o[a] - bmax[a]) << 12, i128::from(o[a] - bmin[a]) << 12, i128::from(-d[a]))
        };
        if n0 * lo_den > lo_num * den {
            lo_num = n0;
            lo_den = den;
        }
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
#[allow(clippy::too_many_arguments)]
fn intersect_tri_or_smooth_q12(
    words: &[i32],
    smooth_off: usize,
    smooth_count: usize,
    o: [i64; 3],
    d: [i64; 3],
    prim: &[i32],
    t_min_q8: i32,
    t_best_q8: i32,
    enforce_backface_cull: bool,
) -> Option<(i32, [i32; 3], i32, i32)> {
    let is_smooth = (prim[0] & 3) == PRIM_TRI_SMOOTH;
    let double_sided = ((prim[0] >> 16) & 1) != 0;
    let v0 = [i64::from(prim[1]), i64::from(prim[2]), i64::from(prim[3])];
    let e1 = [i64::from(prim[4]), i64::from(prim[5]), i64::from(prim[6])];
    let e2 = [i64::from(prim[7]), i64::from(prim[8]), i64::from(prim[9])];

    let px = i128::from(d[1]) * i128::from(e2[2]) - i128::from(d[2]) * i128::from(e2[1]);
    let py = i128::from(d[2]) * i128::from(e2[0]) - i128::from(d[0]) * i128::from(e2[2]);
    let pz = i128::from(d[0]) * i128::from(e2[1]) - i128::from(d[1]) * i128::from(e2[0]);
    let det = i128::from(e1[0]) * px + i128::from(e1[1]) * py + i128::from(e1[2]) * pz;
    if det == 0 {
        return None;
    }
    let tx = i128::from(o[0] - v0[0]);
    let ty = i128::from(o[1] - v0[1]);
    let tz = i128::from(o[2] - v0[2]);
    let u_num = tx * px + ty * py + tz * pz;
    let qx = ty * i128::from(e1[2]) - tz * i128::from(e1[1]);
    let qy = tz * i128::from(e1[0]) - tx * i128::from(e1[2]);
    let qz = tx * i128::from(e1[1]) - ty * i128::from(e1[0]);
    let v_num = i128::from(d[0]) * qx + i128::from(d[1]) * qy + i128::from(d[2]) * qz;
    let t_num = i128::from(e2[0]) * qx + i128::from(e2[1]) * qy + i128::from(e2[2]) * qz;

    if enforce_backface_cull && !double_sided && det < 0 {
        return None;
    }
    let (det_pos, u_p, v_p, t_p) = if det > 0 {
        (det, u_num, v_num, t_num)
    } else {
        (-det, -u_num, -v_num, -t_num)
    };
    if u_p < 0 || v_p < 0 || u_p + v_p > det_pos || t_p <= 0 {
        return None;
    }
    let t_q8 = ((t_p << 12) / det_pos) as i32;
    if t_q8 < t_min_q8 || t_q8 >= t_best_q8 {
        return None;
    }
    let u_q12 = ((u_p << 12) / det_pos).clamp(0, 4096) as i32;
    let v_q12 = ((v_p << 12) / det_pos).clamp(0, 4096) as i32;
    if !is_smooth {
        let mut n = unpack_n_q9(prim[10]);
        if double_sided {
            let dot = i64::from(n[0]) * d[0] + i64::from(n[1]) * d[1] + i64::from(n[2]) * d[2];
            if dot > 0 {
                n = [-n[0], -n[1], -n[2]];
            }
        }
        return Some((t_q8, n, u_q12, v_q12));
    }

    let s_idx = usize::try_from(prim[10]).ok()?;
    if s_idx >= smooth_count {
        return None;
    }
    let base = smooth_off + s_idx * WBVH2_SMOOTH_WORDS;
    if base + WBVH2_SMOOTH_WORDS > words.len() {
        return None;
    }
    let n0 = unpack_n_q9(words[base]);
    let n1 = unpack_n_q9(words[base + 1]);
    let n2 = unpack_n_q9(words[base + 2]);
    let (u0, v0_uv) = unpack_uv_q12(words[base + 3]);
    let (u1, v1_uv) = unpack_uv_q12(words[base + 4]);
    let (u2, v2_uv) = unpack_uv_q12(words[base + 5]);
    let w_q12 = (4096 - u_q12 - v_q12).max(0);
    let nx = i64::from(w_q12) * i64::from(n0[0]) + i64::from(u_q12) * i64::from(n1[0]) + i64::from(v_q12) * i64::from(n2[0]);
    let ny = i64::from(w_q12) * i64::from(n0[1]) + i64::from(u_q12) * i64::from(n1[1]) + i64::from(v_q12) * i64::from(n2[1]);
    let nz = i64::from(w_q12) * i64::from(n0[2]) + i64::from(u_q12) * i64::from(n1[2]) + i64::from(v_q12) * i64::from(n2[2]);
    let mut n = normalize_q9_int(nx, ny, nz);
    if double_sided {
        let dot = i64::from(n[0]) * d[0] + i64::from(n[1]) * d[1] + i64::from(n[2]) * d[2];
        if dot > 0 {
            n = [-n[0], -n[1], -n[2]];
        }
    }
    let tex_u = ((i64::from(w_q12) * i64::from(u0) + i64::from(u_q12) * i64::from(u1) + i64::from(v_q12) * i64::from(u2)) >> 12) as i32;
    let tex_v = ((i64::from(w_q12) * i64::from(v0_uv) + i64::from(u_q12) * i64::from(v1_uv) + i64::from(v_q12) * i64::from(v2_uv)) >> 12) as i32;
    Some((t_q8, n, tex_u, tex_v))
}

#[inline]
fn intersect_capsule_q12_v2(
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
    let d_dot_d = i128::from(d[0]) * i128::from(d[0]) + i128::from(d[1]) * i128::from(d[1]) + i128::from(d[2]) * i128::from(d[2]);
    let ba_dot_ba = i128::from(ba[0]) * i128::from(ba[0]) + i128::from(ba[1]) * i128::from(ba[1]) + i128::from(ba[2]) * i128::from(ba[2]);
    let d_dot_ba = i128::from(d[0]) * i128::from(ba[0]) + i128::from(d[1]) * i128::from(ba[1]) + i128::from(d[2]) * i128::from(ba[2]);
    let oa_dot_d = i128::from(oa[0]) * i128::from(d[0]) + i128::from(oa[1]) * i128::from(d[1]) + i128::from(oa[2]) * i128::from(d[2]);
    let oa_dot_ba = i128::from(oa[0]) * i128::from(ba[0]) + i128::from(oa[1]) * i128::from(ba[1]) + i128::from(oa[2]) * i128::from(ba[2]);
    if d_dot_d <= 0 {
        return None;
    }
    let denom = d_dot_d * ba_dot_ba - d_dot_ba * d_dot_ba;
    let (s_q12, t_approx_q8) = if ba_dot_ba == 0 || denom <= 0 {
        let t_q8 = ((-oa_dot_d << 12) / d_dot_d).clamp(i128::from(t_min_q8), i128::from(t_best_q8 - 1));
        (0i64, t_q8)
    } else {
        let s_num = d_dot_d * oa_dot_ba - d_dot_ba * oa_dot_d;
        let s_clamped = ((s_num << 12) / denom).clamp(0, 4096) as i64;
        let t_num = ((s_clamped as i128 * d_dot_ba) >> 12) - oa_dot_d;
        let t_q8 = (t_num << 12) / d_dot_d;
        (s_clamped, t_q8)
    };
    let s = s_q12;
    let c = [
        p0[0] + ((ba[0] * s) >> 12),
        p0[1] + ((ba[1] * s) >> 12),
        p0[2] + ((ba[2] * s) >> 12),
    ];
    let r = r0 + (((r1 - r0) * s) >> 12);
    let r2 = i128::from(r) * i128::from(r);
    let oc = [o[0] - c[0], o[1] - c[1], o[2] - c[2]];
    let b = i128::from(oc[0]) * i128::from(d[0]) + i128::from(oc[1]) * i128::from(d[1]) + i128::from(oc[2]) * i128::from(d[2]);
    let c_val = i128::from(oc[0]) * i128::from(oc[0]) + i128::from(oc[1]) * i128::from(oc[1]) + i128::from(oc[2]) * i128::from(oc[2]) - r2;
    let disc = b * b - d_dot_d * c_val;
    if disc < 0 {
        return None;
    }
    let root = crate::micro_geo_exporter::isqrt_u128(disc as u128) as i128;
    let t_q8 = (((-b - root) << 12) / d_dot_d) as i32;
    let hit_t = if t_q8 >= t_min_q8 && t_q8 < t_best_q8 {
        t_q8
    } else if t_approx_q8 >= i128::from(t_min_q8) && t_approx_q8 < i128::from(t_best_q8) && c_val <= 0 {
        t_approx_q8 as i32
    } else {
        return None;
    };
    let hp = [
        o[0] + ((d[0] * i64::from(hit_t)) >> 12),
        o[1] + ((d[1] * i64::from(hit_t)) >> 12),
        o[2] + ((d[2] * i64::from(hit_t)) >> 12),
    ];
    let n = normalize_q9_int(hp[0] - c[0], hp[1] - c[1], hp[2] - c[2]);
    Some((hit_t, n, s as i32, prim[9]))
}

#[inline]
fn intersect_brick_q12_v2(
    o: [i64; 3],
    d: [i64; 3],
    prim: &[i32],
    t_min_q8: i32,
    t_best_q8: i32,
) -> Option<(i32, [i32; 3], i32, i32)> {
    let bmin = [i64::from(prim[1]), i64::from(prim[2]), i64::from(prim[3])];
    let vs = i64::from(prim[4].max(1));
    let occ = (prim[5] as u32 as u64) | ((prim[6] as u32 as u64) << 32);
    if occ == 0 {
        return None;
    }
    let bmax = [bmin[0] + vs * 4, bmin[1] + vs * 4, bmin[2] + vs * 4];
    if !ray_aabb_hit_q12_v2(o, d, bmin, bmax, i64::from(t_min_q8), i64::from(t_best_q8)) {
        return None;
    }
    let mut best_t = t_best_q8;
    let mut best_m = 0i32;
    let mut best_face = 3i32;
    let mut found = false;
    let mut bits = occ;
    while bits != 0 {
        let m = bits.trailing_zeros();
        bits &= bits - 1;
        let vx = ((m & 1) | ((m >> 2) & 2)) as i64;
        let vy = (((m >> 1) & 1) | ((m >> 3) & 2)) as i64;
        let vz = (((m >> 2) & 1) | ((m >> 4) & 2)) as i64;
        let vmin = [bmin[0] + vx * vs, bmin[1] + vy * vs, bmin[2] + vz * vs];
        let vmax = [vmin[0] + vs, vmin[1] + vs, vmin[2] + vs];
        let mut lo_num = i128::from(t_min_q8);
        let mut lo_den = 1i128;
        let mut hi_num = i128::from(best_t);
        let mut hi_den = 1i128;
        let mut face = 3i32;
        let mut ok = true;
        for a in 0..3 {
            if d[a] == 0 {
                if o[a] < vmin[a] || o[a] > vmax[a] {
                    ok = false;
                    break;
                }
                continue;
            }
            let (n0, n1, den, f) = if d[a] > 0 {
                (i128::from(vmin[a] - o[a]) << 12, i128::from(vmax[a] - o[a]) << 12, i128::from(d[a]), (a as i32) * 2)
            } else {
                (i128::from(o[a] - vmax[a]) << 12, i128::from(o[a] - vmin[a]) << 12, i128::from(-d[a]), (a as i32) * 2 + 1)
            };
            if n0 * lo_den > lo_num * den {
                lo_num = n0;
                lo_den = den;
                face = f;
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
                best_m = m as i32;
                best_face = face;
                found = true;
            }
        }
    }
    if !found {
        return None;
    }
    let fnv: [i64; 3] = match best_face {
        0 => [-511, 0, 0],
        1 => [511, 0, 0],
        2 => [0, -511, 0],
        3 => [0, 511, 0],
        4 => [0, 0, -511],
        _ => [0, 0, 511],
    };
    let n = normalize_q9_int(fnv[0] * 3 + i64::from(prim[8]), fnv[1] * 3 + i64::from(prim[9]), fnv[2] * 3 + i64::from(prim[10]));
    Some((best_t, n, best_m, best_face))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn test_prim_v2(
    words: &[i32],
    smooth_off: usize,
    smooth_count: usize,
    o: [i64; 3],
    d: [i64; 3],
    prim: &[i32],
    t_min_q8: i32,
    t_best_q8: i32,
    enforce_backface_cull: bool,
) -> Option<(i32, [i32; 3], i32, i32)> {
    match prim[0] & 3 {
        PRIM_TRI | PRIM_TRI_SMOOTH => intersect_tri_or_smooth_q12(
            words,
            smooth_off,
            smooth_count,
            o,
            d,
            prim,
            t_min_q8,
            t_best_q8,
            enforce_backface_cull,
        ),
        PRIM_CAPSULE => intersect_capsule_q12_v2(o, d, prim, t_min_q8, t_best_q8),
        PRIM_BRICK_4X4X4 => intersect_brick_q12_v2(o, d, prim, t_min_q8, t_best_q8),
        _ => None,
    }
}

/// Exact pure-integer reference `bvh_trace_ext` (`#447`) returning `(fiber8, tlas_steps, max_blas_steps)`.
#[allow(clippy::too_many_arguments)]
pub fn wbvh2_trace_with_steps(
    words: &[i32],
    bank: i32,
    ox: i32,
    oy: i32,
    oz: i32,
    dx: i32,
    dy: i32,
    dz: i32,
    t_max: i32,
) -> ([i32; 8], usize, usize) {
    wbvh2_trace_with_steps_impl(words, bank, ox, oy, oz, dx, dy, dz, t_max, false)
}

/// Strict `BvhCode.lean:261` parity tracer enforcing single-sided backface culling (`!dbl && det < 0`).
#[allow(clippy::too_many_arguments)]
pub fn wbvh2_trace_with_steps_bvhcode_parity(
    words: &[i32],
    bank: i32,
    ox: i32,
    oy: i32,
    oz: i32,
    dx: i32,
    dy: i32,
    dz: i32,
    t_max: i32,
) -> ([i32; 8], usize, usize) {
    wbvh2_trace_with_steps_impl(words, bank, ox, oy, oz, dx, dy, dz, t_max, true)
}

#[allow(clippy::too_many_arguments)]
fn wbvh2_trace_with_steps_impl(
    words: &[i32],
    bank: i32,
    ox: i32,
    oy: i32,
    oz: i32,
    dx: i32,
    dy: i32,
    dz: i32,
    t_max: i32,
    enforce_backface_cull: bool,
) -> ([i32; 8], usize, usize) {
    let miss = [-1, -1, -1, 0, pack_n_q9(0, 511, 0), 0, 0, 0];
    if words.len() < WBVH2_HEADER_WORDS || words[0] != WBVH2_MAGIC || words[1] != WBVH2_VERSION || t_max <= 0 {
        return (miss, 0, 0);
    }
    let node_count = words[2] as usize;
    let prim_count = words[3] as usize;
    let node_off = words[4] as usize;
    let prim_off = words[5] as usize;
    let inst_off = words[6] as usize;
    let inst_count = words[7] as usize;
    let smooth_off = words[8] as usize;
    let smooth_count = words[9] as usize;
    let root = match bank {
        0 => words[10],
        1 => words[11],
        _ => return (miss, 0, 0),
    };
    if root < 0 || (root as usize) >= node_count {
        return (miss, 0, 0);
    }

    let o_w = [i64::from(ox), i64::from(oy), i64::from(oz)];
    let d_w = [i64::from(dx), i64::from(dy), i64::from(dz)];
    let t_min = 1i32;
    let mut best_t = t_max + 1;
    let mut best = miss;
    let mut cur = root;
    let mut steps = 0usize;
    let mut max_blas_steps = 0usize;

    while cur >= 0 && (cur as usize) < node_count && steps < WBVH2_STEP_CAP {
        steps += 1;
        let nb = node_off + (cur as usize) * WBVH1_NODE_WORDS;
        let bmin = [i64::from(words[nb]), i64::from(words[nb + 1]), i64::from(words[nb + 2])];
        let bmax = [i64::from(words[nb + 3]), i64::from(words[nb + 4]), i64::from(words[nb + 5])];
        let miss_next = words[nb + 6];
        let leaf_info = words[nb + 7];
        if !ray_aabb_hit_q12_v2(o_w, d_w, bmin, bmax, i64::from(t_min), i64::from(best_t - 1)) {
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
                if let Some((t_hit, n_q9, u, v)) = test_prim_v2(words, smooth_off, smooth_count, o_w, d_w, prim, t_min, best_t, enforce_backface_cull) {
                    best_t = t_hit;
                    let mat_id = (prim[0] >> 2) & 0x3FFF;
                    let flags = (prim[0] >> 16) & 0xFFFF;
                    best = [t_hit, p_idx as i32, -1, mat_id | (flags << 16), pack_n_q9(n_q9[0], n_q9[1], n_q9[2]), prim[11], u, v];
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
                while bcur >= 0 && (bcur as usize) < node_count && bsteps < WBVH2_STEP_CAP {
                    bsteps += 1;
                    let bnb = node_off + (bcur as usize) * WBVH1_NODE_WORDS;
                    let bbmin = [i64::from(words[bnb]), i64::from(words[bnb + 1]), i64::from(words[bnb + 2])];
                    let bbmax = [i64::from(words[bnb + 3]), i64::from(words[bnb + 4]), i64::from(words[bnb + 5])];
                    let bmiss = words[bnb + 6];
                    let bleaf = words[bnb + 7];
                    if !ray_aabb_hit_q12_v2(o_loc, d_loc, bbmin, bbmax, i64::from(t_min), i64::from(best_t - 1)) {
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
                        if let Some((t_hit, n_loc, u, v)) = test_prim_v2(words, smooth_off, smooth_count, o_loc, d_loc, prim, t_min, best_t, enforce_backface_cull) {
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
                    bcur = bmiss;
                }
                max_blas_steps = max_blas_steps.max(bsteps);
            }
        }
        cur = miss_next;
    }
    (best, steps, max_blas_steps)
}

#[allow(clippy::too_many_arguments)]
pub fn wbvh2_occluded(
    words: &[i32],
    bank: i32,
    ox: i32,
    oy: i32,
    oz: i32,
    dx: i32,
    dy: i32,
    dz: i32,
    t_max: i32,
) -> i32 {
    if t_max < 2 {
        return 0;
    }
    let (h, _, _) = wbvh2_trace_with_steps(words, bank, ox, oy, oz, dx, dy, dz, t_max);
    if h[0] >= 2 && h[0] <= t_max { 1 } else { 0 }
}

// ============================================================================
// Locked `#447` `WPBR1` Binary Atlas Builder, Validator & Pure-Int Bilinear Reference
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Wpbr1Audit {
    pub slot_count: usize,
    pub tex_dim: usize,
    pub planes_per_slot: usize,
    pub total_texels: usize,
    pub total_words: usize,
    pub total_bytes: usize,
    pub sha256: String,
}

/// Build a locked `#447` interleaved `WPBR1` binary atlas (`8 × 512×512 × 2 × u32`).
pub fn build_wpbr1_atlas(surfaces: &[MeasuredPbrSurfaceV7]) -> Result<(Vec<u32>, Wpbr1Audit), String> {
    if surfaces.is_empty() {
        return Err("WPBR1 requires at least 1 surface".into());
    }
    let tex_dim = surfaces[0].side;
    if !tex_dim.is_power_of_two() || tex_dim < 16 {
        return Err(format!("WPBR1 tex_dim {tex_dim} must be power-of-two >= 16"));
    }
    let texels_per_slot = tex_dim * tex_dim;
    for s in surfaces {
        if s.side != tex_dim || s.base_words.len() != texels_per_slot || s.detail_words.len() != texels_per_slot {
            return Err(format!("WPBR1 surface {} dimension mismatch", s.slot_name));
        }
    }
    let slot_count = surfaces.len();
    let total_texels = slot_count * texels_per_slot;
    let total_words = WPBR1_HEADER_WORDS + total_texels * WPBR1_PLANES_PER_SLOT;
    let mut words = Vec::with_capacity(total_words);
    // Locked #447 header (8 words)
    words.push(WPBR1_MAGIC);
    words.push(WPBR1_VERSION);
    words.push(slot_count as u32);
    words.push(tex_dim as u32);
    words.push(WPBR1_PLANES_PER_SLOT as u32);
    words.push(WPBR1_HEADER_WORDS as u32);
    words.push(total_texels as u32);
    words.push(0u32);
    // Interleaved `(base, detail)` payload: word = 8 + (slot*dim*dim + ty*dim + tx)*2 + plane
    for s in surfaces {
        for i in 0..texels_per_slot {
            words.push(s.base_words[i]);
            words.push(s.detail_words[i]);
        }
    }
    let audit = validate_wpbr1(&words)?;
    Ok((words, audit))
}

/// Fail-closed validator for locked `#447` `WPBR1` buffers.
pub fn validate_wpbr1(words: &[u32]) -> Result<Wpbr1Audit, String> {
    if words.len() < WPBR1_HEADER_WORDS {
        return Err("WPBR1 truncated header".into());
    }
    if words[0] != WPBR1_MAGIC {
        return Err(format!("invalid WPBR1 magic: 0x{:08x}", words[0]));
    }
    if words[1] != WPBR1_VERSION {
        return Err(format!("unsupported WPBR1 version {}", words[1]));
    }
    let slot_count = words[2] as usize;
    let tex_dim = words[3] as usize;
    let planes_per_slot = words[4] as usize;
    let data_off = words[5] as usize;
    let total_texels = words[6] as usize;
    if slot_count == 0 || !tex_dim.is_power_of_two() || planes_per_slot != 2 || data_off != WPBR1_HEADER_WORDS {
        return Err("WPBR1 invalid header dimensions".into());
    }
    if total_texels != slot_count * tex_dim * tex_dim {
        return Err("WPBR1 total_texels mismatch".into());
    }
    let expected_words = data_off + total_texels * planes_per_slot;
    if words.len() != expected_words {
        return Err(format!("WPBR1 word length {} != expected {expected_words}", words.len()));
    }
    let bytes = u32_words_to_le_bytes(words);
    Ok(Wpbr1Audit {
        slot_count,
        tex_dim,
        planes_per_slot,
        total_texels,
        total_words: words.len(),
        total_bytes: bytes.len(),
        sha256: sha256_hex(&bytes),
    })
}

/// Exact pure-integer 4-tap bilinear reference `tex_bilerp_rgba` matching `#442`/`#447` bit-for-bit!
pub fn wpbr1_tex_bilerp_rgba(words: &[u32], slot: i32, plane: i32, u_q12: i32, v_q12: i32) -> i32 {
    if words.len() < WPBR1_HEADER_WORDS || words[0] != WPBR1_MAGIC || words[1] != WPBR1_VERSION {
        return 0;
    }
    let slot_count = words[2] as i32;
    let tex_dim = words[3] as i32;
    let planes = words[4] as i32;
    let data_off = words[5] as usize;
    if slot < 0 || slot >= slot_count || plane < 0 || plane >= planes || tex_dim <= 0 {
        return 0;
    }
    let mask = tex_dim - 1;
    let fx = (u_q12 & 4095) * tex_dim;
    let fy = (v_q12 & 4095) * tex_dim;
    let x0 = (fx >> 12) & mask;
    let y0 = (fy >> 12) & mask;
    let x1 = (x0 + 1) & mask;
    let y1 = (y0 + 1) & mask;
    let wx = (fx >> 4) & 255;
    let wy = (fy >> 4) & 255;
    let w00 = ((256 - wx) * (256 - wy)) as u32;
    let w10 = (wx * (256 - wy)) as u32;
    let w01 = ((256 - wx) * wy) as u32;
    let w11 = (wx * wy) as u32;

    let slot_base = (slot as usize) * (tex_dim as usize) * (tex_dim as usize);
    let read_px = |x: i32, y: i32| -> u32 {
        let idx = data_off + (slot_base + (y as usize) * (tex_dim as usize) + (x as usize)) * (planes as usize) + (plane as usize);
        words.get(idx).copied().unwrap_or(0)
    };
    let p00 = read_px(x0, y0);
    let p10 = read_px(x1, y0);
    let p01 = read_px(x0, y1);
    let p11 = read_px(x1, y1);

    let mut out = 0u32;
    for ch in 0..4u32 {
        let sh = ch * 8;
        let c00 = (p00 >> sh) & 255;
        let c10 = (p10 >> sh) & 255;
        let c01 = (p01 >> sh) & 255;
        let c11 = (p11 >> sh) & 255;
        let v = ((c00 * w00 + c10 * w10 + c01 * w01 + c11 * w11 + 32768) >> 16) & 255;
        out |= v << sh;
    }
    out as i32
}

/// Load all 8 real Poly Haven 1K CC0-1.0 PBR texture sets at `tile_side × tile_side` (`512×512`).
pub fn load_polyhaven_wpbr1_atlas(
    cache_dir: &Path,
    tile_side: usize,
) -> Result<(Vec<MeasuredPbrSurfaceV7>, Vec<u32>, Wpbr1Audit), String> {
    let tex_root = cache_dir.join("textures");
    let mut surfaces = Vec::with_capacity(WPBR1_SLOT_NAMES.len());
    for slot_name in WPBR1_SLOT_NAMES {
        surfaces.push(decode_polyhaven_pbr_surface_v7(slot_name, &tex_root.join(slot_name), tile_side)?);
    }
    let (words, audit) = build_wpbr1_atlas(&surfaces)?;
    Ok((surfaces, words, audit))
}

/// Deterministic offline synthetic 8-material `WPBR1` atlas (`64×64` or `128×128`) for zero-network CI tests.
pub fn build_offline_wpbr1_atlas(tile_side: usize) -> Result<(Vec<MeasuredPbrSurfaceV7>, Vec<u32>, Wpbr1Audit), String> {
    let palettes: [([u8; 3], u8); 8] = [
        ([128, 124, 118], 184), // 0: slab_tiles
        ([96, 66, 42], 118),    // 1: oak_wood_planks
        ([102, 98, 92], 158),   // 2: river_small_rocks
        ([68, 76, 44], 224),    // 3: moss_wood
        ([78, 62, 48], 228),    // 4: conifer_bark
        ([116, 118, 112], 204), // 5: granite_rock
        ([74, 88, 46], 232),    // 6: meadow_grass_soil
        ([118, 86, 56], 152),   // 7: cedar_slats
    ];
    let mut surfaces = Vec::with_capacity(8);
    for (si, &(rgb, rough)) in palettes.iter().enumerate() {
        let mut base = Vec::with_capacity(tile_side * tile_side);
        let mut det = Vec::with_capacity(tile_side * tile_side);
        for y in 0..tile_side {
            for x in 0..tile_side {
                let h = ((x.wrapping_mul(374761393) ^ y.wrapping_mul(668265263) ^ (si * 97)) >> 19) & 31;
                let dv = (h as i32) - 16;
                let r = (i32::from(rgb[0]) + dv).clamp(16, 240) as u8;
                let g = (i32::from(rgb[1]) + dv).clamp(16, 240) as u8;
                let b = (i32::from(rgb[2]) + dv).clamp(16, 240) as u8;
                let ro = (i32::from(rough) + (dv >> 1)).clamp(32, 248) as u8;
                let nx = (128 + (dv >> 1)).clamp(64, 192) as u8;
                let ny = (128 - (dv >> 1)).clamp(64, 192) as u8;
                let ao = (212 + (dv >> 1)).clamp(128, 255) as u8;
                let ht = (128 + dv * 2).clamp(16, 240) as u8;
                base.push(u32::from(r) | (u32::from(g) << 8) | (u32::from(b) << 16) | (u32::from(ro) << 24));
                det.push(u32::from(nx) | (u32::from(ny) << 8) | (u32::from(ao) << 16) | (u32::from(ht) << 24));
            }
        }
        surfaces.push(MeasuredPbrSurfaceV7 {
            slot_name: WPBR1_SLOT_NAMES[si].to_string(),
            asset: format!("offline_{}", WPBR1_SLOT_NAMES[si]),
            license: "CC0-1.0".to_string(),
            source_url: format!("https://polyhaven.com/a/{}", WPBR1_SLOT_NAMES[si]),
            side: tile_side,
            diffuse_sha256: "0".repeat(64),
            normal_sha256: "0".repeat(64),
            rough_sha256: "0".repeat(64),
            ao_sha256: "0".repeat(64),
            disp_sha256: "0".repeat(64),
            mean_rgb: rgb,
            mean_roughness: rough,
            mean_ao: 212,
            base_words: base,
            detail_words: det,
        });
    }
    let (words, audit) = build_wpbr1_atlas(&surfaces)?;
    Ok((surfaces, words, audit))
}

// ============================================================================
// High-Poly Smooth-Normal Poly Haven Scan Ingestion (`PRIM_TRI_SMOOTH`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct ExternalScanCatalog {
    pub boulder: (TriMesh3D, GltfScanProvenance),
    pub cobble: (TriMesh3D, GltfScanProvenance),
    pub moss_rock: (TriMesh3D, GltfScanProvenance),
    pub fern: (TriMesh3D, GltfScanProvenance),
    pub root_cluster: (TriMesh3D, GltfScanProvenance),
    pub dry_branch: (TriMesh3D, GltfScanProvenance),
}

impl ExternalScanCatalog {
    /// Load all 6 real Poly Haven CC0-1.0 3D photogrammetry scans at high-poly smooth-normal
    /// resolution (`~900–2,000` triangles each — killing all low-poly rock/prop faceting!).
    pub fn load_high_poly_from_cache(cache_dir: &Path) -> Result<Self, String> {
        let models = cache_dir.join("models");
        let load_one = |asset: &str, grid_res: usize, ground_zero: bool| -> Result<(TriMesh3D, GltfScanProvenance), String> {
            let p = models.join(asset).join(format!("{asset}_1k.gltf"));
            let (raw, prov) = parse_gltf_dir_mesh(asset, &p, 0, None)?;
            let dec = decimate_mesh_vertex_clustering(&raw, grid_res, true, ground_zero)?;
            Ok((dec, prov))
        };
        Ok(Self {
            boulder: load_one("boulder_01", 20, true)?,
            cobble: load_one("stone_01", 15, false)?,
            moss_rock: load_one("rock_moss_set_01", 18, true)?,
            fern: load_one("fern_02", 20, true)?,
            root_cluster: load_one("root_cluster_01", 18, true)?,
            dry_branch: load_one("dry_branches_medium_01", 18, false)?,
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

/// Convert a `TriMesh3D` directly into smooth-normal UV-mapped `PRIM_TRI_SMOOTH` primitives
/// with seamless cylindrical/triplanar fallback whenever a decimated triangle crosses a UV seam!

pub fn mesh_to_smooth_wbvh2_prims(
    mesh: &TriMesh3D,
    local_scale: f64,
    uv_tile_scale: f64,
    mat_id: u16,
    flags: u16,
    albedo_scale_q8: [u16; 3],
    roughness_bias: i16,
) -> Result<Vec<Wbvh2Prim>, String> {
    let mut prims = Vec::with_capacity(mesh.indices.len());
    let to_n = |n: [f64; 3]| -> [i32; 3] {
        normalize_q9_int(
            (n[0] * 4096.0).round() as i64,
            (n[1] * 4096.0).round() as i64,
            (n[2] * 4096.0).round() as i64,
        )
    };
    for &[i0, i1, i2] in &mesh.indices {
        let a = i0 as usize;
        let b = i1 as usize;
        let c = i2 as usize;
        let p0 = mesh.positions[a];
        let p1 = mesh.positions[b];
        let p2 = mesh.positions[c];
        let v0 = [(p0[0] * local_scale).round() as i32, (p0[1] * local_scale).round() as i32, (p0[2] * local_scale).round() as i32];
        let v1 = [(p1[0] * local_scale).round() as i32, (p1[1] * local_scale).round() as i32, (p1[2] * local_scale).round() as i32];
        let v2 = [(p2[0] * local_scale).round() as i32, (p2[1] * local_scale).round() as i32, (p2[2] * local_scale).round() as i32];
        let n0 = to_n(mesh.normals[a]);
        let n1 = to_n(mesh.normals[b]);
        let n2 = to_n(mesh.normals[c]);

        let ua = mesh.uvs[a];
        let ub = mesh.uvs[b];
        let uc = mesh.uvs[c];
        let seam_jump = (ua[0] - ub[0]).abs() > 0.42
            || (ub[0] - uc[0]).abs() > 0.42
            || (uc[0] - ua[0]).abs() > 0.42
            || (ua[1] - ub[1]).abs() > 0.42
            || (ub[1] - uc[1]).abs() > 0.42
            || (uc[1] - ua[1]).abs() > 0.42;
        let (uv0, uv1, uv2) = if !seam_jump {
            (
                [(ua[0] * uv_tile_scale * 4096.0).round() as i32, (ua[1] * uv_tile_scale * 4096.0).round() as i32],
                [(ub[0] * uv_tile_scale * 4096.0).round() as i32, (ub[1] * uv_tile_scale * 4096.0).round() as i32],
                [(uc[0] * uv_tile_scale * 4096.0).round() as i32, (uc[1] * uv_tile_scale * 4096.0).round() as i32],
            )
        } else {
            let nx = (mesh.normals[a][0] + mesh.normals[b][0] + mesh.normals[c][0]).abs();
            let ny = (mesh.normals[a][1] + mesh.normals[b][1] + mesh.normals[c][1]).abs();
            let nz = (mesh.normals[a][2] + mesh.normals[b][2] + mesh.normals[c][2]).abs();
            let proj = |p: [f64; 3]| -> [i32; 2] {
                let (u, v) = if ny >= nx && ny >= nz {
                    (p[0], p[2])
                } else if nx >= nz {
                    (p[2], p[1])
                } else {
                    (p[0], p[1])
                };
                [(u * 0.65 * uv_tile_scale * 4096.0).round() as i32, (v * 0.65 * uv_tile_scale * 4096.0).round() as i32]
            };
            (proj(p0), proj(p1), proj(p2))
        };

        let raw_r = (u16::from(mesh.colors[a][0]) + u16::from(mesh.colors[b][0]) + u16::from(mesh.colors[c][0])) / 3;
        let raw_g = (u16::from(mesh.colors[a][1]) + u16::from(mesh.colors[b][1]) + u16::from(mesh.colors[c][1])) / 3;
        let raw_b = (u16::from(mesh.colors[a][2]) + u16::from(mesh.colors[b][2]) + u16::from(mesh.colors[c][2])) / 3;
        let col = [
            ((u32::from(raw_r) * u32::from(albedo_scale_q8[0])) >> 8).min(248) as u8,
            ((u32::from(raw_g) * u32::from(albedo_scale_q8[1])) >> 8).min(248) as u8,
            ((u32::from(raw_b) * u32::from(albedo_scale_q8[2])) >> 8).min(248) as u8,
        ];
        let raw_ro = ((u16::from(mesh.roughness[a]) + u16::from(mesh.roughness[b]) + u16::from(mesh.roughness[c])) / 3) as i16;
        let rough = (raw_ro + roughness_bias).clamp(24, 248) as u8;
        if let Some(tri) = Wbvh2Prim::smooth_triangle_raw(
            v0, v1, v2, n0, n1, n2, uv0, uv1, uv2, mat_id, flags, col, rough, true,
        ) {
            prims.push(tri);
        }
    }
    if prims.is_empty() {
        return Err("smooth v8 mesh produced zero WBVH2 triangles".into());
    }
    Ok(prims)
}

// ============================================================================
// Smooth-Normal Architectural & Botanical Geometry Builders (`PRIM_TRI_SMOOTH`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatalogMaterialId {
    DefaultStone = 0,        // WPBR1 slot 0: calibrated dark wet charcoal split-slate flagstones
    AlderBark = 1,           // WPBR1 slot 4: conifer_bark
    AlderLeaf = 2,           // foliage SSS (deep desaturated PNW olive-sage)
    SpruceBark = 3,          // WPBR1 slot 4: conifer_bark
    SpruceNeedle = 4,        // foliage SSS (deep desaturated PNW Sitka spruce / Douglas fir pine)
    RiverCobble = 5,         // WPBR1 slot 2: river_small_rocks
    GraniteBoulder = 6,      // WPBR1 slot 5: granite_rock
    SwordFern = 7,           // foliage SSS (deep desaturated PNW sword fern)
    RiparianSedge = 8,       // foliage SSS (muted PNW olive sedge — NEVER touching conifer trunks!)
    ConiferDuff = 9,         // WPBR1 slot 3/6: damp umber conifer needle duff under all canopies
    ExposedRootWrack = 10,   // WPBR1 slot 3: moss_wood (tangled undercut roots & upturned root balls)
    RiparianMoss = 11,       // WPBR1 slot 3: moss_wood (thick damp olive-moss pillows)
    StudyOakDesk = 12,       // WPBR1 slot 1: high-frequency smoked oak grain along U=X
    StudyBrass = 13,         // satin antique turned brass (lamp base/gooseneck/finial, armillary rings)
    StudyDarkBronze = 14,    // brushed satin dark architectural bronze desk legs + stretcher
    StudyLampShade = 15,     // smooth 48-seg flared emerald-glass shade
    StudyLampDiffuser = 16,  // warm frosted inner glass diffuser dome at (-138, 304, 229)
    StudyPaperFolio = 17,    // beveled cotton survey folio & 4-tier paper stack
    StudyLeather = 18,       // walnut-leather journal & folio spine
    StudyAstrolabeGlass = 19,// smooth frosted amber celestial core sphere
    CedarSlats = 20,         // WPBR1 slot 7: cedar_slats
    NurseLogWood = 21,       // WPBR1 slot 3: rotting mossy nurse logs & decaying fallen trunks
    StandingSnagBark = 22,   // WPBR1 slot 4: weathered silver-brown standing dead snags & logjams
    UnderstoryShrubLeaf = 23,// foliage SSS + waxy GGX (vine-maple & salal dense understory shrubs)
    ErodedBankSoil = 24,     // WPBR1 slot 6: undercut eroded damp riverbank earth & cutbanks
    SaplingNeedle = 25,      // foliage SSS + waxy GGX (young saplings on nurse logs & windfall gaps)
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

#[inline]
fn vnoise_periodic_f64(u: f64, v: f64, period_u: i32, period_v: i32, seed: u32) -> f64 {
    let x = u.rem_euclid(f64::from(period_u));
    let y = v.rem_euclid(f64::from(period_v));
    let ix0 = x.floor() as i32;
    let iy0 = y.floor() as i32;
    let ix1 = (ix0 + 1) % period_u;
    let iy1 = (iy0 + 1) % period_v;
    let fx = x - f64::from(ix0);
    let fy = y - f64::from(iy0);
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let h = |gx: i32, gy: i32| -> f64 {
        let key = (gx as u32)
            .wrapping_mul(374_761_393)
            ^ (gy as u32).wrapping_mul(668_265_263)
            ^ seed;
        f64::from(hash_u32(key) & 0xFFFF) / 65535.0
    };
    let n00 = h(ix0, iy0);
    let n10 = h(ix1, iy0);
    let n01 = h(ix0, iy1);
    let n11 = h(ix1, iy1);
    let nx0 = n00 + (n10 - n00) * sx;
    let nx1 = n01 + (n11 - n01) * sx;
    nx0 + (nx1 - nx0) * sy
}

#[inline]
fn recompute_surface_means(s: &mut MeasuredPbrSurfaceV7) {
    let n = s.base_words.len().max(1) as u64;
    let (mut sr, mut sg, mut sb, mut sro, mut sao) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for (&b, &d) in s.base_words.iter().zip(s.detail_words.iter()) {
        sr += u64::from(b & 255);
        sg += u64::from((b >> 8) & 255);
        sb += u64::from((b >> 16) & 255);
        sro += u64::from((b >> 24) & 255);
        sao += u64::from((d >> 16) & 255);
    }
    s.mean_rgb = [(sr / n) as u8, (sg / n) as u8, (sb / n) as u8];
    s.mean_roughness = (sro / n) as u8;
    s.mean_ao = (sao / n) as u8;
}

// ============================================================================
// 1. Calibrated `512×512 × 8` `WPBR1` PBR Atlas (Real Poly Haven CC0-1.0)
// ============================================================================

/// Physically calibrate real Poly Haven CC0-1.0 5-map PBR textures for Northlight `v8`:
/// - Slot `0` (`slab_tiles`): dark wet charcoal split-slate flagstones + deep dark damp recessed mortar
///   (ELIMINATES bright orange giraffe grout while preserving 100% real Poly Haven slab micro-relief!).
/// - Slot `1` (`oak_wood_planks`): crisp high-frequency directional smoked-oak wood-grain fibers along
///   `U = X`, open oak pores, micro-bevel plank seams, and hand-rubbed satin oil patina.
/// - Slot `2..5, 7`: cool PNW basalt river cobbles, deep Olympic damp moss/nurse-log bark, furrowed
///   Sitka spruce/Douglas fir bark, Cascade granodiorite, and sharpened Scandinavian western red cedar.

fn calibrate_base_pbr_surfaces(surfaces: &mut [MeasuredPbrSurfaceV7]) {
    for (slot_idx, surf) in surfaces.iter_mut().enumerate() {
        let side = surf.side;
        if side == 0 || surf.base_words.len() != side * side {
            continue;
        }
        let inv_side = 1.0 / (side as f64);

        match slot_idx {
            // Slot 0: Dark Wet Charcoal Split-Slate Flagstones + Deep Dark Damp Mortar (ZERO orange!)
            0 => {
                for y in 0..side {
                    for x in 0..side {
                        let idx = y * side + x;
                        let bw = surf.base_words[idx];
                        let dw = surf.detail_words[idx];
                        let r = (bw & 255) as f64;
                        let g = ((bw >> 8) & 255) as f64;
                        let b = ((bw >> 16) & 255) as f64;
                        let ro = ((bw >> 24) & 255) as f64;
                        let tnx = ((dw & 255) as i32) - 128;
                        let tny = (((dw >> 8) & 255) as i32) - 128;
                        let ao = ((dw >> 16) & 255) as f64;
                        let h = ((dw >> 24) & 255) as f64;

                        // Detect Poly Haven crazy-paving orange/tan mortar seams via height, AO, & warm chroma!
                        let warm_chroma = (r - b).max(0.0);
                        let mortar_h = ((124.0 - h) / 48.0).clamp(0.0, 1.0);
                        let mortar_ao = ((188.0 - ao) / 64.0).clamp(0.0, 1.0);
                        let mortar_c = ((warm_chroma - 9.0) / 14.0).clamp(0.0, 1.0);
                        let mortar_mask = mortar_c.max(mortar_h * 0.85 + mortar_ao * 0.45).clamp(0.0, 1.0);

                        // Cool dark charcoal split-slate rock face preserving Poly Haven cleavage micro-variation
                        let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                        let micro_cleave = vnoise_periodic_f64(
                            (x as f64) * inv_side * 16.0,
                            (y as f64) * inv_side * 48.0,
                            16,
                            48,
                            0x51A7_E001,
                        );
                        let slate_v = (36.0 + luma * 0.34 + (micro_cleave - 0.5) * 14.0).clamp(32.0, 82.0);
                        let slate_r = slate_v * 0.94;
                        let slate_g = slate_v * 0.98;
                        let slate_b = slate_v * 1.08;
                        let slate_ro = (94.0 + (ro - 84.0) * 0.55 + (0.5 - micro_cleave) * 26.0).clamp(76.0, 152.0);

                        // Deep dark wet recessed charcoal mortar (cool neutral-dark, ZERO orange!)
                        let mort_v = (16.0 + luma * 0.08 + (micro_cleave - 0.5) * 6.0).clamp(13.0, 26.0);
                        let mort_r = mort_v * 0.96;
                        let mort_g = mort_v * 0.99;
                        let mort_b = mort_v * 1.05;
                        let mort_ro = 186.0 + (micro_cleave - 0.5) * 24.0;

                        let out_r = (slate_r * (1.0 - mortar_mask) + mort_r * mortar_mask).round().clamp(12.0, 92.0) as u32;
                        let out_g = (slate_g * (1.0 - mortar_mask) + mort_g * mortar_mask).round().clamp(12.0, 96.0) as u32;
                        let out_b = (slate_b * (1.0 - mortar_mask) + mort_b * mortar_mask).round().clamp(13.0, 104.0) as u32;
                        let out_ro = (slate_ro * (1.0 - mortar_mask) + mort_ro * mortar_mask).round().clamp(68.0, 224.0) as u32;
                        let out_ao = (ao * (1.0 - 0.52 * mortar_mask)).round().clamp(48.0, 250.0) as u32;
                        let out_h = (h * (1.0 - 0.58 * mortar_mask)).round().clamp(18.0, 250.0) as u32;
                        let out_tnx = (((tnx as f64) * 1.22).round() as i32).clamp(-127, 127);
                        let out_tny = (((tny as f64) * 1.22 + (micro_cleave - 0.5) * 14.0).round() as i32).clamp(-127, 127);

                        surf.base_words[idx] = out_r | (out_g << 8) | (out_b << 16) | (out_ro << 24);
                        surf.detail_words[idx] = ((out_tnx + 128) as u32)
                            | (((out_tny + 128) as u32) << 8)
                            | (out_ao << 16)
                            | (out_h << 24);
                    }
                }
            }

            // Slot 1: Crisp High-Frequency Directional Smoked-Oak Grain Along U=X + Open Pores + Warm Oil Patina!
            1 => {
                // Compute gentle macro luminance from real Poly Haven oak_wood_planks (keeping provenance!)
                let mut macro_luma = vec![0.5f64; side * side];
                for y in 0..side {
                    for x in 0..side {
                        let bw = surf.base_words[y * side + x];
                        let l = (0.30 * f64::from(bw & 255)
                            + 0.59 * f64::from((bw >> 8) & 255)
                            + 0.11 * f64::from((bw >> 16) & 255))
                            / 255.0;
                        macro_luma[y * side + x] = l;
                    }
                }
                for y in 0..side {
                    let vf = (y as f64) * inv_side;
                    // Subtle plank-to-plank warm/cool tone shift across 2 sub-bands in V
                    let band_id = if y < side / 2 { 0 } else { 1 };
                    let band_tone = if band_id == 0 { 1.03 } else { 0.94 };
                    // Crisp dark micro-bevel plank seam at V=0 and V=0.5
                    let d_seam = (y.min(side - y)).min(y.abs_diff(side / 2)) as f64;
                    let seam_mask = ((2.8 - d_seam) / 2.8).clamp(0.0, 1.0);

                    for x in 0..side {
                        let idx = y * side + x;
                        let uf = (x as f64) * inv_side;
                        let dw = surf.detail_words[idx];
                        let orig_tnx = ((dw & 255) as i32) - 128;
                        let orig_tny = (((dw >> 8) & 255) as i32) - 128;
                        let orig_ao = f64::from((dw >> 16) & 255);

                        // Anisotropic cathedral growth-ring warp stretched 8:1 along U=X!
                        let warp_lo = vnoise_periodic_f64(uf * 4.0, vf * 12.0, 4, 12, 0x0A40_1111 + band_id);
                        let warp_hi = vnoise_periodic_f64(uf * 12.0, vf * 48.0, 12, 48, 0x0A40_2222 + band_id);
                        let ring_phase = (vf * 26.0 + (warp_lo - 0.5) * 3.2 + (warp_hi - 0.5) * 0.45) * std::f64::consts::TAU;
                        let ring_wave = 0.5 + 0.5 * ring_phase.sin();
                        // Sharp latewood dark bands + broader earlywood warm bands
                        let latewood = ring_wave.powf(3.2);

                        // High-frequency linear oak wood fibers strictly along U=X (`64..128` fibers across V!)
                        let fiber_f = vnoise_periodic_f64(uf * 8.0, vf * 112.0, 8, 112, 0x0A40_3333 + band_id);
                        let fiber_micro = vnoise_periodic_f64(uf * 16.0, vf * 192.0, 16, 192, 0x0A40_4444 + band_id);

                        // Elongated open oak vessel pores (`16:1` streaks along U=X, crisp tactile detail!)
                        let pore_n = vnoise_periodic_f64(uf * 18.0, vf * 160.0, 18, 160, 0x0A40_5555 + band_id);
                        let pore_mask = ((pore_n - 0.78) / 0.16).clamp(0.0, 1.0);

                        // Subtle medullary ray flecks shimmering softly across the grain
                        let ray_n = vnoise_periodic_f64(uf * 24.0, vf * 20.0, 24, 20, 0x0A40_6666);
                        let ray_fleck = ((ray_n - 0.74) / 0.22).clamp(0.0, 1.0) * 0.12;

                        // Blend subtle Poly Haven macro tone (damped 0.20 so ZERO blotchy clouds!) with crisp grain
                        let ph_mod = 0.90 + (macro_luma[idx] - 0.5) * 0.20;
                        let grain_bright = (0.78
                            + 0.20 * (1.0 - latewood)
                            + (fiber_f - 0.5) * 0.16
                            + (fiber_micro - 0.5) * 0.08
                            + ray_fleck
                            - pore_mask * 0.34)
                            * band_tone
                            * ph_mod
                            * (1.0 - 0.62 * seam_mask);

                        // Warm hand-rubbed smoked-oak / oiled walnut chromaticity
                        let out_r = (164.0 * grain_bright).round().clamp(26.0, 204.0) as u32;
                        let out_g = (114.0 * grain_bright * (1.0 - 0.06 * latewood)).round().clamp(18.0, 152.0) as u32;
                        let out_b = (70.0 * grain_bright * (1.0 - 0.10 * latewood)).round().clamp(11.0, 102.0) as u32;

                        // Satin oil-rubbed roughness: sleeker on winterwood (74..98), matte inside pores & seams (148..184)
                        let out_ro = (88.0 + latewood * 16.0 + pore_mask * 64.0 + seam_mask * 78.0 + (fiber_f - 0.5) * 14.0)
                            .round()
                            .clamp(68.0, 198.0) as u32;

                        // Directional tangent normal: crisp transverse grain ridges (`tny`) + pore wall micro-grooves!
                        let ring_deriv = ring_phase.cos() * 18.0;
                        let pore_deriv = if pore_mask > 0.05 { -26.0 * pore_mask } else { 0.0 };
                        let seam_deriv = if seam_mask > 0.05 {
                            if (y < side / 2 && y < 4) || (y >= side / 2 && y - side / 2 < 4) { 42.0 * seam_mask } else { -42.0 * seam_mask }
                        } else {
                            0.0
                        };
                        let out_tnx = (((orig_tnx as f64) * 0.22 + (fiber_micro - 0.5) * 10.0).round() as i32).clamp(-127, 127);
                        let out_tny = (((orig_tny as f64) * 0.22 + ring_deriv + (fiber_f - 0.5) * 16.0 + pore_deriv + seam_deriv).round() as i32).clamp(-127, 127);
                        let out_ao = ((orig_ao * 0.35 + 244.0 * 0.65) * (1.0 - 0.32 * pore_mask) * (1.0 - 0.55 * seam_mask))
                            .round()
                            .clamp(64.0, 252.0) as u32;
                        let out_h = (192.0 - latewood * 22.0 - pore_mask * 74.0 - seam_mask * 124.0)
                            .round()
                            .clamp(16.0, 240.0) as u32;

                        surf.base_words[idx] = out_r | (out_g << 8) | (out_b << 16) | (out_ro << 24);
                        surf.detail_words[idx] = ((out_tnx + 128) as u32)
                            | (((out_tny + 128) as u32) << 8)
                            | (out_ao << 16)
                            | (out_h << 24);
                    }
                }
            }

            // Slot 2: River Small Rocks -> cool PNW wet-ready basalt/greywacke cobbles
            2 => {
                for w in &mut surf.base_words {
                    let r = f64::from(*w & 255);
                    let g = f64::from((*w >> 8) & 255);
                    let b = f64::from((*w >> 16) & 255);
                    let ro = (*w >> 24) & 255;
                    let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                    let nr = (luma * 0.22 + r * 0.78).round().clamp(18.0, 210.0) as u32;
                    let ng = (luma * 0.20 + g * 0.80).round().clamp(18.0, 206.0) as u32;
                    let nb = (luma * 0.16 + b * 0.84 + 4.0).round().clamp(20.0, 210.0) as u32;
                    *w = nr | (ng << 8) | (nb << 16) | (ro << 24);
                }
            }

            // Slot 3: Moss Wood -> deep moody Olympic Peninsula damp moss & decaying nurse-log wood (ZERO neon!)
            3 => {
                for w in &mut surf.base_words {
                    let r = f64::from(*w & 255);
                    let g = f64::from((*w >> 8) & 255);
                    let b = f64::from((*w >> 16) & 255);
                    let ro = ((*w >> 24) & 255).clamp(138, 238);
                    let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                    // Pull bright yellow-green saturation down into rich moody dark damp PNW olive-moss & cedar umber
                    let nr = ((luma * 0.28 + r * 0.72) * 0.72).round().clamp(16.0, 136.0) as u32;
                    let ng = ((luma * 0.26 + g * 0.74) * 0.76).round().clamp(20.0, 142.0) as u32;
                    let nb = ((luma * 0.24 + b * 0.76) * 0.74).round().clamp(14.0, 108.0) as u32;
                    *w = nr | (ng << 8) | (nb << 16) | (ro << 24);
                }
            }

            // Slot 4: Conifer Bark -> deepen real bark crevices via measured AO for furrowed Sitka/Fir bark
            4 => {
                for (w, &d) in surf.base_words.iter_mut().zip(surf.detail_words.iter()) {
                    let ao = f64::from((d >> 16) & 255) / 255.0;
                    let crev = 0.66 + 0.34 * ao;
                    let r = (f64::from(*w & 255) * crev * 0.90).round().clamp(14.0, 152.0) as u32;
                    let g = (f64::from((*w >> 8) & 255) * crev * 0.88).round().clamp(12.0, 136.0) as u32;
                    let b = (f64::from((*w >> 16) & 255) * crev * 0.86).round().clamp(10.0, 118.0) as u32;
                    let ro = ((*w >> 24) & 255).clamp(184, 246);
                    *w = r | (g << 8) | (b << 16) | (ro << 24);
                }
            }

            // Slot 6: Forest Ground / Conifer Duff -> deep damp umber needle duff & dark forest humus (ZERO neon green!)
            6 => {
                for y in 0..side {
                    for x in 0..side {
                        let idx = y * side + x;
                        let w = surf.base_words[idx];
                        let d = surf.detail_words[idx];
                        let r = f64::from(w & 255);
                        let g = f64::from((w >> 8) & 255);
                        let b = f64::from((w >> 16) & 255);
                        let ao = f64::from((d >> 16) & 255) / 255.0;
                        // Fine crisscrossed fallen conifer needle duff micro-texture on top of real forest_ground_04!
                        let n1 = vnoise_periodic_f64((x as f64) * inv_side * 64.0, (y as f64) * inv_side * 16.0, 64, 16, 0xD0FF_1111);
                        let n2 = vnoise_periodic_f64((x as f64) * inv_side * 16.0, (y as f64) * inv_side * 64.0, 16, 64, 0xD0FF_2222);
                        let needle_m = 0.82 + 0.34 * n1.max(n2);
                        let shade = (0.58 + 0.42 * ao) * needle_m;
                        let out_r = ((r * 0.62 + 18.0) * shade).round().clamp(18.0, 108.0) as u32;
                        let out_g = ((g * 0.56 + 12.0) * shade).round().clamp(15.0, 92.0) as u32;
                        let out_b = ((b * 0.46 + 7.0) * shade).round().clamp(10.0, 68.0) as u32;
                        let out_ro = (196.0 + (1.0 - n1) * 40.0).round().clamp(182.0, 244.0) as u32;
                        surf.base_words[idx] = out_r | (out_g << 8) | (out_b << 16) | (out_ro << 24);
                    }
                }
            }

            // Slot 5 (granite_rock) & Slot 7 (cedar_slats): keep authentic Poly Haven measurements intact!
            _ => {}
        }

        recompute_surface_means(surf);
    }
}


/// Outward-wound smooth-chamfered rectangular prism with independent `(uv_scale_u, uv_scale_v)`!
#[allow(clippy::too_many_arguments)]
fn push_beveled_box(
    out: &mut Vec<Wbvh2Prim>,
    cx: i32,
    y_bot: i32,
    y_top: i32,
    cz: i32,
    hx: i32,
    hz: i32,
    bevel: i32,
    yaw_rad: f64,
    uv_scale_u: f64,
    uv_scale_v: f64,
    uv_off: [f64; 2],
    mat_id: CatalogMaterialId,
    flags: u16,
    albedo: [u8; 3],
    roughness: u8,
) {
    let b = bevel.clamp(1, (hx.min(hz) / 3).max(1));
    let y_bev = (y_top - b).max(y_bot + 1);
    let (sy, cy) = yaw_rad.sin_cos();
    let xf = |lx: i32, y: i32, lz: i32| -> [i32; 3] {
        let rx = (f64::from(lx) * cy - f64::from(lz) * sy).round() as i32;
        let rz = (f64::from(lx) * sy + f64::from(lz) * cy).round() as i32;
        [cx + rx, y, cz + rz]
    };
    let rn = |nx: f64, ny: f64, nz: f64| -> [i32; 3] {
        let rx = nx * cy - nz * sy;
        let rz = nx * sy + nz * cy;
        normalize_q9_int((rx * 4096.0).round() as i64, (ny * 4096.0).round() as i64, (rz * 4096.0).round() as i64)
    };
    let uv_top = |lx: i32, lz: i32| -> [i32; 2] {
        [
            ((f64::from(lx) / 256.0 * uv_scale_u + uv_off[0]) * 4096.0).round() as i32,
            ((f64::from(lz) / 256.0 * uv_scale_v + uv_off[1]) * 4096.0).round() as i32,
        ]
    };
    let uv_side = |s: i32, y: i32| -> [i32; 2] {
        [
            ((f64::from(s) / 256.0 * uv_scale_u + uv_off[0]) * 4096.0).round() as i32,
            ((f64::from(y) / 256.0 * uv_scale_v + uv_off[1]) * 4096.0).round() as i32,
        ]
    };
    let mut add_quad = |a: [i32; 3], bb: [i32; 3], c: [i32; 3], d: [i32; 3],
                        na: [i32; 3], nb: [i32; 3], nc: [i32; 3], nd: [i32; 3],
                        ua: [i32; 2], ub: [i32; 2], uc: [i32; 2], ud: [i32; 2],
                        col: [u8; 3], rgh: u8| {
        if let Some(t1) = Wbvh2Prim::smooth_triangle_raw(
            a, bb, c, na, nb, nc, ua, ub, uc, mat_id as u16, flags, col, rgh, true,
        ) {
            out.push(t1);
        }
        if let Some(t2) = Wbvh2Prim::smooth_triangle_raw(
            a, c, d, na, nc, nd, ua, uc, ud, mat_id as u16, flags, col, rgh, true,
        ) {
            out.push(t2);
        }
    };

    let ix = hx - b;
    let iz = hz - b;
    let n_up = rn(0.0, 1.0, 0.0);
    let n_lx = rn(-1.0, 0.0, 0.0);
    let n_rx = rn(1.0, 0.0, 0.0);
    let n_nz = rn(0.0, 0.0, -1.0);
    let n_pz = rn(0.0, 0.0, 1.0);
    let n_bl = rn(-0.707, 0.707, 0.0);
    let n_br = rn(0.707, 0.707, 0.0);
    let n_bn = rn(0.0, 0.707, -0.707);
    let n_bp = rn(0.0, 0.707, 0.707);

    let bev_col = [albedo[0].saturating_add(6), albedo[1].saturating_add(6), albedo[2].saturating_add(5)];
    let bev_rgh = roughness.saturating_sub(14);
    let side_col = [albedo[0].saturating_sub(12), albedo[1].saturating_sub(12), albedo[2].saturating_sub(10)];

    add_quad(
        xf(-ix, y_top, -iz), xf(-ix, y_top, iz), xf(ix, y_top, iz), xf(ix, y_top, -iz),
        n_up, n_up, n_up, n_up,
        uv_top(-ix, -iz), uv_top(-ix, iz), uv_top(ix, iz), uv_top(ix, -iz),
        albedo, roughness,
    );
    add_quad(
        xf(-hx, y_bev, -hz), xf(-hx, y_bev, hz), xf(-ix, y_top, iz), xf(-ix, y_top, -iz),
        n_bl, n_bl, n_up, n_up,
        uv_top(-hx, -hz), uv_top(-hx, hz), uv_top(-ix, iz), uv_top(-ix, -iz),
        bev_col, bev_rgh,
    );
    add_quad(
        xf(ix, y_top, -iz), xf(ix, y_top, iz), xf(hx, y_bev, hz), xf(hx, y_bev, -hz),
        n_up, n_up, n_br, n_br,
        uv_top(ix, -iz), uv_top(ix, iz), uv_top(hx, hz), uv_top(hx, -hz),
        bev_col, bev_rgh,
    );
    add_quad(
        xf(-hx, y_bev, -hz), xf(-ix, y_top, -iz), xf(ix, y_top, -iz), xf(hx, y_bev, -hz),
        n_bn, n_up, n_up, n_bn,
        uv_top(-hx, -hz), uv_top(-ix, -iz), uv_top(ix, -iz), uv_top(hx, -hz),
        bev_col, bev_rgh,
    );
    add_quad(
        xf(-ix, y_top, iz), xf(-hx, y_bev, hz), xf(hx, y_bev, hz), xf(ix, y_top, iz),
        n_up, n_bp, n_bp, n_up,
        uv_top(-ix, iz), uv_top(-hx, hz), uv_top(hx, hz), uv_top(ix, iz),
        bev_col, bev_rgh,
    );
    add_quad(
        xf(-hx, y_bot, -hz), xf(-hx, y_bot, hz), xf(-hx, y_bev, hz), xf(-hx, y_bev, -hz),
        n_lx, n_lx, n_lx, n_lx,
        uv_side(-hz, y_bot), uv_side(hz, y_bot), uv_side(hz, y_bev), uv_side(-hz, y_bev),
        side_col, roughness,
    );
    add_quad(
        xf(hx, y_bev, -hz), xf(hx, y_bev, hz), xf(hx, y_bot, hz), xf(hx, y_bot, -hz),
        n_rx, n_rx, n_rx, n_rx,
        uv_side(-hz, y_bev), uv_side(hz, y_bev), uv_side(hz, y_bot), uv_side(-hz, y_bot),
        side_col, roughness,
    );
    add_quad(
        xf(-hx, y_bot, -hz), xf(-hx, y_bev, -hz), xf(hx, y_bev, -hz), xf(hx, y_bot, -hz),
        n_nz, n_nz, n_nz, n_nz,
        uv_side(-hx, y_bot), uv_side(-hx, y_bev), uv_side(hx, y_bev), uv_side(hx, y_bot),
        side_col, roughness,
    );
    add_quad(
        xf(-hx, y_bev, hz), xf(-hx, y_bot, hz), xf(hx, y_bot, hz), xf(hx, y_bev, hz),
        n_pz, n_pz, n_pz, n_pz,
        uv_side(-hx, y_bev), uv_side(-hx, y_bot), uv_side(hx, y_bot), uv_side(hx, y_bev),
        side_col, roughness,
    );
}


/// Outward-wound smooth UV sphere (`PRIM_TRI_SMOOTH`, exact analytical radial normals).
#[allow(clippy::too_many_arguments)]
fn push_smooth_sphere(
    out: &mut Vec<Wbvh2Prim>,
    center: [i32; 3],
    radius: f64,
    rings: usize,
    sectors: usize,
    mat_id: CatalogMaterialId,
    flags: u16,
    albedo: [u8; 3],
    roughness: u8,
) {
    let pt_n_uv = |r: usize, s: usize| -> ([i32; 3], [i32; 3], [i32; 2]) {
        let phi = (r as f64) * std::f64::consts::PI / (rings as f64);
        let theta = (s as f64) * std::f64::consts::TAU / (sectors as f64);
        let (sp, cp) = phi.sin_cos();
        let (st, ct) = theta.sin_cos();
        let p = [
            center[0] + (radius * sp * ct).round() as i32,
            center[1] + (radius * cp).round() as i32,
            center[2] + (radius * sp * st).round() as i32,
        ];
        let n = normalize_q9_int((sp * ct * 4096.0).round() as i64, (cp * 4096.0).round() as i64, (sp * st * 4096.0).round() as i64);
        let uv = [
            ((s as f64) / (sectors as f64) * 4096.0).round() as i32,
            ((r as f64) / (rings as f64) * 4096.0).round() as i32,
        ];
        (p, n, uv)
    };
    for r in 0..rings {
        for s in 0..sectors {
            let (p00, n00, u00) = pt_n_uv(r, s);
            let (p01, n01, u01) = pt_n_uv(r, s + 1);
            let (p10, n10, u10) = pt_n_uv(r + 1, s);
            let (p11, n11, u11) = pt_n_uv(r + 1, s + 1);
            if r > 0 {
                if let Some(t) = Wbvh2Prim::smooth_triangle_raw(
                    p00, p11, p10, n00, n11, n10, u00, u11, u10,
                    mat_id as u16, flags, albedo, roughness, true,
                ) {
                    out.push(t);
                }
            }
            if r + 1 < rings {
                if let Some(t) = Wbvh2Prim::smooth_triangle_raw(
                    p00, p01, p11, n00, n01, n11, u00, u01, u11,
                    mat_id as u16, flags, albedo, roughness, true,
                ) {
                    out.push(t);
                }
            }
        }
    }
}


/// Deep Desaturated PNW **Olive-Sedge & Meadow Grass Carpet** (ZERO neon lime-green!).
fn build_olive_sedge_carpet_blas(seed: u32) -> Vec<Wbvh2Prim> {
    let mut prims = Vec::with_capacity(140);
    let mut rng = seed ^ 0x68A5_5008;
    let flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;
    for i in 0..56usize {
        let ga = (i as f64) * 2.399_963_229_728_653;
        let r = 18.0 + ((i as f64) / 56.0).sqrt() * 210.0;
        let bx = (ga.cos() * r) as i32;
        let bz = (ga.sin() * r) as i32;
        let az = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
        let (sa, ca) = az.sin_cos();
        let rx = -sa;
        let rz = ca;
        let h = 44.0 + f64::from(next_u32(&mut rng) & 31) * 1.4;
        let lean = h * (0.48 + f64::from(next_u32(&mut rng) & 31) * 0.015);
        let hw = 8.0 + f64::from(next_u32(&mut rng) & 7) * 0.7;
        let p_bl = [bx - (rx * hw) as i32, -2, bz - (rz * hw) as i32];
        let p_br = [bx + (rx * hw) as i32, -2, bz + (rz * hw) as i32];
        let p_mid = [bx + (ca * lean * 0.45) as i32, (h * 0.62) as i32, bz + (sa * lean * 0.45) as i32];
        let p_tip = [bx + (ca * lean) as i32, (h * 0.92) as i32, bz + (sa * lean) as i32];
        let v = ((next_u32(&mut rng) & 15) as i32) - 8;
        // 22% golden-russet dry winter sedge blades mixed with muted olive-green PNW sedge!
        let col = if (next_u32(&mut rng) & 7) <= 1 {
            [(78 + v).clamp(52, 108) as u8, (68 + (v >> 1)).clamp(46, 92) as u8, (34 + (v >> 2)).clamp(20, 52) as u8]
        } else {
            [(40 + (v >> 1)).clamp(26, 62) as u8, (60 + v).clamp(38, 84) as u8, (26 + (v >> 2)).clamp(16, 42) as u8]
        };
        let n0 = normalize_q9_int((-ca * 1024.0) as i64, 4096, (-sa * 1024.0) as i64);
        let n1 = normalize_q9_int((ca * 1400.0) as i64, 3800, (sa * 1400.0) as i64);
        if let Some(t1) = Wbvh2Prim::smooth_triangle_raw(p_bl, p_br, p_mid, n0, n0, n1, [0, 0], [4096, 0], [2048, 2048], CatalogMaterialId::RiparianSedge as u16, flags, col, 142, false) {
            prims.push(t1);
        }
        if let Some(t2) = Wbvh2Prim::smooth_triangle_raw(p_bl, p_mid, p_tip, n0, n1, n1, [0, 0], [2048, 2048], [2048, 4096], CatalogMaterialId::RiparianSedge as u16, flags, col, 136, false) {
            prims.push(t2);
        }
    }
    prims
}

// ============================================================================
// Object-Space Geometry Helpers
// ============================================================================


fn calibrate_v10_layer(surfaces: &mut [MeasuredPbrSurfaceV7]) {
    calibrate_base_pbr_surfaces(surfaces);
    for (slot_idx, surf) in surfaces.iter_mut().enumerate() {
        let side = surf.side;
        if side == 0 || surf.base_words.len() != side * side {
            continue;
        }
        let inv_side = 1.0 / (side as f64);
        match slot_idx {
            // Slot 0: Authentic Dark Matte Wet Charcoal Split-Slate (ZERO Voronoi black lightning cracks!)
            0 => {
                for y in 0..side {
                    let vf = (y as f64) * inv_side;
                    for x in 0..side {
                        let uf = (x as f64) * inv_side;
                        let idx = y * side + x;

                        // Multi-octave periodic metamorphic slate bedding & natural flat cleft relief
                        let strata_macro = vnoise_periodic_f64(uf * 4.0, vf * 10.0, 4, 10, 0x51A7_1001);
                        let strata_mid = vnoise_periodic_f64(uf * 12.0, vf * 28.0, 12, 28, 0x51A7_1002);
                        let cleft_fine = vnoise_periodic_f64(uf * 36.0, vf * 72.0, 36, 72, 0x51A7_1003);
                        let grain_micro = vnoise_periodic_f64(uf * 96.0, vf * 96.0, 96, 96, 0x51A7_1004);
                        // Gentle diagonal metamorphic mineral wave (smooth, NEVER a sharp crack!)
                        let wave = ((uf * 2.0 + vf * 6.0 + (strata_macro - 0.5) * 1.6) * std::f64::consts::TAU).sin() * 0.5 + 0.5;
                        let h_cleft = 0.42 * strata_macro + 0.28 * strata_mid + 0.16 * cleft_fine + 0.08 * grain_micro + 0.06 * wave;

                        // Subtle finite-difference cleavage tangent normals (authentic flat split slate, ZERO harsh cracks!)
                        let eps = inv_side * 1.5;
                        let hx = vnoise_periodic_f64((uf + eps) * 12.0, vf * 28.0, 12, 28, 0x51A7_1002) * 0.65
                            + vnoise_periodic_f64((uf + eps) * 36.0, vf * 72.0, 36, 72, 0x51A7_1003) * 0.35;
                        let hy = vnoise_periodic_f64(uf * 12.0, (vf + eps) * 28.0, 12, 28, 0x51A7_1002) * 0.65
                            + vnoise_periodic_f64(uf * 36.0, (vf + eps) * 72.0, 36, 72, 0x51A7_1003) * 0.35;
                        let h0 = strata_mid * 0.65 + cleft_fine * 0.35;
                        let out_tnx = (((h0 - hx) * 68.0).round() as i32).clamp(-26, 26);
                        let out_tny = (((h0 - hy) * 86.0).round() as i32).clamp(-32, 32);

                        // Deep dark wet charcoal split-slate albedo (`RGB ≈ 26..48`, cool blue-slate mineral undertone)
                        let mica_fleck = ((grain_micro - 0.84) / 0.16).clamp(0.0, 1.0) * 6.0;
                        let base_v = (26.0 + h_cleft * 22.0 + mica_fleck).clamp(24.0, 54.0);
                        let out_r = (base_v * 0.90).round().clamp(21.0, 49.0) as u32;
                        let out_g = (base_v * 0.97).round().clamp(23.0, 52.0) as u32;
                        let out_b = (base_v * 1.09).round().clamp(26.0, 59.0) as u32;

                        // Damp satin-matte wet slate roughness (`104..162`, slightly sleeker on raised cleft planes!)
                        let out_ro = (156.0 - h_cleft * 46.0 - mica_fleck * 2.5 + (grain_micro - 0.5) * 14.0)
                            .round()
                            .clamp(98.0, 172.0) as u32;
                        let out_ao = (212.0 + h_cleft * 38.0).round().clamp(206.0, 252.0) as u32;
                        let out_h = (132.0 + h_cleft * 96.0).round().clamp(124.0, 236.0) as u32;

                        surf.base_words[idx] = out_r | (out_g << 8) | (out_b << 16) | (out_ro << 24);
                        surf.detail_words[idx] = ((out_tnx + 128) as u32)
                            | (((out_tny + 128) as u32) << 8)
                            | (out_ao << 16)
                            | (out_h << 24);
                    }
                }
                recompute_surface_means(surf);
            }

            // Slot 2: Cool Dark Wet Cascade Basalt / River-Slate Cobbles (ZERO terracotta orange-brown cast!)
            2 => {
                for w in &mut surf.base_words {
                    let r = f64::from(*w & 255);
                    let g = f64::from((*w >> 8) & 255);
                    let b = f64::from((*w >> 16) & 255);
                    let ro = ((*w >> 24) & 255).clamp(64, 148);
                    let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                    // Neutralize warm iron-oxide hue & darken to authentic wet dark river basalt/greywacke!
                    let nr = ((luma * 0.62 + r * 0.38) * 0.60).round().clamp(22.0, 124.0) as u32;
                    let ng = ((luma * 0.60 + g * 0.40) * 0.64).round().clamp(24.0, 130.0) as u32;
                    let nb = ((luma * 0.56 + b * 0.44) * 0.70 + 3.0).round().clamp(28.0, 140.0) as u32;
                    *w = nr | (ng << 8) | (nb << 16) | (ro << 24);
                }
                recompute_surface_means(surf);
            }
            _ => {}
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ConiferStyle {
    pub(crate) height_q8: f64,
    pub(crate) r_base: f64,
    pub(crate) r_top: f64,
    pub(crate) s_curve_x: f64,
    pub(crate) s_curve_z: f64,
    pub(crate) top_lean_x: f64,
    pub(crate) top_lean_z: f64,
    pub(crate) start_frac: f64,
    pub(crate) max_reach: f64,
    pub(crate) num_boughs: usize,
    pub(crate) is_douglas_fir: bool,
    pub(crate) prune_az: f64,
}

#[inline]
fn trunk_center_v10(style: &ConiferStyle, f: f64) -> [f64; 3] {
    let s = (f * std::f64::consts::PI).sin();
    let x = style.top_lean_x * f * f + style.s_curve_x * s;
    let z = style.top_lean_z * f * f + style.s_curve_z * (f * std::f64::consts::PI * 0.85).sin();
    let y = -88.0 + (style.height_q8 + 88.0) * f;
    [x, y, z]
}

/// Emit a lush, layered 3D evergreen needle-bough spray fan (crossed-V feathery needle silhouette,
/// full dark-emerald conifer volume with delicate tapered tips — ZERO sparse confetti!).
#[allow(clippy::too_many_arguments)]
fn push_lush_conifer_spray(
    prims: &mut Vec<Wbvh2Prim>,
    origin: [f64; 3],
    dir: [f64; 3],
    length_q8: f64,
    half_w_q8: f64,
    roll_rad: f64,
    col: [u8; 3],
    roughness: u8,
    mat_id: CatalogMaterialId,
) {
    let flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;
    let dl = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt().max(1e-6);
    let dx = dir[0] / dl;
    let dy = dir[1] / dl;
    let dz = dir[2] / dl;

    let up_ref = if dy.abs() < 0.88 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    let sx0 = dy * up_ref[2] - dz * up_ref[1];
    let sy0 = dz * up_ref[0] - dx * up_ref[2];
    let sz0 = dx * up_ref[1] - dy * up_ref[0];
    let sl = (sx0 * sx0 + sy0 * sy0 + sz0 * sz0).sqrt().max(1e-6);
    let sx = sx0 / sl;
    let sy = sy0 / sl;
    let sz = sz0 / sl;
    let ux = sy * dz - sz * dy;
    let uy = sz * dx - sx * dz;
    let uz = sx * dy - sy * dx;

    let (sr, cr) = roll_rad.sin_cos();
    let rx = sx * cr + ux * sr;
    let ry = sy * cr + uy * sr;
    let rz = sz * cr + uz * sr;
    let nx = -sx * sr + ux * cr;
    let ny = -sy * sr + uy * cr;
    let nz = -sz * sr + uz * cr;

    // 3D cupped feathery bough fan (widest at 0.40*L, gently cupped along normal so light catches volume!)
    let p_base = [origin[0].round() as i32, origin[1].round() as i32, origin[2].round() as i32];
    let p_tip = [
        (origin[0] + dx * length_q8 - nx * half_w_q8 * 0.14).round() as i32,
        (origin[1] + dy * length_q8 - ny * half_w_q8 * 0.14).round() as i32,
        (origin[2] + dz * length_q8 - nz * half_w_q8 * 0.14).round() as i32,
    ];
    let arch = half_w_q8 * 0.36;
    let mx = origin[0] + dx * (length_q8 * 0.42);
    let my = origin[1] + dy * (length_q8 * 0.42);
    let mz = origin[2] + dz * (length_q8 * 0.42);
    let p_l = [
        (mx - rx * half_w_q8 + nx * arch).round() as i32,
        (my - ry * half_w_q8 + ny * arch).round() as i32,
        (mz - rz * half_w_q8 + nz * arch).round() as i32,
    ];
    let p_r = [
        (mx + rx * half_w_q8 + nx * arch * 0.45).round() as i32,
        (my + ry * half_w_q8 + ny * arch * 0.45).round() as i32,
        (mz + rz * half_w_q8 + nz * arch * 0.45).round() as i32,
    ];

    if let Some(t1) = Wbvh2Prim::flat_triangle_raw(p_base, p_l, p_tip, mat_id as u16, flags, col, roughness, None) {
        prims.push(t1);
    }
    if let Some(t2) = Wbvh2Prim::flat_triangle_raw(p_base, p_tip, p_r, mat_id as u16, flags, col, roughness.saturating_add(6), None) {
        prims.push(t2);
    }
}

/// Build a **Full, Lush, Deeply Layered PNW Old-Growth Conifer BLAS** (`SpruceA`, `SpruceB`,
/// or `DouglasFir`):
/// - Thick gnarled S-curved 6-buttress mossy trunk + 6 wide spreading surface root buttresses,
/// - 44–52 asymmetrical golden-angle sweeping catenary boughs with shaded-side self-pruning,
/// - Diverging secondary woody sub-boughs carrying **dense, overlapping 3D feathery needle-bough
///   fans + drooping weeping curtain shoots** (~1,500–2,000 layered shoots per BLAS -> lush dark
///   evergreen canopy volume with delicate feathery backlit edges, ZERO bare wire sticks!).
fn build_lush_conifer_blas(style: ConiferStyle, seed: u32) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(4200);
    let mut rng = seed ^ if style.is_douglas_fir { 0xD006_FA10 } else { 0x517C_AA10 };
    let bark_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    let bark_rgb = if style.is_douglas_fir { [58, 44, 34] } else { [54, 46, 38] };

    // 1. Thick S-Curved Flared 6-Buttress Mossy Smooth Trunk (`PRIM_TRI_SMOOTH`, outward-wound!)
    let t_rings = 11usize;
    let t_segs = 10usize;
    let phase_b = f64::from(seed & 1023) * (std::f64::consts::TAU / 1024.0);
    let mut grid: Vec<Vec<([i32; 3], [i32; 3], [i32; 2])>> = Vec::with_capacity(t_rings + 1);
    for ri in 0..=t_rings {
        let f = (ri as f64) / (t_rings as f64);
        let c = trunk_center_v10(&style, f);
        let flare = (1.0 - f).powf(3.3);
        let base_r = (style.r_base * (1.0 - 0.84 * f) + style.r_top * f).max(7.0);
        let mut ring = Vec::with_capacity(t_segs + 1);
        for si in 0..=t_segs {
            let a = (si as f64) * std::f64::consts::TAU / (t_segs as f64);
            let lobe = (6.0 * a + phase_b + f * 1.5).cos().max(0.0);
            let rad = base_r * (1.0 + 0.92 * flare * (0.38 + 0.92 * lobe));
            let p = [(c[0] + a.cos() * rad).round() as i32, c[1].round() as i32, (c[2] + a.sin() * rad).round() as i32];
            let n = normalize_q9_int((a.cos() * 4096.0).round() as i64, (320.0 * flare).round() as i64, (a.sin() * 4096.0).round() as i64);
            let uv = [((si as f64) / (t_segs as f64) * 2.5 * 4096.0).round() as i32, (f * 7.5 * 4096.0).round() as i32];
            ring.push((p, n, uv));
        }
        grid.push(ring);
    }
    for ri in 0..t_rings {
        for si in 0..t_segs {
            let (p00, n00, u00) = grid[ri][si];
            let (p10, n10, u10) = grid[ri + 1][si];
            let (p01, n01, u01) = grid[ri][si + 1];
            let (p11, n11, u11) = grid[ri + 1][si + 1];
            let is_collar = ri == 0 || (ri == 1 && (si & 1) == 0);
            let mat = if is_collar { CatalogMaterialId::RiparianMoss } else { CatalogMaterialId::SpruceBark };
            let col = if is_collar { [40, 58, 28] } else { bark_rgb };
            if let Some(t1) = Wbvh2Prim::smooth_triangle_raw(p00, p10, p11, n00, n10, n11, u00, u10, u11, mat as u16, bark_flags, col, 232, true) {
                prims.push(t1);
            }
            if let Some(t2) = Wbvh2Prim::smooth_triangle_raw(p00, p11, p01, n00, n11, n01, u00, u11, u01, mat as u16, bark_flags, col, 232, true) {
                prims.push(t2);
            }
        }
    }

    // 2. 6 Wide Moss-Covered Buttress Surface Roots gripping soil & hillsides!
    for rk in 0..6usize {
        let ra = phase_b + (rk as f64) * (std::f64::consts::TAU / 6.0) + (f64::from(next_u32(&mut rng) & 31) - 16.0) * 0.016;
        let reach = style.r_base * (2.8 + f64::from(next_u32(&mut rng) & 63) * 0.022);
        let p0 = [(ra.cos() * style.r_base * 0.52) as i32, 128 + ((next_u32(&mut rng) & 31) as i32), (ra.sin() * style.r_base * 0.52) as i32];
        let p1 = [(ra.cos() * reach * 0.56) as i32, 28, (ra.sin() * reach * 0.56) as i32];
        let p2 = [(ra.cos() * reach) as i32, -52, (ra.sin() * reach) as i32];
        let r0 = (style.r_base * 0.36) as i32;
        prims.push(Wbvh2Prim::capsule_raw(p0, p1, r0, r0 * 2 / 3, CatalogMaterialId::ExposedRootWrack as u16, bark_flags, (rk * 19) as i32, 0, [52, 50, 34], 232));
        prims.push(Wbvh2Prim::capsule_raw(p1, p2, r0 * 2 / 3, 8, CatalogMaterialId::ExposedRootWrack as u16, bark_flags, (rk * 23 + 5) as i32, 0, [48, 44, 32], 234));
    }

    // 3. 4 Lower Self-Pruned Gnarled Dead Stubs
    for si in 0..4usize {
        let f = 0.07 + (si as f64) * ((style.start_frac - 0.06).max(0.04) / 4.0);
        let tc = trunk_center_v10(&style, f);
        let az = phase_b + (si as f64) * 2.399_963 + 0.5;
        let len = 110.0 + f64::from(next_u32(&mut rng) & 127) * 1.2;
        let p0 = [tc[0] as i32, tc[1] as i32, tc[2] as i32];
        let p1 = [(tc[0] + az.cos() * len) as i32, (tc[1] - 46.0 - f64::from(next_u32(&mut rng) & 31)) as i32, (tc[2] + az.sin() * len) as i32];
        prims.push(Wbvh2Prim::capsule_raw(p0, p1, 11, 4, CatalogMaterialId::StandingSnagBark as u16, bark_flags, (si * 31) as i32, 0, [70, 62, 54], 236));
    }

    // 4. Dense, Deeply Layered Asymmetrical Sweeping Catenary Boughs + Secondary Sub-Boughs +
    //    Overlapping Feathery 3D Needle-Shoot Fans & Hanging Curtains!
    let mut shoots = 0usize;
    let golden_angle = 2.399_963_229_728_653f64;

    for bi in 0..style.num_boughs {
        let u = (bi as f64 + 0.2 + f64::from(next_u32(&mut rng) & 31) / 64.0) / (style.num_boughs as f64);
        let f = (style.start_frac + (0.98 - style.start_frac) * u).clamp(style.start_frac, 0.98);
        let az = phase_b + (bi as f64) * golden_angle + (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.012;

        // Subtle shaded-side asymmetry (~18% self-pruning on lowest shaded side — lush, never skeletal!)
        let prune_cos = (az - style.prune_az).cos();
        if u < 0.65 && prune_cos > 0.52 && (next_u32(&mut rng) % 100) < 30 {
            continue;
        }

        let tc = trunk_center_v10(&style, f);
        let (sa, ca) = az.sin_cos();
        let rx = -sa;
        let rz = ca;

        let sun_boost = 1.0 - 0.18 * prune_cos;
        let env = if style.is_douglas_fir {
            (1.0 - u * 0.72).powf(0.68) * (0.82 + 0.26 * (u * std::f64::consts::PI).sin())
        } else {
            (1.0 - u * 0.78).powf(0.76)
        };
        let reach = (style.max_reach * env * sun_boost * (0.80 + f64::from(next_u32(&mut rng) & 63) * 0.006)).clamp(140.0, style.max_reach * 1.15);

        // Sweeping weeping catenary bough curving down in mid-span and gently upturning at sunlit tip
        let mid_sag = if u < 0.75 { -(reach * (0.34 - 0.14 * u)) } else { -(reach * 0.08) };
        let tip_lift = if u < 0.72 { mid_sag * 0.56 + 64.0 } else { 78.0 * (u - 0.50) };
        let side_bend = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 3.4;

        let bp0 = [tc[0], tc[1], tc[2]];
        let bp1 = [tc[0] + ca * reach * 0.36 + rx * side_bend * 0.4, tc[1] + mid_sag * 0.56, tc[2] + sa * reach * 0.36 + rz * side_bend * 0.4];
        let bp2 = [tc[0] + ca * reach * 0.72 + rx * side_bend, tc[1] + mid_sag, tc[2] + sa * reach * 0.72 + rz * side_bend];
        let bp3 = [tc[0] + ca * reach + rx * side_bend * 0.85, tc[1] + tip_lift, tc[2] + sa * reach + rz * side_bend * 0.85];

        // Substantially thicker woody bough spine
        let br0 = (16.0 * (1.0 - 0.58 * u)).max(5.0) as i32;
        let br1 = (br0 * 2 / 3).max(4);
        let br2 = (br0 / 2).max(2);
        prims.push(Wbvh2Prim::capsule_raw([bp0[0] as i32, bp0[1] as i32, bp0[2] as i32], [bp1[0] as i32, bp1[1] as i32, bp1[2] as i32], br0, br1, CatalogMaterialId::SpruceBark as u16, bark_flags, (bi * 17) as i32, 0, bark_rgb, 232));
        prims.push(Wbvh2Prim::capsule_raw([bp1[0] as i32, bp1[1] as i32, bp1[2] as i32], [bp2[0] as i32, bp2[1] as i32, bp2[2] as i32], br1, br2, CatalogMaterialId::SpruceBark as u16, bark_flags, (bi * 17 + 1) as i32, 0, bark_rgb, 232));

        let eval_bough = |t: f64| -> ([f64; 3], [f64; 3]) {
            let omt = 1.0 - t;
            let b0 = omt * omt * omt;
            let b1 = 3.0 * omt * omt * t;
            let b2 = 3.0 * omt * t * t;
            let b3 = t * t * t;
            let pos = [
                b0 * bp0[0] + b1 * bp1[0] + b2 * bp2[0] + b3 * bp3[0],
                b0 * bp0[1] + b1 * bp1[1] + b2 * bp2[1] + b3 * bp3[1],
                b0 * bp0[2] + b1 * bp1[2] + b2 * bp2[2] + b3 * bp3[2],
            ];
            let d0 = 3.0 * omt * omt;
            let d1 = 6.0 * omt * t;
            let d2 = 3.0 * t * t;
            let tan = [
                d0 * (bp1[0] - bp0[0]) + d1 * (bp2[0] - bp1[0]) + d2 * (bp3[0] - bp2[0]),
                d0 * (bp1[1] - bp0[1]) + d1 * (bp2[1] - bp1[1]) + d2 * (bp3[1] - bp2[1]),
                d0 * (bp1[2] - bp0[2]) + d1 * (bp2[2] - bp1[2]) + d2 * (bp3[2] - bp2[2]),
            ];
            (pos, tan)
        };

        // Pack 6–9 rich layered overlapping foliage clusters along the bough + sub-boughs!
        let n_clusters = if reach > 560.0 { 9usize } else if reach > 340.0 { 7usize } else { 5usize };
        for ci in 0..n_clusters {
            let t = 0.16 + (ci as f64) * (0.84 / (n_clusters as f64));
            let (bpos, btan) = eval_bough(t);
            let tl = (btan[0] * btan[0] + btan[1] * btan[1] + btan[2] * btan[2]).sqrt().max(1e-6);
            let tx = btan[0] / tl;
            let ty = btan[1] / tl;
            let tz = btan[2] / tl;

            let v = ((next_u32(&mut rng) & 15) as i32) - 8;
            let sun_b = ((u * 14.0) as i32) + ((t * 10.0) as i32);
            let base_col = if style.is_douglas_fir {
                [(15 + (v >> 1) + (sun_b >> 1)).clamp(10, 42) as u8, (36 + v + sun_b).clamp(22, 68) as u8, (22 + (v >> 1) + (sun_b >> 2)).clamp(13, 46) as u8]
            } else {
                [(17 + (v >> 1) + (sun_b >> 1)).clamp(11, 44) as u8, (40 + v + sun_b).clamp(24, 72) as u8, (20 + (v >> 1) + (sun_b >> 2)).clamp(12, 44) as u8]
            };

            // (a) Left & Right lush overlapping feathery bough sprays (3D tilted fans + sub-bough spread!)
            let lateral_len = (165.0 * (1.0 - 0.26 * u) * (1.12 - 0.28 * t) + f64::from(next_u32(&mut rng) & 31) * 1.4).clamp(78.0, 210.0);
            let lateral_hw = (lateral_len * 0.28).clamp(24.0, 48.0);
            for side in [-1.0f64, 1.0f64] {
                let s_dir = [
                    tx * 0.56 + rx * side * 0.78,
                    ty * 0.48 - 0.16 + (f64::from(next_u32(&mut rng) & 15) - 7.0) * 0.03,
                    tz * 0.56 + rz * side * 0.78,
                ];
                let roll = side * 0.34 + (f64::from(next_u32(&mut rng) & 31) - 16.0) * 0.025;
                push_lush_conifer_spray(&mut prims, bpos, s_dir, lateral_len, lateral_hw, roll, base_col, 146, CatalogMaterialId::SpruceNeedle);
                shoots += 1;

                // Secondary upper-angled tuft on larger lower/mid boughs for true 3D thickness!
                if ci > 0 && reach > 320.0 {
                    let sub_o = [
                        bpos[0] + rx * side * (lateral_len * 0.28),
                        bpos[1] + 10.0,
                        bpos[2] + rz * side * (lateral_len * 0.28),
                    ];
                    let sub_dir = [
                        tx * 0.76 + rx * side * 0.52,
                        ty * 0.42 + 0.12,
                        tz * 0.76 + rz * side * 0.52,
                    ];
                    let hi_col = [base_col[0].saturating_add(4), base_col[1].saturating_add(7), base_col[2].saturating_add(2)];
                    push_lush_conifer_spray(&mut prims, sub_o, sub_dir, lateral_len * 0.78, lateral_hw * 0.82, roll + side * 0.48, hi_col, 142, CatalogMaterialId::SpruceNeedle);
                    shoots += 1;
                }
            }

            // (b) Lush weeping curtain spray hanging downward beneath the sweeping bough!
            if u < 0.88 {
                let drape_len = (158.0 * (1.0 - 0.30 * u) + f64::from(next_u32(&mut rng) & 31) * 1.6).clamp(76.0, 196.0);
                let drape_hw = (drape_len * 0.25).clamp(22.0, 42.0);
                let d_side = if (ci & 1) == 0 { 0.22 } else { -0.22 };
                let drape_dir = [tx * 0.24 + rx * d_side, -0.94, tz * 0.24 + rz * d_side];
                let shad_col = [base_col[0].saturating_sub(4), base_col[1].saturating_sub(7), base_col[2].saturating_sub(3)];
                push_lush_conifer_spray(&mut prims, [bpos[0], bpos[1] - 4.0, bpos[2]], drape_dir, drape_len, drape_hw, 0.52 + (ci as f64) * 0.4, shad_col, 154, CatalogMaterialId::SpruceNeedle);
                shoots += 1;
            }
        }

        // Terminal sunlit feathery bough-tip fan (2 crossed sprays)
        let (tip_p, tip_t) = eval_bough(0.96);
        let tip_len = (128.0 * (1.0 - 0.24 * u)).clamp(66.0, 145.0);
        let tip_col = [26 + ((u * 12.0) as u8), 54 + ((u * 16.0) as u8), 26 + ((u * 8.0) as u8)];
        push_lush_conifer_spray(&mut prims, tip_p, [tip_t[0], tip_t[1] + 22.0, tip_t[2]], tip_len, (tip_len * 0.26).clamp(20.0, 38.0), 0.18, tip_col, 140, CatalogMaterialId::SpruceNeedle);
        push_lush_conifer_spray(&mut prims, tip_p, [tip_t[0], tip_t[1] - 18.0, tip_t[2]], tip_len * 0.88, (tip_len * 0.24).clamp(18.0, 34.0), -0.68, tip_col, 144, CatalogMaterialId::SpruceNeedle);
        shoots += 2;
    }

    // 5. Lush Natural Spire Leader Crown (`f = 0.94..1.05`)
    let top_c = trunk_center_v10(&style, 0.96);
    for li in 0..16usize {
        let f = (li as f64) / 15.0;
        let a = phase_b + (li as f64) * golden_angle;
        let orig = [top_c[0], top_c[1] + f * 240.0, top_c[2]];
        let dir = [a.cos() * (1.0 - 0.55 * f), 0.22 + 0.65 * f, a.sin() * (1.0 - 0.55 * f)];
        let len = (118.0 * (1.0 - 0.48 * f)).clamp(52.0, 128.0);
        push_lush_conifer_spray(&mut prims, orig, dir, len, (len * 0.26).clamp(16.0, 32.0), f * 0.8, [26, 56, 26], 140, CatalogMaterialId::SpruceNeedle);
        shoots += 1;
    }

    (prims, shoots)
}

/// Build a **Lush Multi-Stem Leaning Riparian Alder BLAS** (`CatalogMaterialId::AlderBark` + `AlderLeaf`):
/// Dense layered olive-sage canopy clusters (full volume, ZERO bare twig sticks!).
fn build_lush_alder_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(1450);
    let mut rng = seed ^ 0xA1DE_0010;
    let bark_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    let flip = if (seed & 1) == 0 { 1 } else { -1 };

    let stems: [([i32; 3], [i32; 3], [i32; 3], i32); 3] = [
        ([0, -56, 0], [82 * flip, 430, -48], [186 * flip, 960, -96], 40),
        ([14 * flip, -56, 10], [-74 * flip, 390, 62], [-156 * flip, 860, 138], 34),
        ([-10 * flip, -56, -12], [38 * flip, 350, 74], [92 * flip, 780, 168], 28),
    ];
    let mut crown_tips: Vec<[f64; 3]> = Vec::new();
    for (si, &(p0, p1, p2, r_base)) in stems.iter().enumerate() {
        prims.push(Wbvh2Prim::capsule_raw(p0, p1, r_base, r_base * 3 / 4, CatalogMaterialId::AlderBark as u16, bark_flags, (si * 19 + 7) as i32, 0, [70, 64, 56], 224));
        prims.push(Wbvh2Prim::capsule_raw(p1, p2, r_base * 3 / 4, r_base / 2, CatalogMaterialId::AlderBark as u16, bark_flags, (si * 23 + 13) as i32, 0, [74, 68, 60], 222));
        for bi in 0..5usize {
            let az = (si as f64) * 2.0 + (bi as f64) * 1.26 + 0.25;
            let reach = 270.0 + f64::from(next_u32(&mut rng) & 127) * 2.4;
            let mid = [p2[0] + (az.cos() * reach * 0.55) as i32, p2[1] + 175 + ((next_u32(&mut rng) & 63) as i32), p2[2] + (az.sin() * reach * 0.55) as i32];
            let end = [p2[0] + (az.cos() * reach) as i32, p2[1] + 210 + ((next_u32(&mut rng) & 127) as i32) * 2 - 48, p2[2] + (az.sin() * reach) as i32];
            prims.push(Wbvh2Prim::capsule_raw(p2, mid, 14, 8, CatalogMaterialId::AlderBark as u16, bark_flags, (si * 41 + bi * 7) as i32, 0, [68, 62, 52], 224));
            prims.push(Wbvh2Prim::capsule_raw(mid, end, 8, 3, CatalogMaterialId::AlderBark as u16, bark_flags, (si * 41 + bi * 7 + 1) as i32, 0, [66, 60, 50], 226));
            crown_tips.push([f64::from(mid[0]), f64::from(mid[1]), f64::from(mid[2])]);
            crown_tips.push([f64::from(end[0]), f64::from(end[1]), f64::from(end[2])]);
        }
    }

    // 620 dense muted olive-sage alder leaf sprays forming full dappled riverside crowns!
    let mut leaves = 0usize;
    for li in 0..620usize {
        let c = crown_tips[li % crown_tips.len()];
        let ga = (li as f64) * 2.399_963_229_728_653;
        let rad = 32.0 + f64::from(next_u32(&mut rng) & 127) * 2.2;
        let dy = f64::from(((next_u32(&mut rng) & 127) as i32) - 58) * 1.9;
        let orig = [c[0] + ga.cos() * rad, (c[1] + dy).max(480.0), c[2] + ga.sin() * rad];
        let az = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
        let pitch = (f64::from(next_u32(&mut rng) & 63) - 36.0) * 0.016;
        let len = 68.0 + f64::from(next_u32(&mut rng) & 31) * 1.4;
        let hw = (len * 0.40).clamp(20.0, 38.0);
        let roll = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.03;
        let v = ((next_u32(&mut rng) & 15) as i32) - 8;
        let hi = (((orig[1] as i32) - 580) >> 6).clamp(0, 16);
        let col = [(34 + (v >> 1) + (hi >> 1)).clamp(22, 62) as u8, (58 + v + hi).clamp(36, 90) as u8, (26 + (v >> 2)).clamp(16, 46) as u8];
        push_lush_conifer_spray(&mut prims, orig, [az.cos(), pitch, az.sin()], len, hw, roll, col, 132, CatalogMaterialId::AlderLeaf);
        leaves += 1;
    }
    (prims, leaves)
}

// ============================================================================
// 3. Four Distinct Ground-Hugging Olympic Rainforest Undergrowth BLASes
//    (ZERO Identical Bare-Stemmed Umbrella Shrubs! ZERO Cutbank Dirt Cubes!)
// ============================================================================

/// Undergrowth 1: **Low Ground-Hugging Waxy Evergreen Salal Cushion Mound** (`y = -12..+175 Q8`).

/// and replaces ugly rectangular cutbanks with authentic organic forest-floor debris!).
fn build_mossy_deadfall_blas(seed: u32) -> Vec<Wbvh2Prim> {
    let mut prims = Vec::with_capacity(96);
    let mut rng = seed ^ 0xDEAD_FA10;
    let flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    // Main crooked mossy rotting branch lying snugly along ground (`x in -240..+240`)
    prims.push(Wbvh2Prim::capsule_raw([-230, 8, -28], [-60, 22, 18], 26, 22, CatalogMaterialId::NurseLogWood as u16, flags, 11, 0, [58, 46, 34], 234));
    prims.push(Wbvh2Prim::capsule_raw([-60, 22, 18], [115, 16, -12], 22, 16, CatalogMaterialId::RiparianMoss as u16, flags, 17, 0, [42, 62, 28], 228));
    prims.push(Wbvh2Prim::capsule_raw([115, 16, -12], [245, 4, 24], 16, 7, CatalogMaterialId::NurseLogWood as u16, flags, 23, 0, [56, 44, 34], 236));
    // 5 gnarled side twigs & mossy root spurs
    for k in 0..5usize {
        let bx = -160 + (k as i32) * 82;
        let side = if (k & 1) == 0 { 1.0 } else { -1.0 };
        let len = 85.0 + f64::from(next_u32(&mut rng) & 63) * 1.4;
        let end = [bx + ((next_u32(&mut rng) & 63) as i32) - 32, 6 + ((next_u32(&mut rng) & 31) as i32), (side * len) as i32];
        prims.push(Wbvh2Prim::capsule_raw([bx, 18, 0], end, 11, 4, CatalogMaterialId::ExposedRootWrack as u16, flags, (k * 19 + 3) as i32, 0, [54, 46, 34], 234));
    }
    // 3 low velvety moss cushions tucked along the log top
    for &(mx, mz, r) in &[(-110, 12, 34.0), (24, 6, 38.0), (132, -8, 28.0)] {
        push_smooth_sphere(&mut prims, [mx, 22, mz], r, 6, 10, CatalogMaterialId::RiparianMoss, flags, [40, 62, 28], 226);
    }
    prims
}

pub fn calibrate_catalog_pbr_surfaces(surfaces: &mut [MeasuredPbrSurfaceV7]) {
    calibrate_v10_layer(surfaces);
    for (slot_idx, surf) in surfaces.iter_mut().enumerate() {
        let side = surf.side;
        if side == 0 || surf.base_words.len() != side * side {
            continue;
        }
        let inv_side = 1.0 / (side as f64);

        match slot_idx {
            // Slot 0: High-Contrast Stepped Split-Slate Micro-Cleft Depth (ZERO Voronoi cracks!)
            0 => {
                let eval_slate_h = |uf: f64, vf: f64| -> (f64, f64, f64, f64) {
                    let s_macro = vnoise_periodic_f64(uf * 4.0, vf * 10.0, 4, 10, 0x51A7_1101);
                    let s_mid = vnoise_periodic_f64(uf * 12.0, vf * 28.0, 12, 28, 0x51A7_1102);
                    let s_cleft = vnoise_periodic_f64(uf * 28.0, vf * 64.0, 28, 64, 0x51A7_1103);
                    let s_micro = vnoise_periodic_f64(uf * 96.0, vf * 96.0, 96, 96, 0x51A7_1104);
                    let raw = 0.44 * s_macro + 0.30 * s_mid + 0.18 * s_cleft + 0.08 * s_micro;
                    // Stepped metamorphic slate fracture shelves (flat cleaved flake planes + crisp risers!)
                    let scaled = raw * 5.0;
                    let tier = scaled.floor();
                    let frac = scaled - tier;
                    // Steep S-curve creates crisp flat terrace flakes & distinct micro-step ledges!
                    let sharp = if frac < 0.72 {
                        (frac / 0.72) * 0.18
                    } else {
                        0.18 + ((frac - 0.72) / 0.28) * 0.82
                    };
                    let terraced = ((tier + sharp) / 5.0).clamp(0.0, 1.0);
                    let is_riser = ((frac - 0.70) / 0.14).clamp(0.0, 1.0) * (1.0 - ((frac - 0.88) / 0.12).clamp(0.0, 1.0));
                    (terraced, is_riser, s_cleft, s_micro)
                };

                for y in 0..side {
                    let vf = (y as f64) * inv_side;
                    for x in 0..side {
                        let uf = (x as f64) * inv_side;
                        let idx = y * side + x;
                        let (h0, riser, cleft, micro) = eval_slate_h(uf, vf);
                        let eps = inv_side * 1.25;
                        let (hx, _, _, _) = eval_slate_h(uf + eps, vf);
                        let (hy, _, _, _) = eval_slate_h(uf, vf + eps);

                        // Crisp stepped cleavage tangent normals (`±56`) catching real grazing light!
                        let out_tnx = (((h0 - hx) * 260.0).round() as i32).clamp(-56, 56);
                        let out_tny = (((h0 - hy) * 290.0).round() as i32).clamp(-58, 58);

                        // Deep dark wet charcoal split-slate albedo with mineral strata contrast (`24..60`)
                        let mica = ((micro - 0.82) / 0.18).clamp(0.0, 1.0) * 9.0;
                        let base_v = (25.0 + h0 * 28.0 + (cleft - 0.5) * 8.0 + mica - riser * 6.0).clamp(22.0, 60.0);
                        let out_r = (base_v * 0.90).round().clamp(20.0, 56.0) as u32;
                        let out_g = (base_v * 0.97).round().clamp(22.0, 59.0) as u32;
                        let out_b = (base_v * 1.08).round().clamp(25.0, 64.0) as u32;

                        // Dramatic physical split-slate roughness contrast (`78..188`):
                        // smooth cleaved flakes (`78..108`) catch grazing window sheen;
                        // stepped fracture risers & micro-pits stay matte charcoal (`152..188`)!
                        let out_ro = (118.0 - h0 * 34.0 + riser * 62.0 + (0.5 - cleft) * 26.0 - mica * 2.5)
                            .round()
                            .clamp(78.0, 188.0) as u32;
                        // High uniform AO (`196..252`) -> subtle cleft micro-shadow, ZERO Voronoi black webs!
                        let out_ao = (232.0 + h0 * 20.0 - riser * 32.0).round().clamp(196.0, 252.0) as u32;
                        let out_h = (96.0 + h0 * 144.0).round().clamp(90.0, 244.0) as u32;

                        surf.base_words[idx] = out_r | (out_g << 8) | (out_b << 16) | (out_ro << 24);
                        surf.detail_words[idx] = ((out_tnx + 128) as u32)
                            | (((out_tny + 128) as u32) << 8)
                            | (out_ao << 16)
                            | (out_h << 24);
                    }
                }
                recompute_surface_means(surf);
            }

            // Slot 1: Fiber-Level Open-Pore Matte vs. Satin-Oiled Smoked Oak + Deep Beveled Plank Seams!
            1 => {
                for y in 0..side {
                    let vf = (y as f64) * inv_side;
                    let band_id = if y < side / 2 { 0u32 } else { 1u32 };
                    let band_tone = if band_id == 0 { 1.04 } else { 0.93 };
                    let d_seam = (y.min(side - y)).min(y.abs_diff(side / 2)) as f64;
                    let seam_mask = ((3.4 - d_seam) / 3.4).clamp(0.0, 1.0);

                    for x in 0..side {
                        let uf = (x as f64) * inv_side;
                        let idx = y * side + x;

                        let warp_lo = vnoise_periodic_f64(uf * 4.0, vf * 12.0, 4, 12, 0x0A41_1111 + band_id);
                        let warp_hi = vnoise_periodic_f64(uf * 12.0, vf * 48.0, 12, 48, 0x0A41_2222 + band_id);
                        let ring_phase = (vf * 28.0 + (warp_lo - 0.5) * 3.4 + (warp_hi - 0.5) * 0.52) * std::f64::consts::TAU;
                        let ring_wave = 0.5 + 0.5 * ring_phase.sin();
                        let latewood = ring_wave.powf(3.0);

                        // Crisp linear oak wood fibers along U=X + distinct open oak vessel pores!
                        let fiber_f = vnoise_periodic_f64(uf * 10.0, vf * 128.0, 10, 128, 0x0A41_3333 + band_id);
                        let fiber_micro = vnoise_periodic_f64(uf * 20.0, vf * 224.0, 20, 224, 0x0A41_4444 + band_id);
                        let pore_n = vnoise_periodic_f64(uf * 14.0, vf * 176.0, 14, 176, 0x0A41_5555 + band_id);
                        let pore_mask = ((pore_n - 0.73) / 0.18).clamp(0.0, 1.0);
                        let ray_n = vnoise_periodic_f64(uf * 24.0, vf * 20.0, 24, 20, 0x0A41_6666);
                        let ray_fleck = ((ray_n - 0.74) / 0.22).clamp(0.0, 1.0) * 0.14;

                        let grain_bright = (0.76
                            + 0.24 * (1.0 - latewood)
                            + (fiber_f - 0.5) * 0.20
                            + (fiber_micro - 0.5) * 0.10
                            + ray_fleck
                            - pore_mask * 0.44)
                            * band_tone
                            * (1.0 - 0.72 * seam_mask);

                        let out_r = (164.0 * grain_bright).round().clamp(18.0, 206.0) as u32;
                        let out_g = (112.0 * grain_bright * (1.0 - 0.08 * latewood)).round().clamp(12.0, 152.0) as u32;
                        let out_b = (68.0 * grain_bright * (1.0 - 0.12 * latewood)).round().clamp(8.0, 100.0) as u32;

                        // Dramatic physical roughness contrast: silky satin-oiled wood (`52..84`) vs.
                        // dry matte open vessel pores (`212..236`) & deep plank bevel seams (`228`)!
                        let base_ro = 62.0 + latewood * 20.0 + (0.5 - fiber_f) * 18.0 - ray_fleck * 28.0;
                        let out_ro = (base_ro * (1.0 - pore_mask) + 226.0 * pore_mask)
                            .max(seam_mask * 228.0)
                            .round()
                            .clamp(52.0, 238.0) as u32;

                        let ring_deriv = ring_phase.cos() * 26.0;
                        let pore_deriv = -52.0 * pore_mask;
                        let seam_deriv = if seam_mask > 0.05 {
                            if (y < side / 2 && y < 5) || (y >= side / 2 && y - side / 2 < 5) { 74.0 * seam_mask } else { -74.0 * seam_mask }
                        } else {
                            0.0
                        };
                        let out_tnx = (((fiber_micro - 0.5) * 18.0 - pore_mask * 16.0).round() as i32).clamp(-64, 64);
                        let out_tny = ((ring_deriv + (fiber_f - 0.5) * 28.0 + pore_deriv + seam_deriv).round() as i32).clamp(-96, 96);
                        let out_ao = (246.0 * (1.0 - 0.64 * pore_mask) * (1.0 - 0.78 * seam_mask)).round().clamp(42.0, 252.0) as u32;
                        let out_h = (204.0 - latewood * 24.0 - pore_mask * 108.0 - seam_mask * 152.0).round().clamp(12.0, 244.0) as u32;

                        surf.base_words[idx] = out_r | (out_g << 8) | (out_b << 16) | (out_ro << 24);
                        surf.detail_words[idx] = ((out_tnx + 128) as u32)
                            | (((out_tny + 128) as u32) << 8)
                            | (out_ao << 16)
                            | (out_h << 24);
                    }
                }
                recompute_surface_means(surf);
            }

            // Slot 7: Crisp Brushed Western Red Cedar Vertical Slats + Matte V-Grooves
            7 => {
                for y in 0..side {
                    let vf = (y as f64) * inv_side;
                    for x in 0..side {
                        let uf = (x as f64) * inv_side;
                        let idx = y * side + x;
                        let w = surf.base_words[idx];
                        let d = surf.detail_words[idx];
                        let r = f64::from(w & 255);
                        let g = f64::from((w >> 8) & 255);
                        let b = f64::from((w >> 16) & 255);
                        let orig_ao = f64::from((d >> 16) & 255);
                        let fiber = vnoise_periodic_f64(uf * 144.0, vf * 12.0, 144, 12, 0xCEDA_7701);
                        let pore = ((vnoise_periodic_f64(uf * 192.0, vf * 18.0, 192, 18, 0xCEDA_7702) - 0.76) / 0.16).clamp(0.0, 1.0);
                        // 8 crisp vertical tongue-and-groove slat seams across U
                        let slat_pos = (uf * 8.0).fract();
                        let groove = ((0.055 - slat_pos.min(1.0 - slat_pos)) / 0.055).clamp(0.0, 1.0);
                        let mod_b = (0.86 + (fiber - 0.5) * 0.24 - pore * 0.28) * (1.0 - 0.62 * groove);
                        let out_r = (r * mod_b).round().clamp(16.0, 210.0) as u32;
                        let out_g = (g * mod_b).round().clamp(12.0, 174.0) as u32;
                        let out_b = (b * mod_b).round().clamp(9.0, 134.0) as u32;
                        let out_ro = (94.0 + (0.5 - fiber) * 32.0 + pore * 88.0 + groove * 96.0).round().clamp(78.0, 224.0) as u32;
                        let out_tnx = (((fiber - 0.5) * 34.0 + if slat_pos < 0.06 { 64.0 * groove } else if slat_pos > 0.94 { -64.0 * groove } else { 0.0 }).round() as i32).clamp(-84, 84);
                        let out_tny = (((d >> 8) & 255) as i32 - 128).clamp(-64, 64);
                        let out_ao = (orig_ao * (1.0 - 0.35 * pore) * (1.0 - 0.65 * groove)).round().clamp(48.0, 250.0) as u32;
                        let out_h = (196.0 - pore * 64.0 - groove * 128.0).round().clamp(16.0, 240.0) as u32;
                        surf.base_words[idx] = out_r | (out_g << 8) | (out_b << 16) | (out_ro << 24);
                        surf.detail_words[idx] = ((out_tnx + 128) as u32)
                            | (((out_tny + 128) as u32) << 8)
                            | (out_ao << 16)
                            | (out_h << 24);
                    }
                }
                recompute_surface_means(surf);
            }
            _ => {}
        }
    }
}

/// Load all 8 REAL `512×512` Poly Haven CC0-1.0 PBR sets, apply `v11` high-contrast calibration,
/// and pack into locked `#447` `WPBR1`!
pub fn load_calibrated_catalog_wpbr1_atlas(
    cache_dir: &Path,
    tex_dim: usize,
) -> Result<(Vec<MeasuredPbrSurfaceV7>, Vec<u32>, Wpbr1Audit), String> {
    let (mut surfaces, _, _) = load_polyhaven_wpbr1_atlas(cache_dir, tex_dim)?;
    calibrate_catalog_pbr_surfaces(&mut surfaces);
    let (words, audit) = build_wpbr1_atlas(&surfaces)?;
    let _ = validate_wpbr1(&words)?;
    Ok((surfaces, words, audit))
}

/// Deterministic offline fallback calibrated `v11` `WPBR1` atlas for zero-network CI tests.
pub fn build_offline_calibrated_catalog_wpbr1_atlas(
    tex_dim: usize,
) -> Result<(Vec<MeasuredPbrSurfaceV7>, Vec<u32>, Wpbr1Audit), String> {
    let (mut surfaces, _, _) = build_offline_wpbr1_atlas(tex_dim)?;
    calibrate_catalog_pbr_surfaces(&mut surfaces);
    let (words, audit) = build_wpbr1_atlas(&surfaces)?;
    let _ = validate_wpbr1(&words)?;
    Ok((surfaces, words, audit))
}

#[allow(clippy::too_many_arguments)]
fn push_sculpted_stone_block(
    prims: &mut Vec<Wbvh2Prim>,
    center: [f64; 3],
    radii: [f64; 3],
    yaw: f64,
    pitch: f64,
    mat: CatalogMaterialId,
    flags: u16,
    col: [u8; 3],
    roughness: u8,
    seed: u32,
) {
    let stacks = 5usize;
    let slices = 8usize;
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let p0 = f64::from(seed & 255) * 0.025;
    let p1 = f64::from((seed >> 8) & 255) * 0.025;

    let mut grid: Vec<Vec<([i32; 3], [i32; 3], [i32; 2])>> = Vec::with_capacity(stacks + 1);
    for st in 0..=stacks {
        let v = (st as f64) / (stacks as f64);
        let phi = v * std::f64::consts::PI;
        let (sphi, cphi) = phi.sin_cos();
        let mut ring = Vec::with_capacity(slices + 1);
        for sl in 0..=slices {
            let u = (sl as f64) / (slices as f64);
            let th = u * std::f64::consts::TAU;
            let (sth, cth) = th.sin_cos();
            // Slightly flattened masonry faces + organic rock hammer irregularity
            let nx0 = sphi * cth;
            let ny0 = cphi;
            let nz0 = sphi * sth;
            let bump = 1.0 + 0.11 * (3.0 * th + p0).sin() * sphi + 0.08 * (2.0 * phi + p1).cos();
            // Flatten top & bottom slightly so dry-stone courses seat cleanly on each other!
            let lx = nx0 * radii[0] * bump;
            let ly = (ny0.signum() * ny0.abs().powf(0.82)) * radii[1] * bump;
            let lz = nz0 * radii[2] * bump;
            // Pitch then yaw
            let py = ly * cp - lz * sp;
            let pz = ly * sp + lz * cp;
            let wx = center[0] + lx * cy - pz * sy;
            let wy = center[1] + py;
            let wz = center[2] + lx * sy + pz * cy;

            let rny = ny0 * cp - nz0 * sp;
            let rnz = ny0 * sp + nz0 * cp;
            let rnx = nx0 * cy - rnz * sy;
            let rnz2 = nx0 * sy + rnz * cy;
            let n = normalize_q9_int(
                (rnx * 4096.0).round() as i64,
                (rny * 4096.0).round() as i64,
                (rnz2 * 4096.0).round() as i64,
            );
            let uv = [(u * 4096.0).round() as i32, (v * 4096.0).round() as i32];
            ring.push(([wx.round() as i32, wy.round() as i32, wz.round() as i32], n, uv));
        }
        grid.push(ring);
    }
    for st in 0..stacks {
        for sl in 0..slices {
            let (a, na, ua) = grid[st][sl];
            let (b, nb, ub) = grid[st + 1][sl];
            let (c, nc, uc) = grid[st + 1][sl + 1];
            let (d, nd, ud) = grid[st][sl + 1];
            if st > 0 {
                if let Some(t) = Wbvh2Prim::smooth_triangle_raw(a, b, c, na, nb, nc, ua, ub, uc, mat as u16, flags, col, roughness, true) {
                    prims.push(t);
                }
            }
            if st + 1 < stacks {
                if let Some(t) = Wbvh2Prim::smooth_triangle_raw(a, c, d, na, nc, nd, ua, uc, ud, mat as u16, flags, col, roughness, true) {
                    prims.push(t);
                }
            }
        }
    }
}

/// Craft Structure 1: **Stacked Dry-Stone Masonry Bloomery Kiln** (matching Nano Banana reference!).
/// - 7 staggered interlocking courses of ~88 sculpted 3D river/fieldstone masonry blocks,
/// - Arched firebox mouth (`az = 0`, rotated at instance time to face the anvil & camera!) with
///   5 radial arch keystones,
/// - Deep dark soot-lined inner chamber, 5 crossed charred firewood logs, grey-charcoal ash spill
///   apron, and an open circular stone chimney flue at `y = 278 Q8`!
fn build_dry_stone_bloomery_kiln_blas(seed: u32) -> Vec<Wbvh2Prim> {
    let mut prims = Vec::with_capacity(6400);
    let mut rng = seed ^ 0xB100_0011;
    let stone_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    let wood_flags = MAT_FLAG_POROUS_WETTABLE;

    // 1. Sooty recessed inner mortar drum with arched firebox cutout (gives deep shadow crevices between stones!)
    let inner_rings = 8usize;
    let inner_segs = 18usize;
    let mut igrid: Vec<Vec<([i32; 3], [i32; 3], [i32; 2])>> = Vec::with_capacity(inner_rings + 1);
    for ri in 0..=inner_rings {
        let f = (ri as f64) / (inner_rings as f64);
        let y = -16.0 + f * 282.0;
        let rad = 148.0 * (1.0 - 0.34 * f);
        let mut ring = Vec::with_capacity(inner_segs + 1);
        for si in 0..=inner_segs {
            let a = (si as f64) * std::f64::consts::TAU / (inner_segs as f64);
            let p = [(a.cos() * rad).round() as i32, y.round() as i32, (a.sin() * rad).round() as i32];
            let n = normalize_q9_int((a.cos() * 4096.0).round() as i64, 180, (a.sin() * 4096.0).round() as i64);
            let uv = [((si as f64) / (inner_segs as f64) * 4096.0).round() as i32, (f * 4096.0).round() as i32];
            ring.push((p, n, uv));
        }
        igrid.push(ring);
    }
    for ri in 0..inner_rings {
        let f_mid = ((ri as f64) + 0.5) / (inner_rings as f64);
        let y_mid = -16.0 + f_mid * 282.0;
        for si in 0..inner_segs {
            let a_mid = ((si as f64) + 0.5) * std::f64::consts::TAU / (inner_segs as f64);
            // Leave genuine open firebox mouth around `az = 0` (`|az| < 0.44 rad`, `y < 126 Q8`)!
            let da = (a_mid.sin()).atan2(a_mid.cos()).abs();
            if y_mid < 126.0 && da < 0.44 {
                continue;
            }
            let (p00, n00, u00) = igrid[ri][si];
            let (p10, n10, u10) = igrid[ri + 1][si];
            let (p01, n01, u01) = igrid[ri][si + 1];
            let (p11, n11, u11) = igrid[ri + 1][si + 1];
            if let Some(t1) = Wbvh2Prim::smooth_triangle_raw(p00, p10, p11, n00, n10, n11, u00, u10, u11, CatalogMaterialId::DefaultStone as u16, stone_flags, [32, 28, 25], 242, true) {
                prims.push(t1);
            }
            if let Some(t2) = Wbvh2Prim::smooth_triangle_raw(p00, p11, p01, n00, n11, n01, u00, u11, u01, CatalogMaterialId::DefaultStone as u16, stone_flags, [32, 28, 25], 242, true) {
                prims.push(t2);
            }
        }
    }
    // Deep charcoal fire chamber back-wall & glowing floor bed
    push_beveled_box(&mut prims, -26, -12, 18, 0, 124, 124, 4, 0.0, 1.0, 1.0, [0.0, 0.0], CatalogMaterialId::DefaultStone, stone_flags, [24, 21, 19], 244);

    // 2. 7 Staggered Interlocking Dry-Stone Masonry Courses (~86 sculpted individual river/fieldstones!)
    let courses: [(f64, f64, usize, f64); 7] = [
        (16.0, 166.0, 14, 24.0),
        (56.0, 159.0, 14, 23.0),
        (96.0, 151.0, 13, 22.0),
        (136.0, 142.0, 13, 22.0),
        (176.0, 132.0, 12, 21.0),
        (216.0, 121.0, 11, 20.0),
        (254.0, 110.0, 10, 19.0),
    ];
    for (ci, &(cy, rad, count, ry)) in courses.iter().enumerate() {
        let stagger = if (ci & 1) == 1 { std::f64::consts::PI / (count as f64) } else { 0.0 };
        for si in 0..count {
            let az = stagger + (si as f64) * std::f64::consts::TAU / (count as f64)
                + (f64::from(next_u32(&mut rng) & 15) - 8.0) * 0.008;
            let da = (az.sin()).atan2(az.cos()).abs();
            // Carve arched firebox opening around `az = 0` on lower 3 courses!
            let arch_cut = match ci {
                0 | 1 => 0.48,
                2 => 0.36,
                _ => -1.0,
            };
            if da < arch_cut {
                continue;
            }
            let r_j = rad + (f64::from(next_u32(&mut rng) & 15) - 8.0) * 0.9;
            let cx = az.cos() * r_j;
            let cz = az.sin() * r_j;
            let arc_half = (std::f64::consts::PI * rad / (count as f64)) * 0.96;
            let rad_t = arc_half * (0.92 + f64::from(next_u32(&mut rng) & 15) * 0.01);
            let rad_r = 28.0 + f64::from(next_u32(&mut rng) & 15) * 0.7;
            let rad_y = ry * (0.90 + f64::from(next_u32(&mut rng) & 15) * 0.014);
            let tone = ((next_u32(&mut rng) & 31) as i32) - 16;
            // Soot darkening near the firebox lip, warm lichen/moss flecks near upper rim!
            let soot = if ci <= 3 && da < 0.78 { -28 } else { 0 };
            let moss_rim = ci >= 5 && (si % 3 == 0);
            let (mat, col) = if moss_rim {
                (CatalogMaterialId::GraniteBoulder, [(112 + tone).clamp(76, 152) as u8, (128 + tone).clamp(88, 168) as u8, (96 + tone).clamp(66, 134) as u8])
            } else {
                (CatalogMaterialId::GraniteBoulder, [(144 + tone + soot).clamp(64, 184) as u8, (136 + tone + soot).clamp(60, 176) as u8, (124 + tone + soot).clamp(54, 162) as u8])
            };
            let pitch = (f64::from(next_u32(&mut rng) & 15) - 8.0) * 0.012;
            push_sculpted_stone_block(
                &mut prims,
                [cx, cy + (f64::from(next_u32(&mut rng) & 7) - 4.0), cz],
                [rad_r, rad_y, rad_t],
                -az,
                pitch,
                mat,
                stone_flags,
                col,
                218,
                (ci as u32) * 97 + (si as u32) * 17 + seed,
            );
        }
    }

    // 3. 5 Radial Arched Keystones framing the firebox mouth (`x ≈ +148`, `y ≈ 118..146`)!
    for ki in 0..5usize {
        let t = ((ki as f64) - 2.0) / 2.0; // -1..+1
        let ang = t * 0.92;
        let kz = ang.sin() * 68.0;
        let ky = 84.0 + ang.cos() * 58.0;
        let kx = 148.0 - (ky / 280.0) * 28.0;
        push_sculpted_stone_block(
            &mut prims,
            [kx, ky, kz],
            [28.0, 20.0, 22.0],
            0.0,
            ang * 0.65,
            CatalogMaterialId::GraniteBoulder,
            stone_flags,
            [116, 108, 98],
            224,
            0xA8C0 + (ki as u32) * 31,
        );
    }

    // 4. 5 Crossed Charred Firewood Logs inside the firebox + Ash & Charcoal Spill Apron!
    let logs: [([i32; 3], [i32; 3], i32); 5] = [
        ([58, 16, -42], [154, 48, 22], 12),
        ([64, 18, 40], [148, 56, -24], 11),
        ([42, 24, 0], [168, 22, 8], 13),
        ([76, 12, -22], [176, 16, -34], 10),
        ([84, 14, 24], [172, 20, 38], 10),
    ];
    for (li, &(p0, p1, r)) in logs.iter().enumerate() {
        prims.push(Wbvh2Prim::capsule_raw(p0, p1, r, r - 2, CatalogMaterialId::NurseLogWood as u16, wood_flags, (li * 29) as i32, 0, [30, 24, 20], 238));
    }
    // Mottled grey-ash & black-charcoal hearth spill apron extending cleanly forward (`+X`)
    for ai in 0..8usize {
        let a = ((ai as f64) - 3.5) * 0.24;
        let r = 164.0 + f64::from(next_u32(&mut rng) & 31) * 1.4;
        push_sculpted_stone_block(
            &mut prims,
            [a.cos() * r, 4.0, a.sin() * r * 0.72],
            [24.0, 7.0, 22.0],
            a,
            0.0,
            CatalogMaterialId::DefaultStone,
            stone_flags,
            if (ai & 1) == 0 { [74, 72, 70] } else { [32, 30, 30] },
            242,
            0xA540 + (ai as u32) * 13,
        );
    }
    prims
}

/// Craft Structure 2: **Carved Basalt Stone Anvil** (`height = 162 Q8`, working face `y = 162 Q8`,
/// tapered horn pointing `-X` toward the bloomery kiln, charcoal-dusted earth ring around base!).
fn build_carved_basalt_anvil_blas(seed: u32) -> Vec<Wbvh2Prim> {
    let mut prims = Vec::with_capacity(1400);
    let mut rng = seed ^ 0xA471_0011;
    let stone_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    let basalt_dark = [58, 60, 64];
    let basalt_face = [76, 78, 84];

    // 1. Stepped Flared Chiseled Basalt Base Foot (`y = -18..36 Q8`)
    push_beveled_box(&mut prims, 0, -18, 18, 0, 88, 66, 5, 0.0, 1.4, 1.4, [0.1, 0.2], CatalogMaterialId::DefaultStone, stone_flags, basalt_dark, 182);
    push_beveled_box(&mut prims, 0, 16, 40, 0, 72, 54, 4, 0.0, 1.4, 1.4, [0.3, 0.1], CatalogMaterialId::DefaultStone, stone_flags, [62, 64, 68], 174);

    // 2. Smooth Swept Concave Hourglass Waist (`y = 38..112 Q8`, 8-ring × 12-seg outward-wound loft!)
    let w_rings = 8usize;
    let w_segs = 12usize;
    let mut wgrid: Vec<Vec<([i32; 3], [i32; 3], [i32; 2])>> = Vec::with_capacity(w_rings + 1);
    for ri in 0..=w_rings {
        let f = (ri as f64) / (w_rings as f64);
        let y = 38.0 + f * 74.0;
        let pinch = 1.0 - 0.34 * (f * std::f64::consts::PI).sin();
        let rx = (64.0 + 28.0 * f) * pinch;
        let rz = (48.0 + 8.0 * f) * pinch;
        let mut ring = Vec::with_capacity(w_segs + 1);
        for si in 0..=w_segs {
            let a = (si as f64) * std::f64::consts::TAU / (w_segs as f64);
            // Slightly squared-off chiseled stone superellipse (`|cos|^0.78`)!
            let cx = a.cos().signum() * a.cos().abs().powf(0.78);
            let cz = a.sin().signum() * a.sin().abs().powf(0.78);
            let p = [(cx * rx).round() as i32, y.round() as i32, (cz * rz).round() as i32];
            let n = normalize_q9_int((cx * 4096.0).round() as i64, 0, (cz * 4096.0).round() as i64);
            let uv = [((si as f64) / (w_segs as f64) * 4096.0).round() as i32, (f * 4096.0).round() as i32];
            ring.push((p, n, uv));
        }
        wgrid.push(ring);
    }
    for ri in 0..w_rings {
        for si in 0..w_segs {
            let (p00, n00, u00) = wgrid[ri][si];
            let (p10, n10, u10) = wgrid[ri + 1][si];
            let (p01, n01, u01) = wgrid[ri][si + 1];
            let (p11, n11, u11) = wgrid[ri + 1][si + 1];
            if let Some(t1) = Wbvh2Prim::smooth_triangle_raw(p00, p10, p11, n00, n10, n11, u00, u10, u11, CatalogMaterialId::DefaultStone as u16, stone_flags, [64, 66, 70], 168, true) {
                prims.push(t1);
            }
            if let Some(t2) = Wbvh2Prim::smooth_triangle_raw(p00, p11, p01, n00, n11, n01, u00, u11, u01, CatalogMaterialId::DefaultStone as u16, stone_flags, [64, 66, 70], 168, true) {
                prims.push(t2);
            }
        }
    }

    // 3. Broad Chiseled Working Body, Heel & Crisp Flat Forging Face (`y = 108..162 Q8`, `x in -82..+136`)!
    push_beveled_box(&mut prims, 22, 108, 162, 0, 114, 54, 5, 0.0, 1.8, 1.4, [0.2, 0.3], CatalogMaterialId::DefaultStone, stone_flags, basalt_face, 140);
    // Slight step-down shelf at base of horn (`x = -88..-68, y = 114..154`)
    push_beveled_box(&mut prims, -86, 114, 152, 0, 22, 44, 4, 0.0, 1.2, 1.2, [0.0, 0.0], CatalogMaterialId::DefaultStone, stone_flags, [70, 72, 76], 148);

    // 4. Swept Tapered Conical Blacksmith Horn pointing `-X` (`x = -96..-216 Q8`, `y_top = 152 -> 142 Q8`)!
    let h_rings = 9usize;
    let h_segs = 12usize;
    let mut hgrid: Vec<Vec<([i32; 3], [i32; 3], [i32; 2])>> = Vec::with_capacity(h_rings + 1);
    for ri in 0..=h_rings {
        let f = (ri as f64) / (h_rings as f64);
        let x = -94.0 - f * 122.0;
        let cy = 132.0 + f * 12.0;
        let ry = (22.0 * (1.0 - 0.80 * f)).max(4.0);
        let rz = (38.0 * (1.0 - 0.84 * f)).max(4.5);
        let mut ring = Vec::with_capacity(h_segs + 1);
        for si in 0..=h_segs {
            let a = (si as f64) * std::f64::consts::TAU / (h_segs as f64);
            let p = [x.round() as i32, (cy + a.sin() * ry).round() as i32, (a.cos() * rz).round() as i32];
            let n = normalize_q9_int(-720, (a.sin() * 4096.0).round() as i64, (a.cos() * 4096.0).round() as i64);
            let uv = [(f * 4096.0).round() as i32, ((si as f64) / (h_segs as f64) * 4096.0).round() as i32];
            ring.push((p, n, uv));
        }
        hgrid.push(ring);
    }
    for ri in 0..h_rings {
        for si in 0..h_segs {
            let (p00, n00, u00) = hgrid[ri][si];
            let (p10, n10, u10) = hgrid[ri + 1][si];
            let (p01, n01, u01) = hgrid[ri][si + 1];
            let (p11, n11, u11) = hgrid[ri + 1][si + 1];
            if let Some(t1) = Wbvh2Prim::smooth_triangle_raw(p00, p10, p11, n00, n10, n11, u00, u10, u11, CatalogMaterialId::DefaultStone as u16, stone_flags, basalt_face, 146, true) {
                prims.push(t1);
            }
            if let Some(t2) = Wbvh2Prim::smooth_triangle_raw(p00, p11, p01, n00, n11, n01, u00, u11, u01, CatalogMaterialId::DefaultStone as u16, stone_flags, basalt_face, 146, true) {
                prims.push(t2);
            }
        }
    }
    // Rounded closed horn tip cap
    push_smooth_sphere(&mut prims, [-216, 144, 0], 5.5, 5, 8, CatalogMaterialId::DefaultStone, stone_flags, basalt_face, 146);

    // 5. Charcoal-Dusted Earth Ring & Scattered Dark Forge Charcoal Chunks around the anvil pedestal!
    for ci in 0..14usize {
        let a = (ci as f64) * std::f64::consts::TAU / 14.0 + f64::from(next_u32(&mut rng) & 15) * 0.02;
        let rad = 96.0 + f64::from(next_u32(&mut rng) & 63) * 1.4;
        push_sculpted_stone_block(
            &mut prims,
            [a.cos() * rad, 3.0, a.sin() * rad * 0.85],
            [14.0 + f64::from(next_u32(&mut rng) & 7), 6.0, 12.0 + f64::from(next_u32(&mut rng) & 7)],
            a,
            0.0,
            CatalogMaterialId::DefaultStone,
            stone_flags,
            [26, 25, 26],
            242,
            0xC4A0 + (ci as u32) * 19,
        );
    }
    prims
}

/// Craft Structure 3: **Rustic Hand-Hewn Cedar 3-Tier `WaveScroll` Shelf Tucked Into a Mossy
/// Stratified Limestone Outcrop** (matching right side of Nano Banana reference!).
/// Local `+Z` is the rock outcrop behind; local `-Z` is the open front of the scroll shelf!
fn build_limestone_outcrop_and_scroll_shelf_blas(seed: u32) -> Vec<Wbvh2Prim> {
    let mut prims = Vec::with_capacity(4200);
    let mut rng = seed ^ 0x5C80_0011;
    let stone_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    let wood_flags = MAT_FLAG_POROUS_WETTABLE;

    // 1. Stratified Weathered Mossy Limestone Cliff Outcrop wrapping behind & beside the shelf (`z = +48..+290`)!
    //    4 horizontally bedded sedimentary limestone ledges + overhanging moss cushions!
    let ledges: [([f64; 3], [f64; 3], f64, [u8; 3]); 14] = [
        // Lower foundation limestone blocks
        ([-195.0, 42.0, 132.0], [118.0, 56.0, 88.0], 0.08, [148, 146, 138]),
        ([20.0, 46.0, 162.0], [148.0, 58.0, 96.0], -0.05, [154, 152, 142]),
        ([218.0, 44.0, 138.0], [122.0, 56.0, 92.0], 0.12, [146, 144, 136]),
        // Second horizontal stratum (with natural deep bedding shadow seam!)
        ([-175.0, 124.0, 146.0], [124.0, 46.0, 92.0], -0.06, [162, 160, 150]),
        ([18.0, 132.0, 174.0], [152.0, 48.0, 98.0], 0.04, [158, 156, 146]),
        ([206.0, 126.0, 148.0], [130.0, 46.0, 96.0], -0.10, [152, 150, 140]),
        // Third stratum
        ([-148.0, 206.0, 156.0], [134.0, 48.0, 96.0], 0.07, [156, 154, 144]),
        ([36.0, 212.0, 182.0], [156.0, 48.0, 102.0], -0.03, [164, 162, 152]),
        ([212.0, 204.0, 154.0], [128.0, 48.0, 96.0], 0.09, [150, 148, 138]),
        // Dramatic overhanging upper limestone cap rock above the wooden scroll shelf!
        ([-110.0, 294.0, 132.0], [146.0, 52.0, 114.0], -0.05, [160, 162, 146]),
        ([78.0, 306.0, 144.0], [166.0, 54.0, 118.0], 0.06, [156, 160, 144]),
        ([236.0, 286.0, 136.0], [116.0, 48.0, 96.0], -0.08, [148, 152, 138]),
        // Flanking mossy bank stones anchoring the left & right cliff edges into soil
        ([-295.0, 34.0, 74.0], [74.0, 44.0, 68.0], 0.34, [132, 146, 118]),
        ([310.0, 38.0, 82.0], [78.0, 46.0, 70.0], -0.28, [130, 144, 116]),
    ];
    for (li, &(pos, rad, yaw, col)) in ledges.iter().enumerate() {
        push_sculpted_stone_block(&mut prims, pos, rad, yaw, 0.0, CatalogMaterialId::GraniteBoulder, stone_flags, col, 224, 0x1100 + (li as u32) * 37 + seed);
    }
    // Lush velvety green moss caps & overhanging moss pillows crowning the limestone shelves!
    for &(mp, mr) in &[
        ([-140.0, 342.0, 118.0], [112.0, 22.0, 78.0]),
        ([68.0, 354.0, 130.0], [134.0, 24.0, 84.0]),
        ([224.0, 330.0, 122.0], [92.0, 20.0, 68.0]),
        ([-224.0, 168.0, 116.0], [66.0, 16.0, 48.0]),
        ([248.0, 170.0, 118.0], [72.0, 16.0, 52.0]),
    ] {
        push_sculpted_stone_block(&mut prims, mp, mr, 0.1, 0.0, CatalogMaterialId::RiparianMoss, stone_flags, [42, 68, 28], 228, 0x3055);
    }

    // 2. Rustic Hand-Hewn Weathered Cedar 3-Tier `WaveScroll` Shelf (`x in -96..+96`, `y in 0..278`, `z in -42..+44`)
    //    Open front faces `-Z` cleanly toward Resident 2 & cameras!
    let wood_col = [108, 84, 62];
    let wood_dark = [86, 66, 48];
    // Left & right thick vertical timber side panels
    push_beveled_box(&mut prims, -92, -10, 276, 2, 7, 42, 2, 0.0, 1.0, 2.2, [0.1, 0.2], CatalogMaterialId::StudyOakDesk, wood_flags, wood_col, 178);
    push_beveled_box(&mut prims, 92, -10, 276, 2, 7, 42, 2, 0.0, 1.0, 2.2, [0.4, 0.3], CatalogMaterialId::StudyOakDesk, wood_flags, wood_col, 178);
    // Solid rustic wooden plank back panel (`z = +40`)
    push_beveled_box(&mut prims, 0, -4, 274, 42, 92, 5, 1, 0.0, 1.8, 2.2, [0.2, 0.1], CatalogMaterialId::StudyOakDesk, wood_flags, wood_dark, 192);
    // Top overhanging rustic cap plank (`y = 272..282`) + 3 sturdy horizontal shelves (`y = 14, 100, 186`)!
    push_beveled_box(&mut prims, 0, 272, 282, 0, 102, 48, 2, 0.0, 2.0, 1.0, [0.0, 0.5], CatalogMaterialId::StudyOakDesk, wood_flags, [100, 78, 56], 174);
    for &sy in &[12i32, 98, 184] {
        push_beveled_box(&mut prims, 0, sy - 5, sy + 5, 2, 86, 40, 1, 0.0, 1.8, 1.0, [0.3, f64::from(sy) * 0.01], CatalogMaterialId::StudyOakDesk, wood_flags, wood_col, 180);
    }

    // 3. 27 Individual Rolled Cream Parchment `WaveScroll`s stacked organically across all 3 shelves!
    //    Each scroll lies roughly along `Z` so its open rolled cream spiral end faces cleanly out `-Z`!
    for (ti, &sy) in [12i32, 98, 184].iter().enumerate() {
        let base_y = sy + 14;
        // Bottom row of 5 rolls + upper nestled pyramid row of 4 rolls = 9 scrolls per shelf!
        let positions: [(i32, i32, i32); 9] = [
            (-64, base_y, 0), (-32, base_y, 2), (0, base_y, -2), (32, base_y, 1), (62, base_y, -1),
            (-48, base_y + 18, 3), (-16, base_y + 18, -1), (16, base_y + 18, 2), (48, base_y + 18, 0),
        ];
        for (si, &(sx, sy_c, dz_j)) in positions.iter().enumerate() {
            let r = 10 + ((next_u32(&mut rng) & 1) as i32);
            let x_j = ((next_u32(&mut rng) & 7) as i32) - 4;
            let len_z = 36 + ((next_u32(&mut rng) & 7) as i32);
            let tone = ((next_u32(&mut rng) & 15) as i32) - 8;
            let p_col = [
                (220 + tone).clamp(198, 236) as u8,
                (206 + tone).clamp(184, 222) as u8,
                (176 + tone).clamp(154, 196) as u8,
            ];
            let p_front = [sx + x_j, sy_c, -len_z + dz_j];
            let p_back = [sx + x_j + ((si as i32 % 3) - 1) * 3, sy_c, len_z - 6];
            // Cream parchment scroll body (`PRIM_CAPSULE`) + dark hollow rolled core dot at front end!
            prims.push(Wbvh2Prim::capsule_raw(p_front, p_back, r, r, CatalogMaterialId::StudyPaperFolio as u16, 0, (ti * 31 + si * 7) as i32, 0, p_col, 204));
            prims.push(Wbvh2Prim::capsule_raw([p_front[0], p_front[1], p_front[2] - r + 2], [p_front[0], p_front[1], p_front[2] - r - 1], r / 2, r / 2, CatalogMaterialId::StudyLeather as u16, 0, 99, 0, [118, 98, 74], 216));
        }
    }
    prims
}

/// Craft Structure 4: **Organic Mossy Boulder-and-Timber River Weir** spanning `x in [-340..+340]`.
/// Irregular moss-capped Cascade river boulders wedging 3 crooked dark wet weathered cedar/alder
/// spillway timbers (completely replacing any straight boxy red plank!).
fn build_organic_boulder_weir_blas(seed: u32) -> Vec<Wbvh2Prim> {
    let mut prims = Vec::with_capacity(1400);
    let mut rng = seed ^ 0xBE18_0011;
    let stone_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    let wood_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;

    // 1. 14 Irregular Moss-Capped River Boulders wedged across creek neck (heavier abutments on banks,
    //    lower stepped spillway notch in center for frothy water cascade!)
    for bi in 0..14usize {
        let u = (bi as f64) / 13.0; // 0..1
        let x = -345.0 + u * 690.0;
        let bank_factor = (2.0 * u - 1.0).abs(); // 1 on banks, 0 in center spillway
        let z = (u * std::f64::consts::PI).sin() * 44.0 + (f64::from(next_u32(&mut rng) & 31) - 16.0) * 1.4;
        let rx = 44.0 + bank_factor * 38.0 + f64::from(next_u32(&mut rng) & 15);
        let ry = 26.0 + bank_factor * 34.0 + f64::from(next_u32(&mut rng) & 15) * 0.8;
        let rz = 42.0 + bank_factor * 30.0 + f64::from(next_u32(&mut rng) & 15);
        let y = -12.0 + ry * 0.58;
        let tone = ((next_u32(&mut rng) & 23) as i32) - 12;
        let is_mossy = bank_factor > 0.35 || (bi & 1) == 0;
        let col = if is_mossy {
            [(88 + tone).clamp(62, 122) as u8, (108 + tone).clamp(78, 142) as u8, (74 + tone).clamp(52, 102) as u8]
        } else {
            [(94 + tone).clamp(68, 126) as u8, (98 + tone).clamp(72, 130) as u8, (104 + tone).clamp(76, 136) as u8]
        };
        push_sculpted_stone_block(
            &mut prims, [x, y, z], [rx, ry, rz],
            f64::from(next_u32(&mut rng) & 63) * 0.05, 0.0,
            CatalogMaterialId::GraniteBoulder, stone_flags, col, 186, 0x8E10 + (bi as u32) * 29 + seed,
        );
    }

    // 2. 3 Crooked Weathered Wet Dark Cedar Spillway Timbers wedged organically between the boulders!
    let timbers: [([i32; 3], [i32; 3], i32, i32); 3] = [
        ([-320, 28, -8], [-10, 36, 22], 20, 17),
        ([-22, 34, 18], [326, 26, -6], 18, 21),
        ([-250, 14, 24], [240, 16, 28], 15, 14),
    ];
    for (ti, &(p0, p1, r0, r1)) in timbers.iter().enumerate() {
        prims.push(Wbvh2Prim::capsule_raw(p0, p1, r0, r1, CatalogMaterialId::NurseLogWood as u16, wood_flags, (ti * 41) as i32, 0, [68, 56, 44], 228));
    }
    prims
}

// ============================================================================
// 3. Genuine Sub-Centimeter Pinnate Sword Ferns & Fine Cupped Understory
// ============================================================================

/// Helper: emit a single delicate sub-decimeter curved leaf/pinna (2 cupped triangles, razor tip!).
#[allow(clippy::too_many_arguments)]
fn push_fine_leaflet(
    prims: &mut Vec<Wbvh2Prim>,
    origin: [f64; 3],
    dir: [f64; 3],
    len_q8: f64,
    half_w_q8: f64,
    roll: f64,
    col: [u8; 3],
    roughness: u8,
    mat: CatalogMaterialId,
) {
    let flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;
    let dl = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt().max(1e-6);
    let dx = dir[0] / dl;
    let dy = dir[1] / dl;
    let dz = dir[2] / dl;
    let up = if dy.abs() < 0.88 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    let sx0 = dy * up[2] - dz * up[1];
    let sy0 = dz * up[0] - dx * up[2];
    let sz0 = dx * up[1] - dy * up[0];
    let sl = (sx0 * sx0 + sy0 * sy0 + sz0 * sz0).sqrt().max(1e-6);
    let sx = sx0 / sl;
    let sy = sy0 / sl;
    let sz = sz0 / sl;
    let ux = sy * dz - sz * dy;
    let uy = sz * dx - sx * dz;
    let uz = sx * dy - sy * dx;
    let (sr, cr) = roll.sin_cos();
    let rx = sx * cr + ux * sr;
    let ry = sy * cr + uy * sr;
    let rz = sz * cr + uz * sr;
    let nx = -sx * sr + ux * cr;
    let ny = -sy * sr + uy * cr;
    let nz = -sz * sr + uz * cr;

    let p0 = [origin[0].round() as i32, origin[1].round() as i32, origin[2].round() as i32];
    let pt = [
        (origin[0] + dx * len_q8 - nx * half_w_q8 * 0.25).round() as i32,
        (origin[1] + dy * len_q8 - ny * half_w_q8 * 0.25).round() as i32,
        (origin[2] + dz * len_q8 - nz * half_w_q8 * 0.25).round() as i32,
    ];
    let mx = origin[0] + dx * (len_q8 * 0.42);
    let my = origin[1] + dy * (len_q8 * 0.42);
    let mz = origin[2] + dz * (len_q8 * 0.42);
    let cup = half_w_q8 * 0.34;
    let pl = [(mx - rx * half_w_q8 + nx * cup).round() as i32, (my - ry * half_w_q8 + ny * cup).round() as i32, (mz - rz * half_w_q8 + nz * cup).round() as i32];
    let pr = [(mx + rx * half_w_q8 + nx * cup * 0.55).round() as i32, (my + ry * half_w_q8 + ny * cup * 0.55).round() as i32, (mz + rz * half_w_q8 + nz * cup * 0.55).round() as i32];
    if let Some(t1) = Wbvh2Prim::flat_triangle_raw(p0, pl, pt, mat as u16, flags, col, roughness, None) { prims.push(t1); }
    if let Some(t2) = Wbvh2Prim::flat_triangle_raw(p0, pt, pr, mat as u16, flags, col, roughness.saturating_add(6), None) { prims.push(t2); }
}

/// Hero Foliage 1: **Genuine Pinnate Arched PNW Sword Fern Rosette** (`Polystichum munitum`).
/// 16 arching fronds × (curved central rachis + 11 opposing pairs of delicate `2–3 cm` pinnae
/// leaflets = **352 individual fine leaflets per fern!**) — zero blocky flat green triangles!
fn build_pinnate_sword_fern_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(820);
    let mut rng = seed ^ 0xFE82_0011;
    let golden = 2.399_963_229_728_653f64;
    let stem_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_WIND_SWAYABLE;
    let mut leaflets = 0usize;

    for fi in 0..16usize {
        let inner = fi < 6;
        let az = (fi as f64) * golden + f64::from(next_u32(&mut rng) & 15) * 0.025;
        let (sa, ca) = az.sin_cos();
        let rx = -sa;
        let rz = ca;
        let len = if inner { 148.0 + f64::from(next_u32(&mut rng) & 31) * 1.6 } else { 196.0 + f64::from(next_u32(&mut rng) & 31) * 2.1 };
        let peak_y = if inner { len * 0.72 } else { len * 0.44 };
        let tip_y = if inner { len * 0.42 } else { len * 0.04 };
        let curve_s = (f64::from(next_u32(&mut rng) & 31) - 16.0) * 0.014;
        let v = ((next_u32(&mut rng) & 15) as i32) - 8;

        let eval_rachis = |t: f64| -> [f64; 3] {
            let r = len * t;
            let y = -6.0 + 4.0 * peak_y * t * (1.0 - t) + tip_y * t * t;
            let side_b = curve_s * len * t * t;
            [ca * r + rx * side_b, y, sa * r + rz * side_b]
        };

        // Slender curved central rachis spine (4 thin capsule segments)
        for s in 0..4usize {
            let a = eval_rachis((s as f64) / 4.0);
            let b = eval_rachis(((s + 1) as f64) / 4.0);
            prims.push(Wbvh2Prim::capsule_raw(
                [a[0].round() as i32, a[1].round() as i32, a[2].round() as i32],
                [b[0].round() as i32, b[1].round() as i32, b[2].round() as i32],
                (3 - (s / 2) as i32).max(1), 1,
                CatalogMaterialId::SwordFern as u16, stem_flags, (fi * 7 + s) as i32, 0, [36, 56, 26], 164,
            ));
        }

        // 11 opposing pairs of delicate curved pinnae leaflets (`half_w = 5..8 Q8 = 2..3 cm`!)
        for pi in 0..11usize {
            let t = 0.14 + (pi as f64) * (0.82 / 10.0);
            let p_c = eval_rachis(t);
            let p_n = eval_rachis((t + 0.05).min(1.0));
            let tx = p_n[0] - p_c[0];
            let ty = p_n[1] - p_c[1];
            let tz = p_n[2] - p_c[2];
            let tl = (tx * tx + ty * ty + tz * tz).sqrt().max(1e-6);
            let env = (t * std::f64::consts::PI).sin().powf(0.60) * (1.0 - 0.22 * t);
            let pinna_len = (42.0 * env).clamp(14.0, 44.0);
            let pinna_hw = (pinna_len * 0.22).clamp(4.5, 8.5);
            let sun = (pi as i32) * 2;
            let col = [
                (26 + (v >> 1) + (sun >> 1)).clamp(16, 54) as u8,
                (60 + v + sun).clamp(38, 96) as u8,
                (22 + (v >> 2)).clamp(12, 42) as u8,
            ];
            for side in [-1.0f64, 1.0f64] {
                let pdir = [
                    (tx / tl) * 0.34 + rx * side * 0.92,
                    (ty / tl) * 0.38 + 0.12 - t * 0.18,
                    (tz / tl) * 0.34 + rz * side * 0.92,
                ];
                push_fine_leaflet(&mut prims, p_c, pdir, pinna_len, pinna_hw, side * 0.22, col, 126, CatalogMaterialId::SwordFern);
                leaflets += 1;
            }
        }
    }
    (prims, leaflets)
}

/// Hero Foliage 2: **Fine-Leaf Ground-Hugging Evergreen Salal Cushion** (`half_w = 9..15 Q8 = 3.5..6 cm`!).
/// Completely eliminates giant flat angular shrub polygons while keeping lush dark-emerald ground cover!
fn build_fine_salal_cushion_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(620);
    let mut rng = seed ^ 0x5A1A_C011;
    let golden = 2.399_963_229_728_653f64;
    let mut leaves = 0usize;

    for li in 0..275usize {
        let u = (li as f64) / 275.0;
        let az = (li as f64) * golden + f64::from(next_u32(&mut rng) & 31) * 0.02;
        let asym = 0.78 + 0.32 * (az * 2.0 + f64::from(seed & 15)).sin();
        let rad = (10.0 + 210.0 * u.sqrt()) * asym;
        let dome_h = (138.0 * (1.0 - 0.72 * u) + f64::from(next_u32(&mut rng) & 31) * 1.1).max(10.0);
        let orig = [az.cos() * rad, (dome_h * 0.56 - 8.0).max(-6.0), az.sin() * rad];
        let out_pitch = (0.36 - 0.56 * u) + (f64::from(next_u32(&mut rng) & 15) - 7.0) * 0.03;
        let dir = [az.cos() * (0.76 + 0.24 * u), out_pitch, az.sin() * (0.76 + 0.24 * u)];
        // Strictly fine sub-decimeter cupped ovate salal leaves (`len 26..48 Q8`, `hw 9..16 Q8`)!
        let len = (28.0 + f64::from(next_u32(&mut rng) & 15) * 1.2) * (0.88 + 0.24 * (1.0 - u));
        let hw = (len * 0.36).clamp(8.5, 16.0);
        let roll = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.026;
        let v = ((next_u32(&mut rng) & 15) as i32) - 8;
        let sun = ((1.0 - u) * 12.0) as i32;
        let col = if (next_u32(&mut rng) % 11) == 0 {
            [(62 + v).clamp(40, 86) as u8, (54 + (v >> 1)).clamp(34, 72) as u8, (24 + (v >> 2)).clamp(14, 38) as u8]
        } else {
            [(22 + (v >> 1) + (sun >> 1)).clamp(14, 44) as u8, (48 + v + sun).clamp(28, 76) as u8, (20 + (v >> 2)).clamp(12, 38) as u8]
        };
        push_fine_leaflet(&mut prims, orig, dir, len, hw, roll, col, 118, CatalogMaterialId::UnderstoryShrubLeaf);
        leaves += 1;
    }
    (prims, leaves)
}

/// Hero Foliage 3: **Fine-Leaf Irregular Pacific Huckleberry & Vine-Maple Clump** (`hw = 8..14 Q8`!).
fn build_fine_huckleberry_clump_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(640);
    let mut rng = seed ^ 0xB0CC_1011;
    let stem_flags = MAT_FLAG_POROUS_WETTABLE;
    let mut centers: Vec<[f64; 3]> = Vec::new();

    for si in 0..6usize {
        let az = (si as f64) * 1.15 + f64::from(next_u32(&mut rng) & 63) * 0.015;
        let reach = 132.0 + f64::from(next_u32(&mut rng) & 127) * 1.6;
        let h = 88 + ((si as i32 % 3) * 58) + ((next_u32(&mut rng) & 63) as i32);
        let mid = [(az.cos() * reach * 0.52) as i32, h * 3 / 4, (az.sin() * reach * 0.52) as i32];
        let tip = [(az.cos() * reach) as i32, h - 10, (az.sin() * reach) as i32];
        prims.push(Wbvh2Prim::capsule_raw([0, -14, 0], mid, 6, 3, CatalogMaterialId::AlderBark as u16, stem_flags, (si * 13) as i32, 0, [52, 44, 34], 224));
        prims.push(Wbvh2Prim::capsule_raw(mid, tip, 3, 2, CatalogMaterialId::AlderBark as u16, stem_flags, (si * 17 + 3) as i32, 0, [48, 40, 30], 224));
        centers.push([f64::from(mid[0]) * 0.48, f64::from(mid[1]) * 0.38, f64::from(mid[2]) * 0.48]);
        centers.push([f64::from(mid[0]), f64::from(mid[1]), f64::from(mid[2])]);
        centers.push([f64::from(tip[0]), f64::from(tip[1]), f64::from(tip[2])]);
    }

    let mut leaves = 0usize;
    for li in 0..290usize {
        let c = centers[li % centers.len()];
        let ga = (li as f64) * 2.399_963_229_728_653;
        let rad = 14.0 + f64::from(next_u32(&mut rng) & 63) * 1.6;
        let dy = f64::from(((next_u32(&mut rng) & 63) as i32) - 32) * 1.1;
        let orig = [c[0] + ga.cos() * rad, (c[1] + dy).max(8.0), c[2] + ga.sin() * rad];
        let az = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
        let pitch = (f64::from(next_u32(&mut rng) & 63) - 30.0) * 0.018;
        let len = 26.0 + f64::from(next_u32(&mut rng) & 15) * 1.1;
        let hw = (len * 0.36).clamp(8.0, 15.0);
        let roll = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.025;
        let v = ((next_u32(&mut rng) & 15) as i32) - 8;
        let col = if (next_u32(&mut rng) % 5) == 0 {
            [(84 + v).clamp(58, 114) as u8, (58 + (v >> 1)).clamp(38, 80) as u8, (24 + (v >> 2)).clamp(14, 38) as u8]
        } else {
            [(26 + (v >> 1)).clamp(16, 46) as u8, (54 + v).clamp(32, 78) as u8, (22 + (v >> 2)).clamp(14, 38) as u8]
        };
        push_fine_leaflet(&mut prims, orig, [az.cos(), pitch, az.sin()], len, hw, roll, col, 120, CatalogMaterialId::UnderstoryShrubLeaf);
        leaves += 1;
    }
    (prims, leaves)
}

// ============================================================================
// Universal Object-Space Asset Catalog & Snapshot-Driven WBVH2 Binary Packer
// (ZERO Hardcoded World Coordinates, ZERO Camera Hacks, ZERO Rust Ecology!)
// ============================================================================

/// Canonical object-space asset archetypes available to checked `.Wrela` worlds.
/// Every BLAS is centered in canonical object space `[0, 0, 0]` (`+Y` up, `1.0x` scale).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum AssetArchetypeId {
    GraniteBoulder = 0,
    MossRock = 1,
    RiverCobble = 2,
    PinnateSwordFern = 3,
    FineSalalCushion = 4,
    FineHuckleberryClump = 5,
    OliveSedgeCarpet = 6,
    MossyDeadfall = 7,
    LushConiferSpruce = 8,
    LushConiferFir = 9,
    LushRiparianAlder = 10,
    DryStoneBloomeryKiln = 11,
    CarvedBasaltAnvil = 12,
    LimestoneScrollShelf = 13,
    OrganicBoulderWeir = 14,
}

impl AssetArchetypeId {
    pub const ALL: [AssetArchetypeId; 15] = [
        AssetArchetypeId::GraniteBoulder,
        AssetArchetypeId::MossRock,
        AssetArchetypeId::RiverCobble,
        AssetArchetypeId::PinnateSwordFern,
        AssetArchetypeId::FineSalalCushion,
        AssetArchetypeId::FineHuckleberryClump,
        AssetArchetypeId::OliveSedgeCarpet,
        AssetArchetypeId::MossyDeadfall,
        AssetArchetypeId::LushConiferSpruce,
        AssetArchetypeId::LushConiferFir,
        AssetArchetypeId::LushRiparianAlder,
        AssetArchetypeId::DryStoneBloomeryKiln,
        AssetArchetypeId::CarvedBasaltAnvil,
        AssetArchetypeId::LimestoneScrollShelf,
        AssetArchetypeId::OrganicBoulderWeir,
    ];

    pub fn index(self) -> usize {
        self as usize
    }
}

/// Single data-driven world placement supplied by a committed `.Wrela` `@snapshot` or manifest.
#[derive(Debug, Clone, Copy)]
pub struct AssetPlacement {
    pub bank: u8,
    pub archetype: AssetArchetypeId,
    pub pos_q8: [i32; 3],
    pub transform: Pga16TransformQ12,
    pub tint_rgb: [u8; 3],
    pub wind_weight: u8,
    pub cell_id: u16,
    pub scatter_kind: ScatterKind,
    pub damp: u8,
}

/// Pre-built object-space BLAS handles for every canonical `AssetArchetypeId`.
pub struct UniversalAssetCatalog {
    builder: Wbvh2Builder,
    handles: [BlasHandle2; 15],
    scan_receipts: Vec<GltfScanProvenance>,
}

impl UniversalAssetCatalog {
    /// Build all 15 canonical object-space BLASes (using real CC0 photogrammetry scans when
    /// provided, or deterministic offline procedural fallbacks).
    pub fn new(scans: Option<&ExternalScanCatalog>, seed: u32) -> Result<Self, String> {
        let mut builder = Wbvh2Builder::new();
        let fallback_boulder = generate_cc0_boulder_mesh(seed ^ 0xB01D, 2);
        let fallback_cobble = generate_cc0_single_cobble_mesh(seed ^ 0xC0BB);

        let blas_boulder = builder.add_blas(
            mesh_to_smooth_wbvh2_prims(
                scans.map(|s| &s.boulder.0).unwrap_or(&fallback_boulder),
                148.0, 1.8, CatalogMaterialId::GraniteBoulder as u16,
                MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE, [164, 170, 176], 4,
            )?,
            4,
        )?;
        let blas_moss_rock = builder.add_blas(
            mesh_to_smooth_wbvh2_prims(
                scans.map(|s| &s.moss_rock.0).unwrap_or(&fallback_boulder),
                144.0, 1.8, CatalogMaterialId::GraniteBoulder as u16,
                MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE, [156, 176, 152], 6,
            )?,
            4,
        )?;
        let blas_cobble = builder.add_blas(
            mesh_to_smooth_wbvh2_prims(
                scans.map(|s| &s.cobble.0).unwrap_or(&fallback_cobble),
                74.0, 1.5, CatalogMaterialId::RiverCobble as u16,
                MAT_FLAG_POROUS_WETTABLE, [112, 118, 126], -14,
            )?,
            4,
        )?;

        let (fern_p, _) = build_pinnate_sword_fern_blas(seed ^ 0xFE82_0011);
        let blas_fern = builder.add_blas(fern_p, 4)?;
        let (salal_p, _) = build_fine_salal_cushion_blas(seed ^ 0x5A1A_0011);
        let blas_salal = builder.add_blas(salal_p, 4)?;
        let (huck_p, _) = build_fine_huckleberry_clump_blas(seed ^ 0xB0CC_0011);
        let blas_huck = builder.add_blas(huck_p, 4)?;
        let blas_sedge = builder.add_blas(build_olive_sedge_carpet_blas(seed ^ 0x68A5), 4)?;
        let blas_deadfall = builder.add_blas(build_mossy_deadfall_blas(seed ^ 0xDEAD), 4)?;

        let (spruce_p, _) = build_lush_conifer_blas(
            ConiferStyle {
                height_q8: 4350.0, r_base: 108.0, r_top: 12.0,
                s_curve_x: -116.0, s_curve_z: 84.0, top_lean_x: -140.0, top_lean_z: 92.0,
                start_frac: 0.11, max_reach: 900.0, num_boughs: 48, is_douglas_fir: false, prune_az: 0.65,
            },
            seed ^ 0x517C_1001,
        );
        let blas_spruce = builder.add_blas(spruce_p, 6)?;

        let (fir_p, _) = build_lush_conifer_blas(
            ConiferStyle {
                height_q8: 5150.0, r_base: 118.0, r_top: 13.0,
                s_curve_x: 90.0, s_curve_z: 72.0, top_lean_x: 116.0, top_lean_z: -62.0,
                start_frac: 0.20, max_reach: 960.0, num_boughs: 46, is_douglas_fir: true, prune_az: 4.55,
            },
            seed ^ 0xD006_1003,
        );
        let blas_fir = builder.add_blas(fir_p, 6)?;

        let (alder_p, _) = build_lush_alder_blas(seed ^ 0xA1DE_1001);
        let blas_alder = builder.add_blas(alder_p, 6)?;

        let blas_kiln = builder.add_blas(build_dry_stone_bloomery_kiln_blas(seed ^ 0xB100), 4)?;
        let blas_anvil = builder.add_blas(build_carved_basalt_anvil_blas(seed ^ 0xA471), 4)?;
        let blas_shelf = builder.add_blas(build_limestone_outcrop_and_scroll_shelf_blas(seed ^ 0x5C80), 4)?;
        let blas_weir = builder.add_blas(build_organic_boulder_weir_blas(seed ^ 0xBE18), 4)?;

        Ok(Self {
            builder,
            handles: [
                blas_boulder,
                blas_moss_rock,
                blas_cobble,
                blas_fern,
                blas_salal,
                blas_huck,
                blas_sedge,
                blas_deadfall,
                blas_spruce,
                blas_fir,
                blas_alder,
                blas_kiln,
                blas_anvil,
                blas_shelf,
                blas_weir,
            ],
            scan_receipts: scans.map(ExternalScanCatalog::receipts).unwrap_or_default(),
        })
    }

    pub fn handle(&self, archetype: AssetArchetypeId) -> BlasHandle2 {
        self.handles[archetype.index()]
    }

    pub fn scan_receipts(&self) -> &[GltfScanProvenance] {
        &self.scan_receipts
    }

    /// Pack an arbitrary slice of `.Wrela` `@snapshot`-driven `AssetPlacement`s into a validated
    /// `WBVH2` binary (bank 0 & bank 1 SAH TLAS/BLAS).
    pub fn pack_placements(
        mut self,
        placements: &[AssetPlacement],
    ) -> Result<(Vec<i32>, Wbvh2Audit), String> {
        if placements.is_empty() {
            return Err("cannot pack WBVH2 catalog from empty placement slice".into());
        }
        for p in placements {
            let blas = self.handles[p.archetype.index()];
            self.builder.add_instance(
                usize::from(p.bank),
                blas,
                0,
                p.pos_q8,
                p.transform,
                p.tint_rgb,
                p.wind_weight,
                p.cell_id,
                p.scatter_kind,
                p.damp,
            );
        }
        let words = self.builder.finalize()?;
        let audit = validate_wbvh2(&words)?;
        Ok((words, audit))
    }
}

/// Convenience helper: build the universal object-space catalog and pack `@snapshot` placements
/// into a validated `WBVH2` binary in one step.
pub fn pack_catalog_from_placements(
    scans: Option<&ExternalScanCatalog>,
    placements: &[AssetPlacement],
    seed: u32,
) -> Result<(Vec<i32>, Wbvh2Audit), String> {
    let catalog = UniversalAssetCatalog::new(scans, seed)?;
    catalog.pack_placements(placements)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::micro_geo_exporter::normalize_q12_int;

    #[test]
    fn wbvh2_smooth_triangle_barycentric_normals_and_uvs_and_wpbr1_bilerp_exact() {
        let mut b = Wbvh2Builder::new();
        let n0 = normalize_q9_int(-1800, 3800, 0);
        let n1 = normalize_q9_int(1800, 3800, 0);
        let n2 = normalize_q9_int(0, 3800, 1800);
        let tri = Wbvh2Prim::smooth_triangle_raw(
            [-128, 0, -128],
            [128, 0, -128],
            [0, 0, 128],
            n0,
            n1,
            n2,
            [0, 0],
            [4096, 0],
            [2048, 4096],
            CatalogMaterialId::GraniteBoulder as u16,
            MAT_FLAG_POROUS_WETTABLE,
            [200, 210, 220],
            120,
            true,
        )
        .expect("valid smooth triangle");
        let h = b.add_blas(vec![tri], 2).expect("add blas");
        let id = Pga16TransformQ12::from_pga16_angles_and_scale(0.0, 0.0, 0.0, 0.0, 0.0, 4096);
        b.add_instance(0, h, 0, [0, 0, 0], id, [255, 255, 255], 0, 1, ScatterKind::GraniteBoulder, 64);
        let words = b.finalize().expect("finalize");
        let audit = validate_wbvh2(&words).expect("validate");
        assert_eq!(audit.smooth_tri_prims, 1);
        assert_eq!(audit.smooth_count, 1);

        let d = normalize_q12_int(0, -4096, 0);
        let (h_left, _, _) = wbvh2_trace_with_steps_bvhcode_parity(&words, 0, -32, 256, -32, d[0], d[1], d[2], 1024);
        let (h_right, _, _) = wbvh2_trace_with_steps_bvhcode_parity(&words, 0, 32, 256, -32, d[0], d[1], d[2], 1024);
        assert!(h_left[0] > 0 && h_right[0] > 0);
        assert_ne!(h_left[4], h_right[4], "barycentric smooth normals must vary across triangle");
        assert_ne!(h_left[6], h_right[6], "barycentric U must vary across triangle");

        let (_s, wp, wp_audit) = build_offline_calibrated_catalog_wpbr1_atlas(64).expect("offline wpbr1");
        assert_eq!(wp_audit.slot_count, 8);
        assert_eq!(wp_audit.tex_dim, 64);
        assert_ne!(wpbr1_tex_bilerp_rgba(&wp, 0, 0, 1200, 2700), 0);
        assert_ne!(wpbr1_tex_bilerp_rgba(&wp, 1, 1, 1200, 2700), 0);
    }

    #[test]
    fn catalog_pbr_high_contrast_slate_and_open_pore_oak_zero_cracks() {
        let (surfs, wpbr, audit) = build_offline_calibrated_catalog_wpbr1_atlas(64).expect("catalog WPBR1");
        assert_eq!(audit.slot_count, 8);
        let slate = &surfs[0];
        let (mut min_ro, mut max_ro, mut dark_cracks) = (255u32, 0u32, 0usize);
        for &w in &slate.base_words {
            if (w & 255) < 18 {
                dark_cracks += 1;
            }
            let ro = (w >> 24) & 255;
            min_ro = min_ro.min(ro);
            max_ro = max_ro.max(ro);
        }
        assert_eq!(dark_cracks, 0, "Slot 0 must have zero Voronoi black cracks");
        assert!(max_ro - min_ro >= 55, "Slot 0 must preserve stepped split-slate roughness contrast ({min_ro}..{max_ro})");

        let oak = &surfs[1];
        let (mut o_min, mut o_max) = (255u32, 0u32);
        for &w in &oak.base_words {
            let ro = (w >> 24) & 255;
            o_min = o_min.min(ro);
            o_max = o_max.max(ro);
        }
        assert!(o_min <= 80 && o_max >= 200, "Slot 1 Oak must contrast satin oil ({o_min}) vs open matte pores ({o_max})");
        assert!(validate_wpbr1(&wpbr).is_ok());
    }

    #[test]
    fn universal_catalog_packs_snapshot_placements_with_bvhcode_parity_and_tamper_rejection() {
        let id_xf = Pga16TransformQ12::from_pga16_angles_and_scale(0.0, 0.0, 0.0, 0.0, 0.0, 4096);
        let mut placements = Vec::new();
        for (idx, &arch) in AssetArchetypeId::ALL.iter().enumerate() {
            let col = (idx % 5) as i32;
            let row = (idx / 5) as i32;
            placements.push(AssetPlacement {
                bank: if idx == 0 { 1 } else { 0 },
                archetype: arch,
                pos_q8: [col * 2048, 0, row * 2048],
                transform: id_xf,
                tint_rgb: [220, 224, 218],
                wind_weight: 24,
                cell_id: idx as u16,
                scatter_kind: ScatterKind::GraniteBoulder,
                damp: 96,
            });
        }
        let (words, audit) = pack_catalog_from_placements(None, &placements, 0x42A1_0014).expect("pack catalog");
        assert_eq!(audit.inst_count, AssetArchetypeId::ALL.len());
        assert!(audit.bank0_root >= 0 && audit.bank1_root >= 0);
        assert_eq!(audit.smooth_tri_prims, audit.smooth_count);

        // Zero ErodedBankSoil (mat=24) primitives anywhere in universal catalog!
        let prim_base = words[5] as usize;
        let eroded_cnt = (0..audit.prim_count)
            .filter(|&pi| ((words[prim_base + pi * WBVH1_PRIM_WORDS] >> 2) & 0x3FFF) == CatalogMaterialId::ErodedBankSoil as i32)
            .count();
        assert_eq!(eroded_cnt, 0);

        // Verify direct outward-wound hits on key object-space craft archetypes (kiln, anvil, shelf, weir)
        for &(arch, target_y) in &[
            (AssetArchetypeId::DryStoneBloomeryKiln, 100i32),
            (AssetArchetypeId::CarvedBasaltAnvil, 90i32),
            (AssetArchetypeId::LimestoneScrollShelf, 120i32),
            (AssetArchetypeId::OrganicBoulderWeir, 20i32),
        ] {
            let idx = arch.index();
            let cx = ((idx % 5) as i32) * 2048;
            let cz = ((idx / 5) as i32) * 2048;
            let orig = [cx, target_y + 120, cz - 768];
            let d = normalize_q12_int(0, -120, 768);
            let (h, ts, bs) = wbvh2_trace_with_steps_bvhcode_parity(&words, 0, orig[0], orig[1], orig[2], d[0], d[1], d[2], 2048);
            assert!(h[0] >= 0, "expected BvhCode outward-wound hit on {:?}", arch);
            assert!(ts < WBVH2_STEP_CAP && bs < WBVH2_STEP_CAP);
            assert_eq!(wbvh2_occluded(&words, 0, orig[0], orig[1], orig[2], d[0], d[1], d[2], h[0] + 4), 1);
        }

        // Fail-closed tamper controls
        let mut bad_magic = words.clone();
        bad_magic[0] ^= 1;
        assert!(validate_wbvh2(&bad_magic).is_err());
        assert!(validate_wbvh2(&words[..WBVH2_HEADER_WORDS - 1]).is_err());
    }
}
