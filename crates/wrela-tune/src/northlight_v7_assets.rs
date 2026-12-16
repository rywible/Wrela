//! Phase 42 `v7` Photographic Asset Pipeline (`WBVH2` + `WPBR1`):
//!
//! Exports read-only zero-copy binary assets (outside mutable world state, SHA-256 verified):
//! 1. `.wrela-assets/northlight_v7.wbvh2` — Locked `#447` `WBVH2` 2-bank SAH TLAS/BLAS:
//!    - **`bank 0` (`0–150 m` Pacific Northwest Forested River Valley)**:
//!      - `180–240+` dense Sitka spruce, Douglas fir, and red alder trees carpeting near AND
//!        midground valley slopes (`0–150 m`), strictly driven by committed `64×64` `Valley__Cell`
//!        columns (`surface_height`, `water`, `soil`, `slope`, `fir`, `alder`, `tree_cm`, `grass`,
//!        `fern`, `sedge`, `moss`, `conifer_duff`, `exposed_roots`, `shore_grade`, `wind_x/z`).
//!      - Continuous physics-driven groundcover (`0–45 m`): overlapping fine grass/sedge carpets,
//!        shoreline sedge tussocks, `~1,000`-tri smooth-normal Poly Haven `fern_02` rosettes,
//!        mossy deadfall logs (`root_cluster_01` + `dry_branches_medium_01` + sculpted mossy logs),
//!        conifer duff needles under trees, exposed stratified granite outcrops on steep slopes,
//!        and graded smooth-normal `stone_01` river cobble & gravel bars.
//!      - `1,000–2,000`-tri smooth-normal UV-mapped `PRIM_TRI_SMOOTH` (`kind = 3`) Poly Haven scans!
//!    - **`bank 1` (Museum-Grade Northlight Study & Stone Terrace)**:
//!      - Recessed chamfered patio flagstones (`512×512` `slab_tiles` UVs),
//!      - Chamfered joinery smoked-oak study desk with mitered edge apron, inlaid antique brass
//!        corner brackets, and brushed dark bronze/gunmetal structural legs,
//!      - Sculpted spun brass architect lamp with stepped turned base, curved gooseneck, smooth
//!        32-seg emerald-glass shade with brass rim bead, and warm frosted inner diffuser,
//!      - Brass & glass armillary astrolabe celestial globe (smooth-normal frosted amber inner
//!        sphere + 3 beveled intersecting brass meridian/equatorial/ecliptic rings + polar finials
//!        on turned walnut plinth & stepped brass pedestal),
//!      - Thick multi-page beveled open survey folio with curved leather spine + brass fountain pen,
//!      - Clean 4-tier beveled cotton paper stack + rotated walnut-leather field journal with clasp,
//!      - 4 high-poly smooth-normal Poly Haven `rock_moss_set_01` terrace boulders.
//! 2. `.wrela-assets/northlight_v7.wpbr1` — Locked `#447` `WPBR1` `512×512` 8-material interleaved
//!    PBR atlas (real Poly Haven CC0-1.0 Diffuse + Roughness + Tangent Normal + Measured AO + Height).

use crate::micro_geo_exporter::{
    build_alder_leaf_spray_blas, build_duff_wrack_blas, build_palubicki_alder_skeleton,
    build_palubicki_spruce_skeleton, build_riparian_sedge_blas, build_root_moss_blas,
    build_spruce_needle_plume_blas, build_sword_fern_blas, generate_cc0_single_cobble_mesh,
    normalize_q9_int, pack_alb_rough, pack_n_q9, unpack_n_q9,
    AabbI32, Pga16TransformQ12, ScatterKind, ValleyCellMicroSample, MAT_FLAG_DOUBLE_SIDED,
    MAT_FLAG_MOSS_CAPABLE, MAT_FLAG_POROUS_WETTABLE, MAT_FLAG_TRANSLUCENT_SSS,
    MAT_FLAG_WIND_SWAYABLE, PRIM_BRICK_4X4X4, PRIM_CAPSULE, PRIM_TRI, WBVH1_INST_WORDS,
    WBVH1_NODE_WORDS, WBVH1_PRIM_WORDS,
};
use crate::photogrammetry_ingest::{
    decimate_mesh_vertex_clustering, decode_polyhaven_pbr_surface_v7, generate_cc0_boulder_mesh,
    parse_gltf_dir_mesh, sha256_hex, GltfScanProvenance, MeasuredPbrSurfaceV7, TriMesh3D,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::Path;

/// Locked `#447` `WBVH2` magic (`"WBV2"` = `0x5742_5632` = `1463965234`).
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

/// Canonical `v7` material IDs (`0..11` match `MicroMaterialId`, `12..20` for museum-grade Study).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u16)]
pub enum V7MaterialId {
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
    StudyOakDesk = 12,
    StudyBrass = 13,
    StudyDarkBronze = 14,
    StudyLampShade = 15,
    StudyLampDiffuser = 16,
    StudyPaperFolio = 17,
    StudyLeather = 18,
    StudyAstrolabeGlass = 19,
    CedarSlats = 20,
}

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
        mat_id: V7MaterialId,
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
        mat_id: V7MaterialId,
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
        mat_id: V7MaterialId,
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
pub struct V7ExternalScans {
    pub boulder: (TriMesh3D, GltfScanProvenance),
    pub cobble: (TriMesh3D, GltfScanProvenance),
    pub moss_rock: (TriMesh3D, GltfScanProvenance),
    pub fern: (TriMesh3D, GltfScanProvenance),
    pub root_cluster: (TriMesh3D, GltfScanProvenance),
    pub dry_branch: (TriMesh3D, GltfScanProvenance),
}

impl V7ExternalScans {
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
    mat_id: V7MaterialId,
    flags: u16,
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

        // Use real scanned UV when continuous, or seamless box-projected UV on seam-spanning decimated tris!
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
            // Dominant-axis planar projection -> zero seam stretching on 512x512 rock/bark textures!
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

        let col = [
            ((u16::from(mesh.colors[a][0]) + u16::from(mesh.colors[b][0]) + u16::from(mesh.colors[c][0])) / 3) as u8,
            ((u16::from(mesh.colors[a][1]) + u16::from(mesh.colors[b][1]) + u16::from(mesh.colors[c][1])) / 3) as u8,
            ((u16::from(mesh.colors[a][2]) + u16::from(mesh.colors[b][2]) + u16::from(mesh.colors[c][2])) / 3) as u8,
        ];
        let rough = ((u16::from(mesh.roughness[a]) + u16::from(mesh.roughness[b]) + u16::from(mesh.roughness[c])) / 3) as u8;
        if let Some(tri) = Wbvh2Prim::smooth_triangle(v0, v1, v2, n0, n1, n2, uv0, uv1, uv2, mat_id, flags, col, rough) {
            prims.push(tri);
        }
    }
    if prims.is_empty() {
        return Err("smooth mesh produced zero WBVH2 triangles".into());
    }
    Ok(prims)
}

/// Convert a 3D photogrammetry scan into outward-wound `PRIM_TRI_SMOOTH` primitives with raw `u16` `mat_id`
/// and optional PNW albedo tint modulation (guaranteed `dot(e1 × e2, n_avg) >= 0` for `BvhCode.lean:261`!).
#[allow(clippy::too_many_arguments)]
pub fn mesh_to_smooth_wbvh2_prims_v8(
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

/// Smooth-normal UV-mapped beveled rectangular prism (for flagstones, oak planks, desk trim, books, legs).
#[allow(clippy::too_many_arguments)]
fn push_smooth_beveled_box(
    out: &mut Vec<Wbvh2Prim>,
    cx: i32,
    y_bot: i32,
    y_top: i32,
    cz: i32,
    hx: i32,
    hz: i32,
    bevel: i32,
    yaw_rad: f64,
    uv_scale_q12: f64,
    uv_off: [f64; 2],
    mat_id: V7MaterialId,
    flags: u16,
    albedo: [u8; 3],
    roughness: u8,
) {
    let b = bevel.clamp(1, hx.min(hz).min((y_top - y_bot).max(2) / 2).max(1));
    let y_bev = y_top - b;
    let ca = yaw_rad.cos();
    let sa = yaw_rad.sin();
    let xf = |lx: i32, y: i32, lz: i32| -> [i32; 3] {
        [
            cx + (f64::from(lx) * ca - f64::from(lz) * sa).round() as i32,
            y,
            cz + (f64::from(lx) * sa + f64::from(lz) * ca).round() as i32,
        ]
    };
    let rn = |nx: f64, ny: f64, nz: f64| -> [i32; 3] {
        let rx = nx * ca - nz * sa;
        let rz = nx * sa + nz * ca;
        normalize_q9_int((rx * 4096.0).round() as i64, (ny * 4096.0).round() as i64, (rz * 4096.0).round() as i64)
    };
    let uv_top = |lx: i32, lz: i32| -> [i32; 2] {
        [
            ((f64::from(lx) / 256.0 * uv_scale_q12 + uv_off[0]) * 4096.0).round() as i32,
            ((f64::from(lz) / 256.0 * uv_scale_q12 + uv_off[1]) * 4096.0).round() as i32,
        ]
    };
    let uv_side = |s: i32, y: i32| -> [i32; 2] {
        [
            ((f64::from(s) / 256.0 * uv_scale_q12 + uv_off[0]) * 4096.0).round() as i32,
            ((f64::from(y) / 256.0 * uv_scale_q12 + uv_off[1]) * 4096.0).round() as i32,
        ]
    };
    let mut add_quad = |a: [i32; 3], bb: [i32; 3], c: [i32; 3], d: [i32; 3],
                        na: [i32; 3], nb: [i32; 3], nc: [i32; 3], nd: [i32; 3],
                        ua: [i32; 2], ub: [i32; 2], uc: [i32; 2], ud: [i32; 2],
                        col: [u8; 3], rgh: u8| {
        if let Some(t1) = Wbvh2Prim::smooth_triangle(a, bb, c, na, nb, nc, ua, ub, uc, mat_id, flags, col, rgh) {
            out.push(t1);
        }
        if let Some(t2) = Wbvh2Prim::smooth_triangle(a, c, d, na, nc, nd, ua, uc, ud, mat_id, flags, col, rgh) {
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

    let bev_col = [albedo[0].saturating_add(8), albedo[1].saturating_add(8), albedo[2].saturating_add(6)];
    let bev_rgh = roughness.saturating_sub(14);
    let side_col = [albedo[0].saturating_sub(10), albedo[1].saturating_sub(10), albedo[2].saturating_sub(8)];

    // Top face
    add_quad(
        xf(-ix, y_top, -iz), xf(-ix, y_top, iz), xf(ix, y_top, iz), xf(ix, y_top, -iz),
        n_up, n_up, n_up, n_up,
        uv_top(-ix, -iz), uv_top(-ix, iz), uv_top(ix, iz), uv_top(ix, -iz),
        albedo, roughness,
    );
    // 4 smooth-blended upper chamfers (catching silky curved grazing specular!)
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
    // 4 vertical sides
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

/// True per-vertex smooth-normal lathed frustum/cylinder/rim (`PRIM_TRI_SMOOTH` -> ZERO flat facets!).
#[allow(clippy::too_many_arguments)]
fn push_smooth_lathe_ring(
    out: &mut Vec<Wbvh2Prim>,
    cx: i32,
    cz: i32,
    y_bot: i32,
    y_top: i32,
    r_bot: f64,
    r_top: f64,
    segs: usize,
    mat_id: V7MaterialId,
    flags: u16,
    albedo: [u8; 3],
    roughness: u8,
) {
    let dy = f64::from(y_top - y_bot);
    let dr = r_bot - r_top;
    let slope = (dy * dy + dr * dr).sqrt().max(1e-6);
    let nr = dy / slope;
    let ny = dr / slope;
    let n_at = |ang: f64| -> [i32; 3] {
        normalize_q9_int((ang.cos() * nr * 4096.0).round() as i64, (ny * 4096.0).round() as i64, (ang.sin() * nr * 4096.0).round() as i64)
    };
    for s in 0..segs {
        let a0 = (s as f64) * std::f64::consts::TAU / (segs as f64);
        let a1 = ((s + 1) as f64) * std::f64::consts::TAU / (segs as f64);
        let t0 = [cx + (a0.cos() * r_top).round() as i32, y_top, cz + (a0.sin() * r_top).round() as i32];
        let t1 = [cx + (a1.cos() * r_top).round() as i32, y_top, cz + (a1.sin() * r_top).round() as i32];
        let b0 = [cx + (a0.cos() * r_bot).round() as i32, y_bot, cz + (a0.sin() * r_bot).round() as i32];
        let b1 = [cx + (a1.cos() * r_bot).round() as i32, y_bot, cz + (a1.sin() * r_bot).round() as i32];
        let n0 = n_at(a0);
        let n1 = n_at(a1);
        let u0 = ((s as f64) / (segs as f64) * 4096.0).round() as i32;
        let u1 = (((s + 1) as f64) / (segs as f64) * 4096.0).round() as i32;
        if let Some(q1) = Wbvh2Prim::smooth_triangle(t0, b0, b1, n0, n0, n1, [u0, 4096], [u0, 0], [u1, 0], mat_id, flags, albedo, roughness) {
            out.push(q1);
        }
        if let Some(q2) = Wbvh2Prim::smooth_triangle(t0, b1, t1, n0, n1, n1, [u0, 4096], [u1, 0], [u1, 4096], mat_id, flags, albedo, roughness) {
            out.push(q2);
        }
    }
}

/// True per-vertex smooth-normal UV sphere (`PRIM_TRI_SMOOTH`, exact analytical radial normals per vertex!).
#[allow(clippy::too_many_arguments)]
fn push_smooth_sphere(
    out: &mut Vec<Wbvh2Prim>,
    center: [i32; 3],
    radius: f64,
    rings: usize,
    sectors: usize,
    mat_id: V7MaterialId,
    flags: u16,
    albedo: [u8; 3],
    roughness: u8,
) {
    let pt_n_uv = |r: usize, s: usize| -> ([i32; 3], [i32; 3], [i32; 2]) {
        let phi = (r as f64) * std::f64::consts::PI / (rings as f64);
        let theta = (s as f64) * std::f64::consts::TAU / (sectors as f64);
        let sp = phi.sin();
        let cp = phi.cos();
        let ct = theta.cos();
        let st = theta.sin();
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
                if let Some(t) = Wbvh2Prim::smooth_triangle(p00, p10, p11, n00, n10, n11, u00, u10, u11, mat_id, flags, albedo, roughness) {
                    out.push(t);
                }
            }
            if r + 1 < rings {
                if let Some(t) = Wbvh2Prim::smooth_triangle(p00, p11, p01, n00, n11, n01, u00, u11, u01, mat_id, flags, albedo, roughness) {
                    out.push(t);
                }
            }
        }
    }
}

/// True per-vertex smooth-normal tilted torus ring for museum-grade brass armillary astrolabe rings!
#[allow(clippy::too_many_arguments)]
fn push_smooth_armillary_ring(
    out: &mut Vec<Wbvh2Prim>,
    center: [i32; 3],
    major_r: f64,
    minor_r: f64,
    tilt_x: f64,
    tilt_z: f64,
    major_segs: usize,
    minor_segs: usize,
    mat_id: V7MaterialId,
    albedo: [u8; 3],
    roughness: u8,
) {
    let cx = tilt_x.cos();
    let sx = tilt_x.sin();
    let cz = tilt_z.cos();
    let sz = tilt_z.sin();
    let rot = |v: [f64; 3]| -> [f64; 3] {
        // Rotate around X then Z
        let y1 = v[1] * cx - v[2] * sx;
        let z1 = v[1] * sx + v[2] * cx;
        let x2 = v[0] * cz - y1 * sz;
        let y2 = v[0] * sz + y1 * cz;
        [x2, y2, z1]
    };
    let eval = |i: usize, j: usize| -> ([i32; 3], [i32; 3], [i32; 2]) {
        let a = (i as f64) * std::f64::consts::TAU / (major_segs as f64);
        let b = (j as f64) * std::f64::consts::TAU / (minor_segs as f64);
        let ca = a.cos();
        let sa = a.sin();
        let cb = b.cos();
        let sb = b.sin();
        let rad = major_r + minor_r * cb;
        let lp = rot([rad * ca, minor_r * sb, rad * sa]);
        let ln = rot([cb * ca, sb, cb * sa]);
        let p = [
            center[0] + lp[0].round() as i32,
            center[1] + lp[1].round() as i32,
            center[2] + lp[2].round() as i32,
        ];
        let n = normalize_q9_int((ln[0] * 4096.0).round() as i64, (ln[1] * 4096.0).round() as i64, (ln[2] * 4096.0).round() as i64);
        let uv = [
            ((i as f64) / (major_segs as f64) * 4096.0).round() as i32,
            ((j as f64) / (minor_segs as f64) * 4096.0).round() as i32,
        ];
        (p, n, uv)
    };
    for i in 0..major_segs {
        for j in 0..minor_segs {
            let (p00, n00, u00) = eval(i, j);
            let (p10, n10, u10) = eval(i + 1, j);
            let (p01, n01, u01) = eval(i, j + 1);
            let (p11, n11, u11) = eval(i + 1, j + 1);
            if let Some(t1) = Wbvh2Prim::smooth_triangle(p00, p10, p11, n00, n10, n11, u00, u10, u11, mat_id, 0, albedo, roughness) {
                out.push(t1);
            }
            if let Some(t2) = Wbvh2Prim::smooth_triangle(p00, p11, p01, n00, n11, n01, u00, u11, u01, mat_id, 0, albedo, roughness) {
                out.push(t2);
            }
        }
    }
}

/// Build a **Smooth-Normal Mossy Deadfall Log BLAS** (`Q9` local space, `~220` smooth-normal tris,
/// `WPBR1` slot 3 `moss_wood`) for organic forest floor & riparian banks!
fn build_mossy_deadfall_log_blas(seed: u32) -> Vec<Wbvh2Prim> {
    let mut prims = Vec::with_capacity(240);
    let mut rng = seed ^ 0xDEAD_F011;
    let segs_len = 8usize;
    let segs_rad = 10usize;
    let flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    let mut rings: Vec<Vec<([i32; 3], [i32; 3], [i32; 2])>> = Vec::with_capacity(segs_len + 1);
    for i in 0..=segs_len {
        let t = (i as f64) / (segs_len as f64);
        let x = (t - 0.5) * 920.0; // ~1.8 m fallen log in Q9
        let bend_z = (t * std::f64::consts::PI).sin() * 54.0;
        let base_r = 78.0 * (1.0 - 0.38 * t);
        let mut ring = Vec::with_capacity(segs_rad + 1);
        for j in 0..=segs_rad {
            let a = (j as f64) * std::f64::consts::TAU / (segs_rad as f64);
            let gnarl = 1.0 + 0.11 * (a * 3.0 + t * 7.0).sin() + 0.06 * (a * 5.0 - t * 4.0).cos();
            let r = base_r * gnarl;
            let py = r * a.sin() + base_r * 0.65;
            let pz = bend_z + r * a.cos();
            let n = normalize_q9_int(0, (a.sin() * 4096.0).round() as i64, (a.cos() * 4096.0).round() as i64);
            let uv = [(t * 2.5 * 4096.0).round() as i32, ((j as f64) / (segs_rad as f64) * 4096.0).round() as i32];
            ring.push(([x.round() as i32, py.round() as i32, pz.round() as i32], n, uv));
        }
        rings.push(ring);
    }
    for i in 0..segs_len {
        for j in 0..segs_rad {
            let (p00, n00, u00) = rings[i][j];
            let (p10, n10, u10) = rings[i + 1][j];
            let (p01, n01, u01) = rings[i][j + 1];
            let (p11, n11, u11) = rings[i + 1][j + 1];
            let top_moss = n00[1] > 180;
            let tone = ((next_u32(&mut rng) & 15) as i32) - 8;
            let col = if top_moss {
                [(48 + (tone >> 1)).clamp(28, 86) as u8, (92 + tone).clamp(58, 132) as u8, (36 + (tone >> 2)).clamp(22, 64) as u8]
            } else {
                [(82 + tone).clamp(52, 118) as u8, (66 + tone).clamp(40, 98) as u8, (48 + (tone >> 1)).clamp(30, 76) as u8]
            };
            let mat = if top_moss { V7MaterialId::RiparianMoss } else { V7MaterialId::ExposedRootWrack };
            if let Some(t1) = Wbvh2Prim::smooth_triangle(p00, p10, p11, n00, n10, n11, u00, u10, u11, mat, flags, col, 224) {
                prims.push(t1);
            }
            if let Some(t2) = Wbvh2Prim::smooth_triangle(p00, p11, p01, n00, n11, n01, u00, u11, u01, mat, flags, col, 224) {
                prims.push(t2);
            }
        }
    }
    prims
}

/// Build a **Fine Continuous Grass / Meadow Carpet Patch BLAS** (`Q10` local space, `1.4 m × 1.4 m`,
/// `48` delicate tapering multi-height meadow grass blades with smooth upward-biased normals so grass
/// merges seamlessly into sunlit valley slopes with zero dark contact gaps!).
fn build_fine_grass_carpet_blas(seed: u32) -> Vec<Wbvh2Prim> {
    let mut prims = Vec::with_capacity(110);
    let mut rng = seed ^ 0x6AA5_CA49;
    let flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;
    let n_blades = 48usize;
    let n_up = [0, 511, 0];
    for bi in 0..n_blades {
        // Golden-angle Vogel disk distribution over 1.35 m diameter patch!
        let r_frac = ((bi as f64 + 0.5) / (n_blades as f64)).sqrt();
        let ga = (bi as f64) * 2.399_963_229_728_653;
        let bx = ga.cos() * r_frac * 660.0;
        let bz = ga.sin() * r_frac * 660.0;
        let az = ((next_u32(&mut rng) & 1023) as f64) * (std::f64::consts::TAU / 1024.0);
        let h_blade = 130.0 + ((next_u32(&mut rng) & 127) as f64) * 2.1; // 13-39 cm varied natural grass!
        let bend = 76.0 + ((next_u32(&mut rng) & 63) as f64) * 2.2;
        let ca = az.cos();
        let sa = az.sin();
        let rx = -sa;
        let rz = ca;
        let w0 = 13.5;
        let w1 = 6.5;

        let mx = bx + ca * bend * 0.48;
        let my = h_blade * 0.60;
        let mz = bz + sa * bend * 0.48;
        let tx = bx + ca * bend;
        let ty = h_blade * 0.88;
        let tz = bz + sa * bend;

        let b_l = [(bx - rx * w0) as i32, -14, (bz - rz * w0) as i32];
        let b_r = [(bx + rx * w0) as i32, -14, (bz + rz * w0) as i32];
        let m_r = [(mx + rx * w1) as i32, my as i32, (mz + rz * w1) as i32];
        let tip = [tx as i32, ty as i32, tz as i32];
        let n_tip = normalize_q9_int((ca * 1400.0) as i64, 3800, (sa * 1400.0) as i64);

        let tone = ((next_u32(&mut rng) & 31) as i32) - 12;
        let golden = if (bi % 5) == 0 { 16 } else { 0 };
        let col_lo = [
            (58 + golden + (tone >> 1)).clamp(34, 128) as u8,
            (98 + (golden >> 1) + tone).clamp(62, 152) as u8,
            (32 + (tone >> 2)).clamp(18, 62) as u8,
        ];
        let col_hi = [
            (84 + golden + (tone >> 1)).clamp(52, 158) as u8,
            (126 + (golden >> 1) + tone).clamp(78, 182) as u8,
            (40 + (tone >> 2)).clamp(24, 76) as u8,
        ];
        if let Some(t1) = Wbvh2Prim::smooth_triangle(b_l, b_r, m_r, n_up, n_up, n_tip, [0, 0], [4096, 0], [4096, 2048], V7MaterialId::RiparianSedge, flags, col_lo, 148) {
            prims.push(t1);
        }
        if let Some(t2) = Wbvh2Prim::smooth_triangle(b_l, m_r, tip, n_up, n_tip, n_tip, [0, 0], [4096, 2048], [2048, 4096], V7MaterialId::RiparianSedge, flags, col_hi, 138) {
            prims.push(t2);
        }
    }
    prims
}

/// Build a self-contained **Full Pacific Northwest Conifer Tree BLAS** (`Sitka Spruce` or tall
/// `Douglas Fir`, Q8 meters local space, ~`580–680` prims = ONE single TLAS instance per tree!)
/// enabling `200+` lush dense evergreen trees across `0–150 m` valley slopes with blazing traversal!
fn build_full_pnw_conifer_tree_blas(seed: u32, is_douglas_fir: bool) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(720);
    let mut rng = seed ^ if is_douglas_fir { 0xD006_F180 } else { 0x517A_5980 };
    let bark_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    let needle_flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;

    let height_q8 = if is_douglas_fir { 2820.0 } else { 2240.0 }; // 11.0 m Douglas fir / 8.75 m Sitka spruce
    let base_r = if is_douglas_fir { 56.0 } else { 52.0 };
    // Smooth-normal tapered furrowed conifer trunk (6 rings × 8 sectors = 96 smooth tris with bark UVs!)
    let t_rings = 6usize;
    let t_segs = 8usize;
    let mut trunk_grid: Vec<Vec<([i32; 3], [i32; 3], [i32; 2])>> = Vec::with_capacity(t_rings + 1);
    for ri in 0..=t_rings {
        let f = (ri as f64) / (t_rings as f64);
        let y = -40.0 + f * (height_q8 + 20.0);
        let lean_x = (f * 3.1).sin() * 18.0;
        let lean_z = (f * 2.4).cos() * 14.0;
        let rad = (base_r * (1.0 - 0.88 * f)).max(6.0);
        let mut ring = Vec::with_capacity(t_segs + 1);
        for si in 0..=t_segs {
            let a = (si as f64) * std::f64::consts::TAU / (t_segs as f64);
            let p = [(lean_x + a.cos() * rad).round() as i32, y.round() as i32, (lean_z + a.sin() * rad).round() as i32];
            let n = normalize_q9_int((a.cos() * 4096.0).round() as i64, 128, (a.sin() * 4096.0).round() as i64);
            let uv = [((si as f64) / (t_segs as f64) * 2.0 * 4096.0).round() as i32, (f * 6.0 * 4096.0).round() as i32];
            ring.push((p, n, uv));
        }
        trunk_grid.push(ring);
    }
    for ri in 0..t_rings {
        for si in 0..t_segs {
            let (p00, n00, u00) = trunk_grid[ri][si];
            let (p10, n10, u10) = trunk_grid[ri + 1][si];
            let (p01, n01, u01) = trunk_grid[ri][si + 1];
            let (p11, n11, u11) = trunk_grid[ri + 1][si + 1];
            if let Some(t1) = Wbvh2Prim::smooth_triangle(p00, p10, p11, n00, n10, n11, u00, u10, u11, V7MaterialId::SpruceBark, bark_flags, [70, 54, 42], 228) {
                prims.push(t1);
            }
            if let Some(t2) = Wbvh2Prim::smooth_triangle(p00, p11, p01, n00, n11, n01, u00, u11, u01, V7MaterialId::SpruceBark, bark_flags, [68, 52, 40], 228) {
                prims.push(t2);
            }
        }
    }

    // 11 organic sweeping evergreen bough whorls draped with layered feathery 3D needle fronds!
    let n_tiers = 11usize;
    let start_frac = if is_douglas_fir { 0.24 } else { 0.14 };
    let max_reach = if is_douglas_fir { 640.0 } else { 580.0 };
    let mut fronds = 0usize;
    for ti in 0..n_tiers {
        let f = (ti as f64) / ((n_tiers - 1) as f64);
        let y_tier = height_q8 * (start_frac + (0.97 - start_frac) * f);
        let reach_tier = (max_reach * (1.0 - 0.80 * f) + 88.0).clamp(84.0, max_reach);
        let n_boughs = if f < 0.55 { 6usize } else if f < 0.85 { 5usize } else { 4usize };
        let phase = (ti as f64) * 1.24 + ((next_u32(&mut rng) & 31) as f64) * 0.02;
        for bi in 0..n_boughs {
            let az = phase + (bi as f64) * (std::f64::consts::TAU / (n_boughs as f64)) + (((next_u32(&mut rng) & 63) as f64) - 32.0) * 0.008;
            let reach = reach_tier * (0.84 + ((next_u32(&mut rng) & 63) as f64) * 0.005);
            let ca = az.cos();
            let sa = az.sin();
            let rx = -sa;
            let rz = ca;
            let droop = if f < 0.72 { -112.0 * (1.0 - f) - 16.0 } else { 36.0 };

            // Emit 4 overlapping broad 3D V-folded feathery needle-bough sprays along each whorl arm!
            for seg in 0..4usize {
                let s0 = 0.14 + (seg as f64) * 0.22;
                let s1 = (s0 + 0.34).min(1.06);
                let r_base = reach * s0;
                let r_tip = reach * s1;
                let y0 = y_tier + droop * s0 + (((next_u32(&mut rng) & 31) as f64) - 16.0);
                let y_tip = y_tier + droop * s1 + if seg == 3 { 42.0 } else { -18.0 };
                let half_w = (reach * 0.36 * (1.0 - 0.14 * (seg as f64))).clamp(54.0, 210.0);
                let crest = 34.0 * (1.0 - 0.25 * f);

                let p_base = [(ca * r_base) as i32, y0 as i32, (sa * r_base) as i32];
                let p_tip = [(ca * r_tip) as i32, y_tip as i32, (sa * r_tip) as i32];
                let r_mid = 0.5 * (r_base + r_tip);
                let y_mid = 0.5 * (y0 + y_tip);
                let p_left = [(ca * r_mid - rx * half_w) as i32, (y_mid + crest) as i32, (sa * r_mid - rz * half_w) as i32];
                let p_right = [(ca * r_mid + rx * half_w) as i32, (y_mid - crest * 0.45) as i32, (sa * r_mid + rz * half_w) as i32];

                let v = ((next_u32(&mut rng) & 31) as i32) - 12;
                let sun_b = ((f * 26.0) as i32) + (seg as i32) * 5;
                let col = if is_douglas_fir {
                    [(26 + (v >> 1) + (sun_b >> 1)).clamp(16, 72) as u8, (66 + v + sun_b).clamp(38, 126) as u8, (30 + (v >> 1) + (sun_b >> 2)).clamp(18, 72) as u8]
                } else {
                    [(24 + (v >> 1) + (sun_b >> 1)).clamp(16, 68) as u8, (72 + v + sun_b).clamp(42, 130) as u8, (38 + (v >> 1) + (sun_b >> 2)).clamp(22, 78) as u8]
                };
                if let Some(t1) = Wbvh2Prim::flat_triangle(p_base, p_left, p_tip, V7MaterialId::SpruceNeedle, needle_flags, col, 144, None) {
                    prims.push(t1);
                }
                if let Some(t2) = Wbvh2Prim::flat_triangle(p_base, p_tip, p_right, V7MaterialId::SpruceNeedle, needle_flags, col, 150, None) {
                    prims.push(t2);
                }
                fronds += 1;
            }
        }
    }
    // Crown leader spire plumes at apex
    for k in 0..6usize {
        let a = (k as f64) * std::f64::consts::TAU / 6.0;
        let y0 = (height_q8 * 0.90) as i32;
        let y1 = (height_q8 + 110.0) as i32;
        let p0 = [0, y0, 0];
        let p1 = [(a.cos() * 78.0) as i32, y0 + 84, (a.sin() * 78.0) as i32];
        let p2 = [0, y1, 0];
        if let Some(t) = Wbvh2Prim::flat_triangle(p0, p1, p2, V7MaterialId::SpruceNeedle, needle_flags, [42, 92, 46], 138, None) {
            prims.push(t);
            fronds += 1;
        }
    }
    (prims, fronds)
}

/// Build a self-contained **Full Pacific Northwest Riparian Red Alder Tree BLAS** (Q8 meters,
/// smooth-normal forked trunk + broad multi-tiered lush leafy canopy, ONE single TLAS instance!).
fn build_full_pnw_alder_tree_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(620);
    let mut rng = seed ^ 0xA1DE_F011;
    let bark_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    let leaf_flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;

    // Gnarled lower bole + 4 spreading primary limbs (`PRIM_CAPSULE`)
    prims.push(Wbvh2Prim::capsule([0, -36, 0], [18, 340, -14], 42, 32, V7MaterialId::AlderBark, bark_flags, 11, 0, [84, 70, 56], 222));
    prims.push(Wbvh2Prim::capsule([18, 340, -14], [-10, 680, 18], 32, 22, V7MaterialId::AlderBark, bark_flags, 17, 0, [86, 72, 58], 220));
    let mut crown_centers: Vec<[i32; 3]> = Vec::new();
    for bi in 0..7usize {
        let az = (bi as f64) * 2.399_963_229_728_653 + 0.3;
        let reach = 280.0 + ((next_u32(&mut rng) & 127) as f64) * 2.2;
        let h_start = 460 + (bi as i32) * 78;
        let h_end = h_start + 340 + ((next_u32(&mut rng) & 127) as i32) * 2;
        let p0 = [0, h_start, 0];
        let p1 = [(az.cos() * reach) as i32, h_end, (az.sin() * reach) as i32];
        prims.push(Wbvh2Prim::capsule(p0, p1, 16, 6, V7MaterialId::AlderBark, bark_flags, (bi * 29 + 5) as i32, 0, [80, 66, 52], 222));
        crown_centers.push([(p0[0] + p1[0]) >> 1, (p0[1] + p1[1]) >> 1, (p0[2] + p1[2]) >> 1]);
        crown_centers.push(p1);
    }
    crown_centers.push([0, 1520, 0]);

    // 260 broad overlapping 3D V-folded ovate alder leaf clusters forming a rich rounded dome!
    let mut leaves = 0usize;
    for li in 0..260usize {
        let c = crown_centers[li % crown_centers.len()];
        let ga = (li as f64) * 2.399_963_229_728_653;
        let rad = 54.0 + ((next_u32(&mut rng) & 127) as f64) * 1.9;
        let dy = (((next_u32(&mut rng) & 127) as i32) - 56) * 2;
        let base = [c[0] + (ga.cos() * rad) as i32, (c[1] + dy).max(460), c[2] + (ga.sin() * rad) as i32];
        let az = ((next_u32(&mut rng) & 1023) as f64) * (std::f64::consts::TAU / 1024.0);
        let len = 84.0 + ((next_u32(&mut rng) & 63) as f64) * 1.1;
        let hw = len * 0.56;
        let ca = az.cos();
        let sa = az.sin();
        let rx = -sa;
        let rz = ca;
        let tip = [base[0] + (ca * len) as i32, base[1] + (((next_u32(&mut rng) & 31) as i32) - 10), base[2] + (sa * len) as i32];
        let wl = [base[0] + (ca * len * 0.48 - rx * hw) as i32, base[1] + 24, base[2] + (sa * len * 0.48 - rz * hw) as i32];
        let wr = [base[0] + (ca * len * 0.48 + rx * hw) as i32, base[1] + 18, base[2] + (sa * len * 0.48 + rz * hw) as i32];
        let v = ((next_u32(&mut rng) & 31) as i32) - 10;
        let hi_boost = ((base[1] - 500) >> 5).clamp(0, 28);
        let col = [
            (52 + (v >> 1) + (hi_boost >> 1)).clamp(30, 122) as u8,
            (108 + v + hi_boost).clamp(64, 174) as u8,
            (32 + (v >> 2)).clamp(18, 70) as u8,
        ];
        if let Some(t1) = Wbvh2Prim::flat_triangle(base, wl, tip, V7MaterialId::AlderLeaf, leaf_flags, col, 118, None) {
            prims.push(t1);
        }
        if let Some(t2) = Wbvh2Prim::flat_triangle(base, tip, wr, V7MaterialId::AlderLeaf, leaf_flags, col, 124, None) {
            prims.push(t2);
        }
        leaves += 1;
    }
    (prims, leaves)
}

// ============================================================================
// Museum-Grade Bank 1: Northlight Study Interior & Stone Terrace (`PRIM_TRI_SMOOTH`)
// ============================================================================

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct V7StudyStats {
    pub patio_slabs: usize,
    pub desk_planks: usize,
    pub study_prims: usize,
    pub smooth_study_prims: usize,
    pub terrace_boulders: usize,
}

fn build_museum_study_terrace_bank1(
    builder: &mut Wbvh2Builder,
    blas_moss_rock: BlasHandle2,
    seed: u32,
) -> Result<V7StudyStats, String> {
    let mut rng = seed ^ 0x570D_0007;
    let mut prims = Vec::with_capacity(2800);

    // 1. 18 Recessed Chamfered Stone Patio Flagstones (`WPBR1` slot 0 `slab_tiles`)
    let mut patio_slabs = 0usize;
    for r in 0..3usize {
        let stagger = if (r & 1) == 1 { 72 } else { 0 };
        for c in 0..6usize {
            let cx = -750 + (c as i32) * 300 + stagger - if c == 5 && stagger > 0 { 68 } else { 0 };
            let cz = 1164 + (r as i32) * 176;
            let tone = ((next_u32(&mut rng) & 23) as i32) - 12;
            let col = [(134 + tone).clamp(90, 178) as u8, (130 + tone).clamp(86, 174) as u8, (122 + tone).clamp(80, 166) as u8];
            let rough = (178 + ((next_u32(&mut rng) & 27) as i32) - 14).clamp(144, 216) as u8;
            push_smooth_beveled_box(
                &mut prims,
                cx, -14, 2, cz, 143, 83, 4, 0.0, 0.85,
                [(c as f64) * 0.37, (r as f64) * 0.43],
                V7MaterialId::DefaultStone,
                MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE,
                col,
                rough,
            );
            patio_slabs += 1;
        }
    }

    // 2. Museum-Grade Chamfered Smoked-Oak/Walnut Study Desk (`WPBR1` slot 1 `oak_wood_planks`)
    //    8 staggered bookmatched planks + mitered perimeter apron trim + 4 antique brass corner brackets!
    let mut desk_planks = 0usize;
    for r in 0..4usize {
        let cz = 151 + (r as i32) * 62;
        let split_x = if (r & 1) == 0 { -64 } else { 78 };
        for &(x0, x1) in &[(-286, split_x - 2), (split_x + 2, 286)] {
            let cx = (x0 + x1) / 2;
            let hx = (x1 - x0) / 2;
            let tone = ((next_u32(&mut rng) & 19) as i32) - 10;
            let col = [(104 + tone).clamp(64, 144) as u8, (72 + (tone * 3 / 4)).clamp(44, 108) as u8, (46 + (tone / 2)).clamp(28, 76) as u8];
            let rough = (96 + ((next_u32(&mut rng) & 23) as i32) - 12).clamp(72, 134) as u8;
            push_smooth_beveled_box(
                &mut prims,
                cx, 175, 191, cz, hx, 29, 2, 0.0, 1.15,
                [(desk_planks as f64) * 0.29, (r as f64) * 0.23],
                V7MaterialId::StudyOakDesk, 0, col, rough,
            );
            desk_planks += 1;
        }
    }
    // Mitered walnut edge apron framing the underside perimeter of the desk top
    push_smooth_beveled_box(&mut prims, 0, 166, 176, 122, 286, 5, 2, 0.0, 1.0, [0.1, 0.2], V7MaterialId::StudyOakDesk, 0, [84, 56, 36], 108);
    push_smooth_beveled_box(&mut prims, 0, 166, 176, 366, 286, 5, 2, 0.0, 1.0, [0.3, 0.4], V7MaterialId::StudyOakDesk, 0, [84, 56, 36], 108);
    push_smooth_beveled_box(&mut prims, -284, 166, 176, 244, 5, 124, 2, 0.0, 1.0, [0.2, 0.5], V7MaterialId::StudyOakDesk, 0, [84, 56, 36], 108);
    push_smooth_beveled_box(&mut prims, 284, 166, 176, 244, 5, 124, 2, 0.0, 1.0, [0.4, 0.1], V7MaterialId::StudyOakDesk, 0, [84, 56, 36], 108);
    // 4 inlaid antique brass corner brackets on the desk corners!
    for &(bx, bz) in &[(-282, 124), (282, 124), (-282, 364), (282, 364)] {
        push_smooth_beveled_box(&mut prims, bx, 174, 192, bz, 8, 8, 1, 0.0, 1.0, [0.0, 0.0], V7MaterialId::StudyBrass, 0, [212, 174, 94], 44);
    }

    // 3. Brushed Dark Bronze / Gunmetal Architectural Desk Legs + Cross Stretcher (NOT flat black!)
    //    Slightly wraps the legacy SDF legs (`x=±238, hx=8, hz=96`) so `bank 1` renders satin bronze!
    for &lx in &[-238i32, 238] {
        push_smooth_beveled_box(&mut prims, lx, 2, 175, 244, 10, 98, 2, 0.0, 1.0, [0.0, 0.0], V7MaterialId::StudyDarkBronze, 0, [68, 62, 56], 82);
        // Brass floor leveling plinth shoe
        push_smooth_beveled_box(&mut prims, lx, 0, 5, 244, 12, 100, 1, 0.0, 1.0, [0.0, 0.0], V7MaterialId::StudyBrass, 0, [168, 138, 78], 66);
    }
    // Lower dark-bronze cross stretcher tying the two structural desk legs together
    push_smooth_beveled_box(&mut prims, 0, 42, 52, 294, 232, 6, 2, 0.0, 1.0, [0.0, 0.0], V7MaterialId::StudyDarkBronze, 0, [64, 58, 52], 84);

    // 4. Sculpted Spun Antique Brass Architect Lamp (`(-138, 301, 229)`)
    //    Stepped turned weighted brass base + rotary dimmer knob
    push_smooth_lathe_ring(&mut prims, -169, 167, 191, 196, 36.0, 34.0, 28, V7MaterialId::StudyBrass, 0, [202, 166, 88], 46);
    push_smooth_lathe_ring(&mut prims, -169, 167, 196, 201, 34.0, 26.0, 28, V7MaterialId::StudyBrass, 0, [216, 178, 96], 40);
    push_smooth_lathe_ring(&mut prims, -169, 167, 201, 205, 26.0, 14.0, 24, V7MaterialId::StudyBrass, 0, [208, 170, 90], 44);
    push_smooth_lathe_ring(&mut prims, -148, 164, 196, 203, 5.0, 4.5, 16, V7MaterialId::StudyBrass, 0, [224, 186, 102], 38);
    // Smooth curved multi-segment spun brass gooseneck arm (graceful arch, zero harsh 90-deg pipe!)
    let goose_pts: [[i32; 3]; 8] = [
        [-176, 203, 176],
        [-184, 260, 182],
        [-186, 320, 184],
        [-180, 354, 190],
        [-164, 366, 202],
        [-146, 364, 218],
        [-138, 352, 229],
        [-138, 334, 229],
    ];
    for i in 0..goose_pts.len() - 1 {
        prims.push(Wbvh2Prim::capsule(goose_pts[i], goose_pts[i + 1], 4, 4, V7MaterialId::StudyBrass, 0, (i * 17 + 11) as i32, 0, [210, 172, 92], 42));
    }
    // Ribbed turned brass finial collar above shade
    push_smooth_lathe_ring(&mut prims, -138, 229, 332, 343, 11.0, 9.0, 24, V7MaterialId::StudyBrass, 0, [216, 178, 96], 40);
    // Silky smooth-normal 32-segment emerald-glass banker/architect shade + rolled brass rim bead!
    push_smooth_lathe_ring(&mut prims, -138, 229, 303, 334, 50.0, 14.0, 32, V7MaterialId::StudyLampShade, MAT_FLAG_DOUBLE_SIDED, [32, 86, 58], 46);
    push_smooth_lathe_ring(&mut prims, -138, 229, 299, 303, 51.5, 50.0, 32, V7MaterialId::StudyBrass, MAT_FLAG_DOUBLE_SIDED, [220, 182, 98], 38);
    // Inner warm translucent frosted diffuser dome/bulb (`r=12`, `10×20` smooth sphere!)
    push_smooth_sphere(&mut prims, [-138, 295, 229], 12.0, 10, 20, V7MaterialId::StudyLampDiffuser, 0, [255, 232, 182], 24);

    // 5. Museum-Grade Brass & Glass Armillary Astrolabe Globe (`(128, 250, 287)`)
    //    Stepped beveled walnut plinth + 28-seg turned brass pedestal + smooth frosted amber glass
    //    core sphere (`r=34`) + 3 beveled intersecting brass armillary rings + polar brass finials!
    push_smooth_beveled_box(&mut prims, 128, 191, 199, 287, 56, 48, 3, 0.0, 1.0, [0.2, 0.3], V7MaterialId::StudyOakDesk, 0, [76, 50, 32], 92);
    push_smooth_beveled_box(&mut prims, 128, 199, 204, 287, 48, 40, 2, 0.0, 1.0, [0.4, 0.1], V7MaterialId::StudyOakDesk, 0, [84, 56, 36], 86);
    push_smooth_lathe_ring(&mut prims, 128, 287, 204, 211, 24.0, 18.0, 28, V7MaterialId::StudyBrass, 0, [206, 168, 88], 42);
    push_smooth_lathe_ring(&mut prims, 128, 287, 211, 217, 18.0, 12.0, 28, V7MaterialId::StudyBrass, 0, [220, 182, 98], 36);
    // Frosted amber-glass celestial core sphere (`r=33`, `14×28` smooth-normal `PRIM_TRI_SMOOTH`!)
    push_smooth_sphere(&mut prims, [128, 252, 287], 33.0, 14, 28, V7MaterialId::StudyAstrolabeGlass, 0, [232, 196, 128], 26);
    // 3 precision intersecting smooth-normal antique brass armillary rings!
    push_smooth_armillary_ring(&mut prims, [128, 252, 287], 39.5, 2.2, std::f64::consts::FRAC_PI_2, 0.18, 32, 8, V7MaterialId::StudyBrass, [222, 182, 96], 34);
    push_smooth_armillary_ring(&mut prims, [128, 252, 287], 38.0, 2.0, 0.22, -0.14, 32, 8, V7MaterialId::StudyBrass, [212, 174, 90], 38);
    push_smooth_armillary_ring(&mut prims, [128, 252, 287], 36.8, 1.8, 0.42, 0.35, 32, 8, V7MaterialId::StudyBrass, [226, 188, 104], 32);
    // Polar axis spindle & crown finial
    prims.push(Wbvh2Prim::capsule([128, 215, 287], [128, 297, 287], 2, 2, V7MaterialId::StudyBrass, 0, 55, 0, [218, 180, 96], 36));
    push_smooth_sphere(&mut prims, [128, 299, 287], 4.2, 6, 12, V7MaterialId::StudyBrass, 0, [228, 190, 104], 30);

    // 6. Thick Multi-Page Beveled Open Field Folio + Leather Spine + Brass Fountain Pen (`(-9, 191..202, 194)`)
    push_smooth_beveled_box(&mut prims, -9, 191, 194, 194, 67, 46, 1, 0.0, 1.0, [0.0, 0.0], V7MaterialId::StudyLeather, 0, [74, 48, 32], 164);
    // Left & right thick beveled cotton paper page stacks (subtle dual-tier bevels for realistic page depth!)
    push_smooth_beveled_box(&mut prims, -41, 194, 199, 194, 31, 42, 1, 0.0, 1.0, [0.0, 0.0], V7MaterialId::StudyPaperFolio, 0, [230, 222, 202], 210);
    push_smooth_beveled_box(&mut prims, -41, 199, 201, 194, 29, 41, 1, 0.0, 1.0, [0.0, 0.0], V7MaterialId::StudyPaperFolio, 0, [236, 228, 210], 206);
    push_smooth_beveled_box(&mut prims, 23, 194, 199, 194, 31, 42, 1, 0.0, 1.0, [0.0, 0.0], V7MaterialId::StudyPaperFolio, 0, [228, 220, 200], 210);
    push_smooth_beveled_box(&mut prims, 23, 199, 201, 194, 29, 41, 1, 0.0, 1.0, [0.0, 0.0], V7MaterialId::StudyPaperFolio, 0, [234, 226, 208], 206);
    // Curved center gutter binding & turned antique brass fountain pen with tapered nib
    prims.push(Wbvh2Prim::capsule([-9, 195, 152], [-9, 195, 236], 3, 3, V7MaterialId::StudyLeather, 0, 61, 0, [64, 40, 26], 154));
    prims.push(Wbvh2Prim::capsule([66, 194, 168], [72, 194, 212], 3, 2, V7MaterialId::StudyBrass, 0, 63, 0, [210, 172, 90], 42));
    prims.push(Wbvh2Prim::capsule([72, 194, 212], [74, 193, 224], 2, 1, V7MaterialId::StudyBrass, 0, 67, 0, [232, 196, 112], 34));

    // 7. Clean 4-Tier Beveled Cotton Paper Stack + Rotated Walnut-Leather Field Journal (`(-159, 191..226, 292)`)
    //    Wraps the legacy SDF stack/journal cleanly (`+2..+4` Q8 margin) -> ZERO Z-fighting speckles!
    push_smooth_beveled_box(&mut prims, -159, 191, 197, 292, 42, 35, 1, 0.0, 1.0, [0.0, 0.0], V7MaterialId::StudyPaperFolio, 0, [232, 224, 206], 208);
    push_smooth_beveled_box(&mut prims, -158, 197, 202, 291, 41, 34, 1, 0.01, 1.0, [0.0, 0.0], V7MaterialId::StudyPaperFolio, 0, [226, 218, 200], 212);
    push_smooth_beveled_box(&mut prims, -160, 202, 207, 293, 41, 34, 1, -0.01, 1.0, [0.0, 0.0], V7MaterialId::StudyPaperFolio, 0, [236, 228, 210], 206);
    push_smooth_beveled_box(&mut prims, -159, 207, 211, 292, 40, 33, 1, 0.005, 1.0, [0.0, 0.0], V7MaterialId::StudyPaperFolio, 0, [230, 222, 204], 210);
    // Rotated walnut-leather field journal resting neatly atop the stack + cream page inset + brass clasp!
    push_smooth_beveled_box(&mut prims, -162, 211, 214, 286, 39, 32, 1, 0.125, 1.0, [0.0, 0.0], V7MaterialId::StudyLeather, 0, [74, 46, 30], 158);
    push_smooth_beveled_box(&mut prims, -162, 214, 222, 286, 37, 30, 1, 0.125, 1.0, [0.0, 0.0], V7MaterialId::StudyPaperFolio, 0, [228, 220, 200], 210);
    push_smooth_beveled_box(&mut prims, -162, 222, 226, 286, 39, 32, 1, 0.125, 1.0, [0.0, 0.0], V7MaterialId::StudyLeather, 0, [82, 52, 34], 152);
    push_smooth_beveled_box(&mut prims, -124, 214, 223, 281, 3, 6, 1, 0.125, 1.0, [0.0, 0.0], V7MaterialId::StudyBrass, 0, [218, 180, 96], 42);

    let study_prims = prims.len();
    let smooth_study_prims = prims.iter().filter(|p| (p.words[0] & 3) == PRIM_TRI_SMOOTH).count();
    let blas_study = builder.add_blas(prims, 4)?;
    let id_xf = Pga16TransformQ12::from_pga16_angles_and_scale(0.0, 0.0, 0.0, 0.0, 0.0, 4096);
    builder.add_instance(1, blas_study, 0, [0, 0, 0], id_xf, [255, 255, 255], 0, 3867, ScatterKind::GraniteBoulder, 0);

    // 8. 4 High-Poly Smooth-Normal Poly Haven Mossy Terrace Rim Boulders (`rock_moss_set_01`)
    let rim_sites: [([i32; 3], f64, i32); 4] = [
        ([-1140, -68, 1740], 0.45, 1160),
        ([1120, -248, 1760], 2.10, 1120),
        ([-960, -108, 2240], 1.25, 1020),
        ([940, -264, 2280], 3.85, 1080),
    ];
    for &(pos, yaw, sc) in &rim_sites {
        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
        builder.add_instance(1, blas_moss_rock, 0, pos, xf, [242, 244, 236], 0, 3867, ScatterKind::GraniteBoulder, 96);
    }

    Ok(V7StudyStats {
        patio_slabs,
        desk_planks,
        study_prims,
        smooth_study_prims,
        terrace_boulders: rim_sites.len(),
    })
}

// ============================================================================
// Complete `v7` Northlight `0–150 m` Forested Valley + Study Exporter
// ============================================================================

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct V7ValleyStats {
    pub hero_trees: usize,
    pub valley_conifers: usize,
    pub valley_alders: usize,
    pub total_trees: usize,
    pub grass_carpets: usize,
    pub sedge_tussocks: usize,
    pub sword_ferns: usize,
    pub granite_boulders_outcrops: usize,
    pub river_cobbles: usize,
    pub deadfall_logs_roots: usize,
    pub duff_clusters: usize,
    pub effective_leaves_fronds: usize,
    pub effective_triangles: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct NorthlightV7Bundle {
    #[serde(skip_serializing)]
    pub wbvh2_words: Vec<i32>,
    pub wbvh2_audit: Wbvh2Audit,
    pub valley_stats: V7ValleyStats,
    pub study_stats: V7StudyStats,
    pub external_scan_receipts: Vec<GltfScanProvenance>,
}

/// Exact `64×64` committed `Valley__Cell` bilinear terrain/water/slope sampler matching `browser_walk.Wrela`.
struct FullValleySampler<'a> {
    grid: Vec<Option<&'a ValleyCellMicroSample>>,
    fallback: &'a ValleyCellMicroSample,
}

impl<'a> FullValleySampler<'a> {
    fn new(cells: &'a [ValleyCellMicroSample]) -> Self {
        let mut grid = vec![None; 64 * 64];
        for c in cells {
            if c.u < 64 && c.v < 64 {
                grid[c.u + c.v * 64] = Some(c);
            }
        }
        Self { grid, fallback: &cells[0] }
    }

    #[inline]
    fn cell(&self, u: usize, v: usize) -> &'a ValleyCellMicroSample {
        let uc = u.min(63);
        let vc = v.min(63);
        self.grid[uc + vc * 64].unwrap_or(self.fallback)
    }

    /// Exact bilinear `(bed_y_q8, water_q8, slope_abs_q8)` at world `(x_q8, z_q8)`.
    fn sample(&self, x_q8: i32, z_q8: i32) -> (i32, i32, i32) {
        let gx = (x_q8 + 28109).clamp(0, 64511);
        let gz = (61952 - z_q8).clamp(0, 64511);
        let u0 = (gx >> 10) as usize;
        let v0 = (gz >> 10) as usize;
        let tx = (gx & 1023) >> 2;
        let tz = (gz & 1023) >> 2;
        let c00 = self.cell(u0, v0);
        let c10 = self.cell(u0 + 1, v0);
        let c01 = self.cell(u0, v0 + 1);
        let c11 = self.cell(u0 + 1, v0 + 1);
        let bilerp = |a: i32, b: i32, c: i32, d: i32| -> i32 {
            let top = a + (((b - a) * tx) >> 8);
            let bot = c + (((d - c) * tx) >> 8);
            top + (((bot - top) * tz) >> 8)
        };
        let bed = bilerp(c00.surface_height_q8, c10.surface_height_q8, c01.surface_height_q8, c11.surface_height_q8);
        let wat = bilerp(c00.water_q8, c10.water_q8, c01.water_q8, c11.water_q8);
        let slope = (c10.surface_height_q8 - c00.surface_height_q8).abs()
            + (c01.surface_height_q8 - c00.surface_height_q8).abs();
        (bed, wat, slope)
    }
}

#[inline]
fn inside_northlight_exclusion(x_q8: i32, z_q8: i32) -> bool {
    let in_building_deck = z_q8 <= 1720 && x_q8.abs() <= 1120;
    let in_ramp = z_q8 <= 2620 && (x_q8 - 450).abs() <= 280;
    in_building_deck || in_ramp
}

/// Build the complete `v7` Northlight 2-bank `WBVH2` binary asset (`bank 0` = `0–150 m` Dense
/// Forested Valley + Continuous Groundcover + Smooth-Normal Poly Haven Scans; `bank 1` =
/// Museum-Grade Study Interior & Stone Terrace).
pub fn build_northlight_v7_wbvh2(
    cells: &[ValleyCellMicroSample],
    scans: Option<&V7ExternalScans>,
    seed: u32,
) -> Result<NorthlightV7Bundle, String> {
    if cells.is_empty() {
        return Err("build_northlight_v7_wbvh2 requires committed Valley__Cell samples".into());
    }
    let sampler = FullValleySampler::new(cells);
    let mut rng = seed ^ 0x7700_F04E;
    let mut builder = Wbvh2Builder::new();
    let mut vstats = V7ValleyStats::default();

    // 1. Build High-Poly Smooth-Normal Poly Haven BLASes (`PRIM_TRI_SMOOTH`, 1k-2k tris each!).
    let rock_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    let leaf_flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;

    let boulder_prims = if let Some(ext) = scans {
        mesh_to_smooth_wbvh2_prims(&ext.boulder.0, 512.0, 2.0, V7MaterialId::GraniteBoulder, rock_flags)?
    } else {
        mesh_to_smooth_wbvh2_prims(&generate_cc0_boulder_mesh(seed ^ 0xB001, 2), 512.0, 2.0, V7MaterialId::GraniteBoulder, rock_flags)?
    };
    let blas_boulder = builder.add_blas(boulder_prims, 4)?;

    let moss_rock_prims = if let Some(ext) = scans {
        mesh_to_smooth_wbvh2_prims(&ext.moss_rock.0, 512.0, 2.0, V7MaterialId::GraniteBoulder, rock_flags)?
    } else {
        mesh_to_smooth_wbvh2_prims(&generate_cc0_boulder_mesh(seed ^ 0xB002, 2), 512.0, 2.0, V7MaterialId::GraniteBoulder, rock_flags)?
    };
    let blas_moss_rock = builder.add_blas(moss_rock_prims, 4)?;

    let cobble_prims = if let Some(ext) = scans {
        mesh_to_smooth_wbvh2_prims(&ext.cobble.0, 512.0, 1.5, V7MaterialId::RiverCobble, rock_flags)?
    } else {
        mesh_to_smooth_wbvh2_prims(&generate_cc0_single_cobble_mesh(seed ^ 0xC0BB), 512.0, 1.5, V7MaterialId::RiverCobble, rock_flags)?
    };
    let blas_cobble = builder.add_blas(cobble_prims, 4)?;

    let fern_prims = if let Some(ext) = scans {
        mesh_to_smooth_wbvh2_prims(&ext.fern.0, 512.0, 1.0, V7MaterialId::SwordFern, leaf_flags)?
    } else {
        build_sword_fern_blas(seed ^ 0xFE40).into_iter().map(Wbvh2Prim::from_wbvh1).collect()
    };
    let blas_fern = builder.add_blas(fern_prims, 4)?;

    let mut root_log_prims = build_mossy_deadfall_log_blas(seed ^ 0xDEAD);
    if let Some(ext) = scans {
        root_log_prims.extend(mesh_to_smooth_wbvh2_prims(&ext.root_cluster.0, 420.0, 2.0, V7MaterialId::ExposedRootWrack, rock_flags)?);
    }
    let blas_deadfall_log = builder.add_blas(root_log_prims, 4)?;

    let mut duff_prims: Vec<Wbvh2Prim> = build_duff_wrack_blas(seed ^ 0xD0FF)
        .into_iter()
        .map(Wbvh2Prim::from_wbvh1)
        .collect();
    if let Some(ext) = scans {
        duff_prims.extend(mesh_to_smooth_wbvh2_prims(&ext.dry_branch.0, 360.0, 1.5, V7MaterialId::ExposedRootWrack, MAT_FLAG_POROUS_WETTABLE)?);
    }
    let blas_duff = builder.add_blas(duff_prims, 4)?;

    let root_moss_prims: Vec<Wbvh2Prim> = build_root_moss_blas(seed ^ 0x4055)
        .into_iter()
        .map(Wbvh2Prim::from_wbvh1)
        .collect();
    let blas_root_moss = builder.add_blas(root_moss_prims, 4)?;

    let blas_grass_carpet = builder.add_blas(build_fine_grass_carpet_blas(seed ^ 0x6AA5), 4)?;
    let blas_sedge = builder.add_blas(
        build_riparian_sedge_blas(seed ^ 0x5ED9).into_iter().map(Wbvh2Prim::from_wbvh1).collect(),
        4,
    )?;

    // 2. Hero Foreground Palubicki Red Alder & PNW Spruce BLASes (ultra-crisp near riverbank 0-28 m)
    let (_skel_alder, alder_trunk_p, alder_anchors) = build_palubicki_alder_skeleton(seed, None, None, 160);
    let blas_hero_alder_trunk = builder.add_blas(alder_trunk_p.into_iter().map(Wbvh2Prim::from_wbvh1).collect(), 4)?;
    let blas_alder_spray = builder.add_blas(build_alder_leaf_spray_blas(seed ^ 0x1111).into_iter().map(Wbvh2Prim::from_wbvh1).collect(), 4)?;

    let (_skel_spruce, spruce_trunk_p, spruce_anchors) = build_palubicki_spruce_skeleton(seed ^ 0x5980);
    let blas_hero_spruce_trunk = builder.add_blas(spruce_trunk_p.into_iter().map(Wbvh2Prim::from_wbvh1).collect(), 4)?;
    let blas_spruce_plume = builder.add_blas(build_spruce_needle_plume_blas(seed ^ 0x594E).into_iter().map(Wbvh2Prim::from_wbvh1).collect(), 4)?;

    // 3. Full Self-Contained PNW Forest Tree BLASes (1 TLAS instance per tree -> 220+ lush trees across 0-150 m!)
    let (spruce_full_p, spruce_full_fronds) = build_full_pnw_conifer_tree_blas(seed ^ 0x517A, false);
    let blas_full_spruce = builder.add_blas(spruce_full_p, 6)?;
    let (fir_full_p, fir_full_fronds) = build_full_pnw_conifer_tree_blas(seed ^ 0xD006, true);
    let blas_full_fir = builder.add_blas(fir_full_p, 6)?;
    let (alder_full_p, alder_full_leaves) = build_full_pnw_alder_tree_blas(seed ^ 0xA1DE);
    let blas_full_alder = builder.add_blas(alder_full_p, 6)?;

    // ========================================================================
    // Bank 0 Population A: 4 Hero Foreground Full-Detail Palubicki Trees (`0–28 m`)
    // ========================================================================
    for (si, &([ax, az], yaw_site, scale_site, max_c)) in [
        ([-1350, 4500], 0.35, 4096, alder_anchors.len()),
        ([-460, 6500], 2.15, 3600, alder_anchors.len().min(156)),
    ]
    .iter()
    .enumerate()
    {
        let (bed_y, _, _) = sampler.sample(ax, az);
        let root_p = [ax, bed_y - 12, az];
        let txf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw_site, 0.0, 0.0, 0.01, -0.01, scale_site);
        builder.add_instance(0, blas_hero_alder_trunk, 0, root_p, txf, [255, 255, 255], 12, 0, ScatterKind::HeroAlderTrunk, 140);
        vstats.hero_trees += 1;
        vstats.valley_alders += 1;
        vstats.total_trees += 1;
        for (ai, anc) in alder_anchors.iter().take(max_c).enumerate() {
            let wp = txf.transform_point_fwd(root_p, anc.pos_q8);
            let yaw = yaw_site + f64::from(anc.dir_q12[2]).atan2(f64::from(anc.dir_q12[0])) + (ai as f64) * 1.17;
            let pitch = ((f64::from(anc.dir_q12[1]) / 4096.0).clamp(-0.6, 0.7)) * 0.65;
            let sc = (1024 * anc.scale_world_q8 * scale_site / (256 * 4096)).clamp(720, 1840);
            let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, pitch, 0.0, 0.02, -0.02, sc);
            let st = anc.sun_tint_q8;
            builder.add_instance(
                0,
                blas_alder_spray,
                0,
                wp,
                xf,
                [((232 * st) >> 8).clamp(148, 255) as u8, ((250 * st) >> 8).clamp(162, 255) as u8, ((216 * st) >> 8).clamp(138, 244) as u8],
                anc.sway8,
                si as u16,
                ScatterKind::AlderLeafCluster,
                0,
            );
            vstats.effective_leaves_fronds += 56;
            vstats.effective_triangles += blas_alder_spray.tri_count;
        }
    }

    for &([sx, sz], yaw_site, scale_site, max_p) in &[
        ([-1450, 5600], 0.85, 4096, spruce_anchors.len()),
        ([560, 6600], 2.75, 2520, spruce_anchors.len().min(136)),
    ] {
        let (bed_y, _, _) = sampler.sample(sx, sz);
        let root_p = [sx, bed_y - 14, sz];
        let txf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw_site, 0.0, 0.0, 0.008, -0.008, scale_site);
        builder.add_instance(0, blas_hero_spruce_trunk, 0, root_p, txf, [255, 255, 255], 8, 0, ScatterKind::HeroSpruceTrunk, 140);
        vstats.hero_trees += 1;
        vstats.valley_conifers += 1;
        vstats.total_trees += 1;
        for (pi, anc) in spruce_anchors.iter().take(max_p).enumerate() {
            let wp = txf.transform_point_fwd(root_p, anc.pos_q8);
            let yaw = yaw_site + f64::from(anc.dir_q12[2]).atan2(f64::from(anc.dir_q12[0]));
            let pitch = ((f64::from(anc.dir_q12[1]) / 4096.0).clamp(-0.45, 0.55)) * 0.5;
            let roll = (((pi as i32 & 7) - 3) as f64) * 0.06;
            let sc = (1024 * anc.scale_world_q8 * scale_site / (256 * 4096)).clamp(580, 1880);
            let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, pitch, roll, 0.015, -0.015, sc);
            let st = anc.sun_tint_q8;
            builder.add_instance(
                0,
                blas_spruce_plume,
                0,
                wp,
                xf,
                [((218 * st) >> 8).clamp(140, 245) as u8, ((244 * st) >> 8).clamp(162, 255) as u8, ((226 * st) >> 8).clamp(148, 248) as u8],
                anc.sway8,
                0,
                ScatterKind::SpruceNeedlePlume,
                0,
            );
            vstats.effective_leaves_fronds += 56;
            vstats.effective_triangles += blas_spruce_plume.tri_count;
        }
    }

    // ========================================================================
    // Bank 0 Population B: 200+ Dense PNW Valley Forest Trees (`0–150 m` = `z in [1800..38400]`)!
    // Driven strictly by committed `Valley__Cell` elevation/water/slope/fir/alder columns!
    // ========================================================================
    let mut placed_trees: Vec<[i32; 2]> = vec![[-1350, 4500], [-460, 6500], [-1450, 5600], [560, 6600]];
    let mut sorted_cells: Vec<&ValleyCellMicroSample> = cells.iter().collect();
    sorted_cells.sort_by_key(|c| c.cell_id());

    // First pass: dense forested valley groves across `0–150 m` (`x in [-18000..+20000], z in [2000..38400]`)!
    for cell in &sorted_cells {
        let (cx0, cz0) = cell.world_center_xz_q8();
        if !(-18000..=20000).contains(&cx0) || !(2000..=38400).contains(&cz0) {
            continue;
        }
        // Keep the immediate foreground river viewing basin clear for trees (framing left/right slopes!)
        let in_foreground_basin = cz0 < 6800 && cx0 > -1400 && cx0 < 1600;
        if in_foreground_basin || cell.water_q8 >= 10 {
            continue;
        }
        // Keep camera frustum coverage dense (`|x| <= z * 0.95 + 2800`) so EVERY tree contributes visually!
        let frustum_half_w = (cz0 * 95 / 100) + 2800;
        if (cx0 - 250).abs() > frustum_half_w {
            continue;
        }

        // Ecological suitability from committed Valley columns (soil, moisture, fir/alder/grass, slope)
        let (_, _, slope_c) = sampler.sample(cx0, cz0);
        if slope_c > 760 {
            continue; // Too sheer cliff -> granite rock outcrop instead!
        }
        let forest_signal = cell.fir + cell.alder + cell.soil / 4 + if cell.grass > 0 || cell.moss > 0 { 24 } else { 0 };
        if forest_signal <= 0 {
            continue;
        }

        // Spatial density: denser lush groves along near/mid hillsides (`z < 22000`) + full ridge canopy (`22000..38400`)!
        let attempts = if cz0 < 14000 {
            2usize
        } else if cz0 < 26000 {
            if (next_u32(&mut rng) & 3) != 0 { 1 } else { 0 }
        } else if (next_u32(&mut rng) & 3) == 0 {
            1
        } else {
            0
        };
        let min_spacing_q8 = if cz0 < 12000 { 680 } else if cz0 < 24000 { 980 } else { 1380 };

        for _ in 0..attempts {
            if vstats.total_trees >= 236 {
                break;
            }
            let rx = cx0 - 460 + ((next_u32(&mut rng) % 920) as i32);
            let rz = cz0 - 460 + ((next_u32(&mut rng) % 920) as i32);
            if inside_northlight_exclusion(rx, rz) || (rz < 6600 && rx > -1280 && rx < 1480) {
                continue;
            }
            let (bed_y, wat, slp) = sampler.sample(rx, rz);
            if wat >= 8 || slp > 740 {
                continue;
            }
            // Enforce natural spacing so crowns overlap organically without colliding trunks!
            if placed_trees.iter().any(|p| {
                let dx = i64::from(rx - p[0]);
                let dz = i64::from(rz - p[1]);
                dx * dx + dz * dz < i64::from(min_spacing_q8) * i64::from(min_spacing_q8)
            }) {
                continue;
            }

            let near_water = cell.shore_wet_bank() || cell.bank_damp >= 110 || cell.alder > cell.fir;
            let species_roll = next_u32(&mut rng) % 10;
            let (blas_tree, kind, is_alder, leaf_count) = if near_water && species_roll < 5 {
                (blas_full_alder, ScatterKind::HeroAlderTrunk, true, alder_full_leaves)
            } else if species_roll < 6 {
                (blas_full_spruce, ScatterKind::HeroSpruceTrunk, false, spruce_full_fronds)
            } else {
                (blas_full_fir, ScatterKind::HeroSpruceTrunk, false, fir_full_fronds)
            };

            let yaw = ((next_u32(&mut rng) & 1023) as f64) * (std::f64::consts::TAU / 1024.0);
            let lean_x = (((next_u32(&mut rng) & 31) as f64) - 16.0) * 0.004;
            let lean_z = (((next_u32(&mut rng) & 31) as f64) - 16.0) * 0.004;
            // Rich organic height variation (`0.72×..1.48×` — mature towering PNW evergreens on ridges!)
            let dist_boost = if rz > 16000 { 640 } else { 0 };
            let sc = (2950 + dist_boost + ((next_u32(&mut rng) % 2100) as i32)).clamp(2600, 5800);
            let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, lean_x, lean_z, sc);
            let tv = 206 + ((next_u32(&mut rng) & 47) as u8);
            builder.add_instance(
                0,
                blas_tree,
                0,
                [rx, bed_y - 24, rz],
                xf,
                [tv.saturating_sub(10), tv, tv.saturating_sub(8)],
                24,
                cell.cell_id(),
                kind,
                cell.bank_damp.clamp(0, 255) as u8,
            );
            placed_trees.push([rx, rz]);
            vstats.total_trees += 1;
            if is_alder {
                vstats.valley_alders += 1;
            } else {
                vstats.valley_conifers += 1;
            }
            vstats.effective_leaves_fronds += leaf_count;
            vstats.effective_triangles += blas_tree.tri_count + blas_tree.smooth_tri_count;
        }
    }

    // ========================================================================
    // Bank 0 Population C: Continuous Groundcover (`0–45 m`, `z in [1700..12000]`)!
    // Dense grass/sedge carpets, ferns, smooth boulders/outcrops, graded cobbles, mossy deadfall!
    // ========================================================================
    for cell in &sorted_cells {
        let (cx0, cz0) = cell.world_center_xz_q8();
        if !(-5600..=6400).contains(&cx0) || !(1700..=12000).contains(&cz0) {
            continue;
        }
        let near_core = (-4200..=4600).contains(&cx0) && (1700..=10800).contains(&cz0);
        let pebble_score = cell.shore_pebble();
        let litter_score = cell.shore_litter();
        let wet_bank = cell.shore_wet_bank();
        let damp = cell.bank_damp.clamp(0, 255) as u8;
        let cell_id = cell.cell_id();
        let wind_tx = (f64::from(cell.wind_x.clamp(-128, 128)) / 1024.0).clamp(-0.12, 0.12);
        let wind_tz = (f64::from(cell.wind_z.clamp(-128, 128)) / 1024.0).clamp(-0.12, 0.12);

        let pick = |rng_s: &mut u32| -> Option<(i32, i32, i32, i32, i32)> {
            let rx = cx0 - 480 + ((next_u32(rng_s) % 960) as i32);
            let rz = cz0 - 480 + ((next_u32(rng_s) % 960) as i32);
            if inside_northlight_exclusion(rx, rz) {
                return None;
            }
            let (by, bw, slp) = sampler.sample(rx, rz);
            Some((rx, rz, by, bw, slp))
        };

        // 1. Continuous Fine Grass / Meadow Carpets (eliminating bare flat green/mud patches!)
        let grass_driver = cell.grass * 2 + cell.sedge * 2 + cell.moss + if cell.water_q8 <= 18 && cell.soil >= 64 { 28 } else { 0 };
        let carpet_want = if cell.water_q8 <= 16 && grass_driver > 0 && cell.conifer_duff < 210 {
            if near_core { 8usize } else { 4usize }
        } else {
            0
        };
        for _ in 0..carpet_want {
            if vstats.grass_carpets >= 460 {
                break;
            }
            if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                if bw <= 10 {
                    let yaw = ((next_u32(&mut rng) & 1023) as f64) * (std::f64::consts::TAU / 1024.0);
                    let sc = 880 + ((next_u32(&mut rng) % 520) as i32);
                    let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, wind_tx * 0.5, wind_tz * 0.5, sc);
                    let gt = 204 + ((next_u32(&mut rng) & 47) as u8);
                    builder.add_instance(0, blas_grass_carpet, 0, [rx, by - 4, rz], xf, [gt, gt, gt.saturating_sub(22)], 120, cell_id, ScatterKind::RiparianSedge, damp);
                    vstats.grass_carpets += 1;
                    vstats.effective_triangles += blas_grass_carpet.smooth_tri_count;
                }
            }
        }

        // 2. Lush Shoreline Sedge Tussocks hugging wet banks & water margins (`0–42 m`)
        if near_core && cell.water_q8 <= 42 && (cell.sedge > 0 || wet_bank || cell.bank_damp >= 72 || cell.water_q8 > 0) {
            let sedge_n = if wet_bank || (1..=36).contains(&cell.water_q8) { 6usize } else { 3usize };
            for _ in 0..sedge_n {
                if vstats.sedge_tussocks >= 160 {
                    break;
                }
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    if bw <= 28 {
                        let yaw = ((next_u32(&mut rng) & 1023) as f64) * (std::f64::consts::TAU / 1024.0);
                        let sc = 760 + ((next_u32(&mut rng) % 480) as i32);
                        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, wind_tx * 0.8, wind_tz * 0.8, sc);
                        let gt = 206 + ((next_u32(&mut rng) & 45) as u8);
                        builder.add_instance(0, blas_sedge, 0, [rx, by - 4, rz], xf, [gt, gt, gt.saturating_sub(18)], 148, cell_id, ScatterKind::RiparianSedge, damp);
                        vstats.sedge_tussocks += 1;
                        vstats.effective_triangles += blas_sedge.tri_count;
                    }
                }
            }
        }

        // 3. Real Scanned Smooth-Normal Poly Haven `fern_02` Rosettes under trees & along banks!
        let fern_driver = cell.fern * 4 + cell.conifer_duff / 3 + cell.exposed_roots / 3 + cell.moss + cell.bank_damp / 4;
        if cell.water_q8 <= 8 && fern_driver >= 22 {
            let fern_n = if near_core { 3usize } else { 1usize };
            for _ in 0..fern_n {
                if vstats.sword_ferns >= 110 {
                    break;
                }
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    if bw <= 6 {
                        let yaw = ((next_u32(&mut rng) & 1023) as f64) * (std::f64::consts::TAU / 1024.0);
                        let sc = 920 + ((next_u32(&mut rng) % 620) as i32);
                        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, wind_tx * 0.6, wind_tz * 0.6, sc);
                        let gt = 216 + ((next_u32(&mut rng) & 35) as u8);
                        builder.add_instance(0, blas_fern, 0, [rx, by - 4, rz], xf, [gt.saturating_sub(14), gt, gt.saturating_sub(22)], 96, cell_id, ScatterKind::SwordFern, damp);
                        vstats.sword_ferns += 1;
                        vstats.effective_triangles += blas_fern.smooth_tri_count + blas_fern.tri_count;
                    }
                }
            }
        }

        // 4. High-Poly Smooth-Normal Granite Boulders & Exposed Hillside Rock Outcrops!
        let (_, _, c_slope) = sampler.sample(cx0, cz0);
        let rock_want = if c_slope >= 260 {
            2usize // Steep grade -> dramatic granite rock outcrops!
        } else if near_core && cell.water_q8 <= 42 && (cell.soil < 205 || pebble_score >= 28 || cell.exposed_roots >= 96) {
            if pebble_score >= 76 { 2 } else { 1 }
        } else {
            0
        };
        for _ in 0..rock_want {
            if vstats.granite_boulders_outcrops >= 76 {
                break;
            }
            if let Some((rx, rz, by, bw, slp)) = pick(&mut rng) {
                if bw < 64 {
                    let yaw = ((next_u32(&mut rng) & 1023) as f64) * (std::f64::consts::TAU / 1024.0);
                    let pitch = (((next_u32(&mut rng) & 63) as f64) - 32.0) * 0.008;
                    let roll = (((next_u32(&mut rng) & 63) as f64) - 32.0) * 0.008;
                    let sc = if slp >= 260 {
                        1280 + ((next_u32(&mut rng) % 1120) as i32) // Large stratified slope rock outcrop!
                    } else {
                        780 + ((next_u32(&mut rng) % 720) as i32)
                    };
                    let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, pitch, roll, 0.0, 0.0, sc);
                    let tone = 216 + ((next_u32(&mut rng) & 39) as u8);
                    let bh = if (vstats.granite_boulders_outcrops & 1) == 0 { blas_boulder } else { blas_moss_rock };
                    builder.add_instance(0, bh, 0, [rx, by - 18, rz], xf, [tone, tone, tone.saturating_sub(6)], 0, cell_id, ScatterKind::GraniteBoulder, damp.max(if bw > 0 { 255 } else { 0 }));
                    vstats.granite_boulders_outcrops += 1;
                    vstats.effective_triangles += bh.smooth_tri_count;
                }
            }
        }

        // 5. Dense Graded Smooth-Normal River Cobbles & Gravel Bars (`stone_01`)
        if near_core && (pebble_score >= 16 || wet_bank || cell.water_q8 > 0) {
            let cob_n = if cell.water_q8 >= 16 || pebble_score >= 64 { 14usize } else { 6usize };
            for _ in 0..cob_n {
                if vstats.river_cobbles >= 310 {
                    break;
                }
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    let yaw = ((next_u32(&mut rng) & 1023) as f64) * (std::f64::consts::TAU / 1024.0);
                    let pitch = (((next_u32(&mut rng) & 63) as f64) - 32.0) * 0.012;
                    let roll = (((next_u32(&mut rng) & 63) as f64) - 32.0) * 0.012;
                    let sc = 220 + ((next_u32(&mut rng) % 520) as i32);
                    let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, pitch, roll, 0.0, 0.0, sc);
                    let base_t = 196 + ((next_u32(&mut rng) & 47) as u8);
                    let tint = match next_u32(&mut rng) & 3 {
                        0 => [base_t, base_t.saturating_sub(6), base_t.saturating_sub(14)],
                        1 => [base_t.saturating_sub(12), base_t.saturating_sub(6), base_t],
                        _ => [base_t, base_t, base_t.saturating_sub(4)],
                    };
                    builder.add_instance(0, blas_cobble, 0, [rx, by - 4, rz], xf, tint, 0, cell_id, ScatterKind::RiverCobble, damp.max(if bw > 0 { 255 } else { 0 }));
                    vstats.river_cobbles += 1;
                    vstats.effective_triangles += blas_cobble.smooth_tri_count;
                }
            }
        }

        // 6. Mossy Deadfall Logs, Exposed Roots & Conifer Duff Needles under trees/wet banks
        let duff_driver = cell.conifer_duff.max(cell.wrack_load).max(if wet_bank { litter_score } else { litter_score / 2 });
        if near_core && cell.water_q8 <= 14 && (cell.exposed_roots >= 28 || cell.moss >= 20 || duff_driver >= 24) {
            for _ in 0..2usize {
                if vstats.deadfall_logs_roots >= 56 {
                    break;
                }
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    if bw <= 14 {
                        let yaw = ((next_u32(&mut rng) & 1023) as f64) * (std::f64::consts::TAU / 1024.0);
                        let sc = 900 + ((next_u32(&mut rng) % 520) as i32);
                        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
                        let bh = if (vstats.deadfall_logs_roots & 1) == 0 { blas_deadfall_log } else { blas_root_moss };
                        builder.add_instance(0, bh, 0, [rx, by - 4, rz], xf, [224, 232, 214], 0, cell_id, ScatterKind::ExposedRootWrack, damp);
                        vstats.deadfall_logs_roots += 1;
                        vstats.effective_triangles += bh.smooth_tri_count + bh.tri_count;
                    }
                }
            }
            if duff_driver >= 24 && vstats.duff_clusters < 40 {
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    if bw <= 10 {
                        let yaw = ((next_u32(&mut rng) & 1023) as f64) * (std::f64::consts::TAU / 1024.0);
                        let sc = 760 + ((next_u32(&mut rng) % 400) as i32);
                        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
                        builder.add_instance(0, blas_duff, 0, [rx, by - 4, rz], xf, [218, 206, 194], 0, cell_id, ScatterKind::DuffNeedles, damp);
                        vstats.duff_clusters += 1;
                        vstats.effective_triangles += blas_duff.smooth_tri_count + blas_duff.tri_count;
                    }
                }
            }
        }
    }

    // ========================================================================
    // Bank 1 Population: Museum-Grade Northlight Study & Stone Terrace!
    // ========================================================================
    let study_stats = build_museum_study_terrace_bank1(&mut builder, blas_moss_rock, seed ^ 0x570D)?;

    let wbvh2_words = builder.finalize()?;
    let wbvh2_audit = validate_wbvh2(&wbvh2_words)?;
    Ok(NorthlightV7Bundle {
        wbvh2_words,
        wbvh2_audit,
        valley_stats: vstats,
        study_stats,
        external_scan_receipts: scans.map(V7ExternalScans::receipts).unwrap_or_default(),
    })
}

/// Build the checked JSON provenance receipt `cartridges/std/materials/northlight_v7_assets.json`
/// recording exact SHA-256 digests for `.wbvh2`, `.wpbr1`, all 6 Poly Haven 3D scans, and all 8 PBR sets!
pub fn build_northlight_v7_manifest_json(
    bundle: &NorthlightV7Bundle,
    wpbr1_audit: &Wpbr1Audit,
    pbr_surfaces: &[MeasuredPbrSurfaceV7],
    live_valley_tick: usize,
) -> Value {
    json!({
        "schema": "wrela.northlight.v7.assets.v1",
        "license": "CC0-1.0",
        "liveValleyTick": live_valley_tick,
        "wbvh2": {
            "path": ".wrela-assets/northlight_v7.wbvh2",
            "magic": "WBV2",
            "version": WBVH2_VERSION,
            "stepCap": WBVH2_STEP_CAP,
            "sha256": bundle.wbvh2_audit.sha256,
            "bytes": bundle.wbvh2_audit.total_bytes,
            "words": bundle.wbvh2_audit.total_words,
            "nodes": bundle.wbvh2_audit.node_count,
            "prims": bundle.wbvh2_audit.prim_count,
            "smoothTris": bundle.wbvh2_audit.smooth_tri_prims,
            "flatTris": bundle.wbvh2_audit.tri_prims,
            "capsules": bundle.wbvh2_audit.capsule_prims,
            "bricks": bundle.wbvh2_audit.brick_prims,
            "insts": bundle.wbvh2_audit.inst_count,
            "smoothAux": bundle.wbvh2_audit.smooth_count,
            "bank0Root": bundle.wbvh2_audit.bank0_root,
            "bank1Root": bundle.wbvh2_audit.bank1_root,
            "valleyStats": bundle.valley_stats,
            "studyStats": bundle.study_stats,
        },
        "wpbr1": {
            "path": ".wrela-assets/northlight_v7.wpbr1",
            "magic": "WPB1",
            "version": WPBR1_VERSION,
            "sha256": wpbr1_audit.sha256,
            "bytes": wpbr1_audit.total_bytes,
            "slotCount": wpbr1_audit.slot_count,
            "tileSide": wpbr1_audit.tex_dim,
            "planesPerSlot": wpbr1_audit.planes_per_slot,
            "surfaces": pbr_surfaces.iter().enumerate().map(|(i, s)| json!({
                "slot": i,
                "slotName": s.slot_name,
                "asset": s.asset,
                "license": s.license,
                "sourceUrl": s.source_url,
                "meanRgb": s.mean_rgb,
                "meanRoughness": s.mean_roughness,
                "meanAo": s.mean_ao,
                "diffuseSha256": s.diffuse_sha256,
                "normalSha256": s.normal_sha256,
                "roughSha256": s.rough_sha256,
                "aoSha256": s.ao_sha256,
                "dispSha256": s.disp_sha256,
            })).collect::<Vec<_>>(),
        },
        "externalScans": bundle.external_scan_receipts,
    })
}

/// Offline full `64×64` synthetic valley cells matching Northlight's `browser_walk.Wrela` chart
/// so zero-network CI tests can build & verify the full `0–150 m` `WBVH2` pipeline deterministically!
pub fn sample_offline_full_valley_cells() -> Vec<ValleyCellMicroSample> {
    let mut out = Vec::with_capacity(64 * 64);
    for v in 0..64usize {
        for u in 0..64usize {
            let x = (u as i32) * 1024 - 28109;
            let z = 61952 - (v as i32) * 1024;
            let river_cx = ((z as f64) * 0.00018).sin() * 900.0;
            let dist_r = (f64::from(x) - river_cx).abs();
            let water_q8 = if dist_r < 850.0 {
                ((850.0 - dist_r) * 0.09).round() as i32
            } else {
                0
            };
            let hill_y = ((dist_r - 700.0).max(0.0) * 0.16 + ((z.max(0) as f64) * 0.025)) as i32;
            let surface_height_q8 = -350 + hill_y;
            let wet_bank = water_q8 > 0 || dist_r < 1700.0;
            let pebble = if water_q8 > 16 { 196 } else if wet_bank { 128 } else { 32 };
            let litter = if water_q8 == 0 && wet_bank { 104 } else if water_q8 == 0 { 64 } else { 8 };
            let shore_grade = pebble | (36 << 8) | (litter << 16) | (if wet_bank { 1 << 24 } else { 0 });
            out.push(ValleyCellMicroSample {
                u,
                v,
                surface_height_q8,
                water_q8,
                shore_grade,
                conifer_duff: if dist_r > 1800.0 { 88 } else { 36 },
                wrack_load: if water_q8 == 0 && wet_bank { 96 } else { 0 },
                exposed_roots: if water_q8 == 0 && dist_r < 2600.0 { 120 } else { 24 },
                soil: if water_q8 > 0 { 112 } else { 176 },
                bank_damp: if water_q8 > 0 { 255 } else if wet_bank { 164 } else { 64 },
                grass: if water_q8 == 0 { 76 } else { 0 },
                fern: if water_q8 == 0 && dist_r < 4200.0 { 52 } else { 16 },
                sedge: if wet_bank { 80 } else { 16 },
                moss: if wet_bank { 68 } else { 28 },
                alder: if water_q8 == 0 && dist_r < 2800.0 { 120 } else { 24 },
                fir: if water_q8 == 0 && dist_r >= 1600.0 { 136 } else { 32 },
                wind_x: 34,
                wind_z: -22,
                reed_bend: (128 + 24) | ((128 - 16) << 8),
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

    #[test]
    fn wbvh2_smooth_triangle_barycentric_normals_and_uvs_and_wpbr1_bilerp_exact() {
        let mut b = Wbvh2Builder::new();
        let mut sphere_prims = Vec::new();
        push_smooth_sphere(&mut sphere_prims, [0, 0, 200], 60.0, 10, 20, V7MaterialId::StudyBrass, 0, [216, 176, 94], 36);
        let blas_s = b.add_blas(sphere_prims, 4).expect("sphere BLAS");
        let id = Pga16TransformQ12::from_pga16_angles_and_scale(0.0, 0.0, 0.0, 0.0, 0.0, 4096);
        b.add_instance(0, blas_s, 0, [0, 0, 0], id, [255, 255, 255], 0, 0, ScatterKind::GraniteBoulder, 0);
        b.add_instance(1, blas_s, 0, [200, 0, 0], id, [255, 255, 255], 0, 1, ScatterKind::GraniteBoulder, 0);
        let words = b.finalize().expect("finalize WBVH2");
        let audit = validate_wbvh2(&words).expect("valid WBVH2");
        assert_eq!(audit.smooth_tri_prims, audit.smooth_count);
        assert!(audit.smooth_tri_prims >= 200);
        assert!(audit.bank0_root >= 0 && audit.bank1_root >= 0);

        // Trace two neighboring rays inside the SAME triangle -> smooth barycentric normals MUST vary smoothly!
        let (h0, ts0, bs0) = wbvh2_trace_with_steps(&words, 0, 0, 0, 0, 0, 0, 4096, 1024);
        let (h1, _, _) = wbvh2_trace_with_steps(&words, 0, 14, 10, 0, 0, 0, 4096, 1024);
        assert!(h0[0] > 0 && h1[0] > 0 && ts0 < WBVH2_STEP_CAP && bs0 < WBVH2_STEP_CAP);
        assert_ne!(h0[4], h1[4], "smooth barycentric normals must vary across sphere surface");
        assert_eq!(wbvh2_occluded(&words, 0, 0, 0, 0, 0, 0, 4096, h0[0] + 2), 1);
        // Bank 1 isolation: origin (200,0,0) hits bank 1 and misses bank 0!
        let (hb0, _, _) = wbvh2_trace_with_steps(&words, 0, 200, 0, 0, 0, 0, 4096, 1024);
        let (hb1, _, _) = wbvh2_trace_with_steps(&words, 1, 200, 0, 0, 0, 0, 4096, 1024);
        assert_eq!(hb0[0], -1);
        assert!(hb1[0] > 0);

        // Fail-closed tamper controls on WBVH2
        let mut bad = words.clone();
        bad[0] = 0x1234_5678;
        assert!(validate_wbvh2(&bad).is_err());

        // WPBR1 exact integer 4-tap bilinear & fail-closed validation
        let (_surfs, wpbr, p_audit) = build_offline_wpbr1_atlas(64).expect("offline WPBR1");
        assert_eq!(p_audit.slot_count, 8);
        assert_eq!(p_audit.tex_dim, 64);
        let s0 = wpbr1_tex_bilerp_rgba(&wpbr, 0, 0, 1024, 1536);
        let s1 = wpbr1_tex_bilerp_rgba(&wpbr, 1, 0, 1024, 1536);
        let d0 = wpbr1_tex_bilerp_rgba(&wpbr, 0, 1, 1024, 1536);
        assert!(s0 != 0 && s1 != 0 && s0 != s1 && d0 != 0);
        assert_eq!(wpbr1_tex_bilerp_rgba(&wpbr, 99, 0, 0, 0), 0);
    }

    #[test]
    fn offline_northlight_v7_builds_dense_valley_and_museum_study_under_step_cap() {
        let cells = sample_offline_full_valley_cells();
        let bundle = build_northlight_v7_wbvh2(&cells, None, 0x42A1_DE52).expect("build v7");
        assert!(bundle.valley_stats.total_trees >= 150, "expected >=150 dense valley trees, got {}", bundle.valley_stats.total_trees);
        assert!(bundle.valley_stats.grass_carpets >= 250);
        assert!(bundle.study_stats.smooth_study_prims >= 1500);
        assert!(bundle.wbvh2_audit.smooth_tri_prims >= 3000);
        let (h_desk, ts_d, bs_d) = wbvh2_trace_with_steps(&bundle.wbvh2_words, 1, 0, 305, -140, 1024, -400, 3946, 2048);
        assert!(h_desk[0] >= 0 && ts_d < WBVH2_STEP_CAP && bs_d < WBVH2_STEP_CAP);
    }
}
