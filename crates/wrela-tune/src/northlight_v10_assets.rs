//! Phase 42 M12 (`northlight_v10.{wbvh2,wpbr1}` — Real Visual Bugfix Pass):
//!
//! Exports `/Users/ryanwible/projects/wrela-next-next/.wrela-assets/northlight_v10.{wbvh2,wpbr1}`
//! (leaving `northlight_v8*`, `northlight_v8b*`, and `northlight_v9*` 100% untouched!):
//! 1. **ZERO Rectangular Cutbank Dirt Cubes**: Removes `ErodedBankSoil` (`mat=24`) block meshes
//!    entirely (`cutbanks = 0`), replacing every riverbank accent with organic moss-draped
//!    boulders, twisted root tangles, and dense arching sword-fern rosettes.
//! 2. **Lush, Full, Deeply Layered PNW Conifer Crowns & Clear River Bend**:
//!    - 3 organic old-growth conifer archetypes (`SpruceA`, `SpruceB`, `DouglasFir`) with thick
//!      flared 6-buttress mossy S-curved trunks, 44–52 asymmetrical weeping-then-upturned catenary
//!      boughs, diverging secondary woody sub-branches, and dense overlapping 3D feathery needle
//!      fans + hanging curtain sprays (~1,600–2,000 overlapping shoots per conifer BLAS — full
//!      dark-emerald evergreen crown volume, ZERO bare wire sticks or sparse confetti!).
//!    - Wide river-bend tree exclusion corridor so ZERO trunks stand dead-center in the water
//!      channel on `waterline` or `terrace`, while preserving `river_sun_occ = 0` direct sun!
//! 3. **Lush, Varied Olympic Rainforest Undergrowth (Killing Bare Tan Slopes, Flat Lawn &
//!    Identical Umbrella Shrubs)**:
//!    - Replaces bare-stemmed V-umbrella shrubs with 4 distinct ground-hugging rainforest BLASes:
//!      asymmetric waxy **salal cushion mounds**, multi-height **huckleberry/vine-maple clumps**,
//!      full-scale `1.1–1.5 m` **22-frond PNW sword-fern rosettes**, and **mossy deadfall limbs**
//!      blanketing the far-left `desk` slope, riverbanks, and bare tan hillsides!
//!    - Cool dark wet PNW basalt/slate river cobble bars (zero warm terracotta crumbs!) clustered
//!      tightly around prominent multi-scale mossy emergent river boulders.
//! 4. **Refined `desk` Study Props (Bank 1)**:
//!    - 3 authentic hardcover leather/cloth-bound stacked field books with overhanging beveled
//!      covers, rounded spines, and warm cream/parchment recessed page blocks (zero white bricks!).
//!    - Sleek flush-beveled dark aged antique bronze desk corner inlays (zero chunky yellow cubes!).
//! 5. **Authentic Dark Matte Wet Charcoal Split-Slate `WPBR1` (`northlight_v10.wpbr1`)**:
//!    - Completely removes crazy-paving Voronoi black lightning-bolt cracks from Slot 0,
//!      synthesizing pure continuous dark wet charcoal metamorphic split-slate with subtle cleft
//!      grain and mineral bedding, plus cool dark wet basalt calibration on Slot 2 (`RiverCobble`).

use std::path::Path;

use crate::micro_geo_exporter::{
    generate_cc0_single_cobble_mesh, normalize_q9_int, Pga16TransformQ12, ScatterKind,
    ValleyCellMicroSample, MAT_FLAG_DOUBLE_SIDED, MAT_FLAG_MOSS_CAPABLE, MAT_FLAG_POROUS_WETTABLE,
    MAT_FLAG_TRANSLUCENT_SSS, MAT_FLAG_WIND_SWAYABLE,
};
use crate::northlight_v7_assets::{
    build_offline_wpbr1_atlas, build_wpbr1_atlas, load_polyhaven_wpbr1_atlas,
    mesh_to_smooth_wbvh2_prims_v8, validate_wbvh2, validate_wpbr1, BlasHandle2, V7ExternalScans,
    Wbvh2Builder, Wbvh2Prim, Wpbr1Audit, PRIM_TRI_SMOOTH,
};
use crate::northlight_v8_assets::{
    build_pnw_olive_sedge_carpet_blas, build_river_logjam_blas, build_storm_snapped_snag_blas,
    build_windfall_sapling_blas, calibrate_v8_pbr_surfaces, clears_v8b_cameras_xz,
    inside_northlight_exclusion, inside_v8b_sunlit_river_corridor, push_terrain_conformed_duff_patch,
    push_v8_armillary_ring, push_v8_beveled_box, push_v8_curved_tube, push_v8_smooth_sphere,
    push_v8_solid_lathe, recompute_surface_means, vnoise_periodic_f64, NorthlightV8Bundle,
    V8EcologicalHistoryStats, V8MaterialId, V8StudyStats, ValleySampler64,
};
use crate::photogrammetry_ingest::{generate_cc0_boulder_mesh, MeasuredPbrSurfaceV7};

#[inline]
fn next_u32(state: &mut u32) -> u32 {
    let mut x = if *state == 0 { 0x9E37_79B9 } else { *state };
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

// ============================================================================
// 1. `northlight_v10.wpbr1` Physical PBR Calibration (Pure Dark Wet Charcoal
//    Split-Slate — ZERO Voronoi Lightning Cracks! + Cool Wet Basalt Cobbles!)
// ============================================================================

/// Apply `v10` PBR surface calibration on top of `v8`:
/// - **Slot 0 (`split_slate`)**: Replaces crazy-paving Voronoi black cracks & pale marble tone
///   with **pure continuous dark matte wet charcoal metamorphic split-slate** (subtle horizontal
///   cleft bedding, fine micro-mica grain, damp satin-matte roughness `108..162`, high uniform AO
///   `212..248`, ZERO jagged black cracks!).
/// - **Slot 2 (`river_small_rocks`)**: Calibrates cool dark wet Pacific Northwest river basalt /
///   greywacke (eliminating warm orange-brown terracotta cast on river stones!).
pub fn calibrate_v10_pbr_surfaces(surfaces: &mut [MeasuredPbrSurfaceV7]) {
    calibrate_v8_pbr_surfaces(surfaces);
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

/// Load all 8 REAL `512×512` Poly Haven CC0-1.0 PBR sets, apply `v10` calibration (pure dark wet
/// charcoal split-slate + cool wet river basalt + directional smoked oak), and pack into `WPBR1`!
pub fn load_calibrated_v10_wpbr1_atlas(
    cache_dir: &Path,
    tex_dim: usize,
) -> Result<(Vec<MeasuredPbrSurfaceV7>, Vec<u32>, Wpbr1Audit), String> {
    let (mut surfaces, _, _) = load_polyhaven_wpbr1_atlas(cache_dir, tex_dim)?;
    calibrate_v10_pbr_surfaces(&mut surfaces);
    let (words, audit) = build_wpbr1_atlas(&surfaces)?;
    let _ = validate_wpbr1(&words)?;
    Ok((surfaces, words, audit))
}

/// Deterministic offline fallback calibrated `v10` `WPBR1` atlas for zero-network CI tests.
pub fn build_offline_calibrated_v10_wpbr1_atlas(
    tex_dim: usize,
) -> Result<(Vec<MeasuredPbrSurfaceV7>, Vec<u32>, Wpbr1Audit), String> {
    let (mut surfaces, _, _) = build_offline_wpbr1_atlas(tex_dim)?;
    calibrate_v10_pbr_surfaces(&mut surfaces);
    let (words, audit) = build_wpbr1_atlas(&surfaces)?;
    let _ = validate_wpbr1(&words)?;
    Ok((surfaces, words, audit))
}

// ============================================================================
// 2. Lush, Full, Deeply Layered PNW Conifers & Alders (ZERO Wire Sticks!)
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub(crate) struct ConiferStyleV10 {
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
fn trunk_center_v10(style: &ConiferStyleV10, f: f64) -> [f64; 3] {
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
    mat_id: V8MaterialId,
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
pub(crate) fn build_v10_lush_conifer_blas(style: ConiferStyleV10, seed: u32) -> (Vec<Wbvh2Prim>, usize) {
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
            let mat = if is_collar { V8MaterialId::RiparianMoss } else { V8MaterialId::SpruceBark };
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
        prims.push(Wbvh2Prim::capsule_raw(p0, p1, r0, r0 * 2 / 3, V8MaterialId::ExposedRootWrack as u16, bark_flags, (rk * 19) as i32, 0, [52, 50, 34], 232));
        prims.push(Wbvh2Prim::capsule_raw(p1, p2, r0 * 2 / 3, 8, V8MaterialId::ExposedRootWrack as u16, bark_flags, (rk * 23 + 5) as i32, 0, [48, 44, 32], 234));
    }

    // 3. 4 Lower Self-Pruned Gnarled Dead Stubs
    for si in 0..4usize {
        let f = 0.07 + (si as f64) * ((style.start_frac - 0.06).max(0.04) / 4.0);
        let tc = trunk_center_v10(&style, f);
        let az = phase_b + (si as f64) * 2.399_963 + 0.5;
        let len = 110.0 + f64::from(next_u32(&mut rng) & 127) * 1.2;
        let p0 = [tc[0] as i32, tc[1] as i32, tc[2] as i32];
        let p1 = [(tc[0] + az.cos() * len) as i32, (tc[1] - 46.0 - f64::from(next_u32(&mut rng) & 31)) as i32, (tc[2] + az.sin() * len) as i32];
        prims.push(Wbvh2Prim::capsule_raw(p0, p1, 11, 4, V8MaterialId::StandingSnagBark as u16, bark_flags, (si * 31) as i32, 0, [70, 62, 54], 236));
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
        prims.push(Wbvh2Prim::capsule_raw([bp0[0] as i32, bp0[1] as i32, bp0[2] as i32], [bp1[0] as i32, bp1[1] as i32, bp1[2] as i32], br0, br1, V8MaterialId::SpruceBark as u16, bark_flags, (bi * 17) as i32, 0, bark_rgb, 232));
        prims.push(Wbvh2Prim::capsule_raw([bp1[0] as i32, bp1[1] as i32, bp1[2] as i32], [bp2[0] as i32, bp2[1] as i32, bp2[2] as i32], br1, br2, V8MaterialId::SpruceBark as u16, bark_flags, (bi * 17 + 1) as i32, 0, bark_rgb, 232));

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
                push_lush_conifer_spray(&mut prims, bpos, s_dir, lateral_len, lateral_hw, roll, base_col, 146, V8MaterialId::SpruceNeedle);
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
                    push_lush_conifer_spray(&mut prims, sub_o, sub_dir, lateral_len * 0.78, lateral_hw * 0.82, roll + side * 0.48, hi_col, 142, V8MaterialId::SpruceNeedle);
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
                push_lush_conifer_spray(&mut prims, [bpos[0], bpos[1] - 4.0, bpos[2]], drape_dir, drape_len, drape_hw, 0.52 + (ci as f64) * 0.4, shad_col, 154, V8MaterialId::SpruceNeedle);
                shoots += 1;
            }
        }

        // Terminal sunlit feathery bough-tip fan (2 crossed sprays)
        let (tip_p, tip_t) = eval_bough(0.96);
        let tip_len = (128.0 * (1.0 - 0.24 * u)).clamp(66.0, 145.0);
        let tip_col = [26 + ((u * 12.0) as u8), 54 + ((u * 16.0) as u8), 26 + ((u * 8.0) as u8)];
        push_lush_conifer_spray(&mut prims, tip_p, [tip_t[0], tip_t[1] + 22.0, tip_t[2]], tip_len, (tip_len * 0.26).clamp(20.0, 38.0), 0.18, tip_col, 140, V8MaterialId::SpruceNeedle);
        push_lush_conifer_spray(&mut prims, tip_p, [tip_t[0], tip_t[1] - 18.0, tip_t[2]], tip_len * 0.88, (tip_len * 0.24).clamp(18.0, 34.0), -0.68, tip_col, 144, V8MaterialId::SpruceNeedle);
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
        push_lush_conifer_spray(&mut prims, orig, dir, len, (len * 0.26).clamp(16.0, 32.0), f * 0.8, [26, 56, 26], 140, V8MaterialId::SpruceNeedle);
        shoots += 1;
    }

    (prims, shoots)
}

/// Build a **Lush Multi-Stem Leaning Riparian Alder BLAS** (`V8MaterialId::AlderBark` + `AlderLeaf`):
/// Dense layered olive-sage canopy clusters (full volume, ZERO bare twig sticks!).
pub(crate) fn build_v10_lush_alder_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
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
        prims.push(Wbvh2Prim::capsule_raw(p0, p1, r_base, r_base * 3 / 4, V8MaterialId::AlderBark as u16, bark_flags, (si * 19 + 7) as i32, 0, [70, 64, 56], 224));
        prims.push(Wbvh2Prim::capsule_raw(p1, p2, r_base * 3 / 4, r_base / 2, V8MaterialId::AlderBark as u16, bark_flags, (si * 23 + 13) as i32, 0, [74, 68, 60], 222));
        for bi in 0..5usize {
            let az = (si as f64) * 2.0 + (bi as f64) * 1.26 + 0.25;
            let reach = 270.0 + f64::from(next_u32(&mut rng) & 127) * 2.4;
            let mid = [p2[0] + (az.cos() * reach * 0.55) as i32, p2[1] + 175 + ((next_u32(&mut rng) & 63) as i32), p2[2] + (az.sin() * reach * 0.55) as i32];
            let end = [p2[0] + (az.cos() * reach) as i32, p2[1] + 210 + ((next_u32(&mut rng) & 127) as i32) * 2 - 48, p2[2] + (az.sin() * reach) as i32];
            prims.push(Wbvh2Prim::capsule_raw(p2, mid, 14, 8, V8MaterialId::AlderBark as u16, bark_flags, (si * 41 + bi * 7) as i32, 0, [68, 62, 52], 224));
            prims.push(Wbvh2Prim::capsule_raw(mid, end, 8, 3, V8MaterialId::AlderBark as u16, bark_flags, (si * 41 + bi * 7 + 1) as i32, 0, [66, 60, 50], 226));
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
        push_lush_conifer_spray(&mut prims, orig, [az.cos(), pitch, az.sin()], len, hw, roll, col, 132, V8MaterialId::AlderLeaf);
        leaves += 1;
    }
    (prims, leaves)
}

// ============================================================================
// 3. Four Distinct Ground-Hugging Olympic Rainforest Undergrowth BLASes
//    (ZERO Identical Bare-Stemmed Umbrella Shrubs! ZERO Cutbank Dirt Cubes!)
// ============================================================================

/// Undergrowth 1: **Low Ground-Hugging Waxy Evergreen Salal Cushion Mound** (`y = -12..+175 Q8`).
/// Dense foliage all the way to the soil — completely eliminates bare-stemmed V-umbrella look!
fn build_v10_salal_cushion_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(420);
    let mut rng = seed ^ 0x5A1A_C010;
    let golden = 2.399_963_229_728_653f64;
    let mut leaves = 0usize;

    // 195 asymmetrical layered low-to-mid overlapping waxy salal leaf fans hugging the earth!
    for li in 0..195usize {
        let u = (li as f64) / 195.0;
        let az = (li as f64) * golden + f64::from(next_u32(&mut rng) & 31) * 0.02;
        let asym = 0.78 + 0.34 * (az * 2.0 + f64::from(seed & 15)).sin();
        let rad = (12.0 + 230.0 * u.sqrt()) * asym;
        let dome_h = (155.0 * (1.0 - 0.72 * u) + f64::from(next_u32(&mut rng) & 31) * 1.4).max(14.0);
        let orig = [az.cos() * rad, (dome_h * 0.55 - 8.0).max(-6.0), az.sin() * rad];
        let out_pitch = (0.38 - 0.58 * u) + (f64::from(next_u32(&mut rng) & 15) - 7.0) * 0.03;
        let dir = [az.cos() * (0.75 + 0.25 * u), out_pitch, az.sin() * (0.75 + 0.25 * u)];
        let len = (72.0 + f64::from(next_u32(&mut rng) & 31) * 1.6) * (0.85 + 0.30 * (1.0 - u));
        let hw = (len * 0.48).clamp(24.0, 48.0);
        let roll = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.025;
        let v = ((next_u32(&mut rng) & 15) as i32) - 8;
        let sun = ((1.0 - u) * 12.0) as i32;
        let col = if (next_u32(&mut rng) % 11) == 0 {
            [(62 + v).clamp(40, 86) as u8, (54 + (v >> 1)).clamp(34, 72) as u8, (24 + (v >> 2)).clamp(14, 38) as u8]
        } else {
            [(22 + (v >> 1) + (sun >> 1)).clamp(14, 44) as u8, (48 + v + sun).clamp(28, 76) as u8, (20 + (v >> 2)).clamp(12, 38) as u8]
        };
        push_lush_conifer_spray(&mut prims, orig, dir, len, hw, roll, col, 118, V8MaterialId::UnderstoryShrubLeaf);
        leaves += 1;
    }
    (prims, leaves)
}

/// Undergrowth 2: **Irregular Multi-Height Pacific Huckleberry & Vine-Maple Clump** (`y = -12..+290 Q8`).
/// Multi-tiered natural irregular foliage clumps from ankle to chest height (never uniform umbrellas!).
fn build_v10_huckleberry_clump_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(460);
    let mut rng = seed ^ 0xB0CC_1023;
    let stem_flags = MAT_FLAG_POROUS_WETTABLE;
    let mut centers: Vec<[f64; 3]> = Vec::new();

    // 5 irregular asymmetric woody stems of varied heights (low sprawling + taller leaning canes)
    for si in 0..5usize {
        let az = (si as f64) * 1.38 + f64::from(next_u32(&mut rng) & 63) * 0.015;
        let reach = 140.0 + f64::from(next_u32(&mut rng) & 127) * 1.9;
        let h = 95 + ((si as i32 % 3) * 65) + ((next_u32(&mut rng) & 63) as i32);
        let mid = [(az.cos() * reach * 0.52) as i32, h * 3 / 4, (az.sin() * reach * 0.52) as i32];
        let tip = [(az.cos() * reach) as i32, h - 12, (az.sin() * reach) as i32];
        prims.push(Wbvh2Prim::capsule_raw([0, -14, 0], mid, 7, 4, V8MaterialId::AlderBark as u16, stem_flags, (si * 13) as i32, 0, [52, 44, 34], 224));
        prims.push(Wbvh2Prim::capsule_raw(mid, tip, 4, 2, V8MaterialId::AlderBark as u16, stem_flags, (si * 17 + 3) as i32, 0, [48, 40, 30], 224));
        // Add low basal centers TOO so foliage wraps all the way down into groundcover!
        centers.push([f64::from(mid[0]) * 0.45, f64::from(mid[1]) * 0.35, f64::from(mid[2]) * 0.45]);
        centers.push([f64::from(mid[0]), f64::from(mid[1]), f64::from(mid[2])]);
        centers.push([f64::from(tip[0]), f64::from(tip[1]), f64::from(tip[2])]);
    }

    let mut leaves = 0usize;
    for li in 0..210usize {
        let c = centers[li % centers.len()];
        let ga = (li as f64) * 2.399_963_229_728_653;
        let rad = 18.0 + f64::from(next_u32(&mut rng) & 63) * 2.1;
        let dy = f64::from(((next_u32(&mut rng) & 63) as i32) - 34) * 1.2;
        let orig = [c[0] + ga.cos() * rad, (c[1] + dy).max(8.0), c[2] + ga.sin() * rad];
        let az = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
        let pitch = (f64::from(next_u32(&mut rng) & 63) - 30.0) * 0.018;
        let len = 58.0 + f64::from(next_u32(&mut rng) & 31) * 1.5;
        let hw = (len * 0.46).clamp(20.0, 42.0);
        let roll = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.025;
        let v = ((next_u32(&mut rng) & 15) as i32) - 8;
        let col = if (next_u32(&mut rng) % 5) == 0 {
            // Subtle warm autumn vine-maple russet/ochre highlights breaking up monoculture green!
            [(84 + v).clamp(58, 114) as u8, (58 + (v >> 1)).clamp(38, 80) as u8, (24 + (v >> 2)).clamp(14, 38) as u8]
        } else {
            [(26 + (v >> 1)).clamp(16, 46) as u8, (54 + v).clamp(32, 78) as u8, (22 + (v >> 2)).clamp(14, 38) as u8]
        };
        push_lush_conifer_spray(&mut prims, orig, [az.cos(), pitch, az.sin()], len, hw, roll, col, 120, V8MaterialId::UnderstoryShrubLeaf);
        leaves += 1;
    }
    (prims, leaves)
}

/// Undergrowth 3: **True-Scale Lush 22-Frond PNW Sword Fern Rosette** (`Polystichum munitum`,
/// `1.1–1.5 m` diameter!). Gracefully arching multi-segment pinnate fronds radiating from a dark
/// mossy basal crown — unmistakably lush Pacific Northwest forest-floor texture!
fn build_v10_lush_sword_fern_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(420);
    let mut rng = seed ^ 0xFE82_0010;
    let leaf_flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;
    let golden = 2.399_963_229_728_653f64;
    let mut fronds = 0usize;

    for fi in 0..22usize {
        let inner = fi < 8;
        let az = (fi as f64) * golden + f64::from(next_u32(&mut rng) & 15) * 0.02;
        let (sa, ca) = az.sin_cos();
        let rx = -sa;
        let rz = ca;
        let len = if inner {
            165.0 + f64::from(next_u32(&mut rng) & 31) * 2.0
        } else {
            215.0 + f64::from(next_u32(&mut rng) & 63) * 1.8
        };
        let peak_y = if inner { len * 0.72 } else { len * 0.44 };
        let tip_y = if inner { len * 0.46 } else { len * 0.08 };
        let max_hw = (len * 0.165).clamp(24.0, 42.0);
        let twist = (f64::from(next_u32(&mut rng) & 31) - 16.0) * 0.015;
        let v = ((next_u32(&mut rng) & 15) as i32) - 8;

        // 5 gracefully arching frond segments (10 serrated-taper triangles per frond!)
        let segs = 5usize;
        let mut pts = [[0i32; 3]; 6];
        let mut w_l = [[0i32; 3]; 6];
        let mut w_r = [[0i32; 3]; 6];
        for s in 0..=segs {
            let t = (s as f64) / (segs as f64);
            let r = len * t;
            // Natural parabolic upward-then-drooping sword-fern arch!
            let y = -8.0 + 4.0 * peak_y * t * (1.0 - t) + tip_y * t * t;
            // Pinna envelope: narrow at petiole, wide mid-frond, razor tip!
            let env = (t * std::f64::consts::PI).sin().powf(0.65) * (1.0 - 0.25 * t);
            let hw = max_hw * env;
            let side_bend = twist * len * t * t;
            let cx = ca * r + rx * side_bend;
            let cz = sa * r + rz * side_bend;
            pts[s] = [cx.round() as i32, y.round() as i32, cz.round() as i32];
            w_l[s] = [(cx - rx * hw).round() as i32, (y + hw * 0.22).round() as i32, (cz - rz * hw).round() as i32];
            w_r[s] = [(cx + rx * hw).round() as i32, (y + hw * 0.22).round() as i32, (cz + rz * hw).round() as i32];
        }
        for s in 0..segs {
            let sun = (s as i32) * 3;
            let col = [
                (26 + (v >> 1) + (sun >> 1)).clamp(16, 52) as u8,
                (58 + v + sun).clamp(36, 92) as u8,
                (22 + (v >> 2)).clamp(12, 42) as u8,
            ];
            if s == 0 {
                if let Some(t1) = Wbvh2Prim::flat_triangle_raw(pts[0], w_l[1], pts[1], V8MaterialId::SwordFern as u16, leaf_flags, col, 126, None) { prims.push(t1); }
                if let Some(t2) = Wbvh2Prim::flat_triangle_raw(pts[0], pts[1], w_r[1], V8MaterialId::SwordFern as u16, leaf_flags, col, 132, None) { prims.push(t2); }
            } else if s == segs - 1 {
                if let Some(t1) = Wbvh2Prim::flat_triangle_raw(w_l[s], pts[s + 1], pts[s], V8MaterialId::SwordFern as u16, leaf_flags, col, 124, None) { prims.push(t1); }
                if let Some(t2) = Wbvh2Prim::flat_triangle_raw(pts[s], pts[s + 1], w_r[s], V8MaterialId::SwordFern as u16, leaf_flags, col, 130, None) { prims.push(t2); }
            } else {
                if let Some(t1) = Wbvh2Prim::flat_triangle_raw(w_l[s], w_l[s + 1], pts[s + 1], V8MaterialId::SwordFern as u16, leaf_flags, col, 124, None) { prims.push(t1); }
                if let Some(t2) = Wbvh2Prim::flat_triangle_raw(w_l[s], pts[s + 1], pts[s], V8MaterialId::SwordFern as u16, leaf_flags, col, 128, None) { prims.push(t2); }
                if let Some(t3) = Wbvh2Prim::flat_triangle_raw(pts[s], pts[s + 1], w_r[s + 1], V8MaterialId::SwordFern as u16, leaf_flags, col, 128, None) { prims.push(t3); }
                if let Some(t4) = Wbvh2Prim::flat_triangle_raw(pts[s], w_r[s + 1], w_r[s], V8MaterialId::SwordFern as u16, leaf_flags, col, 132, None) { prims.push(t4); }
            }
        }
        fronds += 1;
    }
    (prims, fronds)
}

/// Undergrowth 4: **Low Moss-Draped Deadfall Branch & Root Tangle** (breaks up smooth bare hillsides
/// and replaces ugly rectangular cutbanks with authentic organic forest-floor debris!).
pub(crate) fn build_v10_mossy_deadfall_blas(seed: u32) -> Vec<Wbvh2Prim> {
    let mut prims = Vec::with_capacity(96);
    let mut rng = seed ^ 0xDEAD_FA10;
    let flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    // Main crooked mossy rotting branch lying snugly along ground (`x in -240..+240`)
    prims.push(Wbvh2Prim::capsule_raw([-230, 8, -28], [-60, 22, 18], 26, 22, V8MaterialId::NurseLogWood as u16, flags, 11, 0, [58, 46, 34], 234));
    prims.push(Wbvh2Prim::capsule_raw([-60, 22, 18], [115, 16, -12], 22, 16, V8MaterialId::RiparianMoss as u16, flags, 17, 0, [42, 62, 28], 228));
    prims.push(Wbvh2Prim::capsule_raw([115, 16, -12], [245, 4, 24], 16, 7, V8MaterialId::NurseLogWood as u16, flags, 23, 0, [56, 44, 34], 236));
    // 5 gnarled side twigs & mossy root spurs
    for k in 0..5usize {
        let bx = -160 + (k as i32) * 82;
        let side = if (k & 1) == 0 { 1.0 } else { -1.0 };
        let len = 85.0 + f64::from(next_u32(&mut rng) & 63) * 1.4;
        let end = [bx + ((next_u32(&mut rng) & 63) as i32) - 32, 6 + ((next_u32(&mut rng) & 31) as i32), (side * len) as i32];
        prims.push(Wbvh2Prim::capsule_raw([bx, 18, 0], end, 11, 4, V8MaterialId::ExposedRootWrack as u16, flags, (k * 19 + 3) as i32, 0, [54, 46, 34], 234));
    }
    // 3 low velvety moss cushions tucked along the log top
    for &(mx, mz, r) in &[(-110, 12, 34.0), (24, 6, 38.0), (132, -8, 28.0)] {
        push_v8_smooth_sphere(&mut prims, [mx, 22, mz], r, 6, 10, V8MaterialId::RiparianMoss, flags, [40, 62, 28], 226);
    }
    prims
}

/// Clean organic mossy nurse log (`v10` — uses `RiparianMoss` + `NurseLogWood` + `ExposedRootWrack`,
/// ZERO `ErodedBankSoil` dirt blocks!).
pub(crate) fn build_v10_natural_nurse_log_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(520);
    let mut rng = seed ^ 0x6085_0010;
    let wood_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    let sap_flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;

    let rings = 12usize;
    let segs = 12usize;
    let mut grid: Vec<Vec<([i32; 3], [i32; 3], [i32; 2])>> = Vec::with_capacity(rings + 1);
    for ri in 0..=rings {
        let f = (ri as f64) / (rings as f64);
        let x = -430.0 + f * 860.0;
        let cz = (f * 3.14).sin() * 24.0;
        let cy = 32.0 - 16.0 * (2.0 * f - 1.0).powi(2);
        let rad_base = (52.0 * (1.0 - 0.36 * f)).max(24.0);
        let mut ring = Vec::with_capacity(segs + 1);
        for si in 0..=segs {
            let a = (si as f64) * std::f64::consts::TAU / (segs as f64);
            let bump = 1.0 + 0.08 * (3.0 * a + f * 5.0).sin();
            let ry = rad_base * bump * 0.84;
            let rz = rad_base * bump;
            let p = [x.round() as i32, (cy + a.sin() * ry).round() as i32, (cz + a.cos() * rz).round() as i32];
            let n = normalize_q9_int(0, (a.sin() * 4096.0).round() as i64, (a.cos() * 4096.0).round() as i64);
            let uv = [(f * 4.5 * 4096.0).round() as i32, ((si as f64) / (segs as f64) * 2.0 * 4096.0).round() as i32];
            ring.push((p, n, uv));
        }
        grid.push(ring);
    }
    for ri in 0..rings {
        for si in 0..segs {
            let (p00, n00, u00) = grid[ri][si];
            let (p10, n10, u10) = grid[ri + 1][si];
            let (p01, n01, u01) = grid[ri][si + 1];
            let (p11, n11, u11) = grid[ri + 1][si + 1];
            let is_top_moss = n00[1] > 170 || n11[1] > 170;
            let mat = if is_top_moss { V8MaterialId::RiparianMoss } else { V8MaterialId::NurseLogWood };
            let col = if is_top_moss { [40, 62, 26] } else { [58, 44, 34] };
            let rgh = if is_top_moss { 226 } else { 234 };
            if let Some(t1) = Wbvh2Prim::smooth_triangle_raw(p00, p10, p11, n00, n10, n11, u00, u10, u11, mat as u16, wood_flags, col, rgh, true) { prims.push(t1); }
            if let Some(t2) = Wbvh2Prim::smooth_triangle_raw(p00, p11, p01, n00, n11, n01, u00, u11, u01, mat as u16, wood_flags, col, rgh, true) { prims.push(t2); }
        }
    }

    // Twisted mossy upturned roots (NO ErodedBankSoil block!)
    for rk in 0..9usize {
        let ang = (rk as f64) * std::f64::consts::TAU / 9.0;
        let len = 82.0 + f64::from(next_u32(&mut rng) & 63) * 1.1;
        let p0 = [-425, 36, 0];
        let p1 = [-455 - ((next_u32(&mut rng) & 31) as i32), 26 + (ang.sin() * len * 0.72) as i32, (ang.cos() * len) as i32];
        prims.push(Wbvh2Prim::capsule_raw(p0, p1, 14, 4, V8MaterialId::ExposedRootWrack as u16, wood_flags, (rk * 19) as i32, 0, [58, 48, 36], 232));
    }

    // 3 lush conifer saplings sprouting along the mossy ridge!
    let mut sapling_fronds = 0usize;
    for &(sx, sz, sh) in &[(-190i32, 10i32, 240i32), (40, 18, 310), (260, 8, 210)] {
        let base_y = 66;
        prims.push(Wbvh2Prim::capsule_raw([sx, base_y - 12, sz], [sx, base_y + sh, sz], 6, 2, V8MaterialId::SpruceBark as u16, wood_flags, sx, 0, [58, 46, 34], 228));
        for ti in 0..6usize {
            let f = (ti as f64) / 5.0;
            let yt = base_y + 42 + ((sh - 48) as f64 * f) as i32;
            let reach = (96.0 * (1.0 - 0.68 * f) + 24.0).clamp(24.0, 108.0);
            for bi in 0..5usize {
                let az = (ti as f64) * 1.3 + (bi as f64) * (std::f64::consts::TAU / 5.0);
                let (sa, ca) = az.sin_cos();
                let rx = -sa;
                let rz = ca;
                let p0 = [sx, yt, sz];
                let pt = [sx + (ca * reach) as i32, yt - 10 + (f * 20.0) as i32, sz + (sa * reach) as i32];
                let pl = [sx + (ca * reach * 0.52 - rx * reach * 0.34) as i32, yt + 10, sz + (sa * reach * 0.52 - rz * reach * 0.34) as i32];
                let pr = [sx + (ca * reach * 0.52 + rx * reach * 0.34) as i32, yt - 4, sz + (sa * reach * 0.52 + rz * reach * 0.34) as i32];
                let col = [26, (58 + ((f * 14.0) as u8)), 26];
                if let Some(t1) = Wbvh2Prim::flat_triangle_raw(p0, pl, pt, V8MaterialId::SaplingNeedle as u16, sap_flags, col, 138, None) { prims.push(t1); }
                if let Some(t2) = Wbvh2Prim::flat_triangle_raw(p0, pt, pr, V8MaterialId::SaplingNeedle as u16, sap_flags, col, 144, None) { prims.push(t2); }
                sapling_fronds += 1;
            }
        }
    }
    (prims, sapling_fronds)
}

// ============================================================================
// 4. Refined Bank 1 Study Interior (`v10` — Authentic Leather-Bound Stacked
//    Books + Sleek Aged-Bronze Corner Inlays + Dark Charcoal Split-Slate!)
// ============================================================================

pub(crate) fn build_museum_study_terrace_v10_bank1(
    builder: &mut Wbvh2Builder,
    blas_moss_rock: BlasHandle2,
    seed: u32,
) -> Result<V8StudyStats, String> {
    let mut rng = seed ^ 0x570D_0010;
    let mut prims = Vec::with_capacity(5400);

    // 1. 18 Recessed Chamfered Dark Wet Charcoal Split-Slate Flagstones (`northlight_v10.wpbr1` Slot 0!)
    let mut patio_slabs = 0usize;
    for r in 0..3usize {
        let stagger = if (r & 1) == 1 { 72 } else { 0 };
        for c in 0..6usize {
            let cx = -750 + (c as i32) * 300 + stagger - if c == 5 && stagger > 0 { 68 } else { 0 };
            let cz = 1164 + (r as i32) * 176;
            let tone = ((next_u32(&mut rng) & 15) as i32) - 8;
            let col = [(134 + tone).clamp(112, 158) as u8, (138 + tone).clamp(116, 162) as u8, (146 + tone).clamp(124, 170) as u8];
            let rough = (132 + ((next_u32(&mut rng) & 19) as i32) - 10).clamp(108, 160) as u8;
            push_v8_beveled_box(
                &mut prims, cx, -14, 2, cz, 143, 83, 4, 0.0, 0.90, 0.90,
                [(c as f64) * 0.37, (r as f64) * 0.43],
                V8MaterialId::DefaultStone, MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE, col, rough,
            );
            patio_slabs += 1;
        }
    }

    // 2. Bookmatched Smoked-Oak Study Desk (`WPBR1` Slot 1) + Sleek Dark Aged-Bronze Corner Inlays!
    let mut desk_planks = 0usize;
    for r in 0..4usize {
        let cz = 151 + (r as i32) * 62;
        let split_x = if (r & 1) == 0 { -64 } else { 78 };
        for &(x0, x1) in &[(-286, split_x - 2), (split_x + 2, 286)] {
            let cx = (x0 + x1) / 2;
            let hx = (x1 - x0) / 2;
            let tone = ((next_u32(&mut rng) & 15) as i32) - 8;
            let col = [(134 + tone).clamp(108, 164) as u8, (104 + (tone * 3 / 4)).clamp(82, 132) as u8, (76 + (tone / 2)).clamp(58, 102) as u8];
            let rough = (92 + ((next_u32(&mut rng) & 19) as i32) - 10).clamp(74, 118) as u8;
            push_v8_beveled_box(
                &mut prims, cx, 175, 191, cz, hx, 29, 2, 0.0, 2.40, 1.35,
                [(desk_planks as f64) * 0.31, (r as f64) * 0.50 + 0.04],
                V8MaterialId::StudyOakDesk, 0, col, rough,
            );
            desk_planks += 1;
        }
    }
    push_v8_beveled_box(&mut prims, 0, 166, 176, 122, 286, 5, 2, 0.0, 2.2, 1.2, [0.1, 0.2], V8MaterialId::StudyOakDesk, 0, [98, 72, 50], 104);
    push_v8_beveled_box(&mut prims, 0, 166, 176, 366, 286, 5, 2, 0.0, 2.2, 1.2, [0.3, 0.4], V8MaterialId::StudyOakDesk, 0, [98, 72, 50], 104);
    push_v8_beveled_box(&mut prims, -284, 166, 176, 244, 5, 124, 2, 0.0, 2.2, 1.2, [0.2, 0.5], V8MaterialId::StudyOakDesk, 0, [98, 72, 50], 104);
    push_v8_beveled_box(&mut prims, 284, 166, 176, 244, 5, 124, 2, 0.0, 2.2, 1.2, [0.4, 0.1], V8MaterialId::StudyOakDesk, 0, [98, 72, 50], 104);
    // Sleek flush-beveled dark antique-bronze corner inlays (replaces chunky yellow protruding blocks!)
    for &(bx, bz) in &[(-281, 125), (281, 125), (-281, 363), (281, 363)] {
        push_v8_beveled_box(&mut prims, bx, 189, 191, bz, 4, 4, 1, 0.0, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyBrass, 0, [114, 88, 50], 68);
    }

    // 3. Brushed Satin Dark Bronze Architectural Desk Legs + Brass Floor Shoes + Cross Stretcher
    for &lx in &[-238i32, 238] {
        push_v8_beveled_box(&mut prims, lx, 2, 175, 244, 10, 98, 2, 0.0, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyDarkBronze, 0, [70, 62, 54], 96);
        push_v8_beveled_box(&mut prims, lx, 0, 5, 244, 12, 100, 1, 0.0, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyBrass, 0, [146, 116, 62], 68);
    }
    push_v8_beveled_box(&mut prims, 0, 42, 52, 294, 232, 6, 2, 0.0, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyDarkBronze, 0, [66, 58, 52], 98);

    // 4. Museum-Grade Smooth Lathe-Turned Antique Brass Architect Lamp (preserved!)
    let lamp_base_stations: [(f64, f64); 8] = [
        (191.0, 38.0), (193.5, 38.0), (196.0, 35.5), (198.5, 28.0),
        (201.0, 24.0), (203.5, 16.5), (206.0, 10.5), (209.0, 7.0),
    ];
    push_v8_solid_lathe(&mut prims, -172, 178, &lamp_base_stations, 36, true, V8MaterialId::StudyBrass, 0, [198, 160, 82], 42);
    let knob_stations: [(f64, f64); 4] = [(197.0, 5.2), (201.5, 5.0), (203.5, 4.4), (204.5, 3.2)];
    push_v8_solid_lathe(&mut prims, -150, 164, &knob_stations, 20, true, V8MaterialId::StudyBrass, 0, [212, 174, 92], 36);

    let lamp_gooseneck_rings = 28usize;
    let p0 = [-172.0f64, 206.0, 178.0];
    let p1 = [-188.0, 356.0, 176.0];
    let p2 = [-142.0, 388.0, 224.0];
    let p3 = [-138.0, 342.0, 229.0];
    let mut goose_pts = Vec::with_capacity(lamp_gooseneck_rings);
    let mut goose_radii = Vec::with_capacity(lamp_gooseneck_rings);
    for i in 0..lamp_gooseneck_rings {
        let t = (i as f64) / ((lamp_gooseneck_rings - 1) as f64);
        let u = 1.0 - t;
        let b0 = u * u * u;
        let b1 = 3.0 * u * u * t;
        let b2 = 3.0 * u * t * t;
        let b3 = t * t * t;
        goose_pts.push([b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0], b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1], b0 * p0[2] + b1 * p1[2] + b2 * p2[2] + b3 * p3[2]]);
        goose_radii.push(5.2 - 1.0 * t);
    }
    push_v8_curved_tube(&mut prims, &goose_pts, &goose_radii, 16, V8MaterialId::StudyBrass, 0, [202, 164, 84], 40);

    let finial_stations: [(f64, f64); 5] = [(336.0, 13.5), (340.0, 11.5), (344.0, 9.2), (347.5, 10.2), (350.0, 6.2)];
    push_v8_solid_lathe(&mut prims, -138, 229, &finial_stations, 32, true, V8MaterialId::StudyBrass, 0, [208, 170, 88], 38);

    let lamp_shade_segs = 48usize;
    let shade_stations: [(f64, f64); 5] = [(303.0, 52.0), (312.0, 44.5), (322.0, 34.0), (331.0, 22.0), (338.0, 13.5)];
    push_v8_solid_lathe(&mut prims, -138, 229, &shade_stations, lamp_shade_segs, false, V8MaterialId::StudyLampShade, MAT_FLAG_DOUBLE_SIDED, [26, 74, 48], 42);
    let rim_stations: [(f64, f64); 3] = [(300.0, 52.8), (301.5, 53.6), (303.5, 52.0)];
    push_v8_solid_lathe(&mut prims, -138, 229, &rim_stations, lamp_shade_segs, false, V8MaterialId::StudyBrass, MAT_FLAG_DOUBLE_SIDED, [206, 168, 86], 36);
    push_v8_smooth_sphere(&mut prims, [-138, 297, 229], 12.0, 16, 32, V8MaterialId::StudyLampDiffuser, 0, [255, 232, 182], 24);

    // 5. Brass & Glass Armillary Astrolabe Globe (preserved!)
    push_v8_beveled_box(&mut prims, 128, 191, 199, 287, 56, 48, 3, 0.0, 1.8, 1.4, [0.2, 0.3], V8MaterialId::StudyOakDesk, 0, [86, 58, 38], 88);
    push_v8_beveled_box(&mut prims, 128, 199, 204, 287, 48, 40, 2, 0.0, 1.8, 1.4, [0.4, 0.1], V8MaterialId::StudyOakDesk, 0, [94, 64, 42], 82);
    let ped_stations: [(f64, f64); 6] = [(204.0, 25.0), (207.0, 23.0), (210.0, 17.5), (213.5, 11.5), (216.5, 14.0), (219.5, 10.0)];
    push_v8_solid_lathe(&mut prims, 128, 287, &ped_stations, 36, true, V8MaterialId::StudyBrass, 0, [198, 160, 82], 38);
    push_v8_smooth_sphere(&mut prims, [128, 252, 287], 33.0, 16, 32, V8MaterialId::StudyAstrolabeGlass, 0, [226, 188, 118], 26);
    push_v8_armillary_ring(&mut prims, [128, 252, 287], 39.5, 2.2, std::f64::consts::FRAC_PI_2, 0.18, 48, 12, V8MaterialId::StudyBrass, [206, 166, 84], 34);
    push_v8_armillary_ring(&mut prims, [128, 252, 287], 38.0, 2.0, 0.22, -0.14, 48, 12, V8MaterialId::StudyBrass, [196, 158, 80], 38);
    push_v8_armillary_ring(&mut prims, [128, 252, 287], 36.8, 1.8, 0.42, 0.35, 48, 12, V8MaterialId::StudyBrass, [210, 172, 88], 32);
    let spindle_pts = [[128.0, 217.0, 287.0], [128.0, 258.0, 287.0], [128.0, 297.0, 287.0]];
    push_v8_curved_tube(&mut prims, &spindle_pts, &[2.2, 2.0, 2.2], 12, V8MaterialId::StudyBrass, 0, [204, 166, 84], 36);
    push_v8_smooth_sphere(&mut prims, [128, 299, 287], 4.2, 8, 16, V8MaterialId::StudyBrass, 0, [214, 176, 92], 32);

    // 6. Open Survey Folio (warm cream beveled pages!) + Turned Brass Fountain Pen
    push_v8_beveled_box(&mut prims, -9, 191, 194, 194, 67, 46, 1, 0.0, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyLeather, 0, [74, 48, 32], 164);
    push_v8_beveled_box(&mut prims, -41, 194, 199, 194, 31, 42, 1, 0.0, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyPaperFolio, 0, [216, 204, 178], 210);
    push_v8_beveled_box(&mut prims, -41, 199, 201, 194, 29, 41, 1, 0.0, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyPaperFolio, 0, [224, 212, 188], 206);
    push_v8_beveled_box(&mut prims, 23, 194, 199, 194, 31, 42, 1, 0.0, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyPaperFolio, 0, [214, 202, 176], 210);
    push_v8_beveled_box(&mut prims, 23, 199, 201, 194, 29, 41, 1, 0.0, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyPaperFolio, 0, [222, 210, 186], 206);
    prims.push(Wbvh2Prim::capsule_raw([-9, 195, 152], [-9, 195, 236], 3, 3, V8MaterialId::StudyLeather as u16, 0, 61, 0, [64, 40, 26], 154));
    let pen_pts = [[66.0, 194.0, 168.0], [69.0, 194.0, 192.0], [72.0, 194.0, 212.0], [74.0, 193.0, 224.0]];
    push_v8_curved_tube(&mut prims, &pen_pts, &[2.8, 3.0, 2.2, 0.8], 12, V8MaterialId::StudyBrass, 0, [202, 164, 84], 38);

    // 7. THREE Authentic Hardcover Leather/Cloth-Bound Stacked Field Books (ZERO white bricks!)
    //    Each book has overhanging top/bottom leather boards, rounded spine, and recessed warm
    //    cream/parchment beveled page blocks!
    let books: [([i32; 2], i32, i32, i32, i32, f64, [u8; 3], [u8; 3]); 3] = [
        // Bottom volume: deep oxblood leather binding + warm cream recessed pages
        ([-158, 292], 191, 203, 44, 36, -0.025, [76, 30, 28], [204, 190, 162]),
        // Middle volume: deep forest-pine cloth binding + warm ivory recessed pages
        ([-156, 289], 203, 215, 42, 34, 0.045, [34, 54, 42], [210, 196, 168]),
        // Top volume: worn walnut-leather field journal + aged-brass clasp
        ([-160, 286], 215, 227, 39, 32, 0.135, [78, 48, 30], [214, 200, 172]),
    ];
    for &(pos_xz, y0, y1, hx, hz, yaw, cover_col, page_col) in &books {
        let (sy, cy) = yaw.sin_cos();
        // Bottom overhanging leather cover board
        push_v8_beveled_box(&mut prims, pos_xz[0], y0, y0 + 2, pos_xz[1], hx, hz, 1, yaw, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyLeather, 0, cover_col, 158);
        // Recessed warm-cream beveled page block (`hx-3, hz-2`)
        push_v8_beveled_box(&mut prims, pos_xz[0], y0 + 2, y1 - 2, pos_xz[1], hx - 3, hz - 2, 1, yaw, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyPaperFolio, 0, page_col, 212);
        // Top overhanging leather cover board
        let top_col = [cover_col[0].saturating_add(8), cover_col[1].saturating_add(6), cover_col[2].saturating_add(5)];
        push_v8_beveled_box(&mut prims, pos_xz[0], y1 - 2, y1, pos_xz[1], hx, hz, 1, yaw, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyLeather, 0, top_col, 152);
        // Rounded leather spine wrapping the left/back binding edge
        let sp_x = pos_xz[0] - (cy * f64::from(hx - 1)) as i32;
        let sp_z = pos_xz[1] + (sy * f64::from(hx - 1)) as i32;
        let half_span = f64::from(hz - 2);
        let s0 = [sp_x - (sy * half_span) as i32, (y0 + y1) / 2, sp_z - (cy * half_span) as i32];
        let s1 = [sp_x + (sy * half_span) as i32, (y0 + y1) / 2, sp_z + (cy * half_span) as i32];
        let sp_r = ((y1 - y0) / 2).clamp(4, 7);
        prims.push(Wbvh2Prim::capsule_raw(s0, s1, sp_r, sp_r, V8MaterialId::StudyLeather as u16, 0, y0, 0, cover_col, 150));
    }
    // Slim aged-brass journal clasp on top volume
    push_v8_beveled_box(&mut prims, -122, 217, 225, 281, 2, 5, 1, 0.135, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyBrass, 0, [156, 124, 66], 52);

    let study_prims = prims.len();
    let smooth_study_prims = prims.iter().filter(|p| (p.words[0] & 3) == PRIM_TRI_SMOOTH).count();
    let blas_study = builder.add_blas(prims, 4)?;
    let id_xf = Pga16TransformQ12::from_pga16_angles_and_scale(0.0, 0.0, 0.0, 0.0, 0.0, 4096);
    builder.add_instance(1, blas_study, 0, [0, 0, 0], id_xf, [255, 255, 255], 0, 3867, ScatterKind::GraniteBoulder, 0);

    // 8. 4 Smooth Mossy Terrace Rim Boulders
    let rim_sites: [([i32; 3], f64, i32); 4] = [
        ([-1140, -68, 1740], 0.45, 1380),
        ([1120, -248, 1760], 2.10, 1340),
        ([-960, -108, 2240], 1.25, 1260),
        ([940, -264, 2280], 3.85, 1320),
    ];
    for &(pos, yaw, sc) in &rim_sites {
        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
        builder.add_instance(1, blas_moss_rock, 0, pos, xf, [202, 208, 194], 0, 3867, ScatterKind::GraniteBoulder, 108);
    }

    Ok(V8StudyStats {
        patio_slabs,
        desk_planks,
        lamp_gooseneck_rings,
        lamp_shade_segs,
        study_prims,
        smooth_study_prims,
        terrace_boulders: rim_sites.len(),
    })
}

// ============================================================================
// 5. Complete Northlight `v10` Builder (`northlight_v10.wbvh2`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum V10TreeKind {
    SpruceA,
    SpruceB,
    DouglasFir,
    RiparianAlder,
    StandingSnag,
}

#[derive(Debug, Clone, Copy)]
struct V10SimTree {
    x: i32,
    y: i32,
    z: i32,
    kind: V10TreeKind,
    age_yr: i32,
    scale_q12: i32,
    crown_r_q8: i32,
    lean_x_q10: i32,
    lean_z_q10: i32,
    windthrown: bool,
    cell_id: u16,
    damp: u8,
}

/// Wide foreground-to-midground river-bend & golden sunbeam corridor keeping EVERY trunk off the
/// water edge in `waterline` and `terrace` (`river_sun_occ = 0`)!
#[inline]
pub(crate) fn inside_v10_river_bend_clearance(x: i32, z: i32) -> bool {
    if inside_v8b_sunlit_river_corridor(x, z) {
        return true;
    }
    // Keep the visible mid-river bend (`z in 1800..10800`, `x in -1520..+1520`) 100% free of
    // trunks standing dead-center in or on the wet water edge!
    (-1520..=1520).contains(&x) && (1800..=10800).contains(&z)
}

/// Returns true iff `(x, z)` and its `320 Q8` (`1.25 m`) root perimeter stay strictly on dry bank!
#[inline]
pub(crate) fn is_dry_bank_site(sampler: &ValleySampler64, x: i32, z: i32) -> bool {
    let (_, bw0, _) = sampler.sample(x, z);
    if bw0 > 4 {
        return false;
    }
    for &(dx, dz) in &[(320, 0), (-320, 0), (0, 320), (0, -320)] {
        let (_, bw, _) = sampler.sample(x + dx, z + dz);
        if bw > 8 {
            return false;
        }
    }
    true
}

/// Build the complete **Northlight `v10` `WBVH2`** asset (M12):
/// - **ZERO Minecraft cutbank dirt blocks (`eroded_cutbanks = 0`)**,
/// - **Lush, full, deeply layered PNW conifer crowns** (`SpruceA`, `SpruceB`, `DouglasFir`) &
///   multi-stem alders, with **ZERO trunks standing dead-center in the water edge**,
/// - **4 distinct ground-hugging rainforest undergrowth BLASes** (salal cushions, irregular
///   huckleberry clumps, full-scale 22-frond PNW sword ferns, mossy deadfall limbs) carpeting the
///   far-left `desk` slope, riverbanks, and bare tan hillsides (ZERO identical umbrella shrubs!),
/// - **Cool dark wet river cobble bars** tightly clustered around prominent mossy emergent boulders,
/// - **Refined Bank 1 Study**: 3 leather-bound stacked books + sleek aged-bronze corner inlays +
///   dark wet charcoal split-slate flagstones!
pub fn build_northlight_v10_wbvh2(
    cells: &[ValleyCellMicroSample],
    scans: Option<&V7ExternalScans>,
    seed: u32,
) -> Result<NorthlightV8Bundle, String> {
    if cells.is_empty() {
        return Err("cannot build Northlight v10 WBVH2 from empty Valley__Cell slice".into());
    }
    let mut sorted_cells: Vec<ValleyCellMicroSample> = cells.to_vec();
    sorted_cells.sort_by_key(|c| (c.v, c.u));
    let sampler = ValleySampler64::from_cells(&sorted_cells);
    let mut builder = Wbvh2Builder::new();
    let mut rng = seed ^ 0x42A1_0A00;

    // 1. High-Poly Outward-Wound Photogrammetry Rock & Cobble BLASes
    let fallback_boulder = generate_cc0_boulder_mesh(seed ^ 0xB01D, 2);
    let fallback_cobble = generate_cc0_single_cobble_mesh(seed ^ 0xC0BB);

    let boulder_prims = mesh_to_smooth_wbvh2_prims_v8(
        scans.map(|s| &s.boulder.0).unwrap_or(&fallback_boulder),
        148.0, 1.8, V8MaterialId::GraniteBoulder as u16,
        MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE, [164, 170, 176], 4,
    )?;
    let blas_boulder = builder.add_blas(boulder_prims, 4)?;

    let moss_rock_prims = mesh_to_smooth_wbvh2_prims_v8(
        scans.map(|s| &s.moss_rock.0).unwrap_or(&fallback_boulder),
        144.0, 1.8, V8MaterialId::GraniteBoulder as u16,
        MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE, [156, 176, 152], 6,
    )?;
    let blas_moss_rock = builder.add_blas(moss_rock_prims, 4)?;

    // Cool dark wet PNW basalt/slate river cobbles (ZERO warm orange-brown crumbs!)
    let cobble_prims = mesh_to_smooth_wbvh2_prims_v8(
        scans.map(|s| &s.cobble.0).unwrap_or(&fallback_cobble),
        74.0, 1.5, V8MaterialId::RiverCobble as u16,
        MAT_FLAG_POROUS_WETTABLE, [112, 118, 126], -14,
    )?;
    let blas_cobble = builder.add_blas(cobble_prims, 4)?;

    // Lush full-scale 22-frond PNW Sword Fern rosette (unmistakably prominent 1.1–1.5 m scale!)
    let (fern_p, fern_fronds) = build_v10_lush_sword_fern_blas(seed ^ 0xFE82_0010);
    let blas_fern = builder.add_blas(fern_p, 4)?;

    // 2. 3 Lush Deeply Layered Conifer Archetypes + 2 Full Multi-Stem Alder Archetypes
    let (spruce_a_p, spruce_a_shoots) = build_v10_lush_conifer_blas(
        ConiferStyleV10 {
            height_q8: 4350.0, r_base: 108.0, r_top: 12.0,
            s_curve_x: -116.0, s_curve_z: 84.0, top_lean_x: -140.0, top_lean_z: 92.0,
            start_frac: 0.11, max_reach: 900.0, num_boughs: 48, is_douglas_fir: false, prune_az: 0.65,
        },
        seed ^ 0x517C_1001,
    );
    let blas_spruce_a = builder.add_blas(spruce_a_p, 6)?;

    let (spruce_b_p, spruce_b_shoots) = build_v10_lush_conifer_blas(
        ConiferStyleV10 {
            height_q8: 3700.0, r_base: 96.0, r_top: 10.0,
            s_curve_x: 102.0, s_curve_z: -76.0, top_lean_x: 128.0, top_lean_z: -84.0,
            start_frac: 0.10, max_reach: 800.0, num_boughs: 44, is_douglas_fir: false, prune_az: 2.85,
        },
        seed ^ 0x517C_1002,
    );
    let blas_spruce_b = builder.add_blas(spruce_b_p, 6)?;

    let (fir_p, fir_shoots) = build_v10_lush_conifer_blas(
        ConiferStyleV10 {
            height_q8: 5150.0, r_base: 118.0, r_top: 13.0,
            s_curve_x: 90.0, s_curve_z: 72.0, top_lean_x: 116.0, top_lean_z: -62.0,
            start_frac: 0.20, max_reach: 960.0, num_boughs: 46, is_douglas_fir: true, prune_az: 4.55,
        },
        seed ^ 0xD006_1003,
    );
    let blas_fir = builder.add_blas(fir_p, 6)?;

    let (alder_a_p, alder_a_leaves) = build_v10_lush_alder_blas(seed ^ 0xA1DE_1001);
    let blas_alder_a = builder.add_blas(alder_a_p, 6)?;

    let (alder_b_p, alder_b_leaves) = build_v10_lush_alder_blas(seed ^ 0xA1DE_1002);
    let blas_alder_b = builder.add_blas(alder_b_p, 6)?;

    // 3. Varied Ground-Hugging Undergrowth BLASes (ZERO umbrella shrubs! ZERO cutbank dirt blocks!)
    let blas_snag = builder.add_blas(build_storm_snapped_snag_blas(seed ^ 0x56A6), 4)?;
    let (nurse_p, nurse_fronds) = build_v10_natural_nurse_log_blas(seed ^ 0x6085);
    let blas_nurse_log = builder.add_blas(nurse_p, 4)?;
    let (salal_p, salal_leaves) = build_v10_salal_cushion_blas(seed ^ 0x5A1A);
    let blas_salal = builder.add_blas(salal_p, 4)?;
    let (huck_p, huck_leaves) = build_v10_huckleberry_clump_blas(seed ^ 0xB0CC);
    let blas_huck = builder.add_blas(huck_p, 4)?;
    let (sap_p, sap_fronds) = build_windfall_sapling_blas(seed ^ 0x5A91);
    let blas_sapling = builder.add_blas(sap_p, 4)?;
    let blas_deadfall = builder.add_blas(build_v10_mossy_deadfall_blas(seed ^ 0xDEAD), 4)?;
    let blas_logjam = builder.add_blas(build_river_logjam_blas(seed ^ 0x1064), 4)?;
    let blas_olive_sedge = builder.add_blas(build_pnw_olive_sedge_carpet_blas(seed ^ 0x68A5), 4)?;

    // ========================================================================
    // 4. 300-Year Simulated Ecological History (Clear River Bend + Sunlit Corridor)
    // ========================================================================
    let mut stats = V8EcologicalHistoryStats {
        simulated_years: 300,
        simulation_epochs: 60,
        ..Default::default()
    };
    let mut sim_trees: Vec<V10SimTree> = Vec::with_capacity(310);

    // Framing asymmetrical hero old-growth anchors flanking the open river bend (all strictly dry bank!)
    let hero_seeds: [([i32; 2], V10TreeKind, i32); 6] = [
        ([-2150, 4950], V10TreeKind::RiparianAlder, 95),
        ([-2680, 6100], V10TreeKind::SpruceA, 245),
        ([2720, 4950], V10TreeKind::RiparianAlder, 88),
        ([4180, 6850], V10TreeKind::DouglasFir, 230),
        ([-1960, 8450], V10TreeKind::SpruceB, 215),
        ([2080, 8900], V10TreeKind::StandingSnag, 265),
    ];
    for &([hx, hz], kind, init_age) in &hero_seeds {
        let (by, _, _) = sampler.sample(hx, hz);
        let crown_r = match kind {
            V10TreeKind::SpruceA | V10TreeKind::DouglasFir => 920,
            V10TreeKind::SpruceB => 800,
            V10TreeKind::RiparianAlder => 660,
            V10TreeKind::StandingSnag => 360,
        };
        if is_dry_bank_site(&sampler, hx, hz) && clears_v8b_cameras_xz(hx, hz, crown_r) {
            sim_trees.push(V10SimTree {
                x: hx, y: by, z: hz, kind, age_yr: init_age,
                scale_q12: if matches!(kind, V10TreeKind::SpruceA | V10TreeKind::DouglasFir) { 4250 } else { 3700 },
                crown_r_q8: crown_r, lean_x_q10: 0, lean_z_q10: 0, windthrown: false, cell_id: 3867, damp: 128,
            });
        }
    }

    let mut band_cells: Vec<ValleyCellMicroSample> = sorted_cells.clone();
    band_cells.sort_by_key(|c| (c.world_center_xz_q8().1, c.world_center_xz_q8().0.abs()));

    for &(z_lo, z_hi, band_cap, attempts, min_sp) in &[
        (2600i32, 15200i32, 138usize, 3usize, 1080i64),
        (15201i32, 37200i32, 295usize, 2usize, 820i64),
    ] {
        let min_sp2 = min_sp * min_sp;
        for cell in &band_cells {
            if sim_trees.len() >= band_cap {
                break;
            }
            let (cx0, cz0) = cell.world_center_xz_q8();
            if !(z_lo..=z_hi).contains(&cz0) {
                continue;
            }
            let max_x = 3400 + ((cz0 - 2400) * 35) / 100;
            if cx0.abs() > max_x || cell.water_q8 > 10 {
                continue;
            }
            for _ in 0..attempts {
                if sim_trees.len() >= band_cap {
                    break;
                }
                let rx = cx0 - 480 + ((next_u32(&mut rng) % 960) as i32);
                let rz = cz0 - 480 + ((next_u32(&mut rng) % 960) as i32);
                if inside_northlight_exclusion(rx, rz)
                    || inside_v10_river_bend_clearance(rx, rz)
                    || !clears_v8b_cameras_xz(rx, rz, 880)
                    || !is_dry_bank_site(&sampler, rx, rz)
                {
                    continue;
                }
                let (by, _, slp) = sampler.sample(rx, rz);
                if slp > 420 {
                    continue;
                }
                let too_close = sim_trees.iter().any(|t| {
                    let dx = i64::from(rx - t.x);
                    let dz = i64::from(rz - t.z);
                    dx * dx + dz * dz < min_sp2
                });
                if too_close {
                    continue;
                }
                let is_riparian = cell.shore_wet_bank() || cell.bank_damp >= 140 || cell.alder > cell.fir + 24;
                let kind = if is_riparian && (next_u32(&mut rng) % 100) < 42 {
                    V10TreeKind::RiparianAlder
                } else {
                    match next_u32(&mut rng) % 100 {
                        0..=36 => V10TreeKind::SpruceA,
                        37..=67 => V10TreeKind::SpruceB,
                        _ => V10TreeKind::DouglasFir,
                    }
                };
                sim_trees.push(V10SimTree {
                    x: rx, y: by, z: rz, kind,
                    age_yr: 10 + ((next_u32(&mut rng) % 60) as i32),
                    scale_q12: 1950, crown_r_q8: 440,
                    lean_x_q10: ((next_u32(&mut rng) & 127) as i32) - 64,
                    lean_z_q10: ((next_u32(&mut rng) & 127) as i32) - 64,
                    windthrown: false,
                    cell_id: cell.cell_id(),
                    damp: cell.bank_damp.clamp(0, 255) as u8,
                });
            }
        }
    }

    // 60 deterministic 5-year competition & storm-mortality epochs (300 years)
    let mut windfall_gaps: Vec<([i32; 3], u16, u8, i32)> = Vec::new();
    for epoch in 1..=60i32 {
        let yr = epoch * 5;
        let n = sim_trees.len();
        let mut light_q8 = vec![256i32; n];
        let mut push_x = vec![0i32; n];
        let mut push_z = vec![0i32; n];
        for i in 0..n {
            if sim_trees[i].windthrown || sim_trees[i].kind == V10TreeKind::StandingSnag {
                continue;
            }
            for j in 0..n {
                if i == j || sim_trees[j].windthrown {
                    continue;
                }
                let dx = sim_trees[i].x - sim_trees[j].x;
                let dz = sim_trees[i].z - sim_trees[j].z;
                let d2 = i64::from(dx) * i64::from(dx) + i64::from(dz) * i64::from(dz);
                if d2 < 2200 * 2200 && sim_trees[j].scale_q12 > sim_trees[i].scale_q12 {
                    light_q8[i] = (light_q8[i] - 42).max(56);
                    push_x[i] += if dx >= 0 { 4 } else { -4 };
                    push_z[i] += if dz >= 0 { 4 } else { -4 };
                }
            }
        }
        for i in 0..n {
            if sim_trees[i].windthrown || sim_trees[i].kind == V10TreeKind::StandingSnag {
                continue;
            }
            sim_trees[i].age_yr += 5;
            let growth = match sim_trees[i].kind {
                V10TreeKind::SpruceA | V10TreeKind::DouglasFir => (light_q8[i] * 50) >> 8,
                V10TreeKind::SpruceB => (light_q8[i] * 45) >> 8,
                V10TreeKind::RiparianAlder => (light_q8[i] * 38) >> 8,
                V10TreeKind::StandingSnag => 0,
            };
            let max_sc = match sim_trees[i].kind {
                V10TreeKind::DouglasFir => 5200,
                V10TreeKind::SpruceA => 4900,
                V10TreeKind::SpruceB => 4400,
                V10TreeKind::RiparianAlder => 4150,
                V10TreeKind::StandingSnag => 4200,
            };
            sim_trees[i].scale_q12 = (sim_trees[i].scale_q12 + growth).min(max_sc);
            sim_trees[i].crown_r_q8 = (360 + ((sim_trees[i].scale_q12 * 130) >> 10)).min(1060);
            sim_trees[i].lean_x_q10 = (sim_trees[i].lean_x_q10 + (push_x[i] >> 2)).clamp(-155, 155);
            sim_trees[i].lean_z_q10 = (sim_trees[i].lean_z_q10 + (push_z[i] >> 2)).clamp(-155, 155);
        }
        if yr == 95 || yr == 165 || yr == 235 {
            let mut storm_falls = 0usize;
            let mut storm_snags = 0usize;
            for i in 6..n {
                if sim_trees[i].windthrown || sim_trees[i].kind == V10TreeKind::StandingSnag {
                    continue;
                }
                let h = hash_u32((i as u32).wrapping_mul(7919) ^ (yr as u32).wrapping_mul(104_729) ^ seed);
                if storm_falls < 5 && sim_trees[i].z < 14500 && (h % 21) == 0 {
                    sim_trees[i].windthrown = true;
                    windfall_gaps.push(([sim_trees[i].x, sim_trees[i].y, sim_trees[i].z], sim_trees[i].cell_id, sim_trees[i].damp, yr));
                    storm_falls += 1;
                } else if storm_snags < 6 && sim_trees[i].age_yr >= 110 && (h % 19) == 7 {
                    sim_trees[i].kind = V10TreeKind::StandingSnag;
                    storm_snags += 1;
                }
            }
        }
    }

    // Helper: contour-aligned ground-hugging mossy nurse logs
    let place_sloped_nurse_log = |b: &mut Wbvh2Builder, st: &mut V8EcologicalHistoryStats, nx: i32, nz: i32, yaw_pref: f64, sc: i32, cell_id: u16, damp: u8| {
        if !clears_v8b_cameras_xz(nx, nz, 320) {
            return false;
        }
        let (by, bw, slp) = sampler.sample(nx, nz);
        if bw > 20 || slp > 420 {
            return false;
        }
        let half_len = 420.0 * (f64::from(sc) / 4096.0);
        let eval_yaw = |y_ang: f64| -> (f64, i32, i32) {
            let (sy, cy) = y_ang.sin_cos();
            let (y0, _, _) = sampler.sample(nx - (cy * half_len) as i32, nz - (sy * half_len) as i32);
            let (y1, _, _) = sampler.sample(nx + (cy * half_len) as i32, nz + (sy * half_len) as i32);
            (y_ang, y0, y1)
        };
        let c0 = eval_yaw(yaw_pref);
        let c1 = eval_yaw(yaw_pref + std::f64::consts::FRAC_PI_2);
        let (yaw, y0, y1) = if (c0.2 - c0.1).abs() <= (c1.2 - c1.1).abs() { c0 } else { c1 };
        if (y1 - y0).abs() > 260 {
            return false;
        }
        let slope_roll = f64::from(y1 - y0).atan2(2.0 * half_len).clamp(-0.30, 0.30);
        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, slope_roll, 0.0, 0.0, sc);
        let y_seat = by.min((y0 + y1) / 2) - 14;
        b.add_instance(0, blas_nurse_log, 0, [nx, y_seat, nz], xf, [212, 218, 202], 0, cell_id, ScatterKind::ExposedRootWrack, damp);
        st.fallen_nurse_logs += 1;
        st.nurse_log_and_gap_saplings += 3;
        st.effective_leaves_fronds += nurse_fronds;
        st.effective_triangles += blas_nurse_log.smooth_tri_count + blas_nurse_log.tri_count;
        true
    };

    // Hero foreground mossy nurse logs + dense waist-high sword-fern & salal collars!
    for &([nx, nz], yaw, sc) in &[
        ([-1140, 4420], 0.34, 4150),
        ([1240, 4960], -0.52, 4000),
        ([-1720, 6450], 0.68, 4250),
        ([1020, 7150], 0.26, 3950),
        ([-920, 5650], -0.22, 3850),
        ([1460, 4260], 0.48, 3900),
        ([-1380, 3920], -0.40, 3950),
    ] {
        if place_sloped_nurse_log(&mut builder, &mut stats, nx, nz, yaw, sc, 3867, 180) {
            for &(dx, dz, is_fern) in &[(-190, 145, true), (170, 155, true), (-80, -150, true), (210, -100, false)] {
                let fx = nx + dx;
                let fz = nz + dz;
                let (fby, fbw, _) = sampler.sample(fx, fz);
                if fbw <= 10 && clears_v8b_cameras_xz(fx, fz, 110) {
                    if is_fern {
                        let fxf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw + f64::from(dx) * 0.01, 0.0, 0.0, 0.0, 0.0, 3550);
                        builder.add_instance(0, blas_fern, 0, [fx, fby - 8, fz], fxf, [190, 206, 182], 88, 3867, ScatterKind::SwordFern, 176);
                        stats.sword_ferns += 1;
                        stats.effective_leaves_fronds += fern_fronds;
                        stats.effective_triangles += blas_fern.tri_count;
                    } else {
                        let sxf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw + f64::from(dz) * 0.01, 0.0, 0.0, 0.0, 0.0, 3400);
                        builder.add_instance(0, blas_salal, 0, [fx, fby - 10, fz], sxf, [188, 200, 182], 64, 3867, ScatterKind::SwordFern, 180);
                        stats.understory_shrubs += 1;
                        stats.effective_leaves_fronds += salal_leaves;
                        stats.effective_triangles += blas_salal.tri_count;
                    }
                }
            }
        }
    }

    for &(pos, cell_id, damp, fall_yr) in &windfall_gaps {
        let fall_yaw = 0.52 + (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.012;
        let sc = 3650 + ((next_u32(&mut rng) % 650) as i32);
        place_sloped_nurse_log(&mut builder, &mut stats, pos[0], pos[2], fall_yaw, sc, cell_id, damp);
        let gap_age_sc = ((300 - fall_yr).clamp(40, 200) * 14 + 2300).clamp(2400, 4400);
        for gi in 0..2usize {
            let ga = fall_yaw + 1.4 + (gi as f64) * 2.3;
            let sx = pos[0] + (ga.cos() * 440.0) as i32;
            let sz = pos[2] + (ga.sin() * 440.0) as i32;
            let (sby, sbw, _) = sampler.sample(sx, sz);
            if sbw <= 8 && !inside_northlight_exclusion(sx, sz) && clears_v8b_cameras_xz(sx, sz, 220) {
                let sxf = Pga16TransformQ12::from_pga16_angles_and_scale(ga, 0.0, 0.0, 0.0, 0.0, gap_age_sc);
                builder.add_instance(0, blas_sapling, 0, [sx, sby - 8, sz], sxf, [206, 218, 200], 48, cell_id, ScatterKind::HeroSpruceTrunk, damp);
                stats.nurse_log_and_gap_saplings += 1;
                stats.effective_leaves_fronds += sap_fronds;
                stats.effective_triangles += blas_sapling.tri_count;
            }
        }
    }

    // Emit all lush organic standing trees + hug EVERY near-field trunk base with ferns & salal cushions!
    let mut canopy_drip_zones: Vec<(i32, i32, i64)> = Vec::with_capacity(sim_trees.len());
    let mut conformed_duff_prims: Vec<Wbvh2Prim> = Vec::with_capacity(2800);
    for (ti, t) in sim_trees.iter().enumerate() {
        if t.windthrown {
            continue;
        }
        let (blas_t, kind, leaves_n) = match t.kind {
            V10TreeKind::SpruceA => { stats.old_growth_spruces += 1; (blas_spruce_a, ScatterKind::HeroSpruceTrunk, spruce_a_shoots) }
            V10TreeKind::SpruceB => { stats.second_growth_spruces += 1; (blas_spruce_b, ScatterKind::HeroSpruceTrunk, spruce_b_shoots) }
            V10TreeKind::DouglasFir => { stats.old_growth_firs += 1; (blas_fir, ScatterKind::HeroSpruceTrunk, fir_shoots) }
            V10TreeKind::RiparianAlder => {
                stats.riparian_alders += 1;
                if (ti & 1) == 0 { (blas_alder_a, ScatterKind::HeroAlderTrunk, alder_a_leaves) } else { (blas_alder_b, ScatterKind::HeroAlderTrunk, alder_b_leaves) }
            }
            V10TreeKind::StandingSnag => { stats.standing_snags += 1; (blas_snag, ScatterKind::HeroSpruceTrunk, 0) }
        };
        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
        let lx = (f64::from(t.lean_x_q10) / 1024.0).clamp(-0.15, 0.15);
        let lz = (f64::from(t.lean_z_q10) / 1024.0).clamp(-0.15, 0.15);
        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, lx, lz, t.scale_q12);
        let tv = 200 + ((next_u32(&mut rng) & 39) as u8);
        builder.add_instance(0, blas_t, 0, [t.x, t.y - 36, t.z], xf, [tv.saturating_sub(6), tv, tv.saturating_sub(8)], 20, t.cell_id, kind, t.damp);
        stats.total_standing_trees += 1;
        stats.effective_leaves_fronds += leaves_n;
        stats.effective_triangles += blas_t.smooth_tri_count + blas_t.tri_count;

        let drip_r = i64::from(t.crown_r_q8);
        canopy_drip_zones.push((t.x, t.z, drip_r * drip_r));

        // Wrap EVERY near/mid-field (`z < 13500`) trunk base in lush waist-high sword ferns + low salal!
        if t.z < 13500 {
            for k in 0..3usize {
                let fa = yaw + (k as f64) * 2.1 + 0.3;
                let dist = 195.0 + f64::from(next_u32(&mut rng) & 63) * 1.6;
                let fx = t.x + (fa.cos() * dist) as i32;
                let fz = t.z + (fa.sin() * dist) as i32;
                let (fy, fbw, _) = sampler.sample(fx, fz);
                if fbw <= 4 && clears_v8b_cameras_xz(fx, fz, 120) {
                    if k < 2 && stats.sword_ferns < 340 {
                        let fxf = Pga16TransformQ12::from_pga16_angles_and_scale(fa, 0.0, 0.0, 0.0, 0.0, 3100 + ((next_u32(&mut rng) % 1300) as i32));
                        builder.add_instance(0, blas_fern, 0, [fx, fy - 8, fz], fxf, [186, 202, 178], 84, t.cell_id, ScatterKind::SwordFern, t.damp);
                        stats.sword_ferns += 1;
                        stats.effective_leaves_fronds += fern_fronds;
                        stats.effective_triangles += blas_fern.tri_count;
                    } else if stats.understory_shrubs < 320 {
                        let sxf = Pga16TransformQ12::from_pga16_angles_and_scale(fa, 0.0, 0.0, 0.0, 0.0, 3200 + ((next_u32(&mut rng) % 1400) as i32));
                        builder.add_instance(0, blas_salal, 0, [fx, fy - 10, fz], sxf, [188, 198, 180], 60, t.cell_id, ScatterKind::SwordFern, t.damp);
                        stats.understory_shrubs += 1;
                        stats.effective_leaves_fronds += salal_leaves;
                        stats.effective_triangles += blas_salal.tri_count;
                    }
                }
            }
        }

        if t.z < 18500 && stats.conifer_duff_mats < 85 {
            let r_duff = f64::from(t.crown_r_q8).clamp(280.0, 540.0);
            if push_terrain_conformed_duff_patch(&mut conformed_duff_prims, &sampler, t.x, t.z, r_duff, &mut rng) {
                stats.conifer_duff_mats += 1;
            }
        }
    }
    if !conformed_duff_prims.is_empty() {
        stats.effective_triangles += conformed_duff_prims.len();
        let blas_conformed_duff = builder.add_blas(conformed_duff_prims, 4)?;
        let id_xf = Pga16TransformQ12::from_pga16_angles_and_scale(0.0, 0.0, 0.0, 0.0, 0.0, 4096);
        builder.add_instance(0, blas_conformed_duff, 0, [0, 0, 0], id_xf, [208, 196, 182], 0, 3867, ScatterKind::DuffNeedles, 148);
    }

    // ========================================================================
    // 5. Lush Groundcover Blanketing the Far-Left `desk` Slope & Right/Left
    //    Bare Tan Hillsides (ZERO Flat Plastic-Green Lawn, ZERO Bare Dirt!)
    // ========================================================================
    // Curated rich rainforest clusters breaking up the far-left `desk` lawn (`x in -3000..-900, z in 1750..4600`)
    // AND the right-side bare tan hillside in `terrace`/`waterline` (`x in 1300..4400, z in 2400..9600`)!
    let curated_undergrowth: [([i32; 2], u8, i32); 32] = [
        // Far-left `desk` window slope (breaks up flat green lawn patch completely!)
        ([-1350, 2150], 0, 3850), ([-1680, 2420], 1, 4100), ([-2040, 2780], 0, 4200),
        ([-1180, 2720], 2, 3700), ([-1520, 3050], 3, 3900), ([-1880, 3320], 0, 4150),
        ([-2320, 3120], 1, 4300), ([-1420, 3540], 0, 3950), ([-2150, 3820], 2, 4100),
        ([-2650, 2650], 0, 4400), ([-2520, 3550], 1, 4200), ([-1780, 2020], 3, 3600),
        // Mid-left bank (replaces the old Minecraft cutbank cube site with lush mossy boulders + ferns!)
        ([-1020, 3360], 3, 3850), ([-960, 3560], 0, 3900), ([-1180, 3480], 1, 3750),
        ([-1240, 3820], 0, 4050),
        // Right bare tan hillside in `terrace` & `waterline`!
        ([1420, 2850], 0, 3950), ([1780, 3240], 1, 4150), ([2140, 3620], 2, 4100),
        ([1560, 3840], 0, 4100), ([1940, 4220], 1, 4250), ([2420, 4480], 0, 4300),
        ([1680, 4720], 3, 3950), ([2180, 5120], 0, 4200), ([2640, 5480], 2, 4350),
        ([1840, 5680], 1, 4100), ([2380, 6120], 0, 4300), ([2920, 6480], 1, 4400),
        ([1720, 6480], 0, 4050), ([2260, 7040], 2, 4250), ([2860, 7420], 0, 4350),
        ([3380, 6820], 1, 4400),
    ];
    for &(pos_xz, kind, sc) in &curated_undergrowth {
        let [ux, uz] = pos_xz;
        if inside_northlight_exclusion(ux, uz) || !clears_v8b_cameras_xz(ux, uz, 130) {
            continue;
        }
        let (uy, ubw, _) = sampler.sample(ux, uz);
        if ubw > 8 {
            continue;
        }
        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
        match kind {
            0 => {
                // Lush waist-high PNW sword fern cluster (pair of overlapping rosettes!)
                builder.add_instance(0, blas_fern, 0, [ux, uy - 8, uz], xf, [186, 204, 178], 84, 3867, ScatterKind::SwordFern, 152);
                stats.sword_ferns += 1;
                stats.effective_leaves_fronds += fern_fronds;
                stats.effective_triangles += blas_fern.tri_count;
                let (uy2, ubw2, _) = sampler.sample(ux + 145, uz + 95);
                if ubw2 <= 8 && clears_v8b_cameras_xz(ux + 145, uz + 95, 110) {
                    let xf2 = Pga16TransformQ12::from_pga16_angles_and_scale(yaw + 1.4, 0.0, 0.0, 0.0, 0.0, sc * 86 / 100);
                    builder.add_instance(0, blas_fern, 0, [ux + 145, uy2 - 8, uz + 95], xf2, [178, 198, 172], 92, 3867, ScatterKind::SwordFern, 152);
                    stats.sword_ferns += 1;
                    stats.effective_leaves_fronds += fern_fronds;
                    stats.effective_triangles += blas_fern.tri_count;
                }
            }
            1 => {
                // Ground-hugging waxy evergreen salal cushion mound
                builder.add_instance(0, blas_salal, 0, [ux, uy - 10, uz], xf, [186, 198, 180], 56, 3867, ScatterKind::SwordFern, 148);
                stats.understory_shrubs += 1;
                stats.effective_leaves_fronds += salal_leaves;
                stats.effective_triangles += blas_salal.tri_count;
            }
            2 => {
                // Irregular multi-height huckleberry/vine-maple clump
                builder.add_instance(0, blas_huck, 0, [ux, uy - 10, uz], xf, [192, 198, 184], 64, 3867, ScatterKind::SwordFern, 144);
                stats.understory_shrubs += 1;
                stats.effective_leaves_fronds += huck_leaves;
                stats.effective_triangles += blas_huck.tri_count;
            }
            _ => {
                // Organic mossy boulder + mossy deadfall branch + fern collar (replaces cutbank cube!)
                builder.add_instance(0, blas_moss_rock, 0, [ux, uy - 24, uz], xf, [188, 200, 182], 0, 3867, ScatterKind::GraniteBoulder, 180);
                stats.granite_boulders_outcrops += 1;
                stats.effective_triangles += blas_moss_rock.smooth_tri_count;
                let dxf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw + 0.7, 0.0, 0.0, 0.0, 0.0, sc * 88 / 100);
                builder.add_instance(0, blas_deadfall, 0, [ux + 110, uy - 6, uz - 70], dxf, [196, 202, 186], 0, 3867, ScatterKind::ExposedRootWrack, 180);
                stats.river_logjams += 1;
                stats.effective_triangles += blas_deadfall.smooth_tri_count + blas_deadfall.prim_count;
            }
        }
    }

    // ========================================================================
    // 6. Prominent Mossy Emergent River Boulders + Cool Dark Wet Cobble Bars
    // ========================================================================
    let hero_river_boulders: [([i32; 2], f64, i32, bool); 20] = [
        ([-560, 4120], 0.42, 3650, true),
        ([840, 4340], 1.85, 3800, false),
        ([-180, 4880], 2.70, 3200, true),
        ([540, 5260], 0.95, 3900, true),
        ([-980, 4680], 3.40, 4300, true),
        ([1080, 3960], 1.25, 3300, false),
        ([-760, 3560], 2.15, 3150, true),
        ([140, 5680], 4.10, 3550, true),
        ([-1360, 5340], 0.65, 4400, true),
        ([1380, 5620], 2.95, 4100, false),
        ([-340, 3780], 1.48, 2800, true),
        ([320, 4520], 3.80, 2950, false),
        ([-680, 5180], 0.88, 3750, true),
        ([-40, 4240], 2.24, 2650, false),
        ([760, 4820], 5.10, 3350, true),
        ([-1180, 3980], 1.92, 3850, true),
        // Extra bank-edge boulders replacing the former cutbank cube & framing waterline!
        ([-880, 3280], 0.72, 3450, true),
        ([960, 3420], 2.44, 3300, true),
        ([-440, 5480], 1.15, 3400, true),
        ([640, 5940], 3.60, 3500, false),
    ];
    for &([bx, bz], yaw, sc, use_moss) in &hero_river_boulders {
        if !clears_v8b_cameras_xz(bx, bz, 120) {
            continue;
        }
        let (by, bw, _) = sampler.sample(bx, bz);
        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.04, -0.03, 0.0, 0.0, sc);
        let bh = if use_moss { blas_moss_rock } else { blas_boulder };
        builder.add_instance(0, bh, 0, [bx, by - 24, bz], xf, [188, 196, 188], 0, 3867, ScatterKind::GraniteBoulder, if bw > 0 { 255 } else { 204 });
        stats.granite_boulders_outcrops += 1;
        stats.effective_triangles += bh.smooth_tri_count;

        // Tuck 2–3 cool dark wet satellite cobbles around every emergent boulder!
        for ci in 0..3usize {
            let ca = yaw + (ci as f64) * 2.1 + 0.3;
            let cx = bx + (ca.cos() * 145.0) as i32;
            let cz = bz + (ca.sin() * 145.0) as i32;
            let (cby, cbw, _) = sampler.sample(cx, cz);
            if !inside_northlight_exclusion(cx, cz) && clears_v8b_cameras_xz(cx, cz, 80) && stats.current_sorted_cobbles < 440 {
                let cxf = Pga16TransformQ12::from_pga16_angles_and_scale(ca, 0.02, -0.02, 0.0, 0.0, 1950 + ((next_u32(&mut rng) % 1300) as i32));
                builder.add_instance(0, blas_cobble, 0, [cx, cby - 4, cz], cxf, [104, 110, 118], 0, 3867, ScatterKind::RiverCobble, if cbw > 0 { 255 } else { 220 });
                stats.current_sorted_cobbles += 1;
                stats.effective_triangles += blas_cobble.smooth_tri_count;
            }
        }

        // Tuck full-scale sword ferns & shoreline sedges beside bank boulders!
        if bw <= 10 {
            let (fy, fbw, _) = sampler.sample(bx + 155, bz - 90);
            if fbw <= 6 && clears_v8b_cameras_xz(bx + 155, bz - 90, 95) && stats.sword_ferns < 360 {
                let fxf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw + 0.9, 0.0, 0.0, 0.0, 0.0, 3450);
                builder.add_instance(0, blas_fern, 0, [bx + 155, fy - 8, bz - 90], fxf, [186, 204, 178], 88, 3867, ScatterKind::SwordFern, 196);
                stats.sword_ferns += 1;
                stats.effective_leaves_fronds += fern_fronds;
                stats.effective_triangles += blas_fern.tri_count;
            }
            for &(sdx, sdz) in &[(-160, 100), (135, 125)] {
                let (sy, sbw, _) = sampler.sample(bx + sdx, bz + sdz);
                if sbw <= 14 && clears_v8b_cameras_xz(bx + sdx, bz + sdz, 90) && stats.open_meadow_sedge_carpets < 320 {
                    let sxf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw + f64::from(sdx) * 0.02, 0.0, 0.0, 0.0, 0.0, 2900);
                    builder.add_instance(0, blas_olive_sedge, 0, [bx + sdx, sy - 4, bz + sdz], sxf, [186, 196, 176], 112, 3867, ScatterKind::RiparianSedge, 224);
                    stats.open_meadow_sedge_carpets += 1;
                    stats.effective_triangles += blas_olive_sedge.smooth_tri_count;
                }
            }
        }
    }

    // Tightly clustered cool dark wet submerged & shoreline basalt cobble bars (NO dry brown scatter!)
    for cell in &band_cells {
        let (cx0, cz0) = cell.world_center_xz_q8();
        if !(-1800..=1800).contains(&cx0) || !(2400..=6600).contains(&cz0) {
            continue;
        }
        if cell.water_q8 <= 0 && !cell.shore_wet_bank() && cell.shore_pebble() < 10 {
            continue;
        }
        let cob_n = if cell.water_q8 > 0 { 28usize } else { 12usize };
        for _ in 0..cob_n {
            if stats.current_sorted_cobbles >= 360 {
                break;
            }
            let rx = cx0 - 440 + ((next_u32(&mut rng) % 880) as i32);
            let rz = cz0 - 440 + ((next_u32(&mut rng) % 880) as i32);
            if inside_northlight_exclusion(rx, rz) || !clears_v8b_cameras_xz(rx, rz, 80) {
                continue;
            }
            let (by, bw, _) = sampler.sample(rx, rz);
            // Keep cobbles in wet channel / wet margin (not scattered like crumbs on dry upper bank!)
            if bw <= 0 && cell.bank_damp < 105 {
                continue;
            }
            let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
            let pitch = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.012;
            let roll = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.012;
            let flow_boost = (bw.clamp(0, 64) * 12).min(680);
            let sc = 1750 + flow_boost + ((next_u32(&mut rng) % 1450) as i32);
            let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, pitch, roll, 0.0, 0.0, sc);
            let base_t = 94 + ((next_u32(&mut rng) & 35) as u8);
            builder.add_instance(0, blas_cobble, 0, [rx, by - 4, rz], xf, [base_t.saturating_sub(6), base_t, base_t.saturating_add(8)], 0, cell.cell_id(), ScatterKind::RiverCobble, 255);
            stats.current_sorted_cobbles += 1;
            stats.effective_triangles += blas_cobble.smooth_tri_count;
        }
    }

    // (c) Remaining valley lush groundcover: ferns, ground-hugging salal cushions, irregular
    //     huckleberry clumps, sedges, mossy deadfall, logjams, hillside boulders & wet cobbles!
    //     NOTE: ZERO `eroded_cutbanks`!
    for cell in &band_cells {
        let (cx0, cz0) = cell.world_center_xz_q8();
        if !(-5800..=6400).contains(&cx0) || !(1750..=13200).contains(&cz0) {
            continue;
        }
        let near_core = (-4400..=4800).contains(&cx0) && (1750..=11400).contains(&cz0);
        let pebble_score = cell.shore_pebble();
        let wet_bank = cell.shore_wet_bank();
        let damp = cell.bank_damp.clamp(0, 255) as u8;
        let cell_id = cell.cell_id();
        let wind_tx = (f64::from(cell.wind_x.clamp(-128, 128)) / 1024.0).clamp(-0.08, 0.08);
        let wind_tz = (f64::from(cell.wind_z.clamp(-128, 128)) / 1024.0).clamp(-0.08, 0.08);

        let pick = |rng_s: &mut u32| -> Option<(i32, i32, i32, i32, i32)> {
            let rx = cx0 - 480 + ((next_u32(rng_s) % 960) as i32);
            let rz = cz0 - 480 + ((next_u32(rng_s) % 960) as i32);
            if inside_northlight_exclusion(rx, rz) || !clears_v8b_cameras_xz(rx, rz, 110) {
                return None;
            }
            let (by, bw, slp) = sampler.sample(rx, rz);
            Some((rx, rz, by, bw, slp))
        };

        // Ground-hugging salal cushions & irregular huckleberry clumps blanketing dry slopes!
        if near_core && cell.water_q8 == 0 && stats.understory_shrubs < 320 {
            let shrub_n = if cz0 < 9800 { 3usize } else { 2usize };
            for _ in 0..shrub_n {
                if stats.understory_shrubs >= 320 {
                    break;
                }
                if let Some((rx, rz, by, bw, slp)) = pick(&mut rng) {
                    if bw <= 2 && slp <= 880 {
                        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                        let sc = 3100 + ((next_u32(&mut rng) % 1650) as i32);
                        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, wind_tx, wind_tz, sc);
                        let use_salal = (next_u32(&mut rng) % 100) < 64;
                        let (bh, lvs) = if use_salal { (blas_salal, salal_leaves) } else { (blas_huck, huck_leaves) };
                        builder.add_instance(0, bh, 0, [rx, by - 14, rz], xf, [188, 198, 182], 58, cell_id, ScatterKind::SwordFern, damp);
                        stats.understory_shrubs += 1;
                        stats.effective_leaves_fronds += lvs;
                        stats.effective_triangles += bh.tri_count;
                    }
                }
            }
        }

        // Lush full-scale waist-high PNW sword ferns blanketing shaded & damp slopes!
        if near_core && cell.water_q8 == 0 && stats.sword_ferns < 340 {
            let fern_n = if cz0 < 9600 { 3usize } else { 2usize };
            for _ in 0..fern_n {
                if stats.sword_ferns >= 340 {
                    break;
                }
                if let Some((rx, rz, by, bw, slp)) = pick(&mut rng) {
                    if bw <= 4 && slp <= 880 {
                        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                        let sc = 3050 + ((next_u32(&mut rng) % 1500) as i32);
                        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, wind_tx, wind_tz, sc);
                        builder.add_instance(0, blas_fern, 0, [rx, by - 12, rz], xf, [186, 202, 178], 84, cell_id, ScatterKind::SwordFern, damp);
                        stats.sword_ferns += 1;
                        stats.effective_leaves_fronds += fern_fronds;
                        stats.effective_triangles += blas_fern.tri_count;
                    }
                }
            }
        }

        // Shoreline & open-glade olive-sedge tussocks (respecting deep conifer drip zones)
        if near_core && cell.water_q8 <= 12 && (wet_bank || cell.sedge >= 10 || cell.grass >= 16 || cz0 < 7800) && stats.open_meadow_sedge_carpets < 240 {
            let want = if wet_bank { 3usize } else { 2usize };
            for _ in 0..want {
                if stats.open_meadow_sedge_carpets >= 240 {
                    break;
                }
                if let Some((rx, rz, by, bw, slp)) = pick(&mut rng) {
                    if bw > 12 || slp > 760 {
                        continue;
                    }
                    let under_canopy = canopy_drip_zones.iter().any(|&(tx, tz, r2)| {
                        let dx = i64::from(rx - tx);
                        let dz = i64::from(rz - tz);
                        dx * dx + dz * dz < r2
                    });
                    if under_canopy && !wet_bank {
                        stats.grass_blocked_by_canopy_duff += 1;
                        continue;
                    }
                    let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                    let sc = 2400 + ((next_u32(&mut rng) % 1300) as i32);
                    let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, wind_tx, wind_tz, sc);
                    let tv = 178 + ((next_u32(&mut rng) & 35) as u8);
                    builder.add_instance(0, blas_olive_sedge, 0, [rx, by - 4, rz], xf, [tv, tv.saturating_add(8), tv.saturating_sub(14)], 112, cell_id, ScatterKind::RiparianSedge, damp);
                    stats.open_meadow_sedge_carpets += 1;
                    stats.effective_triangles += blas_olive_sedge.smooth_tri_count;
                }
            }
        }

        // Organic mossy deadfall branches & river logjams (ZERO cutbank cubes!)
        if near_core && stats.river_logjams < 34 {
            if let Some((rx, rz, by, bw, slp)) = pick(&mut rng) {
                if bw <= 20 && slp <= 360 {
                    let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                    let sc = 2600 + ((next_u32(&mut rng) % 1400) as i32);
                    let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
                    let bh = if bw > 2 || pebble_score >= 28 { blas_logjam } else { blas_deadfall };
                    builder.add_instance(0, bh, 0, [rx, by - 6, rz], xf, [196, 200, 188], 0, cell_id, ScatterKind::ExposedRootWrack, damp.max(180));
                    stats.river_logjams += 1;
                    stats.effective_triangles += bh.smooth_tri_count + bh.prim_count;
                }
            }
        }

        // Mossy hillside & riverbank boulders
        if near_core && stats.granite_boulders_outcrops < 115 && (cell.soil < 215 || pebble_score >= 22 || cell.exposed_roots >= 80 || cz0 < 7800) {
            if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                if bw < 64 {
                    let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                    let pitch = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.008;
                    let roll = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.008;
                    let sc = 2200 + ((next_u32(&mut rng) % 1850) as i32);
                    let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, pitch, roll, 0.0, 0.0, sc);
                    let tone = 180 + ((next_u32(&mut rng) & 35) as u8);
                    let bh = if (stats.granite_boulders_outcrops % 3) != 0 { blas_moss_rock } else { blas_boulder };
                    builder.add_instance(0, bh, 0, [rx, by - 22, rz], xf, [tone.saturating_sub(4), tone, tone.saturating_sub(4)], 0, cell_id, ScatterKind::GraniteBoulder, damp.max(if bw > 0 { 255 } else { 0 }));
                    stats.granite_boulders_outcrops += 1;
                    stats.effective_triangles += bh.smooth_tri_count;
                }
            }
        }
    }

    // 7. Bank 1: Refined Museum Study Interior (3 Leather-Bound Books + Sleek Bronze Inlays + Dark Slate!)
    let study_stats = build_museum_study_terrace_v10_bank1(&mut builder, blas_moss_rock, seed ^ 0x570D)?;

    let wbvh2_words = builder.finalize()?;
    let wbvh2_audit = validate_wbvh2(&wbvh2_words)?;
    Ok(NorthlightV8Bundle {
        wbvh2_words,
        wbvh2_audit,
        ecology_stats: stats,
        study_stats,
        external_scan_receipts: scans.map(V7ExternalScans::receipts).unwrap_or_default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::micro_geo_exporter::{normalize_q12_int, WBVH1_PRIM_WORDS};
    use crate::northlight_v7_assets::{
        wbvh2_occluded, wbvh2_trace_with_steps_bvhcode_parity, wpbr1_tex_bilerp_rgba,
        WBVH2_STEP_CAP,
    };
    use crate::photogrammetry_ingest::sha256_hex;
    use std::path::PathBuf;

    fn i32_words_to_le_bytes(words: &[i32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn synthetic_v10_valley_cells() -> Vec<ValleyCellMicroSample> {
        let mut cells = Vec::with_capacity(64 * 64);
        for v in 0..64usize {
            for u in 0..64usize {
                let wx = (u as i32) * 1024 - 32768 + 512;
                let wz = (v as i32) * 1024 - 16384 + 512;
                let river_cx = (((wz - 3200) as f64) * 0.0005).sin() * 480.0;
                let dist = (f64::from(wx) - river_cx).abs();
                let water_q8 = if dist < 900.0 && wz > 1800 { ((900.0 - dist) * 0.06) as i32 } else { 0 };
                let bank_slope = ((dist - 900.0).max(0.0) * 0.14) as i32;
                let surface_height_q8 = -340 + bank_slope - water_q8;
                let shore_grade = if (900.0..1800.0).contains(&dist) { 210 } else { 60 };
                cells.push(ValleyCellMicroSample {
                    u, v, surface_height_q8, water_q8, shore_grade,
                    conifer_duff: if dist > 1500.0 { 160 } else { 32 },
                    wrack_load: if (800.0..1400.0).contains(&dist) { 36 } else { 4 },
                    exposed_roots: if (900.0..1800.0).contains(&dist) { 128 } else { 24 },
                    soil: if dist > 1400.0 { 190 } else { 90 },
                    bank_damp: if dist < 1700.0 { 190 } else { 64 },
                    grass: if dist > 1200.0 { 96 } else { 20 },
                    fern: if dist > 1200.0 { 124 } else { 18 },
                    sedge: if (800.0..1700.0).contains(&dist) { 144 } else { 24 },
                    moss: if dist < 2400.0 { 148 } else { 64 },
                    alder: if (1100.0..2600.0).contains(&dist) { 160 } else { 48 },
                    fir: if dist > 2200.0 { 180 } else { 40 },
                    wind_x: 24, wind_z: 18, reed_bend: 16,
                    crown_dna: (u as i32 * 37) ^ (v as i32 * 91),
                    bud_export_meta: 64,
                });
            }
        }
        cells
    }

    #[test]
    fn v10_zero_cutbanks_lush_conifers_dark_wet_slate_and_bvhcode_parity() {
        // 1. Verify v10 WPBR1 Slot 0 is authentic dark matte wet charcoal split-slate (ZERO Voronoi cracks!)
        let (surfs, wpbr, wpbr_audit) = build_offline_calibrated_v10_wpbr1_atlas(64).expect("v10 offline WPBR1");
        assert_eq!(wpbr_audit.slot_count, 8);
        let slate = &surfs[0];
        let mut dark_crack_px = 0usize;
        let mut bright_marble_px = 0usize;
        for &w in &slate.base_words {
            let r = w & 255;
            let g = (w >> 8) & 255;
            let b = (w >> 16) & 255;
            if r < 18 && g < 18 && b < 20 { dark_crack_px += 1; }
            if r > 65 || g > 68 || b > 74 { bright_marble_px += 1; }
        }
        assert_eq!(dark_crack_px, 0, "v10 Slot 0 must have ZERO jet-black Voronoi lightning cracks");
        assert_eq!(bright_marble_px, 0, "v10 Slot 0 must have ZERO bright pale silver-white marble slabs");
        assert_ne!(wpbr1_tex_bilerp_rgba(&wpbr, 0, 0, 1200, 2700), 0);

        // 2. Verify v10 WBVH2: ZERO cutbank cubes, lush conifer shoots, clear cameras & sunlit river!
        let cells = synthetic_v10_valley_cells();
        let bundle = build_northlight_v10_wbvh2(&cells, None, 0x42A1_0010).expect("build v10 WBVH2");
        let audit = validate_wbvh2(&bundle.wbvh2_words).expect("validate v10 WBVH2");
        assert_eq!(audit.sha256, bundle.wbvh2_audit.sha256);

        let e = &bundle.ecology_stats;
        assert_eq!(e.eroded_cutbanks, 0, "v10 must have ZERO Minecraft rectangular cutbank dirt cubes!");
        assert!(e.total_standing_trees >= 90);
        assert!(e.effective_leaves_fronds >= 120_000, "v10 conifers must have lush layered crown volume: {}", e.effective_leaves_fronds);
        assert!(e.sword_ferns >= 100 && e.understory_shrubs >= 100 && e.granite_boulders_outcrops >= 40);

        // Zero ErodedBankSoil (mat=24) primitives anywhere in v10 WBVH2!
        let mut eroded_soil_prims = 0usize;
        let prim_base = bundle.wbvh2_words[5] as usize;
        for pi in 0..audit.prim_count {
            let mat = (bundle.wbvh2_words[prim_base + pi * WBVH1_PRIM_WORDS] >> 2) & 0x3FFF;
            if mat == V8MaterialId::ErodedBankSoil as i32 {
                eroded_soil_prims += 1;
            }
        }
        assert_eq!(eroded_soil_prims, 0, "v10 WBVH2 must contain ZERO ErodedBankSoil primitives!");

        // Camera clearance (`terrace` & `waterline`)
        for &(cam_label, cam_pos) in &[("terrace", [449, 395, 1460]), ("waterline", [449, 145, 3109])] {
            for gy in -3..=3 {
                for gx in -6..=6 {
                    let d = normalize_q12_int(gx * 420, gy * 200 + 80, 4096);
                    let (h, _, _) = wbvh2_trace_with_steps_bvhcode_parity(
                        &bundle.wbvh2_words, 0, cam_pos[0], cam_pos[1], cam_pos[2], d[0], d[1], d[2], 768,
                    );
                    assert_eq!(h[0], -1, "v10 {cam_label} camera intrusion t={} mat={}", h[0], h[3] & 0x3FFF);
                }
            }
        }

        // Bank 1 Study outward-winding parity + new stacked leather books hit check
        let mut study_hits = 0usize;
        let mut book_hits = 0usize;
        let mut max_tlas = 0usize;
        let mut max_blas = 0usize;
        for gy in -8..=8 {
            for gx in -12..=12 {
                let d = normalize_q12_int(gx * 240, gy * 150 - 980, 4096);
                let (h, ts, bs) = wbvh2_trace_with_steps_bvhcode_parity(
                    &bundle.wbvh2_words, 1, 0, 305, -140, d[0], d[1], d[2], 4096,
                );
                max_tlas = max_tlas.max(ts);
                max_blas = max_blas.max(bs);
                if h[0] >= 0 {
                    study_hits += 1;
                    let mat = h[3] & 0x3FFF;
                    if mat == V8MaterialId::StudyLeather as i32 || mat == V8MaterialId::StudyPaperFolio as i32 {
                        book_hits += 1;
                    }
                }
            }
        }
        assert!(study_hits >= 40 && book_hits >= 6, "study_hits={study_hits} book_hits={book_hits}");
        assert!(max_tlas < WBVH2_STEP_CAP && max_blas < WBVH2_STEP_CAP);
    }

    #[test]
    #[ignore = "baker utility (M12): writes .wrela-assets/northlight_v10.{wbvh2,wpbr1} from live t=5140 browser_walk.Wrela + CC0 cache"]
    fn bake_northlight_v10_assets_live() {
        use crate::oracle::{Operation, OracleClient};
        use crate::world::World;
        use wrela_host::WrelaHost;

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent().unwrap().parent().unwrap().to_path_buf();
        let cache_dir = std::env::var("WRELA_CC0_CACHE")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap()).join("wrela-cc0-cache"));

        // 1. Bake calibrated `northlight_v10.wpbr1` (512×512, pure dark wet charcoal split-slate + cool wet cobbles!)
        let (_, wpbr_words, wpbr_audit) = load_calibrated_v10_wpbr1_atlas(&cache_dir, 512)
            .expect("load calibrated v10 WPBR1");
        let wpbr_path = root.join(".wrela-assets/northlight_v10.wpbr1");
        std::fs::create_dir_all(wpbr_path.parent().unwrap()).expect("mkdir .wrela-assets");
        let wpbr_bytes: Vec<u8> = wpbr_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&wpbr_path, &wpbr_bytes).expect("write northlight_v10.wpbr1");
        assert_eq!(sha256_hex(&wpbr_bytes), wpbr_audit.sha256);

        // 2. Step live compiled `browser_walk.Wrela` for 5140 ticks & read ALL 4,096 Valley__Cell columns!
        let scans = V7ExternalScans::load_high_poly_from_cache(&cache_dir)
            .expect("load Poly Haven CC0 high-poly scans");
        let bw_path = root.join("cartridges/bench_v2/browser_walk.Wrela");
        let src = std::fs::read(&bw_path).expect("read browser_walk.Wrela");
        let oracle_bin = root.join("spec/.lake/build/bin/wrela-oracle");
        let mut worker = OracleClient::discover(Some(&oracle_bin))
            .expect("discover oracle")
            .spawn_worker()
            .expect("spawn oracle");
        let linked = worker.link_file(&bw_path, &src).expect("link browser_walk");
        assert!(linked.accepted, "browser_walk rejected: {}", linked.metadata);
        let wasm = worker.request(Operation::Inspect, &linked.artifact, "wasm").expect("wasm");
        assert!(wasm.accepted);
        let initial = World::load_checked(&mut worker, &linked.artifact).expect("load_checked");
        let init_bytes = initial.state().to_vec();
        let mut vm = WrelaHost::with_layout(initial.manifest.layout().into())
            .expect("host")
            .instantiate_cartridge(&wasm.artifact, &wasm.metadata, initial.manifest)
            .expect("instantiate");
        vm.state_mut().copy_from_slice(&init_bytes);
        for _ in 0..5140 {
            vm.step_v2(1_000_000_000).expect("step_v2");
        }
        let mut cells = Vec::with_capacity(64 * 64);
        for r in 0..64usize {
            for c in 0..64usize {
                let idx = c + r * 64;
                let rd = |name: &str| vm.read_field::<i32>(name, idx).unwrap();
                cells.push(ValleyCellMicroSample {
                    u: c, v: r,
                    surface_height_q8: rd("surface_height"),
                    water_q8: rd("Valley__water"),
                    shore_grade: rd("Valley__shore_grade"),
                    conifer_duff: rd("Valley__conifer_duff"),
                    wrack_load: rd("wrack_load"),
                    exposed_roots: rd("Valley__exposed_roots"),
                    soil: rd("Valley__soil"),
                    bank_damp: rd("bank_damp"),
                    grass: rd("Valley__grass"),
                    fern: rd("Valley__fern"),
                    sedge: rd("Valley__sedge"),
                    moss: rd("Valley__moss"),
                    alder: rd("Valley__alder"),
                    fir: rd("Valley__fir"),
                    wind_x: rd("Valley__wind_x"),
                    wind_z: rd("Valley__wind_z"),
                    reed_bend: rd("reed_bend"),
                    crown_dna: rd("Valley__crown_dna"),
                    bud_export_meta: rd("Valley__bud_export_meta"),
                });
            }
        }

        // 3. Bake `northlight_v10.wbvh2`
        let bundle = build_northlight_v10_wbvh2(&cells, Some(&scans), 0x42A1_0010)
            .expect("build northlight_v10 WBVH2");
        let audit = validate_wbvh2(&bundle.wbvh2_words).expect("validate v10 WBVH2");
        assert_eq!(audit.sha256, bundle.wbvh2_audit.sha256);

        let out_path = root.join(".wrela-assets/northlight_v10.wbvh2");
        let bytes = i32_words_to_le_bytes(&bundle.wbvh2_words);
        std::fs::write(&out_path, &bytes).expect("write northlight_v10.wbvh2");
        assert_eq!(sha256_hex(&bytes), audit.sha256);

        // 4. Camera clearance + sunlit corridor + Bank 0 step-cap audit!
        for &(cam_label, cam_pos) in &[("terrace", [449, 395, 1460]), ("waterline", [449, 145, 3109])] {
            for gy in -4..=4 {
                for gx in -8..=8 {
                    let d = normalize_q12_int(gx * 340, gy * 180 + 60, 4096);
                    let (h, _, _) = wbvh2_trace_with_steps_bvhcode_parity(
                        &bundle.wbvh2_words, 0, cam_pos[0], cam_pos[1], cam_pos[2], d[0], d[1], d[2], 768,
                    );
                    assert_eq!(h[0], -1, "live v10 {cam_label} camera intrusion t={} mat={}", h[0], h[3] & 0x3FFF);
                }
            }
        }
        let live_sampler = ValleySampler64::from_cells(&cells);
        let (ry, rw, _) = live_sampler.sample(0, 4400);
        let sun_d = normalize_q12_int(2360, 1680, 2890);
        let river_sun_occ = wbvh2_occluded(&bundle.wbvh2_words, 0, 0, ry + rw + 96, 4400, sun_d[0], sun_d[1], sun_d[2], 14_000);

        let mut b0_hits = 0usize;
        let mut b0_max_tlas = 0usize;
        let mut b0_max_blas = 0usize;
        for &(origin, y_bias) in &[([449, 145, 3109], -140i64), ([449, 395, 1460], -220i64)] {
            for gy in -10..=10 {
                for gx in -18..=18 {
                    let d = normalize_q12_int(gx * 140 - 320, gy * 95 + y_bias, 4096);
                    let (h, ts, bs) = wbvh2_trace_with_steps_bvhcode_parity(
                        &bundle.wbvh2_words, 0, origin[0], origin[1], origin[2], d[0], d[1], d[2], 38_400,
                    );
                    b0_max_tlas = b0_max_tlas.max(ts);
                    b0_max_blas = b0_max_blas.max(bs);
                    if h[0] >= 0 { b0_hits += 1; }
                }
            }
        }
        assert!(b0_max_tlas < WBVH2_STEP_CAP && b0_max_blas < WBVH2_STEP_CAP);

        let e = &bundle.ecology_stats;
        println!(
            "Baked WPBR1 {}: {} B (slots={}, dim={}), sha256={}",
            wpbr_path.display(), wpbr_audit.total_bytes, wpbr_audit.slot_count, wpbr_audit.tex_dim, wpbr_audit.sha256
        );
        println!(
            "Baked WBVH2 {}: {} B ({} words), nodes={}, prims={} (smooth_tri={}, flat_tri={}, cap={}), insts={}, smooth_aux={}, bank0={}, bank1={}, sha256={}",
            out_path.display(), audit.total_bytes, audit.total_words, audit.node_count, audit.prim_count,
            audit.smooth_tri_prims, audit.tri_prims, audit.capsule_prims, audit.inst_count,
            audit.smooth_count, audit.bank0_root, audit.bank1_root, audit.sha256
        );
        println!(
            "  v10 Rainforest Ecology: standing={} (spruce_a={} fir={} spruce_b={} alder={} snags={}), nurse_logs={}, saplings={}, shrubs={}, conformed_duff={} (grass_blocked={}), sedge={}, ferns={}, cutbanks={}, logjams_deadfall={}, boulders={}, cobbles={}, eff_shoots={}, eff_tris={}",
            e.total_standing_trees, e.old_growth_spruces, e.old_growth_firs, e.second_growth_spruces,
            e.riparian_alders, e.standing_snags, e.fallen_nurse_logs, e.nurse_log_and_gap_saplings,
            e.understory_shrubs, e.conifer_duff_mats, e.grass_blocked_by_canopy_duff,
            e.open_meadow_sedge_carpets, e.sword_ferns, e.eroded_cutbanks, e.river_logjams,
            e.granite_boulders_outcrops, e.current_sorted_cobbles, e.effective_leaves_fronds, e.effective_triangles
        );
        println!(
            "  v10 Audit: river_sun_occ={} (0=direct_sun!), bank0_hits={} (max_tlas={} max_blas={}) [cap={}]",
            river_sun_occ, b0_hits, b0_max_tlas, b0_max_blas, WBVH2_STEP_CAP
        );
    }
}
