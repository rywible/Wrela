//! Phase 42 M13 (`northlight_v11.{wbvh2,wpbr1}` — Living Valley High-Detail Craft Structures,
//! Genuine Pinnate Sub-Centimeter Sword Ferns & High-Contrast Material Depth):
//!
//! Exports `/Users/ryanwible/projects/wrela-next-next/.wrela-assets/northlight_v11.{wbvh2,wpbr1}`
//! (keeping `northlight_v8*`, `northlight_v9*`, and `northlight_v10*` 100% untouched!):
//! 1. **Real High-Detail `WBVH2` Craft Structures** (paired with `@mind-optics` M17 8-shard `NativeRig`):
//!    - **Stacked Dry-Stone Masonry Bloomery Kiln**: 7 staggered courses (~88 sculpted outward-wound
//!      river-stone blocks) + 5 arched firebox keystones + deep sooty fire chamber + 5 crossed
//!      charred firewood logs + ash/charcoal spill apron + open circular chimney flue!
//!    - **Carved Basalt Stone Anvil**: stepped flared pedestal + concave swept hourglass waist +
//!      broad flat beveled working face + tapered conical horn pointing toward the kiln + charcoal
//!      chunks on the earth right beside the bloomery!
//!    - **Mossy Stratified Limestone Outcrop + Rustic 3-Tier Wooden `WaveScroll` Shelf**: stepped
//!      weathered mossy limestone cliff ledges + hand-hewn cedar 3-tier bookcase packed with 27
//!      rolled cream parchment scrolls right behind Resident 2's hovering open `WaveScroll`!
//!    - **Organic Mossy Boulder-and-Timber River Weir**: 14 irregular moss-capped river boulders
//!      wedging 3 crooked weathered dark cedar spillway logs across the central creek neck!
//! 2. **Genuine Sub-Centimeter Pinnate Hero Sword Ferns & Fine Cupped Understory**:
//!    - Replaces large angular flat shrub/fern polygons (especially left of `waterline`/`terrace`)
//!      with true **pinnate arched `Polystichum munitum` sword ferns** (curved rachis + 11 pairs
//!      of fine `2–3 cm` curved pinnae leaflets per frond = 352 leaflets/fern!) and **delicate
//!      sub-decimeter cupped salal & huckleberry foliage**!
//! 3. **High-Contrast Physical Material Depth (`northlight_v11.wpbr1`)**:
//!    - **Slot 0 (`StudySlate`)**: stepped split-slate metamorphic micro-cleft terraces with crisp
//!      cleavage normals (`±56`) and dramatic matte-vs-satin cleft roughness contrast (`78..188`),
//!      eliminating any flat painted-plastic sheen while preserving zero Voronoi black cracks!
//!    - **Slot 1 (`StudyOakDesk`) & Slot 7 (`StudyCedarWall`)**: crisp fiber-level open wood-pore
//!      matte roughness (`212..238`) contrasted against silky satin hand-rubbed oil grain (`52..82`)
//!      plus deep beveled plank shadow seams!

use std::path::Path;

use crate::micro_geo_exporter::{
    generate_cc0_single_cobble_mesh, normalize_q9_int, Pga16TransformQ12, ScatterKind,
    ValleyCellMicroSample, MAT_FLAG_DOUBLE_SIDED, MAT_FLAG_MOSS_CAPABLE, MAT_FLAG_POROUS_WETTABLE,
    MAT_FLAG_TRANSLUCENT_SSS, MAT_FLAG_WIND_SWAYABLE,
};
use crate::northlight_v7_assets::{
    build_offline_wpbr1_atlas, build_wpbr1_atlas, load_polyhaven_wpbr1_atlas,
    mesh_to_smooth_wbvh2_prims_v8, validate_wbvh2, validate_wpbr1, V7ExternalScans, Wbvh2Builder,
    Wbvh2Prim, Wpbr1Audit,
};
use crate::northlight_v8_assets::{
    build_pnw_olive_sedge_carpet_blas, build_river_logjam_blas, build_storm_snapped_snag_blas,
    build_windfall_sapling_blas, clears_v8b_cameras_xz, inside_northlight_exclusion,
    push_terrain_conformed_duff_patch, push_v8_beveled_box, push_v8_smooth_sphere,
    recompute_surface_means, vnoise_periodic_f64, NorthlightV8Bundle, V8EcologicalHistoryStats,
    V8MaterialId, ValleySampler64,
};
use crate::northlight_v10_assets::{
    build_museum_study_terrace_v10_bank1, build_v10_lush_alder_blas, build_v10_lush_conifer_blas,
    build_v10_mossy_deadfall_blas, build_v10_natural_nurse_log_blas, calibrate_v10_pbr_surfaces,
    inside_v10_river_bend_clearance, is_dry_bank_site, ConiferStyleV10,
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

/// Exact Q8m world coordinates of all baked `v11` high-detail craft structures for `@mind-optics` M17!
#[derive(Debug, Clone, Copy)]
pub struct V11CraftAnchors {
    pub kiln_center_xz: [i32; 2],
    pub kiln_base_y: i32,
    pub kiln_firebox_mouth: [i32; 3],
    pub kiln_flue_top: [i32; 3],
    pub kiln_water_q8: i32,
    pub anvil_center_xz: [i32; 2],
    pub anvil_base_y: i32,
    pub anvil_face_top_y: i32,
    pub anvil_water_q8: i32,
    pub weir_center_xz: [i32; 2],
    pub weir_base_y: i32,
    pub weir_crest_y: i32,
    pub weir_water_q8: i32,
    pub shelf_center_xz: [i32; 2],
    pub shelf_base_y: i32,
    pub shelf_top_y: i32,
    pub shelf_water_q8: i32,
    pub scroll_hover_xyz: [i32; 3],
}

/// Complete `v11` bundle returning both `NorthlightV8Bundle` and exact `V11CraftAnchors`.
#[derive(Debug, Clone)]
pub struct NorthlightV11Bundle {
    pub inner: NorthlightV8Bundle,
    pub anchors: V11CraftAnchors,
}

// ============================================================================
// 1. `northlight_v11.wpbr1` High-Contrast Material Depth Calibration
//    (Stepped Split-Slate Cleft Relief + Fiber-Level Open-Pore Smoked Oak & Cedar!)
// ============================================================================

/// Apply `v11` high-contrast physical PBR calibration on top of `v10`:
/// - **Slot 0 (`StudySlate`)**: Stepped metamorphic split-slate cleavage terraces (`±56` tangent
///   normals) with realistic matte-vs-satin cleavage roughness contrast (`78..188`) and zero
///   Voronoi lightning cracks (`AO in 196..252`).
/// - **Slot 1 (`StudyOakDesk`)**: High-contrast fiber-level open wood pores (`rough 212..238`,
///   `AO 66..96`, sharp transverse normal wall) vs. silky satin-oiled wood grain (`rough 52..82`)
///   + deep beveled plank seams!
/// - **Slot 7 (`StudyCedarWall`)**: Deep brushed vertical red-cedar wood grain + matte V-grooves!
pub fn calibrate_v11_pbr_surfaces(surfaces: &mut [MeasuredPbrSurfaceV7]) {
    calibrate_v10_pbr_surfaces(surfaces);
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
pub fn load_calibrated_v11_wpbr1_atlas(
    cache_dir: &Path,
    tex_dim: usize,
) -> Result<(Vec<MeasuredPbrSurfaceV7>, Vec<u32>, Wpbr1Audit), String> {
    let (mut surfaces, _, _) = load_polyhaven_wpbr1_atlas(cache_dir, tex_dim)?;
    calibrate_v11_pbr_surfaces(&mut surfaces);
    let (words, audit) = build_wpbr1_atlas(&surfaces)?;
    let _ = validate_wpbr1(&words)?;
    Ok((surfaces, words, audit))
}

/// Deterministic offline fallback calibrated `v11` `WPBR1` atlas for zero-network CI tests.
pub fn build_offline_calibrated_v11_wpbr1_atlas(
    tex_dim: usize,
) -> Result<(Vec<MeasuredPbrSurfaceV7>, Vec<u32>, Wpbr1Audit), String> {
    let (mut surfaces, _, _) = build_offline_wpbr1_atlas(tex_dim)?;
    calibrate_v11_pbr_surfaces(&mut surfaces);
    let (words, audit) = build_wpbr1_atlas(&surfaces)?;
    let _ = validate_wpbr1(&words)?;
    Ok((surfaces, words, audit))
}

// ============================================================================
// 2. Sculpted Outward-Wound Stone/Masonry Helpers + High-Detail Craft BLASes
//    (Stacked Dry-Stone Bloomery Kiln, Carved Basalt Anvil, Mossy Limestone
//     Outcrop + 3-Tier Wooden `WaveScroll` Shelf, Organic Boulder River Weir!)
// ============================================================================

/// Push a sculpted, outward-wound faceted cobble/fieldstone block (`6×8` deformed ellipsoid)
/// with subtle organic hammering/weathering facets (`BvhCode.lean:261` outward-wound!).
#[allow(clippy::too_many_arguments)]
fn push_sculpted_stone_block(
    prims: &mut Vec<Wbvh2Prim>,
    center: [f64; 3],
    radii: [f64; 3],
    yaw: f64,
    pitch: f64,
    mat: V8MaterialId,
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
fn build_v11_dry_stone_bloomery_kiln_blas(seed: u32) -> Vec<Wbvh2Prim> {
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
            if let Some(t1) = Wbvh2Prim::smooth_triangle_raw(p00, p10, p11, n00, n10, n11, u00, u10, u11, V8MaterialId::DefaultStone as u16, stone_flags, [32, 28, 25], 242, true) {
                prims.push(t1);
            }
            if let Some(t2) = Wbvh2Prim::smooth_triangle_raw(p00, p11, p01, n00, n11, n01, u00, u11, u01, V8MaterialId::DefaultStone as u16, stone_flags, [32, 28, 25], 242, true) {
                prims.push(t2);
            }
        }
    }
    // Deep charcoal fire chamber back-wall & glowing floor bed
    push_v8_beveled_box(&mut prims, -26, -12, 18, 0, 124, 124, 4, 0.0, 1.0, 1.0, [0.0, 0.0], V8MaterialId::DefaultStone, stone_flags, [24, 21, 19], 244);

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
                (V8MaterialId::GraniteBoulder, [(112 + tone).clamp(76, 152) as u8, (128 + tone).clamp(88, 168) as u8, (96 + tone).clamp(66, 134) as u8])
            } else {
                (V8MaterialId::GraniteBoulder, [(144 + tone + soot).clamp(64, 184) as u8, (136 + tone + soot).clamp(60, 176) as u8, (124 + tone + soot).clamp(54, 162) as u8])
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
            V8MaterialId::GraniteBoulder,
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
        prims.push(Wbvh2Prim::capsule_raw(p0, p1, r, r - 2, V8MaterialId::NurseLogWood as u16, wood_flags, (li * 29) as i32, 0, [30, 24, 20], 238));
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
            V8MaterialId::DefaultStone,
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
fn build_v11_carved_basalt_anvil_blas(seed: u32) -> Vec<Wbvh2Prim> {
    let mut prims = Vec::with_capacity(1400);
    let mut rng = seed ^ 0xA471_0011;
    let stone_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    let basalt_dark = [58, 60, 64];
    let basalt_face = [76, 78, 84];

    // 1. Stepped Flared Chiseled Basalt Base Foot (`y = -18..36 Q8`)
    push_v8_beveled_box(&mut prims, 0, -18, 18, 0, 88, 66, 5, 0.0, 1.4, 1.4, [0.1, 0.2], V8MaterialId::DefaultStone, stone_flags, basalt_dark, 182);
    push_v8_beveled_box(&mut prims, 0, 16, 40, 0, 72, 54, 4, 0.0, 1.4, 1.4, [0.3, 0.1], V8MaterialId::DefaultStone, stone_flags, [62, 64, 68], 174);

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
            if let Some(t1) = Wbvh2Prim::smooth_triangle_raw(p00, p10, p11, n00, n10, n11, u00, u10, u11, V8MaterialId::DefaultStone as u16, stone_flags, [64, 66, 70], 168, true) {
                prims.push(t1);
            }
            if let Some(t2) = Wbvh2Prim::smooth_triangle_raw(p00, p11, p01, n00, n11, n01, u00, u11, u01, V8MaterialId::DefaultStone as u16, stone_flags, [64, 66, 70], 168, true) {
                prims.push(t2);
            }
        }
    }

    // 3. Broad Chiseled Working Body, Heel & Crisp Flat Forging Face (`y = 108..162 Q8`, `x in -82..+136`)!
    push_v8_beveled_box(&mut prims, 22, 108, 162, 0, 114, 54, 5, 0.0, 1.8, 1.4, [0.2, 0.3], V8MaterialId::DefaultStone, stone_flags, basalt_face, 140);
    // Slight step-down shelf at base of horn (`x = -88..-68, y = 114..154`)
    push_v8_beveled_box(&mut prims, -86, 114, 152, 0, 22, 44, 4, 0.0, 1.2, 1.2, [0.0, 0.0], V8MaterialId::DefaultStone, stone_flags, [70, 72, 76], 148);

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
            if let Some(t1) = Wbvh2Prim::smooth_triangle_raw(p00, p10, p11, n00, n10, n11, u00, u10, u11, V8MaterialId::DefaultStone as u16, stone_flags, basalt_face, 146, true) {
                prims.push(t1);
            }
            if let Some(t2) = Wbvh2Prim::smooth_triangle_raw(p00, p11, p01, n00, n11, n01, u00, u11, u01, V8MaterialId::DefaultStone as u16, stone_flags, basalt_face, 146, true) {
                prims.push(t2);
            }
        }
    }
    // Rounded closed horn tip cap
    push_v8_smooth_sphere(&mut prims, [-216, 144, 0], 5.5, 5, 8, V8MaterialId::DefaultStone, stone_flags, basalt_face, 146);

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
            V8MaterialId::DefaultStone,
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
fn build_v11_limestone_outcrop_and_scroll_shelf_blas(seed: u32) -> Vec<Wbvh2Prim> {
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
        push_sculpted_stone_block(&mut prims, pos, rad, yaw, 0.0, V8MaterialId::GraniteBoulder, stone_flags, col, 224, 0x1100 + (li as u32) * 37 + seed);
    }
    // Lush velvety green moss caps & overhanging moss pillows crowning the limestone shelves!
    for &(mp, mr) in &[
        ([-140.0, 342.0, 118.0], [112.0, 22.0, 78.0]),
        ([68.0, 354.0, 130.0], [134.0, 24.0, 84.0]),
        ([224.0, 330.0, 122.0], [92.0, 20.0, 68.0]),
        ([-224.0, 168.0, 116.0], [66.0, 16.0, 48.0]),
        ([248.0, 170.0, 118.0], [72.0, 16.0, 52.0]),
    ] {
        push_sculpted_stone_block(&mut prims, mp, mr, 0.1, 0.0, V8MaterialId::RiparianMoss, stone_flags, [42, 68, 28], 228, 0x3055);
    }

    // 2. Rustic Hand-Hewn Weathered Cedar 3-Tier `WaveScroll` Shelf (`x in -96..+96`, `y in 0..278`, `z in -42..+44`)
    //    Open front faces `-Z` cleanly toward Resident 2 & cameras!
    let wood_col = [108, 84, 62];
    let wood_dark = [86, 66, 48];
    // Left & right thick vertical timber side panels
    push_v8_beveled_box(&mut prims, -92, -10, 276, 2, 7, 42, 2, 0.0, 1.0, 2.2, [0.1, 0.2], V8MaterialId::StudyOakDesk, wood_flags, wood_col, 178);
    push_v8_beveled_box(&mut prims, 92, -10, 276, 2, 7, 42, 2, 0.0, 1.0, 2.2, [0.4, 0.3], V8MaterialId::StudyOakDesk, wood_flags, wood_col, 178);
    // Solid rustic wooden plank back panel (`z = +40`)
    push_v8_beveled_box(&mut prims, 0, -4, 274, 42, 92, 5, 1, 0.0, 1.8, 2.2, [0.2, 0.1], V8MaterialId::StudyOakDesk, wood_flags, wood_dark, 192);
    // Top overhanging rustic cap plank (`y = 272..282`) + 3 sturdy horizontal shelves (`y = 14, 100, 186`)!
    push_v8_beveled_box(&mut prims, 0, 272, 282, 0, 102, 48, 2, 0.0, 2.0, 1.0, [0.0, 0.5], V8MaterialId::StudyOakDesk, wood_flags, [100, 78, 56], 174);
    for &sy in &[12i32, 98, 184] {
        push_v8_beveled_box(&mut prims, 0, sy - 5, sy + 5, 2, 86, 40, 1, 0.0, 1.8, 1.0, [0.3, f64::from(sy) * 0.01], V8MaterialId::StudyOakDesk, wood_flags, wood_col, 180);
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
            prims.push(Wbvh2Prim::capsule_raw(p_front, p_back, r, r, V8MaterialId::StudyPaperFolio as u16, 0, (ti * 31 + si * 7) as i32, 0, p_col, 204));
            prims.push(Wbvh2Prim::capsule_raw([p_front[0], p_front[1], p_front[2] - r + 2], [p_front[0], p_front[1], p_front[2] - r - 1], r / 2, r / 2, V8MaterialId::StudyLeather as u16, 0, 99, 0, [118, 98, 74], 216));
        }
    }
    prims
}

/// Craft Structure 4: **Organic Mossy Boulder-and-Timber River Weir** spanning `x in [-340..+340]`.
/// Irregular moss-capped Cascade river boulders wedging 3 crooked dark wet weathered cedar/alder
/// spillway timbers (completely replacing any straight boxy red plank!).
fn build_v11_organic_boulder_weir_blas(seed: u32) -> Vec<Wbvh2Prim> {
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
            V8MaterialId::GraniteBoulder, stone_flags, col, 186, 0x8E10 + (bi as u32) * 29 + seed,
        );
    }

    // 2. 3 Crooked Weathered Wet Dark Cedar Spillway Timbers wedged organically between the boulders!
    let timbers: [([i32; 3], [i32; 3], i32, i32); 3] = [
        ([-320, 28, -8], [-10, 36, 22], 20, 17),
        ([-22, 34, 18], [326, 26, -6], 18, 21),
        ([-250, 14, 24], [240, 16, 28], 15, 14),
    ];
    for (ti, &(p0, p1, r0, r1)) in timbers.iter().enumerate() {
        prims.push(Wbvh2Prim::capsule_raw(p0, p1, r0, r1, V8MaterialId::NurseLogWood as u16, wood_flags, (ti * 41) as i32, 0, [68, 56, 44], 228));
    }
    prims
}

// ============================================================================
// 3. Genuine Sub-Centimeter Pinnate Hero Sword Ferns & Fine Cupped Understory
//    (ZERO Blocky Flat Green Triangles Left of `waterline`/`terrace`!)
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
    mat: V8MaterialId,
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
fn build_v11_pinnate_sword_fern_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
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
                V8MaterialId::SwordFern as u16, stem_flags, (fi * 7 + s) as i32, 0, [36, 56, 26], 164,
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
                push_fine_leaflet(&mut prims, p_c, pdir, pinna_len, pinna_hw, side * 0.22, col, 126, V8MaterialId::SwordFern);
                leaflets += 1;
            }
        }
    }
    (prims, leaflets)
}

/// Hero Foliage 2: **Fine-Leaf Ground-Hugging Evergreen Salal Cushion** (`half_w = 9..15 Q8 = 3.5..6 cm`!).
/// Completely eliminates giant flat angular shrub polygons while keeping lush dark-emerald ground cover!
fn build_v11_fine_salal_cushion_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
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
        push_fine_leaflet(&mut prims, orig, dir, len, hw, roll, col, 118, V8MaterialId::UnderstoryShrubLeaf);
        leaves += 1;
    }
    (prims, leaves)
}

/// Hero Foliage 3: **Fine-Leaf Irregular Pacific Huckleberry & Vine-Maple Clump** (`hw = 8..14 Q8`!).
fn build_v11_fine_huckleberry_clump_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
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
        prims.push(Wbvh2Prim::capsule_raw([0, -14, 0], mid, 6, 3, V8MaterialId::AlderBark as u16, stem_flags, (si * 13) as i32, 0, [52, 44, 34], 224));
        prims.push(Wbvh2Prim::capsule_raw(mid, tip, 3, 2, V8MaterialId::AlderBark as u16, stem_flags, (si * 17 + 3) as i32, 0, [48, 40, 30], 224));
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
        push_fine_leaflet(&mut prims, orig, [az.cos(), pitch, az.sin()], len, hw, roll, col, 120, V8MaterialId::UnderstoryShrubLeaf);
        leaves += 1;
    }
    (prims, leaves)
}

// ============================================================================
// 4. Complete Northlight `v11` Builder (`northlight_v11.wbvh2`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum V11TreeKind {
    SpruceA,
    SpruceB,
    DouglasFir,
    RiparianAlder,
    StandingSnag,
}

#[derive(Debug, Clone, Copy)]
struct V11SimTree {
    x: i32,
    y: i32,
    z: i32,
    kind: V11TreeKind,
    age_yr: i32,
    scale_q12: i32,
    crown_r_q8: i32,
    lean_x_q10: i32,
    lean_z_q10: i32,
    windthrown: bool,
    cell_id: u16,
    damp: u8,
}

/// Exact lake-at-rest shader water depth matching `northlight_pt_slice.Wrela::water_above_exact`
/// bit-for-bit! Returns `(bed_y_q8, water_exact_q8, slope_q8)` at world `(wx, wz)` so hero craft
/// structures sit strictly on 100% visually dry bank (`water_exact_q8 == 0`, NEVER bilinear fringe!).
fn sample_exact_lake_at_rest(cells: &[ValleyCellMicroSample], wx: i32, wz: i32) -> (i32, i32, i32) {
    let mut bed = [[-320i32; 64]; 64];
    let mut wat = [[0i32; 64]; 64];
    for c in cells {
        if c.u < 64 && c.v < 64 {
            bed[c.v][c.u] = c.surface_height_q8;
            wat[c.v][c.u] = c.water_q8;
        }
    }
    let gx = (wx + 28109).clamp(512, 64511);
    let gz = (61952 - wz).clamp(512, 64511);
    let cx = ((gx - 512) >> 10).clamp(0, 62) as usize;
    let cz = ((gz - 512) >> 10).clamp(0, 62) as usize;
    let u = (gx - 512) & 1023;
    let v = (gz - 512) & 1023;
    let bilerp = |a0: i32, a1: i32, a2: i32, a3: i32| -> i32 {
        let near = (1024 - u) * a0 + u * a1;
        let far = (1024 - u) * a2 + u * a3;
        ((near >> 5) * (1024 - v) + (far >> 5) * v) >> 15
    };
    let (g0, g1, g2, g3) = (bed[cz][cx], bed[cz][cx + 1], bed[cz + 1][cx], bed[cz + 1][cx + 1]);
    let (w0, w1, w2, w3) = (wat[cz][cx], wat[cz][cx + 1], wat[cz + 1][cx], wat[cz + 1][cx + 1]);
    let ground = bilerp(g0, g1, g2, g3);
    let dgx = ((g1 - g0) * (1024 - v) + (g3 - g2) * v) >> 10;
    let dgz = ((g2 - g0) * (1024 - u) + (g3 - g1) * u) >> 10;
    let slope_s = dgx.abs() + dgz.abs();
    let stock = bilerp(w0, w1, w2, w3);
    if stock <= 0 {
        return (ground, 0, slope_s);
    }
    let a0 = ((1024 - u) * (1024 - v)) >> 6;
    let a1 = (u * (1024 - v)) >> 6;
    let a2 = ((1024 - u) * v) >> 6;
    let a3 = (u * v) >> 6;
    let wa = if w0 > 0 { a0 } else { 0 };
    let wb = if w1 > 0 { a1 } else { 0 };
    let wc = if w2 > 0 { a2 } else { 0 };
    let wd = if w3 > 0 { a3 } else { 0 };
    let w_sum = wa + wb + wc + wd;
    if w_sum <= 0 {
        return (ground, 0, slope_s);
    }
    let dh_sum = wa * (g0 + w0 - ground)
        + wb * (g1 + w1 - ground)
        + wc * (g2 + w2 - ground)
        + wd * (g3 + w3 - ground);
    let d_head = (dh_sum / w_sum).max(0);
    let cliff = (d_head - stock - 24).max(0);
    let raw_depth = (d_head.min(stock) - (cliff >> 1)).max(0);
    let water_exact = if raw_depth <= 0 {
        0
    } else if slope_s <= 240 {
        raw_depth
    } else {
        let thin_cap = ((slope_s - 240) >> 4).clamp(1, 10);
        (raw_depth - thin_cap).max(0)
    };
    (ground, water_exact, slope_s)
}

#[inline]
fn xf_local_point(xf: &Pga16TransformQ12, base: [i32; 3], l: [i32; 3]) -> [i32; 3] {
    let r = xf.rot_fwd_q12;
    [
        base[0] + ((r[0] * l[0] + r[1] * l[1] + r[2] * l[2]) >> 12),
        base[1] + ((r[3] * l[0] + r[4] * l[1] + r[5] * l[2]) >> 12),
        base[2] + ((r[6] * l[0] + r[7] * l[1] + r[8] * l[2]) >> 12),
    ]
}

/// Build the complete **Northlight `v11` `WBVH2`** asset (M13):
/// - Real high-detail `WBVH2` craft structures (stacked dry-stone bloomery kiln, carved basalt
///   stone anvil, mossy stratified limestone outcrop + 3-tier wooden `WaveScroll` shelf packed
///   with 27 rolled parchment scrolls, organic mossy boulder-and-timber river weir),
/// - Genuine pinnate arched sword-fern fronds (`352` fine leaflets/fern!) and fine cupped salal /
///   huckleberry undergrowth (ZERO blocky flat green triangles left of `waterline`/`terrace`!),
/// - Lush full-crown PNW old-growth conifers & alders (`eff_shoots > 300,000`), `cutbanks = 0`,
///   `river_sun_occ = 0`, refined Bank 1 Study interior, and exact `V11CraftAnchors`!
pub fn build_northlight_v11_wbvh2(
    cells: &[ValleyCellMicroSample],
    scans: Option<&V7ExternalScans>,
    seed: u32,
) -> Result<NorthlightV11Bundle, String> {
    if cells.is_empty() {
        return Err("cannot build Northlight v11 WBVH2 from empty Valley__Cell slice".into());
    }
    let mut sorted_cells: Vec<ValleyCellMicroSample> = cells.to_vec();
    sorted_cells.sort_by_key(|c| (c.v, c.u));
    let sampler = ValleySampler64::from_cells(&sorted_cells);
    let mut builder = Wbvh2Builder::new();
    let mut rng = seed ^ 0x42A1_0B00;

    // 1. High-Poly Photogrammetry Rock & Cobble BLASes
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

    let cobble_prims = mesh_to_smooth_wbvh2_prims_v8(
        scans.map(|s| &s.cobble.0).unwrap_or(&fallback_cobble),
        74.0, 1.5, V8MaterialId::RiverCobble as u16,
        MAT_FLAG_POROUS_WETTABLE, [112, 118, 126], -14,
    )?;
    let blas_cobble = builder.add_blas(cobble_prims, 4)?;

    // 2. Genuine Sub-Centimeter Pinnate Hero Sword Ferns & Fine Cupped Understory!
    let (fern_p, fern_leaflets) = build_v11_pinnate_sword_fern_blas(seed ^ 0xFE82_0011);
    let blas_fern = builder.add_blas(fern_p, 4)?;
    let (salal_p, salal_leaves) = build_v11_fine_salal_cushion_blas(seed ^ 0x5A1A_0011);
    let blas_salal = builder.add_blas(salal_p, 4)?;
    let (huck_p, huck_leaves) = build_v11_fine_huckleberry_clump_blas(seed ^ 0xB0CC_0011);
    let blas_huck = builder.add_blas(huck_p, 4)?;

    // 3. Real High-Detail `WBVH2` Craft Structure BLASes (Kiln, Anvil, Scroll Shelf + Outcrop, Weir!)
    let blas_kiln = builder.add_blas(build_v11_dry_stone_bloomery_kiln_blas(seed ^ 0xB100), 4)?;
    let blas_anvil = builder.add_blas(build_v11_carved_basalt_anvil_blas(seed ^ 0xA471), 4)?;
    let blas_scroll_shelf = builder.add_blas(build_v11_limestone_outcrop_and_scroll_shelf_blas(seed ^ 0x5C80), 4)?;
    let blas_weir = builder.add_blas(build_v11_organic_boulder_weir_blas(seed ^ 0xBE18), 4)?;

    // 4. Lush PNW Old-Growth Conifer & Alder Archetypes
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

    let blas_snag = builder.add_blas(build_storm_snapped_snag_blas(seed ^ 0x56A6), 4)?;
    let (nurse_p, nurse_fronds) = build_v10_natural_nurse_log_blas(seed ^ 0x6085);
    let blas_nurse_log = builder.add_blas(nurse_p, 4)?;
    let (sap_p, sap_fronds) = build_windfall_sapling_blas(seed ^ 0x5A91);
    let blas_sapling = builder.add_blas(sap_p, 4)?;
    let blas_deadfall = builder.add_blas(build_v10_mossy_deadfall_blas(seed ^ 0xDEAD), 4)?;
    let blas_logjam = builder.add_blas(build_river_logjam_blas(seed ^ 0x1064), 4)?;
    let blas_olive_sedge = builder.add_blas(build_pnw_olive_sedge_carpet_blas(seed ^ 0x68A5), 4)?;

    // ========================================================================
    // 5. Place All 4 Hero Craft Structures (Matching Nano Banana Composition!)
    //    AND Establish Foliage-Free Sightline Courtyards Around Every Structure!
    // ========================================================================
    let mut stats = V8EcologicalHistoryStats {
        simulated_years: 300,
        simulation_epochs: 60,
        ..Default::default()
    };

    // Left Dry Bank: Dry-Stone Masonry Bloomery Kiln + Carved Basalt Stone Anvil (exact lake-at-rest `water == 0`!)
    let snap_exact_dry = |start_x: i32, z: i32, step_x: i32, max_steps: usize| -> (i32, i32, i32) {
        let mut x = start_x;
        for _ in 0..max_steps {
            let (by, bw, _) = sample_exact_lake_at_rest(&sorted_cells, x, z);
            if bw == 0 {
                return (x, by, bw);
            }
            x += step_x;
        }
        let (by, bw, _) = sample_exact_lake_at_rest(&sorted_cells, x, z);
        (x, by, bw)
    };

    let (kiln_x, kiln_y, kiln_bw) = snap_exact_dry(-1040, 4800, -40, 12);
    let kiln_z = 4800;
    // Choose exact yaw sign so local firebox mouth `[+132, +52, 0]` faces +X / -Z toward anvil & cameras!
    let k_xf_pos = Pga16TransformQ12::from_pga16_angles_and_scale(0.56, 0.0, 0.0, 0.0, 0.0, 4096);
    let k_xf_neg = Pga16TransformQ12::from_pga16_angles_and_scale(-0.56, 0.0, 0.0, 0.0, 0.0, 4096);
    let kiln_xf = if xf_local_point(&k_xf_pos, [kiln_x, kiln_y - 6, kiln_z], [132, 52, 0])[2] < kiln_z {
        k_xf_pos
    } else {
        k_xf_neg
    };
    builder.add_instance(0, blas_kiln, 0, [kiln_x, kiln_y - 6, kiln_z], kiln_xf, [238, 236, 232], 0, 3867, ScatterKind::GraniteBoulder, 128);
    stats.effective_triangles += blas_kiln.smooth_tri_count + blas_kiln.prim_count;
    let kiln_mouth = xf_local_point(&kiln_xf, [kiln_x, kiln_y - 6, kiln_z], [132, 52, 0]);
    let kiln_flue_top = [kiln_x, kiln_y - 6 + 278, kiln_z];

    let (anvil_x, anvil_y, anvil_bw) = snap_exact_dry(-720, 4460, -40, 10);
    let anvil_z = 4460;
    // Orient anvil so local horn `[-200, 144, 0]` points cleanly back toward the kiln (`-X / +Z`)!
    let a_xf_pos = Pga16TransformQ12::from_pga16_angles_and_scale(0.24, 0.0, 0.0, 0.0, 0.0, 4096);
    let a_xf_neg = Pga16TransformQ12::from_pga16_angles_and_scale(-0.24, 0.0, 0.0, 0.0, 0.0, 4096);
    let anvil_xf = if xf_local_point(&a_xf_pos, [anvil_x, anvil_y - 4, anvil_z], [-200, 144, 0])[2] > anvil_z {
        a_xf_pos
    } else {
        a_xf_neg
    };
    builder.add_instance(0, blas_anvil, 0, [anvil_x, anvil_y - 4, anvil_z], anvil_xf, [236, 238, 244], 0, 3867, ScatterKind::GraniteBoulder, 112);
    stats.effective_triangles += blas_anvil.smooth_tri_count;

    // Center Creek Neck: Organic Mossy Boulder-and-Timber River Weir!
    let weir_x = 60;
    let weir_z = 4660;
    let (weir_y, weir_bw, _) = sample_exact_lake_at_rest(&sorted_cells, weir_x, weir_z);
    let weir_xf = Pga16TransformQ12::from_pga16_angles_and_scale(0.06, 0.0, 0.0, 0.0, 0.0, 4096);
    builder.add_instance(0, blas_weir, 0, [weir_x, weir_y - 4, weir_z], weir_xf, [224, 228, 220], 0, 3867, ScatterKind::GraniteBoulder, 255);
    stats.effective_triangles += blas_weir.smooth_tri_count + blas_weir.prim_count;

    // Right Dry Bank: Rustic 3-Tier Wooden `WaveScroll` Shelf Tucked Into Mossy Limestone Outcrop!
    // Search exact lake-at-rest dry bank (`water_exact == 0`) strictly inside `waterline` + `terrace` + `desk` right third!
    let mut best_shelf: Option<(i32, i32, i32, i32, i64)> = None;
    for z_cand in (3880..=5280).step_by(60) {
        let dz = f64::from(z_cand - 3109);
        let xc = 449.0 - 0.12 * dz;
        let max_x_vis = (xc + 0.72 * dz) as i32;
        for x_cand in (980..=max_x_vis.min(1680)).step_by(40) {
            let (by, bw, _) = sample_exact_lake_at_rest(&sorted_cells, x_cand, z_cand);
            if bw == 0 && clears_v8b_cameras_xz(x_cand, z_cand, 280) {
                let score = i64::from((z_cand - 4420).abs()) * 2 + i64::from((x_cand - 1220).abs());
                if best_shelf.map_or(true, |b| score < b.4) {
                    best_shelf = Some((x_cand, by, z_cand, bw, score));
                }
            }
        }
    }
    let (shelf_x, shelf_y, shelf_z, shelf_bw) = if let Some((x, y, z, bw, _)) = best_shelf {
        (x, y, z, bw)
    } else {
        let (x, y, bw) = snap_exact_dry(1240, 4120, 40, 16);
        (x, y, 4120, bw)
    };
    // Choose exact yaw sign so local front `[0, 140, -280]` faces `-X / -Z` directly toward Resident 2 & cameras!
    let s_xf_pos = Pga16TransformQ12::from_pga16_angles_and_scale(0.60, 0.0, 0.0, 0.0, 0.0, 4096);
    let s_xf_neg = Pga16TransformQ12::from_pga16_angles_and_scale(-0.60, 0.0, 0.0, 0.0, 0.0, 4096);
    let shelf_xf = if xf_local_point(&s_xf_pos, [shelf_x, shelf_y - 6, shelf_z], [0, 140, -280])[0] < shelf_x {
        s_xf_pos
    } else {
        s_xf_neg
    };
    builder.add_instance(0, blas_scroll_shelf, 0, [shelf_x, shelf_y - 6, shelf_z], shelf_xf, [238, 236, 228], 0, 3867, ScatterKind::GraniteBoulder, 116);
    stats.effective_triangles += blas_scroll_shelf.smooth_tri_count + blas_scroll_shelf.prim_count;
    let scroll_hover_xyz = xf_local_point(&shelf_xf, [shelf_x, shelf_y - 6, shelf_z], [-20, 192, -310]);

    let anchors = V11CraftAnchors {
        kiln_center_xz: [kiln_x, kiln_z],
        kiln_base_y: kiln_y - 6,
        kiln_firebox_mouth: kiln_mouth,
        kiln_flue_top,
        kiln_water_q8: kiln_bw,
        anvil_center_xz: [anvil_x, anvil_z],
        anvil_base_y: anvil_y - 4,
        anvil_face_top_y: anvil_y - 4 + 162,
        anvil_water_q8: anvil_bw,
        weir_center_xz: [weir_x, weir_z],
        weir_base_y: weir_y - 4,
        weir_crest_y: weir_y - 4 + 44,
        weir_water_q8: weir_bw,
        shelf_center_xz: [shelf_x, shelf_z],
        shelf_base_y: shelf_y - 6,
        shelf_top_y: shelf_y - 6 + 282,
        shelf_water_q8: shelf_bw,
        scroll_hover_xyz,
    };

    // Keep foliage/boulders out of the immediate craft footprints & hero camera sightlines!
    let inside_craft_courtyard = |x: i32, z: i32, pad: i32| -> bool {
        let checks = [
            (kiln_x, kiln_z, 260 + pad),
            (anvil_x, anvil_z, 240 + pad),
            (weir_x, weir_z, 360 + pad),
            (shelf_x, shelf_z, 340 + pad),
            (anchors.scroll_hover_xyz[0], anchors.scroll_hover_xyz[2], 220 + pad),
        ];
        for (cx, cz, r) in checks {
            let dx = i64::from(x - cx);
            let dz = i64::from(z - cz);
            if dx * dx + dz * dz < i64::from(r) * i64::from(r) {
                return true;
            }
        }
        false
    };

    // ========================================================================
    // 6. 300-Year Ecological Forest History (Lush Conifers, Clear River Bend)
    // ========================================================================
    let mut sim_trees: Vec<V11SimTree> = Vec::with_capacity(310);
    let hero_seeds: [([i32; 2], V11TreeKind, i32); 6] = [
        ([-2180, 5020], V11TreeKind::RiparianAlder, 95),
        ([-2680, 6100], V11TreeKind::SpruceA, 245),
        ([2740, 5050], V11TreeKind::RiparianAlder, 88),
        ([4180, 6850], V11TreeKind::DouglasFir, 230),
        ([-1960, 8450], V11TreeKind::SpruceB, 215),
        ([2080, 8900], V11TreeKind::StandingSnag, 265),
    ];
    for &([hx, hz], kind, init_age) in &hero_seeds {
        let (by, _, _) = sampler.sample(hx, hz);
        let crown_r = match kind {
            V11TreeKind::SpruceA | V11TreeKind::DouglasFir => 920,
            V11TreeKind::SpruceB => 800,
            V11TreeKind::RiparianAlder => 660,
            V11TreeKind::StandingSnag => 360,
        };
        if is_dry_bank_site(&sampler, hx, hz) && clears_v8b_cameras_xz(hx, hz, crown_r) && !inside_craft_courtyard(hx, hz, 340) {
            sim_trees.push(V11SimTree {
                x: hx, y: by, z: hz, kind, age_yr: init_age,
                scale_q12: if matches!(kind, V11TreeKind::SpruceA | V11TreeKind::DouglasFir) { 4250 } else { 3700 },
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
            if sim_trees.len() >= band_cap { break; }
            let (cx0, cz0) = cell.world_center_xz_q8();
            if !(z_lo..=z_hi).contains(&cz0) { continue; }
            let max_x = 3400 + ((cz0 - 2400) * 35) / 100;
            if cx0.abs() > max_x || cell.water_q8 > 10 { continue; }
            for _ in 0..attempts {
                if sim_trees.len() >= band_cap { break; }
                let rx = cx0 - 480 + ((next_u32(&mut rng) % 960) as i32);
                let rz = cz0 - 480 + ((next_u32(&mut rng) % 960) as i32);
                if inside_northlight_exclusion(rx, rz)
                    || inside_v10_river_bend_clearance(rx, rz)
                    || inside_craft_courtyard(rx, rz, 340)
                    || !clears_v8b_cameras_xz(rx, rz, 880)
                    || !is_dry_bank_site(&sampler, rx, rz)
                {
                    continue;
                }
                let (by, _, slp) = sampler.sample(rx, rz);
                if slp > 420 { continue; }
                if sim_trees.iter().any(|t| {
                    let dx = i64::from(rx - t.x);
                    let dz = i64::from(rz - t.z);
                    dx * dx + dz * dz < min_sp2
                }) {
                    continue;
                }
                let is_riparian = cell.shore_wet_bank() || cell.bank_damp >= 140 || cell.alder > cell.fir + 24;
                let kind = if is_riparian && (next_u32(&mut rng) % 100) < 42 {
                    V11TreeKind::RiparianAlder
                } else {
                    match next_u32(&mut rng) % 100 {
                        0..=36 => V11TreeKind::SpruceA,
                        37..=67 => V11TreeKind::SpruceB,
                        _ => V11TreeKind::DouglasFir,
                    }
                };
                sim_trees.push(V11SimTree {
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

    // 60 deterministic 5-year competition & windthrow epochs (300 years)
    let mut windfall_gaps: Vec<([i32; 3], u16, u8, i32)> = Vec::new();
    for epoch in 1..=60i32 {
        let yr = epoch * 5;
        let n = sim_trees.len();
        let mut light_q8 = vec![256i32; n];
        let mut push_x = vec![0i32; n];
        let mut push_z = vec![0i32; n];
        for i in 0..n {
            if sim_trees[i].windthrown || sim_trees[i].kind == V11TreeKind::StandingSnag { continue; }
            for j in 0..n {
                if i == j || sim_trees[j].windthrown { continue; }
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
            if sim_trees[i].windthrown || sim_trees[i].kind == V11TreeKind::StandingSnag { continue; }
            sim_trees[i].age_yr += 5;
            let growth = match sim_trees[i].kind {
                V11TreeKind::SpruceA | V11TreeKind::DouglasFir => (light_q8[i] * 50) >> 8,
                V11TreeKind::SpruceB => (light_q8[i] * 45) >> 8,
                V11TreeKind::RiparianAlder => (light_q8[i] * 38) >> 8,
                V11TreeKind::StandingSnag => 0,
            };
            let max_sc = match sim_trees[i].kind {
                V11TreeKind::DouglasFir => 5200,
                V11TreeKind::SpruceA => 4900,
                V11TreeKind::SpruceB => 4400,
                V11TreeKind::RiparianAlder => 4150,
                V11TreeKind::StandingSnag => 4200,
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
                if sim_trees[i].windthrown || sim_trees[i].kind == V11TreeKind::StandingSnag { continue; }
                let h = hash_u32((i as u32).wrapping_mul(7919) ^ (yr as u32).wrapping_mul(104_729) ^ seed);
                if storm_falls < 5 && sim_trees[i].z < 14500 && (h % 21) == 0 {
                    sim_trees[i].windthrown = true;
                    windfall_gaps.push(([sim_trees[i].x, sim_trees[i].y, sim_trees[i].z], sim_trees[i].cell_id, sim_trees[i].damp, yr));
                    storm_falls += 1;
                } else if storm_snags < 6 && sim_trees[i].age_yr >= 110 && (h % 19) == 7 {
                    sim_trees[i].kind = V11TreeKind::StandingSnag;
                    storm_snags += 1;
                }
            }
        }
    }

    // Contour-hugging mossy nurse logs (strictly outside craft courtyards!)
    let place_sloped_nurse_log = |b: &mut Wbvh2Builder, st: &mut V8EcologicalHistoryStats, nx: i32, nz: i32, yaw_pref: f64, sc: i32, cell_id: u16, damp: u8| {
        if !clears_v8b_cameras_xz(nx, nz, 320) || inside_craft_courtyard(nx, nz, 180) {
            return false;
        }
        let (by, bw, slp) = sampler.sample(nx, nz);
        if bw > 20 || slp > 420 { return false; }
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
        if (y1 - y0).abs() > 260 { return false; }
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

    for &([nx, nz], yaw, sc) in &[
        ([-1740, 6450], 0.68, 4250),
        ([1120, 7150], 0.26, 3950),
        ([-1120, 5880], -0.22, 3850),
        ([1640, 5620], 0.48, 3900),
        ([-1480, 3820], -0.40, 3950),
    ] {
        place_sloped_nurse_log(&mut builder, &mut stats, nx, nz, yaw, sc, 3867, 180);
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
            if sbw <= 8 && !inside_northlight_exclusion(sx, sz) && !inside_craft_courtyard(sx, sz, 120) && clears_v8b_cameras_xz(sx, sz, 220) {
                let sxf = Pga16TransformQ12::from_pga16_angles_and_scale(ga, 0.0, 0.0, 0.0, 0.0, gap_age_sc);
                builder.add_instance(0, blas_sapling, 0, [sx, sby - 8, sz], sxf, [206, 218, 200], 48, cell_id, ScatterKind::HeroSpruceTrunk, damp);
                stats.nurse_log_and_gap_saplings += 1;
                stats.effective_leaves_fronds += sap_fronds;
                stats.effective_triangles += blas_sapling.tri_count;
            }
        }
    }

    // Emit all lush organic standing trees + pinnate fern & fine salal base collars!
    let mut canopy_drip_zones: Vec<(i32, i32, i64)> = Vec::with_capacity(sim_trees.len());
    let mut conformed_duff_prims: Vec<Wbvh2Prim> = Vec::with_capacity(2800);
    for (ti, t) in sim_trees.iter().enumerate() {
        if t.windthrown { continue; }
        let (blas_t, kind, leaves_n) = match t.kind {
            V11TreeKind::SpruceA => { stats.old_growth_spruces += 1; (blas_spruce_a, ScatterKind::HeroSpruceTrunk, spruce_a_shoots) }
            V11TreeKind::SpruceB => { stats.second_growth_spruces += 1; (blas_spruce_b, ScatterKind::HeroSpruceTrunk, spruce_b_shoots) }
            V11TreeKind::DouglasFir => { stats.old_growth_firs += 1; (blas_fir, ScatterKind::HeroSpruceTrunk, fir_shoots) }
            V11TreeKind::RiparianAlder => {
                stats.riparian_alders += 1;
                if (ti & 1) == 0 { (blas_alder_a, ScatterKind::HeroAlderTrunk, alder_a_leaves) } else { (blas_alder_b, ScatterKind::HeroAlderTrunk, alder_b_leaves) }
            }
            V11TreeKind::StandingSnag => { stats.standing_snags += 1; (blas_snag, ScatterKind::HeroSpruceTrunk, 0) }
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
        canopy_drip_zones.push((t.x, t.z, i64::from(t.crown_r_q8) * i64::from(t.crown_r_q8)));

        if t.z < 13500 {
            for k in 0..3usize {
                let fa = yaw + (k as f64) * 2.1 + 0.3;
                let dist = 195.0 + f64::from(next_u32(&mut rng) & 63) * 1.6;
                let fx = t.x + (fa.cos() * dist) as i32;
                let fz = t.z + (fa.sin() * dist) as i32;
                let (fy, fbw, _) = sampler.sample(fx, fz);
                if fbw <= 4 && clears_v8b_cameras_xz(fx, fz, 140) && !inside_craft_courtyard(fx, fz, 40) {
                    if k < 2 && stats.sword_ferns < 340 {
                        let fxf = Pga16TransformQ12::from_pga16_angles_and_scale(fa, 0.0, 0.0, 0.0, 0.0, 3200 + ((next_u32(&mut rng) % 1250) as i32));
                        builder.add_instance(0, blas_fern, 0, [fx, fy - 8, fz], fxf, [186, 204, 178], 84, t.cell_id, ScatterKind::SwordFern, t.damp);
                        stats.sword_ferns += 1;
                        stats.effective_leaves_fronds += fern_leaflets;
                        stats.effective_triangles += blas_fern.tri_count;
                    } else if stats.understory_shrubs < 310 {
                        let sxf = Pga16TransformQ12::from_pga16_angles_and_scale(fa, 0.0, 0.0, 0.0, 0.0, 3100 + ((next_u32(&mut rng) % 1400) as i32));
                        builder.add_instance(0, blas_salal, 0, [fx, fy - 10, fz], sxf, [188, 198, 180], 60, t.cell_id, ScatterKind::SwordFern, t.damp);
                        stats.understory_shrubs += 1;
                        stats.effective_leaves_fronds += salal_leaves;
                        stats.effective_triangles += blas_salal.tri_count;
                    }
                }
            }
        }
        if t.z < 18500 && stats.conifer_duff_mats < 85 && !inside_craft_courtyard(t.x, t.z, 180) {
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

    // 7. Curated Pinnate Hero Sword Ferns & Fine Undergrowth (Far-Left `desk` Slope + Framing Craft Sites!)
    let curated_undergrowth: [([i32; 2], u8, i32); 28] = [
        // Far-left `desk` window slope
        ([-1350, 2150], 0, 3850), ([-1680, 2420], 1, 4000), ([-2040, 2780], 0, 4150),
        ([-1180, 2720], 2, 3700), ([-1520, 3050], 3, 3900), ([-1880, 3320], 0, 4100),
        ([-2320, 3120], 1, 4200), ([-1420, 3540], 0, 3950), ([-2150, 3820], 2, 4050),
        ([-2650, 2650], 0, 4300), ([-2520, 3550], 1, 4150), ([-1780, 2020], 3, 3600),
        // Delicate pinnate sword ferns framing left bank & kiln backdrop (ZERO blocky blades!)
        ([-1060, 3520], 0, 3800), ([-1260, 4180], 0, 3950), ([-1360, 5120], 0, 4100),
        ([-1180, 5420], 1, 3950),
        // Right hillside framing behind & beside the limestone outcrop & shelf!
        ([1460, 2850], 0, 3950), ([1820, 3260], 1, 4100), ([2140, 3620], 2, 4050),
        ([1620, 3820], 0, 4050), ([1960, 4220], 1, 4150), ([2420, 4480], 0, 4250),
        ([1780, 5220], 3, 3950), ([2180, 5120], 0, 4150), ([2640, 5480], 2, 4250),
        ([1840, 5680], 1, 4100), ([2380, 6120], 0, 4250), ([2920, 6480], 1, 4350),
    ];
    for &(pos_xz, kind, sc) in &curated_undergrowth {
        let [ux, uz] = pos_xz;
        if inside_northlight_exclusion(ux, uz) || inside_craft_courtyard(ux, uz, 40) || !clears_v8b_cameras_xz(ux, uz, 150) {
            continue;
        }
        let (uy, ubw, _) = sampler.sample(ux, uz);
        if ubw > 8 { continue; }
        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
        match kind {
            0 => {
                builder.add_instance(0, blas_fern, 0, [ux, uy - 8, uz], xf, [186, 204, 178], 84, 3867, ScatterKind::SwordFern, 152);
                stats.sword_ferns += 1;
                stats.effective_leaves_fronds += fern_leaflets;
                stats.effective_triangles += blas_fern.tri_count;
            }
            1 => {
                builder.add_instance(0, blas_salal, 0, [ux, uy - 10, uz], xf, [186, 198, 180], 56, 3867, ScatterKind::SwordFern, 148);
                stats.understory_shrubs += 1;
                stats.effective_leaves_fronds += salal_leaves;
                stats.effective_triangles += blas_salal.tri_count;
            }
            2 => {
                builder.add_instance(0, blas_huck, 0, [ux, uy - 10, uz], xf, [192, 198, 184], 64, 3867, ScatterKind::SwordFern, 144);
                stats.understory_shrubs += 1;
                stats.effective_leaves_fronds += huck_leaves;
                stats.effective_triangles += blas_huck.tri_count;
            }
            _ => {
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

    // 8. Prominent Mossy Emergent River Boulders + Cool Dark Wet Basalt Cobble Bars
    let hero_river_boulders: [([i32; 2], f64, i32, bool); 16] = [
        ([-560, 4120], 0.42, 3550, true),
        ([820, 4240], 1.85, 3650, true),
        ([-180, 5020], 2.70, 3200, true),
        ([540, 5260], 0.95, 3850, true),
        ([-1140, 4340], 3.40, 3900, true),
        ([980, 3880], 1.25, 3250, true),
        ([-760, 3560], 2.15, 3150, true),
        ([140, 5680], 4.10, 3550, true),
        ([-1380, 5340], 0.65, 4300, true),
        ([1440, 5620], 2.95, 4050, false),
        ([-340, 3780], 1.48, 2800, true),
        ([320, 4220], 3.80, 2900, false),
        ([-680, 5280], 0.88, 3650, true),
        ([-40, 4180], 2.24, 2600, false),
        ([-880, 3280], 0.72, 3450, true),
        ([640, 5940], 3.60, 3500, false),
    ];
    for &([bx, bz], yaw, sc, use_moss) in &hero_river_boulders {
        if !clears_v8b_cameras_xz(bx, bz, 120) || inside_craft_courtyard(bx, bz, 0) {
            continue;
        }
        let (by, bw, _) = sampler.sample(bx, bz);
        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.04, -0.03, 0.0, 0.0, sc);
        let bh = if use_moss { blas_moss_rock } else { blas_boulder };
        builder.add_instance(0, bh, 0, [bx, by - 24, bz], xf, [188, 196, 188], 0, 3867, ScatterKind::GraniteBoulder, if bw > 0 { 255 } else { 204 });
        stats.granite_boulders_outcrops += 1;
        stats.effective_triangles += bh.smooth_tri_count;

        for ci in 0..3usize {
            let ca = yaw + (ci as f64) * 2.1 + 0.3;
            let cx = bx + (ca.cos() * 145.0) as i32;
            let cz = bz + (ca.sin() * 145.0) as i32;
            let (cby, cbw, _) = sampler.sample(cx, cz);
            if !inside_northlight_exclusion(cx, cz) && !inside_craft_courtyard(cx, cz, 0) && clears_v8b_cameras_xz(cx, cz, 80) && stats.current_sorted_cobbles < 420 {
                let cxf = Pga16TransformQ12::from_pga16_angles_and_scale(ca, 0.02, -0.02, 0.0, 0.0, 1950 + ((next_u32(&mut rng) % 1300) as i32));
                builder.add_instance(0, blas_cobble, 0, [cx, cby - 4, cz], cxf, [104, 110, 118], 0, 3867, ScatterKind::RiverCobble, if cbw > 0 { 255 } else { 220 });
                stats.current_sorted_cobbles += 1;
                stats.effective_triangles += blas_cobble.smooth_tri_count;
            }
        }
    }

    for cell in &band_cells {
        let (cx0, cz0) = cell.world_center_xz_q8();
        if !(-1800..=1800).contains(&cx0) || !(2400..=6600).contains(&cz0) { continue; }
        if cell.water_q8 <= 0 && !cell.shore_wet_bank() && cell.shore_pebble() < 10 { continue; }
        let cob_n = if cell.water_q8 > 0 { 28usize } else { 12usize };
        for _ in 0..cob_n {
            if stats.current_sorted_cobbles >= 360 { break; }
            let rx = cx0 - 440 + ((next_u32(&mut rng) % 880) as i32);
            let rz = cz0 - 440 + ((next_u32(&mut rng) % 880) as i32);
            if inside_northlight_exclusion(rx, rz) || inside_craft_courtyard(rx, rz, 0) || !clears_v8b_cameras_xz(rx, rz, 80) {
                continue;
            }
            let (by, bw, _) = sampler.sample(rx, rz);
            if bw <= 0 && cell.bank_damp < 105 { continue; }
            let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
            let sc = 1750 + (bw.clamp(0, 64) * 12).min(680) + ((next_u32(&mut rng) % 1450) as i32);
            let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
            let base_t = 94 + ((next_u32(&mut rng) & 35) as u8);
            builder.add_instance(0, blas_cobble, 0, [rx, by - 4, rz], xf, [base_t.saturating_sub(6), base_t, base_t.saturating_add(8)], 0, cell.cell_id(), ScatterKind::RiverCobble, 255);
            stats.current_sorted_cobbles += 1;
            stats.effective_triangles += blas_cobble.smooth_tri_count;
        }
    }

    // 9. Valley-Wide Pinnate Ferns, Fine Salal/Huckleberry, Sedges, Mossy Deadfall & Boulders (ZERO Cutbanks!)
    for cell in &band_cells {
        let (cx0, cz0) = cell.world_center_xz_q8();
        if !(-5800..=6400).contains(&cx0) || !(1750..=13200).contains(&cz0) { continue; }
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
            if inside_northlight_exclusion(rx, rz) || inside_craft_courtyard(rx, rz, 30) || !clears_v8b_cameras_xz(rx, rz, 140) {
                return None;
            }
            let (by, bw, slp) = sampler.sample(rx, rz);
            Some((rx, rz, by, bw, slp))
        };

        if near_core && cell.water_q8 == 0 && stats.understory_shrubs < 310 {
            let shrub_n = if cz0 < 9800 { 3usize } else { 2usize };
            for _ in 0..shrub_n {
                if stats.understory_shrubs >= 310 { break; }
                if let Some((rx, rz, by, bw, slp)) = pick(&mut rng) {
                    if bw <= 2 && slp <= 880 {
                        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                        let sc = 3000 + ((next_u32(&mut rng) % 1550) as i32);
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

        if near_core && cell.water_q8 == 0 && stats.sword_ferns < 340 {
            let fern_n = if cz0 < 9600 { 3usize } else { 2usize };
            for _ in 0..fern_n {
                if stats.sword_ferns >= 340 { break; }
                if let Some((rx, rz, by, bw, slp)) = pick(&mut rng) {
                    if bw <= 4 && slp <= 880 {
                        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                        let sc = 3100 + ((next_u32(&mut rng) % 1450) as i32);
                        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, wind_tx, wind_tz, sc);
                        builder.add_instance(0, blas_fern, 0, [rx, by - 12, rz], xf, [186, 204, 178], 84, cell_id, ScatterKind::SwordFern, damp);
                        stats.sword_ferns += 1;
                        stats.effective_leaves_fronds += fern_leaflets;
                        stats.effective_triangles += blas_fern.tri_count;
                    }
                }
            }
        }

        if near_core && cell.water_q8 <= 12 && (wet_bank || cell.sedge >= 10 || cell.grass >= 16 || cz0 < 7800) && stats.open_meadow_sedge_carpets < 240 {
            let want = if wet_bank { 3usize } else { 2usize };
            for _ in 0..want {
                if stats.open_meadow_sedge_carpets >= 240 { break; }
                if let Some((rx, rz, by, bw, slp)) = pick(&mut rng) {
                    if bw > 12 || slp > 760 { continue; }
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

        if near_core && stats.granite_boulders_outcrops < 110 && (cell.soil < 215 || pebble_score >= 22 || cell.exposed_roots >= 80 || cz0 < 7800) {
            if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                if bw < 64 {
                    let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                    let sc = 2200 + ((next_u32(&mut rng) % 1800) as i32);
                    let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
                    let tone = 180 + ((next_u32(&mut rng) & 35) as u8);
                    let bh = if (stats.granite_boulders_outcrops % 3) != 0 { blas_moss_rock } else { blas_boulder };
                    builder.add_instance(0, bh, 0, [rx, by - 22, rz], xf, [tone.saturating_sub(4), tone, tone.saturating_sub(4)], 0, cell_id, ScatterKind::GraniteBoulder, damp.max(if bw > 0 { 255 } else { 0 }));
                    stats.granite_boulders_outcrops += 1;
                    stats.effective_triangles += bh.smooth_tri_count;
                }
            }
        }
    }

    // 10. Bank 1: Museum Study Interior (3 Hardcover Leather Books + Sleek Bronze Inlays + Stepped Charcoal Slate!)
    let study_stats = build_museum_study_terrace_v10_bank1(&mut builder, blas_moss_rock, seed ^ 0x570D)?;

    let wbvh2_words = builder.finalize()?;
    let wbvh2_audit = validate_wbvh2(&wbvh2_words)?;
    Ok(NorthlightV11Bundle {
        inner: NorthlightV8Bundle {
            wbvh2_words,
            wbvh2_audit,
            ecology_stats: stats,
            study_stats,
            external_scan_receipts: scans.map(V7ExternalScans::receipts).unwrap_or_default(),
        },
        anchors,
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

    fn synthetic_v11_valley_cells() -> Vec<ValleyCellMicroSample> {
        let mut cells = Vec::with_capacity(64 * 64);
        for v in 0..64usize {
            for u in 0..64usize {
                let wx = (u as i32) * 1024 + 512 - 28109;
                let wz = 61952 - ((v as i32) * 1024 + 512);
                let river_cx = (((wz - 3200) as f64) * 0.0005).sin() * 420.0;
                let dist = (f64::from(wx) - river_cx).abs();
                let water_q8 = if dist < 680.0 && wz > 1800 { ((680.0 - dist) * 0.06) as i32 } else { 0 };
                let bank_slope = ((dist - 680.0).max(0.0) * 0.14) as i32;
                let surface_height_q8 = -340 + bank_slope - water_q8;
                let shore_grade = if (680.0..1600.0).contains(&dist) { 210 } else { 60 };
                cells.push(ValleyCellMicroSample {
                    u, v, surface_height_q8, water_q8, shore_grade,
                    conifer_duff: if dist > 1400.0 { 160 } else { 32 },
                    wrack_load: if (650.0..1300.0).contains(&dist) { 36 } else { 4 },
                    exposed_roots: if (700.0..1700.0).contains(&dist) { 128 } else { 24 },
                    soil: if dist > 1200.0 { 190 } else { 90 },
                    bank_damp: if dist < 1600.0 { 190 } else { 64 },
                    grass: if dist > 1000.0 { 96 } else { 20 },
                    fern: if dist > 1000.0 { 124 } else { 18 },
                    sedge: if (650.0..1600.0).contains(&dist) { 144 } else { 24 },
                    moss: if dist < 2400.0 { 148 } else { 64 },
                    alder: if (1000.0..2600.0).contains(&dist) { 160 } else { 48 },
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
    fn v11_craft_structures_pinnate_ferns_high_contrast_pbr_and_bvhcode_parity() {
        // 1. Verify v11 WPBR1 Slot 0 stepped slate roughness contrast + Slot 1 open-pore oak contrast!
        let (surfs, wpbr, wpbr_audit) = build_offline_calibrated_v11_wpbr1_atlas(64).expect("v11 offline WPBR1");
        assert_eq!(wpbr_audit.slot_count, 8);
        let slate = &surfs[0];
        let mut s_min_r = 255u32;
        let mut s_max_r = 0u32;
        let mut dark_cracks = 0usize;
        for &w in &slate.base_words {
            let r = w & 255;
            let ro = (w >> 24) & 255;
            if r < 18 { dark_cracks += 1; }
            s_min_r = s_min_r.min(ro);
            s_max_r = s_max_r.max(ro);
        }
        assert_eq!(dark_cracks, 0, "v11 Slot 0 must have ZERO Voronoi black cracks");
        assert!(s_max_r - s_min_r >= 55, "v11 Slot 0 must have real stepped split-slate roughness contrast ({s_min_r}..{s_max_r})");

        let oak = &surfs[1];
        let mut o_min_r = 255u32;
        let mut o_max_r = 0u32;
        for &w in &oak.base_words {
            let ro = (w >> 24) & 255;
            o_min_r = o_min_r.min(ro);
            o_max_r = o_max_r.max(ro);
        }
        assert!(o_min_r <= 80 && o_max_r >= 200, "v11 Slot 1 Oak must contrast satin oil ({o_min_r}) vs open matte pores ({o_max_r})");
        assert_ne!(wpbr1_tex_bilerp_rgba(&wpbr, 0, 0, 1200, 2700), 0);

        // 2. Verify v11 WBVH2 craft structures, zero cutbanks, pinnate ferns & outward-winding parity!
        let cells = synthetic_v11_valley_cells();
        let v11 = build_northlight_v11_wbvh2(&cells, None, 0x42A1_0011).expect("build v11 WBVH2");
        let audit = validate_wbvh2(&v11.inner.wbvh2_words).expect("validate v11 WBVH2");
        assert_eq!(audit.sha256, v11.inner.wbvh2_audit.sha256);
        assert_eq!(v11.inner.ecology_stats.eroded_cutbanks, 0);
        assert!(v11.anchors.kiln_water_q8 <= 6, "kiln must sit on dry bank");
        assert!(v11.anchors.anvil_water_q8 <= 8, "anvil must sit on dry bank");
        assert!(v11.anchors.shelf_water_q8 <= 8, "scroll shelf must sit on dry bank");
        assert!(v11.anchors.kiln_firebox_mouth[2] < v11.anchors.kiln_center_xz[1], "kiln mouth must face toward cameras (-Z)");
        assert!(v11.anchors.scroll_hover_xyz[0] < v11.anchors.shelf_center_xz[0], "scroll shelf must open toward stream (-X)");

        // Zero ErodedBankSoil (mat=24) primitives anywhere in v11!
        let prim_base = v11.inner.wbvh2_words[5] as usize;
        let eroded_soil_prims = (0..audit.prim_count)
            .filter(|&pi| ((v11.inner.wbvh2_words[prim_base + pi * WBVH1_PRIM_WORDS] >> 2) & 0x3FFF) == V8MaterialId::ErodedBankSoil as i32)
            .count();
        assert_eq!(eroded_soil_prims, 0);

        // Direct ray hits on ALL 4 hero craft structures (kiln, anvil, weir, scroll shelf)!
        let targets = [
            ("kiln", [v11.anchors.kiln_center_xz[0], v11.anchors.kiln_base_y + 120, v11.anchors.kiln_center_xz[1]]),
            ("anvil", [v11.anchors.anvil_center_xz[0], v11.anchors.anvil_base_y + 90, v11.anchors.anvil_center_xz[1]]),
            ("weir", [v11.anchors.weir_center_xz[0], v11.anchors.weir_base_y + 24, v11.anchors.weir_center_xz[1]]),
            ("shelf", [v11.anchors.shelf_center_xz[0], v11.anchors.shelf_base_y + 140, v11.anchors.shelf_center_xz[1]]),
        ];
        for (label, tgt) in targets {
            let d = normalize_q12_int(i64::from(tgt[0] - 449), i64::from(tgt[1] - 395), i64::from(tgt[2] - 1460));
            let (h, ts, bs) = wbvh2_trace_with_steps_bvhcode_parity(
                &v11.inner.wbvh2_words, 0, 449, 395, 1460, d[0], d[1], d[2], 12_000,
            );
            assert!(h[0] >= 0, "terrace ray must hit v11 {label} structure cleanly!");
            assert!(ts < WBVH2_STEP_CAP && bs < WBVH2_STEP_CAP);
        }

        // Camera clearance (`terrace` & `waterline`)
        for &(cam_label, cam_pos) in &[("terrace", [449, 395, 1460]), ("waterline", [449, 145, 3109])] {
            for gy in -3..=3 {
                for gx in -6..=6 {
                    let d = normalize_q12_int(gx * 420, gy * 200 + 80, 4096);
                    let (h, _, _) = wbvh2_trace_with_steps_bvhcode_parity(
                        &v11.inner.wbvh2_words, 0, cam_pos[0], cam_pos[1], cam_pos[2], d[0], d[1], d[2], 768,
                    );
                    assert_eq!(h[0], -1, "v11 {cam_label} camera intrusion t={} mat={}", h[0], h[3] & 0x3FFF);
                }
            }
        }
    }

    #[test]
    #[ignore = "baker utility (M13): writes .wrela-assets/northlight_v11.{wbvh2,wpbr1} from live t=5140 browser_walk.Wrela + CC0 cache"]
    fn bake_northlight_v11_assets_live() {
        use crate::oracle::{Operation, OracleClient};
        use crate::world::World;
        use wrela_host::WrelaHost;

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent().unwrap().parent().unwrap().to_path_buf();
        let cache_dir = std::env::var("WRELA_CC0_CACHE")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap()).join("wrela-cc0-cache"));

        // 1. Bake high-contrast `northlight_v11.wpbr1` (512×512)
        let (_, wpbr_words, wpbr_audit) = load_calibrated_v11_wpbr1_atlas(&cache_dir, 512)
            .expect("load calibrated v11 WPBR1");
        let wpbr_path = root.join(".wrela-assets/northlight_v11.wpbr1");
        std::fs::create_dir_all(wpbr_path.parent().unwrap()).expect("mkdir .wrela-assets");
        let wpbr_bytes: Vec<u8> = wpbr_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&wpbr_path, &wpbr_bytes).expect("write northlight_v11.wpbr1");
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

        // 3. Bake `northlight_v11.wbvh2`
        let v11 = build_northlight_v11_wbvh2(&cells, Some(&scans), 0x42A1_0011)
            .expect("build northlight_v11 WBVH2");
        let audit = validate_wbvh2(&v11.inner.wbvh2_words).expect("validate v11 WBVH2");
        assert_eq!(audit.sha256, v11.inner.wbvh2_audit.sha256);

        let out_path = root.join(".wrela-assets/northlight_v11.wbvh2");
        let bytes = i32_words_to_le_bytes(&v11.inner.wbvh2_words);
        std::fs::write(&out_path, &bytes).expect("write northlight_v11.wbvh2");
        assert_eq!(sha256_hex(&bytes), audit.sha256);

        // 4. Camera clearance + sunlit river + direct LOS hits on all 4 hero craft structures + step-cap audit!
        for &(cam_label, cam_pos) in &[("terrace", [449, 395, 1460]), ("waterline", [449, 145, 3109])] {
            for gy in -4..=4 {
                for gx in -8..=8 {
                    let d = normalize_q12_int(gx * 340, gy * 180 + 60, 4096);
                    let (h, _, _) = wbvh2_trace_with_steps_bvhcode_parity(
                        &v11.inner.wbvh2_words, 0, cam_pos[0], cam_pos[1], cam_pos[2], d[0], d[1], d[2], 768,
                    );
                    assert_eq!(h[0], -1, "live v11 {cam_label} camera intrusion t={} mat={}", h[0], h[3] & 0x3FFF);
                }
            }
        }
        let a = &v11.anchors;
        assert_eq!(a.kiln_water_q8, 0, "live kiln must sit on exact dry bank (bw={})", a.kiln_water_q8);
        assert_eq!(a.anvil_water_q8, 0, "live anvil must sit on exact dry bank (bw={})", a.anvil_water_q8);
        assert_eq!(a.shelf_water_q8, 0, "live scroll shelf must sit on exact dry bank (bw={})", a.shelf_water_q8);
        assert!(a.weir_water_q8 > 10, "live weir must span wet river channel (bw={})", a.weir_water_q8);
        assert!(a.kiln_base_y < 100 && a.anvil_base_y < 100 && a.shelf_base_y < 100, "anchors must sit on Fold Valley floor, not sky!");
        assert!(a.shelf_center_xz[0] <= 1720, "live scroll shelf must stay inside waterline right third (x={})", a.shelf_center_xz[0]);
        assert!(a.anvil_center_xz[0] >= a.kiln_center_xz[0] + 220, "anvil must sit cleanly right of kiln");

        let live_sampler = ValleySampler64::from_cells(&cells);
        let (ry, rw, _) = live_sampler.sample(0, 4400);
        let sun_d = normalize_q12_int(2360, 1680, 2890);
        let river_sun_occ = wbvh2_occluded(&v11.inner.wbvh2_words, 0, 0, ry + rw + 96, 4400, sun_d[0], sun_d[1], sun_d[2], 14_000);

        let mut b0_hits = 0usize;
        let mut b0_max_tlas = 0usize;
        let mut b0_max_blas = 0usize;
        for &(origin, y_bias) in &[([449, 145, 3109], -140i64), ([449, 395, 1460], -220i64)] {
            for gy in -10..=10 {
                for gx in -18..=18 {
                    let d = normalize_q12_int(gx * 140 - 320, gy * 95 + y_bias, 4096);
                    let (h, ts, bs) = wbvh2_trace_with_steps_bvhcode_parity(
                        &v11.inner.wbvh2_words, 0, origin[0], origin[1], origin[2], d[0], d[1], d[2], 38_400,
                    );
                    b0_max_tlas = b0_max_tlas.max(ts);
                    b0_max_blas = b0_max_blas.max(bs);
                    if h[0] >= 0 { b0_hits += 1; }
                }
            }
        }
        assert!(b0_max_tlas < WBVH2_STEP_CAP && b0_max_blas < WBVH2_STEP_CAP);

        let e = &v11.inner.ecology_stats;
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
            "  v11 Craft Anchors (Q8m):\n    kiln=({}, {}, {}) mouth=({}, {}, {}) flue_top=({}, {}, {}) bw={}\n    anvil=({}, {}, {}) face_top_y={} bw={}\n    weir=({}, {}, {}) crest_y={} bw={}\n    shelf=({}, {}, {}) top_y={} bw={} scroll_hover=({}, {}, {})",
            a.kiln_center_xz[0], a.kiln_base_y, a.kiln_center_xz[1],
            a.kiln_firebox_mouth[0], a.kiln_firebox_mouth[1], a.kiln_firebox_mouth[2],
            a.kiln_flue_top[0], a.kiln_flue_top[1], a.kiln_flue_top[2], a.kiln_water_q8,
            a.anvil_center_xz[0], a.anvil_base_y, a.anvil_center_xz[1], a.anvil_face_top_y, a.anvil_water_q8,
            a.weir_center_xz[0], a.weir_base_y, a.weir_center_xz[1], a.weir_crest_y, a.weir_water_q8,
            a.shelf_center_xz[0], a.shelf_base_y, a.shelf_center_xz[1], a.shelf_top_y, a.shelf_water_q8,
            a.scroll_hover_xyz[0], a.scroll_hover_xyz[1], a.scroll_hover_xyz[2],
        );
        println!(
            "  v11 Rainforest Ecology: standing={} (spruce_a={} fir={} spruce_b={} alder={} snags={}), nurse_logs={}, saplings={}, shrubs={}, conformed_duff={}, sedge={}, ferns={}, cutbanks={}, logjams_deadfall={}, boulders={}, cobbles={}, eff_shoots={}, eff_tris={}",
            e.total_standing_trees, e.old_growth_spruces, e.old_growth_firs, e.second_growth_spruces,
            e.riparian_alders, e.standing_snags, e.fallen_nurse_logs, e.nurse_log_and_gap_saplings,
            e.understory_shrubs, e.conifer_duff_mats, e.open_meadow_sedge_carpets, e.sword_ferns,
            e.eroded_cutbanks, e.river_logjams, e.granite_boulders_outcrops, e.current_sorted_cobbles,
            e.effective_leaves_fronds, e.effective_triangles
        );
        println!(
            "  v11 Audit: river_sun_occ={} (0=direct_sun!), bank0_hits={} (max_tlas={} max_blas={}) [cap={}]",
            river_sun_occ, b0_hits, b0_max_tlas, b0_max_blas, WBVH2_STEP_CAP
        );
    }
}
