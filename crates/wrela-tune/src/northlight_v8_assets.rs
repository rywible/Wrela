//! Phase 42 M10 (`v8` Photorealism Wave — Simulated 300-Year Multi-Century PNW Forest History
//! + Calibrated `512×512` `WPBR1` PBR Materials + Fine Smooth-Turned Study Architecture):
//!
//! Strictly preserves locked `#447` binary `WBVH2` + `WPBR1` ABIs while upgrading:
//! 1. **Bank 0 (`0–150 m` Fold Valley — 300-Year Simulated Palubicki Forest History)**:
//!    - Pure-integer 60-epoch (`300`-year) botanical competition, asymmetric windthrow, storm-snag
//!      mortality, nurse-log sapling regeneration, canopy drip-line duff exclusion (ZERO bright green
//!      grass touching conifer trunks!), and watershed riverbank undercutting / woody logjams.
//!    - 8 lush, non-stick-cone interlocking botanical BLAS archetypes: 250-yr Old-Growth Sitka Spruce
//!      (flared 5-buttress trunk + 18 overlapping drooping tiers), 220-yr Old-Growth Douglas Fir
//!      (interlocking high-crown umbrella boughs), Second-Growth Spruce, Multi-Stem Leaning Riparian
//!      Alder, Storm-Snapped Dead Standing Snag, Rotting Mossy Nurse Log with Upturned Root Ball &
//!      Saplings Sprouting on its Ridge, Bushy Vine-Maple/Salal Understory Shrub, and Windfall Sapling!
//!    - Deep desaturated Pacific Northwest temperate-rainforest color science (ZERO neon acid-green).
//! 2. **Bank 1 (Fine Architectural Study & Wet Charcoal Slate Terrace)**:
//!    - 100% outward-wound `PRIM_TRI_SMOOTH` (`dot(e1 × e2, n_avg) >= 0`, matching `BvhCode.lean:261`
//!      single-sided backface culling with ZERO culled front walls!).
//!    - Solid closed lathe-turned antique brass architect lamp base + continuous `28`-ring × `16`-seg
//!      cubic-Bezier curved tubular brass gooseneck (`896` smooth tris, ZERO polygonal chopsticks!)
//!      + smooth `48`-seg flared emerald-glass shade + `16×32` warm frosted diffuser at `(-138, 304, 229)`.
//!    - Solid closed lathe-turned brass astrolabe pedestal + `48×12` satin antique brass armillary rings.
//!    - Bookmatched smoked-oak desk planks with crisp high-frequency `U = X` grain tiling (`2.4×`).
//! 3. **Calibrated `512×512 × 8` `WPBR1` PBR Atlas** (100% real Poly Haven CC0-1.0 5-map provenance):
//!    - Slot `0` (`slab_tiles`): dark wet charcoal split-slate flagstones + deep dark damp recessed mortar
//!      (ZERO bright orange giraffe grout!).
//!    - Slot `1` (`oak_wood_planks`): crisp high-frequency directional smoked-oak wood-grain fibers along
//!      `U = X`, open oak vessel pores, micro-bevel plank seams, and warm oil patina.
//!    - Slot `6` (`meadow_grass_soil`): deep damp umber conifer needle duff & forest humus.

use crate::micro_geo_exporter::{
    build_sword_fern_blas, generate_cc0_single_cobble_mesh, normalize_q9_int,
    Pga16TransformQ12, ScatterKind, ValleyCellMicroSample, MAT_FLAG_DOUBLE_SIDED,
    MAT_FLAG_MOSS_CAPABLE, MAT_FLAG_POROUS_WETTABLE, MAT_FLAG_TRANSLUCENT_SSS,
    MAT_FLAG_WIND_SWAYABLE,
};
use crate::northlight_v7_assets::{
    build_offline_wpbr1_atlas, build_wpbr1_atlas, load_polyhaven_wpbr1_atlas,
    mesh_to_smooth_wbvh2_prims_v8, validate_wbvh2, validate_wpbr1, BlasHandle2, V7ExternalScans,
    Wbvh2Audit, Wbvh2Builder, Wbvh2Prim, Wpbr1Audit, PRIM_TRI_SMOOTH, WBVH2_STEP_CAP,
    WBVH2_VERSION, WPBR1_VERSION,
};
use crate::photogrammetry_ingest::{
    generate_cc0_boulder_mesh, GltfScanProvenance, MeasuredPbrSurfaceV7,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::Path;

/// Canonical `v8` `WBVH2` Material IDs (`0..25`, `<= 31` fits 5-bit `wbvh_mat_id`;
/// `0..20` strictly identical to `#445`, `21..25` co-locked with `@mind-optics` at `#510/#511`).
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V8MaterialId {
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

#[inline]
pub(crate) fn vnoise_periodic_f64(u: f64, v: f64, period_u: i32, period_v: i32, seed: u32) -> f64 {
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
pub(crate) fn recompute_surface_means(s: &mut MeasuredPbrSurfaceV7) {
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
/// - Slot `6` (`meadow_grass_soil`): deep damp umber conifer needle duff & forest humus (ZERO neon green!).
pub fn calibrate_v8_pbr_surfaces(surfaces: &mut [MeasuredPbrSurfaceV7]) {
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

/// Load all 8 REAL `512×512` Poly Haven CC0-1.0 PBR texture sets, apply `v8` physical calibration
/// (dark wet charcoal split-slate + high-frequency directional smoked-oak grain + damp umber duff),
/// and pack into locked `#447` `WPBR1`!
pub fn load_calibrated_v8_wpbr1_atlas(
    cache_dir: &Path,
    tex_dim: usize,
) -> Result<(Vec<MeasuredPbrSurfaceV7>, Vec<u32>, Wpbr1Audit), String> {
    let (mut surfaces, _, _) = load_polyhaven_wpbr1_atlas(cache_dir, tex_dim)?;
    calibrate_v8_pbr_surfaces(&mut surfaces);
    let (words, audit) = build_wpbr1_atlas(&surfaces)?;
    let _ = validate_wpbr1(&words)?;
    Ok((surfaces, words, audit))
}

/// Deterministic offline fallback calibrated `WPBR1` atlas for zero-network CI tests.
pub fn build_offline_calibrated_v8_wpbr1_atlas(
    tex_dim: usize,
) -> Result<(Vec<MeasuredPbrSurfaceV7>, Vec<u32>, Wpbr1Audit), String> {
    let (mut surfaces, _, _) = build_offline_wpbr1_atlas(tex_dim)?;
    calibrate_v8_pbr_surfaces(&mut surfaces);
    let (words, audit) = build_wpbr1_atlas(&surfaces)?;
    let _ = validate_wpbr1(&words)?;
    Ok((surfaces, words, audit))
}

// ============================================================================
// 2. Outward-Wound `PRIM_TRI_SMOOTH` Geometry Builders (`BvhCode.lean:261` Exact!)
// ============================================================================

/// Outward-wound smooth-chamfered rectangular prism with independent `(uv_scale_u, uv_scale_v)`!
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_v8_beveled_box(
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
    mat_id: V8MaterialId,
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

/// Outward-wound solid closed multi-station lathe-of-revolution (`PRIM_TRI_SMOOTH`, ZERO culled walls!).
/// Each station is `(y_q8, radius_q8)` ordered from bottom to top; emits optional solid top cap disc!
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_v8_solid_lathe(
    out: &mut Vec<Wbvh2Prim>,
    cx: i32,
    cz: i32,
    stations: &[(f64, f64)],
    segs: usize,
    cap_top: bool,
    mat_id: V8MaterialId,
    flags: u16,
    albedo: [u8; 3],
    roughness: u8,
) {
    if stations.len() < 2 || segs < 6 {
        return;
    }
    let m = stations.len();
    // Smooth outward radial-vertical profile normals `(nr, ny)` per station!
    let mut prof_n = vec![(1.0f64, 0.0f64); m];
    for i in 0..m {
        let mut nr = 0.0f64;
        let mut ny = 0.0f64;
        if i > 0 {
            let dy = stations[i].0 - stations[i - 1].0;
            let dr = stations[i - 1].1 - stations[i].1;
            let len = (dy * dy + dr * dr).sqrt().max(1e-6);
            nr += dy / len;
            ny += dr / len;
        }
        if i + 1 < m {
            let dy = stations[i + 1].0 - stations[i].0;
            let dr = stations[i].1 - stations[i + 1].1;
            let len = (dy * dy + dr * dr).sqrt().max(1e-6);
            nr += dy / len;
            ny += dr / len;
        }
        let len = (nr * nr + ny * ny).sqrt().max(1e-6);
        prof_n[i] = (nr / len, ny / len);
    }

    for i in 0..(m - 1) {
        let (y0, r0) = stations[i];
        let (y1, r1) = stations[i + 1];
        let (nr0, ny0) = prof_n[i];
        let (nr1, ny1) = prof_n[i + 1];
        let v0_uv = ((i as f64) / ((m - 1) as f64) * 4096.0).round() as i32;
        let v1_uv = (((i + 1) as f64) / ((m - 1) as f64) * 4096.0).round() as i32;
        for s in 0..segs {
            let a0 = (s as f64) * std::f64::consts::TAU / (segs as f64);
            let a1 = ((s + 1) as f64) * std::f64::consts::TAU / (segs as f64);
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let b0 = [cx + (c0 * r0).round() as i32, y0.round() as i32, cz + (s0 * r0).round() as i32];
            let b1 = [cx + (c1 * r0).round() as i32, y0.round() as i32, cz + (s1 * r0).round() as i32];
            let t0 = [cx + (c0 * r1).round() as i32, y1.round() as i32, cz + (s0 * r1).round() as i32];
            let t1 = [cx + (c1 * r1).round() as i32, y1.round() as i32, cz + (s1 * r1).round() as i32];
            let nb0 = normalize_q9_int((c0 * nr0 * 4096.0).round() as i64, (ny0 * 4096.0).round() as i64, (s0 * nr0 * 4096.0).round() as i64);
            let nb1 = normalize_q9_int((c1 * nr0 * 4096.0).round() as i64, (ny0 * 4096.0).round() as i64, (s1 * nr0 * 4096.0).round() as i64);
            let nt0 = normalize_q9_int((c0 * nr1 * 4096.0).round() as i64, (ny1 * 4096.0).round() as i64, (s0 * nr1 * 4096.0).round() as i64);
            let nt1 = normalize_q9_int((c1 * nr1 * 4096.0).round() as i64, (ny1 * 4096.0).round() as i64, (s1 * nr1 * 4096.0).round() as i64);
            let u0 = ((s as f64) / (segs as f64) * 4096.0).round() as i32;
            let u1 = (((s + 1) as f64) / (segs as f64) * 4096.0).round() as i32;
            if let Some(q1) = Wbvh2Prim::smooth_triangle_raw(
                t0, b1, b0, nt0, nb1, nb0, [u0, v1_uv], [u1, v0_uv], [u0, v0_uv],
                mat_id as u16, flags, albedo, roughness, true,
            ) {
                out.push(q1);
            }
            if let Some(q2) = Wbvh2Prim::smooth_triangle_raw(
                t0, t1, b1, nt0, nt1, nb1, [u0, v1_uv], [u1, v1_uv], [u1, v0_uv],
                mat_id as u16, flags, albedo, roughness, true,
            ) {
                out.push(q2);
            }
        }
    }

    if cap_top {
        let (y_top, r_top) = stations[m - 1];
        if r_top >= 1.5 {
            let center = [cx, y_top.round() as i32, cz];
            let n_up = [0, 511, 0];
            for s in 0..segs {
                let a0 = (s as f64) * std::f64::consts::TAU / (segs as f64);
                let a1 = ((s + 1) as f64) * std::f64::consts::TAU / (segs as f64);
                let p0 = [cx + (a0.cos() * r_top).round() as i32, y_top.round() as i32, cz + (a0.sin() * r_top).round() as i32];
                let p1 = [cx + (a1.cos() * r_top).round() as i32, y_top.round() as i32, cz + (a1.sin() * r_top).round() as i32];
                if let Some(tri) = Wbvh2Prim::smooth_triangle_raw(
                    center, p1, p0, n_up, n_up, n_up, [2048, 2048], [3072, 2048], [2048, 3072],
                    mat_id as u16, flags, albedo, roughness, true,
                ) {
                    out.push(tri);
                }
            }
        }
    }
}

/// Outward-wound smooth curved tubular sweep along a 3D centerline (`rings × segs` `PRIM_TRI_SMOOTH`,
/// twist-free Bishop parallel-transport frame -> silky-smooth curved antique brass lamp gooseneck!).
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_v8_curved_tube(
    out: &mut Vec<Wbvh2Prim>,
    pts: &[[f64; 3]],
    radii: &[f64],
    segs: usize,
    mat_id: V8MaterialId,
    flags: u16,
    albedo: [u8; 3],
    roughness: u8,
) {
    let n_pts = pts.len();
    if n_pts < 2 || radii.len() != n_pts || segs < 6 {
        return;
    }
    let norm3 = |v: [f64; 3]| -> [f64; 3] {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-9);
        [v[0] / l, v[1] / l, v[2] / l]
    };
    let cross3 = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    };
    let dot3 = |a: [f64; 3], b: [f64; 3]| -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] };

    // Compute smooth tangents & twist-free Bishop frames (N, B)
    let mut tangents = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let prev = pts[i.saturating_sub(1)];
        let next = pts[(i + 1).min(n_pts - 1)];
        tangents.push(norm3([next[0] - prev[0], next[1] - prev[1], next[2] - prev[2]]));
    }
    let ref_v = if tangents[0][0].abs() < 0.8 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let mut cur_n = norm3(cross3(tangents[0], ref_v));
    let mut frames = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let t = tangents[i];
        // Re-orthogonalize cur_n against t (parallel transport)
        let d = dot3(cur_n, t);
        cur_n = norm3([cur_n[0] - d * t[0], cur_n[1] - d * t[1], cur_n[2] - d * t[2]]);
        let cur_b = norm3(cross3(t, cur_n));
        frames.push((cur_n, cur_b));
    }

    let mut rings_data: Vec<Vec<([i32; 3], [i32; 3], [i32; 2])>> = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let (fn_v, fb_v) = frames[i];
        let p = pts[i];
        let r = radii[i];
        let v_uv = ((i as f64) / ((n_pts - 1) as f64) * 4.0 * 4096.0).round() as i32;
        let mut ring = Vec::with_capacity(segs + 1);
        for s in 0..=segs {
            let a = (s as f64) * std::f64::consts::TAU / (segs as f64);
            let (sa, ca) = a.sin_cos();
            let dir = [ca * fn_v[0] + sa * fb_v[0], ca * fn_v[1] + sa * fb_v[1], ca * fn_v[2] + sa * fb_v[2]];
            let pos = [
                (p[0] + dir[0] * r).round() as i32,
                (p[1] + dir[1] * r).round() as i32,
                (p[2] + dir[2] * r).round() as i32,
            ];
            let nq9 = normalize_q9_int(
                (dir[0] * 4096.0).round() as i64,
                (dir[1] * 4096.0).round() as i64,
                (dir[2] * 4096.0).round() as i64,
            );
            let u_uv = ((s as f64) / (segs as f64) * 4096.0).round() as i32;
            ring.push((pos, nq9, [u_uv, v_uv]));
        }
        rings_data.push(ring);
    }

    for i in 0..(n_pts - 1) {
        for s in 0..segs {
            let (p00, n00, u00) = rings_data[i][s];
            let (p01, n01, u01) = rings_data[i][s + 1];
            let (p10, n10, u10) = rings_data[i + 1][s];
            let (p11, n11, u11) = rings_data[i + 1][s + 1];
            if let Some(q1) = Wbvh2Prim::smooth_triangle_raw(
                p00, p10, p11, n00, n10, n11, u00, u10, u11,
                mat_id as u16, flags, albedo, roughness, true,
            ) {
                out.push(q1);
            }
            if let Some(q2) = Wbvh2Prim::smooth_triangle_raw(
                p00, p11, p01, n00, n11, n01, u00, u11, u01,
                mat_id as u16, flags, albedo, roughness, true,
            ) {
                out.push(q2);
            }
        }
    }
}

/// Outward-wound smooth UV sphere (`PRIM_TRI_SMOOTH`, exact analytical radial normals).
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_v8_smooth_sphere(
    out: &mut Vec<Wbvh2Prim>,
    center: [i32; 3],
    radius: f64,
    rings: usize,
    sectors: usize,
    mat_id: V8MaterialId,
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

/// Outward-wound smooth tilted brass armillary toroid (`48×12` smooth segments!).
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_v8_armillary_ring(
    out: &mut Vec<Wbvh2Prim>,
    center: [i32; 3],
    major_r: f64,
    minor_r: f64,
    tilt_x: f64,
    tilt_z: f64,
    maj_segs: usize,
    min_segs: usize,
    mat_id: V8MaterialId,
    albedo: [u8; 3],
    roughness: u8,
) {
    let (sx, cx) = tilt_x.sin_cos();
    let (sz, cz) = tilt_z.sin_cos();
    let rot = |x: f64, y: f64, z: f64| -> [f64; 3] {
        let y1 = y * cx - z * sx;
        let z1 = y * sx + z * cx;
        [x * cz - y1 * sz, x * sz + y1 * cz, z1]
    };
    let pt_n_uv = |i: usize, j: usize| -> ([i32; 3], [i32; 3], [i32; 2]) {
        let u = (i as f64) * std::f64::consts::TAU / (maj_segs as f64);
        let v = (j as f64) * std::f64::consts::TAU / (min_segs as f64);
        let (su, cu) = u.sin_cos();
        let (sv, cv) = v.sin_cos();
        let r = major_r + minor_r * cv;
        let p = rot(r * cu, minor_r * sv, r * su);
        let n = rot(cv * cu, sv, cv * su);
        (
            [center[0] + p[0].round() as i32, center[1] + p[1].round() as i32, center[2] + p[2].round() as i32],
            normalize_q9_int((n[0] * 4096.0).round() as i64, (n[1] * 4096.0).round() as i64, (n[2] * 4096.0).round() as i64),
            [((i as f64) / (maj_segs as f64) * 4096.0).round() as i32, ((j as f64) / (min_segs as f64) * 4096.0).round() as i32],
        )
    };
    for i in 0..maj_segs {
        for j in 0..min_segs {
            let (p00, n00, u00) = pt_n_uv(i, j);
            let (p10, n10, u10) = pt_n_uv(i + 1, j);
            let (p01, n01, u01) = pt_n_uv(i, j + 1);
            let (p11, n11, u11) = pt_n_uv(i + 1, j + 1);
            if let Some(t1) = Wbvh2Prim::smooth_triangle_raw(
                p00, p10, p11, n00, n10, n11, u00, u10, u11,
                mat_id as u16, 0, albedo, roughness, true,
            ) {
                out.push(t1);
            }
            if let Some(t2) = Wbvh2Prim::smooth_triangle_raw(
                p00, p11, p01, n00, n11, n01, u00, u11, u01,
                mat_id as u16, 0, albedo, roughness, true,
            ) {
                out.push(t2);
            }
        }
    }
}

// ============================================================================
// 3. 8 Lush Non-Stick-Cone Interlocking PNW Botanical BLAS Archetypes
// ============================================================================

/// Helper: flared 5-buttress gnarled conifer trunk (`PRIM_TRI_SMOOTH`, outward-wound!).
fn push_flared_conifer_trunk(
    prims: &mut Vec<Wbvh2Prim>,
    height_q8: f64,
    r_base: f64,
    r_top: f64,
    lean_top_x: f64,
    lean_top_z: f64,
    buttress_amp: f64,
    mat_id: V8MaterialId,
    bark_rgb: [u8; 3],
    seed: u32,
) {
    let bark_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    let t_rings = 9usize;
    let t_segs = 10usize;
    let phase_b = f64::from(seed & 1023) * (std::f64::consts::TAU / 1024.0);
    let mut grid: Vec<Vec<([i32; 3], [i32; 3], [i32; 2])>> = Vec::with_capacity(t_rings + 1);
    for ri in 0..=t_rings {
        let f = (ri as f64) / (t_rings as f64);
        let y = -72.0 + (height_q8 + 72.0) * f;
        let flare = (1.0 - f).powf(4.2);
        let base_r = (r_base * (1.0 - 0.84 * f) + r_top * f).max(6.0);
        let cx = lean_top_x * f * f;
        let cz = lean_top_z * f * f;
        let mut ring = Vec::with_capacity(t_segs + 1);
        for si in 0..=t_segs {
            let a = (si as f64) * std::f64::consts::TAU / (t_segs as f64);
            let lobe = (5.0 * a + phase_b).cos().max(0.0);
            let rad = base_r * (1.0 + buttress_amp * flare * (0.45 + 0.85 * lobe));
            let p = [(cx + a.cos() * rad).round() as i32, y.round() as i32, (cz + a.sin() * rad).round() as i32];
            let n = normalize_q9_int((a.cos() * 4096.0).round() as i64, (220.0 * flare).round() as i64, (a.sin() * 4096.0).round() as i64);
            let uv = [((si as f64) / (t_segs as f64) * 2.5 * 4096.0).round() as i32, (f * 7.0 * 4096.0).round() as i32];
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
            if let Some(t1) = Wbvh2Prim::smooth_triangle_raw(
                p00, p10, p11, n00, n10, n11, u00, u10, u11,
                mat_id as u16, bark_flags, bark_rgb, 232, true,
            ) {
                prims.push(t1);
            }
            if let Some(t2) = Wbvh2Prim::smooth_triangle_raw(
                p00, p11, p01, n00, n11, n01, u00, u11, u01,
                mat_id as u16, bark_flags, bark_rgb, 232, true,
            ) {
                prims.push(t2);
            }
        }
    }
}

/// Archetype 1 & 2: Towering **250-yr Old-Growth Sitka Spruce** & **220-yr Old-Growth Douglas Fir**!
/// Dense 16–18 interlocking overlapping sweeping drooping bough tiers (8–10 broad jagged fronds/tier)
/// with asymmetric wind-sculpted crowns — COMPLETELY ELIMINATES skinny flagpole stick-cones!
fn build_old_growth_conifer_blas(is_douglas_fir: bool, seed: u32) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(1450);
    let mut rng = seed ^ if is_douglas_fir { 0xD006_F188 } else { 0x517C_A888 };
    let needle_flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;

    let height_q8 = if is_douglas_fir { 5200.0 } else { 4600.0 }; // 18–20.3 m base before 0.85..1.45× scale!
    let r_base = if is_douglas_fir { 112.0 } else { 104.0 };
    let lean_x = if is_douglas_fir { 92.0 } else { -78.0 };
    let lean_z = if is_douglas_fir { -54.0 } else { 68.0 };
    let bark_rgb = if is_douglas_fir { [62, 46, 36] } else { [58, 48, 40] };
    push_flared_conifer_trunk(
        &mut prims,
        height_q8,
        r_base,
        14.0,
        lean_x,
        lean_z,
        if is_douglas_fir { 0.48 } else { 0.62 },
        V8MaterialId::SpruceBark,
        bark_rgb,
        seed,
    );

    // 16–18 dense overlapping irregular cascading bough whorls (NO horizontal gaps between tiers!)
    let n_tiers = if is_douglas_fir { 16usize } else { 18usize };
    let start_frac = if is_douglas_fir { 0.28 } else { 0.14 };
    let max_reach = if is_douglas_fir { 940.0 } else { 880.0 };
    let mut fronds = 0usize;

    for ti in 0..n_tiers {
        let f = (ti as f64) / ((n_tiers - 1) as f64);
        let y_tier = height_q8 * (start_frac + (0.98 - start_frac) * f);
        let trunk_x = lean_x * (start_frac + (0.98 - start_frac) * f).powi(2);
        let trunk_z = lean_z * (start_frac + (0.98 - start_frac) * f).powi(2);
        // Fuller organic rounded-conical envelope with storm asymmetry (not a rigid linear cone!)
        let env = if is_douglas_fir {
            (1.0 - f * 0.72).powf(0.75) * (0.82 + 0.28 * (f * std::f64::consts::PI).sin())
        } else {
            (1.0 - f * 0.80).powf(0.82)
        };
        let reach_tier = (max_reach * env + 128.0).clamp(112.0, max_reach);
        let n_boughs = if f < 0.62 { 8usize } else if f < 0.86 { 6usize } else { 5usize };
        let phase = (ti as f64) * 1.618_033 + (f64::from(next_u32(&mut rng) & 63)) * 0.02;

        for bi in 0..n_boughs {
            let az = phase
                + (bi as f64) * (std::f64::consts::TAU / (n_boughs as f64))
                + (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.011;
            // Prevailing SW wind asymmetry: leeward boughs grow 18% longer!
            let (sa, ca) = az.sin_cos();
            let wind_asym = 1.0 + 0.16 * (ca * 0.7 + sa * 0.7);
            let reach = reach_tier * wind_asym * (0.76 + f64::from(next_u32(&mut rng) & 63) * 0.007);
            let rx = -sa;
            let rz = ca;
            // Heavy weeping PNW lower boughs swooping down then sweeping up at tips!
            let droop = if f < 0.70 { -210.0 * (1.0 - f) - 36.0 } else { 42.0 * (f - 0.65) };

            // 4 wide overlapping 3D V-folded cascading foliage sprays per bough!
            for seg in 0..4usize {
                let s0 = 0.06 + (seg as f64) * 0.23;
                let s1 = (s0 + 0.38).min(1.08);
                let r_base_s = reach * s0;
                let r_tip_s = reach * s1;
                let y0 = y_tier + droop * s0 + (f64::from(next_u32(&mut rng) & 31) - 16.0);
                let y_tip = y_tier + droop * s1 + if seg == 3 { 48.0 } else { -32.0 };
                let half_w = (reach * 0.44 * (1.0 - 0.12 * (seg as f64))).clamp(78.0, 320.0);
                let crest = 52.0 * (1.0 - 0.22 * f);

                let p_base = [(trunk_x + ca * r_base_s) as i32, y0 as i32, (trunk_z + sa * r_base_s) as i32];
                let p_tip = [(trunk_x + ca * r_tip_s) as i32, y_tip as i32, (trunk_z + sa * r_tip_s) as i32];
                let r_mid = 0.5 * (r_base_s + r_tip_s);
                let y_mid = 0.5 * (y0 + y_tip);
                let p_left = [(trunk_x + ca * r_mid - rx * half_w) as i32, (y_mid + crest) as i32, (trunk_z + sa * r_mid - rz * half_w) as i32];
                let p_right = [(trunk_x + ca * r_mid + rx * half_w) as i32, (y_mid - crest * 0.52) as i32, (trunk_z + sa * r_mid + rz * half_w) as i32];

                // Deep desaturated Pacific Northwest conifer palette (ZERO neon acid-green!)
                let v = ((next_u32(&mut rng) & 15) as i32) - 8;
                let sun_b = ((f * 16.0) as i32) + (seg as i32) * 3;
                let col = if is_douglas_fir {
                    [
                        (18 + (v >> 1) + (sun_b >> 1)).clamp(12, 46) as u8,
                        (42 + v + sun_b).clamp(24, 74) as u8,
                        (26 + (v >> 1) + (sun_b >> 2)).clamp(16, 52) as u8,
                    ]
                } else {
                    [
                        (20 + (v >> 1) + (sun_b >> 1)).clamp(14, 48) as u8,
                        (46 + v + sun_b).clamp(26, 78) as u8,
                        (24 + (v >> 1) + (sun_b >> 2)).clamp(14, 48) as u8,
                    ]
                };
                if let Some(t1) = Wbvh2Prim::flat_triangle_raw(p_base, p_left, p_tip, V8MaterialId::SpruceNeedle as u16, needle_flags, col, 152, None) {
                    prims.push(t1);
                }
                if let Some(t2) = Wbvh2Prim::flat_triangle_raw(p_base, p_tip, p_right, V8MaterialId::SpruceNeedle as u16, needle_flags, col, 158, None) {
                    prims.push(t2);
                }
                fronds += 1;
            }
        }
    }

    // Full irregular rounded old-growth leader crown cluster at apex
    let top_x = lean_x as i32;
    let top_z = lean_z as i32;
    for k in 0..8usize {
        let a = (k as f64) * std::f64::consts::TAU / 8.0;
        let y0 = (height_q8 * 0.90) as i32;
        let y1 = (height_q8 + 140.0 + f64::from(next_u32(&mut rng) & 63)) as i32;
        let p0 = [top_x, y0, top_z];
        let p1 = [top_x + (a.cos() * 140.0) as i32, y0 + 96, top_z + (a.sin() * 140.0) as i32];
        let p2 = [top_x + (a.cos() * 24.0) as i32, y1, top_z + (a.sin() * 24.0) as i32];
        if let Some(t) = Wbvh2Prim::flat_triangle_raw(p0, p1, p2, V8MaterialId::SpruceNeedle as u16, needle_flags, [28, 56, 30], 148, None) {
            prims.push(t);
            fronds += 1;
        }
    }
    (prims, fronds)
}

/// Archetype 3: Full Bushy **75-yr Second-Growth Sitka Spruce** (skirted near ground, fuller crown!).
fn build_second_growth_spruce_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(960);
    let mut rng = seed ^ 0x26D0_5701;
    let needle_flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;
    let height_q8 = 3100.0;
    push_flared_conifer_trunk(&mut prims, height_q8, 58.0, 9.0, 44.0, 32.0, 0.35, V8MaterialId::SpruceBark, [62, 50, 40], seed);

    let n_tiers = 14usize;
    let mut fronds = 0usize;
    for ti in 0..n_tiers {
        let f = (ti as f64) / ((n_tiers - 1) as f64);
        let y_tier = height_q8 * (0.10 + 0.87 * f);
        let reach_tier = (660.0 * (1.0 - 0.82 * f).powf(0.85) + 84.0).clamp(80.0, 680.0);
        let n_boughs = if f < 0.65 { 7usize } else { 5usize };
        let phase = (ti as f64) * 1.48;
        for bi in 0..n_boughs {
            let az = phase + (bi as f64) * (std::f64::consts::TAU / (n_boughs as f64)) + (f64::from(next_u32(&mut rng) & 31) - 16.0) * 0.015;
            let (sa, ca) = az.sin_cos();
            let rx = -sa;
            let rz = ca;
            let reach = reach_tier * (0.82 + f64::from(next_u32(&mut rng) & 63) * 0.006);
            let droop = -132.0 * (1.0 - f) - 18.0;
            for seg in 0..3usize {
                let s0 = 0.08 + (seg as f64) * 0.29;
                let s1 = (s0 + 0.44).min(1.06);
                let r_b = reach * s0;
                let r_t = reach * s1;
                let y0 = y_tier + droop * s0;
                let yt = y_tier + droop * s1 + if seg == 2 { 28.0 } else { -20.0 };
                let hw = (reach * 0.44).clamp(64.0, 230.0);
                let p_b = [(ca * r_b) as i32, y0 as i32, (sa * r_b) as i32];
                let p_t = [(ca * r_t) as i32, yt as i32, (sa * r_t) as i32];
                let rm = 0.5 * (r_b + r_t);
                let ym = 0.5 * (y0 + yt);
                let p_l = [(ca * rm - rx * hw) as i32, (ym + 38.0) as i32, (sa * rm - rz * hw) as i32];
                let p_r = [(ca * rm + rx * hw) as i32, (ym - 18.0) as i32, (sa * rm + rz * hw) as i32];
                let v = ((next_u32(&mut rng) & 15) as i32) - 8;
                let col = [(22 + (v >> 1)).clamp(14, 44) as u8, (50 + v + ((f * 14.0) as i32)).clamp(28, 78) as u8, (26 + (v >> 1)).clamp(16, 46) as u8];
                if let Some(t1) = Wbvh2Prim::flat_triangle_raw(p_b, p_l, p_t, V8MaterialId::SpruceNeedle as u16, needle_flags, col, 150, None) {
                    prims.push(t1);
                }
                if let Some(t2) = Wbvh2Prim::flat_triangle_raw(p_b, p_t, p_r, V8MaterialId::SpruceNeedle as u16, needle_flags, col, 156, None) {
                    prims.push(t2);
                }
                fronds += 1;
            }
        }
    }
    (prims, fronds)
}

/// Archetype 4: Leaning **Multi-Stem Riparian Red Alder** (3 gnarled diverging leaning trunks +
/// 340 broad muted PNW olive-sage leaf clusters arching naturally over the creek — ZERO neon lime!).
fn build_multistem_riparian_alder_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(760);
    let mut rng = seed ^ 0xA1DE_8888;
    let bark_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    let leaf_flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;

    // 3 gnarled diverging multi-stem boles from a mossy flared root crown!
    let stems: [([i32; 3], [i32; 3], [i32; 3], i32); 3] = [
        ([0, -48, 0], [54, 420, -42], [118, 920, -78], 38),
        ([12, -48, 8], [-64, 380, 56], [-132, 820, 124], 32),
        ([-10, -48, -12], [28, 340, 68], [62, 740, 148], 26),
    ];
    let mut crown_centers: Vec<[i32; 3]> = Vec::new();
    for (si, &(p0, p1, p2, r_base)) in stems.iter().enumerate() {
        prims.push(Wbvh2Prim::capsule_raw(p0, p1, r_base, r_base * 3 / 4, V8MaterialId::AlderBark as u16, bark_flags, (si * 19 + 7) as i32, 0, [74, 66, 58], 224));
        prims.push(Wbvh2Prim::capsule_raw(p1, p2, r_base * 3 / 4, r_base / 2, V8MaterialId::AlderBark as u16, bark_flags, (si * 23 + 13) as i32, 0, [78, 70, 62], 222));
        // Secondary spreading limbs per stem
        for bi in 0..4usize {
            let az = (si as f64) * 2.1 + (bi as f64) * 1.57 + 0.3;
            let reach = 260.0 + f64::from(next_u32(&mut rng) & 127) * 2.4;
            let end = [
                p2[0] + (az.cos() * reach) as i32,
                p2[1] + 240 + ((next_u32(&mut rng) & 127) as i32) * 2,
                p2[2] + (az.sin() * reach) as i32,
            ];
            prims.push(Wbvh2Prim::capsule_raw(p2, end, 14, 5, V8MaterialId::AlderBark as u16, bark_flags, (si * 41 + bi * 7) as i32, 0, [72, 64, 54], 224));
            crown_centers.push([(p2[0] + end[0]) >> 1, (p2[1] + end[1]) >> 1, (p2[2] + end[2]) >> 1]);
            crown_centers.push(end);
        }
    }

    // 340 lush muted olive-sage alder leaf clusters (authentic PNW alder palette, ZERO acid-green!)
    let mut leaves = 0usize;
    for li in 0..340usize {
        let c = crown_centers[li % crown_centers.len()];
        let ga = (li as f64) * 2.399_963_229_728_653;
        let rad = 52.0 + f64::from(next_u32(&mut rng) & 127) * 2.1;
        let dy = ((next_u32(&mut rng) & 127) as i32 - 58) * 2;
        let base = [c[0] + (ga.cos() * rad) as i32, (c[1] + dy).max(520), c[2] + (ga.sin() * rad) as i32];
        let az = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
        let len = 92.0 + f64::from(next_u32(&mut rng) & 63) * 1.25;
        let hw = len * 0.58;
        let (sa, ca) = az.sin_cos();
        let rx = -sa;
        let rz = ca;
        let tip = [base[0] + (ca * len) as i32, base[1] + ((next_u32(&mut rng) & 31) as i32 - 14), base[2] + (sa * len) as i32];
        let wl = [base[0] + (ca * len * 0.48 - rx * hw) as i32, base[1] + 24, base[2] + (sa * len * 0.48 - rz * hw) as i32];
        let wr = [base[0] + (ca * len * 0.48 + rx * hw) as i32, base[1] + 18, base[2] + (sa * len * 0.48 + rz * hw) as i32];
        let v = ((next_u32(&mut rng) & 15) as i32) - 8;
        let hi_boost = ((base[1] - 600) >> 6).clamp(0, 16);
        // Deep desaturated PNW olive-sage alder foliage!
        let col = [
            (36 + (v >> 1) + (hi_boost >> 1)).clamp(24, 68) as u8,
            (62 + v + hi_boost).clamp(38, 96) as u8,
            (28 + (v >> 2)).clamp(18, 50) as u8,
        ];
        if let Some(t1) = Wbvh2Prim::flat_triangle_raw(base, wl, tip, V8MaterialId::AlderLeaf as u16, leaf_flags, col, 134, None) {
            prims.push(t1);
        }
        if let Some(t2) = Wbvh2Prim::flat_triangle_raw(base, tip, wr, V8MaterialId::AlderLeaf as u16, leaf_flags, col, 140, None) {
            prims.push(t2);
        }
        leaves += 1;
    }
    (prims, leaves)
}

/// Archetype 5: **Storm-Snapped Standing Dead Snag** (`V8MaterialId::StandingSnagBark = 22`)!
/// Weathered silver-brown splintered vertical spire + 9 gnarled skeletal dead boughs poking through canopy!
pub(crate) fn build_storm_snapped_snag_blas(seed: u32) -> Vec<Wbvh2Prim> {
    let mut prims = Vec::with_capacity(240);
    let mut rng = seed ^ 0x56A6_DEAD;
    let snag_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    let height_q8 = 3200.0;
    // Weathered silver-gray-brown deadwood trunk with flared root buttress
    push_flared_conifer_trunk(&mut prims, height_q8, 72.0, 22.0, 68.0, -48.0, 0.45, V8MaterialId::StandingSnagBark, [102, 94, 86], seed);
    // Jagged lightning-splintered top shards
    for k in 0..4usize {
        let a = (k as f64) * std::f64::consts::FRAC_PI_2 + 0.35;
        let h_splint = 110 + ((next_u32(&mut rng) & 127) as i32);
        prims.push(Wbvh2Prim::capsule_raw(
            [68 + (a.cos() * 14.0) as i32, height_q8 as i32 - 32, -48 + (a.sin() * 14.0) as i32],
            [68 + (a.cos() * 8.0) as i32, height_q8 as i32 + h_splint, -48 + (a.sin() * 8.0) as i32],
            8, 2, V8MaterialId::StandingSnagBark as u16, snag_flags, (k * 17) as i32, 0, [118, 110, 102], 236,
        ));
    }
    // 9 gnarled broken skeletal dead branches
    for bi in 0..9usize {
        let f = 0.25 + (bi as f64) * 0.08;
        let y0 = (height_q8 * f) as i32;
        let az = (bi as f64) * 2.4 + 0.5;
        let len = 180.0 + f64::from(next_u32(&mut rng) & 127) * 2.2;
        let tx = (68.0 * f * f) as i32;
        let tz = (-48.0 * f * f) as i32;
        let mid = [tx + (az.cos() * len * 0.55) as i32, y0 - 24, tz + (az.sin() * len * 0.55) as i32];
        let end = [tx + (az.cos() * len) as i32, y0 + 18 - ((next_u32(&mut rng) & 63) as i32), tz + (az.sin() * len) as i32];
        prims.push(Wbvh2Prim::capsule_raw([tx, y0, tz], mid, 14, 8, V8MaterialId::StandingSnagBark as u16, snag_flags, (bi * 11) as i32, 0, [96, 88, 80], 238));
        prims.push(Wbvh2Prim::capsule_raw(mid, end, 8, 3, V8MaterialId::StandingSnagBark as u16, snag_flags, (bi * 13 + 3) as i32, 0, [112, 104, 96], 240));
    }
    prims
}

/// Archetype 6: **Fallen Rotting Mossy Nurse Log + Upturned Root Ball + Sprouting Baby Saplings**!
/// Genuine multi-century PNW ecology: `4.8 m` decaying mossy log (`NurseLogWood = 21`), splayed
/// upturned earth-and-root plate (`ExposedRootWrack = 10` + `ErodedBankSoil = 24`), thick olive moss
/// pillow (`RiparianMoss = 11`), AND 3 lush young conifer saplings (`SaplingNeedle = 25`) literally
/// rooted in the mossy ridge of the log!
fn build_rotting_mossy_nurse_log_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(580);
    let mut rng = seed ^ 0x6085_E106;
    let wood_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    let sap_flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;

    // 1. Sculpted decaying horizontal log body (`x in [-560..+640]` = `4.7 m`, tapered radius `68 -> 40`)
    let rings = 10usize;
    let segs = 12usize;
    let mut grid: Vec<Vec<([i32; 3], [i32; 3], [i32; 2])>> = Vec::with_capacity(rings + 1);
    for ri in 0..=rings {
        let f = (ri as f64) / (rings as f64);
        let x = -560.0 + f * 1200.0;
        let base_r = 68.0 - 28.0 * f;
        let z_bend = (f * std::f64::consts::PI).sin() * 42.0;
        let mut ring = Vec::with_capacity(segs + 1);
        for si in 0..=segs {
            let a = (si as f64) * std::f64::consts::TAU / (segs as f64);
            let flute = 1.0 + 0.12 * (3.0 * a + f * 4.0).sin() + 0.08 * (5.0 * a - f * 3.0).cos();
            let rad = base_r * flute;
            let p = [x.round() as i32, (base_r * 0.62 + a.sin() * rad).round() as i32, (z_bend + a.cos() * rad).round() as i32];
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
            let is_top_moss = n00[1] > 180 || n11[1] > 180;
            let mat = if is_top_moss { V8MaterialId::RiparianMoss } else { V8MaterialId::NurseLogWood };
            let col = if is_top_moss { [44, 66, 28] } else { [62, 48, 36] };
            let rgh = if is_top_moss { 226 } else { 234 };
            if let Some(t1) = Wbvh2Prim::smooth_triangle_raw(p00, p10, p11, n00, n10, n11, u00, u10, u11, mat as u16, wood_flags, col, rgh, true) {
                prims.push(t1);
            }
            if let Some(t2) = Wbvh2Prim::smooth_triangle_raw(p00, p11, p01, n00, n11, n01, u00, u11, u01, mat as u16, wood_flags, col, rgh, true) {
                prims.push(t2);
            }
        }
    }

    // 2. Upturned storm-windthrow earth-and-root ball at `x = -560` (dramatic splayed roots + earth clump!)
    push_v8_smooth_sphere(&mut prims, [-575, 92, 0], 96.0, 6, 10, V8MaterialId::ErodedBankSoil, wood_flags, [64, 50, 36], 238);
    for rk in 0..10usize {
        let ang = (rk as f64) * std::f64::consts::TAU / 10.0;
        let len = 110.0 + f64::from(next_u32(&mut rng) & 63) * 1.4;
        let p0 = [-565, 86, 0];
        let p1 = [-590 - ((next_u32(&mut rng) & 31) as i32), 86 + (ang.sin() * len) as i32, (ang.cos() * len) as i32];
        prims.push(Wbvh2Prim::capsule_raw(p0, p1, 18, 5, V8MaterialId::ExposedRootWrack as u16, wood_flags, (rk * 19) as i32, 0, [68, 54, 40], 232));
    }

    // 3. THREE young conifer saplings (`V8MaterialId::SaplingNeedle = 25`) literally sprouting on the log ridge!
    let mut sapling_fronds = 0usize;
    for &(sx, sz, sh) in &[(-260i32, 20i32, 340i32), (80, 42, 420), (390, 22, 280)] {
        let base_y = 92;
        prims.push(Wbvh2Prim::capsule_raw([sx, base_y - 12, sz], [sx, base_y + sh, sz], 7, 2, V8MaterialId::SpruceBark as u16, wood_flags, sx, 0, [62, 48, 36], 228));
        for ti in 0..6usize {
            let f = (ti as f64) / 5.0;
            let yt = base_y + 64 + ((sh - 72) as f64 * f) as i32;
            let reach = (118.0 * (1.0 - 0.72 * f) + 28.0).clamp(26.0, 128.0);
            for bi in 0..5usize {
                let az = (ti as f64) * 1.3 + (bi as f64) * (std::f64::consts::TAU / 5.0);
                let (sa, ca) = az.sin_cos();
                let rx = -sa;
                let rz = ca;
                let p0 = [sx, yt, sz];
                let pt = [sx + (ca * reach) as i32, yt - 14 + (f * 26.0) as i32, sz + (sa * reach) as i32];
                let pl = [sx + (ca * reach * 0.52 - rx * reach * 0.36) as i32, yt + 14, sz + (sa * reach * 0.52 - rz * reach * 0.36) as i32];
                let pr = [sx + (ca * reach * 0.52 + rx * reach * 0.36) as i32, yt - 4, sz + (sa * reach * 0.52 + rz * reach * 0.36) as i32];
                // Fresh muted sage-spruce sapling needles (slightly brighter than old-growth, NEVER neon!)
                let col = [30, (64 + ((f * 14.0) as u8)), 30];
                if let Some(t1) = Wbvh2Prim::flat_triangle_raw(p0, pl, pt, V8MaterialId::SaplingNeedle as u16, sap_flags, col, 138, None) {
                    prims.push(t1);
                }
                if let Some(t2) = Wbvh2Prim::flat_triangle_raw(p0, pt, pr, V8MaterialId::SaplingNeedle as u16, sap_flags, col, 144, None) {
                    prims.push(t2);
                }
                sapling_fronds += 1;
            }
        }
    }

    (prims, sapling_fronds)
}

/// Archetype 7: **Bushy Vine-Maple & Salal Understory Shrub** (`V8MaterialId::UnderstoryShrubLeaf = 23`)!
/// Low sprawling multi-stemmed shrub mound (`1.4–2.1 m`) breaking up bare terrain sightlines!
pub(crate) fn build_bushy_understory_shrub_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(380);
    let mut rng = seed ^ 0x5A1A_1023;
    let stem_flags = MAT_FLAG_POROUS_WETTABLE;
    let leaf_flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;

    // 7 arching woody shrub stems radiating outward from base
    let mut tips: Vec<[i32; 3]> = Vec::new();
    for si in 0..7usize {
        let az = (si as f64) * (std::f64::consts::TAU / 7.0) + f64::from(next_u32(&mut rng) & 31) * 0.015;
        let reach = 180.0 + f64::from(next_u32(&mut rng) & 63) * 2.2;
        let h = 150 + ((next_u32(&mut rng) & 127) as i32);
        let mid = [(az.cos() * reach * 0.55) as i32, h, (az.sin() * reach * 0.55) as i32];
        let tip = [(az.cos() * reach) as i32, h - 18, (az.sin() * reach) as i32];
        prims.push(Wbvh2Prim::capsule_raw([0, -10, 0], mid, 9, 5, V8MaterialId::AlderBark as u16, stem_flags, (si * 13) as i32, 0, [58, 48, 38], 224));
        prims.push(Wbvh2Prim::capsule_raw(mid, tip, 5, 3, V8MaterialId::AlderBark as u16, stem_flags, (si * 17 + 3) as i32, 0, [54, 44, 34], 224));
        tips.push(mid);
        tips.push(tip);
    }

    // 160 overlapping broad waxy salal & russet-olive vine-maple leaves!
    let mut leaves = 0usize;
    for li in 0..160usize {
        let c = tips[li % tips.len()];
        let ga = (li as f64) * 2.399_963_229_728_653;
        let rad = 28.0 + f64::from(next_u32(&mut rng) & 63) * 1.8;
        let dy = ((next_u32(&mut rng) & 63) as i32) - 34;
        let base = [c[0] + (ga.cos() * rad) as i32, (c[1] + dy).max(36), c[2] + (ga.sin() * rad) as i32];
        let az = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
        let len = 56.0 + f64::from(next_u32(&mut rng) & 31) * 1.1;
        let hw = len * 0.60;
        let (sa, ca) = az.sin_cos();
        let rx = -sa;
        let rz = ca;
        let tip = [base[0] + (ca * len) as i32, base[1] + ((next_u32(&mut rng) & 31) as i32 - 18), base[2] + (sa * len) as i32];
        let wl = [base[0] + (ca * len * 0.48 - rx * hw) as i32, base[1] + 16, base[2] + (sa * len * 0.48 - rz * hw) as i32];
        let wr = [base[0] + (ca * len * 0.48 + rx * hw) as i32, base[1] + 12, base[2] + (sa * len * 0.48 + rz * hw) as i32];
        let v = ((next_u32(&mut rng) & 15) as i32) - 8;
        // 15% subtle autumn vine-maple russet-olive tint mixed with deep waxy salal forest-green!
        let col = if (next_u32(&mut rng) & 7) == 0 {
            [(72 + v).clamp(48, 98) as u8, (58 + (v >> 1)).clamp(38, 78) as u8, (26 + (v >> 2)).clamp(16, 40) as u8]
        } else {
            [(28 + (v >> 1)).clamp(18, 46) as u8, (54 + v).clamp(32, 76) as u8, (24 + (v >> 2)).clamp(14, 40) as u8]
        };
        if let Some(t1) = Wbvh2Prim::flat_triangle_raw(base, wl, tip, V8MaterialId::UnderstoryShrubLeaf as u16, leaf_flags, col, 118, None) {
            prims.push(t1);
        }
        if let Some(t2) = Wbvh2Prim::flat_triangle_raw(base, tip, wr, V8MaterialId::UnderstoryShrubLeaf as u16, leaf_flags, col, 124, None) {
            prims.push(t2);
        }
        leaves += 1;
    }
    (prims, leaves)
}

/// Archetype 8: **Young Windfall-Gap Conifer Sapling** (`V8MaterialId::SaplingNeedle = 25`).
pub(crate) fn build_windfall_sapling_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(260);
    let mut rng = seed ^ 0x5A91_1025;
    let sap_flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;
    let h = 760;
    prims.push(Wbvh2Prim::capsule_raw([0, -24, 0], [16, h, -12], 14, 4, V8MaterialId::SpruceBark as u16, MAT_FLAG_POROUS_WETTABLE, 23, 0, [62, 48, 36], 228));
    let mut fronds = 0usize;
    for ti in 0..8usize {
        let f = (ti as f64) / 7.0;
        let yt = 110 + ((h - 130) as f64 * f) as i32;
        let reach = (240.0 * (1.0 - 0.76 * f) + 44.0).clamp(40.0, 248.0);
        for bi in 0..6usize {
            let az = (ti as f64) * 1.45 + (bi as f64) * (std::f64::consts::TAU / 6.0);
            let (sa, ca) = az.sin_cos();
            let rx = -sa;
            let rz = ca;
            let p0 = [0, yt, 0];
            let pt = [(ca * reach) as i32, yt - 22 + (f * 36.0) as i32, (sa * reach) as i32];
            let pl = [(ca * reach * 0.50 - rx * reach * 0.40) as i32, yt + 18, (sa * reach * 0.50 - rz * reach * 0.40) as i32];
            let pr = [(ca * reach * 0.50 + rx * reach * 0.40) as i32, yt - 6, (sa * reach * 0.50 + rz * reach * 0.40) as i32];
            let v = ((next_u32(&mut rng) & 15) as i32) - 8;
            let col = [(26 + (v >> 1)).clamp(18, 48) as u8, (58 + v + ((f * 14.0) as i32)).clamp(36, 86) as u8, (28 + (v >> 2)).clamp(18, 48) as u8];
            if let Some(t1) = Wbvh2Prim::flat_triangle_raw(p0, pl, pt, V8MaterialId::SaplingNeedle as u16, sap_flags, col, 140, None) {
                prims.push(t1);
            }
            if let Some(t2) = Wbvh2Prim::flat_triangle_raw(p0, pt, pr, V8MaterialId::SaplingNeedle as u16, sap_flags, col, 146, None) {
                prims.push(t2);
            }
            fronds += 1;
        }
    }
    (prims, fronds)
}

/// Sculpted 3D **Damp Umber Conifer Needle-Duff Ground Mat** (`V8MaterialId::ConiferDuff = 9`)
/// carpeting shaded ground under EVERY conifer/alder canopy to physically smother grass!
fn build_conifer_duff_mat_blas(seed: u32) -> Vec<Wbvh2Prim> {
    let mut prims = Vec::with_capacity(96);
    let mut rng = seed ^ 0xD0FF_0009;
    let duff_flags = MAT_FLAG_POROUS_WETTABLE;
    let rings = 3usize;
    let segs = 12usize;
    let rad_max = 360.0f64;
    let mut ring_pts: Vec<Vec<([i32; 3], [i32; 3], [i32; 2])>> = Vec::with_capacity(rings);
    for ri in 0..rings {
        let rf = ((ri + 1) as f64) / (rings as f64);
        let r = rad_max * rf;
        let h_base = (1.0 - rf * rf) * 26.0 + 4.0;
        let mut ring = Vec::with_capacity(segs + 1);
        for si in 0..=segs {
            let a = (si as f64) * std::f64::consts::TAU / (segs as f64);
            let jitter = 0.86 + 0.24 * ((3.0 * a + rf * 2.0).sin() * 0.5 + 0.5);
            let x = a.cos() * r * jitter;
            let z = a.sin() * r * jitter;
            let y = h_base + ((5.0 * a + rf * 3.0).cos() * 4.0);
            let n = normalize_q9_int((-a.cos() * 900.0 * rf) as i64, 4096, (-a.sin() * 900.0 * rf) as i64);
            let uv = [((x / 256.0) * 4096.0).round() as i32, ((z / 256.0) * 4096.0).round() as i32];
            ring.push(([x.round() as i32, y.round() as i32, z.round() as i32], n, uv));
        }
        ring_pts.push(ring);
    }
    let center = ([0, 32, 0], [0, 511, 0], [0, 0]);
    for si in 0..segs {
        let (p0, n0, u0) = ring_pts[0][si];
        let (p1, n1, u1) = ring_pts[0][si + 1];
        if let Some(t) = Wbvh2Prim::smooth_triangle_raw(
            center.0, p1, p0, center.1, n1, n0, center.2, u1, u0,
            V8MaterialId::ConiferDuff as u16, duff_flags, [68, 52, 36], 234, true,
        ) {
            prims.push(t);
        }
    }
    for ri in 0..(rings - 1) {
        for si in 0..segs {
            let (p00, n00, u00) = ring_pts[ri][si];
            let (p01, n01, u01) = ring_pts[ri][si + 1];
            let (p10, n10, u10) = ring_pts[ri + 1][si];
            let (p11, n11, u11) = ring_pts[ri + 1][si + 1];
            let v = ((next_u32(&mut rng) & 15) as i32) - 8;
            let col = [(64 + v).clamp(44, 84) as u8, (48 + (v >> 1)).clamp(32, 66) as u8, (32 + (v >> 1)).clamp(20, 48) as u8];
            if let Some(t1) = Wbvh2Prim::smooth_triangle_raw(p00, p01, p11, n00, n01, n11, u00, u01, u11, V8MaterialId::ConiferDuff as u16, duff_flags, col, 236, true) {
                prims.push(t1);
            }
            if let Some(t2) = Wbvh2Prim::smooth_triangle_raw(p00, p11, p10, n00, n11, n10, u00, u11, u10, V8MaterialId::ConiferDuff as u16, duff_flags, col, 236, true) {
                prims.push(t2);
            }
        }
    }
    // Fallen woody twigs & dry bark shreds resting atop the needle duff!
    for tk in 0..10usize {
        let a = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
        let r = 64.0 + f64::from(next_u32(&mut rng) & 127) * 1.6;
        let cx = (a.cos() * r) as i32;
        let cz = (a.sin() * r) as i32;
        let ta = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
        let len = 54.0 + f64::from(next_u32(&mut rng) & 63);
        prims.push(Wbvh2Prim::capsule_raw(
            [cx, 18, cz],
            [cx + (ta.cos() * len) as i32, 22, cz + (ta.sin() * len) as i32],
            5, 3, V8MaterialId::NurseLogWood as u16, duff_flags, (tk * 19) as i32, 0, [68, 54, 42], 232,
        ));
    }
    prims
}

/// Trapped **Woody River Logjam Debris** (crossed bleached driftwood logs + tangled branches).
pub(crate) fn build_river_logjam_blas(seed: u32) -> Vec<Wbvh2Prim> {
    let mut prims = Vec::with_capacity(28);
    let mut rng = seed ^ 0x1064_A422;
    let flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    let logs: [([i32; 3], [i32; 3], i32, i32, V8MaterialId, [u8; 3]); 5] = [
        ([-320, 14, -64], [360, 26, 48], 32, 22, V8MaterialId::StandingSnagBark, [106, 98, 88]),
        ([-220, 28, 92], [280, 16, -78], 26, 18, V8MaterialId::NurseLogWood, [76, 62, 48]),
        ([-140, 44, -24], [240, 34, 86], 18, 12, V8MaterialId::StandingSnagBark, [112, 104, 94]),
        ([-260, 18, 22], [110, 52, 18], 14, 7, V8MaterialId::ExposedRootWrack, [68, 56, 44]),
        ([-80, 32, -96], [190, 22, 64], 12, 6, V8MaterialId::ExposedRootWrack, [72, 60, 48]),
    ];
    for (i, &(p0, p1, r0, r1, mat, col)) in logs.iter().enumerate() {
        prims.push(Wbvh2Prim::capsule_raw(p0, p1, r0, r1, mat as u16, flags, (i * 29 + 3) as i32, 0, col, 228));
    }
    for k in 0..8usize {
        let sx = -180 + ((next_u32(&mut rng) % 360) as i32);
        let sz = -70 + ((next_u32(&mut rng) % 140) as i32);
        let a = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
        let len = 88.0 + f64::from(next_u32(&mut rng) & 63);
        prims.push(Wbvh2Prim::capsule_raw(
            [sx, 16, sz],
            [sx + (a.cos() * len) as i32, 36 + ((next_u32(&mut rng) & 31) as i32), sz + (a.sin() * len) as i32],
            7, 3, V8MaterialId::StandingSnagBark as u16, flags, (k * 13) as i32, 0, [98, 90, 80], 234,
        ));
    }
    prims
}

/// Undercut **Eroded Riverbank Cutbank & Overhanging Root Tangle** (`V8MaterialId::ErodedBankSoil = 24`).
pub(crate) fn build_eroded_cutbank_blas(seed: u32) -> Vec<Wbvh2Prim> {
    let mut prims = Vec::with_capacity(96);
    let mut rng = seed ^ 0xEB0D_E024;
    let flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    // Stratified overhanging damp soil shelf with mossy top lip
    push_v8_beveled_box(&mut prims, 0, -24, 58, 0, 260, 128, 18, 0.0, 1.2, 1.2, [0.1, 0.2], V8MaterialId::ErodedBankSoil, flags, [74, 58, 44], 232);
    push_v8_beveled_box(&mut prims, 0, 52, 72, -16, 250, 118, 12, 0.0, 1.0, 1.0, [0.3, 0.4], V8MaterialId::RiparianMoss, flags, [44, 62, 28], 224);
    // 10 gnarled exposed roots dangling out of the undercut bank face!
    for k in 0..10usize {
        let rx = -220 + (k as i32) * 48 + ((next_u32(&mut rng) & 15) as i32) - 8;
        let len = 92 + ((next_u32(&mut rng) & 63) as i32);
        let p0 = [rx, 44 + ((next_u32(&mut rng) & 15) as i32), 108];
        let p1 = [rx + ((next_u32(&mut rng) & 31) as i32) - 16, 12, 108 + len / 2];
        let p2 = [rx + ((next_u32(&mut rng) & 47) as i32) - 24, -18, 108 + len];
        prims.push(Wbvh2Prim::capsule_raw(p0, p1, 10, 6, V8MaterialId::ExposedRootWrack as u16, flags, (k * 17) as i32, 0, [64, 50, 38], 230));
        prims.push(Wbvh2Prim::capsule_raw(p1, p2, 6, 3, V8MaterialId::ExposedRootWrack as u16, flags, (k * 23) as i32, 0, [58, 46, 34], 232));
    }
    prims
}

/// Deep Desaturated PNW **Olive-Sedge & Meadow Grass Carpet** (ZERO neon lime-green!).
pub(crate) fn build_pnw_olive_sedge_carpet_blas(seed: u32) -> Vec<Wbvh2Prim> {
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
        if let Some(t1) = Wbvh2Prim::smooth_triangle_raw(p_bl, p_br, p_mid, n0, n0, n1, [0, 0], [4096, 0], [2048, 2048], V8MaterialId::RiparianSedge as u16, flags, col, 142, false) {
            prims.push(t1);
        }
        if let Some(t2) = Wbvh2Prim::smooth_triangle_raw(p_bl, p_mid, p_tip, n0, n1, n1, [0, 0], [2048, 2048], [2048, 4096], V8MaterialId::RiparianSedge as u16, flags, col, 136, false) {
            prims.push(t2);
        }
    }
    prims
}

// ============================================================================
// 4. Museum-Grade `v8` Bank 1: Smooth-Turned Brass Lamp, Oak Desk & Slate Terrace
// ============================================================================

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct V8StudyStats {
    pub patio_slabs: usize,
    pub desk_planks: usize,
    pub lamp_gooseneck_rings: usize,
    pub lamp_shade_segs: usize,
    pub study_prims: usize,
    pub smooth_study_prims: usize,
    pub terrace_boulders: usize,
}

pub(crate) fn build_museum_study_terrace_v8_bank1(
    builder: &mut Wbvh2Builder,
    blas_moss_rock: BlasHandle2,
    seed: u32,
) -> Result<V8StudyStats, String> {
    let mut rng = seed ^ 0x570D_0008;
    let mut prims = Vec::with_capacity(5200);

    // 1. 18 Recessed Chamfered Wet Dark Charcoal Split-Slate Flagstones (`WPBR1` slot 0, ZERO orange grout!)
    let mut patio_slabs = 0usize;
    for r in 0..3usize {
        let stagger = if (r & 1) == 1 { 72 } else { 0 };
        for c in 0..6usize {
            let cx = -750 + (c as i32) * 300 + stagger - if c == 5 && stagger > 0 { 68 } else { 0 };
            let cz = 1164 + (r as i32) * 176;
            let tone = ((next_u32(&mut rng) & 19) as i32) - 10;
            // Cool neutral-slate vertex modulation (cleanly preserves calibrated dark wet charcoal WPBR1 slot 0!)
            let col = [(164 + tone).clamp(136, 196) as u8, (168 + tone).clamp(140, 200) as u8, (176 + tone).clamp(146, 208) as u8];
            let rough = (138 + ((next_u32(&mut rng) & 23) as i32) - 12).clamp(112, 168) as u8;
            push_v8_beveled_box(
                &mut prims,
                cx, -14, 2, cz, 143, 83, 4, 0.0, 0.90, 0.90,
                [(c as f64) * 0.37, (r as f64) * 0.43],
                V8MaterialId::DefaultStone,
                MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE,
                col,
                rough,
            );
            patio_slabs += 1;
        }
    }

    // 2. Museum-Grade Bookmatched Smoked-Oak Study Desk (`WPBR1` slot 1, `U = X` grain at `2.4×`!)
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
                &mut prims,
                cx, 175, 191, cz, hx, 29, 2, 0.0, 2.40, 1.35,
                [(desk_planks as f64) * 0.31, (r as f64) * 0.50 + 0.04],
                V8MaterialId::StudyOakDesk, 0, col, rough,
            );
            desk_planks += 1;
        }
    }
    // Mitered smoked-oak edge apron + 4 inlaid satin antique brass corner brackets
    push_v8_beveled_box(&mut prims, 0, 166, 176, 122, 286, 5, 2, 0.0, 2.2, 1.2, [0.1, 0.2], V8MaterialId::StudyOakDesk, 0, [98, 72, 50], 104);
    push_v8_beveled_box(&mut prims, 0, 166, 176, 366, 286, 5, 2, 0.0, 2.2, 1.2, [0.3, 0.4], V8MaterialId::StudyOakDesk, 0, [98, 72, 50], 104);
    push_v8_beveled_box(&mut prims, -284, 166, 176, 244, 5, 124, 2, 0.0, 2.2, 1.2, [0.2, 0.5], V8MaterialId::StudyOakDesk, 0, [98, 72, 50], 104);
    push_v8_beveled_box(&mut prims, 284, 166, 176, 244, 5, 124, 2, 0.0, 2.2, 1.2, [0.4, 0.1], V8MaterialId::StudyOakDesk, 0, [98, 72, 50], 104);
    for &(bx, bz) in &[(-282, 124), (282, 124), (-282, 364), (282, 364)] {
        push_v8_beveled_box(&mut prims, bx, 174, 192, bz, 8, 8, 1, 0.0, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyBrass, 0, [196, 158, 82], 46);
    }

    // 3. Brushed Satin Dark Bronze Architectural Desk Legs + Brass Floor Shoes + Cross Stretcher
    for &lx in &[-238i32, 238] {
        push_v8_beveled_box(&mut prims, lx, 2, 175, 244, 10, 98, 2, 0.0, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyDarkBronze, 0, [70, 62, 54], 96);
        push_v8_beveled_box(&mut prims, lx, 0, 5, 244, 12, 100, 1, 0.0, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyBrass, 0, [174, 140, 76], 64);
    }
    push_v8_beveled_box(&mut prims, 0, 42, 52, 294, 232, 6, 2, 0.0, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyDarkBronze, 0, [66, 58, 52], 98);

    // 4. Museum-Grade Smooth Lathe-Turned Antique Brass Architect Lamp!
    //    (a) Solid closed 36-seg stepped turned brass weighted base centered at `(-172, 178)` (`y=191..209`)
    //        100% outward-wound with solid top cap -> ZERO claw/backface-cull artifacts!
    let lamp_base_stations: [(f64, f64); 8] = [
        (191.0, 38.0),
        (193.5, 38.0),
        (196.0, 35.5),
        (198.5, 28.0),
        (201.0, 24.0),
        (203.5, 16.5),
        (206.0, 10.5),
        (209.0, 7.0),
    ];
    push_v8_solid_lathe(
        &mut prims, -172, 178, &lamp_base_stations, 36, true,
        V8MaterialId::StudyBrass, 0, [198, 160, 82], 42,
    );
    // Turned brass rotary dimmer switch knob on front shoulder of base
    let knob_stations: [(f64, f64); 4] = [(197.0, 5.2), (201.5, 5.0), (203.5, 4.4), (204.5, 3.2)];
    push_v8_solid_lathe(&mut prims, -150, 164, &knob_stations, 20, true, V8MaterialId::StudyBrass, 0, [212, 174, 92], 36);

    //    (b) Continuous silky-smooth `28`-ring × `16`-seg cubic-Bezier curved tubular antique brass gooseneck!
    //        ZERO bent polygonal chopstick segments!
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
        goose_pts.push([
            b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
            b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1],
            b0 * p0[2] + b1 * p1[2] + b2 * p2[2] + b3 * p3[2],
        ]);
        // Subtle architectural taper from 5.2 at collar to 4.2 at finial neck
        goose_radii.push(5.2 - 1.0 * t);
    }
    push_v8_curved_tube(
        &mut prims, &goose_pts, &goose_radii, 16,
        V8MaterialId::StudyBrass, 0, [202, 164, 84], 40,
    );

    //    (c) Ribbed turned brass finial collar above shade (`y=336..350`)
    let finial_stations: [(f64, f64); 5] = [(336.0, 13.5), (340.0, 11.5), (344.0, 9.2), (347.5, 10.2), (350.0, 6.2)];
    push_v8_solid_lathe(&mut prims, -138, 229, &finial_stations, 32, true, V8MaterialId::StudyBrass, 0, [208, 170, 88], 38);

    //    (d) Silky-smooth `48`-segment flared emerald-glass shade (`y=302..338`) + rolled brass rim bead!
    let lamp_shade_segs = 48usize;
    let shade_stations: [(f64, f64); 5] = [
        (303.0, 52.0),
        (312.0, 44.5),
        (322.0, 34.0),
        (331.0, 22.0),
        (338.0, 13.5),
    ];
    push_v8_solid_lathe(
        &mut prims, -138, 229, &shade_stations, lamp_shade_segs, false,
        V8MaterialId::StudyLampShade, MAT_FLAG_DOUBLE_SIDED, [26, 74, 48], 42,
    );
    let rim_stations: [(f64, f64); 3] = [(300.0, 52.8), (301.5, 53.6), (303.5, 52.0)];
    push_v8_solid_lathe(
        &mut prims, -138, 229, &rim_stations, lamp_shade_segs, false,
        V8MaterialId::StudyBrass, MAT_FLAG_DOUBLE_SIDED, [206, 168, 86], 36,
    );

    //    (e) Smooth `16×32` warm frosted glass diffuser dome centered at `(-138, 297, 229)` (tucked into shade!)
    push_v8_smooth_sphere(
        &mut prims, [-138, 297, 229], 12.0, 16, 32,
        V8MaterialId::StudyLampDiffuser, 0, [255, 232, 182], 24,
    );

    // 5. Museum-Grade Brass & Glass Armillary Astrolabe Globe (`(128, 252, 287)`)
    //    Stepped beveled walnut plinth + solid closed 36-seg outward-wound turned brass pedestal
    //    + smooth `16×32` amber glass core (`r=33`) + 3 smooth `48×12` antique satin brass rings!
    push_v8_beveled_box(&mut prims, 128, 191, 199, 287, 56, 48, 3, 0.0, 1.8, 1.4, [0.2, 0.3], V8MaterialId::StudyOakDesk, 0, [86, 58, 38], 88);
    push_v8_beveled_box(&mut prims, 128, 199, 204, 287, 48, 40, 2, 0.0, 1.8, 1.4, [0.4, 0.1], V8MaterialId::StudyOakDesk, 0, [94, 64, 42], 82);
    let ped_stations: [(f64, f64); 6] = [
        (204.0, 25.0),
        (207.0, 23.0),
        (210.0, 17.5),
        (213.5, 11.5),
        (216.5, 14.0),
        (219.5, 10.0),
    ];
    push_v8_solid_lathe(&mut prims, 128, 287, &ped_stations, 36, true, V8MaterialId::StudyBrass, 0, [198, 160, 82], 38);
    push_v8_smooth_sphere(&mut prims, [128, 252, 287], 33.0, 16, 32, V8MaterialId::StudyAstrolabeGlass, 0, [226, 188, 118], 26);
    push_v8_armillary_ring(&mut prims, [128, 252, 287], 39.5, 2.2, std::f64::consts::FRAC_PI_2, 0.18, 48, 12, V8MaterialId::StudyBrass, [206, 166, 84], 34);
    push_v8_armillary_ring(&mut prims, [128, 252, 287], 38.0, 2.0, 0.22, -0.14, 48, 12, V8MaterialId::StudyBrass, [196, 158, 80], 38);
    push_v8_armillary_ring(&mut prims, [128, 252, 287], 36.8, 1.8, 0.42, 0.35, 48, 12, V8MaterialId::StudyBrass, [210, 172, 88], 32);
    // Smooth tubular brass polar spindle & crown finial
    let spindle_pts = [[128.0, 217.0, 287.0], [128.0, 258.0, 287.0], [128.0, 297.0, 287.0]];
    push_v8_curved_tube(&mut prims, &spindle_pts, &[2.2, 2.0, 2.2], 12, V8MaterialId::StudyBrass, 0, [204, 166, 84], 36);
    push_v8_smooth_sphere(&mut prims, [128, 299, 287], 4.2, 8, 16, V8MaterialId::StudyBrass, 0, [214, 176, 92], 32);

    // 6. Thick Multi-Page Beveled Open Survey Folio + Leather Spine + Smooth Turned Brass Fountain Pen
    push_v8_beveled_box(&mut prims, -9, 191, 194, 194, 67, 46, 1, 0.0, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyLeather, 0, [74, 48, 32], 164);
    push_v8_beveled_box(&mut prims, -41, 194, 199, 194, 31, 42, 1, 0.0, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyPaperFolio, 0, [230, 222, 202], 210);
    push_v8_beveled_box(&mut prims, -41, 199, 201, 194, 29, 41, 1, 0.0, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyPaperFolio, 0, [236, 228, 210], 206);
    push_v8_beveled_box(&mut prims, 23, 194, 199, 194, 31, 42, 1, 0.0, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyPaperFolio, 0, [228, 220, 200], 210);
    push_v8_beveled_box(&mut prims, 23, 199, 201, 194, 29, 41, 1, 0.0, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyPaperFolio, 0, [234, 226, 208], 206);
    prims.push(Wbvh2Prim::capsule_raw([-9, 195, 152], [-9, 195, 236], 3, 3, V8MaterialId::StudyLeather as u16, 0, 61, 0, [64, 40, 26], 154));
    let pen_pts = [[66.0, 194.0, 168.0], [69.0, 194.0, 192.0], [72.0, 194.0, 212.0], [74.0, 193.0, 224.0]];
    push_v8_curved_tube(&mut prims, &pen_pts, &[2.8, 3.0, 2.2, 0.8], 12, V8MaterialId::StudyBrass, 0, [202, 164, 84], 38);

    // 7. Clean 4-Tier Beveled Cotton Paper Stack + Rotated Walnut-Leather Field Journal with Clasp
    push_v8_beveled_box(&mut prims, -159, 191, 197, 292, 42, 35, 1, 0.0, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyPaperFolio, 0, [232, 224, 206], 208);
    push_v8_beveled_box(&mut prims, -158, 197, 202, 291, 41, 34, 1, 0.01, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyPaperFolio, 0, [226, 218, 200], 212);
    push_v8_beveled_box(&mut prims, -160, 202, 207, 293, 41, 34, 1, -0.01, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyPaperFolio, 0, [236, 228, 210], 206);
    push_v8_beveled_box(&mut prims, -159, 207, 211, 292, 40, 33, 1, 0.005, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyPaperFolio, 0, [230, 222, 204], 210);
    push_v8_beveled_box(&mut prims, -162, 211, 214, 286, 39, 32, 1, 0.125, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyLeather, 0, [74, 46, 30], 158);
    push_v8_beveled_box(&mut prims, -162, 214, 222, 286, 37, 30, 1, 0.125, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyPaperFolio, 0, [228, 220, 200], 210);
    push_v8_beveled_box(&mut prims, -162, 222, 226, 286, 39, 32, 1, 0.125, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyLeather, 0, [82, 52, 34], 152);
    push_v8_beveled_box(&mut prims, -124, 214, 223, 281, 3, 6, 1, 0.125, 1.0, 1.0, [0.0, 0.0], V8MaterialId::StudyBrass, 0, [202, 164, 84], 40);

    let study_prims = prims.len();
    let smooth_study_prims = prims.iter().filter(|p| (p.words[0] & 3) == PRIM_TRI_SMOOTH).count();
    let blas_study = builder.add_blas(prims, 4)?;
    let id_xf = Pga16TransformQ12::from_pga16_angles_and_scale(0.0, 0.0, 0.0, 0.0, 0.0, 4096);
    builder.add_instance(1, blas_study, 0, [0, 0, 0], id_xf, [255, 255, 255], 0, 3867, ScatterKind::GraniteBoulder, 0);

    // 8. 4 High-Poly Smooth-Normal Mossy Terrace Rim Boulders (`rock_moss_set_01`, outward-wound!)
    let rim_sites: [([i32; 3], f64, i32); 4] = [
        ([-1140, -68, 1740], 0.45, 1160),
        ([1120, -248, 1760], 2.10, 1120),
        ([-960, -108, 2240], 1.25, 1020),
        ([940, -264, 2280], 3.85, 1080),
    ];
    for &(pos, yaw, sc) in &rim_sites {
        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
        builder.add_instance(1, blas_moss_rock, 0, pos, xf, [216, 220, 206], 0, 3867, ScatterKind::GraniteBoulder, 96);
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
// 5. 300-Year Deterministic Pure-Integer Forest History & Watershed Simulation
// ============================================================================

pub(crate) struct ValleySampler64 {
    bed: [[i32; 64]; 64],
    water: [[i32; 64]; 64],
}

impl ValleySampler64 {
    pub(crate) fn from_cells(cells: &[ValleyCellMicroSample]) -> Self {
        let mut bed = [[-320i32; 64]; 64];
        let mut water = [[0i32; 64]; 64];
        for c in cells {
            if c.u < 64 && c.v < 64 {
                bed[c.v][c.u] = c.surface_height_q8;
                water[c.v][c.u] = c.water_q8;
            }
        }
        Self { bed, water }
    }

    /// Exact bilinear terrain height, water depth, and gradient slope matching `northlight_pt_slice.Wrela`!
    pub(crate) fn sample(&self, px: i32, pz: i32) -> (i32, i32, i32) {
        let gx = (px + 28109).clamp(512, 64511);
        let gz = (61952 - pz).clamp(512, 64511);
        let c0 = ((gx - 512) >> 10).clamp(0, 62) as usize;
        let r0 = ((gz - 512) >> 10).clamp(0, 62) as usize;
        let u = (gx - 512) & 1023;
        let v = (gz - 512) & 1023;
        let bilerp = |a00: i32, a10: i32, a01: i32, a11: i32| -> i32 {
            let near = (1024 - u) * a00 + u * a10;
            let far = (1024 - u) * a01 + u * a11;
            ((near >> 5) * (1024 - v) + (far >> 5) * v) >> 15
        };
        let b00 = self.bed[r0][c0];
        let b10 = self.bed[r0][c0 + 1];
        let b01 = self.bed[r0 + 1][c0];
        let b11 = self.bed[r0 + 1][c0 + 1];
        let bed = bilerp(b00, b10, b01, b11);
        let wat = bilerp(
            self.water[r0][c0],
            self.water[r0][c0 + 1],
            self.water[r0 + 1][c0],
            self.water[r0 + 1][c0 + 1],
        );
        let slope = (b10 - b00).abs() + (b01 - b00).abs();
        (bed, wat, slope)
    }
}

#[inline]
pub(crate) fn inside_northlight_exclusion(px: i32, pz: i32) -> bool {
    // Keep study interior, stone patio terrace, & immediate north window view-corridor clear of trunks!
    (-1240..=1240).contains(&px) && (-400..=2050).contains(&pz)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TreeArchetype {
    OldGrowthSpruce,
    OldGrowthFir,
    SecondGrowthSpruce,
    RiparianAlder,
    StandingSnag,
}

#[derive(Debug, Clone, Copy)]
struct SimTree {
    x: i32,
    y: i32,
    z: i32,
    archetype: TreeArchetype,
    age_yr: i32,
    scale_q12: i32,
    crown_r_q8: i32,
    lean_x_q10: i32,
    lean_z_q10: i32,
    windthrown: bool,
    cell_id: u16,
    damp: u8,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct V8EcologicalHistoryStats {
    pub simulated_years: usize,
    pub simulation_epochs: usize,
    pub old_growth_spruces: usize,
    pub old_growth_firs: usize,
    pub second_growth_spruces: usize,
    pub riparian_alders: usize,
    pub standing_snags: usize,
    pub total_standing_trees: usize,
    pub fallen_nurse_logs: usize,
    pub nurse_log_and_gap_saplings: usize,
    pub understory_shrubs: usize,
    pub conifer_duff_mats: usize,
    pub grass_blocked_by_canopy_duff: usize,
    pub open_meadow_sedge_carpets: usize,
    pub sword_ferns: usize,
    pub eroded_cutbanks: usize,
    pub river_logjams: usize,
    pub granite_boulders_outcrops: usize,
    pub current_sorted_cobbles: usize,
    pub effective_leaves_fronds: usize,
    pub effective_triangles: usize,
}

#[derive(Debug, Clone)]
pub struct NorthlightV8Bundle {
    pub wbvh2_words: Vec<i32>,
    pub wbvh2_audit: Wbvh2Audit,
    pub ecology_stats: V8EcologicalHistoryStats,
    pub study_stats: V8StudyStats,
    pub external_scan_receipts: Vec<GltfScanProvenance>,
}

/// Build the complete **Northlight `v8` `WBVH2`** binary asset:
/// - **Bank 0**: 300-year simulated Palubicki forest history (`0–150 m` Fold Valley, interlocking mixed-age
///   old-growth Sitka spruce & Douglas fir, leaning multi-stem riparian alders, storm-snapped dead snags,
///   fallen mossy nurse logs with upturned root balls & ridge saplings, bushy vine-maple/salal understory,
///   canopy drip-line duff carpets strictly excluding bright green grass from touching conifer trunks,
///   undercut eroded banks, woody river logjams, and current-sorted cobble bars!).
/// - **Bank 1**: Museum-grade outward-wound architectural study & wet charcoal split-slate terrace!
pub fn build_northlight_v8_wbvh2(
    cells: &[ValleyCellMicroSample],
    scans: Option<&V7ExternalScans>,
    seed: u32,
) -> Result<NorthlightV8Bundle, String> {
    if cells.is_empty() {
        return Err("cannot build Northlight v8 WBVH2 from empty Valley__Cell slice".into());
    }
    let mut sorted_cells: Vec<ValleyCellMicroSample> = cells.to_vec();
    sorted_cells.sort_by_key(|c| (c.v, c.u));
    let sampler = ValleySampler64::from_cells(&sorted_cells);
    let mut builder = Wbvh2Builder::new();
    let mut rng = seed ^ 0x42A1_0008;

    // 1. High-Poly Outward-Wound Photogrammetry BLASes (calibrated to muted PNW rock/fern/wood tones!)
    let fallback_boulder = generate_cc0_boulder_mesh(seed ^ 0xB01D, 2);
    let fallback_cobble = generate_cc0_single_cobble_mesh(seed ^ 0xC0BB);

    let boulder_prims = mesh_to_smooth_wbvh2_prims_v8(
        scans.map(|s| &s.boulder.0).unwrap_or(&fallback_boulder),
        136.0, 1.8, V8MaterialId::GraniteBoulder as u16,
        MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE, [206, 210, 214], 8,
    )?;
    let blas_boulder = builder.add_blas(boulder_prims, 4)?;

    let moss_rock_prims = mesh_to_smooth_wbvh2_prims_v8(
        scans.map(|s| &s.moss_rock.0).unwrap_or(&fallback_boulder),
        132.0, 1.8, V8MaterialId::GraniteBoulder as u16,
        MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE, [196, 204, 192], 10,
    )?;
    let blas_moss_rock = builder.add_blas(moss_rock_prims, 4)?;

    let cobble_prims = mesh_to_smooth_wbvh2_prims_v8(
        scans.map(|s| &s.cobble.0).unwrap_or(&fallback_cobble),
        52.0, 1.5, V8MaterialId::RiverCobble as u16,
        MAT_FLAG_POROUS_WETTABLE, [202, 204, 210], 4,
    )?;
    let blas_cobble = builder.add_blas(cobble_prims, 4)?;

    let blas_fern = if let Some(s) = scans {
        let p = mesh_to_smooth_wbvh2_prims_v8(
            &s.fern.0, 108.0, 1.0, V8MaterialId::SwordFern as u16,
            MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE,
            // Desaturate Poly Haven fern_02 into authentic moody Olympic sword fern green!
            [148, 174, 138], 12,
        )?;
        builder.add_blas(p, 4)?
    } else {
        let p: Vec<Wbvh2Prim> = build_sword_fern_blas(seed ^ 0xFE82).into_iter().map(Wbvh2Prim::from_wbvh1).collect();
        builder.add_blas(p, 4)?
    };

    let blas_root_tangle = if let Some(s) = scans {
        let p = mesh_to_smooth_wbvh2_prims_v8(
            &s.root_cluster.0, 128.0, 1.6, V8MaterialId::ExposedRootWrack as u16,
            MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE, [178, 174, 160], 14,
        )?;
        builder.add_blas(p, 4)?
    } else {
        builder.add_blas(build_eroded_cutbank_blas(seed ^ 0x8007), 4)?
    };

    // 2. 8 Lush Non-Stick-Cone Interlocking Botanical & Ecological BLASes
    let (og_spruce_p, og_spruce_fronds) = build_old_growth_conifer_blas(false, seed ^ 0x517C);
    let blas_og_spruce = builder.add_blas(og_spruce_p, 6)?;

    let (og_fir_p, og_fir_fronds) = build_old_growth_conifer_blas(true, seed ^ 0xD006);
    let blas_og_fir = builder.add_blas(og_fir_p, 6)?;

    let (sg_spruce_p, sg_spruce_fronds) = build_second_growth_spruce_blas(seed ^ 0x26D0);
    let blas_sg_spruce = builder.add_blas(sg_spruce_p, 6)?;

    let (alder_p, alder_leaves) = build_multistem_riparian_alder_blas(seed ^ 0xA1DE);
    let blas_alder = builder.add_blas(alder_p, 6)?;

    let blas_snag = builder.add_blas(build_storm_snapped_snag_blas(seed ^ 0x56A6), 4)?;

    let (nurse_p, nurse_fronds) = build_rotting_mossy_nurse_log_blas(seed ^ 0x6085);
    let blas_nurse_log = builder.add_blas(nurse_p, 4)?;

    let (shrub_p, shrub_leaves) = build_bushy_understory_shrub_blas(seed ^ 0x5A1A);
    let blas_shrub = builder.add_blas(shrub_p, 4)?;

    let (sap_p, sap_fronds) = build_windfall_sapling_blas(seed ^ 0x5A91);
    let blas_sapling = builder.add_blas(sap_p, 4)?;

    let blas_duff_mat = builder.add_blas(build_conifer_duff_mat_blas(seed ^ 0xD0FF), 4)?;
    let blas_logjam = builder.add_blas(build_river_logjam_blas(seed ^ 0x1064), 4)?;
    let blas_cutbank = builder.add_blas(build_eroded_cutbank_blas(seed ^ 0xEB0D), 4)?;
    let blas_olive_sedge = builder.add_blas(build_pnw_olive_sedge_carpet_blas(seed ^ 0x68A5), 4)?;

    // ========================================================================
    // 3. Pure-Integer 300-Year Simulated Ecological History (60 Five-Year Epochs!)
    // ========================================================================
    let mut stats = V8EcologicalHistoryStats {
        simulated_years: 300,
        simulation_epochs: 60,
        ..Default::default()
    };

    // Gather eligible forest cells across the full 0–150 m valley frustum!
    let mut sim_trees: Vec<SimTree> = Vec::with_capacity(320);

    // Seed hero old-growth anchors framing the near creek & valley ridges cleanly!
    let hero_seeds: [([i32; 2], TreeArchetype, i32); 6] = [
        ([-1880, 4650], TreeArchetype::RiparianAlder, 95),     // Left-bank leaning multi-stem riparian alder
        ([-2240, 5600], TreeArchetype::OldGrowthSpruce, 240),  // Massive left-shoulder 240-yr Sitka spruce
        ([1880, 5200], TreeArchetype::RiparianAlder, 85),      // Right-bank leaning red alder
        ([2680, 6600], TreeArchetype::OldGrowthFir, 220),      // Right-ridge towering Douglas fir
        ([-960, 7900], TreeArchetype::OldGrowthSpruce, 195),   // Mid-left creek-bend spruce
        ([1380, 8900], TreeArchetype::StandingSnag, 260),      // Dramatic weathered dead snag silhouette!
    ];
    for &([hx, hz], arch, init_age) in &hero_seeds {
        let (by, bw, _) = sampler.sample(hx, hz);
        if bw <= 16 {
            let crown_r = match arch {
                TreeArchetype::OldGrowthSpruce | TreeArchetype::OldGrowthFir => 960,
                TreeArchetype::RiparianAlder => 680,
                TreeArchetype::StandingSnag => 360,
                _ => 640,
            };
            sim_trees.push(SimTree {
                x: hx, y: by, z: hz, archetype: arch, age_yr: init_age,
                scale_q12: if matches!(arch, TreeArchetype::OldGrowthSpruce | TreeArchetype::OldGrowthFir) { 4200 } else { 3600 },
                crown_r_q8: crown_r, lean_x_q10: 0, lean_z_q10: 0, windthrown: false, cell_id: 3867, damp: 128,
            });
        }
    }

    // Seed candidate recruitment cohorts across live `64×64` Valley__Cell columns in TWO explicit depth bands
    // so BOTH near/midground (`10–60 m`) AND far valley ridges (`60–150 m`) get rich interlocking canopies!
    let mut band_cells: Vec<ValleyCellMicroSample> = sorted_cells.clone();
    // Sort closest-to-study (`cz0` ascending) first so foreground & midground slopes fill completely!
    band_cells.sort_by_key(|c| (c.world_center_xz_q8().1, c.world_center_xz_q8().0.abs()));
    for &(z_lo, z_hi, band_cap, attempts, min_sp) in &[
        (2400i32, 15200i32, 145usize, 3usize, 1020i64),
        (15201i32, 37200i32, 305usize, 2usize, 820i64),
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
            if cx0.abs() > max_x || cell.water_q8 > 14 {
                continue;
            }
            for _ in 0..attempts {
                if sim_trees.len() >= band_cap {
                    break;
                }
                let rx = cx0 - 480 + ((next_u32(&mut rng) % 960) as i32);
                let rz = cz0 - 480 + ((next_u32(&mut rng) % 960) as i32);
                if inside_northlight_exclusion(rx, rz) {
                    continue;
                }
                let (by, bw, slp) = sampler.sample(rx, rz);
                if bw > 10 || slp > 420 {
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
                let arch = if is_riparian && (next_u32(&mut rng) % 100) < 42 {
                    TreeArchetype::RiparianAlder
                } else {
                    let s_roll = next_u32(&mut rng) % 100;
                    if s_roll < 42 {
                        TreeArchetype::OldGrowthSpruce
                    } else if s_roll < 78 {
                        TreeArchetype::OldGrowthFir
                    } else {
                        TreeArchetype::SecondGrowthSpruce
                    }
                };
                let init_age = 10 + ((next_u32(&mut rng) % 60) as i32);
                sim_trees.push(SimTree {
                    x: rx, y: by, z: rz, archetype: arch, age_yr: init_age,
                    scale_q12: 1800, crown_r_q8: 420,
                    lean_x_q10: ((next_u32(&mut rng) & 63) as i32) - 32,
                    lean_z_q10: ((next_u32(&mut rng) & 63) as i32) - 32,
                    windthrown: false,
                    cell_id: cell.cell_id(),
                    damp: cell.bank_damp.clamp(0, 255) as u8,
                });
            }
        }
    }

    // Run 60 deterministic pure-integer 5-year Palubicki competition & disturbance epochs (`yr = 5..300`)!
    let mut windfall_gaps: Vec<([i32; 3], u16, u8, i32)> = Vec::new();
    for epoch in 1..=60i32 {
        let yr = epoch * 5;
        let n = sim_trees.len();
        // (a) Canopy light competition: taller neighbors within `2200 Q8` (`8.6 m`) shade & push lean away!
        let mut light_q8 = vec![256i32; n];
        let mut push_x = vec![0i32; n];
        let mut push_z = vec![0i32; n];
        for i in 0..n {
            if sim_trees[i].windthrown || sim_trees[i].archetype == TreeArchetype::StandingSnag {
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
                    // Phototropic lean away from overtopping dominant neighbor toward open skylight!
                    push_x[i] += if dx >= 0 { 3 } else { -3 };
                    push_z[i] += if dz >= 0 { 3 } else { -3 };
                }
            }
        }
        for i in 0..n {
            if sim_trees[i].windthrown || sim_trees[i].archetype == TreeArchetype::StandingSnag {
                continue;
            }
            sim_trees[i].age_yr += 5;
            let growth = match sim_trees[i].archetype {
                TreeArchetype::OldGrowthSpruce | TreeArchetype::OldGrowthFir => (light_q8[i] * 52) >> 8,
                TreeArchetype::SecondGrowthSpruce => (light_q8[i] * 44) >> 8,
                TreeArchetype::RiparianAlder => (light_q8[i] * 38) >> 8,
                TreeArchetype::StandingSnag => 0,
            };
            let max_sc = match sim_trees[i].archetype {
                TreeArchetype::OldGrowthFir => 5400,
                TreeArchetype::OldGrowthSpruce => 5100,
                TreeArchetype::SecondGrowthSpruce => 4400,
                TreeArchetype::RiparianAlder => 4300,
                TreeArchetype::StandingSnag => 4200,
            };
            sim_trees[i].scale_q12 = (sim_trees[i].scale_q12 + growth).min(max_sc);
            sim_trees[i].crown_r_q8 = (340 + ((sim_trees[i].scale_q12 * 135) >> 10)).min(1120);
            sim_trees[i].lean_x_q10 = (sim_trees[i].lean_x_q10 + (push_x[i] >> 2)).clamp(-130, 130);
            sim_trees[i].lean_z_q10 = (sim_trees[i].lean_z_q10 + (push_z[i] >> 2)).clamp(-130, 130);
        }

        // (b) Historical Pacific Northwest windthrow storms & lightning snag mortality (yr 95, 165, 235)!
        if yr == 95 || yr == 165 || yr == 235 {
            let mut storm_falls = 0usize;
            let mut storm_snags = 0usize;
            for i in 6..n {
                if sim_trees[i].windthrown || sim_trees[i].archetype == TreeArchetype::StandingSnag {
                    continue;
                }
                let h = hash_u32((i as u32).wrapping_mul(7919) ^ (yr as u32).wrapping_mul(104_729) ^ seed);
                // Windthrow shallow-rooted trees in `0–55 m` corridor (`z < 14000`) -> fallen mossy nurse logs + light gaps!
                if storm_falls < 5 && sim_trees[i].z < 14000 && (h % 23) == 0 {
                    sim_trees[i].windthrown = true;
                    windfall_gaps.push(([sim_trees[i].x, sim_trees[i].y, sim_trees[i].z], sim_trees[i].cell_id, sim_trees[i].damp, yr));
                    storm_falls += 1;
                } else if storm_snags < 6 && sim_trees[i].age_yr >= 110 && (h % 19) == 7 {
                    sim_trees[i].archetype = TreeArchetype::StandingSnag;
                    storm_snags += 1;
                }
            }
        }
    }

    // Ensure rich visible foreground fallen mossy nurse logs in the `12–42 m` view corridor!
    let foreground_nurse_anchors: [([i32; 2], f64); 4] = [
        ([-1320, 4150], 0.48),
        ([1460, 4850], -0.62),
        ([-2100, 6800], 0.92),
        ([920, 7400], 0.28),
    ];
    for &([nx, nz], yaw) in &foreground_nurse_anchors {
        let (by, bw, _) = sampler.sample(nx, nz);
        if bw <= 16 {
            let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, 3900);
            builder.add_instance(0, blas_nurse_log, 0, [nx, by - 14, nz], xf, [224, 228, 214], 0, 3867, ScatterKind::ExposedRootWrack, 164);
            stats.fallen_nurse_logs += 1;
            stats.nurse_log_and_gap_saplings += 3; // 3 saplings built directly into the nurse-log ridge!
            stats.effective_leaves_fronds += nurse_fronds;
            stats.effective_triangles += blas_nurse_log.smooth_tri_count + blas_nurse_log.tri_count;
            // Cluster 2 sword ferns right along the shaded nurse-log side!
            for f_side in [-1i32, 1i32] {
                let fx = nx + f_side * 160;
                let fz = nz + 110;
                let (fby, fbw, _) = sampler.sample(fx, fz);
                if fbw <= 8 {
                    let fxf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw + (f_side as f64) * 1.1, 0.0, 0.0, 0.0, 0.0, 1180);
                    builder.add_instance(0, blas_fern, 0, [fx, fby - 4, fz], fxf, [196, 210, 188], 92, 3867, ScatterKind::SwordFern, 156);
                    stats.sword_ferns += 1;
                    stats.effective_triangles += blas_fern.smooth_tri_count + blas_fern.tri_count;
                }
            }
        }
    }

    // Emit windthrown storm nurse logs & sunlit windfall-gap saplings!
    for &(pos, cell_id, damp, fall_yr) in &windfall_gaps {
        // Prevailing SW storm fall azimuth (`~0.55 rad` ± slight terrain scatter)
        let fall_yaw = 0.55 + (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.012;
        let sc = 3400 + ((next_u32(&mut rng) % 1000) as i32);
        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(fall_yaw, 0.0, 0.0, 0.0, 0.0, sc);
        builder.add_instance(0, blas_nurse_log, 0, [pos[0], pos[1] - 14, pos[2]], xf, [220, 224, 210], 0, cell_id, ScatterKind::ExposedRootWrack, damp);
        stats.fallen_nurse_logs += 1;
        stats.nurse_log_and_gap_saplings += 3;
        stats.effective_leaves_fronds += nurse_fronds;
        stats.effective_triangles += blas_nurse_log.smooth_tri_count + blas_nurse_log.tri_count;

        // 2 additional young conifer saplings colonizing the sunlit windfall gap around the fallen log!
        let gap_age_sc = ((300 - fall_yr).clamp(40, 200) * 14 + 2200).clamp(2400, 4800);
        for gi in 0..2usize {
            let ga = fall_yaw + 1.4 + (gi as f64) * 2.3;
            let sx = pos[0] + (ga.cos() * 440.0) as i32;
            let sz = pos[2] + (ga.sin() * 440.0) as i32;
            let (sby, sbw, _) = sampler.sample(sx, sz);
            if sbw <= 8 && !inside_northlight_exclusion(sx, sz) {
                let sxf = Pga16TransformQ12::from_pga16_angles_and_scale(ga, 0.0, 0.0, 0.0, 0.0, gap_age_sc);
                builder.add_instance(0, blas_sapling, 0, [sx, sby - 8, sz], sxf, [212, 224, 206], 48, cell_id, ScatterKind::HeroSpruceTrunk, damp);
                stats.nurse_log_and_gap_saplings += 1;
                stats.effective_leaves_fronds += sap_fronds;
                stats.effective_triangles += blas_sapling.tri_count;
            }
        }
    }

    // Emit all surviving standing trees + canopy drip-line duff zones!
    let mut canopy_drip_zones: Vec<(i32, i32, i64)> = Vec::with_capacity(sim_trees.len());
    for t in &sim_trees {
        if t.windthrown {
            continue;
        }
        let (blas_t, kind, leaves_n) = match t.archetype {
            TreeArchetype::OldGrowthSpruce => {
                stats.old_growth_spruces += 1;
                (blas_og_spruce, ScatterKind::HeroSpruceTrunk, og_spruce_fronds)
            }
            TreeArchetype::OldGrowthFir => {
                stats.old_growth_firs += 1;
                (blas_og_fir, ScatterKind::HeroSpruceTrunk, og_fir_fronds)
            }
            TreeArchetype::SecondGrowthSpruce => {
                stats.second_growth_spruces += 1;
                (blas_sg_spruce, ScatterKind::HeroSpruceTrunk, sg_spruce_fronds)
            }
            TreeArchetype::RiparianAlder => {
                stats.riparian_alders += 1;
                (blas_alder, ScatterKind::HeroAlderTrunk, alder_leaves)
            }
            TreeArchetype::StandingSnag => {
                stats.standing_snags += 1;
                (blas_snag, ScatterKind::HeroSpruceTrunk, 0)
            }
        };
        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
        let lx = (f64::from(t.lean_x_q10) / 1024.0).clamp(-0.14, 0.14);
        let lz = (f64::from(t.lean_z_q10) / 1024.0).clamp(-0.14, 0.14);
        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, lx, lz, t.scale_q12);
        let tv = 208 + ((next_u32(&mut rng) & 39) as u8);
        builder.add_instance(0, blas_t, 0, [t.x, t.y - 26, t.z], xf, [tv.saturating_sub(6), tv, tv.saturating_sub(8)], 20, t.cell_id, kind, t.damp);
        stats.total_standing_trees += 1;
        stats.effective_leaves_fronds += leaves_n;
        stats.effective_triangles += blas_t.smooth_tri_count + blas_t.tri_count;

        // Record canopy drip-line radius (excluding grass beneath EVERY tree canopy!)
        let drip_r = i64::from(t.crown_r_q8);
        canopy_drip_zones.push((t.x, t.z, drip_r * drip_r));

        // Physically carpet shaded ground directly under near/midground trees (`z < 20500`) with damp brown conifer duff!
        if t.z < 20500 && stats.conifer_duff_mats < 150 {
            let duff_sc = ((t.crown_r_q8 * 4096) / 360).clamp(2800, 6200);
            let dxf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw * 0.7, 0.0, 0.0, 0.0, 0.0, duff_sc);
            builder.add_instance(0, blas_duff_mat, 0, [t.x, t.y - 6, t.z], dxf, [216, 204, 192], 0, t.cell_id, ScatterKind::DuffNeedles, t.damp.max(112));
            stats.conifer_duff_mats += 1;
            stats.effective_triangles += blas_duff_mat.smooth_tri_count;
        }
    }

    // ========================================================================
    // 4. Bank 0 Groundcover, Understory Shrubs, Eroded Cutbanks, Logjams & Sorted Cobbles (`0–48 m`)
    // ========================================================================
    for cell in &sorted_cells {
        let (cx0, cz0) = cell.world_center_xz_q8();
        if !(-5600..=6400).contains(&cx0) || !(1700..=12500).contains(&cz0) {
            continue;
        }
        let near_core = (-4200..=4600).contains(&cx0) && (1700..=10800).contains(&cz0);
        let pebble_score = cell.shore_pebble();
        let wet_bank = cell.shore_wet_bank();
        let damp = cell.bank_damp.clamp(0, 255) as u8;
        let cell_id = cell.cell_id();
        let wind_tx = (f64::from(cell.wind_x.clamp(-128, 128)) / 1024.0).clamp(-0.10, 0.10);
        let wind_tz = (f64::from(cell.wind_z.clamp(-128, 128)) / 1024.0).clamp(-0.10, 0.10);

        let pick = |rng_s: &mut u32| -> Option<(i32, i32, i32, i32, i32)> {
            let rx = cx0 - 480 + ((next_u32(rng_s) % 960) as i32);
            let rz = cz0 - 480 + ((next_u32(rng_s) % 960) as i32);
            if inside_northlight_exclusion(rx, rz) {
                return None;
            }
            let (by, bw, slp) = sampler.sample(rx, rz);
            Some((rx, rz, by, bw, slp))
        };

        // (a) Bushy Vine-Maple & Salal Understory Shrubs (`80–115` lush sub-canopy mounds!)
        if cell.water_q8 <= 8 && (cell.fern > 0 || cell.moss >= 20 || cell.conifer_duff >= 28 || cell.alder > 0) {
            let shrub_want = if near_core { 2usize } else { 1usize };
            for _ in 0..shrub_want {
                if stats.understory_shrubs >= 108 {
                    break;
                }
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    if bw <= 6 {
                        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                        let sc = 1100 + ((next_u32(&mut rng) % 760) as i32);
                        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, wind_tx * 0.4, wind_tz * 0.4, sc);
                        let tv = 204 + ((next_u32(&mut rng) & 35) as u8);
                        builder.add_instance(0, blas_shrub, 0, [rx, by - 6, rz], xf, [tv, tv, tv.saturating_sub(10)], 64, cell_id, ScatterKind::SwordFern, damp);
                        stats.understory_shrubs += 1;
                        stats.effective_leaves_fronds += shrub_leaves;
                        stats.effective_triangles += blas_shrub.tri_count;
                    }
                }
            }
        }

        // (b) Open-Sunlit Muted PNW Olive-Sedge Carpets — STRICTLY EXCLUDED INSIDE TREE CANOPY DRIP-LINES!
        let grass_driver = cell.grass * 2 + cell.sedge * 2 + if cell.water_q8 <= 18 && cell.soil >= 64 { 24 } else { 0 };
        if cell.water_q8 <= 20 && grass_driver > 0 {
            let want = if near_core { 6usize } else { 3usize };
            for _ in 0..want {
                if stats.open_meadow_sedge_carpets >= 280 {
                    break;
                }
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    if bw > 14 {
                        continue;
                    }
                    // Canopy Drip-Line Duff Exclusion Law: ZERO grass touching conifer/alder trunks!
                    let under_canopy = canopy_drip_zones.iter().any(|&(tx, tz, r2)| {
                        let dx = i64::from(rx - tx);
                        let dz = i64::from(rz - tz);
                        dx * dx + dz * dz < r2
                    });
                    if under_canopy {
                        stats.grass_blocked_by_canopy_duff += 1;
                        continue;
                    }
                    let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                    let sc = 880 + ((next_u32(&mut rng) % 480) as i32);
                    let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, wind_tx * 0.5, wind_tz * 0.5, sc);
                    let gt = 196 + ((next_u32(&mut rng) & 35) as u8);
                    builder.add_instance(0, blas_olive_sedge, 0, [rx, by - 4, rz], xf, [gt, gt, gt.saturating_sub(16)], 112, cell_id, ScatterKind::RiparianSedge, damp);
                    stats.open_meadow_sedge_carpets += 1;
                    stats.effective_triangles += blas_olive_sedge.smooth_tri_count;
                }
            }
        }

        // (c) Real Scanned Smooth-Normal Sword Ferns (`fern_02`) thriving specifically under shaded canopies & damp banks!
        let fern_driver = cell.fern * 4 + cell.conifer_duff / 3 + cell.moss + cell.bank_damp / 4;
        if cell.water_q8 <= 8 && fern_driver >= 20 {
            let fern_n = if near_core { 3usize } else { 1usize };
            for _ in 0..fern_n {
                if stats.sword_ferns >= 112 {
                    break;
                }
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    if bw <= 6 {
                        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                        let sc = 940 + ((next_u32(&mut rng) % 580) as i32);
                        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, wind_tx * 0.5, wind_tz * 0.5, sc);
                        let gt = 194 + ((next_u32(&mut rng) & 31) as u8);
                        builder.add_instance(0, blas_fern, 0, [rx, by - 4, rz], xf, [gt.saturating_sub(12), gt, gt.saturating_sub(18)], 92, cell_id, ScatterKind::SwordFern, damp);
                        stats.sword_ferns += 1;
                        stats.effective_triangles += blas_fern.smooth_tri_count + blas_fern.tri_count;
                    }
                }
            }
        }

        // (d) Undercut Eroded Riverbanks & Trapped Woody Logjams along outer cutbanks!
        let (_, _, c_slope) = sampler.sample(cx0, cz0);
        if near_core && (wet_bank || cell.bank_damp >= 110) && cell.water_q8 <= 22 {
            if c_slope >= 48 && stats.eroded_cutbanks < 26 {
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    if bw <= 16 {
                        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                        let sc = 1180 + ((next_u32(&mut rng) % 560) as i32);
                        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
                        let bh = if (stats.eroded_cutbanks & 1) == 0 { blas_cutbank } else { blas_root_tangle };
                        builder.add_instance(0, bh, 0, [rx, by - 10, rz], xf, [212, 206, 196], 0, cell_id, ScatterKind::ExposedRootWrack, damp.max(180));
                        stats.eroded_cutbanks += 1;
                        stats.effective_triangles += bh.smooth_tri_count + bh.tri_count;
                    }
                }
            }
            if (cell.wrack_load >= 16 || pebble_score >= 28 || cell.water_q8 > 0) && stats.river_logjams < 16 {
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    if bw <= 28 {
                        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                        let sc = 1320 + ((next_u32(&mut rng) % 720) as i32);
                        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
                        builder.add_instance(0, blas_logjam, 0, [rx, by - 4, rz], xf, [216, 212, 202], 0, cell_id, ScatterKind::ExposedRootWrack, 255);
                        stats.river_logjams += 1;
                        stats.effective_triangles += blas_logjam.prim_count;
                    }
                }
            }
        }

        // (e) High-Poly Smooth-Normal Granite Boulders & Steep Slope Rock Outcrops
        let rock_want = if c_slope >= 240 {
            2usize
        } else if near_core && cell.water_q8 <= 42 && (cell.soil < 205 || pebble_score >= 28 || cell.exposed_roots >= 96) {
            1usize
        } else {
            0
        };
        for _ in 0..rock_want {
            if stats.granite_boulders_outcrops >= 72 {
                break;
            }
            if let Some((rx, rz, by, bw, slp)) = pick(&mut rng) {
                if bw < 64 {
                    let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                    let pitch = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.008;
                    let roll = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.008;
                    let sc = if slp >= 240 { 1280 + ((next_u32(&mut rng) % 1080) as i32) } else { 780 + ((next_u32(&mut rng) % 680) as i32) };
                    let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, pitch, roll, 0.0, 0.0, sc);
                    let tone = 204 + ((next_u32(&mut rng) & 35) as u8);
                    let bh = if (stats.granite_boulders_outcrops & 1) == 0 { blas_boulder } else { blas_moss_rock };
                    builder.add_instance(0, bh, 0, [rx, by - 18, rz], xf, [tone, tone, tone], 0, cell_id, ScatterKind::GraniteBoulder, damp.max(if bw > 0 { 255 } else { 0 }));
                    stats.granite_boulders_outcrops += 1;
                    stats.effective_triangles += bh.smooth_tri_count;
                }
            }
        }

        // (f) Current-Sorted River Cobble & Gravel Bars (larger cobbles in faster deeper channels, finer nested bars along margins!)
        if near_core && (pebble_score >= 16 || wet_bank || cell.water_q8 > 0) {
            let cob_n = if cell.water_q8 >= 16 || pebble_score >= 64 { 14usize } else { 6usize };
            for _ in 0..cob_n {
                if stats.current_sorted_cobbles >= 310 {
                    break;
                }
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                    let pitch = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.010;
                    let roll = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.010;
                    // Hydraulic current sorting: higher-energy channel water holds larger smooth basalt cobbles!
                    let flow_size_boost = (bw.clamp(0, 64) * 5).min(240);
                    let sc = 190 + flow_size_boost + ((next_u32(&mut rng) % 380) as i32);
                    let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, pitch, roll, 0.0, 0.0, sc);
                    let base_t = 186 + ((next_u32(&mut rng) & 43) as u8);
                    let tint = [base_t.saturating_sub(4), base_t, base_t.saturating_add(4)];
                    builder.add_instance(0, blas_cobble, 0, [rx, by - 4, rz], xf, tint, 0, cell_id, ScatterKind::RiverCobble, damp.max(if bw > 0 { 255 } else { 0 }));
                    stats.current_sorted_cobbles += 1;
                    stats.effective_triangles += blas_cobble.smooth_tri_count;
                }
            }
        }
    }

    // 5. Bank 1: Museum-Grade Outward-Wound Study & Wet Charcoal Slate Terrace
    let study_stats = build_museum_study_terrace_v8_bank1(&mut builder, blas_moss_rock, seed ^ 0x570D)?;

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

/// Build the checked JSON provenance receipt `cartridges/std/materials/northlight_v8_assets.json`!
pub fn build_northlight_v8_manifest_json(
    bundle: &NorthlightV8Bundle,
    wpbr1_audit: &Wpbr1Audit,
    pbr_surfaces: &[MeasuredPbrSurfaceV7],
    live_valley_tick: usize,
) -> Value {
    json!({
        "schema": "wrela.northlight.v8.assets.v1",
        "license": "CC0-1.0",
        "liveValleyTick": live_valley_tick,
        "wbvh2": {
            "path": ".wrela-assets/northlight_v8.wbvh2",
            "magic": "WBV2",
            "version": WBVH2_VERSION,
            "stepCap": WBVH2_STEP_CAP,
            "outwardWindingEnforced": true,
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
            "ecologyStats": bundle.ecology_stats,
            "studyStats": bundle.study_stats,
        },
        "wpbr1": {
            "path": ".wrela-assets/northlight_v8.wpbr1",
            "magic": "WPB1",
            "version": WPBR1_VERSION,
            "calibratedV8": true,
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

// ============================================================================
// 6. Northlight `v8b` Polish (M10b): Terrain-Conformed Duff (ZERO Floating Discs!),
//    Strict >= 3.8 m Camera Clearance, Finer Near-Field Needle Sprays, Sunlit
//    River-Corridor Canopy Gap & Rich Foreground Riverbank Micro-Detail!
// ============================================================================

/// Hero `terrace` (`[449, 395, 1460]`) and `waterline` (`[449, 145, 3109]`) XZ camera coordinates.
const V8B_TERRACE_CAM_XZ: [i32; 2] = [449, 1460];
const V8B_WATERLINE_CAM_XZ: [i32; 2] = [449, 3109];
/// Strict `>= 3.8 m` (`973 Q8`; we use `1024 Q8 = 4.00 m`) camera clearance radius!
const V8B_CAMERA_CLEARANCE_Q8: i32 = 1024;

#[inline]
pub(crate) fn clears_v8b_cameras_xz(px: i32, pz: i32, extra_radius_q8: i32) -> bool {
    let min_r = i64::from(V8B_CAMERA_CLEARANCE_Q8 + extra_radius_q8);
    let min_r2 = min_r * min_r;
    for &[cx, cz] in &[V8B_TERRACE_CAM_XZ, V8B_WATERLINE_CAM_XZ] {
        let dx = i64::from(px - cx);
        let dz = i64::from(pz - cz);
        if dx * dx + dz * dz < min_r2 {
            return false;
        }
    }
    true
}

/// Sunlit river-corridor canopy gap (`x in [-1100..+1250], z in [1800..6600]`) PLUS a diagonal
/// late-afternoon golden sunbeam sky-slot aligned with sun `(2360, 1680, 2890)` (`dx/dz ≈ 0.817`)
/// so warm golden sunbeams illuminate the river bend, mossy boulders, shallow cobbles & hero nurse log!
#[inline]
pub(crate) fn inside_v8b_sunlit_river_corridor(px: i32, pz: i32) -> bool {
    let river_corridor = (-1100..=1250).contains(&px) && (1800..=6600).contains(&pz);
    let sunbeam_axis_x = ((pz - 4200) * 82) / 100;
    let sunbeam_notch = (2200..=16400).contains(&pz) && (px - sunbeam_axis_x).abs() <= 1450;
    river_corridor || sunbeam_notch
}

/// Near-field (`< 18 m`) **Fine Multi-Angle Sitka Spruce** BLAS: replaces coarse wide triangle paddles
/// with delicate subdivided tiered needle sprays (`half_w = 24..64 Q8 = 9..25 cm`) at varied angles!
fn build_nearfield_fine_spruce_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(2200);
    let mut rng = seed ^ 0xF1AE_5988;
    let needle_flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;
    let bark_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;

    let height_q8 = 3400.0; // ~13.3 m base
    push_flared_conifer_trunk(
        &mut prims,
        height_q8,
        66.0,
        9.0,
        36.0,
        -28.0,
        0.52,
        V8MaterialId::SpruceBark,
        [58, 48, 40],
        seed,
    );

    let n_tiers = 17usize;
    let mut sprays = 0usize;
    for ti in 0..n_tiers {
        let f = (ti as f64) / ((n_tiers - 1) as f64);
        let y_tier = height_q8 * (0.14 + 0.84 * f);
        let tx = 36.0 * (0.14 + 0.84 * f).powi(2);
        let tz = -28.0 * (0.14 + 0.84 * f).powi(2);
        let reach_tier = (620.0 * (1.0 - 0.80 * f).powf(0.84) + 78.0).clamp(72.0, 640.0);
        let n_boughs = if f < 0.60 { 7usize } else if f < 0.85 { 5usize } else { 4usize };
        let phase = (ti as f64) * 1.618_033 + f64::from(next_u32(&mut rng) & 31) * 0.02;

        for bi in 0..n_boughs {
            let az = phase
                + (bi as f64) * (std::f64::consts::TAU / (n_boughs as f64))
                + (f64::from(next_u32(&mut rng) & 31) - 16.0) * 0.015;
            let (sa, ca) = az.sin_cos();
            let reach = reach_tier * (0.80 + f64::from(next_u32(&mut rng) & 63) * 0.006);
            let droop = -124.0 * (1.0 - f) - 18.0;

            // Woody primary bough spine visible beneath delicate needle sprays!
            let b_start = [tx as i32, y_tier as i32, tz as i32];
            let b_end = [
                (tx + ca * reach * 0.82) as i32,
                (y_tier + droop * 0.82) as i32,
                (tz + sa * reach * 0.82) as i32,
            ];
            if f < 0.72 {
                prims.push(Wbvh2Prim::capsule_raw(
                    b_start,
                    b_end,
                    (11.0 * (1.0 - 0.55 * f)) as i32,
                    3,
                    V8MaterialId::SpruceBark as u16,
                    bark_flags,
                    (ti * 19 + bi) as i32,
                    0,
                    [56, 46, 38],
                    230,
                ));
            }

            // 9 delicate subdivided multi-angle lateral & terminal needle sprigs per bough!
            for si in 0..9usize {
                let frac = 0.14 + (si as f64) * 0.10;
                let side = if si == 8 {
                    0.0
                } else if (si & 1) == 0 {
                    1.0
                } else {
                    -1.0
                };
                let sprig_az = az + side * (0.48 + f64::from(next_u32(&mut rng) & 15) * 0.02);
                let (ssa, cca) = sprig_az.sin_cos();
                let srx = -ssa;
                let srz = cca;
                let bx = tx + ca * reach * frac;
                let by = y_tier + droop * frac + (f64::from(next_u32(&mut rng) & 15) - 8.0);
                let bz = tz + sa * reach * frac;
                let len = (118.0 * (1.0 - 0.35 * f) * (1.05 - 0.25 * frac)).clamp(48.0, 128.0);
                let hw = (len * 0.46).clamp(22.0, 58.0);
                let pitch_y = -18.0 + (f * 32.0) + (f64::from(next_u32(&mut rng) & 15) - 8.0);
                let crest = 14.0 + f64::from(next_u32(&mut rng) & 7);

                let p0 = [bx as i32, by as i32, bz as i32];
                let pt = [(bx + cca * len) as i32, (by + pitch_y) as i32, (bz + ssa * len) as i32];
                let pmx = bx + cca * len * 0.50;
                let pmy = by + pitch_y * 0.45;
                let pmz = bz + ssa * len * 0.50;
                let pl = [(pmx - srx * hw) as i32, (pmy + crest) as i32, (pmz - srz * hw) as i32];
                let pr = [(pmx + srx * hw) as i32, (pmy - crest * 0.55) as i32, (pmz + srz * hw) as i32];

                let v = ((next_u32(&mut rng) & 15) as i32) - 8;
                let sun_b = ((f * 16.0) as i32) + if si >= 6 { 5 } else { 0 };
                let col = [
                    (20 + (v >> 1) + (sun_b >> 1)).clamp(14, 46) as u8,
                    (46 + v + sun_b).clamp(26, 76) as u8,
                    (24 + (v >> 1) + (sun_b >> 2)).clamp(14, 46) as u8,
                ];
                if let Some(t1) = Wbvh2Prim::flat_triangle_raw(p0, pl, pt, V8MaterialId::SpruceNeedle as u16, needle_flags, col, 146, None) {
                    prims.push(t1);
                }
                if let Some(t2) = Wbvh2Prim::flat_triangle_raw(p0, pt, pr, V8MaterialId::SpruceNeedle as u16, needle_flags, col, 152, None) {
                    prims.push(t2);
                }
                sprays += 1;
            }
        }
    }
    (prims, sprays)
}

/// Natural Ground-Hugging **Mossy Nurse Log + Flattened Root Mound + Delicate Ridge Saplings**!
/// Eliminates `v8`'s round bowling-ball sphere at the root end; sinks belly `-18 Q8` so both ends hug slopes!
pub(crate) fn build_v8b_natural_nurse_log_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(540);
    let mut rng = seed ^ 0x6085_E8B1;
    let wood_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    let sap_flags = MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE;

    // 1. Compact organic curved decaying trunk (`x in [-420..+460]` = `3.4 m`, belly sunk to `y = -18`)
    let rings = 10usize;
    let segs = 12usize;
    let mut grid: Vec<Vec<([i32; 3], [i32; 3], [i32; 2])>> = Vec::with_capacity(rings + 1);
    for ri in 0..=rings {
        let f = (ri as f64) / (rings as f64);
        let x = -420.0 + f * 880.0;
        let base_r = 58.0 - 24.0 * f;
        let z_bend = (f * std::f64::consts::PI).sin() * 34.0;
        let mut ring = Vec::with_capacity(segs + 1);
        for si in 0..=segs {
            let a = (si as f64) * std::f64::consts::TAU / (segs as f64);
            let flute = 1.0 + 0.14 * (3.0 * a + f * 4.0).sin() + 0.08 * (5.0 * a - f * 3.0).cos();
            let rad = base_r * flute;
            // Sunk deeply into soil so lower belly extends well below y=0 -> ZERO floating edges!
            let p = [
                x.round() as i32,
                (base_r * 0.36 + a.sin() * rad).round() as i32,
                (z_bend + a.cos() * rad).round() as i32,
            ];
            let n = normalize_q9_int(0, (a.sin() * 4096.0).round() as i64, (a.cos() * 4096.0).round() as i64);
            let uv = [(f * 4.0 * 4096.0).round() as i32, ((si as f64) / (segs as f64) * 2.0 * 4096.0).round() as i32];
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
            let is_top_moss = n00[1] > 160 || n11[1] > 160;
            let mat = if is_top_moss { V8MaterialId::RiparianMoss } else { V8MaterialId::NurseLogWood };
            let col = if is_top_moss { [42, 64, 28] } else { [62, 48, 36] };
            let rgh = if is_top_moss { 226 } else { 234 };
            if let Some(t1) = Wbvh2Prim::smooth_triangle_raw(p00, p10, p11, n00, n10, n11, u00, u10, u11, mat as u16, wood_flags, col, rgh, true) {
                prims.push(t1);
            }
            if let Some(t2) = Wbvh2Prim::smooth_triangle_raw(p00, p11, p01, n00, n11, n01, u00, u11, u01, mat as u16, wood_flags, col, rgh, true) {
                prims.push(t2);
            }
        }
    }

    // 2. Irregular low gnarled root-crown collar (ZERO round bowling-ball sphere!) hugging soil cleanly!
    push_v8_beveled_box(&mut prims, -430, -24, 42, 0, 44, 62, 16, 0.22, 1.4, 1.4, [0.1, 0.2], V8MaterialId::ErodedBankSoil, wood_flags, [60, 48, 34], 238);
    for rk in 0..14usize {
        let ang = -1.35 + (rk as f64) * (2.70 / 13.0);
        let len = 84.0 + f64::from(next_u32(&mut rng) & 63) * 1.1;
        let lift = if (rk % 3) == 0 { 42 + ((next_u32(&mut rng) & 31) as i32) } else { -12 };
        let p0 = [-415, 22, (ang.sin() * 24.0) as i32];
        let mid = [-445 - (ang.cos() * len * 0.45) as i32, 18 + lift / 2, (ang.sin() * len * 0.65) as i32];
        let tip = [-460 - (ang.cos() * len) as i32, lift.min(48), (ang.sin() * len) as i32];
        prims.push(Wbvh2Prim::capsule_raw(p0, mid, 16, 9, V8MaterialId::ExposedRootWrack as u16, wood_flags, (rk * 17) as i32, 0, [66, 52, 38], 232));
        prims.push(Wbvh2Prim::capsule_raw(mid, tip, 9, 4, V8MaterialId::ExposedRootWrack as u16, wood_flags, (rk * 23 + 3) as i32, 0, [60, 48, 34], 234));
    }

    // 3. THREE delicate fine-sprig young conifer saplings (`SaplingNeedle = 25`) rooted in the mossy ridge!
    let mut sapling_fronds = 0usize;
    for &(sx, sz, sh) in &[(-190i32, 18i32, 260i32), (60, 34, 320), (290, 18, 220)] {
        let base_y = 66;
        prims.push(Wbvh2Prim::capsule_raw([sx, base_y - 14, sz], [sx, base_y + sh, sz], 6, 2, V8MaterialId::SpruceBark as u16, wood_flags, sx, 0, [60, 46, 36], 228));
        for ti in 0..6usize {
            let f = (ti as f64) / 5.0;
            let yt = base_y + 44 + ((sh - 56) as f64 * f) as i32;
            let reach = (96.0 * (1.0 - 0.72 * f) + 22.0).clamp(22.0, 102.0);
            for bi in 0..6usize {
                let az = (ti as f64) * 1.45 + (bi as f64) * (std::f64::consts::TAU / 6.0);
                let (sa, ca) = az.sin_cos();
                let rx = -sa;
                let rz = ca;
                let p0 = [sx, yt, sz];
                let pt = [sx + (ca * reach) as i32, yt - 10 + (f * 20.0) as i32, sz + (sa * reach) as i32];
                let pl = [sx + (ca * reach * 0.52 - rx * reach * 0.34) as i32, yt + 10, sz + (sa * reach * 0.52 - rz * reach * 0.34) as i32];
                let pr = [sx + (ca * reach * 0.52 + rx * reach * 0.34) as i32, yt - 4, sz + (sa * reach * 0.52 + rz * reach * 0.34) as i32];
                let col = [28, (60 + ((f * 14.0) as u8)), 28];
                if let Some(t1) = Wbvh2Prim::flat_triangle_raw(p0, pl, pt, V8MaterialId::SaplingNeedle as u16, sap_flags, col, 138, None) {
                    prims.push(t1);
                }
                if let Some(t2) = Wbvh2Prim::flat_triangle_raw(p0, pt, pr, V8MaterialId::SaplingNeedle as u16, sap_flags, col, 144, None) {
                    prims.push(t2);
                }
                sapling_fronds += 1;
            }
        }
    }
    (prims, sapling_fronds)
}

/// Emit a **per-vertex world-space terrain-conformed `ConiferDuff` blanket** (`mat = 9`) around `(tx, tz)`:
/// - Strictly omitted on slopes `> 0.12` (`slope_q8 > 32` per cell -> terrain shader handles steeper slopes!)
/// - Interior vertices sit at exact `bed_y(wx, wz) + 2 Q8` (`+8 mm`),
/// - Outer perimeter vertices tuck strictly BELOW terrain at `bed_y(wx, wz) - 7 Q8` (`-27 mm`),
/// mathematically guaranteeing **ZERO hovering brown saucers anywhere in the valley**!
pub(crate) fn push_terrain_conformed_duff_patch(
    out: &mut Vec<Wbvh2Prim>,
    sampler: &ValleySampler64,
    tx: i32,
    tz: i32,
    radius_q8: f64,
    rng: &mut u32,
) -> bool {
    let (_, bw_c, slp_c) = sampler.sample(tx, tz);
    // Strict slope threshold (`<= 0.12` grade, i.e., `<= 120 Q8` across a 1024 Q8 = 4 m cell!)
    if bw_c > 2 || slp_c > 120 {
        return false;
    }
    let segs = 12usize;
    let r_inner = radius_q8 * 0.56;
    let r_outer = radius_q8;
    // Reject if any perimeter point drops into water or hits a steep bank!
    for si in 0..segs {
        let a = (si as f64) * std::f64::consts::TAU / (segs as f64);
        let wx = tx + (a.cos() * r_outer).round() as i32;
        let wz = tz + (a.sin() * r_outer).round() as i32;
        let (_, bw_p, slp_p) = sampler.sample(wx, wz);
        if bw_p > 0 || slp_p > 135 {
            return false;
        }
    }

    let sample_terrain_norm = |wx: i32, wz: i32| -> [i32; 3] {
        let (hx0, _, _) = sampler.sample(wx - 48, wz);
        let (hx1, _, _) = sampler.sample(wx + 48, wz);
        let (hz0, _, _) = sampler.sample(wx, wz - 48);
        let (hz1, _, _) = sampler.sample(wx, wz + 48);
        normalize_q9_int(i64::from(hx0 - hx1) * 42, 4096, i64::from(hz0 - hz1) * 42)
    };
    let uv_at = |wx: i32, wz: i32| -> [i32; 2] {
        [((f64::from(wx) / 256.0) * 4096.0).round() as i32, ((f64::from(wz) / 256.0) * 4096.0).round() as i32]
    };

    let (cy, _, _) = sampler.sample(tx, tz);
    let c_pt = [tx, cy + 3, tz];
    let c_n = sample_terrain_norm(tx, tz);
    let c_uv = uv_at(tx, tz);

    let mut inner_ring = Vec::with_capacity(segs + 1);
    let mut outer_ring = Vec::with_capacity(segs + 1);
    for si in 0..=segs {
        let a = (si as f64) * std::f64::consts::TAU / (segs as f64);
        let jitter = 0.88 + 0.22 * ((3.0 * a + f64::from(tx & 31)).sin() * 0.5 + 0.5);
        let ix = tx + (a.cos() * r_inner * jitter).round() as i32;
        let iz = tz + (a.sin() * r_inner * jitter).round() as i32;
        let (iy, _, _) = sampler.sample(ix, iz);
        inner_ring.push(([ix, iy + 2, iz], sample_terrain_norm(ix, iz), uv_at(ix, iz)));

        let ox = tx + (a.cos() * r_outer * jitter).round() as i32;
        let oz = tz + (a.sin() * r_outer * jitter).round() as i32;
        let (oy, _, _) = sampler.sample(ox, oz);
        // Perimeter tucked `-7 Q8` (`-27 mm`) BELOW terrain surface -> ZERO floating lip!
        outer_ring.push(([ox, oy - 7, oz], sample_terrain_norm(ox, oz), uv_at(ox, oz)));
    }

    let duff_flags = MAT_FLAG_POROUS_WETTABLE;
    for si in 0..segs {
        let (p0, n0, u0) = inner_ring[si];
        let (p1, n1, u1) = inner_ring[si + 1];
        let (q0, qn0, qu0) = outer_ring[si];
        let (q1, qn1, qu1) = outer_ring[si + 1];
        let v = ((next_u32(rng) & 15) as i32) - 8;
        let col = [(64 + v).clamp(44, 82) as u8, (48 + (v >> 1)).clamp(32, 64) as u8, (32 + (v >> 1)).clamp(20, 46) as u8];
        if let Some(t) = Wbvh2Prim::smooth_triangle_raw(c_pt, p1, p0, c_n, n1, n0, c_uv, u1, u0, V8MaterialId::ConiferDuff as u16, duff_flags, col, 236, true) {
            out.push(t);
        }
        if let Some(t1) = Wbvh2Prim::smooth_triangle_raw(p0, p1, q1, n0, n1, qn1, u0, u1, qu1, V8MaterialId::ConiferDuff as u16, duff_flags, col, 238, true) {
            out.push(t1);
        }
        if let Some(t2) = Wbvh2Prim::smooth_triangle_raw(p0, q1, q0, n0, qn1, qn0, u0, qu1, qu0, V8MaterialId::ConiferDuff as u16, duff_flags, col, 238, true) {
            out.push(t2);
        }
    }
    true
}

/// Build the **Northlight `v8b` Polish `WBVH2`** (M10b):
/// - Preserves Bank 1 Study Interior 100% bit-for-bit identically to `v8`,
/// - Eliminates hovering hillside `ConiferDuff` saucers via per-vertex terrain conformation + slope gate,
/// - Enforces strict `>= 3.8 m` (`1024 Q8`) + crown clearance around BOTH `terrace` & `waterline` cameras,
/// - Uses delicate multi-angle near-field Sitka spruce needle sprays (`build_nearfield_fine_spruce_blas`),
/// - Opens a sunlit river-corridor canopy gap (`x in [-1100..+1250], z in [1800..6600]` + sunbeam notch)
///   and restores lush foreground mossy river boulders, current-sorted shallow Beer-Lambert river cobbles,
///   ground-hugging sloped mossy nurse logs, and shoreline sword ferns / sedge tussocks!
pub fn build_northlight_v8b_wbvh2(
    cells: &[ValleyCellMicroSample],
    scans: Option<&V7ExternalScans>,
    seed: u32,
) -> Result<NorthlightV8Bundle, String> {
    if cells.is_empty() {
        return Err("cannot build Northlight v8b WBVH2 from empty Valley__Cell slice".into());
    }
    let mut sorted_cells: Vec<ValleyCellMicroSample> = cells.to_vec();
    sorted_cells.sort_by_key(|c| (c.v, c.u));
    let sampler = ValleySampler64::from_cells(&sorted_cells);
    let mut builder = Wbvh2Builder::new();
    let mut rng = seed ^ 0x42A1_08B0;

    // 1. Outward-Wound High-Poly Photogrammetry BLASes
    let fallback_boulder = generate_cc0_boulder_mesh(seed ^ 0xB01D, 2);
    let fallback_cobble = generate_cc0_single_cobble_mesh(seed ^ 0xC0BB);

    let boulder_prims = mesh_to_smooth_wbvh2_prims_v8(
        scans.map(|s| &s.boulder.0).unwrap_or(&fallback_boulder),
        136.0, 1.8, V8MaterialId::GraniteBoulder as u16,
        MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE, [206, 210, 214], 8,
    )?;
    let blas_boulder = builder.add_blas(boulder_prims, 4)?;

    let moss_rock_prims = mesh_to_smooth_wbvh2_prims_v8(
        scans.map(|s| &s.moss_rock.0).unwrap_or(&fallback_boulder),
        132.0, 1.8, V8MaterialId::GraniteBoulder as u16,
        MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE, [196, 204, 192], 10,
    )?;
    let blas_moss_rock = builder.add_blas(moss_rock_prims, 4)?;

    let cobble_prims = mesh_to_smooth_wbvh2_prims_v8(
        scans.map(|s| &s.cobble.0).unwrap_or(&fallback_cobble),
        56.0, 1.5, V8MaterialId::RiverCobble as u16,
        MAT_FLAG_POROUS_WETTABLE, [206, 208, 214], 4,
    )?;
    let blas_cobble = builder.add_blas(cobble_prims, 4)?;

    let blas_fern = if let Some(s) = scans {
        let p = mesh_to_smooth_wbvh2_prims_v8(
            &s.fern.0, 114.0, 1.0, V8MaterialId::SwordFern as u16,
            MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE,
            [148, 174, 138], 12,
        )?;
        builder.add_blas(p, 4)?
    } else {
        let p: Vec<Wbvh2Prim> = build_sword_fern_blas(seed ^ 0xFE82).into_iter().map(Wbvh2Prim::from_wbvh1).collect();
        builder.add_blas(p, 4)?
    };

    let blas_root_tangle = if let Some(s) = scans {
        let p = mesh_to_smooth_wbvh2_prims_v8(
            &s.root_cluster.0, 128.0, 1.6, V8MaterialId::ExposedRootWrack as u16,
            MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE, [178, 174, 160], 14,
        )?;
        builder.add_blas(p, 4)?
    } else {
        builder.add_blas(build_eroded_cutbank_blas(seed ^ 0x8007), 4)?
    };

    // 2. Refined Botanical BLASes (including dedicated near-field delicate needle-spray Sitka spruce!)
    let (nf_spruce_p, nf_spruce_sprays) = build_nearfield_fine_spruce_blas(seed ^ 0xF1AE);
    let blas_nf_spruce = builder.add_blas(nf_spruce_p, 6)?;

    let (og_spruce_p, og_spruce_fronds) = build_old_growth_conifer_blas(false, seed ^ 0x517C);
    let blas_og_spruce = builder.add_blas(og_spruce_p, 6)?;

    let (og_fir_p, og_fir_fronds) = build_old_growth_conifer_blas(true, seed ^ 0xD006);
    let blas_og_fir = builder.add_blas(og_fir_p, 6)?;

    let (sg_spruce_p, sg_spruce_fronds) = build_second_growth_spruce_blas(seed ^ 0x26D0);
    let blas_sg_spruce = builder.add_blas(sg_spruce_p, 6)?;

    let (alder_p, alder_leaves) = build_multistem_riparian_alder_blas(seed ^ 0xA1DE);
    let blas_alder = builder.add_blas(alder_p, 6)?;

    let blas_snag = builder.add_blas(build_storm_snapped_snag_blas(seed ^ 0x56A6), 4)?;

    let (nurse_p, nurse_fronds) = build_v8b_natural_nurse_log_blas(seed ^ 0x6085);
    let blas_nurse_log = builder.add_blas(nurse_p, 4)?;

    let (shrub_p, shrub_leaves) = build_bushy_understory_shrub_blas(seed ^ 0x5A1A);
    let blas_shrub = builder.add_blas(shrub_p, 4)?;

    let (sap_p, sap_fronds) = build_windfall_sapling_blas(seed ^ 0x5A91);
    let blas_sapling = builder.add_blas(sap_p, 4)?;

    let blas_logjam = builder.add_blas(build_river_logjam_blas(seed ^ 0x1064), 4)?;
    let blas_cutbank = builder.add_blas(build_eroded_cutbank_blas(seed ^ 0xEB0D), 4)?;
    let blas_olive_sedge = builder.add_blas(build_pnw_olive_sedge_carpet_blas(seed ^ 0x68A5), 4)?;

    // ========================================================================
    // 3. 300-Year Forest History with Sunlit River-Corridor Gap & Camera Clearance
    // ========================================================================
    let mut stats = V8EcologicalHistoryStats {
        simulated_years: 300,
        simulation_epochs: 60,
        ..Default::default()
    };
    let mut sim_trees: Vec<SimTree> = Vec::with_capacity(320);

    // Framing old-growth & riparian alder anchors positioned OUTSIDE both camera clearance bubbles
    // and flanking (NOT shading!) the golden-hour sunlit river bend!
    let hero_seeds: [([i32; 2], TreeArchetype, i32); 6] = [
        ([-1950, 4850], TreeArchetype::RiparianAlder, 95),     // Left-bank leaning multi-stem red alder
        ([-2520, 5850], TreeArchetype::OldGrowthSpruce, 240),  // Left-shoulder 240-yr Sitka spruce
        ([2680, 4850], TreeArchetype::RiparianAlder, 88),      // Far-right bank alder (flanking sunbeam!)
        ([4180, 6800], TreeArchetype::OldGrowthFir, 225),      // Right-ridge towering Douglas fir (outside sun shaft!)
        ([-1580, 8200], TreeArchetype::OldGrowthSpruce, 210),  // Mid-left creek-bend spruce
        ([-480, 9400], TreeArchetype::StandingSnag, 265),      // Dramatic weathered dead snag silhouette!
    ];
    for &([hx, hz], arch, init_age) in &hero_seeds {
        let (by, bw, _) = sampler.sample(hx, hz);
        let crown_r = match arch {
            TreeArchetype::OldGrowthSpruce | TreeArchetype::OldGrowthFir => 900,
            TreeArchetype::RiparianAlder => 640,
            TreeArchetype::StandingSnag => 360,
            _ => 620,
        };
        if bw <= 16 && clears_v8b_cameras_xz(hx, hz, crown_r) {
            sim_trees.push(SimTree {
                x: hx, y: by, z: hz, archetype: arch, age_yr: init_age,
                scale_q12: if matches!(arch, TreeArchetype::OldGrowthSpruce | TreeArchetype::OldGrowthFir) { 4100 } else { 3500 },
                crown_r_q8: crown_r, lean_x_q10: 0, lean_z_q10: 0, windthrown: false, cell_id: 3867, damp: 128,
            });
        }
    }

    let mut band_cells: Vec<ValleyCellMicroSample> = sorted_cells.clone();
    band_cells.sort_by_key(|c| (c.world_center_xz_q8().1, c.world_center_xz_q8().0.abs()));

    for &(z_lo, z_hi, band_cap, attempts, min_sp) in &[
        (2600i32, 15200i32, 140usize, 3usize, 1080i64),
        (15201i32, 37200i32, 305usize, 2usize, 820i64),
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
            if cx0.abs() > max_x || cell.water_q8 > 14 {
                continue;
            }
            for _ in 0..attempts {
                if sim_trees.len() >= band_cap {
                    break;
                }
                let rx = cx0 - 480 + ((next_u32(&mut rng) % 960) as i32);
                let rz = cz0 - 480 + ((next_u32(&mut rng) % 960) as i32);
                // Enforce study exclusion + sunlit river-corridor canopy gap + >= 3.8 m + crown camera clearance!
                if inside_northlight_exclusion(rx, rz)
                    || inside_v8b_sunlit_river_corridor(rx, rz)
                    || !clears_v8b_cameras_xz(rx, rz, 920)
                {
                    continue;
                }
                let (by, bw, slp) = sampler.sample(rx, rz);
                if bw > 10 || slp > 420 {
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
                let arch = if is_riparian && (next_u32(&mut rng) % 100) < 42 {
                    TreeArchetype::RiparianAlder
                } else {
                    let s_roll = next_u32(&mut rng) % 100;
                    if s_roll < 42 {
                        TreeArchetype::OldGrowthSpruce
                    } else if s_roll < 78 {
                        TreeArchetype::OldGrowthFir
                    } else {
                        TreeArchetype::SecondGrowthSpruce
                    }
                };
                let init_age = 10 + ((next_u32(&mut rng) % 60) as i32);
                sim_trees.push(SimTree {
                    x: rx, y: by, z: rz, archetype: arch, age_yr: init_age,
                    scale_q12: 1800, crown_r_q8: 420,
                    lean_x_q10: ((next_u32(&mut rng) & 63) as i32) - 32,
                    lean_z_q10: ((next_u32(&mut rng) & 63) as i32) - 32,
                    windthrown: false,
                    cell_id: cell.cell_id(),
                    damp: cell.bank_damp.clamp(0, 255) as u8,
                });
            }
        }
    }

    // 60 deterministic 5-year Palubicki light-competition & windthrow disturbance epochs (300 years)
    let mut windfall_gaps: Vec<([i32; 3], u16, u8, i32)> = Vec::new();
    for epoch in 1..=60i32 {
        let yr = epoch * 5;
        let n = sim_trees.len();
        let mut light_q8 = vec![256i32; n];
        let mut push_x = vec![0i32; n];
        let mut push_z = vec![0i32; n];
        for i in 0..n {
            if sim_trees[i].windthrown || sim_trees[i].archetype == TreeArchetype::StandingSnag {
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
                    push_x[i] += if dx >= 0 { 3 } else { -3 };
                    push_z[i] += if dz >= 0 { 3 } else { -3 };
                }
            }
        }
        for i in 0..n {
            if sim_trees[i].windthrown || sim_trees[i].archetype == TreeArchetype::StandingSnag {
                continue;
            }
            sim_trees[i].age_yr += 5;
            let growth = match sim_trees[i].archetype {
                TreeArchetype::OldGrowthSpruce | TreeArchetype::OldGrowthFir => (light_q8[i] * 50) >> 8,
                TreeArchetype::SecondGrowthSpruce => (light_q8[i] * 42) >> 8,
                TreeArchetype::RiparianAlder => (light_q8[i] * 36) >> 8,
                TreeArchetype::StandingSnag => 0,
            };
            let max_sc = match sim_trees[i].archetype {
                TreeArchetype::OldGrowthFir => 5200,
                TreeArchetype::OldGrowthSpruce => 4900,
                TreeArchetype::SecondGrowthSpruce => 4200,
                TreeArchetype::RiparianAlder => 4100,
                TreeArchetype::StandingSnag => 4200,
            };
            sim_trees[i].scale_q12 = (sim_trees[i].scale_q12 + growth).min(max_sc);
            sim_trees[i].crown_r_q8 = (340 + ((sim_trees[i].scale_q12 * 130) >> 10)).min(1060);
            sim_trees[i].lean_x_q10 = (sim_trees[i].lean_x_q10 + (push_x[i] >> 2)).clamp(-125, 125);
            sim_trees[i].lean_z_q10 = (sim_trees[i].lean_z_q10 + (push_z[i] >> 2)).clamp(-125, 125);
        }
        if yr == 95 || yr == 165 || yr == 235 {
            let mut storm_falls = 0usize;
            let mut storm_snags = 0usize;
            for i in 6..n {
                if sim_trees[i].windthrown || sim_trees[i].archetype == TreeArchetype::StandingSnag {
                    continue;
                }
                let h = hash_u32((i as u32).wrapping_mul(7919) ^ (yr as u32).wrapping_mul(104_729) ^ seed);
                if storm_falls < 5 && sim_trees[i].z < 14500 && (h % 21) == 0 {
                    sim_trees[i].windthrown = true;
                    windfall_gaps.push(([sim_trees[i].x, sim_trees[i].y, sim_trees[i].z], sim_trees[i].cell_id, sim_trees[i].damp, yr));
                    storm_falls += 1;
                } else if storm_snags < 6 && sim_trees[i].age_yr >= 110 && (h % 19) == 7 {
                    sim_trees[i].archetype = TreeArchetype::StandingSnag;
                    storm_snags += 1;
                }
            }
        }
    }

    // Helper: place a ground-hugging sloped mossy nurse log whose roll tilts along local terrain slope!
    let place_sloped_nurse_log = |b: &mut Wbvh2Builder, st: &mut V8EcologicalHistoryStats, nx: i32, nz: i32, yaw: f64, sc: i32, cell_id: u16, damp: u8| {
        if !clears_v8b_cameras_xz(nx, nz, 360) {
            return;
        }
        let (by, bw, slp) = sampler.sample(nx, nz);
        if bw > 14 || slp > 220 {
            return;
        }
        let half_len = 420.0 * (f64::from(sc) / 4096.0);
        let (sy, cy) = yaw.sin_cos();
        let (y0, _, _) = sampler.sample(nx - (cy * half_len) as i32, nz - (sy * half_len) as i32);
        let (y1, _, _) = sampler.sample(nx + (cy * half_len) as i32, nz + (sy * half_len) as i32);
        // Tilt local +X log axis cleanly along exact terrain slope so BOTH ends hug the ground!
        let slope_roll = f64::from(y1 - y0).atan2(2.0 * half_len).clamp(-0.24, 0.24);
        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, slope_roll, 0.0, 0.0, sc);
        let y_seat = by.min((y0 + y1) / 2) - 10;
        b.add_instance(0, blas_nurse_log, 0, [nx, y_seat, nz], xf, [220, 224, 210], 0, cell_id, ScatterKind::ExposedRootWrack, damp);
        st.fallen_nurse_logs += 1;
        st.nurse_log_and_gap_saplings += 3;
        st.effective_leaves_fronds += nurse_fronds;
        st.effective_triangles += blas_nurse_log.smooth_tri_count + blas_nurse_log.tri_count;
    };

    // Curated hero sunlit mossy nurse logs framing the foreground riverbank cleanly!
    for &([nx, nz], yaw) in &[
        ([-1180, 4450], 0.36),
        ([1240, 4880], -0.48),
        ([-1880, 6900], 0.72),
        ([880, 7500], 0.24),
    ] {
        place_sloped_nurse_log(&mut builder, &mut stats, nx, nz, yaw, 3750, 3867, 172);
        // Surround hero nurse log with lush sword ferns & shoreline sedge!
        for &(dx, dz) in &[(-160, 120), (140, 130), (0, -140)] {
            let fx = nx + dx;
            let fz = nz + dz;
            let (fby, fbw, _) = sampler.sample(fx, fz);
            if fbw <= 8 && clears_v8b_cameras_xz(fx, fz, 120) {
                let fxf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw + f64::from(dx) * 0.01, 0.0, 0.0, 0.0, 0.0, 1180);
                builder.add_instance(0, blas_fern, 0, [fx, fby - 4, fz], fxf, [192, 206, 184], 92, 3867, ScatterKind::SwordFern, 168);
                stats.sword_ferns += 1;
                stats.effective_triangles += blas_fern.smooth_tri_count + blas_fern.tri_count;
            }
        }
    }

    // Windthrown storm nurse logs & sunlit windfall-gap saplings
    for &(pos, cell_id, damp, fall_yr) in &windfall_gaps {
        let fall_yaw = 0.52 + (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.012;
        let sc = 3300 + ((next_u32(&mut rng) % 900) as i32);
        place_sloped_nurse_log(&mut builder, &mut stats, pos[0], pos[2], fall_yaw, sc, cell_id, damp);
        let gap_age_sc = ((300 - fall_yr).clamp(40, 200) * 14 + 2200).clamp(2400, 4400);
        for gi in 0..2usize {
            let ga = fall_yaw + 1.4 + (gi as f64) * 2.3;
            let sx = pos[0] + (ga.cos() * 440.0) as i32;
            let sz = pos[2] + (ga.sin() * 440.0) as i32;
            let (sby, sbw, _) = sampler.sample(sx, sz);
            if sbw <= 8 && !inside_northlight_exclusion(sx, sz) && clears_v8b_cameras_xz(sx, sz, 220) {
                let sxf = Pga16TransformQ12::from_pga16_angles_and_scale(ga, 0.0, 0.0, 0.0, 0.0, gap_age_sc);
                builder.add_instance(0, blas_sapling, 0, [sx, sby - 8, sz], sxf, [210, 222, 204], 48, cell_id, ScatterKind::HeroSpruceTrunk, damp);
                stats.nurse_log_and_gap_saplings += 1;
                stats.effective_leaves_fronds += sap_fronds;
                stats.effective_triangles += blas_sapling.tri_count;
            }
        }
    }

    // Emit standing trees (near-field conifers use fine multi-angle needle-spray `blas_nf_spruce`!)
    // AND build ONE shared world-space terrain-conformed `ConiferDuff` BLAS (`ZERO` hovering saucers!)
    let mut canopy_drip_zones: Vec<(i32, i32, i64)> = Vec::with_capacity(sim_trees.len());
    let mut conformed_duff_prims: Vec<Wbvh2Prim> = Vec::with_capacity(2800);
    for t in &sim_trees {
        if t.windthrown {
            continue;
        }
        let near_field = t.z < 8600;
        let (blas_t, kind, leaves_n) = match t.archetype {
            TreeArchetype::OldGrowthSpruce => {
                stats.old_growth_spruces += 1;
                if near_field {
                    (blas_nf_spruce, ScatterKind::HeroSpruceTrunk, nf_spruce_sprays)
                } else {
                    (blas_og_spruce, ScatterKind::HeroSpruceTrunk, og_spruce_fronds)
                }
            }
            TreeArchetype::OldGrowthFir => {
                stats.old_growth_firs += 1;
                if near_field {
                    (blas_nf_spruce, ScatterKind::HeroSpruceTrunk, nf_spruce_sprays)
                } else {
                    (blas_og_fir, ScatterKind::HeroSpruceTrunk, og_fir_fronds)
                }
            }
            TreeArchetype::SecondGrowthSpruce => {
                stats.second_growth_spruces += 1;
                if near_field {
                    (blas_nf_spruce, ScatterKind::HeroSpruceTrunk, nf_spruce_sprays)
                } else {
                    (blas_sg_spruce, ScatterKind::HeroSpruceTrunk, sg_spruce_fronds)
                }
            }
            TreeArchetype::RiparianAlder => {
                stats.riparian_alders += 1;
                (blas_alder, ScatterKind::HeroAlderTrunk, alder_leaves)
            }
            TreeArchetype::StandingSnag => {
                stats.standing_snags += 1;
                (blas_snag, ScatterKind::HeroSpruceTrunk, 0)
            }
        };
        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
        let lx = (f64::from(t.lean_x_q10) / 1024.0).clamp(-0.14, 0.14);
        let lz = (f64::from(t.lean_z_q10) / 1024.0).clamp(-0.14, 0.14);
        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, lx, lz, t.scale_q12);
        let tv = 208 + ((next_u32(&mut rng) & 39) as u8);
        builder.add_instance(0, blas_t, 0, [t.x, t.y - 26, t.z], xf, [tv.saturating_sub(6), tv, tv.saturating_sub(8)], 20, t.cell_id, kind, t.damp);
        stats.total_standing_trees += 1;
        stats.effective_leaves_fronds += leaves_n;
        stats.effective_triangles += blas_t.smooth_tri_count + blas_t.tri_count;

        let drip_r = i64::from(t.crown_r_q8);
        canopy_drip_zones.push((t.x, t.z, drip_r * drip_r));

        // Strictly terrain-conformed duff blanket ONLY on gentle benches (`slope <= 0.12`, outer rim tucked `-27 mm`!)
        if t.z < 18500 && stats.conifer_duff_mats < 90 {
            let r_duff = f64::from(t.crown_r_q8).clamp(280.0, 560.0);
            if push_terrain_conformed_duff_patch(&mut conformed_duff_prims, &sampler, t.x, t.z, r_duff, &mut rng) {
                stats.conifer_duff_mats += 1;
            }
        }
    }
    if !conformed_duff_prims.is_empty() {
        stats.effective_triangles += conformed_duff_prims.len();
        let blas_conformed_duff = builder.add_blas(conformed_duff_prims, 4)?;
        let id_xf = Pga16TransformQ12::from_pga16_angles_and_scale(0.0, 0.0, 0.0, 0.0, 0.0, 4096);
        builder.add_instance(0, blas_conformed_duff, 0, [0, 0, 0], id_xf, [216, 204, 192], 0, 3867, ScatterKind::DuffNeedles, 148);
    }

    // ========================================================================
    // 4. Foreground-First Rich Riverbank Micro-Detail (Mossy Boulders, Shallow
    //    Beer-Lambert River Cobble Bars, Shoreline Ferns & Sedge Tussocks!)
    // ========================================================================
    // (a) Curated hero sunlit foreground mossy river boulders framing the `terrace` & `waterline` river bend!
    let hero_river_boulders: [([i32; 2], f64, i32, bool); 10] = [
        ([-540, 4120], 0.42, 920, true),
        ([880, 4280], 1.85, 980, false),
        ([-220, 4920], 2.70, 820, true),
        ([580, 5240], 0.95, 1040, true),
        ([-960, 4720], 3.40, 1120, false),
        ([1120, 3820], 1.25, 860, true),
        ([-720, 3480], 2.15, 760, false),
        ([180, 5680], 4.10, 940, true),
        ([-1380, 5350], 0.65, 1180, true),
        ([1420, 5620], 2.95, 1080, false),
    ];
    for &([bx, bz], yaw, sc, use_moss) in &hero_river_boulders {
        if !clears_v8b_cameras_xz(bx, bz, 120) {
            continue;
        }
        let (by, bw, _) = sampler.sample(bx, bz);
        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.04, -0.03, 0.0, 0.0, sc);
        let bh = if use_moss { blas_moss_rock } else { blas_boulder };
        builder.add_instance(0, bh, 0, [bx, by - 16, bz], xf, [212, 216, 208], 0, 3867, ScatterKind::GraniteBoulder, if bw > 0 { 255 } else { 196 });
        stats.granite_boulders_outcrops += 1;
        stats.effective_triangles += bh.smooth_tri_count;

        // Tuck 1 sword fern + 2 muted olive-sedge tussocks right beside dry/margin hero boulders!
        if bw <= 6 {
            let (fy, fbw, _) = sampler.sample(bx + 110, bz - 65);
            if fbw <= 4 && clears_v8b_cameras_xz(bx + 110, bz - 65, 80) {
                let fxf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw + 0.9, 0.0, 0.0, 0.0, 0.0, 1080);
                builder.add_instance(0, blas_fern, 0, [bx + 110, fy - 4, bz - 65], fxf, [192, 206, 184], 92, 3867, ScatterKind::SwordFern, 180);
                stats.sword_ferns += 1;
                stats.effective_triangles += blas_fern.smooth_tri_count + blas_fern.tri_count;
            }
            for &(sdx, sdz) in &[(-115, 75), (95, 95)] {
                let (sy, sbw, _) = sampler.sample(bx + sdx, bz + sdz);
                if sbw <= 14 && clears_v8b_cameras_xz(bx + sdx, bz + sdz, 80) {
                    let sxf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw + f64::from(sdx) * 0.02, 0.0, 0.0, 0.0, 0.0, 960);
                    builder.add_instance(0, blas_olive_sedge, 0, [bx + sdx, sy - 4, bz + sdz], sxf, [196, 202, 184], 112, 3867, ScatterKind::RiparianSedge, 210);
                    stats.open_meadow_sedge_carpets += 1;
                    stats.effective_triangles += blas_olive_sedge.smooth_tri_count;
                }
            }
        }
    }

    // (b) Dense foreground-first current-sorted shallow river cobble bars (`stone_01`) visible through Beer-Lambert water!
    for cell in &band_cells {
        let (cx0, cz0) = cell.world_center_xz_q8();
        if !(-2200..=2400).contains(&cx0) || !(2000..=6400).contains(&cz0) {
            continue;
        }
        let wet_or_bar = cell.water_q8 > 0 || cell.shore_wet_bank() || cell.shore_pebble() >= 12 || cell.bank_damp >= 110;
        if !wet_or_bar {
            continue;
        }
        let cob_n = if cell.water_q8 > 0 { 16usize } else { 10usize };
        for _ in 0..cob_n {
            if stats.current_sorted_cobbles >= 260 {
                break;
            }
            let rx = cx0 - 480 + ((next_u32(&mut rng) % 960) as i32);
            let rz = cz0 - 480 + ((next_u32(&mut rng) % 960) as i32);
            if inside_northlight_exclusion(rx, rz) {
                continue;
            }
            let (by, bw, _) = sampler.sample(rx, rz);
            let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
            let pitch = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.010;
            let roll = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.010;
            let flow_boost = (bw.clamp(0, 64) * 5).min(240);
            let sc = 240 + flow_boost + ((next_u32(&mut rng) % 440) as i32);
            let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, pitch, roll, 0.0, 0.0, sc);
            let base_t = 192 + ((next_u32(&mut rng) & 43) as u8);
            builder.add_instance(0, blas_cobble, 0, [rx, by - 4, rz], xf, [base_t.saturating_sub(4), base_t, base_t.saturating_add(4)], 0, cell.cell_id(), ScatterKind::RiverCobble, if bw > 0 { 255 } else { cell.bank_damp.clamp(0, 255) as u8 });
            stats.current_sorted_cobbles += 1;
            stats.effective_triangles += blas_cobble.smooth_tri_count;
        }
    }

    // (c) Remaining valley groundcover, understory shrubs, eroded banks, logjams, boulders & cobbles (`0–48 m`, closest-first!)
    for cell in &band_cells {
        let (cx0, cz0) = cell.world_center_xz_q8();
        if !(-5600..=6400).contains(&cx0) || !(1750..=12500).contains(&cz0) {
            continue;
        }
        let near_core = (-4200..=4600).contains(&cx0) && (1750..=10800).contains(&cz0);
        let pebble_score = cell.shore_pebble();
        let wet_bank = cell.shore_wet_bank();
        let damp = cell.bank_damp.clamp(0, 255) as u8;
        let cell_id = cell.cell_id();
        let wind_tx = (f64::from(cell.wind_x.clamp(-128, 128)) / 1024.0).clamp(-0.10, 0.10);
        let wind_tz = (f64::from(cell.wind_z.clamp(-128, 128)) / 1024.0).clamp(-0.10, 0.10);

        let pick = |rng_s: &mut u32| -> Option<(i32, i32, i32, i32, i32)> {
            let rx = cx0 - 480 + ((next_u32(rng_s) % 960) as i32);
            let rz = cz0 - 480 + ((next_u32(rng_s) % 960) as i32);
            if inside_northlight_exclusion(rx, rz) {
                return None;
            }
            let (by, bw, slp) = sampler.sample(rx, rz);
            Some((rx, rz, by, bw, slp))
        };

        // Understory shrubs (strictly outside camera clearance bubbles!)
        if cell.water_q8 <= 8 && (cell.fern > 0 || cell.moss >= 20 || cell.conifer_duff >= 28 || cell.alder > 0) {
            let shrub_want = if near_core { 2usize } else { 1usize };
            for _ in 0..shrub_want {
                if stats.understory_shrubs >= 104 {
                    break;
                }
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    if bw <= 6 && clears_v8b_cameras_xz(rx, rz, 260) {
                        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                        let sc = 1080 + ((next_u32(&mut rng) % 720) as i32);
                        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, wind_tx * 0.4, wind_tz * 0.4, sc);
                        let tv = 202 + ((next_u32(&mut rng) & 35) as u8);
                        builder.add_instance(0, blas_shrub, 0, [rx, by - 6, rz], xf, [tv, tv, tv.saturating_sub(10)], 64, cell_id, ScatterKind::SwordFern, damp);
                        stats.understory_shrubs += 1;
                        stats.effective_leaves_fronds += shrub_leaves;
                        stats.effective_triangles += blas_shrub.tri_count;
                    }
                }
            }
        }

        // Open-sunlit muted PNW olive-sedge carpets (strictly excluded inside conifer/alder canopy drip-lines!)
        let grass_driver = cell.grass * 2 + cell.sedge * 2 + if cell.water_q8 <= 18 && cell.soil >= 64 { 24 } else { 0 };
        if cell.water_q8 <= 20 && grass_driver > 0 {
            let want = if near_core { 6usize } else { 3usize };
            for _ in 0..want {
                if stats.open_meadow_sedge_carpets >= 290 {
                    break;
                }
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    if bw > 14 || !clears_v8b_cameras_xz(rx, rz, 0) {
                        continue;
                    }
                    let under_canopy = canopy_drip_zones.iter().any(|&(tx, tz, r2)| {
                        let dx = i64::from(rx - tx);
                        let dz = i64::from(rz - tz);
                        dx * dx + dz * dz < r2
                    });
                    if under_canopy {
                        stats.grass_blocked_by_canopy_duff += 1;
                        continue;
                    }
                    let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                    let sc = 880 + ((next_u32(&mut rng) % 480) as i32);
                    let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, wind_tx * 0.5, wind_tz * 0.5, sc);
                    let gt = 196 + ((next_u32(&mut rng) & 35) as u8);
                    builder.add_instance(0, blas_olive_sedge, 0, [rx, by - 4, rz], xf, [gt, gt, gt.saturating_sub(16)], 112, cell_id, ScatterKind::RiparianSedge, damp);
                    stats.open_meadow_sedge_carpets += 1;
                    stats.effective_triangles += blas_olive_sedge.smooth_tri_count;
                }
            }
        }

        // Sword ferns along banks & shaded understories
        let fern_driver = cell.fern * 4 + cell.conifer_duff / 3 + cell.moss + cell.bank_damp / 4;
        if cell.water_q8 <= 8 && fern_driver >= 18 {
            let fern_n = if near_core { 3usize } else { 1usize };
            for _ in 0..fern_n {
                if stats.sword_ferns >= 120 {
                    break;
                }
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    if bw <= 6 && clears_v8b_cameras_xz(rx, rz, 60) {
                        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                        let sc = 960 + ((next_u32(&mut rng) % 580) as i32);
                        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, wind_tx * 0.5, wind_tz * 0.5, sc);
                        let gt = 194 + ((next_u32(&mut rng) & 31) as u8);
                        builder.add_instance(0, blas_fern, 0, [rx, by - 4, rz], xf, [gt.saturating_sub(12), gt, gt.saturating_sub(18)], 92, cell_id, ScatterKind::SwordFern, damp);
                        stats.sword_ferns += 1;
                        stats.effective_triangles += blas_fern.smooth_tri_count + blas_fern.tri_count;
                    }
                }
            }
        }

        // Eroded cutbanks & woody river logjams
        let (_, _, c_slope) = sampler.sample(cx0, cz0);
        if near_core && (wet_bank || cell.bank_damp >= 110) && cell.water_q8 <= 22 {
            if c_slope >= 48 && stats.eroded_cutbanks < 24 {
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    if bw <= 16 && clears_v8b_cameras_xz(rx, rz, 180) {
                        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                        let sc = 1140 + ((next_u32(&mut rng) % 520) as i32);
                        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
                        let bh = if (stats.eroded_cutbanks & 1) == 0 { blas_cutbank } else { blas_root_tangle };
                        builder.add_instance(0, bh, 0, [rx, by - 10, rz], xf, [212, 206, 196], 0, cell_id, ScatterKind::ExposedRootWrack, damp.max(180));
                        stats.eroded_cutbanks += 1;
                        stats.effective_triangles += bh.smooth_tri_count + bh.tri_count;
                    }
                }
            }
            if (cell.wrack_load >= 16 || pebble_score >= 28 || cell.water_q8 > 0) && stats.river_logjams < 16 {
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    if bw <= 28 && clears_v8b_cameras_xz(rx, rz, 200) {
                        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                        let sc = 1280 + ((next_u32(&mut rng) % 680) as i32);
                        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
                        builder.add_instance(0, blas_logjam, 0, [rx, by - 4, rz], xf, [216, 212, 202], 0, cell_id, ScatterKind::ExposedRootWrack, 255);
                        stats.river_logjams += 1;
                        stats.effective_triangles += blas_logjam.prim_count;
                    }
                }
            }
        }

        // Additional smooth mossy granite boulders & slope outcrops
        let rock_want = if c_slope >= 240 { 2usize } else if near_core && cell.water_q8 <= 42 && (cell.soil < 205 || pebble_score >= 24) { 1usize } else { 0 };
        for _ in 0..rock_want {
            if stats.granite_boulders_outcrops >= 76 {
                break;
            }
            if let Some((rx, rz, by, bw, slp)) = pick(&mut rng) {
                if bw < 64 && clears_v8b_cameras_xz(rx, rz, 140) {
                    let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                    let pitch = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.008;
                    let roll = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.008;
                    let sc = if slp >= 240 { 1260 + ((next_u32(&mut rng) % 1040) as i32) } else { 780 + ((next_u32(&mut rng) % 680) as i32) };
                    let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, pitch, roll, 0.0, 0.0, sc);
                    let tone = 204 + ((next_u32(&mut rng) & 35) as u8);
                    let bh = if (stats.granite_boulders_outcrops & 1) == 0 { blas_boulder } else { blas_moss_rock };
                    builder.add_instance(0, bh, 0, [rx, by - 18, rz], xf, [tone, tone, tone], 0, cell_id, ScatterKind::GraniteBoulder, damp.max(if bw > 0 { 255 } else { 0 }));
                    stats.granite_boulders_outcrops += 1;
                    stats.effective_triangles += bh.smooth_tri_count;
                }
            }
        }

        // Remaining cobbles further along valley creek
        if near_core && (pebble_score >= 16 || wet_bank || cell.water_q8 > 0) {
            for _ in 0..6usize {
                if stats.current_sorted_cobbles >= 380 {
                    break;
                }
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                    let sc = 210 + (bw.clamp(0, 64) * 4).min(220) + ((next_u32(&mut rng) % 360) as i32);
                    let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
                    let base_t = 188 + ((next_u32(&mut rng) & 43) as u8);
                    builder.add_instance(0, blas_cobble, 0, [rx, by - 4, rz], xf, [base_t.saturating_sub(4), base_t, base_t.saturating_add(4)], 0, cell_id, ScatterKind::RiverCobble, damp.max(if bw > 0 { 255 } else { 0 }));
                    stats.current_sorted_cobbles += 1;
                    stats.effective_triangles += blas_cobble.smooth_tri_count;
                }
            }
        }
    }

    // 5. Bank 1: 100% IDENTICAL Museum-Grade Northlight Study & Wet Charcoal Slate Terrace!
    let study_stats = build_museum_study_terrace_v8_bank1(&mut builder, blas_moss_rock, seed ^ 0x570D)?;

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
    use crate::micro_geo_exporter::{normalize_q12_int, unpack_n_q9};
    use crate::northlight_v7_assets::{
        i32_words_to_le_bytes, sample_offline_full_valley_cells, wbvh2_occluded,
        wbvh2_trace_with_steps_bvhcode_parity, wpbr1_tex_bilerp_rgba,
    };
    use crate::oracle::{Operation, OracleClient};
    use crate::photogrammetry_ingest::sha256_hex;
    use crate::world::World;
    use std::path::PathBuf;
    use wrela_host::WrelaHost;

    #[test]
    fn v8_calibrated_wpbr1_eliminates_orange_grout_and_generates_directional_oak_grain() {
        let (surfs, wpbr, audit) = build_offline_calibrated_v8_wpbr1_atlas(64).expect("v8 offline WPBR1");
        assert_eq!(audit.slot_count, 8);
        assert_eq!(audit.tex_dim, 64);

        // Slot 0 (dark wet charcoal split-slate): ZERO orange chroma (`r <= b + 8`) everywhere!
        let mut max_warm_chroma = 0i32;
        for &w in &surfs[0].base_words {
            let r = (w & 255) as i32;
            let b = ((w >> 16) & 255) as i32;
            max_warm_chroma = max_warm_chroma.max(r - b);
        }
        assert!(max_warm_chroma <= 8, "orange grout leaked into slot 0 slate: max (r-b)={max_warm_chroma}");

        // Slot 1 (smoked oak grain along U=X): strong transverse grain variation across V!
        let mut v_lumas = Vec::new();
        for y in 0..64usize {
            let w = surfs[1].base_words[y * 64 + 17];
            v_lumas.push((w & 255) as i32);
        }
        let min_l = *v_lumas.iter().min().unwrap();
        let max_l = *v_lumas.iter().max().unwrap();
        assert!(max_l - min_l >= 32, "oak wood grain lacks high-frequency contrast: range={min_l}..{max_l}");

        // Bilinear lookup sanity across all 8 slots
        for slot in 0..8i32 {
            assert_ne!(wpbr1_tex_bilerp_rgba(&wpbr, slot, 0, 1200, 2700), 0);
            assert_ne!(wpbr1_tex_bilerp_rgba(&wpbr, slot, 1, 1200, 2700), 0);
        }
    }

    #[test]
    fn v8_300yr_forest_history_and_outward_wound_study_pass_bvhcode_backface_parity() {
        let cells = sample_offline_full_valley_cells();
        let bundle = build_northlight_v8_wbvh2(&cells, None, 0x42A1_0008).expect("build v8");
        let e = &bundle.ecology_stats;
        assert_eq!(e.simulated_years, 300);
        assert!(e.total_standing_trees >= 180, "expected >=180 trees, got {}", e.total_standing_trees);
        assert!(e.old_growth_spruces >= 20 && e.old_growth_firs >= 20);
        assert!(e.standing_snags >= 5, "expected storm-snapped snags, got {}", e.standing_snags);
        assert!(e.fallen_nurse_logs >= 6, "expected fallen nurse logs, got {}", e.fallen_nurse_logs);
        assert!(e.nurse_log_and_gap_saplings >= 18);
        assert!(e.understory_shrubs >= 40);
        assert!(e.conifer_duff_mats >= 40);
        assert!(e.grass_blocked_by_canopy_duff >= 10, "canopy drip-line duff must actively block grass");

        // Strict `BvhCode.lean:261` single-sided backface-culling parity check on ALL Bank 1 study props
        // (including solid turned brass lamp base, curved gooseneck, astrolabe pedestal/core/rings)!
        for &(label, target, expected_mat) in &[
            ("lamp_turned_base", [-172, 198, 178], V8MaterialId::StudyBrass as i32),
            ("lamp_curved_gooseneck", [-178, 290, 184], V8MaterialId::StudyBrass as i32),
            ("lamp_emerald_shade", [-138, 318, 196], V8MaterialId::StudyLampShade as i32),
            ("lamp_diffuser", [-138, 294, 229], V8MaterialId::StudyLampDiffuser as i32),
            ("astrolabe_pedestal", [128, 209, 287], V8MaterialId::StudyBrass as i32),
            ("astrolabe_amber_core", [128, 252, 287], V8MaterialId::StudyAstrolabeGlass as i32),
            ("oak_desk_plank", [180, 191, 160], V8MaterialId::StudyOakDesk as i32),
        ] {
            let d = normalize_q12_int(
                i64::from(target[0]),
                i64::from(target[1] - 305),
                i64::from(target[2] + 140),
            );
            let (h, ts, bs) = wbvh2_trace_with_steps_bvhcode_parity(
                &bundle.wbvh2_words, 1, 0, 305, -140, d[0], d[1], d[2], 2048,
            );
            assert!(h[0] >= 0, "BvhCode backface-cull parity MISS on v8 Bank 1 prop {label}!");
            assert!(ts < WBVH2_STEP_CAP && bs < WBVH2_STEP_CAP);
            let hit_mat = h[3] & 0x3FFF;
            assert_eq!(hit_mat, expected_mat, "wrong material on {label}: got {hit_mat}, expected {expected_mat}");
            let n = unpack_n_q9(h[4]);
            let n2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
            assert!(n2 > 180_000 && n2 <= 270_000, "invalid Q9 normal on {label}: {n:?}");
        }
    }

    #[test]
    fn v8b_conformed_duff_camera_clearance_sun_corridor_and_bvhcode_parity() {
        let cells = sample_offline_full_valley_cells();
        let bundle = build_northlight_v8b_wbvh2(&cells, None, 0x42A1_0008).expect("build v8b");
        let e = &bundle.ecology_stats;
        assert_eq!(e.simulated_years, 300);
        assert!(e.total_standing_trees >= 180);
        assert!(e.old_growth_spruces >= 20 && e.old_growth_firs >= 20);
        assert!(e.standing_snags >= 5);
        assert!(e.fallen_nurse_logs >= 6);
        assert!(e.current_sorted_cobbles >= 200);
        assert!(e.granite_boulders_outcrops >= 40);

        // 1. Strict camera lens clearance: NO Bank 0 geometry closer than 3.0 m (768 Q8) in front of
        //    terrace `[449, 395, 1460]` or waterline `[449, 145, 3109]` cameras across wide forward frustum!
        for &(cam_label, cam_pos) in &[("terrace", [449, 395, 1460]), ("waterline", [449, 145, 3109])] {
            for gy in -4..=4 {
                for gx in -8..=8 {
                    let d = normalize_q12_int(gx * 340, gy * 180 + 60, 4096);
                    let (h, ts, bs) = wbvh2_trace_with_steps_bvhcode_parity(
                        &bundle.wbvh2_words, 0, cam_pos[0], cam_pos[1], cam_pos[2], d[0], d[1], d[2], 768,
                    );
                    assert!(ts < WBVH2_STEP_CAP && bs < WBVH2_STEP_CAP);
                    assert_eq!(
                        h[0], -1,
                        "Bank 0 foliage/geometry intruded < 3.0 m in front of {cam_label} camera: t={} mat={}",
                        h[0], h[3] & 0x3FFF
                    );
                }
            }
        }

        // 2. Golden late-afternoon sunbeam corridor check: ray from sunlit river bend `[0, bed+96, 4400]`
        //    toward sun `(2360, 1680, 2890)` must reach sky UNOCCLUDED by tall spruce canopy!
        let sampler = ValleySampler64::from_cells(&cells);
        let (ry, rw, _) = sampler.sample(0, 4400);
        let sun_d = normalize_q12_int(2360, 1680, 2890);
        let (h_sun, _, _) = wbvh2_trace_with_steps_bvhcode_parity(
            &bundle.wbvh2_words, 0, 0, ry + rw + 96, 4400, sun_d[0], sun_d[1], sun_d[2], 14_000,
        );
        assert_eq!(
            h_sun[0], -1,
            "sunlit river corridor [0, {}, 4400] blocked by t={} mat={}!",
            ry + rw + 96, h_sun[0], h_sun[3] & 0x3FFF
        );

        // 3. Bank 1 Study Interior 100% preserved & outward-wound!
        for &(label, target, expected_mat) in &[
            ("lamp_turned_base", [-172, 198, 178], V8MaterialId::StudyBrass as i32),
            ("lamp_curved_gooseneck", [-178, 290, 184], V8MaterialId::StudyBrass as i32),
            ("lamp_emerald_shade", [-138, 318, 196], V8MaterialId::StudyLampShade as i32),
            ("lamp_diffuser", [-138, 294, 229], V8MaterialId::StudyLampDiffuser as i32),
            ("astrolabe_pedestal", [128, 209, 287], V8MaterialId::StudyBrass as i32),
            ("astrolabe_amber_core", [128, 252, 287], V8MaterialId::StudyAstrolabeGlass as i32),
            ("oak_desk_plank", [180, 191, 160], V8MaterialId::StudyOakDesk as i32),
        ] {
            let d = normalize_q12_int(i64::from(target[0]), i64::from(target[1] - 305), i64::from(target[2] + 140));
            let (h, _, _) = wbvh2_trace_with_steps_bvhcode_parity(&bundle.wbvh2_words, 1, 0, 305, -140, d[0], d[1], d[2], 2048);
            assert!(h[0] >= 0 && (h[3] & 0x3FFF) == expected_mat, "Bank 1 mismatch on {label}");
        }
    }

    #[test]
    #[ignore = "baker utility (M10b): writes .wrela-assets/northlight_v8b.wbvh2 from live t=5140 browser_walk.Wrela + CC0 cache"]
    fn bake_northlight_v8b_wbvh2_live() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .expect("workspace root");
        let cache_dir = std::env::var("WRELA_CC0_CACHE")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap()).join("wrela-cc0-cache"));
        let scans = V7ExternalScans::load_high_poly_from_cache(&cache_dir)
            .expect("load Poly Haven CC0 high-poly scans");

        // Step live compiled `browser_walk.Wrela` for 5140 ticks & read ALL 4,096 Valley__Cell columns!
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
                    u: c,
                    v: r,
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

        let bundle = build_northlight_v8b_wbvh2(&cells, Some(&scans), 0x42A1_0008)
            .expect("build northlight_v8b WBVH2");
        let audit = validate_wbvh2(&bundle.wbvh2_words).expect("validate v8b WBVH2");
        assert_eq!(audit.sha256, bundle.wbvh2_audit.sha256);

        let out_path = root.join(".wrela-assets/northlight_v8b.wbvh2");
        std::fs::create_dir_all(out_path.parent().unwrap()).expect("mkdir .wrela-assets");
        let bytes = i32_words_to_le_bytes(&bundle.wbvh2_words);
        std::fs::write(&out_path, &bytes).expect("write northlight_v8b.wbvh2");
        assert_eq!(sha256_hex(&bytes), audit.sha256);

        // Camera clearance + sunlit corridor + Bank 0/1 step-cap diagnostics on live valley!
        for &(cam_label, cam_pos) in &[("terrace", [449, 395, 1460]), ("waterline", [449, 145, 3109])] {
            for gy in -4..=4 {
                for gx in -8..=8 {
                    let d = normalize_q12_int(gx * 340, gy * 180 + 60, 4096);
                    let (h, _, _) = wbvh2_trace_with_steps_bvhcode_parity(
                        &bundle.wbvh2_words, 0, cam_pos[0], cam_pos[1], cam_pos[2], d[0], d[1], d[2], 768,
                    );
                    assert_eq!(h[0], -1, "live {cam_label} camera intrusion t={} mat={}", h[0], h[3] & 0x3FFF);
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
                    if h[0] >= 0 {
                        b0_hits += 1;
                    }
                }
            }
        }
        assert!(b0_max_tlas < WBVH2_STEP_CAP && b0_max_blas < WBVH2_STEP_CAP);

        let e = &bundle.ecology_stats;
        println!(
            "Baked WBVH2 {}: {} B ({} words), nodes={}, prims={} (smooth_tri={}, flat_tri={}, cap={}), insts={}, smooth_aux={}, bank0={}, bank1={}, sha256={}",
            out_path.display(),
            audit.total_bytes, audit.total_words, audit.node_count, audit.prim_count,
            audit.smooth_tri_prims, audit.tri_prims, audit.capsule_prims, audit.inst_count,
            audit.smooth_count, audit.bank0_root, audit.bank1_root, audit.sha256
        );
        println!(
            "  v8b 300-yr Ecology: standing={} (og_spruce={} og_fir={} sg_spruce={} alder={} snags={}), nurse_logs={}, saplings={}, shrubs={}, conformed_duff_mats={} (grass_blocked={}), open_sedge={}, ferns={}, cutbanks={}, logjams={}, boulders={}, cobbles={}, eff_leaves={}, eff_tris={}",
            e.total_standing_trees, e.old_growth_spruces, e.old_growth_firs, e.second_growth_spruces,
            e.riparian_alders, e.standing_snags, e.fallen_nurse_logs, e.nurse_log_and_gap_saplings,
            e.understory_shrubs, e.conifer_duff_mats, e.grass_blocked_by_canopy_duff,
            e.open_meadow_sedge_carpets, e.sword_ferns, e.eroded_cutbanks, e.river_logjams,
            e.granite_boulders_outcrops, e.current_sorted_cobbles, e.effective_leaves_fronds, e.effective_triangles
        );
        println!(
            "  v8b Audit: river_sun_occ={} (0=direct_sun!), bank0_hits={} (max_tlas={} max_blas={}) [cap={}]",
            river_sun_occ, b0_hits, b0_max_tlas, b0_max_blas, WBVH2_STEP_CAP
        );
    }
}
