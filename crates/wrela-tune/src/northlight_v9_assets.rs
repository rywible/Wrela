//! Phase 42 M11 (`v9` Bugfix & Photorealism Polish — Organic Asymmetrical PNW Trees,
//! Feathery Sub-Decimeter Needle/Twig Sprays, True-Scale Emergent Mossy River Boulders,
//! Dark Wet Submerged Cobble Bars & Lush Foreground Understory):
//!
//! Exports `/Users/ryanwible/projects/wrela-next-next/.wrela-assets/northlight_v9.wbvh2`
//! (preserving `northlight_v8.wbvh2`, `northlight_v8b.wbvh2`, `northlight_v8.wpbr1`, and
//! Bank 1 Study Interior 100% bit-for-bit untouched!):
//! 1. **Organic Asymmetrical PNW Conifers & Alders (ZERO Vertical Poles, ZERO Spoke Whorls,
//!    ZERO Chunky Diamond Plates)**:
//!    - S-curved & storm-leaned multi-segment trunks (`PRIM_TRI_SMOOTH`, outward-wound!) with
//!      6 gnarled flared mossy buttress lobes + curving surface root buttresses gripping slopes.
//!    - Irregular spiral phyllotaxis boughs (`34–44` asymmetric boughs/tree with shaded-side
//!      self-pruning, dead mossy lower stubs, heavy sweeping downward catenary curves, gently
//!      upturned sunlit tips, and draped vertical hanging curtain branchlets!).
//!    - Ultra-fine feathery sub-decimeter needle-shoot fans (`half_w = 10..22 Q8 = 3.8..8.5 cm`,
//!      `4.5:1–6:1` slender pointed tips in multi-angle 3D radiating tufts — ZERO broad flat
//!      diamond polygons!).
//! 2. **True 1:1 Scale Foreground Rocky River Channel & Dense Understory**:
//!    - Prominent `0.7–1.25 m` emergent mossy river boulders (`sc = 2600..4400`),
//!    - Dense `10–26 cm` dark wet submerged `stone_01` river cobble bars (`sc = 1100..2500`),
//!    - Waist-high `0.6–0.9 m` scanned `fern_02` rosettes & `0.3–0.55 m` arching shoreline sedge
//!      tussocks breaking up EVERY near-field trunk base, boulder, and fallen mossy nurse log,
//!    - True `1.0–1.8 m` bushy vine-maple & salal understory shrubs (`sc = 2600..4200`),
//!    - Terrain-conformed gentle-bench duff (ZERO floating saucers!), `>= 3.6 m` camera clearance,
//!      and `river_sun_occ = 0` late-afternoon golden river-corridor illumination!

use crate::micro_geo_exporter::{
    build_sword_fern_blas, generate_cc0_single_cobble_mesh, normalize_q9_int, Pga16TransformQ12,
    ScatterKind, ValleyCellMicroSample, MAT_FLAG_DOUBLE_SIDED, MAT_FLAG_MOSS_CAPABLE,
    MAT_FLAG_POROUS_WETTABLE, MAT_FLAG_TRANSLUCENT_SSS, MAT_FLAG_WIND_SWAYABLE,
};
use crate::northlight_v7_assets::{
    mesh_to_smooth_wbvh2_prims_v8, validate_wbvh2, V7ExternalScans, Wbvh2Builder, Wbvh2Prim,
    WBVH2_STEP_CAP,
};
use crate::northlight_v8_assets::{
    build_bushy_understory_shrub_blas, build_eroded_cutbank_blas,
    build_museum_study_terrace_v8_bank1, build_pnw_olive_sedge_carpet_blas, build_river_logjam_blas,
    build_storm_snapped_snag_blas, build_v8b_natural_nurse_log_blas, build_windfall_sapling_blas,
    clears_v8b_cameras_xz, inside_northlight_exclusion, inside_v8b_sunlit_river_corridor,
    push_terrain_conformed_duff_patch, NorthlightV8Bundle, V8EcologicalHistoryStats, V8MaterialId,
    ValleySampler64,
};
use crate::photogrammetry_ingest::generate_cc0_boulder_mesh;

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
// 1. Organic S-Curved Trunks, Buttress Roots, Sweeping Catenary Boughs &
//    Feathery Sub-Decimeter Needle-Shoot Sprays (ZERO Poles / ZERO Diamonds!)
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct ConiferStyle {
    height_q8: f64,
    r_base: f64,
    r_top: f64,
    s_curve_x: f64,
    s_curve_z: f64,
    top_lean_x: f64,
    top_lean_z: f64,
    start_frac: f64,
    max_reach: f64,
    num_boughs: usize,
    is_douglas_fir: bool,
    prune_az: f64,
}

#[inline]
fn trunk_center_at(style: &ConiferStyle, f: f64) -> [f64; 3] {
    let s = (f * std::f64::consts::PI).sin();
    let x = style.top_lean_x * f * f + style.s_curve_x * s;
    let z = style.top_lean_z * f * f + style.s_curve_z * (f * std::f64::consts::PI * 0.85).sin();
    let y = -80.0 + (style.height_q8 + 80.0) * f;
    [x, y, z]
}

/// Emit a narrow, feathery sub-decimeter pointed needle-shoot (`half_w = 10..21 Q8 = 3.8..8.2 cm`,
/// `4.5:1–6:1` slender pine/spruce silhouette, ZERO chunky flat diamond plates!).
#[allow(clippy::too_many_arguments)]
fn push_feathery_needle_shoot(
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

    // Build orthonormal side & up vectors for 3D rolled needle-shoot fan!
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

    // Slender pointed pine-shoot shape (widest at 0.34*L, gracefully tapering to razor tip at 1.0*L!)
    let p_base = [origin[0].round() as i32, origin[1].round() as i32, origin[2].round() as i32];
    let p_tip = [
        (origin[0] + dx * length_q8).round() as i32,
        (origin[1] + dy * length_q8).round() as i32,
        (origin[2] + dz * length_q8).round() as i32,
    ];
    let crest = half_w_q8 * 0.42;
    let mx = origin[0] + dx * (length_q8 * 0.36);
    let my = origin[1] + dy * (length_q8 * 0.36);
    let mz = origin[2] + dz * (length_q8 * 0.36);
    let p_l = [
        (mx - rx * half_w_q8 + nx * crest).round() as i32,
        (my - ry * half_w_q8 + ny * crest).round() as i32,
        (mz - rz * half_w_q8 + nz * crest).round() as i32,
    ];
    let p_r = [
        (mx + rx * half_w_q8 - nx * crest * 0.35).round() as i32,
        (my + ry * half_w_q8 - ny * crest * 0.35).round() as i32,
        (mz + rz * half_w_q8 - nz * crest * 0.35).round() as i32,
    ];

    if let Some(t1) = Wbvh2Prim::flat_triangle_raw(p_base, p_l, p_tip, mat_id as u16, flags, col, roughness, None) {
        prims.push(t1);
    }
    if let Some(t2) = Wbvh2Prim::flat_triangle_raw(p_base, p_tip, p_r, mat_id as u16, flags, col, roughness.saturating_add(6), None) {
        prims.push(t2);
    }
}

/// Build an **Organic Asymmetrical PNW Conifer BLAS** (Sitka Spruce or Old-Growth Douglas Fir):
/// - S-curved gnarled trunk + 6 flared mossy buttresses + 6 spreading ground-gripping surface roots,
/// - Irregular golden-angle spiral boughs (ZERO horizontal spoke whorls!) with shaded-side self-pruning,
/// - 3-segment sweeping drooping-then-upturned catenary woody limbs + hanging curtain branchlets,
/// - Dense feathery sub-decimeter needle-shoot tufts (`half_w = 10..21 Q8`, ZERO chunky diamond plates!).
fn build_v9_organic_conifer_blas(style: ConiferStyle, seed: u32) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(3200);
    let mut rng = seed ^ if style.is_douglas_fir { 0xD006_F901 } else { 0x517C_A901 };
    let bark_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;
    let bark_rgb = if style.is_douglas_fir { [60, 46, 36] } else { [56, 48, 40] };

    // 1. S-Curved Flared 6-Buttress Smooth Trunk (`PRIM_TRI_SMOOTH`, 100% outward-wound!)
    let t_rings = 11usize;
    let t_segs = 10usize;
    let phase_b = f64::from(seed & 1023) * (std::f64::consts::TAU / 1024.0);
    let mut grid: Vec<Vec<([i32; 3], [i32; 3], [i32; 2])>> = Vec::with_capacity(t_rings + 1);
    for ri in 0..=t_rings {
        let f = (ri as f64) / (t_rings as f64);
        let c = trunk_center_at(&style, f);
        let flare = (1.0 - f).powf(3.6);
        let base_r = (style.r_base * (1.0 - 0.85 * f) + style.r_top * f).max(6.0);
        let mut ring = Vec::with_capacity(t_segs + 1);
        for si in 0..=t_segs {
            let a = (si as f64) * std::f64::consts::TAU / (t_segs as f64);
            let lobe = (6.0 * a + phase_b + f * 1.4).cos().max(0.0);
            let rad = base_r * (1.0 + 0.85 * flare * (0.35 + 0.90 * lobe));
            let p = [(c[0] + a.cos() * rad).round() as i32, c[1].round() as i32, (c[2] + a.sin() * rad).round() as i32];
            let n = normalize_q9_int((a.cos() * 4096.0).round() as i64, (280.0 * flare).round() as i64, (a.sin() * 4096.0).round() as i64);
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
            // Mossy root collar on lowest 12% of trunk!
            let is_collar = ri == 0 && (si & 1) == 0;
            let mat = if is_collar { V8MaterialId::RiparianMoss } else { V8MaterialId::SpruceBark };
            let col = if is_collar { [46, 62, 30] } else { bark_rgb };
            if let Some(t1) = Wbvh2Prim::smooth_triangle_raw(p00, p10, p11, n00, n10, n11, u00, u10, u11, mat as u16, bark_flags, col, 232, true) {
                prims.push(t1);
            }
            if let Some(t2) = Wbvh2Prim::smooth_triangle_raw(p00, p11, p01, n00, n11, n01, u00, u11, u01, mat as u16, bark_flags, col, 232, true) {
                prims.push(t2);
            }
        }
    }

    // 2. 6 Gnarled Mossy Surface Buttress Roots gripping surrounding soil & slopes (`1.0–1.7 m` reach!)
    for rk in 0..6usize {
        let ra = phase_b + (rk as f64) * (std::f64::consts::TAU / 6.0) + (f64::from(next_u32(&mut rng) & 31) - 16.0) * 0.015;
        let reach = style.r_base * (2.6 + f64::from(next_u32(&mut rng) & 63) * 0.02);
        let p0 = [(ra.cos() * style.r_base * 0.55) as i32, 110 + ((next_u32(&mut rng) & 31) as i32), (ra.sin() * style.r_base * 0.55) as i32];
        let p1 = [(ra.cos() * reach * 0.58) as i32, 24, (ra.sin() * reach * 0.58) as i32];
        let p2 = [(ra.cos() * reach) as i32, -48, (ra.sin() * reach) as i32];
        let r0 = (style.r_base * 0.34) as i32;
        prims.push(Wbvh2Prim::capsule_raw(p0, p1, r0, r0 * 2 / 3, V8MaterialId::ExposedRootWrack as u16, bark_flags, (rk * 19) as i32, 0, [56, 52, 36], 232));
        prims.push(Wbvh2Prim::capsule_raw(p1, p2, r0 * 2 / 3, 7, V8MaterialId::ExposedRootWrack as u16, bark_flags, (rk * 23 + 5) as i32, 0, [52, 46, 34], 234));
    }

    // 3. Lower Self-Pruned Gnarled Dead Stub Branches (authentic old-growth PNW silhouette!)
    for si in 0..5usize {
        let f = 0.09 + (si as f64) * ((style.start_frac - 0.08).max(0.05) / 5.0);
        let tc = trunk_center_at(&style, f);
        let az = phase_b + (si as f64) * 2.399_963 + 0.7;
        let len = 120.0 + f64::from(next_u32(&mut rng) & 127) * 1.4;
        let p0 = [tc[0] as i32, tc[1] as i32, tc[2] as i32];
        let p1 = [(tc[0] + az.cos() * len) as i32, (tc[1] - 42.0 - f64::from(next_u32(&mut rng) & 31)) as i32, (tc[2] + az.sin() * len) as i32];
        prims.push(Wbvh2Prim::capsule_raw(p0, p1, 11, 4, V8MaterialId::StandingSnagBark as u16, bark_flags, (si * 31) as i32, 0, [74, 66, 58], 236));
    }

    // 4. Irregular Spiral Asymmetrical Sweeping Catenary Boughs + Hanging Curtain Branchlets
    //    + Dense Feathery Sub-Decimeter Needle-Shoot Tufts (ZERO Horizontal Spoke Whorls!)
    let mut shoots = 0usize;
    let golden_angle = 2.399_963_229_728_653f64;

    for bi in 0..style.num_boughs {
        let u = (bi as f64 + 0.25 + f64::from(next_u32(&mut rng) & 31) / 64.0) / (style.num_boughs as f64);
        let f = (style.start_frac + (0.97 - style.start_frac) * u).clamp(style.start_frac, 0.97);
        let az = phase_b + (bi as f64) * golden_angle + (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.014;

        // Shaded-side asymmetrical self-pruning: skip ~26% of lower/mid boughs facing shaded azimuth!
        let prune_cos = (az - style.prune_az).cos();
        if u < 0.78 && prune_cos > 0.35 && (next_u32(&mut rng) % 100) < 44 {
            continue;
        }

        let tc = trunk_center_at(&style, f);
        let (sa, ca) = az.sin_cos();
        let rx = -sa;
        let rz = ca;

        // Natural irregular crown profile (asymmetrical longer limbs on sunlit side!)
        let sun_side_boost = 1.0 - 0.24 * prune_cos;
        let env = if style.is_douglas_fir {
            (1.0 - u * 0.74).powf(0.72) * (0.78 + 0.30 * (u * std::f64::consts::PI).sin())
        } else {
            (1.0 - u * 0.80).powf(0.84)
        };
        let reach = (style.max_reach * env * sun_side_boost * (0.76 + f64::from(next_u32(&mut rng) & 63) * 0.007)).clamp(115.0, style.max_reach * 1.12);

        // Heavy weeping catenary S-curve: sweeps DOWN through mid-span, gently UPTURNS at sunlit tip!
        let mid_sag = if u < 0.72 { -(reach * (0.34 - 0.16 * u)) } else { -(reach * 0.08) };
        let tip_lift = if u < 0.70 { mid_sag * 0.62 + 54.0 } else { 72.0 * (u - 0.55) };
        let side_bend = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 3.8;

        // 4 curved control points along the sweeping bough centerline!
        let bp0 = [tc[0], tc[1], tc[2]];
        let bp1 = [tc[0] + ca * reach * 0.36 + rx * side_bend * 0.4, tc[1] + mid_sag * 0.58, tc[2] + sa * reach * 0.36 + rz * side_bend * 0.4];
        let bp2 = [tc[0] + ca * reach * 0.72 + rx * side_bend, tc[1] + mid_sag, tc[2] + sa * reach * 0.72 + rz * side_bend];
        let bp3 = [tc[0] + ca * reach + rx * side_bend * 0.85, tc[1] + tip_lift, tc[2] + sa * reach + rz * side_bend * 0.85];

        // Woody 3-segment sweeping branch spine (`PRIM_CAPSULE`)!
        let br0 = (13.0 * (1.0 - 0.62 * u)).max(4.0) as i32;
        let br1 = (br0 * 2 / 3).max(3);
        let br2 = (br0 / 2).max(2);
        prims.push(Wbvh2Prim::capsule_raw([bp0[0] as i32, bp0[1] as i32, bp0[2] as i32], [bp1[0] as i32, bp1[1] as i32, bp1[2] as i32], br0, br1, V8MaterialId::SpruceBark as u16, bark_flags, (bi * 17) as i32, 0, bark_rgb, 232));
        prims.push(Wbvh2Prim::capsule_raw([bp1[0] as i32, bp1[1] as i32, bp1[2] as i32], [bp2[0] as i32, bp2[1] as i32, bp2[2] as i32], br1, br2, V8MaterialId::SpruceBark as u16, bark_flags, (bi * 17 + 1) as i32, 0, bark_rgb, 232));
        if u < 0.75 {
            prims.push(Wbvh2Prim::capsule_raw([bp2[0] as i32, bp2[1] as i32, bp2[2] as i32], [bp3[0] as i32, bp3[1] as i32, bp3[2] as i32], br2, 2, V8MaterialId::SpruceBark as u16, bark_flags, (bi * 17 + 2) as i32, 0, bark_rgb, 232));
        }

        // Sample points along the curved bough and emit:
        //   (a) feathery lateral needle-shoot pairs along the sweeping spine, AND
        //   (b) hanging vertical/angled curtain branchlets draping downward beneath the bough!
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

        let n_clusters = if reach > 520.0 { 7usize } else if reach > 300.0 { 5usize } else { 4usize };
        for ci in 0..n_clusters {
            let t = 0.22 + (ci as f64) * (0.76 / (n_clusters as f64));
            let (bpos, btan) = eval_bough(t);
            let tl = (btan[0] * btan[0] + btan[1] * btan[1] + btan[2] * btan[2]).sqrt().max(1e-6);
            let tx = btan[0] / tl;
            let ty = btan[1] / tl;
            let tz = btan[2] / tl;

            let v = ((next_u32(&mut rng) & 15) as i32) - 8;
            let sun_b = ((u * 16.0) as i32) + ((t * 8.0) as i32);
            let base_col = if style.is_douglas_fir {
                [(17 + (v >> 1) + (sun_b >> 1)).clamp(12, 44) as u8, (40 + v + sun_b).clamp(24, 72) as u8, (25 + (v >> 1) + (sun_b >> 2)).clamp(15, 50) as u8]
            } else {
                [(19 + (v >> 1) + (sun_b >> 1)).clamp(13, 46) as u8, (44 + v + sun_b).clamp(26, 76) as u8, (23 + (v >> 1) + (sun_b >> 2)).clamp(14, 46) as u8]
            };

            // (a) Left & Right slender feathery lateral needle-shoot sprays (`half_w = 11..20 Q8 = 4.3..7.8 cm`!)
            for side in [-1.0f64, 1.0f64] {
                let s_dir = [
                    tx * 0.64 + rx * side * 0.72,
                    ty * 0.55 - 0.14 + (f64::from(next_u32(&mut rng) & 15) - 7.0) * 0.03,
                    tz * 0.64 + rz * side * 0.72,
                ];
                let len = (96.0 * (1.0 - 0.30 * u) * (1.05 - 0.25 * t) + f64::from(next_u32(&mut rng) & 31)).clamp(52.0, 128.0);
                let hw = (len * 0.19).clamp(11.0, 21.0); // Slender 5:1 feathery needle-shoot!
                let roll = side * 0.42 + (f64::from(next_u32(&mut rng) & 31) - 16.0) * 0.03;
                push_feathery_needle_shoot(&mut prims, bpos, s_dir, len, hw, roll, base_col, 146, V8MaterialId::SpruceNeedle);
                shoots += 1;
            }

            // (b) Hanging weeping curtain branchlet draping downward beneath the bough (`-55°..-82°`)!
            if ci > 0 && u < 0.85 {
                let drape_len = (108.0 * (1.0 - 0.36 * u) + f64::from(next_u32(&mut rng) & 31) * 1.4).clamp(58.0, 142.0);
                let curtain_dir = [
                    tx * 0.24 + rx * (f64::from(next_u32(&mut rng) & 31) - 16.0) * 0.018,
                    -0.92,
                    tz * 0.24 + rz * (f64::from(next_u32(&mut rng) & 31) - 16.0) * 0.018,
                ];
                let hw_c = (drape_len * 0.18).clamp(10.0, 20.0);
                let dark_col = [base_col[0].saturating_sub(3), base_col[1].saturating_sub(6), base_col[2].saturating_sub(3)];
                let roll_c = f64::from(next_u32(&mut rng) & 63) * 0.05;
                push_feathery_needle_shoot(&mut prims, bpos, curtain_dir, drape_len, hw_c, roll_c, dark_col, 152, V8MaterialId::SpruceNeedle);
                shoots += 1;

                // Secondary fanned sub-shoot halfway down the hanging curtain!
                let mid_c = [bpos[0] + curtain_dir[0] * drape_len * 0.42, bpos[1] - drape_len * 0.40, bpos[2] + curtain_dir[2] * drape_len * 0.42];
                let sub_dir = [tx * 0.48 + rx * 0.36, -0.78, tz * 0.48 + rz * 0.36];
                push_feathery_needle_shoot(&mut prims, mid_c, sub_dir, drape_len * 0.72, hw_c * 0.88, roll_c + 1.05, base_col, 150, V8MaterialId::SpruceNeedle);
                shoots += 1;
            }
        }

        // Upturned sunlit terminal leader spray at the tip of the sweeping bough!
        let tip_dir = [ca * 0.88, 0.46, sa * 0.88];
        let tip_col = [26, 56, 28];
        push_feathery_needle_shoot(&mut prims, bp3, tip_dir, 92.0, 17.0, 0.18, tip_col, 142, V8MaterialId::SpruceNeedle);
        push_feathery_needle_shoot(&mut prims, bp3, [ca * 0.78 - rx * 0.42, 0.34, sa * 0.78 - rz * 0.42], 78.0, 15.0, -0.52, tip_col, 144, V8MaterialId::SpruceNeedle);
        push_feathery_needle_shoot(&mut prims, bp3, [ca * 0.78 + rx * 0.42, 0.34, sa * 0.78 + rz * 0.42], 78.0, 15.0, 0.52, tip_col, 144, V8MaterialId::SpruceNeedle);
        shoots += 3;
    }

    // 5. Irregular Windswept Crown Leader Spire Tufts at Apex
    let apex = trunk_center_at(&style, 1.0);
    for k in 0..10usize {
        let a = (k as f64) * golden_angle;
        let orig = [apex[0], apex[1] - 120.0 + (k as f64) * 18.0, apex[2]];
        let dir = [a.cos() * 0.58, 0.80, a.sin() * 0.58];
        push_feathery_needle_shoot(&mut prims, orig, dir, 104.0, 17.0, (k as f64) * 0.7, [26, 54, 28], 144, V8MaterialId::SpruceNeedle);
        shoots += 1;
    }

    (prims, shoots)
}

/// Build an **Organic Leaning Multi-Stem Riparian Red Alder BLAS** with fine pointed olive-sage leaf shoots
/// (ZERO chunky diamond kites!) + curved ground-gripping mossy bank roots!
fn build_v9_organic_alder_blas(seed: u32) -> (Vec<Wbvh2Prim>, usize) {
    let mut prims = Vec::with_capacity(1100);
    let mut rng = seed ^ 0xA1DE_9001;
    let bark_flags = MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE;

    let stems: [([i32; 3], [i32; 3], [i32; 3], i32); 3] = [
        ([0, -54, 0], [72, 420, -48], [168, 940, -96], 40),
        ([14, -54, 10], [-82, 370, 68], [-172, 830, 148], 34),
        ([-12, -54, -14], [38, 330, 82], [86, 730, 182], 28),
    ];
    // Flared mossy surface roots gripping riverbank soil
    for rk in 0..5usize {
        let a = (rk as f64) * (std::f64::consts::TAU / 5.0) + 0.3;
        prims.push(Wbvh2Prim::capsule_raw(
            [0, 32, 0],
            [(a.cos() * 140.0) as i32, -48, (a.sin() * 140.0) as i32],
            18, 6, V8MaterialId::ExposedRootWrack as u16, bark_flags, (rk * 17) as i32, 0, [62, 54, 42], 230,
        ));
    }

    let mut crown_tips: Vec<[f64; 3]> = Vec::new();
    for (si, &(p0, p1, p2, r_base)) in stems.iter().enumerate() {
        prims.push(Wbvh2Prim::capsule_raw(p0, p1, r_base, r_base * 3 / 4, V8MaterialId::AlderBark as u16, bark_flags, (si * 19 + 7) as i32, 0, [72, 66, 58], 224));
        prims.push(Wbvh2Prim::capsule_raw(p1, p2, r_base * 3 / 4, r_base / 2, V8MaterialId::AlderBark as u16, bark_flags, (si * 23 + 13) as i32, 0, [76, 70, 62], 222));
        for bi in 0..5usize {
            let az = (si as f64) * 2.1 + (bi as f64) * 1.25 + 0.25;
            let reach = 270.0 + f64::from(next_u32(&mut rng) & 127) * 2.4;
            let mid = [
                p2[0] + (az.cos() * reach * 0.55) as i32,
                p2[1] + 180 + ((next_u32(&mut rng) & 63) as i32),
                p2[2] + (az.sin() * reach * 0.55) as i32,
            ];
            let end = [
                p2[0] + (az.cos() * reach) as i32,
                p2[1] + 220 + ((next_u32(&mut rng) & 127) as i32) * 2 - 48,
                p2[2] + (az.sin() * reach) as i32,
            ];
            prims.push(Wbvh2Prim::capsule_raw(p2, mid, 14, 8, V8MaterialId::AlderBark as u16, bark_flags, (si * 41 + bi * 7) as i32, 0, [70, 64, 54], 224));
            prims.push(Wbvh2Prim::capsule_raw(mid, end, 8, 3, V8MaterialId::AlderBark as u16, bark_flags, (si * 41 + bi * 7 + 1) as i32, 0, [68, 62, 52], 226));
            crown_tips.push([f64::from(mid[0]), f64::from(mid[1]), f64::from(mid[2])]);
            crown_tips.push([f64::from(end[0]), f64::from(end[1]), f64::from(end[2])]);
        }
    }

    // 480 finer muted olive-sage ovate alder leaf shoots (narrow natural aspect, ZERO chunky diamonds!)
    let mut leaves = 0usize;
    for li in 0..480usize {
        let c = crown_tips[li % crown_tips.len()];
        let ga = (li as f64) * 2.399_963_229_728_653;
        let rad = 36.0 + f64::from(next_u32(&mut rng) & 127) * 1.9;
        let dy = f64::from(((next_u32(&mut rng) & 127) as i32) - 60) * 1.8;
        let orig = [c[0] + ga.cos() * rad, (c[1] + dy).max(520.0), c[2] + ga.sin() * rad];
        let az = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
        let pitch = (f64::from(next_u32(&mut rng) & 63) - 38.0) * 0.015;
        let dir = [az.cos(), pitch, az.sin()];
        let len = 54.0 + f64::from(next_u32(&mut rng) & 31) * 1.1;
        let hw = (len * 0.30).clamp(12.0, 24.0);
        let roll = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.03;
        let v = ((next_u32(&mut rng) & 15) as i32) - 8;
        let hi_boost = (((orig[1] as i32) - 600) >> 6).clamp(0, 16);
        let col = [
            (36 + (v >> 1) + (hi_boost >> 1)).clamp(24, 66) as u8,
            (60 + v + hi_boost).clamp(38, 94) as u8,
            (28 + (v >> 2)).clamp(18, 48) as u8,
        ];
        push_feathery_needle_shoot(&mut prims, orig, dir, len, hw, roll, col, 132, V8MaterialId::AlderLeaf);
        leaves += 1;
    }
    (prims, leaves)
}

// ============================================================================
// 2. Complete Northlight `v9` Builder (`northlight_v9.wbvh2`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum V9TreeKind {
    SpruceA,
    SpruceB,
    DouglasFir,
    RiparianAlder,
    StandingSnag,
}

#[derive(Debug, Clone, Copy)]
struct V9SimTree {
    x: i32,
    y: i32,
    z: i32,
    kind: V9TreeKind,
    age_yr: i32,
    scale_q12: i32,
    crown_r_q8: i32,
    lean_x_q10: i32,
    lean_z_q10: i32,
    windthrown: bool,
    cell_id: u16,
    damp: u8,
}

/// Build the complete **Northlight `v9` `WBVH2`** asset (M11):
/// - **Bank 0**: Organic asymmetrical S-curved PNW conifers & alders with sweeping drooping-then-upturned
///   catenary boughs, hanging curtains, and feathery sub-decimeter needle-shoots (ZERO vertical poles,
///   ZERO horizontal spoke whorls, ZERO chunky diamond plates!) + true 1:1 scale emergent mossy river
///   boulders, dark wet submerged cobble bars, sloped ground-hugging nurse logs, waist-high sword ferns &
///   shoreline sedges breaking up trunk bases, terrain-conformed gentle-bench duff (ZERO saucers!),
///   `>= 3.6 m` camera clearance, and `river_sun_occ = 0` golden sunlit river corridor!
/// - **Bank 1**: 100.00% IDENTICAL museum-grade Northlight study & wet charcoal split-slate patio!
pub fn build_northlight_v9_wbvh2(
    cells: &[ValleyCellMicroSample],
    scans: Option<&V7ExternalScans>,
    seed: u32,
) -> Result<NorthlightV8Bundle, String> {
    if cells.is_empty() {
        return Err("cannot build Northlight v9 WBVH2 from empty Valley__Cell slice".into());
    }
    let mut sorted_cells: Vec<ValleyCellMicroSample> = cells.to_vec();
    sorted_cells.sort_by_key(|c| (c.v, c.u));
    let sampler = ValleySampler64::from_cells(&sorted_cells);
    let mut builder = Wbvh2Builder::new();
    let mut rng = seed ^ 0x42A1_0900;

    // 1. High-Poly Outward-Wound Photogrammetry BLASes
    let fallback_boulder = generate_cc0_boulder_mesh(seed ^ 0xB01D, 2);
    let fallback_cobble = generate_cc0_single_cobble_mesh(seed ^ 0xC0BB);

    let boulder_prims = mesh_to_smooth_wbvh2_prims_v8(
        scans.map(|s| &s.boulder.0).unwrap_or(&fallback_boulder),
        140.0, 1.8, V8MaterialId::GraniteBoulder as u16,
        MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE, [196, 200, 204], 8,
    )?;
    let blas_boulder = builder.add_blas(boulder_prims, 4)?;

    let moss_rock_prims = mesh_to_smooth_wbvh2_prims_v8(
        scans.map(|s| &s.moss_rock.0).unwrap_or(&fallback_boulder),
        136.0, 1.8, V8MaterialId::GraniteBoulder as u16,
        MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE, [186, 198, 182], 10,
    )?;
    let blas_moss_rock = builder.add_blas(moss_rock_prims, 4)?;

    // Dark wet river cobbles (`stone_01`) calibrated slightly darker so submerged stones look rich & wet!
    let cobble_prims = mesh_to_smooth_wbvh2_prims_v8(
        scans.map(|s| &s.cobble.0).unwrap_or(&fallback_cobble),
        58.0, 1.5, V8MaterialId::RiverCobble as u16,
        MAT_FLAG_POROUS_WETTABLE, [168, 172, 178], -8,
    )?;
    let blas_cobble = builder.add_blas(cobble_prims, 4)?;

    let blas_fern = if let Some(s) = scans {
        let p = mesh_to_smooth_wbvh2_prims_v8(
            &s.fern.0, 118.0, 1.0, V8MaterialId::SwordFern as u16,
            MAT_FLAG_DOUBLE_SIDED | MAT_FLAG_TRANSLUCENT_SSS | MAT_FLAG_WIND_SWAYABLE,
            [144, 170, 134], 12,
        )?;
        builder.add_blas(p, 4)?
    } else {
        let p: Vec<Wbvh2Prim> = build_sword_fern_blas(seed ^ 0xFE82).into_iter().map(Wbvh2Prim::from_wbvh1).collect();
        builder.add_blas(p, 4)?
    };

    let blas_root_tangle = if let Some(s) = scans {
        let p = mesh_to_smooth_wbvh2_prims_v8(
            &s.root_cluster.0, 132.0, 1.6, V8MaterialId::ExposedRootWrack as u16,
            MAT_FLAG_POROUS_WETTABLE | MAT_FLAG_MOSS_CAPABLE, [172, 168, 154], 14,
        )?;
        builder.add_blas(p, 4)?
    } else {
        builder.add_blas(build_eroded_cutbank_blas(seed ^ 0x8007), 4)?
    };

    // 2. 3 Distinct Organic Asymmetrical Conifer Archetypes + 2 Multi-Stem Alder Archetypes
    let (spruce_a_p, spruce_a_shoots) = build_v9_organic_conifer_blas(
        ConiferStyle {
            height_q8: 4300.0, r_base: 96.0, r_top: 10.0,
            s_curve_x: -118.0, s_curve_z: 86.0, top_lean_x: -145.0, top_lean_z: 96.0,
            start_frac: 0.14, max_reach: 840.0, num_boughs: 42, is_douglas_fir: false, prune_az: 0.65,
        },
        seed ^ 0x517C_0001,
    );
    let blas_spruce_a = builder.add_blas(spruce_a_p, 6)?;

    let (spruce_b_p, spruce_b_shoots) = build_v9_organic_conifer_blas(
        ConiferStyle {
            height_q8: 3650.0, r_base: 84.0, r_top: 9.0,
            s_curve_x: 104.0, s_curve_z: -78.0, top_lean_x: 132.0, top_lean_z: -88.0,
            start_frac: 0.12, max_reach: 740.0, num_boughs: 38, is_douglas_fir: false, prune_az: 2.85,
        },
        seed ^ 0x517C_0002,
    );
    let blas_spruce_b = builder.add_blas(spruce_b_p, 6)?;

    let (fir_p, fir_shoots) = build_v9_organic_conifer_blas(
        ConiferStyle {
            height_q8: 5100.0, r_base: 108.0, r_top: 12.0,
            s_curve_x: 92.0, s_curve_z: 74.0, top_lean_x: 118.0, top_lean_z: -64.0,
            start_frac: 0.24, max_reach: 920.0, num_boughs: 40, is_douglas_fir: true, prune_az: 4.55,
        },
        seed ^ 0xD006_0003,
    );
    let blas_fir = builder.add_blas(fir_p, 6)?;

    let (alder_a_p, alder_a_leaves) = build_v9_organic_alder_blas(seed ^ 0xA1DE_0001);
    let blas_alder_a = builder.add_blas(alder_a_p, 6)?;

    let (alder_b_p, alder_b_leaves) = build_v9_organic_alder_blas(seed ^ 0xA1DE_0002);
    let blas_alder_b = builder.add_blas(alder_b_p, 6)?;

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
    // 3. 300-Year Simulated Ecological History (Sunlit River Corridor + >= 3.6 m Clearance)
    // ========================================================================
    let mut stats = V8EcologicalHistoryStats {
        simulated_years: 300,
        simulation_epochs: 60,
        ..Default::default()
    };
    let mut sim_trees: Vec<V9SimTree> = Vec::with_capacity(310);

    // Framing asymmetrical hero old-growth anchors flanking the sunlit river bend!
    let hero_seeds: [([i32; 2], V9TreeKind, i32); 6] = [
        ([-1950, 4850], V9TreeKind::RiparianAlder, 95),
        ([-2520, 5850], V9TreeKind::SpruceA, 245),
        ([2680, 4850], V9TreeKind::RiparianAlder, 88),
        ([4200, 6800], V9TreeKind::DouglasFir, 230),
        ([-1580, 8200], V9TreeKind::SpruceB, 215),
        ([-520, 9450], V9TreeKind::StandingSnag, 265),
    ];
    for &([hx, hz], kind, init_age) in &hero_seeds {
        let (by, bw, _) = sampler.sample(hx, hz);
        let crown_r = match kind {
            V9TreeKind::SpruceA | V9TreeKind::DouglasFir => 880,
            V9TreeKind::SpruceB => 760,
            V9TreeKind::RiparianAlder => 640,
            V9TreeKind::StandingSnag => 360,
        };
        if bw <= 16 && clears_v8b_cameras_xz(hx, hz, crown_r) {
            sim_trees.push(V9SimTree {
                x: hx, y: by, z: hz, kind, age_yr: init_age,
                scale_q12: if matches!(kind, V9TreeKind::SpruceA | V9TreeKind::DouglasFir) { 4100 } else { 3600 },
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
            if cx0.abs() > max_x || cell.water_q8 > 14 {
                continue;
            }
            for _ in 0..attempts {
                if sim_trees.len() >= band_cap {
                    break;
                }
                let rx = cx0 - 480 + ((next_u32(&mut rng) % 960) as i32);
                let rz = cz0 - 480 + ((next_u32(&mut rng) % 960) as i32);
                if inside_northlight_exclusion(rx, rz)
                    || inside_v8b_sunlit_river_corridor(rx, rz)
                    || !clears_v8b_cameras_xz(rx, rz, 860)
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
                let kind = if is_riparian && (next_u32(&mut rng) % 100) < 42 {
                    V9TreeKind::RiparianAlder
                } else {
                    match next_u32(&mut rng) % 100 {
                        0..=36 => V9TreeKind::SpruceA,
                        37..=67 => V9TreeKind::SpruceB,
                        _ => V9TreeKind::DouglasFir,
                    }
                };
                let init_age = 10 + ((next_u32(&mut rng) % 60) as i32);
                sim_trees.push(V9SimTree {
                    x: rx, y: by, z: rz, kind, age_yr: init_age,
                    scale_q12: 1850, crown_r_q8: 420,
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
            if sim_trees[i].windthrown || sim_trees[i].kind == V9TreeKind::StandingSnag {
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
            if sim_trees[i].windthrown || sim_trees[i].kind == V9TreeKind::StandingSnag {
                continue;
            }
            sim_trees[i].age_yr += 5;
            let growth = match sim_trees[i].kind {
                V9TreeKind::SpruceA | V9TreeKind::DouglasFir => (light_q8[i] * 48) >> 8,
                V9TreeKind::SpruceB => (light_q8[i] * 44) >> 8,
                V9TreeKind::RiparianAlder => (light_q8[i] * 38) >> 8,
                V9TreeKind::StandingSnag => 0,
            };
            let max_sc = match sim_trees[i].kind {
                V9TreeKind::DouglasFir => 5100,
                V9TreeKind::SpruceA => 4800,
                V9TreeKind::SpruceB => 4300,
                V9TreeKind::RiparianAlder => 4100,
                V9TreeKind::StandingSnag => 4200,
            };
            sim_trees[i].scale_q12 = (sim_trees[i].scale_q12 + growth).min(max_sc);
            sim_trees[i].crown_r_q8 = (340 + ((sim_trees[i].scale_q12 * 125) >> 10)).min(1040);
            sim_trees[i].lean_x_q10 = (sim_trees[i].lean_x_q10 + (push_x[i] >> 2)).clamp(-160, 160);
            sim_trees[i].lean_z_q10 = (sim_trees[i].lean_z_q10 + (push_z[i] >> 2)).clamp(-160, 160);
        }
        if yr == 95 || yr == 165 || yr == 235 {
            let mut storm_falls = 0usize;
            let mut storm_snags = 0usize;
            for i in 6..n {
                if sim_trees[i].windthrown || sim_trees[i].kind == V9TreeKind::StandingSnag {
                    continue;
                }
                let h = hash_u32((i as u32).wrapping_mul(7919) ^ (yr as u32).wrapping_mul(104_729) ^ seed);
                if storm_falls < 5 && sim_trees[i].z < 14500 && (h % 21) == 0 {
                    sim_trees[i].windthrown = true;
                    windfall_gaps.push(([sim_trees[i].x, sim_trees[i].y, sim_trees[i].z], sim_trees[i].cell_id, sim_trees[i].damp, yr));
                    storm_falls += 1;
                } else if storm_snags < 6 && sim_trees[i].age_yr >= 110 && (h % 19) == 7 {
                    sim_trees[i].kind = V9TreeKind::StandingSnag;
                    storm_snags += 1;
                }
            }
        }
    }

    // Place sloped ground-hugging mossy nurse logs with true-scale fern & sedge collars!
    // Auto-selects contour-hugging yaw when terrain slope along the primary axis is steep so
    // BOTH log ends stay snugly embedded in the earth (ZERO floating ends!).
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
        b.add_instance(0, blas_nurse_log, 0, [nx, y_seat, nz], xf, [218, 224, 208], 0, cell_id, ScatterKind::ExposedRootWrack, damp);
        st.fallen_nurse_logs += 1;
        st.nurse_log_and_gap_saplings += 3;
        st.effective_leaves_fronds += nurse_fronds;
        st.effective_triangles += blas_nurse_log.smooth_tri_count + blas_nurse_log.tri_count;
        true
    };

    // Hero foreground mossy nurse logs directly framing the sunlit riverbanks (true scale `sc=3850..4250`!)
    for &([nx, nz], yaw, sc) in &[
        ([-1140, 4420], 0.34, 4150),
        ([1180, 4920], -0.52, 4000),
        ([-1720, 6450], 0.68, 4250),
        ([920, 7200], 0.26, 3950),
        ([-860, 5650], -0.22, 3850),
        ([1460, 4260], 0.48, 3900),
        ([-1380, 3920], -0.40, 3950),
    ] {
        if place_sloped_nurse_log(&mut builder, &mut stats, nx, nz, yaw, sc, 3867, 180) {
            // Waist-high sword ferns (`sc=2600..3200`) & arching sedges (`sc=2500..3100`) framing the log!
            for &(dx, dz, is_fern) in &[(-180, 140, true), (160, 150, true), (0, -160, false), (220, -90, false)] {
                let fx = nx + dx;
                let fz = nz + dz;
                let (fby, fbw, _) = sampler.sample(fx, fz);
                if fbw <= 12 && clears_v8b_cameras_xz(fx, fz, 100) {
                    if is_fern {
                        let fxf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw + f64::from(dx) * 0.01, 0.0, 0.0, 0.0, 0.0, 2900);
                        builder.add_instance(0, blas_fern, 0, [fx, fby - 6, fz], fxf, [192, 206, 184], 92, 3867, ScatterKind::SwordFern, 176);
                        stats.sword_ferns += 1;
                        stats.effective_triangles += blas_fern.smooth_tri_count + blas_fern.tri_count;
                    } else {
                        let sxf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw + f64::from(dz) * 0.01, 0.0, 0.0, 0.0, 0.0, 2750);
                        builder.add_instance(0, blas_olive_sedge, 0, [fx, fby - 4, fz], sxf, [194, 200, 182], 112, 3867, ScatterKind::RiparianSedge, 196);
                        stats.open_meadow_sedge_carpets += 1;
                        stats.effective_triangles += blas_olive_sedge.smooth_tri_count;
                    }
                }
            }
        }
    }

    for &(pos, cell_id, damp, fall_yr) in &windfall_gaps {
        let fall_yaw = 0.52 + (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.012;
        let sc = 3600 + ((next_u32(&mut rng) % 700) as i32);
        place_sloped_nurse_log(&mut builder, &mut stats, pos[0], pos[2], fall_yaw, sc, cell_id, damp);
        let gap_age_sc = ((300 - fall_yr).clamp(40, 200) * 14 + 2300).clamp(2400, 4400);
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

    // Emit all organic asymmetrical standing trees + break up EVERY near-field trunk base with ferns/shrubs!
    let mut canopy_drip_zones: Vec<(i32, i32, i64)> = Vec::with_capacity(sim_trees.len());
    let mut conformed_duff_prims: Vec<Wbvh2Prim> = Vec::with_capacity(2800);
    for (ti, t) in sim_trees.iter().enumerate() {
        if t.windthrown {
            continue;
        }
        let (blas_t, kind, leaves_n) = match t.kind {
            V9TreeKind::SpruceA => {
                stats.old_growth_spruces += 1;
                (blas_spruce_a, ScatterKind::HeroSpruceTrunk, spruce_a_shoots)
            }
            V9TreeKind::SpruceB => {
                stats.second_growth_spruces += 1;
                (blas_spruce_b, ScatterKind::HeroSpruceTrunk, spruce_b_shoots)
            }
            V9TreeKind::DouglasFir => {
                stats.old_growth_firs += 1;
                (blas_fir, ScatterKind::HeroSpruceTrunk, fir_shoots)
            }
            V9TreeKind::RiparianAlder => {
                stats.riparian_alders += 1;
                if (ti & 1) == 0 {
                    (blas_alder_a, ScatterKind::HeroAlderTrunk, alder_a_leaves)
                } else {
                    (blas_alder_b, ScatterKind::HeroAlderTrunk, alder_b_leaves)
                }
            }
            V9TreeKind::StandingSnag => {
                stats.standing_snags += 1;
                (blas_snag, ScatterKind::HeroSpruceTrunk, 0)
            }
        };
        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
        // Natural wind/slope lean (`±4°..±9°`) so trunks are NEVER rigid vertical telephone poles!
        let lx = (f64::from(t.lean_x_q10) / 1024.0).clamp(-0.16, 0.16);
        let lz = (f64::from(t.lean_z_q10) / 1024.0).clamp(-0.16, 0.16);
        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, lx, lz, t.scale_q12);
        let tv = 204 + ((next_u32(&mut rng) & 39) as u8);
        builder.add_instance(0, blas_t, 0, [t.x, t.y - 32, t.z], xf, [tv.saturating_sub(6), tv, tv.saturating_sub(8)], 20, t.cell_id, kind, t.damp);
        stats.total_standing_trees += 1;
        stats.effective_leaves_fronds += leaves_n;
        stats.effective_triangles += blas_t.smooth_tri_count + blas_t.tri_count;

        let drip_r = i64::from(t.crown_r_q8);
        canopy_drip_zones.push((t.x, t.z, drip_r * drip_r));

        // Break up EVERY near-field (`z < 12000`) trunk base with lush waist-high sword ferns & salal shrubs!
        if t.z < 12000 {
            for k in 0..2usize {
                let fa = yaw + (k as f64) * 2.8 + 0.4;
                let fx = t.x + (fa.cos() * 210.0) as i32;
                let fz = t.z + (fa.sin() * 210.0) as i32;
                let (fy, fbw, _) = sampler.sample(fx, fz);
                if fbw <= 4 && clears_v8b_cameras_xz(fx, fz, 120) {
                    if k == 0 && stats.sword_ferns < 140 {
                        let fxf = Pga16TransformQ12::from_pga16_angles_and_scale(fa, 0.0, 0.0, 0.0, 0.0, 2500 + ((next_u32(&mut rng) % 900) as i32));
                        builder.add_instance(0, blas_fern, 0, [fx, fy - 6, fz], fxf, [188, 202, 180], 88, t.cell_id, ScatterKind::SwordFern, t.damp);
                        stats.sword_ferns += 1;
                        stats.effective_triangles += blas_fern.smooth_tri_count + blas_fern.tri_count;
                    } else if stats.understory_shrubs < 110 {
                        let sxf = Pga16TransformQ12::from_pga16_angles_and_scale(fa, 0.0, 0.0, 0.0, 0.0, 2900 + ((next_u32(&mut rng) % 1200) as i32));
                        builder.add_instance(0, blas_shrub, 0, [fx, fy - 8, fz], sxf, [196, 200, 188], 60, t.cell_id, ScatterKind::SwordFern, t.damp);
                        stats.understory_shrubs += 1;
                        stats.effective_leaves_fronds += shrub_leaves;
                        stats.effective_triangles += blas_shrub.tri_count;
                    }
                }
            }
        }

        // Terrain-conformed gentle-bench duff blanket (strictly `slope <= 0.12`, outer rim `-27 mm` below terrain!)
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
        builder.add_instance(0, blas_conformed_duff, 0, [0, 0, 0], id_xf, [216, 204, 192], 0, 3867, ScatterKind::DuffNeedles, 148);
    }

    // ========================================================================
    // 4. TRUE 1:1 Scale Foreground Rocky River Channel & Dense Riverbank Understory!
    //    (Prominent 0.7–1.25 m emergent mossy boulders + 10–26 cm dark wet cobble bars
    //     + waist-high sword ferns & arching shoreline sedges!)
    // ========================================================================
    // (a) 16 Curated Prominent Emergent Mossy River Boulders (`sc = 2600..4400` = `0.7–1.25 m` real diameter!)
    //     directly framing BOTH `terrace` (`[449, 395, 1460]`, yaw=-80) and `waterline` (`[449, 145, 3109]`, yaw=-60)!
    let hero_river_boulders: [([i32; 2], f64, i32, bool); 16] = [
        ([-560, 4120], 0.42, 3400, true),   // Left-midstream prominent emergent mossy boulder
        ([840, 4340], 1.85, 3600, false),   // Right-bank granite anchor boulder
        ([-180, 4880], 2.70, 2950, true),   // Mid-river emergent wet mossy boulder!
        ([540, 5260], 0.95, 3700, true),    // Far-right shoreline mossy boulder
        ([-980, 4680], 3.40, 4100, true),   // Left-bank large mossy rock outcrop
        ([1080, 3960], 1.25, 3100, false),  // Right foreground shoreline boulder
        ([-760, 3560], 2.15, 2850, true),   // Near-left bank boulder visible from terrace!
        ([140, 5680], 4.10, 3350, true),    // Far-bend river boulder
        ([-1360, 5340], 0.65, 4300, true),  // Left hillside mossy boulder
        ([1380, 5620], 2.95, 3900, false),  // Right hillside granite boulder
        ([-340, 3780], 1.48, 2550, true),   // Near-waterline mossy cobble-boulder!
        ([320, 4520], 3.80, 2750, false),   // Mid-channel wet emergent rock
        ([-680, 5180], 0.88, 3550, true),   // Left-bend mossy rock
        ([-40, 4240], 2.24, 2450, false),   // Center-channel low wet rock!
        ([760, 4820], 5.10, 3150, true),    // Right-bank mossy boulder
        ([-1180, 3980], 1.92, 3650, true),  // Left-bank nurse-log companion boulder
    ];
    for &([bx, bz], yaw, sc, use_moss) in &hero_river_boulders {
        if !clears_v8b_cameras_xz(bx, bz, 120) {
            continue;
        }
        let (by, bw, _) = sampler.sample(bx, bz);
        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.04, -0.03, 0.0, 0.0, sc);
        let bh = if use_moss { blas_moss_rock } else { blas_boulder };
        // Seated into `by - 22` so bottom grips riverbed and mossy cap emerges dramatically out of water!
        builder.add_instance(0, bh, 0, [bx, by - 22, bz], xf, [202, 208, 198], 0, 3867, ScatterKind::GraniteBoulder, if bw > 0 { 255 } else { 204 });
        stats.granite_boulders_outcrops += 1;
        stats.effective_triangles += bh.smooth_tri_count;

        // Tuck true-scale waist-high sword fern (`sc=2700`) + arching shoreline sedge (`sc=2650`) beside dry/margin boulders!
        if bw <= 10 {
            let (fy, fbw, _) = sampler.sample(bx + 150, bz - 85);
            if fbw <= 6 && clears_v8b_cameras_xz(bx + 150, bz - 85, 90) && stats.sword_ferns < 160 {
                let fxf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw + 0.9, 0.0, 0.0, 0.0, 0.0, 2750);
                builder.add_instance(0, blas_fern, 0, [bx + 150, fy - 6, bz - 85], fxf, [188, 202, 180], 92, 3867, ScatterKind::SwordFern, 196);
                stats.sword_ferns += 1;
                stats.effective_triangles += blas_fern.smooth_tri_count + blas_fern.tri_count;
            }
            for &(sdx, sdz) in &[(-155, 95), (130, 120)] {
                let (sy, sbw, _) = sampler.sample(bx + sdx, bz + sdz);
                if sbw <= 16 && clears_v8b_cameras_xz(bx + sdx, bz + sdz, 90) && stats.open_meadow_sedge_carpets < 300 {
                    let sxf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw + f64::from(sdx) * 0.02, 0.0, 0.0, 0.0, 0.0, 2650);
                    builder.add_instance(0, blas_olive_sedge, 0, [bx + sdx, sy - 4, bz + sdz], sxf, [192, 198, 180], 112, 3867, ScatterKind::RiparianSedge, 224);
                    stats.open_meadow_sedge_carpets += 1;
                    stats.effective_triangles += blas_olive_sedge.smooth_tri_count;
                }
            }
        }
    }

    // (b) Dense TRUE-SCALE (`10–26 cm`, `sc = 1100..2550`!) dark wet submerged river cobble bars
    //     directly carpeting the foreground `terrace` & `waterline` rocky river channel (`z in [2100..6400]`)!
    for cell in &band_cells {
        let (cx0, cz0) = cell.world_center_xz_q8();
        if !(-2200..=2200).contains(&cx0) || !(2100..=6400).contains(&cz0) {
            continue;
        }
        let wet_or_bar = cell.water_q8 > 0 || cell.shore_wet_bank() || cell.shore_pebble() >= 10 || cell.bank_damp >= 100;
        if !wet_or_bar {
            continue;
        }
        let cob_n = if cell.water_q8 > 0 { 18usize } else { 12usize };
        for _ in 0..cob_n {
            if stats.current_sorted_cobbles >= 290 {
                break;
            }
            let rx = cx0 - 480 + ((next_u32(&mut rng) % 960) as i32);
            let rz = cz0 - 480 + ((next_u32(&mut rng) % 960) as i32);
            if inside_northlight_exclusion(rx, rz) {
                continue;
            }
            let (by, bw, _) = sampler.sample(rx, rz);
            let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
            let pitch = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.012;
            let roll = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.012;
            // TRUE 10–26 cm smooth wet river cobbles (`sc = 1150..2550`), clearly visible through clear water!
            let flow_boost = (bw.clamp(0, 64) * 10).min(560);
            let sc = 1150 + flow_boost + ((next_u32(&mut rng) % 920) as i32);
            let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, pitch, roll, 0.0, 0.0, sc);
            let base_t = 174 + ((next_u32(&mut rng) & 47) as u8);
            builder.add_instance(0, blas_cobble, 0, [rx, by + 2, rz], xf, [base_t.saturating_sub(6), base_t, base_t.saturating_add(4)], 0, cell.cell_id(), ScatterKind::RiverCobble, if bw > 0 { 255 } else { cell.bank_damp.clamp(0, 255) as u8 });
            stats.current_sorted_cobbles += 1;
            stats.effective_triangles += blas_cobble.smooth_tri_count;
        }
    }

    // (c) Remaining valley understory shrubs, open-sunlit sedges, ferns, cutbanks, logjams, boulders & cobbles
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

        // True `1.0–1.8 m` bushy vine-maple & salal understory shrubs (`sc = 2800..4300`!)
        if cell.water_q8 <= 8 && (cell.fern > 0 || cell.moss >= 20 || cell.conifer_duff >= 24 || cell.alder > 0) {
            let shrub_want = if near_core { 2usize } else { 1usize };
            for _ in 0..shrub_want {
                if stats.understory_shrubs >= 115 {
                    break;
                }
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    if bw <= 6 && clears_v8b_cameras_xz(rx, rz, 340) {
                        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                        let sc = 2800 + ((next_u32(&mut rng) % 1500) as i32);
                        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, wind_tx * 0.4, wind_tz * 0.4, sc);
                        let tv = 198 + ((next_u32(&mut rng) & 35) as u8);
                        builder.add_instance(0, blas_shrub, 0, [rx, by - 10, rz], xf, [tv, tv, tv.saturating_sub(10)], 64, cell_id, ScatterKind::SwordFern, damp);
                        stats.understory_shrubs += 1;
                        stats.effective_leaves_fronds += shrub_leaves;
                        stats.effective_triangles += blas_shrub.tri_count;
                    }
                }
            }
        }

        // Open-sunlit muted olive-sedge tussocks (`sc = 2200..3400`!) strictly excluded inside conifer drip-lines
        let grass_driver = cell.grass * 2 + cell.sedge * 2 + if cell.water_q8 <= 18 && cell.soil >= 64 { 24 } else { 0 };
        if cell.water_q8 <= 20 && grass_driver > 0 {
            let want = if near_core { 5usize } else { 3usize };
            for _ in 0..want {
                if stats.open_meadow_sedge_carpets >= 290 {
                    break;
                }
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    if bw > 14 || !clears_v8b_cameras_xz(rx, rz, 60) {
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
                    let sc = 2200 + ((next_u32(&mut rng) % 1200) as i32);
                    let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, wind_tx * 0.5, wind_tz * 0.5, sc);
                    let gt = 192 + ((next_u32(&mut rng) & 35) as u8);
                    builder.add_instance(0, blas_olive_sedge, 0, [rx, by - 4, rz], xf, [gt, gt, gt.saturating_sub(16)], 112, cell_id, ScatterKind::RiparianSedge, damp);
                    stats.open_meadow_sedge_carpets += 1;
                    stats.effective_triangles += blas_olive_sedge.smooth_tri_count;
                }
            }
        }

        // Waist-high sword ferns (`sc = 2300..3500`) thriving on damp banks & shaded slopes!
        let fern_driver = cell.fern * 4 + cell.conifer_duff / 3 + cell.moss + cell.bank_damp / 4;
        if cell.water_q8 <= 8 && fern_driver >= 18 {
            let fern_n = if near_core { 2usize } else { 1usize };
            for _ in 0..fern_n {
                if stats.sword_ferns >= 175 {
                    break;
                }
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    if bw <= 6 && clears_v8b_cameras_xz(rx, rz, 100) {
                        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                        let sc = 2300 + ((next_u32(&mut rng) % 1200) as i32);
                        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, wind_tx * 0.5, wind_tz * 0.5, sc);
                        let gt = 190 + ((next_u32(&mut rng) & 31) as u8);
                        builder.add_instance(0, blas_fern, 0, [rx, by - 6, rz], xf, [gt.saturating_sub(12), gt, gt.saturating_sub(18)], 92, cell_id, ScatterKind::SwordFern, damp);
                        stats.sword_ferns += 1;
                        stats.effective_triangles += blas_fern.smooth_tri_count + blas_fern.tri_count;
                    }
                }
            }
        }

        // Eroded cutbanks & woody river logjams (true scale `sc = 2400..3600`!)
        let (_, _, c_slope) = sampler.sample(cx0, cz0);
        if near_core && (wet_bank || cell.bank_damp >= 110) && cell.water_q8 <= 22 {
            if c_slope >= 48 && stats.eroded_cutbanks < 22 {
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    if bw <= 16 && clears_v8b_cameras_xz(rx, rz, 240) {
                        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                        let sc = 2400 + ((next_u32(&mut rng) % 1100) as i32);
                        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
                        let bh = if (stats.eroded_cutbanks & 1) == 0 { blas_cutbank } else { blas_root_tangle };
                        builder.add_instance(0, bh, 0, [rx, by - 14, rz], xf, [206, 200, 190], 0, cell_id, ScatterKind::ExposedRootWrack, damp.max(180));
                        stats.eroded_cutbanks += 1;
                        stats.effective_triangles += bh.smooth_tri_count + bh.tri_count;
                    }
                }
            }
            if (cell.wrack_load >= 16 || pebble_score >= 28 || cell.water_q8 > 0) && stats.river_logjams < 14 {
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    if bw <= 28 && clears_v8b_cameras_xz(rx, rz, 240) {
                        let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                        let sc = 2600 + ((next_u32(&mut rng) % 1100) as i32);
                        let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
                        builder.add_instance(0, blas_logjam, 0, [rx, by - 6, rz], xf, [210, 206, 196], 0, cell_id, ScatterKind::ExposedRootWrack, 255);
                        stats.river_logjams += 1;
                        stats.effective_triangles += blas_logjam.prim_count;
                    }
                }
            }
        }

        // Additional true-scale valley boulders & slope granite outcrops (`sc = 2200..4400`)
        let rock_want = if c_slope >= 240 { 2usize } else if near_core && cell.water_q8 <= 42 && (cell.soil < 205 || pebble_score >= 24) { 1usize } else { 0 };
        for _ in 0..rock_want {
            if stats.granite_boulders_outcrops >= 80 {
                break;
            }
            if let Some((rx, rz, by, bw, slp)) = pick(&mut rng) {
                if bw < 64 && clears_v8b_cameras_xz(rx, rz, 200) {
                    let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                    let pitch = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.008;
                    let roll = (f64::from(next_u32(&mut rng) & 63) - 32.0) * 0.008;
                    let sc = if slp >= 240 { 2800 + ((next_u32(&mut rng) % 1800) as i32) } else { 2100 + ((next_u32(&mut rng) % 1500) as i32) };
                    let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, pitch, roll, 0.0, 0.0, sc);
                    let tone = 198 + ((next_u32(&mut rng) & 35) as u8);
                    let bh = if (stats.granite_boulders_outcrops & 1) == 0 { blas_boulder } else { blas_moss_rock };
                    builder.add_instance(0, bh, 0, [rx, by - 24, rz], xf, [tone, tone, tone], 0, cell_id, ScatterKind::GraniteBoulder, damp.max(if bw > 0 { 255 } else { 0 }));
                    stats.granite_boulders_outcrops += 1;
                    stats.effective_triangles += bh.smooth_tri_count;
                }
            }
        }

        // Remaining submerged river cobbles further along creek (`sc = 1100..2200`)
        if near_core && (pebble_score >= 16 || wet_bank || cell.water_q8 > 0) {
            for _ in 0..6usize {
                if stats.current_sorted_cobbles >= 400 {
                    break;
                }
                if let Some((rx, rz, by, bw, _)) = pick(&mut rng) {
                    let yaw = f64::from(next_u32(&mut rng) & 1023) * (std::f64::consts::TAU / 1024.0);
                    let sc = 1100 + (bw.clamp(0, 64) * 8).min(480) + ((next_u32(&mut rng) % 720) as i32);
                    let xf = Pga16TransformQ12::from_pga16_angles_and_scale(yaw, 0.0, 0.0, 0.0, 0.0, sc);
                    let base_t = 172 + ((next_u32(&mut rng) & 43) as u8);
                    builder.add_instance(0, blas_cobble, 0, [rx, by + 2, rz], xf, [base_t.saturating_sub(6), base_t, base_t.saturating_add(4)], 0, cell_id, ScatterKind::RiverCobble, damp.max(if bw > 0 { 255 } else { 0 }));
                    stats.current_sorted_cobbles += 1;
                    stats.effective_triangles += blas_cobble.smooth_tri_count;
                }
            }
        }
    }

    // 5. Bank 1: 100.00% IDENTICAL Museum-Grade Northlight Study Interior!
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
        wbvh2_trace_with_steps_bvhcode_parity,
    };
    use crate::oracle::{Operation, OracleClient};
    use crate::photogrammetry_ingest::sha256_hex;
    use crate::world::World;
    use std::path::PathBuf;
    use wrela_host::WrelaHost;

    #[test]
    fn v9_organic_trees_feathery_foliage_river_boulders_and_bvhcode_parity() {
        let cells = sample_offline_full_valley_cells();
        let bundle = build_northlight_v9_wbvh2(&cells, None, 0x42A1_0009).expect("build v9");
        let e = &bundle.ecology_stats;
        assert_eq!(e.simulated_years, 300);
        assert!(e.total_standing_trees >= 180, "expected >=180 organic trees, got {}", e.total_standing_trees);
        assert!(e.old_growth_spruces >= 20 && e.old_growth_firs >= 20);
        assert!(e.standing_snags >= 5);
        assert!(e.fallen_nurse_logs >= 4);
        assert!(e.granite_boulders_outcrops >= 50);
        assert!(e.current_sorted_cobbles >= 240);
        assert!(e.sword_ferns >= 80);
        assert!(e.understory_shrubs >= 60);

        // 1. Strict camera lens clearance (`>= 3.0 m` clear in front of terrace & waterline cameras!)
        for &(cam_label, cam_pos) in &[("terrace", [449, 395, 1460]), ("waterline", [449, 145, 3109])] {
            for gy in -4..=4 {
                for gx in -8..=8 {
                    let d = normalize_q12_int(gx * 340, gy * 180 + 60, 4096);
                    let (h, ts, bs) = wbvh2_trace_with_steps_bvhcode_parity(
                        &bundle.wbvh2_words, 0, cam_pos[0], cam_pos[1], cam_pos[2], d[0], d[1], d[2], 768,
                    );
                    assert!(ts < WBVH2_STEP_CAP && bs < WBVH2_STEP_CAP);
                    assert_eq!(h[0], -1, "Bank 0 intruded < 3.0 m in front of {cam_label}: t={} mat={}", h[0], h[3] & 0x3FFF);
                }
            }
        }

        // 2. Direct golden late-afternoon sunlight reaching the river bend `[0, bed+water+96, 4400]`!
        let sampler = ValleySampler64::from_cells(&cells);
        let (ry, rw, _) = sampler.sample(0, 4400);
        let sun_d = normalize_q12_int(2360, 1680, 2890);
        let (h_sun, _, _) = wbvh2_trace_with_steps_bvhcode_parity(
            &bundle.wbvh2_words, 0, 0, ry + rw + 96, 4400, sun_d[0], sun_d[1], sun_d[2], 14_000,
        );
        assert_eq!(h_sun[0], -1, "v9 river bend blocked from sun by t={} mat={}", h_sun[0], h_sun[3] & 0x3FFF);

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
            let n = unpack_n_q9(h[4]);
            let n2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
            assert!(n2 > 180_000 && n2 <= 270_000);
        }
    }

    #[test]
    #[ignore = "baker utility (M11): writes .wrela-assets/northlight_v9.wbvh2 from live t=5140 browser_walk.Wrela + CC0 cache"]
    fn bake_northlight_v9_wbvh2_live() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .expect("workspace root");
        let cache_dir = std::env::var("WRELA_CC0_CACHE")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap()).join("wrela-cc0-cache"));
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

        let bundle = build_northlight_v9_wbvh2(&cells, Some(&scans), 0x42A1_0009)
            .expect("build northlight_v9 WBVH2");
        let audit = validate_wbvh2(&bundle.wbvh2_words).expect("validate v9 WBVH2");
        assert_eq!(audit.sha256, bundle.wbvh2_audit.sha256);

        let out_path = root.join(".wrela-assets/northlight_v9.wbvh2");
        std::fs::create_dir_all(out_path.parent().unwrap()).expect("mkdir .wrela-assets");
        let bytes = i32_words_to_le_bytes(&bundle.wbvh2_words);
        std::fs::write(&out_path, &bytes).expect("write northlight_v9.wbvh2");
        assert_eq!(sha256_hex(&bytes), audit.sha256);

        // Camera clearance + sunlit corridor + Bank 0/1 trace audit on live valley!
        for &(cam_label, cam_pos) in &[("terrace", [449, 395, 1460]), ("waterline", [449, 145, 3109])] {
            for gy in -4..=4 {
                for gx in -8..=8 {
                    let d = normalize_q12_int(gx * 340, gy * 180 + 60, 4096);
                    let (h, _, _) = wbvh2_trace_with_steps_bvhcode_parity(
                        &bundle.wbvh2_words, 0, cam_pos[0], cam_pos[1], cam_pos[2], d[0], d[1], d[2], 768,
                    );
                    assert_eq!(h[0], -1, "live v9 {cam_label} intrusion t={} mat={}", h[0], h[3] & 0x3FFF);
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
            "  v9 Organic Ecology: standing={} (spruce_a={} fir={} spruce_b={} alder={} snags={}), nurse_logs={}, saplings={}, shrubs={}, conformed_duff={} (grass_blocked={}), sedge={}, ferns={}, cutbanks={}, logjams={}, boulders={}, cobbles={}, eff_shoots={}, eff_tris={}",
            e.total_standing_trees, e.old_growth_spruces, e.old_growth_firs, e.second_growth_spruces,
            e.riparian_alders, e.standing_snags, e.fallen_nurse_logs, e.nurse_log_and_gap_saplings,
            e.understory_shrubs, e.conifer_duff_mats, e.grass_blocked_by_canopy_duff,
            e.open_meadow_sedge_carpets, e.sword_ferns, e.eroded_cutbanks, e.river_logjams,
            e.granite_boulders_outcrops, e.current_sorted_cobbles, e.effective_leaves_fronds, e.effective_triangles
        );
        println!(
            "  v9 Audit: river_sun_occ={} (0=direct_sun!), bank0_hits={} (max_tlas={} max_blas={}) [cap={}]",
            river_sun_occ, b0_hits, b0_max_tlas, b0_max_blas, WBVH2_STEP_CAP
        );
    }
}
