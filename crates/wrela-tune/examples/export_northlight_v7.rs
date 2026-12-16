//! Phase 42 M9 (`v7` Photographic Wave) — Export Zero-Copy Binary `WBVH2` + `WPBR1` Assets
//! & Checked CC0-1.0 Provenance Receipt:
//!   1. `.wrela-assets/northlight_v7.wbvh2` (2-bank SAH TLAS/BLAS: `0–150 m` forested valley + museum study)
//!   2. `.wrela-assets/northlight_v7.wpbr1` (`512×512` × 8 real Poly Haven CC0-1.0 PBR texture atlas)
//!   3. `cartridges/std/materials/northlight_v7_assets.json` (checked SHA-256 & CC0-1.0 provenance receipt)
use std::fs;
use std::path::{Path, PathBuf};
use wrela_host::WrelaHost;
use wrela_tune::micro_geo_exporter::{normalize_q12_int, unpack_n_q9, ValleyCellMicroSample};
use wrela_tune::northlight_v7_assets::{
    build_northlight_v7_manifest_json, build_northlight_v7_wbvh2, build_offline_wpbr1_atlas,
    load_polyhaven_wpbr1_atlas, sample_offline_full_valley_cells, validate_wbvh2, validate_wpbr1,
    wbvh2_occluded, wbvh2_trace_with_steps, wpbr1_tex_bilerp_rgba, V7ExternalScans,
    WBVH2_STEP_CAP,
};
use wrela_tune::oracle::{Operation, OracleClient};
use wrela_tune::photogrammetry_ingest::sha256_hex;
use wrela_tune::world::World;

/// Step compiled `browser_walk.Wrela` for `5140` ticks (matching `northlight_open_t5140.state`)
/// and extract ALL `64×64 = 4,096` live committed `Valley__Cell` ecological columns!
fn sample_live_full_valley_cells(root: &Path) -> Result<Vec<ValleyCellMicroSample>, String> {
    let bw_path = root.join("cartridges/bench_v2/browser_walk.Wrela");
    let src = fs::read(&bw_path).map_err(|e| format!("read {}: {e}", bw_path.display()))?;
    let oracle_bin = root.join("spec/.lake/build/bin/wrela-oracle");
    let mut worker = OracleClient::discover(Some(&oracle_bin))
        .map_err(|e| format!("discover oracle: {e}"))?
        .spawn_worker()
        .map_err(|e| format!("spawn oracle: {e}"))?;

    let linked = worker
        .link_file(&bw_path, &src)
        .map_err(|e| format!("link browser_walk: {e}"))?;
    if !linked.accepted {
        return Err(format!("browser_walk rejected: {}", linked.metadata));
    }
    let wasm = worker
        .request(Operation::Inspect, &linked.artifact, "wasm")
        .map_err(|e| format!("compile browser_walk wasm: {e}"))?;
    if !wasm.accepted {
        return Err(format!("browser_walk wasm rejected: {}", wasm.metadata));
    }
    let initial = World::load_checked(&mut worker, &linked.artifact)
        .map_err(|e| format!("load_checked browser_walk: {e}"))?;
    let init_bytes = initial.state().to_vec();
    let mut vm = WrelaHost::with_layout(initial.manifest.layout().into())
        .map_err(|e| format!("host: {e}"))?
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, initial.manifest)
        .map_err(|e| format!("instantiate: {e}"))?;
    vm.state_mut().copy_from_slice(&init_bytes);

    for _ in 0..5140 {
        vm.step_v2(1_000_000_000)
            .map_err(|e| format!("step browser_walk: {e}"))?;
    }

    let mut cells = Vec::with_capacity(64 * 64);
    for r in 0..64usize {
        for c in 0..64usize {
            let idx = c + r * 64;
            let read = |name: &str| -> Result<i32, String> {
                vm.read_field::<i32>(name, idx)
                    .map_err(|e| format!("read {name}[{idx}]: {e}"))
            };
            cells.push(ValleyCellMicroSample {
                u: c,
                v: r,
                surface_height_q8: read("surface_height")?,
                water_q8: read("Valley__water")?,
                shore_grade: read("Valley__shore_grade")?,
                conifer_duff: read("Valley__conifer_duff")?,
                wrack_load: read("wrack_load")?,
                exposed_roots: read("Valley__exposed_roots")?,
                soil: read("Valley__soil")?,
                bank_damp: read("bank_damp")?,
                grass: read("Valley__grass")?,
                fern: read("Valley__fern")?,
                sedge: read("Valley__sedge")?,
                moss: read("Valley__moss")?,
                alder: read("Valley__alder")?,
                fir: read("Valley__fir")?,
                wind_x: read("Valley__wind_x")?,
                wind_z: read("Valley__wind_z")?,
                reed_bend: read("reed_bend")?,
                crown_dna: read("Valley__crown_dna")?,
                bud_export_meta: read("Valley__bud_export_meta")?,
            });
        }
    }
    Ok(cells)
}

fn write_i32_le_file(path: &Path, words: &[i32]) -> Result<String, String> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    fs::write(path, &bytes).map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok(sha256_hex(&bytes))
}

fn write_u32_le_file(path: &Path, words: &[u32]) -> Result<String, String> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    fs::write(path, &bytes).map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok(sha256_hex(&bytes))
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root");

    let args: Vec<String> = std::env::args().collect();
    let live_mode = args.iter().any(|a| a == "--live-valley");
    let cache_dir: Option<PathBuf> = args
        .windows(2)
        .find(|w| w[0] == "--cc0-cache")
        .map(|w| PathBuf::from(&w[1]));
    let out_dir: PathBuf = args
        .windows(2)
        .find(|w| w[0] == "--out-dir")
        .map(|w| PathBuf::from(&w[1]))
        .unwrap_or_else(|| root.join(".wrela-assets"));
    let manifest_path: PathBuf = args
        .windows(2)
        .find(|w| w[0] == "--manifest")
        .map(|w| PathBuf::from(&w[1]))
        .unwrap_or_else(|| root.join("cartridges/std/materials/northlight_v7_assets.json"));

    let ext_scans = cache_dir.as_ref().map(|dir| {
        eprintln!(
            "[v7-export] ingesting 6 REAL Poly Haven CC0-1.0 high-poly 3D scans from {}...",
            dir.display()
        );
        let loaded = V7ExternalScans::load_high_poly_from_cache(dir)
            .expect("load Poly Haven CC0 high-poly scans");
        for (label, (mesh, prov)) in [
            ("boulder_01", &loaded.boulder),
            ("stone_01", &loaded.cobble),
            ("rock_moss_set_01", &loaded.moss_rock),
            ("fern_02", &loaded.fern),
            ("root_cluster_01", &loaded.root_cluster),
            ("dry_branches_medium_01", &loaded.dry_branch),
        ] {
            eprintln!(
                "  3D scan {label:<24}: src_tris={:<6} -> smooth_tris={:<5} gltf={} bin={}",
                prov.source_triangles,
                mesh.triangle_count(),
                &prov.gltf_sha256[..12],
                &prov.bin_sha256[..12],
            );
        }
        loaded
    });

    let cells = if live_mode {
        eprintln!(
            "[v7-export] stepping compiled browser_walk.Wrela 5140 ticks for ALL 4,096 live Valley__Cell columns..."
        );
        sample_live_full_valley_cells(&root).expect("sample live 64x64 browser_walk cells")
    } else {
        eprintln!("[v7-export] using deterministic offline 64x64 valley grid...");
        sample_offline_full_valley_cells()
    };

    // 1. Build locked `#447` WBVH2 2-bank SAH TLAS/BLAS (Bank 0: 0–150 m valley; Bank 1: museum study)
    let seed = 0x42A1_DE52u32;
    let bundle = build_northlight_v7_wbvh2(&cells, ext_scans.as_ref(), seed)
        .expect("build northlight_v7 WBVH2");
    let wbvh2_check = validate_wbvh2(&bundle.wbvh2_words).expect("validate WBVH2");
    assert_eq!(wbvh2_check.sha256, bundle.wbvh2_audit.sha256);

    let wbvh2_path = out_dir.join("northlight_v7.wbvh2");
    let wbvh2_file_sha = write_i32_le_file(&wbvh2_path, &bundle.wbvh2_words)
        .expect("write northlight_v7.wbvh2");
    assert_eq!(wbvh2_file_sha, bundle.wbvh2_audit.sha256);

    // 2. Build locked `#447` WPBR1 512×512 × 8 real Poly Haven CC0-1.0 PBR texture atlas!
    let (pbr_surfaces, wpbr1_words, wpbr1_audit) = if let Some(dir) = cache_dir.as_ref() {
        eprintln!(
            "[v7-export] building REAL 512x512 x 8 Poly Haven CC0-1.0 WPBR1 PBR atlas from {}...",
            dir.display()
        );
        load_polyhaven_wpbr1_atlas(dir, 512).expect("load Poly Haven 512x512 WPBR1 atlas")
    } else {
        eprintln!("[v7-export] building deterministic offline 64x64 WPBR1 atlas...");
        build_offline_wpbr1_atlas(64).expect("build offline WPBR1 atlas")
    };
    let wpbr1_check = validate_wpbr1(&wpbr1_words).expect("validate WPBR1");
    assert_eq!(wpbr1_check.sha256, wpbr1_audit.sha256);

    for (i, s) in pbr_surfaces.iter().enumerate() {
        eprintln!(
            "  WPBR1 slot[{i}] {:<18} <- {:<18} rgb={:?} rough={} ao={} diff={}",
            s.slot_name,
            s.asset,
            s.mean_rgb,
            s.mean_roughness,
            s.mean_ao,
            &s.diffuse_sha256[..12],
        );
        // Quick bilinear smoke check on both planes!
        let p0 = wpbr1_tex_bilerp_rgba(&wpbr1_words, i as i32, 0, 1536, 2560);
        let p1 = wpbr1_tex_bilerp_rgba(&wpbr1_words, i as i32, 1, 1536, 2560);
        assert!(p0 != 0 && p1 != 0, "empty WPBR1 bilerp on slot {i}");
    }

    let wpbr1_path = out_dir.join("northlight_v7.wpbr1");
    let wpbr1_file_sha = write_u32_le_file(&wpbr1_path, &wpbr1_words)
        .expect("write northlight_v7.wpbr1");
    assert_eq!(wpbr1_file_sha, wpbr1_audit.sha256);

    // 3. Write checked JSON provenance receipt (`cartridges/std/materials/northlight_v7_assets.json`)
    let manifest_json = build_northlight_v7_manifest_json(
        &bundle,
        &wpbr1_audit,
        &pbr_surfaces,
        if live_mode { 5140 } else { 0 },
    );
    fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest_json).unwrap() + "\n",
    )
    .expect("write northlight_v7_assets.json");

    // 4. Multi-camera ray-trace & step-cap diagnostics across Bank 0 (valley) and Bank 1 (study)!
    let mut b0_hits = 0usize;
    let mut b0_max_tlas = 0usize;
    let mut b0_max_blas = 0usize;
    // Waterline + Terrace valley cameras tracing out to `150 m` (`38,400` Q8)!
    for &(origin, y_bias) in &[([0, 260, 2100], -220i64), ([0, 420, 800], -140i64)] {
        for gy in -12..=12 {
            for gx in -20..=20 {
                let d = normalize_q12_int(gx * 130, gy * 90 + y_bias, 4096);
                let (h, ts, bs) = wbvh2_trace_with_steps(
                    &bundle.wbvh2_words,
                    0,
                    origin[0],
                    origin[1],
                    origin[2],
                    d[0],
                    d[1],
                    d[2],
                    38_400,
                );
                b0_max_tlas = b0_max_tlas.max(ts);
                b0_max_blas = b0_max_blas.max(bs);
                if h[0] >= 0 {
                    b0_hits += 1;
                    assert_eq!(
                        wbvh2_occluded(
                            &bundle.wbvh2_words,
                            0,
                            origin[0],
                            origin[1],
                            origin[2],
                            d[0],
                            d[1],
                            d[2],
                            h[0] + 4,
                        ),
                        1,
                        "bank 0 shadow occlusion mismatch"
                    );
                }
            }
        }
    }
    assert!(
        b0_max_tlas < WBVH2_STEP_CAP && b0_max_blas < WBVH2_STEP_CAP,
        "bank 0 exceeded step cap {WBVH2_STEP_CAP}: tlas={b0_max_tlas} blas={b0_max_blas}"
    );

    let mut b1_hits = 0usize;
    let mut b1_max_tlas = 0usize;
    let mut b1_max_blas = 0usize;
    for gy in -14..=14 {
        for gx in -22..=22 {
            let d = normalize_q12_int(gx * 115, gy * 90 - 420, 4096);
            let (h, ts, bs) = wbvh2_trace_with_steps(
                &bundle.wbvh2_words,
                1,
                0,
                305,
                -140,
                d[0],
                d[1],
                d[2],
                7680,
            );
            b1_max_tlas = b1_max_tlas.max(ts);
            b1_max_blas = b1_max_blas.max(bs);
            if h[0] >= 0 {
                b1_hits += 1;
                assert_eq!(
                    wbvh2_occluded(&bundle.wbvh2_words, 1, 0, 305, -140, d[0], d[1], d[2], h[0] + 2),
                    1,
                    "bank 1 shadow occlusion mismatch"
                );
            }
        }
    }
    assert!(
        b1_max_tlas < WBVH2_STEP_CAP && b1_max_blas < WBVH2_STEP_CAP,
        "bank 1 exceeded step cap {WBVH2_STEP_CAP}: tlas={b1_max_tlas} blas={b1_max_blas}"
    );

    // Targeted Bank 1 Museum Study prop probes from desk camera `[0, 305, -140]`!
    for &(label, target) in &[
        ("astrolabe_amber_core", [128, 252, 287]),
        ("astrolabe_ring_top", [128, 290, 287]),
        ("lamp_diffuser", [-138, 296, 229]),
        ("lamp_emerald_shade", [-138, 316, 195]),
        ("paper_stack", [-162, 200, 292]),
        ("leather_journal", [-164, 220, 286]),
        ("open_folio", [-20, 198, 194]),
        ("oak_desk_top", [180, 191, 160]),
    ] {
        let d = normalize_q12_int(
            i64::from(target[0]),
            i64::from(target[1] - 305),
            i64::from(target[2] + 140),
        );
        let (h, _, _) =
            wbvh2_trace_with_steps(&bundle.wbvh2_words, 1, 0, 305, -140, d[0], d[1], d[2], 2048);
        assert!(h[0] >= 0, "missing Bank 1 hit on museum study prop {label}");
        let n = unpack_n_q9(h[4]);
        let n2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        assert!(
            n2 > 180_000 && n2 <= 270_000,
            "invalid smooth Q9 normal {n:?} on {label}"
        );
        eprintln!(
            "  Bank1 probe {:<22}: t={} mat={} inst={} n_q9={:?} uv_q12=({},{})",
            label, h[0], h[1], h[2], n, h[6], h[7]
        );
    }

    println!(
        "Exported WBVH2 {}: {} B ({} words), nodes={}, prims={} (smooth_tri={}, flat_tri={}, cap={}, brick={}), insts={}, smooth_aux={}, bank0_root={}, bank1_root={}, sha256={}",
        wbvh2_path.display(),
        bundle.wbvh2_audit.total_bytes,
        bundle.wbvh2_audit.total_words,
        bundle.wbvh2_audit.node_count,
        bundle.wbvh2_audit.prim_count,
        bundle.wbvh2_audit.smooth_tri_prims,
        bundle.wbvh2_audit.tri_prims,
        bundle.wbvh2_audit.capsule_prims,
        bundle.wbvh2_audit.brick_prims,
        bundle.wbvh2_audit.inst_count,
        bundle.wbvh2_audit.smooth_count,
        bundle.wbvh2_audit.bank0_root,
        bundle.wbvh2_audit.bank1_root,
        bundle.wbvh2_audit.sha256,
    );
    println!(
        "  Valley (bank 0, 0-150m): total_trees={} (hero_trees={} valley_conifers={} valley_alders={}), grass_carpets={}, sedges={}, ferns={}, boulders_outcrops={}, cobbles={}, deadfall_roots={}, duff={}, eff_leaves={}, eff_tris={}",
        bundle.valley_stats.total_trees,
        bundle.valley_stats.hero_trees,
        bundle.valley_stats.valley_conifers,
        bundle.valley_stats.valley_alders,
        bundle.valley_stats.grass_carpets,
        bundle.valley_stats.sedge_tussocks,
        bundle.valley_stats.sword_ferns,
        bundle.valley_stats.granite_boulders_outcrops,
        bundle.valley_stats.river_cobbles,
        bundle.valley_stats.deadfall_logs_roots,
        bundle.valley_stats.duff_clusters,
        bundle.valley_stats.effective_leaves_fronds,
        bundle.valley_stats.effective_triangles,
    );
    println!(
        "  Study  (bank 1): slabs={}, oak_planks={}, study_prims={}, smooth_study_prims={}, terrace_boulders={}",
        bundle.study_stats.patio_slabs,
        bundle.study_stats.desk_planks,
        bundle.study_stats.study_prims,
        bundle.study_stats.smooth_study_prims,
        bundle.study_stats.terrace_boulders,
    );
    println!(
        "  Trace audit: bank0_hits={} (max_tlas={} max_blas={}), bank1_hits={} (max_tlas={} max_blas={}) [cap={}]",
        b0_hits, b0_max_tlas, b0_max_blas, b1_hits, b1_max_tlas, b1_max_blas, WBVH2_STEP_CAP
    );
    println!(
        "Exported WPBR1 {}: {} B ({} slots x {}x{} x 2 planes), sha256={}",
        wpbr1_path.display(),
        wpbr1_audit.total_bytes,
        wpbr1_audit.slot_count,
        wpbr1_audit.tex_dim,
        wpbr1_audit.tex_dim,
        wpbr1_audit.sha256,
    );
    println!("Wrote manifest: {}", manifest_path.display());
}
