//! Phase 42 §5.2 (M7) — Export Checked `< 30 m` Explicit Hierarchical Micro-Geometry `WBVH1` Assets
//! & Physically Measured CC0-1.0 PBR Atlas from REAL Poly Haven Photogrammetry Scans + Live
//! Compiled `browser_walk.Wrela` (`t=5140`, Northlight `c=25..30, r=53..59`):
//!   1. `cartridges/std/materials/micro_riverbank_patch.Wrela` + `.json`
//!   2. `cartridges/std/materials/micro_study_terrace.Wrela` + `.json`
//!   3. `cartridges/std/materials/pbr_measured_atlas.Wrela` + `.json`
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use wrela_host::WrelaHost;
use wrela_tune::micro_geo_exporter::{
    build_riverbank_micro_patch_with_scans, build_study_terrace_micro_patch,
    export_wrela_pbr_measured_atlas, normalize_q12_int, sample_default_riverbank_cells,
    wbvh1_trace_with_steps, ExternalCc0Scans, RiverbankPatchConfig, ValleyCellMicroSample,
};
use wrela_tune::oracle::{Operation, OracleClient};
use wrela_tune::photogrammetry_ingest::{decode_polyhaven_pbr_surface, sha256_hex};
use wrela_tune::world::World;

fn sample_live_browser_walk_cells(root: &PathBuf) -> Result<Vec<ValleyCellMicroSample>, String> {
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

    // Step 5140 ticks (= 80+ `@Valley__deep` epochs, matching `northlight_open_t5140.state`!).
    for _ in 0..5140 {
        vm.step_v2(1_000_000_000)
            .map_err(|e| format!("step browser_walk: {e}"))?;
    }

    let mut cells = Vec::with_capacity(42);
    for r in 53..=59usize {
        for c in 25..=30usize {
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

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root");
    let mat_dir = root.join("cartridges/std/materials");

    let args: Vec<String> = std::env::args().collect();
    let live_mode = args.iter().any(|a| a == "--live-valley");
    let skip_pbr = args.iter().any(|a| a == "--skip-pbr");
    let cache_dir: Option<PathBuf> = args
        .windows(2)
        .find(|w| w[0] == "--cc0-cache")
        .map(|w| PathBuf::from(&w[1]));

    let ext_scans = cache_dir.as_ref().map(|dir| {
        eprintln!("[micro-export] ingesting REAL Poly Haven CC0-1.0 3D photogrammetry scans from {}...", dir.display());
        let loaded = ExternalCc0Scans::load_from_polyhaven_cache(dir)
            .expect("load Poly Haven CC0 3D scans");
        for (label, (mesh, prov)) in [
            ("boulder", &loaded.boulder),
            ("cobble", &loaded.cobble),
            ("moss_rock", &loaded.moss_rock),
            ("fern", &loaded.fern),
            ("root_cluster", &loaded.root_cluster),
            ("dry_branch", &loaded.dry_branch),
        ] {
            eprintln!(
                "  CC0 {label:<12}: asset={} src_tris={} -> dec_tris={} gltf_sha={} bin_sha={}",
                prov.asset,
                prov.source_triangles,
                mesh.triangle_count(),
                &prov.gltf_sha256[..12],
                &prov.bin_sha256[..12],
            );
        }
        loaded
    });

    let cells = if live_mode {
        eprintln!("[micro-export] stepping compiled browser_walk.Wrela 5140 ticks for live Valley__Cell columns...");
        sample_live_browser_walk_cells(&root).expect("sample live browser_walk cells")
    } else {
        sample_default_riverbank_cells()
    };

    // 1. Export `micro_riverbank_patch.Wrela` + `.json` provenance receipt!
    let cfg = RiverbankPatchConfig::default();
    let patch = build_riverbank_micro_patch_with_scans(&cells, &cfg, ext_scans.as_ref())
        .expect("build riverbank micro patch");
    assert_eq!(patch.palubicki_pipe_violations, 0);
    assert_eq!(patch.palubicki_water_residual, 0);
    assert_eq!(patch.palubicki_carbon_residual, 0);

    let rb_path = mat_dir.join("micro_riverbank_patch.Wrela");
    fs::write(&rb_path, &patch.wrela_source).expect("write micro_riverbank_patch.Wrela");
    let rb_receipt = json!({
        "module": patch.module_name,
        "license": "CC0-1.0",
        "liveValleyTick": if live_mode { 5140 } else { 0 },
        "wrelaModuleSha256": sha256_hex(patch.wrela_source.as_bytes()),
        "wbvh1Sha256": patch.audit.sha256,
        "wbvh1Words": patch.audit.total_words,
        "nodes": patch.audit.node_count,
        "prims": patch.audit.prim_count,
        "insts": patch.audit.inst_count,
        "scatter": patch.scatter,
        "externalScans": patch.external_scan_receipts,
    });
    fs::write(
        mat_dir.join("micro_riverbank_patch.json"),
        serde_json::to_string_pretty(&rb_receipt).unwrap() + "\n",
    )
    .expect("write micro_riverbank_patch.json");

    println!(
        "Exported {}: {} B ({} WBVH1 words = {} KB), nodes={}, prims={} (tri={}, cap={}, brick={}), insts={}, eff_leaves={}, eff_tris={}, ext_scans={}",
        rb_path.display(),
        patch.wrela_source.len(),
        patch.audit.total_words,
        patch.audit.total_bytes / 1024,
        patch.audit.node_count,
        patch.audit.prim_count,
        patch.audit.tri_prims,
        patch.audit.capsule_prims,
        patch.audit.brick_prims,
        patch.audit.inst_count,
        patch.scatter.effective_leaves,
        patch.scatter.effective_triangles,
        patch.external_scan_receipts.len(),
    );

    println!(
        "  scatter: alder_clusters={} spruce_plumes={} boulders={} cobbles={} ferns={} sedges={} duff={} root_moss={}",
        patch.scatter.alder_leaf_clusters,
        patch.scatter.spruce_needle_plumes,
        patch.scatter.granite_boulders,
        patch.scatter.river_cobbles,
        patch.scatter.sword_ferns,
        patch.scatter.riparian_sedges,
        patch.scatter.duff_wrack_clusters,
        patch.scatter.exposed_root_moss,
    );

    // 2. Export `micro_study_terrace.Wrela` + `.json` (Northlight study desk + beveled patio slabs + brass lamp + mossy terrace boulders)!
    let st = build_study_terrace_micro_patch(ext_scans.as_ref(), cfg.seed ^ 0x570D)
        .expect("build study/terrace micro patch");
    let st_path = mat_dir.join("micro_study_terrace.Wrela");
    fs::write(&st_path, &st.wrela_source).expect("write micro_study_terrace.Wrela");
    let st_receipt = json!({
        "module": st.module_name,
        "license": "CC0-1.0",
        "wrelaModuleSha256": sha256_hex(st.wrela_source.as_bytes()),
        "wbvh1Sha256": st.audit.sha256,
        "wbvh1Words": st.audit.total_words,
        "nodes": st.audit.node_count,
        "prims": st.audit.prim_count,
        "insts": st.audit.inst_count,
        "slabCount": st.slab_count,
        "plankCount": st.plank_count,
        "fixturePrims": st.fixture_prims,
        "terraceBoulders": st.terrace_boulders,
        "externalScans": st.external_scan_receipts,
    });
    fs::write(
        mat_dir.join("micro_study_terrace.json"),
        serde_json::to_string_pretty(&st_receipt).unwrap() + "\n",
    )
    .expect("write micro_study_terrace.json");
    println!(
        "Exported {}: {} B ({} WBVH1 words = {} KB), nodes={}, prims={}, insts={}, slabs={}, planks={}, fixtures={}, terrace_boulders={}",
        st_path.display(),
        st.wrela_source.len(),
        st.audit.total_words,
        st.audit.total_bytes / 1024,
        st.audit.node_count,
        st.audit.prim_count,
        st.audit.inst_count,
        st.slab_count,
        st.plank_count,
        st.fixture_prims,
        st.terrace_boulders,
    );

    // 3. Export `pbr_measured_atlas.Wrela` + `.json` from 4 real Poly Haven 1K CC0 PBR texture sets!
    if !skip_pbr {
        if let Some(dir) = cache_dir.as_ref() {
            let tex_root = dir.join("textures");
            let assets = ["slab_tiles", "oak_wood_planks", "river_small_rocks", "moss_wood"];
            let mut surfaces = Vec::with_capacity(assets.len());
            for asset in assets {
                let surf = decode_polyhaven_pbr_surface(asset, &tex_root.join(asset), 64)
                    .unwrap_or_else(|e| panic!("decode Poly Haven PBR {asset}: {e}"));
                eprintln!(
                    "  PBR {asset:<18}: 64x64 mean_rgb={:?} mean_rough={} diff_sha={}",
                    surf.mean_rgb,
                    surf.mean_roughness,
                    &surf.diffuse_sha256[..12],
                );
                surfaces.push(surf);
            }
            let (atlas_src, atlas_receipt) =
                export_wrela_pbr_measured_atlas("PbrMeasuredAtlas", &surfaces)
                    .expect("export pbr_measured_atlas");
            let atlas_path = mat_dir.join("pbr_measured_atlas.Wrela");
            fs::write(&atlas_path, &atlas_src).expect("write pbr_measured_atlas.Wrela");
            fs::write(
                mat_dir.join("pbr_measured_atlas.json"),
                serde_json::to_string_pretty(&atlas_receipt).unwrap() + "\n",
            )
            .expect("write pbr_measured_atlas.json");
            println!(
                "Exported {}: {} B (4 x 64x64 = 16384 texels x 2 planes = 128 KB)",
                atlas_path.display(),
                atlas_src.len(),
            );
        }
    }

    // 4. Diagnostic ray-trace audit across all 3 Northlight hero cameras (`#372`) on BOTH WBVH1 patches!
    for &(name, cam) in &[
        ("desk", [0, 305, -140]),
        ("terrace", [449, 395, 1460]),
        ("waterline", [449, 145, 3109]),
    ] {
        let mut rb_hits = 0usize;
        let mut st_hits = 0usize;
        let mut rb_max_tlas = 0usize;
        let mut rb_max_blas = 0usize;
        let mut st_max_tlas = 0usize;
        let mut st_max_blas = 0usize;
        let mut mat_counts = [0usize; 12];
        for gy in -16..=16 {
            for gx in -24..=24 {
                let d = normalize_q12_int(gx * 110, gy * 90 - 420, 4096);
                let (h, rt, rb) = wbvh1_trace_with_steps(&patch.bvh_words, cam[0], cam[1], cam[2], d[0], d[1], d[2], 7680);
                rb_max_tlas = rb_max_tlas.max(rt);
                rb_max_blas = rb_max_blas.max(rb);
                if h[0] >= 0 {
                    rb_hits += 1;
                    let m = (h[3] & 0x3FFF) as usize;
                    if m < mat_counts.len() {
                        mat_counts[m] += 1;
                    }
                }
                let (hs, st_t, st_b) = wbvh1_trace_with_steps(&st.bvh_words, cam[0], cam[1], cam[2], d[0], d[1], d[2], 7680);
                st_max_tlas = st_max_tlas.max(st_t);
                st_max_blas = st_max_blas.max(st_b);
                if hs[0] >= 0 {
                    st_hits += 1;
                }
            }
        }
        println!(
            "Camera {name:<9} {:?}: riverbank_hits={rb_hits}/1617 (steps tlas<={rb_max_tlas} blas<={rb_max_blas}) study_terrace_hits={st_hits}/1617 (steps tlas<={st_max_tlas} blas<={st_max_blas}) | rb_mats={mat_counts:?}",
            cam
        );
    }
}
