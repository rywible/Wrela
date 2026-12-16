//! Phase 42 §5.2 — Export Checked `< 30 m` Explicit Hierarchical Micro-Geometry `WBVH1` Asset
//! (`cartridges/std/materials/micro_riverbank_patch.Wrela`) driven directly by committed
//! `Valley__Cell` columns from compiled `browser_walk.Wrela` (Northlight `c=25..30, r=53..59`)!
use std::fs;
use std::path::PathBuf;
use wrela_host::WrelaHost;
use wrela_tune::micro_geo_exporter::{
    build_riverbank_micro_patch, normalize_q12_int, sample_default_riverbank_cells, wbvh1_trace,
    RiverbankPatchConfig, ValleyCellMicroSample,
};
use wrela_tune::oracle::{Operation, OracleClient};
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

    let live_mode = std::env::args().any(|a| a == "--live-valley");
    let cells = if live_mode {
        eprintln!("[micro-export] stepping compiled browser_walk.Wrela 5120 ticks for live Valley__Cell columns...");
        let live = sample_live_browser_walk_cells(&root).expect("sample live browser_walk cells");
        eprintln!("[micro-export] sampled {} live Valley__Cell records (c=25..30, r=53..59):", live.len());
        for row in live.chunks_exact(6) {
            let r = row[0].v;
            let line: Vec<String> = row
                .iter()
                .map(|c| format!("c{}(g={},w={},sh={},df={},er={})", c.u, c.surface_height_q8, c.water_q8, c.shore_pebble(), c.conifer_duff, c.exposed_roots))
                .collect();
            eprintln!("  r={r}: {}", line.join(" | "));
        }
        live
    } else {
        sample_default_riverbank_cells()
    };

    let cfg = RiverbankPatchConfig::default();
    let patch = build_riverbank_micro_patch(&cells, &cfg).expect("build riverbank micro patch");
    assert_eq!(patch.palubicki_pipe_violations, 0);
    assert_eq!(patch.palubicki_water_residual, 0);
    assert_eq!(patch.palubicki_carbon_residual, 0);

    let out_path = root.join("cartridges/std/materials/micro_riverbank_patch.Wrela");
    fs::write(&out_path, &patch.wrela_source).expect("write micro_riverbank_patch.Wrela");

    println!(
        "Exported {}: {} bytes ({} WBVH1 words = {} KB), nodes={}, prims={} (tri={}, cap={}, brick={}), insts={}, sha256={}",
        out_path.display(),
        patch.wrela_source.len(),
        patch.audit.total_words,
        patch.audit.total_bytes / 1024,
        patch.audit.node_count,
        patch.audit.prim_count,
        patch.audit.tri_prims,
        patch.audit.capsule_prims,
        patch.audit.brick_prims,
        patch.audit.inst_count,
        patch.audit.sha256,
    );
    println!(
        "Scatter: alders={}, alder_leaf_clusters={}, spruces={}, spruce_plumes={}, boulders={}, cobbles={}, ferns={}, sedges={}, duff={}, roots_moss={} | eff_leaves={}, eff_tris={}, eff_caps={}, eff_bricks={}",
        patch.scatter.hero_alder_trunks,
        patch.scatter.alder_leaf_clusters,
        patch.scatter.hero_spruce_trunks,
        patch.scatter.spruce_needle_plumes,
        patch.scatter.granite_boulders,
        patch.scatter.river_cobbles,
        patch.scatter.sword_ferns,
        patch.scatter.riparian_sedges,
        patch.scatter.duff_wrack_clusters,
        patch.scatter.exposed_root_moss,
        patch.scatter.effective_leaves,
        patch.scatter.effective_triangles,
        patch.scatter.effective_capsules,
        patch.scatter.effective_bricks,
    );

    // Diagnostic ray-trace audit from all 3 Northlight hero cameras (`#372`).
    for &(name, cam) in &[
        ("desk", [0, 305, -140]),
        ("terrace", [449, 395, 1460]),
        ("waterline", [449, 145, 3109]),
    ] {
        let mut hits = 0usize;
        let mut mat_counts = [0usize; 12];
        for gy in -16..=16 {
            for gx in -24..=24 {
                let d = normalize_q12_int(gx * 110, gy * 90 - 420, 4096);
                let h = wbvh1_trace(&patch.bvh_words, cam[0], cam[1], cam[2], d[0], d[1], d[2], 7680);
                if h[0] >= 0 {
                    hits += 1;
                    let mat_id = (h[3] & 0x3FFF) as usize;
                    if mat_id < mat_counts.len() {
                        mat_counts[mat_id] += 1;
                    }
                }
            }
        }
        println!(
            "Camera {name:<9} {:?}: hits={hits}/1617 | mat_hits={mat_counts:?}",
            cam
        );
    }
}
