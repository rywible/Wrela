//! Phase 42 / AC3: 3-Layer Pure-Integer Emergent Photorealism Northlight `1920x1080`
//! Vertical Slice — `0-LSB` Metal/Vulkan == Wasmtime Parity & Causal Ablation Suite.
//!
//! Exercises the real checked `cartridges/bench_v2/northlight_pt_slice.Wrela` unifying:
//! - Layer 1 (< 30 m): `MicroRiverbankPatch` (`bank 0`, 6 real Poly Haven CC0 3D scans,
//!   61,300 eff tris, 12,576 eff alder/spruce leaves/needles, 103 submerged cobbles)
//!   + `MicroStudyTerrace` (`bank 1`, beveled patio slabs, smoked oak desk planks,
//!   turned antique brass lamp/plinth/folio/pen, 4 scanned mossy terrace boulders)
//!   + `PbrMeasuredAtlas` (4 real Poly Haven 1K CC0 PBR maps) + committed `Valley` bed;
//!   > 30 m far-field uses certified `OpticalMera` (`HoloAlder`/`HoloSpruce`) + sky.
//! - Layer 2: 2-bounce Owen-scrambled 2D Sobol spectral path tracing + soft solar-disc NEE
//!   + warm tungsten lamp NEE + `DeltaFluxGI` + 24-stop Q12 diffuse / `RGB9E4` sharp specular
//!   + 4-pass edge-stopping a-trous wavelet denoiser (`stride 1,2,4,8`) + 16.5-stop AgX.
//! - Layer 3: Emergent water & surface optics (multi-directional `(flow, wind)` wave field,
//!   Snell refraction to submerged 3D `stone_01` cobbles, Cauchy wave-curvature Jacobian
//!   caustics gated by overhead BVH shadows, Beer-Lambert `exp(-sigma*d)`, true BVH
//!   reflections, and Lekner-Dorf wet porous thin-film darkening).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use wrela_cli::inspect::run_multipass_wasm_ext;
use wrela_gpu::{validate_wgsl_zero_float, GpuContext, MultiPassScanout};
use wrela_host::{fnv1a_64, WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleReply, OracleWorker},
    world::World,
};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn oracle_path() -> PathBuf {
    root().join("spec/.lake/build/bin/wrela-oracle")
}

/// Resolve primary repo `.wrela-assets` directory cleanly when running inside a git worktree
/// (reads `.git` `gitdir:` pointer -> walks up to `.git/worktrees/<name>` -> common repo root).
fn primary_repo_assets_dir() -> Option<PathBuf> {
    let dot_git = root().join(".git");
    if dot_git.is_file() {
        let text = fs::read_to_string(&dot_git).ok()?;
        let gitdir_str = text.trim().strip_prefix("gitdir:")?.trim();
        let gitdir = PathBuf::from(gitdir_str);
        // <primary_repo>/.git/worktrees/<name> -> parent().parent().parent() == <primary_repo>
        let repo_root = gitdir.parent()?.parent()?.parent()?;
        return Some(repo_root.join(".wrela-assets"));
    }
    None
}

/// Discover optional external read-only binary assets (`northlight_v10.{wbvh2,wpbr1}` preferred,
/// falling back gracefully to `v9 -> v8b -> v8 -> v7`) outside git.
/// Checks `WRELA_NORTHLIGHT_ASSETS_DIR`, worktree `.wrela-assets/`, and primary repo `.wrela-assets/`.
fn load_ext_assets() -> Option<(&'static str, Vec<u8>, Vec<u8>)> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("WRELA_NORTHLIGHT_ASSETS_DIR") {
        candidates.push(PathBuf::from(dir));
    }
    candidates.push(root().join(".wrela-assets"));
    if let Some(primary) = primary_repo_assets_dir() {
        candidates.push(primary);
    }
    for (tag, bvh_name, tex_name) in [
        ("v11-WBVH2+WPBR1", "northlight_v11.wbvh2", "northlight_v11.wpbr1"),
        ("v10-WBVH2+WPBR1", "northlight_v10.wbvh2", "northlight_v10.wpbr1"),
        ("v9-WBVH2+WPBR1", "northlight_v9.wbvh2", "northlight_v8.wpbr1"),
        ("v8b-WBVH2+WPBR1", "northlight_v8b.wbvh2", "northlight_v8.wpbr1"),
        ("v8-WBVH2+WPBR1", "northlight_v8.wbvh2", "northlight_v8.wpbr1"),
        ("v7-WBVH2+WPBR1", "northlight_v7.wbvh2", "northlight_v7.wpbr1"),
    ] {
        for dir in &candidates {
            let bvh_p = dir.join(bvh_name);
            let tex_p = dir.join(tex_name);
            if bvh_p.is_file() && tex_p.is_file() {
                let bvh = fs::read(&bvh_p).expect("read northlight external wbvh2");
                let tex = fs::read(&tex_p).expect("read northlight external wpbr1");
                return Some((tag, bvh, tex));
            }
        }
    }
    None
}

fn spawn_worker() -> OracleWorker {
    OracleClient::discover(Some(&oracle_path()))
        .expect("discover wrela-oracle")
        .spawn_worker()
        .expect("spawn wrela-oracle worker")
}

fn assert_physical_gpu_adapter(ctx: &GpuContext, label: &str) {
    let info = &ctx.info;
    let low = info.name.to_ascii_lowercase();
    assert!(
        matches!(info.backend.as_str(), "Metal" | "Vulkan" | "Dx12")
            && matches!(info.device_type.as_str(), "IntegratedGpu" | "DiscreteGpu")
            && !info.name.is_empty()
            && !low.contains("llvmpipe")
            && !low.contains("swiftshader")
            && !low.contains("lavapipe")
            && !low.contains("software"),
        "{label}: expected physical hardware GPU, got backend={} type={} name={}",
        info.backend,
        info.device_type,
        info.name
    );
}

fn request_multipass_linked(
    worker: &mut OracleWorker,
    linked_artifact: &[u8],
    state: &[u8],
    shape: &str,
    w: usize,
    h: usize,
    mode: &str,
    pose_lines: &str,
) -> OracleReply {
    let mut payload = Vec::with_capacity(linked_artifact.len() + state.len());
    payload.extend_from_slice(linked_artifact);
    payload.extend_from_slice(state);
    let opts = format!(
        "snapshot-v1\n{}\n{shape}\n{w}\n{h}\n{mode}{pose_lines}",
        linked_artifact.len()
    );
    let rep = worker
        .request(Operation::Scanout, &payload, &opts)
        .expect("oracle multipass Scanout request");
    assert!(rep.accepted, "{mode} {w}x{h} rejected: {}", rep.metadata);
    rep
}

fn build_mature_northlight_pt_state(worker: &mut OracleWorker) -> (Vec<u8>, WrelaInstance) {
    let path = root().join("cartridges/bench_v2/northlight_pt_slice.Wrela");
    let src = fs::read(&path).expect("read northlight_pt_slice.Wrela");
    let linked = worker.link_file(&path, &src).expect("link northlight_pt_slice");
    assert!(linked.accepted, "link failed: {}", linked.metadata);
    let wasm = worker
        .request(Operation::Inspect, &linked.artifact, "wasm")
        .expect("wasm compile");
    assert!(wasm.accepted, "wasm compile failed: {}", wasm.metadata);
    let initial = World::load_checked(worker, &linked.artifact).expect("load_checked");
    let bytes = initial.state().to_vec();
    let mut vm = WrelaHost::with_layout(initial.manifest.layout().into())
        .expect("host")
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, initial.manifest)
        .expect("instantiate");
    vm.state_mut().copy_from_slice(&bytes);
    // Advance real phase40_watershed to t=5140 (exact 1:1 parity with MicroRiverbankPatch!)
    for _ in 0..5140 {
        vm.step_v2(1_000_000_000).expect("step_v2");
    }
    let epoch: i32 = vm.read_field("Valley__epoch", 0).unwrap();
    assert!(epoch >= 78, "expected mature watershed epoch >= 78, got {epoch}");
    (linked.artifact, vm)
}

fn column_span(vm: &WrelaInstance, name: &str) -> (usize, usize, usize) {
    let v: serde_json::Value =
        serde_json::from_slice(vm.manifest().unwrap().canonical()).unwrap();
    let f_key = format!("field.{name}");
    for c in v["columns"].as_array().unwrap() {
        let cname = c["name"].as_str().unwrap_or("");
        if cname == name || cname == f_key {
            return (
                c["off"].as_u64().unwrap() as usize,
                c["card"].as_u64().unwrap() as usize,
                c["elemBytes"].as_u64().unwrap() as usize,
            );
        }
    }
    panic!("column {name} not found in manifest");
}

fn diff_rgb(a: &[u8], b: &[u8]) -> (usize, u64) {
    assert_eq!(a.len(), b.len());
    let mut changed = 0usize;
    let mut sum_abs = 0u64;
    for (pa, pb) in a.chunks_exact(3).zip(b.chunks_exact(3)) {
        let d = (pa[0].abs_diff(pb[0]) as u64)
            + (pa[1].abs_diff(pb[1]) as u64)
            + (pa[2].abs_diff(pb[2]) as u64);
        if d > 0 {
            changed += 1;
            sum_abs += d;
        }
    }
    (changed, sum_abs)
}

#[test]
fn northlight_pt_slice_1080p_zero_lsb_metal_and_wasm_parity() {
    let mut worker = spawn_worker();
    let (linked, vm) = build_mature_northlight_pt_state(&mut worker);
    let mut state = vm.state().to_vec();
    let ext_assets = load_ext_assets();
    let has_ext = ext_assets.is_some();
    let (off_ext, _, _) = column_span(&vm, "use_ext_assets");
    state[off_ext..off_ext + 4].copy_from_slice(&(if has_ext { 1i32 } else { 0i32 }).to_le_bytes());
    let state_hash_before = fnv1a_64(&state);
    let ext_bvh_ref = ext_assets.as_ref().map(|(_, b, _)| b.as_slice());
    let ext_tex_ref = ext_assets.as_ref().map(|(_, _, t)| t.as_slice());
    let bvh_hash_before = ext_bvh_ref.map(fnv1a_64);
    let tex_hash_before = ext_tex_ref.map(fnv1a_64);
    let mode_tag = ext_assets.as_ref().map(|(tag, _, _)| *tag).unwrap_or("v6-inline-fallback");

    // Exact 1:1 hero poses for direct visual comparison across m9d -> v6 -> v7!
    let hero_poses: [(&str, [i32; 3], [i32; 4]); 3] = [
        ("desk", [0, 305, -140], [126, 0, 0, 1016]),
        ("terrace", [449, 395, 1460], [115, -80, 9, 1014]),
        ("waterline", [449, 145, 3109], [90, -60, 5, 1018]),
    ];

    let (w, h) = (1920usize, 1080usize);
    let init_pose = "\n449\n145\n3109\n90\n-60\n5\n1018";

    let t_wgsl = Instant::now();
    let wgsl_rep = request_multipass_linked(
        &mut worker,
        &linked,
        &state,
        "photoreal",
        w,
        h,
        "multipass-wgsl-view",
        init_pose,
    );
    let wgsl_compile_ms = t_wgsl.elapsed().as_secs_f64() * 1000.0;
    let wgsl_src = std::str::from_utf8(&wgsl_rep.artifact).expect("utf8 wgsl");
    validate_wgsl_zero_float(wgsl_src).expect("WGSL must contain zero floats");
    assert_eq!(wgsl_rep.metadata["multiPass"], true);
    assert_eq!(wgsl_rep.metadata["denoisePasses"], 4);
    assert_eq!(wgsl_rep.metadata["usesExtBvh"], true);
    assert_eq!(wgsl_rep.metadata["usesExtTex"], true);

    let t_wasm = Instant::now();
    let wasm_rep = request_multipass_linked(
        &mut worker,
        &linked,
        &state,
        "photoreal",
        w,
        h,
        "multipass-wasm-view",
        init_pose,
    );
    let wasm_compile_ms = t_wasm.elapsed().as_secs_f64() * 1000.0;

    let ctx = GpuContext::acquire().expect("acquire physical GPU");
    assert_physical_gpu_adapter(&ctx, "northlight_pt_slice_1080p");
    let t_pipe = Instant::now();
    let mut mp = MultiPassScanout::new_with_ext(
        ctx.clone(),
        &wgsl_rep.artifact,
        &wgsl_rep.metadata,
        ext_bvh_ref,
        ext_tex_ref,
    )
    .expect("MultiPassScanout::new_with_ext 1080p");
    mp.set_snapshot(&state).expect("set_snapshot");
    let gpu_setup_ms = t_pipe.elapsed().as_secs_f64() * 1000.0;

    let dump_dir = std::env::var("WRELA_DUMP_PT_DIR").ok().map(PathBuf::from);
    if let Some(ref d) = dump_dir {
        fs::create_dir_all(d).unwrap();
    }

    for (name, eye, rotor) in hero_poses {
        mp.set_eye(eye, rotor).expect("set_eye");
        // Cold + 2 warm renders at 1920x1080
        let t0 = Instant::now();
        mp.render(None).expect("render cold");
        let rgb_gpu = mp.read_rgb().expect("read_rgb");
        let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(rgb_gpu.len(), w * h * 3);

        let mut warm_ms = Vec::new();
        for _ in 0..3 {
            let tw = Instant::now();
            mp.render(None).expect("render warm");
            let rgb_w = mp.read_rgb().expect("read_rgb warm");
            warm_ms.push(tw.elapsed().as_secs_f64() * 1000.0);
            assert_eq!(rgb_w, rgb_gpu, "{name}: warm render must be bit-exact with cold");
        }
        warm_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50_ms = warm_ms[1];

        let magenta = rgb_gpu
            .chunks_exact(3)
            .filter(|p| p[0] == 255 && p[1] == 0 && p[2] == 64)
            .count();
        assert_eq!(magenta, 0, "{name}: found {magenta} magenta error pixels!");

        let gpu_hash = fnv1a_64(&rgb_gpu);
        let t_wexec = Instant::now();
        let (rgb_wasm, _wrep) = run_multipass_wasm_ext(
            &wasm_rep,
            &state,
            ext_bvh_ref,
            ext_tex_ref,
            Some((eye, rotor)),
        )
        .expect("run_multipass_wasm_ext");
        let wasm_exec_s = t_wexec.elapsed().as_secs_f64();
        let (diff_px, diff_sum) = diff_rgb(&rgb_gpu, &rgb_wasm);
        assert_eq!(
            diff_px, 0,
            "{name}: 1920x1080 Metal vs Wasmtime disagreement: {diff_px} px (sum_abs={diff_sum})"
        );

        println!(
            "[NorthlightPT {mode_tag} 1920x1080 {name}] adapter={} ({}) hash=0x{gpu_hash:016x} deltaLsb=0 magenta=0 | wgsl={wgsl_compile_ms:.1}ms wasm={wasm_compile_ms:.1}ms setup={gpu_setup_ms:.1}ms gpuCold={cold_ms:.2}ms gpuWarmP50={p50_ms:.2}ms wasmExec={wasm_exec_s:.2}s",
            ctx.info.name,
            ctx.info.backend
        );

        if let Some(ref d) = dump_dir {
            fs::write(d.join(format!("pt1080_{name}.rgb")), &rgb_gpu).unwrap();
        }
    }

    assert_eq!(
        fnv1a_64(&state),
        state_hash_before,
        "read-only observation must never mutate world state"
    );
    assert_eq!(ext_bvh_ref.map(fnv1a_64), bvh_hash_before, "ext_bvh must remain read-only");
    assert_eq!(ext_tex_ref.map(fnv1a_64), tex_hash_before, "ext_tex must remain read-only");
}

#[test]
fn northlight_pt_slice_causal_controls_and_ablation() {
    let mut worker = spawn_worker();
    let (linked, vm) = build_mature_northlight_pt_state(&mut worker);
    let mut base_state = vm.state().to_vec();
    let ext_assets = load_ext_assets();
    let has_ext = ext_assets.is_some();
    let (off_ext, _, _) = column_span(&vm, "use_ext_assets");
    base_state[off_ext..off_ext + 4]
        .copy_from_slice(&(if has_ext { 1i32 } else { 0i32 }).to_le_bytes());

    let (w, h) = (192usize, 108usize);
    let init_pose = "\n449\n145\n3109\n90\n-60\n5\n1018";
    let wgsl_rep = request_multipass_linked(
        &mut worker,
        &linked,
        &base_state,
        "photoreal",
        w,
        h,
        "multipass-wgsl-view",
        init_pose,
    );
    let mut wasm_rep = request_multipass_linked(
        &mut worker,
        &linked,
        &base_state,
        "photoreal",
        w,
        h,
        "multipass-wasm-view",
        init_pose,
    );
    let ctx = GpuContext::acquire().expect("acquire physical GPU");
    assert_physical_gpu_adapter(&ctx, "northlight_pt_slice_controls");

    let mut render_both = |st: &[u8],
                           bvh: Option<&[u8]>,
                           tex: Option<&[u8]>,
                           eye: [i32; 3],
                           rotor: [i32; 4],
                           label: &str|
     -> Vec<u8> {
        let mut mp = MultiPassScanout::new_with_ext(
            ctx.clone(),
            &wgsl_rep.artifact,
            &wgsl_rep.metadata,
            bvh,
            tex,
        )
        .expect("MultiPassScanout::new_with_ext");
        mp.set_snapshot(st).expect("set_snapshot");
        mp.set_eye(eye, rotor).expect("set_eye");
        mp.render(None).expect("render");
        let gpu = mp.read_rgb().expect("read_rgb");
        wasm_rep.metadata["filmStateHash"] = serde_json::json!(fnv1a_64(st));
        let (wasm, _) = run_multipass_wasm_ext(&wasm_rep, st, bvh, tex, Some((eye, rotor)))
            .expect("wasm_ext");
        assert_eq!(gpu, wasm, "{label}: Metal vs Wasmtime 0-LSB mismatch");
        gpu
    };

    let wl_eye = [449, 145, 3109];
    let wl_rot = [90, -60, 5, 1018];
    let desk_eye = [0, 305, -140];
    let desk_rot = [126, 0, 0, 1016];

    let base_bvh = ext_assets.as_ref().map(|(_, b, _)| b.as_slice());
    let base_tex = ext_assets.as_ref().map(|(_, _, t)| t.as_slice());

    let wl_base = render_both(&base_state, base_bvh, base_tex, wl_eye, wl_rot, "waterline_base");
    let desk_base = render_both(&base_state, base_bvh, base_tex, desk_eye, desk_rot, "desk_base");

    if let Some((_, ref wbvh2, ref wpbr1)) = ext_assets {
        // 1. Layer 1 Causal Control: Corrupt WBVH2 magic -> fail-closed & massive valley forest ablation!
        let mut bad_bvh = wbvh2.clone();
        bad_bvh[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        let wl_no_bvh = render_both(
            &base_state,
            Some(&bad_bvh),
            Some(wpbr1),
            wl_eye,
            wl_rot,
            "waterline_no_wbvh2",
        );
        let (valley_px, valley_sum) = diff_rgb(&wl_base, &wl_no_bvh);
        println!(
            "[Control 1: WBVH2 Valley bank0 ablation] changed_px={valley_px}/{} sum_abs={valley_sum}",
            w * h
        );
        assert!(valley_px >= 2000, "WBVH2 dense valley forest must visibly drive waterline!");

        // 2. Layer 1 Causal Control: Disable bank1_root (-1) in WBVH2 header -> removes Study props cleanly!
        let mut no_study_bvh = wbvh2.clone();
        no_study_bvh[44..48].copy_from_slice(&(-1i32).to_le_bytes());
        let desk_no_study = render_both(
            &base_state,
            Some(&no_study_bvh),
            Some(wpbr1),
            desk_eye,
            desk_rot,
            "desk_no_wbvh2_bank1",
        );
        let (study_px, study_sum) = diff_rgb(&desk_base, &desk_no_study);
        println!(
            "[Control 2: WBVH2 Study bank1 ablation] changed_px={study_px}/{} sum_abs={study_sum}",
            w * h
        );
        assert!(study_px >= 2000, "WBVH2 Study bank1 must visibly drive study desk, globe & lamp!");

        // 3. WPBR1 512x512 Causal Control: Corrupt WPBR1 magic -> fail-closed & large surface albedo/normal change!
        let mut bad_tex = wpbr1.clone();
        bad_tex[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        let desk_no_tex = render_both(
            &base_state,
            Some(wbvh2),
            Some(&bad_tex),
            desk_eye,
            desk_rot,
            "desk_no_wpbr1",
        );
        let (tex_px, tex_sum) = diff_rgb(&desk_base, &desk_no_tex);
        println!(
            "[Control 3: WPBR1 512x512 PBR ablation] changed_px={tex_px}/{} sum_abs={tex_sum}",
            w * h
        );
        assert!(tex_px >= 2000, "WPBR1 512x512 PBR atlas must visibly drive study & valley shading!");
    } else {
        // Inline WBVH1 fallback controls (when optional .wrela-assets/ is absent)
        let mut st_no_micro = base_state.clone();
        let (off_m, _, _) = column_span(&vm, "Micro__bvh_words");
        st_no_micro[off_m..off_m + 4].copy_from_slice(&(0xDEAD_BEEFu32 as i32).to_le_bytes());
        let wl_no_micro = render_both(&st_no_micro, None, None, wl_eye, wl_rot, "waterline_no_micro_bvh");
        let (micro_px, micro_sum) = diff_rgb(&wl_base, &wl_no_micro);
        println!("[Control 1: MicroRiverbankPatch WBVH1 ablation] changed_px={micro_px}/{} sum_abs={micro_sum}", w * h);
        assert!(micro_px >= 800, "MicroRiverbankPatch WBVH1 must visibly drive waterline (< 30 m)!");

        let mut st_no_study = base_state.clone();
        let (off_s, _, _) = column_span(&vm, "Study__bvh_words");
        st_no_study[off_s..off_s + 4].copy_from_slice(&(0xDEAD_BEEFu32 as i32).to_le_bytes());
        let desk_no_study = render_both(&st_no_study, None, None, desk_eye, desk_rot, "desk_no_study_bvh");
        let (study_px, study_sum) = diff_rgb(&desk_base, &desk_no_study);
        println!("[Control 2: MicroStudyTerrace WBVH1 ablation] changed_px={study_px}/{} sum_abs={study_sum}", w * h);
        assert!(study_px >= 1200, "MicroStudyTerrace WBVH1 must visibly drive study desk & lamp!");
    }

    // 4. Layer 2 Causal Control: Warm study lamp power 256 -> 0 visibly changes desk illumination!
    let mut st_lamp_off = base_state.clone();
    let (off_l, _, _) = column_span(&vm, "lamp_power");
    st_lamp_off[off_l..off_l + 4].copy_from_slice(&0i32.to_le_bytes());
    let desk_lamp_off = render_both(&st_lamp_off, base_bvh, base_tex, desk_eye, desk_rot, "desk_lamp_off");
    let (lamp_px, lamp_sum) = diff_rgb(&desk_base, &desk_lamp_off);
    println!("[Control 4: Warm study lamp NEE 256->0] changed_px={lamp_px}/{} sum_abs={lamp_sum}", w * h);
    assert!(lamp_px >= 1200, "toggling study lamp must visibly alter desk illumination!");

    // 5. Layer 3 Causal Control: Zero flow_speed & wind (stagnant glassy pond vs active ripples/caustics)!
    let mut st_calm = base_state.clone();
    for col_name in ["Valley__flow_speed", "Valley__wind_x", "Valley__wind_z"] {
        let (off, card, eb) = column_span(&vm, col_name);
        st_calm[off..off + card * eb].fill(0);
    }
    let wl_calm = render_both(&st_calm, base_bvh, base_tex, wl_eye, wl_rot, "waterline_stagnant_calm");
    let (water_px, water_sum) = diff_rgb(&wl_base, &wl_calm);
    println!("[Control 5: Layer 3 water (flow,wind)->0 calm mirror] changed_px={water_px}/{} sum_abs={water_sum}", w * h);
    assert!(water_px >= 800, "zeroing watershed flow & wind must visibly alter emergent water optics!");
}
