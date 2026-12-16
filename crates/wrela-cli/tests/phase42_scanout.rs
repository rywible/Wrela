//! Focused DeltaFlux controls. Only the two compiled Wrela trajectories
//! compute transport. The test reads each committed packet and subtotal.
use std::path::Path;
use wrela_host::{WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

const LAB: &str = include_str!("../../../cartridges/bench_v2/phase42_flux.Wrela");
const DRIVE: [(i32, i32); 20] = [
    (4, 4),
    (5, 4),
    (0, 4),
    (1023, 4),
    (1023, 4),
    (1023, 4),
    (1023, 0),
    (1023, 1),
    (1023, 2),
    (1023, 3),
    (0, 3),
    (0, 4),
    (0, 4),
    (0, 4),
    (0, 4),
    (0, 4),
    (0, 4),
    (0, 4),
    (0, 4),
    (0, 4),
];

fn assert_physical_gpu_adapter(adapter: &serde_json::Value, ctx: &str) {
    let backend = adapter["backend"].as_str().unwrap_or("");
    let device_type = adapter["deviceType"].as_str().unwrap_or("");
    let name = adapter["name"].as_str().unwrap_or("");
    let low = name.to_ascii_lowercase();
    assert!(
        matches!(backend, "Metal" | "Vulkan" | "Dx12")
            && matches!(device_type, "IntegratedGpu" | "DiscreteGpu")
            && !name.is_empty()
            && !low.contains("llvmpipe")
            && !low.contains("swiftshader")
            && !low.contains("lavapipe")
            && !low.contains("software"),
        "{ctx}: expected physical hardware GPU adapter, got {adapter}"
    );
}

fn lab(worker: &mut OracleWorker, code: &str) -> WrelaInstance {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cartridges/bench_v2/phase42_flux.Wrela");
    let program = worker.link_file(&path, code.as_bytes()).unwrap();
    assert!(program.accepted, "{}", program.metadata);
    let wasm = worker
        .request(Operation::Inspect, &program.artifact, "wasm")
        .unwrap();
    assert!(wasm.accepted, "{}", wasm.metadata);
    let initial = World::load_checked(worker, &program.artifact).unwrap();
    let bytes = initial.state().to_vec();
    let mut vm = WrelaHost::with_layout(initial.manifest.layout().into())
        .unwrap()
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, initial.manifest)
        .unwrap();
    vm.state_mut().copy_from_slice(&bytes);
    vm
}

fn replay(mut vm: WrelaInstance) -> Option<(usize, usize, i32, i32)> {
    let mut peak = 0;
    let mut losses = 0;
    let mut gates = Vec::new();
    for (i, (lamp, shutter)) in DRIVE.into_iter().enumerate() {
        assert!(vm
            .push_channel("drive", &(lamp | (shutter << 10)).to_le_bytes())
            .unwrap());
        vm.step_v2(100_000_000).unwrap();
        let word = |key, n| vm.read_field::<i32>(key, n).unwrap();
        let mut row = Vec::new();
        for j in 0..64 {
            let a = word("lab_light", j);
            let b = word("complete", j);
            if a != b {
                return Some((i + 1, j, a, b));
            }
            let p = word("lab_packet", j);
            assert_eq!(p, word("full_packet", j));
            assert_eq!(word("gate", j), shutter);
            let changed = word("lab_change", j);
            losses += usize::from(changed < 0);
            assert!(a >= 0 && p >= 0 && a >> 30 == 0 && p >> 30 == 0);
            for shift in [0, 10, 20] {
                let component = (p >> shift) & 1023;
                assert!(component <= 159 && ((a >> shift) & 1023) <= 954);
                peak = peak.max(component);
            }
            row.push(a);
        }
        if i == 0 {
            assert!(row.iter().all(|v| *v == 0));
        }
        if i == 1 {
            assert_eq!(word("lab_packet", 0) & 1023, 1);
        }
        if (6..10).contains(&i) {
            gates.push(row);
        }
    }
    assert_eq!(peak, 159, "saturation must be live");
    assert!(
        losses > 0,
        "disappearing emission must retract old deposits"
    );
    for (i, frame) in gates.iter().enumerate() {
        assert!(
            !gates[..i].contains(frame),
            "moving shutter changed nothing"
        );
    }
    None
}

#[test]
fn moving_occluder_rounding_clipping_and_darkness() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut w = OracleClient::discover(Some(&root.join("spec/.lake/build/bin/wrela-oracle")))
        .unwrap()
        .spawn_worker()
        .unwrap();
    assert_eq!(replay(lab(&mut w, LAB)), None);
    // Each mutation is confined to the incremental path. An error,
    // timeout or mismatch at a different step does not count.
    for (name, alternative, at) in [
        (
            "round first",
            "Flux__face(amount - prev level[cell],255)+(((emitted>>10)-(lab_packet[cell]>>10))<<10)",
            2,
        ),
        (
            "clip early",
            "(if (emitted&1023)==159 { emitted-1 } else { emitted })-lab_packet[cell]",
            5,
        ),
        (
            "ignore shutter",
            "if amount==0 && (prev gate[cell])!=shutter { 0 } else { emitted-lab_packet[cell] }",
            7,
        ),
    ] {
        let mutant = LAB.replace("emitted-lab_packet[cell]", alternative);
        assert_ne!(LAB, mutant);
        let (step, site, a, b) = replay(lab(&mut w, &mutant)).expect("undetected change");
        assert_eq!(step, at, "{name} at {site} reports {a} vs {b}");
        if step == 2 {
            assert_eq!((a & 1023, b & 1023), (0, 3));
        }
    }
}

const MULTICLOCK: &str = include_str!("../../../cartridges/bench_v2/phase42_multiclock_flux.Wrela");

fn load_multiclock(worker: &mut OracleWorker, code: &str) -> WrelaInstance {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/bench_v2/phase42_multiclock_flux.Wrela");
    let program = worker.link_file(&path, code.as_bytes()).unwrap();
    assert!(program.accepted, "{}", program.metadata);
    let wasm = worker
        .request(Operation::Inspect, &program.artifact, "wasm")
        .unwrap();
    assert!(wasm.accepted, "{}", wasm.metadata);
    let initial = World::load_checked(worker, &program.artifact).unwrap();
    let bytes = initial.state().to_vec();
    let mut vm = WrelaHost::with_layout(initial.manifest.layout().into())
        .unwrap()
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, initial.manifest)
        .unwrap();
    vm.state_mut().copy_from_slice(&bytes);
    vm
}

fn run_multiclock(mut vm: WrelaInstance) -> Option<(usize, &'static str, usize, i32, i32)> {
    // Drive sky (bits 14..22), sliding door opening (bits 10..12), and desk lamp (bits 0..9)
    // across 36 ticks so @slow (16x), @med (4x), and @fast (1x) all transition and retract.
    let mut saw_grove = false;
    let mut saw_hall_change = false;
    let mut saw_study_retract = false;
    let mut prev_hall_sum = 0i64;
    for t in 0..36usize {
        let sky: i32 = if t < 16 { 384 } else if t < 28 { 128 } else { 0 };
        let door: i32 = match t {
            0..=7 => 0,
            8..=15 => 3,
            16..=23 => 4,
            _ => 1,
        };
        let lamp: i32 = if (4..12).contains(&t) || (20..26).contains(&t) {
            720
        } else {
            0
        };
        let word = (lamp & 1023) | ((door & 7) << 10) | ((sky & 511) << 14);
        assert!(vm.push_channel("drive", &word.to_le_bytes()).unwrap());
        vm.step_v2(100_000_000).unwrap();

        let mut hall_sum = 0i64;
        for (tier, inc, full, pkt, full_pkt, chg) in [
            ("grove", "grove_light", "complete_grove", "grove_packet", "full_grove_pkt", "grove_change"),
            ("hall", "hall_light", "complete_hall", "hall_packet", "full_hall_pkt", "hall_change"),
            ("study", "study_light", "complete_study", "study_packet", "full_study_pkt", "study_change"),
        ] {
            for j in 0..64 {
                let a: i32 = vm.read_field(inc, j).unwrap();
                let b: i32 = vm.read_field(full, j).unwrap();
                if a != b {
                    return Some((t + 1, tier, j, a, b));
                }
                let p: i32 = vm.read_field(pkt, j).unwrap();
                let q: i32 = vm.read_field(full_pkt, j).unwrap();
                assert_eq!(p, q, "{tier} packet mismatch at tick {} cell {j}", t + 1);
                if tier == "grove" && a != 0 {
                    saw_grove = true;
                }
                if tier == "hall" {
                    hall_sum += i64::from(a & 1023);
                }
                if tier == "study" && vm.read_field::<i32>(chg, j).unwrap() < 0 {
                    saw_study_retract = true;
                }
            }
        }
        if t > 0 && hall_sum != prev_hall_sum {
            saw_hall_change = true;
        }
        prev_hall_sum = hall_sum;
    }
    assert!(saw_grove, "slow grove chart stayed dark");
    assert!(saw_hall_change, "dynamic door shutter did not change med hall irradiance");
    assert!(saw_study_retract, "switching lamp off did not retract fast study deltas");
    None
}

#[test]
fn multiclock_deltaflux_dynamic_occluder_matches_full_recomputation() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut w = OracleClient::discover(Some(&root.join("spec/.lake/build/bin/wrela-oracle")))
        .unwrap()
        .spawn_worker()
        .unwrap();

    // Positive control: 3-level multi-clock DeltaFlux matches complete recomputation at all 36 ticks.
    assert_eq!(run_multiclock(load_multiclock(&mut w, MULTICLOCK)), None);

    // Hardware parity on Metal + Wasmtime + ParIR + TypedDecl over 18 ticks.
    let path = root.join("cartridges/bench_v2/phase42_multiclock_flux.Wrela");
    let oracle = root.join("spec/.lake/build/bin/wrela-oracle");
    let hw = std::process::Command::new(env!("CARGO_BIN_EXE_wrela"))
        .args([
            "run",
            path.to_str().unwrap(),
            "--oracle",
            oracle.to_str().unwrap(),
            "--verify",
            "hardware",
            "--ticks",
            "18",
        ])
        .output()
        .unwrap();
    assert!(
        hw.status.success(),
        "multiclock hardware run failed: {}",
        String::from_utf8_lossy(&hw.stderr)
    );
    let meta: serde_json::Value = serde_json::from_slice(&hw.stdout).unwrap();
    assert_eq!(meta["ok"], true, "{meta}");
    assert_eq!(meta["hardwareExecuted"], true, "{meta}");
    assert_physical_gpu_adapter(&meta["adapter"], "multiclock hardware");
    assert_eq!(meta["lawViolation"], false, "{meta}");
    assert_eq!(meta["referenceKernels"], serde_json::json!([]));
    assert_eq!(meta["laws"]["grove_identical"], true);
    assert_eq!(meta["laws"]["hall_identical"], true);
    assert_eq!(meta["laws"]["study_identical"], true);

    // Negative controls confined to the incremental DeltaFlux path:
    // 1. Stale door shutter on @med clock (ignores dynamic occluder change at t=8 -> tick 9).
    let stale_shutter = MULTICLOCK.replace(
        "store hall_change[cell] = emitted - hall_packet[cell];",
        "store hall_change[cell] = if door_open >= 3 { 0 } else { emitted - hall_packet[cell] };",
    );
    let (step, tier, _, _, _) =
        run_multiclock(load_multiclock(&mut w, &stale_shutter)).expect("stale shutter escaped");
    assert_eq!(tier, "hall");
    assert_eq!(
        step, 13,
        "door opens at t=8 -> held @med arrival at tick 13 must catch stale shutter"
    );

    // 2. Dropped retraction when desk lamp turns off on @fast clock.
    let no_retract = MULTICLOCK.replace(
        "store study_change[cell] = emitted - study_packet[cell];",
        "store study_change[cell] = if emitted < study_packet[cell] { 0 } else { emitted - study_packet[cell] };",
    );
    let (step, tier, _, _, _) =
        run_multiclock(load_multiclock(&mut w, &no_retract)).expect("dropped retraction escaped");
    assert_eq!(tier, "study");
    assert_eq!(step, 13, "lamp turns off at t=12 -> tick 13 must catch dropped retraction");

    // 3. Masking signed difference before accumulation corrupts multi-band negative deltas.
    let masked_delta = MULTICLOCK.replace(
        "store study_change[cell] = emitted - study_packet[cell];",
        "store study_change[cell] = (emitted - study_packet[cell]) & 1023;",
    );
    let (step, tier, _, _, _) =
        run_multiclock(load_multiclock(&mut w, &masked_delta)).expect("masked delta escaped");
    assert_eq!(tier, "study");
    assert!(step <= 6, "masked delta detected too late at {step}");
}

#[test]
fn optical_surface_split_page_cache_and_excursion_fallback() {
    // §5.1 finite fork: verify exact surface-split relighting under moving light,
    // stale-direction rejection, and twig excursion (66..=74 vs 82) forcing fallback.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let branch_path = root.join("cartridges/bench_v2/optical_branch.Wrela");
    let branch_src = std::fs::read_to_string(&branch_path).unwrap();
    let std_branch = std::fs::read_to_string(root.join("cartridges/std/branch.Wrela")).unwrap();

    let mut w = OracleClient::discover(Some(&root.join("spec/.lake/build/bin/wrela-oracle")))
        .unwrap()
        .spawn_worker()
        .unwrap();

    let load_branch = |w: &mut OracleWorker, twig_x: i32| -> WrelaInstance {
        let mod_branch = std_branch.replace("(x-66)*2", &format!("(x-{twig_x})*2"));
        let files = serde_json::json!({ "std/branch.Wrela": mod_branch });
        let linked = w
            .request(Operation::Link, branch_src.as_bytes(), &files.to_string())
            .unwrap();
        assert!(linked.accepted, "{}", linked.metadata);
        let wasm = w
            .request(Operation::Inspect, &linked.artifact, "wasm")
            .unwrap();
        assert!(wasm.accepted, "{}", wasm.metadata);
        let initial = World::load_checked(w, &linked.artifact).unwrap();
        let bytes = initial.state().to_vec();
        let mut vm = WrelaHost::with_layout(initial.manifest.layout().into())
            .unwrap()
            .instantiate_cartridge(&wasm.artifact, &wasm.metadata, initial.manifest)
            .unwrap();
        vm.state_mut().copy_from_slice(&bytes);
        vm
    };

    let sample = |vm: &mut WrelaInstance, u: i32, v: i32, a: i32, b: i32, lx: i32, ly: i32| -> [i32; 8] {
        let key = (u & 31)
            | ((v & 31) << 5)
            | ((a & 31) << 10)
            | ((b & 31) << 15)
            | ((lx & 31) << 20)
            | ((ly & 31) << 25);
        assert!(vm.push_channel("query", &key.to_le_bytes()).unwrap());
        vm.step_v2(100_000_000).unwrap();
        std::array::from_fn(|k| vm.read_field::<i32>(&format!("component{k}"), 0).unwrap())
    };

    let mut vm66 = load_branch(&mut w, 66);
    let mut vm74 = load_branch(&mut w, 74);
    let mut vm82 = load_branch(&mut w, 82);

    // 1. View-direction invariance check vs stale-direction counterexample:
    //    For fixed view (15, 15), changing light (27, 22) -> (6, 8) preserves exact geometry
    //    (opacity/depth/wood/leaf) while changing lit RGB.
    //    Changing view (15, 15) -> (18, 15) alters hit geometry -> stale page reuse is invalid!
    let mut hit_rays = 0usize;
    let mut light_changed = 0usize;
    let mut stale_dir_mismatches = 0usize;
    let mut excursion_fallbacks = 0usize;

    for v in (8..24).step_by(2) {
        for u in (8..24).step_by(2) {
            let r_light1 = sample(&mut vm66, u, v, 15, 15, 27, 22);
            let r_light2 = sample(&mut vm66, u, v, 15, 15, 6, 8);
            assert_eq!(r_light1[7], 0, "traversal exhausted");
            assert_eq!(r_light2[7], 0, "traversal exhausted");
            // Same view, different light: geometry channels [3..7] MUST match identically.
            assert_eq!(r_light1[3..7], r_light2[3..7]);
            if r_light1[3] == 255 {
                hit_rays += 1;
                if r_light1[0..3] != r_light2[0..3] {
                    light_changed += 1;
                }
            }
            // Deliberate stale-direction counterexample: view (18, 15) vs cached (15, 15).
            let r_other_dir = sample(&mut vm66, u, v, 18, 15, 27, 22);
            if r_other_dir[3..7] != r_light1[3..7] {
                stale_dir_mismatches += 1;
            }
            // Dynamic twig envelope [66..=74] vs excursion to 82:
            let r74 = sample(&mut vm74, u, v, 15, 15, 27, 22);
            let r82 = sample(&mut vm82, u, v, 15, 15, 27, 22);
            if r82[3..7] != r74[3..7] || r82[0..3] != r74[0..3] {
                excursion_fallbacks += 1;
            }
        }
    }
    assert!(hit_rays >= 10, "too few branch hits sampled: {hit_rays}");
    assert!(light_changed > 0, "dynamic relighting had no RGB effect");
    assert!(
        stale_dir_mismatches > 0,
        "stale-direction counterexample failed to diverge in geometry"
    );
    assert!(
        excursion_fallbacks > 0,
        "twig excursion from 74 to 82 failed to trigger geometry divergence / exact fallback"
    );
}

#[test]
fn holo_forest_dual_space_scanout_audio_and_invariance_on_wasm_and_metal() {
    use std::fs;
    use std::process::Command;

    const HOLO_FOREST: &str = include_str!("../../../cartridges/bench_v2/phase42_holo_forest.Wrela");

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join("cartridges/bench_v2/phase42_holo_forest.Wrela");
    let oracle = root.join("spec/.lake/build/bin/wrela-oracle");
    let cli = env!("CARGO_BIN_EXE_wrela");

    let mut w = OracleClient::discover(Some(&oracle))
        .unwrap()
        .spawn_worker()
        .unwrap();

    let load_forest = |worker: &mut OracleWorker, src: &str| -> WrelaInstance {
        let prog = worker.link_file(&path, src.as_bytes()).unwrap();
        assert!(prog.accepted, "{}", prog.metadata);
        let wasm = worker
            .request(Operation::Inspect, &prog.artifact, "wasm")
            .unwrap();
        assert!(wasm.accepted, "{}", wasm.metadata);
        let init = World::load_checked(worker, &prog.artifact).unwrap();
        let bytes = init.state().to_vec();
        let mut vm = WrelaHost::with_layout(init.manifest.layout().into())
            .unwrap()
            .instantiate_cartridge(&wasm.artifact, &wasm.metadata, init.manifest)
            .unwrap();
        vm.state_mut().copy_from_slice(&bytes);
        vm
    };

    // 1. 6-path hardware + WGSL SRAM tiled parity (sharedBytes <= 16,384 B).
    let hw = Command::new(cli)
        .args([
            "run",
            path.to_str().unwrap(),
            "--oracle",
            oracle.to_str().unwrap(),
            "--verify",
            "tiled",
            "--ticks",
            "6",
        ])
        .output()
        .unwrap();
    assert!(
        hw.status.success(),
        "phase42_holo_forest tiled failed: {}",
        String::from_utf8_lossy(&hw.stderr)
    );
    let hw_json: serde_json::Value = serde_json::from_slice(&hw.stdout).unwrap();
    assert_eq!(hw_json["ok"], true);
    assert_eq!(hw_json["hardwareExecuted"], true);
    assert_eq!(hw_json["verified"].as_array().unwrap().len(), 6);
    assert!(
        hw_json["sram"]["sharedBytes"].as_u64().unwrap() <= 16_384,
        "SRAM budget exceeded 16,384 B: {}",
        hw_json["sram"]
    );

    // 2. Conservative 8x8 coarse collapse, OpticalTT <= 2 LSB vs dynamic occluder exact
    //    fallback (occ=64 certified vs occ=180 forced exact fallback), dirty-tile invalidation,
    //    and read-only camera invariance of physical world state & stereo modal audio!
    let mut vm_cam_a = load_forest(&mut w, HOLO_FOREST);
    let mut vm_cam_b = load_forest(&mut w, HOLO_FOREST);

    let step_drive = |vm: &mut WrelaInstance, occ: i32, sun: i32, torch: i32, cam: i32| {
        let word = (occ & 255) | ((sun & 255) << 8) | ((torch & 255) << 16) | ((cam & 255) << 24);
        assert!(vm.push_channel("drive", &word.to_le_bytes()).unwrap());
        vm.step_v2(100_000_000).unwrap();
    };

    // Tick 1: occ=64 (inside certified envelope), sun=96, torch=48; cam_a=0x11 vs cam_b=0x77.
    step_drive(&mut vm_cam_a, 64, 96, 48, 0x11);
    step_drive(&mut vm_cam_b, 64, 96, 48, 0x77);

    let mut cert_hits = 0usize;
    let mut nonzero_audio = false;
    let mut cert_rgb_base = Vec::new();
    for i in 0..16 {
        // Real 4-corner SDF coarse beam collapse:
        //   0..6: flat ground hits -> collapse=1, miss=0
        //   6..11: stone cairn silhouette edge -> collapse=0
        //   11..16: open sky misses (d < 0) -> collapse=0, miss=1
        let collapsed: i32 = vm_cam_a.read_field("coarse_collapsed", i).unwrap();
        let miss: i32 = vm_cam_a.read_field("coarse_miss", i).unwrap();
        assert_eq!(collapsed, if i < 6 { 1 } else { 0 }, "coarse beam guard failed site {i}");
        if i < 6 {
            assert_eq!(miss, 0, "flat ground site {i} should not miss");
        }
        if i >= 11 {
            assert_eq!(miss, 1, "sky site {i} should register d < 0 miss");
        }

        // Genuine 3-core OpticalTT RGB matches exact SDF within L_inf <= 2 LSB.
        let holo: i32 = vm_cam_a.read_field("holo_rgb_sample", i).unwrap();
        let exact: i32 = vm_cam_a.read_field("exact_rgb_sample", i).unwrap();
        for shift in [0, 8, 16] {
            let err = (((holo >> shift) & 255) - ((exact >> shift) & 255)).abs();
            assert!(err <= 2, "site {i} channel shift {shift} exceeded 2 LSB: {err}");
        }
        if vm_cam_a.read_field::<i32>("cert_used", i).unwrap() == 1 {
            cert_hits += 1;
            cert_rgb_base.push((i, holo));
        }

        // Read-only camera trace invariance: changing cam 0x11 -> 0x77 MUST NOT affect
        // ANY physical world field OR deterministic stereo i16 modal audio!
        for phys in [
            "tick_n",
            "sway_phase",
            "occluder_x",
            "sun_elev",
            "torch_lvl",
            "flux_irrad",
            "acoustic_chord",
            "audio_left",
            "audio_right",
        ] {
            assert_eq!(
                vm_cam_a.read_field::<i32>(phys, i).unwrap(),
                vm_cam_b.read_field::<i32>(phys, i).unwrap(),
                "read-only camera tag mutated {phys}[{i}]"
            );
        }
        assert_ne!(
            vm_cam_a.read_field::<i32>("prev_tile_sig", i).unwrap(),
            vm_cam_b.read_field::<i32>("prev_tile_sig", i).unwrap(),
            "camera motion failed to change dirty-tile signature at site {i}"
        );
        let al: i32 = vm_cam_a.read_field("audio_left", i).unwrap();
        let ar: i32 = vm_cam_a.read_field("audio_right", i).unwrap();
        assert!((-32767..=32767).contains(&al) && (-32767..=32767).contains(&ar));
        if al != 0 || ar != 0 {
            nonzero_audio = true;
        }
    }
    assert!(cert_hits >= 4, "expected certified 3-core OpticalTT hits on smooth ground: {cert_hits}");
    assert!(nonzero_audio, "modal lithophone audio resonator stayed silent");

    let snap_occ64 = vm_cam_a.state().to_vec();

    // Tick 2: Dynamic occluder excursion occ=180 (> 128) -> MUST reject certification on
    // EVERY site, execute exact fallback (0 LSB error), and mark tiles dirty!
    step_drive(&mut vm_cam_a, 180, 96, 48, 0x11);
    let mut fallback_rgb_base = Vec::new();
    for i in 0..16 {
        assert_eq!(
            vm_cam_a.read_field::<i32>("cert_used", i).unwrap(),
            0,
            "excursion occ=180 failed to invalidate OpticalTT cert at site {i}"
        );
        assert_eq!(
            vm_cam_a.read_field::<i32>("exact_fallback", i).unwrap(),
            1,
            "excursion occ=180 failed to execute exact fallback at site {i}"
        );
        let holo: i32 = vm_cam_a.read_field("holo_rgb_sample", i).unwrap();
        let exact: i32 = vm_cam_a.read_field("exact_rgb_sample", i).unwrap();
        assert_eq!(holo, exact, "exact fallback diverged from exact SDF reference at site {i}");
        fallback_rgb_base.push(holo);
        assert_eq!(
            vm_cam_a.read_field::<i32>("tile_dirty_out", i).unwrap(),
            1,
            "moving occluder failed to dirty tile {i}"
        );
    }
    let snap_occ180 = vm_cam_a.state().to_vec();

    // 3. Causal multi-core OpticalTT & negative controls:
    //    (a) Mutate intermediate Core 1 (`c1_a` sun weight 32 -> 48): MUST change holo_rgb on
    //        certified sites (occ=64), proving 3-core TT__apply_core is live (not identity/copy),
    //        while leaving exact-fallback sites (occ=180) 100% invariant!
    let mut_core1_src = HOLO_FOREST.replace(
        "Holo__pack_i8x4(32, 32, 16, 0),",
        "Holo__pack_i8x4(48, 32, 16, 0),",
    );
    assert_ne!(mut_core1_src, HOLO_FOREST);
    let mut vm_core1 = load_forest(&mut w, &mut_core1_src);
    step_drive(&mut vm_core1, 64, 96, 48, 0x11);
    let mut core1_changed = 0usize;
    for &(i, base_rgb) in &cert_rgb_base {
        if vm_core1.read_field::<i32>("holo_rgb_sample", i).unwrap() != base_rgb {
            core1_changed += 1;
        }
    }
    assert_eq!(
        core1_changed,
        cert_rgb_base.len(),
        "mutating Core 1 failed to affect certified 3-core OpticalTT output"
    );
    step_drive(&mut vm_core1, 180, 96, 48, 0x11);
    for i in 0..16 {
        assert_eq!(
            vm_core1.read_field::<i32>("holo_rgb_sample", i).unwrap(),
            fallback_rgb_base[i],
            "mutated OpticalTT Core 1 leaked into exact-fallback site {i}"
        );
    }

    //    (b) Out-of-range OpticalTT shift q1 = 13 (> 12) MUST reject certification on ALL 16 sites!
    let bad_shift_src = HOLO_FOREST.replace(
        "Holo__cert_envelope_ok(0, 5, 6, depth, 176, 208, occ_clear)",
        "Holo__cert_envelope_ok(0, 13, 6, depth, 176, 208, occ_clear)",
    );
    assert_ne!(bad_shift_src, HOLO_FOREST);
    let mut vm_bad = load_forest(&mut w, &bad_shift_src);
    step_drive(&mut vm_bad, 64, 96, 48, 0x11);
    for i in 0..16 {
        assert_eq!(vm_bad.read_field::<i32>("cert_used", i).unwrap(), 0);
        assert_eq!(vm_bad.read_field::<i32>("exact_fallback", i).unwrap(), 1);
    }

    //    (c) Material mismatch at equal depth (`m1 + 1`) MUST block coarse beam collapse on ALL sites!
    let bad_mat_src = HOLO_FOREST.replace(
        "Holo__coarse_tile_collapsible(c0, c1, c2, c3, m0, m1, m2, m3)",
        "Holo__coarse_tile_collapsible(c0, c1, c2, c3, m0, m1 + 1, m2, m3)",
    );
    assert_ne!(bad_mat_src, HOLO_FOREST);
    let mut vm_mat = load_forest(&mut w, &bad_mat_src);
    step_drive(&mut vm_mat, 64, 96, 48, 0x11);
    for i in 0..16 {
        assert_eq!(
            vm_mat.read_field::<i32>("coarse_collapsed", i).unwrap(),
            0,
            "mismatched corner material collapsed coarse tile at site {i}"
        );
    }

    // 4. Authored Wrela film `forest_pixel` bit-exact Wasm == Metal RGB parity
    //    across TWO dynamic occluder snapshots (occ=64 vs occ=180).
    let dir = std::env::temp_dir().join(format!("wrela-holo-forest-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let render = |label: &str, state: &[u8]| -> Vec<u8> {
        let snap = dir.join(format!("{label}.state"));
        let out = dir.join(format!("{label}.rgb"));
        fs::write(&snap, state).unwrap();
        let run = Command::new(cli)
            .arg("inspect")
            .arg(&path)
            .args([
                "--oracle",
                oracle.to_str().unwrap(),
                "--stage",
                "observe",
                "--shape",
                "forest",
                "--width",
                "64",
                "--height",
                "36",
                "--eye",
                "0,64,0,0,0,0,1024",
                "--snapshot",
                snap.to_str().unwrap(),
                "--verify",
                "wasm-metal",
                "--out",
                out.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{label} scanout failed: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        let meta: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
        assert_eq!(meta["deltaLsb"], 0, "{label}: {meta}");
        assert_eq!(meta["authoredFilm"], true, "{label}: {meta}");
        assert_eq!(meta["filmPlanChecked"], true, "{label}: {meta}");
        assert_eq!(meta["scanoutCert"], true, "{label}: {meta}");
        assert_physical_gpu_adapter(&meta["adapter"], label);
        assert_eq!(meta["wasmExecuted"], true, "{label}: {meta}");
        assert!(meta["sramBudget"].as_u64().unwrap() <= 16_384);
        fs::read(&out).unwrap()
    };

    let rgb_occ64 = render("holo_occ64", &snap_occ64);
    let rgb_occ180 = render("holo_occ180", &snap_occ180);
    assert_eq!(rgb_occ64.len(), 64 * 36 * 3);
    assert_eq!(
        rgb_occ64
            .chunks_exact(3)
            .filter(|px| px[0] == 255 && px[1] == 0 && px[2] == 64)
            .count(),
        0,
        "unfinished magenta sentinel pixel in forest_pixel"
    );
    let unique_colors: std::collections::BTreeSet<[u8; 3]> = rgb_occ64
        .chunks_exact(3)
        .map(|px| [px[0], px[1], px[2]])
        .collect();
    assert!(
        unique_colors.len() >= 3,
        "forest_pixel rendered degenerate uniform image ({} unique colors)",
        unique_colors.len()
    );
    assert_ne!(
        rgb_occ64, rgb_occ180,
        "moving dynamic occluder from 64 to 180 failed to change forest_pixel RGB"
    );

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn browser_walk_film_modular_compact_wasm_locals_and_1080p_zero_lsb_parity() {
    use std::process::Command;

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let oracle = root.join("spec/.lake/build/bin/wrela-oracle");
    let cli = env!("CARGO_BIN_EXE_wrela");
    let walk = root.join("cartridges/bench_v2/browser_walk.Wrela");

    // 1. 768x432 Northlight (`browser_walk.Wrela`) with live 3-scale WTT2 `fiber8<i32>` OpticalMera:
    //    must compile via `FilmModular` (`filmModular == true`, `filmFunctions >= 100`, `filmRegisters == 0`),
    //    compact Wasm locals via `wasmRowCodeCompact` (`wasmLocals < 1000` vs 43,112 flat registers),
    //    and achieve 0-LSB bit-exact physical-GPU == Wasmtime parity!
    let run_768 = Command::new(cli)
        .arg("inspect")
        .arg(&walk)
        .args([
            "--oracle",
            oracle.to_str().unwrap(),
            "--stage",
            "observe",
            "--shape",
            "gallery",
            "--width",
            "768",
            "--height",
            "432",
            "--format",
            "rgb",
            "--verify",
            "wasm-metal",
            "--warm-readbacks",
            "3",
        ])
        .output()
        .expect("run 768x432 browser_walk observe");
    assert!(
        run_768.status.success(),
        "768x432 browser_walk failed: {}",
        String::from_utf8_lossy(&run_768.stderr)
    );
    let m768: serde_json::Value = serde_json::from_slice(&run_768.stdout).expect("parse 768 JSON");
    assert_eq!(m768["deltaLsb"], 0, "768x432: {m768}");
    assert_eq!(m768["scanoutCert"], true, "768x432: {m768}");
    assert_eq!(m768["authoredFilm"], true, "768x432: {m768}");
    assert_eq!(m768["filmModular"], true, "browser_walk must stay modular with fiber8<i32>: {m768}");
    assert!(
        m768["filmFunctions"].as_u64().unwrap_or(0) >= 100,
        "expected >= 100 modular WGSL functions: {m768}"
    );
    assert_eq!(m768["filmRegisters"], 0, "modular film must not fall back to flat FilmCode: {m768}");
    assert_eq!(m768["bytesCompared"], 768 * 432 * 3);
    assert_physical_gpu_adapter(&m768["adapter"], "browser_walk_768x432");
    let wasm_locals = m768["wasmtime"]["wasmLocals"].as_u64().unwrap_or(u64::MAX);
    assert!(
        wasm_locals > 0 && wasm_locals < 1000,
        "wasmRowCodeCompact must compact 43,112 flat registers to < 1,000 Wasm locals (got {wasm_locals})"
    );

    // 2. Full native 1920x1080 (1080p, 6,220,800 RGB bytes) physical-GPU == Wasmtime 0-LSB parity!
    let run_1080 = Command::new(cli)
        .arg("inspect")
        .arg(&walk)
        .args([
            "--oracle",
            oracle.to_str().unwrap(),
            "--stage",
            "observe",
            "--shape",
            "gallery",
            "--width",
            "1920",
            "--height",
            "1080",
            "--format",
            "rgb",
            "--verify",
            "wasm-metal",
            "--warm-readbacks",
            "1",
        ])
        .output()
        .expect("run 1920x1080 browser_walk observe");
    assert!(
        run_1080.status.success(),
        "1920x1080 browser_walk failed: {}",
        String::from_utf8_lossy(&run_1080.stderr)
    );
    let m1080: serde_json::Value =
        serde_json::from_slice(&run_1080.stdout).expect("parse 1080p JSON");
    assert_eq!(m1080["deltaLsb"], 0, "1920x1080: {m1080}");
    assert_eq!(m1080["scanoutCert"], true, "1920x1080: {m1080}");
    assert_eq!(m1080["filmModular"], true, "1920x1080: {m1080}");
    assert_eq!(m1080["bytesCompared"], 1920 * 1080 * 3);
    let wasm_locals_1080 = m1080["wasmtime"]["wasmLocals"].as_u64().unwrap_or(u64::MAX);
    assert!(
        wasm_locals_1080 > 0 && wasm_locals_1080 < 1000,
        "1080p wasmRowCodeCompact must stay < 1,000 Wasm locals (got {wasm_locals_1080})"
    );
    assert_physical_gpu_adapter(&m1080["adapter"], "browser_walk_1920x1080");

    // 3. Negative control: out-of-range resolution (> 8192) must fail closed.
    let bad_dim = Command::new(cli)
        .arg("inspect")
        .arg(&walk)
        .args([
            "--oracle",
            oracle.to_str().unwrap(),
            "--stage",
            "observe",
            "--shape",
            "gallery",
            "--width",
            "9000",
            "--height",
            "432",
            "--format",
            "rgb",
        ])
        .output()
        .expect("run out-of-range dimension control");
    assert!(
        !bad_dim.status.success(),
        "width=9000 (> 8192 limit) must fail closed"
    );

    eprintln!(
        "[northlight modular+compact] adapter={} ({}) filmFunctions={} wasmLocals={} | 768x432: setup={:.1}ms warm_p50={:.1}ms frameHash={} | 1920x1080: setup={:.1}ms warm_p50={:.1}ms bytes={} frameHash={} deltaLsb=0",
        m768["adapter"]["name"].as_str().unwrap_or("?"),
        m768["adapter"]["backend"].as_str().unwrap_or("?"),
        m768["filmFunctions"],
        wasm_locals,
        m768["gpuSetupUs"].as_f64().unwrap_or(0.0) / 1000.0,
        m768["warmReadbacks"]["samples"][0][0].as_f64().unwrap_or(0.0) / 1000.0,
        m768["frameHash"],
        m1080["gpuSetupUs"].as_f64().unwrap_or(0.0) / 1000.0,
        m1080["warmReadbacks"]["samples"][0][0].as_f64().unwrap_or(0.0) / 1000.0,
        m1080["bytesCompared"],
        m1080["frameHash"],
    );
}
