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
    assert_eq!(meta["adapter"]["backend"], "Metal", "{meta}");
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
