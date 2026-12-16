//! Phase 43 M14 AC9 Convergence & Live `wrela dialogue` Verification Suite:
//!   1. `ValleyFrontier.Wrela` (unifying `Planet`, `Sky`, `WorldRegions`, `Botany`, `MillHydraulics`,
//!      `Knowledge`, `Library3D`, `Museum3D`, `Gallery2D`, and `Games3D` in ONE checked world):
//!      - `wrela check`, `wrela prove --v2 --require-all --require-integer` (4/4 static proofs:
//!        `valley_water_closed`, `valley_grain_closed`, `valley_tokens_closed`, `valley_energy_closed`),
//!      - `wrela inspect --stage isolation` (`privateHistory: true`, `physicalDependencies: false`),
//!      - 6-path bit-exact parity (`Typed`, `ParIR`, `AuditWasm`, `Wasmtime`, `WGSL`, `2-step SRAM WGSL`),
//!      - BlanketScope telepathy mutant + 4 conservation leak mutants.
//!   2. Real causal interventions across astronomy (disk-overlap eclipse), M9 hydrology/ecology
//!      (riffle vs stagnant tannin/surface film + Palubicki crown DNA + duff), Mill hydraulics
//!      (`256 -> 1024` RPM, 4x flour), Library3D WaveScroll, Museum3D CC0 vs unlicensed tap,
//!      Gallery2D drawable slate & 3D/2D modality, and Games3D conserved tokens, single-sided
//!      card privacy, Lights Out, and Sokoban.
//!   3. Live `wrela dialogue --check --seed 77` verifying CLI default runs on REAL COMPILED
//!      `DialogueFrontier.Wrela` (`physics_backend == "compiled_wrela_dialogue_frontier"`).

use std::path::{Path, PathBuf};
use std::process::Command;

use wrela_cli::inspect::WatchPrograms;
use wrela_gpu::{GpuContext, WrelaGpuSession};
use wrela_host::{CartridgeManifest, WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

const VALLEY_WORLD: &str = include_str!("../../../cartridges/showcase/ValleyFrontier.Wrela");

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn valley_path() -> PathBuf {
    root().join("cartridges/showcase/ValleyFrontier.Wrela")
}

fn oracle_path() -> PathBuf {
    root().join("spec/.lake/build/bin/wrela-oracle")
}

fn worker() -> OracleWorker {
    OracleClient::discover(Some(&oracle_path()))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

fn pack_valley_ctrl(
    lunar_eclipse_on: bool,
    solar_phase_off: u8,
    mill_gate_open: bool,
    card_front_facing: bool,
    museum_license_cc0: bool,
) -> i32 {
    i32::from(lunar_eclipse_on)
        | (i32::from(solar_phase_off & 63) << 1)
        | (i32::from(mill_gate_open) << 7)
        | (i32::from(card_front_facing) << 8)
        | (i32::from(museum_license_cc0) << 9)
}

fn assert_valley_conservation(vm: &WrelaInstance) {
    let w = vm.read_field::<i32>("spring_water", 0).unwrap()
        + vm.read_field::<i32>("headpond_water", 0).unwrap()
        + vm.read_field::<i32>("channel_water", 0).unwrap()
        + vm.read_field::<i32>("race_water", 0).unwrap()
        + vm.read_field::<i32>("tailrace_water", 0).unwrap()
        + vm.read_field::<i32>("spillway_water", 0).unwrap();
    assert_eq!(w, 12_000, "valley_water_closed drift");
    let g = vm.read_field::<i32>("grain_hopper_g", 0).unwrap();
    let f = vm.read_field::<i32>("flour_milled_g", 0).unwrap();
    assert!(g >= 0 && f >= 0 && g + f == 4_000, "valley_grain_closed drift");
    let ts = vm.read_field::<i32>("board_src_tokens", 0).unwrap();
    let td = vm.read_field::<i32>("board_dst_tokens", 0).unwrap();
    assert!(ts >= 0 && td >= 0 && ts + td == 32, "valley_tokens_closed drift");
    let e = vm.read_field::<i32>("energy_mj", 0).unwrap();
    let h = vm.read_field::<i32>("heat_mj", 0).unwrap();
    let a = vm.read_field::<i32>("acoustic_mj", 0).unwrap();
    assert!(e >= 0 && h >= 0 && a >= 0 && e + h + a == 4_000, "valley_energy_closed drift");
}

fn step_valley(vm: &mut WrelaInstance, ctrl: i32, cmd: i32, arg: i32) {
    assert!(vm.push_channel("env_ctrl", &ctrl.to_le_bytes()).unwrap());
    assert!(vm.push_channel("agent_cmd", &cmd.to_le_bytes()).unwrap());
    assert!(vm.push_channel("agent_arg", &arg.to_le_bytes()).unwrap());
    vm.step_v2(100_000_000).unwrap();
    assert_valley_conservation(vm);
}

fn compare_all_six_paths(
    programs: &mut WatchPrograms,
    w: &mut OracleWorker,
    bytes: &[u8],
    steps: u32,
    device: &mut Option<GpuContext>,
) -> serde_json::Value {
    assert_eq!(steps % 2, 0);
    if device.is_none() {
        *device = Some(GpuContext::acquire().expect("GPU/Vulkan adapter required"));
    }
    let is_physical = matches!(
        device.as_ref().unwrap().info.device_type.as_str(),
        "IntegratedGpu" | "DiscreteGpu"
    );
    if is_physical {
        return programs
            .compare(w, bytes, steps, device, |_tick, _world| Ok(()))
            .unwrap();
    }
    let ctx = device.as_ref().unwrap().clone();
    let abi = w.request(Operation::Inspect, bytes, "abi").unwrap();
    assert!(abi.accepted, "{}", abi.metadata);
    let wasm = w.request(Operation::Inspect, bytes, "wasm").unwrap();
    assert!(wasm.accepted, "{}", wasm.metadata);
    let wgsl = w.request(Operation::Inspect, bytes, "wgsl").unwrap();
    assert!(wgsl.accepted, "{}", wgsl.metadata);
    let sram = w.request(Operation::Inspect, bytes, "sram").unwrap();
    assert!(
        sram.accepted && sram.metadata["stepsPerDispatch"] == 2,
        "{}",
        sram.metadata
    );
    let shared_bytes = sram.metadata["passes"]
        .as_array()
        .map(|ps| {
            ps.iter()
                .filter_map(|p| p["sharedBytes"].as_u64())
                .max()
                .unwrap_or(0)
        })
        .unwrap_or(0);
    assert!(shared_bytes <= 16_384);

    let mut world = World::load_checked(w, bytes).unwrap();
    let manifest = || CartridgeManifest::parse(&abi.metadata).unwrap();
    let host = WrelaHost::with_layout(world.manifest.layout().into()).unwrap();
    let mut cpu = host
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, manifest())
        .unwrap();
    let mut gpu = WrelaGpuSession::new(
        ctx.clone(),
        std::str::from_utf8(&wgsl.artifact).unwrap(),
        &wgsl.metadata,
        manifest(),
    )
    .unwrap();
    let mut tile = WrelaGpuSession::new(
        ctx,
        std::str::from_utf8(&sram.artifact).unwrap(),
        &sram.metadata,
        manifest(),
    )
    .unwrap();
    cpu.state_mut().copy_from_slice(world.state());
    cpu.input_mut().copy_from_slice(world.input());
    cpu.output_mut().copy_from_slice(world.output());
    gpu.write_frame(world.state(), world.input(), world.output())
        .unwrap();
    tile.write_frame(world.state(), world.input(), world.output())
        .unwrap();

    for t in 1..=steps {
        let next = world.cross_check(1).unwrap();
        assert_eq!(next["lawViolation"], false, "step {t}: {next}");
        assert_eq!(next["checkedSteps"], 1);
        assert_eq!(next["scheduledParSteps"], 1);
        assert_eq!(next["referenceKernels"], serde_json::json!([]));
        cpu.step_v2(u64::MAX).unwrap();
        gpu.run(1);
        assert_eq!(cpu.state(), world.state(), "Wasmtime diverged at tick {t}");
        assert_eq!(
            gpu.read_state().unwrap().as_slice(),
            world.state(),
            "WGSL diverged at tick {t}"
        );
        if t % 2 == 0 {
            tile.run(1);
            assert_eq!(
                tile.read_state().unwrap().as_slice(),
                world.state(),
                "SRAM WGSL diverged at tick {t}"
            );
        }
    }
    serde_json::json!({
        "verified": ["typed", "par", "auditWasm", "wasmtime", "wgsl", "sramWgsl"],
        "sram": { "sharedBytes": shared_bytes }
    })
}

#[test]
fn valley_frontier_prove_isolation_six_path_and_negative_mutants() {
    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;

    let wrela_bin = env!("CARGO_BIN_EXE_wrela");
    let oracle_s = oracle_path().to_str().unwrap().to_string();
    let val_s = valley_path().to_str().unwrap().to_string();

    // 1a. Live `wrela check`
    let chk = Command::new(wrela_bin)
        .args(["check", &val_s, "--oracle", &oracle_s])
        .output()
        .unwrap();
    assert!(
        chk.status.success(),
        "wrela check ValleyFrontier failed: {}",
        String::from_utf8_lossy(&chk.stderr)
    );

    // 1b. Live `wrela prove --v2 --require-all --require-integer` (4/4 static proofs!)
    let prv = Command::new(wrela_bin)
        .args([
            "prove",
            &val_s,
            "--v2",
            "--require-all",
            "--require-integer",
            "valley_water_closed",
            "--require-integer",
            "valley_grain_closed",
            "--require-integer",
            "valley_tokens_closed",
            "--require-integer",
            "valley_energy_closed",
            "--oracle",
            &oracle_s,
        ])
        .output()
        .unwrap();
    let prv_out = String::from_utf8_lossy(&prv.stdout);
    assert!(
        prv.status.success(),
        "wrela prove ValleyFrontier failed:\n{prv_out}\n{}",
        String::from_utf8_lossy(&prv.stderr)
    );
    assert!(
        prv_out.contains("world=ValleyFrontier proved=4/4 route=v2"),
        "{prv_out}"
    );

    // 1c. Live `wrela inspect --stage isolation` (`privateHistory: true`)
    let iso = Command::new(wrela_bin)
        .args(["inspect", &val_s, "--stage", "isolation", "--oracle", &oracle_s])
        .output()
        .unwrap();
    assert!(
        iso.status.success(),
        "wrela inspect isolation failed: {}",
        String::from_utf8_lossy(&iso.stderr)
    );
    let iso_json: serde_json::Value = serde_json::from_slice(&iso.stdout).unwrap();
    assert_eq!(iso_json["privateHistory"], true, "{iso_json}");
    assert_eq!(iso_json["physicalDependencies"], false, "{iso_json}");

    // 2. All 6 execution paths (Typed, ParIR, AuditWasm, Wasmtime, WGSL, 2-step SRAM WGSL):
    let linked = w.link_file(&valley_path(), VALLEY_WORLD.as_bytes()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let rep = compare_all_six_paths(&mut programs, &mut w, &linked.artifact, 6, &mut gpu);
    assert_eq!(rep["verified"].as_array().unwrap().len(), 6);
    let shared_bytes = rep["sram"]["sharedBytes"].as_u64().unwrap();
    assert!(shared_bytes <= 16_384);

    // 3. BlanketScope telepathy negative mutant (reading @world `spring_water` inside `blanket(a)`):
    let telepathy_src = VALLEY_WORLD.replace(
        "store mind_ticks_seen[a] = mind_ticks_seen[a] + 1;",
        "store mind_ticks_seen[a] = mind_ticks_seen[a] + spring_water[agent_patch[a]];",
    );
    assert_ne!(telepathy_src, VALLEY_WORLD);
    let tel = w.link_file(&valley_path(), telepathy_src.as_bytes()).unwrap();
    let tel_rejected = if !tel.accepted {
        true
    } else {
        !w.request(Operation::Check, &tel.artifact, "").unwrap().accepted
    };
    assert!(
        tel_rejected,
        "BlanketScope MUST reject spring_water read inside policy blanket(a)!"
    );

    // 4. Four non-tautological conservation leak mutants MUST trip their exact laws:
    let water_leak = VALLEY_WORLD.replace(
        "store tailrace_water[pt] = tailrace_water[pt] + drain;",
        "store tailrace_water[pt] = tailrace_water[pt];",
    );
    let grain_leak = VALLEY_WORLD.replace(
        "store flour_milled_g[pt] = flour_milled_g[pt] + milled;",
        "store flour_milled_g[pt] = flour_milled_g[pt];",
    );
    let token_leak = VALLEY_WORLD.replace(
        "store board_dst_tokens[pt] = board_dst_tokens[pt] + mv;",
        "store board_dst_tokens[pt] = board_dst_tokens[pt];",
    );
    let energy_leak = VALLEY_WORLD.replace(
        "store heat_mj[a] = heat_mj[a] + spent;",
        "store heat_mj[a] = heat_mj[a];",
    );
    for (label, mutated, expected_law, cmd) in [
        ("water_leak", water_leak, "valley_water_closed", 0i32),
        ("grain_leak", grain_leak, "valley_grain_closed", 0i32),
        ("token_leak", token_leak, "valley_tokens_closed", 5i32),
        ("energy_leak", energy_leak, "valley_energy_closed", 0i32),
    ] {
        assert_ne!(mutated, VALLEY_WORLD);
        let ml = w.link_file(&valley_path(), mutated.as_bytes()).unwrap();
        assert!(ml.accepted, "{}", ml.metadata);
        let mut world = World::load_checked(&mut w, &ml.artifact).unwrap();
        let ctrl = pack_valley_ctrl(false, 0, true, true, true);
        for _ in 0..3 {
            assert!(world.push_channel("env_ctrl", &ctrl.to_le_bytes()).unwrap());
            assert!(world.push_channel("agent_cmd", &cmd.to_le_bytes()).unwrap());
            assert!(world.push_channel("agent_arg", &1i32.to_le_bytes()).unwrap());
        }
        let m_rep = world.cross_check(3).unwrap();
        assert_eq!(m_rep["lawViolation"], true, "mutant {label} MUST trip lawViolation");
        assert!(
            m_rep["lawMonitor"][expected_law]["firstFailedStep"].is_number(),
            "mutant {label} must trip {expected_law}: {}",
            m_rep["lawMonitor"]
        );
    }

    println!(
        "[phase43_valley_convergence] ValleyFrontier proved=4/4 privateHistory=true six_path=6 sram_shared_bytes={shared_bytes}"
    );
}

#[test]
fn valley_frontier_causal_interventions_astronomy_hydrology_mill_and_cultural_wings() {
    let mut w = worker();
    let linked = w.link_file(&valley_path(), VALLEY_WORLD.as_bytes()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let abi = w.request(Operation::Inspect, &linked.artifact, "abi").unwrap();
    let wasm = w.request(Operation::Inspect, &linked.artifact, "wasm").unwrap();
    let init_state = World::load_checked(&mut w, &linked.artifact)
        .unwrap()
        .state()
        .to_vec();
    let spawn = || {
        let manifest = CartridgeManifest::parse(&abi.metadata).unwrap();
        let mut vm = WrelaHost::with_layout(manifest.layout().into())
            .unwrap()
            .instantiate_cartridge(&wasm.artifact, &wasm.metadata, manifest)
            .unwrap();
        vm.state_mut().copy_from_slice(&init_state);
        vm
    };

    // 1. Astronomy causal intervention: disk-overlap eclipse totality (`lunar_on=1` at step_no=8)
    //    drops insolation to 0 while matched sunlit twin (`lunar_on=0`) stays bright!
    let mut vm_sun = spawn();
    let mut vm_ecl = spawn();
    step_valley(&mut vm_sun, pack_valley_ctrl(false, 8, false, true, true), 0, 0);
    step_valley(&mut vm_ecl, pack_valley_ctrl(true, 8, false, true, true), 0, 0);
    assert!(vm_sun.read_field::<i32>("obs_insolation", 0).unwrap() >= 200);
    assert_eq!(vm_ecl.read_field::<i32>("obs_insolation", 0).unwrap(), 0);
    assert_eq!(vm_ecl.read_field::<i32>("eclipse_trans_q8", 0).unwrap(), 0);
    assert_eq!(vm_sun.read_field::<i32>("gravity_mm_s2", 0).unwrap(), 9820);

    // 2. M9 Hydrology + Mill Hydraulics causal intervention: stagnant closed gate vs aerated riffle!
    let mut vm_stag = spawn();
    let mut vm_riff = spawn();
    for _ in 0..10 {
        step_valley(&mut vm_stag, pack_valley_ctrl(false, 8, false, true, true), 0, 0);
        step_valley(&mut vm_riff, pack_valley_ctrl(false, 8, true, true, true), 0, 0);
    }
    assert_eq!(vm_stag.read_field::<i32>("obs_rpm_q8", 0).unwrap(), 256);
    assert_eq!(vm_riff.read_field::<i32>("obs_rpm_q8", 0).unwrap(), 1024);
    assert!(
        vm_riff.read_field::<i32>("obs_flour_g", 0).unwrap()
            > vm_stag.read_field::<i32>("obs_flour_g", 0).unwrap() * 3
    );
    assert!(vm_stag.read_field::<i32>("creek_stagnation", 0).unwrap() >= 8);
    assert_eq!(vm_riff.read_field::<i32>("creek_stagnation", 0).unwrap(), 0);
    assert!(
        vm_stag.read_field::<i32>("obs_tannin", 0).unwrap()
            > vm_riff.read_field::<i32>("obs_tannin", 0).unwrap()
    );
    assert!(vm_stag.read_field::<i32>("creek_surface_film", 0).unwrap() > 0);
    assert_eq!(vm_riff.read_field::<i32>("creek_surface_film", 0).unwrap(), 0);
    assert_ne!(
        vm_stag.read_field::<i32>("creek_shore_grade", 0).unwrap(),
        vm_riff.read_field::<i32>("creek_shore_grade", 0).unwrap()
    );
    assert!(vm_riff.read_field::<i32>("obs_crown_dna", 0).unwrap() != 0);

    // 3. All 5 Cultural & Knowledge Wings (`Knowledge`, `Library3D`, `Museum3D`, `Gallery2D`, `Games3D`):
    let mut vm_cul = spawn();
    let ctrl_cc0_front = pack_valley_ctrl(false, 8, true, true, true);
    let ctrl_unlic_back = pack_valley_ctrl(false, 8, true, false, false);

    // (3a) Library3D + Knowledge: inscribe WaveScroll & read back identically, hidden on non-read ticks!
    step_valley(&mut vm_cul, ctrl_cc0_front, 2, 0x1357_2468);
    assert_eq!(vm_cul.read_field::<i32>("obs_scroll_out", 0).unwrap(), 0);
    step_valley(&mut vm_cul, ctrl_cc0_front, 1, 0);
    assert_eq!(
        vm_cul.read_field::<i32>("obs_scroll_out", 0).unwrap(),
        0x1357_2468
    );

    // (3b) Museum3D: CC0 artifact tap emits non-zero 8D modal acoustic wave; unlicensed fails closed (0)!
    step_valley(&mut vm_cul, ctrl_cc0_front, 3, 13); // brass bell (musical instrument)
    let wave_cc0 = vm_cul.read_field::<i32>("obs_museum_wave", 0).unwrap();
    assert_ne!(wave_cc0, 0, "CC0 Museum3D tap must emit non-zero 8D modal wave");
    assert_eq!(vm_cul.read_field::<i32>("obs_gallery_modality", 0).unwrap(), 1); // 3D Witnessed
    step_valley(&mut vm_cul, ctrl_unlic_back, 3, 13);
    assert_eq!(
        vm_cul.read_field::<i32>("obs_museum_wave", 0).unwrap(),
        0,
        "Unlicensed Museum3D tap MUST fail closed to 0"
    );

    // (3c) Gallery2D: paid stylus stroke persists passively & 2D canvas modality == DepictedIn (2)!
    step_valley(&mut vm_cul, ctrl_cc0_front, 4, 5);
    assert_eq!(vm_cul.read_field::<i32>("obs_gallery_marks", 0).unwrap(), 1 << 5);
    assert_eq!(vm_cul.read_field::<i32>("obs_gallery_modality", 0).unwrap(), 2); // 2D DepictedIn
    assert_ne!(vm_cul.read_field::<i32>("obs_gallery_canvas", 0).unwrap(), 0);
    step_valley(&mut vm_cul, ctrl_cc0_front, 0, 0);
    assert_eq!(
        vm_cul.read_field::<i32>("obs_gallery_marks", 0).unwrap(),
        1 << 5,
        "Gallery2D slate strokes must persist passively"
    );

    // (3d) Games3D: conserved token transfers, single-sided card privacy, Lights Out, Sokoban!
    assert_ne!(vm_cul.read_field::<i32>("obs_card_8d", 0).unwrap(), 0); // front facing visible
    step_valley(&mut vm_cul, ctrl_unlic_back, 5, 0);
    assert_eq!(
        vm_cul.read_field::<i32>("obs_card_8d", 0).unwrap(),
        0,
        "Single-sided card back MUST be opaque 0"
    );
    assert_eq!(vm_cul.read_field::<i32>("obs_board_dst", 0).unwrap(), 1);
    assert_eq!(vm_cul.read_field::<i32>("board_src_tokens", 0).unwrap(), 31);

    step_valley(&mut vm_cul, ctrl_cc0_front, 6, 5); // Lights Out press (1, 1) -> 5-bit cross
    let lo = vm_cul.read_field::<i32>("obs_lights_mask", 0).unwrap();
    assert_eq!(lo.count_ones(), 5, "Lights Out (1,1) toggles exact 5 orthogonal cells");

    let soko_before = vm_cul.read_field::<i32>("obs_sokoban_mask", 0).unwrap();
    step_valley(&mut vm_cul, ctrl_cc0_front, 7, 0); // Push crate at (1,1) east to (2,1)
    let soko_after = vm_cul.read_field::<i32>("obs_sokoban_mask", 0).unwrap();
    assert_ne!(soko_after, soko_before);
    assert_eq!(soko_after.count_ones(), soko_before.count_ones());

    println!(
        "[phase43_valley_convergence] ALL 10 std modules causally verified: eclipse=0/256, mill_rpm=256->1024, museum_wave={wave_cc0}, lights_out_bits={}, sokoban_mask={soko_before}->{soko_after}",
        lo.count_ones()
    );
}

#[test]
fn wrela_dialogue_cli_defaults_to_compiled_dialogue_frontier_wrela() {
    let wrela_bin = env!("CARGO_BIN_EXE_wrela");
    let oracle_s = oracle_path().to_str().unwrap().to_string();
    let run = || {
        let out = Command::new(wrela_bin)
            .args(["dialogue", "--check", "--seed", "77", "--oracle", &oracle_s])
            .output()
            .expect("spawn wrela dialogue --check");
        assert!(
            out.status.success(),
            "wrela dialogue --check failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice::<serde_json::Value>(&out.stdout).unwrap()
    };

    let r1 = run();
    let r2 = run();
    assert_eq!(r1["ok"], true);
    assert_eq!(r1["check_passed"], true);
    assert_eq!(r1["physics_backend"], "compiled_wrela_dialogue_frontier");
    assert_eq!(r1["learned_params"], 3_252_500);
    assert_eq!(r1["check_summary"]["human_energy_drift_mj"], 0);
    assert_eq!(r1["check_summary"]["resident_energy_drift_mj"], 0);
    assert_eq!(r1["check_summary"], r2["check_summary"]);
    println!(
        "[phase43_valley_convergence] wrela dialogue --check physics_backend={} learned_params={} drift_mj=0 deterministic=true",
        r1["physics_backend"], r1["learned_params"]
    );
}
