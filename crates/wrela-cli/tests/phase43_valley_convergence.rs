//! Phase 43 M15 AC9 Unified Living Valley + Real Compiled `phase41_arc_booth.Wrela` x 3.25M `AgentMindV2`:
//!   1. `ValleyFrontier.Wrela` (unifying ALL 13 Frontier std modules: `Planet`, `Sky`, `Atmosphere`,
//!      `Ocean`, `Geodynamics`, `WorldRegions`, `Botany`, `MillHydraulics`, `Knowledge`, `Library3D`,
//!      `Museum3D`, `Gallery2D`, and `Games3D` in ONE checked world):
//!      - `wrela check`, `wrela prove --v2 --require-all --require-integer` (5/5 static proofs:
//!        `valley_water_closed`, `valley_grain_closed`, `valley_tephra_closed`,
//!        `valley_tokens_closed`, `valley_energy_closed`),
//!      - `wrela inspect --stage isolation` (`privateHistory: true`, `physicalDependencies: false`),
//!      - 6-path bit-exact parity (`Typed`, `ParIR`, `AuditWasm`, `Wasmtime`, `WGSL`, `2-step SRAM WGSL`),
//!      - BlanketScope telepathy mutant + 5 conservation leak mutants.
//!   2. Real causal interventions across astronomy (disk-overlap eclipse), Ocean tides (lunar+solar
//!      forcing & coastal flux), Atmosphere (conserved orographic rain & surface evaporation),
//!      Geodynamics (volcanic tephra eruption, settling, and rain-coupled stratigraphy burial),
//!      M9 hydrology/ecology (riffle vs stagnant tannin/surface film + Palubicki crown DNA + duff),
//!      Mill hydraulics (`256 -> 1024` RPM, 4x flour), Library3D WaveScroll, Museum3D CC0 vs
//!      unlicensed tap, Gallery2D drawable slate & 3D/2D modality, and Games3D conserved tokens,
//!      single-sided card privacy, Lights Out, and Sokoban.
//!   3. Live `wrela dialogue --check --seed 77` verifying CLI default runs on REAL COMPILED
//!      `DialogueFrontier.Wrela` (`physics_backend == "compiled_wrela_dialogue_frontier"`).
//!   4. Live `wrela spatial --check cartridges/showcase/ValleyFrontier.Wrela` verifying Spatial OS
//!      `HomeWorldSession` + `DualSuperblock`, `Archipelago` CoW, persistent-pool `Parareal`,
//!      `Pi5ResourceEnvelope`, `chunk_pager`, `gutenberg_pack`, and `experiment_ledger`.
//!   5. Real compiled `cartridges/bench_v2/phase41_arc_booth.Wrela` (Wasmtime) driving genuine
//!      3,252,500-param `AgentMindV2` (`BlanketEnforcedResident`) strictly from `@sensorium`
//!      (`Sense__sensorium[a]`) across strictly held-out unseen probes on multiple WaveCanvas rules
//!      (Lights-Out + Rule-90 & Degree-3 Cubic) vs physical `.Wrela` stone-wall occluded (`Agent 3`)
//!      and untrained controls on the 100% identical code path (Directive §13).

use std::path::{Path, PathBuf};
use std::process::Command;

use wrela_cli::inspect::WatchPrograms;
use wrela_gpu::{GpuContext, WrelaGpuSession};
use wrela_host::real_mind::{
    BlanketEnforcedResident, MindConfig, SensoryPacket, TOK_BOS, TOK_EOS,
};
use wrela_host::{CartridgeManifest, WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

const VALLEY_WORLD: &str = include_str!("../../../cartridges/showcase/ValleyFrontier.Wrela");
const ARC_BOOTH_WORLD: &str = include_str!("../../../cartridges/bench_v2/phase41_arc_booth.Wrela");
const WATERSHED_WORLD: &str = include_str!("../../../cartridges/bench_v2/phase40_watershed.Wrela");

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn valley_path() -> PathBuf {
    root().join("cartridges/showcase/ValleyFrontier.Wrela")
}

fn arc_booth_path() -> PathBuf {
    root().join("cartridges/bench_v2/phase41_arc_booth.Wrela")
}

fn watershed_path() -> PathBuf {
    root().join("cartridges/bench_v2/phase40_watershed.Wrela")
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

fn pack_valley_ctrl_full(
    lunar_eclipse_on: bool,
    solar_phase_off: u8,
    mill_gate_open: bool,
    card_front_facing: bool,
    museum_license_cc0: bool,
    volcanic_erupt_on: bool,
    spring_feed_mode: u8,
    storage_cap_mode: u8,
    restriction_mode: u8,
    cosmetic_banner_flip: bool,
) -> i32 {
    i32::from(lunar_eclipse_on)
        | (i32::from(solar_phase_off & 63) << 1)
        | (i32::from(mill_gate_open) << 7)
        | (i32::from(card_front_facing) << 8)
        | (i32::from(museum_license_cc0) << 9)
        | (i32::from(volcanic_erupt_on) << 10)
        | (i32::from(spring_feed_mode & 3) << 11)
        | (i32::from(storage_cap_mode & 3) << 13)
        | (i32::from(restriction_mode & 3) << 15)
        | (i32::from(cosmetic_banner_flip) << 17)
}

fn pack_valley_ctrl(
    lunar_eclipse_on: bool,
    solar_phase_off: u8,
    mill_gate_open: bool,
    card_front_facing: bool,
    museum_license_cc0: bool,
    volcanic_erupt_on: bool,
) -> i32 {
    pack_valley_ctrl_full(
        lunar_eclipse_on,
        solar_phase_off,
        mill_gate_open,
        card_front_facing,
        museum_license_cc0,
        volcanic_erupt_on,
        0,
        0,
        0,
        false,
    )
}

fn assert_valley_conservation(vm: &WrelaInstance) {
    let sw = vm.read_field::<i32>("spring_water", 0).unwrap();
    let av = vm.read_field::<i32>("atmos_vapour", 0).unwrap();
    let hp = vm.read_field::<i32>("headpond_water", 0).unwrap();
    let ch = vm.read_field::<i32>("channel_water", 0).unwrap();
    let rc = vm.read_field::<i32>("race_water", 0).unwrap();
    let tr = vm.read_field::<i32>("tailrace_water", 0).unwrap();
    let sp = vm.read_field::<i32>("spillway_water", 0).unwrap();
    assert!(
        sw >= 0 && av >= 0 && hp >= 0 && ch >= 0 && rc >= 0 && tr >= 0 && sp >= 0
            && sw + av + hp + ch + rc + tr + sp == 12_000,
        "valley_water_closed drift: sum={}",
        sw + av + hp + ch + rc + tr + sp
    );
    let g = vm.read_field::<i32>("grain_hopper_g", 0).unwrap();
    let f = vm.read_field::<i32>("flour_milled_g", 0).unwrap();
    assert!(g >= 0 && f >= 0 && g + f == 4_000, "valley_grain_closed drift");
    let mg = vm.read_field::<i32>("magma_tag", 0).unwrap();
    let ab = vm.read_field::<i32>("airborne_tag", 0).unwrap();
    let ld = vm.read_field::<i32>("landed_tag", 0).unwrap();
    let bu = vm.read_field::<i32>("buried_tag", 0).unwrap();
    assert!(
        mg >= 0 && ab >= 0 && ld >= 0 && bu >= 0 && mg + ab + ld + bu == 200,
        "valley_tephra_closed drift: {mg}+{ab}+{ld}+{bu}"
    );
    let db = vm.read_field::<i32>("dye_bottle", 0).unwrap();
    let dh = vm.read_field::<i32>("headpond_dye", 0).unwrap();
    let dc = vm.read_field::<i32>("channel_dye", 0).unwrap();
    let dr = vm.read_field::<i32>("race_dye", 0).unwrap();
    let dt = vm.read_field::<i32>("tailrace_dye", 0).unwrap();
    assert!(
        db >= 0 && dh >= 0 && dc >= 0 && dr >= 0 && dt >= 0 && db + dh + dc + dr + dt == 100,
        "valley_dye_closed drift: {db}+{dh}+{dc}+{dr}+{dt}"
    );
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

    // 1b. Live `wrela prove --v2 --require-all --require-integer` (6/6 static proofs!)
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
            "valley_tephra_closed",
            "--require-integer",
            "valley_dye_closed",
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
        prv_out.contains("world=ValleyFrontier proved=6/6 route=v2"),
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

    // 4. Six non-tautological conservation leak mutants MUST trip their exact laws:
    let water_leak = VALLEY_WORLD.replace(
        "store tailrace_water[pt] = tailrace_water[pt] + drain;",
        "store tailrace_water[pt] = tailrace_water[pt];",
    );
    let grain_leak = VALLEY_WORLD.replace(
        "store flour_milled_g[pt] = flour_milled_g[pt] + milled;",
        "store flour_milled_g[pt] = flour_milled_g[pt];",
    );
    let tephra_leak = VALLEY_WORLD.replace(
        "store airborne_tag[pt] = airborne_tag[pt] + er;",
        "store airborne_tag[pt] = airborne_tag[pt];",
    );
    let dye_leak = VALLEY_WORLD.replace(
        "store headpond_dye[pt] = headpond_dye[pt] + d_inj;",
        "store headpond_dye[pt] = headpond_dye[pt];",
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
        ("tephra_leak", tephra_leak, "valley_tephra_closed", 0i32),
        ("dye_leak", dye_leak, "valley_dye_closed", 8i32),
        ("token_leak", token_leak, "valley_tokens_closed", 5i32),
        ("energy_leak", energy_leak, "valley_energy_closed", 0i32),
    ] {
        assert_ne!(mutated, VALLEY_WORLD);
        let ml = w.link_file(&valley_path(), mutated.as_bytes()).unwrap();
        assert!(ml.accepted, "{}", ml.metadata);
        let mut world = World::load_checked(&mut w, &ml.artifact).unwrap();
        let ctrl = pack_valley_ctrl(false, 0, true, true, true, true);
        for _ in 0..3 {
            assert!(world.push_channel("env_ctrl", &ctrl.to_le_bytes()).unwrap());
            assert!(world.push_channel("agent_cmd", &cmd.to_le_bytes()).unwrap());
            assert!(world.push_channel("agent_arg", &10i32.to_le_bytes()).unwrap());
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
        "[phase43_valley_convergence] ValleyFrontier proved=6/6 privateHistory=true six_path=6 sram_shared_bytes={shared_bytes}"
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

    // 1. Astronomy + Ocean Tides causal intervention:
    //    Disk-overlap eclipse totality (`lunar_on=1` at step_no=8) drops insolation to 0 while
    //    matched sunlit twin (`lunar_on=0`) stays bright AND lunar forcing shifts ocean tidal head
    //    and coastal exchange flux!
    let mut vm_sun = spawn();
    let mut vm_ecl = spawn();
    step_valley(&mut vm_sun, pack_valley_ctrl(false, 8, false, true, true, false), 0, 0);
    step_valley(&mut vm_ecl, pack_valley_ctrl(true, 8, false, true, true, false), 0, 0);
    assert!(vm_sun.read_field::<i32>("obs_insolation", 0).unwrap() >= 200);
    assert_eq!(vm_ecl.read_field::<i32>("obs_insolation", 0).unwrap(), 0);
    assert_eq!(vm_ecl.read_field::<i32>("eclipse_trans_q8", 0).unwrap(), 0);
    assert_eq!(vm_sun.read_field::<i32>("gravity_mm_s2", 0).unwrap(), 9820);
    let tide_solar = vm_sun.read_field::<i32>("obs_ocean_tide", 0).unwrap();
    let tide_lunisolar = vm_ecl.read_field::<i32>("obs_ocean_tide", 0).unwrap();
    assert_ne!(
        tide_lunisolar, tide_solar,
        "Ocean__tidal_head MUST shift causally under lunar tidal forcing"
    );
    let cflux_solar = vm_sun.read_field::<i32>("obs_coastal_flux", 0).unwrap();
    let cflux_lunisolar = vm_ecl.read_field::<i32>("obs_coastal_flux", 0).unwrap();
    assert_ne!(
        cflux_lunisolar, cflux_solar,
        "Ocean__face_exchange coastal flux MUST respond causally to lunar tidal head"
    );

    // 1b. Atmosphere (orographic rain + surface evap) & Geodynamics (sealed vs active volcanic vent
    //     with rain-coupled tephra burial, strictly conserving 12000 water & 200 tephra!):
    let mut vm_sealed = spawn();
    let mut vm_erupt = spawn();
    let mut saw_rain = false;
    let mut saw_evap = false;
    for _ in 0..8 {
        step_valley(&mut vm_sealed, pack_valley_ctrl(false, 8, true, true, true, false), 0, 0);
        step_valley(&mut vm_erupt, pack_valley_ctrl(false, 8, true, true, true, true), 0, 0);
        if vm_erupt.read_field::<i32>("obs_orographic_rain", 0).unwrap() > 0 {
            saw_rain = true;
        }
        if vm_erupt.read_field::<i32>("last_surface_evap", 0).unwrap() > 0 {
            saw_evap = true;
        }
    }
    assert!(saw_rain, "Atmosphere__orographic_rain MUST condense vapour onto headpond");
    assert!(saw_evap, "Atmosphere__surface_evap MUST return race moisture to atmos_vapour");
    assert_eq!(
        vm_sealed.read_field::<i32>("magma_tag", 0).unwrap(),
        200,
        "Sealed volcanic chamber MUST keep all 200 magma_tag un-erupted"
    );
    assert_eq!(vm_sealed.read_field::<i32>("obs_buried_tephra", 0).unwrap(), 0);
    assert!(
        vm_erupt.read_field::<i32>("magma_tag", 0).unwrap() < 200,
        "Active volcanic eruption MUST inject magma_tag into airborne tephra"
    );
    let buried_tephra = vm_erupt.read_field::<i32>("obs_buried_tephra", 0).unwrap();
    assert!(
        buried_tephra > 0,
        "Rain-coupled Geodynamics__ash_bury MUST record buried_tag stratigraphy"
    );

    // 2. M9 Hydrology + Mill Hydraulics causal intervention:
    //    - Impounded shut weir (`restriction_mode=1`): trapped standing water (`16` stock, `0 in / 0 out`)
    //      builds genuine physical stagnation, tannin, and surface film (`rpm=0, flow_speed=0`).
    //    - Constant active throughflow (`gate_open=false, feed=8/tick, restriction_mode=0`):
    //      steady `8 in / 8 out` of stock `16` has `rpm=256`, `flow_speed > 0`, and `stagnation == 0`
    //      (active throughflow is NEVER misclassified as stagnant!).
    //    - Wide open riffle (`gate_open=true, feed=32/tick, restriction_mode=0`):
    //      `rpm=1024`, >3x flour vs low gate, `stagnation == 0`, `surface_film == 0`!
    let mut vm_impounded = spawn();
    let mut vm_low_flow = spawn();
    let mut vm_riff = spawn();
    let ctrl_impounded = pack_valley_ctrl_full(false, 8, false, true, true, false, 1, 0, 1, false);
    let ctrl_low_flow = pack_valley_ctrl_full(false, 8, false, true, true, false, 2, 0, 0, false);
    let ctrl_riff = pack_valley_ctrl_full(false, 8, true, true, true, false, 0, 0, 0, false);
    for _ in 0..10 {
        step_valley(&mut vm_impounded, ctrl_impounded, 0, 0);
        step_valley(&mut vm_low_flow, ctrl_low_flow, 0, 0);
        step_valley(&mut vm_riff, ctrl_riff, 0, 0);
    }
    assert_eq!(vm_impounded.read_field::<i32>("obs_rpm_q8", 0).unwrap(), 0);
    assert_eq!(vm_impounded.read_field::<i32>("obs_flow_speed", 0).unwrap(), 0);
    assert_eq!(vm_low_flow.read_field::<i32>("obs_rpm_q8", 0).unwrap(), 256);
    assert_eq!(vm_low_flow.read_field::<i32>("creek_stagnation", 0).unwrap(), 0);
    assert_eq!(vm_low_flow.read_field::<i32>("creek_surface_film", 0).unwrap(), 0);
    assert!(vm_low_flow.read_field::<i32>("obs_flow_speed", 0).unwrap() > 0);
    assert_eq!(vm_riff.read_field::<i32>("obs_rpm_q8", 0).unwrap(), 1024);
    assert!(
        vm_riff.read_field::<i32>("obs_flour_g", 0).unwrap()
            > vm_low_flow.read_field::<i32>("obs_flour_g", 0).unwrap() * 3
    );
    assert!(vm_impounded.read_field::<i32>("creek_stagnation", 0).unwrap() >= 8);
    assert_eq!(vm_riff.read_field::<i32>("creek_stagnation", 0).unwrap(), 0);
    assert!(
        vm_impounded.read_field::<i32>("obs_tannin", 0).unwrap()
            > vm_riff.read_field::<i32>("obs_tannin", 0).unwrap()
    );
    assert!(vm_impounded.read_field::<i32>("creek_surface_film", 0).unwrap() > 0);
    assert_eq!(vm_riff.read_field::<i32>("creek_surface_film", 0).unwrap(), 0);
    assert_ne!(
        vm_impounded.read_field::<i32>("creek_shore_grade", 0).unwrap(),
        vm_riff.read_field::<i32>("creek_shore_grade", 0).unwrap()
    );
    assert!(vm_riff.read_field::<i32>("obs_crown_dna", 0).unwrap() != 0);

    // 3. All 5 Cultural & Knowledge Wings (`Knowledge`, `Library3D`, `Museum3D`, `Gallery2D`, `Games3D`):
    let mut vm_cul = spawn();
    let ctrl_cc0_front = pack_valley_ctrl(false, 8, true, true, true, false);
    let ctrl_unlic_back = pack_valley_ctrl(false, 8, true, false, false, false);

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
        "[phase43_valley_convergence] ALL 13 std modules causally verified: eclipse=0/256, tide={tide_solar}->{tide_lunisolar}, buried_tephra={buried_tephra}, mill_rpm=256->1024, museum_wave={wave_cc0}, lights_out_bits={}, sokoban_mask={soko_before}->{soko_after}",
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

#[test]
fn valley_frontier_live_wrela_spatial_cli_check() {
    let wrela_bin = env!("CARGO_BIN_EXE_wrela");
    let oracle_s = oracle_path().to_str().unwrap().to_string();
    let val_s = valley_path().to_str().unwrap().to_string();
    let out = Command::new(wrela_bin)
        .args([
            "spatial",
            "--check",
            &val_s,
            "--ticks",
            "16",
            "--islands",
            "8",
            "--workers",
            "4",
            "--oracle",
            &oracle_s,
        ])
        .output()
        .expect("spawn wrela spatial --check ValleyFrontier.Wrela");
    assert!(
        out.status.success(),
        "wrela spatial --check ValleyFrontier failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let j: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let r = &j["deterministic_receipt"];
    assert_eq!(j["status"], "ok", "{j}");
    assert_eq!(r["world"], "ValleyFrontier", "{r}");
    assert_eq!(r["parir_verified"], true, "{r}");
    assert_eq!(r["pi5_envelope"]["valid"], true, "{r}");
    assert_eq!(r["spatial_os"]["torn_cold_restore_bit_exact"], true, "{r}");
    assert_eq!(r["spatial_os"]["stale_epoch_rejected"], true, "{r}");
    assert_eq!(r["spatial_os"]["double_corrupt_rejected"], true, "{r}");
    assert_eq!(r["archipelago_cow"]["zero_bleed_verified"], true, "{r}");
    assert_eq!(r["archipelago_cow"]["standalone_parity_bit_exact"], true, "{r}");
    assert_eq!(r["parareal"]["bit_exact"], true, "{r}");
    assert_eq!(r["parareal"]["runtime_jit_compiles"], 0, "{r}");
    assert_eq!(r["chunk_pager"]["sleep_roundtrip_verified"], true, "{r}");
    assert_eq!(r["chunk_pager"]["tamper_rejected"], true, "{r}");
    assert_eq!(r["gutenberg_pack"]["ram_bounded"], true, "{r}");
    assert_eq!(r["gutenberg_pack"]["open_read_verified"], true, "{r}");
    assert_eq!(r["gutenberg_pack"]["zone15_isolated"], true, "{r}");
    assert_eq!(r["experiment_ledger"]["roundtrip_verified"], true, "{r}");
    assert_eq!(r["experiment_ledger"]["tamper_rejected"], true, "{r}");
    println!(
        "[phase43_valley_convergence] wrela spatial --check ValleyFrontier PASS: state_bytes={} wasm_bytes={} hash={}",
        r["state_bytes"], r["wasm_bytes"], r["spatial_os"]["final_state_hash"]
    );
}

fn encode_arc_booth_probe_packet(probe_x: u8) -> SensoryPacket {
    // Strictly physical 8-switch push-pull sensory encoding (ZERO rule IDs, ZERO hand-engineered
    // polynomial/XOR cross terms — the 3.25M-param 3-layer nonlinear SSM+MoE backbone must learn
    // both Lights-Out+Rule-90 and Degree-3 cubic interactions strictly from Sense__sensorium!).
    let mut pkt = SensoryPacket::default();
    for b in 0..8usize {
        let on = ((probe_x >> b) & 1) != 0;
        pkt.ray_features[2 * b] = if on { 2400 } else { -2400 };
        pkt.ray_features[2 * b + 1] = if on { -2400 } else { 2400 };
    }
    pkt
}

fn encode_arc_frame_tokens(frame_byte: u8) -> [u16; 3] {
    [
        16 + u16::from(frame_byte & 0x0f),
        32 + u16::from((frame_byte >> 4) & 0x0f),
        TOK_EOS,
    ]
}

fn train_arc_booth_resident(
    resident: &mut BlanketEnforcedResident,
    train_pairs: &[(u8, u8)],
) {
    // 100% identical Awake -> Sleep -> Awake training loop for Sighted Booth 0, Sighted Booth 1,
    // and Physical `.Wrela` Stone-Wall Occluded Booth 3 (Directive §13: zero control-specific branches!).
    // 1. Awake acquisition: experience training probes & record episodes into EpisodicSemanticMemory.
    for round in 0..2usize {
        let record_sleep = round == 0;
        for step_i in 0..train_pairs.len() {
            let idx = (step_i * 73 + round * 41) % train_pairs.len();
            let (x, visible_frame) = train_pairs[idx];
            let pkt = encode_arc_booth_probe_packet(x);
            let tgt = encode_arc_frame_tokens(visible_frame);
            let _ = resident.run_utterance_episode(&[pkt], TOK_BOS, &tgt, 1536, record_sleep);
        }
    }
    // 2. Sleep Integer-Muon BPTT: train deep 3-layer SSM + Top-2 MoE representations.
    let n_ep = resident.memory.replay_episodes.len();
    let batch = n_ep.clamp(1, 32);
    let max_ep = n_ep.clamp(1, 192);
    for ep in 0..6usize {
        let lr = if ep < 2 { 3 } else if ep < 4 { 2 } else { 1 };
        let _ = resident.sleep_bptt_epoch(lr, batch, max_ep);
    }
    // 3. Post-sleep awake Online E-Prop consolidation: align readout to consolidated deep features.
    for round in 0..3usize {
        let lr = if round == 0 {
            1024
        } else if round == 1 {
            768
        } else {
            512
        };
        for step_i in 0..train_pairs.len() {
            let idx = (step_i * 73 + (round + 2) * 41) % train_pairs.len();
            let (x, visible_frame) = train_pairs[idx];
            let pkt = encode_arc_booth_probe_packet(x);
            let tgt = encode_arc_frame_tokens(visible_frame);
            let _ = resident.run_utterance_episode(&[pkt], TOK_BOS, &tgt, lr, false);
        }
    }
}

fn eval_arc_booth_resident(
    resident: &mut BlanketEnforcedResident,
    eval_pairs: &[(u8, u8)],
) -> (usize, usize) {
    // 100% identical strict zero-learning free-running eval loop for ALL residents (Sighted 0,
    // Sighted 1, Physical `.Wrela` Occluded 3, and Untrained)!
    let mut exact_byte_hits = 0usize;
    for &(x, true_frame) in eval_pairs {
        let pkt = encode_arc_booth_probe_packet(x);
        let tgt = encode_arc_frame_tokens(true_frame);
        let out = resident.run_utterance_episode(&[pkt], TOK_BOS, &tgt, 0, false);
        if out.predicted_tokens.len() >= 3
            && out.predicted_tokens[0] == tgt[0]
            && out.predicted_tokens[1] == tgt[1]
            && out.predicted_tokens[2] == TOK_EOS
        {
            exact_byte_hits += 1;
        }
    }
    (exact_byte_hits, eval_pairs.len())
}

#[test]
fn phase41_arc_booth_wasm_drives_3m_agent_mind_v2_unseen_rules_vs_occluded_and_untrained() {
    // 1. Compile REAL unmodified `cartridges/bench_v2/phase41_arc_booth.Wrela` via Lean wrela-oracle
    //    into Wasmtime (ZERO Rust mini-worlds, ZERO re-implemented booth rules!).
    let mut w = worker();
    let linked = w
        .link_file(&arc_booth_path(), ARC_BOOTH_WORLD.as_bytes())
        .unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let abi = w.request(Operation::Inspect, &linked.artifact, "abi").unwrap();
    let wasm = w.request(Operation::Inspect, &linked.artifact, "wasm").unwrap();
    assert!(abi.accepted && wasm.accepted);
    let manifest = CartridgeManifest::parse(&abi.metadata).unwrap();
    let mut vm = WrelaHost::with_layout(manifest.layout().into())
        .unwrap()
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, manifest)
        .unwrap();

    // 2. Step compiled `phase41_arc_booth.Wrela` through all 420 ticks, asserting 0 mJ energy
    //    drift on every tick and harvesting ALL 256 Stage-3 `(probe_x, visible_frame)` pairs
    //    STRICTLY from `@sensorium` (`Sense__sensorium[a]`, NEVER reading `@world` `canvas_frame`).
    let mut observed_by_agent: [Vec<(u8, u8)>; 4] = Default::default();
    for tick in 1..=420usize {
        let mut pre_stage = [0i32; 4];
        let mut pre_probe = [0u8; 4];
        for a in 0..4 {
            pre_stage[a] = vm.read_field::<i32>("Mind__stage", a).unwrap();
            pre_probe[a] = (vm.read_field::<i32>("Mind__switches", a).unwrap() & 255) as u8;
        }
        vm.step_v2(u64::MAX).unwrap();
        for a in 0..4 {
            let res = vm.read_field::<i32>("energy_reserve", a).unwrap();
            let ht = vm.read_field::<i32>("heat_mj", a).unwrap();
            assert_eq!(
                res + ht,
                1024,
                "phase41_arc_booth energy conservation drift for agent {a} at tick {tick}"
            );
            let pkt: [i16; 24] = vm.read_field("Sense__sensorium", a).unwrap();
            let valid = pkt[14] != 0;
            let visible_frame = (pkt[0] as i32 & 255) as u8;
            if pre_stage[a] == 3 && valid {
                observed_by_agent[a].push((pre_probe[a], visible_frame));
            }
        }
    }

    // Verify full 256-probe Stage-3 coverage strictly via `@sensorium`, and confirm physical
    // stone-wall occlusion on Agent 3 (`occlude_agent3() == 1` -> `Sense__sensorium[3]` == 0!).
    for a in 0..4 {
        assert_eq!(
            observed_by_agent[a].len(),
            256,
            "Agent {a} must observe all 256 Stage-3 probes via Sense__sensorium"
        );
    }
    assert!(
        observed_by_agent[3].iter().all(|&(_, f)| f == 0),
        "Physical `.Wrela` stone-wall occluded Agent 3 MUST emit 0 on Sense__sensorium[3]"
    );

    // 3. Strictly disjoint, bit-balanced split over all 256 Stage-3 probes:
    //    Hold out the 4 upper-nibble combinations `hi in {3, 6, 9, 12}` (`((hi & 3) ^ (hi >> 2)) == 3`),
    //    giving 192 training probes and 64 strictly held-out unseen probes where every single bit
    //    `b0..b7` (including bit 7 in Booth 1's cubic `u*v*w` term!) is 50/50 balanced across train
    //    with zero spurious correlation between bit 6 and bit 7!
    let is_heldout = |x: u8| -> bool {
        let hi = x >> 4;
        ((hi & 3) ^ (hi >> 2)) == 3
    };
    let split_obs = |obs: &[(u8, u8)]| -> (Vec<(u8, u8)>, Vec<(u8, u8)>) {
        let train = obs.iter().copied().filter(|&(x, _)| !is_heldout(x)).collect();
        let eval = obs.iter().copied().filter(|&(x, _)| is_heldout(x)).collect();
        (train, eval)
    };
    let (train_b0, eval_b0) = split_obs(&observed_by_agent[0]);
    let (train_b1, eval_b1) = split_obs(&observed_by_agent[1]);
    let (train_b3_occ, _) = split_obs(&observed_by_agent[3]);
    assert_eq!(train_b0.len(), 192);
    assert_eq!(eval_b0.len(), 64);
    assert_eq!(train_b1.len(), 192);
    assert_eq!(eval_b1.len(), 64);
    assert_eq!(train_b3_occ.len(), 192);

    // 4. Spawn genuine 3,252,500-param `AgentMindV2` (`BlanketEnforcedResident`) instances for
    //    Sighted Booth 0 (Lights-Out + Rule-90), Sighted Booth 1 (Degree-3 Cubic), Physical
    //    `.Wrela` Stone-Wall Occluded Booth 3, and Untrained Control — ALL running identical code!
    let mut mind_b0 = BlanketEnforcedResident::new(0, MindConfig::default_verified(4101), 10_000_000);
    let mut mind_b1 = BlanketEnforcedResident::new(1, MindConfig::default_verified(4102), 10_000_000);
    let mut mind_occ = BlanketEnforcedResident::new(3, MindConfig::default_verified(4101), 10_000_000);
    let mut mind_untrained =
        BlanketEnforcedResident::new(9, MindConfig::default_verified(4101), 10_000_000);
    assert_eq!(mind_b0.accounting().total_learned_params, 3_252_500);
    assert_eq!(mind_b1.accounting().total_learned_params, 3_252_500);

    train_arc_booth_resident(&mut mind_b0, &train_b0);
    train_arc_booth_resident(&mut mind_b1, &train_b1);
    train_arc_booth_resident(&mut mind_occ, &train_b3_occ);

    // Evaluate all 4 on strictly held-out unseen probes (`hi in {3, 6, 9, 12}`)!
    // Note: Agent 3's hidden physical rule (`secret_rule_mut() == 0`) equals Booth 0's generator!
    let (hits_b0, total_b0) = eval_arc_booth_resident(&mut mind_b0, &eval_b0);
    let (hits_b1, total_b1) = eval_arc_booth_resident(&mut mind_b1, &eval_b1);
    let (hits_occ, total_occ) = eval_arc_booth_resident(&mut mind_occ, &eval_b0);
    let (hits_unt0, total_unt0) = eval_arc_booth_resident(&mut mind_untrained, &eval_b0);
    let (hits_unt1, total_unt1) = eval_arc_booth_resident(&mut mind_untrained, &eval_b1);

    println!(
        "[phase43_valley_convergence] phase41_arc_booth.Wrela x 3.25M AgentMindV2 unseen (hi in {{3,6,9,12}}): \
         Booth0(LightsOut+R90)={hits_b0}/{total_b0}, Booth1(Degree3Cubic)={hits_b1}/{total_b1}, \
         OccludedBooth3(WrelaStoneWall)={hits_occ}/{total_occ}, \
         Untrained(B0={hits_unt0}/{total_unt0}, B1={hits_unt1}/{total_unt1}), \
         params={}, energy_b0_mj={}",
        mind_b0.accounting().total_learned_params,
        mind_b0.total_energy_spent_mj
    );

    assert!(
        hits_b0 >= 56,
        "Sighted 3.25M AgentMindV2 on compiled Booth 0 MUST generalize to unseen probes: {hits_b0}/{total_b0}"
    );
    assert!(
        hits_b1 >= 56,
        "Sighted 3.25M AgentMindV2 on compiled Booth 1 (degree-3 cubic) MUST generalize to unseen probes: {hits_b1}/{total_b1}"
    );
    assert!(
        hits_occ <= 4,
        "Physical `.Wrela` stone-wall occluded Agent 3 MUST fail unseen recovery: {hits_occ}/{total_occ}"
    );
    assert!(
        hits_unt0 <= 4 && hits_unt1 <= 4,
        "Untrained 3.25M AgentMindV2 MUST fail unseen recovery: B0={hits_unt0}/{total_unt0}, B1={hits_unt1}/{total_unt1}"
    );
}

#[test]
fn valley_frontier_p0_dry_twin_rewet_dye_flush_and_dilute_sediment_regressions() {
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

    // (A) Exact #313 Dry-Twin Regression:
    //     env_ctrl = 912 every tick (cmd=arg=0), race dries out cleanly, fork at tick 500
    //     into 912 vs 784 on tick 501 -> spring=pond=channel=race=q_gate=rpm=flow_speed=0 in BOTH,
    //     obs_packet lane 15 (creek_flow_speed) == 0 in BOTH, and all 24 obs_packet lanes are
    //     BIT-IDENTICAL while only obs_gate_handle differs (1 vs 0)!
    assert_eq!(pack_valley_ctrl(false, 8, true, true, true, false), 912);
    assert_eq!(pack_valley_ctrl(false, 8, false, true, true, false), 784);
    let mut vm_dry = spawn();
    for _ in 0..500 {
        step_valley(&mut vm_dry, 912, 0, 0);
    }
    assert_eq!(vm_dry.read_field::<i32>("spring_water", 0).unwrap(), 0);
    assert_eq!(vm_dry.read_field::<i32>("headpond_water", 0).unwrap(), 0);
    assert_eq!(vm_dry.read_field::<i32>("channel_water", 0).unwrap(), 0);
    assert_eq!(vm_dry.read_field::<i32>("race_water", 0).unwrap(), 0);

    let fork_state = vm_dry.state().to_vec();
    let mut vm_912 = spawn();
    let mut vm_784 = spawn();
    vm_912.state_mut().copy_from_slice(&fork_state);
    vm_784.state_mut().copy_from_slice(&fork_state);
    step_valley(&mut vm_912, 912, 0, 0);
    step_valley(&mut vm_784, 784, 0, 0);

    for (label, vm) in [("dry_912", &vm_912), ("dry_784", &vm_784)] {
        for field in [
            "spring_water",
            "headpond_water",
            "channel_water",
            "race_water",
            "last_gate_flow",
            "wheel_rpm_q8",
            "creek_flow_speed",
            "creek_stagnation",
            "creek_tannin",
            "creek_surface_film",
            "obs_rpm_q8",
            "obs_flow_speed",
            "obs_stagnation",
            "obs_tannin",
            "obs_surface_film",
        ] {
            assert_eq!(
                vm.read_field::<i32>(field, 0).unwrap(),
                0,
                "{label}: {field} MUST be 0 when dry (zero phantom cues!)"
            );
        }
        let pkt: [i16; 24] = vm.read_field("obs_packet", 0).unwrap();
        assert_eq!(pkt[15], 0, "{label}: obs_packet lane 15 (creek_flow_speed) MUST be 0 when dry");
    }
    let pkt_912: [i16; 24] = vm_912.read_field("obs_packet", 0).unwrap();
    let pkt_784: [i16; 24] = vm_784.read_field("obs_packet", 0).unwrap();
    assert_eq!(pkt_912, pkt_784, "Dry twin obs_packet MUST be bit-identical across all 24 lanes");
    assert_eq!(vm_912.read_field::<i32>("obs_gate_handle", 0).unwrap(), 1);
    assert_eq!(vm_784.read_field::<i32>("obs_gate_handle", 0).unwrap(), 0);
    assert_eq!(
        vm_912.read_field::<i32>("obs_flour_g", 0).unwrap(),
        vm_784.read_field::<i32>("obs_flour_g", 0).unwrap()
    );

    // (B) Drought Dry-Out -> Rewet -> Changed Gate -> Lagged Dye Arrival & Flush:
    let mut vm_cycle = spawn();
    let ctrl_drought = pack_valley_ctrl_full(false, 8, true, true, true, false, 1, 0, 0, false);
    let ctrl_rewet_wide = pack_valley_ctrl_full(false, 8, true, true, true, false, 0, 0, 0, false);
    let ctrl_shut = pack_valley_ctrl_full(false, 8, true, true, true, false, 1, 0, 1, false);
    // Dry out headpond+race via spring drought (64 ticks allows initial moisture rain to clear)
    // while strictly conserving spring_water == 11456!
    for _ in 0..64 {
        step_valley(&mut vm_cycle, ctrl_drought, 0, 0);
    }
    assert_eq!(vm_cycle.read_field::<i32>("spring_water", 0).unwrap(), 11_456);
    assert_eq!(vm_cycle.read_field::<i32>("headpond_water", 0).unwrap(), 0);
    assert_eq!(vm_cycle.read_field::<i32>("race_water", 0).unwrap(), 0);
    assert_eq!(vm_cycle.read_field::<i32>("obs_rpm_q8", 0).unwrap(), 0);
    assert_eq!(vm_cycle.read_field::<i32>("obs_flow_speed", 0).unwrap(), 0);
    let flour_at_dry = vm_cycle.read_field::<i32>("obs_flour_g", 0).unwrap();
    step_valley(&mut vm_cycle, ctrl_drought, 0, 0);
    assert_eq!(
        vm_cycle.read_field::<i32>("obs_flour_g", 0).unwrap(),
        flour_at_dry,
        "Zero phantom flour while dry!"
    );

    // Rewet via spring feed -> race refills, wheel spins back up to 1024 RPM, flour resumes!
    for _ in 0..8 {
        step_valley(&mut vm_cycle, ctrl_rewet_wide, 0, 0);
    }
    assert!(vm_cycle.read_field::<i32>("race_water", 0).unwrap() > 0);
    assert_eq!(vm_cycle.read_field::<i32>("obs_rpm_q8", 0).unwrap(), 1024);
    assert!(vm_cycle.read_field::<i32>("obs_flow_speed", 0).unwrap() > 0);
    assert!(vm_cycle.read_field::<i32>("obs_flour_g", 0).unwrap() > flour_at_dry);

    // Lagged dye arrival & flush (conserved valley_dye_closed == 100):
    step_valley(&mut vm_cycle, ctrl_rewet_wide, 8, 20); // tick t: inject 20 dye into headpond
    assert_eq!(vm_cycle.read_field::<i32>("obs_race_dye", 0).unwrap(), 0);
    assert_eq!(vm_cycle.read_field::<i32>("obs_tailrace_dye", 0).unwrap(), 0);
    step_valley(&mut vm_cycle, ctrl_rewet_wide, 0, 0); // tick t+1: headpond -> channel
    assert_eq!(vm_cycle.read_field::<i32>("obs_race_dye", 0).unwrap(), 0);
    step_valley(&mut vm_cycle, ctrl_rewet_wide, 0, 0); // tick t+2: lagged arrival in race!
    let race_dye_t2 = vm_cycle.read_field::<i32>("obs_race_dye", 0).unwrap();
    assert!(race_dye_t2 > 0, "Lagged dye MUST arrive in race at t+2");
    for _ in 0..6 {
        step_valley(&mut vm_cycle, ctrl_rewet_wide, 0, 0);
    }
    let tail_dye_flushed = vm_cycle.read_field::<i32>("obs_tailrace_dye", 0).unwrap();
    assert!(tail_dye_flushed > 0, "Dye MUST flush downstream into tailrace_dye");

    // Shut valve control: dye injected into impounded headpond MUST NOT arrive in race!
    let mut vm_shut = spawn();
    step_valley(&mut vm_shut, ctrl_shut, 8, 20);
    for _ in 0..10 {
        step_valley(&mut vm_shut, ctrl_shut, 0, 0);
    }
    assert_eq!(vm_shut.read_field::<i32>("obs_race_dye", 0).unwrap(), 0);
    assert_eq!(vm_shut.read_field::<i32>("obs_tailrace_dye", 0).unwrap(), 0);

    // (C) Independent Upstream Storage vs Feed vs Restriction + Irrelevant Cosmetic Banner Flip:
    let mut vm_small_cap = spawn();
    let mut vm_large_cap = spawn();
    let ctrl_small_weir = pack_valley_ctrl_full(false, 8, true, true, true, false, 2, 1, 3, false);
    let ctrl_large_weir = pack_valley_ctrl_full(false, 8, true, true, true, false, 2, 0, 3, false);
    for _ in 0..4 {
        step_valley(&mut vm_small_cap, ctrl_small_weir, 0, 0);
        step_valley(&mut vm_large_cap, ctrl_large_weir, 0, 0);
    }
    assert_ne!(
        vm_small_cap.read_field::<i32>("obs_rpm_q8", 0).unwrap(),
        vm_large_cap.read_field::<i32>("obs_rpm_q8", 0).unwrap(),
        "Independent upstream storage_cap_mode MUST shift head-weir discharge dynamics"
    );

    let mut vm_ban0 = spawn();
    let mut vm_ban1 = spawn();
    for _ in 0..6 {
        step_valley(
            &mut vm_ban0,
            pack_valley_ctrl_full(false, 8, true, true, true, false, 0, 0, 0, false),
            0,
            0,
        );
        step_valley(
            &mut vm_ban1,
            pack_valley_ctrl_full(false, 8, true, true, true, false, 0, 0, 0, true),
            0,
            0,
        );
    }
    assert_eq!(vm_ban0.read_field::<i32>("obs_banner_color", 0).unwrap(), 0);
    assert_eq!(vm_ban1.read_field::<i32>("obs_banner_color", 0).unwrap(), 1);
    for field in [
        "spring_water",
        "headpond_water",
        "race_water",
        "wheel_rpm_q8",
        "flour_milled_g",
        "creek_flow_speed",
        "creek_stagnation",
    ] {
        assert_eq!(
            vm_ban0.read_field::<i32>(field, 0).unwrap(),
            vm_ban1.read_field::<i32>(field, 0).unwrap(),
            "Irrelevant cosmetic banner flip MUST have ZERO effect on {field}"
        );
    }

    // (D) Controlled Dilute-Sediment Tracer Regression (`std/world_regions.Wrela` + `phase40_watershed.Wrela`):
    //     Exact #313 counterexample: load=1 in water=16, 2 in / 2 out -> previously floor(1*2/16)=0
    //     pinned forever; bounded Q8 fractional carry + Hydro__share releases 1 exact unit on tick 8!
    let dilute_harness = r#"
import "std/world_regions.Wrela" as Hydro;
world DiluteTracerTest {
  index Cell = fin(2);
  clock fast = @1x;
  field load[Cell] : i32 = 0 @world;
  field sand_credit[Cell] : i32 = 0 @world;
  field sand_out[Cell] : i32 = 0 @world;
  field initialized[Cell] : i32 = 0 @world;
  field tick_no[Cell] : i32 = 0 @world;

  dynamics init_tracer @fast (locality: 0, rewind: none) {
    for c: Cell {
      let id = to_i32(c);
      store load[c] = if initialized[c] == 0 { if id == 0 { 1 } else { 0 } } else { load[c] };
      store initialized[c] = 1;
    }
  }

  dynamics carry_tracer @fast (locality: 0, rewind: none) {
    for c: Cell {
      let id = to_i32(c);
      let due = if id == 0 {
        Hydro__sediment_carry_units(load[c], 2, 16, sand_credit[c])
      } else { 0 };
      let next_sc = if id == 0 {
        Hydro__sediment_carry_next_credit(load[c], 2, 16, sand_credit[c])
      } else { 0 };
      store sand_out[c] = Hydro__share(2, 0, 0, 0, due, 0);
      store sand_credit[c] = next_sc;
    }
  }

  dynamics settle_tracer @fast (locality: 1, rewind: none) {
    for c: Cell {
      let id = to_i32(c);
      let incoming = if id == 1 { sand_out[index_at(c, 0)] } else { 0 };
      let outgoing = if id == 0 { sand_out[c] } else { 0 };
      store load[c] = load[c] + incoming - outgoing;
      store tick_no[c] = tick_no[c] + 1;
    }
  }

  law tracer_mass_closed {
    reduce(+, 0, for c: Cell => load[c]) == 1;
  }
}
"#;
    let d_linked = w
        .link_file(&valley_path(), dilute_harness.as_bytes())
        .unwrap();
    assert!(d_linked.accepted, "{}", d_linked.metadata);
    let mut d_world = World::load_checked(&mut w, &d_linked.artifact).unwrap();
    for tick in 1..=8 {
        let rep = d_world.cross_check(1).unwrap();
        assert_eq!(rep["lawViolation"], false, "dilute tracer mass conserved at tick {tick}");
        let src = d_world.read_field::<i32>("load", 0).unwrap();
        let dst = d_world.read_field::<i32>("load", 1).unwrap();
        assert_eq!(src + dst, 1, "exact conservation at tick {tick}");
        if tick < 8 {
            assert_eq!((src, dst), (1, 0), "fractional carry accumulating at tick {tick}");
        } else {
            assert_eq!(
                (src, dst),
                (0, 1),
                "dilute 1-quantum tracer in 16 water (2 out/tick) MUST release on exact tick 8!"
            );
        }
    }

    // Verify full 64x64 `phase40_watershed.Wrela` compiles and preserves `soil_closed` & `ecology_hydro_bounds`!
    let ws_linked = w
        .link_file(&watershed_path(), WATERSHED_WORLD.as_bytes())
        .unwrap();
    assert!(ws_linked.accepted, "{}", ws_linked.metadata);
    let mut ws_world = World::load_checked(&mut w, &ws_linked.artifact).unwrap();
    let ws_rep = ws_world.cross_check(64).unwrap();
    assert_eq!(
        ws_rep["lawViolation"], false,
        "phase40_watershed.Wrela MUST satisfy soil_closed & ecology_hydro_bounds: {ws_rep}"
    );

    // (E) Exact #319 `bb2b60a0` Quantitative Recurrence & Autonomous `policy -> cmd=9 -> obs` Loop:
    //     initial pond=480, cap_mode=1 (96), low gate (gate_open=false), restr=0,
    //     feed_mode=2 (8/tick) vs feed_mode=0 (32/tick).
    //     Helper reads ALL permitted `@sensorium` fields byte-for-byte for honest pre-divergence audit.
    let read_permitted_sensorium = |vm: &WrelaInstance| -> Vec<i32> {
        let pkt: [i16; 24] = vm.read_field("obs_packet", 0).unwrap();
        let mut v: Vec<i32> = pkt.iter().map(|&x| i32::from(x)).collect();
        for f in [
            "obs_insolation",
            "obs_ocean_tide",
            "obs_coastal_flux",
            "obs_orographic_rain",
            "obs_buried_tephra",
            "obs_rpm_q8",
            "obs_flour_g",
            "obs_flow_speed",
            "obs_stagnation",
            "obs_tannin",
            "obs_surface_film",
            "obs_duff",
            "obs_crown_dna",
            "obs_gate_handle",
            "obs_banner_color",
            "obs_race_dye",
            "obs_tailrace_dye",
            "obs_energy_mj",
            "obs_last_cmd",
            "obs_tick",
        ] {
            v.push(vm.read_field::<i32>(f, 0).unwrap());
        }
        v
    };

    // (E1) Passive (`cmd=0`) & dummy (`cmd=4`) controls: feed=8 vs feed=32 MUST stay 100%
    //      byte-identical across ALL permitted `@sensorium` fields for all 14 ticks!
    for dummy_cmd in [0i32, 4i32] {
        let mut v_f8 = spawn();
        let mut v_f32 = spawn();
        let c_f8 = pack_valley_ctrl_full(false, 8, false, true, true, false, 2, 1, 0, false);
        let c_f32 = pack_valley_ctrl_full(false, 8, false, true, true, false, 0, 1, 0, false);
        for tick in 1..=14 {
            step_valley(&mut v_f8, c_f8, dummy_cmd, 1);
            step_valley(&mut v_f32, c_f32, dummy_cmd, 1);
            assert_eq!(
                read_permitted_sensorium(&v_f8),
                read_permitted_sensorium(&v_f32),
                "Passive/dummy cmd={dummy_cmd} MUST keep complete permitted sensorium identical at tick {tick}"
            );
            assert_eq!(v_f8.read_field::<i32>("obs_rpm_q8", 0).unwrap(), 256);
        }
    }

    // (E2) Repeated paid `cmd=9` pulses under low-rain (sunlit) vs high-rain (eclipse `insol=0`
    //      driving `rain=4` on initial ticks): byte-identical permitted sensorium across first 5+
    //      ticks (`flow=24`, `rpm=768` in BOTH!), then exact drawdown divergence!
    let run_pulse_pair = |lunar_eclipse_rain: bool, cmd_mode: i32| -> (usize, usize, i32) {
        let mut v_f8 = spawn();
        let mut v_f32 = spawn();
        let c_f8 = pack_valley_ctrl_full(
            lunar_eclipse_rain, 8, false, true, true, false, 2, 1, 0, false,
        );
        let c_f32 = pack_valley_ctrl_full(
            lunar_eclipse_rain, 8, false, true, true, false, 0, 1, 0, false,
        );
        let mut first_div_tick = 0usize;
        let mut identical_prefix = 0usize;
        let mut total_rain = 0i32;
        for tick in 1..=14usize {
            step_valley(&mut v_f8, c_f8, cmd_mode, 0);
            step_valley(&mut v_f32, c_f32, cmd_mode, 0);
            total_rain += v_f8.read_field::<i32>("obs_orographic_rain", 0).unwrap();
            let s8 = read_permitted_sensorium(&v_f8);
            let s32 = read_permitted_sensorium(&v_f32);
            if first_div_tick == 0 {
                if s8 == s32 {
                    identical_prefix = tick;
                } else {
                    first_div_tick = tick;
                    // Verify sharp wheel-RPM drop in feed=8 twin vs sustained 768 RPM in feed=32!
                    assert!(
                        v_f8.read_field::<i32>("obs_rpm_q8", 0).unwrap()
                            < v_f32.read_field::<i32>("obs_rpm_q8", 0).unwrap(),
                        "Divergence at tick {tick} must drop feed=8 RPM below feed=32"
                    );
                }
            }
        }
        (identical_prefix, first_div_tick, total_rain)
    };
    let (pre_sun, div_sun, rain_sun) = run_pulse_pair(false, 9);
    let (pre_ecl, div_ecl, rain_ecl) = run_pulse_pair(true, 9);
    assert!(
        pre_ecl >= 5 && div_ecl == pre_ecl + 1 && div_ecl <= 9,
        "Eclipse (lower-rain, evap-suppressed) cmd=9 recurrence: expected >=5 identical prefix ticks then exact divergence, got pre={pre_ecl}, div={div_ecl}"
    );
    assert!(
        rain_sun > rain_ecl && div_sun > div_ecl && pre_sun >= 5,
        "Sunlit evap-recharged rain ({rain_sun} > {rain_ecl}) MUST delay drawdown divergence ({div_sun} > {div_ecl})!"
    );

    // (E3) Autonomous Closed-Loop Reachability (`agent_cmd = -1`, ZERO evaluator scripting!):
    //      Verify `policy -> @actuator mind_intent_cmd (9) -> paid 2 mJ energy tariff -> physical
    //      gate_pulse_test -> @sensorium observation` autonomously separates feed=8 vs feed=32!
    let mut v_auto8 = spawn();
    let mut v_auto32 = spawn();
    let c_auto8 = pack_valley_ctrl_full(false, 8, false, true, true, false, 2, 1, 0, false);
    let c_auto32 = pack_valley_ctrl_full(false, 8, false, true, true, false, 0, 1, 0, false);
    let mut auto_cmd9_count = 0usize;
    let mut auto_div_tick = 0usize;
    for tick in 1..=14usize {
        let e_before = v_auto8.read_field::<i32>("energy_mj", 0).unwrap();
        step_valley(&mut v_auto8, c_auto8, -1, 0);
        step_valley(&mut v_auto32, c_auto32, -1, 0);
        let exec_cmd = v_auto8.read_field::<i32>("obs_last_cmd", 0).unwrap();
        let e_after = v_auto8.read_field::<i32>("energy_mj", 0).unwrap();
        if exec_cmd == 9 {
            auto_cmd9_count += 1;
            assert_eq!(e_before - e_after, 2, "Autonomous policy cmd=9 MUST pay exact 2 mJ!");
        }
        if auto_div_tick == 0 && read_permitted_sensorium(&v_auto8) != read_permitted_sensorium(&v_auto32) {
            auto_div_tick = tick;
        }
    }
    assert!(
        auto_cmd9_count >= 6,
        "Autonomous policy MUST legally select paid cmd=9 without evaluator scripting: count={auto_cmd9_count}"
    );
    assert!(
        auto_div_tick >= 6 && auto_div_tick <= 10,
        "Autonomous policy->cmd=9->obs loop MUST separate feed=8 vs feed=32 at exact drawdown tick: {auto_div_tick}"
    );

    println!(
        "[phase43_valley_convergence] P0 regressions PASS: dry_twin(912 vs 784 lane15=0), rewet_rpm=1024, dye_lag(t+2={race_dye_t2}, tail={tail_dye_flushed}), dilute_tracer_release=tick8, recurrence(sun_div=t{div_sun} rain={rain_sun}, ecl_div=t{div_ecl} rain={rain_ecl}, auto_cmd9={auto_cmd9_count} auto_div=t{auto_div_tick}), watershed_laws=clean"
    );
}
