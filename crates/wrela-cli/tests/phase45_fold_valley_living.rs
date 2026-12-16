//! Phase 45 M18 AC9 Living Civic Watershed Suite (`cartridges/showcase/FoldValleyLiving.Wrela`):
//!   1. `wrela check`, `wrela prove --v2 --require-all --require-integer` (7/7 static proofs:
//!      `water_closed`, `sheet_moisture_closed`, `soil_closed`, `carbon_closed`, `nutrient_closed`,
//!      `board_tokens_closed`, `residents_energy_closed`), `wrela inspect --stage isolation`
//!      (`owners: 3, privateHistory: true, physicalDependencies: false`), 6-path bit-exact
//!      parity (`Typed`, `ParIR`, `AuditWasm`, `Wasmtime`, `WGSL`, `2-step SRAM WGSL`,
//!      `sram_shared_bytes <= 16_384`), BlanketScope telepathy mutant + 6 conservation leak mutants.
//!   2. 2D-Watershed <-> Embodied-Resident Causal Round-Trip + Civic Substrate (`Games3D`,
//!      `SocraticTutor`, `PredLang`, `MoralV2` Layers A-D, `WaveScroll`, peer `1/r^2` speech).
//!   3. Live `wrela spatial --check cartridges/showcase/FoldValleyLiving.Wrela`.
//!   4. Live 3x 3,252,500-param `RealMindDialogueResident` (`AgentMindV2`) embodied social-watershed
//!      test driven strictly via `Sense__sensorium[a]` (`0` conservation drift, `0` upland leak).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use wrela_cli::inspect::WatchPrograms;
use wrela_gpu::{GpuContext, WrelaGpuSession};
use wrela_host::dialogue_channel::{
    AcousticArrival, DialogueResident, Dir3Q14, PerceivedPointing, PhonemeToken,
    PhysicalSensoryTurn, ReceivedAcousticToken, SpeakerPose, Vec3Mm, DEFAULT_TOKEN_INTENSITY_MJ,
};
use wrela_host::real_mind::RealMindDialogueResident;
use wrela_host::{CartridgeManifest, WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

const FOLD_VALLEY_WORLD: &str =
    include_str!("../../../cartridges/showcase/FoldValleyLiving.Wrela");

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fold_valley_path() -> PathBuf {
    root().join("cartridges/showcase/FoldValleyLiving.Wrela")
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

fn pack_valley_cfg(
    bluff_wall_present: bool,
    soundproof_bluff: bool,
    energy_override_mj: Option<u16>,
) -> i32 {
    let e_field: i32 = match energy_override_mj {
        None => 0,
        Some(e) => i32::from(e) + 1,
    };
    i32::from(bluff_wall_present)
        | (i32::from(soundproof_bluff) << 1)
        | ((e_field & 4095) << 2)
}

fn assert_fold_valley_conservation(vm: &WrelaInstance) {
    // 1. water_closed == 320
    let w_sum = vm.read_field::<i32>("reach_water_0", 0).unwrap()
        + vm.read_field::<i32>("reach_water_1", 0).unwrap()
        + vm.read_field::<i32>("reach_water_2", 0).unwrap()
        + vm.read_field::<i32>("reach_water_3", 0).unwrap()
        + vm.read_field::<i32>("reach_water_4", 0).unwrap()
        + vm.read_field::<i32>("basin_vapour", 0).unwrap()
        + vm.read_field::<i32>("basin_pore", 0).unwrap();
    assert_eq!(w_sum, 320, "water_closed drift");

    // 2..5. 2D 8x8 cell laws: sheet_moisture_closed == 1024, soil_closed == 12288,
    //       carbon_closed == 6144, nutrient_closed == 6144
    let mut sheet_sum = 0i32;
    let mut soil_sum = 0i32;
    let mut carbon_sum = 0i32;
    let mut nut_sum = 0i32;
    for c in 0..64 {
        let sw = vm.read_field::<i32>("sheet_water", c).unwrap();
        let so = vm.read_field::<i32>("soil", c).unwrap();
        let wk = vm.read_field::<i32>("wrack_load", c).unwrap();
        let cs = vm.read_field::<i32>("carbon_stock", c).unwrap();
        let bm = vm.read_field::<i32>("biomass", c).unwrap();
        let lt = vm.read_field::<i32>("litter", c).unwrap();
        let nt = vm.read_field::<i32>("nutrient", c).unwrap();
        let fn_ = vm.read_field::<i32>("flora_nutrient", c).unwrap();
        assert!(sw >= 0 && so >= 0 && wk >= 0 && cs >= 0 && bm >= 0 && lt >= 0 && nt >= 0 && fn_ >= 0);
        sheet_sum += sw;
        soil_sum += so + wk;
        carbon_sum += cs + bm + lt;
        nut_sum += nt + fn_;
    }
    assert_eq!(sheet_sum, 1024, "sheet_moisture_closed drift");
    assert_eq!(soil_sum, 12_288, "soil_closed drift");
    assert_eq!(carbon_sum, 6_144, "carbon_closed drift");
    assert_eq!(nut_sum, 6_144, "nutrient_closed drift");

    // 6. board_tokens_closed == 32
    let bs = vm.read_field::<i32>("board_src_tokens", 0).unwrap();
    let bd = vm.read_field::<i32>("board_dst_tokens", 0).unwrap();
    assert!(bs >= 0 && bd >= 0 && bs + bd == 32, "board_tokens_closed drift: {bs}+{bd}");

    // 7. residents_energy_closed == 60000
    let mut e_sum = 0i32;
    for a in 0..3 {
        let re = vm.read_field::<i32>("res_energy_mj", a).unwrap();
        let rr = vm.read_field::<i32>("res_reserve_mj", a).unwrap();
        let rh = vm.read_field::<i32>("res_heat_mj", a).unwrap();
        let ra = vm.read_field::<i32>("res_acoustic_mj", a).unwrap();
        assert!(re >= 0 && rr >= 0 && rh >= 0 && ra >= 0 && re + rr + rh + ra == 20_000);
        e_sum += re + rr + rh + ra;
    }
    assert_eq!(e_sum, 60_000, "residents_energy_closed drift");
}

fn step_fold_valley(
    vm: &mut WrelaInstance,
    cfg: i32,
    cmds: [i32; 3],
    payload: i32,
) {
    assert!(vm.push_channel("valley_cfg", &cfg.to_le_bytes()).unwrap());
    assert!(vm.push_channel("agent_cmd0", &cmds[0].to_le_bytes()).unwrap());
    assert!(vm.push_channel("agent_cmd1", &cmds[1].to_le_bytes()).unwrap());
    assert!(vm.push_channel("agent_cmd2", &cmds[2].to_le_bytes()).unwrap());
    assert!(vm.push_channel("shared_payload", &payload.to_le_bytes()).unwrap());
    vm.step_v2(100_000_000).unwrap();
    assert_fold_valley_conservation(vm);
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
    assert!(shared_bytes <= 16_384, "SRAM exceeded 16 KiB: {shared_bytes}");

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
fn fold_valley_living_prove_six_laws_isolation_six_path_and_negative_mutants() {
    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;

    let wrela_bin = env!("CARGO_BIN_EXE_wrela");
    let oracle_s = oracle_path().to_str().unwrap().to_string();
    let fv_s = fold_valley_path().to_str().unwrap().to_string();

    // 1a. Live `wrela check`
    let chk = Command::new(wrela_bin)
        .args(["check", &fv_s, "--oracle", &oracle_s])
        .output()
        .unwrap();
    assert!(
        chk.status.success(),
        "wrela check FoldValleyLiving failed: {}",
        String::from_utf8_lossy(&chk.stderr)
    );

    // 1b. Live `wrela prove --v2 --require-all --require-integer` (ALL 7/7 static proofs!)
    let prv = Command::new(wrela_bin)
        .args([
            "prove",
            &fv_s,
            "--v2",
            "--require-all",
            "--require-integer",
            "water_closed",
            "--require-integer",
            "sheet_moisture_closed",
            "--require-integer",
            "soil_closed",
            "--require-integer",
            "carbon_closed",
            "--require-integer",
            "nutrient_closed",
            "--require-integer",
            "board_tokens_closed",
            "--require-integer",
            "residents_energy_closed",
            "--oracle",
            &oracle_s,
        ])
        .output()
        .unwrap();
    let prv_out = String::from_utf8_lossy(&prv.stdout);
    assert!(
        prv.status.success(),
        "wrela prove FoldValleyLiving failed:\n{prv_out}\n{}",
        String::from_utf8_lossy(&prv.stderr)
    );
    assert!(
        prv_out.contains("world=FoldValleyLiving proved=7/7 route=v2"),
        "{prv_out}"
    );

    // 1c. Live `wrela inspect --stage isolation` (`owners: 3, privateHistory: true, physicalDependencies: false`)
    let iso = Command::new(wrela_bin)
        .args(["inspect", &fv_s, "--stage", "isolation", "--oracle", &oracle_s])
        .output()
        .unwrap();
    assert!(
        iso.status.success(),
        "wrela inspect isolation failed: {}",
        String::from_utf8_lossy(&iso.stderr)
    );
    let iso_json: serde_json::Value = serde_json::from_slice(&iso.stdout).unwrap();
    assert_eq!(iso_json["owners"], 3, "{iso_json}");
    assert_eq!(iso_json["privateHistory"], true, "{iso_json}");
    assert_eq!(iso_json["physicalDependencies"], false, "{iso_json}");

    // 2. All 6 execution paths (Typed, ParIR, AuditWasm, Wasmtime, WGSL, 2-step SRAM WGSL):
    let linked = w
        .link_file(&fold_valley_path(), FOLD_VALLEY_WORLD.as_bytes())
        .unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let rep = compare_all_six_paths(&mut programs, &mut w, &linked.artifact, 6, &mut gpu);
    assert_eq!(rep["verified"].as_array().unwrap().len(), 6);
    let shared_bytes = rep["sram"]["sharedBytes"].as_u64().unwrap();
    assert!(shared_bytes <= 16_384);

    // 3. BlanketScope telepathy negative mutant (reading @world `reach_water_0` inside `policy blanket(a)`):
    let telepathy_src = FOLD_VALLEY_WORLD.replace(
        "store mind_ticks_seen[a] = mind_ticks_seen[a] + 1;",
        "store mind_ticks_seen[a] = mind_ticks_seen[a] + reach_water_0[agent_basin[a]];",
    );
    assert_ne!(telepathy_src, FOLD_VALLEY_WORLD);
    let tel = w
        .link_file(&fold_valley_path(), telepathy_src.as_bytes())
        .unwrap();
    let tel_rejected = if !tel.accepted {
        true
    } else {
        !w.request(Operation::Check, &tel.artifact, "").unwrap().accepted
    };
    assert!(
        tel_rejected,
        "BlanketScope MUST reject reach_water_0 read inside policy blanket(a)!"
    );

    // 4. Six non-tautological conservation leak mutants MUST trip their exact named laws:
    let water_leak = FOLD_VALLEY_WORLD.replace(
        "store reach_water_1[b] = reach_water_1[b] + fl01;",
        "store reach_water_1[b] = reach_water_1[b];",
    );
    let soil_leak = FOLD_VALLEY_WORLD.replace(
        "store wrack_load[c] = wrack_load[c] + sc;",
        "store wrack_load[c] = wrack_load[c];",
    );
    let carbon_leak = FOLD_VALLEY_WORLD.replace(
        "store biomass[c] = biomass[c] + fx;",
        "store biomass[c] = biomass[c];",
    );
    let nutrient_leak = FOLD_VALLEY_WORLD.replace(
        "store flora_nutrient[c] = flora_nutrient[c] + up;",
        "store flora_nutrient[c] = flora_nutrient[c];",
    );
    let token_leak = FOLD_VALLEY_WORLD.replace(
        "store board_dst_tokens[b] = board_dst_tokens[b] + mv;",
        "store board_dst_tokens[b] = board_dst_tokens[b];",
    );
    let energy_leak = FOLD_VALLEY_WORLD.replace(
        "store res_heat_mj[a] = res_heat_mj[a] + spent;",
        "store res_heat_mj[a] = res_heat_mj[a];",
    );
    for (label, mutated, expected_law) in [
        ("water_leak", water_leak, "water_closed"),
        ("soil_leak", soil_leak, "soil_closed"),
        ("carbon_leak", carbon_leak, "carbon_closed"),
        ("nutrient_leak", nutrient_leak, "nutrient_closed"),
        ("token_leak", token_leak, "board_tokens_closed"),
        ("energy_leak", energy_leak, "residents_energy_closed"),
    ] {
        assert_ne!(mutated, FOLD_VALLEY_WORLD);
        let ml = w
            .link_file(&fold_valley_path(), mutated.as_bytes())
            .unwrap();
        assert!(ml.accepted, "{}", ml.metadata);
        let mut world = World::load_checked(&mut w, &ml.artifact).unwrap();
        let cfg = pack_valley_cfg(true, false, None);
        // Tick 1: Agent 0 walks east to (2,3) & Agent 1 moves board token; Tick 2: Agent 0 breaches berm; Tick 3: wave flows!
        for (c0, c1) in [(2i32, 9i32), (5i32, 0i32), (0i32, 0i32)] {
            assert!(world.push_channel("valley_cfg", &cfg.to_le_bytes()).unwrap());
            assert!(world.push_channel("agent_cmd0", &c0.to_le_bytes()).unwrap());
            assert!(world.push_channel("agent_cmd1", &c1.to_le_bytes()).unwrap());
            assert!(world.push_channel("agent_cmd2", &0i32.to_le_bytes()).unwrap());
            assert!(world.push_channel("shared_payload", &0i32.to_le_bytes()).unwrap());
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
        "[phase45_fold_valley_living] FoldValleyLiving proved=7/7 owners=3 privateHistory=true six_path=6 sram_shared_bytes={shared_bytes}"
    );
}

#[test]
fn fold_valley_living_2d_watershed_embodied_resident_causal_roundtrip_peer_speech_and_wavescroll() {
    let mut w = worker();
    let linked = w
        .link_file(&fold_valley_path(), FOLD_VALLEY_WORLD.as_bytes())
        .unwrap();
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

    let mut vm = spawn();
    let cfg_bluff = pack_valley_cfg(true, false, None);
    let cfg_soundproof = pack_valley_cfg(true, true, None);
    let cfg_open = pack_valley_cfg(false, false, None);

    // Helper: assert dry upland ridge Agent 2 at (2,0) sees ZERO hydrological leakage!
    let assert_upland_zero_leak = |vm: &WrelaInstance, phase: &str| {
        assert_eq!(vm.read_field::<i32>("obs_cell_x", 2).unwrap(), 2, "{phase}");
        assert_eq!(vm.read_field::<i32>("obs_cell_z", 2).unwrap(), 0, "{phase}");
        assert_eq!(vm.read_field::<i32>("obs_local_water", 2).unwrap(), 0, "{phase}");
        assert_eq!(vm.read_field::<i32>("obs_local_flow", 2).unwrap(), 0, "{phase}");
        assert_eq!(vm.read_field::<i32>("obs_local_stagnation", 2).unwrap(), 0, "{phase}");
        assert_eq!(vm.read_field::<i32>("obs_local_tannin", 2).unwrap(), 0, "{phase}");
        assert_eq!(vm.read_field::<i32>("obs_local_film", 2).unwrap(), 0, "{phase}");
        assert_eq!(vm.read_field::<i32>("obs_local_wrack", 2).unwrap(), 0, "{phase}");
    };

    // 1. Pre-breach stagnation accumulation at impounded cell (2,3); dry bank (1,3) builds conifer duff!
    for _ in 0..6 {
        step_fold_valley(&mut vm, cfg_bluff, [0, 0, 0], 0);
        assert_upland_zero_leak(&vm, "pre_breach");
    }
    let bank_duff = vm.read_field::<i32>("obs_local_duff", 0).unwrap();
    let ridge_duff = vm.read_field::<i32>("obs_local_duff", 2).unwrap();
    assert!(bank_duff > 16 && ridge_duff > 16, "Dry conifer bank/ridge must accumulate duff: {bank_duff}, {ridge_duff}");
    // Negative proximity control: Agent 0 at (1,3) trying to breach berm (cmd=5) MUST fail closed!
    step_fold_valley(&mut vm, cfg_bluff, [5, 0, 0], 0);
    assert_eq!(
        vm.read_field::<i32>("berm_breached", 0).unwrap(),
        0,
        "Non-colocated Agent 0 at (1,3) MUST NOT breach berm at (2,3)!"
    );
    assert_eq!(vm.read_field::<i32>("obs_local_water", 1).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_local_wrack", 1).unwrap(), 0);

    // 2. Agent 0 walks east (cmd=2, paid 2 mJ) onto stagnant impounded cell (2,3),
    //    sensing committed stagnation_ticks, dissolved_tannin, surface_film via @sensorium
    //    (submerged pool bed clears dry duff to 0 while bank/ridge retain thick duff)!
    let e0_before_walk = vm.read_field::<i32>("res_energy_mj", 0).unwrap();
    step_fold_valley(&mut vm, cfg_bluff, [2, 0, 0], 0);
    assert_eq!(vm.read_field::<i32>("res_energy_mj", 0).unwrap(), e0_before_walk - 2);
    assert_eq!(vm.read_field::<i32>("obs_cell_x", 0).unwrap(), 2);
    assert_eq!(vm.read_field::<i32>("obs_cell_z", 0).unwrap(), 3);

    let pkt0: [i16; 24] = vm.read_field("Sense__sensorium", 0).unwrap();
    let stag_before = vm.read_field::<i32>("obs_local_stagnation", 0).unwrap();
    let tan_before = vm.read_field::<i32>("obs_local_tannin", 0).unwrap();
    let film_before = vm.read_field::<i32>("obs_local_film", 0).unwrap();
    let pool_duff = vm.read_field::<i32>("obs_local_duff", 0).unwrap();
    assert_eq!(i32::from(pkt0[10]), 240);
    assert_eq!(i32::from(pkt0[12]), stag_before);
    assert_eq!(i32::from(pkt0[13]), tan_before);
    assert_eq!(i32::from(pkt0[15]), pool_duff);
    assert!(stag_before >= 7, "stagnation must accumulate behind intact berm: {stag_before}");
    assert!(tan_before > 0, "tannin must leach during impoundment: {tan_before}");
    assert!(film_before > 0, "surface film must form on stagnant pool: {film_before}");
    assert!(bank_duff > pool_duff, "dry bank duff ({bank_duff}) must exceed submerged pool bed ({pool_duff})");
    assert_eq!(
        vm.read_field::<i32>("mind_intent_cmd", 0).unwrap(),
        5,
        "BlanketScope policy on Agent 0 must select berm breach (cmd=5) upon sensing stagnation"
    );

    // 3. Agent 0 executes paid physical berm breach (cmd=5, pays 5 mJ) at (2,3)!
    //    Verify lagged 2D flood-wave propagation:
    //      breach tick (t+0): water leaves (2,3)->(3,3); downstream Agent 1 at (5,3) still dry!
    //      tick t+1: wave reaches (4,3); Agent 1 at (5,3) still dry!
    //      tick t+2: flood wave & entrained wrack_load PHYSICALLY ARRIVE at Agent 1 (5,3)!
    let e0_before_breach = vm.read_field::<i32>("res_energy_mj", 0).unwrap();
    step_fold_valley(&mut vm, cfg_bluff, [5, 0, 0], 0);
    assert_eq!(vm.read_field::<i32>("res_energy_mj", 0).unwrap(), e0_before_breach - 5);
    assert_eq!(vm.read_field::<i32>("berm_breached", 0).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("obs_local_water", 1).unwrap(), 0, "t+0: wave has not reached (5,3) yet");
    assert_upland_zero_leak(&vm, "breach_t0");

    step_fold_valley(&mut vm, cfg_bluff, [0, 0, 0], 0);
    assert_eq!(vm.read_field::<i32>("obs_local_water", 1).unwrap(), 0, "t+1: wave is at (4,3), not (5,3) yet");
    assert_upland_zero_leak(&vm, "breach_t1");

    step_fold_valley(&mut vm, cfg_bluff, [0, 0, 0], 0);
    let a1_water = vm.read_field::<i32>("obs_local_water", 1).unwrap();
    let a1_flow = vm.read_field::<i32>("obs_local_flow", 1).unwrap();
    let a1_wrack = vm.read_field::<i32>("obs_local_wrack", 1).unwrap();
    let pkt1: [i16; 24] = vm.read_field("Sense__sensorium", 1).unwrap();
    assert!(a1_water > 0 && i32::from(pkt1[10]) == a1_water, "t+2: flood wave MUST arrive at Agent 1 (5,3)!");
    assert!(a1_flow > 0 && i32::from(pkt1[11]) == a1_flow, "t+2: positive committed flow at Agent 1!");
    assert!(a1_wrack > 0 && i32::from(pkt1[16]) == a1_wrack, "t+2: entrained wrack_load MUST arrive at Agent 1!");
    assert_upland_zero_leak(&vm, "breach_t2");

    // Step 3 more ticks: verify Agent 0's cell (2,3) flushed stagnation, tannin, and surface film!
    for _ in 0..3 {
        step_fold_valley(&mut vm, cfg_bluff, [0, 0, 0], 0);
        assert_upland_zero_leak(&vm, "post_flush");
    }
    let stag_after = vm.read_field::<i32>("obs_local_stagnation", 0).unwrap();
    let tan_after = vm.read_field::<i32>("obs_local_tannin", 0).unwrap();
    let film_after = vm.read_field::<i32>("obs_local_film", 0).unwrap();
    assert!(stag_after < stag_before, "berm breach MUST flush stagnation: {stag_before} -> {stag_after}");
    assert!(tan_after < tan_before, "berm breach MUST flush tannin: {tan_before} -> {tan_after}");
    assert_eq!(film_after, 0, "berm breach MUST clear surface film");

    // Verify 2D sheet-moisture Conduction flux spread onto 2D neighbors of cell (2,3) (idx 26)!
    assert!(vm.read_field::<i32>("sheet_water", 26).unwrap() < 1024);
    assert!(vm.read_field::<i32>("sheet_water", 27).unwrap() > 0);
    assert!(vm.read_field::<i32>("sheet_water", 18).unwrap() > 0);

    // 4. Peer 1/r^2 speech across the valley & SDF stone bluff + SocraticTutor + MoralV2 Layers A-C:
    //    Agent 0 at (2,3) speaks 0x4242 -> Agent 1 at (5,3) hears clearly (111 uJ, sees_spk=1) and
    //    triggers Socratic contradiction chord + eyewitness-verified MoralV2 gate;
    //    Agent 2 at (2,0) behind bluff is visually occluded (sees_spk=0), muffled 88 uJ (stone)
    //    and SILENT 0 uJ under soundproof bluff -> 0 Socratic chord & symmetric anti-mob damping!
    let e0_before_spk = vm.read_field::<i32>("res_energy_mj", 0).unwrap();
    step_fold_valley(&mut vm, cfg_bluff, [6, 0, 0], 0x4242);
    assert_eq!(vm.read_field::<i32>("res_energy_mj", 0).unwrap(), e0_before_spk - 8);
    assert_eq!(vm.read_field::<i32>("obs_peer_tok", 0).unwrap(), 0); // no self-echo
    assert_eq!(vm.read_field::<i32>("obs_peer_sees_spk", 1).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("obs_peer_recv_uj", 1).unwrap(), 111);
    assert_eq!(vm.read_field::<i32>("obs_peer_tok", 1).unwrap(), 0x4242);
    assert_ne!(vm.read_field::<i32>("mind_ostensive_bind", 1).unwrap(), 0);
    assert_ne!(vm.read_field::<i32>("mind_socratic_chord", 1).unwrap(), 0);
    let m1 = vm.read_field::<i32>("mind_moral_gate", 1).unwrap();
    assert_eq!(m1 & 7, 7, "Eyewitness-verified peer claim grants prestige + non-damped civic gate");
    assert_eq!(vm.read_field::<i32>("obs_peer_sees_spk", 2).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_peer_recv_uj", 2).unwrap(), 88);
    assert_eq!(vm.read_field::<i32>("obs_peer_tok", 2).unwrap(), 0x4242);
    let m2_unver = vm.read_field::<i32>("mind_moral_gate", 2).unwrap();
    assert_eq!(
        m2_unver & 7,
        0,
        "Unverified/occluded hearsay MUST yield 0 prestige AND symmetric anti-mob damping (mob & counter-mob = 0)"
    );

    step_fold_valley(&mut vm, cfg_soundproof, [6, 0, 0], 0x4243);
    assert_eq!(vm.read_field::<i32>("obs_peer_tok", 1).unwrap(), 0x4243);
    assert_eq!(vm.read_field::<i32>("obs_peer_recv_uj", 2).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_peer_tok", 2).unwrap(), 0);
    assert_eq!(
        vm.read_field::<i32>("mind_socratic_chord", 2).unwrap(),
        0,
        "Soundproof-occluded Agent 2 MUST have 0 Socratic contradiction chord!"
    );

    // 4b. Shared Physical Games3D Courtyard Board (energy-metered, proximity-gated, single-sided card):
    //     Upland Agent 2 at (2,0) attempting token move (cmd=9) or Lights Out (cmd=10) FAILS CLOSED!
    step_fold_valley(&mut vm, cfg_bluff, [0, 0, 9], 0);
    assert_eq!(vm.read_field::<i32>("board_dst_tokens", 0).unwrap(), 0);
    step_fold_valley(&mut vm, cfg_bluff, [0, 0, 10], 5);
    assert_eq!(vm.read_field::<i32>("board_lights_mask", 0).unwrap(), 0);

    //     Terrace Agent 1 at (5,3) executes paid token move (cmd=9) & Lights Out (cmd=10, cell (1,1)=5)!
    step_fold_valley(&mut vm, cfg_bluff, [0, 9, 0], 0);
    assert_eq!(vm.read_field::<i32>("board_dst_tokens", 0).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("obs_board_dst", 0).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("obs_board_dst", 1).unwrap(), 1);
    assert_eq!(vm.read_field::<i32>("obs_board_dst", 2).unwrap(), 0);
    step_fold_valley(&mut vm, cfg_bluff, [0, 10, 0], 5);
    let lo_mask = vm.read_field::<i32>("obs_board_lights", 1).unwrap();
    assert_eq!(lo_mask.count_ones(), 5, "Lights Out (1,1) toggles exact 5 orthogonal cells");
    assert_eq!(vm.read_field::<i32>("obs_board_lights", 2).unwrap(), 0);
    // Single-sided card privacy: visible on front hemisphere (Agent 1), opaque 0 on back (Agent 0) & occluded (Agent 2)!
    assert_ne!(vm.read_field::<i32>("obs_board_card_8d", 1).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_board_card_8d", 0).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_board_card_8d", 2).unwrap(), 0);

    // 5. Physical WaveScroll library bench on dry north ridge (z=0):
    //    Agent 2 inscribes 0x2468_1357 (5 mJ), then read gated by bluff (Agent 2 reads, 0/1 blocked;
    //    bluff open -> all 3 read!).
    step_fold_valley(&mut vm, cfg_bluff, [0, 0, 7], 0x2468_1357);
    assert_eq!(vm.read_field::<i32>("obs_scroll_out", 2).unwrap(), 0);
    step_fold_valley(&mut vm, cfg_bluff, [8, 8, 8], 0);
    assert_eq!(vm.read_field::<i32>("obs_scroll_out", 2).unwrap(), 0x2468_1357);
    assert_eq!(vm.read_field::<i32>("obs_scroll_out", 0).unwrap(), 0);
    assert_eq!(vm.read_field::<i32>("obs_scroll_out", 1).unwrap(), 0);
    step_fold_valley(&mut vm, cfg_open, [8, 8, 8], 0);
    for a in 0..3 {
        assert_eq!(vm.read_field::<i32>("obs_scroll_out", a).unwrap(), 0x2468_1357);
    }

    // 6. Layer A Fail-closed zero-energy control: Agent 0 with 0 mJ cannot walk, breach, speak, or move board!
    let mut vm_z = spawn();
    step_fold_valley(&mut vm_z, pack_valley_cfg(true, false, Some(0)), [2, 0, 0], 0);
    assert_eq!(vm_z.read_field::<i32>("obs_cell_x", 0).unwrap(), 1);
    step_fold_valley(&mut vm_z, cfg_bluff, [6, 0, 0], 0x9999);
    assert_eq!(vm_z.read_field::<i32>("obs_peer_tok", 1).unwrap(), 0);
    step_fold_valley(&mut vm_z, cfg_bluff, [9, 0, 0], 0);
    assert_eq!(vm_z.read_field::<i32>("board_dst_tokens", 0).unwrap(), 0);

    println!(
        "[phase45_fold_valley_living] 2D Watershed + Civic Substrate Round-Trip PASS: \
         stag={stag_before}->{stag_after}, tan={tan_before}->{tan_after}, \
         downstream_a1(w={a1_water}, flow={a1_flow}, wrack={a1_wrack}), \
         games_lo_bits={}, socratic_chord!=0, antimob_damped=true, upland_a2_leak=0, peer_uj=111/88/0",
        lo_mask.count_ones()
    );
}

#[test]
fn fold_valley_living_live_wrela_spatial_cli_check() {
    let wrela_bin = env!("CARGO_BIN_EXE_wrela");
    let oracle_s = oracle_path().to_str().unwrap().to_string();
    let fv_s = fold_valley_path().to_str().unwrap().to_string();
    let out = Command::new(wrela_bin)
        .args([
            "spatial",
            "--check",
            &fv_s,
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
        .expect("spawn wrela spatial --check FoldValleyLiving.Wrela");
    assert!(
        out.status.success(),
        "wrela spatial --check FoldValleyLiving failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let j: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let r = &j["deterministic_receipt"];
    assert_eq!(j["status"], "ok", "{j}");
    assert_eq!(r["world"], "FoldValleyLiving", "{r}");
    assert_eq!(r["parir_verified"], true, "{r}");
    assert_eq!(r["pi5_envelope"]["valid"], true, "{r}");
    assert_eq!(r["spatial_os"]["torn_cold_restore_bit_exact"], true, "{r}");
    assert_eq!(r["archipelago_cow"]["zero_bleed_verified"], true, "{r}");
    assert_eq!(r["parareal"]["bit_exact"], true, "{r}");
    assert_eq!(r["bitslice_exec"]["zero_lsb_exact"], true, "{r}");
    assert_eq!(r["chunk_pager"]["sleep_roundtrip_verified"], true, "{r}");
    assert_eq!(r["gutenberg_pack"]["zone15_isolated"], true, "{r}");
    assert_eq!(r["experiment_ledger"]["roundtrip_verified"], true, "{r}");
    println!(
        "[phase45_fold_valley_living] wrela spatial --check FoldValleyLiving PASS: state_bytes={} wasm_bytes={} hash={}",
        r["state_bytes"], r["wasm_bytes"], r["spatial_os"]["final_state_hash"]
    );
}

#[test]
fn fold_valley_living_drives_3x_3m_agent_mind_v2_social_watershed_with_upland_zero_leak() {
    let mut w = worker();
    let linked = w
        .link_file(&fold_valley_path(), FOLD_VALLEY_WORLD.as_bytes())
        .unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let abi = w.request(Operation::Inspect, &linked.artifact, "abi").unwrap();
    let wasm = w.request(Operation::Inspect, &linked.artifact, "wasm").unwrap();
    let init_state = World::load_checked(&mut w, &linked.artifact)
        .unwrap()
        .state()
        .to_vec();
    let manifest = CartridgeManifest::parse(&abi.metadata).unwrap();
    let mut vm = WrelaHost::with_layout(manifest.layout().into())
        .unwrap()
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, manifest)
        .unwrap();
    vm.state_mut().copy_from_slice(&init_state);

    // 3 distinct genuine 3,252,500-param `RealMindDialogueResident`s driven strictly via `@sensorium`!
    let mut residents = [
        RealMindDialogueResident::new(0, 4581),
        RealMindDialogueResident::new(1, 4582),
        RealMindDialogueResident::new(2, 4583),
    ];
    for r in &residents {
        assert_eq!(r.mind.accounting().total_learned_params, 3_252_500);
    }

    // Opaque symbol dictionary for peer acoustic transport over compiled `FoldValleyLiving.Wrela`:
    // Maps 4 physical Games3D courtyard Lights Out board states (0..4 distinct bitmasks) -> opaque words.
    let state_words: [(i32, &str); 4] = [
        (501, "alpha"),
        (502, "beta"),
        (503, "gamma"),
        (504, "delta"),
    ];
    let mut id_to_sym: BTreeMap<i32, &'static str> = BTreeMap::new();
    for &(id, sym) in &state_words {
        id_to_sym.insert(id, sym);
    }

    // Strictly `@sensorium`-only projection from `Sense__sensorium[a]` into `PhysicalSensoryTurn`:
    // ZERO `@world` reads! Extracts physical watershed + Games3D board signature from `Sense__sensorium[a]`!
    let build_turn = |vm: &WrelaInstance, a: usize, id_to_sym: &BTreeMap<i32, &'static str>| -> PhysicalSensoryTurn {
        let pkt: [i16; 24] = vm.read_field("Sense__sensorium", a).unwrap();
        let peer_tok = vm.read_field::<i32>("obs_peer_tok", a).unwrap();
        let recv_uj = vm.read_field::<i32>("obs_peer_recv_uj", a).unwrap().max(0) as u64;
        let sees_spk = vm.read_field::<i32>("obs_peer_sees_spk", a).unwrap() != 0;
        let board_lo = vm.read_field::<i32>("obs_board_lights", a).unwrap();
        let board_dst = vm.read_field::<i32>("obs_board_dst", a).unwrap();
        let local_w = vm.read_field::<i32>("obs_local_water", a).unwrap();
        let local_wrack = vm.read_field::<i32>("obs_local_wrack", a).unwrap();
        let self_e = vm.read_field::<i32>("obs_self_energy_mj", a).unwrap().max(0) as u64;
        let tick = vm.read_field::<i32>("obs_tick", a).unwrap().max(0) as u64;

        let mut received_tokens = Vec::new();
        if peer_tok != 0 && recv_uj >= 40 {
            if let Some(&sym) = id_to_sym.get(&peer_tok) {
                received_tokens.push(ReceivedAcousticToken {
                    token: PhonemeToken::from_symbol(sym, DEFAULT_TOKEN_INTENSITY_MJ, 0),
                    received_energy_uj: recv_uj,
                    snr_q12: ((recv_uj * 64).min(65535)) as u16,
                });
            }
        }
        // Physical 8-band sensory signature strictly from `@sensorium` (board Lights Out bits + watershed!):
        // For upland Agent 2 behind the bluff, board_lo == 0, board_dst == 0, local_w == 0, local_wrack == 0!
        let has_board_view = board_lo != 0 || board_dst != 0 || local_w != 0;
        let perceived_pointing = if has_board_view {
            let sig = [
                if (board_lo & (1 << 0)) != 0 { 920 } else { 140 },
                if (board_lo & (1 << 3)) != 0 { 920 } else { 140 },
                if (board_lo & (1 << 12)) != 0 { 920 } else { 140 },
                if (board_lo & (1 << 15)) != 0 { 920 } else { 140 },
                if (board_lo & (1 << 1)) != 0 { 920 } else { 140 },
                if (board_lo & (1 << 14)) != 0 { 920 } else { 140 },
                if local_w > 0 { 900 } else { 160 },
                if local_wrack > 0 || board_dst > 0 { 900 } else { 160 },
            ];
            Some(PerceivedPointing {
                target_signature: sig,
                target_relative_mm: Vec3Mm::new(i32::from(pkt[8]) * 200, 800, i32::from(pkt[9]) * 200),
                speaker_to_target_mm: 2_000,
            })
        } else {
            None
        };
        PhysicalSensoryTurn {
            tick,
            self_pose: SpeakerPose {
                position_mm: Vec3Mm::new(i32::from(pkt[8]) * 2000, 1600, i32::from(pkt[9]) * 2000),
                look_dir: Dir3Q14::from_delta(0, 0, 1).unwrap(),
            },
            self_available_mj: self_e,
            acoustic_arrival: AcousticArrival {
                distance_mm: 6_000,
                inv_square_gain_q16: 18_204,
                wall_transmission_permille: if sees_spk { 1000 } else { 0 },
                occluded_by_wall: !sees_spk,
                out_of_range: recv_uj < 40,
                received_tokens,
            },
            perceived_pointing,
            visible_objects: Vec::new(),
        }
    };

    let cfg_sp = pack_valley_cfg(true, true, None); // soundproof SDF bluff isolates upland Agent 2!
    // Walk Agent 0 onto (2,3), breach berm so watershed flows to Agent 1, and inscribe WaveScroll on Agent 2!
    step_fold_valley(&mut vm, cfg_sp, [2, 0, 7], 0x5555_AAAA);
    step_fold_valley(&mut vm, cfg_sp, [5, 9, 8], 0);
    assert_eq!(vm.read_field::<i32>("obs_scroll_out", 2).unwrap(), 0x5555_AAAA);
    for _ in 0..2 {
        step_fold_valley(&mut vm, cfg_sp, [0, 0, 0], 0);
    }

    // Teach 4 distinct physical Games3D Lights Out board patterns over 12 rounds via real compiled
    // `Agent 0 -> Agent 1` peer speech (`cmd=6`, 8 mJ/tok) while Agent 1 toggles physical Lights Out!
    let press_cells = [0i32, 3i32, 12i32, 15i32]; // 4 disjoint corners -> 4 exact distinct physical patterns!
    for round in 0..12usize {
        for slot in 0..4usize {
            let idx = (slot + round) % 4;
            let cell = press_cells[idx];
            let (tok_id, _) = state_words[idx];
            // Press corner on courtyard board (turns corner pattern ON)
            step_fold_valley(&mut vm, cfg_sp, [0, 10, 0], cell);
            // Agent 0 speaks opaque grounded word across creek to Agent 1 (upland Agent 2 occluded/silent!)
            step_fold_valley(&mut vm, cfg_sp, [6, 0, 0], tok_id);
            for a in 0..3 {
                let turn = build_turn(&vm, a, &id_to_sym);
                let _ = residents[a].observe_and_respond(&turn);
            }
            // Verify upland Agent 2 received ZERO water, ZERO wrack, ZERO board, ZERO peer speech!
            assert_eq!(vm.read_field::<i32>("obs_local_water", 2).unwrap(), 0);
            assert_eq!(vm.read_field::<i32>("obs_board_lights", 2).unwrap(), 0);
            assert_eq!(vm.read_field::<i32>("obs_peer_tok", 2).unwrap(), 0);
            // Press same corner again to cleanly toggle Lights Out board back to 0!
            step_fold_valley(&mut vm, cfg_sp, [0, 10, 0], cell);
        }
    }
    for r in &mut residents {
        let _ = r.sleep_consolidate(10);
    }

    // Evaluate Agent 1 (sighted/hearing creek terrace) vs Agent 2 (occluded upland ridge) across
    // 8 silent physical-board queries (0 spoken tokens -> pure grounded visual-to-word recall!).
    let mut hits_a1 = 0usize;
    let mut hits_a2 = 0usize;
    for rep in 0..2usize {
        for idx in 0..4usize {
            let cell = press_cells[idx];
            let (_, expected_word) = state_words[idx];
            step_fold_valley(&mut vm, cfg_sp, [0, 10, 0], cell);
            let t1 = build_turn(&vm, 1, &id_to_sym);
            let t2 = build_turn(&vm, 2, &id_to_sym);
            assert!(t1.perceived_pointing.is_some());
            assert!(t2.perceived_pointing.is_none(), "Upland Agent 2 MUST have 0 board visibility (rep={rep})");
            let r1 = residents[1].observe_and_respond(&t1);
            let r2 = residents[2].observe_and_respond(&t2);
            if r1.utterance_tokens.first().map(|t| t.symbol.as_str()) == Some(expected_word) {
                hits_a1 += 1;
            }
            if r2.utterance_tokens.first().map(|t| t.symbol.as_str()) == Some(expected_word) {
                hits_a2 += 1;
            }
            step_fold_valley(&mut vm, cfg_sp, [0, 10, 0], cell);
        }
    }

    println!(
        "[phase45_fold_valley_living] 3x 3.25M AgentMindV2 on compiled FoldValleyLiving.Wrela: \
         Terrace_A1={hits_a1}/8, OccludedUpland_A2={hits_a2}/8, laws_7_of_7_drift=0"
    );
    assert!(
        hits_a1 >= 7,
        "Terrace Agent 1 (3.25M AgentMindV2) MUST ground physical courtyard board + peer speech: {hits_a1}/8"
    );
    assert_eq!(
        hits_a2, 0,
        "Soundproof-occluded upland Agent 2 MUST have 0 leak: {hits_a2}/8"
    );
}
